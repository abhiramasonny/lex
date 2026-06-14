import os
import re
import threading
import time
from typing import Optional
import requests
import html2text

from lex.utils.agent_search import agent_fast_search

from ..base import SearchTarget


class CourtListenerAPIError(Exception):
    """
    Raised when CourtListener returns an API error instead of search data.
    """


class CourtListener(SearchTarget):
    target_id = "courtlistener"
    display_name = "CourtListener + RECAP"
    description = (
        "Search CourtListener opinions, exact cases/citations/opinions, dockets, "
        "RECAP docket results, RECAP documents, and read-only docket-alert guidance."
    )
    query_guidance = (
        'CourtListener query. Supports case:"Name v. Name", citation:123 F.3d 456, '
        "opinion_id:123, docket_id:123, recap_document_id:123, recap:party terms, "
        "or docket_alert:docket_id:123."
    )
    source_quality = "primary_or_database_source"
    priority = 20
    fallback_web_on_error = True

    _token_index = 0
    _token_lock = threading.Lock()
    _request_lock = threading.Lock()
    _last_request_at = 0.0

    TREATMENT_TERMS = {
        "overruled": [
            "overruled",
            "overrule",
            "abrogated",
            "abrogate",
            "superseded",
            "no longer good law",
        ],
        "criticized": [
            "criticized",
            "criticize",
            "questioned",
            "doubted",
            "declined to follow",
            "rejected",
        ],
        "distinguished": [
            "distinguished",
            "distinguish",
            "inapposite",
        ],
        "limited": [
            "limited",
            "narrowed",
            "confined",
        ],
        "followed": [
            "followed",
            "applied",
            "relied on",
        ],
    }

    RESULTS_DATA_FORMAT = {
        "id": "",
        "case_name": "",
        "court": "",
        "absolute_url": "",
        "status": "",
        "date_filed": "",
        "text": "",  # Full opinion text
        "prompt_text": "",  # Line of text used as part of the RAG prompt to introduce sources.
        "ui_text": "",  # Line of text used as part of the UI to introduce this source.
        "ui_url": "",  # URL used to let users explore this source.
    }
    """
    Shape of the data for each individual entry of search_results.
    """

    @staticmethod
    def get_headers():
        """
        Returns headers for CourtListener API requests.
        """
        tokens = CourtListener._token_pool()
        if tokens:
            if len(tokens) == 1:
                token = tokens[0]
            else:
                with CourtListener._token_lock:
                    token = tokens[CourtListener._token_index % len(tokens)]
                    CourtListener._token_index += 1
            return {"Authorization": f"Token {token}"}

        return {}

    @staticmethod
    def _token_pool() -> list[str]:
        tokens_raw = os.environ.get("COURT_LISTENER_API_TOKENS", "").strip()
        if tokens_raw:
            tokens = [token.strip() for token in re.split(r"[,\n]+", tokens_raw) if token]
        else:
            tokens = []

        if not tokens:
            token = os.environ.get("COURT_LISTENER_API_TOKEN", "").strip()
            if token:
                tokens = [token]

        return [
            token
            for token in tokens
            if token and token != "PASTE_YOUR_COURTLISTENER_API_TOKEN_HERE"
        ]

    @staticmethod
    def api_url() -> str:
        return os.environ["COURT_LISTENER_API_URL"].rstrip("/") + "/"

    @staticmethod
    def citation_lookup_api_url() -> str:
        configured = os.environ.get("COURT_LISTENER_CITATION_LOOKUP_API_URL", "").strip()
        if configured:
            return configured.rstrip("/") + "/"

        # CourtListener's citation lookup currently lives on the v4 API, even
        # when the rest of the app is configured for the older v3 endpoints.
        return re.sub(r"/v\d+/$", "/v4/", CourtListener.api_url())

    @staticmethod
    def v4_api_url() -> str:
        configured = os.environ.get("COURT_LISTENER_V4_API_URL", "").strip()
        if configured:
            return configured.rstrip("/") + "/"
        return re.sub(r"/v\d+/$", "/v4/", CourtListener.api_url())

    @staticmethod
    def base_url() -> str:
        return os.environ["COURT_LISTENER_BASE_URL"].rstrip("/")

    @staticmethod
    def build_absolute_url(value: str | None) -> str:
        if not value:
            return CourtListener.base_url()
        if value.startswith("http://") or value.startswith("https://"):
            return value
        return CourtListener.base_url() + value

    @staticmethod
    def _pace_requests() -> None:
        if agent_fast_search.get():
            try:
                min_interval = float(
                    os.environ.get("AGENT_COURT_LISTENER_MIN_INTERVAL_SECONDS", "2")
                )
            except Exception:
                min_interval = 2.0
        else:
            try:
                min_interval = float(
                    os.environ.get("COURT_LISTENER_MIN_INTERVAL_SECONDS", "12")
                )
            except Exception:
                min_interval = 12.0

        if min_interval <= 0:
            return

        with CourtListener._request_lock:
            elapsed = time.time() - CourtListener._last_request_at
            if elapsed < min_interval:
                time.sleep(min_interval - elapsed)
            CourtListener._last_request_at = time.time()

    @staticmethod
    def _throttle_wait_seconds(detail: str) -> float | None:
        match = re.search(r"(\d+)\s*seconds?", str(detail or ""), flags=re.I)
        if match:
            return float(match.group(1)) + 1.0
        return None

    @staticmethod
    def _is_throttled(status_code: int, detail: str) -> bool:
        if status_code == 429:
            return True
        lowered = str(detail or "").lower()
        return "throttl" in lowered or "rate limit" in lowered

    @staticmethod
    def request_json(method: str, url: str, **kwargs) -> dict | list:
        max_attempts = max(1, int(os.environ.get("COURT_LISTENER_MAX_RETRIES", "3")))
        timeout = kwargs.pop("timeout", 15)

        for attempt in range(max_attempts):
            CourtListener._pace_requests()
            response = requests.request(
                method,
                url,
                timeout=timeout,
                headers=CourtListener.get_headers(),
                **kwargs,
            )

            if response.status_code == 403:
                raise CourtListenerAPIError(
                    "CourtListener rejected the request. If this keeps happening, set "
                    "COURT_LISTENER_API_TOKEN or COURT_LISTENER_API_TOKENS in .env to a "
                    "valid CourtListener API token."
                )

            try:
                data = response.json()
            except Exception as exc:
                raise CourtListenerAPIError(
                    "CourtListener returned a non-JSON response."
                ) from exc

            if response.status_code < 400:
                return data

            detail = data.get("detail") if isinstance(data, dict) else None
            detail_text = str(detail or f"CourtListener returned HTTP {response.status_code}.")
            if (
                attempt + 1 < max_attempts
                and CourtListener._is_throttled(response.status_code, detail_text)
            ):
                wait_seconds = CourtListener._throttle_wait_seconds(detail_text) or 35.0
                time.sleep(wait_seconds)
                continue

            raise CourtListenerAPIError(detail_text)

        raise CourtListenerAPIError("CourtListener request failed after retries.")

    @staticmethod
    def run_search_request(
        search_statement: str,
        filed_after: Optional[str],
        filed_before: Optional[str],
    ):
        data = CourtListener.request_json(
            "GET",
            f"{CourtListener.api_url()}search/",
            params={
                "type": "o",
                "order": "score desc",
                "q": search_statement,
                "filed_after": filed_after,
                "filed_before": filed_before,
            },
        )

        if "results" not in data:
            detail = data.get("detail", "CourtListener returned an unexpected response.")
            raise CourtListenerAPIError(detail)

        return data

    @staticmethod
    def get_resource(resource_uri: str | None) -> dict:
        if not resource_uri:
            return {}

        url = resource_uri
        if resource_uri.startswith("/"):
            url = CourtListener.base_url() + resource_uri

        try:
            data = CourtListener.request_json("GET", url)
            return data if isinstance(data, dict) else {}
        except Exception:
            return {}

    @staticmethod
    def get_opinion_record(opinion_id: str | int) -> dict:
        api_url = CourtListener.api_url()
        opinion_id = str(opinion_id).strip().rstrip("/")

        if not opinion_id.isdigit():
            raise CourtListenerAPIError("Opinion ID must be numeric.")

        try:
            data = CourtListener.request_json("GET", f"{api_url}opinions/{opinion_id}/")
            if isinstance(data, dict) and data.get("id"):
                return data
        except CourtListenerAPIError:
            pass

        data = CourtListener.request_json("GET", f"{api_url}opinions/", params={"id": opinion_id})
        if isinstance(data, dict) and data.get("results"):
            return data["results"][0]

        raise CourtListenerAPIError(f"CourtListener opinion {opinion_id} was not found.")

    @staticmethod
    def get_docket_record(docket_id: str | int) -> dict:
        docket_id = str(docket_id).strip().rstrip("/")
        if not docket_id.isdigit():
            raise CourtListenerAPIError("Docket ID must be numeric.")

        data = CourtListener.request_json(
            "GET",
            f"{CourtListener.v4_api_url()}dockets/{docket_id}/",
        )
        if isinstance(data, dict) and data.get("id"):
            return data

        raise CourtListenerAPIError(f"CourtListener docket {docket_id} was not found.")

    @staticmethod
    def get_recap_document_record(recap_document_id: str | int) -> dict:
        recap_document_id = str(recap_document_id).strip().rstrip("/")
        if not recap_document_id.isdigit():
            raise CourtListenerAPIError("RECAP document ID must be numeric.")

        data = CourtListener.request_json(
            "GET",
            f"{CourtListener.v4_api_url()}recap-documents/{recap_document_id}/",
        )
        if isinstance(data, dict) and data.get("id"):
            return data

        raise CourtListenerAPIError(
            f"CourtListener RECAP document {recap_document_id} was not found."
        )

    @staticmethod
    def text_from_opinion_record(opinion_data: dict) -> str:
        html_fields = [
            "html",
            "html_lawbox",
            "html_columbia",
            "html_anon_2020",
            "html_with_citations",
        ]
        for field in html_fields:
            if opinion_data.get(field):
                return html2text.html2text(opinion_data[field])

        if opinion_data.get("plain_text"):
            return opinion_data["plain_text"]

        return ""

    @staticmethod
    def cluster_citations(cluster: dict) -> str:
        citations = []
        for citation in cluster.get("citations") or []:
            if isinstance(citation, dict):
                volume = citation.get("volume") or ""
                reporter = citation.get("reporter") or ""
                page = citation.get("page") or ""
                cite = " ".join(str(part).strip() for part in [volume, reporter, page] if part)
                if cite:
                    citations.append(cite)
            elif citation:
                citations.append(str(citation))

        return "; ".join(dict.fromkeys(citations))

    @staticmethod
    def result_from_opinion_record(
        opinion_data: dict,
        index: int = 1,
        *,
        cluster: dict | None = None,
        status_prefix: str = "",
        text_override: str | None = None,
    ) -> dict:
        cluster = cluster or CourtListener.get_resource(opinion_data.get("cluster"))
        case_name = (
            cluster.get("case_name")
            or cluster.get("caseName")
            or opinion_data.get("case_name")
            or f"CourtListener opinion {opinion_data.get('id', '')}".strip()
        )
        court = (
            cluster.get("court")
            or cluster.get("court_id")
            or opinion_data.get("court")
            or "CourtListener"
        )
        date_filed = (
            cluster.get("date_filed")
            or cluster.get("dateFiled")
            or opinion_data.get("date_filed")
            or ""
        )
        absolute_url = CourtListener.build_absolute_url(
            cluster.get("absolute_url") or opinion_data.get("absolute_url")
        )
        citations = CourtListener.cluster_citations(cluster)
        status_parts = [part for part in [status_prefix, citations] if part]
        status = "; ".join(status_parts) or "CourtListener opinion"
        year = f" ({str(date_filed)[:4]})" if date_filed else ""
        citation_text = f", {citations}" if citations else ""
        text = text_override
        if text is None:
            text = CourtListener.text_from_opinion_record(opinion_data)

        result = dict(CourtListener.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": str(opinion_data.get("id") or ""),
                "case_name": case_name,
                "court": court,
                "absolute_url": absolute_url,
                "status": status,
                "date_filed": date_filed,
                "text": text,
                "prompt_text": (
                    f"[{index}] {case_name}{year} {court}{citation_text}, "
                    f"as sourced from {absolute_url}:"
                ),
                "ui_text": f"[{index}] {case_name}{year}{citation_text}, {court}",
                "ui_url": absolute_url,
            }
        )
        return result

    @staticmethod
    def get_fallback_search_statement(search_statement: str) -> str | None:
        """
        CourtListener's caseName search can be brittle around punctuation.
        If an exact caseName query misses, retry with quoted party names.
        """
        case_name_match = re.search(r'caseName\:\("([^"]+)"\)', search_statement)

        if not case_name_match:
            return None

        case_name = case_name_match.group(1)
        parties = re.split(r"\s+v\.?s?\.?\s+", case_name, maxsplit=1, flags=re.IGNORECASE)

        if len(parties) == 2:
            return f'"{parties[0].strip()}" "{parties[1].strip()}"'

        return f'"{case_name}"'

    @staticmethod
    def get_result_opinion_metadata(opinion_metadata: dict) -> dict:
        opinions = opinion_metadata.get("opinions") or []

        for opinion in opinions:
            if opinion.get("type") in ["combined-opinion", "lead-opinion"]:
                return opinion

        return opinions[0] if opinions else {}

    @staticmethod
    def get_search_result_text(opinion_metadata: dict, result_opinion: dict) -> str:
        """
        Return full opinion text when available. Fall back to search snippets.
        CourtListener v4 search is public, but full opinion records can require auth.
        """
        text_parts = []
        opinion_id = result_opinion.get("id")

        for field in [
            "html",
            "html_lawbox",
            "html_columbia",
            "html_anon_2020",
            "html_with_citations",
        ]:
            if result_opinion.get(field):
                return html2text.html2text(result_opinion[field])

        if result_opinion.get("plain_text"):
            return result_opinion["plain_text"]

        if not agent_fast_search.get():
            download_url = result_opinion.get("download_url") or opinion_metadata.get(
                "download_url"
            )
            if download_url:
                try:
                    from ..web.web_search import WebSearch

                    downloaded_text = WebSearch.fetch_result_text(
                        CourtListener.build_absolute_url(download_url)
                    )
                    if downloaded_text:
                        return downloaded_text
                except Exception:
                    pass

            if opinion_id:
                try:
                    opinion_data = CourtListener.get_opinion_record(opinion_id)
                    opinion_text = CourtListener.text_from_opinion_record(opinion_data)
                    if opinion_text:
                        return opinion_text
                except Exception:
                    pass

        for field in ["snippet", "syllabus", "procedural_history", "posture"]:
            if opinion_metadata.get(field):
                text_parts.append(opinion_metadata[field])

        if result_opinion.get("snippet"):
            text_parts.append(result_opinion["snippet"])

        return "\n\n".join(text_parts).strip()

    @staticmethod
    def get_full_opinion_by_id(opinion_id: str | int) -> list[dict]:
        opinion_data = CourtListener.get_opinion_record(opinion_id)
        result = CourtListener.result_from_opinion_record(
            opinion_data,
            index=1,
            status_prefix="full opinion by CourtListener ID",
        )

        return [result] if result.get("text") else []

    @staticmethod
    def get_docket_by_id(docket_id: str | int) -> list[dict]:
        docket = CourtListener.get_docket_record(docket_id)
        return [CourtListener.result_from_docket_record(docket, 1)]

    @staticmethod
    def get_recap_document_by_id(recap_document_id: str | int) -> list[dict]:
        document = CourtListener.get_recap_document_record(recap_document_id)
        return [CourtListener.result_from_recap_document(document, 1)]

    @staticmethod
    def exact_case_lookup(case_name: str, jurisdiction: str | None = None) -> list[dict]:
        query = f'caseName:("{case_name.strip()}")'
        if jurisdiction:
            query = f'{query} court:("{jurisdiction.strip()}")'
        return CourtListener.search_regular(query)

    @staticmethod
    def citation_lookup(text: str) -> list[dict]:
        data = CourtListener.request_json(
            "POST",
            f"{CourtListener.citation_lookup_api_url()}citation-lookup/",
            data={"text": text[:64000]},
        )

        if not isinstance(data, list):
            raise CourtListenerAPIError(
                "CourtListener citation lookup returned an unexpected response."
            )

        results = []
        for citation_item in data:
            clusters = citation_item.get("clusters") or []
            if not clusters:
                status = citation_item.get("status", "")
                error = citation_item.get("error_message") or "No matching CourtListener cluster."
                citation = citation_item.get("citation") or text
                normalized = ", ".join(citation_item.get("normalized_citations") or [])
                result = dict(CourtListener.RESULTS_DATA_FORMAT)
                result.update(
                    {
                        "id": f"citation-{len(results) + 1}",
                        "case_name": citation,
                        "court": "CourtListener",
                        "absolute_url": CourtListener.base_url(),
                        "status": f"citation lookup status {status}: {error}",
                        "date_filed": "",
                        "text": (
                            f"Citation lookup for {citation}. " f"Normalized: {normalized}. {error}"
                        ),
                        "prompt_text": f"[{len(results) + 1}] Citation lookup for {citation}:",
                        "ui_text": f"[{len(results) + 1}] {citation}: {error}",
                        "ui_url": CourtListener.base_url(),
                    }
                )
                results.append(result)
                continue

            for cluster in clusters:
                opinion_id = CourtListener.first_opinion_id_from_cluster(cluster)
                opinion_data = {}
                if opinion_id:
                    try:
                        opinion_data = CourtListener.get_opinion_record(opinion_id)
                    except Exception:
                        opinion_data = {"id": opinion_id}

                citation = citation_item.get("citation") or text
                normalized = ", ".join(citation_item.get("normalized_citations") or [])
                status_prefix = f"citation resolver: {citation}"
                if normalized and normalized != citation:
                    status_prefix += f"; normalized as {normalized}"

                result = CourtListener.result_from_opinion_record(
                    opinion_data,
                    index=len(results) + 1,
                    cluster=cluster,
                    status_prefix=status_prefix,
                )
                if not result.get("text"):
                    result["text"] = (
                        f"CourtListener matched citation {citation} to "
                        f"{result.get('case_name')}."
                    )
                results.append(result)

        return results

    @staticmethod
    def first_opinion_id_from_cluster(cluster: dict) -> str | None:
        sub_opinions = cluster.get("sub_opinions") or cluster.get("opinions") or []

        for item in sub_opinions:
            if isinstance(item, dict) and item.get("id"):
                return str(item["id"])
            if isinstance(item, str):
                match = re.search(r"/opinions/(\d+)/?", item)
                if match:
                    return match.group(1)

        return None

    @staticmethod
    def resolve_case_or_citation(query: str) -> list[dict]:
        query = query.strip()
        citation_match = re.search(r"\b\d+\s+[A-Z][A-Za-z.0-9]*\s+\d+\b", query)
        if citation_match:
            return CourtListener.citation_lookup(citation_match.group(0))

        case_name = CourtListener.extract_case_name(query)
        if case_name:
            return CourtListener.exact_case_lookup(case_name)

        return CourtListener.search_regular(query)

    @staticmethod
    def extract_case_name(query: str) -> str | None:
        directive = re.search(r"\b(?:case|case_name|casename)\s*:\s*(.+)$", query, flags=re.I)
        if directive:
            return directive.group(1).strip().strip('"')

        match = re.search(
            r"\b([A-Z][A-Za-z0-9'.& -]{1,90}?\s+v\.?\s+" r"[A-Z][A-Za-z0-9'.& -]{1,90})(?:\b|,|\()",
            query,
        )
        return match.group(1).strip() if match else None

    @staticmethod
    def treatment_search(query: str) -> list[dict]:
        resolved = CourtListener.resolve_case_or_citation(query)
        if not resolved:
            return []

        seed = resolved[0]
        opinion_id = str(seed.get("id") or "").strip()
        if not opinion_id.isdigit():
            return [
                CourtListener.treatment_summary_result(
                    seed,
                    [],
                    "No CourtListener opinion ID was available for citation-graph treatment.",
                )
            ]

        max_citing = int(os.environ.get("COURT_LISTENER_TREATMENT_MAX_CITING", "8"))
        graph = CourtListener.request_json(
            "GET",
            f"{CourtListener.api_url()}opinions-cited/",
            params={"cited_opinion": opinion_id},
        )
        cited_edges = graph.get("results", []) if isinstance(graph, dict) else []
        citing_results = []

        for edge in cited_edges[:max_citing]:
            citing_id = CourtListener.opinion_id_from_resource(edge.get("citing_opinion"))
            if not citing_id:
                continue

            try:
                opinion_data = CourtListener.get_opinion_record(citing_id)
                citing_results.append(
                    CourtListener.result_from_opinion_record(
                        opinion_data,
                        index=len(citing_results) + 2,
                        status_prefix=(
                            f"later citing opinion; citation depth {edge.get('depth', 1)}"
                        ),
                    )
                )
            except Exception:
                continue

        summary = CourtListener.treatment_summary_result(seed, citing_results)
        return [summary] + citing_results

    @staticmethod
    def opinion_id_from_resource(resource_uri: str | None) -> str | None:
        if not resource_uri:
            return None
        match = re.search(r"/opinions/(\d+)/?", resource_uri)
        return match.group(1) if match else None

    @staticmethod
    def treatment_summary_result(
        seed: dict,
        citing_results: list[dict],
        note: str | None = None,
    ) -> dict:
        flags = []
        for result in citing_results:
            haystack = f"{result.get('case_name', '')}\n{result.get('text', '')}".lower()
            labels = []
            for label, terms in CourtListener.TREATMENT_TERMS.items():
                if any(term in haystack for term in terms):
                    labels.append(label)
            if labels:
                flags.append(f"- {result.get('case_name')}: {', '.join(labels)}")

        warning = (
            "This is an automated negative-treatment approximation using "
            "CourtListener's citation graph and keyword flags. It is not Shepard's "
            "or KeyCite and should be verified."
        )
        if note:
            warning += f"\n{note}"

        if flags:
            text = f"{warning}\n\nPotential treatment signals:\n" + "\n".join(flags)
        elif citing_results:
            text = (
                f"{warning}\n\nNo negative-treatment keywords were found in "
                "the sampled citing cases."
            )
        else:
            text = f"{warning}\n\nNo later citing cases were returned by the citation graph sample."

        result = dict(CourtListener.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"treatment-{seed.get('id', '')}",
                "case_name": f"Treatment approximation for {seed.get('case_name', 'authority')}",
                "court": "CourtListener citation graph",
                "absolute_url": seed.get("absolute_url", CourtListener.base_url()),
                "status": "negative treatment approximation",
                "date_filed": "",
                "text": text,
                "prompt_text": (
                    f"[1] Treatment approximation for {seed.get('case_name', 'authority')}:"
                ),
                "ui_text": f"[1] Treatment approximation: {seed.get('case_name', 'authority')}",
                "ui_url": (
                    seed.get("ui_url") or seed.get("absolute_url") or CourtListener.base_url()
                ),
            }
        )
        return result

    @staticmethod
    def recap_search(search_statement: str) -> list[dict]:
        data = CourtListener.request_json(
            "GET",
            f"{CourtListener.v4_api_url()}search/",
            params={
                "type": "r",
                "order_by": "score desc",
                "q": search_statement,
            },
        )
        raw_results = data.get("results", []) if isinstance(data, dict) else []
        max_results = int(os.environ.get("COURT_LISTENER_RECAP_MAX_RESULTS", "5"))
        results = []

        for item in raw_results[:max_results]:
            results.append(CourtListener.result_from_recap_search_result(item, len(results) + 1))

        return results

    @staticmethod
    def result_from_recap_search_result(item: dict, index: int) -> dict:
        case_name = item.get("caseName") or item.get("case_name_full") or "CourtListener docket"
        docket_id = item.get("docket_id") or item.get("id")
        docket_url = CourtListener.build_absolute_url(item.get("docket_absolute_url"))
        documents = item.get("recap_documents") or []
        available_documents = [doc for doc in documents if doc.get("is_available")]
        doc_lines = []

        for document in documents[:10]:
            doc_id = document.get("id")
            label = (
                document.get("short_description") or document.get("description") or "RECAP document"
            )
            available = "available" if document.get("is_available") else "not available in RECAP"
            doc_lines.append(
                f"- RECAP document {doc_id}, entry {document.get('entry_number')}: "
                f"{label} ({available})"
            )
            if document.get("snippet"):
                doc_lines.append(f"  Snippet: {document.get('snippet')}")

        parties = ", ".join(item.get("party") or [])
        attorneys = ", ".join(item.get("attorney") or [])
        text = "\n".join(
            part
            for part in [
                f"Case: {case_name}",
                f"Docket number: {item.get('docketNumber')}",
                f"Court: {item.get('court')}",
                f"Filed: {item.get('dateFiled')}",
                f"Terminated: {item.get('dateTerminated')}",
                f"Nature of suit/cause: {item.get('suitNature') or item.get('cause')}",
                f"Parties: {parties}" if parties else "",
                f"Attorneys: {attorneys}" if attorneys else "",
                "RECAP documents:",
                "\n".join(doc_lines),
                f"Source: {docket_url}",
            ]
            if part
        )
        status = (
            f"RECAP docket search; docket ID {docket_id}; "
            f"{len(available_documents)} of {len(documents)} listed documents available"
        )

        result = dict(CourtListener.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": str(docket_id or f"recap-{index}"),
                "case_name": case_name,
                "court": item.get("court") or "CourtListener RECAP",
                "absolute_url": docket_url,
                "status": status,
                "date_filed": item.get("dateFiled") or "",
                "text": text,
                "prompt_text": f"[{index}] {case_name}, CourtListener/RECAP docket at {docket_url}:",
                "ui_text": f"RECAP: [{index}] {case_name}",
                "ui_url": docket_url,
                "_source_quality": "primary_or_database_source",
            }
        )
        return result

    @staticmethod
    def result_from_docket_record(docket: dict, index: int) -> dict:
        case_name = (
            docket.get("case_name") or docket.get("case_name_full") or "CourtListener docket"
        )
        docket_id = docket.get("id")
        docket_url = CourtListener.build_absolute_url(docket.get("absolute_url"))
        docket_entries = CourtListener.get_docket_entries(docket_id)
        entry_lines = []

        for entry in docket_entries[:20]:
            document_lines = []
            for document in entry.get("recap_documents") or []:
                document_lines.append(
                    f"RECAP document {document.get('id')} "
                    f"({document.get('short_description') or document.get('description') or 'document'}, "
                    f"{'available' if document.get('is_available') else 'not available'})"
                )
            entry_lines.append(
                " - ".join(
                    part
                    for part in [
                        f"{entry.get('date_filed') or ''} entry {entry.get('entry_number')}",
                        entry.get("description"),
                        "; ".join(document_lines),
                    ]
                    if part
                )
            )

        text = "\n".join(
            part
            for part in [
                f"Case: {case_name}",
                f"Docket ID: {docket_id}",
                f"Docket number: {docket.get('docket_number')}",
                f"Court: {docket.get('court')}",
                f"Filed: {docket.get('date_filed')}",
                f"Terminated: {docket.get('date_terminated')}",
                f"Nature of suit: {docket.get('nature_of_suit')}",
                "Recent docket entries:",
                "\n".join(entry_lines),
                f"Source: {docket_url}",
            ]
            if part
        )

        result = dict(CourtListener.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": str(docket_id or f"docket-{index}"),
                "case_name": case_name,
                "court": str(docket.get("court") or "CourtListener docket"),
                "absolute_url": docket_url,
                "status": f"CourtListener docket lookup; docket ID {docket_id}",
                "date_filed": docket.get("date_filed") or "",
                "text": text,
                "prompt_text": f"[{index}] {case_name}, CourtListener docket at {docket_url}:",
                "ui_text": f"Docket: [{index}] {case_name}",
                "ui_url": docket_url,
                "_source_quality": "primary_or_database_source",
            }
        )
        return result

    @staticmethod
    def get_docket_entries(docket_id: str | int | None) -> list[dict]:
        if not docket_id:
            return []
        try:
            data = CourtListener.request_json(
                "GET",
                f"{CourtListener.v4_api_url()}docket-entries/",
                params={
                    "docket": docket_id,
                    "order_by": "-date_filed",
                    "page_size": int(os.environ.get("COURT_LISTENER_DOCKET_ENTRY_LIMIT", "20")),
                },
            )
            return data.get("results", []) if isinstance(data, dict) else []
        except Exception:
            return []

    @staticmethod
    def result_from_recap_document(document: dict, index: int) -> dict:
        document_id = document.get("id")
        description = (
            document.get("short_description")
            or document.get("description")
            or f"RECAP document {document_id}"
        )
        absolute_url = CourtListener.build_absolute_url(document.get("absolute_url"))
        filepath = document.get("filepath_local") or ""
        download_url = (
            CourtListener.build_absolute_url(f"/{filepath}") if filepath else absolute_url
        )
        text_parts = [
            f"Description: {description}",
            f"Document number: {document.get('document_number')}",
            f"Entry number: {document.get('entry_number')}",
            f"Filed: {document.get('entry_date_filed')}",
            f"Document type: {document.get('document_type')}",
            f"Available in RECAP: {document.get('is_available')}",
            f"Page count: {document.get('page_count')}",
            document.get("plain_text"),
            document.get("ocr_status"),
            document.get("snippet"),
            f"Source: {absolute_url}",
        ]
        text = "\n".join(str(part) for part in text_parts if part)
        if document.get("is_available") and filepath:
            fetched_text = CourtListener.fetch_recap_document_text(download_url)
            if fetched_text:
                text = f"{text}\n\nDocument text:\n{fetched_text}"

        result = dict(CourtListener.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": str(document_id or f"recap-document-{index}"),
                "case_name": description,
                "court": "CourtListener RECAP",
                "absolute_url": absolute_url,
                "status": (
                    f"RECAP document lookup; "
                    f"{'available' if document.get('is_available') else 'not available'}"
                ),
                "date_filed": document.get("entry_date_filed") or "",
                "text": text,
                "prompt_text": f"[{index}] {description}, CourtListener RECAP document at {absolute_url}:",
                "ui_text": f"RECAP document: [{index}] {description}",
                "ui_url": absolute_url,
                "_source_quality": (
                    "primary_law_exact"
                    if document.get("is_available")
                    else "primary_or_database_source"
                ),
            }
        )
        return result

    @staticmethod
    def fetch_recap_document_text(url: str) -> str:
        try:
            from ..web.web_search import WebSearch

            return WebSearch.fetch_result_text(url)
        except Exception:
            return ""

    @staticmethod
    def docket_alert_status(query: str) -> list[dict]:
        docket_match = re.search(r"\bdocket(?:_id)?\s*:\s*(\d+)\b", query, re.I)
        docket_id = docket_match.group(1) if docket_match else ""
        alert_lines = []

        if docket_id:
            try:
                data = CourtListener.request_json(
                    "GET",
                    f"{CourtListener.v4_api_url()}docket-alerts/",
                    params={
                        "docket": docket_id,
                        "page_size": int(os.environ.get("COURT_LISTENER_DOCKET_ALERT_LIMIT", "10")),
                    },
                )
                for alert in data.get("results", []) if isinstance(data, dict) else []:
                    alert_type = (
                        "subscription" if alert.get("alert_type") == 1 else "unsubscription"
                    )
                    alert_lines.append(
                        f"- Alert {alert.get('id')}: {alert_type}; "
                        f"created {alert.get('date_created')}; "
                        f"last triggered {alert.get('date_last_hit') or 'never'}"
                    )
            except Exception:
                alert_lines = []

        text = (
            "CourtListener exposes docket-alert endpoints for authenticated users. "
            "This app keeps research tools read-only, so it does not create alerts "
            "automatically from a model-planned search. To add mutation support, wire "
            "a separate user-confirmed action to POST /api/rest/v4/docket-alerts/."
        )
        if docket_id:
            text += f"\nRequested docket ID: {docket_id}"
            if alert_lines:
                text += "\nExisting alerts for this docket:\n" + "\n".join(alert_lines)
            else:
                text += "\nNo existing docket alerts were returned for this token and docket."

        result = dict(CourtListener.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"docket-alert-{docket_id or 'guidance'}",
                "case_name": "CourtListener docket alert guidance",
                "court": "CourtListener",
                "absolute_url": f"{CourtListener.base_url()}/api/rest/v4/docket-alerts/",
                "status": "docket alert guidance; read-only search tool",
                "date_filed": "",
                "text": text,
                "prompt_text": "[1] CourtListener docket alert guidance:",
                "ui_text": "CourtListener: docket alert guidance",
                "ui_url": f"{CourtListener.base_url()}/api/rest/v4/docket-alerts/",
                "_source_quality": "search_lead",
            }
        )
        return [result]

    @staticmethod
    def search(search_statement: str):
        search_statement = search_statement.strip()
        docket_alert_directive = re.search(r"\bdocket_alerts?\s*:\s*(.+)$", search_statement, re.I)
        if docket_alert_directive:
            return CourtListener.docket_alert_status(docket_alert_directive.group(1))

        docket_id_match = re.search(
            r"\b(?:docket_id|docket)\s*:\s*(\d+)\b",
            search_statement,
            re.I,
        )
        if docket_id_match:
            return CourtListener.get_docket_by_id(docket_id_match.group(1))

        recap_document_id_match = re.search(
            r"\b(?:recap_document_id|recap_doc_id|recap_document|recap_doc)\s*:\s*(\d+)\b",
            search_statement,
            re.I,
        )
        if recap_document_id_match:
            return CourtListener.get_recap_document_by_id(recap_document_id_match.group(1))

        recap_directive = re.search(
            r"\b(?:recap|docket_search)\s*:\s*(.+)$", search_statement, re.I
        )
        if recap_directive:
            return CourtListener.recap_search(recap_directive.group(1).strip())

        opinion_id_match = re.search(
            r"\b(?:opinion_id|opinion|id)\s*:\s*(\d+)\b",
            search_statement,
            re.I,
        )
        if opinion_id_match:
            return CourtListener.get_full_opinion_by_id(opinion_id_match.group(1))

        citation_directive = re.search(r"\bcitation\s*:\s*(.+)$", search_statement, re.I)
        if citation_directive:
            return CourtListener.citation_lookup(citation_directive.group(1).strip())

        case_directive = re.search(
            r"\b(?:case|case_name|casename)\s*:\s*(.+)$",
            search_statement,
            re.I,
        )
        if case_directive:
            return CourtListener.exact_case_lookup(case_directive.group(1).strip())

        return CourtListener.search_regular(search_statement)

    @staticmethod
    def search_regular(search_statement: str):
        """
        Runs search_statement against the CourtListener search API.
        - Returns up to COURT_LISTENER_MAX_RESULTS results.
        - Objects in list use the CourtListener.RESULTS_DATA_FORMAT template.
        """
        base_url = CourtListener.base_url()
        max_results = int(os.environ["COURT_LISTENER_MAX_RESULTS"])
        if agent_fast_search.get():
            try:
                agent_cap = int(os.environ.get("AGENT_COURT_LISTENER_MAX_RESULTS", "6"))
            except Exception:
                agent_cap = 6
            max_results = min(max_results, max(1, agent_cap))

        raw_results = None
        prepared_results = []

        filed_before = None
        filed_after = None

        # Extract date range from "search_statement":
        # This is to account for dateFiled:[X TO Y] working inconsistently
        if "dateFiled" in search_statement:
            pattern_filed_after = r"dateFiled\:\[([0-9]{4}-[0-9]{2}-[0-9]{2}) TO"

            pattern_filed_before = (
                r"dateFiled\:\[[0-9]{4}-[0-9]{2}-[0-9]{2} TO ([0-9]{4}-[0-9]{2}-[0-9]{2})\]"
            )
            try:
                filed_after = re.findall(pattern_filed_after, search_statement)[0]
                filed_after = filed_after.replace("-", "/")

                filed_before = re.findall(pattern_filed_before, search_statement)[0]
                filed_before = filed_before.replace("-", "/")
            except Exception:
                pass

        #
        # Pull search results
        #
        raw_results = CourtListener.run_search_request(
            search_statement,
            filed_after,
            filed_before,
        )

        if len(raw_results["results"]) == 0:
            fallback_statement = CourtListener.get_fallback_search_statement(search_statement)

            if fallback_statement:
                raw_results = CourtListener.run_search_request(
                    fallback_statement,
                    filed_after,
                    filed_before,
                )

        #
        # Pull opinion text for the first X results
        #
        for i in range(0, max_results):
            if i > len(raw_results["results"]) - 1:
                break

            opinion = dict(CourtListener.RESULTS_DATA_FORMAT)

            opinion_metadata = raw_results["results"][i]
            result_opinion = CourtListener.get_result_opinion_metadata(opinion_metadata)

            # Case-specific data
            opinion["id"] = result_opinion.get("id") or opinion_metadata.get("cluster_id")
            opinion["case_name"] = opinion_metadata["caseName"]
            opinion["court"] = opinion_metadata["court"]
            opinion["absolute_url"] = base_url + opinion_metadata["absolute_url"]
            opinion["status"] = opinion_metadata["status"]
            opinion["date_filed"] = opinion_metadata["dateFiled"]

            opinion["text"] = CourtListener.get_search_result_text(opinion_metadata, result_opinion)

            if not opinion["text"]:
                continue

            # Text for LLM (context intro)
            # [1] Foo v. Bar (1996) Court Name, as sourced from http://url:
            opinion["prompt_text"] = f"[{i+1}] "  # [1]
            opinion["prompt_text"] += f"{opinion['case_name']} "  # Foo v. Bar
            opinion["prompt_text"] += f"({opinion['date_filed'][0:4]}) "  # (1996)
            opinion["prompt_text"] += f"{opinion['court']}, "  # US Supreme Court
            opinion["prompt_text"] += f"as sourced from {opinion['absolute_url']}:"

            # Text for UI
            # [1] Foo v. Bar (1996), Court Name
            opinion["ui_text"] = f"[{i+1}] "  # [1]
            opinion["ui_text"] += f"{opinion['case_name']} "  # Foo v. Bar
            opinion["ui_text"] += f"({opinion['date_filed'][0:4]}), "  # (1996)
            opinion["ui_text"] += f"{opinion['court']} "  # US Supreme Court
            opinion["ui_url"] = opinion["absolute_url"]

            prepared_results.append(opinion)

        return prepared_results
