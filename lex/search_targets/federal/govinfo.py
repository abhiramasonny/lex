import os
import re
from urllib.parse import urlparse, urlunparse, urlencode

import html2text
import requests

from ..base import SearchTarget
from ..web.web_search import WebSearch


class GovInfo(SearchTarget):
    target_id = "govinfo"
    display_name = "GovInfo"
    description = (
        "Search official GovInfo packages and granules for U.S. Code, Statutes at Large, "
        "CFR annual editions, Federal Register packages, public laws, and bills."
    )
    query_guidance = (
        "Use exact federal source queries such as '42 U.S.C. §1983', "
        "'collection:USCODE; title 42 section 1983', 'Public Law 118-1', "
        "or package_id/granule_id directives when known."
    )
    source_quality = "primary_or_database_source"
    priority = 70

    RESULTS_DATA_FORMAT = WebSearch.RESULTS_DATA_FORMAT

    COLLECTION_HINTS = {
        "USCODE": [r"\bu\.?s\.?c\.?\b", r"\bunited states code\b"],
        "CFR": [r"\bc\.?f\.?r\.?\b", r"\bcode of federal regulations\b"],
        "FR": [r"\bfederal register\b", r"\bfr\b"],
        "STATUTE": [r"\bstat(?:utes?)?\s+at\s+large\b"],
        "PLAW": [r"\bpublic law\b", r"\bpub\.?\s*l\.?\b", r"\bpl\s+\d"],
        "BILLS": [r"\bh\.?\s*r\.?\s*\d+\b", r"\bs\.?\s*\d+\b", r"\bbill\b"],
    }

    @staticmethod
    def api_base() -> str:
        return os.environ.get("GOVINFO_API_BASE", "https://api.govinfo.gov").rstrip("/")

    @staticmethod
    def api_key() -> str:
        key = os.environ.get("GOVINFO_API_KEY", "DEMO_KEY").strip()
        if not key or key.startswith("PASTE_"):
            return "DEMO_KEY"
        return key

    @staticmethod
    def max_results() -> int:
        return int(os.environ.get("GOVINFO_MAX_RESULTS", "5"))

    @staticmethod
    def with_api_key(url: str) -> str:
        parsed = urlparse(url)
        query = parsed.query
        separator = "&" if query else ""
        query = f"{query}{separator}{urlencode({'api_key': GovInfo.api_key()})}"
        return urlunparse(parsed._replace(query=query))

    @staticmethod
    def request_json(method: str, url: str, **kwargs) -> dict:
        response = requests.request(
            method,
            GovInfo.with_api_key(url),
            timeout=kwargs.pop("timeout", 20),
            **kwargs,
        )
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        search_statement = search_statement.strip()
        if not search_statement:
            return []

        package_id, granule_id = GovInfo.parse_package_granule(search_statement)
        if package_id:
            result = GovInfo.fetch_package_or_granule(package_id, granule_id)
            return [result] if result else []

        collection, query = GovInfo.parse_collection(search_statement)
        if not collection:
            collection = GovInfo.infer_collection(search_statement)
        if collection and f"collection:{collection}" not in query:
            query = f"collection:{collection} {GovInfo.normalize_exact_citation_terms(query)}"
        else:
            query = GovInfo.normalize_exact_citation_terms(query)

        payload = {
            "query": query,
            "pageSize": str(GovInfo.max_results()),
            "offsetMark": "*",
            "sorts": [{"field": "score", "sortOrder": "DESC"}],
        }
        data = GovInfo.request_json("POST", f"{GovInfo.api_base()}/search", json=payload)
        return GovInfo.results_from_search(data.get("results") or [])

    @staticmethod
    def parse_package_granule(search_statement: str) -> tuple[str | None, str | None]:
        package_match = re.search(
            r"\bpackage(?:_id)?\s*:\s*([A-Za-z0-9_.-]+)", search_statement, re.I
        )
        if not package_match:
            return None, None

        granule_match = re.search(
            r"\bgranule(?:_id)?\s*:\s*([A-Za-z0-9_.-]+)",
            search_statement,
            re.I,
        )
        return package_match.group(1), granule_match.group(1) if granule_match else None

    @staticmethod
    def parse_collection(search_statement: str) -> tuple[str | None, str]:
        match = re.search(
            r"\bcollection\s*:\s*([A-Za-z0-9_-]+)\s*(?:;|\|)?", search_statement, re.I
        )
        if not match:
            return None, search_statement

        collection = match.group(1).upper()
        cleaned = (search_statement[: match.start()] + search_statement[match.end() :]).strip(" ;|")
        return collection, cleaned or search_statement

    @staticmethod
    def infer_collection(search_statement: str) -> str | None:
        lowered = search_statement.lower()
        for collection, patterns in GovInfo.COLLECTION_HINTS.items():
            if any(re.search(pattern, lowered, re.I) for pattern in patterns):
                return collection
        return None

    @staticmethod
    def normalize_exact_citation_terms(query: str) -> str:
        usc = re.search(
            r"\b(\d+)\s+u\.?s\.?c\.?\s*(?:§|sec(?:tion)?\.?)?\s*(\d+[A-Za-z0-9.-]*)",
            query,
            re.I,
        )
        if usc:
            return f'title {usc.group(1)} section {usc.group(2)} "{query}"'

        cfr = re.search(
            r"\b(\d+)\s+c\.?f\.?r\.?\s*(?:§|sec(?:tion)?\.?)?\s*(\d+[A-Za-z0-9.-]*)",
            query,
            re.I,
        )
        if cfr:
            part = cfr.group(2).split(".")[0]
            return f'title {cfr.group(1)} part {part} section {cfr.group(2)} "{query}"'

        public_law = re.search(r"\b(?:public law|pub\.?\s*l\.?)\s*(\d+)[-–](\d+)\b", query, re.I)
        if public_law:
            return f'"Public Law {public_law.group(1)}-{public_law.group(2)}" {query}'

        return query

    @staticmethod
    def fetch_package_or_granule(package_id: str, granule_id: str | None = None) -> dict | None:
        if granule_id:
            summary_url = (
                f"{GovInfo.api_base()}/packages/{package_id}/granules/{granule_id}/summary"
            )
        else:
            summary_url = f"{GovInfo.api_base()}/packages/{package_id}/summary"

        summary = GovInfo.request_json("GET", summary_url)
        if not summary:
            return None

        item = {
            "title": summary.get("title") or summary.get("packageId") or package_id,
            "packageId": summary.get("packageId") or package_id,
            "granuleId": summary.get("granuleId") or granule_id,
            "collectionCode": summary.get("collectionCode") or summary.get("collectionName") or "",
            "dateIssued": summary.get("dateIssued") or "",
            "lastModified": summary.get("lastModified") or "",
            "download": summary.get("download") or {},
            "resultLink": summary_url,
            "detailsLink": summary.get("detailsLink") or "",
            "_summary": summary,
        }
        return GovInfo.result_from_item(item, 1)

    @staticmethod
    def results_from_search(items: list[dict]) -> list[dict]:
        results = []
        for item in items[: GovInfo.max_results()]:
            try:
                result = GovInfo.result_from_item(item, len(results) + 1)
            except Exception:
                continue
            if result:
                results.append(result)
        return results

    @staticmethod
    def result_from_item(item: dict, index: int) -> dict:
        title = (
            item.get("title") or item.get("granuleId") or item.get("packageId") or "GovInfo result"
        )
        package_id = item.get("packageId") or ""
        granule_id = item.get("granuleId") or ""
        collection = item.get("collectionCode") or ""
        date_issued = item.get("dateIssued") or item.get("lastModified") or ""
        details_url = (
            item.get("detailsLink")
            or GovInfo.details_url(package_id, granule_id)
            or item.get("resultLink")
            or GovInfo.api_base()
        )
        download = item.get("download") or {}
        text = GovInfo.fetch_best_text(download, item)
        if not text:
            text = GovInfo.summary_text(item)

        status = f"GovInfo {collection or 'package'}"
        if package_id:
            status += f"; package {package_id}"
        if granule_id:
            status += f"; granule {granule_id}"
        if date_issued:
            status += f"; issued {date_issued[:10]}"

        result = dict(GovInfo.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": granule_id or package_id or f"govinfo-{index}",
                "case_name": title,
                "court": "GovInfo",
                "absolute_url": details_url,
                "status": status,
                "date_filed": date_issued[:10],
                "text": text,
                "prompt_text": f"[{index}] {title}, official GovInfo source at {details_url}:",
                "ui_text": f"GovInfo: [{index}] {title}",
                "ui_url": details_url,
                "_source_quality": (
                    "primary_law_exact" if len(text) > 800 else "primary_or_database_source"
                ),
            }
        )
        return result

    @staticmethod
    def details_url(package_id: str, granule_id: str | None = None) -> str:
        if not package_id:
            return ""
        if granule_id:
            return f"https://www.govinfo.gov/app/details/{package_id}/{granule_id}"
        return f"https://www.govinfo.gov/app/details/{package_id}"

    @staticmethod
    def fetch_best_text(download: dict, item: dict) -> str:
        for key in ["txtLink", "xmlLink", "htmLink", "modsLink"]:
            url = download.get(key)
            if not url:
                continue
            text = GovInfo.fetch_download_text(url)
            if text:
                return GovInfo.clean_text(text)

        pdf_url = download.get("pdfLink")
        if pdf_url:
            return GovInfo.fetch_download_text(pdf_url)

        result_link = item.get("resultLink")
        if result_link:
            try:
                summary = GovInfo.request_json("GET", result_link)
                return GovInfo.summary_text(summary)
            except Exception:
                return ""

        return ""

    @staticmethod
    def fetch_download_text(url: str) -> str:
        response = requests.get(GovInfo.with_api_key(url), timeout=25)
        response.raise_for_status()
        content_type = response.headers.get("content-type", "").lower()
        content = response.content

        if "pdf" in content_type or url.lower().endswith("/pdf"):
            return WebSearch.extract_pdf_text(content)

        text = content.decode(response.encoding or "utf-8", errors="ignore")
        if "html" in content_type or re.search(r"<html|<body|<p\b|<span\b", text[:2000], re.I):
            return html2text.html2text(text)

        if "xml" in content_type or text.lstrip().startswith("<"):
            return WebSearch.clean_extracted_text(re.sub(r"<[^>]+>", " ", text))

        return text

    @staticmethod
    def summary_text(item: dict) -> str:
        parts = []
        summary = item.get("_summary") if isinstance(item.get("_summary"), dict) else item
        for key in [
            "title",
            "heading",
            "collectionName",
            "collectionCode",
            "packageId",
            "granuleId",
            "dateIssued",
            "lastModified",
            "governmentAuthor",
        ]:
            value = summary.get(key)
            if isinstance(value, list):
                value = ", ".join(str(part) for part in value)
            if value:
                parts.append(f"{key}: {value}")
        return "\n".join(parts)

    @staticmethod
    def clean_text(value: str) -> str:
        value = re.sub(r"\r\n?", "\n", value or "")
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        return value.strip()[: int(os.environ.get("GOVINFO_MAX_TEXT_CHARS", "60000"))]
