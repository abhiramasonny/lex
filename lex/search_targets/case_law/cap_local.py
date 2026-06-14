import os
import re
from pathlib import Path

from lex.indexes.cap_vector import CapIndexError, search_index

from ..base import SearchTarget
from .courtlistener import CourtListener, CourtListenerAPIError
from ..web.web_search import WebSearch


class CapLocal(SearchTarget):
    target_id = "cap_local"
    display_name = "CAP Local Mirror"
    description = "Search the local CAP corpus for older and canonical reported cases."
    query_guidance = "Focused case-law query using party names, doctrine, facts, or citation terms."
    source_quality = "primary_or_database_source"
    priority = 10

    RESULTS_DATA_FORMAT = {
        "id": "",
        "case_name": "",
        "court": "",
        "absolute_url": "",
        "status": "",
        "date_filed": "",
        "text": "",
        "prompt_text": "",
        "ui_text": "",
        "ui_url": "",
    }

    @staticmethod
    def search(search_statement: str):
        db_path = Path(os.environ.get("CAP_INDEX_DB_PATH", "data/indexes/cap/cap.sqlite3"))
        max_results = int(os.environ.get("CAP_INDEX_MAX_RESULTS", "5"))
        fts_candidates = int(os.environ.get("CAP_INDEX_FTS_CANDIDATES", "80"))

        try:
            local_results = search_index(
                search_statement,
                db_path=db_path,
                max_results=max_results,
                fts_candidates=fts_candidates,
            )
        except CapIndexError:
            raise

        if not CapLocal.should_use_internet_fallback(search_statement, local_results):
            return CapLocal.renumber_results(local_results)

        important_terms = CapLocal.important_terms(search_statement)
        internet_results = CapLocal.filter_results_by_terms(
            CapLocal.search_internet(search_statement),
            important_terms,
        )
        web_results = CapLocal.filter_results_by_terms(
            CapLocal.search_web(search_statement),
            important_terms,
        )
        internet_results = internet_results + web_results

        if internet_results:
            if CapLocal.internet_results_should_replace_local(search_statement, local_results):
                return CapLocal.renumber_results(internet_results)

            return CapLocal.renumber_results(internet_results + local_results)

        return CapLocal.renumber_results(local_results)

    @staticmethod
    def should_use_internet_fallback(search_statement: str, local_results: list[dict]) -> bool:
        enabled = os.environ.get("CAP_LOCAL_INTERNET_FALLBACK", "true").lower()

        if enabled not in {"1", "true", "yes"}:
            return False

        if not local_results:
            return True

        if CapLocal.references_newer_material(search_statement):
            return True

        parties = CapLocal.extract_case_parties(search_statement)
        if parties and not CapLocal.case_name_matches_parties(
            local_results[0]["case_name"],
            parties,
        ):
            return True

        if CapLocal.has_missing_specific_terms(search_statement, local_results):
            return True

        min_score = float(os.environ.get("CAP_LOCAL_INTERNET_FALLBACK_MIN_SCORE", "0.05"))
        top_score = float(local_results[0].get("score") or 0)

        return top_score < min_score

    @staticmethod
    def has_missing_specific_terms(search_statement: str, local_results: list[dict]) -> bool:
        specific_terms = CapLocal.important_terms(search_statement)

        if not specific_terms:
            return False

        haystack = " ".join(
            " ".join(
                [
                    result.get("case_name", ""),
                    result.get("court", ""),
                    result.get("text", "")[:1200],
                ]
            )
            for result in local_results[:3]
        ).lower()

        return any(term not in haystack for term in specific_terms)

    @staticmethod
    def important_terms(search_statement: str) -> list[str]:
        generic_terms = {
            "about",
            "case",
            "cases",
            "court",
            "know",
            "lawsuit",
            "lawsuits",
            "legal",
            "litigation",
            "what",
        }
        terms = []

        for token in re.findall(r"\b[a-zA-Z][a-zA-Z0-9]{2,}\b", search_statement):
            normalized = token.lower()
            if normalized in generic_terms:
                continue
            if normalized not in terms:
                terms.append(normalized)

        return terms[:4]

    @staticmethod
    def references_newer_material(search_statement: str) -> bool:
        for year in re.findall(r"\b(20[2-9][0-9])\b", search_statement):
            if int(year) > 2019:
                return True

        return False

    @staticmethod
    def extract_case_parties(search_statement: str) -> tuple[str, str] | None:
        match = re.search(
            r"\b([A-Za-z][A-Za-z0-9'.& -]{1,80}?)\s+v\.?\s+" r"([A-Za-z][A-Za-z0-9'.& -]{1,80})",
            search_statement,
        )

        if not match:
            return None

        return (CapLocal.normalize_party(match.group(1)), CapLocal.normalize_party(match.group(2)))

    @staticmethod
    def normalize_party(value: str) -> str:
        value = re.sub(
            r"\b(inc|corp|co|company|llc|ltd|the|state|united states)\b",
            "",
            value,
            flags=re.I,
        )
        value = re.sub(r"[^a-z0-9 ]+", " ", value.lower())
        value = re.sub(r"\s+", " ", value).strip()
        return value

    @staticmethod
    def case_name_matches_parties(case_name: str, parties: tuple[str, str]) -> bool:
        normalized_name = CapLocal.normalize_party(case_name)

        return all(
            party and any(token in normalized_name for token in party.split()[:3])
            for party in parties
        )

    @staticmethod
    def search_internet(search_statement: str) -> list[dict]:
        max_results = int(os.environ.get("CAP_LOCAL_INTERNET_FALLBACK_MAX_RESULTS", "3"))

        try:
            results = CourtListener.search(search_statement)
        except CourtListenerAPIError:
            return []

        for result in results[:max_results]:
            result["status"] = f"internet fallback: {result.get('status', '')}".strip()
            result["ui_text"] = f"Web: {result['ui_text']}"
            result["prompt_text"] = result["prompt_text"].replace(
                "as sourced from",
                "as sourced from CourtListener on the internet at",
                1,
            )

        return results[:max_results]

    @staticmethod
    def search_web(search_statement: str) -> list[dict]:
        enabled = os.environ.get("CAP_LOCAL_WEB_FALLBACK", "true").lower()

        if enabled not in {"1", "true", "yes"}:
            return []

        max_results = int(os.environ.get("CAP_LOCAL_WEB_FALLBACK_MAX_RESULTS", "4"))

        try:
            return WebSearch.search(search_statement, max_results=max_results)
        except Exception:
            return []

    @staticmethod
    def filter_results_by_terms(results: list[dict], terms: list[str]) -> list[dict]:
        if not terms:
            return results

        filtered_results = []
        for result in results:
            haystack = " ".join(
                [
                    result.get("case_name", ""),
                    result.get("court", ""),
                    result.get("absolute_url", ""),
                    result.get("text", ""),
                ]
            ).lower()

            if all(term in haystack for term in terms):
                filtered_results.append(result)

        return filtered_results

    @staticmethod
    def internet_results_should_replace_local(
        search_statement: str,
        local_results: list[dict],
    ) -> bool:
        if not local_results:
            return True

        if CapLocal.references_newer_material(search_statement):
            return True

        parties = CapLocal.extract_case_parties(search_statement)
        if parties and not CapLocal.case_name_matches_parties(
            local_results[0]["case_name"],
            parties,
        ):
            return True

        return CapLocal.has_missing_specific_terms(search_statement, local_results)

    @staticmethod
    def renumber_results(results: list[dict]) -> list[dict]:
        for index, result in enumerate(results, start=1):
            for key in ["prompt_text", "ui_text"]:
                result[key] = re.sub(r"^(Web: )?\[\d+\]", f"\\1[{index}]", result[key])

        return results
