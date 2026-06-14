import os
import re

import requests

from ..base import SearchTarget
from ..web.web_search import WebSearch


class FederalRegister(SearchTarget):
    target_id = "federal_register"
    display_name = "Federal Register"
    description = (
        "Search official Federal Register proposed rules, final rules, notices, agency "
        "actions, docket/RIN metadata, and exact document numbers."
    )
    query_guidance = (
        "Use terms plus type hints, e.g. 'proposed rule FTC noncompete', "
        "'final rule firearms export controls', 'notice PTO climate', or "
        "'document:2025-06701'."
    )
    source_quality = "primary_or_database_source"
    priority = 80

    RESULTS_DATA_FORMAT = WebSearch.RESULTS_DATA_FORMAT
    API_BASE = "https://www.federalregister.gov/api/v1"

    TYPE_ALIASES = {
        "proposed rule": "PRORULE",
        "notice of proposed rulemaking": "PRORULE",
        "nprm": "PRORULE",
        "final rule": "RULE",
        "rule": "RULE",
        "notice": "NOTICE",
        "presidential document": "PRESDOCU",
    }

    @staticmethod
    def max_results() -> int:
        return int(os.environ.get("FEDERAL_REGISTER_MAX_RESULTS", "5"))

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        search_statement = search_statement.strip()
        if not search_statement:
            return []

        document_number = FederalRegister.parse_document_number(search_statement)
        if document_number:
            return FederalRegister.lookup_document(document_number)

        params = {
            "per_page": FederalRegister.max_results(),
            "conditions[term]": FederalRegister.clean_query(search_statement),
            "order": "newest",
        }
        document_type = FederalRegister.detect_document_type(search_statement)
        if document_type:
            params["conditions[type][]"] = document_type

        response = requests.get(
            f"{FederalRegister.API_BASE}/documents.json",
            params=params,
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return FederalRegister.results_from_documents(data.get("results") or [])

    @staticmethod
    def parse_document_number(search_statement: str) -> str | None:
        match = re.search(
            r"\b(?:document(?:_number)?|frdoc)\s*:\s*([0-9]{4}-[0-9]{5})\b", search_statement, re.I
        )
        if match:
            return match.group(1)

        match = re.search(r"\b[12][0-9]{3}-[0-9]{5}\b", search_statement)
        return match.group(0) if match else None

    @staticmethod
    def clean_query(search_statement: str) -> str:
        query = re.sub(
            r"\b(?:final rule|proposed rule|notice|nprm)\b", " ", search_statement, flags=re.I
        )
        query = re.sub(r"\s+", " ", query).strip(" ;|")
        return query or search_statement

    @staticmethod
    def detect_document_type(search_statement: str) -> str | None:
        lowered = search_statement.lower()
        for label, value in FederalRegister.TYPE_ALIASES.items():
            if label in lowered:
                return value
        return None

    @staticmethod
    def lookup_document(document_number: str) -> list[dict]:
        response = requests.get(
            f"{FederalRegister.API_BASE}/documents/{document_number}.json",
            timeout=20,
        )
        response.raise_for_status()
        return [FederalRegister.result_from_document(response.json(), 1)]

    @staticmethod
    def results_from_documents(items: list[dict]) -> list[dict]:
        results = []
        for item in items[: FederalRegister.max_results()]:
            try:
                detail = FederalRegister.fetch_detail(item)
                results.append(
                    FederalRegister.result_from_document(detail or item, len(results) + 1)
                )
            except Exception:
                results.append(FederalRegister.result_from_document(item, len(results) + 1))
        return results

    @staticmethod
    def fetch_detail(item: dict) -> dict:
        document_number = item.get("document_number")
        if not document_number:
            return {}
        response = requests.get(
            f"{FederalRegister.API_BASE}/documents/{document_number}.json",
            timeout=15,
        )
        response.raise_for_status()
        return response.json()

    @staticmethod
    def result_from_document(item: dict, index: int) -> dict:
        title = item.get("title") or item.get("document_number") or "Federal Register document"
        document_number = item.get("document_number") or f"federal-register-{index}"
        html_url = item.get("html_url") or item.get("json_url") or "https://www.federalregister.gov"
        publication_date = item.get("publication_date") or ""
        agencies = ", ".join(
            agency.get("name") or agency.get("raw_name") or ""
            for agency in item.get("agencies") or []
            if agency.get("name") or agency.get("raw_name")
        )
        text = FederalRegister.fetch_document_text(item)
        if not text:
            text = FederalRegister.summary_text(item)

        status_parts = [
            item.get("type") or "Federal Register document",
            item.get("citation"),
            f"document {document_number}",
            publication_date,
            agencies,
        ]
        status = "; ".join(str(part) for part in status_parts if part)

        result = dict(FederalRegister.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": document_number,
                "case_name": title,
                "court": "Federal Register",
                "absolute_url": html_url,
                "status": status,
                "date_filed": publication_date,
                "text": text[: int(os.environ.get("FEDERAL_REGISTER_MAX_TEXT_CHARS", "60000"))],
                "prompt_text": (
                    f"[{index}] {title}, official Federal Register document at {html_url}:"
                ),
                "ui_text": f"Federal Register: [{index}] {title}",
                "ui_url": html_url,
                "_source_quality": "primary_law_exact" if text else "primary_or_database_source",
            }
        )
        return result

    @staticmethod
    def fetch_document_text(item: dict) -> str:
        for key in ["raw_text_url", "body_html_url", "full_text_xml_url"]:
            url = item.get(key)
            if not url:
                continue
            try:
                response = requests.get(url, timeout=20)
                response.raise_for_status()
                if key == "body_html_url":
                    return WebSearch.extract_html_text(response.text)
                if key == "full_text_xml_url":
                    return WebSearch.clean_extracted_text(re.sub(r"<[^>]+>", " ", response.text))
                return WebSearch.clean_extracted_text(response.text)
            except Exception:
                continue
        return ""

    @staticmethod
    def summary_text(item: dict) -> str:
        parts = [
            item.get("title"),
            item.get("abstract"),
            item.get("action"),
            item.get("dates"),
            item.get("excerpts"),
        ]
        text = "\n\n".join(str(part) for part in parts if part)
        text = re.sub(r"<[^>]+>", " ", text)
        return WebSearch.clean_extracted_text(text)
