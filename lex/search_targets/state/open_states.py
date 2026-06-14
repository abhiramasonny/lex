import os
import re
from urllib.parse import quote

import requests

from ..base import SearchTarget
from .statute_rules import STATE_ALIASES, STATE_NAME_PATTERNS, STATE_ABBREVIATIONS
from ..web.web_search import WebSearch


class OpenStates(SearchTarget):
    target_id = "open_states"
    display_name = "Open States"
    description = (
        "Search Open States for state bills, legislative metadata, sponsors, actions, "
        "versions, and source links."
    )
    query_guidance = (
        "Use 'state:Texas; property tax', 'state:California; session:20252026; AB 1', "
        "or state bill/topic terms. This is metadata/source-link coverage, not state code text."
    )
    source_quality = "primary_or_database_source"
    priority = 110

    RESULTS_DATA_FORMAT = WebSearch.RESULTS_DATA_FORMAT
    API_BASE = "https://v3.openstates.org"

    @staticmethod
    def api_key() -> str:
        key = os.environ.get("OPEN_STATES_API_KEY", "").strip()
        if not key or key.startswith("PASTE_"):
            return ""
        return key

    @staticmethod
    def max_results() -> int:
        return int(os.environ.get("OPEN_STATES_MAX_RESULTS", "5"))

    @staticmethod
    def request_json(path: str, **params) -> dict:
        api_key = OpenStates.api_key()
        if not api_key:
            return {}
        params["apikey"] = api_key
        response = requests.get(
            f"{OpenStates.API_BASE}{path}",
            params=params,
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return data if isinstance(data, dict) else {}

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        search_statement = search_statement.strip()
        if not search_statement:
            return []

        if not OpenStates.api_key():
            return [
                OpenStates.config_result(
                    "Set OPEN_STATES_API_KEY to enable Open States bill lookup."
                )
            ]

        state, query = OpenStates.detect_state(search_statement)
        session, query = OpenStates.parse_directive(query, "session")
        identifier = OpenStates.parse_bill_identifier(query)

        if state and session and identifier:
            detail = OpenStates.lookup_bill(state, session, identifier)
            return [detail] if detail else []

        params = {
            "q": OpenStates.clean_query(query),
            "per_page": OpenStates.max_results(),
            "include": [
                "abstracts",
                "actions",
                "sponsorships",
                "sources",
                "documents",
                "versions",
            ],
        }
        if state:
            params["jurisdiction"] = state
        if session:
            params["session"] = session
        if identifier:
            params["identifier"] = identifier

        try:
            data = OpenStates.request_json("/bills", **params)
        except requests.HTTPError as exc:
            status = exc.response.status_code if exc.response is not None else "unknown"
            return [
                OpenStates.config_result(
                    f"Open States request failed with HTTP {status}. Check OPEN_STATES_API_KEY."
                )
            ]
        except Exception as exc:
            return [OpenStates.config_result(f"Open States request failed: {exc}")]

        return OpenStates.results_from_bills(data.get("results") or [])

    @staticmethod
    def detect_state(search_statement: str) -> tuple[str | None, str]:
        directive_state, cleaned = OpenStates.parse_directive(search_statement, "state")
        if directive_state:
            canonical = STATE_ALIASES.get(directive_state.lower())
            if canonical:
                return canonical, cleaned

        for name, pattern in STATE_NAME_PATTERNS.items():
            if pattern.search(search_statement):
                return name, search_statement

        for abbr, name in STATE_ABBREVIATIONS.items():
            if re.search(rf"\b{re.escape(abbr)}\b", search_statement):
                return name, search_statement

        return None, search_statement

    @staticmethod
    def parse_directive(search_statement: str, key: str) -> tuple[str | None, str]:
        match = re.search(
            rf"\b{re.escape(key)}\s*:\s*([^;|]+)(?:\s*[;|]\s*|$)",
            search_statement,
            re.I,
        )
        if not match:
            return None, search_statement
        value = match.group(1).strip().strip('"')
        cleaned = (search_statement[: match.start()] + search_statement[match.end() :]).strip(" ;|")
        return value, cleaned

    @staticmethod
    def parse_bill_identifier(search_statement: str) -> str | None:
        directive, _ = OpenStates.parse_directive(search_statement, "bill")
        if directive:
            return directive

        match = re.search(r"\b([A-Z]{1,4}\s*[0-9]{1,5}[A-Z]?)\b", search_statement)
        if match:
            return re.sub(r"\s+", " ", match.group(1)).strip()
        return None

    @staticmethod
    def clean_query(query: str) -> str:
        query = re.sub(r"\b[A-Z]{1,4}\s*[0-9]{1,5}[A-Z]?\b", " ", query)
        query = re.sub(r"\s+", " ", query).strip(" ;|")
        return query

    @staticmethod
    def lookup_bill(state: str, session: str, identifier: str) -> dict | None:
        data = OpenStates.request_json(
            f"/bills/{quote(state)}/{quote(session)}/{quote(identifier)}",
            include=[
                "abstracts",
                "actions",
                "sponsorships",
                "sources",
                "documents",
                "versions",
                "votes",
                "related_bills",
            ],
        )
        return OpenStates.result_from_bill(data, 1) if data.get("id") else None

    @staticmethod
    def results_from_bills(items: list[dict]) -> list[dict]:
        results = []
        for item in items[: OpenStates.max_results()]:
            try:
                results.append(OpenStates.result_from_bill(item, len(results) + 1))
            except Exception:
                continue
        return results

    @staticmethod
    def result_from_bill(bill: dict, index: int) -> dict:
        title = bill.get("title") or bill.get("identifier") or "Open States bill"
        jurisdiction = (bill.get("jurisdiction") or {}).get("name") or "Open States"
        identifier = bill.get("identifier") or bill.get("id") or f"open-states-{index}"
        url = bill.get("openstates_url") or "https://openstates.org"
        text = OpenStates.bill_text(bill)
        status_parts = [
            jurisdiction,
            bill.get("session"),
            identifier,
            bill.get("latest_action_date"),
            bill.get("latest_action_description"),
        ]
        status = "; ".join(str(part) for part in status_parts if part)

        result = dict(OpenStates.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": bill.get("id") or identifier,
                "case_name": title,
                "court": jurisdiction,
                "absolute_url": url,
                "status": status,
                "date_filed": bill.get("first_action_date") or bill.get("latest_action_date") or "",
                "text": text,
                "prompt_text": f"[{index}] {identifier} - {title}, Open States metadata at {url}:",
                "ui_text": f"Open States: [{index}] {identifier} - {title}",
                "ui_url": url,
                "_source_quality": "primary_or_database_source",
            }
        )
        return result

    @staticmethod
    def bill_text(bill: dict) -> str:
        parts = [
            bill.get("title"),
            f"Identifier: {bill.get('identifier')}",
            f"Session: {bill.get('session')}",
            f"Jurisdiction: {(bill.get('jurisdiction') or {}).get('name')}",
            f"Latest action: {bill.get('latest_action_date')} - {bill.get('latest_action_description')}",
        ]

        abstracts = bill.get("abstracts") or []
        for abstract in abstracts[:3]:
            if abstract.get("abstract"):
                parts.append(
                    f"Abstract ({abstract.get('note', 'summary')}): {abstract.get('abstract')}"
                )

        sponsorships = bill.get("sponsorships") or []
        sponsors = []
        for sponsorship in sponsorships[:8]:
            person = sponsorship.get("person") or {}
            name = person.get("name") or person.get("full_name")
            if name:
                sponsors.append(name)
        if sponsors:
            parts.append("Sponsors: " + "; ".join(sponsors))

        actions = bill.get("actions") or []
        if actions:
            parts.append("Actions:")
            for action in actions[-12:]:
                parts.append(f"- {action.get('date')}: {action.get('description')}")

        for label, key in [
            ("Sources", "sources"),
            ("Documents", "documents"),
            ("Versions", "versions"),
        ]:
            links = bill.get(key) or []
            if links:
                parts.append(f"{label}:")
                for link in links[:8]:
                    name = link.get("note") or link.get("name") or link.get("date") or "link"
                    url = link.get("url")
                    if url:
                        parts.append(f"- {name}: {url}")

        return "\n".join(str(part) for part in parts if part)

    @staticmethod
    def config_result(message: str) -> dict:
        result = dict(OpenStates.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": "open-states-config",
                "case_name": "Open States configuration required",
                "court": "Open States",
                "absolute_url": "https://v3.openstates.org",
                "status": "configuration required",
                "date_filed": "",
                "text": message,
                "prompt_text": "[1] Open States configuration note:",
                "ui_text": "Open States: configuration required",
                "ui_url": "https://v3.openstates.org",
                "_source_quality": "search_lead",
            }
        )
        return result
