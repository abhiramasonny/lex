import os
import re

from ..base import SearchTarget
from ..case_law.courtlistener import CourtListener, CourtListenerAPIError
from ..web.web_search import WebSearch


class LawFirmAnalysis(SearchTarget):
    target_id = "law_firm_analysis"
    display_name = "Law Firm + Lawyer Analysis"
    description = (
        "Research law firms, legal organizations, practice groups, and individual "
        "lawyers across bios, representative matters, CourtListener opinions, "
        "RECAP dockets, public filings, news, sanctions, discipline, conflicts, "
        "and other reputation/risk signals."
    )
    query_guidance = (
        'Use firm:"Firm or legal organization"; lawyer:"Lawyer Name"; '
        'context:"practice, client, jurisdiction, issue, matter, or legal work". '
        "Also accepts person-from-organization queries and plain legal-market "
        "research queries."
    )
    use_when = (
        "Use only when the user is researching a real law firm, legal employer, "
        "practice group, lawyer, judge, legal professional, or legal organization's "
        "matters, reputation, clients, discipline, conflicts, or litigation track record."
    )
    avoid_when = (
        "Do not use for ordinary legal hypotheticals, probate or inheritance fact "
        "patterns, fictional people, beneficiaries, family members, companies, "
        "non-lawyer individuals, or legal doctrine questions unless the request is "
        "specifically about a lawyer/law firm/legal organization's track record."
    )
    source_quality = "search_lead"
    priority = 115
    fallback_web_on_error = True

    RESULTS_DATA_FORMAT = WebSearch.RESULTS_DATA_FORMAT

    @staticmethod
    def max_results_per_lane() -> int:
        return int(os.environ.get("LAW_FIRM_ANALYSIS_MAX_RESULTS_PER_LANE", "3"))

    @staticmethod
    def max_total_results() -> int:
        return int(os.environ.get("LAW_FIRM_ANALYSIS_MAX_TOTAL_RESULTS", "18"))

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        criteria = LawFirmAnalysis.parse_criteria(search_statement)
        if not criteria["entity"]:
            return []

        lanes = LawFirmAnalysis.build_lanes(criteria)
        results = [LawFirmAnalysis.scope_result(criteria, lanes)]

        for lane in lanes:
            if len(results) >= LawFirmAnalysis.max_total_results():
                break

            try:
                lane_results = LawFirmAnalysis.run_lane(lane)
            except Exception as exc:
                lane_results = [LawFirmAnalysis.error_result(lane, exc)]

            for result in lane_results:
                if len(results) >= LawFirmAnalysis.max_total_results():
                    break
                prepared = LawFirmAnalysis.prepare_result(result, lane, len(results) + 1)
                if prepared:
                    results.append(prepared)

        return LawFirmAnalysis.dedupe_results(results)[: LawFirmAnalysis.max_total_results()]

    @staticmethod
    def parse_criteria(search_statement: str) -> dict:
        query = re.sub(r"\s+", " ", str(search_statement or "")).strip()
        fields = {
            "firm": "",
            "lawyer": "",
            "context": "",
            "jurisdiction": "",
            "practice": "",
        }

        for key in list(fields):
            value, query = LawFirmAnalysis.extract_directive(query, key)
            fields[key] = value

        value, query = LawFirmAnalysis.extract_directive(query, "lawfirm")
        fields["firm"] = fields["firm"] or value
        value, query = LawFirmAnalysis.extract_directive(query, "law_firm")
        fields["firm"] = fields["firm"] or value
        value, query = LawFirmAnalysis.extract_directive(query, "attorney")
        fields["lawyer"] = fields["lawyer"] or value

        if not fields["lawyer"] and not fields["firm"]:
            lawyer, firm, remaining = LawFirmAnalysis.parse_person_at_firm(query)
            fields["lawyer"] = lawyer
            fields["firm"] = firm
            query = remaining or query

        context_parts = [fields["context"], fields["practice"], fields["jurisdiction"], query]
        context = " ".join(part for part in context_parts if part).strip()
        entity_parts = [fields["lawyer"], fields["firm"]]
        entity = " ".join(part for part in entity_parts if part).strip() or query

        fields.update(
            {
                "raw": search_statement,
                "query": query,
                "context": context,
                "entity": entity,
            }
        )
        return fields

    @staticmethod
    def extract_directive(query: str, key: str) -> tuple[str, str]:
        pattern = rf"\b{re.escape(key)}\s*:\s*(\"[^\"]+\"|[^;|]+)(?:\s*[;|]\s*|$)"
        match = re.search(pattern, query, flags=re.I)
        if not match:
            return "", query

        value = match.group(1).strip().strip('"')
        cleaned = (query[: match.start()] + query[match.end() :]).strip(" ;|")
        return value, cleaned

    @staticmethod
    def parse_person_at_firm(query: str) -> tuple[str, str, str]:
        match = re.search(
            r"^([A-Z][A-Za-z .'-]{2,80})\s+(?:at|from|of)\s+([A-Z][A-Za-z0-9 .,&'-]{2,100})(?:\s*[,;|]\s*(.*))?$",
            query,
        )
        if not match:
            return "", "", query

        return match.group(1).strip(), match.group(2).strip(), (match.group(3) or "").strip()

    @staticmethod
    def quoted(value: str) -> str:
        value = re.sub(r"\s+", " ", str(value or "")).strip().replace('"', "")
        return f'"{value}"' if value else ""

    @staticmethod
    def build_lanes(criteria: dict) -> list[dict]:
        firm = LawFirmAnalysis.quoted(criteria["firm"])
        lawyer = LawFirmAnalysis.quoted(criteria["lawyer"])
        entity = LawFirmAnalysis.quoted(criteria["entity"])
        context = criteria["context"]
        firm_or_entity = firm or entity
        lawyer_or_entity = lawyer or entity
        both = " ".join(part for part in [lawyer, firm] if part).strip() or entity
        context_suffix = f" {context}" if context else ""

        lanes = [
            {
                "name": "official_profiles",
                "kind": "web",
                "status": "law firm/lawyer analysis; official profiles and biographies",
                "query": (
                    f"{both}{context_suffix} lawyer attorney law firm bio profile "
                    "representative matters practice"
                ),
            },
            {
                "name": "representative_matters",
                "kind": "web",
                "status": "law firm/lawyer analysis; representative matters and public matters",
                "query": (
                    f"{both}{context_suffix} representative matters represented counsel "
                    "litigation deal arbitration trial appellate"
                ),
            },
            {
                "name": "recap_dockets",
                "kind": "recap",
                "status": "law firm/lawyer analysis; CourtListener RECAP docket and attorney hits",
                "query": f"{both}{context_suffix}".strip(),
            },
            {
                "name": "opinions",
                "kind": "courtlistener",
                "status": "law firm/lawyer analysis; CourtListener opinion mentions",
                "query": f"{lawyer_or_entity}{context_suffix}".strip(),
            },
            {
                "name": "public_records_news",
                "kind": "web",
                "status": "law firm/lawyer analysis; public litigation records and news",
                "query": (
                    f"{both}{context_suffix} court docket complaint motion order settlement "
                    "verdict judgment client"
                ),
            },
            {
                "name": "risk_signals",
                "kind": "web",
                "status": "law firm/lawyer analysis; sanctions discipline conflicts and risk signals",
                "query": (
                    f"{firm_or_entity}{context_suffix} sanctions discipline disqualification "
                    "conflict malpractice ethics court"
                ),
            },
        ]

        return [lane for lane in lanes if lane["query"].strip()]

    @staticmethod
    def run_lane(lane: dict) -> list[dict]:
        max_results = LawFirmAnalysis.max_results_per_lane()
        kind = lane["kind"]

        if kind == "web":
            return WebSearch.search(
                lane["query"],
                max_results=max_results,
                raw_query=True,
                status=lane["status"],
            )

        if kind == "recap":
            try:
                return CourtListener.recap_search(lane["query"])[:max_results]
            except CourtListenerAPIError:
                return WebSearch.search(
                    f"{lane['query']} docket attorney counsel site:law.justia.com OR site:govinfo.gov",
                    max_results=max_results,
                    raw_query=True,
                    status=f"{lane['status']}; public-web fallback",
                )

        if kind == "courtlistener":
            try:
                return CourtListener.search_regular(lane["query"])[:max_results]
            except CourtListenerAPIError:
                return WebSearch.search(
                    f"{lane['query']} opinion court counsel attorney",
                    max_results=max_results,
                    raw_query=True,
                    status=f"{lane['status']}; public-web fallback",
                )

        return []

    @staticmethod
    def prepare_result(result: dict, lane: dict, index: int) -> dict:
        if not isinstance(result, dict):
            return {}

        prepared = dict(result)
        prepared["_law_firm_analysis_lane"] = lane["name"]
        prepared["_search_statement"] = lane["query"]

        if not prepared.get("status"):
            prepared["status"] = lane["status"]
        elif lane["status"] not in prepared["status"]:
            prepared["status"] = f"{lane['status']}; {prepared['status']}"

        if not prepared.get("_source_quality") and lane["kind"] in {"recap", "courtlistener"}:
            prepared["_source_quality"] = "primary_or_database_source"

        title = prepared.get("case_name") or prepared.get("ui_text") or lane["name"]
        prepared["prompt_text"] = (
            f"[{index}] {title}, {lane['status']} at "
            f"{prepared.get('ui_url') or prepared.get('absolute_url')}:"
        )
        prepared["ui_text"] = f"Law firm analysis: [{index}] {title}"

        return prepared

    @staticmethod
    def scope_result(criteria: dict, lanes: list[dict]) -> dict:
        entity_lines = [
            f"Firm: {criteria['firm']}" if criteria["firm"] else "",
            f"Lawyer: {criteria['lawyer']}" if criteria["lawyer"] else "",
            f"Context: {criteria['context']}" if criteria["context"] else "",
        ]
        lane_lines = [f"- {lane['name']}: {lane['query']}" for lane in lanes]
        text = "\n".join(
            part
            for part in [
                "Law firm/lawyer analysis search plan.",
                *entity_lines,
                "Coverage lanes:",
                "\n".join(lane_lines),
                (
                    "Use retrieved evidence carefully. Public bios and news can show claimed "
                    "experience; CourtListener/RECAP can show litigation/docket appearances; "
                    "absence of a result is not proof of no experience or no issues."
                ),
            ]
            if part
        )

        result = dict(LawFirmAnalysis.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": "law-firm-analysis-scope",
                "case_name": "Law firm/lawyer analysis search plan",
                "court": "Lex source planner",
                "absolute_url": "",
                "status": "search scope and limitations",
                "date_filed": "",
                "text": text,
                "prompt_text": "[1] Law firm/lawyer analysis search plan:",
                "ui_text": "Law firm/lawyer analysis: search plan",
                "ui_url": "",
                "_source_quality": "search_lead",
            }
        )
        return result

    @staticmethod
    def error_result(lane: dict, error: Exception) -> dict:
        result = dict(LawFirmAnalysis.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"law-firm-analysis-error-{lane['name']}",
                "case_name": f"{lane['name']} unavailable",
                "court": "Law firm analysis",
                "absolute_url": "",
                "status": lane["status"],
                "date_filed": "",
                "text": f"Lane {lane['name']} failed for query {lane['query']}: {error}",
                "prompt_text": f"[1] Law firm analysis lane {lane['name']} failed:",
                "ui_text": f"Law firm analysis: {lane['name']} unavailable",
                "ui_url": "",
                "_source_quality": "search_lead",
            }
        )
        return result

    @staticmethod
    def dedupe_results(results: list[dict]) -> list[dict]:
        deduped = []
        seen = set()
        for result in results:
            key = (
                result.get("ui_url")
                or result.get("absolute_url")
                or f"{result.get('case_name')}|{result.get('status')}"
            )
            key = re.sub(r"\s+", " ", str(key or "")).strip().lower()
            if not key or key in seen:
                continue
            seen.add(key)
            deduped.append(result)

        return deduped
