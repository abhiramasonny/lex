import re

from ..base import SearchTarget
from .courtlistener import CourtListener

JURISDICTION_ALIASES = {
    "texas": "Texas",
    "tx": "Texas",
    "fifth circuit": "Fifth Circuit",
    "5th circuit": "Fifth Circuit",
    "fifth": "Fifth Circuit",
    "us supreme court": "Supreme Court of the United States",
    "u.s. supreme court": "Supreme Court of the United States",
    "scotus": "Supreme Court of the United States",
    "supreme court": "Supreme Court of the United States",
}


class JurisdictionFilter(SearchTarget):
    target_id = "jurisdiction_filter"
    display_name = "Jurisdiction Filter"
    description = (
        "Search opinions while forcing a jurisdiction such as Texas, Fifth Circuit, or SCOTUS."
    )
    query_guidance = 'Use "jurisdiction:Texas; query terms" or another jurisdiction prefix.'
    source_quality = "primary_or_database_source"
    priority = 50
    fallback_web_on_error = True

    RESULTS_DATA_FORMAT = CourtListener.RESULTS_DATA_FORMAT

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        jurisdiction, query = JurisdictionFilter.parse(search_statement)
        if not jurisdiction:
            return CourtListener.search(search_statement)

        return CourtListener.search(f'{query} court:("{jurisdiction}")')

    @staticmethod
    def parse(search_statement: str) -> tuple[str | None, str]:
        query = search_statement.strip()
        jurisdiction = None

        directive = re.search(
            r"\b(?:jurisdiction|court)\s*:\s*([A-Za-z .'-]+?)(?:\s*;\s*|\s+\|\s+|$)",
            query,
            flags=re.I,
        )
        if directive:
            raw = directive.group(1).strip().strip('"')
            jurisdiction = JURISDICTION_ALIASES.get(raw.lower(), raw)
            query = (query[: directive.start()] + query[directive.end() :]).strip(" ;|")
        else:
            lowered = query.lower()
            for alias, canonical in JURISDICTION_ALIASES.items():
                prefix = f"{alias}:"
                if lowered.startswith(prefix):
                    jurisdiction = canonical
                    query = query[len(prefix) :].strip()
                    break

        return jurisdiction, query
