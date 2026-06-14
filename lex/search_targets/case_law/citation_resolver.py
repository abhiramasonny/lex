from ..base import SearchTarget
from .courtlistener import CourtListener


class CitationResolver(SearchTarget):
    target_id = "citation_resolver"
    display_name = "Citation Resolver"
    description = "Resolve a citation or named case to canonical metadata and available full text."
    query_guidance = "A case name or legal citation that should be resolved exactly."
    source_quality = "primary_or_database_source"
    priority = 30
    fallback_web_on_error = True

    RESULTS_DATA_FORMAT = CourtListener.RESULTS_DATA_FORMAT

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        return CourtListener.resolve_case_or_citation(search_statement)
