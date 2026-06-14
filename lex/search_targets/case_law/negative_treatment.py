from ..base import SearchTarget
from .courtlistener import CourtListener


class NegativeTreatment(SearchTarget):
    target_id = "negative_treatment"
    display_name = "Negative Treatment"
    description = "Approximate later treatment using CourtListener citation graph observations."
    query_guidance = (
        "Central case name or citation to check for later citing cases and treatment terms."
    )
    source_quality = "treatment_signal"
    priority = 40

    RESULTS_DATA_FORMAT = CourtListener.RESULTS_DATA_FORMAT

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        return CourtListener.treatment_search(search_statement)
