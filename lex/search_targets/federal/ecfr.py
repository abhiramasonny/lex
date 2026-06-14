import os
import re
import xml.etree.ElementTree as ET

import requests

from ..base import SearchTarget
from ..web.web_search import WebSearch


class ECFR(SearchTarget):
    target_id = "ecfr"
    display_name = "eCFR"
    description = "Fetch current official eCFR text by CFR citation or search current CFR sections."
    query_guidance = (
        "Prefer exact CFR citations such as '15 CFR §742.17' or "
        "'title 15 part 742 section 742.17'. Use topic terms only when the citation is unknown."
    )
    source_quality = "primary_or_database_source"
    priority = 90

    RESULTS_DATA_FORMAT = WebSearch.RESULTS_DATA_FORMAT
    API_BASE = "https://www.ecfr.gov/api"
    DISPLAY_BASE = "https://www.ecfr.gov"

    @staticmethod
    def max_results() -> int:
        return int(os.environ.get("ECFR_MAX_RESULTS", "5"))

    @staticmethod
    def current_date_for_title(title: str | int) -> str:
        configured = os.environ.get("ECFR_DATE", "").strip()
        if configured:
            return configured

        response = requests.get(f"{ECFR.API_BASE}/versioner/v1/titles.json", timeout=20)
        response.raise_for_status()
        title_number = int(title)
        for item in response.json().get("titles") or []:
            if item.get("number") == title_number:
                return item.get("up_to_date_as_of") or item.get("latest_issue_date") or ""

        return ""

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        search_statement = search_statement.strip()
        if not search_statement:
            return []

        exact = ECFR.parse_cfr_reference(search_statement)
        if exact:
            result = ECFR.fetch_reference(exact, 1)
            return [result] if result else []

        response = requests.get(
            f"{ECFR.API_BASE}/search/v1/results",
            params={
                "query": search_statement,
                "page": 1,
                "per_page": ECFR.max_results(),
            },
            timeout=20,
        )
        response.raise_for_status()
        data = response.json()
        return ECFR.results_from_search(data.get("results") or [])

    @staticmethod
    def parse_cfr_reference(search_statement: str) -> dict | None:
        match = re.search(
            r"\b(\d+)\s+c\.?f\.?r\.?\s*(?:§|sec(?:tion)?\.?)?\s*(\d+[A-Za-z0-9.-]*)",
            search_statement,
            re.I,
        )
        if not match:
            match = re.search(
                r"\btitle\s+(\d+)\s*(?:;|,)?\s*(?:part\s+(\d+[A-Za-z0-9-]*))?"
                r".*?(?:section|§)\s+(\d+[A-Za-z0-9.-]*)",
                search_statement,
                re.I,
            )
            if not match:
                return None
            title = match.group(1)
            section = match.group(3)
            part = match.group(2) or section.split(".")[0]
            return {"title": title, "part": part, "section": section}

        title = match.group(1)
        section = match.group(2)
        return {"title": title, "part": section.split(".")[0], "section": section}

    @staticmethod
    def results_from_search(items: list[dict]) -> list[dict]:
        results = []
        for item in items[: ECFR.max_results()]:
            hierarchy = item.get("hierarchy") or {}
            title = hierarchy.get("title")
            section = hierarchy.get("section")
            part = hierarchy.get("part") or (str(section).split(".")[0] if section else "")
            result = None
            if title and section:
                try:
                    result = ECFR.fetch_reference(
                        {"title": title, "part": part, "section": section},
                        len(results) + 1,
                    )
                except Exception:
                    result = None
            if not result:
                result = ECFR.result_from_search_item(item, len(results) + 1)
            results.append(result)
        return results

    @staticmethod
    def fetch_reference(ref: dict, index: int) -> dict | None:
        title = str(ref["title"])
        part = str(ref.get("part") or str(ref["section"]).split(".")[0])
        section = str(ref["section"])
        date = ECFR.current_date_for_title(title)
        if not date:
            return None

        params = {"part": part, "section": section}
        response = requests.get(
            f"{ECFR.API_BASE}/versioner/v1/full/{date}/title-{title}.xml",
            params=params,
            timeout=20,
        )
        try:
            response.raise_for_status()
        except requests.HTTPError as error:
            if error.response is not None and error.response.status_code == 404:
                return None
            raise
        xml_text = response.text
        heading, text = ECFR.extract_xml_text(xml_text)
        if not text:
            return None

        citation = f"{title} CFR {section}"
        display_url = f"{ECFR.DISPLAY_BASE}/current/title-{title}/section-{section}"
        result = dict(ECFR.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"ecfr-title-{title}-section-{section}",
                "case_name": citation,
                "court": "eCFR",
                "absolute_url": display_url,
                "status": f"current eCFR text as of {date}; {heading or citation}",
                "date_filed": date,
                "text": (
                    f"{citation}\n{heading}\n\n{text}\n\n"
                    f"Source: {display_url}\nCurrent as of: {date}"
                ),
                "prompt_text": f"[{index}] {citation}, current official eCFR text at {display_url}:",
                "ui_text": f"eCFR: [{index}] {citation}",
                "ui_url": display_url,
                "_source_quality": "primary_law_exact",
            }
        )
        return result

    @staticmethod
    def extract_xml_text(xml_text: str) -> tuple[str, str]:
        root = ET.fromstring(xml_text.encode("utf-8"))
        heading = ""
        parts = []

        for element in root.iter():
            tag = element.tag.split("}")[-1]
            text = " ".join("".join(element.itertext()).split())
            if not text:
                continue
            if tag == "HEAD" and not heading:
                heading = text
                continue
            if tag in {"P", "CITA", "NOTE", "FTNT"}:
                if text not in parts:
                    parts.append(text)

        return heading, "\n".join(parts)

    @staticmethod
    def result_from_search_item(item: dict, index: int) -> dict:
        hierarchy = item.get("hierarchy") or {}
        headings = item.get("headings") or {}
        title = hierarchy.get("title") or ""
        section = hierarchy.get("section") or ""
        label = f"{title} CFR {section}".strip() if section else "eCFR search result"
        display_url = (
            f"{ECFR.DISPLAY_BASE}/current/title-{title}/section-{section}"
            if title and section
            else ECFR.DISPLAY_BASE
        )
        text = WebSearch.clean_extracted_text(
            " ".join(
                str(part)
                for part in [
                    headings.get("title"),
                    headings.get("chapter"),
                    headings.get("part"),
                    headings.get("section"),
                    item.get("full_text_excerpt"),
                ]
                if part
            )
        )
        result = dict(ECFR.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"ecfr-search-{index}",
                "case_name": label,
                "court": "eCFR",
                "absolute_url": display_url,
                "status": "eCFR search result",
                "date_filed": item.get("starts_on") or "",
                "text": text,
                "prompt_text": f"[{index}] {label}, eCFR search result at {display_url}:",
                "ui_text": f"eCFR: [{index}] {label}",
                "ui_url": display_url,
                "_source_quality": "search_lead",
            }
        )
        return result
