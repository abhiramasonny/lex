import json
import os
import re
from pathlib import Path
from urllib.parse import quote

import requests
from lxml import html as lxml_html

from ..base import SearchTarget
from ..web.web_search import WebSearch

STATE_NAMES = [
    "Alabama",
    "Alaska",
    "Arizona",
    "Arkansas",
    "California",
    "Colorado",
    "Connecticut",
    "Delaware",
    "Florida",
    "Georgia",
    "Hawaii",
    "Idaho",
    "Illinois",
    "Indiana",
    "Iowa",
    "Kansas",
    "Kentucky",
    "Louisiana",
    "Maine",
    "Maryland",
    "Massachusetts",
    "Michigan",
    "Minnesota",
    "Mississippi",
    "Missouri",
    "Montana",
    "Nebraska",
    "Nevada",
    "New Hampshire",
    "New Jersey",
    "New Mexico",
    "New York",
    "North Carolina",
    "North Dakota",
    "Ohio",
    "Oklahoma",
    "Oregon",
    "Pennsylvania",
    "Rhode Island",
    "South Carolina",
    "South Dakota",
    "Tennessee",
    "Texas",
    "Utah",
    "Vermont",
    "Virginia",
    "Washington",
    "West Virginia",
    "Wisconsin",
    "Wyoming",
]

STATE_ABBREVIATIONS = {
    "AL": "Alabama",
    "AK": "Alaska",
    "AZ": "Arizona",
    "AR": "Arkansas",
    "CA": "California",
    "CO": "Colorado",
    "CT": "Connecticut",
    "DE": "Delaware",
    "FL": "Florida",
    "GA": "Georgia",
    "HI": "Hawaii",
    "ID": "Idaho",
    "IL": "Illinois",
    "IN": "Indiana",
    "IA": "Iowa",
    "KS": "Kansas",
    "KY": "Kentucky",
    "LA": "Louisiana",
    "ME": "Maine",
    "MD": "Maryland",
    "MA": "Massachusetts",
    "MI": "Michigan",
    "MN": "Minnesota",
    "MS": "Mississippi",
    "MO": "Missouri",
    "MT": "Montana",
    "NE": "Nebraska",
    "NV": "Nevada",
    "NH": "New Hampshire",
    "NJ": "New Jersey",
    "NM": "New Mexico",
    "NY": "New York",
    "NC": "North Carolina",
    "ND": "North Dakota",
    "OH": "Ohio",
    "OK": "Oklahoma",
    "OR": "Oregon",
    "PA": "Pennsylvania",
    "RI": "Rhode Island",
    "SC": "South Carolina",
    "SD": "South Dakota",
    "TN": "Tennessee",
    "TX": "Texas",
    "UT": "Utah",
    "VT": "Vermont",
    "VA": "Virginia",
    "WA": "Washington",
    "WV": "West Virginia",
    "WI": "Wisconsin",
    "WY": "Wyoming",
}

STATE_ALIASES = {name.lower(): name for name in STATE_NAMES}
STATE_ALIASES.update({abbr.lower(): name for abbr, name in STATE_ABBREVIATIONS.items()})
STATE_NAME_PATTERNS = {name: re.compile(rf"\b{re.escape(name)}\b", re.I) for name in STATE_NAMES}
STATE_ABBREV_PATTERNS = {
    abbr: re.compile(rf"\b{re.escape(abbr)}\b") for abbr in STATE_ABBREVIATIONS
}

DEFAULT_STATE_SOURCES = {
    "Texas": ["statutes.capitol.texas.gov"],
}


def _default_state_sources_path() -> Path:
    return Path(__file__).resolve().parents[2] / "data" / "state_statute_sources.json"


def _normalize_state_sources(payload: dict) -> dict:
    cleaned = {}
    for key, value in (payload or {}).items():
        if not isinstance(value, list):
            continue
        canonical = STATE_ALIASES.get(str(key).strip().lower())
        if not canonical:
            continue
        domains = [str(item).strip() for item in value if str(item).strip()]
        if not domains:
            continue
        unique = []
        seen = set()
        for domain in domains:
            if domain in seen:
                continue
            seen.add(domain)
            unique.append(domain)
        cleaned[canonical] = unique
    return cleaned


def _load_state_sources() -> dict:
    raw_json = os.environ.get("STATUTE_RULES_STATE_SOURCES_JSON", "").strip()
    if raw_json:
        try:
            data = json.loads(raw_json)
            if isinstance(data, dict):
                cleaned = _normalize_state_sources(data)
                if cleaned:
                    return cleaned
        except Exception:
            pass

    file_path = os.environ.get("STATUTE_RULES_STATE_SOURCES_FILE", "").strip()
    if file_path:
        try:
            data = json.loads(Path(file_path).read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cleaned = _normalize_state_sources(data)
                if cleaned:
                    return cleaned
        except Exception:
            pass

    default_path = _default_state_sources_path()
    if default_path.exists():
        try:
            data = json.loads(default_path.read_text(encoding="utf-8"))
            if isinstance(data, dict):
                cleaned = _normalize_state_sources(data)
                if cleaned:
                    return cleaned
        except Exception:
            pass

    return dict(DEFAULT_STATE_SOURCES)


STATE_SOURCES = _load_state_sources()


class StatuteRules(SearchTarget):
    target_id = "statute_rules"
    display_name = "Statutes + Rules"
    description = (
        "Look up statutes, rules, and Restatements. For Texas code sections, returns "
        "exact primary text from Texas Constitution and Statutes when the query names "
        "a code and section. For other states, uses configured official state statute "
        "sources when available."
    )
    query_guidance = (
        "Use neutral exact queries such as 'state:Texas; Texas Penal Code §9.31 exact text' "
        "or 'state:California; Penal Code §187 exact text'. Prefer full state names. "
        "Use topic queries when the section number is unknown."
    )
    use_when = (
        "Use for statutes, probate codes, rules, Restatements, uniform acts, elements, "
        "limitations periods, testamentary capacity, undue influence, wills, trusts, "
        "inheritance, and procedural-rule questions."
    )
    avoid_when = (
        "Avoid for biographical research, law-firm/lawyer reputation research, or pure "
        "case-law analogy searches unless a statute, rule, code, or Restatement is needed."
    )
    source_quality = "search_lead"
    priority = 60

    RESULTS_DATA_FORMAT = WebSearch.RESULTS_DATA_FORMAT

    TEXAS_API_BASE = "https://tcss.legis.texas.gov/api"
    TEXAS_DISPLAY_BASE = "https://statutes.capitol.texas.gov"

    TEXAS_CODES = [
        {
            "code": "PE",
            "name": "Penal Code",
            "patterns": [
                r"penal\s+code",
                r"tex\.?\s+pen\.?",
                r"texas\s+pen\.?",
            ],
        },
        {
            "code": "CP",
            "name": "Civil Practice and Remedies Code",
            "patterns": [
                r"civil\s+practice\s+(?:and|&)\s+remedies",
                r"civ\.?\s+prac\.?\s*(?:and|&)?\s*rem\.?",
                r"cp\s*&\s*r",
                r"cp&r",
                r"cprc",
            ],
        },
        {
            "code": "OC",
            "name": "Occupations Code",
            "patterns": [
                r"occupations\s+code",
                r"occupation\s+code",
                r"occ\.?\s+code",
            ],
        },
        {
            "code": "PR",
            "name": "Property Code",
            "patterns": [r"property\s+code", r"prop\.?\s+code"],
        },
        {
            "code": "GV",
            "name": "Government Code",
            "patterns": [r"government\s+code", r"gov(?:'t|t)?\.?\s+code"],
        },
        {
            "code": "CR",
            "name": "Code of Criminal Procedure",
            "patterns": [
                r"code\s+of\s+criminal\s+procedure",
                r"crim\.?\s+proc\.?",
            ],
        },
    ]
    CODE_NAMES = {item["code"]: item["name"] for item in TEXAS_CODES}

    SOURCE_HINTS = {
        "texas": ["site:statutes.capitol.texas.gov", "Texas statutes"],
        "state_statutes": ["state statutes", "state code", "site:.gov"],
        "federal_rules": ["site:law.cornell.edu/rules", "Federal Rules"],
        "local_rules": ["local rules", "site:uscourts.gov rules"],
        "restatements": ["Restatement", "ALI"],
    }

    @staticmethod
    def search(search_statement: str) -> list[dict]:
        exact_results = StatuteRules.search_texas_exact(search_statement)
        if exact_results:
            return exact_results

        official_results = StatuteRules.search_official_federal_sources(search_statement)
        if official_results:
            return official_results

        state, cleaned_query = StatuteRules.detect_state(search_statement)
        if state:
            official_results = StatuteRules.search_state_official(state, cleaned_query)
            if official_results:
                return official_results
            if StatuteRules.require_official_state_sources():
                return []

        fallback_query = cleaned_query if state else search_statement
        return StatuteRules.search_fallback(fallback_query, state=state)

    @staticmethod
    def search_official_federal_sources(search_statement: str) -> list[dict]:
        lowered = search_statement.lower()

        try:
            if re.search(r"\b\d+\s+c\.?f\.?r\.?\b|\becfr\b|\bcurrent\s+cfr\b", lowered):
                from ..federal.ecfr import ECFR

                results = ECFR.search(search_statement)
                if results:
                    return results

            if re.search(
                r"\bfederal register\b|\bfinal rule\b|\bproposed rule\b|\bnprm\b", lowered
            ):
                from ..federal.federal_register import FederalRegister

                results = FederalRegister.search(search_statement)
                if results:
                    return results

            if re.search(
                r"\b\d+\s+u\.?s\.?c\.?\b|\bunited states code\b|"
                r"\bpublic law\b|\bpub\.?\s*l\.?\b|\bstatutes?\s+at\s+large\b|"
                r"\bgovinfo\b",
                lowered,
            ):
                from ..federal.govinfo import GovInfo

                results = GovInfo.search(search_statement)
                if results:
                    return results

            if re.search(r"\b(?:h\.?\s*r\.?|s\.|public law|congress)\s*\d", search_statement, re.I):
                from ..federal.congress_gov import CongressGov

                results = CongressGov.search(search_statement)
                if results:
                    return results
        except Exception:
            return []

        return []

    @staticmethod
    def require_official_state_sources() -> bool:
        flag = os.environ.get("STATUTE_RULES_REQUIRE_OFFICIAL_STATE_SOURCES", "true")
        return str(flag).strip().lower() not in {"0", "false", "no"}

    @staticmethod
    def parse_state_directive(search_statement: str) -> tuple[str | None, str]:
        query = search_statement.strip()
        directive = re.search(
            r"\bstate\s*:\s*([A-Za-z .'-]+?)(?:\s*;\s*|\s+\|\s+|$)",
            query,
            flags=re.I,
        )
        if not directive:
            return None, query

        raw = directive.group(1).strip().strip('"')
        canonical = STATE_ALIASES.get(raw.lower())
        if not canonical:
            return None, query

        cleaned = (query[: directive.start()] + query[directive.end() :]).strip(" ;|")
        return canonical, cleaned

    @staticmethod
    def detect_state(search_statement: str) -> tuple[str | None, str]:
        directive_state, cleaned = StatuteRules.parse_state_directive(search_statement)
        if directive_state:
            return directive_state, cleaned

        for name, pattern in STATE_NAME_PATTERNS.items():
            if pattern.search(search_statement):
                return name, search_statement

        for abbr, pattern in STATE_ABBREV_PATTERNS.items():
            if pattern.search(search_statement):
                return STATE_ABBREVIATIONS[abbr], search_statement

        return None, search_statement

    @staticmethod
    def official_domains_for_state(state: str) -> list[str]:
        return STATE_SOURCES.get(state, [])

    @staticmethod
    def search_state_official(state: str, search_statement: str) -> list[dict]:
        domains = StatuteRules.official_domains_for_state(state)
        if not domains:
            return []

        query = search_statement.strip()
        if not query:
            return []

        site_filter = " OR ".join(f"site:{domain}" for domain in domains)
        query = f"{query} ({site_filter})"

        max_results = int(os.environ.get("STATUTE_RULES_MAX_RESULTS", "5"))
        status = f"official {state} statute search lead (official site result)"
        results = WebSearch.search(
            query,
            max_results=max_results,
            raw_query=True,
            status=status,
        )

        for result in results:
            result["prompt_text"] = result["prompt_text"].replace(
                "as sourced from the web",
                f"as a search lead from an official {state} statute site",
                1,
            )
            result["ui_text"] = result["ui_text"].replace(
                "Web:",
                f"Official {state}:",
                1,
            )
            result["_source_quality"] = "search_lead"

        return results

    @staticmethod
    def search_texas_exact(search_statement: str) -> list[dict]:
        refs = StatuteRules.parse_texas_references(search_statement)
        max_results = int(os.environ.get("STATUTE_RULES_MAX_RESULTS", "5"))
        results = []

        for ref in refs[:max_results]:
            try:
                result = StatuteRules.fetch_texas_reference(ref, len(results) + 1)
                if result:
                    results.append(result)
            except Exception:
                continue

        return results

    @staticmethod
    def parse_texas_references(search_statement: str) -> list[dict]:
        code = StatuteRules.detect_texas_code(search_statement)
        if not code:
            return []

        refs = []
        seen = set()
        section_spans = re.finditer(
            r"(?:§{1,2}|sections?|secs?\.?)\s*([0-9A-Za-z.\- ,;&andor]+)",
            search_statement,
            flags=re.I,
        )

        for match in section_spans:
            values = re.findall(r"\d+[A-Za-z]?(?:\.\d+[A-Za-z-]*)?", match.group(1))
            for value in values:
                key = (code, "section", value)
                if key in seen:
                    continue
                seen.add(key)
                refs.append({"code": code, "kind": "section", "value": value})

        for match in re.finditer(
            r"\bchapter\s+(\d+[A-Za-z]?)\b",
            search_statement,
            flags=re.I,
        ):
            value = match.group(1)
            key = (code, "chapter", value)
            if key in seen:
                continue
            seen.add(key)
            refs.append({"code": code, "kind": "chapter", "value": value})

        return refs

    @staticmethod
    def detect_texas_code(search_statement: str) -> str | None:
        lowered = search_statement.lower()
        for item in StatuteRules.TEXAS_CODES:
            if any(re.search(pattern, lowered) for pattern in item["patterns"]):
                return item["code"]

        return None

    @staticmethod
    def fetch_texas_reference(ref: dict, index: int) -> dict | None:
        code = ref["code"]
        value = ref["value"]
        chapter = value.split(".")[0]
        chapter_ref = f"{code}.{chapter}"
        api_value = value if ref["kind"] == "section" else "null"
        api_url = (
            f"{StatuteRules.TEXAS_API_BASE}/GetStatuteArray/GetStatuteArray/"
            f"{quote(code)}/{quote(chapter_ref)}/{quote(api_value)}"
            "/null/null/null/null/null/null/null/null"
        )
        response = requests.get(api_url, timeout=12)
        response.raise_for_status()
        matches = response.json()

        if not matches:
            return None

        source_url = matches[0].get("url") or StatuteRules.resource_url(code, chapter, value)
        html_text = requests.get(source_url, timeout=12).text
        title, text = StatuteRules.extract_texas_text(html_text, value, ref["kind"])
        if not text:
            return None

        display_url = StatuteRules.display_url(
            code, chapter, value if ref["kind"] == "section" else ""
        )
        code_name = StatuteRules.CODE_NAMES.get(code, code)
        label = (
            f"Texas {code_name} § {value}"
            if ref["kind"] == "section"
            else f"Texas {code_name} Chapter {value}"
        )
        status = f"current exact Texas statute lookup: {title or label}"

        result = dict(StatuteRules.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"texas-{code.lower()}-{value}",
                "case_name": label,
                "court": "Texas Legislature",
                "absolute_url": display_url,
                "status": status,
                "date_filed": "",
                "text": (
                    f"{label}\n{title}\n\n{text}\n\n"
                    "Note: this is the current official Texas code text from "
                    "Texas Constitution and Statutes, not historical text.\n"
                    f"Source: {display_url}"
                ),
                "prompt_text": (
                    f"[{index}] {label}, exact text from Texas Constitution "
                    f"and Statutes at {display_url}:"
                ),
                "ui_text": f"Rule: [{index}] {label} - {title or 'exact text'}",
                "ui_url": display_url,
                "_source_quality": "primary_law_exact",
            }
        )
        return result

    @staticmethod
    def extract_texas_text(html_text: str, value: str, kind: str) -> tuple[str, str]:
        tree = lxml_html.fromstring(html_text.encode("utf-8", errors="ignore"))
        paragraphs = [
            re.sub(r"\s+", " ", paragraph.text_content()).strip() for paragraph in tree.xpath("//p")
        ]
        paragraphs = [paragraph for paragraph in paragraphs if paragraph]

        if kind == "chapter":
            title = next(
                (
                    paragraph
                    for paragraph in paragraphs
                    if re.search(rf"\bchapter\s+{re.escape(value)}\b", paragraph, re.I)
                ),
                f"Chapter {value}",
            )
            return title, "\n".join(paragraphs)

        start_index = None
        section_pattern = re.compile(rf"^Sec\.\s*{re.escape(value)}\b", re.I)
        next_section_pattern = re.compile(r"^Sec\.\s*\d+[A-Za-z]?(?:\.\d+[A-Za-z-]*)?\b", re.I)

        for index, paragraph in enumerate(paragraphs):
            if section_pattern.search(paragraph):
                start_index = index
                break

        if start_index is None:
            return "", ""

        selected = [paragraphs[start_index]]
        for paragraph in paragraphs[start_index + 1 :]:
            if next_section_pattern.search(paragraph):
                break
            selected.append(paragraph)

        title_match = re.match(
            rf"(Sec\.\s*{re.escape(value)}\.\s+[A-Z0-9 ,;:'\"/&()\-]+?\.)\s",
            selected[0],
        )
        title = title_match.group(1).strip() if title_match else selected[0].strip()
        return title, "\n".join(selected)

    @staticmethod
    def resource_url(code: str, chapter: str, value: str) -> str:
        return f"https://tcss.legis.texas.gov/resources/{code}/htm/{code}.{chapter}.htm#{value}"

    @staticmethod
    def display_url(code: str, chapter: str, value: str) -> str:
        anchor = f"#{value}" if value else "#"
        return f"{StatuteRules.TEXAS_DISPLAY_BASE}/Docs/{code}/htm/{code}.{chapter}.htm{anchor}"

    @staticmethod
    def search_fallback(search_statement: str, state: str | None = None) -> list[dict]:
        if not search_statement.strip():
            return []
        max_results = int(os.environ.get("STATUTE_RULES_MAX_RESULTS", "5"))
        profile = StatuteRules.detect_profile(search_statement, state=state)
        hints = StatuteRules.SOURCE_HINTS[profile]
        if state and profile == "state_statutes" and state.lower() not in search_statement.lower():
            query = f"{state} {search_statement} {' '.join(hints)}"
        else:
            query = f"{search_statement} {' '.join(hints)}"

        results = WebSearch.search(
            query,
            max_results=max_results,
            raw_query=True,
            status=f"statute/rule search lead only: {profile}",
        )

        for result in results:
            result["prompt_text"] = result["prompt_text"].replace(
                "as sourced from the web",
                "as an unverified statute/rule search lead",
                1,
            )
            result["ui_text"] = result["ui_text"].replace("Web:", "Rule lead:", 1)
            result["_source_quality"] = "search_lead"

        return results

    @staticmethod
    def detect_profile(search_statement: str, state: str | None = None) -> str:
        lowered = search_statement.lower()

        if state:
            return "texas" if state == "Texas" else "state_statutes"

        if re.search(r"\b(texas|tx|tex\.)\b", lowered):
            return "texas"

        if "local rule" in lowered or "local rules" in lowered:
            return "local_rules"

        if "restatement" in lowered:
            return "restatements"

        return "federal_rules"
