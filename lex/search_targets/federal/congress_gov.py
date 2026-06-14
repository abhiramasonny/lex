import os
import re
from urllib.parse import urlparse, urlunparse, urlencode

import html2text
import requests

from ..base import SearchTarget
from ..web.web_search import WebSearch


class CongressGov(SearchTarget):
    target_id = "congress_gov"
    display_name = "Congress.gov"
    description = (
        "Fetch official Congress.gov bill, public law, summary, action, committee, "
        "and text-version metadata."
    )
    query_guidance = (
        "Use exact legislative citations such as 'congress:119; H.R. 1', "
        "'118th Congress S. 5', or 'Public Law 118-1'."
    )
    source_quality = "primary_or_database_source"
    priority = 100

    RESULTS_DATA_FORMAT = WebSearch.RESULTS_DATA_FORMAT
    API_BASE = "https://api.congress.gov/v3"

    BILL_TYPE_ALIASES = {
        "hr": "hr",
        "h.r.": "hr",
        "s": "s",
        "s.": "s",
        "hjres": "hjres",
        "h.j.res.": "hjres",
        "sjres": "sjres",
        "s.j.res.": "sjres",
        "hconres": "hconres",
        "h.con.res.": "hconres",
        "sconres": "sconres",
        "s.con.res.": "sconres",
        "hres": "hres",
        "h.res.": "hres",
        "sres": "sres",
        "s.res.": "sres",
    }

    @staticmethod
    def api_key() -> str:
        key = os.environ.get("CONGRESS_GOV_API_KEY", "DEMO_KEY").strip()
        if not key or key.startswith("PASTE_"):
            return "DEMO_KEY"
        return key

    @staticmethod
    def max_results() -> int:
        return int(os.environ.get("CONGRESS_GOV_MAX_RESULTS", "5"))

    @staticmethod
    def with_api_key(url: str) -> str:
        parsed = urlparse(url)
        query = parsed.query
        separator = "&" if query else ""
        query = (
            f"{query}{separator}{urlencode({'format': 'json', 'api_key': CongressGov.api_key()})}"
        )
        return urlunparse(parsed._replace(query=query))

    @staticmethod
    def request_json(url: str, **params) -> dict:
        response = requests.get(
            CongressGov.with_api_key(url),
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

        law_ref = CongressGov.parse_public_law(search_statement)
        if law_ref:
            return CongressGov.lookup_law(law_ref)

        bill_ref = CongressGov.parse_bill(search_statement)
        if bill_ref:
            return CongressGov.lookup_bill(bill_ref)

        congress = CongressGov.parse_congress(search_statement) or CongressGov.current_congress()
        data = CongressGov.request_json(
            f"{CongressGov.API_BASE}/summaries",
            limit=CongressGov.max_results(),
        )
        return CongressGov.results_from_summaries(
            data.get("summaries") or [], search_statement, congress
        )

    @staticmethod
    def current_congress() -> int:
        data = CongressGov.request_json(f"{CongressGov.API_BASE}/congress/current")
        return int(
            (data.get("congress") or {}).get("number")
            or os.environ.get("CONGRESS_GOV_DEFAULT_CONGRESS", "119")
        )

    @staticmethod
    def parse_congress(search_statement: str) -> int | None:
        match = re.search(r"\bcongress\s*:\s*(\d{2,3})\b", search_statement, re.I)
        if match:
            return int(match.group(1))
        match = re.search(r"\b(\d{2,3})(?:st|nd|rd|th)\s+congress\b", search_statement, re.I)
        return int(match.group(1)) if match else None

    @staticmethod
    def parse_public_law(search_statement: str) -> dict | None:
        match = re.search(
            r"\b(?:public law|pub\.?\s*l\.?|pl)\s*(\d{2,3})[-–](\d+)\b",
            search_statement,
            re.I,
        )
        if match:
            return {
                "congress": int(match.group(1)),
                "law_type": "pub",
                "number": int(match.group(2)),
            }

        match = re.search(
            r"\b(?:private law|priv\.?\s*l\.?)\s*(\d{2,3})[-–](\d+)\b",
            search_statement,
            re.I,
        )
        if match:
            return {
                "congress": int(match.group(1)),
                "law_type": "priv",
                "number": int(match.group(2)),
            }

        return None

    @staticmethod
    def parse_bill(search_statement: str) -> dict | None:
        congress = CongressGov.parse_congress(search_statement)
        pattern = (
            r"\b("
            r"h\.?\s*r\.?|s\.?|h\.?\s*j\.?\s*res\.?|s\.?\s*j\.?\s*res\.?|"
            r"h\.?\s*con\.?\s*res\.?|s\.?\s*con\.?\s*res\.?|h\.?\s*res\.?|s\.?\s*res\.?"
            r")\s*(\d+)\b"
        )
        match = re.search(pattern, search_statement, re.I)
        if not match:
            return None

        raw_type = re.sub(r"\s+", "", match.group(1).lower())
        bill_type = CongressGov.BILL_TYPE_ALIASES.get(raw_type)
        if not bill_type:
            return None

        return {
            "congress": congress or CongressGov.current_congress(),
            "bill_type": bill_type,
            "number": int(match.group(2)),
        }

    @staticmethod
    def lookup_law(ref: dict) -> list[dict]:
        data = CongressGov.request_json(
            f"{CongressGov.API_BASE}/law/{ref['congress']}/{ref['law_type']}/{ref['number']}"
        )
        bill = data.get("bill")
        if not bill:
            return []
        return [CongressGov.result_from_bill(bill, 1, status_prefix="public/private law lookup")]

    @staticmethod
    def lookup_bill(ref: dict) -> list[dict]:
        base = f"{CongressGov.API_BASE}/bill/{ref['congress']}/{ref['bill_type']}/{ref['number']}"
        data = CongressGov.request_json(base)
        bill = data.get("bill")
        if not bill:
            return []

        supplemental = {}
        for endpoint, key in [
            ("actions", "actions"),
            ("summaries", "summaries"),
            ("text", "text_versions"),
            ("committees", "committees"),
        ]:
            try:
                supplemental[key] = CongressGov.request_json(
                    f"{base}/{endpoint}",
                    limit=10 if endpoint == "actions" else 5,
                )
            except Exception:
                supplemental[key] = {}

        return [CongressGov.result_from_bill(bill, 1, supplemental=supplemental)]

    @staticmethod
    def results_from_summaries(items: list[dict], query: str, congress: int) -> list[dict]:
        terms = [term.lower() for term in re.findall(r"\b[A-Za-z][A-Za-z0-9-]{3,}\b", query)]
        results = []
        for item in items:
            bill = item.get("bill") or {}
            haystack = f"{bill.get('title', '')} {item.get('text', '')}".lower()
            if terms and not any(term in haystack for term in terms):
                continue
            result = CongressGov.result_from_summary(item, len(results) + 1)
            results.append(result)
            if len(results) >= CongressGov.max_results():
                break

        if results:
            return results

        return [
            CongressGov.config_result(
                (
                    "Congress.gov API has exact bill and public-law lookup, but does not expose "
                    "general keyword search through this app. Use a citation like "
                    f"'congress:{congress}; H.R. 1' or 'Public Law 118-1'."
                )
            )
        ]

    @staticmethod
    def result_from_summary(item: dict, index: int) -> dict:
        bill = item.get("bill") or {}
        title = bill.get("title") or "Congress.gov bill summary"
        url = CongressGov.display_bill_url(bill) or bill.get("url") or "https://www.congress.gov"
        text = html2text.html2text(item.get("text") or "")
        status = "; ".join(
            str(part)
            for part in [
                f"{bill.get('type', '')} {bill.get('number', '')}".strip(),
                f"Congress {bill.get('congress')}" if bill.get("congress") else "",
                item.get("actionDesc"),
                item.get("actionDate"),
            ]
            if part
        )
        result = dict(CongressGov.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"congress-summary-{index}",
                "case_name": title,
                "court": "Congress.gov",
                "absolute_url": url,
                "status": status,
                "date_filed": item.get("actionDate") or "",
                "text": text,
                "prompt_text": f"[{index}] {title}, Congress.gov summary at {url}:",
                "ui_text": f"Congress.gov: [{index}] {title}",
                "ui_url": url,
                "_source_quality": "primary_or_database_source",
            }
        )
        return result

    @staticmethod
    def result_from_bill(
        bill: dict,
        index: int,
        *,
        status_prefix: str = "bill lookup",
        supplemental: dict | None = None,
    ) -> dict:
        supplemental = supplemental or {}
        title = bill.get("title") or f"{bill.get('type', '')} {bill.get('number', '')}".strip()
        url = (
            bill.get("legislationUrl")
            or CongressGov.display_bill_url(bill)
            or "https://www.congress.gov"
        )
        text = CongressGov.bill_text(bill, supplemental)
        latest = bill.get("latestAction") or {}
        status_parts = [
            status_prefix,
            f"{bill.get('type', '')} {bill.get('number', '')}".strip(),
            f"{bill.get('congress')}th Congress" if bill.get("congress") else "",
            latest.get("actionDate"),
            latest.get("text"),
        ]
        status = "; ".join(str(part) for part in status_parts if part)
        result = dict(CongressGov.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": f"congress-{bill.get('congress')}-{bill.get('type')}-{bill.get('number')}",
                "case_name": title,
                "court": "Congress.gov",
                "absolute_url": url,
                "status": status,
                "date_filed": bill.get("introducedDate") or latest.get("actionDate") or "",
                "text": text,
                "prompt_text": f"[{index}] {title}, official Congress.gov metadata at {url}:",
                "ui_text": f"Congress.gov: [{index}] {title}",
                "ui_url": url,
                "_source_quality": "primary_or_database_source",
            }
        )
        return result

    @staticmethod
    def bill_text(bill: dict, supplemental: dict) -> str:
        parts = [
            bill.get("title"),
            f"Congress: {bill.get('congress')}",
            f"Bill: {bill.get('type')} {bill.get('number')}",
            f"Introduced: {bill.get('introducedDate')}",
            f"Policy area: {(bill.get('policyArea') or {}).get('name')}",
        ]

        sponsors = [
            sponsor.get("fullName")
            for sponsor in bill.get("sponsors") or []
            if sponsor.get("fullName")
        ]
        if sponsors:
            parts.append("Sponsors: " + "; ".join(sponsors))

        latest = bill.get("latestAction") or {}
        if latest:
            parts.append(f"Latest action: {latest.get('actionDate')} - {latest.get('text')}")

        summaries = (supplemental.get("summaries") or {}).get("summaries") or []
        for summary in summaries[:3]:
            parts.append("Summary: " + html2text.html2text(summary.get("text") or "").strip())

        actions = (supplemental.get("actions") or {}).get("actions") or []
        if actions:
            parts.append("Recent actions:")
            for action in actions[:10]:
                parts.append(f"- {action.get('actionDate')}: {action.get('text')}")

        text_versions = (supplemental.get("text_versions") or {}).get("textVersions") or []
        if text_versions:
            parts.append("Text versions:")
            for version in text_versions[:5]:
                formats = []
                for fmt in version.get("formats") or []:
                    if fmt.get("url"):
                        formats.append(f"{fmt.get('type') or fmt.get('format')}: {fmt.get('url')}")
                parts.append(
                    f"- {version.get('type')} ({version.get('date')}): {'; '.join(formats)}"
                )

        return "\n".join(str(part) for part in parts if part)

    @staticmethod
    def display_bill_url(bill: dict) -> str:
        congress = bill.get("congress")
        bill_type = str(bill.get("type") or "").lower()
        number = bill.get("number")
        if not congress or not bill_type or not number:
            return ""
        type_slug = {
            "hr": "house-bill",
            "s": "senate-bill",
            "hjres": "house-joint-resolution",
            "sjres": "senate-joint-resolution",
            "hconres": "house-concurrent-resolution",
            "sconres": "senate-concurrent-resolution",
            "hres": "house-resolution",
            "sres": "senate-resolution",
        }.get(bill_type, bill_type)
        return f"https://www.congress.gov/bill/{congress}th-congress/{type_slug}/{number}"

    @staticmethod
    def config_result(message: str) -> dict:
        result = dict(CongressGov.RESULTS_DATA_FORMAT)
        result.update(
            {
                "id": "congress-gov-guidance",
                "case_name": "Congress.gov API lookup guidance",
                "court": "Congress.gov",
                "absolute_url": "https://api.congress.gov/",
                "status": "lookup guidance",
                "date_filed": "",
                "text": message,
                "prompt_text": "[1] Congress.gov API lookup guidance:",
                "ui_text": "Congress.gov: lookup guidance",
                "ui_url": "https://api.congress.gov/",
                "_source_quality": "search_lead",
            }
        )
        return result
