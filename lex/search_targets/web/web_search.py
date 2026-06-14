import html
import io
import logging
import os
import re
import time
from urllib.parse import parse_qs, quote_plus, unquote, urlparse

import html2text
from pypdf import PdfReader
import requests
import urllib3

from lex.utils.agent_search import agent_fast_search

from ..base import SearchTarget


class WebSearch(SearchTarget):
    target_id = "web_search"
    display_name = "Web Search"
    description = "Search the public web for current law, secondary sources, public filings, and agency pages."
    query_guidance = (
        "Focused public-web query for current context, secondary sources, or factual background."
    )
    source_quality = "search_lead"
    priority = 120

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
    def _browser_headers() -> dict[str, str]:
        return {
            "User-Agent": (
                "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) "
                "AppleWebKit/537.36 (KHTML, like Gecko) "
                "Chrome/120.0.0.0 Safari/537.36"
            ),
            "Accept": "text/html,application/xhtml+xml",
            "Accept-Language": "en-US,en;q=0.9",
        }

    @staticmethod
    def search(
        search_statement: str,
        max_results: int = 4,
        *,
        raw_query: bool = False,
        status: str = "internet web fallback",
    ) -> list[dict]:
        source_query = bool(
            re.search(
                r"\b(pdf|opinion|order|complaint|docket|filetype:|site:)\b",
                search_statement,
                flags=re.I,
            )
            or re.search(
                r"\b[A-Z][A-Za-z0-9'.& -]{1,90}?\s+v\.?\s+" r"[A-Z][A-Za-z0-9'.& -]{1,90}",
                search_statement,
            )
        )
        verify_ssl = WebSearch._requests_verify()
        if verify_ssl is False:
            urllib3.disable_warnings(urllib3.exceptions.InsecureRequestWarning)

        headers = WebSearch._browser_headers()
        query_candidates = WebSearch._query_candidates(
            search_statement=search_statement,
            raw_query=raw_query,
            source_query=source_query,
        )

        last_error = ""
        for attempt, query in enumerate(query_candidates, start=1):
            endpoints = (
                f"https://html.duckduckgo.com/html/?q={quote_plus(query)}",
                f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}",
                f"https://www.bing.com/search?q={quote_plus(query)}",
                f"https://search.brave.com/search?q={quote_plus(query)}&source=web",
            )
            for url in endpoints:
                try:
                    response = requests.get(
                        url,
                        headers=headers,
                        timeout=10,
                        verify=verify_ssl,
                    )
                    response.raise_for_status()
                except requests.exceptions.SSLError as error:
                    logging.warning("Web search TLS verification failed: %s", error)
                    last_error = str(error)
                    continue
                except requests.exceptions.RequestException as error:
                    logging.warning("Web search request failed: %s", error)
                    last_error = str(error)
                    continue

                if "lite.duckduckgo.com" in url:
                    results = WebSearch.parse_duckduckgo_lite_results(
                        response.text,
                        max_results=max_results,
                        status=f"{status}; query_variant={attempt}",
                    )
                elif "bing.com/search" in url:
                    results = WebSearch.parse_bing_results(
                        response.text,
                        max_results=max_results,
                        status=f"{status}; query_variant={attempt}",
                    )
                elif "search.brave.com/search" in url:
                    results = WebSearch.parse_brave_results(
                        response.text,
                        max_results=max_results,
                        status=f"{status}; query_variant={attempt}",
                    )
                else:
                    results = WebSearch.parse_duckduckgo_results(
                        response.text,
                        max_results=max_results,
                        status=f"{status}; query_variant={attempt}",
                    )

                if results:
                    return results

                last_error = "No parseable web results."

            # Small delay looks less bot-like and reduces soft blocks.
            time.sleep(0.2)

        if last_error:
            logging.warning(
                "Web search returned no results for %r: %s", search_statement, last_error
            )
        return []

    @staticmethod
    def _query_candidates(
        *,
        search_statement: str,
        raw_query: bool,
        source_query: bool,
    ) -> list[str]:
        base = re.sub(r"\s+", " ", str(search_statement or "").strip())
        if not base:
            return []

        candidates: list[str] = []

        def add(value: str) -> None:
            value = re.sub(r"\s+", " ", value.strip())
            if value and value not in candidates:
                candidates.append(value)

        if raw_query or source_query:
            add(base)
        else:
            add(f"{base} lawsuit court filing")
            add(f"{base} settlement legal dispute")

        # Keep at least one plain-language variant.
        add(base)

        broadened = WebSearch._broaden_query(base)
        if broadened != base:
            add(broadened)
            add(f"{broadened} lawsuit")

        return candidates[:4]

    @staticmethod
    def _broaden_query(query: str) -> str:
        value = str(query or "")
        # Remove brittle amount/year noise that often kills result pages.
        value = re.sub(r"\$?\d+(?:\.\d+)?\s*(?:billion|million|bn|m)?", " ", value, flags=re.I)
        value = re.sub(r"\b(19|20)\d{2}\b", " ", value)
        value = re.sub(r"\s+", " ", value).strip()

        tokens = value.split(" ")
        if len(tokens) > 10:
            value = " ".join(tokens[:10])
        return value.strip()

    @staticmethod
    def _result_object(
        *,
        index: int,
        url: str,
        title: str,
        snippet: str,
        status: str,
        fetch_enabled: bool,
        fetch_limit: int,
    ) -> dict:
        text = f"{title}\n{snippet}\nSource: {url}".strip()
        source_quality = "search_lead"
        result_status = status

        if fetch_enabled and index <= fetch_limit:
            fetched_text = WebSearch.fetch_result_text(url)
            if len(fetched_text) >= max(1200, len(text) * 2):
                text = f"{title}\nSource: {url}\n\n{fetched_text}"
                source_quality = "web_full_text"
                result_status = f"{status}; fetched full text"

        return {
            "id": f"web-{index}",
            "case_name": title,
            "court": "Web",
            "absolute_url": url,
            "status": result_status,
            "date_filed": "",
            "text": text,
            "prompt_text": f"[{index}] {title}, as sourced from the web at {url}:",
            "ui_text": f"Web: [{index}] {title}",
            "ui_url": url,
            "_source_quality": source_quality,
        }

    @staticmethod
    def _is_probably_result_url(url: str) -> bool:
        lowered = str(url or "").lower()
        if not lowered.startswith("http"):
            return False
        if lowered.startswith(("javascript:", "mailto:")):
            return False
        blocked_hosts = (
            "duckduckgo.com",
            "start.duckduckgo.com",
            "search.brave.com",
            "cdn.search.brave.com",
            "www.bing.com",
            "bing.com",
        )
        host = urlparse(lowered).netloc
        if any(host.endswith(blocked) for blocked in blocked_hosts):
            return False
        return True

    @staticmethod
    def _snippet_near_anchor(markup: str, anchor_start: int, anchor_end: int) -> str:
        window = markup[anchor_end : min(len(markup), anchor_end + 320)]
        snippet = re.sub(r"(?is)<.*?>", " ", window)
        snippet = WebSearch.clean_html(snippet)
        if not snippet:
            # fallback to small pre-context
            pre = markup[max(0, anchor_start - 160) : anchor_start]
            snippet = WebSearch.clean_html(re.sub(r"(?is)<.*?>", " ", pre))
        return snippet[:280]

    @staticmethod
    def parse_generic_search_links(
        markup: str,
        max_results: int,
        status: str = "internet web fallback",
    ) -> list[dict]:
        anchor_pattern = re.compile(
            r'(?is)<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>'
        )
        fetch_enabled = not agent_fast_search.get() and os.environ.get(
            "WEB_SEARCH_FETCH_RESULT_TEXT", "true"
        ).lower() in {"1", "true", "yes", "on"}
        fetch_limit = int(os.environ.get("WEB_SEARCH_FETCH_MAX_RESULTS", "8"))

        seen_urls: set[str] = set()
        results: list[dict] = []
        for match in anchor_pattern.finditer(markup):
            if len(results) >= max_results:
                break
            raw_url = match.group(1)
            raw_title = match.group(2)
            url = WebSearch.clean_duckduckgo_url(raw_url)
            if raw_url.startswith("//"):
                url = WebSearch.clean_duckduckgo_url(f"https:{raw_url}")
            title = WebSearch.clean_html(raw_title)
            if not url or not title:
                continue
            if not WebSearch._is_probably_result_url(url):
                continue
            if url in seen_urls:
                continue
            if len(title) < 8:
                continue

            snippet = WebSearch._snippet_near_anchor(markup, match.start(), match.end())
            index = len(results) + 1
            results.append(
                WebSearch._result_object(
                    index=index,
                    url=url,
                    title=title,
                    snippet=snippet,
                    status=status,
                    fetch_enabled=fetch_enabled,
                    fetch_limit=fetch_limit,
                )
            )
            seen_urls.add(url)

        return results

    @staticmethod
    def parse_duckduckgo_results(
        markup: str,
        max_results: int,
        status: str = "internet web fallback",
    ) -> list[dict]:
        blocks = re.findall(
            r'(?is)<a[^>]+class=["\'][^"\']*result__a[^"\']*["\'][^>]*href=["\']([^"\']+)["\'][^>]*>(.*?)</a>.*?'
            r'<(?:a|div|span)[^>]+class=["\'][^"\']*result__snippet[^"\']*["\'][^>]*>(.*?)</(?:a|div|span)>',
            markup,
        )
        results = []

        fetch_enabled = not agent_fast_search.get() and os.environ.get(
            "WEB_SEARCH_FETCH_RESULT_TEXT", "true"
        ).lower() in {"1", "true", "yes", "on"}
        fetch_limit = int(os.environ.get("WEB_SEARCH_FETCH_MAX_RESULTS", "8"))

        for index, (raw_url, raw_title, raw_snippet) in enumerate(blocks[:max_results], start=1):
            url = WebSearch.clean_duckduckgo_url(raw_url)
            title = WebSearch.clean_html(raw_title)
            snippet = WebSearch.clean_html(raw_snippet)

            if not url or not title:
                continue

            results.append(
                WebSearch._result_object(
                    index=index,
                    url=url,
                    title=title,
                    snippet=snippet,
                    status=status,
                    fetch_enabled=fetch_enabled,
                    fetch_limit=fetch_limit,
                )
            )

        if results:
            return results
        return WebSearch.parse_generic_search_links(markup, max_results, status)

    @staticmethod
    def parse_duckduckgo_lite_results(
        markup: str,
        max_results: int,
        status: str = "internet web fallback",
    ) -> list[dict]:
        links = re.findall(
            r'<a[^>]+href="([^"]+)"[^>]*>(.*?)</a>',
            markup,
            flags=re.S,
        )
        results = []
        fetch_enabled = not agent_fast_search.get() and os.environ.get(
            "WEB_SEARCH_FETCH_RESULT_TEXT", "true"
        ).lower() in {"1", "true", "yes", "on"}
        fetch_limit = int(os.environ.get("WEB_SEARCH_FETCH_MAX_RESULTS", "8"))

        for raw_url, raw_title in links:
            if len(results) >= max_results:
                break

            href = raw_url if raw_url.startswith("http") else f"https:{raw_url}"
            if "/l/?" not in href and "/l/" not in href:
                continue

            url = WebSearch.clean_duckduckgo_url(href)
            title = WebSearch.clean_html(raw_title)
            if not url or not title:
                continue
            if not url.startswith("http"):
                continue

            index = len(results) + 1
            results.append(
                WebSearch._result_object(
                    index=index,
                    url=url,
                    title=title,
                    snippet="",
                    status=status,
                    fetch_enabled=fetch_enabled,
                    fetch_limit=fetch_limit,
                )
            )

        if results:
            return results
        return WebSearch.parse_generic_search_links(markup, max_results, status)

    @staticmethod
    def parse_bing_results(
        markup: str,
        max_results: int,
        status: str = "internet web fallback",
    ) -> list[dict]:
        blocks = re.findall(
            r'(?is)<li[^>]+class=["\'][^"\']*b_algo[^"\']*["\'][^>]*>(.*?)</li>',
            markup,
        )
        results: list[dict] = []
        fetch_enabled = not agent_fast_search.get() and os.environ.get(
            "WEB_SEARCH_FETCH_RESULT_TEXT", "true"
        ).lower() in {"1", "true", "yes", "on"}
        fetch_limit = int(os.environ.get("WEB_SEARCH_FETCH_MAX_RESULTS", "8"))
        seen: set[str] = set()

        for block in blocks:
            if len(results) >= max_results:
                break

            link_match = re.search(
                r'(?is)<h2[^>]*>.*?<a[^>]+href=["\']([^"\']+)["\'][^>]*>(.*?)</a>',
                block,
            )
            if not link_match:
                continue

            url = WebSearch.clean_duckduckgo_url(link_match.group(1))
            title = WebSearch.clean_html(link_match.group(2))
            if not url or not title:
                continue
            if not WebSearch._is_probably_result_url(url):
                continue
            if url in seen:
                continue

            snippet_match = re.search(
                r'(?is)<p[^>]*>(.*?)</p>',
                block,
            )
            snippet = WebSearch.clean_html(snippet_match.group(1)) if snippet_match else ""

            index = len(results) + 1
            results.append(
                WebSearch._result_object(
                    index=index,
                    url=url,
                    title=title,
                    snippet=snippet,
                    status=status,
                    fetch_enabled=fetch_enabled,
                    fetch_limit=fetch_limit,
                )
            )
            seen.add(url)

        if results:
            return results
        return WebSearch.parse_generic_search_links(markup, max_results, status)

    @staticmethod
    def parse_brave_results(
        markup: str,
        max_results: int,
        status: str = "internet web fallback",
    ) -> list[dict]:
        # Brave SERP often ships clean outbound links directly in <a href>.
        # Generic extraction works well when we filter internal hosts.
        return WebSearch.parse_generic_search_links(markup, max_results, status)

    @staticmethod
    def fetch_result_text(url: str) -> str:
        """
        Promote legal search-result pages/PDFs from snippets to usable context.
        Failures return an empty string so ordinary web search remains resilient.
        """
        try:
            response = requests.get(
                url,
                headers=WebSearch._browser_headers(),
                timeout=int(os.environ.get("WEB_SEARCH_FETCH_TIMEOUT", "15")),
                verify=WebSearch._requests_verify(),
            )
            if response.status_code >= 400:
                return ""
        except Exception:
            return ""

        max_bytes = int(os.environ.get("WEB_SEARCH_FETCH_MAX_BYTES", "5000000"))
        content = response.content[:max_bytes]
        content_type = response.headers.get("content-type", "").lower()
        parsed = urlparse(response.url or url)
        path = parsed.path.lower()
        netloc = parsed.netloc.lower()

        if netloc.endswith("law360.com") or netloc.endswith(".law360.com"):
            return ""

        try:
            if "pdf" in content_type or path.endswith(".pdf"):
                return WebSearch.extract_pdf_text(content)

            if "html" in content_type or "text/" in content_type:
                markup = content.decode(response.encoding or "utf-8", errors="ignore")
                text = WebSearch.extract_html_text(markup)
                if re.search(r"\b(account/login|return_url|subscribe|sign in)\b", text, re.I):
                    return ""
                return text
        except Exception:
            return ""

        return ""

    @staticmethod
    def extract_pdf_text(content: bytes) -> str:
        if not WebSearch.looks_like_complete_pdf(content):
            return ""

        try:
            logging.getLogger("pypdf").setLevel(logging.CRITICAL)
            reader = PdfReader(io.BytesIO(content))
        except Exception:
            return ""

        max_chars = int(os.environ.get("WEB_SEARCH_FETCH_MAX_CHARS", "60000"))
        parts = []
        remaining = max_chars

        for page in reader.pages:
            if remaining <= 0:
                break
            page_text = page.extract_text() or ""
            if not page_text.strip():
                continue
            page_text = page_text[:remaining]
            parts.append(page_text)
            remaining -= len(page_text)

        return WebSearch.clean_extracted_text("\n\n".join(parts))

    @staticmethod
    def looks_like_complete_pdf(content: bytes) -> bool:
        stripped = content.lstrip()
        if not stripped.startswith(b"%PDF"):
            return False

        tail = stripped[-min(len(stripped), 1024 * 1024) :]
        return b"%%EOF" in tail

    @staticmethod
    def extract_html_text(markup: str) -> str:
        if re.search(
            r"\b(403 Forbidden|404 Not Found|Just a moment|Access denied)\b",
            markup,
            flags=re.I,
        ):
            return ""

        max_chars = int(os.environ.get("WEB_SEARCH_FETCH_MAX_CHARS", "60000"))
        markup = re.sub(r"(?is)<(script|style|noscript).*?</\1>", " ", markup)
        text = html2text.html2text(markup)
        return WebSearch.clean_extracted_text(text)[:max_chars]

    @staticmethod
    def clean_extracted_text(value: str) -> str:
        value = re.sub(r"\r\n?", "\n", value or "")
        value = re.sub(r"[ \t]+", " ", value)
        value = re.sub(r"\n{3,}", "\n\n", value)
        return value.strip()

    @staticmethod
    def clean_duckduckgo_url(raw_url: str) -> str:
        raw_url = html.unescape(raw_url)
        parsed = urlparse(raw_url)

        if parsed.netloc.endswith("duckduckgo.com") and parsed.path.startswith("/l/"):
            uddg = parse_qs(parsed.query).get("uddg", [""])[0]
            return unquote(uddg)

        return raw_url

    @staticmethod
    def _requests_verify() -> bool | str:
        verify_ssl = os.environ.get("WEB_SEARCH_VERIFY_SSL", "true").lower()
        if verify_ssl in {"0", "false", "no"}:
            return False

        for env_key in ("WEB_SEARCH_CA_BUNDLE", "REQUESTS_CA_BUNDLE", "SSL_CERT_FILE"):
            ca_bundle = os.environ.get(env_key, "").strip()
            if ca_bundle:
                return ca_bundle

        return True

    @staticmethod
    def clean_html(value: str) -> str:
        value = re.sub(r"<.*?>", "", value)
        value = html.unescape(value)
        value = re.sub(r"\s+", " ", value)
        return value.strip()
