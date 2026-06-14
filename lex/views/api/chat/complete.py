import json
import os
import queue
import re
import threading
import traceback
from datetime import date
from concurrent.futures import ThreadPoolExecutor, as_completed

from flask import current_app, jsonify, request, Response
import ollama

from lex.prompts import (
    accuracy_guard_text,
    build_authority_timeline_guard,
    build_source_curation_prompt_from_candidates,
    build_synthesis_thinking_prompt,
    build_source_compression_prompt,
    build_upload_continuation_effective_message,
    messages_for_prompt,
    prompt_role,
    text_completion_base_prompt,
    text_completion_history_prompt,
    text_completion_rag_prompt,
)
from lex.utils import (
    list_available_models,
    get_limiter,
    get_openai_client,
    get_openai_model_name,
)
from lex.search_targets import (
    SearchTarget,
    get_search_target_spec,
    is_search_target,
    search_target_ids,
)

def _get_int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except Exception:
        return default


def _truncate_text(text: str, max_chars: int, label: str = "text") -> str:
    if max_chars <= 0:
        return f"[{label} omitted to fit the model context window.]"

    if len(text) <= max_chars:
        return text

    marker = f"\n\n[{label} truncated to fit the model context window.]"
    keep_chars = max(0, max_chars - len(marker))
    return text[:keep_chars].rstrip() + marker


def _bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default

    return value.strip().lower() in {"1", "true", "yes", "on"}


_CURRENT_LAW_RE = re.compile(
    r"\b(current|currently|today|latest|newest|modern|now|present law|as of now)\b",
    re.I,
)
_HISTORICAL_DATE_RE = re.compile(
    r"\b(?:as\s+of|in|on|during|before|through|by|packet(?:\s+is|\s+from)?|"
    r"assignment(?:\s+is|\s+from)?|facts?(?:\s+from|\s+in)?|events?(?:\s+from|\s+in)?|"
    r"filed|dated|incident(?:\s+in)?|at\s+the\s+time(?:\s+of)?)\s+"
    r"((?:19|20)\d{2}(?:[-/]\d{1,2}(?:[-/]\d{1,2})?)?)\b",
    re.I,
)


def _parse_partial_date(value: str, default_end: bool = True) -> date | None:
    value = str(value or "").strip()
    match = re.search(r"\b((?:18|19|20)\d{2})(?:[-/](\d{1,2})(?:[-/](\d{1,2}))?)?\b", value)
    if not match:
        return None

    year = int(match.group(1))
    month = int(match.group(2) or (12 if default_end else 1))
    day = int(match.group(3) or (31 if default_end else 1))

    try:
        return date(year, month, day)
    except ValueError:
        if default_end:
            for fallback_day in [30, 29, 28]:
                try:
                    return date(year, month, fallback_day)
                except ValueError:
                    continue
        return None


def _extract_historical_cutoff_date(
    user_request: str,
    attachments: list[dict],
) -> date | None:
    if not _bool_env("AUTHORITY_TIMELINE_FILTER", True):
        return None

    if _CURRENT_LAW_RE.search(user_request or ""):
        return None

    candidates: list[date] = []
    search_chunks = [str(user_request or "")]

    attachment_chars = _get_int_env("AUTHORITY_TIMELINE_ATTACHMENT_SCAN_CHARS", 12000)
    for attachment in attachments or []:
        name = str(attachment.get("name") or "")
        text = str(attachment.get("text") or "")[:attachment_chars]
        search_chunks.append(f"{name}\n{text}")

    for chunk in search_chunks:
        for match in _HISTORICAL_DATE_RE.finditer(chunk):
            parsed = _parse_partial_date(match.group(1), default_end=True)
            if parsed:
                candidates.append(parsed)

    if not candidates:
        return None

    today = date.today()
    plausible = [candidate for candidate in candidates if 1800 <= candidate.year <= today.year]
    if not plausible:
        return None

    return min(plausible)


def _source_date(result: dict) -> date | None:
    for key in ["date_filed", "date", "publication_date", "effective_on"]:
        parsed = _parse_partial_date(str(result.get(key) or ""), default_end=False)
        if parsed:
            return parsed

    for value in [result.get("status"), result.get("prompt_text"), result.get("text")]:
        parsed = _parse_partial_date(str(value or "")[:500], default_end=False)
        if parsed:
            return parsed

    return None


def _apply_authority_timeline_filter(search_results: dict, cutoff: date | None) -> dict:
    if cutoff is None:
        return search_results

    annotated = {}
    for search_target in search_target_ids():
        annotated[search_target] = []
        for result in search_results.get(search_target) or []:
            copied = dict(result)
            source_date = _source_date(copied)

            if source_date is None:
                status = "unknown_date"
                note = (
                    f"Authority timeline: source date unknown. Do not treat as governing "
                    f"law as of {cutoff.isoformat()} unless the text itself proves it."
                )
            elif source_date > cutoff:
                status = "later_authority"
                note = (
                    f"Authority timeline: this source is dated {source_date.isoformat()}, "
                    f"after the historical cutoff {cutoff.isoformat()}. Treat it only as "
                    "later authority or a modern analogy, not governing law at the time."
                )
                copied["_source_quality"] = (
                    "later_authority"
                    if copied.get("_source_quality") != "search_lead"
                    else copied.get("_source_quality")
                )
            else:
                status = "available_at_cutoff"
                note = (
                    f"Authority timeline: source date {source_date.isoformat()} is on or "
                    f"before the historical cutoff {cutoff.isoformat()}."
                )

            copied["_authority_timeline_status"] = status
            copied["_authority_timeline_note"] = note
            copied["_authority_timeline_cutoff"] = cutoff.isoformat()
            if note not in str(copied.get("status") or ""):
                copied["status"] = "; ".join(part for part in [copied.get("status"), note] if part)
            annotated[search_target].append(copied)

    return annotated


_UPLOAD_CONTINUATION_RE = re.compile(
    r"^(?:"
    r"here\s+(?:is|are)|"
    r"here'?s|"
    r"attached|"
    r"upload(?:ed|ing)?|"
    r"see\s+(?:attached|file|pdf)|"
    r"this\s+is\s+the\s+(?:packet|file|pdf|document)|"
    r"the\s+(?:packet|file|pdf|document)|"
    r"(?:packet|file|pdf|document)\s+attached|"
    r"provided"
    r")\b",
    re.I,
)
_SUBSTANTIVE_REQUEST_RE = re.compile(
    r"\b(?:analy[sz]e|research|draft|summari[sz]e|explain|compare|answer|"
    r"defen[cs]e|defend|review|fix|make|write|tell|argue|evaluate|"
    r"is\s+this\s+true)\b",
    re.I,
)


def _is_upload_continuation_message(message: str) -> bool:
    normalized = re.sub(r"\s+", " ", str(message or "")).strip()
    normalized = normalized.strip(" .,!?:;\"'")
    if not normalized:
        return False

    lower = normalized.lower()
    if lower in {
        "attached",
        "uploaded",
        "here",
        "here it is",
        "here is the packet",
        "here's the packet",
        "this is the packet",
        "the packet",
        "packet",
        "file",
        "pdf",
        "document",
        "file attached",
        "pdf attached",
        "document attached",
    }:
        return True

    if len(normalized) > 240 and _SUBSTANTIVE_REQUEST_RE.search(normalized):
        return False

    return bool(_UPLOAD_CONTINUATION_RE.search(normalized)) and not bool(
        _SUBSTANTIVE_REQUEST_RE.search(normalized)
    )


def _last_actionable_user_message(history: list[dict]) -> str:
    for item in reversed(history or []):
        if str(item.get("role") or "").strip().lower() != "user":
            continue

        content = re.sub(r"\s+", " ", str(item.get("content") or "")).strip()
        if content and not _is_upload_continuation_message(content):
            return content

    return ""


def _resolve_effective_message(
    message: str,
    attachments: list[dict],
    history: list[dict],
) -> str:
    if not attachments or not _is_upload_continuation_message(message):
        return message

    prior_request = _last_actionable_user_message(history)
    if not prior_request:
        return message

    return build_upload_continuation_effective_message(
        prior_request=prior_request,
        current_message=message,
    )


def _normalize_key_part(value: object) -> str:
    value = str(value or "").strip().lower()
    value = re.sub(r"^\[(?:s)?\d+\]\s*", "", value)
    value = re.sub(r"https?://", "", value)
    value = value.rstrip("/")
    value = re.sub(r"\s+", " ", value)
    return value


def _search_result_key(result: dict) -> tuple[str, str] | None:
    url = _normalize_key_part(result.get("ui_url") or result.get("absolute_url"))
    if url:
        return ("url", url)

    title = _normalize_key_part(result.get("case_name") or result.get("ui_text"))
    court = _normalize_key_part(result.get("court"))
    date_filed = _normalize_key_part(result.get("date_filed"))
    if title:
        return ("title", f"{title}|{court}|{date_filed}")

    result_id = _normalize_key_part(result.get("id"))
    if result_id:
        return ("id", result_id)

    prompt_text = _normalize_key_part(result.get("prompt_text"))
    if prompt_text:
        return ("prompt", prompt_text)

    return None


def _dedupe_search_results(search_results: dict) -> dict:
    deduped = {}
    seen = set()

    for search_target in search_target_ids():
        deduped[search_target] = []

        for result in search_results.get(search_target) or []:
            key = _search_result_key(result)
            if key and key in seen:
                continue

            if key:
                seen.add(key)

            deduped[search_target].append(result)

    return deduped


def _build_history_text(history: list[dict], max_chars: int) -> str:
    if max_chars <= 0:
        return ""

    selected = []
    remaining = max_chars

    # Keep the most recent turns first. Older turns are the least useful when
    # context has to be reduced.
    for past_message in reversed(history):
        role = past_message["role"]
        content = str(past_message["content"])
        line = f"{role}: {content}\n"

        if len(line) > remaining:
            if selected:
                selected.append(
                    "system: Earlier conversation omitted to fit the model context window.\n"
                )
                break

            truncated_content = _truncate_text(
                content,
                max(0, remaining - len(role) - 3),
                "conversation history",
            )
            selected.append(f"{role}: {truncated_content}\n")
            break

        selected.append(line)
        remaining -= len(line)

    selected.reverse()
    return "".join(selected)


def _split_text(text: str, chunk_chars: int) -> list[str]:
    return [text[index : index + chunk_chars] for index in range(0, len(text), chunk_chars)]


def _sanitize_status_note(text: str, fallback: str = "") -> str:
    note = re.sub(r"\s+", " ", str(text or "")).strip()
    note = re.sub(r"^```(?:text|markdown)?|```$", "", note).strip()
    return (note or fallback)[:700]


def _summarize_sources_for_status(search_results: dict) -> list[dict]:
    summary = []
    for search_target in search_target_ids():
        results = search_results.get(search_target) or []
        if not results:
            continue
        titles = []
        for result in results[:3]:
            title = _source_title(result)
            if title and title not in titles:
                titles.append(title[:160])
        summary.append(
            {
                "search_target": search_target,
                "count": len(results),
                "sample_titles": titles,
            }
        )
    return summary


def _run_text_completion(
    model: str,
    prompt: str,
    max_tokens: int | None = None,
    tool_route: str | None = None,
) -> str:
    if tool_route:
        current_app.logger.warning("TOOL POST %s start model=%s", tool_route, model)

    messages = messages_for_prompt(
        prompt,
        role=prompt_role("completion_context"),
        include_source_tools=True,
        include_agent_tools=True,
    )

    if model.startswith("ollama"):
        ollama_client = ollama.Client(host=os.environ["OLLAMA_API_URL"])
        options = {"temperature": 0.0}
        if max_tokens:
            options["num_predict"] = max_tokens

        response = ollama_client.chat(
            model=model.replace("ollama/", ""),
            options=options,
            messages=messages,
        )
        output = response["message"]["content"] or ""
        if tool_route:
            current_app.logger.warning("TOOL POST %s finish chars=%s", tool_route, len(output))
        return output

    openai_client = get_openai_client()
    response = openai_client.chat.completions.create(
        model=get_openai_model_name(model),
        temperature=0.0,
        max_tokens=max_tokens,
        messages=messages,
        timeout=60,
    )
    output = response.choices[0].message.content or ""
    if tool_route:
        current_app.logger.warning("TOOL POST %s finish chars=%s", tool_route, len(output))
    return output


def _compress_source_text(
    text: str,
    source_label: str,
    user_request: str,
    model: str,
    target_chars: int,
) -> str:
    if not _bool_env("TEXT_COMPLETION_COMPRESS_RAG_CONTEXT", True):
        return _truncate_text(text, target_chars, "source text")

    chunk_chars = _get_int_env("TEXT_COMPLETION_COMPRESSION_CHUNK_CHARS", 40000)
    max_chunks = _get_int_env("TEXT_COMPLETION_MAX_COMPRESSION_CHUNKS_PER_SOURCE", 8)
    chunks = _split_text(text, chunk_chars)

    if len(chunks) > max_chunks:
        chunk_chars = max(chunk_chars, (len(text) // max_chunks) + 1)
        chunks = _split_text(text, chunk_chars)

    compressed_chunks = []
    chunk_target_chars = max(1200, target_chars // max(1, len(chunks)))

    for index, chunk in enumerate(chunks, start=1):
        chunk_label = source_label
        if len(chunks) > 1:
            chunk_label = f"{source_label} (part {index} of {len(chunks)})"

        prompt = build_source_compression_prompt(
            chunk,
            chunk_label,
            user_request,
            chunk_target_chars,
        )
        max_tokens = max(300, chunk_target_chars // 3)
        compressed = _run_text_completion(
            model,
            prompt,
            max_tokens=max_tokens,
            tool_route="/api/tools/agent/source-compression",
        ).strip()

        if compressed:
            compressed_chunks.append(compressed)

    compressed_text = "\n\n".join(compressed_chunks).strip()

    if not compressed_text:
        return _truncate_text(text, target_chars, "source text")

    if len(compressed_text) > target_chars:
        prompt = build_source_compression_prompt(
            compressed_text,
            source_label,
            user_request,
            target_chars,
        )
        max_tokens = max(300, target_chars // 3)
        compressed_text = _run_text_completion(
            model,
            prompt,
            max_tokens=max_tokens,
            tool_route="/api/tools/agent/source-compression",
        ).strip()

    if len(compressed_text) > target_chars:
        return _truncate_text(compressed_text, target_chars, "compressed source text")

    return f"[Compressed source text]\n{compressed_text}"


def _prepare_result_text(
    result: dict,
    user_request: str,
    model: str,
    target_chars: int,
) -> str:
    text = str(result.get("text") or "").strip()

    if len(text) <= target_chars:
        return text

    source_label = (result.get("prompt_text") or result.get("ui_text") or "source").strip()

    try:
        return _compress_source_text(
            text,
            source_label,
            user_request,
            model,
            target_chars,
        )
    except Exception:
        current_app.logger.error(traceback.format_exc())
        return _truncate_text(text, target_chars, "source text")


def _prepare_attachment_text(
    attachment: dict,
    user_request: str,
    model: str,
    target_chars: int,
) -> str:
    text = str(attachment.get("text") or "").strip()

    if len(text) <= target_chars:
        return text

    source_label = f"Uploaded file: {attachment.get('name') or 'attachment'}"

    try:
        return _compress_source_text(
            text,
            source_label,
            user_request,
            model,
            target_chars,
        )
    except Exception:
        current_app.logger.error(traceback.format_exc())
        return _truncate_text(text, target_chars, "attachment text")


def _build_attachments_text(
    attachments: list[dict],
    max_chars: int,
    user_request: str,
    model: str,
) -> str:
    if max_chars <= 0:
        return ""

    per_attachment_chars = _get_int_env("TEXT_COMPLETION_MAX_ATTACHMENT_CHARS", 20000)
    attachments_txt = ""

    for index, attachment in enumerate(attachments, start=1):
        available_chars = max_chars - len(attachments_txt)
        if available_chars <= 0:
            break

        name = str(attachment.get("name") or f"attachment-{index}").strip()
        mime_type = str(attachment.get("mime_type") or "unknown").strip()
        label = f"[Uploaded file {index}] {name} ({mime_type}):"
        attachment_target_chars = min(
            per_attachment_chars,
            max(0, available_chars - len(label) - 2),
        )
        if attachment_target_chars <= 0:
            break

        attachment_text = _prepare_attachment_text(
            attachment,
            user_request,
            model,
            attachment_target_chars,
        )
        block = f"{label}\n{attachment_text}\n\n"

        if len(block) > available_chars:
            block = _truncate_text(block, available_chars, "uploaded file context")

        attachments_txt += block

    return attachments_txt


def _source_title(result: dict) -> str:
    return str(
        result.get("case_name")
        or result.get("ui_text")
        or result.get("prompt_text")
        or "Untitled source"
    ).strip()


def _source_url(result: dict) -> str:
    return str(result.get("ui_url") or result.get("absolute_url") or "").strip()


def _source_excerpt(result: dict, max_chars: int) -> str:
    parts = [
        str(result.get("status") or "").strip(),
        str(result.get("prompt_text") or "").strip(),
        str(result.get("text") or "").strip(),
    ]
    text = "\n".join(part for part in parts if part)
    text = re.sub(r"\s+", " ", text).strip()
    return _truncate_text(text, max_chars, "source excerpt")


def _infer_source_quality(search_target: str, result: dict) -> str:
    quality = str(result.get("_source_quality") or "").strip()
    if quality:
        return quality

    spec = get_search_target_spec(search_target)
    return spec.source_quality if spec else "primary_or_database_source"


def _allow_source_candidate(search_target: str, result: dict) -> bool:
    quality = _infer_source_quality(search_target, result)
    if quality == "search_lead" and not _bool_env(
        "TEXT_COMPLETION_ALLOW_SEARCH_LEADS_AS_SOURCES",
        False,
    ):
        return False

    return True


def _attachment_curation_excerpt(attachments: list[dict], max_chars: int) -> str:
    if max_chars <= 0 or not attachments:
        return ""

    blocks = []
    remaining = max_chars
    for index, attachment in enumerate(attachments, start=1):
        name = str(attachment.get("name") or f"attachment-{index}").strip()
        text = re.sub(r"\s+", " ", str(attachment.get("text") or "")).strip()
        label = f"[Uploaded file {index}] {name}: "
        available = remaining - len(label) - 2
        if available <= 0:
            break
        excerpt = _truncate_text(text, min(available, 1800), "uploaded file excerpt")
        block = f"{label}{excerpt}"
        blocks.append(block)
        remaining -= len(block) + 2

    return "\n\n".join(blocks)


def _assign_source_ids(search_results: dict) -> dict:
    source_index = 1
    assigned = {}

    for search_target in search_target_ids():
        assigned[search_target] = []
        for result in search_results.get(search_target) or []:
            copied = dict(result)
            copied["_source_id"] = copied.get("_source_id") or f"S{source_index}"
            assigned[search_target].append(copied)
            source_index += 1

    return assigned


def _build_source_curation_prompt(
    candidates: list[dict],
    attachments: list[dict],
    user_request: str,
    max_keep: int,
    pass_name: str = "balanced relevance pass",
) -> str:
    attachment_excerpt = _attachment_curation_excerpt(
        attachments,
        _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_ATTACHMENT_CHARS", 5000),
    )

    return build_source_curation_prompt_from_candidates(
        candidates=candidates,
        uploaded_context=attachment_excerpt,
        user_request=user_request,
        max_keep=max_keep,
        pass_name=pass_name,
    )


def _normalize_source_id(value: object) -> str:
    raw = str(value or "").strip().upper()
    if re.fullmatch(r"S\d+", raw):
        return raw

    match = re.search(r"\d+", raw)
    return f"S{match.group(0)}" if match else ""


def _source_id_number(source_id: str) -> int:
    match = re.search(r"\d+", source_id)
    return int(match.group(0)) if match else 10**9


def _parse_source_curation_votes(output: str, valid_source_ids: set[str]) -> list[dict]:
    """
    Extract source choices from free-form model text. This deliberately avoids
    JSON parsing: model output is advisory, and application code owns the shape.
    """
    votes = []
    seen = set()
    lines = [line.strip() for line in str(output or "").splitlines() if line.strip()]

    if not lines:
        lines = [str(output or "").strip()]

    for line in lines:
        for match in re.finditer(r"\bS\s*(\d+)\b", line, flags=re.I):
            source_id = f"S{match.group(1)}"
            if source_id not in valid_source_ids or source_id in seen:
                continue

            seen.add(source_id)
            relevance = "high" if re.search(r"\bhigh\b", line, flags=re.I) else "medium"
            reason = re.sub(r"\bS\s*\d+\b\s*\|?", "", line, count=1, flags=re.I).strip()
            reason = re.sub(r"^\W+", "", reason)
            votes.append(
                {
                    "source_id": source_id,
                    "relevance": relevance,
                    "reason": reason[:300],
                }
            )

    return votes


def _score_source_candidate(candidate: dict) -> int:
    quality = str(candidate.get("source_quality") or "")
    excerpt = str(candidate.get("excerpt") or "")
    title = str(candidate.get("title") or "")
    url = str(candidate.get("url") or "")
    score = 0

    if quality in {"primary_law_exact", "primary_law"}:
        score += 80
    elif quality == "web_full_text":
        score += 70
    elif quality == "primary_or_database_source":
        score += 65
    elif quality == "later_authority":
        score += 45
    elif quality == "treatment_signal":
        score += 35
    elif quality == "search_lead":
        score += 10

    if excerpt and "omitted" not in excerpt.lower():
        score += min(35, len(excerpt) // 80)
    if re.search(r"\b\d+\s+[A-Z][A-Za-z.0-9]*\s+\d+\b", excerpt):
        score += 12
    if title and not title.lower().startswith("search"):
        score += 8
    if url:
        score += 6
    timeline_status = str(candidate.get("authority_timeline_status") or "")
    if timeline_status == "available_at_cutoff":
        score += 18
    elif timeline_status == "later_authority":
        score -= 28
    elif timeline_status == "unknown_date":
        score -= 8
    if re.search(r"\b(no matching|lookup miss|not found|empty result)\b", excerpt, flags=re.I):
        score -= 60

    return score


def _deterministic_source_choices(
    candidates: list[dict],
    max_keep: int,
    excluded_ids: set[str] | None = None,
) -> list[dict]:
    if max_keep <= 0:
        return []

    excluded_ids = excluded_ids or set()
    ranked = sorted(
        candidates,
        key=lambda candidate: (
            -_score_source_candidate(candidate),
            _source_id_number(candidate["source_id"]),
        ),
    )
    choices = []

    for candidate in ranked:
        source_id = candidate["source_id"]
        if source_id in excluded_ids:
            continue
        choices.append(
            {
                "source_id": source_id,
                "relevance": "high" if _score_source_candidate(candidate) >= 80 else "medium",
                "reason": "Selected by deterministic source ranking.",
            }
        )
        if len(choices) >= max_keep:
            break

    return choices


def _collect_source_curation_choices(
    candidates: list[dict],
    attachments: list[dict],
    user_request: str,
    model: str,
    max_keep: int,
    pass_names_override: list[str] | None = None,
) -> list[dict]:
    valid_source_ids = {candidate["source_id"] for candidate in candidates}
    candidate_by_id = {candidate["source_id"]: candidate for candidate in candidates}
    pass_names = pass_names_override or [
        "primary-authority pass: favor court opinions, statutes, docket records, and exact citation matches",
        "request-match pass: favor sources that directly answer the user's specific issue",
        "noise-filter pass: reject broad search leads, false party-name hits, placeholders, and thin snippets",
        "coverage pass: keep a compact mix of the strongest distinct authorities",
    ]
    pass_count = min(
        len(pass_names),
        _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_PASSES", 3),
    )
    votes_by_id: dict[str, dict] = {}

    def run_curation_pass(pass_name: str) -> tuple[str, str | None, Exception | None]:
        prompt = _build_source_curation_prompt(
            candidates,
            attachments,
            user_request,
            max_keep,
            pass_name,
        )
        try:
            output = _run_text_completion(
                model,
                prompt,
                max_tokens=_get_int_env("TEXT_COMPLETION_SOURCE_CURATION_MAX_TOKENS", 1800),
                tool_route=f"/api/tools/agent/source-curation/{re.sub(r'[^a-z0-9]+', '-', pass_name.lower()).strip('-')[:60]}",
            )
            return pass_name, output, None
        except Exception as exc:
            return pass_name, None, exc

    selected_pass_names = pass_names[:pass_count]
    max_workers = min(
        len(selected_pass_names),
        _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_MAX_PARALLEL_AGENTS", 4),
    )
    app = current_app._get_current_object()

    def run_curation_pass_with_context(pass_name: str):
        with app.app_context():
            return run_curation_pass(pass_name)

    pass_outputs = []
    if selected_pass_names and max_workers > 1:
        with ThreadPoolExecutor(max_workers=max_workers) as executor:
            futures = [
                executor.submit(run_curation_pass_with_context, pass_name)
                for pass_name in selected_pass_names
            ]
            for future in as_completed(futures):
                pass_outputs.append(future.result())
    else:
        for pass_name in selected_pass_names:
            pass_outputs.append(run_curation_pass(pass_name))

    for pass_name, output, error in pass_outputs:
        if error is not None:
            current_app.logger.warning(
                "Source curation pass failed (%s); continuing with other passes.\n%s",
                pass_name,
                error,
            )
            continue

        for vote in _parse_source_curation_votes(output, valid_source_ids):
            source_id = vote["source_id"]
            existing = votes_by_id.setdefault(
                source_id,
                {
                    "source_id": source_id,
                    "votes": 0,
                    "high_votes": 0,
                    "reason": "",
                },
            )
            existing["votes"] += 1
            if vote["relevance"] == "high":
                existing["high_votes"] += 1
            if not existing["reason"] and vote["reason"]:
                existing["reason"] = vote["reason"]

    selected = sorted(
        votes_by_id.values(),
        key=lambda vote: (
            -vote["votes"],
            -vote["high_votes"],
            -_score_source_candidate(candidate_by_id[vote["source_id"]]),
            _source_id_number(vote["source_id"]),
        ),
    )
    choices = [
        {
            "source_id": vote["source_id"],
            "relevance": "high" if vote["high_votes"] else "medium",
            "reason": vote["reason"] or "Selected by source curation vote.",
        }
        for vote in selected[:max_keep]
    ]

    if _bool_env("TEXT_COMPLETION_SOURCE_CURATION_FILL_DETERMINISTIC", True):
        kept_ids = {choice["source_id"] for choice in choices}
        choices.extend(
            _deterministic_source_choices(
                candidates,
                max_keep - len(choices),
                excluded_ids=kept_ids,
            )
        )

    if not choices:
        choices = _deterministic_source_choices(candidates, max_keep)

    return choices[:max_keep]


def _curate_search_results(
    search_results: dict,
    attachments: list[dict],
    user_request: str,
    model: str,
    answer_plan: dict | None = None,
) -> dict:
    search_results = _assign_source_ids(search_results)

    answer_plan = answer_plan if isinstance(answer_plan, dict) else {}
    curation_policy = str(answer_plan.get("curation_policy") or "standard").strip().lower()
    if curation_policy not in {"skip", "light", "standard", "strict", "custom"}:
        curation_policy = "standard"

    if curation_policy == "skip" or not _bool_env("TEXT_COMPLETION_CURATE_SOURCES", True):
        return search_results

    max_candidates = _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_MAX_CANDIDATES", 80)
    max_keep = _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_MAX_KEEP", 18)
    excerpt_chars = _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_EXCERPT_CHARS", 1400)
    if curation_policy == "light":
        max_keep = max(max_keep, _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_LIGHT_KEEP", 28))
    elif curation_policy == "strict":
        max_keep = min(max_keep, _get_int_env("TEXT_COMPLETION_SOURCE_CURATION_STRICT_KEEP", 10))

    pass_names_override = None
    if isinstance(answer_plan.get("curation_passes"), list):
        pass_names_override = [
            str(item).strip()
            for item in answer_plan.get("curation_passes", [])[:6]
            if str(item or "").strip()
        ]
        if not pass_names_override:
            pass_names_override = None

    candidates = []
    lookup = {}

    for search_target in search_target_ids():
        for result in search_results.get(search_target) or []:
            source_id = result.get("_source_id")
            if not source_id:
                continue
            if not _allow_source_candidate(search_target, result):
                continue

            candidate = {
                "source_id": source_id,
                "search_target": search_target,
                "tool": str(result.get("_tool") or search_target).strip(),
                "source_quality": _infer_source_quality(search_target, result),
                "query": str(result.get("_search_statement") or "").strip(),
                "title": _source_title(result),
                "court": str(result.get("court") or "").strip(),
                "date_filed": str(result.get("date_filed") or "").strip(),
                "authority_timeline_status": str(
                    result.get("_authority_timeline_status") or ""
                ).strip(),
                "authority_timeline_note": str(
                    result.get("_authority_timeline_note") or ""
                ).strip(),
                "url": _source_url(result),
                "excerpt": _source_excerpt(result, excerpt_chars),
            }
            candidates.append(candidate)
            lookup[source_id] = (search_target, result)

            if len(candidates) >= max_candidates:
                break

        if len(candidates) >= max_candidates:
            break

    if not candidates:
        return {search_target: [] for search_target in search_target_ids()}

    keep_items = _collect_source_curation_choices(
        candidates,
        attachments,
        user_request,
        model,
        max_keep,
        pass_names_override=pass_names_override,
    )

    curated = {search_target: [] for search_target in search_target_ids()}
    kept_ids = set()

    for item in keep_items:
        if isinstance(item, str):
            source_id = _normalize_source_id(item)
            reason = ""
            relevance = "medium"
        elif isinstance(item, dict):
            source_id = _normalize_source_id(item.get("source_id"))
            reason = str(item.get("reason") or "").strip()
            relevance = str(item.get("relevance") or "medium").strip().lower()
        else:
            continue

        if source_id in kept_ids or source_id not in lookup:
            continue
        if relevance not in {"high", "medium"}:
            continue

        search_target, result = lookup[source_id]
        copied = dict(result)
        copied["_source_id"] = source_id
        copied["_source_relevance"] = relevance
        copied["_source_reason"] = reason
        curated[search_target].append(copied)
        kept_ids.add(source_id)

        if len(kept_ids) >= max_keep:
            break

    return curated


def _build_result_prompt_text(result: dict, fallback_source_id: str) -> str:
    source_id = str(result.get("_source_id") or fallback_source_id).strip()
    prompt_text = str(result.get("prompt_text") or "").strip()

    if prompt_text:
        prompt_text = re.sub(r"^\[(?:S)?\d+\]\s*", "", prompt_text, flags=re.I)
        timeline_note = str(result.get("_authority_timeline_note") or "").strip()
        if timeline_note:
            return f"[{source_id}] {timeline_note}\n{prompt_text}"
        return f"[{source_id}] {prompt_text}"

    title = _source_title(result)
    year = f" ({str(result.get('date_filed'))[:4]})" if result.get("date_filed") else ""
    court = f" {result.get('court')}" if result.get("court") else ""
    url = _source_url(result)
    source = f", as sourced from {url}" if url else ""
    timeline_note = str(result.get("_authority_timeline_note") or "").strip()
    timeline_prefix = f"{timeline_note}\n" if timeline_note else ""
    return f"[{source_id}] {timeline_prefix}{title}{year}{court}{source}:"


def _build_search_results_text(
    search_results: dict,
    max_chars: int,
    user_request: str,
    model: str,
) -> str:
    if max_chars <= 0:
        return ""

    per_result_chars = _get_int_env("TEXT_COMPLETION_MAX_RAG_CHARS_PER_RESULT", 12000)
    max_results_per_target = _get_int_env("TEXT_COMPLETION_MAX_RAG_RESULTS_PER_TARGET", 10)
    search_results_txt = ""
    result_items = []

    for search_target in search_target_ids():
        for result in (search_results.get(search_target) or [])[:max_results_per_target]:
            result_items.append(result)

    for source_index, result in enumerate(result_items, start=1):
        available_chars = max_chars - len(search_results_txt)
        if available_chars <= 0:
            break

        prompt_text = _build_result_prompt_text(result, f"S{source_index}")
        remaining_results = max(1, len(result_items) - source_index + 1)
        result_char_budget = per_result_chars
        if _bool_env("TEXT_COMPLETION_EXPAND_RAG_TO_AVAILABLE_BUDGET", True):
            result_char_budget = max(
                per_result_chars,
                (available_chars // remaining_results) - len(prompt_text) - 2,
            )

        result_target_chars = min(
            result_char_budget,
            max(0, available_chars - len(prompt_text) - 2),
        )
        if result_target_chars <= 0:
            break

        result_text = _prepare_result_text(
            result,
            user_request,
            model,
            result_target_chars,
        )
        block = f"{prompt_text}\n{result_text}\n\n"

        if len(block) > available_chars:
            block = _truncate_text(block, available_chars, "retrieved context")

        search_results_txt += block

    return search_results_txt


def _completion_status_note(
    model: str,
    user_request: str,
    search_results: dict,
    stage: str,
    fallback: str = "",
) -> str:
    try:
        prompt = build_synthesis_thinking_prompt(
            user_request=user_request,
            source_summary=_summarize_sources_for_status(search_results),
            stage=stage,
        )
        return _sanitize_status_note(
            _run_text_completion(
                model,
                prompt,
                max_tokens=_get_int_env("TEXT_COMPLETION_STATUS_NOTE_MAX_TOKENS", 220),
                tool_route=f"/api/tools/agent/status-note/{stage.replace(' ', '-')}",
            ),
            fallback,
        )
    except Exception:
        current_app.logger.warning(
            "Completion status note failed; skipping status note.\n%s",
            traceback.format_exc(),
        )
        return ""


def _completion_messages(
    *,
    model: str,
    message: str,
    attachments: list[dict],
    search_results: dict,
    history: list[dict],
    answer_plan: dict | None = None,
    emit=None,
) -> list[dict]:
    effective_message = _resolve_effective_message(message, attachments, history)
    answer_plan = answer_plan if isinstance(answer_plan, dict) else {}

    if emit:
        emit(
            {
                "event": "synthesis_started",
                "note": answer_plan.get("style") or "",
                "answer_plan": answer_plan,
            }
        )

    authority_cutoff = _extract_historical_cutoff_date(effective_message, attachments)
    guard_blocks = [accuracy_guard_text()]
    timeline_guard = build_authority_timeline_guard(authority_cutoff)
    if timeline_guard:
        guard_blocks.append(timeline_guard)
    guard_text = "\n\n".join(guard_blocks)

    prompt = text_completion_base_prompt()
    rag_prompt = text_completion_rag_prompt()
    history_prompt = text_completion_history_prompt()
    prompt = prompt.replace("{rag}", f"{guard_text}\n\n{{rag}}")

    max_input_tokens = _get_int_env("TEXT_COMPLETION_MAX_INPUT_TOKENS", 100000)
    max_input_chars = max_input_tokens * 4
    max_history_chars = _get_int_env("TEXT_COMPLETION_MAX_HISTORY_CHARS", 40000)
    reserved_response_chars = _get_int_env("TEXT_COMPLETION_RESERVED_RESPONSE_CHARS", 24000)

    prompt_without_history_or_rag = prompt
    prompt_without_history_or_rag = prompt_without_history_or_rag.replace("{history}", "")
    prompt_without_history_or_rag = prompt_without_history_or_rag.replace("{rag}", "")
    prompt_without_history_or_rag = prompt_without_history_or_rag.replace(
        "{request}",
        effective_message,
    )

    dynamic_budget = max_input_chars - len(prompt_without_history_or_rag) - reserved_response_chars
    dynamic_budget = max(0, dynamic_budget)
    history_budget = min(max_history_chars, dynamic_budget // 3)

    history_txt = _build_history_text(history, history_budget)
    if history_txt:
        history_prompt = history_prompt.replace("{history}", history_txt)
        prompt = prompt.replace("{history}", history_prompt)
    else:
        prompt = prompt.replace("{history}", "")

    used_for_history = len(history_prompt) if history_txt else 0
    attachment_budget = min(dynamic_budget // 3, dynamic_budget - used_for_history)
    attachment_budget = max(0, attachment_budget)
    attachments_txt = _build_attachments_text(
        attachments,
        attachment_budget,
        effective_message,
        model,
    )

    if attachments_txt:
        attachment_context = (
            "Here are uploaded files provided by the user:\n"
            f"{attachments_txt}"
            "----------------\n"
        )
        prompt = prompt.replace("{rag}", f"{attachment_context}{{rag}}")

    used_for_attachments = len(attachments_txt) if attachments_txt else 0
    rag_budget = max(0, dynamic_budget - used_for_history - used_for_attachments)

    search_results = _dedupe_search_results(search_results)
    search_results = _apply_authority_timeline_filter(search_results, authority_cutoff)

    curation_policy = str(answer_plan.get("curation_policy") or "standard").strip().lower()

    if emit and curation_policy != "skip":
        emit(
            {
                "event": "synthesis_thinking",
                "stage": "source curation",
                "note": _completion_status_note(
                    model,
                    effective_message,
                    search_results,
                    "source curation",
                    "",
                ),
            }
        )
        emit(
            {
                "event": "curation_started",
                "candidate_sources": sum(len(v) for v in search_results.values()),
                "curation_policy": curation_policy,
                "curation_agents": answer_plan.get("curation_passes") or [],
            }
        )
    elif emit:
        emit(
            {
                "event": "curation_skipped",
                "candidate_sources": sum(len(v) for v in search_results.values()),
                "note": "",
                "curation_policy": curation_policy,
            }
        )

    search_results = _curate_search_results(
        search_results,
        attachments,
        effective_message,
        model,
        answer_plan=answer_plan,
    )

    if emit:
        emit(
            {
                "event": "synthesis_thinking",
                "stage": "context assembly",
                "note": _completion_status_note(
                    model,
                    effective_message,
                    search_results,
                    "context assembly",
                    "",
                ),
            }
        )
        emit(
            {
                "event": "context_started",
                "kept_sources": sum(len(v) for v in search_results.values()),
            }
        )

    search_results_txt = _build_search_results_text(
        search_results,
        rag_budget,
        effective_message,
        model,
    )

    if search_results_txt:
        rag_prompt = rag_prompt.replace("{context}", search_results_txt)
        prompt = prompt.replace("{rag}", rag_prompt)
    else:
        prompt = prompt.replace("{rag}", "")

    prompt = prompt.replace("{request}", effective_message)
    style = str(answer_plan.get("style") or "").strip()
    follow_up_offer = str(answer_plan.get("follow_up_offer") or "").strip()
    if style or follow_up_offer:
        additions = []
        if style:
            additions.append(f"Autonomous answer strategy: {style}")
        if follow_up_offer:
            additions.append(
                "After the answer, briefly offer this optional next step only if it fits naturally: "
                f"{follow_up_offer}"
            )
        prompt = f"{prompt}\n\n" + "\n".join(additions)
    prompt = prompt.strip()
    return messages_for_prompt(
        prompt,
        role=prompt_role("final_answer"),
        include_source_tools=True,
        include_agent_tools=True,
    )


def _generate_completion_events(
    *,
    app,
    model: str,
    message: str,
    attachments: list[dict],
    search_results: dict,
    history: list[dict],
    answer_plan: dict | None,
    temperature: float,
    max_tokens: int | None,
):
    event_queue = queue.Queue()
    done = object()

    def push(event: dict):
        event_queue.put(event)

    def worker():
        with app.app_context():
            try:
                messages = _completion_messages(
                    model=model,
                    message=message,
                    attachments=attachments,
                    search_results=search_results,
                    history=history,
                    answer_plan=answer_plan,
                    emit=push,
                )

                push(
                    {
                        "event": "answer_started",
                        "note": "",
                    }
                )

                if model.startswith("ollama"):
                    ollama_client = ollama.Client(host=os.environ["OLLAMA_API_URL"])
                    stream = ollama_client.chat(
                        model=model.replace("ollama/", ""),
                        options={"temperature": temperature},
                        messages=messages,
                        stream=True,
                    )
                    for chunk in stream:
                        text = chunk["message"]["content"] or ""
                        if text:
                            push({"event": "answer_delta", "text": text})
                else:
                    openai_client = get_openai_client()
                    stream = openai_client.chat.completions.create(
                        model=get_openai_model_name(model),
                        temperature=temperature,
                        max_tokens=max_tokens if max_tokens else None,
                        messages=messages,
                        stream=True,
                    )
                    for chunk in stream:
                        if not chunk.choices:
                            continue
                        text = chunk.choices[0].delta.content or ""
                        if text:
                            push({"event": "answer_delta", "text": text})

                push({"event": "done", "stage": "completion"})
            except Exception:
                current_app.logger.error(traceback.format_exc())
                push({"event": "error", "error": f"Could not run completion against {model}."})
            finally:
                event_queue.put(done)

    threading.Thread(target=worker, daemon=True).start()

    while True:
        event = event_queue.get()
        if event is done:
            break
        yield json.dumps(event, ensure_ascii=False) + "\n"


@current_app.route("/api/complete", methods=["POST"])
@get_limiter().limit()
def post_complete():
    """
    [POST] /api/complete

    Accepts JSON body with the following properties:
    - "message": User prompt (required)
    - "model": One of the models /api/models lists (required)
    - "temperature": Defaults to 0.0
    - "search_results": Output from /api/search.
    - "max_tokens": If provided, caps number of tokens that will be generated in response.
    - "history": A list of chat completion objects representing the chat history.
      Each object must contain "user" and "content".

    Example of a "history" list:
    ```
    [
        {"role": "user", "content": "Foo bar"},
        {"role": "assistant", "content": "Bar baz"}
    ]
    ```

    Streams text completion directly from LLM API provider.
    """
    available_models = list_available_models()

    input = request.get_json()
    model = None
    message = None
    attachments = []
    search_results = {}
    answer_plan = {}
    temperature = 0.0
    max_tokens = None

    prompt = text_completion_base_prompt()
    rag_prompt = text_completion_rag_prompt()
    history_prompt = text_completion_history_prompt()

    history = []  # Chat completion objects keeping track of exchanges

    #
    # Check that "model" was provided and is available
    #
    if "model" not in input:
        return jsonify({"error": "No model provided."}), 400

    if input["model"] not in available_models:
        return jsonify({"error": "Requested model is invalid or not available."}), 400

    model = input["model"]

    #
    # Check that "message" was provided
    #
    if "message" not in input:
        return jsonify({"error": "No message provided."}), 400

    message = str(input["message"]).strip()

    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    #
    # Validate "attachments" if provided
    #
    if "attachments" in input:
        try:
            assert isinstance(input["attachments"], list)

            for attachment in input["attachments"]:
                assert isinstance(attachment, dict)
                assert attachment["name"]
                assert attachment["text"]

                attachments.append(
                    {
                        "name": str(attachment["name"]).strip(),
                        "mime_type": str(attachment.get("mime_type") or "unknown").strip(),
                        "text": str(attachment["text"]).strip(),
                    }
                )

        except Exception:
            return (
                jsonify({"error": "attachments must be an array of extracted file objects."}),
                400,
            )

    #
    # Validate "search_results" if provided
    #
    if "search_results" in input:
        try:
            for top_level_key in input["search_results"].keys():
                assert is_search_target(top_level_key)

                # Validate base format for each entry
                for result in input["search_results"][top_level_key]:
                    result_keys = set(result.keys())
                    base_keys = set(SearchTarget.RESULTS_DATA_FORMAT.keys())
                    assert result_keys == base_keys or base_keys.issubset(result_keys)

            search_results = input["search_results"]
        except Exception:
            return (
                jsonify({"error": "search_results must be the output of /api/search."}),
                400,
            )

    if "answer_plan" in input and input["answer_plan"] is not None:
        if not isinstance(input["answer_plan"], dict):
            return jsonify({"error": "answer_plan must be an object."}), 400
        answer_plan = input["answer_plan"]

    #
    # Validate "temperature" if provided
    #
    if "temperature" in input:
        try:
            temperature = float(input["temperature"])
            assert temperature >= 0.0
        except Exception:
            return (
                jsonify({"error": "temperature must be a float superior or equal to 0.0."}),
                400,
            )

    #
    # Validate "max_tokens" if provided
    #
    if "max_tokens" in input and input["max_tokens"] is not None:
        try:
            max_tokens = int(input["max_tokens"])
            assert max_tokens > 0
        except Exception:
            return (jsonify({"error": "max_tokens must be an int superior to 0."}), 400)

    #
    # Validate "history" if provided
    #
    if "history" in input:
        try:
            for past_message in input["history"]:
                assert past_message["role"]
                assert past_message["content"]
                history.append(past_message)

        except Exception:
            return (
                jsonify({"error": "past_messages must be an array of chat completion objects."}),
                400,
            )

    if input.get("stream_events"):
        app = current_app._get_current_object()
        return Response(
            _generate_completion_events(
                app=app,
                model=model,
                message=message,
                attachments=attachments,
                search_results=search_results,
                history=history,
                answer_plan=answer_plan,
                temperature=temperature,
                max_tokens=max_tokens,
            ),
            mimetype="application/x-ndjson",
        )

    effective_message = _resolve_effective_message(message, attachments, history)

    authority_cutoff = _extract_historical_cutoff_date(effective_message, attachments)
    guard_blocks = [accuracy_guard_text()]
    timeline_guard = build_authority_timeline_guard(authority_cutoff)
    if timeline_guard:
        guard_blocks.append(timeline_guard)
    guard_text = "\n\n".join(guard_blocks)
    prompt = prompt.replace("{rag}", f"{guard_text}\n\n{{rag}}")

    #
    # Assemble shell prompt
    #
    history_txt = ""
    search_results_txt = ""

    max_input_tokens = _get_int_env("TEXT_COMPLETION_MAX_INPUT_TOKENS", 100000)
    max_input_chars = max_input_tokens * 4
    max_history_chars = _get_int_env("TEXT_COMPLETION_MAX_HISTORY_CHARS", 40000)
    reserved_response_chars = _get_int_env("TEXT_COMPLETION_RESERVED_RESPONSE_CHARS", 24000)

    prompt_without_history_or_rag = prompt
    prompt_without_history_or_rag = prompt_without_history_or_rag.replace("{history}", "")
    prompt_without_history_or_rag = prompt_without_history_or_rag.replace("{rag}", "")
    prompt_without_history_or_rag = prompt_without_history_or_rag.replace(
        "{request}",
        effective_message,
    )

    dynamic_budget = max_input_chars - len(prompt_without_history_or_rag) - reserved_response_chars
    dynamic_budget = max(0, dynamic_budget)
    history_budget = min(max_history_chars, dynamic_budget // 3)

    # History
    history_txt = _build_history_text(history, history_budget)

    if history_txt:
        history_prompt = history_prompt.replace("{history}", history_txt)
        prompt = prompt.replace("{history}", history_prompt)
    else:
        prompt = prompt.replace("{history}", "")

    #
    # Assemble uploaded file context
    #
    used_for_history = len(history_prompt) if history_txt else 0
    attachment_budget = min(dynamic_budget // 3, dynamic_budget - used_for_history)
    attachment_budget = max(0, attachment_budget)
    attachments_txt = _build_attachments_text(
        attachments,
        attachment_budget,
        effective_message,
        model,
    )

    if attachments_txt:
        attachment_context = (
            "Here are uploaded files provided by the user:\n"
            f"{attachments_txt}"
            "----------------\n"
        )
        prompt = prompt.replace("{rag}", f"{attachment_context}{{rag}}")

    #
    # Assemble context
    #
    used_for_attachments = len(attachments_txt) if attachments_txt else 0
    rag_budget = max(0, dynamic_budget - used_for_history - used_for_attachments)
    search_results = _dedupe_search_results(search_results)
    search_results = _apply_authority_timeline_filter(search_results, authority_cutoff)
    search_results = _curate_search_results(
        search_results,
        attachments,
        effective_message,
        model,
        answer_plan=answer_plan,
    )
    search_results_txt = _build_search_results_text(
        search_results,
        rag_budget,
        effective_message,
        model,
    )

    if search_results_txt:
        rag_prompt = rag_prompt.replace("{context}", search_results_txt)
        prompt = prompt.replace("{rag}", rag_prompt)
    else:
        prompt = prompt.replace("{rag}", "")

    # Message
    prompt = prompt.replace("{request}", effective_message)
    style = str(answer_plan.get("style") or "").strip()
    follow_up_offer = str(answer_plan.get("follow_up_offer") or "").strip()
    if style or follow_up_offer:
        additions = []
        if style:
            additions.append(f"Autonomous answer strategy: {style}")
        if follow_up_offer:
            additions.append(
                "After the answer, briefly offer this optional next step only if it fits naturally: "
                f"{follow_up_offer}"
            )
        prompt = f"{prompt}\n\n" + "\n".join(additions)
    prompt = prompt.strip()
    messages = messages_for_prompt(
        prompt,
        role=prompt_role("final_answer"),
        include_source_tools=True,
        include_agent_tools=True,
    )

    #
    # Run completion
    #
    try:
        # Ollama
        if model.startswith("ollama"):

            ollama_client = ollama.Client(host=os.environ["OLLAMA_API_URL"])

            stream = ollama_client.chat(
                model=model.replace("ollama/", ""),
                options={"temperature": temperature},
                messages=messages,
                stream=True,
            )

            def generate_ollama():
                for chunk in stream:
                    yield chunk["message"]["content"] or ""

            return Response(generate_ollama(), mimetype="text/plain")
        # OpenAI / OpenAI-compatible
        else:
            openai_client = get_openai_client()

            stream = openai_client.chat.completions.create(
                model=get_openai_model_name(model),
                temperature=temperature,
                max_tokens=max_tokens if max_tokens else None,
                messages=messages,
                stream=True,
            )

            def generate_openai():
                for chunk in stream:
                    if not chunk.choices:
                        continue

                    yield chunk.choices[0].delta.content or ""

            return Response(generate_openai(), mimetype="text/plain")
    except Exception:
        current_app.logger.error(traceback.format_exc())
        return jsonify({"error": f"Could not run completion against {model}."}), 500
