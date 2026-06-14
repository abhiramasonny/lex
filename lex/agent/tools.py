"""Tool primitives the autonomous agent can call.

Kept intentionally small. The model composes these into any research strategy.
There are no hardcoded workflows, answer plans, curation passes, or approval
gates — only primitive capabilities the model invokes when it decides to.
"""

from __future__ import annotations

import os

from lex.search_targets import is_search_target, iter_search_target_specs
from lex.tools.research import search_target_for_tool, tools_by_target
from lex.tools.source import run_source_tool_calls
from lex.utils.agent_search import agent_fast_search


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except Exception:
        return default


def tool_catalog_for_prompt() -> list[dict]:
    """Tools the model may call. Keep this list small and primitive."""
    return [
        {
            "tool": "plan",
            "purpose": (
                "Declare an explicit multi-step workflow you intend to follow for "
                "this turn. Use ONCE early in the loop when the request is "
                "non-trivial (multi-issue, multi-jurisdiction, multi-document, or "
                "anything that benefits from a roadmap). The plan is shown to the "
                "user as a checklist. Updating the plan later is allowed but should "
                "be rare. Do NOT use `plan` for simple lookups or single-question "
                "requests — go straight to `search` instead."
            ),
            "args": {
                "title": "Short title for the workflow (<=80 chars).",
                "steps": (
                    "Ordered list of step objects: "
                    "[{\"label\": \"short imperative step\", \"detail\": \"optional one-line clarification\"}, ...]. "
                    "Aim for 3–6 concrete steps tied to actions you will take."
                ),
            },
        },
        {
            "tool": "search",
            "purpose": (
                "Run one or many source-tool searches in parallel. Use as the "
                "primary way to retrieve legal authority, statutes, opinions, "
                "and outside facts."
            ),
            "args": {
                "queries": (
                    "List of {target, query, label?}. target must be a source-tool id "
                    "from the catalog. query is a focused search statement. label is an "
                    "optional short reason shown to the user."
                ),
            },
        },
        {
            "tool": "ask_user",
            "purpose": (
                "Pause and ask the user a single clarifying question. Use ONLY when "
                "you genuinely cannot proceed (e.g. fundamental ambiguity in the request). "
                "Never use this to ask permission to keep researching."
            ),
            "args": {"question": "The clarifying question to show the user."},
        },
    ]


def search_target_catalog() -> list[dict]:
    return [spec.to_prompt_spec() for spec in iter_search_target_specs()]


def _resolve_search_target(raw_target: str) -> str | None:
    target = search_target_for_tool(raw_target)
    if target and is_search_target(target):
        return target
    return None


def _query_from_item(item: dict) -> str:
    raw_arguments = item.get("arguments")
    arguments: dict = raw_arguments if isinstance(raw_arguments, dict) else {}
    return str(
        arguments.get("query")
        or arguments.get("search_statement")
        or item.get("query")
        or item.get("search_statement")
        or ""
    ).strip()


def _normalize_queries(args: dict) -> list[dict]:
    if not isinstance(args, dict):
        return []

    raw_queries = args.get("queries")
    if raw_queries is None:
        raw_queries = args.get("tool_calls")

    if not isinstance(raw_queries, list):
        single_target = _resolve_search_target(
            str(args.get("target") or args.get("search_target") or args.get("tool") or "")
        )
        single_query = _query_from_item(args)
        if single_target and single_query:
            raw_queries = [{"target": single_target, "query": single_query}]
        else:
            return []

    cleaned: list[dict] = []
    seen: set[tuple[str, str]] = set()

    for item in raw_queries:
        if not isinstance(item, dict):
            continue

        raw_target = str(
            item.get("target")
            or item.get("search_target")
            or item.get("tool")
            or ""
        ).strip()
        target = _resolve_search_target(raw_target)
        query = _query_from_item(item)
        if not target or not query:
            continue

        key = (target, query.lower())
        if key in seen:
            continue
        seen.add(key)

        tool_spec = tools_by_target().get(target)
        tool_name = tool_spec.name if tool_spec else f"source.{target}"
        label = str(item.get("label") or item.get("angle") or tool_name).strip()
        cleaned.append(
            {
                "search_target": target,
                "search_statement": query,
                "angle": label,
                "agent": label,
                "tool": tool_name,
                "agent_mode": True,
            }
        )

    return cleaned


def _summarize_result(result: dict, max_chars: int) -> dict:
    text = str(result.get("text") or "").strip()
    if not text:
        text = str(result.get("status") or "").strip()
    excerpt = text[:max_chars]

    return {
        "title": (
            result.get("case_name")
            or result.get("ui_text")
            or result.get("prompt_text")
            or ""
        ),
        "url": result.get("ui_url") or result.get("absolute_url") or "",
        "court": result.get("court") or "",
        "date": result.get("date_filed") or result.get("date") or "",
        "excerpt": excerpt,
        "status_note": result.get("status") or "",
    }


def _public_batch(batch: dict, *, max_results: int, max_excerpt_chars: int) -> dict:
    results = batch.get("results") or []
    return {
        "target": batch.get("search_target"),
        "query": batch.get("search_statement"),
        "label": batch.get("angle"),
        "error": batch.get("error"),
        "result_count": len(results),
        "results": [
            _summarize_result(result, max_excerpt_chars)
            for result in results[:max_results]
        ],
    }


def execute_search(args: dict, *, on_batch=None) -> dict:
    queries = _normalize_queries(args)
    if not queries:
        return {
            "ok": False,
            "error": (
                "search requires args.queries: a list of {target, query} objects. "
                "target must be a search_target id from the catalog (e.g. courtlistener, "
                "web_search, cap_local), not source.courtlistener or a bare tool name used "
                "as the top-level tool field."
            ),
            "batches": [],
        }

    max_results_per_batch = _int_env("AGENT_SEARCH_RESULTS_PER_QUERY", 6)
    max_excerpt_chars = _int_env("AGENT_SEARCH_RESULT_EXCERPT_CHARS", 2200)
    max_workers = _int_env("AGENT_SEARCH_MAX_PARALLEL", 6)
    public_batches: list[dict | None] = [None] * len(queries)

    def emit_batch(index: int, batch: dict, total: int) -> None:
        public = _public_batch(
            batch,
            max_results=max_results_per_batch,
            max_excerpt_chars=max_excerpt_chars,
        )
        public_batches[index] = public
        if on_batch is not None:
            on_batch(public, index=index, total=total)

    def handle_result(index: int, batch: dict, total: int) -> None:
        emit_batch(index, batch, total)

    token = agent_fast_search.set(True)
    try:
        run_source_tool_calls(
            queries,
            max_workers=max_workers,
            rate_limited_targets={
                "courtlistener",
                "citation_resolver",
                "negative_treatment",
            },
            on_result=handle_result,
        )
    finally:
        agent_fast_search.reset(token)

    return {"ok": True, "batches": public_batches}
