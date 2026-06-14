"""Formal source-tool execution helpers."""

from __future__ import annotations

import os
import threading
import traceback
from concurrent.futures import ThreadPoolExecutor, as_completed

import requests
from flask import current_app

from lex.indexes.cap_vector import CapIndexError
from lex.search_targets import route_search, search_target_uses_web_fallback
from lex.search_targets.case_law.courtlistener import CourtListenerAPIError
from lex.search_targets.web.web_search import WebSearch


def source_tool_route(search_target: str) -> str:
    return f"/api/tools/source/{search_target}"


def source_batch_tool_route() -> str:
    return "/api/tools/source/batch"


def query_context(query: dict) -> dict:
    search_target = str(query.get("search_target") or "").strip()
    search_statement = str(
        query.get("search_statement") or query.get("query") or ""
    ).strip()
    tool = str(query.get("tool") or f"source.{search_target}" or search_target).strip()
    angle = str(query.get("angle") or search_target).strip()
    agent = str(query.get("agent") or angle).strip()

    return {
        "angle": angle,
        "agent": agent,
        "tool": tool,
        "tool_route": source_tool_route(search_target),
        "search_target": search_target,
        "search_statement": search_statement,
    }


def empty_source_tool_result(context: dict, error: str) -> dict:
    return {**context, "results": [], "error": error}


def annotate_source_results(raw_results: list[dict], context: dict) -> list[dict]:
    results = []
    for result in raw_results or []:
        if not isinstance(result, dict):
            continue

        annotated = dict(result)
        annotated["_tool"] = context["tool"]
        annotated["_tool_route"] = context["tool_route"]
        annotated["_agent"] = context["agent"]
        annotated["_angle"] = context["angle"]
        annotated["_search_target"] = context["search_target"]
        annotated["_search_statement"] = context["search_statement"]
        results.append(annotated)

    return results


def source_tool_result(context: dict, raw_results: list[dict], **extra) -> dict:
    return {
        **context,
        "results": annotate_source_results(raw_results, context),
        **extra,
    }


def fallback_web_results(context: dict, error: Exception) -> dict | None:
    if not search_target_uses_web_fallback(context["search_target"]):
        return None

    try:
        raw_results = WebSearch.search(
            context["search_statement"],
            max_results=int(os.environ.get("COURTLISTENER_ERROR_WEB_FALLBACK_MAX_RESULTS", "8")),
            raw_query=True,
            status=f"CourtListener fallback after error: {error}",
        )
    except Exception:
        current_app.logger.warning(
            "Source tool fallback failed for %s.\n%s",
            context["tool_route"],
            traceback.format_exc(),
        )
        return None

    result = source_tool_result(context, raw_results, fallback_error=str(error))
    return result if result["results"] else None


def execute_source_tool(query: dict) -> dict:
    context = query_context(query)
    if not context["search_statement"]:
        return empty_source_tool_result(context, "Search statement cannot be empty.")

    current_app.logger.warning(
        "TOOL POST %s start target=%s query=%r",
        context["tool_route"],
        context["search_target"],
        context["search_statement"][:300],
    )

    try:
        raw_results = route_search(context["search_target"], context["search_statement"])
        result = source_tool_result(context, raw_results)
    except CourtListenerAPIError as error:
        fallback = fallback_web_results(context, error)
        result = fallback if fallback else empty_source_tool_result(context, str(error))
    except CapIndexError as error:
        result = empty_source_tool_result(context, str(error))
    except requests.exceptions.RequestException as error:
        current_app.logger.warning(
            "tool.error route=%s network_error=%s",
            context["tool_route"],
            error,
        )
        result = empty_source_tool_result(
            context,
            f"Network error while searching {context['search_target']}: {error}",
        )
    except Exception:
        current_app.logger.error(
            "tool.error route=%s\n%s",
            context["tool_route"],
            traceback.format_exc(),
        )
        result = empty_source_tool_result(
            context,
            f"Could not search on {context['search_target']}.",
        )

    current_app.logger.warning(
        "TOOL POST %s finish target=%s results=%s error=%s",
        context["tool_route"],
        context["search_target"],
        len(result.get("results") or []),
        bool(result.get("error")),
    )
    return result


def _execute_source_tool_with_app(app, query: dict) -> dict:
    from lex.utils.agent_search import agent_fast_search

    with app.app_context():
        token = None
        if query.get("agent_mode"):
            token = agent_fast_search.set(True)
        try:
            return execute_source_tool(query)
        finally:
            if token is not None:
                agent_fast_search.reset(token)


def _run_queries(
    app,
    queries: list[dict],
    *,
    max_workers: int,
    on_result=None,
) -> list[dict]:
    results_map: dict[int, dict] = {}
    with ThreadPoolExecutor(max_workers=max_workers) as executor:
        futures = {
            executor.submit(_execute_source_tool_with_app, app, query): i
            for i, query in enumerate(queries)
        }

        for future in as_completed(futures):
            index = futures[future]
            try:
                result = future.result()
            except Exception:
                current_app.logger.error(traceback.format_exc())
                context = query_context(queries[index])
                result = empty_source_tool_result(
                    context,
                    f"Could not search on {context['search_target']}.",
                )
            results_map[index] = result
            if on_result is not None:
                on_result(index, result, len(queries))

    return [results_map[index] for index in range(len(queries))]


def run_source_tool_calls(
    queries: list[dict],
    max_workers: int = 5,
    *,
    rate_limited_targets: set[str] | None = None,
    on_result=None,
) -> list[dict]:
    """Execute source-tool calls and keep response ordering stable."""
    if not queries:
        return []

    app = current_app._get_current_object()
    limited = rate_limited_targets or set()
    if not limited:
        return _run_queries(
            app, queries, max_workers=max_workers, on_result=on_result
        )

    indexed = list(enumerate(queries))
    throttled = [query for _, query in indexed if query.get("search_target") in limited]
    parallel = [query for _, query in indexed if query.get("search_target") not in limited]
    merged: dict[int, dict] = {}
    merge_lock = threading.Lock()
    group_threads: list[threading.Thread] = []

    if throttled:
        throttled_indices = [
            index for index, query in indexed if query.get("search_target") in limited
        ]

        def on_throttled_result(local_index: int, result: dict, _total: int) -> None:
            original_index = throttled_indices[local_index]
            with merge_lock:
                merged[original_index] = result
            if on_result is not None:
                on_result(original_index, result, len(queries))

        def run_throttled() -> None:
            _run_queries(
                app,
                throttled,
                max_workers=1,
                on_result=on_throttled_result,
            )

        group_threads.append(threading.Thread(target=run_throttled, daemon=True))

    if parallel:
        parallel_indices = [
            index
            for index, query in indexed
            if query.get("search_target") not in limited
        ]

        def on_parallel_result(local_index: int, result: dict, _total: int) -> None:
            original_index = parallel_indices[local_index]
            with merge_lock:
                merged[original_index] = result
            if on_result is not None:
                on_result(original_index, result, len(queries))

        def run_parallel() -> None:
            _run_queries(
                app,
                parallel,
                max_workers=max_workers,
                on_result=on_parallel_result,
            )

        group_threads.append(threading.Thread(target=run_parallel, daemon=True))

    for thread in group_threads:
        thread.start()
    for thread in group_threads:
        thread.join()

    return [merged[index] for index in range(len(queries))]
