import os
import traceback

from flask import current_app, jsonify, request

from lex.search_targets import is_search_target, search_target_ids
from lex.tools.source import execute_source_tool, run_source_tool_calls
from lex.utils import get_limiter

def _validate_source_tool_query(payload: dict, search_target: str | None = None) -> tuple[dict, int]:
    if not isinstance(payload, dict):
        return {"error": "Request body must be an object."}, 400

    target = str(search_target or payload.get("search_target") or "").strip()
    if not target:
        return {"error": "No source tool provided."}, 400

    if not is_search_target(target):
        return {"error": f"Source tool can only be: {','.join(search_target_ids())}."}, 400

    search_statement = str(
        payload.get("search_statement") or payload.get("query") or ""
    ).strip()
    if not search_statement:
        return {"error": "Search statement cannot be empty."}, 400

    query = {
        **payload,
        "search_target": target,
        "search_statement": search_statement,
        "tool": str(payload.get("tool") or f"source.{target}").strip(),
    }
    return query, 200


def _validate_source_tool_batch(payload: dict) -> tuple[list[dict] | dict, int]:
    if not isinstance(payload, dict):
        return {"error": "Request body must be an object."}, 400

    if "queries" not in payload:
        return {"error": "No source tool calls provided."}, 400

    if not isinstance(payload["queries"], list):
        return {"error": "queries must be an array."}, 400

    if not payload["queries"]:
        return {"error": "queries array cannot be empty."}, 400

    if len(payload["queries"]) > 25:
        return {"error": "Maximum 25 source tool calls per batch request."}, 400

    queries = []
    for index, item in enumerate(payload["queries"]):
        query, status = _validate_source_tool_query(item if isinstance(item, dict) else {})
        if status != 200:
            return {"error": f"Query {index}: {query['error']}"}, status
        queries.append(query)

    return queries, 200


@current_app.route("/api/tools/source/batch", methods=["POST"])
@get_limiter().limit()
def post_source_tool_batch():
    payload = request.get_json() or {}
    queries, status = _validate_source_tool_batch(payload)
    if status != 200:
        return jsonify(queries), status

    try:
        max_workers = int(payload.get("max_workers") or 5)
        max_workers = min(max(1, max_workers), 10)
        return jsonify({"results": run_source_tool_calls(queries, max_workers=max_workers)}), 200
    except Exception:
        current_app.logger.error(traceback.format_exc())
        return jsonify({"error": "Source tool batch execution failed."}), 500


@current_app.route("/api/tools/source/<search_target>", methods=["POST"])
@get_limiter().limit()
def post_source_tool(search_target: str):
    payload = request.get_json() or {}
    query, status = _validate_source_tool_query(payload, search_target=search_target)
    if status != 200:
        return jsonify(query), status

    try:
        result = execute_source_tool(query)
        return jsonify(result), 200 if not result.get("error") else 502
    except Exception:
        current_app.logger.error(traceback.format_exc())
        return jsonify({"error": f"Could not execute source tool {search_target}."}), 500
