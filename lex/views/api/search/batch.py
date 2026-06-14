import os
import traceback
from flask import current_app, jsonify, request

from lex.utils import get_limiter
from lex.search_targets import is_search_target, search_target_ids
from lex.tools.source import run_source_tool_calls

@current_app.route("/api/search-batch", methods=["POST"])
@get_limiter().limit()
def post_search_batch():
    """
    [POST] /api/search-batch

    Executes multiple search queries in parallel. Each query is independent
    and can target different search backends.

    Accepts JSON body with the following properties:
    - "queries": Array of search query objects (required)
      Each object must have:
      - "search_statement": Search statement to be used
      - "search_target": Search target from the current registry
      - "angle": (optional) Label for this search angle

    Returns JSON object in the following format:
    {
      "results": [
        {
          "angle": str,
          "search_target": str,
          "search_statement": str,
          "results": [...]
        },
        ...
      ]
    }
    """
    input = request.get_json()
    queries = []
    output = {"results": []}

    #
    # Check that "queries" was provided
    #
    if "queries" not in input:
        return jsonify({"error": "No queries provided."}), 400

    if not isinstance(input["queries"], list):
        return jsonify({"error": "queries must be an array."}), 400

    queries = input["queries"]

    if not queries:
        return jsonify({"error": "queries array cannot be empty."}), 400

    if len(queries) > 10:
        return jsonify({"error": "Maximum 10 queries per batch request."}), 400

    #
    # Validate each query
    #
    available_targets = search_target_ids()
    for i, query in enumerate(queries):
        if not isinstance(query, dict):
            return jsonify({"error": f"Query {i} must be an object."}), 400

        if "search_statement" not in query:
            return jsonify({"error": f"Query {i} missing search_statement."}), 400

        if "search_target" not in query:
            return jsonify({"error": f"Query {i} missing search_target."}), 400

        search_target = str(query["search_target"]).strip()

        if not is_search_target(search_target):
            return (
                jsonify(
                    {
                        "error": (
                            f"Query {i}: search_target can only be: "
                            f"{','.join(available_targets)}."
                        )
                    }
                ),
                400,
            )

    try:
        output["results"] = run_search_queries(queries)
    except Exception:
        current_app.logger.error(traceback.format_exc())
        return jsonify({"error": "Batch search execution failed."}), 500

    return jsonify(output), 200


def run_search_queries(queries: list[dict], max_workers: int = 5) -> list[dict]:
    """
    Compatibility wrapper for the formal source-tool executor.
    """
    return run_source_tool_calls(queries, max_workers=max_workers)
