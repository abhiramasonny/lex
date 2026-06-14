import os
import traceback
import json

from flask import current_app, jsonify, request
import ollama

from lex.prompts import build_multi_search_extraction_prompt, messages_for_prompt, prompt_role
from lex.utils import list_available_models, get_limiter, get_openai_client, get_openai_model_name
from lex.search_targets import is_search_target
from lex.utils.json_payload import parse_json_payload

def _parse_json_payload(text: str) -> dict:
    return parse_json_payload(text)


@current_app.route("/api/extract-search-statements", methods=["POST"])
@get_limiter().limit()
def post_extract_search_statements():
    """
    [POST] /api/extract-search-statements (plural)

    Uses an LLM to generate multiple search queries and targets from a single message.
    The LLM decides whether to search and what angles to use.

    Accepts JSON body with the following properties:
    - "model": One of the models /api/models lists (required)
    - "message": User prompt (required)
    - "temperature": Defaults to 0.0
    - "max_queries": Optional cap for number of queries (defaults to SEARCH_MAX_QUERIES)

    Returns JSON array:
    [
        {"search_target": str, "search_statement": str, "angle": str},
        ...
    ]
    """
    available_models = list_available_models()
    input = request.get_json()
    model = ""
    message = ""
    temperature = 0.0
    output = ""
    timeout = 30

    try:
        max_queries_limit = int(os.environ["SEARCH_MAX_QUERIES"])
        if max_queries_limit < 1:
            raise ValueError
    except Exception:
        current_app.logger.error("SEARCH_MAX_QUERIES must be a positive integer.")
        return jsonify([]), 200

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
    # Check "max_queries" if provided
    #
    if "max_queries" in input:
        try:
            max_queries = int(input["max_queries"])
            if max_queries < 1:
                raise ValueError
            if max_queries > max_queries_limit:
                max_queries = max_queries_limit
        except Exception:
            return (
                jsonify({"error": "max_queries must be a positive integer."}),
                400,
            )
    else:
        max_queries = max_queries_limit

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
    # Ask model to extract multiple search queries
    #
    prompt = build_multi_search_extraction_prompt(message, max_queries)
    messages = messages_for_prompt(
        prompt,
        role=prompt_role("multi_search_extraction"),
        json_mode=True,
        include_source_tools=True,
        include_agent_tools=False,
    )

    try:
        # Ollama
        if model.startswith("ollama"):
            ollama_client = ollama.Client(
                host=os.environ["OLLAMA_API_URL"],
                timeout=timeout,
            )

            response = ollama_client.chat(
                model=model.replace("ollama/", ""),
                options={"temperature": temperature},
                format="json",
                messages=messages,
            )

            output = response["message"]["content"]
        # OpenAI / OpenAI-compatible
        else:
            openai_client = get_openai_client()

            response = openai_client.chat.completions.create(
                model=get_openai_model_name(model),
                temperature=temperature,
                messages=messages,
                response_format={"type": "json_object"},
                timeout=timeout,
            )

            output = json.loads(response.model_dump_json())["choices"][0]["message"]["content"]

    except Exception:
        current_app.logger.error(f"Multi-query extraction error: {traceback.format_exc()}")
        return jsonify([]), 200

    #
    # Check output format and parse results
    #
    try:
        payload = _parse_json_payload(output)

        if not isinstance(payload, dict):
            raise Exception("Invalid response format")

        should_search = payload.get("should_search", True)
        queries = payload.get("queries", [])

        if should_search is False:
            return jsonify([]), 200

        if not isinstance(queries, list):
            raise Exception("queries must be a list")

        cleaned_output = []
        for item in queries:
            if not isinstance(item, dict):
                continue

            search_stmt = (item.get("search_statement") or "").strip()
            search_target = (item.get("search_target") or "").strip()
            angle = (item.get("angle") or search_target).strip()

            if not search_stmt or not search_target:
                continue

            if not is_search_target(search_target):
                continue

            cleaned_output.append(
                {
                    "search_statement": search_stmt,
                    "search_target": search_target,
                    "angle": angle or search_target,
                }
            )

            if len(cleaned_output) >= max_queries:
                break

        return jsonify(cleaned_output), 200

    except Exception:
        current_app.logger.error(f"Response parsing error: {traceback.format_exc()}")
        return jsonify([]), 200
