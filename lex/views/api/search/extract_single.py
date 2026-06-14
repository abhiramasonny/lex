import os
import traceback
import json

from flask import current_app, jsonify, request
import ollama

from lex.prompts import build_single_search_extraction_prompt, messages_for_prompt, prompt_role
from lex.search_targets import is_search_target
from lex.utils import list_available_models, get_limiter, get_openai_client, get_openai_model_name

@current_app.route("/api/extract-search-statement", methods=["POST"])
@get_limiter().limit()
def post_extract_search_statement():
    """
    [POST] /api/extract-search-statement

    Uses an LLM to analyze a message and, if a legal question is detected:
    - Indicate what API is best suited for that query
    - Returns a search statement for said API.

    Edit lex.prompts to alter behavior.

    Accepts JSON body with the following properties:
    - "model": One of the models /api/models lists (required)
    - "message": User prompt (required)
    - "temperature": Defaults to 0.0

    Returns JSON:
    - {"search_target": str, "search_statement": str}
    """
    available_models = list_available_models()
    input = request.get_json()
    model = ""
    message = ""
    temperature = 0.0
    output = ""
    timeout = 30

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
    # Ask model to filter out and extract search query
    #
    prompt = build_single_search_extraction_prompt(message)
    messages = messages_for_prompt(
        prompt,
        role=prompt_role("single_search_extraction"),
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
        current_app.logger.error(traceback.format_exc())
        return jsonify({"error": f"Could not run completion against {model}."}), 500

    #
    # Check output format
    #
    try:
        output = json.loads(output)
        if not isinstance(output, dict):
            raise Exception("Invalid response format")

        search_statement = output.get("search_statement")
        search_target = output.get("search_target")

        if search_statement is not None and not isinstance(search_statement, str):
            raise Exception("search_statement must be a string or null")

        if search_target is not None and not isinstance(search_target, str):
            raise Exception("search_target must be a string or null")

        search_statement = (search_statement or "").strip()
        search_target = (search_target or "").strip()

        if not search_statement or not search_target:
            return jsonify({"search_statement": None, "search_target": None}), 200

        if not is_search_target(search_target):
            return jsonify({"search_statement": None, "search_target": None}), 200

        return (
            jsonify(
                {
                    "search_statement": search_statement,
                    "search_target": search_target,
                }
            ),
            200,
        )

    except Exception:
        current_app.logger.error(traceback.format_exc())
        return jsonify({"search_statement": None, "search_target": None}), 200
