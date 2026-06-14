import os
import traceback

from flask import current_app, jsonify, request
import ollama

from lex.tools import (
    AgentToolError,
    get_agent_tool,
    is_agent_tool,
)
from lex.prompts import (
    build_agent_tool_json_repair_prompt,
    build_agent_tool_planner_prompt,
    messages_for_prompt,
    prompt_role,
)
from lex.utils import (
    get_limiter,
    get_openai_client,
    get_openai_model_name,
    list_available_models,
)
from lex.utils.json_payload import parse_json_payload

def _run_json_text(model: str, prompt: str, temperature: float) -> str:
    messages = messages_for_prompt(
        prompt,
        role=prompt_role("agent_tool_planner"),
        json_mode=True,
        include_source_tools=False,
        include_agent_tools=True,
    )

    if model.startswith("ollama"):
        ollama_client = ollama.Client(
            host=os.environ["OLLAMA_API_URL"],
            timeout=30,
        )
        response = ollama_client.chat(
            model=model.replace("ollama/", ""),
            options={"temperature": temperature},
            format="json",
            messages=messages,
        )
        return response["message"]["content"] or "{}"

    openai_client = get_openai_client()
    response = openai_client.chat.completions.create(
        model=get_openai_model_name(model),
        temperature=temperature,
        messages=messages,
        response_format={"type": "json_object"},
        timeout=30,
    )
    return response.choices[0].message.content or "{}"


def _run_json_completion(model: str, prompt: str, temperature: float) -> dict:
    output = _run_json_text(model, prompt, temperature)
    try:
        return parse_json_payload(output)
    except Exception:
        pass

    repair_prompt = build_agent_tool_json_repair_prompt(output)
    repaired = _run_json_text(model, repair_prompt, 0.0)
    return parse_json_payload(repaired)


@current_app.route("/api/agent-tools/plan", methods=["POST"])
@get_limiter().limit()
def post_plan_agent_tools():
    """
    [POST] /api/agent-tools/plan

    Lets Lex decide whether an app-level tool should be offered after an answer.
    """
    available_models = list_available_models()
    input = request.get_json()

    if "model" not in input:
        return jsonify({"error": "No model provided."}), 400

    if input["model"] not in available_models:
        return jsonify({"error": "Requested model is invalid or not available."}), 400

    model = input["model"]
    user_message = str(input.get("message") or "").strip()
    assistant_answer = str(input.get("answer") or "").strip()

    if not user_message or not assistant_answer:
        return jsonify({"tool": None}), 200

    temperature = 0.0
    if "temperature" in input:
        try:
            temperature = float(input["temperature"])
            assert temperature >= 0.0
        except Exception:
            return (
                jsonify({"error": "temperature must be a float superior or equal to 0.0."}),
                400,
            )

    prompt = build_agent_tool_planner_prompt(user_message, assistant_answer)

    try:
        payload = _run_json_completion(model, prompt, temperature)
    except Exception:
        current_app.logger.error(f"Tool planning error: {traceback.format_exc()}")
        return jsonify({"tool": None}), 200

    tool = str(payload.get("tool") or "").strip()
    if not tool or tool.lower() == "null" or not is_agent_tool(tool):
        return jsonify({"tool": None}), 200

    handler = get_agent_tool(tool)
    return (
        jsonify(
            {
                "tool": tool,
                "title": str(payload.get("title") or "Lex Research Memo").strip(),
                "reason": str(payload.get("reason") or "Use this tool.").strip(),
                "available": handler.available(),
                "route": handler.route,
            }
        ),
        200,
    )


@current_app.route("/api/agent-tools/google-docs/create", methods=["POST"])
@get_limiter().limit()
def post_create_google_doc():
    """
    [POST] /api/agent-tools/google-docs/create

    Executes Lex's Google Docs creation tool.
    """
    input = request.get_json()
    title = str(input.get("title") or "Lex Research Memo").strip()
    content = str(input.get("content") or "").strip()

    if not content:
        return jsonify({"error": "No document content provided."}), 400

    handler = get_agent_tool("google_docs.create")
    if handler is None:
        return jsonify({"error": "Google Docs tool is not registered."}), 404

    try:
        result = handler.execute({"title": title, "content": content})
    except AgentToolError as error:
        return jsonify({"error": str(error)}), 400
    except Exception:
        current_app.logger.error(f"Google Docs tool error: {traceback.format_exc()}")
        return jsonify({"error": "Could not create the Google Doc."}), 500

    return jsonify(result), 200
