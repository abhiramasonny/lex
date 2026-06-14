"""HTTP entry point for the autonomous agent loop.

POST /api/agent — streams NDJSON events from the agent loop. The agent owns
all decisions (when to search, when to ask the user, when to answer). The
endpoint just validates input, launches the loop, and forwards events.
"""

from __future__ import annotations

import json
import queue
import threading
import traceback

from flask import Response, current_app, jsonify, request, stream_with_context

from lex.agent import run_agent_loop
from lex.utils import get_limiter, list_available_models


def _parse_attachments(value) -> list[dict]:
    attachments: list[dict] = []
    if not isinstance(value, list):
        return attachments

    for attachment in value:
        if not isinstance(attachment, dict):
            continue
        text = str(attachment.get("text") or "").strip()
        name = str(attachment.get("name") or "attachment").strip()
        if not text:
            continue
        attachments.append({"name": name, "text": text})

    return attachments


def _parse_history(value) -> list[dict]:
    history: list[dict] = []
    if not isinstance(value, list):
        return history

    for item in value:
        if not isinstance(item, dict):
            continue
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            history.append({"role": role, "content": content})

    return history


@current_app.route("/api/agent", methods=["POST"])
@get_limiter().limit()
def post_agent():
    """Run the autonomous agent loop and stream NDJSON events back."""

    input_data = request.get_json(silent=True) or {}

    available_models = list_available_models()
    model = str(input_data.get("model") or "").strip()
    if not model or model not in available_models:
        return jsonify({"error": "Requested model is invalid or not available."}), 400

    message = str(input_data.get("message") or "").strip()
    if not message:
        return jsonify({"error": "Message cannot be empty."}), 400

    try:
        temperature = float(input_data.get("temperature", 0.0))
        if temperature < 0.0:
            raise ValueError
    except Exception:
        return (
            jsonify({"error": "temperature must be a float greater than or equal to 0.0."}),
            400,
        )

    attachments = _parse_attachments(input_data.get("attachments"))
    history = _parse_history(input_data.get("history"))

    app = current_app._get_current_object()

    def generate():
        event_queue: queue.Queue = queue.Queue()
        sentinel = object()

        def worker():
            with app.app_context():
                def emit(event: dict):
                    event_queue.put(event)

                try:
                    run_agent_loop(
                        model=model,
                        temperature=temperature,
                        message=message,
                        history=history,
                        attachments=attachments,
                        emit=emit,
                    )
                except Exception:
                    current_app.logger.error(
                        "Agent loop crashed:\n%s", traceback.format_exc()
                    )
                    event_queue.put({"event": "error", "error": "Agent loop crashed."})
                finally:
                    event_queue.put(sentinel)

        threading.Thread(target=worker, daemon=True).start()

        while True:
            try:
                event = event_queue.get(timeout=8)
            except queue.Empty:
                yield json.dumps({"event": "heartbeat"}) + "\n"
                continue
            if event is sentinel:
                break
            yield json.dumps(event, ensure_ascii=False) + "\n"

    return Response(
        stream_with_context(generate()),
        mimetype="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache, no-transform",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
