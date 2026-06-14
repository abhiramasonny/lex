"""Pure model-driven agent loop.

The model emits ONE JSON object per step: {plan, actions[]}. The loop executes
the actions, feeds the results back as a user message, and asks for the next
step. When the model returns an empty actions list, the loop ends and the
final answer is streamed back as plain text.

There is no workflow JSON, no re-evaluation phase, no resume_decision, no
answer_plan, no curation pass, no approval gate. The model decides when to
search, when to stop searching, when to ask the user, and when to answer.
"""

from __future__ import annotations

import json
import os
import re
import traceback

import ollama
from flask import current_app

from lex.agent.tools import (
    execute_search,
    search_target_catalog,
    tool_catalog_for_prompt,
)
from lex.tools.research import search_target_for_tool
from lex.prompts import (
    build_agent_loop_final_answer_instruction,
    build_agent_loop_system_prompt,
)
from lex.utils import get_openai_client, get_openai_model_name
from lex.utils.json_payload import parse_json_payload


def _int_env(name: str, default: int) -> int:
    try:
        value = int(os.environ.get(name, default))
        return value if value > 0 else default
    except Exception:
        return default


def _is_ollama_model(model: str) -> bool:
    return model.startswith("ollama")


def _ollama_client(timeout: int) -> ollama.Client:
    return ollama.Client(host=os.environ["OLLAMA_API_URL"], timeout=timeout)


def _call_json(model: str, messages: list[dict], temperature: float, timeout: int) -> str:
    if _is_ollama_model(model):
        response = _ollama_client(timeout).chat(
            model=model.replace("ollama/", ""),
            options={"temperature": temperature},
            format="json",
            messages=messages,
        )
        return response["message"]["content"] or "{}"

    client = get_openai_client()
    response = client.chat.completions.create(
        model=get_openai_model_name(model),
        temperature=temperature,
        messages=messages,
        response_format={"type": "json_object"},
        timeout=timeout,
    )
    return response.choices[0].message.content or "{}"


def _stream_text(model: str, messages: list[dict], temperature: float, on_delta) -> None:
    if _is_ollama_model(model):
        response = _ollama_client(_int_env("AGENT_STREAM_TIMEOUT_SECONDS", 180)).chat(
            model=model.replace("ollama/", ""),
            options={"temperature": temperature},
            messages=messages,
            stream=True,
        )
        for chunk in response:
            delta = (chunk.get("message") or {}).get("content")
            if delta:
                on_delta(delta)
        return

    client = get_openai_client()
    stream = client.chat.completions.create(
        model=get_openai_model_name(model),
        temperature=temperature,
        messages=messages,
        stream=True,
    )
    for chunk in stream:
        if not chunk.choices:
            continue
        delta = getattr(chunk.choices[0].delta, "content", None)
        if delta:
            on_delta(delta)


def _build_seed_messages(
    *,
    system_prompt: str,
    history: list[dict],
    message: str,
    attachments: list[dict],
) -> list[dict]:
    messages: list[dict] = [{"role": "system", "content": system_prompt}]

    for item in history[-_int_env("AGENT_HISTORY_MAX_MESSAGES", 12):]:
        role = str(item.get("role") or "").strip().lower()
        content = str(item.get("content") or "").strip()
        if role in {"user", "assistant"} and content:
            messages.append({"role": role, "content": content[:8000]})

    blocks = [f"User request:\n{message.strip()}"]
    if attachments:
        max_chars = _int_env("AGENT_ATTACHMENT_CHARS_PER_FILE", 30000)
        blocks.append("Attachments (full text the agent should rely on as the factual record):")
        for attachment in attachments:
            name = str(attachment.get("name") or "attachment").strip()
            text = str(attachment.get("text") or "").strip()
            if not text:
                continue
            blocks.append(f"--- {name} ---\n{text[:max_chars]}")

    messages.append({"role": "user", "content": "\n\n".join(blocks)})
    return messages


def _short(text: str, limit: int) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()[:limit]


def _coerce_search_action(tool: str, args: dict) -> dict | None:
    if tool == "search":
        return {"tool": "search", "args": args}

    target = search_target_for_tool(tool)
    if not target:
        return None

    query = str(
        args.get("query")
        or args.get("search_statement")
        or args.get("q")
        or ""
    ).strip()
    if not query and isinstance(args.get("queries"), list):
        return {"tool": "search", "args": args}

    if not query:
        return None

    return {
        "tool": "search",
        "args": {"queries": [{"target": target, "query": query, **{
            key: args[key]
            for key in ("label", "angle")
            if key in args
        }}]},
    }


def _normalize_actions(payload) -> list[dict]:
    if not isinstance(payload, dict):
        return []
    actions = payload.get("actions")
    if not isinstance(actions, list):
        return []

    normalized: list[dict] = []
    for action in actions:
        if not isinstance(action, dict):
            continue
        tool = str(action.get("tool") or action.get("name") or "").strip()
        if not tool:
            continue
        args = action.get("args") if isinstance(action.get("args"), dict) else {}

        if tool == "plan":
            normalized.append({"tool": "plan", "args": args})
            continue

        coerced = _coerce_search_action(tool, args)
        if coerced:
            normalized.append(coerced)
            continue

        normalized.append({"tool": tool, "args": args})

    return normalized


def _normalize_plan_workflow(args: dict) -> dict | None:
    if not isinstance(args, dict):
        return None

    raw_steps = args.get("steps") or args.get("plan") or args.get("workflow") or []
    if not isinstance(raw_steps, list):
        return None

    steps: list[dict] = []
    for index, raw in enumerate(raw_steps):
        if isinstance(raw, str):
            label = _short(raw, 160)
            detail = ""
        elif isinstance(raw, dict):
            label = _short(
                raw.get("label") or raw.get("step") or raw.get("title") or "",
                160,
            )
            detail = _short(raw.get("detail") or raw.get("notes") or raw.get("rationale") or "", 240)
        else:
            continue

        if not label:
            continue

        steps.append({"index": index, "label": label, "detail": detail})

    if not steps:
        return None

    title = _short(args.get("title") or args.get("name") or "", 100) or "Workflow"

    return {"title": title, "steps": steps}


def _public_search_result(batches: list[dict]) -> dict:
    return {
        "batches": [
            {
                "target": batch.get("target"),
                "query": batch.get("query"),
                "label": batch.get("label"),
                "result_count": batch.get("result_count"),
                "error": batch.get("error"),
                "results": [
                    {
                        "title": item.get("title"),
                        "url": item.get("url"),
                        "court": item.get("court"),
                        "date": item.get("date"),
                        "excerpt": _short(item.get("excerpt") or "", 600),
                    }
                    for item in batch.get("results") or []
                ],
            }
            for batch in batches
        ],
    }


def _model_message_for_tool_results(tool_outputs: list[dict]) -> str:
    return "Tool results:\n" + json.dumps(tool_outputs, ensure_ascii=False)[
        : _int_env("AGENT_TOOL_RESULT_MAX_CHARS", 60000)
    ]


def run_agent_loop(
    *,
    model: str,
    temperature: float,
    message: str,
    history: list[dict],
    attachments: list[dict],
    emit,
) -> None:
    """Run the agent loop and stream events via ``emit``."""

    system_prompt = build_agent_loop_system_prompt(
        tool_catalog=tool_catalog_for_prompt(),
        search_target_catalog=search_target_catalog(),
        attachment_names=[str(a.get("name") or "") for a in attachments if a.get("name")],
    )

    messages = _build_seed_messages(
        system_prompt=system_prompt,
        history=history,
        message=message,
        attachments=attachments,
    )

    max_steps = _int_env("AGENT_MAX_STEPS", 12)
    json_timeout = _int_env("AGENT_JSON_TIMEOUT_SECONDS", 90)
    asked_user = False
    consecutive_empty_or_failed = 0

    emit({"event": "started", "model": model})

    for step in range(1, max_steps + 1):
        emit({"event": "step_started", "step": step})

        try:
            raw = _call_json(model, messages, temperature, json_timeout)
            payload = parse_json_payload(raw)
        except Exception:
            current_app.logger.warning(
                "Agent JSON planner failed (step %s):\n%s",
                step,
                traceback.format_exc(),
            )
            payload = {"plan": "", "actions": []}

        plan_text = _short(payload.get("plan"), 1200) if isinstance(payload, dict) else ""
        actions = _normalize_actions(payload)

        if plan_text:
            emit({"event": "plan", "step": step, "text": plan_text})

        if not actions:
            messages.append(
                {
                    "role": "assistant",
                    "content": json.dumps({"plan": plan_text, "actions": []}),
                }
            )
            consecutive_empty_or_failed += 1
            if consecutive_empty_or_failed >= 2:
                break
            # Give the model one nudge to either act or stop cleanly. Without
            # nudging, models sometimes emit empty actions before the first
            # search; this lets them retry once before we move to the answer.
            messages.append(
                {
                    "role": "user",
                    "content": (
                        "You returned no actions. If you still need evidence, "
                        "issue one or more search actions now. If you have "
                        "enough to answer, return actions: [] again and the "
                        "system will move to the final answer."
                    ),
                }
            )
            continue

        consecutive_empty_or_failed = 0

        # ask_user short-circuits the loop and ends the turn cleanly.
        for action in actions:
            if action.get("tool") == "ask_user":
                question = _short(action.get("args", {}).get("question"), 1200)
                if question:
                    emit({"event": "ask_user", "step": step, "question": question})
                    messages.append(
                        {
                            "role": "assistant",
                            "content": json.dumps({"plan": plan_text, "actions": actions}),
                        }
                    )
                    asked_user = True
                    break
        if asked_user:
            break

        tool_outputs: list[dict] = []
        for index, action in enumerate(actions):
            tool = action["tool"]
            args = action.get("args") or {}
            call_id = f"s{step}-c{index}"

            if tool == "plan":
                workflow = _normalize_plan_workflow(args)
                if workflow:
                    emit(
                        {
                            "event": "plan_workflow",
                            "id": call_id,
                            "step": step,
                            "title": workflow["title"],
                            "steps": workflow["steps"],
                        }
                    )
                    tool_outputs.append(
                        {
                            "tool": "plan",
                            "args": args,
                            "output": {
                                "ok": True,
                                "acknowledged": True,
                                "note": "Workflow plan displayed to the user.",
                            },
                        }
                    )
                else:
                    tool_outputs.append(
                        {
                            "tool": "plan",
                            "args": args,
                            "output": {
                                "ok": False,
                                "error": (
                                    "plan tool requires args.steps: a non-empty list of "
                                    "{label, detail?} objects."
                                ),
                            },
                        }
                    )
                continue

            emit(
                {
                    "event": "tool_call",
                    "id": call_id,
                    "step": step,
                    "tool": tool,
                    "args": args,
                }
            )

            if tool == "search":
                def on_search_batch(batch, *, index, total):
                    emit(
                        {
                            "event": "search_progress",
                            "id": call_id,
                            "step": step,
                            "batch": batch,
                            "index": index,
                            "total": total,
                        }
                    )

                raw_output = execute_search(
                    args,
                    on_batch=on_search_batch,
                )
                public_output = (
                    _public_search_result(raw_output.get("batches") or [])
                    if raw_output.get("ok")
                    else {"error": raw_output.get("error") or "search failed"}
                )
            elif tool == "ask_user":
                # Already handled above; should not reach here.
                continue
            else:
                raw_output = {
                    "ok": False,
                    "error": f"Unknown tool: {tool}. Use one of: plan, search, ask_user.",
                }
                public_output = {"error": raw_output["error"]}

            emit(
                {
                    "event": "tool_result",
                    "id": call_id,
                    "step": step,
                    "tool": tool,
                    "output": public_output,
                }
            )

            tool_outputs.append({"tool": tool, "args": args, "output": raw_output})

        messages.append(
            {
                "role": "assistant",
                "content": json.dumps({"plan": plan_text, "actions": actions}),
            }
        )
        messages.append({"role": "user", "content": _model_message_for_tool_results(tool_outputs)})

    if asked_user:
        emit({"event": "done", "reason": "ask_user"})
        return

    # Phase 2: stream the final answer as plain text.
    messages.append({"role": "user", "content": build_agent_loop_final_answer_instruction()})
    emit({"event": "answer_started"})

    try:
        _stream_text(
            model=model,
            messages=messages,
            temperature=temperature,
            on_delta=lambda delta: emit({"event": "answer_delta", "text": delta}),
        )
    except Exception:
        current_app.logger.error(
            "Agent final answer streaming failed:\n%s", traceback.format_exc()
        )
        emit({"event": "error", "error": "Final answer streaming failed."})
        return

    emit({"event": "done", "reason": "answered"})
