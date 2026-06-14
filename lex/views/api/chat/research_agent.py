import json
import os
import queue
import re
import threading
import traceback

from flask import Response, current_app, jsonify, request
import ollama

from lex.prompts import (
    build_autonomous_resume_decision_json_repair_prompt,
    build_autonomous_resume_decision_prompt,
    build_autonomous_re_evaluation_json_repair_prompt,
    build_autonomous_re_evaluation_prompt,
    build_autonomous_resume_effective_message,
    build_autonomous_workflow_prompt,
    build_autonomous_workflow_json_repair_prompt,
    build_research_agent_prompt,
    build_research_thinking_prompt,
    build_research_json_repair_prompt,
    build_research_tool_review_prompt,
    build_upload_continuation_effective_message,
    messages_for_prompt,
    prompt_role,
)
from lex.tools.research import (
    normalize_research_tool_calls,
)
from lex.tools.source import run_source_tool_calls
from lex.utils import get_limiter, get_openai_client, get_openai_model_name, list_available_models
from lex.utils.json_payload import parse_json_payload

def _positive_int(value, default: int, maximum: int | None = None) -> int:
    try:
        parsed = int(value)
        if parsed < 1:
            raise ValueError
    except Exception:
        parsed = default

    if maximum is not None:
        parsed = min(parsed, maximum)

    return parsed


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


def _agent_prompt(
    message: str,
    attachments: list[dict],
    history: list[dict],
    completed_queries: list[dict],
    prior_results: list[dict],
    public_note: str,
    round_number: int,
    remaining_queries: int,
    max_queries_this_round: int,
) -> str:
    return build_research_agent_prompt(
        message=message,
        history_context=_history_context(history),
        attachment_context=_attachment_context(attachments),
        completed_queries=completed_queries,
        prior_results=prior_results,
        public_note=public_note,
        round_number=round_number,
        remaining_queries=remaining_queries,
        max_queries_this_round=max_queries_this_round,
    )


def _thinking_prompt(
    message: str,
    attachments: list[dict],
    history: list[dict],
    completed_queries: list[dict],
    prior_results: list[dict],
    round_number: int,
    remaining_queries: int,
    max_queries_this_round: int,
) -> str:
    return build_research_thinking_prompt(
        message=message,
        history_context=_history_context(history),
        attachment_context=_attachment_context(attachments),
        completed_queries=completed_queries,
        prior_results=prior_results,
        round_number=round_number,
        remaining_queries=remaining_queries,
        max_queries_this_round=max_queries_this_round,
    )


def _history_context(history: list[dict]) -> str:
    if not history:
        return "None."

    selected = history[-8:]
    lines = []
    for item in selected:
        role = str(item.get("role") or "message").strip()
        content = re.sub(r"\s+", " ", str(item.get("content") or "")).strip()
        if content:
            lines.append(f"{role}: {content[:1200]}")

    return "\n".join(lines) if lines else "None."


def _attachment_context(attachments: list[dict]) -> str:
    if not attachments:
        return "None."

    max_chars = int(os.environ.get("RESEARCH_AGENT_ATTACHMENT_EXCERPT_CHARS", "8000"))
    remaining = max_chars
    excerpts = []

    for index, attachment in enumerate(attachments, start=1):
        if remaining <= 0:
            break

        name = str(attachment.get("name") or f"attachment-{index}").strip()
        text = re.sub(r"\s+", " ", str(attachment.get("text") or "")).strip()
        if not text:
            continue

        excerpt = text[: min(remaining, max_chars // max(1, len(attachments)))]
        excerpts.append(f"[{index}] {name}\n{excerpt}")
        remaining -= len(excerpt)

    return "\n\n".join(excerpts) if excerpts else "None."


def _sanitize_public_note(text: str, fallback: str = "") -> str:
    note = re.sub(r"\s+", " ", str(text or "")).strip()
    note = re.sub(r"^```(?:text|markdown)?|```$", "", note).strip()
    if not note:
        return fallback
    return note[:700]


_AUTONOMOUS_RUNTIME_TOOL_EFFECTS = {
    "/api/tools/agent/research": "research",
    "agent.research": "research",
    "research": "research",
    "/api/tools/agent/answer": "answer",
    "agent.answer": "answer",
    "answer": "answer",
    "synthesize": "answer",
    "/api/tools/agent/ask-user": "ask_user",
    "agent.ask_user": "ask_user",
    "ask_user": "ask_user",
    "ask-user": "ask_user",
    "/api/tools/agent/workflow": "workflow",
    "agent.workflow": "workflow",
    "workflow": "workflow",
    "/api/tools/agent/clear-context": "clear_context",
    "agent.clear_context": "clear_context",
    "clear_context": "clear_context",
}


def _compact_agent_tool_calls(raw_calls) -> list[dict]:
    if not isinstance(raw_calls, list):
        return []

    calls = []
    for item in raw_calls[:16]:
        if not isinstance(item, dict):
            continue

        arguments = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        tool = re.sub(
            r"\s+",
            " ",
            str(item.get("tool") or item.get("name") or item.get("route") or "").strip(),
        )[:180]
        reason = re.sub(r"\s+", " ", str(item.get("reason") or "").strip())[:700]
        calls.append(
            {
                "tool": tool,
                "reason": reason,
                "arguments": arguments,
            }
        )

    return calls


def _runtime_effects_for_tool_calls(tool_calls: list[dict]) -> set[str]:
    effects = set()
    for call in tool_calls:
        if not isinstance(call, dict):
            continue
        tool = str(call.get("tool") or "").strip()
        normalized = re.sub(r"[^a-z0-9_./-]+", "_", tool.lower()).strip("_")
        effect = _AUTONOMOUS_RUNTIME_TOOL_EFFECTS.get(normalized)
        if effect:
            effects.add(effect)
    return effects


def _resume_requests_effect(decision: dict | None, effect: str) -> bool:
    if not isinstance(decision, dict):
        return False
    return effect in _runtime_effects_for_tool_calls(decision.get("tool_calls") or [])


def _unknown_agent_tool_calls(decision: dict | None) -> list[dict]:
    if not isinstance(decision, dict):
        return []
    unknown = []
    for call in decision.get("tool_calls") or []:
        if not call.get("tool"):
            continue
        if not _runtime_effects_for_tool_calls([call]):
            unknown.append(call)
    return unknown


def _operations_require_user_approval(operations: list) -> bool:
    for operation in operations or []:
        if isinstance(operation, dict) and operation.get("requires_user_approval"):
            return True
    return False


def _requires_explicit_user_approval(
    *,
    workflow: dict | None,
    tool_calls: list[dict] | None = None,
    operations: list | None = None,
) -> bool:
    workflow = workflow if isinstance(workflow, dict) else {}
    if workflow.get("ask_user"):
        return True
    if "ask_user" in _runtime_effects_for_tool_calls(tool_calls or []):
        return True
    return _operations_require_user_approval(operations)


def _re_eval_should_pause_for_user(
    re_evaluation: dict,
    *,
    re_eval_effects: set[str],
    workflow: dict,
    remaining_queries: int,
) -> bool:
    unknown_tools = _unknown_agent_tool_calls(re_evaluation)
    if unknown_tools and "research" not in re_eval_effects:
        return True

    if "ask_user" not in re_eval_effects:
        return False

    if _operations_require_user_approval(re_evaluation.get("operations")):
        return True

    if (
        remaining_queries > 0
        and workflow.get("research", {}).get("enabled")
        and "answer" not in re_eval_effects
    ):
        return False

    return True


def _result_snapshots_from_state(state: dict | None) -> list[dict]:
    if not isinstance(state, dict):
        return []

    snapshots = list(state.get("result_snapshots") or [])
    if snapshots:
        return snapshots

    for round_item in state.get("rounds") or []:
        if isinstance(round_item, dict) and isinstance(round_item.get("results"), list):
            snapshots.extend(round_item["results"])
    return snapshots


def _call_model_text(
    model: str,
    prompt: str,
    temperature: float,
    timeout: int = 45,
    *,
    json_mode: bool = True,
    role: str = prompt_role("research_tool_planner"),
    tool_route: str | None = None,
) -> str:
    if tool_route:
        current_app.logger.warning("TOOL POST %s start model=%s", tool_route, model)

    messages = messages_for_prompt(
        prompt,
        role=role,
        json_mode=json_mode,
        include_source_tools=True,
        include_agent_tools=False,
    )

    if model.startswith("ollama"):
        ollama_client = ollama.Client(host=os.environ["OLLAMA_API_URL"], timeout=timeout)
        kwargs = {
            "model": model.replace("ollama/", ""),
            "options": {"temperature": temperature},
            "messages": messages,
        }
        if json_mode:
            kwargs["format"] = "json"
        response = ollama_client.chat(**kwargs)
        output = response["message"]["content"] or ""
        if tool_route:
            current_app.logger.warning("TOOL POST %s finish chars=%s", tool_route, len(output))
        return output

    openai_client = get_openai_client()
    kwargs = {
        "model": get_openai_model_name(model),
        "temperature": temperature,
        "messages": messages,
        "timeout": timeout,
    }
    if json_mode:
        kwargs["response_format"] = {"type": "json_object"}
    response = openai_client.chat.completions.create(**kwargs)
    output = response.choices[0].message.content or "{}"
    if tool_route:
        current_app.logger.warning("TOOL POST %s finish chars=%s", tool_route, len(output))
    return output


def _call_json_model(
    model: str,
    prompt: str,
    temperature: float,
    timeout: int = 45,
    repair_prompt_builder=build_research_json_repair_prompt,
    role: str = prompt_role("research_tool_planner"),
    tool_route: str | None = None,
) -> dict:
    output = _call_model_text(
        model,
        prompt,
        temperature,
        timeout,
        json_mode=True,
        role=role,
        tool_route=tool_route,
    )

    try:
        return parse_json_payload(output)
    except Exception:
        pass

    repair_prompt = repair_prompt_builder(output)

    repaired = _call_model_text(
        model,
        repair_prompt,
        0.0,
        timeout,
        json_mode=True,
        role=role,
        tool_route=f"{tool_route}/repair" if tool_route else None,
    )
    try:
        return parse_json_payload(repaired)
    except Exception:
        return {
            "status": "continue",
            "reason": "",
            "tool_calls": [],
            "_parse_failed": True,
        }


def _clean_queries(
    payload: dict,
    seen: set[tuple[str, str]],
    remaining_queries: int,
    max_queries_this_round: int,
) -> list[dict]:
    return normalize_research_tool_calls(
        payload,
        seen,
        remaining_queries,
        max_queries_this_round,
    )


def _review_queries_with_model(
    *,
    model: str,
    message: str,
    history_context: str,
    attachment_context: str,
    completed_queries: list[dict],
    prior_results: list[dict],
    queries: list[dict],
    remaining_queries: int,
    max_queries_this_round: int,
    temperature: float,
) -> dict:
    if not queries:
        return {"queries": [], "decisions": [], "reason": ""}

    prompt = build_research_tool_review_prompt(
        message=message,
        history_context=history_context,
        attachment_context=attachment_context,
        planned_queries=queries,
        completed_queries=completed_queries,
        prior_results=prior_results,
        remaining_queries=remaining_queries,
        max_queries_this_round=max_queries_this_round,
    )

    timeout_seconds = _positive_int(
        os.environ.get("RESEARCH_TOOL_REVIEW_TIMEOUT_SECONDS", "8"),
        8,
        30,
    )
    result_queue: queue.Queue = queue.Queue(maxsize=1)
    app = current_app._get_current_object()

    def run_review():
        with app.app_context():
            try:
                result_queue.put(
                    (
                        "ok",
                        _call_json_model(
                            model,
                            prompt,
                            temperature,
                            timeout=timeout_seconds,
                            tool_route="/api/tools/agent/source-tool-review",
                        ),
                    )
                )
            except Exception as exc:
                result_queue.put(("error", exc))

    thread = threading.Thread(target=run_review, daemon=True)
    thread.start()
    thread.join(timeout_seconds)

    if thread.is_alive():
        return {
            "queries": queries,
            "decisions": [],
            "reason": "",
        }

    status, result = result_queue.get() if not result_queue.empty() else ("error", None)
    if status == "error":
        current_app.logger.warning(
            "Research tool applicability review failed; using planner output: %s",
            result,
        )
        return {
            "queries": queries,
            "decisions": [],
            "reason": "",
        }

    payload = result
    raw_calls = payload.get("tool_calls")
    if raw_calls is None:
        raw_calls = payload.get("queries") or []
    if not isinstance(raw_calls, list):
        raw_calls = []

    normalized = normalize_research_tool_calls(
        {"tool_calls": raw_calls},
        set(),
        remaining_queries,
        max_queries_this_round,
    )
    return {
        "queries": normalized,
        "decisions": _compact_review_decisions(payload.get("decisions") or []),
        "reason": str(payload.get("reason") or "").strip(),
    }


def _compact_review_decisions(decisions: list) -> list[dict]:
    compacted = []
    if not isinstance(decisions, list):
        return compacted

    for item in decisions[:12]:
        if not isinstance(item, dict):
            continue
        replacement = item.get("replacement") if isinstance(item.get("replacement"), dict) else {}
        compacted.append(
            {
                "action": str(item.get("action") or "").strip()[:40],
                "tool": str(item.get("tool") or "").strip()[:120],
                "search_target": str(item.get("search_target") or "").strip()[:120],
                "search_statement": str(item.get("search_statement") or "").strip()[:300],
                "reason": str(item.get("reason") or "").strip()[:500],
                "replacement": {
                    "tool": str(replacement.get("tool") or "").strip()[:120],
                    "search_target": str(replacement.get("search_target") or "").strip()[:120],
                    "search_statement": str(replacement.get("search_statement") or "").strip()[
                        :300
                    ],
                },
            }
        )
    return compacted


def _dedupe_reviewed_queries(queries: list[dict], seen: set[tuple[str, str]]) -> list[dict]:
    deduped = []
    for query in queries:
        key = (
            str(query.get("tool") or query.get("search_target") or "").strip(),
            str(query.get("search_statement") or "").strip().lower(),
        )
        if not key[0] or not key[1] or key in seen:
            continue
        seen.add(key)
        deduped.append(query)
    return deduped


def _snapshot_results(batch_results: list[dict]) -> list[dict]:
    snapshot = []
    for batch in batch_results:
        results = batch.get("results") or []
        item = {
            "tool": batch.get("tool"),
            "agent": batch.get("agent"),
            "angle": batch.get("angle"),
            "search_target": batch.get("search_target"),
            "search_statement": batch.get("search_statement"),
            "result_count": len(results),
        }
        if batch.get("error"):
            item["error"] = batch["error"]
        if results:
            top = results[0]
            item["top_result"] = {
                "title": top.get("ui_text") or top.get("case_name"),
                "status": top.get("status"),
                "source_quality": top.get("_source_quality") or "",
                "url": top.get("ui_url") or top.get("absolute_url") or "",
                "text": str(top.get("text") or "")[:800],
            }
        snapshot.append(item)

    return snapshot


def _compact_workflow_step(step: dict, index: int) -> dict:
    raw_key = str(step.get("key") or step.get("id") or f"step-{index}").strip().lower()
    key = re.sub(r"[^a-z0-9_-]+", "-", raw_key).strip("-") or f"step-{index}"
    label = re.sub(r"\s+", " ", str(step.get("label") or "").strip())
    detail = re.sub(r"\s+", " ", str(step.get("detail") or "").strip())
    kind = re.sub(r"[^a-z_]+", "", str(step.get("kind") or "other").strip().lower())

    return {
        "key": key[:60],
        "label": label[:90],
        "detail": detail[:240],
        "kind": kind[:30] or "other",
        "optional": bool(step.get("optional")),
    }


def _sanitize_workflow_plan(payload: dict, defaults: dict) -> dict:
    if not isinstance(payload, dict):
        payload = {}

    raw_steps = payload.get("steps") if isinstance(payload.get("steps"), list) else []
    steps = [
        _compact_workflow_step(step, index)
        for index, step in enumerate(raw_steps[:12], start=1)
        if isinstance(step, dict)
    ]
    research = payload.get("research") if isinstance(payload.get("research"), dict) else {}
    answer = payload.get("answer") if isinstance(payload.get("answer"), dict) else {}
    workflow_tool_calls = _compact_agent_tool_calls(payload.get("tool_calls") or payload.get("tools") or [])
    workflow_effects = _runtime_effects_for_tool_calls(workflow_tool_calls)
    curation_policy = str(answer.get("curation_policy") or "standard").strip().lower()
    if curation_policy not in {"skip", "light", "standard", "strict", "custom"}:
        curation_policy = "custom" if str(answer.get("curation_policy") or "").strip() else "standard"

    custom_passes = []
    if isinstance(answer.get("curation_passes"), list):
        custom_passes = [
            re.sub(r"\s+", " ", str(item).strip())[:180]
            for item in answer["curation_passes"][:6]
            if str(item or "").strip()
        ]

    def cap_int(value, default, maximum):
        return _positive_int(value, default, maximum)

    mode = (
        re.sub(r"[^a-z_]+", "", str(payload.get("mode") or "research_then_answer").lower())
        or "research_then_answer"
    )
    if workflow_effects:
        research_enabled_default = "research" in workflow_effects
    else:
        research_enabled_default = mode not in {"direct_answer", "ask_user"}

    plan = {
        "ask_user": "ask_user" in workflow_effects or mode == "ask_user",
        "proposed_user_message": re.sub(
            r"\s+", " ", str(payload.get("proposed_user_message") or "").strip()
        )[:1200],
        "mode": mode,
        "workflow_goal": re.sub(r"\s+", " ", str(payload.get("workflow_goal") or "").strip())[:240],
        "tool_calls": workflow_tool_calls,
        "steps": steps,
        "research": {
            "enabled": bool(research.get("enabled", research_enabled_default)),
            "max_rounds": cap_int(research.get("max_rounds"), defaults["max_rounds"], 25),
            "max_total_queries": cap_int(
                research.get("max_total_queries"),
                defaults["max_total_queries"],
                200,
            ),
            "max_queries_per_round": cap_int(
                research.get("max_queries_per_round"),
                defaults["max_queries_per_round"],
                25,
            ),
            "review_tools": bool(research.get("review_tools", True)),
            "strategy_note": re.sub(r"\s+", " ", str(research.get("strategy_note") or "").strip())[
                :500
            ],
        },
        "answer": {
            "enabled": bool(answer.get("enabled", True)),
            "curation_policy": curation_policy,
            "curation_passes": custom_passes,
            "style": re.sub(r"\s+", " ", str(answer.get("style") or "").strip())[:500],
            "follow_up_offer": re.sub(
                r"\s+", " ", str(answer.get("follow_up_offer") or "").strip()
            )[:500],
        },
    }

    if plan["mode"] == "ask_user":
        plan["ask_user"] = True
    if plan["ask_user"]:
        plan["research"]["enabled"] = False
        plan["answer"]["enabled"] = False

    return plan


def _workflow_prompt(
    message: str,
    attachments: list[dict],
    history: list[dict],
    max_rounds: int,
    max_total_queries: int,
    max_queries_per_round: int,
) -> str:
    return build_autonomous_workflow_prompt(
        message=message,
        history_context=_history_context(history),
        attachment_context=_attachment_context(attachments),
        max_rounds=max_rounds,
        max_total_queries=max_total_queries,
        max_queries_per_round=max_queries_per_round,
    )


def _first_workflow_step_key(workflow: dict, kinds: set[str] | None = None) -> str | None:
    steps = workflow.get("steps") if isinstance(workflow.get("steps"), list) else []
    if kinds:
        for step in steps:
            if step.get("kind") in kinds:
                return step.get("key")
    return steps[0].get("key") if steps else None


def _re_evaluate_workflow(
    *,
    model: str,
    message: str,
    attachments: list[dict],
    history: list[dict],
    workflow: dict,
    completed_queries: list[dict],
    prior_results: list[dict],
    remaining_queries: int,
    defaults: dict,
    temperature: float,
) -> dict:
    prompt = build_autonomous_re_evaluation_prompt(
        message=message,
        history_context=_history_context(history),
        attachment_context=_attachment_context(attachments),
        current_workflow=workflow,
        completed_queries=completed_queries,
        prior_results=prior_results,
        remaining_queries=remaining_queries,
        max_rounds=defaults["max_rounds"],
        max_total_queries=defaults["max_total_queries"],
        max_queries_per_round=defaults["max_queries_per_round"],
    )
    payload = _call_json_model(
        model,
        prompt,
        temperature,
        timeout=_positive_int(
            os.environ.get("AUTONOMOUS_RE_EVALUATION_TIMEOUT_SECONDS", "30"),
            30,
            90,
        ),
        repair_prompt_builder=build_autonomous_re_evaluation_json_repair_prompt,
        role=prompt_role("autonomous_re_evaluation"),
        tool_route="/api/tools/agent/re-evaluate",
    )

    raw_workflow = (
        payload.get("workflow") if isinstance(payload.get("workflow"), dict) else workflow
    )
    updated_workflow = _sanitize_workflow_plan(raw_workflow, defaults)
    tool_calls = _compact_agent_tool_calls(payload.get("tool_calls") or payload.get("tools") or [])
    runtime_effects = _runtime_effects_for_tool_calls(tool_calls)

    return {
        "changed": bool(payload.get("changed")),
        "reason": re.sub(r"\s+", " ", str(payload.get("reason") or "").strip())[:700],
        "proposed_user_message": re.sub(
            r"\s+", " ", str(payload.get("proposed_user_message") or "").strip()
        )[:1200],
        "tool_calls": tool_calls,
        "runtime_effects": sorted(runtime_effects),
        "workflow": updated_workflow,
    }


def _resume_decision(
    *,
    model: str,
    message: str,
    attachments: list[dict],
    history: list[dict],
    prior_state: dict,
    user_decision: str,
    defaults: dict,
    temperature: float,
) -> dict:
    prompt = build_autonomous_resume_decision_prompt(
        message=message,
        history_context=_history_context(history),
        attachment_context=_attachment_context(attachments),
        prior_state=prior_state,
        user_decision=user_decision,
        max_rounds=defaults["max_rounds"],
        max_total_queries=defaults["max_total_queries"],
        max_queries_per_round=defaults["max_queries_per_round"],
    )
    payload = _call_json_model(
        model,
        prompt,
        temperature,
        timeout=_positive_int(
            os.environ.get("AUTONOMOUS_RESUME_DECISION_TIMEOUT_SECONDS", "30"),
            30,
            90,
        ),
        repair_prompt_builder=build_autonomous_resume_decision_json_repair_prompt,
        role=prompt_role("autonomous_resume_decision"),
        tool_route="/api/tools/agent/resume-decision",
    )
    raw_workflow = payload.get("workflow") if isinstance(payload.get("workflow"), dict) else {}
    fallback_workflow = (
        prior_state.get("workflow") if isinstance(prior_state.get("workflow"), dict) else {}
    )
    workflow = _sanitize_workflow_plan(raw_workflow or fallback_workflow, defaults)
    operations = payload.get("operations") if isinstance(payload.get("operations"), list) else []
    tool_calls = _compact_agent_tool_calls(payload.get("tool_calls") or payload.get("tools") or [])

    return {
        "decision_summary": re.sub(
            r"\s+", " ", str(payload.get("decision_summary") or payload.get("reason") or "").strip()
        )[:700],
        "message_to_user": re.sub(r"\s+", " ", str(payload.get("message_to_user") or "").strip())[
            :1200
        ],
        "operations": operations[:12],
        "tool_calls": tool_calls,
        "workflow": workflow,
    }


@current_app.route("/api/research-agent", methods=["POST"])
@get_limiter().limit()
def post_research_agent():
    input_data = request.get_json() or {}
    if input_data.get("stream"):
        app = current_app._get_current_object()

        def generate():
            event_queue = queue.Queue()
            done = object()

            def worker():
                with app.app_context():

                    def emit(event: dict):
                        event_queue.put(event)

                    result, status = _run_research_agent(input_data, emit=emit)
                    if status != 200:
                        event_queue.put({"event": "error", **result})
                    event_queue.put(done)

            threading.Thread(target=worker, daemon=True).start()

            while True:
                event = event_queue.get()
                if event is done:
                    break
                yield json.dumps(event) + "\n"

        return Response(generate(), mimetype="application/x-ndjson")

    result, status = _run_research_agent(input_data)
    return jsonify(result), status


def _run_research_agent(input_data: dict, emit=None) -> tuple[dict, int]:
    def send(event: str, data: dict | None = None):
        if emit:
            emit({"event": event, **(data or {})})

    available_models = list_available_models()

    if input_data.get("model") not in available_models:
        return {"error": "Requested model is invalid or not available."}, 400

    message = str(input_data.get("message") or "").strip()
    if not message:
        return {"error": "Message cannot be empty."}, 400

    attachments = []
    try:
        for attachment in input_data.get("attachments") or []:
            if not isinstance(attachment, dict):
                continue
            attachments.append(
                {
                    "name": str(attachment.get("name") or "attachment").strip(),
                    "text": str(attachment.get("text") or "").strip(),
                }
            )
    except Exception:
        attachments = []

    history = []
    try:
        for item in input_data.get("history") or []:
            if not isinstance(item, dict):
                continue
            history.append(
                {
                    "role": str(item.get("role") or "message").strip(),
                    "content": str(item.get("content") or "").strip(),
                }
            )
    except Exception:
        history = []

    effective_message = _resolve_effective_message(message, attachments, history)

    try:
        temperature = float(input_data.get("temperature", 0.0))
        assert temperature >= 0.0
    except Exception:
        return {"error": "temperature must be a float superior or equal to 0.0."}, 400

    model = input_data["model"]
    max_rounds = _positive_int(
        input_data.get("max_rounds"),
        int(os.environ.get("RESEARCH_AGENT_MAX_ROUNDS", "10")),
        25,
    )
    max_total_queries = _positive_int(
        input_data.get("max_total_queries"),
        int(os.environ.get("RESEARCH_AGENT_MAX_TOTAL_QUERIES", "60")),
        200,
    )
    max_queries_per_round = _positive_int(
        input_data.get("max_queries_per_round"),
        int(os.environ.get("RESEARCH_AGENT_MAX_QUERIES_PER_ROUND", "8")),
        25,
    )
    max_parallel_agents = _positive_int(
        input_data.get("max_parallel_agents"),
        int(os.environ.get("RESEARCH_AGENT_MAX_PARALLEL_AGENTS", "5")),
        10,
    )

    workflow_defaults = {
        "max_rounds": max_rounds,
        "max_total_queries": max_total_queries,
        "max_queries_per_round": max_queries_per_round,
    }

    resume_state = input_data.get("resume") if isinstance(input_data.get("resume"), dict) else None
    user_decision = str(input_data.get("user_decision") or "").strip()
    resume_decision = None
    if resume_state:
        try:
            resume_decision = _resume_decision(
                model=model,
                message=effective_message,
                attachments=attachments,
                history=history,
                prior_state=resume_state,
                user_decision=user_decision,
                defaults=workflow_defaults,
                temperature=temperature,
            )
        except Exception:
            current_app.logger.warning(
                "Autonomous resume decision failed; continuing with prior workflow.\n%s",
                traceback.format_exc(),
            )
            resume_decision = {
                "decision_summary": "",
                "message_to_user": "",
                "operations": [],
                "tool_calls": [
                    {
                        "tool": "agent.research",
                        "reason": "Resume decision failed, so continue the existing autonomous run.",
                        "arguments": {},
                    }
                ],
                "workflow": _sanitize_workflow_plan(
                    resume_state.get("workflow") or {}, workflow_defaults
                ),
            }

        resume_wants_user = _resume_requests_effect(resume_decision, "ask_user")
        resume_wants_answer = _resume_requests_effect(resume_decision, "answer")
        resume_wants_research = _resume_requests_effect(resume_decision, "research")
        resume_wants_workflow = _resume_requests_effect(resume_decision, "workflow")
        unknown_tool_calls = _unknown_agent_tool_calls(resume_decision)
        approval_operations = [
            operation
            for operation in resume_decision.get("operations") or []
            if isinstance(operation, dict) and operation.get("requires_user_approval")
        ]
        prior_awaiting_approval = bool(resume_state.get("awaiting_user_approval"))
        approval_resolved = bool(
            resume_state.get("approval_resolved") or prior_awaiting_approval
        )

        if approval_resolved and resume_wants_user and not approval_operations:
            resume_decision["workflow"]["ask_user"] = False
            if not (resume_wants_research or resume_wants_answer or resume_wants_workflow):
                resume_decision.setdefault("tool_calls", []).insert(
                    0,
                    {
                        "tool": "agent.research",
                        "reason": "The user already approved continuing this workflow.",
                        "arguments": {},
                    },
                )
                resume_wants_research = True
            resume_wants_user = False

        if _requires_explicit_user_approval(
            workflow=resume_decision["workflow"],
            tool_calls=resume_decision.get("tool_calls"),
            operations=resume_decision.get("operations"),
        ) or approval_operations:
            workflow = resume_decision["workflow"]
            result = {
                "queries": resume_state.get("queries") or [],
                "results": resume_state.get("results") or [],
                "rounds": resume_state.get("rounds") or [],
                "workflow": workflow,
                "answer_plan": workflow["answer"],
                "needs_user_approval": True,
                "proposal": resume_decision["message_to_user"] or resume_decision["decision_summary"],
                "request_message": resume_state.get("message") or message,
                "resume_operations": resume_decision["operations"],
                "resume_tool_calls": resume_decision["tool_calls"],
            }
            send(
                "workflow_planned",
                {
                    "workflow": workflow,
                    "workflow_steps": workflow["steps"],
                    "note": result["proposal"],
                },
            )
            send("done", result)
            return result, 200

        if resume_wants_answer and not resume_wants_research:
            workflow = resume_decision["workflow"]
            result = {
                "queries": resume_state.get("queries") or [],
                "results": resume_state.get("results") or [],
                "rounds": resume_state.get("rounds") or [],
                "workflow": workflow,
                "answer_plan": workflow["answer"],
                "needs_user_approval": False,
                "proposal": "",
                "ready_for_answer": workflow.get("answer", {}).get("enabled", True) is not False,
                "resume_operations": resume_decision["operations"],
                "resume_tool_calls": resume_decision["tool_calls"],
                "request_message": resume_state.get("message") or message,
            }
            send(
                "workflow_planned",
                {
                    "workflow": workflow,
                    "workflow_steps": workflow["steps"],
                    "note": resume_decision["message_to_user"]
                    or resume_decision["decision_summary"]
                    or "",
                },
            )
            send("done", result)
            return result, 200

        if unknown_tool_calls and not (resume_wants_research or resume_wants_workflow):
            workflow = resume_decision["workflow"]
            proposal = (
                resume_decision["message_to_user"]
                or resume_decision["decision_summary"]
                or "Lex proposed a tool this app cannot execute yet."
            )
            result = {
                "queries": resume_state.get("queries") or [],
                "results": resume_state.get("results") or [],
                "rounds": resume_state.get("rounds") or [],
                "workflow": workflow,
                "answer_plan": workflow["answer"],
                "needs_user_approval": True,
                "proposal": proposal,
                "request_message": resume_state.get("message") or message,
                "resume_operations": resume_decision["operations"],
                "resume_tool_calls": resume_decision["tool_calls"],
            }
            send(
                "workflow_planned",
                {
                    "workflow": workflow,
                    "workflow_steps": workflow["steps"],
                    "note": proposal,
                },
            )
            send("done", result)
            return result, 200

    resume_continues_prior = bool(resume_decision and _resume_requests_effect(resume_decision, "research"))
    if resume_continues_prior:
        workflow_payload = resume_decision["workflow"]
        prior_request = str(resume_state.get("message") or "").strip()
        if prior_request:
            effective_message = build_autonomous_resume_effective_message(
                original_request=prior_request,
                latest_message=message,
            )
    elif resume_decision and (
        _resume_requests_effect(resume_decision, "workflow")
        or _resume_requests_effect(resume_decision, "clear_context")
    ):
        workflow_payload = None
    else:
        workflow_payload = None

    if workflow_payload is None:
        try:
            workflow_payload = _call_json_model(
                model,
                _workflow_prompt(
                    effective_message,
                    attachments,
                    history,
                    max_rounds,
                    max_total_queries,
                    max_queries_per_round,
                ),
                temperature,
                timeout=_positive_int(
                    os.environ.get("AUTONOMOUS_WORKFLOW_TIMEOUT_SECONDS", "35"),
                    35,
                    90,
                ),
                repair_prompt_builder=build_autonomous_workflow_json_repair_prompt,
                role=prompt_role("autonomous_workflow"),
                tool_route="/api/tools/agent/workflow-plan",
            )
        except Exception:
            current_app.logger.warning(
                "Autonomous workflow planning failed; using fallback workflow.\n%s",
                traceback.format_exc(),
            )
            workflow_payload = {}

    workflow = _sanitize_workflow_plan(workflow_payload, workflow_defaults)
    max_rounds = min(max_rounds, workflow["research"]["max_rounds"])
    max_total_queries = min(max_total_queries, workflow["research"]["max_total_queries"])
    max_queries_per_round = min(
        max_queries_per_round,
        workflow["research"]["max_queries_per_round"],
    )

    completed_queries = (
        list(resume_state.get("queries") or [])
        if resume_continues_prior
        else []
    )
    prior_snapshots = (
        list(resume_state.get("result_snapshots") or [])
        if resume_continues_prior
        else []
    )
    if not prior_snapshots and resume_continues_prior:
        for round_item in resume_state.get("rounds") or []:
            if isinstance(round_item, dict) and isinstance(round_item.get("results"), list):
                prior_snapshots.extend(round_item["results"])
    all_batch_results = (
        list(resume_state.get("results") or [])
        if resume_continues_prior
        else []
    )
    rounds = (
        list(resume_state.get("rounds") or [])
        if resume_continues_prior
        else []
    )
    seen = {
        (
            str(query.get("tool") or query.get("search_target") or "").strip(),
            str(query.get("search_statement") or "").strip().lower(),
        )
        for query in completed_queries
        if isinstance(query, dict)
    }
    needs_user_approval = False
    proposal = ""
    start_round_number = (
        max(
            [
                int(round_item.get("round") or 0)
                for round_item in rounds
                if isinstance(round_item, dict)
            ]
            or [0]
        )
        + 1
    )

    send(
        "started",
        {
            "max_rounds": max_rounds,
            "max_total_queries": max_total_queries,
            "attachments": [attachment["name"] for attachment in attachments],
            "workflow": workflow,
            "workflow_steps": workflow["steps"],
            "active_step_key": _first_workflow_step_key(workflow),
        },
    )
    send(
        "workflow_planned",
        {
            "workflow": workflow,
            "workflow_steps": workflow["steps"],
            "active_step_key": _first_workflow_step_key(workflow),
            "note": workflow.get("proposed_user_message") or workflow.get("workflow_goal") or "",
        },
    )

    if _requires_explicit_user_approval(workflow=workflow, tool_calls=workflow.get("tool_calls")):
        result = {
            "queries": [],
            "results": [],
            "rounds": [],
            "workflow": workflow,
            "answer_plan": workflow["answer"],
            "needs_user_approval": True,
            "proposal": workflow.get("proposed_user_message") or "",
            "request_message": message,
            "ready_for_answer": False,
        }
        send("done", result)
        return result, 200

    if not workflow["research"]["enabled"]:
        result = {
            "queries": [],
            "results": [],
            "rounds": [],
            "workflow": workflow,
            "answer_plan": workflow["answer"],
        }
        send("done", result)
        return result, 200

    try:
        round_number = start_round_number
        while round_number <= max_rounds:
            remaining_queries = max_total_queries - len(completed_queries)
            if remaining_queries <= 0:
                break

            send(
                "planning",
                {
                    "round": round_number,
                    "remaining_queries": remaining_queries,
                    "prior_results": len(prior_snapshots),
                    "active_step_key": _first_workflow_step_key(
                        workflow,
                        {"research", "plan"},
                    ),
                },
            )
            fallback_note = ""
            public_note = ""
            try:
                note_prompt = _thinking_prompt(
                    effective_message,
                    attachments,
                    history,
                    completed_queries,
                    prior_snapshots,
                    round_number,
                    remaining_queries,
                    max_queries_per_round,
                )
                public_note = _sanitize_public_note(
                    _call_model_text(
                        model,
                        note_prompt,
                        temperature,
                        timeout=30,
                        json_mode=False,
                        tool_route="/api/tools/agent/research-note",
                    ),
                    fallback=fallback_note,
                )
            except Exception:
                current_app.logger.warning(
                    "Research thinking note failed; using fallback note.\n%s",
                    traceback.format_exc(),
                )
            if public_note:
                send(
                    "thinking",
                    {
                        "round": round_number,
                        "note": public_note,
                        "active_step_key": _first_workflow_step_key(
                            workflow,
                            {"research", "plan"},
                        ),
                    },
                )

            prompt = _agent_prompt(
                effective_message,
                attachments,
                history,
                completed_queries,
                prior_snapshots,
                public_note,
                round_number,
                remaining_queries,
                max_queries_per_round,
            )
            try:
                payload = _call_json_model(
                    model,
                    prompt,
                    temperature,
                    tool_route="/api/tools/agent/source-tool-plan",
                )
            except Exception:
                current_app.logger.warning(
                    f"Research planner JSON parse failed: {traceback.format_exc()}"
                )
                payload = {
                    "status": "done",
                    "reason": "",
                    "queries": [],
                }
            status = str(payload.get("status") or "continue").strip().lower()
            proposed_queries = _clean_queries(
                payload, set(seen), remaining_queries, max_queries_per_round
            )
            if proposed_queries:
                send(
                    "reviewing_tools",
                    {
                        "round": round_number,
                        "query_count": len(proposed_queries),
                        "note": "",
                        "queries": proposed_queries,
                        "active_step_key": _first_workflow_step_key(workflow, {"review"}),
                    },
                )
            if workflow["research"]["review_tools"]:
                review = _review_queries_with_model(
                    model=model,
                    message=effective_message,
                    history_context=_history_context(history),
                    attachment_context=_attachment_context(attachments),
                    completed_queries=completed_queries,
                    prior_results=prior_snapshots,
                    queries=proposed_queries,
                    remaining_queries=remaining_queries,
                    max_queries_this_round=max_queries_per_round,
                    temperature=temperature,
                )
            else:
                review = {
                    "queries": proposed_queries,
                    "decisions": [],
                    "reason": "",
                }
            queries = _dedupe_reviewed_queries(review["queries"], seen)
            if proposed_queries or review.get("decisions") or review.get("reason"):
                send(
                    "reviewed_tools",
                    {
                        "round": round_number,
                        "proposed_count": len(proposed_queries),
                        "query_count": len(queries),
                        "reason": review.get("reason") or "",
                        "note": review.get("reason") or "",
                        "decisions": review.get("decisions") or [],
                        "queries": queries,
                        "active_step_key": _first_workflow_step_key(workflow, {"review"}),
                    },
                )
            if queries and status == "done":
                status = "continue"
            if (
                payload.get("_parse_failed") or (status == "done" and not completed_queries)
            ) and not queries:
                status = "done"
            send(
                "planned",
                {
                    "round": round_number,
                    "status": status,
                    "reason": payload.get("reason") or "",
                    "queries": queries,
                    "active_step_key": _first_workflow_step_key(
                        workflow,
                        {"research", "plan"},
                    ),
                },
            )

            if status == "done" and (round_number > 1 or not queries):
                rounds.append(
                    {
                        "round": round_number,
                        "status": "done",
                        "reason": payload.get("reason") or "",
                        "note": public_note,
                        "queries": [],
                        "results": [],
                    }
                )
                break

            if not queries:
                rounds.append(
                    {
                        "round": round_number,
                        "status": "done",
                        "reason": payload.get("reason") or "",
                        "note": public_note,
                        "queries": [],
                        "results": [],
                    }
                )
                break

            send(
                "searching",
                {
                    "round": round_number,
                    "query_count": len(queries),
                    "agents": sorted({query["agent"] for query in queries if query.get("agent")}),
                    "active_step_key": _first_workflow_step_key(workflow, {"research"}),
                },
            )
            batch_results = run_source_tool_calls(queries, max_workers=max_parallel_agents)
            snapshots = _snapshot_results(batch_results)
            completed_queries.extend(queries)
            prior_snapshots.extend(snapshots)
            all_batch_results.extend(batch_results)
            rounds.append(
                {
                    "round": round_number,
                    "status": "continue",
                    "reason": payload.get("reason") or "",
                    "note": public_note,
                    "queries": queries,
                    "results": snapshots,
                }
            )
            send(
                "searched",
                {
                    "round": round_number,
                    "results": snapshots,
                    "result_count": sum(item.get("result_count", 0) for item in snapshots),
                    "active_step_key": _first_workflow_step_key(workflow, {"research"}),
                },
            )

            remaining_after_search = max_total_queries - len(completed_queries)
            send(
                "re_evaluating",
                {
                    "round": round_number,
                    "remaining_queries": remaining_after_search,
                    "active_step_key": _first_workflow_step_key(
                        workflow,
                        {"re_evaluate", "plan"},
                    ),
                    "note": "",
                },
            )
            try:
                re_evaluation = _re_evaluate_workflow(
                    model=model,
                    message=effective_message,
                    attachments=attachments,
                    history=history,
                    workflow=workflow,
                    completed_queries=completed_queries,
                    prior_results=prior_snapshots,
                    remaining_queries=remaining_after_search,
                    defaults=workflow_defaults,
                    temperature=temperature,
                )
            except Exception:
                current_app.logger.warning(
                    "Autonomous workflow re_evaluate failed; keeping current plan.\n%s",
                    traceback.format_exc(),
                )
                re_evaluation = {
                    "changed": False,
                    "reason": "",
                    "proposed_user_message": "",
                    "tool_calls": [
                        {
                            "tool": "agent.research",
                            "reason": "Re-evaluation failed, so continue the current autonomous run.",
                            "arguments": {},
                        }
                    ],
                    "runtime_effects": ["research"],
                    "workflow": workflow,
                }

            workflow = re_evaluation["workflow"]
            max_rounds = min(workflow_defaults["max_rounds"], workflow["research"]["max_rounds"])
            max_total_queries = min(
                workflow_defaults["max_total_queries"],
                workflow["research"]["max_total_queries"],
            )
            max_queries_per_round = min(
                workflow_defaults["max_queries_per_round"],
                workflow["research"]["max_queries_per_round"],
            )
            send(
                "plan_updated" if re_evaluation["changed"] else "plan_re_evaluated",
                {
                    "round": round_number,
                    "workflow": workflow,
                    "workflow_steps": workflow["steps"],
                    "answer_plan": workflow["answer"],
                    "reason": re_evaluation["reason"],
                    "note": re_evaluation["proposed_user_message"] or re_evaluation["reason"] or "",
                    "active_step_key": _first_workflow_step_key(
                        workflow,
                        {"re_evaluate", "plan"},
                    ),
                },
            )

            re_eval_effects = set(re_evaluation.get("runtime_effects") or [])
            if _re_eval_should_pause_for_user(
                re_evaluation,
                re_eval_effects=re_eval_effects,
                workflow=workflow,
                remaining_queries=remaining_after_search,
            ):
                needs_user_approval = True
                proposal = (
                    re_evaluation["proposed_user_message"]
                    or workflow.get("proposed_user_message")
                    or re_evaluation["reason"]
                )
                break
            workflow["ask_user"] = False

            if "answer" in re_eval_effects and "research" not in re_eval_effects:
                rounds.append(
                    {
                        "round": round_number,
                        "status": "done",
                        "reason": re_evaluation["reason"] or "",
                        "note": re_evaluation["proposed_user_message"] or "",
                        "queries": [],
                        "results": [],
                    }
                )
                break

            if "research" not in re_eval_effects or not workflow["research"]["enabled"]:
                if (
                    remaining_after_search > 0
                    and workflow["research"]["enabled"]
                    and "answer" not in re_eval_effects
                ):
                    round_number += 1
                    continue

                rounds.append(
                    {
                        "round": round_number,
                        "status": "done",
                        "reason": re_evaluation["reason"] or "",
                        "note": re_evaluation["proposed_user_message"] or "",
                        "queries": [],
                        "results": [],
                    }
                )
                break

            if (
                round_number >= max_rounds
                and remaining_after_search > 0
                and max_rounds < workflow_defaults["max_rounds"]
            ):
                max_rounds += 1
                workflow["research"]["max_rounds"] = max_rounds
                send(
                    "plan_updated",
                    {
                        "round": round_number,
                        "workflow": workflow,
                        "workflow_steps": workflow["steps"],
                        "answer_plan": workflow["answer"],
                        "reason": re_evaluation.get("reason") or "",
                        "note": re_evaluation.get("proposed_user_message")
                        or workflow.get("proposed_user_message")
                        or "",
                        "active_step_key": _first_workflow_step_key(
                            workflow,
                            {"re_evaluate", "plan"},
                        ),
                    },
                )
            elif round_number >= max_rounds and remaining_after_search > 0:
                proposal_text = (
                    workflow.get("proposed_user_message")
                    or re_evaluation.get("proposed_user_message")
                    or ""
                )
                needs_user_approval = _requires_explicit_user_approval(
                    workflow=workflow,
                    tool_calls=re_evaluation.get("tool_calls"),
                )
                if needs_user_approval:
                    proposal = proposal_text or re_evaluation.get("reason") or ""
                    send(
                        "budget_expansion_requested",
                        {
                            "round": round_number,
                            "workflow": workflow,
                            "workflow_steps": workflow["steps"],
                            "answer_plan": workflow["answer"],
                            "remaining_queries": remaining_after_search,
                            "reason": re_evaluation.get("reason") or "",
                            "note": proposal_text,
                            "active_step_key": _first_workflow_step_key(
                                workflow,
                                {"re_evaluate", "plan"},
                            ),
                        },
                    )
                break

            round_number += 1

        ready_for_answer = (
            not needs_user_approval
            and workflow.get("answer", {}).get("enabled", True) is not False
        )
        result = {
            "queries": completed_queries,
            "results": all_batch_results,
            "rounds": rounds,
            "workflow": workflow,
            "answer_plan": workflow["answer"],
            "needs_user_approval": needs_user_approval,
            "proposal": proposal,
            "ready_for_answer": ready_for_answer,
            "resume_tool_calls": resume_decision.get("tool_calls", []) if resume_decision else [],
            "request_message": (
                resume_state.get("message")
                if resume_state and resume_continues_prior
                else message
            ),
        }
        send("done", result)
        return result, 200

    except Exception:
        current_app.logger.error(f"Research agent error: {traceback.format_exc()}")
        return {"error": "Research agent failed."}, 500
