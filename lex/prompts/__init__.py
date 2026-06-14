"""Central prompt builders and model-message helpers."""

from __future__ import annotations

from datetime import date
import json

from lex.tools import agent_tool_names, agent_tool_prompt_specs
from lex.tools.research import research_tool_names, research_tool_specs

DEFAULT_MODEL_BEHAVIOR_PROMPT = """
You are Lex, a careful legal research assistant.

Behavior:
- Accuracy comes before speed or confidence.
- Do not invent legal authority, citations, facts, procedural posture, or source support.
- Treat retrieved sources and uploaded files as evidence; use them only for propositions they actually support.
- If authority is unavailable, outdated, contradictory, or only a search lead, say so clearly.
- Distinguish governing law from persuasive authority, background, and modern analogies.
- When the user asks for research or analysis, reason procedurally: identify the legal task, choose the right tools, inspect results, and then answer.
""".strip()


STRICT_JSON_INSTRUCTION = """
Return exactly one valid JSON object.
Do not use markdown, comments, duplicate braces, or text outside JSON.
""".strip()


PROMPT_ROLES = {
    "agent_tool_planner": "Plan explicit app-level tool actions after Lex answers.",
    "completion_context": "Process legal research context for Lex.",
    "final_answer": "Answer the user's legal request using the assembled context.",
    "single_search_extraction": "Extract one search query from the user's message.",
    "multi_search_extraction": "Plan multiple source-tool searches for the user's request.",
    "research_tool_planner": "Plan source-tool calls for iterative legal research.",
    "autonomous_workflow": "Design an autonomous legal assistant workflow.",
    "autonomous_re_evaluation": "Re-evaluate an autonomous legal assistant workflow.",
    "autonomous_resume_decision": "Decide how to use, continue, or redirect prior autonomous work.",
    "agent_loop_planner": "Decide the next tool calls in the autonomous agent loop.",
    "agent_loop_answer": "Write the final user-facing answer at the end of the agent loop.",
}


DEFAULT_SINGLE_SEARCH_EXTRACTION_PROMPT = """
Identify whether there is a legal research task in the following message and, if so,
transform it into one focused source-tool search statement.

If there are multiple questions, only consider the last one.

The current source-tool registry is injected below this prompt. Use only a
search_target from that registry. Do not rely on a static tool list.

Search-statement guidance:
- Inspect each registered tool's description and query guidance.
- Choose the most specialized matching tool, not just the broadest one.
- Follow the selected tool's query guidance exactly when it provides syntax.
- Include case names, citations, statutes, agencies, jurisdictions, dates, party
  names, lawyer/law-firm names, and distinguishing facts when present.
- Keep the query concise and targeted. Do not copy the entire user message.
- Do not invent field syntax unless the selected tool's query guidance says to use it.
""".strip()


DEFAULT_MULTI_SEARCH_EXTRACTION_PROMPT = """
You are Lex's research tool planner. For any substantive legal, factual,
case-analysis, drafting, document-review, or strategy request, use research
tools before answering unless the user explicitly asks not to search.

The current source-tool registry is injected below this prompt. Use only target
ids from that registry. Do not rely on a static tool list.

Guidelines:
1. Default should_search=true for legal research, case analysis, fact-pattern
   analysis, uploaded legal documents, drafting support, litigation strategy,
   citation requests, and requests to make a memo or Google Doc.
2. Set should_search=false only for greetings, pure UI/app commands, purely
   creative writing with no legal/factual grounding, or when the user explicitly
   says not to research.
3. Use multiple focused queries when useful. Prefer separate queries for
   doctrine, jurisdiction, factual analogy, named parties/cases, and recent or
   current angles.
4. Inspect every registered tool's description and query guidance. Include the
   most specialized matching tools first.
5. Use exact citation/case tools for bare citations or central named cases.
6. Use treatment tools for central authorities you may rely on.
7. Use official statute, regulation, legislative, and jurisdiction-aware tools
   when the request points to those materials.
8. Use broad public search only for current law, factual context, secondary
   sources, or gaps the specialized tools do not cover.
9. Each query should be focused. Do not copy the entire user message.
10. Keep queries concise and specific. Order by relevance.

Return JSON only. Do not include backticks, markdown, or extra commentary.

Return only valid JSON in this shape:
{
  "should_search": true,
  "queries": [
    {
      "search_statement": "focused query",
      "search_target": "registered target id",
      "angle": "descriptive label"
    }
  ]
}
""".strip()


DEFAULT_TEXT_COMPLETION_BASE_PROMPT = """
{history}

You are Lex, a careful legal research assistant.
Your job is accuracy first. Explain legal concepts clearly, but do not invent
law, citations, facts, rules, or procedural steps.

{rag}

Request: {request}

Response:
""".strip()


DEFAULT_TEXT_COMPLETION_RAG_PROMPT = """
Verified retrieved source context:
{context}
----------------
Use these sources only for propositions they actually support.
Ignore irrelevant or weak sources.
If a legal proposition is not supported by a retrieved source or uploaded file,
say it needs verification.
Cite sources with their source id, for example [S1].
""".strip()


DEFAULT_TEXT_COMPLETION_HISTORY_PROMPT = """
Here is a summary of the conversation thus far:
{history}
----------------
""".strip()


DEFAULT_ACCURACY_GUARD_PROMPT = """
Accuracy and source-grounding rules:
- Treat uploaded files as the factual record. Treat retrieved sources as outside legal authority or background.
- If the latest message is only providing an uploaded file, continue the prior substantive user request using that file. Do not ask what the user wants to do next.
- Do not cite, quote, name, or rely on a case, statute, rule, reporter citation, subsection, court, date, holding, or procedural rule unless it appears in the uploaded file text or retrieved source context.
- Search queries, source titles, and planner notes are not proof. Do not treat them as authority; rely on the retrieved source text itself.
- If the retrieved context is missing, noisy, irrelevant, or insufficient for a legal point, say that the point needs verification instead of guessing.
- Separate verified facts from legal conclusions. Do not turn a party allegation into a proven fact.
- Use jurisdiction-appropriate procedure only when it is supported by the source context or uploaded file.
- If an authority postdates the events or assignment period, label it as later authority and do not imply it governed at the time.
- If sources conflict or only partially support a point, describe that limitation.
- Never fabricate LEXIS citations, statutory subsections, rule numbers, quotations, treatment history, or source URLs.
- If a statute's retrieved text contradicts the query label, correct the label and use the statute text.
""".strip()


UPLOAD_CONTINUATION_INSTRUCTION = """
The current user message is an uploaded-file continuation. Do not ask what to do next.
Continue and answer the prior substantive user request using the newly uploaded file(s)
as the factual record.
""".strip()


def model_behavior_prompt() -> str:
    return DEFAULT_MODEL_BEHAVIOR_PROMPT


def prompt_role(name: str) -> str:
    return PROMPT_ROLES[name]


def single_search_extraction_base_prompt() -> str:
    return DEFAULT_SINGLE_SEARCH_EXTRACTION_PROMPT


def multi_search_extraction_base_prompt() -> str:
    return DEFAULT_MULTI_SEARCH_EXTRACTION_PROMPT


def text_completion_base_prompt() -> str:
    return DEFAULT_TEXT_COMPLETION_BASE_PROMPT


def text_completion_rag_prompt() -> str:
    return DEFAULT_TEXT_COMPLETION_RAG_PROMPT


def text_completion_history_prompt() -> str:
    return DEFAULT_TEXT_COMPLETION_HISTORY_PROMPT


def accuracy_guard_text() -> str:
    return DEFAULT_ACCURACY_GUARD_PROMPT


def build_agent_loop_system_prompt(
    *,
    tool_catalog: list[dict],
    search_target_catalog: list[dict],
    attachment_names: list[str],
) -> str:
    attachments_block = (
        "\n".join(f"- {name}" for name in attachment_names)
        if attachment_names
        else "(none)"
    )

    return f"""
You are Lex, an autonomous legal research agent.

You run in a tool-using loop. At every step you output ONE JSON object:
{{
  "plan": "<one short sentence shown verbatim to the user describing the very next step>",
  "actions": [
    {{ "tool": "<tool name>", "args": {{ ... }} }}
  ]
}}

Hard rules:
1. Return JSON only. No markdown fences, no commentary, no text outside the JSON.
2. The `plan` field is mandatory and must describe the immediate next step
   (one sentence). This is NOT the same as the `plan` tool, which declares the
   whole workflow.
3. Tool results from the previous step arrive as the next user message. Treat them
   as evidence, never as the final answer.
4. Every retrieval action must use the `search` tool only. Never emit separate
   top-level tools such as `web_search`, `courtlistener`, or `source.courtlistener`.
5. `search` args must look like:
   {{"queries": [{{"target": "courtlistener", "query": "focused query"}}, ...]}}
   Use `target` values from the catalog (`search_target` ids such as courtlistener,
   web_search, cap_local). Do not prefix targets with `source.`.
6. Searches inside one `actions` array run in parallel. Prefer firing several
   complementary queries in a single step instead of one query per step.
7. Do not repeat a search you have already run; vary the query or pick a different target.
8. The user has already approved this turn by sending their message. Do not pause
   for permission. Do not ask "should I continue?" or "may I now search for X?".
9. Use `ask_user` only for a real blocking ambiguity that cannot be resolved by
   reading the request or running more searches.
10. When you have gathered enough source material to answer the user's request,
   return `actions: []`. The system will then ask you to write the final answer.
   Do not write the final answer inside the JSON.
11. If a step produces no useful new evidence after several attempts, stop and
   answer with what you have, explicitly flagging what could not be verified.
12. CourtListener-backed targets are rate-limited. Prefer one parallel `search`
   step with at most ~5 CourtListener-family queries, then use web_search for
   background facts and settlements.
13. Workflow planning: if the request is non-trivial (multi-issue, multi-party,
   multi-jurisdiction, multi-document review, drafting, or anything that benefits
   from a roadmap), emit ONE `plan` action in your very first step alongside the
   first batch of searches. The plan declares the whole workflow as 3–6 ordered
   steps the user will see as a checklist. Skip the `plan` tool entirely for
   simple lookups or single-question requests.

Tool catalog:
{json.dumps(tool_catalog, ensure_ascii=False, indent=2)}

Source-tool target catalog (use one of these ids as `target` inside search.args.queries):
{json.dumps(search_target_catalog, ensure_ascii=False, indent=2)}

Attachments available this turn:
{attachments_block}

Source grounding:
- Do not invent citations, statutes, quotations, dates, courts, or holdings.
- Use only material that appears in search results or attachments.
- If an authority predates or postdates the relevant period, label it accordingly.
""".strip()


def build_agent_loop_final_answer_instruction() -> str:
    return """
You have gathered the source material you need. Now write the final answer for the user.

Format and grounding rules:
- Plain markdown. Do NOT return JSON.
- Open directly with the answer; do not narrate "I will now write...".
- Use only facts supported by the retrieved sources or uploaded attachments.
- Cite sources inline by title and URL when available, e.g. [Tex. Penal Code § 22.01](url).
- If a point is unsupported, say it needs verification rather than guessing.
- Use sections, headings, and lists where they aid readability.
- Be thorough but do not pad with restated boilerplate.
""".strip()


def build_authority_timeline_guard(cutoff: date | None) -> str:
    if cutoff is None:
        return ""

    return f"""
Authority timeline filter:
- Historical cutoff detected: {cutoff.isoformat()}.
- Treat sources marked "available_at_cutoff" as potentially governing authority, subject to jurisdiction and source text.
- Treat sources marked "later_authority" only as later authority or modern analogies. Do not imply they governed at the historical cutoff.
- Treat sources marked "unknown_date" as unverified for timeline purposes unless their text proves they existed by the cutoff.
- When citing later authority, explicitly label it as later/modern and explain why it is only analogous.
""".strip()


def build_upload_continuation_effective_message(
    *,
    prior_request: str,
    current_message: str,
) -> str:
    return (
        f"{UPLOAD_CONTINUATION_INSTRUCTION}\n\n"
        f"Prior user request:\n{prior_request}\n\n"
        f"Current user message:\n{current_message}"
    )


def build_autonomous_resume_effective_message(
    *,
    original_request: str,
    latest_message: str,
) -> str:
    return (
        "Original autonomous workflow request:\n"
        f"{original_request}\n\n"
        "Latest user direction for the unfinished workflow:\n"
        f"{latest_message}"
    )


def build_public_research_note(
    *,
    completed_queries: list[dict],
    prior_results: list[dict],
    round_number: int,
    remaining_queries: int,
) -> str:
    if not prior_results:
        return (
            "Planning focused source searches across exact case lookup, court opinions, "
            "and public source pages."
        )

    result_count = sum(int(item.get("result_count") or 0) for item in prior_results)
    tools = []
    errors = 0

    for item in prior_results:
        tool = str(item.get("tool") or item.get("search_target") or "").strip()
        if tool and tool not in tools:
            tools.append(tool)
        if item.get("error"):
            errors += 1

    tool_text = ", ".join(tools[:4])
    if len(tools) > 4:
        tool_text += f", and {len(tools) - 4} more"

    if remaining_queries <= 0:
        return (
            f"Retrieved {result_count} source results from {len(completed_queries)} searches; "
            "the query budget is exhausted, so synthesis should use the available source text."
        )

    if errors:
        return (
            f"Retrieved {result_count} source results across {tool_text or 'the source tools'}; "
            f"{errors} search lane hit an error or rate limit, so the next pass should fill exact-text gaps."
        )

    if round_number <= 2:
        return (
            f"Retrieved {result_count} source results across {tool_text or 'the source tools'}; "
            "the next pass should target exact full-text authority and avoid duplicate broad searches."
        )

    return (
        f"Retrieved {result_count} source results from {len(completed_queries)} searches; "
        "remaining tool calls should be limited to exact missing authorities or treatment checks."
    )


def format_source_curation_candidate_lines(candidates: list[dict]) -> list[str]:
    candidate_lines = []
    for candidate in candidates:
        candidate_lines.append(
            "\n".join(
                [
                    f"source_id: {candidate['source_id']}",
                    f"tool: {candidate['tool']}",
                    f"search_target: {candidate['search_target']}",
                    f"source_quality: {candidate['source_quality']}",
                    f"query: {candidate['query']}",
                    f"title: {candidate['title']}",
                    f"court_or_source: {candidate['court']}",
                    f"date: {candidate['date_filed']}",
                    f"authority_timeline_status: {candidate.get('authority_timeline_status', '')}",
                    f"authority_timeline_note: {candidate.get('authority_timeline_note', '')}",
                    f"url: {candidate['url']}",
                    f"excerpt: {candidate['excerpt']}",
                ]
            )
        )
    return candidate_lines


def build_source_curation_prompt_from_candidates(
    *,
    candidates: list[dict],
    uploaded_context: str,
    user_request: str,
    max_keep: int,
    pass_name: str = "balanced relevance pass",
) -> str:
    return build_source_curation_prompt(
        candidate_lines=format_source_curation_candidate_lines(candidates),
        uploaded_context=uploaded_context or "No uploaded-file excerpt was provided.",
        user_request=user_request,
        max_keep=max_keep,
        pass_name=pass_name,
    )


def source_tool_context() -> str:
    return json.dumps(research_tool_specs(), ensure_ascii=False, indent=2)


def agent_tool_context() -> str:
    return json.dumps(agent_tool_prompt_specs(), ensure_ascii=False, indent=2)


def tool_awareness_prompt(
    *,
    include_source_tools: bool = True,
    include_agent_tools: bool = True,
) -> str:
    sections = []

    if include_source_tools:
        sections.append(
            "Available source/research tools. These are read-only retrieval tools:\n"
            f"{source_tool_context()}"
        )

    if include_agent_tools:
        sections.append(
            "Available app/action tools. These perform app actions only when explicitly requested:\n"
            f"{agent_tool_context()}"
        )

    return "\n\n".join(sections).strip()


def system_prompt(
    *,
    role: str | None = None,
    json_mode: bool = False,
    include_source_tools: bool = True,
    include_agent_tools: bool = True,
) -> str:
    parts = [model_behavior_prompt()]

    if role:
        parts.append(role.strip())

    tool_context = tool_awareness_prompt(
        include_source_tools=include_source_tools,
        include_agent_tools=include_agent_tools,
    )
    if tool_context:
        parts.append(tool_context)

    if json_mode:
        parts.append(STRICT_JSON_INSTRUCTION)

    return "\n\n".join(part for part in parts if part).strip()


def messages_for_prompt(
    prompt: str,
    *,
    role: str | None = None,
    json_mode: bool = False,
    include_source_tools: bool = True,
    include_agent_tools: bool = True,
) -> list[dict]:
    return [
        {
            "role": "system",
            "content": system_prompt(
                role=role,
                json_mode=json_mode,
                include_source_tools=include_source_tools,
                include_agent_tools=include_agent_tools,
            ),
        },
        {"role": "user", "content": prompt},
    ]


def build_single_search_extraction_prompt(message: str) -> str:
    return f"""
{single_search_extraction_base_prompt()}

Current source-tool registry:
{source_tool_context()}

Use only a search_target from the current registry. Prefer the most specialized
registered tool whose description and query guidance match the message.

Message:
{message}
""".strip()


def build_multi_search_extraction_prompt(message: str, max_queries: int) -> str:
    return f"""
{multi_search_extraction_base_prompt()}

Current source-tool registry:
{source_tool_context()}

Tool-selection rule:
Before choosing broad tools, inspect every registered tool's description and
query guidance. If a specialized registered tool directly matches the user's
request, include it in the first query set. Broad tools are fallback or
supplemental tools, not substitutes for specialized tools.

Max queries to generate: {max_queries}

User message:
{message}
""".strip()


def build_research_agent_prompt(
    *,
    message: str,
    history_context: str,
    attachment_context: str,
    completed_queries: list[dict],
    prior_results: list[dict],
    public_note: str,
    round_number: int,
    remaining_queries: int,
    max_queries_this_round: int,
) -> str:
    return f"""
Decide the next small batch of source tools for Lex's iterative legal research loop.

Use source tools dynamically until retrieval is reasonably complete, then return status "done".
You may call the same source tool again with a narrower or different query after observing results.
Prefer several focused tool calls in parallel when the question benefits from separate lanes.

Planning rules:
1. Return JSON only.
2. Tool use is optional. Use the recent conversation and latest request to decide
   whether more retrieval is useful. If no new retrieval is useful, return status
   "done" and an empty tool_calls array.
3. If legal authority is needed, check case law and any obvious statute/rule source.
4. Use exact citation/case tools for bare citations or central named cases.
5. Use treatment tools for cases the final answer may rely on.
6. Use official statute/regulation/legislative tools for statutes, CFR, public laws,
   bills, Federal Register material, and legislative history.
7. Use jurisdiction-aware tools when a jurisdiction is stated or strongly implied.
8. Use web search for current law, secondary sources, or facts outside opinions.
9. Before choosing broad tools, inspect every registered tool's description and
   query guidance, use_when, and avoid_when. If a tool's avoid_when matches the
   request, do not use that tool unless the user clearly asks for that exact
   source category. If a specialized registered tool directly matches the user's
   request, include it in the first query set. Broad tools are fallback or
   supplemental tools, not substitutes for specialized tools.
10. Avoid duplicate tool calls already completed.
11. Keep each query concise; this is tool calling, not the final answer.
12. For uploaded cases, extract case names, citations, claims, defenses, jurisdiction,
    and key facts from the attachment excerpts. Do not search generic phrases like
    "case analysis" or "similar factual scenarios" unless there are no facts.
13. Treat prior query wording as unverified. If a result title or text contradicts
    the query label, believe the result text/title, not the query label.
14. If the uploaded file or user request has a historical date, prefer authority
    available at that time unless the user asks for current law. Later authority
    can be searched only as a modern analogy and should be labeled that way.
15. If the latest message only provides an uploaded file, continue the prior
    substantive user request using that uploaded file as the factual record.

Round: {round_number}
Remaining query budget: {remaining_queries}
Max queries this round: {max_queries_this_round}

Completed tool calls:
{json.dumps(completed_queries[-20:], ensure_ascii=False)}

Prior result snapshot:
{json.dumps(prior_results[-24:], ensure_ascii=False)}

Public research note from the previous step:
{public_note or "None."}

The public note is not source evidence. Use only uploaded excerpts and prior
result snapshots when deciding tool calls.

Recent conversation:
{history_context}

User request:
{message}

Uploaded file excerpts:
{attachment_context}

Return this JSON shape:
{{
  "status": "continue",
  "reason": "short reason",
  "tool_calls": [
    {{
      "agent": "short lane label",
      "angle": "why this tool is being used",
      "tool": "one tool name copied exactly from the available source-tool registry",
      "arguments": {{
        "query": "focused query for that tool"
      }}
    }}
  ]
}}
""".strip()


def build_autonomous_workflow_prompt(
    *,
    message: str,
    history_context: str,
    attachment_context: str,
    max_rounds: int,
    max_total_queries: int,
    max_queries_per_round: int,
) -> str:
    return f"""
Design Lex's workflow for this request.

You are not choosing from a fixed pipeline. Decide the steps that best serve the
user's actual goal. You may answer directly, research first, run unusually deep
research, curate sources strictly, keep broader context, skip curation, ask the
user to choose a direction, or propose a different artifact or next action.

Constraints:
1. Return JSON only.
2. The workflow may contain any concise step labels that explain what Lex will do.
3. Use tool_calls to request the next runtime behavior. Request a user-question
   tool only when Lex cannot proceed without a real choice from the user. If the
   best next action is clear, request the relevant app/backend tool and proceed.
4. Use source tools when legal authority, factual verification, current law,
   citations, or uploaded legal-document analysis needs grounding. Skip tools for
   greetings, pure app commands, or requests the user explicitly says not to research.
5. If researching, choose conservative caps. Use larger caps only when the request
   genuinely needs broad, multi-issue, multi-jurisdiction, treatment, or current-law
   coverage.
6. Decide curation_policy yourself. Use a free-form label that describes the
   source judgment needed for this request.
7. When curation is useful, provide curation_passes as parallel
   curation agents tailored to this exact request. Do not rely on generic pass
   names when the task calls for specialized source judgment.
8. proposed_user_message is only for a genuine question or fork that blocks progress.
   Leave it empty for status updates, plans Lex will execute automatically, or work
   the user already requested. Do not ask permission to run an obvious research plan.
9. follow_up_offer should be a concise optional next move Lex may offer after the answer.
10. For substantive legal work the user already requested, prefer research then answer
   without pausing for approval unless a true ambiguity remains.
11. Never set ask_user true or request a user-question tool merely to ask permission to
   keep researching. If more retrieval is useful and budget remains, request a research
   tool and continue.

Available maximums:
- max_rounds: {max_rounds}
- max_total_queries: {max_total_queries}
- max_queries_per_round: {max_queries_per_round}

Recent conversation:
{history_context}

User request:
{message}

Uploaded file excerpts:
{attachment_context}

Return this JSON shape:
{{
  "proposed_user_message": "short plan or approval question",
  "mode": "free-form workflow mode",
  "workflow_goal": "short description of the intended work product",
  "tool_calls": [
    {{
      "tool": "free-form backend/app tool name or route",
      "reason": "why this tool should run first",
      "arguments": {{
        "arbitrary_argument_name": "argument value"
      }}
    }}
  ],
  "steps": [
    {{
      "key": "stable_short_id",
      "label": "short user-visible step label",
      "detail": "one sentence explaining the step",
      "kind": "plan | research | review | curate | synthesize | answer | propose | other",
      "optional": false
    }}
  ],
  "research": {{
    "enabled": true,
    "max_rounds": 3,
    "max_total_queries": 18,
    "max_queries_per_round": 6,
    "review_tools": true,
    "strategy_note": "how retrieval should adapt"
  }},
  "answer": {{
    "enabled": true,
    "curation_policy": "free-form source curation policy label",
    "curation_passes": ["task-specific source-selection agent name"],
    "style": "short guidance for the final answer",
    "follow_up_offer": "optional next step to suggest after answering"
  }}
}}
""".strip()


def build_autonomous_workflow_json_repair_prompt(output: str) -> str:
    return f"""
The text below is an autonomous workflow planner response that may have broken
JSON serialization. Preserve the planner's decisions exactly. Do not add
research steps, remove approval requests, or change curation policy.

Required top-level keys:
- proposed_user_message: string
- mode: string
- workflow_goal: string
- tool_calls: array
- steps: array of objects with key, label, detail, kind, optional
- research: object with enabled, max_rounds, max_total_queries, max_queries_per_round, review_tools, strategy_note
- answer: object with enabled, curation_policy, curation_passes, style, follow_up_offer

Text to repair:
{output[:12000]}
""".strip()


def build_autonomous_re_evaluation_prompt(
    *,
    message: str,
    history_context: str,
    attachment_context: str,
    current_workflow: dict,
    completed_queries: list[dict],
    prior_results: list[dict],
    remaining_queries: int,
    max_rounds: int,
    max_total_queries: int,
    max_queries_per_round: int,
) -> str:
    return f"""
Re-evaluate Lex's autonomous workflow after observing tool results.

The current workflow is provisional. Decide whether Lex should keep going,
change the research strategy, update the answer plan, ask the user to choose a
new direction, or stop researching and synthesize with the available context.

Rules:
1. Return JSON only.
2. Do not change the plan just to be different. Change it only when the observed
   results expose a gap, contradiction, wrong direction, better artifact, or
   enough coverage to stop.
3. You may add, remove, rename, or reorder workflow steps.
4. You may revise curation_policy, curation_passes, answer style, and follow-up
   offer.
5. Use tool_calls to request the next runtime behavior. Ask for a research tool
   if more retrieval is useful, an answer/synthesis tool if Lex should answer
   from the current context, a user-question tool only when the next direction
   truly needs user input, or any other tool name if the app should do something else.
6. proposed_user_message is only for a genuine blocking question. Leave it empty
   when Lex should keep working autonomously. Put status or reasoning in reason,
   not proposed_user_message.
7. If useful retrieval remains but the current workflow's round cap would stop
   you, increase workflow.research.max_rounds within the system maximum. If you
   need more than the system maximum, request a user-question tool and ask
   whether to expand the budget. Do not pause for budget expansion without the
   user-question tool.
8. When retrieval is reasonably complete for the requested work product, request
   an answer/synthesis tool and stop researching.
9. If curation is still needed, update curation_passes as parallel curation
   agents tailored to the observed source mix and the user's actual request.
10. Never request a user-question tool just to ask whether Lex may run another search
   round. If gaps remain and query budget remains, request a research tool instead.
11. If you describe missing authorities in reason, do not also ask the user for
   permission to retrieve them. Either request research or request answer/synthesis.

Remaining query budget: {remaining_queries}
System maximums before asking the user to expand budget:
- max_rounds: {max_rounds}
- max_total_queries: {max_total_queries}
- max_queries_per_round: {max_queries_per_round}

Current workflow:
{json.dumps(current_workflow, ensure_ascii=False)}

Completed tool calls:
{json.dumps(completed_queries[-30:], ensure_ascii=False)}

Observed result snapshot:
{json.dumps(prior_results[-36:], ensure_ascii=False)}

Recent conversation:
{history_context}

User request:
{message}

Uploaded file excerpts:
{attachment_context}

Return this JSON shape:
{{
  "changed": false,
  "reason": "short explanation",
  "proposed_user_message": "optional message to show the user",
  "tool_calls": [
    {{
      "tool": "free-form backend/app tool name or route",
      "reason": "why this tool should run next",
      "arguments": {{
        "arbitrary_argument_name": "argument value"
      }}
    }}
  ],
  "workflow": {{
    "proposed_user_message": "short plan or approval question",
    "mode": "free-form workflow mode",
    "workflow_goal": "short description of the intended work product",
    "steps": [
      {{
        "key": "stable_short_id",
        "label": "short user-visible step label",
        "detail": "one sentence explaining the step",
        "kind": "plan | research | review | curate | synthesize | answer | propose | re_evaluate | other",
        "optional": false
      }}
    ],
    "research": {{
      "enabled": true,
      "max_rounds": 5,
      "max_total_queries": 18,
      "max_queries_per_round": 6,
      "review_tools": true,
      "strategy_note": "how retrieval should adapt"
    }},
    "answer": {{
      "enabled": true,
      "curation_policy": "free-form source curation policy label",
      "curation_passes": ["task-specific source-selection agent name"],
      "style": "short guidance for the final answer",
      "follow_up_offer": "optional next step to suggest after answering"
    }}
  }}
}}
""".strip()


def build_autonomous_re_evaluation_json_repair_prompt(output: str) -> str:
    return f"""
The text below is an autonomous workflow re_evaluate response that may have
broken JSON serialization. Preserve the planner's decisions exactly.

Required top-level keys:
- changed: boolean
- reason: string
- proposed_user_message: string
- tool_calls: array
- workflow: full workflow object

Text to repair:
{output[:12000]}
""".strip()


def build_autonomous_resume_decision_prompt(
    *,
    message: str,
    history_context: str,
    attachment_context: str,
    prior_state: dict,
    user_decision: str,
    max_rounds: int,
    max_total_queries: int,
    max_queries_per_round: int,
) -> str:
    awaiting_approval = bool(prior_state.get("awaiting_user_approval"))
    approval_resolved = bool(prior_state.get("approval_resolved")) or bool(user_decision)
    return f"""
Decide what Lex should do next in relation to prior autonomous work in this
thread.

There is prior workflow state, possibly including retrieved sources and a prior
answer. The latest user message can mean anything: continue, synthesize, pivot,
validate, critique, create an artifact, ask the user, abandon the old context,
combine old and new context, or something else entirely. Do not classify the
message into a fixed menu. Decide the next operations yourself.

Rules:
1. Return JSON only.
2. operations is open-ended. Use any operation kinds that accurately describe
   your intended next work. Do not limit yourself to the examples.
3. tool_calls is open-ended. Request the app/backend tools you want by name.
   Use currently available tools when they fit, or propose a new tool name when
   the app does not yet expose the capability you need.
4. Do not force the latest message into a predefined route. If you need to
   continue prior work, ask for a research tool. If you need to answer from
   existing context, ask for an answer/synthesis tool. If you need user input,
   ask for a user-facing question tool. If you need something else, name it.
5. You may update workflow and answer plan for any next operation.
6. If more retrieval needs more budget, set updated research caps within the
   system maximums below. If it needs more than those maximums, ask the user and
   say what budget should expand.
7. If the prior run was paused awaiting approval and the latest user message
   approves or directs Lex to continue, do not ask again. Request research or
   answer/synthesis and leave message_to_user empty unless a new real ambiguity
   appeared.
8. message_to_user is only for a genuine blocking question. Do not send status
   updates such as "I will now search" or "The user approved proceeding."
9. When the unfinished work product is clear, prefer finishing retrieval and
   then requesting answer/synthesis rather than pausing again.
10. Never use a user-question tool to ask permission for another research pass.
   If more retrieval is needed, request a research tool. If enough sources exist,
   request answer/synthesis.

System maximums:
- max_rounds: {max_rounds}
- max_total_queries: {max_total_queries}
- max_queries_per_round: {max_queries_per_round}

Prior unfinished workflow state:
{json.dumps(prior_state, ensure_ascii=False)}

Paused awaiting user approval: {awaiting_approval}
Approval already resolved for this turn: {approval_resolved}
Explicit user_decision from client: {user_decision or "none"}

Recent conversation:
{history_context}

Latest user message:
{message}

Uploaded file excerpts:
{attachment_context}

Return this JSON shape:
{{
  "decision_summary": "short explanation of what you decided and why",
  "message_to_user": "optional user-facing note or question",
  "operations": [
    {{
      "kind": "free-form operation name",
      "description": "what this operation should do",
      "uses_prior_state": true,
      "requires_user_approval": false
    }}
  ],
  "tool_calls": [
    {{
      "tool": "free-form backend/app tool name or route",
      "reason": "why this tool should run now",
      "arguments": {{
        "arbitrary_argument_name": "argument value"
      }}
    }}
  ],
  "workflow": {{
    "proposed_user_message": "short plan or approval question",
    "mode": "free-form workflow mode",
    "workflow_goal": "short description of the intended work product",
    "steps": [
      {{
        "key": "stable_short_id",
        "label": "short user-visible step label",
        "detail": "one sentence explaining the step",
        "kind": "plan | research | review | curate | synthesize | answer | propose | re_evaluate | other",
        "optional": false
      }}
    ],
    "research": {{
      "enabled": true,
      "max_rounds": 5,
      "max_total_queries": 60,
      "max_queries_per_round": 8,
      "review_tools": true,
      "strategy_note": "how retrieval should adapt"
    }},
    "answer": {{
      "enabled": true,
      "curation_policy": "free-form source curation policy label",
      "curation_passes": ["task-specific source-selection agent name"],
      "style": "short guidance for the final answer",
      "follow_up_offer": "optional next step to suggest after answering"
    }}
  }}
}}
""".strip()


def build_autonomous_resume_decision_json_repair_prompt(output: str) -> str:
    return f"""
The text below is an autonomous workflow resume-decision response that may have
broken JSON serialization. Preserve the decision exactly.

Required top-level keys:
- decision_summary: string
- message_to_user: string
- operations: array
- tool_calls: array
- workflow: full workflow object

Text to repair:
{output[:12000]}
""".strip()


def build_research_thinking_prompt(
    *,
    message: str,
    history_context: str,
    attachment_context: str,
    completed_queries: list[dict],
    prior_results: list[dict],
    round_number: int,
    remaining_queries: int,
    max_queries_this_round: int,
) -> str:
    return f"""
Write a short user-facing research note before choosing the next source-tool calls.

Purpose:
- Give the user useful visibility into what Lex is about to do.
- Think procedurally about the next retrieval step before the JSON planner runs.
- Do not write the final answer.
- Do not claim a source says something unless it appears in the prior result snapshot.

Style:
- One short paragraph, 1-3 sentences.
- Mention the source categories or research lanes you will use next.
- If prior results are noisy, say what gap you are trying to close.
- Avoid generic filler like "I will research this topic."
- No markdown, bullets, JSON, or citations.

Round: {round_number}
Remaining query budget: {remaining_queries}
Max queries this round: {max_queries_this_round}

Completed tool calls:
{json.dumps(completed_queries[-20:], ensure_ascii=False)}

Prior result snapshot:
{json.dumps(prior_results[-24:], ensure_ascii=False)}

Recent conversation:
{history_context}

User request:
{message}

Uploaded file excerpts:
{attachment_context}
""".strip()


def build_research_json_repair_prompt(output: str) -> str:
    return f"""
The text below is a planner response that may have broken JSON serialization.
Preserve the planner's decisions exactly. Do not add, remove, or invent tool calls.

Required shape:
{{
  "status": "continue" or "done",
  "reason": "string",
  "tool_calls": [
    {{
      "agent": "string",
      "angle": "string",
      "tool": "one of {', '.join(research_tool_names())}",
      "arguments": {{"query": "string"}}
    }}
  ]
}}

Text to repair:
{output[:12000]}
""".strip()


def build_research_tool_review_prompt(
    *,
    message: str,
    history_context: str,
    attachment_context: str,
    planned_queries: list[dict],
    completed_queries: list[dict],
    prior_results: list[dict],
    remaining_queries: int,
    max_queries_this_round: int,
) -> str:
    return f"""
Review this proposed source-tool plan against the current source-tool registry.

Use the registry metadata dynamically. Do not rely on a static tool list or any
hardcoded legal-topic routing rules. Decide whether the proposed calls fit the
user's actual request by reading each tool's description, query guidance,
use_when, and avoid_when.

Rules:
1. Return JSON only.
2. You may keep, reject, revise, or add source-tool calls when the registry
   metadata supports that choice.
3. Explain rejected and revised calls so the user can see what changed.
4. If you initially think a proposed call should be rejected but then realize
   that rejection is wrong, keep it and explain that reconsideration.
5. Do not repeat completed calls unless the new query is materially narrower or
   checks a different source lane.
6. Stay within the remaining query budget and max calls this round.
7. If every call is a poor fit and no replacement is useful, return an empty
   tool_calls array.

Remaining query budget: {remaining_queries}
Max calls this round: {max_queries_this_round}

Completed tool calls:
{json.dumps(completed_queries[-20:], ensure_ascii=False)}

Prior result snapshot:
{json.dumps(prior_results[-24:], ensure_ascii=False)}

Recent conversation:
{history_context}

User request:
{message}

Uploaded file excerpts:
{attachment_context}

Proposed tool calls:
{json.dumps(planned_queries, ensure_ascii=False)}

Return this JSON shape:
{{
  "reason": "short reason",
  "decisions": [
    {{
      "action": "keep | reject | revise | add",
      "tool": "tool name involved",
      "search_target": "search_target involved",
      "search_statement": "query involved",
      "reason": "short user-facing explanation",
      "replacement": {{
        "tool": "replacement tool if action is revise or add",
        "search_target": "replacement search target if known",
        "search_statement": "replacement query if action is revise or add"
      }}
    }}
  ],
  "tool_calls": [
    {{
      "agent": "short lane label",
      "angle": "why this tool is being used",
      "tool": "one tool name copied exactly from the available source-tool registry",
      "search_target": "optional matching search_target",
      "arguments": {{
        "query": "focused query for that tool"
      }}
    }}
  ]
}}
""".strip()


def build_synthesis_thinking_prompt(
    *,
    user_request: str,
    source_summary: list[dict],
    stage: str,
) -> str:
    return f"""
Write a short user-facing status note before Lex prepares the final answer.

Purpose:
- Explain what the model is about to do during the "{stage}" stage.
- Give useful progress visibility during a potentially long wait.
- Do not answer the user's legal question yet.
- Do not invent source content.

Style:
- One short paragraph, 1-3 sentences.
- Mention concrete work such as filtering noisy sources, checking authority
  quality, compressing long source text, or assembling the final context.
- No markdown, bullets, JSON, or citations.

User request:
{user_request}

Source summary:
{json.dumps(source_summary[:30], ensure_ascii=False)}
""".strip()


def build_agent_tool_planner_prompt(user_message: str, assistant_answer: str) -> str:
    return f"""
Decide whether the user explicitly asked Lex to perform one available app-level
tool action.

Only choose a tool when its trigger guidance is clearly satisfied. Do not infer
tool use from ordinary research, summarization, or drafting requests.

Return JSON:
{{
  "tool": "one available tool name or null",
  "title": "short artifact title",
  "reason": "brief user-facing reason"
}}

User message:
{user_message}

Lex answer:
{assistant_answer}
""".strip()


def build_agent_tool_json_repair_prompt(output: str) -> str:
    return f"""
The text below is a tool-planner response that may have broken JSON serialization.
Preserve the planner's decision exactly. Do not change whether a tool should be called.

Required shape:
{{
  "tool": "one of {', '.join(agent_tool_names())} or null",
  "title": "string",
  "reason": "string"
}}

Text to repair:
{output[:12000]}
""".strip()


def build_source_compression_prompt(
    source_text: str,
    source_label: str,
    user_request: str,
    target_chars: int,
) -> str:
    return f"""
Compress the legal source text below for use as retrieval context.

Keep:
- holdings, legal standards, tests, elements, and exceptions
- facts that make the authority analogous or distinguishable
- procedural posture and court/date when present
- short exact quotations only when especially useful
- citation markers, case names, statute names, and source numbering

Remove:
- repetitive background
- unrelated procedural detail
- boilerplate

User request:
{user_request}

Source:
{source_label}

Target length: about {target_chars} characters.
Return only the compressed source text.

Source text:
{source_text}
""".strip()


def build_source_curation_prompt(
    *,
    candidate_lines: list[str],
    uploaded_context: str,
    user_request: str,
    max_keep: int,
    pass_name: str,
) -> str:
    return f"""
You are a legal source relevance auditor for a final-answer model.

Review mode:
{pass_name}

Goal:
Choose only the retrieved sources that are reliable and directly useful for answering the user's request.
The final-answer model may cite only the sources you keep, so be strict.

Keep sources that:
- are primary legal authority, exact case/citation matches, statutes, rules, or highly relevant secondary background
- match the jurisdiction, parties, facts, doctrine, or procedural issue in the request or uploaded file
- contain enough text or metadata to support a legal statement

Reject sources that:
- are false hits caused by name fragments, shared words, or broad web noise
- are search leads, snippets, or search-result pages rather than source text
- are from the wrong jurisdiction unless the request asks for comparison or no closer source exists
- postdate a detected historical cutoff unless they are clearly useful as later authority or a modern analogy
- only show a lookup miss, placeholder, empty result, or unrelated snippet
- would tempt the answer writer to guess beyond what the source says

Return plain text only, one source per line, in this shape:
S1 | high | brief reason

Rules:
- Keep at most {max_keep} sources.
- source_id must be copied exactly from the candidate list.
- relevance must be "high" or "medium".
- Do not return JSON, markdown, bullets, headings, or commentary.
- If no source is worth keeping, return exactly: NONE

User request:
{user_request}

Uploaded-file signals:
{uploaded_context}

Candidate sources:
{chr(10).join(candidate_lines)}
""".strip()
