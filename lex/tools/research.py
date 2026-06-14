"""Research-agent source-tool normalization."""

from lex.search_targets import is_search_target, iter_search_target_specs


def research_tools():
    return iter_search_target_specs()


def tools_by_name():
    indexed = {tool.name: tool for tool in research_tools()}
    for tool in research_tools():
        for alias in tool.aliases:
            indexed[alias] = tool
    return indexed


def tools_by_target():
    return {tool.search_target: tool for tool in research_tools()}


def research_tool_specs() -> list[dict]:
    return [tool.to_prompt_spec() for tool in research_tools()]


def research_tool_bootstrap_specs() -> list[dict]:
    return [tool.to_bootstrap_spec() for tool in research_tools()]


def research_tool_names() -> list[str]:
    return [tool.name for tool in research_tools()]


def search_target_for_tool(tool_name: str) -> str | None:
    normalized = str(tool_name or "").strip()
    by_name = tools_by_name()
    if normalized in by_name:
        return by_name[normalized].search_target
    if is_search_target(normalized):
        return normalized
    return None


def normalize_research_tool_calls(
    payload: dict,
    seen: set[tuple[str, str]],
    remaining_calls: int,
    max_calls_this_round: int,
) -> list[dict]:
    raw_calls = payload.get("tool_calls")
    if raw_calls is None:
        raw_calls = payload.get("queries") or []

    if not isinstance(raw_calls, list):
        return []

    cleaned = []
    limit = min(remaining_calls, max_calls_this_round)

    for item in raw_calls:
        if not isinstance(item, dict):
            continue

        tool_name = str(item.get("tool") or "").strip()
        search_target = search_target_for_tool(tool_name)
        if not search_target:
            search_target = str(item.get("search_target") or "").strip()
            tool = tools_by_target().get(search_target)
            tool_name = tool.name if tool else search_target

        if not is_search_target(search_target):
            continue

        arguments = item.get("arguments") if isinstance(item.get("arguments"), dict) else {}
        search_statement = (
            arguments.get("query")
            or arguments.get("search_statement")
            or item.get("query")
            or item.get("search_statement")
            or ""
        )
        search_statement = str(search_statement).strip()
        if not search_statement:
            continue

        key = (tool_name, search_statement.lower())
        if key in seen:
            continue

        seen.add(key)
        cleaned.append(
            {
                "tool": tool_name,
                "agent": str(item.get("agent") or item.get("angle") or tool_name).strip(),
                "angle": str(item.get("angle") or tool_name).strip(),
                "search_target": search_target,
                "search_statement": search_statement,
            }
        )

        if len(cleaned) >= limit:
            break

    return cleaned
