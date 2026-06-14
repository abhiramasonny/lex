"""Dynamic registry for app-level agent tools."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from functools import lru_cache

from .base import AgentTool, AgentToolSpec

_IGNORED_MODULES = {"base", "registry", "research"}


def _discover_agent_tools() -> dict[str, type[AgentTool]]:
    package = importlib.import_module(__package__ or "lex.tools")
    discovered: dict[str, type[AgentTool]] = {}

    for module_info in pkgutil.iter_modules(package.__path__):
        if module_info.ispkg or module_info.name in _IGNORED_MODULES:
            continue

        module = importlib.import_module(f"{package.__name__}.{module_info.name}")
        for _, candidate in inspect.getmembers(module, inspect.isclass):
            if candidate is AgentTool or not issubclass(candidate, AgentTool):
                continue
            if candidate.__module__ != module.__name__:
                continue

            if candidate.tool_name in discovered:
                raise RuntimeError(f"Duplicate agent tool name: {candidate.tool_name}")
            discovered[candidate.tool_name] = candidate

    return dict(sorted(discovered.items(), key=lambda item: (item[1].priority, item[0])))


@lru_cache(maxsize=1)
def agent_tool_handlers() -> dict[str, type[AgentTool]]:
    return _discover_agent_tools()


@lru_cache(maxsize=1)
def agent_tool_specs() -> dict[str, AgentToolSpec]:
    return {name: handler.spec() for name, handler in agent_tool_handlers().items()}


def agent_tool_prompt_specs() -> list[dict]:
    return [spec.to_prompt_spec() for spec in agent_tool_specs().values()]


def agent_tool_bootstrap_specs() -> list[dict]:
    return [spec.to_bootstrap_spec() for spec in agent_tool_specs().values()]


def agent_tool_names() -> list[str]:
    return list(agent_tool_handlers().keys())


def get_agent_tool(tool_name: str) -> type[AgentTool] | None:
    return agent_tool_handlers().get(tool_name)


def is_agent_tool(tool_name: str) -> bool:
    return tool_name in agent_tool_handlers()


AGENT_TOOL_HANDLERS = agent_tool_handlers()
AGENT_TOOL_NAMES = list(AGENT_TOOL_HANDLERS.keys())
