"""Pure model-driven agent loop.

The agent has zero workflow scaffolding. The model decides every step by
emitting JSON {plan, actions[]}. When it has enough context it returns an
empty actions list and the loop streams the final answer.
"""

from .loop import run_agent_loop
from .tools import (
    execute_search,
    search_target_catalog,
    tool_catalog_for_prompt,
)

__all__ = [
    "execute_search",
    "run_agent_loop",
    "search_target_catalog",
    "tool_catalog_for_prompt",
]
