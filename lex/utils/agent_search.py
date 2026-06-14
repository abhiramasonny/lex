"""Context for faster agent-loop source searches."""

from __future__ import annotations

from contextvars import ContextVar

agent_fast_search: ContextVar[bool] = ContextVar("agent_fast_search", default=False)
