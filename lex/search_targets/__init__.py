"""Public source-tool registry API."""

from .base import SearchTarget, SearchTargetSpec
from .registry import (
    SEARCH_TARGET_HANDLERS,
    SEARCH_TARGETS,
    get_search_target,
    get_search_target_spec,
    is_search_target,
    iter_search_target_specs,
    route_search,
    search_target_ids,
    search_target_specs,
    search_target_uses_web_fallback,
)

__all__ = [
    "SEARCH_TARGET_HANDLERS",
    "SEARCH_TARGETS",
    "SearchTarget",
    "SearchTargetSpec",
    "get_search_target",
    "get_search_target_spec",
    "is_search_target",
    "iter_search_target_specs",
    "route_search",
    "search_target_ids",
    "search_target_specs",
    "search_target_uses_web_fallback",
]
