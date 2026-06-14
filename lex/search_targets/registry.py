"""Dynamic discovery and routing for legal source adapters."""

from __future__ import annotations

import importlib
import inspect
import pkgutil
from functools import lru_cache

from .base import SearchTarget, SearchTargetSpec

_IGNORED_MODULES = {"base", "registry"}


def _discover_search_targets() -> dict[str, type[SearchTarget]]:
    package = importlib.import_module(__package__ or "lex.search_targets")
    discovered: dict[str, type[SearchTarget]] = {}

    for module_info in pkgutil.walk_packages(package.__path__, prefix=f"{package.__name__}."):
        leaf_name = module_info.name.rsplit(".", 1)[-1]
        if module_info.ispkg or leaf_name in _IGNORED_MODULES:
            continue

        module = importlib.import_module(module_info.name)
        for _, candidate in inspect.getmembers(module, inspect.isclass):
            if candidate is SearchTarget or not issubclass(candidate, SearchTarget):
                continue
            if candidate.__module__ != module.__name__:
                continue

            target_id = candidate.target_id or leaf_name
            if target_id in discovered:
                raise RuntimeError(f"Duplicate search target id: {target_id}")
            discovered[target_id] = candidate

    return dict(sorted(discovered.items(), key=lambda item: (item[1].priority, item[0])))


@lru_cache(maxsize=1)
def search_target_handlers() -> dict[str, type[SearchTarget]]:
    return _discover_search_targets()


@lru_cache(maxsize=1)
def search_target_specs() -> dict[str, SearchTargetSpec]:
    return {
        target_id: handler.spec(target_id)
        for target_id, handler in search_target_handlers().items()
    }


def iter_search_target_specs() -> list[SearchTargetSpec]:
    return list(search_target_specs().values())


def search_target_ids() -> list[str]:
    return list(search_target_handlers().keys())


def get_search_target(search_target: str) -> type[SearchTarget] | None:
    return search_target_handlers().get(search_target)


def get_search_target_spec(search_target: str) -> SearchTargetSpec | None:
    return search_target_specs().get(search_target)


def is_search_target(search_target: str) -> bool:
    return search_target in search_target_handlers()


def search_target_uses_web_fallback(search_target: str) -> bool:
    handler = get_search_target(search_target)
    return bool(handler and handler.fallback_web_on_error)


def route_search(search_target: str, search_statement: str):
    handler = get_search_target(search_target)
    if handler is None:
        raise Exception("Invalid search target")

    return handler.search(search_statement)


SEARCH_TARGET_HANDLERS = search_target_handlers()
SEARCH_TARGETS = list(SEARCH_TARGET_HANDLERS.keys())
