"""Base types for legal source adapters."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


@dataclass(frozen=True)
class SearchTargetSpec:
    """Planner-facing metadata for a search target."""

    name: str
    search_target: str
    display_name: str
    description: str
    query_guidance: str
    use_when: str
    avoid_when: str
    source_quality: str
    priority: int
    aliases: tuple[str, ...] = ()
    fallback_web_on_error: bool = False

    def to_prompt_spec(self) -> dict:
        return {
            "tool": self.name,
            "search_target": self.search_target,
            "display_name": self.display_name,
            "description": self.description,
            "use_when": self.use_when,
            "avoid_when": self.avoid_when,
            "input": {"query": self.query_guidance},
            "source_quality": self.source_quality,
        }

    def to_bootstrap_spec(self) -> dict:
        return {
            "tool": self.name,
            "search_target": self.search_target,
            "display_name": self.display_name,
            "description": self.description,
            "use_when": self.use_when,
            "avoid_when": self.avoid_when,
            "source_quality": self.source_quality,
        }


class SearchTarget:
    """
    Base class for legal source adapters.

    Add a module in lex/search_targets with one SearchTarget subclass to make it
    available to the API, the UI bootstrap payload, and the research agent.
    """

    target_id: ClassVar[str | None] = None
    tool_name: ClassVar[str | None] = None
    display_name: ClassVar[str | None] = None
    description: ClassVar[str] = "Search this legal source."
    query_guidance: ClassVar[str] = "Focused legal-source query."
    use_when: ClassVar[str] = (
        "Use when the request matches this source's description and query guidance."
    )
    avoid_when: ClassVar[str] = "Avoid when another registered source is more specific."
    source_quality: ClassVar[str] = "primary_or_database_source"
    priority: ClassVar[int] = 100
    aliases: ClassVar[tuple[str, ...]] = ()
    fallback_web_on_error: ClassVar[bool] = False

    RESULTS_DATA_FORMAT: ClassVar[dict] = {
        "text": "",  # Full text
        "prompt_text": "",  # Line of text used as part of the RAG prompt to introduce this source.
        "ui_text": "",  # Line of text used as part of the UI to introduce this source.
        "ui_url": "",  # URL used to let users explore this source.
    }

    @classmethod
    def spec(cls, target_id: str) -> SearchTargetSpec:
        return SearchTargetSpec(
            name=cls.tool_name or f"source.{target_id}",
            search_target=target_id,
            display_name=cls.display_name or target_id.replace("_", " ").title(),
            description=cls.description,
            query_guidance=cls.query_guidance,
            use_when=cls.use_when,
            avoid_when=cls.avoid_when,
            source_quality=cls.source_quality,
            priority=cls.priority,
            aliases=cls.aliases,
            fallback_web_on_error=cls.fallback_web_on_error,
        )

    @staticmethod
    def search(search_statement: str) -> list:
        raise NotImplementedError
