"""Base types for app-level agent tools."""

from __future__ import annotations

from dataclasses import dataclass
from typing import ClassVar


class AgentToolError(Exception):
    """Raised when an app-level tool cannot complete."""


@dataclass(frozen=True)
class AgentToolSpec:
    name: str
    display_name: str
    description: str
    trigger_guidance: str
    route: str
    priority: int

    def to_prompt_spec(self) -> dict:
        return {
            "tool": self.name,
            "description": self.description,
            "trigger_guidance": self.trigger_guidance,
        }

    def to_bootstrap_spec(self) -> dict:
        return {
            "tool": self.name,
            "display_name": self.display_name,
            "description": self.description,
            "route": self.route,
        }


class AgentTool:
    """Base class for model-planned app actions."""

    tool_name: ClassVar[str]
    display_name: ClassVar[str]
    description: ClassVar[str]
    trigger_guidance: ClassVar[str]
    route: ClassVar[str]
    priority: ClassVar[int] = 100

    @classmethod
    def spec(cls) -> AgentToolSpec:
        return AgentToolSpec(
            name=cls.tool_name,
            display_name=cls.display_name,
            description=cls.description,
            trigger_guidance=cls.trigger_guidance,
            route=cls.route,
            priority=cls.priority,
        )

    @staticmethod
    def available() -> bool:
        return True

    @staticmethod
    def execute(payload: dict) -> dict:
        raise NotImplementedError
