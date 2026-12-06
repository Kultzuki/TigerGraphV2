"""Which agent answers questions (ROUND2_AGENT): v5 plan-expand-compose, or v4 ReAct with a composer."""

from __future__ import annotations

from typing import Any

V4_NAME = "v4_react_composer"


def agent_class(settings: Any) -> type:
    if getattr(settings, "agent", "v4") == "v5":
        from .v5.agent import PlanComposeAgent

        return PlanComposeAgent
    from .react_agent import ReActAgent

    return ReActAgent


def agent_name(settings: Any) -> str:
    if getattr(settings, "agent", "v4") == "v5":
        from .v5.agent import AGENT_NAME

        return AGENT_NAME
    return V4_NAME
