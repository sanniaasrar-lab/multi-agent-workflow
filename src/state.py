"""Shared state passed between agents (the LangGraph-style state dict)."""
from __future__ import annotations

from typing import Any, TypedDict


class WorkflowState(TypedDict, total=False):
    topic: str
    plan: list[str]                 # section titles from the Planner
    research_notes: list[dict]      # {"fact": str, "source": str} from Researcher
    draft: str                      # current report draft from Writer
    review: dict                    # {"approved": bool, "score": float, "issues": [str]}
    revision_count: int             # how many times Reviewer sent it back
    final_report: str
    status: str                     # "approved" | "max_revisions_reached" | "running"
    history: list[str]              # human-readable log of each agent step
    trace: list[dict[str, Any]]     # node visits + routing decisions (graph engine)


def new_state(topic: str) -> WorkflowState:
    return WorkflowState(
        topic=topic,
        plan=[],
        research_notes=[],
        draft="",
        review={},
        revision_count=0,
        final_report="",
        status="running",
        history=[],
        trace=[],
    )
