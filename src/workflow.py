"""Assemble the multi-agent graph:

    Planner -> Researcher -> Writer -> Reviewer --approved--> END
                                  ^          |
                                  |          | rejected (and revisions left)
                                  +----------+
                                  Reviewer --rejected, limit reached--> END
"""
from __future__ import annotations

from . import agents
from .graph import END, Graph
from .state import new_state


def build_workflow(max_revisions: int = 2, use_llm: bool = False):
    graph = Graph()
    graph.add_node("planner", agents.planner)
    graph.add_node("researcher", agents.researcher)
    graph.add_node("writer", agents.make_llm_writer() if use_llm else agents.writer)
    graph.add_node("reviewer", agents.reviewer)

    graph.set_entry_point("planner")
    graph.add_edge("planner", "researcher")
    graph.add_edge("researcher", "writer")
    graph.add_edge("writer", "reviewer")

    def route_after_review(state: dict) -> str:
        """Conditional routing: the heart of the revision loop."""
        if state["review"].get("approved"):
            return END
        if state["revision_count"] > max_revisions:
            state["status"] = "max_revisions_reached"
            state["final_report"] = state["draft"]
            state["history"].append(
                f"Router: revision limit ({max_revisions}) reached, stopping with best draft"
            )
            return END
        state["history"].append(
            f"Router: sending back to Writer for revision {state['revision_count']}"
        )
        return "writer"

    graph.add_conditional_edges("reviewer", route_after_review)
    return graph.compile()


def run_workflow(topic: str, max_revisions: int = 2, use_llm: bool = False) -> dict:
    app = build_workflow(max_revisions=max_revisions, use_llm=use_llm)
    return app.run(new_state(topic))
