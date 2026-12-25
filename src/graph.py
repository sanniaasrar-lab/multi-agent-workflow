"""A small LangGraph-style state-machine engine (stdlib only).

Concepts mirror LangGraph:
  - Nodes: functions that take the shared state dict and return updates.
  - Edges: fixed transitions node -> node.
  - Conditional edges: a router function reads the state and returns the
    name of the next node (this is how the Reviewer sends work back to the
    Writer for revision, or ends the run).
  - END: terminal pseudo-node.

To use real LangGraph instead, keep the same node functions and state
schema and register them on langgraph.graph.StateGraph with
add_node / add_edge / add_conditional_edges — the agent code does not change.
"""
from __future__ import annotations

from typing import Callable

END = "__end__"

NodeFn = Callable[[dict], dict]
RouterFn = Callable[[dict], str]


class Graph:
    def __init__(self) -> None:
        self._nodes: dict[str, NodeFn] = {}
        self._edges: dict[str, str] = {}
        self._conditional: dict[str, RouterFn] = {}
        self._entry: str | None = None

    def add_node(self, name: str, fn: NodeFn) -> None:
        if name == END:
            raise ValueError("END is reserved")
        self._nodes[name] = fn

    def set_entry_point(self, name: str) -> None:
        self._entry = name

    def add_edge(self, source: str, target: str) -> None:
        self._edges[source] = target

    def add_conditional_edges(self, source: str, router: RouterFn) -> None:
        """Router receives state, returns the next node name (or END)."""
        self._conditional[source] = router

    def compile(self) -> "CompiledGraph":
        if self._entry is None or self._entry not in self._nodes:
            raise ValueError("entry point is not a registered node")
        for src, dst in self._edges.items():
            if src not in self._nodes:
                raise ValueError(f"edge from unknown node: {src}")
            if dst != END and dst not in self._nodes:
                raise ValueError(f"edge to unknown node: {dst}")
        return CompiledGraph(self._nodes, self._edges, self._conditional, self._entry)


class CompiledGraph:
    def __init__(self, nodes, edges, conditional, entry):
        self._nodes = nodes
        self._edges = edges
        self._conditional = conditional
        self._entry = entry

    def run(self, state: dict, max_steps: int = 25) -> dict:
        """Execute nodes until END or max_steps (loop safety guard)."""
        state.setdefault("trace", [])
        current = self._entry
        step = 0
        while current != END:
            if step >= max_steps:
                state["status"] = "max_steps_reached"
                state["trace"].append({"event": "stop", "reason": "max_steps", "at": current})
                break
            if current not in self._nodes:
                raise ValueError(f"unknown node reached: {current}")
            step += 1
            state["trace"].append({"event": "node", "step": step, "node": current})
            updates = self._nodes[current](state) or {}
            state.update(updates)

            if current in self._conditional:
                nxt = self._conditional[current](state)
                state["trace"].append(
                    {"event": "route", "from": current, "to": nxt,
                     "revision_count": state.get("revision_count", 0)}
                )
                current = nxt
            elif current in self._edges:
                current = self._edges[current]
            else:
                current = END
        return state
