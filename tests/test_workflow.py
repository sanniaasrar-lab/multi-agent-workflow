"""Unit tests: routing, revision loop limit, state passing. Stdlib unittest."""
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from src import agents  # noqa: E402
from src.graph import END, Graph  # noqa: E402
from src.knowledge_base import search_knowledge_base  # noqa: E402
from src.state import new_state  # noqa: E402
from src.workflow import run_workflow  # noqa: E402


class TestGraphEngine(unittest.TestCase):
    def test_conditional_routing_and_loop_guard(self):
        g = Graph()
        g.add_node("count", lambda s: {"n": s.get("n", 0) + 1})
        g.set_entry_point("count")
        g.add_conditional_edges("count", lambda s: END if s["n"] >= 3 else "count")
        state = g.compile().run({"n": 0, "trace": []})
        self.assertEqual(state["n"], 3)
        routes = [e for e in state["trace"] if e["event"] == "route"]
        self.assertEqual([r["to"] for r in routes], ["count", "count", END])

    def test_max_steps_guard(self):
        g = Graph()
        g.add_node("loop", lambda s: {})
        g.set_entry_point("loop")
        g.add_edge("loop", "loop")
        state = g.compile().run({"trace": []}, max_steps=5)
        self.assertEqual(state["status"], "max_steps_reached")


class TestAgentsAndState(unittest.TestCase):
    def test_state_passing_planner_to_researcher(self):
        state = new_state("Retrieval-Augmented Generation (RAG)")
        state.update(agents.planner(state))
        self.assertIn("Limitations and risks", state["plan"])
        state.update(agents.researcher(state))
        self.assertGreaterEqual(len(state["research_notes"]), 3)
        self.assertTrue(all("fact" in n and "source" in n
                            for n in state["research_notes"]))

    def test_knowledge_base_matching(self):
        notes = search_knowledge_base("AI Agents and Multi-Agent Systems")
        self.assertTrue(notes)
        self.assertIn("agents", notes[0]["source"].lower())

    def test_reviewer_rejects_incomplete_draft(self):
        state = new_state("RAG")
        state.update(agents.planner(state))
        state["draft"] = "# Brief\n\n## Overview\nShort. [1]\n"
        updates = agents.reviewer(state)
        self.assertFalse(updates["review"]["approved"])
        self.assertEqual(updates["revision_count"], 1)
        self.assertTrue(any("missing section" in i
                            for i in updates["review"]["issues"]))


class TestFullWorkflow(unittest.TestCase):
    def test_revision_loop_then_approval(self):
        state = run_workflow("Retrieval-Augmented Generation (RAG)")
        nodes = [e["node"] for e in state["trace"] if e["event"] == "node"]
        # Writer and Reviewer run twice: first draft rejected, revision approved.
        self.assertEqual(nodes, ["planner", "researcher", "writer", "reviewer",
                                 "writer", "reviewer"])
        self.assertEqual(state["status"], "approved")
        self.assertEqual(state["revision_count"], 1)
        self.assertIn("## Limitations and risks", state["final_report"])
        self.assertIn("## Sources", state["final_report"])

    def test_revision_limit_stops_loop(self):
        # max_revisions=0: the first rejection already exceeds the limit,
        # so the graph ends with the best draft instead of looping.
        state = run_workflow("Retrieval-Augmented Generation (RAG)",
                             max_revisions=0)
        nodes = [e["node"] for e in state["trace"] if e["event"] == "node"]
        self.assertEqual(nodes.count("writer"), 1)
        self.assertEqual(state["status"], "max_revisions_reached")
        self.assertTrue(state["final_report"])

    def test_unknown_topic_still_produces_report(self):
        state = run_workflow("Quantum Gardening Robots")
        self.assertEqual(state["status"], "approved")
        self.assertIn("Quantum Gardening Robots", state["final_report"])


if __name__ == "__main__":
    unittest.main()
