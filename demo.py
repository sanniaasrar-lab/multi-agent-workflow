"""Run one topic end-to-end through the multi-agent workflow (offline).

Usage:
    python demo.py
    python demo.py "AI Agents and Multi-Agent Systems"
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from src.workflow import run_workflow  # noqa: E402


def main() -> None:
    topic = " ".join(sys.argv[1:]) or "Retrieval-Augmented Generation (RAG)"
    print("=" * 70)
    print(f"MULTI-AGENT WORKFLOW  |  topic: {topic}")
    print("=" * 70)

    state = run_workflow(topic)

    print("\n--- Agent steps ---")
    for line in state["history"]:
        print(f"  {line}")

    print("\n--- Graph trace (nodes + routing decisions) ---")
    for event in state["trace"]:
        if event["event"] == "node":
            print(f"  step {event['step']}: {event['node']}")
        elif event["event"] == "route":
            print(f"  route: {event['from']} -> {event['to']} "
                  f"(revision_count={event['revision_count']})")

    print(f"\n--- Result: status={state['status']}, "
          f"revisions={state['revision_count']}, "
          f"review score={state['review'].get('score')} ---")
    print("\n" + state["final_report"])


if __name__ == "__main__":
    main()
