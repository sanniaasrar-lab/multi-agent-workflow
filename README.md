# Multi-Agent Workflow System (LangGraph-Style)

A multi-agent system that turns a topic into a reviewed research brief.
Four specialised agents — **Planner → Researcher → Writer → Reviewer** —
run as nodes in a state-machine graph with shared state and conditional
routing: if the Reviewer rejects the draft, the graph routes back to the
Writer for revision, up to a configurable limit.

It runs **fully offline with no API key** (Python standard library only),
so the demo and tests are reproducible anywhere. An optional OpenAI mode
and a documented path to real LangGraph are included.

## Architecture

```
                ┌──────────────────────────────────────────────┐
                │              Shared state (dict)              │
                │ topic · plan · research_notes · draft ·       │
                │ review · revision_count · history · trace     │
                └──────────────────────────────────────────────┘
                                  ▲   │
   ┌──────────┐   ┌────────────┐  │   ▼  ┌──────────┐   ┌───────────┐
   │ Planner  │──▶│ Researcher │───────▶│  Writer  │──▶│ Reviewer  │
   └──────────┘   └────────────┘        └──────────┘   └─────┬─────┘
                                              ▲              │
                                              │   rejected   │ approved
                                              └──────────────┤
                                                  (max       ▼
                                                revisions)  END
```

| Agent | Job |
|---|---|
| **Planner** | Breaks the topic into report sections (Overview, How it works, Key benefits, Limitations and risks, Conclusion). |
| **Researcher** | Collects cited notes from a small built-in knowledge base (RAG, agents, LLMs, prompt engineering, LoRA, LLM evaluation). |
| **Writer** | Drafts the brief from the plan + notes, with `[n]` citations. On revision it explicitly addresses the Reviewer's issues. |
| **Reviewer** | Quality gate: all planned sections present, ≥ 3 citations, Sources list, ≥ 150 words. Approves, or rejects with a specific issue list. |
| **Router** | Conditional edge after Reviewer: approved → END; rejected → back to Writer; revision limit reached → END with best draft. |

The graph engine (`src/graph.py`) mirrors LangGraph concepts — nodes,
edges, conditional edges, `END`, shared state, a `max_steps` loop guard,
and a full execution trace. The deterministic offline Writer's first draft
deliberately misses the Limitations section and Sources list, so the
revision loop is exercised on every run, exactly as it would be when a
real LLM's first draft fails review.

## How to run

```bash
python demo.py                                     # default topic: RAG
python demo.py "AI Agents and Multi-Agent Systems" # any topic
python -m unittest discover -s tests -v            # 8 tests
```

No installation needed — standard library only (Python 3.10+).
`multi_agent_workflow.ipynb` is a self-contained Colab notebook version.

### Optional LLM mode

```bash
export OPENAI_API_KEY=...        # never hardcode a key
export OPENAI_MODEL=gpt-4o-mini  # optional
```

```python
from src.workflow import run_workflow
state = run_workflow("AI Agents", use_llm=True)   # LLM Writer, same graph
```

Without a key it falls back to the offline Writer automatically.
(LLM mode is implemented but was not live-tested, as no key was used.)

### Using real LangGraph

The agent functions and state schema are framework-independent. To run on
LangGraph, register the same functions on a `StateGraph`:

```python
from langgraph.graph import StateGraph, END
g = StateGraph(WorkflowState)
g.add_node("planner", planner); g.add_node("researcher", researcher)
g.add_node("writer", writer);   g.add_node("reviewer", reviewer)
g.set_entry_point("planner")
g.add_edge("planner", "researcher"); g.add_edge("researcher", "writer")
g.add_edge("writer", "reviewer")
g.add_conditional_edges("reviewer", route_after_review,
                        {"writer": "writer", END: END})
app = g.compile()
```

## Real example output

Actual output of `python demo.py` (abridged — full brief follows in the run):

```
--- Agent steps ---
  Planner: broke 'Retrieval-Augmented Generation (RAG)' into 5 sections: Overview, How it works, Key benefits, Limitations and risks, Conclusion
  Researcher: collected 5 notes from 1 source(s)
  Writer: produced first draft (143 words)
  Reviewer: REJECTED (score 0.62) — missing section: Limitations and risks; missing Sources list; draft too short (143 words, need >= 150)
  Router: sending back to Writer for revision 1
  Writer: produced revised draft (223 words) addressing review issues: ...
  Reviewer: APPROVED (score 1.0)

--- Graph trace (nodes + routing decisions) ---
  step 1: planner
  step 2: researcher
  step 3: writer
  step 4: reviewer
  route: reviewer -> writer (revision_count=1)
  step 5: writer
  step 6: reviewer
  route: reviewer -> __end__ (revision_count=1)

--- Result: status=approved, revisions=1, review score=1.0 ---
```

All 8 unit tests pass (`python -m unittest discover -s tests`): graph
routing, loop guards, state passing, knowledge-base matching, reviewer
rejection, full revision loop, revision-limit stop, unknown-topic fallback.

## Project structure

```
multi-agent-workflow/
├── demo.py                        # end-to-end offline demo
├── multi_agent_workflow.ipynb     # Colab notebook (no key needed)
├── requirements.txt               # stdlib only; optional deps commented
├── .env.example                   # OPENAI_API_KEY / OPENAI_MODEL template
├── src/
│   ├── graph.py                   # LangGraph-style engine (nodes/edges/router)
│   ├── state.py                   # shared WorkflowState schema
│   ├── agents.py                  # Planner, Researcher, Writer, Reviewer (+LLM writer)
│   ├── knowledge_base.py          # built-in research notes with sources
│   └── workflow.py                # graph assembly + revision routing
└── tests/
    └── test_workflow.py           # 8 unit tests
```

## Future work

- Swap the built-in knowledge base for live web search / RAG retrieval.
- LLM-backed Planner and Reviewer (LLM-as-a-judge with a rubric).
- Parallel Researcher agents (fan-out/fan-in) for multi-source briefs.
- Persistent checkpointing of state so long runs can resume.
- Human-in-the-loop approval node before finalising the report.

## Author

Sannia Satti — Generative AI Engineer
GitHub: https://github.com/sanniaasrar-lab
