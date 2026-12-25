"""The four agents: Planner -> Researcher -> Writer -> Reviewer.

Offline mode (default): deterministic template agents, no API key needed.
This makes the demo and tests reproducible and shows the graph mechanics
clearly. The Writer intentionally produces a first draft that misses the
"Limitations and risks" section and full citations, so the Reviewer's
revision loop is exercised on every run — the same loop a real LLM writer
would go through when its first draft fails review.

Optional LLM mode: if OPENAI_API_KEY is set in the environment and
use_llm=True, the Writer calls the OpenAI chat API (stdlib urllib, key read
from the environment only — never hardcoded).
"""
from __future__ import annotations

import json
import os
import urllib.request

from .knowledge_base import search_knowledge_base

PLAN_SECTIONS = [
    "Overview",
    "How it works",
    "Key benefits",
    "Limitations and risks",
    "Conclusion",
]


def planner(state: dict) -> dict:
    plan = list(PLAN_SECTIONS)
    state["history"].append(
        f"Planner: broke '{state['topic']}' into {len(plan)} sections: {', '.join(plan)}"
    )
    return {"plan": plan}


def researcher(state: dict) -> dict:
    notes = search_knowledge_base(state["topic"])
    if not notes:
        notes = [
            {"fact": f"{state['topic']} is an active area of AI research and engineering.",
             "source": "Built-in KB: general note"},
            {"fact": "Practitioners evaluate such systems with labelled test sets and quality metrics before production use.",
             "source": "Built-in KB: general note"},
            {"fact": "Cost, latency, and reliability trade-offs decide which approach fits a given product.",
             "source": "Built-in KB: general note"},
        ]
    sources = sorted({n["source"] for n in notes})
    state["history"].append(
        f"Researcher: collected {len(notes)} notes from {len(sources)} source(s)"
    )
    return {"research_notes": notes}


def _cited(notes: list[dict], indexes: list[int]) -> str:
    parts = []
    for i in indexes:
        if i < len(notes):
            parts.append(f"{notes[i]['fact']} [{i + 1}]")
    return " ".join(parts)


def writer(state: dict) -> dict:
    topic = state["topic"]
    notes = state["research_notes"]
    revised = state["revision_count"] > 0
    issues = state.get("review", {}).get("issues", [])

    lines = [f"# Research Brief: {topic}", ""]
    lines += ["## Overview", _cited(notes, [0, 1]), ""]
    lines += ["## How it works", _cited(notes, [2, 3]), ""]
    lines += ["## Key benefits",
              f"Applied well, {topic} improves answer quality, saves manual effort, "
              f"and makes results easier to verify. {_cited(notes, [4])}", ""]
    if revised:
        # Revision pass: address the Reviewer's feedback explicitly.
        lines += ["## Limitations and risks",
                  "Systems like this can still fail: retrieved or generated content may be "
                  "wrong, costs and latency grow with scale, and quality must be measured "
                  f"continuously rather than assumed. {_cited(notes, [5] if len(notes) > 5 else [0])}", ""]
    lines += ["## Conclusion",
              f"{topic} is practical today when it is built with clear structure, "
              "measured quality, and human review of the final output.", ""]

    if revised:
        lines.append("## Sources")
        for i, note in enumerate(notes):
            lines.append(f"[{i + 1}] {note['source']}")
        lines.append("")

    draft = "\n".join(lines).strip() + "\n"
    label = "revised draft" if revised else "first draft"
    extra = f" addressing review issues: {'; '.join(issues)}" if revised and issues else ""
    state["history"].append(f"Writer: produced {label} ({len(draft.split())} words){extra}")
    return {"draft": draft}


def make_llm_writer():
    """Optional OpenAI-backed Writer. Key comes only from the environment."""
    api_key = os.environ.get("OPENAI_API_KEY", "")
    model = os.environ.get("OPENAI_MODEL", "gpt-4o-mini")

    def llm_writer(state: dict) -> dict:
        if not api_key:
            return writer(state)  # graceful offline fallback
        notes = "\n".join(f"[{i+1}] {n['fact']}" for i, n in enumerate(state["research_notes"]))
        prompt = (
            f"Write a short research brief titled '{state['topic']}' with sections: "
            f"{', '.join(state['plan'])}. Cite notes as [n].\nNotes:\n{notes}\n"
            f"Reviewer issues to fix: {state.get('review', {}).get('issues', [])}"
        )
        body = json.dumps({
            "model": model,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": 0.3,
        }).encode()
        req = urllib.request.Request(
            "https://api.openai.com/v1/chat/completions", data=body,
            headers={"Content-Type": "application/json",
                     "Authorization": f"Bearer {api_key}"},
        )
        with urllib.request.urlopen(req, timeout=60) as resp:
            draft = json.loads(resp.read())["choices"][0]["message"]["content"]
        state["history"].append(f"Writer (LLM {model}): produced draft ({len(draft.split())} words)")
        return {"draft": draft}

    return llm_writer


def reviewer(state: dict) -> dict:
    """Quality gate: all planned sections, citations, sources, length."""
    draft = state["draft"]
    issues: list[str] = []
    for section in state["plan"]:
        if f"## {section}" not in draft:
            issues.append(f"missing section: {section}")
    citation_count = sum(1 for i in range(1, 20) if f"[{i}]" in draft)
    if citation_count < 3:
        issues.append(f"too few citations ({citation_count}, need >= 3)")
    if "## Sources" not in draft:
        issues.append("missing Sources list")
    if len(draft.split()) < 150:
        issues.append(f"draft too short ({len(draft.split())} words, need >= 150)")

    checks = len(state["plan"]) + 3
    score = round((checks - len(issues)) / checks, 2)
    approved = not issues
    review = {"approved": approved, "score": score, "issues": issues}

    if approved:
        state["history"].append(f"Reviewer: APPROVED (score {score})")
        return {"review": review, "final_report": draft, "status": "approved"}
    state["history"].append(
        f"Reviewer: REJECTED (score {score}) — {'; '.join(issues)}"
    )
    return {"review": review, "revision_count": state["revision_count"] + 1}
