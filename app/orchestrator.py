"""A tiny LangGraph-style state machine, implemented by hand.

Why hand-roll it? The point of this project is to *show* orchestration:
explicit nodes, edges, shared state, parallelism, retries and tracing —
without hiding them inside a framework or paying for one. The shape
mirrors LangGraph (StateGraph + nodes + conditional edges), so moving
to LangGraph later is a mechanical refactor.

Graph:

                 ┌────────────┐
                 │  planner   │
                 └─────┬──────┘
              ┌────────┴────────┐        (parallel fan-out)
        ┌─────▼─────┐     ┌─────▼─────┐
        │ security  │     │   style   │
        └─────┬─────┘     └─────┬─────┘
              └────────┬────────┘        (fan-in)
                 ┌─────▼──────┐
                 │ summariser │
                 └────────────┘

Every node appends TraceEvents to the shared state; the API returns
them and the frontend renders them as a timeline.
"""

from __future__ import annotations

import asyncio
import time
from dataclasses import dataclass, field
from typing import Awaitable, Callable

from . import agents
from .llm import LLMClient, estimate_tokens
from .schemas import Finding, ReviewPlan, ReviewResponse, TraceEvent


@dataclass
class ReviewState:
    """Shared state threaded through every node (LangGraph-style)."""

    code: str
    language: str
    plan: ReviewPlan | None = None
    findings: list[Finding] = field(default_factory=list)
    trace: list[TraceEvent] = field(default_factory=list)

    def log(self, node: str, status: str, detail: str = "",
            duration_ms: float = 0.0, tokens: int = 0, attempt: int = 1) -> None:
        self.trace.append(TraceEvent(
            node=node, status=status, detail=detail,
            duration_ms=round(duration_ms, 2),
            tokens_estimate=tokens, attempt=attempt,
        ))


# A node transforms state -> state. Specialist nodes are wrapped so the
# graph runner can fan them out in parallel with asyncio.gather.
NodeFn = Callable[[ReviewState], Awaitable[ReviewState]]


class StateGraph:
    """Minimal graph runner: sequential steps, each step may fan out."""

    def __init__(self) -> None:
        self._steps: list[list[tuple[str, NodeFn]]] = []

    def add_step(self, *nodes: tuple[str, NodeFn]) -> "StateGraph":
        """Add a step; multiple nodes in one step run in parallel."""
        self._steps.append(list(nodes))
        return self

    async def run(self, state: ReviewState) -> ReviewState:
        for step in self._steps:
            if len(step) == 1:
                state = await step[0][1](state)
            else:
                # Fan-out: parallel branches share the same state object;
                # each branch only appends its own findings/trace events,
                # which is safe under asyncio's cooperative scheduling.
                await asyncio.gather(*(fn(state) for _, fn in step))
        return state


def _specialist_node(name: str, agent_fn, llm: LLMClient) -> NodeFn:
    """Wrap an agent function as a traced, fault-tolerant graph node."""

    async def node(state: ReviewState) -> ReviewState:
        started = time.perf_counter()
        state.log(name, "started", f"{name} agent reviewing {state.language} code")
        try:
            findings, tokens, attempts = await agent_fn(state.code, state.language, llm)
            if tokens == 0:  # mock mode: estimate what an LLM call would cost
                tokens = estimate_tokens(state.code) + 120
            state.findings.extend(findings)
            state.log(
                name, "completed",
                f"{len(findings)} finding(s)" + (f" after {attempts} attempt(s)" if attempts > 1 else ""),
                duration_ms=(time.perf_counter() - started) * 1000,
                tokens=tokens, attempt=attempts,
            )
        except Exception as exc:
            # A failing agent must never sink the whole review: record the
            # failure in the trace and fall back to heuristic rules.
            state.log(name, "failed", f"{exc}; falling back to heuristic rules",
                      duration_ms=(time.perf_counter() - started) * 1000)
            fallback = LLMClient(api_key="")  # forces mock/heuristic mode
            findings, _, _ = await agent_fn(state.code, state.language, fallback)
            state.findings.extend(findings)
            state.log(name, "completed", f"{len(findings)} finding(s) via fallback")
        return state

    return node


async def run_review(code: str, language: str, llm: LLMClient | None = None) -> ReviewResponse:
    """Build and execute the review graph; return the structured result."""
    llm = llm or LLMClient()
    state = ReviewState(code=code, language=language)
    overall_started = time.perf_counter()

    async def planner_node(s: ReviewState) -> ReviewState:
        started = time.perf_counter()
        s.log("planner", "started", "Analysing submission and planning the review")
        s.plan = agents.plan_review(s.code, s.language)
        s.log("planner", "completed", s.plan.rationale,
              duration_ms=(time.perf_counter() - started) * 1000,
              tokens=estimate_tokens(s.code) // 4 + 40)
        return s

    summary_holder: dict[str, object] = {}

    async def summariser_node(s: ReviewState) -> ReviewState:
        started = time.perf_counter()
        s.log("summariser", "started", "Aggregating findings and scoring")
        summary, verdict, score, ordered = agents.summarise(s.findings)
        s.findings = ordered
        summary_holder.update(summary=summary, verdict=verdict, score=score)
        s.log("summariser", "completed", f"Score {score}/100, verdict {verdict}",
              duration_ms=(time.perf_counter() - started) * 1000, tokens=60)
        return s

    graph = (
        StateGraph()
        .add_step(("planner", planner_node))
        .add_step(
            ("security", _specialist_node("security", agents.security_agent, llm)),
            ("style", _specialist_node("style", agents.style_agent, llm)),
        )
        .add_step(("summariser", summariser_node))
    )
    state = await graph.run(state)

    assert state.plan is not None  # planner always runs first
    return ReviewResponse(
        summary=str(summary_holder["summary"]),
        verdict=str(summary_holder["verdict"]),
        score=int(summary_holder["score"]),  # type: ignore[arg-type]
        mode="mock" if llm.mock_mode else "llm",
        plan=state.plan,
        findings=state.findings,
        trace=state.trace,
        duration_ms=round((time.perf_counter() - overall_started) * 1000, 2),
    )
