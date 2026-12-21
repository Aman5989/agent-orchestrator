"""Typed request/response models for the Multi-Agent Code Reviewer.

Keeping every payload in Pydantic models gives us free validation,
OpenAPI docs at ``/docs``, and a contract the frontend can rely on.
"""

from __future__ import annotations

from enum import Enum
from typing import Optional

from pydantic import BaseModel, Field


class Severity(str, Enum):
    CRITICAL = "critical"
    HIGH = "high"
    MEDIUM = "medium"
    LOW = "low"
    INFO = "info"


class Finding(BaseModel):
    """One issue reported by a specialist agent."""

    agent: str
    category: str
    severity: Severity
    title: str
    detail: str
    line: Optional[int] = None
    suggestion: str = ""


class TraceEvent(BaseModel):
    """One step in the orchestration trace (shown as a timeline in the UI)."""

    node: str
    status: str  # started | completed | failed | retried
    detail: str = ""
    duration_ms: float = 0.0
    tokens_estimate: int = 0
    attempt: int = 1


class ReviewPlan(BaseModel):
    """Output of the planner agent: what to run and what to watch for."""

    language: str
    lines_of_code: int
    agents_to_run: list[str]
    focus_areas: list[str]
    rationale: str


class ReviewRequest(BaseModel):
    # 8k chars (~2k tokens) keeps the two parallel LLM calls inside
    # free-tier tokens-per-minute quotas (e.g. Groq's 8K TPM).
    code: str = Field(..., min_length=1, max_length=8_000)
    language: str = Field(default="python", max_length=30)
    filename: Optional[str] = Field(default=None, max_length=200)


class ReviewResponse(BaseModel):
    summary: str
    verdict: str  # approve | approve_with_comments | request_changes
    score: int = Field(..., ge=0, le=100)
    mode: str  # mock | llm
    plan: ReviewPlan
    findings: list[Finding]
    trace: list[TraceEvent]
    duration_ms: float
