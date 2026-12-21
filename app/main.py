"""FastAPI entrypoint: API + static frontend in one deployable service.

Run locally:   uvicorn app.main:app --reload
Docs:          http://localhost:8000/docs
"""

from __future__ import annotations

import os
import time
from collections import defaultdict, deque
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .llm import LLMClient
from .orchestrator import run_review
from .schemas import ReviewRequest, ReviewResponse

STATIC_DIR = Path(__file__).resolve().parent.parent / "static"

app = FastAPI(
    title="Multi-Agent Code Reviewer",
    description="Planner -> (security || style) -> summariser agent orchestration demo.",
    version="1.0.0",
)


@app.get("/health")
async def health() -> dict:
    llm = LLMClient()
    return {
        "status": "ok",
        "mode": "mock" if llm.mock_mode else "llm",
        "model": None if llm.mock_mode else llm.model,
    }


# In-memory per-IP sliding-window limiter: enough for a single-instance
# free-tier demo to protect a shared free LLM quota from public abuse.
_review_hits: dict[str, deque[float]] = defaultdict(deque)


def _enforce_rate_limit(http_request: Request) -> None:
    limit = int(os.getenv("REVIEW_RATE_LIMIT_PER_MIN", "5"))
    forwarded = http_request.headers.get("x-forwarded-for", "")
    client_ip = forwarded.split(",")[0].strip() or (
        http_request.client.host if http_request.client else "unknown"
    )
    now = time.monotonic()
    hits = _review_hits[client_ip]
    while hits and hits[0] <= now - 60:
        hits.popleft()
    if len(hits) >= limit:
        retry_after = max(1, int(60 - (now - hits[0])) + 1)
        raise HTTPException(
            status_code=429,
            detail="Rate limit exceeded. Please retry shortly.",
            headers={"Retry-After": str(retry_after)},
        )
    hits.append(now)


@app.post("/review", response_model=ReviewResponse)
async def review(request: ReviewRequest, http_request: Request) -> ReviewResponse:
    """Run the full agent graph over a code snippet."""
    _enforce_rate_limit(http_request)
    return await run_review(request.code, request.language)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
