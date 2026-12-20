"""FastAPI entrypoint: API + static frontend in one deployable service.

Run locally:   uvicorn app.main:app --reload
Docs:          http://localhost:8000/docs
"""

from __future__ import annotations

import os
from pathlib import Path

from fastapi import FastAPI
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


@app.post("/review", response_model=ReviewResponse)
async def review(request: ReviewRequest) -> ReviewResponse:
    """Run the full agent graph over a code snippet."""
    return await run_review(request.code, request.language)


@app.get("/", include_in_schema=False)
async def index() -> FileResponse:
    return FileResponse(STATIC_DIR / "index.html")


app.mount("/static", StaticFiles(directory=STATIC_DIR), name="static")


if __name__ == "__main__":  # pragma: no cover
    import uvicorn

    uvicorn.run(app, host="0.0.0.0", port=int(os.getenv("PORT", "8000")))
