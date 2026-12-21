"""Tests run fully in mock mode: no API key, no network, deterministic."""

import asyncio
import os

os.environ.pop("OPENAI_API_KEY", None)  # force mock mode before app import

from fastapi.testclient import TestClient  # noqa: E402

from app import agents  # noqa: E402
from app.llm import LLMClient  # noqa: E402
from app.main import app  # noqa: E402
from app.orchestrator import run_review  # noqa: E402

client = TestClient(app)

VULNERABLE = '''
import os
API_KEY = "sk-live-1234567890"
def run(cmd):
    os.system("ls " + cmd)
    print(eval(cmd))
'''

CLEAN = '''
def add(a: int, b: int) -> int:
    """Return the sum of two integers."""
    return a + b
'''


def test_health_reports_mock_mode():
    resp = client.get("/health")
    assert resp.status_code == 200
    assert resp.json()["status"] == "ok"
    assert resp.json()["mode"] == "mock"


def test_review_finds_security_issues():
    resp = client.post("/review", json={"code": VULNERABLE, "language": "python"})
    assert resp.status_code == 200
    data = resp.json()
    titles = [f["title"] for f in data["findings"]]
    assert any("eval" in t for t in titles)
    assert any("Hard-coded" in t for t in titles)
    assert data["verdict"] == "request_changes"
    assert data["score"] < 70
    assert data["mode"] == "mock"


def test_review_clean_code_approves():
    resp = client.post("/review", json={"code": CLEAN, "language": "python"})
    data = resp.json()
    assert data["findings"] == []
    assert data["verdict"] == "approve"
    assert data["score"] == 100


def test_trace_covers_all_nodes_in_order():
    data = client.post("/review", json={"code": VULNERABLE}).json()
    nodes = [e["node"] for e in data["trace"] if e["status"] == "completed"]
    assert nodes[0] == "planner"
    assert nodes[-1] == "summariser"
    assert set(nodes[1:-1]) == {"security", "style"}  # parallel fan-out
    assert all(e["tokens_estimate"] > 0 for e in data["trace"] if e["status"] == "completed")


def test_planner_detects_focus_areas():
    plan = agents.plan_review(VULNERABLE, "python")
    assert "authentication / secrets" in plan.focus_areas
    assert plan.agents_to_run == ["security", "style"]


def test_empty_code_rejected():
    assert client.post("/review", json={"code": ""}).status_code == 422


def test_oversized_code_rejected():
    resp = client.post("/review", json={"code": "x = 1\n" * 2000})
    assert resp.status_code == 422


def test_rate_limit_returns_429():
    from app import main

    main._review_hits.clear()
    os.environ["REVIEW_RATE_LIMIT_PER_MIN"] = "2"
    try:
        assert client.post("/review", json={"code": CLEAN}).status_code == 200
        assert client.post("/review", json={"code": CLEAN}).status_code == 200
        resp = client.post("/review", json={"code": CLEAN})
        assert resp.status_code == 429
        assert int(resp.headers["Retry-After"]) >= 1
    finally:
        os.environ.pop("REVIEW_RATE_LIMIT_PER_MIN", None)
        main._review_hits.clear()


def test_orchestrator_directly():
    result = asyncio.run(run_review(CLEAN, "python", llm=LLMClient(api_key="")))
    assert result.verdict == "approve"
    assert result.plan.lines_of_code == 3
