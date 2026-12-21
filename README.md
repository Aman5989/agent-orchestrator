# 🤖 Multi-Agent Code Reviewer

A small, hosted-ready **agent orchestration** project: paste code, and a team of
specialist agents reviews it — with a live execution trace showing exactly how
the orchestration ran.

Built by **Aman Verma** as a portfolio project for AI Engineer / full-stack roles.

## What it does

`POST /review` runs a four-node agent graph:

```mermaid
flowchart TD
    A[Planner agent<br/>detects language, risk signals,<br/>decides focus areas] --> B[Security agent<br/>injection, secrets, weak crypto]
    A --> C[Style agent<br/>readability, error handling, debt]
    B --> D[Summariser agent<br/>score, verdict, ranked findings]
    C --> D
```

- **Planner** inspects the submission and produces a review plan.
- **Security + Style agents run in parallel** (`asyncio.gather` fan-out/fan-in).
- **Summariser** deduplicates/ranks findings, computes a 0–100 score and a verdict
  (`approve` / `approve_with_comments` / `request_changes`).
- Every node emits **trace events** (status, duration, token estimate, attempts),
  returned in the API response and rendered as a timeline in the UI.

## Architecture

```mermaid
flowchart LR
    UI[Static frontend<br/>static/index.html] -->|POST /review| API[FastAPI app<br/>app/main.py]
    API --> ORCH[State machine<br/>app/orchestrator.py]
    ORCH --> AGENTS[Agents<br/>app/agents.py]
    AGENTS --> LLM[LLM client<br/>app/llm.py]
    LLM -->|OPENAI_API_KEY set| PROVIDER[Any OpenAI-compatible API<br/>OpenAI · Groq · OpenRouter · Ollama]
    LLM -->|no key| MOCK[Deterministic heuristic<br/>static analyser - free]
```

Key design decisions:

- **Hand-rolled LangGraph-style state machine** (`StateGraph`, shared `ReviewState`,
  nodes, parallel steps) instead of a framework — orchestration is explicit,
  testable, and dependency-free. Migrating to LangGraph later is mechanical.
- **Provider-agnostic LLM layer**: any OpenAI-compatible endpoint via
  `OPENAI_API_KEY` / `OPENAI_BASE_URL` / `MODEL`, with retries + exponential backoff.
- **Free mock mode**: with no API key, agents run real heuristic rules
  (eval/exec, shell injection, hard-coded secrets, SQL string formatting,
  unsafe deserialisation, weak crypto, bare excepts, …). The demo never
  breaks and costs ₹0.
- **Fault tolerance**: if an LLM call fails after retries, that node falls back
  to heuristics and records the failure in the trace — one agent can never
  sink the whole review.
- **Typed contracts** with Pydantic; interactive API docs at `/docs`.

## API

| Endpoint | Description |
|---|---|
| `GET /` | Frontend (code input, agent trace timeline, findings by severity) |
| `GET /health` | `{status, mode, model}` — mode is `mock` or `llm` |
| `POST /review` | `{code, language}` → `{summary, verdict, score, mode, plan, findings[], trace[], duration_ms}` |

```bash
curl -X POST localhost:8000/review -H 'Content-Type: application/json' \
  -d '{"code": "import os\nos.system(\"ls \" + cmd)", "language": "python"}'
```

## Run locally

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements-dev.txt
uvicorn app.main:app --reload        # http://localhost:8000
pytest -q                            # tests run in mock mode, no key needed
```

Optional real-LLM mode:

```bash
cp .env.example .env   # then set OPENAI_API_KEY (Groq/OpenRouter free tiers work)
export $(grep -v '^#' .env | xargs)
uvicorn app.main:app --reload
```

Docker:

```bash
docker build -t code-reviewer . && docker run -p 8000:8000 code-reviewer
```

## Host it free

**Render (recommended, one service serves API + frontend):**

1. Push this repo to GitHub.
2. [render.com](https://render.com) → **New → Blueprint** → select the repo
   (the included `render.yaml` configures the free web service + health check).
3. Optionally set `OPENAI_API_KEY` in the Render dashboard for LLM mode.
   Without it, the free heuristic mode runs.
4. Your demo is live at `https://multi-agent-code-reviewer.onrender.com`
   (free tier sleeps when idle; first request takes ~30–60s to wake).

**Optional Vercel frontend:** deploy `static/` as a static site on Vercel and
point its `fetch('/review')` at your Render URL (add CORS middleware in
`app/main.py` if you split them). The single-service Render deploy needs none of this.

## Résumé bullet points

- Built and deployed a **multi-agent code-review system** (planner → parallel
  security/style agents → summariser) with a hand-rolled LangGraph-style state
  machine in Python/FastAPI, including fan-out/fan-in parallelism, retries with
  backoff, per-agent tracing (latency + token estimates) and structured JSON output.
- Designed a **provider-agnostic LLM layer** for any OpenAI-compatible API with a
  deterministic heuristic fallback, so the hosted demo runs free with zero API keys
  and degrades gracefully when a provider fails.
- Shipped end-to-end: typed Pydantic contracts, pytest suite, Docker image,
  Render free-tier deployment, and a trace-timeline frontend visualising agent execution.

## Roadmap

- [ ] GitHub PR webhook → review comments posted on the PR
- [ ] Streaming trace via Server-Sent Events (true live timeline)
- [ ] Eval harness: labelled vulnerable/clean snippets, precision/recall per agent
- [ ] Swap the hand-rolled graph for LangGraph + checkpointing
- [x] Per-IP rate limiting (5 reviews/min) + 8k-char input cap to protect free LLM quotas
- [ ] Result caching by code hash
