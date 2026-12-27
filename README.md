<div align="center">

<img src="docs/assets/logo.svg" alt="agent-loop-guard logo" width="96" height="96" />

# **agent-loop-guard**

**The Open Source Local Circuit Breaker for Runaway AI Agent Tool Loops**

[Quickstart](#60-second-quickstart) · [Architecture](#architecture) · [CLI](#cli-reference) · [Config](#configuration) · [Security](#security)

<br />

<!-- Row 1 -->
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg?style=flat-square)](LICENSE)
[![Python 3.12+](https://img.shields.io/badge/Python-3.12%2B-3776AB?style=flat-square&logo=python&logoColor=white)](https://www.python.org/)
[![FastAPI](https://img.shields.io/badge/FastAPI-OpenAI%20Proxy-009688?style=flat-square&logo=fastapi&logoColor=white)](https://fastapi.tiangolo.com/)
[![Docker](https://img.shields.io/badge/Docker-Ready-2496ED?style=flat-square&logo=docker&logoColor=white)](Dockerfile)

<!-- Row 2 -->
[![MCP & OpenAI Compatible](https://img.shields.io/badge/MCP%20%26%20OpenAI-Compatible-1AEBFF?style=flat-square&labelColor=0F172A)](#works-with)
[![CI Status](https://img.shields.io/github/actions/workflow/status/faseehabdullahdev/agent-loop-guard/ci.yml?branch=main&style=flat-square&label=CI)](.github/workflows/ci.yml)
[![PRs Welcome](https://img.shields.io/badge/PRs-Welcome-10B981?style=flat-square)](CONTRIBUTING.md)

<br />

<img src="docs/assets/hero-preview.svg" alt="agent-loop-guard intercepting a runaway agent tool loop at call #3" width="880" />

</div>

---

## Works With

<div align="center">

![Claude Code](https://img.shields.io/badge/Claude%20Code-111827?style=for-the-badge)
![Cursor](https://img.shields.io/badge/Cursor-111827?style=for-the-badge)
![LangGraph](https://img.shields.io/badge/LangGraph-111827?style=for-the-badge)
![Pydantic AI](https://img.shields.io/badge/Pydantic%20AI-111827?style=for-the-badge)
![MCP Servers](https://img.shields.io/badge/MCP%20Servers-111827?style=for-the-badge)
![OpenAI SDK](https://img.shields.io/badge/OpenAI%20SDK-111827?style=for-the-badge)

</div>

Point any OpenAI-compatible agent client at `http://127.0.0.1:8787`, or decorate Python tool functions directly with `@guard.protect(...)`. No vendor cloud required.

---

## Why `agent-loop-guard`?

Observability dashboards tell you *after* an agent burned through \$40 retrying the same broken tool call overnight. `agent-loop-guard` sits inline and stops the runaway loop at call #3.

| Capability | Post-Mortem Observability | `agent-loop-guard` (Real-Time Circuit Breaker) |
| :--- | :--- | :--- |
| **Loop Detection Timing** | After the run finishes | **Inline, before the next upstream LLM/tool call** |
| **Exact Repeat Loops (`A → A → A`)** | Logged in trace viewer | **Blocked automatically (`EXACT_REPEAT`)** |
| **A/B Thrashing (`A → B → A → B`)** | Manual trace inspection | **Blocked automatically (`AB_THRASHING`)** |
| **Consecutive Tool Errors** | Alert email next morning | **Blocked automatically (`ERROR_STREAK`)** |
| **Token & USD Ceilings** | Budget webhook (best-effort) | **Hard session stop (`TOKEN_BUDGET_EXCEEDED`, `COST_BUDGET_EXCEEDED`)** |
| **Streaming SSE Support** | Usually buffered externally | **Buffers & short-circuits `stream: true` responses** |
| **Data Residency** | External SaaS backend | **100% local SQLite (WAL) telemetry** |
| **Interception Overhead** | Network round-trip | **`<10ms` (typically `~0.02ms` in-memory)** |

---

## Architecture

```mermaid
flowchart LR
    Agent["AI Agent / SDK<br/>(Claude Code, Cursor, LangGraph)"] -->|POST /v1/chat/completions| Proxy["LoopGuard Proxy<br/>(FastAPI :8787)"]
    Proxy --> Detector["LoopDetector<br/>(Hash, Thrash, Error, Budget)"]
    Detector -->|CLOSED| Upstream["Upstream LLM API<br/>(OpenAI / Mock LLM)"]
    Upstream -->|Tool calls + usage| Proxy
    Detector -->|OPEN: CIRCUIT_OPEN| Agent
    Proxy -.->|Async WAL writes| DB[("SQLite Telemetry<br/>(loopguard.db)")]
    CLI["loopguard stats"] -.->|Read metrics| DB
```

When a session trips, LoopGuard returns a deterministic `CIRCUIT_OPEN: [<REASON>: <detail>]. Stop retrying and escalate to the user.` assistant message with header `X-LoopGuard-Breaker: OPEN` — working seamlessly for both standard JSON and `stream: true` SSE clients.

---

## 60-Second Quickstart

### 1. Run the Docker Compose Demo (Proxy + Mock LLM)

```bash
docker compose up -d --build
```

Send a runaway `repeat` scenario through LoopGuard on port `8787` (forwarding to the bundled `mock-llm` service):

```bash
curl -sS http://127.0.0.1:8787/v1/chat/completions \
  -H "Content-Type: application/json" \
  -H "X-LoopGuard-Session: demo-1" \
  -H "X-Mock-Scenario: repeat" \
  -d '{"model":"gpt-4o","messages":[{"role":"user","content":"Check order status"}]}'
```

Inspect recorded stats:

```bash
docker compose exec loopguard loopguard stats --db /app/data/loopguard.db
```

### 2. Run the In-Memory Benchmark (No Server Needed)

```bash
pip install -e .
loopguard simulate
```

Example output:

```text
Without LoopGuard: 15 calls, $1.20 burned -> With LoopGuard: tripped at call #3, $0.18 spent
Saved: $1.02 (85.0%)  |  Avg overhead: 0.023 ms <10ms
```

### 3. Protect Any Python Tool in 3 Lines

```python
from loopguard import LoopGuard

guard = LoopGuard()


@guard.protect(session_id="agent-run-1")
def fetch_invoice(invoice_id: str) -> dict: ...
```

Both sync and `async` functions are supported. Pass `raise_on_open=True` to raise `CircuitOpenError` instead of returning the escalation message, or pass a callable `session_id` to derive IDs dynamically from call arguments.

---

## CLI Reference

| Command | Description | Key Flags |
| :--- | :--- | :--- |
| `loopguard init` | Generate a default `loopguard.yaml` configuration file. | `--output, -o` (default: `loopguard.yaml`), `--force, -f` |
| `loopguard proxy` | Start the local OpenAI-compatible circuit breaker proxy. | `--port, -p` (`8787`), `--host` (`127.0.0.1`), `--target, -t` (`https://api.openai.com`), `--config, -c`, `--db` |
| `loopguard simulate` | Run an in-memory runaway agent loop benchmark (15 planned `gpt-4o` calls). | *(none)* |
| `loopguard stats` | Display telemetry cards, trip-reason breakdown, and recent tripped events. | `--db` (`loopguard.db`), `--limit` (`10`) |

---

## Configuration

Run `loopguard init` to generate `loopguard.yaml`, matching the validated schema in [`src/loopguard/config.py`](src/loopguard/config.py):

```yaml
# LoopGuard configuration
repeat_threshold: 3
thrashing_window: 6
window_size: 20
error_streak_limit: 3
max_session_tokens: 50000
max_session_cost_usd: 1.00
estimated_runaway_calls_prevented: 12
db_path: loopguard.db
upstream_url: https://api.openai.com
pricing:
  gpt-4o:
    input_per_1k: 0.0025
    output_per_1k: 0.010
  gpt-4o-mini:
    input_per_1k: 0.00015
    output_per_1k: 0.0006
  claude-3-5-sonnet:
    input_per_1k: 0.003
    output_per_1k: 0.015
  claude-3-7-sonnet:
    input_per_1k: 0.003
    output_per_1k: 0.015
  default:
    input_per_1k: 0.0025
    output_per_1k: 0.010
```

---

## Suite Links

Explore more open-source developer & AI tooling by Faseeh Abdullah:

- **GitHub Profile:** [github.com/faseehabdullahdev](https://github.com/faseehabdullahdev)
- **Repository:** [github.com/faseehabdullahdev/agent-loop-guard](https://github.com/faseehabdullahdev/agent-loop-guard)
- **Issues & Roadmap:** [github.com/faseehabdullahdev/agent-loop-guard/issues](https://github.com/faseehabdullahdev/agent-loop-guard/issues)

---

## Contributing

Contributions are welcome! Please read [CONTRIBUTING.md](CONTRIBUTING.md) for local setup instructions, code quality checks (`ruff check .`, `ruff format --check .`, `pytest -v`), and pull request guidelines.

## Security

- Runs **100% locally** — no telemetry leaves your machine.
- Forwards only an explicit allowlist of request headers (`authorization`, `content-type`, `openai-organization`, `openai-project`, `x-mock-scenario`, `accept`) without mutating or logging secrets.
- The Docker container runs as a non-root `loopguard` user with a stdlib Python healthcheck.
- To report a vulnerability, please use [GitHub Security Advisories](https://github.com/faseehabdullahdev/agent-loop-guard/security) instead of opening a public issue.

## License

Released under the [MIT License](LICENSE). Copyright (c) 2026 Faseeh Abdullah and `agent-loop-guard` contributors.
