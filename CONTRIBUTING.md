# Contributing to `agent-loop-guard`

Thank you for helping keep AI agents safe, predictable, and cost-bounded!

## Local Development Setup

`agent-loop-guard` requires **Python 3.12+**.

```bash
git clone https://github.com/faseehabdullahdev/agent-loop-guard.git
cd agent-loop-guard
python -m venv .venv
```

Activate the virtual environment:

- **Windows (PowerShell):** `.\.venv\Scripts\Activate.ps1`
- **macOS / Linux:** `source .venv/bin/activate`

Install the package in editable mode with dev dependencies:

```bash
pip install -e ".[dev]"
```

## Running Checks

Before opening a pull request, make sure formatting, linting, tests, and Compose validation all pass:

```bash
ruff check .
ruff format --check .
pytest -v
docker compose config -q
```

To auto-format your changes:

```bash
ruff format .
```

## Project Layout

- `src/loopguard/` — core package (`config.py`, `models.py`, `detector.py`, `breaker.py`, `store.py`, `proxy.py`, `cli.py`)
- `demo/` — standalone OpenAI-compatible mock LLM server for quickstart and E2E testing
- `tests/` — unit and end-to-end test suite
- `docs/assets/` — SVG brand marks and preview assets

## Submitting a Pull Request

1. Fork the repository and create a descriptive feature or fix branch.
2. Keep changes focused and add or update tests in `tests/` for new behavior.
3. Ensure `ruff check .`, `ruff format --check .`, and `pytest -v` pass with zero errors.
4. Avoid committing `.db`, `.db-wal`, `.db-shm`, `.env`, or secret credentials.
5. Open a pull request with a clear summary of what changed and why.

## Security Issues

Please do **not** open a public issue for security vulnerabilities. Report them privately to the maintainer via GitHub Security Advisories at `https://github.com/faseehabdullahdev/agent-loop-guard/security`.
