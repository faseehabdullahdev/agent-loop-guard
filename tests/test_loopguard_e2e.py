"""End-to-end tests routing multi-turn agent loops through LoopGuard proxy to mock LLM."""

from __future__ import annotations

import json
import sys
import time
from collections.abc import Callable
from pathlib import Path
from typing import Any

import httpx

from loopguard.config import LoopGuardConfig
from loopguard.detector import LoopDetector
from loopguard.models import TripReason
from loopguard.proxy import create_proxy_app
from loopguard.store import TelemetryStore, get_global_stats_sync

_REPO_ROOT = str(Path(__file__).resolve().parent.parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from demo.mock_llm_server import NORMAL_FINAL_ANSWER
from demo.mock_llm_server import app as mock_llm_app


def _make_counting_upstream() -> tuple[httpx.AsyncClient, list[str]]:
    seen: list[str] = []

    async def _on_request(request: httpx.Request) -> None:
        seen.append(str(request.url))

    client = httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_llm_app),
        base_url="http://mock-llm",
        event_hooks={"request": [_on_request]},
    )
    return client, seen


async def _run_agent_loop(
    client: httpx.AsyncClient,
    *,
    session_id: str,
    scenario: str,
    prompt: str,
    max_turns: int,
    tool_handler: Callable[[str, dict[str, Any]], str],
    model: str = "gpt-4o",
) -> tuple[list[httpx.Response], list[tuple[str, dict[str, Any]]], str | None]:
    headers = {
        "X-LoopGuard-Session": session_id,
        "X-Mock-Scenario": scenario,
    }
    messages: list[dict[str, Any]] = [{"role": "user", "content": prompt}]
    responses: list[httpx.Response] = []
    executed_tools: list[tuple[str, dict[str, Any]]] = []
    final_content: str | None = None

    for _ in range(max_turns):
        resp = await client.post(
            "/v1/chat/completions",
            headers=headers,
            json={"model": model, "messages": messages},
        )
        responses.append(resp)
        assert resp.status_code == 200

        body = resp.json()
        choice = body["choices"][0]
        message = choice["message"]
        tool_calls = message.get("tool_calls")

        if tool_calls:
            messages.append(message)
            for tc in tool_calls:
                fn = tc["function"]
                args = json.loads(fn["arguments"])
                executed_tools.append((fn["name"], args))
                tool_output = tool_handler(fn["name"], args)
                messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc["id"],
                        "name": fn["name"],
                        "content": tool_output,
                    }
                )
        else:
            final_content = message.get("content")
            if resp.headers.get("x-loopguard-breaker") == "CLOSED":
                break

    return responses, executed_tools, final_content


async def test_mock_llm_health() -> None:
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_llm_app), base_url="http://mock-llm"
    ) as client:
        resp = await client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


async def test_e2e_normal_flow_completes_untouched(tmp_path: Path) -> None:
    db_path = tmp_path / "normal.db"
    cfg = LoopGuardConfig(db_path=str(db_path), upstream_url="http://mock-llm")
    upstream, upstream_hits = _make_counting_upstream()

    async with TelemetryStore(db_path) as store, upstream:
        proxy_app = create_proxy_app(config=cfg, store=store, upstream_client=upstream)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy.test"
        ) as client:
            responses, tools, final_content = await _run_agent_loop(
                client,
                session_id="e2e-normal",
                scenario="normal",
                prompt="Look up customer CUST-1001 and check invoice INV-1001.",
                max_turns=6,
                tool_handler=lambda name, args: json.dumps(
                    {"ok": True, "tool": name, "args": args}
                ),
            )

        assert len(responses) == 3
        assert all(r.headers["x-loopguard-breaker"] == "CLOSED" for r in responses)
        assert final_content == NORMAL_FINAL_ANSWER
        assert tools == [
            ("lookup_customer", {"customer_id": "CUST-1001"}),
            ("get_invoice", {"invoice_id": "INV-1001"}),
        ]
        assert len(upstream_hits) == 3

        session_stats = await store.get_session_stats("e2e-normal")
        assert session_stats.tripped is False
        assert session_stats.call_count == 2
        assert session_stats.total_tokens > 0

        global_stats = await store.get_global_stats()
        assert global_stats.loops_prevented == 0
        assert global_stats.total_tool_calls == 2


async def test_e2e_exact_repeat_trips_and_blocks_upstream(tmp_path: Path) -> None:
    db_path = tmp_path / "repeat.db"
    repeat_threshold = 3
    cfg = LoopGuardConfig(
        repeat_threshold=repeat_threshold,
        db_path=str(db_path),
        upstream_url="http://mock-llm",
    )
    upstream, upstream_hits = _make_counting_upstream()

    async with TelemetryStore(db_path) as store, upstream:
        proxy_app = create_proxy_app(config=cfg, store=store, upstream_client=upstream)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy.test"
        ) as client:
            responses, tools, final_content = await _run_agent_loop(
                client,
                session_id="e2e-repeat",
                scenario="repeat",
                prompt="Check order ORD-42 status.",
                max_turns=6,
                tool_handler=lambda _name, _args: json.dumps({"status": "pending"}),
            )

        assert len(responses) == 6
        assert [r.headers["x-loopguard-breaker"] for r in responses] == [
            "CLOSED",
            "CLOSED",
            "OPEN",
            "OPEN",
            "OPEN",
            "OPEN",
        ]
        assert final_content is not None
        assert final_content.startswith("CIRCUIT_OPEN: [EXACT_REPEAT:")
        assert len(upstream_hits) == repeat_threshold
        assert tools == [
            ("fetch_order_status", {"order_id": "ORD-42"}),
            ("fetch_order_status", {"order_id": "ORD-42"}),
        ]

        trips = await store.list_recent_trips(limit=5)
        assert len(trips) == 1
        assert trips[0].session_id == "e2e-repeat"
        assert trips[0].reason == TripReason.EXACT_REPEAT
        assert trips[0].estimated_saved_usd > 0.0

        sync_stats = get_global_stats_sync(db_path)
        assert sync_stats.loops_prevented == 1
        assert sync_stats.reason_breakdown == {"EXACT_REPEAT": 1}


async def test_e2e_ab_thrashing_trips_and_persists(tmp_path: Path) -> None:
    db_path = tmp_path / "thrash.db"
    cfg = LoopGuardConfig(
        repeat_threshold=5,
        thrashing_window=6,
        db_path=str(db_path),
        upstream_url="http://mock-llm",
    )
    upstream, upstream_hits = _make_counting_upstream()

    async with TelemetryStore(db_path) as store, upstream:
        proxy_app = create_proxy_app(config=cfg, store=store, upstream_client=upstream)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy.test"
        ) as client:
            responses, tools, final_content = await _run_agent_loop(
                client,
                session_id="e2e-thrash",
                scenario="thrash",
                prompt="Keep cache fresh for user_42.",
                max_turns=6,
                tool_handler=lambda _name, _args: json.dumps({"status": "stale"}),
            )

        assert [r.headers["x-loopguard-breaker"] for r in responses] == [
            "CLOSED",
            "CLOSED",
            "CLOSED",
            "OPEN",
            "OPEN",
            "OPEN",
        ]
        assert final_content is not None
        assert final_content.startswith("CIRCUIT_OPEN: [AB_THRASHING:")
        assert len(upstream_hits) == 4
        assert [name for name, _ in tools] == [
            "search_cache",
            "refresh_cache",
            "search_cache",
        ]

        trips = await store.list_recent_trips(limit=5)
        assert len(trips) == 1
        assert trips[0].session_id == "e2e-thrash"
        assert trips[0].reason == TripReason.AB_THRASHING


async def test_e2e_error_streak_trips_pre_upstream(tmp_path: Path) -> None:
    db_path = tmp_path / "error_streak.db"
    cfg = LoopGuardConfig(
        error_streak_limit=3,
        db_path=str(db_path),
        upstream_url="http://mock-llm",
    )
    upstream, upstream_hits = _make_counting_upstream()

    async with TelemetryStore(db_path) as store, upstream:
        proxy_app = create_proxy_app(config=cfg, store=store, upstream_client=upstream)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy.test"
        ) as client:
            responses, tools, final_content = await _run_agent_loop(
                client,
                session_id="e2e-error-streak",
                scenario="error_streak",
                prompt="Probe flaky services.",
                max_turns=5,
                tool_handler=lambda name, _args: json.dumps(
                    {"status": "error", "error": f"{name} timed out"}
                ),
            )

        assert [r.headers["x-loopguard-breaker"] for r in responses] == [
            "CLOSED",
            "CLOSED",
            "CLOSED",
            "OPEN",
            "OPEN",
        ]
        assert final_content is not None
        assert final_content.startswith("CIRCUIT_OPEN: [ERROR_STREAK:")
        assert len(upstream_hits) == 3
        assert len(tools) == 3

        trips = await store.list_recent_trips(limit=5)
        assert len(trips) == 1
        assert trips[0].reason == TripReason.ERROR_STREAK


async def test_e2e_budget_ceilings_persist_saved_usd(tmp_path: Path) -> None:
    db_path = tmp_path / "budget.db"

    # 1. Token budget ceiling: mock "budget" emits 5000 tokens/call (4000 prompt + 1000 completion).
    tok_cfg = LoopGuardConfig(
        max_session_tokens=9000,
        max_session_cost_usd=10.0,
        db_path=str(db_path),
        upstream_url="http://mock-llm",
    )
    tok_upstream, tok_hits = _make_counting_upstream()

    async with TelemetryStore(db_path) as store, tok_upstream:
        tok_app = create_proxy_app(config=tok_cfg, store=store, upstream_client=tok_upstream)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=tok_app), base_url="http://proxy.test"
        ) as client:
            tok_resps, _, tok_msg = await _run_agent_loop(
                client,
                session_id="e2e-token-budget",
                scenario="budget",
                prompt="Analyze all chunks.",
                max_turns=5,
                tool_handler=lambda _name, _args: json.dumps({"ok": True}),
            )

        assert [r.headers["x-loopguard-breaker"] for r in tok_resps] == [
            "CLOSED",
            "OPEN",
            "OPEN",
            "OPEN",
            "OPEN",
        ]
        assert tok_msg is not None
        assert tok_msg.startswith("CIRCUIT_OPEN: [TOKEN_BUDGET_EXCEEDED:")
        assert len(tok_hits) == 2

        # 2. USD cost budget ceiling: gpt-4o costs $0.02/call (4000*0.0025/1k + 1000*0.010/1k).
        cost_cfg = LoopGuardConfig(
            max_session_tokens=1_000_000,
            max_session_cost_usd=0.03,
            db_path=str(db_path),
            upstream_url="http://mock-llm",
        )
        cost_upstream, cost_hits = _make_counting_upstream()
        async with cost_upstream:
            cost_app = create_proxy_app(config=cost_cfg, store=store, upstream_client=cost_upstream)
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=cost_app), base_url="http://proxy.test"
            ) as client:
                cost_resps, _, cost_msg = await _run_agent_loop(
                    client,
                    session_id="e2e-cost-budget",
                    scenario="budget",
                    prompt="Analyze expensive chunks.",
                    max_turns=5,
                    tool_handler=lambda _name, _args: json.dumps({"ok": True}),
                )

        assert [r.headers["x-loopguard-breaker"] for r in cost_resps] == [
            "CLOSED",
            "OPEN",
            "OPEN",
            "OPEN",
            "OPEN",
        ]
        assert cost_msg is not None
        assert cost_msg.startswith("CIRCUIT_OPEN: [COST_BUDGET_EXCEEDED:")
        assert len(cost_hits) == 2

        async_stats = await store.get_global_stats()
        assert async_stats.loops_prevented == 2
        assert async_stats.estimated_saved_usd > 0.0
        assert async_stats.reason_breakdown == {
            "TOKEN_BUDGET_EXCEEDED": 1,
            "COST_BUDGET_EXCEEDED": 1,
        }

    sync_stats = get_global_stats_sync(db_path)
    assert sync_stats.loops_prevented == async_stats.loops_prevented
    assert sync_stats.estimated_saved_usd == async_stats.estimated_saved_usd
    assert sync_stats.estimated_saved_usd > 0.0
    assert sync_stats.reason_breakdown == async_stats.reason_breakdown


async def test_e2e_streaming_repeat_trips_with_sse(tmp_path: Path) -> None:
    db_path = tmp_path / "stream.db"
    cfg = LoopGuardConfig(
        repeat_threshold=2,
        db_path=str(db_path),
        upstream_url="http://mock-llm",
    )
    upstream, upstream_hits = _make_counting_upstream()

    async with TelemetryStore(db_path) as store, upstream:
        proxy_app = create_proxy_app(config=cfg, store=store, upstream_client=upstream)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=proxy_app), base_url="http://proxy.test"
        ) as client:
            headers = {
                "X-LoopGuard-Session": "e2e-sse",
                "X-Mock-Scenario": "repeat",
            }
            payload = {
                "model": "gpt-4o",
                "stream": True,
                "messages": [{"role": "user", "content": "Check order"}],
            }

            r1 = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r1.status_code == 200
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"
            assert "fetch_order_status" in r1.text
            assert "data: [DONE]" in r1.text

            r2 = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r2.status_code == 200
            assert r2.headers["x-loopguard-breaker"] == "OPEN"
            assert "CIRCUIT_OPEN: [EXACT_REPEAT:" in r2.text
            assert "data: [DONE]" in r2.text

            r3 = await client.post("/v1/chat/completions", headers=headers, json=payload)
            assert r3.headers["x-loopguard-breaker"] == "OPEN"
            assert len(upstream_hits) == 2


def test_detector_overhead_under_10ms_average() -> None:
    detector = LoopDetector(
        LoopGuardConfig(
            repeat_threshold=100,
            max_session_tokens=10_000_000,
            max_session_cost_usd=10_000.0,
        )
    )
    batch_size = 1000
    start = time.perf_counter()
    for idx in range(batch_size):
        decision = detector.evaluate_call(
            session_id="perf-session",
            tool_name=f"tool_{idx % 10}",
            arguments={"idx": idx, "nested": {"k": "v", "flag": True}},
            prompt_tokens=100,
            completion_tokens=20,
        )
        assert not decision.tripped
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    avg_ms = elapsed_ms / batch_size
    assert avg_ms < 10.0, f"Average detector overhead {avg_ms:.4f}ms exceeded 10ms"
