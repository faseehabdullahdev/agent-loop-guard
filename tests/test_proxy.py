"""Unit tests for the OpenAI-compatible LoopGuard FastAPI proxy."""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

import httpx
import pytest

from loopguard import __version__
from loopguard.config import LoopGuardConfig
from loopguard.models import TripReason
from loopguard.proxy import create_proxy_app
from loopguard.store import TelemetryStore


def _tool_call_response(
    call_id: str,
    name: str,
    arguments: dict[str, Any] | str,
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    model: str = "gpt-4o",
) -> dict[str, Any]:
    arg_str = arguments if isinstance(arguments, str) else json.dumps(arguments)
    return {
        "id": f"chatcmpl-{call_id}",
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": [
                        {
                            "id": call_id,
                            "type": "function",
                            "function": {"name": name, "arguments": arg_str},
                        }
                    ],
                },
                "finish_reason": "tool_calls",
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "total_tokens": prompt_tokens + completion_tokens,
        },
    }


def _sse_tool_call_bytes(
    call_id: str,
    name: str,
    arguments: str,
    *,
    prompt_tokens: int = 50,
    completion_tokens: int = 15,
    model: str = "gpt-4o",
) -> bytes:
    mid = max(1, len(arguments) // 2)
    chunks = [
        {
            "id": f"chatcmpl-{call_id}",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "role": "assistant",
                        "tool_calls": [
                            {
                                "index": 0,
                                "id": call_id,
                                "type": "function",
                                "function": {"name": name, "arguments": arguments[:mid]},
                            }
                        ],
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": f"chatcmpl-{call_id}",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "delta": {
                        "tool_calls": [
                            {
                                "index": 0,
                                "function": {"arguments": arguments[mid:]},
                            }
                        ]
                    },
                    "finish_reason": None,
                }
            ],
        },
        {
            "id": f"chatcmpl-{call_id}",
            "object": "chat.completion.chunk",
            "model": model,
            "choices": [],
            "usage": {
                "prompt_tokens": prompt_tokens,
                "completion_tokens": completion_tokens,
                "total_tokens": prompt_tokens + completion_tokens,
            },
        },
    ]
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


async def test_health_and_owned_store_lifespan(tmp_path: Path) -> None:
    db_path = tmp_path / "owned.db"
    cfg = LoopGuardConfig(db_path=str(db_path))
    app = create_proxy_app(config=cfg)

    async with app.router.lifespan_context(app):
        assert db_path.exists()
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            resp = await client.get("/health")
            assert resp.status_code == 200
            assert resp.json() == {
                "status": "ok",
                "service": "loopguard",
                "version": __version__,
            }


async def test_exact_repeat_post_and_pre_upstream_short_circuit(tmp_path: Path) -> None:
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(
            200,
            json=_tool_call_response(f"call-{upstream_calls}", "search", {"q": "stuck"}),
        )

    async with (
        TelemetryStore(tmp_path / "proxy.db") as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(
            config=LoopGuardConfig(repeat_threshold=3, upstream_url="http://upstream.test"),
            store=store,
            upstream_client=upstream,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            headers = {"X-LoopGuard-Session": "sess-repeat"}
            body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "go"}]}

            r1 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r1.status_code == 200
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"

            r2 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r2.status_code == 200
            assert r2.headers["x-loopguard-breaker"] == "CLOSED"

            r3 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r3.status_code == 200
            assert r3.headers["x-loopguard-breaker"] == "OPEN"
            data3 = r3.json()
            assert data3["choices"][0]["finish_reason"] == "stop"
            assert data3["choices"][0]["message"]["role"] == "assistant"
            assert data3["choices"][0]["message"]["content"].startswith(
                "CIRCUIT_OPEN: [EXACT_REPEAT: "
            )

            # Call 4 must short-circuit before calling upstream
            r4 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r4.status_code == 200
            assert r4.headers["x-loopguard-breaker"] == "OPEN"
            assert upstream_calls == 3

        trips = await store.list_recent_trips(limit=10)
        assert len(trips) == 1
        assert trips[0].session_id == "sess-repeat"
        assert trips[0].reason == TripReason.EXACT_REPEAT


async def test_ab_thrashing_and_budget_trips(tmp_path: Path) -> None:
    seq = [
        _tool_call_response("t1", "read", {"file": "a.txt"}),
        _tool_call_response("t2", "write", {"file": "a.txt"}),
        _tool_call_response("t3", "read", {"file": "a.txt"}),
        _tool_call_response("t4", "write", {"file": "a.txt"}),
    ]
    idx = 0

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal idx
        payload = json.loads(request.content)
        model = payload["model"]
        if model == "tok-test":
            return httpx.Response(
                200,
                json={
                    "id": "tok-1",
                    "object": "chat.completion",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "done"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 500, "completion_tokens": 50, "total_tokens": 550},
                },
            )
        if model == "cost-test":
            return httpx.Response(
                200,
                json={
                    "id": "cost-1",
                    "object": "chat.completion",
                    "model": "gpt-4o",
                    "choices": [
                        {
                            "index": 0,
                            "message": {"role": "assistant", "content": "expensive"},
                            "finish_reason": "stop",
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 200, "total_tokens": 300},
                },
            )
        resp = seq[idx]
        idx += 1
        return httpx.Response(200, json=resp)

    cfg = LoopGuardConfig(
        repeat_threshold=5,
        max_session_tokens=500,
        max_session_cost_usd=0.002,
        upstream_url="http://upstream.test",
    )
    async with (
        TelemetryStore(tmp_path / "budgets.db") as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(config=cfg, store=store, upstream_client=upstream)
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            for step in range(4):
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={"X-LoopGuard-Session": "thrash-s"},
                    json={
                        "model": "gpt-4o-mini",
                        "messages": [{"role": "user", "content": str(step)}],
                    },
                )
                expected = "OPEN" if step == 3 else "CLOSED"
                assert resp.headers["x-loopguard-breaker"] == expected
            assert "AB_THRASHING" in resp.json()["choices"][0]["message"]["content"]

            tok_resp = await client.post(
                "/v1/chat/completions",
                headers={"X-LoopGuard-Session": "tok-s"},
                json={"model": "tok-test", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert tok_resp.headers["x-loopguard-breaker"] == "OPEN"
            assert "TOKEN_BUDGET_EXCEEDED" in tok_resp.json()["choices"][0]["message"]["content"]

            cost_resp = await client.post(
                "/v1/chat/completions",
                headers={"X-LoopGuard-Session": "cost-s"},
                json={"model": "cost-test", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert cost_resp.headers["x-loopguard-breaker"] == "OPEN"
            assert "COST_BUDGET_EXCEEDED" in cost_resp.json()["choices"][0]["message"]["content"]


async def test_error_streak_pre_upstream_without_hitting_upstream(tmp_path: Path) -> None:
    upstream_calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal upstream_calls
        upstream_calls += 1
        return httpx.Response(200, json=_tool_call_response("u1", "ok", {}))

    async with (
        TelemetryStore(tmp_path / "errors.db") as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(
            config=LoopGuardConfig(error_streak_limit=3, upstream_url="http://upstream.test"),
            store=store,
            upstream_client=upstream,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            # Benign tool messages should NOT trip
            benign_resp = await client.post(
                "/v1/chat/completions",
                headers={"X-LoopGuard-Session": "benign"},
                json={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "user", "content": "check"},
                        {
                            "role": "tool",
                            "tool_call_id": "b1",
                            "content": '{"status":"ok","error":null}',
                        },
                        {"role": "tool", "tool_call_id": "b2", "content": "no errors found"},
                        {"role": "tool", "tool_call_id": "b3", "content": "failed: 0"},
                    ],
                },
            )
            assert benign_resp.headers["x-loopguard-breaker"] == "CLOSED"
            assert upstream_calls == 1

            # Three distinct error messages trip pre-upstream
            err_resp = await client.post(
                "/v1/chat/completions",
                headers={"X-LoopGuard-Session": "err-streak"},
                json={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "user", "content": "run"},
                        {"role": "tool", "tool_call_id": "e1", "content": '{"error": "timeout"}'},
                        {
                            "role": "tool",
                            "tool_call_id": "e2",
                            "content": "Traceback (most recent call last):\n  File 'a.py'",
                        },
                        {"role": "tool", "tool_call_id": "e3", "content": "ValueError: bad input"},
                    ],
                },
            )
            assert err_resp.status_code == 200
            assert err_resp.headers["x-loopguard-breaker"] == "OPEN"
            assert err_resp.json()["choices"][0]["message"]["content"].startswith(
                "CIRCUIT_OPEN: [ERROR_STREAK: "
            )
            assert upstream_calls == 1  # Not called for err-streak!


async def test_multi_turn_history_deduplication(tmp_path: Path) -> None:
    responses = [
        _tool_call_response("call-1", "search", {"q": "x"}),
        _tool_call_response("call-2", "search", {"q": "x"}),
        _tool_call_response("call-3", "search", {"q": "y"}),
    ]
    call_idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal call_idx
        resp = responses[call_idx]
        call_idx += 1
        return httpx.Response(200, json=resp)

    async with (
        TelemetryStore(tmp_path / "dedup.db") as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(
            config=LoopGuardConfig(
                repeat_threshold=3,
                error_streak_limit=3,
                upstream_url="http://upstream.test",
            ),
            store=store,
            upstream_client=upstream,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            headers = {"X-LoopGuard-Session": "dedup-s"}
            messages: list[dict[str, Any]] = [{"role": "user", "content": "start"}]

            r1 = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gpt-4o", "messages": messages},
            )
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"
            messages.append(r1.json()["choices"][0]["message"])
            messages.append({"role": "tool", "tool_call_id": "call-1", "content": "Error: boom 1"})

            r2 = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gpt-4o", "messages": messages},
            )
            assert r2.headers["x-loopguard-breaker"] == "CLOSED"
            messages.append(r2.json()["choices"][0]["message"])
            messages.append({"role": "tool", "tool_call_id": "call-2", "content": "Error: boom 2"})

            # Replaying call-1, call-2, and their tool error messages must NOT double-count
            r3 = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gpt-4o", "messages": messages},
            )
            assert r3.headers["x-loopguard-breaker"] == "CLOSED"
            assert call_idx == 3

            stats = await store.get_session_stats("dedup-s")
            assert stats.error_count == 2


async def test_streaming_sse_passthrough_and_trip(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        sse = _sse_tool_call_bytes(f"sc-{calls}", "query_db", '{"sql":"SELECT 1"}')
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    async with (
        TelemetryStore(tmp_path / "sse.db") as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(
            config=LoopGuardConfig(repeat_threshold=3, upstream_url="http://upstream.test"),
            store=store,
            upstream_client=upstream,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            headers = {"X-LoopGuard-Session": "sse-s"}
            body = {
                "model": "gpt-4o",
                "stream": True,
                "messages": [{"role": "user", "content": "run"}],
            }

            r1 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"
            assert "query_db" in r1.text
            assert "[DONE]" in r1.text

            r2 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r2.headers["x-loopguard-breaker"] == "CLOSED"

            r3 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r3.status_code == 200
            assert r3.headers["x-loopguard-breaker"] == "OPEN"
            assert "text/event-stream" in r3.headers["content-type"]
            assert "CIRCUIT_OPEN: [EXACT_REPEAT: " in r3.text
            assert '"finish_reason": "stop"' in r3.text
            assert "data: [DONE]" in r3.text

            # Call 4 short-circuits pre-upstream with SSE OPEN response
            r4 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r4.headers["x-loopguard-breaker"] == "OPEN"
            assert "CIRCUIT_OPEN: [EXACT_REPEAT: " in r4.text
            assert calls == 3


async def test_auto_session_derivation(tmp_path: Path) -> None:
    calls = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal calls
        calls += 1
        return httpx.Response(200, json=_tool_call_response(f"a-{calls}", "ping", {"v": 1}))

    async with (
        TelemetryStore(tmp_path / "auto.db") as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(
            config=LoopGuardConfig(repeat_threshold=2, upstream_url="http://upstream.test"),
            store=store,
            upstream_client=upstream,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            r1 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "task A"},
                    ],
                },
            )
            r2 = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "task A"},
                        {"role": "assistant", "content": "thinking"},
                    ],
                },
            )
            r_other = await client.post(
                "/v1/chat/completions",
                json={
                    "model": "gpt-4o",
                    "messages": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "task B"},
                    ],
                },
            )
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"
            assert r2.headers["x-loopguard-breaker"] == "OPEN"
            assert r1.headers["x-loopguard-session"] == r2.headers["x-loopguard-session"]
            assert r1.headers["x-loopguard-session"].startswith("auto-")
            assert r_other.headers["x-loopguard-breaker"] == "CLOSED"
            assert r_other.headers["x-loopguard-session"] != r1.headers["x-loopguard-session"]


async def test_header_filtering_and_no_secret_leakage(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    captured_headers: dict[str, str] = {}
    auth_secret = "sk-live-verysecretvalue999"
    x_api_secret = "x-api-secret-value-888"
    cookie_secret = "session=cookie-secret-777"
    custom_secret = "top-secret-666"

    def handler(request: httpx.Request) -> httpx.Response:
        nonlocal captured_headers
        captured_headers = {k.lower(): v for k, v in request.headers.items()}
        return httpx.Response(200, json=_tool_call_response("sec-1", "ping", {"ok": True}))

    db_path = tmp_path / "sec.db"
    async with (
        TelemetryStore(db_path) as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(
            config=LoopGuardConfig(upstream_url="http://upstream.test"),
            store=store,
            upstream_client=upstream,
        )
        with caplog.at_level(logging.DEBUG):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
            ) as client:
                resp = await client.post(
                    "/v1/chat/completions",
                    headers={
                        "X-LoopGuard-Session": "sec-s",
                        "Authorization": f"Bearer {auth_secret}",
                        "X-Api-Key": x_api_secret,
                        "Cookie": cookie_secret,
                        "X-Custom-Secret": custom_secret,
                        "OpenAI-Organization": "org-123",
                        "X-Mock-Scenario": "repeat",
                    },
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
                )
                assert resp.status_code == 200

    assert captured_headers["authorization"] == f"Bearer {auth_secret}"
    assert captured_headers["openai-organization"] == "org-123"
    assert captured_headers["x-mock-scenario"] == "repeat"
    assert "x-api-key" not in captured_headers
    assert "cookie" not in captured_headers
    assert "x-custom-secret" not in captured_headers

    joined_logs = "\n".join(record.getMessage() for record in caplog.records)
    for secret in (auth_secret, x_api_secret, cookie_secret, custom_secret):
        assert secret not in joined_logs
        assert secret not in resp.text


async def test_upstream_error_passthrough_and_invalid_body(tmp_path: Path) -> None:
    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(502, json={"error": {"message": "bad gateway"}})

    async with (
        TelemetryStore(tmp_path / "errpass.db") as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        app = create_proxy_app(
            config=LoopGuardConfig(upstream_url="http://upstream.test"),
            store=store,
            upstream_client=upstream,
        )
        async with httpx.AsyncClient(
            transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
        ) as client:
            bad = await client.post(
                "/v1/chat/completions",
                content=b"{not-json",
                headers={"content-type": "application/json"},
            )
            assert bad.status_code == 400

            non_obj = await client.post("/v1/chat/completions", json=["not", "an", "object"])
            assert non_obj.status_code == 400

            upstream_err = await client.post(
                "/v1/chat/completions",
                headers={"X-LoopGuard-Session": "up-err"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert upstream_err.status_code == 502
            assert upstream_err.headers["x-loopguard-breaker"] == "CLOSED"
            assert upstream_err.json()["error"]["message"] == "bad gateway"
