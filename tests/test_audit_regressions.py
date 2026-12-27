"""Adversarial reliability, security, and bypass regression tests (Phase 6 audit)."""

from __future__ import annotations

import asyncio
import json
import logging
import sqlite3
from pathlib import Path
from typing import Any

import httpx
import pytest

from loopguard.breaker import LoopGuard
from loopguard.config import LoopGuardConfig
from loopguard.detector import LoopDetector, canonical_call_hash, canonicalize_value
from loopguard.models import ToolCallEvent, TrippedEventRecord, TripReason
from loopguard.proxy import create_proxy_app
from loopguard.store import TelemetryStore, _sanitize_args_preview, get_global_stats_sync


def _tool_call_json_resp(
    resp_id: str,
    tool_calls: list[dict[str, Any]],
    *,
    prompt_tokens: int = 100,
    completion_tokens: int = 20,
    model: str = "gpt-4o",
) -> dict[str, Any]:
    return {
        "id": resp_id,
        "object": "chat.completion",
        "created": 1700000000,
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": None,
                    "tool_calls": tool_calls,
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


def _sse_lines(chunks: list[dict[str, Any]]) -> bytes:
    lines = [f"data: {json.dumps(chunk)}\n\n" for chunk in chunks]
    lines.append("data: [DONE]\n\n")
    return "".join(lines).encode("utf-8")


# ---------------------------------------------------------------------------
# 1. JSON key-order hashing bypasses
# ---------------------------------------------------------------------------


def test_nested_key_order_and_dict_vs_json_string_bypasses() -> None:
    dict_form = {
        "outer_b": [{"z": 1, "a": 2}, {"y": {"d": 4, "c": 3}, "x": 5}],
        "outer_a": {"inner_2": "val", "inner_1": [True, None, {"k2": "b", "k1": "a"}]},
    }
    reordered_dict = {
        "outer_a": {"inner_1": [True, None, {"k1": "a", "k2": "b"}], "inner_2": "val"},
        "outer_b": [{"a": 2, "z": 1}, {"x": 5, "y": {"c": 3, "d": 4}}],
    }
    reordered_json = json.dumps(reordered_dict, indent=4)

    h1 = canonical_call_hash("query", dict_form)
    h2 = canonical_call_hash("query", reordered_dict)
    h3 = canonical_call_hash("query", reordered_json)
    assert h1 == h2 == h3

    # Mixed Python dict key types (int + str) must not raise TypeError in sort_keys=True
    mixed_a = {2: "b", "1": "a", "nested": {10: "ten", "2": "two"}}
    mixed_b = {"1": "a", "2": "b", "nested": {"2": "two", "10": "ten"}}
    assert canonical_call_hash("mixed_tool", mixed_a) == canonical_call_hash("mixed_tool", mixed_b)

    # Detector trips EXACT_REPEAT even when each call alternates dict order & JSON string
    detector = LoopDetector(LoopGuardConfig(repeat_threshold=3))
    assert not detector.evaluate_call("s-key", "query", dict_form).tripped
    assert not detector.evaluate_call("s-key", "query", reordered_dict).tripped
    d3 = detector.evaluate_call("s-key", "query", reordered_json)
    assert d3.tripped is True
    assert d3.reason == TripReason.EXACT_REPEAT


# ---------------------------------------------------------------------------
# 2. Mutated whitespace / float equivalence & bool distinction
# ---------------------------------------------------------------------------


def test_whitespace_float_equivalence_and_bool_distinction() -> None:
    pretty_json = '  \n\t {\n    "count":   1.00,\n    "offset": -0.0,\n    "label": "  abc  "\n}  '
    compact_json = '{"label":"abc","offset":0,"count":1}'
    py_dict = {"label": "abc", "offset": 0, "count": 1.0}

    h_pretty = canonical_call_hash("  fetch_page \t\n", pretty_json)
    h_compact = canonical_call_hash("fetch_page", compact_json)
    h_dict = canonical_call_hash("fetch_page", py_dict)
    assert h_pretty == h_compact == h_dict

    # 1, 1.0, 1.00 and -0.0, 0, 0.0 equivalence
    assert canonical_call_hash("t", {"n": 1}) == canonical_call_hash("t", {"n": 1.0})
    assert canonical_call_hash("t", {"n": 1}) == canonical_call_hash("t", '{"n": 1.00}')
    assert canonical_call_hash("t", {"n": 0}) == canonical_call_hash("t", {"n": -0.0})
    assert canonical_call_hash("t", {"n": 0}) == canonical_call_hash("t", '{"n": -0.0}')
    assert canonical_call_hash("t", {"n": 0.0}) == canonical_call_hash("t", {"n": 0})

    # Booleans must NEVER collide with integers or floats
    assert canonical_call_hash("t", {"v": True}) != canonical_call_hash("t", {"v": 1})
    assert canonical_call_hash("t", {"v": True}) != canonical_call_hash("t", {"v": 1.0})
    assert canonical_call_hash("t", {"v": False}) != canonical_call_hash("t", {"v": 0})
    assert canonical_call_hash("t", {"v": False}) != canonical_call_hash("t", {"v": -0.0})
    assert canonical_call_hash("t", '{"v": true}') != canonical_call_hash("t", '{"v": 1}')
    assert canonical_call_hash("t", '{"v": false}') != canonical_call_hash("t", '{"v": 0.0}')

    # Non-finite floats do not crash canonicalize_value
    assert canonicalize_value(float("inf")) == float("inf")
    assert canonical_call_hash("t", {"x": float("nan")}) != ""

    # Detector catches mutated whitespace + float bypass on EXACT_REPEAT
    detector = LoopDetector(LoopGuardConfig(repeat_threshold=3))
    assert not detector.evaluate_call("s-ws", "fetch_page", py_dict).tripped
    assert not detector.evaluate_call("s-ws", " fetch_page ", pretty_json).tripped
    tripped = detector.evaluate_call("s-ws", "fetch_page", compact_json)
    assert tripped.tripped is True
    assert tripped.reason == TripReason.EXACT_REPEAT


# ---------------------------------------------------------------------------
# 3. Streaming & non-streaming proxy edge cases
# ---------------------------------------------------------------------------


async def test_fragmented_sse_name_and_args_and_malformed_delta(tmp_path: Path) -> None:
    turn = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        call_id = f"frag-{turn}"
        chunks = [
            {
                "id": f"resp-{turn}",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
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
                                    "function": {"name": "fetch_", "arguments": '{"order'},
                                }
                            ],
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": f"resp-{turn}",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": None,
                                    "function": {"name": "order_", "arguments": '_id": '},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": f"resp-{turn}",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"name": "status", "arguments": '"ORD-9"'},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": f"resp-{turn}",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "choices": [
                    {
                        "index": 0,
                        "delta": {
                            "tool_calls": [
                                {
                                    "index": 0,
                                    "function": {"arguments": "}"},
                                }
                            ]
                        },
                        "finish_reason": None,
                    }
                ],
            },
            {
                "id": f"resp-{turn}",
                "object": "chat.completion.chunk",
                "model": "gpt-4o",
                "choices": [],
                "usage": {"prompt_tokens": -5, "completion_tokens": "bad"},
            },
        ]
        return httpx.Response(
            200,
            content=_sse_lines(chunks),
            headers={"content-type": "text/event-stream"},
        )

    async with (
        TelemetryStore(tmp_path / "frag.db") as store,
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
            headers = {"X-LoopGuard-Session": "frag-sess"}
            body = {
                "model": "gpt-4o",
                "stream": True,
                "messages": [{"role": "user", "content": "status"}],
            }

            r1 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r1.status_code == 200
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"

            # Post-upstream SSE trip
            r2 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r2.status_code == 200
            assert r2.headers["x-loopguard-breaker"] == "OPEN"
            assert "text/event-stream" in r2.headers["content-type"]
            assert "CIRCUIT_OPEN: [EXACT_REPEAT:" in r2.text
            assert r2.text.endswith("data: [DONE]\n\n")

            # Pre-upstream SSE trip (short-circuit)
            r3 = await client.post("/v1/chat/completions", headers=headers, json=body)
            assert r3.status_code == 200
            assert r3.headers["x-loopguard-breaker"] == "OPEN"
            assert "text/event-stream" in r3.headers["content-type"]
            assert "CIRCUIT_OPEN: [EXACT_REPEAT:" in r3.text
            assert r3.text.endswith("data: [DONE]\n\n")
            assert turn == 2


async def test_malformed_truncated_tool_call_arguments_never_500(tmp_path: Path) -> None:
    responses = [
        _tool_call_json_resp(
            "m-1",
            [
                {
                    "id": "tc-1",
                    "type": "function",
                    "function": {"name": "parse_doc", "arguments": '{"doc_id": "123'},
                }
            ],
        ),
        _tool_call_json_resp(
            "m-2",
            [
                {
                    "id": "tc-2",
                    "type": "function",
                    "function": {"name": "parse_doc", "arguments": '{"doc_id":   "123'},
                }
            ],
        ),
        _tool_call_json_resp(
            "m-3",
            [
                {
                    "id": "tc-3",
                    "type": "function",
                    "function": "not-a-dict",
                }
            ],
        ),
    ]
    idx = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal idx
        resp = responses[idx]
        idx += 1
        return httpx.Response(200, json=resp)

    async with (
        TelemetryStore(tmp_path / "malformed.db") as store,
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
                headers={"X-LoopGuard-Session": "mal-s1"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "a"}]},
            )
            assert r1.status_code == 200
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"

            r2 = await client.post(
                "/v1/chat/completions",
                headers={"X-LoopGuard-Session": "mal-s1"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "b"}]},
            )
            assert r2.status_code == 200
            assert r2.headers["x-loopguard-breaker"] == "OPEN"

            # Corrupt "function": "not-a-dict" in another session must not crash with 500
            r3 = await client.post(
                "/v1/chat/completions",
                headers={"X-LoopGuard-Session": "mal-s2"},
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "c"}]},
            )
            assert r3.status_code == 200
            assert r3.headers["x-loopguard-breaker"] == "CLOSED"


@pytest.mark.parametrize("status_code", [401, 429, 500])
async def test_upstream_non_2xx_and_non_json_sanitize_secrets(
    tmp_path: Path, status_code: int
) -> None:
    auth_tok = "sk-proj-auditsecret401429500"
    x_api_tok = "custom-x-api-key-999888"
    api_key_tok = "custom-api-key-777666"

    def json_err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            json={
                "error": {
                    "message": (
                        f"Rejected Authorization: Bearer {auth_tok}, "
                        f"key={x_api_tok}, api-key={api_key_tok}"
                    ),
                    "type": "upstream_error",
                }
            },
        )

    def html_err_handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            status_code,
            text=f"<html>Traceback: Authorization: Bearer {auth_tok}</html>",
            headers={"content-type": "text/html"},
        )

    headers = {
        "X-LoopGuard-Session": f"err-{status_code}",
        "Authorization": f"Bearer {auth_tok}",
        "X-Api-Key": x_api_tok,
        "Api-Key": api_key_tok,
    }
    body = {"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]}

    async with TelemetryStore(tmp_path / f"err_{status_code}.db") as store:
        async with httpx.AsyncClient(transport=httpx.MockTransport(json_err_handler)) as up_json:
            app = create_proxy_app(
                config=LoopGuardConfig(upstream_url="http://upstream.test"),
                store=store,
                upstream_client=up_json,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
            ) as client:
                resp = await client.post("/v1/chat/completions", headers=headers, json=body)
                assert resp.status_code == status_code
                assert resp.headers["x-loopguard-breaker"] == "CLOSED"
                for secret in (auth_tok, x_api_tok, api_key_tok):
                    assert secret not in resp.text
                assert "[REDACTED]" in resp.text

        async with httpx.AsyncClient(transport=httpx.MockTransport(html_err_handler)) as up_html:
            app_html = create_proxy_app(
                config=LoopGuardConfig(upstream_url="http://upstream.test"),
                store=store,
                upstream_client=up_html,
            )
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app_html), base_url="http://proxy.test"
            ) as client:
                resp_html = await client.post("/v1/chat/completions", headers=headers, json=body)
                assert resp_html.status_code == status_code
                assert "Traceback" not in resp_html.text
                assert auth_tok not in resp_html.text
                assert resp_html.json()["error"]["type"] == "upstream_error"


async def test_upstream_timeouts_connection_errors_and_bad_200_json(tmp_path: Path) -> None:
    auth_tok = "sk-timeout-secret-123456"
    mode = "timeout"

    def handler(request: httpx.Request) -> httpx.Response:
        if mode == "timeout":
            raise httpx.ReadTimeout(f"timed out with Bearer {auth_tok}", request=request)
        if mode == "connect":
            raise httpx.ConnectError(f"failed connecting with {auth_tok}", request=request)
        return httpx.Response(200, text="<html>not json</html>")

    headers = {
        "X-LoopGuard-Session": "net-err",
        "Authorization": f"Bearer {auth_tok}",
    }

    async with (
        TelemetryStore(tmp_path / "net.db") as store,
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
            for stream in (False, True):
                mode = "timeout"
                r_to = await client.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "gpt-4o",
                        "stream": stream,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r_to.status_code == 504
                assert auth_tok not in r_to.text
                assert "Traceback" not in r_to.text
                assert r_to.json()["error"]["type"] == "upstream_timeout"

                mode = "connect"
                r_ce = await client.post(
                    "/v1/chat/completions",
                    headers=headers,
                    json={
                        "model": "gpt-4o",
                        "stream": stream,
                        "messages": [{"role": "user", "content": "hi"}],
                    },
                )
                assert r_ce.status_code == 502
                assert auth_tok not in r_ce.text
                assert "Traceback" not in r_ce.text
                assert r_ce.json()["error"]["type"] == "upstream_error"

            mode = "bad_json"
            r_bj = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
            )
            assert r_bj.status_code == 502
            assert r_bj.json()["error"]["type"] == "upstream_error"


async def test_multi_turn_dedup_and_same_turn_identical_calls(tmp_path: Path) -> None:
    turn = 0

    def handler(_request: httpx.Request) -> httpx.Response:
        nonlocal turn
        turn += 1
        if turn == 1:
            return httpx.Response(
                200,
                json=_tool_call_json_resp(
                    "r1",
                    [
                        {
                            "id": "call-1",
                            "type": "function",
                            "function": {"name": "search", "arguments": '{"q": "same"}'},
                        }
                    ],
                ),
            )
        # Turn 2 returns TWO identical calls with distinct tool_call_ids in the same turn.
        return httpx.Response(
            200,
            json=_tool_call_json_resp(
                "r2",
                [
                    {
                        "id": "call-2",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "same"}'},
                    },
                    {
                        "id": "call-3",
                        "type": "function",
                        "function": {"name": "search", "arguments": '{"q": "same"}'},
                    },
                ],
            ),
        )

    async with (
        TelemetryStore(tmp_path / "sameturn.db") as store,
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
            headers = {"X-LoopGuard-Session": "same-turn-s"}
            messages: list[dict[str, Any]] = [{"role": "user", "content": "start"}]

            r1 = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gpt-4o", "messages": messages},
            )
            assert r1.headers["x-loopguard-breaker"] == "CLOSED"

            # Resending call-1 history must not double-count call-1, yet the two new
            # identical calls in turn 2 (call-2 + call-3) MUST bring count to 3 and trip!
            messages.append(r1.json()["choices"][0]["message"])
            messages.append({"role": "tool", "tool_call_id": "call-1", "content": "Error: retry"})

            r2 = await client.post(
                "/v1/chat/completions",
                headers=headers,
                json={"model": "gpt-4o", "messages": messages},
            )
            assert r2.status_code == 200
            assert r2.headers["x-loopguard-breaker"] == "OPEN"
            assert "EXACT_REPEAT" in r2.json()["choices"][0]["message"]["content"]

        stats = await store.get_session_stats("same-turn-s")
        assert stats.error_count == 1
        assert stats.tripped is True


# ---------------------------------------------------------------------------
# 4. API key leakage audit across SQLite, proxy logs, mock server
# ---------------------------------------------------------------------------


async def test_api_keys_never_persisted_in_sqlite_or_logs(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    db_path = tmp_path / "audit_secrets.db"
    bearer_secret = "sk-audit-bearer-99999999"
    x_api_secret = "plain-x-api-key-val-8888"
    api_key_secret = "plain-api-key-val-7777"
    basic_secret = "dXNlcjpzdXBlcnNlY3JldA=="

    def handler(_request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            json=_tool_call_json_resp(
                "sec-resp",
                [
                    {
                        "id": "sec-tc-1",
                        "type": "function",
                        "function": {
                            "name": "http_call",
                            "arguments": json.dumps(
                                {
                                    "x-api-key": x_api_secret,
                                    "api-key": api_key_secret,
                                    "authorization": f"Basic {basic_secret}",
                                    "note": f"using Bearer {bearer_secret}",
                                    "safe_field": "visible-ok",
                                }
                            ),
                        },
                    }
                ],
            ),
        )

    async with (
        TelemetryStore(db_path) as store,
        httpx.AsyncClient(transport=httpx.MockTransport(handler)) as upstream,
    ):
        # Also test direct truncated JSON-string arguments and mixed dict keys in TelemetryStore
        await store.record_tool_call(
            ToolCallEvent(
                session_id="audit-trunc",
                tool_name="raw_call",
                arguments=f'{{"api_key": "{api_key_secret}',
                call_hash="h-trunc",
                is_error=True,
                error_message=f"Authorization: Basic {basic_secret} x-api-key: {x_api_secret}",
            )
        )
        await store.record_tool_call(
            ToolCallEvent(
                session_id="audit-mixed",
                tool_name="mixed",
                arguments={"nested": {1: "one", "api-key": api_key_secret, "ok": "yes"}},
                call_hash="h-mixed",
            )
        )
        mixed_preview = _sanitize_args_preview({1: "one", "api-key": api_key_secret, "ok": "yes"})
        assert api_key_secret not in mixed_preview
        assert "[REDACTED]" in mixed_preview

        app = create_proxy_app(
            config=LoopGuardConfig(repeat_threshold=2, upstream_url="http://upstream.test"),
            store=store,
            upstream_client=upstream,
        )
        with caplog.at_level(logging.DEBUG):
            async with httpx.AsyncClient(
                transport=httpx.ASGITransport(app=app), base_url="http://proxy.test"
            ) as client:
                req_headers = {
                    "X-LoopGuard-Session": "audit-sec",
                    "Authorization": f"Bearer {bearer_secret}",
                    "X-Api-Key": x_api_secret,
                    "Api-Key": api_key_secret,
                }
                await client.post(
                    "/v1/chat/completions",
                    headers=req_headers,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "1"}]},
                )
                await client.post(
                    "/v1/chat/completions",
                    headers=req_headers,
                    json={"model": "gpt-4o", "messages": [{"role": "user", "content": "2"}]},
                )

    conn = sqlite3.connect(str(db_path))
    try:
        rows = (
            conn.execute("SELECT * FROM sessions").fetchall()
            + conn.execute("SELECT * FROM tool_calls").fetchall()
            + conn.execute("SELECT * FROM tripped_events").fetchall()
        )
    finally:
        conn.close()

    db_dump = repr(rows)
    log_dump = "\n".join(rec.getMessage() for rec in caplog.records)
    for secret in (bearer_secret, x_api_secret, api_key_secret, basic_secret):
        assert secret not in db_dump
        assert secret not in log_dump
    assert "visible-ok" in db_dump
    assert "[REDACTED]" in db_dump


# ---------------------------------------------------------------------------
# 5. SQLite concurrency, atomicity & clean shutdown hygiene
# ---------------------------------------------------------------------------


async def test_sqlite_concurrent_mixed_ops_and_clean_shutdown(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrency_audit.db"
    async with TelemetryStore(db_path) as store:
        tasks = []
        for i in range(40):
            sid = f"conc-{i % 5}"
            tasks.append(
                store.record_tool_call(
                    ToolCallEvent(
                        session_id=sid,
                        tool_name=f"tool_{i % 3}",
                        call_hash=f"h-{i}",
                        prompt_tokens=10,
                        completion_tokens=5,
                        cost_usd=0.001,
                    )
                )
            )
            if i % 8 == 0:
                tasks.append(
                    store.record_trip(
                        TrippedEventRecord(
                            session_id=sid,
                            reason=TripReason.EXACT_REPEAT,
                            detail=f"trip {i}",
                            call_count=3,
                            spent_usd=0.003,
                            estimated_saved_usd=0.05,
                        )
                    )
                )
            tasks.append(store.get_session_stats(sid))
            tasks.append(store.get_global_stats())

        await asyncio.gather(*tasks)

        final_global = await store.get_global_stats()
        assert final_global.total_sessions == 5
        assert final_global.total_tool_calls == 40
        assert final_global.loops_prevented == 5
        assert final_global.estimated_saved_usd == pytest.approx(0.25)

        sync_global = get_global_stats_sync(db_path)
        assert sync_global == final_global

    # Connection must be closed cleanly after context exit
    assert store._conn is None

    # Proxy lifespan must also close its owned TelemetryStore cleanly on shutdown
    proxy_db = tmp_path / "lifespan_close.db"
    proxy_app = create_proxy_app(config=LoopGuardConfig(db_path=str(proxy_db)))
    async with proxy_app.router.lifespan_context(proxy_app):
        assert proxy_app.state.store._conn is not None
    assert proxy_app.state.store._conn is None


async def test_concurrent_async_protect_records_single_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "protect_conc.db"
    async with TelemetryStore(db_path) as store:
        guard = LoopGuard(
            LoopGuardConfig(error_streak_limit=1, repeat_threshold=10),
            store=store,
        )

        @guard.protect("race-s")
        async def always_fail(idx: int) -> None:
            await asyncio.sleep(0.01)
            raise RuntimeError(f"boom {idx}")

        results = await asyncio.gather(
            always_fail(1),
            always_fail(2),
            return_exceptions=True,
        )
        assert all(isinstance(r, RuntimeError) for r in results)

        trips = await store.list_recent_trips(limit=10)
        assert len(trips) == 1


async def test_mock_llm_does_not_echo_auth_headers() -> None:
    import sys

    repo_root = str(Path(__file__).resolve().parent.parent)
    if repo_root not in sys.path:
        sys.path.insert(0, repo_root)
    from demo.mock_llm_server import app as mock_app

    secrets = (
        "sk-mock-secret-999999",
        "mock-x-api-key-888888",
        "mock-api-key-777777",
    )
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=mock_app), base_url="http://mock.test"
    ) as client:
        resp = await client.post(
            "/v1/chat/completions",
            headers={
                "Authorization": f"Bearer {secrets[0]}",
                "X-Api-Key": secrets[1],
                "Api-Key": secrets[2],
                "X-Mock-Scenario": "repeat",
            },
            json={"model": "gpt-4o", "messages": [{"role": "user", "content": "hi"}]},
        )
        assert resp.status_code == 200
        for secret in secrets:
            assert secret not in resp.text


async def test_cli_proxy_honors_config_upstream_and_closes_store(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from typer.testing import CliRunner

    from loopguard import cli

    cfg_path = tmp_path / "loopguard.yaml"
    db_path = tmp_path / "cli_owned.db"
    cfg_path.write_text(
        f"upstream_url: http://custom-upstream:9000\ndb_path: {db_path.as_posix()}\n",
        encoding="utf-8",
    )
    captured: dict[str, Any] = {}

    def fake_run(app: Any, host: str, port: int) -> None:
        del host, port
        captured["app"] = app

    monkeypatch.setattr(cli.uvicorn, "run", fake_run)
    res = CliRunner().invoke(cli.app, ["proxy", "--config", str(cfg_path)])
    assert res.exit_code == 0

    proxy_app = captured["app"]
    assert proxy_app.state.config.upstream_url == "http://custom-upstream:9000"
    async with proxy_app.router.lifespan_context(proxy_app):
        assert proxy_app.state.store._conn is not None
    assert proxy_app.state.store._conn is None
