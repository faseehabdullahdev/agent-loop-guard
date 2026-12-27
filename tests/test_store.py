"""Unit tests for the LoopGuard SQLite telemetry store."""

from __future__ import annotations

import asyncio
import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from loopguard.models import ToolCallEvent, TrippedEventRecord, TripReason
from loopguard.store import (
    TelemetryStore,
    get_global_stats_sync,
    init_db_sync,
    list_recent_trips_sync,
)


async def test_init_db_enables_wal_mode(tmp_path: Path) -> None:
    db_path = tmp_path / "telemetry.db"
    async with TelemetryStore(db_path):
        pass

    assert db_path.exists()
    conn = sqlite3.connect(str(db_path))
    try:
        mode = conn.execute("PRAGMA journal_mode;").fetchone()[0]
        tables = {
            row[0]
            for row in conn.execute(
                "SELECT name FROM sqlite_master WHERE type = 'table';"
            ).fetchall()
        }
    finally:
        conn.close()

    assert mode.lower() == "wal"
    assert {"sessions", "tool_calls", "tripped_events"}.issubset(tables)


async def test_record_tool_calls_and_session_stats(tmp_path: Path) -> None:
    db_path = tmp_path / "calls.db"
    t0 = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    async with TelemetryStore(db_path) as store:
        empty = await store.get_session_stats("unknown")
        assert empty.session_id == "unknown"
        assert empty.call_count == 0
        assert empty.tripped is False

        await store.record_tool_call(
            ToolCallEvent(
                session_id="s1",
                tool_name="fetch_url",
                arguments={"url": "https://example.com"},
                call_hash="hash-1",
                prompt_tokens=100,
                completion_tokens=50,
                cost_usd=0.01,
                timestamp=t0,
            )
        )
        await store.record_tool_call(
            ToolCallEvent(
                session_id="s1",
                tool_name="fetch_url",
                arguments={"url": "https://example.com"},
                call_hash="hash-1",
                is_error=True,
                error_message="HTTP 500",
                prompt_tokens=200,
                completion_tokens=25,
                cost_usd=0.02,
                timestamp=t0 + timedelta(seconds=5),
            )
        )

        stats = await store.get_session_stats("s1")
        assert stats.call_count == 2
        assert stats.error_count == 1
        assert stats.prompt_tokens == 300
        assert stats.completion_tokens == 75
        assert stats.total_tokens == 375
        assert stats.total_cost_usd == pytest.approx(0.03)
        assert stats.tripped is False
        assert stats.last_updated == t0 + timedelta(seconds=5)


async def test_sensitive_data_is_redacted(tmp_path: Path) -> None:
    db_path = tmp_path / "redact.db"
    secret_key = "sk-proj-supersecret123456789"
    bearer_tok = "Bearer eyJhbGciOiJIUzI1NiJ9.payload.sig"

    async with TelemetryStore(db_path) as store:
        await store.record_tool_call(
            ToolCallEvent(
                session_id="s-sec",
                tool_name="http_request",
                arguments={
                    "api_key": secret_key,
                    "headers": {"Authorization": bearer_tok, "X-Trace": "ok"},
                    "note": f"leaked {secret_key}",
                },
                call_hash="h-sec",
                is_error=True,
                error_message=f"Rejected token {bearer_tok}",
            )
        )

    conn = sqlite3.connect(str(db_path))
    try:
        args_preview, err_msg = conn.execute(
            "SELECT args_preview, error_message FROM tool_calls LIMIT 1"
        ).fetchone()
    finally:
        conn.close()

    assert secret_key not in args_preview
    assert "eyJhbGciOiJIUzI1NiJ9" not in args_preview
    assert "[REDACTED]" in args_preview
    assert "X-Trace" in args_preview
    assert err_msg is not None
    assert "eyJhbGciOiJIUzI1NiJ9" not in err_msg
    assert "[REDACTED]" in err_msg


async def test_record_trip_global_stats_and_recent_trips(tmp_path: Path) -> None:
    db_path = tmp_path / "trips.db"
    t0 = datetime(2026, 2, 1, 10, 0, tzinfo=UTC)

    async with TelemetryStore(db_path) as store:
        await store.record_tool_call(
            ToolCallEvent(
                session_id="s1",
                tool_name="t1",
                prompt_tokens=500,
                completion_tokens=100,
                cost_usd=0.05,
                timestamp=t0,
            )
        )
        await store.record_tool_call(
            ToolCallEvent(
                session_id="s2",
                tool_name="t2",
                prompt_tokens=200,
                completion_tokens=50,
                cost_usd=0.02,
                is_error=True,
                timestamp=t0 + timedelta(seconds=1),
            )
        )
        await store.record_trip(
            TrippedEventRecord(
                session_id="s1",
                reason=TripReason.EXACT_REPEAT,
                detail="3x repeat",
                call_count=3,
                spent_usd=0.05,
                estimated_saved_usd=0.60,
                timestamp=t0 + timedelta(seconds=10),
            )
        )
        await store.record_trip(
            TrippedEventRecord(
                session_id="s2",
                reason=TripReason.ERROR_STREAK,
                detail="3x error",
                call_count=4,
                spent_usd=0.02,
                estimated_saved_usd=0.40,
                timestamp=t0 + timedelta(seconds=20),
            )
        )
        await store.record_trip(
            TrippedEventRecord(
                session_id="s3",
                reason=TripReason.EXACT_REPEAT,
                detail="another repeat",
                call_count=3,
                spent_usd=0.01,
                estimated_saved_usd=0.25,
                timestamp=t0 + timedelta(seconds=30),
            )
        )

        s1_stats = await store.get_session_stats("s1")
        assert s1_stats.tripped is True
        assert s1_stats.trip_reason == TripReason.EXACT_REPEAT
        assert s1_stats.estimated_saved_usd == pytest.approx(0.60)

        global_stats = await store.get_global_stats()
        assert global_stats.total_sessions == 3
        assert global_stats.total_tool_calls == 2
        assert global_stats.total_errors == 1
        assert global_stats.total_tokens == 850
        assert global_stats.total_spent_usd == pytest.approx(0.07)
        assert global_stats.loops_prevented == 3
        assert global_stats.estimated_saved_usd == pytest.approx(1.25)
        assert global_stats.reason_breakdown == {
            "EXACT_REPEAT": 2,
            "ERROR_STREAK": 1,
        }

        recent = await store.list_recent_trips(limit=2)
        assert len(recent) == 2
        assert recent[0].session_id == "s3"
        assert recent[0].reason == TripReason.EXACT_REPEAT
        assert recent[1].session_id == "s2"
        assert recent[1].reason == TripReason.ERROR_STREAK
        assert recent[0].id is not None

    # Verify sync CLI helpers read the same persisted data cleanly
    sync_global = get_global_stats_sync(db_path)
    assert sync_global == global_stats

    sync_recent = list_recent_trips_sync(db_path, limit=2)
    assert [r.session_id for r in sync_recent] == ["s3", "s2"]


async def test_concurrent_writes(tmp_path: Path) -> None:
    db_path = tmp_path / "concurrent.db"
    async with TelemetryStore(db_path) as store:
        events = [
            ToolCallEvent(
                session_id=f"s-{i % 3}",
                tool_name="search",
                call_hash=f"h-{i}",
                prompt_tokens=10,
                completion_tokens=5,
                cost_usd=0.001,
            )
            for i in range(30)
        ]
        await asyncio.gather(*(store.record_tool_call(e) for e in events))

        stats = await store.get_global_stats()
        assert stats.total_sessions == 3
        assert stats.total_tool_calls == 30
        assert stats.total_tokens == 450
        assert stats.total_spent_usd == pytest.approx(0.03)


def test_sync_helpers_missing_and_empty_db(tmp_path: Path) -> None:
    missing = tmp_path / "missing.db"
    stats = get_global_stats_sync(missing)
    assert stats.total_sessions == 0
    assert stats.loops_prevented == 0
    assert list_recent_trips_sync(missing) == []
    assert not missing.exists()

    init_path = tmp_path / "sub" / "fresh.db"
    init_db_sync(init_path)
    assert init_path.exists()
    assert get_global_stats_sync(init_path).total_tool_calls == 0
    assert list_recent_trips_sync(init_path) == []
