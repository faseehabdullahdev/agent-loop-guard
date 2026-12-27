"""Unit tests for CircuitOpenError and the LoopGuard SDK."""

from __future__ import annotations

from pathlib import Path

import pytest

from loopguard.breaker import CircuitOpenError, LoopGuard
from loopguard.config import LoopGuardConfig
from loopguard.detector import LoopDetector
from loopguard.models import BreakerDecision, BreakerState, TripReason
from loopguard.store import TelemetryStore


def test_circuit_open_error_attributes() -> None:
    decision = BreakerDecision(
        state=BreakerState.OPEN,
        tripped=True,
        reason=TripReason.EXACT_REPEAT,
        message="CIRCUIT_OPEN: [EXACT_REPEAT: 3x repeat]. Stop retrying and escalate to the user.",
    )
    err = CircuitOpenError(decision)
    assert isinstance(err, RuntimeError)
    assert err.decision is decision
    assert str(err) == decision.message


def test_check_call_sync_and_raise_on_open() -> None:
    guard = LoopGuard(LoopGuardConfig(repeat_threshold=2))
    assert guard.check_call("s1", "search", {"q": "docs"}).state == BreakerState.CLOSED
    d2 = guard.check_call("s1", "search", {"q": "docs"})
    assert d2.tripped is True
    assert d2.reason == TripReason.EXACT_REPEAT

    with pytest.raises(CircuitOpenError) as exc_info:
        guard.check_call("s1", "search", {"q": "docs"}, raise_on_open=True)
    assert exc_info.value.decision.reason == TripReason.EXACT_REPEAT
    assert str(exc_info.value) == d2.message


async def test_acheck_call_persists_once_per_trip(tmp_path: Path) -> None:
    db_path = tmp_path / "breaker.db"
    async with TelemetryStore(db_path) as store:
        guard = LoopGuard(LoopGuardConfig(repeat_threshold=2), store=store)
        d1 = await guard.acheck_call(
            "s1",
            "lookup",
            {"id": 7},
            prompt_tokens=100,
            completion_tokens=50,
            model="gpt-4o",
        )
        assert not d1.tripped

        d2 = await guard.acheck_call(
            "s1",
            "lookup",
            {"id": 7},
            prompt_tokens=100,
            completion_tokens=50,
            model="gpt-4o",
        )
        assert d2.tripped is True
        assert d2.reason == TripReason.EXACT_REPEAT

        # Calling again while OPEN should not record a duplicate trip or add cost/tokens
        with pytest.raises(CircuitOpenError):
            await guard.acheck_call(
                "s1",
                "lookup",
                {"id": 7},
                prompt_tokens=999,
                completion_tokens=999,
                raise_on_open=True,
            )

        stats = await store.get_session_stats("s1")
        assert stats.call_count == 3
        assert stats.prompt_tokens == 200
        assert stats.completion_tokens == 100
        assert stats.tripped is True
        assert stats.trip_reason == TripReason.EXACT_REPEAT

        trips = await store.list_recent_trips(limit=10)
        assert len(trips) == 1
        assert trips[0].session_id == "s1"
        assert trips[0].reason == TripReason.EXACT_REPEAT


def test_sync_protect_message_raise_callable_session_and_exceptions() -> None:
    guard = LoopGuard(LoopGuardConfig(repeat_threshold=3, error_streak_limit=2))
    invocations = 0

    @guard.protect(session_id=lambda user_id, query: f"user-{user_id}", tool_name="web_search")
    def search(user_id: str, query: str) -> str:
        nonlocal invocations
        invocations += 1
        return f"result:{user_id}:{query}"

    assert search("42", "abc") == "result:42:abc"
    assert search("42", "abc") == "result:42:abc"
    tripped_msg = search("42", "abc")
    assert invocations == 2
    assert isinstance(tripped_msg, str)
    assert tripped_msg.startswith("CIRCUIT_OPEN: [EXACT_REPEAT: ")
    assert tripped_msg.endswith("]. Stop retrying and escalate to the user.")

    # Separate session resolved from callable still works
    assert search("99", "abc") == "result:99:abc"
    assert invocations == 3

    # raise_on_open=True raises CircuitOpenError
    @guard.protect("raise-sess", raise_on_open=True)
    def boom_repeat(x: int) -> int:
        return x * 2

    assert boom_repeat(1) == 2
    assert boom_repeat(1) == 2
    with pytest.raises(CircuitOpenError) as exc_info:
        boom_repeat(1)
    assert exc_info.value.decision.reason == TripReason.EXACT_REPEAT

    # Exceptions increment error_streak and are re-raised until tripped
    fail_calls = 0

    @guard.protect("err-sess")
    def flaky(step: int) -> str:
        nonlocal fail_calls
        fail_calls += 1
        raise ValueError(f"failed step {step}")

    with pytest.raises(ValueError, match="failed step 1"):
        flaky(1)
    with pytest.raises(ValueError, match="failed step 2"):
        flaky(2)

    msg = flaky(3)
    assert fail_calls == 2
    assert isinstance(msg, str)
    assert msg.startswith("CIRCUIT_OPEN: [ERROR_STREAK: ")

    guard.reset_session("err-sess")
    with pytest.raises(ValueError, match="failed step 4"):
        flaky(4)
    assert fail_calls == 3


async def test_async_protect_with_store_and_exceptions(tmp_path: Path) -> None:
    db_path = tmp_path / "async_protect.db"
    async with TelemetryStore(db_path) as store:
        guard = LoopGuard(
            LoopGuardConfig(repeat_threshold=2, error_streak_limit=2),
            store=store,
        )
        run_count = 0

        @guard.protect("async-s1")
        async def fetch_item(item_id: str) -> str:
            nonlocal run_count
            run_count += 1
            return f"item:{item_id}"

        assert await fetch_item("a") == "item:a"
        msg = await fetch_item("a")
        assert run_count == 1
        assert msg.startswith("CIRCUIT_OPEN: [EXACT_REPEAT: ")

        # Subsequent call returns OPEN message without duplicating trip record
        msg2 = await fetch_item("a")
        assert msg2 == msg

        # Async exception handling persists errors and trips ERROR_STREAK
        @guard.protect("async-err", raise_on_open=True)
        async def failing_tool(n: int) -> str:
            raise RuntimeError(f"boom {n}")

        with pytest.raises(RuntimeError, match="boom 1"):
            await failing_tool(1)
        with pytest.raises(RuntimeError, match="boom 2"):
            await failing_tool(2)
        with pytest.raises(CircuitOpenError) as exc_info:
            await failing_tool(3)
        assert exc_info.value.decision.reason == TripReason.ERROR_STREAK

        trips = await store.list_recent_trips(limit=10)
        assert len(trips) == 2
        assert {t.session_id for t in trips} == {"async-s1", "async-err"}
        err_stats = await store.get_session_stats("async-err")
        assert err_stats.error_count == 2
        assert err_stats.tripped is True


def test_loopguard_inherits_config_from_detector() -> None:
    custom_cfg = LoopGuardConfig(repeat_threshold=5)
    detector = LoopDetector(custom_cfg)
    guard = LoopGuard(detector=detector)
    assert guard.config is custom_cfg
    assert guard.detector is detector
