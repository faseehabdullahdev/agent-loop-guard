"""Unit tests for canonical tool call hashing and LoopDetector."""

from __future__ import annotations

import time

import pytest

from loopguard.config import LoopGuardConfig
from loopguard.detector import LoopDetector, canonical_call_hash, canonicalize_value
from loopguard.models import BreakerState, TripReason


def test_canonicalize_value_types_and_normalization() -> None:
    assert canonicalize_value(None) is None
    assert canonicalize_value(True) is True
    assert canonicalize_value(False) is False
    assert canonicalize_value(1) == 1
    assert type(canonicalize_value(1.0)) is int
    assert canonicalize_value(1.0) == 1
    assert canonicalize_value(-0.0) == 0
    assert type(canonicalize_value(-0.0)) is int
    assert canonicalize_value(1.5) == 1.5
    assert canonicalize_value("  hello world  ") == "hello world"
    assert canonicalize_value({"b": "  x ", "a": (1.0, 2)}) == {"a": [1, 2], "b": "x"}
    assert canonicalize_value({3, 1, 2}) == [1, 2, 3]


def test_canonical_call_hash_normalization() -> None:
    # Dict key order and whitespace normalization
    h1 = canonical_call_hash("  search ", {"b": 2, "a": " hello "})
    h2 = canonical_call_hash("search", {"a": "hello", "b": 2})
    assert h1 == h2

    # JSON string vs dict and nested arrays
    h_json_obj = canonical_call_hash("search", '  {"a": "hello", "b": 2.0}  ')
    assert h_json_obj == h1

    h_arr_1 = canonical_call_hash("batch", [1, {"y": 2.0, "x": " ok "}])
    h_arr_2 = canonical_call_hash("batch", '[{"x":"ok","y":2}]')
    assert h_arr_1 != h_arr_2  # Different structure
    h_arr_3 = canonical_call_hash("batch", '[1, {"x":"ok","y":2}]')
    assert h_arr_1 == h_arr_3

    # Malformed JSON string falls back safely with whitespace normalization
    h_bad_1 = canonical_call_hash("raw", "{broken   json\n  here}")
    h_bad_2 = canonical_call_hash("raw", "{broken json here}")
    assert h_bad_1 == h_bad_2

    # Float/int equivalence vs bool distinction
    assert canonical_call_hash("calc", {"n": 1}) == canonical_call_hash("calc", {"n": 1.0})
    assert canonical_call_hash("calc", {"n": 0}) == canonical_call_hash("calc", {"n": -0.0})
    assert canonical_call_hash("calc", {"n": 1}) != canonical_call_hash("calc", {"n": 1.5})
    assert canonical_call_hash("calc", {"flag": True}) != canonical_call_hash("calc", {"flag": 1})
    assert canonical_call_hash("calc", {"flag": False}) != canonical_call_hash("calc", {"flag": 0})
    assert canonical_call_hash("calc", {"flag": True}) != canonical_call_hash("calc", {"flag": 1.0})


def test_exact_repeat_trips_and_stays_open() -> None:
    cfg = LoopGuardConfig(repeat_threshold=3, window_size=10)
    detector = LoopDetector(cfg)

    d1 = detector.evaluate_call("s1", "fetch", {"url": "https://a.test", "retry": 1})
    assert d1.state == BreakerState.CLOSED
    assert d1.tripped is False

    # Semantically identical via key order, float/int, and JSON string
    d2 = detector.evaluate_call("s1", " fetch ", '{"retry": 1.0, "url": " https://a.test "}')
    assert d2.state == BreakerState.CLOSED
    assert d2.tripped is False

    d3 = detector.evaluate_call("s1", "fetch", {"url": "https://a.test", "retry": 1})
    assert d3.state == BreakerState.OPEN
    assert d3.tripped is True
    assert d3.reason == TripReason.EXACT_REPEAT
    assert d3.message is not None
    assert d3.message.startswith("CIRCUIT_OPEN: [EXACT_REPEAT: ")
    assert d3.message.endswith("]. Stop retrying and escalate to the user.")
    assert d3.call_count == 3
    assert d3.estimated_saved_usd > 0.0

    # Subsequent calls remain OPEN immediately without incrementing call_count
    d4 = detector.evaluate_call("s1", "other_tool", {"x": 99})
    assert d4.state == BreakerState.OPEN
    assert d4.tripped is True
    assert d4.reason == TripReason.EXACT_REPEAT
    assert d4.call_count == 3


def test_exact_repeat_respects_rolling_window() -> None:
    cfg = LoopGuardConfig(repeat_threshold=3, window_size=4, thrashing_window=4)
    detector = LoopDetector(cfg)

    assert not detector.evaluate_call("s1", "a", {"i": 1}).tripped
    assert not detector.evaluate_call("s1", "b", {"i": 2}).tripped
    assert not detector.evaluate_call("s1", "c", {"i": 3}).tripped
    assert not detector.evaluate_call("s1", "d", {"i": 4}).tripped
    assert not detector.evaluate_call("s1", "a", {"i": 1}).tripped  # First "a" already evicted
    assert not detector.evaluate_call("s1", "e", {"i": 5}).tripped
    assert not detector.evaluate_call("s1", "f", {"i": 6}).tripped
    assert not detector.evaluate_call("s1", "a", {"i": 1}).tripped


def test_ab_thrashing_detection() -> None:
    cfg = LoopGuardConfig(repeat_threshold=4, thrashing_window=6, window_size=10)
    detector = LoopDetector(cfg)

    assert not detector.evaluate_call("s1", "read_file", {"p": "a.py"}).tripped
    assert not detector.evaluate_call("s1", "write_file", {"p": "a.py"}).tripped
    assert not detector.evaluate_call("s1", "read_file", {"p": "a.py"}).tripped
    d4 = detector.evaluate_call("s1", "write_file", {"p": "a.py"})
    assert d4.state == BreakerState.OPEN
    assert d4.tripped is True
    assert d4.reason == TripReason.AB_THRASHING
    assert d4.message is not None
    assert d4.message.startswith("CIRCUIT_OPEN: [AB_THRASHING: ")
    assert d4.message.endswith("]. Stop retrying and escalate to the user.")
    assert "read_file" in d4.message
    assert "write_file" in d4.message

    # Same tool alternating different args also trips AB_THRASHING
    detector.reset_session("s2")
    assert not detector.evaluate_call("s2", "search", {"q": "alpha"}).tripped
    assert not detector.evaluate_call("s2", "search", {"q": "beta"}).tripped
    assert not detector.evaluate_call("s2", "search", {"q": "alpha"}).tripped
    assert detector.evaluate_call("s2", "search", {"q": "beta"}).reason == TripReason.AB_THRASHING

    # A -> B -> C -> A -> B is not a period-2 cycle
    detector.reset_session("s3")
    for name in ("a", "b", "c", "a", "b"):
        assert not detector.evaluate_call("s3", name, {}).tripped


def test_error_streak_detection_and_reset() -> None:
    cfg = LoopGuardConfig(error_streak_limit=3, repeat_threshold=10)
    detector = LoopDetector(cfg)

    assert not detector.evaluate_call("s1", "t1", {"i": 1}, is_error=True).tripped
    assert not detector.evaluate_call("s1", "t2", {"i": 2}, is_error=True).tripped
    # is_error=None preserves current streak
    assert not detector.evaluate_call("s1", "t3", {"i": 3}, is_error=None).tripped
    # Success resets streak to 0
    assert not detector.evaluate_call("s1", "t4", {"i": 4}, is_error=False).tripped
    assert not detector.evaluate_call("s1", "t5", {"i": 5}, is_error=True).tripped
    assert not detector.evaluate_call("s1", "t6", {"i": 6}, is_error=True).tripped
    d = detector.evaluate_call("s1", "t7", {"i": 7}, is_error=True)
    assert d.state == BreakerState.OPEN
    assert d.reason == TripReason.ERROR_STREAK
    assert d.message is not None
    assert d.message.startswith("CIRCUIT_OPEN: [ERROR_STREAK: ")
    assert d.message.endswith("]. Stop retrying and escalate to the user.")

    # record_error_outcome updates streak without inflating call_count
    detector.record_error_outcome("s2", "api", is_error=True)
    detector.record_error_outcome("s2", "api", is_error=True)
    d_err = detector.record_error_outcome("s2", "api", is_error=True)
    assert d_err.tripped is True
    assert d_err.reason == TripReason.ERROR_STREAK
    assert d_err.call_count == 0


def test_token_and_cost_budgets_and_priority() -> None:
    # Token budget exceeded
    tok_cfg = LoopGuardConfig(max_session_tokens=100, max_session_cost_usd=100.0)
    tok_det = LoopDetector(tok_cfg)
    assert not tok_det.evaluate_call("s1", "t1", {}, prompt_tokens=40, completion_tokens=20).tripped
    d_tok = tok_det.evaluate_call(
        "s1", "t1", {}, prompt_tokens=30, completion_tokens=20, is_error=True
    )
    assert d_tok.reason == TripReason.TOKEN_BUDGET_EXCEEDED
    assert d_tok.total_tokens == 110
    assert d_tok.message is not None
    assert d_tok.message.startswith("CIRCUIT_OPEN: [TOKEN_BUDGET_EXCEEDED: ")

    # Cost budget exceeded via config.estimate_cost (gpt-4o: 0.0025/1k in, 0.010/1k out)
    cost_cfg = LoopGuardConfig(max_session_tokens=1_000_000, max_session_cost_usd=0.05)
    cost_det = LoopDetector(cost_cfg)
    d_ok = cost_det.evaluate_call(
        "s2", "t1", {"i": 1}, prompt_tokens=2000, completion_tokens=2000, model="gpt-4o"
    )
    assert not d_ok.tripped
    assert d_ok.total_cost_usd == pytest.approx(0.025)
    d_cost = cost_det.evaluate_call(
        "s2", "t2", {"i": 2}, prompt_tokens=4000, completion_tokens=2000, model="gpt-4o"
    )
    assert d_cost.reason == TripReason.COST_BUDGET_EXCEEDED
    assert d_cost.total_cost_usd == pytest.approx(0.055)
    assert d_cost.message is not None
    assert d_cost.message.startswith("CIRCUIT_OPEN: [COST_BUDGET_EXCEEDED: ")

    # record_usage trips without modifying call_count
    d_usage = cost_det.record_usage("s3", 1000, 1000, cost_usd=0.06)
    assert d_usage.reason == TripReason.COST_BUDGET_EXCEEDED
    assert d_usage.call_count == 0

    # Error streak takes priority over exact repeat on same call
    prio_det = LoopDetector(LoopGuardConfig(repeat_threshold=2, error_streak_limit=2))
    assert not prio_det.evaluate_call("sp", "same", {}, is_error=True).tripped
    assert prio_det.evaluate_call("sp", "same", {}, is_error=True).reason == TripReason.ERROR_STREAK


def test_record_call_false_and_session_isolation_and_reset() -> None:
    detector = LoopDetector(LoopGuardConfig(repeat_threshold=2))
    assert not detector.evaluate_call("s1", "ping", {"v": 1}).tripped

    preview = detector.evaluate_call("s1", "ping", {"v": 1}, record_call=False)
    assert preview.tripped is True
    assert preview.reason == TripReason.EXACT_REPEAT
    # Underlying session state must remain CLOSED
    state = detector.get_state("s1")
    assert state.state == BreakerState.CLOSED
    assert state.call_count == 1

    # Different session is unaffected
    assert not detector.evaluate_call("s2", "ping", {"v": 1}).tripped

    # Unknown session is CLOSED
    assert detector.get_state("missing").state == BreakerState.CLOSED

    # Real call trips s1; reset_session clears it
    assert detector.evaluate_call("s1", "ping", {"v": 1}).tripped is True
    detector.reset_session("s1")
    assert detector.get_state("s1").state == BreakerState.CLOSED
    assert detector.get_state("s1").call_count == 0


def test_detector_latency_under_1ms() -> None:
    detector = LoopDetector(LoopGuardConfig(repeat_threshold=1000, thrashing_window=6))
    start = time.perf_counter()
    for i in range(1000):
        detector.evaluate_call(f"perf-{i % 10}", f"tool_{i % 5}", {"idx": i, "nested": {"k": "v"}})
    elapsed_ms = (time.perf_counter() - start) * 1000.0
    assert (elapsed_ms / 1000.0) < 1.0
