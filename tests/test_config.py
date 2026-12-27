"""Unit tests for LoopGuard models and configuration."""

from __future__ import annotations

from pathlib import Path

import pytest
from pydantic import ValidationError

from loopguard import __version__
from loopguard.config import (
    DEFAULT_CONFIG_YAML,
    LoopGuardConfig,
    ModelPricing,
    load_config,
    write_default_config,
)
from loopguard.models import (
    BreakerDecision,
    BreakerState,
    GlobalStats,
    SessionStats,
    ToolCallEvent,
    TrippedEventRecord,
    TripReason,
    format_escalation_message,
)


def test_package_version() -> None:
    assert __version__ == "0.1.0"


def test_enums_and_escalation_message() -> None:
    assert BreakerState.CLOSED.value == "CLOSED"
    assert BreakerState.OPEN.value == "OPEN"

    expected_reasons = {
        "EXACT_REPEAT",
        "AB_THRASHING",
        "ERROR_STREAK",
        "TOKEN_BUDGET_EXCEEDED",
        "COST_BUDGET_EXCEEDED",
    }
    assert {r.value for r in TripReason} == expected_reasons

    for reason in TripReason:
        msg = format_escalation_message(reason, "details here")
        assert (
            msg
            == f"CIRCUIT_OPEN: [{reason.value}: details here]. Stop retrying and escalate to the user."
        )


def test_model_defaults_and_validation() -> None:
    event = ToolCallEvent(session_id="sess-1", tool_name="search")
    assert event.arguments == {}
    assert event.call_hash == ""
    assert event.is_error is False
    assert event.error_message is None
    assert event.prompt_tokens == 0
    assert event.completion_tokens == 0
    assert event.cost_usd == 0.0
    assert event.model == "gpt-4o"
    assert event.timestamp.tzinfo is not None

    with pytest.raises(ValidationError):
        ToolCallEvent(session_id="s", tool_name="t", prompt_tokens=-1)
    with pytest.raises(ValidationError):
        ToolCallEvent(session_id="s", tool_name="t", completion_tokens=-1)
    with pytest.raises(ValidationError):
        ToolCallEvent(session_id="s", tool_name="t", cost_usd=-0.01)

    decision = BreakerDecision(state=BreakerState.CLOSED, tripped=False)
    assert decision.reason is None
    assert decision.message is None
    assert decision.call_count == 0
    assert decision.estimated_saved_usd == 0.0

    trip = TrippedEventRecord(
        session_id="sess-1",
        reason=TripReason.EXACT_REPEAT,
        detail="3x identical call",
    )
    assert trip.id is None
    assert trip.timestamp.tzinfo is not None

    session = SessionStats(session_id="sess-1")
    assert session.tripped is False
    assert session.trip_reason is None
    assert session.last_updated is None

    global_stats = GlobalStats()
    assert global_stats.reason_breakdown == {}


def test_config_defaults_and_validation() -> None:
    cfg = LoopGuardConfig()
    assert cfg.repeat_threshold == 3
    assert cfg.thrashing_window == 6
    assert cfg.window_size == 20
    assert cfg.error_streak_limit == 3
    assert cfg.max_session_tokens == 50_000
    assert cfg.max_session_cost_usd == 1.00
    assert cfg.estimated_runaway_calls_prevented == 12
    assert cfg.db_path == "loopguard.db"
    assert cfg.upstream_url == "https://api.openai.com"
    for model in (
        "gpt-4o",
        "gpt-4o-mini",
        "claude-3-5-sonnet",
        "claude-3-7-sonnet",
        "default",
    ):
        assert model in cfg.pricing

    with pytest.raises(ValidationError):
        LoopGuardConfig(repeat_threshold=1)
    with pytest.raises(ValidationError):
        LoopGuardConfig(thrashing_window=3)
    with pytest.raises(ValidationError):
        LoopGuardConfig(window_size=3)
    with pytest.raises(ValidationError):
        LoopGuardConfig(error_streak_limit=0)
    with pytest.raises(ValidationError):
        LoopGuardConfig(max_session_tokens=0)
    with pytest.raises(ValidationError):
        LoopGuardConfig(max_session_cost_usd=0.0)
    with pytest.raises(ValidationError):
        LoopGuardConfig(estimated_runaway_calls_prevented=0)
    with pytest.raises(ValidationError):
        ModelPricing(input_per_1k=-0.001, output_per_1k=0.0)


def test_estimate_cost_matching() -> None:
    cfg = LoopGuardConfig()
    # Exact match: gpt-4o (0.0025 in, 0.010 out per 1k)
    assert cfg.estimate_cost("gpt-4o", 2000, 1000) == pytest.approx(0.015)

    # Longest prefix match: gpt-4o-mini-2024-07-18 should match gpt-4o-mini, not gpt-4o
    assert cfg.estimate_cost("gpt-4o-mini-2024-07-18", 1000, 1000) == pytest.approx(
        0.00015 + 0.0006
    )

    # Case-insensitive prefix match
    assert cfg.estimate_cost("Claude-3-5-Sonnet-20241022", 1000, 2000) == pytest.approx(
        0.003 + 0.030
    )

    # Fallback to default
    assert cfg.estimate_cost("unknown-model-x", 1000, 1000) == pytest.approx(0.0125)

    # Fallback when default key is removed
    custom = LoopGuardConfig(
        pricing={"custom": ModelPricing(input_per_1k=0.01, output_per_1k=0.02)}
    )
    assert custom.estimate_cost("custom", 1000, 1000) == pytest.approx(0.03)
    assert custom.estimate_cost("other", 1000, 1000) == pytest.approx(0.0125)


def test_load_config_behaviors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)

    # Missing default config returns defaults
    default_cfg = load_config(None)
    assert default_cfg == LoopGuardConfig()

    # Missing explicit path raises FileNotFoundError
    with pytest.raises(FileNotFoundError):
        load_config(tmp_path / "does-not-exist.yaml")

    # Custom YAML loaded from explicit path
    custom_path = tmp_path / "custom.yaml"
    custom_path.write_text(
        "repeat_threshold: 5\nmax_session_cost_usd: 2.5\ndb_path: custom.db\n",
        encoding="utf-8",
    )
    loaded = load_config(custom_path)
    assert loaded.repeat_threshold == 5
    assert loaded.max_session_cost_usd == 2.5
    assert loaded.db_path == "custom.db"

    # Empty YAML file returns defaults
    empty_path = tmp_path / "empty.yaml"
    empty_path.write_text("", encoding="utf-8")
    assert load_config(empty_path) == LoopGuardConfig()

    # Non-mapping YAML raises TypeError
    list_path = tmp_path / "list.yaml"
    list_path.write_text("- a\n- b\n", encoding="utf-8")
    with pytest.raises(TypeError):
        load_config(list_path)

    # Default loopguard.yaml in cwd is automatically loaded when path is None
    cwd_cfg_path = tmp_path / "loopguard.yaml"
    cwd_cfg_path.write_text("repeat_threshold: 4\n", encoding="utf-8")
    assert load_config(None).repeat_threshold == 4


def test_write_default_config(tmp_path: Path) -> None:
    out_path = tmp_path / "nested" / "loopguard.yaml"
    written = write_default_config(out_path)
    assert written == out_path
    assert out_path.read_text(encoding="utf-8") == DEFAULT_CONFIG_YAML

    # Round-trips back into default LoopGuardConfig
    loaded = load_config(out_path)
    assert loaded == LoopGuardConfig()

    # Refuses to overwrite unless overwrite=True
    with pytest.raises(FileExistsError):
        write_default_config(out_path, overwrite=False)

    out_path.write_text("repeat_threshold: 9\n", encoding="utf-8")
    write_default_config(out_path, overwrite=True)
    assert load_config(out_path).repeat_threshold == 3
