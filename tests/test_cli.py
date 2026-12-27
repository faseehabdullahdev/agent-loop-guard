"""Unit tests for the LoopGuard Typer CLI."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import Any

import pytest
from rich.console import Console
from typer.testing import CliRunner

from loopguard import cli
from loopguard.config import DEFAULT_CONFIG_YAML, load_config
from loopguard.models import ToolCallEvent, TrippedEventRecord, TripReason
from loopguard.store import TelemetryStore, init_db_sync

runner = CliRunner()


def test_help_and_subcommand_help() -> None:
    root_result = runner.invoke(cli.app, ["--help"])
    assert root_result.exit_code == 0
    for cmd in ("init", "proxy", "simulate", "stats"):
        assert cmd in root_result.output

    for cmd in ("init", "proxy", "simulate", "stats"):
        sub_result = runner.invoke(cli.app, [cmd, "--help"])
        assert sub_result.exit_code == 0
        assert cmd in sub_result.output


def test_init_create_refuse_and_force_overwrite(tmp_path: Path) -> None:
    cfg_path = tmp_path / "custom" / "loopguard.yaml"

    create_res = runner.invoke(cli.app, ["init", "--output", str(cfg_path)])
    assert create_res.exit_code == 0
    assert cfg_path.exists()
    assert cfg_path.read_text(encoding="utf-8") == DEFAULT_CONFIG_YAML
    assert "LoopGuard Initialized" in create_res.output

    # Refuses overwrite without --force
    cfg_path.write_text("repeat_threshold: 9\n", encoding="utf-8")
    refuse_res = runner.invoke(cli.app, ["init", "-o", str(cfg_path)])
    assert refuse_res.exit_code != 0
    assert "already exists" in refuse_res.output.lower()
    assert load_config(cfg_path).repeat_threshold == 9

    # Overwrites with --force
    force_res = runner.invoke(cli.app, ["init", "-o", str(cfg_path), "--force"])
    assert force_res.exit_code == 0
    assert load_config(cfg_path).repeat_threshold == 3


def test_simulate_output_and_no_stray_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.chdir(tmp_path)
    result = runner.invoke(cli.app, ["simulate"])
    assert result.exit_code == 0

    output = result.output
    assert (
        "Without LoopGuard: 15 calls, $1.20 burned "
        "-> With LoopGuard: tripped at call #3, $0.18 spent" in output
    )
    assert "Without LoopGuard:" in output
    assert "With LoopGuard:" in output
    assert "tripped at call #3" in output
    assert "$1.20" in output
    assert "$0.18" in output
    assert "$1.02" in output
    assert "85.0%" in output
    assert "<10ms" in output
    assert "EXACT_REPEAT" in output

    assert not list(tmp_path.glob("*.db*"))


def test_stats_missing_and_empty_db(tmp_path: Path) -> None:
    missing_db = tmp_path / "missing.db"
    missing_res = runner.invoke(cli.app, ["stats", "--db", str(missing_db)])
    assert missing_res.exit_code == 0
    assert "no telemetry" in missing_res.output.lower()
    assert not missing_db.exists()

    empty_db = tmp_path / "empty.db"
    init_db_sync(empty_db)
    empty_res = runner.invoke(cli.app, ["stats", "--db", str(empty_db)])
    assert empty_res.exit_code == 0
    assert "empty" in empty_res.output.lower()


async def test_stats_populated_db(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cli, "console", Console(width=140))
    db_path = tmp_path / "telemetry.db"
    t0 = datetime(2026, 5, 1, 12, 0, tzinfo=UTC)

    async with TelemetryStore(db_path) as store:
        await store.record_tool_call(
            ToolCallEvent(
                session_id="sess-alpha",
                tool_name="fetch_doc",
                call_hash="h1",
                prompt_tokens=1000,
                completion_tokens=200,
                cost_usd=0.05,
                timestamp=t0,
            )
        )
        await store.record_tool_call(
            ToolCallEvent(
                session_id="sess-beta",
                tool_name="run_sql",
                call_hash="h2",
                is_error=True,
                prompt_tokens=500,
                completion_tokens=100,
                cost_usd=0.03,
                timestamp=t0 + timedelta(seconds=5),
            )
        )
        await store.record_trip(
            TrippedEventRecord(
                session_id="sess-alpha",
                reason=TripReason.EXACT_REPEAT,
                detail="3x identical fetch_doc",
                call_count=3,
                spent_usd=0.05,
                estimated_saved_usd=0.95,
                timestamp=t0 + timedelta(seconds=10),
            )
        )
        await store.record_trip(
            TrippedEventRecord(
                session_id="sess-beta",
                reason=TripReason.ERROR_STREAK,
                detail="3 consecutive SQL errors",
                call_count=4,
                spent_usd=0.03,
                estimated_saved_usd=0.60,
                timestamp=t0 + timedelta(seconds=20),
            )
        )

    result = runner.invoke(cli.app, ["stats", "--db", str(db_path), "--limit", "5"])
    assert result.exit_code == 0

    output = result.output
    assert "Total Sessions" in output
    assert "Tool Calls Inspected" in output
    assert "Loops Prevented" in output
    assert "Total Spent (USD)" in output
    assert "Estimated Saved (USD)" in output
    assert "$0.08" in output
    assert "$1.55" in output
    assert "EXACT_REPEAT" in output
    assert "ERROR_STREAK" in output
    assert "sess-alpha" in output
    assert "sess-beta" in output
    assert "3x identical fetch_doc" in output
    assert "3 consecutive SQL errors" in output


def test_proxy_wiring_and_overrides(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    cfg_path = tmp_path / "loopguard.yaml"
    cfg_path.write_text(
        "repeat_threshold: 4\n"
        "max_session_cost_usd: 2.50\n"
        "db_path: original.db\n"
        "upstream_url: https://original.example.com\n",
        encoding="utf-8",
    )
    override_db = tmp_path / "override.db"
    captured: dict[str, Any] = {}

    def fake_run(app: Any, host: str, port: int) -> None:
        captured["app"] = app
        captured["host"] = host
        captured["port"] = port

    monkeypatch.setattr(cli.uvicorn, "run", fake_run)

    result = runner.invoke(
        cli.app,
        [
            "proxy",
            "--host",
            "0.0.0.0",
            "--port",
            "9191",
            "--target",
            "http://127.0.0.1:9999",
            "--config",
            str(cfg_path),
            "--db",
            str(override_db),
        ],
    )
    assert result.exit_code == 0
    assert captured["host"] == "0.0.0.0"
    assert captured["port"] == 9191

    proxy_app = captured["app"]
    assert proxy_app.state.config.upstream_url == "http://127.0.0.1:9999"
    assert proxy_app.state.config.db_path == str(override_db)
    assert proxy_app.state.config.repeat_threshold == 4
    assert proxy_app.state.config.max_session_cost_usd == pytest.approx(2.50)
    assert proxy_app.state.store.db_path == str(override_db)

    assert "http://0.0.0.0:9191" in result.output
    assert "http://127.0.0.1:9999" in result.output
    assert "$2.50" in result.output


def test_proxy_missing_config_exits_nonzero(tmp_path: Path) -> None:
    missing_cfg = tmp_path / "nope.yaml"
    result = runner.invoke(cli.app, ["proxy", "--config", str(missing_cfg)])
    assert result.exit_code != 0
    assert "not found" in result.output.lower()
