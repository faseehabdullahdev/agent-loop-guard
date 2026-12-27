"""Typer CLI with Rich terminal UX for LoopGuard."""

from __future__ import annotations

import time
from pathlib import Path

import typer
import uvicorn
from rich import box
from rich.columns import Columns
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

from loopguard.breaker import LoopGuard
from loopguard.config import LoopGuardConfig, load_config, write_default_config
from loopguard.proxy import create_proxy_app
from loopguard.store import get_global_stats_sync, list_recent_trips_sync

app = typer.Typer(
    name="loopguard",
    help="Local-first circuit breaker and cost ceiling proxy for runaway AI agent tool loops.",
    no_args_is_help=True,
)
console = Console()


def _format_usd(amount: float) -> str:
    return f"${amount:.2f}"


def _make_stat_card(label: str, value: str, border_style: str = "cyan") -> Panel:
    return Panel(
        f"[bold]{value}[/bold]",
        title=f"[dim]{label}[/dim]",
        border_style=border_style,
        box=box.ROUNDED,
        padding=(0, 2),
    )


@app.command("init")
def init_command(
    output: str = typer.Option(
        "loopguard.yaml",
        "--output",
        "-o",
        help="Path to write the default YAML configuration file.",
    ),
    force: bool = typer.Option(
        False,
        "--force",
        "-f",
        help="Overwrite the configuration file if it already exists.",
    ),
) -> None:
    """Generate a default loopguard.yaml configuration file."""
    try:
        written = write_default_config(output, overwrite=force)
    except FileExistsError:
        console.print(
            Panel(
                f"Config file already exists: [bold]{escape(str(output))}[/bold]\n"
                "Re-run with [bold]--force[/bold] to overwrite it.",
                title="Initialization Aborted",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from None

    console.print(
        Panel(
            f"Created default LoopGuard configuration at [bold]{escape(str(written))}[/bold]\n\n"
            "Next steps:\n"
            "  1. Run [bold]loopguard simulate[/bold] to preview loop interception and savings.\n"
            "  2. Run [bold]loopguard proxy[/bold] to start the local circuit breaker proxy.",
            title="LoopGuard Initialized",
            border_style="green",
        )
    )


@app.command("proxy")
def proxy_command(
    port: int = typer.Option(8787, "--port", "-p", help="Local port to bind the proxy server."),
    host: str = typer.Option("127.0.0.1", "--host", help="Local host interface to bind."),
    target: str | None = typer.Option(
        None,
        "--target",
        "-t",
        help="Upstream OpenAI-compatible API base URL.",
    ),
    config_path: str | None = typer.Option(
        None,
        "--config",
        "-c",
        help="Optional path to a LoopGuard YAML configuration file.",
    ),
    db: str | None = typer.Option(
        None,
        "--db",
        help="Optional SQLite telemetry DB path overriding config db_path.",
    ),
) -> None:
    """Start the local OpenAI-compatible LoopGuard circuit breaker proxy."""
    try:
        config = load_config(config_path)
    except (FileNotFoundError, TypeError, ValueError) as exc:
        console.print(
            Panel(
                escape(str(exc)),
                title="Configuration Error",
                border_style="red",
            )
        )
        raise typer.Exit(code=1) from None

    updates: dict[str, str] = {}
    if target is not None:
        updates["upstream_url"] = target
    if db is not None:
        updates["db_path"] = db
    if updates:
        config = config.model_copy(update=updates)

    proxy_app = create_proxy_app(config=config)

    listen_url = f"http://{host}:{port}"
    details = (
        f"[bold]Listen URL:[/bold]       {escape(listen_url)}\n"
        f"[bold]Target URL:[/bold]       {escape(config.upstream_url)}\n"
        f"[bold]Telemetry DB:[/bold]     {escape(config.db_path)}\n"
        f"[bold]Repeat Threshold:[/bold] {config.repeat_threshold} identical calls\n"
        f"[bold]Budget Ceiling:[/bold]   {_format_usd(config.max_session_cost_usd)} "
        f"/ {config.max_session_tokens:,} tokens"
    )
    console.print(
        Panel(
            details,
            title="LoopGuard Proxy",
            border_style="cyan",
            box=box.ROUNDED,
        )
    )

    uvicorn.run(proxy_app, host=host, port=port)


@app.command("simulate")
def simulate_command() -> None:
    """Run an in-memory runaway agent benchmark comparing cost with and without LoopGuard."""
    planned_calls = 15
    model = "gpt-4o"
    tool_name = "fetch_invoice"
    tool_args = {"invoice_id": "INV-4092", "retry": True}
    session_id = "sim-runaway-agent"

    # Under default gpt-4o pricing ($0.0025/1K input, $0.010/1K output):
    # - Full call: 20,000 prompt + 3,000 completion = $0.05 + $0.03 = $0.08 exact.
    # - Intercepted trip call: 8,000 prompt + 0 completion = $0.02 exact.
    #   Calls 1-2 execute ($0.16); call 3 trips before executing ($0.02) => $0.18 total.
    full_prompt_tokens = 20_000
    full_completion_tokens = 3_000
    trip_prompt_tokens = 8_000
    trip_completion_tokens = 0

    config = LoopGuardConfig(
        repeat_threshold=3,
        max_session_tokens=500_000,
        max_session_cost_usd=10.0,
    )
    guard = LoopGuard(config=config, store=None)

    per_call_cost = config.estimate_cost(model, full_prompt_tokens, full_completion_tokens)
    baseline_cost = planned_calls * per_call_cost

    tripped_at: int | None = None
    trip_reason = ""
    final_decision = None
    latencies_ms: list[float] = []

    for call_idx in range(1, planned_calls + 1):
        current = guard.detector.get_state(session_id)
        if current.tripped:
            prompt_toks = 0
            comp_toks = 0
        elif call_idx == config.repeat_threshold:
            prompt_toks = trip_prompt_tokens
            comp_toks = trip_completion_tokens
        else:
            prompt_toks = full_prompt_tokens
            comp_toks = full_completion_tokens

        t0 = time.perf_counter()
        decision = guard.check_call(
            session_id,
            tool_name,
            tool_args,
            prompt_tokens=prompt_toks,
            completion_tokens=comp_toks,
            model=model,
        )
        latencies_ms.append((time.perf_counter() - t0) * 1000.0)
        final_decision = decision

        if decision.tripped and tripped_at is None:
            tripped_at = call_idx
            trip_reason = decision.reason.value if decision.reason else "UNKNOWN"

    assert final_decision is not None
    spent_with_guard = final_decision.total_cost_usd
    saved_usd = max(0.0, baseline_cost - spent_with_guard)
    savings_pct = (saved_usd / baseline_cost * 100.0) if baseline_cost > 0 else 0.0
    avg_overhead_ms = sum(latencies_ms) / len(latencies_ms) if latencies_ms else 0.0
    overhead_badge = (
        "[bold green]<10ms[/bold green]" if avg_overhead_ms < 10.0 else "[yellow]>=10ms[/yellow]"
    )

    tripped_label = f"call #{tripped_at}" if tripped_at is not None else "never"

    table = Table(
        title="Runaway Agent Loop Simulation (In-Memory)",
        box=box.ROUNDED,
        show_header=True,
        header_style="bold cyan",
    )
    table.add_column("Metric", style="bold")
    table.add_column("Without LoopGuard", justify="right", style="red")
    table.add_column("With LoopGuard", justify="right", style="green")

    table.add_row("Planned / Executed Calls", f"{planned_calls}", f"{tripped_at or planned_calls}")
    table.add_row("Cost Per Full Call", _format_usd(per_call_cost), _format_usd(per_call_cost))
    table.add_row(
        "Circuit Breaker Status",
        "Not Protected",
        f"Tripped at {tripped_label} ({trip_reason})",
    )
    table.add_row("Total Spend (USD)", _format_usd(baseline_cost), _format_usd(spent_with_guard))
    table.add_row("Dollars Saved (USD)", "$0.00", f"{_format_usd(saved_usd)} ({savings_pct:.1f}%)")
    table.add_row(
        "Avg Interception Overhead",
        "N/A",
        f"{avg_overhead_ms:.3f} ms {overhead_badge}",
    )

    console.print(table)
    headline = (
        f"Without LoopGuard: {planned_calls} calls, {_format_usd(baseline_cost)} burned "
        f"-> With LoopGuard: tripped at {tripped_label}, {_format_usd(spent_with_guard)} spent"
    )
    console.print(headline, style="bold", soft_wrap=True)
    console.print(
        Panel(
            f"Saved: [bold green]{_format_usd(saved_usd)}[/bold green] "
            f"([bold green]{savings_pct:.1f}%[/bold green])  |  "
            f"Avg overhead: [bold]{avg_overhead_ms:.3f} ms[/bold] {overhead_badge}\n"
            f"Model pricing: {model} (in-memory only, no database written)",
            title="Cost-Savings Summary",
            border_style="green",
            box=box.ROUNDED,
        )
    )


@app.command("stats")
def stats_command(
    db: str = typer.Option(
        "loopguard.db",
        "--db",
        help="Path to the LoopGuard SQLite telemetry database.",
    ),
    limit: int = typer.Option(
        10,
        "--limit",
        help="Maximum number of recent tripped events to display.",
    ),
) -> None:
    """Show LoopGuard telemetry statistics and recent tripped events."""
    db_path = Path(db)
    if not db_path.exists():
        console.print(
            Panel(
                f"No telemetry database found at [bold]{escape(str(db_path))}[/bold].\n"
                "Start the proxy with [bold]loopguard proxy[/bold] or run "
                "[bold]loopguard simulate[/bold] to see LoopGuard in action.",
                title="No Telemetry Yet",
                border_style="yellow",
            )
        )
        return

    global_stats = get_global_stats_sync(db_path)
    recent_trips = list_recent_trips_sync(db_path, limit=limit)

    if (
        global_stats.total_sessions == 0
        and global_stats.total_tool_calls == 0
        and global_stats.loops_prevented == 0
    ):
        console.print(
            Panel(
                f"Database [bold]{escape(str(db_path))}[/bold] exists but contains no "
                "recorded sessions or loop trips yet.",
                title="Empty Telemetry Database",
                border_style="yellow",
            )
        )
        return

    cards = [
        _make_stat_card("Total Sessions", f"{global_stats.total_sessions:,}", "cyan"),
        _make_stat_card("Tool Calls Inspected", f"{global_stats.total_tool_calls:,}", "blue"),
        _make_stat_card("Loops Prevented", f"{global_stats.loops_prevented:,}", "magenta"),
        _make_stat_card("Total Spent (USD)", _format_usd(global_stats.total_spent_usd), "yellow"),
        _make_stat_card(
            "Estimated Saved (USD)",
            _format_usd(global_stats.estimated_saved_usd),
            "green",
        ),
    ]
    console.print(Panel(f"Telemetry source: [bold]{escape(str(db_path))}[/bold]", box=box.SIMPLE))
    console.print(Columns(cards, equal=True, expand=True))

    if global_stats.reason_breakdown:
        breakdown_table = Table(
            title="Trips by Reason",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
        )
        breakdown_table.add_column("Trip Reason", style="bold")
        breakdown_table.add_column("Count", justify="right")
        for reason, count in sorted(
            global_stats.reason_breakdown.items(),
            key=lambda item: (-item[1], item[0]),
        ):
            breakdown_table.add_row(reason, str(count))
        console.print(breakdown_table)

    if recent_trips:
        trips_table = Table(
            title=f"Recent Tripped Events (showing up to {limit})",
            box=box.ROUNDED,
            show_header=True,
            header_style="bold cyan",
        )
        trips_table.add_column("Time (UTC)", style="dim")
        trips_table.add_column("Session", style="bold")
        trips_table.add_column("Reason", style="red")
        trips_table.add_column("Calls", justify="right")
        trips_table.add_column("Spent", justify="right")
        trips_table.add_column("Saved", justify="right", style="green")
        trips_table.add_column("Detail")

        for trip in recent_trips:
            ts = trip.timestamp.strftime("%Y-%m-%d %H:%M:%S")
            trips_table.add_row(
                ts,
                escape(trip.session_id),
                trip.reason.value,
                str(trip.call_count),
                _format_usd(trip.spent_usd),
                _format_usd(trip.estimated_saved_usd),
                escape(trip.detail),
            )
        console.print(trips_table)
