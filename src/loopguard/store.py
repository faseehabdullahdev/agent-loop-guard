"""SQLite telemetry store (aiosqlite + sync sqlite3 CLI helpers)."""

from __future__ import annotations

import asyncio
import json
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path
from types import TracebackType
from typing import Any, Self

import aiosqlite

from loopguard.models import (
    GlobalStats,
    SessionStats,
    ToolCallEvent,
    TrippedEventRecord,
    TripReason,
)

SCHEMA_SQL = """
CREATE TABLE IF NOT EXISTS sessions (
    session_id TEXT PRIMARY KEY,
    call_count INTEGER NOT NULL DEFAULT 0,
    error_count INTEGER NOT NULL DEFAULT 0,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    total_cost_usd REAL NOT NULL DEFAULT 0.0,
    tripped INTEGER NOT NULL DEFAULT 0,
    trip_reason TEXT,
    estimated_saved_usd REAL NOT NULL DEFAULT 0.0,
    last_updated TEXT
);

CREATE TABLE IF NOT EXISTS tool_calls (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    tool_name TEXT NOT NULL,
    call_hash TEXT NOT NULL,
    args_preview TEXT NOT NULL,
    is_error INTEGER NOT NULL DEFAULT 0,
    error_message TEXT,
    prompt_tokens INTEGER NOT NULL DEFAULT 0,
    completion_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd REAL NOT NULL DEFAULT 0.0,
    model TEXT NOT NULL,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions (session_id)
);

CREATE TABLE IF NOT EXISTS tripped_events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    session_id TEXT NOT NULL,
    reason TEXT NOT NULL,
    detail TEXT NOT NULL,
    call_count INTEGER NOT NULL DEFAULT 0,
    spent_usd REAL NOT NULL DEFAULT 0.0,
    estimated_saved_usd REAL NOT NULL DEFAULT 0.0,
    timestamp TEXT NOT NULL,
    FOREIGN KEY (session_id) REFERENCES sessions (session_id)
);

CREATE INDEX IF NOT EXISTS idx_tool_calls_session ON tool_calls (session_id);
CREATE INDEX IF NOT EXISTS idx_tool_calls_hash ON tool_calls (call_hash);
CREATE INDEX IF NOT EXISTS idx_tripped_events_session ON tripped_events (session_id);
CREATE INDEX IF NOT EXISTS idx_tripped_events_timestamp ON tripped_events (timestamp);
"""

_SENSITIVE_KEY_PARTS = (
    "api_key",
    "apikey",
    "x-api-key",
    "authorization",
    "auth_token",
    "access_token",
    "refresh_token",
    "secret",
    "password",
    "passwd",
    "credential",
    "bearer",
)

_SECRET_VALUE_PATTERNS = (
    re.compile(
        r"(?i)[\"']?\bauthorization[\"']?\s*[:=]\s*[\"']?(?:(?:bearer|basic|token)\s+)?"
        r"([^\s\"',;}\]]+)"
    ),
    re.compile(r"(?i)\bbearer\s+[A-Za-z0-9._\-+/=]+"),
    re.compile(
        r"(?i)(?:[\"']?(?:x-api-key|api[-_]?key|auth[_-]?token|access[_-]?token|"
        r"refresh[_-]?token|password|passwd|client[_-]?secret|secret)[\"']?)"
        r"\s*[:=]\s*(?:\"[^\"]*\"|'[^']*'|\"[^\"]*$|'[^']*$|[^\s\",;}\]]+)"
    ),
    re.compile(r"\bsk-[A-Za-z0-9_\-]{6,}"),
    re.compile(r"\bgh[pousr]_[A-Za-z0-9_]{8,}"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"\bAIza[0-9A-Za-z_\-]{20,}"),
)


def _is_sensitive_key(key: Any) -> bool:
    key_str = str(key).lower().replace("-", "_")
    return any(part.replace("-", "_") in key_str for part in _SENSITIVE_KEY_PARTS)


def _redact_string(value: str, extra_secrets: tuple[str, ...] = ()) -> str:
    redacted = value
    for secret in sorted(
        (s for s in extra_secrets if s and len(s) >= 6),
        key=len,
        reverse=True,
    ):
        redacted = redacted.replace(secret, "[REDACTED]")
    for pattern in _SECRET_VALUE_PATTERNS:
        redacted = pattern.sub("[REDACTED]", redacted)
    return redacted


def _sanitize_value(
    value: Any,
    *,
    parse_json_strings: bool = True,
    extra_secrets: tuple[str, ...] = (),
    _depth: int = 0,
) -> Any:
    if isinstance(value, dict):
        return {
            str(k): (
                "[REDACTED]"
                if _is_sensitive_key(k)
                else _sanitize_value(
                    v,
                    parse_json_strings=parse_json_strings,
                    extra_secrets=extra_secrets,
                    _depth=_depth + 1,
                )
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [
            _sanitize_value(
                item,
                parse_json_strings=parse_json_strings,
                extra_secrets=extra_secrets,
                _depth=_depth + 1,
            )
            for item in value
        ]
    if isinstance(value, str):
        if parse_json_strings and _depth < 8:
            stripped = value.strip()
            if stripped.startswith(("{", "[")):
                try:
                    parsed = json.loads(stripped)
                except (json.JSONDecodeError, ValueError):
                    pass
                else:
                    return _sanitize_value(
                        parsed,
                        parse_json_strings=True,
                        extra_secrets=extra_secrets,
                        _depth=_depth + 1,
                    )
        return _redact_string(value, extra_secrets=extra_secrets)
    return value


def _sanitize_args_preview(arguments: Any, max_len: int = 256) -> str:
    sanitized = _sanitize_value(arguments, parse_json_strings=True)
    serialized = json.dumps(sanitized, sort_keys=True, default=str)
    if len(serialized) > max_len:
        return serialized[: max_len - 3] + "..."
    return serialized


def _to_iso(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt.astimezone(UTC).isoformat()


def _parse_dt(raw: str | None) -> datetime | None:
    if raw is None:
        return None
    dt = datetime.fromisoformat(raw)
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=UTC)
    return dt


def _prepare_db_parent(db_path: str | Path) -> None:
    path_str = str(db_path)
    if path_str != ":memory:":
        Path(path_str).parent.mkdir(parents=True, exist_ok=True)


class TelemetryStore:
    """Async SQLite store for tool call telemetry and circuit breaker trip events."""

    def __init__(self, db_path: str | Path = "loopguard.db") -> None:
        self.db_path = str(db_path)
        self._conn: aiosqlite.Connection | None = None
        self._lock = asyncio.Lock()

    async def __aenter__(self) -> Self:
        await self.init_db()
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        await self.close()

    async def _get_conn(self) -> aiosqlite.Connection:
        if self._conn is None:
            await self.init_db()
        assert self._conn is not None
        return self._conn

    async def init_db(self) -> None:
        """Open the SQLite connection, enable WAL mode, and initialize schema."""
        async with self._lock:
            if self._conn is None:
                _prepare_db_parent(self.db_path)
                conn = await aiosqlite.connect(self.db_path)
                conn.row_factory = aiosqlite.Row
                await conn.execute("PRAGMA journal_mode=WAL;")
                await conn.execute("PRAGMA busy_timeout=5000;")
                await conn.execute("PRAGMA foreign_keys=ON;")
                await conn.executescript(SCHEMA_SQL)
                await conn.commit()
                self._conn = conn

    async def record_tool_call(self, event: ToolCallEvent) -> None:
        """Persist a tool call event and update session aggregates atomically."""
        conn = await self._get_conn()
        total_tokens = event.prompt_tokens + event.completion_tokens
        ts_iso = _to_iso(event.timestamp)
        args_preview = _sanitize_args_preview(event.arguments)
        err_msg = _redact_string(event.error_message) if event.error_message is not None else None
        is_err_int = 1 if event.is_error else 0

        async with self._lock:
            try:
                await conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id,
                        call_count,
                        error_count,
                        prompt_tokens,
                        completion_tokens,
                        total_tokens,
                        total_cost_usd,
                        last_updated
                    )
                    VALUES (?, 1, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        call_count = call_count + 1,
                        error_count = error_count + excluded.error_count,
                        prompt_tokens = prompt_tokens + excluded.prompt_tokens,
                        completion_tokens = completion_tokens + excluded.completion_tokens,
                        total_tokens = total_tokens + excluded.total_tokens,
                        total_cost_usd = total_cost_usd + excluded.total_cost_usd,
                        last_updated = excluded.last_updated
                    """,
                    (
                        event.session_id,
                        is_err_int,
                        event.prompt_tokens,
                        event.completion_tokens,
                        total_tokens,
                        event.cost_usd,
                        ts_iso,
                    ),
                )
                await conn.execute(
                    """
                    INSERT INTO tool_calls (
                        session_id,
                        tool_name,
                        call_hash,
                        args_preview,
                        is_error,
                        error_message,
                        prompt_tokens,
                        completion_tokens,
                        cost_usd,
                        model,
                        timestamp
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        event.session_id,
                        event.tool_name,
                        event.call_hash,
                        args_preview,
                        is_err_int,
                        err_msg,
                        event.prompt_tokens,
                        event.completion_tokens,
                        event.cost_usd,
                        event.model,
                        ts_iso,
                    ),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def record_trip(self, record: TrippedEventRecord) -> None:
        """Persist a circuit breaker trip event and mark the session as tripped."""
        conn = await self._get_conn()
        ts_iso = _to_iso(record.timestamp)
        detail = _redact_string(record.detail)

        async with self._lock:
            try:
                await conn.execute(
                    """
                    INSERT INTO sessions (
                        session_id,
                        tripped,
                        trip_reason,
                        estimated_saved_usd,
                        last_updated
                    )
                    VALUES (?, 1, ?, ?, ?)
                    ON CONFLICT(session_id) DO UPDATE SET
                        tripped = 1,
                        trip_reason = excluded.trip_reason,
                        estimated_saved_usd = MAX(estimated_saved_usd, excluded.estimated_saved_usd),
                        last_updated = excluded.last_updated
                    """,
                    (
                        record.session_id,
                        record.reason.value,
                        record.estimated_saved_usd,
                        ts_iso,
                    ),
                )
                await conn.execute(
                    """
                    INSERT INTO tripped_events (
                        session_id,
                        reason,
                        detail,
                        call_count,
                        spent_usd,
                        estimated_saved_usd,
                        timestamp
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        record.session_id,
                        record.reason.value,
                        detail,
                        record.call_count,
                        record.spent_usd,
                        record.estimated_saved_usd,
                        ts_iso,
                    ),
                )
                await conn.commit()
            except Exception:
                await conn.rollback()
                raise

    async def get_session_stats(self, session_id: str) -> SessionStats:
        """Return aggregated telemetry stats for a single session."""
        conn = await self._get_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT
                    session_id,
                    call_count,
                    error_count,
                    prompt_tokens,
                    completion_tokens,
                    total_tokens,
                    total_cost_usd,
                    tripped,
                    trip_reason,
                    estimated_saved_usd,
                    last_updated
                FROM sessions
                WHERE session_id = ?
                """,
                (session_id,),
            )
            row = await cursor.fetchone()
            await cursor.close()

        if row is None:
            return SessionStats(session_id=session_id)

        trip_reason = TripReason(row["trip_reason"]) if row["trip_reason"] else None
        return SessionStats(
            session_id=row["session_id"],
            call_count=row["call_count"],
            error_count=row["error_count"],
            prompt_tokens=row["prompt_tokens"],
            completion_tokens=row["completion_tokens"],
            total_tokens=row["total_tokens"],
            total_cost_usd=row["total_cost_usd"],
            tripped=bool(row["tripped"]),
            trip_reason=trip_reason,
            estimated_saved_usd=row["estimated_saved_usd"],
            last_updated=_parse_dt(row["last_updated"]),
        )

    async def get_global_stats(self) -> GlobalStats:
        """Return aggregated telemetry statistics across all sessions."""
        conn = await self._get_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT
                    COUNT(*) AS total_sessions,
                    COALESCE(SUM(call_count), 0) AS total_tool_calls,
                    COALESCE(SUM(error_count), 0) AS total_errors,
                    COALESCE(SUM(total_tokens), 0) AS total_tokens,
                    COALESCE(SUM(total_cost_usd), 0.0) AS total_spent_usd
                FROM sessions
                """
            )
            session_row = await cursor.fetchone()
            await cursor.close()

            cursor = await conn.execute(
                """
                SELECT
                    COUNT(*) AS loops_prevented,
                    COALESCE(SUM(estimated_saved_usd), 0.0) AS estimated_saved_usd
                FROM tripped_events
                """
            )
            trip_row = await cursor.fetchone()
            await cursor.close()

            cursor = await conn.execute(
                """
                SELECT reason, COUNT(*) AS cnt
                FROM tripped_events
                GROUP BY reason
                """
            )
            reason_rows = await cursor.fetchall()
            await cursor.close()

        breakdown = {row["reason"]: row["cnt"] for row in reason_rows}
        return GlobalStats(
            total_sessions=session_row["total_sessions"],
            total_tool_calls=session_row["total_tool_calls"],
            total_errors=session_row["total_errors"],
            total_tokens=session_row["total_tokens"],
            total_spent_usd=session_row["total_spent_usd"],
            loops_prevented=trip_row["loops_prevented"],
            estimated_saved_usd=trip_row["estimated_saved_usd"],
            reason_breakdown=breakdown,
        )

    async def list_recent_trips(self, limit: int = 10) -> list[TrippedEventRecord]:
        """Return the most recent circuit breaker trip events."""
        conn = await self._get_conn()
        async with self._lock:
            cursor = await conn.execute(
                """
                SELECT
                    id,
                    session_id,
                    reason,
                    detail,
                    call_count,
                    spent_usd,
                    estimated_saved_usd,
                    timestamp
                FROM tripped_events
                ORDER BY timestamp DESC, id DESC
                LIMIT ?
                """,
                (max(0, limit),),
            )
            rows = await cursor.fetchall()
            await cursor.close()

        return [
            TrippedEventRecord(
                id=row["id"],
                session_id=row["session_id"],
                reason=TripReason(row["reason"]),
                detail=row["detail"],
                call_count=row["call_count"],
                spent_usd=row["spent_usd"],
                estimated_saved_usd=row["estimated_saved_usd"],
                timestamp=_parse_dt(row["timestamp"]) or datetime.now(UTC),
            )
            for row in rows
        ]

    async def close(self) -> None:
        """Close the underlying SQLite connection."""
        async with self._lock:
            if self._conn is not None:
                await self._conn.close()
                self._conn = None


def init_db_sync(db_path: str | Path) -> None:
    """Synchronously initialize the SQLite schema with WAL mode enabled."""
    _prepare_db_parent(db_path)
    conn = sqlite3.connect(str(db_path))
    try:
        conn.execute("PRAGMA journal_mode=WAL;")
        conn.execute("PRAGMA busy_timeout=5000;")
        conn.execute("PRAGMA foreign_keys=ON;")
        conn.executescript(SCHEMA_SQL)
        conn.commit()
    finally:
        conn.close()


def _table_exists_sync(conn: sqlite3.Connection, table_name: str) -> bool:
    row = conn.execute(
        "SELECT 1 FROM sqlite_master WHERE type = 'table' AND name = ?",
        (table_name,),
    ).fetchone()
    return row is not None


def get_global_stats_sync(db_path: str | Path) -> GlobalStats:
    """Synchronously read global telemetry stats for CLI commands."""
    path = Path(db_path)
    if str(db_path) == ":memory:" or not path.exists():
        return GlobalStats()

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        if not _table_exists_sync(conn, "sessions") or not _table_exists_sync(
            conn, "tripped_events"
        ):
            return GlobalStats()

        session_row = conn.execute(
            """
            SELECT
                COUNT(*) AS total_sessions,
                COALESCE(SUM(call_count), 0) AS total_tool_calls,
                COALESCE(SUM(error_count), 0) AS total_errors,
                COALESCE(SUM(total_tokens), 0) AS total_tokens,
                COALESCE(SUM(total_cost_usd), 0.0) AS total_spent_usd
            FROM sessions
            """
        ).fetchone()
        trip_row = conn.execute(
            """
            SELECT
                COUNT(*) AS loops_prevented,
                COALESCE(SUM(estimated_saved_usd), 0.0) AS estimated_saved_usd
            FROM tripped_events
            """
        ).fetchone()
        reason_rows = conn.execute(
            """
            SELECT reason, COUNT(*) AS cnt
            FROM tripped_events
            GROUP BY reason
            """
        ).fetchall()

        return GlobalStats(
            total_sessions=session_row["total_sessions"],
            total_tool_calls=session_row["total_tool_calls"],
            total_errors=session_row["total_errors"],
            total_tokens=session_row["total_tokens"],
            total_spent_usd=session_row["total_spent_usd"],
            loops_prevented=trip_row["loops_prevented"],
            estimated_saved_usd=trip_row["estimated_saved_usd"],
            reason_breakdown={row["reason"]: row["cnt"] for row in reason_rows},
        )
    finally:
        conn.close()


def list_recent_trips_sync(db_path: str | Path, limit: int = 10) -> list[TrippedEventRecord]:
    """Synchronously list recent circuit breaker trip events for CLI commands."""
    path = Path(db_path)
    if str(db_path) == ":memory:" or not path.exists():
        return []

    conn = sqlite3.connect(str(path))
    conn.row_factory = sqlite3.Row
    try:
        conn.execute("PRAGMA busy_timeout=5000;")
        if not _table_exists_sync(conn, "tripped_events"):
            return []

        rows = conn.execute(
            """
            SELECT
                id,
                session_id,
                reason,
                detail,
                call_count,
                spent_usd,
                estimated_saved_usd,
                timestamp
            FROM tripped_events
            ORDER BY timestamp DESC, id DESC
            LIMIT ?
            """,
            (max(0, limit),),
        ).fetchall()

        return [
            TrippedEventRecord(
                id=row["id"],
                session_id=row["session_id"],
                reason=TripReason(row["reason"]),
                detail=row["detail"],
                call_count=row["call_count"],
                spent_usd=row["spent_usd"],
                estimated_saved_usd=row["estimated_saved_usd"],
                timestamp=_parse_dt(row["timestamp"]) or datetime.now(UTC),
            )
            for row in rows
        ]
    finally:
        conn.close()
