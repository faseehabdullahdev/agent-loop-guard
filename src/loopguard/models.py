"""Pydantic v2 models and enums for LoopGuard."""

from __future__ import annotations

from datetime import UTC, datetime
from enum import Enum
from typing import Any

from pydantic import BaseModel, Field


class BreakerState(str, Enum):
    """State of a session circuit breaker."""

    CLOSED = "CLOSED"
    OPEN = "OPEN"


class TripReason(str, Enum):
    """Reason a session circuit breaker tripped."""

    EXACT_REPEAT = "EXACT_REPEAT"
    AB_THRASHING = "AB_THRASHING"
    ERROR_STREAK = "ERROR_STREAK"
    TOKEN_BUDGET_EXCEEDED = "TOKEN_BUDGET_EXCEEDED"
    COST_BUDGET_EXCEEDED = "COST_BUDGET_EXCEEDED"


def format_escalation_message(reason: TripReason, detail: str) -> str:
    """Format the canonical escalation message returned when a circuit opens."""
    return f"CIRCUIT_OPEN: [{reason.value}: {detail}]. Stop retrying and escalate to the user."


class ToolCallEvent(BaseModel):
    """Recorded tool call event for a session."""

    session_id: str
    tool_name: str
    arguments: dict[str, Any] | list[Any] | str | int | float | bool | None = Field(
        default_factory=dict
    )
    call_hash: str = ""
    is_error: bool = False
    error_message: str | None = None
    prompt_tokens: int = Field(default=0, ge=0)
    completion_tokens: int = Field(default=0, ge=0)
    cost_usd: float = Field(default=0.0, ge=0.0)
    model: str = "gpt-4o"
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class BreakerDecision(BaseModel):
    """Decision returned by the circuit breaker engine."""

    state: BreakerState
    tripped: bool
    reason: TripReason | None = None
    message: str | None = None
    call_count: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    estimated_saved_usd: float = 0.0


class TrippedEventRecord(BaseModel):
    """Persisted record of a circuit breaker trip event."""

    id: int | None = None
    session_id: str
    reason: TripReason
    detail: str
    call_count: int = 0
    spent_usd: float = 0.0
    estimated_saved_usd: float = 0.0
    timestamp: datetime = Field(default_factory=lambda: datetime.now(UTC))


class SessionStats(BaseModel):
    """Aggregated telemetry statistics for a single session."""

    session_id: str
    call_count: int = 0
    error_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0
    total_cost_usd: float = 0.0
    tripped: bool = False
    trip_reason: TripReason | None = None
    estimated_saved_usd: float = 0.0
    last_updated: datetime | None = None


class GlobalStats(BaseModel):
    """Aggregated telemetry statistics across all sessions."""

    total_sessions: int = 0
    total_tool_calls: int = 0
    total_errors: int = 0
    total_tokens: int = 0
    total_spent_usd: float = 0.0
    loops_prevented: int = 0
    estimated_saved_usd: float = 0.0
    reason_breakdown: dict[str, int] = Field(default_factory=dict)
