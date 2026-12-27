"""Fast in-memory loop detection and canonical tool call hashing."""

from __future__ import annotations

import hashlib
import json
import math
from collections import deque
from dataclasses import dataclass, field
from typing import Any

from loopguard.config import LoopGuardConfig
from loopguard.models import (
    BreakerDecision,
    BreakerState,
    TripReason,
    format_escalation_message,
)


def canonicalize_value(value: Any) -> Any:
    """Recursively canonicalize values for deterministic hashing.

    - Dict keys are sorted deterministically.
    - Strings have leading and trailing whitespace stripped.
    - Whole floats (e.g. ``1.0``) normalize to ``int`` (``1``).
    - Booleans remain distinct from integers (``True`` stays ``True``).
    """
    if value is None or isinstance(value, bool):
        return value
    if isinstance(value, int):
        return value
    if isinstance(value, float):
        if math.isfinite(value) and value.is_integer():
            return int(value)
        return value
    if isinstance(value, str):
        return value.strip()
    if isinstance(value, dict):
        return {
            str(key): canonicalize_value(val)
            for key, val in sorted(value.items(), key=lambda item: str(item[0]))
        }
    if isinstance(value, (list, tuple)):
        return [canonicalize_value(item) for item in value]
    if isinstance(value, (set, frozenset)):
        items = [canonicalize_value(item) for item in value]
        return sorted(items, key=lambda item: json.dumps(item, sort_keys=True, default=str))
    return str(value).strip()


def canonical_call_hash(tool_name: str, arguments: Any = None) -> str:
    """Return a SHA-256 hex digest uniquely identifying a canonical tool call."""
    if isinstance(arguments, str):
        stripped = arguments.strip()
        if stripped.startswith(("{", "[")):
            try:
                parsed = json.loads(stripped)
            except (json.JSONDecodeError, ValueError):
                normalized_args: Any = " ".join(stripped.split())
            else:
                normalized_args = canonicalize_value(parsed)
        else:
            normalized_args = stripped
    else:
        normalized_args = canonicalize_value(arguments)

    payload = json.dumps(
        {"tool": tool_name.strip(), "args": normalized_args},
        sort_keys=True,
        separators=(",", ":"),
        ensure_ascii=False,
        default=str,
    )
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


@dataclass(slots=True)
class _SessionState:
    hashes: deque[str]
    recent_names: deque[str]
    error_streak: int = 0
    call_count: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_cost_usd: float = 0.0
    tripped: bool = False
    trip_reason: TripReason | None = None
    trip_detail: str = ""
    trip_message: str | None = None
    estimated_saved_usd: float = 0.0
    _extra: dict[str, Any] = field(default_factory=dict)


class LoopDetector:
    """In-memory rolling-window detector for runaway agent tool loops."""

    def __init__(self, config: LoopGuardConfig | None = None) -> None:
        self.config = config or LoopGuardConfig()
        self._sessions: dict[str, _SessionState] = {}

    def _get_or_create_session(self, session_id: str) -> _SessionState:
        state = self._sessions.get(session_id)
        if state is None:
            state = _SessionState(
                hashes=deque(maxlen=self.config.window_size),
                recent_names=deque(maxlen=self.config.window_size),
            )
            self._sessions[session_id] = state
        return state

    def _compute_estimated_saved(self, total_cost_usd: float, call_count: int) -> float:
        if total_cost_usd > 0.0:
            avg_cost_per_call = total_cost_usd / max(1, call_count)
            per_call = max(avg_cost_per_call, 0.01)
        else:
            per_call = self.config.estimate_cost("default", 1000, 250)
        return round(per_call * self.config.estimated_runaway_calls_prevented, 6)

    def _trip_state(self, state: _SessionState, reason: TripReason, detail: str) -> BreakerDecision:
        message = format_escalation_message(reason, detail)
        saved = self._compute_estimated_saved(state.total_cost_usd, state.call_count)
        state.tripped = True
        state.trip_reason = reason
        state.trip_detail = detail
        state.trip_message = message
        state.estimated_saved_usd = saved
        return self._decision_from_state(state)

    def _decision_from_state(self, state: _SessionState) -> BreakerDecision:
        total_tokens = state.prompt_tokens + state.completion_tokens
        return BreakerDecision(
            state=BreakerState.OPEN if state.tripped else BreakerState.CLOSED,
            tripped=state.tripped,
            reason=state.trip_reason,
            message=state.trip_message,
            call_count=state.call_count,
            total_tokens=total_tokens,
            total_cost_usd=round(state.total_cost_usd, 8),
            estimated_saved_usd=state.estimated_saved_usd,
        )

    def _check_budgets(
        self,
        total_tokens: int,
        total_cost_usd: float,
    ) -> tuple[TripReason, str] | None:
        if total_tokens > self.config.max_session_tokens:
            return (
                TripReason.TOKEN_BUDGET_EXCEEDED,
                f"session used {total_tokens} tokens (limit {self.config.max_session_tokens})",
            )
        if total_cost_usd > self.config.max_session_cost_usd:
            return (
                TripReason.COST_BUDGET_EXCEEDED,
                (
                    f"session cost ${total_cost_usd:.4f} exceeded limit "
                    f"${self.config.max_session_cost_usd:.4f}"
                ),
            )
        return None

    def _check_ab_thrashing(
        self,
        hashes: list[str] | deque[str],
        names: list[str] | deque[str],
    ) -> str | None:
        recent = list(hashes)[-self.config.thrashing_window :]
        if (
            len(recent) >= 4
            and recent[-4] == recent[-2]
            and recent[-3] == recent[-1]
            and recent[-4] != recent[-3]
        ):
            name_slice = list(names)[-2:]
            tool_a = name_slice[0] if len(name_slice) >= 2 else "unknown"
            tool_b = name_slice[1] if len(name_slice) >= 2 else "unknown"
            return f"alternating A->B->A->B cycle between '{tool_a}' and '{tool_b}'"
        return None

    def evaluate_call(
        self,
        session_id: str,
        tool_name: str,
        arguments: Any = None,
        *,
        is_error: bool | None = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        cost_usd: float | None = None,
        model: str = "gpt-4o",
        record_call: bool = True,
    ) -> BreakerDecision:
        """Evaluate a tool call against budget, error-streak, repeat, and thrashing rules.

        Passing ``is_error=None`` leaves the session error streak unchanged (useful for
        pre-execution checks where the tool outcome is not yet known).
        """
        state = self._get_or_create_session(session_id)
        if state.tripped:
            return self._decision_from_state(state)

        clean_name = tool_name.strip()
        call_hash = canonical_call_hash(clean_name, arguments)
        add_prompt = max(0, prompt_tokens)
        add_completion = max(0, completion_tokens)
        delta_cost = (
            max(0.0, cost_usd)
            if cost_usd is not None
            else self.config.estimate_cost(model, add_prompt, add_completion)
        )

        if not record_call:
            next_prompt = state.prompt_tokens + add_prompt
            next_completion = state.completion_tokens + add_completion
            next_tokens = next_prompt + next_completion
            next_cost = state.total_cost_usd + delta_cost
            next_call_count = state.call_count + 1
            if is_error is True:
                next_streak = state.error_streak + 1
            elif is_error is False:
                next_streak = 0
            else:
                next_streak = state.error_streak

            next_hashes = deque(state.hashes, maxlen=self.config.window_size)
            next_hashes.append(call_hash)
            next_names = deque(state.recent_names, maxlen=self.config.window_size)
            next_names.append(clean_name)

            trip: tuple[TripReason, str] | None = self._check_budgets(next_tokens, next_cost)
            if trip is None and next_streak >= self.config.error_streak_limit:
                trip = (
                    TripReason.ERROR_STREAK,
                    f"{next_streak} consecutive errors on tool calls (latest: '{clean_name}')",
                )
            if trip is None:
                repeat_count = sum(1 for h in next_hashes if h == call_hash)
                if repeat_count >= self.config.repeat_threshold:
                    trip = (
                        TripReason.EXACT_REPEAT,
                        (
                            f"tool '{clean_name}' called {repeat_count} times with identical "
                            f"arguments in last {len(next_hashes)} calls"
                        ),
                    )
            if trip is None:
                thrash_detail = self._check_ab_thrashing(next_hashes, next_names)
                if thrash_detail is not None:
                    trip = (TripReason.AB_THRASHING, thrash_detail)

            if trip is not None:
                reason, detail = trip
                return BreakerDecision(
                    state=BreakerState.OPEN,
                    tripped=True,
                    reason=reason,
                    message=format_escalation_message(reason, detail),
                    call_count=next_call_count,
                    total_tokens=next_tokens,
                    total_cost_usd=round(next_cost, 8),
                    estimated_saved_usd=self._compute_estimated_saved(next_cost, next_call_count),
                )
            return BreakerDecision(
                state=BreakerState.CLOSED,
                tripped=False,
                call_count=next_call_count,
                total_tokens=next_tokens,
                total_cost_usd=round(next_cost, 8),
            )

        state.prompt_tokens += add_prompt
        state.completion_tokens += add_completion
        state.total_cost_usd += delta_cost
        state.call_count += 1
        state.hashes.append(call_hash)
        state.recent_names.append(clean_name)

        total_tokens = state.prompt_tokens + state.completion_tokens
        budget_trip = self._check_budgets(total_tokens, state.total_cost_usd)
        if budget_trip is not None:
            return self._trip_state(state, budget_trip[0], budget_trip[1])

        if is_error is True:
            state.error_streak += 1
        elif is_error is False:
            state.error_streak = 0

        if state.error_streak >= self.config.error_streak_limit:
            return self._trip_state(
                state,
                TripReason.ERROR_STREAK,
                f"{state.error_streak} consecutive errors on tool calls (latest: '{clean_name}')",
            )

        repeat_count = sum(1 for h in state.hashes if h == call_hash)
        if repeat_count >= self.config.repeat_threshold:
            return self._trip_state(
                state,
                TripReason.EXACT_REPEAT,
                f"tool '{clean_name}' called {repeat_count} times with identical "
                f"arguments in last {len(state.hashes)} calls",
            )

        thrash_detail = self._check_ab_thrashing(state.hashes, state.recent_names)
        if thrash_detail is not None:
            return self._trip_state(state, TripReason.AB_THRASHING, thrash_detail)

        return self._decision_from_state(state)

    def record_usage(
        self,
        session_id: str,
        prompt_tokens: int,
        completion_tokens: int,
        model: str = "gpt-4o",
        cost_usd: float | None = None,
    ) -> BreakerDecision:
        """Record LLM token usage and cost for a session without recording a tool call."""
        state = self._get_or_create_session(session_id)
        if state.tripped:
            return self._decision_from_state(state)

        add_prompt = max(0, prompt_tokens)
        add_completion = max(0, completion_tokens)
        delta_cost = (
            max(0.0, cost_usd)
            if cost_usd is not None
            else self.config.estimate_cost(model, add_prompt, add_completion)
        )
        state.prompt_tokens += add_prompt
        state.completion_tokens += add_completion
        state.total_cost_usd += delta_cost

        total_tokens = state.prompt_tokens + state.completion_tokens
        budget_trip = self._check_budgets(total_tokens, state.total_cost_usd)
        if budget_trip is not None:
            return self._trip_state(state, budget_trip[0], budget_trip[1])

        return self._decision_from_state(state)

    def record_error_outcome(
        self,
        session_id: str,
        tool_name: str,
        arguments: Any = None,
        is_error: bool = True,
        error_message: str | None = None,
    ) -> BreakerDecision:
        """Update session error streak from a tool outcome without double-counting the call."""
        del arguments, error_message  # Reserved for future context without leaking raw secrets.
        state = self._get_or_create_session(session_id)
        if state.tripped:
            return self._decision_from_state(state)

        clean_name = tool_name.strip() or "tool"
        if is_error:
            state.error_streak += 1
            if state.error_streak >= self.config.error_streak_limit:
                return self._trip_state(
                    state,
                    TripReason.ERROR_STREAK,
                    f"{state.error_streak} consecutive errors on tool calls "
                    f"(latest: '{clean_name}')",
                )
        else:
            state.error_streak = 0

        return self._decision_from_state(state)

    def get_trip_detail(self, session_id: str) -> str:
        """Return the trip detail string for a tripped session, if any."""
        state = self._sessions.get(session_id)
        return state.trip_detail if state is not None else ""

    def reset_session(self, session_id: str) -> None:
        """Clear all in-memory detector state for ``session_id``."""
        self._sessions.pop(session_id, None)

    def get_state(self, session_id: str) -> BreakerDecision:
        """Return the current breaker decision for ``session_id``."""
        state = self._sessions.get(session_id)
        if state is None:
            return BreakerDecision(state=BreakerState.CLOSED, tripped=False)
        return self._decision_from_state(state)
