"""Python SDK and decorator interface for LoopGuard circuit breaker."""

from __future__ import annotations

import functools
import inspect
from collections.abc import Callable
from typing import Any, TypeVar

from loopguard.config import LoopGuardConfig
from loopguard.detector import LoopDetector, canonical_call_hash
from loopguard.models import (
    BreakerDecision,
    ToolCallEvent,
    TrippedEventRecord,
    TripReason,
    format_escalation_message,
)
from loopguard.store import TelemetryStore

F = TypeVar("F", bound=Callable[..., Any])


class CircuitOpenError(RuntimeError):
    """Raised when a guarded tool call is blocked by an open circuit breaker."""

    def __init__(self, decision: BreakerDecision) -> None:
        self.decision = decision
        message = decision.message or format_escalation_message(
            decision.reason or TripReason.EXACT_REPEAT,
            "circuit breaker is open",
        )
        super().__init__(message)


def _bind_arguments(
    sig: inspect.Signature,
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> dict[str, Any]:
    try:
        bound = sig.bind_partial(*args, **kwargs)
        bound.apply_defaults()
        return dict(bound.arguments)
    except TypeError:
        return {"args": list(args), "kwargs": dict(kwargs)}


def _resolve_session_id(
    session_id: str | Callable[..., str],
    args: tuple[Any, ...],
    kwargs: dict[str, Any],
) -> str:
    return session_id(*args, **kwargs) if callable(session_id) else session_id


class LoopGuard:
    """Circuit breaker SDK wrapping sync and async agent tool calls."""

    def __init__(
        self,
        config: LoopGuardConfig | None = None,
        store: TelemetryStore | None = None,
        detector: LoopDetector | None = None,
    ) -> None:
        self.config = config or (detector.config if detector is not None else LoopGuardConfig())
        self.store = store
        self.detector = detector or LoopDetector(self.config)

    async def _persist_trip(self, session_id: str, decision: BreakerDecision) -> None:
        if self.store is None or decision.reason is None:
            return
        detail = self.detector.get_trip_detail(session_id) or decision.reason.value
        await self.store.record_trip(
            TrippedEventRecord(
                session_id=session_id,
                reason=decision.reason,
                detail=detail,
                call_count=decision.call_count,
                spent_usd=decision.total_cost_usd,
                estimated_saved_usd=decision.estimated_saved_usd,
            )
        )

    def check_call(
        self,
        session_id: str,
        tool_name: str,
        arguments: Any = None,
        *,
        is_error: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        model: str = "gpt-4o",
        raise_on_open: bool = False,
    ) -> BreakerDecision:
        """Synchronously evaluate a tool call against circuit breaker rules."""
        decision = self.detector.evaluate_call(
            session_id,
            tool_name,
            arguments,
            is_error=is_error,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            model=model,
        )
        if decision.tripped and raise_on_open:
            raise CircuitOpenError(decision)
        return decision

    async def acheck_call(
        self,
        session_id: str,
        tool_name: str,
        arguments: Any = None,
        *,
        is_error: bool = False,
        prompt_tokens: int = 0,
        completion_tokens: int = 0,
        model: str = "gpt-4o",
        raise_on_open: bool = False,
    ) -> BreakerDecision:
        """Asynchronously evaluate a tool call and persist telemetry if configured."""
        was_open = self.detector.get_state(session_id).tripped
        cost_usd = self.config.estimate_cost(model, prompt_tokens, completion_tokens)
        decision = self.detector.evaluate_call(
            session_id,
            tool_name,
            arguments,
            is_error=is_error,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cost_usd=cost_usd,
            model=model,
        )
        if self.store is not None:
            await self.store.record_tool_call(
                ToolCallEvent(
                    session_id=session_id,
                    tool_name=tool_name.strip(),
                    arguments=arguments,
                    call_hash=canonical_call_hash(tool_name, arguments),
                    is_error=is_error,
                    prompt_tokens=0 if was_open else max(0, prompt_tokens),
                    completion_tokens=0 if was_open else max(0, completion_tokens),
                    cost_usd=0.0 if was_open else cost_usd,
                    model=model,
                )
            )
            if not was_open and decision.tripped:
                await self._persist_trip(session_id, decision)

        if decision.tripped and raise_on_open:
            raise CircuitOpenError(decision)
        return decision

    def protect(
        self,
        session_id: str | Callable[..., str],
        tool_name: str | None = None,
        raise_on_open: bool = False,
    ) -> Callable[[F], F]:
        """Decorate a sync or async tool function with LoopGuard protection."""

        def decorator(func: F) -> F:
            resolved_tool = tool_name or func.__name__
            sig = inspect.signature(func)

            if inspect.iscoroutinefunction(func):

                @functools.wraps(func)
                async def async_wrapper(*args: Any, **kwargs: Any) -> Any:
                    sid = _resolve_session_id(session_id, args, kwargs)
                    call_args = _bind_arguments(sig, args, kwargs)
                    call_hash = canonical_call_hash(resolved_tool, call_args)
                    was_open = self.detector.get_state(sid).tripped
                    decision = self.detector.evaluate_call(
                        sid,
                        resolved_tool,
                        call_args,
                        is_error=None,
                    )
                    if decision.tripped:
                        if self.store is not None:
                            await self.store.record_tool_call(
                                ToolCallEvent(
                                    session_id=sid,
                                    tool_name=resolved_tool,
                                    arguments=call_args,
                                    call_hash=call_hash,
                                    is_error=False,
                                )
                            )
                            if not was_open:
                                await self._persist_trip(sid, decision)
                        if raise_on_open:
                            raise CircuitOpenError(decision)
                        return decision.message

                    try:
                        result = await func(*args, **kwargs)
                    except Exception as exc:
                        was_open_now = self.detector.get_state(sid).tripped
                        err_decision = self.detector.record_error_outcome(
                            sid,
                            resolved_tool,
                            call_args,
                            is_error=True,
                            error_message=str(exc),
                        )
                        if self.store is not None:
                            await self.store.record_tool_call(
                                ToolCallEvent(
                                    session_id=sid,
                                    tool_name=resolved_tool,
                                    arguments=call_args,
                                    call_hash=call_hash,
                                    is_error=True,
                                    error_message=str(exc),
                                )
                            )
                            if not was_open_now and err_decision.tripped:
                                await self._persist_trip(sid, err_decision)
                        raise

                    self.detector.record_error_outcome(
                        sid,
                        resolved_tool,
                        call_args,
                        is_error=False,
                    )
                    if self.store is not None:
                        await self.store.record_tool_call(
                            ToolCallEvent(
                                session_id=sid,
                                tool_name=resolved_tool,
                                arguments=call_args,
                                call_hash=call_hash,
                                is_error=False,
                            )
                        )
                    return result

                return async_wrapper  # type: ignore[return-value]

            @functools.wraps(func)
            def sync_wrapper(*args: Any, **kwargs: Any) -> Any:
                sid = _resolve_session_id(session_id, args, kwargs)
                call_args = _bind_arguments(sig, args, kwargs)
                decision = self.detector.evaluate_call(
                    sid,
                    resolved_tool,
                    call_args,
                    is_error=None,
                )
                if decision.tripped:
                    if raise_on_open:
                        raise CircuitOpenError(decision)
                    return decision.message

                try:
                    result = func(*args, **kwargs)
                except Exception as exc:
                    self.detector.record_error_outcome(
                        sid,
                        resolved_tool,
                        call_args,
                        is_error=True,
                        error_message=str(exc),
                    )
                    raise

                self.detector.record_error_outcome(
                    sid,
                    resolved_tool,
                    call_args,
                    is_error=False,
                )
                return result

            return sync_wrapper  # type: ignore[return-value]

        return decorator

    def reset_session(self, session_id: str) -> None:
        """Reset breaker state for ``session_id``."""
        self.detector.reset_session(session_id)
