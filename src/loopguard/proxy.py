"""OpenAI-compatible FastAPI circuit breaker proxy for LoopGuard."""

from __future__ import annotations

import hashlib
import json
import logging
import re
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from typing import Any

import httpx
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

from loopguard import __version__
from loopguard.config import LoopGuardConfig
from loopguard.detector import LoopDetector, canonical_call_hash
from loopguard.models import (
    BreakerDecision,
    BreakerState,
    ToolCallEvent,
    TrippedEventRecord,
)
from loopguard.store import TelemetryStore, _sanitize_value

logger = logging.getLogger("loopguard.proxy")

_ALLOWED_FORWARD_HEADERS = frozenset(
    {
        "authorization",
        "content-type",
        "openai-organization",
        "openai-project",
        "x-mock-scenario",
        "accept",
    }
)

_BENIGN_ERROR_VALUES = frozenset({"", "none", "null", "false", "0", "no error", "no errors"})

_COLON_ERROR_RE = re.compile(
    r"(?i)(?:^|[\s\[(\{])(?:error|exception|fatal|failure|failed)\s*:\s*"
    r"(?!(?:none|null|0|false|\[\]|\{\})(?:\b|$))\S"
)
_TRACEBACK_RE = re.compile(r"(?i)\btraceback\s*\(most recent call last\)")
_PY_ERROR_TYPE_RE = re.compile(r"(?:^|[\s\[(\{])[A-Z][A-Za-z0-9_]*(?:Error|Exception)\s*:\s*\S")
_EXCEPTION_WORD_RE = re.compile(
    r"(?i)(?<!no\s)(?<!without\s)(?<!0\s)(?<!zero\s)\b(?:exception|traceback)\b"
)
_FAILED_WORD_RE = re.compile(
    r"(?i)(?<!no\s)(?<!not\s)(?<!never\s)(?<!0\s)(?<!none\s)\bfailed\b"
    r"(?!\s*[:=]\s*(?:0|false|none|null)\b)"
)


@dataclass
class _SessionProxyState:
    seen_tool_call_ids: set[str] = field(default_factory=set)
    seen_tool_message_keys: set[str] = field(default_factory=set)
    tool_call_meta: dict[str, tuple[str, Any]] = field(default_factory=dict)
    trip_persisted: bool = False


def _build_forward_headers(headers: Mapping[str, str]) -> dict[str, str]:
    """Copy only allowlisted headers without mutating or logging secrets."""
    return {key: value for key, value in headers.items() if key.lower() in _ALLOWED_FORWARD_HEADERS}


def _collect_request_secrets(headers: Mapping[str, str]) -> tuple[str, ...]:
    """Collect credential header values so upstream errors never echo them back."""
    secrets: list[str] = []
    for key, raw_val in headers.items():
        if key.lower() not in ("authorization", "x-api-key", "api-key"):
            continue
        val = raw_val.strip()
        if not val:
            continue
        if len(val) >= 6:
            secrets.append(val)
        parts = val.split(None, 1)
        if len(parts) == 2 and parts[0].lower() in ("bearer", "basic", "token"):
            token = parts[1].strip()
            if len(token) >= 6:
                secrets.append(token)
    return tuple(secrets)


def _safe_nonneg_int(value: Any, default: int = 0) -> int:
    if value is None or isinstance(value, bool):
        return default
    try:
        parsed = int(value)
    except (TypeError, ValueError):
        return default
    return max(0, parsed)


def _build_upstream_error_response(
    status_code: int,
    body: bytes,
    content_type: str | None,
    session_id: str,
    request_secrets: tuple[str, ...],
) -> JSONResponse:
    """Return a clean JSON error response for upstream non-2xx responses."""
    headers = {
        "X-LoopGuard-Breaker": BreakerState.CLOSED.value,
        "X-LoopGuard-Session": session_id,
    }
    is_json = content_type is not None and "json" in content_type.lower()
    if is_json and body:
        try:
            parsed = json.loads(body.decode("utf-8", errors="replace"))
        except (json.JSONDecodeError, ValueError):
            parsed = None
        if isinstance(parsed, (dict, list)):
            sanitized = _sanitize_value(
                parsed,
                parse_json_strings=False,
                extra_secrets=request_secrets,
            )
            return JSONResponse(status_code=status_code, content=sanitized, headers=headers)

    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "message": f"Upstream returned HTTP {status_code}",
                "type": "upstream_error",
            }
        },
        headers=headers,
    )


def _derive_session_id(headers: Mapping[str, str], payload: dict[str, Any]) -> str:
    """Resolve session ID from header or initial system + first user messages."""
    explicit = headers.get("x-loopguard-session", "").strip()
    if explicit:
        return explicit

    messages = payload.get("messages")
    seed: list[dict[str, Any]] = []
    if isinstance(messages, list):
        saw_user = False
        for msg in messages:
            if not isinstance(msg, dict):
                continue
            role = msg.get("role")
            if role == "system" and not saw_user:
                seed.append({"role": role, "content": msg.get("content")})
            elif role == "user" and not saw_user:
                seed.append({"role": role, "content": msg.get("content")})
                saw_user = True
                break
        if not seed and messages:
            first = messages[0]
            if isinstance(first, dict):
                seed.append({"role": first.get("role"), "content": first.get("content")})

    canonical = json.dumps(seed, sort_keys=True, separators=(",", ":"), default=str)
    digest = hashlib.sha256(canonical.encode("utf-8")).hexdigest()[:16]
    return f"auto-{digest}"


def _extract_content_text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("type") == "text":
                parts.append(str(item.get("text", "")))
        return "\n".join(parts).strip()
    return json.dumps(content, sort_keys=True, default=str)


def _is_truthy_error_field(value: Any) -> bool:
    if value is None or value is False or value == 0:
        return False
    if isinstance(value, str):
        return value.strip().lower() not in _BENIGN_ERROR_VALUES
    if isinstance(value, (list, dict)):
        return len(value) > 0
    return True


def _detect_tool_error(content: Any) -> tuple[bool, str | None]:
    """Detect whether a ``tool`` role message indicates an error outcome."""
    parsed_obj: dict[str, Any] | None = None
    text = _extract_content_text(content)

    if isinstance(content, dict):
        parsed_obj = content
    elif text.startswith("{"):
        try:
            loaded = json.loads(text)
        except (json.JSONDecodeError, ValueError):
            parsed_obj = None
        else:
            if isinstance(loaded, dict):
                parsed_obj = loaded

    if parsed_obj is not None:
        if parsed_obj.get("is_error") is True:
            return True, text[:256]
        status = parsed_obj.get("status")
        if isinstance(status, str) and status.strip().lower() in ("error", "failed"):
            return True, text[:256]
        if "error" in parsed_obj and _is_truthy_error_field(parsed_obj["error"]):
            return True, text[:256]
        return False, None

    if not text:
        return False, None

    if _TRACEBACK_RE.search(text):
        return True, text[:256]
    if _COLON_ERROR_RE.search(text):
        return True, text[:256]
    if _PY_ERROR_TYPE_RE.search(text):
        return True, text[:256]
    if _EXCEPTION_WORD_RE.search(text):
        return True, text[:256]
    if _FAILED_WORD_RE.search(text):
        return True, text[:256]
    return False, None


def _build_open_json_response(
    decision: BreakerDecision,
    session_id: str,
    model: str,
) -> JSONResponse:
    body = {
        "id": f"chatcmpl-loopguard-{uuid.uuid4().hex[:12]}",
        "object": "chat.completion",
        "created": int(time.time()),
        "model": model,
        "choices": [
            {
                "index": 0,
                "message": {
                    "role": "assistant",
                    "content": decision.message or "",
                },
                "finish_reason": "stop",
            }
        ],
        "usage": {
            "prompt_tokens": 0,
            "completion_tokens": 0,
            "total_tokens": 0,
        },
    }
    return JSONResponse(
        status_code=200,
        content=body,
        headers={
            "X-LoopGuard-Breaker": BreakerState.OPEN.value,
            "X-LoopGuard-Session": session_id,
        },
    )


def _build_open_sse_response(
    decision: BreakerDecision,
    session_id: str,
    model: str,
) -> StreamingResponse:
    chunk_id = f"chatcmpl-loopguard-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    content_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {"role": "assistant", "content": decision.message or ""},
                "finish_reason": None,
            }
        ],
    }
    stop_chunk = {
        "id": chunk_id,
        "object": "chat.completion.chunk",
        "created": created,
        "model": model,
        "choices": [
            {
                "index": 0,
                "delta": {},
                "finish_reason": "stop",
            }
        ],
    }

    async def _gen() -> AsyncIterator[bytes]:
        yield f"data: {json.dumps(content_chunk)}\n\n".encode()
        yield f"data: {json.dumps(stop_chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(
        _gen(),
        media_type="text/event-stream",
        headers={
            "X-LoopGuard-Breaker": BreakerState.OPEN.value,
            "X-LoopGuard-Session": session_id,
        },
    )


def _open_response(
    decision: BreakerDecision,
    session_id: str,
    model: str,
    stream: bool,
) -> Response:
    if stream:
        return _build_open_sse_response(decision, session_id, model)
    return _build_open_json_response(decision, session_id, model)


def _extract_tool_call_info(tc: dict[str, Any]) -> tuple[str, str, Any]:
    tc_id = str(tc.get("id") or "").strip()
    raw_fn = tc.get("function")
    fn = raw_fn if isinstance(raw_fn, dict) else {}
    name = str(fn.get("name") or tc.get("name") or "tool").strip()
    arguments = fn.get("arguments", tc.get("arguments"))
    return tc_id, name, arguments


def create_proxy_app(
    config: LoopGuardConfig | None = None,
    store: TelemetryStore | None = None,
    upstream_client: httpx.AsyncClient | None = None,
) -> FastAPI:
    """Create an OpenAI-compatible FastAPI proxy guarded by LoopGuard."""
    cfg = config or LoopGuardConfig()
    owns_store = store is None
    active_store = store if store is not None else TelemetryStore(cfg.db_path)
    owns_client = upstream_client is None
    client_holder: dict[str, httpx.AsyncClient | None] = {"client": upstream_client}
    detector = LoopDetector(cfg)
    proxy_states: dict[str, _SessionProxyState] = {}

    def _get_proxy_state(session_id: str) -> _SessionProxyState:
        st = proxy_states.get(session_id)
        if st is None:
            st = _SessionProxyState()
            proxy_states[session_id] = st
        return st

    def _get_client() -> httpx.AsyncClient:
        client = client_holder["client"]
        if client is None:
            client = httpx.AsyncClient(timeout=httpx.Timeout(60.0))
            client_holder["client"] = client
        return client

    async def _persist_trip_once(
        session_id: str,
        pstate: _SessionProxyState,
        decision: BreakerDecision,
    ) -> None:
        if pstate.trip_persisted or not decision.tripped or decision.reason is None:
            return
        pstate.trip_persisted = True
        detail = detector.get_trip_detail(session_id) or decision.reason.value
        await active_store.record_trip(
            TrippedEventRecord(
                session_id=session_id,
                reason=decision.reason,
                detail=detail,
                call_count=decision.call_count,
                spent_usd=decision.total_cost_usd,
                estimated_saved_usd=decision.estimated_saved_usd,
            )
        )
        logger.info(
            "Circuit opened session=%s reason=%s calls=%d saved_usd=%.6f",
            session_id,
            decision.reason.value,
            decision.call_count,
            decision.estimated_saved_usd,
        )

    async def _inspect_history_messages(
        session_id: str,
        pstate: _SessionProxyState,
        messages: Any,
        model: str,
    ) -> BreakerDecision | None:
        if not isinstance(messages, list):
            return None

        # Index assistant tool_call metadata first without re-evaluating past calls.
        for msg in messages:
            if not isinstance(msg, dict) or msg.get("role") != "assistant":
                continue
            tool_calls = msg.get("tool_calls")
            if not isinstance(tool_calls, list):
                continue
            for tc in tool_calls:
                if not isinstance(tc, dict):
                    continue
                tc_id, name, arguments = _extract_tool_call_info(tc)
                if tc_id and tc_id not in pstate.tool_call_meta:
                    pstate.tool_call_meta[tc_id] = (name, arguments)

        for idx, msg in enumerate(messages):
            if not isinstance(msg, dict) or msg.get("role") != "tool":
                continue
            tc_id = str(msg.get("tool_call_id") or "").strip()
            if tc_id:
                msg_key = f"id:{tc_id}"
            else:
                digest = hashlib.sha256(
                    json.dumps(msg, sort_keys=True, default=str).encode("utf-8")
                ).hexdigest()[:12]
                msg_key = f"idx:{idx}:{digest}"

            if msg_key in pstate.seen_tool_message_keys:
                continue
            pstate.seen_tool_message_keys.add(msg_key)

            meta_name, meta_args = pstate.tool_call_meta.get(tc_id, ("tool", None))
            tool_name = str(msg.get("name") or meta_name or "tool").strip()
            is_error, err_msg = _detect_tool_error(msg.get("content"))
            decision = detector.record_error_outcome(
                session_id,
                tool_name,
                meta_args,
                is_error=is_error,
                error_message=err_msg,
            )
            if is_error:
                await active_store.record_tool_call(
                    ToolCallEvent(
                        session_id=session_id,
                        tool_name=tool_name,
                        arguments=meta_args,
                        call_hash=canonical_call_hash(tool_name, meta_args),
                        is_error=True,
                        error_message=err_msg,
                        model=model,
                    )
                )
            if decision.tripped:
                await _persist_trip_once(session_id, pstate, decision)
                return decision

        return None

    async def _inspect_upstream_outcome(
        session_id: str,
        pstate: _SessionProxyState,
        model: str,
        usage: dict[str, Any] | None,
        tool_calls: list[dict[str, Any]],
        msg_fingerprint_prefix: str,
    ) -> BreakerDecision | None:
        prompt_tokens = 0
        completion_tokens = 0
        usage_cost = 0.0
        tripped_decision: BreakerDecision | None = None

        if isinstance(usage, dict):
            prompt_tokens = _safe_nonneg_int(usage.get("prompt_tokens"))
            completion_tokens = _safe_nonneg_int(usage.get("completion_tokens"))
            usage_cost = cfg.estimate_cost(model, prompt_tokens, completion_tokens)
            usage_decision = detector.record_usage(
                session_id,
                prompt_tokens,
                completion_tokens,
                model=model,
                cost_usd=usage_cost,
            )
            if usage_decision.tripped:
                tripped_decision = usage_decision

        usage_attached = False
        for tc_idx, tc in enumerate(tool_calls):
            tc_id, name, arguments = _extract_tool_call_info(tc)
            dedup_key = tc_id or (
                f"{msg_fingerprint_prefix}:{tc_idx}:{canonical_call_hash(name, arguments)[:12]}"
            )
            if dedup_key in pstate.seen_tool_call_ids:
                continue
            pstate.seen_tool_call_ids.add(dedup_key)
            if tc_id:
                pstate.tool_call_meta[tc_id] = (name, arguments)

            ev_prompt = prompt_tokens if not usage_attached else 0
            ev_completion = completion_tokens if not usage_attached else 0
            ev_cost = usage_cost if not usage_attached else 0.0
            usage_attached = True

            await active_store.record_tool_call(
                ToolCallEvent(
                    session_id=session_id,
                    tool_name=name,
                    arguments=arguments,
                    call_hash=canonical_call_hash(name, arguments),
                    is_error=False,
                    prompt_tokens=ev_prompt,
                    completion_tokens=ev_completion,
                    cost_usd=ev_cost,
                    model=model,
                )
            )

            if tripped_decision is None:
                tc_decision = detector.evaluate_call(
                    session_id,
                    name,
                    arguments,
                    is_error=None,
                    prompt_tokens=0,
                    completion_tokens=0,
                    cost_usd=0.0,
                    model=model,
                )
                if tc_decision.tripped:
                    tripped_decision = tc_decision

        if tripped_decision is not None:
            await _persist_trip_once(session_id, pstate, tripped_decision)
            return tripped_decision

        return None

    @asynccontextmanager
    async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
        if owns_store:
            await active_store.init_db()
        try:
            yield
        finally:
            if owns_client and client_holder["client"] is not None:
                await client_holder["client"].aclose()
                client_holder["client"] = None
            if owns_store:
                await active_store.close()

    app = FastAPI(title="LoopGuard Proxy", version=__version__, lifespan=lifespan)
    app.state.detector = detector
    app.state.store = active_store
    app.state.config = cfg

    @app.get("/health")
    async def health() -> dict[str, str]:
        return {"status": "ok", "service": "loopguard", "version": __version__}

    @app.post("/v1/chat/completions")
    async def chat_completions(request: Request) -> Response:
        try:
            payload = await request.json()
        except (json.JSONDecodeError, ValueError):
            return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})
        if not isinstance(payload, dict):
            return JSONResponse(status_code=400, content={"error": "Expected JSON object body"})

        session_id = _derive_session_id(request.headers, payload)
        pstate = _get_proxy_state(session_id)
        model = str(payload.get("model") or "gpt-4o")
        is_stream = bool(payload.get("stream", False))

        current_state = detector.get_state(session_id)
        if current_state.tripped:
            return _open_response(current_state, session_id, model, is_stream)

        history_trip = await _inspect_history_messages(
            session_id,
            pstate,
            payload.get("messages"),
            model,
        )
        if history_trip is not None:
            return _open_response(history_trip, session_id, model, is_stream)

        upstream_url = f"{cfg.upstream_url.rstrip('/')}/v1/chat/completions"
        forward_headers = _build_forward_headers(request.headers)
        request_secrets = _collect_request_secrets(request.headers)
        client = _get_client()
        closed_headers = {
            "X-LoopGuard-Breaker": BreakerState.CLOSED.value,
            "X-LoopGuard-Session": session_id,
        }

        if is_stream:
            buffered_lines: list[str] = []
            assembled_tool_calls: dict[int, dict[str, Any]] = {}
            usage: dict[str, Any] | None = None
            resp_model = model
            response_id = f"stream-{uuid.uuid4().hex[:8]}"

            try:
                async with client.stream(
                    "POST",
                    upstream_url,
                    headers=forward_headers,
                    json=payload,
                ) as upstream_resp:
                    if upstream_resp.status_code != 200:
                        body = await upstream_resp.aread()
                        return _build_upstream_error_response(
                            upstream_resp.status_code,
                            body,
                            upstream_resp.headers.get("content-type"),
                            session_id,
                            request_secrets,
                        )

                    async for line in upstream_resp.aiter_lines():
                        buffered_lines.append(line)
                        if not line.startswith("data:"):
                            continue
                        data_str = line[5:].strip()
                        if not data_str or data_str == "[DONE]":
                            continue
                        try:
                            chunk = json.loads(data_str)
                        except (json.JSONDecodeError, ValueError):
                            continue
                        if not isinstance(chunk, dict):
                            continue
                        if chunk.get("id"):
                            response_id = str(chunk["id"])
                        if chunk.get("model"):
                            resp_model = str(chunk["model"])
                        if isinstance(chunk.get("usage"), dict):
                            usage = chunk["usage"]

                        choices = chunk.get("choices")
                        if not isinstance(choices, list) or not choices:
                            continue
                        first_choice = choices[0]
                        if not isinstance(first_choice, dict):
                            continue
                        delta = first_choice.get("delta")
                        if not isinstance(delta, dict):
                            continue
                        tc_deltas = delta.get("tool_calls")
                        if not isinstance(tc_deltas, list):
                            continue
                        for tc_delta in tc_deltas:
                            if not isinstance(tc_delta, dict):
                                continue
                            idx = _safe_nonneg_int(tc_delta.get("index"), default=0)
                            entry = assembled_tool_calls.setdefault(
                                idx,
                                {"id": "", "function": {"name": "", "arguments": ""}},
                            )
                            if tc_delta.get("id"):
                                entry["id"] = str(tc_delta["id"])
                            fn = tc_delta.get("function")
                            if isinstance(fn, dict):
                                if fn.get("name"):
                                    entry["function"]["name"] += str(fn["name"])
                                if fn.get("arguments"):
                                    entry["function"]["arguments"] += str(fn["arguments"])
            except httpx.TimeoutException:
                return JSONResponse(
                    status_code=504,
                    content={
                        "error": {
                            "message": "Upstream request timed out",
                            "type": "upstream_timeout",
                        }
                    },
                    headers=closed_headers,
                )
            except httpx.RequestError:
                return JSONResponse(
                    status_code=502,
                    content={
                        "error": {
                            "message": "Upstream connection failed",
                            "type": "upstream_error",
                        }
                    },
                    headers=closed_headers,
                )

            ordered_tool_calls = [assembled_tool_calls[idx] for idx in sorted(assembled_tool_calls)]
            trip = await _inspect_upstream_outcome(
                session_id,
                pstate,
                resp_model,
                usage,
                ordered_tool_calls,
                response_id,
            )
            if trip is not None:
                return _build_open_sse_response(trip, session_id, resp_model)

            raw_sse = ("\n".join(buffered_lines) + "\n").encode("utf-8")

            async def _passthrough() -> AsyncIterator[bytes]:
                yield raw_sse

            return StreamingResponse(
                _passthrough(),
                media_type="text/event-stream",
                headers=closed_headers,
            )

        try:
            upstream_resp = await client.post(
                upstream_url,
                headers=forward_headers,
                json=payload,
            )
        except httpx.TimeoutException:
            return JSONResponse(
                status_code=504,
                content={
                    "error": {
                        "message": "Upstream request timed out",
                        "type": "upstream_timeout",
                    }
                },
                headers=closed_headers,
            )
        except httpx.RequestError:
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Upstream connection failed",
                        "type": "upstream_error",
                    }
                },
                headers=closed_headers,
            )

        if upstream_resp.status_code != 200:
            return _build_upstream_error_response(
                upstream_resp.status_code,
                upstream_resp.content,
                upstream_resp.headers.get("content-type"),
                session_id,
                request_secrets,
            )

        try:
            resp_json = upstream_resp.json()
        except (json.JSONDecodeError, ValueError):
            resp_json = None
        if not isinstance(resp_json, dict):
            return JSONResponse(
                status_code=502,
                content={
                    "error": {
                        "message": "Upstream returned an invalid JSON response",
                        "type": "upstream_error",
                    }
                },
                headers=closed_headers,
            )

        resp_model = str(resp_json.get("model") or model)
        response_id = str(resp_json.get("id") or f"resp-{uuid.uuid4().hex[:8]}")
        usage = resp_json.get("usage") if isinstance(resp_json.get("usage"), dict) else None
        tool_calls: list[dict[str, Any]] = []
        choices = resp_json.get("choices")
        if isinstance(choices, list) and choices and isinstance(choices[0], dict):
            message = choices[0].get("message")
            if isinstance(message, dict) and isinstance(message.get("tool_calls"), list):
                tool_calls = [tc for tc in message["tool_calls"] if isinstance(tc, dict)]

        trip = await _inspect_upstream_outcome(
            session_id,
            pstate,
            resp_model,
            usage,
            tool_calls,
            response_id,
        )
        if trip is not None:
            return _build_open_json_response(trip, session_id, resp_model)

        logger.info("Forwarded request session=%s breaker=CLOSED model=%s", session_id, resp_model)
        return JSONResponse(
            status_code=200,
            content=resp_json,
            headers=closed_headers,
        )

    return app
