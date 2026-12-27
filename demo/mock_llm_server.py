"""Standalone OpenAI-compatible mock LLM server for LoopGuard demos and E2E tests."""

from __future__ import annotations

import json
import time
import uuid
from collections.abc import AsyncIterator, Mapping
from typing import Any

import uvicorn
from fastapi import FastAPI, Request, Response
from fastapi.responses import JSONResponse, StreamingResponse

VALID_SCENARIOS = frozenset({"repeat", "thrash", "error_streak", "budget", "normal"})

NORMAL_FINAL_ANSWER = "All done: invoice INV-1001 is paid."

app = FastAPI(title="LoopGuard Mock LLM Server", version="0.1.0")


def _extract_prompt_text(messages: Any) -> str:
    if not isinstance(messages, list):
        return ""
    parts: list[str] = []
    for msg in messages:
        if not isinstance(msg, dict):
            continue
        if msg.get("role") not in ("system", "user"):
            continue
        content = msg.get("content")
        if isinstance(content, str):
            parts.append(content.lower())
        elif isinstance(content, list):
            for item in content:
                if isinstance(item, dict) and item.get("type") == "text":
                    parts.append(str(item.get("text", "")).lower())
    return "\n".join(parts)


def _resolve_scenario(headers: Mapping[str, str], messages: Any) -> str:
    """Resolve mock scenario from ``X-Mock-Scenario`` header or prompt keywords."""
    header_val = headers.get("x-mock-scenario", "").strip().lower()
    if header_val in VALID_SCENARIOS:
        return header_val

    text = _extract_prompt_text(messages)
    if "normal" in text:
        return "normal"
    if "thrash" in text or "alternat" in text:
        return "thrash"
    if "error_streak" in text or "error streak" in text:
        return "error_streak"
    if "budget" in text or "expensive" in text:
        return "budget"
    return "repeat"


def _count_tool_messages(messages: Any) -> int:
    if not isinstance(messages, list):
        return 0
    return sum(1 for msg in messages if isinstance(msg, dict) and msg.get("role") == "tool")


def _plan_turn(scenario: str, tool_turns: int) -> dict[str, Any]:
    """Return a deterministic turn specification for the given scenario and turn index."""
    if scenario == "normal":
        if tool_turns == 0:
            return {
                "kind": "tool_call",
                "name": "lookup_customer",
                "arguments": {"customer_id": "CUST-1001"},
                "prompt_tokens": 200,
                "completion_tokens": 60,
            }
        if tool_turns == 1:
            return {
                "kind": "tool_call",
                "name": "get_invoice",
                "arguments": {"invoice_id": "INV-1001"},
                "prompt_tokens": 250,
                "completion_tokens": 70,
            }
        return {
            "kind": "text",
            "content": NORMAL_FINAL_ANSWER,
            "prompt_tokens": 300,
            "completion_tokens": 40,
        }

    if scenario == "thrash":
        if tool_turns % 2 == 0:
            name = "search_cache"
        else:
            name = "refresh_cache"
        return {
            "kind": "tool_call",
            "name": name,
            "arguments": {"key": "user_42"},
            "prompt_tokens": 500,
            "completion_tokens": 150,
        }

    if scenario == "error_streak":
        attempt = tool_turns + 1
        return {
            "kind": "tool_call",
            "name": f"probe_service_{attempt}",
            "arguments": {"attempt": attempt},
            "prompt_tokens": 400,
            "completion_tokens": 100,
        }

    if scenario == "budget":
        chunk_id = tool_turns + 1
        return {
            "kind": "tool_call",
            "name": f"analyze_chunk_{chunk_id}",
            "arguments": {"chunk_id": chunk_id},
            "prompt_tokens": 4000,
            "completion_tokens": 1000,
        }

    # Default: "repeat" runaway failing tool loop.
    return {
        "kind": "tool_call",
        "name": "fetch_order_status",
        "arguments": {"order_id": "ORD-42"},
        "prompt_tokens": 600,
        "completion_tokens": 200,
    }


def _build_json_response(plan: dict[str, Any], model: str) -> JSONResponse:
    prompt_tokens = int(plan["prompt_tokens"])
    completion_tokens = int(plan["completion_tokens"])
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    response_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
    created = int(time.time())

    if plan["kind"] == "tool_call":
        tc_id = f"call-{uuid.uuid4().hex[:12]}"
        arg_str = json.dumps(plan["arguments"], sort_keys=True)
        message: dict[str, Any] = {
            "role": "assistant",
            "content": None,
            "tool_calls": [
                {
                    "id": tc_id,
                    "type": "function",
                    "function": {"name": plan["name"], "arguments": arg_str},
                }
            ],
        }
        finish_reason = "tool_calls"
    else:
        message = {"role": "assistant", "content": plan["content"]}
        finish_reason = "stop"

    return JSONResponse(
        status_code=200,
        content={
            "id": response_id,
            "object": "chat.completion",
            "created": created,
            "model": model,
            "choices": [
                {
                    "index": 0,
                    "message": message,
                    "finish_reason": finish_reason,
                }
            ],
            "usage": usage,
        },
    )


def _build_sse_response(plan: dict[str, Any], model: str) -> StreamingResponse:
    prompt_tokens = int(plan["prompt_tokens"])
    completion_tokens = int(plan["completion_tokens"])
    usage = {
        "prompt_tokens": prompt_tokens,
        "completion_tokens": completion_tokens,
        "total_tokens": prompt_tokens + completion_tokens,
    }
    response_id = f"chatcmpl-mock-{uuid.uuid4().hex[:12]}"
    created = int(time.time())
    chunks: list[dict[str, Any]] = []

    if plan["kind"] == "tool_call":
        tc_id = f"call-{uuid.uuid4().hex[:12]}"
        arg_str = json.dumps(plan["arguments"], sort_keys=True)
        mid = max(1, len(arg_str) // 2)
        chunks.extend(
            [
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "role": "assistant",
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "id": tc_id,
                                        "type": "function",
                                        "function": {
                                            "name": plan["name"],
                                            "arguments": arg_str[:mid],
                                        },
                                    }
                                ],
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {
                                "tool_calls": [
                                    {
                                        "index": 0,
                                        "function": {"arguments": arg_str[mid:]},
                                    }
                                ]
                            },
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {},
                            "finish_reason": "tool_calls",
                        }
                    ],
                },
            ]
        )
    else:
        chunks.extend(
            [
                {
                    "id": response_id,
                    "object": "chat.completion.chunk",
                    "created": created,
                    "model": model,
                    "choices": [
                        {
                            "index": 0,
                            "delta": {"role": "assistant", "content": plan["content"]},
                            "finish_reason": None,
                        }
                    ],
                },
                {
                    "id": response_id,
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
                },
            ]
        )

    chunks.append(
        {
            "id": response_id,
            "object": "chat.completion.chunk",
            "created": created,
            "model": model,
            "choices": [],
            "usage": usage,
        }
    )

    async def _gen() -> AsyncIterator[bytes]:
        for chunk in chunks:
            yield f"data: {json.dumps(chunk)}\n\n".encode()
        yield b"data: [DONE]\n\n"

    return StreamingResponse(_gen(), media_type="text/event-stream")


@app.get("/health")
async def health() -> dict[str, str]:
    """Return mock server health status."""
    return {"status": "ok", "service": "loopguard-mock-llm"}


@app.post("/v1/chat/completions")
async def chat_completions(request: Request) -> Response:
    """Serve deterministic OpenAI-compatible chat completion responses."""
    try:
        payload = await request.json()
    except (json.JSONDecodeError, ValueError):
        return JSONResponse(status_code=400, content={"error": "Invalid JSON body"})
    if not isinstance(payload, dict):
        return JSONResponse(status_code=400, content={"error": "Expected JSON object body"})

    messages = payload.get("messages")
    scenario = _resolve_scenario(request.headers, messages)
    tool_turns = _count_tool_messages(messages)
    model = str(payload.get("model") or "gpt-4o")
    is_stream = bool(payload.get("stream", False))
    plan = _plan_turn(scenario, tool_turns)

    if is_stream:
        return _build_sse_response(plan, model)
    return _build_json_response(plan, model)


if __name__ == "__main__":
    uvicorn.run(app, host="127.0.0.1", port=8001)
