"""
OpenAI-compatible chat provider (for example a self-hosted model behind an
authenticated gateway).

Used when ``LLM_PROVIDER=openai_compatible``. Every purpose (replies, safety
classifier, recaps) goes to the one configured model. The provider:

- flattens the Anthropic-style system blocks into one system message;
- fits each request into the model's context window: illustrative examples in
  the static prompt are dropped first, then the oldest turns, then the head of
  a single oversized message (the newest words are always kept);
- caps the output allowance, disables "thinking", and strips any think tags;
- supports JSON-schema structured output and SSE streaming;
- limits concurrent requests, since the model shares a machine with other work.

Request and response text is never logged.
"""

from __future__ import annotations

import asyncio
import json
import random
import re
import time
from typing import Any, AsyncIterator, Dict, List, Optional, Tuple

import httpx

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# Measured on the self-hosted Qwen: about 4.2 to 4.4 characters per token for
# English chat (2026-12-02 long-session test). 3.9 keeps a margin; the old 3.2
# overcounted by about a third and dropped conversation turns far too early.
CHARS_PER_TOKEN = 3.9
SAFETY_MARGIN_TOKENS = 512
_THINK = re.compile(r"<think>.*?</think>\s*", re.S | re.I)
_EXAMPLES_XML = re.compile(r"\n?<examples>.*?</examples>\n?", re.S)
_EXAMPLES_MD = re.compile(r"\n# Examples\n.*?(?=\n# Output\b)", re.S)
# Put in front of the first remaining turn when older turns had to be dropped,
# so the model knows the conversation started earlier and doesn't invent or
# deny what it can no longer see.
DROPPED_TURNS_NOTE = (
    "(Earlier messages in this conversation aren't shown here because it has run long. "
    "If they mention something you can't see, say you can't see that part of the conversation "
    "right now and ask them to remind you. Never guess, and never say they didn't mention it.)\n\n"
)
OMITTED_MARK = "\n\n[... part of this text omitted for length ...]\n\n"

_semaphore: Optional[asyncio.Semaphore] = None
_priority_semaphore: Optional[asyncio.Semaphore] = None


def _gate(priority: bool = False) -> asyncio.Semaphore:
    """Concurrency limit for the shared model. Safety checks get their own lane
    so a person's reply is never held waiting for the classifier to queue
    behind other people's replies."""
    global _semaphore, _priority_semaphore
    if priority:
        if _priority_semaphore is None:
            _priority_semaphore = asyncio.Semaphore(2)
        return _priority_semaphore
    if _semaphore is None:
        _semaphore = asyncio.Semaphore(max(1, settings.OPENAI_COMPAT_MAX_CONCURRENCY))
    return _semaphore


class ProviderError(Exception):
    pass


def _estimate(text: str) -> int:
    return int(len(text or "") / CHARS_PER_TOKEN) + 4


def _system_text(system: Any) -> str:
    if isinstance(system, str):
        return system
    parts = []
    for block in system or []:
        if isinstance(block, dict) and block.get("text"):
            parts.append(block["text"])
    return "\n\n".join(parts)


def _content_text(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(str(part.get("text", "")) for part in content if isinstance(part, dict))
    return str(content or "")


def fit_to_context(
    system: str,
    messages: List[Dict[str, Any]],
    *,
    max_output: int,
    context_tokens: int,
) -> Tuple[str, List[Dict[str, str]], Dict[str, Any]]:
    """Return (system, messages, notes) that fit in the context window."""
    budget = context_tokens - max_output - SAFETY_MARGIN_TOKENS
    msgs = [{"role": m.get("role", "user"), "content": _content_text(m.get("content"))} for m in messages]
    notes: Dict[str, Any] = {"examples_dropped": False, "turns_dropped": 0, "truncated": False}

    def total() -> int:
        return _estimate(system) + sum(_estimate(m["content"]) for m in msgs)

    if total() > budget:
        compact = _EXAMPLES_MD.sub("\n", _EXAMPLES_XML.sub("\n", system))
        if compact != system:
            system = compact
            notes["examples_dropped"] = True
    while total() > budget and len(msgs) > 1:
        msgs.pop(0)
        notes["turns_dropped"] += 1
        # Keep the conversation starting on a person's turn.
        while len(msgs) > 1 and msgs[0]["role"] != "user":
            msgs.pop(0)
            notes["turns_dropped"] += 1
    if notes["turns_dropped"] and msgs and msgs[0]["role"] == "user":
        msgs[0]["content"] = DROPPED_TURNS_NOTE + msgs[0]["content"]
    if total() > budget and msgs:
        # One oversized message (a recap prompt with a long transcript): keep its
        # beginning (who this is, their previous profile) and its end (the most
        # recent part) and cut the middle, never the head.
        room_chars = int((budget - _estimate(system)) * CHARS_PER_TOKEN) - 64 - len(OMITTED_MARK)
        content = msgs[-1]["content"]
        if room_chars > 200 and len(content) > room_chars:
            head = int(room_chars * 0.4)
            msgs[-1]["content"] = content[:head] + OMITTED_MARK + content[-(room_chars - head):]
            notes["truncated"] = True
    return system, msgs, notes


def _payload(
    *,
    system: Any,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    stream: bool,
    schema: Optional[Dict[str, Any]] = None,
) -> Tuple[Dict[str, Any], Dict[str, Any]]:
    cap = settings.OPENAI_COMPAT_MAX_OUTPUT_TOKENS
    if schema is not None:
        cap = max(cap, settings.OPENAI_COMPAT_MAX_OUTPUT_TOKENS_JSON)
    max_output = min(max_tokens, cap)
    system_text, msgs, notes = fit_to_context(
        _system_text(system), messages,
        max_output=max_output, context_tokens=settings.OPENAI_COMPAT_CONTEXT_TOKENS,
    )
    body: Dict[str, Any] = {
        "model": settings.OPENAI_COMPAT_MODEL,
        "messages": ([{"role": "system", "content": system_text}] if system_text else []) + msgs,
        "max_tokens": max_output,
        "stream": stream,
    }
    if settings.OPENAI_COMPAT_REASONING_EFFORT:
        body["reasoning_effort"] = settings.OPENAI_COMPAT_REASONING_EFFORT
    if schema is not None:
        body["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "result", "schema": schema, "strict": True},
        }
    if stream:
        body["stream_options"] = {"include_usage": True}
    return body, notes


def _headers() -> Dict[str, str]:
    if not settings.OPENAI_COMPAT_API_KEY or not settings.OPENAI_COMPAT_BASE_URL:
        raise ProviderError("OPENAI_COMPAT_BASE_URL and OPENAI_COMPAT_API_KEY must be set")
    return {
        "Authorization": f"Bearer {settings.OPENAI_COMPAT_API_KEY}",
        "Content-Type": "application/json",
        "User-Agent": "ThirdwheelBackend/1.0",
    }


def _url() -> str:
    return settings.OPENAI_COMPAT_BASE_URL.rstrip("/") + "/chat/completions"


def _clean(text: str) -> str:
    return _THINK.sub("", text or "")


def _stop_reason(finish: Optional[str]) -> Optional[str]:
    return {"stop": "end_turn", "length": "max_tokens"}.get(finish or "", finish)


# Cloudflare (in front of the self-hosted gateway) answers 520-524, and 524
# whenever the origin hasn't started answering within 100 seconds.
_RETRYABLE = (429, 500, 502, 503, 504, 520, 521, 522, 523, 524)


async def _collect_stream(
    body: Dict[str, Any], *, timeout: float, max_retries: int, priority: bool = False,
) -> Dict[str, Any]:
    """
    Make a completion by streaming it and putting the pieces together. A long
    answer then starts arriving within seconds, so the 100-second limit of the
    proxy in front of the gateway never cuts off a structured answer (recaps,
    context-graph extraction) that takes longer to write.
    """
    last: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        parts: List[str] = []
        usage: Dict[str, Any] = {}
        finish: Optional[str] = None
        retry = True
        try:
            async with _gate(priority):
                async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, read=timeout)) as client:
                    async with client.stream("POST", _url(), headers=_headers(), json=body) as response:
                        if response.status_code != 200:
                            last = ProviderError(f"HTTP {response.status_code}")
                            retry = response.status_code in _RETRYABLE
                        else:
                            done = False
                            async for line in response.aiter_lines():
                                if not line.startswith("data: "):
                                    continue
                                data = line[6:].strip()
                                if data == "[DONE]":
                                    done = True
                                    break
                                try:
                                    event = json.loads(data)
                                except ValueError:
                                    continue
                                if event.get("usage"):
                                    usage = event["usage"]
                                for choice in event.get("choices") or []:
                                    if choice.get("finish_reason"):
                                        finish = choice["finish_reason"]
                                    delta = (choice.get("delta") or {}).get("content")
                                    if delta:
                                        parts.append(delta)
                            if done or finish:
                                return {
                                    "choices": [{"message": {"content": "".join(parts)}, "finish_reason": finish}],
                                    "usage": usage,
                                }
                            last = ProviderError("stream ended without completion")
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
        if not retry:
            break
        if attempt < max_retries:
            await asyncio.sleep(min(4.0, 0.6 * (2 ** attempt)) + random.random() * 0.3)
    raise ProviderError(f"request failed: {type(last).__name__ if last else 'unknown'}")


async def _post_with_retries(
    body: Dict[str, Any], *, timeout: float, max_retries: int, priority: bool = False,
) -> Dict[str, Any]:
    last: Optional[Exception] = None
    for attempt in range(max_retries + 1):
        try:
            async with _gate(priority):
                async with httpx.AsyncClient(timeout=timeout) as client:
                    response = await client.post(_url(), headers=_headers(), json=body)
            if response.status_code == 200:
                return response.json()
            last = ProviderError(f"HTTP {response.status_code}")
            if response.status_code not in _RETRYABLE:
                break
        except (httpx.HTTPError, ValueError) as exc:
            last = exc
        if attempt < max_retries:
            await asyncio.sleep(min(4.0, 0.6 * (2 ** attempt)) + random.random() * 0.3)
    raise ProviderError(f"request failed: {type(last).__name__ if last else 'unknown'}")


async def complete(
    *,
    system: Any,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    timeout: float,
    max_retries: int,
    schema: Optional[Dict[str, Any]] = None,
    priority: bool = False,
) -> Dict[str, Any]:
    """Whole completion: {"text", "stop_reason", "input_tokens", "output_tokens", "notes"}."""
    body, notes = _payload(system=system, messages=messages, max_tokens=max_tokens, stream=True, schema=schema)
    data = await _collect_stream(body, timeout=timeout, max_retries=max_retries, priority=priority)
    choice = (data.get("choices") or [{}])[0]
    usage = data.get("usage") or {}
    return {
        "text": _clean((choice.get("message") or {}).get("content") or ""),
        "stop_reason": _stop_reason(choice.get("finish_reason")),
        "input_tokens": usage.get("prompt_tokens"),
        "output_tokens": usage.get("completion_tokens"),
        "notes": notes,
    }


async def stream(
    *,
    system: Any,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    timeout: float,
    final: Dict[str, Any],
) -> AsyncIterator[str]:
    """Yield text deltas; fills `final` with stop_reason and usage when done."""
    body, notes = _payload(system=system, messages=messages, max_tokens=max_tokens, stream=True)
    final["notes"] = notes
    in_think = False
    async with _gate():
        async with httpx.AsyncClient(timeout=httpx.Timeout(timeout, read=timeout)) as client:
            async with client.stream("POST", _url(), headers=_headers(), json=body) as response:
                if response.status_code != 200:
                    raise ProviderError(f"HTTP {response.status_code}")
                done = False
                async for line in response.aiter_lines():
                    if not line.startswith("data: "):
                        continue
                    data = line[6:].strip()
                    if data == "[DONE]":
                        done = True
                        break
                    try:
                        event = json.loads(data)
                    except ValueError:
                        continue
                    if event.get("usage"):
                        final["input_tokens"] = event["usage"].get("prompt_tokens")
                        final["output_tokens"] = event["usage"].get("completion_tokens")
                    for choice in event.get("choices") or []:
                        if choice.get("finish_reason"):
                            final["stop_reason"] = _stop_reason(choice["finish_reason"])
                        delta = (choice.get("delta") or {}).get("content") or ""
                        if not delta:
                            continue
                        # Drop any reasoning text the model emits despite the setting.
                        if "<think>" in delta:
                            in_think = True
                        if in_think:
                            if "</think>" in delta:
                                in_think = False
                                delta = delta.split("</think>", 1)[1].lstrip()
                            else:
                                continue
                        if delta:
                            yield delta
                if not done:
                    raise ProviderError("stream ended without completion")
