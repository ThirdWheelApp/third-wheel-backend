"""
Async Claude access for the therapy engine.

Design rules:
- Never block the event loop: everything goes through ``AsyncAnthropic``.
- Never log conversation content. Logs carry purpose, model, latency and token
  counts only, because every prompt here can contain someone's private life.
- Model capabilities differ (effort, refusal fallbacks), so request shapes are
  derived from the model name instead of being hard-coded per call site.
- In DEMO_MODE no network call is made; ``app.llm.mock`` supplies deterministic
  responses so the whole app can be exercised offline.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional

import anthropic
import httpx

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)


class LLMError(Exception):
    """The model call failed (network, API error, timeout, unparseable output)."""


class LLMRefusal(LLMError):
    """The model (and any fallback) declined to answer."""


@dataclass
class LLMResult:
    text: str
    model: str
    purpose: str
    latency_ms: int
    input_tokens: int = 0
    output_tokens: int = 0
    cache_read_tokens: int = 0
    cache_write_tokens: int = 0
    stop_reason: Optional[str] = None

    def metrics(self) -> Dict[str, Any]:
        return {
            "agent_type": self.purpose,
            "model": self.model,
            "input_tokens": self.input_tokens + self.cache_read_tokens + self.cache_write_tokens,
            "output_tokens": self.output_tokens,
            "latency_ms": self.latency_ms,
        }


# ---------------------------------------------------------------------------
# Model capabilities
# ---------------------------------------------------------------------------

_FAMILY_VERSION = re.compile(r"claude-(opus|sonnet|haiku|fable|mythos)-(\d+)(?:-(\d+))?")

# Models that accept the server-side refusal fallback beta with "default" routing.
_FALLBACK_MODELS = {
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
    "claude-sonnet-5-5",
}
_FALLBACK_BETA = "server-side-fallback-2026-07-01"


def _family_version(model: str) -> tuple[str, int, int]:
    match = _FAMILY_VERSION.search(model or "")
    if not match:
        return ("", 0, 0)
    family, major, minor = match.group(1), int(match.group(2)), match.group(3)
    # Dated snapshot suffixes (e.g. -20251001) are not minor versions.
    minor_value = int(minor) if minor and len(minor) <= 2 else 0
    return (family, major, minor_value)


def supports_effort(model: str) -> bool:
    """Whether ``output_config.effort`` is accepted by this model."""
    family, major, minor = _family_version(model)
    if not family:
        return False
    if major >= 5:
        return True
    if major == 4 and family == "opus" and minor >= 5:
        return True
    if major == 4 and family == "sonnet" and minor >= 6:
        return True
    return False


def _effort_for(model: str, effort: Optional[str]) -> Optional[str]:
    if not effort or not supports_effort(model):
        return None
    family, major, minor = _family_version(model)
    if family == "opus" and major == 4 and minor == 5 and effort not in {"low", "medium", "high"}:
        return "high"
    return effort


def _uses_fallbacks(model: str) -> bool:
    return settings.LLM_ENABLE_REFUSAL_FALLBACKS and model in _FALLBACK_MODELS


# ---------------------------------------------------------------------------
# Client
# ---------------------------------------------------------------------------

_client: Optional[anthropic.AsyncAnthropic] = None


def _get_client() -> anthropic.AsyncAnthropic:
    global _client
    if _client is None:
        if not settings.ANTHROPIC_API_KEY:
            raise LLMError("ANTHROPIC_API_KEY is not configured")
        _client = anthropic.AsyncAnthropic(
            api_key=settings.ANTHROPIC_API_KEY,
            max_retries=2,
            timeout=60.0,
        )
    return _client


def _build_params(
    *,
    model: str,
    system: Any,
    messages: List[Dict[str, Any]],
    max_tokens: int,
    effort: Optional[str],
    cache: bool,
    json_schema: Optional[Dict[str, Any]] = None,
) -> Dict[str, Any]:
    params: Dict[str, Any] = {
        "model": model,
        "max_tokens": max_tokens,
        "messages": messages,
    }
    if system:
        params["system"] = system
    output_config: Dict[str, Any] = {}
    resolved_effort = _effort_for(model, effort)
    if resolved_effort:
        output_config["effort"] = resolved_effort
    if json_schema is not None:
        output_config["format"] = {"type": "json_schema", "schema": json_schema}
    if output_config:
        params["output_config"] = output_config
    if cache:
        params["cache_control"] = {"type": "ephemeral"}
    return params


def _text_of(message: Any) -> str:
    parts = []
    for block in getattr(message, "content", None) or []:
        if getattr(block, "type", None) == "text":
            parts.append(block.text)
    return "".join(parts)


def _result_from(message: Any, *, model: str, purpose: str, started: float) -> LLMResult:
    usage = getattr(message, "usage", None)
    return LLMResult(
        text=_text_of(message),
        model=getattr(message, "model", None) or model,
        purpose=purpose,
        latency_ms=int((time.perf_counter() - started) * 1000),
        input_tokens=getattr(usage, "input_tokens", 0) or 0,
        output_tokens=getattr(usage, "output_tokens", 0) or 0,
        cache_read_tokens=getattr(usage, "cache_read_input_tokens", 0) or 0,
        cache_write_tokens=getattr(usage, "cache_creation_input_tokens", 0) or 0,
        stop_reason=getattr(message, "stop_reason", None),
    )


def _log_result(result: LLMResult) -> None:
    logger.info(
        "llm_call purpose=%s model=%s latency_ms=%s in=%s cache_read=%s cache_write=%s out=%s stop=%s",
        result.purpose,
        result.model,
        result.latency_ms,
        result.input_tokens,
        result.cache_read_tokens,
        result.cache_write_tokens,
        result.output_tokens,
        result.stop_reason,
    )



# Read timeout for streamed replies from the self-hosted model (time to first
# token can exceed a minute while other requests are queued on the GPU).
SELF_HOSTED_STREAM_TIMEOUT_S = 90.0


def _fallback_ready() -> bool:
    return bool(
        settings.LLM_FALLBACK_TO_OPENAI_COMPAT
        and settings.OPENAI_COMPAT_BASE_URL
        and settings.OPENAI_COMPAT_API_KEY
    )


def _openai_compatible() -> bool:
    return (settings.LLM_PROVIDER or "").strip().lower() in {"openai_compatible", "openai-compatible", "openai"}


def is_configured() -> bool:
    """Check the selected provider without making a model request."""
    if settings.DEMO_MODE:
        return True
    if _openai_compatible():
        return bool((settings.OPENAI_COMPAT_BASE_URL or "").strip()
                    and (settings.OPENAI_COMPAT_API_KEY or "").strip())
    return bool((settings.ANTHROPIC_API_KEY or "").strip())


async def _compat_complete(
    *, purpose: str, system: Any, messages: List[Dict[str, Any]], max_tokens: int,
    timeout: float, max_retries: int, schema: Optional[Dict[str, Any]] = None,
) -> LLMResult:
    from app.llm import openai_compat

    started = time.perf_counter()
    # Replies get the self-hosted floor (a busy GPU queues requests); the safety
    # classifier keeps its own bound because a reply hold waits on it.
    if not purpose.startswith("safety"):
        timeout = max(timeout, SELF_HOSTED_STREAM_TIMEOUT_S)
    try:
        out = await openai_compat.complete(
            system=system, messages=messages, max_tokens=max_tokens,
            timeout=timeout, max_retries=max_retries, schema=schema,
            priority=purpose.startswith("safety"),
        )
    except Exception as exc:  # noqa: BLE001 - transport, HTTP and config errors
        logger.warning("llm_call_failed purpose=%s provider=openai_compatible error=%s", purpose, str(exc)[:120])
        raise LLMError(f"{purpose} failed: {type(exc).__name__}") from exc
    result = LLMResult(
        text=out["text"], model=settings.OPENAI_COMPAT_MODEL, purpose=purpose,
        latency_ms=int((time.perf_counter() - started) * 1000),
        input_tokens=out.get("input_tokens") or 0, output_tokens=out.get("output_tokens") or 0,
        stop_reason=out.get("stop_reason"),
    )
    _log_result(result)
    return result


async def complete_text(
    *,
    purpose: str,
    system: Any,
    messages: List[Dict[str, Any]],
    model: Optional[str] = None,
    max_tokens: int = 1500,
    effort: Optional[str] = "low",
    cache: bool = True,
    timeout: float = 60.0,
    max_retries: int = 2,
) -> LLMResult:
    """Single non-streaming text completion."""
    model = model or settings.therapist_model
    if settings.DEMO_MODE:
        from app.llm import mock

        return await mock.complete_text(purpose=purpose, system=system, messages=messages, model=model)
    if _openai_compatible():
        return await _compat_complete(
            purpose=purpose, system=system, messages=messages, max_tokens=max_tokens,
            timeout=timeout, max_retries=max_retries,
        )

    params = _build_params(
        model=model, system=system, messages=messages, max_tokens=max_tokens,
        effort=effort, cache=cache,
    )
    started = time.perf_counter()
    client = _get_client().with_options(timeout=timeout, max_retries=max_retries)
    try:
        if _uses_fallbacks(model):
            message = await client.beta.messages.create(
                **params, betas=[_FALLBACK_BETA], fallbacks="default"
            )
        else:
            message = await client.messages.create(**params)
    except (anthropic.APIError, httpx.HTTPError) as exc:
        logger.warning("llm_call_failed purpose=%s model=%s error=%s", purpose, model, type(exc).__name__)
        if _fallback_ready():
            logger.warning("llm_fallback purpose=%s to=openai_compatible", purpose)
            return await _compat_complete(
                purpose=purpose, system=system, messages=messages, max_tokens=max_tokens,
                timeout=max(timeout, 60.0), max_retries=1,
            )
        raise LLMError(f"{purpose} failed: {type(exc).__name__}") from exc

    result = _result_from(message, model=model, purpose=purpose, started=started)
    _log_result(result)
    if result.stop_reason == "refusal":
        raise LLMRefusal(f"{purpose} refused")
    return result


async def complete_json(
    *,
    purpose: str,
    system: Any,
    messages: List[Dict[str, Any]],
    schema: Dict[str, Any],
    model: Optional[str] = None,
    max_tokens: int = 2000,
    effort: Optional[str] = "low",
    timeout: float = 45.0,
    max_retries: int = 2,
) -> tuple[Dict[str, Any], LLMResult]:
    """Structured-output completion; returns (parsed_json, result)."""
    model = model or settings.utility_model
    if settings.DEMO_MODE:
        from app.llm import mock

        return await mock.complete_json(purpose=purpose, system=system, messages=messages, schema=schema, model=model)

    if _openai_compatible():
        result = await _compat_complete(
            purpose=purpose, system=system, messages=messages, max_tokens=max_tokens,
            timeout=timeout, max_retries=max_retries, schema=schema,
        )
    else:
        params = _build_params(
            model=model, system=system, messages=messages, max_tokens=max_tokens,
            effort=effort, cache=False, json_schema=schema,
        )
        started = time.perf_counter()
        client = _get_client().with_options(timeout=timeout, max_retries=max_retries)
        try:
            message = await client.messages.create(**params)
            result = _result_from(message, model=model, purpose=purpose, started=started)
            _log_result(result)
        except (anthropic.APIError, httpx.HTTPError) as exc:
            logger.warning("llm_call_failed purpose=%s model=%s error=%s", purpose, model, type(exc).__name__)
            if not _fallback_ready():
                raise LLMError(f"{purpose} failed: {type(exc).__name__}") from exc
            logger.warning("llm_fallback purpose=%s to=openai_compatible", purpose)
            result = await _compat_complete(
                purpose=purpose, system=system, messages=messages, max_tokens=max_tokens,
                timeout=max(timeout, 60.0), max_retries=1, schema=schema,
            )
    if result.stop_reason == "refusal":
        raise LLMRefusal(f"{purpose} refused")
    try:
        payload = json.loads(result.text)
    except (TypeError, ValueError) as exc:
        payload = _extract_json_object(result.text)
        if payload is None:
            raise LLMError(f"{purpose} returned unparseable JSON") from exc
    if not isinstance(payload, dict):
        raise LLMError(f"{purpose} returned non-object JSON")
    return payload, result


def _extract_json_object(text: str) -> Optional[Dict[str, Any]]:
    if not text:
        return None
    start = text.find("{")
    end = text.rfind("}")
    if start == -1 or end <= start:
        return None
    try:
        value = json.loads(text[start:end + 1])
    except ValueError:
        return None
    return value if isinstance(value, dict) else None


class TextStream:
    """
    Async iterator over text deltas from a streamed reply.

    ``result`` is populated once the stream finishes. Closing the iterator
    early (``aclose`` or task cancellation) closes the HTTP stream.
    """

    def __init__(
        self,
        *,
        purpose: str,
        system: Any,
        messages: List[Dict[str, Any]],
        model: Optional[str] = None,
        max_tokens: int = 1500,
        effort: Optional[str] = "low",
        cache: bool = True,
        timeout: float = 60.0,
        max_retries: int = 2,
    ) -> None:
        self.purpose = purpose
        self.max_retries = max_retries
        self.model = model or settings.therapist_model
        self.system = system
        self.messages = messages
        self.max_tokens = max_tokens
        self.effort = effort
        self.cache = cache
        self.timeout = timeout
        self.text = ""
        self.result: Optional[LLMResult] = None

    def __aiter__(self) -> AsyncIterator[str]:
        return self._run()

    async def _run(self) -> AsyncIterator[str]:
        if settings.DEMO_MODE:
            from app.llm import mock

            started = time.perf_counter()
            async for chunk in mock.stream_text(purpose=self.purpose, system=self.system, messages=self.messages):
                self.text += chunk
                yield chunk
            self.result = LLMResult(
                text=self.text, model="demo-mock", purpose=self.purpose,
                latency_ms=int((time.perf_counter() - started) * 1000),
                stop_reason="end_turn",
            )
            return

        use_compat = _openai_compatible()
        if not use_compat and _fallback_ready():
            # Try Anthropic first; if it fails before any text, switch below.
            try:
                async for chunk in self._run_anthropic():
                    yield chunk
                return
            except LLMRefusal:
                raise
            except LLMError:
                if self.text:
                    raise
                logger.warning("llm_fallback purpose=%s to=openai_compatible (stream)", self.purpose)
                use_compat = True
        if use_compat:
            from app.llm import openai_compat

            started = time.perf_counter()
            final: Dict[str, Any] = {}
            try:
                async for chunk in openai_compat.stream(
                    system=self.system, messages=self.messages, max_tokens=self.max_tokens,
                    # The self-hosted model shares a GPU: the first token can take
                    # well over the Anthropic read timeout when it is busy.
                    timeout=max(self.timeout, SELF_HOSTED_STREAM_TIMEOUT_S), final=final,
                ):
                    self.text += chunk
                    yield chunk
            except asyncio.CancelledError:
                raise
            except Exception as exc:  # noqa: BLE001
                logger.warning(
                    "llm_stream_failed purpose=%s provider=openai_compatible error=%s", self.purpose, type(exc).__name__
                )
                raise LLMError(f"{self.purpose} stream failed: {type(exc).__name__}") from exc
            self.result = LLMResult(
                text=self.text, model=settings.OPENAI_COMPAT_MODEL, purpose=self.purpose,
                latency_ms=int((time.perf_counter() - started) * 1000),
                input_tokens=final.get("input_tokens") or 0, output_tokens=final.get("output_tokens") or 0,
                stop_reason=final.get("stop_reason") or "end_turn",
            )
            _log_result(self.result)
            return

        async for chunk in self._run_anthropic():
            yield chunk

    async def _run_anthropic(self) -> AsyncIterator[str]:
        params = _build_params(
            model=self.model, system=self.system, messages=self.messages,
            max_tokens=self.max_tokens, effort=self.effort, cache=self.cache,
        )
        started = time.perf_counter()
        client = _get_client().with_options(timeout=self.timeout, max_retries=self.max_retries)
        try:
            if _uses_fallbacks(self.model):
                manager = client.beta.messages.stream(
                    **params, betas=[_FALLBACK_BETA], fallbacks="default"
                )
            else:
                manager = client.messages.stream(**params)
            async with manager as stream:
                async for chunk in stream.text_stream:
                    if chunk:
                        self.text += chunk
                        yield chunk
                final = await stream.get_final_message()
        except asyncio.CancelledError:
            raise
        except Exception as exc:  # noqa: BLE001 - mid-stream transport errors are not APIError
            logger.warning(
                "llm_stream_failed purpose=%s model=%s error=%s", self.purpose, self.model, type(exc).__name__
            )
            raise LLMError(f"{self.purpose} stream failed: {type(exc).__name__}") from exc

        self.result = _result_from(final, model=self.model, purpose=self.purpose, started=started)
        self.result.text = self.text or self.result.text
        _log_result(self.result)
        if self.result.stop_reason == "refusal":
            # Partial output from a refused response is incomplete: discard it.
            raise LLMRefusal(f"{self.purpose} refused")


def stream_text(**kwargs: Any) -> TextStream:
    return TextStream(**kwargs)
