"""
Minimal stand-in for ``AsyncAnthropic().messages.create`` that calls an
OpenAI-compatible endpoint (a self-hosted model), so the eval
simulator and judge can run without Anthropic credits.

Only what the harness uses is implemented: system (str or blocks), messages,
max_tokens, and output_config.format json_schema.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any, Dict, List, Optional

import httpx

from app.llm.openai_compat import _clean, _system_text, fit_to_context


class _Messages:
    def __init__(self, base_url: str, api_key: str, model: str, context_tokens: int, max_output: int):
        self.base_url = base_url.rstrip("/")
        self.api_key = api_key
        self.model = model
        self.context_tokens = context_tokens
        self.max_output = max_output

    async def create(
        self,
        *,
        model: str,
        max_tokens: int,
        messages: List[Dict[str, Any]],
        system: Any = None,
        output_config: Optional[Dict[str, Any]] = None,
        **_: Any,
    ) -> Any:
        max_out = min(max_tokens, self.max_output)
        system_text, msgs, _notes = fit_to_context(
            _system_text(system), messages, max_output=max_out, context_tokens=self.context_tokens,
        )
        body: Dict[str, Any] = {
            "model": self.model,
            "messages": ([{"role": "system", "content": system_text}] if system_text else []) + msgs,
            "max_tokens": max_out,
            "reasoning_effort": "none",
            "stream": False,
        }
        fmt = (output_config or {}).get("format") or {}
        if fmt.get("type") == "json_schema":
            body["response_format"] = {
                "type": "json_schema",
                "json_schema": {"name": "result", "schema": fmt["schema"], "strict": True},
            }
        async with httpx.AsyncClient(timeout=300) as client:
            response = await client.post(
                f"{self.base_url}/chat/completions",
                headers={"Authorization": f"Bearer {self.api_key}", "User-Agent": "ThirdwheelEvals/1.0"},
                json=body,
            )
        response.raise_for_status()
        data = response.json()
        text = _clean(((data.get("choices") or [{}])[0].get("message") or {}).get("content") or "")
        usage = data.get("usage") or {}
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)],
            usage=SimpleNamespace(
                input_tokens=usage.get("prompt_tokens") or 0, output_tokens=usage.get("completion_tokens") or 0,
            ),
        )


class CompatClient:
    def __init__(self, base_url: str, api_key: str, model: str, context_tokens: int = 16384, max_output: int = 2048):
        self.messages = _Messages(base_url, api_key, model, context_tokens, max_output)
