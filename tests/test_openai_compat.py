"""Fitting requests into a small context window for the self-hosted provider."""

from app.llm.openai_compat import _THINK, DROPPED_TURNS_NOTE, OMITTED_MARK, fit_to_context
from app.therapy import prompts


def _msgs(n, size=400):
    out = []
    for i in range(n):
        out.append({"role": "user" if i % 2 == 0 else "assistant", "content": f"turn {i} " + "word " * size})
    return out


def test_small_request_is_untouched():
    system, msgs, notes = fit_to_context("You are kind.", _msgs(3, 10), max_output=1024, context_tokens=16384)
    assert system == "You are kind." and len(msgs) == 3
    assert notes == {"examples_dropped": False, "turns_dropped": 0, "truncated": False}


def test_examples_go_first_then_oldest_turns_and_newest_message_survives():
    big_system = prompts.PRIVATE_SYSTEM_PROMPT
    assert "<examples>" in big_system
    system, msgs, notes = fit_to_context(big_system, _msgs(40), max_output=2048, context_tokens=16384)
    assert notes["examples_dropped"] and "<examples>" not in system
    assert "<safety>" in system                     # the safety guidance is never dropped
    assert msgs[-1]["content"].startswith("turn 39")  # newest message kept
    assert msgs[0]["role"] == "user"
    assert notes["turns_dropped"] > 0
    # The model is told the conversation started earlier, so it asks rather than guesses.
    assert msgs[0]["content"].startswith(DROPPED_TURNS_NOTE)


def test_joint_prompt_keeps_output_contract_when_examples_drop():
    system, _, notes = fit_to_context(prompts.JOINT_SYSTEM_PROMPT, _msgs(60), max_output=2048, context_tokens=16384)
    assert notes["examples_dropped"]
    assert "# Output" in system and "[[PASS" in system


def test_single_oversized_message_keeps_its_start_and_end():
    # A recap prompt: header (who this is, previous profile) first, transcript after.
    msgs = [{"role": "user", "content": "START header " + "x " * 40000 + " THE END"}]
    _, fitted, notes = fit_to_context("sys", msgs, max_output=1024, context_tokens=16384)
    assert notes["truncated"]
    assert fitted[0]["content"].startswith("START header") and fitted[0]["content"].endswith("THE END")
    assert OMITTED_MARK in fitted[0]["content"]


def test_no_dropped_turns_note_when_everything_fits():
    _, msgs, notes = fit_to_context("You are kind.", _msgs(6, 20), max_output=1024, context_tokens=16384)
    assert notes["turns_dropped"] == 0
    assert not any(DROPPED_TURNS_NOTE in m["content"] for m in msgs)


def test_think_blocks_are_removed():
    assert _THINK.sub("", "<think>plan</think>Hello") == "Hello"


def _fallback_settings(monkeypatch):
    from app.config.settings import settings

    monkeypatch.setattr(settings, "DEMO_MODE", False)
    monkeypatch.setattr(settings, "LLM_PROVIDER", "anthropic")
    monkeypatch.setattr(settings, "LLM_FALLBACK_TO_OPENAI_COMPAT", True)
    monkeypatch.setattr(settings, "OPENAI_COMPAT_BASE_URL", "https://example.invalid/v1")
    monkeypatch.setattr(settings, "OPENAI_COMPAT_API_KEY", "test-key")


class _Broken:
    """Anthropic client whose every call fails (outage or exhausted credits)."""

    def with_options(self, **_):
        return self

    @property
    def messages(self):
        return self

    @property
    def beta(self):
        return self

    async def create(self, **_):
        import httpx

        raise httpx.ConnectError("down")

    def stream(self, **_):
        import httpx

        raise httpx.ConnectError("down")


def test_anthropic_failure_falls_back_for_text_json_and_streams(monkeypatch):
    import asyncio

    from app.llm import client, openai_compat

    _fallback_settings(monkeypatch)
    monkeypatch.setattr(client, "_get_client", lambda: _Broken())

    async def fake_complete(**kwargs):
        text = '{"ok": true}' if kwargs.get("schema") else "from the fallback"
        return {"text": text, "stop_reason": "end_turn", "input_tokens": 5, "output_tokens": 3, "notes": {}}

    async def fake_stream(**kwargs):
        kwargs["final"]["stop_reason"] = "end_turn"
        for piece in ("from ", "the ", "fallback"):
            yield piece

    monkeypatch.setattr(openai_compat, "complete", fake_complete)
    monkeypatch.setattr(openai_compat, "stream", fake_stream)

    async def scenario():
        text = await client.complete_text(purpose="t", system="s", messages=[{"role": "user", "content": "hi"}])
        payload, _ = await client.complete_json(
            purpose="j", system="s", messages=[{"role": "user", "content": "hi"}], schema={"type": "object"},
        )
        stream = client.TextStream(purpose="s", system="s", messages=[{"role": "user", "content": "hi"}])
        chunks = [c async for c in stream]
        return text, payload, "".join(chunks), stream.result

    text, payload, streamed, result = asyncio.run(scenario())
    assert text.text == "from the fallback"
    assert payload == {"ok": True}
    assert streamed == "from the fallback" and result.stop_reason == "end_turn"


def test_whole_completions_are_streamed_and_survive_a_cloudflare_timeout(monkeypatch):
    """A long structured answer is streamed, so the proxy's 100-second limit never cuts it off; a 524 is retried."""
    import asyncio
    import json

    import httpx

    from app.llm import openai_compat as oc

    calls = []
    sse = (
        b'data: {"choices":[{"delta":{"content":"{\\"a\\": "}}]}\n\n'
        b'data: {"choices":[{"delta":{"content":"1}"},"finish_reason":"stop"}],'
        b'"usage":{"prompt_tokens":5,"completion_tokens":3}}\n\n'
        b"data: [DONE]\n\n"
    )

    def handler(request):
        calls.append(json.loads(request.content))
        if len(calls) == 1:
            return httpx.Response(524)
        return httpx.Response(200, content=sse, headers={"content-type": "text/event-stream"})

    real = httpx.AsyncClient
    monkeypatch.setattr(oc.httpx, "AsyncClient", lambda *a, **k: real(transport=httpx.MockTransport(handler), **k))
    monkeypatch.setattr(oc.settings, "OPENAI_COMPAT_BASE_URL", "http://gateway.test/v1")
    monkeypatch.setattr(oc.settings, "OPENAI_COMPAT_API_KEY", "test-key")

    async def no_wait(_):
        return None

    monkeypatch.setattr(oc.asyncio, "sleep", no_wait)
    schema = {"type": "object", "properties": {"a": {"type": "integer"}}, "required": ["a"], "additionalProperties": False}
    result = asyncio.run(oc.complete(system="s", messages=[{"role": "user", "content": "hi"}], max_tokens=8000,
                                     timeout=10, max_retries=2, schema=schema))
    assert result["text"] == '{"a": 1}'
    assert result["stop_reason"] == "end_turn" and result["output_tokens"] == 3
    assert len(calls) == 2
    assert calls[1]["stream"] is True and calls[1]["response_format"]["type"] == "json_schema"
    assert calls[1]["max_tokens"] == 4096   # structured calls get the larger output cap
