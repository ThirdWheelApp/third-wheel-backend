"""Fitting requests into a small context window for the self-hosted provider."""

from app.llm.openai_compat import _THINK, fit_to_context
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


def test_joint_prompt_keeps_output_contract_when_examples_drop():
    system, _, notes = fit_to_context(prompts.JOINT_SYSTEM_PROMPT, _msgs(60), max_output=2048, context_tokens=16384)
    assert notes["examples_dropped"]
    assert "# Output" in system and "[[PASS" in system


def test_single_oversized_message_keeps_its_end():
    msgs = [{"role": "user", "content": "START " + "x " * 40000 + " THE END"}]
    _, fitted, notes = fit_to_context("sys", msgs, max_output=1024, context_tokens=16384)
    assert notes["truncated"] and fitted[0]["content"].endswith("THE END")


def test_think_blocks_are_removed():
    assert _THINK.sub("", "<think>plan</think>Hello") == "Hello"
