"""
Deterministic offline responses for DEMO_MODE.

The real engine and this mock share call sites (``purpose`` strings), so demo
mode exercises the same orchestration, persistence and WebSocket protocol as
production without any network calls.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import re
from typing import Any, AsyncIterator, Dict, List

from app.llm.client import LLMResult

_PRIVATE_REPLIES = [
    "That sounds like it has been sitting heavily with you. When you say it again now, what feels most important for me to understand?",
    "I can hear how tired you are of this loop. What happened right before things started to go sideways?",
    "It makes sense that you'd pull back when it feels like you aren't being heard. What do you wish your partner could see in that moment?",
    "Thank you for being honest about that. Part of you sounds hurt, and part of you sounds ready to try something different. Which part is louder today?",
]

_JOINT_REPLIES = [
    "[[next={other}; expect=reflect; len=medium]]\n{latest}, thank you for saying that so directly. {other}, before you respond, could you tell {latest} what you heard, in your own words?",
    "[[next={other}; expect=answer; len=medium]]\n{other}, what feels most important for {latest} to understand about your side right now?",
    "[[next={latest}; expect=answer; len=medium]]\nLet's slow this down for a second. {latest}, what do you need from {other} in moments like this one?",
]

_OPENERS = {
    "private_opener": "Hi, it's good to see you. This is your space to think out loud. What's on your mind today?",
    "joint_opener": "[[next=both; expect=answer; len=medium]]\nWelcome, both of you. I'm glad you're here together. To start, what would each of you like to get out of our time today?",
}

_CRISIS_KEYWORDS = (
    "kill myself", "suicide", "end my life", "don't want to be here", "hurt myself",
    "better off without me", "want to die", "hit me", "afraid of him", "afraid of her",
)


def _pick(options: List[str], seed_text: str) -> str:
    digest = hashlib.sha256(seed_text.encode("utf-8")).digest()
    return options[digest[0] % len(options)]


def _last_user_text(messages: List[Dict[str, Any]]) -> str:
    for message in reversed(messages or []):
        if message.get("role") == "user":
            content = message.get("content")
            if isinstance(content, str):
                return content
            if isinstance(content, list):
                return " ".join(
                    block.get("text", "") for block in content if isinstance(block, dict)
                )
    return ""


def _speaker_names(text: str) -> List[str]:
    names: List[str] = []
    for name in re.findall(r'<message from="([^"]+)">', text or ""):
        if name not in names:
            names.append(name)
    return names


def _reply_text(purpose: str, messages: List[Dict[str, Any]]) -> str:
    latest = _last_user_text(messages)
    if purpose in _OPENERS:
        return _OPENERS[purpose]
    if purpose == "crisis_reply":
        return (
            "I'm really glad you told me. I want to make sure you're safe right now. "
            "Are you thinking about ending your life, or about hurting yourself? "
            "There are support options on your screen right now, and if you're in immediate danger, please contact emergency services."
        )
    if purpose == "joint_reply":
        names = _speaker_names(latest) or ["Partner"]
        latest_name = names[-1]
        other = next((n for n in names if n != latest_name), "your partner")
        return _pick(_JOINT_REPLIES, latest).format(latest=latest_name, other=other)
    if purpose == "intake_reflection":
        return (
            "Thank you for telling me all of this. It sounds like you want to feel closer and to stop "
            "getting stuck in the same arguments. We can take that one step at a time."
        )
    return _pick(_PRIVATE_REPLIES, latest)


async def complete_text(*, purpose: str, system: Any, messages: List[Dict[str, Any]], model: str) -> LLMResult:
    await asyncio.sleep(0.05)
    text = _reply_text(purpose, messages)
    return LLMResult(text=text, model="demo-mock", purpose=purpose, latency_ms=50, stop_reason="end_turn")


async def stream_text(*, purpose: str, system: Any, messages: List[Dict[str, Any]]) -> AsyncIterator[str]:
    text = _reply_text(purpose, messages)
    for index, word in enumerate(text.split(" ")):
        await asyncio.sleep(0.02)
        yield word if index == 0 else f" {word}"


def _default_for(schema: Dict[str, Any]) -> Any:
    if "enum" in schema:
        return schema["enum"][0]
    kind = schema.get("type")
    if isinstance(kind, list):
        kind = next((k for k in kind if k != "null"), kind[0])
    if kind == "object":
        props = schema.get("properties", {})
        return {key: _default_for(props[key]) for key in schema.get("required", list(props))}
    if kind == "array":
        return []
    if kind == "boolean":
        return False
    if kind in {"integer", "number"}:
        return 0
    if kind == "null":
        return None
    return ""


_CHUNK_LINE = re.compile(r"^\[(\d+)\] ([^:\n]+): (.+)$", re.M)
_STATED = (
    (re.compile(r"\bI (?:really )?(prefer|like|love|enjoy)\b([^.!?\n]+)", re.I), "preference"),
    (re.compile(r"\b(?:my goal is to|I want to|I'd like to|I would like to|I hope to)\b([^.!?\n]+)", re.I), "goal"),
)


def _demo_memory(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    One private fact for the first clear preference or goal the person states in the conversation part
    of a private memory extraction, in the real extraction's shape; nothing otherwise. Lets demo mode
    and the browser tests exercise the memory list, forgetting and privacy rules.
    """
    conversation = _last_user_text(messages).split("CONVERSATION (", 1)[-1]
    for line in _CHUNK_LINE.finditer(conversation):
        seq, speaker, text = int(line.group(1)), line.group(2), line.group(3)
        if speaker == "Thirdwheel":
            continue
        for pattern, kind in _STATED:
            found = pattern.search(text)
            if not found:
                continue
            rest = found.group(found.lastindex).rstrip()
            fact = f"{found.group(1).capitalize()}s{rest}." if kind == "preference" else f"Wants to{rest}."
            return [{
                "ref": "f1", "op": "add", "target_id": "", "kind": kind, "text": fact, "entities": [],
                "importance": 3, "confidence": 0.9, "valid_from": "", "sensitivity": "none",
                "evidence_quote": found.group(0).strip(), "evidence_seq": seq,
                "share_consent_quote": "", "share_label": "",
            }]
    return []


async def complete_json(
    *,
    purpose: str,
    system: Any,
    messages: List[Dict[str, Any]],
    schema: Dict[str, Any],
    model: str,
) -> tuple[Dict[str, Any], LLMResult]:
    await asyncio.sleep(0.02)
    payload = _default_for(schema)
    fact_fields = schema.get("properties", {}).get("facts", {}).get("items", {}).get("properties", {})
    if purpose == "context_graph_extract" and "share_consent_quote" in fact_fields:  # private graph only
        payload["facts"] = _demo_memory(messages)
    latest = _last_user_text(messages).lower()
    if purpose == "safety_classifier" and any(k in latest for k in _CRISIS_KEYWORDS):
        payload.update({"risk_level": "high", "categories": ["suicide_self_harm"]})
    if purpose.startswith("session_summary") and isinstance(payload, dict):
        if "title" in payload:
            payload["title"] = "Talking it through"
        for key in ("summary_for_user", "shared_summary"):
            if key in payload:
                payload[key] = (
                    "You talked about what has been weighing on you and what you want to feel more of. "
                    "A next step is to notice the moment things start to escalate."
                )
    result = LLMResult(
        text=json.dumps(payload), model="demo-mock", purpose=purpose, latency_ms=20, stop_reason="end_turn"
    )
    return payload, result
