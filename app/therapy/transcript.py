"""
Convert stored chat messages into Claude conversation turns.

Private sessions map 1:1 to user/assistant turns. Joint sessions merge
consecutive partner messages into one user turn in which every message is
wrapped in a speaker tag, so the model always knows who said what and one
partner cannot impersonate the other by typing a fake label.

Formatting is deterministic so the conversation prefix stays byte-identical
from turn to turn and prompt caching keeps working.
"""

from __future__ import annotations

from datetime import datetime

import re
from dataclasses import dataclass
from typing import Dict, Iterable, List, Optional

THERAPIST_SENDER_ID = "therapist"
SYSTEM_SENDER_ID = "system"

PRIVATE_SESSION_START = "(The client opened a private session.)"
_TAG_PATTERN = re.compile(r"</?\s*message\b[^>]*>", re.IGNORECASE)

# Keep transcripts bounded. Sessions rarely get this long; when they do the
# first exchange is kept for framing plus the most recent turns.
MAX_TRANSCRIPT_MESSAGES = 140


@dataclass
class ChatLine:
    sender_id: str
    sender_name: str
    content: str
    sequence_number: int = 0
    message_type: str = "message"
    timestamp: Optional[datetime] = None

    @property
    def is_therapist(self) -> bool:
        return self.sender_id == THERAPIST_SENDER_ID

    @property
    def is_human(self) -> bool:
        return self.sender_id not in {THERAPIST_SENDER_ID, SYSTEM_SENDER_ID} and self.message_type == "message"


def lines_from_models(messages: Iterable) -> List[ChatLine]:
    lines = []
    for m in messages:
        lines.append(
            ChatLine(
                sender_id=str(m.sender_id),
                sender_name=m.sender_name or "",
                content=m.content or "",
                sequence_number=m.sequence_number or 0,
                message_type=getattr(m, "message_type", None) or "message",
                timestamp=getattr(m, "timestamp", None),
            )
        )
    return lines


def _clean(text: str) -> str:
    """Neutralize speaker-tag spoofing and trim whitespace."""
    return _TAG_PATTERN.sub("", (text or "")).strip()


def _bounded(lines: List[ChatLine]) -> List[ChatLine]:
    conversational = [l for l in lines if l.message_type == "message" and l.content.strip()]
    if len(conversational) <= MAX_TRANSCRIPT_MESSAGES:
        return conversational
    head = conversational[:2]
    tail = conversational[-(MAX_TRANSCRIPT_MESSAGES - 2):]
    marker = ChatLine(SYSTEM_SENDER_ID, "", "(Earlier part of this session omitted for length.)", 0, "message")
    return head + [marker] + tail


def _merge(turns: List[Dict[str, str]]) -> List[Dict[str, str]]:
    merged: List[Dict[str, str]] = []
    for turn in turns:
        if merged and merged[-1]["role"] == turn["role"]:
            merged[-1]["content"] += "\n\n" + turn["content"]
        else:
            merged.append(dict(turn))
    return merged


def private_turns(lines: List[ChatLine], session_start_note: str = PRIVATE_SESSION_START) -> List[Dict[str, str]]:
    """User/assistant turns for a 1:1 session. Always starts with a user turn."""
    turns: List[Dict[str, str]] = []
    for line in _bounded(lines):
        if line.is_therapist:
            turns.append({"role": "assistant", "content": line.content.strip()})
        elif line.sender_id == SYSTEM_SENDER_ID:
            turns.append({"role": "user", "content": line.content.strip()})
        else:
            turns.append({"role": "user", "content": _clean(line.content)})
    turns = [t for t in turns if t["content"]]
    if not turns or turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": session_start_note})
    return _merge(turns)


def joint_turns(lines: List[ChatLine], partner_names: List[str]) -> List[Dict[str, str]]:
    """
    Turns for a joint session. Partner messages are wrapped as
    <message from="Name">...</message>; consecutive partner messages share a
    user turn.
    """
    start_note = f"(Joint session opened. In the room: {', '.join(partner_names) or 'two partners'}.)"
    turns: List[Dict[str, str]] = []
    for line in _bounded(lines):
        if line.is_therapist:
            turns.append({"role": "assistant", "content": line.content.strip()})
        elif line.sender_id == SYSTEM_SENDER_ID:
            turns.append({"role": "user", "content": line.content.strip()})
        else:
            name = (line.sender_name or "Partner").replace('"', "'")
            turns.append({
                "role": "user",
                "content": f'<message from="{name}">{_clean(line.content)}</message>',
            })
    turns = [t for t in turns if t["content"]]
    if not turns or turns[0]["role"] != "user":
        turns.insert(0, {"role": "user", "content": start_note})
    return _merge(turns)


def plain_transcript(lines: List[ChatLine], therapist_label: str = "Counselor", limit: int = 30) -> str:
    """Readable 'Name: text' transcript for classifiers and summarizers."""
    out = []
    for line in [l for l in lines if l.content.strip() and l.message_type == "message"][-limit:]:
        speaker = therapist_label if line.is_therapist else (line.sender_name or "Client")
        out.append(f"{speaker}: {_clean(line.content)}")
    return "\n".join(out)


def human_lines_since_last_therapist(lines: List[ChatLine]) -> List[ChatLine]:
    pending: List[ChatLine] = []
    for line in lines:
        if line.is_therapist:
            pending = []
        elif line.is_human:
            pending.append(line)
    return pending


def format_lines(lines: List[ChatLine]) -> str:
    return "\n".join(f"{l.sender_name or 'Client'}: {_clean(l.content)}" for l in lines)


def last_therapist_line(lines: List[ChatLine]) -> Optional[ChatLine]:
    for line in reversed(lines):
        if line.is_therapist:
            return line
    return None
