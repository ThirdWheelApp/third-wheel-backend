"""
"Can you not remember the stuff about the Denver job?": forgetting a topic
everywhere it's kept, however it was worded.

Matching words isn't enough. In live testing, removing every sentence that
said "Denver" left "Robin feels guilty about keeping the job application
secret", "whether you even want to take the role" and a profile goal about a
"career opportunity", and the guide brought the job back up. So every note
kept about the person (graph facts, every sentence of their recaps and of the
guide's notes on them, profile items, older notes) is numbered, the model
picks the ones that are about what they asked to forget, and code removes
exactly those. The model can only pick from what's there; it never writes.
Each request is handled once (an episode row with scope "forget" records it).
"""

from __future__ import annotations

import copy
import logging
import re
import uuid
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Sequence, Tuple

from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.context_graph import schema as S
from app.context_graph import store
from app.db.models import ContextEpisode, ContextFact, PrivateUserContext, SessionSummary, UserProfile
from app.llm import LLMError, complete_json

logger = logging.getLogger(__name__)

SCOPE_FORGET = "forget"
MAX_NOTES = 400
_SENTENCE = re.compile(r"(?<=[.!?])\s+")
# Structure, not memory: never shown to the model, never changed.
_SKIP_KEYS = {"intake", "updated_at", "when", "name", "relation", "id", "status", "version"}

SYSTEM = """Someone asked their relationship coach, Thirdwheel, to stop remembering something. You are given their request and numbered notes Thirdwheel has kept about them. Return the numbers of every note that is about what they asked to forget, or that would remind someone of it, however it is worded (for "the Denver job": the application, the role, the interview, the move, keeping it secret). Include notes about the request itself. Leave every other note alone, even if it mentions the same people. JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {"forget": {"type": "array", "items": {"type": "integer"}}},
    "required": ["forget"],
    "additionalProperties": False,
}


def _sentences(text: str) -> List[str]:
    return [s for s in _SENTENCE.split((text or "").strip()) if s.strip()]


def _walk(value: Any, path: Tuple = ()):
    """(path, sentence index or None for a whole list item, text) for every piece of a JSON value."""
    if isinstance(value, str):
        for i, sentence in enumerate(_sentences(value)):
            yield path, i, sentence
    elif isinstance(value, list):
        for i, item in enumerate(value):
            if isinstance(item, str):
                yield path + (i,), None, item
            else:
                yield from _walk(item, path + (i,))
    elif isinstance(value, dict):
        for key, item in value.items():
            if key not in _SKIP_KEYS:
                yield from _walk(item, path + (key,))


def _rebuild(value: Any, path: Tuple, cut_sentences: Dict[Tuple, set], cut_items: set) -> Any:
    if isinstance(value, str):
        cut = cut_sentences.get(path)
        if not cut:
            return value
        return " ".join(s for i, s in enumerate(_sentences(value)) if i not in cut)
    if isinstance(value, list):
        out = []
        for i, item in enumerate(value):
            if isinstance(item, str) and path + (i,) in cut_items:
                continue
            out.append(_rebuild(item, path + (i,), cut_sentences, cut_items))
        return out
    if isinstance(value, dict):
        return {k: (v if k in _SKIP_KEYS else _rebuild(v, path + (k,), cut_sentences, cut_items))
                for k, v in value.items()}
    return value


@dataclass
class _Note:
    text: str
    where: Tuple  # ("fact", fact_id) or ("json", row_key, field, path, sentence_index)


def _collect(db: DBSession, user_id: uuid.UUID) -> Tuple[List[_Note], Dict[Tuple, Any]]:
    notes: List[_Note] = []
    rows: Dict[Tuple, Any] = {}
    for fact in (
        db.query(ContextFact)
        .filter(ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == user_id)
        .order_by(ContextFact.created_at.desc())
        .all()
    ):
        notes.append(_Note(fact.text, ("fact", str(fact.id))))

    def add_json(row_key: Tuple, row: Any, field: str) -> None:
        rows[row_key] = row
        for path, index, text in _walk(getattr(row, field) or {}):
            notes.append(_Note(text, ("json", row_key, field, path, index)))

    profile = db.query(UserProfile).filter(UserProfile.user_id == user_id).first()
    if profile is not None:
        add_json(("profile",), profile, "data")
    for summary in (
        db.query(SessionSummary)
        .filter(SessionSummary.user_id == user_id, SessionSummary.scope == "private")
        .order_by(SessionSummary.created_at.desc())
        .all()
    ):
        key = ("summary", str(summary.session_id))
        add_json(key, summary, "data")
        add_json(key, summary, "internal")
    for legacy in db.query(PrivateUserContext).filter(PrivateUserContext.user_id == user_id).all():
        add_json(("legacy", str(legacy.context_id)), legacy, "data")
    return notes[:MAX_NOTES], rows


async def forget_topic(db: DBSession, user_id: Any, request: str) -> Optional[Dict[str, int]]:
    """
    Remove everything kept about what this request asks to forget. Returns
    counts, or None if the model couldn't be asked (try again later).
    """
    owner = store._uuid(user_id)
    notes, rows = _collect(db, owner)
    if not notes:
        return {"facts": 0, "pieces": 0}
    listing = "\n".join(f"{i}. {n.text[:300]}" for i, n in enumerate(notes, start=1))
    try:
        payload, _ = await complete_json(
            purpose="context_graph_forget",
            system=SYSTEM,
            messages=[{"role": "user", "content": f"Their request: \"{request[:500]}\"\n\nNotes:\n{listing}"}],
            schema=SCHEMA,
            model=settings.utility_model,
            max_tokens=2000,
            effort="low",
            timeout=240.0,
        )
    except LLMError as exc:
        logger.warning("context_graph_forget_failed error=%s", type(exc).__name__)
        return None
    picked = {int(n) for n in payload.get("forget") or [] if isinstance(n, int) and 1 <= n <= len(notes)}

    facts = 0
    cut: Dict[Tuple, Tuple[Dict[Tuple, set], set]] = {}
    for number in picked:
        where = notes[number - 1].where
        if where[0] == "fact":
            row = store.owned_fact(db, owner, where[1])
            if row is not None:
                db.delete(row)
                facts += 1
            continue
        _, row_key, field, path, index = where
        sentences, items = cut.setdefault((row_key, field), ({}, set()))
        if index is None:
            items.add(path)
        else:
            sentences.setdefault(path, set()).add(index)
    for (row_key, field), (sentences, items) in cut.items():
        row = rows[row_key]
        setattr(row, field, _rebuild(copy.deepcopy(getattr(row, field) or {}), (), sentences, items))
    db.flush()
    store._prune_orphan_entities(db, owner)
    return {"facts": facts, "pieces": len(picked) - facts}


def handled(db: DBSession, session_id: Any, user_id: Any, seq: int) -> bool:
    return db.query(ContextEpisode.id).filter(
        ContextEpisode.scope == SCOPE_FORGET,
        ContextEpisode.session_id == store._uuid(session_id),
        ContextEpisode.owner_user_id == store._uuid(user_id),
        ContextEpisode.to_seq == seq,
    ).first() is not None


def mark_handled(db: DBSession, session_id: Any, user_id: Any, seq: int, counts: Dict[str, int]) -> None:
    db.add(ContextEpisode(
        id=uuid.uuid4(), scope=SCOPE_FORGET, owner_user_id=store._uuid(user_id), session_id=store._uuid(session_id),
        from_seq=seq, to_seq=seq, status="ok", stats=counts,
    ))


async def forget_requested(db: DBSession, session_id: Any, user_id: Any, requests: Sequence[Tuple[int, str]]) -> None:
    """Handle each forget request in this conversation once."""
    for seq, text in requests:
        if handled(db, session_id, user_id, seq):
            continue
        counts = await forget_topic(db, user_id, text)
        if counts is not None:
            mark_handled(db, session_id, user_id, seq, counts)
            logger.info("context_graph_forgot facts=%s pieces=%s", counts["facts"], counts["pieces"])
        db.commit()
