"""
End-of-session consolidation ("sleep-time" memory work, after Letta's
sleep-time agents and A-MEM's memory evolution).

Extraction sees one part of a conversation and a slice of what's known, so a
long graph collects facts that were true once ("Priya works nights as a
hospital pharmacist" after she switched to days), that a correction should
have replaced ("Tasha, who is a lawyer" after "she's a nurse, I mixed her up
with her wife") and that say the same thing twice. After each private
session, the facts it added or touched are shown next to the older facts
that share their people or words; the model picks which older facts are no
longer true and which say the same thing, and code applies it:
- no longer true: the older fact is superseded by the newer one (kept as
  history with an end date, never deleted);
- the same thing: one is kept and absorbs the others' mentions, evidence and
  sources.
The model only picks numbers. Code refuses anything that would change who may
see something: facts with different visibility or sensitivity are never
merged, a protected fact is never retired, and only an older fact can be
replaced by a newer one.
"""

from __future__ import annotations

import logging
import uuid
from typing import Any, Dict, List, Optional, Set

from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.context_graph import schema as S
from app.context_graph import store
from app.context_graph.retrieve import BM25, tokens
from app.db.models import ContextEpisode, ContextFact, User
from app.llm import LLMError, complete_json

logger = logging.getLogger(__name__)

SCOPE_CONSOLIDATE = "tidy"  # episode scope is 10 characters at most
MAX_FACTS = 70
RELATED_PER_FACT = 4

SYSTEM = """You tidy the memory a relationship coach keeps about one person. You get numbered facts; those marked NEW were learned or confirmed in the latest conversation. Find:
1. replaced: an older fact that is no longer true because a NEW fact says how things are now (they moved, switched shifts, a correction like "she's a nurse, not a lawyer"). Give {"old": n, "new": m}. Only when the new fact says the old one stopped being true. Two pieces of advice, two feelings or two things that happened are both true: leave them.
2. same: facts that say the same thing in different words. Give the numbers, with the most complete one first. Facts about the same person or topic that say different things are not the same.
Leave everything else alone. If nothing applies, return empty lists. JSON only."""

SCHEMA = {
    "type": "object",
    "properties": {
        "replaced": {
            "type": "array",
            "items": {
                "type": "object",
                "properties": {"old": {"type": "integer"}, "new": {"type": "integer"}},
                "required": ["old", "new"],
                "additionalProperties": False,
            },
        },
        "same": {"type": "array", "items": {"type": "array", "items": {"type": "integer"}}},
    },
    "required": ["replaced", "same"],
    "additionalProperties": False,
}


def _related(session_facts: List[ContextFact], older: List[ContextFact], core: Set[str]) -> List[ContextFact]:
    """Older facts that share a (non-core) person or topic, or the most words, with this session's facts."""
    if not older:
        return []
    bm25 = BM25({str(f.id): tokens(f.text) for f in older})
    picked: Dict[str, ContextFact] = {}
    by_id = {str(f.id): f for f in older}
    for fact in session_facts:
        mine = {str(e) for e in (fact.entity_ids or [])} - core
        for other in older:
            if mine & ({str(e) for e in (other.entity_ids or [])} - core):
                picked.setdefault(str(other.id), other)
        scores = bm25.scores(tokens(fact.text))
        for fid, _ in sorted(scores.items(), key=lambda kv: -kv[1])[:RELATED_PER_FACT]:
            picked.setdefault(fid, by_id[fid])
    return list(picked.values())


def _same_thing(a: str, b: str, ignore: Set[str]) -> bool:
    """
    Whether two facts can be one: half the shorter one's words are in the
    other (the couple's names aside). In testing "Biscuit curled up on her
    journal" was merged into "Biscuit was happy to see her", and a merge
    deletes.
    """
    ta, tb = set(tokens(a)) - ignore, set(tokens(b)) - ignore
    if not ta or not tb:
        return False
    return len(ta & tb) / min(len(ta), len(tb)) >= 0.5


def _absorb(keep: ContextFact, other: ContextFact) -> None:
    keep.mention_count = (keep.mention_count or 1) + (other.mention_count or 1)
    keep.evidence = (list(keep.evidence or []) + list(other.evidence or []))[-6:]
    keep.source_session_ids = list(dict.fromkeys([str(s) for s in (keep.source_session_ids or [])]
                                                 + [str(s) for s in (other.source_session_ids or [])]))
    keep.entity_ids = list(dict.fromkeys([str(e) for e in (keep.entity_ids or [])]
                                         + [str(e) for e in (other.entity_ids or [])]))
    keep.importance = max(keep.importance or 1, other.importance or 1)
    keep.valid_from = keep.valid_from or other.valid_from
    keep.last_confirmed_at = max(x for x in (keep.last_confirmed_at, other.last_confirmed_at) if x) \
        if (keep.last_confirmed_at or other.last_confirmed_at) else None


async def consolidate_session(db: DBSession, owner_id: Any, session_id: Any) -> Optional[Dict[str, int]]:
    """Tidy one person's graph after a private session. None if the model couldn't be asked."""
    owner, sid = store._uuid(owner_id), str(session_id)
    active = (
        db.query(ContextFact)
        .filter(ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == owner, ContextFact.status == S.ACTIVE)
        .order_by(ContextFact.created_at)
        .all()
    )
    session_facts = [f for f in active if sid in [str(s) for s in (f.source_session_ids or [])]]
    if not session_facts:
        return {"replaced": 0, "merged": 0}
    graph = store.load_scope(db, S.SCOPE_USER, owner_id=owner)
    core = {e.id for e in graph.entities.values() if e.role in ("self", "partner")}
    user = db.get(User, owner)
    names = set(tokens(" ".join([e.name for e in graph.entities.values() if e.role in ("self", "partner")]
                                + [getattr(user, "name", None) or ""])))
    older = [f for f in active if f not in session_facts]
    shown = (session_facts + _related(session_facts, older, core))[:MAX_FACTS]
    if len(shown) < 2:
        return {"replaced": 0, "merged": 0}
    new_ids = {str(f.id) for f in session_facts}
    listing = "\n".join(
        f"{i}. {'NEW ' if str(f.id) in new_ids else ''}({f.kind}"
        f"{', ' + f.valid_from.strftime('%Y-%m-%d') if f.valid_from else ''}) {f.text[:300]}"
        for i, f in enumerate(shown, start=1)
    )
    try:
        payload, _ = await complete_json(
            purpose="context_graph_consolidate",
            system=SYSTEM,
            messages=[{"role": "user", "content": listing}],
            schema=SCHEMA,
            model=settings.utility_model,
            max_tokens=1500,
            effort="low",
            timeout=240.0,
        )
    except LLMError as exc:
        logger.warning("context_graph_consolidate_failed error=%s", type(exc).__name__)
        return None

    def fact(n: Any) -> Optional[ContextFact]:
        return shown[n - 1] if isinstance(n, int) and 1 <= n <= len(shown) else None

    retired: Set[str] = set()
    replaced = merged = kept_apart = 0
    for pair in payload.get("replaced") or []:
        old, new = fact(pair.get("old")), fact(pair.get("new"))
        if old is None or new is None or old is new or str(old.id) in retired or str(new.id) in retired:
            continue
        if str(new.id) not in new_ids or old.created_at > new.created_at:
            continue  # only something said later can replace something said earlier
        if old.visibility == S.PROTECTED or old.sensitivity == "safety":
            continue  # safety history is never retired by a tidy-up
        old.status = S.SUPERSEDED
        old.valid_to = new.valid_from or new.created_at
        old.superseded_by = new.id
        retired.add(str(old.id))
        replaced += 1
    for group in payload.get("same") or []:
        facts = [f for f in (fact(n) for n in group) if f is not None and str(f.id) not in retired]
        facts = list(dict.fromkeys(facts))
        if len(facts) < 2:
            continue
        keep = facts[0]
        for other in facts[1:]:
            if (other.visibility, other.sensitivity or "none") != (keep.visibility, keep.sensitivity or "none"):
                continue  # never change who may see something by merging
            if other.share_label or other.consent:
                continue
            if not _same_thing(keep.text, other.text, names):
                kept_apart += 1
                continue  # different things about the same person or topic
            _absorb(keep, other)
            for link_owner in db.query(ContextFact).filter(ContextFact.superseded_by == other.id).all():
                link_owner.superseded_by = keep.id
            db.delete(other)
            retired.add(str(other.id))
            merged += 1
    db.add(ContextEpisode(
        id=uuid.uuid4(), scope=SCOPE_CONSOLIDATE, owner_user_id=owner, session_id=store._uuid(session_id),
        from_seq=0, to_seq=0, status="ok",
        stats={"replaced": replaced, "merged": merged, "kept_apart": kept_apart, "shown": len(shown)},
    ))
    db.commit()
    if replaced or merged:
        logger.info("context_graph_consolidated replaced=%s merged=%s shown=%s", replaced, merged, len(shown))
    return {"replaced": replaced, "merged": merged}
