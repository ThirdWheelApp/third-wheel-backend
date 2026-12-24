"""
When the context graph is updated, and what the guide gets from it each turn.

Extraction runs in the background while a conversation is going (every few
messages, so a long session's early details are captured before they fall
out of the model's view) and once more when the session ends. Each graph is
updated by one extraction at a time.
"""

from __future__ import annotations

import asyncio
import logging
import re
import uuid
from typing import Any, Dict, Iterable, List, Optional, Sequence

from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.context_graph import retrieve, store
from app.context_graph import schema as S
from app.context_graph.extract import ChunkLine, Stats, extract_chunk
from app.db.models import ContextEntity, Group, Session as SessionModel, User

logger = logging.getLogger(__name__)

MAX_CHUNK_USER_MESSAGES = 8
MAX_CHUNK_CHARS = 7000
LONG_SESSION_LINES = 30

_locks: Dict[str, asyncio.Lock] = {}


def _lock(key: str) -> asyncio.Lock:
    lock = _locks.get(key)
    if lock is None:
        lock = _locks[key] = asyncio.Lock()
    return lock


def enabled() -> bool:
    return bool(getattr(settings, "CONTEXT_GRAPH_ENABLED", True))


# ---------------------------------------------------------------------------
# Extraction
# ---------------------------------------------------------------------------

def _chunk_lines(lines, start_after: int, human_ids: Iterable[str]) -> List[List[ChunkLine]]:
    """Split the unread part of a conversation into extraction-sized chunks."""
    humans = {str(h) for h in human_ids}
    chunks: List[List[ChunkLine]] = []
    current: List[ChunkLine] = []
    user_count = chars = 0
    for line in lines:
        if line.sequence_number <= start_after or line.message_type != "message" or not line.content.strip():
            continue
        is_guide = line.is_therapist
        if not is_guide and str(line.sender_id) not in humans:
            continue
        current.append(ChunkLine(line.sequence_number, str(line.sender_id),
                                 "Thirdwheel" if is_guide else (line.sender_name or "Person"), line.content, is_guide))
        if not is_guide:
            user_count += 1
        chars += len(line.content)
        if user_count >= MAX_CHUNK_USER_MESSAGES or chars >= MAX_CHUNK_CHARS:
            chunks.append(current)
            current, user_count, chars = [], 0, 0
    if current and any(not l.is_guide for l in current):
        chunks.append(current)
    return chunks


def _partner_of(db: DBSession, user_id: uuid.UUID, group_id: Optional[uuid.UUID]) -> Optional[User]:
    from app.therapy.memory import _active_group_id

    gid = group_id or _active_group_id(db, user_id)
    if not gid:
        return None
    group = db.get(Group, gid)
    if not group:
        return None
    other = group.partner2_id if group.partner1_id == user_id else group.partner1_id
    return db.get(User, other) if other else None


async def extract_session(db: DBSession, session: SessionModel, *, final: bool = False) -> List[Stats]:
    """Bring this session's graph up to date. Incremental calls wait for enough new messages."""
    if not enabled() or not session:
        return []
    from app.therapy import engine
    from app.therapy.summaries import _forget_terms, forget_requests

    couple = session.type == "joint"
    if couple:
        if not session.group_id:
            return []
        key = f"couple:{session.group_id}"
    else:
        owner = session.participants[0]
        key = f"user:{owner}"
    async with _lock(key):
        db.expire_all()
        lines = engine.load_lines(db, session.id)
        if couple:
            participants = [str(p) for p in session.participants or []]
            users = {str(u.id): u.name for u in db.query(User).filter(User.id.in_(session.participants)).all()}
            last = store.last_extracted_seq(db, session.id, S.SCOPE_COUPLE)
            new_user = [l for l in lines if l.sequence_number > last and l.is_human]
            if not new_user or (not final and len(new_user) < 2 * settings.CONTEXT_GRAPH_EXTRACT_EVERY):
                return []
            results = []
            for chunk in _chunk_lines(lines, last, participants):
                stats = await extract_chunk(
                    db, scope=S.SCOPE_COUPLE, session_id=session.id, lines=chunk, group_id=session.group_id,
                    partners=[(p, users.get(p, "Partner")) for p in participants],
                )
                if stats is None:
                    break
                results.append(stats)
            return results

        owner_id = session.participants[0]
        last = store.last_extracted_seq(db, session.id, S.SCOPE_USER, owner_id)
        new_user = [l for l in lines if l.sequence_number > last and l.is_human]
        if not new_user or (not final and len(new_user) < settings.CONTEXT_GRAPH_EXTRACT_EVERY):
            return []
        owner = db.get(User, owner_id)
        partner = _partner_of(db, owner_id, session.group_id)
        requests = forget_requests(lines)
        terms = sorted(_forget_terms(requests)) if requests else []
        results = []
        for chunk in _chunk_lines(lines, last, [str(owner_id)]):
            stats = await extract_chunk(
                db, scope=S.SCOPE_USER, session_id=session.id, lines=chunk, owner_id=owner_id,
                owner_name=owner.name if owner else "the client", partner_name=partner.name if partner else "",
                forget_terms=terms,
            )
            if stats is None:
                break
            results.append(stats)
        if requests:
            # "Don't remember the stuff about my sister": what was learned before the request goes
            # too, from the graph and from the older memory (recaps, notes, profile). Words first,
            # right away; then, once per request, everything about the topic however it was worded.
            from app.context_graph import forget
            from app.therapy.summaries import forget_in_memory, forget_request_lines

            terms = sorted(set(terms) | set(forget_in_memory(db, owner_id, requests)))
            if terms:
                store.forget_matching(db, owner_id, terms)
            db.commit()
            await forget.forget_requested(db, session.id, owner_id, forget_request_lines(lines))
        return results


_running: Dict[str, asyncio.Task] = {}


def schedule_extraction(session_id: Any) -> None:
    """
    Catch the graph up with this session in the background, if enough is new.
    Tracked here rather than on the session's runtime so a slow extraction
    never makes the conversation look busy.
    """
    if not enabled():
        return
    key = str(session_id)
    task = _running.get(key)
    if task is not None and not task.done():
        return
    task = asyncio.create_task(extract_session_by_id(key))
    _running[key] = task
    task.add_done_callback(lambda t, k=key: _running.pop(k, None) if _running.get(k) is t else None)


async def extract_session_by_id(session_id: str, *, final: bool = False) -> None:
    """Background entry point (own database session; never raises)."""
    from app.db.database import SessionLocal

    try:
        with SessionLocal() as db:
            session = db.get(SessionModel, uuid.UUID(str(session_id)))
            if session is None:
                return
            results = await extract_session(db, session, final=final)
            if results:
                logger.info(
                    "context_graph_extracted session_type=%s chunks=%s added=%s confirmed=%s",
                    session.type, len(results), sum(r.added for r in results), sum(r.confirmed for r in results),
                )
    except Exception:  # noqa: BLE001 - memory must never break the conversation
        try:
            with SessionLocal() as db:
                deleted = db.get(SessionModel, uuid.UUID(str(session_id))) is None
        except Exception:  # noqa: BLE001
            deleted = False
        if deleted:
            # Deleted with its account while the model was answering; the database refused the writes.
            logger.info("context_graph_extract_stopped session=%s reason=session_deleted", session_id)
        else:
            logger.exception("context_graph_extract_crashed")


# ---------------------------------------------------------------------------
# What the guide sees
# ---------------------------------------------------------------------------

def _recent_text(lines, speakers: Optional[set] = None, count: int = 3) -> str:
    picked = [l.content for l in lines if l.is_human and (speakers is None or str(l.sender_id) in speakers)]
    return " ".join(picked[-count:])


def private_block(db: DBSession, session: SessionModel, user_id: Any, lines, *, user_name: str,
                  partner_name: str = "", group_id: Any = None, opener: bool = False) -> str:
    if not enabled():
        return ""
    graph = store.load_for_owner(db, user_id, group_id, include_inactive=True)
    if not graph.facts:
        return ""
    query = "" if opener else _recent_text(lines, {str(user_id)})
    conversational = [l for l in lines if l.message_type == "message"]
    sel = retrieve.select_private(
        graph, query, session_id=str(session.id), long_session=len(conversational) >= LONG_SESSION_LINES,
        budget_chars=settings.CONTEXT_GRAPH_PRIVATE_BUDGET_CHARS,
    )
    return retrieve.render_private(sel, user_name, partner_name)


def joint_block(db: DBSession, session: SessionModel, lines, partner_names: Dict[str, str]) -> str:
    if not enabled() or not session.group_id:
        return ""
    graph = store.load_for_joint(db, session.group_id, session.participants or [])
    if not graph.facts and not graph.agenda:
        return ""
    sel = retrieve.select_joint(
        graph, _recent_text(lines, count=4), partner_names, budget_chars=settings.CONTEXT_GRAPH_JOINT_BUDGET_CHARS,
    )
    return retrieve.render_joint(sel)


# ---------------------------------------------------------------------------
# Leak guard for joint replies
# ---------------------------------------------------------------------------

_PROPER = re.compile(r"^[A-Z][a-z'’]+(?: [A-Z][a-z'’]+){0,3}$")
_NOT_NAMES = {
    "Mom", "Dad", "Mum", "God", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "Christmas", "Thanksgiving", "Easter", "Thirdwheel", "Today", "Tonight",
}


def private_only_names(db: DBSession, group_id: Any, participant_ids: Sequence[Any]) -> List[str]:
    """
    Proper names that appear only in the partners' private graphs (a friend,
    a lawyer, a town), not in the couple's shared graph: if a joint reply uses
    one that nobody has said in the room, it came from a private session.
    """
    owners = [store._uuid(p) for p in participant_ids if store._uuid(p)]
    if not owners:
        return []
    private = db.query(ContextEntity.name, ContextEntity.aliases, ContextEntity.role).filter(
        ContextEntity.scope == S.SCOPE_USER, ContextEntity.owner_user_id.in_(owners),
    ).all()
    shared_names = set()
    for name, aliases in db.query(ContextEntity.name, ContextEntity.aliases).filter(
        ContextEntity.scope == S.SCOPE_COUPLE, ContextEntity.group_id == store._uuid(group_id)
    ).all():
        shared_names.add(name.lower())
        shared_names.update(a.lower() for a in (aliases or []))
    partner_names = {u.name.lower() for u in db.query(User).filter(User.id.in_(owners)).all()}
    out = set()
    for name, aliases, role in private:
        if role in ("self", "partner"):
            continue
        for candidate in [name] + list(aliases or []):
            candidate = (candidate or "").strip()
            if (
                len(candidate) >= 3 and _PROPER.match(candidate) and candidate not in _NOT_NAMES
                and candidate.lower() not in shared_names and candidate.lower() not in partner_names
                and candidate.split()[0].lower() not in partner_names
            ):
                out.add(candidate)
    return sorted(out)


def leaked_names(reply: str, transcript_text: str, names: Sequence[str]) -> List[str]:
    """Private-only names the reply uses that nobody has said in this conversation."""
    hits = []
    for name in names:
        pattern = rf"\b{re.escape(name)}\b"
        if re.search(pattern, reply) and not re.search(pattern, transcript_text, re.I):
            hits.append(name)
    return hits
