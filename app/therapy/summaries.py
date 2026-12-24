"""
End-of-session processing: recap, long-term memory, redacted joint guidance.

Private session  -> SessionSummary (visible to that person), UserProfile
                    update, optional JointGuidanceContext (sanitized).
Joint session    -> SessionSummary shared by both partners,
                    RelationshipProfile update.
"""

from __future__ import annotations

import json
import re
import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import (
    CheckIn,
    SafetyEvent,
    Group,
    JointGuidanceContext,
    PrivateUserContext,
    RelationshipProfile,
    Session as SessionModel,
    SessionSummary,
    User,
    UserProfile,
)
from app.llm import LLMError, complete_json
from app.therapy import engine, prompts, transcript
from app.utils.logger import get_logger

logger = get_logger(__name__)

PROFILE_KEYS = ("summary", "goals", "themes", "what_helps", "people", "identity_notes")
RELATIONSHIP_KEYS = ("summary", "patterns", "strengths", "agreements", "open_threads")


def _public_profile_view(profile: Dict[str, Any]) -> Dict[str, Any]:
    return {k: profile.get(k) for k in PROFILE_KEYS if profile.get(k)}


LIST_CAP = 6


def _merge_list(new: Any, old: Any, cap: int = LIST_CAP) -> list:
    """New items first, then earlier ones the writer left out, without duplicates."""
    out, seen = [], set()
    for item in list(new or []) + list(old or []):
        key = str(item).strip().lower()
        if key and key not in seen:
            seen.add(key)
            out.append(item)
    return out[:cap]


def _merge_people(new: Any, old: Any) -> list:
    """Merge by name: an updated entry replaces the old one; people not mentioned
    this time are kept (a short session must not erase someone)."""
    merged: Dict[str, Dict[str, Any]] = {}
    order: list = []
    for person in list(old or []) + list(new or []):
        if not isinstance(person, dict) or not str(person.get("name") or "").strip():
            continue
        key = str(person["name"]).strip().lower()
        if key not in merged:
            order.append(key)
        merged[key] = {**merged.get(key, {}), **{k: v for k, v in person.items() if v}}
    return [merged[k] for k in order][:12]


def _merge_profile(previous: Dict[str, Any], new_profile: Dict[str, Any]) -> Dict[str, Any]:
    """Fold the writer's profile into the previous one without losing facts.
    The writer is asked to keep earlier facts; this enforces it for lists and
    people, which smaller models tend to rewrite from the latest session only."""
    updated = dict(previous)
    if new_profile.get("summary"):
        updated["summary"] = new_profile["summary"]
    for key in ("goals", "themes", "what_helps", "identity_notes"):
        merged = _merge_list(new_profile.get(key), previous.get(key))
        if merged:
            updated[key] = merged
    people = _merge_people(new_profile.get("people"), previous.get("people"))
    if people:
        updated["people"] = people
    return updated


def _merge_relationship(previous: Dict[str, Any], new_profile: Dict[str, Any]) -> Dict[str, Any]:
    """Shared memory accumulates: agreements, strengths and patterns from earlier
    joint sessions stay unless the writer restates them. Open threads are the
    writer's current view (resolved ones should drop off)."""
    updated = dict(previous)
    for key in ("summary", "open_threads"):
        if new_profile.get(key):
            updated[key] = new_profile[key]
    for key, cap in (("agreements", 8), ("strengths", LIST_CAP), ("patterns", LIST_CAP)):
        merged = _merge_list(new_profile.get(key), previous.get(key), cap=cap)
        if merged:
            updated[key] = merged
    return updated


def session_deleted(db: DBSession, session_id: uuid.UUID) -> bool:
    """
    Whether the session no longer exists: deleting an account deletes its sessions, sometimes while
    their recap is being written. The database then refuses every write for them (all memory rows
    reference the account or the session), so the caller stops. Roll back a failed transaction first.
    False when the database can't answer.
    """
    try:
        return db.query(SessionModel.id).filter(SessionModel.id == session_id).first() is None
    except Exception:  # noqa: BLE001
        return False


async def _update_context_graph(db: DBSession, session: SessionModel) -> None:
    """Finish the session's graph extraction before the recap is written. Never raises."""
    from app.context_graph import service as context_graph
    from app.context_graph import store as graph_store

    session_id = session.id  # read now: after a failed write the row can't be loaded again
    try:
        if session.type == "joint" and (session.current_context or {}).get("ended_reason") == "safety":
            # Nothing from a session that ended for safety goes into shared memory.
            graph_store.forget_couple_session(db, session.id, session.group_id)
            db.commit()
            return
        await context_graph.extract_session(db, session, final=True)
        if session.type != "joint" and session.participants and context_graph.enabled():
            # Tidy up after the session: retire what's no longer true, merge what's said twice.
            from app.context_graph.consolidate import consolidate_session

            await consolidate_session(db, session.participants[0], session.id)
    except Exception:  # noqa: BLE001
        db.rollback()
        if session_deleted(db, session_id):
            return  # deleted meanwhile; summarize_session reports it
        logger.exception("context_graph_final_extraction_failed session=%s", session_id)


async def summarize_session(db: DBSession, session: SessionModel) -> Dict[str, Any]:
    """
    Create the recap and memory updates for an ended session. Never raises.
    {"status": "deleted"} if the session was deleted meanwhile: then nothing was written.
    """
    session_id = session.id
    if db.query(SessionSummary).filter(SessionSummary.session_id == session_id).first():
        return {"status": "exists"}
    lines = engine.load_lines(db, session_id)
    if not any(line.is_human for line in lines):
        return {"status": "empty"}
    await _update_context_graph(db, session)
    try:
        if session_deleted(db, session_id):
            return {"status": "deleted"}  # before the recap's model call
        if session.type == "joint":
            return await _summarize_joint(db, session, lines)
        return await _summarize_private(db, session, lines)
    except LLMError as exc:
        logger.warning("session_summary_failed session=%s reason=%s", session_id, type(exc).__name__)
        db.rollback()
        return {"status": "failed"}
    except Exception:  # noqa: BLE001
        db.rollback()
        if session_deleted(db, session_id):
            return {"status": "deleted"}
        logger.exception("session_summary_crashed session=%s", session_id)
        return {"status": "failed"}


# "Can you not remember the stuff about my sister?" What was asked stays out of
# the new recap and profile, and comes out of everything already kept too
# (forget_in_memory): earlier recaps, the guide's notes on them, the profile.
_FORGET_REQUEST = re.compile(
    r"\b(?:can|could|would) you (?:please )?(?:not (?:remember|keep|store|save)|forget)\b[^.?!\n]*"
    r"|\bplease (?:don['’]?t|do not) (?:remember|keep|store|save|write down)\b[^.?!\n]*"
    r"|\b(?:don['’]?t|do not) (?:keep|store|save|write down) (?:that|this|it|any|the|what)\b[^.?!\n]*"
    r"|\b(?:forget|erase|delete) (?:what i said|that part|everything i said|the (?:stuff|part|bit|thing)s? about)\b[^.?!\n]*"
    r"|\bi don['’]?t want you to (?:remember|keep|know)\b[^.?!\n]*",
    re.I,
)


def forget_requests(lines) -> List[str]:
    found: List[str] = []
    for line in lines:
        if not getattr(line, "is_human", False):
            continue
        for match in _FORGET_REQUEST.finditer(line.content or ""):
            found.append(match.group(0).strip()[:200])
    return found[:5]


def forget_request_lines(lines) -> List[tuple]:
    """(message number, whole message) for each message that asks not to remember something."""
    return [
        (line.sequence_number, (line.content or "")[:600])
        for line in lines
        if getattr(line, "is_human", False) and _FORGET_REQUEST.search(line.content or "")
    ]


def _scrub_sentences(text: str, names: List[str]) -> str:
    if not text or not names:
        return text
    sentences = re.split(r"(?<=[.!?])\s+", text)
    kept = [x for x in sentences if not any(re.search(rf"\b{re.escape(n)}\b", x, re.I) for n in names)]
    return " ".join(kept).strip()


_NOT_A_TOPIC = {"it", "that", "this", "stuff", "things", "thing", "what", "everything", "anything", "them",
                "him", "her", "me", "us", "all", "any", "some"}


def _forget_terms(requests: List[str]) -> set:
    """Topic words from the requests themselves ("the stuff about my sister" -> sister)."""
    terms = set()
    for request in requests:
        for match in re.finditer(r"\babout (?:my |the |our |his |her |their |that |what (?:i said about )?)?([a-z][a-z'\-]+)", request, re.I):
            word = match.group(1).lower()
            if word not in _NOT_A_TOPIC:
                terms.add(word)
    return terms


def _mentions(text: str, terms) -> bool:
    return any(re.search(rf"\b{re.escape(t)}\b", str(text), re.I) for t in terms)


def _drop_forgotten(profile: Dict[str, Any], requests: List[str]) -> tuple:
    """Remove what the client asked not to keep: people named or described in
    the request ("my sister"), and lines and sentences about them or the topic.
    Returns (profile, the terms used)."""
    text = " ".join(requests).lower()
    terms = set(_forget_terms(requests))
    people = [p for p in (profile.get("people") or []) if isinstance(p, dict)]

    def named(person: Dict[str, Any]) -> bool:
        for key in ("name", "relation"):
            value = str(person.get(key) or "").strip().lower()
            if value and (re.search(rf"\b{re.escape(value)}\b", text) or value in terms):
                return True
        return False

    dropped = [p for p in people if named(p)]
    for person in dropped:
        for key in ("name", "relation"):
            value = str(person.get(key) or "").strip()
            if value:
                terms.add(value.lower())
    if not terms:
        return profile, []
    out = dict(profile)
    if dropped:
        out["people"] = [p for p in people if p not in dropped]
    for key in ("goals", "themes", "what_helps", "identity_notes"):
        if out.get(key):
            out[key] = [i for i in out[key] if not _mentions(i, terms)]
    if out.get("summary"):
        out["summary"] = _scrub_sentences(out["summary"], sorted(terms))
    return out, sorted(terms)


def _scrub_value(value: Any, terms) -> Any:
    """Every sentence and list item that mentions the terms, at any depth."""
    if isinstance(value, str):
        return _scrub_sentences(value, sorted(terms))
    if isinstance(value, list):
        return [_scrub_value(v, terms) for v in value if not (isinstance(v, str) and _mentions(v, terms))]
    if isinstance(value, dict):
        return {k: _scrub_value(v, terms) for k, v in value.items()}
    return value


def forget_in_memory(db: DBSession, user_id: Any, requests: List[str]) -> List[str]:
    """
    "Can you not remember the stuff about the Seattle job?": what's already
    kept goes too, not just what the next recap would have said. The profile,
    earlier recaps (which the person sees in their history) and the guide's
    notes on them all lose it; testing found an old note bringing it back.
    Returns the terms used.
    """
    user_uuid = user_id if isinstance(user_id, uuid.UUID) else uuid.UUID(str(user_id))
    terms = set(_forget_terms(requests))
    profile_row = db.query(UserProfile).filter(UserProfile.user_id == user_uuid).first()
    if profile_row is not None and profile_row.data:
        updated, used = _drop_forgotten(dict(profile_row.data), requests)
        if used:
            profile_row.data = updated
            terms |= set(used)
    if not terms:
        return []
    for row in db.query(SessionSummary).filter(SessionSummary.user_id == user_uuid, SessionSummary.scope == "private"):
        data, internal = _scrub_value(row.data or {}, terms), _scrub_value(row.internal or {}, terms)
        if data != (row.data or {}):
            row.data = data
        if internal != (row.internal or {}):
            row.internal = internal
    for row in db.query(PrivateUserContext).filter(PrivateUserContext.user_id == user_uuid):
        data = _scrub_value(row.data or {}, terms)
        if data != (row.data or {}):
            row.data = data
    return sorted(terms)


def _scrub_recap(recap: Dict[str, Any], terms: List[str]) -> Dict[str, Any]:
    out = dict(recap)
    for key in ("summary", "next_time"):
        if out.get(key):
            out[key] = _scrub_sentences(out[key], terms)
    for key in ("takeaways", "practices"):
        if out.get(key):
            out[key] = [i for i in out[key] if not _mentions(i, terms)]
    return out


# Shown in session history, which a partner who checks the phone can open.
SAFE_RECAP = {
    "title": "Time for yourself",
    "summary": "You took some time for yourself today. This space is here whenever you want it.",
    "takeaways": [],
    "practices": [],
    "next_time": "",
}


def _at_risk_from_partner(db: DBSession, session: SessionModel, user_uuid) -> bool:
    events = db.query(SafetyEvent).filter(SafetyEvent.session_id == session.id).all()
    return any(
        "intimate_partner_violence" in (e.categories or [])
        and e.level in ("moderate", "high", "imminent")
        and not str(e.source or "").endswith("/concern")
        and (e.user_id is None or e.user_id == user_uuid)
        for e in events
    )


async def _summarize_private(db: DBSession, session: SessionModel, lines) -> Dict[str, Any]:
    user_uuid = session.participants[0]
    user = db.query(User).filter(User.id == user_uuid).first()
    profile_row = db.query(UserProfile).filter(UserProfile.user_id == user_uuid).first()
    previous = dict(profile_row.data or {}) if profile_row else {}

    from app.therapy.memory import _active_group_id

    partner_name = None
    in_relationship = False
    group_id = session.group_id or _active_group_id(db, user_uuid)
    if group_id:
        group = db.query(Group).filter(Group.id == group_id).first()
        if group:
            partner_id = group.partner2_id if group.partner1_id == user_uuid else group.partner1_id
            partner = db.query(User).filter(User.id == partner_id).first() if partner_id else None
            partner_name = partner.name if partner else None
            in_relationship = bool(partner_id) and group.status == "active"

    prompt = (
        f"Client: {user.name if user else 'Client'}\n"
        f"Partner: {partner_name or 'not connected in the app'}\n"
        f"Relationship using the app together: {'yes' if in_relationship else 'no'}\n\n"
        f"Previous profile (JSON):\n{json.dumps(_public_profile_view(previous), ensure_ascii=False)}\n\n"
        f"Intake answers (JSON):\n{json.dumps(previous.get('intake') or {}, ensure_ascii=False)}\n\n"
        f"Session transcript:\n{transcript.plain_transcript(lines, therapist_label='Thirdwheel', limit=400)}"
    )
    forgotten = forget_requests(lines)
    if forgotten:
        prompt += (
            "\n\nThe client asked you not to keep some things: "
            + "; ".join(f'"{f}"' for f in forgotten)
            + ". Leave those topics, and anyone they name, out of the recap, the note and the profile entirely, "
            "and don't mention the request."
        )
    payload, _ = await complete_json(
        purpose="session_summary_private",
        system=prompts.PRIVATE_SUMMARY_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        schema=prompts.PRIVATE_SUMMARY_SCHEMA,
        model=settings.utility_model,
        max_tokens=8000,
        effort="medium",
        timeout=120.0,
    )

    recap = {
        "title": payload.get("title", "").strip(),
        "summary": payload.get("summary_for_user", "").strip(),
        "takeaways": payload.get("takeaways") or [],
        "practices": payload.get("practices") or [],
        "next_time": payload.get("next_time", "").strip(),
    }
    note = payload.get("therapist_note", "").strip()
    updated = _merge_profile(previous, payload.get("profile") or {})
    if forgotten:
        updated, terms = _drop_forgotten(updated, forgotten)
        terms = sorted(set(terms) | set(forget_in_memory(db, user_uuid, forgotten)))
        if terms:
            recap = _scrub_recap(recap, terms)
            note = _scrub_sentences(note, terms)
    if _at_risk_from_partner(db, session, user_uuid):
        # Someone described violence or control by their partner: the recap
        # in their history says nothing a partner reading the phone could use.
        # Continuity lives in the internal note, which is never shown.
        recap = dict(SAFE_RECAP)
    db.add(SessionSummary(
        session_id=session.id,
        scope="private",
        group_id=session.group_id,
        user_id=user_uuid,
        data=recap,
        internal={"therapist_note": note},
        created_at=datetime.utcnow(),
    ))

    updated["updated_at"] = datetime.utcnow().isoformat()
    if profile_row is None:
        db.add(UserProfile(user_id=user_uuid, data=updated))
    else:
        profile_row.data = updated

    # Only a content-free pacing setting may flow from a private session to
    # joint sessions, and never from a session that touched on safety.
    guidance_saved = False
    safety_flagged = db.query(SafetyEvent.id).filter(SafetyEvent.session_id == session.id).first() is not None
    screen = (previous.get("intake") or {}).get("safety_screen")
    wants_gentle = payload.get("joint_pacing") == "gentle"
    if in_relationship and wants_gentle and not safety_flagged and screen not in {"sometimes", "yes"}:
        db.add(JointGuidanceContext(
            id=uuid.uuid4(),
            group_id=group_id,
            subject_user_id=user_uuid,
            source_session_id=session.id,
            data={
                "pacing": "gentle",
                "source": "pacing_setting",
                "created_at": datetime.utcnow().isoformat(),
                "source_session_id": str(session.id),
            },
            active=True,
            created_at=datetime.utcnow(),
        ))
        guidance_saved = True

    db.commit()
    return {"status": "ok", "guidance_saved": guidance_saved}


async def _summarize_joint(db: DBSession, session: SessionModel, lines) -> Dict[str, Any]:
    if (session.current_context or {}).get("ended_reason") == "safety":
        # Nothing about why it ended goes into shared memory or the recap both
        # partners read (research/02 section 6.6); the shared profile is untouched.
        db.add(SessionSummary(
            session_id=session.id,
            scope="joint",
            group_id=session.group_id,
            user_id=None,
            data={
                "title": "Joint session",
                "summary": "This session ended early. Thirdwheel will check in with each of you privately.",
                "takeaways": [],
                "practices": [],
                "next_time": "",
            },
            internal={},
        ))
        db.commit()
        return {"status": "ok"}
    users = {u.id: u.name for u in db.query(User).filter(User.id.in_(session.participants)).all()}
    names = [users.get(p, "Partner") for p in session.participants]
    rp_row = db.query(RelationshipProfile).filter(RelationshipProfile.group_id == session.group_id).first()
    previous = dict(rp_row.data or {}) if rp_row else {}

    prompt = (
        f"Partners: {', '.join(names)}\n\n"
        f"Previous shared profile (JSON):\n{json.dumps({k: previous.get(k) for k in RELATIONSHIP_KEYS if previous.get(k)}, ensure_ascii=False)}\n\n"
        f"Session transcript:\n{transcript.plain_transcript(lines, therapist_label='Thirdwheel', limit=400)}"
    )
    payload, _ = await complete_json(
        purpose="session_summary_joint",
        system=prompts.JOINT_SUMMARY_SYSTEM,
        messages=[{"role": "user", "content": prompt}],
        schema=prompts.JOINT_SUMMARY_SCHEMA,
        model=settings.utility_model,
        max_tokens=8000,
        effort="medium",
        timeout=120.0,
    )

    db.add(SessionSummary(
        session_id=session.id,
        scope="joint",
        group_id=session.group_id,
        user_id=None,
        data={
            "title": payload.get("title", "").strip(),
            "summary": payload.get("shared_summary", "").strip(),
            "takeaways": payload.get("takeaways") or [],
            "practices": payload.get("practices") or [],
            "next_time": payload.get("next_time", "").strip(),
        },
        internal={"therapist_note": payload.get("therapist_note", "").strip()},
        created_at=datetime.utcnow(),
    ))

    updated = _merge_relationship(previous, payload.get("relationship_profile") or {})
    updated["updated_at"] = datetime.utcnow().isoformat()
    if rp_row is None:
        db.add(RelationshipProfile(group_id=session.group_id, data=updated))
    else:
        rp_row.data = updated
    db.commit()
    return {"status": "ok"}


def has_undecided_tasks(db: DBSession, session: SessionModel) -> bool:
    return (
        db.query(CheckIn.id)
        .filter(CheckIn.created_from_session == session.id, CheckIn.status == "proposed")
        .first()
        is not None
    )


def summary_payload(db: DBSession, session_id: uuid.UUID) -> Optional[Dict[str, Any]]:
    row = db.query(SessionSummary).filter(SessionSummary.session_id == session_id).first()
    if not row:
        return None
    data = dict(row.data or {})
    data["scope"] = row.scope
    data["createdAt"] = row.created_at.isoformat() if row.created_at else None
    return data
