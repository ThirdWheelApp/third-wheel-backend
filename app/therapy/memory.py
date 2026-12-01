"""
Loading and rendering longitudinal memory for prompts.

Information-flow rules (enforced here, in one place):
- A person's private memory (UserProfile, their private SessionSummaries,
  their legacy PrivateUserContext rows) is only rendered into that person's
  own private-session prompt.
- Shared memory (RelationshipProfile, joint SessionSummaries, GroupContext,
  tasks) comes only from joint sessions or shared actions, so it may appear in
  either partner's prompts.
- The only private-derived input to a joint prompt is redacted therapist
  guidance (JointGuidanceContext), which is sanitized before storage and is
  phrased as facilitation strategy, never as facts.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session as DBSession

from app.config.prompts import format_joint_guidance_for_llm
from app.db.models import (
    CheckIn,
    Group,
    GroupContext,
    JointGuidanceContext,
    PrivateUserContext,
    RelationshipProfile,
    Session as SessionModel,
    SessionSummary,
    User,
    UserProfile,
)

ACTIVE_TASK_STATUSES = ("active", "awaiting_verification", "needs_work")


def _uuid(value: Any) -> Optional[uuid.UUID]:
    if value is None:
        return None
    if isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


def _days_ago(when: Optional[datetime], now: Optional[datetime] = None) -> Optional[int]:
    if not when:
        return None
    now = now or datetime.utcnow()
    return max(0, (now - when).days)


def _ago_phrase(days: Optional[int]) -> str:
    if days is None:
        return "earlier"
    if days == 0:
        return "earlier today"
    if days == 1:
        return "yesterday"
    if days < 14:
        return f"{days} days ago"
    weeks = days // 7
    return f"about {weeks} weeks ago" if weeks < 9 else "a while ago"


@dataclass
class RelationshipInfo:
    group_id: Optional[uuid.UUID]
    partner_name: Optional[str] = None
    partner_id: Optional[uuid.UUID] = None
    relationship_type: Optional[str] = None
    description: Optional[str] = None
    long_distance: Optional[bool] = None
    partner_connected: bool = False


@dataclass
class PrivateContext:
    user_id: uuid.UUID
    user_name: str
    relationship: RelationshipInfo
    profile: Dict[str, Any] = field(default_factory=dict)
    private_summaries: List[Dict[str, Any]] = field(default_factory=list)
    joint_summaries: List[Dict[str, Any]] = field(default_factory=list)
    relationship_profile: Dict[str, Any] = field(default_factory=dict)
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    legacy_notes: List[str] = field(default_factory=list)
    prior_private_sessions: int = 0
    days_since_last_session: Optional[int] = None


@dataclass
class JointContext:
    group_id: uuid.UUID
    partners: List[Dict[str, Any]]  # [{"id", "name"}] in participant order
    relationship: RelationshipInfo
    relationship_profile: Dict[str, Any] = field(default_factory=dict)
    joint_summaries: List[Dict[str, Any]] = field(default_factory=list)
    tasks: List[Dict[str, Any]] = field(default_factory=list)
    legacy_shared_notes: List[str] = field(default_factory=list)
    guidance_text: str = ""
    has_sensitive_guidance: bool = False
    prior_joint_sessions: int = 0
    days_since_last_joint: Optional[int] = None

    @property
    def partner_names(self) -> List[str]:
        return [p["name"] for p in self.partners]


# ---------------------------------------------------------------------------
# Loading
# ---------------------------------------------------------------------------

def _relationship_info(db: DBSession, group_id: Optional[uuid.UUID], user_id: Optional[uuid.UUID]) -> RelationshipInfo:
    info = RelationshipInfo(group_id=group_id)
    if not group_id:
        return info
    group = db.query(Group).filter(Group.id == group_id).first()
    if not group:
        return info
    info.relationship_type = group.relationship_type
    info.description = group.relationship_description
    info.long_distance = group.is_long_distance
    partner_id = None
    if user_id is not None:
        if group.partner1_id == user_id:
            partner_id = group.partner2_id
        elif group.partner2_id == user_id:
            partner_id = group.partner1_id
    if partner_id:
        partner = db.query(User).filter(User.id == partner_id).first()
        if partner:
            info.partner_name = partner.name
            info.partner_id = partner.id
            info.partner_connected = group.status == "active"
    return info


def _summary_entry(row: SessionSummary, now: datetime) -> Dict[str, Any]:
    data = dict(row.data or {})
    data["when"] = _ago_phrase(_days_ago(row.created_at, now))
    internal = row.internal or {}
    if internal.get("therapist_note"):
        data["therapist_note"] = internal["therapist_note"]
    return data


def task_entries(db: DBSession, group_id: Optional[uuid.UUID], user_ids: List[uuid.UUID]) -> List[Dict[str, Any]]:
    if not group_id:
        return []
    rows = (
        db.query(CheckIn)
        .filter(CheckIn.group_id == group_id, CheckIn.status.in_(ACTIVE_TASK_STATUSES))
        .order_by(CheckIn.created_at.desc())
        .limit(8)
        .all()
    )
    names = {u.id: u.name for u in db.query(User).filter(User.id.in_(user_ids)).all()} if user_ids else {}
    entries = []
    for row in rows:
        progress = row.progress or {}
        entries.append({
            "title": row.title,
            "who": names.get(row.assigned_to, "one partner"),
            "frequency": row.frequency or "",
            "progress": f"{progress.get('completed', 0)}/{progress.get('total', '?')}",
            "status": row.status,
        })
    return entries


def load_private_context(db: DBSession, session: SessionModel, user_id: str) -> PrivateContext:
    now = datetime.utcnow()
    user_uuid = _uuid(user_id)
    group_uuid = session.group_id
    user = db.query(User).filter(User.id == user_uuid).first()
    relationship = _relationship_info(db, group_uuid, user_uuid)

    profile_row = db.query(UserProfile).filter(UserProfile.user_id == user_uuid).first()
    private_rows = (
        db.query(SessionSummary)
        .filter(SessionSummary.user_id == user_uuid, SessionSummary.scope == "private")
        .order_by(SessionSummary.created_at.desc())
        .limit(3)
        .all()
    )
    joint_rows: List[SessionSummary] = []
    relationship_profile: Dict[str, Any] = {}
    if group_uuid:
        joint_rows = (
            db.query(SessionSummary)
            .filter(SessionSummary.group_id == group_uuid, SessionSummary.scope == "joint")
            .order_by(SessionSummary.created_at.desc())
            .limit(2)
            .all()
        )
        rp = db.query(RelationshipProfile).filter(RelationshipProfile.group_id == group_uuid).first()
        relationship_profile = dict(rp.data or {}) if rp else {}

    legacy_notes: List[str] = []
    if group_uuid:
        legacy_rows = (
            db.query(PrivateUserContext)
            .filter(PrivateUserContext.user_id == user_uuid, PrivateUserContext.group_id == group_uuid)
            .order_by(PrivateUserContext.created_at.desc())
            .limit(12)
            .all()
        )
        legacy_notes = [str((r.data or {}).get("text", "")).strip() for r in legacy_rows if (r.data or {}).get("text")]

    previous_sessions = (
        db.query(SessionModel)
        .filter(
            SessionModel.type == "private",
            SessionModel.participants.any(user_uuid),
            SessionModel.id != session.id,
        )
        .order_by(SessionModel.created_at.desc())
        .all()
    )
    last_started = next((s.started_at or s.created_at for s in previous_sessions), None)

    return PrivateContext(
        user_id=user_uuid,
        user_name=user.name if user else "there",
        relationship=relationship,
        profile=dict(profile_row.data or {}) if profile_row else {},
        private_summaries=[_summary_entry(r, now) for r in private_rows],
        joint_summaries=[_summary_entry(r, now) for r in joint_rows],
        relationship_profile=relationship_profile,
        tasks=task_entries(db, group_uuid, [u for u in [user_uuid, relationship.partner_id] if u]),
        legacy_notes=legacy_notes,
        prior_private_sessions=len(previous_sessions),
        days_since_last_session=_days_ago(last_started, now),
    )


def load_joint_context(db: DBSession, session: SessionModel) -> JointContext:
    now = datetime.utcnow()
    group_uuid = session.group_id
    participant_ids = [p if isinstance(p, uuid.UUID) else _uuid(p) for p in (session.participants or [])]
    users = {u.id: u for u in db.query(User).filter(User.id.in_(participant_ids)).all()} if participant_ids else {}
    partners = [{"id": pid, "name": users[pid].name if pid in users else "Partner"} for pid in participant_ids]

    relationship = _relationship_info(db, group_uuid, participant_ids[0] if participant_ids else None)
    rp = db.query(RelationshipProfile).filter(RelationshipProfile.group_id == group_uuid).first()
    joint_rows = (
        db.query(SessionSummary)
        .filter(SessionSummary.group_id == group_uuid, SessionSummary.scope == "joint")
        .order_by(SessionSummary.created_at.desc())
        .limit(3)
        .all()
    )
    legacy_rows = (
        db.query(GroupContext)
        .filter(GroupContext.group_id == group_uuid)
        .order_by(GroupContext.created_at.desc())
        .limit(10)
        .all()
    )
    guidance_rows = (
        db.query(JointGuidanceContext)
        .filter(JointGuidanceContext.group_id == group_uuid, JointGuidanceContext.active == True)  # noqa: E712
        .order_by(JointGuidanceContext.created_at.desc())
        .limit(6)
        .all()
    )
    guidance_payloads = [row.data for row in guidance_rows if row.data]
    has_sensitive = any(int((g or {}).get("sensitivity_level", 0) or 0) >= 7 for g in guidance_payloads)

    previous_joint = (
        db.query(SessionModel)
        .filter(SessionModel.group_id == group_uuid, SessionModel.type == "joint", SessionModel.id != session.id)
        .order_by(SessionModel.created_at.desc())
        .all()
    )
    last_started = next((s.started_at or s.created_at for s in previous_joint), None)

    return JointContext(
        group_id=group_uuid,
        partners=partners,
        relationship=relationship,
        relationship_profile=dict(rp.data or {}) if rp else {},
        joint_summaries=[_summary_entry(r, now) for r in joint_rows],
        tasks=task_entries(db, group_uuid, participant_ids),
        legacy_shared_notes=[str((r.data or {}).get("text", "")).strip() for r in legacy_rows if (r.data or {}).get("text")],
        guidance_text=format_joint_guidance_for_llm(guidance_payloads),
        has_sensitive_guidance=has_sensitive,
        prior_joint_sessions=len(previous_joint),
        days_since_last_joint=_days_ago(last_started, now),
    )


# ---------------------------------------------------------------------------
# Rendering
# ---------------------------------------------------------------------------

def _bullets(items: List[Any], limit: int = 6) -> str:
    cleaned = [str(i).strip() for i in (items or []) if str(i).strip()]
    return "\n".join(f"- {i}" for i in cleaned[:limit])


def _render_summary(entry: Dict[str, Any], include_note: bool) -> str:
    parts = [f"{entry.get('title') or 'Session'} ({entry.get('when', 'earlier')})"]
    if entry.get("summary"):
        parts.append(f"  Recap: {entry['summary']}")
    if entry.get("practices"):
        parts.append("  Practices agreed: " + "; ".join(map(str, entry["practices"][:3])))
    if entry.get("next_time"):
        parts.append(f"  Thread to pick up: {entry['next_time']}")
    if include_note and entry.get("therapist_note"):
        parts.append(f"  Your note: {entry['therapist_note']}")
    return "\n".join(parts)


def _render_tasks(tasks: List[Dict[str, Any]]) -> str:
    return "\n".join(
        f"- {t['title']} ({t['who']}; {t['frequency'] or 'ongoing'}; progress {t['progress']}; {t['status']})"
        for t in tasks
    )


def render_private_context(ctx: PrivateContext) -> str:
    rel = ctx.relationship
    lines = [f"Client: {ctx.user_name}"]
    if rel.partner_name:
        lines.append(
            f"Partner: {rel.partner_name}"
            + ("" if rel.partner_connected else " (invited, not yet using the app)")
        )
    elif rel.group_id:
        lines.append("Partner: invited, not yet joined")
    else:
        lines.append("Partner: not connected in the app (the client may still talk about a partner)")
    if rel.relationship_type:
        lines.append(f"Relationship: {rel.relationship_type}" + (", long-distance" if rel.long_distance else ""))
    if rel.description:
        lines.append(f"How they described the relationship: {rel.description}")

    if ctx.prior_private_sessions == 0:
        lines.append("History: this is your first private session with this client.")
    else:
        lines.append(
            f"History: {ctx.prior_private_sessions} earlier private session(s); "
            f"the last one was {_ago_phrase(ctx.days_since_last_session)}."
        )

    profile = ctx.profile or {}
    intake = profile.get("intake") or {}
    sections: List[str] = ["<client_context>", "\n".join(lines)]
    if intake:
        intake_lines = []
        labels = {
            "why_here": "What brought them here",
            "relationship": "Relationship background",
            "partner": "Main concerns about the partner",
            "goals": "What a good outcome looks like to them",
        }
        for key, label in labels.items():
            if intake.get(key):
                intake_lines.append(f"- {label}: {intake[key]}")
        if intake.get("safety_screen") in {"sometimes", "yes"}:
            intake_lines.append(
                "- Safety screen: they indicated they sometimes feel afraid of or unsafe with their partner. "
                "Check on this gently and privately when it fits; do not push couples work that could put them at risk."
            )
        if intake_lines:
            sections.append("Intake answers (in their words):\n" + "\n".join(intake_lines))
    if profile.get("summary"):
        sections.append(f"What you know about them so far:\n{profile['summary']}")
    for key, label in (
        ("goals", "Their goals"),
        ("themes", "Recurring themes"),
        ("what_helps", "What tends to help them"),
        ("people", "People in their life"),
        ("identity_notes", "Identity details they've shared (use as stated)"),
    ):
        value = profile.get(key)
        if value:
            if key == "people":
                value = [
                    f"{p.get('name', '?')} ({p.get('relation', '')}): {p.get('note', '')}".strip()
                    for p in value if isinstance(p, dict)
                ]
            sections.append(f"{label}:\n{_bullets(value)}")
    safety = profile.get("safety") or {}
    if safety.get("notes"):
        sections.append(f"Safety history (handle with care):\n{_bullets(safety['notes'], 3)}")

    if ctx.private_summaries:
        sections.append(
            "Recent private sessions (newest first):\n"
            + "\n".join(_render_summary(s, include_note=True) for s in ctx.private_summaries)
        )
    if ctx.joint_summaries:
        sections.append(
            "Recent joint sessions with their partner (both partners were present):\n"
            + "\n".join(_render_summary(s, include_note=False) for s in ctx.joint_summaries)
        )
    rp = ctx.relationship_profile or {}
    if rp.get("summary") or rp.get("patterns"):
        shared = []
        if rp.get("summary"):
            shared.append(rp["summary"])
        if rp.get("patterns"):
            shared.append("Patterns seen in joint sessions:\n" + _bullets(rp["patterns"], 4))
        sections.append("Shared picture of the couple (from joint sessions):\n" + "\n".join(shared))
    if ctx.tasks:
        sections.append("Practices the couple has agreed to in the app:\n" + _render_tasks(ctx.tasks))
    if ctx.legacy_notes and not ctx.private_summaries:
        sections.append("Older notes from earlier sessions:\n" + _bullets(ctx.legacy_notes, 8))
    sections.append("</client_context>")
    return "\n\n".join(sections)


def render_joint_context(ctx: JointContext) -> str:
    rel = ctx.relationship
    names = ctx.partner_names
    lines = [f"Partners in this session: {', '.join(names)}"]
    if rel.relationship_type:
        lines.append(f"Relationship: {rel.relationship_type}" + (", long-distance" if rel.long_distance else ""))
    if rel.description:
        lines.append(f"How they described the relationship when signing up: {rel.description}")
    if ctx.prior_joint_sessions == 0:
        lines.append("History: this is their first joint session in the app.")
    else:
        lines.append(
            f"History: {ctx.prior_joint_sessions} earlier joint session(s); "
            f"the last one was {_ago_phrase(ctx.days_since_last_joint)}."
        )
    sections = ["<couple_context>", "\n".join(lines)]
    rp = ctx.relationship_profile or {}
    if rp.get("summary"):
        sections.append(f"Shared picture from earlier joint sessions:\n{rp['summary']}")
    for key, label in (
        ("patterns", "Patterns you've seen together"),
        ("strengths", "Strengths"),
        ("agreements", "Agreements they've made"),
        ("open_threads", "Open threads"),
    ):
        if rp.get(key):
            sections.append(f"{label}:\n{_bullets(rp[key], 5)}")
    if ctx.joint_summaries:
        sections.append(
            "Recent joint sessions (newest first):\n"
            + "\n".join(_render_summary(s, include_note=False) for s in ctx.joint_summaries)
        )
    if ctx.tasks:
        sections.append("Practices they've agreed to in the app:\n" + _render_tasks(ctx.tasks))
    if ctx.legacy_shared_notes and not ctx.joint_summaries:
        sections.append("Older shared notes:\n" + _bullets(ctx.legacy_shared_notes, 6))
    sections.append("</couple_context>")
    if ctx.guidance_text:
        sections.append(
            "<facilitation_guidance>\n"
            "Internal pacing guidance distilled from each partner's individual work. It contains no facts and "
            "must never be referred to, hinted at, or used to steer the topic. Use it only to adjust your pace, "
            "gentleness and safety if the partners themselves raise related ground.\n"
            f"{ctx.guidance_text}\n"
            "</facilitation_guidance>"
        )
    return "\n\n".join(sections)
