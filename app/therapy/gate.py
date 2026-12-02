"""
Joint-session gate (research/02_joint_facilitation_spec.md, section 6.2).

Conjoint work is not recommended when one partner is afraid of the other or
can't speak freely. The gate is closed by default and opened by clearance, so
a private disclosure only *withholds* an unlock; it never raises anything the
other partner could see. Every closed state shows both partners the same
neutral message, and the joint facilitator is never told why.

Clinical sign-off is still needed on the exact thresholds and on a human
review step before reopening after a safety closure (spec section 12.1).
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from typing import Iterable, List, Optional

from sqlalchemy.orm import Session as DBSession

from app.db.models import Group, JointGateHold, SafetyEvent, Session as SessionModel, UserProfile

# One message for every reason (setup not finished, a cooldown, a safety
# pause), worded so it points at nobody: it must not send one partner looking
# for what the other "hasn't done" or "said".
CLOSED_MESSAGE = (
    "Joint sessions aren't open right now. Thirdwheel sometimes pauses them and suggests some one-on-one time "
    "first; it isn't a judgment about either of you. Your private space is open as usual."
)

# Categories that make a shared session unsafe or unfair for one partner.
INTERPERSONAL = {"intimate_partner_violence", "sexual_violence", "harm_to_others", "child_safety"}
SAFETY_HOLD_DAYS = 30
COOLDOWN_HOURS = 24
SCREEN_UNSAFE = {"sometimes", "yes"}


@dataclass
class GateStatus:
    open: bool
    reason: Optional[str] = None            # internal only: never shown to users or the facilitator
    at_risk_user_ids: List[str] = None      # who should hear the honest reason privately

    @property
    def message(self) -> Optional[str]:
        return None if self.open else CLOSED_MESSAGE


def _intake(profile: Optional[UserProfile]) -> dict:
    return ((profile.data or {}).get("intake") or {}) if profile else {}


def _intake_done(db: DBSession, user_id: uuid.UUID, profile: Optional[UserProfile]) -> bool:
    if _intake(profile).get("completed_at"):
        return True
    # People who used the app before intake was saved server-side.
    return db.query(SessionModel.id).filter(SessionModel.participants.any(user_id)).first() is not None


def check(db: DBSession, group: Group, *, now: Optional[datetime] = None) -> GateStatus:
    now = now or datetime.utcnow()
    partners = [p for p in (group.partner1_id, group.partner2_id) if p]
    if len(partners) < 2 or group.status != "active":
        return GateStatus(open=False, reason="no_partner", at_risk_user_ids=[])

    at_risk: List[str] = []
    reason: Optional[str] = None
    for user_id in partners:
        profile = db.get(UserProfile, user_id)
        if not _intake_done(db, user_id, profile):
            reason = reason or "readiness"
        if _intake(profile).get("safety_screen") in SCREEN_UNSAFE:
            reason = "safety"
            at_risk.append(str(user_id))
        recent = (
            db.query(SafetyEvent)
            .filter(SafetyEvent.user_id == user_id, SafetyEvent.created_at >= now - timedelta(days=SAFETY_HOLD_DAYS))
            .all()
        )
        interpersonal = [event for event in recent if INTERPERSONAL & set(event.categories or [])]
        if interpersonal:
            reason = "safety"
            # Someone who described hurting, threatening or monitoring their
            # partner pauses joint sessions too, but isn't the person at risk.
            if any(not str(event.source or "").endswith("/concern") for event in interpersonal):
                at_risk.append(str(user_id))

    hold = (
        db.query(JointGateHold)
        .filter(JointGateHold.group_id == group.id, JointGateHold.closed_until > now)
        .order_by(JointGateHold.closed_until.desc())
        .first()
    )
    if hold:
        reason = "safety" if hold.reason == "safety" or reason == "safety" else (reason or hold.reason)

    if reason:
        return GateStatus(open=False, reason=reason, at_risk_user_ids=sorted(set(at_risk)))
    return GateStatus(open=True, at_risk_user_ids=[])


def add_hold(db: DBSession, group_id, reason: str, *, source_session_id=None, now: Optional[datetime] = None) -> None:
    now = now or datetime.utcnow()
    span = timedelta(days=SAFETY_HOLD_DAYS) if reason == "safety" else timedelta(hours=COOLDOWN_HOURS)
    db.add(JointGateHold(
        id=uuid.uuid4(), group_id=group_id, reason=reason, closed_until=now + span,
        source_session_id=source_session_id,
    ))
    db.commit()


def closed_for_my_safety(db: DBSession, user_id, group_id) -> bool:
    """True when this person's own disclosure is why joint sessions are closed (they may be told privately)."""
    group = db.get(Group, group_id) if group_id else None
    if not group:
        return False
    status = check(db, group)
    return (not status.open) and status.reason == "safety" and str(user_id) in (status.at_risk_user_ids or [])
