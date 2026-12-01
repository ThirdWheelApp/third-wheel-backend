"""
Request assembly for therapist replies.

The static persona prompt is the first system block (cache breakpoint), the
per-person/couple context is the second block, and an optional per-turn
safety protocol is appended last. Conversation turns come from transcript.py.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session as DBSession

from app.db.models import Message, Session as SessionModel
from app.therapy import memory, prompts, transcript
from app.therapy.safety import RiskAssessment, protocol_instructions


@dataclass
class ReplyRequest:
    system: List[Dict[str, Any]]
    messages: List[Dict[str, str]]
    purpose: str
    joint_context: Optional[memory.JointContext] = None
    private_context: Optional[memory.PrivateContext] = None
    lines: Optional[List[transcript.ChatLine]] = None


def _date_note() -> str:
    now = datetime.utcnow()
    return f"Today's date (UTC): {now.strftime('%A, %B %d, %Y').replace(' 0', ' ')}."


def _system_blocks(static_prompt: str, context_block: str, extra: Optional[str] = None) -> List[Dict[str, Any]]:
    blocks: List[Dict[str, Any]] = [
        {"type": "text", "text": static_prompt, "cache_control": {"type": "ephemeral"}},
        {"type": "text", "text": f"{context_block}\n\n{_date_note()}"},
    ]
    if extra:
        blocks.append({"type": "text", "text": extra})
    return blocks


def load_lines(db: DBSession, session_id) -> List[transcript.ChatLine]:
    rows = (
        db.query(Message)
        .filter(Message.session_id == session_id)
        .order_by(Message.sequence_number)
        .all()
    )
    return transcript.lines_from_models(rows)


def build_private_request(
    db: DBSession,
    session: SessionModel,
    user_id: str,
    *,
    risk: Optional[RiskAssessment] = None,
    opener: bool = False,
    nudge: Optional[str] = None,
) -> ReplyRequest:
    ctx = memory.load_private_context(db, session, user_id)
    lines = load_lines(db, session.id)
    if opener:
        messages = [{"role": "user", "content": prompts.PRIVATE_OPENER_INSTRUCTION}]
        purpose = "private_opener"
    else:
        messages = transcript.private_turns(lines)
        if nudge:
            if messages and messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": f"{messages[-1]['content']}\n\n{nudge}"}
            else:
                messages.append({"role": "user", "content": nudge})
        purpose = "crisis_reply" if risk and risk.needs_protocol else "private_reply"
    extra = protocol_instructions(risk, joint=False) if risk and risk.needs_protocol else None
    return ReplyRequest(
        system=_system_blocks(prompts.PRIVATE_SYSTEM_PROMPT, memory.render_private_context(ctx), extra),
        messages=messages,
        purpose=purpose,
        private_context=ctx,
        lines=lines,
    )


def build_joint_request(
    db: DBSession,
    session: SessionModel,
    *,
    risk: Optional[RiskAssessment] = None,
    opener: bool = False,
    include_guidance: bool = True,
    correction: Optional[str] = None,
) -> ReplyRequest:
    ctx = memory.load_joint_context(db, session)
    if not include_guidance:
        ctx.guidance_text = ""
    lines = load_lines(db, session.id)
    if opener:
        messages = [{"role": "user", "content": prompts.JOINT_OPENER_INSTRUCTION}]
        purpose = "joint_opener"
    else:
        messages = transcript.joint_turns(lines, ctx.partner_names)
        purpose = "crisis_reply" if risk and risk.needs_protocol else "joint_reply"
    extras = []
    if risk and risk.needs_protocol:
        extras.append(protocol_instructions(risk, joint=True))
    if correction:
        extras.append(correction)
    return ReplyRequest(
        system=_system_blocks(
            prompts.JOINT_SYSTEM_PROMPT,
            memory.render_joint_context(ctx),
            "\n\n".join(extras) if extras else None,
        ),
        messages=messages,
        purpose=purpose,
        joint_context=ctx,
        lines=lines,
    )


LATE_SAFETY_NUDGE = (
    "(No new message from the client. After your last reply, the safety screen flagged their earlier "
    "message. Check in about their safety now, gently and directly, in a short message.)"
)

JOINT_PRIVACY_CORRECTION = (
    "CORRECTION FOR THIS REPLY (internal): your previous draft implied knowledge from outside this joint "
    "conversation or introduced a sensitive topic nobody here has raised. Write a fresh reply that responds "
    "only to what the partners have said in this session, in their own words. If someone asked what you know "
    "from individual conversations, say each person's one-on-one conversations stay private and help them ask "
    "each other directly."
)
