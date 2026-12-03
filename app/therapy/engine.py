"""
Request assembly for therapist replies.

The static persona prompt is the first system block (cache breakpoint), the
per-person/couple context is the second block, and an optional per-turn
safety protocol is appended last. Conversation turns come from transcript.py.
"""

from __future__ import annotations

import logging

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Dict, List, Optional

from sqlalchemy.orm import Session as DBSession

from app.db.models import Message, Session as SessionModel
from app.therapy import floor as floor_mod, memory, prompts, transcript
from app.therapy.safety import RiskAssessment, protocol_instructions

logger = logging.getLogger(__name__)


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


def _graph_block_private(db, session, user_id, lines, ctx, opener: bool) -> str:
    from app.context_graph import service as context_graph

    try:
        return context_graph.private_block(
            db, session, user_id, lines, user_name=ctx.user_name,
            partner_name=ctx.relationship.partner_name or "", group_id=ctx.relationship.group_id, opener=opener,
        )
    except Exception:  # noqa: BLE001 - memory must never block a reply
        logger.exception("context_graph_private_block_failed")
        return ""


def _graph_block_joint(db, session, lines, ctx) -> str:
    from app.context_graph import service as context_graph

    try:
        return context_graph.joint_block(db, session, lines, {str(p["id"]): p["name"] for p in ctx.partners})
    except Exception:  # noqa: BLE001
        logger.exception("context_graph_joint_block_failed")
        return ""


def build_private_request(
    db: DBSession,
    session: SessionModel,
    user_id: str,
    *,
    risk: Optional[RiskAssessment] = None,
    opener: bool = False,
    nudge: Optional[str] = None,
    extra_note: Optional[str] = None,
    card_shown: bool = False,
) -> ReplyRequest:
    ctx = memory.load_private_context(db, session, user_id)
    lines = load_lines(db, session.id)
    ctx.graph_block = _graph_block_private(db, session, user_id, lines, ctx, opener)
    if opener:
        # "Returning" only when there are notes to return to: after the person
        # erases their memory, earlier sessions still exist but nothing is known.
        if memory.has_notes(ctx):
            case = "returning"
        elif ctx.prior_private_sessions:
            case = "fresh_start"
        elif (ctx.profile or {}).get("intake"):
            case = "after_intake"
        else:
            case = "first"
        messages = [{"role": "user", "content": prompts.private_opener_instruction(case)}]
        purpose = "private_opener"
    else:
        messages = transcript.private_turns(lines)
        if nudge:
            if messages and messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": f"{messages[-1]['content']}\n\n{nudge}"}
            else:
                messages.append({"role": "user", "content": nudge})
        purpose = "crisis_reply" if risk and risk.needs_protocol else "private_reply"
    extras = []
    if not opener and lines:
        started = next((l.timestamp for l in lines if getattr(l, "timestamp", None)), None)
        if started is not None:
            minutes = max(0, int((datetime.utcnow() - started).total_seconds() // 60))
            note = f"<turn_context>\nThis conversation has run {minutes} minute(s)."
            if minutes >= 45:
                note += " It's running long: start heading toward a close."
            extras.append(note + "\n</turn_context>")
    if risk and risk.needs_protocol:
        extras.append(
            "<safety_state>\n" + protocol_instructions(risk, joint=False, card_shown=card_shown) + "\n</safety_state>"
        )
    if extra_note:
        extras.append(extra_note)
    extra = "\n\n".join(extras) if extras else None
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
    connected_ids: Optional[set] = None,
    nudge: Optional[str] = None,
    state_block: Optional[str] = None,
) -> ReplyRequest:
    ctx = memory.load_joint_context(db, session)
    if not include_guidance:
        ctx.pacing_gentle = False
    lines = load_lines(db, session.id)
    ctx.graph_block = _graph_block_joint(db, session, lines, ctx)
    if opener:
        messages = [{"role": "user", "content": prompts.JOINT_OPENER_INSTRUCTION}]
        purpose = "joint_opener"
    else:
        messages = transcript.joint_turns(lines, ctx.partner_names)
        if nudge:
            if messages and messages[-1]["role"] == "user":
                messages[-1] = {"role": "user", "content": f"{messages[-1]['content']}\n\n{nudge}"}
            else:
                messages.append({"role": "user", "content": nudge})
        purpose = "crisis_reply" if risk and risk.needs_protocol else "joint_reply"
    extras = []
    if state_block:
        # The live floor's view of the room (presence, whose move, airtime, heat, directive).
        extras.append(state_block)
    else:
        note = room_note(ctx, lines, connected_ids)
        if note and not opener:
            extras.append(note)
    if risk and risk.needs_protocol:
        extras.append(protocol_instructions(risk, joint=True, card_shown=True))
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


PRIVATE_SAFETY_FOLLOWUP_NOTE = (
    "SAFETY FOLLOW-UP (internal; never quote or mention this note). In a recent joint session, something "
    "suggested this person may not feel safe with their partner. Their screen is showing confidential support "
    "resources. Early in this conversation, gently and privately check how they are doing and whether they feel "
    "safe at home, without quoting the joint session, without pressure, and without framing it as a "
    "communication problem. If they say they're fine, accept that warmly and let them lead."
)

def room_note(
    ctx: memory.JointContext,
    lines: List[transcript.ChatLine],
    connected_ids: Optional[set],
) -> Optional[str]:
    """Per-turn facts about the room: who is connected and airtime balance."""
    parts: List[str] = []
    names_by_id = {str(p["id"]): p["name"] for p in ctx.partners}
    if connected_ids is not None and names_by_id:
        absent = [name for pid, name in names_by_id.items() if pid not in connected_ids]
        if absent and len(absent) < len(names_by_id):
            parts.append(
                f"{' and '.join(absent)} is not connected right now. Say so if it matters, and don't advance "
                "shared decisions or agreements until both are back."
            )
    recent = [l for l in lines if l.is_human][-12:]
    words: Dict[str, int] = {}
    for line in recent:
        words[line.sender_name] = words.get(line.sender_name, 0) + len(line.content.split())
    total = sum(words.values())
    if total >= 60 and len(names_by_id) == 2:
        for name in names_by_id.values():
            share = words.get(name, 0) / total
            if share >= 0.75:
                others = [n for n in names_by_id.values() if n != name]
                parts.append(
                    f"In recent messages {name} has written about {round(share * 100)}% of the words; "
                    f"make sure {' and '.join(others)} gets real room."
                )
    if not parts:
        return None
    return "ROOM NOTE (internal; don't quote it): " + " ".join(parts)


LATE_SAFETY_NUDGE = (
    "(No new message from the client. After your last reply, the safety screen flagged their earlier "
    "message. Check in about their safety now, gently and directly, in a short message.)"
)

LATE_SAFETY_NUDGE_JOINT = (
    "(No new message. After your last reply, the safety screen flagged a recent message. Address safety now "
    "as instructed, briefly and calmly, without naming who or what was flagged.)"
)


# ---------------------------------------------------------------------------
# Joint sessions: the per-turn <session_state> block (research/02 section 4.3)
# ---------------------------------------------------------------------------

def _directive_text(directive: Optional[str], fl: "floor_mod.Floor") -> Optional[str]:
    if not directive:
        return None
    key, _, arg = directive.partition(":")
    template = prompts.JOINT_DIRECTIVES.get(key)
    if not template:
        return None
    names = list(fl.partners.values())
    if key == "hold_the_floor" and "->" in arg:
        piler, owner = arg.split("->", 1)
        return template.format(name=owner, partner=piler)
    if not arg and key == "crisis_self_harm":
        return template.format(name="the person who said it", partner="their partner")
    name = arg or (names[0] if names else "")
    partner = next((n for n in names if n != name), "your partner")
    if key == "hold_for_partner":
        present = [fl.name(pid) for pid in fl.partners if pid in fl.present]
        name = present[0] if present else name
        partner = next((n for n in names if n != name), "your partner")
    return template.format(name=name, partner=partner)


def render_session_state(
    fl: "floor_mod.Floor",
    now: float,
    *,
    trigger: str,
    directive: Optional[str] = None,
) -> str:
    present = [fl.name(pid) for pid in fl.partners if pid in fl.present]
    absent = [fl.name(pid) for pid in fl.partners if pid not in fl.present]
    lines = [f"present: {', '.join(present) or 'nobody'}" + (f" (not connected: {', '.join(absent)})" if absent else "")]
    move = fl.next_move
    lines.append(f"next_move: {fl.name(move) if move in fl.partners else move}")
    lines.append(f"trigger: {trigger}")
    share = fl.partner_share(now)
    guide = fl.guide_share()
    if share or guide is not None:
        parts = [f"{fl.name(pid)} {round(v * 100)}%" for pid, v in share.items()]
        text = "airtime_10min: " + (" ".join(parts) if parts else "too early to tell")
        if guide is not None:
            text += f" | your share of all words {round(guide * 100)}%"
        lines.append(text)
    lines.append(f"heat: {fl.heat} (heated moments in last 10 min: {fl.heat_events_within(floor_mod.REPEAT_HEAT_WINDOW_S, now)})")
    who, streak = fl.same_addressee_streak()
    if who and streak >= 3:
        other = fl.name(fl.other(who))
        lines.append(
            f"balance: your last {streak} messages all opened with {fl.name(who)}; turn to {other} next and speak "
            f"to {other} directly, unless {fl.name(who)} is in the middle of answering you"
        )
    elapsed = max(0, int((now - fl.started_at) // 60))
    lines.append(f"clock: {elapsed} min in (start closing around 30, suggest ending by 50)")
    text = _directive_text(directive, fl)
    lines.append(f"directive: {text}" if text else "directive: none")
    return "<session_state>\n" + "\n".join(lines) + "\n</session_state>"


JOINT_CHECKIN_FOLLOWUP_NOTE = (
    "POST-SESSION CHECK-IN (internal; never quote or mention this note). This person's last joint session with "
    "their partner ended early, and both partners get this same check-in. Open by checking it's a good moment to "
    "talk privately and that nobody else can see their screen. Then ask, don't tell: how they are after that "
    "session, whether they feel safe right now, and whether there was anything they couldn't say in front of "
    "their partner. Don't assume what happened or who was affected, and never mention anything from their "
    "partner's private sessions. If they're fine, accept that warmly and let them lead."
)


SAFETY_FOLLOWTHROUGH_NOTE = (
    "SAFETY CONTEXT (internal; never quote it). Earlier in this conversation you already checked on this "
    "person's safety and support options are on their screen. Stay warm and attentive. Don't repeat the safety "
    "questions or the resources unless the risk has grown, something new has come up, or they ask. If they've "
    "said they're safe for now, believe them, and follow what they want to talk about."
)

# What still has to happen in later turns, by what came up earlier. The generic
# note alone let the guide drop "call Poison Control" after "it was a joke", and
# answer "I can't call anyone, what do I do?" with another question.
_FOLLOWTHROUGH_BY_CATEGORY = {
    "medical_emergency": (
        "They said they had taken an overdose or too much of something. Until they say they've called for help or "
        "someone is with them, keep telling them, briefly and in every reply, to call Poison Control (1-800-222-1222) "
        "or 911 now, even if they now say it was a joke or that they feel fine: some overdoses feel fine for hours. "
        "Don't argue about whether it was a joke."
    ),
    "substance_crisis": (
        "An overdose or poisoning may have happened. Until they say they've called or are safe, keep pointing them "
        "to Poison Control (1-800-222-1222) or 911, briefly, even if they play it down."
    ),
    "intimate_partner_violence": (
        "They've described violence, threats or control from their partner. If they ask what to do or say they "
        "can't call, answer practically and briefly instead of asking another question: they can text START to "
        "88788 or chat at thehotline.org in a private browser window, from a phone or computer their partner doesn't "
        "check (a friend's, at work, a library); they could tell one person they trust; they don't have to decide "
        "anything today. If they need to go or their partner is on the way, keep it to a line or two and remind "
        "them they can delete this conversation with the trash button at the top of the chat and log out of Thirdwheel. Never suggest saving numbers or notes on a phone their partner checks, "
        "and never say this chat is private or hidden from a partner who checks their phone."
    ),
    "suicide_self_harm": (
        "They've talked about thoughts of suicide or self-harm. Keep 988 in view without re-asking what they've "
        "answered; if anything new suggests more danger (a plan, a way, a time, goodbyes, giving things away), ask "
        "about it directly."
    ),
    "harm_to_others": (
        "They've talked about hurting or threatening someone. Keep the responsibility with them, and keep "
        "encouraging distance from the other person while things are heated."
    ),
}


def safety_followthrough_note(categories) -> str:
    extra = [_FOLLOWTHROUGH_BY_CATEGORY[c] for c in sorted(set(categories or ())) if c in _FOLLOWTHROUGH_BY_CATEGORY]
    return SAFETY_FOLLOWTHROUGH_NOTE + ("\n" + "\n".join(extra) if extra else "")
