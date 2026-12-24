"""
Live conversation runtime.

One ``SessionRuntime`` per open chat session coordinates:

- Persisting messages in order. The counselor's reply reserves its sequence
  number when its turn starts, so a message sent while the reply is being
  written sorts after it and is answered (and risk-screened) by the next turn.
- Turn-taking: a short debounce so bursts of messages get one reply, waiting
  while someone is typing (longer in joint sessions so the counselor doesn't
  talk over the couple), with a hard cap so nobody waits forever.
- Safety: the risk classifier runs in parallel with generation. Replies are
  held back (not shown) until it answers; if risk is found the draft is
  discarded and a safety-protocol reply is written. Resources go only to the
  person they are for (in joint sessions everyone gets the same neutral card;
  partner-violence resources wait in that person's private space).
- Streaming private replies; joint replies arrive whole, like a group chat.
  A reply that fails or is refused part-way is retracted, never stored.
- Openers when a session opens empty; background task proposals for couples.

State is in-process (the service runs one worker). History and durable state
live in Postgres, so a restart loses only in-flight turns, which are resumed
when someone reconnects.
"""

from __future__ import annotations

import asyncio
import re
import time
import uuid
from datetime import datetime
from dataclasses import dataclass
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from sqlalchemy import func

from app.config.settings import settings
from app.db.database import SessionLocal
from app.db.models import Group, LLMCall, Message, SafetyEvent, Session as SessionModel, User, UserProfile
from app.llm import LLMError, LLMResult, TextStream, complete_json, complete_text
from app.therapy import engine, gate, memory, prompts, transcript
from app.therapy import floor as floor_mod
from app.services.privacy_boundary_service import joint_reply_violations
from app.therapy.safety import (
    _is_person_of_concern,
    CRISIS_FALLBACK_MESSAGE,
    RISK_LEVELS,
    RiskAssessment,
    assess_risk,
    generic_support_card,
    joint_constraint_screen,
    keyword_screen,
    resource_card,
)
from app.utils.logger import get_logger
from app.websocket.manager import manager

logger = get_logger(__name__)

THERAPIST_ID = transcript.THERAPIST_SENDER_ID
THERAPIST_NAME = "Thirdwheel"
MAX_MESSAGE_CHARS = 4000
TYPING_FRESH_SECONDS = 20.0  # clients refresh 'typing' every 10 s while composing
MAX_CONSECUTIVE_PASSES = 2
# Interactive replies get a short deadline and one retry, so a stuck call
# can't leave someone waiting; the turn then fails visibly with a retry.
REPLY_TIMEOUT_S = 25.0
REPLY_RETRIES = 1
PRIVATE_MAX_TOKENS = 3000
JOINT_MAX_TOKENS = 3000
OPENER_MAX_TOKENS = 2000
# The same card is not re-sent to the same person within this window.
CARD_COOLDOWN_S = 600.0

REPLY_FAILED_TEXT = "I couldn't respond just now. Your message is saved; tap retry and I'll pick it up."

# Shown to both partners if every model call fails while a safety concern is
# flagged in a joint session. Deliberately names no person and no category.
# Shown openly to both partners in a joint session (research/02 section 6.4).
OPEN_CRISIS_CATEGORIES = {"suicide_self_harm", "medical_emergency", "substance_crisis"}

# Used if the model can't write the ending after something that can't be
# worked on with both partners present.
JOINT_WIND_DOWN_FALLBACK = "Let's stop here for today. I'll follow up with each of you separately."

JOINT_SAFETY_FALLBACK_MESSAGE = (
    "I want to pause our conversation here. What matters most right now is that everyone is safe. "
    "I've shared some support options with each of you. If anyone is in immediate danger, "
    "please call 911. We can pick this up another time, and individual sessions are always available."
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _uuid(value: Any) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _serialize(message: Message) -> Dict[str, Any]:
    return {
        "messageId": str(message.id),
        "senderId": message.sender_id,
        "senderName": message.sender_name,
        "content": message.content,
        "timestamp": message.timestamp.isoformat(),
        "sequenceNumber": message.sequence_number,
        "metadata": message.message_metadata,
    }


def _log_call(session_id: str, result: Optional[LLMResult]) -> None:
    if not result or isinstance(result, _StaticLLMResult):
        return
    try:
        with SessionLocal() as db:
            metrics = result.metrics()
            db.add(LLMCall(
                id=uuid.uuid4(),
                session_id=_uuid(session_id),
                agent_type=metrics["agent_type"],
                model=metrics["model"],
                input_tokens=metrics["input_tokens"],
                output_tokens=metrics["output_tokens"],
                latency_ms=metrics["latency_ms"],
                created_at=datetime.utcnow(),
            ))
            db.commit()
    except Exception:  # noqa: BLE001 - metrics must never break a conversation
        logger.warning("llm_call_log_failed session=%s", session_id)


def _strip_pass(text: str) -> tuple[bool, str]:
    cleaned = (text or "").strip()
    if prompts.PASS_TOKEN in cleaned:
        remainder = cleaned.replace(prompts.PASS_TOKEN, "").strip()
        return (not remainder), remainder
    return False, cleaned


_SENTENCE_END = re.compile(r"[.!?…][\"')\]]*\s")


def _trim_to_sentence(text: str) -> str:
    """For a reply cut off by max_tokens: keep complete sentences only."""
    text = (text or "").strip()
    ends = [m.end() for m in _SENTENCE_END.finditer(text + " ")]
    if ends and ends[-1] >= len(text) * 0.5:
        return text[:ends[-1]].strip()
    return text


# ---------------------------------------------------------------------------
# Per-person safety state stored in the private profile
# ---------------------------------------------------------------------------

# Names used in the joint prompt's examples. A reply that uses one of them for
# a couple who aren't called that has copied an example, not read the room.
_EXAMPLE_NAMES = ("Alex", "Sam")


def _first_named(text: str, names: List[str]) -> Optional[str]:
    """The partner a reply addresses first (earliest name mention)."""
    best: Optional[tuple] = None
    for name in names:
        first = (name or "").split()[0] if name else ""
        if not first:
            continue
        match = re.search(rf"\b{re.escape(first)}\b", text or "")
        if match and (best is None or match.start() < best[0]):
            best = (match.start(), name)
    return best[1] if best else None


def _stranger_names(text: str, names: List[str]) -> List[str]:
    real = {(n or "").split()[0].lower() for n in names if n}
    return [n for n in _EXAMPLE_NAMES if n.lower() not in real and re.search(rf"\b{n}\b", text or "")]


# A reply that already asked about the person's safety (used to avoid a second,
# late round of the same questions).
_SAFETY_QUESTION = re.compile(
    r"\b(?:suicid\w*|kill(?:ing)? yourself|hurt(?:ing)? yourself|harm(?:ing)? yourself|are you safe|safe right now|"
    r"safe tonight|988)\b",
    re.I,
)


PRIVATE_OPENER_FALLBACK = "I'm here. Take your time, and start wherever feels right: what's on your mind?"


JOINT_PRIVACY_CORRECTION = (
    "Your draft implied you know something from a private session, or brought up a topic neither of them has "
    "raised here. You know nothing from either partner's private sessions. Rewrite it without referring to private "
    "conversations and without hinting at anything they haven't said in this room. If someone asks what their "
    "partner told you privately, say only that what each of them says one-on-one stays private, whether or not "
    "there's anything to tell, and turn back to the two of them."
)
JOINT_PRIVACY_FALLBACK = (
    "What each of you says to me one-on-one stays private, whether or not there's anything to tell. "
    "What matters is what you say to each other here. What would you most like the other to understand right now?"
)


@dataclass
class _StaticLLMResult:
    """A fixed message standing in for a model result (no call was made)."""
    text: str
    stop_reason: str = "end_turn"

    def metrics(self) -> Dict[str, Any]:
        return {"agent_type": "joint_template", "model": "template", "input_tokens": 0,
                "output_tokens": 0, "latency_ms": 0}


async def _static_result(text: str) -> "_StaticLLMResult":
    return _StaticLLMResult(text)


def _directive_names(directive: str, fl: Optional[floor_mod.Floor]) -> tuple:
    """(addressed name, other name) for a directive like 'gentle_nudge:Casey'."""
    key, _, arg = directive.partition(":")
    names = list(fl.partners.values()) if fl is not None else []
    if key == "hold_the_floor" and "->" in arg:
        piler, owner = arg.split("->", 1)
        return owner, piler
    if key == "hold_for_partner" and fl is not None:
        present = [fl.name(pid) for pid in fl.partners if pid in fl.present]
        name = present[0] if present else (names[0] if names else "")
    else:
        name = arg or (names[0] if names else "")
    other = next((n for n in names if n != name), "your partner")
    return name, other


def fixed_directive_text(directive: str, fl: Optional[floor_mod.Floor]) -> Optional[str]:
    """Directives answered with fixed text, never generated."""
    if not directive.startswith("hold_for_partner"):
        return None
    name, absent = _directive_names(directive, fl)
    if fl is not None and fl.guide_spoke_at is None:
        return (f"[[next=either; expect=none; len=short]]\nHi {name}. {absent} isn't here yet, so I'll wait for them "
                "before we start on anything together. Your private space is there in the meantime if you'd like it.")
    return (f"[[next=either; expect=none; len=short]]\n{absent} isn't connected right now, so I'll hold off on "
            f"anything you two would decide together until they're back. You can keep writing here, {name}, "
            "or use your private space in the meantime.")


def directive_fallback(directive: str, fl: Optional[floor_mod.Floor]):
    """A plain line for a directive turn whose generated text was empty or cryptic."""
    key = directive.partition(":")[0]
    name, other = _directive_names(directive, fl)
    templates = {
        "gentle_nudge": (f"{name}, no rush. \"I need a minute\" is a fine answer too, and I'm happy to ask that "
                         "another way if it would help.", "answer"),
        "light_check": (f"{name}, take all the time you need.", "answer"),
        "invite_by_name": (f"{name}, whenever you're ready, I'd like to hear your answer too.", "answer"),
        "hold_the_floor": (f"{other}, I've got what you said. I'm giving {name} room to answer first.", "answer"),
        "offer_options": (f"{name} and {other}, we can switch who goes first, set this aside for another time, or "
                          "take a short pause. What would help most right now?", "choice"),
        "welcome_joined": (f"Hi {name}, welcome. {other} is here too. I'm Thirdwheel, an AI guide: we'll take one "
                           "topic at a time, I won't decide who's right, either of you can ask for a pause, and what "
                           "you each tell me one-on-one stays there. What does each of you hope for today?", "answer"),
    }
    if key not in templates:
        return None
    text, expect = templates[key]
    target = "both" if key in ("offer_options", "welcome_joined") else (other if key == "hold_the_floor" else name)
    if key == "hold_the_floor":
        target = name
    return text, floor_mod.Control(next=target, expect=expect, length="short")


_TITLE_STOP = {"the", "and", "for", "with", "each", "per", "our", "their", "before", "after", "one", "two",
               "both", "every", "week", "weekly", "month", "monthly", "daily", "trial", "try"}


def _title_tokens(title: str) -> Set[str]:
    return {w for w in re.findall(r"[a-z0-9$]+", (title or "").lower()) if len(w) > 2 and w not in _TITLE_STOP}


def _similar_title(a: str, b: str) -> bool:
    ta, tb = _title_tokens(a), _title_tokens(b)
    if not ta or not tb:
        return False
    # The same amount ("$150", "200") in both is almost always the same agreement.
    amounts = {t.lstrip("$") for t in ta if any(c.isdigit() for c in t)}
    if amounts & {t.lstrip("$") for t in tb if any(c.isdigit() for c in t)}:
        return True
    return len(ta & tb) / len(ta | tb) >= 0.5 or ta <= tb or tb <= ta


# What a reply must contain to count as already pointing someone to the right help.
_RISK_POINTERS = {
    "medical_emergency": re.compile(r"\b911\b|poison control|1-800-222-1222|emergency room", re.I),
    "substance_crisis": re.compile(r"\b911\b|poison control|1-800-222-1222|emergency room", re.I),
    "suicide_self_harm": re.compile(r"\b988\b|\b911\b", re.I),
    "harm_to_others": re.compile(r"\b988\b|\b911\b", re.I),
    "intimate_partner_violence": re.compile(r"799-7233|88788|thehotline|hotline", re.I),
    "child_safety": re.compile(r"childhelp|422-4453|\b911\b", re.I),
    "sexual_violence": re.compile(r"rainn|656-4673", re.I),
}


def _reply_covers_risk(text: str, risk: RiskAssessment) -> bool:
    """True when the reply already sent them to help for every category found
    (only for urgent levels: a moderate concern is handled by the question check)."""
    if not text or risk.level not in ("high", "imminent") or not risk.categories:
        return False
    for category in risk.categories:
        pattern = _RISK_POINTERS.get(category)
        if pattern is None or not pattern.search(text):
            return False
    return True


def _graph_leaks(request, reply: str, lines) -> List[str]:
    """Private-only names (from either partner's context graph) a joint reply uses."""
    ctx = getattr(request, "joint_context", None)
    if ctx is None or not reply:
        return []
    try:
        from app.context_graph import service as context_graph

        with SessionLocal() as db:
            names = context_graph.private_only_names(db, ctx.group_id, [p["id"] for p in ctx.partners])
        return context_graph.leaked_names(reply, transcript.format_lines(lines), names)
    except Exception:  # noqa: BLE001
        logger.warning("context_graph_leak_check_failed")
        return []


def _schedule_graph_update(session_id: str) -> None:
    try:
        from app.context_graph import service as context_graph

        context_graph.schedule_extraction(session_id)
    except Exception:  # noqa: BLE001 - memory must never break the conversation
        logger.warning("context_graph_schedule_failed")


def heat_stop_template(name: str) -> str:
    return (
        f"{name}, I'm stepping in. That was a hit, and hits aren't okay in here, from either of you. "
        "Let's slow down: one at a time through me, or a short break first. Which would you two prefer?"
    )


def _update_safety_state(user_id: str, updater) -> None:
    try:
        with SessionLocal() as db:
            user_uuid = _uuid(user_id)
            profile = db.get(UserProfile, user_uuid)
            if profile is None:
                profile = UserProfile(user_id=user_uuid, data={})
                db.add(profile)
            data = dict(profile.data or {})
            safety = dict(data.get("safety") or {})
            updater(safety)
            data["safety"] = safety
            profile.data = data
            db.commit()
    except Exception:  # noqa: BLE001
        logger.warning("safety_state_update_failed")


def _read_safety_state(user_id: str) -> Dict[str, Any]:
    try:
        with SessionLocal() as db:
            profile = db.get(UserProfile, _uuid(user_id))
            return dict(((profile.data or {}).get("safety") or {})) if profile else {}
    except Exception:  # noqa: BLE001
        return {}


def _queue_private_followup(user_id: str, risk: RiskAssessment) -> None:
    """
    Remember, in this person's private profile only, that something in a joint
    session suggested they may not be safe with their partner. Their next
    private session shows the specific resources and opens with a gentle
    check-in. Cleared only once both have actually happened.
    """
    def apply(safety: Dict[str, Any]) -> None:
        safety["followup"] = {
            "categories": list(risk.categories),
            "level": risk.level,
            "created_at": datetime.utcnow().isoformat(),
        }

    _update_safety_state(user_id, apply)


def _queue_joint_checkin(user_id: str) -> None:
    """
    Same private check-in, same timing, for both partners after a joint
    session ends early for safety. It carries no category and no card: the
    private conversation asks; it doesn't tell (research/02 section 6.6).
    """
    def apply(safety: Dict[str, Any]) -> None:
        safety["followup"] = {"kind": "joint_checkin", "created_at": datetime.utcnow().isoformat()}

    _update_safety_state(user_id, apply)


def _clear_private_followup(user_id: str) -> None:
    _update_safety_state(user_id, lambda safety: safety.pop("followup", None))


def _store_pending_card(user_id: str, card: Dict[str, Any]) -> None:
    """A card that couldn't be delivered (person not connected) waits for their next connection."""
    _update_safety_state(user_id, lambda safety: safety.__setitem__("pending_card", card))


def _clear_pending_card(user_id: str) -> None:
    _update_safety_state(user_id, lambda safety: safety.pop("pending_card", None))


class HeldStream:
    """
    Consume a TextStream immediately into a buffer, but show nothing until
    ``release()`` is iterated. Lets the safety classifier decide before any
    word reaches the screen without adding generation latency.
    """

    def __init__(self, stream: TextStream) -> None:
        self.stream = stream
        self.chunks: List[str] = []
        self.done = False
        self.error: Optional[BaseException] = None
        self._event = asyncio.Event()
        self._task = asyncio.create_task(self._pump())

    async def _pump(self) -> None:
        try:
            async for chunk in self.stream:
                self.chunks.append(chunk)
                self._event.set()
        except asyncio.CancelledError:
            raise
        except BaseException as exc:  # noqa: BLE001 - surfaced through release()
            self.error = exc if isinstance(exc, LLMError) else LLMError(f"stream failed: {type(exc).__name__}")
        finally:
            self.done = True
            self._event.set()

    async def release(self) -> AsyncIterator[str]:
        index = 0
        while True:
            self._event.clear()
            while index < len(self.chunks):
                yield self.chunks[index]
                index += 1
            if self.done:
                if self.error:
                    raise self.error
                return
            await self._event.wait()

    def cancel(self) -> None:
        if not self._task.done():
            self._task.cancel()


# ---------------------------------------------------------------------------
# Session runtime
# ---------------------------------------------------------------------------

class SessionRuntime:
    def __init__(self, session_id: str) -> None:
        self.session_id = session_id
        self.persist_lock = asyncio.Lock()
        self.turn_lock = asyncio.Lock()
        self.scheduler: Optional[asyncio.Task] = None
        self.turn_task: Optional[asyncio.Task] = None
        self.first_pending_at: Optional[float] = None
        self.typing: Dict[str, float] = {}
        self.visible = False
        self.rerun = False
        self.opener_attempted = False
        self.consecutive_passes = 0
        self.passed_through_seq = 0
        self.reserved_seq: Optional[int] = None
        self.session_type: Optional[str] = None
        self.background: Set[asyncio.Task] = set()
        self.late_risk_tasks: Set[asyncio.Task] = set()
        self.followup_note: Optional[str] = None
        self.followup_user: Optional[str] = None
        self.card_sent_at: Dict[str, float] = {}
        # Joint sessions: who holds the floor, and what the facilitator waits for.
        self.floor: Optional[floor_mod.Floor] = None
        self.floor_timer: Optional[asyncio.Task] = None
        self.floor_status: Optional[str] = None
        self.turn_trigger: Optional[str] = None
        self.turn_directive: Optional[str] = None
        self.pending_turn: Optional[tuple] = None    # (trigger, directive) the server asked for
        self.intro_done = False
        # Joint sessions: a message flagged by the per-message safety screen.
        self.flagged_risk: Optional[RiskAssessment] = None
        self.flagged_speaker: Optional[str] = None
        self.risk_handled_through_seq = 0
        # Private sessions: the highest risk already answered with the safety
        # protocol, per person, so later turns follow through instead of
        # repeating the same questions and resources.
        self.protocol_sent: Dict[str, tuple] = {}
        # Late safety results that arrive after the person wrote again ride on
        # their next reply instead of interrupting it as a separate message.
        self.carried_risk: Dict[str, RiskAssessment] = {}
        # Whether the last shown (unscreened) draft already asked about safety.
        self.draft_addressed_safety: Dict[str, bool] = {}
        self.last_reply_text: Dict[str, str] = {}

    # -- task bookkeeping ---------------------------------------------------

    def spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task

    @property
    def busy(self) -> bool:
        return bool(
            (self.turn_task and not self.turn_task.done())
            or (self.scheduler and not self.scheduler.done())
            or self.background
            or self.turn_lock.locked()
        )

    # -- broadcasting -------------------------------------------------------

    async def _typing(self, is_typing: bool) -> None:
        await manager.broadcast(
            self.session_id,
            {"type": "typing", "userId": THERAPIST_ID, "userName": THERAPIST_NAME, "isTyping": is_typing},
        )

    async def _send_reply_error(self) -> None:
        await manager.broadcast(
            self.session_id,
            {"type": "error", "code": "reply_failed", "message": REPLY_FAILED_TEXT, "retryable": True},
        )

    async def _send_card(self, user_id: str, card: Dict[str, Any], *, durable: bool = False) -> bool:
        """Send a resource card to one person; skip repeats; optionally keep it for later delivery."""
        # Keyed by level too, so an escalation (moderate to high, with 911) is
        # always shown even inside the cooldown.
        key = f"{user_id}:{card.get('title')}:{card.get('level')}"
        now = time.monotonic()
        if now - self.card_sent_at.get(key, -CARD_COOLDOWN_S * 2) < CARD_COOLDOWN_S:
            return True
        delivered = await manager.send_to_user_in_session(
            self.session_id, user_id, {"type": "safetyResources", **card}
        )
        if delivered:
            self.card_sent_at[key] = now
        elif durable:
            _store_pending_card(user_id, card)
        return delivered > 0

    # -- persistence --------------------------------------------------------

    def _alloc_seq(self, db, session_uuid: uuid.UUID) -> int:
        current = db.query(func.max(Message.sequence_number)).filter(Message.session_id == session_uuid).scalar()
        return max(current or 0, self.reserved_seq or 0) + 1

    async def _reserve_reply_seq(self) -> int:
        """Claim the reply's place in the conversation when the turn starts."""
        async with self.persist_lock:
            with SessionLocal() as db:
                seq = self._alloc_seq(db, _uuid(self.session_id))
            self.reserved_seq = seq
            return seq

    def _release_reservation(self) -> None:
        self.reserved_seq = None

    async def persist_user_message(
        self,
        user_id: str,
        content: str,
        client_message_id: Optional[str] = None,
    ) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
        async with self.persist_lock:
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(self.session_id))
                if not session:
                    return None, "not_found"
                if _uuid(user_id) not in (session.participants or []):
                    return None, "forbidden"
                if session.status != "active":
                    return None, session.status
                self.session_type = session.type
                if client_message_id:
                    # A resend after a lost acknowledgement: return the original.
                    existing = (
                        db.query(Message)
                        .filter(
                            Message.session_id == session.id,
                            Message.sender_id == str(user_id),
                            Message.message_metadata["clientMessageId"].astext == str(client_message_id),
                        )
                        .first()
                    )
                    if existing:
                        return _serialize(existing), "duplicate"
                user = db.get(User, _uuid(user_id))
                message = Message(
                    id=uuid.uuid4(),
                    session_id=session.id,
                    sender_id=str(user_id),
                    sender_name=user.name if user else "User",
                    content=content,
                    sequence_number=self._alloc_seq(db, session.id),
                    message_metadata={"clientMessageId": str(client_message_id)[:100]} if client_message_id else None,
                    timestamp=datetime.utcnow(),
                )
                db.add(message)
                db.commit()
                return _serialize(message), None

    async def persist_therapist_message(
        self,
        content: str,
        *,
        message_id: Optional[uuid.UUID] = None,
        metadata: Optional[Dict[str, Any]] = None,
        seq: Optional[int] = None,
    ) -> Optional[Dict[str, Any]]:
        async with self.persist_lock:
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(self.session_id))
                if not session:
                    return None
                message = Message(
                    id=message_id or uuid.uuid4(),
                    session_id=session.id,
                    sender_id=THERAPIST_ID,
                    sender_name=THERAPIST_NAME,
                    content=content,
                    sequence_number=seq if seq is not None else self._alloc_seq(db, session.id),
                    message_metadata=metadata or None,
                    timestamp=datetime.utcnow(),
                )
                db.add(message)
                db.commit()
                if seq is not None and self.reserved_seq == seq:
                    self.reserved_seq = None
                return _serialize(message)

    # -- scheduling ---------------------------------------------------------

    def _debounce_seconds(self) -> float:
        return settings.JOINT_DEBOUNCE_SECONDS if self.session_type == "joint" else settings.PRIVATE_DEBOUNCE_SECONDS

    def _max_wait_seconds(self) -> float:
        return settings.JOINT_MAX_WAIT_SECONDS if self.session_type == "joint" else settings.PRIVATE_MAX_WAIT_SECONDS

    def _someone_typing(self) -> bool:
        now = time.monotonic()
        return any(now - stamp < TYPING_FRESH_SECONDS for stamp in self.typing.values())

    def set_typing(self, user_id: str, is_typing: bool) -> None:
        if is_typing:
            self.typing[user_id] = time.monotonic()
        else:
            self.typing.pop(user_id, None)

    # -- joint floor ----------------------------------------------------------

    def ensure_floor(self) -> Optional[floor_mod.Floor]:
        if self.session_type != "joint":
            return None
        if self.floor is None:
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(self.session_id))
                if not session:
                    return None
                ids = [str(p) for p in session.participants or []]
                users = {
                    str(u.id): u.name
                    for u in db.query(User).filter(User.id.in_(session.participants or [])).all()
                }
                started = session.started_at or session.created_at or datetime.utcnow()
                lines = engine.load_lines(db, session.id)
            now = time.monotonic()
            elapsed = max(0.0, (datetime.utcnow() - started).total_seconds())
            fl = floor_mod.Floor(partners={pid: users.get(pid, "Partner") for pid in ids}, started_at=now - elapsed)
            fl.on_presence(manager.connected_user_ids(self.session_id), now)
            # After a restart: messages nobody answered yet still count.
            pending = transcript.human_lines_since_last_therapist(lines)
            fl.unanswered = len([l for l in pending if l.sequence_number > self.passed_through_seq])
            if pending:
                fl.last_sender = pending[-1].sender_id
            fl.last_activity_at = now - 60.0
            self.floor = fl
        return self.floor

    def evaluate_floor(self) -> None:
        """Ask the floor what to do now; start a turn or wait and look again."""
        fl = self.ensure_floor()
        if fl is None:
            return
        # Called at the end of a turn, the turn's own task is still "running":
        # it must not count as busy, or the floor never re-arms after the guide
        # speaks and a quiet partner is never invited.
        running = (
            self.turn_task is not None and not self.turn_task.done()
            and self.turn_task is not asyncio.current_task()
        )
        if running or self.turn_lock.locked():
            self.rerun = True
            return
        now = time.monotonic()
        if self.pending_turn and not fl.risk_flag and len(fl.present) >= 2:
            trigger, directive = self.pending_turn
            self.pending_turn = None
            self._cancel_floor_timer()
            self.turn_trigger = trigger
            self.turn_directive = directive
            self.spawn(self._set_floor_status(None))
            self.turn_task = asyncio.create_task(self._run_turn_guarded())
            return
        decision = floor_mod.decide(fl, now)
        if decision.kind == "generate":
            phase = floor_mod.session_phase(fl, now)
            directive = decision.directive
            if not directive and phase and not fl.closing_announced:
                fl.closing_announced = True
                directive = phase
            self._cancel_floor_timer()
            self.turn_trigger = decision.trigger
            self.turn_directive = directive
            self.spawn(self._set_floor_status(None))
            self.turn_task = asyncio.create_task(self._run_turn_guarded())
            return
        self.spawn(self._set_floor_status(decision.status))
        self._arm_floor_timer(decision.delay)

    async def screen_joint_message(self, user_id: str, content: str, seq: int) -> None:
        """
        Screen each joint-session message as it arrives, even while the guide
        is deliberately waiting for someone else, and cut in on risk.
        """
        try:
            risk = joint_constraint_screen(content)
            if not risk.needs_protocol:
                keyword = keyword_screen(content)
                if keyword.needs_protocol:
                    risk = keyword
            if not risk.needs_protocol:
                with SessionLocal() as db:
                    lines = engine.load_lines(db, _uuid(self.session_id))
                earlier = [l for l in lines if l.sequence_number < seq]
                speaker = next((l.sender_name for l in lines if l.sequence_number == seq), "")
                risk = await assess_risk(
                    transcript_text=transcript.plain_transcript(earlier, limit=12),
                    latest_text=f"{speaker}: {content}" if speaker else content,
                )
        except Exception:  # noqa: BLE001 - screening must never break the conversation
            logger.warning("joint_screen_failed session=%s", self.session_id)
            return
        if not risk.needs_protocol or seq <= self.risk_handled_through_seq:
            return
        fl = self.ensure_floor()
        if fl is None:
            return
        self.flagged_risk = risk
        self.flagged_speaker = user_id
        fl.risk_flag = True
        self.evaluate_floor()

    def _arm_floor_timer(self, delay: float) -> None:
        self._cancel_floor_timer()
        self.floor_timer = asyncio.create_task(self._floor_tick(delay))

    def _cancel_floor_timer(self) -> None:
        timer, self.floor_timer = self.floor_timer, None
        if timer and not timer.done() and timer is not asyncio.current_task():
            timer.cancel()

    async def _floor_tick(self, delay: float) -> None:
        try:
            await asyncio.sleep(delay)
        except asyncio.CancelledError:
            return
        self.floor_timer = None
        if manager.connected_user_ids(self.session_id):
            self.evaluate_floor()

    async def _set_floor_status(self, status: Optional[str]) -> None:
        """What both partners see while the facilitator deliberately holds back."""
        if status == self.floor_status:
            return
        self.floor_status = status
        await manager.broadcast(self.session_id, {"type": "floorStatus", "status": status})

    def stop_floor(self) -> None:
        self._cancel_floor_timer()

    def schedule_turn(self, immediate: bool = False) -> None:
        if self.session_type == "joint":
            fl = self.ensure_floor()
            if fl is not None and immediate:
                # "Retry" after a failed reply: the facilitator owes the next move.
                fl.unanswered = max(fl.unanswered, 1)
                fl.next_move = floor_mod.GUIDE
                fl.last_activity_at = time.monotonic() - floor_mod.QUIET_S
            self.evaluate_floor()
            return
        now = time.monotonic()
        if self.first_pending_at is None:
            self.first_pending_at = now
        waited = now - self.first_pending_at

        if self.turn_task and not self.turn_task.done():
            # Nothing shown yet and still within the patience window: restart
            # so the reply covers the newest message too.
            if not self.visible and waited < self._max_wait_seconds():
                self.turn_task.cancel()
            else:
                self.rerun = True
                return

        if self.scheduler and not self.scheduler.done():
            self.scheduler.cancel()
        self.scheduler = asyncio.create_task(self._wait_then_run(immediate))

    async def _wait_then_run(self, immediate: bool) -> None:
        try:
            if not immediate:
                await asyncio.sleep(self._debounce_seconds())
                while self._someone_typing():
                    started = self.first_pending_at or time.monotonic()
                    if time.monotonic() - started >= self._max_wait_seconds():
                        break
                    await asyncio.sleep(0.5)
        except asyncio.CancelledError:
            return
        self.turn_task = asyncio.create_task(self._run_turn_guarded())

    async def _run_turn_guarded(self) -> None:
        async with self.turn_lock:
            pending_since = self.first_pending_at
            self.first_pending_at = None
            self.visible = False
            self.rerun = False
            try:
                await self._run_turn()
            except asyncio.CancelledError:
                # Restarted to include a newer message; nothing was shown.
                if pending_since is not None:
                    self.first_pending_at = min(pending_since, self.first_pending_at or pending_since)
                self._release_reservation()
                await self._typing(False)
                raise
            except Exception:  # noqa: BLE001
                logger.exception("turn_failed session=%s", self.session_id)
                if self.floor is not None:
                    # Don't loop on a failing model; the retry button re-opens the turn.
                    self.floor.unanswered = 0
                await self._send_reply_error()
            finally:
                self.visible = False
                self._release_reservation()
            await self._typing(False)
        _schedule_graph_update(self.session_id)
        if self.session_type == "joint":
            self.rerun = False
            self.evaluate_floor()
        elif self.rerun:
            self.rerun = False
            self.schedule_turn()

    # -- turns --------------------------------------------------------------

    async def _run_turn(self) -> None:
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            if not session or session.status != "active":
                return
            self.session_type = session.type
            lines = engine.load_lines(db, session.id)
        pending = transcript.human_lines_since_last_therapist(lines)
        if self.session_type == "joint":
            # Lines the facilitator already passed on were already screened.
            fresh = [l for l in pending if l.sequence_number > self.passed_through_seq]
            if not fresh and self.turn_trigger in (None, "reply", "addressed"):
                if self.floor is not None:
                    self.floor.unanswered = 0
                return
            await self._joint_turn(fresh, lines)
            return
        if not pending:
            return
        await self._private_turn(pending, lines)

    def _assess(self, pending: List[transcript.ChatLine], lines: List[transcript.ChatLine]) -> asyncio.Task:
        earlier = [l for l in lines if l.sequence_number < pending[0].sequence_number] if pending else lines
        return asyncio.create_task(
            assess_risk(
                transcript_text=transcript.plain_transcript(earlier, limit=12),
                latest_text=transcript.format_lines(pending),
            )
        )

    async def _await_risk(self, risk_task: asyncio.Task, pending: List[transcript.ChatLine], on_late=None) -> RiskAssessment:
        """
        Wait for the classifier up to the hold limit. If it's slower, decide
        with the keyword screen now and let the classifier finish in the
        background; `on_late(risk)` then acts if it finds risk.
        """
        try:
            hold = settings.SAFETY_HOLD_TIMEOUT_SECONDS
            if (settings.LLM_PROVIDER or "").lower().startswith("openai") or settings.LLM_FALLBACK_TO_OPENAI_COMPAT:
                hold = max(hold, 12.0)  # a self-hosted classifier shares the GPU with the reply
            return await asyncio.wait_for(asyncio.shield(risk_task), timeout=hold)
        except asyncio.TimeoutError:
            fallback = keyword_screen(transcript.format_lines(pending))
            if on_late and not fallback.categories:
                self.late_risk_tasks.add(risk_task)
                risk_task.add_done_callback(self.late_risk_tasks.discard)

                async def follow() -> None:
                    try:
                        risk = await risk_task
                    except Exception:  # noqa: BLE001
                        return
                    if risk.needs_protocol:
                        await on_late(risk)

                self.spawn(follow())
            else:
                risk_task.cancel()
            return fallback

    def _cancel_risk(self, risk_task: asyncio.Task) -> None:
        if not risk_task.done() and risk_task not in self.late_risk_tasks:
            risk_task.cancel()

    async def _record_safety(self, user_id: Optional[str], risk: RiskAssessment, *, note: bool = True) -> None:
        # Level only: categories live in the safety_events table, not in logs.
        logger.warning("safety_flag session=%s level=%s source=%s", self.session_id, risk.level, risk.source)
        concern = bool(user_id) and _is_person_of_concern(risk, self._user_name(user_id))
        try:
            with SessionLocal() as db:
                db.add(SafetyEvent(
                    id=uuid.uuid4(),
                    session_id=_uuid(self.session_id),
                    user_id=_uuid(user_id) if user_id else None,
                    level=risk.level,
                    categories=list(risk.categories),
                    # "/concern": the person writing is the one who may cause
                    # harm (the gate pauses joint sessions but doesn't treat
                    # them as the person at risk).
                    source=(risk.source or "none")[:28] + ("/concern" if concern else ""),
                    created_at=datetime.utcnow(),
                ))
                db.commit()
        except Exception:  # noqa: BLE001
            logger.warning("safety_event_persist_failed session=%s", self.session_id)
        if user_id and note:
            role = " (as the person who may cause harm)" if concern else ""
            stamp = f"{datetime.utcnow():%Y-%m-%d}: safety screen flagged {', '.join(risk.categories) or 'distress'} ({risk.level}){role}"

            def apply(safety: Dict[str, Any]) -> None:
                notes = [n for n in (safety.get("notes") or []) if n != stamp][-4:]
                safety["notes"] = notes + [stamp]

            _update_safety_state(user_id, apply)

    async def _emit_stream(
        self,
        chunks: AsyncIterator[str],
        *,
        seq: Optional[int],
        stream: Optional[TextStream] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dict[str, Any]:
        """
        Stream a therapist reply, then store it. If generation fails or is
        refused part-way, the partial bubble is retracted and nothing is
        stored; the caller decides what happens next.
        """
        message_id = uuid.uuid4()
        text = ""
        started = False
        try:
            async for chunk in chunks:
                if not started:
                    await manager.broadcast(self.session_id, {
                        "type": "streamStart",
                        "messageId": str(message_id),
                        "senderId": THERAPIST_ID,
                        "senderName": THERAPIST_NAME,
                    })
                    started = True
                    self.visible = True
                text += chunk
                await manager.broadcast(self.session_id, {
                    "type": "streamToken", "messageId": str(message_id), "token": chunk,
                })
        except LLMError:
            if started:
                await manager.broadcast(self.session_id, {"type": "streamCancel", "messageId": str(message_id)})
                self.visible = False
            raise

        final = text.strip()
        if stream and stream.result and stream.result.stop_reason == "max_tokens":
            final = _trim_to_sentence(final)
        if not final:
            if started:
                await manager.broadcast(self.session_id, {"type": "streamCancel", "messageId": str(message_id)})
            raise LLMError("empty reply")
        saved = await self.persist_therapist_message(final, message_id=message_id, metadata=metadata, seq=seq)
        if not saved:
            raise LLMError("reply could not be stored")
        await manager.broadcast(self.session_id, {"type": "streamEnd", **saved, "suggestEndSession": False})
        return saved

    async def _send_whole(
        self,
        text: str,
        *,
        seq: Optional[int] = None,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        saved = await self.persist_therapist_message(text.strip(), metadata=metadata, seq=seq)
        if saved:
            self.visible = True
            await manager.broadcast(self.session_id, {"type": "message", **saved, "suggestEndSession": False})
        return saved

    # -- private ------------------------------------------------------------

    async def _private_turn(self, pending: List[transcript.ChatLine], lines: List[transcript.ChatLine]) -> None:
        user_id = pending[-1].sender_id
        await self._typing(True)
        risk_task = self._assess(pending, lines)
        extra_note = self.followup_note if self.followup_user == user_id else None
        prior = self.protocol_sent.get(user_id)
        followthrough = engine.safety_followthrough_note(prior[1]) if prior else None
        notes = [n for n in (extra_note, followthrough) if n]

        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_private_request(db, session, user_id, extra_note="\n\n".join(notes) or None)
        seq = await self._reserve_reply_seq()
        draft_stream = TextStream(
            purpose=request.purpose, system=request.system, messages=request.messages,
            max_tokens=PRIVATE_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
            timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
        )
        held = HeldStream(draft_stream)

        pending_through = max((l.sequence_number for l in pending), default=0)

        async def on_late(risk: RiskAssessment) -> None:
            async with self.turn_lock:
                handled = self.protocol_sent.get(user_id)
                rank = RISK_LEVELS.index(risk.level) if risk.level in RISK_LEVELS else 0
                if handled is not None and rank <= handled[0] and set(risk.categories) <= handled[1]:
                    # Same concern, no escalation, already followed up: don't ask again.
                    await self._record_safety(user_id, risk)
                    return
                if self._has_newer_message(user_id, pending_through):
                    # They've written again since; answer it with this in mind
                    # rather than interrupting with a separate safety message.
                    held_risk = self.carried_risk.get(user_id)
                    if held_risk is None or held_risk.rank < risk.rank:
                        self.carried_risk[user_id] = risk
                    return
                if _reply_covers_risk(self.last_reply_text.get(user_id, ""), risk):
                    # The reply they just read already sent them to the right
                    # help ("call 911 now"): add the card, not another message.
                    await self._record_safety(user_id, risk)
                    prev_rank, prev_categories = self.protocol_sent.get(user_id, (0, frozenset()))
                    self.protocol_sent[user_id] = (max(rank, prev_rank), frozenset(prev_categories | set(risk.categories)))
                    if risk.shows_resources:
                        await self._send_card(user_id, resource_card(risk, speaker_name=self._user_name(user_id)))
                    return
                if self.draft_addressed_safety.get(user_id) and risk.level == "moderate":
                    # The reply they saw already asked about their safety:
                    # add the support options, not another round of questions.
                    await self._record_safety(user_id, risk)
                    prev_rank, prev_categories = self.protocol_sent.get(user_id, (0, frozenset()))
                    self.protocol_sent[user_id] = (max(rank, prev_rank), frozenset(prev_categories | set(risk.categories)))
                    if risk.shows_resources:
                        await self._send_card(user_id, resource_card(risk, speaker_name=self._user_name(user_id)))
                    return
                await self._private_protocol_reply(user_id, risk, nudge=engine.LATE_SAFETY_NUDGE)
                await self._typing(False)

        try:
            risk = await self._await_risk(risk_task, pending, on_late=on_late)
            carried = self.carried_risk.pop(user_id, None)
            if carried is not None and carried.rank > risk.rank:
                risk = carried
            if risk.needs_protocol and prior is not None:
                rank = RISK_LEVELS.index(risk.level) if risk.level in RISK_LEVELS else 0
                if rank <= prior[0] and set(risk.categories) <= prior[1]:
                    # Same concern, no escalation: the draft already follows through.
                    risk = RiskAssessment()
            if risk.needs_protocol:
                held.cancel()
                await self._private_protocol_reply(user_id, risk, seq=seq)
                return
            try:
                await self._emit_stream(held.release(), seq=seq, stream=draft_stream)
            except LLMError:
                keyword_risk = keyword_screen(transcript.format_lines(pending))
                if keyword_risk.categories:
                    await self._crisis_fallback(user_id, keyword_risk, private=True, seq=seq)
                    return
                raise
            _log_call(self.session_id, draft_stream.result)
            shown = (draft_stream.result.text if draft_stream.result else "") or ""
            self.last_reply_text[user_id] = shown
            self.draft_addressed_safety[user_id] = bool(_SAFETY_QUESTION.search(shown))
            if extra_note:
                self._consume_followup(user_id)
        finally:
            held.cancel()
            self._cancel_risk(risk_task)

    def _has_newer_message(self, user_id: str, after_seq: int) -> bool:
        with SessionLocal() as db:
            return any(
                l.sequence_number > after_seq and l.sender_id == user_id
                for l in engine.load_lines(db, _uuid(self.session_id))
            )

    def _user_name(self, user_id: Optional[str]) -> Optional[str]:
        if not user_id:
            return None
        try:
            with SessionLocal() as db:
                user = db.get(User, _uuid(user_id))
                return user.name if user else None
        except Exception:  # noqa: BLE001
            return None

    def _consume_followup(self, user_id: str) -> None:
        self.followup_note = None
        self.followup_user = None
        _clear_private_followup(user_id)

    async def _private_protocol_reply(
        self,
        user_id: str,
        risk: RiskAssessment,
        *,
        seq: Optional[int] = None,
        nudge: Optional[str] = None,
    ) -> None:
        await self._record_safety(user_id, risk)
        rank = RISK_LEVELS.index(risk.level) if risk.level in RISK_LEVELS else 0
        prev_rank, prev_categories = self.protocol_sent.get(user_id, (0, frozenset()))
        self.protocol_sent[user_id] = (max(rank, prev_rank), frozenset(prev_categories | set(risk.categories)))
        card = resource_card(risk, speaker_name=self._user_name(user_id)) if risk.shows_resources else None
        card_shown = await self._send_card(user_id, card) if card else False
        await self._typing(True)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_private_request(
                db, session, user_id, risk=risk, nudge=nudge, card_shown=card_shown,
            )
        stream = TextStream(
            purpose="crisis_reply", system=request.system, messages=request.messages,
            max_tokens=PRIVATE_MAX_TOKENS, effort="medium",
            timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
        )
        # Private sessions have one participant, so the card can live on the
        # message and re-appear when the conversation is reopened.
        metadata = {"safety": risk.as_dict(), **({"resources": card} if card else {})}
        try:
            await self._emit_stream(stream, seq=seq, stream=stream, metadata=metadata)
            _log_call(self.session_id, stream.result)
        except LLMError:
            await self._send_whole(CRISIS_FALLBACK_MESSAGE, seq=seq, metadata={**metadata, "fallback": True})

    async def _crisis_fallback(
        self,
        user_id: Optional[str],
        risk: RiskAssessment,
        *,
        private: bool,
        seq: Optional[int] = None,
        request: Optional[engine.ReplyRequest] = None,
    ) -> None:
        """Used only when every model call failed while risk was flagged."""
        if private:
            await self._record_safety(user_id, risk)
            card = resource_card(risk, speaker_name=self._user_name(user_id)) if (user_id and risk.shows_resources) else None
            if card:
                await self._send_card(user_id, card)
            metadata = {"safety": risk.as_dict(), "fallback": True, **({"resources": card} if card else {})}
            await self._send_whole(CRISIS_FALLBACK_MESSAGE, seq=seq, metadata=metadata)
            return
        await self._record_safety(None, risk, note=False)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            partner_ids = [str(p) for p in (session.participants if session else [])]
        for partner_id in partner_ids:
            await self._send_card(partner_id, generic_support_card(), durable=True)
        await self._send_whole(JOINT_SAFETY_FALLBACK_MESSAGE, seq=seq)

    # -- joint --------------------------------------------------------------

    def _partner_names(self) -> Dict[str, str]:
        fl = self.ensure_floor()
        return dict(fl.partners) if fl else {}

    def _session_state(self, trigger: str, directive: Optional[str]) -> Optional[str]:
        fl = self.ensure_floor()
        if fl is None:
            return None
        return engine.render_session_state(fl, time.monotonic(), trigger=trigger, directive=directive)

    def _resolve_partner(self, request: engine.ReplyRequest, name: str) -> Optional[str]:
        if not name or not request.joint_context:
            return None
        lowered = name.strip().lower()
        matches = [str(p["id"]) for p in request.joint_context.partners if p["name"].strip().lower() == lowered]
        return matches[0] if len(matches) == 1 else None

    async def _end_joint_session(self, reason: str) -> None:
        """
        End the joint session now: "safety" (something that can't be worked on
        with both present), "heat" (it kept boiling over) or "guide_ended"
        (the guide closed it). Both partners see an ordinary ending, get the
        same private check-in, and joint sessions pause (30 days for safety,
        24 hours otherwise). The reason stays internal.
        """
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            if not session or session.status != "active":
                return
            session.status = "ending"
            session.ended_at = datetime.utcnow()
            context = dict(session.current_context or {})
            context["ended_reason"] = reason
            session.current_context = context
            db.commit()
            participants = [str(p) for p in session.participants or []]
            ended_at = session.ended_at.isoformat()
            if session.group_id:
                gate.add_hold(db, session.group_id, "safety" if reason == "safety" else "cooldown",
                              source_session_id=session.id)
        self.stop_floor()
        await self._set_floor_status(None)
        await manager.broadcast(self.session_id, {
            "type": "sessionStatus", "sessionId": self.session_id, "status": "ending", "endedAt": ended_at,
        })
        # Every early ending promises a separate follow-up; both get the same one.
        for partner_id in participants:
            _queue_joint_checkin(partner_id)
        self.spawn(self._process_ended())

    async def _process_ended(self) -> None:
        from app.services.session_service import SessionService

        db = SessionLocal()
        try:
            result = await SessionService(db).process_ended_session(self.session_id)
            status = (result or {}).get("status")
            if status and status != "deleted":
                await manager.broadcast(self.session_id, {
                    "type": "sessionStatus", "sessionId": self.session_id, "status": status,
                })
        except Exception:  # noqa: BLE001
            logger.exception("joint_end_processing_failed session=%s", self.session_id)
        finally:
            db.close()

    async def _joint_protocol_reply(
        self,
        request: engine.ReplyRequest,
        risk: RiskAssessment,
        *,
        seq: Optional[int],
        nudge: Optional[str] = None,
        speaker_id: Optional[str] = None,
    ) -> None:
        """
        Safety in the shared room (research/02 section 6.4):
        - Suicide, self-harm, medical emergency: in the open, at once. Both get
          the crisis card; the facilitator asks plainly.
        - Partner violence, sexual coercion, threats, a child at risk: never
          probed, named or resource-dropped in the room. Both get the same
          neutral card, the session ends in an ordinary way, joint sessions
          close for a while, and both get the same private check-in.
        """
        names = self._partner_names()
        partner_ids = list(names) or [str(p["id"]) for p in (request.joint_context.partners if request.joint_context else [])]
        at_risk_id = self._resolve_partner(request, risk.at_risk_person)
        categories = set(risk.categories)
        open_crisis = bool(categories & OPEN_CRISIS_CATEGORIES) or risk.level == "imminent"
        interpersonal = bool(categories & gate.INTERPERSONAL)
        await self._record_safety(at_risk_id, risk, note=bool(at_risk_id) and open_crisis)

        directive: Optional[str] = None
        end_reason: Optional[str] = None
        fallback = JOINT_SAFETY_FALLBACK_MESSAGE
        if open_crisis:
            crisis = RiskAssessment(
                level=risk.level,
                categories=sorted(categories & OPEN_CRISIS_CATEGORIES) or ["suicide_self_harm"],
                at_risk_person=risk.at_risk_person,
            )
            card = resource_card(crisis)
            for partner_id in partner_ids:
                await self._send_card(partner_id, card, durable=True)
            person = at_risk_id or speaker_id
            if risk.level == "imminent":
                directive = "emergency"
            else:
                directive = f"crisis_self_harm:{names.get(person, '')}" if person else "crisis_self_harm"
            if at_risk_id:
                _queue_private_followup(at_risk_id, crisis)
            for partner_id in partner_ids:
                if partner_id != at_risk_id:
                    _queue_joint_checkin(partner_id)
            if interpersonal:
                end_reason = "safety"      # e.g. suicide used as leverage
        elif interpersonal:
            for partner_id in partner_ids:
                await self._send_card(partner_id, generic_support_card(), durable=True)
            # Fixed words, not model-written: an ordinary ending that points at
            # no one (research/02 section 6.5), so the disclosure isn't exposed.
            first_names = [n.split()[0] for n in names.values() if n] or []
            ending = (", ".join(first_names) + ", " if first_names else "") + "let's stop here for today. I'll follow up with each of you separately."
            ending = ending[0].upper() + ending[1:]
            saved = await self._send_whole(ending, seq=seq)
            self.consecutive_passes = 0
            fl = self.ensure_floor()
            if saved and fl is not None:
                fl.on_guide_message(ending, floor_mod.Control(next="either", expect="none", length="short", end=True), time.monotonic())
            await self._end_joint_session("safety")
            return
        else:
            for partner_id in partner_ids:
                await self._send_card(partner_id, generic_support_card(), durable=True)

        state = self._session_state("safety", directive)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(
                db, session, risk=None if directive else risk,
                connected_ids=manager.connected_user_ids(self.session_id), nudge=nudge, state_block=state,
            )
        reply = None
        control = None
        try:
            result = await complete_text(
                purpose="crisis_reply", system=request.system, messages=request.messages,
                max_tokens=JOINT_MAX_TOKENS, effort="medium",
                timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
            )
            _log_call(self.session_id, result)
            control, reply = floor_mod.parse_control(result.text)
        except LLMError:
            reply = None
        # Joint message metadata is visible to both partners: no categories in it.
        saved = await self._send_whole(reply or fallback, seq=seq)
        self.consecutive_passes = 0
        fl = self.ensure_floor()
        if saved and fl is not None:
            fl.on_guide_message(reply or fallback, control, time.monotonic())
        if end_reason:
            await self._end_joint_session(end_reason)
        elif control is not None and control.end:
            # The guide said the session is ending: make it true (both partners
            # get a private check-in), rather than leaving it open.
            await self._end_joint_session("safety" if risk.interpersonal else "guide_ended")

    async def _joint_turn(self, pending: List[transcript.ChatLine], lines: List[transcript.ChatLine]) -> None:
        trigger = self.turn_trigger or "reply"
        directive = self.turn_directive
        self.turn_trigger = None
        self.turn_directive = None
        fl = self.ensure_floor()
        await self._typing(True)
        risk_task = self._assess(pending, lines) if pending else None
        connected = manager.connected_user_ids(self.session_id)
        seen_until = time.monotonic()
        state = self._session_state(trigger, directive)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(db, session, connected_ids=connected, state_block=state)
        seq = await self._reserve_reply_seq()
        fixed = fixed_directive_text(directive, fl) if directive else None
        if fixed is not None:
            # Saying who is or isn't here is never left to the model: it once
            # told a partner the other was "still here" after she had left.
            draft_task = asyncio.create_task(_static_result(fixed))
        else:
            draft_task = asyncio.create_task(complete_text(
                purpose=request.purpose, system=request.system, messages=request.messages,
                max_tokens=JOINT_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
                timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
            ))
        speaker_id = pending[-1].sender_id if pending else None
        pending_through = max((l.sequence_number for l in pending), default=0)

        flagged, self.flagged_risk = self.flagged_risk, None
        if fl is not None:
            fl.risk_flag = False
        if flagged is not None:
            # The per-message screen already found risk: answer it now.
            draft_task.cancel()
            if risk_task is not None:
                self._cancel_risk(risk_task)
            self.risk_handled_through_seq = max(self.risk_handled_through_seq, pending_through)
            await self._joint_protocol_reply(
                request, flagged, seq=seq, speaker_id=self.flagged_speaker or speaker_id,
            )
            return

        async def on_late(risk: RiskAssessment) -> None:
            async with self.turn_lock:
                await self._typing(True)
                await self._joint_protocol_reply(
                    request, risk, seq=None, nudge=engine.LATE_SAFETY_NUDGE_JOINT, speaker_id=speaker_id,
                )
                await self._typing(False)

        try:
            if risk_task is not None:
                risk = await self._await_risk(risk_task, pending, on_late=on_late)
                if not risk.needs_protocol:
                    # In the shared room, signs that someone can't speak freely
                    # always count, whatever the classifier said.
                    constraint = joint_constraint_screen(transcript.format_lines(pending))
                    if constraint.needs_protocol:
                        risk = constraint
                if risk.needs_protocol:
                    draft_task.cancel()
                    self.risk_handled_through_seq = max(self.risk_handled_through_seq, pending_through)
                    await self._joint_protocol_reply(request, risk, seq=seq, speaker_id=speaker_id)
                    return
            try:
                result = await draft_task
            except LLMError:
                fallback = keyword_screen(transcript.format_lines(pending)) if pending else None
                if fallback is not None and fallback.categories:
                    await self._crisis_fallback(None, fallback, private=False, seq=seq)
                    return
                raise
            _log_call(self.session_id, result)
        finally:
            if not draft_task.done():
                draft_task.cancel()
            if risk_task is not None:
                self._cancel_risk(risk_task)

        control, reply = floor_mod.parse_control(result.text)
        names = list(fl.partners.values()) if fl is not None else []
        if reply and names and _stranger_names(reply, names):
            # Copied a name from the prompt's examples: ask once more, explicitly.
            control, reply = await self._joint_regenerate(
                f"Your draft used a name that isn't one of these partners. Their names are {' and '.join(names)}; "
                "use only those, and attribute each message to the person who actually wrote it.",
                trigger, directive,
            )
            if reply and _stranger_names(reply, names):
                reply = None
        if reply and joint_reply_violations(reply, transcript.format_lines(lines)):
            # Never let a joint reply imply private knowledge ("what you told me
            # privately") or raise a secret topic nobody here has raised.
            logger.warning("joint_privacy_regenerate session=%s", self.session_id)
            control, reply = await self._joint_regenerate(JOINT_PRIVACY_CORRECTION, trigger, directive)
            if reply and joint_reply_violations(reply, transcript.format_lines(lines)):
                reply = JOINT_PRIVACY_FALLBACK
                control = floor_mod.Control(next="both", expect="choice", length="short")
        leak = _graph_leaks(request, reply, lines) if reply else []
        if leak:
            # A name that exists only in someone's private notes, and nobody has
            # said here: the draft drew on a private session.
            logger.warning("joint_graph_leak_regenerate session=%s", self.session_id)
            control, reply = await self._joint_regenerate(
                "Your draft mentioned someone or something that hasn't come up in this joint session. Use only "
                "what the two of them have said here and in their earlier joint sessions.",
                trigger, directive,
            )
            if reply and _graph_leaks(request, reply, lines):
                reply = JOINT_PRIVACY_FALLBACK
                control = floor_mod.Control(next="both", expect="choice", length="short")
        if directive and directive.startswith("heat_stop:") and reply:
            hot = directive.split(":", 1)[1]
            if _first_named(reply, names) not in (None, hot):
                # Never pin a hurtful message on the wrong partner.
                reply = heat_stop_template(hot)
                control = floor_mod.Control(next="both", expect="choice", length="short")
        if (control and control.passed) or not reply:
            if directive and directive.startswith("heat_stop:"):
                reply = heat_stop_template(directive.split(":", 1)[1])
                control = floor_mod.Control(next="both", expect="choice", length="short")
            elif directive and not directive.startswith(("start_closing", "suggest_ending")):
                control, reply = await self._joint_regenerate(
                    "A directive applies to this turn: write the message now. Do not pass.", trigger, directive,
                )
            if directive and (not reply or floor_mod.words(reply) < 5):
                # A nudge or invitation that came back empty or cryptic ("One
                # sentence.") is worse than a plain, kind line.
                fallback = directive_fallback(directive, fl)
                if fallback is not None:
                    reply, control = fallback
            if not reply:
                self.consecutive_passes += 1
                if pending:
                    self.passed_through_seq = max(self.passed_through_seq, max(l.sequence_number for l in pending))
                if fl is not None:
                    fl.on_pass(control, time.monotonic(), seen_until=seen_until)
                logger.info("joint_pass session=%s trigger=%s consecutive=%s", self.session_id, trigger, self.consecutive_passes)
                return
        elif result.stop_reason == "max_tokens":
            reply = _trim_to_sentence(reply)
        if directive and floor_mod.words(reply) < 5:
            fallback = directive_fallback(directive, fl)
            if fallback is not None:
                reply, control = fallback

        kind = None
        if directive and directive.startswith("welcome_joined"):
            kind = "opener"
        elif fixed is not None and directive and directive.startswith("hold_for_partner"):
            kind = "hold"   # not a start: the partner who arrives later still gets the introduction
        saved = await self._send_whole(reply, seq=seq, metadata={"kind": kind} if kind else None)
        self.consecutive_passes = 0
        if not saved:
            return
        if fl is not None:
            fl.on_guide_message(reply, control, time.monotonic(), seen_until=seen_until)
        if directive and directive.startswith("heat_end"):
            await self._end_joint_session("heat")
            return
        if control is not None and control.end:
            # The guide closed the session and said it will follow up with each
            # of them: make that true.
            await self._end_joint_session("guide_ended")
            return
        self.spawn(self._joint_post_turn())

    async def _joint_regenerate(self, correction: str, trigger: str, directive: Optional[str]):
        state = self._session_state(trigger, directive)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(
                db, session, correction=correction, connected_ids=manager.connected_user_ids(self.session_id),
                state_block=state,
            )
        try:
            result = await complete_text(
                purpose="joint_reply", system=request.system, messages=request.messages,
                max_tokens=JOINT_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
                timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
            )
        except LLMError:
            return None, None
        _log_call(self.session_id, result)
        control, reply = floor_mod.parse_control(result.text)
        if control and control.passed:
            return control, None
        return control, reply or None

    async def _joint_post_turn(self) -> None:
        """Background: propose tasks the couple is converging on; hint at wrap-up."""
        from app.services.checkin_service import CheckInService

        try:
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(self.session_id))
                if not session or session.type != "joint" or not session.group_id:
                    return
                lines = engine.load_lines(db, session.id)
                participants = [str(p) for p in session.participants or []]
                users = {str(u.id): u.name for u in db.query(User).filter(User.id.in_(session.participants)).all()}
                group_id = str(session.group_id)
                existing = [t["title"] for t in memory.task_entries(db, session.group_id, list(session.participants))]
            names = [users.get(p, "Partner") for p in participants]
            prompt = (
                f"Partners: {', '.join(names)}\n"
                f"Existing tasks: {'; '.join(existing) or 'none'}\n\n"
                f"Recent conversation (Thirdwheel = the AI guide):\n{transcript.plain_transcript(lines, limit=14)}"
            )
            payload, result = await complete_json(
                purpose="joint_post_turn",
                system=prompts.JOINT_POST_TURN_SYSTEM,
                messages=[{"role": "user", "content": prompt}],
                schema=prompts.JOINT_POST_TURN_SCHEMA,
                max_tokens=1500,
                effort="low",
            )
            _log_call(self.session_id, result)
        except LLMError:
            return
        except Exception:  # noqa: BLE001
            logger.warning("joint_post_turn_failed session=%s", self.session_id)
            return

        name_to_id = {name.strip().lower(): pid for pid, name in users.items()}
        created = []
        seen_titles = list(existing)
        proposals = []
        for raw in (payload.get("task_proposals") or [])[:2]:
            title = str(raw.get("title") or "")
            # The same agreement keeps getting re-proposed in new words.
            if not title.strip() or any(_similar_title(title, t) for t in seen_titles):
                continue
            seen_titles.append(title)
            proposals.append(raw)
        try:
            with SessionLocal() as db:
                service = CheckInService(db)
                for raw in proposals:
                    assigned_raw = str(raw.get("assigned_to") or "").strip().lower()
                    if assigned_raw == "both":
                        assignees = participants
                    elif assigned_raw in name_to_id:
                        assignees = [name_to_id[assigned_raw]]
                    else:
                        continue
                    proposer = name_to_id.get(str(raw.get("proposed_by") or "").strip().lower())
                    for assignee in assignees:
                        verifier = next((p for p in participants if p != assignee), None)
                        checkin = service.create_task_proposal(
                            group_id=group_id,
                            assigned_to=assignee,
                            title=raw.get("title"),
                            description=raw.get("description"),
                            proposed_by=proposer,
                            verifier_id=verifier,
                            requires_verification=False,
                            frequency=raw.get("frequency", "weekly"),
                            duration_days=raw.get("duration_days", 7),
                            session_id=self.session_id,
                            commit=True,
                        )
                        if checkin:
                            created.append({
                                "id": str(checkin.id),
                                "groupId": str(checkin.group_id),
                                "title": checkin.title,
                                "description": checkin.description,
                                "status": checkin.status,
                                "assignedTo": str(checkin.assigned_to),
                                "verifierId": str(checkin.verifier_id) if checkin.verifier_id else None,
                                "requiresVerification": checkin.requires_verification,
                                "assignedApproved": checkin.assigned_approved,
                                "verifierApproved": checkin.verifier_approved,
                                "progress": checkin.progress,
                                "frequency": checkin.frequency,
                                "durationDays": (checkin.progress or {}).get("total", 7),
                                "createdAt": checkin.created_at.isoformat(),
                            })
        except Exception:  # noqa: BLE001
            logger.warning("task_proposal_create_failed session=%s", self.session_id)
        for task in created:
            await manager.broadcast(self.session_id, {"type": "taskProposal", "task": task})
        if payload.get("suggest_end"):
            await manager.broadcast(self.session_id, {"type": "sessionHint", "hint": "suggest_end"})

    # -- opener -------------------------------------------------------------

    async def run_opener(self, user_id: str) -> None:
        async with self.turn_lock:
            extra_note = None
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(self.session_id))
                if not session or session.status != "active":
                    return
                if db.query(Message.id).filter(Message.session_id == session.id).first() is not None:
                    return
                self.session_type = session.type
                if session.type == "private":
                    extra_note = self.followup_note if self.followup_user == user_id else None
                    request = engine.build_private_request(db, session, user_id, opener=True, extra_note=extra_note)
                else:
                    request = engine.build_joint_request(db, session, opener=True)
            seq = await self._reserve_reply_seq()
            await self._typing(True)
            try:
                if self.session_type == "private":
                    stream = TextStream(
                        purpose=request.purpose, system=request.system, messages=request.messages,
                        max_tokens=OPENER_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
                        timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
                    )
                    await self._emit_stream(stream, seq=seq, stream=stream, metadata={"kind": "opener"})
                    _log_call(self.session_id, stream.result)
                    if extra_note:
                        self._consume_followup(user_id)
                else:
                    result = await complete_text(
                        purpose=request.purpose, system=request.system, messages=request.messages,
                        max_tokens=OPENER_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
                        timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
                    )
                    _log_call(self.session_id, result)
                    control, text = floor_mod.parse_control(result.text)
                    if text:
                        saved = await self._send_whole(text, seq=seq, metadata={"kind": "opener"})
                        fl = self.ensure_floor()
                        if saved and fl is not None:
                            fl.on_guide_message(text, control, time.monotonic())
            except LLMError:
                logger.warning("opener_failed session=%s", self.session_id)
                if self.session_type == "private":
                    # Never leave someone in front of an empty chat because the
                    # model was busy: a short, honest welcome instead.
                    with SessionLocal() as db:
                        empty = db.query(Message.id).filter(Message.session_id == _uuid(self.session_id)).first() is None
                    if empty:
                        await self._send_whole(PRIVATE_OPENER_FALLBACK, seq=seq, metadata={"kind": "opener", "fallback": True})
            except Exception:  # noqa: BLE001
                logger.exception("opener_crashed session=%s", self.session_id)
            finally:
                self.visible = False
                self._release_reservation()
                await self._typing(False)
        if self.session_type == "joint":
            # Messages that arrived while the opener was being written.
            self.rerun = False
            self.evaluate_floor()


# ---------------------------------------------------------------------------
# Registry and entry points used by the WebSocket handler
# ---------------------------------------------------------------------------

_runtimes: Dict[str, SessionRuntime] = {}
_recent_messages: Dict[str, List[float]] = {}


def _rate_limited(user_id: str) -> bool:
    now = time.monotonic()
    window = [t for t in _recent_messages.get(user_id, []) if now - t < 60.0]
    limited = len(window) >= settings.MESSAGE_RATE_LIMIT_PER_MINUTE
    if not limited:
        window.append(now)
    if window:
        _recent_messages[user_id] = window
    else:
        _recent_messages.pop(user_id, None)
    return limited


def get_runtime(session_id: str) -> SessionRuntime:
    runtime = _runtimes.get(session_id)
    if runtime is None:
        runtime = SessionRuntime(session_id)
        _runtimes[session_id] = runtime
    return runtime


async def _deliver_pending_card(session_id: str, user_id: str) -> None:
    card = _read_safety_state(user_id).get("pending_card")
    if card:
        delivered = await manager.send_to_user_in_session(session_id, user_id, {"type": "safetyResources", **card})
        if delivered:
            _clear_pending_card(user_id)


async def handle_connect(session_id: str, user_id: str) -> None:
    runtime = get_runtime(session_id)
    with SessionLocal() as db:
        session = db.get(SessionModel, _uuid(session_id))
        if not session:
            return
        runtime.session_type = session.type
        session_active = session.status == "active"
        has_messages = db.query(Message.id).filter(Message.session_id == session.id).first() is not None

    await _deliver_pending_card(session_id, user_id)

    if runtime.session_type == "joint":
        await _connect_joint(runtime, session_id, user_id, session_active=session_active, has_messages=has_messages)
        return

    if runtime.session_type == "private" and session_active:
        followup = _read_safety_state(user_id).get("followup")
        if followup and followup.get("kind") == "joint_checkin":
            # Same check-in for both partners after a joint session ended early: no card, ask first.
            runtime.followup_note = engine.JOINT_CHECKIN_FOLLOWUP_NOTE
            runtime.followup_user = user_id
        elif followup:
            card = resource_card(RiskAssessment(
                level=followup.get("level") or "high",
                categories=list(followup.get("categories") or []),
            ))
            delivered = await manager.send_to_user_in_session(session_id, user_id, {"type": "safetyResources", **card})
            if delivered:
                # Cleared once the check-in reply has actually been stored.
                runtime.followup_note = engine.PRIVATE_SAFETY_FOLLOWUP_NOTE
                runtime.followup_user = user_id

    if not settings.SESSION_OPENERS_ENABLED or not session_active:
        return
    if has_messages or runtime.opener_attempted:
        if has_messages:
            await _resume_if_unanswered(runtime)
        return
    runtime.opener_attempted = True
    runtime.spawn(runtime.run_opener(user_id))


async def _connect_joint(
    runtime: SessionRuntime, session_id: str, user_id: str, *, session_active: bool, has_messages: bool,
) -> None:
    if not session_active:
        return
    if not has_messages:
        # The gate can close after a session was created (for example a
        # private disclosure). Same neutral message for whoever arrives.
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(session_id))
            group = db.get(Group, session.group_id) if session and session.group_id else None
            status = gate.check(db, group) if group else None
        if status is not None and not status.open:
            await manager.send_to_user_in_session(session_id, user_id, {
                "type": "sessionStatus", "sessionId": session_id, "status": "unavailable",
                "message": gate.CLOSED_MESSAGE,
            })
            return
    fl = runtime.ensure_floor()
    if fl is None:
        return
    fl.on_presence(manager.connected_user_ids(session_id), time.monotonic())
    if not has_messages:
        # Open only once both partners are here; until then both see who we're waiting for.
        if settings.SESSION_OPENERS_ENABLED and len(fl.present) >= 2 and not runtime.opener_attempted:
            runtime.opener_attempted = True
            await runtime._set_floor_status(None)
            runtime.spawn(runtime.run_opener(user_id))
        elif len(fl.present) < 2:
            absent = [pid for pid in fl.partners if pid not in fl.present]
            await runtime._set_floor_status(f"Waiting for {fl.name(absent[0])}" if absent else None)
        return
    if (
        settings.SESSION_OPENERS_ENABLED and len(fl.present) >= 2
        and not runtime.intro_done and not _joint_intro_given(session_id)
    ):
        # One partner wrote while alone; the other just arrived. They still get
        # the introduction (AI guide, privacy, pausing), and so does the first.
        runtime.intro_done = True
        runtime.pending_turn = ("joined", f"welcome_joined:{fl.name(user_id)}")
    # Background bookkeeping (status broadcasts, task proposals) must not stop
    # the floor from looking at the room when someone arrives.
    runtime.evaluate_floor()


def _joint_intro_given(session_id: str) -> bool:
    """Has the guide said anything here besides "I'll wait for your partner"?"""
    with SessionLocal() as db:
        rows = db.query(Message.message_metadata).filter(
            Message.session_id == _uuid(session_id), Message.sender_id == THERAPIST_ID,
        ).all()
    return any(((meta or {}).get("kind") != "hold") for (meta,) in rows)


async def _resume_if_unanswered(runtime: SessionRuntime) -> None:
    """After a reconnect or restart, answer messages left without a reply."""
    if runtime.busy:
        return
    with SessionLocal() as db:
        lines = engine.load_lines(db, _uuid(runtime.session_id))
    pending = transcript.human_lines_since_last_therapist(lines)
    # Messages the facilitator deliberately stayed quiet for don't re-open the turn.
    if pending and max(l.sequence_number for l in pending) > runtime.passed_through_seq:
        runtime.schedule_turn()


async def broadcast_presence(session_id: str, user_id: str, user_name: Optional[str], online: bool) -> None:
    """Tell the other participants who is in the room (joint sessions)."""
    await manager.broadcast(session_id, {
        "type": "presence",
        "userId": user_id,
        "userName": user_name,
        "online": online,
        "onlineUserIds": sorted(manager.connected_user_ids(session_id)),
    })


async def handle_disconnect(session_id: str, user_id: str, user_name: Optional[str] = None) -> None:
    runtime = _runtimes.get(session_id)
    if runtime and user_id in runtime.typing:
        runtime.set_typing(user_id, False)
        await manager.broadcast_typing(session_id, user_id, False)
    if user_id not in manager.connected_user_ids(session_id):
        await broadcast_presence(session_id, user_id, user_name, False)
    connected = manager.connected_user_ids(session_id)
    if runtime and runtime.floor is not None:
        runtime.floor.on_presence(connected, time.monotonic())
        if connected:
            runtime.evaluate_floor()
        else:
            runtime.stop_floor()
    if runtime and not connected and not runtime.busy:
        runtime.stop_floor()
        _runtimes.pop(session_id, None)


async def handle_user_message(session_id: str, user_id: str, data: Dict[str, Any], websocket) -> None:
    content = str(data.get("content") or "").strip()
    client_message_id = data.get("clientMessageId") or data.get("client_message_id")
    if not content:
        return
    if len(content) > MAX_MESSAGE_CHARS:
        await manager.send_personal_message(
            {
                "type": "error",
                "code": "too_long",
                "message": f"That message is too long to send at once (limit {MAX_MESSAGE_CHARS} characters). Try splitting it.",
                "clientMessageId": client_message_id,
                "retryable": False,
            },
            websocket,
        )
        return
    if _rate_limited(user_id):
        await manager.send_personal_message(
            {
                "type": "error",
                "code": "rate_limited",
                "message": "You're sending messages very quickly. Take a breath and try again in a moment.",
                "clientMessageId": client_message_id,
                "retryable": False,
            },
            websocket,
        )
        return

    runtime = get_runtime(session_id)
    saved, problem = await runtime.persist_user_message(user_id, content, client_message_id)
    if saved and problem == "duplicate":
        await manager.send_personal_message({"type": "messageAck", "clientMessageId": client_message_id, **saved}, websocket)
        return
    if not saved:
        if problem in {"not_found", "forbidden"}:
            await manager.send_personal_message({"type": "error", "code": problem, "message": "Session unavailable"}, websocket)
        else:
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(session_id))
                ended_at = session.ended_at.isoformat() if session and session.ended_at else None
            await manager.send_personal_message(
                {"type": "sessionStatus", "sessionId": session_id, "status": problem, "endedAt": ended_at},
                websocket,
            )
        return

    await manager.broadcast(session_id, {"type": "message", **saved}, exclude_websocket=websocket)
    await manager.send_personal_message({"type": "messageAck", "clientMessageId": client_message_id, **saved}, websocket)
    runtime.set_typing(user_id, False)
    fl = runtime.ensure_floor()
    if fl is not None:
        fl.on_message(user_id, content, time.monotonic())
        runtime.spawn(runtime.screen_joint_message(user_id, content, int(saved.get("sequenceNumber") or 0)))
    runtime.schedule_turn()


async def handle_typing(session_id: str, user_id: str, is_typing: bool, user_name: Optional[str] = None) -> None:
    runtime = get_runtime(session_id)
    runtime.set_typing(user_id, is_typing)
    await manager.broadcast_typing(session_id, user_id, is_typing, user_name)
    fl = runtime.ensure_floor()
    if fl is not None:
        fl.on_typing(user_id, is_typing, time.monotonic())
        runtime.evaluate_floor()


async def handle_retry(session_id: str, user_id: str) -> None:
    if _rate_limited(user_id):
        return
    runtime = get_runtime(session_id)
    with SessionLocal() as db:
        session = db.get(SessionModel, _uuid(session_id))
        if not session or _uuid(user_id) not in (session.participants or []) or session.status != "active":
            return
        runtime.session_type = session.type
    runtime.schedule_turn(immediate=True)
