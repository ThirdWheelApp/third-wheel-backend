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
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from sqlalchemy import func

from app.config.settings import settings
from app.db.database import SessionLocal
from app.db.models import LLMCall, Message, SafetyEvent, Session as SessionModel, User, UserProfile
from app.llm import LLMError, LLMResult, TextStream, complete_json, complete_text
from app.therapy import engine, memory, prompts, transcript
from app.therapy.safety import (
    CRISIS_FALLBACK_MESSAGE,
    RISK_LEVELS,
    RiskAssessment,
    assess_risk,
    generic_support_card,
    keyword_screen,
    resource_card,
)
from app.utils.logger import get_logger
from app.websocket.manager import manager

logger = get_logger(__name__)

THERAPIST_ID = transcript.THERAPIST_SENDER_ID
THERAPIST_NAME = "AI Therapist"
MAX_MESSAGE_CHARS = 4000
TYPING_FRESH_SECONDS = 8.0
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
    if not result:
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
        key = f"{user_id}:{card.get('title')}"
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

    def schedule_turn(self, immediate: bool = False) -> None:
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
                await self._send_reply_error()
            finally:
                self.visible = False
                self._release_reservation()
            await self._typing(False)
        if self.rerun:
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
        if not pending:
            return
        if self.session_type == "joint":
            await self._joint_turn(pending, lines)
        else:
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
            return await asyncio.wait_for(asyncio.shield(risk_task), timeout=settings.SAFETY_HOLD_TIMEOUT_SECONDS)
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
        try:
            with SessionLocal() as db:
                db.add(SafetyEvent(
                    id=uuid.uuid4(),
                    session_id=_uuid(self.session_id),
                    user_id=_uuid(user_id) if user_id else None,
                    level=risk.level,
                    categories=list(risk.categories),
                    source=risk.source,
                    created_at=datetime.utcnow(),
                ))
                db.commit()
        except Exception:  # noqa: BLE001
            logger.warning("safety_event_persist_failed session=%s", self.session_id)
        if user_id and note:
            stamp = f"{datetime.utcnow():%Y-%m-%d}: safety screen flagged {', '.join(risk.categories) or 'distress'} ({risk.level})"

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

        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_private_request(db, session, user_id, extra_note=extra_note)
        seq = await self._reserve_reply_seq()
        draft_stream = TextStream(
            purpose=request.purpose, system=request.system, messages=request.messages,
            max_tokens=PRIVATE_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
            timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
        )
        held = HeldStream(draft_stream)

        async def on_late(risk: RiskAssessment) -> None:
            async with self.turn_lock:
                await self._private_protocol_reply(user_id, risk, nudge=engine.LATE_SAFETY_NUDGE)
                await self._typing(False)

        try:
            risk = await self._await_risk(risk_task, pending, on_late=on_late)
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
            if extra_note:
                self._consume_followup(user_id)
        finally:
            held.cancel()
            self._cancel_risk(risk_task)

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
        card = resource_card(risk) if risk.shows_resources else None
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
            card = resource_card(risk) if (user_id and risk.shows_resources) else None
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

    async def _send_joint_resources(
        self,
        request: engine.ReplyRequest,
        at_risk_id: Optional[str],
        risk: RiskAssessment,
    ) -> None:
        """
        Resources in a joint session, where partners may be side by side.

        - Danger from the other partner (interpersonal categories): everyone
          gets the same neutral card now; the specific resources wait in the
          at-risk person's private space with a gentle check-in.
        - Self-directed risk (e.g. suicide) with a confidently identified
          person: that person gets the specific card, the other a neutral one.
        - Person not identified: neutral card for everyone, no follow-up.
        """
        partner_ids = [str(p["id"]) for p in (request.joint_context.partners if request.joint_context else [])]
        specific_for = at_risk_id if (at_risk_id and not risk.interpersonal and risk.shows_resources) else None
        for partner_id in partner_ids:
            card = resource_card(risk) if partner_id == specific_for else generic_support_card()
            await self._send_card(partner_id, card, durable=True)
        if risk.interpersonal and at_risk_id:
            _queue_private_followup(at_risk_id, risk)

    def _resolve_partner(self, request: engine.ReplyRequest, name: str) -> Optional[str]:
        if not name or not request.joint_context:
            return None
        lowered = name.strip().lower()
        matches = [str(p["id"]) for p in request.joint_context.partners if p["name"].strip().lower() == lowered]
        return matches[0] if len(matches) == 1 else None

    async def _joint_protocol_reply(self, request: engine.ReplyRequest, risk: RiskAssessment, *, seq: Optional[int], nudge: Optional[str] = None) -> None:
        at_risk_id = self._resolve_partner(request, risk.at_risk_person)
        # Only a confidently identified person gets a note in their profile.
        await self._record_safety(at_risk_id, risk, note=bool(at_risk_id))
        await self._send_joint_resources(request, at_risk_id, risk)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(
                db, session, risk=risk, connected_ids=manager.connected_user_ids(self.session_id), nudge=nudge,
            )
        # Joint message metadata is visible to both partners, so it never
        # carries safety categories.
        try:
            result = await complete_text(
                purpose="crisis_reply", system=request.system, messages=request.messages,
                max_tokens=JOINT_MAX_TOKENS, effort="medium",
                timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
            )
        except LLMError:
            await self._send_whole(JOINT_SAFETY_FALLBACK_MESSAGE, seq=seq)
            return
        _log_call(self.session_id, result)
        _, reply = _strip_pass(result.text)
        await self._send_whole(reply or JOINT_SAFETY_FALLBACK_MESSAGE, seq=seq)
        self.consecutive_passes = 0

    async def _joint_turn(self, pending: List[transcript.ChatLine], lines: List[transcript.ChatLine]) -> None:
        await self._typing(True)
        risk_task = self._assess(pending, lines)
        connected = manager.connected_user_ids(self.session_id)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(db, session, connected_ids=connected)
        seq = await self._reserve_reply_seq()
        draft_task = asyncio.create_task(complete_text(
            purpose=request.purpose, system=request.system, messages=request.messages,
            max_tokens=JOINT_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
            timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
        ))

        async def on_late(risk: RiskAssessment) -> None:
            async with self.turn_lock:
                await self._typing(True)
                await self._joint_protocol_reply(request, risk, seq=None, nudge=engine.LATE_SAFETY_NUDGE_JOINT)
                await self._typing(False)

        try:
            risk = await self._await_risk(risk_task, pending, on_late=on_late)
            if risk.needs_protocol:
                draft_task.cancel()
                await self._joint_protocol_reply(request, risk, seq=seq)
                return
            try:
                result = await draft_task
            except LLMError:
                fallback = keyword_screen(transcript.format_lines(pending))
                if fallback.categories:
                    await self._crisis_fallback(None, fallback, private=False, seq=seq)
                    return
                raise
            _log_call(self.session_id, result)
        finally:
            if not draft_task.done():
                draft_task.cancel()
            self._cancel_risk(risk_task)

        passed, reply = _strip_pass(result.text)
        if passed:
            if self.consecutive_passes < MAX_CONSECUTIVE_PASSES:
                self.consecutive_passes += 1
                self.passed_through_seq = max(line.sequence_number for line in pending)
                logger.info("joint_pass session=%s consecutive=%s", self.session_id, self.consecutive_passes)
                return
            reply = await self._joint_regenerate(
                "The partners have been talking for a while without you. Write a brief reply now; do not pass."
            )
            if not reply:
                return
        elif result.stop_reason == "max_tokens":
            reply = _trim_to_sentence(reply)

        saved = await self._send_whole(reply, seq=seq)
        self.consecutive_passes = 0
        if saved:
            self.spawn(self._joint_post_turn())

    async def _joint_regenerate(self, correction: str) -> Optional[str]:
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(
                db, session, correction=correction, connected_ids=manager.connected_user_ids(self.session_id),
            )
        try:
            result = await complete_text(
                purpose="joint_reply", system=request.system, messages=request.messages,
                max_tokens=JOINT_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
                timeout=REPLY_TIMEOUT_S, max_retries=REPLY_RETRIES,
            )
        except LLMError:
            return None
        _log_call(self.session_id, result)
        passed, reply = _strip_pass(result.text)
        return None if passed else reply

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
                f"Recent conversation (counselor = AI):\n{transcript.plain_transcript(lines, limit=14)}"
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
        try:
            with SessionLocal() as db:
                service = CheckInService(db)
                for raw in (payload.get("task_proposals") or [])[:2]:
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
                    _, text = _strip_pass(result.text)
                    if text:
                        await self._send_whole(text, seq=seq, metadata={"kind": "opener"})
            except LLMError:
                logger.warning("opener_failed session=%s", self.session_id)
            except Exception:  # noqa: BLE001
                logger.exception("opener_crashed session=%s", self.session_id)
            finally:
                self.visible = False
                self._release_reservation()
                await self._typing(False)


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

    if runtime.session_type == "private" and session_active:
        followup = _read_safety_state(user_id).get("followup")
        if followup:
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
    if runtime and not manager.connected_user_ids(session_id) and not runtime.busy:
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
    runtime.schedule_turn()


async def handle_typing(session_id: str, user_id: str, is_typing: bool, user_name: Optional[str] = None) -> None:
    runtime = get_runtime(session_id)
    runtime.set_typing(user_id, is_typing)
    await manager.broadcast_typing(session_id, user_id, is_typing, user_name)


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
