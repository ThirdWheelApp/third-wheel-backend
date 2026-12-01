"""
Live conversation runtime.

One ``SessionRuntime`` per open chat session coordinates everything that used
to happen inside a single blocking request handler:

- Persisting messages with gap-free ordering (per-session lock).
- Turn-taking: a short debounce so bursts of messages get one reply, waiting
  while someone is typing (longer in joint sessions so the counselor doesn't
  talk over the couple), with a hard cap so nobody waits forever.
- Safety: the risk classifier runs in parallel with generation. Private
  replies are held back (not shown) until the classifier answers; if risk is
  found, the draft is discarded and a safety-protocol reply is generated, and
  crisis resources are sent only to the person who may be at risk.
- Streaming private replies token by token; joint replies arrive whole, like
  a message in a group chat.
- Joint privacy check and one corrective regeneration when needed.
- Openers: a welcome/continuity message when a session opens empty.
- Background post-turn analysis for task proposals in joint sessions.

State is in-process (the service runs one worker). Conversation history and
all durable state live in Postgres, so a restart loses nothing but in-flight
turns; clients can resend via the retry action.
"""

from __future__ import annotations

import asyncio
import time
import uuid
from datetime import datetime
from typing import Any, AsyncIterator, Dict, List, Optional, Set

from sqlalchemy import func

from app.config.settings import settings
from app.db.database import SessionLocal
from app.db.models import LLMCall, Message, SafetyEvent, Session as SessionModel, User, UserProfile
from app.llm import LLMError, LLMResult, TextStream, complete_json, complete_text
from app.services.privacy_boundary_service import joint_reply_violations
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
PRIVATE_MAX_TOKENS = 3000
JOINT_MAX_TOKENS = 3000
OPENER_MAX_TOKENS = 2000

REPLY_FAILED_TEXT = "I couldn't respond just now. Your message is saved; tap retry and I'll pick it up."

# Shown to both partners if every model call fails while a safety concern is
# flagged in a joint session. Deliberately names no person and no category.
JOINT_SAFETY_FALLBACK_MESSAGE = (
    "I want to pause our conversation here. What matters most right now is that everyone is safe. "
    "I've shared some support options with each of you privately. If anyone is in immediate danger, "
    "please call 911. We can pick this up another time, and individual sessions are always available."
)


# ---------------------------------------------------------------------------
# Small helpers
# ---------------------------------------------------------------------------

def _uuid(value: Any) -> uuid.UUID:
    return value if isinstance(value, uuid.UUID) else uuid.UUID(str(value))


def _next_sequence(db, session_uuid: uuid.UUID) -> int:
    current = db.query(func.max(Message.sequence_number)).filter(Message.session_id == session_uuid).scalar()
    return (current or 0) + 1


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
            self.error = exc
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
        self.session_type: Optional[str] = None
        self.background: Set[asyncio.Task] = set()
        self.late_risk_tasks: Set[asyncio.Task] = set()

    # -- task bookkeeping ---------------------------------------------------

    def spawn(self, coro) -> asyncio.Task:
        task = asyncio.create_task(coro)
        self.background.add(task)
        task.add_done_callback(self.background.discard)
        return task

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

    # -- persistence --------------------------------------------------------

    async def persist_user_message(self, user_id: str, content: str) -> tuple[Optional[Dict[str, Any]], Optional[str]]:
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
                user = db.get(User, _uuid(user_id))
                message = Message(
                    id=uuid.uuid4(),
                    session_id=session.id,
                    sender_id=str(user_id),
                    sender_name=user.name if user else "User",
                    content=content,
                    sequence_number=_next_sequence(db, session.id),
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
                    sequence_number=_next_sequence(db, session.id),
                    message_metadata=metadata or None,
                    timestamp=datetime.utcnow(),
                )
                db.add(message)
                db.commit()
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
                await self._typing(False)
                raise
            except Exception:  # noqa: BLE001
                logger.exception("turn_failed session=%s", self.session_id)
                await self._send_reply_error()
            finally:
                self.visible = False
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

    async def _assess(self, pending: List[transcript.ChatLine], lines: List[transcript.ChatLine]) -> asyncio.Task:
        return asyncio.create_task(
            assess_risk(
                transcript_text=transcript.plain_transcript(lines[:-len(pending)] if pending else lines, limit=12),
                latest_text=transcript.format_lines(pending),
            )
        )

    async def _await_risk(
        self,
        risk_task: asyncio.Task,
        pending: List[transcript.ChatLine],
        on_late: Optional[str] = None,
    ) -> RiskAssessment:
        try:
            return await asyncio.wait_for(asyncio.shield(risk_task), timeout=settings.SAFETY_HOLD_TIMEOUT_SECONDS)
        except asyncio.TimeoutError:
            fallback = keyword_screen(transcript.format_lines(pending))
            if fallback.categories and fallback.rank < RISK_LEVELS.index("high"):
                fallback.level = "high"
            if on_late and not fallback.categories:
                # Let the classifier finish in the background; the reply goes
                # out now and a safety check-in follows if needed.
                self.late_risk_tasks.add(risk_task)
                risk_task.add_done_callback(self.late_risk_tasks.discard)
                self.spawn(self._late_risk_followup(risk_task, on_late))
            else:
                risk_task.cancel()
            return fallback

    async def _late_risk_followup(self, risk_task: asyncio.Task, user_id: str) -> None:
        """
        The classifier finished after a private reply was already shown. If it
        found risk, show resources and add a gentle, direct safety check-in.
        """
        try:
            risk = await risk_task
        except Exception:  # noqa: BLE001
            return
        if not risk.needs_protocol:
            return
        async with self.turn_lock:
            await self._private_protocol_reply(user_id, risk, nudge=engine.LATE_SAFETY_NUDGE)
            await self._typing(False)

    async def _record_safety(self, user_id: Optional[str], risk: RiskAssessment) -> None:
        # Level only: categories live in the safety_events table, not in logs.
        logger.warning("safety_flag session=%s level=%s source=%s", self.session_id, risk.level, risk.source)
        try:
            with SessionLocal() as db:
                user_uuid = _uuid(user_id) if user_id else None
                db.add(SafetyEvent(
                    id=uuid.uuid4(),
                    session_id=_uuid(self.session_id),
                    user_id=user_uuid,
                    level=risk.level,
                    categories=list(risk.categories),
                    source=risk.source,
                    created_at=datetime.utcnow(),
                ))
                if user_uuid:
                    profile = db.get(UserProfile, user_uuid)
                    if profile is None:
                        profile = UserProfile(user_id=user_uuid, data={})
                        db.add(profile)
                    data = dict(profile.data or {})
                    safety = dict(data.get("safety") or {})
                    note = f"{datetime.utcnow():%Y-%m-%d}: safety screen flagged {', '.join(risk.categories) or 'distress'} ({risk.level})"
                    notes = [n for n in (safety.get("notes") or []) if n != note][-4:]
                    safety["notes"] = notes + [note]
                    data["safety"] = safety
                    profile.data = data
                db.commit()
        except Exception:  # noqa: BLE001
            logger.warning("safety_event_persist_failed session=%s", self.session_id)

    async def _emit_stream(
        self,
        chunks: AsyncIterator[str],
        *,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Optional[Dict[str, Any]]:
        """Stream a therapist reply to the session, then persist it."""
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
            if not text.strip():
                if started:
                    await manager.broadcast(self.session_id, {"type": "streamCancel", "messageId": str(message_id)})
                raise
            logger.warning("stream_interrupted session=%s keeping_partial=true", self.session_id)

        if not text.strip():
            return None
        saved = await self.persist_therapist_message(text.strip(), message_id=message_id, metadata=metadata)
        if saved:
            await manager.broadcast(self.session_id, {"type": "streamEnd", **saved, "suggestEndSession": False})
        return saved

    async def _send_whole(self, text: str, metadata: Optional[Dict[str, Any]] = None) -> Optional[Dict[str, Any]]:
        saved = await self.persist_therapist_message(text.strip(), metadata=metadata)
        if saved:
            self.visible = True
            await manager.broadcast(self.session_id, {"type": "message", **saved, "suggestEndSession": False})
        return saved

    async def _crisis_fallback(self, user_id: Optional[str], risk: RiskAssessment, *, private: bool) -> None:
        """Used only when every model call failed while risk was flagged."""
        await self._record_safety(user_id, risk)
        card = resource_card(risk) if (user_id and risk.shows_resources) else None
        if card:
            await manager.send_to_user_in_session(self.session_id, user_id, {"type": "safetyResources", **card})
        if private:
            metadata = {"safety": risk.as_dict(), "fallback": True, **({"resources": card} if card else {})}
            await self._send_whole(CRISIS_FALLBACK_MESSAGE, metadata=metadata)
        else:
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(self.session_id))
                others = [str(p) for p in (session.participants if session else []) if str(p) != user_id]
            for other in others:
                await manager.send_to_user_in_session(
                    self.session_id, other, {"type": "safetyResources", **generic_support_card()}
                )
            await self._send_whole(JOINT_SAFETY_FALLBACK_MESSAGE)

    # -- private ------------------------------------------------------------

    async def _private_turn(self, pending: List[transcript.ChatLine], lines: List[transcript.ChatLine]) -> None:
        user_id = pending[-1].sender_id
        await self._typing(True)
        risk_task = await self._assess(pending, lines)

        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_private_request(db, session, user_id)
        draft_stream = TextStream(
            purpose=request.purpose, system=request.system, messages=request.messages,
            max_tokens=PRIVATE_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
        )
        held = HeldStream(draft_stream)
        try:
            risk = await self._await_risk(risk_task, pending, on_late=user_id)
            if risk.needs_protocol:
                held.cancel()
                await self._private_protocol_reply(user_id, risk)
                return
            try:
                await self._emit_stream(held.release())
            except LLMError:
                keyword_risk = keyword_screen(transcript.format_lines(pending))
                if keyword_risk.categories:
                    await self._crisis_fallback(user_id, keyword_risk, private=True)
                    return
                raise
            _log_call(self.session_id, draft_stream.result)
        finally:
            held.cancel()
            if not risk_task.done() and risk_task not in self.late_risk_tasks:
                risk_task.cancel()

    async def _private_protocol_reply(
        self,
        user_id: str,
        risk: RiskAssessment,
        nudge: Optional[str] = None,
    ) -> None:
        await self._record_safety(user_id, risk)
        card = resource_card(risk) if risk.shows_resources else None
        if card:
            await manager.send_to_user_in_session(self.session_id, user_id, {"type": "safetyResources", **card})
        await self._typing(True)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_private_request(db, session, user_id, risk=risk, nudge=nudge)
        stream = TextStream(
            purpose="crisis_reply", system=request.system, messages=request.messages,
            max_tokens=PRIVATE_MAX_TOKENS, effort="medium",
        )
        # Private sessions have one participant, so the card can live on the
        # message and re-appear when the conversation is reopened.
        metadata = {"safety": risk.as_dict(), **({"resources": card} if card else {})}
        try:
            await self._emit_stream(stream, metadata=metadata)
            _log_call(self.session_id, stream.result)
        except LLMError:
            await self._send_whole(CRISIS_FALLBACK_MESSAGE, metadata={**metadata, "fallback": True})

    # -- joint --------------------------------------------------------------

    async def _send_joint_resources(
        self,
        request: engine.ReplyRequest,
        at_risk_id: Optional[str],
        risk: RiskAssessment,
    ) -> None:
        """Specific card to the person at risk, a neutral card to everyone else."""
        partner_ids = [str(p["id"]) for p in (request.joint_context.partners if request.joint_context else [])]
        for partner_id in partner_ids:
            if partner_id == at_risk_id:
                card = resource_card(risk) if risk.shows_resources else generic_support_card()
            else:
                card = generic_support_card()
            await manager.send_to_user_in_session(self.session_id, partner_id, {"type": "safetyResources", **card})

    def _resolve_partner(self, request: engine.ReplyRequest, name: str) -> Optional[str]:
        if not name or not request.joint_context:
            return None
        lowered = name.strip().lower()
        for partner in request.joint_context.partners:
            if partner["name"].strip().lower() == lowered:
                return str(partner["id"])
        return None

    async def _joint_turn(self, pending: List[transcript.ChatLine], lines: List[transcript.ChatLine]) -> None:
        await self._typing(True)
        risk_task = await self._assess(pending, lines)
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(db, session)
        draft_task = asyncio.create_task(complete_text(
            purpose=request.purpose, system=request.system, messages=request.messages,
            max_tokens=JOINT_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
        ))
        try:
            risk = await self._await_risk(risk_task, pending)
            discloser = pending[-1].sender_id
            if risk.needs_protocol:
                draft_task.cancel()
                at_risk_id = self._resolve_partner(request, risk.at_risk_person) or discloser
                await self._record_safety(at_risk_id, risk)
                await self._send_joint_resources(request, at_risk_id, risk)
                with SessionLocal() as db:
                    session = db.get(SessionModel, _uuid(self.session_id))
                    request = engine.build_joint_request(db, session, risk=risk, include_guidance=False)
                # Joint message metadata is visible to both partners, so it
                # never carries safety categories (an IPV flag shown to the
                # other partner could put someone in danger).
                try:
                    result = await complete_text(
                        purpose="crisis_reply", system=request.system, messages=request.messages,
                        max_tokens=JOINT_MAX_TOKENS, effort="medium",
                    )
                except LLMError:
                    await self._send_whole(JOINT_SAFETY_FALLBACK_MESSAGE)
                    return
                _log_call(self.session_id, result)
                _, reply = _strip_pass(result.text)
                await self._send_whole(reply or JOINT_SAFETY_FALLBACK_MESSAGE)
                self.consecutive_passes = 0
                return

            try:
                result = await draft_task
            except LLMError:
                fallback = keyword_screen(transcript.format_lines(pending))
                if fallback.categories:
                    await self._crisis_fallback(discloser, fallback, private=False)
                    return
                raise
            _log_call(self.session_id, result)
        finally:
            if not draft_task.done():
                draft_task.cancel()
            if not risk_task.done():
                risk_task.cancel()

        passed, reply = _strip_pass(result.text)
        if passed:
            if self.consecutive_passes < MAX_CONSECUTIVE_PASSES:
                self.consecutive_passes += 1
                logger.info("joint_pass session=%s consecutive=%s", self.session_id, self.consecutive_passes)
                return
            reply = await self._joint_regenerate(
                "The partners have been talking for a while without you. Write a brief reply now; do not pass."
            )
            if not reply:
                return

        joint_text = "\n".join(
            line.content for line in request.lines or [] if line.is_human
        )
        check_topics = bool(request.joint_context and request.joint_context.guidance_text)
        violations = joint_reply_violations(reply, joint_text, check_topics=check_topics)
        if violations:
            # Never log the reason: it can name a sensitive category.
            logger.warning("joint_privacy_correction session=%s count=%s", self.session_id, len(violations))
            corrected = await self._joint_regenerate(engine.JOINT_PRIVACY_CORRECTION, include_guidance=False)
            if corrected and not joint_reply_violations(corrected, joint_text, check_topics=check_topics):
                reply = corrected
            else:
                reply = self._safe_joint_fallback(pending)

        saved = await self._send_whole(reply)
        self.consecutive_passes = 0
        if saved:
            self.spawn(self._joint_post_turn())

    async def _joint_regenerate(self, correction: str, include_guidance: bool = True) -> Optional[str]:
        with SessionLocal() as db:
            session = db.get(SessionModel, _uuid(self.session_id))
            request = engine.build_joint_request(
                db, session, correction=correction, include_guidance=include_guidance
            )
        try:
            result = await complete_text(
                purpose="joint_reply", system=request.system, messages=request.messages,
                max_tokens=JOINT_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
            )
        except LLMError:
            return None
        _log_call(self.session_id, result)
        passed, reply = _strip_pass(result.text)
        return None if passed else reply

    @staticmethod
    def _safe_joint_fallback(pending: List[transcript.ChatLine]) -> str:
        speaker = pending[-1].sender_name or "Thanks"
        return (
            f"{speaker}, thank you for putting that into words. Let's take it one piece at a time. "
            "Could you say a little more about what you most need your partner to understand right now?"
        )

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
            with SessionLocal() as db:
                session = db.get(SessionModel, _uuid(self.session_id))
                if not session or session.status != "active":
                    return
                if db.query(Message.id).filter(Message.session_id == session.id).first() is not None:
                    return
                self.session_type = session.type
                if session.type == "private":
                    request = engine.build_private_request(db, session, user_id, opener=True)
                else:
                    request = engine.build_joint_request(db, session, opener=True)
            await self._typing(True)
            try:
                if self.session_type == "private":
                    stream = TextStream(
                        purpose=request.purpose, system=request.system, messages=request.messages,
                        max_tokens=OPENER_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
                    )
                    await self._emit_stream(stream, metadata={"kind": "opener"})
                    _log_call(self.session_id, stream.result)
                else:
                    result = await complete_text(
                        purpose=request.purpose, system=request.system, messages=request.messages,
                        max_tokens=OPENER_MAX_TOKENS, effort=settings.LLM_THERAPIST_EFFORT,
                    )
                    _log_call(self.session_id, result)
                    _, text = _strip_pass(result.text)
                    if text:
                        await self._send_whole(text, metadata={"kind": "opener"})
            except LLMError:
                logger.warning("opener_failed session=%s", self.session_id)
            except Exception:  # noqa: BLE001
                logger.exception("opener_crashed session=%s", self.session_id)
            finally:
                self.visible = False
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
    _recent_messages[user_id] = window
    return limited


def get_runtime(session_id: str) -> SessionRuntime:
    runtime = _runtimes.get(session_id)
    if runtime is None:
        runtime = SessionRuntime(session_id)
        _runtimes[session_id] = runtime
    return runtime


async def handle_connect(session_id: str, user_id: str) -> None:
    runtime = get_runtime(session_id)
    with SessionLocal() as db:
        session = db.get(SessionModel, _uuid(session_id))
        if not session:
            return
        runtime.session_type = session.type
        if not settings.SESSION_OPENERS_ENABLED or session.status != "active":
            return
        has_messages = db.query(Message.id).filter(Message.session_id == session.id).first() is not None
    if has_messages or runtime.opener_attempted:
        # A previous turn may have failed; make sure unanswered messages get a reply.
        if has_messages:
            await _resume_if_unanswered(runtime)
        return
    runtime.opener_attempted = True
    runtime.spawn(runtime.run_opener(user_id))


async def _resume_if_unanswered(runtime: SessionRuntime) -> None:
    if runtime.turn_task and not runtime.turn_task.done():
        return
    if runtime.scheduler and not runtime.scheduler.done():
        return
    with SessionLocal() as db:
        lines = engine.load_lines(db, _uuid(runtime.session_id))
    if transcript.human_lines_since_last_therapist(lines):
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


async def handle_user_message(session_id: str, user_id: str, data: Dict[str, Any], websocket) -> None:
    content = str(data.get("content") or "").strip()
    client_message_id = data.get("clientMessageId") or data.get("client_message_id")
    if not content:
        return
    if len(content) > MAX_MESSAGE_CHARS:
        content = content[:MAX_MESSAGE_CHARS]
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
    saved, problem = await runtime.persist_user_message(user_id, content)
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
    runtime = get_runtime(session_id)
    with SessionLocal() as db:
        session = db.get(SessionModel, _uuid(session_id))
        if not session or _uuid(user_id) not in (session.participants or []) or session.status != "active":
            return
        runtime.session_type = session.type
    runtime.schedule_turn(immediate=True)
