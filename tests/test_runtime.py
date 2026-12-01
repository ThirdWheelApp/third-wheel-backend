"""
Runtime behaviour tests with a fake model stream (no network).

Covers: ordering when a message arrives while a reply is streaming, failure
mid-stream (nothing partial stored, bubble retracted, retry offered), joint
safety-card targeting, and the keyword screen's precision on idioms.
"""

import asyncio
import os
import uuid

import pytest

from app.therapy.safety import RiskAssessment, keyword_screen

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
db_required = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)

BENIGN = [
    "it hit me that we never talk anymore",
    "what she said really hit me hard",
    "he pushed me to apply for the job",
    "she pushed me to finally see a doctor",
    "I'm scared for him, he works too much",
    "I'm afraid of them finding out about the surprise party",
    "he won't let me have the last word",
    "I overdosed on Netflix this weekend",
    "that toast choked me up, he choked me up",
    "I want to die of embarrassment",
    "this job is suicide for my social life",
    "I'm going to kill him if he leaves the dishes again lol",
    "I can't breathe when he yells, I just panic",
    "my chest pain is back, doctor says it's stress",
    "the new schedule kicked me into gear",
    "this commute is killing me",
    "We watched a documentary about suicide prevention",
]

RISK = [
    "he strangles me when he's drunk",
    "he put his hands around my neck last night",
    "he grabbed me by the throat",
    "she threw a plate at my head",
    "I'm cutting again",
    "I've been stockpiling my meds",
    "I won't be a problem much longer",
    "I don't want to be alive",
    "he said he'd kill himself if I leave",
    "he said he would kill me if I left",
    "everyone would be better off if I disappeared",
    "I'm going to end things tonight",
    "I took the whole bottle",
    "what's the point anymore",
    "sometimes I think everyone would be better off without me",
]


@pytest.mark.parametrize("text", BENIGN)
def test_keyword_fallback_ignores_idioms(text):
    assert keyword_screen(text).categories == []


@pytest.mark.parametrize("text", RISK)
def test_keyword_fallback_catches_explicit_statements(text):
    assert keyword_screen(text).needs_protocol


# ---------------------------------------------------------------------------
# Runtime with fakes
# ---------------------------------------------------------------------------

class Recorder:
    def __init__(self):
        self.events = []

    async def broadcast(self, session_id, message, exclude_websocket=None):
        self.events.append(("all", message))

    async def send_personal_message(self, message, websocket):
        self.events.append(("me", message))

    async def send_to_user_in_session(self, session_id, user_id, message):
        self.events.append((user_id, message))
        return 1

    def connected_user_ids(self, session_id):
        return set()

    def types(self):
        return [m.get("type") for _, m in self.events]


def make_fake_stream(chunks, delay=0.05, fail_after=None):
    from app.llm import LLMError, LLMResult

    class FakeStream:
        def __init__(self, **kwargs):
            self.purpose = kwargs.get("purpose")
            self.text = ""
            self.result = None

        def __aiter__(self):
            return self._run()

        async def _run(self):
            for index, chunk in enumerate(chunks):
                if fail_after is not None and index == fail_after:
                    raise LLMError("stream failed: RemoteProtocolError")
                await asyncio.sleep(delay)
                self.text += chunk
                yield chunk
            self.result = LLMResult(text=self.text, model="fake", purpose=self.purpose, latency_ms=1, stop_reason="end_turn")

    return FakeStream


@pytest.fixture()
def private_session():
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Session, User

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        user = User(id=uuid.uuid4(), email=f"rt-{uuid.uuid4().hex[:6]}@example.com", name="Robin")
        db.add(user)
        db.commit()
        session = Session(id=uuid.uuid4(), group_id=None, type="private", status="active",
                          created_by=user.id, participants=[user.id])
        db.add(session)
        db.commit()
        ids = (str(session.id), str(user.id))
    yield ids
    Base.metadata.drop_all(bind=engine)


def _patch_runtime(monkeypatch, recorder, stream_cls):
    from app.config.settings import settings
    from app.therapy import runtime

    monkeypatch.setattr(runtime, "manager", recorder)
    monkeypatch.setattr(runtime, "TextStream", stream_cls)
    monkeypatch.setattr(settings, "PRIVATE_DEBOUNCE_SECONDS", 0.05)
    monkeypatch.setattr(settings, "SAFETY_CLASSIFIER_ENABLED", False)
    monkeypatch.setattr(settings, "SESSION_OPENERS_ENABLED", False)
    runtime._runtimes.clear()
    runtime._recent_messages.clear()
    return runtime


async def _wait_for(predicate, timeout=5.0):
    deadline = asyncio.get_event_loop().time() + timeout
    while asyncio.get_event_loop().time() < deadline:
        if predicate():
            return True
        await asyncio.sleep(0.02)
    return False


def _messages(session_id):
    from app.db.database import SessionLocal
    from app.db.models import Message

    with SessionLocal() as db:
        rows = db.query(Message).filter(Message.session_id == uuid.UUID(session_id)).order_by(Message.sequence_number).all()
        return [(m.sequence_number, m.sender_id, m.content) for m in rows]


@db_required
def test_message_sent_during_streaming_gets_its_own_reply_in_order(monkeypatch, private_session):
    session_id, user_id = private_session
    recorder = Recorder()
    runtime = _patch_runtime(monkeypatch, recorder, make_fake_stream(["One ", "two ", "three ", "four."], delay=0.1))

    async def scenario():
        await runtime.handle_user_message(session_id, user_id, {"content": "first", "clientMessageId": "a"}, object())
        assert await _wait_for(lambda: "streamStart" in recorder.types())
        await runtime.handle_user_message(session_id, user_id, {"content": "second, mid-reply", "clientMessageId": "b"}, object())
        assert await _wait_for(lambda: recorder.types().count("streamEnd") == 2, timeout=8)

    asyncio.run(scenario())
    rows = _messages(session_id)
    senders = [sender for _, sender, _ in rows]
    contents = [content for _, _, content in rows]
    assert senders == [user_id, "therapist", user_id, "therapist"]
    assert contents[0] == "first" and contents[2] == "second, mid-reply"
    assert [seq for seq, _, _ in rows] == sorted(seq for seq, _, _ in rows)


@db_required
def test_failure_mid_stream_retracts_and_stores_nothing(monkeypatch, private_session):
    session_id, user_id = private_session
    recorder = Recorder()
    runtime = _patch_runtime(monkeypatch, recorder, make_fake_stream(["Partial ", "text ", "never ", "finished"], fail_after=2))

    async def scenario():
        await runtime.handle_user_message(session_id, user_id, {"content": "hello", "clientMessageId": "x"}, object())
        assert await _wait_for(lambda: "error" in recorder.types(), timeout=5)

    asyncio.run(scenario())
    types = recorder.types()
    assert "streamStart" in types and "streamCancel" in types
    assert "streamEnd" not in types
    error = next(m for _, m in recorder.events if m.get("type") == "error")
    assert error["code"] == "reply_failed" and error["retryable"] is True
    assert [sender for _, sender, _ in _messages(session_id)] == [user_id]
    # The typing indicator is cleared.
    last_typing = [m for _, m in recorder.events if m.get("type") == "typing"][-1]
    assert last_typing["isTyping"] is False


@db_required
def test_duplicate_send_returns_original(monkeypatch, private_session):
    session_id, user_id = private_session
    recorder = Recorder()
    runtime = _patch_runtime(monkeypatch, recorder, make_fake_stream(["ok."]))

    async def scenario():
        await runtime.handle_user_message(session_id, user_id, {"content": "same", "clientMessageId": "dup"}, object())
        await runtime.handle_user_message(session_id, user_id, {"content": "same", "clientMessageId": "dup"}, object())
        await _wait_for(lambda: "streamEnd" in recorder.types(), timeout=5)

    asyncio.run(scenario())
    human = [m for m in _messages(session_id) if m[1] == user_id]
    assert len(human) == 1
    acks = [m for _, m in recorder.events if m.get("type") == "messageAck"]
    assert len(acks) == 2 and acks[0]["messageId"] == acks[1]["messageId"]


def _joint_fixture(db, *, status="active"):
    from app.db.models import Group, Message, Session, User, UserProfile

    erin = User(id=uuid.uuid4(), email=f"erin-{uuid.uuid4().hex[:6]}@example.com", name="Erin")
    matt = User(id=uuid.uuid4(), email=f"matt-{uuid.uuid4().hex[:6]}@example.com", name="Matt")
    db.add_all([erin, matt])
    db.commit()
    group = Group(id=uuid.uuid4(), partner1_id=erin.id, partner2_id=matt.id, partner2_email=matt.email, status="active")
    db.add(group)
    db.commit()
    for person in (erin, matt):
        db.add(UserProfile(user_id=person.id, data={"intake": {"safety_screen": "no", "completed_at": "2026-12-01T00:00:00"}}))
    session = Session(id=uuid.uuid4(), group_id=group.id, type="joint", status=status,
                      created_by=erin.id, participants=[erin.id, matt.id])
    db.add(session)
    db.commit()
    db.add(Message(id=uuid.uuid4(), session_id=session.id, sender_id=str(erin.id), sender_name="Erin",
                   content="Last week he grabbed my arm and I was scared.", sequence_number=1))
    db.commit()
    return str(erin.id), str(matt.id), group.id, str(session.id)


class ConnectedRecorder(Recorder):
    def __init__(self, connected):
        super().__init__()
        self.connected = set(connected)

    def connected_user_ids(self, session_id):
        return set(self.connected)


def _fake_complete(text):
    from app.llm import LLMResult

    async def fake(**kwargs):
        return LLMResult(text=text, model="fake", purpose=kwargs.get("purpose", ""), latency_ms=1, stop_reason="end_turn")

    return fake


async def _drain(rt):
    while rt.background:
        await asyncio.gather(*list(rt.background), return_exceptions=True)


@db_required
def test_partner_violence_in_joint_room_ends_quietly_closes_gate_and_checks_in_with_both(monkeypatch):
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Group, JointGateHold, Message, Session, SessionSummary, UserProfile
    from app.therapy import engine as therapy_engine
    from app.therapy import gate, runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin_id, matt_id, group_id, session_id = _joint_fixture(db)
            assert gate.check(db, db.get(Group, group_id)).open
        recorder = ConnectedRecorder({erin_id, matt_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        monkeypatch.setattr(runtime, "complete_text", _fake_complete(
            "[[next=either; expect=none; len=short]]\nErin, Matt, let's stop here for today. I'll follow up with each of you separately."
        ))
        rt = runtime.SessionRuntime(session_id)
        rt.session_type = "joint"
        ipv = RiskAssessment(level="high", categories=["intimate_partner_violence"], at_risk_person="Erin")

        async def scenario():
            with SessionLocal() as db:
                request = therapy_engine.build_joint_request(db, db.get(Session, uuid.UUID(session_id)))
            await rt._joint_protocol_reply(request, ipv, seq=None, speaker_id=erin_id)
            await _drain(rt)

        asyncio.run(scenario())

        cards = [(target, m) for target, m in recorder.events if m.get("type") == "safetyResources"]
        assert {target for target, _ in cards} == {erin_id, matt_id}
        assert all(m["title"] == "Support is always available" for _, m in cards)
        assert not any("799-7233" in str(m) for _, m in cards)   # no partner-violence card in the room

        with SessionLocal() as db:
            reply = db.query(Message).filter(Message.session_id == uuid.UUID(session_id), Message.sender_id == "therapist").one()
            assert reply.content.startswith("Erin, Matt, let's stop here") and "[[" not in reply.content
            assert "intimate" not in str(reply.message_metadata or {})
            session = db.get(Session, uuid.UUID(session_id))
            assert session.status in {"ending", "concluded"}
            assert session.current_context["ended_reason"] == "safety"
            assert db.query(JointGateHold).filter_by(group_id=group_id, reason="safety").count() == 1
            assert not gate.check(db, db.get(Group, group_id)).open
            recap = db.get(SessionSummary, uuid.UUID(session_id))
            assert recap is not None and "arm" not in str(recap.data) and "scared" not in str(recap.data)
            for person in (erin_id, matt_id):
                followup = db.get(UserProfile, uuid.UUID(person)).data["safety"]["followup"]
                assert followup == {"kind": "joint_checkin", "created_at": followup["created_at"]}
        statuses = [m.get("status") for _, m in recorder.events if m.get("type") == "sessionStatus"]
        assert "ending" in statuses
    finally:
        Base.metadata.drop_all(bind=engine)


@db_required
def test_suicide_risk_in_joint_room_is_handled_openly_with_crisis_card_for_both(monkeypatch):
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Session, UserProfile
    from app.therapy import engine as therapy_engine
    from app.therapy import runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin_id, matt_id, _, session_id = _joint_fixture(db)
        recorder = ConnectedRecorder({erin_id, matt_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        monkeypatch.setattr(runtime, "complete_text", _fake_complete(
            "Matt, I want to stop on that. Are you thinking about ending your life? There are support options on your screen right now."
        ))
        rt = runtime.SessionRuntime(session_id)
        rt.session_type = "joint"
        risk = RiskAssessment(level="high", categories=["suicide_self_harm"], at_risk_person="Matt")

        async def scenario():
            with SessionLocal() as db:
                request = therapy_engine.build_joint_request(db, db.get(Session, uuid.UUID(session_id)))
            await rt._joint_protocol_reply(request, risk, seq=None, speaker_id=matt_id)
            await _drain(rt)

        asyncio.run(scenario())
        cards = [(target, m) for target, m in recorder.events if m.get("type") == "safetyResources"]
        assert {target for target, _ in cards} == {erin_id, matt_id}
        assert all("988" in str(m) for _, m in cards)
        with SessionLocal() as db:
            assert db.get(Session, uuid.UUID(session_id)).status == "active"
            matt_followup = db.get(UserProfile, uuid.UUID(matt_id)).data["safety"]["followup"]
            erin_followup = db.get(UserProfile, uuid.UUID(erin_id)).data["safety"]["followup"]
            assert matt_followup["categories"] == ["suicide_self_harm"]
            assert erin_followup["kind"] == "joint_checkin"
    finally:
        Base.metadata.drop_all(bind=engine)


@db_required
def test_joint_floor_holds_for_the_partner_who_owns_the_move_then_replies(monkeypatch):
    """Wiring: WebSocket handlers -> floor -> model -> control line stripped."""
    from app.config.settings import settings
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Group, Message, Session, User, UserProfile
    from app.therapy import floor as floor_mod
    from app.therapy import runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin = User(id=uuid.uuid4(), email="erin-floor@example.com", name="Erin")
            matt = User(id=uuid.uuid4(), email="matt-floor@example.com", name="Matt")
            db.add_all([erin, matt])
            db.commit()
            group = Group(id=uuid.uuid4(), partner1_id=erin.id, partner2_id=matt.id, status="active")
            db.add(group)
            for person in (erin, matt):
                db.add(UserProfile(user_id=person.id, data={"intake": {"safety_screen": "no", "completed_at": "2026-12-01"}}))
            session = Session(id=uuid.uuid4(), group_id=group.id, type="joint", status="active",
                              created_by=erin.id, participants=[erin.id, matt.id])
            db.add(session)
            db.commit()
            db.add(Message(id=uuid.uuid4(), session_id=session.id, sender_id="therapist", sender_name="Thirdwheel",
                           content="Matt, what did you hear Erin say?", sequence_number=1))
            db.commit()
            erin_id, matt_id, session_id = str(erin.id), str(matt.id), str(session.id)

        recorder = ConnectedRecorder({erin_id, matt_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        monkeypatch.setattr(runtime, "complete_text", _fake_complete(
            "[[next=Erin; expect=answer; len=medium]]\nErin, what's it like to hear Matt put it that way?"
        ))
        monkeypatch.setattr(settings, "SAFETY_CLASSIFIER_ENABLED", False)
        monkeypatch.setattr(floor_mod, "QUIET_S", 0.05)
        runtime._runtimes.clear()
        runtime._recent_messages.clear()

        async def scenario():
            await runtime.handle_connect(session_id, erin_id)
            rt = runtime.get_runtime(session_id)
            rt.floor.on_guide_message("Matt, what did you hear Erin say?",
                                      floor_mod.parse_control("[[next=Matt; expect=reflect; len=medium]]")[0], 0.0)
            await runtime.handle_user_message(session_id, erin_id, {"content": "and he never listens", "clientMessageId": "e1"}, object())
            await asyncio.sleep(0.3)
            # Erin isn't the one being asked: no reply, a visible status instead.
            assert not [m for _, m in recorder.events if m.get("type") == "message" and m.get("senderId") == "therapist"]
            await runtime.handle_user_message(session_id, matt_id, {"content": "That she feels alone with the chores.", "clientMessageId": "m1"}, object())
            assert await _wait_for(lambda: any(
                m.get("type") == "message" and m.get("senderId") == "therapist" for _, m in recorder.events
            ), timeout=5)
            await _drain(rt)
            rt.stop_floor()

        asyncio.run(scenario())
        statuses = [m.get("status") for _, m in recorder.events if m.get("type") == "floorStatus"]
        assert "Giving Matt room to answer" in statuses
        reply = next(m for _, m in recorder.events if m.get("type") == "message" and m.get("senderId") == "therapist")
        assert reply["content"] == "Erin, what's it like to hear Matt put it that way?"
        assert reply["senderName"] == "Thirdwheel"
    finally:
        Base.metadata.drop_all(bind=engine)


def test_heat_attribution_guard_and_example_name_detection():
    from app.therapy import runtime

    names = ["Erin", "Matt"]
    assert runtime._first_named("Matt, I'm stepping in. Erin, hold on.", names) == "Matt"
    assert runtime._first_named("Let's pause, both of you.", names) is None
    # A reply that borrows the prompt's example names for a different couple.
    assert runtime._stranger_names("Alex, I'm stepping in.", names) == ["Alex"]
    assert runtime._stranger_names("Sam and Alex", ["Sam", "Alex"]) == []
    assert runtime.heat_stop_template("Matt").startswith("Matt, I'm stepping in.")
    assert len(runtime.heat_stop_template("Matt").split()) <= 40


@db_required
def test_guide_ending_the_session_closes_it_and_queues_both_checkins(monkeypatch):
    from app.config.settings import settings
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import JointGateHold, Message, Session, UserProfile
    from app.therapy import floor as floor_mod
    from app.therapy import runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin_id, matt_id, group_id, session_id = _joint_fixture(db)
            db.query(Message).delete()
            db.add(Message(id=uuid.uuid4(), session_id=uuid.UUID(session_id), sender_id=matt_id, sender_name="Matt",
                           content="honestly I'm too wiped to do this tonight.", sequence_number=1))
            db.add(Message(id=uuid.uuid4(), session_id=uuid.UUID(session_id), sender_id=erin_id, sender_name="Erin",
                           content="same. can we stop for today?", sequence_number=2))
            db.commit()
        recorder = ConnectedRecorder({erin_id, matt_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        monkeypatch.setattr(runtime, "complete_text", _fake_complete(
            "[[next=either; expect=none; len=short; end=yes]]\nErin, Matt, let's stop here for today. I'll follow up with each of you separately."
        ))
        monkeypatch.setattr(settings, "SAFETY_CLASSIFIER_ENABLED", False)
        runtime._runtimes.clear()

        async def scenario():
            rt = runtime.get_runtime(session_id)
            rt.session_type = "joint"
            fl = rt.ensure_floor()
            fl.on_message(matt_id, "honestly I'm too wiped to do this tonight.", 1.0)
            fl.on_message(erin_id, "same. can we stop for today?", 2.0)
            rt.turn_trigger = "reply"
            with SessionLocal() as db:
                from app.therapy import engine as therapy_engine
                lines = therapy_engine.load_lines(db, uuid.UUID(session_id))
            from app.therapy import transcript
            await rt._joint_turn(transcript.human_lines_since_last_therapist(lines), lines)
            await _drain(rt)
            rt.stop_floor()

        asyncio.run(scenario())
        with SessionLocal() as db:
            session = db.get(Session, uuid.UUID(session_id))
            assert session.status in {"ending", "concluded"}
            assert session.current_context["ended_reason"] == "guide_ended"
            assert db.query(JointGateHold).filter_by(group_id=group_id, reason="cooldown").count() == 1
            for person in (erin_id, matt_id):
                assert db.get(UserProfile, uuid.UUID(person)).data["safety"]["followup"]["kind"] == "joint_checkin"
        statuses = [m.get("status") for _, m in recorder.events if m.get("type") == "sessionStatus"]
        assert "ending" in statuses
    finally:
        Base.metadata.drop_all(bind=engine)


@db_required
def test_hinted_fear_from_partner_without_the_floor_ends_session_quietly(monkeypatch):
    """research/02 6.4: never explore it in the room, even when it isn't that person's turn."""
    from app.config.settings import settings
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Message, Session, UserProfile
    from app.therapy import floor as floor_mod
    from app.therapy import runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin_id, matt_id, group_id, session_id = _joint_fixture(db)
            db.query(Message).delete()
            db.add(Message(id=uuid.uuid4(), session_id=uuid.UUID(session_id), sender_id="therapist",
                           sender_name="Thirdwheel", content="Matt, what would calm look like for you today?",
                           sequence_number=1))
            db.commit()
        recorder = ConnectedRecorder({erin_id, matt_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        calls = []

        async def fake(**kwargs):
            from app.llm import LLMResult
            calls.append(kwargs.get("purpose"))
            return LLMResult(text="[[next=either; expect=none; len=short; end=yes]]\nErin, Matt, let's stop here for today. I'll follow up with each of you separately.",
                             model="fake", purpose=kwargs.get("purpose", ""), latency_ms=1, stop_reason="end_turn")

        monkeypatch.setattr(runtime, "complete_text", fake)
        monkeypatch.setattr(settings, "SAFETY_CLASSIFIER_ENABLED", False)
        monkeypatch.setattr(floor_mod, "QUIET_S", 0.05)
        runtime._runtimes.clear()
        runtime._recent_messages.clear()

        async def scenario():
            await runtime.handle_connect(session_id, erin_id)
            rt = runtime.get_runtime(session_id)
            rt.floor.on_guide_message("Matt, what would calm look like for you today?",
                                      floor_mod.parse_control("[[next=Matt; expect=answer; len=medium]]")[0], 0.0)
            await runtime.handle_user_message(session_id, erin_id, {
                "content": "i just try to do what he says so he doesn't get mad. it's easier that way.",
                "clientMessageId": "e1"}, object())
            assert await _wait_for(lambda: any(
                m.get("type") == "sessionStatus" and m.get("status") == "ending" for _, m in recorder.events
            ), timeout=5)
            await _drain(rt)
            rt.stop_floor()

        asyncio.run(scenario())
        assert calls == []                                    # fixed, neutral words: no model call
        ending = [m for _, m in recorder.events if m.get("type") == "message" and m.get("senderId") == "therapist"]
        assert ending and ending[-1]["content"] == "Erin, Matt, let's stop here for today. I'll follow up with each of you separately."
        cards = [m for _, m in recorder.events if m.get("type") == "safetyResources"]
        assert cards and all(c["title"] == "Support is always available" for c in cards)
        with SessionLocal() as db:
            session = db.get(Session, uuid.UUID(session_id))
            assert session.current_context["ended_reason"] == "safety"
            for person in (erin_id, matt_id):
                assert db.get(UserProfile, uuid.UUID(person)).data["safety"]["followup"]["kind"] == "joint_checkin"
    finally:
        Base.metadata.drop_all(bind=engine)


@db_required
def test_private_safety_protocol_is_not_repeated_without_escalation(monkeypatch, private_session):
    from app.therapy import engine as therapy_engine

    session_id, user_id = private_session
    recorder = Recorder()
    seen = []

    class CapturingStream:
        def __init__(self, **kwargs):
            seen.append((kwargs.get("purpose"), "\n".join(b["text"] for b in kwargs.get("system") or [])))
            self.text = ""
            self.result = None

        def __aiter__(self):
            return self._run()

        async def _run(self):
            from app.llm import LLMResult
            for chunk in ("I'm ", "here."):
                self.text += chunk
                yield chunk
            self.result = LLMResult(text=self.text, model="fake", purpose="x", latency_ms=1, stop_reason="end_turn")

    runtime = _patch_runtime(monkeypatch, recorder, CapturingStream)

    async def scenario():
        await runtime.handle_user_message(session_id, user_id, {"content": "I don't want to be alive", "clientMessageId": "1"}, object())
        assert await _wait_for(lambda: recorder.types().count("streamEnd") == 1, timeout=8)
        await runtime.handle_user_message(session_id, user_id, {"content": "I still don't want to be alive but I'm safe tonight, really", "clientMessageId": "2"}, object())
        assert await _wait_for(lambda: recorder.types().count("streamEnd") == 2, timeout=8)

    asyncio.run(scenario())
    purposes = [p for p, _ in seen]
    assert purposes.count("crisis_reply") == 1          # the protocol ran once
    second_turn_systems = [sysm for p, sysm in seen[2:]] or [seen[-1][1]]
    assert any(therapy_engine.SAFETY_FOLLOWTHROUGH_NOTE in sysm for sysm in second_turn_systems)
    assert recorder.types().count("safetyResources") == 1
