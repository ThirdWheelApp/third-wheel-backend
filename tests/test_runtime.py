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


@db_required
def test_joint_cards_are_neutral_and_followup_only_for_identified_person(monkeypatch):
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import User, UserProfile
    from app.therapy import engine as therapy_engine
    from app.therapy import memory, runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin = User(id=uuid.uuid4(), email="erin-rt@example.com", name="Erin")
            matt = User(id=uuid.uuid4(), email="matt-rt@example.com", name="Matt")
            db.add_all([erin, matt])
            db.commit()
            erin_id, matt_id = str(erin.id), str(matt.id)

        recorder = Recorder()
        monkeypatch.setattr(runtime, "manager", recorder)
        rt = runtime.SessionRuntime(str(uuid.uuid4()))
        ctx = memory.JointContext(
            group_id=uuid.uuid4(),
            partners=[{"id": erin_id, "name": "Erin"}, {"id": matt_id, "name": "Matt"}],
            relationship=memory.RelationshipInfo(group_id=None),
        )
        request = therapy_engine.ReplyRequest(system=[], messages=[], purpose="joint_reply", joint_context=ctx)
        ipv = RiskAssessment(level="high", categories=["intimate_partner_violence"], at_risk_person="Erin")

        # Unidentified: neutral for both, no follow-up anywhere.
        asyncio.run(rt._send_joint_resources(request, None, ipv))
        cards = [(target, m["title"]) for target, m in recorder.events if m.get("type") == "safetyResources"]
        assert {target for target, _ in cards} == {erin_id, matt_id}
        assert all(title == "Support is always available" for _, title in cards)
        with SessionLocal() as db:
            assert db.get(UserProfile, uuid.UUID(erin_id)) is None

        # Identified: still neutral on screen; specific follow-up waits privately.
        recorder.events.clear()
        rt.card_sent_at.clear()
        asyncio.run(rt._send_joint_resources(request, erin_id, ipv))
        cards = [(target, m["title"]) for target, m in recorder.events if m.get("type") == "safetyResources"]
        assert all(title == "Support is always available" for _, title in cards)
        with SessionLocal() as db:
            erin_profile = db.get(UserProfile, uuid.UUID(erin_id))
            matt_profile = db.get(UserProfile, uuid.UUID(matt_id))
            assert erin_profile.data["safety"]["followup"]["categories"] == ["intimate_partner_violence"]
            assert matt_profile is None
    finally:
        Base.metadata.drop_all(bind=engine)
