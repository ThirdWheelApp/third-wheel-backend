import asyncio
import os
import uuid

import pytest
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker

from app.db.models import (
    Base,
    Group,
    JointGuidanceContext,
    Message,
    RelationshipProfile,
    Session,
    SessionSummary,
    User,
    UserProfile,
)
from app.llm import LLMResult
from app.services.session_service import SessionService
from app.therapy import summaries


TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")


pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL,
    reason="requires TEST_DATABASE_URL pointing at an isolated PostgreSQL database",
)


@pytest.fixture()
def db_session():
    engine = create_engine(TEST_DATABASE_URL)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine)
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()
        Base.metadata.drop_all(bind=engine)
        engine.dispose()


def _fake_json(payload):
    async def fake(**kwargs):
        return payload, LLMResult(text="{}", model="test", purpose=kwargs.get("purpose", ""), latency_ms=1)
    return fake


PRIVATE_PAYLOAD = {
    "title": "Feeling alone at home",
    "summary_for_user": "You talked about feeling alone when Jordan is on the phone at dinner.",
    "takeaways": ["Loneliness sits under the anger"],
    "practices": ["Ask for ten phone-free minutes at dinner"],
    "next_time": "How the dinner request went.",
    "therapist_note": "Pursuer under stress; check on dinner request.",
    "profile": {
        "summary": "Alex wants to feel closer to Jordan.",
        "goals": ["Feel closer"],
        "themes": ["Loneliness"],
        "what_helps": ["Direct reflections"],
        "people": [{"name": "Jordan", "relation": "partner", "note": "often on phone"}],
        "identity_notes": [],
    },
    "joint_guidance": {"applicable": False, "guidance": ""},
}


def _users_and_group(db, *, active=True):
    alex = User(id=uuid.uuid4(), email=f"alex-{uuid.uuid4().hex[:6]}@example.com", name="Alex")
    jordan = User(id=uuid.uuid4(), email=f"jordan-{uuid.uuid4().hex[:6]}@example.com", name="Jordan")
    db.add_all([alex, jordan])
    db.commit()
    group = Group(
        id=uuid.uuid4(),
        partner1_id=alex.id,
        partner2_id=jordan.id if active else None,
        partner2_email=jordan.email,
        status="active" if active else "pending",
    )
    db.add(group)
    db.commit()
    return alex, jordan, group


def _session_with_messages(db, *, group_id, participants, session_type, texts):
    session = Session(
        id=uuid.uuid4(),
        group_id=group_id,
        type=session_type,
        status="ending",
        created_by=participants[0],
        participants=participants,
    )
    db.add(session)
    db.commit()
    for index, (sender, name, text) in enumerate(texts, start=1):
        db.add(Message(
            id=uuid.uuid4(), session_id=session.id, sender_id=sender, sender_name=name,
            content=text, sequence_number=index,
        ))
    db.commit()
    return session


def test_end_session_returns_before_post_processing(db_session, monkeypatch):
    alex, _, group = _users_and_group(db_session, active=False)
    private_session = Session(
        id=uuid.uuid4(), group_id=group.id, type="private", status="active",
        created_by=alex.id, participants=[alex.id],
    )
    db_session.add(private_session)
    db_session.commit()

    async def fail_if_called(*args, **kwargs):
        raise AssertionError("summaries should not run in the fast end path")

    monkeypatch.setattr(summaries, "summarize_session", fail_if_called)

    result = asyncio.run(
        SessionService(db_session).end_session(str(private_session.id), str(alex.id), process_post_session=False)
    )

    db_session.refresh(private_session)
    assert result["status"] == "ending"
    assert result["post_processing_required"] is True
    assert private_session.status == "ending"
    assert private_session.ended_at is not None


def test_solo_session_end_is_also_deferred(db_session):
    solo = User(id=uuid.uuid4(), email="solo@example.com", name="Solo")
    db_session.add(solo)
    db_session.commit()
    session = Session(
        id=uuid.uuid4(), group_id=None, type="private", status="active",
        created_by=solo.id, participants=[solo.id],
    )
    db_session.add(session)
    db_session.commit()

    result = asyncio.run(
        SessionService(db_session).end_session(str(session.id), str(solo.id), process_post_session=False)
    )
    assert result["post_processing_required"] is True


def test_creating_joint_session_closes_previous_open_joint_sessions(db_session):
    alex, jordan, group = _users_and_group(db_session)
    stale_active = Session(
        id=uuid.uuid4(), group_id=group.id, type="joint", status="active",
        created_by=alex.id, participants=[alex.id, jordan.id],
    )
    stale_scheduled = Session(
        id=uuid.uuid4(), group_id=group.id, type="joint", status="scheduled",
        created_by=alex.id, participants=[alex.id, jordan.id],
    )
    db_session.add_all([stale_active, stale_scheduled])
    db_session.commit()

    new_session = SessionService(db_session).create_session(
        group_id=str(group.id),
        session_type="joint",
        created_by=str(alex.id),
        participants=[str(alex.id), str(jordan.id)],
        scheduled_for=None,
    )

    db_session.refresh(stale_active)
    db_session.refresh(stale_scheduled)
    assert stale_active.status == "concluded"
    assert stale_scheduled.status == "concluded"
    assert new_session.status == "active"


def test_solo_private_session_builds_summary_and_profile(db_session, monkeypatch):
    solo = User(id=uuid.uuid4(), email="solo-memory@example.com", name="Alex")
    db_session.add(solo)
    db_session.commit()
    session = _session_with_messages(
        db_session, group_id=None, participants=[solo.id], session_type="private",
        texts=[
            (str(solo.id), "Alex", "I feel invisible at dinner when Jordan is on the phone."),
            ("therapist", "AI Therapist", "That sounds lonely. What do you want in that moment?"),
        ],
    )
    monkeypatch.setattr(summaries, "complete_json", _fake_json(PRIVATE_PAYLOAD))

    result = asyncio.run(SessionService(db_session).process_ended_session(str(session.id)))

    assert result["status"] == "concluded"
    summary = db_session.query(SessionSummary).filter_by(session_id=session.id).one()
    assert summary.scope == "private"
    assert summary.user_id == solo.id
    assert summary.data["title"] == "Feeling alone at home"
    assert summary.internal["therapist_note"].startswith("Pursuer")
    profile = db_session.query(UserProfile).filter_by(user_id=solo.id).one()
    assert profile.data["summary"] == "Alex wants to feel closer to Jordan."
    assert profile.data["people"][0]["name"] == "Jordan"


def test_private_guidance_is_stored_only_when_it_contains_no_private_specifics(db_session, monkeypatch):
    alex, jordan, group = _users_and_group(db_session)
    texts = [
        (str(alex.id), "Alex", "I had an affair with Dana from work and Jordan doesn't know."),
        ("therapist", "AI Therapist", "Thank you for trusting me with that."),
    ]
    leaky = dict(PRIVATE_PAYLOAD, joint_guidance={
        "applicable": True,
        "guidance": "Alex had an affair with Dana from work; steer toward honesty.",
    })
    session = _session_with_messages(
        db_session, group_id=group.id, participants=[alex.id], session_type="private", texts=texts,
    )
    monkeypatch.setattr(summaries, "complete_json", _fake_json(leaky))
    asyncio.run(SessionService(db_session).process_ended_session(str(session.id)))
    assert db_session.query(JointGuidanceContext).count() == 0

    clean = dict(PRIVATE_PAYLOAD, joint_guidance={
        "applicable": True,
        "guidance": "One partner may need extra gentleness and a slower pace when trust comes up; avoid pressing either partner to disclose.",
    })
    session2 = _session_with_messages(
        db_session, group_id=group.id, participants=[alex.id], session_type="private", texts=texts,
    )
    monkeypatch.setattr(summaries, "complete_json", _fake_json(clean))
    asyncio.run(SessionService(db_session).process_ended_session(str(session2.id)))
    rows = db_session.query(JointGuidanceContext).all()
    assert len(rows) == 1
    assert "Dana" not in rows[0].data["guidance"]
    assert "affair" not in rows[0].data["guidance"].lower()


def test_joint_session_summary_updates_shared_profile(db_session, monkeypatch):
    alex, jordan, group = _users_and_group(db_session)
    session = _session_with_messages(
        db_session, group_id=group.id, participants=[alex.id, jordan.id], session_type="joint",
        texts=[
            (str(alex.id), "Alex", "I want us to have dinner without phones."),
            (str(jordan.id), "Jordan", "I can try that on weeknights."),
        ],
    )
    payload = {
        "title": "Phones at dinner",
        "shared_summary": "You both talked about dinner time and agreed to try phone-free weeknights.",
        "takeaways": [],
        "practices": ["Phone-free weeknight dinners"],
        "next_time": "How the dinners went.",
        "therapist_note": "Good collaboration.",
        "relationship_profile": {
            "summary": "A couple working on presence at home.",
            "patterns": ["Pursue-withdraw around attention"],
            "strengths": ["Willing to try"],
            "agreements": ["Phone-free weeknight dinners"],
            "open_threads": [],
        },
    }
    monkeypatch.setattr(summaries, "complete_json", _fake_json(payload))

    asyncio.run(SessionService(db_session).process_ended_session(str(session.id)))

    summary = db_session.query(SessionSummary).filter_by(session_id=session.id).one()
    assert summary.scope == "joint" and summary.user_id is None
    profile = db_session.query(RelationshipProfile).filter_by(group_id=group.id).one()
    assert profile.data["agreements"] == ["Phone-free weeknight dinners"]


def test_summary_failure_still_concludes_session(db_session, monkeypatch):
    from app.llm import LLMError

    solo = User(id=uuid.uuid4(), email="solo-fail@example.com", name="Sam")
    db_session.add(solo)
    db_session.commit()
    session = _session_with_messages(
        db_session, group_id=None, participants=[solo.id], session_type="private",
        texts=[(str(solo.id), "Sam", "hello")],
    )

    async def boom(**kwargs):
        raise LLMError("down")

    monkeypatch.setattr(summaries, "complete_json", boom)
    result = asyncio.run(SessionService(db_session).process_ended_session(str(session.id)))
    assert result["status"] == "concluded"
    assert result["summary_status"] == "failed"
