"""An account deleted while its session is still being processed: the work stops and writes nothing."""

import asyncio
import logging
import os
import uuid

import pytest

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)

PREFERENCE = "I prefer quiet walks after dinner."


@pytest.fixture()
def db():
    from app.db.database import Base, SessionLocal, engine

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
        Base.metadata.drop_all(bind=engine)


def _person_with_ended_session(db):
    from app.db.models import Message, Session, User

    person = User(id=uuid.uuid4(), email=f"riley-{uuid.uuid4().hex[:6]}@example.com", name="Riley")
    db.add(person)
    db.commit()
    session = Session(id=uuid.uuid4(), type="private", status="ending", created_by=person.id,
                      participants=[person.id])
    db.add(session)
    db.commit()
    for seq, (sender, name, text) in enumerate([
        (str(person.id), "Riley", PREFERENCE),
        ("therapist", "Thirdwheel", "That sounds restful. What do you like about them?"),
        (str(person.id), "Riley", "My goal is to keep that time for us every day."),
    ], start=1):
        db.add(Message(id=uuid.uuid4(), session_id=session.id, sender_id=sender, sender_name=name,
                       content=text, sequence_number=seq))
    db.commit()
    return person.id, session.id


def _extraction(seq=1):
    from app.llm import LLMResult

    fact = {
        "ref": "f1", "op": "add", "target_id": "", "kind": "preference",
        "text": "Prefers quiet walks after dinner.", "entities": [], "importance": 3, "confidence": 0.9,
        "valid_from": "", "sensitivity": "none", "evidence_quote": PREFERENCE, "evidence_seq": seq,
        "share_consent_quote": "", "share_label": "",
    }
    payload = {"entities": [], "facts": [fact], "links": []}
    return payload, LLMResult(text="{}", model="test", purpose="context_graph_extract", latency_ms=1)


def _delete_account_during_extraction(monkeypatch, person_id):
    """The person deletes their account (through the real route) while the model is extracting memories."""
    from app.api.routes.users import delete_my_account
    from app.context_graph import extract
    from app.db.database import SessionLocal

    async def delete_then_answer(**kwargs):
        with SessionLocal() as other:
            await delete_my_account(current_user_id=str(person_id), db=other)
        return _extraction()

    monkeypatch.setattr(extract, "complete_json", delete_then_answer)


def _nothing_left(db, person_id, session_id):
    from app.db.models import (
        ContextEntity, ContextEpisode, ContextFact, LLMCall, Message, Session, SessionSummary, TherapistNote,
        User, UserProfile,
    )

    db.rollback()
    left = {
        "users": db.query(User).filter(User.id == person_id).count(),
        "sessions": db.query(Session).filter(Session.id == session_id).count(),
        "messages": db.query(Message).filter(Message.session_id == session_id).count(),
        "entities": db.query(ContextEntity).filter(ContextEntity.owner_user_id == person_id).count(),
        "facts": db.query(ContextFact).filter(ContextFact.owner_user_id == person_id).count(),
        "episodes": db.query(ContextEpisode).filter(ContextEpisode.owner_user_id == person_id).count(),
        "summaries": db.query(SessionSummary).filter(SessionSummary.session_id == session_id).count(),
        "profiles": db.query(UserProfile).filter(UserProfile.user_id == person_id).count(),
        "notes": db.query(TherapistNote).filter(TherapistNote.session_id == session_id).count(),
        "llm_calls": db.query(LLMCall).filter(LLMCall.session_id == session_id).count(),
    }
    return {table: count for table, count in left.items() if count}


def test_account_deleted_while_its_session_ends(db, monkeypatch, caplog):
    from app.services.session_service import SessionService
    from app.therapy import summaries

    person_id, session_id = _person_with_ended_session(db)
    _delete_account_during_extraction(monkeypatch, person_id)
    recap_calls = []

    async def recap(**kwargs):
        recap_calls.append(kwargs.get("purpose"))
        raise AssertionError("no recap for a deleted session")

    monkeypatch.setattr(summaries, "complete_json", recap)

    with caplog.at_level(logging.INFO):
        result = asyncio.run(SessionService(db).process_ended_session(str(session_id)))

    assert result["status"] == "deleted"
    assert recap_calls == []
    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.WARNING] == []
    stopped = [r for r in caplog.records if "session_end_processing_stopped" in r.getMessage()]
    assert [r.levelno for r in stopped] == [logging.INFO]
    assert _nothing_left(db, person_id, session_id) == {}


def test_background_end_processing_logs_no_error(db, monkeypatch, caplog):
    from app.api.routes import sessions as session_routes

    person_id, session_id = _person_with_ended_session(db)
    _delete_account_during_extraction(monkeypatch, person_id)
    broadcasts = []

    async def broadcast(*args, **kwargs):
        broadcasts.append(args)

    monkeypatch.setattr(session_routes.manager, "broadcast", broadcast)

    with caplog.at_level(logging.INFO):
        asyncio.run(session_routes.process_session_end_background(str(session_id)))

    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
    assert broadcasts == []
    assert _nothing_left(db, person_id, session_id) == {}


def test_extraction_during_the_conversation_stops_quietly(db, monkeypatch, caplog):
    from app.context_graph import service as context_graph

    person_id, session_id = _person_with_ended_session(db)
    _delete_account_during_extraction(monkeypatch, person_id)

    with caplog.at_level(logging.INFO):
        asyncio.run(context_graph.extract_session_by_id(str(session_id), final=True))

    assert [r.getMessage() for r in caplog.records if r.levelno >= logging.ERROR] == []
    assert any("context_graph_extract_stopped" in r.getMessage() and r.levelno == logging.INFO
               for r in caplog.records)
    assert _nothing_left(db, person_id, session_id) == {}
