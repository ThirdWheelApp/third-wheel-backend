"""Demo mode's mock model: a private memory extraction returns one fact for a stated preference or goal."""

import asyncio
import os
import uuid

import pytest

from app.context_graph import schema as S
from app.llm import mock

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
needs_database = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)


def _extract(conversation, couple=False):
    content = "KNOWN: nothing yet\n\nCONVERSATION (the new part; message numbers in brackets):\n" + conversation
    payload, _ = asyncio.run(mock.complete_json(
        purpose="context_graph_extract", system="", messages=[{"role": "user", "content": content}],
        schema=S.extraction_schema(couple), model="demo",
    ))
    return payload


def test_a_stated_preference_becomes_one_private_fact():
    payload = _extract(
        "[1] Riley: I prefer quiet walks after dinner.\n"
        "[2] Thirdwheel: That sounds restful.\n"
        "[3] Riley: My goal is to protect that time every day."
    )
    assert [(f["kind"], f["text"], f["evidence_quote"], f["evidence_seq"]) for f in payload["facts"]] == [
        ("preference", "Prefers quiet walks after dinner.", "I prefer quiet walks after dinner", 1),
    ]
    required = S.extraction_schema(False)["properties"]["facts"]["items"]["required"]
    assert set(payload["facts"][0]) == set(required)


def test_a_stated_goal():
    payload = _extract("[4] Sam: My goal is to protect that time for a peaceful chat every day.")
    assert [(f["kind"], f["text"]) for f in payload["facts"]] == [
        ("goal", "Wants to protect that time for a peaceful chat every day."),
    ]


def test_nothing_for_small_talk_the_coach_or_a_couple():
    assert _extract("[1] Riley: Hi, long day.\n[2] Thirdwheel: I prefer to listen first.")["facts"] == []
    assert _extract("[1] Riley: I prefer quiet walks after dinner.", couple=True)["facts"] == []


@needs_database
def test_demo_conversation_shows_a_memory(monkeypatch):
    """Through the real extraction, its checks and the endpoint the memory screen reads."""
    from fastapi.testclient import TestClient

    from app.config.settings import settings
    from app.context_graph import service as context_graph
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Message, Session, User
    from app.main import app
    from app.utils.auth import create_access_token

    monkeypatch.setattr(settings, "DEMO_MODE", True)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            person = User(id=uuid.uuid4(), email="demo-memory@example.com", name="Riley")
            db.add(person)
            db.commit()
            session = Session(id=uuid.uuid4(), type="private", status="ending", created_by=person.id,
                              participants=[person.id])
            db.add(session)
            db.commit()
            for seq, (sender, name, text) in enumerate([
                (str(person.id), "Riley", "I prefer quiet walks after dinner."),
                ("therapist", "Thirdwheel", "That sounds restful."),
                (str(person.id), "Riley", "My goal is to protect that time for a peaceful chat every day."),
            ], start=1):
                db.add(Message(id=uuid.uuid4(), session_id=session.id, sender_id=sender, sender_name=name,
                               content=text, sequence_number=seq))
            db.commit()
            person_id, session_id = person.id, session.id

        asyncio.run(context_graph.extract_session_by_id(str(session_id), final=True))

        token, _ = create_access_token(str(person_id), "demo-memory@example.com")
        response = TestClient(app).get("/api/users/me/context-graph", headers={"Authorization": f"Bearer {token}"})
        assert response.status_code == 200
        facts = [(f["text"], f["status"], f["source"], f["visibility"], f["editable"]) for f in response.json()["facts"]]
        assert facts == [("Prefers quiet walks after dinner.", "active", "private", "private", True)]
    finally:
        Base.metadata.drop_all(bind=engine)
