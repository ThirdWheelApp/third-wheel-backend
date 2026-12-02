"""Deleting one of your own private conversations (a safety need: a partner
who checks the phone). Joint sessions and other people's sessions can't be."""

import os
import uuid

import pytest

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
db_required = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)


@db_required
def test_owner_deletes_a_private_conversation_and_nothing_else():
    from fastapi.testclient import TestClient

    from app.db.database import Base, SessionLocal, engine
    from app.db.models import (Group, JointGuidanceContext, Message, SafetyEvent, Session, SessionSummary, User)
    from app.main import app
    from app.utils.auth import get_current_user

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            alex = User(id=uuid.uuid4(), email=f"alex-{uuid.uuid4().hex[:6]}@example.com", name="Alex")
            sam = User(id=uuid.uuid4(), email=f"sam-{uuid.uuid4().hex[:6]}@example.com", name="Sam")
            db.add_all([alex, sam])
            db.commit()
            group = Group(id=uuid.uuid4(), partner1_id=alex.id, partner2_id=sam.id, status="active")
            db.add(group)
            db.commit()
            mine = Session(id=uuid.uuid4(), group_id=group.id, type="private", status="concluded",
                           created_by=alex.id, participants=[alex.id])
            theirs = Session(id=uuid.uuid4(), group_id=group.id, type="private", status="concluded",
                             created_by=sam.id, participants=[sam.id])
            joint = Session(id=uuid.uuid4(), group_id=group.id, type="joint", status="concluded",
                            created_by=alex.id, participants=[alex.id, sam.id])
            db.add_all([mine, theirs, joint])
            db.commit()
            db.add(Message(id=uuid.uuid4(), session_id=mine.id, sender_id=str(alex.id), sender_name="Alex",
                           content="he reads my phone every night", sequence_number=1))
            db.add(SessionSummary(session_id=mine.id, scope="private", group_id=group.id, user_id=alex.id,
                                  data={"title": "Time for yourself"}, internal={}))
            db.add(SafetyEvent(id=uuid.uuid4(), session_id=mine.id, user_id=alex.id, level="high",
                               categories=["intimate_partner_violence"], source="classifier"))
            db.add(JointGuidanceContext(id=uuid.uuid4(), group_id=group.id, subject_user_id=alex.id,
                                        source_session_id=mine.id, data={"guidance": "gentle"}, active=True))
            db.commit()
            ids = {k: str(v) for k, v in (("alex", alex.id), ("mine", mine.id), ("theirs", theirs.id), ("joint", joint.id))}

        app.dependency_overrides[get_current_user] = lambda: ids["alex"]
        client = TestClient(app)
        try:
            assert client.delete(f"/api/sessions/{ids['theirs']}").status_code == 404
            assert client.delete(f"/api/sessions/{ids['joint']}").status_code == 403
            assert client.delete("/api/sessions/not-a-uuid").status_code == 404
            response = client.delete(f"/api/sessions/{ids['mine']}")
            assert response.status_code == 200, response.text
            assert response.json() == {"deleted": True}
            assert client.get(f"/api/sessions/{ids['mine']}").status_code == 404
        finally:
            app.dependency_overrides.clear()
            client.close()

        with SessionLocal() as db:
            assert db.get(Session, uuid.UUID(ids["mine"])) is None
            assert db.query(Message).filter(Message.session_id == uuid.UUID(ids["mine"])).count() == 0
            assert db.query(SessionSummary).filter(SessionSummary.session_id == uuid.UUID(ids["mine"])).count() == 0
            assert db.query(SafetyEvent).filter(SafetyEvent.session_id == uuid.UUID(ids["mine"])).count() == 0
            assert db.query(JointGuidanceContext).count() == 0
            assert db.get(Session, uuid.UUID(ids["theirs"])) is not None
            assert db.get(Session, uuid.UUID(ids["joint"])) is not None
    finally:
        Base.metadata.drop_all(bind=engine)
