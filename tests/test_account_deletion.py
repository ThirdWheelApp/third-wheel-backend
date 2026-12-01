"""Account deletion removes the person's data and keeps their partner's private history."""

import os
import time
import uuid

import pytest
from jose import jwt

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)


@pytest.fixture()
def client(monkeypatch):
    from fastapi.testclient import TestClient

    from app.config.settings import settings
    from app.db.database import Base, engine
    from app.main import app

    # Never call a real Supabase project from tests.
    monkeypatch.setattr(settings, "SUPABASE_SERVICE_ROLE_KEY", None)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)


def _auth(user_id: str, email: str) -> dict:
    from app.config.settings import settings

    now = int(time.time())
    token = jwt.encode(
        {"sub": user_id, "email": email, "aud": "authenticated", "iat": now, "exp": now + 3600},
        settings.SUPABASE_JWT_SECRET,
        algorithm="HS256",
    )
    return {"Authorization": f"Bearer {token}"}


def _seed():
    from app.db.database import SessionLocal
    from app.db.models import (
        CheckIn,
        Group,
        LLMCall,
        Message,
        Session,
        SessionSummary,
        SafetyEvent,
        User,
        UserProfile,
    )

    with SessionLocal() as db:
        alex = User(id=uuid.uuid4(), email="alex-del@example.com", name="Alex")
        jordan = User(id=uuid.uuid4(), email="jordan-del@example.com", name="Jordan")
        db.add_all([alex, jordan])
        db.commit()
        group = Group(id=uuid.uuid4(), partner1_id=alex.id, partner2_id=jordan.id,
                      partner2_email=jordan.email, status="active")
        db.add(group)
        db.commit()

        def session(kind, owner, participants):
            row = Session(id=uuid.uuid4(), group_id=group.id, type=kind, status="concluded",
                          created_by=owner.id, participants=[p.id for p in participants])
            db.add(row)
            db.commit()
            db.add(Message(id=uuid.uuid4(), session_id=row.id, sender_id=str(owner.id),
                           sender_name=owner.name, content=f"{owner.name} speaking", sequence_number=1))
            db.commit()
            return row

        alex_private = session("private", alex, [alex])
        jordan_private = session("private", jordan, [jordan])
        joint = session("joint", alex, [alex, jordan])

        db.add_all([
            SessionSummary(session_id=alex_private.id, scope="private", group_id=group.id,
                           user_id=alex.id, data={"title": "Alex recap"}),
            SessionSummary(session_id=jordan_private.id, scope="private", group_id=group.id,
                           user_id=jordan.id, data={"title": "Jordan recap"}),
            SessionSummary(session_id=joint.id, scope="joint", group_id=group.id, data={"title": "Shared"}),
            SafetyEvent(id=uuid.uuid4(), session_id=alex_private.id, user_id=alex.id, level="moderate",
                        categories=["acute_distress"], source="classifier"),
            LLMCall(id=uuid.uuid4(), session_id=joint.id, agent_type="joint", model="old",
                    prompt_preview="legacy preview with Alex's words"),
            UserProfile(user_id=alex.id, data={"summary": "Alex profile"}),
            UserProfile(user_id=jordan.id, data={"summary": "Jordan profile"}),
            CheckIn(id=uuid.uuid4(), group_id=group.id, assigned_to=jordan.id, title="Walk together",
                    created_from_session=joint.id),
        ])
        db.commit()
        return {
            "alex": str(alex.id), "jordan": str(jordan.id), "group": group.id,
            "alex_private": alex_private.id, "jordan_private": jordan_private.id, "joint": joint.id,
        }


def test_delete_account_removes_own_data_and_keeps_partner_private_history(client):
    from app.db.database import SessionLocal
    from app.db.models import (
        Group,
        LLMCall,
        Message,
        Session,
        SessionSummary,
        SafetyEvent,
        User,
        UserProfile,
    )

    ids = _seed()
    response = client.delete("/api/users/me", headers=_auth(ids["alex"], "alex-del@example.com"))
    assert response.status_code == 200
    body = response.json()
    assert body["deleted"] is True
    assert body["signInRemoved"] is False  # no admin key in tests

    with SessionLocal() as db:
        assert db.get(User, uuid.UUID(ids["alex"])) is None
        assert db.get(UserProfile, uuid.UUID(ids["alex"])) is None
        assert db.get(Group, ids["group"]) is None
        assert db.get(Session, ids["alex_private"]) is None
        assert db.get(Session, ids["joint"]) is None
        assert db.query(Message).filter(Message.session_id.in_([ids["alex_private"], ids["joint"]])).count() == 0
        assert db.query(SafetyEvent).count() == 0
        assert db.query(LLMCall).count() == 0

        # Jordan keeps their account, profile, private session and its recap.
        assert db.get(User, uuid.UUID(ids["jordan"])) is not None
        assert db.get(UserProfile, uuid.UUID(ids["jordan"])).data["summary"] == "Jordan profile"
        kept = db.get(Session, ids["jordan_private"])
        assert kept is not None and kept.group_id is None
        assert db.query(Message).filter(Message.session_id == ids["jordan_private"]).count() == 1
        recaps = {row.session_id: row for row in db.query(SessionSummary).all()}
        assert set(recaps) == {ids["jordan_private"]}
        assert recaps[ids["jordan_private"]].group_id is None

    # Signing in again finds no account.
    me = client.get("/api/users/me", headers=_auth(ids["alex"], "alex-del@example.com"))
    assert me.status_code == 404


def test_delete_account_without_relationship(client):
    from app.db.database import SessionLocal
    from app.db.models import Session, User

    with SessionLocal() as db:
        solo = User(id=uuid.uuid4(), email="solo-del@example.com", name="Solo")
        db.add(solo)
        db.commit()
        db.add(Session(id=uuid.uuid4(), group_id=None, type="private", status="active",
                       created_by=solo.id, participants=[solo.id]))
        db.commit()
        solo_id = str(solo.id)

    response = client.delete("/api/users/me", headers=_auth(solo_id, "solo-del@example.com"))
    assert response.status_code == 200
    with SessionLocal() as db:
        assert db.get(User, uuid.UUID(solo_id)) is None
        assert db.query(Session).count() == 0


def test_update_display_name(client):
    from app.db.database import SessionLocal
    from app.db.models import User

    with SessionLocal() as db:
        person = User(id=uuid.uuid4(), email="rename@example.com", name="Old")
        db.add(person)
        db.commit()
        person_id = str(person.id)
    headers = _auth(person_id, "rename@example.com")
    assert client.patch("/api/users/me", json={"name": "   "}, headers=headers).status_code == 422
    response = client.patch("/api/users/me", json={"name": "  Sam   Rivera "}, headers=headers)
    assert response.status_code == 200
    assert response.json()["name"] == "Sam Rivera"
