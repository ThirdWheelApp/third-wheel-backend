"""Regression tests: /api/users/initialize must not allow account takeover.

Accounts are created by /api/auth/signup; initialize only confirms the
signed-in account and never creates or re-points one.
"""

import os
import uuid

import pytest

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")

pytestmark = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)


@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.db.database import Base, engine
    from app.main import app

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)


def _signup(client, email, name="Person"):
    response = client.post("/api/auth/signup", json={"email": email, "password": "pass-123456", "name": name})
    assert response.status_code == 200, response.text
    return response.json()


def _init(client, user_id, email, name="Person", token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post(
        "/api/users/initialize",
        json={"supabaseUserId": user_id, "email": email, "name": name},
        headers=headers,
    )


def test_unauthenticated_initialize_is_refused_and_creates_nothing(client):
    from app.db.database import SessionLocal
    from app.db.models import User

    response = _init(client, str(uuid.uuid4()), "nobody@example.com")
    assert response.status_code == 401
    with SessionLocal() as db:
        assert db.query(User).count() == 0


def test_initialize_returns_the_signed_in_account(client):
    session = _signup(client, "owner@example.com", "Owner")
    user_id = session["user"]["id"]
    response = _init(client, user_id, "owner@example.com", token=session["accessToken"])
    assert response.status_code == 200
    assert response.json()["id"] == user_id


def test_token_for_other_identity_is_rejected(client):
    victim = _signup(client, "victim@example.com", "Victim")
    attacker = _signup(client, "attacker@example.com", "Attacker")
    response = _init(client, victim["user"]["id"], "victim@example.com", token=attacker["accessToken"])
    assert response.status_code == 403


def test_initialize_never_creates_an_account(client):
    from app.utils.auth import create_access_token

    stray_id = str(uuid.uuid4())
    token, _ = create_access_token(stray_id, "stray@example.com")
    response = _init(client, stray_id, "stray@example.com", token=token)
    assert response.status_code == 404


def test_other_users_profiles_are_private(client):
    a = _signup(client, "a@example.com")
    b = _signup(client, "b@example.com")
    response = client.get(
        f"/api/users/{b['user']['id']}",
        headers={"Authorization": f"Bearer {a['accessToken']}"},
    )
    assert response.status_code == 404
