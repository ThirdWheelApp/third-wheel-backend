"""Regression tests: /api/users/initialize must not allow account takeover."""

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
def client():
    from fastapi.testclient import TestClient

    from app.db.database import Base, engine
    from app.main import app

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)


def _token(sub: str, email: str) -> str:
    from app.config.settings import settings

    now = int(time.time())
    return jwt.encode(
        {"sub": sub, "email": email, "aud": "authenticated", "iat": now, "exp": now + 3600},
        settings.SUPABASE_JWT_SECRET,
        algorithm="HS256",
    )


def _init(client, user_id, email, name="Person", token=None):
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    return client.post(
        "/api/users/initialize",
        json={"supabaseUserId": user_id, "email": email, "name": name},
        headers=headers,
    )


def test_unauthenticated_call_cannot_repoint_existing_account(client):
    victim_id = str(uuid.uuid4())
    assert _init(client, victim_id, "victim@example.com", "Victim").status_code == 200

    attacker_id = str(uuid.uuid4())
    response = _init(client, attacker_id, "victim@example.com", "Attacker")
    assert response.status_code == 409

    # The victim's account still answers to the victim's id.
    token = _token(victim_id, "victim@example.com")
    me = client.get("/api/users/me", headers={"Authorization": f"Bearer {token}"})
    assert me.status_code == 200
    assert me.json()["name"] == "Victim"


def test_token_for_other_identity_is_rejected(client):
    victim_id = str(uuid.uuid4())
    attacker_id = str(uuid.uuid4())
    token = _token(attacker_id, "attacker@example.com")
    response = _init(client, victim_id, "victim2@example.com", token=token)
    assert response.status_code == 403


def test_token_with_wrong_email_cannot_migrate(client):
    original_id = str(uuid.uuid4())
    assert _init(client, original_id, "real@example.com").status_code == 200
    attacker_id = str(uuid.uuid4())
    token = _token(attacker_id, "attacker@example.com")
    response = _init(client, attacker_id, "real@example.com", token=token)
    assert response.status_code == 409


def test_verified_owner_can_migrate_after_resignup(client):
    old_id = str(uuid.uuid4())
    assert _init(client, old_id, "owner@example.com", "Owner").status_code == 200
    new_id = str(uuid.uuid4())
    token = _token(new_id, "owner@example.com")
    response = _init(client, new_id, "owner@example.com", "Owner", token=token)
    assert response.status_code == 200
    assert response.json()["id"] == new_id


def test_other_users_profiles_are_private(client):
    a_id, b_id = str(uuid.uuid4()), str(uuid.uuid4())
    _init(client, a_id, "a@example.com")
    _init(client, b_id, "b@example.com")
    token = _token(a_id, "a@example.com")
    response = client.get(f"/api/users/{b_id}", headers={"Authorization": f"Bearer {token}"})
    assert response.status_code == 404
