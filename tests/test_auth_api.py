"""Sign-up and sign-in that live in this database (no Supabase)."""

import os
import time
import uuid
from datetime import datetime, timedelta

import pytest

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
db_required = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)


# ---------------------------------------------------------------------------
# Pure helpers
# ---------------------------------------------------------------------------

def test_password_hashes_verify_and_never_contain_the_password():
    from app.services.auth_service import hash_password, verify_password

    stored = hash_password("correct horse")
    assert stored.startswith("scrypt$") and "correct horse" not in stored
    assert verify_password("correct horse", stored)
    assert not verify_password("correct horsE", stored)
    assert not verify_password("correct horse", None)
    assert not verify_password("correct horse", "garbage")
    assert hash_password("correct horse") != stored  # salted


def test_access_tokens_round_trip_and_foreign_tokens_are_refused():
    from fastapi import HTTPException
    from jose import jwt

    from app.utils.auth import create_access_token, get_user_from_token, signing_key

    user_id = str(uuid.uuid4())
    token, expires_at = create_access_token(user_id, "a@example.com")
    assert get_user_from_token(token) == user_id
    assert expires_at > time.time()

    now = int(time.time())
    # Same key, but minted elsewhere (for example by Supabase): no issuer of ours.
    foreign = jwt.encode(
        {"sub": user_id, "aud": "authenticated", "iat": now, "exp": now + 600},
        signing_key(), algorithm="HS256",
    )
    expired, _ = create_access_token(user_id, "a@example.com", ttl_seconds=-5)
    unsigned = jwt.encode({"sub": user_id, "aud": "authenticated", "iss": "thirdwheel", "exp": now + 600},
                          "some-other-key", algorithm="HS256")
    for bad in (foreign, expired, unsigned, "not-a-token"):
        with pytest.raises(HTTPException) as caught:
            get_user_from_token(bad)
        assert caught.value.status_code == 401


def test_failed_sign_in_throttle_counts_per_key():
    from app.services import auth_service

    keys = {"email:t@example.com": 3, "ip:1.2.3.4": 50}
    auth_service.clear_failures(*keys)
    for _ in range(3):
        assert not auth_service.too_many_failures(keys)
        auth_service.record_failure(*keys)
    assert auth_service.too_many_failures(keys)
    auth_service.clear_failures("email:t@example.com")
    assert not auth_service.too_many_failures(keys)
    auth_service.clear_failures(*keys)


# ---------------------------------------------------------------------------
# API
# ---------------------------------------------------------------------------

@pytest.fixture()
def client():
    from fastapi.testclient import TestClient

    from app.db.database import Base, engine
    from app.main import app
    from app.services import auth_service

    auth_service._failures.clear()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with TestClient(app) as test_client:
        yield test_client
    Base.metadata.drop_all(bind=engine)
    auth_service._failures.clear()


def _signup(client, email="sam@example.com", password="sam-pass-1", name="Sam"):
    return client.post("/api/auth/signup", json={"email": email, "password": password, "name": name})


def _me(client, token):
    return client.get("/api/users/me", headers={"Authorization": f"Bearer {token}"})


@db_required
def test_sign_up_then_use_the_app_then_sign_in_again(client):
    from app.db.database import SessionLocal
    from app.db.models import User

    response = _signup(client, email="  Sam@Example.com ", name="  Sam  ")
    assert response.status_code == 200, response.text
    session = response.json()
    assert session["tokenType"] == "bearer"
    assert session["refreshToken"] and session["accessToken"]
    assert session["expiresAt"] > time.time()
    assert session["user"]["email"] == "sam@example.com"
    assert session["user"]["userMetadata"] == {"name": "Sam"}

    me = _me(client, session["accessToken"])
    assert me.status_code == 200, me.text
    assert me.json()["id"] == session["user"]["id"]

    with SessionLocal() as db:
        stored = db.get(User, uuid.UUID(session["user"]["id"]))
        assert stored.password_hash and "sam-pass-1" not in stored.password_hash

    login = client.post("/api/auth/login", json={"email": "SAM@example.com", "password": "sam-pass-1"})
    assert login.status_code == 200, login.text
    assert login.json()["user"]["id"] == session["user"]["id"]


@db_required
def test_sign_up_validation_and_duplicates(client):
    assert _signup(client, email="not-an-email").status_code == 400
    assert _signup(client, password="short").status_code == 400
    assert _signup(client, name="   ").status_code == 400
    assert _signup(client).status_code == 200
    duplicate = _signup(client, email="SAM@example.com", password="another-pass")
    assert duplicate.status_code == 409
    assert "already registered" in duplicate.json()["detail"]


@db_required
def test_wrong_password_and_unknown_email_get_the_same_answer_then_throttle(client):
    _signup(client)
    wrong = client.post("/api/auth/login", json={"email": "sam@example.com", "password": "nope-nope"})
    unknown = client.post("/api/auth/login", json={"email": "who@example.com", "password": "nope-nope"})
    assert wrong.status_code == unknown.status_code == 401
    assert wrong.json()["detail"] == unknown.json()["detail"]

    for _ in range(9):
        client.post("/api/auth/login", json={"email": "sam@example.com", "password": "nope-nope"})
    throttled = client.post("/api/auth/login", json={"email": "sam@example.com", "password": "sam-pass-1"})
    assert throttled.status_code == 429


@db_required
def test_refresh_rotates_and_a_copied_token_ends_every_session(client):
    from app.db.database import SessionLocal
    from app.db.models import AuthRefreshToken

    first = _signup(client).json()
    rotated = client.post("/api/auth/refresh", json={"refresh_token": first["refreshToken"]})
    assert rotated.status_code == 200, rotated.text
    second = rotated.json()
    assert second["refreshToken"] != first["refreshToken"]
    assert _me(client, second["accessToken"]).status_code == 200

    # Within a minute the replaced token still works once more (a lost reply).
    again = client.post("/api/auth/refresh", json={"refresh_token": first["refreshToken"]})
    assert again.status_code == 200

    # Much later, reusing it means it was copied: every session ends.
    with SessionLocal() as db:
        db.query(AuthRefreshToken).filter(AuthRefreshToken.revoked_at.isnot(None)).update(
            {AuthRefreshToken.revoked_at: datetime.utcnow() - timedelta(minutes=5)}
        )
        db.commit()
    stolen = client.post("/api/auth/refresh", json={"refreshToken": first["refreshToken"]})
    assert stolen.status_code == 401
    assert client.post("/api/auth/refresh", json={"refresh_token": second["refreshToken"]}).status_code == 401
    assert client.post("/api/auth/refresh", json={"refresh_token": "made-up"}).status_code == 401


@db_required
def test_sign_out_ends_only_that_session(client):
    phone = _signup(client).json()
    laptop = client.post("/api/auth/login", json={"email": "sam@example.com", "password": "sam-pass-1"}).json()
    assert client.post("/api/auth/logout", json={"refresh_token": phone["refreshToken"]}).json() == {"ok": True}
    assert client.post("/api/auth/refresh", json={"refresh_token": phone["refreshToken"]}).status_code == 401
    assert client.post("/api/auth/refresh", json={"refresh_token": laptop["refreshToken"]}).status_code == 200
    assert client.post("/api/auth/logout", json={}).status_code == 200


@db_required
def test_changing_the_password_signs_out_other_devices(client):
    phone = _signup(client).json()
    laptop = client.post("/api/auth/login", json={"email": "sam@example.com", "password": "sam-pass-1"}).json()
    auth = {"Authorization": f"Bearer {phone['accessToken']}"}

    assert client.post("/api/auth/password", json={"newPassword": "x"}, headers=auth).status_code == 400
    wrong_current = client.post(
        "/api/auth/password", json={"newPassword": "brand-new-1", "currentPassword": "nope-nope"}, headers=auth,
    )
    assert wrong_current.status_code == 400
    changed = client.post("/api/auth/password", json={"newPassword": "brand-new-1"}, headers=auth)
    assert changed.status_code == 200, changed.text
    assert changed.json()["refreshToken"]

    assert client.post("/api/auth/refresh", json={"refresh_token": laptop["refreshToken"]}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "sam@example.com", "password": "sam-pass-1"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "sam@example.com", "password": "brand-new-1"}).status_code == 200


@db_required
def test_old_accounts_without_a_password(client):
    """Accounts made while sign-in lived in Supabase have no password here."""
    from app.db.database import SessionLocal
    from app.db.models import Session, User

    with SessionLocal() as db:
        empty = User(id=uuid.uuid4(), email="empty@example.com", name="Old Empty")
        used = User(id=uuid.uuid4(), email="used@example.com", name="Old Used")
        db.add_all([empty, used])
        db.commit()
        db.add(Session(id=uuid.uuid4(), type="private", status="concluded", created_by=used.id, participants=[used.id]))
        db.commit()
        empty_id = str(empty.id)

    # No password to check, so signing in fails like a wrong password.
    assert client.post("/api/auth/login", json={"email": "used@example.com", "password": "whatever-1"}).status_code == 401

    # An unused one can be set up again and keeps its id.
    claimed = _signup(client, email="empty@example.com", password="fresh-pass-1", name="New Name")
    assert claimed.status_code == 200, claimed.text
    assert claimed.json()["user"]["id"] == empty_id
    assert claimed.json()["user"]["name"] == "New Name"

    # One with private conversations can't be taken over by whoever knows the email.
    refused = _signup(client, email="used@example.com", password="attacker-1")
    assert refused.status_code == 409
    assert "private conversations" in refused.json()["detail"]


@db_required
def test_websocket_accepts_the_new_tokens(client):
    from app.utils.auth import get_user_from_token

    session = _signup(client).json()
    assert get_user_from_token(session["accessToken"]) == session["user"]["id"]
