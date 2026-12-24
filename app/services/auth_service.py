"""
Password accounts and sessions.

Passwords are hashed with scrypt (Python's standard library). A session is a
short-lived access token (JWT, see app/utils/auth.py) plus a refresh token
that is stored only as a SHA-256 hash and replaced on every use.

A forgotten password is replaced with a 6-digit code sent by email
(app/services/mail.py); only an HMAC of the code is stored.
"""

from __future__ import annotations

import base64
import hashlib
import hmac
import secrets
import time
import uuid
from datetime import datetime, timedelta
from typing import Any, Dict, Optional

from sqlalchemy import func
from sqlalchemy.orm import Session as DBSession

from app.config.settings import settings
from app.db.models import AuthRefreshToken, PasswordResetCode, User
from app.services import mail
from app.utils.auth import create_access_token, signing_key
from app.utils.logger import get_logger

logger = get_logger(__name__)

# scrypt cost: 2^14 x 8 x 1 needs 16 MiB and takes tens of milliseconds.
_SCRYPT_N = 2 ** 14
_SCRYPT_R = 8
_SCRYPT_P = 1
_SCRYPT_DKLEN = 32
_SCRYPT_MAXMEM = 64 * 1024 * 1024

MIN_PASSWORD_LENGTH = 6
MAX_PASSWORD_LENGTH = 200

# A refresh token used again within this window after it was replaced is
# treated as a harmless race (two requests refreshing at once). Later reuse
# means it may have been copied, so every session of that account ends.
REUSE_GRACE_SECONDS = 60


# ---------------------------------------------------------------------------
# Passwords
# ---------------------------------------------------------------------------

def _b64(data: bytes) -> str:
    return base64.b64encode(data).decode("ascii")


def hash_password(password: str) -> str:
    salt = secrets.token_bytes(16)
    digest = hashlib.scrypt(
        password.encode("utf-8"), salt=salt, n=_SCRYPT_N, r=_SCRYPT_R, p=_SCRYPT_P,
        maxmem=_SCRYPT_MAXMEM, dklen=_SCRYPT_DKLEN,
    )
    return f"scrypt${_SCRYPT_N}${_SCRYPT_R}${_SCRYPT_P}${_b64(salt)}${_b64(digest)}"


def verify_password(password: str, stored: Optional[str]) -> bool:
    if not stored:
        return False
    try:
        scheme, n, r, p, salt_b64, digest_b64 = stored.split("$")
        if scheme != "scrypt":
            return False
        expected = base64.b64decode(digest_b64)
        actual = hashlib.scrypt(
            password.encode("utf-8"), salt=base64.b64decode(salt_b64), n=int(n), r=int(r), p=int(p),
            maxmem=_SCRYPT_MAXMEM, dklen=len(expected),
        )
    except (ValueError, TypeError):
        return False
    return hmac.compare_digest(actual, expected)


# Checked when no account matches, so a wrong email takes as long as a wrong password.
_DUMMY_HASH = hash_password(secrets.token_urlsafe(16))


def burn_password_check(password: str) -> None:
    verify_password(password, _DUMMY_HASH)


def password_problem(password: Optional[str]) -> Optional[str]:
    if not password or len(password) < MIN_PASSWORD_LENGTH:
        return f"Use at least {MIN_PASSWORD_LENGTH} characters for your password."
    if len(password) > MAX_PASSWORD_LENGTH:
        return f"Use at most {MAX_PASSWORD_LENGTH} characters for your password."
    return None


# ---------------------------------------------------------------------------
# Accounts
# ---------------------------------------------------------------------------

def find_user_by_email(db: DBSession, email: str) -> Optional[User]:
    return db.query(User).filter(func.lower(User.email) == email.strip().lower()).first()


def has_private_data(db: DBSession, user: User) -> bool:
    """Whether an account already holds conversations, a relationship or notes."""
    from app.db.models import CheckIn, Group, Session, UserProfile

    if db.query(UserProfile.user_id).filter(UserProfile.user_id == user.id).first():
        return True
    if db.query(Group.id).filter((Group.partner1_id == user.id) | (Group.partner2_id == user.id)).first():
        return True
    if db.query(Session.id).filter(
        (Session.created_by == user.id) | (Session.participants.any(user.id))
    ).first():
        return True
    if db.query(CheckIn.id).filter(CheckIn.assigned_to == user.id).first():
        return True
    return False


# ---------------------------------------------------------------------------
# Sessions
# ---------------------------------------------------------------------------

def _hash_refresh_token(token: str) -> str:
    return hashlib.sha256(token.encode("utf-8")).hexdigest()


def _new_refresh_token(db: DBSession, user: User) -> tuple[str, AuthRefreshToken]:
    token = secrets.token_urlsafe(48)
    row = AuthRefreshToken(
        id=uuid.uuid4(),
        user_id=user.id,
        token_hash=_hash_refresh_token(token),
        created_at=datetime.utcnow(),
        expires_at=datetime.utcnow() + timedelta(days=settings.AUTH_REFRESH_TOKEN_TTL_DAYS),
    )
    db.add(row)
    return token, row


def session_payload(user: User, access_token: str, expires_at: int, refresh_token: str) -> Dict[str, Any]:
    """The session the app stores (same shape the app's old Supabase client used)."""
    return {
        "access_token": access_token,
        "refresh_token": refresh_token,
        "token_type": "bearer",
        "expires_in": max(0, expires_at - int(time.time())),
        "expires_at": expires_at,
        "user": {
            "id": str(user.id),
            "email": user.email,
            "name": user.name,
            "created_at": user.created_at.isoformat() if user.created_at else None,
            "user_metadata": {"name": user.name},
        },
    }


def issue_session(db: DBSession, user: User) -> Dict[str, Any]:
    """A new access + refresh token pair for this account. Commits."""
    refresh_token, _ = _new_refresh_token(db, user)
    db.commit()
    db.refresh(user)
    access_token, expires_at = create_access_token(str(user.id), user.email)
    return session_payload(user, access_token, expires_at, refresh_token)


class RefreshError(Exception):
    """The refresh token can't be used: the person has to sign in again."""


def rotate_refresh_token(db: DBSession, refresh_token: str) -> Dict[str, Any]:
    """Exchange a refresh token for a new session. Raises RefreshError."""
    if not refresh_token:
        raise RefreshError("missing")
    row = (
        db.query(AuthRefreshToken)
        .filter(AuthRefreshToken.token_hash == _hash_refresh_token(refresh_token))
        .with_for_update()
        .first()
    )
    if row is None:
        raise RefreshError("unknown")
    now = datetime.utcnow()
    if row.revoked_at is not None:
        if row.replaced_by is None:
            raise RefreshError("signed_out")
        if (now - row.revoked_at).total_seconds() > REUSE_GRACE_SECONDS:
            # Replaced long ago and used again: it may have been copied.
            revoke_all_sessions(db, row.user_id)
            db.commit()
            logger.warning("refresh_token_reuse: all sessions for the account ended")
            raise RefreshError("reused")
        # Replaced moments ago: two refreshes raced, or the reply to the first
        # never reached the app. Hand out a fresh pair instead of signing out.
    elif row.expires_at <= now:
        raise RefreshError("expired")
    user = db.get(User, row.user_id)
    if user is None:
        raise RefreshError("no_account")

    new_token, new_row = _new_refresh_token(db, user)
    if row.revoked_at is None:
        row.revoked_at = now
        row.replaced_by = new_row.id
    db.commit()
    db.refresh(user)
    access_token, expires_at = create_access_token(str(user.id), user.email)
    return session_payload(user, access_token, expires_at, new_token)


def revoke_refresh_token(db: DBSession, refresh_token: Optional[str]) -> None:
    if not refresh_token:
        return
    db.query(AuthRefreshToken).filter(
        AuthRefreshToken.token_hash == _hash_refresh_token(refresh_token),
        AuthRefreshToken.revoked_at.is_(None),
    ).update({AuthRefreshToken.revoked_at: datetime.utcnow()}, synchronize_session=False)
    db.commit()


def revoke_all_sessions(db: DBSession, user_id) -> None:
    db.query(AuthRefreshToken).filter(
        AuthRefreshToken.user_id == user_id,
        AuthRefreshToken.revoked_at.is_(None),
    ).update({AuthRefreshToken.revoked_at: datetime.utcnow()}, synchronize_session=False)


# ---------------------------------------------------------------------------
# Failed sign-in throttling (per server process)
# ---------------------------------------------------------------------------

_FAIL_WINDOW_S = 15 * 60
_failures: Dict[str, list] = {}


def _prune(key: str, now: float) -> list:
    recent = [t for t in _failures.get(key, []) if now - t < _FAIL_WINDOW_S]
    if recent:
        _failures[key] = recent
    else:
        _failures.pop(key, None)
    return recent


def too_many_failures(limits: Dict[str, int]) -> bool:
    """limits maps a key (such as "email:x" or "ip:y") to its allowed failures per window."""
    now = time.monotonic()
    return any(len(_prune(key, now)) >= limit for key, limit in limits.items())


def record_failure(*keys: str) -> None:
    now = time.monotonic()
    for key in keys:
        _prune(key, now)
        _failures.setdefault(key, []).append(now)


def clear_failures(*keys: str) -> None:
    for key in keys:
        _failures.pop(key, None)


# ---------------------------------------------------------------------------
# Password reset codes (sent by email)
# ---------------------------------------------------------------------------

RESET_CODE_MINUTES = 30
RESET_CODE_MAX_TRIES = 5
RESET_CODES_PER_DAY = 6


def _reset_code_hash(user_id, code: str) -> str:
    message = f"password-reset:{user_id}:{code}".encode()
    return hmac.new(signing_key().encode(), message, hashlib.sha256).hexdigest()


def start_password_reset(db: DBSession, user: User) -> bool:
    """
    Makes a new code for this account and queues the email with it. Earlier codes stop working.
    Returns False (and sends nothing) when this account already had RESET_CODES_PER_DAY codes today.
    """
    now = datetime.utcnow()
    today = db.query(func.count(PasswordResetCode.id)).filter(
        PasswordResetCode.user_id == user.id,
        PasswordResetCode.created_at >= now - timedelta(days=1),
    ).scalar()
    if today >= RESET_CODES_PER_DAY:
        logger.info("password_reset_daily_limit")
        return False
    db.query(PasswordResetCode).filter(
        PasswordResetCode.user_id == user.id, PasswordResetCode.used_at.is_(None)
    ).update({PasswordResetCode.used_at: now}, synchronize_session=False)
    code = f"{secrets.randbelow(10 ** 6):06d}"
    expires_at = now + timedelta(minutes=RESET_CODE_MINUTES)
    db.add(PasswordResetCode(
        id=uuid.uuid4(), user_id=user.id, code_hash=_reset_code_hash(user.id, code),
        attempts=0, created_at=now, expires_at=expires_at,
    ))
    mail.queue_password_reset(db, user=user, code=code, expires_at=expires_at)
    return True


def use_password_reset_code(db: DBSession, user: User, code: str) -> bool:
    """True, and the code is used up, when code is this account's current unexpired code."""
    now = datetime.utcnow()
    row = db.query(PasswordResetCode).filter(
        PasswordResetCode.user_id == user.id,
        PasswordResetCode.used_at.is_(None),
        PasswordResetCode.expires_at > now,
    ).order_by(PasswordResetCode.created_at.desc()).first()
    if row is None or row.attempts >= RESET_CODE_MAX_TRIES:
        return False
    if not (len(code) == 6 and code.isdigit()) or not hmac.compare_digest(row.code_hash, _reset_code_hash(user.id, code)):
        row.attempts += 1
        return False
    row.used_at = now
    return True
