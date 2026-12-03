"""
Sign-up and sign-in.

Accounts live in this database. Every endpoint returns a session shaped the
way the app stores it: access_token, refresh_token, expires_at, user.
"""

import re
import uuid
from typing import Optional

from fastapi import APIRouter, Depends, HTTPException, Request, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.exc import IntegrityError
from sqlalchemy.orm import Session

from app.db.database import get_db
from app.db.models import User
from app.services import auth_service
from app.services.invitation_service import normalize_email
from app.utils.auth import get_current_user
from app.utils.logger import get_logger

logger = get_logger(__name__)
router = APIRouter()

_EMAIL = re.compile(r"^[^@\s]+@[^@\s]+\.[^@\s]+$")
MAX_NAME_LENGTH = 100

ALREADY_REGISTERED = "An account with this email is already registered. Please sign in instead."
LEGACY_ACCOUNT = (
    "There's an account for this email from before Thirdwheel changed how sign-in works, and it "
    "has private conversations in it, so it can't be reopened with a new password here. Please use "
    "a different email for now."
)
WRONG_CREDENTIALS = "That email and password don't match."
TOO_MANY = "Too many attempts. Please wait a few minutes and try again."
SIGN_IN_AGAIN = "Please sign in again."


class SignupRequest(BaseModel):
    email: str
    password: str
    name: str


class LoginRequest(BaseModel):
    email: str
    password: str


class RefreshRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    refresh_token: str = Field(alias="refreshToken")


class LogoutRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    refresh_token: Optional[str] = Field(default=None, alias="refreshToken")


class ChangePasswordRequest(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    new_password: str = Field(alias="newPassword")
    current_password: Optional[str] = Field(default=None, alias="currentPassword")


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        return forwarded.split(",")[0].strip()
    return request.client.host if request.client else "unknown"


def _bad_request(detail: str) -> HTTPException:
    return HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=detail)


@router.post("/signup")
async def signup(body: SignupRequest, db: Session = Depends(get_db)):
    """Create an account and return a session."""
    email = normalize_email(body.email or "")
    name = (body.name or "").strip()[:MAX_NAME_LENGTH]
    if len(email) > 254 or not _EMAIL.match(email):
        raise _bad_request("Enter a valid email address.")
    if not name:
        raise _bad_request("Enter your name.")
    problem = auth_service.password_problem(body.password)
    if problem:
        raise _bad_request(problem)

    existing = auth_service.find_user_by_email(db, email)
    if existing is not None:
        if existing.password_hash:
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=ALREADY_REGISTERED)
        if auth_service.has_private_data(db, existing):
            raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=LEGACY_ACCOUNT)
        # An account from before sign-in moved here that holds nothing yet:
        # there is nothing to protect, so this person can set it up.
        existing.name = name
        existing.password_hash = auth_service.hash_password(body.password)
        user = existing
    else:
        user = User(
            id=uuid.uuid4(),
            email=email,
            name=name,
            password_hash=auth_service.hash_password(body.password),
        )
        db.add(user)
    try:
        db.flush()
    except IntegrityError:
        db.rollback()
        raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=ALREADY_REGISTERED)
    session = auth_service.issue_session(db, user)
    logger.info("account_created")
    return session


@router.post("/login")
async def login(body: LoginRequest, request: Request, db: Session = Depends(get_db)):
    """Check an email and password and return a session."""
    email = normalize_email(body.email or "")
    password = body.password or ""
    email_key, ip_key = f"email:{email}", f"ip:{_client_ip(request)}"
    if auth_service.too_many_failures({email_key: 10, ip_key: 50}):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=TOO_MANY)

    user = auth_service.find_user_by_email(db, email) if email else None
    if user is None or not user.password_hash:
        auth_service.burn_password_check(password)
        auth_service.record_failure(email_key, ip_key)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=WRONG_CREDENTIALS)
    if not auth_service.verify_password(password, user.password_hash):
        auth_service.record_failure(email_key, ip_key)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=WRONG_CREDENTIALS)

    auth_service.clear_failures(email_key)
    return auth_service.issue_session(db, user)


@router.post("/refresh")
async def refresh(body: RefreshRequest, db: Session = Depends(get_db)):
    """Exchange a refresh token for a new session (the old token stops working)."""
    try:
        return auth_service.rotate_refresh_token(db, body.refresh_token)
    except auth_service.RefreshError as e:
        logger.info("refresh_refused reason=%s", e)
        raise HTTPException(status_code=status.HTTP_401_UNAUTHORIZED, detail=SIGN_IN_AGAIN)


@router.post("/logout")
async def logout(body: LogoutRequest, db: Session = Depends(get_db)):
    """End this device's session. Always succeeds."""
    auth_service.revoke_refresh_token(db, body.refresh_token)
    return {"ok": True}


@router.post("/password")
async def change_password(
    body: ChangePasswordRequest,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    """Set a new password. Other devices are signed out; this one gets a new session."""
    user = db.get(User, uuid.UUID(current_user_id))
    if user is None:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Account not found")
    problem = auth_service.password_problem(body.new_password)
    if problem:
        raise _bad_request(problem)
    if (
        body.current_password is not None
        and user.password_hash
        and not auth_service.verify_password(body.current_password, user.password_hash)
    ):
        raise _bad_request("Your current password isn't right.")
    user.password_hash = auth_service.hash_password(body.new_password)
    auth_service.revoke_all_sessions(db, user.id)
    return auth_service.issue_session(db, user)
