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
from app.services import auth_service, mail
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
    "has private conversations in it. To reopen it, choose \"Forgot your password?\" on the sign-in "
    "screen: we'll email you a code."
)
WRONG_CREDENTIALS = "That email and password don't match."
TOO_MANY = "Too many attempts. Please wait a few minutes and try again."
SIGN_IN_AGAIN = "Please sign in again."
RESET_SENT = "If there's an account for that email, we've sent it a 6-digit code. It works for 30 minutes."
RESET_BAD_CODE = "That code isn't right or has run out. Check the newest email from Thirdwheel, or ask for a new code."
MAIL_UNAVAILABLE = "Thirdwheel can't send emails right now. Please try again later."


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


class PasswordResetRequest(BaseModel):
    email: str


class PasswordResetConfirm(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    email: str
    code: str
    new_password: str = Field(alias="newPassword")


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


@router.post("/password-reset/request")
async def request_password_reset(body: PasswordResetRequest, request: Request, db: Session = Depends(get_db)):
    """
    Emails a 6-digit code for choosing a new password. The answer is the same whether or not
    the email has an account, so it can't be used to find out who uses Thirdwheel.
    """
    email = normalize_email(body.email or "")
    if len(email) > 254 or not _EMAIL.match(email):
        raise _bad_request("Enter a valid email address.")
    if not mail.enabled():
        raise HTTPException(status_code=status.HTTP_503_SERVICE_UNAVAILABLE, detail=MAIL_UNAVAILABLE)
    # The throttle counts requests here, not failures: 3 per email and 10 per network every 15 minutes.
    email_key, ip_key = f"reset-request:{email}", f"reset-request-ip:{_client_ip(request)}"
    if auth_service.too_many_failures({email_key: 3, ip_key: 10}):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=TOO_MANY)
    auth_service.record_failure(email_key, ip_key)

    user = auth_service.find_user_by_email(db, email)
    if user is not None and auth_service.start_password_reset(db, user):
        db.commit()
        mail.wake()
        logger.info("password_reset_code_queued")
    return {"ok": True, "message": RESET_SENT}


@router.post("/password-reset/confirm")
async def confirm_password_reset(body: PasswordResetConfirm, request: Request, db: Session = Depends(get_db)):
    """Checks the emailed code, sets the new password, signs out other devices and signs this one in."""
    email = normalize_email(body.email or "")
    code = "".join((body.code or "").split())
    email_key, ip_key = f"reset-code:{email}", f"reset-code-ip:{_client_ip(request)}"
    if auth_service.too_many_failures({email_key: 10, ip_key: 50}):
        raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=TOO_MANY)
    problem = auth_service.password_problem(body.new_password)
    if problem:
        raise _bad_request(problem)

    user = auth_service.find_user_by_email(db, email) if email else None
    if user is None or not auth_service.use_password_reset_code(db, user, code):
        auth_service.record_failure(email_key, ip_key)
        db.commit()  # keeps the code's count of wrong tries
        raise _bad_request(RESET_BAD_CODE)

    user.password_hash = auth_service.hash_password(body.new_password)
    auth_service.revoke_all_sessions(db, user.id)
    session = auth_service.issue_session(db, user)
    auth_service.clear_failures(email_key, f"email:{email}")
    logger.info("password_reset_done")
    return session
