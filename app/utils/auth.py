"""
Authentication utilities.

Accounts live in this database: people sign up and sign in with an email and
a password (app/api/routes/auth.py), and get a short-lived access token (a
JWT signed here, HS256) plus a refresh token. This module creates and checks
the access tokens and provides the FastAPI dependencies routes use.
"""

import secrets
import time
import uuid
from typing import Optional

from fastapi import Depends, HTTPException, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from jose import JWTError, jwt

from app.config.settings import settings
from app.utils.logger import get_logger

logger = get_logger(__name__)

# HTTP Bearer scheme for extracting tokens from the Authorization header
security = HTTPBearer()

TOKEN_ISSUER = "thirdwheel"
TOKEN_AUDIENCE = "authenticated"
TOKEN_ALGORITHM = "HS256"

_dev_signing_key: Optional[str] = None


def signing_key() -> str:
    """
    The key that signs and checks access tokens.

    AUTH_JWT_SECRET when set; otherwise the old SUPABASE_JWT_SECRET value (a
    long random secret already configured in production). Outside production
    a per-process random key is used when neither is set.
    """
    global _dev_signing_key
    key = settings.AUTH_JWT_SECRET or settings.SUPABASE_JWT_SECRET
    if key:
        return key
    if (settings.ENVIRONMENT or "").lower() == "production":
        logger.error("auth_signing_key_missing: set AUTH_JWT_SECRET")
        raise HTTPException(
            status_code=status.HTTP_503_SERVICE_UNAVAILABLE,
            detail="Sign-in isn't configured on the server yet.",
        )
    if _dev_signing_key is None:
        logger.warning("No AUTH_JWT_SECRET set: using a temporary key (tokens end when the server restarts)")
        _dev_signing_key = secrets.token_urlsafe(48)
    return _dev_signing_key


def create_access_token(user_id: str, email: str, ttl_seconds: Optional[int] = None) -> tuple[str, int]:
    """Return (token, expires_at as Unix seconds)."""
    now = int(time.time())
    expires_at = now + int(ttl_seconds or settings.AUTH_ACCESS_TOKEN_TTL_SECONDS)
    payload = {
        "sub": str(user_id),
        "email": email,
        "aud": TOKEN_AUDIENCE,
        "iss": TOKEN_ISSUER,
        "iat": now,
        "exp": expires_at,
        "jti": uuid.uuid4().hex,
    }
    return jwt.encode(payload, signing_key(), algorithm=TOKEN_ALGORITHM), expires_at


def verify_token(token: str) -> dict:
    """
    Verify and decode an access token issued by this server.

    Raises HTTPException(401) if the token is invalid, expired, or wasn't
    issued here (tokens minted elsewhere with the same key, such as Supabase's
    own, carry a different issuer and are refused).
    """
    try:
        header = jwt.get_unverified_header(token)
        if header.get("alg") != TOKEN_ALGORITHM:
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Invalid authentication credentials",
            )
        payload = jwt.decode(
            token,
            signing_key(),
            algorithms=[TOKEN_ALGORITHM],
            audience=TOKEN_AUDIENCE,
            issuer=TOKEN_ISSUER,
        )
        return payload
    except HTTPException:
        raise
    except JWTError as e:
        logger.info("jwt_verification_failed reason=%s", type(e).__name__)
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid authentication credentials",
        )


def get_user_from_token(token: str) -> str:
    """Return the user id (UUID string) from a valid access token."""
    payload = verify_token(token)
    user_id = payload.get("sub")
    if not user_id:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Token missing user ID",
        )
    return user_id


# FastAPI dependencies for route protection

async def get_current_user(
    credentials: HTTPAuthorizationCredentials = Depends(security)
) -> str:
    """The signed-in user's id, from the Bearer access token (401 otherwise)."""
    try:
        return get_user_from_token(credentials.credentials)
    except HTTPException as e:
        logger.info("get_current_user: authentication failed: %s", e.detail)
        raise


async def get_current_user_optional(
    credentials: Optional[HTTPAuthorizationCredentials] = Depends(HTTPBearer(auto_error=False))
) -> Optional[str]:
    """The user id when a valid token is sent, otherwise None."""
    if not credentials:
        return None
    try:
        return get_user_from_token(credentials.credentials)
    except HTTPException:
        return None
