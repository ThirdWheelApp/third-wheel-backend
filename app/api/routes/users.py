"""
User API Routes
"""

from fastapi import APIRouter, Depends, HTTPException, status, Request
from sqlalchemy.orm import Session
from sqlalchemy import text
from typing import Optional
import httpx
from app.db.database import get_db
from app.db.models import User
from app.schemas.schemas import UserCreate, UserResponse, InvitePartnerRequest, InvitePartnerResponse
from app.utils.auth import get_current_user, get_current_user_optional
from app.utils.supabase_admin import delete_auth_user, invite_user_by_email, is_admin_configured
from app.utils.logger import get_logger
from app.config.settings import settings
from app.services.invitation_service import create_or_reuse_pending_relationship, normalize_email
import uuid
from urllib.parse import parse_qsl, urlencode, urlparse, urlunparse

logger = get_logger(__name__)

router = APIRouter()


def _is_allowed_invite_redirect(url: Optional[str]) -> bool:
    """Allow http(s) web URLs and the native thirdwheel deep link scheme."""
    if not url:
        return False
    normalized = url.strip().lower()
    return normalized.startswith("http://") or normalized.startswith("https://") or normalized.startswith("thirdwheel://")


def _build_canonical_invite_redirect(
    base_redirect: str,
    invited_email: str,
    inviter_email: Optional[str],
    inviter_name: str,
    inviter_id: str,
    group_id: Optional[str] = None,
    relationship_type: Optional[str] = None,
    is_long_distance: Optional[bool] = None,
) -> str:
    """
    Normalize invite redirects so invitees always land in onboarding with prefilled context.

    This avoids ambiguous root redirects (e.g. http://localhost:8081) that can drop users on login.
    """
    invite_params = {
        "mode": "invite",
        "email": invited_email.lower(),
        "inviterName": inviter_name,
        "invitedBy": inviter_id,
    }
    if group_id:
        invite_params["groupId"] = group_id
    if inviter_email:
        invite_params["partnerEmail"] = inviter_email.lower()
    if relationship_type:
        invite_params["relationshipType"] = relationship_type
    if is_long_distance is not None:
        invite_params["isLongDistance"] = "true" if is_long_distance else "false"

    parsed = urlparse(base_redirect)

    if parsed.scheme == "thirdwheel":
        return f"thirdwheel://onboarding?{urlencode(invite_params)}"

    existing_query = dict(parse_qsl(parsed.query, keep_blank_values=True))
    existing_query.update(invite_params)
    return urlunparse((
        parsed.scheme,
        parsed.netloc,
        "/onboarding",
        "",
        urlencode(existing_query),
        "",
    ))


@router.post("/initialize", response_model=UserResponse)
async def initialize_user(
    user_data: UserCreate,
    request: Request,
    db: Session = Depends(get_db)
):
    """
    Initialize user after Supabase signup.

    Called by frontend after supabase.auth.signUp().
    Creates user record in our database using Supabase user ID as primary key.

    Security model:
    - With a Bearer token (current app): the token's subject must equal
      supabaseUserId, and an existing account under the same email is only
      moved to the new id when the token's email claim matches.
    - Without a token (older app builds, or right after signup when email
      confirmation is pending): only brand-new accounts can be created. An
      existing account is never re-pointed to a caller-supplied id, which
      previously allowed taking over anyone's account knowing only their email.
    """
    from app.utils.auth import verify_token

    if not user_data.supabase_user_id:
        raise HTTPException(status_code=400, detail="supabase_user_id is required")
    try:
        requested_id = uuid.UUID(user_data.supabase_user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid supabase_user_id")

    token_payload = None
    auth_header = request.headers.get("authorization") or ""
    if auth_header.lower().startswith("bearer "):
        token_payload = verify_token(auth_header.split(" ", 1)[1].strip())
        if token_payload.get("sub") != str(requested_id):
            raise HTTPException(status_code=403, detail="Token does not match this account")
    token_email = normalize_email(token_payload.get("email")) if token_payload and token_payload.get("email") else None
    requested_email = normalize_email(user_data.email)

    # Check if user already exists (by Supabase ID)
    existing = db.query(User).filter(User.id == requested_id).first()

    if existing:
        if token_payload is None and normalize_email(existing.email) != requested_email:
            raise HTTPException(status_code=409, detail="Account already initialized")
        return existing

    # Also check by email (handles re-signup with new Supabase ID)
    existing_by_email = db.query(User).filter(
        User.email == user_data.email
    ).first()

    if existing_by_email and (token_email is None or token_email != normalize_email(existing_by_email.email)):
        logger.warning("Refusing to re-point an existing account without a matching verified email")
        raise HTTPException(
            status_code=409,
            detail="An account with this email already exists. Please log in.",
        )

    if existing_by_email:
        # User re-signed up with new Supabase account - migrate their ID
        new_id = uuid.UUID(user_data.supabase_user_id)
        if existing_by_email.id != new_id:
            old_id = existing_by_email.id
            logger.warning(
                "User email already exists with different ID; migrating user ID "
                f"old_id={old_id} new_id={new_id}"
            )

            # Update array references that are not covered by FK cascades.
            db.execute(
                text(
                    """
                    UPDATE sessions
                    SET participants = array_replace(participants, :old_id, :new_id)
                    WHERE :old_id = ANY(participants)
                    """
                ),
                {"old_id": old_id, "new_id": new_id},
            )

            existing_by_email.id = new_id

        existing_by_email.name = user_data.name  # Update name too in case it changed
        db.commit()
        db.refresh(existing_by_email)
        return existing_by_email

    # Create new user with Supabase UUID as primary key
    user = User(
        id=uuid.UUID(user_data.supabase_user_id),  # Use Supabase ID as primary key
        email=user_data.email,
        name=user_data.name
    )

    db.add(user)
    db.commit()
    db.refresh(user)

    return user


@router.get("/me", response_model=UserResponse)
async def get_current_user_profile(
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get current authenticated user's profile.

    Extracts user ID from JWT token and returns their profile.
    """
    from app.db.models import Session as SessionModel, UserProfile

    user_uuid = uuid.UUID(current_user_id)
    user = db.query(User).filter(User.id == user_uuid).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User profile not found. Please initialize your account."
        )

    # Intake is done once its answers are saved. People who used the app
    # before intake was saved server-side (they have sessions) count as done.
    profile = db.query(UserProfile).filter(UserProfile.user_id == user_uuid).first()
    intake_done = bool(((profile.data or {}).get("intake") or {}).get("completed_at")) if profile else False
    if not intake_done:
        intake_done = db.query(SessionModel.id).filter(SessionModel.participants.any(user_uuid)).first() is not None

    response = UserResponse.model_validate(user)
    response.has_completed_intake = intake_done
    return response


@router.patch("/me", response_model=UserResponse)
async def update_my_profile(
    payload: dict,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Update the current user's display name (what the counselor and partner see)."""
    name = " ".join(str((payload or {}).get("name") or "").split())
    if not name or len(name) > 60:
        raise HTTPException(status_code=422, detail="Please enter a name between 1 and 60 characters.")
    user = db.query(User).filter(User.id == uuid.UUID(current_user_id)).first()
    if not user:
        raise HTTPException(status_code=404, detail="User profile not found. Please initialize your account.")
    user.name = name
    db.commit()
    db.refresh(user)
    return await get_current_user_profile(current_user_id=current_user_id, db=db)


INTAKE_FIELDS = ("why_here", "relationship", "partner", "goals")
SAFETY_SCREEN_VALUES = {"no", "sometimes", "yes", "skip"}


@router.post("/me/intake")
async def save_intake(
    payload: dict,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Save the onboarding intake answers to the person's private profile so the
    counselor can use them, and return a short genuine reflection.

    Body: {"answers": {"why_here", "relationship", "partner", "goals",
           "safety_screen": "no" | "sometimes" | "yes" | "skip"}}
    """
    from datetime import datetime as _dt

    from app.db.models import UserProfile
    from app.llm import LLMError, complete_text
    from app.therapy.prompts import INTAKE_REFLECTION_SYSTEM
    from app.therapy.safety import RiskAssessment, resource_card

    answers = (payload or {}).get("answers") or {}
    intake = {}
    for key in INTAKE_FIELDS:
        value = str(answers.get(key) or "").strip()
        if value:
            intake[key] = value[:2000]
    screen = str(answers.get("safety_screen") or "").strip().lower()
    if screen in SAFETY_SCREEN_VALUES:
        intake["safety_screen"] = screen
    intake["completed_at"] = _dt.utcnow().isoformat()

    user_uuid = uuid.UUID(current_user_id)
    user = db.query(User).filter(User.id == user_uuid).first()
    if not user:
        raise HTTPException(status_code=404, detail="User profile not found. Please initialize your account.")

    profile = db.query(UserProfile).filter(UserProfile.user_id == user_uuid).first()
    if profile is None:
        profile = UserProfile(user_id=user_uuid, data={"intake": intake})
        db.add(profile)
    else:
        profile.data = {**(profile.data or {}), "intake": intake}
    db.commit()

    reflection = None
    answer_text = "\n".join(f"{k}: {v}" for k, v in intake.items() if k != "completed_at")
    try:
        result = await complete_text(
            purpose="intake_reflection",
            system=INTAKE_REFLECTION_SYSTEM,
            messages=[{"role": "user", "content": f"Name: {user.name}\n\nIntake answers:\n{answer_text}"}],
            max_tokens=1500,
            effort="low",
            cache=False,
            timeout=18.0,
            max_retries=1,
        )
        reflection = result.text.strip() or None
    except LLMError:
        logger.warning("intake_reflection_failed")
    if not reflection:
        # The model was busy or failed: still answer the person, plainly.
        reflection = (
            "Thank you for telling me all of that. It helps me understand where you're starting from. "
            "Whenever you're ready, open a private session and we'll start wherever feels right."
        )

    safety = None
    if intake.get("safety_screen") in {"sometimes", "yes"}:
        safety = resource_card(RiskAssessment(level="moderate", categories=["intimate_partner_violence"]))
    return {"saved": True, "reflection": reflection, "safetyResources": safety}


@router.delete("/me/memory")
async def forget_my_memory(
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Erase what the counselor remembers privately about the current user:
    their profile (including intake), their private session recaps, older
    private notes, and pacing guidance derived from their private sessions.
    Shared records from joint sessions belong to both partners and are kept.
    """
    from app.db.models import JointGuidanceContext, PrivateUserContext, SessionSummary, UserProfile

    user_uuid = uuid.UUID(current_user_id)
    removed = {
        "profile": db.query(UserProfile).filter(UserProfile.user_id == user_uuid).delete(),
        "private_recaps": db.query(SessionSummary).filter(
            SessionSummary.user_id == user_uuid, SessionSummary.scope == "private"
        ).delete(),
        "legacy_notes": db.query(PrivateUserContext).filter(PrivateUserContext.user_id == user_uuid).delete(),
        "joint_guidance": db.query(JointGuidanceContext).filter(
            JointGuidanceContext.subject_user_id == user_uuid
        ).delete(),
    }
    # Only the date of the erase is kept, so the guide can say honestly that it
    # is starting fresh because they cleared their notes.
    from datetime import datetime as _dt
    db.add(UserProfile(user_id=user_uuid, data={"memory_erased_at": _dt.utcnow().isoformat()}))
    db.commit()
    return {"forgotten": True, "removed": removed}


@router.delete("/me")
async def delete_my_account(
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Permanently delete the current user's account and data.

    - Their private sessions, with messages, recaps, notes and safety records.
    - Every relationship they belong to, with its joint sessions, practices and
      shared memory: those transcripts contain their words. The partner's own
      private sessions are detached first and kept.
    - Their profile, notifications and the counselor's memory of them.
    - Their sign-in, when the server has Supabase admin access.
    """
    from sqlalchemy import or_

    from app.db.models import (
        CheckIn,
        Group,
        LLMCall,
        Session as SessionModel,
        SessionSummary,
    )

    user_uuid = uuid.UUID(current_user_id)
    user = db.query(User).filter(User.id == user_uuid).first()
    if not user:
        # Nothing left on our side; still try to remove the sign-in.
        return {"deleted": True, "signInRemoved": await delete_auth_user(current_user_id)}

    groups = db.query(Group).filter(
        or_(Group.partner1_id == user_uuid, Group.partner2_id == user_uuid)
    ).all()
    group_ids = [group.id for group in groups]

    if group_ids:
        # The partner's private sessions and recaps belong to them.
        db.query(SessionModel).filter(
            SessionModel.group_id.in_(group_ids),
            SessionModel.type == "private",
            SessionModel.created_by != user_uuid,
        ).update({SessionModel.group_id: None}, synchronize_session=False)
        db.query(SessionSummary).filter(
            SessionSummary.group_id.in_(group_ids),
            SessionSummary.scope == "private",
            or_(SessionSummary.user_id.is_(None), SessionSummary.user_id != user_uuid),
        ).update({SessionSummary.group_id: None}, synchronize_session=False)

    session_filter = SessionModel.created_by == user_uuid
    if group_ids:
        session_filter = or_(session_filter, SessionModel.group_id.in_(group_ids))
    session_ids = [row[0] for row in db.query(SessionModel.id).filter(session_filter).all()]

    if session_ids:
        # Older call logs kept short prompt previews; remove them with the sessions.
        db.query(LLMCall).filter(LLMCall.session_id.in_(session_ids)).delete(synchronize_session=False)
        db.query(CheckIn).filter(CheckIn.created_from_session.in_(session_ids)).update(
            {CheckIn.created_from_session: None}, synchronize_session=False
        )
        # Messages, notes, recaps and safety records go with their session.
        db.query(SessionModel).filter(SessionModel.id.in_(session_ids)).delete(synchronize_session=False)

    for group in groups:
        db.delete(group)
    db.flush()
    db.query(User).filter(User.id == user_uuid).delete(synchronize_session=False)
    db.commit()

    sign_in_removed = await delete_auth_user(current_user_id)
    logger.info(
        "account_deleted sessions=%s relationships=%s sign_in_removed=%s",
        len(session_ids), len(group_ids), sign_in_removed,
    )
    return {"deleted": True, "signInRemoved": sign_in_removed}


@router.get("/{user_id}", response_model=UserResponse)
async def get_user(
    user_id: str,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get user by ID. Only the user themself or someone in a relationship
    with them can read their profile.
    """
    from app.db.models import Group

    try:
        target_uuid = uuid.UUID(user_id)
        current_uuid = uuid.UUID(current_user_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid user id")

    user = db.query(User).filter(User.id == target_uuid).first()

    if not user:
        raise HTTPException(
            status_code=status.HTTP_404_NOT_FOUND,
            detail="User not found"
        )

    if target_uuid != current_uuid:
        shares_group = db.query(Group.id).filter(
            ((Group.partner1_id == current_uuid) & (Group.partner2_id == target_uuid))
            | ((Group.partner1_id == target_uuid) & (Group.partner2_id == current_uuid))
        ).first()
        if not shares_group:
            raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="User not found")

    return user


@router.post("/invite-partner", response_model=InvitePartnerResponse)
async def invite_partner(
    request: Request,
    invite_data: InvitePartnerRequest,
    current_user_id: Optional[str] = Depends(get_current_user_optional),
    db: Session = Depends(get_db)
):
    """
    Send partner invitation email via Supabase.

    Uses Supabase's inviteUserByEmail API to send an invitation email
    to the partner. The partner will receive an email with a link to
    sign up for the app.

    Authentication is optional:
    - If authenticated: Uses current_user_id from token
    - If not authenticated: Uses inviter_user_id from request body (for onboarding flow)

    Requires SUPABASE_SERVICE_ROLE_KEY when INVITE_EMAIL_DELIVERY_ENABLED=true.
    """
    logger.info(f"Partner invitation request: partner_email={invite_data.partner_email}, "
                f"authenticated_user={current_user_id}, "
                f"inviter_user_id_from_body={invite_data.inviter_user_id}")

    # Determine the inviter user ID
    # Priority: authenticated user > body parameter
    inviter_id = current_user_id or invite_data.inviter_user_id

    if not inviter_id:
        logger.warning("Partner invitation failed: No user ID provided (neither auth nor body)")
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="User ID is required. Provide authentication or inviterUserId in body."
        )

    # Get inviter user details from our DB; this is required so the backend can
    # own pending relationship state before any email is delivered.
    inviter_email = invite_data.inviter_email
    try:
        inviter = db.query(User).filter(User.id == uuid.UUID(inviter_id)).first()
    except ValueError:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Invalid inviter user ID")

    if not inviter:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Inviter user not found")

    if not current_user_id:
        # Unauthenticated invites exist only for the signup flow, before the
        # new user has a session. Limit them to that window so nobody can
        # attach a stranger's account to a relationship they control.
        from sqlalchemy import func, text as sql_text
        from app.db.models import Group

        # Compare in the database: created_at is set by the database clock.
        created_recently = db.query(User.id).filter(
            User.id == inviter.id,
            User.created_at >= func.now() - sql_text("interval '2 hours'"),
        ).first() is not None
        has_relationship = db.query(Group.id).filter(
            (Group.partner1_id == inviter.id) | (Group.partner2_id == inviter.id),
            Group.status == "active",
        ).first() is not None
        body_email_matches = bool(invite_data.inviter_email) and (
            normalize_email(str(invite_data.inviter_email)) == normalize_email(inviter.email)
        )
        if not (created_recently and not has_relationship and body_email_matches):
            raise HTTPException(
                status_code=status.HTTP_401_UNAUTHORIZED,
                detail="Please sign in to invite your partner.",
            )

    inviter_name = inviter.name or invite_data.inviter_name
    inviter_email = inviter.email if inviter else inviter_email

    if normalize_email(str(invite_data.partner_email)) == normalize_email(inviter.email):
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail="Cannot invite yourself")

    group = create_or_reuse_pending_relationship(
        db,
        inviter=inviter,
        invited_email=str(invite_data.partner_email),
        relationship_type=invite_data.relationship_type,
        relationship_description=invite_data.relationship_description,
        is_long_distance=invite_data.is_long_distance,
    )
    db.commit()
    db.refresh(group)

    try:
        # Redirect priority:
        # 1) Client-provided redirectTo (e.g., web origin from frontend)
        # 2) Explicit configured URL (recommended for production)
        # 3) Request origin (useful for local web testing)
        # 4) Native deep link fallback
        request_origin = request.headers.get("origin")
        redirect_to = (
            invite_data.redirect_to
            if _is_allowed_invite_redirect(invite_data.redirect_to)
            else None
        )
        if not redirect_to and _is_allowed_invite_redirect(settings.INVITE_REDIRECT_URL):
            redirect_to = settings.INVITE_REDIRECT_URL
        if not redirect_to and _is_allowed_invite_redirect(request_origin):
            redirect_to = request_origin
        if not _is_allowed_invite_redirect(redirect_to):
            redirect_to = "thirdwheel://signup"
        redirect_to = _build_canonical_invite_redirect(
            base_redirect=redirect_to,
            invited_email=str(invite_data.partner_email),
            inviter_email=inviter_email,
            inviter_name=inviter_name,
            inviter_id=inviter_id,
            group_id=str(group.id),
            relationship_type=group.relationship_type,
            is_long_distance=group.is_long_distance,
        )

        if settings.INVITE_EMAIL_DELIVERY_ENABLED:
            if not is_admin_configured():
                logger.error("Partner invitation failed: SUPABASE_SERVICE_ROLE_KEY not configured")
                raise HTTPException(
                    status_code=status.HTTP_501_NOT_IMPLEMENTED,
                    detail="Partner invitation feature is not configured. Please set SUPABASE_SERVICE_ROLE_KEY."
                )

            # Send invitation using direct HTTP call to Supabase Admin API.
            # This avoids dependency issues with the supabase-py client.
            await invite_user_by_email(
                email=invite_data.partner_email,
                redirect_to=redirect_to,
                data={
                    "invited_by": inviter_id,
                    "inviter_name": inviter_name,
                    "inviter_email": inviter_email,
                    "group_id": str(group.id),
                    "relationship_type": group.relationship_type,
                    "relationship_description": group.relationship_description,
                    "is_long_distance": group.is_long_distance,
                    "needs_onboarding": True,
                }
            )
        else:
            logger.info("Invite email delivery disabled; returning invite URL without sending email")

        logger.info(f"Partner invitation sent successfully to {invite_data.partner_email} by user {inviter_id}")

        return InvitePartnerResponse(
            success=True,
            message=f"Invitation prepared for {invite_data.partner_email}",
            group_id=group.id,
            invite_url=redirect_to,
        )

    except httpx.HTTPStatusError as e:
        # Surface actionable errors from Supabase instead of collapsing into HTTP 500.
        upstream_status = e.response.status_code if e.response else status.HTTP_502_BAD_GATEWAY
        upstream_body = e.response.text if e.response else str(e)
        normalized_body = upstream_body.lower()

        if upstream_status == status.HTTP_429_TOO_MANY_REQUESTS:
            detail = "Invite rate limit reached. Please wait a few minutes and try again."
            raise HTTPException(status_code=status.HTTP_429_TOO_MANY_REQUESTS, detail=detail)

        if upstream_status == status.HTTP_422_UNPROCESSABLE_ENTITY:
            if "already" in normalized_body and ("registered" in normalized_body or "invited" in normalized_body):
                detail = "This partner has already been invited or already has an account."
                raise HTTPException(status_code=status.HTTP_409_CONFLICT, detail=detail)

            detail = (
                "Invite configuration is invalid. Check Supabase Auth URL configuration "
                "(Site URL and redirect allowlist)."
            )
            raise HTTPException(status_code=status.HTTP_422_UNPROCESSABLE_ENTITY, detail=detail)

        raise HTTPException(
            status_code=status.HTTP_502_BAD_GATEWAY,
            detail=f"Invite provider error ({upstream_status}). Please try again."
        )

    except HTTPException:
        raise

    except Exception as e:
        logger.error(f"Failed to send partner invitation: {e}", exc_info=True)
        raise HTTPException(
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            detail=f"Failed to send invitation: {str(e)}"
        )
