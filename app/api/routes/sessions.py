"""
Session API Routes
"""

from fastapi import APIRouter, BackgroundTasks, Depends, HTTPException
from sqlalchemy.orm import Session
from app.db.database import get_db, SessionLocal
from app.db.models import Session as SessionModel, Message, Group, User, SessionSummary
from app.services.session_service import SessionService
from app.services.notification_service import NotificationService, NotificationType
from app.schemas.schemas import SessionCreate, SessionResponse
from app.utils.auth import get_current_user
from app.utils.logger import get_logger
from app.websocket.manager import manager
from typing import List
import uuid

logger = get_logger(__name__)

router = APIRouter()


def _http_error_from_value_error(error: ValueError) -> HTTPException:
    detail = str(error)
    if "not found" in detail.lower():
        return HTTPException(status_code=404, detail=detail)
    if "not authorized" in detail.lower():
        return HTTPException(status_code=403, detail=detail)
    return HTTPException(status_code=400, detail=detail)


async def process_session_end_background(session_id: str) -> None:
    """
    Finish session processing (recap + memory) after the HTTP response.

    Runs on the main event loop (Starlette awaits async background tasks), so
    the shared async LLM client stays on the loop it was created on.
    """
    db = SessionLocal()
    try:
        result = await SessionService(db).process_ended_session(session_id)
        if result.get("status") == "deleted":
            return  # deleted with its account meanwhile; nobody to tell
        logger.info(f"Background session end processing completed: status={result.get('status')}")
        await manager.broadcast(
            session_id,
            {
                "type": "sessionStatus",
                "sessionId": session_id,
                "status": result.get("status"),
                "endedAt": result.get("ended_at"),
            },
        )
    except Exception as e:
        logger.error(f"Background session end processing failed for {session_id}: {e}", exc_info=True)
    finally:
        db.close()


def _attach_summaries(db: Session, sessions: List[SessionModel]) -> List[dict]:
    """Serialize sessions with their user-facing recap (if one exists)."""
    ids = [s.id for s in sessions]
    rows = db.query(SessionSummary).filter(SessionSummary.session_id.in_(ids)).all() if ids else []
    by_id = {row.session_id: row for row in rows}
    out = []
    for s in sessions:
        payload = SessionResponse.model_validate(s).model_dump(by_alias=True, mode="json")
        row = by_id.get(s.id)
        payload["summary"] = (
            {**(row.data or {}), "scope": row.scope, "createdAt": row.created_at.isoformat() if row.created_at else None}
            if row else None
        )
        out.append(payload)
    return out


async def notify_joint_session_invite(
    db: Session,
    session: SessionModel,
    current_user_id: str
) -> None:
    """Best-effort partner notification for scheduled/waiting joint sessions."""
    if session.type != "joint" or session.status != "scheduled":
        return

    creator = db.query(User).filter(User.id == uuid.UUID(current_user_id)).first()
    creator_name = creator.name if creator else "Your partner"
    notification_service = NotificationService(db)

    for participant_id in session.participants:
        participant_id_str = str(participant_id)
        if participant_id_str == current_user_id:
            continue

        try:
            await notification_service.create_notification(
                user_id=participant_id_str,
                notification_type=NotificationType.JOINT_SESSION_INVITE,
                data={
                    "sessionId": str(session.id),
                    "groupId": str(session.group_id) if session.group_id else None,
                    "createdBy": current_user_id,
                    "createdByName": creator_name,
                    "scheduledFor": session.scheduled_for.isoformat() if session.scheduled_for else None,
                    "message": f"{creator_name} invited you to a joint session",
                },
            )
        except Exception as e:
            logger.warning(f"Failed to notify joint session invitee {participant_id}: {e}")


async def notify_partner_joined_session(
    db: Session,
    session: SessionModel,
    joined_user_id: str
) -> None:
    """Best-effort notification to the creator that the partner joined."""
    if not session.created_by or str(session.created_by) == joined_user_id:
        return

    joined_user = db.query(User).filter(User.id == uuid.UUID(joined_user_id)).first()
    joined_name = joined_user.name if joined_user else "Your partner"

    try:
        await NotificationService(db).create_notification(
            user_id=str(session.created_by),
            notification_type=NotificationType.PARTNER_JOINED_SESSION,
            data={
                "sessionId": str(session.id),
                "groupId": str(session.group_id) if session.group_id else None,
                "joinedBy": joined_user_id,
                "joinedByName": joined_name,
                "message": f"{joined_name} joined your joint session",
            },
        )
    except Exception as e:
        logger.warning(f"Failed to notify session creator {session.created_by}: {e}")


def _parse_uuid_or_400(value: str) -> uuid.UUID:
    try:
        return uuid.UUID(value)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session id")


def _require_joint_gate_open(db: Session, group) -> None:
    """Both partners get the same neutral answer whatever the reason (research/02 section 6.2)."""
    from app.therapy import gate

    status_ = gate.check(db, group)
    if not status_.open:
        raise HTTPException(
            status_code=409,
            detail={"code": "joint_unavailable", "message": gate.CLOSED_MESSAGE},
        )


@router.get("/joint-availability/{group_id}")
async def joint_availability(
    group_id: str,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """Whether this couple can start a joint session now. Identical for both partners."""
    from app.therapy import gate

    group = db.query(Group).filter(Group.id == _parse_uuid_or_400(group_id)).first()
    me = uuid.UUID(current_user_id)
    if not group or me not in {group.partner1_id, group.partner2_id}:
        raise HTTPException(status_code=404, detail="Group not found")
    status_ = gate.check(db, group)
    return {"available": status_.open, "message": status_.message}


@router.post("/", response_model=SessionResponse)
async def create_session(
    session_data: SessionCreate,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Create a new therapy session.

    Requires authentication. Current user will be set as the session creator
    and must be included in the participants list.

    Private sessions can be created without a group_id (solo sessions).
    Joint sessions require a group_id (partner relationship).
    """
    logger.info(f"Session creation request: type={session_data.session_type}, "
                f"group_id={session_data.group_id}, "
                f"user={current_user_id}, "
                f"participants={session_data.participants}")

    if session_data.session_type not in {"private", "joint"}:
        raise HTTPException(
            status_code=400,
            detail="sessionType must be 'private' or 'joint'"
        )

    # Joint sessions require a group/relationship
    if session_data.session_type == "joint" and not session_data.group_id:
        logger.warning(f"Session creation failed: Joint session without group_id")
        raise HTTPException(
            status_code=400,
            detail="Group ID is required for joint sessions"
        )

    if current_user_id not in session_data.participants:
        session_data.participants.append(current_user_id)

    if session_data.group_id:
        try:
            group_uuid = uuid.UUID(session_data.group_id)
            current_user_uuid = uuid.UUID(current_user_id)
        except ValueError:
            raise HTTPException(status_code=400, detail="Invalid group or user ID")

        group = db.query(Group).filter(Group.id == group_uuid).first()
        if not group:
            raise HTTPException(status_code=404, detail="Group not found")
        if group.partner1_id != current_user_uuid and group.partner2_id != current_user_uuid:
            raise HTTPException(status_code=403, detail="Not authorized for this group")

        if session_data.session_type == "private":
            session_data.participants = [current_user_id]
        elif group.status != "active" or not group.partner2_id:
            raise HTTPException(status_code=400, detail="Partner must accept the invite before joint sessions")
        else:
            _require_joint_gate_open(db, group)
            partner_ids = {str(group.partner1_id), str(group.partner2_id)}
            if set(session_data.participants) != partner_ids:
                session_data.participants = list(partner_ids)

    try:
        service = SessionService(db)

        session = service.create_session(
            group_id=session_data.group_id,
            session_type=session_data.session_type,
            created_by=current_user_id,  # Authenticated user
            participants=session_data.participants,
            scheduled_for=session_data.scheduled_for,
            invite_message=session_data.invite_message
        )

        logger.info(f"Session created successfully: id={session.id}, type={session.type}, "
                    f"group_id={session.group_id}, status={session.status}")

        await notify_joint_session_invite(db, session, current_user_id)

        return session

    except Exception as e:
        logger.error(f"Session creation failed: {e}", exc_info=True)
        raise HTTPException(
            status_code=500,
            detail=f"Failed to create session: {str(e)}"
        )


@router.get("/my")
async def get_my_sessions(
    session_type: str = None,
    status: str = None,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    List sessions where current user is a participant.
    """
    current_user_uuid = uuid.UUID(current_user_id)
    query = db.query(SessionModel).filter(
        SessionModel.participants.any(current_user_uuid)
    )

    if session_type:
        query = query.filter(SessionModel.type == session_type)
    if status:
        query = query.filter(SessionModel.status == status)

    sessions = query.order_by(SessionModel.created_at.desc()).all()
    return _attach_summaries(db, sessions)


@router.post("/{session_id}/request-end")
async def request_end_session(
    session_id: str,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    First user requests to end session.

    Requires authentication. User must be a participant in the session.
    """
    service = SessionService(db)
    result = await service.request_end_session(session_id, current_user_id)
    return result


@router.post("/{session_id}/end")
async def end_session(
    session_id: str,
    background_tasks: BackgroundTasks,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Second user confirms ending session.
    Triggers post-session processing.

    Requires authentication. User must be a participant in the session.
    """
    service = SessionService(db)
    try:
        result = await service.end_session(
            session_id,
            current_user_id,
            process_post_session=False
        )
    except ValueError as e:
        raise _http_error_from_value_error(e)

    if result.get("post_processing_required"):
        background_tasks.add_task(process_session_end_background, session_id)

    await manager.broadcast(
        session_id,
        {
            "type": "sessionStatus",
            "sessionId": session_id,
            "status": result.get("status"),
            "endedAt": result.get("ended_at"),
        },
    )

    return result


@router.post("/{session_id}/join", response_model=SessionResponse)
async def join_session(
    session_id: str,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Join a scheduled joint session and activate the shared chat.
    """
    existing = db.query(SessionModel).filter(SessionModel.id == _parse_uuid_or_400(session_id)).first()
    if existing and existing.type == "joint" and existing.group_id:
        group = db.query(Group).filter(Group.id == existing.group_id).first()
        if group:
            _require_joint_gate_open(db, group)
    service = SessionService(db)
    try:
        session = service.join_session(session_id, current_user_id)
    except ValueError as e:
        raise _http_error_from_value_error(e)

    await notify_partner_joined_session(db, session, current_user_id)
    return session


@router.get("/{session_id}")
async def get_session(
    session_id: str,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get session by ID, including its recap when one exists.

    Requires authentication. User must be a participant in the session.
    """
    service = SessionService(db)
    try:
        session = service.get_session(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session id")

    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    if uuid.UUID(current_user_id) not in session.participants:
        raise HTTPException(
            status_code=403,
            detail="Not authorized to access this session"
        )

    return _attach_summaries(db, [session])[0]


@router.delete("/{session_id}")
async def delete_private_session(
    session_id: str,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Delete one of your own private conversations: its messages, recap and the
    notes derived from it. Joint sessions belong to both partners and can't be
    deleted by one of them. What was already folded into long-term memory is
    erased separately (Settings).
    """
    from app.db.models import CheckIn, JointGuidanceContext, LLMCall

    try:
        sid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Session not found")
    session = db.get(SessionModel, sid)
    user_uuid = uuid.UUID(current_user_id)
    if session is None or user_uuid not in (session.participants or []):
        raise HTTPException(status_code=404, detail="Session not found")
    if session.type != "private" or session.created_by != user_uuid:
        raise HTTPException(status_code=403, detail="Only your own private conversations can be deleted.")

    # What was learned only from this conversation goes too.
    from app.context_graph import store as graph_store

    graph_store.forget_session(db, sid, user_uuid)
    db.query(LLMCall).filter(LLMCall.session_id == sid).delete(synchronize_session=False)
    db.query(CheckIn).filter(CheckIn.created_from_session == sid).update(
        {CheckIn.created_from_session: None}, synchronize_session=False
    )
    db.query(JointGuidanceContext).filter(JointGuidanceContext.source_session_id == sid).delete(
        synchronize_session=False
    )
    # Messages, the recap and safety records go with the session (cascade).
    db.query(SessionModel).filter(SessionModel.id == sid).delete(synchronize_session=False)
    db.commit()

    await manager.broadcast(session_id, {"type": "sessionStatus", "sessionId": session_id, "status": "deleted"})
    try:
        from app.therapy import runtime as therapy_runtime
        rt = therapy_runtime._runtimes.pop(session_id, None)
        if rt is not None:
            rt.stop_floor()
    except Exception:  # noqa: BLE001 - the data is gone either way
        logger.warning("delete_session_runtime_cleanup_failed")
    logger.info("private_session_deleted")
    return {"deleted": True}


@router.get("/{session_id}/summary")
async def get_session_summary(
    session_id: str,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    The end-of-session recap (title, summary, takeaways, practices).

    Returns {"status": "pending"} while it is still being written.
    """
    from app.therapy.summaries import summary_payload

    try:
        session_uuid = uuid.UUID(session_id)
    except ValueError:
        raise HTTPException(status_code=400, detail="Invalid session id")
    session = db.query(SessionModel).filter(SessionModel.id == session_uuid).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")
    if uuid.UUID(current_user_id) not in session.participants:
        raise HTTPException(status_code=403, detail="Not authorized to access this session")
    payload = summary_payload(db, session_uuid)
    if payload:
        return {"status": "ready", "summary": payload, "sessionStatus": session.status}
    if session.status in {"ending"}:
        return {"status": "pending", "summary": None, "sessionStatus": session.status}
    # "none": no recap exists (still active, or nothing to summarize).
    return {"status": "none", "summary": None, "sessionStatus": session.status}


@router.get("/{session_id}/messages")
async def get_session_messages(
    session_id: str,
    limit: int = 200,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    """
    Get chronological message transcript for a session.
    """
    session = db.query(SessionModel).filter(
        SessionModel.id == uuid.UUID(session_id)
    ).first()
    if not session:
        raise HTTPException(status_code=404, detail="Session not found")

    current_user_uuid = uuid.UUID(current_user_id)
    if current_user_uuid not in session.participants:
        raise HTTPException(status_code=403, detail="Not authorized to access this session")

    msgs = (
        db.query(Message)
        .filter(Message.session_id == uuid.UUID(session_id))
        .order_by(Message.sequence_number.desc())
        .limit(max(1, min(limit, 500)))
        .all()
    )
    msgs.reverse()

    return {
        "sessionId": session_id,
        "messages": [
            {
                "messageId": str(m.id),
                "senderId": m.sender_id,
                "senderName": m.sender_name,
                "content": m.content,
                "timestamp": m.timestamp.isoformat(),
                "sequenceNumber": m.sequence_number,
                "metadata": m.message_metadata
            }
            for m in msgs
        ]
    }
