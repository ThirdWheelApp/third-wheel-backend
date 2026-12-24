"""
Session Service

Manages therapy session lifecycle.
Handles creation, ending, and conclusion of sessions.
"""

from sqlalchemy.orm import Session
from app.db.models import Session as SessionModel, Message, CheckIn
from app.services.therapist_notes_service import TherapistNotesService
from app.utils.logger import get_logger
import uuid
from datetime import datetime, timezone
from typing import Dict, List

logger = get_logger(__name__)


def _parse_iso_datetime(value: str) -> datetime:
    """Parse frontend ISO datetimes into naive UTC for DB storage."""
    parsed = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if parsed.tzinfo is not None:
        return parsed.astimezone(timezone.utc).replace(tzinfo=None)
    return parsed


class SessionService:
    """
    Service for managing therapy session lifecycle.

    Session Status Flow:
    - active: Session in progress
    - pending_conclusion: One user clicked "End Session"
    - ending: Both users agreed, processing context
    - pending_actions: Waiting for check-in approvals
    - concluded: Fully completed
    """

    def __init__(self, db: Session):
        self.db = db
        self.notes_service = TherapistNotesService(db)

    def create_session(
        self,
        group_id: str,
        session_type: str,
        created_by: str,
        participants: List[str],
        scheduled_for: str = None,
        invite_message: str = None
    ) -> SessionModel:
        """
        Create a new therapy session.

        Args:
            group_id: UUID of the relationship (optional for private sessions)
            session_type: 'private' or 'joint'
            created_by: UUID of user creating the session
            participants: List of participant UUIDs
            scheduled_for: Optional ISO datetime string for scheduled sessions
            invite_message: Optional message shown to the invited partner

        Returns:
            Created session object
        """
        if session_type == 'joint' and group_id:
            self._close_open_joint_sessions(group_id)

        session = SessionModel(
            id=uuid.uuid4(),
            group_id=uuid.UUID(group_id) if group_id else None,  # Optional for private sessions
            type=session_type,
            status='active' if not scheduled_for else 'scheduled',
            created_by=uuid.UUID(created_by),
            participants=[uuid.UUID(p) for p in participants],
            current_context={},
            started_at=datetime.utcnow() if not scheduled_for else None,
            scheduled_for=_parse_iso_datetime(scheduled_for) if scheduled_for else None,
            invite_message=invite_message,
            created_at=datetime.utcnow()
        )

        self.db.add(session)
        self.db.commit()
        self.db.refresh(session)

        return session

    def _close_open_joint_sessions(self, group_id: str) -> int:
        """
        Keep a relationship to one current joint session.

        Older active/scheduled joint sessions can be left behind when clients
        disconnect or a previous deploy failed. They should not continue to
        surface as rejoinable once a new joint session is started.
        """
        now = datetime.utcnow()
        open_sessions = self.db.query(SessionModel).filter(
            SessionModel.group_id == uuid.UUID(group_id),
            SessionModel.type == 'joint',
            SessionModel.status.in_(['active', 'scheduled', 'pending_conclusion'])
        ).all()

        for existing in open_sessions:
            existing.status = 'concluded'
            if not existing.ended_at:
                existing.ended_at = now

        return len(open_sessions)

    def join_session(
        self,
        session_id: str,
        user_id: str
    ) -> SessionModel:
        """
        Mark a joint waiting-room session active when an invited participant joins.
        """
        session = self.db.query(SessionModel).filter(
            SessionModel.id == uuid.UUID(session_id)
        ).first()

        if not session:
            raise ValueError(f"Session {session_id} not found")

        participant = uuid.UUID(user_id)
        if participant not in session.participants:
            raise ValueError("Not authorized to join this session")

        if session.type != 'joint':
            raise ValueError("Only joint sessions can be joined")

        if session.status in {'ending', 'pending_actions', 'concluded'}:
            raise ValueError(f"Cannot join a session with status {session.status}")

        if session.status != 'active':
            session.status = 'active'
            session.started_at = session.started_at or datetime.utcnow()

        self.db.commit()
        self.db.refresh(session)
        return session

    async def request_end_session(
        self,
        session_id: str,
        user_id: str
    ) -> Dict:
        """
        First user requests to end the session.

        Sets status to 'pending_conclusion' and records who requested.

        Args:
            session_id: UUID of the session
            user_id: UUID of user requesting to end

        Returns:
            Dictionary with session status
        """
        session = self.db.query(SessionModel).filter(
            SessionModel.id == uuid.UUID(session_id)
        ).first()

        if not session:
            raise ValueError(f"Session {session_id} not found")

        requester = uuid.UUID(user_id)
        if requester not in session.participants:
            raise ValueError("Not authorized to end this session")

        # Update status
        session.status = 'pending_conclusion'
        session.end_requested_by = uuid.UUID(user_id)

        self.db.commit()

        return {
            'session_id': str(session.id),
            'status': session.status,
            'end_requested_by': str(session.end_requested_by)
        }

    async def end_session(
        self,
        session_id: str,
        user_id: str,
        process_post_session: bool = True
    ) -> Dict:
        """
        End the session and optionally run post-session processing.

        Relationship-scoped sessions can need multiple LLM calls to extract
        memories, redacted joint guidance, and check-ins. Callers that need a
        fast HTTP response can set process_post_session=False, which records
        the end immediately and lets a background worker finish processing.

        Args:
            session_id: UUID of the session
            user_id: UUID of user confirming end

        Returns:
            Dictionary with extracted data
        """
        session = self.db.query(SessionModel).filter(
            SessionModel.id == uuid.UUID(session_id)
        ).first()

        if not session:
            raise ValueError(f"Session {session_id} not found")

        requester = uuid.UUID(user_id)
        if requester not in session.participants:
            raise ValueError("Not authorized to end this session")

        if session.status in {'concluded', 'pending_actions'}:
            return {
                'session_id': str(session.id),
                'status': session.status,
                'ended_at': session.ended_at.isoformat() if session.ended_at else None,
                'contexts_extracted': 0,
                'check_ins_proposed': 0,
                'post_processing_required': False
            }

        # Set to ending status (locked for processing).
        session.status = 'ending'
        if not session.ended_at:
            session.ended_at = datetime.utcnow()
        self.db.commit()

        if not process_post_session:
            return {
                'session_id': str(session.id),
                'status': session.status,
                'ended_at': session.ended_at.isoformat() if session.ended_at else None,
                'contexts_extracted': 0,
                'check_ins_proposed': 0,
                'post_processing_required': True
            }

        return await self.process_ended_session(session_id)

    async def process_ended_session(self, session_id: str) -> Dict:
        """
        Run post-session processing for a session already marked as ending.

        Writes the AI recap and memory updates (see app.therapy.summaries).
        Runs outside the request path. Failures are logged and the session
        still concludes so nobody is trapped in an "ending" session.
        """
        from app.therapy import summaries

        session = self.db.query(SessionModel).filter(
            SessionModel.id == uuid.UUID(session_id)
        ).first()

        if not session:
            return self._deleted_meanwhile(session_id)

        if session.status in {'concluded', 'pending_actions'}:
            return {
                'session_id': str(session.id),
                'status': session.status,
                'ended_at': session.ended_at.isoformat() if session.ended_at else None,
                'post_processing_required': False
            }

        if not session.ended_at:
            session.ended_at = datetime.utcnow()
            self.db.commit()

        result = await summaries.summarize_session(self.db, session)

        session = self.db.query(SessionModel).filter(
            SessionModel.id == uuid.UUID(session_id)
        ).first()
        if result.get("status") == "deleted" or session is None:
            return self._deleted_meanwhile(session_id)
        session.status = 'pending_actions' if summaries.has_undecided_tasks(self.db, session) else 'concluded'
        if result.get("status") == "failed":
            # Leave a marker so the background sweeper retries the recap later
            # (e.g. after a provider outage) instead of losing it for good.
            context = dict(session.current_context or {})
            context["summary_attempts"] = int(context.get("summary_attempts") or 0) + 1
            context["summary_last_attempt"] = datetime.utcnow().isoformat()
            session.current_context = context
        try:
            self.db.commit()
        except Exception:
            self.db.rollback()
            if summaries.session_deleted(self.db, uuid.UUID(session_id)):
                return self._deleted_meanwhile(session_id)
            raise

        try:
            self.notes_service.create_summary_note(
                session_id=session_id,
                scope=session.type,
                summary_payload={
                    "session_id": str(session.id),
                    "summary_status": result.get("status"),
                    "ended_at": session.ended_at.isoformat() if session.ended_at else None,
                }
            )
        except Exception:
            self.db.rollback()

        return {
            'session_id': str(session.id),
            'status': session.status,
            'ended_at': session.ended_at.isoformat() if session.ended_at else None,
            'summary_status': result.get("status"),
            'post_processing_required': False
        }

    def _deleted_meanwhile(self, session_id: str) -> Dict:
        """The session was deleted (with its account) before processing finished: nothing was written."""
        logger.info("session_end_processing_stopped session=%s reason=session_deleted", session_id)
        return {
            'session_id': session_id,
            'status': 'deleted',
            'ended_at': None,
            'post_processing_required': False
        }

    def conclude_session(self, session_id: str):
        """
        Mark session as concluded.

        Called after all check-ins are approved.

        Args:
            session_id: UUID of the session
        """
        session = self.db.query(SessionModel).filter(
            SessionModel.id == uuid.UUID(session_id)
        ).first()

        if not session:
            raise ValueError(f"Session {session_id} not found")

        session.status = 'concluded'
        self.db.commit()

    def get_session(self, session_id: str) -> SessionModel:
        """Get session by ID."""
        return self.db.query(SessionModel).filter(
            SessionModel.id == uuid.UUID(session_id)
        ).first()

    def get_pending_action_sessions(self, user_id: str) -> List[SessionModel]:
        """Get sessions with pending actions for a user."""
        return self.db.query(SessionModel).filter(
            SessionModel.status == 'pending_actions',
            SessionModel.participants.any(uuid.UUID(user_id))
        ).all()
