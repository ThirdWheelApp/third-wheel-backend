"""
SQLAlchemy ORM Models for Third Wheel Backend

This module defines all database tables as Python classes.
Each model represents a table and includes:
- Column definitions
- Relationships between tables
- Indexes for query optimization
- Comprehensive documentation

Database Schema Overview:
- users: User accounts
- groups: Relationships/couples
- sessions: Therapy sessions (private and joint)
- messages: Chat messages within sessions
- private_user_context: Private context about users
- group_context: Shared context about relationships
- check_ins: Accountability check-ins
- llm_calls: LLM API call logging
- context_entities / context_facts / context_links / context_episodes:
  each person's context graph (and each couple's shared one)
- email_outbox: emails waiting to be sent, and the record of sent ones
- password_reset_codes: emailed codes for choosing a new password
"""

from sqlalchemy import (
    Column, String, Integer, Boolean, DateTime, Date, Text, Float,
    ForeignKey, ARRAY, Index, func
)
from sqlalchemy.dialects.postgresql import UUID, JSONB
from sqlalchemy.orm import relationship
from app.db.database import Base
import uuid
from datetime import datetime


class User(Base):
    """
    User account model.

    Represents an individual user of the platform. Accounts are created by
    /api/auth/signup and the id is the access token's 'sub'. Accounts made
    before sign-in moved here keep their old (Supabase-issued) ids and have
    no password_hash until they set one.
    """
    __tablename__ = "users"

    id = Column(UUID(as_uuid=True), primary_key=True)
    email = Column(String(255), unique=True, nullable=False, index=True)
    name = Column(String(255), nullable=False)
    # scrypt hash (see app/services/auth_service.py); never the password itself.
    password_hash = Column(String(255), nullable=True)

    created_at = Column(DateTime, default=func.now(), nullable=False)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), nullable=False)

    # Relationships
    # Note: These are for ORM convenience, not actual foreign keys
    created_sessions = relationship("Session", foreign_keys="[Session.created_by]", back_populates="creator")
    check_ins = relationship("CheckIn", foreign_keys="[CheckIn.assigned_to]", back_populates="assigned_user")


class PasswordResetCode(Base):
    """
    A 6-digit code emailed for choosing a new password (app/services/auth_service.py). Only an
    HMAC of the code is stored, keyed with the server's signing key, so the table alone can't be
    used to work codes out. A code works for 30 minutes, once, with at most 5 wrong tries.
    """
    __tablename__ = "password_reset_codes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
        index=True,
    )
    code_hash = Column(String(64), nullable=False)
    attempts = Column(Integer, nullable=False, default=0)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    expires_at = Column(DateTime, nullable=False)
    used_at = Column(DateTime, nullable=True)


class EmailOutbox(Base):
    """
    An email waiting to be sent, or the record of one (app/services/mail.py). Bodies are wiped
    once it is sent, fails or expires, so only the status stays (the app shows invite status).
    Emails never contain anything said in a session.

    status: queued, awaiting_confirmation (Cloudflare's free plan delivers only to addresses that
    confirmed themselves once; the person has been sent a confirmation link), sent, failed, expired.
    """
    __tablename__ = "email_outbox"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    # The account whose action made it (the inviter, the person resetting a password): deleting
    # that account deletes these rows.
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
        index=True,
    )
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=True, index=True)
    kind = Column(String(40), nullable=False)  # partner_invite, partner_connected, password_reset
    to_email = Column(String(255), nullable=False, index=True)
    subject = Column(String(300), nullable=False)
    text_body = Column(Text, nullable=True)
    html_body = Column(Text, nullable=True)
    status = Column(String(30), nullable=False, default="queued", index=True)
    attempts = Column(Integer, nullable=False, default=0)
    last_error = Column(String(160), nullable=True)  # Cloudflare's error code and message, never content
    message_id = Column(String(200), nullable=True)
    confirmation_requested_at = Column(DateTime, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow, nullable=False)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow, nullable=False)
    next_attempt_at = Column(DateTime, default=datetime.utcnow, nullable=False, index=True)
    expires_at = Column(DateTime, nullable=False)
    sent_at = Column(DateTime, nullable=True)


class AuthRefreshToken(Base):
    """
    A refresh token for staying signed in. Only its SHA-256 hash is stored.
    Each use replaces it with a new one (rotation); signing out revokes it.
    """
    __tablename__ = "auth_refresh_tokens"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
        index=True,
    )
    token_hash = Column(String(64), unique=True, nullable=False, index=True)
    created_at = Column(DateTime, default=func.now(), nullable=False)
    expires_at = Column(DateTime, nullable=False)
    revoked_at = Column(DateTime, nullable=True)
    replaced_by = Column(UUID(as_uuid=True), nullable=True)


class Group(Base):
    """
    Relationship/couple model.

    Represents a relationship between two users.
    Contains both active and inactive (past) relationships.
    """
    __tablename__ = "groups"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    partner1_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
    )
    partner2_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
    )
    partner2_email = Column(String(255), nullable=True, index=True)
    invite_token = Column(String(64), nullable=True, unique=True, index=True)
    relationship_type = Column(String(100), nullable=True)
    relationship_description = Column(Text, nullable=True)
    is_long_distance = Column(Boolean, nullable=True)
    status = Column(String(50), default="active", nullable=False)  # 'pending', 'active', 'inactive'

    created_at = Column(DateTime, default=func.now(), nullable=False)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), nullable=False)

    # Relationships
    sessions = relationship("Session", back_populates="group", cascade="all, delete-orphan")
    group_contexts = relationship("GroupContext", back_populates="group", cascade="all, delete-orphan")
    joint_guidance_contexts = relationship("JointGuidanceContext", back_populates="group", cascade="all, delete-orphan")
    check_ins = relationship("CheckIn", back_populates="group", cascade="all, delete-orphan")

    # Indexes
    __table_args__ = (
        Index('idx_groups_partners', 'partner1_id', 'partner2_id'),
    )


class Session(Base):
    """
    Therapy session model.

    Represents both private and joint therapy sessions.
    Tracks session lifecycle from creation through conclusion.

    Status flow:
    - active: Session in progress
    - pending_conclusion: One user requested to end
    - ending: Both users agreed, processing context
    - pending_actions: Waiting for check-in approvals
    - concluded: Session fully completed
    """
    __tablename__ = "sessions"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=True)  # Optional for private sessions
    type = Column(String(50), nullable=False)  # 'private' or 'joint'
    status = Column(String(50), default="active", nullable=False)

    created_by = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", onupdate="CASCADE"),
        nullable=True,
    )
    participants = Column(ARRAY(UUID(as_uuid=True)), nullable=False)  # List of user UUIDs

    # Context accumulated during session (not committed to context tables)
    current_context = Column(JSONB, nullable=True)

    # Session end tracking
    end_requested_by = Column(UUID(as_uuid=True), nullable=True)  # First user to click "End Session"

    # Invite message for scheduled sessions (frontend compatibility)
    invite_message = Column(Text, nullable=True)

    # Timestamps
    started_at = Column(DateTime, nullable=True)
    ended_at = Column(DateTime, nullable=True)
    scheduled_for = Column(DateTime, nullable=True)  # For scheduled sessions

    created_at = Column(DateTime, default=func.now(), nullable=False)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), nullable=False)

    # Relationships
    group = relationship("Group", back_populates="sessions")
    creator = relationship("User", foreign_keys=[created_by], back_populates="created_sessions")
    messages = relationship("Message", back_populates="session", cascade="all, delete-orphan")
    therapist_notes = relationship("TherapistNote", back_populates="session", cascade="all, delete-orphan")
    check_ins = relationship("CheckIn", back_populates="source_session")

    # Indexes
    __table_args__ = (
        Index('idx_sessions_participants', 'participants', postgresql_using='gin'),
        Index('idx_sessions_status', 'status'),
    )


class Message(Base):
    """
    Chat message model.

    Represents individual messages within a session.
    Includes both user messages and therapist responses.
    """
    __tablename__ = "messages"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False)

    sender_id = Column(String(255), nullable=False)  # user UUID or 'therapist'
    sender_name = Column(String(255), nullable=True)
    content = Column(Text, nullable=False)

    # Sequence number for ordering and sync on reconnection
    sequence_number = Column(Integer, nullable=False)

    message_type = Column(String(50), default="message", nullable=False)  # 'message' or 'system'

    # Privacy level for private session messages (1-5)
    # 1 = can be referenced more freely, 5 = highly sensitive
    privacy_level = Column(Integer, nullable=True)

    # Metadata for special flags (e.g., suggest_end_session)
    message_metadata = Column("metadata", JSONB, nullable=True)

    timestamp = Column(DateTime, default=func.now(), nullable=False)

    # Relationships
    session = relationship("Session", back_populates="messages")

    # Indexes
    __table_args__ = (
        Index('idx_messages_session_seq', 'session_id', 'sequence_number'),
    )


class TherapistNote(Base):
    """
    Internal therapist notes.

    These notes are never exposed to clients. They provide continuity
    for orchestrator logic across turns and session end processing.
    """
    __tablename__ = "therapist_notes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False)
    turn_sequence = Column(Integer, nullable=False)
    note_type = Column(String(50), nullable=False, default="turn")  # 'turn' or 'summary'
    scope = Column(String(50), nullable=False)  # 'private' or 'joint'
    subject_user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL", onupdate="CASCADE"),
        nullable=True,
    )
    content = Column(JSONB, nullable=False, default={})
    privacy_tags = Column(JSONB, nullable=True, default=[])
    created_at = Column(DateTime, default=func.now(), nullable=False)

    session = relationship("Session", back_populates="therapist_notes")

    __table_args__ = (
        Index('idx_therapist_notes_session_turn', 'session_id', 'turn_sequence'),
    )


class PrivateUserContext(Base):
    """
    Private context about individual users.

    Stores insights learned about a user within a specific relationship.
    Context is relationship-scoped (same user can have different context in different relationships).

    Composite Primary Key: (user_id, group_id, context_id)
    """
    __tablename__ = "private_user_context"

    # Composite primary key columns
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        primary_key=True,
    )
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), primary_key=True)
    context_id = Column(UUID(as_uuid=True), default=uuid.uuid4, primary_key=True)

    # Context data stored as JSONB
    # Structure: {text, secret_level, tags, category, created_at, source_session_id, ...}
    data = Column(JSONB, nullable=False)

    # Vector embedding for future semantic search (not populated in MVP)
    # TODO: Populate this when implementing vector search
    embedding = Column(String, nullable=True)  # Will be vector(1536) with pgvector

    created_at = Column(DateTime, default=func.now(), nullable=False)

    # Indexes
    __table_args__ = (
        Index('idx_private_context_user_group', 'user_id', 'group_id'),
    )


class GroupContext(Base):
    """
    Shared context about relationships.

    Stores insights about relationship dynamics and patterns.
    Visible to both partners' private agents.
    """
    __tablename__ = "group_context"

    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), primary_key=True)
    context_id = Column(UUID(as_uuid=True), default=uuid.uuid4, primary_key=True)

    # Context data stored as JSONB
    # Structure: {text, tags, participants, created_at, source_session_id, ...}
    data = Column(JSONB, nullable=False)

    # Vector embedding for future semantic search
    embedding = Column(String, nullable=True)

    created_at = Column(DateTime, default=func.now(), nullable=False)

    # Relationships
    group = relationship("Group", back_populates="group_contexts")

    # Indexes
    __table_args__ = (
        Index('idx_group_context_group', 'group_id', 'created_at'),
    )


class JointGuidanceContext(Base):
    """
    Redacted therapist guidance derived from private sessions.

    This table must never store raw private facts. It stores only internal,
    non-revealing strategy that can help a joint-session therapist navigate
    sensitive dynamics without exposing what was said privately.
    """
    __tablename__ = "joint_guidance_context"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=False)
    subject_user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
    )
    source_session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True)

    # Structure: {guidance, topics, avoid_terms, sensitivity_level, source, created_at}
    data = Column(JSONB, nullable=False)
    active = Column(Boolean, default=True, nullable=False)
    created_at = Column(DateTime, default=func.now(), nullable=False)

    group = relationship("Group", back_populates="joint_guidance_contexts")

    __table_args__ = (
        Index('idx_joint_guidance_group', 'group_id', 'created_at'),
        Index('idx_joint_guidance_subject', 'subject_user_id', 'group_id'),
    )


class CheckIn(Base):
    """
    Check-in/accountability item model.

    Represents recurring tasks or practices assigned during therapy.
    Can require partner verification or be self-tracked.

    Status flow:
    - proposed: Extracted from session, awaiting approval
    - rejected: Declined by assignee
    - active: Approved and currently being tracked
    - awaiting_verification: User marked done, waiting for verifier
    - needs_work: Verifier requested changes
    - completed: Fully completed
    """
    __tablename__ = "check_ins"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=False)

    assigned_to = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
    )
    verifier_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="SET NULL", onupdate="CASCADE"),
        nullable=True,
    )

    title = Column(String(255), nullable=False)
    description = Column(Text, nullable=True)

    status = Column(String(50), default="proposed", nullable=False)

    # Approval tracking
    assigned_approved = Column(Boolean, default=False, nullable=False)
    verifier_approved = Column(Boolean, nullable=True)  # NULL if no verification needed

    requires_verification = Column(Boolean, default=False, nullable=False)

    # Scheduling
    frequency = Column(String(50), nullable=True)  # 'daily', 'weekly'
    progress = Column(JSONB, nullable=True)  # {completed: 0, total: 7}
    next_check_date = Column(Date, nullable=True)

    # Completion history for frontend display
    # Array of {date: "YYYY-MM-DD", completed: true/false}
    completion_history = Column(JSONB, nullable=True, default=[])

    # Verification feedback
    verification_feedback = Column(Text, nullable=True)

    # Source tracking
    created_from_session = Column(UUID(as_uuid=True), ForeignKey("sessions.id"), nullable=True)

    created_at = Column(DateTime, default=func.now(), nullable=False)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), nullable=False)

    # Relationships
    group = relationship("Group", back_populates="check_ins")
    assigned_user = relationship("User", foreign_keys=[assigned_to], back_populates="check_ins")
    source_session = relationship("Session", back_populates="check_ins")

    # Indexes
    __table_args__ = (
        Index('idx_checkins_assigned', 'assigned_to', 'status'),
        Index('idx_checkins_verifier', 'verifier_id', 'status'),
    )


class UserProfile(Base):
    """
    Longitudinal memory about one person, used only in that person's own
    private sessions. Never sent to a joint-session prompt.

    Exists for solo users too (no relationship yet), so individual work has
    continuity from the first session.

    data: {intake, summary, goals, themes, what_helps, people, identity,
           safety, updated_at}
    """
    __tablename__ = "user_profiles"

    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        primary_key=True,
    )
    data = Column(JSONB, nullable=False, default=dict)
    created_at = Column(DateTime, default=func.now(), nullable=False)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), nullable=False)


class RelationshipProfile(Base):
    """
    Shared memory about a couple, built only from joint sessions (content
    both partners heard). Safe to use in either partner's sessions.

    data: {summary, patterns, strengths, agreements, open_threads, updated_at}
    """
    __tablename__ = "relationship_profiles"

    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), primary_key=True)
    data = Column(JSONB, nullable=False, default=dict)
    created_at = Column(DateTime, default=func.now(), nullable=False)
    updated_at = Column(DateTime, default=func.now(), onupdate=func.now(), nullable=False)


class SessionSummary(Base):
    """
    End-of-session recap.

    ``data`` is user-facing (shown in session history): {title, summary,
    takeaways, practices, next_time}. For joint sessions it is shared by both
    partners. ``internal`` holds therapist-only continuity notes and is never
    returned by the API.
    """
    __tablename__ = "session_summaries"

    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), primary_key=True)
    scope = Column(String(50), nullable=False)  # 'private' | 'joint'
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=True)
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
    )
    data = Column(JSONB, nullable=False, default=dict)
    internal = Column(JSONB, nullable=True, default=dict)
    created_at = Column(DateTime, default=func.now(), nullable=False)

    __table_args__ = (
        Index('idx_session_summaries_user', 'user_id', 'created_at'),
        Index('idx_session_summaries_group', 'group_id', 'created_at'),
    )


class SafetyEvent(Base):
    """
    Minimal audit trail of safety-screen activations. Stores no message text.
    """
    __tablename__ = "safety_events"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=True)
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
    )
    level = Column(String(20), nullable=False)
    categories = Column(JSONB, nullable=False, default=list)
    source = Column(String(40), nullable=True)
    created_at = Column(DateTime, default=func.now(), nullable=False)

    __table_args__ = (
        Index('idx_safety_events_user', 'user_id', 'created_at'),
    )


class LLMCall(Base):
    """
    LLM API call logging model.

    Tracks all LLM API calls for debugging, cost monitoring, and prompt improvement.
    Stores summary information, not full prompts (for storage efficiency).
    """
    __tablename__ = "llm_calls"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True)

    agent_type = Column(String(50), nullable=True)  # 'private_a', 'private_b', 'joint'
    model = Column(String(100), nullable=True)

    input_tokens = Column(Integer, nullable=True)
    output_tokens = Column(Integer, nullable=True)
    latency_ms = Column(Integer, nullable=True)

    # Store first 500 chars for debugging (not full prompts for storage reasons)
    prompt_preview = Column(Text, nullable=True)
    response_preview = Column(Text, nullable=True)

    created_at = Column(DateTime, default=func.now(), nullable=False)

    # Index for querying logs
    __table_args__ = (
        Index('idx_llm_calls_session', 'session_id', 'created_at'),
    )


class Notification(Base):
    """
    User notification model.

    Stores notifications for users about check-ins, session events, etc.
    Supports real-time delivery via WebSocket when user is connected.

    Notification Types:
    - check_in_assigned: New check-in needs your approval
    - check_in_verification_needed: Partner marked check-in done
    - session_end_requested: Partner wants to end session
    - post_session_actions: Pending actions after session
    """
    __tablename__ = "notifications"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=False,
    )

    type = Column(String(100), nullable=False)  # notification type identifier

    # Data payload for the notification (varies by type)
    # Examples:
    # - check_in_assigned: {checkInId, title, assignedBy}
    # - session_end_requested: {sessionId, requestedBy, requestedByName}
    data = Column(JSONB, nullable=False, default={})

    read = Column(Boolean, default=False, nullable=False)

    created_at = Column(DateTime, default=func.now(), nullable=False)

    # Indexes
    __table_args__ = (
        Index('idx_notifications_user', 'user_id', 'read'),
        Index('idx_notifications_created', 'user_id', 'created_at'),
    )


class JointGateHold(Base):
    """
    Holds that keep a couple's joint sessions closed for a while (after a
    safety ending, or a cooldown after a heated one). The reason is internal:
    both partners only ever see one neutral "not open right now" message, and
    nothing here is rendered into any prompt.
    """
    __tablename__ = "joint_gate_holds"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=False, index=True)
    reason = Column(String(50), nullable=False)  # 'safety' | 'cooldown'
    closed_until = Column(DateTime, nullable=False)
    source_session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="SET NULL"), nullable=True)
    created_at = Column(DateTime, default=func.now(), nullable=False)


# ---------------------------------------------------------------------------
# Context graph
#
# Each person has their own graph (scope "user"), built from their private
# sessions; each couple has a shared one (scope "couple"), built from joint
# sessions. A fact's visibility decides where it may ever be used:
#   private    - only in the owner's own private sessions (the default)
#   shareable  - the owner asked for it to be brought up with their partner;
#                joint sessions see only its share_label, as an agenda item
#   shared     - said in a joint session, so both partners heard it
#   protected  - safety-related; the owner's private sessions only, and it
#                can never be made shareable
# See app/context_graph/.
# ---------------------------------------------------------------------------

class ContextEntity(Base):
    """A person, pet, place, organisation or topic in a context graph."""
    __tablename__ = "context_entities"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    scope = Column(String(10), nullable=False)  # "user" | "couple"
    owner_user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
        index=True,
    )
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=True, index=True)
    kind = Column(String(20), nullable=False)  # person, pet, place, organization, topic, thing
    name = Column(String(200), nullable=False)
    aliases = Column(JSONB, nullable=False, default=list)
    relation = Column(String(120), nullable=True)  # to the owner: "husband", "mother-in-law"
    role = Column(String(12), nullable=True)  # "self" or "partner" for the two people at the centre
    description = Column(Text, nullable=True)
    mention_count = Column(Integer, nullable=False, default=1)
    first_seen_at = Column(DateTime, nullable=False, default=func.now())
    last_seen_at = Column(DateTime, nullable=False, default=func.now())
    created_at = Column(DateTime, nullable=False, default=func.now())
    updated_at = Column(DateTime, nullable=False, default=func.now(), onupdate=func.now())


class ContextFact(Base):
    """
    One thing known about someone: a self-contained statement with its kind,
    the entities it involves, when it was (or stopped being) true, how sure
    and how important it is, who may see it, and the person's own words it
    came from.
    """
    __tablename__ = "context_facts"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    scope = Column(String(10), nullable=False)
    owner_user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
        index=True,
    )
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=True, index=True)
    # In a couple's graph: which partner this is about (None for both).
    about_user_id = Column(UUID(as_uuid=True), nullable=True)
    kind = Column(String(24), nullable=False)
    text = Column(Text, nullable=False)
    subject_entity_id = Column(
        UUID(as_uuid=True), ForeignKey("context_entities.id", ondelete="SET NULL"), nullable=True
    )
    entity_ids = Column(JSONB, nullable=False, default=list)
    importance = Column(Integer, nullable=False, default=3)  # 1-5
    confidence = Column(Float, nullable=False, default=0.8)
    visibility = Column(String(12), nullable=False, default="private")
    sensitivity = Column(String(16), nullable=False, default="none")
    status = Column(String(12), nullable=False, default="active")  # active | superseded | resolved
    valid_from = Column(DateTime, nullable=True)
    valid_to = Column(DateTime, nullable=True)
    superseded_by = Column(UUID(as_uuid=True), nullable=True)
    mention_count = Column(Integer, nullable=False, default=1)
    last_confirmed_at = Column(DateTime, nullable=False, default=func.now())
    source_session_ids = Column(JSONB, nullable=False, default=list)
    evidence = Column(JSONB, nullable=False, default=list)  # [{session_id, seq, quote, at}]
    share_label = Column(String(240), nullable=True)
    consent = Column(JSONB, nullable=True)  # {quote, at, session_id, via}
    raised_at = Column(DateTime, nullable=True)  # a shareable item came up in a joint session
    created_at = Column(DateTime, nullable=False, default=func.now())
    updated_at = Column(DateTime, nullable=False, default=func.now(), onupdate=func.now())

    __table_args__ = (
        Index("ix_context_facts_owner_status", "owner_user_id", "status"),
        Index("ix_context_facts_group_status", "group_id", "status"),
    )


class ContextLink(Base):
    """How two facts relate (part of a pattern, led to, triggered by...)."""
    __tablename__ = "context_links"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    from_fact_id = Column(
        UUID(as_uuid=True), ForeignKey("context_facts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    to_fact_id = Column(
        UUID(as_uuid=True), ForeignKey("context_facts.id", ondelete="CASCADE"), nullable=False, index=True
    )
    relation = Column(String(24), nullable=False)
    created_at = Column(DateTime, nullable=False, default=func.now())


class ContextEpisode(Base):
    """One extraction pass over part of a session (which messages, what came out)."""
    __tablename__ = "context_episodes"

    id = Column(UUID(as_uuid=True), primary_key=True, default=uuid.uuid4)
    scope = Column(String(10), nullable=False)
    owner_user_id = Column(
        UUID(as_uuid=True),
        ForeignKey("users.id", ondelete="CASCADE", onupdate="CASCADE"),
        nullable=True,
        index=True,
    )
    group_id = Column(UUID(as_uuid=True), ForeignKey("groups.id", ondelete="CASCADE"), nullable=True)
    session_id = Column(UUID(as_uuid=True), ForeignKey("sessions.id", ondelete="CASCADE"), nullable=False, index=True)
    from_seq = Column(Integer, nullable=False)
    to_seq = Column(Integer, nullable=False)
    status = Column(String(12), nullable=False, default="ok")
    stats = Column(JSONB, nullable=False, default=dict)
    created_at = Column(DateTime, nullable=False, default=func.now())
