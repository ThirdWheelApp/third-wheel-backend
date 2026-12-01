"""
Session lifecycle housekeeping.

People often close the app instead of pressing "End". Without this, those
conversations never get a recap or update the counselor's memory, and a
restart during end-of-session processing leaves a session stuck in "ending".

The sweeper runs in the background on the main event loop:
- active sessions idle longer than SESSION_IDLE_END_MINUTES, with nobody
  connected, are ended and processed;
- sessions stuck in "ending" are processed again;
- sessions idle for longer than SESSION_SUMMARY_MAX_AGE_DAYS are concluded
  without model calls (no surprise spend on very old data).
"""

from __future__ import annotations

import asyncio
from datetime import datetime, timedelta
from typing import List

from sqlalchemy import func

from app.config.settings import settings
from app.db.database import SessionLocal
from app.db.models import Message, Session as SessionModel
from app.utils.logger import get_logger
from app.websocket.manager import manager

logger = get_logger(__name__)

SWEEP_INTERVAL_SECONDS = 300
MAX_PROCESSED_PER_SWEEP = 10
STUCK_ENDING_MINUTES = 15


def _last_activity(db, session: SessionModel) -> datetime:
    latest = db.query(func.max(Message.timestamp)).filter(Message.session_id == session.id).scalar()
    return latest or session.started_at or session.created_at


async def sweep_once() -> int:
    """One sweep. Returns how many sessions were processed with the model."""
    from app.services.session_service import SessionService

    now = datetime.utcnow()
    idle_cutoff = now - timedelta(minutes=settings.SESSION_IDLE_END_MINUTES)
    summary_cutoff = now - timedelta(days=settings.SESSION_SUMMARY_MAX_AGE_DAYS)
    to_process: List[str] = []

    with SessionLocal() as db:
        candidates = (
            db.query(SessionModel)
            .filter(
                SessionModel.type.in_(["private", "joint"]),
                SessionModel.status.in_(["active", "ending", "pending_conclusion"]),
            )
            .order_by(SessionModel.created_at.desc())
            .limit(200)
            .all()
        )
        for session in candidates:
            if manager.get_connection_count(str(session.id)) > 0:
                continue
            last = _last_activity(db, session)
            if session.status == "ending":
                ended = session.ended_at or last
                if ended < now - timedelta(minutes=STUCK_ENDING_MINUTES):
                    if ended < summary_cutoff:
                        session.status = "concluded"
                    else:
                        to_process.append(str(session.id))
                continue
            if last >= idle_cutoff:
                continue
            session.ended_at = session.ended_at or last
            if last < summary_cutoff:
                session.status = "concluded"
            else:
                session.status = "ending"
                to_process.append(str(session.id))
        db.commit()

    processed = 0
    for session_id in to_process[:MAX_PROCESSED_PER_SWEEP]:
        db = SessionLocal()
        try:
            await SessionService(db).process_ended_session(session_id)
            processed += 1
        except Exception:  # noqa: BLE001
            logger.exception("sweeper_processing_failed session=%s", session_id)
        finally:
            db.close()
    if processed:
        logger.info("session_sweeper processed=%s", processed)
    return processed


async def run_sweeper() -> None:
    await asyncio.sleep(30)
    while True:
        try:
            await sweep_once()
        except asyncio.CancelledError:
            raise
        except Exception:  # noqa: BLE001
            logger.exception("session_sweeper_failed")
        await asyncio.sleep(SWEEP_INTERVAL_SECONDS)
