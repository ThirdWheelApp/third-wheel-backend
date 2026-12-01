"""
Chat WebSocket Handler

Thin protocol layer: authenticates nothing itself (the route does that),
sends the initial sync, then routes client events to the conversation
runtime (app.therapy.runtime), which owns persistence, turn-taking, safety
and generation.

Client -> server events:
  {"type": "message", "content": "...", "clientMessageId": "..."}
  {"type": "typing_start"} / {"type": "typing_stop"} / {"type": "typing", "isTyping": bool}
  {"type": "retry"}                      # re-run the counselor's reply after an error
  {"type": "ping"}

Server -> client events (camelCase):
  sync, message, messageAck, typing, streamStart, streamToken, streamEnd,
  streamCancel, safetyResources, taskProposal, sessionHint, sessionStatus,
  error, ping/pong
"""

from typing import Optional
import uuid

from fastapi import WebSocket, WebSocketDisconnect
from sqlalchemy.orm import Session

from app.therapy import runtime
from app.utils.logger import get_logger
from app.websocket.manager import manager

logger = get_logger(__name__)

SYNC_MESSAGE_LIMIT = 200


class ChatHandler:
    def __init__(self, db: Session):
        self.db = db

    async def handle_connection(
        self,
        websocket: WebSocket,
        session_id: str,
        user_id: str,
        subprotocol: Optional[str] = None,
    ):
        await manager.connect(session_id, user_id, websocket, subprotocol=subprotocol)
        user_name = self._user_name(user_id)
        try:
            await self._send_sync_message(websocket, session_id)
            # The request-scoped DB session is not used after the sync; the
            # runtime opens short-lived sessions per unit of work.
            self.db.close()
            await runtime.broadcast_presence(session_id, user_id, user_name, True)
            await runtime.handle_connect(session_id, user_id)

            while True:
                data = await websocket.receive_json()
                if not isinstance(data, dict):
                    continue
                message_type = data.get("type")
                if message_type == "message":
                    await runtime.handle_user_message(session_id, user_id, data, websocket)
                elif message_type in {"typing_start", "typing_stop", "typing"}:
                    is_typing = (
                        message_type == "typing_start"
                        or (message_type == "typing" and bool(data.get("isTyping")))
                    )
                    await runtime.handle_typing(session_id, user_id, is_typing, user_name)
                elif message_type == "retry":
                    await runtime.handle_retry(session_id, user_id)
                elif message_type == "ping":
                    await manager.send_personal_message({"type": "pong"}, websocket)

        except WebSocketDisconnect:
            pass
        except Exception as e:  # noqa: BLE001
            logger.error(f"handle_connection error session={session_id}: {type(e).__name__}")
        finally:
            manager.disconnect(session_id, websocket)
            await runtime.handle_disconnect(session_id, user_id, user_name)

    def _user_name(self, user_id: str) -> Optional[str]:
        from app.db.models import User

        try:
            user = self.db.query(User).filter(User.id == uuid.UUID(user_id)).first()
            return user.name if user else None
        except Exception:  # noqa: BLE001
            return None

    async def _send_sync_message(self, websocket: WebSocket, session_id: str):
        from app.db.models import Message, Session as SessionModel

        session = self.db.query(SessionModel).filter(SessionModel.id == uuid.UUID(session_id)).first()
        if not session:
            return

        messages = (
            self.db.query(Message)
            .filter(Message.session_id == uuid.UUID(session_id))
            .order_by(Message.sequence_number.desc())
            .limit(SYNC_MESSAGE_LIMIT)
            .all()
        )
        messages.reverse()

        await manager.send_personal_message(
            {
                "type": "sync",
                "sessionStatus": session.status,
                "sessionType": session.type,
                "endedAt": session.ended_at.isoformat() if session.ended_at else None,
                "messages": [
                    {
                        "messageId": str(m.id),
                        "senderId": m.sender_id,
                        "senderName": m.sender_name,
                        "content": m.content,
                        "timestamp": m.timestamp.isoformat(),
                        "sequenceNumber": m.sequence_number,
                        "metadata": m.message_metadata,
                    }
                    for m in messages
                ],
            },
            websocket,
        )
