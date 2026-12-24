"""
Email from Thirdwheel: partner invites, "you're connected" notes and password-reset codes.

Emails wait in the email_outbox table and a background loop (run_mail_loop, started with the app)
sends them. In production they go through Cloudflare's email service: MAIL_SENDER_COMMAND runs a
small program (tw-mail) through a credential wrapper, so the Cloudflare key reaches only that
short-lived process and never this server.

Cloudflare's free plan delivers only to addresses that have confirmed themselves once. When it
refuses a message for that reason, Cloudflare is asked to email the person a one-time confirmation
link, and the message waits (awaiting_confirmation) until they tap it: the loop checks every couple
of minutes and sends it then. Addresses that are already confirmed get their email straight away.

Nothing said in a session ever goes into an email. Bodies are wiped once a message is sent, fails
or expires, and addresses are never written to the logs.
"""

import asyncio
import html
import json
import os
import shlex
import subprocess
import uuid
from dataclasses import dataclass
from datetime import datetime, timedelta
from pathlib import Path
from typing import Dict, List, Optional, Set

from sqlalchemy import func
from sqlalchemy.orm import Session

from app.config.settings import settings
from app.db.database import SessionLocal
from app.db.models import EmailOutbox, Group, User
from app.utils.logger import get_logger

logger = get_logger(__name__)

QUEUED, AWAITING, SENT, FAILED, EXPIRED = "queued", "awaiting_confirmation", "sent", "failed", "expired"
ACTIVE = (QUEUED, AWAITING)
INVITE, CONNECTED, RESET = "partner_invite", "partner_connected", "password_reset"

INVITE_LIFETIME = timedelta(days=7)
CONNECTED_LIFETIME = timedelta(days=2)
INVITE_RESEND_GAP = timedelta(minutes=10)
MAX_INVITE_EMAILS_PER_DAY = 5
# Each new address on Cloudflare's confirmation list costs a slot (200 per account) and an email
# to someone, so the server asks for at most this many a day.
MAX_CONFIRMATION_REQUESTS_PER_DAY = 30
MAX_SEND_ATTEMPTS = 8
IDLE_SECONDS = 300.0
BATCH = 20

# What the app is told about an invite email.
APP_STATUS = {QUEUED: "sending", AWAITING: "waiting_for_confirmation", SENT: "sent", FAILED: "failed", EXPIRED: "expired"}


# ---------------------------------------------------------------------------------------------
# Transports
# ---------------------------------------------------------------------------------------------

@dataclass
class SendResult:
    outcome: str  # sent, needs_confirmation, retry, failed
    message_id: Optional[str] = None
    error: Optional[str] = None


def _fields(**values: str) -> bytes:
    """tw-mail's stdin format: NAME LENGTH, newline, the bytes, newline."""
    out = bytearray()
    for name, value in values.items():
        data = (value or "").encode("utf-8")
        out += f"{name} {len(data)}\n".encode() + data + b"\n"
    return bytes(out)


def _error_text(status: int, body: dict) -> str:
    errors = body.get("errors") if isinstance(body, dict) else None
    parts = []
    for e in errors or []:
        if isinstance(e, dict):
            parts.append(f"{e.get('code')} {e.get('message')}")
    if isinstance(body, dict) and body.get("tw_mail_error"):
        parts.append(str(body["tw_mail_error"]))
    return f"HTTP {status}: " + ("; ".join(parts) or "no details")


def _has_error(body: dict, code: int, word: str) -> bool:
    for e in (body.get("errors") or []) if isinstance(body, dict) else []:
        if isinstance(e, dict) and (e.get("code") == code or word in str(e.get("message") or "")):
            return True
    return False


class CloudflareTransport:
    """Sends through tw-mail, which holds the Cloudflare key (see the module docstring)."""

    def __init__(self, command: List[str], account_id: str, from_address: str, from_name: str):
        self.command = command
        # Only what tw-mail and the credential helper need: none of this server's own secrets.
        self.env = {
            "PATH": os.environ.get("PATH") or "/usr/bin:/bin:/usr/sbin:/sbin",
            "HOME": os.environ.get("HOME", ""),
            "LANG": "en_US.UTF-8",
            "TW_MAIL_ACCOUNT_ID": account_id,
            "TW_MAIL_FROM_ADDRESS": from_address,
            "TW_MAIL_FROM_NAME": from_name,
        }
        for name in ("USER", "TMPDIR"):
            if os.environ.get(name):
                self.env[name] = os.environ[name]

    def _run(self, args: List[str], stdin: bytes = b""):
        try:
            proc = subprocess.run(self.command + args, input=stdin, capture_output=True, timeout=120, env=self.env, check=False)
        except (OSError, subprocess.TimeoutExpired) as exc:
            return 3, 0, {"tw_mail_error": type(exc).__name__}
        head, _, rest = proc.stdout.partition(b"\n")
        status = 0
        if head.startswith(b"HTTP "):
            try:
                status = int(head[5:].strip() or b"0")
            except ValueError:
                status = 0
        try:
            body = json.loads(rest.decode("utf-8", "replace") or "{}")
        except ValueError:
            body = {}
        if proc.returncode == 64 or (proc.returncode != 0 and not head.startswith(b"HTTP ")):
            # Misconfigured (a setting, the helper, the program): fixing it lets sending resume.
            logger.error("mail_sender_could_not_run code=%s detail=%s", proc.returncode,
                         proc.stderr.decode("utf-8", "replace").strip()[:200])
            return 3, status, body if isinstance(body, dict) else {}
        return proc.returncode, status, body if isinstance(body, dict) else {}

    def send(self, *, to: str, subject: str, text: str, html_body: Optional[str]) -> SendResult:
        code, status, body = self._run(["send"], _fields(to=to, subject=subject, text=text, html=html_body or ""))
        if code == 0 and body.get("success") is not False:
            message_id = (body.get("result") or {}).get("message_id") if isinstance(body.get("result"), dict) else None
            return SendResult("sent", message_id=str(message_id)[:200] if message_id else None)
        error = _error_text(status, body)[:160]
        if _has_error(body, 10208, "recipient_plan_restricted"):
            return SendResult("needs_confirmation", error=error)
        if code == 2:
            return SendResult("failed", error=error)
        return SendResult("retry", error=error)

    def request_confirmation(self, email: str) -> bool:
        """True once Cloudflare has the address on its list (False: try again later)."""
        code, status, body = self._run(["confirm", email])
        if code == 0:
            return True
        if code == 2:
            # Refused, almost always because the address is already on the list (asked before and not
            # confirmed yet): keep waiting for that confirmation rather than retrying the send.
            logger.info("mail_confirmation_already_requested detail=%s", _error_text(status, body)[:160])
            return True
        logger.warning("mail_confirmation_request_failed detail=%s", _error_text(status, body)[:160])
        return False

    def confirmed_addresses(self) -> Optional[Set[str]]:
        found: Set[str] = set()
        for page in range(1, 21):
            code, _, body = self._run(["confirmed", str(page)])
            if code != 0:
                return None
            rows = body.get("result") or []
            for row in rows if isinstance(rows, list) else []:
                if isinstance(row, dict) and row.get("verified") and row.get("email"):
                    found.add(str(row["email"]).strip().lower())
            total = (body.get("result_info") or {}).get("total_count")
            if not isinstance(rows, list) or len(rows) < 50 or (isinstance(total, int) and page * 50 >= total):
                break
        return found


class CaptureTransport:
    """Writes each email as a JSON file in MAIL_CAPTURE_DIR instead of sending it (tests and QA)."""

    def __init__(self, directory: str):
        self.directory = Path(directory)

    def send(self, *, to: str, subject: str, text: str, html_body: Optional[str]) -> SendResult:
        self.directory.mkdir(parents=True, exist_ok=True)
        message_id = uuid.uuid4().hex
        path = self.directory / f"{datetime.utcnow():%Y%m%dT%H%M%S%f}-{message_id}.json"
        temporary = path.with_name(path.name + ".part")
        temporary.write_text(json.dumps({"to": to, "subject": subject, "text": text, "html": html_body,
                                         "messageId": message_id}), encoding="utf-8")
        temporary.replace(path)
        return SendResult("sent", message_id=message_id)

    def request_confirmation(self, email: str) -> bool:
        return True

    def confirmed_addresses(self) -> Optional[Set[str]]:
        return None


_test_transport = None


def set_transport_for_tests(transport) -> None:
    global _test_transport
    _test_transport = transport


def get_transport():
    if _test_transport is not None:
        return _test_transport
    mode = (settings.MAIL_TRANSPORT or "off").strip().lower()
    if mode == "capture" and settings.MAIL_CAPTURE_DIR:
        return CaptureTransport(settings.MAIL_CAPTURE_DIR)
    if (mode == "cloudflare" and settings.MAIL_SENDER_COMMAND and settings.MAIL_CLOUDFLARE_ACCOUNT_ID
            and settings.MAIL_FROM_ADDRESS):
        return CloudflareTransport(shlex.split(settings.MAIL_SENDER_COMMAND), settings.MAIL_CLOUDFLARE_ACCOUNT_ID,
                                   settings.MAIL_FROM_ADDRESS, settings.MAIL_FROM_NAME or "Thirdwheel")
    return None


def enabled() -> bool:
    return get_transport() is not None


# ---------------------------------------------------------------------------------------------
# The emails
# ---------------------------------------------------------------------------------------------

def first_name(name: Optional[str], fallback: str) -> str:
    words = (name or "").strip().split()
    value = "".join(ch for ch in (words[0] if words else "") if ch.isprintable())[:40]
    return value or fallback


def _subject(text: str) -> str:
    return " ".join(text.split())[:300]


def _app_url() -> Optional[str]:
    url = (settings.PUBLIC_APP_URL or "").strip().rstrip("/")
    return url if url.startswith(("https://", "http://")) else None


def _layout(paragraphs: List[str], button: Optional[tuple] = None, small: str = "") -> str:
    """A plain, warm HTML email. paragraphs and small are HTML that is already escaped."""
    body = "".join(f'<p style="margin:0 0 16px;font-size:16px;line-height:1.5;color:#211D1A">{p}</p>' for p in paragraphs)
    if button:
        label, url = button
        body += (f'<p style="margin:24px 0"><a href="{html.escape(url, quote=True)}" style="display:inline-block;'
                 'background:#211D1A;color:#FAF7F2;text-decoration:none;padding:12px 22px;border-radius:999px;'
                 f'font-size:16px;font-weight:600">{html.escape(label)}</a></p>')
    if small:
        body += f'<p style="margin:24px 0 0;font-size:13px;line-height:1.5;color:#8C847B">{small}</p>'
    return ('<!DOCTYPE html><html><body style="margin:0;padding:0;background:#F3EEE6">'
            '<div style="max-width:520px;margin:0 auto;padding:32px 24px;font-family:-apple-system,BlinkMacSystemFont,'
            '\'Segoe UI\',Helvetica,Arial,sans-serif">'
            '<p style="margin:0 0 24px;font-size:15px;font-weight:700;letter-spacing:0.02em;color:#5A524B">Thirdwheel</p>'
            f'<div style="background:#FAF7F2;border:1px solid #E2D9CD;border-radius:16px;padding:28px 24px">{body}</div>'
            '</div></body></html>')


def render_invite(*, inviter_name: Optional[str], to_email: str, invite_url: str):
    who = first_name(inviter_name, "Your partner")
    e_who, e_to = html.escape(who), html.escape(to_email)
    subject = _subject(f"{who} invited you to Thirdwheel")
    text = (
        f"{who} invited you to join them on Thirdwheel, an AI relationship coach for couples.\n\n"
        f"Join here: {invite_url}\n\n"
        f"Open the link on your phone and sign up with this email address ({to_email}), so you're connected "
        f"to {who}.\n\n"
        f"Your private sessions stay private: nothing you say in one is shared with {who}.\n\n"
        "If you weren't expecting this, you can ignore this email.\n\n— Thirdwheel\n"
    )
    page = _layout(
        [f"{e_who} invited you to join them on Thirdwheel, an AI relationship coach for couples.",
         f"Open the link on your phone and sign up with this email address ({e_to}), so you're connected to {e_who}."],
        button=("Join " + who, invite_url),
        small=(f"Your private sessions stay private: nothing you say in one is shared with {e_who}. "
               "If you weren't expecting this, you can ignore this email."),
    )
    return subject, text, page


def render_connected(*, to_inviter: bool, other_name: Optional[str]):
    other = first_name(other_name, "Your partner")
    e_other = html.escape(other)
    url = _app_url()
    if to_inviter:
        subject = _subject(f"{other} joined you on Thirdwheel")
        line = f"{other} accepted your invite, so the two of you are connected on Thirdwheel."
        e_line = f"{e_other} accepted your invite, so the two of you are connected on Thirdwheel."
    else:
        subject = _subject(f"You're connected with {other} on Thirdwheel")
        line = f"You and {other} are now connected on Thirdwheel."
        e_line = f"You and {e_other} are now connected on Thirdwheel."
    after = "Start a joint session together whenever you're both ready."
    privacy = "Private sessions stay private: nothing said in one is shared with your partner."
    text = f"{line}\n\n{after}" + (f" {url}" if url else "") + f"\n\n{privacy}\n\n— Thirdwheel\n"
    page = _layout([e_line, html.escape(after)], button=("Open Thirdwheel", url) if url else None, small=html.escape(privacy))
    return subject, text, page


def render_password_reset(*, code: str, minutes: int):
    subject = "Your Thirdwheel password reset code"
    text = (
        f"Your code is {code}\n\n"
        f"Enter it in Thirdwheel within {minutes} minutes to choose a new password.\n\n"
        "If you didn't ask for this, you can ignore this email: your password stays the same.\n\n— Thirdwheel\n"
    )
    page = _layout(
        ["Your code for choosing a new Thirdwheel password:",
         f'<span style="font-size:32px;font-weight:700;letter-spacing:0.18em">{html.escape(code)}</span>',
         f"Enter it in Thirdwheel within {minutes} minutes."],
        small="If you didn't ask for this, you can ignore this email: your password stays the same.",
    )
    return subject, text, page


# ---------------------------------------------------------------------------------------------
# Queueing (the caller commits, then calls wake())
# ---------------------------------------------------------------------------------------------

def _queue(db: Session, *, kind: str, to_email: str, subject: str, text: str, html_body: Optional[str],
           lifetime: timedelta, user_id=None, group_id=None) -> EmailOutbox:
    now = datetime.utcnow()
    row = EmailOutbox(
        id=uuid.uuid4(), kind=kind, to_email=to_email.strip().lower(), subject=subject, text_body=text,
        html_body=html_body, user_id=user_id, group_id=group_id, status=QUEUED, attempts=0,
        created_at=now, updated_at=now, next_attempt_at=now, expires_at=now + lifetime,
    )
    db.add(row)
    return row


def queue_partner_invite(db: Session, *, group: Group, inviter: User, invite_url: Optional[str]) -> str:
    """Queues the invite email for a pending relationship. Returns what the app should say."""
    if not enabled():
        return "not_sent"
    if group.status != "pending" or not group.partner2_email:
        return "not_sent"
    if not invite_url or not invite_url.startswith(("https://", "http://")):
        return "not_sent"  # a native-only link can't be opened from an email
    to = group.partner2_email.strip().lower()
    now = datetime.utcnow()
    latest = (
        db.query(EmailOutbox)
        .filter(EmailOutbox.group_id == group.id, EmailOutbox.kind == INVITE, EmailOutbox.to_email == to)
        .order_by(EmailOutbox.created_at.desc())
        .first()
    )
    if latest is not None and latest.status in ACTIVE:
        return APP_STATUS[latest.status]
    if latest is not None and latest.status == SENT and latest.sent_at and now - latest.sent_at < INVITE_RESEND_GAP:
        return "sent"
    today = (
        db.query(func.count(EmailOutbox.id))
        .filter(EmailOutbox.user_id == inviter.id, EmailOutbox.kind == INVITE,
                EmailOutbox.created_at >= now - timedelta(days=1))
        .scalar()
    )
    if today >= MAX_INVITE_EMAILS_PER_DAY:
        return "limit"
    subject, text, page = render_invite(inviter_name=inviter.name, to_email=to, invite_url=invite_url)
    _queue(db, kind=INVITE, to_email=to, subject=subject, text=text, html_body=page, lifetime=INVITE_LIFETIME,
           user_id=inviter.id, group_id=group.id)
    logger.info("mail_queued kind=%s", INVITE)
    return "sending"


def queue_partner_connected(db: Session, *, group: Group, inviter: User, invitee: User) -> None:
    """Tells both partners they're connected."""
    if not enabled():
        return
    for to_user, other, to_inviter in ((inviter, invitee, True), (invitee, inviter, False)):
        if not to_user.email:
            continue
        subject, text, page = render_connected(to_inviter=to_inviter, other_name=other.name)
        _queue(db, kind=CONNECTED, to_email=to_user.email, subject=subject, text=text, html_body=page,
               lifetime=CONNECTED_LIFETIME, user_id=to_user.id, group_id=group.id)
    logger.info("mail_queued kind=%s count=2", CONNECTED)


def queue_password_reset(db: Session, *, user: User, code: str, expires_at: datetime) -> None:
    minutes = max(1, round((expires_at - datetime.utcnow()).total_seconds() / 60))
    subject, text, page = render_password_reset(code=code, minutes=minutes)
    # Older unsent codes are useless now: only the newest one works.
    for old in (db.query(EmailOutbox)
                .filter(EmailOutbox.user_id == user.id, EmailOutbox.kind == RESET, EmailOutbox.status.in_(ACTIVE))
                .all()):
        _finish(old, EXPIRED)
    _queue(db, kind=RESET, to_email=user.email, subject=subject, text=text, html_body=page,
           lifetime=expires_at - datetime.utcnow(), user_id=user.id)
    logger.info("mail_queued kind=%s", RESET)


def invite_email_statuses(db: Session, user_id) -> List[Dict[str, object]]:
    """The latest invite email for each of this person's pending invites."""
    pending = db.query(Group).filter(Group.partner1_id == user_id, Group.status == "pending").all()
    out = []
    for group in pending:
        row = (db.query(EmailOutbox)
               .filter(EmailOutbox.group_id == group.id, EmailOutbox.kind == INVITE)
               .order_by(EmailOutbox.created_at.desc())
               .first())
        if row is None:
            continue
        out.append({
            "groupId": str(group.id),
            "email": row.to_email,
            "status": APP_STATUS.get(row.status, row.status),
            "updatedAt": (row.sent_at or row.updated_at or row.created_at).isoformat() + "Z",
        })
    return out


# ---------------------------------------------------------------------------------------------
# Sending
# ---------------------------------------------------------------------------------------------

def _finish(row: EmailOutbox, status: str, *, error: Optional[str] = None, message_id: Optional[str] = None) -> None:
    now = datetime.utcnow()
    row.status = status
    row.updated_at = now
    row.text_body = None
    row.html_body = None
    if error is not None:
        row.last_error = error[:160]
    if message_id:
        row.message_id = message_id
    if status == SENT:
        row.sent_at = now


def _retry_delay(attempts: int) -> timedelta:
    return timedelta(minutes=(1, 2, 5, 10, 30, 60, 120, 240)[min(max(attempts, 1), 8) - 1])


def _confirmation_check_delay(row: EmailOutbox, now: datetime) -> timedelta:
    waited = now - (row.confirmation_requested_at or row.created_at)
    return timedelta(minutes=2) if waited < timedelta(hours=1) else timedelta(minutes=10)


def _ask_for_confirmation(db: Session, transport, row: EmailOutbox, now: datetime) -> None:
    """The address isn't confirmed yet: get Cloudflare to send the person a confirmation link (once a day)."""
    recent = (db.query(EmailOutbox.id)
              .filter(EmailOutbox.to_email == row.to_email,
                      EmailOutbox.confirmation_requested_at >= now - timedelta(days=1))
              .first())
    if recent is None:
        asked_today = (db.query(func.count(func.distinct(EmailOutbox.to_email)))
                       .filter(EmailOutbox.confirmation_requested_at >= now - timedelta(days=1))
                       .scalar())
        if asked_today >= MAX_CONFIRMATION_REQUESTS_PER_DAY:
            logger.warning("mail_confirmation_limit_reached kind=%s", row.kind)
            _finish(row, FAILED, error="confirmation limit for today reached")
            return
        if not transport.request_confirmation(row.to_email):
            row.next_attempt_at = now + _retry_delay(row.attempts)
            return
    row.confirmation_requested_at = row.confirmation_requested_at or now
    row.status = AWAITING
    row.next_attempt_at = now + timedelta(minutes=1)
    logger.info("mail_awaiting_confirmation kind=%s id=%s", row.kind, row.id)


def process_outbox_once(now: Optional[datetime] = None) -> float:
    """Sends what's due. Returns how many seconds until something else is due."""
    transport = get_transport()
    if transport is None:
        return IDLE_SECONDS
    now = now or datetime.utcnow()
    with SessionLocal() as db:
        for row in (db.query(EmailOutbox)
                    .filter(EmailOutbox.status.in_(ACTIVE), EmailOutbox.expires_at <= now)
                    .with_for_update(skip_locked=True).all()):
            _finish(row, EXPIRED)
            logger.info("mail_expired kind=%s id=%s", row.kind, row.id)
        db.commit()

        waiting = (db.query(EmailOutbox)
                   .filter(EmailOutbox.status == AWAITING, EmailOutbox.next_attempt_at <= now)
                   .with_for_update(skip_locked=True).limit(100).all())
        if waiting:
            confirmed = transport.confirmed_addresses()
            for row in waiting:
                if confirmed is not None and row.to_email in confirmed:
                    row.status = QUEUED
                    row.next_attempt_at = now
                    logger.info("mail_address_confirmed kind=%s id=%s", row.kind, row.id)
                else:
                    row.next_attempt_at = now + _confirmation_check_delay(row, now)
            db.commit()

        due = (db.query(EmailOutbox)
               .filter(EmailOutbox.status == QUEUED, EmailOutbox.next_attempt_at <= now)
               .order_by(EmailOutbox.created_at)
               .with_for_update(skip_locked=True).limit(BATCH).all())
        for row in due:
            result = transport.send(to=row.to_email, subject=row.subject, text=row.text_body or "", html_body=row.html_body)
            row.attempts = (row.attempts or 0) + 1
            row.updated_at = now
            if result.outcome == "sent":
                _finish(row, SENT, message_id=result.message_id)
                logger.info("mail_sent kind=%s id=%s", row.kind, row.id)
            elif result.outcome == "needs_confirmation":
                _ask_for_confirmation(db, transport, row, now)
            elif result.outcome == "retry" and row.attempts < MAX_SEND_ATTEMPTS:
                row.last_error = (result.error or "")[:160]
                row.next_attempt_at = now + _retry_delay(row.attempts)
                logger.warning("mail_retry kind=%s id=%s attempt=%s detail=%s", row.kind, row.id, row.attempts, result.error)
            else:
                _finish(row, FAILED, error=result.error or "failed")
                logger.warning("mail_failed kind=%s id=%s detail=%s", row.kind, row.id, result.error)
            db.commit()

        next_due = (db.query(func.min(EmailOutbox.next_attempt_at))
                    .filter(EmailOutbox.status.in_(ACTIVE)).scalar())
    if next_due is None:
        return IDLE_SECONDS
    return min(IDLE_SECONDS, max(1.0, (next_due - datetime.utcnow()).total_seconds()))


_loop: Optional[asyncio.AbstractEventLoop] = None
_wake_event: Optional[asyncio.Event] = None


def wake() -> None:
    """Makes the loop look at the outbox now (call after committing a queued email)."""
    loop, event = _loop, _wake_event
    if loop is None or event is None or loop.is_closed():
        return
    try:
        loop.call_soon_threadsafe(event.set)
    except RuntimeError:
        pass


async def run_mail_loop() -> None:
    """Started with the app once the database is ready; runs until shutdown."""
    global _loop, _wake_event
    if get_transport() is None:
        logger.info("mail_off")
        return
    _loop, _wake_event = asyncio.get_running_loop(), asyncio.Event()
    logger.info("mail_loop_started transport=%s", (settings.MAIL_TRANSPORT or "").lower())
    try:
        while True:
            try:
                delay = await asyncio.to_thread(process_outbox_once)
            except Exception:  # noqa: BLE001 - keep sending later emails
                logger.exception("mail_loop_pass_failed")
                delay = 60.0
            try:
                await asyncio.wait_for(_wake_event.wait(), timeout=delay)
            except asyncio.TimeoutError:
                pass
            _wake_event.clear()
    finally:
        _loop = _wake_event = None
