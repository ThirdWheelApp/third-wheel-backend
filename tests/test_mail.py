"""Email: partner invites, "you're connected" notes, password-reset codes and the outbox loop."""

import json
import logging
import os
import stat
import sys
import textwrap
import uuid
from datetime import datetime, timedelta

import pytest

from app.services import mail

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
db_required = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)


class FakeTransport:
    """Records emails. plan_restricted makes unconfirmed addresses wait, like Cloudflare's free plan."""

    def __init__(self):
        self.sent = []
        self.confirmation_requests = []
        self.confirmed = set()
        self.plan_restricted = False
        self.outcomes = []  # forced results for the next sends

    def send(self, *, to, subject, text, html_body):
        if self.outcomes:
            outcome = self.outcomes.pop(0)
            if outcome != "sent":
                return mail.SendResult(outcome, error=f"HTTP 500: forced {outcome}")
        elif self.plan_restricted and to not in self.confirmed:
            return mail.SendResult("needs_confirmation", error="HTTP 403: 10208 recipient_plan_restricted")
        self.sent.append({"to": to, "subject": subject, "text": text, "html": html_body})
        return mail.SendResult("sent", message_id=f"m-{len(self.sent)}")

    def request_confirmation(self, email):
        self.confirmation_requests.append(email)
        return True

    def confirmed_addresses(self):
        return set(self.confirmed)


# ---------------------------------------------------------------------------
# The emails themselves
# ---------------------------------------------------------------------------

def test_invite_email_has_the_link_and_escapes_names():
    subject, text, page = mail.render_invite(
        inviter_name="<b>Sam</b> Rivera", to_email="jo@example.com", invite_url="https://tw.example.org/onboarding?a=1&b=2"
    )
    assert subject == "<b>Sam</b> invited you to Thirdwheel"
    assert "https://tw.example.org/onboarding?a=1&b=2" in text
    assert "jo@example.com" in text and "AI relationship coach" in text
    assert "<b>Sam</b>" not in page and "&lt;b&gt;Sam&lt;/b&gt;" in page
    assert 'href="https://tw.example.org/onboarding?a=1&amp;b=2"' in page
    assert "therap" not in (text + page).lower()


def test_subjects_never_carry_line_breaks_and_names_have_fallbacks():
    subject, _, _ = mail.render_invite(inviter_name="Sam\r\nBcc: x@example.com", to_email="jo@example.com",
                                       invite_url="https://tw.example.org/x")
    assert "\n" not in subject and "\r" not in subject
    assert mail.first_name(None, "Your partner") == "Your partner"
    assert mail.first_name("   ", "Your partner") == "Your partner"
    assert mail.first_name("Zoë  Lee", "x") == "Zoë"
    subject, text, _ = mail.render_connected(to_inviter=False, other_name="")
    assert subject == "You're connected with Your partner on Thirdwheel"


def test_password_reset_email_has_the_code_but_not_in_the_subject():
    subject, text, page = mail.render_password_reset(code="042817", minutes=30)
    assert "042817" not in subject
    assert "042817" in text and "042817" in page and "30 minutes" in text


def test_tw_mail_stdin_format():
    assert mail._fields(to="a@b.co", text="é\n") == b"to 6\na@b.co\ntext 3\n\xc3\xa9\n\n"


def _fake_tw_mail(tmp_path, script_body):
    """A stand-in for tw-mail: a Python script that answers like it."""
    path = tmp_path / "fake-tw-mail"
    path.write_text(f"#!{sys.executable}\n" + textwrap.dedent(script_body))
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return mail.CloudflareTransport([str(path)], "0" * 32, "noreply@tw.example.org", "Thirdwheel")


def test_cloudflare_transport_reads_tw_mail_answers(tmp_path):
    transport = _fake_tw_mail(tmp_path, """
        import json, os, sys
        args = sys.argv[1:]
        data = sys.stdin.buffer.read()
        assert "AUTH_JWT_SECRET" not in os.environ and "DATABASE_URL" not in os.environ
        assert os.environ["TW_MAIL_FROM_ADDRESS"] == "noreply@tw.example.org"
        if args == ["send"]:
            to = data.split(b"\\n")[1].decode()
            if to == "new@example.com":
                print("HTTP 403"); print(json.dumps({"success": False, "errors": [{"code": 10208, "message": "email.sending.error.email.recipient_plan_restricted"}]})); sys.exit(2)
            if to == "busy@example.com":
                print("HTTP 429"); print(json.dumps({"success": False, "errors": [{"code": 10004, "message": "throttled"}]})); sys.exit(3)
            if to == "bad@example.com":
                print("HTTP 400"); print(json.dumps({"success": False, "errors": [{"code": 10202, "message": "invalid"}]})); sys.exit(2)
            print("HTTP 200"); print(json.dumps({"success": True, "result": {"message_id": "abc"}}))
        elif args[0] == "confirm":
            if args[1] == "known@example.com":
                print("HTTP 400"); print(json.dumps({"success": False, "errors": [{"code": 1000, "message": "some other wording"}]})); sys.exit(2)
            if args[1] == "later@example.com":
                print("HTTP 503"); print(json.dumps({"success": False, "errors": []})); sys.exit(3)
            print("HTTP 200"); print(json.dumps({"success": True, "result": {"email": args[1], "verified": None}}))
        elif args[0] == "confirmed":
            page = int(args[1])
            rows = [{"email": f"P{page}-{i}@Example.com", "verified": "2026-12-24T00:00:00Z"} for i in range(50 if page == 1 else 3)]
            rows.append({"email": "pending@example.com", "verified": None})
            print("HTTP 200"); print(json.dumps({"success": True, "result": rows, "result_info": {"total_count": 53}}))
    """)
    ok = transport.send(to="jo@example.com", subject="s", text="t", html_body=None)
    assert (ok.outcome, ok.message_id) == ("sent", "abc")
    assert transport.send(to="new@example.com", subject="s", text="t", html_body=None).outcome == "needs_confirmation"
    assert transport.send(to="busy@example.com", subject="s", text="t", html_body=None).outcome == "retry"
    bad = transport.send(to="bad@example.com", subject="s", text="t", html_body=None)
    assert bad.outcome == "failed" and "10202" in bad.error
    assert transport.request_confirmation("someone@example.com") is True
    assert transport.request_confirmation("known@example.com") is True  # already on the list
    assert transport.request_confirmation("later@example.com") is False  # Cloudflare busy: try again later
    confirmed = transport.confirmed_addresses()
    assert len(confirmed) == 53 and "p2-0@example.com" in confirmed and "pending@example.com" not in confirmed


def test_cloudflare_transport_survives_a_missing_or_broken_program(tmp_path, caplog):
    missing = mail.CloudflareTransport([str(tmp_path / "nope")], "0" * 32, "a@b.co", "T")
    assert missing.send(to="jo@example.com", subject="s", text="t", html_body=None).outcome == "retry"
    assert missing.confirmed_addresses() is None
    broken = _fake_tw_mail(tmp_path, """
        import sys
        sys.stderr.write("tw-mail: TW_MAIL_ACCOUNT_ID must be the 32-character Cloudflare account id\\n"); sys.exit(64)
    """)
    with caplog.at_level(logging.ERROR):
        assert broken.send(to="jo@example.com", subject="s", text="t", html_body=None).outcome == "retry"
    assert "mail_sender_could_not_run" in caplog.text


def test_capture_transport_writes_one_file_per_email(tmp_path):
    transport = mail.CaptureTransport(str(tmp_path / "mail"))
    result = transport.send(to="jo@example.com", subject="Hi", text="Body", html_body="<p>Body</p>")
    # (On the external drive macOS adds a "._" sidecar file next to each one: readers skip those.)
    (written,) = [f for f in (tmp_path / "mail").glob("*.json") if not f.name.startswith("._")]
    assert json.loads(written.read_text())["to"] == "jo@example.com"
    assert result.outcome == "sent"


def test_email_is_off_unless_configured(monkeypatch):
    mail.set_transport_for_tests(None)
    monkeypatch.setattr(mail.settings, "MAIL_TRANSPORT", "cloudflare")
    monkeypatch.setattr(mail.settings, "MAIL_SENDER_COMMAND", None)
    assert mail.get_transport() is None
    monkeypatch.setattr(mail.settings, "MAIL_TRANSPORT", "off")
    assert not mail.enabled()


# ---------------------------------------------------------------------------
# Through the API, against the isolated test database
# ---------------------------------------------------------------------------

@pytest.fixture()
def fake():
    transport = FakeTransport()
    yield transport
    mail.set_transport_for_tests(None)


@pytest.fixture()
def client(fake, monkeypatch):
    from fastapi.testclient import TestClient

    from app.db.database import Base, engine
    from app.main import app
    from app.services import auth_service

    async def no_loop():
        return None

    # Each test runs the outbox itself (process_outbox_once), so the background loop stays off.
    monkeypatch.setattr(mail, "run_mail_loop", no_loop)
    monkeypatch.setattr(mail.settings, "INVITE_REDIRECT_URL", "https://tw.example.org/")
    monkeypatch.setattr(mail.settings, "PUBLIC_APP_URL", "https://tw.example.org")
    auth_service._failures.clear()
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    mail.set_transport_for_tests(fake)
    with TestClient(app) as test_client:
        yield test_client
    mail.set_transport_for_tests(None)
    Base.metadata.drop_all(bind=engine)
    auth_service._failures.clear()


def _signup(client, email, name, password="pass-word-1"):
    response = client.post("/api/auth/signup", json={"email": email, "password": password, "name": name})
    assert response.status_code == 200, response.text
    return response.json()


def _auth(session):
    return {"Authorization": f"Bearer {session['accessToken']}"}


def _invite(client, session, partner="jo@example.com", redirect="https://phishing.example.net/x"):
    return client.post("/api/users/invite-partner", headers=_auth(session), json={
        "partnerEmail": partner, "inviterName": "ignored", "redirectTo": redirect,
    })


def _outbox():
    from app.db.database import SessionLocal
    from app.db.models import EmailOutbox

    with SessionLocal() as db:
        return [
            {c.name: getattr(row, c.name) for c in row.__table__.columns}
            for row in db.query(EmailOutbox).order_by(EmailOutbox.created_at).all()
        ]


@db_required
def test_inviting_a_partner_emails_them_a_link_to_this_server_only(client, fake):
    sam = _signup(client, "sam@example.com", "Sam Rivera")
    response = _invite(client, sam)
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["emailStatus"] == "sending"
    assert body["inviteUrl"].startswith("https://phishing.example.net/onboarding?")  # the app's own share link

    mail.process_outbox_once()
    (sent,) = fake.sent
    assert sent["to"] == "jo@example.com"
    assert sent["subject"] == "Sam invited you to Thirdwheel"
    assert "https://tw.example.org/onboarding?" in sent["text"]
    assert "phishing" not in sent["text"] + sent["html"]
    assert f"groupId={body['groupId']}" in sent["text"]

    (row,) = _outbox()
    assert row["status"] == "sent" and row["text_body"] is None and row["html_body"] is None

    status = client.get("/api/groups/invite-emails", headers=_auth(sam)).json()["invites"]
    assert [(s["email"], s["status"]) for s in status] == [("jo@example.com", "sent")]

    # Asking again straight away doesn't email them twice.
    assert _invite(client, sam).json()["emailStatus"] == "sent"
    assert len(_outbox()) == 1


@db_required
def test_invite_emails_are_limited_per_day(client, fake):
    sam = _signup(client, "sam@example.com", "Sam")
    statuses = [_invite(client, sam, partner=f"p{i}@example.com").json()["emailStatus"] for i in range(6)]
    assert statuses == ["sending"] * 5 + ["limit"]


@db_required
def test_an_unconfirmed_address_waits_for_cloudflares_confirmation_then_gets_the_email(client, fake):
    fake.plan_restricted = True
    sam = _signup(client, "sam@example.com", "Sam")
    _invite(client, sam)

    mail.process_outbox_once()
    assert fake.sent == [] and fake.confirmation_requests == ["jo@example.com"]
    (row,) = _outbox()
    assert row["status"] == "awaiting_confirmation" and row["text_body"]
    status = client.get("/api/groups/invite-emails", headers=_auth(sam)).json()["invites"][0]["status"]
    assert status == "waiting_for_confirmation"

    # Not confirmed yet: nothing is sent and Cloudflare isn't asked again.
    mail.process_outbox_once(now=datetime.utcnow() + timedelta(minutes=3))
    assert fake.sent == [] and fake.confirmation_requests == ["jo@example.com"]

    fake.confirmed.add("jo@example.com")
    mail.process_outbox_once(now=datetime.utcnow() + timedelta(minutes=6))
    assert [s["to"] for s in fake.sent] == ["jo@example.com"]
    assert _outbox()[0]["status"] == "sent"


@db_required
def test_temporary_failures_are_retried_and_old_emails_expire(client, fake):
    sam = _signup(client, "sam@example.com", "Sam")
    _invite(client, sam)
    fake.outcomes = ["retry"]
    mail.process_outbox_once()
    row = _outbox()[0]
    assert row["status"] == "queued" and row["attempts"] == 1 and "forced retry" in row["last_error"]
    mail.process_outbox_once()  # not due yet
    assert fake.sent == []
    mail.process_outbox_once(now=datetime.utcnow() + timedelta(minutes=2))
    assert len(fake.sent) == 1

    _invite(client, sam, partner="other@example.com")
    mail.process_outbox_once(now=datetime.utcnow() + timedelta(days=8))
    rows = {r["to_email"]: r for r in _outbox()}
    assert rows["other@example.com"]["status"] == "expired" and rows["other@example.com"]["text_body"] is None


@db_required
def test_permanent_failures_stop(client, fake):
    sam = _signup(client, "sam@example.com", "Sam")
    _invite(client, sam)
    fake.outcomes = ["failed"]
    mail.process_outbox_once()
    row = _outbox()[0]
    assert row["status"] == "failed" and row["text_body"] is None
    assert client.get("/api/groups/invite-emails", headers=_auth(sam)).json()["invites"][0]["status"] == "failed"


@db_required
def test_accepting_an_invite_emails_both_partners_once(client, fake):
    sam = _signup(client, "sam@example.com", "Sam Rivera")
    invite = _invite(client, sam).json()
    mail.process_outbox_once()
    jo = _signup(client, "jo@example.com", "Jo Park")
    accepted = client.post("/api/groups/accept-invite", headers=_auth(jo),
                           json={"invitedBy": sam["user"]["id"], "groupId": invite["groupId"]})
    assert accepted.status_code == 200, accepted.text
    assert accepted.json()["status"] == "active"

    mail.process_outbox_once()
    connected = {s["to"]: s["subject"] for s in fake.sent[1:]}
    assert connected == {
        "sam@example.com": "Jo joined you on Thirdwheel",
        "jo@example.com": "You're connected with Sam on Thirdwheel",
    }
    assert all("https://tw.example.org" in s["text"] for s in fake.sent[1:])

    again = client.post("/api/groups/accept-invite", headers=_auth(jo), json={"invitedBy": sam["user"]["id"]})
    assert again.status_code == 200
    mail.process_outbox_once()
    assert len(fake.sent) == 3


@db_required
def test_password_reset_by_emailed_code(client, fake):
    old = _signup(client, "sam@example.com", "Sam", password="old-password-1")
    unknown = client.post("/api/auth/password-reset/request", json={"email": "nobody@example.com"})
    known = client.post("/api/auth/password-reset/request", json={"email": " SAM@example.com "})
    assert unknown.status_code == known.status_code == 200
    assert unknown.json() == known.json()

    mail.process_outbox_once()
    (sent,) = fake.sent
    assert sent["to"] == "sam@example.com"
    code = next(word for word in sent["text"].split() if word.isdigit() and len(word) == 6)
    wrong = "000000" if code != "000000" else "111111"

    bad = client.post("/api/auth/password-reset/confirm",
                      json={"email": "sam@example.com", "code": wrong, "newPassword": "new-password-1"})
    assert bad.status_code == 400 and "code" in bad.json()["detail"]
    short = client.post("/api/auth/password-reset/confirm",
                        json={"email": "sam@example.com", "code": code, "newPassword": "x"})
    assert short.status_code == 400

    done = client.post("/api/auth/password-reset/confirm",
                       json={"email": "sam@example.com", "code": f" {code[:3]} {code[3:]} ", "newPassword": "new-password-1"})
    assert done.status_code == 200, done.text
    assert done.json()["accessToken"] and done.json()["user"]["email"] == "sam@example.com"

    # Signed in elsewhere before: those sessions end. The old password no longer works; the new one does.
    assert client.post("/api/auth/refresh", json={"refresh_token": old["refreshToken"]}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "sam@example.com", "password": "old-password-1"}).status_code == 401
    assert client.post("/api/auth/login", json={"email": "sam@example.com", "password": "new-password-1"}).status_code == 200

    # A code works once.
    reused = client.post("/api/auth/password-reset/confirm",
                         json={"email": "sam@example.com", "code": code, "newPassword": "another-pass-1"})
    assert reused.status_code == 400


@db_required
def test_a_reset_code_allows_five_wrong_tries_and_expires(client, fake):
    from app.db.database import SessionLocal
    from app.db.models import PasswordResetCode

    _signup(client, "sam@example.com", "Sam")
    client.post("/api/auth/password-reset/request", json={"email": "sam@example.com"})
    mail.process_outbox_once()
    code = next(w for w in fake.sent[0]["text"].split() if w.isdigit() and len(w) == 6)
    wrong = "000000" if code != "000000" else "111111"
    for _ in range(5):
        client.post("/api/auth/password-reset/confirm", json={"email": "sam@example.com", "code": wrong, "newPassword": "new-password-1"})
    locked = client.post("/api/auth/password-reset/confirm", json={"email": "sam@example.com", "code": code, "newPassword": "new-password-1"})
    assert locked.status_code == 400

    client.post("/api/auth/password-reset/request", json={"email": "sam@example.com"})
    mail.process_outbox_once()
    code = next(w for w in fake.sent[1]["text"].split() if w.isdigit() and len(w) == 6)
    with SessionLocal() as db:
        db.query(PasswordResetCode).update({PasswordResetCode.expires_at: datetime.utcnow() - timedelta(seconds=1)})
        db.commit()
    expired = client.post("/api/auth/password-reset/confirm", json={"email": "sam@example.com", "code": code, "newPassword": "new-password-1"})
    assert expired.status_code == 400


@db_required
def test_only_the_newest_code_works_and_requests_are_throttled(client, fake):
    _signup(client, "sam@example.com", "Sam")
    for _ in range(3):
        assert client.post("/api/auth/password-reset/request", json={"email": "sam@example.com"}).status_code == 200
    assert client.post("/api/auth/password-reset/request", json={"email": "sam@example.com"}).status_code == 429

    mail.process_outbox_once()
    # Three codes were made, but the two older emails were dropped before sending.
    assert len(fake.sent) == 1
    rows = _outbox()
    assert sorted(r["status"] for r in rows) == ["expired", "expired", "sent"]


@db_required
def test_reset_reopens_an_account_from_before_sign_in_moved(client, fake):
    from app.db.database import SessionLocal
    from app.db.models import User

    with SessionLocal() as db:
        db.add(User(id=uuid.uuid4(), email="legacy@example.com", name="Lee", password_hash=None))
        db.commit()
    client.post("/api/auth/password-reset/request", json={"email": "legacy@example.com"})
    mail.process_outbox_once()
    code = next(w for w in fake.sent[0]["text"].split() if w.isdigit() and len(w) == 6)
    done = client.post("/api/auth/password-reset/confirm",
                       json={"email": "legacy@example.com", "code": code, "newPassword": "brand-new-1"})
    assert done.status_code == 200, done.text


@db_required
def test_reset_needs_email_to_be_on(client, fake):
    mail.set_transport_for_tests(None)
    off = client.post("/api/auth/password-reset/request", json={"email": "sam@example.com"})
    assert off.status_code == 503
    assert client.post("/api/auth/password-reset/request", json={"email": "not-an-email"}).status_code == 400


@db_required
def test_with_email_off_invites_still_work_as_links(client, fake):
    mail.set_transport_for_tests(None)
    sam = _signup(client, "sam@example.com", "Sam")
    response = _invite(client, sam)
    assert response.status_code == 200
    assert response.json()["emailStatus"] == "not_sent" and response.json()["inviteUrl"]
    assert _outbox() == []


@db_required
def test_deleting_an_account_deletes_its_emails_and_codes(client, fake):
    from app.db.database import SessionLocal
    from app.db.models import PasswordResetCode

    sam = _signup(client, "sam@example.com", "Sam")
    _invite(client, sam)
    client.post("/api/auth/password-reset/request", json={"email": "sam@example.com"})
    assert len(_outbox()) == 2
    deleted = client.delete("/api/users/me", headers=_auth(sam))
    assert deleted.status_code == 200, deleted.text
    assert _outbox() == []
    with SessionLocal() as db:
        assert db.query(PasswordResetCode).count() == 0


@db_required
def test_addresses_and_codes_never_reach_the_logs(client, fake, caplog):
    with caplog.at_level(logging.DEBUG):
        sam = _signup(client, "sam@example.com", "Sam")
        _invite(client, sam)
        client.post("/api/auth/password-reset/request", json={"email": "sam@example.com"})
        fake.plan_restricted = True
        mail.process_outbox_once()
    code = next((w for s in fake.sent for w in s["text"].split() if w.isdigit() and len(w) == 6), None)
    assert "jo@example.com" not in caplog.text and "sam@example.com" not in caplog.text
    if code:
        assert code not in caplog.text
