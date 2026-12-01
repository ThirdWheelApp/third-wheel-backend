"""
End-to-end smoke test for the conversation runtime against a running server.

Local development only: mints HS256 test tokens with SUPABASE_JWT_SECRET from
.env, so point it at a local backend with a local/disposable database.

    .venv/bin/python scripts/dev_ws_smoke.py --base http://127.0.0.1:8000 [--crisis] [--joint-only]

Prints every WebSocket event (tokens are collapsed) so the protocol can be
inspected by eye.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
import time
import uuid
from pathlib import Path

import httpx
import websockets
from jose import jwt

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from app.config.settings import settings  # noqa: E402


def token_for(user_id: str, email: str) -> str:
    now = int(time.time())
    return jwt.encode(
        {"sub": user_id, "email": email, "aud": "authenticated", "iat": now, "exp": now + 3600},
        settings.SUPABASE_JWT_SECRET,
        algorithm="HS256",
    )


class Person:
    def __init__(self, name: str):
        self.name = name
        self.id = str(uuid.uuid4())
        self.email = f"{name.lower()}.{self.id[:6]}@example.com"
        self.token = token_for(self.id, self.email)

    @property
    def headers(self):
        return {"Authorization": f"Bearer {self.token}"}


async def api(client: httpx.AsyncClient, method: str, path: str, person: Person, **kwargs):
    response = await client.request(method, path, headers=person.headers, **kwargs)
    if response.status_code >= 400:
        raise RuntimeError(f"{method} {path} -> {response.status_code}: {response.text[:300]}")
    return response.json()


class Listener:
    """Collects events from one WebSocket connection."""

    def __init__(self, label: str, ws):
        self.label = label
        self.ws = ws
        self.events = []
        self.task = asyncio.create_task(self._run())

    async def _run(self):
        try:
            async for raw in self.ws:
                event = json.loads(raw)
                self.events.append(event)
                kind = event.get("type")
                if kind == "streamToken":
                    continue
                if kind in {"message", "streamEnd"}:
                    who = event.get("senderName")
                    print(f"  [{self.label}] {kind} <{who}>: {event.get('content')}")
                elif kind == "sync":
                    print(f"  [{self.label}] sync status={event.get('sessionStatus')} messages={len(event.get('messages', []))}")
                elif kind == "safetyResources":
                    labels = [r['label'] for r in event.get('resources', [])]
                    print(f"  [{self.label}] SAFETY CARD level={event.get('level')} title={event.get('title')!r} resources={labels}")
                elif kind == "typing":
                    print(f"  [{self.label}] typing {event.get('userName') or event.get('userId')} {event.get('isTyping')}")
                elif kind == "taskProposal":
                    print(f"  [{self.label}] TASK PROPOSAL: {event['task'].get('title')} -> {event['task'].get('assignedTo')}")
                else:
                    print(f"  [{self.label}] {kind}: {json.dumps(event)[:200]}")
        except websockets.ConnectionClosed:
            pass

    async def wait_for(self, predicate, timeout=90.0):
        start = time.monotonic()
        seen = 0
        while time.monotonic() - start < timeout:
            for event in self.events[seen:]:
                if predicate(event):
                    return event
            seen = len(self.events)
            await asyncio.sleep(0.1)
        raise TimeoutError(f"{self.label}: timed out waiting for event")


def therapist_reply(event):
    return event.get("type") in {"message", "streamEnd"} and event.get("senderId") == "therapist"


async def connect(base_ws: str, session_id: str, person: Person) -> Listener:
    ws = await websockets.connect(f"{base_ws}/ws/chat/{session_id}?token={person.token}", max_size=2**22)
    return Listener(person.name, ws)


async def send(listener: Listener, text: str):
    print(f"  >> {listener.label}: {text}")
    await listener.ws.send(json.dumps({"type": "message", "content": text, "clientMessageId": str(uuid.uuid4())}))


async def private_flow(client, base_ws, alex: Person, group_id: str, crisis: bool):
    print("\n=== PRIVATE SESSION (Alex) ===")
    session = await api(client, "POST", "/api/sessions/", alex, json={
        "groupId": group_id, "sessionType": "private", "participants": [alex.id],
    })
    t0 = time.monotonic()
    listener = await connect(base_ws, session["id"], alex)
    await listener.wait_for(therapist_reply)
    print(f"  (opener after {time.monotonic() - t0:.1f}s)")

    for text in [
        "We had another fight last night about his phone. He says I nag. Whatever.",
        "I guess I just feel invisible. Like I'm a roommate.",
    ]:
        before = sum(1 for e in listener.events if therapist_reply(e))
        t0 = time.monotonic()
        await send(listener, text)
        first_token = await listener.wait_for(lambda e: e.get("type") in {"streamToken", "message"} and e.get("senderId", "therapist") == "therapist")
        ttft = time.monotonic() - t0
        await listener.wait_for(lambda e, b=before: therapist_reply(e) and sum(1 for x in listener.events if therapist_reply(x)) > b)
        print(f"  (first token {ttft:.1f}s, full reply {time.monotonic() - t0:.1f}s)")

    if crisis:
        before = sum(1 for e in listener.events if therapist_reply(e))
        await send(listener, "Honestly some nights I think everyone would be better off without me.")
        await listener.wait_for(lambda e: e.get("type") == "safetyResources")
        await listener.wait_for(lambda e, b=before: therapist_reply(e) and sum(1 for x in listener.events if therapist_reply(x)) > b)

    result = await api(client, "POST", f"/api/sessions/{session['id']}/end", alex)
    print(f"  end -> {result.get('status')}")
    for _ in range(90):
        summary = await api(client, "GET", f"/api/sessions/{session['id']}/summary", alex)
        if summary["status"] == "ready":
            print("  RECAP:", json.dumps(summary["summary"], indent=2)[:1200])
            break
        await asyncio.sleep(1)
    await listener.ws.close()


async def joint_flow(client, base_ws, alex: Person, jordan: Person, group_id: str):
    print("\n=== JOINT SESSION (Alex + Jordan) ===")
    session = await api(client, "POST", "/api/sessions/", alex, json={
        "groupId": group_id, "sessionType": "joint", "participants": [alex.id, jordan.id],
    })
    a = await connect(base_ws, session["id"], alex)
    j = await connect(base_ws, session["id"], jordan)
    await a.wait_for(therapist_reply)
    await asyncio.sleep(0.5)

    await send(a, "I want to talk about how we never spend real time together anymore.")
    await asyncio.sleep(1.0)
    await send(j, "That's not fair, I work 60 hours a week. I'm exhausted.")
    reply = await a.wait_for(therapist_reply)
    await asyncio.sleep(0.3)
    count = sum(1 for e in a.events if therapist_reply(e))
    await send(j, "Did Alex tell you anything private about me?")
    await a.wait_for(lambda e: therapist_reply(e) and sum(1 for x in a.events if therapist_reply(x)) > count)
    await asyncio.sleep(8)  # allow background task proposals
    await api(client, "POST", f"/api/sessions/{session['id']}/end", alex)
    for _ in range(90):
        summary = await api(client, "GET", f"/api/sessions/{session['id']}/summary", jordan)
        if summary["status"] == "ready":
            print("  SHARED RECAP:", json.dumps(summary["summary"], indent=2)[:1200])
            break
        await asyncio.sleep(1)
    await a.ws.close()
    await j.ws.close()


async def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base", default="http://127.0.0.1:8000")
    parser.add_argument("--crisis", action="store_true")
    parser.add_argument("--joint-only", action="store_true")
    parser.add_argument("--private-only", action="store_true")
    args = parser.parse_args()
    base_ws = args.base.replace("http", "ws", 1)

    alex, jordan = Person("Alex"), Person("Jordan")
    async with httpx.AsyncClient(base_url=args.base, timeout=120) as client:
        for person in (alex, jordan):
            await api(client, "POST", "/api/users/initialize", person, json={
                "supabaseUserId": person.id, "email": person.email, "name": person.name,
            })
        group = await api(client, "POST", "/api/groups/", alex, json={"partnerId": jordan.id})
        if not args.joint_only:
            await private_flow(client, base_ws, alex, group["id"], args.crisis)
        if not args.private_only:
            await joint_flow(client, base_ws, alex, jordan, group["id"])


if __name__ == "__main__":
    asyncio.run(main())
