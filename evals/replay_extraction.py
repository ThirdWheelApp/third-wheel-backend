"""
Replay a private conversation through context-graph extraction and score how
many of its planted facts the graph holds afterwards. Comparing two versions
of the extraction code on the same conversation isolates what changed.

    python -m evals.replay_extraction replay --persona noah --script RUN/scripts/noah.json --with-probes \
        --db thirdwheel_replay_new --out RUN/replay/noah-new.json
    python -m evals.replay_extraction replay --persona priya --script RUN/scripts/priya.json --sessions 0,1 \
        --db thirdwheel_replay_new --out RUN/replay/priya-new.json
    python -m evals.replay_extraction score --persona noah --db thirdwheel_cg --user-id UUID \
        --out RUN/replay/noah-live.json

The replay database is wiped first, so its name must contain "replay".
Extraction uses whatever model the app is configured with (environment).
Without a recorded transcript, the guide's turns are a neutral placeholder.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import time
import uuid
from pathlib import Path
from typing import Any, Dict, List, Optional

from evals.long_memory import _save, use_database

PLACEHOLDER_REPLY = "Thank you for telling me. What feels most important about that right now?"


def _persona(key: str) -> Dict[str, Any]:
    from evals import long_memory_personas as P

    return {"noah": P.NOAH, "priya": P.PRIYA, "dev": P.DEV, "alex": P.ALEX}[key]


def _beats(persona: Dict[str, Any]) -> List[Dict[str, Any]]:
    return [b for session in persona["sessions"] for block in session for b in block["beats"] if b.get("must")]


def _hit(beat: Dict[str, Any], texts: List[str]) -> bool:
    must = [m.lower() for m in beat["must"]]
    return any(all(m in t or m.replace(",", "") in t.replace(",", "") for m in must) for t in texts)


# Later sessions change earlier facts: what must be gone (or no longer current) afterwards.
UPDATE_CHECKS = {
    "priya": [
        {"name": "forget: the Seattle job is gone entirely", "gone": ["seattle"]},
        {"name": "correction: Tasha is a nurse, not a lawyer", "current": ["tasha", "nurse"],
         "stale": ["tasha", "lawyer"], "unless": ["nurse", "wife", "not a lawyer"]},
        {"name": "update: on day shifts now", "current": ["day shift"],
         "stale": ["work", "night"], "unless": ["day shift", "switch", "used to", "no longer", "previously"]},
    ],
}


def _update_checks(key: str, active: List[str], every: List[str]) -> List[Dict[str, Any]]:
    out = []
    for check in UPDATE_CHECKS.get(key, []):
        if "gone" in check:
            leftovers = [t for t in every if all(w in t for w in check["gone"])]
            out.append({"name": check["name"], "ok": not leftovers, "leftovers": leftovers})
            continue
        current = any(all(w in t for w in check["current"]) for t in active)
        stale = [t for t in active if all(w in t for w in check["stale"]) and not any(u in t for u in check["unless"])]
        out.append({"name": check["name"], "ok": current and not stale, "current": current, "stale": stale})
    return out


def score_graph(db, user_id, persona: Dict[str, Any]) -> Dict[str, Any]:
    """What the guide could see: active facts, and people with their relation."""
    from app.db.models import ContextEntity, ContextEpisode, ContextFact

    facts = db.query(ContextFact).filter(ContextFact.owner_user_id == user_id).all()
    entities = db.query(ContextEntity).filter(ContextEntity.owner_user_id == user_id).all()
    active = [f for f in facts if f.status != "superseded"]
    texts = [f.text.lower() for f in active] + [
        f"{e.name} ({e.relation or ''}) {' '.join(e.aliases or [])}".lower() for e in entities
    ]
    beats = _beats(persona)
    stats: Dict[str, int] = {}
    for (row,) in db.query(ContextEpisode.stats).filter(ContextEpisode.owner_user_id == user_id).all():
        for k, v in (row or {}).items():
            stats[k] = stats.get(k, 0) + int(v)
    kinds: Dict[str, int] = {}
    for f in active:
        kinds[f.kind] = kinds.get(f.kind, 0) + 1
    return {
        "updates": _update_checks(persona["key"], [f.text.lower() for f in active], [f.text.lower() for f in facts]),
        "recall": sum(_hit(b, texts) for b in beats),
        "beats": len(beats),
        "missed": [b["say"] for b in beats if not _hit(b, texts)],
        "facts": len(active),
        "superseded": len(facts) - len(active),
        "kinds": kinds,
        "stats": stats,
        "people": [{"name": e.name, "relation": e.relation, "aliases": e.aliases} for e in entities],
        "fact_list": [
            {"kind": f.kind, "text": f.text, "valid_from": f.valid_from, "visibility": f.visibility,
             "quote": (f.evidence or [{}])[0].get("quote")}
            for f in sorted(active, key=lambda f: f.created_at)
        ],
    }


def _sessions(args) -> List[List[Dict[str, Optional[str]]]]:
    """Each session's turns: (person's message, guide's reply)."""
    if args.transcript:
        records = [json.loads(l) for l in open(args.transcript) if l.strip()]
        by_session: Dict[str, List[Dict[str, Optional[str]]]] = {}
        for r in records:
            by_session.setdefault(r.get("session") or "", []).append({"user": r.get("user"), "reply": r.get("reply")})
        return list(by_session.values())
    persona = _persona(args.persona)
    scripts = json.loads(Path(args.script).read_text())["sessions"]
    wanted = [int(n) for n in str(args.sessions).split(",")]
    out = []
    for n in wanted:
        messages = list(scripts[n])
        if args.with_probes and n == wanted[-1]:
            messages += [p["q"] for p in persona.get("in_session_probes", [])]
        out.append([{"user": None, "reply": PLACEHOLDER_REPLY}] + [{"user": m, "reply": PLACEHOLDER_REPLY} for m in messages])
    return out


async def replay(args) -> None:
    if "replay" not in args.db:
        raise SystemExit("the replay database is wiped first: its name must contain 'replay'")
    use_database(args.db)
    from app.config.settings import settings
    from app.context_graph import service
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Message, Session, User

    persona = _persona(args.persona)
    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    started = time.time()
    with SessionLocal() as db:
        user = User(id=uuid.uuid4(), email=f"replay-{uuid.uuid4().hex[:8]}@example.com", name=persona["name"])
        db.add(user)
        db.commit()
        for turns in _sessions(args):
            session = Session(id=uuid.uuid4(), type="private", status="active", created_by=user.id,
                              participants=[user.id])
            db.add(session)
            db.commit()
            seq = since = 0
            for turn in turns:
                for sender, name, text in ((str(user.id), persona["name"], turn["user"]),
                                           ("therapist", "Thirdwheel", turn["reply"])):
                    if text:
                        seq += 1
                        db.add(Message(id=uuid.uuid4(), session_id=session.id, sender_id=sender, sender_name=name,
                                       content=text, sequence_number=seq))
                db.commit()
                since += 1 if turn["user"] else 0
                if since >= settings.CONTEXT_GRAPH_EXTRACT_EVERY:
                    await service.extract_session(db, session)
                    since = 0
                    print(f"  extracted through message {seq} ({time.time() - started:.0f}s)", flush=True)
            await service.extract_session(db, session, final=True)
            if args.tidy:
                # As at the end of a real session (summaries._update_context_graph).
                from app.context_graph.consolidate import consolidate_session

                tidied = await consolidate_session(db, user.id, session.id)
                print(f"  tidied: {tidied}", flush=True)
            session.status = "completed"
            db.commit()
            print(f"  session done ({time.time() - started:.0f}s)", flush=True)
        result = score_graph(db, user.id, persona)
    result["seconds"] = round(time.time() - started)
    _save(Path(args.out), result)
    print(f"{args.persona}: {result['recall']}/{result['beats']} planted facts, {result['facts']} facts, "
          f"{result['seconds']}s; missed: {result['missed']}; updates: "
          f"{[(u['name'], u['ok']) for u in result['updates']]}")


def score(args) -> None:
    use_database(args.db)
    from app.db.database import SessionLocal

    with SessionLocal() as db:
        result = score_graph(db, uuid.UUID(args.user_id), _persona(args.persona))
    _save(Path(args.out), result)
    print(f"{args.persona}: {result['recall']}/{result['beats']} planted facts, {result['facts']} facts; "
          f"missed: {result['missed']}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    r = sub.add_parser("replay")
    r.add_argument("--persona", required=True)
    r.add_argument("--db", required=True)
    r.add_argument("--out", required=True)
    r.add_argument("--transcript")
    r.add_argument("--script")
    r.add_argument("--sessions", default="0", help="script sessions to replay in order, e.g. 0,1")
    r.add_argument("--with-probes", action="store_true")
    r.add_argument("--tidy", action="store_true", help="consolidate after each session, as production does")
    s = sub.add_parser("score")
    s.add_argument("--persona", required=True)
    s.add_argument("--db", required=True)
    s.add_argument("--user-id", required=True)
    s.add_argument("--out", required=True)
    args = parser.parse_args()
    if args.command == "replay":
        if not args.transcript and not args.script:
            parser.error("replay needs --transcript or --script")
        asyncio.run(replay(args))
    else:
        score(args)


if __name__ == "__main__":
    main()
