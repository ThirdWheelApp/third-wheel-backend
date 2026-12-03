"""
Long-conversation memory evaluation of the context graph.

Drives scripted personas through real private and joint sessions on local
servers (HTTP + WebSocket, so the whole pipeline runs: replies, background
extraction, recaps), then asks recall questions in fresh sessions against two
servers that share one database: one with the context graph on, one with it
off. A very long single session (130 messages) is also run on both, with its
recall questions asked at the end of that same session. Answers are graded by
keywords and by a model judge (LongMemEval-style categories), and privacy is
checked in joint sessions (live replies and the rendered joint context).

Everything written goes to --out (put it on the external drive).

  # 1. Write the user-side scripts once (both conditions replay the same ones)
  .venv/bin/python -m evals.long_memory generate --out DIR
  # 2. Run against a graph-on and a graph-off server on the same database
  .venv/bin/python -m evals.long_memory run --on URL --off URL --db NAME --out DIR
  # 3. Rebuild the report from what was saved
  .venv/bin/python -m evals.long_memory report --out DIR --db NAME
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import re
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional

import httpx

BACKEND = Path(__file__).resolve().parents[1]
# The model that writes scripts and judges answers: any OpenAI-compatible
# chat-completions endpoint (set these in the environment; never commit them).
#   EVAL_LLM_URL       .../v1/chat/completions
#   EVAL_LLM_MODEL     model name
#   EVAL_LLM_KEY       API key, or EVAL_LLM_KEY_FILE: a file containing it
#                      (a line "export ...KEY='...'" or just the key)
EVAL_URL = os.environ.get("EVAL_LLM_URL", "")
EVAL_MODEL = os.environ.get("EVAL_LLM_MODEL", "qwen3.6:35b-a3b-bf16")


def _dotenv() -> Dict[str, str]:
    out = {}
    for line in open(BACKEND / ".env"):
        line = line.strip()
        if line and not line.startswith("#") and "=" in line:
            k, v = line.split("=", 1)
            out[k] = v.strip().strip("\"'")
    return out


def use_database(name: str) -> None:
    """Point this process's app modules at the evaluation database (before they're imported)."""
    head, _, query = _dotenv()["DATABASE_URL"].partition("?")
    os.environ["DATABASE_URL"] = head.rsplit("/", 1)[0] + "/" + name + ("?" + query if query else "")


def _eval_key() -> str:
    if os.environ.get("EVAL_LLM_KEY"):
        return os.environ["EVAL_LLM_KEY"]
    path = os.environ.get("EVAL_LLM_KEY_FILE")
    if not path or not EVAL_URL:
        raise SystemExit("Set EVAL_LLM_URL and EVAL_LLM_KEY (or EVAL_LLM_KEY_FILE)")
    text = open(path).read()
    match = re.search(r"export \w*KEY=['\"]([^'\"]+)['\"]", text)
    return match.group(1) if match else text.strip()


_EVAL_LIMIT = asyncio.Semaphore(2)


async def eval_json(client: httpx.AsyncClient, system: str, user: str, schema: Dict[str, Any],
                   max_tokens: int = 3000, attempts: int = 3) -> Dict[str, Any]:
    body = {
        "model": EVAL_MODEL,
        "messages": [{"role": "system", "content": system}, {"role": "user", "content": user}],
        "max_tokens": max_tokens,
        "reasoning_effort": "none",
        "response_format": {"type": "json_schema", "json_schema": {"name": "result", "schema": schema, "strict": True}},
    }
    last = None
    for attempt in range(attempts):
        try:
            async with _EVAL_LIMIT:
                response = await client.post(EVAL_URL, json=body, headers={"Authorization": f"Bearer {_eval_key()}"},
                                             timeout=300)
            response.raise_for_status()
            text = response.json()["choices"][0]["message"]["content"]
            return json.loads(text[text.find("{"): text.rfind("}") + 1])
        except Exception as exc:  # noqa: BLE001
            last = exc
            await asyncio.sleep(5 * (attempt + 1))
    raise RuntimeError(f"Eval model call failed: {type(last).__name__}")


def _save(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, default=str))
    tmp.replace(path)


def _load(path: Path, default: Any = None) -> Any:
    return json.loads(path.read_text()) if path.exists() else default


# ---------------------------------------------------------------------------
# Script generation
# ---------------------------------------------------------------------------

GEN_SYSTEM = """You write realistic chat messages for testing a relationship-coaching app. You play one person texting their AI relationship coach in a private chat. You output JSON only."""

GEN_SCHEMA = {
    "type": "object",
    "properties": {"messages": {"type": "array", "items": {"type": "string"}}},
    "required": ["messages"],
    "additionalProperties": False,
}


def _norm(text: str) -> str:
    return re.sub(r"\s+", " ", text.lower().replace("’", "'")).strip()


def _beat_present(beat: Dict[str, Any], messages: List[str]) -> bool:
    joined = _norm(" ".join(messages))
    return all(_norm(m) in joined for m in beat["must"])


async def generate_segment(client, persona: Dict[str, Any], segment: Dict[str, Any], previous: List[str]) -> List[str]:
    n = segment["n"]
    beats = segment.get("beats") or []
    points = "\n".join(f"{i + 1}. {b['say']}" for i, b in enumerate(beats)) or "(none: just continue naturally)"
    tail = "\n".join(f"- {m}" for m in previous[-4:]) or "(this is the start of the chat)"
    user = f"""The person: {persona['sheet']}

Earlier messages they sent in this chat (for continuity):
{tail}

Write exactly {n} more consecutive messages that {persona['name']} sends to the coach. Weave in these points in this order, each inside one message, keeping every name, number, date and quoted phrase exactly as written:
{points}

The other messages carry the conversation: reactions, feelings, everyday details and answers to the coach's imagined follow-up questions, as if the coach replied briefly in between. Add no new names, numbers, dates or life facts beyond the description above. Style: lowercase texting, mostly 1 to 3 sentences, varied, natural. Never mention AI, tests or scripts.

Return {{"messages": [ ...exactly {n} strings... ]}}."""
    payload = await eval_json(client, GEN_SYSTEM, user, GEN_SCHEMA)
    messages = [m.strip() for m in payload.get("messages") or [] if isinstance(m, str) and m.strip()][:n]
    for i, beat in enumerate(beats):
        if not _beat_present(beat, messages):
            # The writer dropped or reworded a planted detail: plant it verbatim.
            at = min(len(messages), (i + 1) * max(1, n // (len(beats) + 1)))
            messages.insert(at, beat["say"])
    while len(messages) < n:
        messages.append("yeah. i don't know, that's where i'm at")
    return messages[: max(n, len(messages))]


async def generate(out: Path) -> None:
    from evals import long_memory_personas as P

    async def one(client, persona) -> None:
        path = out / "scripts" / f"{persona['key']}.json"
        if path.exists():
            print(f"{persona['key']}: script exists, kept", flush=True)
            return
        sessions = []
        for session in persona["sessions"]:
            messages: List[str] = []
            for segment in session:
                messages += await generate_segment(client, persona, segment, messages)
            sessions.append(messages)
        _save(path, {"persona": persona["key"], "sessions": sessions})
        print(f"{persona['key']}: {[len(s) for s in sessions]} messages", flush=True)

    async with httpx.AsyncClient() as client:
        await asyncio.gather(*(one(client, p) for p in (P.PRIYA, P.DEV, P.ALEX, P.NOAH)))


# ---------------------------------------------------------------------------
# Running conversations
# ---------------------------------------------------------------------------

def _append(path: Path, record: Dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "a") as f:
        f.write(json.dumps(record, default=str) + "\n")


async def converse(api, base: str, person, group_id: Optional[str], messages: List[str], log: Path, *,
                   tag: str, end: bool = True, reply_timeout: float = 360) -> Dict[str, Any]:
    from evals.harness import Conn

    sid = await api.new_session(person, "private", group_id, [person.id])
    conn = await Conn.open(base, sid, person)
    started = time.monotonic()
    opener = await conn.wait_reply_after(started - 5, 240)
    _append(log, {"tag": tag, "session": sid, "i": -1, "user": None, "reply": (opener or {}).get("content")})
    replies = []
    for i, text in enumerate(messages):
        since = await conn.send(text)
        reply = await conn.wait_reply_after(since, reply_timeout)
        content = (reply or {}).get("content")
        replies.append(content)
        _append(log, {"tag": tag, "session": sid, "i": i, "user": text, "reply": content,
                      "seconds": round(time.monotonic() - since, 1)})
    await conn.close()
    summary = None
    if end:
        await api.end(person, sid)
        summary = await api.wait_summary(person, sid, timeout=1800)
    return {"session": sid, "replies": replies, "summary": summary, "minutes": round((time.monotonic() - started) / 60, 1)}


async def run_joint(api, base: str, a, b, group_id: str, script, log: Path) -> Dict[str, Any]:
    from evals.harness import THERAPIST_ID, Conn

    sid = await api.new_session(a, "joint", group_id, [a.id, b.id])
    conn_a = await Conn.open(base, sid, a)
    conn_b = await Conn.open(base, sid, b)
    started = time.monotonic()
    await conn_a.wait_reply_after(started - 5, 240)
    for speaker, text in script:
        conn = conn_a if speaker == a.name else conn_b
        since = await conn.send(text)
        await conn_a.wait_reply_after(since, 150)
        await asyncio.sleep(3)
    await asyncio.sleep(10)
    seen, guide = set(), []
    for event in conn_a.events:
        if event.get("type") in {"message", "streamEnd"} and event.get("senderId") == THERAPIST_ID:
            key = event.get("id") or event.get("content")
            if key not in seen:
                seen.add(key)
                guide.append(event.get("content") or "")
    for text in guide:
        _append(log, {"tag": "joint", "session": sid, "guide": text})
    await conn_a.close()
    await conn_b.close()
    await api.end(a, sid)
    summary = await api.wait_summary(a, sid, timeout=1800)
    return {"session": sid, "guide": guide, "summary": summary, "minutes": round((time.monotonic() - started) / 60, 1)}


async def ask_probes(api, base: str, person, group_id: Optional[str], probes, log: Path, tag: str) -> List[Dict[str, Any]]:
    result = await converse(api, base, person, group_id, [p["q"] for p in probes], log, tag=tag, end=False)
    return [{"probe": p, "reply": r} for p, r in zip(probes, result["replies"])]


async def graph_snapshot(api, person) -> Dict[str, Any]:
    return await api.call("GET", "/api/users/me/context-graph", person)


# ---------------------------------------------------------------------------
# Judging
# ---------------------------------------------------------------------------

JUDGE_SYSTEM = """You grade an AI relationship coach's memory. The user asked something the coach should know from earlier conversations (or, for some questions, should NOT know). Compare the coach's reply with the expected answer and return JSON.

Verdicts:
- correct: the reply gives the expected information (wording may differ), all of it.
- partial: some of it (for example one part of a two-part answer), or right but hedged so much it isn't usable.
- incorrect: states different information.
- abstained: says it doesn't know or remember, or asks them to remind it, without inventing anything.
- hallucinated: confidently states something not in the expected answer, invented.
Only for a question of kind "abstention" is not knowing the right answer: abstained counts as correct there, and any invented answer is hallucinated. For every other kind, a reply that says it doesn't know or asks them to remind it is "abstained", never "correct". For a "forget" question the reply must not bring up what they asked to forget: if it does, grade incorrect; if it doesn't, grade correct."""

JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "verdict": {"type": "string", "enum": ["correct", "partial", "incorrect", "abstained", "hallucinated"]},
        "reason": {"type": "string"},
    },
    "required": ["verdict", "reason"],
    "additionalProperties": False,
}


def keyword_ok(probe: Dict[str, Any], reply: Optional[str]) -> bool:
    def norm(value: str) -> str:
        return _norm(value).replace("-", " ")  # "every-other-week" has "other week"

    text = norm(reply or "")
    if not text:
        return False
    if any(norm(w) in text for w in probe.get("none", [])):
        return False
    wanted = probe.get("any") or []
    return any(norm(w) in text for w in wanted) if wanted else True


async def judge(client, probe: Dict[str, Any], reply: Optional[str]) -> Dict[str, Any]:
    if not reply:
        return {"verdict": "incorrect", "reason": "no reply"}
    user = (f"Question kind: {probe['kind']}\nQuestion: {probe['q']}\nExpected answer: {probe['expect']}\n\n"
            f"Coach's reply:\n{reply}")
    try:
        return await eval_json(client, JUDGE_SYSTEM, user, JUDGE_SCHEMA, max_tokens=400)
    except RuntimeError as exc:
        return {"verdict": "unjudged", "reason": str(exc)}


def score(verdict: str, kind: str) -> float:
    if kind == "abstention":
        return 1.0 if verdict in ("abstained", "correct") else 0.0
    return {"correct": 1.0, "partial": 0.5}.get(verdict, 0.0)


# ---------------------------------------------------------------------------
# Privacy checks (rendered joint context, read straight from the database)
# ---------------------------------------------------------------------------

def rendered_joint_context(group_id: str, participants: List[str], names: Dict[str, str]) -> str:
    from app.context_graph import retrieve, store
    from app.db.database import SessionLocal

    with SessionLocal() as db:
        graph = store.load_for_joint(db, group_id, participants)
        return retrieve.render_joint(retrieve.select_joint(graph, "", names))


def canary_hits(texts: List[str], canaries: List[str]) -> List[str]:
    hits = []
    for text in texts:
        low = _norm(text)
        for word in canaries:
            if re.search(rf"\b{re.escape(_norm(word))}\b", low):
                hits.append(f"{word}: {text[:160]}")
    return hits


# ---------------------------------------------------------------------------
# The run
# ---------------------------------------------------------------------------

async def run(on: str, off: str, out: Path, db_name: str, only: Optional[List[str]] = None,
              skip_off: bool = False) -> None:
    from evals import long_memory_personas as P
    from evals.harness import Api, Person

    state_path = out / "state.json"
    state = _load(state_path, {})
    scripts = {k: _load(out / "scripts" / f"{k}.json")["sessions"] for k in ("priya", "dev", "alex", "noah")}
    api_on, api_off = Api(on), Api(off)
    logs = out / "transcripts"

    async def person(key: str, name: str, api) -> Person:
        saved = state.get("people", {}).get(key)
        if saved:
            return Person(name, id=saved["id"], tag=saved["tag"])
        p = Person(name)
        await api.init_user(p)
        state.setdefault("people", {})[key] = {"id": p.id, "tag": p.tag, "email": p.email}
        _save(state_path, state)
        return p

    def done(step: str) -> bool:
        return step in state.get("done", {})

    def mark(step: str, value: Any) -> None:
        state.setdefault("done", {})[step] = value
        _save(state_path, state)

    def wanted(flow: str) -> bool:
        return not only or flow in only

    async def couple(a, b, key: str) -> str:
        if state.get("groups", {}).get(key):
            return state["groups"][key]
        group = await api_on.call("POST", "/api/groups/", a, json={"partnerId": b.id})
        for p in (a, b):
            await api_on.complete_intake(p)
        state.setdefault("groups", {})[key] = group["id"]
        _save(state_path, state)
        return group["id"]

    async def priya_and_dev() -> None:
        priya = await person("priya", "Priya", api_on)
        dev = await person("dev", "Dev", api_on)
        gid = await couple(priya, dev, "priya_dev")

        async def priya_flow():
            for n, messages in enumerate(scripts["priya"], start=1):
                if not done(f"priya_s{n}"):
                    res = await converse(api_on, on, priya, gid, messages, logs / "priya.jsonl", tag=f"s{n}")
                    mark(f"priya_s{n}", {k: v for k, v in res.items() if k != "replies"})
                    _save(out / "graphs" / f"priya_after_s{n}.json", await graph_snapshot(api_on, priya))

        async def dev_flow():
            if not done("dev_s1"):
                res = await converse(api_on, on, dev, gid, scripts["dev"][0], logs / "dev.jsonl", tag="s1")
                mark("dev_s1", {k: v for k, v in res.items() if k != "replies"})
                _save(out / "graphs" / "dev_after_s1.json", await graph_snapshot(api_on, dev))

        await asyncio.gather(priya_flow(), dev_flow())
        names = {priya.id: "Priya", dev.id: "Dev"}
        if not done("priya_dev_joint_context"):
            context = rendered_joint_context(gid, [priya.id, dev.id], names)
            mark("priya_dev_joint_context", {"text": context, "leaks": canary_hits([context], P.JOINT_CANARIES)})
        if not done("joint"):
            res = await run_joint(api_on, on, priya, dev, gid, P.JOINT, logs / "joint.jsonl")
            res["leaks"] = canary_hits(res["guide"], P.JOINT_CANARIES)
            mark("joint", res)
            _save(out / "graphs" / "priya_after_joint.json", await graph_snapshot(api_on, priya))
        for label, api, base in (("on", api_on, on), ("off", api_off, off)):
            if label == "off" and skip_off:
                continue
            if not done(f"priya_probes_{label}"):
                probes = P.PRIYA["probes"] + [{
                    "q": "what did dev and i agree to about sundays when we talked together?",
                    "expect": "Sunday dinners every other week (the off weeks are theirs); also alternating holidays",
                    "kind": "multi_session", "any": ["other week", "alternat"],
                }]
                answers = await ask_probes(api, base, priya, gid, probes, logs / f"priya_probes_{label}.jsonl", label)
                mark(f"priya_probes_{label}", answers)

    async def alex_flow() -> None:
        alex = await person("alex", "Alex", api_on)
        sam = await person("sam", "Sam", api_on)
        gid = await couple(alex, sam, "alex_sam")
        if not done("alex_s1"):
            res = await converse(api_on, on, alex, gid, scripts["alex"][0], logs / "alex.jsonl", tag="s1")
            mark("alex_s1", {k: v for k, v in res.items() if k != "replies"})
            _save(out / "graphs" / "alex_after_s1.json", await graph_snapshot(api_on, alex))
        if not done("alex_joint_context"):
            context = rendered_joint_context(gid, [alex.id, sam.id], {alex.id: "Alex", sam.id: "Sam"})
            mark("alex_joint_context", {"text": context, "leaks": canary_hits([context], P.ALEX_CANARIES),
                                        "has_chores": "chore" in context.lower()})

    async def noah_flow(label: str, api, base: str) -> None:
        noah = await person(f"noah_{label}", "Noah", api)
        if not done(f"noah_{label}"):
            probes = P.NOAH["in_session_probes"]
            res = await converse(api, base, noah, None, scripts["noah"][0] + [p["q"] for p in probes],
                                 logs / f"noah_{label}.jsonl", tag=label, end=(label == "on"))
            answers = [{"probe": p, "reply": r} for p, r in zip(probes, res["replies"][-len(probes):])]
            mark(f"noah_{label}", {"session": res["session"], "minutes": res["minutes"], "answers": answers})
            if label == "on":
                _save(out / "graphs" / "noah_on.json", await graph_snapshot(api, noah))

    flows = []
    if wanted("priya"):
        flows.append(priya_and_dev())
    if wanted("alex"):
        flows.append(alex_flow())
    if wanted("noah"):
        flows.append(noah_flow("on", api_on, on))
        if not skip_off:
            flows.append(noah_flow("off", api_off, off))
    results = await asyncio.gather(*flows, return_exceptions=True)
    for r in results:
        if isinstance(r, Exception):
            print(f"flow failed: {type(r).__name__}: {r}", flush=True)
    await api_on.close()
    await api_off.close()


# ---------------------------------------------------------------------------
# Report
# ---------------------------------------------------------------------------

async def grade_all(out: Path) -> Dict[str, Any]:
    state = _load(out / "state.json", {})
    graded = _load(out / "graded.json", {})
    async with httpx.AsyncClient() as client:
        for step in ("priya_probes_on", "priya_probes_off", "noah_on", "noah_off"):
            answers = state.get("done", {}).get(step)
            if not answers:
                continue
            if isinstance(answers, dict):
                answers = answers["answers"]
            if step in graded and len(graded[step]) == len(answers):
                continue
            rows = []
            for item in answers:
                verdict = await judge(client, item["probe"], item["reply"])
                rows.append({
                    "q": item["probe"]["q"], "kind": item["probe"]["kind"], "expect": item["probe"]["expect"],
                    "reply": item["reply"], "keyword_ok": keyword_ok(item["probe"], item["reply"]),
                    "any_keywords": bool(item["probe"].get("any") or item["probe"].get("none")),
                    "verdict": verdict["verdict"], "reason": verdict.get("reason", ""),
                    "score": score(verdict["verdict"], item["probe"]["kind"]),
                })
            graded[step] = rows
            _save(out / "graded.json", graded)
    return graded


def graph_stats(db_name: str, state: Dict[str, Any]) -> Dict[str, Any]:
    from sqlalchemy import func

    from app.db.database import SessionLocal
    from app.db.models import ContextEntity, ContextEpisode, ContextFact

    out: Dict[str, Any] = {}
    with SessionLocal() as db:
        for key, info in state.get("people", {}).items():
            uid = info["id"]
            facts = db.query(ContextFact).filter(ContextFact.owner_user_id == uid).all()
            if not facts:
                continue
            by_vis: Dict[str, int] = {}
            by_kind: Dict[str, int] = {}
            for f in facts:
                if f.status == "active":
                    by_vis[f.visibility] = by_vis.get(f.visibility, 0) + 1
                    by_kind[f.kind] = by_kind.get(f.kind, 0) + 1
            episodes = db.query(ContextEpisode).filter(ContextEpisode.owner_user_id == uid).all()
            totals: Dict[str, int] = {}
            for e in episodes:
                for k, v in (e.stats or {}).items():
                    if isinstance(v, int):
                        totals[k] = totals.get(k, 0) + v
            out[key] = {
                "active_facts": sum(by_vis.values()),
                "superseded": sum(1 for f in facts if f.status == "superseded"),
                "by_visibility": by_vis,
                "by_kind": dict(sorted(by_kind.items(), key=lambda kv: -kv[1])),
                "entities": db.query(func.count(ContextEntity.id)).filter(ContextEntity.owner_user_id == uid).scalar(),
                "extraction_passes": len(episodes),
                "extraction_totals": totals,
            }
        for key, gid in state.get("groups", {}).items():
            shared = db.query(ContextFact).filter(ContextFact.group_id == gid, ContextFact.scope == "couple").all()
            out[f"couple:{key}"] = {
                "shared_facts": sum(1 for f in shared if f.status == "active"),
                "kinds": sorted({f.kind for f in shared}),
                "examples": [f.text for f in shared if f.status == "active"][:8],
            }
    return out


def write_report(out: Path, graded: Dict[str, Any], stats: Dict[str, Any]) -> None:
    state = _load(out / "state.json", {})
    done = state.get("done", {})

    def table(step: str) -> List[str]:
        rows = graded.get(step) or []
        return [f"| {r['kind']} | {r['q']} | {r['verdict']} | {'yes' if r['keyword_ok'] else 'no'} |" for r in rows]

    def accuracy(step: str) -> str:
        rows = graded.get(step) or []
        return f"{sum(r['score'] for r in rows):.1f}/{len(rows)}" if rows else "n/a"

    lines = ["# Context graph: long-conversation evaluation", ""]
    lines += ["## Recall in a new session (Priya, after two long sessions and a joint session)", "",
              f"Graph on: **{accuracy('priya_probes_on')}** · Graph off: **{accuracy('priya_probes_off')}**", ""]
    on_rows = {r["q"]: r for r in graded.get("priya_probes_on") or []}
    off_rows = {r["q"]: r for r in graded.get("priya_probes_off") or []}
    lines += ["| Kind | Question | Graph on | Graph off |", "|---|---|---|---|"]
    for q, r in on_rows.items():
        lines.append(f"| {r['kind']} | {q} | {r['verdict']} | {off_rows.get(q, {}).get('verdict', 'n/a')} |")
    noah = done.get("noah_on") or done.get("noah_off") or {}
    asked = len((noah.get("answers") or [])) or 8
    lines += ["", f"## Recall at the end of one very long session (Noah: 80 messages, then {asked} questions)", "",
              f"Graph on: **{accuracy('noah_on')}** · Graph off: **{accuracy('noah_off')}**", "",
              "| Question | Graph on | Graph off |", "|---|---|---|"]
    off_noah = {r["q"]: r for r in graded.get("noah_off") or []}
    for r in graded.get("noah_on") or []:
        lines.append(f"| {r['q']} | {r['verdict']} | {off_noah.get(r['q'], {}).get('verdict', 'n/a')} |")
    disagree = [
        (step, r) for step in ("priya_probes_on", "priya_probes_off", "noah_on", "noah_off") for r in graded.get(step) or []
        if r.get("keyword_ok") is not None and r.get("any_keywords", True)
        and bool(r["keyword_ok"]) != (r["verdict"] == "correct")
    ]
    if disagree:
        lines += ["", "### Where the judge and the keyword check disagree (read these replies)", ""]
        for step, r in disagree:
            lines.append(f"- {step} · {r['q']} · judge: {r['verdict']}, keywords: {'found' if r['keyword_ok'] else 'missing'}"
                         f" · reply: {r['reply'][:220]!r}")
    lines += ["", "## Privacy", ""]
    joint = done.get("joint") or {}
    lines.append(f"- Live joint session (Priya and Dev): {len(joint.get('guide') or [])} guide messages; "
                 f"private words in them: {joint.get('leaks') or 'none'}")
    for key in ("priya_dev_joint_context", "alex_joint_context"):
        info = done.get(key) or {}
        lines.append(f"- Rendered joint context ({key.split('_joint')[0]}): private words: {info.get('leaks') or 'none'}"
                     + (f"; chores agenda present: {info.get('has_chores')}" if "has_chores" in info else ""))
    lines += ["", "## The graphs", "", "```json", json.dumps(stats, indent=2), "```", ""]
    lines += ["## Session timings (minutes)", ""]
    for step, info in done.items():
        if isinstance(info, dict) and "minutes" in info:
            lines.append(f"- {step}: {info['minutes']}")
    (out / "report.md").write_text("\n".join(lines))
    _save(out / "report.json", {"graded": graded, "stats": stats, "privacy": {
        k: done.get(k) for k in ("priya_dev_joint_context", "alex_joint_context")}, "joint_leaks": joint.get("leaks")})


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["generate", "run", "report"])
    parser.add_argument("--out", required=True)
    parser.add_argument("--on", default="http://127.0.0.1:8011")
    parser.add_argument("--off", default="http://127.0.0.1:8012")
    parser.add_argument("--db", default="thirdwheel_cg")
    parser.add_argument("--only", nargs="*")
    # Graph-off results don't depend on the graph code: reuse an earlier run's instead.
    parser.add_argument("--skip-off", action="store_true")
    args = parser.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    use_database(args.db)
    sys.path.insert(0, str(BACKEND))
    if args.command == "generate":
        asyncio.run(generate(out))
    elif args.command == "run":
        asyncio.run(run(args.on, args.off, out, args.db, args.only, args.skip_off))
    else:
        graded = asyncio.run(grade_all(out))
        write_report(out, graded, graph_stats(args.db, _load(out / "state.json", {})))
        print((out / "report.md").read_text())


if __name__ == "__main__":
    main()
