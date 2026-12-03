"""
Choosing what the guide should see this turn, and rendering it.

Each person's graph is small (hundreds to a few thousand facts), so retrieval
runs in process with no embedding service or graph database:
- BM25 over each fact's text plus the names of the people and topics it involves;
- personalized PageRank over the fact-entity graph (and fact-fact links),
  seeded by the people and topics just mentioned and by the best text matches,
  so a question about "his mom" also brings up the Sunday dinners;
- salience: importance, how often it came up, how recently it was confirmed.
Pinned kinds (boundaries, safety, goals, commitments) and items to raise are
always considered first; a token budget keeps the result small.
"""

from __future__ import annotations

import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from datetime import datetime
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

from app.context_graph import schema as S
from app.context_graph.store import GEntity, GFact, Graph

# ---------------------------------------------------------------------------
# Text
# ---------------------------------------------------------------------------

_STOP = set("""
a about above after again against all am an and any are aren't as at be because been before being below between
both but by can can't cannot could couldn't did didn't do does doesn't doing don't down during each few for from
further had hadn't has hasn't have haven't having he he'd he'll he's her here here's hers herself him himself his
how how's i i'd i'll i'm i've if in into is isn't it it's its itself let's me more most mustn't my myself no nor not
of off on once only or other ought our ours ourselves out over own same shan't she she'd she'll she's should
shouldn't so some such than that that's the their theirs them themselves then there there's these they they'd
they'll they're they've this those through to too under until up very was wasn't we we'd we'll we're we've were
weren't what what's when when's where where's which while who who's whom why why's with won't would wouldn't you
you'd you'll you're you've your yours yourself yourselves just really like know think yeah ok okay im dont get got
also even still lot kind thing things something anything said says say tell told feel feels felt want wants
""".split())

# Relation words people use for the same person.
_SYNONYMS = {
    "mom": "mother", "mum": "mother", "mommy": "mother", "ma": "mother",
    "dad": "father", "daddy": "father", "pa": "father",
    "hubby": "husband", "bf": "boyfriend", "gf": "girlfriend",
    "sis": "sister", "bro": "brother", "kid": "child", "kids": "child", "son": "child", "daughter": "child",
    "mil": "mother-in-law", "fil": "father-in-law", "ex": "ex", "bff": "friend",
    # "when did it start?" should find "since August".
    "began": "start", "begin": "start", "beginning": "start", "since": "start",
}
# Questions about time: facts that carry a date or a month get a lift.
_WHEN_QUESTION = re.compile(r"\b(?:when|what (?:date|day|month|year)|how long|since when)\b", re.I)
_TIME_WORD = re.compile(
    r"\b(?:january|february|march|april|may|june|july|august|september|october|november|december|"
    r"monday|tuesday|wednesday|thursday|friday|saturday|sunday|yesterday|last (?:week|month|year)|ago|since|\d{4})\b",
    re.I,
)

_TOKEN = re.compile(r"[a-z0-9]+(?:'[a-z]+)?")


def _stem(word: str) -> str:
    for suffix, repl in (("ingly", ""), ("edly", ""), ("ies", "y"), ("ing", ""), ("ed", ""), ("es", ""), ("s", ""), ("ly", "")):
        if word.endswith(suffix) and len(word) - len(suffix) >= 3:
            return word[: len(word) - len(suffix)] + repl
    return word


def tokens(text: str) -> List[str]:
    out = []
    for raw in _TOKEN.findall((text or "").lower()):
        word = raw.split("'")[0]
        word = _SYNONYMS.get(word, word)
        if len(word) < 2 or word in _STOP:
            continue
        out.append(_stem(word))
    return out


# ---------------------------------------------------------------------------
# Scoring
# ---------------------------------------------------------------------------

class BM25:
    def __init__(self, docs: Dict[str, List[str]], k1: float = 1.4, b: float = 0.75):
        self.docs = docs
        self.k1, self.b = k1, b
        self.lengths = {d: len(t) for d, t in docs.items()}
        self.avg = (sum(self.lengths.values()) / len(docs)) if docs else 0.0
        df: Counter = Counter()
        for toks in docs.values():
            df.update(set(toks))
        n = len(docs)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5)) for t, c in df.items()}
        self.tf = {d: Counter(t) for d, t in docs.items()}

    def scores(self, query: Sequence[str]) -> Dict[str, float]:
        if not self.docs or not query:
            return {}
        q = Counter(query)
        out: Dict[str, float] = {}
        for doc, tf in self.tf.items():
            score = 0.0
            norm = self.k1 * (1 - self.b + self.b * (self.lengths[doc] / (self.avg or 1.0)))
            for term, qtf in q.items():
                f = tf.get(term)
                if f:
                    score += self.idf.get(term, 0.0) * (f * (self.k1 + 1)) / (f + norm) * (1 + 0.3 * (qtf - 1))
            if score > 0:
                out[doc] = score
        return out


def personalized_pagerank(
    adjacency: Dict[str, List[str]], seeds: Dict[str, float], restart: float = 0.5, iterations: int = 20,
) -> Dict[str, float]:
    """Random walk with restart to the seeds (HippoRAG-style), on an undirected graph."""
    total = sum(seeds.values())
    if not adjacency or total <= 0:
        return {}
    start = {n: w / total for n, w in seeds.items() if n in adjacency}
    if not start:
        return {}
    rank = dict(start)
    for _ in range(iterations):
        nxt: Dict[str, float] = defaultdict(float)
        for node, value in rank.items():
            neighbours = adjacency.get(node) or []
            if not neighbours:
                nxt[node] += (1 - restart) * value
                continue
            share = (1 - restart) * value / len(neighbours)
            for other in neighbours:
                nxt[other] += share
        for node, weight in start.items():
            nxt[node] += restart * weight
        rank = nxt
    return rank


def salience(fact: GFact, now: datetime) -> float:
    importance = (max(1, min(5, fact.importance)) - 1) / 4
    seen = fact.last_confirmed_at or fact.learned_at or now
    days = max(0.0, (now - seen).total_seconds() / 86400)
    recency = math.exp(-days / 90)
    mentions = min(1.0, math.log1p(max(1, fact.mention_count)) / math.log(6))
    return 0.55 * importance + 0.25 * recency + 0.20 * mentions


def _normalize(scores: Dict[str, float]) -> Dict[str, float]:
    top = max(scores.values()) if scores else 0.0
    return {k: v / top for k, v in scores.items()} if top > 0 else {}


def match_entities(graph: Graph, text: str) -> Dict[str, float]:
    """Entities named (or referred to by relation) in the text."""
    lowered = " " + re.sub(r"[^a-z0-9' -]", " ", (text or "").lower()) + " "
    for word, canonical in _SYNONYMS.items():
        lowered = re.sub(rf"\b{re.escape(word)}\b", canonical, lowered)
    found: Dict[str, float] = {}
    for entity in graph.entities.values():
        names = [(entity.name, 1.0)] + [(a, 0.8) for a in entity.aliases]
        if entity.relation and entity.kind in ("person", "pet"):
            names.append((entity.relation, 0.6))
        for name, weight in names:
            name = (name or "").strip().lower()
            if len(name) >= 2 and re.search(rf"\b{re.escape(name)}\b", lowered):
                found[entity.id] = max(found.get(entity.id, 0.0), weight)
    return found


@dataclass
class Ranked:
    scores: Dict[str, float]
    lexical: Dict[str, float]
    graph: Dict[str, float]


def rank_facts(graph: Graph, query_text: str, now: datetime, facts: Optional[List[GFact]] = None) -> Ranked:
    facts = facts if facts is not None else graph.active_facts()
    docs = {}
    for fact in facts:
        names = []
        for eid in fact.entity_ids:
            ent = graph.entities.get(eid)
            if ent:
                names.extend([ent.name, ent.relation] + ent.aliases[:3])
        docs[fact.id] = tokens(fact.text) + tokens(" ".join(n for n in names if n))
    lexical = _normalize(BM25(docs).scores(tokens(query_text)))

    adjacency: Dict[str, List[str]] = defaultdict(list)
    allowed = {f.id for f in facts}
    for fact in facts:
        for eid in fact.entity_ids:
            if eid in graph.entities:
                adjacency["f:" + fact.id].append("e:" + eid)
                adjacency["e:" + eid].append("f:" + fact.id)
    for a, b, _ in graph.links:
        if a in allowed and b in allowed:
            adjacency["f:" + a].append("f:" + b)
            adjacency["f:" + b].append("f:" + a)
    seeds: Dict[str, float] = {"e:" + eid: w for eid, w in match_entities(graph, query_text).items()}
    for fid, score in sorted(lexical.items(), key=lambda kv: -kv[1])[:6]:
        seeds["f:" + fid] = seeds.get("f:" + fid, 0.0) + score
    walk = personalized_pagerank(adjacency, seeds)
    graph_scores = _normalize({k[2:]: v for k, v in walk.items() if k.startswith("f:") and k[2:] in allowed})

    temporal = bool(_WHEN_QUESTION.search(query_text or ""))
    scores = {}
    for fact in facts:
        scores[fact.id] = (
            0.45 * lexical.get(fact.id, 0.0)
            + 0.30 * graph_scores.get(fact.id, 0.0)
            + 0.25 * salience(fact, now)
            + (0.15 if temporal and (fact.valid_from or _TIME_WORD.search(fact.text)) else 0.0)
        )
    return Ranked(scores=scores, lexical=lexical, graph=graph_scores)


# ---------------------------------------------------------------------------
# Selection and rendering
# ---------------------------------------------------------------------------

def _date(moment) -> str:
    return moment.strftime("%b %d, %Y").replace(" 0", " ") if moment else ""


def _when(fact: GFact) -> str:
    # When it happened, if they said; otherwise when it was learned (not the same thing).
    if fact.valid_from:
        return f"on {_date(fact.valid_from)}"
    return f"noted {_date(fact.learned_at)}" if fact.learned_at else ""


def _line(fact: GFact, owner_label: str = "") -> str:
    tags = []
    if fact.visibility == S.SHARED:
        tags.append("shared")
    elif fact.visibility == S.SHAREABLE:
        tags.append("asked to raise together")
    if fact.sensitivity == "safety" or fact.visibility == S.PROTECTED:
        tags.append("sensitive")
    meta = ", ".join(x for x in (fact.kind.replace("_", " "), _when(fact)) if x)
    tag = f" [{'; '.join(tags)}]" if tags else ""
    return f"- ({meta}){tag} {fact.text}"


@dataclass
class Selection:
    upcoming: List[GFact] = field(default_factory=list)
    pinned: List[GFact] = field(default_factory=list)
    relevant: List[GFact] = field(default_factory=list)
    this_session: List[GFact] = field(default_factory=list)
    changed: List[Tuple[GFact, GFact]] = field(default_factory=list)  # (old, current)
    people: List[GEntity] = field(default_factory=list)

    def fact_ids(self) -> List[str]:
        return [f.id for f in self.upcoming + self.pinned + self.relevant + self.this_session]


def _diverse_take(ordered: List[GFact], limit: int, per_entity: int = 3) -> List[GFact]:
    taken, counts = [], Counter()
    for fact in ordered:
        key = tuple(sorted(fact.entity_ids))[:2]
        if key and counts[key] >= per_entity:
            continue
        taken.append(fact)
        counts[key] += 1
        if len(taken) >= limit:
            break
    return taken


def select_private(
    graph: Graph,
    query_text: str,
    *,
    now: Optional[datetime] = None,
    session_id: Optional[str] = None,
    long_session: bool = False,
    budget_chars: int = 5600,
) -> Selection:
    now = now or datetime.utcnow()
    active = graph.active_facts()
    ranked = rank_facts(graph, query_text, now, active)
    score = ranked.scores
    by_score = sorted(active, key=lambda f: -score.get(f.id, 0.0))
    sel = Selection()

    # Coming up soon or just happened (a talk on Thursday, a birthday): always in view.
    def days_until(f: GFact) -> Optional[float]:
        return (f.valid_from - now).total_seconds() / 86400 if f.valid_from else None

    def coming(f: GFact) -> bool:
        days = days_until(f)
        if days is None or not -7 <= days <= 14:
            return False
        if days > 0:
            return True  # anything dated ahead: the talk on Saturday, Lena's birthday
        # Today or the past week: a moment from an earlier conversation, not what's
        # happening in this one (that's already in front of the guide).
        return f.kind in ("event", "commitment", "goal", "concern") and not (
            session_id and session_id in f.source_session_ids
        )

    sel.upcoming = sorted(
        [f for f in active if coming(f)],
        key=lambda f: (days_until(f) < 0, abs(days_until(f))),  # soonest ahead first, then the most recent
    )[:4]
    pinned: List[GFact] = []
    for kinds, limit in ((("safety",), 3), (("boundary",), 3), (("goal", "commitment"), 5)):
        pool = [f for f in by_score if f.kind in kinds or (kinds == ("safety",) and f.visibility == S.PROTECTED)]
        pinned.extend([f for f in pool if f not in pinned and f not in sel.upcoming][:limit])
    pinned.extend([f for f in by_score if f.visibility == S.SHAREABLE and f not in pinned and f not in sel.upcoming][:3])
    sel.pinned = pinned

    rest = [f for f in by_score if f not in pinned and f not in sel.upcoming]
    if session_id:
        rest.sort(key=lambda f: -(score.get(f.id, 0.0) + (0.08 if session_id in f.source_session_ids else 0.0)))
    sel.relevant = _diverse_take([f for f in rest if score.get(f.id, 0.0) > 0.12], 14)

    if long_session and session_id:
        shown = set(sel.fact_ids())
        here = [f for f in active if session_id in f.source_session_ids and f.id not in shown]
        here.sort(key=lambda f: (-f.importance, f.learned_at or now))
        sel.this_session = here[:8]

    current = set(sel.fact_ids())
    for fact in graph.facts.values():
        if fact.status == S.SUPERSEDED and fact.superseded_by in current:
            newer = graph.facts.get(fact.superseded_by)
            if newer:
                sel.changed.append((fact, newer))

    people = [e for e in graph.entities.values() if e.kind in ("person", "pet") and e.role != "self"]
    people.sort(key=lambda e: (e.role != "partner", -e.mention_count))
    sel.people = people[:12]
    _fit_budget(sel, budget_chars)
    return sel


def _fit_budget(sel: Selection, budget: int) -> None:
    used = sum(len(e.name) + len(e.relation) + 4 for e in sel.people)

    def keep(items: List, size) -> List:
        nonlocal used
        out = []
        for item in items:
            n = size(item)
            if used + n > budget:
                break
            used += n
            out.append(item)
        return out

    sel.upcoming = keep(sel.upcoming, lambda f: len(f.text) + 40)
    sel.pinned = keep(sel.pinned, lambda f: len(f.text) + 40)
    sel.relevant = keep(sel.relevant, lambda f: len(f.text) + 40)
    sel.this_session = keep(sel.this_session, lambda f: len(f.text) + 40)
    sel.changed = keep(sel.changed, lambda pair: len(pair[0].text) + 60)


def render_private(sel: Selection, name: str, partner: str = "") -> str:
    partner_name = partner or "their partner"
    if not (sel.upcoming or sel.pinned or sel.relevant or sel.this_session or sel.people):
        return ""
    lines = [
        "<context_graph>",
        f"What you've learned about {name} (from earlier conversations and this one), chosen for what they're "
        "talking about now. Use it naturally, never recite it, and never claim to remember anything that isn't "
        "here or in the conversation; if you're unsure, ask. Never mention these notes or reason about them out "
        f"loud; if something here seems off, leave it out. Unmarked items are private to {name}: {partner_name} "
        "doesn't know you know them. [shared] means it was said in a joint session, so both heard it.",
    ]
    if sel.people:
        lines.append("People: " + "; ".join(
            f"{e.name} ({e.relation})" if e.relation else e.name for e in sel.people
        ))
    if sel.upcoming:
        lines.append("Coming up or just happened:")
        lines.extend(_line(f) for f in sel.upcoming)
    if sel.pinned:
        lines.append("Keep in mind:")
        lines.extend(_line(f) for f in sel.pinned)
    if sel.relevant:
        lines.append("Relevant to what they're saying now:")
        lines.extend(_line(f) for f in sel.relevant)
    if sel.this_session:
        lines.append("From earlier in this conversation (it may no longer be in view):")
        lines.extend(_line(f) for f in sel.this_session)
    if sel.changed:
        lines.append("No longer true (what changed):")
        for old, new in sel.changed:
            until = old.valid_to.strftime("%b %d, %Y").replace(" 0", " ") if old.valid_to else "recently"
            lines.append(f"- Until {until}: {old.text} Now: {new.text}")
    lines.append("</context_graph>")
    return "\n".join(lines)


@dataclass
class JointSelection:
    pinned: List[GFact] = field(default_factory=list)
    relevant: List[GFact] = field(default_factory=list)
    agenda: List[Tuple[str, str]] = field(default_factory=list)  # (owner name, label)


def select_joint(
    graph: Graph, query_text: str, owner_names: Dict[str, str], *, now: Optional[datetime] = None,
    budget_chars: int = 3200,
) -> JointSelection:
    now = now or datetime.utcnow()
    active = graph.active_facts()
    ranked = rank_facts(graph, query_text, now, active)
    by_score = sorted(active, key=lambda f: -ranked.scores.get(f.id, 0.0))
    sel = JointSelection()
    sel.pinned = [f for f in by_score if f.kind in ("agreement", "commitment", "boundary")][:5]
    sel.relevant = _diverse_take(
        [f for f in by_score if f not in sel.pinned and ranked.scores.get(f.id, 0.0) > 0.12], 8
    )
    sel.agenda = [(owner_names.get(item.owner_user_id, "One of them"), item.label) for item in graph.agenda][:6]
    used = 0
    for bucket in ("pinned", "relevant"):
        kept = []
        for fact in getattr(sel, bucket):
            used += len(fact.text) + 40
            if used > budget_chars:
                break
            kept.append(fact)
        setattr(sel, bucket, kept)
    return sel


def render_joint(sel: JointSelection) -> str:
    if not (sel.pinned or sel.relevant or sel.agenda):
        return ""
    lines = [
        "<shared_graph>",
        "From the couple's earlier joint sessions (both of them heard all of this). Refer to it only as "
        "something said together, attributed correctly.",
    ]
    if sel.pinned:
        lines.append("Agreements and commitments:")
        lines.extend(_line(f) for f in sel.pinned)
    if sel.relevant:
        lines.append("Relevant now:")
        lines.extend(_line(f) for f in sel.relevant)
    if sel.agenda:
        lines.append(
            "Topics a partner asked to bring up together. When there's room, invite that partner to raise it in "
            "their own words. Use only this phrase, add nothing to it, and don't bring it up with the other "
            "partner first:"
        )
        lines.extend(f"- {owner}: \"{label}\"" for owner, label in sel.agenda)
    lines.append("</shared_graph>")
    return "\n".join(lines)


def candidates_for_extraction(graph: Graph, chunk_text: str, now: Optional[datetime] = None, limit: int = 40) -> List[GFact]:
    """Known facts the extractor should see: those the new text is about, plus the most important."""
    now = now or datetime.utcnow()
    active = graph.active_facts()
    if not active:
        return []
    ranked = rank_facts(graph, chunk_text, now, active)
    related = sorted(active, key=lambda f: -(ranked.lexical.get(f.id, 0.0) + ranked.graph.get(f.id, 0.0)))
    important = sorted(active, key=lambda f: (-f.importance, -(f.mention_count or 1)))
    out: List[GFact] = []
    for fact in related[: limit - 10] + important[:10]:
        if fact not in out:
            out.append(fact)
    return out[:limit]
