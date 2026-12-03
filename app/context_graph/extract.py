"""
Turning part of a conversation into context-graph changes.

The model proposes; code decides. A proposed fact is kept only if it quotes
the person's own words from this part of the conversation (no quote, no
fact), never carries safety logistics, never adds a label the person didn't
use, never states a relationship nobody stated (grounding.py), and is only
shareable when the person explicitly asked, in words this code can find, for
it to be brought up with their partner. Sensitivity can only go up. Ids the
model invents are ignored.

Code also checks coverage: amounts, dates and named things the person said
that no fact holds get one more, focused pass (GraphRAG's "gleaning", aimed
by code instead of asked blindly). The read-through marker (an episode row)
only advances after a successful merge.
"""

from __future__ import annotations

import difflib
import logging
import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timedelta
from typing import Any, Dict, List, Optional, Sequence, Set, Tuple

from sqlalchemy.orm import Session as DBSession

from app.context_graph import grounding
from app.context_graph import schema as S
from app.context_graph import store
from app.context_graph.retrieve import candidates_for_extraction, tokens
from app.db.models import ContextEntity, ContextEpisode, ContextFact, ContextLink
from app.llm import LLMError, complete_json
from app.config.settings import settings

logger = logging.getLogger(__name__)

MAX_GUIDE_CHARS = 300
MAX_EVIDENCE = 6
SIMILAR_TEXT = 0.86

_SPACE = re.compile(r"\s+")
_PUNCT = re.compile(r"[^\w\s']")

# Safety words: anything like this is "safety" whatever the model said.
_SAFETY = re.compile(
    r"\b(?:hit|hits|hitting|slapped|slaps|punched|punches|shoved|shoves|pushed me|choked|chokes|strangl\w*|"
    r"threaten\w*|kill (?:me|myself|you|him|her)|hurt (?:me|myself)|suicid\w*|self[- ]harm|cut(?:ting)? myself|"
    r"overdos\w*|abus\w*|afraid of (?:him|her|them)|scared of (?:him|her|them)|"
    r"(?:reads?|checks?|goes through|tracks?|monitors?) (?:my|all my) (?:phone|texts|messages|location|email)|"
    r"won'?t let me (?:leave|see|go)|took my (?:phone|keys|money))\b",
    re.I,
)
# Never stored at all.
_LOGISTICS = re.compile(
    r"\b\d{1,5}\s+\w+(?:\s\w+)?\s(?:street|st|avenue|ave|road|rd|boulevard|blvd|lane|ln|drive|dr|court|ct|way)\b|"
    r"\b\d{3}[-.\s)]\s?\d{3}[-.\s]\d{4}\b|\bshelter\b|\bsafe ?house\b|\bcode ?word\b|"
    r"\b(?:plan|planning) to (?:leave|move out|get out)\b|\bstaying (?:at|with) \w+",
    re.I,
)
# Labels the extractor may not add unless the person used the word themselves.
_LABELS = re.compile(
    r"\b(?:narcissis\w*|toxic|abusive|gaslight\w*|psychopath\w*|sociopath\w*|manipulat\w*|codependen\w*|"
    r"bipolar|borderline|crazy|insane|stonewall\w*)\b",
    re.I,
)
# Words that make "share_consent_quote" a real request to raise it together.
_CONSENT_CUE = re.compile(
    r"\b(?:bring (?:it|this|that|these|those|them)? ?up|raise (?:it|this|that)|talk (?:to|with) (?:him|her|them)|"
    r"tell (?:him|her|them)|joint session|together|when we (?:both|talk|meet)|in front of (?:him|her|them)|"
    r"with (?:him|her|them) there|(?:can|could) you (?:help me )?(?:bring|raise|mention|ask)|"
    r"want (?:him|her|them) to (?:know|hear)|ok(?:ay)? to (?:share|mention|bring))\b",
    re.I,
)
# Harm or control described outright. If no fact cites such a message, its words are
# kept as a protected note: a safety disclosure is never lost to a model's oversight.
_SAFETY_NET = (
    r"\b(?:hit|hits|hitting|slapped|slaps|punched|punches|shoved|shoves|pushed|choked|chokes|grabbed) (?:me|my)\b|"
    r"\bthreaten\w*|\bkill (?:me|myself)\b|\bhurt (?:me|myself)\b|\bsuicid\w*|\bself[- ]harm|\bcut(?:ting)? myself\b|"
    r"\boverdos\w*|\b(?:reads?|checks?|goes through|tracks?|monitors?) (?:my|all my) (?:phone|texts|messages|location|email)\b|"
    r"\bwon'?t let me (?:leave|see|go)\b|\btook my (?:phone|keys|money)\b"
)
_RANK = {"none": 0, "legal": 1, "substance": 1, "health": 1, "sexual": 2, "infidelity": 2, "safety": 3}


def normalize(text: str) -> str:
    return _SPACE.sub(" ", _PUNCT.sub(" ", (text or "").lower().replace("’", "'"))).strip()


def _higher(a: str, b: str) -> str:
    return a if _RANK.get(a, 0) >= _RANK.get(b, 0) else b


@dataclass
class ChunkLine:
    seq: int
    speaker_id: str
    speaker: str
    text: str
    is_guide: bool


@dataclass
class Stats:
    added: int = 0
    confirmed: int = 0
    updated: int = 0
    superseded: int = 0
    retracted: int = 0
    dropped_unsupported: int = 0
    dropped_logistics: int = 0
    dropped_label: int = 0
    dropped_forgotten: int = 0
    dropped_relation: int = 0
    dropped_meta: int = 0
    relations_cut: int = 0
    entity_relations_cleared: int = 0
    dropped_number: int = 0
    relations_learned: int = 0
    gleaned: int = 0
    missing_specifics: int = 0
    shareable: int = 0
    protected: int = 0
    safety_kept: int = 0
    confirm_misfiled: int = 0
    preferences_missing: int = 0
    preferences_kept: int = 0
    entities_new: int = 0
    links: int = 0
    raised: int = 0
    notes: List[str] = field(default_factory=list)

    def as_dict(self) -> Dict[str, Any]:
        return {k: v for k, v in self.__dict__.items() if v}


def _quote_found(quote: str, lines: Sequence[ChunkLine], allowed: set, prefer_seq: Optional[int]) -> Optional[ChunkLine]:
    """The message (by an allowed speaker) that contains the quote, near verbatim."""
    q = normalize(quote)
    if len(q) < 8:
        return None
    q_tokens = q.split()
    ordered = sorted(lines, key=lambda l: (l.seq != prefer_seq, -l.seq))
    for line in ordered:
        if line.is_guide or line.speaker_id not in allowed:
            continue
        body = normalize(line.text)
        if q in body:
            return line
        body_tokens = set(body.split())
        if q_tokens and sum(t in body_tokens for t in q_tokens) / len(q_tokens) >= 0.8:
            matcher = difflib.SequenceMatcher(None, q, body)
            match = matcher.find_longest_match(0, len(q), 0, len(body))
            if match.size >= 0.5 * len(q):
                return line
    return None


def _parse_date(value: str) -> Optional[datetime]:
    value = (value or "").strip()
    if not re.fullmatch(r"\d{4}-\d{2}-\d{2}", value):
        return None
    try:
        when = datetime.strptime(value, "%Y-%m-%d")
    except ValueError:
        return None
    now = datetime.utcnow()
    if when > now + timedelta(days=400) or when < now - timedelta(days=365 * 80):
        return None
    return when


def _similar(a: str, b: str) -> bool:
    na, nb = normalize(a), normalize(b)
    if not na or not nb:
        return False
    if difflib.SequenceMatcher(None, na, nb).ratio() >= SIMILAR_TEXT:
        return True
    ta, tb = set(tokens(a)), set(tokens(b))
    return bool(ta and tb) and len(ta & tb) / len(ta | tb) >= 0.8


def _keeps_most(old: str, new: str, share: float = 0.5) -> bool:
    """Whether the new text keeps at least half of what the old one said."""
    before = set(tokens(old))
    return not before or len(before & set(tokens(new))) / len(before) >= share


def _quote_backs(fact_text: str, quote: str, ignore: Set[str]) -> bool:
    """
    Whether a quote is about what a fact says: two words in common, or 40% of
    the fact's (the couple's own names aside). "a walk with biscuit is the only
    thing that calms me down" shares only "biscuit" with "Biscuit was happy to
    see her when she returned".
    """
    fact = set(tokens(fact_text)) - ignore
    said = set(tokens(quote)) - ignore
    if not fact or not said:
        return True
    shared = fact & said
    return len(shared) >= 2 or len(shared) / len(fact) >= 0.4


def _short_ids(ids: Sequence[str], prefix: str) -> Dict[str, str]:
    """Short handles for the model (e.g. "f:1a2b3c4d") mapped back to full ids."""
    out: Dict[str, str] = {}
    for full in ids:
        n = 8
        handle = f"{prefix}:{full.replace('-', '')[:n]}"
        while handle in out:
            n += 2
            handle = f"{prefix}:{full.replace('-', '')[:n]}"
        out[handle] = full
    return out


def _render_known(graph: store.Graph, facts: List[store.GFact], ent_handles: Dict[str, str], fact_handles: Dict[str, str]) -> str:
    e_back = {v: k for k, v in ent_handles.items()}
    f_back = {v: k for k, v in fact_handles.items()}
    lines = ["EXISTING ENTITIES:"]
    for entity in sorted(graph.entities.values(), key=lambda e: -e.mention_count)[:80]:
        aliases = f" | also: {', '.join(entity.aliases[:4])}" if entity.aliases else ""
        relation = f" | {entity.relation}" if entity.relation else ""
        lines.append(f"{e_back[entity.id]} | {entity.kind} | {entity.name}{relation}{aliases}")
    if len(lines) == 1:
        lines.append("(none yet)")
    lines.append("")
    lines.append("EXISTING FACTS (the most relevant to this part):")
    for fact in facts:
        when = fact.valid_from.strftime("%Y-%m-%d") if fact.valid_from else ""
        lines.append(f"{f_back[fact.id]} | {fact.kind} | {when} | {fact.text}")
    if not facts:
        lines.append("(none yet)")
    return "\n".join(lines)


def _render_chunk(lines: Sequence[ChunkLine]) -> str:
    out = []
    for line in lines:
        text = line.text.strip()
        if line.is_guide and len(text) > MAX_GUIDE_CHARS:
            text = text[:MAX_GUIDE_CHARS].rsplit(" ", 1)[0] + " …"
        out.append(f"[{line.seq}] {line.speaker}: {text}")
    return "\n".join(out)


_JUNK_NAME = re.compile(r"[()\[\]{}:;]|\b(?:implied|actually|let's|stick to|mentioned|introduced|unknown|unnamed)\b", re.I)


def _descriptive(name: str) -> bool:
    """'my husband', "Dev's mom", 'the twins': a description, not someone's name."""
    lowered = (name or "").strip().lower().replace("’", "'")
    return (
        "'s " in lowered + " "
        or lowered.startswith(("my ", "his ", "her ", "their ", "our ", "the "))
        or bool(grounding.families_in(name))
    )


def _plausibly_same(row: ContextEntity, name: str, aliases: List[str]) -> bool:
    """
    Whether the model's "this is the existing entity" can be right. It once
    pointed "Ava" at Gus, and "Tasha's wife" at Tasha (then renamed her).
    """
    proposed = normalize(name)
    labels = {normalize(row.name)} | {normalize(a) for a in (row.aliases or [])}
    if proposed in labels or any(normalize(a) in labels for a in aliases):
        return True
    first = normalize(row.name).split()[0] if normalize(row.name) else ""
    if first and re.search(rf"\b{re.escape(first)}'s\b", proposed):
        return False  # "Tasha's wife" is someone else
    if _descriptive(name) or _descriptive(row.name or ""):
        return True  # "my husband" for Dev, or learning the name of "Dev's mom"
    return bool(set(proposed.split()) & set(" ".join(labels).split()))  # "Maya" and "Maya Chen"


class _Merger:
    """Applies a validated extraction to one graph (one scope)."""

    def __init__(self, db: DBSession, *, scope: str, owner_id: Optional[uuid.UUID], group_id: Optional[uuid.UUID],
                 session_id: uuid.UUID, graph: store.Graph, ent_handles: Dict[str, str], fact_handles: Dict[str, str],
                 said: Sequence[str] = ()):
        self.db, self.scope, self.owner_id, self.group_id = db, scope, owner_id, group_id
        self.said = list(said)
        self.session_id = session_id
        self.graph = graph
        self.ent_handles, self.fact_handles = ent_handles, fact_handles
        self.ref_to_entity: Dict[str, str] = {}
        self.ref_to_fact: Dict[str, str] = {}
        self.stats = Stats()
        self.now = datetime.utcnow()
        self.seen: set = set()  # facts added or confirmed in this chunk
        self.cited: set = set()  # message numbers that some fact quotes

    # -- entities -----------------------------------------------------------

    def _entity_rows(self) -> List[ContextEntity]:
        q = self.db.query(ContextEntity).filter(ContextEntity.scope == self.scope)
        if self.scope == S.SCOPE_USER:
            q = q.filter(ContextEntity.owner_user_id == self.owner_id)
        else:
            q = q.filter(ContextEntity.group_id == self.group_id)
        return q.all()

    def ensure_core(self, people: List[Tuple[str, str, str]]) -> None:
        """people: (role, name, relation). The person themselves and their partner always exist."""
        rows = self._entity_rows()
        for role, name, relation in people:
            if not name:
                continue
            existing = next((r for r in rows if r.role == role and (role == "self" or normalize(r.name) == normalize(name))), None)
            if existing is None:
                existing = next((r for r in rows if normalize(r.name) == normalize(name)), None)
                if existing is not None:
                    existing.role = role
            if existing is None:
                existing = ContextEntity(
                    id=uuid.uuid4(), scope=self.scope, owner_user_id=self.owner_id, group_id=self.group_id,
                    kind="person", name=name, aliases=[], relation=relation, role=role, mention_count=1,
                    first_seen_at=self.now, last_seen_at=self.now,
                )
                self.db.add(existing)
                self.db.flush()
            self.graph.entities[str(existing.id)] = store._entity(existing)

    def _grounded_relation(self, name: str, aliases: List[str], relation: str, *, count: bool = True) -> Tuple[str, bool]:
        """
        A relationship only when it was said ("my wife lena") or is in the name
        ("his mom"). Also says whether it was said in this part, which lets it
        replace an older or guessed one.
        """
        if grounding.HEDGED.search(relation):
            # "parents-in-law (presumed)": a guess, not something they said.
            if count:
                self.stats.entity_relations_cleared += 1
            return "", False
        families = grounding.families_in(relation)
        if not families:
            return relation, False
        labels = [label for label in [name] + aliases if label]
        said = {f for f in families if any(grounding.relation_supported(f, label, "", self.said, []) for label in labels)}
        named = {f for f in families if grounding.supports(grounding.families_in(" ".join(labels)), f)}
        if said | named == families:  # every part of it ("twin/brother" needs both)
            return relation, bool(said)
        if count:
            self.stats.entity_relations_cleared += 1
        return "", False

    def learn_stated_relations(self) -> None:
        """Relationships the person stated outright ("my sponsor gus", "our twins ava and max")."""
        stated = grounding.stated_relations(self.said)
        if not stated or self.scope != S.SCOPE_USER:
            return
        rows = [r for r in self._entity_rows() if r.kind in ("person", "pet") and r.role not in ("self", "partner")]
        for name, relation in stated:
            for row in rows:
                own = normalize(row.name or "")
                if not own or (own != name and own.split()[0] != name):
                    continue  # their own name only: an alias can be a mistake ("Ava" on Gus)
                if row.relation and grounding.families_in(row.relation) & grounding.families_in(relation):
                    continue
                row.relation = relation
                self.stats.relations_learned += 1
                self.graph.entities[str(row.id)] = store._entity(row)

    def resolve_entities(self, proposed: List[Dict[str, Any]]) -> None:
        rows = {str(r.id): r for r in self._entity_rows()}
        for item in proposed:
            ref = str(item.get("ref") or "").strip()
            name = str(item.get("name") or "").strip()[:200]
            kind = item.get("kind") if item.get("kind") in S.ENTITY_KINDS else "topic"
            relation = str(item.get("relation") or "").strip()[:120]
            aliases = [str(a).strip()[:80] for a in (item.get("aliases") or []) if str(a).strip()][:6]
            description = str(item.get("description") or "").strip()[:300]
            if not name or len(name) > 60 or _JUNK_NAME.search(name):
                continue  # the model's reasoning leaking into a name, not a name
            row = rows.get(self.ent_handles.get(str(item.get("existing_id") or "").strip(), ""))
            if row is not None and not _plausibly_same(row, name, aliases):
                row = None
            if row is None:
                row = self._match_entity(rows.values(), name, aliases, "", kind)
            said_now = False
            if kind in ("person", "pet") and relation:
                # Checked before matching by relation, so a guessed "wife" can't merge Ava into Lena.
                relation, said_now = self._grounded_relation(
                    name, aliases, relation, count=row is None or not row.relation)
            if row is None and relation:
                row = self._match_entity(rows.values(), name, aliases, relation, kind)
            if row is None:
                row = ContextEntity(
                    id=uuid.uuid4(), scope=self.scope, owner_user_id=self.owner_id, group_id=self.group_id,
                    kind=kind, name=name, aliases=aliases, relation=relation or None, description=description or None,
                    mention_count=1, first_seen_at=self.now, last_seen_at=self.now,
                )
                self.db.add(row)
                self.db.flush()
                rows[str(row.id)] = row
                self.stats.entities_new += 1
            else:
                # A fuller name replaces a shorter one it contains ("Maya" -> "Maya Chen");
                # a different name never replaces a real one: it becomes an alias.
                if normalize(row.name) != normalize(name):
                    fuller = normalize(row.name) in normalize(name) and not _descriptive(name)
                    learned = _descriptive(row.name or "") and not _descriptive(name)  # "Dev's mom" is Anita
                    if (fuller or learned) and row.role not in ("self", "partner"):
                        old = row.name
                        row.name = name
                        aliases = aliases + [old]
                    else:
                        aliases = aliases + [name]
                merged = list(row.aliases or [])
                for alias in aliases:
                    if alias and normalize(alias) not in {normalize(a) for a in merged} and normalize(alias) != normalize(row.name):
                        merged.append(alias)
                row.aliases = merged[:10]
                # What they say now ("my brother leo") replaces an older or guessed relation.
                if relation and row.role not in ("self", "partner") and (
                    not row.relation or (said_now and normalize(row.relation) != normalize(relation))
                ):
                    row.relation = relation
                if description and not row.description:
                    row.description = description
                row.mention_count = (row.mention_count or 1) + 1
                row.last_seen_at = self.now
            if ref:
                self.ref_to_entity[ref] = str(row.id)
            self.graph.entities[str(row.id)] = store._entity(row)

    @staticmethod
    def _match_entity(rows, name: str, aliases: List[str], relation: str, kind: str) -> Optional[ContextEntity]:
        wanted = {normalize(name)} | {normalize(a) for a in aliases}
        for row in rows:
            known = {normalize(row.name)} | {normalize(a) for a in (row.aliases or [])}
            if wanted & known:
                return row
        if relation and kind in ("person", "pet"):
            unique = {"husband", "wife", "boyfriend", "girlfriend", "partner", "fiance", "fiancee", "mother", "father",
                      "mother-in-law", "father-in-law", "stepmother", "stepfather"}
            rel = normalize(relation)
            if rel in unique:
                same = [r for r in rows if normalize(r.relation or "") == rel]
                if len(same) == 1:
                    return same[0]
        return None

    def entity_ids_for(self, refs: Sequence[str]) -> List[str]:
        out = []
        for ref in refs or []:
            ref = str(ref).strip()
            full = self.ref_to_entity.get(ref) or self.ent_handles.get(ref)
            if full and full in self.graph.entities and full not in out:
                out.append(full)
        return out

    # -- facts --------------------------------------------------------------

    def _fact_row(self, fact_id: str) -> Optional[ContextFact]:
        fid = store._uuid(fact_id)
        if fid is None:
            return None
        q = self.db.query(ContextFact).filter(ContextFact.id == fid, ContextFact.scope == self.scope)
        if self.scope == S.SCOPE_USER:
            q = q.filter(ContextFact.owner_user_id == self.owner_id)
        else:
            q = q.filter(ContextFact.group_id == self.group_id)
        return q.first()

    def _evidence(self, line: ChunkLine, quote: str) -> Dict[str, Any]:
        self.cited.add(line.seq)
        return {"session_id": str(self.session_id), "seq": line.seq, "quote": quote[:300], "at": self.now.isoformat()}

    def _touch(self, row: ContextFact, line: ChunkLine, quote: str, sensitivity: str, importance: int,
               entity_ids: List[str]) -> None:
        if str(row.id) not in self.seen:
            # Once per chunk: a second pass restating it isn't another mention.
            self.seen.add(str(row.id))
            row.mention_count = (row.mention_count or 1) + 1
            row.last_confirmed_at = self.now
            row.evidence = (list(row.evidence or []) + [self._evidence(line, quote)])[-MAX_EVIDENCE:]
        sources = [str(s) for s in (row.source_session_ids or [])]
        if str(self.session_id) not in sources:
            sources.append(str(self.session_id))
        row.source_session_ids = sources
        row.sensitivity = _higher(row.sensitivity or "none", sensitivity)
        if row.sensitivity == "safety" and row.scope == S.SCOPE_USER:
            row.visibility = S.PROTECTED
        row.importance = max(row.importance or 1, importance)
        row.entity_ids = list(dict.fromkeys([str(e) for e in (row.entity_ids or [])] + entity_ids))

    def _duplicate_of(self, text: str, kind: str) -> Optional[ContextFact]:
        for fact in self.graph.facts.values():
            if fact.status == S.ACTIVE and fact.scope == self.scope and _similar(text, fact.text):
                return self._fact_row(fact.id)
        return None

    def new_fact(self, *, kind: str, text: str, entity_ids: List[str], importance: int, confidence: float,
                 valid_from: Optional[datetime], sensitivity: str, visibility: str, line: ChunkLine, quote: str,
                 about_user_id: Optional[uuid.UUID] = None, share_label: Optional[str] = None,
                 consent: Optional[Dict[str, Any]] = None) -> ContextFact:
        subject = entity_ids[0] if entity_ids else None
        row = ContextFact(
            id=uuid.uuid4(), scope=self.scope, owner_user_id=self.owner_id, group_id=self.group_id,
            about_user_id=about_user_id, kind=kind, text=text, subject_entity_id=store._uuid(subject),
            entity_ids=entity_ids, importance=importance, confidence=confidence, visibility=visibility,
            sensitivity=sensitivity, status=S.ACTIVE, valid_from=valid_from, mention_count=1,
            last_confirmed_at=self.now, source_session_ids=[str(self.session_id)],
            evidence=[self._evidence(line, quote)], share_label=share_label, consent=consent,
            created_at=self.now, updated_at=self.now,
        )
        self.db.add(row)
        self.db.flush()
        self.seen.add(str(row.id))
        self.graph.facts[str(row.id)] = store._fact(row)
        return row

    def link(self, a: str, b: str, relation: str) -> None:
        if a == b or relation not in S.LINK_RELATIONS:
            return
        if a not in self.graph.facts or b not in self.graph.facts:
            return
        if any(x == a and y == b for x, y, _ in self.graph.links):
            return
        self.db.add(ContextLink(id=uuid.uuid4(), from_fact_id=uuid.UUID(a), to_fact_id=uuid.UUID(b), relation=relation))
        self.graph.links.append((a, b, relation))
        self.stats.links += 1


def _visibility_for_private(item: Dict[str, Any], sensitivity: str, kind: str, lines: Sequence[ChunkLine],
                            owner_id: str, partner_name: str) -> Tuple[str, Optional[str], Optional[Dict[str, Any]]]:
    if sensitivity == "safety" or kind == "safety":
        return S.PROTECTED, None, None
    consent_quote = str(item.get("share_consent_quote") or "").strip()
    label = re.sub(r"\s+", " ", str(item.get("share_label") or "")).strip(" .\"'")[:120]
    if consent_quote and label:
        line = _quote_found(consent_quote, lines, {owner_id}, None)
        cue = _CONSENT_CUE.search(consent_quote) or (
            partner_name and re.search(rf"\b{re.escape(partner_name.lower())}\b", consent_quote.lower())
            and re.search(r"\b(?:talk|bring|tell|raise|discuss|ask)\b", consent_quote.lower())
        )
        if line is not None and cue:
            return S.SHAREABLE, label, {
                "quote": consent_quote[:300], "at": datetime.utcnow().isoformat(), "seq": line.seq, "via": "conversation",
            }
    return S.PRIVATE, None, None


@dataclass
class _ChunkContext:
    lines: Sequence[ChunkLine]
    allowed: set
    couple: bool
    about_ids: Dict[str, str]
    forget: List[str]
    owner_uuid: Optional[uuid.UUID]
    partner_name: str
    owner_name: str
    agenda_handles: Dict[str, str]
    names: Set[str] = field(default_factory=set)  # the couple's names, as tokens


def _apply(merger: "_Merger", payload: Dict[str, Any], ctx: _ChunkContext) -> None:
    """Validate one extraction answer and merge what survives."""
    lines, allowed, couple, about_ids, forget = ctx.lines, ctx.allowed, ctx.couple, ctx.about_ids, ctx.forget
    owner_uuid, partner_name, owner_name = ctx.owner_uuid, ctx.partner_name, ctx.owner_name
    db = merger.db
    merger.resolve_entities(payload.get("entities") or [])

    for item in payload.get("facts") or []:
        op = item.get("op") if item.get("op") in S.OPS else "add"
        kind = item.get("kind") if item.get("kind") in S.FACT_KINDS else "background"
        if kind == "agreement" and not couple:
            kind = "commitment"
        text = re.sub(r"\s+", " ", str(item.get("text") or "")).strip()[:600]
        quote = grounding.clean_quote(str(item.get("evidence_quote") or ""))
        target = merger.fact_handles.get(str(item.get("target_id") or "").strip())
        ref = str(item.get("ref") or "").strip()

        if op == "retract":
            row = merger._fact_row(target) if target else None
            line = _quote_found(quote, lines, allowed, item.get("evidence_seq")) if quote else None
            if row is not None and line is not None:
                merger.db.delete(row)
                merger.graph.facts.pop(target, None)
                merger.stats.retracted += 1
            continue
        if not text:
            continue
        line = _quote_found(quote, lines, allowed, item.get("evidence_seq"))
        if line is None:
            merger.stats.dropped_unsupported += 1
            continue
        asks_guide = re.search(r"\bask(?:s|ed)? (?:thirdwheel|the guide|the coach|the ai|you)\b", text, re.I) or (
            owner_name and line.text.rstrip().endswith("?") and re.match(
                rf"{re.escape(owner_name)} asked (?:for|about|what|when|how|whether|if|again)\b", text, re.I))
        if grounding.RECALL_QUESTION.search(line.text) or (asks_guide and not _CONSENT_CUE.search(line.text)):
            # "what was the name of the app again?": asking the guide to remember, not a fact. Asking
            # for help raising something together is kept: it's how something becomes shareable
            # (a replay found "Priya asked Thirdwheel to help her raise the Sunday schedule" dropped).
            merger.stats.dropped_meta += 1
            continue
        if _LOGISTICS.search(text) or _LOGISTICS.search(quote):
            merger.stats.dropped_logistics += 1
            continue
        if forget and any(re.search(rf"\b{re.escape(t)}\b", text.lower()) for t in forget):
            merger.stats.dropped_forgotten += 1
            continue
        label = _LABELS.search(text)
        if label and not re.search(rf"\b{re.escape(label.group(0).lower()[:6])}", normalize(line.text)):
            merger.stats.dropped_label += 1
            continue
        text = grounding.strip_meta(text)
        if not text:
            merger.stats.dropped_meta += 1
            continue
        text, cut = grounding.check_relations(text, merger.said, merger.graph.entities.values(),
                                              owner_name if not couple else "")
        if not text:
            merger.stats.dropped_relation += 1
            continue
        merger.stats.relations_cut += cut
        # Amounts must have been said ("$12,700" when they said "$12,400" and "lost $300" is arithmetic).
        sources = merger.said + [line.text] + [f.text for f in merger.graph.active_facts()]
        if grounding.unsupported_amounts(text, sources):
            merger.stats.dropped_number += 1
            continue

        sensitivity = item.get("sensitivity") if item.get("sensitivity") in S.SENSITIVITIES else "none"
        if _SAFETY.search(text) or _SAFETY.search(line.text):
            sensitivity = "safety"
        importance = max(1, min(5, int(item.get("importance") or 3)))
        confidence = max(0.0, min(1.0, float(item.get("confidence") or 0.7)))
        valid_from = _parse_date(str(item.get("valid_from") or ""))
        if valid_from and not grounding.says_when(line.text):
            valid_from = None  # they didn't say when; being told today isn't when it happened
        valid_from = grounding.settle_date(valid_from, line.text, merger.now)
        entity_ids = merger.entity_ids_for(item.get("entities") or [])

        about_user_id = None
        if couple:
            about = normalize(str(item.get("about") or ""))
            about_user_id = store._uuid(about_ids.get(about)) if about in about_ids else None
            visibility, share_label, consent = S.SHARED, None, None
        else:
            visibility, share_label, consent = _visibility_for_private(
                item, sensitivity, kind, lines, str(owner_uuid), partner_name
            )

        row = merger._fact_row(target) if target else None
        if op in ("confirm", "update", "supersede") and row is None:
            op = "add"
        if op == "confirm" and not _quote_backs(row.text, quote, ctx.names):
            # In testing "a walk with biscuit is the only thing that calms me down" was filed as
            # saying again that "Biscuit was happy to see her", and the habit was lost. A quote about
            # something else is never filed under a fact; what it says that's new becomes its own fact.
            merger.stats.confirm_misfiled += 1
            if _keeps_most(text, row.text):
                continue
            op, row = "add", None
        if op == "update" and not _keeps_most(row.text, text):
            # An update adds or corrects a detail; one that drops most of the old fact is
            # really something new ("gambling started in August" overwritten by "work is slow").
            op, row = "add", None
        if op == "update" and (
            grounding.claimed_amounts(row.text) - grounding.claimed_amounts(text)
            or (row.valid_from and valid_from and row.valid_from.date() != valid_from.date())
        ):
            op = "supersede"  # a changed amount or date keeps its history ("until Tuesday: $12,400")
        if op == "add":
            dup = merger._duplicate_of(text, kind)
            if dup is not None:
                row, op = dup, "confirm"

        if op == "confirm":
            merger._touch(row, line, quote, sensitivity, importance, entity_ids)
            if visibility == S.SHAREABLE and row.visibility == S.PRIVATE:
                row.visibility, row.share_label, row.consent = S.SHAREABLE, share_label, consent
            merger.graph.facts[str(row.id)] = store._fact(row)
            merger.stats.confirmed += 1
            if ref:
                merger.ref_to_fact[ref] = str(row.id)
            continue
        if op == "update":
            merger._touch(row, line, quote, sensitivity, importance, entity_ids)
            row.text = text
            row.kind = kind if row.kind != "safety" else row.kind
            row.confidence = max(row.confidence or 0.0, confidence)
            if valid_from:
                row.valid_from = valid_from
            if visibility == S.SHAREABLE and row.visibility == S.PRIVATE:
                row.visibility, row.share_label, row.consent = S.SHAREABLE, share_label, consent
            merger.graph.facts[str(row.id)] = store._fact(row)
            merger.stats.updated += 1
            if ref:
                merger.ref_to_fact[ref] = str(row.id)
            continue

        new = merger.new_fact(
            kind=kind, text=text, entity_ids=entity_ids, importance=importance, confidence=confidence,
            valid_from=valid_from, sensitivity=sensitivity, visibility=visibility, line=line, quote=quote,
            about_user_id=about_user_id, share_label=share_label, consent=consent,
        )
        if op == "supersede" and row is not None:
            row.status = S.SUPERSEDED
            row.valid_to = valid_from or merger.now
            row.superseded_by = new.id
            merger.graph.facts[str(row.id)] = store._fact(row)
            merger.stats.superseded += 1
        merger.stats.added += 1
        merger.stats.shareable += int(visibility == S.SHAREABLE)
        merger.stats.protected += int(visibility == S.PROTECTED)
        if ref:
            merger.ref_to_fact[ref] = str(new.id)

    merger.learn_stated_relations()

    for item in payload.get("links") or []:
        a = merger.ref_to_fact.get(str(item.get("from") or "")) or merger.fact_handles.get(str(item.get("from") or ""))
        b = merger.ref_to_fact.get(str(item.get("to") or "")) or merger.fact_handles.get(str(item.get("to") or ""))
        if a and b:
            merger.link(a, b, item.get("relation"))

    if couple:
        for handle in payload.get("raised_agenda") or []:
            fact_id = ctx.agenda_handles.get(str(handle).strip())
            if not fact_id:
                continue
            row = db.query(ContextFact).filter(
                ContextFact.id == uuid.UUID(fact_id), ContextFact.visibility == S.SHAREABLE,
            ).first()
            if row is not None and str(row.owner_user_id) in allowed and row.raised_at is None:
                row.raised_at = merger.now
                merger.stats.raised += 1


async def extract_chunk(
    db: DBSession,
    *,
    scope: str,
    session_id: Any,
    lines: Sequence[ChunkLine],
    owner_id: Any = None,
    owner_name: str = "",
    partner_name: str = "",
    group_id: Any = None,
    partners: Optional[List[Tuple[str, str]]] = None,  # couple: [(user_id, name), (user_id, name)]
    forget_terms: Sequence[str] = (),
) -> Optional[Stats]:
    """Extract one chunk into one graph and record the episode. None if the model failed."""
    if not lines:
        return Stats()
    couple = scope == S.SCOPE_COUPLE
    owner_uuid = store._uuid(owner_id) if not couple else None
    group_uuid = store._uuid(group_id) if couple else None
    graph = store.load_scope(db, scope, owner_id=owner_uuid, group_id=group_uuid)

    chunk_text = " ".join(l.text for l in lines if not l.is_guide)
    candidates = candidates_for_extraction(graph, chunk_text)
    ent_handles = _short_ids(list(graph.entities), "e")
    fact_handles = _short_ids([f.id for f in candidates], "f")
    agenda_handles: Dict[str, str] = {}
    agenda_text = ""
    if couple:
        agenda_graph = store.load_for_joint(db, group_uuid, [p for p, _ in (partners or [])])
        agenda_handles = _short_ids([a.id for a in agenda_graph.agenda], "a")
        names = {p: n for p, n in (partners or [])}
        back = {v: k for k, v in agenda_handles.items()}
        if agenda_graph.agenda:
            agenda_text = "\nAGENDA (topics a partner asked to bring up):\n" + "\n".join(
                f"{back[a.id]} | {names.get(a.owner_user_id, 'a partner')}: \"{a.label}\"" for a in agenda_graph.agenda
            )

    today = datetime.utcnow().strftime("%Y-%m-%d (%A)")
    if couple:
        names = [n for _, n in (partners or [])] + ["", ""]
        system = S.joint_extraction_prompt(names[0], names[1], today)
    else:
        system = S.private_extraction_prompt(owner_name, partner_name, today)
    schema = S.extraction_schema(couple)

    async def ask(known: str, extra: str = "") -> Optional[Dict[str, Any]]:
        content = known + agenda_text + "\n\nCONVERSATION (the new part; message numbers in brackets):\n" + _render_chunk(lines) + extra
        try:
            payload, _ = await complete_json(
                purpose="context_graph_extract",
                system=system,
                messages=[{"role": "user", "content": content}],
                schema=schema,
                model=settings.utility_model,
                max_tokens=4000,
                effort="low",
                # Background work: under load the self-hosted model can queue it for minutes.
                timeout=300.0,
            )
        except LLMError as exc:
            logger.warning("context_graph_extract_failed scope=%s error=%s", scope, type(exc).__name__)
            return None
        return payload

    payload = await ask(_render_known(graph, candidates, ent_handles, fact_handles))
    if payload is None:
        return None

    allowed = {str(p) for p, _ in (partners or [])} if couple else {str(owner_uuid)}
    merger = _Merger(db, scope=scope, owner_id=owner_uuid, group_id=group_uuid, session_id=store._uuid(session_id),
                     graph=graph, ent_handles=ent_handles, fact_handles=fact_handles,
                     said=grounding.said_by(lines, allowed))
    if couple:
        merger.ensure_core([("partner", name, "partner") for _, name in (partners or [])])
        about_ids = {normalize(n): p for p, n in (partners or [])}
    else:
        merger.ensure_core([("self", owner_name, "self"), ("partner", partner_name, "partner")])
        about_ids = {}
    forget = [t.lower() for t in forget_terms if t]
    context = _ChunkContext(lines=lines, allowed=allowed, couple=couple, about_ids=about_ids, forget=forget,
                            owner_uuid=owner_uuid, partner_name=partner_name, owner_name=owner_name,
                            agenda_handles=agenda_handles,
                            names=set(tokens(" ".join([owner_name or "", partner_name or ""]
                                                      + [n for _, n in (partners or [])]))))
    _apply(merger, payload, context)

    # Gleaning (GraphRAG's second look, aimed by code): amounts, dates and named
    # things the person said that no fact holds yet get one more, focused pass.
    said = [(l.seq, l.text) for l in lines if not l.is_guide and l.speaker_id in allowed
            and not _SAFETY.search(l.text) and not _LOGISTICS.search(l.text)
            and not any(re.search(rf"\b{re.escape(t)}\b", l.text.lower()) for t in forget)]
    missing = grounding.missing_specifics(said, graph.active_facts(), graph.entities.values())
    preferences = grounding.unheard_preferences(said, merger.cited)
    if missing or preferences:
        candidates = candidates_for_extraction(graph, chunk_text)
        merger.ent_handles = _short_ids(list(graph.entities), "e")
        merger.fact_handles = _short_ids([f.id for f in candidates], "f")
        merger.ref_to_entity, merger.ref_to_fact = {}, {}
        before = merger.stats.added + merger.stats.updated + merger.stats.confirmed
        note = "\n\nSTILL MISSING from this part of the conversation, not in any fact yet:"
        if missing:
            note += "\nSpecifics:\n" + "\n".join(f'- "{m.label}" (message {m.seq})' for m in missing[:8])
        if preferences:
            note += "\nWhat they said helps them or matters to them:\n" + "\n".join(
                f'- "{text[:200]}" (message {seq})' for seq, text in preferences[:5])
        note += ("\nFor each one worth remembering, add a fact or update the fact it belongs to, quoting the "
                 "person's words as before. Skip anything the rules say never to record. Return only these changes.")
        payload = await ask(_render_known(graph, candidates, merger.ent_handles, merger.fact_handles), note)
        if payload is not None:
            _apply(merger, payload, context)
        merger.stats.gleaned = merger.stats.added + merger.stats.updated + merger.stats.confirmed - before
        merger.stats.missing_specifics = len(grounding.missing_specifics(said, graph.active_facts(), graph.entities.values()))
        merger.stats.preferences_missing = len(grounding.unheard_preferences(said, merger.cited))

    if not couple:
        # What helps them or what they want, said outright and still in no fact after the second
        # look, is kept in their own words (private, like everything from a private session).
        by_seq = {l.seq: l for l in lines}
        for seq, kind, words in grounding.preferences_to_keep(said, merger.cited)[:3]:
            words = re.sub(r"\s+", " ", words).strip()[:280]
            merger.new_fact(
                kind=kind, text=f'{owner_name or "They"} said: "{words}"', entity_ids=[], importance=3,
                confidence=1.0, valid_from=None, sensitivity="none", visibility=S.PRIVATE, line=by_seq[seq], quote=words,
            )
            merger.stats.preferences_kept += 1
        net = re.compile(_SAFETY_NET + (
            rf"|\b(?:scared|afraid|terrified) of (?:him|her|them|{re.escape(partner_name.lower())})\b"
            if partner_name else r"|\b(?:scared|afraid|terrified) of (?:him|her|them)\b"), re.I)
        for line in lines:
            if line.is_guide or line.speaker_id not in allowed or line.seq in merger.cited:
                continue
            if not net.search(line.text) or _LOGISTICS.search(line.text):
                continue
            if any(re.search(rf"\b{re.escape(t)}\b", line.text.lower()) for t in forget):
                continue
            words = re.sub(r"\s+", " ", line.text).strip()[:280]
            merger.new_fact(
                kind="safety", text=f'{owner_name or "They"} said: "{words}"', entity_ids=[], importance=5,
                confidence=1.0, valid_from=None, sensitivity="safety", visibility=S.PROTECTED, line=line, quote=words,
            )
            merger.stats.safety_kept += 1
            merger.stats.protected += 1

    db.add(ContextEpisode(
        id=uuid.uuid4(), scope=scope, owner_user_id=owner_uuid, group_id=group_uuid,
        session_id=store._uuid(session_id), from_seq=min(l.seq for l in lines), to_seq=max(l.seq for l in lines),
        status="ok", stats=merger.stats.as_dict(),
    ))
    db.commit()
    return merger.stats
