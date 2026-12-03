"""
Loading a context graph for a given audience, and every deletion path.

The audience decides what is loaded, so privacy holds no matter what the
renderer or the model does later:
- the owner (their private sessions): their own graph, all visibilities,
  plus their couple's shared facts;
- a joint session: the couple's shared facts, plus only the share labels
  (never the text) of items a partner asked to bring up.
"""

from __future__ import annotations

import re
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, Dict, Iterable, List, Optional, Tuple

from sqlalchemy import or_
from sqlalchemy.orm import Session as DBSession

from app.context_graph import schema as S
from app.db.models import ContextEntity, ContextEpisode, ContextFact, ContextLink


def _uuid(value: Any) -> Optional[uuid.UUID]:
    if value is None or isinstance(value, uuid.UUID):
        return value
    try:
        return uuid.UUID(str(value))
    except (TypeError, ValueError):
        return None


@dataclass
class GEntity:
    id: str
    kind: str
    name: str
    aliases: List[str]
    relation: str
    role: str
    description: str
    scope: str
    mention_count: int = 1
    last_seen_at: Optional[datetime] = None


@dataclass
class GFact:
    id: str
    kind: str
    text: str
    entity_ids: List[str]
    importance: int
    confidence: float
    visibility: str
    sensitivity: str
    status: str
    scope: str
    valid_from: Optional[datetime]
    valid_to: Optional[datetime]
    learned_at: Optional[datetime]
    last_confirmed_at: Optional[datetime]
    mention_count: int
    source_session_ids: List[str]
    about_user_id: Optional[str] = None
    share_label: Optional[str] = None
    raised_at: Optional[datetime] = None
    superseded_by: Optional[str] = None


@dataclass
class AgendaItem:
    """A topic a partner asked to raise together. Never carries the private text."""
    id: str
    owner_user_id: str
    label: str
    asked_at: Optional[datetime]


@dataclass
class Graph:
    entities: Dict[str, GEntity] = field(default_factory=dict)
    facts: Dict[str, GFact] = field(default_factory=dict)
    links: List[Tuple[str, str, str]] = field(default_factory=list)
    agenda: List[AgendaItem] = field(default_factory=list)

    def active_facts(self) -> List[GFact]:
        return [f for f in self.facts.values() if f.status == S.ACTIVE]

    def facts_of_entity(self, entity_id: str) -> List[GFact]:
        return [f for f in self.facts.values() if entity_id in f.entity_ids]


def _entity(row: ContextEntity) -> GEntity:
    return GEntity(
        id=str(row.id), kind=row.kind, name=row.name, aliases=list(row.aliases or []),
        relation=row.relation or "", role=row.role or "", description=row.description or "",
        scope=row.scope, mention_count=row.mention_count or 1, last_seen_at=row.last_seen_at,
    )


def _fact(row: ContextFact) -> GFact:
    return GFact(
        id=str(row.id), kind=row.kind, text=row.text, entity_ids=[str(e) for e in (row.entity_ids or [])],
        importance=int(row.importance or 3), confidence=float(row.confidence or 0.8),
        visibility=row.visibility, sensitivity=row.sensitivity or "none", status=row.status, scope=row.scope,
        valid_from=row.valid_from, valid_to=row.valid_to, learned_at=row.created_at,
        last_confirmed_at=row.last_confirmed_at, mention_count=row.mention_count or 1,
        source_session_ids=[str(s) for s in (row.source_session_ids or [])],
        about_user_id=str(row.about_user_id) if row.about_user_id else None,
        share_label=row.share_label, raised_at=row.raised_at,
        superseded_by=str(row.superseded_by) if row.superseded_by else None,
    )


def _add_rows(graph: Graph, entity_rows: Iterable[ContextEntity], fact_rows: Iterable[ContextFact]) -> None:
    for row in entity_rows:
        graph.entities[str(row.id)] = _entity(row)
    for row in fact_rows:
        graph.facts[str(row.id)] = _fact(row)


def _attach_links(db: DBSession, graph: Graph) -> None:
    ids = [_uuid(f) for f in graph.facts]
    if not ids:
        return
    rows = db.query(ContextLink).filter(
        ContextLink.from_fact_id.in_(ids), ContextLink.to_fact_id.in_(ids)
    ).all()
    graph.links = [(str(r.from_fact_id), str(r.to_fact_id), r.relation) for r in rows]


# ---------------------------------------------------------------------------
# Audiences
# ---------------------------------------------------------------------------

def load_for_owner(
    db: DBSession,
    user_id: Any,
    group_id: Any = None,
    *,
    include_inactive: bool = False,
) -> Graph:
    """Everything the owner may see in their own private sessions."""
    graph = Graph()
    owner = _uuid(user_id)
    fact_filter = [ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == owner]
    if not include_inactive:
        fact_filter.append(ContextFact.status != S.SUPERSEDED)
    _add_rows(
        graph,
        db.query(ContextEntity).filter(ContextEntity.scope == S.SCOPE_USER, ContextEntity.owner_user_id == owner).all(),
        db.query(ContextFact).filter(*fact_filter).all(),
    )
    group = _uuid(group_id)
    if group is not None:
        couple_filter = [
            ContextFact.scope == S.SCOPE_COUPLE, ContextFact.group_id == group, ContextFact.visibility == S.SHARED,
        ]
        if not include_inactive:
            couple_filter.append(ContextFact.status != S.SUPERSEDED)
        _add_rows(
            graph,
            db.query(ContextEntity).filter(ContextEntity.scope == S.SCOPE_COUPLE, ContextEntity.group_id == group).all(),
            db.query(ContextFact).filter(*couple_filter).all(),
        )
    _attach_links(db, graph)
    return graph


def load_for_joint(db: DBSession, group_id: Any, participant_ids: Iterable[Any]) -> Graph:
    """What a joint session may see: shared facts and agenda labels, nothing private."""
    graph = Graph()
    group = _uuid(group_id)
    if group is None:
        return graph
    _add_rows(
        graph,
        db.query(ContextEntity).filter(ContextEntity.scope == S.SCOPE_COUPLE, ContextEntity.group_id == group).all(),
        db.query(ContextFact).filter(
            ContextFact.scope == S.SCOPE_COUPLE,
            ContextFact.group_id == group,
            ContextFact.visibility == S.SHARED,
            ContextFact.status != S.SUPERSEDED,
        ).all(),
    )
    _attach_links(db, graph)
    owners = [u for u in (_uuid(p) for p in participant_ids) if u is not None]
    if owners:
        # Only these columns are read: the private text never leaves the table.
        rows = (
            db.query(ContextFact.id, ContextFact.owner_user_id, ContextFact.share_label, ContextFact.consent,
                     ContextFact.created_at)
            .filter(
                ContextFact.scope == S.SCOPE_USER,
                ContextFact.owner_user_id.in_(owners),
                ContextFact.visibility == S.SHAREABLE,
                ContextFact.status == S.ACTIVE,
                ContextFact.raised_at.is_(None),
            )
            .order_by(ContextFact.created_at)
            .all()
        )
        for fact_id, owner_id, label, consent, created in rows:
            if label and label.strip():
                asked = None
                if isinstance(consent, dict) and consent.get("at"):
                    try:
                        asked = datetime.fromisoformat(str(consent["at"]))
                    except ValueError:
                        asked = created
                graph.agenda.append(AgendaItem(str(fact_id), str(owner_id), label.strip(), asked or created))
    return graph


def load_scope(db: DBSession, scope: str, owner_id: Any = None, group_id: Any = None) -> Graph:
    """One graph exactly (for extraction): a person's own, or a couple's."""
    graph = Graph()
    if scope == S.SCOPE_USER:
        owner = _uuid(owner_id)
        ents = db.query(ContextEntity).filter(ContextEntity.scope == scope, ContextEntity.owner_user_id == owner)
        facts = db.query(ContextFact).filter(
            ContextFact.scope == scope, ContextFact.owner_user_id == owner, ContextFact.status != S.SUPERSEDED
        )
    else:
        group = _uuid(group_id)
        ents = db.query(ContextEntity).filter(ContextEntity.scope == scope, ContextEntity.group_id == group)
        facts = db.query(ContextFact).filter(
            ContextFact.scope == scope, ContextFact.group_id == group, ContextFact.status != S.SUPERSEDED
        )
    _add_rows(graph, ents.all(), facts.all())
    _attach_links(db, graph)
    return graph


def last_extracted_seq(db: DBSession, session_id: Any, scope: str, owner_id: Any = None) -> int:
    query = db.query(ContextEpisode.to_seq).filter(
        ContextEpisode.session_id == _uuid(session_id),
        ContextEpisode.scope == scope,
        ContextEpisode.status == "ok",
    )
    if owner_id is not None:
        query = query.filter(ContextEpisode.owner_user_id == _uuid(owner_id))
    seqs = [row[0] for row in query.all()]
    return max(seqs) if seqs else 0


# ---------------------------------------------------------------------------
# Deletion
# ---------------------------------------------------------------------------

def _prune_orphan_entities(db: DBSession, owner_id: uuid.UUID) -> int:
    """Entities no fact mentions any more (the person themselves stays)."""
    entities = db.query(ContextEntity).filter(
        ContextEntity.scope == S.SCOPE_USER, ContextEntity.owner_user_id == owner_id
    ).all()
    used = set()
    for (ids,) in db.query(ContextFact.entity_ids).filter(
        ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == owner_id
    ).all():
        used.update(str(i) for i in (ids or []))
    removed = 0
    for entity in entities:
        if str(entity.id) not in used and entity.role not in ("self", "partner"):
            db.delete(entity)
            removed += 1
    return removed


def erase_user_graph(db: DBSession, user_id: Any) -> Dict[str, int]:
    """Erase everything a person's own graph holds (shared couple facts stay)."""
    owner = _uuid(user_id)
    facts = db.query(ContextFact).filter(
        ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == owner
    ).delete(synchronize_session=False)
    entities = db.query(ContextEntity).filter(
        ContextEntity.scope == S.SCOPE_USER, ContextEntity.owner_user_id == owner
    ).delete(synchronize_session=False)
    episodes = db.query(ContextEpisode).filter(
        ContextEpisode.owner_user_id == owner, ContextEpisode.scope != S.SCOPE_COUPLE
    ).delete(synchronize_session=False)
    return {"facts": facts, "entities": entities, "episodes": episodes}


def forget_session(db: DBSession, session_id: Any, owner_id: Any) -> Dict[str, int]:
    """
    A private conversation was deleted: drop what was learned only from it,
    and its mention from facts that were also heard elsewhere.
    """
    owner, sid = _uuid(owner_id), str(session_id)
    removed = kept = 0
    rows = db.query(ContextFact).filter(
        ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == owner
    ).all()
    for row in rows:
        sources = [str(s) for s in (row.source_session_ids or [])]
        if sid not in sources:
            continue
        remaining = [s for s in sources if s != sid]
        if not remaining:
            db.delete(row)
            removed += 1
        else:
            row.source_session_ids = remaining
            row.evidence = [e for e in (row.evidence or []) if str(e.get("session_id")) != sid]
            row.mention_count = max(1, (row.mention_count or 1) - 1)
            kept += 1
    db.flush()
    _prune_orphan_entities(db, owner)
    db.query(ContextEpisode).filter(
        ContextEpisode.session_id == _uuid(session_id), ContextEpisode.owner_user_id == owner
    ).delete(synchronize_session=False)
    return {"facts_removed": removed, "facts_kept": kept}


def forget_couple_session(db: DBSession, session_id: Any, group_id: Any) -> int:
    """Drop shared facts learned only from this joint session."""
    sid, removed = str(session_id), 0
    for row in db.query(ContextFact).filter(
        ContextFact.scope == S.SCOPE_COUPLE, ContextFact.group_id == _uuid(group_id)
    ).all():
        sources = [str(s) for s in (row.source_session_ids or [])]
        if sid in sources:
            if len(sources) == 1:
                db.delete(row)
                removed += 1
            else:
                row.source_session_ids = [s for s in sources if s != sid]
    db.query(ContextEpisode).filter(ContextEpisode.session_id == _uuid(session_id)).delete(synchronize_session=False)
    return removed


_WORD = re.compile(r"[a-z0-9']+")


def _mentions_any(text: str, terms: List[str]) -> bool:
    lowered = (text or "").lower()
    return any(re.search(rf"\b{re.escape(t)}\b", lowered) for t in terms)


def forget_matching(db: DBSession, user_id: Any, terms: Iterable[str]) -> Dict[str, int]:
    """
    "Can you not remember the stuff about my sister?": remove the person's
    facts about those people or topics (by name, alias or relation).
    """
    owner = _uuid(user_id)
    terms = sorted({t.strip().lower() for t in terms if t and len(t.strip()) > 2})
    if not terms:
        return {"facts_removed": 0, "entities_removed": 0}
    entities = db.query(ContextEntity).filter(
        ContextEntity.scope == S.SCOPE_USER, ContextEntity.owner_user_id == owner
    ).all()
    hit_entities = set()
    for entity in entities:
        names = [entity.name, entity.relation or ""] + list(entity.aliases or [])
        if entity.role in ("self", "partner"):
            continue
        if any(_mentions_any(n, terms) for n in names):
            hit_entities.add(str(entity.id))
    removed = 0
    for row in db.query(ContextFact).filter(
        ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == owner
    ).all():
        ids = {str(i) for i in (row.entity_ids or [])}
        if ids & hit_entities or _mentions_any(row.text, terms):
            db.delete(row)
            removed += 1
    db.flush()
    entities_removed = 0
    for entity in entities:
        if str(entity.id) in hit_entities:
            db.delete(entity)
            entities_removed += 1
    db.flush()
    entities_removed += _prune_orphan_entities(db, owner)
    return {"facts_removed": removed, "entities_removed": entities_removed}


def owned_fact(db: DBSession, user_id: Any, fact_id: Any) -> Optional[ContextFact]:
    """A fact in this person's own graph (never someone else's, never the couple's)."""
    fid = _uuid(fact_id)
    if fid is None:
        return None
    return db.query(ContextFact).filter(
        ContextFact.id == fid,
        ContextFact.scope == S.SCOPE_USER,
        ContextFact.owner_user_id == _uuid(user_id),
    ).first()
