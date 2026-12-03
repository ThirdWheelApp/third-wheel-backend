"""
"What Thirdwheel remembers about you": a person's view of, and control over,
their own context graph.

- GET     /api/users/me/context-graph                  everything in their graph, plus the
                                                        couple's shared facts (read-only)
- DELETE  /api/users/me/context-graph/facts/{id}       forget one thing
- PATCH   /api/users/me/context-graph/facts/{id}       private <-> OK to bring up together
- DELETE  /api/users/me/context-graph/entities/{id}    forget a person or topic and
                                                        everything about them

Only the person's own graph can be changed here; shared facts belong to both
partners. Safety-related facts can never be made shareable.
"""

import uuid
from datetime import datetime
from typing import Any, Dict, List, Optional

from fastapi import APIRouter, Depends, HTTPException, status
from pydantic import BaseModel, ConfigDict, Field
from sqlalchemy.orm import Session

from app.context_graph import schema as S
from app.context_graph import store
from app.db.database import get_db
from app.db.models import ContextEntity, ContextFact, User
from app.utils.auth import get_current_user

router = APIRouter()


class VisibilityUpdate(BaseModel):
    model_config = ConfigDict(populate_by_name=True)
    visibility: str
    share_label: Optional[str] = Field(default=None, alias="shareLabel")


def _iso(value: Optional[datetime]) -> Optional[str]:
    return value.isoformat() if value else None


def _can_share(fact: store.GFact) -> bool:
    return fact.scope == S.SCOPE_USER and fact.visibility in (S.PRIVATE, S.SHAREABLE) and fact.sensitivity != "safety"


def _suggested_label(fact: store.GFact, graph: store.Graph) -> str:
    names = [graph.entities[e].name for e in fact.entity_ids if e in graph.entities
             and graph.entities[e].role not in ("self",)]
    if names:
        return ", ".join(names[:3])
    words = fact.text.split()
    return " ".join(words[:8]) + ("…" if len(words) > 8 else "")


@router.get("/me/context-graph")
async def get_my_context_graph(
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    from app.therapy.memory import _active_group_id

    user_uuid = uuid.UUID(current_user_id)
    group_id = _active_group_id(db, user_uuid)
    graph = store.load_for_owner(db, user_uuid, group_id, include_inactive=True)

    partner_name = None
    for entity in graph.entities.values():
        if entity.role == "partner" and entity.scope == S.SCOPE_USER:
            partner_name = entity.name
    if partner_name is None and group_id:
        from app.therapy.memory import _relationship_info

        partner_name = _relationship_info(db, group_id, user_uuid).partner_name

    people = sorted(
        (e for e in graph.entities.values() if e.scope == S.SCOPE_USER and e.role != "self"),
        key=lambda e: (e.role != "partner", -e.mention_count),
    )
    facts: List[Dict[str, Any]] = []
    counts = {v: 0 for v in S.VISIBILITIES}
    for fact in sorted(graph.facts.values(), key=lambda f: (f.status != S.ACTIVE, -(f.importance or 0),
                                                            -(f.learned_at.timestamp() if f.learned_at else 0))):
        if fact.status == S.ACTIVE:
            counts[fact.visibility] = counts.get(fact.visibility, 0) + 1
        facts.append({
            "id": fact.id,
            "kind": fact.kind,
            "text": fact.text,
            "visibility": fact.visibility,
            "sensitive": fact.sensitivity == "safety",
            "status": fact.status,
            "importance": fact.importance,
            "learnedAt": _iso(fact.learned_at),
            "validFrom": _iso(fact.valid_from),
            "validTo": _iso(fact.valid_to),
            "source": "joint" if fact.scope == S.SCOPE_COUPLE else "private",
            "editable": fact.scope == S.SCOPE_USER,
            "canShare": _can_share(fact),
            "shareLabel": fact.share_label,
            "suggestedShareLabel": _suggested_label(fact, graph) if _can_share(fact) else None,
            "raisedAt": _iso(fact.raised_at),
            "people": [graph.entities[e].name for e in fact.entity_ids
                       if e in graph.entities and graph.entities[e].role != "self"],
        })
    return {
        "partnerName": partner_name,
        "people": [
            {"id": e.id, "name": e.name, "relation": e.relation, "kind": e.kind, "isPartner": e.role == "partner"}
            for e in people
        ],
        "facts": facts,
        "counts": counts,
    }


@router.delete("/me/context-graph/facts/{fact_id}")
async def forget_fact(fact_id: str, current_user_id: str = Depends(get_current_user), db: Session = Depends(get_db)):
    row = store.owned_fact(db, current_user_id, fact_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Not found in your memory")
    # Anything that this replaced stays replaced; it isn't brought back.
    db.delete(row)
    db.flush()
    store._prune_orphan_entities(db, uuid.UUID(current_user_id))
    db.commit()
    return {"forgotten": True}


@router.patch("/me/context-graph/facts/{fact_id}")
async def set_fact_visibility(
    fact_id: str,
    body: VisibilityUpdate,
    current_user_id: str = Depends(get_current_user),
    db: Session = Depends(get_db),
):
    row = store.owned_fact(db, current_user_id, fact_id)
    if row is None:
        raise HTTPException(status_code=404, detail="Not found in your memory")
    wanted = (body.visibility or "").strip().lower()
    if wanted not in (S.PRIVATE, S.SHAREABLE):
        raise HTTPException(status_code=400, detail="Choose private or shareable")
    if row.visibility == S.PROTECTED or row.sensitivity == "safety":
        raise HTTPException(
            status_code=400,
            detail="This stays private: Thirdwheel never brings up anything about safety in a joint session.",
        )
    if wanted == S.SHAREABLE:
        label = " ".join((body.share_label or row.share_label or "").split())[:120]
        if not label:
            raise HTTPException(status_code=400, detail="Add a few words describing the topic")
        row.visibility = S.SHAREABLE
        row.share_label = label
        row.consent = {"at": datetime.utcnow().isoformat(), "via": "settings"}
        row.raised_at = None
    else:
        row.visibility = S.PRIVATE
        row.share_label = None
        row.consent = None
    db.commit()
    return {"id": str(row.id), "visibility": row.visibility, "shareLabel": row.share_label}


@router.delete("/me/context-graph/entities/{entity_id}")
async def forget_entity(entity_id: str, current_user_id: str = Depends(get_current_user), db: Session = Depends(get_db)):
    user_uuid = uuid.UUID(current_user_id)
    try:
        eid = uuid.UUID(entity_id)
    except ValueError:
        raise HTTPException(status_code=404, detail="Not found in your memory")
    entity = db.query(ContextEntity).filter(
        ContextEntity.id == eid, ContextEntity.scope == S.SCOPE_USER, ContextEntity.owner_user_id == user_uuid,
    ).first()
    if entity is None:
        raise HTTPException(status_code=404, detail="Not found in your memory")
    if entity.role in ("self", "partner"):
        raise HTTPException(status_code=400, detail="To forget everything, use Erase memory in Settings")
    removed = 0
    for row in db.query(ContextFact).filter(
        ContextFact.scope == S.SCOPE_USER, ContextFact.owner_user_id == user_uuid,
    ).all():
        if str(eid) in [str(e) for e in (row.entity_ids or [])]:
            db.delete(row)
            removed += 1
    db.delete(entity)
    db.commit()
    return {"forgotten": True, "factsRemoved": removed}
