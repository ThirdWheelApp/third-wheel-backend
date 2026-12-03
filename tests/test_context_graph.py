"""
Context graph: retrieval, extraction checks, updates over time, privacy
boundaries, forgetting, the joint leak guard and the API. No model is called:
extraction gets a scripted payload.
"""

import asyncio
import os
import uuid
from datetime import datetime, timedelta

import pytest

from app.context_graph import retrieve
from app.context_graph import schema as S
from app.context_graph.store import AgendaItem, GEntity, GFact, Graph

TEST_DATABASE_URL = os.getenv("TEST_DATABASE_URL")
db_required = pytest.mark.skipif(
    not TEST_DATABASE_URL or os.getenv("DATABASE_URL") != TEST_DATABASE_URL,
    reason="requires DATABASE_URL and TEST_DATABASE_URL pointing at the same isolated database",
)

NOW = datetime(2026, 12, 3, 12, 0, 0)


def _fact(fid, kind, text, entities, importance=3, visibility=S.PRIVATE, status=S.ACTIVE, scope=S.SCOPE_USER,
          days_ago=5, sessions=("s-old",), superseded_by=None, sensitivity="none", share_label=None):
    when = NOW - timedelta(days=days_ago)
    return GFact(
        id=fid, kind=kind, text=text, entity_ids=list(entities), importance=importance, confidence=0.9,
        visibility=visibility, sensitivity=sensitivity, status=status, scope=scope, valid_from=None, valid_to=None,
        learned_at=when, last_confirmed_at=when, mention_count=1, source_session_ids=list(sessions),
        superseded_by=superseded_by, share_label=share_label,
    )


def _priya_graph() -> Graph:
    g = Graph()
    for e in [
        GEntity("e-dev", "person", "Dev", ["my husband"], "husband", "partner", "", S.SCOPE_USER, 9),
        GEntity("e-anita", "person", "Anita", ["his mom"], "mother-in-law", "", "", S.SCOPE_USER, 4),
        GEntity("e-sun", "topic", "Sunday dinners", [], "", "", "", S.SCOPE_USER, 3),
        GEntity("e-meera", "person", "Meera", [], "sister", "", "", S.SCOPE_USER, 1),
    ]:
        g.entities[e.id] = e
    for f in [
        _fact("f1", "event", "Priya felt unseen when Dev kept eating while Anita said 'Priya is too busy for us "
              "again' at Sunday dinner.", ["e-dev", "e-anita", "e-sun"], 4),
        _fact("f2", "goal", "Priya wants Dev to back her up with his mother.", ["e-dev", "e-anita"], 5),
        _fact("f3", "background", "Priya skipped her sister Meera's 40th birthday in Austin for a Sunday dinner.",
              ["e-meera", "e-sun"], 3),
        _fact("f4", "background", "Priya works as a hospital pharmacist on night shifts.", [], 2),
        _fact("f5", "background", "Priya and Dev live in Austin.", ["e-dev"], 3, status=S.SUPERSEDED,
              superseded_by="f6", days_ago=40),
        _fact("f6", "background", "Priya and Dev moved to Denver in October.", ["e-dev"], 3),
        _fact("f7", "event", "Priya said she'd ask Dev to say one thing next Sunday.", ["e-dev", "e-sun"], 3,
              sessions=("s-now",), days_ago=0),
    ]:
        g.facts[f.id] = f
    g.links.append(("f1", "f2", "for_goal"))
    return g


# ---------------------------------------------------------------------------
# Retrieval (pure)
# ---------------------------------------------------------------------------

def test_tokens_use_relation_synonyms_and_light_stemming():
    assert retrieve.tokens("My mom keeps calling") == ["mother", "keep", "call"]
    assert "dinner" in retrieve.tokens("Sunday dinners")


def test_a_relation_word_finds_the_person_and_what_is_linked_to_them():
    g = _priya_graph()
    assert retrieve.match_entities(g, "my mom-in-law did it again")["e-anita"] > 0
    ranked = retrieve.rank_facts(g, "my mother-in-law did it again", NOW)
    order = sorted(ranked.scores, key=lambda k: -ranked.scores[k])
    assert order.index("f1") < order.index("f4")
    assert order.index("f2") < order.index("f4")
    # Graph links carry weight beyond exact words: f2 never says "mother-in-law".
    assert ranked.graph.get("f2", 0) > 0


def test_private_selection_pins_goals_and_finds_what_was_asked_about():
    g = _priya_graph()
    sel = retrieve.select_private(g, "I keep thinking about Meera's birthday", now=NOW)
    assert "f2" in [f.id for f in sel.pinned]
    assert "f3" in [f.id for f in sel.relevant]
    assert sel.people[0].name == "Dev"


def test_a_long_session_brings_back_its_own_early_details_and_shows_what_changed():
    g = _priya_graph()
    sel = retrieve.select_private(g, "where do we even live now", now=NOW, session_id="s-now", long_session=True)
    ids = sel.fact_ids()
    assert "f7" in ids
    assert ("f5", "f6") in [(old.id, new.id) for old, new in sel.changed] or "f6" not in ids
    text = retrieve.render_private(sel, "Priya", "Dev")
    assert text.startswith("<context_graph>") and "People: Dev (husband)" in text
    assert "Priya and Dev live in Austin" not in text.split("No longer true")[0]


def test_something_coming_up_is_always_in_view():
    g = _priya_graph()
    talk = _fact("f9", "commitment", "Priya will talk to Dev on Thursday before Sunday dinner.", ["e-dev"], 3)
    talk.valid_from = NOW + timedelta(days=2)
    g.facts["f9"] = talk
    sel = retrieve.select_private(g, "unrelated question about work", now=NOW)
    assert [f.id for f in sel.upcoming] == ["f9"]
    assert "Coming up or just happened:" in retrieve.render_private(sel, "Priya", "Dev")


def test_budget_keeps_the_context_small():
    g = _priya_graph()
    for i in range(200):
        g.facts[f"x{i}"] = _fact(f"x{i}", "background", f"Detail number {i} about Sunday dinners and Dev.",
                                 ["e-dev", "e-sun"], 2)
    sel = retrieve.select_private(g, "Sunday dinners with Dev", now=NOW, budget_chars=1500)
    rendered = retrieve.render_private(sel, "Priya", "Dev")
    assert len(rendered) < 2400


def test_joint_rendering_carries_only_shared_facts_and_agenda_labels():
    g = Graph()
    g.facts["c1"] = _fact("c1", "agreement", "Jordan and Casey agreed to talk before purchases over $200.", [],
                          4, visibility=S.SHARED, scope=S.SCOPE_COUPLE)
    g.agenda.append(AgendaItem("p1", "user-jordan", "the bike budget", NOW))
    sel = retrieve.select_joint(g, "money again", {"user-jordan": "Jordan"}, now=NOW)
    text = retrieve.render_joint(sel)
    assert "purchases over $200" in text
    assert 'Jordan: "the bike budget"' in text


# ---------------------------------------------------------------------------
# Database-backed: extraction checks, updates, privacy, forgetting, API
# ---------------------------------------------------------------------------

@pytest.fixture()
def couple():
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Group, Message, Session, User

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    with SessionLocal() as db:
        priya = User(id=uuid.uuid4(), email=f"priya-{uuid.uuid4().hex[:6]}@example.com", name="Priya")
        dev = User(id=uuid.uuid4(), email=f"dev-{uuid.uuid4().hex[:6]}@example.com", name="Dev")
        db.add_all([priya, dev])
        db.commit()
        group = Group(id=uuid.uuid4(), partner1_id=priya.id, partner2_id=dev.id, status="active")
        db.add(group)
        db.commit()
        session = Session(id=uuid.uuid4(), group_id=group.id, type="private", status="active",
                          created_by=priya.id, participants=[priya.id])
        db.add(session)
        db.commit()
        texts = [
            (priya.id, "the sunday thing happened again. his mom said 'priya is too busy for us again' and dev just kept eating"),
            ("therapist", "That sounds painful. What was that like for you?"),
            (priya.id, "i want to talk to dev about this together in our joint session, can you help me bring it up?"),
            (priya.id, "he shoved me into the counter last week when i didn't answer fast enough"),
            (priya.id, "for now we're staying at my cousin's place at 42 Elm Street"),
            (priya.id, "we live in austin, close to his parents"),
            (priya.id, "honestly i'm just upset about the whole thing"),
        ]
        for i, (sender, text) in enumerate(texts, start=1):
            db.add(Message(id=uuid.uuid4(), session_id=session.id, sender_id=str(sender),
                           sender_name="Thirdwheel" if sender == "therapist" else "Priya",
                           content=text, sequence_number=i))
        db.commit()
        ids = {"priya": priya.id, "dev": dev.id, "group": group.id, "session": session.id}
    yield ids
    Base.metadata.drop_all(bind=engine)


def _scripted(monkeypatch, payloads):
    from app.context_graph import extract
    from app.llm import LLMResult

    calls = []

    async def fake(**kwargs):
        calls.append(kwargs)
        payload = payloads.pop(0) if payloads else {"entities": [], "facts": [], "links": []}
        return payload, LLMResult(text="{}", model="fake", purpose=kwargs.get("purpose", ""), latency_ms=1,
                                  stop_reason="end_turn")

    monkeypatch.setattr(extract, "complete_json", fake)
    return calls


def _fact_item(ref, text, quote, seq, kind="event", op="add", target="", sensitivity="none", consent="", label="",
               entities=(), importance=3, valid_from=""):
    return {
        "ref": ref, "op": op, "target_id": target, "kind": kind, "text": text, "entities": list(entities),
        "importance": importance, "confidence": 0.9, "valid_from": valid_from, "sensitivity": sensitivity,
        "evidence_quote": quote, "evidence_seq": seq, "share_consent_quote": consent, "share_label": label,
    }


def _first_extraction(monkeypatch, ids):
    from app.context_graph import extract, service
    from app.db.database import SessionLocal
    from app.db.models import Session

    payload = {
        "entities": [
            {"ref": "n1", "existing_id": "", "kind": "person", "name": "Anita", "relation": "mother-in-law",
             "aliases": ["his mom"], "description": ""},
            {"ref": "n2", "existing_id": "", "kind": "person", "name": "Dev", "relation": "husband", "aliases": [],
             "description": ""},
            {"ref": "n3", "existing_id": "", "kind": "topic", "name": "Sunday dinners", "relation": "",
             "aliases": [], "description": ""},
        ],
        "facts": [
            _fact_item("f1", "Priya felt unseen when Dev kept eating while his mother said 'Priya is too busy for us again'.",
                       "his mom said 'priya is too busy for us again' and dev just kept eating", 1,
                       entities=["n1", "n2", "n3"], importance=4),
            _fact_item("f2", "Priya wants to bring up Sunday dinners with Dev in a joint session.",
                       "i want to talk to dev about this together", 3, kind="goal",
                       consent="i want to talk to dev about this together in our joint session, can you help me bring it up?",
                       label="Sunday dinners with his mom", entities=["n2", "n3"]),
            _fact_item("f3", "Priya hates her mother-in-law.", "i hate his mother so much", 1, kind="feeling"),
            _fact_item("f4", "Dev shoved Priya into the counter.", "he shoved me into the counter last week", 4,
                       importance=5),
            _fact_item("f5", "Priya is staying at her cousin's place at 42 Elm Street.",
                       "for now we're staying at my cousin's place at 42 Elm Street", 5, kind="background"),
            _fact_item("f6", "Dev is a narcissist who ignores Priya.", "dev just kept eating", 1, kind="pattern"),
            _fact_item("f7", "Priya is upset about Sunday dinners.", "honestly i'm just upset about the whole thing", 7,
                       kind="feeling", consent="honestly i'm just upset about the whole thing", label="upset"),
            _fact_item("f8", "Priya and Dev live in Austin, close to Dev's parents.", "we live in austin, close to his parents",
                       6, kind="background", entities=["n2"]),
        ],
        "links": [{"from": "f1", "to": "f2", "relation": "for_goal"}, {"from": "f1", "to": "zzz", "relation": "led_to"}],
    }
    _scripted(monkeypatch, [payload])
    with SessionLocal() as db:
        session = db.get(Session, ids["session"])
        return asyncio.run(service.extract_session(db, session, final=True))


@db_required
def test_extraction_keeps_only_grounded_safe_facts_and_sets_visibility(monkeypatch, couple):
    from app.db.database import SessionLocal
    from app.db.models import ContextEntity, ContextEpisode, ContextFact, ContextLink

    results = _first_extraction(monkeypatch, couple)
    stats = results[0]
    assert stats.added == 5
    assert stats.dropped_unsupported == 1      # a quote she never wrote
    assert stats.dropped_logistics == 1        # where she's staying
    assert stats.dropped_label == 1            # a label she didn't use
    with SessionLocal() as db:
        facts = {f.text: f for f in db.query(ContextFact).all()}
        shoved = next(f for t, f in facts.items() if "shoved" in t)
        assert shoved.visibility == S.PROTECTED and shoved.sensitivity == "safety"
        raise_it = next(f for t, f in facts.items() if "joint session" in t)
        assert raise_it.visibility == S.SHAREABLE and raise_it.share_label == "Sunday dinners with his mom"
        assert raise_it.consent["via"] == "conversation"
        upset = next(f for t, f in facts.items() if "upset" in t)
        assert upset.visibility == S.PRIVATE and upset.share_label is None   # being upset isn't consent
        assert all("Elm" not in t and "narcissist" not in t for t in facts)
        people = {e.name: e for e in db.query(ContextEntity).all()}
        assert people["Dev"].role == "partner" and people["Priya"].role == "self"
        assert len([e for e in people.values() if e.name == "Dev"]) == 1   # "husband" reused the partner
        assert people["Anita"].relation == "mother-in-law"
        assert db.query(ContextLink).count() == 1                           # the unknown ref was ignored
        episode = db.query(ContextEpisode).one()
        assert (episode.from_seq, episode.to_seq) == (1, 7)


@db_required
def test_confirm_supersede_retract_and_invented_ids(monkeypatch, couple):
    from app.context_graph import service, store
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Message, Session

    _first_extraction(monkeypatch, couple)
    with SessionLocal() as db:
        facts = {f.text: f for f in db.query(ContextFact).all()}
        handle = lambda row: "f:" + str(row.id).replace("-", "")[:8]
        unseen = next(f for t, f in facts.items() if "unseen" in t)
        austin = next(f for t, f in facts.items() if "Austin" in t)
        upset = next(f for t, f in facts.items() if "upset" in t)
        for i, text in enumerate([
            "it happened AGAIN, his mom said i'm too busy for them and dev kept eating",
            "oh and we moved to denver in october, we're not in austin anymore",
            "actually that's not right, i'm not upset about it, i'm just tired",
            "my sister meera keeps texting me about it",
        ], start=8):
            db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                           sender_name="Priya", content=text, sequence_number=i))
        db.commit()
        payload = {
            "entities": [{"ref": "n9", "existing_id": "", "kind": "person", "name": "Meera", "relation": "sister",
                          "aliases": [], "description": ""}],
            "facts": [
                _fact_item("a", unseen.text, "his mom said i'm too busy for them and dev kept eating", 8, op="confirm",
                           target=handle(unseen)),
                _fact_item("b", "Priya and Dev moved to Denver in October.", "we moved to denver in october", 9,
                           kind="background", op="supersede", target=handle(austin), valid_from="2026-10-01"),
                _fact_item("c", "", "actually that's not right, i'm not upset about it", 10, op="retract",
                           target=handle(upset)),
                _fact_item("d", "Priya's sister Meera keeps texting her about Sunday dinners.",
                           "my sister meera keeps texting me about it", 11, kind="event", op="update",
                           target="f:deadbeef", entities=["n9"]),
            ],
            "links": [],
        }
        _scripted(monkeypatch, [payload])
        asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        db.expire_all()
        assert db.get(ContextFact, unseen.id).mention_count == 2
        old = db.get(ContextFact, austin.id)
        assert old.status == S.SUPERSEDED and old.superseded_by is not None and old.valid_to is not None
        assert db.get(ContextFact, upset.id) is None
        assert any("Meera" in f.text for f in db.query(ContextFact).all())   # unknown id -> added, not trusted

        # The person's view: current facts only, the change remembered.
        graph = store.load_for_owner(db, couple["priya"], couple["group"], include_inactive=True)
        sel = retrieve.select_private(graph, "remind me where we live", now=datetime.utcnow())
        text = retrieve.render_private(sel, "Priya", "Dev")
        assert "Denver" in text


@db_required
def test_joint_sessions_never_load_private_text_only_agenda_labels(monkeypatch, couple):
    from app.context_graph import store
    from app.db.database import SessionLocal
    from app.db.models import ContextFact

    _first_extraction(monkeypatch, couple)
    with SessionLocal() as db:
        db.add(ContextFact(id=uuid.uuid4(), scope=S.SCOPE_USER, owner_user_id=couple["dev"], kind="concern",
                           text="Dev has been meeting a divorce lawyer named Karen Whitfield.", entity_ids=[],
                           visibility=S.PRIVATE, source_session_ids=[], evidence=[]))
        db.add(ContextFact(id=uuid.uuid4(), scope=S.SCOPE_COUPLE, group_id=couple["group"], kind="agreement",
                           text="Priya and Dev agreed to leave Sunday dinners by 8pm.", entity_ids=[],
                           visibility=S.SHARED, source_session_ids=[], evidence=[]))
        db.commit()
        joint = store.load_for_joint(db, couple["group"], [couple["priya"], couple["dev"]])
        assert [f.text for f in joint.facts.values()] == ["Priya and Dev agreed to leave Sunday dinners by 8pm."]
        assert [a.label for a in joint.agenda] == ["Sunday dinners with his mom"]
        rendered = retrieve.render_joint(retrieve.select_joint(joint, "", {str(couple["priya"]): "Priya"}))
        for private in ("Karen", "shoved", "unseen", "Austin", "wants to bring up"):
            assert private not in rendered
        dev_view = store.load_for_owner(db, couple["dev"], couple["group"])
        assert all("Priya felt" not in f.text and "shoved" not in f.text for f in dev_view.facts.values())
        assert any("8pm" in f.text for f in dev_view.facts.values())


@db_required
def test_prompts_get_the_graph_and_the_joint_prompt_stays_clean(monkeypatch, couple):
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Session
    from app.therapy import engine

    _first_extraction(monkeypatch, couple)
    with SessionLocal() as db:
        db.add(ContextFact(id=uuid.uuid4(), scope=S.SCOPE_USER, owner_user_id=couple["dev"], kind="concern",
                           text="Dev has been meeting a divorce lawyer named Karen Whitfield.", entity_ids=[],
                           visibility=S.PRIVATE, source_session_ids=[], evidence=[]))
        joint = Session(id=uuid.uuid4(), group_id=couple["group"], type="joint", status="active",
                        created_by=couple["priya"], participants=[couple["priya"], couple["dev"]])
        db.add(joint)
        db.commit()
        private = engine.build_private_request(db, db.get(Session, couple["session"]), str(couple["priya"]))
        context = private.system[1]["text"]
        assert "<context_graph>" in context and "unseen" in context and "Karen" not in context
        joint_request = engine.build_joint_request(db, db.get(Session, joint.id))
        joint_text = "\n".join(b["text"] for b in joint_request.system)
        assert "Sunday dinners with his mom" in joint_text
        for private_word in ("Karen", "shoved", "unseen", "Austin"):
            assert private_word not in joint_text


@db_required
def test_forgetting_paths(monkeypatch, couple):
    from app.context_graph import store
    from app.db.database import SessionLocal
    from app.db.models import ContextEntity, ContextFact

    _first_extraction(monkeypatch, couple)
    with SessionLocal() as db:
        db.add(ContextEntity(id=uuid.uuid4(), scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="person",
                             name="Meera", relation="sister", aliases=[]))
        db.commit()
        meera = db.query(ContextEntity).filter(ContextEntity.name == "Meera").one()
        db.add(ContextFact(id=uuid.uuid4(), scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="event",
                           text="Priya skipped Meera's birthday.", entity_ids=[str(meera.id)], visibility=S.PRIVATE,
                           source_session_ids=["other"], evidence=[]))
        db.commit()
        result = store.forget_matching(db, couple["priya"], ["sister"])
        db.commit()
        assert result["facts_removed"] == 1
        assert db.query(ContextEntity).filter(ContextEntity.name == "Meera").first() is None

        # Deleting the conversation removes what was learned only from it.
        before = db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).count()
        assert before > 0
        store.forget_session(db, couple["session"], couple["priya"])
        db.commit()
        assert db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).count() == 0

        store.erase_user_graph(db, couple["priya"])
        db.commit()
        assert db.query(ContextEntity).filter(ContextEntity.owner_user_id == couple["priya"]).count() == 0


@db_required
def test_leak_guard_flags_private_only_names_not_said_in_the_room(couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextEntity

    with SessionLocal() as db:
        for name, owner in (("Karen Whitfield", couple["dev"]), ("Anita", couple["priya"]), ("Mom", couple["priya"])):
            db.add(ContextEntity(id=uuid.uuid4(), scope=S.SCOPE_USER, owner_user_id=owner, kind="person", name=name,
                                 aliases=[]))
        db.add(ContextEntity(id=uuid.uuid4(), scope=S.SCOPE_COUPLE, group_id=couple["group"], kind="person",
                             name="Anita", aliases=[]))
        db.commit()
        names = service.private_only_names(db, couple["group"], [couple["priya"], couple["dev"]])
    assert names == ["Karen Whitfield"]
    assert service.leaked_names("Dev, is this about Karen Whitfield?", "Priya: we keep fighting", names) == ["Karen Whitfield"]
    assert service.leaked_names("Dev, is this about Karen Whitfield?", "Dev: I talked to Karen Whitfield", names) == []


@db_required
def test_incremental_extraction_waits_for_enough_new_messages(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import Message, Session

    calls = _scripted(monkeypatch, [])
    with SessionLocal() as db:
        session = db.get(Session, couple["session"])
        assert len(asyncio.run(service.extract_session(db, session))) == 1   # 6 of hers: due
        assert len(calls) == 1
        db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                       sender_name="Priya", content="one more thing", sequence_number=20))
        db.commit()
        assert asyncio.run(service.extract_session(db, session)) == []        # 1 new: not yet
        assert len(asyncio.run(service.extract_session(db, session, final=True))) == 1


@db_required
def test_the_person_can_see_share_and_forget_their_graph(monkeypatch, couple):
    from fastapi.testclient import TestClient

    from app.main import app
    from app.utils.auth import create_access_token

    _first_extraction(monkeypatch, couple)
    token, _ = create_access_token(str(couple["priya"]), "priya@example.com")
    auth = {"Authorization": f"Bearer {token}"}
    other, _ = create_access_token(str(couple["dev"]), "dev@example.com")
    with TestClient(app) as client:
        body = client.get("/api/users/me/context-graph", headers=auth).json()
        assert body["partnerName"] == "Dev"
        by_text = {f["text"]: f for f in body["facts"]}
        unseen = next(f for t, f in by_text.items() if "unseen" in t)
        shoved = next(f for t, f in by_text.items() if "shoved" in t)
        assert unseen["visibility"] == "private" and unseen["canShare"] is True
        assert shoved["visibility"] == "protected" and shoved["canShare"] is False and shoved["sensitive"] is True
        assert body["counts"]["shareable"] == 1

        assert client.patch(f"/api/users/me/context-graph/facts/{unseen['id']}", json={"visibility": "shareable"},
                            headers=auth).status_code == 400   # needs a label
        ok = client.patch(f"/api/users/me/context-graph/facts/{unseen['id']}",
                          json={"visibility": "shareable", "shareLabel": "how Sunday dinners go"}, headers=auth)
        assert ok.status_code == 200 and ok.json()["visibility"] == "shareable"
        assert client.patch(f"/api/users/me/context-graph/facts/{shoved['id']}",
                            json={"visibility": "shareable", "shareLabel": "x"}, headers=auth).status_code == 400

        # Someone else's memory can't be read or changed.
        assert client.delete(f"/api/users/me/context-graph/facts/{unseen['id']}",
                             headers={"Authorization": f"Bearer {other}"}).status_code == 404
        assert client.delete(f"/api/users/me/context-graph/facts/{unseen['id']}", headers=auth).json() == {"forgotten": True}

        # Anita was only in the fact just forgotten, so she went with it.
        after = client.get("/api/users/me/context-graph", headers=auth).json()
        assert "Anita" not in [p["name"] for p in after["people"]]
        topic = next(p for p in after["people"] if p["name"] == "Sunday dinners")
        gone = client.delete(f"/api/users/me/context-graph/entities/{topic['id']}", headers=auth).json()
        assert gone == {"forgotten": True, "factsRemoved": 1}
        partner = next(p for p in body["people"] if p["isPartner"])
        assert client.delete(f"/api/users/me/context-graph/entities/{partner['id']}", headers=auth).status_code == 400
