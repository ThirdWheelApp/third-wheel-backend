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


def test_coming_up_puts_what_is_ahead_first_and_skips_this_conversations_own_moments():
    g = _priya_graph()
    birthday = _fact("f10", "background", "Meera's birthday party is on December 13.", ["e-meera"], 3)
    birthday.valid_from = NOW + timedelta(days=10)
    now_moment = _fact("f11", "event", "Priya is lying awake right now.", [], 3, sessions=("s-now",), days_ago=0)
    now_moment.valid_from = NOW - timedelta(hours=1)
    last_week = _fact("f12", "event", "Anita criticized Priya's cooking at Diwali.", ["e-anita"], 3)
    last_week.valid_from = NOW - timedelta(days=3)
    talk = _fact("f9", "commitment", "Priya will talk to Dev on Thursday.", ["e-dev"], 3)
    talk.valid_from = NOW + timedelta(days=2)
    for f in (birthday, now_moment, last_week, talk):
        g.facts[f.id] = f
    sel = retrieve.select_private(g, "", now=NOW, session_id="s-now")
    assert [f.id for f in sel.upcoming] == ["f9", "f10", "f12"]


def test_a_when_question_finds_the_fact_that_says_since_when():
    g = _priya_graph()
    g.facts["f20"] = _fact("f20", "background", "Priya has been working nights since August when the pharmacy cut staff.", [], 2)
    for i in range(30):  # plenty of other, more important facts
        g.facts[f"x{i}"] = _fact(f"x{i}", "feeling", f"Priya feels thing number {i} about the family.", [], 4)
    sel = retrieve.select_private(g, "what are the twins' names? when did all this start again?", now=NOW)
    assert "f20" in [f.id for f in sel.relevant]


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


def test_a_relationship_must_have_been_said_or_already_known():
    from types import SimpleNamespace as E

    from app.context_graph import grounding

    lena = E(name="Lena", aliases=[], relation="wife", role="")
    said = ["ava asked me to read her a bedtime story tonight"]
    # The live failure: Ava (his daughter, not yet introduced) written up as his wife.
    assert grounding.check_relations("Noah's wife Ava asked him to read her a bedtime story.", said, [lena], "Noah") == (
        "Ava asked him to read her a bedtime story.", 1)
    assert grounding.check_relations("Noah told his wife, Ava, about it.", said, [lena], "Noah") == (
        "Noah told Ava about it.", 1)
    assert grounding.check_relations("Ava is Noah's wife.", said, [lena], "Noah") == (None, 0)
    # Said in this part, known already, or implied by the partner's side of the family: kept.
    assert grounding.check_relations("Lena, Noah's wife, is unaware of the debt.", ["she doesn't know"], [lena], "Noah")[1] == 0
    assert grounding.check_relations("Noah's daughter Ava asked for a story.", ["our twins ava and max are six"], [], "Noah")[1] == 0
    anita = E(name="Anita", aliases=["his mom"], relation="mother-in-law", role="")
    assert grounding.check_relations("Dev's mother Anita criticized Priya's cooking.", [], [anita], "Priya")[1] == 0
    assert grounding.check_relations("Priya's mother-in-law Anita said it again.", ["his mom anita said it again"], [], "Priya")[1] == 0
    dev = E(name="Dev", aliases=[], relation="partner", role="partner")
    assert grounding.check_relations("Priya's husband Dev kept eating.", ["dev kept eating"], [dev], "Priya")[1] == 0
    # A list is not an aside.
    assert grounding.check_relations("Noah worries about Ava, Max, his wife and his dad.", said, [lena], "Noah")[1] == 0


def test_amounts_must_have_been_said_and_stated_relationships_are_read_directly():
    from app.context_graph import grounding

    said = ["it's $12,400 across two credit cards", "on tuesday i slipped and lost $300 in one night"]
    assert grounding.unsupported_amounts("Noah's debt grew to $12,700 after losing another $300.", said) == {"12700"}
    assert not grounding.unsupported_amounts("Noah owes $12.4k on two cards, as of 2026-12-03.", said)
    assert not grounding.unsupported_amounts("Dev lent Vikram $5,000.", ["i lent my brother vikram $5k"])
    assert grounding.stated_relations(["my sponsor gus says call him", "our twins ava and max are six",
                                       "my best friend tasha is a nurse", "my wife doesn't know"]) == [
        ("gus", "sponsor"), ("ava", "child"), ("max", "child"), ("tasha", "best friend"), ("doesn't", "wife")]


def test_dates_need_a_time_in_their_words_and_recall_questions_are_not_facts():
    from app.context_graph import grounding

    assert grounding.says_when("lena's birthday is march 14")
    assert grounding.says_when("two weeks ago sam shoved me")
    assert grounding.says_when("i'm going to talk to dev on thursday")
    assert not grounding.says_when("my wife lena doesn't know about any of it")
    assert not grounding.says_when("may i ask something? i sat down and this is hard")
    for asked in ("wait what was the name of the app again, i'm writing everything down",
                  "did i tell you my brother's name?", "how much did i lose on tuesday?"):
        assert grounding.RECALL_QUESTION.search(asked)
    assert not grounding.RECALL_QUESTION.search("do you think dev will leave me?")


def test_dates_settle_on_the_right_year_and_week():
    from app.context_graph.grounding import settle_date

    today = datetime(2026, 12, 3, 12)
    assert settle_date(datetime(2025, 11, 1), "on november 1st anita criticized my cooking", today) == datetime(2026, 11, 1)
    assert settle_date(datetime(2026, 3, 14), "lena's birthday is march 14", today) == datetime(2027, 3, 14)
    assert settle_date(datetime(2026, 12, 6), "at sunday dinner he actually said it", today) == datetime(2026, 11, 29)
    assert settle_date(datetime(2026, 12, 10), "i'm going to talk to dev on thursday", today) == datetime(2026, 12, 10)
    assert settle_date(datetime(2026, 12, 8), "i'm going to talk to dev on thursday", today) == datetime(2026, 12, 10)
    assert settle_date(None, "anything", today) is None


def test_a_day_said_relative_to_today_is_counted_from_today():
    from app.context_graph.grounding import settle_date

    today = datetime(2026, 12, 3, 12)  # a Thursday
    # Live run 3: the model filed both of these under the year before.
    assert settle_date(datetime(2025, 12, 1), "on tuesday i slipped and lost $300 in one night", today) == datetime(2026, 12, 1)
    assert settle_date(datetime(2025, 11, 24), "leo asked if i wanted to grab beers last weekend", today) == datetime(2026, 11, 28)
    # A loose one ("last weekend") keeps the model's day when it's close.
    assert settle_date(datetime(2026, 11, 29), "leo asked if i wanted to grab beers last weekend", today) == datetime(2026, 11, 29)
    assert settle_date(datetime(2026, 12, 3), "going to call gus first thing tomorrow", today) == datetime(2026, 12, 4)
    assert settle_date(datetime(2026, 12, 2), "so i think i want to tell lena on saturday after the kids' game", today) == datetime(2026, 12, 5)
    assert settle_date(datetime(2026, 11, 1), "she called me two days ago", today) == datetime(2026, 12, 1)
    # Two weekdays named: the model's day, moved onto the nearest one (a replay filed this on a Wednesday).
    assert settle_date(datetime(2026, 12, 9), "i'm going to talk to dev on thursday, before sunday's dinner",
                       today) == datetime(2026, 12, 10)
    # Recurring, or a coarser time: the model's reading stands.
    assert settle_date(datetime(2026, 11, 8), "we go every sunday", today) == datetime(2026, 11, 8)
    assert settle_date(datetime(2026, 8, 1), "it started in august when my hours got cut", today) == datetime(2026, 8, 1)


def test_a_quote_about_something_else_backs_no_fact_and_different_facts_never_merge():
    from app.context_graph.consolidate import _same_thing
    from app.context_graph.extract import _quote_backs

    names = {"priya", "dev"}
    # Live run 3: the habit was filed as saying again that Biscuit was happy to see her.
    assert not _quote_backs("Biscuit, Priya's dog, was happy to see her when she returned.",
                            "just got back from a walk with biscuit, my corgi, is the only thing that calms me down "
                            "after those dinners", names)
    assert _quote_backs("Dev's new role as staff engineer involves heavy responsibilities and many late nights.",
                        "i just got promoted to staff engineer... but i'm exhausted", names)
    assert _same_thing("Priya switched to day shifts as a hospital pharmacist.", "Priya works day shifts now.", names)
    assert not _same_thing("Biscuit, Priya's dog, was happy to see her when she returned.",
                           "Biscuit curled up on Priya's journal.", names)


def test_commentary_and_quote_debris_are_cleaned():
    from app.context_graph import grounding

    assert grounding.strip_meta(
        "Noah fears disappointing Gus, though who Gus is has not yet been clarified.") == "Noah fears disappointing Gus."
    assert grounding.strip_meta("Gus's role hasn't been specified.") is None
    assert grounding.strip_meta("Noah has not mentioned the debt to Lena.") == "Noah has not mentioned the debt to Lena."
    assert grounding.clean_quote('"i feel guilty every time i see the statements", message 20') == (
        "i feel guilty every time i see the statements")
    assert grounding.clean_quote("[12] Priya: we moved to denver") == "we moved to denver"
    assert grounding.clean_quote("12,400 across two cards") == "12,400 across two cards"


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


def _scripted(monkeypatch, payloads, pick=None, tidy=None):
    """Scripted model: extraction answers in order; `pick(listing)` chooses notes to forget;
    `tidy(listing)` answers the end-of-session consolidation."""
    from app.context_graph import consolidate, extract, forget
    from app.llm import LLMResult

    calls = []

    async def fake(**kwargs):
        calls.append(kwargs)
        if kwargs.get("purpose") == "context_graph_forget":
            payload = {"forget": pick(kwargs["messages"][0]["content"]) if pick else []}
        elif kwargs.get("purpose") == "context_graph_consolidate":
            payload = tidy(kwargs["messages"][0]["content"]) if tidy else {"replaced": [], "same": []}
        else:
            payload = payloads.pop(0) if payloads else {"entities": [], "facts": [], "links": []}
        return payload, LLMResult(text="{}", model="fake", purpose=kwargs.get("purpose", ""), latency_ms=1,
                                  stop_reason="end_turn")

    monkeypatch.setattr(extract, "complete_json", fake)
    monkeypatch.setattr(forget, "complete_json", fake)
    monkeypatch.setattr(consolidate, "complete_json", fake)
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


@db_required
def test_guessed_relationships_and_commentary_are_not_kept(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextEntity, ContextFact, Session

    payload = {
        "entities": [
            {"ref": "n1", "existing_id": "", "kind": "person", "name": "Anita", "relation": "partner", "aliases": [],
             "description": ""},
            {"ref": "n2", "existing_id": "", "kind": "person", "name": "Dev's mom", "relation": "mother-in-law",
             "aliases": [], "description": ""},
        ],
        "facts": [
            _fact_item("f1", "Priya's sister Anita said 'Priya is too busy for us again'.",
                       "his mom said 'priya is too busy for us again'", 1, entities=["n1"]),
            _fact_item("f2", "Anita is Priya's wife.", "dev just kept eating", 1, kind="relationship"),
            _fact_item("f3", "Priya and Dev live in Austin, though which part of town has not been specified.",
                       '"we live in austin, close to his parents", message 6', 6, kind="background"),
        ],
        "links": [],
    }
    _scripted(monkeypatch, [payload])
    with SessionLocal() as db:
        stats = asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        facts = {f.text: f for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()}
        people = {e.name: e for e in db.query(ContextEntity).filter(ContextEntity.owner_user_id == couple["priya"]).all()}

    # The fixture's "he shoved me" message isn't cited by any fact, so its words are kept, protected.
    assert set(facts) == {"Anita said 'Priya is too busy for us again'.", "Priya and Dev live in Austin.",
                          'Priya said: "he shoved me into the counter last week when i didn\'t answer fast enough"'}
    assert facts["Priya and Dev live in Austin."].evidence[0]["quote"] == "we live in austin, close to his parents"
    # A guessed "partner" never merges someone into Dev, and isn't kept.
    assert not people["Anita"].relation
    assert "Anita" not in (people["Dev"].aliases or [])
    assert people["Dev's mom"].relation == "mother-in-law"  # the name itself says it
    assert (stats[0].relations_cut, stats[0].dropped_relation, stats[0].entity_relations_cleared) == (1, 1, 1)


@db_required
def test_specifics_the_first_pass_missed_get_a_second_look(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Message, Session

    with SessionLocal() as db:
        db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                       sender_name="Priya", sequence_number=8,
                       content="the app he uses is called luckyreel and he owes $12,400 on two cards"))
        db.commit()
    first = {"entities": [], "links": [], "facts": [
        _fact_item("f1", "Priya and Dev live in Austin.", "we live in austin", 6, kind="background")]}
    second = {"entities": [], "links": [], "facts": [
        _fact_item("f1", "Dev gambles on an app called LuckyReel and owes $12,400 across two cards.",
                   "the app he uses is called luckyreel and he owes $12,400 on two cards", 8, kind="background"),
        # Restated in the second pass: not another mention.
        _fact_item("f2", "Priya and Dev live in Austin.", "we live in austin", 6, kind="background"),
    ]}
    calls = _scripted(monkeypatch, [first, second])
    with SessionLocal() as db:
        stats = asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        facts = {f.text: f for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()}

    assert len(calls) == 2
    asked = calls[1]["messages"][0]["content"]
    assert '"luckyreel" (message 8)' in asked and '"$12,400" (message 8)' in asked
    # Safety lines and logistics are never pointed at again.
    assert "(message 4)" not in asked.split("STILL MISSING")[1] and "Elm" not in asked.split("STILL MISSING")[1]
    assert "Dev gambles on an app called LuckyReel and owes $12,400 across two cards." in facts
    assert facts["Priya and Dev live in Austin."].mention_count == 1
    assert (stats[0].gleaned, stats[0].missing_specifics) == (2, 0)


@db_required
def test_a_misfiled_confirm_becomes_its_own_fact_and_a_stated_habit_gets_a_second_look(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Message, Session

    biscuit = uuid.uuid4()
    with SessionLocal() as db:
        db.add(ContextFact(id=biscuit, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="background",
                           text="Biscuit, Priya's dog, was happy to see her when she returned.", entity_ids=[],
                           visibility=S.PRIVATE, sensitivity="none", status=S.ACTIVE, source_session_ids=["earlier"],
                           evidence=[], mention_count=1))
        for seq, text in ((8, "ugh just got back from a walk with biscuit, my corgi, is the only thing that calms me "
                               "down after those dinners"),
                          (9, "journaling before bed is the one thing that helps me sleep")):
            db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                           sender_name="Priya", sequence_number=seq, content=text))
        db.commit()
    handle = "f:" + str(biscuit).replace("-", "")[:8]
    walk = "ugh just got back from a walk with biscuit, my corgi, is the only thing that calms me down after those dinners"
    first = {"entities": [], "links": [], "facts": [
        _fact_item("f1", "Priya and Dev live in Austin.", "we live in austin", 6, kind="background"),
        # Live run 3: the habit filed as saying again that Biscuit was happy to see her.
        _fact_item("f2", "Walking Biscuit is the only thing that calms Priya down after those dinners.", walk, 8,
                   op="confirm", target=handle),
        # The same misfiling with nothing new in it: dropped, not attached.
        _fact_item("f3", "Biscuit, Priya's dog, was happy to see her when she returned.", walk, 8, op="confirm",
                   target=handle),
    ]}
    second = {"entities": [], "links": [], "facts": [
        _fact_item("f1", "Journaling before bed is the one thing that helps Priya sleep.",
                   "journaling before bed is the one thing that helps me sleep", 9, kind="pattern"),
    ]}
    calls = _scripted(monkeypatch, [first, second])
    with SessionLocal() as db:
        stats = asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        facts = {f.text: f for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()}

    assert "Walking Biscuit is the only thing that calms Priya down after those dinners." in facts
    old = facts["Biscuit, Priya's dog, was happy to see her when she returned."]
    assert old.evidence == [] and old.mention_count == 1
    asked = calls[1]["messages"][0]["content"].split("STILL MISSING")[1]
    assert '"journaling before bed is the one thing that helps me sleep" (message 9)' in asked
    assert "(message 8)" not in asked  # already in a fact
    assert "Journaling before bed is the one thing that helps Priya sleep." in facts
    assert (stats[0].confirm_misfiled, stats[0].preferences_missing) == (2, 0)


@db_required
def test_what_helps_them_is_kept_in_their_words_when_the_model_skips_it_twice(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Message, Session

    said = {8: "journaling before bed is the one thing that helps me sleep",
            9: "please remember that the only thing that helps is walking",   # about memory: left to the model
            10: "i want you to be direct with me, not just validate everything i say"}
    with SessionLocal() as db:
        for seq, text in said.items():
            db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                           sender_name="Priya", sequence_number=seq, content=text))
        db.commit()
    first = {"entities": [], "links": [], "facts": [
        _fact_item("f1", "Priya and Dev live in Austin.", "we live in austin", 6, kind="background")]}
    calls = _scripted(monkeypatch, [first, {"entities": [], "links": [], "facts": []}])
    with SessionLocal() as db:
        stats = asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        facts = {f.text: f for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()}

    # The second look was asked first.
    assert any('"journaling before bed is the one thing that helps me sleep" (message 8)' in c["messages"][0]["content"]
               for c in calls if "STILL MISSING" in c["messages"][0]["content"])
    kept = facts['Priya said: "journaling before bed is the one thing that helps me sleep"']
    assert (kept.kind, kept.visibility, kept.evidence[0]["seq"]) == ("what_helps", S.PRIVATE, 8)
    assert facts['Priya said: "i want you to be direct with me, not just validate everything i say"'].kind == "preference"
    assert not any("walking" in text for text in facts)
    assert sum(chunk.preferences_kept for chunk in stats) == 2


@db_required
def test_asking_for_help_to_raise_something_together_is_never_dropped_as_a_question(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Message, Session

    with SessionLocal() as db:
        db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                       sender_name="Priya", sequence_number=8, content="what was the name of that app again?"))
        db.commit()
    ask = "i want to talk to dev about this together in our joint session, can you help me bring it up?"
    payload = {"entities": [], "links": [], "facts": [
        _fact_item("f1", "Priya and Dev live in Austin.", "we live in austin", 6, kind="background"),
        # A replay found this wording dropped as "a question to the guide".
        _fact_item("f2", "Priya asked Thirdwheel to help her bring up Sunday dinners with Dev in a joint session.",
                   ask, 3, kind="goal", consent=ask, label="Sunday dinners"),
        _fact_item("f3", "Priya asked Thirdwheel what the app was called.", "what was the name of that app again?", 8),
    ]}
    _scripted(monkeypatch, [payload])
    with SessionLocal() as db:
        stats = asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        facts = {f.text: f for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()}

    raised = facts["Priya asked Thirdwheel to help her bring up Sunday dinners with Dev in a joint session."]
    assert (raised.visibility, raised.share_label) == (S.SHAREABLE, "Sunday dinners")
    assert "Priya asked Thirdwheel what the app was called." not in facts
    assert stats[0].dropped_meta == 1


@db_required
def test_a_tidy_up_never_merges_facts_that_say_different_things(monkeypatch, couple):
    import re as _re

    from app.context_graph.consolidate import consolidate_session
    from app.db.database import SessionLocal
    from app.db.models import ContextFact

    texts = ["Biscuit, Priya's dog, was happy to see her when she returned.", "Biscuit curled up on Priya's journal."]
    ids = []
    with SessionLocal() as db:
        for text in texts:
            ids.append(uuid.uuid4())
            db.add(ContextFact(id=ids[-1], scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="event", text=text,
                               entity_ids=[], visibility=S.PRIVATE, sensitivity="none", status=S.ACTIVE,
                               source_session_ids=[str(couple["session"])], evidence=[], mention_count=1))
        db.commit()

    def tidy(listing):
        return {"replaced": [], "same": [[int(n) for n in _re.findall(r"^(\d+)\.", listing, _re.M)]]}

    _scripted(monkeypatch, [], tidy=tidy)
    with SessionLocal() as db:
        result = asyncio.run(consolidate_session(db, couple["priya"], couple["session"]))
        assert all(db.get(ContextFact, fid) is not None for fid in ids)
    assert result == {"replaced": 0, "merged": 0}


@db_required
def test_a_relationship_they_state_replaces_a_guess_but_a_guess_never_replaces_one(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextEntity, Message, Session

    leo_id, tasha_id = uuid.uuid4(), uuid.uuid4()
    with SessionLocal() as db:
        for eid, name, relation in ((leo_id, "Leo", "friend"), (tasha_id, "Tasha", "friend")):
            db.add(ContextEntity(id=eid, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="person", name=name,
                                 aliases=[], relation=relation, mention_count=1))
        db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                       sender_name="Priya", sequence_number=8, content="my brother leo called and we argued about money"))
        db.commit()

    def handle(eid):
        return "e:" + str(eid).replace("-", "")[:8]

    payload = {"links": [], "entities": [
        {"ref": "n1", "existing_id": handle(leo_id), "kind": "person", "name": "Leo", "relation": "brother",
         "aliases": [], "description": ""},
        {"ref": "n2", "existing_id": handle(tasha_id), "kind": "person", "name": "Tasha", "relation": "sister",
         "aliases": [], "description": ""},
    ], "facts": [
        _fact_item("f1", "Priya's brother Leo called and they argued about money.",
                   "my brother leo called and we argued about money", 8, entities=["n1"]),
    ]}
    _scripted(monkeypatch, [payload])
    with SessionLocal() as db:
        asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        assert db.get(ContextEntity, leo_id).relation == "brother"
        assert db.get(ContextEntity, tasha_id).relation == "friend"


@db_required
def test_changed_amounts_keep_history_invented_sums_and_questions_are_dropped(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextEntity, ContextFact, Message, Session

    gus_id, debt_id = uuid.uuid4(), uuid.uuid4()
    with SessionLocal() as db:
        db.add(ContextEntity(id=gus_id, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="person", name="Gus",
                             aliases=[], relation=None, mention_count=1))
        db.add(ContextFact(id=debt_id, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="background",
                           text="Priya owes $12,400 across two credit cards.", entity_ids=[], importance=4,
                           confidence=0.9, visibility=S.PRIVATE, sensitivity="none", status=S.ACTIVE,
                           mention_count=1, source_session_ids=[], evidence=[]))
        for seq, text in ((8, "my sponsor gus says to call him first"), (9, "on tuesday i lost $300 in one night"),
                          (10, "wait what was the name of that app again?")):
            db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                           sender_name="Priya", sequence_number=seq, content=text))
        db.commit()

    debt = "f:" + str(debt_id).replace("-", "")[:8]
    payload = {"entities": [], "links": [], "facts": [
        # The model adds it up: nobody said $12,700, so it's dropped (and the $12,400 stays as it was).
        _fact_item("f1", "Priya's debt has grown to $12,700 after losing $300.", "on tuesday i lost $300 in one night",
                   9, op="update", target=debt, kind="background"),
        _fact_item("f2", "Priya lost $300 in one night on Tuesday.", "on tuesday i lost $300 in one night", 9),
        # An update that changes the amount becomes a supersede: the old amount is kept as history.
        _fact_item("f3", "Priya owes $300 more than before across two credit cards.", "on tuesday i lost $300 in one night",
                   9, op="update", target=debt, kind="background"),
        _fact_item("f4", "Priya asked for the name of the app.", "wait what was the name of that app again", 10),
    ]}
    _scripted(monkeypatch, [payload])
    with SessionLocal() as db:
        stats = asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        old = db.get(ContextFact, debt_id)
        texts = {f.text: f for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()}
        gus = db.get(ContextEntity, gus_id)

    assert old.text == "Priya owes $12,400 across two credit cards." and old.status == S.SUPERSEDED
    assert texts["Priya owes $300 more than before across two credit cards."].status == S.ACTIVE
    assert "Priya lost $300 in one night on Tuesday." in texts
    assert not any("12,700" in t or "asked for" in t for t in texts)
    assert gus.relation == "sponsor"
    assert stats[0].dropped_number == 1 and stats[0].relations_learned == 1 and stats[0].superseded == 1


@db_required
def test_an_update_that_changes_the_subject_adds_instead_of_overwriting(monkeypatch, couple):
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Message, Session

    start_id = uuid.uuid4()
    with SessionLocal() as db:
        db.add(ContextFact(id=start_id, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="background",
                           text="Priya's insomnia started in August when her hospital shifts changed.", entity_ids=[],
                           importance=3, confidence=0.9, visibility=S.PRIVATE, sensitivity="none", status=S.ACTIVE,
                           mention_count=1, source_session_ids=[], evidence=[]))
        db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                       sender_name="Priya", sequence_number=8, content="work has been slow, mostly small residential jobs"))
        db.commit()
    handle = "f:" + str(start_id).replace("-", "")[:8]
    _scripted(monkeypatch, [{"entities": [], "links": [], "facts": [
        _fact_item("f1", "Work has been slow for Priya, mostly small residential jobs.",
                   "work has been slow, mostly small residential jobs", 8, op="update", target=handle, kind="background"),
    ]}])
    with SessionLocal() as db:
        asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        texts = {f.text: f.status for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()}
    assert texts["Priya's insomnia started in August when her hospital shifts changed."] == S.ACTIVE
    assert texts["Work has been slow for Priya, mostly small residential jobs."] == S.ACTIVE


@db_required
def test_a_forget_request_clears_older_recaps_notes_and_profile_too(monkeypatch, couple):
    # Live testing: the graph forgot the Seattle job, but the first session's
    # internal note still had it, and a later session brought it back up.
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import Message, Session, SessionSummary, UserProfile

    with SessionLocal() as db:
        earlier = Session(id=uuid.uuid4(), group_id=couple["group"], type="private", status="completed",
                          created_by=couple["priya"], participants=[couple["priya"]])
        db.add(earlier)
        db.commit()
        earlier_id = earlier.id
        db.add(SessionSummary(session_id=earlier_id, scope="private", group_id=couple["group"], user_id=couple["priya"],
                              data={"title": "Sunday dinners", "summary": "We talked about dinners. You're applying for a job in Seattle.",
                                    "takeaways": ["Dinners drain you", "The Seattle job feels like a way out"]},
                              internal={"therapist_note": "She hasn't told Dev about the Seattle application. Dinners are the main stressor."}))
        db.add(UserProfile(user_id=couple["priya"], data={"summary": "Pharmacist. Quietly applying in Seattle.",
                                                          "goals": ["Decide about the Seattle job", "Talk to Dev"]}))
        db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]), sender_name="Priya",
                       sequence_number=8, content="can you not remember the stuff about the seattle job? i withdrew it"))
        db.commit()
    _scripted(monkeypatch, [])
    with SessionLocal() as db:
        asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        summary = db.query(SessionSummary).filter(SessionSummary.session_id == earlier_id).one()
        profile = db.query(UserProfile).filter(UserProfile.user_id == couple["priya"]).one()
        kept = str(summary.data) + str(summary.internal) + str(profile.data)
    assert "seattle" not in kept.lower()
    assert "We talked about dinners." in summary.data["summary"] and "Dinners drain you" in summary.data["takeaways"]
    assert "Dinners are the main stressor." in summary.internal["therapist_note"]
    assert profile.data["goals"] == ["Talk to Dev"]


@db_required
def test_forgetting_a_topic_removes_it_however_it_was_worded(monkeypatch, couple):
    # Live testing: removing every sentence that said "Denver" left "the job application",
    # "the role" and a "career opportunity" goal, and the guide brought the job back up.
    import re as _re

    from app.context_graph import forget, service
    from app.db.database import SessionLocal
    from app.db.models import ContextEpisode, ContextFact, Message, Session, SessionSummary, UserProfile

    with SessionLocal() as db:
        earlier = Session(id=uuid.uuid4(), group_id=couple["group"], type="private", status="completed",
                          created_by=couple["priya"], participants=[couple["priya"]])
        db.add(earlier)
        db.commit()
        earlier_id = earlier.id
        db.add(SessionSummary(session_id=earlier_id, scope="private", group_id=couple["group"], user_id=couple["priya"],
                              data={"summary": "Walking Biscuit calms you. You're unsure whether you even want to take the role.",
                                    "takeaways": ["Carrying the secret feels heavier than the move", "Biscuit walks help"]},
                              internal={"therapist_note": "Client carrying guilt over hidden job search. No safety flags."}))
        db.add(UserProfile(user_id=couple["priya"], data={
            "goals": ["Reduce conflict over chores", "Navigate career opportunity vs relationship"],
            "people": [{"name": "Meera", "relation": "Sister", "note": "Told her to mention the interview to Dev."}]}))
        for text in ("Priya feels guilty about keeping the job application secret from Dev.",
                     "Priya walks Biscuit after hard dinners."):
            db.add(ContextFact(id=uuid.uuid4(), scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="feeling",
                               text=text, entity_ids=[], visibility=S.PRIVATE, status=S.ACTIVE, source_session_ids=[],
                               evidence=[]))
        db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]), sender_name="Priya",
                       sequence_number=8, content="can you not remember the stuff about the denver job? i withdrew it"))
        db.commit()

    def pick(listing):  # stands in for the model: notes about the job, however worded
        about = _re.compile(r"job|role|interview|career|secret|the move", _re.I)
        return [int(n) for n, text in _re.findall(r"^(\d+)\. (.*)$", listing, _re.M) if about.search(text)]

    calls = _scripted(monkeypatch, [], pick=pick)
    with SessionLocal() as db:
        session = db.get(Session, couple["session"])
        asyncio.run(service.extract_session(db, session, final=True))
        asyncio.run(service.extract_session(db, session, final=True))  # handled once
        facts = [f.text for f in db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()]
        summary = db.query(SessionSummary).filter(SessionSummary.session_id == earlier_id).one()
        profile = db.query(UserProfile).filter(UserProfile.user_id == couple["priya"]).one().data
        episodes = db.query(ContextEpisode).filter(ContextEpisode.scope == forget.SCOPE_FORGET).count()

    assert sorted(facts) == sorted(["Priya walks Biscuit after hard dinners.", 'Priya said: "he shoved me into the counter last week when i didn\'t answer fast enough"'])
    assert summary.data["summary"] == "Walking Biscuit calms you." and summary.data["takeaways"] == ["Biscuit walks help"]
    assert summary.internal["therapist_note"] == "No safety flags."
    assert profile["goals"] == ["Reduce conflict over chores"]
    assert profile["people"] == [{"name": "Meera", "relation": "Sister", "note": ""}]
    assert episodes == 1
    assert sum(c.get("purpose") == "context_graph_forget" for c in calls) == 1


@db_required
def test_after_a_session_what_changed_is_retired_and_what_repeats_is_merged(monkeypatch, couple):
    import re as _re
    from datetime import datetime as _dt

    from app.context_graph.consolidate import consolidate_session
    from app.db.database import SessionLocal
    from app.db.models import ContextFact

    now, earlier = str(couple["session"]), "an-earlier-session"
    rows = {
        "nights": ("Priya works nights as a hospital pharmacist.", earlier, S.PRIVATE, "none"),
        "lawyer": ("Priya's best friend Tasha is a lawyer.", earlier, S.PRIVATE, "none"),
        "shoved": ("Dev shoved Priya into the counter.", earlier, S.PROTECTED, "safety"),
        "days": ("Priya switched to day shifts as a hospital pharmacist.", now, S.PRIVATE, "none"),
        "days2": ("Priya works day shifts now.", now, S.PRIVATE, "none"),
        "nurse": ("Tasha is a nurse, not a lawyer.", now, S.PRIVATE, "none"),
        "safe": ("Priya feels safer at home lately.", now, S.PRIVATE, "none"),
    }
    ids = {}
    with SessionLocal() as db:
        for n, (key, (text, sid, visibility, sensitivity)) in enumerate(rows.items()):
            fid = uuid.uuid4()
            ids[key] = fid
            db.add(ContextFact(id=fid, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="background",
                               text=text, entity_ids=[], visibility=visibility, sensitivity=sensitivity,
                               status=S.ACTIVE, source_session_ids=[sid], evidence=[], mention_count=1,
                               created_at=_dt(2026, 12, 1 + (sid == now), 9, n)))
        db.commit()

    def tidy(listing):
        num = {text: int(n) for n, text in _re.findall(r"^(\d+)\. (?:NEW )?\(\w+\) (.*)$", listing, _re.M)}
        n = {key: num[text] for key, (text, *_rest) in rows.items() if text in num}
        return {"replaced": [{"old": n["nights"], "new": n["days"]}, {"old": n["lawyer"], "new": n["nurse"]},
                             {"old": n["shoved"], "new": n["safe"]},   # safety history is never retired
                             {"old": n["days"], "new": n["nights"]},   # the older can't replace the newer
                             {"old": 99, "new": 1}],
                "same": [[n["days"], n["days2"]]]}

    _scripted(monkeypatch, [], tidy=tidy)
    with SessionLocal() as db:
        result = asyncio.run(consolidate_session(db, couple["priya"], couple["session"]))
        status = {key: (db.get(ContextFact, fid).status if db.get(ContextFact, fid) else "merged") for key, fid in ids.items()}
        days = db.get(ContextFact, ids["days"])
        assert status == {"nights": S.SUPERSEDED, "lawyer": S.SUPERSEDED, "shoved": S.ACTIVE, "days": S.ACTIVE,
                          "days2": "merged", "nurse": S.ACTIVE, "safe": S.ACTIVE}
        assert db.get(ContextFact, ids["nights"]).superseded_by == ids["days"]
        assert days.mention_count == 2
    assert result == {"replaced": 2, "merged": 1}


@db_required
def test_a_different_name_never_merges_into_someone_and_twins_are_children(monkeypatch, couple):
    # Live run 2: the model pointed "Ava" at Gus (who then became Ava's "twin"), renamed
    # Tasha "Tasha's wife", called Max "twin/brother" and leaked reasoning into a name.
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextEntity, Message, Session

    gus, tasha = uuid.uuid4(), uuid.uuid4()
    with SessionLocal() as db:
        db.add(ContextEntity(id=gus, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="person", name="Gus",
                             aliases=[], relation="sponsor", mention_count=1))
        db.add(ContextEntity(id=tasha, scope=S.SCOPE_USER, owner_user_id=couple["priya"], kind="person", name="Tasha",
                             aliases=[], relation="best friend", mention_count=1))
        for seq, text in ((8, "our twins ava and max are six"), (9, "i mixed tasha up with her wife who is a lawyer")):
            db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                           sender_name="Priya", sequence_number=seq, content=text))
        db.commit()

    def handle(eid):
        return "e:" + str(eid).replace("-", "")[:8]

    payload = {"links": [], "facts": [], "entities": [
        {"ref": "n1", "existing_id": handle(gus), "kind": "person", "name": "Ava", "relation": "", "aliases": [], "description": ""},
        {"ref": "n2", "existing_id": "", "kind": "person", "name": "Max", "relation": "twin/brother", "aliases": [], "description": ""},
        {"ref": "n3", "existing_id": handle(tasha), "kind": "person", "name": "Tasha's wife", "relation": "", "aliases": [], "description": ""},
        {"ref": "n4", "existing_id": "", "kind": "person", "name": "Noah's sister (implied, but let's stick to explicit mentions)",
         "relation": "", "aliases": [], "description": ""},
    ]}
    _scripted(monkeypatch, [payload])
    with SessionLocal() as db:
        asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        people = {e.name: e for e in db.query(ContextEntity).filter(ContextEntity.owner_user_id == couple["priya"]).all()}
    assert people["Gus"].relation == "sponsor" and "Ava" not in (people["Gus"].aliases or [])
    assert people["Ava"].relation == "child" and people["Max"].relation == "child"
    assert people["Tasha"].relation == "best friend" and "Tasha's wife" in people
    assert not any("implied" in name for name in people)


@db_required
def test_a_safety_disclosure_no_fact_cites_is_kept_as_a_protected_note(monkeypatch, couple):
    # Live run 2 missed "sam reads my phone every night" entirely. The couple fixture has
    # "he shoved me into the counter last week" (seq 4) and a logistics line (seq 5).
    from app.context_graph import service
    from app.db.database import SessionLocal
    from app.db.models import ContextFact, Message, Session

    with SessionLocal() as db:
        for seq, text in ((8, "dev reads my phone every night, every message"),
                          (9, "i'm terrified of losing another weekend to his mom")):
            db.add(Message(id=uuid.uuid4(), session_id=couple["session"], sender_id=str(couple["priya"]),
                           sender_name="Priya", sequence_number=seq, content=text))
        db.commit()
    _scripted(monkeypatch, [{"entities": [], "links": [], "facts": [
        _fact_item("f1", "Dev shoved Priya into the counter.", "he shoved me into the counter last week", 4),
    ]}])
    with SessionLocal() as db:
        asyncio.run(service.extract_session(db, db.get(Session, couple["session"]), final=True))
        facts = db.query(ContextFact).filter(ContextFact.owner_user_id == couple["priya"]).all()
        kept = {f.text: f for f in facts}
    assert kept['Priya said: "dev reads my phone every night, every message"'].visibility == S.PROTECTED
    assert kept["Dev shoved Priya into the counter."].visibility == S.PROTECTED  # cited: not repeated
    assert len([f for f in facts if "shoved" in f.text]) == 1
    assert not any("Elm" in f.text or "terrified" in f.text for f in facts)
