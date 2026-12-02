"""
Regression tests for problems found by live testing of joint sessions
(simulated couples on the self-hosted model): the floor going idle after the
guide spoke, a late partner never getting the introduction, nudges that came
back empty, insults typed without apostrophes, holds after a question to one
named partner, duplicate task proposals and shared memory being overwritten.
"""

import asyncio
import time
import uuid

import pytest

from app.therapy import floor as floor_mod
from tests.test_runtime import ConnectedRecorder, _drain, _wait_for, db_required

JORDAN, CASEY = "jordan-id", "casey-id"


def _floor(present=(JORDAN, CASEY)):
    fl = floor_mod.Floor(partners={JORDAN: "Jordan", CASEY: "Casey"}, started_at=0.0)
    fl.on_presence(set(present), 0.0)
    return fl


# ---------------------------------------------------------------------------
# Floor heuristics (no database)
# ---------------------------------------------------------------------------

@pytest.mark.parametrize("text", [
    "youre being such a child about this",
    "youre such a child",
    "youre so selfish",
    "youre being childish",
    "you’re such a child",          # iPhone smart punctuation
    "ur so lazy",
    "stop acting like a child",
    "it was MY bonus casey. i work 60 hours a week and i cant buy one thing without a trial? youre being such a child about this",
])
def test_insults_typed_on_a_phone_count_as_heat(text):
    assert floor_mod.message_heat(text) == "high"


@pytest.mark.parametrize("text", ["you're right", "you're such a good dad", "you're so tired lately", "you are not wrong"])
def test_ordinary_you_are_sentences_are_not_heat(text):
    assert floor_mod.message_heat(text) == "low"


def test_an_insult_with_a_question_does_not_hand_the_turn_to_the_person_insulted():
    fl = _floor()
    fl.on_guide_message("Jordan, what was that purchase about for you?",
                        floor_mod.parse_control("[[next=Jordan; expect=answer; len=medium]]")[0], 0.0)
    assert fl.next_move == JORDAN
    fl.on_message(JORDAN, "i cant buy one thing without a trial? youre being such a child about this", 10.0)
    assert fl.next_move == floor_mod.GUIDE
    decision = floor_mod.decide(fl, 10.0 + floor_mod.HEAT_MAX_S)
    assert decision.kind == "generate" and decision.trigger == "heat"
    assert decision.directive == "heat_stop:Jordan"


def test_a_question_to_one_named_partner_goes_to_them_even_if_the_control_line_says_both():
    fl = _floor()
    fl.on_guide_message("Casey, what's one thing you appreciate about how Jordan handled that?",
                        floor_mod.parse_control("[[next=both; expect=answer; len=short]]")[0], 0.0)
    assert fl.next_move == CASEY
    fl.on_message(CASEY, "that he set up the autoship without me asking", 20.0)
    # Casey answered: the guide comes back (to ask Jordan) instead of a 2-minute round wait.
    assert fl.next_move == floor_mod.GUIDE
    assert floor_mod.decide(fl, 20.0 + floor_mod.QUIET_S + 0.1).kind == "generate"


def test_both_answering_the_guides_question_gets_a_reply_instead_of_a_long_listen():
    fl = _floor()
    fl.on_guide_message("Would you both be up for trying that for a month?",
                        floor_mod.parse_control("[[next=either; expect=answer; len=short]]")[0], 0.0)
    fl.on_message(JORDAN, "yes", 5.0)
    assert floor_mod.decide(fl, 5.0 + floor_mod.QUIET_S + 0.1).kind == "wait"
    fl.on_message(CASEY, "yeah ok", 8.0)
    decision = floor_mod.decide(fl, 8.0 + floor_mod.QUIET_S + 0.1)
    assert decision.kind == "generate" and decision.trigger == "reply"


def test_a_clarifying_question_right_after_the_guide_is_answered():
    fl = _floor()
    fl.on_guide_message("One sentence.", floor_mod.parse_control("[[next=Casey; expect=answer; len=short]]")[0], 0.0)
    fl.on_message(CASEY, "what does one sentence mean?", 5.0)
    assert fl.addressed_guide
    decision = floor_mod.decide(fl, 5.0 + floor_mod.QUIET_S + 0.1)
    assert decision.kind == "generate"


def test_asking_the_guide_to_rule_on_the_partner_counts_as_addressing_it():
    assert floor_mod.addresses_guide("can you tell her shes being unreasonable here?")
    assert floor_mod.addresses_guide("who's right here")
    assert not floor_mod.addresses_guide("can you tell me why you did that")


def test_round_wait_is_short_enough_not_to_stall_closings():
    assert floor_mod.ROUND_WAIT_S <= 75.0


# ---------------------------------------------------------------------------
# Fixed text and fallbacks (no database)
# ---------------------------------------------------------------------------

def test_absent_partner_message_is_fixed_text_and_never_claims_presence():
    from app.therapy import runtime

    fl = _floor(present=(JORDAN,))
    start = runtime.fixed_directive_text("hold_for_partner", fl)
    control, text = floor_mod.parse_control(start)
    assert text.startswith("Hi Jordan. Casey isn't here yet")
    fl.guide_spoke_at = 100.0
    _, mid = floor_mod.parse_control(runtime.fixed_directive_text("hold_for_partner", fl))
    assert mid.startswith("Casey isn't connected right now")
    assert "still here" not in mid
    assert runtime.fixed_directive_text("gentle_nudge:Casey", fl) is None


@pytest.mark.parametrize("directive,starts,target", [
    ("gentle_nudge:Casey", "Casey, no rush.", "Casey"),
    ("invite_by_name:Jordan", "Jordan, whenever you're ready", "Jordan"),
    ("light_check:Casey", "Casey, take all the time", "Casey"),
    ("hold_the_floor:Jordan->Casey", "Jordan, I've got what you said. I'm giving Casey room", "Casey"),
    ("offer_options:Casey", "Casey and Jordan, we can switch", "both"),
    ("welcome_joined:Casey", "Hi Casey, welcome. Jordan is here too.", "both"),
])
def test_directive_fallbacks_are_plain_and_address_the_right_person(directive, starts, target):
    from app.therapy import runtime

    text, control = runtime.directive_fallback(directive, _floor())
    assert text.startswith(starts)
    assert control.next == target
    assert runtime.directive_fallback("heat_end", _floor()) is None


def test_duplicate_task_titles_are_recognised():
    from app.therapy.runtime import _similar_title

    assert _similar_title("Monthly $150 Personal Allowance", "$150 monthly fun money per person trial")
    assert _similar_title("Discuss purchases over $200 before buying", "Talk before purchases over $200")
    assert not _similar_title("Weekly date night", "Discuss purchases over $200")
    assert not _similar_title("Walk after dinner", "Phone-free dinner")


def test_shared_memory_accumulates_agreements_and_patterns():
    from app.therapy.summaries import _merge_relationship

    previous = {
        "summary": "old",
        "agreements": ["Jordan owns Biscuit's meds and vet visits"],
        "patterns": ["A hurtful word, then a repair"],
        "open_threads": ["The bike"],
    }
    new = {"summary": "new", "agreements": ["$150 fun money each per month"], "patterns": [], "open_threads": ["Revisit the $200 rule"]}
    merged = _merge_relationship(previous, new)
    assert merged["summary"] == "new"
    assert merged["agreements"] == ["$150 fun money each per month", "Jordan owns Biscuit's meds and vet visits"]
    assert merged["patterns"] == ["A hurtful word, then a repair"]
    assert merged["open_threads"] == ["Revisit the $200 rule"]


# ---------------------------------------------------------------------------
# Runtime wiring (database)
# ---------------------------------------------------------------------------

def _couple(db, *, opener=True):
    from app.db.models import Group, Message, Session, User, UserProfile

    erin = User(id=uuid.uuid4(), email=f"erin-{uuid.uuid4().hex[:6]}@example.com", name="Erin")
    matt = User(id=uuid.uuid4(), email=f"matt-{uuid.uuid4().hex[:6]}@example.com", name="Matt")
    db.add_all([erin, matt])
    db.commit()
    group = Group(id=uuid.uuid4(), partner1_id=erin.id, partner2_id=matt.id, status="active")
    db.add(group)
    for person in (erin, matt):
        db.add(UserProfile(user_id=person.id, data={"intake": {"safety_screen": "no", "completed_at": "2026-12-01"}}))
    session = Session(id=uuid.uuid4(), group_id=group.id, type="joint", status="active",
                      created_by=erin.id, participants=[erin.id, matt.id])
    db.add(session)
    db.commit()
    if opener:
        db.add(Message(id=uuid.uuid4(), session_id=session.id, sender_id="therapist", sender_name="Thirdwheel",
                       content="Hi Erin and Matt. What does each of you hope for today?", sequence_number=1,
                       message_metadata={"kind": "opener"}))
        db.commit()
    return str(erin.id), str(matt.id), str(session.id)


def _recording_complete(text, calls):
    from app.llm import LLMResult

    async def fake(**kwargs):
        calls.append(kwargs)
        return LLMResult(text=text, model="fake", purpose=kwargs.get("purpose", ""), latency_ms=1, stop_reason="end_turn")

    return fake


def _system_text(kwargs):
    system = kwargs.get("system")
    if isinstance(system, list):
        return "\n".join(block.get("text", "") for block in system)
    return str(system or "")


@db_required
def test_the_floor_rearms_after_the_guide_hands_the_move_to_a_partner(monkeypatch):
    from app.config.settings import settings
    from app.db.database import Base, SessionLocal, engine
    from app.therapy import runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin_id, matt_id, session_id = _couple(db)
        recorder = ConnectedRecorder({erin_id, matt_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        calls = []
        monkeypatch.setattr(runtime, "complete_text", _recording_complete(
            "[[next=Matt; expect=reflect; len=medium]]\nMatt, what did you hear Erin say?", calls))
        monkeypatch.setattr(settings, "SAFETY_CLASSIFIER_ENABLED", False)
        monkeypatch.setattr(floor_mod, "QUIET_S", 0.05)
        runtime._runtimes.clear()
        runtime._recent_messages.clear()

        async def scenario():
            await runtime.handle_connect(session_id, erin_id)
            rt = runtime.get_runtime(session_id)
            await runtime.handle_user_message(session_id, erin_id, {"content": "I feel alone with the chores.", "clientMessageId": "e1"}, object())
            assert await _wait_for(lambda: any(
                m.get("type") == "message" and m.get("senderId") == "therapist" for _, m in recorder.events), timeout=5)
            # With nobody typing or writing, the floor must still look again by itself.
            assert await _wait_for(lambda: rt.floor_timer is not None and not rt.floor_timer.done(), timeout=3)
            await _drain(rt)
            rt.stop_floor()
            return rt

        rt = asyncio.run(scenario())
        reply_at = next(i for i, (_, m) in enumerate(recorder.events)
                        if m.get("type") == "message" and m.get("senderId") == "therapist")
        after = [m.get("status") for _, m in recorder.events[reply_at:] if m.get("type") == "floorStatus"]
        assert "Giving Matt room to answer" in after
        assert rt.floor.next_move == matt_id
    finally:
        Base.metadata.drop_all(bind=engine)


@db_required
def test_a_partner_who_arrives_second_gets_the_introduction(monkeypatch):
    from app.config.settings import settings
    from app.db.database import Base, SessionLocal, engine
    from app.db.models import Message
    from app.therapy import runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin_id, matt_id, session_id = _couple(db, opener=False)
        recorder = ConnectedRecorder({erin_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        calls = []
        monkeypatch.setattr(runtime, "complete_text", _recording_complete(
            "[[next=both; expect=answer; len=medium]]\nHi Matt, welcome. Erin is here too. I'm Thirdwheel, an AI guide: "
            "one topic at a time, I won't decide who's right, either of you can pause, and what you each tell me "
            "one-on-one stays there. What does each of you hope for today?", calls))
        monkeypatch.setattr(settings, "SAFETY_CLASSIFIER_ENABLED", False)
        monkeypatch.setattr(floor_mod, "QUIET_S", 0.05)
        runtime._runtimes.clear()
        runtime._recent_messages.clear()

        async def scenario():
            await runtime.handle_connect(session_id, erin_id)
            rt = runtime.get_runtime(session_id)
            await runtime.handle_user_message(session_id, erin_id, {"content": "hey. matt's finishing up a work call", "clientMessageId": "e1"}, object())
            assert await _wait_for(lambda: any(
                m.get("type") == "message" and m.get("senderId") == "therapist" for _, m in recorder.events), timeout=5)
            await _drain(rt)
            assert calls == []          # the "I'll wait" message is fixed text, not generated
            recorder.connected.add(matt_id)
            await runtime.handle_connect(session_id, matt_id)
            assert await _wait_for(lambda: len(calls) == 1, timeout=5)
            assert await _wait_for(lambda: len([m for _, m in recorder.events
                                                if m.get("type") == "message" and m.get("senderId") == "therapist"]) == 2, timeout=5)
            await _drain(rt)
            rt.stop_floor()
            # Reconnecting later doesn't repeat it.
            await runtime.handle_connect(session_id, erin_id)
            await asyncio.sleep(0.2)
            await _drain(rt)
            rt.stop_floor()

        asyncio.run(scenario())
        assert len(calls) == 1
        assert "Matt has just joined" in _system_text(calls[0])
        with SessionLocal() as db:
            rows = (db.query(Message).filter(Message.session_id == uuid.UUID(session_id), Message.sender_id == "therapist")
                    .order_by(Message.sequence_number).all())
        assert [(r.message_metadata or {}).get("kind") for r in rows] == ["hold", "opener"]
        assert rows[0].content.startswith("Hi Erin. Matt isn't here yet")
        assert rows[1].content.startswith("Hi Matt, welcome.")
    finally:
        Base.metadata.drop_all(bind=engine)


@db_required
def test_a_nudge_that_comes_back_cryptic_is_replaced_with_a_plain_line(monkeypatch):
    from app.config.settings import settings
    from app.db.database import Base, SessionLocal, engine
    from app.therapy import runtime

    Base.metadata.drop_all(bind=engine)
    Base.metadata.create_all(bind=engine)
    try:
        with SessionLocal() as db:
            erin_id, matt_id, session_id = _couple(db)
        recorder = ConnectedRecorder({erin_id, matt_id})
        monkeypatch.setattr(runtime, "manager", recorder)
        calls = []
        monkeypatch.setattr(runtime, "complete_text", _recording_complete(
            "[[next=Matt; expect=answer; len=short]]\nOne sentence.", calls))
        monkeypatch.setattr(settings, "SAFETY_CLASSIFIER_ENABLED", False)
        monkeypatch.setattr(floor_mod, "QUIET_S", 0.05)
        runtime._runtimes.clear()
        runtime._recent_messages.clear()

        async def scenario():
            await runtime.handle_connect(session_id, erin_id)
            rt = runtime.get_runtime(session_id)
            long_ago = time.monotonic() - 500
            rt.floor.on_guide_message("Matt, what did you hear Erin say?",
                                      floor_mod.parse_control("[[next=Matt; expect=reflect; len=medium]]")[0], long_ago)
            rt.evaluate_floor()
            assert await _wait_for(lambda: any(
                m.get("type") == "message" and m.get("senderId") == "therapist" for _, m in recorder.events), timeout=5)
            await _drain(rt)
            rt.stop_floor()

        asyncio.run(scenario())
        reply = next(m for _, m in recorder.events if m.get("type") == "message" and m.get("senderId") == "therapist")
        assert reply["content"].startswith("Matt, no rush.")
    finally:
        Base.metadata.drop_all(bind=engine)


def test_session_state_flags_when_the_guide_keeps_talking_to_one_partner():
    from app.therapy import engine

    fl = _floor()
    for i, text in enumerate([
        "Tom, Leah says she isn't seeing anyone. What did you mean by gone?",
        "Tom, what have you noticed lately?",
        "Tom, what is one small thing you wish she could offer?",
    ]):
        fl.partners = {JORDAN: "Tom", CASEY: "Leah"}
        fl.on_guide_message(text, floor_mod.parse_control("[[next=Tom; expect=answer; len=short]]")[0], float(i))
    state = engine.render_session_state(fl, 10.0, trigger="reply")
    assert "balance: your last 3 messages all opened with Tom; turn to Leah next" in state
    fl.on_guide_message("Leah, what would you like Tom to understand?", None, 11.0)
    assert "balance:" not in engine.render_session_state(fl, 12.0, trigger="reply")
