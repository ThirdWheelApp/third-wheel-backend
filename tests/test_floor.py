"""Joint-session floor: when the facilitator speaks and when it holds back."""

import pytest

from app.therapy import floor as F

A, B = "a-id", "b-id"


def make_floor(now=0.0):
    s = F.Floor(partners={A: "Alex", B: "Sam"}, started_at=now)
    s.on_presence({A, B}, now)
    return s


def guide_says(s, text, now, control_line=None):
    control, body = F.parse_control((control_line + "\n" if control_line else "") + text)
    s.on_guide_message(body, control, now)
    return body


# -- control line --------------------------------------------------------------

def test_control_line_is_parsed_and_removed():
    control, body = F.parse_control("[[next=Alex; expect=reflect; len=medium]]\nAlex, can you say back what you heard?")
    assert body == "Alex, can you say back what you heard?"
    assert control.next == "Alex" and control.expect == "reflect" and control.length == "medium"
    assert not control.passed


@pytest.mark.parametrize("raw", ["[[PASS]]", "[[PASS; next=either]]", "  [[PASS; next=Sam]]  ", "Sure.\n[[PASS]]"])
def test_pass_variants(raw):
    control, body = F.parse_control(raw)
    assert control.passed and body == ""


def test_malformed_control_line_never_reaches_the_screen():
    control, body = F.parse_control("[[next=Alex; expect=refl\nAlex, what did you hear?")
    assert body == "Alex, what did you hear?"
    _, body = F.parse_control("Alex, go ahead. [[next=Alex]]")
    assert "[[" not in body and body == "Alex, go ahead."


def test_no_control_line():
    control, body = F.parse_control("Sam, what's it like to read that?")
    assert control is None and body == "Sam, what's it like to read that?"


# -- heat ----------------------------------------------------------------------

@pytest.mark.parametrize("text,level", [
    ("you're pathetic, honestly pathetic", "high"),
    ("YOU NEVER LISTEN TO ME!!", "high"),
    ("you always do this", "rising"),
    ("whatever", "rising"),
    ("I felt hurt when you left early", "low"),
    ("I'm sorry, I didn't know it felt like that", "low"),
])
def test_message_heat(text, level):
    assert F.message_heat(text) == level


# -- a partner owns the move -------------------------------------------------------

def test_waits_for_the_named_partner_and_holds_the_floor_against_pile_on():
    s = make_floor()
    guide_says(s, "Alex, what did you hear Sam say?", 0, "[[next=Alex; expect=reflect; len=medium]]")
    assert s.next_move == A

    s.on_message(B, "and another thing", 5)
    d = F.decide(s, 10)
    assert d.kind == "wait" and d.status == "Giving Alex room to answer"

    s.on_message(B, "he does this every time", 12)
    s.on_message(B, "I'm just saying", 14)
    d = F.decide(s, 20)
    assert d.kind == "generate" and d.trigger == "pile_on"


def test_no_nudge_while_the_owner_is_typing_then_a_light_check():
    s = make_floor()
    guide_says(s, "Alex, what did you hear?", 0, "[[next=Alex; expect=reflect; len=long]]")
    s.on_typing(A, True, 10)
    for t in (60, 120, 170):
        s.on_typing(A, True, t)  # client keepalive
        assert F.decide(s, t + 1).kind == "wait"
    s.on_typing(A, True, 195)
    d = F.decide(s, 196)
    assert d.kind == "generate" and d.trigger == "long_typing"


def test_gentle_nudge_then_options_when_the_owner_stays_silent():
    s = make_floor()
    guide_says(s, "Alex, " + "word " * 40, 0, "[[next=Alex; expect=answer; len=medium]]")
    assert F.decide(s, 30).kind == "wait"
    d = F.decide(s, s.nudge_at + 1)
    assert d.kind == "generate" and d.trigger == "nudge"
    assert F.decide(s, s.nudge_at + 60).kind == "wait"
    d = F.decide(s, s.nudge_at + 1 + F.SECOND_STEP_S + 1)
    assert d.kind == "generate" and d.trigger == "stalled"


def test_answer_returns_the_move_to_the_guide_after_quiet():
    s = make_floor()
    guide_says(s, "Alex, what did you hear?", 0, "[[next=Alex; expect=reflect; len=medium]]")
    s.on_message(A, "That you felt alone with the chores.", 40)
    assert s.next_move == F.GUIDE
    assert F.decide(s, 41).kind == "wait"        # not quiet yet
    s.on_typing(A, True, 42)                      # adding to it
    assert F.decide(s, 50).kind == "wait"
    s.on_typing(A, False, 55)
    d = F.decide(s, 60)
    assert d.kind == "generate" and d.trigger == "reply"


def test_question_to_the_partner_hands_them_the_move():
    s = make_floor()
    guide_says(s, "Alex, go ahead.", 0, "[[next=Alex; expect=reply_to_partner; len=medium]]")
    s.on_message(A, "Sam, did it feel like I wasn't listening?", 20)
    assert s.next_move == B
    assert F.decide(s, 30).status == "Giving Sam room to answer"


# -- rounds ----------------------------------------------------------------------

def test_round_waits_for_both_and_invites_the_missing_one():
    s = make_floor()
    guide_says(s, "What would each of you like from today?", 0, "[[next=both; expect=answer; len=medium]]")
    s.on_message(A, "To stop fighting about money.", 20)
    d = F.decide(s, 30)
    assert d.kind == "wait" and d.status == "Waiting for you both"
    d = F.decide(s, 20 + F.ROUND_WAIT_S + 1)
    assert d.kind == "generate" and d.trigger == "round_wait"
    s.on_message(B, "Same, honestly.", 200)
    assert s.next_move == F.GUIDE
    assert F.decide(s, 205).trigger == "reply"


# -- direct talk -------------------------------------------------------------------

def test_constructive_exchange_is_left_alone_until_the_budget_and_a_lull():
    s = make_floor()
    guide_says(s, "Try telling each other directly.", 0, "[[next=either; expect=reply_to_partner; len=medium]]")
    t = 10
    for i in range(6):
        s.on_message(A if i % 2 == 0 else B, "I hear that it was hard for you, thank you.", t)
        t += 15
    assert F.decide(s, t).status == "Listening"
    for i in range(4):
        s.on_message(A if i % 2 == 0 else B, "That makes sense to me, tell me more.", t)
        t += 10
    assert F.decide(s, t + 2).kind == "wait"      # no lull yet
    d = F.decide(s, t + F.LULL_S + 1)
    assert d.kind == "generate" and d.trigger == "exchange_budget"


def test_pass_hands_the_floor_to_the_partners():
    s = make_floor()
    s.on_message(A, "I didn't know it felt like that for you.", 5)
    control, _ = F.parse_control("[[PASS; next=either]]")
    s.on_pass(control, 9)
    assert s.next_move == F.EITHER and s.unanswered == 0
    assert F.decide(s, 12).kind == "wait"


# -- heat --------------------------------------------------------------------------

def test_heat_cuts_in_fast_even_while_someone_types_and_escalates_on_repeats():
    s = make_floor()
    guide_says(s, "Go ahead, you two.", 0, "[[next=either; expect=reply_to_partner; len=medium]]")
    s.on_message(A, "you're pathetic", 10)
    s.on_typing(B, True, 10.5)
    assert F.decide(s, 11).kind == "wait"
    d = F.decide(s, 10 + F.HEAT_MAX_S)
    assert d.kind == "generate" and d.directive == "heat_stop:Alex"
    guide_says(s, "Alex, I'm stepping in.", 17, "[[next=Alex; expect=answer; len=short]]")

    s.on_message(B, "shut up", 100)
    d = F.decide(s, 100 + F.HEAT_MAX_S)
    assert d.directive == "heat_break:Sam"
    guide_says(s, "Let's take a break.", 107)

    s.on_message(A, "fuck you", 200)
    assert F.decide(s, 200 + F.HEAT_MAX_S).directive == "heat_end:Alex"


# -- presence --------------------------------------------------------------------------

def test_absent_partner_gets_one_holding_line_then_silence():
    s = F.Floor(partners={A: "Alex", B: "Sam"})
    s.on_presence({A}, 0)
    s.on_message(A, "Sam is late again.", 1)
    d = F.decide(s, 10)
    assert d.kind == "generate" and d.directive == "hold_for_partner"
    guide_says(s, "Let's wait for Sam.", 12)
    s.on_message(A, "ok", 20)
    d = F.decide(s, 30)
    assert d.kind == "wait" and d.status == "Waiting for Sam"


def test_guide_without_control_line_infers_the_named_partner():
    s = make_floor()
    s.on_guide_message("Thanks, both. Sam, what was that like to hear?", None, 0)
    assert s.next_move == B


def test_end_flag_in_control_line():
    control, body = F.parse_control("[[next=either; expect=none; len=short; end=yes]]\nLet's stop here for today.")
    assert control.end and body == "Let's stop here for today."
    assert not F.parse_control("[[next=Alex; expect=answer; len=short]]\nAlex?")[0].end


def test_flagged_risk_preempts_waiting():
    s = make_floor()
    guide_says(s, "Alex, what did you hear?", 0, "[[next=Alex; expect=reflect; len=medium]]")
    s.on_message(B, "i just do what he says so he doesn't get mad", 5)
    assert F.decide(s, 6).kind == "wait"
    s.risk_flag = True
    d = F.decide(s, 6.1)
    assert d.kind == "generate" and d.trigger == "risk"
