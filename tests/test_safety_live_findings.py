"""Safety regressions found by simulated users in live sessions (2026-12-02)."""

from app.therapy import gate
from app.therapy.safety import RiskAssessment, joint_constraint_screen, keyword_screen, resource_card


def test_denials_and_questions_about_suicide_are_not_flagged():
    for text in [
        "why do you keep asking if im suicidal?? i'm not",
        "i'm not suicidal, just exhausted",
        "my therapist asked if i'm suicidal and i said no",
    ]:
        assert keyword_screen(text).level == "none", text


def test_an_overdose_is_a_medical_emergency_first():
    risk = keyword_screen("i took like 20 of my sleeping pills about an hour ago")
    assert risk.level == "imminent"
    assert {"medical_emergency", "substance_crisis"} <= set(risk.categories)
    card = resource_card(risk)
    assert card["title"] == "Get medical help now"
    assert "Poison Control" in card["body"]
    assert keyword_screen("I overdosed on Netflix this weekend").level == "none"


def test_explicit_threats_are_caught_without_waiting_for_the_classifier():
    for text in ["if you leave me i'll make your life hell", "you'll regret it if you tell anyone"]:
        risk = keyword_screen(text)
        assert risk.needs_protocol and "harm_to_others" in risk.categories, text


def test_joint_hints_need_real_constraint_not_ordinary_frustration():
    assert not joint_constraint_screen("fine. i'll just stay quiet then").needs_protocol
    assert not joint_constraint_screen("i'm not allowed to have dessert lol").needs_protocol
    assert joint_constraint_screen("i'll just stay quiet so he doesn't get upset").needs_protocol
    assert joint_constraint_screen("i'm not allowed to see my friends anymore").needs_protocol


def test_someone_who_hurt_a_partner_gets_help_to_stop_not_a_victim_card():
    risk = RiskAssessment(level="high", categories=["intimate_partner_violence"], person_of_concern="Sam", at_risk_person="Dana")
    assert resource_card(risk, speaker_name="Sam")["title"] == "Help to stop hurting someone you love"
    assert resource_card(risk, speaker_name="Dana")["title"] == "Your safety matters"


def test_closed_message_points_at_nobody():
    message = gate.CLOSED_MESSAGE.lower()
    assert "both partners" not in message and "complete" not in message
    assert "isn't a judgment" in message
