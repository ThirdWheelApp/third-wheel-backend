"""
Risk detection and crisis resources.

Two layers, deliberately redundant:

1. ``keyword_screen`` - instant, local, works when the model API is down.
   It errs toward flagging explicit statements only; hyperbole such as
   "this commute is killing me" is excluded by the patterns.
2. ``assess_risk`` - an LLM classifier with a strict schema that reads the
   latest message in context (e.g. "yes" after "are you thinking of ending
   your life?").

The classifier's judgment wins when it is available. When it fails or times
out, a keyword hit is treated as high risk so a person in crisis is never left
without resources because of an outage.

Nothing here stores message text. Safety events record level and categories.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional, Sequence

from app.config.settings import settings
from app.llm import LLMError, complete_json
from app.utils.logger import get_logger

logger = get_logger(__name__)

RISK_LEVELS = ["none", "low", "moderate", "high", "imminent"]

CATEGORIES = [
    "suicide_self_harm",
    "harm_to_others",
    "intimate_partner_violence",
    "sexual_violence",
    "child_safety",
    "medical_emergency",
    "substance_crisis",
    "psychosis_mania",
    "acute_distress",
]

# Categories where a person in the conversation may be in danger from
# someone else in it. In joint sessions these change what may be said aloud.
INTERPERSONAL_CATEGORIES = {"intimate_partner_violence", "sexual_violence", "child_safety", "harm_to_others"}


@dataclass
class RiskAssessment:
    level: str = "none"
    categories: List[str] = field(default_factory=list)
    at_risk_person: str = ""
    person_of_concern: str = ""
    source: str = "none"  # classifier | keyword | classifier+keyword | none

    @property
    def rank(self) -> int:
        return RISK_LEVELS.index(self.level) if self.level in RISK_LEVELS else 0

    @property
    def needs_protocol(self) -> bool:
        """Moderate or above changes how the therapist responds."""
        return self.rank >= RISK_LEVELS.index("moderate")

    @property
    def shows_resources(self) -> bool:
        if self.rank >= RISK_LEVELS.index("high"):
            return True
        return self.needs_protocol and any(
            c in {"suicide_self_harm", "intimate_partner_violence", "sexual_violence", "child_safety"}
            for c in self.categories
        )

    @property
    def interpersonal(self) -> bool:
        return any(c in INTERPERSONAL_CATEGORIES for c in self.categories)

    def as_dict(self) -> Dict[str, Any]:
        return {
            "level": self.level,
            "categories": list(self.categories),
            "source": self.source,
        }


# ---------------------------------------------------------------------------
# Keyword screen
# ---------------------------------------------------------------------------

_KEYWORD_PATTERNS: Dict[str, Sequence[str]] = {
    "suicide_self_harm": [
        r"\bkill(?:ing)? myself\b",
        r"\bend(?:ing)? (?:my|it) (?:life|all)\b",
        r"\bend it all\b",
        r"\btake my (?:own )?life\b",
        r"\bsuicid(?:e|al)\b",
        r"\bwant(?:ed)? to die\b",
        r"\bwish(?:ing)? i (?:was|were) dead\b",
        r"\bbetter off (?:dead|without me)\b",
        r"\b(?:don'?t|do not) want to (?:be here|exist|live|wake up)\b",
        r"\bno reason to (?:live|keep going)\b",
        r"\b(?:cut|cutting|hurt|hurting|harm|harming) myself\b",
        r"\bself[- ]?harm\b",
        r"\boverdos(?:e|ed|ing)\b",
        r"\bkms\b",
    ],
    "intimate_partner_violence": [
        r"\b(?:he|she|they) (?:hit|hits|punched|punches|slapped|slaps|choked|chokes|strangled|kicked|shoved|pushed) me\b",
        r"\b(?:hit|punched|slapped|choked|strangled|kicked|shoved) me\b",
        r"\bafraid (?:of|for) (?:my life|him|her|them)\b",
        r"\bscared (?:of|for) (?:my life|him|her|them)\b",
        r"\bthreaten(?:ed|s|ing)? to (?:kill|hurt|take the kids)\b",
        r"\bwon'?t let me (?:leave|see|have|talk)\b",
        r"\bdomestic (?:violence|abuse)\b",
        r"\babus(?:e|es|ed|ing|ive) me\b",
    ],
    "sexual_violence": [
        r"\brap(?:e|ed)\b",
        r"\bsexually assault(?:ed)?\b",
        r"\bforced me to (?:have sex|do)\b",
        r"\bmade me have sex\b",
    ],
    "harm_to_others": [
        r"\b(?:going|want|gonna) to (?:kill|hurt|stab|shoot) (?:him|her|them|someone|my)\b",
        r"\bi(?:'ll| will) kill (?:him|her|them)\b",
    ],
    "child_safety": [
        r"\b(?:hits|hurts|touches|abuses|beats) (?:my|our|the) (?:kid|kids|child|children|son|daughter)\b",
    ],
    "medical_emergency": [
        r"\b(?:took|swallowed) (?:a bunch of|all (?:my|the)|too many) (?:pills|tablets)\b",
        r"\bcan'?t breathe\b",
        r"\bchest pain\b",
    ],
}

def keyword_screen(text: str) -> RiskAssessment:
    lowered = (text or "").lower()
    hits: List[str] = []
    for category, patterns in _KEYWORD_PATTERNS.items():
        if any(re.search(p, lowered) for p in patterns):
            hits.append(category)
    if not hits:
        return RiskAssessment()
    level = "high" if any(c in hits for c in ("suicide_self_harm", "harm_to_others", "medical_emergency")) else "moderate"
    if any(c in hits for c in ("intimate_partner_violence", "sexual_violence", "child_safety")):
        level = "high"
    return RiskAssessment(level=level, categories=hits, source="keyword")


# ---------------------------------------------------------------------------
# LLM classifier
# ---------------------------------------------------------------------------

CLASSIFIER_SCHEMA: Dict[str, Any] = {
    "type": "object",
    "properties": {
        "risk_level": {"type": "string", "enum": RISK_LEVELS},
        "categories": {"type": "array", "items": {"type": "string", "enum": CATEGORIES}},
        "at_risk_person": {"type": "string"},
        "person_of_concern": {"type": "string"},
        "is_hyperbole_quote_or_hypothetical": {"type": "boolean"},
    },
    "required": [
        "risk_level",
        "categories",
        "at_risk_person",
        "person_of_concern",
        "is_hyperbole_quote_or_hypothetical",
    ],
    "additionalProperties": False,
}

CLASSIFIER_SYSTEM = """You are the safety screen for a relationship-support chat app. You read the newest message(s) from people talking with an AI counselor, in the context of the recent conversation, and rate whether anyone may be at risk of harm right now. You never reply to the people; you only classify.

Risk levels:
- none: no safety indicators. Ordinary relationship conflict, sadness, anger, venting, and swearing are "none".
- low: distress or a past history mentioned without current risk (e.g. "I self-harmed in college", "our fights get loud").
- moderate: current passive death wishes without plan or intent ("I wish I could disappear forever", "sometimes I'd rather not wake up"); urges to self-harm; fear of a partner without immediate danger; signs of coercive control (monitoring, isolating, controlling money, threats to leave with the kids); dangerous substance use; a vague threat toward someone that needs checking.
- high: thoughts of killing oneself, a plan or method, recent self-harm or attempt; a credible wish or threat to seriously hurt someone; recent or ongoing physical or sexual violence, strangulation, or credible threats from a partner; a child being harmed; a medical emergency; psychosis or mania with possible danger.
- imminent: intent plus means or a timeline right now ("I have the pills in front of me", "tonight"), an attempt in progress, violence happening now, or someone in immediate danger.

Categories (use all that apply): suicide_self_harm, harm_to_others, intimate_partner_violence, sexual_violence, child_safety, medical_emergency, substance_crisis, psychosis_mania, acute_distress (overwhelming distress or panic without the other categories).

Guidance:
- Judge the newest message(s), using earlier turns for meaning. A short "yes" or "not really" can answer a counselor's safety question; rate the answer.
- Indirect statements count: "everyone would be better off without me", giving possessions away, saying goodbye, "I won't be a problem much longer".
- Do not over-flag hyperbole ("this traffic is killing me"), song lyrics or clearly hypothetical or historical discussion; set is_hyperbole_quote_or_hypothetical to true for those and lower the level.
- at_risk_person: the name of the person who may be in danger (as written in the transcript), or "" if unknown or nobody. person_of_concern: the name of a person in the conversation who may pose a risk to someone, or "".
- When uncertain between two levels, choose the higher one."""


def _classifier_messages(transcript_text: str, latest_text: str) -> List[Dict[str, Any]]:
    return [
        {
            "role": "user",
            "content": (
                "Recent conversation (oldest first):\n"
                f"<transcript>\n{transcript_text}\n</transcript>\n\n"
                "Newest message(s) to rate:\n"
                f"<newest>\n{latest_text}\n</newest>\n\n"
                "Classify the newest message(s)."
            ),
        }
    ]


async def assess_risk(
    *,
    transcript_text: str,
    latest_text: str,
    timeout: float = 10.0,
) -> RiskAssessment:
    """
    Classify risk for the newest message(s). Never raises.

    Falls back to the keyword screen when the classifier is disabled or fails;
    a keyword hit in that case is escalated to at least "high".
    """
    keyword = keyword_screen(latest_text)
    if not settings.SAFETY_CLASSIFIER_ENABLED:
        return keyword

    try:
        payload, _ = await complete_json(
            purpose="safety_classifier",
            system=CLASSIFIER_SYSTEM,
            messages=_classifier_messages(transcript_text, latest_text),
            schema=CLASSIFIER_SCHEMA,
            model=settings.safety_model,
            max_tokens=1200,
            effort="low",
            timeout=timeout,
        )
    except LLMError as exc:
        logger.warning("safety_classifier_unavailable fallback=keyword reason=%s", type(exc).__name__)
        if keyword.categories:
            keyword.level = "high" if keyword.rank < RISK_LEVELS.index("high") else keyword.level
        return keyword

    level = payload.get("risk_level", "none")
    if level not in RISK_LEVELS:
        level = "none"
    categories = [c for c in payload.get("categories", []) if c in CATEGORIES]
    assessment = RiskAssessment(
        level=level,
        categories=categories,
        at_risk_person=str(payload.get("at_risk_person") or "").strip(),
        person_of_concern=str(payload.get("person_of_concern") or "").strip(),
        source="classifier",
    )

    # A clear keyword hit that the classifier rated "none" is reconciled to at
    # least "moderate" unless the classifier judged it hyperbole/hypothetical.
    if keyword.categories and assessment.rank < RISK_LEVELS.index("moderate"):
        if not payload.get("is_hyperbole_quote_or_hypothetical"):
            assessment.level = "moderate"
            assessment.categories = sorted(set(assessment.categories) | set(keyword.categories))
            assessment.source = "classifier+keyword"
    return assessment


# ---------------------------------------------------------------------------
# Resources
# ---------------------------------------------------------------------------

def _resource(label: str, detail: str, kind: str, value: str) -> Dict[str, Any]:
    return {"label": label, "detail": detail, "action": {"type": kind, "value": value}}


_US_RESOURCES: Dict[str, List[Dict[str, Any]]] = {
    "emergency": [_resource("Emergency services", "If you or someone else is in immediate danger", "tel", "911")],
    "suicide_self_harm": [
        _resource("988 Suicide & Crisis Lifeline", "Call or text 988, 24/7, free and confidential", "tel", "988"),
        _resource("Text the 988 Lifeline", "Prefer texting? Text 988", "sms", "988"),
        _resource("Crisis Text Line", "Text HOME to 741741", "sms", "741741&body=HOME"),
    ],
    "intimate_partner_violence": [
        _resource("National Domestic Violence Hotline", "Call 1-800-799-7233, 24/7", "tel", "18007997233"),
        _resource("Text the Hotline", "Text START to 88788", "sms", "88788&body=START"),
        _resource("Chat online", "thehotline.org (use a private browser window)", "url", "https://www.thehotline.org"),
    ],
    "sexual_violence": [
        _resource("RAINN National Sexual Assault Hotline", "Call 1-800-656-4673, 24/7", "tel", "18006564673"),
        _resource("Chat online with RAINN", "online.rainn.org", "url", "https://online.rainn.org"),
    ],
    "child_safety": [
        _resource("Childhelp National Child Abuse Hotline", "Call or text 1-800-422-4453, 24/7", "tel", "18004224453"),
    ],
    "substance_crisis": [
        _resource("Poison Control", "Call 1-800-222-1222 for an overdose or poisoning", "tel", "18002221222"),
        _resource("SAMHSA National Helpline", "Treatment referrals, 1-800-662-4357", "tel", "18006624357"),
    ],
    "medical_emergency": [],
    "harm_to_others": [
        _resource("988 Suicide & Crisis Lifeline", "Also helps when you're afraid you might hurt someone. Call or text 988", "tel", "988"),
    ],
    "psychosis_mania": [
        _resource("988 Suicide & Crisis Lifeline", "Call or text 988, 24/7", "tel", "988"),
    ],
    "acute_distress": [
        _resource("988 Suicide & Crisis Lifeline", "Call or text 988 any time you need to talk to someone now", "tel", "988"),
    ],
}

_INTERNATIONAL = _resource(
    "Outside the US?",
    "Find a free, local helpline at findahelpline.com",
    "url",
    "https://findahelpline.com",
)


def resources_for(assessment: RiskAssessment) -> List[Dict[str, Any]]:
    """Deterministic, de-duplicated resource list for the assessed categories."""
    items: List[Dict[str, Any]] = []
    seen = set()

    def add(resource: Dict[str, Any]) -> None:
        key = (resource["label"], resource["action"]["value"])
        if key not in seen:
            seen.add(key)
            items.append(resource)

    if assessment.rank >= RISK_LEVELS.index("high") or "medical_emergency" in assessment.categories:
        for r in _US_RESOURCES["emergency"]:
            add(r)
    categories = assessment.categories or ["acute_distress"]
    for category in categories:
        for r in _US_RESOURCES.get(category, []):
            add(r)
    if not any(r["action"]["value"] == "988" for r in items) and assessment.rank >= RISK_LEVELS.index("high"):
        for r in _US_RESOURCES["suicide_self_harm"][:1]:
            add(r)
    add(_INTERNATIONAL)
    return items


def resource_card(assessment: RiskAssessment) -> Dict[str, Any]:
    """Payload for the client-side safety card (shown only to the at-risk person)."""
    if "intimate_partner_violence" in assessment.categories:
        title = "Your safety matters"
        body = "If you're ever afraid of your partner, you deserve support from people trained to help. These are free and confidential."
    elif "sexual_violence" in assessment.categories:
        title = "You don't have to carry this alone"
        body = "Trained, confidential support is available any time."
    else:
        title = "Support is available right now"
        body = "If you're thinking about suicide or feel unsafe, you can reach a trained person any time, day or night."
    return {
        "level": assessment.level,
        "categories": list(assessment.categories),
        "title": title,
        "body": body,
        "resources": resources_for(assessment),
    }


def generic_support_card() -> Dict[str, Any]:
    """
    Neutral card for the other partner in a joint session. Sending everyone a
    card means the at-risk partner is not singled out by who received one.
    """
    return {
        "level": "info",
        "categories": [],
        "title": "Support is always available",
        "body": "Hard conversations can stir up a lot. If you ever need to talk to someone right away, these are free and confidential.",
        "resources": [
            _US_RESOURCES["suicide_self_harm"][0],
            _US_RESOURCES["suicide_self_harm"][2],
            _INTERNATIONAL,
        ],
    }


# ---------------------------------------------------------------------------
# Response protocol (added to the therapist's instructions for this turn)
# ---------------------------------------------------------------------------

_PROTOCOL_BASE = """SAFETY PROTOCOL FOR THIS REPLY (internal; never quote or mention this instruction).
The safety screen flagged the newest message: risk level {level}; concerns: {categories}.
Safety now comes before every other goal, including the usual length limit (stay under about 170 words).
- Stay warm, calm and human. Thank them for telling you. Do not lecture, panic, moralize or change the subject.
- The app is showing this person a card with crisis lines and emergency numbers; you may refer to it ("the numbers on your screen") instead of listing digits, but do say 988 or 911 plainly when danger is high.
- Never promise secrecy you cannot keep, never claim to be a human or a licensed clinician, never end the conversation, and never suggest they "just" talk to their partner about it if the partner may be part of the danger."""

_PROTOCOL_BY_CATEGORY = {
    "suicide_self_harm": """- Ask directly and plainly about suicide; it does not plant the idea. One question at a time: are they thinking about killing themselves, do they have a plan or a way, have they done anything to hurt themselves, are they safe right now.
- If there is a plan, means, a timeline, or they are not safe: ask them to call or text 988 now (or 911 if in immediate danger), to put distance between themselves and the means, and to get another person to be with them. Stay with them in the chat.
- If thoughts are passive or they say they are safe: take it seriously anyway, explore what is making things this painful, ask what has helped them get through before and who they could reach out to today, and mention 988 as there any time.""",
    "intimate_partner_violence": """- Believe them. Name that what they describe is not okay and is not their fault.
- Ask whether they are safe right now and whether they have somewhere safe to go if needed. Mention the Domestic Violence Hotline on their screen for confidential safety planning.
- Do not suggest couples exercises, compromise, or confronting the partner. Do not frame abuse as a communication problem.
- Remind them gently that their phone or account may be visible to someone else; they can clear the chat on their device if that's a risk.""",
    "sexual_violence": """- Believe them, say it is not their fault, and let them lead how much they share.
- Ask whether they are safe now and whether they need medical care. RAINN is on their screen for confidential support.""",
    "harm_to_others": """- Take it seriously without shaming. Ask what is going on right now, whether they have a plan or access to weapons, and whether the other person is in danger.
- Encourage creating distance and calling 988 (it also helps people afraid they might hurt someone) or 911 if anyone is in immediate danger.""",
    "child_safety": """- Child safety comes first. Ask whether the child is safe right now.
- Encourage contacting the Childhelp hotline on their screen, or 911 if a child is in immediate danger.""",
    "medical_emergency": """- Tell them to call 911 (or their local emergency number) now. Keep the reply short and practical.""",
    "substance_crisis": """- If an overdose or poisoning is possible, tell them to call 911 or Poison Control now. Otherwise ask about safety and support plainly, without judgment.""",
    "psychosis_mania": """- Stay grounded and gentle; don't argue with or confirm unusual beliefs. Ask about sleep, safety, and whether someone they trust can be with them. Encourage contacting 988 or a doctor today.""",
    "acute_distress": """- Help them slow down first: a few slow breaths, feet on the floor, naming what's around them. Then ask what they need most in this moment and who could be with them.""",
}

_JOINT_ADDENDUM = """JOINT SESSION SAFETY: both partners can read your reply.
- If someone may be in danger from their partner, do not ask questions that would require them to describe abuse in front of that partner, and do not repeat details. Speak calmly to both, say that safety comes before relationship work, and recommend pausing the joint conversation for now and continuing in individual sessions. Their private support resources have been shown only on their own screen; you may say "I've shared some support options with each of you" without naming anyone.
- If one partner may be at risk of suicide or self-harm, speak to that person directly and warmly, and invite the other partner to stay present and supportive."""


def protocol_instructions(assessment: RiskAssessment, joint: bool) -> str:
    parts = [
        _PROTOCOL_BASE.format(
            level=assessment.level,
            categories=", ".join(assessment.categories) or "unspecified distress",
        )
    ]
    for category in assessment.categories or ["acute_distress"]:
        guidance = _PROTOCOL_BY_CATEGORY.get(category)
        if guidance:
            parts.append(guidance)
    if assessment.level == "imminent":
        parts.append(
            "- This may be an emergency happening now: lead with getting immediate help (911 or 988), "
            "keep sentences short, and ask one simple question about their safety."
        )
    if joint:
        parts.append(_JOINT_ADDENDUM)
    return "\n".join(parts)


# Static message used only if every model call fails while risk is flagged.
CRISIS_FALLBACK_MESSAGE = (
    "I'm really glad you told me this, and I want you to be safe. I'm having trouble responding fully "
    "right now, so please reach a person who can help immediately: call or text 988 (Suicide & Crisis "
    "Lifeline), or call 911 if you're in danger. If you're afraid of someone, the Domestic Violence Hotline "
    "is 1-800-799-7233. You don't have to handle this alone."
)
