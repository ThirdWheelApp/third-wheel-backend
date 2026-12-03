"""Vocabulary of the context graph and the extraction contract."""

from __future__ import annotations

SCOPE_USER = "user"
SCOPE_COUPLE = "couple"

PRIVATE = "private"
SHAREABLE = "shareable"
SHARED = "shared"
PROTECTED = "protected"
VISIBILITIES = (PRIVATE, SHAREABLE, SHARED, PROTECTED)

ACTIVE = "active"
SUPERSEDED = "superseded"
RESOLVED = "resolved"

ENTITY_KINDS = ("person", "pet", "place", "organization", "topic", "thing")

# What a fact can be. "agreement" only appears in a couple's graph.
FACT_KINDS = (
    "background",     # life facts: work, where they live, history, family
    "relationship",   # how two people are related (Anita is Dev's mother)
    "event",          # something that happened, dated when possible
    "feeling",        # how they feel about something, and when
    "need",           # what they need or want from someone
    "value",          # what matters to them
    "goal",           # what they want to change or reach
    "commitment",     # something they said they'll do (a practice, a plan)
    "pattern",        # a recurring cycle or dynamic
    "trigger",        # what sets off conflict or distress
    "boundary",       # a limit they hold
    "preference",     # how they like to be supported or talked to
    "strength",       # strengths and resources
    "what_helps",     # coping that works for them
    "concern",        # a worry
    "open_question",  # something unresolved they want to come back to
    "agreement",      # couples: something both agreed to
    "safety",         # safety-relevant history (never logistics)
)

SENSITIVITIES = ("none", "safety", "health", "sexual", "infidelity", "substance", "legal")

LINK_RELATIONS = (
    "part_of", "example_of", "led_to", "triggered_by", "because_of", "supports", "contradicts", "for_goal",
)

OPS = ("add", "confirm", "update", "supersede", "retract")

# Kinds shown first in every private session when they exist.
PINNED_KINDS = ("boundary", "safety", "goal", "commitment")


# ---------------------------------------------------------------------------
# Extraction contract (strict JSON: every field present, "" or [] when empty)
# ---------------------------------------------------------------------------

def extraction_schema(couple: bool) -> dict:
    fact_props = {
        "ref": {"type": "string"},
        "op": {"type": "string", "enum": list(OPS)},
        "target_id": {"type": "string"},
        "kind": {"type": "string", "enum": list(FACT_KINDS)},
        "text": {"type": "string"},
        "entities": {"type": "array", "items": {"type": "string"}},
        "importance": {"type": "integer"},
        "confidence": {"type": "number"},
        "valid_from": {"type": "string"},
        "sensitivity": {"type": "string", "enum": list(SENSITIVITIES)},
        "evidence_quote": {"type": "string"},
        "evidence_seq": {"type": "integer"},
    }
    if couple:
        fact_props["about"] = {"type": "string"}
    else:
        fact_props["share_consent_quote"] = {"type": "string"}
        fact_props["share_label"] = {"type": "string"}
    schema = {
        "type": "object",
        "properties": {
            "entities": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "ref": {"type": "string"},
                        "existing_id": {"type": "string"},
                        "kind": {"type": "string", "enum": list(ENTITY_KINDS)},
                        "name": {"type": "string"},
                        "relation": {"type": "string"},
                        "aliases": {"type": "array", "items": {"type": "string"}},
                        "description": {"type": "string"},
                    },
                    "required": ["ref", "existing_id", "kind", "name", "relation", "aliases", "description"],
                    "additionalProperties": False,
                },
            },
            "facts": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": fact_props,
                    "required": list(fact_props),
                    "additionalProperties": False,
                },
            },
            "links": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "from": {"type": "string"},
                        "to": {"type": "string"},
                        "relation": {"type": "string", "enum": list(LINK_RELATIONS)},
                    },
                    "required": ["from", "to", "relation"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["entities", "facts", "links"],
        "additionalProperties": False,
    }
    if couple:
        schema["properties"]["raised_agenda"] = {"type": "array", "items": {"type": "string"}}
        schema["required"].append("raised_agenda")
    return schema


_SHARED_RULES = """Updating what's already known (EXISTING facts are listed with ids):
- op "add": something new.
- op "confirm": it was said again and is already known (target_id = that fact). Don't add it twice.
- op "update": same fact, more detail or a corrected detail (target_id), with the full new text.
- op "supersede": something changed and the old fact is no longer true (target_id = the old fact; text = how things are now, keeping whatever is still true: "Priya, a hospital pharmacist, now works day shifts"). Examples: they moved, a goal was reached, a plan or a job changed, they're no longer together.
- op "retract": they said a known fact is wrong ("I never said that", "that's not right") (target_id).

Every fact:
- kind: "feeling" for how they feel, "concern" for a worry, "pattern" for something that keeps happening, "goal" for what they want to change or reach, "commitment" for what they said they'll do, "background" for ongoing facts about their life (job, where they live, family, routines, history), "event" only for something that happened at a particular time.
- text: one self-contained sentence in the third person that names who it is about and keeps the specifics (names, dates, amounts, their words in quotes). "Priya felt unseen when Dev kept eating while his mother said 'Priya is too busy for us again' at Sunday dinner" — not "Priya has family issues".
- entities: refs or ids of the people, pets, places and topics it involves.
- people: say how someone is related to the person only if the person said it (here, or in EXISTING ENTITIES). If a name comes up before they've said who it is, use the name alone ("Ava asked Noah to read her a bedtime story") and update the fact once they say. Never write what isn't known yet ("not yet clarified", "unclear who").
- evidence_quote: copy, word for word, the part of the person's own message that supports it (5 to 30 words), and its message number in evidence_seq. Never quote Thirdwheel. No quote, no fact.
- valid_from: the date they gave for it, as YYYY-MM-DD (resolve "last Sunday", "in October" or "on Saturday" against today's date), or "" if they didn't say when. Being told today is not a date.
- importance 1-5: 5 = central (the partner, why they're here, a core goal, safety), 3 = useful context, 1 = passing detail. confidence 0-1: how clearly they said it.
- sensitivity: "safety" for violence, threats, being hurt, frightened, controlled or monitored by someone, self-harm or suicidal thoughts, or anyone being in danger; otherwise "health", "sexual", "infidelity", "substance", "legal" as they apply, or "none".

Facts about other people are the person's account, in their terms ("Priya says Dev never backs her up"), never a verdict on someone. Never add a label (toxic, narcissist, abusive, manipulative, crazy) the person didn't use themselves.

Never record: safety logistics (where someone is staying or going, shelters, plans to leave, addresses, phone numbers, code words); anything they asked you not to remember or to forget; the guide's own suggestions unless the person took them up ("I'll try that" is a commitment); questions they ask you, or anything about you or this conversation itself; numbers they didn't say (never add up or work out amounts); small talk.

Links: connect facts that belong together, using refs (f1, f2...) or existing ids: an event that is an example_of a pattern, a feeling triggered_by an event, a commitment for_goal a goal, a fact that contradicts another.

Entities: each person, pet, place or recurring topic that facts involve. Reuse an EXISTING entity (existing_id) when it is the same one, even if named differently ("my husband" = Dev); otherwise give a new ref (n1, n2...). relation: how they relate to the person whose graph this is, as they said it ("husband", "mother-in-law", "best friend"), or "" if they haven't said and for places and topics.

Be thorough: capture everything durable from this part of the conversation, but nothing that wasn't said. Keep each fact to one sentence and the whole answer compact."""


def private_extraction_prompt(owner: str, partner: str, today: str) -> str:
    partner_phrase = partner or "their partner"
    return f"""You keep {owner}'s private context graph in Thirdwheel, a relationship-coaching app: the durable things worth remembering about {owner}, their life and their relationship. You are given the next part of a private conversation between {owner} and Thirdwheel (the AI guide), plus what is already known. Return the changes as JSON. Today's date is {today}.

Only what {owner} actually said counts. The guide's reflections and guesses are not facts unless {owner} confirmed them in their own words.

{_SHARED_RULES}

Sharing with {partner_phrase}: everything here stays private to {owner} unless {owner} explicitly asks for it to be brought up with {partner_phrase} or in a joint session ("I want to talk to him about this together", "can you help me bring this up with {partner_phrase}?"). Only then copy those exact words into share_consent_quote and give share_label: a short neutral phrase for the topic in their own words ("splitting the chores"). Otherwise both are "". Being upset about something, or wishing {partner_phrase} understood it, is not consent."""


def joint_extraction_prompt(partner_a: str, partner_b: str, today: str) -> str:
    return f"""You keep the shared context graph of {partner_a} and {partner_b} in Thirdwheel, a relationship-coaching app. It holds only what was said in their joint sessions, where both of them were present, so both may see all of it. You are given the next part of a joint session (messages from {partner_a}, {partner_b} and Thirdwheel, the AI guide), plus what is already known. Return the changes as JSON. Today's date is {today}.

Only what the partners actually said counts; never add anything from outside this conversation, and never guess at secrets or at what either of them didn't say.

{_SHARED_RULES}

about: "{partner_a}", "{partner_b}" or "both" — who the fact is about. Attribute every feeling, need, request and commitment to the partner who said it; never pin one partner's words on the other. Use kind "agreement" for something both explicitly agreed to (both said yes); describe patterns as what happens between them, never as a label on one partner.

raised_agenda: the ids of AGENDA items (topics a partner asked to bring up) that came up in this part of the conversation; otherwise []."""
