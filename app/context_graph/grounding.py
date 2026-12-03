"""
Checks that a proposed fact says no more than the person did.

The quote check (extract.py) proves the fact came from something the person
said; these catch what a model adds on top of a real quote:
- relationships nobody stated: "ava asked me to read her a bedtime story",
  written up as "Noah's wife Ava asked him..." when Ava is his daughter;
- commentary about the conversation itself ("..., though who Gus is has not
  yet been clarified");
- quotes copied with their message number or quotation marks around them.

A relationship claim is supported when a message in this part of the
conversation names the person together with a word for that relationship
("my wife lena"), or when the graph already knows it (an entity's relation or
aliases, or the partner). Otherwise an aside is cut ("Noah's wife Ava" ->
"Ava") and a fact whose point is the relationship is dropped.
"""

from __future__ import annotations

import re
from dataclasses import dataclass
from datetime import timedelta
from typing import Iterable, List, Optional, Sequence, Set, Tuple

# Relationship words, grouped so that "mom" supports "mother" and "twins" supports "daughter".
_FAMILY = {
    "spouse": "wife husband spouse partner boyfriend girlfriend fiance fiancee fiancé fiancée",
    "mother": "mother mom mum mommy mama",
    "father": "father dad daddy papa",
    "child": "son daughter child children kid kids twin twins baby stepson stepdaughter",
    "sibling": "sister brother sibling siblings",
    "mother-in-law": "mother-in-law",
    "father-in-law": "father-in-law",
    "parent-in-law": "parents-in-law in-laws inlaws",
    "sibling-in-law": "sister-in-law brother-in-law",
    "child-in-law": "son-in-law daughter-in-law",
    "stepparent": "stepmother stepfather stepmom stepdad",
    "grandparent": "grandmother grandfather grandma grandpa granny nana",
    "grandchild": "grandson granddaughter grandchild grandkids",
    "aunt-uncle": "aunt uncle",
    "cousin": "cousin",
    "niece-nephew": "niece nephew",
    "ex": "ex ex-wife ex-husband ex-boyfriend ex-girlfriend ex-partner",
    "friend": "friend bestie bff",
    "boss": "boss manager supervisor",
    "coworker": "coworker co-worker colleague",
    "roommate": "roommate flatmate housemate",
    "sponsor": "sponsor",
    "therapist": "therapist counselor counsellor",
    "neighbor": "neighbor neighbour",
}
FAMILY_OF = {word: family for family, words in _FAMILY.items() for word in words.split()}
# Words that show a relationship without naming one in a fact ("dev and i have been married two years").
_EVIDENCE = {"married": "spouse", "engaged": "spouse", "dating": "spouse", "husband's": "spouse", "wife's": "spouse"}
# A relation the model hedged is a guess.
HEDGED = re.compile(r"\b(?:presum\w*|probabl\w*|likely|maybe|possibl\w*|perhaps|unclear|unknown|assumed|guess\w*)\b|\?", re.I)

# Someone's partner's mother is the person's mother-in-law, and so on.
_VIA_PARTNER = {"mother": "mother-in-law", "father": "father-in-law", "sibling": "sibling-in-law"}
_IN_LAWS = {"mother-in-law", "father-in-law"}

_WORDS = sorted(FAMILY_OF, key=len, reverse=True)
_REL = "|".join(re.escape(w) for w in _WORDS)
_FIND_REL = re.compile(
    rf"(?<![\w-])(?:best )?({'|'.join(re.escape(w) for w in sorted(set(FAMILY_OF) | set(_EVIDENCE), key=len, reverse=True))})(?![\w-])",
    re.I,
)

_NAME = r"[A-Z][a-z]+(?:-[A-Z][a-z]+)?"
_POSS = r"(?:[A-Z][\w-]*['’]s|[Hh]is|[Hh]er|[Tt]heir)"
# Asides, cut when unsupported: "Noah's wife Ava", "his wife, Lena,", "Lena, Noah's wife," / "... Lena, his wife."
_ASIDES = (
    re.compile(rf"\b(?P<poss>{_POSS}) (?:best )?(?P<rel>{_REL}) (?P<name>{_NAME})\b"),
    re.compile(rf"\b(?P<poss>{_POSS}) (?:best )?(?P<rel>{_REL}), (?P<name>{_NAME}),"),
    re.compile(rf"\b(?P<name>{_NAME}), (?P<poss>{_POSS}) (?:best )?(?P<rel>{_REL})(?:,|(?=[.;)]|$))"),
)
# Claims, dropped when unsupported: "Gus is Noah's sponsor", "Ava and Max are Noah's twins"
_CLAIM = re.compile(rf"\b(?P<name>{_NAME}) (?:is|was|are|were) (?P<poss>{_POSS}) (?:best )?(?P<rel>{_REL})(?![\w-])")

_NOT_NAMES = {
    "I", "Mom", "Dad", "Mum", "God", "Thirdwheel", "Today", "Tonight", "Tomorrow", "Yesterday",
    "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday",
    "January", "February", "March", "April", "May", "June", "July", "August", "September", "October",
    "November", "December", "Christmas", "Thanksgiving", "Easter", "Diwali", "Eid", "Hanukkah",
}


def families_in(text: str) -> Set[str]:
    out = set()
    for m in _FIND_REL.finditer(text or ""):
        word = m.group(1).lower()
        out.add(FAMILY_OF.get(word) or _EVIDENCE[word])
    return out


def supports(found: Set[str], family: str) -> bool:
    """Whether these relationship words back up `family` ("his mom" backs up "mother-in-law")."""
    if family in found or (family in _IN_LAWS and "parent-in-law" in found):
        return True
    return any(via == family and base in found for base, via in _VIA_PARTNER.items())


def _names_match(name: str, candidates: Iterable[str]) -> bool:
    pattern = re.compile(rf"\b{re.escape(name.lower())}\b")
    return any(pattern.search((c or "").lower()) for c in candidates)


def relation_supported(
    family: str,
    name: str,
    possessor: str,
    said: Sequence[str],
    entities: Iterable,
    owner_name: str = "",
) -> bool:
    """
    said: what the person (or, in a joint session, either partner) wrote in this part.
    entities: GEntity-like objects (name, aliases, relation, role) already in the graph.
    """
    name_re = re.compile(rf"\b{re.escape(name.lower())}\b")
    for text in said:
        if name_re.search(text.lower()) and supports(families_in(text), family):
            return True
    about_owner = bool(owner_name) and possessor.lower().startswith(owner_name.lower())
    for entity in entities:
        if not _names_match(name, [entity.name] + list(entity.aliases or [])):
            continue
        if getattr(entity, "role", "") == "partner" and family == "spouse":
            return True
        known = families_in(" ".join([entity.relation or "", entity.name] + list(entity.aliases or [])))
        if family in known:
            return True
        # "Dev's mother Anita" when Anita is known as Priya's mother-in-law.
        if not about_owner and _VIA_PARTNER.get(family) in known:
            return True
    return False


def check_relations(
    text: str,
    said: Sequence[str],
    entities: Iterable,
    owner_name: str = "",
) -> Tuple[Optional[str], int]:
    """
    The fact text with unsupported relationship asides removed, and how many
    were removed; None when the fact's point is an unsupported relationship.
    """
    entities = list(entities)
    removed = 0

    def unsupported(m: "re.Match") -> bool:
        name = m.group("name")
        if name in _NOT_NAMES:
            return False
        family = FAMILY_OF[m.group("rel").lower()]
        return not relation_supported(family, name, m.group("poss"), said, entities, owner_name)

    if any(unsupported(m) for m in _CLAIM.finditer(text)):
        return None, 0
    changed = True
    while changed:
        changed = False
        for pattern in _ASIDES:
            m = next((m for m in pattern.finditer(text) if unsupported(m)), None)
            if m is not None:
                text = text[: m.start()] + m.group("name") + text[m.end():]
                removed += 1
                changed = True
                break
    text = re.sub(r"\s+([,.;])", r"\1", re.sub(r"\s{2,}", " ", text)).strip()
    if text and text[0].islower():
        text = text[0].upper() + text[1:]
    return text, removed


# Commentary about what the conversation hasn't said yet, which is not a fact about anyone.
_META = re.compile(
    r"\b(?:has|have|had|is|are|was|were)? ?(?:not|n't) (?:yet )?(?:been )?(?:clarified|specified)\b|\bunspecified\b|"
    r"\(unclear\)|\bnot yet (?:known|clear)\b",
    re.I,
)
_SEPARATOR = re.compile(r"\s*(?:,|;|—|–|\s-\s)")


def strip_meta(text: str) -> Optional[str]:
    """Cut a trailing clause about what isn't known yet; None if that's all the fact says."""
    body = (text or "").strip().rstrip(". ")
    m = _META.search(body)
    if not m:
        return text
    cuts = [s.start() for s in _SEPARATOR.finditer(body, 0, m.start())]
    if cuts:
        kept = body[: cuts[-1]].strip()
        if len(kept) >= 15 and not _META.search(kept):
            return kept + "."
    return None


def clean_quote(quote: str) -> str:
    """'"i feel guilty...", message 20' -> 'i feel guilty...'"""
    q = (quote or "").strip()
    q = re.sub(r"^\[\d+\]\s*(?:[A-Z][\w]*:\s*)?", "", q)
    q = re.sub(r"\s*[,;(\[]?\s*(?:message|msg|seq)\.?\s*#?\s*\d+\s*[)\]]?\s*$", "", q, flags=re.I)
    q = q.strip()
    if len(q) > 2 and q[0] in "\"“" and q[-1] in "\"”" and not any(c in q[1:-1] for c in "\"“”"):
        q = q[1:-1].strip()
    elif len(q) > 2 and q[0] == "'" and q[-1] == "'":
        q = q[1:-1].strip()
    return q


def said_by(lines: Sequence, allowed: Set[str]) -> List[str]:
    return [l.text for l in lines if not l.is_guide and l.speaker_id in allowed]


# ---------------------------------------------------------------------------
# Specifics people expect to be remembered (drives the gleaning pass)
# ---------------------------------------------------------------------------

_MONTH = (r"(?:jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|june?|july?|aug(?:ust)?|sept?(?:ember)?|"
          r"oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)")
_MONEY = re.compile(r"\$\s?\d[\d,]*(?:\.\d+)?(?:\s?[km]\b)?|\b\d[\d,]*(?:\.\d+)?\s?(?:k\b|dollars\b|bucks\b|grand\b)", re.I)
_DAY_MONTH = re.compile(
    rf"\b(?P<m1>{_MONTH})\.?\s+(?P<d1>\d{{1,2}})(?:st|nd|rd|th)?\b|\b(?P<d2>\d{{1,2}})(?:st|nd|rd|th)?\s+(?:of\s+)?(?P<m2>{_MONTH})\b",
    re.I,
)
# "the app is called luckyreel", "a guy named marcus", "her name is ji-woo" (not "i called him")
_CALLED = re.compile(
    r"\b(?:(?:is|was|are|were|it's|it’s|that's|its)\s+called|named|name\s+is|name's|names\s+are)\s+"
    r"([a-z0-9][\w'’.-]*(?:\s+(?:and|&)\s+[a-z0-9][\w'’.-]*)?)",
    re.I,
)
_STOP = {
    "i", "he", "she", "they", "we", "you", "it", "is", "was", "are", "were", "be", "been", "has", "have", "had",
    "do", "does", "did", "not", "no", "yes", "too", "now", "then", "there", "here", "when", "if", "but", "or",
}
_NOT_SPECIFIC = {
    "a", "an", "the", "my", "his", "her", "their", "our", "after", "back", "out", "off", "again", "something",
    "someone", "that", "this", "it", "him", "them", "me", "you", "like", "so", "and", "just", "what", "whatever",
}


def _month(value: str) -> int:
    return ["jan", "feb", "mar", "apr", "may", "jun", "jul", "aug", "sep", "oct", "nov", "dec"].index(value[:3].lower()) + 1


def _amount(raw: str) -> Optional[str]:
    text = raw.lower().replace(",", "").replace("$", "").strip()
    m = re.match(r"(\d+(?:\.\d+)?)\s*(k|m|grand)?", text)
    if not m:
        return None
    value = float(m.group(1)) * {"k": 1000, "grand": 1000, "m": 1_000_000}.get(m.group(2) or "", 1)
    return f"{value:.2f}".rstrip("0").rstrip(".")


def amounts_in(text: str) -> Set[str]:
    out = {_amount(m.group(0)) for m in _MONEY.finditer(text or "")}
    out |= {_amount(m.group(0)) for m in re.finditer(r"\b\d[\d,]*(?:\.\d+)?\b", text or "")}
    return {a for a in out if a}


def dates_in(text: str) -> Set[Tuple[int, int]]:
    out = set()
    for m in _DAY_MONTH.finditer(text or ""):
        day = int(m.group("d1") or m.group("d2"))
        if 1 <= day <= 31:
            out.add((_month(m.group("m1") or m.group("m2")), day))
    return out


@dataclass
class Specific:
    label: str
    seq: int
    kind: str  # money | date | name
    key: object


def specifics(text: str, seq: int) -> List[Specific]:
    out: List[Specific] = []
    for m in _MONEY.finditer(text or ""):
        key = _amount(m.group(0))
        if key:
            out.append(Specific(m.group(0).strip(), seq, "money", key))
    for m in _DAY_MONTH.finditer(text or ""):
        day = int(m.group("d1") or m.group("d2"))
        if 1 <= day <= 31:
            out.append(Specific(m.group(0).strip(), seq, "date", (_month(m.group("m1") or m.group("m2")), day)))
    for m in _CALLED.finditer(text or ""):
        # "names are ava and max" keeps both; "called luckyreel and he..." keeps one.
        parts = [p.strip(" .'’") for p in re.split(r"\s+(?:and|&)\s+", m.group(1))]
        if not parts or parts[0].lower() in _NOT_SPECIFIC or parts[0].lower() in _STOP:
            continue
        parts = [p for p in parts if p and p.lower() not in _NOT_SPECIFIC and p.lower() not in _STOP]
        words = tuple(w for p in parts for w in re.findall(r"[a-z0-9]+", p.lower()))
        if words:
            out.append(Specific(" and ".join(parts), seq, "name", words))
    return out


# What helps them, what they want from the guide, what matters to them: the
# preferences LongMemEval asks about and a coach is expected to remember. In
# testing "journaling before bed is the one thing that helps me sleep" was missed.
_PREFERENCE = re.compile(
    r"\b(?:helps me|helped me|calms me|calmed me|relax(?:es|ed)? me|(?:the )?only thing that|"
    r"makes? me feel (?:better|calm|safe|okay|ok)|wind(?:s|ing)? down|unwind|cope\b|coping|"
    r"i (?:really )?(?:love|like|prefer|hate|can't stand|cannot stand)\b|my fav(?:ou?rite)?\b|"
    r"what matters(?: most)? to me|(?:is|are) important to me|i want you to|i'd rather you|please don't|"
    r"don't want you to|i need (?:you|him|her|them) to)",
    re.I,
)


def unheard_preferences(said: Sequence[Tuple[int, str]], cited: Iterable[int]) -> List[Tuple[int, str]]:
    """What they said helps them or matters to them, in messages no fact cites yet (questions aside)."""
    cited = set(cited)
    return [(seq, text) for seq, text in said
            if seq not in cited and _PREFERENCE.search(text or "") and not (text or "").rstrip().endswith("?")]


# Kept in their own words when the model still hasn't recorded them after the
# second look (a replay missed "journaling before bed helps me sleep" twice).
# Likes and dislikes are left to the model; a request about memory never counts.
_KEEP_WORDS = {
    "what_helps": re.compile(r"\b(?:helps me|helped me|calms me|calmed me|relax(?:es|ed)? me|(?:the )?only thing that|"
                             r"makes? me feel (?:better|calm|safe|okay|ok)|wind(?:s|ing)? down|unwind|cope\b|coping)", re.I),
    "preference": re.compile(r"\b(?:i want you to|i'd rather you|i need you to|don't want you to)\b", re.I),
    "value": re.compile(r"\b(?:what matters(?: most)? to me|(?:is|are) important to me)\b", re.I),
}
_ABOUT_MEMORY = re.compile(r"\b(?:remember|forget|store|stored|record|write (?:it|that|this) down|notes?)\b", re.I)


def preferences_to_keep(said: Sequence[Tuple[int, str]], cited: Iterable[int]) -> List[Tuple[int, str, str]]:
    """(message number, kind, text) of what helps them or what they want, said outright and still in no fact."""
    cited = set(cited)
    out = []
    for seq, text in said:
        if seq in cited or not text or text.rstrip().endswith("?") or _ABOUT_MEMORY.search(text):
            continue
        for kind, pattern in _KEEP_WORDS.items():
            if pattern.search(text):
                out.append((seq, kind, text))
                break
    return out


def missing_specifics(said: Sequence[Tuple[int, str]], facts: Iterable, entities: Iterable) -> List[Specific]:
    """
    Money, dates and things they named in these messages that no fact (or
    person) holds yet. said: (message number, text) of the person's messages.
    """
    texts = [f.text for f in facts]
    names = " ".join([e.name for e in entities] + [a for e in entities for a in (e.aliases or [])]).lower()
    amounts = set().union(*(amounts_in(t) for t in texts)) if texts else set()
    dates = set().union(*(dates_in(t) for t in texts)) if texts else set()
    dates |= {(f.valid_from.month, f.valid_from.day) for f in facts if getattr(f, "valid_from", None)}
    lowered = [t.lower() for t in texts]
    out, seen = [], set()
    for seq, text in said:
        for spec in specifics(text, seq):
            if (spec.kind, spec.key) in seen:
                continue
            seen.add((spec.kind, spec.key))
            if spec.kind == "money" and spec.key in amounts:
                continue
            if spec.kind == "date" and spec.key in dates:
                continue
            if spec.kind == "name" and any(
                all(re.search(rf"\b{re.escape(w)}\b", t) for w in spec.key) for t in lowered + [names]
            ):
                continue
            out.append(spec)
    return out


# ---------------------------------------------------------------------------
# Numbers nobody said, and relationships stated outright
# ---------------------------------------------------------------------------

_ISO_DATE = re.compile(r"\b\d{4}-\d{2}-\d{2}\b|\b\d{1,2}:\d{2}\b")
_PLAIN = re.compile(r"(?<![\w$.,])\d[\d,]*(?:\.\d+)?(?![\w%])")


def claimed_amounts(text: str) -> Set[str]:
    """Money, and other numbers of 100 or more that aren't years, in a fact's text."""
    body = _ISO_DATE.sub(" ", text or "")
    out = {_amount(m.group(0)) for m in _MONEY.finditer(body)}
    for m in _PLAIN.finditer(body):
        value = _amount(m.group(0))
        if value and float(value) >= 100 and not (1900 <= float(value) <= 2100 and "," not in m.group(0)):
            out.add(value)
    return {a for a in out if a}


def unsupported_amounts(text: str, sources: Iterable[str]) -> Set[str]:
    """Amounts in the fact that nobody said: "$12,700" when they said "$12,400" and "lost $300"."""
    claimed = claimed_amounts(text)
    if not claimed:
        return set()
    known = set()
    for source in sources:
        known |= amounts_in(source)
    return claimed - known


# "our twins ava and max" are the person's children (a lone "twin" would mean their own twin).
_SINGULAR = {"twins": "child", "kids": "child", "kid": "child", "children": "child", "siblings": "sibling"}
_STATED = re.compile(
    rf"(?<![\w'’])(?:my|our)\s+(?P<best>best\s+)?(?P<rel>{_REL})\s+(?P<a>[a-z][a-z'’-]{{1,24}})"
    rf"(?:\s*(?:,|and|&)\s*(?P<b>[a-z][a-z'’-]{{1,24}}))?",
    re.I,
)


def stated_relations(said: Iterable[str]) -> List[Tuple[str, str]]:
    """(name, relation) the person stated outright: "my sponsor gus", "our twins ava and max"."""
    out = []
    for text in said:
        for m in _STATED.finditer(text or ""):
            rel = m.group("rel").lower()
            rel = ("best " if m.group("best") else "") + _SINGULAR.get(rel, rel)
            for name in (m.group("a"), m.group("b")):
                if name:
                    out.append((name.lower().strip("'’"), rel))
    return out


# ---------------------------------------------------------------------------
# Dates nobody gave, and questions that only ask the guide to recall
# ---------------------------------------------------------------------------

_WHEN = re.compile(
    rf"\b(?:today|tonight|tomorrow|yesterday|ago|since|just now|right now|earlier|recently)\b|"
    rf"\b(?:monday|tuesday|wednesday|thursday|friday|saturday|sunday)s?\b|"
    rf"\b(?:this|last|next|every|that)\s+(?:morning|afternoon|evening|night|week|weekend|month|year|summer|winter|spring|fall)\b|"
    rf"\b(?!may\b){_MONTH}\b|\bmay\s+\d|\b(?:19|20)\d\d\b|\b(?:christmas|thanksgiving|easter|diwali|eid|hanukkah|new year'?s?|birthday|anniversary)\b|"
    rf"\b(?:in|for)\s+(?:a|an|one|two|three|four|five|six|\d+)\s+(?:days?|weeks?|months?|years?)\b",
    re.I,
)


def says_when(text: str) -> bool:
    """Whether a message gives any time at all ("last sunday", "on march 14", "two weeks ago")."""
    return bool(_WHEN.search(text or ""))


# "wait what was the name of the app again", "did i tell you my brother's name?": the
# person asking the guide to remember, which is never itself something to remember.
RECALL_QUESTION = re.compile(
    r"\b(?:what(?:'s|’s| is| was| were)\b[^.?!]{0,40}\bagain\b|remind me\b|did i (?:ever )?(?:tell|mention)\b|"
    r"do you (?:still )?remember\b|what was the name\b|how much (?:was|did i)\b|"
    r"when(?:'s|’s| is| was| did)\b[^.?!]{0,40}\bagain\b)",
    re.I,
)


# ---------------------------------------------------------------------------
# Which year, which week
# ---------------------------------------------------------------------------

_PAST = re.compile(
    r"\b(?:said|did|was|were|had|went|got|told|asked|happened|came|made|saw|felt|cried|yelled|called|texted|ate|"
    r"left|brought|criticized|criticised|defended|ignored|missed|forgot|last|ago|yesterday|lost|slipped|spent|"
    r"won|paid|took|gave|found|kept|sent|fought|argued|broke|met|started|stopped|quit|declined|refused|tried|"
    r"shoved|pushed|hit|apologized|apologised)\b",
    re.I,
)
_FUTURE = re.compile(
    r"\b(?:will|going to|gonna|plan|planning|next|coming|tomorrow|tonight|later|want to|hope to|need to|have to)\b|'ll\b",
    re.I,
)
_WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
# Anything coarser than days, or an absolute date: the model's reading stands.
_COARSE = re.compile(
    rf"\b(?!may\b){_MONTH}\b|\bmay\s+\d|\b(?:19|20)\d\d\b|"
    r"\b(?:last|next|this|that)\s+(?:month|year|summer|winter|spring|fall|autumn)\b|\b(?:months?|years?)\s+ago\b|"
    r"\b(?:christmas|thanksgiving|easter|diwali|eid|hanukkah|new year'?s?|birthday|anniversary)\b",
    re.I,
)
_COUNT = {"a": 1, "an": 1, "one": 1, "two": 2, "three": 3, "four": 4, "five": 5, "six": 6, "seven": 7,
          "eight": 8, "nine": 9, "ten": 10, "a couple of": 2, "a few": 3}
_COUNT_RE = r"(\d{1,2}|a couple of|a few|an?|one|two|three|four|five|six|seven|eight|nine|ten)"


def _relative_anchor(text: str, today, past: bool, future: bool):
    """
    The day a message points to relative to today ("yesterday", "on tuesday",
    "last weekend", "two days ago"), and whether that's exact. None when it
    gives a coarser or absolute time, more than one, or a recurring one
    ("every sunday"). In testing the model filed "on tuesday i slipped" and
    "last weekend" under the year before.
    """
    t = (text or "").lower()
    if _COARSE.search(t):
        return None
    day = today.replace(hour=0, minute=0, second=0, microsecond=0)
    found = []
    if re.search(r"\byesterday\b", t):
        found.append((day - timedelta(days=1), True))
    if re.search(r"\btomorrow\b", t):
        found.append((day + timedelta(days=1), True))
    for m in re.finditer(rf"\b{_COUNT_RE}\s+(days?|weeks?)\s+ago\b", t):
        n = int(m.group(1)) if m.group(1).isdigit() else _COUNT[m.group(1)]
        found.append((day - timedelta(days=n * (7 if m.group(2).startswith("week") else 1)), m.group(2).startswith("day")))
    for m in re.finditer(rf"\bin\s+{_COUNT_RE}\s+(days?|weeks?)\b", t):
        n = int(m.group(1)) if m.group(1).isdigit() else _COUNT[m.group(1)]
        found.append((day + timedelta(days=n * (7 if m.group(2).startswith("week") else 1)), m.group(2).startswith("day")))
    named = {i for i, name in enumerate(_WEEKDAYS) if re.search(rf"\b{name}\b", t)}
    if named and (re.search(r"\bevery\b", t) or len(named) > 1):
        return None  # "every sunday", "monday or tuesday": no one day
    if named:
        target = named.pop()
        name = _WEEKDAYS[target]
        if re.search(rf"\blast\s+{name}\b", t):
            past, future = True, False
        elif re.search(rf"\b(?:next|this coming|coming)\s+{name}\b", t):
            past, future = False, True
        back = (day.weekday() - target) % 7 or 7
        ahead = (target - day.weekday()) % 7 or 7
        if past and not future:
            found.append((day - timedelta(days=back), True))
        elif future and not past:
            found.append((day + timedelta(days=ahead), True))
        else:
            found.append((day - timedelta(days=back) if back <= ahead else day + timedelta(days=ahead), True))
    if re.search(r"\blast\s+weekend\b", t):
        back = (day.weekday() - 5) % 7
        found.append((day - timedelta(days=back + 7 if day.weekday() >= 5 else back), False))
    if re.search(r"\bthis\s+weekend\b", t):
        found.append((day - timedelta(days=day.weekday() - 5) if day.weekday() >= 5
                      else day + timedelta(days=5 - day.weekday()), False))
    if re.search(r"\blast\s+week\b", t):
        found.append((day - timedelta(days=7), False))
    if re.search(r"\bnext\s+week\b", t):
        found.append((day + timedelta(days=7), False))
    if re.search(r"\b(?:today|tonight|this\s+(?:morning|afternoon|evening)|just now|right now)\b", t):
        found.append((day, True))
    return found[0] if len(found) == 1 else None


def settle_date(when, said: str, today):
    """
    The model resolves "november 1st" or "at sunday dinner" against today's
    date and sometimes picks the wrong year or week (testing: the Diwali party
    "on november 1st" filed under last year; "at sunday dinner he said ..."
    under next Sunday). A month and day without a year means the nearest one
    (the last one if the message tells it in the past, the next one if it's a
    plan); a weekday told in the past means the last one, a plan the next.
    A day given relative to today ("yesterday", "on tuesday", "last weekend")
    is counted from today; the model's reading stands only when it's within a
    few days of a loose one ("last weekend").
    """
    if when is None:
        return None
    text = said or ""
    past, future = bool(_PAST.search(text)), bool(_FUTURE.search(text))
    anchor = _relative_anchor(text, today, past, future)
    if anchor is not None:
        day, exact = anchor
        return day if exact or abs((when.date() - day.date()).days) > 3 else when
    if (when.month, when.day) in dates_in(text) and not re.search(r"\b(?:19|20)\d\d\b", text):
        options = []
        for year in (today.year - 1, today.year, today.year + 1):
            try:
                options.append(when.replace(year=year))
            except ValueError:  # February 29
                continue
        if past and not future:
            options = [o for o in options if o <= today] or options
        elif future and not past:
            options = [o for o in options if o >= today.replace(hour=0, minute=0, second=0, microsecond=0)] or options
        return min(options, key=lambda o: abs((o - today).total_seconds()))
    named = [i for i, day in enumerate(_WEEKDAYS) if re.search(rf"\b{day}s?\b", text, re.I)]
    if named and when.weekday() not in named:
        # "on thursday" filed under a Tuesday ("on thursday, before sunday's dinner" under a
        # Wednesday): move to the nearest weekday they named, forward for a plan.
        ahead = min((day - when.weekday()) % 7 for day in named)
        back = min((when.weekday() - day) % 7 for day in named)
        when = when + timedelta(days=ahead) if ahead <= back or (future and not past) else when - timedelta(days=back)
    if when.weekday() in named:
        if past and not future:
            while when > today:
                when = when - timedelta(days=7)
        elif future and not past:
            while when.date() < today.date():
                when = when + timedelta(days=7)
    return when
