"""
Joint-session floor: when the facilitator speaks, and when it stays out.

The facilitator speaks when the next move is its own, waits when the next
move belongs to a partner, stays out of constructive partner-to-partner talk,
and cuts in quickly when things heat up (research/02_joint_facilitation_spec.md,
section 5). Everything here is a pure function of state and a clock so each
branch can be tested without a model.

The runtime feeds events in (messages, typing, presence, the facilitator's
own turns) and asks `decide()` what to do now.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Set, Tuple

# ---------------------------------------------------------------------------
# Parameters (spec section 5.4). Phone typing averages ~36 words per minute,
# so a 40-word reply takes about a minute: timers are sized for that.
# ---------------------------------------------------------------------------

QUIET_S = 3.5               # quiet before the facilitator takes a move that is its own
SELF_TYPING_CAP_S = 90.0    # wait this long for the last speaker to finish adding to it
OTHER_TYPING_CAP_S = 45.0   # wait this long for the other partner who is composing
HEAT_QUIET_S = 1.5          # when heat is high, cut in after this much quiet...
HEAT_MAX_S = 6.0            # ...and in any case within this long
TYPING_PATIENCE_S = 180.0   # stay quiet while the partner who owns the move is typing
TYPING_FRESH_S = 20.0       # a typing signal older than this is stale (clients refresh every 10 s)
STALL_AFTER_TYPING_S = 45.0
SECOND_STEP_S = 120.0       # after a nudge with no reply, offer options to both
ROUND_WAIT_S = 75.0         # both were asked; one answered; the other is quiet
EXCHANGE_BUDGET_LOW = 10    # constructive partner-to-partner messages before a checkpoint
EXCHANGE_BUDGET_RISING = 4
EXCHANGE_MAX_S = 240.0
LULL_S = 15.0
PILE_ON_MSGS = 3
PILE_ON_WORDS = 60
BOTH_SILENT_S = 90.0
BALANCE_ALERT = 0.70
REPEAT_HEAT_WINDOW_S = 600.0
SESSION_SOFT_S = 30 * 60
SESSION_HARD_S = 50 * 60
REPAIR_SPOTLIGHT_S = 20.0

LEN_WORDS = {"short": 10, "medium": 35, "long": 70}

GUIDE = "guide"
BOTH = "both"
EITHER = "either"


def words(text: str) -> int:
    return len((text or "").split())


def nudge_after(guide_words: int, expected_words: int) -> float:
    """Earliest moment for one spoken nudge after a handover (spec 5.4)."""
    return max(75.0, min(150.0, 30.0 + 0.25 * guide_words + 0.85 * expected_words))


# ---------------------------------------------------------------------------
# Heat: a cheap lexical read of each partner message. The model still reads
# the whole conversation; this only decides how fast to come in.
# ---------------------------------------------------------------------------

_INSULT = re.compile(
    r"\b(?:stupid|idiot|moron|pathetic|loser|worthless|useless|disgusting|psycho|crazy|"
    r"bitch|asshole|dick|jerk|shut up|fuck (?:you|off)|screw you|hate you|go to hell|"
    r"grow up|get over yourself|you make me sick)\b",
    re.I,
)
# Name-calling aimed at the partner ("you're so selfish", "youre being such a
# child"). Phones often drop the apostrophe or turn it into a curly one.
_YOU_ARE = r"(?:you(?:['’]?re|\s+are)|ur)"
_CONTEMPT_LABEL = re.compile(
    rf"\b{_YOU_ARE}\s+(?:(?:so|such|being|literally|just|acting|really|totally|always|like|a|an|the|biggest|most)\s+){{0,4}}"
    r"(?:selfish|lazy|ridiculous|childish|dramatic|immature|clueless|useless|crazy|insane|unbearable|"
    r"impossible|joke|child|baby|teenager|delusional|nightmare|pathetic|toxic|manipulative|liar|narcissist)\b"
    r"|\b(?:acting|behaving) like (?:a |an )?(?:child|baby|toddler|teenager|brat)\b",
    re.I,
)
_SARCASM = re.compile(
    r"\b(?:that['’]?s rich|rich coming from|novel concept|oh,? great|sure you did|good for you|"
    r"must be nice|wow,? thanks|here we go again)\b",
    re.I,
)
_ABSOLUTE = re.compile(r"\byou (?:always|never)\b|\bevery single time\b|\bnothing ever\b", re.I)
_DISMISS = re.compile(r"^(?:whatever|fine|sure|ok(?:ay)?|k|lol sure|i['’]?m done|forget it|nvm)\W*$", re.I)
_REPAIR = re.compile(
    r"\b(?:i['’]?m sorry|sorry (?:for|about)|i apologi[sz]e|i hate fighting|i love you|you['’]?re right|"
    r"i didn['’]?t know|that['’]?s fair|i get it now|i hear you)\b",
    re.I,
)
# A partner talking to the facilitator rather than to each other: by name, or
# asking it to rule on or relay something about the partner in the third person.
_ADDRESSES_GUIDE = re.compile(
    r"\b(?:thirdwheel|third wheel|guide|coach|counsel(?:or|lor))\b|^@"
    r"|\b(?:can|could|will|would) you (?:please )?(?:tell|ask|make|get|remind|explain to) (?:her|him)\b"
    r"|\b(?:is|isn['’]?t) (?:she|he) being\b|\bwho['’]?s right\b|\bwho is right\b"
    r"|\bam i (?:wrong|crazy|being unreasonable)\b|\bwhat (?:should|do|can) we do\b|\bwhat now\b",
    re.I,
)
# Right after the facilitator spoke, a short "what does that mean?" is for it.
_CLARIFY = re.compile(
    r"\bwhat (?:does|did|do) (?:that|this|it|you|.{1,30}) mean\b|\bwhat do you mean\b|\bmeaning what\b"
    r"|\bi don['’]?t (?:get|understand) (?:it|that|what you|the question)\b|^\s*(?:huh|what)\s*\?*\s*$",
    re.I,
)


def message_heat(text: str) -> str:
    """'high' | 'rising' | 'low' for one message."""
    t = (text or "").strip()
    if not t:
        return "low"
    if _INSULT.search(t) or _CONTEMPT_LABEL.search(t):
        return "high"
    letters = [c for c in t if c.isalpha()]
    shouting = len(letters) >= 8 and sum(c.isupper() for c in letters) / len(letters) >= 0.7
    if shouting and ("!" in t or len(letters) >= 16):
        return "high"
    if _ABSOLUTE.search(t) or _SARCASM.search(t) or shouting or t.count("!") >= 3 or _DISMISS.match(t):
        return "rising"
    return "low"


def is_repair(text: str) -> bool:
    return bool(_REPAIR.search(text or ""))


def addresses_guide(text: str) -> bool:
    return bool(_ADDRESSES_GUIDE.search(text or ""))


def asks_partner(text: str) -> bool:
    """A question in a partner's message is usually for the other partner."""
    return "?" in (text or "") and not addresses_guide(text)


# ---------------------------------------------------------------------------
# Control line: the facilitator's first line says whose move comes next.
#   [[next=NAME|both|either|guide; expect=answer|reflect|reply_to_partner|choice|none; len=short|medium|long]]
#   [[PASS; next=NAME|both|either]]
# It is never shown. Any leading line that starts with "[[" is removed even if
# it doesn't parse (fail closed).
# ---------------------------------------------------------------------------

@dataclass
class Control:
    passed: bool = False
    next: Optional[str] = None       # raw value: a name, "both", "either", "guide"
    expect: Optional[str] = None
    length: Optional[str] = None
    end: bool = False                # the guide is ending the session for today


_CONTROL_LINE = re.compile(r"^\s*\[\[(.*?)\]\]\s*", re.S)


def parse_control(text: str) -> Tuple[Optional[Control], str]:
    """Split a facilitator reply into (control, visible text)."""
    body = (text or "").lstrip()
    control: Optional[Control] = None
    while body.startswith("[["):
        match = _CONTROL_LINE.match(body)
        if match and "\n" not in match.group(1):
            control = _parse_fields(match.group(1), control)
            body = body[match.end():].lstrip()
        else:
            # Malformed: drop the whole first line rather than show it.
            newline = body.find("\n")
            body = "" if newline < 0 else body[newline + 1:].lstrip()
    # A bare [[PASS]] anywhere means the facilitator chose to stay out.
    if "[[PASS" in body.upper():
        control = control or Control()
        control.passed = True
        body = ""
    # Never let a stray control token through.
    body = re.sub(r"\[\[[^\]\n]*\]\]", "", body).strip()
    return control, body


def _parse_fields(raw: str, existing: Optional[Control]) -> Control:
    control = existing or Control()
    for part in re.split(r"[;|,]\s*(?=\w+\s*=)|;", raw):
        part = part.strip()
        if not part:
            continue
        if part.upper() == "PASS":
            control.passed = True
            continue
        if "=" not in part:
            continue
        key, value = (s.strip() for s in part.split("=", 1))
        key = key.lower()
        if key == "next":
            control.next = value
        elif key == "expect":
            control.expect = value.lower()
        elif key == "len":
            control.length = value.lower()
        elif key == "end":
            control.end = value.strip().lower() in {"yes", "true", "1", "today"}
    return control


# ---------------------------------------------------------------------------
# State
# ---------------------------------------------------------------------------

@dataclass
class Floor:
    partners: Dict[str, str]                       # id -> display name (two partners)
    started_at: float = 0.0
    present: Set[str] = field(default_factory=set)
    next_move: str = GUIDE                          # GUIDE | BOTH | EITHER | partner id
    expect: Optional[str] = None
    expected_words: int = LEN_WORDS["medium"]
    handoff_at: float = 0.0
    nudge_at: float = 75.0
    nudged_at: Optional[float] = None
    second_step_done: bool = False
    answered: Set[str] = field(default_factory=set)
    pile: List[Tuple[str, int]] = field(default_factory=list)    # (sender, words) from the partner who doesn't own the move
    exchange_count: int = 0
    exchange_started_at: Optional[float] = None
    heat: str = "low"
    heat_events: List[float] = field(default_factory=list)
    handled_heat_events: int = 0
    typing_since: Dict[str, Optional[float]] = field(default_factory=dict)
    typing_seen: Dict[str, float] = field(default_factory=dict)
    typing_stopped_at: Dict[str, float] = field(default_factory=dict)
    last_msg_at: Dict[str, float] = field(default_factory=dict)
    last_sender: Optional[str] = None
    last_activity_at: float = 0.0
    guide_spoke_at: Optional[float] = None
    unanswered: int = 0                            # partner messages since the facilitator last spoke or passed
    word_log: List[Tuple[float, str, int]] = field(default_factory=list)   # (time, speaker or GUIDE, words)
    addressed_guide: bool = False
    pending_repair_at: Optional[float] = None
    absent_notice_given: bool = False
    closing_announced: bool = False
    guide_asked: bool = False                      # the facilitator's last message asked something
    addressed_log: List[Optional[str]] = field(default_factory=list)   # who each facilitator message spoke to first
    calm_streak: int = 0
    hot_sender: Optional[str] = None               # who sent the latest heated message
    risk_flag: bool = False                        # a message was flagged by the safety screen

    # -- helpers -----------------------------------------------------------

    def other(self, user_id: str) -> Optional[str]:
        return next((pid for pid in self.partners if pid != user_id), None)

    def name(self, user_id: Optional[str]) -> str:
        return self.partners.get(user_id or "", "your partner")

    def resolve(self, raw: Optional[str], *, last_sender: Optional[str] = None) -> str:
        if not raw:
            return GUIDE
        value = raw.strip().lower()
        if value in {BOTH, EITHER, GUIDE}:
            return value
        matches = [pid for pid, name in self.partners.items() if name.strip().lower() == value]
        if len(matches) == 1:
            return matches[0]
        return GUIDE

    def is_typing(self, user_id: Optional[str], now: float) -> bool:
        if not user_id or self.typing_since.get(user_id) is None:
            return False
        return now - self.typing_seen.get(user_id, 0.0) < TYPING_FRESH_S

    def quiet_for(self, seconds: float, now: float) -> bool:
        if any(self.is_typing(pid, now) for pid in self.partners):
            return False
        return now - self.last_activity_at >= seconds

    def partner_share(self, now: float, window: float = 600.0) -> Dict[str, float]:
        recent = [(who, n) for t, who, n in self.word_log if who != GUIDE and now - t <= window]
        total = sum(n for _, n in recent)
        if total < 60:
            return {}
        return {pid: sum(n for who, n in recent if who == pid) / total for pid in self.partners}

    def guide_share(self) -> Optional[float]:
        total = sum(n for _, _, n in self.word_log)
        if total < 120:
            return None
        return sum(n for _, who, n in self.word_log if who == GUIDE) / total

    def heat_events_within(self, window: float, now: float) -> int:
        return sum(1 for t in self.heat_events if now - t <= window)

    # -- events ------------------------------------------------------------

    def on_presence(self, connected: Set[str], now: float) -> None:
        was_full = len(self.present) >= 2
        self.present = {pid for pid in connected if pid in self.partners}
        if len(self.present) >= 2:
            self.absent_notice_given = False
        elif was_full:
            self.last_activity_at = now

    def on_typing(self, user_id: str, is_typing: bool, now: float) -> None:
        if user_id not in self.partners:
            return
        if is_typing:
            if self.typing_since.get(user_id) is None:
                self.typing_since[user_id] = now
            self.typing_seen[user_id] = now
        else:
            if self.typing_since.get(user_id) is not None:
                self.typing_stopped_at[user_id] = now
            self.typing_since[user_id] = None
        self.last_activity_at = max(self.last_activity_at, now)

    def on_message(self, sender: str, text: str, now: float) -> None:
        if sender not in self.partners:
            return
        n = words(text)
        self.typing_since[sender] = None
        self.last_msg_at[sender] = now
        self.last_activity_at = now
        self.word_log.append((now, sender, n))
        first_since_guide = self.unanswered == 0 and self.guide_spoke_at is not None
        self.unanswered += 1
        self.addressed_guide = (
            self.addressed_guide or addresses_guide(text) or (first_since_guide and bool(_CLARIFY.search(text or "")))
        )

        level = message_heat(text)
        if level == "high":
            self.heat_events.append(now)
            self.heat = "high"
            self.calm_streak = 0
            self.hot_sender = sender
        elif level == "rising":
            if self.heat == "low":
                self.heat = "rising"
            self.calm_streak = 0
        else:
            self.calm_streak += 1
            if self.calm_streak >= 4 and self.heat_events_within(REPEAT_HEAT_WINDOW_S, now) == 0:
                self.heat = "low"

        if is_repair(text):
            self.pending_repair_at = now
        elif self.pending_repair_at is not None and self.last_sender and self.last_sender != sender:
            self.pending_repair_at = None   # the other partner responded to it

        owner = self.next_move
        if owner in self.partners:
            if sender == owner:
                # The partner who owned the move answered: the move comes back.
                self.pile.clear()
                self.nudged_at = None
                # A question to the partner hands them the move, unless it came
                # wrapped in an insult: then the facilitator owes the next move.
                hands_over = asks_partner(text) and not self.addressed_guide and level != "high"
                self.next_move = self.other(sender) if hands_over else GUIDE
                if self.next_move != GUIDE:
                    self._handoff(now, guide_words=0, expected=LEN_WORDS["medium"])
            else:
                self.pile.append((sender, n))
        elif owner == BOTH:
            self.answered.add(sender)
            if self.answered >= set(self.partners):
                self.next_move = GUIDE
        elif owner == EITHER:
            if self.exchange_started_at is None:
                self.exchange_started_at = now
            self.exchange_count += 1
            self.answered.add(sender)
        self.last_sender = sender

    def _unseen_since(self, seen_until: Optional[float]) -> int:
        """Partner messages that arrived after the facilitator's request was built."""
        if seen_until is None:
            return 0
        return sum(1 for t, who, _ in self.word_log if who != GUIDE and t > seen_until)

    def on_guide_message(
        self, text: str, control: Optional[Control], now: float, *, seen_until: Optional[float] = None,
    ) -> None:
        n = words(text)
        unseen = self._unseen_since(seen_until)
        self.word_log.append((now, GUIDE, n))
        self.guide_spoke_at = now
        self.last_activity_at = now
        self.unanswered = unseen
        self.addressed_guide = False
        self.pile.clear()
        self.answered = set()
        self.exchange_count = 0
        self.exchange_started_at = None
        self.nudged_at = None
        self.second_step_done = False
        self.pending_repair_at = None
        self.handled_heat_events = len(self.heat_events)
        if self.heat == "high":
            self.heat = "rising"
        if len(self.present) < 2:
            self.absent_notice_given = True
        expected = LEN_WORDS.get((control.length if control else None) or "medium", LEN_WORDS["medium"])
        target = self.resolve(control.next if control else None)
        if target == GUIDE and control is None:
            # No control line: a question to one named partner hands them the move.
            target = self._guess_target(text)
        elif target == BOTH:
            # The visible question is put to one partner ("Casey, what's one thing
            # you appreciate about how Jordan...?"): they answer first, and the
            # facilitator comes back after them instead of waiting for a round.
            addressee = self._question_addressee(text)
            if addressee in self.partners:
                target = addressee
        self.guide_asked = "?" in (text or "")
        self.addressed_log.append(self._leading_name(text))
        self.next_move = target
        self.expect = control.expect if control else None
        self._handoff(now, guide_words=n, expected=expected)

    def on_pass(self, control: Optional[Control], now: float, *, seen_until: Optional[float] = None) -> None:
        self.unanswered = self._unseen_since(seen_until)
        self.addressed_guide = False
        target = self.resolve(control.next if control else None)
        if target == GUIDE:
            target = EITHER
        if target != self.next_move:
            self.next_move = target
            self._handoff(now, guide_words=0, expected=self.expected_words)
        if target == EITHER and self.exchange_started_at is None:
            self.exchange_started_at = now

    def _handoff(self, now: float, *, guide_words: int, expected: int) -> None:
        self.handoff_at = now
        self.expected_words = expected
        self.nudge_at = nudge_after(guide_words, expected)
        self.nudged_at = None
        self.second_step_done = False
        if self.next_move == EITHER:
            self.exchange_count = 0
            self.exchange_started_at = now

    def _leading_name(self, text: str) -> Optional[str]:
        """The partner a facilitator message opens with ("Tom, ..."), if any."""
        for pid, name in self.partners.items():
            if re.match(rf"\s*{re.escape(name)}\s*[,:—-]", text or "", re.I):
                return pid
        return None

    def same_addressee_streak(self) -> Tuple[Optional[str], int]:
        """(partner, count) when the facilitator's latest messages all opened with the same partner."""
        if not self.addressed_log or self.addressed_log[-1] is None:
            return None, 0
        last = self.addressed_log[-1]
        count = 0
        for pid in reversed(self.addressed_log):
            if pid != last:
                break
            count += 1
        return last, count

    def _question_addressee(self, text: str) -> Optional[str]:
        """The partner the last question is put to, by a leading "Name," on the
        question's sentence or its paragraph; None if it isn't clearly one."""
        paragraphs = [p.strip() for p in (text or "").strip().split("\n") if p.strip()]
        if not paragraphs or "?" not in paragraphs[-1]:
            return None
        last = paragraphs[-1]
        sentences = re.split(r"(?<=[.!?])\s+", last)
        question = next((x for x in reversed(sentences) if "?" in x), last)
        for chunk in (question, last):
            for pid, name in self.partners.items():
                if re.match(rf"\s*{re.escape(name)}\s*[,:—-]", chunk, re.I):
                    others = [n for p, n in self.partners.items() if p != pid]
                    # "Casey, and Jordan too, ..." is a question to both.
                    if not any(re.match(rf"\s*{re.escape(name)}\s*,?\s*(?:and|&)\s+{re.escape(o)}", chunk, re.I) for o in others):
                        return pid
        return None

    def _guess_target(self, text: str) -> str:
        if "?" not in text:
            return EITHER
        tail = text.strip().split("\n")[-1]
        named = [pid for pid, name in self.partners.items() if re.search(rf"\b{re.escape(name)}\b", tail)]
        if len(named) == 1:
            return named[0]
        return BOTH if len(named) == 2 else EITHER


# ---------------------------------------------------------------------------
# Decision
# ---------------------------------------------------------------------------

@dataclass
class Decision:
    kind: str                         # "generate" | "wait"
    delay: float = 0.0                # re-evaluate after this many seconds (wait)
    trigger: Optional[str] = None     # why the facilitator is being called (generate)
    status: Optional[str] = None      # what partners see while the facilitator holds back
    directive: Optional[str] = None   # server directive for this turn


def _wait(delay: float, status: Optional[str] = None) -> Decision:
    return Decision(kind="wait", delay=max(0.25, delay), status=status)


def _go(trigger: str, directive: Optional[str] = None) -> Decision:
    return Decision(kind="generate", trigger=trigger, directive=directive)


def decide(s: Floor, now: float) -> Decision:
    """What the facilitator should do at time `now`."""
    # ---- Safety first: a flagged message is answered now, whoever holds the floor.
    if s.risk_flag:
        return _go("risk")
    # ---- 0. Someone is missing --------------------------------------------------
    if len(s.present) < 2:
        absent = [pid for pid in s.partners if pid not in s.present]
        owed = s.unanswered and not s.absent_notice_given
        if owed and s.quiet_for(QUIET_S, now):
            return _go("partner_absent", directive="hold_for_partner")
        return _wait(QUIET_S if owed else 10.0, status=f"Waiting for {s.name(absent[0])}" if absent else None)

    # ---- 1. Heat -----------------------------------------------------------------
    fresh_heat = len(s.heat_events) > s.handled_heat_events
    if fresh_heat:
        last_hot = s.heat_events[-1]
        if s.quiet_for(HEAT_QUIET_S, now) or now - last_hot >= HEAT_MAX_S:
            repeats = s.heat_events_within(REPEAT_HEAT_WINDOW_S, now)
            directive = {1: "heat_stop"}.get(repeats, "heat_break" if repeats == 2 else "heat_end")
            if s.hot_sender in s.partners:
                # Say who it came from: attributing a hurtful message to the
                # wrong partner would do real damage.
                directive = f"{directive}:{s.name(s.hot_sender)}"
            return _go("heat", directive=directive)
        return _wait(min(HEAT_QUIET_S, HEAT_MAX_S - (now - last_hot)))

    # ---- 2. A named partner owns the next move ------------------------------------
    if s.next_move in s.partners:
        owner = s.next_move
        other = s.other(owner)
        pile_words = sum(n for _, n in s.pile)
        if s.pile and (len(s.pile) >= PILE_ON_MSGS or pile_words >= PILE_ON_WORDS):
            if s.quiet_for(QUIET_S, now):
                return _go("pile_on", directive=f"hold_the_floor:{s.name(other)}->{s.name(owner)}")
            return _wait(QUIET_S, status=f"Giving {s.name(owner)} room to answer")
        if s.addressed_guide and s.quiet_for(QUIET_S, now):
            return _go("addressed")
        waited = now - s.handoff_at
        if s.is_typing(owner, now):
            if now - (s.typing_since.get(owner) or now) < TYPING_PATIENCE_S:
                return _wait(10.0, status=f"Giving {s.name(owner)} room to answer")
            return _go("long_typing", directive=f"light_check:{s.name(owner)}")
        if s.nudged_at is None:
            stopped = s.typing_stopped_at.get(owner)
            stall_ok = stopped is None or stopped < s.handoff_at or now - stopped >= STALL_AFTER_TYPING_S
            if waited >= s.nudge_at and stall_ok and s.quiet_for(QUIET_S, now):
                s.nudged_at = now
                return _go("nudge", directive=f"gentle_nudge:{s.name(owner)}")
            next_check = max(s.handoff_at + s.nudge_at - now, 5.0)
            return _wait(min(next_check, 15.0), status=f"Giving {s.name(owner)} room to answer")
        if not s.second_step_done and now - s.nudged_at >= SECOND_STEP_S and s.quiet_for(QUIET_S, now):
            s.second_step_done = True
            s.next_move = GUIDE
            return _go("stalled", directive="offer_options")
        return _wait(15.0, status=f"Giving {s.name(owner)} room to answer")

    # ---- 3. A round: both were asked ------------------------------------------------
    if s.next_move == BOTH:
        missing = [pid for pid in s.partners if pid not in s.answered]
        if not missing:
            s.next_move = GUIDE
        else:
            if s.addressed_guide and s.quiet_for(QUIET_S, now):
                return _go("addressed")
            first_answer = min((s.last_msg_at.get(pid, now) for pid in s.answered), default=None)
            if (
                first_answer is not None
                and now - first_answer >= ROUND_WAIT_S
                and not s.is_typing(missing[0], now)
                and s.nudged_at is None
                and s.quiet_for(QUIET_S, now)
            ):
                s.nudged_at = now
                return _go("round_wait", directive=f"invite_by_name:{s.name(missing[0])}")
            return _wait(10.0, status="Waiting for you both")

    # ---- 4. Either partner may speak: direct talk -------------------------------------
    if s.next_move == EITHER:
        if not s.unanswered:
            if s.guide_spoke_at is not None and s.quiet_for(BOTH_SILENT_S, now) and now - s.guide_spoke_at >= BOTH_SILENT_S:
                return _go("partner_silent")
            return _wait(15.0, status="Listening")
        if s.addressed_guide and s.quiet_for(QUIET_S, now):
            return _go("addressed")
        if s.guide_asked and s.answered >= set(s.partners) and s.exchange_count <= 3 and s.quiet_for(QUIET_S, now):
            # Both answered the facilitator's question: it's the facilitator's move.
            return _go("reply")
        share = s.partner_share(now)
        lopsided = any(v >= BALANCE_ALERT for v in share.values()) and s.exchange_count >= 4
        if s.heat == "rising" and s.exchange_count >= EXCHANGE_BUDGET_RISING and s.quiet_for(QUIET_S, now):
            return _go("rising_heat")
        if lopsided and s.quiet_for(LULL_S, now):
            return _go("balance")
        if s.pending_repair_at is not None and now - s.pending_repair_at >= REPAIR_SPOTLIGHT_S and s.quiet_for(QUIET_S, now):
            return _go("repair_spotlight")
        started = s.exchange_started_at or now
        if (s.exchange_count >= EXCHANGE_BUDGET_LOW or now - started >= EXCHANGE_MAX_S) and s.quiet_for(LULL_S, now):
            return _go("exchange_budget")
        return _wait(5.0, status="Listening")

    # ---- 5. The facilitator owns the next move ----------------------------------------
    if not s.unanswered:
        return _wait(30.0)
    last = s.last_sender
    if last and s.is_typing(last, now) and now - s.last_msg_at.get(last, now) < SELF_TYPING_CAP_S:
        return _wait(QUIET_S)
    other = s.other(last) if last else None
    if other and s.is_typing(other, now) and now - s.last_msg_at.get(last, now) < OTHER_TYPING_CAP_S:
        return _wait(QUIET_S)
    if not s.quiet_for(QUIET_S, now):
        return _wait(max(0.5, QUIET_S - (now - s.last_activity_at)))
    return _go("reply")


def session_phase(s: Floor, now: float) -> Optional[str]:
    """Time-based steer toward closing (spec: soft 30 min, hard 50 min)."""
    elapsed = now - s.started_at
    if elapsed >= SESSION_HARD_S:
        return "suggest_ending"
    if elapsed >= SESSION_SOFT_S:
        return "start_closing"
    return None
