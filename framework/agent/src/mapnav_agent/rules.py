"""Call-order gates: rules in code on the ORDER of a harness's actions, whatever the model says.

The mechanism is shared; the rules are each harness's own (a harness may declare none). A harness declares its
rules as data:
`Rules(harness=, actions=, events=, gates=)`, its declared action names (what it carries out, each checked before it
runs), its declared event names (what happens to it, such as a collision or a blocked step, only recorded) and its
gates, each with the harness's rule id and its own words. It starts one `CallOrder` per trip (`rules.start()`), asks
`check(call)` before it carries out an action the model asked for, and `record(call)` once the action (or an event)
has happened; `submit(call)` does both. A harness whose model acts through the registry's action tools hands its
`CallOrder` to `mapnav_agent.actions.ToolCalls`, which checks and records every tool call the rule set names, so the
gates bind to every action without the harness submitting them by hand. `check` never raises for an expected refusal: it returns a `Verdict`, allowed
or with its refusals, each naming the rule id, a machine code for the records (`CODES`) and the harness's words for
the model.

What raises `RuleError` (a harness's error, never a model's refusal):
- at build: a rule set that cannot be declared as written (a duplicate rule id, a gate naming an undeclared action
  or event, an event where only an action fits, a word that is not a bare field name or names a field its code
  does not fill, a limit below one, a non-finite `max_age`, a recovery whose trigger is among its steps, two gate
  fields that overlap), and a rule set that can reach a DEADLOCK (see below);
- during a trip: a call naming an undeclared name, an event given to `check` (events are recorded, not checked), the
  record of an action the rules refuse (the harness carried it out without its check), and a deadlock
  (`RulesDeadlock`, code `RULES_DEADLOCK`).

Names (rule ids, action and event names, the harness's name) are plain names: lower-case letters, digits and `_`,
starting with a letter (`RULE_ID`; the skills' headers name rule ids by the same pattern).

The policy for an interleaved call, one rule for every gate: A GATE'S STATE CHANGES ONLY ON THE NAMES IT NAMES. A
call (action or event) that a gate does not name leaves that gate's state as it was. Voiding a token or resetting a
count on other calls is declared, by name (`ChallengeGate.void_on`, `MaxInARow.reset_on`). Only recorded calls change
the state; a refused call is not recorded and changes nothing.

The gates (each refuses only its own actions, or, for the sequence gates, only after its own trigger):

- `ChallengeGate(action, confirm, confirm_outcomes=None, void_on=())`: the action needs a prior confirming call. A
  confirming call (with an accepted outcome, when the gate names outcomes) issues a one-time token; a confirming call
  with another outcome withdraws it; the action spends it; a call named in `void_on` voids it. Codes:
  `challenge_missing` (no token since the last spend; words may name `confirm`), `challenge_voided` (one was issued
  and a `void_on` call voided it; words may also name `voided_by`).
- `SequenceGate(after, allowed)`: after a call named in `after` (an action or an event), the next action must be one
  of `allowed`; a recorded `allowed` call (an action, or an event that discharges the obligation) clears it. Code:
  `sequence_violation` (words may name `after`, `allowed`).
- `FixedSequence(trigger, steps)`: after a trigger (an action or an event), the next actions must be exactly the
  steps in order (a recovery after a collision); a trigger during the recovery starts it again; an event the gate
  does not name leaves it running. The trigger may not be among the steps (it would restart the recovery forever).
  Code: `recovery_sequence` (words may name `trigger`, `expected`, `remaining`).
- `FreshViews(action, max_age, unit)`: the action must be based on a view no older than `max_age`, in the harness's
  unit (steps, seconds): the call carries `at` and `view_at` in that unit, and only 0 <= at - view_at <= max_age is
  allowed. Codes: `view_missing` (no time, or a time that is not a finite number; words may name `max_age`, `unit`),
  `view_stale` (older than max_age; words may also name `age`), `view_in_future` (a view newer than the call, a
  negative age, which a harness's clock cannot give; words may also name `age`).
- `MaxInARow(action, limit, reset_on=())`: at most `limit` recorded calls of the gate's actions (one count for all of
  them) until a call named in `reset_on`; other calls neither count nor reset. Without `reset_on` the count is the
  whole trip's. Code: `max_in_a_row` (words may name `limit`).

Words: a gate's words are one text for all its codes, or a text per code. They are Python format strings with BARE
field names only (`{age}`; no format spec, no conversion, no attribute or index access, no positional field), each
naming a field its code fills (every code fills `action` and `rule`); anything else is refused at build, and every
code's words are formatted once at build with sample values.

Deadlocks. A state in which the rules refuse EVERY declared action leaves the harness nothing it may do: the trip
would burn model calls and be scored as a model failure. At build, `Rules` explores every state the declared names
can reach (each confirming call with an accepted and a rejected outcome) and refuses a rule set that can reach such
a state, naming the shortest sequence of calls to it (`RuleError`, message starting `rules_deadlock`). The search
stops after `MAX_STATES` states (`Rules.reachability_checked` is then False); during a trip, `CallOrder` checks the
state after every record (and at its start) and raises `RulesDeadlock` when it refuses every declared action, so a
deadlock always surfaces as the rule set's error, never as a model refusal. `FreshViews` takes no part in this: its
verdict depends on the call's own times, not on the state.

Future work: a confirming outcome that must cover the action's requested amount (SuperNav's "passable for at least
the forward distance") is not expressible; a harness checks it before calling `check`.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field
import math
import re
from string import Formatter
from typing import Any, ClassVar, Mapping, Sequence

from .canonical import canonical_sha256

CHALLENGE_MISSING = "challenge_missing"
CHALLENGE_VOIDED = "challenge_voided"
SEQUENCE_VIOLATION = "sequence_violation"
RECOVERY_SEQUENCE = "recovery_sequence"
VIEW_MISSING = "view_missing"
VIEW_STALE = "view_stale"
VIEW_IN_FUTURE = "view_in_future"
MAX_IN_A_ROW = "max_in_a_row"
CODES = (CHALLENGE_MISSING, CHALLENGE_VOIDED, SEQUENCE_VIOLATION, RECOVERY_SEQUENCE, VIEW_MISSING, VIEW_STALE,
         VIEW_IN_FUTURE, MAX_IN_A_ROW)
RULES_DEADLOCK = "rules_deadlock"        # not a refusal: the code of `RulesDeadlock`, the rule set's error

RULES_SCHEMA = "mapnav.call_order_rules/2"
RULES_KEYS = ("schema", "harness", "actions", "events", "gates")
RULE_ID = re.compile(r"[a-z][a-z0-9_]*")
MAX_STATES = 200_000                     # the build-time deadlock search stops here (the runtime check remains)

ACTION, ANY = "action", "action or event"


class RuleError(ValueError):
    """A rule set that cannot be used as written: refused when the rules are built, or a harness's misuse of them
    during a trip (an undeclared name, an event given to `check`, a refused action recorded)."""


class RulesDeadlock(RuleError):
    """The current state refuses every declared action: the rule set's error, not the model's refusal."""
    code = RULES_DEADLOCK


@dataclass(frozen=True)
class Call:
    """One action (or event): its name, an outcome (a confirming call's verdict), and, for `FreshViews`, the time
    of the call and of the view it is based on, in the harness's unit."""
    name: str
    outcome: str | None = None
    at: float | None = None
    view_at: float | None = None


@dataclass(frozen=True)
class Refusal:
    rule: str
    code: str
    action: str
    words: str

    def to_record(self) -> dict:
        return {"rule": self.rule, "code": self.code, "action": self.action, "words": self.words}


@dataclass(frozen=True)
class Verdict:
    action: str
    refusals: tuple[Refusal, ...] = ()

    @property
    def allowed(self) -> bool:
        return not self.refusals

    @property
    def code(self) -> str | None:
        """The first refusal's code (None when allowed)."""
        return self.refusals[0].code if self.refusals else None

    @property
    def words(self) -> str | None:
        """The words of every refusal, in the order the rules were declared, one per line (None when allowed)."""
        return "\n".join(r.words for r in self.refusals) if self.refusals else None

    def to_record(self) -> dict:
        return {"action": self.action, "allowed": self.allowed, "refusals": [r.to_record() for r in self.refusals]}


def _plain(name: Any) -> bool:
    return isinstance(name, str) and RULE_ID.fullmatch(name) is not None


def _names(value: Any, what: str, *, empty: bool = False) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else tuple(value) if isinstance(value, (list, tuple)) else None
    if names is None or (not names and not empty) or not all(_plain(n) for n in names):
        raise RuleError(f"{what} must be {'zero' if empty else 'one'} or more plain names (lower-case letters, digits "
                        f"and '_'), not {value!r}")
    if len(set(names)) != len(names):
        raise RuleError(f"{what} names {value!r} more than once")
    return names


def _outcomes(value: Any, what: str) -> tuple[str, ...]:
    names = (value,) if isinstance(value, str) else tuple(value) if isinstance(value, (list, tuple)) else None
    if not names or not all(isinstance(n, str) and n for n in names):
        raise RuleError(f"{what} must be one or more non-empty outcomes, not {value!r}")
    return names


def _real(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _words_pairs(rule: str, words: Any, codes: Sequence[str],
                 code_fields: Mapping[str, tuple[str, ...]]) -> tuple[tuple[str, str], ...]:
    """The words as (code, text) pairs in the gate's code order, each checked: bare field names its code fills."""
    if isinstance(words, str):
        given = {c: words for c in codes}
    elif isinstance(words, Mapping):
        given = dict(words)
    else:
        raise RuleError(f"rule {rule!r}: words are one text or a text per code, not {words!r}")
    if set(given) != set(codes):
        raise RuleError(f"rule {rule!r}: words are needed for exactly the codes {sorted(codes)}, not {sorted(given)}")
    for code in codes:
        text = given[code]
        if not isinstance(text, str) or not text.strip():
            raise RuleError(f"rule {rule!r}: the words for {code} are empty")
        try:
            parts = list(Formatter().parse(text))
        except ValueError as exc:
            raise RuleError(f"rule {rule!r}: the words for {code} are not a format string: {exc}") from None
        for _, name, spec, conversion in parts:
            if name is None:
                continue
            if not name.isidentifier() or spec or conversion:
                held = "{" + name + ("!" + conversion if conversion else "") + (":" + spec if spec else "") + "}"
                raise RuleError(f"rule {rule!r}: the words for {code} hold {held}: only bare field names ({{name}}) "
                                f"are allowed")
            if name not in code_fields[code]:
                raise RuleError(f"rule {rule!r}: the words for {code} name {name!r}; {code} fills "
                                f"{sorted(code_fields[code])}")
        text.format(**{f: "sample" for f in code_fields[code]})    # bare names only: this cannot fail
    return tuple((c, given[c]) for c in codes)


@dataclass(frozen=True)
class _Gate:
    """A gate's shared parts: the harness's rule id and words. A gate is pure: `start()` gives its first state, a
    hashable value; `check(state, call)` a Refusal or None; `step(state, call)` the state after a recorded call."""
    rule: str

    codes: ClassVar[tuple[str, ...]] = ()
    code_fields: ClassVar[Mapping[str, tuple[str, ...]]] = {}
    kind: ClassVar[str] = ""

    def _validate(self) -> None:
        if not _plain(self.rule):
            raise RuleError(f"a rule id is a plain name (lower-case letters, digits and '_'), not {self.rule!r}")
        words = _words_pairs(self.rule, self.words, self.codes, self.code_fields)   # type: ignore[attr-defined]
        object.__setattr__(self, "words", words)

    @property
    def words_by_code(self) -> dict[str, str]:
        return dict(self.words)   # type: ignore[attr-defined]

    def roles(self) -> tuple[tuple[str, tuple[str, ...], str], ...]:
        """(field, names, ACTION or ANY) for every field of the gate that names calls."""
        raise NotImplementedError

    def names(self) -> frozenset[str]:
        return frozenset(n for _, names, _ in self.roles() for n in names)

    def refusal(self, code: str, action: str, **values: Any) -> Refusal:
        text = self.words_by_code[code].format(action=action, rule=self.rule, **values)
        return Refusal(self.rule, code, action, text)

    def to_dict(self) -> dict:
        raise NotImplementedError


def _disjoint(rule: str, a: tuple[str, ...], a_name: str, b: tuple[str, ...], b_name: str) -> None:
    both = sorted(set(a) & set(b))
    if both:
        raise RuleError(f"rule {rule!r}: {both} cannot be in both {a_name} and {b_name}")


@dataclass(frozen=True)
class ChallengeGate(_Gate):
    action: str | Sequence[str] = ""
    confirm: str | Sequence[str] = ""
    words: str | Mapping[str, str] = ""
    confirm_outcomes: Sequence[str] | None = None
    void_on: str | Sequence[str] = ()

    codes = (CHALLENGE_MISSING, CHALLENGE_VOIDED)
    code_fields = {CHALLENGE_MISSING: ("action", "rule", "confirm"),
                   CHALLENGE_VOIDED: ("action", "rule", "confirm", "voided_by")}
    kind = "challenge"

    def __post_init__(self):
        object.__setattr__(self, "action", _names(self.action, f"rule {self.rule!r}: action"))
        object.__setattr__(self, "confirm", _names(self.confirm, f"rule {self.rule!r}: confirm"))
        object.__setattr__(self, "void_on", _names(self.void_on, f"rule {self.rule!r}: void_on", empty=True))
        if set(self.action) & set(self.confirm):
            raise RuleError(f"rule {self.rule!r}: an action cannot confirm itself")
        _disjoint(self.rule, self.void_on, "void_on", self.action + self.confirm, "action or confirm")
        if self.confirm_outcomes is not None:
            object.__setattr__(self, "confirm_outcomes",
                               _outcomes(self.confirm_outcomes, f"rule {self.rule!r}: confirm_outcomes"))
        self._validate()

    def roles(self):
        return (("action", self.action, ACTION), ("confirm", self.confirm, ANY), ("void_on", self.void_on, ANY))

    def start(self):
        return (False, None)           # (a token is held, the call that voided the last one)

    def check(self, state, call: Call) -> Refusal | None:
        token, voided_by = state
        if call.name not in self.action or token:
            return None
        code = CHALLENGE_VOIDED if voided_by else CHALLENGE_MISSING
        values = {"confirm": " or ".join(self.confirm)}
        if voided_by:
            values["voided_by"] = voided_by
        return self.refusal(code, call.name, **values)

    def step(self, state, call: Call):
        token, _ = state
        if call.name in self.confirm:
            return (self.confirm_outcomes is None or call.outcome in self.confirm_outcomes, None)
        if call.name in self.action:
            return (False, None)       # spent: one token, one action
        if call.name in self.void_on and token:
            return (False, call.name)
        return state

    def to_dict(self) -> dict:
        return {"gate": self.kind, "rule": self.rule, "action": list(self.action), "confirm": list(self.confirm),
                "confirm_outcomes": None if self.confirm_outcomes is None else list(self.confirm_outcomes),
                "void_on": list(self.void_on), "words": self.words_by_code}


@dataclass(frozen=True)
class SequenceGate(_Gate):
    after: str | Sequence[str] = ""
    allowed: str | Sequence[str] = ""
    words: str | Mapping[str, str] = ""

    codes = (SEQUENCE_VIOLATION,)
    code_fields = {SEQUENCE_VIOLATION: ("action", "rule", "after", "allowed")}
    kind = "sequence"

    def __post_init__(self):
        object.__setattr__(self, "after", _names(self.after, f"rule {self.rule!r}: after"))
        object.__setattr__(self, "allowed", _names(self.allowed, f"rule {self.rule!r}: allowed"))
        self._validate()

    def roles(self):
        return (("after", self.after, ANY), ("allowed", self.allowed, ANY))

    def start(self):
        return None                    # the `after` call whose obligation is pending

    def check(self, state, call: Call) -> Refusal | None:
        if state is not None and call.name not in self.allowed:
            return self.refusal(SEQUENCE_VIOLATION, call.name, after=state, allowed=", ".join(self.allowed))
        return None

    def step(self, state, call: Call):
        if call.name in self.after:
            return call.name
        if call.name in self.allowed:
            return None
        return state

    def to_dict(self) -> dict:
        return {"gate": self.kind, "rule": self.rule, "after": list(self.after), "allowed": list(self.allowed),
                "words": self.words_by_code}


@dataclass(frozen=True)
class FixedSequence(_Gate):
    trigger: str | Sequence[str] = ""
    steps: Sequence[str] = ()
    words: str | Mapping[str, str] = ""

    codes = (RECOVERY_SEQUENCE,)
    code_fields = {RECOVERY_SEQUENCE: ("action", "rule", "trigger", "expected", "remaining")}
    kind = "fixed_sequence"

    def __post_init__(self):
        object.__setattr__(self, "trigger", _names(self.trigger, f"rule {self.rule!r}: trigger"))
        if isinstance(self.steps, str) or not isinstance(self.steps, (list, tuple)) or not self.steps \
                or not all(_plain(s) for s in self.steps):
            raise RuleError(f"rule {self.rule!r}: steps must be a sequence of one or more plain action names, not "
                            f"{self.steps!r}")
        object.__setattr__(self, "steps", tuple(self.steps))
        _disjoint(self.rule, self.trigger, "trigger", self.steps, "steps (a step that triggers would restart the "
                                                                    "recovery forever)")
        self._validate()

    def roles(self):
        return (("trigger", self.trigger, ANY), ("steps", tuple(dict.fromkeys(self.steps)), ACTION))

    def start(self):
        return (None, None)            # (the index of the next expected step while a recovery runs, its trigger)

    def check(self, state, call: Call) -> Refusal | None:
        i, trigger = state
        if i is None or call.name == self.steps[i]:
            return None
        return self.refusal(RECOVERY_SEQUENCE, call.name, trigger=trigger, expected=self.steps[i],
                            remaining=", ".join(self.steps[i:]))

    def step(self, state, call: Call):
        i, trigger = state
        if call.name in self.trigger:  # a trigger (again) starts the recovery from its first step
            return (0, call.name)
        if i is not None and call.name == self.steps[i]:
            return (i + 1, trigger) if i + 1 < len(self.steps) else (None, None)
        return state

    def to_dict(self) -> dict:
        return {"gate": self.kind, "rule": self.rule, "trigger": list(self.trigger), "steps": list(self.steps),
                "words": self.words_by_code}


@dataclass(frozen=True)
class FreshViews(_Gate):
    action: str | Sequence[str] = ""
    max_age: float = 0
    unit: str = ""
    words: str | Mapping[str, str] = ""

    codes = (VIEW_MISSING, VIEW_STALE, VIEW_IN_FUTURE)
    code_fields = {VIEW_MISSING: ("action", "rule", "max_age", "unit"),
                   VIEW_STALE: ("action", "rule", "age", "max_age", "unit"),
                   VIEW_IN_FUTURE: ("action", "rule", "age", "max_age", "unit")}
    kind = "fresh_views"

    def __post_init__(self):
        object.__setattr__(self, "action", _names(self.action, f"rule {self.rule!r}: action"))
        if not _real(self.max_age) or self.max_age < 0:
            raise RuleError(f"rule {self.rule!r}: max_age must be a finite number >= 0, not {self.max_age!r}")
        if not isinstance(self.unit, str) or not self.unit.strip():
            raise RuleError(f"rule {self.rule!r}: name the unit of max_age (the harness's: steps, seconds)")
        self._validate()

    def roles(self):
        return (("action", self.action, ACTION),)

    def start(self):
        return None

    def check(self, state, call: Call) -> Refusal | None:
        if call.name not in self.action:
            return None
        values = {"max_age": self.max_age, "unit": self.unit}
        if not (_real(call.at) and _real(call.view_at)):
            return self.refusal(VIEW_MISSING, call.name, **values)
        age = call.at - call.view_at
        if age < 0:
            return self.refusal(VIEW_IN_FUTURE, call.name, age=age, **values)
        if age > self.max_age:
            return self.refusal(VIEW_STALE, call.name, age=age, **values)
        return None

    def step(self, state, call: Call):
        return state

    def to_dict(self) -> dict:
        return {"gate": self.kind, "rule": self.rule, "action": list(self.action), "max_age": self.max_age,
                "unit": self.unit, "words": self.words_by_code}


@dataclass(frozen=True)
class MaxInARow(_Gate):
    action: str | Sequence[str] = ""
    limit: int = 0
    words: str | Mapping[str, str] = ""
    reset_on: str | Sequence[str] = ()

    codes = (MAX_IN_A_ROW,)
    code_fields = {MAX_IN_A_ROW: ("action", "rule", "limit")}
    kind = "max_in_a_row"

    def __post_init__(self):
        object.__setattr__(self, "action", _names(self.action, f"rule {self.rule!r}: action"))
        object.__setattr__(self, "reset_on", _names(self.reset_on, f"rule {self.rule!r}: reset_on", empty=True))
        if isinstance(self.limit, bool) or not isinstance(self.limit, int) or self.limit < 1:
            raise RuleError(f"rule {self.rule!r}: limit must be an integer >= 1, not {self.limit!r}")
        _disjoint(self.rule, self.action, "action", self.reset_on, "reset_on")
        self._validate()

    def roles(self):
        return (("action", self.action, ACTION), ("reset_on", self.reset_on, ANY))

    def start(self):
        return 0                       # the gate's actions recorded since the start or the last reset

    def check(self, state, call: Call) -> Refusal | None:
        if call.name in self.action and state >= self.limit:
            return self.refusal(MAX_IN_A_ROW, call.name, limit=self.limit)
        return None

    def step(self, state, call: Call):
        if call.name in self.action:
            return min(state + 1, self.limit)
        if call.name in self.reset_on:
            return 0
        return state

    def to_dict(self) -> dict:
        return {"gate": self.kind, "rule": self.rule, "action": list(self.action), "limit": self.limit,
                "reset_on": list(self.reset_on), "words": self.words_by_code}


GATES = {g.kind: g for g in (ChallengeGate, SequenceGate, FixedSequence, FreshViews, MaxInARow)}


def _probes(gates: Sequence[_Gate], name: str) -> list[Call]:
    """The calls of `name` that can lead to different states: one per outcome a confirming gate tells apart (an
    accepted one and a rejected one), with times a fresh view would carry."""
    outcomes: dict[Any, None] = {None: None}
    for g in gates:
        if isinstance(g, ChallengeGate) and name in g.confirm and g.confirm_outcomes is not None:
            outcomes[g.confirm_outcomes[0]] = None
    return [Call(name, outcome=o, at=0.0, view_at=0.0) for o in outcomes]


def _allows_some_action(gates: Sequence[_Gate], states: tuple, actions: Sequence[str]) -> bool:
    return any(all(g.check(s, Call(a, at=0.0, view_at=0.0)) is None for g, s in zip(gates, states)) for a in actions)


@dataclass(frozen=True, kw_only=True)
class Rules:
    """A harness's call-order rules, declared as data: its name, its declared actions and events, and its gates, in
    the order their refusals are reported. `to_dict` / `from_dict` are the JSON form; `sha256` names the rule set in
    the run records. Rules and gates are immutable and hashable."""
    harness: str
    actions: tuple = ()
    events: tuple = ()
    gates: tuple = ()
    reachability_checked: bool = field(default=False, init=False, compare=False, repr=False)

    def __post_init__(self):
        if not _plain(self.harness):
            raise RuleError(f"a rule set names its harness by a plain name, not {self.harness!r}")
        actions = _names(self.actions, "a rule set's actions")
        events = _names(self.events, "a rule set's events", empty=True)
        both = sorted(set(actions) & set(events))
        if both:
            raise RuleError(f"{both} cannot be both an action and an event")
        gates = tuple(self.gates) if isinstance(self.gates, (list, tuple)) else None
        if gates is None:
            raise RuleError(f"a rule set's gates are a sequence of gates, not {self.gates!r}")
        bad = [g for g in gates if not isinstance(g, tuple(GATES.values()))]
        if bad:
            raise RuleError(f"not a gate: {bad[0]!r}")
        ids = [g.rule for g in gates]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise RuleError(f"rule ids must be unique: {dupes}")
        for g in gates:
            for role, names, kind in g.roles():
                pool = actions if kind == ACTION else actions + events
                unknown = [n for n in names if n not in pool]
                if unknown:
                    what = "a declared action" if kind == ACTION else "a declared action or event"
                    hint = (" (it is an event; this field takes actions)"
                            if kind == ACTION and all(n in events for n in unknown) else "")
                    raise RuleError(f"rule {g.rule!r}: {role} {unknown} is not {what}{hint}; actions "
                                    f"{list(actions)}, events {list(events)}")
        object.__setattr__(self, "actions", actions)
        object.__setattr__(self, "events", events)
        object.__setattr__(self, "gates", gates)
        object.__setattr__(self, "reachability_checked", self._search_deadlock())

    def _search_deadlock(self) -> bool:
        """Every state the declared names can reach; RuleError at the first that refuses every action. False when
        the search stopped at MAX_STATES."""
        start = tuple(g.start() for g in self.gates)
        came_from: dict[tuple, tuple | None] = {start: None}
        queue = deque([start])
        calls = [c for name in self.actions + self.events for c in _probes(self.gates, name)]
        while queue:
            states = queue.popleft()
            if not _allows_some_action(self.gates, states, self.actions):
                path, at = [], states
                while came_from[at] is not None:
                    at, name = came_from[at]
                    path.append(name)
                raise RuleError(f"{RULES_DEADLOCK}: after {list(reversed(path)) or 'the start'} the rules refuse "
                                f"every declared action")
            for call in calls:
                if call.name in self.actions and any(g.check(s, call) is not None
                                                     for g, s in zip(self.gates, states)):
                    continue
                nxt = tuple(g.step(s, call) for g, s in zip(self.gates, states))
                if nxt not in came_from:
                    if len(came_from) >= MAX_STATES:
                        return False
                    came_from[nxt] = (states, call.name)
                    queue.append(nxt)
        return True

    @property
    def ids(self) -> tuple[str, ...]:
        return tuple(g.rule for g in self.gates)

    def to_dict(self) -> dict:
        return {"schema": RULES_SCHEMA, "harness": self.harness, "actions": list(self.actions),
                "events": list(self.events), "gates": [g.to_dict() for g in self.gates]}

    @classmethod
    def from_dict(cls, data: Mapping) -> "Rules":
        if not isinstance(data, Mapping) or data.get("schema") != RULES_SCHEMA:
            got = data.get("schema") if isinstance(data, Mapping) else data
            raise RuleError(f"not a call-order rule set: schema {got!r}, expected {RULES_SCHEMA}")
        unknown, missing = sorted(set(data) - set(RULES_KEYS)), [k for k in RULES_KEYS if k not in data]
        if unknown or missing:
            raise RuleError(f"a call-order rule set has exactly the keys {list(RULES_KEYS)}: unknown {unknown}, "
                            f"missing {missing}")
        if not isinstance(data["gates"], list):
            raise RuleError("a rule set's gates are a list")
        gates = []
        for g in data["gates"]:
            if not isinstance(g, Mapping):
                raise RuleError(f"a gate is an object, not {g!r}")
            g = dict(g)
            kind = g.pop("gate", None)
            if kind not in GATES:
                raise RuleError(f"unknown gate {kind!r}; known: {sorted(GATES)}")
            try:
                gates.append(GATES[kind](**g))
            except TypeError as exc:
                raise RuleError(f"gate {kind!r}: {exc}") from None
        return cls(harness=data["harness"], actions=tuple(data["actions"]) if isinstance(data["actions"], list)
                   else data["actions"], events=tuple(data["events"]) if isinstance(data["events"], list)
                   else data["events"], gates=tuple(gates))

    def sha256(self) -> str:
        return canonical_sha256(self.to_dict())

    def start(self) -> "CallOrder":
        return CallOrder(self)


class CallOrder:
    """One trip's state under a rule set: what the recorded calls have issued, voided and counted."""

    def __init__(self, rules: Rules):
        self.rules = rules
        self._states = tuple(g.start() for g in rules.gates)
        self.history: list[str] = []
        self._deadlock_check("the start")

    def _deadlock_check(self, after: str) -> None:
        if not _allows_some_action(self.rules.gates, self._states, self.rules.actions):
            raise RulesDeadlock(f"{RULES_DEADLOCK}: rule set {self.rules.harness!r} refuses every declared action "
                                f"after {after} (history {self.history}); this is the rule set's error, not the "
                                f"model's")

    def check(self, call: Call) -> Verdict:
        """Allowed, or every refusal in the order the rules were declared. Never raises for a refusal; changes
        nothing. Raises RuleError for a name that is not a declared action."""
        if not isinstance(call, Call):
            raise TypeError(f"check takes a Call, not {type(call).__name__}")
        if call.name not in self.rules.actions:
            what = ("an event: events are recorded, not checked" if call.name in self.rules.events
                    else "not a declared action")
            raise RuleError(f"rule set {self.rules.harness!r}: {call.name!r} is {what}")
        refusals = tuple(r for g, s in zip(self.rules.gates, self._states) if (r := g.check(s, call)) is not None)
        return Verdict(call.name, refusals)

    def record(self, call: Call) -> None:
        """A call that happened (an allowed action, or an event): every gate updates its state. Raises RuleError
        for an undeclared name or an action the rules refuse, and RulesDeadlock when the new state refuses every
        declared action."""
        if not isinstance(call, Call):
            raise TypeError(f"record takes a Call, not {type(call).__name__}")
        if call.name in self.rules.actions:
            verdict = self.check(call)
            if not verdict.allowed:
                raise RuleError(f"rule set {self.rules.harness!r}: {call.name!r} was carried out although the rules "
                                f"refuse it ({', '.join(r.rule for r in verdict.refusals)})")
        elif call.name not in self.rules.events:
            raise RuleError(f"rule set {self.rules.harness!r}: {call.name!r} is not a declared action or event")
        self._states = tuple(g.step(s, call) for g, s in zip(self.rules.gates, self._states))
        self.history.append(call.name)
        self._deadlock_check(repr(call.name))

    def submit(self, call: Call) -> Verdict:
        """Check, and record the call when it is allowed."""
        verdict = self.check(call)
        if verdict.allowed:
            self.record(call)
        return verdict
