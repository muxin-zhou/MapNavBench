"""Call-order gates (mapnav_agent.rules): each gate, its policy for an interleaved call, combinations, declared names,
deadlocks, the refusal words and codes, the rule set as data, and example rule sets. One example is modelled on
hm_rd's trip and one on hm_lg's; gates no harness has are labelled as invented examples. The examples live here only:
no harness adopts the mechanism yet, and each harness keeps its own rules when it does."""
import json
import math

import pytest

from mapnav_agent import rules as rules_module
from mapnav_agent.rules import (CHALLENGE_MISSING, CHALLENGE_VOIDED, CODES, MAX_IN_A_ROW, RECOVERY_SEQUENCE,
                                RULES_DEADLOCK, RULES_SCHEMA, SEQUENCE_VIOLATION, VIEW_IN_FUTURE, VIEW_MISSING,
                                VIEW_STALE, Call, ChallengeGate, FixedSequence, FreshViews, MaxInARow, RuleError,
                                Rules, RulesDeadlock, SequenceGate, Verdict)

ACTIONS = ("arrive", "check", "step", "look", "zoom", "turn", "back_off", "approach", "stop", "forward",
           "walker_call", "search_step")
EVENTS = ("collision", "blocked", "bump", "seen")


def build(*gates, actions=ACTIONS, events=EVENTS, harness="test"):
    return Rules(harness=harness, actions=actions, events=events, gates=gates)


def order(*gates, **kw):
    return build(*gates, **kw).start()


# -- ChallengeGate --------------------------------------------------------------------------------------------------

def challenge(**kw):
    kw.setdefault("words", "Confirm with {confirm} before you {action}.")
    return ChallengeGate("confirm_first", action="arrive", confirm="check", **kw)


def test_a_challenge_needs_a_prior_confirming_call():
    o = order(challenge())
    v = o.check(Call("arrive"))
    assert not v.allowed and v.code == CHALLENGE_MISSING and v.words == "Confirm with check before you arrive."
    o.record(Call("check"))
    assert o.check(Call("arrive")).allowed


def test_a_challenge_token_is_spent_by_one_action():
    o = order(challenge())
    o.record(Call("check"))
    assert o.submit(Call("arrive")).allowed
    assert o.check(Call("arrive")).code == CHALLENGE_MISSING


def test_a_declared_void_on_call_voids_the_token_and_the_refusal_says_so():
    o = order(challenge(void_on=("step", "collision"),
                        words={CHALLENGE_MISSING: "Run {confirm} first.",
                               CHALLENGE_VOIDED: "Your {confirm} was voided by {voided_by}; run it again."}))
    o.record(Call("check"))
    o.record(Call("step"))
    v = o.check(Call("arrive"))
    assert (v.code, v.words) == (CHALLENGE_VOIDED, "Your check was voided by step; run it again.")
    o.record(Call("check"))
    o.record(Call("collision"))                          # an event named in void_on voids it too
    assert o.check(Call("arrive")).code == CHALLENGE_VOIDED


def test_a_call_the_challenge_does_not_name_leaves_its_token():
    """The policy for an interleaved call: a gate's state changes only on the names it names (the old behaviour,
    any other call voids the token, is refused here)."""
    o = order(challenge(void_on="step"))
    o.record(Call("check"))
    o.record(Call("look"))
    o.record(Call("bump"))
    assert o.check(Call("arrive")).allowed


def test_a_confirm_with_a_rejected_outcome_issues_no_token():
    o = order(challenge(confirm_outcomes=("arrived",)))
    o.record(Call("check", outcome="not_yet"))
    assert o.check(Call("arrive")).code == CHALLENGE_MISSING
    o.record(Call("check", outcome="arrived"))
    assert o.check(Call("arrive")).allowed
    o.record(Call("check", outcome="not_yet"))           # a later rejecting confirm withdraws the token
    assert not o.check(Call("arrive")).allowed


def test_a_refused_call_changes_nothing():
    o = order(challenge(), SequenceGate("after_look", after="look", allowed="check", words="After a look: {allowed}."))
    o.record(Call("look"))
    v = o.submit(Call("arrive"))                          # refused by both; not recorded
    assert [r.code for r in v.refusals] == [CHALLENGE_MISSING, SEQUENCE_VIOLATION]
    assert o.history == ["look"]
    o.record(Call("check"))
    assert o.check(Call("arrive")).allowed


def test_the_challenge_watches_only_its_action():
    o = order(challenge())
    assert o.check(Call("step")).allowed and o.check(Call("check")).allowed


# -- SequenceGate ---------------------------------------------------------------------------------------------------

def test_a_sequence_gate_allows_only_the_listed_next_actions():
    o = order(SequenceGate("approach_recheck", after="approach", allowed=("check", "stop"),
                           words="After {after} only {allowed}, not {action}."))
    assert o.check(Call("step")).allowed                 # no approach yet
    o.record(Call("approach"))
    v = o.check(Call("approach"))
    assert (v.code, v.words) == (SEQUENCE_VIOLATION, "After approach only check, stop, not approach.")
    assert o.submit(Call("check")).allowed
    assert o.check(Call("approach")).allowed


def test_an_event_the_sequence_gate_does_not_name_keeps_its_obligation():
    """An interleaved event leaves the obligation pending (the old behaviour, any recorded call drops it, is
    refused here)."""
    o = order(SequenceGate("blocked_to_walker", after="blocked", allowed="walker_call", words="Walker first."))
    o.record(Call("blocked"))
    o.record(Call("collision"))
    assert o.check(Call("step")).code == SEQUENCE_VIOLATION
    assert o.submit(Call("walker_call")).allowed and o.check(Call("step")).allowed


def test_an_allowed_event_discharges_a_sequence_obligation():
    o = order(SequenceGate("approach_recheck", after="approach", allowed=("check", "blocked"), words="Check."))
    o.record(Call("approach"))
    o.record(Call("blocked"))
    assert o.check(Call("step")).allowed


# -- FixedSequence --------------------------------------------------------------------------------------------------

def test_a_fixed_sequence_runs_its_steps_in_order_after_the_trigger():
    o = order(FixedSequence("collision_recovery", trigger="collision", steps=("back_off", "turn", "check"),
                            words="After a {trigger}: {expected} next ({remaining})."))
    o.record(Call("collision"))
    v = o.check(Call("step"))
    assert (v.code, v.words) == (RECOVERY_SEQUENCE, "After a collision: back_off next (back_off, turn, check).")
    assert o.check(Call("turn")).code == RECOVERY_SEQUENCE
    for name in ("back_off", "turn"):
        assert o.submit(Call(name)).allowed
    assert o.check(Call("step")).words == "After a collision: check next (check)."
    assert o.submit(Call("check")).allowed
    assert o.check(Call("step")).allowed                 # the recovery is over


def test_a_trigger_inside_the_recovery_restarts_it():
    o = order(FixedSequence("collision_recovery", trigger="collision", steps=("back_off", "turn"),
                            words="{expected} next."))
    o.record(Call("collision"))
    o.record(Call("back_off"))
    o.record(Call("collision"))
    assert o.check(Call("turn")).words == "back_off next."


def test_an_event_the_fixed_sequence_does_not_name_leaves_the_recovery_running():
    o = order(FixedSequence("collision_recovery", trigger="collision", steps=("back_off", "walker_call"),
                            words="{expected} next."))
    o.record(Call("collision"))
    o.record(Call("back_off"))
    o.record(Call("bump"))
    assert o.check(Call("step")).words == "walker_call next."
    assert o.submit(Call("walker_call")).allowed and o.check(Call("step")).allowed


def test_a_fixed_sequence_whose_trigger_is_a_step_is_refused():
    with pytest.raises(RuleError, match="restart"):
        FixedSequence("f", trigger="check", steps=("check", "turn"), words="x")


# -- FreshViews -----------------------------------------------------------------------------------------------------

FRESH_WORDS = {VIEW_MISSING: "No view for {action}.",
               VIEW_STALE: "The view is {age} {unit} old; the limit is {max_age}.",
               VIEW_IN_FUTURE: "The view is newer than the call ({age} {unit})."}


def fresh(**kw):
    kw.setdefault("max_age", 2)
    return FreshViews("fresh_views", action="forward", unit="steps", words=FRESH_WORDS, **kw)


def test_fresh_views_refuse_a_stale_or_missing_view():
    o = order(fresh())
    assert o.check(Call("forward", at=10, view_at=8)).allowed
    assert o.check(Call("forward", at=10, view_at=10)).allowed
    v = o.check(Call("forward", at=10, view_at=7))
    assert (v.code, v.words) == (VIEW_STALE, "The view is 3 steps old; the limit is 2.")
    assert o.check(Call("forward", at=10)).code == VIEW_MISSING
    assert o.check(Call("forward", view_at=10)).code == VIEW_MISSING
    assert o.check(Call("turn", at=10, view_at=0)).allowed          # not its action


@pytest.mark.parametrize("at, view_at", [(math.nan, 1), (5, math.nan), (math.inf, 1), (5, -math.inf), (True, 0),
                                         ("5", 4)])
def test_fresh_views_treat_a_time_that_is_not_a_finite_number_as_a_missing_view(at, view_at):
    assert order(fresh()).check(Call("forward", at=at, view_at=view_at)).code == VIEW_MISSING


def test_fresh_views_refuse_a_view_newer_than_the_call():
    v = order(fresh()).check(Call("forward", at=4, view_at=5))
    assert (v.code, v.words) == (VIEW_IN_FUTURE, "The view is newer than the call (-1 steps).")


@pytest.mark.parametrize("max_age", [math.nan, math.inf, -1, True, "2", None])
def test_fresh_views_need_a_finite_limit(max_age):
    with pytest.raises(RuleError, match="max_age"):
        FreshViews("f", action="forward", max_age=max_age, unit="s", words="x")


def test_fresh_views_need_a_unit():
    with pytest.raises(RuleError, match="unit"):
        FreshViews("f", action="forward", max_age=1, unit="", words="x")


# -- MaxInARow ------------------------------------------------------------------------------------------------------

def test_max_in_a_row_counts_its_action_and_resets_only_on_reset_on():
    o = order(MaxInARow("look_limit", action="look", limit=2, reset_on="step",
                        words="At most {limit} {action} in a row."))
    assert o.submit(Call("look")).allowed and o.submit(Call("look")).allowed
    v = o.check(Call("look"))
    assert (v.code, v.words) == (MAX_IN_A_ROW, "At most 2 look in a row.")
    assert o.history == ["look", "look"]
    o.record(Call("step"))
    assert o.submit(Call("look")).allowed


def test_max_in_a_row_neither_counts_nor_resets_on_a_call_it_does_not_name():
    o = order(MaxInARow("look_limit", action="look", limit=2, reset_on="step", words="{limit}."))
    o.record(Call("look"))
    o.record(Call("turn"))
    o.record(Call("collision"))
    o.record(Call("look"))
    assert o.check(Call("look")).code == MAX_IN_A_ROW


def test_max_in_a_row_with_several_actions_keeps_one_count():
    o = order(MaxInARow("limit", action=("look", "zoom"), limit=2, words="{action} again?"))
    o.record(Call("look"))
    o.record(Call("zoom"))
    assert o.check(Call("look")).code == MAX_IN_A_ROW and o.check(Call("zoom")).code == MAX_IN_A_ROW


# -- declared names ----------------------------------------------------------------------------------------------

def test_a_gate_naming_an_undeclared_action_is_refused_at_build():
    with pytest.raises(RuleError, match=r"declare_arival.*not a declared action"):
        Rules(harness="h", actions=("declare_arrival", "loc_arrival"), events=(),
              gates=(ChallengeGate("c", action="declare_arival", confirm="loc_arrival", words="x"),))
    with pytest.raises(RuleError, match="not a declared action or event"):
        build(challenge(void_on="colision"))
    with pytest.raises(RuleError, match="it is an event"):
        build(MaxInARow("m", action="collision", limit=1, words="x"))


def test_an_undeclared_name_is_refused_at_check_and_record():
    o = order(challenge())
    with pytest.raises(RuleError, match="not a declared action"):
        o.check(Call("arive"))
    with pytest.raises(RuleError, match="not a declared action or event"):
        o.record(Call("colision"))
    with pytest.raises(RuleError, match="events are recorded, not checked"):
        o.check(Call("collision"))


def test_recording_an_action_the_rules_refuse_is_the_harness_s_error():
    o = order(challenge())
    with pytest.raises(RuleError, match="carried out although the rules refuse it"):
        o.record(Call("arrive"))
    assert o.history == []


def test_names_are_plain_and_actions_and_events_are_apart():
    with pytest.raises(RuleError, match="plain names"):
        Rules(harness="h", actions=("Declare-Arrival",), gates=())
    with pytest.raises(RuleError, match="both an action and an event"):
        Rules(harness="h", actions=("a",), events=("a",), gates=())
    with pytest.raises(RuleError, match="actions"):
        Rules(harness="h", actions=(), gates=())


# -- deadlocks ------------------------------------------------------------------------------------------------------

def deadlocking_gates():
    return (SequenceGate("blocked_to_walker", after="blocked", allowed="walker_call", words="Walker first."),
            FixedSequence("blocked_recovery", trigger="blocked", steps=("back_off", "walker_call"),
                          words="{expected} next."))


def test_a_rule_set_that_can_deadlock_is_refused_at_build_with_the_way_there():
    with pytest.raises(RuleError, match=r"rules_deadlock: after \['blocked'\] the rules refuse every declared action"):
        build(*deadlocking_gates())


@pytest.mark.parametrize("gates, path", [
    ((SequenceGate("s", after="look", allowed="seen", words="x"),), "['look']"),        # only an event clears it
    ((MaxInARow("m", action=ACTIONS, limit=1, words="x"),), "['arrive']"),              # a whole-trip cap on everything
    ((ChallengeGate("c", action=ACTIONS[0], confirm="seen", words="x"),), "the start"),
])
def test_the_deadlock_search_finds_other_shapes(gates, path):
    actions = ACTIONS[:1] if isinstance(gates[0], ChallengeGate) else ACTIONS
    with pytest.raises(RuleError, match=RULES_DEADLOCK + ": after " + path.replace("[", r"\[").replace("]", r"\]")):
        build(*gates, actions=actions)


def test_a_deadlock_the_build_search_did_not_reach_is_raised_during_the_trip(monkeypatch):
    monkeypatch.setattr(rules_module, "MAX_STATES", 1)
    rules = build(*deadlocking_gates())
    assert not rules.reachability_checked
    o = rules.start()
    with pytest.raises(RulesDeadlock, match="not the model's") as caught:
        o.record(Call("blocked"))
    assert caught.value.code == RULES_DEADLOCK and isinstance(caught.value, RuleError)


def test_the_example_rule_sets_are_searched_completely():
    assert hm_rd_rules().reachability_checked and hm_lg_rules().reachability_checked
    assert invented_rules().reachability_checked


# -- words ----------------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("words", ["The view is {age:.0f} old.", "{max_age!r}", "{unit.upper}", "{unit[0]}",
                                   "{0}", "{}", "{max_age:{unit}}"])
def test_words_hold_bare_field_names_only(words):
    with pytest.raises(RuleError, match="bare field names"):
        FreshViews("f", action="forward", max_age=1, unit="steps", words=words)


def test_a_code_s_words_may_not_name_a_field_that_code_leaves_empty():
    with pytest.raises(RuleError, match=r"view_missing name 'age'"):
        FreshViews("f", action="forward", max_age=1, unit="steps", words="The view is {age} {unit} old.")
    with pytest.raises(RuleError, match=r"challenge_missing name 'voided_by'"):
        ChallengeGate("c", action="arrive", confirm="check", words="Voided by {voided_by}.")
    with pytest.raises(RuleError, match="bare field names"):
        MaxInARow("m", action="look", limit=2, words="{limit:s}")


ALL_FIELD_WORDS = {
    ChallengeGate: dict(action="arrive", confirm="check", void_on="step"),
    SequenceGate: dict(after="look", allowed="check"),
    FixedSequence: dict(trigger="collision", steps=("back_off", "turn")),
    FreshViews: dict(action="forward", max_age=1, unit="steps"),
    MaxInARow: dict(action="look", limit=1),
}


@pytest.mark.parametrize("gate", list(ALL_FIELD_WORDS), ids=lambda g: g.kind)
def test_every_code_of_every_gate_renders_every_field_it_fills(gate):
    """Each code's words name every field the code fills; the gate is driven into that code and the refusal is
    rendered from the trip's real values, so a field a code leaves empty would show."""
    kwargs = ALL_FIELD_WORDS[gate]
    words = {code: " ".join(f"{f}=<{{{f}}}>" for f in gate.code_fields[code]) for code in gate.codes}
    seen = {}
    drives = {
        CHALLENGE_MISSING: ([], Call("arrive")),
        CHALLENGE_VOIDED: ([Call("check"), Call("step")], Call("arrive")),
        SEQUENCE_VIOLATION: ([Call("look")], Call("step")),
        RECOVERY_SEQUENCE: ([Call("collision")], Call("step")),
        VIEW_MISSING: ([], Call("forward")),
        VIEW_STALE: ([], Call("forward", at=5, view_at=1)),
        VIEW_IN_FUTURE: ([], Call("forward", at=1, view_at=5)),
        MAX_IN_A_ROW: ([Call("look")], Call("look")),
    }
    for code in gate.codes:
        o = order(gate("g", words=words, **kwargs))
        before, call = drives[code]
        for c in before:
            o.record(c)
        v = o.check(call)
        assert v.code == code
        seen[code] = v.words
        assert all(f"{f}=<>" not in v.words for f in gate.code_fields[code]), v.words
    assert set(seen) == set(gate.codes)


def test_the_words_are_immutable_and_rules_hash():
    gate = challenge()
    with pytest.raises(TypeError):
        gate.words[CHALLENGE_MISSING] = "changed"          # a tuple of pairs, not a dict
    gate.words_by_code[CHALLENGE_MISSING] = "changed"      # a copy
    assert gate.words_by_code[CHALLENGE_MISSING] == "Confirm with {confirm} before you {action}."
    assert hash(hm_rd_rules()) == hash(hm_rd_rules()) and hm_rd_rules() in {hm_rd_rules()}


# -- combinations, verdicts, declaration errors ---------------------------------------------------------------------

def test_every_refusal_is_reported_in_declaration_order():
    o = order(fresh(), challenge(), MaxInARow("m", action="arrive", limit=1, words="once"))
    v = o.check(Call("forward", at=5, view_at=0))
    assert [r.code for r in v.refusals] == [VIEW_STALE]
    v = o.check(Call("arrive"))
    assert [r.rule for r in v.refusals] == ["confirm_first"]
    rec = v.to_record()
    assert rec == {"action": "arrive", "allowed": False, "refusals": [
        {"rule": "confirm_first", "code": CHALLENGE_MISSING, "action": "arrive",
         "words": "Confirm with check before you arrive."}]}
    json.dumps(rec)


def test_two_refusals_join_their_words():
    o = order(SequenceGate("s", after="look", allowed="check", words="A."), challenge(words="B."))
    o.record(Call("look"))
    v = o.check(Call("arrive"))
    assert v.words == "A.\nB." and v.code == SEQUENCE_VIOLATION and len(v.refusals) == 2


def test_an_allowed_verdict_has_no_code_and_no_words():
    v = order().check(Call("look"))
    assert v == Verdict("look") and v.allowed and v.code is None and v.words is None


@pytest.mark.parametrize("make, match", [
    (lambda: build(challenge(), challenge()), "unique"),
    (lambda: Rules(harness="", actions=("a",), gates=()), "harness"),
    (lambda: build("not a gate"), "not a gate"),
    (lambda: ChallengeGate("c", action="arrive", confirm="check", words="Use {model_words}."), "model_words"),
    (lambda: ChallengeGate("c", action="arrive", confirm="arrive", words="x"), "itself"),
    (lambda: ChallengeGate("c", action="arrive", confirm="check", void_on="check", words="x"), "void_on"),
    (lambda: ChallengeGate("c", action="arrive", confirm="check", words={CHALLENGE_MISSING: "x"}), "codes"),
    (lambda: ChallengeGate("c", action="", confirm="check", words="x"), "action"),
    (lambda: SequenceGate("s", after="a", allowed="b", words="  "), "empty"),
    (lambda: SequenceGate("s", after="a", allowed="b", words="{"), "format"),
    (lambda: MaxInARow("m", action="a", limit=0, words="x"), "limit"),
    (lambda: MaxInARow("m", action="a", limit=True, words="x"), "limit"),
    (lambda: MaxInARow("m", action="a", limit=1, reset_on="a", words="x"), "reset_on"),
    (lambda: FixedSequence("f", trigger="c", steps="back_off", words="x"), "steps"),
    (lambda: ChallengeGate("", action="a", confirm="b", words="x"), "rule id"),
    (lambda: ChallengeGate("Rule-1", action="a", confirm="b", words="x"), "rule id"),
])
def test_a_rule_set_that_cannot_be_declared_is_refused_when_built(make, match):
    with pytest.raises(RuleError, match=match):
        make()


def test_check_and_record_take_a_call():
    o = order()
    with pytest.raises(TypeError):
        o.check("arrive")
    with pytest.raises(TypeError):
        o.record("arrive")


def test_the_codes_are_the_mechanism_s_and_distinct():
    assert len(set(CODES)) == len(CODES) == 8 and RULES_DEADLOCK not in CODES


# -- the rule set as data -------------------------------------------------------------------------------------------

def test_a_rule_set_round_trips_through_json_and_its_hash_names_it():
    rules = hm_rd_rules()
    data = json.loads(json.dumps(rules.to_dict(), allow_nan=False))
    again = Rules.from_dict(data)
    assert again == rules and again.sha256() == rules.sha256() and len(rules.sha256()) == 64
    data["gates"][0]["words"][CHALLENGE_MISSING] += "!"
    assert Rules.from_dict(data).sha256() != rules.sha256()


def base_data(**over):
    data = {"schema": RULES_SCHEMA, "harness": "h", "actions": ["a"], "events": [], "gates": []}
    data.update(over)
    return data


@pytest.mark.parametrize("data, match", [
    (base_data(schema="other"), "schema"),
    (base_data(gates=[{"gate": "nope", "rule": "r"}]), "unknown gate"),
    (base_data(gates=[{"gate": "max_in_a_row", "rule": "r", "action": "a", "limit": 1, "words": "x", "extra": 1}]),
     "extra"),
    (base_data(notes="hello"), r"unknown \['notes'\]"),
    ({k: v for k, v in base_data().items() if k != "events"}, r"missing \['events'\]"),
])
def test_a_rule_set_from_data_refuses_what_it_does_not_know(data, match):
    with pytest.raises(RuleError, match=match):
        Rules.from_dict(data)


# -- an example modelled on hm_rd's trip (tests only) ---------------------------------------------------------------

RD_ACTIONS = ("loc_start", "plan", "walker_call", "search_step", "approach_step", "jev_check", "loc_arrival",
              "loc_help", "declare_arrival")
RD_EVENTS = ("blocked", "walker_seen", "node_reached", "help")


def hm_rd_rules() -> Rules:
    """hm_rd's trip (harnesses/ours/hm_rd/src/hm_rd/trip.py) as rules: the arrival is declared only after an arrival
    LOC that says `arrived`, and any step, check, walker call or plan after it voids it; every walk step is taken on
    the capture of the step before it; a blocked step goes to the walker; an approach step is followed by a Jev check
    (or ends blocked). The search budget is the trip's: `max_search_steps` (40) search steps on one node, counted
    across the Jev check after every step and across walker calls that keep searching, until the walker reports the
    node seen (`continue/seen`), the node is reached, or a HELP restarts the search (trip.py: WalkState.search_steps
    and the reset points)."""
    return Rules(harness="hm_rd", actions=RD_ACTIONS, events=RD_EVENTS, gates=(
        ChallengeGate("rd_arrival_needs_loc", action="declare_arrival", confirm="loc_arrival",
                      confirm_outcomes=("arrived",),
                      void_on=("plan", "walker_call", "search_step", "approach_step", "jev_check", "blocked"),
                      words={CHALLENGE_MISSING: "An arrival is declared only after an arrival check says arrived.",
                             CHALLENGE_VOIDED: "The arrival check is no longer current ({voided_by} came after it)."}),
        FreshViews("rd_step_on_fresh_capture", action=("search_step", "approach_step"), max_age=1, unit="steps",
                   words={VIEW_MISSING: "No capture to step on.",
                          VIEW_STALE: "The capture is {age} {unit} old; step on the last one.",
                          VIEW_IN_FUTURE: "The capture is newer than the step."}),
        SequenceGate("rd_blocked_to_walker", after="blocked", allowed="walker_call",
                     words="A blocked step goes to the walker first."),
        SequenceGate("rd_approach_recheck", after="approach_step", allowed=("jev_check", "blocked"),
                     words="After an approach step the step check looks again."),
        MaxInARow("rd_search_budget", action="search_step", limit=40, reset_on=("walker_seen", "node_reached", "help"),
                  words="{limit} search steps without a sighting: ask for help."),
    ))


def test_hm_rd_example_a_trip_that_keeps_the_rules():
    o = hm_rd_rules().start()
    trip = [Call("loc_start"), Call("plan"), Call("walker_call"),
            Call("search_step", at=1, view_at=0), Call("jev_check"),
            Call("approach_step", at=2, view_at=1), Call("jev_check"),
            Call("approach_step", at=3, view_at=2), Call("blocked"), Call("walker_call"),
            Call("loc_arrival", outcome="arrived"), Call("declare_arrival")]
    for c in trip:
        assert c.name in RD_EVENTS or o.check(c).allowed, (c, o.check(c).to_record())
        o.record(c)


def test_hm_rd_example_refusals():
    o = hm_rd_rules().start()
    assert o.check(Call("declare_arrival")).code == CHALLENGE_MISSING
    o.record(Call("loc_arrival", outcome="not_arrived"))
    assert o.check(Call("declare_arrival")).code == CHALLENGE_MISSING     # the check said no
    o.record(Call("loc_arrival", outcome="arrived"))
    o.record(Call("walker_call"))
    v = o.check(Call("declare_arrival"))
    assert v.code == CHALLENGE_VOIDED and "walker_call came after it" in v.words
    assert o.check(Call("approach_step", at=9, view_at=7)).code == VIEW_STALE
    o.record(Call("approach_step", at=9, view_at=8))
    assert o.check(Call("approach_step", at=10, view_at=9)).code == SEQUENCE_VIOLATION
    o.record(Call("blocked"))
    assert o.check(Call("search_step", at=10, view_at=9)).words == "A blocked step goes to the walker first."


def test_hm_rd_example_search_budget_counts_across_the_checks_between_steps():
    """The real trip's shape: (search_step, jev_check) pairs, a walker call that keeps searching in between; the
    41st search step is refused, and a sighting restarts the budget."""
    o = hm_rd_rules().start()
    for i in range(40):
        assert o.submit(Call("search_step", at=i + 1, view_at=i)).allowed, i
        assert o.submit(Call("jev_check")).allowed
        if i == 19:
            assert o.submit(Call("walker_call")).allowed
    v = o.check(Call("search_step", at=41, view_at=40))
    assert (v.refusals[0].rule, v.words) == (
        "rd_search_budget", "40 search steps without a sighting: ask for help.")
    o.record(Call("walker_seen"))
    assert o.check(Call("search_step", at=41, view_at=40)).allowed


# -- an example modelled on hm_lg's trip, and invented examples (tests only) ----------------------------------------

LG_ACTIONS = ("navigator_guide", "walker_call", "destination_report", "navigator_reply", "end_trip")


def hm_lg_rules() -> Rules:
    """An example written from hm_lg's trip before round H (hm_lg 0.2.x) as rules: the destination report always goes
    to the navigator, and only a navigator REPLY with the verdict `arrived` to that report ends the trip. (The harness
    gives the reply the outcome `arrived` only when it answers the destination report at a goal node; any other report
    or call voids it.) It is a mechanism example only: since round H (2026-10-22) hm_lg declares its own rules in
    harnesses/ours/hm_lg/src/hm_lg/rules.py (tested in hm_lg's tests/test_arrival_gate.py), which this core suite does
    not import."""
    return Rules(harness="hm_lg", actions=LG_ACTIONS, events=(), gates=(
        SequenceGate("lg_destination_report", after="destination_report", allowed="navigator_reply",
                     words="The destination report goes to the navigator."),
        ChallengeGate("lg_arrival_needs_reply", action="end_trip", confirm="navigator_reply",
                      confirm_outcomes=("arrived",), void_on=("walker_call", "destination_report"),
                      words="Only the navigator's arrived reply ends the trip."),
    ))


def test_hm_lg_example():
    o = hm_lg_rules().start()
    for c in [Call("navigator_guide"), Call("walker_call"), Call("destination_report"),
              Call("navigator_reply", outcome="arrived"), Call("end_trip")]:
        assert o.submit(c).allowed, (c, o.check(c).to_record())
    o = hm_lg_rules().start()
    o.record(Call("destination_report"))
    assert o.check(Call("end_trip")).refusals[0].rule == "lg_destination_report"
    o.record(Call("navigator_reply", outcome="reroute"))
    assert o.check(Call("end_trip")).code == CHALLENGE_MISSING


INV_ACTIONS = ("walker_call", "walk_leg", "back_off")
INV_EVENTS = ("collision",)


def invented_rules() -> Rules:
    """Invented examples a harness could declare; no harness has them (hm_lg has no collision recovery): after a
    collision the walker backs off and is asked again before any other leg; a leg is walked toward a view of the
    current stop."""
    return Rules(harness="invented_example", actions=INV_ACTIONS, events=INV_EVENTS, gates=(
        FreshViews("example_leg_on_this_stop", action="walk_leg", max_age=0, unit="stops",
                   words={VIEW_MISSING: "The leg needs a view of this stop.",
                          VIEW_STALE: "The leg's target is a view of this stop, not of stop {age} ago.",
                          VIEW_IN_FUTURE: "The view is from a later stop."}),
        FixedSequence("example_collision_recovery", trigger="collision", steps=("back_off", "walker_call"),
                      words="After a collision: {remaining}."),
    ))


def test_invented_example():
    o = invented_rules().start()
    for c in [Call("walker_call"), Call("walk_leg", at=1, view_at=1), Call("collision"), Call("back_off"),
              Call("walker_call"), Call("walk_leg", at=2, view_at=2)]:
        assert c.name in INV_EVENTS or o.check(c).allowed, (c, o.check(c).to_record())
        o.record(c)
    o = invented_rules().start()
    assert o.check(Call("walk_leg", at=3, view_at=2)).words == \
        "The leg's target is a view of this stop, not of stop 1 ago."
    o.record(Call("collision"))
    assert o.check(Call("walk_leg", at=3, view_at=3)).words == "After a collision: back_off, walker_call."


def test_the_harnesses_keep_their_own_rules():
    rd, lg = hm_rd_rules(), hm_lg_rules()
    assert not set(rd.ids) & set(lg.ids) and rd.sha256() != lg.sha256()
