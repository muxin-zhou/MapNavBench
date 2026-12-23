"""The harnesses the runner finds and the one builder of their commands: each case of data/design_contract.json
(a runner-level request, the run it resolves and the method command, written by pin_design_contract.py), every CLI
role's executable in every harness's command, the roles' model rules, the options each harness checks itself, each
design's pending event kinds and the shared episode constants."""
import dataclasses
import json
import re
import sys
from pathlib import Path

import pytest

from mapnav_agent import tools as T
from mapnav_runner import designs, episode, machine, truth
from mapnav_runner.paths import harness_folders

import pin_design_contract as pin

GOLDEN = json.loads(pin.GOLDEN.read_text())
REQUEST = pin.REQUEST_TEXT


def _json(value):
    return json.loads(json.dumps(value))


@pytest.mark.parametrize("case", GOLDEN["cases"], ids=lambda c: c["id"])
def test_each_case_gets_its_pinned_run_and_command(case):
    resolved, command = pin.build(case["design"], case["request"])
    assert _json(resolved) == case["resolved"]
    assert command == case["command"]


def test_the_pinned_cases_are_the_generator_s():
    """The file holds exactly the requests pin_design_contract.py lists (re-pin after changing them)."""
    assert [(c["id"], c["design"], c["request"]) for c in GOLDEN["cases"]] == [
        (case_id, name, _json(request)) for case_id, name, request in pin.CASES]


@pytest.mark.parametrize("name", pin.PINNED)
def test_the_cases_cover_every_executable_option_value_and_budgets(name):
    design, cases = designs.get(name), [c for c in GOLDEN["cases"] if c["design"] == name]
    cli_roles = {r.name for r in design.roles if r.cli}
    assert any(set(c["request"]["executables"]) == cli_roles for c in cases)      # every CLI role's at once
    assert any(c["request"]["budgets"] for c in cases)
    for option in design.options:
        seen = {c["resolved"]["options"][option.name] for c in cases}
        if option.reaches == "cameras":            # a camera option: "all" and some list of the default rig's ids
            assert set(option.values) < seen, option.name
        else:          # a value behind a gate is refused at planning while its switch is off
            assert seen == set(option.values) - gated_values(option.name), option.name


def gated_values(option: str) -> set:
    """The values of an option a run cannot be planned with while their switch is off (MAINTAINING 9.3): mip_nav's map_text list and
    list_xy (the working map's gate, P30), its working_map on (that gate and the loop's, P30) and its working_map graph (the owned
    map's alone: a case plans it on map_text parse, the default, which passes no list's gate; P31, G3): one option can have a gate per
    value. All three switches are on (fw-35, fw-36), so none is gated and a case plans each; open_door's yes is not gated either: its
    words are approved (fw-32). mip_nav's position tracked is gated by the tracked position's switch (P35), on since fw-38: a case of
    its own plans it (mip_nav-position-tracked). Its odometry line is gated by its own switch (round 3 T3), on since fw-40: cases of
    their own plan it, alone and with the tracked position (mip_nav-odometry-line, mip_nav-odometry-line-position-tracked). Its
    go_to point is gated by its own switch (round 3 T5), on since fw-42: cases of their own plan it, alone, with the tracked position
    and with the odometry line (mip_nav-go-to-point, mip_nav-go-to-point-position-tracked, mip_nav-go-to-point-odometry-line). Its
    arrival_mark depth is gated by its own switch (round 3 T8), on since fw-45: cases of their own plan it, alone and with go_to point
    (mip_nav-arrival-mark-depth, mip_nav-arrival-mark-depth-go-to-point). Its map_gap stated and stated_reading are gated by their own
    switch (round 3 T12), on since fw-47: cases of their own plan each, alone and with arrival_mark depth (mip_nav-map-gap-stated,
    mip_nav-map-gap-stated-reading, mip_nav-map-gap-stated-arrival-mark-depth, mip_nav-map-gap-stated-reading-arrival-mark-depth). Its
    trip_rules told is gated by its own switch (round 3 T22), closed: no case plans it until the owner's yes opens it (then a case of
    its own is added to pin_design_contract.py and the file re-pinned). Its route_form drawn, suggested and checkpoints (Stage 2 Phase
    0.5's arms) are gated by their own switch, on since O107: cases of their own plan each in the start-and-route row
    (mip_nav-oracle-start-route-route-form-drawn, -suggested, -checkpoints). W6's two tools are gated by switches of their own:
    the odometry tool (odometry tool) closed, so that no case plans it until its words are approved (then a case of its own is
    added and the file re-pinned); ask_where (1, 2, 3, in the row oracle-ask-where) on since fw-65 (decided by the lead of the
    repair): cases of their own plan each (mip_nav-oracle-ask-where-1, -2, -3)."""
    # The localizer cells (Stage 2 Phase 3) are gated by their own switch, on since O108: cases of their own plan each.
    from mip_nav import trip as mip_trip
    gates = {"cell": ((mip_trip.LOCALIZER_WORDS_APPROVED, {"map2world_loc_vo", "map2world_loc_vo_mvl"}),),
             "map_text": ((T.WORKING_MAP_WORDS_APPROVED, {"list", "list_xy"}),),
             "working_map": ((T.WORKING_MAP_WORDS_APPROVED and T.WORKING_MAP_LOOP_WORDS_APPROVED, {"on"}),
                             (T.WORKING_GRAPH_WORDS_APPROVED, {"graph"})),
             "position": ((T.TRACKED_POSITION_WORDS_APPROVED, {"tracked"}),),
             "odometry": ((T.ODOMETRY_WORDS_APPROVED, {"line"}),
                          (T.ODOMETRY_WORDS_APPROVED and T.ODOMETRY_TOOL_WORDS_APPROVED, {"tool"})),     # W6: the odometry tool
             "ask_where": ((T.ASK_WHERE_WORDS_APPROVED, {"1", "2", "3"}),),                            # W6: the ask_where tool
             "go_to": ((T.GO_TO_WORDS_APPROVED, {"point"}),),
             "arrival_mark": ((T.ARRIVAL_MARK_WORDS_APPROVED, {"depth"}),),
             "map_gap": ((T.MAP_GAP_WORDS_APPROVED, {"stated", "stated_reading"}),),
             "trip_rules": ((T.TRIP_RULES_WORDS_APPROVED, {"told"}),),
             "route_form": ((T.ROUTE_FORM_WORDS_APPROVED, {"drawn", "suggested", "checkpoints"}),)}
    return set().union(*(values for approved, values in gates.get(option, ()) if not approved))


@pytest.mark.parametrize("list_gate, graph_gate", [(False, False), (False, True), (True, False), (True, True)])
def test_the_gated_values_are_the_gates_a_plan_asks(monkeypatch, list_gate, graph_gate):
    """gated_values against the gates themselves, each switch patched in this process: map_text list and list_xy are gated
    exactly while the list's words are refused (``working_map_offer_problems``), and working_map graph exactly while the owned
    map's are (``working_graph_offer_problems``; a graph run on map_text parse, the default, passes no list's gate: P31 G3)."""
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", list_gate)
    monkeypatch.setattr(T, "WORKING_GRAPH_WORDS_APPROVED", graph_gate)
    assert ({"list", "list_xy"} <= gated_values("map_text")) == bool(T.working_map_offer_problems()) == (not list_gate)
    assert ("graph" in gated_values("working_map")) == bool(T.working_graph_offer_problems()) == (not graph_gate)


@pytest.mark.parametrize("tracked_gate", [False, True])
def test_position_tracked_is_gated_exactly_while_its_switch_is_off(monkeypatch, tracked_gate):
    """P35: gated_values names position tracked exactly while the tracked position's words are refused
    (``tracked_position_offer_problems``); unpatched, the switch is on (the owner's yes for test rows, fw-38), so no value is gated
    and the cases must plan tracked (test_the_cases_cover_every_executable_option_value_and_budgets)."""
    assert T.TRACKED_POSITION_WORDS_APPROVED is True and gated_values("position") == set()
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", tracked_gate)
    assert ("tracked" in gated_values("position")) == bool(T.tracked_position_offer_problems()) == (not tracked_gate)


@pytest.mark.parametrize("go_to_gate", [False, True])
def test_go_to_point_is_gated_exactly_while_its_switch_is_off(monkeypatch, go_to_gate):
    """Round 3 T5: gated_values names go_to point exactly while the go_to action's words are refused (``go_to_offer_problems``);
    unpatched, the switch is on (the owner's yes for test rows, fw-42), so no value is gated and the cases must plan point
    (test_the_cases_cover_every_executable_option_value_and_budgets)."""
    assert T.GO_TO_WORDS_APPROVED is True and gated_values("go_to") == set()
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", go_to_gate)
    assert ("point" in gated_values("go_to")) == bool(T.go_to_offer_problems()) == (not go_to_gate)


@pytest.mark.parametrize("arrival_mark_gate", [False, True])
def test_arrival_mark_depth_is_gated_exactly_while_its_switch_is_off(monkeypatch, arrival_mark_gate):
    """Round 3 T8: gated_values names arrival_mark depth exactly while the measured arrival's words are refused
    (``arrival_mark_offer_problems``); unpatched, the switch is on (the owner's yes for test rows, fw-45), so no value is gated and the
    cases must plan depth (test_the_cases_cover_every_executable_option_value_and_budgets)."""
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True and gated_values("arrival_mark") == set()
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", arrival_mark_gate)
    assert ("depth" in gated_values("arrival_mark")) == bool(T.arrival_mark_offer_problems()) == (not arrival_mark_gate)


@pytest.mark.parametrize("map_gap_gate", [False, True])
def test_map_gap_is_gated_exactly_while_its_switch_is_off(monkeypatch, map_gap_gate):
    """Round 3 T12: gated_values names map_gap stated and stated_reading exactly while the map gap's words are refused
    (``map_gap_offer_problems``); unpatched, the switch is on (the owner's yes for test rows, fw-47), so no value is gated and the
    cases must plan both (test_the_cases_cover_every_executable_option_value_and_budgets)."""
    assert T.MAP_GAP_WORDS_APPROVED is True and gated_values("map_gap") == set()
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", map_gap_gate)
    assert (gated_values("map_gap") == {"stated", "stated_reading"}) == bool(T.map_gap_offer_problems()) == (not map_gap_gate)
    assert gated_values("map_gap") in (set(), {"stated", "stated_reading"})


@pytest.mark.parametrize("trip_rules_gate", [False, True])
def test_trip_rules_told_is_gated_exactly_while_its_switch_is_off(monkeypatch, trip_rules_gate):
    """Round 3 T22: gated_values names trip_rules told exactly while the trip rules' words are refused (``trip_rules_offer_problems``);
    unpatched, the switch is closed (nobody has approved the words), so told is gated and no case may plan it
    (test_the_cases_cover_every_executable_option_value_and_budgets)."""
    assert T.TRIP_RULES_WORDS_APPROVED is False and gated_values("trip_rules") == {"told"}
    monkeypatch.setattr(T, "TRIP_RULES_WORDS_APPROVED", trip_rules_gate)
    assert (gated_values("trip_rules") == {"told"}) == bool(T.trip_rules_offer_problems()) == (not trip_rules_gate)


@pytest.mark.parametrize("odometry_gate", [False, True])
def test_odometry_line_is_gated_exactly_while_its_switch_is_off(monkeypatch, odometry_gate):
    """Round 3 T3: gated_values names odometry line exactly while the odometry line's words are refused (``odometry_offer_problems``);
    unpatched, the switch is on (the owner's yes for test rows, fw-40), so line is not gated and the cases must plan it
    (test_the_cases_cover_every_executable_option_value_and_budgets). The odometry tool (W6) is gated exactly while its words are
    refused (``odometry_tool_offer_problems``: its own switch, closed, and the line's)."""
    assert T.ODOMETRY_WORDS_APPROVED is True and T.ODOMETRY_TOOL_WORDS_APPROVED is False and gated_values("odometry") == {"tool"}
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", odometry_gate)
    assert ("line" in gated_values("odometry")) == bool(T.odometry_offer_problems()) == (not odometry_gate)
    assert ("tool" in gated_values("odometry")) == bool(T.odometry_tool_offer_problems())
    monkeypatch.setattr(T, "ODOMETRY_TOOL_WORDS_APPROVED", True)
    assert ("tool" in gated_values("odometry")) == bool(T.odometry_tool_offer_problems()) == (not odometry_gate)


def test_every_design_takes_the_benchmark_caps_by_one_list_of_names():
    """The cap table's names (mapnav_eval, the protocol's home) are the agent core's (which never imports it), and every
    design's navigate takes them (its describe's caps); some case changes a cap, one the walk cap. Each case resolves
    its episode's cap table with its changes over it, the walk cap's rule the table's unless the case gives the walk
    cap, and its command tells the method every cap but the walk cap, which it holds null (owner decision O31)."""
    from mapnav_agent.config import CAP_FIELDS
    from mapnav_eval.run_config import CAP_NAMES, WALK_CAP_RULE, table_caps
    table = table_caps(truth.episode(pin.EPISODE)["ref_length_m"])
    assert CAP_FIELDS == CAP_NAMES == tuple(table)
    for design in designs.DESIGNS_BY_NAME.values():
        assert design.caps == CAP_NAMES, design.name
        assert design.describe()["caps"] == list(CAP_NAMES)
    assert any(c["request"].get("caps") for c in GOLDEN["cases"])
    assert any("max_walk_m" in c["request"].get("caps", {}) for c in GOLDEN["cases"])
    for c in GOLDEN["cases"]:
        given = c["request"].get("caps", {})
        assert c["resolved"]["caps"] == {**table, **given}, c["id"]
        assert c["resolved"]["walk_cap_rule"] == (None if "max_walk_m" in given else WALK_CAP_RULE), c["id"]
        told = json.loads(c["command"][c["command"].index("--caps") + 1])
        assert told == {**c["resolved"]["caps"], "max_walk_m": None}, c["id"]


def test_a_hand_runs_ledger_defaults_restate_the_cap_table():
    """A run without caps (a hand run) keeps the run ledger's defaults (``mapnav_toolkit.runtime.BudgetLimits``),
    whose wall time and model calls restate the cap table's (owner decision O42), as the toolkit never imports the
    evaluation side; it has no cost limit of its own, and its distance is a hand run's own bound (the table's walk cap
    is each episode's, owner decision O31)."""
    from mapnav_eval.run_config import COMPARISON_CAPS
    from mapnav_toolkit.runtime import BudgetLimits
    hand = BudgetLimits()
    assert hand.max_wall_s == COMPARISON_CAPS["max_wall_s"]
    assert hand.max_model_calls == COMPARISON_CAPS["max_model_calls"]
    assert hand.max_cost_usd is None and hand.max_distance_m == 700.0


def test_every_comparison_case_names_every_frontier_model():
    """A comparison case names the model of every CLI role (the runner refuses it otherwise); the diagnostic cases run
    the default frontier model unnamed. The pin's table of CLI roles and default model are the harnesses' own."""
    from mapnav_agent.gateways import DEFAULT_FRONTIER_MODEL
    assert pin.DEFAULT_FRONTIER == DEFAULT_FRONTIER_MODEL
    assert pin.CLI_ROLES == {name: tuple(r.name for r in designs.get(name).roles if r.cli) for name in pin.PINNED}
    for case in GOLDEN["cases"]:
        purpose = case["request"].get("purpose", "comparison")
        assert case["resolved"]["purpose"] == purpose
        named = {role for role, chosen in case["request"]["models"].items() if chosen.get("model")}
        assert (purpose == "comparison") == (set(pin.CLI_ROLES[case["design"]]) <= named), case["id"]
    assert {c["request"].get("purpose") for c in GOLDEN["cases"]} == {None, "diagnostic"}


@pytest.mark.parametrize("name", pin.PINNED)
def test_the_cases_run_every_decision_role_at_every_provider(name):
    from mapnav_toolkit.decisions import PROVIDERS
    design, cases = designs.get(name), [c for c in GOLDEN["cases"] if c["design"] == name]
    api_roles = [r for r in design.roles if not r.cli]
    if not api_roles:
        pytest.skip("no decision role: a reference bound calls no model, and mip_nav's Jev is a cell's tool (O85)")
    for role in api_roles:
        assert {c["resolved"]["models"][role.name]["backend"] for c in cases} == set(PROVIDERS), role.name


def test_a_run_offering_open_door_to_a_model_is_planned_and_never_pools_with_a_run_offering_none():
    """fw-32 (the owner's yes of 2026-11-10): mip_nav's open_door option is planned (the harness's own ``describe
    --check-options``, a subprocess, with the real code). The default does not change, and no row label is added: a run
    of open_door=yes has the main row's condition, but another configuration hash, so a row mixing the two is refused
    (``check_row``), never averaged (docs/DECISIONS.md "Pending review")."""
    specs = {value: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"),
                                      options={"open_door": value}) for value in ("no", "yes")}
    default = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"))
    assert specs["yes"].options["open_door"] == "yes" and default.options["open_door"] == "no"
    assert default.harness_config["config_sha256"] == specs["no"].harness_config["config_sha256"]
    assert specs["yes"].harness_config["config_sha256"] != specs["no"].harness_config["config_sha256"]
    assert episode.row_label(specs["yes"]) is None and episode.row_label(specs["no"]) is None


def test_planning_asks_no_door_gate_of_its_own_only_the_harness_s_check(monkeypatch):
    """``make_spec`` asks no door gate after the harness's own option check (the gate went with fw-32): what that check
    accepts is planned (mip_nav's, stubbed to accept any options), and what it refuses is refused with its reason."""
    assert not hasattr(episode, "door_gate_problem")
    monkeypatch.setattr(designs.Design, "resolve_options", lambda self, given: {**{o.name: o.values[0] for o in self.options}, **given})
    spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={"open_door": "yes"})
    assert spec.options["open_door"] == "yes"

    def refuse(self, given):
        raise episode.Refused("the harness's own check refuses it")
    monkeypatch.setattr(designs.Design, "resolve_options", refuse)
    with pytest.raises(episode.Refused, match="the harness's own check refuses it"):
        episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={"open_door": "yes"})


@pytest.mark.parametrize("options", ({"map_text": "list"}, {"map_text": "list_xy"}, {"map_text": "list", "working_map": "on"},
                                     {"map_text": "list_xy", "working_map": "on"}))
def test_planning_admits_the_map_as_a_list_and_the_working_map_and_a_parse_run_is_planned(options):
    """mip_nav's map_text list and list_xy and its working_map on (P30, approved for test rows: docs/DECISIONS.md fw-35): ``make_spec``
    (every runner path: run, dry run, diagnostic run, sweep) runs the harness's own option check, which asks the gates, in a process of
    its own; both are open by default, so the run is planned with its options. Control: parse and none are planned. The refusal while a
    switch is off is the harness's (mip_nav's test_map_list.py and test_working_map_run.py), in-process, since no patch reaches the
    check's own process."""
    for planned in ("parse", "none"):
        spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={"map_text": planned})
        assert spec.options["map_text"] == planned and spec.options["working_map"] == "off"
    assert T.WORKING_MAP_WORDS_APPROVED is True and T.WORKING_MAP_LOOP_WORDS_APPROVED is True
    spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    assert {name: spec.options[name] for name in options} == options


def test_a_list_run_is_a_row_of_its_own_that_never_pools_with_a_parse_or_none_run(monkeypatch):
    """Once the harness's check lets it through (stubbed here, as mip_nav's own does since fw-35): a list or list_xy run carries the
    row label "ablation map_text=list" (or list_xy), so its condition key (method, code, variant, row label) differs from a parse run's
    (no label) and a none run's: never pooled, paired only when a comparison is asked for it. Its map reader is the parse run's."""
    from mapnav_eval.score import CONDITION_KEY
    monkeypatch.setattr(designs.Design, "resolve_options", lambda self, given: {**{o.name: o.values[0] for o in self.options}, **given})
    specs = {value: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={"map_text": value})
             for value in ("parse", "none", "list", "list_xy")}
    labels = {value: episode.row_label(spec) for value, spec in specs.items()}
    assert labels == {"parse": None, "none": "ablation map_text=none", "list": "ablation map_text=list",
                      "list_xy": "ablation map_text=list_xy"}
    assert "row_label" in CONDITION_KEY and len(set(labels.values())) == 4
    design = designs.get("mip_nav")
    readers = {value: design.reads_map_parse_in(spec.options) for value, spec in specs.items()}
    assert readers == {"parse": True, "none": False, "list": True, "list_xy": True}


@pytest.mark.parametrize("name", pin.PINNED)
def test_every_cli_role_reaches_the_command_with_its_executable(name):
    design = designs.get(name)
    executables = {r.name: f"/opt/cli/{r.name}" for r in design.roles if r.cli}
    if not design.roles:
        pytest.skip("a reference bound calls no model")
    spec = episode.make_spec(name, pin.EPISODE, machine.Machine(), executables=executables, models=pin.named(name))
    assert spec.executables == executables and executables
    command = design.command(designs.MethodCall(
        python="python", map_path=pin.Path("/E/map.png"), request=REQUEST,
        level="L2", adapter_path=pin.Path("/T/inputs/adapter.json"), records=pin.Path("/T/method"),
        models=spec.models, budgets=spec.budgets, executables=spec.executables, options=spec.options,
        model_timeout_s=spec.model_timeout_s, start_pose_map=pin.START_POSE, caps=episode.method_caps(spec.caps),
        robot_card="/cards/go2_harness.json" if design.reads_card(spec.options) else None,
        episode={"episode_id": pin.EPISODE, "repeat": 0} if "episode" in design.inputs else None))
    pairs = list(zip(command, command[1:]))
    assert ("--caps", json.dumps(episode.method_caps(spec.caps), separators=(",", ":"))) in pairs
    for role in design.roles:
        if role.cli:
            assert (role.flag("option"), f"executable=/opt/cli/{role.name}") in pairs, role.name
            assert (role.flag("backend"), spec.models[role.name]["backend"]) in pairs, role.name
        assert (role.flag("model"), spec.models[role.name]["model"]) in pairs, role.name


def test_each_designs_pending_event_kinds_are_pinned():
    assert set(GOLDEN["pending_kinds"]) == set(pin.PINNED)
    for name in pin.PINNED:
        assert list(designs.get(name).pending_kinds) == GOLDEN["pending_kinds"][name]


def test_the_pinner_writes_the_pending_kinds_of_the_pinned_harnesses_only():
    """The pinner writes what this file pins: the pinned harnesses' pending kinds, never another harness found (it
    wrote every design's, so re-pinning added mapgpt, which this test file then refused; mapgpt is held to
    ./mapnav conformance instead)."""
    assert pin.pinned()["pending_kinds"] == GOLDEN["pending_kinds"]


def test_the_shared_episode_constants_are_pinned():
    """Among them the server's start: the runner's ready timeout, the start a site's shim keeps of it, and the longer
    start a scene source's stages allow (``start_allowance``: a GRScenes home's)."""
    from mapnav_eval.remote.shim import START_RESERVE_S
    from mapnav_eval.scenes.grscenes import START_ALLOWANCE
    from mapnav_eval.score import NEAREST_NODES_SHARE, START_CHECK_SHARE, ZONE_SCALES
    from mapnav_runner import lease, scoring, supervise
    constants = GOLDEN["constants"]
    assert constants == {
        "ZONE_SCALES": ZONE_SCALES, "C17_SUCCESS_M": scoring.C17_SUCCESS_M,
        "SETTLED_START_MAX_M": episode.SETTLED_START_MAX_M,
        "WATCHDOG_STALL_S": supervise.WATCHDOG_STALL_S, "WATCHDOG_MODEL_MARGIN_S": supervise.WATCHDOG_MODEL_MARGIN_S,
        "TRUTH_DUMP_TIMEOUT_S": lease.TRUTH_DUMP_TIMEOUT_S, "SERVER_READY_TIMEOUT_S": lease.SERVER_READY_TIMEOUT_S,
        "DEFAULT_MODEL_TIMEOUT_S": episode.DEFAULT_MODEL_TIMEOUT_S, "METHOD_STOP_WAIT_S": supervise.METHOD_STOP_WAIT_S,
        "POLL_S": supervise.POLL_S, "LIVENESS_SCAN_S": supervise.LIVENESS_SCAN_S, "START_CHECK_SHARE": START_CHECK_SHARE,
        "NEAREST_NODES_SHARE": NEAREST_NODES_SHARE,
        "METHOD_WALL_MARGIN_S": designs.METHOD_WALL_MARGIN_S, "START_RESERVE_S": START_RESERVE_S,
        "GRSCENES_START_ALLOWANCE_S": {kind: a["server_ready_s"] for kind, a in START_ALLOWANCE.items()}}


def test_the_designs_are_the_packages_found():
    """Every harnesses/ours/<name>/ (or harnesses/baselines/<name>/, harnesses/reference/<name>/) with a package of its name
    and a command is a harness; the ones these tests pin are found; the runner keeps nothing per harness but its
    name."""
    found = set(harness_folders())
    assert set(designs.DESIGNS_BY_NAME) == found and set(pin.PINNED) <= found
    assert pin.PINNED == ("mip_nav", "oracle_route", "random_walk")
    assert [f.name for f in dataclasses.fields(designs.Design)] == ["name"]


def test_every_harness_outside_the_pins_is_conformant():
    """A harness found that these tests do not pin (a third party's, a new baseline) is accepted by passing ./mapnav
    conformance (mapnav_runner.conformance), never by editing the pins; none today, so nothing runs here."""
    from mapnav_runner import conformance
    for name in sorted(set(designs.DESIGNS_BY_NAME) - set(pin.PINNED)):
        failed = [c.line() for c in conformance.check(name, log=lambda line: None) if c.status == "FAIL"]
        assert not failed, (name, failed)


def test_contracts_and_budgets_come_from_each_design():
    path, loaded = list(sys.path), set(sys.modules)
    assert designs.get("mip_nav").budget_defaults()["longest_walk_m"] == 20.0
    for design in designs.DESIGNS_BY_NAME.values():
        assert design.contract["design"] == design.name and design.summary
    assert sys.path == path and not {m for m in set(sys.modules) - loaded
                                     if m.split(".")[0] in designs.DESIGNS_BY_NAME}   # their own commands
    for name in designs.DESIGNS_BY_NAME:                                        # a cap's: one home, the caps
        assert "max_wall_s" not in designs.get(name).budget_defaults(), name
    with pytest.raises(ValueError, match="has no budget"):
        designs.get("mip_nav").check_budgets({"walker_stops": 40})
    assert {name: designs.get(name).settings for name in pin.PINNED} == {
        "mip_nav": ("U", "K", "oracle-pose", "oracle-start-route", "oracle-ask-where"), "oracle_route": ("oracle-route",),
        "random_walk": ("U", "K")}


def test_a_design_command_that_gives_no_answer_is_refused_in_one_line(monkeypatch, capsys):
    """A harness's describe that hangs past DESIGN_COMMAND_TIMEOUT_S is a refusal (ValueError), never a traceback."""
    import subprocess
    from mapnav_runner.__main__ import main

    def hung(cmd, **kw):
        raise subprocess.TimeoutExpired(cmd, kw["timeout"])
    monkeypatch.setattr(subprocess, "run", hung)
    designs._ask.cache_clear()                      # the answers this process kept: asked again, they hang
    assert main(["harnesses"]) == 2
    first = sorted(designs.DESIGNS_BY_NAME)[0]
    assert capsys.readouterr().err == f"refused: {first} describe: python -m {first} describe gave no answer in 60 s\n"


def test_roles_refuse_what_they_do_not_take():
    with pytest.raises(ValueError, match="backend 'gemini' is not one of"):
        designs.get("mip_nav").models({"navigator": {"backend": "gemini"}})
    with pytest.raises(ValueError, match="takes no effort"):
        designs.get("mapgpt").models({"blocked_check": {"effort": "high"}})
    with pytest.raises(ValueError, match="provider 'codex' is not one of"):
        designs.get("mapgpt").models({"blocked_check": {"backend": "codex"}})
    with pytest.raises(ValueError, match="model 'd1' runs on liquid, not on typesafe"):
        designs.get("mapgpt").models({"blocked_check": {"backend": "typesafe", "model": "d1"}})
    with pytest.raises(ValueError, match="has no jev model"):                  # the old role names are gone
        designs.get("mapgpt").models({"jev": {"model": "jev-1.13.0"}})
    with pytest.raises(ValueError, match="has no jev_vision model"):
        designs.get("mapgpt").models({"jev_vision": {"model": "jev-1.14.0"}})
    with pytest.raises(ValueError, match="has no walker model"):
        designs.get("mip_nav").models({"walker": {"model": "x"}})
    with pytest.raises(ValueError, match="model 'claude-x' runs on claude, not on codex"):
        designs.get("mip_nav").models({"navigator": {"backend": "codex", "model": "claude-x"}})
    with pytest.raises(ValueError, match="backend 'codex' needs a model of its own"):
        designs.get("mip_nav").models({"navigator": {"backend": "codex"}})
    with pytest.raises(ValueError, match="names no backend by its id"):
        designs.get("mip_nav").models({"navigator": {"model": "o5-pro"}})
    with pytest.raises(ValueError, match="option map_condition: 'loud' is not one of"):
        designs.get("mip_nav").resolve_options({"map_condition": "loud"})


def test_every_frontier_role_runs_the_shared_default_or_any_model_a_run_names():
    """Read from each harness's own describe (a process of its own): every CLI role's default is the framework's
    default frontier model (gateways.DEFAULT_FRONTIER_MODEL) on its family's backend, navigators at effort xhigh
    (owner, 2026-10-20); every CLI role takes every registered backend, a model by its family's backend
    or with its backend given."""
    from mapnav_agent.gateways import BACKENDS, DEFAULT_FRONTIER_MODEL, MODEL_FAMILIES, NO_EFFORT
    efforts = {"navigator": "xhigh"}
    seen = set()
    for design in designs.DESIGNS_BY_NAME.values():
        described = design.describe()["models"]
        for role in (r for r in design.roles if r.cli):
            seen.add(role.name)
            assert role.model is None and described[role.name]["backends"] == list(BACKENDS)
            assert design.models()[role.name] == {"model": DEFAULT_FRONTIER_MODEL, "backend": "claude",
                                                  "effort": efforts[role.name]}, (design.name, role.name)
            for prefix, family in MODEL_FAMILIES.items():
                gateway = BACKENDS[family.backend]
                model = gateway.models[0] if gateway.models else f"{prefix}x"      # its own ids, if it holds to some
                effort = "medium" if gateway.takes_effort else NO_EFFORT
                chosen = design.models({role.name: {"model": model, "effort": effort}})[role.name]
                assert chosen == {"model": model, "backend": family.backend, "effort": effort}
            for backend in BACKENDS:
                model = BACKENDS[backend].models[0] if BACKENDS[backend].models else "own"
                assert design.models({role.name: {"model": model, "backend": backend}})[role.name]["backend"] == backend
    assert seen == set(efforts)


def test_every_decision_role_runs_its_default_or_any_decision_model_a_run_names():
    """Read from each harness's own describe: the blocked check (every harness with a model role but mip_nav, whose
    blocked check calls no model: the rule check, RuleBlockedCheck go_around, as the reference bounds') runs Jev 1.13 at
    TypeSafe, unless the run names another decision model: at the provider
    its id names, or the one given (any of decisions.PROVIDERS)."""
    from mapnav_toolkit.decisions import DECISION_FAMILIES, PROVIDERS
    defaults = {"blocked_check": "jev-1.13.0"}
    seen = {}
    for design in designs.DESIGNS_BY_NAME.values():
        described = design.describe()["models"]
        for role in (r for r in design.roles if not r.cli):
            seen.setdefault(role.name, set()).add(design.name)
            assert described[role.name]["backends"] == list(PROVIDERS) and "effort" not in described[role.name]
            assert design.models()[role.name] == {"model": defaults[role.name], "backend": "typesafe"}
            for family, provider in DECISION_FAMILIES.items():
                for model in (family, f"{family}-x"):
                    assert design.models({role.name: {"model": model}})[role.name] == {"model": model,
                                                                                      "backend": provider}
            for provider in PROVIDERS:
                assert design.models({role.name: {"model": "own", "backend": provider}})[role.name] == {
                    "model": "own", "backend": provider}
    rule_check = {"mip_nav"}       # the model-calling harness whose blocked check calls no model
    assert seen == {"blocked_check": {n for n, d in designs.DESIGNS_BY_NAME.items() if d.roles} - rule_check}
    assert all(designs.get(n).roles and "blocked_check" not in designs.get(n).models() for n in rule_check)
    assert designs.default_providers() == ["typesafe"]


def test_the_reference_bounds_call_no_model():
    """harnesses/reference/: no role (no model, no backend, no key a run needs: default_providers counts none of theirs),
    no pending kind; the oracle row's channels and inputs, the random walk's seed."""
    for name in ("oracle_route", "random_walk"):
        design = designs.get(name)
        assert design.roles == () and design.models() == {} and design.pending_kinds == ()
        assert design.folder.parent.name == "reference"
    assert designs.get("oracle_route").oracle_channels == ("pose", "map")
    assert designs.get("oracle_route").inputs == ("oracle",) and designs.get("random_walk").inputs == (
        "start_pose_map", "seed")
    assert designs.get("random_walk").oracle_channels == () and "oracle_channels" not in designs.get("mapgpt").describe()


def test_only_a_harness_that_reads_no_map_is_map_free():
    """MapGPT (row A) and the random walk read no map, so setting U has no start check for them (not applicable,
    mapnav_runner.gate); every harness that reads the map, ours and the oracle row, is not map-free, and none declares
    it (a harness that declares nothing reads the map: the check is never dropped by omission)."""
    found = {name: designs.get(name).map_free for name in designs.DESIGNS_BY_NAME}
    assert {k: found[k] for k in ("mip_nav", "oracle_route", "random_walk", "mapgpt")} == {
        "mip_nav": False, "oracle_route": False, "random_walk": True, "mapgpt": True}
    assert designs.get("mapgpt").settings == ("U", "K") and designs.get("mapgpt").describe()["map_free"] is True
    assert "map_free" not in designs.get("oracle_route").contract
    assert designs.get("oracle_route").describe()["map_free"] is False
    assert designs.get("mapgpt").inputs_used("U") == {"map": False, "start_pose": False}
    # handed the start pose in K (every K harness takes it) and leaving it unread, as the raw map (round V)
    assert designs.get("mapgpt").inputs_used("K") == {"map": False, "start_pose": False}
    assert designs.get("random_walk").inputs_used("K") == {"map": False, "start_pose": False}
    assert designs.get("oracle_route").inputs_used("oracle-route") == {"map": True, "start_pose": True}
    # mip_nav reads the map unless a run withholds it (its map_free_option): such a run is a map-free run
    nav = designs.get("mip_nav")
    assert found["mip_nav"] is False and nav.map_free_option == ("map_condition", "withheld")
    assert nav.inputs_used("K") == {"map": True, "start_pose": True}
    assert nav.inputs_used("K", {"map_condition": "withheld"}) == {"map": False, "start_pose": False}
    assert nav.inputs_used("U") == {"map": True, "start_pose": False}       # its oracle row's channel: that row's
    assert nav.inputs_used("oracle-pose") == {"map": True, "start_pose": True}
    assert [n for n in designs.DESIGNS_BY_NAME if designs.get(n).map_free_option] == ["mip_nav"]
    # and a run of it can show a white map in place of the map (its blank_map_option, O40): a map run otherwise
    assert nav.blank_map_option == ("map_condition", "blank") and nav.describe()["blank_map_option"] == [
        "map_condition", "blank"]
    assert [nav.blank_map_in(o) for o in (None, {"map_condition": "shown"}, {"map_condition": "blank"},
                                              {"map_condition": "withheld"})] == [False, False, True, False]
    assert nav.inputs_used("U", {"map_condition": "blank"}) == {"map": True, "start_pose": False}
    assert [n for n in designs.DESIGNS_BY_NAME if designs.get(n).blank_map_option] == ["mip_nav"]


@pytest.mark.parametrize("contract, words", [
    ({"localization_free": True, "roles": [{"name": "navigator", "sees": ["request", "map_image", "harness_route"]}]},
     "declares localization_free, but its role 'navigator' is shown 'harness_route', which names the map's places"),
    ({"localization_free": True, "roles": [{"name": "navigator", "sees": ["request", "tool_result:you_are_here"]}],
      "tools": {"navigator": ["you_are_here"]}},
     "its role 'navigator' is shown 'tool_result:you_are_here', the result of a tool made from the map's parse "
     "(routes, you_are_here, map); its role 'navigator' is offered the tool 'you_are_here', made from the map's parse"),
    ({"localization_free": True, "map_free": True, "roles": []}, "it declares map_free too"),
    ({"localization_free": "yes", "roles": []}, "localization_free is true or false, not 'yes'"),
])
def test_the_runner_does_not_take_a_localization_free_declaration_on_trust(contract, words):
    """The evaluation side asks the declaration again (designs.Design.localization_free): a harness whose roles are
    shown a route on the map, or a parse tool's result, or are offered such a tool, cannot be localization-free, so it
    cannot escape setting U's start check; nor can a map-free one declare it too. Its own parse does not stop it (owner
    decision O70): it still has no way to name a place."""
    class Declared(designs.Design):
        @property
        def contract(self):
            return {"design": "declared", "settings": ["U"], "inputs": [], "options": [], **contract}
    with pytest.raises(ValueError, match=re.escape(words)):
        Declared("declared").localization_free

    class Silent(designs.Design):
        @property
        def contract(self):
            return {"design": "silent", "settings": ["U"], "inputs": [], "options": [],
                    "roles": [{"name": "navigator", "sees": ["request", "map_image"]}]}
    assert Silent("silent").localization_free is False                # names places: the start check applies

    class PlaceFree(designs.Design):
        @property
        def contract(self):
            return {"design": "place_free", "settings": ["U"], "inputs": [], "options": [], "localization_free": True,
                    "roles": [{"name": "navigator", "sees": ["request", "map_image", "map_text"]}]}
    assert PlaceFree("place_free").localization_free is True and PlaceFree("place_free").place_free_in({}) is True


def test_only_the_harnesses_that_read_a_parse_of_the_map_demand_one():
    """The owner's choice (a), 28 Oct: a harness declares that it reads no parse of the map (``reads_map_parse``
    false, mapnav_agent.config.Contract), and its map-reading stage then reads none; a harness that declares nothing
    reads one. mip_nav reads its own parse after the map (owner decision O70; its map-reading stage, P24); MapGPT, which
    reads no map, and the reference bounds read none (since P24 no run is handed a parse it does not read)."""
    found = {name: designs.get(name).contract.get("reads_map_parse", True) for name in designs.DESIGNS_BY_NAME}
    assert {k: found[k] for k in ("mapgpt", "oracle_route", "random_walk", "mip_nav")} == {
        "mapgpt": False, "oracle_route": False, "random_walk": False, "mip_nav": True}
    # and a run of mip_nav that shows no map reads none, as its own preflight asks; a map-free harness with no such
    # option is as it was (owner decision O70)
    nav = designs.get("mip_nav")
    assert [nav.reads_map_parse_in(o) for o in (None, {}, {"map_condition": "shown"}, {"map_condition": "blank"},
                                                    {"map_condition": "withheld"})] == [True, True, True, False, False]
    assert designs.get("mapgpt").reads_map_parse_in() is False
    assert designs.get("random_walk").reads_map_parse_in() is False


@pytest.mark.parametrize("contract, words", [
    ({"map_free": True, "inputs": ["level"], "roles": [{"name": "navigator", "sees": ["request", "map_image"]}]},
     "declares map_free, but its role 'navigator' is shown 'map_image', made from the map or placed on it; it takes "
     "the input 'level', about the map"),
    ({"map_free": True, "inputs": [], "roles": [{"name": "walker", "sees": ["harness_route"]}]},
     "its role 'walker' is shown 'harness_route'"),
    ({"map_free": True, "inputs": [], "roles": [{"name": "navigator", "sees": ["request", "tool_result:routes"]}],
      "tools": {"navigator": ["routes"]}},                  # round V: a tool made from the map (config.MAP_TOOLS)
     "its role 'navigator' is shown 'tool_result:routes', the result of a tool made from the map (routes, "
     "you_are_here, map); its role 'navigator' is offered the tool 'routes', made from the map"),
    ({"map_free": "yes", "inputs": [], "roles": []}, "map_free is true or false, not 'yes'"),
    ({"map_free": 1, "inputs": [], "roles": []}, "map_free is true or false, not 1"),
])
def test_the_runner_does_not_take_a_map_free_declaration_on_trust(contract, words):
    """The evaluation side asks the declaration again (designs.Design.map_free): a harness whose roles are shown the
    map or that takes an input about it cannot be map-free, so it cannot escape setting U's start check, and a
    declaration that is not a boolean is refused; the runner refuses such a run before anything starts."""
    class Declared(designs.Design):
        @property
        def contract(self):
            return {"design": "declared", "settings": ["U"], **contract}
    with pytest.raises(ValueError, match=words.replace("(", r"\(").replace(")", r"\)")):
        Declared("declared").map_free
    undeclared = {**contract, "map_free": False}

    class Silent(designs.Design):
        @property
        def contract(self):
            return {"design": "silent", "settings": ["U"], **undeclared}
    assert Silent("silent").map_free is False                    # reads the map: the start check applies


MAP_OPTION = {"name": "map", "flag": "--map-condition", "help": "", "values": ["shown", "withheld"], "reaches": "value"}


@pytest.mark.parametrize("change, words", [
    ({}, None),
    ({"map_free_option": ["map", "shown"]}, "not one of the option's values but its default"),
    ({"map_free_option": ["view", "withheld"]}, "'view' is not one of its options"),
    ({"map_free_option": "withheld"}, "it is (an option's name, one of its values)"),
    ({"map_free": True}, "the harness declares map_free"),
    ({"roles": [{"name": "navigator", "sees": ["request", "map_image", "tool_result:*"]}]},
     "a run that chooses it would read the map: its role 'navigator' is shown 'tool_result:*'"),
    ({"inputs": ["level"]}, "a run that chooses it would read the map: it takes the input 'level', about the map"),
])
def test_a_run_that_chooses_the_map_free_option_reads_no_map(change, words):
    """A harness that runs with or without the map (its contract's ``map_free_option``, mip_nav's
    ("map_condition", "withheld")): the runner asks the declaration again (``Design.map_free_option``, as it asks ``map_free``), and a run
    that chooses that value is a map-free run (``map_free_in`` its resolved options): its inputs used, setting U's start
    check and the breach check after the trip are a map-free harness's; a run that does not choose it reads the map."""
    contract = {"design": "both", "settings": ["U", "K"], "map_free": False, "inputs": ["start_pose_map"],
                "options": [MAP_OPTION], "tools": {"navigator": ["observe", "step"]},
                "roles": [{"name": "navigator", "sees": ["request", "map_image", "start_pose", "rgb:*",
                                                         "tool_result:observe"]}],
                "map_free_option": ["map", "withheld"], **change}

    class Both(designs.Design):
        @property
        def contract(self):
            return contract
    both = Both("both")
    if words is not None:
        with pytest.raises(ValueError, match=re.escape(words)):
            both.map_free_option
        return
    assert both.map_free is False and both.map_free_option == ("map", "withheld")
    assert [both.map_free_in(o) for o in (None, {}, {"map": "shown"}, {"map": "withheld"})] == [
        False, False, False, True]
    assert both.inputs_used("K") == both.inputs_used("K", {"map": "shown"}) == {"map": True, "start_pose": True}
    assert both.inputs_used("K", {"map": "withheld"}) == {"map": False, "start_pose": False}
    assert both.map_free_words({"map": "withheld"}) == "the run chooses map=withheld, the harness's map_free_option"
    assert episode.start_check_plan(both, "U", {"map": "withheld"}).startswith("not_applicable")
    assert episode.start_check_plan(both, "U", {"map": "shown"}).startswith("live init gate")


def test_a_harness_with_an_oracle_row_beside_u_and_k_gets_its_socket_in_that_row_alone():
    """Its runs in U and K are built as a harness of U and K's: no socket, no pose read (``inputs_used``), and its
    map-free option reads as such a harness's; its oracle row's command holds the socket (``Design.command``), and a
    harness of oracle rows alone is still refused a command without one."""
    from pathlib import Path
    from mapnav_agent.config import Role
    role = Role("navigator", "nav", "a navigator", effort="high",
                sees=("request", "map_image", "start_pose", "true_pose", "rgb:*", "tool_result:observe"))

    class Row(designs.Design):
        @property
        def contract(self):
            return {"design": "row", "settings": ["U", "K", "oracle-toy"], "map_free": False,
                    "inputs": ["start_pose_map", "oracle"], "options": [MAP_OPTION], "oracle_channels": ["pose"],
                    "tools": {"navigator": ["observe", "step"]}, "roles": [role.as_dict()],
                    "map_free_option": ["map", "withheld"]}
    row = Row("row")
    assert row.map_free_option == ("map", "withheld")
    assert {s: row.inputs_used(s) for s in row.settings} == {
        "U": {"map": True, "start_pose": False}, "K": {"map": True, "start_pose": True},
        "oracle-toy": {"map": True, "start_pose": True}}
    assert row.inputs_used("oracle-toy", {"map": "withheld"}) == {"map": False, "start_pose": False}
    call = designs.MethodCall(python="python", map_path=Path("/m.png"), request="go", level="L0",
                              adapter_path=Path("/a.json"), records=Path("/r"), models=row.models(), budgets={},
                              executables={}, options={"map": "shown"}, model_timeout_s=1500.0)
    assert "--oracle-socket" not in row.command(call)
    told = row.command(dataclasses.replace(call, oracle_socket="/s.sock"))
    assert told[told.index("--oracle-socket") + 1] == "/s.sock"
    bound = designs.get("oracle_route")
    assert bound.inputs_used("oracle-route") == {"map": True, "start_pose": True}
    with pytest.raises(ValueError, match="needs the oracle relay's socket"):
        bound.command(dataclasses.replace(call, models={}, options={}))


def test_of_several_oracle_rows_each_run_opens_its_own_row_s_channels_and_names_its_row():
    """A harness of several rows beside U and K (its contract's channels a mapping, O105): a run opens its own
    row's channels (``oracle_channels_of``, ``episode.oracle_channels``), the start pose is read in a row that reads the
    pose or the start pose, and the socket comes with ``--oracle-row`` naming the run's row; a call without the row is
    refused. mip_nav is such a harness: oracle-pose reads the pose, oracle-start-route the start pose and the route."""
    from pathlib import Path
    from mapnav_agent.config import Role
    role = Role("navigator", "nav", "a navigator", effort="high",
                sees=("request", "map_image", "start_pose", "true_pose", "told_route", "rgb:*", "tool_result:observe"))

    class Rows(designs.Design):
        @property
        def contract(self):
            return {"design": "rows", "summary": "a toy harness of two labelled oracle rows beside U and K",
                    "settings": ["U", "K", "oracle-toy", "oracle-told"], "map_free": False,
                    "inputs": ["start_pose_map", "oracle"], "options": [MAP_OPTION],
                    "oracle_channels": {"oracle-toy": ["pose"], "oracle-told": ["start_pose", "route"]},
                    "tools": {"navigator": ["observe", "step"]}, "roles": [role.as_dict()],
                    "map_free_option": ["map", "withheld"]}
    rows = Rows("rows")
    assert rows.oracle_rows == ("oracle-toy", "oracle-told")
    assert rows.oracle_channels_of("oracle-told") == ("start_pose", "route")
    assert rows.oracle_channels_of("oracle-toy") == ("pose",) and rows.oracle_channels_of("K") == ()
    assert rows.inputs_used("oracle-told") == {"map": True, "start_pose": True}
    assert rows.oracle_channels == {"oracle-toy": ("pose",), "oracle-told": ("start_pose", "route")}
    call = designs.MethodCall(python="python", map_path=Path("/m.png"), request="go", level="L0",
                              adapter_path=Path("/a.json"), records=Path("/r"), models=rows.models(), budgets={},
                              executables={}, options={"map": "shown"}, model_timeout_s=1500.0)
    assert "--oracle-row" not in rows.command(call)
    told = rows.command(dataclasses.replace(call, oracle_socket="/s.sock", oracle_row="oracle-told"))
    assert told[told.index("--oracle-socket") + 1] == "/s.sock"
    assert told[told.index("--oracle-row") + 1] == "oracle-told"
    with pytest.raises(ValueError, match="comes with the row it serves"):
        rows.command(dataclasses.replace(call, oracle_socket="/s.sock"))
    mip = designs.get("mip_nav")
    assert mip.oracle_channels_of("oracle-pose") == ("pose",)
    assert mip.oracle_channels_of("oracle-start-route") == ("start_pose", "route")
    assert mip.oracle_channels_of("oracle-ask-where") == ("pose",)       # W6: the row whose robot may ask where it is


def test_a_harness_taking_the_robot_card_input_gets_the_told_robot_s_card_and_no_other_does():
    """The told robot's card reaches a harness that takes the input (mip_nav) as --robot-card, and a run told none gets no flag; its
    default is the executed body's card (robots.told_card: go2 -> go2_harness; the point bodies have none yet, so they are told none), and
    a run that tells another robot than its body (--told-robot) gets that robot's card and names both. A run choosing a card_free value
    (robot_words=small_robot) reads no card and is given none."""
    mip = designs.get("mip_nav")
    assert "robot_card" in mip.inputs and "robot_card" not in designs.get("mapgpt").inputs
    assert not designs.get("mapgpt").reads_card() and mip.reads_card() and mip.reads_card({"robot_words": "card"})
    assert not mip.reads_card({"robot_words": "small_robot"})
    call = designs.MethodCall(python="python", map_path=Path("/m.png"), request="go", level="L0", adapter_path=Path("/a.json"),
                              records=Path("/r"), models=mip.models(), budgets={}, executables={},
                              options=mip.resolve_options(), model_timeout_s=1500.0,
                              episode={"episode_id": "area_C-L2-dev-0029", "repeat": 0})
    assert "--robot-card" not in mip.command(call)                # told none: no flag
    told = mip.command(dataclasses.replace(call, robot_card="/run/inputs/robot_card.json"))
    assert told[told.index("--robot-card") + 1] == "/run/inputs/robot_card.json"
    small = dataclasses.replace(call, robot_card="/run/inputs/robot_card.json",
                                options=mip.resolve_options({"robot_words": "small_robot"}))
    with pytest.raises(ValueError, match="reads no robot card in a run with these options"):
        mip.command(small)
    from mapnav_runner import robots
    go2 = robots.told_card("go2")
    assert go2["id"] == "go2_harness" and robots.told_card("capsule") is None and robots.told_card("isolation_point") is None
    assert robots.told_card("point")["id"] == "ideal_point"            # fw-26: the point is told the ideal point
    assert len(go2["sha256"]) == 64 and Path(go2["path"]).name == "go2_harness.json"
    other = robots.told_card("go2", "ideal_point")               # a go2 run told it is the ideal point (a card-only robot)
    assert (other["id"], other["told"], other["executed"], other["body_card"]) == ("ideal_point", "ideal_point", "go2",
                                                                                     "go2_harness")
    assert robots.told_card("capsule", "g1_isaaclab_rough")["body_card"] is None    # a card-only robot told on a body without one
    with pytest.raises(robots.RobotRefused, match="ROBOT-NO-CARD: robot 'capsule' has no card to tell"):
        robots.told_card("go2", "capsule")                         # told a body without a card: refused, never "told none"
    with pytest.raises(robots.RobotRefused, match="ROBOT-UNKNOWN: no robot 'no_such_robot'"):
        robots.told_card("go2", "no_such_robot")


BLANK_OPTION = {"name": "map", "flag": "--map-condition", "help": "", "values": ["shown", "blank", "withheld"],
                "reaches": "value"}


@pytest.mark.parametrize("change, words", [
    ({}, None),
    ({"blank_map_option": ["map", "shown"]}, "not one of the option's values but its default"),
    ({"blank_map_option": ["view", "blank"]}, "'view' is not one of its options"),
    ({"blank_map_option": "blank"}, "it is (an option's name, one of its values)"),
    ({"blank_map_option": ["map", "withheld"]}, "it is the harness's map_free_option"),
    ({"localization_free": False}, "the harness names places on the map (no localization_free)"),
])
def test_the_runner_asks_a_blank_map_option_again(change, words):
    """A harness whose runs can show a white map in place of the map (its contract's ``blank_map_option``, mip_nav's
    ("map_condition", "blank"), the ladder's no-map rung, O40): the runner asks the declaration again
    (``Design.blank_map_option``, as it asks ``map_free_option``), and a run that chooses it is a map run in every other
    way (``blank_map_in``; its inputs used and its start check are a shown run's)."""
    contract = {"design": "white", "settings": ["U", "K"], "map_free": False, "inputs": ["start_pose_map"],
                "options": [BLANK_OPTION], "tools": {"navigator": ["observe", "step"]},
                "roles": [{"name": "navigator", "sees": ["request", "map_image", "start_pose", "rgb:*",
                                                         "tool_result:observe"]}],
                "map_free_option": ["map", "withheld"], "blank_map_option": ["map", "blank"],
                "localization_free": True, **change}

    class White(designs.Design):
        @property
        def contract(self):
            return contract
    white = White("white")
    if words is not None:
        with pytest.raises(ValueError, match=re.escape(words)):
            white.blank_map_option
        return
    assert white.blank_map_option == ("map", "blank")
    assert [white.blank_map_in(o) for o in (None, {}, {"map": "shown"}, {"map": "blank"}, {"map": "withheld"})] == [
        False, False, False, True, False]
    assert white.map_free_in({"map": "blank"}) is False
    assert white.reads_map_parse_in({"map": "blank"}) is False and white.reads_map_parse_in() is True
    assert white.inputs_used("K", {"map": "blank"}) == white.inputs_used("K") == {"map": True, "start_pose": True}
    assert episode.start_check_plan(white, "U", {"map": "blank"}) == episode.start_check_plan(white, "U")


def test_a_map_free_run_that_sends_a_model_the_map_s_channel_breaks_its_declaration(tmp_path):
    """After a map-free run (``scoring.map_free_breach``): a model call whose start row names a channel made from the
    map (a marked or resized map the picture check cannot recognise is sent as map_image) fails the method, as the
    input map among its pictures does; other channels do not."""
    from mapnav_runner import scoring
    events = tmp_path / "events.jsonl"
    rows = [{"seq": 1, "kind": "model_call", "phase": "start", "data": {"channels": ["request", "rgb:front_b000"]}},
            {"seq": 2, "kind": "model_call", "phase": "end", "data": {"channels": ["map_image"]}}]
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert scoring.map_free_breach(events, {"counts": {"map": 0}}) is None
    rows.append({"seq": 3, "kind": "model_call", "phase": "start", "data": {"channels": ["map_image", "start_pose"]}})
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert "a model call was sent ['map_image', 'start_pose'] (event seq 3)" in scoring.map_free_breach(
        events, {"counts": {"map": 0}})


def test_the_map_free_breach_check_reads_past_a_line_that_is_not_an_object(tmp_path, monkeypatch):
    """A line of events.jsonl that is JSON but not an object (no mapnav.events/1 row) breaks nothing in the breach
    check: the post-run events check fails the method for it. Read by the runner's reader, such a stream cannot be
    read (``run_records.read_jsonl`` refuses it), so the check finds no breach in it; read by a reader that keeps such
    a value as a row, the check skips it and still finds the model call that names the map's channel."""
    from mapnav_runner import scoring
    events = tmp_path / "events.jsonl"
    rows = [{"seq": 1, "kind": "model_call", "phase": "start", "data": {"channels": ["request"]}}, [1, 2], "a text",
            {"seq": 4, "kind": "model_call", "phase": "start", "data": {"channels": ["map_image"]}}]
    events.write_text("".join(json.dumps(r) + "\n" for r in rows))
    assert scoring.map_free_breach(events, {"counts": {"map": 0}}) is None
    monkeypatch.setattr(scoring, "read_jsonl", lambda path, **kw: list(rows))
    assert "a model call was sent ['map_image'] (event seq 4)" in scoring.map_free_breach(
        events, {"counts": {"map": 0}})


@pytest.mark.parametrize("setting", [None, "U"])
def test_the_pinner_refuses_a_start_pose_outside_setting_k(setting):
    """mip_nav runs U, K and its oracle row (U first, so a case that names no setting is U): a case of it giving a start
    pose in U is a mistake in the case, never a pin; its K case gives one and its command carries --start-pose-map,
    which no U case of it does."""
    with pytest.raises(SystemExit, match="a start pose in setting U"):
        pin.build("mip_nav", pin.request(models=pin.named("mip_nav"), start_pose_map=pin.START_POSE, setting=setting))
    cases = [c for c in GOLDEN["cases"] if c["design"] == "mip_nav"]
    k = [c for c in cases if c["resolved"]["setting"] == "K"]
    assert k and all("--start-pose-map" in c["command"] for c in k)
    assert all("--start-pose-map" not in c["command"] for c in cases if c["resolved"]["setting"] == "U")


def test_a_run_whose_options_call_a_provider_reads_that_key_and_no_other_run_does():
    """mip_nav's Jev cell asks Jev as a tool (owner decision O85): its contract names the provider for that cell's runs alone, so the
    runner reads Jev's key for them and for no other run of it (episode.run_providers)."""
    from types import SimpleNamespace
    from mapnav_runner import episode
    design = designs.get("mip_nav")
    assert design.providers_in({"cell": "map2world_jev"}) == ["typesafe"]
    assert design.providers_in({"cell": "map2world_free_jev"}) == [] and design.providers_in() == []
    def spec(options):
        return SimpleNamespace(design="mip_nav", models=design.models(), options=options)
    assert episode.run_providers(spec({"cell": "map2world_jev"})) == ["typesafe"]
    assert episode.run_providers(spec({})) == [] and episode.run_providers(spec({"cell": "map2world_free_jev"})) == []



def test_a_localize_run_of_a_localization_free_harness_is_recorded_never_gated():
    """fw-19, the owner's "optional and recorded, no gate": mip_nav declares localization_free, and its contract's
    ``localizing`` names localize=yes. Such a run is neither place-free (a localization is no breach) nor gated: it is
    ``localizing_in``, so in setting U its start check is not applicable with its own reason, the dry run says so, and
    so does a ladder card. Since mip_nav 0.8.0 (fw-19 in P24's point form) the default run localizes; a run of
    localize=no is place-free; a run without the map is a map-free run instead."""
    from mapnav_runner import gate, ladder
    mip = designs.get("mip_nav")
    assert mip.localization_free and not mip.place_free_in() and mip.place_free_in({"localize": "no"})
    assert mip.localizing_in() and not mip.localizing_in({"localize": "no"})
    assert mip.localizing_in({"map_condition": "blank"})          # a white picture is a picture to point at
    assert mip.localizing_in({"localize": "yes"}) and not mip.place_free_in({"localize": "yes"})
    assert not mip.place_free_in({"map_condition": "withheld"}) and not mip.localizing_in({"map_condition": "withheld"})
    plan = episode.start_check_plan(mip, "U", {"localize": "yes"})
    assert plan.startswith(f"{gate.NOT_APPLICABLE}: {gate.LOCALIZING_REASON}") and "live init gate" not in plan
    assert ladder.start_check_of(mip, "U", {"localize": "yes"}).startswith("not applicable: its localizations are")
    assert ladder.start_check_of(mip, "U", {"localize": "no"}).startswith("not applicable: the harness names no place")
    na = gate.not_applicable_gate(localizing=True)
    assert na["pass"] is None and gate.is_not_applicable(na) and not gate.gate_failed(na)
    assert na["reason"] == gate.LOCALIZING_REASON


def test_the_map_reader_of_a_run_is_the_parse_step_s_reader_none_or_not_written():
    """P24 (fw-24): the row-identity key ``map_reader`` the runner plans (``Design.map_reader_in``, ``episode.
    map_reader_record``): the toolkit parse step's reader for a run that reads a parse, "none" for a run of such a
    harness that reads none (withheld, blank), and nothing for a harness that reads no parse at all (MapGPT and the
    reference bounds), whose identity reads as before."""
    from types import SimpleNamespace
    from mapnav_toolkit.map_parse import PARSE_STEP
    mip = designs.get("mip_nav")
    assert mip.map_reader_in({}) == PARSE_STEP.reader == "claude:claude-opus-5-5@max:P-parse.d3dc0c53439c"
    assert mip.map_reader_in({"map_condition": "blank"}) == "none" == mip.map_reader_in({"map_condition": "withheld"})
    for name in ("mapgpt", "oracle_route", "random_walk"):
        assert designs.get(name).map_reader_in({}) is None
        assert episode.map_reader_record(SimpleNamespace(options={}), designs.get(name)) == {}
    assert episode.map_reader_record(SimpleNamespace(options={}), mip) == {"map_reader": PARSE_STEP.reader}


def test_report_json_s_map_reading_is_the_method_s_and_names_a_reader_its_identity_does_not():
    """P24 (fw-24): report.json's ``map_reading`` is the one the method's result.json names; none when it names none;
    a reader other than the planned ``map_reader`` adds a ``problem``."""
    from mapnav_runner.post_checks import map_reading
    reading = {"reader": "r:m:p", "parse_sha256": "a" * 64, "cost_usd": 2.6, "time_s": 1087.0, "cached": True}
    assert map_reading({"map_reading": reading}, "r:m:p") == reading
    assert map_reading({}, None) is None and map_reading(None, "r:m:p") is None
    assert "problem" in map_reading({"map_reading": reading}, "none")
    assert "names no map reading" in map_reading({}, "r:m:p")["problem"]


@pytest.mark.parametrize("named, planned, fails", [
    ({"reader": "r:m:p"}, "r:m:p", None),                           # the planned reader: the run stands
    ({"reader": "other:m:p"}, "r:m:p", "the method read the map as 'other:m:p'"),
    (None, "r:m:p", "the method names no map reading"),             # a parse-reading harness that names none
    (None, None, None),                                             # a harness that reads no parse, naming none
    ({"reader": "none"}, None, None),                               # or naming its reader "none"
    ({"reader": "r:m:p"}, None, "the method read the map as 'r:m:p'")])   # a parse its identity does not plan
def test_a_map_reading_its_row_identity_does_not_name_fails_the_method_and_keeps_its_record_out_of_rows(named, planned, fails):
    """P24 (fw-24), the reader identity enforced: a result.json whose map reading names another reader than the planned
    ``map_reader``, or names none when one is planned, fails the post check (``verdict``: METHOD_FAILED, the record
    out of rows, as any other method failure); the planned reader, or no reader planned and none named, passes."""
    from types import SimpleNamespace
    from pathlib import Path
    from mapnav_runner import post_checks, scoring
    result = {"declared_arrival": True, "termination": "declared_arrival", "details": {},
              **({"map_reading": {"parse_sha256": "a" * 64, **named}} if named else {})}
    report = {"config_check": {"ok": True}, "events_check": {}, "arrival_check": {"ok": True},
              "eval_client_check": {"problem": None}, "truth_dump": {}, "map_reader": planned}
    report["map_reading"] = post_checks.map_reading(result, planned)
    ep = SimpleNamespace(report=report, method=Path("/nonexistent"), watchdog=None, wall_timeout=False, gate={"pass": True},
                         exit_status=0, result=result, map_free=False, place_free=False, server_exit=None)
    post_checks.verdict(ep)
    if fails is None:
        assert report["method_failure"] is None and report["status"] in scoring.OK_STATUSES, report
    else:
        assert report["method_failure"].startswith(fails) and report["status"] == "METHOD_FAILED"
        assert report["status"] not in scoring.OK_STATUSES


class _RigRead(Exception):
    """Raised by the stub spec's rig, the plan stage's next read after report.json's skills block: the stage stops
    there, before anything a stub cannot give."""


class _Rig(dict):
    def get(self, *args):
        raise _RigRead()


def _plan_report(design, tmp_path):
    """report.json as the real plan stage (``episode.plan``) writes it up to its ``skills`` block, for ``design``:
    stub run inputs, a placement run on the kinematic world with no plug-ins; nothing is started."""
    import types
    tmp_path.mkdir(parents=True)
    inputs = types.SimpleNamespace(root=tmp_path / "inputs", record={"repo": "r", "sources": {}})
    spec = types.SimpleNamespace(plugins=(), body="point", mode="placement", level="L1", rig=_Rig())
    ep = types.SimpleNamespace(spec=spec, report={}, ready={"level": {"map": tmp_path / "map.png"}, "inputs": inputs},
                               design=design, truth=tmp_path / "truth", row={},
                               sim=types.SimpleNamespace(backend="kinematic"))
    with pytest.raises(_RigRead):
        episode.plan(ep)
    return ep.report


OLDER_RECORD = (Path(__file__).resolve().parents[2] / "eval" / "tests" / "data" / "p24_reader"
                / "record_mip_nav_0.7.0.json")      # a record of mip_nav 0.7.0 (before round 3), its skill hash null


def test_every_harness_s_report_keeps_a_null_skill_bundle_hash_that_joins_an_older_record_s_row(tmp_path):
    """No harness declares a skill today (the engine, ``mapnav_agent.skills``, is there for one that will): for every
    harness, its real contract (``describe``, in its own process) names ``skill_bundle_sha256``, null; the plan stage
    writes report.json's ``skills`` block from it as ``{"bundle_sha256": null}``; and the row identity read from that
    report joins the row of an older record (null too). Control: a non-null value there makes ``check_row`` (the first
    check of ``check_record_row``) refuse the pair, naming the key. A harness that adds its first skill changes this
    test on purpose: its runs are then rows of their own. (Written in round 3 T14, kept by T15.)"""
    from mapnav_eval.score import RowIdentityRefused, check_row, record_identity, run_identity
    older = json.loads(OLDER_RECORD.read_text())
    assert older["identity"]["skill_bundle_sha256"] is None
    old_identity = {**record_identity(older), "run": older["ids"]["run_id"]}
    assert designs.DESIGNS_BY_NAME and {"mip_nav", "mapgpt", "oracle_route", "random_walk"} <= set(designs.DESIGNS_BY_NAME)
    for name, design in sorted(designs.DESIGNS_BY_NAME.items()):
        assert "skill_bundle_sha256" in design.contract and design.contract["skill_bundle_sha256"] is None, name
        report = _plan_report(design, tmp_path / name)
        assert report["skills"] == episode.skills_record(design) == {"bundle_sha256": None}, name
        new = run_identity(report)["skill_bundle_sha256"]
        joined = {**old_identity, "skill_bundle_sha256": new, "run": "new"}
        assert check_row([old_identity, joined])["skill_bundle_sha256"] is None, name
        with pytest.raises(RowIdentityRefused, match="skill_bundle_sha256"):        # control: the check can refuse
            check_row([old_identity, {**joined, "skill_bundle_sha256": "0" * 64}])


@pytest.mark.parametrize("cell,tool_input", [("map2world_loc_vo","rgb"),("map2world_loc_vo_mvl","rgbd")])
def test_phase3_localizer_cells_plan_once_approved_and_are_gated_in_the_real_runner_plan_while_off(cell, tool_input, monkeypatch):
    """Open since O108: the runner's real plan takes a Phase-3 localizer cell (a pinned case plans each), and while its switch is
    off (patched in the harness's own process, by a sitecustomize first on its path) the plan refuses it in the gate's words."""
    from mip_nav import trip as mip_trip
    assert mip_trip.LOCALIZER_WORDS_APPROVED is True and cell not in gated_values("cell")
    spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"),
                             options={"cell": cell, "tool_input": tool_input})
    assert spec.options["cell"] == cell
    assert designs.get("mip_nav").outside_tools_in({"cell":cell}) == [f"cell={cell}"]
    monkeypatch.setattr(mip_trip, "LOCALIZER_WORDS_APPROVED", False)
    assert cell in gated_values("cell")
