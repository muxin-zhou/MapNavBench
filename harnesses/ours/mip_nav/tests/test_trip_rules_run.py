"""The option ``trip_rules`` (told) on every path into a run (round 3 T22), its words behind a closed switch: unpatched every path refuses
it in the gate's one sentence, before any record: the plan's check, the runner's plan (the harness's check in a process of its own),
``MipNavTrip``, navigate (its own refusal, apart from the plan's, in U and K), the trip's overrides and the briefing's text, and the env
at a step's refusal; patched open (in this process, or by a sitecustomize in the harness's) each path admits it, and navigate and the
trip refuse a walk the harness's own ledger bounds (no --caps, or a walk cap given as a number), whose bound the line would misstate.
Under told the briefing is the variant's own with one line added directly after the arrival rule's, as MIP composes it; a step the
step's check refuses whole ends with the sentence that nothing in it was done, as MIP's step tool sends it, and a step refused at an
action after another ran does not; the run is a row of its own; and nothing the method side is given under told differs from untold
but the option's value, none of it holding the walk cap's value or the episode's shortest-walk length. With untold nothing a run
offers changes. No model is called: navigate's seat, connection and trip are recorders (navigate_stub), the env's verbs run in this
process, and the briefing is rendered by MIP's own code in its interpreter (tests/words.py), with no endpoint and no port."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import EventLog
from mapnav_agent.memory import Rig
from mapnav_agent.testing.command_contract import set_keys
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.runtime import BudgetLimits

import mip_nav.env
import mip_nav.trip
from mip_nav import cli
from mip_nav.env import Map2WorldEnv
from mip_nav.trip import (GRAPH_VARIANTS, NO_MAP_VARIANT, RULE_ARRIVAL_LINE, TRIP_RULES_OWN_LIMIT, MipNavBudgets, MipNavTrip, Seat,
                          briefing_override, briefing_system, map_gap_system, quoted, trip_rules_system)

from navigate_stub import captured
from test_tracked_position_run import _HOOK, check, u_argv

RIG = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.5, camera="cam")
LU = ("localize", "declare_unreachable")
KEEPS = SimpleNamespace(keeps_depth=True)
VARIANTS = ("map2world_u", "map2world_k", "map2world_oracle", *GRAPH_VARIANTS.values(), NO_MAP_VARIANT)     # every briefing
START_POSE = {"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}
NULL_WALK = json.dumps({"max_wall_s": 5400.0, "max_walk_m": None, "max_model_calls": 600, "max_cost_usd": 5.0})
GATE = "trip_rules told: " + T.TRIP_RULES_GATE


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "TRIP_RULES_WORDS_APPROVED", True)


def a_trip(folder, executor=KEEPS, **kwargs):
    """A trip (setting U unless told otherwise, a shown map of 800 x 400 with a stand-in parse, localize), made and not run."""
    from PIL import Image
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "map.png"
    Image.new("RGB", (800, 400), (240, 236, 220)).save(map_path)
    topology = folder / "topology.json"
    topology.write_text('{"schema_version": "a stand-in", "nodes": [], "edges": []}')
    options = {"map_path": map_path, "map_topology": topology, "step_actions": LU, **kwargs}
    return MipNavTrip(request="Go", seat=Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=executor,
                      trip_dir=folder / "trip", arrival_m=3.0, **options)


def a_ledger(max_distance_m):
    return SimpleNamespace(limits=BudgetLimits(max_distance_m=max_distance_m))


def overrides(**kwargs):
    options = dict(longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u", step_actions=LU, picture=(800, 400))
    return mip_nav.trip.prompt_overrides(RIG, **{**options, **kwargs})


def navigate_argv(setting, folder, caps=NULL_WALK):
    args = (u_argv if setting == "U" else _HOOK.argv)(folder)
    return args + (["--caps", caps] if caps is not None else [])


def switched_in_the_harness_s_process(tmp_path, monkeypatch, approved):
    """The runner asks the harness's check in a process of its own (``designs._ask``), which no patch of this process reaches: put a
    ``sitecustomize`` first on that process's path that sets the switch to ``approved`` at its start, as a patch would."""
    from mapnav_runner import designs
    site = tmp_path / f"site_{approved}"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(f"import mapnav_agent.tools as T\nT.TRIP_RULES_WORDS_APPROVED = {approved}\n")
    real = designs.Design.python_path
    monkeypatch.setattr(designs.Design, "python_path", lambda self: [str(site), *real(self)])


def make_spec(options, **kwargs):
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    return episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options, **kwargs)


# ----- the gate as the code sets it: closed --------------------------------------------------------------------------------------
def test_closed_every_path_refuses_told_in_the_gate_s_sentence(tmp_path, monkeypatch, capsys):
    """Unpatched (the switch as the code sets it, closed): the plan's check (alone, beside the map gap, arrival_mark depth, working_map
    graph, position tracked, the odometry line, a withheld map), MipNavTrip with no folder made (U, K, the oracle level, and with a
    ledger whose walk is null), the overrides, the briefing's text, and navigate in U and K with --caps' walk cap null and nothing
    connected, each refuse in the gate's one sentence. Controls: the same paths admit untold; navigate admits told once the gate is
    patched open."""
    assert T.TRIP_RULES_WORDS_APPROVED is False and cli.TRIP_RULES_OPTION.values[0] == "untold"
    for options in ({}, {"map_gap": "stated"}, {"arrival_mark": "depth"}, {"working_map": "graph"}, {"position": "tracked"},
                    {"odometry": "line"}, {"map_condition": "withheld", "map_text": "none"}):
        status, err = check({"trip_rules": "told", **options}, capsys)
        assert status == 2 and err.startswith(GATE + " (options "), options
        assert check({"trip_rules": "untold", **options}, capsys)[0] == 0, options                     # control
    for name, kwargs in (("u", {}), ("k", {"start_pose": START_POSE}), ("oracle", {"oracle": object()}),
                         ("null", {"ledger": a_ledger(None)})):
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / name, trip_rules="told", **kwargs)
        assert str(refused.value) == GATE and not (tmp_path / name / "trip").exists(), name
    assert a_trip(tmp_path / "untold", trip_rules="untold").trip_rules == "untold"                    # control
    with pytest.raises(ValueError) as refused:
        overrides(trip_rules="told")
    assert str(refused.value) == T.TRIP_RULES_GATE
    with pytest.raises(ValueError) as refused:
        trip_rules_system(briefing_system("map2world_u"))
    assert str(refused.value) == T.TRIP_RULES_GATE
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for setting in ("U", "K"):
        (tmp_path / f"nav{setting}").mkdir()
        assert cli.main(navigate_argv(setting, tmp_path / f"nav{setting}") + ["--trip-rules", "told"]) == 2
        assert GATE in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "navU" / "trip").exists()
    monkeypatch.setattr(T, "TRIP_RULES_WORDS_APPROVED", True)                     # control: the same command, the gate open
    (tmp_path / "nav2").mkdir()
    assert cli.main(navigate_argv("U", tmp_path / "nav2") + ["--trip-rules", "told"]) == 0 and trips[-1]["trip_rules"] == "told"


def test_closed_the_runner_s_plan_refuses_it_in_its_own_process(tmp_path, monkeypatch):
    """The runner's plan (make_spec: the harness's check in a process of its own, no patch): told is refused there in the gate's
    sentence, alone and beside map_gap stated. Controls: untold is planned with no row label; the same path with the switch set True in
    that process (a sitecustomize) plans told as a row of its own, alone and beside the map gap."""
    from mapnav_runner import episode
    for options in ({"trip_rules": "told"}, {"trip_rules": "told", "map_gap": "stated"}):
        with pytest.raises(ValueError) as refused:
            make_spec(options)
        assert GATE in str(refused.value), options
    plain = make_spec({"trip_rules": "untold"})
    assert plain.options["trip_rules"] == "untold" and episode.row_label(plain) is None                     # control
    assert make_spec({}).options == plain.options                                                          # untold given or not
    with monkeypatch.context() as patch:
        switched_in_the_harness_s_process(tmp_path, patch, True)
        told, both = make_spec({"trip_rules": "told"}), make_spec({"trip_rules": "told", "map_gap": "stated"})
        assert told.options["trip_rules"] == "told" and episode.row_label(told) == "ablation trip_rules=told"
        assert episode.row_label(both) == "ablation map_gap=stated, ablation trip_rules=told"
        assert episode.row_label(make_spec({"map_gap": "stated"})) == "ablation map_gap=stated"


def test_the_runner_refuses_told_with_a_walk_cap_given_as_a_number(tmp_path, monkeypatch):
    """The runner's plan, the gate open in the harness's process: told with a walk cap --caps gives (a number, no rule) is refused in
    WALK-RULE-NEEDED's sentence, which names the option; the method side could not tell it from the table's cap. Controls: told
    with the table's walk cap is planned under WALK_CAP_RULE; untold with the same --caps is planned (no rule, as before); told with
    --caps naming another cap only (the walk cap the table's) is planned."""
    from mapnav_eval.run_config import WALK_CAP_RULE
    from mapnav_runner import episode
    with monkeypatch.context() as patch:
        switched_in_the_harness_s_process(tmp_path, patch, True)
        with pytest.raises(ValueError) as refused:
            make_spec({"trip_rules": "told"}, caps={"max_walk_m": 300.0})
        words = str(refused.value)
        assert words.startswith(episode.WALK_RULE_NEEDED + ": trip_rules=told tells the model") and "--caps" in words
        told = make_spec({"trip_rules": "told"})
        assert told.walk_cap_rule == WALK_CAP_RULE and told.options["trip_rules"] == "told"                  # control
        untold = make_spec({}, caps={"max_walk_m": 300.0})
        assert untold.walk_cap_rule is None and untold.caps["max_walk_m"] == 300.0                            # control
        other = make_spec({"trip_rules": "told"}, caps={"max_cost_usd": 2.0})
        assert other.walk_cap_rule == WALK_CAP_RULE and other.caps["max_cost_usd"] == 2.0                    # control


def test_the_contract_s_walk_rule_options_are_checked_and_described():
    """walk_rule_options names option values of the contract's own (a value it lacks is refused when the contract is made); describe
    lists it, and the runner reads which of a run's options it holds. Control: a contract without it describes none."""
    import dataclasses
    from mapnav_runner import designs
    with pytest.raises(ValueError, match="its walk_rule_options"):
        dataclasses.replace(cli.CONTRACT, walk_rule_options={"trip_rules": ("loud",)})
    assert cli.CONTRACT.describe()["walk_rule_options"] == {"trip_rules": ["told"]}
    assert "walk_rule_options" not in dataclasses.replace(cli.CONTRACT, walk_rule_options={}).describe()       # control
    design = designs.get("mip_nav")
    assert design.walk_rule_in({"trip_rules": "told"}) == ["trip_rules=told"] and design.walk_rule_in({}) == []


@pytest.mark.parametrize("setting", ["U", "K"])
def test_navigate_s_own_refusal_holds_without_the_plan_s(tmp_path, monkeypatch, capsys, setting):
    """navigate refuses the closed gate itself, not only through the plan's check that preflight runs: with the gate open during
    preflight alone, it still refuses, before anything is connected. Control: open throughout, it hands the trip the option."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    real = cli.preflight

    def preflight_open(args, contract):
        was, T.TRIP_RULES_WORDS_APPROVED = T.TRIP_RULES_WORDS_APPROVED, True
        try:
            return real(args, contract)
        finally:
            T.TRIP_RULES_WORDS_APPROVED = was
    monkeypatch.setattr(cli, "preflight", preflight_open)
    (tmp_path / "nav").mkdir()
    assert cli.main(navigate_argv(setting, tmp_path / "nav") + ["--trip-rules", "told"]) == 2
    assert GATE in capsys.readouterr().err and not trips and not connects and T.TRIP_RULES_WORDS_APPROVED is False
    monkeypatch.setattr(T, "TRIP_RULES_WORDS_APPROVED", True)
    monkeypatch.setattr(cli, "preflight", real)
    (tmp_path / "nav2").mkdir()
    assert cli.main(navigate_argv(setting, tmp_path / "nav2") + ["--trip-rules", "told"]) == 0                         # control
    assert trips[-1]["trip_rules"] == "told" and (trips[-1]["start_pose"] is not None) == (setting == "K")


# ----- the gate patched open: a walk the harness's own ledger bounds --------------------------------------------------------------
def test_patched_open_a_walk_the_ledger_bounds_is_refused_at_navigate_and_the_trip(tmp_path, monkeypatch, capsys, opened):
    """The line says the walk limit grows with the route: a run whose walk the harness's own ledger bounds by a fixed number (no
    --caps: a hand run's 700 m; --caps with a walk cap given) is refused in its sentence, at navigate and at the trip, before any record.
    Controls: --caps with the walk cap null (as the runner gives it) is admitted; a trip with no ledger, or a ledger whose walk is null,
    is made; untold is admitted with any caps."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    fixed = json.dumps({"max_wall_s": 5400.0, "max_walk_m": 300.0, "max_model_calls": 600, "max_cost_usd": 5.0})
    for name, caps in (("none", None), ("fixed", fixed)):
        (tmp_path / name).mkdir()
        before = len(trips), len(connects)
        assert cli.main(navigate_argv("U", tmp_path / name, caps=caps) + ["--trip-rules", "told"]) == 2, name
        assert TRIP_RULES_OWN_LIMIT in capsys.readouterr().err and (len(trips), len(connects)) == before, name
        (tmp_path / f"{name}_untold").mkdir()
        assert cli.main(navigate_argv("U", tmp_path / f"{name}_untold", caps=caps)) == 0, name                    # control
    (tmp_path / "null").mkdir()
    assert cli.main(navigate_argv("U", tmp_path / "null") + ["--trip-rules", "told"]) == 0 and trips[-1]["trip_rules"] == "told"
    for name, ledger in (("seven", a_ledger(700.0)), ("three", a_ledger(300.0))):
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / "t" / name, trip_rules="told", ledger=ledger)
        assert str(refused.value) == TRIP_RULES_OWN_LIMIT and not (tmp_path / "t" / name / "trip").exists()
    assert a_trip(tmp_path / "t" / "nul", trip_rules="told", ledger=a_ledger(None)).trip_rules == "told"          # control
    assert a_trip(tmp_path / "t" / "no", trip_rules="told").trip_rules == "told"                                   # control
    with pytest.raises(ValueError, match="trip_rules is one of"):
        a_trip(tmp_path / "t" / "bad", trip_rules="on")


@pytest.mark.parametrize("options", [
    {}, {"map_gap": "stated"}, {"map_gap": "stated_reading"}, {"map_text": "list"}, {"working_map": "graph"},
    {"map_text": "list", "working_map": "on"}, {"position": "tracked"}, {"odometry": "line"}, {"go_to": "point"},
    {"arrival_mark": "depth"}, {"localize": "no"}, {"declare_unreachable": "no"}, {"open_door": "yes"},
    {"map_condition": "blank"}, {"map_condition": "withheld", "map_text": "none"}, {"robot_words": "small_robot"},
    {"cell": "map2world_jev"}, {"cell": "map2world_routes"}, {"cell": "map2world_free_tool"},
])
def test_patched_open_the_plan_s_check_admits_it_beside_every_other_option(opened, capsys, options):
    """Nothing but the gate refuses it at the plan's check. Control: each of these is what the check says without the option."""
    assert check(options, capsys)[0] == 0, options
    assert check({"trip_rules": "told", **options}, capsys)[0] == 0, options


# ----- the briefing: the variant's own text with one line added -------------------------------------------------------------------
@pytest.mark.parametrize("variant", VARIANTS)
def test_the_rule_line_is_one_line_directly_after_the_arrival_rule_s(opened, variant):
    """The system text under told is the variant's own with exactly one line added, the rule line, directly after the arrival rule's
    line, among the rules; with the map gap too, the gapped text with the same line added. Controls: untold (with the map gap off) is
    no override at all; untold with the map gap is the map gap's own."""
    base = briefing_system(variant).split("\n")
    assert base.count(RULE_ARRIVAL_LINE) == 1
    at = base.index(RULE_ARRIVAL_LINE) + 1
    assert trip_rules_system(briefing_system(variant)).split("\n") == [*base[:at], T.TRIP_RULES_LINE, *base[at:]]
    assert base[at - 2].startswith("${prompts.fragments.rule_") and base[at].startswith("${prompts.fragments.rule_")
    assert briefing_override(variant) is None and briefing_override(variant, trip_rules="untold") is None
    if variant != NO_MAP_VARIANT:
        assert briefing_override(variant, map_gap="stated") == map_gap_system(variant)
        both = briefing_override(variant, map_gap="stated", trip_rules="told").split("\n")
        gapped = map_gap_system(variant).split("\n")
        at = gapped.index(RULE_ARRIVAL_LINE) + 1
        assert both == [*gapped[:at], T.TRIP_RULES_LINE, *gapped[at:]]


@pytest.mark.parametrize("variant", VARIANTS)
def test_the_overrides_add_the_system_text_last_and_untold_is_the_base_s(opened, variant):
    """Under told the overrides are the base's and one more, last: ``prompts.system`` = the variant's system text with the line;
    under untold, byte for byte those of a run that never heard of the option."""
    kwargs = dict(variant=variant, start_pose=START_POSE if variant.startswith("map2world_k") else None,
                  graph=variant in GRAPH_VARIANTS.values(), step_actions=("declare_unreachable",) if variant == NO_MAP_VARIANT else LU,
                  picture=None if variant == NO_MAP_VARIANT else (800, 400))
    base = overrides(**kwargs)
    assert overrides(trip_rules="untold", **kwargs) == base and not [o for o in base if o.startswith("prompts.system=")]
    told = overrides(trip_rules="told", **kwargs)
    assert told == [*base, f"prompts.system={quoted(trip_rules_system(briefing_system(variant)))}"]


def rendered(variant, trip_rules, *, map_gap="off", card_id=None, show_limits=False, step_actions=None, cell=None, graph=False,
             arrival_mark=False):
    """What MIP's own code renders for the briefing and the tools (tests/words.py, in MIP's interpreter), as golden_words.py renders
    it, for one configuration of the run."""
    from golden_words import HERE, PICTURE, REQUEST, RIG as WORDS_RIG, VARIANTS as POSES, card, default_actions
    from mip_nav.trip import DEFAULT_CELL, mip_python, prompt_overrides
    found = prompt_overrides(WORDS_RIG, longest_walk_m=20.0, arrival_m=3.0, start_pose=POSES.get(variant),
                             variant=GRAPH_VARIANTS[variant] if graph else variant, card=None if card_id is None else card(card_id),
                             show_limits=show_limits, step_actions=default_actions(variant) if step_actions is None else step_actions,
                             picture=None if variant == NO_MAP_VARIANT else PICTURE, graph=graph, map_gap=map_gap,
                             arrival_mark=arrival_mark, trip_rules=trip_rules)
    done = subprocess.run([mip_python(), str(HERE / "words.py"), cell or DEFAULT_CELL, REQUEST, "harness=cc", "model=opus-5.5", *found],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout)


ARRIVAL = "- You succeed only if you declare arrival while within 3 meters of the destination"
CARD = "go2_harness"
# The configurations rendered (the T22 review's 18): {name: (variant, the golden its untold rendering is, or None, rendered()'s
# options)}. The card version is the default run's (robot_words card, the runner's told card).
RENDERED = {
    "u": ("map2world_u", "map2world_u", {}),
    "k": ("map2world_k", "map2world_k", {}),
    "oracle": ("map2world_oracle", "map2world_oracle", {}),
    "no_map": (NO_MAP_VARIANT, "map2world_no_map", {}),
    "u_graph": ("map2world_u", "map2world_u_graph", {"graph": True}),
    "k_graph": ("map2world_k", "map2world_k_graph", {"graph": True}),
    "card_u": ("map2world_u", f"map2world_u.card_{CARD}", {"card_id": CARD}),
    "card_k": ("map2world_k", None, {"card_id": CARD}),
    "card_show_limits": ("map2world_u", f"map2world_u.card_{CARD}.show_limits", {"card_id": CARD, "show_limits": True}),
    "card_open_door": ("map2world_u", f"map2world_u.card_{CARD}.show_limits.open_door",
                       {"card_id": CARD, "show_limits": True, "step_actions": cli.step_actions_in({"open_door": "yes"})}),
    "card_graph": ("map2world_u", f"map2world_u_graph.card_{CARD}", {"card_id": CARD, "graph": True}),
    "no_actions": ("map2world_u", "map2world_u.localize_no.declare_unreachable_no", {"step_actions": ()}),
    "card_no_actions": ("map2world_u", f"map2world_u.card_{CARD}.localize_no.declare_unreachable_no",
                        {"card_id": CARD, "step_actions": ()}),
    "routes": ("map2world_u", "map2world_u.routes", {"cell": "map2world_routes"}),
    "free_tool": ("map2world_u", None, {"cell": "map2world_free_tool"}),
    "jev": ("map2world_u", None, {"cell": "map2world_jev"}),
    "map_gap": ("map2world_u", None, {"map_gap": "stated"}),
    "arrival_mark": ("map2world_u", None, {"arrival_mark": True}),
}


@pytest.mark.parametrize("name", RENDERED)
def test_as_mip_composes_it_the_briefing_gains_one_line_after_the_arrival_rule_and_nothing_else_moves(opened, name):
    """As MIP's own code composes the briefing and the tools, for each configuration (every variant; the card version, the default
    run's, alone, in K, with its limits, with the door action, with the owned map and with no optional action; the routes, the outside
    tool's and Jev's cells; the map gap; the measured arrival): under told the system prompt is untold's with exactly one line added,
    the rule line, directly after the arrival rule's line as MIP fills it, and before the next rule; the first message and every
    tool's description are untold's byte for byte, and hold no word of the line. Where a golden pins the configuration, the untold
    rendering is that golden (so untold is the base's)."""
    from golden_words import GOLDEN
    variant, golden, options = RENDERED[name]
    untold, told = rendered(variant, "untold", **options), rendered(variant, "told", **options)
    if golden is not None:
        assert untold == json.loads((GOLDEN / f"{golden}.json").read_text())                      # control: untold is the golden
    lines, ruled = untold["system"].split("\n"), told["system"].split("\n")
    (at,) = [i + 1 for i, line in enumerate(lines) if line.startswith(ARRIVAL)]
    assert ruled == [*lines[:at], T.TRIP_RULES_LINE, *lines[at:]]
    assert ruled[at + 1].startswith("- ") and told["system"].count(T.TRIP_RULES_LINE) == 1
    assert told["tools"] == untold["tools"] and told["first_message"] == untold["first_message"]
    assert T.TRIP_RULES_LINE not in json.dumps(told["tools"]) + told["first_message"]


def test_the_rendered_configurations_hold_their_goldens():
    """Every golden named in RENDERED is a file (a misspelled one would silently skip its control)."""
    from golden_words import GOLDEN
    missing = [golden for _, golden, _ in RENDERED.values() if golden is not None and not (GOLDEN / f"{golden}.json").is_file()]
    assert missing == [] and sum(golden is not None for _, golden, _ in RENDERED.values()) == 13


# ----- a refused step, as MIP's step tool sends it ---------------------------------------------------------------------------------
class _Executor:
    def call(self, request):
        if request.tool == "turn":
            return SimpleNamespace(ok=True, value={"turned_deg": request.args["degrees"]})
        raise AssertionError(f"no {request.tool} expected")


def an_env(tmp_path, trip_rules):
    tmp_path.mkdir(parents=True, exist_ok=True)
    trip = SimpleNamespace(events=EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="mip_nav"), ledger=None, budgets=MipNavBudgets(),
                           dir=tmp_path, seat=SimpleNamespace(name="cc", backend="claude", model="claude-opus-5-5", effort="xhigh"), calls=1,
                           request="Go to the bus stop", view_size="640x360", start_pose=None, parse_text=None, oracle=None, reads=0,
                           sees=("request", "rgb:*", "tool_result:observe", "tool_result:step", "odometry"), tool_input="rgb",
                           step_actions=(), picture=None, routes_topo=None, trip_rules=trip_rules,
                           executor=SimpleNamespace(last_observation=None))
    trip.stop = lambda: trip.calls
    actions = SimpleNamespace(walked_m=0.0, looks=0, executor=None)
    return Map2WorldEnv(trip, actions, _Executor(), sent_map=None, first_channels=["request"])


def mip_step(env):
    """MIP's own step tool (mip/tools/map2world/step.py, imported here), registered on a recorder of FastMCP and a session whose verbs
    are the env's, through JSON as the bridge carries them: a function from the actions to the parts it returns."""
    import sys
    code = str(mip_nav.trip.MIP_CODE)
    added = code not in sys.path
    if added:
        sys.path.insert(0, code)
    try:
        from mip.tools.map2world import step as step_tool
    finally:
        if added:
            sys.path.remove(code)
    tools = {}

    class Mcp:
        def tool(self, description):
            return lambda fn: tools.setdefault("step", fn)
    session = SimpleNamespace(notes={}, options={}, tool_calls=0, episode_over=False, end_reason=None, moved=lambda: None,
                              call=lambda verb, **kw: json.loads(json.dumps(getattr(env, verb)(**kw))))
    step_tool.register(Mcp(), session, "step")
    return tools["step"]


BAD = [{"turn": 30}, {"walk": 99}]
WALK_BOUND = "actions[1]: walk takes meters, 0 < m <= 20"


def test_told_a_step_refused_whole_ends_with_the_sentence_and_untold_is_today_s(tmp_path, opened, monkeypatch):
    """A step whose check refuses it (its second action out of bounds): nothing ran (the executor is never called), and the text MIP's
    step tool sends is the refusal, a full stop, then the sentence; untold, the refusal alone, today's bytes. Control: the refusal's
    own words are the bounds' (the instrument sees the refusal)."""
    untold = mip_step(an_env(tmp_path / "u", "untold"))(BAD)
    told = mip_step(an_env(tmp_path / "t", "told"))(BAD)
    assert untold == [WALK_BOUND]
    assert told == [WALK_BOUND + T.TRIP_RULES_FULL_STOP + T.TRIP_RULES_NOTHING_DONE]
    assert told[0].count(T.TRIP_RULES_NOTHING_DONE) == 1


def test_told_a_step_refused_at_an_action_after_one_ran_does_not_say_nothing_was_done(tmp_path, opened):
    """A step whose check passes but whose second action the env refuses as it comes (the env's own refusal at the action, made here
    by a stand-in for its action check): the first action ran, the step's result says so, and no sentence is added, under told."""
    env = an_env(tmp_path, "told")
    seen, real = [], env._problem

    def second_refused(kind, value):
        seen.append(kind)
        return "refused at the action" if len(seen) == 2 else real(kind, value)
    env._problem = second_refused
    (text,) = mip_step(env)([{"turn": 30}, {"turn": 30}])
    result = json.loads(text)
    assert result["ran"] == 2 and "refused" not in result["results"][0] and result["results"][1]["refused"] == "refused at the action"
    assert T.TRIP_RULES_NOTHING_DONE.strip() not in text and seen == ["turn", "turn"]


def test_closed_at_a_refusal_the_env_ends_the_trip_and_sends_no_sentence(tmp_path, monkeypatch, opened):
    """The env asks the gate again at each refusal under told (its own name for it, patched closed here): the trip ends naming the gate,
    and the text sent holds no word of the option (today's refusal). Control: open, the same step gets the sentence."""
    monkeypatch.setattr(mip_nav.env, "trip_rules_offer_problems", lambda: [T.TRIP_RULES_GATE])
    env = an_env(tmp_path / "c", "told")
    assert mip_step(env)(BAD) == [WALK_BOUND]
    assert env.ended is not None and T.TRIP_RULES_GATE in str(env.ended)
    monkeypatch.setattr(mip_nav.env, "trip_rules_offer_problems", lambda: [])
    assert mip_step(an_env(tmp_path / "o", "told"))(BAD)[0].endswith(T.TRIP_RULES_NOTHING_DONE)          # control


# ----- what the method side is given -------------------------------------------------------------------------------------------
L_STAR = 123.457      # a distinctive shortest-walk length for the made episode: its walk cap is max(2 L*, L* + 100 m) = 246.914


def _leaks(text):
    from mapnav_eval.run_config import walk_cap_m
    cap = walk_cap_m(L_STAR)
    marks = {repr(L_STAR), repr(cap), f"{L_STAR:.2f}", f"{cap:.2f}", f"{L_STAR:.1f}", f"{cap:.1f}", "123457", "246914"}
    return sorted(mark for mark in marks if mark in text)


def _command(spec):
    """The method command the runner builds for a spec, as an episode builds it (pin_design_contract.build's call)."""
    from mapnav_runner import designs, episode
    call = designs.MethodCall(python="<python>", map_path=Path("/E/map.png"), request="Go", level=spec.level,
                              adapter_path=Path("/T/adapter.json"), records=Path("/T/method"), models=spec.models,
                              budgets=spec.budgets, executables=spec.executables, options=spec.options,
                              model_timeout_s=spec.model_timeout_s, start_pose_map=None, plugins=(),
                              caps=episode.method_caps(spec.caps), success_radius_m=spec.success_radius_m,
                              robot_card="/T/card.json" if designs.get("mip_nav").reads_card(spec.options) else None,
                              episode={"episode_id": "area_C-L2-dev-0029", "repeat": 0})
    return designs.get("mip_nav").command(call)


def _plain(kwargs):
    """What navigate hands the trip, its JSON values only (the recorders' parts left out): a dict of the same keys."""
    out = {}
    for key, value in kwargs.items():
        try:
            out[key] = json.loads(json.dumps(value, default=lambda part: f"<{type(part).__name__}>"))
        except (TypeError, ValueError):
            out[key] = type(value).__name__
    return out


def test_told_the_method_side_gets_what_untold_gets_but_the_value_and_no_cap_or_length(tmp_path, monkeypatch, opened, capsys):
    """The runner's plan of the pinned episode with its row's shortest walk made distinctive (``L_STAR``), the gate open in the
    harness's process: the method command the runner builds under told is untold's but the option's value, and its --caps holds the
    walk cap null; neither holds the cap's value or L*. Then navigate with that --caps and recorders: what it hands the trip under told
    is untold's but trip_rules, its ledger's walk null; and the trip's overrides under told are untold's and one more, none of them
    holding the cap's value or L*. Control: the plan's own caps hold the made cap (so the search sees it where it is)."""
    import shutil
    from mapnav_runner import episode
    real = episode.truth_mod.episode
    monkeypatch.setattr(episode.truth_mod, "episode", lambda episode_id: {**real(episode_id), "ref_length_m": L_STAR})
    with monkeypatch.context() as patch:
        switched_in_the_harness_s_process(tmp_path, patch, True)
        told, untold = make_spec({"trip_rules": "told"}), make_spec({})
    assert _leaks(json.dumps(told.caps)) and told.caps == untold.caps                                   # control: the cap is there
    told_cmd, untold_cmd = _command(told), _command(untold)
    at = untold_cmd.index("--trip-rules")
    assert untold_cmd[at + 1] == "untold" and told_cmd == [*untold_cmd[:at + 1], "told", *untold_cmd[at + 2:]]
    caps = told_cmd[told_cmd.index("--caps") + 1]
    assert json.loads(caps)["max_walk_m"] is None
    assert _leaks(" ".join(told_cmd)) == [] and _leaks(" ".join(untold_cmd)) == []
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    folder = tmp_path / "nav"
    for value in ("untold", "told"):
        shutil.rmtree(folder, ignore_errors=True)
        folder.mkdir()
        assert cli.main(navigate_argv("U", folder, caps=caps) + ["--trip-rules", value]) == 0, capsys.readouterr().err
    first, second = _plain(trips[0]), _plain(trips[1])
    assert first.pop("trip_rules") == "untold" and second.pop("trip_rules") == "told"
    # the method's config hash names every option's value (harness_config), so it differs with the value, and with nothing else
    assert first["run_info"].pop("config_sha256") != second["run_info"].pop("config_sha256") and first == second
    assert trips[1]["ledger"].limits.max_distance_m is None
    assert _leaks(json.dumps([first, second])) == [] and _leaks(" ".join(navigate_argv("U", folder, caps=caps))) == []
    plain = overrides()
    ruled = overrides(trip_rules="told")
    assert ruled[:-1] == plain and _leaks(" ".join(ruled)) == []
