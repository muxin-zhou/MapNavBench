"""The option ``map_gap`` (stated, stated_reading) on every path into a run (round 3 T12): with the gate switched off (a patch; in the
runner's plan, which asks the harness in a process of its own, a sitecustomize on that process's path) every path refuses both values
in the gate's one sentence, before any record: the plan's check, the runner's plan, ``MipNavTrip``, navigate (its own refusal, apart
from the plan's, in U and K), the trip's overrides and the briefing's text, and the env at a map turn; the gate as the code sets it (on
since the owner's yes for test rows, docs/DECISIONS.md fw-47) admits both values on each path, the runner's plan included, with no
patch, and T12's refusals stay; with the gate patched open every path admits them with any setting and other option, any cell (stated_reading: any but the
routes cells), a blank map with stated too (O40: its briefing is the shown run's), and refuses a withheld map, stated_reading where
the map turn sends no reading (a blank map, map_text none) and stated_reading with a routes cell, each in its own sentence, at the
plan's check, navigate and the trip in the same words; the briefing is the variant's own with one line added before the sentence on
where the robot is, as MIP composes it; the run is a row of its own, alone and with arrival_mark depth; and with the option off
nothing a run offers changes. No model is called: navigate's seat, connection and trip are recorders (navigate_stub), and the one
trip here runs MIP's scripted endpoint."""
import json
from pathlib import Path
import subprocess
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.memory import Rig
from mapnav_agent.testing.command_contract import set_keys
from mapnav_toolkit.refusal import Refused

import mip_nav.trip
from mip_nav import cli
from mip_nav.trip import (GRAPH_VARIANTS, MAP_GAP_NO_READING, MAP_GAP_ROUTES, ROUTES_CELLS, MAP_GAP_WITHHELD, NO_MAP_VARIANT, MipNavTrip, Seat,
                          briefing_system, map_gap_system, quoted)

from navigate_stub import captured
from test_tracked_position_run import _HOOK, AT_ACTIONS, check, u_argv

VALUES = ("stated", "stated_reading")
RIG = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.5, camera="cam")
LU = ("localize", "declare_unreachable")
KEEPS = SimpleNamespace(keeps_depth=True)
SHOWN = ("map2world_u", "map2world_k", "map2world_oracle", *GRAPH_VARIANTS.values())     # every briefing that shows a map
START_POSE = {"fx": 0.25, "fy": 0.5, "heading_map_deg": 90.0}


def gate(value):
    return f"map_gap {value}: " + T.MAP_GAP_GATE


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", True)


def a_trip(folder, executor=KEEPS, **kwargs):
    """A trip (setting U unless told otherwise, a shown map of 800 x 400 with a stand-in parse, localize), made and not run."""
    from PIL import Image
    folder = Path(folder)                 # the real trip and seat, imported before any test's recorder replaces them
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "map.png"
    Image.new("RGB", (800, 400), (240, 236, 220)).save(map_path)
    topology = folder / "topology.json"
    topology.write_text('{"schema_version": "a stand-in", "nodes": [], "edges": []}')
    options = {"map_path": map_path, "map_topology": topology, "step_actions": LU, **kwargs}
    if options["map_path"] is None or options.get("map_blank") or options.get("map_text") == "none":
        options["map_topology"] = None
    return MipNavTrip(request="Go", seat=Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=executor,
                      trip_dir=folder / "trip", arrival_m=3.0, **options)


def overrides(**kwargs):
    options = dict(longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u", step_actions=LU, picture=(800, 400))
    return mip_nav.trip.prompt_overrides(RIG, **{**options, **kwargs})


def make_spec(options):
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    return episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)


def switched_in_the_harness_s_process(tmp_path, monkeypatch, approved):
    """The runner asks the harness's check in a process of its own (``designs._ask``), which no patch of this process reaches: put a
    ``sitecustomize`` first on that process's path that sets the switch to ``approved`` at its start, as a patch would."""
    from mapnav_runner import designs
    site = tmp_path / f"site_{approved}"
    site.mkdir(exist_ok=True)
    (site / "sitecustomize.py").write_text(f"import mapnav_agent.tools as T\nT.MAP_GAP_WORDS_APPROVED = {approved}\n")
    real = designs.Design.python_path
    monkeypatch.setattr(designs.Design, "python_path", lambda self: [str(site), *real(self)])


def navigate_argv(setting, folder):
    return (u_argv if setting == "U" else _HOOK.argv)(folder)


# ----- the gate switched off (a patch) -------------------------------------------------------------------------------------------
@pytest.mark.parametrize("value", VALUES)
def test_switched_off_every_path_refuses_the_option_in_the_gate_s_sentence(tmp_path, monkeypatch, capsys, value):
    """The switch turned off (a patch of the module's flag, as before fw-47): the plan's check (alone, beside arrival_mark depth,
    working_map graph, position tracked, the odometry line, and with a withheld map, where the gate comes first), MipNavTrip with no
    folder made (U, K, the oracle level), the overrides, the briefing's text, and navigate in U and K with nothing connected, each
    refuse in the gate's one sentence, which says the words are switched off and names the switch and fw-47. Controls: the same paths
    admit map_gap off; navigate admits the value once the gate is patched open."""
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", False)
    assert T.MAP_GAP_WORDS_APPROVED is False and cli.MAP_GAP_OPTION.values[0] == "off"
    assert "are switched off" in T.MAP_GAP_GATE and "MAP_GAP_WORDS_APPROVED is False" in T.MAP_GAP_GATE and "fw-47" in T.MAP_GAP_GATE
    for options in ({}, {"arrival_mark": "depth"}, {"working_map": "graph"}, {"position": "tracked"}, {"odometry": "line"},
                    {"map_condition": "withheld", "map_text": "none"}):
        status, err = check({"map_gap": value, **options}, capsys)
        assert status == 2 and err.startswith(gate(value) + " (options "), options
    assert check({"map_gap": "off"}, capsys)[0] == 0                                                  # control
    for name, kwargs in (("u", {}), ("k", {"start_pose": START_POSE}), ("oracle", {"oracle": object()})):
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / name, map_gap=value, **kwargs)
        assert str(refused.value) == gate(value) and not (tmp_path / name / "trip").exists(), name
    assert a_trip(tmp_path / "off", map_gap="off").map_gap == "off"                                 # control
    with pytest.raises(ValueError) as refused:
        overrides(map_gap=value)
    assert str(refused.value) == T.MAP_GAP_GATE
    with pytest.raises(ValueError) as refused:
        map_gap_system("map2world_u")
    assert str(refused.value) == T.MAP_GAP_GATE
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for setting in ("U", "K"):
        (tmp_path / f"nav{setting}").mkdir()
        assert cli.main(navigate_argv(setting, tmp_path / f"nav{setting}") + ["--map-gap", value]) == 2
        assert gate(value) in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "navU" / "trip").exists()
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", True)                       # control: the same command, the gate open
    (tmp_path / "nav2").mkdir()
    assert cli.main(u_argv(tmp_path / "nav2") + ["--map-gap", value]) == 0 and trips[-1]["map_gap"] == value


def test_switched_off_the_runner_s_plan_refuses_it_in_its_own_process(tmp_path, monkeypatch):
    """The runner's plan (make_spec: the harness's check in a process of its own) with the switch turned off in that process (a
    sitecustomize first on its path): both values are refused there in the gate's sentence, alone and beside arrival_mark depth.
    Controls: off is planned with no row label under the same path; the same path with the switch set True in that process plans
    each value (so the refusal is the switch's, not the path's)."""
    from mapnav_runner import episode
    with monkeypatch.context() as patch:
        switched_in_the_harness_s_process(tmp_path, patch, False)
        for value in VALUES:
            for options in ({"map_gap": value}, {"map_gap": value, "arrival_mark": "depth"}):
                with pytest.raises(ValueError) as refused:
                    make_spec(options)
                assert gate(value) in str(refused.value), options
        plain = make_spec({"map_gap": "off"})
        assert plain.options["map_gap"] == "off" and episode.row_label(plain) is None              # control
    with monkeypatch.context() as patch:                                                          # control: the same path, on
        switched_in_the_harness_s_process(tmp_path, patch, True)
        assert [make_spec({"map_gap": v}).options["map_gap"] for v in VALUES] == list(VALUES)


@pytest.mark.parametrize("setting", ["U", "K"])
def test_navigate_s_own_refusal_holds_without_the_plan_s(tmp_path, monkeypatch, capsys, setting):
    """navigate refuses the switched-off gate itself, not only through the plan's check that preflight runs, in setting U and in
    setting K: with the switch turned off (the test's patch) but open during preflight alone, it still refuses, before anything is
    connected. Control: open throughout, it hands the trip the option."""
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", False)
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    real = cli.preflight

    def preflight_open(args, contract):
        was, T.MAP_GAP_WORDS_APPROVED = T.MAP_GAP_WORDS_APPROVED, True
        try:
            return real(args, contract)
        finally:
            T.MAP_GAP_WORDS_APPROVED = was           # the value it found: the test's patch, off
    monkeypatch.setattr(cli, "preflight", preflight_open)
    (tmp_path / "nav").mkdir()
    assert cli.main(navigate_argv(setting, tmp_path / "nav") + ["--map-gap", "stated"]) == 2
    assert gate("stated") in capsys.readouterr().err and not trips and not connects
    assert T.MAP_GAP_WORDS_APPROVED is False
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", True)
    monkeypatch.setattr(cli, "preflight", real)
    (tmp_path / "nav2").mkdir()
    assert cli.main(navigate_argv(setting, tmp_path / "nav2") + ["--map-gap", "stated"]) == 0                         # control
    assert trips[-1]["map_gap"] == "stated" and (trips[-1]["start_pose"] is not None) == (setting == "K")


def test_switched_off_at_a_map_turn_the_env_ends_the_trip_and_sends_no_reading_words(tmp_path, monkeypatch, opened):
    """The env asks the gate again at each map turn under stated_reading (its own name for it, patched off here while the trip's
    start found it open): the map turn sends nothing, the trip ends in error naming the gate, and no text of the trip holds the
    reading's words. Scripted endpoint, no model."""
    import mip_nav.env
    from standin import run
    monkeypatch.setattr(mip_nav.env, "map_gap_offer_problems", lambda: [T.MAP_GAP_GATE])
    moves = [["observe", {"target": "world"}], ["observe", {"target": "map"}], ["step", {"actions": [{"turn": 30}]}]]
    result, events, _ = run(tmp_path, moves=moves, step_actions=LU, map_gap="stated_reading")
    assert result["termination"] == "error" and T.MAP_GAP_GATE in json.dumps(result["details"])
    assert T.MAP_GAP_READING not in json.dumps(events) and "this is the topological map" not in json.dumps(events)


# ----- the gate as the code sets it (on since fw-47), no patch -------------------------------------------------------------------
def test_by_default_every_path_admits_the_option_and_t12_s_refusals_stay(tmp_path, monkeypatch, capsys):
    """With no patch (the switch as the code sets it, the owner's yes for test rows, docs/DECISIONS.md fw-47): the plan's check
    admits both values (alone, beside arrival_mark depth, position tracked, working_map graph, the odometry line, map_text list, and
    stated with a blank map); the runner's plan (make_spec: the harness's check in a process of its own, which no patch reaches) plans
    each as a row of its own, alone and beside arrival_mark depth, and reads nothing more; MipNavTrip makes the trip (stated_reading
    with the reading's words for the map turn), the overrides and the briefing's text take the sentence, and navigate in U (beside
    arrival_mark depth too) and in K hands the trip the option. The default does not move (map_gap off). T12's refusals stay, each in
    its own words, at the plan's check, the runner's plan and the trip: a withheld map, stated_reading with a blank map or map_text
    none, stated_reading with a routes cell. Controls: a run that asks for nothing is planned with map_gap off and no row label;
    another option's own need still refuses by its own words."""
    from mapnav_runner import designs, episode
    assert T.MAP_GAP_WORDS_APPROVED is True and T.map_gap_offer_problems() == []
    assert cli.MAP_GAP_OPTION.values[0] == "off"
    for value in VALUES:
        for options in ({}, {"arrival_mark": "depth"}, {"position": "tracked"}, {"working_map": "graph"}, {"odometry": "line"},
                        {"map_text": "list"}):
            assert check({"map_gap": value, **options}, capsys)[0] == 0, (value, options)
    assert check({"map_gap": "stated", "map_condition": "blank"}, capsys)[0] == 0
    status, err = check({"map_gap": "stated", "position": "tracked", "map_condition": "blank"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_SHOWN in err                                       # control
    refusals = [({"map_gap": "stated", "map_condition": "withheld", "map_text": "none"}, MAP_GAP_WITHHELD.format(value="stated")),
                ({"map_gap": "stated_reading", "map_condition": "blank"}, MAP_GAP_NO_READING.format(cause="map_condition blank")),
                ({"map_gap": "stated_reading", "map_text": "none"}, MAP_GAP_NO_READING.format(cause="map_text none")),
                ({"map_gap": "stated_reading", "cell": ROUTES_CELLS[0]}, MAP_GAP_ROUTES.format(cell=ROUTES_CELLS[0]))]
    for options, words in refusals:
        status, err = check(options, capsys)
        assert status == 2 and err.startswith(words + " (options "), options
        with pytest.raises(ValueError) as refused:
            make_spec(options)
        assert words in str(refused.value), options
    plain = make_spec({})
    assert plain.options["map_gap"] == "off" and episode.row_label(plain) is None                     # control
    stated, reading = make_spec({"map_gap": "stated"}), make_spec({"map_gap": "stated_reading"})
    both = make_spec({"map_gap": "stated_reading", "arrival_mark": "depth"})
    assert episode.row_label(stated) == "ablation map_gap=stated" and episode.row_label(reading) == "ablation map_gap=stated_reading"
    assert episode.row_label(both) == "ablation arrival_mark=depth, ablation map_gap=stated_reading"
    assert designs.get("mip_nav").reads_in(reading.options) == designs.get("mip_nav").reads_in(plain.options) == ("rgb",)
    assert a_trip(tmp_path / "s", map_gap="stated").map_turn_head is None
    assert a_trip(tmp_path / "r", map_gap="stated_reading").map_turn_head == T.MAP_GAP_READING
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "w", map_gap="stated", **WITHHELD)
    assert str(refused.value) == MAP_GAP_WITHHELD.format(value="stated") and not (tmp_path / "w" / "trip").exists()
    assert map_gap_system("map2world_u").count(T.MAP_GAP_SENTENCE) == 1
    for value in VALUES:
        assert overrides(map_gap=value)[-1] == f"prompts.system={quoted(map_gap_system('map2world_u'))}"
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name, argv, extra in (("u", u_argv, ["--map-gap", "stated"]), ("ur", u_argv, ["--map-gap", "stated_reading"]),
                              ("mark", u_argv, ["--map-gap", "stated_reading", "--arrival-mark", "depth"]),
                              ("k", _HOOK.argv, ["--map-gap", "stated_reading"])):
        (tmp_path / name).mkdir()
        assert cli.main(argv(tmp_path / name) + extra) == 0, name
    assert [t["map_gap"] for t in trips] == ["stated", "stated_reading", "stated_reading", "stated_reading"]
    assert trips[2]["arrival_mark"] == "depth" and trips[3]["start_pose"] is not None


# ----- the gate patched open: what each value needs ----------------------------------------------------------------------------
WITHHELD = {"map_path": None, "map_text": "none", "step_actions": ("declare_unreachable",)}     # the trip's withheld map


@pytest.mark.parametrize("value", VALUES)
def test_patched_open_a_withheld_map_is_refused_in_its_own_sentence(tmp_path, monkeypatch, capsys, opened, value):
    """A withheld map, at the plan's check, the trip and navigate (its own refusal, preflight blind to the option), in its sentence
    with the value named, before any record. Control: the same paths with map_gap off are admitted."""
    words, options = MAP_GAP_WITHHELD.format(value=value), {"map_condition": "withheld", "map_text": "none"}
    status, err = check({"map_gap": value, **options}, capsys)
    assert status == 2 and err.startswith(words + " (options ")
    assert check({"map_gap": "off", **options}, capsys)[0] == 0                                      # control
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t", map_gap=value, **WITHHELD)
    assert str(refused.value) == words and not (tmp_path / "t" / "trip").exists()
    assert a_trip(tmp_path / "off", map_gap="off", **WITHHELD).map_gap == "off"                    # control
    navigate_blind(tmp_path, monkeypatch, capsys, ["--map-gap", value, *flags(options)], words)


NO_READING = [({"map_text": "none"}, {"map_text": "none"}, "map_text none"),
              ({"map_condition": "blank"}, {"map_blank": True}, "map_condition blank"),
              ({"map_condition": "blank", "map_text": "none"}, {"map_blank": True, "map_text": "none"}, "map_condition blank")]


@pytest.mark.parametrize("options,trip_kwargs,cause", NO_READING)
def test_patched_open_stated_reading_where_the_map_turn_sends_no_reading_is_refused_and_stated_is_not(
        tmp_path, monkeypatch, capsys, opened, options, trip_kwargs, cause):
    """stated_reading names a reading the map turn does not send under map_text none or with a blank map (whose turn is the white
    picture alone, O70): refused at the plan's check, the trip and navigate in its sentence, which names the cause. Controls: stated
    with the same options is admitted on the same paths (a blank map's briefing is the shown one's, O40), and stated_reading under
    parse, list and list_xy with a shown map."""
    words = MAP_GAP_NO_READING.format(cause=cause)
    status, err = check({"map_gap": "stated_reading", **options}, capsys)
    assert status == 2 and err.startswith(words + " (options ")
    assert check({"map_gap": "stated", **options}, capsys)[0] == 0                                   # control: stated admitted
    for shown in ({"map_gap": "stated_reading"}, {"map_gap": "stated_reading", "map_text": "list"},
                  {"map_gap": "stated_reading", "map_text": "list_xy"}):
        assert check(shown, capsys)[0] == 0, shown
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t", map_gap="stated_reading", **trip_kwargs)
    assert str(refused.value) == words and not (tmp_path / "t" / "trip").exists()
    stated = a_trip(tmp_path / "s", map_gap="stated", **trip_kwargs)                                  # control
    assert stated.map_gap == "stated" and stated.map_turn_head is None
    navigate_blind(tmp_path, monkeypatch, capsys, ["--map-gap", "stated_reading", *flags(options)], words)


def test_patched_open_navigate_hands_a_blank_map_s_trip_stated(tmp_path, monkeypatch, capsys, opened):
    """navigate with a blank map and map_gap stated hands the trip the option (the briefing's sentence, as with a shown map)."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(u_argv(tmp_path / "nav") + ["--map-gap", "stated", "--map-condition", "blank"]) == 0
    assert trips[-1]["map_gap"] == "stated" and trips[-1]["map_blank"] is True


def flags(options):
    return [word for name, value in options.items() for word in (f"--{name.replace('_', '-')}", value)]


def navigate_blind(tmp_path, monkeypatch, capsys, extra, words):
    """navigate's own refusal, in ``words``, with preflight's check made blind to the option (given the args with map_gap off), and
    the trip a recorder; control: the same command without the option hands the trip map_gap off."""
    import copy
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    real = cli.preflight

    def preflight_blind(args, contract):
        blind = copy.copy(args)
        blind.map_gap = "off"
        return real(blind, contract)
    with monkeypatch.context() as patch:
        patch.setattr(cli, "preflight", preflight_blind)
        (tmp_path / "nav").mkdir()
        capsys.readouterr()
        assert cli.main(u_argv(tmp_path / "nav") + extra) == 2
        assert words in capsys.readouterr().err and not trips and not connects
        (tmp_path / "nav_off").mkdir()
        off = [w for i, w in enumerate(extra) if not (w == "--map-gap" or (i and extra[i - 1] == "--map-gap"))]
        assert cli.main(u_argv(tmp_path / "nav_off") + off) == 0 and trips[-1]["map_gap"] == "off"          # control


@pytest.mark.parametrize("value", VALUES)
@pytest.mark.parametrize("options", [
    {}, {"map_text": "list"}, {"map_text": "list_xy"}, {"working_map": "graph"}, {"map_text": "list", "working_map": "on"},
    {"position": "tracked"}, {"odometry": "line"}, {"go_to": "point"}, {"arrival_mark": "depth"}, {"localize": "no"},
    {"declare_unreachable": "no"}, {"open_door": "yes"}, {"view_size": "full"}, {"robot_words": "small_robot"},
    {"cell": "map2world_jev"}, {"cell": "map2world_routes"}, {"cell": "map2world_free_routes"}, {"cell": "map2world_free_no_arrival"},
    {"cell": "map2world_free_tool"},
])
def test_patched_open_the_plan_s_check_admits_it_beside_every_other_option(opened, capsys, value, options):
    """Nothing but the gate and the needs above refuses it at the plan's check: every map_text that sends a reading, working_map on and
    graph, position, odometry, go_to, arrival_mark, localize, declare_unreachable, the door, the view size, the robot's words, the
    model's and the scripted cells, and with stated the routes cells (stated_reading with them: the test below). Control: each of
    these is what the check says without the option."""
    assert check(options, capsys)[0] == 0, options                                                   # control: without it
    if value == "stated_reading" and options.get("cell") in ROUTES_CELLS:
        return
    assert check({"map_gap": value, **options}, capsys)[0] == 0, options


@pytest.mark.parametrize("cell", ROUTES_CELLS)
def test_patched_open_stated_reading_with_a_routes_cell_is_refused_and_stated_is_not(tmp_path, monkeypatch, capsys, opened, cell):
    """The T12 review's S1: a routes cell's own words call the reading "your topological map", so stated_reading with it would name
    the reading two ways in one request: refused at the plan's check, the trip and navigate in its sentence, which names the cell.
    Controls: stated with the cell is admitted on the same paths; stated_reading with the default cell is admitted."""
    words = MAP_GAP_ROUTES.format(cell=cell)
    status, err = check({"map_gap": "stated_reading", "cell": cell}, capsys)
    assert status == 2 and err.startswith(words + " (options ")
    assert check({"map_gap": "stated", "cell": cell}, capsys)[0] == 0                               # control
    assert check({"map_gap": "stated_reading"}, capsys)[0] == 0                                     # control
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t", map_gap="stated_reading", cell=cell)
    assert str(refused.value) == words and not (tmp_path / "t" / "trip").exists()
    assert a_trip(tmp_path / "s", map_gap="stated", cell=cell).map_gap == "stated"                  # control
    navigate_blind(tmp_path, monkeypatch, capsys, ["--map-gap", "stated_reading", "--cell", cell], words)


@pytest.mark.parametrize("value", VALUES)
def test_patched_open_navigate_and_the_trip_admit_it_in_every_setting(tmp_path, monkeypatch, opened, value):
    """navigate in U (beside arrival_mark depth and position tracked too) and in K hands the trip the option; the trip admits it in U,
    K, the oracle level, beside position tracked, arrival_mark depth, go_to point and the odometry line. Nothing it shows the navigator
    is a new channel (the map and its reading are shown already)."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name, argv, extra in (("u", u_argv, []), ("mark", u_argv, ["--arrival-mark", "depth"]),
                              ("tracked", u_argv, ["--position", "tracked"]), ("k", _HOOK.argv, [])):
        (tmp_path / name).mkdir()
        assert cli.main(argv(tmp_path / name) + ["--map-gap", value] + extra) == 0, name
    assert [t["map_gap"] for t in trips] == [value] * 4 and trips[3]["start_pose"] is not None
    (tmp_path / "plain").mkdir()
    assert cli.main(u_argv(tmp_path / "plain")) == 0 and trips[-1]["map_gap"] == "off"                # control: the default
    assert trips[0]["sees"] == trips[-1]["sees"]
    for name, kwargs in (("u", {}), ("k", {"start_pose": START_POSE}), ("oracle", {"oracle": object()}),
                         ("tracked", {"position": "tracked", "step_actions": AT_ACTIONS}), ("mark", {"arrival_mark": "depth"}),
                         ("go", {"go_to": "point", "step_actions": ("go_to", *LU)}), ("line", {"odometry": "line"})):
        trip = a_trip(tmp_path / "trips" / name, map_gap=value, **kwargs)
        assert trip.map_gap == value and trip.map_turn_head == (T.MAP_GAP_READING if value == "stated_reading" else None), name
    with pytest.raises(ValueError, match="map_gap is one of"):
        a_trip(tmp_path / "trips" / "bad", map_gap="on")


# ----- the briefing: the variant's own text with one line added -----------------------------------------------------------------
@pytest.mark.parametrize("variant", [*SHOWN, NO_MAP_VARIANT])
def test_the_variant_s_system_text_is_read_as_yaml_reads_it(variant):
    """``briefing_system`` reads each variant file's system block exactly as YAML does (held to YAML itself here)."""
    import yaml
    assert briefing_system(variant) == yaml.safe_load((mip_nav.trip.BRIEFINGS / f"{variant}.yaml").read_text(encoding="utf-8"))["system"]


@pytest.mark.parametrize("variant", SHOWN)
def test_the_gap_sentence_is_one_line_directly_before_the_sentence_on_where_the_robot_is(opened, variant):
    """The system text under the option is the variant's own with exactly one line added, the gap sentence, at the start of the
    paragraph after the request, directly before the sentence on where the robot is on the map, in that paragraph; nothing else
    moves. The no-map briefing has no map to speak of: refused."""
    base, gapped = briefing_system(variant).split("\n"), map_gap_system(variant).split("\n")
    at = base.index('"{instruction}"') + 2
    assert base[at - 1] == "" and base[at] and base[at + 1] == ""          # the paragraph is one line in every variant of ours
    assert gapped == [*base[:at], T.MAP_GAP_SENTENCE, *base[at:]]
    assert gapped[at - 1] == "" and gapped[at + 1] == base[at] and gapped[at + 2] == ""      # one paragraph, the gap sentence first
    assert base[at].startswith(("The map does not show where you are", "Your map marks your start"))
    with pytest.raises(ValueError, match="no-map briefing"):
        map_gap_system(NO_MAP_VARIANT)


@pytest.mark.parametrize("variant", SHOWN)
@pytest.mark.parametrize("card", [False, True])
def test_the_overrides_add_the_system_text_alone_and_with_off_they_are_the_base_s(opened, variant, card):
    """Under either value the overrides are the base's and one more, last: ``prompts.system`` = the gapped system text; under off
    they are byte for byte those of a run that never heard of the option. The same for both values (the reading's words are the
    env's, not the briefing's)."""
    from mapnav_toolkit.robot_card import card_path, load_card
    kwargs = dict(variant=variant, card=load_card(card_path("go2_harness")) if card else None,
                  start_pose=START_POSE if variant.startswith("map2world_k") else None, graph=variant in GRAPH_VARIANTS.values())
    base = overrides(**kwargs)
    assert overrides(map_gap="off", **kwargs) == base and not [o for o in base if o.startswith("prompts.system=")]
    for value in VALUES:
        assert overrides(map_gap=value, **kwargs) == [*base, f"prompts.system={quoted(map_gap_system(variant))}"], value


def rendered(variant, map_gap, card_id=None):
    """What MIP's own code renders for the briefing (tests/words.py, in MIP's interpreter), as golden_words.py renders it."""
    from golden_words import HERE, PICTURE, REQUEST, RIG as WORDS_RIG, VARIANTS, card, default_actions
    from mip_nav.trip import mip_python, prompt_overrides
    setting = variant.replace("_graph", "")
    found = prompt_overrides(WORDS_RIG, longest_walk_m=20.0, arrival_m=3.0, start_pose=VARIANTS.get(setting), variant=variant,
                             card=None if card_id is None else card(card_id), step_actions=default_actions(variant), picture=PICTURE,
                             graph=variant in GRAPH_VARIANTS.values(), map_gap=map_gap)
    done = subprocess.run([mip_python(), str(HERE / "words.py"), "map2world_minimal", REQUEST, "harness=cc", "model=opus-5.5", *found],
                          capture_output=True, text=True, timeout=120)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout)


@pytest.mark.parametrize("variant,card_id", [(v, None) for v in SHOWN] + [("map2world_u", "go2_harness"), ("map2world_k", "go2_harness")])
def test_as_mip_composes_it_the_briefing_gains_one_line_and_nothing_else_moves(opened, variant, card_id):
    """As MIP's own code composes the briefing (its runner's compose, its ToolSet), for every briefing that shows a map and the card's
    fragments: under stated the system prompt is the off one with exactly one line added, the gap sentence, first in the paragraph
    after the request and directly before the sentence on where the robot is (U and the owned map's U: "The map does not show where
    you are."; K: "Your map marks your start: ..."; the oracle level: its own "The map does not show where you are; ..."); the first
    message and every tool's description are byte for byte the off run's; stated_reading's briefing is stated's. The off rendering is
    the pinned golden's (so off is the base's)."""
    from golden_words import GOLDEN
    off, on = rendered(variant, "off", card_id), rendered(variant, "stated", card_id)
    if card_id is None and variant in ("map2world_u", "map2world_k", "map2world_oracle", *GRAPH_VARIANTS.values()):
        assert off == json.loads((GOLDEN / f"{variant}.json").read_text())                    # control: the off text is the golden
    lines, gapped = off["system"].split("\n"), on["system"].split("\n")
    at = lines.index('"Take me to the bus shelter by the park."') + 2
    assert gapped == [*lines[:at], T.MAP_GAP_SENTENCE, *lines[at:]]
    where = "Your map marks your start: " if variant.startswith("map2world_k") else "The map does not show where you are"
    assert gapped[at - 1] == "" and gapped[at] == T.MAP_GAP_SENTENCE and gapped[at + 1].startswith(where) and gapped[at + 2] == ""
    assert on["system"].count(T.MAP_GAP_SENTENCE) == 1 and on["tools"] == off["tools"] and on["first_message"] == off["first_message"]
    assert T.MAP_GAP_SENTENCE not in json.dumps(on["tools"]) and T.MAP_GAP_SENTENCE not in on["first_message"]
    assert rendered(variant, "stated_reading", card_id) == on


# ----- the row --------------------------------------------------------------------------------------------------------------------
def test_a_run_with_the_map_gap_is_a_row_of_its_own_alone_and_with_the_measured_arrival():
    """Through the harness's real check in a process of its own (the switch as the code sets it, on since fw-47): the row label names
    map_gap=stated or map_gap=stated_reading, alone and beside arrival_mark=depth; a run without it has none; its resolved options
    differ (so its config_sha256 does); stated and stated_reading are two rows; the option is no localizing run and reads nothing
    more."""
    from mapnav_runner import designs, episode
    stated, reading = make_spec({"map_gap": "stated"}), make_spec({"map_gap": "stated_reading"})
    both, mark, off = make_spec({"map_gap": "stated", "arrival_mark": "depth"}), make_spec({"arrival_mark": "depth"}), make_spec({})
    assert episode.row_label(stated) == "ablation map_gap=stated" and episode.row_label(reading) == "ablation map_gap=stated_reading"
    assert episode.row_label(both) == "ablation arrival_mark=depth, ablation map_gap=stated"
    assert episode.row_label(mark) == "ablation arrival_mark=depth" != episode.row_label(both)
    assert episode.row_label(off) is None and off.options["map_gap"] == "off" and stated.options != off.options
    design = designs.get("mip_nav")
    assert design.ablations_in({"map_gap": "stated"}) == ["map_gap=stated"] and design.ablations_in({}) == []
    assert not design.localizing_in({"map_gap": "stated", "localize": "no"})
    assert design.reads_in({"map_gap": "stated_reading"}) == design.reads_in({}) == ("rgb",)
