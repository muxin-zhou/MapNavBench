"""The option ``go_to=point`` on every path into a run (round 3 T5): the gate switched off (a patch; in the runner's plan, which asks the
harness in a process of its own, a sitecustomize on that process's path) refuses it on each path (the plan's check, the runner's plan,
``MipNavTrip``, navigate, the trip's overrides, step's text) in its one sentence, before any record; the gate as the code sets it (on
since the owner's yes for test rows, docs/DECISIONS.md fw-42) admits it on each path, the runner's plan included, with no patch; with
the gate patched open every path admits it, with any map condition, map_text,
working_map, position, odometry, cell and setting, and the trip refuses an executor that keeps no depth; the run is a row of its own,
alone and with position tracked or the odometry line; it reads the rig's depth and shows the navigator depth_point (the runner's check
of a record's channels with and without that declaration: test_wire_go_to.py); and with the option off nothing a run offers
changes."""
from pathlib import Path
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.memory import Rig
from mapnav_toolkit.refusal import Refused

import mip_nav.trip
from mip_nav import cli

from navigate_stub import captured
from mapnav_agent.testing.command_contract import set_keys
from test_tracked_position_run import _HOOK, AT_ACTIONS, check, u_argv

POINT = {"go_to": "point"}
GATE = "go_to point: " + T.GO_TO_GATE
RIG = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.5, camera="cam")
KEEPS = SimpleNamespace(keeps_depth=True)            # an executor that keeps depth, as connect's (depth_tap) does
GO_ACTIONS = ("go_to", "localize", "declare_unreachable")


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)


def a_trip(folder, executor=KEEPS, **kwargs):
    """A trip with go_to point unless told otherwise (setting U, a shown map of 800 x 400 with a stand-in parse, localize), on
    ``executor`` (by default one that keeps depth); made as test_tracked_position_run's ``a_trip`` makes one."""
    from PIL import Image
    from mip_nav.trip import MipNavTrip, Seat
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "map.png"
    Image.new("RGB", (800, 400), (240, 236, 220)).save(map_path)
    topology = folder / "topology.json"
    topology.write_text('{"schema_version": "a stand-in", "nodes": [], "edges": []}')
    options = {"map_path": map_path, "map_topology": topology, "step_actions": GO_ACTIONS, "position": "off", "go_to": "point", **kwargs}
    if options["map_path"] is None or options.get("map_blank") or options.get("map_text") == "none":
        options["map_topology"] = None
    return MipNavTrip(request="Go", seat=Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=executor,
                      trip_dir=folder / "trip", arrival_m=3.0, **options)


def overrides(**kwargs):
    options = dict(longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u", step_actions=("localize", "declare_unreachable"),
                   picture=(800, 400))
    return mip_nav.trip.prompt_overrides(RIG, **{**options, **kwargs})


def test_switched_off_every_path_refuses_the_option_in_its_sentence(tmp_path, monkeypatch, capsys):
    """The switch turned off (a function's patch, as before fw-42): the plan's check (before any other need: with a withheld map, with
    position tracked, with the odometry line), MipNavTrip with no folder made (with position off and with position tracked), the
    overrides, step's text, and navigate with nothing connected each refuse in the gate's one sentence, which says the words are
    switched off and names the switch and fw-42. Control: the same paths admit go_to off, and navigate admits point once the gate is
    patched open."""
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", False)
    assert T.GO_TO_WORDS_APPROVED is False and cli.GO_TO_OPTION.values[0] == "off"
    assert "are switched off" in GATE and "GO_TO_WORDS_APPROVED is False" in GATE and "fw-42" in GATE
    for options in (POINT, {**POINT, "map_condition": "withheld", "map_text": "none"}, {**POINT, "position": "tracked"},
                    {**POINT, "odometry": "line"}):
        status, err = check(options, capsys)
        assert status == 2 and err.startswith(GATE + " (options "), options
    assert check({"go_to": "off"}, capsys)[0] == 0                                                   # control
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t")
    assert str(refused.value) == GATE and not (tmp_path / "t" / "trip").exists()
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "tt", position="tracked", step_actions=("go_to", *AT_ACTIONS))
    assert str(refused.value) == GATE and not (tmp_path / "tt" / "trip").exists()
    assert a_trip(tmp_path / "off", step_actions=("localize",), go_to="off").go_to == "off"         # control
    with pytest.raises(ValueError) as refused:
        overrides(step_actions=GO_ACTIONS, go_to=(20, 1))
    assert str(refused.value) == T.GO_TO_GATE
    with pytest.raises(ValueError) as refused:
        T.step_parts(20, 3, GO_ACTIONS, (800, 400), go_to_max_m=20, go_to_stop_m=1)
    assert str(refused.value) == T.GO_TO_GATE
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(u_argv(tmp_path / "nav") + ["--go-to", "point"]) == 2
    assert GATE in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "nav" / "trip").exists()
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)                                   # control: the same command, the gate open
    (tmp_path / "nav2").mkdir()
    assert cli.main(u_argv(tmp_path / "nav2") + ["--go-to", "point"]) == 0 and trips[-1]["go_to"] == "point"
    assert trips[-1]["step_actions"][0] == "go_to" and "depth_point" in trips[-1]["sees"]


def switched_off_in_the_harness_s_process(tmp_path, monkeypatch, approved):
    """The runner asks the harness's check in a process of its own (``designs._ask``), which no patch of this process reaches: put a
    ``sitecustomize`` first on that process's path that sets the switch to ``approved`` at its start, as a patch would."""
    from mapnav_runner import designs
    site = tmp_path / f"site_{approved}"
    site.mkdir()
    (site / "sitecustomize.py").write_text(f"import mapnav_agent.tools as T\nT.GO_TO_WORDS_APPROVED = {approved!r}\n")
    real = designs.Design.python_path
    monkeypatch.setattr(designs.Design, "python_path", lambda self: [str(site), *real(self)])


def test_switched_off_the_runner_s_plan_refuses_it_in_its_own_process(tmp_path, monkeypatch):
    """The runner's plan (make_spec: the harness's check in a process of its own) with the switch turned off in that process: go_to
    point is refused there in the gate's sentence, alone and with the tracked position or the odometry line. Controls: go_to off is
    planned, with no row label, under the same path; the same path with the switch set True plans point (so the refusal is the
    switch's, not the path's)."""
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    with monkeypatch.context() as patch:
        switched_off_in_the_harness_s_process(tmp_path, patch, False)
        for options in (POINT, {**POINT, "position": "tracked"}, {**POINT, "odometry": "line"}):
            with pytest.raises(ValueError) as refused:
                spec(options)
            assert T.GO_TO_GATE in str(refused.value), options
        plain = spec({"go_to": "off"})
        assert plain.options["go_to"] == "off" and episode.row_label(plain) is None                   # control
    with monkeypatch.context() as patch:                                                              # control: the same path, on
        switched_off_in_the_harness_s_process(tmp_path, patch, True)
        assert spec(POINT).options["go_to"] == "point"


@pytest.mark.parametrize("setting", ["U", "K"])
def test_navigate_s_own_refusal_holds_without_the_plan_s(tmp_path, monkeypatch, capsys, setting):
    """navigate refuses the switched-off gate itself, not only through the plan's check that preflight runs, in setting U and in setting
    K: with the switch turned off (the test's patch) but open during preflight alone (and the trip a recorder), it still refuses, before
    anything is connected. Control: open throughout, it hands the trip the option."""
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", False)
    assert T.GO_TO_WORDS_APPROVED is False
    argv = u_argv if setting == "U" else _HOOK.argv
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    real = cli.preflight

    def preflight_open(args, contract):
        was, T.GO_TO_WORDS_APPROVED = T.GO_TO_WORDS_APPROVED, True
        try:
            return real(args, contract)
        finally:
            T.GO_TO_WORDS_APPROVED = was              # the value it found: the test's patch, off
    monkeypatch.setattr(cli, "preflight", preflight_open)
    (tmp_path / "nav").mkdir()
    assert cli.main(argv(tmp_path / "nav") + ["--go-to", "point"]) == 2
    assert GATE in capsys.readouterr().err and not trips and not connects
    assert T.GO_TO_WORDS_APPROVED is False
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)
    monkeypatch.setattr(cli, "preflight", real)
    (tmp_path / "nav2").mkdir()
    assert cli.main(argv(tmp_path / "nav2") + ["--go-to", "point"]) == 0 and trips[-1]["go_to"] == "point"      # control
    assert (trips[-1]["start_pose"] is not None) == (setting == "K")


def test_by_default_every_path_admits_the_option(tmp_path, monkeypatch, capsys):
    """With no patch (the switch as the code sets it, the owner's yes for test rows, docs/DECISIONS.md fw-42): the plan's check admits
    point (alone, with position tracked, with the odometry line, with a withheld map), the runner's plan (make_spec: the harness's check
    in a process of its own, which no patch reaches) plans it as a row of its own, alone and with position tracked or the odometry line,
    and reads depth for it; MipNavTrip makes the trip, step's text and the overrides take the sentence, and navigate in U (with position
    tracked and with the odometry line too) and in K hands the trip the option, with depth_point shown. The default does not move
    (go_to off). Controls: a run that asks for nothing is planned with go_to off, no row label and no depth read; another option's own
    need still refuses by its own words, beside point (position tracked with a blank map), at the check and at make_spec; the trip
    still refuses an executor that keeps no depth."""
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    assert T.GO_TO_WORDS_APPROVED is True and T.go_to_offer_problems() == []
    assert cli.GO_TO_OPTION.values[0] == "off"
    for options in (POINT, {**POINT, "position": "tracked"}, {**POINT, "odometry": "line"},
                    {**POINT, "map_condition": "withheld", "map_text": "none"}):
        assert check(options, capsys)[0] == 0, options
    status, err = check({**POINT, "position": "tracked", "map_condition": "blank"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_SHOWN in err                                       # control
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    plain = spec({})
    assert plain.options["go_to"] == "off" and episode.row_label(plain) is None                        # control
    alone, tracked, line = spec(POINT), spec({**POINT, "position": "tracked"}), spec({**POINT, "odometry": "line"})
    assert alone.options["go_to"] == "point" and episode.row_label(alone) == "ablation go_to=point"
    assert episode.row_label(tracked) == "ablation position=tracked, ablation go_to=point"
    assert episode.row_label(line) == "ablation odometry=line, ablation go_to=point"
    from mapnav_runner import designs
    assert designs.get("mip_nav").reads_in(alone.options) == ("rgb", "depth")
    assert designs.get("mip_nav").reads_in(plain.options) == ("rgb",)                                  # control
    with pytest.raises(ValueError, match="needs map_condition shown"):
        spec({**POINT, "position": "tracked", "map_condition": "blank"})                               # control
    assert a_trip(tmp_path / "t").go_to == "point"
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "none", executor=None)
    assert str(refused.value) == mip_nav.trip.GO_TO_KEEPS_NO_DEPTH                                     # control
    assert T.go_to_sentence(20, 1) in T.step_parts(20, 3, GO_ACTIONS, (800, 400), go_to_max_m=20, go_to_stop_m=1)[0]
    assert mip_nav.trip.quoted(T.go_to_sentence(20, 1))[1:-1] in "\n".join(overrides(step_actions=GO_ACTIONS, go_to=(20, 1)))
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name, argv, extra in (("u", u_argv, []), ("tracked", u_argv, ["--position", "tracked"]),
                              ("line", u_argv, ["--odometry", "line"]), ("k", _HOOK.argv, [])):
        (tmp_path / name).mkdir()
        assert cli.main(argv(tmp_path / name) + ["--go-to", "point"] + extra) == 0, name
    assert [t["go_to"] for t in trips] == ["point"] * 4 and all("depth_point" in t["sees"] for t in trips)
    assert trips[1]["position"] == "tracked" and trips[2]["odometry"] == "line" and trips[3]["start_pose"] is not None


@pytest.mark.parametrize("options", [
    POINT, {**POINT, "map_condition": "blank"}, {**POINT, "map_condition": "withheld", "map_text": "none"}, {**POINT, "map_text": "none"},
    {**POINT, "working_map": "graph"}, {**POINT, "map_text": "list", "working_map": "on"}, {**POINT, "position": "tracked"},
    {**POINT, "odometry": "line"}, {**POINT, "position": "tracked", "odometry": "line"}, {**POINT, "localize": "no"},
    {**POINT, "cell": "map2world_free_jev"}, {**POINT, "cell": "map2world_free_tool"}, {**POINT, "cell": "map2world_free_routes"},
    {**POINT, "open_door": "yes"}, {**POINT, "view_size": "full"},
])
def test_patched_open_the_plan_s_check_admits_it_everywhere(opened, capsys, options):
    """Nothing but the gate refuses it at the plan's check: any map condition, map_text, working_map, position, odometry, cell, view size.
    Control: an option's own need is still refused by its own words (position tracked with a blank map)."""
    assert check(options, capsys)[0] == 0, options
    status, err = check({**POINT, "position": "tracked", "map_condition": "blank"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_SHOWN in err


def test_patched_open_the_trip_admits_it_everywhere_and_refuses_an_executor_that_keeps_no_depth(tmp_path, opened):
    """The trip with a blank map, a withheld map, setting K, the oracle level, position tracked, the odometry line, working_map graph's
    neighbours aside (the plan's check above and the wire trips seed a real reading): each admitted. With an executor that keeps no depth
    (None, or one whose keeps_depth is False) it is refused, before any record, in its own sentence. Control: off, an executor that
    keeps none is admitted."""
    for name, kwargs in (("u", {}), ("blank", {"map_blank": True}), ("withheld", {"map_path": None, "map_text": "none",
                                                                                   "step_actions": ("go_to",)}),
                         ("k", {"start_pose": {"fx": 0.5, "fy": 0.5, "heading_map_deg": 0.0}}), ("oracle", {"oracle": object()}),
                         ("tracked", {"position": "tracked", "step_actions": ("go_to", *AT_ACTIONS)}), ("line", {"odometry": "line"})):
        with pytest.MonkeyPatch.context() as patch:
            patch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
            trip = a_trip(tmp_path / "trips" / name, **kwargs)
        assert trip.go_to == "point" and "depth_point" in trip.sees, name
    for executor in (None, SimpleNamespace(keeps_depth=False), SimpleNamespace()):
        folder = tmp_path / "trips" / f"no_depth_{len(str(executor))}"
        with pytest.raises(Refused) as refused:
            a_trip(folder, executor=executor)
        assert str(refused.value) == mip_nav.trip.GO_TO_KEEPS_NO_DEPTH and not (folder / "trip").exists()
    off = a_trip(tmp_path / "trips" / "off", executor=None, step_actions=("localize",), go_to="off")                # control
    assert off.go_to == "off" and "depth_point" not in off.sees
    with pytest.raises(ValueError, match="go_to is one of"):
        a_trip(tmp_path / "trips" / "bad", go_to="on")
    with pytest.raises(ValueError, match="step offers go_to exactly when"):
        a_trip(tmp_path / "trips" / "unoffered", step_actions=("localize",))


def test_the_overrides_hand_mip_the_sentence_and_with_off_they_are_the_base_s(opened):
    """With go_to, step's description holds its sentence with the trip's longest walk and stop distance, and only step's before-part
    changes; without it the overrides are byte for byte those of a run that never heard of the option."""
    base = overrides()
    assert overrides(go_to=None) == base
    pointing = overrides(step_actions=GO_ACTIONS, go_to=(20, 1))
    spelled = lambda text: mip_nav.trip.quoted(text)[1:-1]
    assert spelled(T.go_to_sentence(20, 1)) in "\n".join(pointing)
    assert [o.split("=", 1)[0] for o in pointing] == [o.split("=", 1)[0] for o in base]
    assert [o for o in pointing if o not in base] == [o for o in pointing if "step_before" in o]
    with pytest.raises(ValueError, match="go_to is offered exactly when"):
        overrides(step_actions=GO_ACTIONS)
    with pytest.raises(ValueError, match="go_to is offered exactly when"):
        overrides(go_to=(20, 1))


def test_the_trip_states_the_controller_s_numbers(tmp_path, opened):
    """The sentence's {max} is the trip's longest walk held to the controller's approach cap, its {stop} the controller's stop distance."""
    from mapnav_toolkit.controller import ControllerParams, WalkLimits
    from mip_nav.trip import MipNavBudgets
    executor = SimpleNamespace(keeps_depth=True, limits=WalkLimits(approach_cap_m=12.0), params=ControllerParams(default_stop_distance_m=1.5))
    trip = a_trip(tmp_path / "a", executor=executor, budgets=MipNavBudgets(longest_walk_m=30.0))
    assert trip.go_to_numbers == (12.0, 1.5)
    trip = a_trip(tmp_path / "b", executor=executor, budgets=MipNavBudgets(longest_walk_m=8.0))
    assert trip.go_to_numbers == (8.0, 1.5)


def test_a_run_with_go_to_is_a_row_of_its_own_alone_and_with_the_tracked_position_and_the_odometry_line():
    """Through the harness's real check (in a process of its own; the switch as the code sets it, on since fw-42): the row label names
    go_to=point, alone and beside position=tracked and odometry=line, and a run
    without it has none; its resolved options differ (so its config_sha256 does); it is not a localizing run by itself (it states
    nothing about the map); it reads depth. Control: the same ablations in a record pool apart in ./mapnav arrivals
    (framework/runner/tests/test_arrivals.py)."""
    from mapnav_runner import designs, episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    alone, tracked, line, off = spec(POINT), spec({**POINT, "position": "tracked"}), spec({**POINT, "odometry": "line"}), spec({})
    assert episode.row_label(alone) == "ablation go_to=point" and episode.row_label(off) is None
    assert episode.row_label(tracked) == "ablation position=tracked, ablation go_to=point"
    assert episode.row_label(line) == "ablation odometry=line, ablation go_to=point"
    assert episode.row_label(spec({"position": "tracked"})) == "ablation position=tracked" != episode.row_label(tracked)
    assert episode.row_label(spec({"odometry": "line"})) == "ablation odometry=line" != episode.row_label(line)
    assert alone.options["go_to"] == "point" and off.options["go_to"] == "off" and alone.options != off.options
    design = designs.get("mip_nav")
    assert design.ablations_in(POINT) == ["go_to=point"] and design.ablations_in({}) == []
    assert not design.localizing_in({**POINT, "localize": "no"})
    assert design.reads_in(POINT) == ("rgb", "depth") and design.reads_in({}) == ("rgb",)


@pytest.mark.parametrize("missing", [("front_b000", "front_b090", "front_b180", "front_b270"), ("front_b090",)])
def test_a_first_capture_with_no_depth_ends_the_trip_before_mip_s_runner_starts(tmp_path, opened, monkeypatch, missing):
    """The trip's first capture, made before MIP's runner starts: when the executor holds no depth for a view the navigator is shown
    (every view, or only one of four: as the plan's check, every view must have depth),
    the trip ends with an error in its own sentence and no model call (no MIP log is opened, no call is recorded). Control: with the
    depth kept, the same trip runs (test_wire_go_to.py)."""
    from mapnav_toolkit.controller import PointController
    from standin import run
    real = PointController.depth_frame
    monkeypatch.setattr(PointController, "depth_frame",
                        lambda self, observation_id, camera_id: None if camera_id in missing else real(self, observation_id, camera_id))
    result, events, adapter = run(tmp_path, step_actions=GO_ACTIONS, go_to="point")
    assert result["termination"] == "error" and result["calls"] == 0
    assert mip_nav.trip.GO_TO_RIG_NO_DEPTH in json_text(result["details"])
    assert not (tmp_path / "trip" / "mip_runner.log").exists() and not (tmp_path / "trip" / "navigator" / "calls").exists()
    assert not adapter.sim.walks


def json_text(value):
    import json
    return json.dumps(value)



def test_two_views_of_one_label_end_the_trip_before_mip_s_runner_starts(tmp_path, opened):
    """A stereo pair at bearing 0, level, of one width (labels "ahead" and "ahead"): one of the two pictures could not be named, so
    the trip ends at its first capture with its own sentence, before MIP's runner starts and before any model call. Control: the same
    trip with go_to off is not refused for it (it reaches MIP's runner)."""
    import dataclasses
    from types import SimpleNamespace
    from mapnav_eval.sim.rig import default_rig
    from standin import run
    level, = [c for c in default_rig().cameras if c.camera_id == "front_b000"]
    pair = SimpleNamespace(cameras=[dataclasses.replace(level, camera_id="left_eye", width=96, height=54, left_m=0.05),
                                    dataclasses.replace(level, camera_id="right_eye", width=96, height=54, left_m=-0.05)])
    result, events, adapter = run(tmp_path, step_actions=GO_ACTIONS, go_to="point", rig=pair)
    assert result["termination"] == "error" and result["calls"] == 0
    assert mip_nav.trip.GO_TO_SAME_LABEL.format(labels="ahead, ahead") in json_text(result["details"])
    assert not (tmp_path / "trip" / "mip_runner.log").exists()
    result, events, adapter = run(tmp_path, name="off", step_actions=("localize",), rig=pair,
                                  moves=[["step", {"actions": [{"declare_arrival": "here"}]}]])
    assert (tmp_path / "off" / "mip_runner.log").exists() and mip_nav.trip.GO_TO_SAME_LABEL.split("{")[0] not in json_text(result)
