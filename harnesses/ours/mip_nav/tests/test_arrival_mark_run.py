"""The option ``arrival_mark=depth`` on every path into a run (round 3 T8): with the gate switched off (a patch; in the runner's plan,
which asks the harness in a process of its own, a sitecustomize on that process's path) every path refuses it in its one sentence,
before any record: the plan's check, the runner's plan, ``MipNavTrip``, navigate (its own refusal, apart from the plan's, in U and K),
the trip's overrides and step's text; the gate as the code sets it (on since the owner's yes for test rows, docs/DECISIONS.md fw-45)
admits it on each path, the runner's plan included, with no patch, and T8's refusals stay; with the gate patched open every path
admits it, with any map condition, map_text, working_map, position, odometry, go_to and setting, and any cell whose own script does
not declare in the plain form; the plan's check refuses a cell whose script does, navigate and the trip a radius that is not a
one-decimal number, and the trip an executor that keeps no depth, a first capture without depth and two views of one label; the run is a row of its own, alone and with go_to point; it reads the rig's
depth and shows the navigator depth_point; and with the option off nothing a run offers changes."""
import json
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

DEPTH = {"arrival_mark": "depth"}
GATE = "arrival_mark depth: " + T.ARRIVAL_MARK_GATE
RIG = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.5, camera="cam")
KEEPS = SimpleNamespace(keeps_depth=True)            # an executor that keeps depth, as connect's (depth_tap) does
LU = ("localize", "declare_unreachable")


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", True)


def a_trip(folder, executor=KEEPS, **kwargs):
    """A trip with arrival_mark depth unless told otherwise (setting U, a shown map of 800 x 400 with a stand-in parse, localize), on
    ``executor`` (by default one that keeps depth); made as test_go_to_run's ``a_trip`` makes one."""
    from PIL import Image
    from mip_nav.trip import MipNavTrip, Seat
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "map.png"
    Image.new("RGB", (800, 400), (240, 236, 220)).save(map_path)
    topology = folder / "topology.json"
    topology.write_text('{"schema_version": "a stand-in", "nodes": [], "edges": []}')
    options = {"map_path": map_path, "map_topology": topology, "step_actions": LU, "arrival_mark": "depth", **kwargs}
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
    (site / "sitecustomize.py").write_text(f"import mapnav_agent.tools as T\nT.ARRIVAL_MARK_WORDS_APPROVED = {approved!r}\n")
    real = designs.Design.python_path
    monkeypatch.setattr(designs.Design, "python_path", lambda self: [str(site), *real(self)])


# ----- the gate switched off (a patch) -------------------------------------------------------------------------------------------
def test_switched_off_every_path_refuses_the_option_in_its_sentence(tmp_path, monkeypatch, capsys):
    """The switch turned off (a patch of the module's flag, as before fw-45): the plan's check (alone, with a withheld map, with position
    tracked, with the odometry line, with go_to point), MipNavTrip with no folder made (position off and tracked), the overrides,
    step's text, and navigate with nothing connected each refuse in the gate's one sentence, which says the words are switched off
    and names the switch and fw-45. Control: the same paths admit arrival_mark off, and navigate admits depth once the gate is
    patched open."""
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", False)
    assert T.ARRIVAL_MARK_WORDS_APPROVED is False and cli.ARRIVAL_MARK_OPTION.values[0] == "off"
    assert "are switched off" in GATE and "ARRIVAL_MARK_WORDS_APPROVED is False" in GATE and "fw-45" in GATE
    for options in (DEPTH, {**DEPTH, "map_condition": "withheld", "map_text": "none"}, {**DEPTH, "position": "tracked"},
                    {**DEPTH, "odometry": "line"}, {**DEPTH, "go_to": "point"}):
        status, err = check(options, capsys)
        assert status == 2 and err.startswith(GATE + " (options "), options
    assert check({"arrival_mark": "off"}, capsys)[0] == 0                                           # control
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t")
    assert str(refused.value) == GATE and not (tmp_path / "t" / "trip").exists()
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "tt", position="tracked", step_actions=AT_ACTIONS)
    assert str(refused.value) == GATE and not (tmp_path / "tt" / "trip").exists()
    assert a_trip(tmp_path / "off", arrival_mark="off").arrival_mark == "off"                      # control
    with pytest.raises(ValueError) as refused:
        overrides(arrival_mark=True)
    assert str(refused.value) == T.ARRIVAL_MARK_GATE
    with pytest.raises(ValueError) as refused:
        T.step_parts(20, 3, LU, (800, 400), arrival_mark=True)
    assert str(refused.value) == T.ARRIVAL_MARK_GATE
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(u_argv(tmp_path / "nav") + ["--arrival-mark", "depth"]) == 2
    assert GATE in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "nav" / "trip").exists()
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", True)                             # control: the same command, the gate open
    (tmp_path / "nav2").mkdir()
    assert cli.main(u_argv(tmp_path / "nav2") + ["--arrival-mark", "depth"]) == 0 and trips[-1]["arrival_mark"] == "depth"
    assert "depth_point" in trips[-1]["sees"] and trips[-1]["step_actions"] == cli.DEFAULT_STEP_ACTIONS


def test_switched_off_the_runner_s_plan_refuses_it_in_its_own_process(tmp_path, monkeypatch):
    """The runner's plan (make_spec: the harness's check in a process of its own) with the switch turned off in that process (a
    sitecustomize first on its path): arrival_mark depth is refused there in the gate's sentence, alone, with go_to point and with
    position tracked. Controls: arrival_mark off is planned with no row label under the same path; the same path with the switch set
    True in that process plans depth (so the refusal is the switch's, not the path's)."""
    from mapnav_runner import episode
    with monkeypatch.context() as patch:
        switched_in_the_harness_s_process(tmp_path, patch, False)
        for options in (DEPTH, {**DEPTH, "go_to": "point"}, {**DEPTH, "position": "tracked"}):
            with pytest.raises(ValueError) as refused:
                make_spec(options)
            assert T.ARRIVAL_MARK_GATE in str(refused.value), options
        plain = make_spec({"arrival_mark": "off"})
        assert plain.options["arrival_mark"] == "off" and episode.row_label(plain) is None              # control
    with monkeypatch.context() as patch:                                                              # control: the same path, on
        switched_in_the_harness_s_process(tmp_path, patch, True)
        assert make_spec(DEPTH).options["arrival_mark"] == "depth"


@pytest.mark.parametrize("setting", ["U", "K"])
def test_navigate_s_own_refusal_holds_without_the_plan_s(tmp_path, monkeypatch, capsys, setting):
    """navigate refuses the switched-off gate itself, not only through the plan's check that preflight runs, in setting U and in
    setting K: with the switch turned off (the test's patch) but open during preflight alone (and the trip a recorder), it still
    refuses, before anything is connected. Control: open throughout, it hands the trip the option."""
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", False)
    assert T.ARRIVAL_MARK_WORDS_APPROVED is False
    argv = u_argv if setting == "U" else _HOOK.argv
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    real = cli.preflight

    def preflight_open(args, contract):
        was, T.ARRIVAL_MARK_WORDS_APPROVED = T.ARRIVAL_MARK_WORDS_APPROVED, True
        try:
            return real(args, contract)
        finally:
            T.ARRIVAL_MARK_WORDS_APPROVED = was           # the value it found: the test's patch, off
    monkeypatch.setattr(cli, "preflight", preflight_open)
    (tmp_path / "nav").mkdir()
    assert cli.main(argv(tmp_path / "nav") + ["--arrival-mark", "depth"]) == 2
    assert GATE in capsys.readouterr().err and not trips and not connects
    assert T.ARRIVAL_MARK_WORDS_APPROVED is False
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", True)
    monkeypatch.setattr(cli, "preflight", real)
    (tmp_path / "nav2").mkdir()
    assert cli.main(argv(tmp_path / "nav2") + ["--arrival-mark", "depth"]) == 0 and trips[-1]["arrival_mark"] == "depth"   # control
    assert (trips[-1]["start_pose"] is not None) == (setting == "K")


# ----- the gate as the code sets it (on since fw-45), no patch -------------------------------------------------------------------
def test_by_default_every_path_admits_the_option_and_t8_s_refusals_stay(tmp_path, monkeypatch, capsys):
    """With no patch (the switch as the code sets it, the owner's yes for test rows, docs/DECISIONS.md fw-45): the plan's check admits
    depth (alone, with position tracked, the odometry line, go_to point, a withheld map); the runner's plan (make_spec: the harness's
    check in a process of its own, which no patch reaches) plans it as a row of its own, alone and with go_to point, and reads depth
    for it; MipNavTrip makes the trip, step's text and the overrides take the sentence, and navigate in U (with go_to point too) and in
    K hands the trip the option, with depth_point shown once. The default does not move (arrival_mark off). T8's refusals stay, each
    in its own words: a cell whose own script declares in the plain form (the plan's check and make_spec), a radius that is not a
    one-decimal number (the trip and navigate), an executor that keeps no depth (the trip). Controls: a run that asks for nothing is
    planned with arrival_mark off, no row label and no depth read; another option's own need still refuses by its own words."""
    from mapnav_runner import designs, episode
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True and T.arrival_mark_offer_problems() == []
    assert T.GO_TO_WORDS_APPROVED is True and cli.ARRIVAL_MARK_OPTION.values[0] == "off"
    for options in (DEPTH, {**DEPTH, "position": "tracked"}, {**DEPTH, "odometry": "line"}, {**DEPTH, "go_to": "point"},
                    {**DEPTH, "map_condition": "withheld", "map_text": "none"}):
        assert check(options, capsys)[0] == 0, options
    status, err = check({**DEPTH, "position": "tracked", "map_condition": "blank"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_SHOWN in err                                       # control
    plain_cell = "map2world_free_walk"
    assert mip_nav.trip.plain_declaring_cell(plain_cell)
    status, err = check({**DEPTH, "cell": plain_cell}, capsys)
    assert status == 2 and err.startswith(mip_nav.trip.ARRIVAL_MARK_PLAIN_CELL.format(cell=plain_cell))
    plain = make_spec({})
    assert plain.options["arrival_mark"] == "off" and episode.row_label(plain) is None                 # control
    alone, both = make_spec(DEPTH), make_spec({**DEPTH, "go_to": "point"})
    assert alone.options["arrival_mark"] == "depth" and episode.row_label(alone) == "ablation arrival_mark=depth"
    assert episode.row_label(both) == "ablation go_to=point, ablation arrival_mark=depth"
    assert designs.get("mip_nav").reads_in(alone.options) == ("rgb", "depth")
    assert designs.get("mip_nav").reads_in(plain.options) == ("rgb",)                                  # control
    with pytest.raises(ValueError) as refused:
        make_spec({**DEPTH, "cell": plain_cell})
    assert mip_nav.trip.ARRIVAL_MARK_PLAIN_CELL.format(cell=plain_cell) in str(refused.value)
    assert a_trip(tmp_path / "t").arrival_mark == "depth"
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "none", executor=None)
    assert str(refused.value) == mip_nav.trip.ARRIVAL_MARK_KEEPS_NO_DEPTH and not (tmp_path / "none" / "trip").exists()
    with pytest.raises(Refused) as refused:
        mip_nav.trip.MipNavTrip(
            request="Go", seat=mip_nav.trip.Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=KEEPS,
            trip_dir=tmp_path / "r" / "trip", arrival_m=2.55, arrival_mark="depth")
    assert str(refused.value) == T.ARRIVAL_MARK_RADIUS.format(radius=2.55)
    assert T.arrival_mark_sentence(3) in T.step_parts(20, 3, LU, (800, 400), arrival_mark=True)[0]
    assert mip_nav.trip.quoted(T.arrival_mark_sentence(3))[1:-1] in "\n".join(overrides(arrival_mark=True))
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name, argv, extra in (("u", u_argv, []), ("go", u_argv, ["--go-to", "point"]), ("k", _HOOK.argv, [])):
        (tmp_path / name).mkdir()
        assert cli.main(argv(tmp_path / name) + ["--arrival-mark", "depth"] + extra) == 0, name
    assert [t["arrival_mark"] for t in trips] == ["depth"] * 3 and all(t["sees"].count("depth_point") == 1 for t in trips)
    assert trips[1]["go_to"] == "point" and trips[2]["start_pose"] is not None
    (tmp_path / "bad").mkdir()
    argv = u_argv(tmp_path / "bad")
    argv[argv.index("--success-radius-m") + 1] = "2.55"
    capsys.readouterr()
    assert cli.main(argv + ["--arrival-mark", "depth"]) == 2
    assert T.ARRIVAL_MARK_RADIUS.format(radius=2.55) in capsys.readouterr().err and len(trips) == 3


# ----- the gate patched open ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("options", [
    DEPTH, {**DEPTH, "map_condition": "blank"}, {**DEPTH, "map_condition": "withheld", "map_text": "none"}, {**DEPTH, "map_text": "none"},
    {**DEPTH, "working_map": "graph"}, {**DEPTH, "map_text": "list", "working_map": "on"}, {**DEPTH, "position": "tracked"},
    {**DEPTH, "odometry": "line"}, {**DEPTH, "position": "tracked", "odometry": "line"}, {**DEPTH, "localize": "no"},
    {**DEPTH, "go_to": "point"}, {**DEPTH, "go_to": "point", "position": "tracked"}, {**DEPTH, "declare_unreachable": "no"},
    {**DEPTH, "cell": "map2world_free_no_arrival"}, {**DEPTH, "cell": "map2world_jev"}, {**DEPTH, "cell": "map2world_routes"},
    {**DEPTH, "open_door": "yes"}, {**DEPTH, "view_size": "full"},
])
def test_patched_open_the_plan_s_check_admits_it_everywhere(opened, capsys, options):
    """Nothing but the gate (and a cell whose own script declares in the plain form: below) refuses it at the plan's check: any map
    condition, map_text, working_map, position, odometry, go_to, declare_unreachable, a cell with no plain declaration of its own
    (a model's cell, or a scripted one that declares nothing), view size. Control: an option's own need is still refused by its own
    words (position tracked with a blank map)."""
    assert check(options, capsys)[0] == 0, options
    status, err = check({**DEPTH, "position": "tracked", "map_condition": "blank"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_SHOWN in err


def test_patched_open_a_cell_whose_own_script_declares_in_the_plain_form_is_refused(opened, capsys):
    """F6 (the review's N3): every cell of the harness, read as MIP composes it (``trip.cell_script``: no cell is named in the code).
    Under the option a cell whose own script has a plain declaration is refused at the plan's check, in its sentence; any other is
    admitted. The scripted cells that declare (free_walk, free_depth, free_jev, free_tool, free_routes) are refused, the one that
    never declares (free_no_arrival) and the model's cells are admitted. Control: for each admitted cell the check says what it
    says with the option off (free_depth's own type of input need, for one, is not the option's)."""
    refused = []
    for cell in mip_nav.trip.cells():
        off = check({"cell": cell}, capsys)
        status, err = check({**DEPTH, "cell": cell}, capsys)
        plain = mip_nav.trip.plain_declaring_cell(cell)
        if plain:
            refused.append(cell)
            assert status == 2 and err.startswith(mip_nav.trip.ARRIVAL_MARK_PLAIN_CELL.format(cell=cell)), cell
        else:                                  # the option changes nothing of the check (a cell's own need stays its own)
            assert status == off[0], cell
    assert sorted(refused) == ["map2world_free_depth", "map2world_free_jev", "map2world_free_routes", "map2world_free_tool",
                               "map2world_free_walk"]
    assert mip_nav.trip.cell_script("map2world_minimal") is None and mip_nav.trip.cell_script("map2world_free_no_arrival")


def test_patched_open_a_radius_that_is_not_a_one_decimal_number_is_refused_by_navigate_and_the_trip(tmp_path, monkeypatch, opened, capsys):
    """F4 (the review's N1): under the option navigate (its preflight's check of the options, which holds the radius) and MipNavTrip
    refuse a radius that is not a number of meters with at most one decimal, in one sentence, before any record. The runner's plan
    gives the harness no radius: its check cannot ask it. Controls: 3 and 2.5 are admitted; without the option 2.55 is too."""
    sentence = T.ARRIVAL_MARK_RADIUS.format(radius=2.55)
    (tmp_path / "nav").mkdir()
    (tmp_path / "nav2").mkdir()
    with pytest.raises(Refused) as refused:
        mip_nav.trip.MipNavTrip(
            request="Go", seat=mip_nav.trip.Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=KEEPS,
            trip_dir=tmp_path / "t" / "trip", arrival_m=2.55, arrival_mark="depth")
    assert str(refused.value) == sentence and not (tmp_path / "t" / "trip").exists()
    for good in (3.0, 2.5):
        assert mip_nav.trip.MipNavTrip(request="Go", seat=mip_nav.trip.Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"),
                                       executor=KEEPS, trip_dir=tmp_path / f"g{good}" / "trip", arrival_m=good,
                                       arrival_mark="depth").arrival_mark == "depth"
    assert mip_nav.trip.MipNavTrip(request="Go", seat=mip_nav.trip.Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"),
                                   executor=KEEPS, trip_dir=tmp_path / "off" / "trip", arrival_m=2.55).arrival_mark == "off"
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    argv = u_argv(tmp_path / "nav")
    argv[argv.index("--success-radius-m") + 1] = "2.55"
    assert cli.main(argv + ["--arrival-mark", "depth"]) == 2
    assert sentence in capsys.readouterr().err and not trips and not connects
    argv = u_argv(tmp_path / "nav2")
    argv[argv.index("--success-radius-m") + 1] = "2.55"
    assert cli.main(argv) == 0 and trips[-1]["arrival_m"] == 2.55                                     # control: the option off


def test_patched_open_navigate_hands_the_trip_the_option_in_u_k_and_beside_the_others(tmp_path, monkeypatch, opened):
    """navigate in U (with position tracked, the odometry line and go_to point too) and in K hands the trip the option, with
    depth_point shown once."""
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name, argv, extra in (("u", u_argv, []), ("tracked", u_argv, ["--position", "tracked"]),
                              ("line", u_argv, ["--odometry", "line"]), ("go", u_argv, ["--go-to", "point"]), ("k", _HOOK.argv, [])):
        (tmp_path / name).mkdir()
        assert cli.main(argv(tmp_path / name) + ["--arrival-mark", "depth"] + extra) == 0, name
    assert [t["arrival_mark"] for t in trips] == ["depth"] * 5 and all(t["sees"].count("depth_point") == 1 for t in trips)
    assert trips[1]["position"] == "tracked" and trips[2]["odometry"] == "line" and trips[3]["go_to"] == "point"
    assert trips[4]["start_pose"] is not None


def test_patched_open_the_trip_admits_it_everywhere_and_refuses_an_executor_that_keeps_no_depth(tmp_path, opened, monkeypatch):
    """The trip with a blank map, a withheld map, setting K, the oracle level, position tracked, the odometry line, go_to point: each
    admitted, depth_point declared once. With an executor that keeps no depth (None, or one whose keeps_depth is False) it is refused,
    before any record, in its own sentence. Control: off, an executor that keeps none is admitted."""
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)
    for name, kwargs in (("u", {}), ("blank", {"map_blank": True}), ("withheld", {"map_path": None, "map_text": "none",
                                                                                   "step_actions": ("declare_unreachable",)}),
                         ("k", {"start_pose": {"fx": 0.5, "fy": 0.5, "heading_map_deg": 0.0}}), ("oracle", {"oracle": object()}),
                         ("tracked", {"position": "tracked", "step_actions": AT_ACTIONS}), ("line", {"odometry": "line"}),
                         ("go", {"go_to": "point", "step_actions": ("go_to", *LU)})):
        trip = a_trip(tmp_path / "trips" / name, **kwargs)
        assert trip.arrival_mark == "depth" and trip.sees.count("depth_point") == 1, name
    for executor in (None, SimpleNamespace(keeps_depth=False), SimpleNamespace()):
        folder = tmp_path / "trips" / f"no_depth_{len(str(executor))}"
        with pytest.raises(Refused) as refused:
            a_trip(folder, executor=executor)
        assert str(refused.value) == mip_nav.trip.ARRIVAL_MARK_KEEPS_NO_DEPTH and not (folder / "trip").exists()
    off = a_trip(tmp_path / "trips" / "off", executor=None, arrival_mark="off")                     # control
    assert off.arrival_mark == "off" and "depth_point" not in off.sees
    with pytest.raises(ValueError, match="arrival_mark is one of"):
        a_trip(tmp_path / "trips" / "bad", arrival_mark="on")


def test_the_overrides_hand_mip_the_sentence_and_with_off_they_are_the_base_s(opened):
    """With the mark, step's description holds the declaration's sentence with the trip's radius in the base sentence's place, and
    the briefing's step line is overridden with its marked clause (F1); nothing else changes; without it the overrides are byte for
    byte those of a run that never heard of the option (no step_line override)."""
    base = overrides()
    assert overrides(arrival_mark=False) == base
    marked = overrides(arrival_mark=True)
    spelled = lambda text: mip_nav.trip.quoted(text)[1:-1]
    assert spelled(T.arrival_mark_sentence(3)) in "\n".join(marked)
    keys = [o.split("=", 1)[0] for o in marked]
    assert [k for k in keys if k != "prompts.fragments.step_line"] == [o.split("=", 1)[0] for o in base]
    assert [o for o in marked if o not in base] == [o for o in marked if "step_before" in o or "step_line" in o]
    line, = [o for o in marked if o.startswith("prompts.fragments.step_line=")]
    assert line == "prompts.fragments.step_line=" + mip_nav.trip.quoted(mip_nav.trip.marked_step_line(3))
    assert spelled(T.arrival_mark_step_line(3)) in line and "step_line" not in "\n".join(base)
    base_phrase = "issue it only when you believe the robot is within"            # the base declaration's sentence
    assert base_phrase in "\n".join(base) and base_phrase not in "\n".join(marked)


def test_the_marked_step_line_is_mip_s_own_line_with_one_clause_replaced():
    """F1: the line the override sends is MIP's ``step_line`` as its file holds it (read here by YAML itself), its plain declaration's
    clause replaced by the marked one, nothing else of it moved; MIP's file holds the plain clause exactly once."""
    import yaml
    line = yaml.safe_load(mip_nav.trip.STEP_LINE_FRAGMENTS.read_text(encoding="utf-8"))["step_line"]
    assert line.count(mip_nav.trip.PLAIN_DECLARATION_CLAUSE) == 1
    marked = mip_nav.trip.marked_step_line(3)
    assert marked == line.replace(mip_nav.trip.PLAIN_DECLARATION_CLAUSE, T.arrival_mark_step_line(3))
    assert marked.startswith(line.split('{"declare_arrival"')[0]) and "${prompts.fragments.max_walk}" in marked


def test_a_run_with_the_mark_is_a_row_of_its_own_alone_and_with_go_to():
    """Through the harness's real check (in a process of its own; the switch as the code sets it, on since fw-45): the row label names arrival_mark=depth,
    alone and beside go_to=point, and a run without it has none; its resolved options differ (so its config_sha256 does); it is not
    a localizing run by itself (a mark is no position on the map); it reads depth. A run with it never shares a row with one without
    it: go_to alone and go_to with the mark are two rows."""
    from mapnav_runner import designs, episode
    alone, both, off, go = make_spec(DEPTH), make_spec({**DEPTH, "go_to": "point"}), make_spec({}), make_spec({"go_to": "point"})
    assert episode.row_label(alone) == "ablation arrival_mark=depth" and episode.row_label(off) is None
    assert episode.row_label(both) == "ablation go_to=point, ablation arrival_mark=depth"
    assert episode.row_label(go) == "ablation go_to=point" != episode.row_label(both)
    assert alone.options["arrival_mark"] == "depth" and off.options["arrival_mark"] == "off" and alone.options != off.options
    design = designs.get("mip_nav")
    assert design.ablations_in(DEPTH) == ["arrival_mark=depth"] and design.ablations_in({}) == []
    assert not design.localizing_in({**DEPTH, "localize": "no"})
    assert design.reads_in(DEPTH) == ("rgb", "depth") and design.reads_in({}) == ("rgb",)


# ----- the trip's first capture ------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("missing", [("front_b000", "front_b090", "front_b180", "front_b270"), ("front_b090",)])
def test_a_first_capture_with_no_depth_ends_the_trip_before_mip_s_runner_starts(tmp_path, opened, monkeypatch, missing):
    """The trip's first capture, before MIP's runner starts: when the executor holds no depth for a view the navigator is shown (every
    view, or one of four), the trip ends with an error in its own sentence and no model call. Control: with the depth kept the same
    trip runs (test_wire_arrival_mark.py)."""
    from mapnav_toolkit.controller import PointController
    from standin import run
    real = PointController.depth_frame
    monkeypatch.setattr(PointController, "depth_frame",
                        lambda self, observation_id, camera_id: None if camera_id in missing else real(self, observation_id, camera_id))
    result, events, adapter = run(tmp_path, step_actions=LU, arrival_mark="depth")
    assert result["termination"] == "error" and result["calls"] == 0
    assert mip_nav.trip.ARRIVAL_MARK_RIG_NO_DEPTH in json.dumps(result["details"])
    assert not (tmp_path / "trip" / "mip_runner.log").exists() and not (tmp_path / "trip" / "navigator" / "calls").exists()
    assert result["arrival_mark"]["measured"] == 0


def test_two_views_of_one_label_end_the_trip_before_mip_s_runner_starts(tmp_path, opened):
    """A stereo pair at bearing 0 (labels "ahead" and "ahead"): one picture could not be named, so the trip ends at its first capture
    in its own sentence, before MIP's runner starts and before any model call."""
    import dataclasses
    from mapnav_eval.sim.rig import default_rig
    from standin import run
    level, = [c for c in default_rig().cameras if c.camera_id == "front_b000"]
    pair = SimpleNamespace(cameras=[dataclasses.replace(level, camera_id="left_eye", width=96, height=54, left_m=0.05),
                                    dataclasses.replace(level, camera_id="right_eye", width=96, height=54, left_m=-0.05)])
    result, events, adapter = run(tmp_path, step_actions=LU, arrival_mark="depth", rig=pair)
    assert result["termination"] == "error" and result["calls"] == 0
    assert mip_nav.trip.ARRIVAL_MARK_SAME_LABEL.format(labels="ahead, ahead") in json.dumps(result["details"])
    assert not (tmp_path / "trip" / "mip_runner.log").exists()


# ----- round 3: every briefing variant (the recheck's RS1) and navigate's own radius refusal (RS2) --------------------------------
VARIANTS = ("map2world_u", "map2world_k", mip_nav.trip.NO_MAP_VARIANT, "map2world_oracle", *mip_nav.trip.GRAPH_VARIANTS.values())


@pytest.mark.parametrize("variant", VARIANTS)
@pytest.mark.parametrize("card", [False, True])
def test_every_briefing_variant_takes_the_marked_step_line(opened, variant, card):
    """RS1: the override is one fact of every briefing a trip can pick (U, K, the no-map briefing, the oracle level, and the two
    owned-map variants), with the card's fragments and with the first version's: under the option each holds
    ``prompts.fragments.step_line`` = MIP's own line with the one clause replaced; without it none holds a step_line override.
    The wire trips of test_wire_arrival_mark.py hold what MIP composes from it for every variant."""
    from mapnav_toolkit.robot_card import card_path, load_card
    told = load_card(card_path("go2_harness")) if card else None
    kwargs = dict(variant=variant, card=told, start_pose={"fx": 0.5, "fy": 0.5, "heading_map_deg": 0.0} if variant.startswith(
        "map2world_k") else None, graph=variant in mip_nav.trip.GRAPH_VARIANTS.values())
    marked = overrides(arrival_mark=True, **kwargs)
    lines = [o for o in marked if o.startswith("prompts.fragments.step_line=")]
    assert lines == ["prompts.fragments.step_line=" + mip_nav.trip.quoted(mip_nav.trip.marked_step_line(3))], variant
    assert not [o for o in overrides(**kwargs) if "step_line" in o]


def test_navigate_s_own_radius_refusal_holds_without_the_plan_s(tmp_path, monkeypatch, opened, capsys):
    """RS2: navigate refuses a radius the option cannot judge by itself, not only through preflight's check of the options: with
    that check made blind to the option (preflight given the run's args with arrival_mark off) and the trip a recorder, navigate
    still refuses, in the sentence, before anything is connected. Control: the same command with a radius of 3 hands the trip the
    option. (Kept, as the other options keep their own refusal in navigate: navigate is the trip's one entry point.)"""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    real = cli.preflight

    def preflight_blind(args, contract):
        import copy
        blind = copy.copy(args)
        blind.arrival_mark = "off"
        return real(blind, contract)
    monkeypatch.setattr(cli, "preflight", preflight_blind)
    for name, radius, status in (("bad", "2.55", 2), ("good", "3", 0)):
        (tmp_path / name).mkdir()
        argv = u_argv(tmp_path / name)
        argv[argv.index("--success-radius-m") + 1] = radius
        assert cli.main(argv + ["--arrival-mark", "depth"]) == status, name
        err = capsys.readouterr().err
        if status:
            assert T.ARRIVAL_MARK_RADIUS.format(radius=2.55) in err and not trips and not connects
    assert trips[-1]["arrival_mark"] == "depth" and trips[-1]["arrival_m"] == 3.0
