"""The option ``odometry=line`` on every path into a run (round 3 T3): the gate switched off (a function's patch, as before the owner's
yes) refuses it on each path (the plan's check, ``MipNavTrip``, navigate, the trip's overrides, step's text) in its one sentence,
before any record; the gate as the code sets it (on since the owner's yes for test rows, docs/DECISIONS.md fw-40) admits it on every
path, the runner's plan included (its check runs in a process of its own, which no patch reaches); with the gate patched open every
path admits it, with any map condition, map_text, working_map,
position, cell and setting (nothing but the gate refuses it); the run is a row of its own, alone and with position tracked; and with
the option off nothing a run offers changes."""
import json
from pathlib import Path

import pytest

import mapnav_agent.tools as T
from mapnav_agent.memory import Rig
from mapnav_toolkit.refusal import Refused

import mip_nav.trip
from mip_nav import cli

from navigate_stub import captured
from mapnav_agent.testing.command_contract import set_keys
from test_tracked_position_run import _HOOK, AT_ACTIONS, a_trip, check, u_argv

LINE = {"odometry": "line"}
GATE = "odometry line: " + T.ODOMETRY_GATE
RIG = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.5, camera="cam")


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)


def overrides(**kwargs):
    options = dict(longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u", step_actions=("localize", "declare_unreachable"),
                   picture=(800, 400))
    return mip_nav.trip.prompt_overrides(RIG, **{**options, **kwargs})


def test_switched_off_every_path_refuses_the_option_in_its_sentence(tmp_path, monkeypatch, capsys):
    """The switch turned off (a function's patch, as before fw-40): the plan's check (before any other need: with a withheld map, with
    position tracked), MipNavTrip with no folder made, the overrides, step's text, and navigate with nothing connected each refuse in
    the gate's one sentence, which names fw-40. Control: the same paths admit odometry off, and navigate admits line once the gate is
    patched open again."""
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", False)
    assert T.ODOMETRY_WORDS_APPROVED is False and cli.ODOMETRY_OPTION.values[0] == "off"
    assert T.odometry_offer_problems() == [T.ODOMETRY_GATE] and "fw-40" in T.ODOMETRY_GATE
    for options in (LINE, {**LINE, "map_condition": "withheld", "map_text": "none"}, {**LINE, "position": "tracked"}):
        status, err = check(options, capsys)
        assert status == 2 and err.startswith(GATE + " (options "), options
    assert check({"odometry": "off"}, capsys)[0] == 0                                     # control
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t", step_actions=("localize",), position="off", odometry="line")
    assert str(refused.value) == GATE and not (tmp_path / "t" / "trip").exists()
    with pytest.raises(Refused) as refused:                                          # K6: with position tracked as well
        a_trip(tmp_path / "tt", odometry="line")
    assert str(refused.value) == GATE and not (tmp_path / "tt" / "trip").exists()
    assert a_trip(tmp_path / "tracked_off").position == "tracked"                    # control: tracked alone is admitted
    assert a_trip(tmp_path / "off", step_actions=("localize",), position="off").odometry == "off"           # control
    with pytest.raises(ValueError) as refused:
        overrides(odometry=True)
    assert str(refused.value) == T.ODOMETRY_GATE
    with pytest.raises(ValueError) as refused:
        T.step_parts(20, 3, ("localize",), (800, 400), odometry=True)
    assert str(refused.value) == T.ODOMETRY_GATE
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(u_argv(tmp_path / "nav") + ["--odometry", "line"]) == 2
    assert GATE in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "nav" / "trip").exists()
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)                              # control: the same command, the gate open
    (tmp_path / "nav2").mkdir()
    assert cli.main(u_argv(tmp_path / "nav2") + ["--odometry", "line"]) == 0 and trips[-1]["odometry"] == "line"


@pytest.mark.parametrize("setting", ["U", "K"])
def test_navigate_s_own_refusal_holds_without_the_plan_s(tmp_path, monkeypatch, capsys, setting):
    """navigate refuses the switched-off gate itself, not only through the plan's check that preflight runs, in setting U and in
    setting K (the hook's argv, a start pose given; K12): with the switch turned off (a function's patch, as before fw-40) and open
    during preflight alone (and the trip a recorder), it still refuses, before anything is connected. Control: open throughout, it
    hands the trip the option."""
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", False)
    argv = u_argv if setting == "U" else _HOOK.argv
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    real = cli.preflight

    def preflight_open(args, contract):
        was, T.ODOMETRY_WORDS_APPROVED = T.ODOMETRY_WORDS_APPROVED, True
        try:
            return real(args, contract)
        finally:
            T.ODOMETRY_WORDS_APPROVED = was             # the test's own patch (off), never a value of the wrapper's
    monkeypatch.setattr(cli, "preflight", preflight_open)
    (tmp_path / "nav").mkdir()
    assert cli.main(argv(tmp_path / "nav") + ["--odometry", "line"]) == 2
    assert GATE in capsys.readouterr().err and not trips and not connects
    assert T.ODOMETRY_WORDS_APPROVED is False
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)
    monkeypatch.setattr(cli, "preflight", real)
    (tmp_path / "nav2").mkdir()
    assert cli.main(argv(tmp_path / "nav2") + ["--odometry", "line"]) == 0 and trips[-1]["odometry"] == "line"      # control
    assert (trips[-1]["start_pose"] is not None) == (setting == "K")


def test_by_default_every_path_admits_the_option(tmp_path, monkeypatch, capsys):
    """With no patch (the switch as the code sets it, the owner's yes for test rows, docs/DECISIONS.md fw-40): the plan's check admits
    line (alone, with position tracked, with a withheld map), the runner's plan (make_spec: the harness's check in a process of its own,
    which no patch reaches) plans it as a row of its own, alone and with position tracked, MipNavTrip makes the trip, step's text and
    the overrides take the clause, and navigate in U (with position tracked too) and in K hands the trip the option. The default does
    not move (odometry off). Controls: a run that asks for nothing is planned with odometry off and no row label; another option's own
    need still refuses by its own words, beside line (position tracked with a blank map), at the check and at make_spec."""
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    assert T.ODOMETRY_WORDS_APPROVED is True and T.odometry_offer_problems() == []
    assert cli.ODOMETRY_OPTION.values[0] == "off"
    for options in (LINE, {**LINE, "position": "tracked"}, {**LINE, "map_condition": "withheld", "map_text": "none"}):
        assert check(options, capsys)[0] == 0, options
    status, err = check({**LINE, "position": "tracked", "map_condition": "blank"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_SHOWN in err                                       # control
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    plain = spec({})
    assert plain.options["odometry"] == "off" and episode.row_label(plain) is None                     # control
    line, both = spec(LINE), spec({**LINE, "position": "tracked"})
    assert line.options["odometry"] == "line" and episode.row_label(line) == "ablation odometry=line"
    assert both.options["position"] == "tracked" and episode.row_label(both) == "ablation position=tracked, ablation odometry=line"
    with pytest.raises(ValueError, match="needs map_condition shown"):
        spec({**LINE, "position": "tracked", "map_condition": "blank"})                                # control
    assert a_trip(tmp_path / "t", step_actions=("localize",), position="off", odometry="line").odometry == "line"
    assert T.ODOMETRY_STEP_CLAUSE + "." in T.step_parts(20, 3, ("localize",), (800, 400), odometry=True)[1]
    assert mip_nav.trip.quoted(T.ODOMETRY_STEP_CLAUSE)[1:-1] in "\n".join(overrides(odometry=True))
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name, argv, extra in (("u", u_argv, []), ("both", u_argv, ["--position", "tracked"]), ("k", _HOOK.argv, [])):
        (tmp_path / name).mkdir()
        assert cli.main(argv(tmp_path / name) + ["--odometry", "line"] + extra) == 0, name
    assert [t["odometry"] for t in trips] == ["line"] * 3 and trips[1]["position"] == "tracked"


@pytest.mark.parametrize("options", [
    LINE, {**LINE, "map_condition": "blank"}, {**LINE, "map_condition": "withheld", "map_text": "none"}, {**LINE, "map_text": "none"},
    {**LINE, "working_map": "graph"}, {**LINE, "map_text": "list", "working_map": "on"}, {**LINE, "position": "tracked"},
    {**LINE, "position": "tracked", "map_text": "none"}, {**LINE, "localize": "no"}, {**LINE, "cell": "map2world_free_jev"},
    {**LINE, "cell": "map2world_free_tool"}, {**LINE, "cell": "map2world_free_routes"}, {**LINE, "open_door": "yes"},
])
def test_patched_open_the_plan_s_check_admits_it_everywhere(opened, capsys, options):
    """Nothing but the gate refuses it: any map condition, map_text, working_map, position, cell. Control: an option's own need is
    still refused by its own words (position tracked with a blank map)."""
    assert check(options, capsys)[0] == 0, options
    status, err = check({**LINE, "position": "tracked", "map_condition": "blank"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_SHOWN in err


def test_patched_open_the_trip_and_navigate_admit_it_in_k_and_at_the_oracle_level(tmp_path, monkeypatch, capsys, opened):
    """The trip with a blank map, a withheld map, setting K, the oracle level and position tracked (working_map graph: the plan's check
    above and the wire trip, which seeds a real reading); navigate in K
    (the hook's argv) and in U hand the trip odometry line (navigate at the oracle level connects its relay: not run here; the trip
    takes it, above)."""
    for name, kwargs in (("u", {}), ("blank", {"map_blank": True}), ("withheld", {"map_path": None, "map_text": "none"}),
                         ("k", {"start_pose": {"fx": 0.5, "fy": 0.5, "heading_map_deg": 0.0}}), ("oracle", {"oracle": object()})):
        trip = a_trip(tmp_path / "trips" / name, position="off", step_actions=() if name == "withheld" else ("localize",), odometry="line",
                      **kwargs)
        assert trip.odometry == "line", name
    assert a_trip(tmp_path / "trips" / "both", odometry="line").position == "tracked"
    with pytest.raises(ValueError, match="odometry is one of"):
        a_trip(tmp_path / "trips" / "bad", odometry="on")
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "k").mkdir()
    assert cli.main(_HOOK.argv(tmp_path / "k") + ["--odometry", "line"]) == 0
    (tmp_path / "u").mkdir()
    assert cli.main(u_argv(tmp_path / "u") + ["--odometry", "line", "--position", "tracked"]) == 0
    assert [t["odometry"] for t in trips] == ["line"] * 2 and trips[-1]["position"] == "tracked"
    (tmp_path / "off").mkdir()
    assert cli.main(u_argv(tmp_path / "off")) == 0 and trips[-1]["odometry"] == "off"                      # the default


def test_the_overrides_hand_mip_the_clause_and_with_off_they_are_the_base_s(opened):
    """With the line, step's description ends with the clause (after the tracked position's when both); the same slots; without it
    the overrides are byte for byte those of a run that never heard of the option."""
    base = overrides()
    assert overrides(odometry=False) == base
    line = overrides(odometry=True)
    spelled = lambda text: mip_nav.trip.quoted(text)[1:-1]
    assert spelled(T.ODOMETRY_STEP_CLAUSE) in "\n".join(line) and [o.split("=", 1)[0] for o in line] == [o.split("=", 1)[0] for o in base]
    assert [o for o in line if o not in base] == [o for o in line if "step_after" in o]
    both = "\n".join(overrides(step_actions=AT_ACTIONS, tracked=True, odometry=True))
    assert spelled(T.TRACKED_STEP_CLAUSE + T.ODOMETRY_STEP_CLAUSE + ".") in both


def test_a_run_with_the_line_is_a_row_of_its_own_alone_and_with_the_tracked_position():
    """Through the harness's own check (in a process of its own: the switch as the code sets it, on since fw-40; T3 stubbed the check
    while the switch was off): the row label names odometry=line, alone and beside position=tracked, and a run without
    it has none; its resolved options differ (so its config_sha256 does); it is not a localizing run by itself. Control: the same
    ablations in a record pool apart in ./mapnav arrivals (framework/runner/tests/test_arrivals.py holds the totals by label)."""
    from mapnav_runner import designs, episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    spec = lambda options: episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=options)
    line, both, off, tracked = spec(LINE), spec({**LINE, "position": "tracked"}), spec({}), spec({"position": "tracked"})
    assert episode.row_label(line) == "ablation odometry=line" and episode.row_label(off) is None
    assert episode.row_label(both) == "ablation position=tracked, ablation odometry=line"
    assert episode.row_label(tracked) == "ablation position=tracked" != episode.row_label(both)
    assert line.options["odometry"] == "line" and off.options["odometry"] == "off" and line.options != off.options
    design = designs.get("mip_nav")
    assert design.ablations_in(LINE) == ["odometry=line"] and design.ablations_in({}) == []
    assert not design.localizing_in({**LINE, "localize": "no"}) and design.localizing_in({**LINE, "position": "tracked", "localize": "no"})
