"""The option ``position=tracked`` on every path into a run (P35): the gate switched off (a function's patch, as before the owner's
yes) refuses it on each path (the plan's check, ``MipNavTrip``, navigate, the trip's overrides, step's and observe's texts, a
trip_start row) in its one sentence, before any record; the gate as the code sets it (on since the owner's yes for test rows,
docs/DECISIONS.md fw-38) admits it on every path, the runner's plan included (its check runs in a process of its own, which no patch
reaches); with the gate patched open, every path admits it, and each need refuses by name (a blank or withheld map, setting K, the oracle level, working_map on or graph, localize=no, a cell with a tool of its own); the
run is a row of its own and a localizing one; and with the option off nothing a run offers changes."""
import json
from pathlib import Path

from PIL import Image
import pytest

import mapnav_agent.tools as T
from mapnav_agent.events import trip_start_data
from mapnav_agent.testing.command_contract import set_keys
from mapnav_agent.testing.conformance_suite import load_hook
from mapnav_toolkit.refusal import Refused

import mip_nav.trip
from mip_nav import cli
from mip_nav.trip import MipNavTrip, Seat

from navigate_stub import captured

_HOOK = load_hook(Path(__file__).with_name("conformance.py"), "mip_nav_conformance")
TRACKED = {"position": "tracked"}
AT_ACTIONS = ("at", "declare_unreachable")


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", True)


def check(options, capsys):
    """The plan's check of these options (``describe --check-options``): its status and its message."""
    status = cli.main(["describe", "--check-options", json.dumps(options)])
    err = capsys.readouterr().err
    return status, json.loads(err)["message"] if status == 2 else err


def u_argv(folder):
    """The hook's navigate argv in setting U (its start pose taken out)."""
    args = _HOOK.argv(folder)
    at = args.index("--start-pose-map")
    del args[at:at + 2]
    return args


def a_trip(folder, **kwargs):
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    map_path = folder / "map.png"
    Image.new("RGB", (800, 400), (240, 236, 220)).save(map_path)
    topology = folder / "topology.json"
    topology.write_text('{"schema_version": "a stand-in", "nodes": [], "edges": []}')
    options = {"map_path": map_path, "map_topology": topology, "step_actions": AT_ACTIONS, "position": "tracked", **kwargs}
    if options["map_path"] is None or options.get("map_blank") or options.get("map_text") == "none":
        options["map_topology"] = None
    return MipNavTrip(request="Go", seat=Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=None,
                      trip_dir=folder / "trip", arrival_m=3.0, **options)


def test_switched_off_every_path_refuses_the_option_in_its_sentence(tmp_path, monkeypatch, capsys):
    """The switch turned off (a function's patch, as before fw-38). Control: the same paths admit position off, and each admits
    tracked once the gate is patched open again."""
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", False)
    gate = T.TRACKED_POSITION_GATE
    assert T.TRACKED_POSITION_WORDS_APPROVED is False and cli.POSITION_OPTION.values[0] == "off"
    assert T.tracked_position_offer_problems() == [gate] and "fw-38" in gate
    status, err = check(TRACKED, capsys)
    assert status == 2 and f"position tracked: {gate}" in err
    assert check({"position": "off"}, capsys)[0] == 0                                     # control
    for options in ({**TRACKED, "map_condition": "blank"}, {**TRACKED, "working_map": "graph"}, {**TRACKED, "localize": "no"}):
        status, err = check(options, capsys)                                              # the gate first, before any need
        assert status == 2 and err.startswith(f"position tracked: {gate}"), options
    with pytest.raises(Refused) as refused:
        a_trip(tmp_path / "t")
    assert str(refused.value) == f"position tracked: {gate}" and not (tmp_path / "t" / "trip").exists()
    assert a_trip(tmp_path / "off", position="off", step_actions=("localize",)).position == "off"           # control
    with pytest.raises(ValueError, match="switched off"):
        trip_start_data(harness="mip_nav", setting="U", roles={}, tools={"navigator": ("observe", "step")}, prompt_dir=tmp_path,
                        version="0", step_actions=AT_ACTIONS)
    with pytest.raises(ValueError, match="switched off"):
        T.step_parts(20, 3, AT_ACTIONS, (800, 400))
    with pytest.raises(ValueError, match="switched off"):
        T.observe_parts(("ahead",), 90, True, tracked=True)
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(u_argv(tmp_path / "nav") + ["--position", "tracked"]) == 2
    assert f"position tracked: {gate}" in capsys.readouterr().err
    assert not trips and not connects and not (tmp_path / "nav" / "trip").exists()
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", True)                     # control: the same command, the gate open
    (tmp_path / "nav2").mkdir()
    assert cli.main(u_argv(tmp_path / "nav2") + ["--position", "tracked"]) == 0 and len(trips) == 1
    assert trips[-1]["position"] == "tracked" and trips[-1]["step_actions"] == AT_ACTIONS


def test_by_default_every_path_admits_the_option(tmp_path, monkeypatch, capsys):
    """With no patch (the switch as the code sets it, the owner's yes for test rows, docs/DECISIONS.md fw-38): the plan's check admits
    tracked (and with map_text none), the runner's plan (make_spec: the harness's check in a process of its own, which no patch
    reaches) plans it as a row of its own, MipNavTrip makes the trip, model_offer_problems, trip_start_data, step's and observe's texts
    and the overrides take the at, and navigate in setting U hands the trip the option. The default does not move (position off), and
    a need still refuses by name (localize=no; setting K at navigate). Control: a run that asks for no position is planned with no row
    label and position off."""
    from mapnav_agent.memory import Rig
    from mapnav_runner import episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    assert T.TRACKED_POSITION_WORDS_APPROVED is True and T.tracked_position_offer_problems() == []
    assert cli.POSITION_OPTION.values[0] == "off"
    for options in (TRACKED, {**TRACKED, "map_text": "none"}, {**TRACKED, "cell": "map2world_free_walk"}):
        assert check(options, capsys)[0] == 0, options
    status, err = check({**TRACKED, "localize": "no"}, capsys)
    assert status == 2 and mip_nav.trip.TRACKED_NEED_LOCALIZE in err
    plain = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={})
    assert plain.options["position"] == "off" and episode.row_label(plain) is None
    spec = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=TRACKED)
    assert spec.options["position"] == "tracked" and episode.row_label(spec) == "ablation position=tracked"
    with pytest.raises(ValueError, match="it needs localize=yes"):
        episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={**TRACKED, "localize": "no"})
    trip = a_trip(tmp_path / "t")
    assert trip.position == "tracked" and trip.step_actions == AT_ACTIONS
    assert T.model_offer_problems(AT_ACTIONS) == []
    trip_start_data(harness="mip_nav", setting="U", roles={}, tools={"navigator": ("observe", "step")}, prompt_dir=tmp_path,
                    version="0", step_actions=AT_ACTIONS)
    assert T.TRACKED_STEP_CLAUSE + "." in T.step_parts(20, 3, AT_ACTIONS, (800, 400))[1]
    assert T.observe_parts(("ahead",), 90, True, tracked=True)[0].endswith(T.TRACKED_OBSERVE)
    rig = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.5, camera="cam")
    overrides = mip_nav.trip.prompt_overrides(rig, longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u",
                                              step_actions=AT_ACTIONS, picture=(800, 400), tracked=True)
    assert mip_nav.trip.quoted(T.TRACKED_STEP_CLAUSE)[1:-1] in "\n".join(overrides)
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "nav").mkdir()
    assert cli.main(u_argv(tmp_path / "nav") + ["--position", "tracked"]) == 0 and len(trips) == 1
    assert trips[-1]["position"] == "tracked" and trips[-1]["step_actions"] == AT_ACTIONS
    (tmp_path / "k").mkdir()
    assert cli.main(_HOOK.argv(tmp_path / "k") + ["--position", "tracked"]) == 2 and len(trips) == 1
    assert mip_nav.trip.TRACKED_START in capsys.readouterr().err


@pytest.mark.parametrize("change, words", [
    ({"map_condition": "blank"}, mip_nav.trip.TRACKED_NEED_SHOWN),
    ({"map_condition": "withheld", "map_text": "none"}, mip_nav.trip.TRACKED_NEED_SHOWN),
    ({"working_map": "graph"}, mip_nav.trip.TRACKED_WORKING.format(working="graph")),
    ({"map_text": "list", "working_map": "on"}, mip_nav.trip.TRACKED_WORKING.format(working="on")),
    ({"localize": "no"}, mip_nav.trip.TRACKED_NEED_LOCALIZE),
    ({"cell": "map2world_free_jev"}, "cell map2world_free_jev serves observe:jev"),
])
def test_the_plan_s_check_refuses_each_need_by_name(opened, capsys, change, words):
    """Control: tracked with a shown map, localize, working_map off and a free cell with no tool of its own passes; each need by its
    words."""
    assert check({**TRACKED, "cell": "map2world_free_walk"}, capsys)[0] == 0
    assert check({**TRACKED, "map_text": "none"}, capsys)[0] == 0           # no parse: the facing and the metres, no point
    status, err = check({**TRACKED, **change}, capsys)
    assert status == 2 and words in err, err


def test_the_trip_refuses_each_need_by_name_before_any_record(tmp_path, opened):
    trip = a_trip(tmp_path / "ok")
    assert trip.position == "tracked" and trip.step_actions == AT_ACTIONS
    for name, kwargs, words in (
            ("blank", {"map_blank": True}, mip_nav.trip.TRACKED_NEED_SHOWN),
            ("withheld", {"map_path": None, "map_text": "none", "step_actions": ("declare_unreachable",)}, mip_nav.trip.TRACKED_NEED_SHOWN),
            ("oracle", {"oracle": object()}, mip_nav.trip.TRACKED_ORACLE),
            ("k", {"start_pose": {"fx": 0.5, "fy": 0.5, "heading_map_deg": 0.0}}, mip_nav.trip.TRACKED_START),
            ("noat", {"step_actions": ("declare_unreachable",)}, mip_nav.trip.TRACKED_NEED_LOCALIZE),
            ("cell", {"cell": "map2world_free_jev"}, "cell map2world_free_jev serves observe:jev")):
        with pytest.raises(Refused) as refused:
            a_trip(tmp_path / name, **kwargs)
        assert words in str(refused.value), name
        assert not (tmp_path / name / "trip").exists()
    with pytest.raises(ValueError, match="exactly when position is tracked"):
        a_trip(tmp_path / "both", step_actions=("at", "localize"))
    with pytest.raises(ValueError, match="exactly when position is tracked"):
        a_trip(tmp_path / "offat", position="off")
    with pytest.raises(ValueError, match="position is one of"):
        a_trip(tmp_path / "bad", position="on")


def test_navigate_refuses_setting_k_and_the_oracle_level_before_any_record(tmp_path, monkeypatch, capsys, opened):
    """The runner's plan cannot see the setting; navigate can: K (the hook's argv) and the oracle level are refused there with their
    words, nothing written and nothing connected. Control: setting U hands the trip the option and the at in localize's place."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    (tmp_path / "k").mkdir()
    assert cli.main(_HOOK.argv(tmp_path / "k") + ["--position", "tracked"]) == 2
    assert mip_nav.trip.TRACKED_START in capsys.readouterr().err and not trips and not connects
    (tmp_path / "o").mkdir()
    socket = tmp_path / "relay.sock"
    socket.write_text("")
    assert cli.main(u_argv(tmp_path / "o") + ["--oracle-socket", str(socket), "--oracle-row", "oracle-pose", "--position",
                                         "tracked"]) == 2           # the socket names its row (O105)
    assert mip_nav.trip.TRACKED_ORACLE in capsys.readouterr().err and not trips and not connects
    assert not (tmp_path / "k" / "trip").exists() and not (tmp_path / "o" / "trip").exists()
    (tmp_path / "u").mkdir()
    assert cli.main(u_argv(tmp_path / "u") + ["--position", "tracked"]) == 0
    assert trips[-1]["position"] == "tracked" and trips[-1]["step_actions"] == AT_ACTIONS


def test_the_overrides_hand_mip_the_option_s_words_and_with_off_they_are_the_base_s(opened):
    """prompt_overrides with tracked: observe's and step's descriptions carry the option's words; without it they are byte for byte
    the overrides of a run that never heard of the option (the default arguments)."""
    from mapnav_agent.memory import Rig
    rig = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=0.5, camera="cam")
    base = mip_nav.trip.prompt_overrides(rig, longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u",
                                         step_actions=("localize", "declare_unreachable"), picture=(800, 400))
    off = mip_nav.trip.prompt_overrides(rig, longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u",
                                        step_actions=("localize", "declare_unreachable"), picture=(800, 400), tracked=False)
    assert off == base
    tracked = mip_nav.trip.prompt_overrides(rig, longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u",
                                            step_actions=AT_ACTIONS, picture=(800, 400), tracked=True)
    joined = "\n".join(tracked)
    spelled = lambda text: mip_nav.trip.quoted(text)[1:-1]                 # as a Hydra override spells it (its quote escaped)
    assert spelled(T.TRACKED_STEP_CLAUSE) in joined and spelled(T.TRACKED_OBSERVE.strip()) in joined
    assert "first action of every step" in joined
    assert [o.split("=", 1)[0] for o in tracked] == [o.split("=", 1)[0] for o in base]          # the same slots, no new one
    with pytest.raises(ValueError):
        mip_nav.trip.prompt_overrides(rig, longest_walk_m=20, arrival_m=3, start_pose=None, variant="map2world_u",
                                      step_actions=AT_ACTIONS, picture=(800, 400))


def test_a_tracked_run_is_a_row_of_its_own_and_localizing():
    """Through the harness's own check (in a process of its own: the switch as the code sets it, on since fw-38; T1 stubbed the check
    while the switch was off): the row label names position=tracked, a run without it has none, its resolved options differ (so its
    config_sha256 does), and the runner treats it as a localizing run."""
    from mapnav_runner import designs, episode, machine
    from graph_fixture import pin_design_contract
    pin = pin_design_contract()
    tracked = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options=TRACKED)
    off = episode.make_spec("mip_nav", pin.EPISODE, machine.Machine(), models=pin.named("mip_nav"), options={})
    assert episode.row_label(tracked) == "ablation position=tracked" and episode.row_label(off) is None
    assert tracked.options["position"] == "tracked" and off.options["position"] == "off"
    design = designs.get("mip_nav")
    assert design.localizing_in(TRACKED) and design.localizing_in({**TRACKED, "localize": "no"})
    assert design.ablations_in(TRACKED) == ["position=tracked"] and design.ablations_in({}) == []
