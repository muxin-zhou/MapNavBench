"""What mip_nav's command adds to every harness's command contract (mapnav_agent.command; the contract's own cases, budgets and describe
run through its hook's COMMAND over every registered harness in the root suite, tests/test_harness_conformance.py): settings U and K and the oracle level, one navigator at effort xhigh offered observe and
step, a blocked check that calls no model, the map condition, the view size, the cell, the run's type of input (the first row that holds
what the cell's tools read, any other refused before the trip and at the plan's check), the run's success radius as its arrival radius (a
run without one refused), MIP's interpreter refused when it is not there, and the budgets' refusals."""
import json
from pathlib import Path

import pytest

import mapnav_toolkit.controller
from mapnav_agent.testing.command_contract import Part, given, set_keys
from mapnav_agent.testing.conformance_suite import load_hook
from mapnav_toolkit import map_parse
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.robot_card import card_path
from mapnav_toolkit.runtime import BudgetLimits

import mip_nav.trip
from mip_nav import cli
from mip_nav.trip import MipNavBudgets, cells, mip_python

from navigate_stub import READS, captured          # shared with test_map_list (a module name of this folder alone)

_HOOK = load_hook(Path(__file__).with_name("conformance.py"), "mip_nav_conformance")   # its hook
argv = _HOOK.argv

# What each cell's tools read, as MIP composes it (tests/test_tool_input.py checks these against MIP's own composition).
U_AND_K_SEES = ("request", "start_pose", "map_image", "map_text", "robot_card", "camera_note:*", "rgb:*", "tool_result:observe", "tool_result:step",
                "odometry")


def test_it_runs_u_k_and_the_oracle_level_with_one_navigator_and_two_tools():
    described = cli.CONTRACT.describe()
    assert described["settings"] == ["U", "K", "oracle-pose", "oracle-start-route",      # O105: the start and its route row
                                     "oracle-ask-where"]                                  # W6: the row whose robot may ask
    assert described["oracle_channels"] == {"oracle-pose": ["pose"], "oracle-start-route": ["start_pose", "route"],
                                            "oracle-ask-where": ["pose"]}
    assert described["localization_free"] is True and described["map_free_option"] == ["map_condition", "withheld"]
    assert described["blank_map_option"] == ["map_condition", "blank"]
    assert [r["name"] for r in described["roles"]] == ["navigator"] and described["roles"][0]["effort"] == "xhigh"
    assert described["tools"] == {"navigator": ["observe", "step"]}
    from mip_nav.trip import SEATS                 # fw-4: the seat each backend runs on, as the trip picks it (Seat)
    assert described["seats"] == {**{backend: f"mip:{name}" for backend, name in SEATS.items()}, "*": "mip:mini"}
    assert described["prompts"]["name"] == "mip_nav/mip_code"       # the folder that holds every word the model reads
    assert {o["name"]: o["values"] for o in described["options"]} == {
        "map_condition": ["shown", "blank", "withheld"], "view_size": ["640x360", "full"], "navigator_cameras": ["all"],
        "cell": ["map2world_minimal", "map2world_free_depth", "map2world_free_jev", "map2world_free_no_arrival", "map2world_free_routes",
                 "map2world_free_tool", "map2world_free_walk", "map2world_jev", "map2world_loc_vo", "map2world_loc_vo_mvl", "map2world_routes"],
        "tool_input": ["rgb", "rgbd"], "robot_words": ["card", "small_robot"], "show_limits": ["no", "yes"],
        "localize": ["yes", "no"], "declare_unreachable": ["yes", "no"],       # P19 (fw-19, the point form) and P20 (fw-20) on by default
        "map_text": ["parse", "none", "list", "list_xy"],     # P24 B2: the picture-only ablation; P30: the list, behind its gate
        "open_door": ["no", "yes"],                                               # fw-27 (1): off by default, its words await a yes
        "working_map": ["off", "on", "graph"],                # P30 (W2b-2a): off by default, its words behind two flags; P31: graph
        "position": ["off", "tracked"],                       # P35: off by default, its words behind a switch (on: fw-38)
        "odometry": ["off", "line", "tool"],                  # round 3 T3: off by default, its words behind a switch (on: fw-40);
                                                              # tool (W6): its own MCP tool, its words behind a closed switch
        "go_to": ["off", "point"],                            # round 3 T5: off by default, its words approved for test rows (fw-42)
        "arrival_mark": ["off", "depth"],                     # round 3 T8: off by default, its words approved for test rows (fw-45)
        "map_gap": ["off", "stated", "stated_reading"],       # round 3 T12: off by default, its words approved for test rows (fw-47)
        "trip_rules": ["untold", "told"],                     # round 3 T22: untold by default, its words behind a closed switch
        "route_form": ["list", "drawn", "suggested", "checkpoints"],   # Stage 2 Phase 0.5's arms: list by default, the arms' DRAFT
                                                                        # words behind a closed switch
        "ask_where": ["0", "1", "2", "3"],                    # W6: 0 by default, its words behind a closed switch
        "map_reader": ["model", "drawn"]}                     # W7: a model's reading by default, the drawn reader's exact text
    assert described["door_options"] == {"open_door": ["yes"]} and "opens_doors" not in described
    assert described["walk_rule_options"] == {"trip_rules": ["told"]}     # round 3 T22: its line tells the walk cap's rule
    assert described["localizing"] == {"localize": ["yes"], "working_map": ["graph"], "position": ["tracked"]}    # a localize run: recorded, never gated
    assert described["option_tools"] == {"working_map": {"graph": {"navigator": ["map"]}},    # (fw-19); the owned map's tool (P31)
                                         "odometry": {"tool": {"navigator": ["odometry"]}},   # and the odometry tool (W6)
                                         "ask_where": {n: {"navigator": ["ask_where"]} for n in ("1", "2", "3")}}   # and ask_where
    assert described["parse_free"] == {"map_text": ["none"]}      # it reads no parse (P24 B2)
    assert described["ablations"] == {"cell": ["map2world_routes", "map2world_free_routes"], "map_text": ["none", "list", "list_xy"],
                                      "working_map": ["on", "graph"], "position": ["tracked"], "odometry": ["line", "tool"],
                                      "go_to": ["point"], "arrival_mark": ["depth"], "map_gap": ["stated", "stated_reading"],
                                      "trip_rules": ["told"], "route_form": ["drawn", "suggested", "checkpoints"],
                                      "ask_where": ["1", "2", "3"]}
    # go_to (round 3 T5): a run of point reads the rig's depth and shows the navigator depth_point; every other run, neither
    assert described["option_reads"] == {"go_to": {"point": ["depth"]}, "arrival_mark": {"depth": ["depth"]}}
    assert described["option_sees"] == {"go_to": {"point": {"navigator": ["depth_point"]}},
                                        "arrival_mark": {"depth": {"navigator": ["depth_point"]}}}
    # the measured arrival (round 3 T8): a run of depth reads the rig's depth and shows the navigator depth_point, once beside go_to
    assert cli.CONTRACT.reads_in({"arrival_mark": "depth"}) == ("rgb", "depth") and cli.CONTRACT.reads_in({"arrival_mark": "off"}) == ("rgb",)
    assert cli.CONTRACT.reads_in({"arrival_mark": "depth", "go_to": "point"}) == ("rgb", "depth")
    assert cli.CONTRACT.sees_in("navigator", {"map_condition": "shown", "arrival_mark": "depth"}, setting="U") == (
        *U_AND_K_SEES, "depth_point")
    assert cli.CONTRACT.sees_in("navigator", {"map_condition": "shown", "arrival_mark": "depth", "go_to": "point"}, setting="U") == (
        *U_AND_K_SEES, "depth_point")
    assert cli.CONTRACT.reads_in({"go_to": "point"}) == ("rgb", "depth") and cli.CONTRACT.reads_in({"go_to": "off"}) == ("rgb",)
    assert cli.CONTRACT.sees_in("navigator", {"map_condition": "shown", "go_to": "point"}, setting="U") == (*U_AND_K_SEES, "depth_point")
    assert cli.CONTRACT.sees_in("navigator", {"map_condition": "shown", "go_to": "off"}, setting="U") == U_AND_K_SEES
    assert described["inputs"] == ["start_pose_map", "oracle", "robot_card", "episode"]   # the told card; the public episode id (O109)
    assert described["option_providers"] == {"cell": {"map2world_jev": ["typesafe"]}}     # Jev as a tool (O85): its key for that cell alone
    assert cli.CONTRACT.sees_in("navigator", {"map_condition": "shown"}, setting="U") == U_AND_K_SEES
    assert cli.CONTRACT.sees_in("navigator", {"map_condition": "withheld"}) == (
        "request", "robot_card", "camera_note:*", "rgb:*", "tool_result:observe", "tool_result:step", "odometry")
    assert "true_pose" in cli.CONTRACT.sees_in("navigator", {"map_condition": "shown"}, setting="oracle-pose")
    # a graph run (P31) is offered the map tool and shown its result; every other run, observe and step alone
    assert cli.CONTRACT.sees_in("navigator", {"map_condition": "shown", "working_map": "graph"}, setting="U") == (
        *U_AND_K_SEES, "tool_result:map")
    assert cli.CONTRACT.tools_in("navigator", {"working_map": "graph"}) == ("observe", "step", "map")
    assert all(cli.CONTRACT.tools_in("navigator", {"working_map": value}) == ("observe", "step") for value in ("off", "on"))
    told = cli.CONTRACT.sees_in("navigator", {"map_condition": "shown"}, setting="oracle-start-route")
    assert "told_route" in told and "start_pose" in told and "true_pose" not in told      # each row shows its own channels alone
    assert "told_route" not in cli.CONTRACT.sees_in("navigator", {"map_condition": "shown"}, setting="oracle-pose")
    # the ask_where row (W6): shown the true pose (its pose channel) and the tool's result, and offered the tool, with 1 or more
    asked = cli.CONTRACT.sees_in("navigator", {"map_condition": "shown", "ask_where": "1"}, setting="oracle-ask-where")
    assert asked == (*U_AND_K_SEES[:2], "true_pose", *U_AND_K_SEES[2:], "tool_result:ask_where") and "told_route" not in asked
    assert "true_pose" not in cli.CONTRACT.sees_in("navigator", {"map_condition": "shown", "ask_where": "1"}, setting="U")
    assert cli.CONTRACT.tools_in("navigator", {"ask_where": "1"}) == ("observe", "step", "ask_where")
    assert cli.CONTRACT.tools_in("navigator", {"ask_where": "0"}) == ("observe", "step")


def test_every_experiment_of_ours_is_a_cell_the_default_first():
    found = sorted(p.stem for p in mip_nav.trip.EXPERIMENTS.glob("map2world*.yaml"))
    assert cells()[0] == "map2world_minimal" and sorted(cells()) == found


def test_navigate_hands_the_trip_its_seat_map_view_size_radius_and_cell(tmp_path, monkeypatch):
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects, seats = [], [], []
    captured(monkeypatch, trips, connects, seats)
    for name in ("a", "b", "w"):
        (tmp_path / name).mkdir()
    assert cli.main(argv(tmp_path / "a")) == 0
    shown = trips[-1]
    assert (seats[-1]["backend"], seats[-1]["model"], seats[-1]["effort"], shown["cell"]) == ("claude", "claude-opus-5-5", "xhigh", "map2world_minimal")
    assert shown["map_path"].name == "map.png" and shown["start_pose"] == {"fx": 0.5, "fy": 0.5, "heading_map_deg": 90.0}
    assert (shown["view_size"], shown["arrival_m"], shown["cameras"], shown["map_blank"]) == ("640x360", 3.0, None, False)
    assert shown["sees"] == U_AND_K_SEES and shown["ledger"].limits.max_model_calls == BudgetLimits.max_model_calls
    assert shown["tool_input"] == "rgb" and shown["run_info"]["tool_input"] == "rgb" and shown["run_info"]["cell_reads"] == []
    assert connects[-1]["checker"].rule == "go_around" and "semantics" not in connects[-1]["adapter_config"]
    assert (tmp_path / "a" / "trip" / map_parse.RECORD).exists() and shown["map_topology"] is not None
    assert shown["map_reading"]["reader"] == map_parse.PARSE_STEP.reader and shown["map_reading"]["cached"] is True     # its stage (P24)
    assert shown["map_text"] == "parse"
    args = given(argv(tmp_path / "b"), "--success-radius-m", "1") + ["--map-condition", "withheld", "--view-size", "full", "--cell",
                                                                     "map2world_free_walk"]
    assert cli.main(args) == 0
    hidden = trips[-1]
    assert hidden["map_path"] is None and hidden["map_topology"] is None and hidden["cell"] == "map2world_free_walk"
    assert (hidden["view_size"], hidden["arrival_m"]) == ("full", 1.0)
    assert not (tmp_path / "b" / "trip" / map_parse.RECORD).exists()
    assert cli.main(argv(tmp_path / "w") + ["--map-condition", "blank"]) == 0
    white = trips[-1]
    assert white["map_path"].name == "map.png" and white["map_blank"] is True and white["map_topology"] is None
    assert white["map_reading"] == map_parse.no_reading().record and hidden["map_reading"]["reader"] == "none"


def test_navigate_hands_the_trip_the_public_episode_id_and_repeat_and_refuses_a_run_without_them(tmp_path, monkeypatch, capsys):
    """The run's public episode identity (O109) reaches the trip's run_info as given, where the localizers' drift seed is read
    (env.Map2WorldEnv: sha256 of "<episode id>:<repeat>"); a command without it is refused before any trip."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name in ("a", "b", "c"):
        (tmp_path / name).mkdir()
    assert cli.main(given(argv(tmp_path / "a"), "--repeat", "2")) == 0
    assert (trips[-1]["run_info"]["episode_id"], trips[-1]["run_info"]["repeat"]) == ("area_C-L2-dev-0029", 2)
    capsys.readouterr()
    for flag in ("--episode-id", "--repeat"):
        args = argv(tmp_path / ("b" if flag == "--episode-id" else "c"))
        at = args.index(flag)
        with pytest.raises(SystemExit) as refused:            # the command's parser refuses it, a refusal's exit
            cli.main(args[:at] + args[at + 2:])
        assert refused.value.code == 2 and f"required: {flag}" in capsys.readouterr().err
    assert len(trips) == 1 and "episode" in cli.CONTRACT.inputs


@pytest.mark.parametrize("cell, chosen, words", [
    ("map2world_free_depth", "rgb", "tool_input rgb does not hold what its tools read, ['depth', 'rgb']: its type is rgbd"),
    ("map2world_minimal", "rgbd", "tool_input rgbd holds more than its tools read, []: its type is rgb"),
    ("map2world_free_tool", "rgbd", "tool_input rgbd holds more than its tools read, ['rgb']: its type is rgb")])
def test_a_type_of_input_that_is_not_the_cell_s_is_refused_before_the_trip(tmp_path, monkeypatch, capsys, cell, chosen, words):
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    assert cli.main(argv(tmp_path) + ["--cell", cell, "--tool-input", chosen]) == 2
    assert f"cell {cell}: {words}" in capsys.readouterr().err and not trips and not connects
    assert cli.main(["describe", "--check-options", json.dumps({"cell": cell, "tool_input": chosen})]) == 2      # the runner's plan
    assert words in capsys.readouterr().err


def test_a_cell_that_reads_depth_runs_with_rgbd_and_the_trip_is_told(tmp_path, monkeypatch, capsys):
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    assert cli.main(argv(tmp_path) + ["--cell", "map2world_free_depth", "--tool-input", "rgbd"]) == 0
    assert trips[-1]["tool_input"] == "rgbd" and trips[-1]["run_info"]["cell_reads"] == ["depth", "rgb"]
    capsys.readouterr()
    assert cli.main(["describe", "--check-options", json.dumps({"cell": "map2world_free_depth", "tool_input": "rgbd"})]) == 0
    assert json.loads(capsys.readouterr().out)["tool_input"] == "rgbd"


def test_the_default_cell_is_not_composed_so_a_default_run_needs_no_second_interpreter(tmp_path, monkeypatch):
    monkeypatch.setattr(mip_nav.trip, "cell_tokens", lambda cell: pytest.fail("composed"))
    assert mip_nav.trip.cell_reads("map2world_minimal") == ()


def test_a_run_without_the_radius_is_refused(tmp_path, monkeypatch, capsys):
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    args = argv(tmp_path)
    at = args.index("--success-radius-m")
    assert cli.main(args[:at] + args[at + 2:]) == 2
    assert "--success-radius-m" in capsys.readouterr().err and not trips and not connects


def test_mips_interpreter_is_refused_naming_where_to_read_how_to_make_it(tmp_path, monkeypatch):
    monkeypatch.setenv(mip_nav.trip.PYTHON_ENV, str(tmp_path / "nothing" / "bin" / "python"))
    with pytest.raises(Refused, match="README.md"):
        mip_python()


def test_the_option_check_refuses_a_missing_interpreter_for_the_default_cell_too(tmp_path, monkeypatch, capsys):
    """The runner's plan runs this check (describe --check-options): every cell's trip runs in MIP's interpreter."""
    monkeypatch.setenv(mip_nav.trip.PYTHON_ENV, str(tmp_path / "nothing" / "bin" / "python"))
    assert cli.main(["describe", "--check-options", json.dumps({"cell": "map2world_minimal"})]) == 2
    assert "MIP's interpreter" in capsys.readouterr().err


def test_a_model_is_refused_on_the_seat_that_only_runs_the_scripted_cells(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv("TYPESAFE_API_KEY", "a key no call reads")
    refused = cli.main([*argv(tmp_path), "--nav-backend", "jev", "--nav-model", "jev-1.14.0"])
    assert refused != 0 and "mini seat" in capsys.readouterr().err


@pytest.mark.parametrize("override, words", [({"longest_walk_m": 0}, "longest_walk_m"), ({"longest_walk_m": 1e6}, "longest_walk_m"),
                                             ({"max_step_actions": 0}, "max_step_actions"), ({"session_percent": 100}, "session_percent")])
def test_the_budgets_refuse_what_cannot_run(override, words):
    with pytest.raises(Refused, match=words):
        MipNavBudgets(**override)


def test_the_ledgers_counts_never_end_a_trip_before_the_caps():
    """Each model call runs at most max_step_actions actions, each at most motions_per_action motions and captures."""
    budgets = MipNavBudgets()
    limits = cli.ledger_limits(budgets)
    assert limits.max_actions >= limits.max_model_calls * budgets.max_step_actions * cli.motions_per_action()


def test_the_contract_declares_free_exactly_the_cells_on_mip_s_scripted_endpoint():
    """fw-13: ``./mapnav conformance`` runs mip_nav's runner trip only under an OFFLINE_RUN its contract declares free, so
    ``free_options`` lists exactly the cells on MIP's scripted endpoint (``trip.FREE_CELLS``; test_endpoint_start.py
    holds those to ``api: fake``), and the runner reads the same: the default cell is not free."""
    from mapnav_runner import designs
    from mip_nav import trip
    from mip_nav.cli import CONTRACT
    free = [cell for cell in trip.cells() if cell.startswith(trip.FREE_CELLS)]
    assert "map2world_free_walk" in free and list(CONTRACT.free_options["cell"]) == free
    assert CONTRACT.describe()["free_options"] == {"cell": free}
    assert designs.get("mip_nav").free_in({"cell": "map2world_free_walk"}) == ["cell=map2world_free_walk"]
    assert designs.get("mip_nav").free_in(None) == [] and designs.get("mip_nav").free_in({"cell": "map2world_jev"}) == []


def test_the_contract_names_every_cell_that_attaches_an_outside_mcp_server():
    """fw-5: the runner refuses a cell that attaches an outside MCP server (a server other than the harness's own, under
    agent.tools.inside.servers, through the cell's defaults) on a test area below sandbox level L1, so the contract's
    ``outside_tools`` lists exactly those cells."""
    import yaml
    from mip_nav import trip
    from mip_nav.cli import CONTRACT

    def servers(cell):
        doc = yaml.safe_load((trip.EXPERIMENTS / f"{cell}.yaml").read_text())
        names = set(((doc.get("agent") or {}).get("tools") or {}).get("inside", {}).get("servers") or {})
        for parent in doc.get("defaults") or ():
            if isinstance(parent, str) and parent != "_self_" and (trip.EXPERIMENTS / f"{parent}.yaml").is_file():
                names |= servers(parent)
        return names - {"harness"}
    attaching = sorted(cell for cell in trip.cells() if servers(cell))
    assert attaching == sorted(CONTRACT.outside_tools["cell"]) == ["map2world_free_depth", "map2world_free_tool", "map2world_loc_vo", "map2world_loc_vo_mvl"]
    assert CONTRACT.describe()["outside_tools"] == {"cell": ["map2world_free_depth", "map2world_free_tool", "map2world_loc_vo", "map2world_loc_vo_mvl"]}


def test_the_trip_is_told_the_robot_card_it_is_given_and_the_first_version_tells_none(tmp_path, monkeypatch, capsys):
    """robot_words card (the default) hands the trip the told robot's card (--robot-card, the runner's), its limits only with show_limits;
    robot_words small_robot, the first version, hands it none. A card version given no card (a body without one yet) is told none, the
    first version's words. A card with small_robot, show_limits without the card version and a card not for simulation are refused before
    the trip, with the fix."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name in ("card", "limits", "plain", "none", "w", "x", "y"):
        (tmp_path / name).mkdir()
    assert cli.main(argv(tmp_path / "card")) == 0
    assert (trips[-1]["card"].id, trips[-1]["show_limits"]) == ("go2_harness", False)
    assert cli.main(argv(tmp_path / "limits") + ["--show-limits"]) == 0 and trips[-1]["show_limits"] is True

    def without_card(args):
        at = args.index("--robot-card")
        return args[:at] + args[at + 2:]

    assert cli.main(without_card(argv(tmp_path / "plain")) + ["--robot-words", "small_robot"]) == 0
    assert (trips[-1]["card"], trips[-1]["show_limits"]) == (None, False)
    assert cli.main(without_card(argv(tmp_path / "none"))) == 0        # a body without a card yet: told none, the first version's words
    assert (trips[-1]["card"], trips[-1]["show_limits"]) == (None, False)
    told = len(trips)
    assert cli.main(argv(tmp_path / "w") + ["--robot-words", "small_robot"]) == 2
    assert "robot_words small_robot tells no card: drop --robot-card" in capsys.readouterr().err
    assert cli.main(argv(tmp_path / "x") + ["--robot-words", "small_robot", "--show-limits"]) == 2
    assert "show_limits tells the card's limits: it needs robot_words card" in capsys.readouterr().err
    real = tmp_path / "real_only.json"
    doc = json.loads(card_path("go2_harness").read_text())
    real.write_text(json.dumps({**doc, "environments": {"value": ["real_world"], "source": "a test"}}))
    assert cli.main(given(argv(tmp_path / "y"), "--robot-card", str(real))) == 2
    assert "is not for simulation" in capsys.readouterr().err and len(trips) == told


def test_the_proposed_actions_reach_the_trip_only_when_chosen_and_their_refusals_say_the_fix(tmp_path, monkeypatch, capsys):
    """localize (fw-19, P24's point form, since 0.8.0) and declare_unreachable (fw-20, since 0.7.0) are on by default: a run that names
    neither is offered both, each turned off takes its own away. localize is offered whenever a picture is shown (shown or blank) and
    not when the map is withheld; the routes cells need localize, a shown map and its parse (fw-22): refused before the trip, by navigate
    and by the runner's plan. map_text=none (P24 B2) reads no parse and keeps localize."""
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name in ("plain", "off", "no_localize", "neither", "blank", "withheld", "picture", "routes", "x", "y"):
        (tmp_path / name).mkdir()
    assert cli.main(argv(tmp_path / "plain")) == 0
    assert trips[-1]["step_actions"] == ("localize", "declare_unreachable") == cli.DEFAULT_STEP_ACTIONS
    assert "localize" not in trips[-1]["run_info"] and "declare_unreachable" not in trips[-1]["run_info"]   # one record: step_actions
    assert cli.main(argv(tmp_path / "off") + ["--declare-unreachable", "no"]) == 0
    assert trips[-1]["step_actions"] == ("localize",)
    assert cli.main(argv(tmp_path / "no_localize") + ["--localize", "no"]) == 0
    assert trips[-1]["step_actions"] == ("declare_unreachable",)
    assert cli.main(argv(tmp_path / "neither") + ["--localize", "no", "--declare-unreachable", "no"]) == 0
    assert trips[-1]["step_actions"] == ()
    assert cli.main(argv(tmp_path / "blank") + ["--map-condition", "blank"]) == 0
    assert trips[-1]["step_actions"] == ("localize", "declare_unreachable")           # a white picture is a picture
    assert cli.main(argv(tmp_path / "withheld") + ["--map-condition", "withheld"]) == 0
    assert trips[-1]["step_actions"] == ("declare_unreachable",)                      # no picture to point at
    assert cli.main(argv(tmp_path / "picture") + ["--map-text", "none"]) == 0
    assert trips[-1]["step_actions"] == ("localize", "declare_unreachable") and trips[-1]["map_topology"] is None
    assert trips[-1]["map_text"] == "none" and trips[-1]["map_reading"]["reader"] == "none"
    assert not (tmp_path / "picture" / "trip" / map_parse.RECORD).exists()
    assert cli.main(argv(tmp_path / "routes") + ["--cell", "map2world_routes"]) == 0 and trips[-1]["cell"] == "map2world_routes"
    told = len(trips)
    for name, extra in (("x", ["--cell", "map2world_free_routes", "--localize", "no"]),
                        ("y", ["--cell", "map2world_routes", "--map-text", "none"])):
        assert cli.main(argv(tmp_path / name) + extra) == 2
        assert ("its routes run on mip_nav's own parse from the node nearest the point the model last localized: it needs localize=yes, "
                "map_condition shown and map_text parse") in capsys.readouterr().err
    assert cli.main(["describe", "--check-options", json.dumps({"cell": "map2world_routes", "localize": "no"})]) == 2   # the runner's plan
    assert "it needs localize=yes" in capsys.readouterr().err and len(trips) == told


def test_a_withheld_map_is_offered_no_localize():
    assert cli.step_actions_in({"map_condition": "withheld"}) == ("declare_unreachable",)
    assert cli.step_actions_in({"map_condition": "withheld", "declare_unreachable": "no"}) == ()


def test_open_door_is_off_by_default_and_a_run_choosing_it_reaches_the_trip(tmp_path, monkeypatch, capsys):
    """fw-27 (1), fw-32: the door action is an option, off by default (no run is offered it, and none is told its words); a run choosing it
    reaches the trip as a step action, before the trip and at the runner's plan (``describe --check-options``), its words approved (the
    owner's yes of 2026-11-10). The card's limits may be told with it (the card's door line, fw-32 (e))."""
    assert "open_door" not in cli.DEFAULT_STEP_ACTIONS and cli.step_actions_in({"open_door": "yes"})[0] == "open_door"
    set_keys(monkeypatch, cli.CONTRACT)
    trips, connects = [], []
    captured(monkeypatch, trips, connects)
    for name in ("no", "yes"):
        (tmp_path / name).mkdir()
    assert cli.main(argv(tmp_path / "no")) == 0                            # control: the default offers no door action
    assert "open_door" not in trips[-1]["step_actions"]
    assert cli.main(argv(tmp_path / "yes") + ["--open-door", "yes"]) == 0
    assert trips[-1]["step_actions"] == ("open_door", "localize", "declare_unreachable")
    assert cli.main(["describe", "--check-options", json.dumps({"open_door": "yes"})]) == 0
    limits = {"open_door": "yes", "show_limits": "yes", "robot_words": "card"}
    assert cli.main(["describe", "--check-options", json.dumps(limits)]) == 0
    assert cli.main(["describe", "--check-options", json.dumps({**limits, "open_door": "no"})]) == 0
    assert "await the owner's yes" not in capsys.readouterr().err


def test_the_map_reader_chooses_whose_reading_the_map_turn_sends_and_is_refused_where_it_sends_none():
    """W7: map_reader is the contract's reader_option; model (the default) reads the parse cache's model entry, drawn the drawn reader's
    exact text (map_parse.DRAWN_STEP); drawn is refused with no reading sent (withheld or blank map, map_text none), with map_gap
    stated_reading, whose line names the reading as made from the picture alone, and with working_map graph, whose tool's description
    calls the map's text a reading."""
    import pytest
    from mapnav_toolkit.map_parse import DRAWN_STEP, PARSE_STEP
    from mapnav_toolkit.refusal import Refused
    from mip_nav import trip
    from mip_nav.cli import CONTRACT
    assert CONTRACT.reader_option == "map_reader" and CONTRACT.describe()["reader_option"] == "map_reader"
    assert CONTRACT.reading_step_in({}) == PARSE_STEP
    assert CONTRACT.reading_step_in({"map_reader": "model"}) == PARSE_STEP
    assert CONTRACT.reading_step_in({"map_reader": "drawn"}) == DRAWN_STEP
    assert CONTRACT.reading_step_in({"map_reader": "drawn", "map_text": "none"}) is None
    trip.map_reader_refusal("model", map_condition="withheld", map_text="none", map_gap="stated_reading")
    trip.map_reader_refusal("drawn", map_condition="shown", map_text="parse", map_gap="stated")
    trip.map_reader_refusal("drawn", map_condition="shown", map_text="parse", map_gap="off", working="on")
    trip.map_reader_refusal("model", map_condition="shown", map_text="parse", map_gap="off", working="graph")
    for kw in ({"map_condition": "withheld", "map_text": "parse", "map_gap": "off"},
               {"map_condition": "blank", "map_text": "parse", "map_gap": "off"},
               {"map_condition": "shown", "map_text": "none", "map_gap": "off"},
               {"map_condition": "shown", "map_text": "parse", "map_gap": "stated_reading"},
               {"map_condition": "shown", "map_text": "parse", "map_gap": "off", "working": "graph"}):
        with pytest.raises(Refused):
            trip.map_reader_refusal("drawn", **kw)
