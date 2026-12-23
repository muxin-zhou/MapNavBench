"""The episode axes through ``./mapnav run`` (fw-15): ``--told-robot``, ``--execution-rung`` and ``--world`` resolve
through the robot records, the execution-rung registry and the world ladder, refuse before anything starts, reach the
simulator server, and write report.json's ``robots``, ``execution``, ``world`` and the told card into the row
identity."""
import dataclasses
import json
import math

import pytest

from mapnav_eval.sim.world import BASE_SHA256, from_document
from mapnav_eval.sim.capabilities import SimRefusal
from mapnav_runner import designs, episode, machine as machine_mod, robots, world_truth
from mapnav_runner.__main__ import build_parser, spec_from_args
from mapnav_runner.robots import RobotRefused

EPISODE = "area_C-L2-dev-0029"
FAR = {"name": "crate", "initial": "absent", "xmin": 900.0, "xmax": 901.0, "ymin": 900.0, "ymax": 901.0,
       "zmin": 0.0, "zmax": 1.0}
W1 = {"schema": "mapnav.world/1", "rung": "W1", "summary": "a crate appears far away after 1 s",
      "layers": [{"id": "far", "kind": "boxes", "objects": [FAR]}],
      "events": [{"id": "crate_in", "action": "appear", "target": "crate", "at_s": 1.0}]}


@pytest.fixture
def world_file(tmp_path):
    path = tmp_path / "w1.json"
    path.write_text(json.dumps(W1))
    return path


def spec(harness="mapgpt", **kw):
    kw.setdefault("purpose", "diagnostic")
    if harness == "mip_nav":
        kw.setdefault("executables", {})
    return episode.make_spec(harness, EPISODE, machine_mod.Machine(), mode="placement", run_name="p", **kw)


def test_a_run_declaring_no_axis_records_what_a_run_did_before_the_flags():
    plain = spec()
    assert plain.body == "capsule" and (plain.told_robot, plain.execution_rung, plain.world) == (None, None, None)
    assert not {"told_robot", "execution_rung", "world"} & set(episode.spec_record(plain))   # spec_sha256 unchanged
    assert episode.axis_server_args(plain) == ()


def test_the_axes_resolve_to_the_body_the_follower_and_the_world_file(world_file):
    s = spec("mip_nav", sim="kinematic", execution_rung="E2", told_robot="g1_isaaclab_rough", world=str(world_file))
    assert s.body == "capsule" and s.execution_rung == {"id": "E2", "follower": "nav2_rpp"}
    assert s.told_robot == "g1_isaaclab_rough"
    assert s.world == {"file": str(world_file.resolve()), "rung": "W1", "sha256": from_document(W1).sha256}
    assert episode.axis_server_args(s) == ("--follower", "nav2_rpp", "--world", str(world_file.resolve()))
    assert spec(execution_rung="go2").body == "go2"                      # a rung by name; it names its body
    record = episode.spec_record(s)
    assert record["execution_rung"] == s.execution_rung and record["world"] == s.world


def test_the_run_flags_reach_the_spec(world_file):
    args = build_parser().parse_args(["run", "--harness", "mip_nav", "--episode", EPISODE, "--mode", "placement",
                                      "--purpose", "diagnostic", "--sim", "kinematic", "--execution-rung", "E3",
                                      "--told-robot", "ideal_point", "--world", str(world_file)])
    s = spec_from_args(args, machine_mod.Machine())
    assert (s.body, s.told_robot, s.execution_rung["id"], s.world["rung"]) == ("go2", "ideal_point", "E3", "W1")


@pytest.mark.parametrize("kw, words", [
    ({"execution_rung": "E9"}, "SIM-EXECUTION-RUNG: no execution rung 'E9'"),
    ({"execution_rung": "E3", "body": "point"}, "EXECUTION_RUNG_BODY: --execution-rung E3 runs the go2 body"),
    ({"execution_rung": "E2", "purpose": "comparison"}, "EXECUTION_RUNG_DIAGNOSTIC: execution rung E2"),
    ({"told_robot": "wheelie"}, "ROBOT-UNKNOWN: no robot 'wheelie'"),
])
def test_a_bad_axis_is_refused_in_its_own_words_before_the_run_folder_exists(kw, words):
    with pytest.raises(episode.Refused, match=words):
        spec(**kw)


def test_a_told_robot_is_refused_before_anything_starts_where_no_card_would_tell_it():
    """A told robot reaches the model only as a card: a harness that reads none (mapgpt; mip_nav's robot_words=small_robot) refuses
    --told-robot other than the body (TOLD-ROBOT-UNREAD), and a told robot without a card is refused in make_spec (ROBOT-NO-CARD),
    never mid-run."""
    with pytest.raises(episode.Refused, match="TOLD-ROBOT-UNREAD: --told-robot go2 tells mapgpt's model nothing"):
        spec(told_robot="go2")
    with pytest.raises(episode.Refused, match="TOLD-ROBOT-UNREAD"):
        spec("mip_nav", told_robot="go2", options={"robot_words": "small_robot"})
    assert spec(told_robot="capsule").told_robot == "capsule"            # the body itself: the default row
    with pytest.raises(episode.Refused, match="ROBOT-NO-CARD: robot 'capsule' has no card to tell"):
        spec("mip_nav", execution_rung="E3", told_robot="capsule")
    assert spec("mip_nav").told_robot is None                             # a capsule body: told none


def test_a_card_only_robot_can_be_told_but_never_executes():
    assert spec("mip_nav", told_robot="spot_navverse").told_robot == "spot_navverse"
    with pytest.raises(RobotRefused, match="ROBOT-NOT-EXECUTABLE: robot 'spot_navverse' is a card only"):
        robots.run_robots("point", "spot_navverse")


def test_a_world_rung_is_refused_on_a_backend_without_world_events_and_a_bad_file_in_the_ladders_words(
        world_file, tmp_path):
    with pytest.raises(episode.Refused, match=r"SIM-CAPABILITY: .*world rung W1"):
        spec(world=str(world_file))                                        # Isaac 5.1: no world events claimed
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({**W1, "rung": "X1"}))
    with pytest.raises(episode.Refused, match="is not W0, W1"):
        spec(sim="kinematic", world=str(bad))


def test_a_placement_run_records_the_axes_and_hands_the_server_its_rungs(built_inputs, tmp_path, world_file):
    """A CPU placement run with every axis declared: report.json records them and the row identity carries them; the
    server got --follower and --world, ran the rung and says so in its truth dump."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    s = episode.make_spec("mip_nav", EPISODE, m, purpose="diagnostic", mode="placement", run_name="p", sim="kinematic",
                          execution_rung="E2", told_robot="go2", world=str(world_file), executables={})
    status = episode.execute(s, m, inputs_root=built_inputs, log=lambda line: None)
    trial = m.experiments / "runs/mip_nav/p"
    report = json.loads((trial / "report.json").read_text())
    assert status == episode.EXIT_OK and report["status"] == "PLACEMENT_ONLY_OK", report.get("error")
    assert report["robots"] == {"told": "go2", "executed": "capsule"}
    assert report["execution"]["id"] == "E2" and report["execution"]["follower"] == "nav2_rpp"
    assert report["world"] == s.world
    assert (report["robot_card"]["id"], report["robot_card"]["told"], report["robot_card"]["body_card"]) == (
        "go2_harness", "go2", None)
    identity = report["row_identity"]
    assert (identity["robot_told"], identity["robot_executed"]) == ("go2", "capsule")
    assert identity["world_sha256"] == s.world["sha256"] != BASE_SHA256
    assert identity["robot_card_sha256"] == report["robot_card"]["sha256"]
    # fw-4: the navigator's seat (MIP's, by mip_nav's contract) and its client (handed none here: the CLI bundled in
    # MIP's Agent SDK, which mip_nav's contract names), planned before the method starts, in report.json and the row
    # identity
    from mapnav_agent.seats import identity as seat_identity
    bundled = designs.get("mip_nav").contract.get("seat_clients") or {}
    assert report["seats_planned"] == {"navigator": {"seat": "mip:cc", "backend": "claude", "client":
                                                     seat_identity.client_of("mip:cc", None, bundled)}}
    assert identity["seat"] == "navigator=mip:cc" == report["seat"]
    assert identity["seat_client_sha256"] == seat_identity.identity(report["seats_planned"])["seat_client_sha256"]
    ready = episode.prepare(s, m, built_inputs, log=lambda line: None)
    assert episode.planned_identity(s, ready, m) == identity             # what --rerun-of checks a re-run against
    args = report["sim"]["server_args"]
    assert args[args.index("--follower") + 1] == "nav2_rpp" and args[args.index("--world") + 1] == s.world["file"]
    truth = json.loads((trial / "evaluation" / "trace" / "episode_truth.json").read_text())
    assert truth["world_rung"]["rung"] == "W1" and truth["world_rung"]["sha256"] == s.world["sha256"]
    assert truth["loaded_identity"]["world_sha256"] == s.world["sha256"]
    # truth follows the world (fw-15): on the empty flat world the plan's answer is exact and reaches the dump
    planned = truth["world_rung"]
    assert planned["reachable"] is True and planned["base_geometry"] == world_truth.EXACT
    assert planned["ref_length_m"] == pytest.approx(planned["base_ref_length_m"])          # the crate is far away
    from mapnav_eval.score import unreachable_truth
    assert unreachable_truth(truth) == {"truth": "reachable", "source": "world_rung"}


def _rung_around(row, **extra):
    """A rung whose crate boxes the episode's reference goal point in (a 4 m square ring)."""
    gx, gy = world_truth.goal_point(row)
    walls = [(gx - 2, gx + 2, gy + 2, gy + 2.5), (gx - 2, gx + 2, gy - 2.5, gy - 2), (gx - 2.5, gx - 2, gy - 2.5, gy + 2.5),
             (gx + 2, gx + 2.5, gy - 2.5, gy + 2.5)]
    objects = [{"name": f"wall{i}", "initial": "present", "xmin": a, "xmax": b, "ymin": c, "ymax": d, "zmin": 0.0,
                "zmax": 1.0} for i, (a, b, c, d) in enumerate(walls)]
    return {"schema": "mapnav.world/1", "rung": "W1", "summary": "walls round the goal",
            "layers": [{"id": "ring", "kind": "boxes", "objects": objects}], "events": [], **extra}


def test_a_rung_that_cuts_the_goal_off_is_refused_before_the_run_unless_it_says_so(tmp_path):
    """The plan runs the rung's truth (``world_truth.plan``) before any run folder: WORLD-UNREACHABLE for a goal its
    objects wall in, and a rung that declares goal_may_be_unreachable plans reachable False (the dump's
    world_rung.reachable, which scores a declared "can't" correct_cant)."""
    from mapnav_runner import truth as truth_mod
    row = truth_mod.episode(EPISODE)
    walled = tmp_path / "walled.json"
    walled.write_text(json.dumps(_rung_around(row)))
    s = spec(sim="kinematic", world=str(walled))
    flat = episode.Sim.kinematic(episode.FLAT_WORLD)
    with pytest.raises(SimRefusal) as e:
        world_truth.plan(s, row, flat, 0.15)
    assert e.value.code == "WORLD-UNREACHABLE"
    walled.write_text(json.dumps(_rung_around(row, goal_may_be_unreachable=True)))
    planned = world_truth.plan(spec(sim="kinematic", world=str(walled)), row, flat, 0.15)
    assert planned["reachable"] is False and planned["ref_length_m"] is None
    from mapnav_eval.score import unreachable_truth
    assert unreachable_truth({"world_rung": planned})["truth"] == "unreachable"


def test_over_a_base_world_it_cannot_see_the_plan_knows_no_l_star_and_refuses_a_comparison(world_file, tmp_path):
    """Over a base world with geometry (a box world with a solid, or an area's stage) the rung's objects are planned
    alone: an open goal is unknown, not reachable; and a comparison run is refused WORLD_L_STAR_UNKNOWN."""
    from mapnav_runner import truth as truth_mod
    row = truth_mod.episode(EPISODE)
    boxes = tmp_path / "boxes.json"
    boxes.write_text(json.dumps({"solids": [{"name": "s", "xmin": 0, "xmax": 1, "ymin": 0, "ymax": 1, "zmin": 0,
                                             "zmax": 1}], "ground_z0": 0.0}))
    s = spec(sim="kinematic", world=str(world_file))
    planned = world_truth.plan(s, row, episode.Sim.kinematic(boxes), 0.15)
    assert planned["reachable"] is None and planned["ref_length_m"] is None
    assert planned["base_geometry"] == world_truth.OBJECTS_ONLY
    with pytest.raises(ValueError, match="WORLD_L_STAR_UNKNOWN: world rung W1"):
        world_truth.plan(dataclasses.replace(s, purpose="comparison"), row, None, 0.15)
    assert world_truth.plan(spec(), row, None, 0.15) is None                      # W0: nothing to plan



def test_a_card_free_run_records_no_card_and_its_identity_has_no_card_key():
    """mip_nav's robot_words=small_robot on the go2 body reads no card (``Design.reads_card``): report.json's axes hold no
    ``robot_card`` and the row identity no ``robot_card_sha256``, while the same body told its card holds both."""
    from mapnav_eval.score import run_identity
    design = designs.get("mip_nav")
    free = spec("mip_nav", body="go2", options={"robot_words": "small_robot"})
    record = episode.axes_record(free, design)
    assert record["robots"]["executed"] == "go2" and "robot_card" not in record
    assert "robot_card_sha256" not in run_identity({**record, "config": {"body": "go2"}})
    told = episode.axes_record(spec("mip_nav", body="go2"), design)        # the control: the card run keeps both
    assert told["robot_card"]["id"] == "go2_harness"
    assert run_identity({**told, "config": {"body": "go2"}})["robot_card_sha256"] == told["robot_card"]["sha256"]


def test_over_a_stage_whose_geometry_is_given_the_plan_knows_the_rungs_l_star(world_file, tmp_path):
    """P26: with the base stage's geometry product and the body's carrier config, the stage truth answers exactly: the
    rung's L* and reachability beside the base stage's, and a comparison run is no longer refused; the two come
    together or not at all, and a rung that walls the goal in is still refused."""
    from mapnav_eval.stage_truth import geometry as geometry_mod
    from mapnav_runner import truth as truth_mod
    row = truth_mod.episode(EPISODE)
    sx, sy = float(row["start"]["x"]), float(row["start"]["y"])
    gx, gy = world_truth.goal_point(row)
    region = (min(sx, gx) - 6, max(sx, gx) + 6, min(sy, gy) - 6, max(sy, gy) + 6)
    open_floor = geometry_mod.from_boxes([], region)            # an open floor at z 0 around the route
    stage = "ab" * 32                                            # the run's stage, as the product names it
    product = geometry_mod.GeometryProduct(open_floor.triangles, open_floor.owner, open_floor.owners,
                                           dict(open_floor.provenance, stage={"stage_sha256": stage}))
    carrier = {"radius_m": 0.15, "height_m": 0.45, "max_step_up_m": 0.35, "max_step_down_m": 0.345,
               "max_slope_deg": 50.0}
    row = {**row, "start": {**row["start"], "z": 0.0}}
    s = dataclasses.replace(spec(sim="kinematic", world=str(world_file)), purpose="comparison")   # the plan alone
    planned = world_truth.plan(s, row, None, 0.15, geometry=product, carrier=carrier, stage_sha256=stage)
    assert planned["base_geometry"] == world_truth.STAGE_GEOMETRY and planned["reachable"] is True
    line = math.hypot(gx - sx, gy - sy)
    assert line - 0.1 <= planned["base_ref_length_m"] <= 1.0275 * line + 0.1
    assert planned["geometry_sha256"] == product.digest
    path = product.save(tmp_path / "g.npz")
    assert world_truth.plan(s, row, None, 0.15, geometry=path, carrier=carrier, stage_sha256=stage)["ref_length_m"] == \
        planned["ref_length_m"]
    with pytest.raises(ValueError, match="together"):
        world_truth.plan(s, row, None, 0.15, geometry=product, carrier=carrier)
    with pytest.raises(ValueError, match="STAGE_MISMATCH"):                     # another stage's product
        world_truth.plan(s, row, None, 0.15, geometry=product, carrier=carrier, stage_sha256="cd" * 32)
    with pytest.raises(ValueError, match="STAGE_MISMATCH: .* made of stage None"):   # one made without identity
        world_truth.plan(s, row, None, 0.15, geometry=open_floor, carrier=carrier, stage_sha256=stage)
    walled = tmp_path / "walled.json"
    walled.write_text(json.dumps(_rung_around(row)))
    with pytest.raises(SimRefusal) as e:
        world_truth.plan(spec(sim="kinematic", world=str(walled)), row, None, 0.15, geometry=product, carrier=carrier,
                         stage_sha256=stage)
    assert e.value.code == "WORLD-UNREACHABLE"


@pytest.mark.parametrize("rung, stage_rung, scene", [("W8", "t44", "bim:bimtest@t44"),
                                                       ("W0", "W0", "bim:bimtest@W0+plates")])
def test_a_stage_world_needs_the_backend_s_world_stages_as_the_server_asks_and_no_world_events(tmp_path, rung,
                                                                                              stage_rung, scene):
    """A world that names a stage and no layer or event (a construction time; a plated W0, its own W0 stage under the
    number plates, 5.51) is loaded as the run's stage: the runner asks the backend for ``world_stages``, as the server
    does (isaac51 claims it, the CPU world does not), never ``world_events``."""
    doc = {"schema": "mapnav.world/1", "rung": rung, "summary": "a stage world", "layers": [], "events": [],
           "stage": {"scene": scene, "area": "bimtest", "ladder": "construction", "rung": stage_rung,
                     "root_sha256": "a" * 64, "stage_sha256": "b" * 64}}
    path = tmp_path / "w.json"
    path.write_text(json.dumps(doc))
    body, axes = episode.episode_axes("point", "diagnostic", "isaac51", world=str(path))
    assert axes["world"]["rung"] == rung and axes["world"]["sha256"] != BASE_SHA256
    with pytest.raises(SimRefusal, match="world_stages"):
        episode.episode_axes("point", "diagnostic", "kinematic", world=str(path))
