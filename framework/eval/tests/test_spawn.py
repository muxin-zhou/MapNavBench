"""The spawn height (the robot on the walkable TOP surface, not the lowest one) and the stance check, on a synthetic
stacked-surface stage (CPU, kinematic backend)."""
import json

import pytest

from eval_support import small_config
from mapnav_eval.episode_end import SpawnFailed
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim import spawn as sp
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld, Surface

P = sp.SpawnParams()


def stage():
    """Ground plane z = 0 everywhere, plus:
    - a plaza at x in [0, 20]: a single-sided paving plane at z = 0.5 over the terrain (the P01 case);
    - a terrace at x in [30, 40]: a solid block, top z = 3.0 (its underside is inside the block);
    - a tree at x in [50, 54]: a crown box z 2.5 - 6.0 over the ground;
    - a car at x in [60, 64]: a box z 0.3 - 1.5 standing on the road;
    - a step at x in [70, 72]: a solid block top z = 0.77 (the P01 terrace step);
    - a steep ramp at x in [80, 82]: a surface z = 1.0 with normal_z 0.5."""
    return KinematicWorld(
        boxes=[Box(30, 40, -10, 10, 0.0, 3.0), Box(50, 54, -2, 2, 2.5, 6.0), Box(60, 64, -1, 1, 0.3, 1.5),
               Box(70, 72, -10, 10, 0.0, 0.77)],
        surfaces=[Surface(0, 20, -10, 10, 0.5), Surface(80, 82, -1, 1, 1.0, normal_z=0.5)])


def plan_at(x, y, world=None, legal=None):
    be = KinematicBackend(world or stage())
    return sp.plan(be, x, y, sp.HeightMap(be, P, legal), P)


def test_stacked_surfaces_spawn_on_the_top_one():
    pl = plan_at(10.0, 0.0)
    assert pl["chosen_z"] == 0.5 and min(c["z"] for c in pl["candidates"]) == 0.0    # not the lowest (inside the plaza)
    terrain = next(c for c in pl["candidates"] if c["z"] == 0.0)
    assert not terrain["standable"] and "no room above" in terrain["rejected"][0]
    assert pl["level"] == 0.5 and pl["level_info"]["with_floor"] > 30


def test_terrace_tree_car_step_and_slope():
    assert plan_at(35.0, 0.0)["chosen_z"] == 3.0                                 # on the terrace, not under it
    tree = plan_at(52.0, 0.0)
    assert tree["chosen_z"] == 0.0                                               # under the crown, on the ground
    crown = next(c for c in tree["candidates"] if c["z"] == 6.0)
    assert any("overhang" in r for r in crown["rejected"])
    car = plan_at(62.0, 0.0)                                                     # under a car: nowhere to stand
    assert car["chosen_z"] is None and any("roof" in r for c in car["candidates"] for r in c["rejected"])
    assert plan_at(71.0, 0.0)["chosen_z"] == 0.77                                # a 0.77 m step stays walkable
    ramp = plan_at(81.0, 0.0)
    assert ramp["chosen_z"] == 0.0 and any("slope" in r for c in ramp["candidates"] for r in c["rejected"])


def test_the_legal_mask_sets_the_level():
    w = KinematicWorld(boxes=[Box(-50, 50, 3, 50, 0.0, 4.0)])                  # a 4 m building north of y = 3
    no_mask = plan_at(0.0, 2.5, w)
    with_mask = plan_at(0.0, 2.5, w, legal=lambda x, y: y < 3)
    assert with_mask["level"] == 0.0 and with_mask["chosen_z"] == 0.0 and with_mask["level_info"]["legal_cells"] < \
        no_mask["level_info"]["legal_cells"]


def _sim(tmp_path, world=None, starts=None):
    return BackendSim(KinematicBackend(world or stage()), small_config(), runs_root=tmp_path / "runs",
                      start_table=starts, eval_dir=tmp_path / "eval")


def test_backend_sim_spawns_verifies_and_keeps_coordinates_on_the_eval_side(tmp_path):
    sim = _sim(tmp_path)
    sim.reset(Pose2D(10.0, 0.0, 0.0), seed=1, run_id="ok")
    st = sim.backend.true_state()
    assert st.z == pytest.approx(0.5 + 0.31)
    tr = sim._eval_truth()["spawn"]
    assert tr["z_ground"] == 0.5 and tr["ok"] and len(tr["plan"]["candidates"]) == 2 and tr["verification"]["room_m"] is None
    run = json.loads((tmp_path / "runs" / "ok" / "run.json").read_text())["spawn"]
    assert run["ok"] is True and "verification" not in run and "n_candidates" not in run   # no stance measurement
    full = json.loads((tmp_path / "eval" / "ok" / "run_full.json").read_text())["spawn"]   # the evaluation side's
    assert full["verification"]["ok"] and full["n_candidates"] == 2
    blob = (tmp_path / "runs" / "ok" / "run.json").read_text() + (tmp_path / "runs" / "ok" / "sim_log.jsonl").read_text()
    assert '"z_ground"' not in blob and '"candidates"' not in blob               # no height, no coordinate


def test_no_standable_surface_fails_loudly(tmp_path):
    sim = _sim(tmp_path)
    with pytest.raises(SpawnFailed) as ei:
        sim.reset(Pose2D(62.0, 0.0, 0.0), seed=1, run_id="car")
    assert ei.value.failure_class == "D" and ei.value.info["failure_class"] == "D"
    assert "plan" not in ei.value.info and "62.0" not in json.dumps(ei.value.info)    # no coordinate leaves
    assert (tmp_path / "runs" / "car" / "spawn_failed.json").exists()
    with pytest.raises(RuntimeError):
        sim.walk(1.0)                                                            # the episode never started


def test_the_eval_side_reads_the_spawn_truth_after_a_failed_spawn(tmp_path):
    sim = _sim(tmp_path)
    with pytest.raises(SpawnFailed):
        sim.reset(Pose2D(62.0, 0.0, 0.0), seed=1, run_id="car")
    tr = sim._eval_truth()
    assert tr["spawn"]["ok"] is False and tr["spawn"]["plan"]["chosen_z"] is None and tr["end_reason"] is None


def test_a_wrong_explicit_height_fails_the_stance_check(tmp_path):
    sim = _sim(tmp_path)
    with pytest.raises(SpawnFailed) as ei:                                       # z of the terrain UNDER the paving
        sim.reset(Pose2D(10.0, 0.0, 0.0, z=0.0), seed=1, run_id="low")
    v = ei.value.info["verification"]
    assert v["ok"] is False and v["overlap_ok"] is False and v["room_m"] == 0.5
    sim.reset(Pose2D(10.0, 0.0, 0.0, z=0.5), seed=1, run_id="given")             # a right explicit height passes
    assert sim._eval_truth()["spawn"]["z_given"] and sim._eval_truth()["spawn"]["ok"]


def test_spawn_failed_crosses_the_socket(tmp_path):
    import sys
    from test_rpc import _world
    from mapnav_eval.sim import launch_server
    args = _world(tmp_path)
    w = tmp_path / "world2.json"
    w.write_text(json.dumps({"boxes": [{"xmin": 60, "xmax": 64, "ymin": -1, "ymax": 1, "zmin": 0.3, "zmax": 1.5}],
                             "surfaces": [{"xmin": -5, "xmax": 5, "ymin": -5, "ymax": 5, "z": 0.5}]}))
    args[args.index("--kinematic-world") + 1] = str(w)
    st = tmp_path / "starts2.json"
    st.write_text(json.dumps({"plaza": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, "car": {"x": 62.0, "y": 0.0, "yaw_deg": 0.0}}))
    args[args.index("--start-table") + 1] = str(st)
    h = launch_server(args, python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    try:
        c = h.client()
        c.reset("plaza", seed=1, run_id="p")
        from mapnav_eval.score import EvalChannel
        assert EvalChannel(h).truth()["spawn"]["z_ground"] == 0.5
        with pytest.raises(SpawnFailed) as ei:
            c.reset("car", seed=1, run_id="c")
        assert ei.value.failure_class == "D" and "plan" not in ei.value.info
        from mapnav_eval.sim.public import SPAWN_FAILED_MSG       # a tokenless reset gets the public failure only
        assert ei.value.msg == SPAWN_FAILED_MSG and set(ei.value.info) == {"failure_class", "spawn"}
        assert "n_candidates" not in json.dumps(ei.value.info)
        full = EvalChannel(h).spawn_failure(ei.value)                # the evaluation side's: the truth's own
        assert full.msg.startswith("no standable surface") and full.info["n_candidates"] == 2
        c.close()
    finally:
        h.stop(30)


def test_a_spawn_ground_folder_without_its_classes_raster_is_refused_before_the_backend(tmp_path):
    """A GT directory without its classes raster (a MapLadder area's truth holds its graph only, D8) is refused as the
    spawn ground's mask before the backend starts, not read by the height map once it has (an Isaac server then
    crashed at its exit)."""
    import sys
    from test_rpc import _world
    from mapnav_eval.score import has_gt_raster
    from mapnav_eval.sim import launch_server
    from mapnav_eval.sim.client import SimRefused
    graph_only = tmp_path / "graph_only"
    graph_only.mkdir()
    (graph_only / "gt_graph.json").write_text(json.dumps({"world_frame": "isaac", "nodes": [], "edges": []}))
    assert not has_gt_raster(graph_only) and not has_gt_raster(tmp_path / "absent")
    with pytest.raises(SimRefused):
        launch_server(_world(tmp_path) + ["--spawn-gt-dir", str(graph_only)], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    log = (tmp_path / "srv.log").read_text()
    assert "has no classes raster" in log and "MAPNAV_SIM" not in log          # before the backend was built
    (graph_only / "walkable_classes.png").write_bytes(b"")
    (graph_only / "gt_graph.json").write_text(json.dumps({"raster": {"x0": 0.0, "y0": 0.0, "metres_per_pixel": 0.1}}))
    assert has_gt_raster(graph_only)
