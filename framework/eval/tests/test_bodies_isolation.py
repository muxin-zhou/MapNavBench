"""The isolation point robot (``--body isolation_point``, ``sim/carrier/isolation.py``) on CPU box worlds, its config,
and the server refusals, against the point carrier as the control: the point carrier stops at a wall and at the edge of
a deep ledge; the isolation robot walks through the wall, steps down the ledge and crosses a hole at its height."""
from __future__ import annotations

import copy
import json
import sys

import pytest

from mapnav_eval.score import EvalChannel
from mapnav_eval.sim import SimConfig
from mapnav_eval.sim.carrier.boxworld import BoxWorld, Hole, Solid
from mapnav_eval.sim.carrier.carrier import CarrierParams
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG as POINT_CONFIG
from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
from mapnav_eval.sim.carrier.isolation import (CONFIG_SCHEMA, DEFAULT_CONFIG, LABEL, LOG_NAME, CpuIsolationBackend,
                                               GhostCarrier, load_config)
from mapnav_eval.sim.client import SimRefused
from mapnav_eval.sim.launch import launch_server

POINT = json.loads(POINT_CONFIG.read_text())
ISOLATION = json.loads(DEFAULT_CONFIG.read_text())
SIM_CONFIG = DEFAULT_CONFIG.parent / "carrier-simconfig.json"          # the isolation body's simulator config (--config)
POINT_SIM_CONFIG = POINT_CONFIG.parent / "point-simconfig.json"        # the point's, its odometer without noise (O76)
WALL = Solid("wall", (1.0, 0.0, 1.0), (0.05, 3.0, 1.0))                 # 10 cm thick, 2 m high, across the way
PLATFORM = Solid("platform", (0.0, 0.0, 0.75), (1.0, 3.0, 0.75))        # top at 1.5 m, edge at x = 1.0


def _params(config):
    return CarrierParams.from_dict(config["params"])


def _drive(backend, vx, seconds, x=0.0, y=0.0, z_ground=None):
    backend.reset(x, y, 0.0, z_ground)
    backend.set_command(vx, 0.0, 0.0)
    for _ in range(int(round(seconds / backend.control_dt))):
        backend.step()
    return backend.carrier.pose


class OneRayOnly:
    """A world that answers only a downward ray."""

    def __init__(self, inner):
        self.ray_down = inner.ray_down


def test_the_ghost_asks_the_scene_only_for_its_ground_ray():
    ghost = GhostCarrier(_params(ISOLATION), OneRayOnly(BoxWorld([WALL], holes=[Hole("pit", 4.0, 5.0, -1.0, 1.0)])))
    ghost.place(0.0, 0.0, 0.0, 0.0)
    for _ in range(500):
        rec = ghost.step(0.6, 0.0, 0.0, 0.02)
        assert rec["moved"] and not rec["reason"]
    assert ghost.pose.x > 5.0 and ghost.stats["ground_held"] > 0     # through the wall, over the pit at its height
    assert ghost.pose.h == pytest.approx(0.0)


def test_isolation_robot_passes_a_wall_that_stops_the_point_carrier():
    world = BoxWorld([WALL])
    control = _drive(CpuCarrierBackend(world, _params(POINT)), 0.5, 6.0)
    ghost = CpuIsolationBackend(world, _params(ISOLATION))
    passed = _drive(ghost, 0.5, 6.0)
    assert control.x < WALL.center[0] - WALL.half[0]                 # blocked before the wall
    assert passed.x > 2.5 and passed.h == pytest.approx(0.0)          # through it, still on the ground
    assert not any(ghost.carrier.stats["refused"].values()) and ghost.carrier.stats["ground_held"] == 0


def test_isolation_robot_follows_the_ground_down_a_ledge_that_stops_the_point_carrier():
    world = BoxWorld([PLATFORM])
    control = _drive(CpuCarrierBackend(world, _params(POINT)), 0.5, 6.0, z_ground=1.5)
    ghost = _drive(CpuIsolationBackend(world, _params(ISOLATION)), 0.5, 6.0, z_ground=1.5)
    assert control.x <= 1.0 and control.h == pytest.approx(1.5, abs=1e-6)  # refused at the edge: too deep
    assert ghost.x > 2.5 and ghost.h == pytest.approx(0.0, abs=1e-6)  # walked off and down to the ground


def test_isolation_robot_holds_its_height_over_a_hole():
    world = BoxWorld(holes=[Hole("pit", 1.0, 2.0, -3.0, 3.0)])
    ghost = CpuIsolationBackend(world, _params(ISOLATION))
    pose = _drive(ghost, 0.5, 6.0)
    assert pose.x > 2.5 and pose.h == pytest.approx(0.0) and ghost.carrier.stats["ground_held"] > 0


def test_isolation_backend_describes_itself_as_isolation():
    backend = CpuIsolationBackend(BoxWorld(), _params(ISOLATION))
    assert backend.describe()["backend"] == "cpu_isolation_point"
    assert backend.describe()["locomotion"]["label"] == LABEL and "not a robot result" in LABEL
    assert backend.loaded_identity()["label"] == LABEL and backend.loaded_identity()["locomotion"] == "isolation_point"


def test_isolation_config_is_the_point_carrier_with_its_own_ray_window():
    """Its numbers differ from the point carrier's in its ray's window only (``source``, the derivation text, differs
    too); it has a params_sha256 of its own, which the loader checks."""
    assert load_config()["params"].sha256() == ISOLATION["params_sha256"] != POINT["params_sha256"]
    changed = {k for k in POINT["params"] if POINT["params"][k] != ISOLATION["params"][k]}
    window = {"max_step_up_m": 0.2394853483565405, "max_step_down_m": 3.0}
    assert changed == {*window, "source"} and {k: ISOLATION["params"][k] for k in window} == window
    assert POINT["params_sha256"] in ISOLATION["params"]["source"]
    assert ISOLATION["provenance"]["changed"] == window and "harness" not in ISOLATION
    assert ISOLATION["schema"] == CONFIG_SCHEMA and ISOLATION["label"] == LABEL


@pytest.mark.parametrize("change, words", [
    (lambda d: d.update(schema="mapnav_harness.carrier/1"), "not a"),
    (lambda d: d.update(label="something else"), "label"),
    (lambda d: d["params"].update(height_m=0.5), "params_sha256"),
    (lambda d: d["params"].update(no_such_parameter=1.0), "unknown carrier parameters"),
])
def test_load_config_refusals(tmp_path, change, words):
    data = copy.deepcopy(ISOLATION)
    change(data)
    path = tmp_path / "cfg.json"
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match=words):
        load_config(path)


def test_the_isolation_log_names_its_config_and_label(tmp_path):
    from mapnav_eval.sim.carrier.isolation import log_config
    config = load_config()
    log_config(config, str(tmp_path / "log" / LOG_NAME))
    assert json.loads((tmp_path / "log" / LOG_NAME).read_text()) == {
        "op": "isolation_config", "config_sha256": config["sha256"], "path": config["path"],
        "params_sha256": config["params"].sha256(), "label": LABEL}


def test_point_carrier_config_is_not_an_isolation_config():
    with pytest.raises(ValueError, match="not a"):
        load_config(POINT_CONFIG)


def test_the_carrier_sim_config_changes_the_safety_stop_only():
    off = SimConfig.from_dict(json.loads(SIM_CONFIG.read_text()))
    default = SimConfig()
    assert off.executor.safety_enabled is False and default.executor.safety_enabled is True
    assert off.rig.sha256 == default.rig.sha256                                                  # nothing else changes
    assert off.executor == type(default.executor)(**{**default.executor.__dict__, "safety_enabled": False})
    assert (off.odom_noise, off.odom_log_hz, off.truth_log_hz) == (default.odom_noise, default.odom_log_hz,
                                                                   default.truth_log_hz)


def _serve(tmp_path, body_args, world):
    tmp_path.mkdir(parents=True, exist_ok=True)
    world_path, start_path = tmp_path / "world.json", tmp_path / "start.json"
    world_path.write_text(json.dumps(world.spec()))
    start_path.write_text(json.dumps({"initial": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    handle = launch_server(["--backend", "kinematic", "--kinematic-world", str(world_path), "--start-table",
                            str(start_path), "--runs-root", str(tmp_path / "runs"), "--eval-dir", str(tmp_path / "eval"),
                            *body_args], python=sys.executable, log_path=str(tmp_path / "server.log"),
                           ready_timeout_s=120)
    try:
        client = handle.client()
        client.reset("initial", seed=0, run_id="isolation-test")
        report = client.walk(3.0)
        pose = EvalChannel(handle).true_pose()
        info = client.info()
        run_json = json.loads((tmp_path / "runs" / "isolation-test" / "run.json").read_text())
    finally:
        handle.stop()
    return report, pose, info, run_json


def test_server_walks_through_a_wall_while_the_point_carrier_server_cannot(tmp_path):
    world = BoxWorld([WALL])
    report, pose, info, run_json = _serve(tmp_path / "iso", ["--body", "isolation_point", "--config", str(SIM_CONFIG)],
                                          world)
    assert report.ending == "done" and pose["x"] > 2.5, (report, pose)
    assert info["backend"]["backend"] == "cpu_isolation_point" and info["backend"]["locomotion"]["label"] == LABEL
    body = run_json["session"]["body"]
    assert body["label"] == LABEL and body["sim_config_requires"] == {"executor.safety_enabled": False}
    assert body["config"]["params_sha256"] == ISOLATION["params_sha256"]
    assert run_json["backend"]["locomotion"]["label"] == LABEL                 # the label is in run.json twice
    first = json.loads((tmp_path / "iso" / "eval" / LOG_NAME).read_text().splitlines()[0])
    assert first["op"] == "isolation_config" and first["label"] == LABEL      # and in the eval-side log
    control, control_pose, info, _ = _serve(tmp_path / "ctl", ["--body", "capsule", "--config", str(POINT_SIM_CONFIG)],
                                            world)
    assert control.ending != "done" and control_pose["x"] < WALL.center[0], (control, control_pose)
    assert info["backend"]["backend"] == "cpu_capsule"


def test_server_refuses_the_isolation_robot_with_the_safety_stop_on(tmp_path):
    with pytest.raises(SimRefused):
        _serve(tmp_path, ["--body", "isolation_point"], BoxWorld())
    assert "it needs executor.safety_enabled = False in the simulator configuration" in \
        (tmp_path / "server.log").read_text()


def test_server_refuses_a_point_config_for_the_isolation_robot(tmp_path):
    with pytest.raises(SimRefused):
        _serve(tmp_path, ["--body", "isolation_point", "--config", str(SIM_CONFIG), "--body-config",
                          str(POINT_CONFIG)], BoxWorld())
    assert f"not a {CONFIG_SCHEMA} file" in (tmp_path / "server.log").read_text()
