"""O73's point carrier as the server's robot body (``--body capsule``; ``point`` before fw-26), on the CPU box world."""
import json
import math
import sys

import pytest

from mapnav_eval.score import EvalChannel
from mapnav_eval.sim import SimRefused, launch_server
from mapnav_eval.sim.carrier import LABEL
from mapnav_eval.sim.carrier.config import CONFIG_SCHEMA, DEFAULT_CONFIG, LOG_NAME, load_config
from mapnav_eval.testing import point_sim_config


def _args(tmp_path, *, world=True):
    w = tmp_path / "boxworld.json"
    w.write_text(json.dumps({"solids": [{"name": "wall", "center": [5.5, 0.0, 1.0], "half": [0.5, 3.0, 1.0]}],
                             "ground_z0": 0.0}))
    st = tmp_path / "starts.json"
    st.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(point_sim_config()))
    return ["--backend", "kinematic", "--body", "capsule", "--start-table", str(st), "--config", str(cfg),
            "--runs-root", str(tmp_path / "runs"), "--eval-dir", str(tmp_path / "eval")] + \
        (["--kinematic-world", str(w)] if world else [])


def _launch(tmp_path, args):
    return launch_server(args, python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"),
                         ready_timeout_s=60)


def test_default_config_is_a_carrier_config():
    raw = json.loads(DEFAULT_CONFIG.read_text())
    assert raw["schema"] == CONFIG_SCHEMA and raw["label"] == LABEL and "harness" not in raw
    loaded = load_config(DEFAULT_CONFIG)
    assert loaded["params"].sha256() == raw["params_sha256"]


def test_point_body_walks_and_is_blocked_by_a_wall(tmp_path):
    h = _launch(tmp_path, _args(tmp_path))
    try:
        c = h.client()
        c.reset("s0", seed=1, run_id="p1")
        info = h.eval_info()
        assert info["backend"]["backend"] == "cpu_capsule" == c.info()["backend"]["backend"]
        assert info["loaded_identity"]["locomotion"] == "idealized_carrier" and info["loaded_identity"]["label"] == LABEL
        assert c.walk(2.0).ending == "done"
        r = c.walk(10.0)                                        # the wall's near face is at x = 5 m
        assert r.ending == "blocked" and r.blocked_at_m is not None
        x_end = EvalChannel(h).truth()["trajectory"][-1]["x"]
        assert 3.0 < x_end < 5.0, x_end
        c.close()
    finally:
        assert h.stop(30) == 0
    first = json.loads((tmp_path / "eval" / LOG_NAME).read_text().splitlines()[0])
    assert first["op"] == "carrier_config" and first["path"] == str(DEFAULT_CONFIG)
    assert first["config_sha256"] == load_config(DEFAULT_CONFIG)["sha256"]


@pytest.mark.parametrize("yaw_deg, seed", [(0.0, 1), (30.0, 7)])
def test_the_point_walks_straight_on_its_heading_and_its_odometer_reads_the_true_walk(tmp_path, yaw_deg, seed):
    """Owner decision O76: no noise in the point's odometer, so a walk asked straight is straight whatever the seed. The
    trajectory is rounded to 0.1 mm; a walk runs out by its speed's 0.1 s lag (0.6 m/s) past the distance asked."""
    args = _args(tmp_path)
    args[args.index("--kinematic-world") + 1] = str(tmp_path / "open.json")
    (tmp_path / "open.json").write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    (tmp_path / "starts.json").write_text(json.dumps({"s0": {"x": 1.0, "y": -2.0, "yaw_deg": yaw_deg}}))
    h = _launch(tmp_path, args)
    try:
        c = h.client()
        c.reset("s0", seed=seed, run_id="straight")
        report = c.walk(20.0)
        truth = EvalChannel(h).truth()
        c.close()
    finally:
        assert h.stop(30) == 0
    assert truth["odom_noise"]["scale_err"] == 0.0 and truth["odom_noise"]["yaw_bias_deg_s"] == 0.0
    assert truth["odom_noise"]["params"]["enabled"] is False
    assert report.ending == "done" and report.net_turn_deg == 0.0
    cos, sin = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
    along = [(p["x"] - 1.0) * cos + (p["y"] + 2.0) * sin for p in truth["trajectory"]]
    across = [(p["y"] + 2.0) * cos - (p["x"] - 1.0) * sin for p in truth["trajectory"]]
    assert {p["yaw_deg"] for p in truth["trajectory"]} == {yaw_deg}     # no heading change, at any sample
    assert max(abs(a) for a in across) < 1e-4                           # no lateral offset
    assert 20.0 <= along[-1] < 20.07                                    # the distance asked, and the lag's run-out
    assert report.odom_distance_m == pytest.approx(along[-1], abs=1e-3)  # what the odometer says is the true walk


@pytest.mark.parametrize("case", ["config_without_body", "not_a_carrier_config", "cpu_without_world"])
def test_point_body_refusals(tmp_path, case):
    args = _args(tmp_path, world=case != "cpu_without_world")
    if case == "config_without_body":                       # the Go2 has no body config
        args = [a for a in args if a not in ("--body", "capsule")] + ["--body-config", str(DEFAULT_CONFIG)]
        expect = "body 'go2' takes no --body-config"
    elif case == "not_a_carrier_config":
        bad = tmp_path / "bad.json"
        bad.write_text(json.dumps({**json.loads(DEFAULT_CONFIG.read_text()), "schema": "hm3_carrier.config/1"}))
        args += ["--body-config", str(bad)]
        expect = f"not a {CONFIG_SCHEMA} file"
    else:
        expect = "the CPU carrier needs --kinematic-world"
    with pytest.raises(SimRefused):
        _launch(tmp_path, args)
    assert expect in (tmp_path / "srv.log").read_text()
