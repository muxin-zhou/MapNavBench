"""Followers over the socket: the simulator server on the CPU kinematic backend and on the point carrier's CPU backend.

The server always runs ``FollowerSim``. With the default follower it answers exactly as a plain ``BackendSim`` with
the same backend does; the follower calls work over the socket; a plug-in module (``--plugin``) can register a
follower; refusals are class C (``SimRefused``), each for its own reason, never a crash.
"""
import json
import sys
import textwrap
from pathlib import Path

import pytest

from mapnav_eval.run_config import RunConfig
from mapnav_eval.sim import BackendSim, FollowReport, OdomPose, Pose2D, SimConfig
from mapnav_eval.sim.bodies import BodyRequest, get as get_body
from mapnav_eval.sim.carrier.boxworld import BoxWorld, Solid
from mapnav_eval.sim.client import SimRefused
from mapnav_eval.sim.launch import launch_server

from eval_support import CAPS, area_frame_file
from mapnav_eval.testing import point_sim_config

SCRIPT = [("turn", {"delta_yaw_deg": 30.0}), ("walk", {"distance_m": 2.5}), ("turn_to", {"yaw_odo_deg": -45.0}),
          ("follow_segments", {"segments": [(10.0, 1.0), (-20.0, 0.5)]}), ("walk", {"distance_m": 9.0})]
WALL = (6.0, 7.0, -5.0, 5.0, 0.0, 2.0)


def _world(d, boxes):
    p = Path(d) / "kinematic_world.json"
    p.write_text(json.dumps({"boxes": [dict(zip(("xmin", "xmax", "ymin", "ymax", "zmin", "zmax"), b)) for b in boxes],
                             "step_height_m": 0.2}))
    return p


def _launch(tmp_path, name, *, boxes=(WALL,), extra=(), eval_dir=True):
    d = tmp_path / name
    d.mkdir(parents=True)
    args = ["--backend", "kinematic", "--kinematic-world", str(_world(d, boxes)), "--runs-root", str(d / "runs"),
            "--no-save-frames", *(["--eval-dir", str(d / "eval")] if eval_dir else []), *extra]
    return launch_server(args, python=sys.executable, log_path=str(d / "server.log"), ready_timeout_s=120)


def _log(tmp_path, name):
    return (tmp_path / name / "server.log").read_text()


def _plain(value):
    return json.loads(json.dumps(value))


def _play(client, script, seed=4):
    client.reset(Pose2D(0.0, 0.0, 0.0), seed=seed, run_id="socket_parity")
    out = []
    for name, args in script:
        r = getattr(client, name)(**args)
        out.append((name, [x.as_dict() for x in r] if isinstance(r, list) else r.as_dict()))
    return out


def full_run(tmp_path, name, client):
    """The evaluation side's full run record of the client's last reset: ``sim.public.FULL_RUN_FILE`` in the
    --eval-dir ``_launch`` gave the server ``name``."""
    from mapnav_eval.sim.public import FULL_RUN_FILE
    return json.loads((tmp_path / name / "eval" / client.run_id / FULL_RUN_FILE).read_text())


def _run_json(path):
    d = json.loads(Path(path).read_text())
    d.pop("wall_start", None)
    session = d.pop("session")
    return d, session


def test_default_follower_server_answers_as_a_plain_backend_sim(tmp_path):
    """The same calls, the same seed: a plain BackendSim in this process, and two servers (no follower argument, and
    ``--follower harness``) give identical replies, odometry, run logs, truth and run.json (but the session block)."""
    d = tmp_path / "in_process"
    d.mkdir()
    req = BodyRequest(backend="kinematic", sim_config=SimConfig(), kinematic_world=str(_world(d, (WALL,))))
    from mapnav_eval.sim import backends
    sim = BackendSim(get_body("go2").build(req), SimConfig(), runs_root=d / "runs", save_frames=False,
                     eval_dir=d / "eval", session_meta={"backend": backends.get("kinematic").record("go2")})
    results = {"in_process": {"replies": _play(sim, SCRIPT),                # odometry as the wire carries it:
                              "odom": [OdomPose.from_dict(o.as_dict()).as_dict() for o in sim.odometry_stream()],
                              "run_log": sim.run_log(), "truth": _plain(sim._eval_truth()),
                              "run_json": _run_json(Path(sim.run_dir) / "run.json")[0]}}
    sim.close()
    sessions = {}
    for tag, extra in (("server", ()), ("server_harness", ("--follower", "harness"))):
        h = _launch(tmp_path, tag, extra=extra)
        try:
            c = h.client()
            replies = _play(c, SCRIPT)
            run_json, sessions[tag] = _run_json(Path(c.run_dir) / "run.json")
            results[tag] = {"replies": replies, "odom": [o.as_dict() for o in c.odometry_stream()],
                            "run_log": c.run_log(), "truth": h._eval_call("eval_truth"), "run_json": run_json}
            info = c.info()
            assert info["follower"]["name"] == "harness" and info["follower"]["is_default"]
            assert info["body"]["name"] == "go2" and info["body"]["backend_name"] == "kinematic"
            assert "gpu" not in info and h.eval_info()["gpu"] == {"gpu": "not used (kinematic backend)"}
            c.close()
        finally:
            assert h.stop() == 0
    a = results["in_process"]
    for tag in ("server", "server_harness"):
        for key in ("replies", "odom", "run_log", "truth", "run_json"):
            assert a[key] == results[tag][key], (tag, key)
        assert "follower" not in sessions[tag] and sessions[tag]["body"]["name"] == "go2"
    assert a["replies"][-1][1]["ending"] == "blocked"


def test_follow_path_over_the_socket(tmp_path):
    h = _launch(tmp_path, "nv", boxes=(), extra=("--follower", "navverse_waypoint"))
    try:
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=2, run_id="nv")
        info = c.follower_info()
        assert info["name"] == "navverse_waypoint" and not info["is_default"]
        assert info["constants"]["max_vel"] == [0.6, 0.0, 1.0]
        rep = c.follow_path([[2.0, 0.0], [2.0, 2.0]], final_yaw_deg=90.0)
        assert isinstance(rep, FollowReport) and rep.ending == "done" and rep.waypoints_reached == 2
        assert c.info()["follower"]["name"] == "navverse_waypoint"
        rules = h._eval_call("eval_truth")["run_rules"]
        assert rules["follower"]["name"] == "navverse_waypoint"
        assert json.loads((Path(c.run_dir) / "run.json").read_text())["run_meta"]["follower"]["name"] == \
            "navverse_waypoint"
        c.close()
    finally:
        assert h.stop() == 0


def test_routed_primitives_over_the_socket(tmp_path):
    """route_primitives: the plain client's walk goes through the follower, with no change on the caller's side."""
    h = _launch(tmp_path, "routed", boxes=(), extra=("--follower", "navverse_waypoint", "--route-primitives"))
    try:
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=2, run_id="routed")
        w = c.walk(3.0)
        assert w.ending == "done" and abs(w.odom_distance_m - 3.0) <= 0.08
        assert [r for r in c.run_log() if r["op"] == "walk"][0]["follower"] == "navverse_waypoint"
        c.close()
    finally:
        assert h.stop() == 0


def _comparison_args(tmp_path):
    frame, rule = area_frame_file(tmp_path)
    rc = tmp_path / "rc.json"
    rc.write_text(json.dumps(RunConfig(**CAPS, method="x", area_rule_sha256=rule).to_dict()))
    return ["--run-config", str(rc), "--area-frame", frame]


@pytest.mark.parametrize("case,extra,why", [
    ("unknown", ["--follower", "no_such_follower"], "refused: follower: unknown follower 'no_such_follower'"),
    ("constant", ["--follower", "navverse_waypoint", "--follower-params", '{"nope": 1}'], "has no constants ['nope']"),
    ("value", ["--follower", "nav2_rpp", "--follower-params", '{"path_resolution_m": 2.0}'], "path_resolution_m"),
    ("json", ["--follower", "nav2_rpp", "--follower-params", "[1, 2]"], "must be a JSON object"),
    ("route_harness", ["--route-primitives"], "the harness follower IS the primitives"),
    ("plugin", ["--plugin", "no_such_plugin_module_anywhere"], "refused: --plugin plugin.import_failed: no_such_plugin_module_anywhere"),
])
def test_refusals_are_class_c(tmp_path, case, extra, why):
    with pytest.raises(SimRefused):
        _launch(tmp_path, case, extra=extra)
    assert why in _log(tmp_path, case)


def test_a_comparison_run_refuses_another_follower(tmp_path):
    """The comparison config is otherwise valid (the out-of-area rule, an eval-side folder): the default follower
    starts, another one is refused for being another lower layer."""
    h = _launch(tmp_path, "cmp_default", boxes=(), extra=_comparison_args(tmp_path))
    assert h.stop() == 0
    with pytest.raises(SimRefused):
        _launch(tmp_path, "cmp_nv", boxes=(), extra=["--follower", "navverse_waypoint", *_comparison_args(tmp_path)])
    assert "a comparison run uses the harness executor as its lower layer" in _log(tmp_path, "cmp_nv")


PLUGIN = textwrap.dedent('''
    """A test plug-in: registers the follower test_plugin_straight when imported."""
    import math
    from mapnav_eval.sim.followers import FollowerSpec, register


    class StraightTo:
        def __init__(self, constants, control_dt):
            self.speed, self.stop = constants["speed"], constants["stop_m"]
            self.arrived_at_goal, self.current_wp_idx, self.last_event = False, 0, None

        def update(self, base_xy, base_yaw, targets):
            dx, dy = targets[-1][0] - base_xy[0], targets[-1][1] - base_xy[1]
            if math.hypot(dx, dy) <= self.stop:
                self.arrived_at_goal, self.current_wp_idx, self.last_event = True, len(targets), "reached_goal"
                return 0.0, 0.0, 0.0
            err = math.atan2(dy, dx) - base_yaw
            err = math.atan2(math.sin(err), math.cos(err))
            return (self.speed if abs(err) < 0.5 else 0.0), 0.0, max(-1.0, min(1.0, 2.0 * err))


    register(FollowerSpec(name="test_plugin_straight", kind="path", description="straight to the last target",
                          defaults={"speed": 0.5, "stop_m": 0.05},
                          sources={"speed": "test", "stop_m": "test"}, origin="a test plug-in", build=StraightTo))
''')


def test_a_plugin_registers_a_follower(tmp_path, monkeypatch):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "straight_plugin.py").write_text(PLUGIN)
    monkeypatch.setenv("PYTHONPATH", str(plugins))
    h = _launch(tmp_path, "plugin", boxes=(), extra=("--plugin", "straight_plugin",
                                                     "--follower", "test_plugin_straight"))
    try:
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="plugin")
        rep = c.follow_path([[2.0, 1.0]])
        assert rep.ending == "done" and rep.follower == "test_plugin_straight"
        info = h.eval_info()                           # the plug-ins are the evaluation side's (sim.public)
        assert [p["module"] for p in info["plugins"]] == ["straight_plugin"] and len(info["plugins"][0]["sha256"]) == 64
        assert "straight_plugin" in info["follower"]["code"]["sha256"]
        assert "plugins" not in c.info() and "straight_plugin" in c.info()["follower"]["code"]["sha256"]
        session = json.loads((Path(c.run_dir) / "run.json").read_text())["session"]
        assert "plugins" not in session
        assert full_run(tmp_path, "plugin", c)["session"]["plugins"] == info["plugins"]
        c.close()
    finally:
        assert h.stop() == 0
    broken = plugins / "broken_plugin.py"
    broken.write_text(PLUGIN.replace('defaults={"speed": 0.5, "stop_m": 0.05}', 'defaults={"speed": 0.5, '
                                                                                '"stop_m": 0.05, "gain": 1.0}'))
    with pytest.raises(SimRefused):                    # its registration is refused (a constant without a source)
        _launch(tmp_path, "broken", boxes=(), extra=("--plugin", "broken_plugin"))
    assert "constants without a source: ['gain']" in _log(tmp_path, "broken")


def test_a_follower_installed_by_entry_point_runs_and_the_servers_run_json_records_its_distribution(tmp_path,
                                                                                                  monkeypatch):
    """The server's registries read the entry points on the server's own path (an Isaac server: the Isaac env), so
    run.json records that list (``session.plugin_groups``), which the runner's report.json cannot see."""
    from mapnav_eval.testing import fake_distribution
    site = tmp_path / "site"
    site.mkdir()
    (site / "ep_straight.py").write_text(PLUGIN.replace("register(FollowerSpec(", "FOLLOWER = (FollowerSpec(")
                                         .replace("test_plugin_straight", "test_ep_straight"))
    fake_distribution(site, "ep-straight", "2.5",
                      entry_points={"map2world.followers": {"test_ep_straight": "ep_straight:FOLLOWER"}})
    monkeypatch.setenv("PYTHONPATH", str(site))
    h = _launch(tmp_path, "ep", boxes=(), extra=("--follower", "test_ep_straight"))
    try:
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="ep")
        assert c.follow_path([[2.0, 1.0]]).follower == "test_ep_straight"
        assert "plugin_groups" not in json.loads((Path(c.run_dir) / "run.json").read_text())["session"]
        groups = full_run(tmp_path, "ep", c)["session"]["plugin_groups"]                  # the evaluation side's full record
        assert list(groups) == ["map2world.followers"]
        (entry,) = groups["map2world.followers"]
        assert (entry["name"], entry["distribution"], entry["version"]) == ("test_ep_straight", "ep-straight", "2.5")
        assert len(entry["sha256"]) == 64
        c.close()
    finally:
        assert h.stop() == 0


def test_a_server_without_installed_plugins_records_no_plugin_groups(tmp_path):
    h = _launch(tmp_path, "no_ep", boxes=())
    try:
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="no_ep")
        assert "plugin_groups" not in json.loads((Path(c.run_dir) / "run.json").read_text())["session"]
        assert "plugin_groups" not in full_run(tmp_path, "no_ep", c)["session"]
        c.close()
    finally:
        assert h.stop() == 0


# -- the point carrier ------------------------------------------------------------------------------------------------
def _carrier_args(d):
    p = Path(d) / "box_world.json"
    p.write_text(json.dumps(BoxWorld([Solid("wall", (5.0, 0.0, 0.5), (0.25, 3.0, 0.5))]).spec()))
    cfg = Path(d) / "cfg.json"
    cfg.write_text(json.dumps(point_sim_config()))
    return ["--body", "capsule", "--config", str(cfg), "--kinematic-world", str(p)]


def test_point_carrier_with_the_navverse_follower(tmp_path):
    d = tmp_path / "carrier_nv"
    d.mkdir()
    args = ["--backend", "kinematic", "--runs-root", str(d / "runs"), "--eval-dir", str(d / "eval"),
            "--no-save-frames", "--follower", "navverse_waypoint", *_carrier_args(d)]
    h = launch_server(args, python=sys.executable, log_path=str(d / "server.log"), ready_timeout_s=120)
    try:
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=3, run_id="carrier_nv")
        rep = c.follow_path([[2.0, 1.0], [3.0, 1.0]])
        assert rep.ending == "done"
        assert c.info()["backend"]["backend"] == "cpu_capsule"
        blocked = c.follow_path([[8.0, 1.0]])                      # the wall's near face is at x = 4.75 m
        assert blocked.ending in ("blocked", "stuck")
        c.close()
    finally:
        assert h.stop() == 0
