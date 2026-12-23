"""The collision-off follower test (``sim.followers.followtest``): path pieces, the error measures, that the
instrument sees the embodiment, and that runs through the server measure what in-process runs measure."""
import dataclasses
import json
import math
import sys

import numpy as np
import pytest

from mapnav_eval.sim import followers
from mapnav_eval.sim.followers import FollowerConfig, get, one_piece, register
from mapnav_eval.sim.followers.followtest import (EMBODIMENTS, PATHS, PERTURBED, ServerSetup, SocketRunner,
                                                  TestPath, follow_suite, follower_args, locomotion_probe,
                                                  measure, run_in_process, write_report)
from mapnav_eval.sim.followers.pieces import follow_pieces

NV = FollowerConfig(name="navverse_waypoint")
KW = dict(term_dist=0.05, arrive_dist=0.1, lookahead=0.5)


def pieces(pts):
    return follow_pieces((0.0, 0.0), np.asarray(pts, float), **KW)


def test_simple_paths_are_one_piece_and_revisits_are_split():
    for name in ("step_1m", "straight_20m", "left_L", "right_L", "zigzag", "arc_r3", "pose_final_yaw"):
        assert pieces(PATHS[name].waypoints) == [(0, len(PATHS[name].waypoints))], name
    assert pieces(PATHS["out_and_back"].waypoints) == [(0, 1), (1, 2)]
    assert pieces(PATHS["square_3m"].waypoints) == [(0, 3), (3, 4)]
    assert pieces([[4, 0], [4, 0.6], [0, 0.6]]) == [(0, 2), (2, 3)]                  # a 0.6 m hairpin
    dense = [[0.05 * k, 0.0] for k in range(1, 201)]                                   # A*-like dense line: kept
    assert pieces(dense) == [(0, 200)]
    half = [[3 * math.sin(math.radians(k)), 3 * (1 - math.cos(math.radians(k)))] for k in range(1, 181)]
    assert len(pieces(half)) == 1


def test_measure_reads_overshoot_and_cross_track_from_the_truth():
    class Odo:
        x, y = 1.2, 0.0
    traj = [{"x": 0.1 * k, "y": 0.0, "yaw_deg": 0.0} for k in range(0, 13)]            # walked 1.2 m on a 1 m move
    m = measure(TestPath("t", ((1.0, 0.0),)), traj, {"x": 1.2, "y": 0.0, "yaw_deg": 0.0},
                {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, Odo(), {"sim_time_s": 3.0, "ending": "done", "rescued": False})
    assert m["overshoot_m"] == pytest.approx(0.2) and m["final_error_m"] == pytest.approx(0.2)
    assert m["cross_track_max_m"] == pytest.approx(0.2)                                # past the segment's end
    # the start frame: a start at (10, 5) facing +90 deg, the robot went 1 m to its LEFT (world -x)
    m = measure(TestPath("t", ((0.0, 1.0),)), [{"x": 10.0, "y": 5.0, "yaw_deg": 90.0}],
                {"x": 9.0, "y": 5.0, "yaw_deg": 180.0}, {"x": 10.0, "y": 5.0, "yaw_deg": 90.0},
                type("O", (), {"x": 0.0, "y": 1.0})(), {"sim_time_s": 1.0, "ending": "done", "rescued": False})
    assert m["final_error_m"] == pytest.approx(0.0, abs=1e-9) and m["end_yaw_deg"] == pytest.approx(90.0)


def test_paths_that_return_to_the_start_are_actually_walked():
    for name in ("out_and_back", "square_3m"):
        m = run_in_process(EMBODIMENTS["kinematic"], NV, PATHS[name], noise=False, seed=0)
        assert m["ending"] == "done" and m["path_ratio"] > 0.9 and m["final_error_m"] < 0.1, (name, m)


@pytest.fixture
def navverse_whole_path():
    """The control: NavVerse's law with its whole path in one piece (the spec's ``pieces`` hook)."""
    spec = dataclasses.replace(get("navverse_waypoint"), name="test_navverse_one_piece", pieces=one_piece)
    register(spec)
    yield FollowerConfig(name=spec.name)
    followers._REGISTRY.pop(spec.name, None)


def test_without_the_pieces_navverse_stops_at_once_on_a_closed_path(navverse_whole_path):
    """NavVerse's law on the whole path reports "done" without moving (path ratio 0): the pieces are what walks it."""
    m = run_in_process(EMBODIMENTS["kinematic"], navverse_whole_path, PATHS["out_and_back"], noise=False, seed=0)
    assert m["ending"] == "done" and m["path_ratio"] < 0.05


@pytest.mark.parametrize("name", ["left_L", "square_3m", "zigzag"])
def test_the_go2_lookahead_follows_corners_navverse_default_cuts_them(name):
    """The registry's lookahead (0.1 m, tuned on the Go2) turns in place at the corner; NavVerse's own 0.5 m turns
    0.5 m early and walks the diagonal (0.33-0.34 m from the path here, 0.35 m on the Go2). The 0.5 m run is the
    control: it shows the measure sees the corner cut at all."""
    tuned = run_in_process(EMBODIMENTS["kinematic"], NV, PATHS[name], noise=False, seed=0)
    cut = run_in_process(EMBODIMENTS["kinematic"], FollowerConfig(name="navverse_waypoint",
                                                                  params={"lookahead_distance": 0.5}),
                         PATHS[name], noise=False, seed=0)
    assert tuned["ending"] == cut["ending"] == "done"
    assert tuned["cross_track_max_m"] <= 0.1 and cut["cross_track_max_m"] >= 0.25


def test_the_instrument_sees_the_embodiment():
    base = run_in_process(EMBODIMENTS["kinematic"], FollowerConfig(), PATHS["straight_20m"], noise=False, seed=0)
    pert = run_in_process(EMBODIMENTS["kinematic_perturbed"], FollowerConfig(), PATHS["straight_20m"], noise=False,
                          seed=0)
    assert pert["final_error_m"] > base["final_error_m"] + 0.5          # an open-loop drift the harness walk keeps
    carrier = run_in_process(EMBODIMENTS["point_carrier"], NV, PATHS["left_L"], noise=False, seed=0)
    kin = run_in_process(EMBODIMENTS["kinematic"], NV, PATHS["left_L"], noise=False, seed=0)
    assert carrier == kin       # on open flat ground the point carrier IS the kinematic body (same first-order lag)


def test_locomotion_probe_measures_the_commanded_response():
    kin = {r["command"]: r for r in locomotion_probe(EMBODIMENTS["kinematic"].build())}
    assert kin["forward_0.6"]["ratio"] == pytest.approx(1.0, abs=1e-3)
    assert kin["turn_right_1.0"]["ratio"] == pytest.approx(1.0, abs=1e-3)
    pert = {r["command"]: r for r in locomotion_probe(EMBODIMENTS["kinematic_perturbed"].build())}
    assert pert["forward_0.6"]["ratio"] == pytest.approx(1.0 + PERTURBED["speed_gain_err"], abs=1e-3)
    assert pert["forward_0.6"]["steady"]["left_m_s"] == pytest.approx(PERTURBED["lateral_drift"] * 0.6, abs=1e-3)


def test_embodiments_are_registry_bodies():
    from mapnav_eval.sim import bodies
    for e in EMBODIMENTS.values():
        assert e.backend in bodies.get(e.body).backend_names, e.name
    assert EMBODIMENTS["isaac_go2"].server_form and not EMBODIMENTS["isaac_go2"].in_process
    assert EMBODIMENTS["kinematic_perturbed"].in_process and not EMBODIMENTS["kinematic_perturbed"].server_form
    assert follower_args(FollowerConfig()) == []
    assert follower_args(FollowerConfig(name="nav2_rpp", params={"lookahead_dist": 0.5})) == [
        "--follower", "nav2_rpp", "--follower-params", '{"lookahead_dist": 0.5}']


@pytest.mark.parametrize("emb, noise", [("kinematic", True), ("point_carrier", False)])
def test_socket_runs_measure_as_in_process_runs(tmp_path, emb, noise):
    r = SocketRunner(EMBODIMENTS[emb], NV, noise=noise, setup=ServerSetup(python=sys.executable, work_dir=tmp_path))
    try:
        for name in ("step_1m", "out_and_back"):
            assert r.run(PATHS[name], seed=2) == run_in_process(EMBODIMENTS[emb], NV, PATHS[name], noise=noise,
                                                                 seed=2), name
    finally:
        assert r.close() == 0
    assert (tmp_path / f"{emb}-navverse_waypoint-noise_{'on' if noise else 'off'}" / "server.log").is_file()


def test_a_body_that_requires_no_noise_has_no_run_with_it_and_says_so():
    """The server would refuse it (owner decision O76), through the server and so in this process too."""
    logs = []
    suite = follow_suite(["point_carrier", "kinematic"], [NV], ["step_1m"], seeds=2, noise_modes=(False, True),
                         log=logs.append)
    assert [(c["embodiment"], c["noise"]) for c in suite["cells"]] == [("point_carrier", False), ("kinematic", False),
                                                                       ("kinematic", True)]
    assert [s["embodiment"] for s in suite["skipped"]] == ["point_carrier"] and "O76" in suite["skipped"][0]["why"]
    assert any(line.startswith("skip point_carrier, noise on:") for line in logs)
    only = follow_suite(["point_carrier"], [NV], ["step_1m"], noise_modes=(True,), log=logs.append)
    assert only["cells"] == [] and only["skipped"] == suite["skipped"]


def test_the_suite_and_its_report(tmp_path):
    logs = []
    out = tmp_path / "followtest" / "run1"
    rep = write_report(out, embodiments=["kinematic", "isaac_go2"], followers=[FollowerConfig(), NV],
                       paths=["step_1m", "left_L"], seeds=2, noise_modes=(False, True), log=logs.append)
    assert rep["skipped"] == [{"embodiment": "isaac_go2",
                               "why": "needs the simulator server (ServerSetup; ./mapnav followtest --socket)"}]
    assert len(rep["cells"]) == 2 * 2 * 2 and len(rep["rows"]) == 2 * 2 * (1 + 2)
    on = [c for c in rep["cells"] if c["noise"]]
    assert all(c["spread_over"] == "2 odometry-noise seeds" and c["n"] == 2 for c in on)
    assert all(c["endings"] == {"done": c["n"]} for c in rep["cells"])
    assert set(rep["locomotion"]) == {"kinematic"}
    assert json.loads((out / "followtest.json").read_text())["cells"] == json.loads(json.dumps(rep["cells"]))
    md = (out / "followtest.md").read_text()
    assert "## odometry noise off" in md and "| kinematic | navverse_waypoint | left_L |" in md
    with pytest.raises(FileExistsError, match="never overwritten"):     # a report is never overwritten
        write_report(out, embodiments=["kinematic"], followers=[NV], paths=["step_1m"], seeds=1,
                     noise_modes=(False,), log=logs.append)
    suite = follow_suite(["kinematic_perturbed"], [NV], ["step_1m"], noise_modes=(False,),
                         server=ServerSetup(python=sys.executable, work_dir=tmp_path / "srv"), log=logs.append)
    assert suite["skipped"][0]["why"].startswith("has no simulator-server form")
