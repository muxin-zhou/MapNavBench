"""The labelled oracle channels (``mapnav_eval.sim.oracle``): off unless the run config names them, each read
logged, and the eval-side sources (``score.EvalChannel.oracle_source``: positions through this repository's
``mapnav_eval.score.warp_model``, the nearest topology node by the scorer's rule, ONE true-pose read per ``pose()``). CPU only."""
import numpy as np
import pytest

from eval_support import AREA_RULE, CAPS, small_config
from mapnav_eval import score
from mapnav_eval.run_config import RunConfig
from mapnav_eval.score.warp import WARP_SOURCE, load_eval_warp, nodes_world_from_eval_warp, world_to_map_fn
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim.kinematic import KinematicBackend
from mapnav_eval.sim.oracle import (NEAREST_NODE_RULE, OracleChannel, OracleError, SimOracleSource, make_oracle,
                                    norm_heading)


class _Src:
    """An OracleSource (the protocol of ``sim.oracle``)."""
    def __init__(self):
        self.t = 0.0

    def start_pose_map(self):
        return {"fx": 0.25, "fy": 0.75, "heading_map_deg": 30.0}

    def heading_map_deg(self):
        return 60.0

    def time(self):
        return self.t

    def route_text(self):
        return "north along the river, second bridge, then east"


def test_oracle_channel_gate_and_log():
    assert make_oracle(RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4"), _Src()) is None
    with pytest.raises(OracleError):
        OracleChannel((), _Src())
    with pytest.raises(OracleError):
        OracleChannel(("telepathy",), _Src())
    src, log = _Src(), []
    o = make_oracle(RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_rd", setting="oracle-heading",
                              oracle_channels=("heading",)), src, log.append)
    assert o.heading() == 60.0
    src.t = 5.0
    assert o.heading() == 60.0
    with pytest.raises(OracleError):
        o.start_pose()
    with pytest.raises(OracleError):
        o.route()
    assert [r["channel"] for r in log] == ["heading", "heading"] and log[1]["t"] == 5.0
    r = make_oracle(RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_lg", setting="oracle-route",
                              oracle_channels=("route",)), _Src())
    assert r.route().startswith("north") and r.reads()[0]["channel"] == "route"
    k = make_oracle(RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4", setting="K",
                              oracle_channels=("start_pose",)),
                    _Src())
    assert k.start_pose() == {"fx": 0.25, "fy": 0.75, "heading_map_deg": 30.0}


def test_labelled_oracle_rows_name_their_channels(tmp_path):
    for ch in ("pose", "goal", "map", "heading", "route"):
        with pytest.raises(ValueError):                                # not in a K row
            RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm_rd", setting="K",
                      oracle_channels=("start_pose", ch))
    rc = RunConfig(area_rule_sha256=AREA_RULE, method="hm_rd", purpose="diagnostic", setting="oracle-pose",
                   oracle_channels=("pose", "goal", "map"))
    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path)
    sim.reset(Pose2D(10.0, 5.0, 30.0), seed=1)
    w2m = lambda x, y, yaw: {"fx": x / 100.0, "fy": 1.0 - y / 100.0, "heading_map_deg": 90.0 - yaw}
    log = []
    o = make_oracle(rc, SimOracleSource(sim, w2m, goal_map={"fx": 0.7, "fy": 0.2}, map_payload={"nodes": [1, 2]}),
                    log.append)
    pose = o.pose()
    assert pose["fx"] == pytest.approx(0.1) and pose["fy"] == pytest.approx(0.95)
    assert pose["heading_map_deg"] == pytest.approx(60.0)
    assert o.goal() == {"fx": 0.7, "fy": 0.2} and o.map() == {"nodes": [1, 2]}
    assert [r["channel"] for r in log] == ["pose", "goal", "map"] and "sha256" in log[2]["value"]
    with pytest.raises(OracleError):
        o.heading()
    assert norm_heading(-90.0) == 270.0 and norm_heading(360.0) == 0.0 and norm_heading(725.0) == 5.0
    sim.reset(Pose2D(0, 0, 180.0), seed=1)                           # heading would be -90: normalised to 270
    hk = make_oracle(RunConfig(area_rule_sha256=AREA_RULE, method="hm_rd", purpose="diagnostic",
                               setting="oracle-heading", oracle_channels=("heading",)), SimOracleSource(sim, w2m))
    assert hk.heading() == pytest.approx(270.0)


SIM_WARP = {"level": "L1", "map_size_px": [1000, 800], "world_frame": "isaac", "type": "similarity",
            "params": {"s": 0.1, "theta_deg": 0.0, "px0": [0.0, 0.0], "w0": [0.0, 80.0]},
            "inverse_params": {"s_inv": 10.0, "theta_deg": 0.0, "px0": [0.0, 0.0], "w0": [0.0, 80.0]},
            "matrix_px_to_world": [[0.1, 0.0, 0.0], [0.0, -0.1, 80.0], [0.0, 0.0, 1.0]],
            "matrix_world_to_px": [[10.0, 0.0, 0.0], [0.0, -10.0, 800.0], [0.0, 0.0, 1.0]]}
TOPO = {"nodes": [{"id": "a", "fx": 0.10, "fy": 0.90}, {"id": "b", "fx": 0.15, "fy": 0.90},
                  {"id": "c", "fx": 0.50, "fy": 0.50}]}


def test_oracle_pose_and_goal_sources_in_process(tmp_path):
    sim = BackendSim(KinematicBackend(), small_config(noise=False), runs_root=tmp_path)
    sim.reset(Pose2D(12.0, 7.0, 90.0), seed=1)
    src = score.EvalChannel(sim).oracle_source(warp=SIM_WARP, topology=TOPO, goal_map={"fx": 0.5, "fy": 0.5})
    assert src.info["warp_type"] == "similarity" and src.info["warp_module"] == WARP_SOURCE
    assert src.info["warp_module"]["path"].endswith("mapnav_eval/score/warp_model.py")
    rc = RunConfig(area_rule_sha256=AREA_RULE, method="hm4", purpose="diagnostic", setting="oracle-pose",
                   oracle_channels=("pose", "goal"))
    o = make_oracle(rc, src)
    p = o.pose()
    true = sim._eval_true_pose()
    affine = world_to_map_fn(lambda x, y: (10.0 * x, 800.0 - 10.0 * y), SIM_WARP["map_size_px"])  # the matrix
    want = affine(true["x"], true["y"], true["yaw_deg"])
    assert p["fx"] == pytest.approx(want["fx"]) and p["fy"] == pytest.approx(want["fy"])
    assert p["heading_map_deg"] == pytest.approx(want["heading_map_deg"], abs=1e-6)
    nodes = nodes_world_from_eval_warp(TOPO, load_eval_warp(SIM_WARP))
    assert nodes["a"] == pytest.approx([10.0, 8.0]) and nodes["b"] == pytest.approx([15.0, 8.0])
    brute = min(nodes, key=lambda k: np.hypot(nodes[k][0] - true["x"], nodes[k][1] - true["y"]))
    assert p["nearest_node"] == brute == "a" and p["nearest_node_rule"] == NEAREST_NODE_RULE
    assert o.goal() == {"fx": 0.5, "fy": 0.5} and [r["channel"] for r in o.reads()] == ["pose", "goal"]
    assert sum(r.get("op") == "oracle_read" for r in sim.run_log()) == 1        # ONE true-pose read per pose()
    k = make_oracle(RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4", setting="K",
                              oracle_channels=("start_pose",)),
                    score.EvalChannel(sim).oracle_source(warp=SIM_WARP, topology=TOPO))
    assert set(k.start_pose()) == {"fx", "fy", "heading_map_deg"}               # K: the pose only, no node
    with pytest.raises(OracleError):
        make_oracle(rc, score.EvalChannel(sim).oracle_source(warp=SIM_WARP)).goal()   # no goal given: refused


def test_a_method_reads_the_channel_through_the_relay(tmp_path):
    """A labelled oracle row's method in its own process: each read through the relay goes through the channel (logged,
    limited to the enabled channels); a refused read and an unknown read are refusals, never values; the relay's
    socket is its owner's only and gone after it. The scorer's goal distance rides on pose() when the source has it."""
    import os
    import stat
    from mapnav_eval.sim.client import OracleClient, OracleReadRefused
    from mapnav_eval.sim.oracle import OracleRelay
    rc = RunConfig(area_rule_sha256=AREA_RULE, method="oracle_route", purpose="diagnostic", setting="oracle-route",
                   oracle_channels=("pose", "map"))
    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path / "runs")
    sim.reset(Pose2D(10.0, 5.0, 30.0), seed=1)
    w2m = lambda x, y, yaw: {"fx": x / 100.0, "fy": 1.0 - y / 100.0, "heading_map_deg": 90.0 - yaw}
    goal = lambda x, y: float(np.hypot(x - 13.0, y - 9.0))
    source = SimOracleSource(sim, w2m, map_payload={"route": [[0.1, 0.95], [0.13, 0.91]]}).with_goal_distance(
        goal, "the test's goal rule")
    log = []
    sock = str(tmp_path / "oracle.sock")
    with OracleRelay(make_oracle(rc, source, log.append), sock):
        assert stat.S_IMODE(os.stat(sock).st_mode) == 0o600
        client = OracleClient(sock)
        pose = client.read("pose")
        assert pose["fx"] == pytest.approx(0.1) and pose["goal_distance_m"] == pytest.approx(5.0)
        assert pose["goal_rule"] == "the test's goal rule"
        assert client.read("map") == {"route": [[0.1, 0.95], [0.13, 0.91]]}
        for read, words in (("heading", "'heading' is not enabled"), ("truth", "unknown oracle read 'truth'")):
            with pytest.raises(OracleReadRefused, match=words):
                client.read(read)
        assert client.read("pose")["fy"] == pytest.approx(0.95)       # the connection serves on after a refusal
        client.close()
        with pytest.raises(OracleError, match="already exists"):
            OracleRelay(make_oracle(rc, source), sock).__enter__()
    assert not os.path.lexists(sock)
    assert [r["channel"] for r in log] == ["pose", "map", "pose"] and "goal_distance_m" in log[0]["value"]
    assert "goal_distance_m" not in SimOracleSource(sim, w2m).pose_map()            # only when given


def test_the_relay_answers_one_read_at_a_time_whatever_the_connections(tmp_path):
    """The relay serves each connection on a thread of its own, and a channel's source is not made for two threads
    at once (the simulator's client; a level's drawing, which keeps the last place it was asked). So the relay
    answers one read at a time: four connections reading together never overlap in the channel."""
    import threading
    import time
    from mapnav_eval.sim.client import OracleClient
    from mapnav_eval.sim.oracle import OracleRelay

    class Channel:
        inside = most = reads = 0

        def pose(self):
            Channel.inside += 1
            Channel.most = max(Channel.most, Channel.inside)
            time.sleep(0.02)
            Channel.inside -= 1
            Channel.reads += 1
            return {"fx": 0.5}

    got = []
    with OracleRelay(Channel(), str(tmp_path / "oracle.sock")) as relay:
        clients = [OracleClient(relay.socket_path) for _ in range(4)]
        threads = [threading.Thread(target=lambda c=c: got.extend(c.read("pose")["fx"] for _ in range(5)))
                   for c in clients]
        for t in threads:
            t.start()
        for t in threads:
            t.join(60)
        for c in clients:
            c.close()
    assert got == [0.5] * 20 and (Channel.reads, Channel.most) == (20, 1)


def test_with_goal_arrival_reports_scorer_verdict_and_side_across_a_wall(tmp_path):
    """ONE arrival function (``score.goal_arrival``) drives both the scorer and the oracle pose: behind a wall within
    the headline radius ``goal_arrived`` is False and ``goal_side`` is 'far'; on the own side within r it is True and
    'own'; outside r it is False and None. For a room goal (measured by walking, no walls) ``side`` is None."""
    from mapnav_eval.score import RoomZoneError, goal_arrival, walls as score_walls

    # Toy 5 cm wall grid: vertical wall at x in [5.00, 5.15], goal box at [5.3, 5.8] x [4.5, 5.5]
    cell = 0.05
    ni, nj = 60, 60       # x in [4.0, 7.0], y in [3.5, 6.5]
    cells = np.zeros((nj, ni), dtype=bool)
    cells[:, 20:23] = True   # x = 4.0 + [20..23)*0.05 = [5.00, 5.15]
    region = {"rule": score_walls.RULE, "radius_m": 1.0, "own_m": score_walls.OWN_M,
              "grid": {"x0": 4.0, "y0": 3.5, "cell_m": cell}, "box": [0, 0, ni, nj],
              "cells": score_walls.encode(cells), "source_sha256": "0" * 64}
    fp = [[5.3, 4.5], [5.8, 4.5], [5.8, 5.5], [5.3, 5.5], [5.3, 4.5]]
    row = {"goal": {"destination_id": "toy-1", "success_radius_m": 1.0,
                    "members": [{"id": "m1", "footprint": [fp], "front_nodes_world": {"n1": [4.6, 5.0]}}],
                    "walls": region}}

    arrival = goal_arrival(row)
    d_far, s_far, ok_far = arrival(4.6, 5.0)
    assert d_far == pytest.approx(0.7, abs=1e-6) and s_far == "far" and ok_far is False
    d_own, s_own, ok_own = arrival(6.3, 5.0)
    assert d_own == pytest.approx(0.5, abs=1e-6) and s_own == "own" and ok_own is True
    d_out, s_out, ok_out = arrival(3.9, 5.0)
    assert d_out == pytest.approx(1.4, abs=1e-6) and s_out is None and ok_out is False

    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path / "runs")
    w2m = lambda x, y, yaw: {"fx": x / 20.0, "fy": y / 20.0, "heading_map_deg": 90.0 - yaw}
    source = SimOracleSource(sim, w2m).with_goal_arrival(arrival, "scorer arrival")
    sim.reset(Pose2D(4.6, 5.0, 0.0), seed=1)
    p_far = source.pose_map()
    assert p_far["goal_arrived"] is False and p_far["goal_side"] == "far" and p_far["goal_distance_m"] == pytest.approx(0.7)
    sim.reset(Pose2D(6.3, 5.0, 0.0), seed=1)
    p_own = source.pose_map()
    assert p_own["goal_arrived"] is True and p_own["goal_side"] == "own" and p_own["goal_distance_m"] == pytest.approx(0.5)

    # Room goal: measured by walking on its RoomZone, never goal.walls; side is always None
    class StubZone:
        def distance(self, x, y, z=None):
            return 0.4 if x > 5.0 else (1.5 if x > 3.0 else float("inf"))

    room_row = {"goal": {"destination_id": "room-1", "goal_kind": "place", "success_radius_m": 1.0,
                         "outline": [fp], "floor_level_m": 0.0, "walls": region}}
    with pytest.raises(RoomZoneError):
        goal_arrival(room_row)
    ra = goal_arrival(room_row, StubZone())
    assert ra.walls is None
    assert ra(6.0, 5.0, 0.0) == (0.4, None, True)
    assert ra(4.0, 5.0, 0.0) == (1.5, None, False)
    assert ra(1.0, 5.0, 0.0) == (float("inf"), None, False)
