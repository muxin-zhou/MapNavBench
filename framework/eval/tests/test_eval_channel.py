"""``score.EvalChannel``: the evaluation side's access to a simulator's truth. ``truth()`` and the truth dump
(``dump_truth``, schema ``mapnav-truth-3``) carry what the scorer reads, the simulator's end reason included; the
scorer scores the dump as written. CPU only (kinematic backend)."""
import json

import pytest

from eval_support import small_config
from mapnav_eval import score
from mapnav_eval.episode_end import EpisodeEnded
from mapnav_eval.run_config import RunConfig
from mapnav_eval.score import EvalChannel
from mapnav_eval.score.channel import TRUTH_SCHEMA
from mapnav_eval.sim import BackendSim, Pose2D, SimConfig
from mapnav_eval.sim.kinematic import KinematicBackend

GOAL = {"destination_id": "D1", "footprint_polygon": [[20, 0], [22, 0], [22, 2], [20, 2]],
        "front_nodes_world": {"n1": [19.0, 1.0]}, "front_nodes_source": "gt_graph"}


def test_the_truth_dump_holds_what_the_scorer_reads(tmp_path):
    sim = BackendSim(KinematicBackend(fall_at_t=3.0), small_config(noise=False), runs_root=tmp_path / "runs")
    sim.reset(Pose2D(10.0, 5.0, 0.0), seed=2, run_id="t1")
    sim.walk(4.0)                                             # falls at t = 3 s, rescued
    sim.walk(1.0)
    ev = EvalChannel(sim)
    with pytest.raises(ValueError):                           # front nodes only from the GT graph
        ev.dump_truth(tmp_path / "bad", goal={**GOAL, "front_nodes_source": "parse"})
    with pytest.raises(ValueError, match="frozen"):           # the reference is the episode row's
        ev.dump_truth(tmp_path / "bad2", goal=GOAL, episode={"ref_length_m": 9.0}, ref_length_m=10.0)
    files = ev.dump_truth(tmp_path / "truth" / "t1", goal=GOAL, episode={"area": "area_C", "ref_length_m": 9.0,
                                                                         "ref_footprint_id": "D1",
                                                                         "ref_front_node": "n1"})
    rows = [json.loads(l) for l in open(files[0])]
    doc = json.loads(open(files[1]).read())
    assert doc["schema_version"] == TRUTH_SCHEMA == "mapnav-truth-3" and doc["run_id"] == "t1"
    for k in ("start_pose", "final_pose", "goal", "nodes_world", "ref_length_m", "ref_footprint_id", "ref_front_node",
              "path_length_m", "rescues", "sim_time_s", "trajectory_file", "d_footprint_final_m",
              "d_goal_node_final_m", "end_reason", "run_rules", "loaded_identity", "world"):
        assert k in doc, k
    assert (doc["ref_length_m"], doc["ref_footprint_id"], doc["ref_front_node"]) == (9.0, "D1", "n1")
    assert doc["end_reason"] is None and doc["world"]["backend"] == "kinematic"
    assert all({"t", "x", "y", "yaw_deg"} <= set(r) for r in rows)
    jumps = [i for i, r in enumerate(rows) if r.get("rescue")]
    assert len(jumps) == 1 and rows[jumps[0] - 1]["t"] == rows[jumps[0]]["t"]
    assert doc["rescues"][0]["t"] == rows[jumps[0]]["t"]
    seg = sum(((b["x"] - a["x"]) ** 2 + (b["y"] - a["y"]) ** 2) ** 0.5 for a, b in zip(rows[:-1], rows[1:])
              if not b.get("rescue"))
    assert doc["path_length_m"] == pytest.approx(seg, abs=0.05)
    assert doc["start_pose"]["x"] == pytest.approx(10.0, abs=1e-3)
    for k, row in (("start_pose", rows[0]), ("final_pose", rows[-1])):     # a room goal's resting level (fw-27 (4))
        assert (doc[k]["z"], doc[k]["base_h"]) == (row["z"], row["base_h"]) and row["base_h"] is not None
    rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="t1", seed=2)
    rec["outcome"]["declared_arrival"] = True
    out, P = score.score_episode(rec, files[1].parent, purpose="diagnostic")      # the scorer reads it as written
    o = out["outcome"]
    assert score.validate(out) == [] and P["nearest_member"]["id"] == "D1"
    assert (o["path_length_m"], o["d_footprint_m"], o["d_goal_node_m"], o["ref_length_m"]) == \
        (doc["path_length_m"], doc["d_footprint_final_m"], doc["d_goal_node_final_m"], 9.0)


def test_the_end_reason_reaches_the_truth_and_its_dump(tmp_path):
    rc = RunConfig(method="hm4", purpose="diagnostic", max_walk_m=3.0)
    sim = BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path / "runs", run_config=rc)
    ev = EvalChannel(sim)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="capped")
    assert ev.truth()["end_reason"] is None
    with pytest.raises(EpisodeEnded):
        sim.walk(5.0)
    assert ev.truth()["end_reason"] == sim.end_reason == "budget:walk_m"
    doc = json.loads(ev.dump_truth(tmp_path / "truth" / "capped")[1].read_text())
    assert doc["end_reason"] == "budget:walk_m" and doc["goal"] is None and doc["ref_length_m"] is None
    sim.reset(Pose2D(0, 0, 0), seed=2, run_id="next")                  # a new episode starts without one
    assert ev.truth()["end_reason"] is None

