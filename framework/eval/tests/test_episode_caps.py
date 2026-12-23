"""The per-episode caps the SIMULATOR enforces, from the run config (``RunConfig.max_walk_m`` / ``max_sim_time_s``):
the true path (owner decision O68) and simulated time since the reset. Reaching one ends the episode with end reason
"budget:walk_m" / "budget:sim_time", a scored outcome (no failure class); the run rules carry the caps, the rule of
the walk cap and what it counts (pairing compares them) and nothing else of a run's provenance; the method-visible
run.json withholds the walk cap. CPU only (kinematic backend, CPU point and server)."""
import json
import math
import sys

import pytest

from mapnav_eval.episode_end import EpisodeEnded, failure_class_of
from mapnav_eval.run_config import EPISODE_CAP_NAMES, WALK_CAP_COUNTS, WALK_CAP_RULE, WITHHELD, RunConfig, walk_cap_m
from mapnav_eval.score import EvalChannel
from mapnav_eval.sim import BackendSim, EpisodeServers, Pose2D, SimConfig
from mapnav_eval.sim.carrier.boxworld import BoxWorld
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
from mapnav_eval.sim.kinematic import KinematicBackend
from mapnav_eval.sim.odometry import NoisyOdometry
from mapnav_eval.sim.params import OdometryNoise

RUN_RULES = {"sim_config_sha256", "executor_sha256", "odom_noise_sha256", "camera_sha256", "area_rule_sha256",
             "out_of_area_margin_m", "episode_caps", "walk_cap_rule", "walk_cap_counts"}


def caps(**given) -> dict:
    """The run rules' episode caps: the given ones, the others off (the simulator's two and the benchmark caps)."""
    return {**dict.fromkeys(EPISODE_CAP_NAMES), **given}


def _capped(tmp_path, **caps):
    return BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path / "runs",
                      run_config=RunConfig(method="hm4", purpose="diagnostic", **caps))


def test_the_walk_cap_ends_the_episode_as_a_scored_outcome(tmp_path):
    sim = _capped(tmp_path, max_walk_m=5.0)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="cap1")
    assert sim.walk(4.0).ending == "done"
    with pytest.raises(EpisodeEnded) as ei:
        sim.walk(4.0)
    assert ei.value.end_reason == "budget:walk_m" and set(ei.value.info) == {"t", "rescues"}
    assert failure_class_of(ei.value) == (None, None)
    tr = EvalChannel(sim).truth()
    ev = [e for e in tr["events"] if e["event"] == "episode_cap"][0]
    assert ev["which"] == "walk_m" and 5.0 <= ev["value"] < 5.1 and ev["cap"] == 5.0
    assert tr["run_rules"]["episode_caps"] == caps(max_walk_m=5.0)
    assert tr["end_reason"] == "budget:walk_m"
    with pytest.raises(EpisodeEnded):
        sim.turn(10.0)
    assert any(r.get("op") == "episode_end" and r["end_reason"] == "budget:walk_m" for r in sim.run_log())


def test_the_sim_time_cap_and_caps_off_by_default(tmp_path):
    sim = _capped(tmp_path, max_sim_time_s=4.0)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="cap2")
    with pytest.raises(EpisodeEnded) as ei:
        for _ in range(20):
            sim.turn(90.0)
    assert ei.value.end_reason == "budget:sim_time" and EvalChannel(sim).truth()["end_reason"] == "budget:sim_time"
    ev = [e for e in sim._eval_truth()["events"] if e["event"] == "episode_cap"][0]
    assert ev["which"] == "sim_time" and ev["cap"] == 4.0 and 4.0 <= ev["value"] < 4.5
    for rc in (None, RunConfig(method="hm4", purpose="diagnostic")):         # no run config, or no cap in it
        free = BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path / "runs2", run_config=rc)
        free.reset(Pose2D(0, 0, 0), seed=1, run_id="nocap")
        free.walk(30.0)
        assert free.end_reason is None and free._eval_truth()["run_rules"]["episode_caps"] == \
            caps()


def test_the_run_rules_hold_the_caps_and_nothing_of_a_campaign(tmp_path):
    sim = _capped(tmp_path, max_walk_m=50.0, max_sim_time_s=600.0)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="rules")
    rr = sim._eval_truth()["run_rules"]
    assert set(rr) == RUN_RULES and rr["episode_caps"] == caps(max_walk_m=50.0, max_sim_time_s=600.0)
    assert (rr["area_rule_sha256"], rr["out_of_area_margin_m"]) == (None, None)       # no area frame given
    assert rr["walk_cap_rule"] is None                                                # a walk cap the run gives
    assert rr["walk_cap_counts"] == WALK_CAP_COUNTS == "true_path"                    # owner decision O68
    run = json.loads((tmp_path / "runs" / "rules" / "run.json").read_text())
    assert "campaign" not in run and run["run_config"]["max_walk_m"] == WITHHELD


def _read_by_the_odometer(run_dir) -> float:
    """The path the odometer read: its logged poses, as a method reads them."""
    rows = [json.loads(line) for line in (run_dir / "odom.jsonl").read_text().splitlines()]
    return sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(rows, rows[1:]))


def _scored_path_m(sim, tmp_path) -> float:
    """The ``path_length_m`` of the run's truth dump, which the scorer reads (rescue jumps left out)."""
    _, doc = EvalChannel(sim).dump_truth(tmp_path / "trace", episode={"episode_id": sim.run_id})
    return json.loads(doc.read_text())["path_length_m"]


def _walk_cap_event(sim) -> dict:
    (event,) = [e for e in sim._eval_truth()["events"] if e["event"] == "episode_cap"]
    assert event["which"] == "walk_m"
    return event


BODIES = {"kinematic": KinematicBackend,
          "point": lambda: CpuCarrierBackend(BoxWorld.from_spec({"ground_z0": 0.0, "solids": []}),
                                             load_config(DEFAULT_CONFIG)["params"])}


@pytest.mark.parametrize("body", sorted(BODIES))
@pytest.mark.parametrize("sign", [1, -1], ids=["odometer_reads_long", "odometer_reads_short"])
def test_the_walk_cap_counts_the_true_path_whichever_way_the_odometer_reads(tmp_path, sign, body):
    """Owner decision O68: under a declared odometry scale error of either sign the cap ends the episode within one
    control step of the true distance, while the odometer reads otherwise; the scorer's path length of that run is the
    cap, so under 2 L* no success scores SPL below 0.5 (O42), whatever the seed."""
    noise = OdometryNoise(scale_sigma=0.05)
    seed = next(s for s in range(100) if sign * NoisyOdometry(noise, s).scale_err > 0.03)
    cap = 30.0
    sim = BackendSim(BODIES[body](), SimConfig(odom_noise=noise), runs_root=tmp_path / "runs",
                     run_config=RunConfig(method="hm4", purpose="diagnostic", max_walk_m=cap))
    sim.reset(Pose2D(0, 0, 0), seed=seed, run_id="capped")
    with pytest.raises(EpisodeEnded) as ended:
        for _ in range(3):
            sim.walk(20.0)
    assert ended.value.end_reason == "budget:walk_m"
    event = _walk_cap_event(sim)
    assert event["cap"] == cap and cap <= event["value"] <= cap + sim.p.walk_speed_m_s * sim.backend.control_dt
    read = _read_by_the_odometer(tmp_path / "runs" / "capped")
    assert read == pytest.approx((1 + NoisyOdometry(noise, seed).scale_err) * cap, abs=0.1)
    assert sign * (read - cap) > 0.03 * cap - 0.1                   # at least 3 % off: 0.8 m on this walk
    assert _scored_path_m(sim, tmp_path) == pytest.approx(cap, abs=0.05)


def test_a_rescues_jump_is_not_counted_as_the_scorers_path_leaves_it_out(tmp_path):
    """A rescue puts the robot back on an earlier pose: that jump is no walked distance, for the cap as for the scorer,
    and what it walks again counts (owner decision O68). Counted, the jump would end the run that much short of the
    cap's true distance."""
    cap = 12.0
    sim = BackendSim(KinematicBackend(fall_at_t=6.0), SimConfig(), runs_root=tmp_path / "runs",
                     run_config=RunConfig(method="hm4", purpose="diagnostic", max_walk_m=cap))
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="rescued")
    fell = sim.walk(8.0)
    assert fell.ending == "fell" and fell.rescued and sim.rescues == 1
    (rescue,) = [e for e in sim._eval_truth()["events"] if e["event"] == "rescue"]
    jump = math.hypot(rescue["fell_state"]["x"] - rescue["restored_state"]["x"],
                      rescue["fell_state"]["y"] - rescue["restored_state"]["y"])
    assert jump > 0.5
    with pytest.raises(EpisodeEnded) as ended:
        for _ in range(3):
            sim.walk(10.0)
    assert ended.value.end_reason == "budget:walk_m"
    event = _walk_cap_event(sim)
    assert cap <= event["value"] <= cap + sim.p.walk_speed_m_s * sim.backend.control_dt
    assert _scored_path_m(sim, tmp_path) == pytest.approx(cap, abs=0.05)


def test_the_method_visible_run_json_withholds_the_walk_cap(tmp_path):
    """The method is never told its walk cap: under the cap table its value tells the episode's frozen length (owner
    decision O31). The method-visible run folder's run.json records the run config with the walk cap withheld
    (``RunConfig.method_visible``) and its rule and every other cap as they are, and no file of that folder holds the
    value; the run rules, on the evaluation side, keep the value and the rule, and the simulator ends the episode at
    it."""
    walk = walk_cap_m(52.33)                                    # area_C-L2-dev-0029's walk cap
    sim = _capped(tmp_path, max_walk_m=walk, walk_cap_rule=WALK_CAP_RULE, max_cost_usd=2.0, success_radius_m=3.0)
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="hidden")
    run_dir = tmp_path / "runs" / "hidden"
    run = json.loads((run_dir / "run.json").read_text())
    from mapnav_eval.run_config import EVALUATION_FIELDS
    assert run["run_config"] == {**sim.run_config.to_dict(), "max_walk_m": WITHHELD,
                                 **dict.fromkeys(EVALUATION_FIELDS, WITHHELD)}
    assert run["run_config"]["success_radius_m"] == 3.0          # the success radius the method is told (O33)
    assert run["run_config"]["walk_cap_rule"] == WITHHELD and run["run_config"]["max_cost_usd"] == 2.0   # T20
    assert not [p.name for p in run_dir.rglob("*") if p.is_file() and str(walk) in p.read_text(errors="replace")]
    rr = sim._eval_truth()["run_rules"]
    assert rr["episode_caps"] == caps(max_walk_m=walk, max_cost_usd=2.0) and rr["walk_cap_rule"] == WALK_CAP_RULE
    for step in (40.0, 40.0, 40.0, 30.0):                         # 150 m, the longest walk a call takes being 40 m
        assert sim.walk(step).ending == "done"
    with pytest.raises(EpisodeEnded) as ei:
        sim.walk(10.0)
    assert ei.value.end_reason == "budget:walk_m"
    ev = [e for e in sim._eval_truth()["events"] if e["event"] == "episode_cap"][0]
    assert 150.0 < ev["cap"] == walk <= ev["value"] < walk + 0.11 < 160.0


def test_the_server_enforces_the_caps_of_its_run_config(tmp_path):
    starts = tmp_path / "starts.json"
    starts.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    rc = RunConfig(method="hm4", purpose="diagnostic", max_walk_m=3.0)
    servers = EpisodeServers(rc, ["--backend", "kinematic", "--start-table", str(starts), "--runs-root",
                                  str(tmp_path / "runs")], str(tmp_path / "logs"), python=sys.executable,
                             gpu_lock=None, ready_timeout_s=60)
    with servers.episode() as h:
        c = h.client()
        c.reset("s0", seed=1, run_id="srvcap")
        assert c.walk(2.0).ending == "done"
        with pytest.raises(EpisodeEnded) as ei:
            c.walk(2.0)
        assert ei.value.end_reason == "budget:walk_m"
        tr = EvalChannel(h).truth()
        assert tr["end_reason"] == "budget:walk_m" and tr["run_rules"]["episode_caps"] == \
            caps(max_walk_m=3.0)
        c.close()
