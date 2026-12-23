"""What the method side can read about its run says nothing about the world's state (round 3 T20, ``sim.public``).

The method-visible run folder (run.json, sim_log.jsonl, odom.jsonl, frames/) and every server call without a token
carry the public description only; the full one is the evaluation side's (``run_full.json`` in the run's eval-side
folder, ``eval_info`` with the eval token). Made runs only: a stand-in backend that describes a stage, a weather
condition and run lights on the CPU world under a world rung, through the server's own request handler, and a real
kinematic server under a world rung. CPU only, no trip."""
import json
import sys
from pathlib import Path

import numpy as np
import pytest

from eval_support import small_config
from mapnav_eval import testing
from mapnav_eval.sim import Pose2D, public, weather
from mapnav_eval.sim import world as W
from mapnav_eval.sim.backend_sim import BackendSim
from mapnav_eval.sim.followers import FollowerConfig
from mapnav_eval.sim.followers.sim import FollowerSim
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld, Surface
from mapnav_eval.sim.server import handle
from mapnav_eval.spawn_precheck import SCHEMA_VERSION as PRECHECK_SCHEMA, Precheck, start_hash

EVAL_TOKEN = "made-eval-token"
STAGE = "/made/bim/roots/tower_W7/stage.usd"               # a BIM rung's stage path names the rung
MANIFEST = "/made/bim/roots/tower_W7/transplant_manifest.json"
STAGE_SHA = "5a" * 32
LIGHTS_SHA = "1b" * 32
LOW_SUN = {"sky": "made_dusk", "elevation_deg": 12.5, "azimuth_deg": 135.0, "strength": 1.1}
RUNG = {"schema": W.SCHEMA, "rung": "W7", "summary": "a barrier appears after 1 s",
        "layers": [{"id": "site", "kind": "boxes", "objects": [
            {"name": "barrier", "initial": "absent", "xmin": 4.4, "xmax": 4.6, "ymin": -2.0, "ymax": 2.0, "zmin": 0.0,
             "zmax": 1.0}]}],
        "events": [{"id": "barrier_up", "action": "appear", "target": "barrier", "at_s": 1.0}]}
# The description keys every backend of this tree has that are NOT public (sim.public's comments say why); a key a
# backend adds lands in neither list and fails test_every_backend_s_keys_are_decided until someone decides it.
WITHHELD = {"stage", "area_manifest", "mdl_search_paths", "scene_render_settings", "timing", "physics_scene",
            "round_colliders", "run_lights", "weather", "terrain_friction", "world", "world_sha256", "boxes",
            "surfaces", "yaw_gain_err", "lateral_drift", "speed_gain_err"}
WITHHELD_LOCOMOTION = {"stats", "paint", "scene_query_check"}
GPU_HOLDER = "made-gpu-holder-marker"
PRECHECK_SHA = "9d" * 32
CAR = (62.0, 0.0)                    # a start on a car's roof edge: no standable surface (test_spawn.py's stage)
# A made sub-key under each kept mapping of the description: hidden until its list names it.
SUB = "made-sub-key-marker"
NESTED = {"cameras": {"front": {"camera_id": "front", "width": 64, "made_sub": SUB}},
          "render_settings": {"/rtx/post/histogram/enabled": True, "/rtx/post/made_sub": SUB},
          "physics_settings": {"/physics/collisionApproximateCylinders": True, "/physics/made_sub": SUB},
          "policy_info": {"obs_dim": 48, "made_sub": SUB}, "render_sync": {"rule": "the rule", "made_sub": SUB},
          "legged_policy": {"loaded": False, "made_sub": SUB},
          "locomotion": {"kind": "idealized_carrier", "params": {"radius_m": 0.2, "made_sub": SUB}, "made_sub": SUB}}


class DescribedWorld(KinematicBackend):
    """The CPU world described as an Isaac backend under a weather rung and run lights describes itself (the real
    rung's record), with the stage's identity, and one key no allow-list names (``new_key``)."""

    def __init__(self, world, rung):
        super().__init__(world)
        self.rung = rung

    def describe(self):
        return {**super().describe(), "stage": STAGE, "area_manifest": MANIFEST,
                "scene_render_settings": {"/rtx/post/histogram/minEV": 50.0},
                "weather": {**self.rung.record(), "composed": {"prims": {"condition": "/World/MapnavWeather"}}},
                "run_lights": {"lights": [{"kind": "dome", "intensity": 1.0}], "sha256": LIGHTS_SHA},
                "new_key": "a key no allow-list names", **NESTED}

    def loaded_identity(self):
        return {**super().loaded_identity(), "stage_sha256": STAGE_SHA, "run_lights_sha256": LIGHTS_SHA,
                "weather_sha256": self.rung.sha256}


@pytest.fixture
def weather_rung(tmp_path):
    return weather.make_rung(weather.read_catalogue(testing.write_conditions_catalogue(tmp_path / "looks")),
                             "low_sun", LOW_SUN)


def _precheck():
    """A made spawn pre-check (its file named after the rung, its sha256 a marker) that passed the start at the car."""
    doc = {"schema_version": PRECHECK_SCHEMA, "n": 2, "n_pass": 2, "harness": {"commit": "made-commit-marker"},
           "results": [{"start_hash": start_hash(*CAR, 0.0, None), "pass": True},
                       {"start_hash": start_hash(0.0, 0.0, 0.0, None), "pass": True}]}
    return Precheck(doc, "/made/prechecks/tower_W7_precheck.json", PRECHECK_SHA)


def _sim(tmp_path, weather_rung, sim_class=FollowerSim, **kw):
    world = W.from_document(RUNG)
    stage = KinematicWorld(boxes=[Box(xmin=8, xmax=9, ymin=-3, ymax=3, zmin=0, zmax=2),
                                  Box(xmin=60, xmax=64, ymin=-1, ymax=1, zmin=0.3, zmax=1.5)],
                           surfaces=[Surface(-5, 5, -5, 5, 0.5)])           # a paving over the ground: two candidates
    backend = W.WorldDriver(DescribedWorld(stage, weather_rung), world)
    session = {"server_pid": 1, "episode_isolation": None, "episodes_served": 0,
               "world": {"rung": world.rung, "sha256": world.sha256},           # what the server's main records
               "weather": {"condition": weather_rung.condition, "sha256": weather_rung.sha256},
               "plugins": [{"module": "made_plugin", "sha256": "7c" * 32}],
               "plugin_groups": {"map2world.followers": [{"name": "made_follower"}]}, "gpu": {"gpu": GPU_HOLDER}}
    extra = {"follower": FollowerConfig.from_args(None, None, False)} if sim_class is FollowerSim else {}
    starts = {"car": Pose2D(*CAR, 0.0)}
    return sim_class(backend, small_config(noise=False, safety_enabled=False), runs_root=tmp_path / "runs",
                     eval_dir=tmp_path / "eval", session_meta=session, spawn_precheck=_precheck(), start_table=starts,
                     **extra, **kw), world


def _world_side(world, weather_rung):
    """Each world-side value of the made run, as JSON text would carry it."""
    return {"the rung's name": json.dumps(world.rung), "the rung's sha256": world.sha256,
            "the condition's name": json.dumps(weather_rung.condition), "a drawn sky": json.dumps(LOW_SUN["sky"]),
            "a drawn value's key": '"elevation_deg"', "the condition's sha256": weather_rung.sha256,
            "the catalogue's sha256": weather_rung.record()["catalogue_sha256"], "the stage path": STAGE,
            "the manifest path": MANIFEST, "the stage sha256": STAGE_SHA, "the run lights' sha256": LIGHTS_SHA,
            "the rung in a path": "tower_W7", "a plug-in": "made_plugin", "the scene's exposure": "minEV",
            "the GPU lock's holder": GPU_HOLDER, "the spawn pre-check's file": PRECHECK_SHA,
            "the spawn pre-check's verdict": '"n_pass"', "the spawn's candidate count": '"n_candidates"',
            "the stance check's measurements": '"headroom_m"', "the stance check": '"base_above_spawn_m"',
            "a made sub-key": SUB, "the door count": '"doors": 0'}


def _bytes(folder: Path) -> bytes:
    return b"".join(p.read_bytes() for p in sorted(Path(folder).rglob("*")) if p.is_file())


def _answers(sim, req=None) -> str:
    """Every server call a method can make without a token, through the server's own request handler, as the wire's
    JSON would carry them (the arrays as their bytes' hex)."""
    def call(m, **args):
        return handle(sim, m, args, dict(req or {}), EVAL_TOKEN, "")
    out = [call("reset", start={"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, seed=3, run_id="made"), call("info"),
           call("walk", distance_m=2.0), call("turn", delta_yaw_deg=30.0), call("capture_views"),
           call("capture_frame"), call("odometry"), call("odometry_stream"), call("camera_rig"), call("sim_time"),
           call("run_log"), call("follower_info"), call("drain_walk_frames"), call("info")]
    return json.dumps(out, default=lambda a: np.asarray(a).tobytes().hex())


# ------------------------------------------------------------------------------------------------- the allow-list
def test_the_public_description_holds_only_allowed_keys_and_a_new_key_stays_on_the_evaluation_side(tmp_path,
                                                                                                  weather_rung):
    sim, _ = _sim(tmp_path, weather_rung, sim_class=BackendSim)
    full = sim.backend.describe()
    assert "new_key" in full and "world" in full and "weather" in full                # the control: they are there
    pub = public.description(full)
    assert set(pub) <= set(public.DESCRIPTION) and "new_key" not in pub
    assert set(pub) == {"backend", "control_dt", "tau_s", *NESTED} and SUB not in json.dumps(pub)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="r")
    run = json.loads((tmp_path / "runs" / "r" / "run.json").read_text())
    assert run["backend"] == pub and run["public"] == public.SCHEMA
    assert set(run) <= set(public.RUN) | {"public"} and set(run["session"]) <= set(public.SESSION)
    full_run = json.loads((tmp_path / "eval" / "r" / public.FULL_RUN_FILE).read_text())
    assert full_run["backend"] == json.loads(json.dumps(full)) and "public" not in full_run
    assert full_run["loaded_identity"]["stage_sha256"] == STAGE_SHA and full_run["session"]["world"]["rung"] == "W7"
    assert full_run == json.loads(json.dumps(sim._eval_run()))


def test_a_sub_key_is_cut_by_its_own_list_and_a_value_of_another_shape_is_left_out():
    full = {"locomotion": {"kind": "idealized_carrier", "label": "x", "params": {}, "params_sha256": "p",
                           "stats": {"path_m": 3.0}, "paint": {"taken_out": 2}, "later": 1}, "backend": "b"}
    assert public.description(full) == {"backend": "b", "locomotion": {"kind": "idealized_carrier", "label": "x",
                                                                       "params": {}, "params_sha256": "p"}}
    assert public.description({"locomotion": "a string", "backend": "b"}) == {"backend": "b"}
    assert public.description(None) is None


def _isaac_backends(stand):
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.isaac_backend import IsaacCarrierBackend
    from mapnav_eval.sim.carrier.isolation import IsaacIsolationBackend
    from mapnav_eval.sim.isaac.backend import IsaacGo2Backend
    params = load_config(DEFAULT_CONFIG)["params"]
    return [IsaacGo2Backend(area_manifest=str(stand.manifest)),
            IsaacCarrierBackend(carrier=params, area_manifest=str(stand.manifest)),
            IsaacIsolationBackend(carrier=params, area_manifest=str(stand.manifest))]


def test_every_backend_s_keys_are_decided(isaac_modules):
    """Each key of every backend's description (the CPU ones, and the Isaac ones over stand-ins for Isaac Sim's
    modules) is public or withheld on purpose; the public ones are robot-side."""
    from mapnav_eval.sim.carrier.boxworld import BoxWorld
    from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
    from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
    from mapnav_eval.sim.carrier.isolation import CpuIsolationBackend
    params = load_config(DEFAULT_CONFIG)["params"]
    backends = [KinematicBackend(), W.WorldDriver(KinematicBackend(KinematicWorld()), W.from_document(RUNG)),
                CpuCarrierBackend(BoxWorld(), params), CpuIsolationBackend(BoxWorld(), params),
                *_isaac_backends(isaac_modules)]
    for be in backends:
        full = be.describe()
        undecided = set(full) - set(public.DESCRIPTION) - WITHHELD
        assert not undecided, (type(be).__name__, undecided)
        loco = full.get("locomotion")
        if isinstance(loco, dict):
            assert not set(loco) - set(public.DESCRIPTION["locomotion"]) - WITHHELD_LOCOMOTION, type(be).__name__
        pub = public.description(full)
        assert not set(pub) & WITHHELD and pub["backend"] == full["backend"], type(be).__name__
    go2 = public.description(backends[-3].describe())
    assert go2["render_settings"] == {"/rtx/post/histogram/enabled": True, "/rtx/post/motionblur/enabled": False}
    assert "stage" in backends[-3].describe() and "stage" not in go2                    # the control: it was there


# ------------------------------------------------------------------------------------------------- a made run
def test_no_method_visible_byte_names_the_rung_the_condition_or_the_stage(tmp_path, weather_rung):
    sim, world = _sim(tmp_path, weather_rung)
    answers = _answers(sim)
    run_dir = tmp_path / "runs" / "made"
    seen = _bytes(run_dir)
    assert {"run.json", "sim_log.jsonl", "odom.jsonl"} <= {p.name for p in run_dir.iterdir()}
    assert list((run_dir / "frames").glob("*.png"))                                    # the frames were written
    for what, value in _world_side(world, weather_rung).items():
        assert value.encode() not in seen, f"the run folder holds {what}"
        assert value not in answers, f"a call without a token answers {what}"
    full = (tmp_path / "eval" / "made" / public.FULL_RUN_FILE).read_text()             # the control: the eval side
    for what, value in _world_side(world, weather_rung).items():                       # holds every one of them
        assert value in full, f"the evaluation side's copy lacks {what}"
    text = json.dumps(handle(sim, "eval_info", {}, {"eval_token": EVAL_TOKEN}, EVAL_TOKEN, ""))
    not_in_info = {"the spawn's candidate count", "the stance check's measurements", "the stance check",
                   "the door count"}                                    # the run record's, never the server's answer
    for what, value in _world_side(world, weather_rung).items():                       # and eval_info, with the token
        if what not in not_in_info:
            assert value in text, f"eval_info lacks {what}"


def test_each_kept_mapping_names_its_own_sub_keys_on_the_file_and_on_info(tmp_path, weather_rung):
    sim, _ = _sim(tmp_path, weather_rung)
    handle(sim, "reset", {"start": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, "seed": 1, "run_id": "n"}, {}, EVAL_TOKEN, "")
    want = {"cameras": {"front": {"camera_id": "front", "width": 64}},
            "render_settings": {"/rtx/post/histogram/enabled": True},
            "physics_settings": {"/physics/collisionApproximateCylinders": True},
            "policy_info": {"obs_dim": 48}, "render_sync": {"rule": "the rule"}, "legged_policy": {"loaded": False},
            "locomotion": {"kind": "idealized_carrier", "params": {"radius_m": 0.2}}}
    run = json.loads((tmp_path / "runs" / "n" / "run.json").read_text())["backend"]
    told = handle(sim, "info", {}, {}, EVAL_TOKEN, "")["backend"]
    for got in (run, told):
        assert {k: got[k] for k in want} == want                       # the listed sub-keys stay (the control)
        assert SUB not in json.dumps(got)
    full = json.loads((tmp_path / "eval" / "n" / public.FULL_RUN_FILE).read_text())["backend"]
    assert all(full[k] == NESTED[k] for k in NESTED)                   # the full one keeps every made sub-key


def test_the_lists_of_fields_are_the_code_s():
    """A camera's and the carrier's lists are their dataclasses' fields, and the harness's own renderer and physics
    settings are the backend's: a field added there fails here until it is decided."""
    import dataclasses
    from mapnav_eval.sim.carrier.carrier import CarrierParams
    from mapnav_eval.sim.isaac.backend import PHYSICS_SETTINGS, ROBOT_RENDER_SETTINGS
    from mapnav_eval.sim.params import CameraConfig
    assert list(public.CAMERA) == [f.name for f in dataclasses.fields(CameraConfig)]
    assert list(public.CARRIER_PARAMS) == [f.name for f in dataclasses.fields(CarrierParams)]
    assert set(public.DESCRIPTION["render_settings"]) == set(ROBOT_RENDER_SETTINGS)
    assert set(public.DESCRIPTION["physics_settings"]) == set(PHYSICS_SETTINGS)


def test_the_door_policy_is_public_and_the_door_count_is_the_evaluation_side_s(tmp_path, weather_rung):
    sim, _ = _sim(tmp_path, weather_rung)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="d")
    doors = json.loads((tmp_path / "runs" / "d" / "run.json").read_text())["session"]["doors"]
    full = json.loads((tmp_path / "eval" / "d" / public.FULL_RUN_FILE).read_text())["session"]["doors"]
    assert "doors" in full and "doors" not in doors
    assert doors == {k: v for k, v in full.items() if k != "doors"} and doors["policy"] == full["policy"]


def test_a_tokenless_reset_gets_the_public_spawn_failure_and_the_evaluation_side_the_full_one(tmp_path,
                                                                                           weather_rung):
    from mapnav_eval.episode_end import SpawnDrift, SpawnFailed
    from mapnav_eval.score import EvalChannel
    sim, world = _sim(tmp_path, weather_rung)
    with pytest.raises(SpawnFailed) as told:
        handle(sim, "reset", {"start": "car", "seed": 1, "run_id": "car"}, {}, EVAL_TOKEN, "")
    assert type(told.value) is SpawnFailed and told.value.msg == public.SPAWN_FAILED_MSG      # never the drift
    reply = json.dumps(told.value.as_dict())
    run_dir = tmp_path / "runs" / "car"
    seen = (_bytes(run_dir) + reply.encode())
    for what, value in {**_world_side(world, weather_rung), "the drift": "PASSED", "the cause": "no standable surface"}.items():
        assert value.encode() not in seen, f"a tokenless reset's failure or the run folder holds {what}"
    full = EvalChannel(sim).spawn_failure(told.value)                   # the evaluation side's: the truth's own
    assert isinstance(full, SpawnDrift) and "PASSED the spawn pre-check" in full.msg
    assert full.info["precheck"] == {"pass": True, "file_sha256": PRECHECK_SHA}
    kept = (tmp_path / "eval" / "car" / "spawn_failed.json").read_text()                     # and its file
    assert PRECHECK_SHA in kept and '"n_candidates"' in kept and '"drift": true' in kept


def test_the_spawn_record_in_the_run_folder_has_no_measurement():
    rec = BackendSim._spawn_public({"candidates": [1, 2], "rule": "the rule", "chosen_z": 0.5},
                                   {"base_above_spawn_m": 0.31, "base_height_m": 0.31, "base_ok": True, "roll_deg": 0.0,
                                    "pitch_deg": 0.0, "tilt_ok": True, "surface_ok": True, "overlap_ok": True,
                                    "headroom_m": 2.4, "room_m": 2.0, "ok": True, "overlaps": [],
                                    "surface_below_z": 0.5}, False)
    assert rec["n_candidates"] == 2 and rec["verification"]["headroom_m"] == 2.4      # the full record's
    assert public.spawn(rec) == {"z_given": False, "rule": "the rule", "details": rec["details"], "ok": True}


# ------------------------------------------------------------------------------------------------- the calls
def test_info_answers_the_public_part_and_eval_info_the_full_one_only_with_the_token(tmp_path, weather_rung):
    sim, world = _sim(tmp_path, weather_rung)
    handle(sim, "reset", {"start": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}, "seed": 1}, {}, EVAL_TOKEN, "")
    pub = handle(sim, "info", {}, {}, EVAL_TOKEN, "")
    full = handle(sim, "eval_info", {}, {"eval_token": EVAL_TOKEN}, EVAL_TOKEN, "")
    assert pub == public.info(full) and set(pub) <= set(public.INFO) | {"public"}
    assert "loaded_identity" not in pub and full["loaded_identity"]["world_sha256"] == world.sha256
    assert full["backend"]["world"]["rung"] == "W7" and "world" not in pub["backend"]
    assert pub["follower"] == full["follower"] and pub["follower"]["is_default"]
    for tokens in ({}, {"eval_token": "a wrong one"}):
        for m in ("eval_info", "eval_truth"):                         # refused as the other eval_* calls are
            with pytest.raises(PermissionError, match="eval-side method without the eval token"):
                handle(sim, m, {}, tokens, EVAL_TOKEN, "")


def test_a_kinematic_server_under_a_rung_answers_info_publicly_and_keeps_the_full_record_on_the_eval_side(tmp_path):
    from mapnav_eval.sim import SimError, launch_server
    path = tmp_path / "w7.json"
    path.write_text(json.dumps(RUNG))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps(small_config(noise=False, safety_enabled=False).as_dict()))
    rung = W.from_document(RUNG)
    h = launch_server(["--backend", "kinematic", "--world", str(path), "--config", str(cfg), "--runs-root",
                       str(tmp_path / "runs"), "--eval-dir", str(tmp_path / "eval")],
                      python=sys.executable, log_path=str(tmp_path / "server.log"), ready_timeout_s=120)
    try:
        c = h.client()
        c.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="w7")
        c.walk(2.0)
        c.capture_views()
        info = c.info()
        full = h.eval_info()
        with pytest.raises(SimError, match="eval-side method without the eval token"):
            c._c.call("eval_info")
        c.close()
    finally:
        assert h.stop() == 0
    assert json.dumps(full["backend"]["world"]) == json.dumps({"rung": "W7", "sha256": rung.sha256})
    assert full["loaded_identity"]["world_sha256"] == rung.sha256                      # the control
    seen = _bytes(tmp_path / "runs" / "w7") + json.dumps(info).encode()
    assert list((tmp_path / "runs" / "w7" / "frames").glob("*.png"))
    for value in (rung.sha256, '"W7"'):
        assert value.encode() not in seen
    kept = (tmp_path / "eval" / "w7" / public.FULL_RUN_FILE).read_text()
    assert rung.sha256 in kept and json.loads(kept)["session"]["world"]["rung"] == "W7"
    assert public.full_run_record(tmp_path / "runs" / "w7", tmp_path / "eval" / "w7") == json.loads(kept)
    assert public.full_run_record(tmp_path / "runs" / "w7") is None                    # never the public one


# ------------------------------------------------------------------------------------------------- old records
def test_a_run_of_before_t20_still_reads_scores_and_pairs_as_before(tmp_path, weather_rung):
    """A run folder in the old shape (its run.json the full record, no run_full.json): the full record reads from
    it; the truth dump the scorer reads (``episode_truth.json``: the loaded identity, the run rules, the world rung)
    comes from the simulator's truth, never from run.json."""
    from mapnav_eval.score import EvalChannel
    sim, _ = _sim(tmp_path, weather_rung, sim_class=BackendSim)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="new")
    sim.walk(2.0)
    new_dump = EvalChannel(sim).dump_truth(tmp_path / "trace_new", episode={"episode_id": "e"})
    full = json.loads((tmp_path / "eval" / "new" / public.FULL_RUN_FILE).read_text())
    old = tmp_path / "old_run"
    old.mkdir()
    (old / "run.json").write_text(json.dumps(full, indent=1))                          # the old shape: full, no marker
    assert public.full_run_record(old) == full == public.full_run_record(old, tmp_path / "nowhere")
    assert public.full_run_record(tmp_path / "runs" / "new", tmp_path / "eval" / "new") == full
    doc = json.loads(new_dump[1].read_text())
    assert doc["loaded_identity"] == full["loaded_identity"] and doc["world_rung"]["rung"] == "W7"
    assert doc["run_rules"]["weather_sha256"] == weather_rung.sha256 == full["loaded_identity"]["weather_sha256"]
