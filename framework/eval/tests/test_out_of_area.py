"""The out-of-area rule (owner decision 2026-10-14, "20 m band"): the TRUE position more than the margin past the
area frame ends the episode with end reason "out_of_area", detected on the eval side; the boundary never reaches a
method. Every comparison run enforces it: the run config names its identity, the simulator, the client and the
server refuse a comparison run without the matching frame. The frame is read by ONE parser
(``provenance.parse_area_frame``), from the pinned frame file, this repository's
``data/truth/area_C/gt_graph/band_20m/band_20m_classes.json``, read in place. CPU only: the kinematic backend and server."""
import copy
import hashlib
import json
import sys

import pytest

from eval_support import AREA_FRAME, AREA_RULE, CAPS, area_frame_file, area_rule, small_config
from mapnav_eval import paths, score
from mapnav_eval.episode_end import END_OUT_OF_AREA, EpisodeEnded
from mapnav_eval.provenance import AreaFrameError, area_rule_identity, parse_area_frame
from mapnav_eval.run_config import RunConfig
from mapnav_eval.score import EvalChannel
from mapnav_eval.score import episode as E
from mapnav_eval.sim import BackendSim, EpisodeServers, Pose2D, SimConfig, SimError, SimRefused, launch_server
from mapnav_eval.sim.kinematic import KinematicBackend

BAND = paths.require_repo() / "data" / "truth" / "area_C" / "gt_graph" / "band_20m"     # the eval-side truth, read in place
PINNED_FRAME_SHA = "ac23753e0c0022a312379f5845287f92bd0e6a154cfd0c7cf3ee93e8b4e32ff9"
PINNED_RULE = "c961e4de55714903e6057020544a718eac1d77ca0e47a3edbd7f3ab8cc27a0a3"
AREA_C_FRAME = {"x0": 316.0, "x1": 566.0, "y0": 380.0, "y1": 630.0}
FRAME = {"frame_carla": {"x0": -10.0, "x1": 10.0, "y0": -10.0, "y1": 10.0},
         "carla_to_isaac": {"M": [[1, 0, 0], [0, -1, 0], [0, 0, 1]], "t": [0, 0, 0]}, "margin_m": 20.0}


# ------------------------------------------------------------------------------------------------- the simulator
def test_out_of_area_ends_the_episode_eval_side(tmp_path):
    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path / "runs", area_frame=FRAME)
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="oob")
    assert sim.walk(25.0).ending == "done"                          # 25 m: inside frame + 20 m (x <= 30)
    with pytest.raises(EpisodeEnded) as ei:
        sim.walk(10.0)                                               # crosses x = 30
    assert ei.value.end_reason == END_OUT_OF_AREA == "out_of_area" and set(ei.value.info) == {"t", "rescues"}
    with pytest.raises(EpisodeEnded):
        sim.turn(10.0)                                               # the episode is over
    tr = sim._eval_truth()
    ev = [e for e in tr["events"] if e["event"] == "out_of_area"]
    assert len(ev) == 1 and 0.0 < ev[0]["beyond_frame_m"] < 0.2 and ev[0]["true"]["x"] == pytest.approx(30.0, abs=0.2)
    assert tr["out_of_area_rule"]["margin_m"] == 20.0 and tr["end_reason"] == "out_of_area"
    run = tmp_path / "runs" / "oob"
    blob = "".join(p.read_text() for p in run.rglob("*") if p.is_file() and p.suffix in (".json", ".jsonl"))
    assert "out_of_area" in blob                                     # the end reason is logged ...
    for word in ("frame_carla", "margin_m", "beyond_frame", "out_of_area_rule"):
        assert word not in blob                                      # ... the boundary is not
    files = score.EvalChannel(sim).dump_truth(tmp_path / "truth" / "oob")
    doc = json.loads(files[1].read_text())
    assert doc["out_of_area"][0]["true"]["x"] == pytest.approx(30.0, abs=0.2) and doc["out_of_area_rule"]
    assert doc["end_reason"] == "out_of_area"


def test_no_rule_without_the_eval_side_frame(tmp_path):
    sim = BackendSim(KinematicBackend(), small_config(), runs_root=tmp_path / "runs")
    sim.reset(Pose2D(0.0, 0.0, 0.0), seed=1)
    sim.walk(40.0)                                                   # no frame given: nothing ends the episode
    assert sim.end_reason is None and sim._eval_truth()["out_of_area_rule"] is None


def test_out_of_area_over_rpc_reveals_only_the_end_reason(tmp_path):
    from test_rpc import _world
    args = _world(tmp_path)
    w = tmp_path / "open_world.json"
    w.write_text(json.dumps({"boxes": []}))
    args[args.index("--kinematic-world") + 1] = str(w)
    fr = tmp_path / "area_frame.json"
    fr.write_text(json.dumps({k: v for k, v in FRAME.items() if k != "margin_m"}))   # the server defaults to 20 m
    h = launch_server(args + ["--area-frame", str(fr)], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    try:
        c = h.client()
        info = json.dumps(c.info())
        assert "frame_carla" not in info and "out_of_area" not in info and "margin" not in info
        c.reset("s0", seed=1, run_id="rpc_oob")
        c.walk(25.0)
        with pytest.raises(EpisodeEnded) as ei:
            c.walk(10.0)
        assert ei.value.end_reason == "out_of_area" and set(ei.value.info) == {"t", "rescues"}
        tr = EvalChannel(h).truth()
        assert tr["out_of_area_rule"]["margin_m"] == 20.0 and tr["end_reason"] == "out_of_area"
        c.close()
    finally:
        h.stop(30)


# ------------------------------------------------------------------------------------------------- comparison runs
def test_the_simulator_refuses_a_comparison_run_without_its_frame(tmp_path):
    rc = RunConfig(**CAPS, method="hm4", area_rule_sha256=AREA_RULE)
    with pytest.raises(ValueError, match="out-of-area"):
        BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path, run_config=rc)
    other = dict(AREA_FRAME, margin_m=30.0)                            # another margin: another rule
    with pytest.raises(ValueError, match="area_rule_sha256"):
        BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path, run_config=rc, area_frame=other)
    sim = BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path / "runs", run_config=rc,
                     area_frame=AREA_FRAME, eval_dir=tmp_path / "eval")
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="ok")
    assert "loaded_identity" not in json.loads((tmp_path / "runs" / "ok" / "run.json").read_text())   # the method's
    full = json.loads((tmp_path / "eval" / "ok" / "run_full.json").read_text())               # the evaluation side's
    assert full["loaded_identity"]["area_rule_sha256"] == AREA_RULE
    assert area_rule(other) != AREA_RULE


def test_the_client_and_the_server_refuse_without_the_frame(tmp_path):
    af, ar = area_frame_file(tmp_path)
    rc = RunConfig(**CAPS, method="hm4", area_rule_sha256=ar)
    base = ["--backend", "kinematic", "--runs-root", str(tmp_path / "runs")]
    with pytest.raises(ValueError, match="area-frame"):                 # the client refuses before launching
        EpisodeServers(rc, base, str(tmp_path / "logs"))
    wrong = tmp_path / "wrong_frame.json"
    wrong.write_text(json.dumps(dict(AREA_FRAME, margin_m=5.0)))
    with pytest.raises(ValueError, match="area_rule_sha256"):
        EpisodeServers(rc, base + ["--area-frame", str(wrong)], str(tmp_path / "logs"))
    rcf = tmp_path / "rc.json"
    rcf.write_text(json.dumps(rc.to_dict()))
    with pytest.raises(SimError):                                      # the server refuses too
        launch_server(base + ["--run-config", str(rcf)], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "srv_refused.log"), ready_timeout_s=60)
    assert "out-of-area" in (tmp_path / "srv_refused.log").read_text()
    h = launch_server(base + ["--run-config", str(rcf), "--area-frame", af, "--eval-dir", str(tmp_path / "eval")],
                      python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    try:
        c = h.client()
        assert h.eval_info()["loaded_identity"]["area_rule_sha256"] == ar
        c.close()
    finally:
        h.stop(30)


# ------------------------------------------------------------------------------------------------- the frame file
def test_the_frame_file_is_the_pinned_one():
    assert hashlib.sha256((BAND / "band_20m_classes.json").read_bytes()).hexdigest() == PINNED_FRAME_SHA
    assert E.load_scorer_config()["area_rule_sha256"]["area_C"] == PINNED_RULE


def test_the_frame_is_derived_from_the_pinned_classes_file():
    fr = parse_area_frame(BAND / "band_20m_classes.json")                      # (a) no frame_carla in this file
    ref = json.loads((BAND / "band_20m.json").read_text())
    assert "frame_carla" not in json.loads((BAND / "band_20m_classes.json").read_text())
    assert fr["frame_carla"] == ref["frame_carla"] == AREA_C_FRAME and fr["source"].startswith("grid")
    assert fr["carla_to_isaac"]["M"] == ref["grid"]["carla_to_isaac"]["M"]
    assert any("3200 x 3200" in c for c in fr["checks"])           # in the truth tree the frame raster's size counts
    assert parse_area_frame(BAND / "band_20m.json")["frame_carla"] == AREA_C_FRAME
    assert area_rule_identity(BAND / "band_20m_classes.json") == {"area_rule_sha256": PINNED_RULE,     # (b)
                                                                   "frame_sha256": PINNED_FRAME_SHA, "margin_m": 20.0}


def test_a_comparison_launch_with_the_pinned_file_enforces_out_of_area(tmp_path):
    starts = tmp_path / "starts.json"                  # CARLA (560, 500), 6 m inside the east edge; Isaac y = -CARLA y
    starts.write_text(json.dumps({"east": {"x": 560.0, "y": -500.0, "yaw_deg": 0.0}}))
    rc = RunConfig(**CAPS, method="hm4", area_rule_sha256=PINNED_RULE)                 # (c) a comparison run
    servers = EpisodeServers(rc, ["--backend", "kinematic", "--start-table", str(starts), "--runs-root",
                                  str(tmp_path / "runs"), "--area-frame", str(BAND / "band_20m_classes.json")],
                             str(tmp_path / "logs"), python=sys.executable, gpu_lock=None, ready_timeout_s=60)
    with servers.episode() as h:
        c = h.client()
        assert h.eval_info()["loaded_identity"]["area_rule_sha256"] == PINNED_RULE
        c.reset("east", seed=1, run_id="pinned_oob")
        assert c.walk(24.0).ending == "done"                                    # 18 m past the frame: inside
        with pytest.raises(EpisodeEnded) as ei:
            c.walk(10.0)                                                         # crosses 566 + 20 = 586
        assert ei.value.end_reason == "out_of_area"
        tr = EvalChannel(h).truth()
        rule = tr["out_of_area_rule"]
        assert rule["frame_carla"] == AREA_C_FRAME and rule["margin_m"] == 20.0 and rule["frame_source"].startswith("grid")
        ev = [e for e in tr["events"] if e["event"] == "out_of_area"][0]
        assert ev["true"]["x"] == pytest.approx(586.0, abs=0.3) and 0.0 < ev["beyond_frame_m"] < 0.3
        c.close()
    sim = BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path / "runs2", run_config=rc,   # in-process: the
                     area_frame=BAND / "band_20m_classes.json")                                      # FILE, its identity
    assert sim.loaded_identity() is None or sim.loaded_identity()["area_rule_sha256"] == PINNED_RULE
    assert sim._oob.identity == PINNED_RULE and sim._oob.as_dict()["frame_carla"] == AREA_C_FRAME


def test_an_unusable_frame_is_refused_clearly(tmp_path):
    tf = {"M": [[1, 0, 0], [0, -1, 0], [0, 0, 1]], "t": [0, 0, 0]}
    classes = json.loads((BAND / "band_20m_classes.json").read_text())
    bad = {"grid": {"x0": 0.0, "y0": 0.0, "metres_per_pixel": 1.0, "carla_to_isaac": tf}}   # (d) no frame, no shape
    with pytest.raises(AreaFrameError, match="neither frame_carla nor a usable grid"):
        parse_area_frame(bad)
    with pytest.raises(AreaFrameError, match="carla_to_isaac"):
        parse_area_frame({"frame_carla": AREA_C_FRAME})
    asym = copy.deepcopy(classes)
    asym["grid"]["frame_offset_px"] = [256, 250]
    with pytest.raises(AreaFrameError, match="not symmetric"):
        parse_area_frame(asym)
    unchecked = copy.deepcopy(classes)
    del unchecked["band_area_m2_by_class"]
    with pytest.raises(AreaFrameError, match="cannot be checked"):
        parse_area_frame(unchecked)
    with pytest.raises(AreaFrameError):                                          # a ValueError, never a KeyError
        BackendSim(KinematicBackend(), SimConfig(), runs_root=tmp_path, area_frame=bad)
    f = tmp_path / "bad_frame.json"
    f.write_text(json.dumps(bad))
    with pytest.raises(AreaFrameError):
        area_rule_identity(f)
    with pytest.raises(ValueError, match="refused: --area-frame"):              # the client refuses before launching
        EpisodeServers(RunConfig(**CAPS, method="hm4", area_rule_sha256=PINNED_RULE),
                       ["--backend", "kinematic", "--area-frame", str(f)], str(tmp_path / "logs"))
    with pytest.raises(SimRefused):                                              # the server refuses (exit 78)
        launch_server(["--backend", "kinematic", "--runs-root", str(tmp_path / "runs"), "--area-frame", str(f)],
                      python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    log = (tmp_path / "srv.log").read_text()
    assert "refused: --area-frame" in log and "neither frame_carla nor a usable grid" in log and "KeyError" not in log
