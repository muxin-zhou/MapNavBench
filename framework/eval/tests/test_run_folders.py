"""What goes where: the method-visible run folder (``--runs-root``: run.json, sim_log.jsonl, odom.jsonl, frames/) and
the eval-side folder (``--eval-dir``: the executor log, the server logs, the run config). A comparison run refuses an
eval-side folder inside the run folder, in the client and in the server. CPU only."""
import json
import sys

import pytest

from eval_support import CAPS
from mapnav_eval import paths
from mapnav_eval.run_config import RunConfig
from mapnav_eval.sim import BackendSim, EpisodeServers, Pose2D, SimConfig, SimRefused, launch_server
from mapnav_eval.sim.kinematic import Box, KinematicBackend, KinematicWorld

BAND = paths.require_repo() / "data" / "truth" / "area_C" / "gt_graph" / "band_20m"     # the eval-side truth, read in place
PINNED_RULE = "c961e4de55714903e6057020544a718eac1d77ca0e47a3edbd7f3ab8cc27a0a3"


def test_executor_log_goes_to_the_eval_side(tmp_path):
    world = KinematicWorld([Box(xmin=3, xmax=4, ymin=-3, ymax=3, zmin=0, zmax=2)])
    sim = BackendSim(KinematicBackend(world), SimConfig(), runs_root=tmp_path / "runs", eval_dir=tmp_path / "eval")
    sim.reset(Pose2D(0, 0, 0), seed=1, run_id="ex1")
    assert sim.walk(6.0).ending == "blocked"                                            # a safety stop: logged
    assert (tmp_path / "eval" / "ex1" / "executor.jsonl").exists()
    assert not (tmp_path / "runs" / "ex1" / "executor.jsonl").exists()
    assert (tmp_path / "runs" / "ex1" / "sim_log.jsonl").exists()                       # the method-safe files stay


def test_a_comparison_run_keeps_the_harness_files_off_the_run_folder(tmp_path):
    rc = RunConfig(**CAPS, method="hm4", area_rule_sha256=PINNED_RULE)
    args = ["--backend", "kinematic", "--runs-root", str(tmp_path / "runs" / "e1" / "harness"), "--area-frame",
            str(BAND / "band_20m_classes.json")]
    with pytest.raises(ValueError, match="inside --runs-root"):
        EpisodeServers(rc, args, str(tmp_path / "runs" / "e1" / "harness"))
    with pytest.raises(ValueError, match="inside --runs-root"):
        EpisodeServers(rc, args, str(tmp_path / "runs" / "e1" / "harness" / "logs"))
    s = EpisodeServers(rc, args, str(tmp_path / "truth" / "runs" / "e1" / "harness"))       # an eval-side folder: ok
    assert s.args[s.args.index("--eval-dir") + 1] == str(tmp_path / "truth" / "runs" / "e1" / "harness")
    rcf = tmp_path / "rc.json"
    rcf.write_text(json.dumps(rc.to_dict()))
    with pytest.raises(SimRefused):                                                     # the server refuses too
        launch_server(args + ["--run-config", str(rcf)], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    assert "--eval-dir" in (tmp_path / "srv.log").read_text()
