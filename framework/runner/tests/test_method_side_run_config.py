"""The run config the method side reads (``RunConfig.method_visible``, round 3 T20): the row label the runner builds
for a weather condition (``episode.weather_row_part``) and for an ablation never reaches the method-visible run folder
or a tokenless answer of a real kinematic server; the full config stays in the evaluation side's ``run_full.json``.
CPU only, no trip (the server is started directly, no method runs)."""
import json
import sys

from mapnav_eval.run_config import EVALUATION_FIELDS, WITHHELD, RunConfig
from mapnav_eval.sim import Pose2D, launch_server
from mapnav_eval.sim.public import FULL_RUN_FILE
from mapnav_eval.testing import small_rig_document
from mapnav_runner import episode

CATALOGUE_SHA = "c0ffee12" + "ab" * 28
WEATHER = {"condition": "low_sun", "catalogue_sha256": CATALOGUE_SHA}
ABLATION = "ablation cell=made_marker_cell"


def _label():
    return ", ".join([ABLATION, episode.weather_row_part(WEATHER)])


def test_the_method_visible_run_config_withholds_every_evaluation_field_whatever_its_value():
    rc = RunConfig(method="m", purpose="diagnostic", split="test", row_label=_label(), max_sim_time_s=600.0,
                   success_radius_m=3.0)
    seen = rc.method_visible()
    assert all(seen[name] == WITHHELD for name in EVALUATION_FIELDS)
    assert RunConfig(method="m", purpose="diagnostic").method_visible()["row_label"] == WITHHELD   # unset too
    assert seen["success_radius_m"] == 3.0 and seen["method"] == "m" and seen["rig"] == rc.rig    # the method's own
    assert rc.to_dict()["row_label"] == _label()                                                # the full one keeps it


def test_a_real_server_keeps_the_row_label_off_the_method_side(tmp_path):
    label = _label()
    assert "weather low_sun@c0ffee12" in label                         # the runner's own part, as a run gets it
    rc = RunConfig(method="m", purpose="diagnostic", row_label=label, rig=small_rig_document())
    rc_file, cfg = tmp_path / "rc.json", tmp_path / "cfg.json"
    rc_file.write_text(json.dumps(rc.to_dict()))
    cfg.write_text(json.dumps({"executor": {"safety_enabled": False}, "odom_noise": {"enabled": False}}))
    h = launch_server(["--backend", "kinematic", "--run-config", str(rc_file), "--config", str(cfg), "--runs-root",
                       str(tmp_path / "runs"), "--eval-dir", str(tmp_path / "eval")], python=sys.executable,
                      log_path=str(tmp_path / "server.log"), ready_timeout_s=120)
    try:
        c = h.client()
        answers = [c.reset(Pose2D(0.0, 0.0, 0.0), seed=1, run_id="wx") or {"run_id": c.run_id}, c.info(),
                   c.walk(1.0).as_dict(), c.odometry().as_dict(), c.run_log(), c.follower_info(), c.sim_time()]
        c.capture_views()
        c.close()
    finally:
        assert h.stop() == 0
    seen = b"".join(p.read_bytes() for p in sorted((tmp_path / "runs" / "wx").rglob("*")) if p.is_file())
    seen += json.dumps(answers).encode()
    assert list((tmp_path / "runs" / "wx" / "frames").glob("*.png"))  # the frames were written and searched
    for marker in ("low_sun", "c0ffee12", "weather", "made_marker_cell", "ablation"):
        assert marker.encode() not in seen, marker
    full = json.loads((tmp_path / "eval" / "wx" / FULL_RUN_FILE).read_text())      # the control: the eval side
    assert full["run_config"]["row_label"] == label


def test_no_method_side_code_reads_the_row_label():
    """The method side's code (the agent's and the toolkit's packages, each harness's ``src``) reads no row label: the
    name appears there in comments only (the agent's config names the runner's ablation label)."""
    from mapnav_runner.paths import REPO
    roots = [REPO / "framework/agent/src", REPO / "framework/toolkit/src", *sorted(REPO.glob("harnesses/*/*/src"))]
    assert len(roots) > 2                                              # the harnesses' code was found (the control)
    hits = [f"{path.relative_to(REPO)}:{n}" for root in roots for path in root.rglob("*.py")
            for n, line in enumerate(path.read_text(errors="replace").splitlines(), 1)
            if "row_label" in line.split("#", 1)[0]]
    assert hits == []
