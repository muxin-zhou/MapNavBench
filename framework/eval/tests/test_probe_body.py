"""The body probe's CPU parts (``mapnav_eval.sim.isaac.probe_body``): the generated course, the trial success rule
and the step-limit rule reproduce the Go2 records committed under ``data/robots/bodies/go2/`` (measured in Isaac on
2026-10-19 by the probe this one was ported from). The rest of the probe needs Isaac Sim."""
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from mapnav_eval import paths
from mapnav_eval.sim import gpu
from mapnav_eval.sim.carrier.boxworld import BoxWorld
from mapnav_eval.sim.carrier.config import DEFAULT_CONFIG, load_config
from mapnav_eval.sim.carrier.cpu_backend import CpuCarrierBackend
from mapnav_eval.sim.isaac import probe_body as pb
from mapnav_eval.sim.kinematic import KinematicBackend

GO2 = None if paths.REPO is None else paths.REPO / "data" / "robots" / "bodies" / "go2"
RECORDS = ("step-record.json", "step-record-locomotion.json")
needs_records = pytest.mark.skipif(GO2 is None or not all((GO2 / r).is_file() for r in RECORDS),
                                   reason="the committed Go2 records are not in this checkout")


def _record(name):
    return json.loads((GO2 / name).read_text())


@needs_records
@pytest.mark.parametrize("name", RECORDS)
def test_the_course_is_the_one_the_records_were_measured_on(name):
    rec = _record(name)
    heights = rec["course"]["heights_m"]
    assert hashlib.sha256(pb.course_usda(heights).encode()).hexdigest() == rec["course"]["usda_sha256"]
    assert rec["course"]["platform_x_m"] == list(pb.PLATFORM_X_M) and rec["course"]["past_edge_m"] == pb.PAST_EDGE_M
    assert rec["course"]["platform_width_m"] == pb.PLATFORM_WIDTH_M and rec["course"]["usda"] == pb.COURSE_NAME
    assert [tuple(s) for s in rec["course"]["trial_starts"]] == list(pb.TRIAL_STARTS)
    assert rec["rule"] == pb.STEP_RULE


@needs_records
@pytest.mark.parametrize("name", RECORDS)
def test_the_success_rule_reproduces_every_committed_trial(name):
    """Each trial's success from its recorded ending, distance past the edge, ground level and rescues (the record
    keeps them rounded to 1 mm; no trial lies within that of a threshold)."""
    trials = _record(name)["trials"]
    for t in trials:
        _, z0, target = pb.trial_target(t["direction"], t["height_m"])
        assert t["start"]["z"] == z0
        got = pb.trial_success(t.get("ending"), t.get("past_edge_m"), t.get("ground_under_m"), target,
                               t.get("rescues"))
        assert got == t["success"], t
    assert any(t["success"] for t in trials) and not all(t["success"] for t in trials)


@needs_records
@pytest.mark.parametrize("name", RECORDS)
def test_the_limit_rule_reproduces_the_committed_limits(name):
    rec = _record(name)
    for d in ("up", "down"):
        assert pb.step_limit(rec["trials"], d) == (rec[f"max_step_{d}_m"], rec[f"first_failed_{d}_m"]), d


@needs_records
def test_the_committed_records_carry_their_fall_rule_and_every_trial():
    """The as-run record keeps the harness's fall rule (the one this harness still has), the limits record has its
    height rule off; both ran with the safety stop off and hold every (height, direction, start) trial."""
    for name, frac in (("step-record.json", pb.probe_config(None).executor.fell_height_frac),
                       ("step-record-locomotion.json", 0.0)):
        rec = _record(name)
        assert rec["executor"]["fell_height_frac"] == frac and rec["executor"]["safety_enabled"] is False, name
        assert len(rec["trials"]) == 2 * len(rec["course"]["heights_m"]) * len(rec["course"]["trial_starts"])
    assert _record("step-record.json")["executor"]["fell_height_frac"] == 0.6


def test_one_platform_per_height_and_a_flat_stage_without_heights(tmp_path):
    text = pb.course_usda([0.06, 0.2])
    assert text.count('def Cube "Platform_') == 2 and "float3 xformOp:scale = (4.0, 2.5, 0.2)" in text
    assert "double3 xformOp:translate = (4.0, 10.0, 0.1)" in text                  # lane 2 at y = 10 m
    assert 'def Cube "Platform_' not in pb.course_usda(()) and 'def Cube "Ground"' in pb.course_usda(())
    course, manifest = pb.write_course(tmp_path / "course", [0.1], "a test")
    assert json.loads(manifest.read_text()) == {"isaac_stage": str(course), "purpose": "a test"}
    assert course.read_text() == pb.course_usda([0.1])


def test_the_step_rule_stops_at_the_first_failing_height():
    def t(h, ok, d="up"):
        return {"direction": d, "height_m": h, "success": ok}
    trials = [t(0.1, True), t(0.1, True), t(0.2, True), t(0.3, False), t(0.3, True), t(0.4, True),
              t(0.1, False, "down")]
    assert pb.step_limit(trials, "up") == (0.2, 0.3)                  # a later success never raises the limit
    assert pb.step_limit(trials, "down") == (None, 0.1)               # the lowest height failed: no limit
    assert pb.step_limit([t(0.1, True), t(0.2, True)], "up") == (0.2, None)     # censored: no trial failed
    assert pb.step_limit([], "up") == (None, None)


def test_the_success_rule():
    target = 0.2
    assert pb.trial_success("done", 0.8, 0.2, target, 0)
    assert not pb.trial_success("done", 0.79, 0.2, target, 0)                      # not far enough past the edge
    assert pb.trial_success("done", 1.0, 0.23, target, 0) and not pb.trial_success("done", 1.0, 0.231, target, 0)
    assert not pb.trial_success("fell", 1.0, 0.2, target, 0)
    assert not pb.trial_success("done", 1.0, 0.2, target, 1)                        # rescued
    assert not pb.trial_success("done", 1.0, None, target, 0) and not pb.trial_success(None, None, None, target, 0)
    with pytest.raises(ValueError):
        pb.trial_target("sideways", 0.1)


def test_arguments_and_the_probe_configuration():
    a = pb.parse_args(["out", "--body", "isolation_point", "--heights", "0.1,0.2", "--starts", "1.5:0,1.2:-5",
                       "--directions", "up", "--fell-height-frac", "0"])
    assert (a.body, a.heights, a.starts, a.directions) == ("isolation_point", [0.1, 0.2], [(1.5, 0.0), (1.2, -5.0)],
                                                           ["up"])
    assert pb.parse_args(["out"]).body == pb.DEFAULT_PROBE_BODY == "go2"
    for bad in (["out", "--directions", "left"], ["out", "--heights", "0.2,0.1"], ["out", "--body", "no_such_body"]):
        with pytest.raises(SystemExit):
            pb.parse_args(bad)
    cfg = pb.probe_config(0.0)
    assert not cfg.executor.safety_enabled and not cfg.odom_noise.enabled and cfg.executor.fell_height_frac == 0.0
    assert pb.probe_config(None).executor.fell_height_frac > 0                      # the harness's own rule


def test_only_a_body_with_its_own_links_has_link_geometry():
    assert pb.has_link_geometry(KinematicBackend())
    assert not pb.has_link_geometry(CpuCarrierBackend(BoxWorld(), load_config(DEFAULT_CONFIG)["params"]))


def test_a_record_names_a_bodys_checked_robot_asset_and_none_for_a_body_without_a_robot():
    """A carrier body loads no robot: its record names none, and its config identifies it. A body with its own links
    must have the checked local copy of its asset."""
    carrier = CpuCarrierBackend(BoxWorld(), load_config(DEFAULT_CONFIG)["params"])
    assert pb.robot_identity(carrier, carrier.describe()) == dict.fromkeys(
        ("robot_usd", "robot_usd_sha256", "robot_mass_kg", "policy", "policy_sha256"))
    links = KinematicBackend()
    with pytest.raises(RuntimeError, match="not the checked local copy"):
        pb.robot_identity(links, links.describe())
    with pytest.raises(RuntimeError, match="not the checked local copy"):
        pb.robot_identity(links, {"robot_usd": {"used": "s3", "sha256": "a" * 64}})
    assert pb.robot_identity(links, {"robot_usd": {"used": "local", "sha256": "a" * 64, "requested": "go2.usd"},
                                     "robot_mass_kg": 15.0, "policy": "model.pt", "policy_sha256": "b" * 64}) == {
        "robot_usd": "go2.usd", "robot_usd_sha256": "a" * 64, "robot_mass_kg": 15.0, "policy": "model.pt",
        "policy_sha256": "b" * 64}


def test_the_probe_refuses_a_wrong_body_config_before_anything_is_written(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(gpu.LOCK_ENV, str(tmp_path / "gpu.lock"))
    out = tmp_path / "out"
    assert pb.main([str(out), "--body", "go2", "--body-config", str(tmp_path / "x.json")]) == 2
    assert "takes no --body-config" in capsys.readouterr().err
    assert pb.main([str(out), "--body", "point", "--body-config", str(tmp_path / "missing.json")]) == 2
    assert "FileNotFoundError" in capsys.readouterr().err
    assert not out.exists() and not (tmp_path / "gpu.lock").exists()           # nothing written, the lock untouched


def test_a_body_a_plug_in_registers_can_be_probed(isaac_stand_in, monkeypatch):
    """``--plugin`` imports its module before ``--body`` is read, so the plug-in's body is a choice; the module and its
    sha256 go into the records' identity. Without the plug-in the body is no choice."""
    from mapnav_eval.testing import forget_isaac_stand_in
    monkeypatch.syspath_prepend(os.environ["PYTHONPATH"])                 # the plug-in, importable in this process
    try:
        a = pb.parse_args(["out", *isaac_stand_in, "--skip-geometry"])
        assert a.body == "test_isaac_stand_in" and [p["module"] for p in a.plugins] == ["isaac_stand_in"]
        assert len(a.plugins[0]["sha256"]) == 64
    finally:                                                             # no plug-in body left for the other tests
        forget_isaac_stand_in()
    assert pb.parse_args(["out"]).plugins == []
    with pytest.raises(SystemExit):
        pb.parse_args(["out", "--body", "test_isaac_stand_in"])


def test_a_plug_in_that_cannot_be_imported_refuses_the_probe(tmp_path, monkeypatch, capsys):
    monkeypatch.setenv(gpu.LOCK_ENV, str(tmp_path / "gpu.lock"))
    out = tmp_path / "out"
    assert pb.main([str(out), "--plugin", "no_such_plugin_module_anywhere"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: --plugin plugin.import_failed: no_such_plugin_module_anywhere: ") and err.count("\n") == 1
    assert not out.exists() and not (tmp_path / "gpu.lock").exists()           # nothing written, the lock untouched


def test_a_busy_gpu_refuses_the_probe_before_isaac_starts(tmp_path, monkeypatch):
    """The probe in its own process (a descriptor of this one would count as inherited), on the package under test,
    while this one holds the lock."""
    import mapnav_eval
    lock = tmp_path / "gpu.lock"
    monkeypatch.setenv(gpu.LOCK_ENV, str(lock))
    monkeypatch.delenv(gpu.LOCK_FD_ENV, raising=False)
    out = tmp_path / "out"
    with gpu.Hold(lock, {"run_id": "other_job"}, log=lambda s: None):
        r = subprocess.run([sys.executable, "-B", "-m", "mapnav_eval.sim.isaac.probe_body", str(out)], cwd=tmp_path,
                           env=dict(os.environ, PYTHONPATH=str(Path(mapnav_eval.__file__).resolve().parents[1])),
                           capture_output=True, text=True, timeout=120)
    assert r.returncode == gpu.EXIT_BUSY and "other_job" in r.stderr, r.stderr
    assert not out.exists()
