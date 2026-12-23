"""./mapnav isaac-trial: the harness's Isaac trial with this machine's paths (no Isaac here: the command and refusals)."""
import os
from pathlib import Path

from mapnav_eval.sim import gpu
from mapnav_runner import isaac_trial, machine as machine_mod
from mapnav_runner.exits import EXIT_FAILED, EXIT_REFUSED
from mapnav_runner.__main__ import main
from mapnav_runner.paths import EVAL_SRC, REPO


def test_the_trial_command_and_its_environment(tmp_path):
    m = machine_mod.Machine(isaac_python=Path("/isaac/python"), area_manifests={"C": Path("/stage/C/manifest.json")},
                            go2_usd=Path("/assets/go2.usd"))
    assert isaac_trial.command(m, "smoke", tmp_path, ["--walk-m", "2"]) == [
        "/isaac/python", "-u", "-m", "mapnav_eval.sim.isaac.trial", "--plan", "smoke",
        "--manifest", "/stage/C/manifest.json", "--out", str(tmp_path), "--walk-m", "2"]
    env = isaac_trial.environment(m, base={"HOME": "/h"})
    from mapnav_eval.paths import REPO_POLICY
    assert env["PYTHONPATH"] == str(EVAL_SRC) and env["MAPNAV_GO2_POLICY"] == str(REPO / REPO_POLICY)
    assert env["MAPNAV_GO2_USD"] == "/assets/go2.usd" and env["HOME"] == "/h"
    assert env["PYTHONDONTWRITEBYTECODE"] == "1"          # the Isaac job writes no bytecode into this checkout


def test_a_machine_without_isaac_is_refused_before_anything_starts(tmp_path, capsys):
    m = machine_mod.Machine(experiments=tmp_path / "experiments", scene_store=tmp_path / "store")
    lines = []
    assert isaac_trial.run(m, "smoke", log=lines.append) == EXIT_REFUSED
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and "isaac_python is not set" in err and "area C has no Isaac stage" in err
    assert not (tmp_path / "experiments").exists()


def test_the_cli_passes_the_arguments_after_the_separator(monkeypatch, tmp_path):
    seen = {}
    monkeypatch.setattr(isaac_trial, "run", lambda machine, plan, **kw: seen.update(plan=plan, **kw) or 0)
    monkeypatch.setenv("MAPNAV_MACHINE", str(tmp_path / "absent.json"))
    profile = tmp_path / "machine.json"
    profile.write_text("{}")
    assert main(["isaac-trial", "--plan", "executor", "--machine", str(profile), "--", "--turns", "90", "-90"]) == 0
    assert seen["plan"] == "executor" and seen["extra"] == ["--turns", "90", "-90"] and seen["wait_gpu_s"] == 0.0


def test_the_trial_inherits_the_runs_gpu_lock(tmp_path, monkeypatch):
    """The trial's own server_lock finds the lock through the file and descriptor the runner hands it."""
    for name in ("isaac", "manifest.json", "go2.usd"):
        (tmp_path / name).write_text("")
    m = machine_mod.Machine(isaac_python=tmp_path / "isaac", area_manifests={"C": tmp_path / "manifest.json"},
                            go2_usd=tmp_path / "go2.usd", experiments=tmp_path / "experiments",
                            gpu_lock=tmp_path / "gpu.lock")
    seen = {}

    class Trial:
        pid = 4242

        def __init__(self, cmd, **kw):
            seen.update(kw)
            fd = gpu.try_lock(m.lock_path())
            seen["held"] = fd is None                    # the runner holds the lock while the trial runs
            if fd is not None:
                os.close(fd)

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(isaac_trial.subprocess, "Popen", Trial)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)   # the suite's own setting never stands in for it
    assert isaac_trial.run(m, "smoke", out=tmp_path / "out", log=lambda s: None) == EXIT_FAILED  # no summary
    assert seen["held"] and len(seen["pass_fds"]) == 1
    assert seen["env"][gpu.LOCK_ENV] == str(tmp_path / "gpu.lock")
    assert seen["env"][gpu.LOCK_FD_ENV] == str(seen["pass_fds"][0])
    assert seen["env"]["PYTHONDONTWRITEBYTECODE"] == "1"



def test_a_busy_gpu_refuses_the_trial_before_anything_starts(tmp_path, monkeypatch, capsys):
    for name in ("isaac", "manifest.json", "go2.usd"):
        (tmp_path / name).write_text("")
    m = machine_mod.Machine(isaac_python=tmp_path / "isaac", area_manifests={"C": tmp_path / "manifest.json"},
                            go2_usd=tmp_path / "go2.usd", experiments=tmp_path / "experiments",
                            gpu_lock=tmp_path / "gpu.lock")
    monkeypatch.setattr(isaac_trial.subprocess, "Popen", lambda *a, **k: (_ for _ in ()).throw(
        AssertionError("the trial was started")))
    with gpu.Hold(m.lock_path(), {"run_id": "other_job"}, log=lambda s: None):
        assert isaac_trial.run(m, "smoke", log=lambda s: None) == gpu.EXIT_BUSY
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and "other_job" in err and err.count("\n") == 1, err
    assert not m.experiments.exists()                              # no run folder
