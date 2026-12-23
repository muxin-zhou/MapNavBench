"""The ./mapnav launcher runs this checkout's runner and keeps the caller's PYTHONPATH after it, so a plug-in module
on that path reaches the runner (and, through its environment, the simulator server): `./mapnav run --plugin`."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[3]


def _launch(tmp_path, built_inputs, *argv, pythonpath=None):
    experiments = tmp_path / "experiments"
    if not (experiments / "inputs" / "area_C").exists():
        shutil.copytree(built_inputs, experiments / "inputs" / "area_C")
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(experiments), "gpu_lock": str(tmp_path / "gpu.lock")}))
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env |= {"MAPNAV_PYTHON": sys.executable, "MAPNAV_MACHINE": str(profile), "PYTHONDONTWRITEBYTECODE": "1",
            "XDG_CACHE_HOME": str(tmp_path / "cache")}
    if pythonpath:
        env["PYTHONPATH"] = pythonpath
    return subprocess.run([str(ROOT / "mapnav"), *argv], env=env, cwd=tmp_path, capture_output=True, text=True,
                          timeout=300)


def test_a_plugin_on_the_callers_pythonpath_reaches_the_run(tmp_path, built_inputs):
    plugins = tmp_path / "plugins"
    plugins.mkdir()
    (plugins / "launcher_test_plugin.py").write_text('"""A plug-in that registers nothing."""\n')
    argv = ("run", "--harness", "mapgpt", "--episode", "area_C-L2-dev-0029", "--plugin", "launcher_test_plugin",
            "--model", "navigator=claude-opus-5-5")
    r = _launch(tmp_path, built_inputs, *argv, pythonpath=str(plugins))
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-3000:]
    assert json.loads(r.stdout)["spec"]["plugins"] == ["launcher_test_plugin"]
    r = _launch(tmp_path, built_inputs, *argv)                       # the control: not on the path, refused
    assert r.returncode == 2 and r.stderr.startswith("refused: --plugin plugin.import_failed: launcher_test_plugin"), r.stderr[-3000:]
