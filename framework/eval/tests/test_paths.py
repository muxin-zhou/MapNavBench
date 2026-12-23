"""The paths the harness needs (``mapnav_eval.paths``): no machine defaults. The repository root comes from the
package location (the nearest folder above its ``src`` folder marked as the root: a ``pyproject.toml`` holding
``[tool.mapnav]``) or ``MAPNAV_REPO``; the Isaac
env's python and the Go2 asset only from ``MAPNAV_ISAAC_PYTHON`` / ``MAPNAV_GO2_USD`` (None when unset, and what needs
them refuses); the Go2 policy from ``MAPNAV_GO2_POLICY``, else the repository's copy. Subprocesses read a fresh import
with every MAPNAV_* variable removed. CPU only."""
import dataclasses
import hashlib
import json
import os
import shutil
import subprocess
import sys
from pathlib import Path

import pytest

from mapnav_eval import paths
from mapnav_eval.sim import SimRefused, launch_server
from mapnav_eval.sim.assets import AssetMissing, resolve_go2_asset
from mapnav_eval.sim.params import RobotConfig

SRC = Path(paths.__file__).resolve().parents[1]
ROOT = next(p for p in SRC.parents if paths.is_repo_root(p))           # <repo>/framework/eval/src -> <repo>
PRINT = ("import json, mapnav_eval.paths as p; from mapnav_eval.sim.params import RobotConfig; "
         "from mapnav_eval.sim import launch; r = RobotConfig(); "
         "print(json.dumps({'d': p.as_dict(), 'repo': None if p.REPO is None else str(p.REPO), "
         "'robot': [r.policy_path, r.go2_usd], 'isaac': launch.ISAAC_PYTHON, "
         "'old': [n for n in ('DESKTOP1', 'MONOREPO_ROOT', 'MAP_REPO') if hasattr(p, n)]}))")


def _run(code, src=SRC, env=None):
    e = {k: v for k, v in os.environ.items() if not k.startswith("MAPNAV_")}
    e.update(env or {})
    e["PYTHONPATH"] = str(src)
    e["PYTHONDONTWRITEBYTECODE"] = "1"
    out = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=e, cwd="/")
    assert out.returncode == 0, out.stderr
    return json.loads(out.stdout.strip().splitlines()[-1])


def test_no_machine_defaults():
    r = _run(PRINT)
    d = r["d"]["paths"]
    assert (SRC / "mapnav_eval" / "score" / "warp_model.py").is_file() and ROOT in SRC.parents
    assert r["repo"] == str(ROOT) and d["MAPNAV_REPO"] == {"value": str(ROOT), "source": "the root this package sits in"}
    assert r["isaac"] is None and d["MAPNAV_ISAAC_PYTHON"] == {"value": None, "source": "not set"}
    assert r["robot"][1] is None and d["MAPNAV_GO2_USD"] == {"value": None, "source": "not set"}
    assert r["old"] == []
    if not (ROOT / paths.REPO_POLICY).is_file():              # no copy in this release: none is named
        assert r["robot"][0] is None and d["MAPNAV_GO2_POLICY"] == {"value": None, "source": "not set"}


@pytest.mark.skipif(not (ROOT / paths.REPO_POLICY).is_file(), reason=paths.POLICY_NOT_IN_RELEASE)
def test_the_policy_defaults_to_the_repository_s_copy():
    r = _run(PRINT)
    d = r["d"]["paths"]
    assert r["robot"][0] == str(ROOT / paths.REPO_POLICY) == d["MAPNAV_GO2_POLICY"]["value"]
    assert d["MAPNAV_GO2_POLICY"]["source"] == "the repository's copy"


def test_without_the_machine_paths_the_server_and_the_go2_asset_are_refused(tmp_path):
    code = ("import json; from mapnav_eval.sim import SimRefused, launch_server; "
            "from mapnav_eval.sim.assets import AssetMissing, resolve_go2_asset; "
            "from mapnav_eval.sim.params import RobotConfig\n"
            "out = {}\n"
            "try:\n launch_server(['--backend', 'kinematic'], gpu_lock=None)\nexcept SimRefused as e:\n"
            " out['server'] = [str(e), e.exit_status]\n"
            "try:\n resolve_go2_asset(RobotConfig())\nexcept AssetMissing as e:\n out['go2'] = str(e)\n"
            "print(json.dumps(out))")
    r = _run(code)
    from mapnav_eval.sim.launch import EXIT_SERVER_REFUSED
    assert "MAPNAV_ISAAC_PYTHON" in r["server"][0] and r["server"][1] == EXIT_SERVER_REFUSED
    assert "MAPNAV_GO2_USD" in r["go2"]
    with pytest.raises(SimRefused, match="MAPNAV_ISAAC_PYTHON"):           # in this process too: no python, no server
        launch_server(["--backend", "kinematic"], python=None, gpu_lock=None, log_path=str(tmp_path / "srv.log"))
    with pytest.raises(AssetMissing, match="MAPNAV_GO2_USD"):
        resolve_go2_asset(dataclasses.replace(RobotConfig(), go2_usd=None))


def test_every_path_follows_its_environment_variable(tmp_path):
    env = {"MAPNAV_REPO": str(tmp_path / "m"), "MAPNAV_ISAAC_PYTHON": "/opt/isaac/python.sh",
           "MAPNAV_GO2_USD": "/data/go2.usd", "MAPNAV_GO2_POLICY": "/data/model_2298.pt"}
    r = _run(PRINT, env=env)
    assert all(v["source"] == "environment" for v in r["d"]["paths"].values())
    assert r["repo"] == env["MAPNAV_REPO"] and r["isaac"] == env["MAPNAV_ISAAC_PYTHON"]
    assert r["robot"] == [env["MAPNAV_GO2_POLICY"], env["MAPNAV_GO2_USD"]]


def test_the_repository_layout_is_detected(tmp_path):
    root = tmp_path / "repo"
    pkg = root / "framework" / "eval" / "src" / "mapnav_eval"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    shutil.copyfile(paths.__file__, pkg / "paths.py")
    shutil.copyfile(paths.Path(paths.__file__).with_name("root.py"), pkg / "root.py")    # its one root finder
    code = ("import json, mapnav_eval.paths as p\ntry:\n p.require_repo(); refused = None\n"
            "except RuntimeError as e:\n refused = str(e)\nprint(json.dumps({**p.as_dict(), 'refused': refused}))")
    r = _run(code, src=pkg.parent)
    assert r["paths"]["MAPNAV_REPO"] == {"value": None, "source": "not set"}         # no marker: no repository
    assert "MAPNAV_REPO" in r["refused"]
    (root / "framework" / "eval" / "warp.py").write_text("")                      # the warp alone (the old layout's
    (root / "eval").mkdir()                                                         # sign) marks no root
    (root / "eval" / "warp.py").write_text("")
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n")             # nor a pyproject without the table
    r = _run(code, src=pkg.parent)
    assert r["paths"]["MAPNAV_REPO"] == {"value": None, "source": "not set"}
    (root / "pyproject.toml").write_text("[tool.pytest.ini_options]\n\n[tool.mapnav]\n")
    r = _run(code, src=pkg.parent)
    assert r["paths"]["MAPNAV_REPO"] == {"value": str(root), "source": "the root this package sits in"}
    assert r["refused"] is None
    assert r["paths"]["MAPNAV_GO2_POLICY"] == {"value": None, "source": "not set"}   # no copy in the repository
    pol = root / paths.REPO_POLICY
    pol.parent.mkdir(parents=True)
    pol.write_bytes(b"policy")
    r = _run(code, src=pkg.parent)
    assert r["paths"]["MAPNAV_GO2_POLICY"] == {"value": str(pol), "source": "the repository's copy"}
    r = _run(code, src=pkg.parent, env={"MAPNAV_REPO": "/elsewhere"})              # the variable still wins
    assert r["paths"]["MAPNAV_REPO"] == {"value": "/elsewhere", "source": "environment"}


def test_go2_asset_resolver(tmp_path):
    rc = RobotConfig()
    asset = tmp_path / "go2" / "go2.usd"
    asset.parent.mkdir()
    asset.write_bytes(b"#usda 1.0\n")
    sha = hashlib.sha256(asset.read_bytes()).hexdigest()
    local = dataclasses.replace(rc, go2_usd=str(asset), go2_usd_sha256=sha)
    path, info = resolve_go2_asset(local)
    assert path == str(asset) and info["used"] == "local" and info["sha256"] == sha
    (asset.parent / "body.usd").write_bytes(b"body")                       # its MANIFEST.tsv: every file, its sha256
    man = asset.parent / "MANIFEST.tsv"
    man.write_text("file\tsha256\tsource\n" f"body.usd\t{hashlib.sha256(b'body').hexdigest()}\thttps://x/body.usd\n"
                   "Materials/base.mdl\tbuiltin\t-\n")
    assert resolve_go2_asset(local)[1]["manifest"] == str(man)
    (asset.parent / "body.usd").write_bytes(b"changed")
    with pytest.raises(AssetMissing, match="incomplete or changed"):
        resolve_go2_asset(local)
    missing = dataclasses.replace(rc, go2_usd=str(tmp_path / "nope" / "go2.usd"))
    with pytest.raises(AssetMissing, match="local Go2 asset missing"):                # no download in its place
        resolve_go2_asset(missing)
    bad = tmp_path / "go2.usd"
    bad.write_bytes(b"not the asset")
    with pytest.raises(AssetMissing):                                      # not the pinned sha256
        resolve_go2_asset(dataclasses.replace(rc, go2_usd=str(bad)))
    with pytest.raises(AssetMissing, match="URL"):
        resolve_go2_asset(dataclasses.replace(rc, go2_usd="https://example.org/go2.usd"))


@pytest.mark.skipif(not (paths.GO2_USD and os.path.isfile(paths.GO2_USD)),
                    reason="needs this machine's Go2 asset: set MAPNAV_GO2_USD to its local copy")
def test_this_machines_go2_asset_is_the_pinned_one():
    path, info = resolve_go2_asset(RobotConfig())
    assert path == paths.GO2_USD and info["used"] == "local" and info["sha256"] == RobotConfig().go2_usd_sha256
