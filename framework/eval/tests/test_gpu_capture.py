"""The capture-lag fix (GPU, Isaac; ``pytest -m gpu``; never run by default): every frame captured right after a motion
is rendered at the NEW pose. Runs ``scripts/capture_lag_check.py`` with the Isaac env's python under a GPU ``Hold``: for
EVERY rig camera after a clockwise and a counter-clockwise 90 deg turn and after a 1.5 m walk, (a) the frame's
render-time pose stamp equals the placement from the true post-motion pose and (b) the content moved (and rotated as
the turn says); the method path (``capture_views`` after a turn) too; the depth the walk's stop reads, after the walk.

Needs this machine's Isaac Sim env (``MAPNAV_ISAAC_PYTHON``), its Go2 asset (``MAPNAV_GO2_USD``) and area C's
transplant manifest (``MAPNAV_AREA_MANIFEST``, the script's ``--manifest``)."""
import json
import os
import subprocess
from pathlib import Path

import pytest

from mapnav_eval import paths
from mapnav_eval.sim.gpu import Hold, lock_path

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = os.environ.get("MAPNAV_AREA_MANIFEST")
MISSING = [name for name, ok in (
    ("MAPNAV_ISAAC_PYTHON", bool(paths.ISAAC_PYTHON) and os.path.exists(paths.ISAAC_PYTHON or "")),
    ("MAPNAV_GO2_USD", bool(paths.GO2_USD) and os.path.isfile(paths.GO2_USD or "")),
    ("MAPNAV_AREA_MANIFEST", bool(MANIFEST) and os.path.isfile(MANIFEST or "")))
    if not ok]


@pytest.mark.gpu
@pytest.mark.skipif(bool(MISSING), reason="needs the GPU and an Isaac Sim env; not set or not found: "
                                          + ", ".join(MISSING))
def test_a_capture_after_a_turn_or_a_walk_is_rendered_at_the_new_pose(tmp_path):
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES", PYTHONPATH=str(ROOT / "src"))
    with Hold(lock_path(), {"what": "capture-lag check (pytest -m gpu)"}) as hold:     # GpuBusy at once when held
        res = subprocess.run(["timeout", "1500", paths.ISAAC_PYTHON, "-u", str(ROOT / "scripts" / "capture_lag_check.py"),
                              "--manifest", MANIFEST, "--out", str(tmp_path)], cwd=str(ROOT / "src"),
                             env={**env, **hold.env()}, pass_fds=(hold.fd,), capture_output=True, text=True)
    rep = json.loads((tmp_path / "capture_lag.json").read_text())
    assert rep["ok"], res.stdout[-3000:]
    for chk in rep["checks"]:
        for cam, r in chk["cameras"].items():
            assert r["stamp_ok"] and r["moved"], (chk["label"], cam, r)
            if "rotated" in r:
                assert r["rotated"], (chk["label"], cam, r)
    assert all(rep["capture_views_after_turn"]["stamps_ok"]) and rep["walk_stop_depth_moved"]
