"""The spawn pre-check of every start of an episode file (``mapnav_eval.spawn_precheck``, a CLI): the pass/fail list
with each start's ground height, candidates and stance verification; its Isaac branch (the GPU hold, a refusal in one
line) on the Isaac stand-in plug-in (``conftest.isaac_stand_in``). CPU only. The pre-check's work folder goes under each
test's own folder (``tempfile``), never the shared /tmp."""
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest

import mapnav_eval
from mapnav_eval import spawn_precheck
from mapnav_eval.sim import client, gpu, launch

WORLD = {"boxes": [{"xmin": 60, "xmax": 64, "ymin": -1, "ymax": 1, "zmin": 0.3, "zmax": 1.5}],
         "surfaces": [{"xmin": -5, "xmax": 5, "ymin": -5, "ymax": 5, "z": 0.5}]}


def _episodes(tmp_path):
    rows = [{"schema_version": "wg-episodes-1", "episode_id": "area_T-L1-dev-0001", "area": "area_T",
             "start": {"x": 0.0, "y": 0.0, "yaw_deg": 10.0, "pixel_rc": [1, 2], "class": 2, "on_legal_ground": True}},
            {"schema_version": "wg-episodes-1", "episode_id": "area_T-L1-dev-0002", "area": "area_T",
             "start": {"x": 20.0, "y": 0.0, "yaw_deg": 0.0}},
            {"schema_version": "wg-episodes-1", "episode_id": "area_T-L1-dev-0003", "area": "area_T",
             "start": {"x": 62.0, "y": 0.0, "yaw_deg": 0.0}}]                  # under a car: fails
    p = tmp_path / "episodes.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


@pytest.fixture
def work_root(tmp_path, monkeypatch):
    """The pre-check's temporary work folder lands here (this process's ``tempfile``)."""
    root = tmp_path / "tmp"
    root.mkdir()
    monkeypatch.setattr(tempfile, "tempdir", str(root))
    return root


def test_precheck_cli_writes_the_pass_fail_list(tmp_path, work_root):
    ep = _episodes(tmp_path)
    w = tmp_path / "world.json"
    w.write_text(json.dumps(WORLD))
    out = tmp_path / "precheck.json"
    rc = spawn_precheck.main(["--episodes", str(ep), "--backend", "kinematic", "--kinematic-world", str(w),
                              "--out", str(out)])                 # a kinematic server takes no GPU lock
    doc = json.loads(out.read_text())
    assert rc == 1 and doc["schema_version"] == "mapnav-spawn-precheck-1" and (doc["n"], doc["n_pass"]) == (3, 2)
    r = {x["episode_id"]: x for x in doc["results"]}
    assert r["area_T-L1-dev-0001"]["pass"] and r["area_T-L1-dev-0001"]["z_ground"] == 0.5
    assert r["area_T-L1-dev-0001"]["start_hash"] == spawn_precheck.start_hash(0.0, 0.0, 10.0, None)
    assert len(r["area_T-L1-dev-0001"]["candidates"]) == 2 and r["area_T-L1-dev-0001"]["verification"]["ok"]
    assert not r["area_T-L1-dev-0003"]["pass"] and r["area_T-L1-dev-0003"]["z_ground"] is None
    assert doc["loaded_identity"]["stage_sha256"] and doc["episode_file"]["schema_version"] == "wg-episodes-1"
    assert doc["harness"]["commit"] and len(doc["spawn_code_sha256"]) == 64
    assert spawn_precheck.load(out).lookup(0.0, 0.0, 10.0)["pass"]
    assert doc["body"]["name"] == "go2" and doc["body"]["backend_name"] == "kinematic" and doc["plugins"] == []
    work = [d for d in work_root.iterdir() if d.name.startswith("mapnav_precheck_")]
    assert len(work) == 1 and (work[0] / "server.log").exists()                 # the server's log, in the work folder


def _flat_episodes(tmp_path):
    rows = [{"episode_id": f"area_T-L1-dev-{k:04d}", "area": "area_T", "start": {"x": 5.0 * k, "y": 0.0, "yaw_deg": 0.0}}
            for k in (1, 2)]
    p = tmp_path / "flat.jsonl"
    p.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return p


def _precheck_process(tmp_path, lock, args):
    """The pre-check in its own process (a descriptor of this one would count as inherited) on the package under
    test, with the stand-in plug-in importable and MAPNAV_ISAAC_PYTHON this Python (the stand-in server runs no Isaac
    Sim); its temporary folder under tmp_path."""
    work = tmp_path / "tmp"
    work.mkdir(exist_ok=True)
    env = {k: v for k, v in os.environ.items() if k != gpu.LOCK_FD_ENV}
    env.update(PYTHONPATH=os.pathsep.join([str(Path(mapnav_eval.__file__).resolve().parents[1]),
                                           os.environ["PYTHONPATH"]]),
               MAPNAV_GPU_LOCK=str(lock), MAPNAV_ISAAC_PYTHON=sys.executable, TMPDIR=str(work),
               PYTHONDONTWRITEBYTECODE="1")
    return subprocess.run([sys.executable, "-B", "-m", "mapnav_eval.spawn_precheck", *args], cwd=tmp_path, env=env,
                          capture_output=True, text=True, timeout=120), work


def test_a_held_gpu_lock_refuses_the_isaac_precheck_in_one_line(tmp_path, isaac_stand_in):
    """Exit 75 and one line naming the holder, before anything is written: no work folder, no output, no server."""
    lock, out = tmp_path / "gpu.lock", tmp_path / "precheck.json"
    with gpu.Hold(lock, {"run_id": "other_job"}, log=lambda s: None):
        r, work = _precheck_process(tmp_path, lock, ["--episodes", str(_flat_episodes(tmp_path)), "--out", str(out),
                                                     *isaac_stand_in])
    assert r.returncode == gpu.EXIT_BUSY, r.stderr
    assert r.stderr.startswith("refused: ") and r.stderr.count("\n") == 1 and "other_job" in r.stderr
    assert "Traceback" not in r.stderr and not out.exists() and not list(work.iterdir())


def test_a_server_that_refuses_its_configuration_is_refused_in_one_line(tmp_path, isaac_stand_in):
    """The lock is free, the hold is taken and the server starts, then refuses (a plug-in it cannot import): exit 2,
    one line naming the server log, which holds the server's reason; no output."""
    lock, out = tmp_path / "gpu.lock", tmp_path / "precheck.json"
    r, work = _precheck_process(tmp_path, lock, ["--episodes", str(_flat_episodes(tmp_path)), "--out", str(out),
                                                 *isaac_stand_in, "--plugin", "no_such_plugin_module_anywhere"])
    assert r.returncode == 2, r.stderr
    assert r.stderr.startswith("refused: ") and r.stderr.count("\n") == 1 and "refused its configuration" in r.stderr
    assert "Traceback" not in r.stderr and not out.exists()
    logs = list(work.glob("mapnav_precheck_*/server.log"))
    assert len(logs) == 1 and str(logs[0]) in r.stderr and "no_such_plugin_module_anywhere" in logs[0].read_text()


def test_the_isaac_precheck_holds_the_lock_and_checks_a_plug_in_body(tmp_path, monkeypatch, work_root,
                                                                     isaac_stand_in):
    """The Isaac branch end to end on the stand-in: the hold is taken (the lock is busy while the server runs) and
    handed to the server, the plug-in's body is the one checked and recorded, and the lock is free afterwards."""
    lock, out = tmp_path / "gpu.lock", tmp_path / "precheck.json"
    monkeypatch.setenv(gpu.LOCK_ENV, str(lock))
    monkeypatch.delenv(gpu.LOCK_FD_ENV, raising=False)
    monkeypatch.setattr(launch, "ISAAC_PYTHON", sys.executable)
    seen = {}
    real_reset = client.SimClient.reset

    def free(path) -> bool:
        fd = gpu.try_lock(path)
        if fd is not None:
            os.close(fd)
        return fd is not None

    def reset(self, *args, **kwargs):
        seen.setdefault("lock_busy", not free(lock))
        return real_reset(self, *args, **kwargs)
    monkeypatch.setattr(client.SimClient, "reset", reset)
    assert spawn_precheck.main(["--episodes", str(_flat_episodes(tmp_path)), "--out", str(out), *isaac_stand_in]) == 0
    doc = json.loads(out.read_text())
    assert doc["backend"] == "isaac" and (doc["n"], doc["n_pass"]) == (2, 2) and seen["lock_busy"] is True
    assert doc["body"]["name"] == doc["body"]["backend_name"] == "test_isaac_stand_in"
    assert [p["module"] for p in doc["plugins"]] == ["isaac_stand_in"] and len(doc["plugins"][0]["sha256"]) == 64
    assert free(lock)                                                          # released with the server


def test_a_precheck_of_a_body_with_a_policy_says_it_differs_from_a_server_with_none():
    """A body with no policy loaded (the point carrier) reports null; a file made with one is named as differing."""
    doc = {"schema_version": spawn_precheck.SCHEMA_VERSION, "results": [],
           "loaded_identity": {"stage_sha256": "a" * 64, "policy_sha256": "1c" * 32}}
    precheck = spawn_precheck.Precheck(doc)
    loaded = {"stage_sha256": "a" * 64, "policy_sha256": None}
    assert precheck.summary(loaded)["identity_differs_from_loaded"] == ["policy_sha256"]
    doc["loaded_identity"]["policy_sha256"] = None
    assert precheck.summary(loaded)["identity_differs_from_loaded"] == []


def test_read_episodes_formats(tmp_path):
    one = {"episode_id": "x", "area": "a", "start": {"x": 1, "y": 2, "yaw_deg": 3}}
    (tmp_path / "list.json").write_text(json.dumps([one]))
    (tmp_path / "doc.json").write_text(json.dumps({"episodes": [one]}))
    for f in ("list.json", "doc.json"):
        assert spawn_precheck.read_episodes(tmp_path / f)[0]["z"] is None
    (tmp_path / "bad.jsonl").write_text(json.dumps({"episode_id": "y", "start": {"x": 1}}) + "\n")
    with pytest.raises(ValueError):
        spawn_precheck.read_episodes(tmp_path / "bad.jsonl")
