"""A failed spawn through the runner's start check (round 3 T20): the server's tokenless reset answers the public
failure (``mapnav_eval.sim.public.spawn_failed``), and the start check raises the evaluation side's full one from the
truth (``EvalChannel.spawn_failure``): its own type (``SpawnFailed``, or ``SpawnDrift`` when the start passed the spawn
pre-check), message and measurements, classified as an in-process reset's is. A real kinematic server, no method: not
a trip. CPU only."""
import json
import sys
from types import SimpleNamespace

import pytest

from mapnav_eval.episode_end import SpawnDrift, SpawnFailed, failure_class_of
from mapnav_eval.sim import BackendSim, launch_server
from mapnav_eval.sim.kinematic import KinematicBackend, KinematicWorld, Surface
from mapnav_eval.sim.public import SPAWN_FAILED_MSG
from mapnav_eval.spawn_precheck import SCHEMA_VERSION, start_hash
from mapnav_runner.start_check import start_check

# A paving at z 0.5 over the ground; the start's explicit height is the ground's, under it: the stance check fails.
START = {"x": 10.0, "y": 0.0, "yaw_deg": 0.0, "z": 0.0}
PAVING = {"xmin": 0, "xmax": 20, "ymin": -10, "ymax": 10, "z": 0.5}


def _in_process(tmp_path):
    """The failure an in-process reset raises: the full one, as every reset raised it before T20."""
    from mapnav_eval.sim import Pose2D
    sim = BackendSim(KinematicBackend(KinematicWorld(surfaces=[Surface(**PAVING)])), runs_root=tmp_path / "ip")
    with pytest.raises(SpawnFailed) as caught:
        sim.reset(Pose2D(**START), seed=1, run_id="ip")
    return caught.value


def _start_check(tmp_path, name, precheck=None):
    d = tmp_path / name
    d.mkdir()
    (d / "world.json").write_text(json.dumps({"boxes": [], "surfaces": [PAVING]}))
    (d / "starts.json").write_text(json.dumps({"initial": START}))
    args = ["--backend", "kinematic", "--kinematic-world", str(d / "world.json"), "--start-table",
            str(d / "starts.json"), "--runs-root", str(d / "runs"), "--eval-dir", str(d / "eval"), "--no-save-frames"]
    if precheck:
        (d / "precheck.json").write_text(json.dumps({"schema_version": SCHEMA_VERSION, "n": 1, "n_pass": 1,
                                                      "results": [{"start_hash": start_hash(**START), "pass": True}]}))
        args += ["--spawn-precheck", str(d / "precheck.json")]
    h = launch_server(args, python=sys.executable, log_path=str(d / "server.log"), ready_timeout_s=120)
    ep = SimpleNamespace(spec=SimpleNamespace(run_name="r"), report={}, truth=d / "truth", server=h,
                         row={"public": {"seed": 1}})
    try:
        told = h.client()                                # the control: the tokenless reset's own answer
        with pytest.raises(SpawnFailed) as public:
            told.reset("initial", seed=1, run_id="told")
        told.close()
        with pytest.raises(SpawnFailed) as caught:
            start_check(ep)
        ep.client.close()
    finally:
        assert h.stop() == 0
    return public.value, caught.value, d


def test_the_start_check_raises_the_full_spawn_failure_classified_as_before(tmp_path):
    before = _in_process(tmp_path)
    public, full, d = _start_check(tmp_path, "plain")
    assert type(public) is SpawnFailed and public.msg == SPAWN_FAILED_MSG and "verification" not in public.info
    assert type(full) is SpawnFailed and full.msg == before.msg and full.msg.startswith("spawn at the start: stance")
    assert full.info["verification"]["ok"] is False and full.info["verification"]["room_m"] == 0.5
    assert full.info == json.loads(json.dumps(before.info))
    (d / "trace").mkdir()
    assert failure_class_of(full, trace_dir=d / "trace")[0] == failure_class_of(before)[0] == "D"
    got, was = failure_class_of(full)[1], failure_class_of(before)[1]
    assert (got["type"], got["message"]) == (was["type"], was["message"]) == ("SpawnFailed", before.msg)


def test_a_start_the_pre_check_passed_is_raised_as_spawn_drift(tmp_path):
    public, full, _ = _start_check(tmp_path, "drift", precheck=True)
    assert type(public) is SpawnFailed and public.msg == SPAWN_FAILED_MSG            # the tokenless reply: no drift
    assert isinstance(full, SpawnDrift) and full.drift and "PASSED the spawn pre-check" in full.msg
    assert full.info["precheck"]["pass"] is True and len(full.info["precheck"]["file_sha256"]) == 64
    fc, evidence = failure_class_of(full)
    assert (fc, evidence["type"]) == ("D", "SpawnDrift")
