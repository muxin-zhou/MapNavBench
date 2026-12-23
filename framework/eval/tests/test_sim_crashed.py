"""A lost simulator is ``SimCrashed`` (class D) with its exit status and server log, on every path a call can take; an
error reply from a live server is a plain ``SimError`` and a refused configuration ``SimRefused`` (both class C).
CPU only: the kinematic server."""
import hashlib
import json
import pickle
import socket
import sys
import threading
from pathlib import Path

import pytest

from eval_support import AREA_RULE, CAPS
from mapnav_eval import episode_end as EE
from mapnav_eval.episode_end import failure_class_of
from mapnav_eval.run_config import RunConfig
from mapnav_eval.score import EvalChannel
from mapnav_eval.sim import SimCrashed, SimError, SimRefused, launch_server, rpc
from mapnav_eval.sim import client as SC, launch


def _kin(tmp_path):
    starts = tmp_path / "starts.json"
    starts.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    return ["--backend", "kinematic", "--start-table", str(starts), "--runs-root", str(tmp_path / "runs")]


def test_a_lost_server_is_sim_crashed_with_its_exit_status_and_an_error_reply_is_not(tmp_path):
    log = tmp_path / "srv.log"
    h = launch_server(_kin(tmp_path), python=sys.executable, gpu_lock=None, log_path=str(log), ready_timeout_s=60,
                      crash_wait_s=10)
    try:
        c = h.client()
        with pytest.raises(SimError) as ei:                        # an error REPLY from a live server: plain SimError, C
            c._c.call("eval_truth")
        assert type(ei.value) is SimError and failure_class_of(ei.value)[0] == "C"
        c.reset("s0", seed=1, run_id="crash1")
        c.walk(0.5)
        h.proc.kill()                                              # the simulator dies mid-episode
        with pytest.raises(SimCrashed) as ei:
            c.walk(1.0)
        exc = ei.value
        assert exc.exit_status == -9 and exc.log_path == str(log) and exc.phase == "episode" and exc.call == "walk"
        assert exc.failure_class == "D" and exc.run_id == "crash1" and isinstance(exc, SimError)
        assert isinstance(exc.__cause__, (ConnectionError, EOFError, OSError))
        assert "SimCrashed (class D)" in log.read_text()          # the sim log: the server's log ...
        rows = [json.loads(l) for l in open(Path(c.run_dir) / "sim_log.jsonl")]
        assert rows[-1]["op"] == "sim_crashed" and rows[-1]["exit_status"] == -9      # ... and the run's sim_log.jsonl
        assert [x["exit_status"] for x in h.crashes] == [-9]
        with pytest.raises(SimCrashed) as ei2:                     # the eval side cannot read the truth of a dead server
            EvalChannel(h).truth()
        assert ei2.value.phase == "connect" and ei2.value.exit_status == -9
        fc, ev = failure_class_of(exc, trace_dir=Path(c.run_dir), truth_dir=tmp_path / "truth" / "crash1")
        assert fc == "D" and ev["type"] == "SimCrashed" and "server exit status: -9" in ev["problems"]
        assert hashlib.sha256(Path(ev["trace_file"]).read_bytes()).hexdigest() == ev["trace_sha256"]
        truth = json.loads((tmp_path / "truth" / "crash1" / "episode_failure.json").read_text())
        assert truth["failure_class"] == "D" and truth["details"]["exit_status"] == -9 and truth["failure"] == ev
        assert EE.check_d_evidence(ev) is None
        c.close()
        assert h.stop(10) == -9                                    # stopping a dead server is not a new crash
        assert len(h.crashes) == 2
    finally:
        h.stop(10)                                                 # also when an assertion fails before the kill


def _pair():
    a, b = socket.socketpair()
    conn = SC.Connection.__new__(SC.Connection)
    conn.sock, conn.probe, conn.on_lost = a, None, None
    return conn, b


def test_the_send_and_receive_paths_raise_sim_crashed(monkeypatch):
    conn, peer = _pair()                                       # EOF on send: a broken pipe
    peer.close()
    with pytest.raises(SimCrashed) as ei:
        conn.call("turn", delta_yaw_deg=10.0)
    assert isinstance(ei.value.__cause__, BrokenPipeError) and ei.value.exit_status is None and ei.value.call == "turn"
    conn, peer = _pair()                                       # "peer closed the connection" on receive

    def read_then_close():
        rpc.recv(peer)
        peer.close()
    t = threading.Thread(target=read_then_close)
    t.start()
    with pytest.raises(SimCrashed) as ei:
        conn.call("walk", distance_m=1.0)
    t.join()
    assert isinstance(ei.value.__cause__, ConnectionError) and "peer closed the connection" in str(ei.value.__cause__)
    conn, peer = _pair()
    monkeypatch.setattr(SC.rpc, "recv", lambda sock: (_ for _ in ()).throw(EOFError("eof")))
    with pytest.raises(SimCrashed):
        conn.call("odometry")
    assert failure_class_of(ei.value)[0] == "D"


def test_startup_failures_are_sim_crashed_and_a_refused_configuration_is_not(tmp_path):
    dies = tmp_path / "dies"                                   # a server process that exits before it is ready
    dies.write_text("#!/bin/sh\nexit 3\n")
    dies.chmod(0o755)
    with pytest.raises(SimCrashed) as ei:
        launch_server(_kin(tmp_path), python=str(dies), gpu_lock=None, log_path=str(tmp_path / "a.log"),
                      ready_timeout_s=60, crash_wait_s=10)
    assert ei.value.phase == "startup" and ei.value.exit_status == 3 and "before it was ready" in str(ei.value)
    assert failure_class_of(ei.value)[0] == "D" and "SimCrashed (class D)" in (tmp_path / "a.log").read_text()
    with pytest.raises(SimRefused) as ei:                      # an argument it does not take: refused, not crashed
        launch_server(["--backend", "no-such-backend"], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "d.log"), ready_timeout_s=60)
    assert not isinstance(ei.value, SimCrashed) and ei.value.exit_status == launch.EXIT_SERVER_REFUSED
    assert failure_class_of(ei.value)[0] == "C"
    assert "invalid choice: 'no-such-backend'" in (tmp_path / "d.log").read_text()
    with pytest.raises(SimCrashed, match="not ready in time") as ei:     # not ready in time: terminated
        launch_server(_kin(tmp_path), python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "b.log"),
                      ready_timeout_s=0.0, crash_wait_s=10)
    assert ei.value.phase == "startup" and ei.value.exit_status is not None
    rcf = tmp_path / "rc.json"                                 # a comparison run without the out-of-area rule
    rcf.write_text(json.dumps(RunConfig(**CAPS, method="hm4", area_rule_sha256=AREA_RULE).to_dict()))
    with pytest.raises(SimRefused) as ei:
        launch_server(_kin(tmp_path) + ["--run-config", str(rcf)], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "c.log"), ready_timeout_s=60)
    assert not isinstance(ei.value, SimCrashed) and ei.value.exit_status == launch.EXIT_SERVER_REFUSED
    assert failure_class_of(ei.value)[0] == "C" and "out-of-area" in (tmp_path / "c.log").read_text()


def test_sim_crashed_survives_pickling():
    e = pickle.loads(pickle.dumps(SimCrashed("lost", 137, "/tmp/x.log", phase="episode", call="walk", run_id="r")))
    assert (e.exit_status, e.log_path, e.phase, e.call, e.run_id) == (137, "/tmp/x.log", "episode", "walk", "r")
