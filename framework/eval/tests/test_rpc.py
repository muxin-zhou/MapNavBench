"""SimClient <-> simulator server over a Unix socket, with the kinematic backend (CPU). The cross-env test runs the
server with the Isaac env's Python (no Kit is started) and the client here."""
import json
import math
import os
import socket
import sys
from pathlib import Path

import numpy as np
import pytest

from eval_support import AREA_RULE, CAPS
from mapnav_eval import paths
from mapnav_eval.episode_end import EpisodeEnded
from mapnav_eval.run_config import RunConfig
from mapnav_eval.score import EvalChannel
from mapnav_eval.sim import SimError, launch_server, method_view, rpc
from mapnav_eval.sim.oracle import make_oracle
from mapnav_eval.testing import small_rig_document


def test_wire_roundtrip():
    """Through ``send`` and ``recv`` on a socket pair, the paths the client and the server use."""
    obj = {"a": np.arange(6, dtype=np.uint8).reshape(2, 3), "d": np.array([[1.5, np.inf]], np.float32),
           "f": float("inf"), "n": [1, 2.5, None, "s", {"x": np.float64(2.0), "b": np.bool_(True)}]}
    a, b = socket.socketpair()
    with a, b:
        rpc.send(a, obj)
        out = rpc.recv(b)
    np.testing.assert_array_equal(out["a"], obj["a"])
    assert out["a"].dtype == np.uint8 and out["d"].dtype == np.float32 and math.isinf(out["d"][0, 1])
    assert math.isinf(out["f"]) and out["n"][4] == {"x": 2.0, "b": True}
    with pytest.raises(TypeError, match="not allowed on the wire"):
        rpc.encode({"o": np.array([object()])})


def test_recv_refuses_an_array_whose_dtype_is_not_allowed():
    """The receiving side checks the dtype of every array a header announces before it reads the array's bytes, so a
    peer that skips ``encode``'s check still cannot hand over another dtype."""
    head = json.dumps({"body": {"z": {"__nd__": 0}}, "blobs": [["complex128", [1], 16]]}).encode()
    a, b = socket.socketpair()
    with a, b:
        a.sendall(rpc.LENGTH.pack(len(head)) + head + np.zeros(1, np.complex128).tobytes())
        with pytest.raises(TypeError, match="dtype complex128 not allowed on the wire"):
            rpc.recv(b)


def _world(tmp_path):
    w = tmp_path / "world.json"
    w.write_text(json.dumps({"boxes": [{"xmin": 5, "xmax": 6, "ymin": -3, "ymax": 3, "zmin": 0, "zmax": 2}]}))
    st = tmp_path / "starts.json"
    st.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    cfg = tmp_path / "cfg.json"
    cfg.write_text(json.dumps({"rig": small_rig_document()}))
    return ["--backend", "kinematic", "--kinematic-world", str(w), "--start-table", str(st), "--config", str(cfg),
            "--runs-root", str(tmp_path / "runs")]


def _exercise(handle):
    c = handle.client()
    c.reset("s0", seed=3, run_id="rpc1")
    assert c.run_id == "rpc1"
    v = c.capture_views()
    assert [f.bearing_deg for f in v.frames] == [0.0, 90.0, 180.0, 270.0]
    assert v.frames[0].rgb.dtype == np.uint8 and v.frames[0].depth.dtype == np.float32
    assert c.turn(30).ending == "done"
    assert c.turn(-30).ending == "done"
    c.set_walk_capture(1.0)
    r = c.walk(10.0)
    assert r.ending == "blocked" and r.blocked_at_m is not None
    assert len(c.drain_walk_frames()) >= 3
    assert c.odometry().t > 0 and len(c.odometry_stream()) > 10
    rig = c.camera_rig()
    assert list(rig) == ["front_b000", "front_b090", "front_b180", "front_b270"] and rig["front_b000"][0].width == 64
    assert any(rec["op"] == "walk" for rec in c.run_log())
    # the method side cannot reach truth or oracle methods
    for m in ("eval_truth", "eval_true_pose", "oracle_true_pose", "shutdown"):
        with pytest.raises(SimError):
            c._c.call(m)
    mv = method_view(c)
    with pytest.raises(AttributeError):
        mv._c
    # the eval side can, with its token
    ev = EvalChannel(handle)
    tr = ev.truth()
    assert tr["run_id"] == "rpc1" and len(tr["trajectory"]) > 10 and tr["end_reason"] is None
    c.close()
    return tr


def test_a_reply_slower_than_the_rpc_timeout_raises(tmp_path):
    import socket
    import threading
    from mapnav_eval.sim.client import SimClient
    path = str(tmp_path / "silent.sock")
    silent = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)          # accepts, never replies
    silent.bind(path)
    silent.listen(1)
    accepted = []
    threading.Thread(target=lambda: accepted.append(silent.accept()[0]), daemon=True).start()
    client = SimClient(path, connect_timeout_s=5.0, rpc_timeout_s=0.2)
    try:
        assert client._c.sock.gettimeout() == 0.2           # fails at once, rather than hanging, without the timeout
        with pytest.raises(TimeoutError):
            client.info()
    finally:
        client.close()
        silent.close()
        for conn in accepted:
            conn.close()


def test_server_client_kinematic(tmp_path):
    h = launch_server(_world(tmp_path), python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"),
                      ready_timeout_s=60)
    try:
        _exercise(h)
        # no oracle channel was enabled for this server
        with pytest.raises(SimError):
            h._oracle_call("oracle_true_pose")
    finally:
        assert h.stop(30) == 0


def test_a_server_leaves_no_socket_or_ready_file_however_it_ends(tmp_path):
    """The server removes its socket and ready file after a shutdown request and on SIGTERM (exit status 128 + 15); a
    killed server cannot, so ``ServerHandle.stop`` removes what a dead server left."""
    import signal
    for how in ("shutdown", "sigterm", "sigkill"):
        (tmp_path / how).mkdir()
        h = launch_server(_world(tmp_path / how), python=sys.executable, gpu_lock=None,
                          log_path=str(tmp_path / how / "srv.log"), ready_timeout_s=60)
        files = [Path(h.socket_path), Path(h.socket_path + ".ready")]
        try:
            assert all(f.exists() for f in files)
            if how == "sigterm":
                h.proc.terminate()
                assert h.proc.wait(timeout=30) == 128 + signal.SIGTERM
                assert not any(f.exists() for f in files), how            # the server removed them itself
            elif how == "sigkill":
                h.proc.kill()
                h.proc.wait(timeout=30)
                assert all(f.exists() for f in files), how                 # a killed server leaves them ...
        finally:
            h.stop(30)
        assert not any(f.exists() for f in files), how                     # ... and stop() removes them


@pytest.mark.skipif(not os.path.isdir("/proc/self"), reason="reads the server's environment from /proc")
def test_the_server_gets_its_extra_environment_and_this_process_keeps_its_own(tmp_path, monkeypatch):
    monkeypatch.delenv("MAPNAV_TEST_PATH", raising=False)
    h = launch_server(_world(tmp_path), python=sys.executable, log_path=str(tmp_path / "srv.log"), ready_timeout_s=60,
                      env={"MAPNAV_TEST_PATH": "/machine/asset.usd"})
    try:
        server_env = Path(f"/proc/{h.proc.pid}/environ").read_bytes().split(b"\0")
        assert b"MAPNAV_TEST_PATH=/machine/asset.usd" in server_env and "MAPNAV_TEST_PATH" not in os.environ
    finally:
        assert h.stop(30) == 0


def test_oracle_channel_over_rpc(tmp_path):
    from mapnav_eval.sim.oracle import OracleError, SimOracleSource
    h = launch_server(_world(tmp_path), python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"),
                      ready_timeout_s=60, enable_oracle=True)
    try:
        c = h.client()
        c.reset("s0", seed=1, run_id="k1")
        w2m = lambda x, y, yaw: {"fx": 0.5 + x / 100.0, "fy": 0.5 - y / 100.0, "heading_map_deg": 90.0 - yaw}
        cfg = RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4", setting="K", oracle_channels=("start_pose",))
        log = []
        o = make_oracle(cfg, SimOracleSource(h, w2m), log.append)
        assert o.start_pose() == {"fx": 0.5, "fy": 0.5, "heading_map_deg": 90.0}
        with pytest.raises(OracleError):
            o.heading()                                  # not named in the run config
        c.walk(1.0)
        with pytest.raises(OracleError):
            o.start_pose()                               # t = 0 only
        assert any(r["op"] == "oracle_read" for r in c.run_log())
        assert [r["channel"] for r in log] == ["start_pose"] and log[0]["event"] == "oracle_read"
        assert make_oracle(RunConfig(**CAPS, area_rule_sha256=AREA_RULE, method="hm4"), SimOracleSource(h, w2m)) is None
        c.close()
    finally:
        h.stop(30)


@pytest.mark.skipif(not (paths.ISAAC_PYTHON and os.path.exists(paths.ISAAC_PYTHON)),
                    reason="needs an Isaac Sim env: set MAPNAV_ISAAC_PYTHON to its python (the server runs there "
                           "without Kit)")
def test_cross_env_server_in_isaac_python(tmp_path):
    """Server: the Isaac env's Python (kinematic backend, no Kit). Client: this env."""
    h = launch_server(_world(tmp_path), python=paths.ISAAC_PYTHON, gpu_lock=None, log_path=str(tmp_path / "srv.log"),
                      ready_timeout_s=120)
    try:
        c = h.client()
        info = c.info()
        assert info["harness_version"]
        c.close()
        _exercise(h)
    finally:
        assert h.stop(60) == 0


def test_rescue_limit_over_rpc(tmp_path):
    args = _world(tmp_path)
    # a config whose max_rescues is 1: the first rescue ends the episode (the kinematic server has no fall injection,
    # so make the robot fall by walking it off nothing: use a tiny fell threshold instead)
    cfg = json.loads(open(args[args.index("--config") + 1]).read())
    cfg["executor"] = {"max_rescues": 1, "fell_height_frac": 2.0}          # base height 0.31 < 2 * 0.31: "fell" at once
    open(args[args.index("--config") + 1], "w").write(json.dumps(cfg))
    h = launch_server(args, python=sys.executable, gpu_lock=None, log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    try:
        c = h.client()
        c.reset("s0", seed=1, run_id="rl")
        with pytest.raises(EpisodeEnded) as ei:
            c.walk(2.0)
        assert ei.value.end_reason == "rescue_limit"
        assert EvalChannel(h).truth()["end_reason"] == "rescue_limit"
        c.close()
    finally:
        h.stop(30)


def test_rgb_only_views_and_no_frames_over_rpc(tmp_path):
    args = _world(tmp_path)
    runs = Path(args[args.index("--runs-root") + 1])
    h = launch_server(args + ["--no-save-frames"], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    try:
        c = h.client()
        c.reset("s0", seed=1, run_id="rgb")
        v = c.capture_views(with_depth=False)
        assert v.frames and all(f.depth is None and f.rgb is not None for f in v.frames)
        assert all(f.depth is not None for f in c.capture_views().frames)
        assert c.capture_frame("front_b000", with_depth=False).depth is None
        assert not list((runs / "rgb" / "frames").glob("*.png"))
        c.close()
    finally:
        h.stop(30)
