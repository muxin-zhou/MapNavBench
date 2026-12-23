"""What the simulator server's process gets from ``launch_server``: this harness first on PYTHONPATH, the caller's extra
variables, and PYTHONDONTWRITEBYTECODE=1, so the server writes no bytecode into the checkout (a caller's ``python -B``
does not reach its children). Read from the live server's /proc entry; CPU only."""
import json
import os
from pathlib import Path
import sys

import pytest

from mapnav_eval.sim import launch_server
from mapnav_eval.sim.launch import EVAL_SRC
from mapnav_eval.testing import point_sim_config


def _server_args(tmp_path):
    world = tmp_path / "boxworld.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    starts = tmp_path / "starts.json"
    starts.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    config = tmp_path / "cfg.json"
    config.write_text(json.dumps(point_sim_config()))
    return ["--backend", "kinematic", "--body", "point", "--start-table", str(starts), "--kinematic-world", str(world),
            "--config", str(config), "--runs-root", str(tmp_path / "runs"), "--eval-dir", str(tmp_path / "eval")]


@pytest.mark.skipif(not Path("/proc/self/environ").is_file(), reason="reads a live process's environment from /proc")
def test_the_server_writes_no_bytecode_into_the_checkout(tmp_path, monkeypatch):
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)    # the suite's own setting never stands in for it
    handle = launch_server(_server_args(tmp_path), python=sys.executable, gpu_lock=None,
                           log_path=str(tmp_path / "srv.log"), ready_timeout_s=60, env={"MAPNAV_TEST_EXTRA": "x"})
    try:
        raw = Path(f"/proc/{handle.proc.pid}/environ").read_bytes().decode("utf-8", "replace")
    finally:
        assert handle.stop(30) == 0
    environ = dict(item.split("=", 1) for item in raw.split("\0") if "=" in item)
    assert environ["PYTHONDONTWRITEBYTECODE"] == "1"
    assert environ["PYTHONPATH"].split(os.pathsep)[0] == str(EVAL_SRC) and environ["MAPNAV_TEST_EXTRA"] == "x"
    assert "PYTHONDONTWRITEBYTECODE" not in os.environ                # set for the server only, never in this process


@pytest.mark.skipif(not Path("/proc/self/environ").is_file(), reason="reads a live process's environment from /proc")
def test_the_tokens_reach_the_server_through_a_pipe_never_its_environment_or_command_line(tmp_path, monkeypatch):
    """fw-5 L0: the same user reads /proc/<pid>/environ and cmdline, so neither holds a token; the server still
    answers an eval-side call with the eval token, the oracle methods with the oracle token, and refuses without."""
    monkeypatch.setenv("MAPNAV_EVAL_TOKEN", "stale-caller-token")      # a caller's own is never passed on either
    handle = launch_server(_server_args(tmp_path), python=sys.executable, gpu_lock=None, enable_oracle=True,
                           log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
    try:
        proc = Path(f"/proc/{handle.proc.pid}")
        seen = (proc / "environ").read_bytes() + (proc / "cmdline").read_bytes()
        client = handle.client()
        client.reset("s0", seed=1, run_id="tokens")
        truth = handle._eval_call("eval_true_pose")                    # the tokens this process holds still work
        oracle = handle._oracle_call("oracle_true_pose")
        with pytest.raises(Exception, match="without the eval token"):
            client._c.call("eval_true_pose")                           # the method's side holds no token
        client.close()
    finally:
        assert handle.stop(30) == 0
    for secret in (handle.eval_token, handle.oracle_token, "stale-caller-token"):
        assert secret and secret.encode() not in seen
    assert b"MAPNAV_EVAL_TOKEN" not in seen and b"MAPNAV_ORACLE_TOKEN" not in seen and b"MAPNAV_TOKEN_FD=" in seen
    assert truth is not None and oracle is not None


def test_a_server_named_a_descriptor_that_is_no_token_pipe_is_refused_with_the_reason(tmp_path):
    """A server started with MAPNAV_TOKEN_FD naming no pipe refuses its configuration (exit 78), saying why."""
    import subprocess
    from mapnav_eval.sim.launch import EXIT_SERVER_REFUSED
    env = {**os.environ, "PYTHONPATH": str(EVAL_SRC), "MAPNAV_TOKEN_FD": "987"}
    done = subprocess.run([sys.executable, "-m", "mapnav_eval.sim.server", "--socket", str(tmp_path / "s.sock"),
                           *_server_args(tmp_path)], env=env, capture_output=True, text=True, timeout=120)
    assert done.returncode == EXIT_SERVER_REFUSED
    assert "TOKEN_PIPE: MAPNAV_TOKEN_FD=987 is not a readable token pipe" in done.stderr


def test_the_tokens_pipe_is_read_once_and_every_token_variable_leaves_the_environment():
    from mapnav_eval.sim import tokens
    env = {"MAPNAV_TOKEN_FD": str(tokens.token_pipe("e" * 32, "o" * 32)), "MAPNAV_EVAL_TOKEN": "x", "KEEP": "1"}
    assert tokens.environ_with_tokens(env) == {"KEEP": "1", "MAPNAV_EVAL_TOKEN": "e" * 32, "MAPNAV_ORACLE_TOKEN": "o" * 32}
    assert env == {"KEEP": "1"}                         # the shim's own environment holds no token and no descriptor
    assert tokens.read_tokens({"MAPNAV_EVAL_TOKEN": "site", "MAPNAV_ORACLE_TOKEN": ""}) == ("site", "")   # a site's
