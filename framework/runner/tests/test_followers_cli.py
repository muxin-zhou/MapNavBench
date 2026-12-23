"""The follower and body commands (``mapnav_runner.followers_cli``): their arguments, the follower list, the
collision-off follower test on the CPU (in process and through the server), the probe's refusals before anything
starts, and a body a plug-in registers reaching the probe. No Isaac here; every GPU lock is a temporary file."""
import argparse
import json
import os
from pathlib import Path

import pytest

from mapnav_eval.testing import (ISAAC_STAND_IN_BODY, ISAAC_STAND_IN_MODULE, forget_isaac_stand_in,
                                 write_isaac_stand_in)
from mapnav_runner import followers_cli, gpu, machine as machine_mod
from mapnav_runner.exits import EXIT_BUSY
from mapnav_runner.paths import EVAL_SRC


def _parse(argv):
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="command", required=True)
    followers_cli.add_parsers(sub)
    return parser.parse_args(argv)


def _machine(tmp_path, isaac=False):
    kw = {}
    if isaac:                                         # files that exist (nothing here runs them)
        for name in ("isaac_python", "go2_usd"):
            (tmp_path / name).write_text("")
            kw[name] = tmp_path / name
    return machine_mod.Machine(experiments=tmp_path / "experiments", gpu_lock=tmp_path / "gpu.lock", **kw)


def test_the_arguments():
    a = _parse(["followers", "--json"])
    assert a.command in followers_cli.COMMANDS and a.json
    a = _parse(["followtest", "--embodiment", "kinematic", "--follower", "nav2_rpp", "--path", "step_1m", "--seeds",
                "1", "--noise", "off", "--no-locomotion", "--socket", "--wait-gpu"])
    assert (a.embodiment, a.follower, a.path, a.seeds, a.noise, a.locomotion, a.socket, a.wait_gpu) == (
        ["kinematic"], ["nav2_rpp"], ["step_1m"], 1, "off", False, True, -1.0)
    a = _parse(["probe-body", "--body", "point", "--", "--skip-geometry", "--heights", "0.1"])
    assert a.body == "point" and a.probe_args == ["--", "--skip-geometry", "--heights", "0.1"]
    assert _parse(["probe-body", "--plugin", "a", "--plugin", "b"]).plugin == ["a", "b"]    # the body is checked
    from mapnav_eval.sim.isaac.probe_body import DEFAULT_PROBE_BODY
    assert _parse(["probe-body"]).body == DEFAULT_PROBE_BODY == "go2"                     # the probe's own default
    assert followers_cli.probe_command(machine_mod.Machine(isaac_python=Path("/isaac/python")), "go2", Path("/o"),
                                       ["--skip-geometry"], ["a"]) == [                   # once they are loaded
        "/isaac/python", "-u", "-m", "mapnav_eval.sim.isaac.probe_body", "/o", "--body", "go2", "--plugin", "a",
        "--skip-geometry"]


def test_the_follower_list():
    lines = []
    assert followers_cli.run(_parse(["followers"]), machine_mod.Machine(), log=lines.append) == 0
    text = "\n".join(lines)
    assert "harness (primitive)" in text and "navverse_waypoint (waypoint)" in text and "nav2_rpp (path)" in text
    assert "lookahead_distance = 0.1   [0.1 m (NavVerse" in text
    lines = []
    followers_cli.run(_parse(["followers", "--json"]), machine_mod.Machine(), log=lines.append)
    assert {r["name"] for r in json.loads(lines[0])} == {"harness", "navverse_waypoint", "nav2_rpp"}


def test_the_followtest_in_process_and_through_the_server(tmp_path):
    m = _machine(tmp_path)
    lines = []
    a = _parse(["followtest", "--embodiment", "kinematic", "point_carrier", "--follower", "navverse_waypoint",
                "--path", "step_1m", "--seeds", "1", "--noise", "off", "--no-locomotion"])
    assert followers_cli.run(a, m, log=lines.append) == 0
    out = next((m.experiments / "followtest").iterdir())          # the default: under the profile's experiments
    rep = json.loads((out / "followtest.json").read_text())
    assert [c["endings"] for c in rep["cells"]] == [{"done": 1}, {"done": 1}] and not rep["through_server"]
    sock = tmp_path / "sock"
    a = _parse(["followtest", "--embodiment", "kinematic", "--follower", "navverse_waypoint", "--path", "step_1m",
                "--seeds", "1", "--noise", "off", "--socket", "--out", str(sock)])
    assert followers_cli.run(a, m, log=lines.append) == 0
    rep2 = json.loads((sock / "followtest.json").read_text())
    assert rep2["through_server"] and rep2["rows"][0]["final_error_m"] == rep["rows"][0]["final_error_m"]
    assert (sock / "servers" / "kinematic-navverse_waypoint-noise_off" / "server.log").is_file()
    assert not gpu.record_path(m.lock_path()).exists()             # a CPU run takes no GPU lock


@pytest.mark.parametrize("argv,why", [
    (["followtest", "--embodiment", "isaac_go2"], "runs through the simulator server only: add --socket"),
    (["followtest", "--embodiment", "isaac_go2", "--socket"], "isaac_python is not set"),
    (["followtest", "--follower", "no_such_follower"], "unknown follower 'no_such_follower'"),
    (["followtest", "--follower", "nav2_rpp", "--follower-params", "[1]"], "must be a JSON object"),
    (["probe-body"], "isaac_python is not set"),
])
def test_refusals_before_anything_starts(tmp_path, capsys, argv, why):
    m = _machine(tmp_path)
    lines = []
    assert followers_cli.run(_parse(argv), m, log=lines.append) == followers_cli.EXIT_REFUSED
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and why in err and lines == [], err
    assert not m.experiments.exists()


def test_a_busy_gpu_refuses_the_probe_and_the_isaac_followtest(tmp_path, capsys):
    m = _machine(tmp_path, isaac=True)
    with gpu.Hold(m.lock_path(), {"run_id": "other_job"}, log=lambda s: None):
        for argv in (["probe-body"], ["followtest", "--embodiment", "isaac_go2", "--socket"]):
            lines = []
            assert followers_cli.run(_parse(argv), m, log=lines.append) == EXIT_BUSY
            err = capsys.readouterr().err
            assert err.startswith("refused: ") and "other_job" in err, err
    assert not m.experiments.exists()                              # nothing was started


def test_an_existing_output_folder_is_refused(tmp_path, capsys):
    m = _machine(tmp_path)
    (tmp_path / "taken").mkdir()
    lines = []
    a = _parse(["followtest", "--embodiment", "kinematic", "--out", str(tmp_path / "taken")])
    assert followers_cli.run(a, m, log=lines.append) == followers_cli.EXIT_REFUSED
    assert "exists" in capsys.readouterr().err
    lines = []
    a = _parse(["probe-body", "--out", str(tmp_path / "taken")])
    assert followers_cli.run(a, _machine(tmp_path, isaac=True), log=lines.append) == followers_cli.EXIT_REFUSED
    err = capsys.readouterr().err
    assert "records are never overwritten" in err and list((tmp_path / "taken").iterdir()) == []


@pytest.fixture
def stand_in_plugin(tmp_path, monkeypatch):
    """The harness's Isaac stand-in plug-in (``mapnav_eval.testing``) on PYTHONPATH (what the probe inherits) and on
    sys.path (this process); its body is unregistered afterwards."""
    folder = write_isaac_stand_in(tmp_path / "plugins")
    monkeypatch.setenv("PYTHONPATH", str(folder))
    monkeypatch.syspath_prepend(str(folder))
    yield folder
    forget_isaac_stand_in()


def test_a_body_a_plug_in_registers_can_be_probed(tmp_path, monkeypatch, stand_in_plugin):
    m = _machine(tmp_path, isaac=True)
    seen = {}

    class Probe:
        pid = 4242

        def __init__(self, cmd, **kw):
            seen.update(cmd=cmd, env=kw["env"])

        def wait(self, timeout=None):
            return 0

    monkeypatch.setattr(followers_cli.subprocess, "Popen", Probe)
    monkeypatch.delenv("PYTHONDONTWRITEBYTECODE", raising=False)   # the suite's own setting never stands in for it
    a = _parse(["probe-body", "--plugin", ISAAC_STAND_IN_MODULE, "--body", ISAAC_STAND_IN_BODY, "--out",
                str(tmp_path / "out"), "--", "--skip-geometry"])
    assert followers_cli.run(a, m, log=lambda s: None) == followers_cli.EXIT_FAILED       # the stand-in wrote no records
    cmd = seen["cmd"]
    assert cmd[cmd.index("--body") + 1] == ISAAC_STAND_IN_BODY and cmd[cmd.index("--plugin") + 1] == \
        ISAAC_STAND_IN_MODULE and cmd[-1] == "--skip-geometry"
    assert seen["env"]["PYTHONPATH"].split(os.pathsep) == [str(EVAL_SRC), str(stand_in_plugin)]
    assert seen["env"]["PYTHONDONTWRITEBYTECODE"] == "1"        # the probe writes no bytecode into this checkout


@pytest.mark.parametrize("argv, words", [(["--body", ISAAC_STAND_IN_BODY], "is not a body Isaac runs"),
                                         (["--plugin", "no_such_plugin_module"], "--plugin plugin.import_failed: no_such_plugin_module: ")])
def test_a_body_without_its_plug_in_or_a_missing_plug_in_is_refused(tmp_path, capsys, argv, words):
    m = _machine(tmp_path, isaac=True)
    assert followers_cli.run(_parse(["probe-body", *argv]), m, log=lambda s: None) == followers_cli.EXIT_REFUSED
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and words in err and err.count("\n") == 1, err
    assert not m.experiments.exists()                              # nothing was started
