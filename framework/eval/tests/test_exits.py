"""How the harness's entry points refuse: ``RefusingParser``, the argument parser of every evaluation-side entry point,
takes a flag only as written (an abbreviation is refused like an unknown flag) and refuses an argument error in one
line with exit status 2, its subcommands' parsers too; the ``--plugin`` flag the server and the probe read before
their other options is taken only as written too; the simulator server refuses a flag it does not take in one line,
as a refused configuration (``SimRefused``, never ``SimCrashed``)."""
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapnav_eval.exits import EXIT_REFUSED, RefusingParser
from mapnav_eval.sim import plugins

SRC = Path(__file__).resolve().parents[1] / "src"


def _parser():
    parser = RefusingParser(prog="tool")
    parser.add_argument("--allow-model-calls", action="store_true")
    run = parser.add_subparsers(dest="command").add_parser("run")
    run.add_argument("--wait-gpu", action="store_true")
    return parser


def test_flags_as_written_parse():
    args = _parser().parse_args(["--allow-model-calls", "run", "--wait-gpu"])
    assert args.allow_model_calls and args.wait_gpu and args.command == "run"


@pytest.mark.parametrize("argv, refusal", [
    (["--al"], "tool: unrecognized arguments: --al"),                       # never read as --allow-model-calls
    (["--bogus"], "tool: unrecognized arguments: --bogus"),
    (["run", "--wait"], "tool: unrecognized arguments: --wait"),
    (["run", "--wait-gpu=1"], "tool run: argument --wait-gpu: ignored explicit argument '1'"),   # the subcommand's
])
def test_an_argument_error_is_refused_in_one_line(capsys, argv, refusal):
    with pytest.raises(SystemExit) as info:
        _parser().parse_args(argv)
    assert info.value.code == EXIT_REFUSED == 2 and capsys.readouterr().err == f"refused: {refusal}\n"


def test_the_plugin_flag_is_read_only_as_written():
    assert plugins.from_argv(["--plugin", "a", "--plug", "b", "--plugin=c", "--body", "x"]) == ["a", "c"]
    with pytest.raises(plugins.PluginError, match="expected one argument"):
        plugins.from_argv(["--body", "x", "--plugin"])


def test_the_server_refuses_a_flag_it_does_not_take_in_one_line(tmp_path):
    """Before any backend starts, as a refused configuration: exit status EXIT_SERVER_REFUSED, so the client raises
    SimRefused (class C), never SimCrashed (class D)."""
    from mapnav_eval.sim.client import SimRefused
    from mapnav_eval.sim.launch import EXIT_SERVER_REFUSED, launch_server
    r = subprocess.run([sys.executable, "-B", "-m", "mapnav_eval.sim.server", "--socket", str(tmp_path / "s"),
                        "--backend", "kinematic", "--body-c", "x.json"], cwd=str(SRC), capture_output=True, text=True,
                       env={**os.environ, "PYTHONPATH": str(SRC), "PYTHONDONTWRITEBYTECODE": "1"}, timeout=120)
    assert r.returncode == EXIT_SERVER_REFUSED and r.stdout == "", r.stderr
    assert r.stderr == "refused: python -m mapnav_eval.sim.server: unrecognized arguments: --body-c x.json\n"
    with pytest.raises(SimRefused):
        launch_server(["--backend", "kinematic", "--body-c", "x.json"], python=sys.executable, gpu_lock=None,
                      log_path=str(tmp_path / "srv.log"), ready_timeout_s=60)
