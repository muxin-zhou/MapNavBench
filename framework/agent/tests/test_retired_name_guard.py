"""Every harness's command refuses the retired package names (``mapnav_toolkit.retired_names``): once
``mapnav_agent.command.main`` has run, importing a retired name or a module under it raises ImportError naming where its
code went, even when the environment holds a copy of that name (a stand-in on PYTHONPATH). A fresh interpreter."""
import json
import os
from pathlib import Path
import subprocess
import sys

from mapnav_toolkit.retired_names import RETIRED, refusal

ROOT = Path(__file__).resolve().parents[3]
OLD = next(iter(RETIRED))


def test_every_harness_command_installs_it(tmp_path):
    environment = tmp_path / "environment"
    (environment / OLD / "sim").mkdir(parents=True)
    for rel in ("__init__.py", "sim/__init__.py", "sim/client.py"):
        (environment / OLD / rel).write_text("")
    code = ("import contextlib, dataclasses, importlib, importlib.util, io, json\n"
            "from mapnav_agent import command, config\n"
            "@dataclasses.dataclass(frozen=True)\nclass B:\n    max_wall_s: float = 1.0\n"
            "c = config.Contract(package='toy', summary='s', settings=('U',), roles=(), budgets_class=B)\n"
            "out = {}\n"
            "with contextlib.redirect_stdout(io.StringIO()):\n"
            f"    out['before'] = importlib.util.find_spec({OLD!r}).origin\n"
            "    assert command.main(['budgets'], c, navigate=lambda a: {}, summary_keys=()) == 0\n"
            f"for name in ({OLD!r}, {OLD + '.sim.client'!r}):\n"
            "    try:\n        importlib.import_module(name)\n        out[name] = 'imported'\n"
            "    except ImportError as exc:\n        out[name] = str(exc)\n"
            "print(json.dumps(out))\n")
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env |= {"PYTHONDONTWRITEBYTECODE": "1", "PYTHONPATH": os.pathsep.join(
        [str(environment), str(ROOT / "framework/toolkit/src"), str(ROOT / "framework/agent/src"),
         str(ROOT / "framework/eval/src")])}                     # this checkout's, as the runner gives a harness
    r = subprocess.run([sys.executable, "-B", "-c", code], env=env, cwd=tmp_path, capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-3000:]
    got = json.loads(r.stdout.strip().splitlines()[-1])
    assert got["before"] == str(environment / OLD / "__init__.py")          # the control: the copy was there
    assert got[OLD] == got[OLD + ".sim.client"] == refusal(OLD)
