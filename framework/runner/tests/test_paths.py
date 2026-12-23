"""``paths.use_repository``: this checkout's runner, harness, toolkit and (with ``design``) the harness's code and
evaluation folders come first and are what Python imports, never another copy on the path; a copy imported before
the call is refused. Each case starts a fresh interpreter (the real venv, PYTHONPATH naming only a foreign copy)."""
import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

from mapnav_runner.exits import EXIT_REFUSED
from mapnav_runner.paths import (AGENT_SRC, EVAL_SRC, HARNESS_GROUPS, HARNESSES, RUNNER_SRC, TOOLKIT_SRC,
                                 harness_folders)

PACKAGES = ("mapnav_eval", "mapnav_toolkit", "mapnav_agent", "mip_nav", "mapgpt")
NAMES = PACKAGES


@pytest.fixture
def foreign(tmp_path):
    """A folder holding another copy of each package and module (an installed copy in the environment, say)."""
    root = tmp_path / "foreign"
    for name in PACKAGES:
        (root / name).mkdir(parents=True)
        (root / name / "__init__.py").write_text("FOREIGN = True\n")
    return root


def run(code: str, foreign: Path, tmp_path: Path) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"}
    env |= {"PYTHONPATH": str(foreign), "PYTHONDONTWRITEBYTECODE": "1"}
    prelude = f"import sys, json, importlib.util\nsys.path.insert(0, {str(RUNNER_SRC)!r})\n"
    return subprocess.run([sys.executable, "-B", "-c", prelude + code], env=env, cwd=tmp_path, capture_output=True,
                          text=True, timeout=300)


SHOW = ("print(json.dumps({'path': sys.path, 'origins': {n: (importlib.util.find_spec(n).origin "
        "if importlib.util.find_spec(n) else None) for n in %r}}))" % (NAMES + ("random_walk",),))


def shown(r) -> dict:
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-3000:]
    return json.loads(r.stdout.strip().splitlines()[-1])


def under(path, root) -> bool:
    return path is not None and Path(root).resolve() in Path(path).resolve().parents


def test_without_it_the_foreign_copy_wins(foreign, tmp_path):
    """The control: in this environment a plain import gets the other copy, so the cases below can tell."""
    got = shown(run(SHOW, foreign, tmp_path))["origins"]
    assert all(under(got[n], foreign) for n in NAMES), got


def test_the_runner_harness_and_toolkit_come_from_this_checkout(foreign, tmp_path):
    got = shown(run("from mapnav_runner.paths import use_repository\nuse_repository()\n" + SHOW, foreign, tmp_path))
    o = got["origins"]
    assert under(o["mapnav_eval"], EVAL_SRC) and under(o["mapnav_toolkit"], TOOLKIT_SRC), o
    assert under(o["mapnav_agent"], AGENT_SRC), o
    assert under(o["mip_nav"], foreign) and under(o["mapgpt"], foreign), o           # no design: no method code
    assert got["path"][:4] == [str(RUNNER_SRC), str(TOOLKIT_SRC), str(AGENT_SRC), str(EVAL_SRC)]


@pytest.mark.parametrize("design", ["mip_nav", "mapgpt", "random_walk"])
def test_a_design_brings_its_code(design, foreign, tmp_path):
    got = shown(run(f"from mapnav_runner.paths import use_repository\nuse_repository(design={design!r})\n" + SHOW,
                    foreign, tmp_path))
    o, path = got["origins"], got["path"]
    src = harness_folders()[design] / "src"
    assert under(o[design], src), o
    # use_repository orders the path; it never removes a package the environment installs (the locked venv installs
    # every harness), so whether another harness's code is importable is not its to say. That property belongs to the
    # method's process, held at its spawn: tests/test_method_env.py::
    # test_a_spawned_method_in_the_method_environment_imports_nothing_of_the_framework (and its control).
    ours = [str(p) for p in (RUNNER_SRC, TOOLKIT_SRC, AGENT_SRC, EVAL_SRC, src)]
    assert max(path.index(p) for p in ours) < path.index(str(foreign)), path    # all of it before any other copy


def test_the_harnesses_are_found_in_every_group_and_a_name_twice_is_refused(tmp_path):
    """harnesses/ours/<name>/, harnesses/baselines/<name>/ and harnesses/reference/<name>/ whose package has a command; a
    name in two groups is refused, a reference bound's too."""
    assert HARNESS_GROUPS == (HARNESSES / "ours", HARNESSES / "baselines", HARNESSES / "reference")
    pinned = {**{name: HARNESSES / "ours" / name for name in ("mip_nav",)},
              **{name: HARNESSES / "reference" / name for name in ("oracle_route", "random_walk")}}
    found = harness_folders()                   # the pinned ones where they are; any other one is held to conformance
    assert {name: found.get(name) for name in pinned} == pinned
    assert all(folder.parent in HARNESS_GROUPS for folder in found.values())
    ours, baselines, reference = tmp_path / "ours", tmp_path / "baselines", tmp_path / "reference"
    for group, name in ((ours, "mine"), (baselines, "theirs"), (baselines, "notes"), (reference, "bound")):
        (group / name / "src" / name).mkdir(parents=True)
        if name != "notes":                                              # no command: not a harness
            (group / name / "src" / name / "__main__.py").write_text("")
    groups = (ours, baselines, reference)
    assert harness_folders(groups) == {"mine": ours / "mine", "theirs": baselines / "theirs",
                                       "bound": reference / "bound"}
    (reference / "mine" / "src" / "mine").mkdir(parents=True)
    (reference / "mine" / "src" / "mine" / "__main__.py").write_text("")
    with pytest.raises(ValueError, match="two harnesses are named 'mine'.*harnesses/reference"):
        harness_folders(groups)
    (baselines / "mine" / "src" / "mine").mkdir(parents=True)
    (baselines / "mine" / "src" / "mine" / "__main__.py").write_text("")
    with pytest.raises(ValueError, match="two harnesses are named 'mine'"):
        harness_folders((ours, baselines))


@pytest.mark.parametrize("name", ["core", "runner"])
def test_core_and_runner_are_harness_names_like_any_other(name, tmp_path):
    """No name is reserved since 2026-10-22: core and runner were while eval/core and eval/runner sat beside each
    harness's evaluation folder eval/<name>/ (the old layout). A harness of that
    name is found beside another one."""
    for group_name in (name, "fine"):
        (tmp_path / "ours" / group_name / "src" / group_name).mkdir(parents=True)
        (tmp_path / "ours" / group_name / "src" / group_name / "__main__.py").write_text("")
    assert harness_folders((tmp_path / "ours",)) == {name: tmp_path / "ours" / name, "fine": tmp_path / "ours" / "fine"}


@pytest.mark.parametrize("before, call, name", [
    ("import mapnav_eval", "use_repository()", "mapnav_eval"),
    ("import mapnav_toolkit", "use_repository()", "mapnav_toolkit"),
    ("import mapnav_agent", "use_repository()", "mapnav_agent"),
    ("import mip_nav", "use_repository(design='mip_nav')", "mip_nav"),
    ("import mapgpt", "use_repository(design='mapgpt')", "mapgpt"),
])
def test_a_copy_imported_before_the_call_is_refused(before, call, name, foreign, tmp_path):
    r = run(f"{before}\nfrom mapnav_runner.paths import use_repository\n{call}\n", foreign, tmp_path)
    assert r.returncode == EXIT_REFUSED and "Traceback" not in r.stderr, r.stderr[-3000:]
    # both copies named by their tree hash (mapnav_eval.hashing.tree_sha256), the foreign one first
    assert re.match(rf"refused: {name} comes from {re.escape(str(foreign / name / '__init__.py'))} \(tree [0-9a-f]{{12}}\), "
                    "not from this repository's ", r.stderr), r.stderr


def test_a_retired_package_name_is_refused_after_the_call(foreign, tmp_path):
    """The environment's copy of a retired package name loads without the call, and is refused after it
    (``mapnav_toolkit.retired_names``)."""
    from mapnav_toolkit.retired_names import RETIRED, refusal
    old = next(iter(RETIRED))
    (foreign / old).mkdir()
    (foreign / old / "__init__.py").write_text("FOREIGN = True\n")
    attempt = (f"try:\n    import {old}\n    print(json.dumps({old}.__file__))\n"
               "except ImportError as exc:\n    print(json.dumps(str(exc)))\n")
    assert json.loads(shown_line(run(attempt, foreign, tmp_path))) == str(foreign / old / "__init__.py")
    got = run("from mapnav_runner.paths import use_repository\nuse_repository()\n" + attempt, foreign, tmp_path)
    assert json.loads(shown_line(got)) == refusal(old) == f"{old} is retired: the evaluation package is mapnav_eval"


def shown_line(r) -> str:
    assert r.returncode == 0 and "Traceback" not in r.stderr, r.stderr[-3000:]
    return r.stdout.strip().splitlines()[-1]


def test_an_unknown_design_is_refused():
    from mapnav_runner.paths import use_repository
    with pytest.raises(ValueError, match="unknown design 'nope'"):
        use_repository(design="nope")
