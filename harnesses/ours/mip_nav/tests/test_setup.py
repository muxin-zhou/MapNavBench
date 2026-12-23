"""mip_nav's own machine setup (``setup.sh``, which ``scripts/setup.sh`` runs as it runs every member's; the tests of
``scripts/setup.sh`` itself are in the root ``tests/test_setup_script.py``): MIP's interpreter built when it is
missing, completed when its install stopped part way, never rebuilt; only MIP's own environment changed (the default
path by its real path, or one this script built and marked with its real path); the runner's venv and the method
environment refused, marker or not; a path of the wrong shape, a stopped build, a dangling bin/python, a folder that is
not empty and a path that is not a virtual environment never touched. The real script runs against a stand-in ``uv`` that records each call and fails its install
on request, in the test's own folders (no network, and this machine's interpreter is never the target)."""
import os
from pathlib import Path
import subprocess
import sys

import pytest

from checkout_paths import CHECKOUT_SRC, ROOT     # this checkout's packages, as the runner's venv holds them (R3)

HARNESS = Path(__file__).resolve().parents[1]
SETUP = HARNESS / "setup.sh"
MARKER = ".mapnav-mip-setup"                 # what setup.sh writes in a venv it built
STAND_IN_UV = r"""#!/bin/sh
echo "$*" >> "$UV_CALLS"
case "$1" in
  venv) mkdir -p "$4/bin"; touch "$4/pyvenv.cfg"; printf '#!/bin/sh\nexit 0\n' > "$4/bin/python"; chmod +x "$4/bin/python";;
  pip) cat > /dev/null; exit "${UV_PIP_STATUS:-0}";;
esac
"""


def _runner(tmp_path) -> Path:
    """The runner's venv as scripts/setup.sh hands it to a member's setup (``MAPNAV_PYTHON``): a venv folder of the
    test's own whose bin/python runs this Python."""
    python = tmp_path / "repo" / ".venv" / "bin" / "python"
    if not python.exists():
        python.parent.mkdir(parents=True)
        (python.parent.parent / "pyvenv.cfg").write_text("home = /usr/bin\n")
        python.write_text(f'#!/bin/sh\nexec "{sys.executable}" "$@"\n')
        python.chmod(0o755)
    return python


def _setup(tmp_path, target, uv: str = "stand-in", pip_status: int = 0, method_venv="default", full=False):
    """The real script, from the test's folder, with the stand-in ``uv``, ``HOME`` the test's folder (so the default
    path, trip.DEFAULT_PYTHON, lies under it), ``MAPNAV_MIP_PYTHON`` ``target`` (None: unset, the default), the runner's
    venv ``_runner``'s and ``METHOD_VENV`` the test's ``repo/.venv-method`` (None: unset)."""
    calls = tmp_path / "uv_calls"
    stand_in = tmp_path / "uv"
    stand_in.write_text(STAND_IN_UV)
    stand_in.chmod(0o755)
    method = {} if method_venv is None else {
        "METHOD_VENV": str(tmp_path / "repo" / ".venv-method") if method_venv == "default" else str(method_venv)}
    env = {"PATH": os.environ["PATH"], "HOME": str(tmp_path), "UV_CALLS": str(calls), "UV_PIP_STATUS": str(pip_status),
           "UV": str(stand_in) if uv == "stand-in" else uv, "MAPNAV_PYTHON": str(_runner(tmp_path)),
           "PYTHONPATH": os.pathsep.join(str(ROOT / folder) for folder in CHECKOUT_SRC), **method,
           **({} if target is None else {"MAPNAV_MIP_PYTHON": str(target)})}
    done = subprocess.run(["bash", str(SETUP)], env=env, capture_output=True, text=True, timeout=120, cwd=tmp_path)
    made = calls.read_text().splitlines() if calls.is_file() else []
    calls.unlink(missing_ok=True)
    return done, made if full else [line.split()[0] + " " + line.split()[1] for line in made]


def test_a_missing_interpreter_is_built_and_one_whose_install_stopped_is_completed_not_left(tmp_path):
    target = tmp_path / "mip" / "bin" / "python"
    done, calls = _setup(tmp_path, target)
    assert done.returncode == 0 and calls == ["venv --python", "pip install"], (done.stderr, calls)   # the control
    assert (target.parent.parent / MARKER).is_file()                    # built here: this script may complete it
    broken = tmp_path / "broken" / "bin" / "python"
    done, calls = _setup(tmp_path, broken, pip_status=1)               # the install stops part way (no network)
    assert done.returncode != 0 and calls == ["venv --python", "pip install"] and os.access(broken, os.X_OK)
    done, calls = _setup(tmp_path, broken)                             # the next setup completes it, never "is there"
    assert done.returncode == 0 and calls == ["pip install"], (done.stdout, calls)
    assert f"MIP's interpreter {broken} ready" in done.stdout


def test_the_install_applies_mip_nav_s_overrides_over_mip_s_requirements(tmp_path):
    """The Agent SDK pin is mip_nav's (overrides.txt), never an edit of MIP's requirements.txt: the install names the
    file, and the file pins the SDK that ``trip.CC_SDK_PIN`` records."""
    from mip_nav.trip import CC_SDK_PIN
    done, calls = _setup(tmp_path, tmp_path / "mip" / "bin" / "python", full=True)
    [install] = [c for c in calls if c.startswith("pip install")]
    assert done.returncode == 0 and f"--overrides {HARNESS / 'overrides.txt'} -r -" in install, (done.stderr, calls)
    assert f"claude-agent-sdk=={CC_SDK_PIN[0]}" in (HARNESS / "overrides.txt").read_text().splitlines()


def test_a_python_outside_a_virtual_environment_is_never_touched(tmp_path):
    target = tmp_path / "usr" / "bin" / "python"
    target.parent.mkdir(parents=True)
    target.write_text("#!/bin/sh\nexit 0\n")
    target.chmod(0o755)
    done, calls = _setup(tmp_path, target)
    assert done.returncode == 0 and calls == [] and "is not in a virtual environment; left as it is" in done.stdout


def test_without_uv_it_builds_nothing_and_says_so(tmp_path):
    target = tmp_path / "mip" / "bin" / "python"
    done, calls = _setup(tmp_path, target, uv="")
    assert done.returncode == 0 and calls == [] and not target.exists()
    assert "is missing and building it needs uv" in done.stderr


def test_a_test_that_needs_mip_s_interpreter_fails_without_it_naming_the_fix(monkeypatch, tmp_path):
    """``standin.needs_mip`` (what every trip test calls) fails, never skips, without MIP's interpreter, with the reason
    and the fix; with one it hands it back (the control)."""
    import pytest
    from standin import MIP_FIX, needs_mip
    monkeypatch.setenv("MAPNAV_MIP_PYTHON", sys.executable)
    assert needs_mip() == sys.executable
    monkeypatch.setenv("MAPNAV_MIP_PYTHON", str(tmp_path / "none" / "bin" / "python"))
    with pytest.raises(BaseException) as failed:          # a skip is caught too, and refused below
        needs_mip()
    assert failed.type is pytest.fail.Exception, failed.type
    assert str(failed.value).endswith(f"; fix: {MIP_FIX}") and "none/bin/python" in str(failed.value)
    assert MIP_FIX.startswith("run scripts/setup.sh")


# ----- only MIP's own environment is changed (round 1 fixes, T7) ----------------------------------------------------
def _venv(folder: Path) -> Path:
    """An existing virtual environment at ``folder`` (pyvenv.cfg and a bin/python), as uv leaves one."""
    (folder / "bin").mkdir(parents=True)
    (folder / "pyvenv.cfg").write_text("home = /usr/bin\n")
    python = folder / "bin" / "python"
    python.write_text("#!/bin/sh\nexit 0\n")
    python.chmod(0o755)
    return python


def test_a_venv_this_script_built_is_completed_and_any_other_left_alone(tmp_path):
    """Control: a venv this script built (its marker records its real path) is completed on the next run, and the one
    at the default path (``trip.DEFAULT_PYTHON`` under the test's HOME), built by hand with no marker, is completed, as
    this machine's is. Another existing venv (a MIP environment of the user's own) is reported and left as it is, with
    no uv call and no advice to mark it; so is one holding a marker copied from the built one."""
    own = tmp_path / "own" / "bin" / "python"
    done, calls = _setup(tmp_path, own)
    assert done.returncode == 0 and calls == ["venv --python", "pip install"], (done.stderr, calls)
    assert (own.parent.parent / MARKER).read_text().splitlines()[0] == os.path.realpath(own.parent.parent)
    done, calls = _setup(tmp_path, own)
    assert done.returncode == 0 and calls == ["pip install"], (done.stderr, calls)
    default = _venv(tmp_path / ".local" / "share" / "mapnav" / "mip")
    done, calls = _setup(tmp_path, None)
    assert done.returncode == 0 and calls == ["pip install"], (done.stderr, calls)
    assert f"MIP's interpreter {default} ready" in done.stdout
    other = _venv(tmp_path / "mine" / "mip")
    tail = (f"left as it is: MIP's pins would change it. To have setup build MIP's interpreter, unset "
            f"MAPNAV_MIP_PYTHON for the default {default}, or name a path of its own that does not exist yet\n")
    done, calls = _setup(tmp_path, other)
    assert done.returncode == 0 and calls == [], (done.stdout, calls)
    assert done.stdout == (f"mip_nav setup: {other.parent.parent} is a virtual environment this script did not build "
                           f"(no {MARKER} in it); " + tail) and "touch" not in done.stdout
    (other.parent.parent / MARKER).write_text((own.parent.parent / MARKER).read_text())     # a copied marker
    done, calls = _setup(tmp_path, other)
    assert done.returncode == 0 and calls == [], (done.stdout, calls)
    assert done.stdout == (f"mip_nav setup: {other.parent.parent} is a virtual environment this script did not build "
                           f"(its {MARKER} records {os.path.realpath(own.parent.parent)}, not this venv (a marker "
                           "copied from another)); " + tail)


def _refused(done, calls, venv, what, real=None):
    assert done.returncode == 2 and calls == [], (done.stderr, calls)
    assert done.stderr.startswith(f"mip_nav setup: {venv} is the {what} ({real or os.path.realpath(venv)}); refused, "
                                  "nothing changed: MIP's pins would defeat its lock."), done.stderr


def test_the_runner_s_venv_and_the_method_environment_are_refused_marker_or_not(tmp_path):
    """The runner's venv (``MAPNAV_PYTHON``'s) and the method environment (``METHOD_VENV``, and this checkout's
    .venv-method, METHOD_VENV set or not) are never changed, nor built at: each refused (exit 2) with its reason, the stand-in
    uv never called, even with a marker that records the venv's own real path planted in it."""
    runner = _runner(tmp_path).parent.parent
    (runner / MARKER).write_text(os.path.realpath(runner) + "\n")
    _refused(*_setup(tmp_path, runner / "bin" / "python"), runner, "runner's venv")
    method = tmp_path / "repo" / ".venv-method"
    done, calls = _setup(tmp_path, method / "bin" / "python")            # not built: never built there
    _refused(done, calls, method, "method environment")
    assert not method.exists()
    _venv(method)
    (method / MARKER).write_text(os.path.realpath(method) + "\n")
    _refused(*_setup(tmp_path, method / "bin" / "python"), method, "method environment")
    checkout = HARNESS.parents[2] / ".venv-method"                      # run alone: this checkout's, refused first
    _refused(*_setup(tmp_path, checkout / "bin" / "python", method_venv=None), checkout, "method environment")
    _refused(*_setup(tmp_path, checkout / "bin" / "python"), checkout, "method environment")   # METHOD_VENV elsewhere


def test_a_default_path_that_links_to_the_runner_s_venv_is_refused(tmp_path):
    """The default path is recognised by its real path: ``~/.local/share/mapnav/mip`` a link to the runner's venv is
    the runner's venv, refused, nothing called; a link to a venv this script built is completed (the control), and so
    is the default (hand-built, no marker) named by another spelling."""
    own = tmp_path / "own" / "bin" / "python"
    assert _setup(tmp_path, own)[0].returncode == 0
    link = tmp_path / ".local" / "share" / "mapnav" / "mip"
    link.parent.mkdir(parents=True)
    link.symlink_to(own.parent.parent)
    done, calls = _setup(tmp_path, None)
    assert done.returncode == 0 and calls == ["pip install"], (done.stderr, calls)
    alias = tmp_path / "alias"                                          # the default by another spelling
    alias.symlink_to(link.parent)
    done, calls = _setup(tmp_path, alias / "mip" / "bin" / "python")
    assert done.returncode == 0 and calls == ["pip install"], (done.stdout, calls)
    link.unlink()
    _venv(link)                                                         # hand-built at the default, no marker
    done, calls = _setup(tmp_path, alias / "mip" / "bin" / "python")
    assert done.returncode == 0 and calls == ["pip install"], (done.stdout, calls)
    import shutil
    shutil.rmtree(link)
    runner = _runner(tmp_path).parent.parent
    link.symlink_to(runner)
    _refused(*_setup(tmp_path, None), link, "runner's venv", real=os.path.realpath(runner))


def test_a_bin_python_that_leads_nowhere_is_named_as_such(tmp_path):
    """A venv whose bin/python is a link to a base Python that is gone is said to be that, with the fix (remove the
    folder), exit 2, nothing called; never "a build that stopped early"."""
    venv = tmp_path / "gone"
    (venv / "bin").mkdir(parents=True)
    (venv / "pyvenv.cfg").write_text("home = /nowhere\n")
    (venv / "bin" / "python").symlink_to(tmp_path / "no-such-python")
    done, calls = _setup(tmp_path, venv / "bin" / "python")
    assert done.returncode == 2 and calls == [], (done.stderr, calls)
    assert done.stderr == (f"mip_nav setup: {venv}: its bin/python is a link that leads nowhere (its base Python is "
                           f"gone); nothing changed: remove that folder (rm -r {venv}) and run scripts/setup.sh "
                           "again\n")


@pytest.mark.parametrize("given", ["~/mip/python", "mip/bin/python", "~/mip/bin/py", "/opt/mip/python3",
                                   "~/x/../mip/bin/python", "~/./mip/bin/python"])
def test_a_path_that_is_not_an_absolute_bin_python_changes_nothing(tmp_path, given):
    """Control: ``/<venv>/bin/python3.10`` is accepted and built. A path that is relative, or does not end in
    /bin/python or /bin/python3*, or holds a . or .. component (never normalised: through a link that changes what it
    names), is refused (exit 2) with the reason, and nothing is built or called (``~/mip/python`` once made the venv
    folder $HOME)."""
    done, calls = _setup(tmp_path, tmp_path / "ok" / "bin" / "python3.10")
    assert done.returncode == 0 and calls == ["venv --python", "pip install"], (done.stderr, calls)
    before = sorted(p.name for p in tmp_path.iterdir())
    done, calls = _setup(tmp_path, given)
    shown = given.replace("~", str(tmp_path), 1)
    assert done.returncode == 2 and calls == [], (done.stderr, calls)
    assert done.stderr.startswith(f"mip_nav setup: MIP's interpreter {shown} ($MAPNAV_MIP_PYTHON) is not an absolute "
                                  "path ending in /bin/python or /bin/python3* without a . or .. component; nothing "
                                  "changed"), done.stderr
    assert sorted(p.name for p in tmp_path.iterdir()) == before


def test_a_stopped_build_and_a_folder_that_is_not_empty_are_named_never_built_over(tmp_path):
    """A folder with pyvenv.cfg and no bin/python (a build that stopped early) is named with the fix, every time, and
    nothing is called; a folder that exists, is not empty and is no venv is never built in."""
    stopped = tmp_path / "stopped"
    stopped.mkdir()
    (stopped / "pyvenv.cfg").write_text("home = /usr/bin\n")
    for _ in range(2):
        done, calls = _setup(tmp_path, stopped / "bin" / "python")
        assert done.returncode == 2 and calls == [], (done.stderr, calls)
        assert done.stderr == (f"mip_nav setup: {stopped} holds pyvenv.cfg and no python (a build that stopped "
                               f"early); nothing changed: remove that folder (rm -r {stopped}) and run scripts/setup.sh "
                               "again\n")
    full = tmp_path / "full"
    full.mkdir()
    (full / "notes.txt").write_text("mine")
    done, calls = _setup(tmp_path, full / "bin" / "python")
    assert done.returncode == 2 and calls == [] and sorted(p.name for p in full.iterdir()) == ["notes.txt"]
    assert done.stderr.startswith(f"mip_nav setup: {full} exists, is not empty and is no virtual environment; "
                                  "nothing built there"), done.stderr
