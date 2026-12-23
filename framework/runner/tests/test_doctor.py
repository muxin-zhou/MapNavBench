"""``./mapnav doctor`` (``mapnav_runner.doctor``): each check's status, detail and fix, on stand-ins (no real CLI,
no real /proc file); it reports and never fixes; it exits 1 only when a check failed."""
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapnav_runner import doctor
from mapnav_runner.paths import REPO


def test_the_mip_interpreter_doctor_checks_is_the_one_mip_nav_starts():
    """The two constants agree with mip_nav's own (doctor never imports method code)."""
    text = (REPO / "harnesses/ours/mip_nav/src/mip_nav/trip.py").read_text()
    assert f'PYTHON_ENV = "{doctor.MIP_PYTHON_ENV}"' in text and f'DEFAULT_PYTHON = "{doctor.MIP_DEFAULT_PYTHON}"' in text


def test_the_workspace_members_are_this_checkouts_packages():
    members = doctor.workspace_members()
    assert all((m / "pyproject.toml").is_file() for m in members)
    assert {m.relative_to(REPO).as_posix() for m in members} >= {"framework/toolkit", "framework/agent",
                                                                 "framework/eval", "framework/runner",
                                                                 "harnesses/ours/mip_nav"}


def fake_cli(folder: Path, name: str, out: str, status: int = 0) -> Path:
    path = folder / name
    path.write_text(f"#!/bin/sh\necho '{out}'\nexit {status}\n")
    path.chmod(0o755)
    return path


def test_a_cli_reports_its_version_and_a_missing_one_warns(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", str(tmp_path))
    fake_cli(tmp_path, "claude", "9.9.9 (Claude Code)")
    by = {c.check: c for c in doctor.cli_checks({})}
    assert by["cli claude"].status == "ok" and "9.9.9 (Claude Code)" in by["cli claude"].detail
    assert by["cli codex"].status == "warn" and by["cli codex"].detail == "not found"
    assert "cli.codex" in by["cli codex"].fix


def test_the_profiles_cli_path_wins_and_a_cli_that_does_not_answer_warns(tmp_path, monkeypatch):
    monkeypatch.setenv("PATH", "")
    bad = fake_cli(tmp_path, "codex-old", "", status=3)
    by = {c.check: c for c in doctor.cli_checks({"codex": bad})}
    assert by["cli codex"].status == "warn" and "no --version answer" in by["cli codex"].detail


def test_mip_interpreter_missing_warns_with_the_readmes_fix(tmp_path):
    c = doctor.mip_check({doctor.MIP_PYTHON_ENV: str(tmp_path / "nope")})
    assert c.status == "warn" and "scripts/setup.sh builds it" in c.fix
    c = doctor.mip_check({doctor.MIP_PYTHON_ENV: sys.executable})
    assert c.status == "ok" and sys.version.split()[0] in c.detail


@pytest.mark.parametrize("files, status", [
    ({"/proc/sys/user/max_user_namespaces": "63000"}, "ok"),
    ({"/proc/sys/kernel/apparmor_restrict_unprivileged_userns": "1"}, "warn"),   # Ubuntu 24.04's default
    ({"/proc/sys/kernel/unprivileged_userns_clone": "0"}, "warn"),
    ({"/proc/sys/user/max_user_namespaces": "0"}, "warn")])
def test_user_namespaces_are_read_from_proc(files, status):
    bw, ns = doctor.sandbox_checks(which=lambda name: None, read=files.get)
    assert bw.status == "warn" and "L0" in bw.fix
    assert ns.status == status
    if status == "warn":
        assert next(iter(files)) in ns.detail and "L0" in ns.fix


def test_disk_reads_the_nearest_existing_folder(tmp_path):
    c = doctor.disk_check(tmp_path / "not" / "yet")
    assert c.check == "disk" and str(tmp_path) in c.detail


def _member(folder: Path, name: str, version_line: str, init: str = "") -> Path:
    folder.mkdir(parents=True)
    (folder / "pyproject.toml").write_text(f'[project]\nname = "{name}"\n{version_line}\n'
                                           '[tool.setuptools.dynamic]\nversion = {attr = "toy_pkg.__version__"}\n')
    (folder / "src" / "toy_pkg").mkdir(parents=True)
    (folder / "src" / "toy_pkg" / "__init__.py").write_text(init)
    return folder


def test_a_package_not_installed_fails(tmp_path):
    member = _member(tmp_path / "toy", "toy-not-installed-anywhere", 'version = "1.0"')
    (c,) = doctor.package_checks([member])
    assert (c.status, c.detail) == ("fail", "not installed") and "uv sync" in c.fix


def test_a_dynamic_version_is_read_from_its_source():
    """The four framework packages state their version as ``__version__`` (setuptools dynamic): doctor reads it from
    the source, never imports it."""
    import mapnav_eval
    name, version = doctor._project(REPO / "framework" / "eval")
    assert (name, version) == ("map2world-eval", mapnav_eval.__version__)


@pytest.mark.parametrize("where, installed_version, status, words", [
    ("here", "2.0", "ok", "2.0 (editable)"),
    ("elsewhere", "2.0", "warn", "installed from"),
    ("here", "1.9", "fail", "installed 1.9, source 2.0")])
def test_a_package_from_another_folder_warns_and_stale_metadata_fails(tmp_path, monkeypatch, where,
                                                                     installed_version, status, words):
    from mapnav_eval import extensions
    from mapnav_eval.testing import fake_distribution
    member = _member(tmp_path / "toy", "toy-doctor", 'dynamic = ["version"]', '__version__ = "2.0"\n')
    other = _member(tmp_path / "other" / "toy", "toy-doctor", 'dynamic = ["version"]', '__version__ = "2.0"\n')
    site = tmp_path / "site"
    fake_distribution(site, "toy-doctor", installed_version, project=member if where == "here" else other)
    find = lambda name: extensions.installed(name, path=[str(site)])
    (c,) = doctor.package_checks([member], find=find)
    assert c.status == status and words in c.detail, c
    if status != "ok":
        assert "scripts/setup.sh" in c.fix


def _hermetic(tmp_path) -> dict:
    """The command's environment with no real profile, CLI or MIP interpreter: an empty config home, stand-in CLIs
    first on PATH (only --version is asked of them), a stand-in MIP interpreter."""
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MAPNAV_MACHINE")}
    bin_dir = tmp_path / "bin"
    bin_dir.mkdir()
    fake_cli(bin_dir, "claude", "9.9.9 (stand-in)")
    fake_cli(bin_dir, "codex", "codex-cli 0.0.0 (stand-in)")
    env.update(PATH=f"{bin_dir}:/usr/bin:/bin", MAPNAV_PYTHON=sys.executable,
               XDG_CONFIG_HOME=str(tmp_path / "config"), MAPNAV_MIP_PYTHON=str(fake_cli(bin_dir, "mip-python", "3.12.0")))
    return env


def test_the_command_prints_every_check_and_exits_by_the_failures(tmp_path):
    done = subprocess.run([str(REPO / "mapnav"), "doctor", "--json"], capture_output=True, text=True,
                          env=_hermetic(tmp_path), timeout=120, cwd=tmp_path)
    rows = json.loads(done.stdout)
    by = {r["check"]: r for r in rows}
    assert set(by) >= {"machine profile", "python", "venv", "cli claude", "cli codex", "mip interpreter",
                       "bubblewrap", "user namespaces", "disk"}
    assert str(tmp_path / "bin") in by["cli claude"]["detail"] and "stand-in" in by["cli codex"]["detail"]
    assert by["machine profile"]["status"] == "ok" and str(tmp_path / "config") in by["machine profile"]["detail"]
    assert all(r["status"] in ("ok", "warn", "fail") for r in rows)
    assert done.returncode == (1 if any(r["status"] == "fail" for r in rows) else 0)


def test_a_malformed_profile_is_a_failed_check_not_a_refusal(tmp_path):
    env = _hermetic(tmp_path)
    bad = tmp_path / "machine.json"
    bad.write_text("{not json")
    env["MAPNAV_MACHINE"] = str(bad)
    done = subprocess.run([str(REPO / "mapnav"), "doctor", "--json"], capture_output=True, text=True, env=env,
                          timeout=120, cwd=tmp_path)
    rows = json.loads(done.stdout)
    assert rows[0]["check"] == "machine profile" and rows[0]["status"] == "fail" and str(bad) in rows[0]["detail"]
    assert {"python", "disk", "cli claude"} <= {r["check"] for r in rows} and done.returncode == 1


# ----- the method interpreter's source and fix: the profile asked first (round 1 fixes, T8) --------------------------
def _method_line(profile: Path):
    from mapnav_runner import machine
    [found] = [c for c in doctor.checks(machine.load(profile)) if c.check == "method interpreter"]
    return found


def test_a_profile_that_names_the_runners_python_is_named_with_the_fix_of_removing_it(tmp_path):
    """Control: a profile naming no method_python reads the default (the method environment, isolated: ok). A profile
    whose method_python is the runner's own Python is named as the profile's, with the fix of removing the key
    (scripts/setup.sh changes nothing there); one naming an isolated Python is the profile's with no note; one naming a
    Python that does not exist is a warning (the level of every interpreter only some runs need), the fix the key."""
    _needs_method_venv()
    from mapnav_runner import machine
    profile = tmp_path / "machine.json"
    profile.write_text("{}")
    default = _method_line(profile)
    assert default.status == "ok" and default.detail.startswith(
        "the method environment (.venv-method, scripts/setup.sh), "), default
    profile.write_text(json.dumps({"method_python": sys.executable}))
    shared = _method_line(profile)
    assert shared.status == "warn" and shared.detail.startswith(
        f"the machine profile's method_python (the runner's own Python: remove it to use .venv-method), "
        f"{sys.executable}: shared with the runner, it imports "), shared
    assert shared.fix == doctor.NAMED_FIX and shared.fix.startswith("remove method_python from the machine profile")
    isolated = str(machine.METHOD_VENV / "bin" / "python")
    profile.write_text(json.dumps({"method_python": isolated}))
    alone = _method_line(profile)
    assert alone.status == "ok" and alone.detail.startswith(f"the machine profile's method_python, {isolated}: "
                                                            "isolated"), alone
    profile.write_text(json.dumps({"method_python": "none/bin/python"}))
    missing = _method_line(profile)
    assert missing.status == "warn" and missing.fix == doctor.NAMED_FIX and missing.detail.startswith(
        f"the machine profile's method_python, {tmp_path / 'none' / 'bin' / 'python'}: could not be probed: "), missing


def test_the_lock_check_tells_a_difference_from_a_uv_that_cannot_answer(tmp_path):
    """uv 0.12 exits 0 for an environment as the lock pins it (the control), 1 for one that differs, and 2 for a usage
    error (an argument it does not know, as an older uv would say of ``sync --check``) or a failure of its own (a
    member's metadata it cannot build): a difference names setup as the fix; exit 2 is never "differs", and uv's own
    message reaches the check with the fix to read it."""
    venv = tmp_path / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    said = {0: "", 1: "error: The environment is outdated; run `uv sync` to update the environment",
            2: "error: unexpected argument '--check' found",
            3: "error: Failed to generate package metadata for `mip-nav @ editable+harnesses/ours/mip_nav`"}
    found = {}
    for status, words in said.items():
        uv = fake_cli(tmp_path, f"uv{status}", "")
        uv.write_text(f"#!/bin/sh\ncat >&2 <<'SAID'\n{words}\nSAID\nexit {min(status, 2)}\n")
        found[status] = doctor.method_venv_check(venv, str(uv))
    assert found[0].status == "ok" and found[0].detail == f"{venv}: as uv.lock pins it"
    assert found[1].status == "warn" and found[1].detail == f"{venv} differs from uv.lock: {said[1]}"
    assert found[1].fix == "run scripts/setup.sh (it re-syncs .venv-method)"
    assert found[2].status == "warn" and "differs" not in found[2].detail, found[2]
    for status in (2, 3):                       # an unknown flag, and a member's metadata uv cannot build: exit 2
        assert found[status].status == "warn" and found[status].detail == (
            f"{venv}: uv could not check it against uv.lock (exit 2, a usage error or uv's own failure, not a "
            f"difference: {said[status]})"), found[status]
        assert found[status].fix == "read uv's message above; if it does not know --check, update uv"


def _needs_method_venv() -> None:
    """These tests' controls read the checkout's method environment: without it they FAIL naming the fix."""
    from mapnav_runner import machine as machine_mod
    python = machine_mod.METHOD_VENV / "bin" / "python"
    if not os.access(python, os.X_OK):
        pytest.fail(f"{python} is missing: run scripts/setup.sh (it builds .venv-method)", pytrace=False)
