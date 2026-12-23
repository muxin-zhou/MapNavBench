"""The method's sandbox (fw-5, ``mapnav_runner.sandbox``): the profile's level and its refusals, the L1 probe, the
evaluation side moved into the run folder at the seal, the bubblewrap command, the outside-tool rule, and the cost of
L1 per episode measured with a fake method. Whole episodes at L0 and L1: tests/test_episode.py."""
import json
import os
import re
from pathlib import Path
import subprocess
import sys
import time

import pytest

from mapnav_runner import episode, machine as machine_mod, sandbox
from mapnav_runner.spawn import MethodLaunch


LANDMARK = "lib/python3.11/os.py"      # CPython's prefix landmark: what makes a fixture folder a Python installation


def path_of(value, key):
    return Path(value)


def test_the_profile_level_defaults_to_l0_and_reads_its_folders():
    assert sandbox.SandboxProfile.of(None, path_of) == sandbox.SandboxProfile(level="L0")
    got = sandbox.SandboxProfile.of({"level": "L1", "ro": ["/opt/cli"], "rw": ["/home/u/.claude"]}, path_of)
    assert got == sandbox.SandboxProfile(level="L1", ro=(Path("/opt/cli"),), rw=(Path("/home/u/.claude"),))


@pytest.mark.parametrize("value, reason", [
    ({"level": "L2"}, "SANDBOX_LEVEL: L2 is a container and is not set in a profile"),
    ({"level": "L9"}, "SANDBOX_LEVEL: sandbox.level 'L9' is not one of ['L0', 'L1']"),
    ({"level": "L1", "mounts": []}, "SANDBOX_PROFILE: sandbox has unknown keys ['mounts']"),
    ({"level": "L1", "ro": "/opt"}, "SANDBOX_PROFILE: sandbox.ro must be a list"),
    ({"level": "L0", "ro": ["/opt"]}, "SANDBOX_PROFILE: sandbox names ro or rw folders at L0, which mounts nothing"),
    ("L1", "SANDBOX_PROFILE: sandbox must be an object"),
])
def test_a_profile_sandbox_the_runner_cannot_read_is_refused_with_its_reason(value, reason):
    with pytest.raises(sandbox.SandboxRefused) as exc:
        sandbox.SandboxProfile.of(value, path_of)
    assert str(exc.value).startswith(reason)


def test_the_machine_profile_carries_the_sandbox_block_and_refuses_a_bad_one(tmp_path):
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"sandbox": {"level": "L1", "ro": ["cli"]}}))
    m = machine_mod.load(profile)
    assert m.sandbox == sandbox.SandboxProfile(level="L1", ro=(tmp_path / "cli",))     # relative: the profile's folder
    assert machine_mod.Machine().sandbox.level == "L0"
    profile.write_text(json.dumps({"sandbox": {"level": "L3"}}))
    with pytest.raises(ValueError, match=r"machine.json: SANDBOX_LEVEL: sandbox.level 'L3'"):
        machine_mod.load(profile)


def test_l1_is_refused_where_bubblewrap_is_missing_saying_what_to_do(monkeypatch):
    sandbox.probe.cache_clear()
    monkeypatch.setattr(sandbox.shutil, "which", lambda name: None)
    try:
        found = sandbox.probe()
        assert found["available"] is False and "bubblewrap (bwrap) is not installed" in found["problem"]
        with pytest.raises(sandbox.SandboxRefused, match="SANDBOX_UNAVAILABLE: the machine profile asks for sandbox "
                                                         "level L1, but bubblewrap"):
            sandbox.check_available(sandbox.SandboxProfile(level="L1"))
        assert sandbox.check_available(sandbox.SandboxProfile()) is None         # L0 needs nothing
    finally:
        sandbox.probe.cache_clear()


def test_l1_is_refused_where_user_namespaces_are_not_allowed(tmp_path):
    fake = tmp_path / "bwrap"
    fake.write_text("#!/bin/sh\n[ \"$1\" = --version ] && { echo 'bubblewrap 0.9.0'; exit 0; }\n"
                    "echo 'bwrap: setting up uid map: Permission denied' >&2; exit 1\n")
    fake.chmod(0o755)
    found = sandbox.probe(str(fake))
    assert found["available"] is False and found["version"] == "0.9.0"
    assert "cannot make an unprivileged user namespace here (bwrap: setting up uid map: Permission denied)" in \
        found["problem"] and "apparmor_restrict_unprivileged_userns" in found["problem"]


def test_the_evaluation_side_moves_into_the_run_folder_with_every_recorded_path(tmp_path):
    side = sandbox.evaluation_side(tmp_path / "experiments", "h", "r1")
    assert side == tmp_path / "experiments" / "evaluation-side" / "h" / "r1" and oct(side.stat().st_mode)[-3:] == "700"
    trial = tmp_path / "experiments" / "runs" / "h" / "r1"
    trial.mkdir(parents=True)
    (side / "evaluation").mkdir()
    (side / "evaluation" / "episode.json").write_text("{}")
    (side / "harness").mkdir()
    report = {"sim": {"server_args": ["--start-table", str(side / "evaluation" / "start.json"), "--x", "y"]},
              "kept": str(side) + "-other", "list": [str(side / "harness")], "n": 1}
    sandbox.settle(side, trial, report)
    assert (trial / "evaluation" / "episode.json").read_text() == "{}" and (trial / "harness").is_dir()
    assert report == {"sim": {"server_args": ["--start-table", str(trial / "evaluation" / "start.json"), "--x", "y"]},
                      "kept": str(side) + "-other", "list": [str(trial / "harness")], "n": 1}
    assert not side.exists() and not side.parent.exists()           # the harness's empty folder goes too
    sandbox.settle(side, trial, report)                             # nothing left to move: nothing happens


def test_a_run_folder_entry_under_a_side_folders_name_is_kept_aside_and_reported(tmp_path):
    """The method (L0: its cwd method/, so ../evaluation is in reach) made evaluation/ in the run folder: the evaluation
    side still moves in, what it made is kept as method_wrote_evaluation (never merged, never replaced) and the problem
    is returned for the run to fail with; a second such entry gets a numbered name."""
    side = sandbox.evaluation_side(tmp_path / "experiments", "h", "r1")
    trial = tmp_path / "experiments" / "runs" / "h" / "r1"
    (trial / "evaluation").mkdir(parents=True)
    (trial / "evaluation" / "forged.json").write_text("forged")
    (trial / "method_wrote_harness").write_text("an earlier one")
    (trial / "harness").write_text("a file, not a folder")
    for name in sandbox.SIDE_ENTRIES:
        (side / name).mkdir()
        (side / name / "real.json").write_text(name)
    problem = sandbox.settle(side, trial, {})
    assert problem.startswith("SANDBOX_RUN_FOLDER: while the method ran, something made evaluation/ (kept as "
                              "method_wrote_evaluation), harness/ (kept as method_wrote_harness.2) in the run folder")
    assert (trial / "evaluation" / "real.json").read_text() == "evaluation" and not (trial / "evaluation" /
                                                                                     "forged.json").exists()
    assert (trial / "method_wrote_evaluation" / "forged.json").read_text() == "forged"
    assert (trial / "harness" / "real.json").read_text() == "harness"
    assert (trial / "method_wrote_harness.2").read_text() == "a file, not a folder" and not side.exists()


def test_the_evaluation_side_moves_across_file_systems(tmp_path, monkeypatch):
    """A runs/ folder on another file system than the evaluation side (a symbolic link to another disk): the move
    copies (shutil.move's fallback for EXDEV) instead of failing."""
    side = sandbox.evaluation_side(tmp_path / "experiments", "h", "r1")
    trial = tmp_path / "runs" / "r1"
    trial.mkdir(parents=True)
    (side / "evaluation").mkdir()
    (side / "evaluation" / "episode.json").write_text("{}")
    real_rename = os.rename

    def cross_device(src, dst, *a, **k):
        if str(src).startswith(str(side)):
            raise OSError(18, "Invalid cross-device link")
        return real_rename(src, dst, *a, **k)
    monkeypatch.setattr(sandbox.shutil.os, "rename", cross_device)
    assert sandbox.settle(side, trial, {}) is None
    assert (trial / "evaluation" / "episode.json").read_text() == "{}" and not side.exists()


def test_l1_holds_every_gpu_device_and_the_folder_resolv_conf_points_to(tmp_path, monkeypatch):
    """Any count of GPUs (nvidia0..N), MIG's nvidia-caps and DRI; and the folder /etc/resolv.conf links to when it lies
    outside the system folders (resolvconf, NetworkManager), so the CLIs' name lookups work inside."""
    monkeypatch.setattr(sandbox.glob, "glob", lambda pattern: {
        "/dev/nvidia*": ["/dev/nvidia7", "/dev/nvidia0", "/dev/nvidiactl", "/dev/nvidia-caps"],
        "/dev/dri": ["/dev/dri"]}[pattern])
    assert sandbox.gpu_devices() == ["/dev/dri", "/dev/nvidia-caps", "/dev/nvidia0", "/dev/nvidia7", "/dev/nvidiactl"]
    (tmp_path / "resolvconf").mkdir()
    (tmp_path / "resolvconf" / "resolv.conf").write_text("nameserver 10.0.0.1\n")
    (tmp_path / "resolv.conf").symlink_to(tmp_path / "resolvconf" / "resolv.conf")
    assert sandbox.system_folders(str(tmp_path / "resolv.conf"))[-1] == str(tmp_path / "resolvconf")
    (tmp_path / "plain.conf").write_text("nameserver 10.0.0.1\n")
    assert sandbox.system_folders(str(tmp_path / "plain.conf")) == list(sandbox.SYSTEM_RO)


def test_l1_mounts_the_runs_model_folders_and_not_the_whole_model_cache(tmp_path):
    """The method's perception models: each role's model folder and the folder its links resolve to (one hub model's
    blobs), not the hub cache that holds other datasets."""
    blobs = tmp_path / "hub" / "models--org--seg" / "blobs"
    blobs.mkdir(parents=True)
    (blobs / "abc").write_text("weights")
    (tmp_path / "hub" / "datasets--other--truth").mkdir()
    model_dir = tmp_path / "inputs" / "models" / "segmentation"
    model_dir.mkdir(parents=True)
    (model_dir / "model.safetensors").symlink_to(blobs / "abc")
    semantics = {"device": "cpu", "segmentation": {"model_dir": str(model_dir)},
                 "detection": {"model_dir": str(tmp_path / "missing")}}
    assert sandbox.model_folders(semantics) == [model_dir, blobs]
    assert sandbox.model_folders({"device": "cpu"}) == []


def test_the_probe_runs_the_flags_a_run_uses(tmp_path):
    """Availability means what a run needs: the probe's sandbox has every namespace flag a run's bwrap gets."""
    seen = tmp_path / "argv"
    fake = tmp_path / "bwrap"
    fake.write_text(f"#!/bin/sh\n[ \"$1\" = --version ] && {{ echo 'bubblewrap 0.9.0'; exit 0; }}\n"
                    f"echo \"$@\" > {seen}\n")
    fake.chmod(0o755)
    assert sandbox.probe(str(fake))["available"] is True
    assert seen.read_text().split()[:len(sandbox.NAMESPACE_FLAGS)] == list(sandbox.NAMESPACE_FLAGS)
    argv = sandbox.bwrap_argv("/usr/bin/bwrap", sandbox.Mounts(), cwd=tmp_path, home=None)
    assert argv[1:1 + len(sandbox.NAMESPACE_FLAGS)] == list(sandbox.NAMESPACE_FLAGS)


def test_the_bwrap_command_holds_the_system_read_only_and_the_run_mounts_parents_first(tmp_path):
    (tmp_path / "run" / "inputs").mkdir(parents=True)
    (tmp_path / "run" / "method").mkdir()
    profile = sandbox.SandboxProfile(level="L1", rw=(tmp_path / "login",), ro=(tmp_path / "missing",))
    (tmp_path / "login").mkdir()
    mounts = sandbox.run_mounts(profile, inputs=tmp_path / "run" / "inputs", method=tmp_path / "run" / "method",
                                env={"PYTHONPATH": os.pathsep.join([str(tmp_path / "run"), "/nowhere"])},
                                python=sys.executable, sockets=["/tmp/s.sock"])
    assert str(tmp_path / "missing") not in mounts.ro and "/nowhere" not in mounts.ro       # absent: left out
    assert mounts.rw == (str(tmp_path / "run" / "method"), str(tmp_path / "login"))
    assert mounts.sockets == ("/tmp/s.sock",)       # kept although not made yet: the relay makes its socket later
    argv = sandbox.bwrap_argv("/usr/bin/bwrap", mounts, cwd=tmp_path / "run" / "method", home="/home/u")
    assert argv[:5] == ["/usr/bin/bwrap", "--die-with-parent", "--unshare-all", "--share-net", "--new-session"]
    assert argv[-3:] == ["--chdir", str(tmp_path / "run" / "method"), "--"]
    assert ["--ro-bind", "/usr", "/usr"] == argv[argv.index("/usr") - 1:argv.index("/usr") + 2]
    assert argv.index("--tmpfs") < argv.index(str(tmp_path / "run"))      # binds come after the private /tmp
    assert argv.index(str(tmp_path / "run")) < argv.index(str(tmp_path / "run" / "inputs"))   # parents first


def test_a_test_areas_outside_tool_needs_l1():
    assert sandbox.outside_tool_problem("L0", "test", ["cell=map2world_free_tool"]).startswith(
        "SANDBOX_OUTSIDE_TOOL: the run attaches an outside MCP server (cell=map2world_free_tool) on a test area")
    assert sandbox.outside_tool_problem("L1", "test", ["cell=map2world_free_tool"]) is None
    assert sandbox.outside_tool_problem("L0", "dev", ["cell=map2world_free_tool"]) is None
    assert sandbox.outside_tool_problem("L0", "test", []) is None


def test_the_runner_refuses_an_outside_tool_run_on_a_test_area_below_l1_before_anything_starts():
    class Design:
        def outside_tools_in(self, options):
            return ["cell=map2world_free_tool"] if options.get("cell") == "map2world_free_tool" else []

    class Spec:
        split, options = "test", {"cell": "map2world_free_tool"}
    with pytest.raises(episode.Refused, match="SANDBOX_OUTSIDE_TOOL"):
        episode.check_sandbox(Spec(), machine_mod.Machine(), Design())
    Spec.options = {"cell": "map2world_minimal"}
    episode.check_sandbox(Spec(), machine_mod.Machine(), Design())          # no outside tool: it runs at L0


def test_the_contract_names_the_option_values_that_attach_an_outside_tool():
    from mapnav_agent.config import chosen_option_values, option_values_problems
    options = [{"name": "cell", "values": ["minimal", "tool", "jev"]}]
    assert option_values_problems({"cell": ["tool"]}, options) == []
    assert option_values_problems({"cel": ["tool"]}, options) == ["'cel' is not one of its options ['cell']"]
    assert option_values_problems({"cell": ["nope"]}, options)[0].startswith("cell: some of its values")
    assert chosen_option_values({"cell": ["tool"]}, options, {"cell": "tool"}) == ["cell=tool"]
    assert chosen_option_values({"cell": ["tool"]}, options, None) == []          # the default, minimal


def test_a_free_option_value_is_one_of_the_option_s_values_and_calls_no_provider():
    """fw-13: ``free_options`` names option values whose runs call no model, so a value its ``option_providers`` calls a
    provider for is refused, naming it; an unknown value is refused as any table of option values is."""
    from mapnav_agent.config import free_options_problems
    options = [{"name": "cell", "values": ["minimal", "free", "jev"]}]
    assert free_options_problems({"cell": ["free"]}, options, {"cell": {"jev": ["typesafe"]}}) == []
    assert free_options_problems({"cell": ["jev"]}, options, {"cell": {"jev": ["typesafe"]}}) == [
        "cell=jev: its option_providers calls ['typesafe'] in a run of it, so it is not free"]
    assert free_options_problems({"cell": ["nope"]}, options, {})[0].startswith("cell: some of its values")


def _confined(level, tmp_path, n):
    """``n`` launches of a fake method (python -c pass) at ``level``, through confine and wrap, timed."""
    run = tmp_path / level
    (run / "inputs").mkdir(parents=True)
    (run / "method").mkdir()
    launch = MethodLaunch(argv=(sys.executable, "-c", "pass"), env=(("PATH", os.environ["PATH"]),
                                                                      ("HOME", str(Path.home()))),
                          cwd=run / "method", console=run / "console.log")
    wrapped = sandbox.confine(sandbox.SandboxProfile(level=level), launch, inputs=run / "inputs",
                              method=run / "method", python=sys.executable, sockets=[]).wrap(launch)
    t0 = time.perf_counter()
    for _ in range(n):
        with open(launch.console, "a") as out:
            assert wrapped.start(out).wait(60) == 0
    return (time.perf_counter() - t0) / n


STOPPED_METHOD = """
import signal, sys, time
def stopped(signum, frame):
    open(sys.argv[1], "w").write(str(signum))
    sys.exit(130)
signal.signal(signal.SIGINT, stopped)
open(sys.argv[2], "w").write("ready")
time.sleep(60)
"""


@pytest.mark.parametrize("level", ["L0", "L1"])
def test_the_stop_signal_reaches_the_method_itself_at_every_level(tmp_path, level):
    """The supervisor's stop (supervise.stop_method: SIGINT) reaches the method's own process, at L1 inside bubblewrap
    (which forwards none) as at L0: it runs its handler and exits with its own status. The time from the signal to
    the method's exit is printed for the hand-off."""
    from mapnav_runner import supervise
    if level == "L1" and not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
    run = tmp_path / level
    (run / "inputs").mkdir(parents=True)
    (run / "method").mkdir()
    (run / "method" / "m.py").write_text(STOPPED_METHOD)
    out, ready = run / "method" / "stopped", run / "method" / "ready"
    launch = MethodLaunch(argv=(sys.executable, str(run / "method" / "m.py"), str(out), str(ready)),
                          env=(("PATH", os.environ["PATH"]), ("HOME", str(Path.home()))), cwd=run / "method",
                          console=run / "console.log")
    wrapped = sandbox.confine(sandbox.SandboxProfile(level=level), launch, inputs=run / "inputs",
                              method=run / "method", python=sys.executable, sockets=[]).wrap(launch)
    assert wrapped.confined is (level == "L1")
    with open(launch.console, "a") as stream:
        proc = wrapped.start(stream)
        while not ready.exists() and proc.poll() is None:      # its handler is set: a stop now is a real test
            time.sleep(0.01)
        t0 = time.perf_counter()
        supervise.stop_method(proc)
        took = time.perf_counter() - t0
    assert proc.returncode == 130 and out.read_text() == "2", (proc.returncode, launch.console.read_text())
    print(f"\n{level}: stopped in {took * 1000:.1f} ms")


def test_the_cost_of_l1_per_episode_with_a_fake_method(tmp_path):
    """The overhead of one L1 launch over L0 (a Python that does nothing), printed for the hand-off; the bound is
    loose (a loaded machine), the measured value is what counts."""
    if not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
    l0, l1 = _confined("L0", tmp_path, 5), _confined("L1", tmp_path, 5)
    print(f"\nL0 {l0 * 1000:.1f} ms, L1 {l1 * 1000:.1f} ms per launch: L1 costs {(l1 - l0) * 1000:.1f} ms")
    assert l1 - l0 < 5.0


def test_the_record_names_the_staged_eval_client_by_its_tree_hash(tmp_path):
    """mapnav.sandbox/2: ``Confinement.record`` writes the whole record, the staged eval client's tree hash (its
    folder's name) included; a confinement with no client (none spawned) records null."""
    launch = MethodLaunch(argv=(sys.executable, "-c", "pass"), env=(("PATH", os.environ["PATH"]),),
                          cwd=tmp_path, console=tmp_path / "console.log")
    client = tmp_path / "eval-client" / ("ab" * 32)
    kept = sandbox.confine(sandbox.SandboxProfile(level="L0"), launch, inputs=tmp_path, method=tmp_path,
                           python=sys.executable, sockets=[], eval_client=client).record()
    assert kept["schema"] == sandbox.SCHEMA == "mapnav.sandbox/2" and kept["eval_client_sha256"] == "ab" * 32
    assert sandbox.Confinement(level="L0").record()["eval_client_sha256"] is None


def _uv_like(root, *, relative=False):
    """A fixture tree shaped like uv's: ``base/cpython-3.11.16/bin/python3.11`` (the file), ``base/cpython-3.11`` a
    directory link to it, and a venv whose ``bin/python`` is a file link into the linked directory, its pyvenv.cfg's
    ``home`` through the linked directory too. ``relative``: both links are written relative to their folders."""
    real = root / "base" / "cpython-3.11.16"
    (real / "bin").mkdir(parents=True)
    (real / "bin" / "python3.11").write_text("")
    _tree(real, {LANDMARK: None})
    short = root / "base" / "cpython-3.11"
    short.symlink_to("cpython-3.11.16" if relative else real)
    venv = root / "venv"
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to("../../base/cpython-3.11/bin/python3.11" if relative
                                         else short / "bin" / "python3.11")
    (venv / "pyvenv.cfg").write_text(f"home = {short / 'bin'}\nversion_info = 3.11\n")
    return venv, short, real


@pytest.mark.parametrize("relative", [False, True])
def test_the_links_a_python_is_reached_through_are_each_recreated_in_the_sandbox(tmp_path, relative):
    """uv's two hops (a file link into a directory link), written absolute or relative: the chain names both links
    with their targets as written and ends at the real file; the venv and the real base installation are the folders;
    the link inside the venv (a held folder) is not recreated, the directory link is, after the private $HOME and
    before nothing that needs it."""
    venv, short, real = _uv_like(tmp_path, relative=relative)
    links, end = sandbox.link_chain(str(venv / "bin" / "python"))
    assert end == str(real / "bin" / "python3.11") == os.path.realpath(venv / "bin" / "python")
    assert links == [(str(venv / "bin" / "python"), os.readlink(venv / "bin" / "python")),
                     (str(short), os.readlink(short))]
    assert sandbox.python_links(str(venv / "bin" / "python")) == links     # the pyvenv home adds no new link
    assert sandbox.python_folders(str(venv / "bin" / "python")) == [str(venv), *_parts(real)]
    (tmp_path / "run" / "inputs").mkdir(parents=True)
    (tmp_path / "run" / "method").mkdir()
    mounts = sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), inputs=tmp_path / "run" / "inputs",
                                method=tmp_path / "run" / "method", env={"HOME": str(tmp_path / "home")},
                                python=str(venv / "bin" / "python"), sockets=[])
    assert mounts.links == ((str(short), os.readlink(short)),)
    assert str(venv) in mounts.ro and set(_parts(real)) <= set(mounts.ro) and str(short) not in mounts.ro
    assert str(real) not in mounts.ro                       # the installation's parts, never its folder
    assert mounts.as_dict()["links"] == [[str(short), os.readlink(short)]]
    argv = sandbox.bwrap_argv("/usr/bin/bwrap", mounts, cwd=tmp_path / "run" / "method", home=str(tmp_path / "home"))
    at = argv.index(str(short))
    assert argv[at - 2:at + 1] == ["--symlink", os.readlink(short), str(short)]
    assert argv.index(str(tmp_path / "home")) < at          # made in the private $HOME, not hidden by it
    assert argv.count("--symlink") == sum(os.path.islink(p) for p in sandbox.system_folders()) + 1


def test_a_plain_python_mounts_its_installations_parts_and_recreates_no_link(tmp_path):
    """Control: an interpreter reached through no link, in no venv (no pyvenv.cfg) and in an installation (its folder
    holds CPython's landmark lib/python3.11/os.py), gives that installation's parts (its interpreter file, ``lib/``,
    ``lib64/``, ``ssl/``) and nothing else: not the installation's folder, nor its ``share/``, ``include/`` or
    ``etc/``; no recreated link, and a record without ``links``. (A system Python's parts, under ``/usr``, are shown
    already and give no mount: ``test_a_system_python_starts_and_mounts_nothing_beyond_the_system_folders``.)"""
    plain = tmp_path / "plain"
    _tree(plain, {"bin/python3": None, LANDMARK: None, "lib64/x.so": None, "ssl/cert.pem": None,
                  "share/keyrings/login.keyring": None, "include/h.h": None, "etc/conf": None})
    exe = str(plain / "bin" / "python3")
    assert sandbox.link_chain(exe) == ([], exe) and sandbox.python_links(exe) == []
    assert sandbox.python_folders(exe) == [str(plain / n) for n in ("bin/python3", "lib", "lib64", "ssl")]
    mounts = sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), inputs=tmp_path / "in", method=tmp_path / "in",
                                env={}, python=exe, sockets=[])
    assert mounts.links == () and "links" not in mounts.as_dict()
    assert mounts.ro == tuple(str(plain / n) for n in ("bin/python3", "lib", "lib64", "ssl"))


def _parts(prefix, name="python3.11"):
    """What L1 mounts of a fixture installation (its interpreter ``bin/<name>``, its landmark in lib/): the
    interpreter file and lib/."""
    return [str(Path(prefix) / "bin" / name), str(Path(prefix) / "lib")]


def _tree(root, spec):
    """``spec``: {path: target} for links, {path: None} for an empty file, {path: FileText(text)} for a file holding
    ``text``; folders made as needed."""
    for rel, target in spec.items():
        path = root / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        if target is None or isinstance(target, FileText):
            path.write_text(target or "")
        else:
            path.symlink_to(target)


class FileText(str):
    """A file's text in a ``_tree`` spec (a plain string there is a link's target)."""


VENV_CFG = FileText("version_info = 3.11\n")   # a pyvenv.cfg without home: what makes a fixture folder a venv


def test_each_kind_of_link_on_the_way_is_followed_given_or_gone_through_by_name(tmp_path):
    """One lookup meets each kind: ``sys`` a link inside a shown folder (followed, not given), ``m/in`` a link
    strictly inside a mount (followed, not given), ``hold`` a link that holds a mount (gone through by name), ``free``
    any other link (given and followed). Control: with nothing shown or mounted all four are given, and the end is
    the real path."""
    _tree(tmp_path, {"real/file": None, "holdreal/m/in": str(tmp_path / "sys" / "x"), "hold": "holdreal",
                     "sys/x": "../free/file", "free": "real"})
    start = str(tmp_path / "hold" / "m" / "in")
    links, end = sandbox.link_chain(start)
    assert [link for link, _ in links] == [str(tmp_path / n) for n in ("hold", "holdreal/m/in", "sys/x", "free")]
    assert end == os.path.realpath(start) == str(tmp_path / "real" / "file")
    links, end = sandbox.link_chain(start, shown=[str(tmp_path / "sys")], mounted=[str(tmp_path / "hold" / "m")])
    assert links == [(str(tmp_path / "free"), "real")]
    assert end == str(tmp_path / "real" / "file")


def test_a_python_whose_links_loop_is_refused_with_its_reason(tmp_path):
    (tmp_path / "a").symlink_to(tmp_path / "b")
    (tmp_path / "b").symlink_to(tmp_path / "a")
    assert sandbox.link_chain(str(tmp_path / "c")) == ([], str(tmp_path / "c"))       # control: no link, no refusal
    with pytest.raises(sandbox.SandboxRefused, match=r"SANDBOX_PYTHON: .*/a goes through more than 40 symbolic links"):
        sandbox.link_chain(str(tmp_path / "a"))


def test_a_venv_whose_home_goes_through_a_link_of_its_own_gets_that_link_and_its_real_folder(tmp_path):
    """pyvenv.cfg's ``home`` is the interpreter's way to its standard library: a venv whose ``bin/python`` is a
    plain file (a ``--copies`` venv) and whose ``home`` goes through a directory link gives that link and the
    installation it leads to. Without its pyvenv.cfg the same file is in no venv and no installation, and is refused
    by that reason."""
    _tree(tmp_path, {"base/cpython-3.11.16/bin/python3.11": None, "base/cpython-3.11": "cpython-3.11.16",
                     f"base/cpython-3.11.16/{LANDMARK}": None, "venv/bin/python": None,
                     "run/inputs/.keep": None, "run/method/.keep": None})
    venv, short, real = tmp_path / "venv", tmp_path / "base" / "cpython-3.11", tmp_path / "base" / "cpython-3.11.16"
    exe = str(venv / "bin" / "python")
    with pytest.raises(sandbox.SandboxRefused, match=r"^SANDBOX_PYTHON: the method's Python .*/venv/bin/python \(its "
                                                      r"file .*\) is in no virtual environment .* and no Python "
                                                      r"installation"):
        sandbox.python_view(exe)
    (venv / "pyvenv.cfg").write_text(f"home = {short / 'bin'}\nversion_info = 3.11\n")
    assert sandbox.python_view(exe) == ([(str(short), "cpython-3.11.16")], [str(venv), *_parts(real)])
    mounts = sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), inputs=tmp_path / "run" / "inputs",
                                method=tmp_path / "run" / "method", env={"HOME": str(tmp_path / "home")},
                                python=exe, sockets=[])
    assert mounts.links == ((str(short), "cpython-3.11.16"),)
    assert mounts.ro == (str(tmp_path / "run" / "inputs"), str(venv), *_parts(real))


def _linked_venv(root, interpreter=None, real="real"):
    """A venv reached through a directory link (``alias`` -> ``real``, the venv at ``alias/env``) whose ``bin/python``
    is a relative link (``../../pythons/cpython-3.11/bin/<name>``) into a directory link of its own. ``interpreter``:
    a real interpreter's file to end at (its base installation linked), else a fixture file."""
    if interpreter is None:
        _tree(root, {f"{real}/pythons/cpython-3.11.16/bin/python3.11": None,
                     f"{real}/pythons/cpython-3.11.16/{LANDMARK}": None})
        target, name = "cpython-3.11.16", "python3.11"
    else:
        target, name = str(Path(interpreter).parent.parent), Path(interpreter).name
    _tree(root, {f"{real}/pythons/cpython-3.11": target,
                 f"{real}/env/bin/python": f"../../pythons/cpython-3.11/bin/{name}", f"{real}/env/pyvenv.cfg": VENV_CFG,
                 "alias": real, "run/inputs/.keep": None, "run/method/.keep": None})
    return str(root / "alias" / "env" / "bin" / "python")


def test_a_venv_reached_through_a_directory_link_is_looked_up_as_the_sandbox_will(tmp_path):
    """The venv is mounted at ``alias/env``, so ``alias`` is a directory in the sandbox, not a link: ``bin/python``'s
    relative target lands under ``alias/``, and the link and base installation it meets are made and mounted there,
    not at their real paths under ``real/``."""
    exe = _linked_venv(tmp_path)
    mounts = sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), inputs=tmp_path / "run" / "inputs",
                                method=tmp_path / "run" / "method", env={"HOME": str(tmp_path / "home")},
                                python=exe, sockets=[])
    alias = tmp_path / "alias"
    assert mounts.links == ((str(alias / "pythons" / "cpython-3.11"), "cpython-3.11.16"),)
    assert mounts.ro == (str(tmp_path / "run" / "inputs"), str(alias / "env"),
                         *_parts(alias / "pythons" / "cpython-3.11.16"))


@pytest.mark.parametrize("real, refused", [("real", False), ("deep/real", True)])
def test_going_back_out_of_a_link_the_sandbox_shows_as_a_folder_is_refused_where_it_lands_elsewhere(tmp_path, real,
                                                                                                      refused):
    """``..`` out of ``alias`` (a directory in the sandbox) lands at alias's parent inside and at its target's parent
    outside. Control: with the target beside the link (``real``) the two are one folder and the lookup goes on; with
    the target one folder deeper (``deep/real``) they differ, and it is refused by name."""
    exe = _linked_venv(tmp_path, real=real)
    python = tmp_path / real / "env" / "bin" / "python"
    python.unlink()
    python.symlink_to("../../../outside/bin/python3")
    _tree(tmp_path, {"outside/bin/python3": None, f"outside/{LANDMARK}": None})
    kw = dict(inputs=tmp_path / "run" / "inputs", method=tmp_path / "run" / "method",
              env={"HOME": str(tmp_path / "home")}, python=exe, sockets=[])
    if not refused:
        assert sandbox.python_view(exe, mounted=[str(tmp_path / "alias" / "env")])[1][-2:] == \
            _parts(tmp_path / "outside", "python3")
        assert sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), **kw).links == ()
        return
    with pytest.raises(sandbox.SandboxRefused, match=r"^SANDBOX_PYTHON: .*/alias/env/bin/python goes back \(\.\.\) "
                                                      r"out of .*/alias, a symbolic link the L1 sandbox shows as a "
                                                      r"folder"):
        sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), **kw)


def test_a_venv_folder_that_is_itself_a_link_is_a_folder_in_the_sandbox(tmp_path):
    """The venv mounted at ``env`` (a link to ``env-3.11``) is a directory inside, so its ``bin/python`` is the
    mount's and is not recreated; only the directory link it leads to is. Control: with nothing mounted the lookup
    follows ``env`` and gives all three links."""
    _tree(tmp_path, {"base/cpython-3.11.16/bin/python3.11": None, "base/cpython-3.11": "cpython-3.11.16",
                     f"base/cpython-3.11.16/{LANDMARK}": None,
                     "env-3.11/bin/python": str(tmp_path / "base" / "cpython-3.11" / "bin" / "python3.11"),
                     "env-3.11/pyvenv.cfg": VENV_CFG, "env": "env-3.11", "run/inputs/.keep": None, "run/method/.keep": None})
    exe = str(tmp_path / "env" / "bin" / "python")
    assert [link for link, _ in sandbox.python_links(exe)] == \
        [str(tmp_path / n) for n in ("env", "env-3.11/bin/python", "base/cpython-3.11")]
    mounts = sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), inputs=tmp_path / "run" / "inputs",
                                method=tmp_path / "run" / "method", env={"HOME": str(tmp_path / "home")},
                                python=exe, sockets=[])
    assert mounts.links == ((str(tmp_path / "base" / "cpython-3.11"), "cpython-3.11.16"),)
    assert mounts.ro == (str(tmp_path / "run" / "inputs"), str(tmp_path / "env"),
                         *_parts(tmp_path / "base" / "cpython-3.11.16"))


def _linked_home(root, interpreter=None):
    """A private $HOME under a directory link (``alias`` -> ``real``, HOME ``alias/u``, as /home -> /data/home on a
    cluster), and a venv at ``venv/`` whose ``bin/python`` names its interpreter through that HOME and a directory link
    there, as uv writes it. Gives (the venv's python, HOME)."""
    if interpreter is None:
        _tree(root, {"real/u/uv/cpython-3.11.16/bin/python3.11": None,
                     f"real/u/uv/cpython-3.11.16/{LANDMARK}": None})
        target, name = "cpython-3.11.16", "python3.11"
    else:
        target, name = str(Path(interpreter).parent.parent), Path(interpreter).name
    home = root / "alias" / "u"
    _tree(root, {"real/u/uv/cpython-3.11": target, "alias": "real",
                 "venv/bin/python": str(home / "uv" / "cpython-3.11" / "bin" / name), "venv/pyvenv.cfg": VENV_CFG,
                 "run/inputs/.keep": None, "run/method/.keep": None})
    return str(root / "venv" / "bin" / "python"), str(home)


def test_a_link_above_the_private_home_is_a_folder_and_the_links_below_it_are_made_where_the_sandbox_looks(tmp_path):
    """``alias`` holds the private $HOME, so bubblewrap makes it a directory: it is not recreated, and the directory
    link under HOME is made at ``alias/u/...`` (inside the tmpfs, after it), not at its real path under ``real/``.
    Control: with HOME elsewhere the same tree recreates ``alias`` and keys the next link at its real path."""
    exe, home = _linked_home(tmp_path)
    profile = sandbox.SandboxProfile(level="L1")
    kw = dict(inputs=tmp_path / "run" / "inputs", method=tmp_path / "run" / "method", python=exe, sockets=[])
    elsewhere = sandbox.run_mounts(profile, env={"HOME": str(tmp_path / "home")}, **kw)
    assert elsewhere.links == ((str(tmp_path / "alias"), "real"),
                               (str(tmp_path / "real" / "u" / "uv" / "cpython-3.11"), "cpython-3.11.16"))
    mounts = sandbox.run_mounts(profile, env={"HOME": home}, **kw)
    short = os.path.join(home, "uv", "cpython-3.11")
    assert mounts.links == ((short, "cpython-3.11.16"),)
    assert list(mounts.ro[-2:]) == _parts(os.path.join(home, "uv", "cpython-3.11.16"))
    argv = sandbox.bwrap_argv("/usr/bin/bwrap", mounts, cwd=tmp_path / "run" / "method", home=home)
    assert argv[argv.index(short) - 2:argv.index(short) + 1] == ["--symlink", "cpython-3.11.16", short]
    assert argv.index("--tmpfs", argv.index("/tmp") + 1) < argv.index(short)
    assert argv[argv.index("--tmpfs", argv.index("/tmp") + 1) + 1] == home
    assert str(tmp_path / "alias") not in argv


def test_folders_that_do_not_settle_are_refused_with_their_reason(tmp_path, monkeypatch):
    """The mounts are looked up again with the folders the last round gave until they settle; a uv-like venv needs
    two rounds. Control: it settles at the default bound; with one round allowed it is refused by name."""
    venv, _, real = _uv_like(tmp_path)
    (tmp_path / "run" / "inputs").mkdir(parents=True)
    (tmp_path / "run" / "method").mkdir()
    kw = dict(inputs=tmp_path / "run" / "inputs", method=tmp_path / "run" / "method",
              env={"HOME": str(tmp_path / "home")}, python=str(venv / "bin" / "python"), sockets=[])
    assert str(real / "lib") in sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), **kw).ro
    monkeypatch.setattr(sandbox, "MAX_VIEW_ROUNDS", 1)
    with pytest.raises(sandbox.SandboxRefused, match=r"^SANDBOX_PYTHON: the folders .*/venv/bin/python needs in the "
                                                      r"L1 sandbox did not settle in 1 rounds"):
        sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), **kw)


def _two_hop(root, interpreter, relative):
    base = Path(interpreter).parent.parent
    short = root / "pythons" / "cpython-short"
    _tree(root, {"pythons/cpython-short": os.path.relpath(base, short.parent) if relative else str(base),
                 "env/bin/python": (f"../../pythons/cpython-short/bin/{Path(interpreter).name}" if relative
                                    else str(short / "bin" / Path(interpreter).name)),
                 "run/inputs/.keep": None, "run/method/.keep": None})
    return str(root / "env" / "bin" / "python"), str(Path.home())


@pytest.mark.parametrize("layout", ["two-hop", "two-hop-relative", "linked-venv", "linked-home"])
def test_an_l1_method_starts_a_python_reached_through_links(tmp_path, layout):
    """End to end under bubblewrap: a Python through each layout to this machine's real interpreter starts at L1 with
    the ``sys.prefix`` and ``sys.base_prefix`` it has outside: uv's two hops (a file link into a directory link, absolute or relative), a venv reached through a directory
    link with a relative ``bin/python``, and a private $HOME under a directory link. Control first: the same launch
    with the recreated links taken out fails, saying the interpreter is not there, so the instrument sees a dangling
    link."""
    from dataclasses import replace
    if not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
    real = os.path.realpath(sys.executable)
    if layout.startswith("two-hop"):
        exe, home = _two_hop(tmp_path, real, relative=layout.endswith("relative"))
    elif layout == "linked-venv":
        exe, home = _linked_venv(tmp_path, real), str(Path.home())
    else:
        exe, home = _linked_home(tmp_path, real)
    assert len(sandbox.link_chain(exe)[0]) >= 2
    run = tmp_path / "run"
    launch = MethodLaunch(argv=(exe, "-c", PROBE), env=(("PATH", os.environ["PATH"]), ("HOME", home)),
                          cwd=run / "method", console=run / "console.log")
    confined = sandbox.confine(sandbox.SandboxProfile(level="L1"), launch, inputs=run / "inputs",
                               method=run / "method", python=exe, sockets=[])
    assert confined.mounts.links
    dangling = replace(confined, mounts=replace(confined.mounts, links=()))
    with open(launch.console, "a") as out:
        assert dangling.wrap(launch).start(out).wait(60) != 0
    assert "No such file or directory" in launch.console.read_text()
    with open(launch.console, "w") as out:
        assert confined.wrap(launch).start(out).wait(60) == 0, launch.console.read_text()
    inside = json.loads(launch.console.read_text().strip().splitlines()[-1])
    assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(exe)      # the same Python as outside


# ----- a Python's folders are found by what they are, and bounded (package r1-sandbox-bound) -------------------------
REAL = os.path.realpath(sys.executable)              # this venv's base interpreter's file (uv's cpython-3.11.<patch>)
REAL_BASE = os.path.realpath(sys.base_prefix)        # its installation (holds lib/python3.11/os.py)
REAL_PARTS = (REAL, *(os.path.join(REAL_BASE, n) for n in sandbox.INSTALLATION_PARTS
                                       if os.path.isdir(os.path.join(REAL_BASE, n))))   # what L1 mounts of it
# Run by the method's Python inside the sandbox: whether each named file reads, and the interpreter's prefixes.
# A start alone does not show the shared libraries are there: it imports what needs them (each "ok" or its error); an
# argument "so:<path>" is a shared library to load (ctypes) and "import:<name>" a module to import, each reported as
# "read" when it loads.
PROBE = r"""
import importlib, json, sys
seen, imports = {}, {}
for name in ("ssl", "ctypes", "sqlite3", "zlib", "_hashlib"):
    try:
        importlib.import_module(name)
        imports[name] = "ok"
    except Exception as exc:
        imports[name] = f"{type(exc).__name__}: {exc}"
for path in sys.argv[1:]:
    try:
        if path.startswith("so:"):
            import ctypes
            ctypes.CDLL(path[3:])
        elif path.startswith("import:"):
            importlib.import_module(path[7:])
        else:
            open(path).read()
        seen[path] = "read"
    except (OSError, ImportError) as exc:
        seen[path] = type(exc).__name__
print(json.dumps({"seen": seen, "imports": imports, "prefix": sys.prefix, "base_prefix": sys.base_prefix}))
"""
IMPORTS_OK = {name: "ok" for name in ("ssl", "ctypes", "sqlite3", "zlib", "_hashlib")}


def _prefixes_outside(python):
    out = subprocess.run([python, "-c", PROBE], capture_output=True, text=True, check=True)
    found = json.loads(out.stdout)
    return found["prefix"], found["base_prefix"]


def _needs_l1():
    if not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")


def _run_folder(root):
    """A run's inputs/ (holding ``control.txt``, which the sandbox mounts: the probe's control) and method/."""
    run = root / "run"
    (run / "inputs").mkdir(parents=True, exist_ok=True)
    (run / "method").mkdir(exist_ok=True)
    (run / "inputs" / "control.txt").write_text("mounted")
    return run, run / "inputs" / "control.txt"


def _inside(python, home, files, run, *, profile=None, sockets=(), path=None):
    """PROBE run by ``python`` in the L1 sandbox the real ``confine`` gives a launch: (its mounts, its answer)."""
    launch = MethodLaunch(argv=(python, "-c", PROBE, *map(str, files)),
                          env=(("PATH", path or os.environ["PATH"]), ("HOME", str(home))), cwd=run / "method",
                          console=run / "console.log")
    confined = sandbox.confine(profile or sandbox.SandboxProfile(level="L1"), launch, inputs=run / "inputs",
                               method=run / "method", python=python, sockets=list(sockets))
    with open(launch.console, "w") as out:
        status = confined.wrap(launch).start(out).wait(60)
    text = launch.console.read_text()
    assert status == 0, text
    return confined.mounts, json.loads(text.strip().splitlines()[-1])


def _exposed(root, case):
    """Each layout the review found mounting too much, built under ``root`` (a fixture HOME at ``root/home``): (the
    method's Python, the file the old mounts exposed, the Python folders now expected, the links now expected)."""
    home = root / "home"
    home.mkdir()
    truth = Path("checkout") / "data" / "truth" / "secret.json"
    keyring = Path(".local") / "share" / "keyrings" / "secret.json"
    venv = root / "venv"
    if case == "bin-python3":                       # was: '/' mounted (two levels above /bin/python3)
        python, secret, folders, links = "/bin/python3", root / "elsewhere" / truth, (), ()
    elif case == "home-bin-link":                   # was: $HOME mounted over the private one
        _tree(home, {"bin/python": "/usr/bin/python3"})
        python, secret, folders = str(home / "bin" / "python"), home / truth, ()
        links = ((python, "/usr/bin/python3"),)
    elif case == "uv-links-venv":                   # was: ~/.local mounted (the parent of pyvenv.cfg's home)
        _tree(root, {"home/.local/bin/python3.11": REAL, "venv/bin/python": str(home / ".local/bin/python3.11"),
                     "venv/pyvenv.cfg": FileText(f"home = {home / '.local' / 'bin'}\nversion_info = 3.11\n")})
        python, secret, folders = str(venv / "bin" / "python"), home / keyring, (str(venv), *REAL_PARTS)
        links = ((str(home / ".local/bin/python3.11"), REAL),)
    elif case == "uv-links-direct":                 # was: ~/.local mounted (two levels above the given path)
        _tree(root, {"home/.local/bin/python3.11": REAL})
        python, secret, folders = str(home / ".local/bin/python3.11"), home / keyring, REAL_PARTS
        links = ((python, REAL),)
    elif case == "home-is-root":                    # was: '/' mounted (pyvenv.cfg home = /, its "parent")
        _tree(root, {"venv/bin/python": REAL, "venv/pyvenv.cfg": FileText("home = /\nversion_info = 3.11\n")})
        python, secret, folders, links = str(venv / "bin" / "python"), root / "elsewhere" / truth, \
            (str(venv), *REAL_PARTS), ()
    else:                                           # home-missing; was: $HOME mounted, the parent of a missing ~/bin
        _tree(root, {"venv/bin/python": REAL,
                     "venv/pyvenv.cfg": FileText(f"home = {home / 'bin'}\nversion_info = 3.11\n")})
        python, secret, folders, links = str(venv / "bin" / "python"), home / truth, (str(venv), *REAL_PARTS), ()
    _tree(secret.parent, {secret.name: FileText("truth")})
    return python, home, secret, folders, links


EXPOSED = ["bin-python3", "home-bin-link", "uv-links-venv", "uv-links-direct", "home-is-root", "home-missing"]


@pytest.mark.parametrize("case", EXPOSED)
def test_a_pythons_mounts_hold_no_root_no_home_and_no_folder_chosen_by_position(tmp_path, case):
    """The computed mounts of each layout the review found: exactly inputs/ and the Python's venv and installation
    (none for a system Python, which /usr already shows), never '/', the fixture $HOME or a folder two levels up."""
    python, home, _, folders, links = _exposed(tmp_path, case)
    run, _ = _run_folder(tmp_path)
    mounts = sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), inputs=run / "inputs", method=run / "method",
                                env={"HOME": str(home)}, python=python, sockets=[])
    assert mounts.ro == (str(run / "inputs"), *folders) and mounts.links == links
    assert "/" not in mounts.ro and str(home) not in mounts.ro and str(home / ".local") not in mounts.ro


@pytest.mark.parametrize("case", EXPOSED)
def test_a_file_the_old_mounts_exposed_cannot_be_read_inside_while_a_mounted_one_can(tmp_path, case):
    """End to end under bubblewrap: from inside, the probe reads inputs/control.txt (the control: a live probe) and
    cannot read the marker planted where the old mounts reached; the Python has its outside prefixes."""
    _needs_l1()
    python, home, secret, _, _ = _exposed(tmp_path, case)
    run, control = _run_folder(tmp_path)
    assert secret.read_text() == "truth"                        # it is there, outside
    _, inside = _inside(python, home, [control, secret], run)
    assert inside["seen"] == {str(control): "read", str(secret): "FileNotFoundError"}, inside
    assert inside["imports"] == IMPORTS_OK, inside
    assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(python)


def test_a_venv_at_the_private_home_is_refused_naming_it(tmp_path):
    """Control: the venv with $HOME elsewhere is mounted; with $HOME the venv's own folder it is refused, before
    bubblewrap starts, by name."""
    venv = tmp_path / "u"
    _tree(venv, {"bin/python": REAL, "pyvenv.cfg": VENV_CFG})
    run, _ = _run_folder(tmp_path)
    python = str(venv / "bin" / "python")
    kw = dict(inputs=run / "inputs", method=run / "method", python=python, sockets=[])
    assert str(venv) in sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), env={"HOME": str(tmp_path / "h")},
                                           **kw).ro
    launch = MethodLaunch(argv=(python, "-c", "pass"), env=(("HOME", str(venv)),), cwd=run / "method",
                          console=run / "console.log")
    with pytest.raises(sandbox.SandboxRefused) as refused:
        sandbox.confine(sandbox.SandboxProfile(level="L1"), launch, **kw)
    assert str(refused.value) == (
        f"SANDBOX_PYTHON: the method's Python {python} needs the folder {venv} mounted, and it holds the private "
        f"$HOME ({venv}), which the L1 sandbox exists to keep from the method; {sandbox.PYTHON_FIX}")


BOUND_WORDS = {"home": "the private $HOME", "inputs": "the run's inputs folder", "method": "the run's method folder",
               "rw": "a profile rw path", "socket": "a socket's folder", "repo": "the repository root",
               "keep_out": "a path the run keeps out", "keep_out-linked": "a path the run keeps out"}


@pytest.mark.parametrize("held", sorted(BOUND_WORDS))
def test_a_python_folder_that_holds_what_the_sandbox_hides_is_refused_naming_it(tmp_path, monkeypatch, held):
    """A Python installation ``P`` (a fixture holding CPython's landmark), of which ``P/lib`` is mounted. Control:
    with every bound outside it, it is mounted. Then one bound at a time inside ``P/lib`` (or, ``keep_out-linked``, a
    kept-out path given through a link into it): refused, naming the folder and what it holds."""
    from mapnav_runner import paths
    root = tmp_path / "P"
    _tree(root, {"bin/python3.11": None, LANDMARK: None})
    python, inst = str(root / "bin" / "python3.11"), root / "lib"

    def where(name):
        return (inst if name == held.split("-")[0] else tmp_path / "outside") / name
    for name in ("home", "inputs", "method", "rw", "repo", "experiments", "s"):
        (tmp_path / "outside" / name).mkdir(parents=True, exist_ok=True)
    for name in ("home", "inputs", "method", "rw", "repo"):
        where(name).mkdir(parents=True, exist_ok=True)
    (inst / "experiments").mkdir()
    (tmp_path / "alias").symlink_to(inst / "experiments")
    keep_out = {"keep_out": [inst / "experiments"], "keep_out-linked": [tmp_path / "alias"]}.get(
        held, [tmp_path / "outside" / "experiments"])
    socket = (inst if held == "socket" else tmp_path / "outside" / "s") / "sim.sock"
    monkeypatch.setattr(paths, "REPO", where("repo"))
    kw = dict(inputs=where("inputs"), method=where("method"), env={"HOME": str(where("home"))}, python=python,
              sockets=[str(socket)], keep_out=keep_out)
    profile = sandbox.SandboxProfile(level="L1", rw=(where("rw"),))
    control = dict(kw, inputs=tmp_path / "outside" / "inputs", method=tmp_path / "outside" / "method",
                   env={"HOME": str(tmp_path / "outside" / "home")}, sockets=[str(tmp_path / "outside" / "s" / "x")],
                   keep_out=[tmp_path / "outside" / "experiments"])
    monkeypatch.setattr(paths, "REPO", tmp_path / "outside" / "repo")
    assert str(inst) in sandbox.run_mounts(sandbox.SandboxProfile(level="L1", rw=(tmp_path / "outside" / "rw",)),
                                           **control).ro
    monkeypatch.setattr(paths, "REPO", where("repo"))
    with pytest.raises(sandbox.SandboxRefused) as refused:
        sandbox.run_mounts(profile, **kw)
    assert str(refused.value).startswith(f"SANDBOX_PYTHON: the method's Python {python} needs the folder {inst} "
                                         f"mounted, and it holds {BOUND_WORDS[held]} ("), str(refused.value)
    assert str(refused.value).endswith(f"which the L1 sandbox exists to keep from the method; {sandbox.PYTHON_FIX}")


def test_the_root_folder_is_never_a_python_folder():
    """``/`` holds everything; the bound refuses it by that reason (no layout yields it now: an installation's search
    stops below the root, and a venv at ``/`` would need /pyvenv.cfg). Control: a folder holding no bound passes."""
    assert sandbox.python_bound_problem(["/opt/py"], "/opt/py/bin/python", [("/home/u", "the private $HOME")]) is None
    assert sandbox.python_bound_problem(["/"], "/bin/python", []).startswith(
        "SANDBOX_PYTHON: the method's Python /bin/python needs the folder / mounted, which is the root folder and "
        "shows the whole machine in the L1 sandbox")


@pytest.mark.parametrize("case, reason", [
    ("relative", r"^SANDBOX_PYTHON: the method's Python 'bin/python' is not an absolute path, and no interpreter of "
                 r"that name is on PATH"),
    ("bare-missing", r"^SANDBOX_PYTHON: the method's Python 'no-such-python-xyz' is not an absolute path, and no "
                     r"interpreter of that name is on PATH"),
    ("missing", r"^SANDBOX_PYTHON: the method's Python .*/nothing/bin/python does not exist; point the run at"),
    ("dangling", r"^SANDBOX_PYTHON: the method's Python .*/d/bin/python leads to .*/gone, which is no file \(a "
                 r"dangling link\)"),
    ("shim", r"^SANDBOX_PYTHON: the method's Python .*/shim/bin/python \(its file .*\) is in no virtual environment "
             r"\(no pyvenv.cfg beside its bin/\) and no Python installation"),
    ("trailing-slash", r"^SANDBOX_PYTHON: the method's Python .*/P/bin/python3.11/ ends in '/', so it names a folder"),
])
def test_an_interpreter_the_sandbox_cannot_place_is_refused_before_bubblewrap_by_its_reason(tmp_path, case, reason):
    """Control: an installation's interpreter by its absolute path is placed. Then each kind the sandbox cannot place
    is refused by ``confine``, so no bubblewrap is started."""
    _tree(tmp_path, {"P/bin/python3.11": None, f"P/{LANDMARK}": None, "d/bin/python": str(tmp_path / "gone"),
                     "shim/bin/python": FileText("#!/bin/sh\nexec /usr/bin/python3 \"$@\"\n")})
    run, _ = _run_folder(tmp_path)
    python = {"relative": "bin/python", "bare-missing": "no-such-python-xyz",
              "missing": str(tmp_path / "nothing" / "bin" / "python"), "dangling": str(tmp_path / "d" / "bin" / "python"),
              "shim": str(tmp_path / "shim" / "bin" / "python"),
              "trailing-slash": str(tmp_path / "P" / "bin" / "python3.11") + "/"}[case]

    def confine(python):
        launch = MethodLaunch(argv=(python, "-c", "pass"), env=(("HOME", str(tmp_path / "h")),), cwd=run / "method",
                              console=run / "console.log")
        return sandbox.confine(sandbox.SandboxProfile(level="L1"), launch, inputs=run / "inputs",
                               method=run / "method", python=python, sockets=[])
    assert str(tmp_path / "P" / "lib") in confine(str(tmp_path / "P" / "bin" / "python3.11")).mounts.ro
    with pytest.raises(sandbox.SandboxRefused, match=reason):
        confine(python)


@pytest.mark.parametrize("python", ["/usr/bin/python3", "/bin/python3", "python3"])
def test_a_system_python_starts_and_mounts_nothing_beyond_the_system_folders(tmp_path, monkeypatch, python):
    """The system Python is a method interpreter like any other: by its path, through /bin (a link on merged-/usr
    systems) or by name on PATH, it starts at L1 with its outside prefixes (/usr), and the run mounts inputs/ only:
    its installation is /usr, which the system folders show already (no second mount), and it recreates no link."""
    _needs_l1()
    monkeypatch.setenv("PATH", "/usr/bin:/bin")
    run, control = _run_folder(tmp_path)
    mounts, inside = _inside(python, tmp_path / "home", [control], run, path="/usr/bin:/bin")
    assert mounts.ro == (str(run / "inputs"),) and mounts.links == ()
    assert inside["seen"] == {str(control): "read"} and inside["imports"] == IMPORTS_OK, inside
    assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(python) == ("/usr", "/usr")


def _socket_at(path):
    import socket
    held = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
    held.bind(str(path))
    return held


@pytest.mark.parametrize("layout", ["uv-venv", "method-venv", "uv-base", "copies", "system-venv", "system-venv-site",
                                    "rw-link", "socket-link"])
def test_a_python_of_each_kind_still_starts_with_its_own_prefixes(tmp_path, layout):
    """Regression, end to end under bubblewrap: the worktree's own uv venv, a ``--copies`` venv, a system-Python venv,
    and a Python reached through a link that holds a profile rw mount (``a6 -> r6``, rw ``a6/rwdir``) or a socket
    (``a7 -> r7``): each starts with the prefixes it has outside. The two linked layouts need the rule "a link that
    holds an rw mount or a socket is a folder": otherwise ``a6`` is recreated as a link and bubblewrap cannot make
    ``a6/rwdir`` (finding 3). The probe also reads a file in the rw mount there (its control)."""
    _needs_l1()
    run, control = _run_folder(tmp_path)
    profile, sockets, files, held = None, [], [control], None
    if layout == "uv-venv":
        python = sys.executable
    elif layout == "method-venv":                   # the default method interpreter, with a compiled package
        python = str(machine_mod.METHOD_VENV / "bin" / "python")
        files.append("import:numpy")
    elif layout == "uv-base":
        python = REAL
    elif layout == "copies":
        subprocess.run([REAL, "-m", "venv", "--copies", "--without-pip", str(tmp_path / "cv")], check=True)
        python = str(tmp_path / "cv" / "bin" / "python")
    elif layout.startswith("system-venv"):
        site = ["--system-site-packages"] if layout.endswith("site") else []
        subprocess.run(["/usr/bin/python3", "-m", "venv", "--without-pip", *site, str(tmp_path / "sv")], check=True)
        python = str(tmp_path / "sv" / "bin" / "python")
    elif layout == "rw-link":
        _tree(tmp_path, {"r6/rwdir/note.txt": FileText("rw"), "a6": "r6", "r6/python": REAL})
        python = str(tmp_path / "a6" / "python")
        profile = sandbox.SandboxProfile(level="L1", rw=(tmp_path / "a6" / "rwdir",))
        files.append(tmp_path / "a6" / "rwdir" / "note.txt")
    else:
        _tree(tmp_path, {"a7": "r7", "r7/python": REAL})
        held = _socket_at(tmp_path / "r7" / "sim.sock")
        python, sockets = str(tmp_path / "a7" / "python"), [str(tmp_path / "a7" / "sim.sock")]
    try:
        mounts, inside = _inside(python, tmp_path / "home", files, run, profile=profile, sockets=sockets)
    finally:
        if held is not None:
            held.close()
    assert set(inside["seen"].values()) == {"read"} and inside["imports"] == IMPORTS_OK, inside
    assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(python)
    if layout.endswith("-link"):
        link = tmp_path / layout.replace("rw-link", "a6").replace("socket-link", "a7")
        assert mounts.links == ((str(link / "python"), REAL),) and mounts.ro == (str(run / "inputs"), *REAL_PARTS)


def test_a_link_that_holds_a_shown_folder_is_gone_through_by_name(tmp_path):
    """Finding 4: ``lk -> real`` holds the shown (system-like) folder ``lk/sys``, so bubblewrap makes ``lk`` a
    directory: the lookup goes through it by name and does not recreate it. Control: with nothing shown it is a link
    the sandbox must recreate."""
    _tree(tmp_path, {"real/sys/x": None, "real/py": None, "lk": "real"})
    start = str(tmp_path / "lk" / "py")
    assert sandbox.link_chain(start) == ([(str(tmp_path / "lk"), "real")], str(tmp_path / "real" / "py"))
    assert sandbox.link_chain(start, shown=[str(tmp_path / "lk" / "sys")]) == ([], start)


# ----- an installation is mounted by its parts, never whole (review 2 of r1-sandbox-bound) ---------------------------
PYXY = f"python{sys.version_info.major}.{sys.version_info.minor}"     # the interpreter the suite runs on (not a fixed 3.11)


def _relocated(prefix):
    """A relocated copy of this machine's uv CPython at ``prefix``: ``bin/<PYXY>`` and ``lib/`` (hard links where
    the file system allows, else copies), standing in for a ``--prefix`` build or a conda environment (its
    ``lib/lib<PYXY>.so`` beside ``lib/<PYXY>``). Named by the interpreter the suite runs on (``PYXY``): the copy is
    that interpreter's own installation, whatever its minor version. Gives its interpreter."""
    import shutil

    def link_or_copy(src, dst):
        try:
            os.link(src, dst)
        except OSError:
            shutil.copy2(src, dst)
    (prefix / "bin").mkdir(parents=True)
    link_or_copy(REAL, str(prefix / "bin" / PYXY))
    shutil.copytree(os.path.join(REAL_BASE, "lib"), prefix / "lib", symlinks=True, copy_function=link_or_copy)
    return str(prefix / "bin" / PYXY)


@pytest.mark.parametrize("layout", ["prefix-local", "conda-style"])
def test_an_installation_is_mounted_by_its_parts_and_its_other_data_stays_hidden(tmp_path, layout):
    """F1: a Python built with ``--prefix=$HOME/.local`` has ``~/.local`` for its installation, and a conda env sits in
    a store with other data. Only the parts are mounted (its file's folder, ``lib/``, ``ssl/`` where it exists), never
    the installation's folder: the planted ``share/keyrings/login.keyring``, ``etc/``, ``include/`` and the store's
    other data cannot be read inside, while the stdlib's ``os.py``, ``ssl/cert.pem`` and the ``lib/`` shared library
    (``so:``) can (the controls); the Python starts with its outside prefixes and imports what needs its libraries."""
    _needs_l1()
    home = tmp_path / "home"
    home.mkdir()
    if layout == "prefix-local":
        prefix, store = home / ".local", home / ".local"
    else:
        store = tmp_path / "store"
        prefix = store / "envs" / "e"
    python = _relocated(prefix)
    hidden = [prefix / "share" / "keyrings" / "login.keyring", prefix / "etc" / "secret.conf",
              prefix / "include" / "secret.h", store / "other-data.json"]
    for path in hidden:
        _tree(path.parent, {path.name: FileText("secret")})
    expected = [python, str(prefix / "lib")]
    readable = [prefix / "lib" / PYXY / "os.py", f"so:{prefix / 'lib' / f'lib{PYXY}.so'}"]
    if layout == "conda-style":
        _tree(prefix, {"ssl/cert.pem": FileText("certs")})
        expected.append(str(prefix / "ssl"))
        readable.append(prefix / "ssl" / "cert.pem")
    run, control = _run_folder(tmp_path)
    mounts, inside = _inside(python, home, [control, *readable, *hidden], run)
    assert mounts.ro == (str(run / "inputs"), *expected) and str(prefix) not in mounts.ro
    assert inside["seen"] == {**{str(p): "read" for p in (control, *readable)},
                              **{str(p): "FileNotFoundError" for p in hidden}}, inside
    assert inside["imports"] == IMPORTS_OK, inside
    assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(python) == (str(prefix), str(prefix))


def test_a_copies_venv_is_never_searched_up_into_its_ancestors(tmp_path):
    """F2: a ``--copies`` venv at ``proj/venvs/v`` whose ancestor ``proj`` holds a landmark: the venv's own binary is
    inside the venv, so no installation is searched from it (its base comes from ``home``); ``proj/lib`` is not
    mounted, and a marker there cannot be read inside while a mounted file can."""
    _needs_l1()
    proj = tmp_path / "proj"
    _tree(proj, {LANDMARK: None, "lib/secret.json": FileText("secret"), "secret.json": FileText("secret")})
    venv = proj / "venvs" / "v"
    subprocess.run([REAL, "-m", "venv", "--copies", "--without-pip", str(venv)], check=True)
    python = str(venv / "bin" / "python")
    run, control = _run_folder(tmp_path)
    mounts, inside = _inside(python, tmp_path / "home", [control, proj / "lib" / "secret.json",
                                                         proj / "secret.json"], run)
    assert mounts.ro == (str(run / "inputs"), str(venv), *REAL_PARTS)
    assert inside["seen"] == {str(control): "read", str(proj / "lib" / "secret.json"): "FileNotFoundError",
                              str(proj / "secret.json"): "FileNotFoundError"}, inside
    assert inside["imports"] == IMPORTS_OK
    assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(python) == (str(venv), REAL_BASE)


def test_only_the_first_base_executable_under_home_is_mounted(tmp_path):
    """F6: ``home`` holds the right base under the interpreter's own name (installation A) and another installation's
    under ``python3`` (B): only A's parts are mounted. Control: with A's name gone, B's are."""
    _tree(tmp_path, {"A/bin/python3.11": None, f"A/{LANDMARK}": None, "B/bin/python3.11": None, f"B/{LANDMARK}": None,
                     "h/python": str(tmp_path / "A" / "bin" / "python3.11"),
                     "h/python3": str(tmp_path / "B" / "bin" / "python3.11"),
                     "venv/bin/python": None,
                     "venv/pyvenv.cfg": FileText(f"home = {tmp_path / 'h'}\nversion_info = 3.11\n")})
    exe = str(tmp_path / "venv" / "bin" / "python")
    assert sandbox.python_folders(exe) == [str(tmp_path / "venv"), *_parts(tmp_path / "A")]
    (tmp_path / "h" / "python").unlink()
    assert sandbox.python_folders(exe) == [str(tmp_path / "venv"), *_parts(tmp_path / "B")]


def test_a_relative_home_adds_nothing_and_is_never_resolved_against_the_working_folder(tmp_path, monkeypatch):
    """F7 (c): pyvenv.cfg ``home = rel/bin``, and the runner's working folder holds ``rel/bin/python`` in an
    installation: nothing of it is mounted. Control: the same ``home`` written absolute mounts it."""
    _tree(tmp_path, {"cwd/rel/bin/python": None, f"cwd/rel/{LANDMARK}": None, "venv/bin/python": None,
                     "venv/pyvenv.cfg": FileText("home = rel/bin\nversion_info = 3.11\n")})
    monkeypatch.chdir(tmp_path / "cwd")
    exe = str(tmp_path / "venv" / "bin" / "python")
    assert sandbox.python_folders(exe) == [str(tmp_path / "venv")]
    (tmp_path / "venv" / "pyvenv.cfg").write_text(f"home = {tmp_path / 'cwd' / 'rel' / 'bin'}\n")
    assert sandbox.python_folders(exe) == [str(tmp_path / "venv"), *_parts(tmp_path / "cwd" / "rel", "python")]


@pytest.mark.parametrize("given, words", [
    ("{v}/bin/../bin/python", "has a '.' or '..' component"),
    ("{v}/./bin/python", "has a '.' or '..' component"),
])
def test_an_interpreter_path_with_dot_components_is_refused_and_repeated_slashes_collapse(tmp_path, given, words):
    """F5: ``..`` and ``.`` components are refused by name, never normalized lexically (``..`` after a link names
    another file than the lookup); repeated slashes collapse, so ``//<venv>//bin/python`` gives the mounts its plain
    path gives (the control) and starts under bubblewrap."""
    venv = tmp_path / "v"
    _tree(venv, {"bin/python": REAL, "pyvenv.cfg": VENV_CFG})
    run, control = _run_folder(tmp_path)
    kw = dict(inputs=run / "inputs", method=run / "method", env={"HOME": str(tmp_path / "home")}, sockets=[])
    plain = sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), python=str(venv / "bin" / "python"), **kw)
    doubled = "/" + str(venv) + "//bin//python"      # a leading '//' (which pathlib keeps) and inner ones
    assert sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), python=doubled, **kw) == plain
    with pytest.raises(sandbox.SandboxRefused, match=rf"^SANDBOX_PYTHON: the method's Python .* {re.escape(words)}"):
        sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), python=given.format(v=venv), **kw)
    if sandbox.probe()["available"]:
        _, inside = _inside(doubled, tmp_path / "home", [control], run)
        assert inside["seen"] == {str(control): "read"}
        assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(doubled)   # as CPython reports it


@pytest.mark.parametrize("lookup", ["password-database", "tilde"])
def test_the_users_own_home_bounds_a_run_whose_home_is_unset(tmp_path, monkeypatch, lookup):
    """F4: the method's environment has no HOME (cron, systemd). A venv at the user's own home, as the password
    database names it or as ``~`` expands (the other lookup pointed elsewhere, so each is shown alone), is refused
    naming it. Control: with both lookups elsewhere it is mounted. No real home is read: both lookups are fixtures."""
    import types
    own, elsewhere = tmp_path / "own", tmp_path / "elsewhere"
    _tree(own, {"bin/python": REAL, "pyvenv.cfg": VENV_CFG, ".ssh/id": FileText("key")})
    elsewhere.mkdir()
    run, _ = _run_folder(tmp_path)
    kw = dict(inputs=run / "inputs", method=run / "method", env={}, python=str(own / "bin" / "python"), sockets=[])

    def homes(pw_dir, tilde):
        monkeypatch.setattr(sandbox.pwd, "getpwuid", lambda uid: types.SimpleNamespace(pw_dir=str(pw_dir)))
        monkeypatch.setenv("HOME", str(tilde))
    homes(elsewhere, elsewhere)
    assert str(own) in sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), **kw).ro
    homes(own, elsewhere) if lookup == "password-database" else homes(elsewhere, own)
    with pytest.raises(sandbox.SandboxRefused) as refused:
        sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), **kw)
    assert str(refused.value).startswith(f"SANDBOX_PYTHON: the method's Python {own / 'bin' / 'python'} needs the "
                                         f"folder {own} mounted, and it holds the user's home ({own})")


@pytest.mark.parametrize("home", ["/", "home"])
def test_a_home_at_the_root_or_relative_is_refused_before_any_lookup(tmp_path, home):
    """F4: bubblewrap puts a private, empty folder at HOME, so HOME ``/`` would hide the machine and fail later at
    execvp; a relative HOME names nothing. Control: an absolute HOME below / is accepted."""
    _tree(tmp_path, {"P/bin/python3.11": None, f"P/{LANDMARK}": None})
    run, _ = _run_folder(tmp_path)
    kw = dict(inputs=run / "inputs", method=run / "method", python=str(tmp_path / "P" / "bin" / "python3.11"),
              sockets=[])
    sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), env={"HOME": str(tmp_path / "h")}, **kw)
    with pytest.raises(sandbox.SandboxRefused, match=rf"^SANDBOX_HOME: the method's HOME {re.escape(repr(home))} is "
                                                      "not an absolute folder below /"):
        sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), env={"HOME": home}, **kw)


def _written_only(tmp_path):
    """A venv ``V`` and a path ``V/u`` that links elsewhere (``data/u``): the real paths hold nothing of each other,
    but ``V``, mounted at ``V``, covers whatever is mounted at ``V/u``."""
    venv = tmp_path / "V"
    _tree(tmp_path, {"V/bin/python": REAL, "V/pyvenv.cfg": VENV_CFG, "data/u/.keep": None,
                     "V/u": str(tmp_path / "data" / "u"), "V/k": str(tmp_path / "data" / "u")})
    run, _ = _run_folder(tmp_path)
    return venv, dict(inputs=run / "inputs", method=run / "method", python=str(venv / "bin" / "python"), sockets=[])


def test_a_bound_written_inside_a_python_folder_is_refused_though_its_real_path_is_elsewhere(tmp_path):
    """F7 (a): HOME written as ``V/u``, a link out of the venv: the real paths do not hold each other, yet bubblewrap
    would mount ``V`` over the private $HOME's mount point and hide it; the as-written comparison refuses it. Control:
    HOME elsewhere is mounted."""
    venv, kw = _written_only(tmp_path)
    assert str(venv) in sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), env={"HOME": str(tmp_path / "h")},
                                           **kw).ro
    with pytest.raises(sandbox.SandboxRefused, match=rf"^SANDBOX_PYTHON: .* needs the folder {re.escape(str(venv))} "
                                                      r"mounted, and it holds the private \$HOME"):
        sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), env={"HOME": str(venv / "u")}, **kw)


def test_a_relative_keep_out_path_is_made_absolute_before_it_is_compared(tmp_path, monkeypatch):
    """F9: ``keep_out=["V/k"]`` from the runner's working folder, ``V/k`` a link out of the venv: made absolute, it
    is written inside ``V`` and refused; compared as given it would not be (and its real path holds nothing).
    Control: a relative keep_out that names a folder outside ``V`` passes."""
    venv, kw = _written_only(tmp_path)
    monkeypatch.chdir(tmp_path)
    env = {"HOME": str(tmp_path / "h")}
    assert str(venv) in sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), env=env, keep_out=["data"], **kw).ro
    with pytest.raises(sandbox.SandboxRefused, match=rf"and it holds a path the run keeps out "
                                                      rf"\({re.escape(str(venv / 'k'))}\)"):
        sandbox.run_mounts(sandbox.SandboxProfile(level="L1"), env=env, keep_out=["V/k"], **kw)


# ----- the interpreter file, never its folder; a part linked out of its installation (review 3) ---------------------
def test_an_interpreter_at_the_installations_root_mounts_its_file_not_the_root(tmp_path):
    """N1: the binary sits at the installation's root (``store/<PYXY>``, ``store/lib/<PYXY>/os.py``): its
    folder is the root, so the file itself is mounted, not its folder; ``store/data/secret.json`` cannot be read
    inside while a mounted file can, and the Python starts with its prefixes and its imports."""
    _needs_l1()
    store = tmp_path / "store"
    _relocated(store)
    (store / "bin" / PYXY).rename(store / PYXY)
    (store / "bin").rmdir()
    python = str(store / PYXY)
    _tree(store, {"data/secret.json": FileText("secret")})
    run, control = _run_folder(tmp_path)
    mounts, inside = _inside(python, tmp_path / "home", [control, store / "lib" / PYXY / "os.py",
                                                         store / "data" / "secret.json"], run)
    assert mounts.ro == (str(run / "inputs"), python, str(store / "lib"))
    assert inside["seen"] == {str(control): "read", str(store / "lib" / PYXY / "os.py"): "read",
                              str(store / "data" / "secret.json"): "FileNotFoundError"}, inside
    assert inside["imports"] == IMPORTS_OK
    assert (inside["prefix"], inside["base_prefix"]) == _prefixes_outside(python) == (str(store), str(store))


@pytest.mark.parametrize("part, target, named, refused", [
    ("lib64", "lib", False, False),               # the control: a link inside the installation
    ("ssl", "certs", True, False),                # out of it, to a folder the profile's ro names
    ("ssl", "home/.ssh", False, True),            # out of it, to the keys
    ("lib64", "repo/data", False, True),          # out of it, to the repository's data
])
def test_an_installation_part_linked_out_of_it_is_refused_unless_the_profile_names_where_it_leads(tmp_path, part,
                                                                                                  target, named,
                                                                                                  refused):
    """N2: a part is mounted where it leads. ``lib64 -> lib`` stays inside and starts; ``ssl`` leading to a folder the
    profile's sandbox ``ro`` names starts and reads its certificate there; ``ssl -> ~/.ssh`` and ``lib64 ->
    <repo>/data`` are refused, naming the part, where it leads and the fix."""
    prefix = tmp_path / "P"
    python = _relocated(prefix)
    _tree(tmp_path, {"home/.ssh/id": FileText("key"), "repo/data/truth.json": FileText("truth"),
                     "certs/cert.pem": FileText("certs")})
    (prefix / part).symlink_to(target if target == "lib" else tmp_path / target)
    profile = sandbox.SandboxProfile(level="L1", ro=(tmp_path / "certs",) if named else ())
    run, control = _run_folder(tmp_path)
    if refused:
        with pytest.raises(sandbox.SandboxRefused) as exc:
            sandbox.run_mounts(profile, inputs=run / "inputs", method=run / "method",
                               env={"HOME": str(tmp_path / "h")}, python=python, sockets=[])
        assert str(exc.value).startswith(
            f"SANDBOX_PYTHON: the installation part {prefix / part} of the method's Python {python} is a link to "
            f"{tmp_path / target}, outside its installation {prefix} and outside the system folders; name "
            f"{tmp_path / target} in the machine profile's sandbox ro list if the interpreter needs it"), str(exc.value)
        return
    _needs_l1()
    files = [control, prefix / "ssl" / "cert.pem"] if part == "ssl" else [control]
    mounts, inside = _inside(python, tmp_path / "home", files, run, profile=profile)
    assert str(prefix / part) in mounts.ro
    assert set(inside["seen"].values()) == {"read"} and inside["imports"] == IMPORTS_OK, inside
