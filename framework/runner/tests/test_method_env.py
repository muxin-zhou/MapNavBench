"""The method's interpreter holds no framework package (fw-5, L0; package r1-method-env): ``scripts/setup.sh`` builds
``<repo>/.venv-method`` with the lock's third-party packages and no workspace member, a run's method runs there by
default (``machine.default_method_python``), and before a full run starts its method the runner probes the method's
interpreter at the real binding (``spawn.method_interpreter``: the method's own environment and PYTHONPATH, in an empty
working folder) for the runner, every evaluator module (``mapnav_eval.layers``) and every other harness's package. A
comparison run whose probe finds any is refused (``METHOD_PATH_LEAK``) before its run folder exists; a diagnostic run
goes on, warned; report.json's ``sandbox.method_interpreter`` records the answer.

Control first: the shared interpreter (the runner's own, which ``setup.sh`` installs every member into) is shown to
import the runner and the other harnesses through the same instrument, so a probe that reports nothing for the method
environment is not a dead one."""
import json
import os
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from mapnav_eval import layers
from mapnav_runner import conformance, designs, doctor, episode, inputs, machine as machine_mod, sandbox, spawn
from mapnav_runner.paths import EVAL_SRC, REPO, harness_folders

EPISODE = conformance.EPISODE
SHARED = sys.executable                     # the runner's own interpreter: every workspace member installed
HARNESS = "random_walk"                     # the run's own harness in these cases
OTHERS = sorted(name for name in designs.DESIGNS_BY_NAME if name != HARNESS)


@pytest.fixture(scope="module")
def method_python() -> str:
    """The checkout's method environment's Python (``machine.METHOD_VENV``); a test that needs it FAILS without it,
    naming the fix (one command sets a machine up)."""
    python = machine_mod.METHOD_VENV / "bin" / "python"
    if not os.access(python, os.X_OK):
        pytest.fail(f"{python} is missing: run scripts/setup.sh (it builds .venv-method)", pytrace=False)
    return str(python)


@pytest.fixture(scope="module")
def client(tmp_path_factory) -> Path:
    return layers.stage_client(tmp_path_factory.mktemp("client") / "client")


@pytest.fixture(autouse=True)
def fresh_probe_cache():
    spawn._PROBED.clear()
    yield
    spawn._PROBED.clear()


class OnPath(designs.Design):
    """random_walk with extra folders on its method PYTHONPATH (before the eval client): a design that leaks."""
    def __init__(self, extra):
        super().__init__(HARNESS)
        object.__setattr__(self, "extra", tuple(map(str, extra)))

    def python_path(self) -> list:
        return [*self.extra, *super().python_path()]


# ----- the probe, at the real binding ---------------------------------------------------------------------------------
def test_control_the_shared_interpreter_finds_the_runner_and_every_other_harness(client):
    """The control: with the method's own PYTHONPATH, the runner's interpreter imports mapnav_runner and each other
    harness (each installed editable into it), and not the run's own harness by that count (it is on the path on
    purpose)."""
    found = spawn.method_interpreter(designs.get(HARNESS), machine_mod.Machine(method_python=SHARED), client)
    assert found["python"] == SHARED and found["isolated"] is False and found["confined"] is False
    assert found["importable"] == ["mapnav_runner", *OTHERS], found
    assert {"mip_nav", "mapgpt", "oracle_route"} <= set(found["importable"])


def test_the_method_environment_finds_nothing_of_the_framework(client, method_python):
    found = spawn.method_interpreter(designs.get(HARNESS), machine_mod.Machine(method_python=method_python), client)
    assert found == {"python": method_python, "isolated": True, "importable": [], "confined": False}


def test_the_probe_sees_each_class_of_name_on_the_method_s_own_path(client, method_python):
    """The method environment holds nothing, so what the probe finds there comes from the method's PYTHONPATH alone:
    the evaluator's source ahead of the staged client makes every evaluator module importable (and no client module
    is counted), another harness's src/ makes that harness's package importable, the runner's src/ the runner."""
    m = machine_mod.Machine(method_python=method_python)
    evaluator = spawn.method_interpreter(OnPath([EVAL_SRC]), m, client)
    assert evaluator["isolated"] is False and evaluator["importable"] == list(spawn.evaluator_modules())
    assert {"mapnav_eval.score", "mapnav_eval.sim.launch", "mapnav_eval.layers"} <= set(evaluator["importable"])
    assert not set(evaluator["importable"]) & set(layers.CLIENT)
    harness = spawn.method_interpreter(OnPath([harness_folders()["mip_nav"] / "src"]), m, client)
    assert harness["importable"] == ["mip_nav"]
    runner = spawn.method_interpreter(OnPath([REPO / "framework" / "runner" / "src"]), m, client)
    assert runner["importable"] == ["mapnav_runner"]


def test_the_names_come_from_layers_and_the_harness_registry():
    """The evaluator class is what ``layers.is_evaluator_module`` calls the evaluator (every module of the source tree
    outside the client); the harness class every registered harness but the run's own."""
    names = spawn.framework_names(HARNESS)
    assert names[0] == "mapnav_runner" and list(names[-len(OTHERS):]) == OTHERS and HARNESS not in names
    evaluator = spawn.evaluator_modules()
    assert evaluator and all(layers.is_evaluator_module(n) for n in evaluator)
    assert {"mapnav_eval.score", "mapnav_eval.sim.launch", "mapnav_eval.sim.server"} <= set(evaluator)
    assert not set(evaluator) & set(layers.CLIENT)


def test_a_spawned_method_in_the_method_environment_imports_nothing_of_the_framework(client, method_python, tmp_path):
    """A real method process, started as the supervise stage starts one (``MethodLaunch.start``, the method's own
    environment from ``method_env``, its empty working folder): in the method environment it cannot import the runner,
    an evaluator module or another harness, while its own harness, the agent core and the eval client import (it can
    still work); the same process on the shared interpreter imports the runner and another harness (the control)."""
    script = ("import importlib, json\nout = {}\nfor name in %r:\n    try:\n        importlib.import_module(name)\n"
              "        out[name] = True\n    except ModuleNotFoundError:\n        out[name] = False\n"
              "print(json.dumps(out))\n") % (["mapnav_runner", "mapnav_eval.score", "mapnav_eval.sim.launch",
                                              *OTHERS, HARNESS, "mapnav_agent.command", "mapnav_eval.sim.client"],)
    env = spawn.method_env(designs.get(HARNESS), None, client)

    def imported(python: str, name: str) -> dict:
        (tmp_path / name).mkdir()
        launch = spawn.MethodLaunch(argv=(python, "-B", "-c", script), env=tuple(env.items()), cwd=tmp_path / name,
                                    console=tmp_path / f"{name}.log")
        with open(launch.console, "w") as stream:
            assert launch.start(stream).wait(timeout=120) == 0, launch.console.read_text()[-2000:]
        return json.loads(launch.console.read_text().strip().splitlines()[-1])
    shared = imported(SHARED, "shared")
    assert shared["mapnav_runner"] and shared["mip_nav"] and shared[HARNESS], shared          # the control
    alone = imported(method_python, "alone")
    assert alone == {**{n: False for n in ("mapnav_runner", "mapnav_eval.score", "mapnav_eval.sim.launch", *OTHERS)},
                     HARNESS: True, "mapnav_agent.command": True, "mapnav_eval.sim.client": True}, alone


def test_the_probe_gets_the_method_plug_ins_roots_as_the_method_does(client, method_python, tmp_path):
    """A method plug-in's import root goes on the method's PYTHONPATH (``spawn.method_path``), so the run's probe gets
    it too: a plug-in kept in a folder that also holds a package named as another harness makes a comparison run
    refused naming it, while the same run without the plug-in probes isolated (the control)."""
    from mapnav_eval.hashing import file_sha256
    folder = tmp_path / "plugins"
    (folder / "mip_nav").mkdir(parents=True)
    (folder / "mip_nav" / "__init__.py").write_text("")
    plugin = folder / "leaky_plugin.py"
    plugin.write_text("")
    m = machine_mod.Machine(method_python=method_python)
    ready = {"design": designs.get(HARNESS), "eval_client": client}
    alone = episode.check_method_interpreter(SimpleNamespace(purpose="comparison", method_plugins=()), m, ready)
    assert alone["isolated"] is True
    spec = SimpleNamespace(purpose="comparison", method_plugins=(
        {"module": "leaky_plugin", "file": str(plugin), "sha256": file_sha256(plugin)},))
    with pytest.raises(episode.Refused, match=r"^METHOD_PATH_LEAK: .*what a method must not reach: mip_nav; fix: "):
        episode.check_method_interpreter(spec, m, ready)
    record = episode.check_method_interpreter(SimpleNamespace(**{**vars(spec), "purpose": "diagnostic"}), m, ready)
    assert record == {"python": method_python, "isolated": False, "importable": ["mip_nav"], "confined": False}


def test_the_probe_runs_once_per_interpreter_and_path(client, method_python, monkeypatch):
    calls = []
    real = subprocess.run
    monkeypatch.setattr(spawn.subprocess, "run", lambda *a, **k: calls.append(a[0]) or real(*a, **k))
    m = machine_mod.Machine(method_python=method_python)
    first = spawn.method_interpreter(designs.get(HARNESS), m, client)
    assert spawn.method_interpreter(designs.get(HARNESS), m, client) == first and len(calls) == 1
    spawn.method_interpreter(OnPath([EVAL_SRC]), m, client)                     # another PYTHONPATH: asked again
    spawn.method_interpreter(designs.get(HARNESS), machine_mod.Machine(method_python=SHARED), client)   # another Python
    assert len(calls) == 3 and calls[0][0] == method_python and calls[2][0] == SHARED


def test_an_interpreter_that_cannot_answer_refuses_a_comparison_run_and_warns_a_diagnostic_one(client, tmp_path):
    broken = tmp_path / "bin" / "python"
    broken.parent.mkdir()
    broken.write_text("#!/bin/sh\necho 'no python here' >&2\nexit 3\n")
    broken.chmod(0o755)
    m = machine_mod.Machine(method_python=str(broken))
    with pytest.raises(spawn.ProbeFailed, match=r"exited with status 3: no python here"):
        spawn.method_interpreter(designs.get(HARNESS), m, client)
    ready = {"design": designs.get(HARNESS), "eval_client": client}
    with pytest.raises(episode.Refused, match=r"^METHOD_PROBE_FAILED: the method's interpreter could not say what it "
                                              r"imports .*no python here.*; fix: check that the machine profile's "
                                              r"method_python runs, or run scripts/setup.sh to build \.venv-method"):
        episode.check_method_interpreter(SimpleNamespace(purpose="comparison", method_plugins=()), m, ready)
    record = episode.check_method_interpreter(SimpleNamespace(purpose="diagnostic", method_plugins=()), m, ready)
    assert record["isolated"] is None and record["importable"] is None and record["python"] == str(broken)
    assert episode.interpreter_warning(record).startswith("warning: METHOD_PROBE_FAILED: ")


def test_an_old_report_without_the_field_reads_as_not_recorded():
    """report.json's ``sandbox.method_interpreter`` is optional: a record made before it reads as not recorded (its
    ``isolated`` None, never read as isolated), its row identity unchanged by the field."""
    from mapnav_eval.score import run_identity
    old = {"sandbox": {"schema": sandbox.SCHEMA, "level": "L0", "eval_client_sha256": "ab" * 32}}
    assert spawn.interpreter_record(old) == spawn.NOT_RECORDED == {"recorded": False, "python": None,
                                                                   "isolated": None, "importable": None}
    assert spawn.interpreter_record({}) == spawn.NOT_RECORDED
    field = {"python": "/x/python", "isolated": True, "importable": [], "confined": False}
    new = {"sandbox": {**old["sandbox"], "method_interpreter": field}}
    assert spawn.interpreter_record(new) == {"recorded": True, **field}
    assert run_identity(old) == run_identity(new)


# ----- the plan: a comparison run refused, a diagnostic run warned ----------------------------------------------------
@pytest.fixture(scope="module")
def cpu_world(tmp_path_factory):
    """Area C inputs with the conformance trip's stand-in perception (its method plug-in), as test_eval_path builds
    them, and an open kinematic world."""
    work = tmp_path_factory.mktemp("method_env")
    plugins = work / "method_plugins"
    plugins.mkdir()
    (plugins / f"{conformance.STAND_IN_PERCEPTION_MODULE}.py").write_text(conformance.STAND_IN_PERCEPTION)
    sys.path.insert(0, str(plugins))
    from mapnav_toolkit import semantic_families
    saved = {role: dict(families) for role, families in semantic_families._REGISTRY.items()}
    try:
        m = machine_mod.Machine(experiments=work / "experiments", model_cache=work / "hub")
        loaded = episode.load_method_plugins([conformance.STAND_IN_PERCEPTION_MODULE])
        config = conformance.stand_in_semantics(work / "semantics", work / "hub")
        root = work / "inputs" / "area_C"
        inputs.build("C", m, root=root, method_plugins=loaded, semantics=config)
        world = work / "world.json"
        world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
        yield {"work": work, "inputs": root, "world": world}
    finally:
        sys.path.remove(str(plugins))
        for role, families in semantic_families._REGISTRY.items():
            families.clear()
            families.update(saved[role])
        sys.modules.pop(conformance.STAND_IN_PERCEPTION_MODULE, None)


def _run(cpu_world, python: str, purpose: str, name: str):
    """A full random_walk run in setting K on the CPU world (the execute seam the episode tests use), the method on
    ``python``; (exit status, its experiments folder, its report or None)."""
    experiments = cpu_world["work"] / name
    m = machine_mod.Machine(experiments=experiments, model_cache=cpu_world["work"] / "hub", method_python=python)
    spec = episode.make_spec(HARNESS, EPISODE, m, purpose=purpose, mode="full", run_name="r", setting="K",
                             caps=dict(conformance.TRIP_CAPS), method_plugins=[conformance.STAND_IN_PERCEPTION_MODULE])
    status = episode.execute(spec, m, inputs_root=cpu_world["inputs"], sim=episode.Sim.kinematic(cpu_world["world"]),
                             log=lambda line: None)
    report = experiments / "runs" / HARNESS / "r" / "report.json"
    return status, experiments, json.loads(report.read_text()) if report.is_file() else None


def test_a_comparison_run_on_the_shared_interpreter_is_refused_before_its_run_folder(cpu_world, method_python):
    """The same comparison run is planned on the method environment (it runs: the control) and on the shared
    interpreter, which is refused METHOD_PATH_LEAK, naming what it imports and the fix, before any run folder."""
    status, _, report = _run(cpu_world, method_python, "comparison", "comparison_alone")
    assert report is not None and report["sandbox"]["method_interpreter"] == {
        "python": method_python, "isolated": True, "importable": [], "confined": False}, report and report["sandbox"]
    assert not any("METHOD_PATH_LEAK" in w for w in report.get("warnings", []))
    with pytest.raises(episode.Refused) as refused:
        _run(cpu_world, SHARED, "comparison", "comparison_shared")
    words = str(refused.value)
    assert words.startswith(f"METHOD_PATH_LEAK: the method's interpreter {SHARED} imports, with the method's own "
                            "environment and PYTHONPATH, what a method must not reach: mapnav_runner, "), words
    assert all(name in words for name in OTHERS), words
    assert words.endswith("; fix: run scripts/setup.sh to build .venv-method, or point the machine profile's "
                          "method_python at a Python that does not hold the framework"), words
    assert not (cpu_world["work"] / "comparison_shared" / "runs").exists()


def test_a_diagnostic_run_on_the_shared_interpreter_goes_on_warned_and_recorded(cpu_world, capsys):
    status, _, report = _run(cpu_world, SHARED, "diagnostic", "diagnostic_shared")
    assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error")
    record = report["sandbox"]["method_interpreter"]
    assert record == {"python": SHARED, "isolated": False, "importable": ["mapnav_runner", *OTHERS],
                      "confined": False}
    [warning] = [w for w in report["warnings"] if "METHOD_PATH_LEAK" in w]
    assert warning == f"warning: {spawn.leak_words(record)} (a diagnostic run goes on)"
    assert warning in capsys.readouterr().err


# ----- L1: the probe inside the run's own confinement ------------------------------------------------------------------
def test_at_l1_the_probe_runs_inside_the_sandbox(client, tmp_path):
    """At L1 the probe runs behind the run's bubblewrap mounts (the method's PYTHONPATH, its Python, nothing else of
    the checkout). Control first, inside the sandbox: a package named as another harness, planted in a folder on the
    method's PYTHONPATH, is reported (so the probe is alive in there, is handed the names and its mounts hold the
    method's PYTHONPATH). Then the shared interpreter alone: its editable installs point at folders the sandbox does
    not hold, so even it finds nothing there, and the record says the probe was confined."""
    if not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
    m = machine_mod.Machine(method_python=SHARED, sandbox=sandbox.SandboxProfile(level="L1"))
    planted = tmp_path / "planted"
    (planted / OTHERS[0]).mkdir(parents=True)
    (planted / OTHERS[0] / "__init__.py").write_text("")
    alive = spawn.method_interpreter(OnPath([planted]), m, client)
    assert alive == {"python": SHARED, "isolated": False, "importable": [OTHERS[0]], "confined": True}, alive
    found = spawn.method_interpreter(designs.get(HARNESS), m, client)
    assert found == {"python": SHARED, "isolated": True, "importable": [], "confined": True}


def test_the_probe_is_kept_per_home(monkeypatch, method_python):
    """HOME decides which links the L1 sandbox shows as folders, so two HOMEs give two probes; the same HOME again is
    the kept answer (the control that the count sees a cache at all)."""
    runs = []
    real = spawn.subprocess.run

    def counted(*a, **k):
        runs.append(k["env"].get("HOME"))
        return real(*a, **k)
    monkeypatch.setattr(spawn.subprocess, "run", counted)
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": ""}
    for home in ("/h/one", "/h/two", "/h/one"):
        spawn.probe_interpreter(method_python, {**env, "HOME": home}, ["mapnav_runner"])
    assert runs == ["/h/one", "/h/two"]


def test_the_probe_is_kept_per_keep_out(monkeypatch, method_python):
    """The bounds decide whether an L1 probe is refused, so two keep_out lists give two probes; the same list again is
    the kept answer (the control)."""
    runs = []
    real = spawn.subprocess.run

    def counted(*a, **k):
        runs.append(1)
        return real(*a, **k)
    monkeypatch.setattr(spawn.subprocess, "run", counted)
    env = {"PATH": os.environ["PATH"], "PYTHONPATH": "", "HOME": "/h/one"}
    for keep in (["/k/one"], ["/k/two"], ["/k/one"]):
        spawn.probe_interpreter(method_python, env, ["mapnav_runner"], keep_out=keep)
    assert len(runs) == 2


def test_kept_out_names_the_machines_stores_navverse_and_the_key_folders_and_nothing_else(tmp_path):
    """F3: the experiments folder, the area and scene stores, the MapLadder archives, NavVerse's data and checkout,
    the scene sources' data (GRScenes' release, MapLadder's VC+ overlays, the Isaac Sim environments' data: a stage's
    geometry is the world's truth) and each decision key file's folder (named from the machine's paths alone: none of
    these files exists); not NavVerse's or a scene source's interpreter, the model cache, the file store or the
    CLIs."""
    t = tmp_path
    usd = t / "usd" / "bin" / "python"
    m = machine_mod.Machine(experiments=t / "exp", area_store=t / "areas", sealed_area_store=t / "sealed",
                            scene_store=t / "scenes", mapladder_archives={"2.6.0": t / "ml"},
                            navverse={"data": t / "nv" / "data", "repo": t / "nv", "python": t / "env" / "bin" / "python"},
                            grscenes={"data": t / "grs", "usd_python": usd}, vcplus={"overlays": t / "ovl",
                                                                                     "usd_python": usd},
                            isaac_envs={"data": t / "envs", "usd_python": usd},
                            decision_keys={"anthropic": t / "keys" / "anthropic.key"}, model_cache=t / "hub",
                            file_store=t / "files", cli={"claude": t / "cli" / "claude"})
    assert spawn.kept_out(m, side=t / "side") == [str(p) for p in (
        t / "side", t / "exp", t / "areas", t / "sealed", t / "scenes", t / "ml", t / "nv" / "data", t / "nv",
        t / "grs", t / "ovl", t / "envs", t / "keys")]
    assert str(usd) not in spawn.kept_out(m) and str(usd.parent) not in spawn.kept_out(m)


def test_the_plan_probe_and_the_spawn_keep_out_the_machines_stores(cpu_world, method_python, monkeypatch):
    """The real callers pass the run's bounds: the plan-time probe the machine's experiments folder (its evaluation
    side does not exist yet), the spawn also the run's evaluation side (``spawn.kept_out``); seen at
    ``sandbox.run_mounts`` while a whole L1 run goes through."""
    if not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
    seen = []
    real = sandbox.run_mounts

    def spied(*a, **k):
        seen.append([str(p) for p in k.get("keep_out", ())])
        return real(*a, **k)
    monkeypatch.setattr(sandbox, "run_mounts", spied)
    experiments = cpu_world["work"] / "kept_out"
    m = machine_mod.Machine(experiments=experiments, model_cache=cpu_world["work"] / "hub", method_python=method_python,
                            sandbox=sandbox.SandboxProfile(level="L1"))
    spec = episode.make_spec(HARNESS, EPISODE, m, purpose="diagnostic", mode="full", run_name="r", setting="K",
                             caps=dict(conformance.TRIP_CAPS), method_plugins=[conformance.STAND_IN_PERCEPTION_MODULE])
    status = episode.execute(spec, m, inputs_root=cpu_world["inputs"], sim=episode.Sim.kinematic(cpu_world["world"]),
                             log=lambda line: None)
    report = json.loads((experiments / "runs" / HARNESS / "r" / "report.json").read_text())
    assert status == episode.EXIT_OK and report["sandbox"]["level"] == "L1", report.get("error")
    side = str(experiments / sandbox.EVALUATION_SIDE / HARNESS / "r")
    assert seen == [spawn.kept_out(m), [side, *spawn.kept_out(m)]], seen
    assert str(experiments) in seen[0] and str(m.scene_store_dir()) in seen[0]


# ----- the default, the doctor and ./mapnav machine ------------------------------------------------------------------
def test_the_method_runs_in_the_method_environment_by_default_and_a_profile_keeps_its_choice(tmp_path, method_python):
    venv = tmp_path / "venv"
    assert machine_mod.default_method_python(venv) == sys.executable            # none built: the runner's own
    (venv / "bin").mkdir(parents=True)
    (venv / "bin" / "python").symlink_to(sys.executable)
    assert machine_mod.default_method_python(venv) == str(venv / "bin" / "python")
    assert machine_mod.Machine().method_python == method_python == str(REPO / ".venv-method" / "bin" / "python")
    profile = tmp_path / "machine.json"
    profile.write_text("{}")
    assert machine_mod.load(profile).method_python == method_python
    profile.write_text(json.dumps({"method_python": "envs/perception/bin/python"}))
    named = machine_mod.load(profile)
    assert named.method_python == str(tmp_path / "envs" / "perception" / "bin" / "python")
    assert named.method_python_source() == "the machine profile's method_python"
    assert machine_mod.Machine().method_python_source() == "the method environment (.venv-method, scripts/setup.sh)"
    assert machine_mod.Machine(method_python=sys.executable).method_python_source().startswith(
        "the runner's own Python (shared")


def test_machine_shows_the_method_interpreter_it_would_use(method_python):
    shown = machine_mod.Machine().describe()["method_python"]
    assert shown == {"path": method_python, "exists": True,
                     "source": "the method environment (.venv-method, scripts/setup.sh)"}


def test_the_doctor_tells_an_isolated_method_interpreter_from_a_shared_one(method_python):
    alone = doctor.method_interpreter_check(method_python)
    assert (alone.check, alone.status) == ("method interpreter", "ok") and "isolated" in alone.detail
    shared = doctor.method_interpreter_check(SHARED)
    assert shared.status == "warn" and shared.fix == spawn.LEAK_FIX
    assert shared.detail.startswith(f"the default, {SHARED}: shared with the runner, it imports mapnav_runner, ")
    assert "METHOD_PATH_LEAK" in shared.detail


def _doctor_line(m) -> doctor.Check:
    [found] = [c for c in doctor.checks(m) if c.check == "method interpreter"]
    return found


def test_the_doctor_asks_the_interpreter_the_profile_names(method_python, tmp_path):
    """``./mapnav doctor`` probes the method interpreter a run on this profile would use: the default when the profile
    names none (isolated, the control), the profile's own when it names one (a shared Python: the warning a comparison
    run would be refused with; one that does not run: a warning naming it)."""
    profile = tmp_path / "machine.json"
    profile.write_text("{}")
    default = _doctor_line(machine_mod.load(profile))
    assert default.status == "ok" and default.detail.startswith(
        f"the method environment (.venv-method, scripts/setup.sh), {method_python}: isolated"), default
    profile.write_text(json.dumps({"method_python": SHARED}))
    shared = _doctor_line(machine_mod.load(profile))
    assert shared.status == "warn" and shared.detail.startswith(
        f"the machine profile's method_python (the runner's own Python: remove it to use .venv-method), {SHARED}: "
        "shared with the runner, it imports mapnav_runner, "), shared
    broken = tmp_path / "envs" / "bin" / "python"
    broken.parent.mkdir(parents=True)
    broken.write_text("#!/bin/sh\nexit 3\n")
    broken.chmod(0o755)
    profile.write_text(json.dumps({"method_python": "envs/bin/python"}))
    named = _doctor_line(machine_mod.load(profile))
    assert named.status == "warn" and named.detail.startswith(
        f"the machine profile's method_python, {broken}: could not be probed: "), named


def test_the_doctor_checks_the_method_environment_against_the_lock(method_python, tmp_path):
    """The checkout's .venv-method as uv.lock pins it is ok (the control); an environment that lags the lock (here an
    empty one) is a warning naming the fix; none built, or no uv to ask, is a warning naming why."""
    uv = doctor.find_uv()
    if uv is None:
        pytest.fail("uv is missing: scripts/setup.sh builds the locked environments with it", pytrace=False)
    ok = doctor.method_venv_check(machine_mod.METHOD_VENV, uv)
    assert (ok.check, ok.status) == ("method environment", "ok"), ok
    stale = tmp_path / "stale"
    subprocess.run([uv, "venv", "-q", "--offline", "--python", method_python, str(stale)], check=True,
                   capture_output=True)
    lagging = doctor.method_venv_check(stale, uv)
    assert lagging.status == "warn" and lagging.detail.startswith(f"{stale} differs from uv.lock: "), lagging
    assert lagging.fix == "run scripts/setup.sh (it re-syncs .venv-method)"
    missing = doctor.method_venv_check(tmp_path / "none", uv)
    assert missing.status == "warn" and "is not built" in missing.detail
    unchecked = doctor.method_venv_check(machine_mod.METHOD_VENV, None)
    assert unchecked.status == "warn" and "(no uv)" in unchecked.detail


def test_conformance_runs_the_method_in_the_default_method_interpreter(method_python, tmp_path):
    """``./mapnav conformance``'s machine gives the method the interpreter a run without a profile key gets (the
    checkout's .venv-method), never the runner's own."""
    ctx = conformance._Context(designs.get(HARNESS), tmp_path)
    assert ctx.machine.method_python == machine_mod.default_method_python() == method_python != SHARED


def test_the_doctor_reports_zstd():
    there = doctor.zstd_check(lambda name: f"/usr/bin/{name}")
    assert (there.check, there.status, there.detail) == ("zstd", "ok", "/usr/bin/zstd")
    missing = doctor.zstd_check(lambda name: None)
    assert missing.status == "warn" and "building-floor area" in missing.detail
    assert missing.fix == "install it (Ubuntu: sudo apt install zstd)"
    names = [c.check for c in doctor.checks(machine_mod.Machine())]
    assert names.index("method interpreter") < names.index("mip interpreter") < names.index("zstd")
