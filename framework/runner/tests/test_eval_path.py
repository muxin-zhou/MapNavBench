"""Only the eval client reaches the method (fw-5): a run's method gets the staged client
(``mapnav_eval.layers.cached_client``) on its PYTHONPATH in place of all of ``framework/eval/src``, and report.json's
``sandbox`` names its tree hash. Each active harness with no model role runs one whole CPU trip through
``./mapnav run --sim kinematic``, with a method plug-in that watches every import of the method's process: no
evaluator module is loaded or even looked for, and every client module loaded comes from the staged tree. mip_nav does
the same on a cell of MIP's scripted endpoint (no model, no tokens: the real CLI against a local script, as its
``test_trip_offline`` runs it), under the machine's mip_nav lock."""
import json
import os
import sys
from pathlib import Path

import pytest

from mapnav_eval import hashing, layers
from mapnav_runner import conformance, inputs
from mapnav_runner.__main__ import main
from mapnav_runner.paths import EVAL_SRC

EPISODE = conformance.EPISODE
AUDIT_MODULE = "mapnav_eval_path_audit"
AUDIT_FILE = "eval_path_imports.jsonl"   # in the run folder, beside method/ (a harness's records start empty)
# A method plug-in that records what the method's process holds of mapnav_eval: at its import, every mapnav_eval module
# loaded so far (with its file) and the PYTHONPATH; after it, every mapnav_eval module the process looks for (a finder
# first on sys.meta_path sees each lookup, lazy, dynamic or failing: importlib.import_module included), and each one
# loaded. One JSON line per fact, written as it happens (a method that ends with os._exit loses none).
AUDIT_PLUGIN = '''"""A method plug-in of the runner's tests: what the method's process imports of mapnav_eval (test_eval_path)."""
import json
import os
import sys

_OUT = os.path.abspath(os.path.join(os.pardir, "''' + AUDIT_FILE + '''"))   # cwd: the run's method/
# only in a run's method process (its working folder method/, beside inputs/): the runner imports it too
_ON = os.path.basename(os.getcwd()) == "method" and os.path.isdir(os.path.join(os.pardir, "inputs"))


def _write(row):
    with open(_OUT, "a") as f:
        f.write(json.dumps(row) + "\\n")


def _file(name):
    return getattr(sys.modules.get(name), "__file__", None)


if _ON:
    _write({"pythonpath": os.environ.get("PYTHONPATH", "").split(os.pathsep),
            "loaded": {n: _file(n) for n in sorted(sys.modules) if n.split(".")[0] == "mapnav_eval"}})


class _Watch:
    @staticmethod
    def find_spec(name, path=None, target=None):
        if name.split(".")[0] == "mapnav_eval":
            _write({"looked_for": name})
        return None


_seen = set(sys.modules)


def _loaded(event, args):
    if event == "import":
        for n in [n for n in list(sys.modules) if n not in _seen]:
            _seen.add(n)
            if n.split(".")[0] == "mapnav_eval":
                _write({"loaded": {n: _file(n)}})


if _ON:
    sys.meta_path.insert(0, _Watch)
    sys.addaudithook(_loaded)
'''


@pytest.fixture(scope="module")
def cpu_world(tmp_path_factory):
    """Area C inputs with the conformance trip's stand-in perception (its method plug-in, answering at once), the
    audit plug-in, and a machine profile of this folder alone."""
    work = tmp_path_factory.mktemp("eval_path")
    plugins = work / "method_plugins"
    plugins.mkdir()
    (plugins / f"{conformance.STAND_IN_PERCEPTION_MODULE}.py").write_text(conformance.STAND_IN_PERCEPTION)
    (plugins / f"{AUDIT_MODULE}.py").write_text(AUDIT_PLUGIN)
    sys.path.insert(0, str(plugins))
    from mapnav_toolkit import semantic_families
    from mapnav_runner import episode, machine
    saved = {role: dict(families) for role, families in semantic_families._REGISTRY.items()}
    try:
        m = machine.Machine(experiments=work / "experiments", model_cache=work / "hub")
        loaded = episode.load_method_plugins([conformance.STAND_IN_PERCEPTION_MODULE])
        config = conformance.stand_in_semantics(work / "semantics", work / "hub")
        root = work / "inputs" / "area_C"
        inputs.build("C", m, root=root, method_plugins=loaded, semantics=config)
        profile = work / "machine.json"
        profile.write_text(json.dumps({"experiments": str(work / "experiments"), "model_cache": str(work / "hub")}))
        yield {"work": work, "inputs": root, "profile": profile}
    finally:
        sys.path.remove(str(plugins))
        for role, families in semantic_families._REGISTRY.items():
            families.clear()
            families.update(saved[role])
        for name in (conformance.STAND_IN_PERCEPTION_MODULE, AUDIT_MODULE):
            sys.modules.pop(name, None)


def audit(trial: Path) -> dict:
    """The audit plug-in's record of the method's process: its PYTHONPATH, every mapnav_eval module loaded {name:
    file} and every one looked for."""
    rows = [json.loads(line) for line in (trial / AUDIT_FILE).read_text().splitlines()]
    loaded = {}
    for row in rows:
        loaded.update(row.get("loaded") or {})
    return {"pythonpath": rows[0]["pythonpath"], "loaded": loaded,
            "looked_for": sorted({row["looked_for"] for row in rows if "looked_for" in row})}


def assert_client_only(trial: Path, report: dict) -> None:
    """The method's process held the staged client, of mapnav_eval, and nothing else: its PYTHONPATH names the cached
    client and not framework/eval/src, every module it loaded or looked for is a client module, each loaded from the
    staged tree, and report.json names the client's tree hash beside the sandbox level."""
    sha = layers.client_sha256()
    staged = trial.parents[2] / layers.CLIENT_CACHE / sha
    seen = audit(trial)
    assert str(staged) in seen["pythonpath"] and str(EVAL_SRC) not in seen["pythonpath"], seen["pythonpath"]
    assert seen["loaded"] and set(seen["loaded"]) <= set(layers.CLIENT), seen["loaded"]
    assert all(Path(f).is_relative_to(staged) for f in seen["loaded"].values()), seen["loaded"]
    assert set(seen["looked_for"]) <= set(layers.CLIENT), seen["looked_for"]
    assert report["sandbox"]["level"] == "L0" and report["sandbox"]["eval_client_sha256"] == sha
    assert report["eval_client_check"] == {"ok": True, "modules": [], "problem": None}


@pytest.mark.parametrize("harness, setting", [("random_walk", "K"), ("oracle_route", "oracle-route")])
def test_a_reference_bounds_cpu_trip_loads_only_the_eval_client(harness, setting, cpu_world, capsys):
    """One whole trip through ``./mapnav run --sim kinematic`` (full mode, diagnostic, no model; a setting whose start
    is given): the method ends COMPLETED and its process loads nothing of mapnav_eval's evaluator, eagerly or
    lazily."""
    code = main(["run", "--harness", harness, "--episode", EPISODE, "--mode", "full", "--sim", "kinematic",
                 "--purpose", "diagnostic", "--setting", setting, "--inputs", str(cpu_world["inputs"]),
                 "--machine", str(cpu_world["profile"]),
                 "--method-plugin", conformance.STAND_IN_PERCEPTION_MODULE, "--method-plugin", AUDIT_MODULE])
    runs = cpu_world["work"] / "experiments" / "runs" / harness
    trial = max(runs.iterdir(), key=lambda p: p.stat().st_mtime)
    report = json.loads((trial / "report.json").read_text())
    assert code == 0 and report["status"] == "COMPLETED", (report["status"], report.get("method_failure"),
                                                          capsys.readouterr().err[-2000:])
    assert_client_only(trial, report)


@pytest.mark.parametrize("harness, setting", [("random_walk", "K"), ("oracle_route", "oracle-route")])
def test_a_reference_bounds_cpu_trip_completes_at_l1_with_every_socket_it_needs(harness, setting, cpu_world, capsys):
    """The same trip in an L1 sandbox (bubblewrap): it ends COMPLETED, and the record binds the sim's socket and, for a
    labelled oracle row, the oracle relay's socket too (named at spawn, made by the relay just before bwrap starts;
    an existence filter at spawn hid it behind the sandbox's private /tmp). Skipped where this machine cannot give
    L1."""
    from mapnav_runner import sandbox
    if not sandbox.probe()["available"]:
        pytest.skip(f"no L1 here: {sandbox.probe()['problem']}")
    profile = cpu_world["work"] / f"machine_l1_{harness}.json"
    profile.write_text(json.dumps({**json.loads(cpu_world["profile"].read_text()), "sandbox": {"level": "L1"}}))
    code = main(["run", "--harness", harness, "--episode", EPISODE, "--mode", "full", "--sim", "kinematic",
                 "--purpose", "diagnostic", "--setting", setting, "--inputs", str(cpu_world["inputs"]),
                 "--machine", str(profile), "--method-plugin", conformance.STAND_IN_PERCEPTION_MODULE])
    runs = cpu_world["work"] / "experiments" / "runs" / harness
    trial = max(runs.iterdir(), key=lambda p: p.stat().st_mtime)
    report = json.loads((trial / "report.json").read_text())
    assert code == 0 and report["status"] == "COMPLETED", (report["status"], report.get("method_failure"),
                                                          capsys.readouterr().err[-2000:])
    sockets = report["sandbox"]["mounts"]["sockets"]
    assert report["sandbox"]["level"] == "L1" and len(sockets) == (2 if setting == "oracle-route" else 1), sockets
    assert all(Path(s).name.endswith(".sock") for s in sockets)


FREE_CELL = "map2world_free_walk"      # mip_nav's cli.FREE_CELLS: MIP's scripted endpoint, which walks and stops


def test_a_mip_nav_cpu_trip_on_the_scripted_endpoint_loads_only_the_eval_client(cpu_world, capsys):
    """mip_nav on its free cell through ``./mapnav run --sim kinematic`` (setting K): MIP's runner, the real CLI and
    the bridge on MIP's scripted endpoint, every call free; the method's process (mip_nav's navigate, which serves
    MIP's env verbs) holds only the staged client of mapnav_eval. Without MIP's interpreter it fails, naming the fix
    (scripts/setup.sh builds it): mip_nav's whole runner trip never goes quietly unrun."""
    from mapnav_toolkit.refusal import Refused
    sys.path.insert(0, str(Path(__file__).resolve().parents[3] / "harnesses" / "ours" / "mip_nav" / "src"))
    try:
        from mip_nav import trip
        trip.mip_python()
    except Refused as refused:
        pytest.fail(f"{refused}; fix: run scripts/setup.sh (it builds MIP's interpreter when it is missing and "
                    "uv is there)", pytrace=False)
    finally:
        sys.path.pop(0)
    code = main(["run", "--harness", "mip_nav", "--episode", EPISODE, "--mode", "full", "--sim", "kinematic",
                 "--purpose", "diagnostic", "--setting", "K", "--option", f"cell={FREE_CELL}", "--allow-model-calls",
                 "--inputs", str(cpu_world["inputs"]), "--machine", str(cpu_world["profile"]),
                 "--method-plugin", conformance.STAND_IN_PERCEPTION_MODULE, "--method-plugin", AUDIT_MODULE])
    trial = max((cpu_world["work"] / "experiments" / "runs" / "mip_nav").iterdir(), key=lambda p: p.stat().st_mtime)
    report = json.loads((trial / "report.json").read_text())
    assert code == 0 and report["status"] == "COMPLETED", (report["status"], report.get("method_failure"),
                                                          capsys.readouterr().err[-2000:])
    calls = [json.loads(line) for line in (trial / "method" / "events.jsonl").read_text().splitlines()]
    costs = [(row["data"].get("usage") or {}).get("cost_usd") for row in calls
             if row["kind"] == "model_call" and row.get("phase") != "start"]
    assert costs and set(costs) == {0}                       # the scripted endpoint's calls: none paid
    assert_client_only(trial, report)


def test_the_client_is_staged_once_per_tree_and_a_changed_copy_is_refused(tmp_path):
    """``cached_client``: <root>/eval-client/<tree hash>/ holds the client's modules and the wheel's project file
    alone; a second call reuses it; a copy whose files changed, or that holds another module, is refused in its own
    words, never used or overwritten."""
    first = layers.cached_client(tmp_path)
    assert first == tmp_path / layers.CLIENT_CACHE / layers.client_sha256()
    assert sorted(p.relative_to(first).as_posix() for p in first.rglob("*") if p.is_file()) == sorted(
        [layers.PROJECT] + [layers.module_file(m).as_posix() for m in layers.CLIENT])
    stamp = (first / "mapnav_eval" / "hashing.py").stat().st_mtime_ns
    assert layers.cached_client(tmp_path) == first
    assert (first / "mapnav_eval" / "hashing.py").stat().st_mtime_ns == stamp       # reused, not staged again
    assert [p.name for p in (tmp_path / layers.CLIENT_CACHE).iterdir()] == [first.name]   # no temporary folder left
    (first / "mapnav_eval" / "score.py").write_text("SCORE = 1\n")                  # an evaluator module planted
    with pytest.raises(layers.StageRefused, match=r"layers.cache_changed: .* holds \['mapnav_eval/score.py'\] other "
                                                  r"file\(s\) and lacks none; fix: remove "):
        layers.cached_client(tmp_path)
    (first / "mapnav_eval" / "score.py").unlink()
    with open(first / "mapnav_eval" / "hashing.py", "a") as f:
        f.write("# changed\n")
    with pytest.raises(layers.StageRefused, match=r"layers.cache_changed: .* its files' tree hash is [0-9a-f]{64}, "
                                                  f"not {layers.client_sha256()}"):
        layers.cached_client(tmp_path)
    assert (first / "mapnav_eval" / "hashing.py").read_text().endswith("# changed\n")   # never overwritten


def test_a_bytecode_cache_planted_in_the_staged_client_is_refused_naming_it(tmp_path):
    """Python reads an existing ``.pyc`` even under ``-B`` (an unchecked-hash one is never compared with its source),
    and nothing legitimate writes one there (the method runs with PYTHONDONTWRITEBYTECODE=1): a planted one is a
    change like any other."""
    first = layers.cached_client(tmp_path)
    (first / "mapnav_eval" / "__pycache__").mkdir()
    (first / "mapnav_eval" / "__pycache__" / "hashing.cpython-313.pyc").write_bytes(b"x")
    with pytest.raises(layers.StageRefused, match=r"layers.cache_changed: .* holds "
                                                  r"\['mapnav_eval/__pycache__/hashing.cpython-313.pyc'\] other "
                                                  r"file\(s\) and lacks none; fix: remove "):
        layers.cached_client(tmp_path)


def test_a_symlink_or_an_empty_folder_in_the_staged_client_is_refused_naming_each(tmp_path):
    """A symlinked package imports whole while neither a file listing nor the tree hash enters it, and a folder that
    holds no client file has no business there: each is refused, named, like a planted file. A symlinked file, and a
    staged folder that is itself a symlink, are refused too."""
    first = layers.cached_client(tmp_path)
    (first / "mapnav_eval" / "score").symlink_to(EVAL_SRC / "mapnav_eval" / "score", target_is_directory=True)
    (first / "numpy_evil").mkdir()
    with pytest.raises(layers.StageRefused, match=r"layers.cache_changed: .* holds \['mapnav_eval/score/ "
                                                  r"\(a symlink\)', 'numpy_evil/'\] other file\(s\) and lacks none; "
                                                  r"fix: remove "):
        layers.cached_client(tmp_path)
    (first / "mapnav_eval" / "score").unlink()
    (first / "numpy_evil").rmdir()
    assert layers.cached_client(tmp_path) == first
    hashing_py = first / "mapnav_eval" / "hashing.py"
    real = tmp_path / "hashing.py"
    hashing_py.rename(real)
    hashing_py.symlink_to(real)
    with pytest.raises(layers.StageRefused, match=r"holds \['mapnav_eval/hashing.py \(a symlink\)'\] other file\(s\) "
                                                  r"and lacks \['mapnav_eval/hashing.py'\]"):
        layers.cached_client(tmp_path)
    hashing_py.unlink()
    real.rename(hashing_py)
    moved = tmp_path / "elsewhere"
    first.rename(moved)
    first.symlink_to(moved, target_is_directory=True)
    with pytest.raises(layers.StageRefused, match=r"layers.cache_changed: .* it is a symlink; fix: remove "):
        layers.cached_client(tmp_path)


def test_the_cache_key_covers_the_project_file(tmp_path):
    """The key is the tree hash of the staged folder, ``pyproject.toml`` included: a changed project file (its version
    line) is refused, and a new version stages a new folder."""
    first = layers.cached_client(tmp_path)
    assert layers.client_sha256() == hashing.tree_sha256(first) == first.name
    (first / layers.PROJECT).write_text(layers.pyproject().replace('version = "', 'version = "9'), encoding="utf-8")
    with pytest.raises(layers.StageRefused, match=r"layers.cache_changed: .* its files' tree hash is [0-9a-f]{64}, "
                                                  f"not {first.name}"):
        layers.cached_client(tmp_path)


def test_the_evaluator_modules_are_told_from_the_client_and_from_names_that_are_no_module():
    assert layers.is_evaluator_module("mapnav_eval.score") and layers.is_evaluator_module("mapnav_eval.sim.launch")
    assert not any(layers.is_evaluator_module(m) for m in layers.CLIENT)
    assert not layers.is_evaluator_module("mapnav_eval.no_such_module") and not layers.is_evaluator_module("os")


@pytest.mark.parametrize("statement, module", [("import mapnav_eval.score.episode", "mapnav_eval.score"),
                                               ("from mapnav_eval import score", "mapnav_eval.score"),
                                               ("from mapnav_eval.sim import launch", "mapnav_eval.sim.launch")])
def test_the_eval_client_check_names_the_module_in_both_of_python_s_import_errors(tmp_path, statement, module):
    """``post_checks.eval_client_check`` reads both forms Python gives for an import that finds no module ("No module
    named ..." and "cannot import name ... from ..."), each produced here by a real import against the staged client;
    a missing name that is no evaluator module (a client module's attribute) is not one."""
    import subprocess
    from mapnav_runner.post_checks import eval_client_check
    client = layers.stage_client(tmp_path / "client")
    proc = subprocess.run([sys.executable, "-B", "-c", statement], capture_output=True, text=True,
                          env={"PATH": os.environ.get("PATH", ""), "PYTHONPATH": str(client)})
    assert proc.returncode == 1
    console = tmp_path / "method-console.log"
    console.write_text(proc.stderr)
    found = eval_client_check(console, None)
    assert found["ok"] is False and found["modules"] == [module]
    assert found["problem"].startswith(f"EVAL_CLIENT_ONLY: the method imported {module}, of the evaluator")
    console.write_text("ImportError: cannot import name 'Foo' from 'mapnav_eval.sim.client' (client.py)\n"
                       "ModuleNotFoundError: No module named 'mapnav_eval.no_such_module'\n")
    assert eval_client_check(console, {"error": "cannot import name 'Bar' from 'mapnav_eval'"}) == {
        "ok": True, "modules": [], "problem": None}
