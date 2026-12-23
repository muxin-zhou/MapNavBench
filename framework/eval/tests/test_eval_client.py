"""The eval client and the evaluator (fw-5, ``mapnav_eval.layers``): what a method's side imports of mapnav_eval
(``CLIENT_API``) loads the eval client (``CLIENT``) and nothing else, read statically over the sources and measured in a
fresh process; the evaluator's names still come from ``mapnav_eval.sim``; the staged client alone runs a method's side
against a live server."""
import ast
import json
import os
import subprocess
import sys
import tomllib
from pathlib import Path

import pytest

from mapnav_eval import layers
from mapnav_eval.sim.launch import EVAL_SRC, launch_server
from mapnav_eval.testing import small_rig_document

THIRD_PARTY = {"numpy"}          # the client's one dependency outside the standard library (its wheel's)


def _resolve(module: str, node: ast.ImportFrom) -> str:
    """The absolute module an ``ImportFrom`` names, relative imports resolved against ``module``."""
    if node.level == 0:
        return node.module
    is_package = layers.module_file(module).name == "__init__.py"
    base = module.split(".")[: len(module.split(".")) - node.level + (1 if is_package else 0)]
    return ".".join(base + ([node.module] if node.module else []))


def _is_module(name: str) -> bool:
    return (layers.SRC / Path(*name.split("."))).is_dir() or (layers.SRC / Path(*name.split("."))).with_suffix(
        ".py").is_file()


def imports_of(module: str, text: str):
    """(line, module) of every import anywhere in a module's source (a function's lazy import too): ``from a import
    b`` gives the module ``a.b`` when ``b`` is one, else ``a``."""
    for node in ast.walk(ast.parse(text)):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom):
            base = _resolve(module, node)
            if base == "__future__":
                continue
            for alias in node.names:
                full = f"{base}.{alias.name}"
                yield node.lineno, full if base.split(".")[0] == "mapnav_eval" and _is_module(full) else base


# the dynamic imports a client module may make: mapnav_eval.sim's PEP 562 __getattr__ loads an evaluator name's
# module from its mapping (_EVALUATOR) on first use, which a method's side never asks for; and the plug-in importer
# (extensions.import_modules) imports the modules a --plugin or --method-plugin flag names, never one of mapnav_eval
ALLOWED_DYNAMIC = {("mapnav_eval.sim", "__getattr__", "importlib.import_module(f'.{module}', __name__)"),
                   ("mapnav_eval.extensions", "import_modules", "importlib.import_module(name)")}
DYNAMIC = {"import_module", "__import__"}


def dynamic_imports_of(module: str, text: str):
    """(line, enclosing function, call source) of every ``importlib.import_module`` or ``__import__`` call in a
    module's source: the static import scan cannot see what such a call loads. (An entry point's ``load()`` in
    ``extensions`` loads what a plug-in names, by design, and is not one.)"""
    def walk(node, function):
        for child in ast.iter_child_nodes(node):
            inner = child.name if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)) else function
            if isinstance(child, ast.Call):
                f = child.func
                name = f.id if isinstance(f, ast.Name) else f.attr if isinstance(f, ast.Attribute) else None
                if name in DYNAMIC:
                    yield child.lineno, function, ast.unparse(child)
            yield from walk(child, inner)
    yield from walk(ast.parse(text), None)


# the import machinery a client module may not import (review of evalsplit: a call scan by callee name misses an
# alias, a rebinding, ``getattr`` and ``importlib.util``), so the rule is on the import: ``importlib`` itself or any of
# its parts but the two read-only ones below, ``runpy`` and ``builtins`` (its ``__import__``). The one exception is
# ``mapnav_eval.sim``'s and ``mapnav_eval.extensions``' ``import importlib``, whose every use must be its one allowed
# call (``ALLOWED_DYNAMIC``).
IMPORT_MACHINERY = {"importlib", "runpy", "builtins"}
READ_ONLY_IMPORTLIB = {"importlib.resources", "importlib.metadata"}
ALLOWED_MACHINERY = {("mapnav_eval.sim", "importlib"), ("mapnav_eval.extensions", "importlib")}


def machinery_imports_of(module: str, text: str):
    """(line, what) of every import of the import machinery in a module's source, beyond ``ALLOWED_MACHINERY``:
    ``import importlib.resources`` binds ``importlib`` itself, so only an aliased one (``as``) is read-only."""
    tree = ast.parse(text)
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                top = alias.name.split(".")[0]
                if top not in IMPORT_MACHINERY or (module, alias.name) in ALLOWED_MACHINERY and not alias.asname:
                    continue
                if alias.name in READ_ONLY_IMPORTLIB and alias.asname:
                    continue
                yield node.lineno, f"import {alias.name}" + (f" as {alias.asname}" if alias.asname else "")
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module.split(".")[0] in IMPORT_MACHINERY:
            for alias in node.names:
                full = f"{node.module}.{alias.name}" if node.module == "importlib" else node.module
                if full.split(".")[0] == "importlib" and ".".join(full.split(".")[:2]) in READ_ONLY_IMPORTLIB:
                    continue
                yield node.lineno, f"from {node.module} import {alias.name}"
    # the allowed binding is used in its one allowed call and nowhere else (no ``_im = importlib.import_module``)
    for allowed_module, name in ALLOWED_MACHINERY:
        if module != allowed_module:
            continue
        allowed = {(f, c) for m, f, c in ALLOWED_DYNAMIC if m == module}
        inside = {id(n) for function in tree.body if isinstance(function, ast.FunctionDef)
                  for call in ast.walk(function)
                  if isinstance(call, ast.Call) and (function.name, ast.unparse(call)) in allowed
                  for n in ast.walk(call)}
        for node in ast.walk(tree):
            if isinstance(node, ast.Name) and node.id == name and id(node) not in inside:
                yield node.lineno, f"uses {name} outside its one allowed call"


def _parents(name: str) -> list:
    parts = name.split(".")
    return [".".join(parts[:i]) for i in range(1, len(parts))]


def closure_problems(read=lambda m: (layers.SRC / layers.module_file(m)).read_text(encoding="utf-8")):
    """(the modules the client API reaches, statically, with their packages; every import that leaves the client)."""
    seen, todo, problems = set(), list(layers.CLIENT_API), []
    while todo:
        module = todo.pop()
        if module in seen:
            continue
        seen.add(module)
        todo += [p for p in _parents(module) if p not in seen]
        text = read(module)
        for line, function, call in dynamic_imports_of(module, text):
            if (module, function, call) not in ALLOWED_DYNAMIC:
                problems.append(f"{layers.module_file(module)}:{line} calls {call}: a dynamic import in the eval "
                                "client, which the scan cannot follow")
        for line, what in machinery_imports_of(module, text):
            problems.append(f"{layers.module_file(module)}:{line} {what}: the import machinery in the eval client, "
                            "whose loads the scan cannot follow")
        for line, name in imports_of(module, text):
            top = name.split(".")[0]
            if top == "mapnav_eval":
                if name not in layers.CLIENT:
                    problems.append(f"{layers.module_file(module)}:{line} imports {name}: an evaluator module in "
                                    "the eval client")
                else:
                    todo.append(name)
            elif top not in sys.stdlib_module_names and top not in THIRD_PARTY:
                problems.append(f"{layers.module_file(module)}:{line} imports {name}: not a dependency of the eval "
                                "client")
    return seen, problems


def test_the_client_api_reaches_exactly_the_client_and_no_evaluator_module():
    seen, problems = closure_problems()
    assert problems == []
    assert seen == set(layers.CLIENT)                 # no module the client needs is missing, none listed in vain


@pytest.mark.parametrize("module, source, words", [
    ("mapnav_eval.sim.client", "from .gpu import Hold\n", "imports mapnav_eval.sim.gpu: an evaluator module"),
    ("mapnav_eval.sim.client", "def f():\n    from ..score import EvalChannel\n", "mapnav_eval.score: an evaluator"),
    ("mapnav_eval.sim.wire", "from . import launch\n", "mapnav_eval.sim.launch: an evaluator module"),
    ("mapnav_eval.sim.api", "import mapnav_eval.sim.server\n", "mapnav_eval.sim.server: an evaluator module"),
    ("mapnav_eval.sim", "from .backend_sim import BackendSim\n", "mapnav_eval.sim.backend_sim: an evaluator"),
    ("mapnav_eval.hashing", "import shapely\n", "imports shapely: not a dependency of the eval client"),
    # a lazy dynamic import the staged test never calls (review of evalsplit: this mutant survived the import scan)
    ("mapnav_eval.sim.client",
     "def f():\n    importlib.import_module('mapnav_eval.run_config')\n",
     "calls importlib.import_module('mapnav_eval.run_config'): a dynamic import"),

    ("mapnav_eval.root", "def g():\n    return __import__('mapnav_eval.score')\n",
     "calls __import__('mapnav_eval.score')"),
    ("mapnav_eval.root", "def g():\n    return __import__('mapnav_eval.score')\n",
     "calls __import__('mapnav_eval.score')"),
])
def test_the_scan_catches_a_client_module_that_reaches_the_evaluator(module, source, words):
    real = lambda m: (layers.SRC / layers.module_file(m)).read_text(encoding="utf-8")  # noqa: E731
    _, problems = closure_problems(lambda m: real(m) + source if m == module else real(m))
    assert len(problems) == 1 and words in problems[0], problems


# the import machinery, however it is bound (review of evalsplit: each of these got past a scan of calls by name);
# each case may also trip the call scan, so it asserts that the import rule fires, not that it fires alone
@pytest.mark.parametrize("module, source, words", [
    ("mapnav_eval.sim.client", "def f():\n    from importlib import import_module as im\n    im('mapnav_eval.x')\n",
     "from importlib import import_module: the import machinery"),
    ("mapnav_eval.sim.wire", "from importlib import import_module\nimport_module('.launch', 'mapnav_eval.sim')\n",
     "from importlib import import_module: the import machinery"),
    ("mapnav_eval.sim.client", "import importlib\n_im = importlib.import_module\n", "import importlib: the import"),
    ("mapnav_eval.sim.client", "def f():\n    import importlib\n    getattr(importlib, 'import_module')('x')\n",
     "import importlib: the import machinery"),
    ("mapnav_eval.sim.client", "def f():\n    import importlib.util as u\n    u.find_spec('x')\n",
     "import importlib.util as u: the import machinery"),
    ("mapnav_eval.sim.client", "from importlib.machinery import SourceFileLoader\n",
     "from importlib.machinery import SourceFileLoader"),
    ("mapnav_eval.root", "import importlib.resources\n", "import importlib.resources: the import machinery"),
    ("mapnav_eval.sim.client", "def f():\n    import runpy\n    runpy.run_module('x')\n", "import runpy: the"),
    ("mapnav_eval.hashing", "import builtins\n", "import builtins: the import machinery"),
    # mapnav_eval.sim's allowed import, used outside its one allowed call
    ("mapnav_eval.sim", "_im = importlib.import_module\n", "uses importlib outside its one allowed call"),
    ("mapnav_eval.sim", "def h():\n    return importlib.import_module(f'.{module}', __name__)\n",
     "uses importlib outside its one allowed call"),
    ("mapnav_eval.sim.api", "import importlib\n", "import importlib: the import machinery"),   # allowed in sim alone
    ("mapnav_eval.sim", "import importlib as il\n", "import importlib as il: the import machinery"),  # unaliased only
])
def test_the_scan_refuses_the_import_machinery_however_it_is_bound(module, source, words):
    real = lambda m: (layers.SRC / layers.module_file(m)).read_text(encoding="utf-8")  # noqa: E731
    _, problems = closure_problems(lambda m: real(m) + source if m == module else real(m))
    assert any(words in p for p in problems), problems


@pytest.mark.parametrize("source", ["from importlib.resources import files\n", "import importlib.metadata as md\n",
                                    "from importlib import metadata\n", "from importlib import resources\n"])
def test_the_read_only_parts_of_importlib_stay_allowed(source):
    real = lambda m: (layers.SRC / layers.module_file(m)).read_text(encoding="utf-8")  # noqa: E731
    _, problems = closure_problems(lambda m: real(m) + source if m == "mapnav_eval.root" else real(m))
    assert problems == []


def test_the_allowed_dynamic_imports_load_only_evaluator_modules_or_plugins():
    """``mapnav_eval.sim.__getattr__`` and the plug-in importer are the client's dynamic imports (``ALLOWED_DYNAMIC``):
    the first loads its mapping's modules, each an evaluator module, never one a method's side needs; the second
    refuses any module of mapnav_eval (``plugin.framework_module``)."""
    from mapnav_eval import extensions
    with pytest.raises(extensions.PluginError) as exc:
        extensions.import_modules(["mapnav_eval.score"])
    assert exc.value.code == "plugin.framework_module"
    import mapnav_eval.sim as sim
    found = {(m, f, c) for m in layers.CLIENT
             for _, f, c in dynamic_imports_of(m, (layers.SRC / layers.module_file(m)).read_text(encoding="utf-8"))}
    assert found == ALLOWED_DYNAMIC
    loads = {f"mapnav_eval.sim.{m}" for m in sim._EVALUATOR.values()}
    assert loads == {"mapnav_eval.sim.params", "mapnav_eval.sim.rig", "mapnav_eval.sim.backend_sim",
                     "mapnav_eval.sim.launch"} and not loads & set(layers.CLIENT)


def _fresh(code: str, path: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k != "PYTHONPATH"} | {"PYTHONPATH": path}
    return subprocess.run([sys.executable, "-c", code], env=env, capture_output=True, text=True, timeout=60)


METHOD_SIDE = "\n".join(f"import {m}" for m in layers.CLIENT_API) + "\nfrom mapnav_eval.sim import method_view\n"


def test_the_method_side_imports_load_the_client_and_nothing_else_in_a_fresh_process():
    out = _fresh(METHOD_SIDE + "import json, sys\nprint(json.dumps(sorted(sys.modules)))", str(EVAL_SRC))
    loaded = json.loads(out.stdout)
    assert sorted(m for m in loaded if m.split(".")[0] == "mapnav_eval") == sorted(layers.CLIENT), out.stderr


def test_the_evaluator_names_still_come_from_the_sim_package():
    """``mapnav_eval.sim`` exports what it did; an evaluator name loads its module on first use and is that module's
    object."""
    import mapnav_eval.sim as sim
    from mapnav_eval.sim import backend_sim, launch, params, rig
    from mapnav_eval.sim import BackendSim, EpisodeServers, ServerHandle, SimConfig, RigError
    assert (BackendSim, EpisodeServers, ServerHandle, SimConfig, RigError) == (
        backend_sim.BackendSim, launch.EpisodeServers, launch.ServerHandle, params.SimConfig, rig.RigError)
    assert sim.launch_server is launch.launch_server and all(getattr(sim, n) is not None for n in sim.__all__)
    with pytest.raises(AttributeError, match="has no attribute 'no_such_name'"):
        sim.no_such_name
    with pytest.raises(ImportError):
        from mapnav_eval.sim import no_such_name  # noqa: F401


def test_staging_writes_the_client_alone_and_its_wheel_project(tmp_path):
    dest = layers.stage_client(tmp_path / "client")
    files = sorted(p.relative_to(dest).as_posix() for p in dest.rglob("*") if p.is_file())
    assert files == sorted(["pyproject.toml"] + [layers.module_file(m).as_posix() for m in layers.CLIENT])
    for module in layers.CLIENT:
        assert (dest / layers.module_file(module)).read_bytes() == (layers.SRC / layers.module_file(module)).read_bytes()
    project = tomllib.loads((dest / "pyproject.toml").read_text())
    assert project["project"]["name"] == layers.CLIENT_DISTRIBUTION
    assert project["project"]["version"] == layers.__version__ and project["project"]["dependencies"] == ["numpy>=1.24"]
    assert project["build-system"]["build-backend"] == "setuptools.build_meta"
    # the wheel ships the package of every client file, and no other package
    shipped = project["tool"]["setuptools"]["packages"]
    assert shipped == layers.packages() == sorted({".".join(layers.module_file(m).parent.parts) for m in layers.CLIENT})
    assert "mapnav" not in project["tool"]               # the staged folder is never taken for the repository root


@pytest.mark.parametrize("make", [lambda d: (d.mkdir(), (d / "old.py").write_text("")), lambda d: d.write_text("")])
def test_staging_refuses_a_destination_that_is_not_a_new_or_empty_folder(tmp_path, make):
    dest = tmp_path / "client"
    make(dest)
    with pytest.raises(layers.StageRefused, match="layers.dest_not_empty: .* fix: give a new or empty folder"):
        layers.stage_client(dest)
    assert layers.main([str(dest)]) == 1


def _world(tmp_path):
    w, st, cfg = tmp_path / "world.json", tmp_path / "starts.json", tmp_path / "cfg.json"
    w.write_text(json.dumps({"boxes": [{"xmin": 5, "xmax": 6, "ymin": -3, "ymax": 3, "zmin": 0, "zmax": 2}]}))
    st.write_text(json.dumps({"s0": {"x": 0.0, "y": 0.0, "yaw_deg": 0.0}}))
    cfg.write_text(json.dumps({"rig": small_rig_document()}))
    return ["--backend", "kinematic", "--kinematic-world", str(w), "--start-table", str(st), "--config", str(cfg),
            "--runs-root", str(tmp_path / "runs")]


def test_a_method_side_with_only_the_staged_client_on_its_path_drives_a_live_server(tmp_path):
    """The evaluation side starts the server from the whole package; a process whose PYTHONPATH holds only the staged
    client resets, looks, turns and walks through ``method_view(SimClient(socket))``, and cannot import the evaluator."""
    dest = layers.stage_client(tmp_path / "client")
    handle = launch_server(_world(tmp_path), python=sys.executable, log_path=str(tmp_path / "server.log"))
    try:
        code = (METHOD_SIDE + "import json, sys\nfrom mapnav_eval.sim.client import SimClient\n"
                f"c = SimClient({handle.socket_path!r}); c.reset('s0', seed=1, run_id='staged')\n"
                "sim = method_view(c); v = sim.capture_views(); t = sim.turn(30); w = sim.walk(1.0)\n"
                "try:\n    import mapnav_eval.sim.launch\n    evaluator = True\nexcept ImportError:\n"
                "    evaluator = False\n"
                "print(json.dumps({'views': len(v.frames), 'turn': t.ending, 'walk': w.ending, "
                "'evaluator': evaluator, 'from': sys.modules['mapnav_eval'].__file__}))\nc.close()")
        out = _fresh(code, str(dest))
        assert out.returncode == 0, out.stderr
        seen = json.loads(out.stdout)
        assert seen == {"views": 4, "turn": "done", "walk": "done", "evaluator": False,
                        "from": str(dest / "mapnav_eval" / "__init__.py")}
    finally:
        handle.stop(30)
