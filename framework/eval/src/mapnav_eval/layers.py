"""The eval client and the evaluator: the line through mapnav_eval that a method's side never crosses (fw-5).

- ``CLIENT_API``: the modules method code imports (MAINTAINING.md rule 2.1, ``tests/test_method_boundary.py``): the
  simulator's client and API types, the file and folder hashes, the root finder and the plug-in mechanism.
- ``CLIENT``: the eval client, ``CLIENT_API`` and every module it loads (its packages, the wire and rpc codecs, the
  episode-end types). It needs the standard library and numpy only, holds no token and reads no truth.
- Every other module is the evaluator: the server and its backends, the launch (``sim.launch``: the tokens, the GPU
  lock, the remote site), the scorer, the oracle channels, the scenes. A method's side never loads one
  (``framework/eval/tests/test_eval_client.py`` checks the line statically and in a fresh process).

``stage_client(dest)`` writes the eval client alone into ``dest``: a folder a method's ``PYTHONPATH`` can hold in place
of the whole package, and the source of the eval-client wheel (``uv build --wheel DEST``, which fetches setuptools>=77
from an index: the distribution ``map2world-eval-client`` at mapnav_eval's version). ``python -m mapnav_eval.layers
DEST`` does the same.

``cached_client(root)`` is the staged client a run's method gets on its ``PYTHONPATH`` (and, at L1, its one mount of
mapnav_eval): ``<root>/eval-client/<client_sha256()>/``, staged once per client tree and checked on every use
(exactly the client's files and their folders: a bytecode cache, a symlink or an empty folder is refused too), so the
evaluator never reaches the method's path.
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from . import __version__
from .hashing import tree_sha256
from .paths import SRC     # the folder that holds this package (test_workspace forbids a parent-depth path)

CLIENT_API = ("mapnav_eval.sim.client", "mapnav_eval.sim.api", "mapnav_eval.hashing", "mapnav_eval.root",
              "mapnav_eval.extensions")
CLIENT = CLIENT_API + ("mapnav_eval", "mapnav_eval.sim", "mapnav_eval.sim.rpc", "mapnav_eval.sim.wire",
                       "mapnav_eval.episode_end")
CLIENT_DISTRIBUTION = "map2world-eval-client"
CLIENT_CACHE = "eval-client"        # <root>/eval-client/<client_sha256>/: the staged clients (cached_client)
PROJECT = "pyproject.toml"          # the wheel's project file, beside the client's modules


class StageRefused(ValueError):
    """``stage_client`` refused its destination, or ``cached_client`` its cached copy: the message says the code, the
    problem and the fix."""


def module_file(module: str) -> Path:
    """The source file of one of mapnav_eval's modules, relative to ``SRC`` (a package is its ``__init__.py``)."""
    parts = Path(*module.split("."))
    return parts / "__init__.py" if (SRC / parts).is_dir() else parts.with_suffix(".py")


def is_evaluator_module(module: str) -> bool:
    """Whether ``module`` is one of mapnav_eval's modules outside the client: one a method's side cannot import."""
    return (module.split(".")[0] == "mapnav_eval" and module not in CLIENT
            and (SRC / module_file(module)).is_file())


def packages() -> list:
    """The client's packages (the modules whose file is an ``__init__.py``), parents first."""
    return sorted(m for m in CLIENT if module_file(m).name == "__init__.py")


def pyproject() -> str:
    """The eval-client wheel's ``pyproject.toml``: its packages named, so setuptools ships the client's files only."""
    names = ", ".join(f'"{p}"' for p in packages())
    return (f'[project]\nname = "{CLIENT_DISTRIBUTION}"\nversion = "{__version__}"\n'
            'description = "The eval client of map2world (mapnav_eval.layers.CLIENT): what a method\'s side loads."\n'
            'requires-python = ">=3.10"\ndependencies = ["numpy>=1.24"]\n\n'
            '[build-system]\nrequires = ["setuptools>=77"]\nbuild-backend = "setuptools.build_meta"\n\n'
            f'[tool.setuptools]\npackages = [{names}]\n')


def stage_client(dest) -> Path:
    """Write the client's modules (and the wheel's ``pyproject.toml``) into ``dest``, a new or empty folder, and
    return it. Nothing else of mapnav_eval goes there."""
    dest = Path(dest)
    if dest.exists() and (not dest.is_dir() or any(dest.iterdir())):
        raise StageRefused(f"layers.dest_not_empty: {dest} is not an empty folder, and the eval client must hold its "
                           "own modules only; fix: give a new or empty folder")
    dest.mkdir(parents=True, exist_ok=True)
    for module in CLIENT:
        target = dest / module_file(module)
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(SRC / module_file(module), target)
    (dest / PROJECT).write_text(pyproject(), encoding="utf-8")
    return dest


def client_sha256() -> str:
    """The tree hash (``hashing.tree_sha256``) of the eval client as this checkout stages it, its modules and its
    project file: the key of its staged copy and report.json's ``sandbox.eval_client_sha256``."""
    with tempfile.TemporaryDirectory() as tmp:
        return tree_sha256(stage_client(Path(tmp) / "client"))


def _staged_problem(folder: Path, sha: str):
    """Why ``folder`` is not the staged client of tree hash ``sha`` (None: it is): its entries must be the client's
    modules, the project file and the folders that hold them, exactly, and nothing else: no bytecode cache (Python
    reads a planted ``.pyc`` even under ``-B``), no empty folder, and no symlink at all (a symlinked package imports
    whole, and neither the listing nor the tree hash would look inside it). Then its files must have that tree
    hash."""
    if folder.is_symlink():
        return "it is a symlink"
    expected = {module_file(m).as_posix() for m in CLIENT} | {PROJECT}
    folders = {parent.as_posix() for name in expected for parent in Path(name).parents if parent != Path(".")}
    found = set()
    for top, dirs, files in os.walk(folder, followlinks=False):      # a symlinked folder is listed, never entered
        rel = Path(top).relative_to(folder)
        for name in files:
            entry = (rel / name).as_posix()
            found.add(f"{entry} (a symlink)" if (Path(top) / name).is_symlink() else entry)
        for name in dirs:
            entry = (rel / name).as_posix()
            if (Path(top) / name).is_symlink():
                found.add(f"{entry}/ (a symlink)")
            elif entry not in folders and not any((Path(top) / name).iterdir()):
                found.add(f"{entry}/")    # an extra folder with content is named by what it holds
    if found != expected:
        extra, missing = sorted(found - expected), sorted(expected - found)
        return f"it holds {extra or 'no'} other file(s) and lacks {missing or 'none'}"
    if tree_sha256(folder) != sha:
        return f"its files' tree hash is {tree_sha256(folder)}, not {sha}"
    return None


def cached_client(root) -> Path:
    """The staged eval client under ``root`` (the experiments folder): ``<root>/eval-client/<tree hash>/``. Each call
    stages the client into a temporary folder and hashes it; the first call for a tree renames it into place (so a
    parallel run never sees half a client), a later one drops it and checks the cached copy. A cached folder whose
    files are not exactly the client's is refused (``layers.cache_changed``), never used or overwritten."""
    cache = Path(root) / CLIENT_CACHE
    cache.mkdir(parents=True, exist_ok=True)
    fresh = Path(tempfile.mkdtemp(prefix=".staging-", dir=cache))
    try:
        sha = tree_sha256(stage_client(fresh))
        target = cache / sha
        if not target.is_dir():
            try:
                os.rename(fresh, target)
            except OSError:             # a parallel run staged it first: keep theirs (checked below)
                if not target.is_dir():
                    raise
    finally:
        shutil.rmtree(fresh, ignore_errors=True)
    problem = _staged_problem(target, sha)
    if problem is not None:
        raise StageRefused(f"layers.cache_changed: the staged eval client {target} is not the client of tree hash "
                           f"{sha}: {problem}; fix: remove {target} (the next run stages it again)")
    return target


def main(argv=None) -> int:
    args = sys.argv[1:] if argv is None else list(argv)
    if len(args) != 1:
        print("usage: python -m mapnav_eval.layers DEST  (writes the eval client into the new folder DEST)",
              file=sys.stderr)
        return 2
    try:
        print(stage_client(args[0]))
    except StageRefused as e:
        print(e, file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
