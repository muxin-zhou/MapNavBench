"""Where things are in this repository (found from this file, so any checkout runs its own code and data)."""
import importlib.util
from pathlib import Path
import sys
from typing import Dict, Iterable, Mapping, Optional, Sequence

ROOT_MARKER = "[tool.mapnav]"        # the root pyproject.toml's line (mapnav_eval.paths.ROOT_MARKER, kept equal by a test)


def checkout_root(start: Path) -> Path:
    """The checkout that holds ``start``: the nearest folder above it whose pyproject.toml has the line
    ``[tool.mapnav]``. Found here, not through mapnav_eval, because ``use_repository`` must know this checkout before
    anything of mapnav_eval is imported. RuntimeError outside a checkout (the runner runs from its repository)."""
    for folder in Path(start).resolve().parents:
        marker = folder / "pyproject.toml"
        try:
            if marker.is_file() and ROOT_MARKER in (line.strip() for line in marker.read_text().splitlines()):
                return folder
        except (OSError, UnicodeDecodeError):
            continue
    raise RuntimeError(f"runner.no_checkout: {start} is in no checkout of this repository (no pyproject.toml with "
                       f"{ROOT_MARKER} above it); fix: run ./mapnav from its repository")


REPO = checkout_root(Path(__file__))
RUNNER_SRC = REPO / "framework" / "runner" / "src"
EVAL_SRC = REPO / "framework" / "eval" / "src"
TOOLKIT_SRC = REPO / "framework" / "toolkit" / "src"
AGENT_SRC = REPO / "framework" / "agent" / "src"       # mapnav_agent: what every harness's agent shares
FRAMEWORK_PACKAGES = ("mapnav_runner", "mapnav_eval", "mapnav_toolkit", "mapnav_agent")   # what the runner runs on
HARNESSES = REPO / "harnesses"
# this repository's own; the baselines it runs; the reference bounds (no published method and not ours)
HARNESS_GROUPS = (HARNESSES / "ours", HARNESSES / "baselines", HARNESSES / "reference")
DATA = REPO / "data"                # robots/, assets/ and the colleague's maps/, areas/, truth/
SEMANTICS_CONFIG = REPO / "data" / "assets" / "perception" / "semantics.json"   # the RGB semantics (models named by hub id)
DEFAULT_EXPERIMENTS = REPO / "experiments"     # gitignored: inputs, configs and runs (its experiment files are kept)


def area_dir(kind: str, area: str) -> Path:
    """``data/maps``, ``data/areas`` or ``data/truth`` folder of one area (``truth`` is evaluation side only)."""
    return DATA / kind / f"area_{area}"


def harness_folders(groups: Sequence[Path] = HARNESS_GROUPS, installed: Optional[Mapping] = None) -> Dict[str, Path]:
    """{name: folder} of every harness (design) of this repository: each ``<group>/<name>/`` of ``groups``
    (``harnesses/ours``, ``harnesses/baselines``, ``harnesses/reference``) whose package ``<name>/src/<name>/`` has a command (``__main__.py``). A
    name is unique across the groups: one found twice is refused (ValueError naming both folders). No name is reserved:
    analysis/ holds only harnesses' folders (owner, 2026-10-22).

    ``installed``: the ``map2world.harnesses`` entry points (``mapnav_eval.extensions.load``) are added to what the
    scan finds (``installed_harness_folders``)."""
    found: Dict[str, Path] = {}
    for group in groups:
        if not group.is_dir():
            continue
        for folder in sorted(group.iterdir()):
            if not (folder / "src" / folder.name / "__main__.py").is_file():
                continue
            if folder.name in found:
                raise ValueError(f"two harnesses are named {folder.name!r}: {found[folder.name]} and {folder} (a "
                                 "harness's name is unique across harnesses/ours, harnesses/baselines and "
                                 "harnesses/reference)")
            found[folder.name] = folder
    return found if installed is None else installed_harness_folders(installed, found)


def installed_harness_folders(installed: Mapping, scanned: Mapping[str, Path]) -> Dict[str, Path]:
    """``scanned`` plus each installed harness (a ``map2world.harnesses`` entry point ``<name> = "<name>"``,
    ``mapnav_eval.extensions.Plugin``): its folder is the project folder it was installed from, which holds
    ``src/<name>/__main__.py`` (the runner runs a harness from its ``src/``, under its own PYTHONPATH). A name this
    checkout already has is this checkout's harness when the installed copy is the same folder, or the same folder
    of another checkout of this repository (a worktree run with another clone's venv: this checkout's code wins, as
    ``use_repository`` requires); any other copy of that name is refused (ValueError naming both)."""
    from mapnav_eval.paths import is_repo_root
    found = dict(scanned)
    for name, plugin in sorted(installed.items()):
        where = f"the harness plug-in {name!r} ({plugin.distribution} {plugin.version})"
        if plugin.value != name:
            raise ValueError(f"plugin.harness_value: {where} points at {plugin.value!r}; fix: declare it as "
                             f'{name} = "{name}" (a harness is the package of its name)')
        if plugin.location is None:
            raise ValueError(f"plugin.harness_not_local: {where} is installed from a wheel, not from its project "
                             "folder; fix: install it from its folder (uv sync, or pip install -e FOLDER)")
        folder = Path(plugin.location).resolve()
        if not (folder / "src" / name / "__main__.py").is_file():
            raise ValueError(f"plugin.harness_layout: {where} has no command at {folder / 'src' / name / '__main__.py'}"
                             "; fix: a harness keeps its package in src/<name>/ with a __main__.py")
        if name not in found:
            found[name] = folder
            continue
        mine = found[name].resolve()
        if folder == mine:
            continue
        other_root = next((p for p in folder.parents if is_repo_root(p)), None)
        if other_root is not None and _relative(folder, other_root) == _relative(mine, REPO.resolve()) is not None:
            continue                                   # another checkout's copy of this checkout's harness
        raise ValueError(f"plugin.duplicate: two harnesses are named {name!r}: {found[name]} and {where} at "
                         f"{folder}; fix: uninstall one of them or rename it")
    return found


def _relative(path: Path, root: Path) -> Optional[Path]:
    """``path`` relative to ``root``, or None when it is not under it (a scanned folder linked from elsewhere)."""
    try:
        return path.relative_to(root)
    except ValueError:
        return None


def _first(paths: Iterable[Path]) -> None:
    """Put the paths at the front of sys.path, in the order given (each once)."""
    for path in reversed([str(p) for p in paths]):
        while path in sys.path:
            sys.path.remove(path)
        sys.path.insert(0, path)


def _own_hashing():
    """This checkout's ``mapnav_eval.hashing`` (standard library only), loaded from its file: the package of that
    name may be the other copy being refused."""
    spec = importlib.util.spec_from_file_location("_mapnav_runner_hashing", EVAL_SRC / "mapnav_eval" / "hashing.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _check(name: str, origin: Optional[str], src: Path) -> None:
    """Refuse a package that is not this checkout's copy, naming both copies by version and tree hash."""
    if origin is None or Path(src).resolve() not in Path(origin).resolve().parents:   # links resolved on both sides
        from .exits import refuse
        tree_sha256 = _own_hashing().tree_sha256
        found = (f"{origin} (tree {tree_sha256(Path(origin).parent)[:12]})" if origin else "nowhere")
        mine = src / name
        refuse(f"{name} comes from {found}, not from this repository's {mine}"
               + (f" (tree {tree_sha256(mine)[:12]})" if mine.is_dir() else ""))


def use_repository(design: Optional[str] = None) -> None:
    """Put this repository's code first on sys.path and check that it is what Python imports, never a copy installed
    in the environment (MAINTAINING.md rule 12.3): the runner, mapnav_eval, the toolkit and the agent core
    (``mapnav_agent``); with ``design`` (a harness name), also that harness's code (``Design.python_path``: the toolkit, the agent core
    and its ``src/``). From then on a retired package name is refused at import
    (``mapnav_toolkit.retired_names``).

    The runner's entry point calls it first, before it imports anything that loads mapnav_eval, the toolkit or a
    harness; without a harness, so method code never gets onto the runner's path."""
    _first([RUNNER_SRC, TOOLKIT_SRC, AGENT_SRC, EVAL_SRC])
    import mapnav_agent
    import mapnav_eval
    import mapnav_runner
    import mapnav_toolkit
    for module, src in ((mapnav_runner, RUNNER_SRC), (mapnav_eval, EVAL_SRC), (mapnav_toolkit, TOOLKIT_SRC),
                        (mapnav_agent, AGENT_SRC)):
        _check(module.__name__, module.__file__, src)
    from mapnav_toolkit.retired_names import install as refuse_retired_names
    try:
        refuse_retired_names()
    except ImportError as exc:
        from .exits import refuse
        refuse(str(exc))
    if design is None:
        return
    try:
        from .designs import get
    except ValueError as exc:                      # two harnesses of one name
        from .exits import refuse
        refuse(str(exc))
    spec = get(design)
    _first([Path(p) for p in spec.python_path()])
    found = importlib.util.find_spec(spec.package)
    _check(spec.package, found.origin if found else None, spec.folder / "src")
