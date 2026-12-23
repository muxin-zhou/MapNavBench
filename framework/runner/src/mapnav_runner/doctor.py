"""``./mapnav doctor``: whether this machine is ready, as a list of checks. It reports and never fixes.

Each check is ``{"check", "status", "detail", "fix"}`` with status ``ok``, ``warn`` (a run may still go, or only some
runs need it) or ``fail`` (nothing runs until it is fixed); the command exits 1 when one failed. The checks: the
Python (warned when it is not the reference interpreter, the minor version ``.python-version`` names) and its venv,
the method's Python against the same reference (``method_python_check``), this checkout's packages (installed, at their source version, from this checkout), the method's
interpreter (an isolated environment, or one shared with the runner: ``method_interpreter_check``) and the checkout's
method environment against uv.lock (``method_venv_check``), the frontier CLIs'
versions (``--version`` only: no model is reached), MIP's interpreter (mip_nav), each seat client a harness declares
a least version for, against it (``seat_client_checks``), each seat client whose wire a harness captured, against the version it
was captured on (``seat_wire_checks``), the ``zstd`` program (a BIM area's
install), bubblewrap and unprivileged user namespaces (the sandbox's level L1), and the free disk under the experiments
folder. ``./mapnav machine`` stays
the profile's own report (what is set, what each run mode needs).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import sys
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Iterable, List, Mapping, Optional

from .paths import REPO

COMMAND = "doctor"
CLIS = ("claude", "codex")                 # the frontier CLIs the seats start
CLI_TIMEOUT_S = 15.0
# MIP's interpreter as mip_nav finds it (mip_nav.trip.PYTHON_ENV, DEFAULT_PYTHON; tests/test_doctor.py checks they agree)
MIP_PYTHON_ENV = "MAPNAV_MIP_PYTHON"
MIP_DEFAULT_PYTHON = "~/.local/share/mapnav/mip/bin/python"
MIN_FREE_GB = 20.0                          # a run folder with frames and logs is well under this; many runs are not
USERNS_FILES = {"/proc/sys/user/max_user_namespaces": lambda v: int(v) > 0,
                "/proc/sys/kernel/unprivileged_userns_clone": lambda v: v == "1",              # Debian, older Ubuntu
                "/proc/sys/kernel/apparmor_restrict_unprivileged_userns": lambda v: v == "0"}  # Ubuntu 24.04


@dataclass(frozen=True)
class Check:
    check: str
    status: str                             # ok | warn | fail
    detail: str
    fix: str = ""


# The reference interpreter: the Python minor version the repository's .python-version names (scripts/setup.sh
# builds both venvs on it with uv). Every pin under data/ and every recorded suite run was made on it; another minor
# version still runs (requires-python >= 3.10), warned.
PYTHON_VERSION_FILE = REPO / ".python-version"
SETUP_FIX = "run scripts/setup.sh (with uv it builds the venvs on the reference interpreter)"
RESTORE_FIX = "restore .python-version from git (git checkout -- .python-version); setup does not recreate it"


def reference_python(path: Path = PYTHON_VERSION_FILE) -> Optional[str]:
    """The ``major.minor`` the file names (its first line that is neither empty nor a ``#`` comment, as uv reads it;
    ``3.13``, or ``3.13.x`` read as ``3.13``), else None."""
    lines = [line.strip() for line in (_read(str(path)) or "").splitlines()]
    first = next((line for line in lines if line and not line.startswith("#")), "")
    m = re.fullmatch(r"(\d+)\.(\d+)(?:\.\d+)?", first)
    return f"{m.group(1)}.{m.group(2)}" if m else None


def reference_fix(reference: Optional[str]) -> str:
    """The fix of a warning: restore the file when no reference is named, else run setup."""
    return SETUP_FIX if reference else RESTORE_FIX


def reference_words(version: Optional[str], reference: Optional[str]) -> Optional[str]:
    """Why ``version`` (``major.minor.micro``) is not the reference interpreter, or None when it is."""
    if not reference:
        return f"no reference interpreter named ({shown_repo(PYTHON_VERSION_FILE)} missing or unreadable)"
    if version is None:
        return f"its version is not known; the reference is Python {reference}"
    if ".".join(version.split(".")[:2]) != reference:
        return (f"Python {version} is not the reference interpreter, Python {reference} ({PYTHON_VERSION_FILE.name}): "
                "pins and recorded runs were made on the reference")
    return None


def shown_repo(path: Path) -> str:
    try:
        return str(Path(path).relative_to(REPO))
    except ValueError:
        return str(path)


def python_checks(version_info=None, reference: Optional[str] = None) -> List[Check]:
    """The runner's Python: fail below 3.10; warn when it is not the reference minor version (``reference_python``);
    and whether it runs in a venv. ``version_info`` and ``reference`` stand in for this process's and the file's."""
    info = tuple((version_info or sys.version_info)[:3])
    version = "%d.%d.%d" % info
    reference = reference_python() if reference is None else reference
    if info < (3, 10):
        out = [Check("python", "fail", version, "use Python 3.10 or newer (scripts/setup.sh)")]
    else:
        why = reference_words(version, reference)
        out = [Check("python", "warn" if why else "ok", why or f"Python {version}, the reference interpreter "
                     f"(Python {reference})", reference_fix(reference) if why else "")]
    in_venv = sys.prefix != sys.base_prefix
    out.append(Check("venv", "ok" if in_venv else "warn", sys.prefix,
                     "" if in_venv else "run in the repository's venv (scripts/setup.sh, or set MAPNAV_PYTHON)"))
    return out


def workspace_members(repo: Path = REPO) -> List[Path]:
    """The member folders of the repository's uv workspace (the root pyproject.toml's ``tool.uv.workspace``)."""
    try:
        import tomllib
    except ModuleNotFoundError:                                  # Python 3.10
        import tomli as tomllib
    data = tomllib.loads((repo / "pyproject.toml").read_text())
    return [repo / m for m in data.get("tool", {}).get("uv", {}).get("workspace", {}).get("members", [])]


def _project(folder: Path) -> tuple:
    """(distribution name, source version) of a member's pyproject.toml: ``project.version``, or for a dynamic version
    the ``__version__`` literal of the module ``tool.setuptools.dynamic.version.attr`` names, read from its source
    under ``src/`` (never imported); None when neither gives one."""
    try:
        import tomllib
    except ModuleNotFoundError:
        import tomli as tomllib
    data = tomllib.loads((folder / "pyproject.toml").read_text())
    project = data["project"]
    if project.get("version") is not None:
        return project["name"], project["version"]
    attr = (((data.get("tool") or {}).get("setuptools") or {}).get("dynamic") or {}).get("version", {}).get("attr")
    return project["name"], _source_version(folder, attr) if isinstance(attr, str) else None


def _source_version(folder: Path, attr: str) -> Optional[str]:
    """The string literal assigned to ``attr`` (``pkg.module.__version__``) in its module's source under src/."""
    import ast
    module, _, name = attr.rpartition(".")
    base = folder / "src" / Path(*module.split("."))
    for path in (base / "__init__.py", base.with_suffix(".py")):
        try:
            tree = ast.parse(path.read_text())
        except (OSError, SyntaxError, UnicodeDecodeError):
            continue
        for node in tree.body:
            if (isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == name for t in node.targets)
                    and isinstance(node.value, ast.Constant) and isinstance(node.value.value, str)):
                return node.value.value
    return None


def package_checks(members: Iterable[Path], find: Optional[Callable] = None) -> List[Check]:
    """Each workspace member: installed, at the version its source states, from this checkout's folder. Installed
    from another checkout is a warning: this checkout's code is what runs (``paths.use_repository``), but the venv
    is that checkout's."""
    from mapnav_eval.extensions import installed, local_folder
    out = []
    for folder in members:
        name, version = _project(folder)
        dist = (find or installed)(name)
        if dist is None:
            out.append(Check(f"package {name}", "fail", "not installed", "scripts/setup.sh (uv sync --all-packages)"))
            continue
        where, editable = local_folder(dist)
        if version is not None and dist.version != version:
            out.append(Check(f"package {name}", "fail", f"installed {dist.version}, source {version}",
                             "scripts/setup.sh (the installed metadata is stale)"))
        elif where is None or where.resolve() != folder.resolve():
            out.append(Check(f"package {name}", "warn", f"{dist.version} installed from {where or 'a wheel'}",
                             f"scripts/setup.sh in this checkout, for a venv of its own ({folder})"))
        else:
            out.append(Check(f"package {name}", "ok", f"{dist.version} ({'editable' if editable else 'local'})"))
    return out


def _version(argv: List[str]) -> Optional[str]:
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=CLI_TIMEOUT_S,
                              stdin=subprocess.DEVNULL)
    except (OSError, subprocess.TimeoutExpired):
        return None
    text = (done.stdout or done.stderr).strip()
    return text.splitlines()[0] if done.returncode == 0 and text else None


def cli_checks(profile_cli: Mapping[str, Path]) -> List[Check]:
    """Each frontier CLI: the profile's path, else the one on PATH, and its ``--version``. Missing is a warning (only
    the runs of a seat on that CLI need it)."""
    out = []
    for name in CLIS:
        path = str(Path(profile_cli[name]).expanduser()) if name in profile_cli else shutil.which(name)
        if not path or not os.access(path, os.X_OK):
            out.append(Check(f"cli {name}", "warn", "not found", f"install it, or name it in the profile's cli.{name}"))
            continue
        version = _version([path, "--version"])
        out.append(Check(f"cli {name}", "ok" if version else "warn", f"{path}: {version or 'no --version answer'}",
                         "" if version else f"check that {path} runs"))
    return out


def seat_client_checks(machine, found: Optional[Mapping] = None, probe: Optional[Callable] = None) -> List[Check]:
    """Each seat client a harness declares a least version for (its contract's ``seat_client_minimums``), as a run
    with the profile's CLIs would run it (``episode.client_minimums``: the profile's ``cli.<backend>``, else the
    contract's seat client, else the seat's default), against that minimum (``episode.client_minimum_problem``): ok
    at or above it, a warning below it or when it does not answer (a full run of that model is refused then,
    SEAT_CLIENT_TOO_OLD). ``found``: {name: Design} (default: the registered harnesses; one whose contract cannot be
    asked is a warning); ``probe``: ``mapnav_agent.gateways.client_version``."""
    from . import designs, episode
    if probe is None:
        from mapnav_agent.gateways import client_version as probe
    out = []
    for name, design in sorted((found if found is not None else designs.DESIGNS_BY_NAME).items()):
        try:
            declared = design.contract.get("seat_client_minimums") or {}
            if not declared:
                continue
            seats = design.contract.get("seats") or {}
            backends = sorted(b for b, seat in seats.items() if seat in declared and b != "*")
            rows = []
            for backend in backends:
                for model in declared[seats[backend]]:
                    models = {r.name: {"backend": backend, "model": model} for r in design.roles if r.cli}
                    executables = {r: machine.executable(backend) if machine is not None else "" for r in models}
                    rows += episode.client_minimums(design, models, executables)
        except ValueError as exc:
            out.append(Check(f"seat client {name}", "warn", f"its contract could not be asked: {exc}"))
            continue
        for row in {(r["seat"], r["model"], r["path"]): r for r in rows}.values():
            version = probe(row["path"]) if row["path"] is not None else {}
            problem = episode.client_minimum_problem(row, version)
            label = f"seat client {name} {row['seat']} {row['model']}"
            detail = f"{row['path']}: {version.get('version') or 'no version'} (needs {row['minimum']} or newer)"
            out.append(Check(label, "ok" if problem is None else "warn", detail if problem is None else
                             f"{problem}; needs {row['minimum']} or newer: a full run of {row['model']} is refused "
                             f"({episode.SEAT_CLIENT_TOO_OLD})",
                             "" if problem is None else "run scripts/setup.sh (it installs the harness's pinned "
                             "client), or name a newer CLI in the profile's cli.<backend> or with --executable"))
    return out


def seat_wire_checks(machine, found: Optional[Mapping] = None, probe: Optional[Callable] = None) -> List[Check]:
    """Each seat a harness captured the wire of (its contract's ``seat_client_wire``: {seat: version}), its client as a run
    with the profile's CLIs would run it (``episode.cli_clients``) against the version the wire was captured on: ok when it
    is that version, a warning otherwise (a full comparison run on it is refused then, SEAT_CLIENT_UNPINNED). ``found`` and
    ``probe`` as ``seat_client_checks``'s."""
    from . import designs, episode
    if probe is None:
        from mapnav_agent.gateways import client_version as probe
    out = []
    for name, design in sorted((found if found is not None else designs.DESIGNS_BY_NAME).items()):
        try:
            declared = design.contract.get("seat_client_wire") or {}
            if not declared:
                continue
            seats = design.contract.get("seats") or {}
            paths = {}
            for backend in sorted(b for b, seat in seats.items() if seat in declared and b != "*"):
                models = {r.name: {"backend": backend, "model": None} for r in design.roles if r.cli}
                executables = {r: machine.executable(backend) if machine is not None else "" for r in models}
                for _, seat, path in episode.cli_clients(design, models, executables).values():
                    if seat in declared:
                        paths[(seat, path)] = declared[seat]["version"]
        except ValueError as exc:
            out.append(Check(f"seat wire {name}", "warn", f"its contract could not be asked: {exc}"))
            continue
        for (seat, path), captured in sorted(paths.items(), key=lambda item: (item[0][0], str(item[0][1]))):
            version = (probe(path) if path is not None else {}).get("version")
            label = f"seat wire {name} {seat}"
            if version == captured:
                out.append(Check(label, "ok", f"{path}: {version}, the version its wire was captured on"))
            else:
                out.append(Check(label, "warn", f"{path}: {version or 'no version'}, but its wire was captured on {captured}: a full "
                                 f"comparison run is refused ({episode.SEAT_CLIENT_UNPINNED})",
                                 "run the pinned client (scripts/setup.sh; no cli.<backend> or --executable for it), or re-pin "
                                 "the wire on this one (MAINTAINING.md 9.9)"))
    return out


def mip_check(environ: Mapping[str, str] = os.environ) -> Check:
    """MIP's interpreter, which mip_nav's trips start."""
    path = Path(environ.get(MIP_PYTHON_ENV) or MIP_DEFAULT_PYTHON).expanduser()
    if not os.access(path, os.X_OK):
        return Check("mip interpreter", "warn", f"{path} is missing (mip_nav runs need it)",
                     "scripts/setup.sh builds it (with uv)")
    version = _version([str(path), "-c", "import sys; print(sys.version.split()[0])"])
    return Check("mip interpreter", "ok" if version else "warn", f"{path}: Python {version or '?'}",
                 "" if version else f"check that {path} runs")


class _NoHarness:
    """A method's PYTHONPATH with no harness of its own (``designs.Design.python_path`` less its ``src/``): what doctor
    probes, so every registered harness counts as another."""
    name = ""

    @staticmethod
    def python_path() -> list:
        from .paths import AGENT_SRC, TOOLKIT_SRC
        return [str(TOOLKIT_SRC), str(AGENT_SRC)]


# The fix for a method interpreter the machine profile names (``method_python``) that is shared or does not run:
# scripts/setup.sh changes nothing there, the profile key is what chose it.
NAMED_FIX = ("remove method_python from the machine profile to use .venv-method (scripts/setup.sh builds it), or point "
             "it at a Python that runs and does not hold the framework")


def method_interpreter_check(python: str, where: str = "the default", named: bool = False) -> Check:
    """The method's interpreter (``machine.method_python``; ``where``: where it comes from,
    ``Machine.method_python_source``) asked, as a run's probe asks it (``spawn.probe_interpreter``, with the method's
    environment from ``spawn.method_env``: the toolkit, the agent core and a staged eval client; no harness), what of
    the framework it finds: isolated is ok; one that finds the runner, an evaluator module or a harness is shared with
    the runner, a warning (a comparison run on it is refused ``METHOD_PATH_LEAK``); one that does not answer, does not
    exist, or cannot be asked (no room for the staged client), is a warning too (the level of every interpreter only
    some runs need: MIP's, a CLI). ``named``: the machine profile names it (``Machine.method_python_named``), so the
    fix is the profile key (``NAMED_FIX``), never scripts/setup.sh."""
    import tempfile
    from mapnav_eval.layers import stage_client
    from . import spawn
    try:
        with tempfile.TemporaryDirectory(prefix="mapnav-doctor-") as tmp:
            client = stage_client(Path(tmp) / "client")
            env = spawn.method_env(_NoHarness(), None, client)
            found = spawn.probe_interpreter(python, env, spawn.framework_names(_NoHarness.name))
    except (spawn.ProbeFailed, OSError) as exc:
        return Check("method interpreter", "warn", f"{where}, {python}: could not be probed: {exc}",
                     NAMED_FIX if named else f"check that it runs, or {spawn.LEAK_FIX}")
    if not found["importable"]:
        return Check("method interpreter", "ok", f"{where}, {python}: isolated, nothing of the framework importable")
    names = found["importable"]
    return Check("method interpreter", "warn",
                 f"{where}, {python}: shared with the runner, it imports {', '.join(names[:6])}"
                 + (f" and {len(names) - 6} more" if len(names) > 6 else "")
                 + " (a comparison run on it is refused METHOD_PATH_LEAK; a diagnostic one is warned)",
                 NAMED_FIX if named else spawn.LEAK_FIX)


def method_python_check(python: str, where: str = "the default", reference: Optional[str] = None,
                        timeout_s: float = CLI_TIMEOUT_S) -> Check:
    """The method's interpreter (``machine.method_python``, by default ``.venv-method``'s) against the reference minor
    version: asked its ``major.minor.micro`` (``provenance.interpreter_version``); another version, or one
    that does not answer, is a warning naming scripts/setup.sh."""
    from mapnav_eval.provenance import interpreter_version
    reference = reference_python() if reference is None else reference
    version = interpreter_version(python, timeout_s)
    why = reference_words(version, reference)
    detail = f"{where}, {python}: " + (why or f"Python {version}, the reference interpreter (Python {reference})")
    return Check("method python", "warn" if why else "ok", detail, reference_fix(reference) if why else "")


def find_uv() -> Optional[str]:
    """uv as scripts/setup.sh finds it: on PATH, else ``~/.local/bin/uv``; None without one."""
    found = shutil.which("uv") or str(Path("~/.local/bin/uv").expanduser())
    return found if os.access(found, os.X_OK) else None


# uv's exit status for a usage error (an argument it does not know, as an older uv would say of `sync --check`) and
# for its own failures (a member's metadata it cannot build: "Failed to generate package metadata"); `uv sync --check`
# of an environment that differs from the lock exits 1 (uv 0.12). Which one it was is in uv's own message.
UV_ERROR = 2


def method_venv_check(venv: Path, uv: Optional[str], repo: Path = REPO) -> Check:
    """The checkout's method environment (``machine.METHOD_VENV``) against uv.lock, as ``scripts/setup.sh`` syncs it
    (``uv sync --check``, offline: nothing is changed or fetched): one that lags the lock (a pull that added a
    dependency, the runner's venv re-synced and this one not) is a warning, since its method would fail on an import
    after its run folder exists. No such environment, no uv to ask, or a uv that refuses the question (exit
    ``UV_ERROR``: a usage error, as an older uv without ``sync --check`` gives, never read as a difference) is a
    warning naming why."""
    if not os.access(Path(venv) / "bin" / "python", os.X_OK):
        return Check("method environment", "warn", f"{venv} is not built (the method runs in the runner's own Python)",
                     "run scripts/setup.sh to build .venv-method")
    if uv is None:
        return Check("method environment", "warn", f"{venv}: not checked against uv.lock (no uv)",
                     "install uv (https://docs.astral.sh/uv/), then scripts/setup.sh")
    argv = [uv, "sync", "--project", str(repo), "--all-packages", "--locked", "--no-install-workspace", "--no-dev",
            "--check", "--offline"]
    try:
        done = subprocess.run(argv, capture_output=True, text=True, timeout=CLI_TIMEOUT_S, stdin=subprocess.DEVNULL,
                              env={**os.environ, "UV_PROJECT_ENVIRONMENT": str(venv)})
    except (OSError, subprocess.TimeoutExpired) as exc:
        return Check("method environment", "warn", f"{venv}: uv could not check it ({exc})", f"check that {uv} runs")
    if done.returncode == 0:
        return Check("method environment", "ok", f"{venv}: as uv.lock pins it")
    said = (done.stderr or done.stdout).strip().splitlines()
    if done.returncode == UV_ERROR:          # not a difference: uv refused the question itself
        return Check("method environment", "warn",
                     f"{venv}: uv could not check it against uv.lock (exit {UV_ERROR}, a usage error or uv's own "
                     f"failure, not a difference: {said[-1] if said else 'no message'})",
                     "read uv's message above; if it does not know --check, update uv")
    return Check("method environment", "warn", f"{venv} differs from uv.lock: {said[-1] if said else done.returncode}",
                 "run scripts/setup.sh (it re-syncs .venv-method)")


ZSTD = "zstd"                               # what installs a building-floor (BIM) area (bim_areas) and its tests


def zstd_check(which: Callable[[str], Optional[str]] = shutil.which) -> Check:
    """The ``zstd`` program on PATH: installing a building-floor area (``./mapnav area prepare`` of a BIM area) and
    its tests need it; a warning, since no other run does."""
    found = which(ZSTD)
    return Check("zstd", "ok" if found else "warn", found or "zstd not on PATH (installing a building-floor area and "
                 "its tests need it)", "" if found else "install it (Ubuntu: sudo apt install zstd)")


def _read(path: str) -> Optional[str]:
    try:
        return Path(path).read_text().strip()
    except OSError:
        return None


def sandbox_checks(which: Callable[[str], Optional[str]] = shutil.which,
                   read: Callable[[str], Optional[str]] = _read) -> List[Check]:
    """Bubblewrap and unprivileged user namespaces: both are needed for the sandbox's level L1; without them a run
    uses L0, which needs neither (so these are warnings)."""
    bwrap = which("bwrap")
    out = [Check("bubblewrap", "ok" if bwrap else "warn", bwrap or "bwrap not on PATH",
                 "" if bwrap else "without it runs use sandbox level L0 (ask the admin for the bubblewrap package)")]
    blocked = [f"{path} = {value}" for path, allowed in USERNS_FILES.items()
               for value in [read(path)] if value is not None and not allowed(value)]
    out.append(Check("user namespaces", "warn" if blocked else "ok",
                     "; ".join(blocked) or "unprivileged user namespaces allowed",
                     "an admin allows them (Ubuntu 24.04: an AppArmor profile for bwrap); else runs use L0"
                     if blocked else ""))
    return out


def disk_check(folder: Path) -> Check:
    probe = Path(folder).expanduser()
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    free = shutil.disk_usage(probe).free / 1e9
    return Check("disk", "ok" if free >= MIN_FREE_GB else "warn", f"{free:.1f} GB free under {probe}",
                 "" if free >= MIN_FREE_GB else f"free space, or point the profile's experiments elsewhere "
                                                f"(under {MIN_FREE_GB:g} GB)")


def profile_check(machine, error: Optional[str]) -> Check:
    """The machine profile: loaded (its file, or none: the defaults), or the reason it could not be."""
    if error is not None:
        return Check("machine profile", "fail", error, "fix the profile (configs/machine.example.json shows every key)")
    from .machine import default_profile
    where = machine.profile or default_profile()
    return Check("machine profile", "ok", str(where) if Path(where).is_file() else f"none at {where}: the defaults")


def checks(machine, profile_error: Optional[str] = None) -> List[Check]:
    """Every check; a profile that failed to load (``profile_error``, ``machine`` None) is one failed check and the
    others run on the defaults (CLIs from PATH, the default experiments folder)."""
    from .paths import DEFAULT_EXPERIMENTS
    from .machine import METHOD_VENV, Machine
    cli = machine.cli if machine is not None else {}
    experiments = machine.experiments if machine is not None else DEFAULT_EXPERIMENTS
    method = machine if machine is not None else Machine()        # the method's interpreter a run would use
    return ([profile_check(machine, profile_error)] + python_checks() + package_checks(workspace_members())
            + [method_venv_check(METHOD_VENV, find_uv()),
               method_interpreter_check(method.method_python, method.method_python_source(),
                                        named=method.method_python_named),
               method_python_check(method.method_python, method.method_python_source())]
            + cli_checks(cli) + [mip_check()] + seat_client_checks(machine) + seat_wire_checks(machine) + [zstd_check()] + sandbox_checks()
            + [disk_check(experiments)])


def run(args, machine, profile_error: Optional[str] = None) -> int:
    found = checks(machine, profile_error)
    if args.json:
        print(json.dumps([asdict(c) for c in found], indent=1))
    else:
        width = max(len(c.check) for c in found)
        for c in found:
            print(f"{c.status:4}  {c.check:{width}}  {c.detail}" + (f"\n      {'':{width}}  fix: {c.fix}" if c.fix
                                                                   and c.status != "ok" else ""))
    return 1 if any(c.status == "fail" for c in found) else 0
