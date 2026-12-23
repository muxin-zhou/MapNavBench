"""The method's sandbox (fw-5): what the method's process can reach of this machine, by level.

- **L0** (the default; any Ubuntu server, no root): no truth file sits in the run folder while the method runs. The
  evaluation side (``evaluation/``: the episode row, the true start, the server's config and log; ``harness/``: the
  server's runs root; ``config.json``, whose walk cap derives from L*; ``code/``, whose diff can hold local edits of
  data/truth/) is made in an evaluation-side folder outside the run folder (``evaluation_side``) and moved into
  the run folder after the method has exited, when the run is sealed (``settle``). The tokens reach the simulator
  server through an inherited pipe (``mapnav_eval.sim.tokens``); the method gets a scrubbed environment
  (``spawn.METHOD_ENV_KEEP``) and its working folder is ``method/``.
- **L1** (bubblewrap where it is installed and unprivileged user namespaces are allowed; Ubuntu 24.04 restricts
  them by default): L0, and the method runs in a mount namespace (``bwrap_argv``) holding the system folders read
  only, ``inputs/`` read only, ``method/`` writable, the harness code and the method's Python read only, the sim
  socket (and a labelled oracle row's relay socket), a private ``/tmp`` and ``$HOME``, and the profile's own extra
  folders (``ro``, ``rw``: a CLI and its login, MIP's interpreter, a model cache). The network is shared: the CLIs
  reach their model providers.
- **L2**, a container, is documented only (docs/architecture/sandbox.md): the runner runs inside it at L0 or L1.

The machine profile names the level (``sandbox``: {level, ro, rw}); the run records it (report.json ``sandbox``,
``record``) and its row identity carries the level, so one result row never mixes levels (whether a comparison may
pair an L0 row with an L1 row is the owner's to rule; ``pairing.like_key`` holds no level). A level the machine cannot
give is refused before the run folder exists (``SandboxRefused``, ``SANDBOX_UNAVAILABLE``).

Stopping an L1 method: bubblewrap forwards no signal, so the supervisor's SIGINT and SIGTERM go to the method's own
process inside the sandbox (``ConfinedProcess``, its host pid from bubblewrap's ``--info-fd``), and only SIGKILL goes
to bubblewrap (which takes the sandbox with it). A stopped L1 method gets the same chance to write its result as an
L0 one. Either level's method starts with the stop signals' default disposition (``default_stop_signals``), so a
runner started in the background (SIGINT ignored) still stops it at once.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
import functools
import glob
import json
import os
from pathlib import Path
import pwd
import shutil
import signal
import subprocess
import time
from typing import Any, Callable, Dict, List, Mapping, Optional, Sequence, Tuple

SCHEMA = "mapnav.sandbox/2"      # /2: the record names the staged eval client (eval_client_sha256)
LEVELS = ("L0", "L1")              # L2 (a container) is documented, never a profile's level
DEFAULT_LEVEL = "L0"
EVALUATION_SIDE = "evaluation-side"     # <experiments>/evaluation-side/<harness>/<run name>/ while the method runs
# What the evaluation side holds while the method runs, moved into the run folder at the seal: the truth folders, and
# config.json (it carries the walk cap, derived from L*) and code/ (its diff can hold local edits of data/truth/).
SIDE_ENTRIES = ("evaluation", "harness", "config.json", "code")
METHOD_WROTE = "method_wrote_"   # a run-folder entry the method made under a side folder's name, kept aside by settle
# The system folders an L1 sandbox holds read only (those that exist; a symbolic link stays one).
SYSTEM_RO = ("/usr", "/bin", "/sbin", "/lib", "/lib32", "/lib64", "/libx32", "/etc", "/opt", "/run/systemd/resolve")
# The GPU's devices an L1 sandbox holds (those that exist): every NVIDIA device of any count, MIG's nvidia-caps, DRI.
GPU_DEVICE_GLOBS = ("/dev/nvidia*", "/dev/dri")
# The signals that stop an L1 method inside its sandbox; any other (SIGKILL) goes to bubblewrap itself.
FORWARDED_SIGNALS = (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)
# The signals the supervisor stops a method with (``supervise.stop_method``: SIGINT, then SIGTERM). A method starts
# with their default disposition, unblocked, whatever the runner inherited (``default_stop_signals``): a runner
# started in the background by a shell without job control (``nohup ... &``, a batch scheduler) has SIGINT ignored,
# a child inherits an ignored signal across exec, and a Python method then never installs its interrupt handler, so
# the watchdog, the wall limit and a failed start gate would not stop it for METHOD_STOP_WAIT_S. SIGHUP is left as
# inherited: nohup ignores it so that the run outlives its terminal.
STOP_SIGNALS = (signal.SIGINT, signal.SIGTERM)
CHILD_WAIT_S = 0.05         # how long a forwarded stop waits for the reaper's child (ConfinedProcess)
PROBE_TIMEOUT_S = 10.0
# Every namespace but the network unshared, a new session (no terminal to inject into), killed with the runner.
NAMESPACE_FLAGS = ("--die-with-parent", "--unshare-all", "--share-net", "--new-session")


class SandboxRefused(ValueError):
    """A sandbox the run cannot have: its code, the problem and the fix in one message."""


@dataclass(frozen=True)
class SandboxProfile:
    """The machine profile's ``sandbox`` block: the level and, for L1, the extra folders the method may read (``ro``)
    and write (``rw``) beyond what every L1 sandbox holds."""
    level: str = DEFAULT_LEVEL
    ro: Tuple[Path, ...] = ()
    rw: Tuple[Path, ...] = ()

    @classmethod
    def of(cls, value: Any, path: Callable[[Any, str], Optional[Path]], where: str = "sandbox") -> "SandboxProfile":
        """The profile's ``sandbox`` value (None: the default, L0), checked; ``path`` reads a profile path (its
        ``$VAR``, ``~`` and relative-path rules). A level that is not L0 or L1, an unknown key or a folder list that is
        not a list raises SandboxRefused."""
        if value is None:
            return cls()
        if not isinstance(value, Mapping):
            raise SandboxRefused(f"SANDBOX_PROFILE: {where} must be an object {{level, ro, rw}}, not {value!r}")
        unknown = set(value) - {"level", "ro", "rw"}
        if unknown:
            raise SandboxRefused(f"SANDBOX_PROFILE: {where} has unknown keys {sorted(unknown)}; it takes level, ro "
                                 "and rw")
        level = value.get("level", DEFAULT_LEVEL)
        if level == "L2":
            raise SandboxRefused("SANDBOX_LEVEL: L2 is a container and is not set in a profile: run the runner inside "
                                 "the container (docs/architecture/sandbox.md) with level L0 or L1")
        if level not in LEVELS:
            raise SandboxRefused(f"SANDBOX_LEVEL: {where}.level {level!r} is not one of {list(LEVELS)}")
        folders = {}
        for key in ("ro", "rw"):
            given = value.get(key) or []
            if not isinstance(given, list) or not all(isinstance(p, str) and p for p in given):
                raise SandboxRefused(f"SANDBOX_PROFILE: {where}.{key} must be a list of folders or files")
            folders[key] = tuple(path(p, f"{where}.{key}") for p in given)
        if level == "L0" and (folders["ro"] or folders["rw"]):
            raise SandboxRefused(f"SANDBOX_PROFILE: {where} names ro or rw folders at L0, which mounts nothing; set "
                                 "level L1 or leave them out")
        return cls(level=level, ro=folders["ro"], rw=folders["rw"])


@functools.lru_cache(maxsize=None)
def probe(bwrap: Optional[str] = None) -> Dict[str, Any]:
    """Whether this machine can give L1, asked once per process: bubblewrap on PATH (or ``bwrap``) and one sandboxed
    ``true`` with the namespace flags a run uses (``NAMESPACE_FLAGS``). {"available", "bwrap", "version",
    "problem"}; the doctor reports it."""
    exe = bwrap or shutil.which("bwrap")
    if exe is None:
        return {"available": False, "bwrap": None, "version": None,
                "problem": "bubblewrap (bwrap) is not installed; ask the server's administrator for the bubblewrap "
                           "package, or run at L0"}
    try:
        version = subprocess.run([exe, "--version"], capture_output=True, text=True,
                                 timeout=PROBE_TIMEOUT_S).stdout.strip().split()[-1:]
        done = subprocess.run([exe, *NAMESPACE_FLAGS, "--ro-bind", "/", "/", "--", "/bin/true"],
                              capture_output=True, text=True, timeout=PROBE_TIMEOUT_S)
    except (OSError, subprocess.SubprocessError) as exc:
        return {"available": False, "bwrap": exe, "version": None, "problem": f"bwrap did not run ({exc})"}
    if done.returncode != 0:
        why = (done.stderr.strip().splitlines() or [f"exit status {done.returncode}"])[-1]
        return {"available": False, "bwrap": exe, "version": version[0] if version else None,
                "problem": f"bwrap cannot make an unprivileged user namespace here ({why}); on Ubuntu 24.04 the "
                           "kernel.apparmor_restrict_unprivileged_userns setting or an AppArmor profile for bwrap "
                           "allows it (an administrator's change), or run at L0"}
    return {"available": True, "bwrap": exe, "version": version[0] if version else None, "problem": None}


def check_available(profile: SandboxProfile) -> Optional[dict]:
    """The probe for an L1 profile (None at L0); SandboxRefused (``SANDBOX_UNAVAILABLE``) when this machine cannot
    give L1. Called before the run folder exists."""
    if profile.level != "L1":
        return None
    found = probe()
    if not found["available"]:
        raise SandboxRefused(f"SANDBOX_UNAVAILABLE: the machine profile asks for sandbox level L1, but "
                             f"{found['problem']}")
    return found


def evaluation_side(experiments: Path, design: str, run_name: str) -> Path:
    """The run's evaluation-side folder while the method runs (made here, owner-only): outside the run folder, never
    the method's working folder and never on its paths."""
    side = Path(experiments) / EVALUATION_SIDE / design / run_name
    side.mkdir(parents=True, exist_ok=False)
    os.chmod(side, 0o700)
    return side


def _relocated(value: Any, old: str, new: str) -> Any:
    if isinstance(value, str):
        return new + value[len(old):] if value == old or value.startswith(old + os.sep) else value
    if isinstance(value, list):
        return [_relocated(v, old, new) for v in value]
    if isinstance(value, tuple):
        return tuple(_relocated(v, old, new) for v in value)
    if isinstance(value, dict):
        return {k: _relocated(v, old, new) for k, v in value.items()}
    return value


def settle(side: Optional[Path], trial: Path, report: dict) -> Optional[str]:
    """After the method has exited: the evaluation side's folders moved into the run folder (``shutil.move``: a
    rename on one file system, a copy across two), every path of ``report`` under ``side`` rewritten to the run
    folder's, and the side folder removed (with its harness folder when that is left empty). A run that never made its
    side (``side`` None) has nothing to move.

    The method (at L0) or another tool may have made a run-folder entry under a side folder's name while it ran: that
    entry is moved aside to ``method_wrote_<name>`` (never merged with, nor replaced by, the evaluation side), and the
    problem is returned (``SANDBOX_RUN_FOLDER``) for the caller to fail the run with; None when there was none."""
    if side is None or not side.is_dir():
        return None
    found = []
    for name in SIDE_ENTRIES:
        if not (side / name).exists():
            continue
        target = trial / name
        if target.exists() or target.is_symlink():
            aside = trial / f"{METHOD_WROTE}{name}"
            n = 1
            while aside.exists() or aside.is_symlink():
                n += 1
                aside = trial / f"{METHOD_WROTE}{name}.{n}"
            os.replace(target, aside)               # within the run folder: one file system
            found.append(f"{name}{'/' if (side / name).is_dir() else ''} (kept as {aside.name})")
        shutil.move(str(side / name), str(target))
    report.update(_relocated(report, str(side), str(trial)))
    shutil.rmtree(side)
    try:
        side.parent.rmdir()
    except OSError:
        pass
    if not found:
        return None
    return (f"SANDBOX_RUN_FOLDER: while the method ran, something made {', '.join(found)} in the run folder, where "
            "the evaluation side goes after the method exits; the evaluation side was moved in and the made entry kept "
            "aside; the run is failed, since its method wrote outside method/: fix the method (or the tool) so it "
            "writes only under its working folder")


@dataclass(frozen=True)
class Mounts:
    """What an L1 sandbox holds beyond the system folders: read-only paths, writable paths, sockets, and the symbolic
    links it recreates (``links``: (link, its target as written), the links on the way to the method's Python that the
    sandbox does not show already; ``python_view``)."""
    ro: Tuple[str, ...] = ()
    rw: Tuple[str, ...] = ()
    sockets: Tuple[str, ...] = ()
    links: Tuple[Tuple[str, str], ...] = ()

    def as_dict(self) -> dict:
        """The record's ``mounts``; ``links`` only when the sandbox recreates one (a record without it: none)."""
        out: Dict[str, Any] = {"ro": list(self.ro), "rw": list(self.rw), "sockets": list(self.sockets)}
        if self.links:
            out["links"] = [list(link) for link in self.links]
        return out


MAX_LINK_HOPS = 40      # the kernel's own bound on the links one path lookup follows (ELOOP)


MAX_VIEW_ROUNDS = 8     # rounds of run_mounts' fixpoint (two settle it on every layout met so far)


def link_chain(path: str, *, shown: Sequence[str] = (), mounted: Sequence[str] = (),
               private: Optional[str] = None) -> Tuple[List[Tuple[str, str]], str]:
    """The way from ``path`` to the file it names as an L1 sandbox looks it up, component by component, at the paths
    the sandbox sees (not the host's real ones): a link in any component (a directory link) and at the end (a file
    link), at any depth, relative targets read from the link's own folder. Gives the links the sandbox must recreate,
    in the order met, each once, as (link, its target as written), and the path the lookup ends at.

    A link the sandbox shows already is followed and not given: one in or at a ``shown`` folder (the system folders,
    whose own links bubblewrap makes) or strictly inside a ``mounted`` path. A link at a mounted path or at a folder
    that holds one, or holds a ``shown`` folder or the ``private`` $HOME, is not followed: bubblewrap makes that path a
    directory, so the lookup goes on through it by name, as the sandbox's will, and the folders below it are mounted
    at those names. Going back (``..``) out of such a link lands at the link's own parent in the sandbox and at its
    target's parent on the host; where those two differ it is refused (SandboxRefused, SANDBOX_PYTHON); so are more
    than ``MAX_LINK_HOPS`` links (a loop). With nothing shown or mounted every link is given and the end is
    ``os.path.realpath``'s."""
    links: List[Tuple[str, str]] = []
    as_folder = set()
    holders = (*mounted, *shown, *([private] if private else []))
    pending = list(Path(os.path.abspath(path)).parts[1:])
    current, hops = "/", 0
    while pending:
        part = pending.pop(0)
        if part in ("", "."):
            continue
        if part == "..":
            if current in as_folder and \
                    os.path.realpath(os.path.dirname(current)) != os.path.dirname(os.path.realpath(current)):
                raise SandboxRefused(f"SANDBOX_PYTHON: {path} goes back (..) out of {current}, a symbolic link the L1 "
                                     "sandbox shows as a folder (it holds a mount or the private $HOME), so the "
                                     "interpreter would be looked up elsewhere inside than outside; point the run at "
                                     "an interpreter whose links do not leave a linked folder by '..'")
            current = os.path.dirname(current)
            continue
        here = os.path.join(current, part)
        if not os.path.islink(here):
            current = here
            continue
        shows = any(_within(here, s) for s in shown) or any(here != m and _within(here, m) for m in mounted)
        if not shows and any(_within(h, here) for h in holders):
            as_folder.add(here)
            current = here
            continue
        hops += 1
        if hops > MAX_LINK_HOPS:          # counted per hop, not per distinct link: a loop repeats its links
            raise SandboxRefused(f"SANDBOX_PYTHON: {path} goes through more than {MAX_LINK_HOPS} symbolic links (a "
                                 "loop); point the run at an interpreter whose links end")
        target = os.readlink(here)
        if not shows and (here, target) not in links:
            links.append((here, target))
        if os.path.isabs(target):
            current = "/"
        pending = [p for p in Path(target).parts if p != "/"] + pending
    return links, current


PYTHON_FIX = ("point the run at a virtual environment or a Python installation of its own folder (a Python that needs "
              "more than its venv, its interpreter file and its installation's lib/, lib64/ and ssl/ gets it from the "
              "machine profile's sandbox ro list)")
# CPython's prefix landmark (getpath: STDLIB_LANDMARKS on POSIX): an installation's folder holds lib/python3.<n>/os.py.
LANDMARK = ("lib", "python3.*", "os.py")
# The parts of an installation an L1 sandbox mounts (those that exist), beside its interpreter's file (not its folder):
# the standard library, extension modules and shared libraries (lib/, lib64/) and conda's certificates (ssl/). Never
# the installation's folder itself, nor share/, include/, etc/: a prefix such as ~/.local holds other tools' data.
INSTALLATION_PARTS = ("lib", "lib64", "ssl")


def _venv_cfg(env_folder: str) -> Dict[str, str]:
    """A venv's pyvenv.cfg as {key: value} (keys lower case, as CPython reads them); {} when it has none."""
    try:
        text = Path(env_folder, "pyvenv.cfg").read_text()
    except (OSError, UnicodeDecodeError):
        return {}
    out: Dict[str, str] = {}
    for line in text.splitlines():
        key, sep, value = line.partition("=")
        if sep and key.strip() and value.strip():
            out.setdefault(key.strip().lower(), value.strip())
    return out


def _installation(file: str) -> Optional[str]:
    """The Python installation a file is in, found the way CPython finds its prefix: the first folder at or above the
    file's folder that holds ``lib/python3.<n>/os.py`` (``LANDMARK``). The root folder is never one: the search stops
    below it (on Ubuntu ``/lib`` links to ``/usr/lib``, so ``/`` would hold the system's landmark). None: none found."""
    folder = os.path.dirname(file)
    while folder != os.path.dirname(folder):
        if any(os.path.isfile(p) for p in glob.glob(os.path.join(glob.escape(folder), *LANDMARK))):
            return folder
        folder = os.path.dirname(folder)
    return None


def _installation_parts(file: str, shown: Sequence[str] = (), named: Sequence[str] = ()) -> List[str]:
    """What an L1 sandbox mounts of the installation ``file`` (an interpreter's file) is in: the file itself (never its
    folder, which may be the installation's root) and the installation's ``INSTALLATION_PARTS`` that exist; [] when
    the file is in no installation. A part is mounted where it leads, so a part whose real path is outside the
    installation's is taken only when it leads into a ``shown`` (system) folder or a ``named`` one (the profile's own
    ``ro``); any other is refused (SandboxRefused, SANDBOX_PYTHON): ``ssl -> ~/.ssh`` would show the keys."""
    prefix = _installation(file)
    if prefix is None:
        return []
    parts = [p for p in (os.path.join(prefix, n) for n in INSTALLATION_PARTS) if os.path.isdir(p)]
    for part in parts:
        real = os.path.realpath(part)
        if not _within(real, os.path.realpath(prefix)) and \
                not any(_within(real, os.path.realpath(f)) for f in (*shown, *named)):
            raise SandboxRefused(f"SANDBOX_PYTHON: the installation part {part} of the method's Python {file} is a "
                                 f"link to {real}, outside its installation {prefix} and outside the system folders; "
                                 f"name {real} in the machine profile's sandbox ro list if the interpreter needs it, "
                                 f"or {PYTHON_FIX}")
    return [file, *parts]


def _interpreter(python: str) -> Path:
    """The interpreter's absolute path (a bare name looked up on PATH), repeated slashes collapsed; SandboxRefused
    (SANDBOX_PYTHON) for a path that is not absolute after that lookup, names nothing, or has a ``.`` or ``..``
    component (refused, not normalized: a lexical ``..`` after a link would name another file than the lookup)."""
    found = python if os.path.isabs(python) else shutil.which(python)
    if not found or not os.path.isabs(found):
        raise SandboxRefused(f"SANDBOX_PYTHON: the method's Python {python!r} is not an absolute path, and no "
                             "interpreter of that name is on PATH, so the L1 sandbox cannot place it; name it by its "
                             f"absolute path: {PYTHON_FIX}")
    if found.endswith("/"):
        raise SandboxRefused(f"SANDBOX_PYTHON: the method's Python {python} ends in '/', so it names a folder, not an "
                             f"interpreter; name its file without the trailing '/': {PYTHON_FIX}")
    found = "/" + "/".join(p for p in found.split("/") if p)
    if any(p in (".", "..") for p in found.split("/")):
        raise SandboxRefused(f"SANDBOX_PYTHON: the method's Python {python} has a '.' or '..' component, which the L1 "
                             f"sandbox does not resolve; name it by a path without them: {PYTHON_FIX}")
    if not os.path.lexists(found):
        raise SandboxRefused(f"SANDBOX_PYTHON: the method's Python {found} does not exist; {PYTHON_FIX}")
    return Path(found)


def _venv(exe: Path) -> Optional[str]:
    """The interpreter's virtual environment: ``V`` when ``exe`` is ``V/bin/<name>`` and ``V`` holds pyvenv.cfg, as
    the path is given (not where its links lead); None otherwise."""
    return str(exe.parent.parent) if exe.parent.name == "bin" and (exe.parent.parent / "pyvenv.cfg").is_file() \
        else None


def python_view(python: str, *, shown: Sequence[str] = (), mounted: Sequence[str] = (),
                private: Optional[str] = None, named: Sequence[str] = ()) -> Tuple[List[Tuple[str, str]], List[str]]:
    """What a Python interpreter needs in an L1 sandbox that shows ``shown``, mounts ``mounted`` and has the private
    ``private`` $HOME (``link_chain``'s terms): the links to recreate, each once, and the folders to mount. A folder
    is chosen by what it is, never by its position:

    - its **virtual environment**: the folder ``V`` when the given path is ``V/bin/<name>`` and ``V`` holds
      ``pyvenv.cfg``, mounted whole (it is the environment the run was pointed at); an interpreter that is not in a
      venv adds none;
    - **parts of a Python installation** (``_installation_parts``): an interpreter's file itself (never its folder) and
      the installation's ``lib/``, ``lib64/`` and ``ssl/``, never the installation's folder itself; a part that is a
      link out of the installation only into a system folder or the profile's ``ro`` (``named``). The installation is
      the first folder at or above the file holding CPython's landmark ``lib/python3.<n>/os.py``. The files are the one
      the interpreter's own lookup ends at, unless that lies inside its venv (a ``--copies`` venv's binary: its base
      comes from ``home``, and a search up from inside the venv would reach the venv's ancestors), and, for a venv, the
      first of these names under its pyvenv.cfg ``home`` that is a file, looked up through its links: the interpreter's
      own name, ``python``, ``python3``, ``python<version>`` of the cfg's ``version_info`` or ``version``. That order
      was matched on the interpreters of this machine (uv's CPython 3.10.21 and 3.11.16, Ubuntu's 3.10.12), not checked
      against CPython's source. A ``home`` that is not absolute (never resolved against the runner's working folder), or
      holds none of them, adds nothing; ``home``'s parent is never mounted.

    A path a ``shown`` folder already shows (the system Python's ``/usr/bin/python3.10``, ``/usr/lib``) is not given
    again. uv's venv, for one: ``bin/python`` links to ``.../uv/python/cpython-3.11-<platform>/bin/python3.11``, that
    folder is itself a link to ``cpython-3.11.<patch>-<platform>``, and the mounts are the venv and that
    installation's ``bin/python3.11`` and ``lib/``.

    SandboxRefused (SANDBOX_PYTHON), by reason: a path not absolute after the PATH lookup, naming nothing or holding
    a ``.`` or ``..`` component or ending in ``/`` (``_interpreter``), an installation part linked out of it
    (``_installation_parts``), a lookup that ends at no file (a dangling link), an interpreter
    with neither a venv nor an installation (a shell shim, a bare binary copied somewhere). What a folder must not
    hold is ``run_mounts``' check."""
    exe = _interpreter(python)
    links, end = link_chain(str(exe), shown=shown, mounted=mounted, private=private)
    if not os.path.isfile(end):
        raise SandboxRefused(f"SANDBOX_PYTHON: the method's Python {exe} leads to {end}, which is no file (a dangling "
                             f"link); {PYTHON_FIX}")
    venv = _venv(exe)
    parts = [] if venv and _within(end, venv) else _installation_parts(end, shown, named)
    cfg = _venv_cfg(venv) if venv else {}
    home = cfg.get("home", "")
    if os.path.isabs(home):
        version = ".".join((cfg.get("version_info") or cfg.get("version") or "").split(".")[:2])
        for name in dict.fromkeys([exe.name, "python", "python3", *([f"python{version}"] if version else [])]):
            more, base_end = link_chain(os.path.join(home, name), shown=shown, mounted=mounted, private=private)
            if not os.path.isfile(base_end):
                continue
            found = _installation_parts(base_end, shown, named)
            if found:
                links += [link for link in more if link not in links]
                parts += found
            break
    if venv is None and not parts:
        raise SandboxRefused(f"SANDBOX_PYTHON: the method's Python {exe} (its file {end}) is in no virtual "
                             "environment (no pyvenv.cfg beside its bin/) and no Python installation (no folder at or "
                             "above it holds lib/python3.<n>/os.py): a shell shim or a copied binary, which the L1 "
                             f"sandbox cannot place; {PYTHON_FIX}")
    held = [s for s in shown if os.path.isdir(s) and not os.path.islink(s)]
    folders = [f for f in dict.fromkeys([venv, *parts]) if f and not any(_within(f, s) for s in held)]
    return links, folders


def python_links(python: str) -> List[Tuple[str, str]]:
    """Every symbolic link a Python interpreter is reached through on the host (``python_view`` with nothing shown)."""
    return python_view(python)[0]


def python_folders(python: str) -> List[str]:
    """The folders a Python interpreter needs at their host paths (``python_view`` with nothing shown): its venv and
    the installations its file and its venv's ``home`` lead to."""
    return python_view(python)[1]


def python_bound_problem(folders: Sequence[str], python: str, bounds: Sequence[Tuple[str, str]]) -> Optional[str]:
    """SANDBOX_PYTHON, naming the folder and what it holds, when a Python folder is ``/`` or is or holds one of
    ``bounds`` ((path, what it is)). Compared at the real paths, so a link on either side does not hide a holding of
    the files, and as written, the paths bubblewrap mounts at: a folder mounted above a bound's mount point covers it
    (a venv ``V`` bound over a private ``$HOME`` written as ``V/u``, where ``V/u`` links elsewhere, hides that
    private $HOME behind the link although the real paths hold nothing of each other). None when every folder is
    bounded."""
    for folder in folders:
        real = os.path.realpath(folder)
        if real == "/" or folder == "/":
            return (f"SANDBOX_PYTHON: the method's Python {python} needs the folder {folder} mounted, which is the "
                    f"root folder and shows the whole machine in the L1 sandbox; {PYTHON_FIX}")
        for path, what in bounds:
            if _within(path, folder) or _within(os.path.realpath(path), real):
                return (f"SANDBOX_PYTHON: the method's Python {python} needs the folder {folder} mounted, and it "
                        f"holds {what} ({path}), which the L1 sandbox exists to keep from the method; {PYTHON_FIX}")
    return None


def _within(path: str, folder: str) -> bool:
    folder = folder.rstrip("/") or "/"
    return path == folder or path.startswith(folder if folder.endswith("/") else folder + "/")


def model_folders(semantics: Mapping) -> List[Path]:
    """The folders an L1 method reads its perception models from, and no others of the model cache: each role's
    ``model_dir`` (the built inputs' ``models/<role>/``) and the folder of every file its links resolve to (one hub
    model's blobs, a file-store entry). A semantics without model folders gives none."""
    out: List[Path] = []
    for role in semantics.values() if isinstance(semantics, Mapping) else ():
        folder = role.get("model_dir") if isinstance(role, Mapping) else None
        if not folder or not Path(folder).is_dir():
            continue
        out.append(Path(folder))
        for entry in sorted(Path(folder).rglob("*")):
            if entry.is_symlink():
                out.append(Path(os.path.realpath(entry)).parent)
    return list(dict.fromkeys(out))


def _user_homes() -> List[str]:
    """The user's own home as the password database names it and as ``~`` expands (they differ when HOME is set
    elsewhere or unset): bounds whatever the method's HOME is."""
    out = []
    try:
        out.append(pwd.getpwuid(os.getuid()).pw_dir)
    except KeyError:                    # a uid with no entry (a container): ~ still names one
        pass
    out.append(os.path.expanduser("~"))
    return list(dict.fromkeys(out))


def run_mounts(profile: SandboxProfile, *, inputs: Path, method: Path, env: Mapping[str, str], python: str,
               sockets: Sequence[str], extra_ro: Sequence[Path] = (), keep_out: Sequence[Path] = ()) -> Mounts:
    """An L1 run's mounts: ``inputs/`` and the harness code (the method's PYTHONPATH), its Python and ``extra_ro``
    (its perception models' folders, ``model_folders``) read only, ``method/`` writable, the sockets, the
    profile's own ``ro`` and ``rw``, and the links its Python is reached through that the sandbox does not show
    already (recreated, read only by nature). Its Python's folders and links are looked up as the sandbox will look
    them up (``python_view`` against the system folders, these mounts and the private $HOME), and again with the
    folders that gives mounted, until they settle (at most ``MAX_VIEW_ROUNDS`` rounds, else SandboxRefused). Folders
    and files that do not exist are left out (bwrap would refuse them); the sockets are not: the oracle relay's socket
    is named here and made later, by the relay that starts before bwrap does (``supervise_stage``), and leaving it
    out would hide it behind the sandbox's private /tmp.

    The bounds: a Python mount (``python_view``: the venv, the interpreter file, each installation part) that is ``/``,
    or is or holds the private $HOME, the user's own home (``_user_homes``: the password database's and ``~``'s, so a
    run without HOME is bounded too), ``inputs`` or ``method``, a profile ``rw`` path, a socket's folder, the repository
    root (``paths.REPO``) or a ``keep_out`` path (what the caller's run must not show: its evaluation side, the
    experiments folder, the area and scene stores, ...; ``spawn.kept_out``; a relative one is made absolute against the
    runner's working folder), is refused (SandboxRefused, SANDBOX_PYTHON, ``python_bound_problem``). A HOME that is
    ``/`` or not absolute is refused before any lookup (SANDBOX_HOME): bubblewrap would put a private, empty folder
    there. A venv inside the checkout or inside $HOME holds none of them (``<repo>/.venv-method`` is the default). A
    refusal names the first problem met, in the first round that meets one: not necessarily the only one, and not always
    the one the settled mounts would have.

    What the Python mounts do not cover: a venv folder is mounted with everything it holds; an installation part that is
    a link out of the installation into a system folder or a path the profile's ``ro`` names is mounted where it leads
    (any other such link is refused); the profile's own ``ro``, the PYTHONPATH folders and the model folders
    (``extra_ro``) are not bounded; a store or checkout under a system folder (``/opt``, ``/usr``) is shown by the
    system mounts whatever this says. The bounds read the host's files as they are when the run starts: they do not
    defend against a same-user process outside the sandbox that plants a fake installation (the landmark) or rewrites a
    ``pyvenv.cfg``; the method inside L1 cannot, its Python being read only."""
    from .paths import REPO
    home = env.get("HOME") or None
    if home is not None and (not os.path.isabs(home) or os.path.realpath(home) == "/"):
        raise SandboxRefused(f"SANDBOX_HOME: the method's HOME {home!r} is not an absolute folder below /, and the L1 "
                             "sandbox puts a private, empty folder at HOME; run the runner with HOME set to the "
                             "user's home")
    code = [p for p in env.get("PYTHONPATH", "").split(os.pathsep) if p]
    keep = lambda paths: tuple(dict.fromkeys(p for p in paths if os.path.exists(p)))   # noqa: E731
    rw = keep([str(method), *map(str, profile.rw)])
    sockets_held = tuple(dict.fromkeys(map(str, sockets)))
    bounds = [*([(home, "the private $HOME")] if home else []),
              *((h, "the user's home") for h in _user_homes() if os.path.isabs(h) and h != "/"),
              (str(inputs), "the run's inputs folder"), (str(method), "the run's method folder"),
              *((str(p), "a profile rw path") for p in profile.rw),
              *((os.path.dirname(s), "a socket's folder") for s in sockets_held),
              (str(REPO), "the repository root"), *((os.path.abspath(p), "a path the run keeps out") for p in keep_out)]
    venv = _venv(_interpreter(python))
    folders: List[str] = [venv] if venv else []      # known before any lookup: a link holding it is a folder at once
    for _ in range(MAX_VIEW_ROUNDS):
        ro = keep([str(inputs), *code, *folders, *map(str, extra_ro), *map(str, profile.ro)])
        links, seen = python_view(python, shown=system_folders(), mounted=(*ro, *rw, *sockets_held),
                                  private=home, named=tuple(map(str, profile.ro)))
        if seen == folders:
            problem = python_bound_problem(seen, python, bounds)
            if problem:
                raise SandboxRefused(problem)
            return Mounts(ro=ro, rw=rw, sockets=sockets_held, links=tuple(dict.fromkeys(links)))
        folders = seen
    raise SandboxRefused(f"SANDBOX_PYTHON: the folders {python} needs in the L1 sandbox did not settle in "
                         f"{MAX_VIEW_ROUNDS} rounds (last: {', '.join(folders)}); point the run at an interpreter "
                         "reached through fewer linked folders")


def gpu_devices() -> List[str]:
    """The GPU device nodes of this machine (``GPU_DEVICE_GLOBS``): every ``/dev/nvidia*`` (any GPU count,
    ``nvidiactl``, ``nvidia-uvm``, MIG's ``nvidia-caps``) and ``/dev/dri``."""
    return sorted({p for pattern in GPU_DEVICE_GLOBS for p in glob.glob(pattern)})


def system_folders(resolv_conf: str = "/etc/resolv.conf") -> List[str]:
    """``SYSTEM_RO`` and, when ``/etc/resolv.conf`` is a link to a folder outside them (systemd-resolved, resolvconf,
    NetworkManager), that folder, so the method's name lookups work as the runner's do."""
    folders = list(SYSTEM_RO)
    real = os.path.realpath(resolv_conf)
    if os.path.islink(resolv_conf) and os.path.exists(real):
        held = [f for f in folders if os.path.exists(f)]
        if not any(real == f or real.startswith(f.rstrip("/") + "/") for f in held):
            folders.append(os.path.dirname(real))
    return list(dict.fromkeys(folders))


def bwrap_argv(bwrap: str, mounts: Mounts, *, cwd: Path, home: Optional[str]) -> List[str]:
    """The bubblewrap command that runs a command inside the L1 sandbox: ``NAMESPACE_FLAGS``; the system folders
    (``system_folders``) read only; a private /tmp,
    /dev (with the GPU's devices when present), /proc and ``$HOME``; then the run's mounts and its recreated links
    (``Mounts.links``), parents before children."""
    argv = [bwrap, *NAMESPACE_FLAGS]
    for path in system_folders():
        if os.path.islink(path):
            argv += ["--symlink", os.readlink(path), path]
        elif os.path.exists(path):
            argv += ["--ro-bind", path, path]
    argv += ["--proc", "/proc", "--dev", "/dev", "--tmpfs", "/tmp"]
    argv += [x for dev in gpu_devices() for x in ("--dev-bind", dev, dev)]
    if home:
        argv += ["--tmpfs", home]
    binds = [(flag, p, p) for flag, ps in (("--ro-bind", mounts.ro), ("--bind", mounts.rw + mounts.sockets))
             for p in ps]
    binds += [("--symlink", target, link) for link, target in mounts.links]
    for flag, source, path in sorted(binds, key=lambda b: (len(Path(b[2]).parts), b[2])):
        argv += [flag, source, path]
    return argv + ["--chdir", str(cwd), "--"]


@dataclass(frozen=True)
class Confinement:
    """One run's sandbox: its level, the probe that admitted it (L1), its mounts (L1) and the tree hash of the staged
    eval client on the method's PYTHONPATH (``mapnav_eval.layers.cached_client``: its folder's name)."""
    level: str
    probe: Optional[dict] = None
    mounts: Optional[Mounts] = None
    eval_client_sha256: Optional[str] = None

    def record(self) -> dict:
        """report.json's ``sandbox``: the level, what admitted it and what the method could reach."""
        out: Dict[str, Any] = {"schema": SCHEMA, "level": self.level,
                               "truth_on_disk": "evaluation side outside the run folder until the method exits",
                               "tokens": "inherited pipe", "method_cwd": "method/",
                               "eval_client_sha256": self.eval_client_sha256}
        if self.level == "L1":
            out.update(tool={"bwrap": self.probe["bwrap"], "version": self.probe["version"]}, network="shared",
                       mounts=self.mounts.as_dict())
        return out

    def wrap(self, launch):
        """The method's launch (``spawn.MethodLaunch``) inside this sandbox: unchanged at L0; at L1 its argv behind
        the bubblewrap command, started as a ``ConfinedProcess`` (``confined``)."""
        if self.level != "L1":
            return launch
        home = dict(launch.env).get("HOME")
        return replace(launch, argv=tuple(bwrap_argv(self.probe["bwrap"], self.mounts, cwd=launch.cwd, home=home))
                       + launch.argv, confined=True)


def _parent_of(pid: int) -> Optional[int]:
    try:
        with open(f"/proc/{pid}/stat") as handle:
            return int(handle.read().rpartition(")")[2].split()[1])
    except (OSError, ValueError, IndexError):
        return None


def children_of(pid: int) -> List[int]:
    """The host pids whose parent is ``pid`` (read from /proc)."""
    out = []
    for entry in os.listdir("/proc"):
        if entry.isdigit() and _parent_of(int(entry)) == pid:
            out.append(int(entry))
    return sorted(out)


class ConfinedProcess(subprocess.Popen):
    """bubblewrap's process for an L1 method. bubblewrap forwards no signal and, in its own pid namespace, runs a
    reaper as the sandbox's pid 1 (``init_pid``, from its ``--info-fd`` record) whose one child is the method. So
    ``FORWARDED_SIGNALS`` (the supervisor's SIGINT, then SIGTERM) go to that child, as they reach an L0 method; SIGKILL
    goes to bubblewrap, whose ``--die-with-parent`` kills the sandbox with it. A stop sent before the reaper has its
    child (the first milliseconds) waits up to ``CHILD_WAIT_S`` for it; when the method still cannot be found (it never
    started, or is gone) the signal goes to bubblewrap."""
    init_pid: Optional[int] = None

    def method_pid(self) -> Optional[int]:
        if self.init_pid is None or self.poll() is not None:
            return None
        found = children_of(self.init_pid)
        return found[0] if found else None

    def send_signal(self, sig):
        target = self.method_pid() if sig in FORWARDED_SIGNALS else None
        deadline = time.monotonic() + CHILD_WAIT_S
        while target is None and sig in FORWARDED_SIGNALS and self.init_pid is not None and self.poll() is None \
                and time.monotonic() < deadline:
            time.sleep(0.005)
            target = self.method_pid()
        if target is None:
            return super().send_signal(sig)
        try:
            os.kill(target, sig)
        except ProcessLookupError:              # it ended between the look and the signal
            pass


def default_stop_signals() -> None:
    """preexec of the method's process (L0, and bubblewrap's at L1, whose sandbox inherits it): ``STOP_SIGNALS`` back
    to their default disposition and unblocked. A Python method then installs its own interrupt handler, and any
    method can be stopped by the supervisor's signal, wherever the runner was started."""
    for sig in STOP_SIGNALS:
        signal.signal(sig, signal.SIG_DFL)
    signal.pthread_sigmask(signal.SIG_UNBLOCK, STOP_SIGNALS)


def start_confined(launch, stream) -> ConfinedProcess:
    """Start an L1 launch (its argv bubblewrap's, ``Confinement.wrap``) with ``--info-fd`` on an inherited pipe, and
    read bubblewrap's record of the sandbox's pid 1 from it (``ConfinedProcess.init_pid``; None when bubblewrap ended
    before writing it)."""
    read, write = os.pipe()
    try:
        proc = ConfinedProcess([launch.argv[0], "--info-fd", str(write), *launch.argv[1:]], env=dict(launch.env),
                               stdout=stream, stderr=subprocess.STDOUT, cwd=launch.cwd, pass_fds=(write,),
                               preexec_fn=default_stop_signals)
    except BaseException:
        os.close(read)
        raise
    finally:
        os.close(write)
    raw = b""
    try:
        while True:             # bubblewrap writes one JSON object, then closes its end (or exits)
            chunk = os.read(read, 4096)
            if not chunk:
                break
            raw += chunk
            try:
                proc.init_pid = int(json.loads(raw)["child-pid"])
                break
            except (ValueError, KeyError, TypeError):
                continue
    finally:
        os.close(read)
    return proc


def confine(profile: SandboxProfile, launch, *, inputs: Path, method: Path, python: str, sockets: Sequence[str],
            extra_ro: Sequence[Path] = (), eval_client: Optional[Path] = None,
            keep_out: Sequence[Path] = ()) -> Confinement:
    """The run's Confinement for its launch: the profile's level, its probe (SandboxRefused when L1 is not there), at
    L1 its mounts (``run_mounts``: SandboxRefused, SANDBOX_PYTHON, before bubblewrap starts, for an interpreter the
    sandbox cannot place or whose folders would hold ``keep_out``, the run's private $HOME, its folders, sockets or
    the checkout), and the staged eval client's tree hash (``eval_client``: the folder ``layers.cached_client``
    checked, named by that hash)."""
    found = check_available(profile)
    client = None if eval_client is None else Path(eval_client).name
    if profile.level != "L1":
        return Confinement(level=profile.level, eval_client_sha256=client)
    mounts = run_mounts(profile, inputs=inputs, method=method, env=dict(launch.env), python=python, sockets=sockets,
                        extra_ro=extra_ro, keep_out=keep_out)
    return Confinement(level="L1", probe=found, mounts=mounts, eval_client_sha256=client)


def outside_tool_problem(level: str, split: str, outside: Sequence[str]) -> Optional[str]:
    """SANDBOX_OUTSIDE_TOOL: a run on a test (sealed) area whose options attach an outside MCP server (``outside``:
    what attaches them, in words) needs level L1 at least, since such a server runs code nobody reviewed as this
    user. None when the run may go."""
    if split != "test" or not outside or LEVELS.index(level) >= LEVELS.index("L1"):
        return None
    return (f"SANDBOX_OUTSIDE_TOOL: the run attaches an outside MCP server ({', '.join(outside)}) on a test area, "
            f"whose truth must stay out of reach of code nobody reviewed, and this machine's sandbox is {level}; set "
            "the machine profile's sandbox level to L1 (bubblewrap) or run a cell without outside tools")


__all__ = ["ConfinedProcess", "Confinement", "DEFAULT_LEVEL", "EVALUATION_SIDE", "LEVELS", "Mounts", "SCHEMA",
           "STOP_SIGNALS", "SandboxProfile", "SandboxRefused", "bwrap_argv", "check_available", "confine",
           "default_stop_signals", "evaluation_side",
           "gpu_devices", "link_chain", "model_folders", "outside_tool_problem", "probe", "python_bound_problem",
           "python_folders", "python_links", "python_view", "run_mounts", "settle", "start_confined",
           "system_folders"]
