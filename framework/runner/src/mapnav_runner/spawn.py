"""The spawn stage: the method's inputs folder, its command, its environment and its start.

``spawn(ep)`` writes the episode's ``inputs/`` folder (map.png, the raw map; adapter.json with the server's socket and
the body's geometry and capability: the only files the method is given), resolves the harness's command and records
it, and leaves ``ep.launch``: a ``MethodLaunch``, everything ``Popen`` gets, its working folder ``method/``. The
supervise stage starts it (``MethodLaunch.start``). The run's sandbox (``sandbox.confine``, the machine profile's level)
wraps the launch, not the stage: at L1 it puts the argv behind bubblewrap and changes nothing else; report.json's
``sandbox`` records it. Of mapnav_eval the method's PYTHONPATH (and so an L1 sandbox's mounts) holds only the staged
eval client (``ready["eval_client"]``, ``episode.eval_client``: fw-5), never the evaluator.

Nothing here imports ``episode`` (which re-exports these names).
"""
from __future__ import annotations

from dataclasses import dataclass
import json
import os
from pathlib import Path
import shutil
import subprocess
from typing import TYPE_CHECKING, Dict, Mapping, Optional, Sequence, Tuple

from mapnav_eval.jsonl import jsonl_lines
from mapnav_eval.provenance import file_sha256

from . import designs, inputs as inputs_mod, oracle_rows, robots, sandbox

if TYPE_CHECKING:
    from .pipeline import Episode

# All the method's process takes from the runner's environment: the user's shell basics (the CLI gateways pass these
# on to the Claude and Codex CLIs), the network's proxy and certificate settings, and the GPU settings for the
# adapter's perception models. No machine path (MAPNAV_*), no API key, no token.
METHOD_ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "SHELL", "TMPDIR", "LANG", "LC_ALL", "LC_CTYPE", "TERM", "TZ",
                   "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "http_proxy", "https_proxy", "no_proxy",
                   "SSL_CERT_FILE", "SSL_CERT_DIR", "REQUESTS_CA_BUNDLE", "CUDA_VISIBLE_DEVICES", "LD_LIBRARY_PATH")
CONSOLE_LOG = "method-console.log"     # the method's stdout and stderr, in the run folder


@dataclass(frozen=True)
class MethodLaunch:
    """The method's process as it will be started: its argv, its whole environment, its working folder (the run's
    ``method/``) and the file its output goes to; ``confined``: its argv is an L1 sandbox's (``sandbox.Confinement``),
    started so that a stop signal reaches the method inside it (``sandbox.start_confined``). Either way the method
    starts with the stop signals' default disposition (``sandbox.default_stop_signals``), whatever the runner
    inherited."""
    argv: Tuple[str, ...]
    env: Tuple[Tuple[str, str], ...]
    cwd: Path
    console: Path
    confined: bool = False

    def start(self, stream) -> subprocess.Popen:
        if self.confined:
            return sandbox.start_confined(self, stream)
        return subprocess.Popen(list(self.argv), env=dict(self.env), stdout=stream, stderr=subprocess.STDOUT,
                                cwd=self.cwd, preexec_fn=sandbox.default_stop_signals)


def method_caps(caps: Mapping) -> dict:
    """The caps the method is told (its ``--caps``): the run's, the walk cap null. The simulator alone ends a trip at
    the walk cap, which the method is never told: under the cap table it is a function of the length frozen in the
    episode row (``mapnav_eval.run_config.walk_cap_m``), truth (owner decision O31; a default pending the owner's
    review). With a null walk cap the method's run ledger has no distance limit
    (``mapnav_agent.config.ledger_limits``)."""
    return {**caps, "max_walk_m": None}


def method_path(design: designs.Design, client, plugin_roots: Sequence = ()) -> list:
    """The method's PYTHONPATH, in order: the harness's own code (``Design.python_path``), the staged eval client
    ``client`` (``mapnav_eval.layers.cached_client``: the toolkit's adapter talks to the simulator through it; no
    evaluator module is on the path) and the method plug-ins' import roots (``plugin_root``: only those), each once.
    The path adds; it removes nothing the interpreter itself holds: the method's interpreter (``machine.method_python``,
    by default the checkout's ``.venv-method``, which holds no workspace package) is probed for the runner, the
    evaluator modules and the other harnesses before a full run (``method_interpreter``, ``METHOD_PATH_LEAK``)."""
    paths = design.python_path() + [str(client)]
    return paths + [r for r in dict.fromkeys(map(str, plugin_roots)) if r not in paths]


def method_env(design: designs.Design, keys: Optional[Dict[str, str]], client, base=None,
               plugin_roots: Sequence = ()) -> dict:
    """The method's environment: the allowed variables of the runner's (METHOD_ENV_KEEP), the decision-model keys
    ``keys`` ({variable: key}, ``episode.read_decision_keys``), PYTHONPATH = ``method_path`` (the harness's code, the
    staged eval client ``client``, the method plug-ins' roots), and no bytecode written; nothing else."""
    source = os.environ if base is None else base
    env = {name: source[name] for name in METHOD_ENV_KEEP if name in source}
    env["PYTHONDONTWRITEBYTECODE"] = "1"                 # the method writes nothing into this checkout
    env.update(keys or {})
    env["PYTHONPATH"] = os.pathsep.join(method_path(design, client, plugin_roots))
    return env


# ----- the method's interpreter, probed at the real binding (fw-5, L0) -----------------------------------------------
RUNNER_PACKAGE = "mapnav_runner"
INTERPRETER_FIELD = "method_interpreter"     # report.json sandbox.<this>: the probe's record (optional; old: none)
NOT_RECORDED = {"recorded": False, "python": None, "isolated": None, "importable": None}
LEAK = "METHOD_PATH_LEAK"
PROBE_FAILED = "METHOD_PROBE_FAILED"
LEAK_FIX = ("run scripts/setup.sh to build .venv-method, or point the machine profile's method_python at a Python that "
            "does not hold the framework")
PROBE_TIMEOUT_S = 30.0
LEAK_NAMES_SHOWN = 12                       # names a refusal or warning spells out (the record holds them all)
# Run in the method's interpreter, with the method's environment, in an empty working folder (as ``method/`` is when the
# method starts; ``python -m`` and ``-c`` both put the working folder first on sys.path): for each name read from
# stdin, whether the import system finds it. A top-level name through every finder (``find_spec``, which imports
# nothing); a dotted one by walking its parents' search locations without importing them, so no module's code runs.
PROBE_SCRIPT = r'''
import importlib.machinery, importlib.util, json, sys
def found(name):
    parts = name.split(".")
    try:
        spec = importlib.util.find_spec(parts[0])
        for i in range(1, len(parts)):
            if spec is None or not spec.submodule_search_locations:
                return False
            spec = importlib.machinery.PathFinder.find_spec(".".join(parts[:i + 1]),
                                                            list(spec.submodule_search_locations))
    except (ImportError, ValueError):
        return False
    return spec is not None
print(json.dumps({"importable": [n for n in json.load(sys.stdin) if found(n)], "executable": sys.executable}))
'''


class ProbeFailed(RuntimeError):
    """The method's interpreter could not answer the probe (it did not start, failed, or gave no answer in time)."""


def evaluator_modules() -> Tuple[str, ...]:
    """Every module of mapnav_eval that ``mapnav_eval.layers`` calls the evaluator (``is_evaluator_module``: not the
    eval client), from the source tree; sorted."""
    from mapnav_eval import layers
    from mapnav_eval.paths import SRC
    names = set()
    for path in (SRC / "mapnav_eval").rglob("*.py"):
        parts = path.relative_to(SRC).with_suffix("").parts
        name = ".".join(parts[:-1] if parts[-1] == "__init__" else parts)
        if layers.is_evaluator_module(name):
            names.add(name)
    return tuple(sorted(names))


def framework_names(design_name: str) -> Tuple[str, ...]:
    """What a method's process must not import, by class: the runner (``RUNNER_PACKAGE``), each evaluator module
    (``evaluator_modules``) and the package of every registered harness other than the run's own
    (``designs.DESIGNS_BY_NAME``)."""
    others = sorted(d.package for name, d in designs.DESIGNS_BY_NAME.items() if name != design_name)
    return (RUNNER_PACKAGE, *evaluator_modules(), *others)


_PROBED: Dict[tuple, dict] = {}   # (python, PYTHONPATH, HOME, names, level, ro, rw, keep_out) -> answer, per process


def kept_out(machine, side=None) -> list:
    """What no folder of an L1 method's Python may hold (``sandbox.run_mounts``' ``keep_out``): the run's evaluation
    side (``side``; None before it exists, as at the plan-time probe), the machine's experiments folder, its
    development and sealed area stores, its scene store, its MapLadder archives, NavVerse's data and checkout
    (``navverse``' ``data`` and ``repo``: its data holds episodes and evaluation data), the scene sources' data that
    a stage is made from (``grscenes.data``, ``vcplus.overlays``: MapLadder's drape of each area, ``isaac_envs.data``:
    a scene's whole geometry, which is the world's truth) and the folder of each decision key file (``decision_keys``:
    the paths as the machine names them; no key file is opened or looked at). Left out, since they hold no truth and
    no secret: the model cache and the file store (the run mounts its own models from them), the CLIs, the GPU lock,
    the Go2 USD, Isaac's Python, the area manifests, and NavVerse's and the scene sources' interpreters (one may be the
    method's own Python)."""
    found = [side, machine.experiments, machine.area_store, machine.sealed_area_store, machine.scene_store_dir(),
             *machine.mapladder_archives.values(), *(machine.navverse.get(k) for k in ("data", "repo")),
             machine.grscenes.get("data"), machine.vcplus.get("overlays"), machine.isaac_envs.get("data"),
             *(os.path.dirname(str(p)) for p in machine.decision_keys.values())]
    return [str(p) for p in dict.fromkeys(found) if p]


def probe_interpreter(python: str, env: Mapping[str, str], names: Sequence[str], profile=None,
                      keep_out: Sequence = ()) -> dict:
    """Which of ``names`` the interpreter ``python`` finds with the environment ``env`` (``method_env``'s), started
    once in an empty working folder; at level L1 (``profile``, the machine's ``sandbox.SandboxProfile``) inside the
    run's own bubblewrap mounts (``sandbox.run_mounts``, ``bwrap_argv``, with the run's bounds ``keep_out``). The
    probe's mounts are stand-ins, not the run's: empty temporary ``inputs`` and ``method`` folders, no socket (the
    simulator's and the relay's are not made yet), no perception model folder, and no evaluation side among the bounds
    (it does not exist yet); the method's PYTHONPATH, its Python, the private $HOME and the profile's ``ro`` and ``rw``
    are the run's. {"python", "importable", "confined"}; ProbeFailed when it gives no answer, SandboxRefused when the
    sandbox cannot place the interpreter. The answer is kept per (python, PYTHONPATH, HOME, names, level, the
    profile's folders, ``keep_out``) for the life of the runner's process: HOME decides which links the sandbox shows
    as folders."""
    import tempfile
    level = getattr(profile, "level", sandbox.DEFAULT_LEVEL)
    key = (str(python), env.get("PYTHONPATH", ""), env.get("HOME"), tuple(names), level,
           tuple(map(str, getattr(profile, "ro", ()))), tuple(map(str, getattr(profile, "rw", ()))),
           tuple(map(str, keep_out)))
    if key in _PROBED:
        return dict(_PROBED[key])
    with tempfile.TemporaryDirectory(prefix="mapnav-method-probe-") as tmp:
        cwd, inputs = Path(tmp) / "method", Path(tmp) / "inputs"
        cwd.mkdir()
        inputs.mkdir()
        argv = [str(python), "-B", "-c", PROBE_SCRIPT]
        if level == "L1":
            found = sandbox.check_available(profile)
            mounts = sandbox.run_mounts(profile, inputs=inputs, method=cwd, env=env, python=str(python), sockets=(),
                                        keep_out=keep_out)
            argv = sandbox.bwrap_argv(found["bwrap"], mounts, cwd=cwd, home=env.get("HOME")) + argv
        try:
            proc = subprocess.run(argv, input=json.dumps(list(names)), capture_output=True, text=True, env=dict(env),
                                  cwd=cwd, timeout=PROBE_TIMEOUT_S)
        except (OSError, subprocess.TimeoutExpired) as exc:
            raise ProbeFailed(f"{python} did not answer: {exc}") from None
    try:
        answer = json.loads(jsonl_lines(proc.stdout.strip())[-1]) if proc.returncode == 0 else None
        importable = answer["importable"]
    except (IndexError, ValueError, KeyError, TypeError):
        importable = None
    if not isinstance(importable, list):
        raise ProbeFailed(f"{python} exited with status {proc.returncode}: {proc.stderr.strip()[-400:]}")
    out = {"python": str(python), "importable": [n for n in names if n in set(importable)], "confined": level == "L1"}
    _PROBED[key] = out
    return dict(out)


def method_interpreter(design: designs.Design, machine, client, plugin_roots: Sequence = ()) -> dict:
    """The run's method interpreter as the probe finds it: ``machine.method_python`` started with the method's exact
    environment (``method_env``: its PYTHONPATH from the harness's code, the staged eval client ``client`` and the
    method plug-ins' roots; no key is given to the probe, and keys change no import) and asked for
    ``framework_names``. report.json's ``sandbox.method_interpreter``: {python, isolated, importable, confined};
    ProbeFailed when the interpreter cannot answer."""
    env = method_env(design, None, client, plugin_roots=plugin_roots)
    found = probe_interpreter(machine.method_python, env, framework_names(design.name), machine.sandbox,
                              keep_out=kept_out(machine))
    return {"python": found["python"], "isolated": not found["importable"], "importable": found["importable"],
            "confined": found["confined"]}


def interpreter_record(report: Mapping) -> dict:
    """report.json's ``sandbox.method_interpreter``, or ``NOT_RECORDED`` for a record made before the probe (its
    ``isolated`` None: not known, never read as isolated)."""
    found = (report.get("sandbox") or {}).get(INTERPRETER_FIELD)
    return {"recorded": True, **found} if isinstance(found, Mapping) else dict(NOT_RECORDED)


def leak_words(record: Mapping) -> str:
    """The names a leaking method interpreter imports, in words (the first ``LEAK_NAMES_SHOWN``, then how many more)."""
    names = list(record["importable"])
    shown = ", ".join(names[:LEAK_NAMES_SHOWN]) + (f" and {len(names) - LEAK_NAMES_SHOWN} more"
                                                   if len(names) > LEAK_NAMES_SHOWN else "")
    return (f"{LEAK}: the method's interpreter {record['python']} imports, with the method's own environment and "
            f"PYTHONPATH, what a method must not reach: {shown}; fix: {LEAK_FIX}")


def plugin_root(module: str, file: str) -> Path:
    """The folder a method plug-in is imported from, which the method's PYTHONPATH gets: its file's folder, one up for
    each package its name is in (from a package's ``__init__.py``, one more). A file that does not sit where its
    module's name says (an alias, an extension module) raises ValueError: no folder would import it."""
    path, parts = Path(file).absolute(), module.split(".")
    inside = Path(*parts, "__init__.py") if path.name == "__init__.py" else Path(*parts[:-1], f"{parts[-1]}.py")
    if len(path.parts) <= len(inside.parts) or path.parents[len(inside.parts) - 1] / inside != path:
        raise ValueError(f"--method-plugin {module}: its file {path} is not <a folder>/{inside}, so no folder on the "
                         "method's PYTHONPATH would import it")
    return path.parents[len(inside.parts) - 1]


def checked_plugins(spec) -> list:
    """The run's method plug-ins as the method imports them, each with its import root (``plugin_root``); a file whose
    sha256 is no longer the one the run was resolved with raises ValueError (never used silently)."""
    changed = [p["module"] for p in spec.method_plugins if file_sha256(p["file"]) != p["sha256"]]
    if changed:
        raise ValueError(f"the method plug-ins {changed} changed since the run was resolved")
    return [{**p, "root": str(plugin_root(p["module"], p["file"]))} for p in spec.method_plugins]


CARD_FILE = "robot_card.json"           # the told robot's card inside the run's inputs/ (told_card_file)


def told_card_file(spec, design, public: Path, recorded: Optional[Mapping]) -> Optional[Path]:
    """The told robot's card, copied into the run's ``inputs/`` folder (the one folder the method is given, and at L1
    the one mounted) as ``robot_card.json``; None for a run told none. ``recorded`` is report.json's ``robot_card``
    (the plan's): a card whose file no longer has the planned sha256 raises ValueError, so a card edited between the
    plan and the spawn is never told under the old card's identity."""
    card = robots.told_card(spec.body, spec.told_robot) if design.reads_card(spec.options) else None
    planned = None if recorded is None else recorded.get("sha256")
    if card is None or planned is None:
        if (card is None) != (planned is None):
            raise ValueError(f"the plan recorded robot_card {recorded!r}, and the spawn finds "
                             f"{'none' if card is None else card['id']} to tell")
        return None
    from mapnav_toolkit.robot_card import load_card
    target = public / CARD_FILE
    shutil.copyfile(card["path"], target)
    told = load_card(target).sha256              # the card's own sha256, as report.json's robot_card holds it
    if told != planned:
        raise ValueError(f"robot card {card['id']}: the copy's sha256 {told} is not the planned {planned} (the card "
                         "changed since the run was planned); plan the run again")
    return target


def method_call(spec, machine, *, request, map_path, adapter_path, records,
                start_pose_map, seed=None, oracle_socket=None, robot_card=None, episode=None) -> designs.MethodCall:
    """Everything the run's method command needs. A method reads its setting off its inputs
    (``mapnav_agent.command.navigate_setting``), so the relay's socket goes to a labelled oracle row and to no other run
    (ValueError for either way round): a run in U or K never reaches a channel. ``robot_card``: the told card's file
    inside the run's inputs (``told_card_file``), or None."""
    if oracle_rows.is_oracle_setting(spec.setting) != (oracle_socket is not None):
        raise ValueError(f"a run in setting {spec.setting} was given "
                         f"{'no oracle socket' if oracle_socket is None else 'an oracle socket'}: the relay's socket "
                         "goes to a labelled oracle row and to no other run")
    return designs.MethodCall(python=machine.method_python, map_path=Path(map_path),
                              request=request, level=spec.level, adapter_path=Path(adapter_path),
                              records=Path(records), models=spec.models, budgets=spec.budgets,
                              executables=spec.executables, options=spec.options,
                              model_timeout_s=spec.model_timeout_s, start_pose_map=start_pose_map,
                              plugins=tuple(p["module"] for p in spec.method_plugins), caps=method_caps(spec.caps),
                              success_radius_m=spec.success_radius_m, seed=seed, oracle_socket=oracle_socket,
                              oracle_row=spec.setting if oracle_socket is not None else None,
                              robot_card=None if robot_card is None else str(robot_card), episode=episode)


def spawn(ep: "Episode") -> None:
    """The method's inputs folder and command (recorded as report.json's ``method_command`` and, with any, its
    ``method_plugins``), and ``ep.launch``."""
    spec, report, row, level = ep.spec, ep.report, ep.ready["row"], ep.ready["level"]
    public = ep.trial / "inputs"
    public.mkdir()
    map_path = public / "map.png"
    shutil.copyfile(level["map"], map_path)
    semantics = json.loads(ep.shared[inputs_mod.SEMANTICS].read_text())
    adapter = {"socket_path": ep.server.socket_path, "geometry": ep.robot["geometry"], "semantics": semantics,
               "capability": ep.robot["capability"], "look_ahead": ep.robot["look_ahead"]}
    (public / "adapter.json").write_text(json.dumps(adapter, indent=2))
    ep.relay_socket = oracle_rows.socket_path() if ep.oracle_row else None
    command = ep.design.command(method_call(spec, ep.machine, request=row["public"]["request"], map_path=map_path,
                                            adapter_path=public / "adapter.json", records=ep.method,
                                            start_pose_map=ep.ready["start_pose_map"], seed=ep.ready["seed"],
                                            episode=ep.ready.get("episode"),
                                            oracle_socket=ep.relay_socket,
                                            robot_card=told_card_file(spec, ep.design, public,
                                                                      report.get("robot_card"))))
    report["method_command"] = command
    plugins = checked_plugins(spec)
    if plugins:
        report["method_plugins"] = plugins
    env = method_env(ep.design, ep.keys, ep.ready["eval_client"], plugin_roots=[p["root"] for p in plugins])
    ep.method.mkdir(exist_ok=True)               # its working folder: nothing else of the run folder (fw-5, L0)
    launch = MethodLaunch(argv=tuple(command), env=tuple(env.items()), cwd=ep.method, console=ep.trial / CONSOLE_LOG)
    ep.confinement = sandbox.confine(ep.machine.sandbox, launch, inputs=public, method=ep.method,
                                     python=ep.machine.method_python,
                                     sockets=[s for s in (ep.server.socket_path, ep.relay_socket) if s],
                                     extra_ro=sandbox.model_folders(semantics), eval_client=ep.ready["eval_client"],
                                     keep_out=kept_out(ep.machine, ep.side))
    report["sandbox"] = ep.confinement.record()
    if ep.ready.get(INTERPRETER_FIELD) is not None:     # the plan's probe (episode.check_method_interpreter)
        report["sandbox"][INTERPRETER_FIELD] = ep.ready[INTERPRETER_FIELD]
    ep.launch = ep.confinement.wrap(launch)
