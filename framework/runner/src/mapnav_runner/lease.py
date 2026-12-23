"""The lease stage: the episode's simulator server, from its arguments to its end.

- ``server_args`` / ``episode_servers``: the server's arguments and the harness's ``EpisodeServers`` for one episode
  (this machine, under the GPU slot the runner holds, or the machine profile's remote site through its shim);
- ``ColdPool`` (every run today): a fresh server per episode, stopped when the episode ends (owner decision Q13);
- ``WarmPool``: one live server per ``PoolKey`` (area, body, rig, launch flags), reset between episodes and admitted
  only while it reports the loaded identity it first loaded, and only on a backend that declares a warm reset for
  the body the server runs. It is not admitted to the pipeline yet (``admitted`` False, ``pipeline.run`` refuses
  it): the server refuses a second reset under ``episode_isolation`` "process" and binds the run config, start
  table and runs root at launch, so a reuse is refused unless the next episode's launch is the same
  (``WARM_REBIND_UNSUPPORTED``);
- ``truth_and_server_end``: the truth dump after the method, and whether the simulator failed (a server that died, or
  one the dump found hung and killed).

Nothing here imports ``episode`` (which re-exports these names): the plan side imports the stages, not the reverse.
"""
from __future__ import annotations

import contextlib
from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import threading
from typing import ContextManager, Dict, Optional, Protocol, Sequence

from mapnav_eval.provenance import file_sha256

from . import oracle_rows, robots

TRUTH_DUMP_TIMEOUT_S = 120.0     # a server that cannot dump truth in this time is treated as hung and killed
SERVER_READY_TIMEOUT_S = 300     # unless the stage allows its server a longer start (``start_allowance``)
SITE_FILE = "sim_site.json"      # the remote site a run used, in its evaluation folder


def server_config(sim, body: robots.RunBody) -> Optional[dict]:
    """The run's simulator configuration: the simulator's own (none: the harness's defaults) with every setting the
    body needs (``RunBody.sim_config_requires``, e.g. the isolation body's safety stop off); None: nothing to give."""
    if sim.config is None and not body.sim_config_requires:
        return None
    cfg = json.loads(Path(sim.config).read_text()) if sim.config else {}
    for dotted, value in body.sim_config_requires.items():
        *parents, leaf = dotted.split(".")
        node = cfg
        for part in parents:
            node = node.setdefault(part, {})
        node[leaf] = value
    return cfg


def server_args(sim, body: robots.RunBody, *, start_table: Path, runs_root: Path, truth: dict,
                config_dir: Path, plugins: Sequence[str] = (), extra: Sequence[str] = ()) -> list:
    """The simulator server's arguments for one episode: the simulator's own, the plug-in modules, the start table,
    the evaluation-side truth (the spawn ground's mask when the area's GT directory has its classes raster, which a
    MapLadder area's has not (D8), and the out-of-area frame), the body's, and the run's simulator configuration
    (written to ``config_dir/sim_config.json`` when there is one); ``extra``: the run's execution and world rungs'
    (``episode.axis_server_args``)."""
    from mapnav_eval.score import has_gt_raster
    ground = ("--spawn-gt-dir", str(truth["gt_directory"])) if has_gt_raster(truth["gt_directory"]) else ()
    args = ["--backend", sim.backend, *sim.args, *[a for module in plugins for a in ("--plugin", module)],
            "--start-table", str(start_table), "--runs-root", str(runs_root),
            *ground, "--area-frame", str(truth["area_frame"]),
            "--no-save-frames", *body.server_args, *extra]
    cfg = server_config(sim, body)
    if cfg is not None:
        path = config_dir / "sim_config.json"
        path.write_text(json.dumps(cfg, indent=2))
        args += ["--config", str(path)]
    return args


def episode_servers(sim, body: robots.RunBody, run_config, *, start_table: Path, runs_root: Path, truth: dict,
                    config_dir: Path, log_dir: Path, hold, plugins: Sequence[str] = (), extra: Sequence[str] = ()):
    """(the server's arguments, the harness's ``EpisodeServers``) for one episode: the server inherits the held GPU
    slot (``hold``: its descriptor and lock file; the server's own check) and gets the simulator's environment. On a
    remote site (``sim.site``, written to ``config_dir/SITE_FILE``, the record of the site the run used) the server is
    started through the evaluation side's remote shim (``mapnav_eval.remote.shim``) and holds the site's own lock, so
    a ``hold`` is refused. A labelled oracle row's server is started with its oracle methods on (its oracle token,
    which only the evaluation side's oracle source holds); such a row runs on this machine only."""
    from mapnav_eval.sim import EpisodeServers
    if sim.site is not None and hold is not None:
        raise ValueError("a server on a remote site holds the site's own GPU lock: take no lock of this machine")
    oracle = oracle_rows.is_oracle_setting(run_config.setting)
    if sim.site is not None and oracle:
        raise ValueError("a labelled oracle row runs on this machine only (its relay serves the method here)")
    args = server_args(sim, body, start_table=start_table, runs_root=runs_root, truth=truth, config_dir=config_dir,
                       plugins=plugins, extra=extra)
    launch = {"gpu_lock": hold, "python": sim.python, **({"enable_oracle": True} if oracle else {})}
    if sim.site is not None:
        site_file = config_dir / SITE_FILE
        site_file.write_text(json.dumps(sim.site, indent=2) + "\n")
        launch = {"site": str(site_file)}
        if sim.start_allowance:          # the shim keeps it for the start (shim.cap_wait)
            launch["start_allowance_s"] = float(sim.start_allowance["server_ready_s"])
    return args, EpisodeServers(run_config, args, log_dir=str(log_dir), env=dict(sim.env),
                                ready_timeout_s=sim.ready_timeout_s, **launch)


def site_record(sim, config_dir: Path, server=None) -> Optional[dict]:
    """What report.json records of a remote site: its name, transport and file (with its sha256), recorded before the
    launch (a launch that fails is still known to have been remote), and once the server runs the job it ran in (from
    the shim's ready file: host, Slurm job and node, GPUs) with ``inputs_verified``: what the site's host checked before
    it started the server (count, mismatches, and each code folder's digest by its site path: the simulator's code that
    ran there); None on this machine."""
    if sim.site is None:
        return None
    from mapnav_eval.sim.launch import READY_SUFFIX
    site_file = config_dir / SITE_FILE
    out = {"name": sim.site.get("name"), "transport": sim.site.get("transport"), "file": str(site_file),
           "sha256": file_sha256(site_file), "gpu_lock": sim.site.get("gpu_lock")}
    if server is None:
        return out
    try:
        ready = json.loads(Path(server.socket_path + READY_SUFFIX).read_text())
        out.update(launch_id=ready.get("launch_id"), job=ready.get("site_job"),
                   inputs_verified=ready.get("inputs_verified"))
    except (OSError, ValueError) as exc:
        out["job"] = {"unread": f"{type(exc).__name__}: {exc}"}
    return out


class CopyBackRecord:
    """Entered before the episode's server, left after it has stopped: for a run on a remote site, report.json's
    ``sim.site.copy_back`` is how the shim's final copy-back went ({"complete": bool, "detail": ...}; None when the
    shim recorded nothing, a killed shim), so a partial run folder is never silent."""

    def __init__(self, report: dict, sim):
        self.report, self.sim, self.server = report, sim, None

    def __enter__(self):
        return self

    def __exit__(self, *exc) -> bool:
        if self.sim.site is not None and self.server is not None:
            self.report["sim"].setdefault("site", {})["copy_back"] = self.server.copy_back
        return False


# ----- pools --------------------------------------------------------------------------------------------------------
# The server flags whose values are the episode's own folders and files: left out of a warm server's key (they are
# what a warm reuse would have to rebind, ``WARM_REBIND_UNSUPPORTED``).
PER_EPISODE_FLAGS = ("--start-table", "--runs-root", "--eval-dir")


def launch_flags(servers) -> dict:
    """What a server is launched with, read before start-up, without the episode's own paths: the server's arguments
    (every plug-in, the body's arguments; a flag whose value is a file, such as ``--config``'s sim_config.json or
    ``--area-frame``, by its content's sha256), the run config the server binds (``--run-config``), and the
    interpreter, environment, oracle switch and remote site it is started with."""
    args, rest = [], list(servers.args)
    while rest:
        arg = rest.pop(0)
        if arg in PER_EPISODE_FLAGS and rest:
            rest.pop(0)
            continue
        args.append(file_sha256(arg) if args and args[-1].startswith("--") and Path(arg).is_file() else arg)
    kw = servers.kw
    site = kw.get("site")
    return {"args": args, "run_config": servers.run_config.to_dict(), "python": kw.get("python"),
            "env": dict(kw.get("env") or {}), "enable_oracle": bool(kw.get("enable_oracle")),
            "site": None if site is None else file_sha256(site)}


@dataclass(frozen=True)
class PoolKey:
    """What a warm server must share with the episode it serves: the area, the body, the camera rig and the launch
    flags read before start-up (``launch_flags``), as Arena keys its app."""
    area: str
    body: str
    rig_sha256: Optional[str]
    launch_sha256: str

    @classmethod
    def of(cls, area: str, body: str, rig_sha256: Optional[str], servers) -> "PoolKey":
        digest = hashlib.sha256(json.dumps(launch_flags(servers), sort_keys=True, default=str).encode()).hexdigest()
        return cls(area, body, rig_sha256, digest)


class ServerPool(Protocol):
    """Where an episode's server comes from: ``lease(key, servers)`` is a context manager giving a running server
    (``mapnav_eval.sim.ServerHandle``) for one episode; ``admit(key, loaded_identity)`` runs after the start check's
    reset (``pipeline.run``) and may refuse the server. ``admitted``: whether the pipeline may use the pool."""
    admitted: bool

    def lease(self, key: PoolKey, servers) -> ContextManager: ...

    def admit(self, key: PoolKey, loaded_identity) -> None: ...


class ColdPool:
    """A fresh server per episode, stopped when the episode ends (every run today; owner decision Q13). A fresh
    server has nothing to compare its loaded identity with, so ``admit`` accepts it."""
    admitted = True

    def lease(self, key: PoolKey, servers) -> ContextManager:
        return servers.episode()

    def admit(self, key: PoolKey, loaded_identity) -> None:
        return None


class WarmRefused(RuntimeError):
    """A warm server the pool will not lend: its backend has no warm reset, or it no longer reports the identity it
    first loaded. The message starts with its code."""


def server_body(args: Sequence[str]) -> str:
    """The body a server launched with ``args`` runs: its ``--body``, else the server's default
    (``mapnav_eval.sim.bodies.DEFAULT_SERVER_BODY``)."""
    if "--body" in args:
        return args[args.index("--body") + 1]
    from mapnav_eval.sim.bodies import DEFAULT_SERVER_BODY
    return DEFAULT_SERVER_BODY


def warm_reset_supported(backend: str, body: str) -> bool:
    """Whether ``backend`` declares a bit-exact warm reset for ``body``
    (``mapnav_eval.sim.backends.get(backend).capabilities_for(body).warm_reset``: a body the backend carries without
    its exact state, such as the kinematic world's point carrier, has none); False for an unknown backend (``get``
    refuses it with a ValueError) and for a harness version without per-body flags or without the registry."""
    try:
        from mapnav_eval.sim.backends import get
    except ImportError:
        return False
    try:
        spec = get(backend)
    except ValueError:
        return False
    flags_for = getattr(spec, "capabilities_for", None)
    return flags_for is not None and flags_for(body).warm_reset is True


class WarmPool:
    """One live server per ``PoolKey``, kept between episodes. ``lease`` gives the key's server (launching it the first
    time) and leaves it running; ``admit`` checks what it reports after the episode's reset against what it first
    loaded (its ``loaded_identity``, which every record keeps) and drops it, refusing the episode, when they differ;
    ``close`` stops every server. A backend without a declared warm reset for the server's body (its ``--body``) is
    refused (``supported(backend, body)``), and so is a reuse for an episode whose server would be launched otherwise
    (its own start table, runs root, log folder or run config, which the server binds at launch). Not admitted to
    the pipeline until a test shows the same episode gives the same record cold and warm on the kinematic world."""
    admitted = False

    def __init__(self, supported=warm_reset_supported):
        self.supported = supported
        self._live: Dict[PoolKey, tuple] = {}          # key -> (its servers' context, the handle, the first identity)
        self._bound: Dict[PoolKey, tuple] = {}         # key -> the launch its server was started with

    @contextlib.contextmanager
    def lease(self, key: PoolKey, servers):
        backend = servers.args[servers.args.index("--backend") + 1] if "--backend" in servers.args else None
        body = server_body(servers.args)
        if not self.supported(backend, body):
            raise WarmRefused(f"WARM_RESET_UNSUPPORTED: the {backend} backend declares no warm reset for the {body} "
                              "body; run it cold (ColdPool) or give the backend the warm_reset capability for that "
                              "body with its reset test")
        live = self._live.get(key)
        if live is not None and live[1].poll() is not None:          # it died since: never lent again
            self._drop(key)
            live = None
        bound = (list(servers.args), str(servers.log_dir), servers.run_config.to_dict())
        if live is not None and self._bound[key] != bound:
            raise WarmRefused(f"WARM_REBIND_UNSUPPORTED: the warm server of {key.area} was launched with another "
                              "episode's start table, runs root, log folder or run config, and the server binds them "
                              "at launch; run this episode cold (ColdPool) until the server can rebind them")
        if live is None:
            context = servers.episode()
            live = (context, context.__enter__(), None)
            self._live[key], self._bound[key] = live, bound
        try:
            yield live[1]
        except BaseException:          # an episode that failed on it: its server is not lent again
            if key in self._live:
                self._drop(key)
            raise

    def admit(self, key: PoolKey, loaded_identity) -> None:
        """Record the key's first loaded identity, or refuse (and drop the server) when a later one differs."""
        context, handle, first = self._live[key]
        if first is None:
            self._live[key] = (context, handle, loaded_identity)
            return
        if loaded_identity != first:
            self._drop(key)
            raise WarmRefused(f"WARM_IDENTITY_CHANGED: the warm server of {key.area} reports another loaded identity "
                              f"than it first loaded ({loaded_identity!r}, not {first!r}); it was stopped, so the "
                              "next lease starts a fresh one")

    def _drop(self, key: PoolKey) -> None:
        self._bound.pop(key, None)
        context = self._live.pop(key)[0]
        context.__exit__(None, None, None)

    def close(self) -> None:
        for key in list(self._live):
            self._drop(key)


# ----- the server's end ---------------------------------------------------------------------------------------------
def world_nodes(nodes_world: Optional[dict]) -> Optional[dict]:
    """The node table's positions as the truth dump keeps them: {node id: [x, y]}; None for a run without a node
    table (a map-only level: ``inputs.Inputs.level``)."""
    if nodes_world is None:
        return None
    return {n: [p["x"], p["y"]] for n, p in nodes_world["nodes"].items()}


def dump_truth_or_kill(channel, server, trace_dir, row, nodes_world, world_truth=None):
    """Dump the truth trace; a server that cannot answer in TRUTH_DUMP_TIMEOUT_S is hung and is ended
    (``ServerHandle.end_hung``: killed here, or on a site through its shim, which still copies the folders back), and
    so is a live server whose dump failed. The outcome is the dump's when its time was up: a worker the kill ends late
    (its connection reset) writes into its own dict, never into the outcome recorded (the race that named two hung
    runs' dumps SimCrashed, 28 Oct)."""
    worker = {}

    def work():
        try:
            channel.dump_truth(trace_dir, episode=row, nodes_world=world_nodes(nodes_world), world_truth=world_truth)
            worker["ok"] = True
        except Exception as exc:  # noqa: BLE001 - recorded in the report
            worker["error"] = {"type": type(exc).__name__, "message": str(exc)}

    thread = threading.Thread(target=work, daemon=True)
    thread.start()
    thread.join(TRUTH_DUMP_TIMEOUT_S)
    outcome = dict(worker)
    if "error" in outcome and not thread.is_alive():
        status = server.wait_status()                    # a dump that failed because the server died (a site may
        if status is not None:                           # report its exit after the connection closed)
            outcome["server_exit"] = status
            return outcome
    if thread.is_alive() or "error" in outcome:
        if server.poll() is None:
            server.end_hung()
            outcome["server_killed"] = True
        outcome.setdefault("error", {"type": "Timeout", "message": f"no truth dump in {TRUTH_DUMP_TIMEOUT_S} s"})
    return outcome


def truth_and_server_end(channel, server, trace_dir, row, nodes_world, world_truth=None):
    """(the server's exit status, the truth dump's outcome) after the method: a server that died during the episode is
    the simulator's failure. The method can exit on SimCrashed before a site reports the server's exit (the shim's
    record), so a truth dump that fails on a server not yet known to be gone waits for its status (bounded,
    ``ServerHandle.wait_status``, in ``dump_truth_or_kill``). A server the dump found hung and killed has no exit
    status here, and is the simulator's failure too (``simulator_failed``: the dump's ``server_killed``)."""
    server_exit = server.poll()
    if server_exit is None:
        dump = dump_truth_or_kill(channel, server, trace_dir, row, nodes_world, world_truth)
        server_exit = dump.get("server_exit")
        if server_exit is None:
            return None, dump
    return server_exit, {"error": {"type": "SimCrashed", "message": f"server exit status {server_exit}"}}


def simulator_failed(server_exit, dump) -> bool:
    """Whether the system ended the run (owner decision O41: such a run counts for no method and its episode is run
    again): its server died during the episode (an exit status), or the truth dump after the method found it hung, or
    alive with a failed dump, and killed it (the dump's ``server_killed``). A walk reaches the server in steps the
    simulator bounds in time (``mapnav_eval.sim.params``' walk timeout), so a server silent for TRUTH_DUMP_TIMEOUT_S
    after the trip is hung, not busy."""
    return server_exit is not None or bool((dump or {}).get("server_killed"))
