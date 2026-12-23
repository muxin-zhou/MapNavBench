"""One episode as a staged pipeline over one shared state, ``Episode``.

    plan -> lease (the server) -> start_check -> spawn -> supervise -> checks[] -> verdict -> score

Each stage is a function of the ``Episode`` (``Stage``) in a module of its own: ``plan`` is the plan side's,
``episode.plan``, which ``run`` is given (the run's record before anything starts: inputs, identity, setting, run
config, the server's arguments), so this module and the stages never import ``episode``; the lease in ``lease`` (a
``ServerPool``: ``ColdPool``, a fresh server per episode), ``start_check.start_check``, ``spawn.spawn``,
``supervise.supervise_stage``, ``post_checks.run_checks`` and ``post_checks.verdict``, and ``episode_record.score``.
A stage that ends the episode early (a rejected start, a placement run) sets ``ep.ended``: the stages after it are
skipped. The pool's admission (``ServerPool.admit``, the
loaded-identity check) is the start check's, right after the reset records ``loaded_identity``; a pool that is not
admitted yet (``WarmPool``) is refused before anything starts. The run folder's opening and its seal (report.json,
the manifest) are ``episode.execute``'s, around ``run``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable, Dict, Optional

from . import episode_record, lease, post_checks, robots, spawn, start_check, supervise

if TYPE_CHECKING:
    from mapnav_eval.run_config import RunConfig
    from mapnav_eval.score import EvalChannel
    from mapnav_eval.sim import EpisodeServers, ServerHandle


@dataclass
class Episode:
    """What the stages share: the run's request (``spec``, ``machine``, ``ready``: ``episode.prepare``'s), its folder
    and report, the simulator and the GPU slot, and what each stage leaves for the next."""
    spec: Any
    machine: Any
    ready: Dict[str, Any]
    trial: Path
    report: Dict[str, Any]
    sim: Any
    hold: Any = None
    keys: Optional[Dict[str, str]] = None
    started: float = 0.0
    pool: lease.ServerPool = field(default_factory=lease.ColdPool)
    # The evaluation side's folder while the method runs (``sandbox.evaluation_side``; None: inside the run folder,
    # as a stage test drives it). The method's sandbox is the machine's (``machine.sandbox``).
    side: Optional[Path] = None
    pool_key: Optional[lease.PoolKey] = None
    ended: bool = False
    # plan
    body: Optional[robots.RunBody] = None
    robot: Optional[dict] = None
    shared: Dict[str, Path] = field(default_factory=dict)
    rc: Optional["RunConfig"] = None
    servers: Optional["EpisodeServers"] = None
    oracle_row: bool = False
    oracle_channels: tuple = ()
    map_free: bool = False
    place_free: bool = False
    localizing: bool = False         # localizations optional and recorded, none gated (fw-19)
    no_start_check: bool = False
    # lease and start check
    server: Optional["ServerHandle"] = None
    client: Any = None
    channel: Optional["EvalChannel"] = None
    seed: Any = None
    verification: Optional[dict] = None
    d_foot0: Optional[float] = None
    gate: Optional[dict] = None
    # spawn and supervise
    launch: Optional[spawn.MethodLaunch] = None
    confinement: Optional[Any] = None
    relay_socket: Optional[str] = None
    exit_status: Optional[int] = None
    watchdog: Optional[dict] = None
    wall_timeout: bool = False
    t_start: Optional[str] = None
    t_end: Optional[str] = None
    method_wall_s: float = 0.0
    server_exit: Optional[int] = None
    # checks
    result: Optional[dict] = None
    failed: Optional[str] = None
    provider: Optional[dict] = None

    @property
    def design(self):
        return self.ready["design"]

    @property
    def row(self) -> dict:
        return self.ready["row"]

    @property
    def nodes_world(self):
        return self.ready["nodes_world"]

    @property
    def truth(self) -> Path:
        """The evaluation side's ``evaluation/`` (the run folder's after the seal, ``sandbox.settle``)."""
        return (self.side or self.trial) / "evaluation"

    @property
    def server_runs(self) -> Path:
        """The simulator server's runs root (the evaluation side's ``harness/``, the run folder's after the seal)."""
        return (self.side or self.trial) / "harness"

    @property
    def method(self) -> Path:
        return self.trial / "method"


Stage = Callable[[Episode], None]


# The stages that run while the episode holds its server, in order.
WITH_SERVER: tuple = (start_check.start_check, spawn.spawn, supervise.supervise_stage, post_checks.run_checks,
                      post_checks.verdict, episode_record.score)


def run(ep: Episode, plan: Stage, stages: tuple = WITH_SERVER) -> None:
    """Plan (``plan``: the plan side's, ``episode.plan``), lease the server, run the stages while it is held, release
    it, then the harness's summary."""
    if not ep.pool.admitted:
        raise lease.WarmRefused(f"WARM_NOT_ADMITTED: the {type(ep.pool).__name__} is not admitted to episode runs: no "
                                "test shows yet that an episode gives the same record cold and warm; run it with "
                                "the ColdPool")
    plan(ep)
    ep.pool_key = lease.PoolKey.of(ep.spec.area, ep.spec.body, ep.spec.rig.get("rig_sha256"), ep.servers)
    with lease.CopyBackRecord(ep.report, ep.sim) as copied, ep.pool.lease(ep.pool_key, ep.servers) as server:
        copied.server = ep.server = server
        if ep.sim.site is not None:
            ep.report["sim"]["site"] = lease.site_record(ep.sim, ep.truth, server)
        for stage in stages:
            stage(ep)
            if ep.ended:
                return
        if server.poll() is None:
            ep.client.close()
