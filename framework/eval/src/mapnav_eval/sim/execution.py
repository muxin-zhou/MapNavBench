"""The execution ladder: named rungs, each a robot body plus the controller stack that turns a method's route into
motion. The paired difference of two adjacent rungs on the same sealed episodes is meant to measure one capability;
E0 and E1 differ in two things since fw-26, so their difference measures traversability together with what the
method is told: the point is told the ideal point's card ("it has no size") by default, the capsule no card ("a small
robot"); E1 run with ``--told-robot ideal_point`` (a named ablation) separates the two:

- E0 ``point``: the route only (the point ignores geometry and goes where it is told, owner decision D; it keeps its
  height within one step and holds it over a void, ``carrier/point.py``);
- E1 ``capsule``: traversability (O73's capsule stops at solids, gaps and drops);
- E2 ``capsule_follower``: the capsule under a waypoint follower (avoidance, waypoint following);
- E3 ``go2``: a real body and its walking policy (G1, Spot and B2 join as they are added).

Before fw-26 (2026-11-09) E0 ran ``isolation_point`` (the point's motion core with a 3 m drop window and odometry
noise) and E1 and E2 ran ``point`` (today's capsule, backend names ``isaac_point``/``cpu_point``): their records keep
that meaning, and rows never pool across the change (the backend names differ, ``score.row_identity.check_backends``).
The shaped capsules (``capsule_<shape>``, ``carrier/capsules.py``) are E1's kind of body; they run with ``--body`` and
have no rung of their own.

A rung names its body (``sim.bodies``) and its follower (``sim.followers``; ``harness`` is the harness executor), and
the backend flags it needs. E2's follower is diagnostic only today (owner decision 2026-10-19: a comparison run uses
the harness executor), so its runs are not comparison runs until that ruling changes. ``register`` adds a rung (a
plug-in module, ``sim.plugins``), and an installed distribution declares one (an ``ExecutionRung``, its entry point
named as the rung) in ``map2world.execution_rungs`` (``mapnav_eval.extensions``), installed on the registry's first use.
The experiment file's execution axis (``mapnav_runner.experiment_axes``) is read from this registry.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Mapping, Optional, Tuple

from ..extensions import Group
from .capabilities import SimRefusal

UNKNOWN_RUNG = "SIM-EXECUTION-RUNG"


@dataclass(frozen=True)
class ExecutionRung:
    """One rung: its ``id`` (E0, E1, ...), ``name``, the ``body`` that runs, the ``follower`` between the method's
    request and the velocity commands, the ``controllers`` from route to actuators (words, for the record), what it
    ``isolates``, and whether a comparison run may use it."""
    id: str
    name: str
    body: str
    follower: str
    controllers: Tuple[str, ...]
    isolates: str
    comparison: bool

    def server_args(self) -> Tuple[str, ...]:
        """The simulator server's arguments that make this rung (``--body``, and ``--follower`` unless the default)."""
        from .followers import DEFAULT_FOLLOWER
        return ("--body", self.body) + (() if self.follower == DEFAULT_FOLLOWER else ("--follower", self.follower))

    def needs(self) -> Mapping[str, object]:
        """The backend flags the rung needs (``sim.capabilities``)."""
        from .followers import DEFAULT_FOLLOWER
        return {} if self.follower == DEFAULT_FOLLOWER else {"followers": True}

    def record(self) -> dict:
        return {"id": self.id, "name": self.name, "body": self.body, "follower": self.follower,
                "controllers": list(self.controllers), "comparison": self.comparison}


_REGISTRY: Dict[str, ExecutionRung] = {}


def register(rung: ExecutionRung) -> None:
    """Add a rung. Refused (ValueError): a taken id or name, a body or follower the registries lack."""
    from . import bodies, followers
    taken = {r.id for r in _REGISTRY.values()} | set(_REGISTRY)
    if rung.id in taken or rung.name in taken:
        raise ValueError(f"execution rung {rung.id} {rung.name!r} refused: the id or name is taken")
    if rung.body not in bodies.registry():
        raise ValueError(f"execution rung {rung.id} refused: no body {rung.body!r} (sim.bodies)")
    try:
        followers.get(rung.follower)
    except KeyError:
        raise ValueError(f"execution rung {rung.id} refused: no follower {rung.follower!r} (sim.followers)") from None
    _REGISTRY[rung.name] = rung


_PLUGINS = Group("execution_rungs", register, lookup=lambda name: _REGISTRY.get(name))


def registry() -> Dict[str, ExecutionRung]:
    """{name: rung}: the built-in rungs, those added with ``register`` and the entry-point plug-ins."""
    _PLUGINS.ensure()
    return dict(_REGISTRY)


def get(name_or_id: str) -> ExecutionRung:
    """A rung by name (``capsule``) or id (``E1``); ``SimRefusal`` ``SIM-EXECUTION-RUNG`` otherwise."""
    _PLUGINS.ensure()
    for r in _REGISTRY.values():
        if name_or_id in (r.name, r.id):
            return r
    raise SimRefusal(UNKNOWN_RUNG, f"no execution rung {name_or_id!r}",
                     f"name one of {sorted(r.id + ' ' + r.name for r in _REGISTRY.values())}")


def for_body(body: str, follower: Optional[str] = None) -> ExecutionRung | None:
    """The rung a run of ``body`` under ``follower`` (default: the harness executor) is on (None: no registered rung,
    e.g. a plug-in body)."""
    from .followers import DEFAULT_FOLLOWER
    follower = follower or DEFAULT_FOLLOWER
    _PLUGINS.ensure()
    return next((r for r in _REGISTRY.values() if r.body == body and r.follower == follower), None)


register(ExecutionRung("E0", "point", "point", "harness",
                       ("method route", "harness executor", "point (ignores geometry)"),
                       "the route alone (global planning)", True))
register(ExecutionRung("E1", "capsule", "capsule", "harness",
                       ("method route", "harness executor", "capsule (stops at solids, gaps, drops)"),
                       "traversability", True))
register(ExecutionRung("E2", "capsule_follower", "capsule", "nav2_rpp",
                       ("method route", "Nav2 Regulated Pure Pursuit follower", "capsule"),
                       "avoidance and waypoint following", False))
register(ExecutionRung("E3", "go2", "go2", "harness",
                       ("method route", "harness executor", "Go2 walking policy (model_2298)", "Go2 joints"),
                       "the body and its walking policy", True))

__all__ = ["ExecutionRung", "UNKNOWN_RUNG", "for_body", "get", "register", "registry"]
