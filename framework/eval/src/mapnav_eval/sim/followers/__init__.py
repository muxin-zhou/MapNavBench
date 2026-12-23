"""Followers: the lower layer between a method's motion request and the robot's velocity commands.

A follower turns a motion request (a turn, a straight walk, a waypoint path in the odometry frame) into the robot's
velocity commands. Every follower runs inside the simulator process (``FollowerSim``, ``sim.py``) under the harness's
shared rules: the same odometry, the same stop-only safety layer, the same stuck, fell and rescue rules, the same
episode caps and the same out-of-area rule. A follower never sees the true pose.

The default, ``harness``, is the harness executor itself (``BackendSim``'s own turn and walk): selecting it changes
nothing. Any other follower is diagnostic only (owner decision 2026-10-19): a comparison run refuses it (the server and
``FollowerSim``), and a run with it names the follower, its resolved constants and the sha256 of its code in run.json
and in the run rules, so its records never pair with records of another lower layer.

Built-ins (``builtin.py``): ``harness``; ``navverse_waypoint``, NavVerse's shared WaypointFollower (``navverse.py``,
Apache-2.0); ``nav2_rpp``, Nav2's Regulated Pure Pursuit with its SimpleGoalChecker (``nav2_rpp.py``, Apache-2.0 and
BSD-3-Clause). A plug-in module registers more with ``register(FollowerSpec(...))`` when it is imported; the server
imports it with ``--plugin MODULE`` (``mapnav_eval.sim.plugins``); an installed distribution adds a ``FollowerSpec``
as an entry point of ``map2world.followers`` (``mapnav_eval.extensions``), loaded on the registry's first use.
``register`` refuses a duplicate name and a constant without a source.

Constants are never per scene or per map: each comes from the shared executor's limits, a published default, or a
measurement on the robot with its record kept (``framework/eval/records/followers/``). ``list_followers()`` lists every value
with its source.
"""
from __future__ import annotations

import hashlib
import importlib
import importlib.util
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Callable, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

from ...extensions import Group
from ...provenance import file_sha256
from ..params import ExecutorParams

DEFAULT_FOLLOWER = "harness"
KINDS = ("primitive", "waypoint", "path")     # the harness executor | NavVerse's waypoint law | a path tracker
# The control period of every harness backend (KinematicBackend.control_dt; Isaac: physics 0.005 s x decimation 4,
# RobotConfig): a follower is built once with it before the backend starts, so a bad constant is refused at start-up.
CHECK_CONTROL_DT_S = 0.02
CORE_MODULES = (__name__, __name__ + ".pieces", __name__ + ".sim")   # in every follower's code identity


class Follower(Protocol):
    """What ``FollowerSim`` drives, one control period per ``update``."""
    arrived_at_goal: bool
    current_wp_idx: int                # targets passed so far
    last_event: Optional[str]          # "reached_goal" | "reached_waypoint" | None (an optional ``failed``: stuck)

    def update(self, base_xy: Sequence[float], base_yaw: float, targets: np.ndarray) -> Tuple[float, float, float]:
        """The command (vx, vy, wz) in the body frame at the odometry pose; ``targets`` rows (x, y, yaw | NO_YAW) in
        the odometry frame."""


def one_piece(start_xy, pts: np.ndarray, constants: Dict[str, Any]) -> List[Tuple[int, int]]:
    """The whole path in one piece (a law with no assumption about the path's shape)."""
    return [(0, len(pts))]


def always_unicycle(constants: Dict[str, Any]) -> bool:
    return True


def same_constants(constants: Dict[str, Any]) -> Dict[str, Any]:
    return dict(constants)


@dataclass(frozen=True)
class FollowerSpec:
    """One follower: its constants with their sources, how to build it, and the hooks ``FollowerSim`` calls.

    - ``kind``: "primitive" (the harness executor; only the default), "waypoint" (NavVerse's waypoint law) or "path"
      (a path tracker: the final heading goes to the tracker with the last waypoint);
    - ``defaults``: constant -> value, or a function of the shared ``ExecutorParams`` (a limit taken from the
      executor); ``sources``: constant -> where its value comes from (every constant has one);
    - ``origin``: the code's provenance and licence; ``modules``: the modules its code lives in, whose files' sha256
      a run records (with ``CORE_MODULES``);
    - ``build(constants, control_dt_s)``: a fresh follower for one tracking run;
    - ``pieces(start_xy, waypoints, constants)``: the pieces [(begin, end), ...] a path is followed in, one after
      another, each from where the last ended (``pieces.py``); default: one piece;
    - ``unicycle(constants)``: a waypoint follower that commands no sideways motion reaches the last point first and
      then turns in place to a requested final heading;
    - ``turn_in_place(constants)``: the constants of a turn in place (one target at the robot's own position)."""
    name: str
    kind: str
    description: str
    defaults: Mapping[str, Any]
    sources: Mapping[str, str]
    origin: str
    build: Optional[Callable[[Dict[str, Any], float], Follower]] = None
    pieces: Callable[[Any, np.ndarray, Dict[str, Any]], List[Tuple[int, int]]] = one_piece
    unicycle: Callable[[Dict[str, Any]], bool] = always_unicycle
    turn_in_place: Callable[[Dict[str, Any]], Dict[str, Any]] = same_constants
    modules: Tuple[str, ...] = ()

    def resolve(self, executor: ExecutorParams, overrides: Mapping[str, Any]) -> Dict[str, Any]:
        """The constants of one run: each default (evaluated on the executor's limits), then the overrides."""
        out = {k: (v(executor) if callable(v) else v) for k, v in self.defaults.items()}
        out.update(overrides)
        return out

    def describe(self, executor: Optional[ExecutorParams] = None) -> dict:
        values = self.resolve(executor or ExecutorParams(), {})
        return {"name": self.name, "kind": self.kind, "description": self.description, "origin": self.origin,
                "constants": {k: {"value": _jsonable(values[k]), "source": self.sources[k]} for k in values}}


def _jsonable(v):
    if isinstance(v, (list, tuple)):
        return [float(x) for x in v]
    return v


# ------------------------------------------------------------------------------------------------- the registry
_REGISTRY: Dict[str, FollowerSpec] = {}


def spec_problems(spec: FollowerSpec, known: Mapping[str, FollowerSpec]) -> List[str]:
    """Why ``spec`` cannot be registered next to ``known`` (empty: it can)."""
    out = []
    if not isinstance(spec.name, str) or not spec.name or spec.name.strip() != spec.name:
        out.append("a follower needs a name without surrounding blanks")
    if spec.name in known:
        out.append(f"a follower named {spec.name!r} is already registered")
    if spec.kind not in KINDS:
        out.append(f"kind {spec.kind!r} is not one of {KINDS}")
    if spec.kind == "primitive" and spec.name != DEFAULT_FOLLOWER:
        out.append(f"kind 'primitive' is the harness executor itself, the default follower {DEFAULT_FOLLOWER!r}")
    if spec.kind != "primitive" and spec.build is None:
        out.append("a follower other than the harness executor needs a build function")
    if not str(spec.description or "").strip():
        out.append("a follower needs a description")
    if not str(spec.origin or "").strip():
        out.append("a follower needs its origin (code provenance and licence)")
    unsourced = sorted(k for k in spec.defaults if not str(spec.sources.get(k) or "").strip())
    if unsourced:
        out.append(f"constants without a source: {unsourced}")
    stray = sorted(set(spec.sources) - set(spec.defaults))
    if stray:
        out.append(f"sources of constants it does not have: {stray}")
    for module in spec.modules:
        try:
            found = importlib.util.find_spec(module) is not None
        except (ImportError, ValueError):
            found = False
        if not found:
            out.append(f"module {module!r} of its code identity is not importable")
    return out


def register(spec: FollowerSpec) -> None:
    """Add a follower to the registry (a plug-in module calls this when imported). Refused (ValueError): a name
    already registered, a constant without a source, and the other problems of ``spec_problems``."""
    problems = spec_problems(spec, _REGISTRY)
    if problems:
        raise ValueError(f"follower {spec.name!r} refused: " + "; ".join(problems))
    _REGISTRY[spec.name] = spec


_PLUGINS = Group("followers", register, lookup=lambda name: _REGISTRY.get(name))


def get(name: str) -> FollowerSpec:
    _PLUGINS.ensure()
    if name not in _REGISTRY:
        raise KeyError(f"unknown follower {name!r} (known: {sorted(_REGISTRY)})")
    return _REGISTRY[name]


def list_followers(executor: Optional[ExecutorParams] = None) -> List[dict]:
    """Every follower with its constants (evaluated on ``executor``, default the shared executor) and their sources."""
    _PLUGINS.ensure()
    return [_REGISTRY[n].describe(executor) for n in sorted(_REGISTRY)]


# ------------------------------------------------------------------------------------------------- one run's choice
@dataclass(frozen=True)
class FollowerConfig:
    """The follower a simulator runs: a registry name, overrides of its constants, and whether the plain ``turn`` /
    ``walk`` / ``turn_to`` / ``follow_segments`` calls go through it too (``route_primitives``; otherwise only
    ``follow_path`` does)."""
    name: str = DEFAULT_FOLLOWER
    params: Mapping[str, Any] = field(default_factory=dict)
    route_primitives: bool = False

    def __post_init__(self):
        _PLUGINS.ensure()
        spec = get(self.name) if self.name in _REGISTRY else None
        if spec is None:
            raise ValueError(f"unknown follower {self.name!r} (known: {sorted(_REGISTRY)})")
        unknown = set(self.params) - set(spec.defaults)
        if unknown:
            raise ValueError(f"follower {self.name!r} has no constants {sorted(unknown)} "
                             f"(it has {sorted(spec.defaults)})")
        if spec.kind == "primitive" and self.route_primitives:
            raise ValueError("the harness follower IS the primitives: route_primitives applies to other followers")
        object.__setattr__(self, "params", dict(self.params))

    @property
    def is_default(self) -> bool:
        """The plain harness run: nothing replaced, nothing added to the run rules."""
        return self.name == DEFAULT_FOLLOWER and not self.params and not self.route_primitives

    def as_dict(self) -> dict:
        return {"name": self.name, "params": dict(sorted(self.params.items())),
                "route_primitives": self.route_primitives}

    def sha256(self) -> str:
        return hashlib.sha256(json.dumps(self.as_dict(), sort_keys=True).encode()).hexdigest()

    @classmethod
    def from_dict(cls, d: Optional[Mapping]) -> "FollowerConfig":
        d = dict(d or {})
        unknown = set(d) - {"name", "params", "route_primitives"}
        if unknown:
            raise ValueError(f"unknown follower config keys {sorted(unknown)}")
        return cls(name=d.get("name", DEFAULT_FOLLOWER), params=dict(d.get("params") or {}),
                   route_primitives=bool(d.get("route_primitives", False)))

    @classmethod
    def from_args(cls, name: Optional[str], params_json: Optional[str], route_primitives: bool) -> "FollowerConfig":
        """The server's ``--follower NAME --follower-params JSON --route-primitives`` (ValueError when refused)."""
        params = json.loads(params_json) if params_json else {}
        if not isinstance(params, dict):
            raise ValueError("--follower-params must be a JSON object")
        return cls(name=name or DEFAULT_FOLLOWER, params=params, route_primitives=bool(route_primitives))


def resolved(cfg: FollowerConfig, executor: ExecutorParams) -> dict:
    """The follower config of a run with every constant resolved (what run.json and the run rules record)."""
    spec = get(cfg.name)
    return {**cfg.as_dict(), "kind": spec.kind,
            "constants": {k: _jsonable(v) for k, v in sorted(spec.resolve(executor, cfg.params).items())}}


def check(cfg: FollowerConfig, executor: ExecutorParams, control_dt_s: float = CHECK_CONTROL_DT_S) -> None:
    """Build the follower once with its resolved constants, so a constant its law refuses (a value, not a name) is
    refused before any backend starts (ValueError)."""
    spec = get(cfg.name)
    if spec.build is None:
        return
    try:
        spec.build(spec.resolve(executor, cfg.params), float(control_dt_s))
    except (ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"follower {cfg.name!r} refuses its constants: {type(exc).__name__}: {exc}") from exc


def _module_sha256(module: str) -> Optional[str]:
    mod = sys.modules.get(module) or importlib.import_module(module)
    path = getattr(mod, "__file__", None)
    return None if not path else file_sha256(path)


def code_identity(spec: FollowerSpec) -> dict:
    """The follower code a run used: the sha256 of the files of the core modules, of the module its build function
    lives in (a plug-in's own module) and of the spec's modules."""
    own = (spec.build.__module__,) if spec.build is not None and getattr(spec.build, "__module__", None) else ()
    names = list(dict.fromkeys(CORE_MODULES + own + tuple(spec.modules)))
    return {"sha256": {m: _module_sha256(m) for m in names}}


from . import builtin  # noqa: E402,F401  (registers the built-in followers)

__all__ = ["CHECK_CONTROL_DT_S", "CORE_MODULES", "DEFAULT_FOLLOWER", "KINDS", "Follower", "FollowerConfig",
           "FollowerSpec", "always_unicycle", "check", "code_identity", "get", "list_followers", "one_piece",
           "register", "resolved", "same_constants", "spec_problems"]
