"""Robot bodies: what the simulator server runs as the robot (``--body NAME``, ``--body-config FILE``).

A body names, per backend, the name its backend's ``describe()["backend"]`` reports (``backend_names``). Records pair
only within one backend name (``score.pairing``: the loaded scene's backend), so every body has names of its own, and a
runner's start check accepts a body by them. Built-ins:

- ``go2``: the Unitree Go2 under the harness's walking policy (Isaac: ``isaac/backend.py``; CPU: the kinematic stand-in,
  ``kinematic.py``, whose ``--kinematic-world`` is a ``KinematicWorld`` spec);
- ``capsule``: the point carrier (``carrier/``) of O73, a collision-aware point with no robot in the simulator: its
  upright capsule walks ramps, kerbs and stairs and stops only at solids, gaps and drops. A refused move is the walk's
  stop, so it needs the depth stop off (``executor.safety_enabled`` false, ``--config``); its config is
  ``carrier/point-carrier.json`` unless ``--body-config`` names another (CPU: a ``BoxWorld`` spec). Every ``point``
  run before fw-26 ran it, under the backend names ``isaac_point``/``cpu_point``, which are retired
  (``RETIRED_BACKEND_NAMES``) so that no body reports them again;
- ``capsule_<shape>`` (go2, spot, anymal_c, humanoid_g1): the capsule in a robot's shape, its config the one
  rule's (``carrier/capsules.py``, fw-26 C phase 1);
- ``point``: owner decision D (fw-26): it ignores geometry and goes where it is told, to test a plan in isolation; the
  isolation point robot's motion core (``carrier/point.py``: through every solid, never refused, never falling) with
  its ground ray's window one step up and down, so it keeps the floor height and holds it over a void; its config
  ``carrier/point.json``; not a robot result;
- ``isolation_point``: global-planning isolation (``carrier/isolation.py``), as before fw-26: the same motion as the
  point, with the harness's odometry noise; kept so its records stay readable and runnable; on no execution rung.

A carrier body is ``carrier_body(...)``: a plug-in builds one the same way, and its backend reports the body's own
backend name (``build`` checks it).

A body declares the settings of the simulator configuration it needs (``sim_config_requires``); the server refuses
another value before any backend starts and records the body (name, backend name, label, requirements, config
identity) in run.json (``session.body``). A plug-in module registers more bodies with ``register(BodySpec(...))``
(``--plugin MODULE``, ``mapnav_eval.sim.plugins``), and an installed distribution adds a ``BodySpec`` as an entry
point of ``map2world.bodies`` (``mapnav_eval.extensions``), loaded on the registry's first use. A body's method-side
record (``body.json``, ``mapnav_runner.robots``) is in ``data/robots/bodies/<name>/``, or for a plug-in body in the
folder its spec names (``records``).
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, List, Mapping, Optional

from ..extensions import Group
from .carrier import capsules
from .carrier.carrier import LABEL as CARRIER_LABEL
from .carrier.isolation import LABEL as ISOLATION_LABEL
from .carrier.point import LABEL as POINT_LABEL
from .doors import DEFAULT_DOOR_POLICY
from .params import SimConfig

BACKENDS = ("isaac", "kinematic")
DEFAULT_SERVER_BODY = "go2"       # the body a simulator server runs unless --body names another (the spawn pre-check's)
# Backend names no body may report again: records pair by the backend name, and these name runs of a body whose name
# now means something else (fw-26: every point run before it ran O73's capsule; ``point`` now ignores geometry).
RETIRED_BACKEND_NAMES = {"isaac_point": "the point of O73 (Isaac), before fw-26: the capsule's behaviour",
                         "cpu_point": "the point of O73 (CPU), before fw-26: the capsule's behaviour"}


@dataclass(frozen=True)
class BodyRequest:
    """What the server knows of a run before any backend starts."""
    backend: str                              # "isaac" | "kinematic"
    sim_config: SimConfig
    config: Optional[dict] = None             # what the body's load_config returned (None: a body without a config)
    area_manifest: Optional[str] = None
    kinematic_world: Optional[str] = None
    eval_dir: Optional[str] = None
    backend_name: Optional[str] = None        # the name its backend reports: the body's, set by ``build``
    weather: Optional[object] = None          # the run's weather rung (``sim.weather.WeatherRung``; Isaac bodies only)
    barriers: Optional[object] = None         # its world's barriers (``sim.world.WorldBarriers``; Isaac bodies only)


def weather_kwargs(request: BodyRequest) -> dict:
    """``{"weather": rung}`` for an Isaac backend's constructor under a weather rung, else nothing (a run without one
    builds its backend with the base's arguments). The server checks that the built backend reports the rung
    (``describe()["weather"]``): a body that does not pass it on is refused, never run under today's light."""
    return {} if request.weather is None else {"weather": request.weather}


def barrier_kwargs(request: BodyRequest) -> dict:
    """``{"barriers": block}`` for an Isaac backend's constructor in a world with barriers (authored at load,
    ``sim.barriers``), else nothing (a world without them builds its backend with the base's arguments). The world
    driver checks that the built backend stands the block (``world.barriers_problem``): a body that does not pass it
    on is refused, never run without its barriers."""
    return {} if request.barriers is None else {"barriers": request.barriers}


def no_problems(request: BodyRequest) -> List[str]:
    return []


def no_identity(config: Optional[dict]) -> dict:
    return {}


@dataclass(frozen=True)
class BodySpec:
    """One robot body.

    - ``backend_names``: backend ("isaac" | "kinematic") -> the name its backend's ``describe()["backend"]`` reports;
      a body runs only on the backends it names;
    - ``build(request)``: the backend (``sim.backend.RobotBackend``), called once every check passed;
    - ``load_config(path)``: the body's config (``--body-config FILE``; ``None``: its default); a body without one
      refuses ``--body-config``;
    - ``problems(request)``: why the body cannot run this request (refused before any backend starts);
    - ``sim_config_requires``: settings of the simulator configuration the body needs, as dotted paths into
      ``SimConfig.as_dict()`` -> value (``{"executor.safety_enabled": False}``);
    - ``label``: what its results are when they are not a robot's;
    - ``identity(config)``: what identifies its config in run.json (path, sha256, parameters' sha256);
    - ``records``: the folder of its method-side record (``body.json`` and the records it cites,
      ``mapnav_runner.robots``) when that is not ``data/robots/bodies/<name>/``: a plug-in body ships its own;
    - ``door_policy``: the door policy its ``open_door`` runs (``sim.doors``; fw-27 (1)): ``oracle_door``, the
      placeholder, for every body until a learned policy replaces it for one; recorded in run.json."""
    name: str
    description: str
    backend_names: Mapping[str, str]
    build: Callable[[BodyRequest], Any]
    load_config: Optional[Callable[[Optional[str]], dict]] = None
    problems: Callable[[BodyRequest], List[str]] = no_problems
    sim_config_requires: Mapping[str, Any] = field(default_factory=dict)
    label: Optional[str] = None
    identity: Callable[[Optional[dict]], dict] = no_identity
    records: Optional[str] = None
    door_policy: str = DEFAULT_DOOR_POLICY       # its door policy (fw-27 (1), ``sim.doors``): the placeholder for all

    def record(self, request: BodyRequest) -> dict:
        """The body of a run, as run.json records it (``session.body``) and ``info`` reports it."""
        out = {"name": self.name, "backend_name": self.backend_names.get(request.backend),
               "sim_config_requires": dict(self.sim_config_requires), "door_policy": self.door_policy}
        if self.label:
            out["label"] = self.label
        ident = self.identity(request.config)
        if ident:
            out["config"] = ident
        return out


# ------------------------------------------------------------------------------------------------- the registry
_REGISTRY: Dict[str, BodySpec] = {}


def _setting(cfg: dict, dotted: str):
    node: Any = cfg
    for key in dotted.split("."):
        if not isinstance(node, dict) or key not in node:
            raise KeyError(dotted)
        node = node[key]
    return node


def spec_problems(spec: BodySpec, known: Mapping[str, BodySpec]) -> List[str]:
    """Why ``spec`` cannot be registered next to ``known`` (empty: it can)."""
    out = []
    if not isinstance(spec.name, str) or not spec.name or spec.name.strip() != spec.name:
        out.append("a body needs a name without surrounding blanks")
    if spec.name in known:
        out.append(f"a body named {spec.name!r} is already registered")
    if not str(spec.description or "").strip():
        out.append("a body needs a description")
    if not spec.backend_names or set(spec.backend_names) - set(BACKENDS):
        out.append(f"backend_names must map some of {BACKENDS} to names")
    taken = {n: b.name for b in known.values() for n in b.backend_names.values()}
    names = list(spec.backend_names.values())
    if len(set(names)) != len(names):
        out.append(f"backend names {names} repeat: each backend of a body reports its own")
    for n in names:
        if not isinstance(n, str) or not n:
            out.append("a backend name must be a non-empty string")
        elif n in taken:
            out.append(f"backend name {n!r} is body {taken[n]!r}'s: records pair by it, so every body has its own")
        elif n in RETIRED_BACKEND_NAMES:
            out.append(f"backend name {n!r} is retired ({RETIRED_BACKEND_NAMES[n]}): records pair by it")
    from . import doors
    if spec.door_policy not in doors.names():
        out.append(f"door_policy {spec.door_policy!r} is no door policy ({doors.names()})")
    defaults = SimConfig().as_dict()
    for dotted in spec.sim_config_requires:
        try:
            _setting(defaults, dotted)
        except KeyError:
            out.append(f"sim_config_requires: {dotted!r} is not a setting of the simulator configuration")
    return out


def register(spec: BodySpec) -> None:
    """Add a body to the registry (a plug-in module calls this when imported). Refused (ValueError): a name or a
    backend name already registered, and the other problems of ``spec_problems``."""
    problems = spec_problems(spec, _REGISTRY)
    if problems:
        raise ValueError(f"body {spec.name!r} refused: " + "; ".join(problems))
    _REGISTRY[spec.name] = spec


_PLUGINS = Group("bodies", register, lookup=lambda name: _REGISTRY.get(name))


def registry() -> Dict[str, BodySpec]:
    """Every body: the built-in ones, those registered with ``register`` and the ``map2world.bodies`` plug-ins."""
    _PLUGINS.ensure()
    return dict(_REGISTRY)


def get(name: str) -> BodySpec:
    _PLUGINS.ensure()
    if name not in _REGISTRY:
        raise KeyError(f"unknown body {name!r} (known: {sorted(_REGISTRY)})")
    return _REGISTRY[name]


def backend_name(body: str, backend: str) -> str:
    """The name a body's backend reports (what a runner's start check accepts); KeyError for a backend it lacks."""
    spec = get(body)
    if backend not in spec.backend_names:
        raise KeyError(f"body {body!r} does not run on the {backend!r} backend "
                       f"(it runs on {sorted(spec.backend_names)})")
    return spec.backend_names[backend]


def load_body_config(spec: BodySpec, path: Optional[str]) -> Optional[dict]:
    """The body's config (``--body-config``; None: its default). ValueError, with the reason, when refused."""
    if spec.load_config is None:
        if path:
            raise ValueError(f"body {spec.name!r} takes no --body-config")
        return None
    try:
        return spec.load_config(path)
    except (OSError, ValueError, TypeError, KeyError) as exc:
        raise ValueError(f"--body-config {path or '(the default)'}: {type(exc).__name__}: {exc}") from exc


def requirement_problems(spec: BodySpec, sim_config: SimConfig) -> List[str]:
    """Settings of ``sim_config`` that differ from what the body needs."""
    cfg = sim_config.as_dict()
    out = []
    for dotted, want in spec.sim_config_requires.items():
        got = _setting(cfg, dotted)
        if got != want:
            out.append(f"it needs {dotted} = {want!r} in the simulator configuration (--config), not {got!r}")
    return out


def request_problems(spec: BodySpec, request: BodyRequest) -> List[str]:
    """Every reason the server refuses ``request`` for this body (empty: it may build the backend)."""
    if request.backend not in spec.backend_names:
        return [f"it does not run on the {request.backend!r} backend (it runs on {sorted(spec.backend_names)})"]
    return requirement_problems(spec, request.sim_config) + list(spec.problems(request))


def build(spec: BodySpec, request: BodyRequest):
    """The backend, checked to report the backend name the body declares (given to ``spec.build`` in the request's
    ``backend_name``, so a carrier backend reports its body's own)."""
    from dataclasses import replace
    want = spec.backend_names[request.backend]
    backend = spec.build(replace(request, backend_name=want))
    got = backend.describe().get("backend")
    if got != want:
        raise RuntimeError(f"body {spec.name!r}: its {request.backend} backend reports {got!r}, the body declares "
                           f"{want!r}")
    return backend


# ------------------------------------------------------------------------------------------------- the built-ins
def _build_go2(r: BodyRequest):
    if r.backend == "kinematic":
        import json
        from .kinematic import Box, KinematicBackend, KinematicWorld, Surface
        if not r.kinematic_world:
            return KinematicBackend(KinematicWorld())
        spec = json.loads(Path(r.kinematic_world).read_text())
        world = KinematicWorld([Box(**b) for b in spec.get("boxes", [])], spec.get("step_height_m", 0.2),
                               [Surface(**sf) for sf in spec.get("surfaces", [])], spec.get("ground_z", 0.0))
        return KinematicBackend(world)
    from .isaac.backend import IsaacGo2Backend             # starts the SimulationApp
    return IsaacGo2Backend(area_manifest=r.area_manifest, cameras=r.sim_config.cameras,
                           sensors=r.sim_config.rig.sensors, **weather_kwargs(r), **barrier_kwargs(r))


def _carrier_identity(config: Optional[dict]) -> dict:
    if config is None:
        return {}
    return {"path": config["path"], "sha256": config["sha256"], "params_sha256": config["params"].sha256()}


def _carrier_problems(r: BodyRequest) -> List[str]:
    from .carrier.config import executor_problems
    out = []
    wrong = executor_problems(r.config["params"], r.sim_config)
    if wrong:
        out.append("the carrier does not fit the shared executor: " + "; ".join(wrong))
    if r.backend == "kinematic" and not r.kinematic_world:
        out.append("the CPU carrier needs --kinematic-world (a BoxWorld spec)")
    return out


def _requires_carrier() -> Dict[str, Any]:
    # Its refused move is the walk's stop (O73), and its odometer reads the true motion (owner decision O76).
    return {"executor.safety_enabled": False, "odom_noise.enabled": False}


def carrier_body(name: str, description: str, *, config: str, records: Optional[str] = None,
                 backend_names: Optional[Mapping[str, str]] = None) -> BodySpec:
    """A carrier body: O73's motion core under ``config`` (a ``mapnav_harness.carrier/1`` file, the default of its
    ``--body-config``), its backends reporting ``backend_names`` (default ``isaac_<name>``, ``cpu_<name>``: the name
    ``build`` gives it), its method-side record in ``records``. A plug-in carrier body is made the same way."""

    def load(path: Optional[str]) -> dict:
        from .carrier.config import load_config
        return load_config(path or config)

    names = dict(backend_names or capsules.backend_names(name))
    return BodySpec(name=name, description=description, backend_names=names,
                    build=_build_carrier, load_config=load, problems=_carrier_problems, identity=_carrier_identity,
                    sim_config_requires=_requires_carrier(), label=CARRIER_LABEL, records=records)


def _build_carrier(r: BodyRequest):
    from .carrier.config import LOG_NAME, build_backend, log_config
    log_path = None if r.eval_dir is None else str(Path(r.eval_dir) / LOG_NAME)
    log_config(r.config, log_path)
    return build_backend(r, r.config, log_path, backend_name=r.backend_name)


def _load_isolation(path: Optional[str]) -> dict:
    from .carrier.isolation import load_config
    return load_config(path)


def _load_point(path: Optional[str]) -> dict:
    from .carrier.point import load_config
    return load_config(path)


def _build_point(r: BodyRequest):
    from .carrier.point import LOG_NAME, log_config
    log_path = None if r.eval_dir is None else str(Path(r.eval_dir) / LOG_NAME)
    log_config(r.config, log_path)
    params = r.config["params"]
    if r.backend == "kinematic":
        from .carrier.point import CpuPointBackend
        return CpuPointBackend.from_spec_file(r.kinematic_world, params, log_path=log_path,
                                              backend_name=r.backend_name)
    from .carrier.point import IsaacPointBackend               # starts the SimulationApp
    return IsaacPointBackend(carrier=params, log_path=log_path, area_manifest=r.area_manifest,
                             cameras=r.sim_config.cameras, backend_name=r.backend_name, **weather_kwargs(r),
                             **barrier_kwargs(r))


def _build_isolation(r: BodyRequest):
    from .carrier.isolation import LOG_NAME, log_config
    log_path = None if r.eval_dir is None else str(Path(r.eval_dir) / LOG_NAME)
    log_config(r.config, log_path)
    params = r.config["params"]
    if r.backend == "kinematic":
        from .carrier.isolation import CpuIsolationBackend
        return CpuIsolationBackend.from_spec_file(r.kinematic_world, params, log_path=log_path,
                                                  backend_name=r.backend_name)
    from .carrier.isolation import IsaacIsolationBackend      # starts the SimulationApp
    return IsaacIsolationBackend(carrier=params, log_path=log_path, area_manifest=r.area_manifest,
                                 cameras=r.sim_config.cameras, backend_name=r.backend_name, **weather_kwargs(r),
                                 **barrier_kwargs(r))


register(BodySpec(
    name="go2", description="the Unitree Go2 under the harness's walking policy (Isaac); the kinematic stand-in (CPU)",
    backend_names={"isaac": "isaac_go2", "kinematic": "kinematic"}, build=_build_go2))

register(carrier_body(
    capsules.DEFAULT_BODY, "the capsule (O73's point carrier, fw-26): a collision-aware point with no robot in the "
    "simulator, which walks ramps, kerbs and stairs; only solids, gaps and drops stop it",
    config=str(capsules.DEFAULT_CONFIG), records=str(capsules.BODIES_DIR / capsules.DEFAULT_BODY)))

for _body in capsules.shaped_bodies():
    register(carrier_body(
        _body, f"the capsule in the BIM corpus's {_body[len(capsules.PREFIX):]} shape ({capsules.RULE}, fw-26)",
        config=str(capsules.BODIES_DIR / _body / capsules.CONFIG_NAME), records=str(capsules.BODIES_DIR / _body)))

register(BodySpec(
    name="point", description="the point (owner decision D, fw-26): it ignores geometry and goes where it is told, to "
    "test a plan in isolation (the isolation point robot's motion in a one-step window)",
    backend_names={"isaac": "isaac_free_point", "kinematic": "cpu_free_point"}, build=_build_point,
    load_config=_load_point,
    problems=_carrier_problems, identity=_carrier_identity, sim_config_requires=_requires_carrier(),
    label=POINT_LABEL, records=str(capsules.BODIES_DIR / "point")))

register(BodySpec(
    name="isolation_point", description="global-planning isolation: the point carrier passing through obstacles",
    backend_names={"isaac": "isaac_isolation_point", "kinematic": "cpu_isolation_point"}, build=_build_isolation,
    load_config=_load_isolation, problems=_carrier_problems, identity=_carrier_identity,
    sim_config_requires={"executor.safety_enabled": False}, label=ISOLATION_LABEL))

__all__ = ["BACKENDS", "DEFAULT_SERVER_BODY", "RETIRED_BACKEND_NAMES", "BodyRequest", "BodySpec", "backend_name",
           "build", "carrier_body", "get",
           "load_body_config", "register", "registry", "request_problems", "requirement_problems", "spec_problems"]
