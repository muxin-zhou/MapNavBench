"""The simulator backends by name, each with its capability flags (``sim.capabilities``), and the version plan.

A backend is one simulator release with its own guarantees: ``isaac51`` (Isaac Sim 5.1, the GPU) and ``kinematic``
(the CPU stand-in, ``sim.kinematic``). Each has a ``family`` ("isaac" | "kinematic"): what a robot body builds on
(``sim.bodies``), and what ``--backend`` took before backends had names, so ``isaac`` still names the family's current
release (``LEGACY_NAMES``). The server records the backend's name in the loaded identity (``sim_backend``), and pairing
compares it (``score.episode.scene_of``): a release after ``FIRST_RELEASES`` never pools with them, while records made
before backends had names read as their family's first release.

Flags hold per (backend, body): a body keeps only the flags measured on it (``body_limits``, ``capabilities_for``).

Version plan (the one place it is written): the RSS runs stay on Isaac Sim 5.1. An ``isaac62`` backend (Isaac Sim
6.2, Isaac Lab 3.0, the Newton physics backend, quaternions xyzw instead of wxyz) is added after the deadline, and is
admitted only when it passes replay contract L0 and L1 (``tests/test_replay_contract.py``), a cold-against-warm check,
and L2 against the CPU world within a measured, recorded band. Until then it is not registered here.

``register`` adds a backend (a plug-in module, ``sim.plugins``; or an installed distribution's ``BackendSpec``, an entry
point of ``map2world.sim_backends``, ``mapnav_eval.extensions``, installed on the registry's first use); ``get``
resolves a name, legacy names included.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from typing import Dict, Mapping, Optional

from .bodies import BACKENDS as FAMILIES        # what bodies build on
from ..extensions import Group
from .capabilities import MEASURED_ON_GPU, Capabilities, SimRefusal, require
from .carrier import capsules

UNKNOWN_BACKEND = "SIM-BACKEND"
FIRST_RELEASES = ("isaac51", "kinematic")       # what every record before backends had names ran: they pair as one


@dataclass(frozen=True)
class BackendSpec:
    """One backend: its ``name``, the ``family`` its bodies build on, the simulator ``release`` it runs (None: no
    simulator), whether its server takes the GPU lock, its ``capabilities``, and ``body_limits``: body name -> the
    flags that body was measured to keep (a body not listed keeps all of ``capabilities``)."""
    name: str
    family: str
    release: str | None
    gpu: bool
    capabilities: Capabilities
    summary: str
    body_limits: Mapping[str, Capabilities] = field(default_factory=dict)

    def capabilities_for(self, body: Optional[str]) -> Capabilities:
        """The flags a run of ``body`` on this backend has (``None``: the backend's own)."""
        limit = self.body_limits.get(body) if body is not None else None
        return self.capabilities if limit is None else self.capabilities.meet(limit)

    def record(self, body: Optional[str] = None) -> dict:
        """The backend as run.json and ``info`` record it (``session.backend``): its flags for ``body``."""
        return {"name": self.name, "family": self.family, "release": self.release,
                "capabilities": self.capabilities_for(body).as_dict()}

    def require(self, needs: Mapping[str, object], *, why: str, body: Optional[str] = None) -> None:
        where = self.name if body is None else f"{self.name} (body {body})"
        require(where, self.capabilities_for(body), needs, why=why)


_REGISTRY: Dict[str, BackendSpec] = {}
LEGACY_NAMES = {"isaac": "isaac51"}     # --backend before backends had names: the family's current release


def register(spec: BackendSpec) -> None:
    """Add a backend. Refused (ValueError): a name already taken (legacy names included) or an unknown family."""
    if spec.name in _REGISTRY or spec.name in LEGACY_NAMES:
        raise ValueError(f"backend {spec.name!r} refused: the name is taken")
    if spec.family not in FAMILIES:
        raise ValueError(f"backend {spec.name!r} refused: family {spec.family!r} is not one of {FAMILIES}")
    _REGISTRY[spec.name] = spec


_PLUGINS = Group("sim_backends", register, lookup=lambda name: _REGISTRY.get(name))


def registry() -> Dict[str, BackendSpec]:
    _PLUGINS.ensure()
    return dict(_REGISTRY)


def names() -> list:
    """Every name ``--backend`` takes: the registered backends and the legacy names."""
    _PLUGINS.ensure()
    return sorted(set(_REGISTRY) | set(LEGACY_NAMES))


def get(name: str) -> BackendSpec:
    """The backend ``name`` names (a legacy name resolves to its release); ``SimRefusal`` ``SIM-BACKEND`` otherwise."""
    _PLUGINS.ensure()
    resolved = LEGACY_NAMES.get(name, name)
    if resolved not in _REGISTRY:
        raise SimRefusal(UNKNOWN_BACKEND, f"no simulator backend {name!r}",
                         f"name one of {names()}, or import the plug-in that registers it (--plugin)")
    return _REGISTRY[resolved]


# Flags as measured: the kinematic world's by tests/test_replay_contract.py. On the CPU carrier bodies
# (``CARRIER_BODIES``: the capsules, point, isolation_point) L0 is measured cold only: it has no exact state (no L1), and
# its describe() carries the carrier's
# move counts, which build up across resets (no warm reset). Isaac 5.1 replay is not measured offline
# (rendering may differ with batch composition), and its warm reuse and world layers are not admitted yet, so those
# flags stay off; one process serves one episode there (owner decision Q13). Sensor kinds (``sim.sensors``): the
# kinematic world's Go2 stand-in casts a planar lidar (``KinematicBackend.read_sensor``, tests/test_sensors.py); the CPU
# point carrier renders cameras only; Isaac 5.1 maps every camera data type (``isaac.sensors``: attached with the
# camera, read after render_many's stamp check) but only rgb and depth are measured there. Before a data type joins
# isaac51's flag, measure that its annotator delivers the frame the camera_params stamp names, and its RTX lidar's cost
# per step, so neither is claimed yet. ``world_stages`` (P26 part B) is no replay property: isaac51 opens whatever stage
# its --area-manifest names and hashes it at load (``IsaacGo2Backend.__init__``, ``provenance.loaded_identity``), so a
# stage rung is that manifest and the WorldDriver checks the loaded identity against the rung's pin; the kinematic
# world has no stage to load (a box world), so it refuses stage rungs. Not yet run on a GPU (KNOWN_GAPS).
# ``world_doors`` (a world rung's door states, ``sim.world.WorldDoors``, applied by the door slot at every reset through
# the backend's door opener): measured on the CPU carrier bodies' box world (tests/test_replay_contract.py: an open
# door's solids gone at every reset, a shut one solid and never opened by the policy); the Go2's CPU stand-in has no door
# opener, so it keeps the flag off. isaac51 opens a door through the session layer (``sim.doors.UsdSessionDoors``,
# measured on Isaac Sim 5.1 by the stage smoke, 2026-11-11, at an ``open_door``), and a world's doors at reset on a
# building floor by its GPU check (ctr's doors worlds, 2026-11-23): its flag follows that check's record
# (``capabilities.MEASURED_ON_GPU``). ``world_barriers`` (a world's slabs, ``sim.barriers``: authored at load on an Isaac
# stage) is claimed by isaac51 only by its GPU check's record, on the carrier bodies, whose point checks every slab
# against PhysX's queries at load (``barriers.self_check``); the Go2 walks by its policy, unmeasured against a slab, so
# its limit keeps the flag off. No CPU world stands a slab (docs/KNOWN_GAPS.md): the kinematic backend lacks the flag.
ISAAC51 = Capabilities(followers=True, sensor_kinds=frozenset({"rgb", "depth"}), world_stages=True,
                       world_doors=("isaac51", "world_doors") in MEASURED_ON_GPU,
                       world_barriers=("isaac51", "world_barriers") in MEASURED_ON_GPU)
CARRIER_BODIES = ("capsule", *capsules.shaped_bodies(), "point", "isolation_point")
register(BackendSpec(
    name="isaac51", family="isaac", release="Isaac Sim 5.1", gpu=True,
    capabilities=ISAAC51, body_limits={"go2": replace(ISAAC51, world_barriers=False)},   # the Go2: no slab measured
    summary="Isaac Sim 5.1 on the GPU: the Go2 and its walking policy, the capsules, the point, the isolation point"))
KINEMATIC = Capabilities(deterministic_replay=True, warm_reset=True, followers=True,
                         sensor_kinds=frozenset({"rgb", "depth", "lidar"}), restores_velocities=True, world_events=True,
                         world_doors=True)
register(BackendSpec(
    name="kinematic", family="kinematic", release=None, gpu=False,
    capabilities=KINEMATIC,
    body_limits={**{body: Capabilities(deterministic_replay=True, followers=True,
                                       sensor_kinds=frozenset({"rgb", "depth"}), world_events=True, world_doors=True)
                    for body in CARRIER_BODIES},
                 "go2": replace(KINEMATIC, world_doors=False)},        # the Go2's CPU stand-in: no door opener
    summary="the CPU stand-in (sim.kinematic, sim.carrier's box world): for tests and diagnostic runs, never a "
            "reported result"))

__all__ = ["BackendSpec", "CARRIER_BODIES", "FAMILIES", "FIRST_RELEASES", "ISAAC51", "LEGACY_NAMES", "UNKNOWN_BACKEND", "get",
           "names", "register", "registry"]
