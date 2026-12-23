"""The isolation point robot: an ideal point that executes any route the method chooses (``--body isolation_point``).

It exists only to test the global planning in isolation (owner decision 2026-10-19): it passes through obstacles,
follows the ground over any step or drop and never falls, so no execution failure can hide or excuse a planning
decision. It is NOT a robot result; its config, its backend's ``describe()`` and its eval-side log carry ``LABEL``.

- The motion core is the point carrier's ``Carrier`` with its one increment replaced (``GhostCarrier``): one downward
  ray at the candidate position, from ``max_step_up_m`` above the height to ``max_step_down_m`` below it, and nothing
  else asked of the scene. Where the ray finds nothing, its height holds and it goes on (``ground_held``).
- Its parameters are in ``isolation-point.json``: the point carrier's speeds and camera height, with ``max_step_down_m``
  3.0 and ``max_step_up_m`` the window its ray has always had.
- The backends are the carrier's with that one change. The Isaac one keeps the real PhysX world for its self-checks
  (the probe, the query conventions, the ground under the start registering as a collider), and the harness keeps its
  spawn rule and stance check.
- It needs the shared executor's depth stop off (``executor.safety_enabled`` false), as the point does: it would stop a
  walk at an obstacle or a staircase ahead. The server refuses the body otherwise (``sim.bodies``).
  ``carrier-simconfig.json`` (next to this file) is the default simulator configuration with only that setting
  changed: pass it with ``--config``.

What it still cannot do: it follows rises up to ``max_step_up_m`` only (a taller rise it passes beneath, at the lower
level), and it has no lift. The method is unchanged.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from .boxworld import BoxWorld
from .carrier import REACH, Carrier, CarrierError, CarrierParams, Move, Pose, describe_params
from .config import log_config as carrier_log_config
from .cpu_backend import CpuCarrierBackend
from .isaac_backend import IsaacCarrierBackend
from ...paths import resource

LABEL = ("global-planning isolation: an ideal point robot that passes through obstacles, follows the ground over any "
         "step or drop and never falls, so it executes any route the method chooses; not a robot result")
KIND = "isolation_point"
CONFIG_SCHEMA = "mapnav_harness.isolation_point/1"
DEFAULT_CONFIG = resource(__package__, "isolation-point.json")
LOG_NAME = "isolation_point.jsonl"


class GhostCarrier(Carrier):
    """The motion core with no obstacles: only its ground ray asks the scene anything."""

    def __init__(self, params: CarrierParams, world, sink=None):
        super().__init__(params, world, sink=sink)
        self.stats["ground_held"] = 0

    def _ground_under(self, x: float, y: float, h: float) -> Optional[float]:
        p = self.p
        found = self.world.ray_down(float(x), float(y), float(h) + p.max_step_up_m,
                                    p.max_step_up_m + p.max_step_down_m + REACH)
        return None if found is None else found.z

    def place(self, x: float, y: float, yaw: float, z_ground: float) -> dict:
        z = self._ground_under(x, y, z_ground)
        if z is None:
            raise CarrierError("no ground under the start")
        return self._placed(Pose(float(x), float(y), float(yaw), z))

    def _advance(self, cur: Pose, dx: float, dy: float) -> Move:
        x, y = cur.x + dx, cur.y + dy
        ground = self._ground_under(x, y, cur.h)
        self.stats["ground_held"] += int(ground is None)
        return Move(x, y, cur.h if ground is None else ground)


def describe_isolation(params: CarrierParams, carrier: Carrier, kind: str = KIND, label: str = LABEL) -> dict:
    return describe_params(params) | {"kind": kind, "label": label, "stats": dict(carrier.stats)}


def load_config(path=None) -> dict:
    """The isolation config at ``path`` (default ``isolation-point.json``): its parameters, sha256 and resolved path.
    Raises ValueError on a wrong schema, a wrong label, or parameters that do not match their ``params_sha256``."""
    path = DEFAULT_CONFIG if path is None else Path(path)
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"not a {CONFIG_SCHEMA} file")
    if value.get("label") != LABEL:
        raise ValueError("the configuration's label is not the isolation point robot's label")
    params = CarrierParams.from_dict(value["params"])
    if value.get("params_sha256") != params.sha256():
        raise ValueError("params_sha256 does not match the parameters")
    return {"params": params, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(Path(path).resolve())}


def log_config(config: dict, log_path: Optional[str]) -> None:
    """The first line of the eval-side log: which config and parameters this server runs, with the label."""
    carrier_log_config(config, log_path, op="isolation_config", label=LABEL)


class IsaacIsolationBackend(IsaacCarrierBackend):
    """``IsaacCarrierBackend`` whose carrier passes through obstacles; its self-checks keep the real PhysX world."""
    BACKEND_NAME = "isaac_isolation_point"
    LOCOMOTION_KIND, LOCOMOTION_LABEL = KIND, LABEL      # what describe() and loaded_identity() name (the point: its own)

    def _carrier_init(self, params: CarrierParams, world, log_path: Optional[str]) -> None:
        super()._carrier_init(params, world, log_path)
        self.carrier = GhostCarrier(params, world, self.carrier_log.carrier_record)
        self.carrier_log.pose_of = lambda: self.carrier.pose

    def describe(self) -> dict:
        out = super().describe()
        out["locomotion"] = out["locomotion"] | describe_isolation(self.carrier_params, self.carrier,
                                                                   self.LOCOMOTION_KIND, self.LOCOMOTION_LABEL)
        return out

    def loaded_identity(self) -> dict:
        return super().loaded_identity() | {"locomotion": self.LOCOMOTION_KIND, "label": self.LOCOMOTION_LABEL}


class CpuIsolationBackend(CpuCarrierBackend):
    """``CpuCarrierBackend`` with the ghost carrier: the offline tests' isolation robot."""
    BACKEND_NAME = "cpu_isolation_point"
    LOCOMOTION_KIND, LOCOMOTION_LABEL = KIND, LABEL

    def __init__(self, world: BoxWorld, params: CarrierParams, *, log_path: Optional[str] = None,
                 backend_name: Optional[str] = None):
        super().__init__(world, params, log_path=log_path, backend_name=backend_name)
        self.carrier = GhostCarrier(params, world, self.log.carrier_record)
        self.log.pose_of = lambda: self.carrier.pose

    def describe(self) -> dict:
        out = super().describe()
        out["locomotion"] = out["locomotion"] | describe_isolation(self.params, self.carrier, self.LOCOMOTION_KIND,
                                                                   self.LOCOMOTION_LABEL)
        return out

    def loaded_identity(self) -> dict:
        return super().loaded_identity() | {"locomotion": self.LOCOMOTION_KIND, "label": self.LOCOMOTION_LABEL}


__all__ = ["CONFIG_SCHEMA", "DEFAULT_CONFIG", "GhostCarrier", "KIND", "LABEL", "LOG_NAME", "CpuIsolationBackend",
           "IsaacIsolationBackend", "describe_isolation", "load_config", "log_config"]
