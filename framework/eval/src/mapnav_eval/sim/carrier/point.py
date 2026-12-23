"""The point (``--body point``, owner decision D, fw-26): it ignores geometry and goes where it is told, to test a plan
in isolation (execution rung E0). Not a robot result; its config, its backend's ``describe()`` and its eval-side log
carry ``LABEL``.

It is the isolation robot's motion core (``isolation.GhostCarrier``: one downward ray at each candidate position and
nothing else asked of the scene, so it passes through every solid and no move is ever refused) under its own
parameters, ``point.json``: the ray looks from ``max_step_up_m`` (0.35 m) above its height to ``max_step_down_m``
(0.345 m) below it, the capsule's step window. So

- on a floor it keeps the floor height, and a ramp or a stair whose risers are within a step it follows, up and down;
- a solid taller than a step (a wall, a cupboard) it passes through at the floor height: the ray starts inside it and
  finds the floor under it;
- a solid lower than a step (a kerb, a low box, the first riser of a flight) it rides over at its top;
- where the ray finds nothing within the window, over a void (a stairwell, an atrium's opening, a hole) or a ledge
  deeper than a step, it HOLDS its height and goes on (``ground_held``), so it never drops to the storey below and
  never walks under the far slab; its cameras stay at the capsule's camera height over that height.

``isolation_point`` keeps its own window (3.0 m down, ``isolation-point.json``), so its records keep their meaning.
It needs the shared executor's depth stop off and the noiseless odometer (O76), as the capsule does.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Optional

from .carrier import CarrierParams
from .config import log_config as carrier_log_config
from .isolation import CpuIsolationBackend, IsaacIsolationBackend
from ...paths import resource

LABEL = ("the point: it ignores geometry and goes where it is told, to test a plan in isolation: it passes through "
         "every solid, follows the ground within one step up or down of its height, holds its height where none is "
         "found (over a void) and never falls; not a robot result")
KIND = "point"
CONFIG_SCHEMA = "mapnav_harness.point/1"
DEFAULT_CONFIG = resource(__package__, "point.json")
LOG_NAME = "point.jsonl"


def load_config(path=None) -> dict:
    """The point's config at ``path`` (default ``point.json``): its parameters, sha256 and resolved path. Raises
    ValueError on a wrong schema, a wrong label, or parameters that do not match their ``params_sha256``."""
    path = DEFAULT_CONFIG if path is None else Path(path)
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"not a {CONFIG_SCHEMA} file")
    if value.get("label") != LABEL:
        raise ValueError("the configuration's label is not the point's label")
    params = CarrierParams.from_dict(value["params"])
    if value.get("params_sha256") != params.sha256():
        raise ValueError("params_sha256 does not match the parameters")
    return {"params": params, "sha256": hashlib.sha256(raw).hexdigest(), "path": str(Path(path).resolve())}


def log_config(config: dict, log_path: Optional[str]) -> None:
    """The first line of the eval-side log: which config and parameters this server runs, with the label."""
    carrier_log_config(config, log_path, op="point_config", label=LABEL)


class IsaacPointBackend(IsaacIsolationBackend):
    """The isolation robot's Isaac backend, naming the point."""
    BACKEND_NAME = "isaac_free_point"
    LOCOMOTION_KIND, LOCOMOTION_LABEL = KIND, LABEL


class CpuPointBackend(CpuIsolationBackend):
    """The isolation robot's CPU backend, naming the point."""
    BACKEND_NAME = "cpu_free_point"
    LOCOMOTION_KIND, LOCOMOTION_LABEL = KIND, LABEL


__all__ = ["CONFIG_SCHEMA", "DEFAULT_CONFIG", "KIND", "LABEL", "LOG_NAME", "CpuPointBackend", "IsaacPointBackend",
           "load_config", "log_config"]
