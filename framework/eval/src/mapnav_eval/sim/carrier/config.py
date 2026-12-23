"""The point carrier as the server's robot body: ``python -m mapnav_eval.sim.server --body point`` (``sim.bodies``).

``--body-config FILE`` (default: ``point-carrier.json`` beside this module) holds the carrier parameters. The server
refuses a file that is not a carrier config and a carrier that does not fit the shared executor, before any backend
starts. ``--backend isaac`` runs the carrier in Isaac Sim (``IsaacCarrierBackend``); ``--backend kinematic`` runs it on
a CPU box world (``--kinematic-world`` holds a ``BoxWorld`` spec) for offline tests. With ``--eval-dir``, the carrier's
eval-side log is ``<eval-dir>/idealized_carrier.jsonl``.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import List, Optional

from .carrier import LABEL, CarrierParams
from ...paths import resource

CONFIG_SCHEMA = "mapnav_harness.carrier/1"
DEFAULT_CONFIG = resource(__package__, "point-carrier.json")
LOG_NAME = "idealized_carrier.jsonl"


def load_config(path) -> dict:
    """The carrier config at ``path``: its parameters, sha256 and resolved path. Raises ValueError on a wrong file."""
    raw = Path(path).read_bytes()
    value = json.loads(raw)
    if not isinstance(value, dict) or value.get("schema") != CONFIG_SCHEMA:
        raise ValueError(f"not a {CONFIG_SCHEMA} file")
    if value.get("label") != LABEL:
        raise ValueError("the configuration's label is not the point carrier's label")
    return {"params": CarrierParams.from_dict(value["params"]), "sha256": hashlib.sha256(raw).hexdigest(),
            "path": str(Path(path).resolve())}


def executor_problems(params: CarrierParams, sim_cfg) -> List[str]:
    """The carrier must hold every camera of the rig at its calibration height (its trunk height = each camera's
    height_m - mount_up_m, so one trunk height for all) and reach the speeds the shared executor commands."""
    out = []
    want = params.base_height_m
    for cam in sim_cfg.rig.cameras:
        got = cam.height_m - cam.mount_up_m
        if not math.isclose(got, want, abs_tol=1e-9):
            out.append(f"base_height_m {want} != camera {cam.camera_id}'s {got} (height_m - mount_up_m)")
    ex = sim_cfg.executor
    if params.max_speed_m_s < ex.walk_speed_m_s:
        out.append(f"max_speed_m_s {params.max_speed_m_s} < the executor's walk speed {ex.walk_speed_m_s}")
    if params.max_yaw_rate_rad_s < max(ex.turn_max_rate_rad_s, ex.heading_hold_max_rate_rad_s):
        out.append(f"max_yaw_rate_rad_s {params.max_yaw_rate_rad_s} < the executor's turn rate")
    return out


def log_config(carrier: dict, log_path: Optional[str], *, op: str = "carrier_config", label: str = LABEL) -> None:
    """The first line of a carrier body's eval-side log: which config and parameters this server runs, with the
    body's label."""
    if log_path is None:
        return
    Path(log_path).parent.mkdir(parents=True, exist_ok=True)
    with open(log_path, "a", encoding="utf-8") as fh:
        fh.write(json.dumps({"op": op, "config_sha256": carrier["sha256"], "path": carrier["path"],
                             "params_sha256": carrier["params"].sha256(), "label": label}, sort_keys=True) + "\n")


def build_backend(request, carrier: dict, log_path: Optional[str], backend_name: Optional[str] = None):
    """The carrier backend for ``request.backend`` (``request``: the server's ``bodies.BodyRequest``); ``carrier`` is
    what ``load_config`` returned; ``backend_name`` the name its ``describe()`` reports (the body's, ``sim.bodies``;
    None: the class's own)."""
    params, sim_cfg = carrier["params"], request.sim_config
    if request.backend == "isaac":
        from .isaac_backend import IsaacCarrierBackend        # starts the SimulationApp
        from ..bodies import barrier_kwargs, weather_kwargs
        return IsaacCarrierBackend(carrier=params, log_path=log_path, area_manifest=request.area_manifest,
                                   cameras=sim_cfg.cameras, backend_name=backend_name, **weather_kwargs(request),
                                   **barrier_kwargs(request))
    if request.backend == "kinematic":
        from .cpu_backend import CpuCarrierBackend
        return CpuCarrierBackend.from_spec_file(request.kinematic_world, params, log_path=log_path,
                                                backend_name=backend_name)
    raise ValueError(request.backend)
