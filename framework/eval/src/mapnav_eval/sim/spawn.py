"""Where the robot is spawned when a start has no height, and the stance check after settling.

Rule (every backend; the backend only casts rays):
1. A downward ray from far above the scene at the start's (x, y) returns every static surface it crosses that faces
   up (``rays_down``). A surface is STANDABLE when it is walkable (normal within 35 deg of vertical) and has free space
   above it for the standing Go2 (``clearance_up`` >= 0.6 m, measured by an upward ray that sees both sides of a mesh:
   a terrain surface 0.3 m under the paving is inside the paving, not standable).
2. A standable surface is an OVERHANG (a roof, canopy, awning, tree crown) when another standable surface lies at least
   2.0 m below it (door height: a walker fits under it).
3. A standable surface is a ROOF when it lies more than 1.0 m above the LOCAL LEGAL-GROUND LEVEL: the median, over the
   stage height map's cells within 4 m whose ground is legal (walkable classes 1-3 when the GT raster is given), of
   each cell's floor (the lowest standable surface of that cell). The height map is built lazily, once per stage
   and process (the cells around each start).
4. The spawn surface is the HIGHEST standable surface that is neither an overhang nor a roof. None: ``SpawnFailed``.
After settling, the stance is VERIFIED: the trunk 0.31 +- 0.10 m above the ground under it, roll and pitch under
10 deg, that ground within 0.25 m of the spawn surface (a curb), standing room above the spawn surface and headroom
above the trunk free, and nothing static overlapping the trunk. A failure is a
class-D infrastructure failure (``SpawnFailed``): the episode is never run. The plan, the candidates and the check go
into the truth (``_eval_truth()['spawn']``) and the full run record; the run log and run.json get the public spawn
record only (``sim.public.spawn``: no candidate count, no stance measurement).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass
from typing import Callable, Dict, List, Optional, Sequence, Tuple

from ..episode_end import SpawnFailed


@dataclass(frozen=True)
class SpawnParams:
    normal_min_z: float = math.cos(math.radians(35.0))   # walkable slope
    clearance_min_m: float = 0.60       # free space above a standable surface (standing Go2: trunk top ~0.37 m)
    overhang_min_m: float = 2.0         # a standable surface this far above another one is an overhang (door height)
    roof_margin_m: float = 1.0          # above the local legal-ground level: a roof (curbs, steps, the P01 terrace
    #                                     step of 0.77 m stay below; canopies, awnings, car roofs and roofs are above)
    level_radius_m: float = 4.0
    grid_m: float = 1.0
    base_nominal_m: float = 0.31        # ExecutorParams.nominal_base_height_m (model_2298, measured 0.307 m)
    base_tol_m: float = 0.10
    tilt_max_deg: float = 10.0
    surface_match_m: float = 0.25       # the ground under the settled trunk is the spawn surface or a curb off it

    def as_dict(self) -> dict:
        return asdict(self)


Hit = Tuple[float, float]               # (z, normal_z) of a surface a downward ray crossed


def candidates(hits: Sequence[Hit], clearance_up: Callable[[float], float], p: SpawnParams) -> List[dict]:
    """Every surface under the point, top to bottom, with its standability."""
    out = []
    for z, nz in sorted(hits, key=lambda h: -h[0]):
        clr = float(clearance_up(z))
        why = []
        if nz < p.normal_min_z:
            why.append(f"slope (normal_z {nz:.2f})")
        if clr < p.clearance_min_m:
            why.append(f"no room above ({clr:.2f} m)")
        out.append({"z": round(float(z), 4), "normal_z": round(float(nz), 3),
                    "clearance_m": None if math.isinf(clr) else round(clr, 3), "standable": not why, "rejected": why})
    return out


def choose(cands: List[dict], level: Optional[float], p: SpawnParams) -> Optional[float]:
    """The highest standable surface that is neither an overhang nor a roof (annotates ``cands`` in place)."""
    stand = [c for c in cands if c["standable"]]
    chosen = None
    for c in stand:                                             # top to bottom
        below = [d for d in stand if d["z"] <= c["z"] - p.overhang_min_m]
        if below:
            c["rejected"].append(f"overhang ({c['z'] - below[0]['z']:.2f} m above a standable surface)")
        if level is not None and c["z"] > level + p.roof_margin_m:
            c["rejected"].append(f"roof ({c['z'] - level:.2f} m above the local legal-ground level)")
        c["eligible"] = not c["rejected"]
        if c["eligible"] and chosen is None:
            chosen = c["z"]
    for c in cands:
        c.setdefault("eligible", False)
        c["chosen"] = chosen is not None and c["z"] == chosen and c["eligible"]
    return chosen


class HeightMap:
    """The stage height map: per grid cell, the FLOOR (lowest standable surface), computed once per cell and process;
    ``level(x, y)`` = median floor over the cells within ``level_radius_m`` whose ground is legal."""

    def __init__(self, rays, p: SpawnParams, legal: Optional[Callable[[float, float], bool]] = None,
                 legal_source: Optional[str] = None):
        self.rays, self.p, self.legal = rays, p, legal
        self.legal_source = legal_source
        self._floor: Dict[Tuple[int, int], Optional[float]] = {}

    def floor(self, i: int, j: int) -> Optional[float]:
        if (i, j) not in self._floor:
            x, y = (i + 0.5) * self.p.grid_m, (j + 0.5) * self.p.grid_m
            cs = candidates(self.rays.rays_down(x, y), lambda z: self.rays.clearance_up(x, y, z), self.p)
            st = [c["z"] for c in cs if c["standable"]]
            self._floor[(i, j)] = min(st) if st else None
        return self._floor[(i, j)]

    def level(self, x: float, y: float) -> Tuple[Optional[float], dict]:
        g, r = self.p.grid_m, self.p.level_radius_m
        vals, n_cells, n_legal = [], 0, 0
        for i in range(int(math.floor((x - r) / g)), int(math.floor((x + r) / g)) + 1):
            for j in range(int(math.floor((y - r) / g)), int(math.floor((y + r) / g)) + 1):
                cx, cy = (i + 0.5) * g, (j + 0.5) * g
                if math.hypot(cx - x, cy - y) > r:
                    continue
                n_cells += 1
                if self.legal is not None and not self.legal(cx, cy):
                    continue
                n_legal += 1
                f = self.floor(i, j)
                if f is not None:
                    vals.append(f)
        vals.sort()
        lvl = None if not vals else (vals[len(vals) // 2] if len(vals) % 2 else 0.5 * (vals[len(vals) // 2 - 1] +
                                                                                    vals[len(vals) // 2]))
        return lvl, {"cells": n_cells, "legal_cells": n_legal, "with_floor": len(vals),
                     "legal_mask": self.legal_source, "radius_m": r, "grid_m": g}


def plan(rays, x: float, y: float, heightmap: Optional[HeightMap], p: SpawnParams) -> dict:
    """The spawn plan at (x, y): every candidate, the local legal-ground level, the chosen surface (or None)."""
    cs = candidates(rays.rays_down(x, y), lambda z: rays.clearance_up(x, y, z), p)
    level, lv = (None, {"note": "no height map"}) if heightmap is None else heightmap.level(x, y)
    z = choose(cs, level, p)
    return {"x": x, "y": y, "chosen_z": z, "candidates": cs, "level": None if level is None else round(level, 4),
            "level_info": lv, "params": p.as_dict(),
            "rule": "highest standable surface that is neither an overhang nor a roof (mapnav_eval.sim.spawn)"}


def verify(state, spawn_z: float, p: SpawnParams, *, surface_below: Optional[float], overlaps: Sequence[str],
           headroom_m: Optional[float] = None, room_m: Optional[float] = None) -> dict:
    """The stance after settling: trunk height above the spawn surface, tilt, the first surface below the trunk is the
    spawn surface, and no interpenetration: nothing static overlapping the trunk, free space above the trunk centre
    (``headroom_m`` >= 0.15 m) and standing room above the spawn surface where the robot stands (``room_m`` >=
    ``clearance_min_m``: a robot under a paving plane fails here)."""
    above_spawn = None if state.z is None else float(state.z) - float(spawn_z)
    base = None if state.z is None or surface_below is None else float(state.z) - float(surface_below)
    checks = {
        "base_above_spawn_m": None if above_spawn is None else round(above_spawn, 4),
        "base_height_m": None if base is None else round(base, 4),      # the trunk above the ground under it
        "base_ok": base is not None and abs(base - p.base_nominal_m) <= p.base_tol_m,
        "roll_deg": round(float(state.roll_deg), 2), "pitch_deg": round(float(state.pitch_deg), 2),
        "tilt_ok": abs(state.roll_deg) < p.tilt_max_deg and abs(state.pitch_deg) < p.tilt_max_deg,
        "surface_below_z": None if surface_below is None else round(float(surface_below), 4),
        "surface_below_minus_spawn_m": None if surface_below is None else round(float(surface_below) - float(spawn_z), 4),
        "surface_ok": surface_below is not None and abs(float(surface_below) - float(spawn_z)) <= p.surface_match_m,
        "overlaps": list(overlaps)[:10],
        "headroom_m": None if headroom_m is None or math.isinf(headroom_m) else round(float(headroom_m), 3),
        "room_m": None if room_m is None or math.isinf(room_m) else round(float(room_m), 3),
        "overlap_ok": (not overlaps and (headroom_m is None or headroom_m >= 0.15)
                       and (room_m is None or room_m >= p.clearance_min_m)),
    }
    checks["ok"] = bool(checks["base_ok"] and checks["tilt_ok"] and checks["surface_ok"] and checks["overlap_ok"])
    return checks


def require(checks: dict, plan_: Optional[dict], where: str) -> None:
    if not checks["ok"]:
        bad = [k[:-3] for k in ("base_ok", "tilt_ok", "surface_ok", "overlap_ok") if not checks[k]]
        raise SpawnFailed(f"spawn at {where}: stance check failed ({', '.join(bad)}): the episode is not run "
                          "(class-D infrastructure failure)", {"plan": plan_, "verification": checks})


def legal_from_gt(gt_dir) -> Tuple[Callable[[float, float], bool], str]:
    """The legal-ground test of the height map from the GT raster (EVAL SIDE: ``data/truth/<area>/gt_graph``): walkable
    classes 1-3 of ``walkable_classes.png`` at a world (x, y)."""
    import numpy as np
    from ..score.compliance import LEGAL_CLASSES
    from ..score.compliance import gt_raster                    # the frame + 20 m band raster when present
    cls, fr = gt_raster(gt_dir)
    H, W = cls.shape
    legal_set = set(int(c) for c in LEGAL_CLASSES)

    def legal(x: float, y: float) -> bool:
        r, c = fr.world_to_rc(np.array([[x, y]]))[0]
        r, c = int(round(r)), int(round(c))
        return 0 <= r < H and 0 <= c < W and int(cls[r, c]) in legal_set
    return legal, f"{gt_dir}/walkable_classes.png classes {sorted(legal_set)}"
