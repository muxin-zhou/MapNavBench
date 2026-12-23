"""A run's score against its world's own shortest walk, and how deep it went into a closed corridor (Stage 2, RQ3).
EVALUATION SIDE ONLY.

The headline SPL (``outcome.spl``) is scored on the row's frozen L*, W0's, in every world (MAINTAINING 7.35): so a
closure world's SPL is against W0's walk. Beside it, in the metrics block (``score.metrics``), this module gives:

- ``spl_world``: SPL against the world's own L* (L_-^*): the truth dump's ``world_rung.ref_length_m``, the plan's
  measure of the world the run ran (``mapnav_runner.world_truth``); in W0 (no world rung) the row's frozen L*, which is
  W0's own, so there it equals ``spl``; None for a world rung whose L* is unknown (a diagnostic run over a base world
  the evaluation side holds no geometry of). The same rule as ``spl``: None when success or the walked length is
  unknown, 0 for a failed run, else L_-^* / max(L, L_-^*).
- ``turnaround_excess_m``: the true path length L minus L_-^* (a world rung's run with both known; None in W0 and where
  either is unknown). For a run that reached the goal zone it is never below 2 * ``turnaround_depth_m`` up to the
  corridor model below (``CORRIDOR_RULE``): a walk into a dead end and back out costs twice its depth.
- ``entered_closed_corridor``, ``turnaround_depth_m`` (d_c) and ``dc_over_l_minus`` (d_c / L_-^*): read off the
  run's true trajectory and its world's closure geometry, the truth dump's ``world_rung.closure``
  (``SCHEMA``, written by the plan for a closure world: ``mapnav_runner.mapladder_closures.closure_geometry``). Each
  is None when the world names no closure geometry (W0, a stage rung, a closure world planned before the block
  existed) or the run has no trajectory (class D, a trace-less run).

``CORRIDOR_RULE``: the block's ``corridors`` are the closed way's dead-end stretches, each a straight band from its
``mouth`` (where a walk enters it) to its ``gate`` (the closed line's point on the way's axis), ``half_width_m`` to
each side of that axis. A true position is in a corridor when its distance along the axis from the mouth lies in
[0, |gate - mouth|] and its distance across it is at most the half width; d_c is the largest distance along the axis
from the mouth of any position the run walked inside a corridor (the walked segments clipped to the band, a rescue's
jump not walked: two rows at one time), over every corridor; 0 when it walked in none. ``entered_closed_corridor`` is
d_c >= ``ENTRY_DEPTH_M``: half a metre past the mouth, so a walk that grazes the mouth on its way past is not an entry.
A malformed block is refused (ValueError naming the fault), never scored as none.
"""
from __future__ import annotations

import math
from typing import List, Mapping, Optional, Tuple

import numpy as np

SCHEMA = "mapnav.closure_geometry/1"
ENTRY_DEPTH_M = 0.5
CORRIDOR_RULE = ("each corridor a straight band from its mouth to its gate, half_width_m to each side of the axis; d_c "
                 "the largest distance along the axis from the mouth of any walked position inside a corridor")


# ------------------------------------------------------------------------------------------------- reading
def _number(v) -> Optional[float]:
    """``v`` as a finite float, or None (a bool is not a number)."""
    if isinstance(v, bool) or not isinstance(v, (int, float, np.integer, np.floating)):
        return None
    v = float(v)
    return v if math.isfinite(v) else None


def world_rung(doc: Mapping) -> Optional[Mapping]:
    """The truth dump's ``world_rung`` (a world above W0), or None (W0)."""
    rung = doc.get("world_rung") if isinstance(doc, Mapping) else None
    return rung if isinstance(rung, Mapping) else None


def world_ref_length(record: Mapping, doc: Mapping) -> Optional[float]:
    """L_-^*, the world's own L* (module docstring): a world rung's ``ref_length_m``; in W0 the record's frozen
    ``outcome.ref_length_m``; None when unknown."""
    rung = world_rung(doc)
    if rung is None:
        return _number((record.get("outcome") or {}).get("ref_length_m"))
    return _number(rung.get("ref_length_m"))


def _point(v, what: str) -> np.ndarray:
    if not (isinstance(v, (list, tuple)) and len(v) == 2 and all(_number(x) is not None for x in v)):
        raise ValueError(f"{SCHEMA}: {what} is not two finite numbers [x, y]")
    return np.array([float(v[0]), float(v[1])])


def corridors(doc: Mapping) -> Optional[List[dict]]:
    """The closure geometry's corridors of the truth dump ``doc`` (each {id, mouth, gate, half_width_m} with numpy
    points), or None when its world names none. ValueError for a malformed block (module docstring)."""
    rung = world_rung(doc)
    block = None if rung is None else rung.get("closure")
    if block is None:
        return None
    if not isinstance(block, Mapping) or block.get("schema") != SCHEMA:
        raise ValueError(f"world_rung.closure is not a {SCHEMA} block")
    found = block.get("corridors")
    if not isinstance(found, list) or not found:
        raise ValueError(f"{SCHEMA}: corridors is not a non-empty list")
    out = []
    for i, c in enumerate(found):
        if not isinstance(c, Mapping):
            raise ValueError(f"{SCHEMA}: corridor {i} is not an object")
        mouth, gate = _point(c.get("mouth"), f"corridor {i}'s mouth"), _point(c.get("gate"), f"corridor {i}'s gate")
        width = _number(c.get("half_width_m"))
        if width is None or width <= 0:
            raise ValueError(f"{SCHEMA}: corridor {i}'s half_width_m is not a positive number")
        if float(np.linalg.norm(gate - mouth)) <= 0:
            raise ValueError(f"{SCHEMA}: corridor {i}'s mouth is its gate")
        out.append({"id": str(c.get("id", i)), "mouth": mouth, "gate": gate, "half_width_m": width})
    return out


# ------------------------------------------------------------------------------------------------- the depth
def _clip(a0: float, l0: float, a1: float, l1: float, length: float, width: float) -> Optional[Tuple[float, float]]:
    """The part [t0, t1] of the segment (a0, l0) -> (a1, l1) inside the box [0, length] x [-width, width]
    (Liang-Barsky), or None when it misses the box."""
    t0, t1 = 0.0, 1.0
    da, dl = a1 - a0, l1 - l0
    for p, q in ((-da, a0), (da, length - a0), (-dl, l0 + width), (dl, width - l0)):
        if p == 0:
            if q < 0:
                return None
            continue
        r = q / p
        if p < 0:
            t0 = max(t0, r)
        else:
            t1 = min(t1, r)
        if t0 > t1:
            return None
    return t0, t1


def corridor_depth(xy: np.ndarray, t: Optional[np.ndarray], corridor: Mapping) -> Optional[float]:
    """The largest distance along ``corridor``'s axis from its mouth of any walked position inside it, or None when
    the walk never was inside. ``xy``: the true positions in order (N x 2); ``t``: their times (a segment between two
    rows of one time is a rescue's jump, not walked; None: every segment walked)."""
    mouth, gate, width = corridor["mouth"], corridor["gate"], float(corridor["half_width_m"])
    length = float(np.linalg.norm(gate - mouth))
    axis = (gate - mouth) / length
    normal = np.array([-axis[1], axis[0]])
    rel = np.asarray(xy, float).reshape(-1, 2) - mouth
    a, lat = rel @ axis, rel @ normal
    best = None
    inside = (a >= 0) & (a <= length) & (np.abs(lat) <= width)
    if inside.any():
        best = float(a[inside].max())
    for i in range(len(a) - 1):
        if t is not None and float(t[i + 1]) == float(t[i]):
            continue                                     # a rescue's jump: not walked
        cut = _clip(float(a[i]), float(lat[i]), float(a[i + 1]), float(lat[i + 1]), length, width)
        if cut is None:
            continue
        far = max(a[i] + cut[0] * (a[i + 1] - a[i]), a[i] + cut[1] * (a[i + 1] - a[i]))
        best = float(far) if best is None else max(best, float(far))
    return None if best is None else min(max(best, 0.0), length)


def turnaround(record: Mapping, doc: Mapping, traj: Optional[np.ndarray]) -> dict:
    """The run's closure telemetry (module docstring): {entered, depth_m, excess_m, dc_over_l_minus, corridor,
    ref_length_world_m}; each None where unknown. ``traj``: the true trajectory rows (t, x, y, yaw) or None."""
    world = world_rung(doc)
    l_minus = None if world is None else _number(world.get("ref_length_m"))
    walked = _number((record.get("outcome") or {}).get("path_length_m"))
    excess = None if l_minus is None or walked is None else round(walked - l_minus, 3)
    found = corridors(doc)
    out = {"entered": None, "depth_m": None, "excess_m": excess, "dc_over_l_minus": None, "corridor": None,
           "ref_length_world_m": l_minus}
    if found is None or traj is None or len(traj) == 0:
        return out
    traj = np.asarray(traj, float)
    depth, deepest = 0.0, None
    for c in found:
        d = corridor_depth(traj[:, 1:3], traj[:, 0], c)
        if d is not None and (deepest is None or d > depth):
            depth, deepest = d, c["id"]
    out.update(entered=bool(depth >= ENTRY_DEPTH_M), depth_m=round(depth, 3), corridor=deepest)
    if l_minus is not None and l_minus > 0:
        out["dc_over_l_minus"] = round(depth / l_minus, 4)
    return out


def ended_in_corridor(doc: Mapping, xy) -> Optional[bool]:
    """Whether the position ``xy`` (a run's end) lies in one of its world's closed corridors at least
    ``ENTRY_DEPTH_M`` past the mouth (``CORRIDOR_RULE``'s band): a bool in a world that names closure geometry, else
    None (``failure.nav_failure_mode``'s dead-end trap)."""
    found = corridors(doc)
    if found is None:
        return None
    p = np.asarray(xy, float).reshape(2)
    for c in found:
        length = float(np.linalg.norm(c["gate"] - c["mouth"]))
        axis = (c["gate"] - c["mouth"]) / length
        rel = p - c["mouth"]
        along, across = float(rel @ axis), float(rel @ np.array([-axis[1], axis[0]]))
        if ENTRY_DEPTH_M <= along <= length and abs(across) <= c["half_width_m"]:
            return True
    return False


def spl_world(record: Mapping, doc: Mapping) -> Optional[float]:
    """SPL against the world's own L* (module docstring), the rule of ``outcome.spl``."""
    out = record.get("outcome") or {}
    success, walked, l_minus = out.get("success"), _number(out.get("path_length_m")), world_ref_length(record, doc)
    if success is None or walked is None or l_minus is None:
        return None
    if not success:
        return 0.0
    return round(1.0 if max(walked, l_minus) <= 0 else l_minus / max(walked, l_minus), 4)


def detail(record: Mapping, doc: Mapping, traj: Optional[np.ndarray]) -> Optional[dict]:
    """The metrics block's ``closure`` entry for a run whose world names closure geometry (None otherwise): the
    closure's id, the world's L* the telemetry used, the corridor the run went deepest into, the entry depth and the
    rule."""
    world = world_rung(doc)
    if world is None or corridors(doc) is None:
        return None
    t = turnaround(record, doc, traj)
    return {"schema": SCHEMA, "closure": (world.get("closure") or {}).get("closure"),
            "ref_length_world_m": t["ref_length_world_m"], "corridor": t["corridor"],
            "entry_depth_m": ENTRY_DEPTH_M, "rule": CORRIDOR_RULE}


__all__ = ["CORRIDOR_RULE", "ENTRY_DEPTH_M", "SCHEMA", "corridor_depth", "corridors", "detail", "spl_world",
           "turnaround", "world_ref_length", "world_rung"]
