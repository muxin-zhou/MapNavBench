"""The legal geodesic distance to a goal, and the geodesic progress of every motion of a run. EVALUATION SIDE ONLY.

``LegalGeodesic``: the legal geodesic distance (m) to a goal's success region over an area's band raster (built from
the raster's path, ``band_raster_path``). ``motion_rows`` (fw-7, ported from
hm_rd's per-step path analysis without its cause labels): for every motion the simulator recorded (the truth dump's
``motions``: one row per primitive, ``{op, t0, t}`` in sim time), the true positions before and after it, the legal
geodesic distance D to the success region before and after, the true metres walked over it (a rescue's jump left
out, as the scorer's path length), its progress ``D0 - D1`` and its excess ``walked - progress``: the ground under
"walked past", "stopped short" and "stuck". The distance is legal ground only; a world rung's objects are not in the
band raster, so on a rung above W0 D is the base world's.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import List, Optional, Protocol, Sequence

import numpy as np

from .trajectory import pose_at

GEODESIC_MARGIN_M = 25.0           # the grid's margin around the trajectory and the goal (hm_rd's)
ROUND = 3


class GoalDistance(Protocol):
    def at(self, x: float, y: float) -> float: ...


class LegalGeodesic:
    """The legal geodesic distance (m) to a goal's success region: legal ground (``compliance.LEGAL_CLASSES`` on the
    band raster at ``band``, ``compliance.band_raster_path``) within ``radius`` of any goal footprint, by Dijkstra over
    the raster downsampled by ``factor`` (16-connected) inside ``bbox`` (xmin, xmax, ymin, ymax). The raster's pixel
    centres go to the world as x = x0 + (u + 0.5) mpp, y = -(y0 + (v + 0.5) mpp)."""

    def __init__(self, band, footprints, bbox, *, radius: float, factor: int = 2):
        import shapely
        from PIL import Image
        from scipy.sparse import coo_matrix
        from scipy.sparse.csgraph import dijkstra
        from shapely.ops import unary_union
        from .compliance import LEGAL_CLASSES
        band = Path(band)
        meta = json.loads((band.parent / "band_20m_classes.json").read_text())["grid"]
        self.mpp0, self.x0, self.y0 = meta["metres_per_pixel"], meta["x0"], meta["y0"]
        self.f = factor
        raster = np.array(Image.open(band))
        xmin, xmax, ymin, ymax = bbox
        u0 = max(0, int((xmin - self.x0) / self.mpp0))
        u1 = min(raster.shape[1], int((xmax - self.x0) / self.mpp0) + 1)
        v0 = max(0, int((-ymax - self.y0) / self.mpp0))
        v1 = min(raster.shape[0], int((-ymin - self.y0) / self.mpp0) + 1)
        self.u0, self.v0 = u0, v0
        cls = raster[v0:v1:factor, u0:u1:factor]
        self.legal = np.isin(cls, LEGAL_CLASSES)
        h, w = self.legal.shape
        self.mpp = self.mpp0 * factor
        uu, vv = np.meshgrid(np.arange(w), np.arange(h))
        cx = self.x0 + (u0 + uu * factor + 0.5) * self.mpp0
        cy = -(self.y0 + (v0 + vv * factor + 0.5) * self.mpp0)
        goal = unary_union(footprints)
        dist_goal = shapely.distance(goal, shapely.points(cx.ravel(), cy.ravel())).reshape(h, w)
        target = self.legal & (dist_goal <= radius)
        idx = -np.ones((h, w), dtype=np.int64)
        idx[self.legal] = np.arange(int(self.legal.sum()))
        rows, cols, wts = [], [], []
        for dv, du in ((0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)):  # 16-connected
            a = self.legal[max(0, -dv):h - max(0, dv), max(0, -du):w - max(0, du)]
            b = self.legal[max(0, dv):, max(0, du):][:a.shape[0], :a.shape[1]]
            ia = idx[max(0, -dv):h - max(0, dv), max(0, -du):w - max(0, du)]
            ib = idx[max(0, dv):, max(0, du):][:a.shape[0], :a.shape[1]]
            ok = a & b
            rows.append(ia[ok])
            cols.append(ib[ok])
            wts.append(np.full(int(ok.sum()), self.mpp * math.hypot(dv, du)))
        n = int(self.legal.sum())
        g = coo_matrix((np.concatenate(wts), (np.concatenate(rows), np.concatenate(cols))), shape=(n, n)).tocsr()
        dd = dijkstra(g, directed=False, indices=idx[target], min_only=True)
        self.D = np.full((h, w), np.inf)
        self.D[self.legal] = dd

    def at(self, x: float, y: float, window_m: float = 3.0) -> float:
        """The distance at a world position; off legal ground (a tree's footprint, say), the nearest legal cell's
        within ``window_m`` plus the step to it (nan when there is none)."""
        u = int(round(((x - self.x0) / self.mpp0 - 0.5 - self.u0) / self.f))
        v = int(round(((-y - self.y0) / self.mpp0 - 0.5 - self.v0) / self.f))
        if 0 <= v < self.D.shape[0] and 0 <= u < self.D.shape[1] and np.isfinite(self.D[v, u]):
            return float(self.D[v, u])
        r = max(1, int(window_m / self.mpp))
        va, ua = max(0, v - r), max(0, u - r)
        win = self.D[va:v + r + 1, ua:u + r + 1]
        ok = np.argwhere(np.isfinite(win))
        if ok.size == 0:
            return float("nan")
        dist = np.hypot(ok[:, 0] + va - v, ok[:, 1] + ua - u) * self.mpp
        k = int(np.argmin(dist))
        return float(win[ok[k, 0], ok[k, 1]] + dist[k])


def bbox_around(points: np.ndarray, footprints, margin_m: float = GEODESIC_MARGIN_M):
    """(xmin, xmax, ymin, ymax) around some points (N x 2) and the footprints' bounds, plus ``margin_m``."""
    xs = [float(v) for v in np.asarray(points, float)[:, 0]] + [b for f in footprints for b in f.bounds[0::2]]
    ys = [float(v) for v in np.asarray(points, float)[:, 1]] + [b for f in footprints for b in f.bounds[1::2]]
    return min(xs) - margin_m, max(xs) + margin_m, min(ys) - margin_m, max(ys) + margin_m


def _finite(v: float) -> Optional[float]:
    return round(float(v), ROUND) if math.isfinite(v) else None


def motion_rows(motions: Sequence[dict], traj: np.ndarray, cumulative: np.ndarray,
                distance: GoalDistance) -> List[dict]:
    """One row per recorded motion (module docstring): ``{op, t0, t1, d_before_m, d_after_m, walked_m, progress_m,
    excess_m}``. ``traj``: the true trajectory (rows t, x, y, ...); ``cumulative``: its true path length at each row
    (``episode.cumulative_length``). A distance that is unknown (off the grid) leaves the row's distances None."""
    rows = []
    for m in motions:
        t0, t1 = float(m["t0"]), float(m["t"])
        a, b = pose_at(traj, t0), pose_at(traj, t1)
        walked = float(np.interp(t1, traj[:, 0], cumulative) - np.interp(t0, traj[:, 0], cumulative))
        d0, d1 = _finite(distance.at(*a)), _finite(distance.at(*b))
        progress = None if d0 is None or d1 is None else round(d0 - d1, ROUND)
        rows.append({"op": str(m.get("op")), "t0": round(t0, ROUND), "t1": round(t1, ROUND), "d_before_m": d0,
                     "d_after_m": d1, "walked_m": round(walked, ROUND), "progress_m": progress,
                     "excess_m": None if progress is None else round(walked - progress, ROUND)})
    return rows


def totals(rows: Sequence[dict]) -> dict:
    """The run's geodesic progress and excess walked (sums over its motions); None when a motion's distance is
    unknown or there is no motion."""
    if not rows or any(r["progress_m"] is None for r in rows):
        return {"geodesic_progress_m": None, "excess_walked_m": None}
    return {"geodesic_progress_m": round(sum(r["progress_m"] for r in rows), ROUND),
            "excess_walked_m": round(sum(r["excess_m"] for r in rows), ROUND)}
