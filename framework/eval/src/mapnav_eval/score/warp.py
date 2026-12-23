"""The evaluation-side map warp (similarity AND piecewise warps, ``warp_model``), and what the scorer, the oracle and
the runner build on it.

A level's ``data/truth/<area>/<level>/warp.json`` maps image fractions to the world; it is truth, never a method input.
``warp_model`` is the one warp implementation of the framework (fw-14; until 2026-11-05 it sat outside the package as
``framework/eval/warp.py`` and was compiled from source here); ``WARP_SOURCE`` names its file and sha256, which an
oracle source records. The MapLadder engine's own warp (``framework/mapladder/engine/mapladder/warp.py``) is the dataset
engine's fit from world to page, which writes the piecewise warp.json this module reads.
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
from typing import Dict, List

import numpy as np

from . import warp_model

WARP_SOURCE = {"path": warp_model.__file__,
               "sha256": hashlib.sha256(Path(warp_model.__file__).read_bytes()).hexdigest()}


def load_eval_warp(warp):
    """A ``data/truth/<area>/<level>/warp.json`` (path or dict) as a ``warp_model.Warp`` (any registered type)."""
    w = json.loads(Path(warp).read_text()) if not isinstance(warp, dict) else warp
    return warp_model.load_warp(w)


def world_to_map_fn(world_to_px, map_size_px, eps_m: float = 0.5):
    """``world_to_map(x, y, yaw_deg) -> {fx, fy, heading_map_deg}`` from any ``world_to_px(x, y) -> (u, v)`` (image u
    right, v down) and the map size [W, H]. ``heading_map_deg`` is degrees CLOCKWISE from the image's up direction (-v),
    in [0, 360), taken from the warp's local direction (so a rotated or piecewise warp is handled too). ``yaw_deg`` is the
    world yaw (counter-clockwise from world +x)."""
    W, H = float(map_size_px[0]), float(map_size_px[1])

    def f(x: float, y: float, yaw_deg: float) -> dict:
        u0, v0 = world_to_px(x, y)
        c, s_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
        u1, v1 = world_to_px(x + eps_m * c, y + eps_m * s_)
        h = math.degrees(math.atan2(u1 - u0, -(v1 - v0))) % 360.0
        return {"fx": float(u0) / W, "fy": float(v0) / H, "heading_map_deg": 0.0 if h >= 360.0 else h}
    return f


def _piecewise_locator(w: warp_model.PiecewiseAffineWarp):
    """Fast single-point locator on ``PiecewiseAffineWarp`` returning ``(tri_idx, inside_hull)`` matching
    ``PiecewiseAffineWarp._locate`` identically."""
    A = w.cw[w.tri[:, 0]]
    v0 = w.cw[w.tri[:, 2]] - A
    v1 = w.cw[w.tri[:, 1]] - A
    d00 = (v0 * v0).sum(1)
    d01 = (v0 * v1).sum(1)
    d11 = (v1 * v1).sum(1)
    den = d00 * d11 - d01 * d01
    cen = (A + w.cw[w.tri[:, 1]] + w.cw[w.tri[:, 2]]) / 3.0

    def locate(x: float, y: float):
        v20 = x - A[:, 0]
        v21 = y - A[:, 1]
        d20 = v20 * v0[:, 0] + v21 * v0[:, 1]
        d21 = v20 * v1[:, 0] + v21 * v1[:, 1]
        with np.errstate(divide="ignore", invalid="ignore"):
            u = (d11 * d20 - d01 * d21) / den
            v = (d00 * d21 - d01 * d20) / den
        inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1.0 + 1e-9)
        if inside.any():
            return int(np.argmax(inside)), True
        dx, dy = cen[:, 0] - x, cen[:, 1] - y
        return int(np.argmin(dx * dx + dy * dy)), False

    return locate


def warp_headings(w, p_world, yaws_deg, eps_m: float = 0.05) -> np.ndarray:
    """Local map headings (degrees clockwise from image up, [0, 360)) at ``p_world`` for each world yaw in
    ``yaws_deg``. On ``PiecewiseAffineWarp`` uses the exact local triangle Jacobian ``_Ai[idx, :, :2]`` so exterior
    centroid-Voronoi discontinuities never invert headings and turn-in-place monotonicity (P3) holds everywhere; on
    linear/other warps steps ``eps_m`` along each yaw."""
    p = np.asarray(p_world, float).reshape(2)
    yaws = np.asarray(yaws_deg, float).reshape(-1)
    U = np.c_[np.cos(np.radians(yaws)), np.sin(np.radians(yaws))]
    if isinstance(w, warp_model.PiecewiseAffineWarp):
        idx = int(w._locate(p.reshape(1, 2), w.cw, w.tri)[0])
        V = U @ w._Ai[idx, :, :2].T
    else:
        A = np.asarray(w.world_to_map(np.vstack([p, p + eps_m * U])), float)
        V = A[1:] - A[0]
    h = np.degrees(np.arctan2(V[:, 0], -V[:, 1])) % 360.0
    return np.where(h >= 360.0, 0.0, h)


def world_to_map_from_eval_warp(w, eps_m: float = 0.5):
    """``world_to_map(x, y, yaw_deg) -> {fx, fy, heading_map_deg}`` through an ``eval.warp.Warp``. On a
    ``PiecewiseAffineWarp``, inside the Delaunay convex hull (where the warp is continuous) uses the ``eps_m`` step
    as ``world_to_map_fn`` does; when either end lies outside the convex hull in a different nearest-centroid
    triangle (where extrapolation jumps discontinuously across centroid-Voronoi bisectors), uses the exact local
    triangle Jacobian at ``(x, y)`` instead."""
    if isinstance(w, warp_model.PiecewiseAffineWarp):
        W, H = float(w.map_size_px[0]), float(w.map_size_px[1])
        locate = _piecewise_locator(w)

        def f(x: float, y: float, yaw_deg: float) -> dict:
            xf, yf = float(x), float(y)
            idx0, in0 = locate(xf, yf)
            M0 = w._Ai[idx0]
            u0 = float(M0[0, 0] * xf + M0[0, 1] * yf + M0[0, 2])
            v0 = float(M0[1, 0] * xf + M0[1, 1] * yf + M0[1, 2])
            c, s_ = math.cos(math.radians(yaw_deg)), math.sin(math.radians(yaw_deg))
            x1, y1 = xf + eps_m * c, yf + eps_m * s_
            idx1, in1 = locate(x1, y1)
            if idx1 != idx0 and not (in0 and in1):
                du = float(M0[0, 0] * c + M0[0, 1] * s_)
                dv = float(M0[1, 0] * c + M0[1, 1] * s_)
            else:
                M1 = w._Ai[idx1]
                du = float(M1[0, 0] * x1 + M1[0, 1] * y1 + M1[0, 2]) - u0
                dv = float(M1[1, 0] * x1 + M1[1, 1] * y1 + M1[1, 2]) - v0
            h = math.degrees(math.atan2(du, -dv)) % 360.0
            return {"fx": u0 / W, "fy": v0 / H, "heading_map_deg": 0.0 if h >= 360.0 else h}
        return f

    def w2p(x, y):
        u, v = w.world_to_map([float(x), float(y)])
        return float(u), float(v)
    return world_to_map_fn(w2p, w.map_size_px, eps_m)


def nodes_world_from_eval_warp(topology: dict, w) -> Dict[str, List[float]]:
    """Topology nodes in the world as the scorer places them (``warp.frac_to_world(fx, fy)``), in topology order (the
    order of ``sim.oracle.nearest_node``'s tie-break)."""
    return {str(n["id"]): [float(c) for c in w.frac_to_world(float(n["fx"]), float(n["fy"]))]
            for n in topology.get("nodes", [])}
