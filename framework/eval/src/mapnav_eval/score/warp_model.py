"""Map <-> world warps for ``truth/<area>/<level>/warp.json``.

Evaluation side only: no design (method side) may import this.

Conventions
-----------
* **Map pixels** are continuous image coordinates ``(u, v)``: ``u`` to the right,
  ``v`` DOWN, ``(0, 0)`` at the top-left corner of the image and ``(W, H)`` at the
  bottom-right corner, so the centre of pixel column ``i`` is at ``u = i + 0.5``.
  The parse's fractions convert as ``u = fx * W``, ``v = fy * H``.
* **World** is the Isaac frame (``world_frame: "isaac"``): ``x`` and ``y`` horizontal,
  ``z`` up, right-handed, metres. CARLA -> Isaac is ``diag(1, -1, 1)`` (``t`` ~ 0), see
  ``transplant_manifest.json`` key ``frame``.

warp.json
---------
``{level, map_size_px: [W, H], world_frame: "isaac", type, params, inverse_params}``
(plus optional ``matrix_px_to_world`` / ``matrix_world_to_px`` 3x3 homogeneous
matrices, written by :func:`make_similarity` for convenience and cross-checked on load).

``type: "similarity"`` (L1, layout-true)::

    world = s * R(theta) * F * (p - px0) + w0
    F = diag(1, -1)                      # the image v axis points down, world y points "up"
    R(theta) = [[cos, -sin], [sin, cos]] # theta counter-clockwise in the world xy plane

    params         = {s: metres per map pixel, theta_deg, px0: [u0, v0], w0: [x0, y0]}
    inverse_params = {s_inv: 1/s, theta_deg, px0, w0}   # p = s_inv * F * R(-theta) * (world - w0) + px0

``theta_deg = 0`` means: image right = world +x, image up = world +y.  Aliases
accepted on load: ``scale`` for ``s``; ``theta_rad`` / ``rotation_deg`` for
``theta_deg``; ``origin_px`` for ``px0``; ``origin_world`` / ``t`` for ``w0``.
A file may also carry ``image_y_down: false`` to drop ``F`` (a map whose pixel
rows grow upward) -- not expected in practice.

``type: "affine"`` (an exact affine, e.g. a BIM floor's design plan, P26)::

    world = M[:2, :2] p + M[:2, 2]       # M = params.matrix_px_to_world, 3x3 homogeneous, last row [0, 0, 1]
    p = N[:2, :2] world + N[:2, 2]       # N = params.matrix_world_to_px, given or the exact inverse of M

Both matrices are kept as given (the source's own pair, e.g. a plan's ``pixel_to_world`` and ``world_to_pixel``):
each direction applies its own matrix, so no inverse is computed when both are given, and a pair that is not
mutually inverse (``M N`` off the identity by more than ``AFFINE_TOL``), a singular matrix, or a last row other than
[0, 0, 1] is refused. Pixels are the convention above (corner (0, 0), u = fx W, v = fy H).

``type: "piecewise"`` (L2+, extension point; format PROVISIONAL)::

    params = {method: "piecewise_affine", control_px: [[u, v], ...],
              control_world: [[x, y], ...], triangles: [[i, j, k], ...] (optional)}

A piecewise-affine map over one triangulation shared by both point sets (Delaunay
of ``control_px`` when ``triangles`` is absent).  It is a homeomorphism as long as
no triangle flips orientation, which :class:`PiecewiseAffineWarp` checks.  Points
outside the control hull use the affine map of the nearest triangle.  New warp
types register themselves with :func:`register_warp_type`.
"""
from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Callable, Dict, Iterable, Optional, Sequence, Union

import numpy as np

__all__ = [
    "Warp", "SimilarityWarp", "AffineWarp", "PiecewiseAffineWarp", "make_affine", "load_warp", "warp_from_dict",
    "make_similarity", "fit_similarity", "save_warp", "register_warp_type", "WARP_TYPES",
]

F = np.diag([1.0, -1.0])
_WARP_TYPES: Dict[str, Callable[[dict], "Warp"]] = {}
WARP_TYPES = _WARP_TYPES  # read-only view for callers


def register_warp_type(name: str):
    """Class decorator: register a ``Warp`` subclass for ``warp.json`` ``type == name``.

    The class must implement ``from_dict(cls, d) -> Warp``, ``map_to_world(pts)`` and
    ``world_to_map(pts)``.  This is the extension point for L2+ warps.
    """
    def deco(cls):
        _WARP_TYPES[name] = cls.from_dict
        cls.type_name = name
        return cls
    return deco


def _as_pts(pts) -> tuple[np.ndarray, bool]:
    a = np.asarray(pts, dtype=float)
    single = a.ndim == 1
    a = a.reshape(-1, 2)
    return a, single


def _rot(theta_rad: float) -> np.ndarray:
    c, s = math.cos(theta_rad), math.sin(theta_rad)
    return np.array([[c, -s], [s, c]])


class Warp:
    """Base class.  ``pts`` arguments are ``(2,)`` or ``(N, 2)``; outputs keep the shape."""

    type_name = "abstract"
    level: Optional[str] = None
    map_size_px: Optional[tuple] = None
    world_frame: str = "isaac"

    # --- to implement -------------------------------------------------------------
    def _fwd(self, p: np.ndarray) -> np.ndarray:  # (N,2) px -> (N,2) world
        raise NotImplementedError

    def _inv(self, w: np.ndarray) -> np.ndarray:  # (N,2) world -> (N,2) px
        raise NotImplementedError

    def local_scale(self, p_px) -> np.ndarray:
        """Metres per map pixel at map point(s) ``p_px`` (sqrt of |det J|)."""
        raise NotImplementedError

    # --- public API ---------------------------------------------------------------
    def map_to_world(self, pts_px):
        a, single = _as_pts(pts_px)
        out = self._fwd(a)
        return out[0] if single else out

    def world_to_map(self, pts_world):
        a, single = _as_pts(pts_world)
        out = self._inv(a)
        return out[0] if single else out

    def frac_to_world(self, fx, fy=None):
        """Map fractions (fx, fy) of the image (as in topology.json) -> world."""
        W, H = self._size()
        if fy is None:
            a, single = _as_pts(fx)
        else:
            a, single = _as_pts(np.stack([np.asarray(fx, float), np.asarray(fy, float)], -1))
        out = self._fwd(a * np.array([W, H], dtype=float))
        return out[0] if single else out

    def world_to_frac(self, pts_world):
        W, H = self._size()
        a, single = _as_pts(pts_world)
        out = self._inv(a) / np.array([W, H], dtype=float)
        return out[0] if single else out

    def _size(self):
        if not self.map_size_px:
            raise ValueError("warp has no map_size_px; cannot convert fractions")
        return float(self.map_size_px[0]), float(self.map_size_px[1])

    def round_trip_error(self, pts_px) -> float:
        """Max |world_to_map(map_to_world(p)) - p| in pixels."""
        a, _ = _as_pts(pts_px)
        return float(np.max(np.linalg.norm(self._inv(self._fwd(a)) - a, axis=1))) if len(a) else 0.0


@register_warp_type("similarity")
class SimilarityWarp(Warp):
    """``world = s R(theta) F (p - px0) + w0`` (see module docstring)."""

    def __init__(self, s: float, theta_deg: float, px0: Sequence[float], w0: Sequence[float],
                 image_y_down: bool = True, level: Optional[str] = None,
                 map_size_px: Optional[Sequence[int]] = None, world_frame: str = "isaac"):
        if not (s > 0 and math.isfinite(s)):
            raise ValueError(f"similarity scale must be > 0, got {s}")
        self.s = float(s)
        self.theta_deg = float(theta_deg)
        self.px0 = np.asarray(px0, float).reshape(2)
        self.w0 = np.asarray(w0, float).reshape(2)
        self.image_y_down = bool(image_y_down)
        self.level = level
        self.map_size_px = tuple(map_size_px) if map_size_px is not None else None
        self.world_frame = world_frame
        Fm = F if self.image_y_down else np.eye(2)
        self.A = self.s * _rot(math.radians(self.theta_deg)) @ Fm  # world = A (p - px0) + w0
        self.Ainv = np.linalg.inv(self.A)

    # matrices ---------------------------------------------------------------------
    @property
    def matrix_px_to_world(self) -> np.ndarray:
        M = np.eye(3)
        M[:2, :2] = self.A
        M[:2, 2] = self.w0 - self.A @ self.px0
        return M

    @property
    def matrix_world_to_px(self) -> np.ndarray:
        return np.linalg.inv(self.matrix_px_to_world)

    def _fwd(self, p):
        return (p - self.px0) @ self.A.T + self.w0

    def _inv(self, w):
        return (w - self.w0) @ self.Ainv.T + self.px0

    def local_scale(self, p_px):
        a, single = _as_pts(p_px)
        out = np.full(len(a), self.s)
        return out[0] if single else out

    @classmethod
    def from_dict(cls, d: dict) -> "SimilarityWarp":
        p = dict(d.get("params") or {})
        s = _first(p, ("s", "scale", "m_per_px", "metres_per_px", "meters_per_px"))
        if "theta_deg" in p or "rotation_deg" in p:
            th = float(_first(p, ("theta_deg", "rotation_deg")))
        elif "theta_rad" in p or "theta" in p:
            th = math.degrees(float(_first(p, ("theta_rad", "theta"))))
        else:
            th = 0.0
        px0 = _first(p, ("px0", "origin_px", "p0"))
        w0 = _first(p, ("w0", "origin_world", "t"))
        y_down = bool(p.get("image_y_down", p.get("flip_y", True)))
        if s is None or px0 is None or w0 is None:
            M = d.get("matrix_px_to_world")
            if M is None:
                raise ValueError("similarity warp needs params {s, theta_deg, px0, w0} or matrix_px_to_world")
            return cls.from_matrix(np.asarray(M, float), level=d.get("level"),
                                   map_size_px=d.get("map_size_px"), world_frame=d.get("world_frame", "isaac"))
        w = cls(float(s), th, px0, w0, image_y_down=y_down, level=d.get("level"),
                map_size_px=d.get("map_size_px"), world_frame=d.get("world_frame", "isaac"))
        w._check_against(d)
        return w

    @classmethod
    def from_matrix(cls, M: np.ndarray, **kw) -> "SimilarityWarp":
        """Decompose a 3x3 (or 2x3) px->world matrix that must be a reflected similarity."""
        M = np.asarray(M, float)
        A = M[:2, :2]
        t = M[:2, 2]
        det = np.linalg.det(A)
        y_down = det < 0
        B = A @ (F if y_down else np.eye(2))  # = s R(theta)
        s = math.sqrt(abs(np.linalg.det(B)))
        R = B / s
        if not np.allclose(R.T @ R, np.eye(2), atol=1e-6):
            raise ValueError("matrix_px_to_world is not a similarity")
        th = math.degrees(math.atan2(R[1, 0], R[0, 0]))
        # choose px0 = (0, 0): world = A p + t
        return cls(s, th, [0.0, 0.0], t, image_y_down=y_down, **kw)

    def _check_against(self, d: dict, tol_px: float = 1e-3):
        """Cross-check optional redundant fields; raise if they disagree."""
        probe = np.array([[0.0, 0.0], [100.0, 0.0], [0.0, 100.0], [37.5, 81.25]])
        M = d.get("matrix_px_to_world")
        if M is not None:
            M = np.asarray(M, float)
            w = probe @ M[:2, :2].T + M[:2, 2]
            if np.max(np.abs(w - self._fwd(probe))) > tol_px * self.s + 1e-6:
                raise ValueError("warp.json: matrix_px_to_world disagrees with params")
        ip = d.get("inverse_params")
        if ip and all(k in ip for k in ("px0", "w0")):
            s_inv = ip.get("s_inv", (1.0 / ip["s"]) if ip.get("s") else None)
            th = ip.get("theta_deg", self.theta_deg)
            if s_inv is not None:
                Fm = F if self.image_y_down else np.eye(2)
                Ainv = float(s_inv) * Fm @ _rot(-math.radians(float(th)))
                wpts = self._fwd(probe)
                back = (wpts - np.asarray(ip["w0"], float)) @ Ainv.T + np.asarray(ip["px0"], float)
                if np.max(np.abs(back - probe)) > max(tol_px, 1e-6):
                    raise ValueError("warp.json: inverse_params disagree with params")

    def to_dict(self) -> dict:
        Fdesc = "F = diag(1, -1)" if self.image_y_down else "F = I (image_y_down false)"
        return {
            "level": self.level,
            "map_size_px": list(self.map_size_px) if self.map_size_px else None,
            "world_frame": self.world_frame,
            "type": "similarity",
            "params": {
                "convention": ("world = s * R(theta) * F * (p - px0) + w0; p = map pixel (u right, v down, "
                               "(0,0) = top-left image corner, u = fx*W, v = fy*H); " + Fdesc +
                               "; R(theta) = [[cos,-sin],[sin,cos]], theta CCW in the world xy plane"),
                "s": self.s, "theta_deg": self.theta_deg,
                "px0": self.px0.tolist(), "w0": self.w0.tolist(),
                "image_y_down": self.image_y_down,
            },
            "inverse_params": {
                "convention": "p = s_inv * F * R(-theta) * (world - w0) + px0",
                "s_inv": 1.0 / self.s, "theta_deg": self.theta_deg,
                "px0": self.px0.tolist(), "w0": self.w0.tolist(),
            },
            "matrix_px_to_world": self.matrix_px_to_world.tolist(),
            "matrix_world_to_px": self.matrix_world_to_px.tolist(),
        }


AFFINE_TOL = 1e-9          # |M N - I| allowed between a given matrix pair (both are the source's exact numbers)


@register_warp_type("affine")
class AffineWarp(Warp):
    """``world = M p``, ``p = N world`` in homogeneous coordinates (see module docstring): an exact affine."""

    def __init__(self, matrix_px_to_world, matrix_world_to_px=None, level: Optional[str] = None,
                 map_size_px: Optional[Sequence[int]] = None, world_frame: str = "isaac"):
        M = _homogeneous(matrix_px_to_world, "matrix_px_to_world")
        if abs(np.linalg.det(M[:2, :2])) < 1e-12:
            raise ValueError("affine warp: matrix_px_to_world is singular")
        N = np.linalg.inv(M) if matrix_world_to_px is None else _homogeneous(matrix_world_to_px, "matrix_world_to_px")
        if np.max(np.abs(M @ N - np.eye(3))) > AFFINE_TOL:
            raise ValueError("affine warp: matrix_world_to_px is not the inverse of matrix_px_to_world")
        self.M, self.N = M, N
        self.level = level
        self.map_size_px = tuple(map_size_px) if map_size_px is not None else None
        self.world_frame = world_frame

    def _fwd(self, p):
        return p @ self.M[:2, :2].T + self.M[:2, 2]

    def _inv(self, w):
        return w @ self.N[:2, :2].T + self.N[:2, 2]

    def local_scale(self, p_px):
        a, single = _as_pts(p_px)
        out = np.full(len(a), math.sqrt(abs(np.linalg.det(self.M[:2, :2]))))
        return out[0] if single else out

    @classmethod
    def from_dict(cls, d: dict) -> "AffineWarp":
        p = d.get("params") or {}
        if p.get("matrix_px_to_world") is None:
            raise ValueError("affine warp needs params.matrix_px_to_world")
        return cls(p["matrix_px_to_world"], p.get("matrix_world_to_px"), level=d.get("level"),
                   map_size_px=d.get("map_size_px"), world_frame=d.get("world_frame", "isaac"))

    def to_dict(self) -> dict:
        return {"level": self.level, "map_size_px": list(self.map_size_px) if self.map_size_px else None,
                "world_frame": self.world_frame, "type": "affine",
                "params": {"convention": "world = M p, p = N world (homogeneous); p = map pixel (u right, v down, "
                                         "(0,0) = top-left image corner, u = fx*W, v = fy*H)",
                           "matrix_px_to_world": self.M.tolist(), "matrix_world_to_px": self.N.tolist()}}


def _homogeneous(m, name: str) -> np.ndarray:
    a = np.asarray(m, float)
    if a.shape == (2, 3):
        a = np.vstack([a, [0.0, 0.0, 1.0]])
    if a.shape != (3, 3) or not np.all(np.isfinite(a)) or not np.allclose(a[2], [0.0, 0.0, 1.0], atol=0, rtol=0):
        raise ValueError(f"affine warp: {name} must be a finite 3x3 matrix with last row [0, 0, 1]")
    return a


def make_affine(map_size_px: Sequence[int], matrix_px_to_world, matrix_world_to_px=None, level: str = "L1") -> dict:
    """A ``warp.json`` dict of an exact affine (both matrices as the source gives them)."""
    return AffineWarp(matrix_px_to_world, matrix_world_to_px, level=level, map_size_px=map_size_px).to_dict()


@register_warp_type("piecewise")
class PiecewiseAffineWarp(Warp):
    """Piecewise-affine homeomorphism over a shared triangulation (PROVISIONAL, L2+)."""

    def __init__(self, control_px, control_world, triangles=None, level=None, map_size_px=None,
                 world_frame="isaac"):
        from scipy.spatial import Delaunay
        self.cp = np.asarray(control_px, float).reshape(-1, 2)
        self.cw = np.asarray(control_world, float).reshape(-1, 2)
        if len(self.cp) != len(self.cw) or len(self.cp) < 3:
            raise ValueError("piecewise warp needs >= 3 matching control points")
        if triangles is None:
            triangles = Delaunay(self.cp).simplices
        self.tri = np.asarray(triangles, int).reshape(-1, 3)
        self.level = level
        self.map_size_px = tuple(map_size_px) if map_size_px is not None else None
        self.world_frame = world_frame
        self._Af, self._Ai = [], []
        signs = []
        for (i, j, k) in self.tri:
            Af = _affine_from_tri(self.cp[[i, j, k]], self.cw[[i, j, k]])
            Ai = _affine_from_tri(self.cw[[i, j, k]], self.cp[[i, j, k]])
            self._Af.append(Af)
            self._Ai.append(Ai)
            signs.append(np.sign(np.linalg.det(Af[:, :2])))
        signs = np.array(signs)
        if not (np.all(signs == signs[0]) and signs[0] != 0):
            raise ValueError("piecewise warp folds (triangle orientation flips): not a homeomorphism")
        self._Af = np.array(self._Af)
        self._Ai = np.array(self._Ai)

    @staticmethod
    def _locate(pts, verts, tri):
        """Index of the containing triangle (or nearest by centroid distance if outside)."""
        A = verts[tri[:, 0]]
        B = verts[tri[:, 1]]
        C = verts[tri[:, 2]]
        idx = np.empty(len(pts), int)
        for n, p in enumerate(pts):
            v0, v1, v2 = C - A, B - A, p - A
            d00 = (v0 * v0).sum(1); d01 = (v0 * v1).sum(1); d11 = (v1 * v1).sum(1)
            d20 = (v2 * v0).sum(1); d21 = (v2 * v1).sum(1)
            den = d00 * d11 - d01 * d01
            with np.errstate(divide="ignore", invalid="ignore"):
                u = (d11 * d20 - d01 * d21) / den
                v = (d00 * d21 - d01 * d20) / den
            inside = (u >= -1e-9) & (v >= -1e-9) & (u + v <= 1 + 1e-9)
            if inside.any():
                idx[n] = int(np.argmax(inside))
            else:
                cen = (A + B + C) / 3.0
                idx[n] = int(np.argmin(((cen - p) ** 2).sum(1)))
        return idx

    def _apply(self, pts, verts, mats):
        idx = self._locate(pts, verts, self.tri)
        M = mats[idx]
        return np.einsum("nij,nj->ni", M[:, :, :2], pts) + M[:, :, 2]

    def _fwd(self, p):
        return self._apply(p, self.cp, self._Af)

    def _inv(self, w):
        return self._apply(w, self.cw, self._Ai)

    def local_scale(self, p_px):
        a, single = _as_pts(p_px)
        idx = self._locate(a, self.cp, self.tri)
        out = np.sqrt(np.abs(np.linalg.det(self._Af[idx][:, :, :2])))
        return out[0] if single else out

    @classmethod
    def from_dict(cls, d: dict) -> "PiecewiseAffineWarp":
        p = d.get("params") or {}
        method = p.get("method", "piecewise_affine")
        if method != "piecewise_affine":
            raise NotImplementedError(f"piecewise warp method {method!r}: add a Warp subclass "
                                      f"and register it with register_warp_type")
        return cls(p["control_px"], p["control_world"], p.get("triangles"), level=d.get("level"),
                   map_size_px=d.get("map_size_px"), world_frame=d.get("world_frame", "isaac"))

    def to_dict(self) -> dict:
        return {"level": self.level, "map_size_px": list(self.map_size_px) if self.map_size_px else None,
                "world_frame": self.world_frame, "type": "piecewise",
                "params": {"method": "piecewise_affine", "control_px": self.cp.tolist(),
                           "control_world": self.cw.tolist(), "triangles": self.tri.tolist()},
                "inverse_params": {"method": "piecewise_affine",
                                   "note": "same triangulation with the roles of control_px and control_world swapped"}}


def _affine_from_tri(src, dst) -> np.ndarray:
    """2x3 affine mapping the 3 src points onto the 3 dst points."""
    S = np.hstack([src, np.ones((3, 1))])
    X = np.linalg.solve(S, dst)  # (3,2)
    return X.T


def _first(d: dict, keys: Iterable[str]):
    for k in keys:
        if k in d and d[k] is not None:
            return d[k]
    return None


def warp_from_dict(d: dict) -> Warp:
    t = d.get("type")
    if t not in _WARP_TYPES:
        raise NotImplementedError(f"warp type {t!r} not supported (known: {sorted(_WARP_TYPES)}); "
                                  f"register a Warp subclass with eval.warp.register_warp_type")
    frame = d.get("world_frame", "isaac")
    if frame != "isaac":
        raise ValueError(f"warp world_frame must be 'isaac', got {frame!r}")
    return _WARP_TYPES[t](d)


def load_warp(src: Union[str, Path, dict]) -> Warp:
    """Load ``warp.json`` (path or already-parsed dict)."""
    if isinstance(src, dict):
        return warp_from_dict(src)
    with open(src) as f:
        return warp_from_dict(json.load(f))


def make_similarity(map_size_px: Sequence[int], s: float, theta_deg: float, px0: Sequence[float],
                    w0: Sequence[float], level: str = "L1", image_y_down: bool = True) -> dict:
    """Build a ``warp.json`` dict for a similarity (as the map generator wrote the L1 warps)."""
    w = SimilarityWarp(s, theta_deg, px0, w0, image_y_down=image_y_down, level=level,
                       map_size_px=map_size_px)
    return w.to_dict()


def fit_similarity(px_pts, world_pts, image_y_down: bool = True, map_size_px=None,
                   level: Optional[str] = None) -> SimilarityWarp:
    """Least-squares (Umeyama) fit of ``world = s R F (p - px0) + w0`` to point pairs."""
    P, _ = _as_pts(px_pts)
    Wp, _ = _as_pts(world_pts)
    if len(P) < 2:
        raise ValueError("need >= 2 point pairs")
    Fm = F if image_y_down else np.eye(2)
    Q = P @ Fm.T  # reflected pixel coordinates; now a proper similarity Q -> W
    mq, mw = Q.mean(0), Wp.mean(0)
    Qc, Wc = Q - mq, Wp - mw
    C = Wc.T @ Qc / len(P)
    U, S, Vt = np.linalg.svd(C)
    D = np.eye(2)
    if np.linalg.det(U @ Vt) < 0:
        D[1, 1] = -1
    R = U @ D @ Vt
    var_q = (Qc ** 2).sum() / len(P)
    s = float(np.trace(np.diag(S) @ D) / var_q)
    th = math.degrees(math.atan2(R[1, 0], R[0, 0]))
    px0 = P.mean(0)
    w0 = mw  # since Q mean maps to W mean and px0 = mean(P) <-> mq = F px0
    return SimilarityWarp(s, th, px0, w0, image_y_down=image_y_down, map_size_px=map_size_px, level=level)


def save_warp(d: Union[dict, Warp], path: Union[str, Path]) -> None:
    if isinstance(d, Warp):
        d = d.to_dict()
    load_warp(d)  # validate
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w") as f:
        json.dump(d, f, indent=1)
