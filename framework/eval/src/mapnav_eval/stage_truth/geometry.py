"""The pinned geometry product: the collision triangles of one stage inside one floor's box (numpy only).

A product is what the extraction (``extract.py``, the only module that needs ``pxr``) took from a stage: every triangle
PhysX would collide with inside an xy region and a z band, in world metres, float32 as PhysX cooks them, each with its
owner (the collider prim it came from), and the provenance that pins it (the stage's identity, the extractor's sha256,
the pxr version, the region and band, what was left out and why). Everything after it (``raster``, ``field``,
``truth``) reads only this file, so the truth of a stage is reproducible from the product alone, without pxr.

File: ``.npz`` with ``triangles`` float32 (N, 3, 3), ``owner`` int32 (N,) and ``meta`` uint8 (a UTF-8 JSON document:
schema, owners, provenance, and the door elements when there are any), written and read with ``allow_pickle=False``.
Its identity is ``content_sha256``: one sha256 over the schema, the two arrays' bytes and the canonical JSON of
``meta`` (``digest`` taken out), checked on every load, so a product edited after it was made is refused.

Doors (fw-27 (1), ``operable``): a product may list the physical doors its triangles hold (``doors``: each
``{"id": the door's id, "kind": "doors", "elements": [its door elements' paths], "owners": [owner indices],
"footprint": [ring, ...] (``door_footprint``: the union of its triangles' floor projections as cells of
``FOOTPRINT_CELL_M``, merged into axis-aligned rectangles, each ring [[x, y] x 4]), "centre": [x, y] (the cells' mean),
"level_m": its lowest z, "top_m": its highest z, "global_id": its IFC GlobalId or None}``), and each such owner names its
door (``owners[k]["door"]``). One physical door is one door (``group_doors``): the door elements that share an IFC
GlobalId (a leaf and its ``__glass`` sibling) are one door, its id the smallest of their paths; an element with no
GlobalId is a door of its own. The triangles stay (the stage holds the door, closed); the truth leaves them out
(``truth_triangles``: every door open). A product with no door hashes as before (the doors enter ``content_sha256``
only when there are any).
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np

SCHEMA = "mapnav.stage_geometry/1"
BAD_PRODUCT = "STAGE_GEOMETRY_BAD"
# Round shapes (sphere, cylinder, capsule, cone) are cut into this many sides around their axis, on polygons drawn
# around the true circle (not inside it), so the triangles always contain the shape; the largest overshoot is
# radius x (1 / cos(pi / N) - 1), 0.48% of the radius at 32 (stated in each product's provenance).
ROUND_SIDES = 32


class GeometryError(ValueError):
    """A product that cannot be used: wrong schema, wrong shapes, a number that is not finite, a digest that does not
    match. ``code`` is ``STAGE_GEOMETRY_BAD``."""

    def __init__(self, msg: str):
        super().__init__(f"{BAD_PRODUCT}: {msg}")
        self.code = BAD_PRODUCT


def _canonical(value) -> bytes:
    return json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False).encode()


@dataclass(frozen=True)
class GeometryProduct:
    """Collision triangles with their owners and provenance (module docstring)."""
    triangles: np.ndarray               # float32 (N, 3, 3): world metres, z up
    owner: np.ndarray                   # int32 (N,): index into owners
    owners: List[dict]                  # one per collider: {"path", "type", "approximation", ...}
    provenance: dict                    # region, band, stage identity, extractor, pxr version, exclusions
    digest: str = field(default="")
    doors: List[dict] = field(default_factory=list)   # the operable elements its triangles hold (module docstring)

    def __post_init__(self):
        tri = np.ascontiguousarray(self.triangles, dtype=np.float32)
        own = np.ascontiguousarray(self.owner, dtype=np.int32)
        object.__setattr__(self, "triangles", tri)
        object.__setattr__(self, "owner", own)
        problems = validate(tri, own, self.owners, self.provenance) + validate_doors(self.doors, self.owners)
        if problems:
            raise GeometryError("; ".join(problems))
        want = content_sha256(tri, own, self.owners, self.provenance, self.doors)
        if self.digest and self.digest != want:
            raise GeometryError(f"content sha256 {want} does not match the recorded {self.digest}")
        object.__setattr__(self, "digest", want)

    @property
    def region(self) -> Tuple[float, float, float, float]:
        """(xmin, xmax, ymin, ymax) of the floor's box."""
        return tuple(float(v) for v in self.provenance["region_xy"])

    @property
    def band(self) -> Tuple[float, float]:
        """(zmin, zmax) of the floor's band."""
        return tuple(float(v) for v in self.provenance["band_z"])

    def meta(self) -> dict:
        out = {"schema": SCHEMA, "owners": self.owners, "provenance": self.provenance, "digest": self.digest}
        if self.doors:
            out["doors"] = self.doors
        return out

    def door_owner_mask(self) -> np.ndarray:
        """(N,) bool: the triangles of a door element (an owner that names its ``door``)."""
        door_owner = np.array([bool(o.get("door")) for o in self.owners], bool)
        return door_owner[self.owner] if len(self.owner) else np.zeros(0, bool)

    def truth_triangles(self, closed: Iterable[str] = ()) -> np.ndarray:
        """The triangles the truth counts as solid: every triangle but a door element's (fw-27 (1): every door can be
        opened), except the doors named in ``closed`` (ids of ``doors``), which stay solid; an unknown id is refused."""
        closed = set(closed)
        unknown = closed - {d["id"] for d in self.doors}
        if unknown:
            raise GeometryError(f"no door {sorted(unknown)} in this product")
        keep = ~self.door_owner_mask()
        if closed:
            ids = np.array([o.get("door") in closed for o in self.owners], bool)
            keep |= ids[self.owner]
        return self.triangles[keep]

    def save(self, path) -> Path:
        """Write the product (``allow_pickle`` never needed to read it back)."""
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = np.frombuffer(_canonical(self.meta()), dtype=np.uint8)
        tmp = path.with_name(path.name + ".tmp.npz")
        np.savez(tmp, triangles=self.triangles, owner=self.owner, meta=meta)
        tmp.replace(path)
        return path

    def identity(self) -> dict:
        """What a truth record names of its geometry."""
        p = self.provenance
        return {"schema": SCHEMA, "content_sha256": self.digest, "triangles": int(len(self.triangles)),
                "source": p.get("source"), "stage_sha256": (p.get("stage") or {}).get("stage_sha256"),
                "extractor_sha256": (p.get("extractor") or {}).get("sha256"), "pxr_version": p.get("pxr_version"),
                "region_xy": list(self.region), "band_z": list(self.band), "doors": len(self.doors)}


def content_sha256(triangles: np.ndarray, owner: np.ndarray, owners: Sequence[dict], provenance: dict,
                   doors: Sequence[dict] = ()) -> str:
    h = hashlib.sha256()
    h.update(SCHEMA.encode() + b"\n")
    for arr in (np.ascontiguousarray(triangles, dtype=np.float32), np.ascontiguousarray(owner, dtype=np.int32)):
        h.update(f"{arr.dtype.str}{arr.shape}\n".encode())
        h.update(arr.tobytes())
    doc = {"owners": list(owners), "provenance": provenance}
    if doors:                                   # a product with no door hashes as before fw-27
        doc["doors"] = list(doors)
    h.update(_canonical(doc))
    return h.hexdigest()


DOOR_KEYS = {"id", "kind", "elements", "owners", "footprint", "centre", "level_m", "top_m", "global_id"}
FOOTPRINT_CELL_M = 0.05     # a door footprint's cell: the union of its triangles' projections, on this grid (pending review)


def validate_doors(doors, owners) -> List[str]:
    """What is wrong with a product's door list (empty: nothing): each door its keys (``DOOR_KEYS``), a unique id, its
    owners existing and each naming it, a footprint of three or more finite points, a finite centre, level and top;
    and every owner that names a door is one of that door's."""
    out = []
    if not isinstance(doors, list):
        return ["doors must be a list"]
    seen, claimed = set(), {}
    for k, d in enumerate(doors):
        if not isinstance(d, dict) or set(d) != DOOR_KEYS:
            out.append(f"door {k} must hold exactly {sorted(DOOR_KEYS)}")
            continue
        if not isinstance(d["id"], str) or not d["id"] or d["id"] in seen:
            out.append(f"door {k}: its id must be a unique non-empty string")
        seen.add(d["id"])
        if not (isinstance(d["owners"], list) and d["owners"] and all(isinstance(i, int) and 0 <= i < len(owners)
                                                                      for i in d["owners"])):
            out.append(f"door {d['id']}: owners must be indices of the owners list")
        else:
            for i in d["owners"]:
                claimed[i] = d["id"]
                if owners[i].get("door") != d["id"]:
                    out.append(f"door {d['id']}: owner {i} does not name it")
        fp = d["footprint"]
        if not (isinstance(fp, list) and fp and all(isinstance(r, list) and len(r) >= 3 and all(
                isinstance(q, list) and len(q) == 2 and all(_finite(v) for v in q) for q in r) for r in fp)):
            out.append(f"door {d['id']}: its footprint must be one or more rings of three or more finite [x, y]")
        el = d["elements"]
        if not (isinstance(el, list) and el and all(isinstance(e, str) and e for e in el) and el == sorted(set(el))
                and d["id"] == el[0]):
            out.append(f"door {d['id']}: its elements must be its sorted element paths, the first its id")
        c = d["centre"]
        if not (isinstance(c, list) and len(c) == 2 and all(_finite(v) for v in c)):
            out.append(f"door {d['id']}: its centre must be a finite [x, y]")
        if not (_finite(d["level_m"]) and _finite(d["top_m"]) and d["top_m"] >= d["level_m"]):
            out.append(f"door {d['id']}: level_m and top_m must be finite, top over level")
    if isinstance(owners, list):
        for i, o in enumerate(owners):
            if isinstance(o, dict) and o.get("door") and claimed.get(i) != o["door"]:
                out.append(f"owner {i} names door {o['door']}, which does not list it")
    return out


def _finite(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v)


def validate(triangles: np.ndarray, owner: np.ndarray, owners, provenance) -> List[str]:
    """What is wrong with a product's parts (empty: nothing)."""
    out = []
    if triangles.ndim != 3 or triangles.shape[1:] != (3, 3):
        out.append(f"triangles must be (N, 3, 3), not {triangles.shape}")
    elif not np.isfinite(triangles).all():
        out.append("triangles hold a number that is not finite")
    if owner.ndim != 1 or (triangles.ndim == 3 and len(owner) != len(triangles)):
        out.append("owner must hold one index per triangle")
    if not isinstance(owners, list) or not all(isinstance(o, dict) and isinstance(o.get("path"), str) for o in owners):
        out.append("owners must be a list of objects with a path")
    elif len(owner) and (owner.min() < 0 or owner.max() >= len(owners)):
        out.append("an owner index lies outside the owners list")
    if not isinstance(provenance, dict):
        return out + ["provenance must be an object"]
    for key, n in (("region_xy", 4), ("band_z", 2)):
        v = provenance.get(key)
        if not (isinstance(v, (list, tuple)) and len(v) == n and all(isinstance(x, (int, float)) and math.isfinite(x)
                                                                       for x in v)):
            out.append(f"provenance.{key} must be {n} finite numbers")
    if not out:
        x0, x1, y0, y1 = provenance["region_xy"]
        z0, z1 = provenance["band_z"]
        if not (x1 > x0 and y1 > y0 and z1 > z0):
            out.append("region_xy and band_z must be (min, max) with max > min")
    if not isinstance(provenance.get("source"), str):
        out.append("provenance.source must name where the triangles came from")
    return out


def load(path) -> GeometryProduct:
    """Read a product, refusing a wrong schema, wrong shapes or a digest that does not match its content."""
    try:
        with np.load(Path(path), allow_pickle=False) as z:
            if set(z.files) != {"triangles", "owner", "meta"}:
                raise GeometryError(f"{path}: arrays {sorted(z.files)}, not triangles, owner and meta")
            meta = json.loads(z["meta"].tobytes().decode("utf-8"))
            tri, own = z["triangles"], z["owner"]
    except (OSError, ValueError) as exc:
        if isinstance(exc, GeometryError):
            raise
        raise GeometryError(f"{path}: {exc}") from exc
    if not isinstance(meta, dict) or meta.get("schema") != SCHEMA:
        raise GeometryError(f"{path}: not a {SCHEMA} product")
    if tri.dtype != np.float32 or own.dtype != np.int32:
        raise GeometryError(f"{path}: triangles must be float32 and owner int32")
    return GeometryProduct(tri, own, meta.get("owners"), meta.get("provenance"), digest=str(meta.get("digest") or "?"),
                           doors=meta.get("doors", []))


# ------------------------------------------------------------------------------------------------ shapes as triangles
_BOX_FACES = np.array([[0, 1, 3], [0, 3, 2], [4, 6, 7], [4, 7, 5], [0, 4, 5], [0, 5, 1],
                       [2, 3, 7], [2, 7, 6], [0, 2, 6], [0, 6, 4], [1, 5, 7], [1, 7, 3]])


def box_triangles(lo: Sequence[float], hi: Sequence[float], matrix: Optional[np.ndarray] = None) -> np.ndarray:
    """The 12 triangles of the box lo..hi (local), mapped by the row-vector 4x4 ``matrix`` (USD's convention)."""
    lo, hi = np.asarray(lo, float), np.asarray(hi, float)
    corners = np.array([[(hi if i & 4 else lo)[0], (hi if i & 2 else lo)[1], (hi if i & 1 else lo)[2]]
                        for i in range(8)])
    return transform(corners, matrix)[_BOX_FACES]


def transform(points: np.ndarray, matrix: Optional[np.ndarray]) -> np.ndarray:
    """Points (N, 3) through a row-vector 4x4 matrix (p' = [p, 1] M), as USD's ``Gf.Matrix4d`` does."""
    points = np.asarray(points, float)
    if matrix is None:
        return points
    m = np.asarray(matrix, float)
    out = points @ m[:3, :3] + m[3, :3]
    w = points @ m[:3, 3] + m[3, 3]
    if not np.allclose(w, 1.0):
        raise GeometryError("a projective transform is not a placement")
    return out


_AXIS_ORDER = {"Z": [0, 1, 2], "X": [2, 0, 1], "Y": [1, 2, 0]}


def _along(local: np.ndarray, axis: str) -> np.ndarray:
    """Points of a shape built along local z, turned so that local z lies along USD's ``axis`` (X, Y or Z)."""
    if axis not in _AXIS_ORDER:
        raise GeometryError(f"axis {axis!r} is not X, Y or Z")
    return local.reshape(-1, 3)[:, _AXIS_ORDER[axis]]


def _ring(radius: float, z: float, sides: int) -> np.ndarray:
    a = 2 * np.pi * (np.arange(sides) + 0.5) / sides
    rr = radius / math.cos(math.pi / sides)             # around the circle, so the polygon holds it
    return np.stack([rr * np.cos(a), rr * np.sin(a), np.full(sides, z)], axis=1)


def _loft(rings: List[np.ndarray], cap_bottom: bool, cap_top: bool) -> np.ndarray:
    """Triangles joining consecutive rings of equal size (a point ring is a ring of one repeated point), capped."""
    tris = []
    n = len(rings[0])
    for a, b in zip(rings[:-1], rings[1:]):
        for i in range(n):
            j = (i + 1) % n
            tris.append([a[i], a[j], b[j]])
            tris.append([a[i], b[j], b[i]])
    for ring, cap in ((rings[0], cap_bottom), (rings[-1], cap_top)):
        if cap:
            c = ring.mean(axis=0)
            tris += [[c, ring[i], ring[(i + 1) % n]] for i in range(n)]
    return np.asarray(tris, float)


def cylinder_triangles(radius: float, height: float, axis: str = "Z", matrix=None, sides: int = ROUND_SIDES):
    rings = [_ring(radius, -height / 2, sides), _ring(radius, height / 2, sides)]
    local = _along(_loft(rings, True, True), axis)
    return transform(local, matrix).reshape(-1, 3, 3)


def cone_triangles(radius: float, height: float, axis: str = "Z", matrix=None, sides: int = ROUND_SIDES):
    """USD's cone: base at -height/2, apex at +height/2."""
    base = _ring(radius, -height / 2, sides)
    apex = np.tile([0.0, 0.0, height / 2], (sides, 1))
    local = _along(_loft([base, apex], True, False), axis)
    return transform(local, matrix).reshape(-1, 3, 3)


def _cap_rings(radius: float, z0: float, sign: int, sides: int) -> List[np.ndarray]:
    """A hemisphere's rings from its equator at z0 to its pole, drawn around the sphere (each latitude step's
    polygon pushed out by 1/cos of half the step, as the sides are)."""
    steps = max(2, sides // 4)
    push = 1.0 / math.cos(math.pi / (4 * steps))
    rings = []
    for k in range(steps + 1):
        phi = (math.pi / 2) * k / steps
        r = radius * math.cos(phi) * push
        z = z0 + sign * radius * math.sin(phi) * push
        rings.append(_ring(r, z, sides) if k < steps else np.tile([0.0, 0.0, z], (sides, 1)))
    return rings


def sphere_triangles(radius: float, matrix=None, sides: int = ROUND_SIDES):
    lower = _cap_rings(radius, 0.0, -1, sides)[::-1]
    upper = _cap_rings(radius, 0.0, +1, sides)
    local = _loft(lower + upper[1:], False, False)
    return transform(local.reshape(-1, 3), matrix).reshape(-1, 3, 3)


def capsule_triangles(radius: float, height: float, axis: str = "Z", matrix=None, sides: int = ROUND_SIDES):
    """USD's capsule: a cylinder of ``height`` with a hemisphere of ``radius`` at each end."""
    lower = _cap_rings(radius, -height / 2, -1, sides)[::-1]
    upper = _cap_rings(radius, height / 2, +1, sides)
    local = _along(_loft(lower + upper, False, False), axis)
    return transform(local, matrix).reshape(-1, 3, 3)


def polygon_mesh_triangles(points: np.ndarray, counts: Sequence[int], indices: Sequence[int]) -> np.ndarray:
    """A polygon mesh's faces as triangles, each face fanned from its first vertex (the cage USD hands PhysX). A face
    of fewer than three vertices is dropped."""
    points = np.asarray(points, float)
    counts = np.asarray(counts, dtype=np.int64)
    indices = np.asarray(indices, dtype=np.int64)
    if counts.sum() != len(indices):
        raise GeometryError("faceVertexCounts do not add up to faceVertexIndices")
    if len(indices) and (indices.min() < 0 or indices.max() >= len(points)):
        raise GeometryError("a face index lies outside the points")
    starts = np.concatenate([[0], np.cumsum(counts)[:-1]])
    keep = counts >= 3
    starts, counts = starts[keep], counts[keep]
    ntri = counts - 2
    face = np.repeat(np.arange(len(counts)), ntri)
    k = np.arange(ntri.sum()) - np.repeat(np.cumsum(ntri) - ntri, ntri)
    a = indices[starts[face]]
    b = indices[starts[face] + k + 1]
    c = indices[starts[face] + k + 2]
    return np.stack([points[a], points[b], points[c]], axis=1)


def convex_hull_triangles(points: np.ndarray, tol: float = 1e-7) -> np.ndarray:
    """The triangles of the convex hull of ``points`` (an incremental hull; a flat point set gives its two-sided
    polygon, fewer than three distinct points none). PhysX's own hull keeps at most 64 vertices (its default), so the
    stage's solid may be slightly smaller than this hull; this one always contains the points."""
    pts = np.unique(np.round(np.asarray(points, float), 9), axis=0)
    if len(pts) < 3:
        return np.zeros((0, 3, 3))
    scale = max(1.0, float(np.abs(pts).max()))
    eps = tol * scale
    c = pts.mean(axis=0)
    x = pts - c
    # a flat set: its 2D hull in its plane
    _, s, vt = np.linalg.svd(x, full_matrices=False)
    if s[1] <= eps:
        return np.zeros((0, 3, 3))
    if s[2] <= eps * max(1.0, len(pts) ** 0.5):
        uv = x @ vt[:2].T
        order = _hull2d(uv)
        ring = pts[order]
        if len(ring) < 3:
            return np.zeros((0, 3, 3))
        return np.array([[ring[0], ring[i], ring[i + 1]] for i in range(1, len(ring) - 1)])
    faces = _hull3d(pts, eps)
    return pts[np.asarray(faces)]


def _hull2d(uv: np.ndarray) -> List[int]:
    order = np.lexsort((uv[:, 1], uv[:, 0]))

    def cross(o, a, b):
        return (uv[a, 0] - uv[o, 0]) * (uv[b, 1] - uv[o, 1]) - (uv[a, 1] - uv[o, 1]) * (uv[b, 0] - uv[o, 0])
    lower, upper = [], []
    for i in order:
        while len(lower) >= 2 and cross(lower[-2], lower[-1], i) <= 0:
            lower.pop()
        lower.append(int(i))
    for i in order[::-1]:
        while len(upper) >= 2 and cross(upper[-2], upper[-1], i) <= 0:
            upper.pop()
        upper.append(int(i))
    return lower[:-1] + upper[:-1]


def _hull3d(pts: np.ndarray, eps: float) -> List[Tuple[int, int, int]]:
    """Incremental 3D convex hull (faces oriented outward)."""
    n = len(pts)
    i0 = 0
    i1 = int(np.argmax(np.linalg.norm(pts - pts[i0], axis=1)))
    d = np.linalg.norm(np.cross(pts - pts[i0], pts[i1] - pts[i0]), axis=1)
    i2 = int(np.argmax(d))
    nrm = np.cross(pts[i1] - pts[i0], pts[i2] - pts[i0])
    i3 = int(np.argmax(np.abs((pts - pts[i0]) @ nrm)))
    simplex = [i0, i1, i2, i3]
    centre = pts[simplex].mean(axis=0)
    faces: Dict[Tuple[int, int, int], Tuple[np.ndarray, float]] = {}

    def add(a, b, c):
        nv = np.cross(pts[b] - pts[a], pts[c] - pts[a])
        if np.dot(nv, pts[a] - centre) < 0:
            b, c = c, b
            nv = -nv
        norm = np.linalg.norm(nv)
        if norm == 0:
            return
        nv = nv / norm
        faces[(a, b, c)] = (nv, float(np.dot(nv, pts[a])))
    for f in ((0, 1, 2), (0, 1, 3), (0, 2, 3), (1, 2, 3)):
        add(*(simplex[k] for k in f))
    order = [i for i in np.argsort(-np.linalg.norm(pts - centre, axis=1)) if i not in simplex]
    for p in order:
        visible = [f for f, (nv, off) in faces.items() if np.dot(nv, pts[p]) - off > eps]
        if not visible:
            continue
        edges: Dict[Tuple[int, int], int] = {}
        for f in visible:
            for e in ((f[0], f[1]), (f[1], f[2]), (f[2], f[0])):
                key = (min(e), max(e))
                edges[key] = edges.get(key, 0) + 1
            del faces[f]
        for (a, b), count in edges.items():
            if count == 1:
                add(a, b, int(p))
    return list(faces.keys())


# ------------------------------------------------------------------------------------------------ products from boxes
def from_boxes(boxes: Iterable[Sequence[float]], region: Sequence[float], *, ground_z: Optional[float] = 0.0,
               band: Tuple[float, float] = (-1.0, 5.0), source: str = "boxes",
               doors: Optional[Dict[int, str]] = None) -> GeometryProduct:
    """A product of axis-aligned boxes (xmin, xmax, ymin, ymax, zmin, zmax), the CPU box world's solids, on a flat
    ground at ``ground_z`` over ``region`` (None: no ground). ``doors``: {box index: door id}, those boxes door
    elements (``door_record``). No pxr: the box world's truth and the tests use it."""
    doors = dict(doors or {})
    tris, owner, owners = [], [], []
    if ground_z is not None:
        x0, x1, y0, y1 = region
        g = np.array([[x0, y0, ground_z], [x1, y0, ground_z], [x1, y1, ground_z], [x0, y1, ground_z]])
        tris += [g[[0, 1, 2]], g[[0, 2, 3]]]
        owner += [0, 0]
        owners.append({"path": "ground", "type": "Plane", "approximation": "plane"})
    for k, b in enumerate(boxes):
        b = [float(v) for v in b]
        if len(b) != 6 or not (b[1] > b[0] and b[3] > b[2] and b[5] >= b[4]):
            raise GeometryError(f"box {k} must be (xmin, xmax, ymin, ymax, zmin, zmax) with max >= min")
        t = box_triangles((b[0], b[2], b[4]), (b[1], b[3], b[5]))
        owner += [len(owners)] * len(t)
        owners.append({"path": f"box/{k}", "type": "Cube", "approximation": "box",
                       **({"door": doors[k]} if k in doors else {})})
        tris += list(t)
    arr = np.asarray(tris, dtype=np.float32).reshape(-1, 3, 3)
    own = np.asarray(owner, dtype=np.int32)
    prov = {"source": source, "region_xy": [float(v) for v in region], "band_z": [float(band[0]), float(band[1])],
            "round_sides": ROUND_SIDES}
    return GeometryProduct(arr, own, owners, prov, doors=door_records(arr, own, owners))


def group_doors(owners: Sequence[dict], global_ids: Optional[Dict[str, Optional[str]]] = None) -> Dict[str, dict]:
    """One physical door, one door (module docstring): the door elements the owners name (``owners[k]["door"]``: the
    element's path) grouped by IFC GlobalId (``global_ids``: element path -> GlobalId or None; an element with none
    is a door of its own); each owner is renamed to its door's id (the smallest of its elements' paths). Returns
    {door id: {"elements": [paths], "global_id": GlobalId or None}}."""
    gids = dict(global_ids or {})
    by_key: Dict[str, List[str]] = {}
    for o in owners:
        e = o.get("door")
        if e:
            g = gids.get(e)
            key = f"gid:{g}" if g else f"path:{e}"
            if e not in by_key.setdefault(key, []):
                by_key[key].append(e)
    door_of, out = {}, {}
    for key, elements in by_key.items():
        elements = sorted(elements)
        out[elements[0]] = {"elements": elements, "global_id": gids.get(elements[0])}
        door_of.update({e: elements[0] for e in elements})
    for o in owners:
        if o.get("door"):
            o["door"] = door_of[o["door"]]
    return dict(sorted(out.items()))


def door_footprint(triangles: np.ndarray, cell: float = FOOTPRINT_CELL_M) -> List[List[List[float]]]:
    """A door's footprint: the union of its triangles' projections onto the floor plane, as the cells of a grid of
    ``cell`` metres (origin 0, 0) that a point of a triangle falls in (each triangle sampled on a lattice of at most
    half a cell, its edges included, so a vertical face's projection, a segment, keeps its cells; each point moved a
    ten-thousandth of a cell toward the mean of the points, so a side on a grid line keeps to the cells inside it),
    merged into axis-aligned rectangles (each row's runs of cells, then runs of rows with the same run); rings
    counter-clockwise, sorted. Never the convex hull: a swung leaf beside its frame covers its L, not the square round
    it."""
    t = np.asarray(triangles, float).reshape(-1, 3, 3)[:, :, :2]
    if not len(t):
        raise GeometryError("a door footprint needs triangles")
    a, b, c = t[:, 0], t[:, 1], t[:, 2]
    longest = np.max(np.stack([np.linalg.norm(b - a, axis=1), np.linalg.norm(c - b, axis=1),
                               np.linalg.norm(a - c, axis=1)]), axis=0)
    n = np.maximum(1, np.ceil(longest / (cell / 2.0)).astype(int))
    pts = []
    for k in np.unique(n):
        sel = n == k
        i, j = np.meshgrid(np.arange(k + 1), np.arange(k + 1), indexing="ij")
        keep = i + j <= k
        u, v = (i[keep] / k)[None, :, None], (j[keep] / k)[None, :, None]
        aa, bb, cc = a[sel][:, None, :], b[sel][:, None, :], c[sel][:, None, :]
        pts.append((aa + u * (bb - aa) + v * (cc - aa)).reshape(-1, 2))
    q = np.round(np.concatenate(pts) / cell, 6)          # in cells; a point on a grid line, exactly on it
    centre = q.mean(axis=0)
    q = q + np.sign(centre - q) * 1e-4                   # a hair toward the door's centre: a side on a grid line
    cells = np.unique(np.floor(q).astype(np.int64), axis=0)   # keeps to the cells inside it
    rows: Dict[int, List[Tuple[int, int]]] = {}
    for iy in np.unique(cells[:, 1]):
        xs = np.sort(cells[cells[:, 1] == iy, 0])
        cuts = np.flatnonzero(np.diff(xs) > 1)
        starts = np.concatenate([[xs[0]], xs[cuts + 1]])
        ends = np.concatenate([xs[cuts], [xs[-1]]])
        rows[int(iy)] = [(int(s0), int(e0)) for s0, e0 in zip(starts, ends)]
    rects: List[Tuple[int, int, int, int]] = []
    open_: Dict[Tuple[int, int], int] = {}
    prev = None
    for iy in sorted(rows) + [None]:
        runs = set(rows[iy]) if iy is not None else set()
        cont = prev is not None and iy == prev + 1
        for run, y0 in list(open_.items()):
            if not (cont and run in runs):
                rects.append((run[0], y0, run[1], prev))
                del open_[run]
        for run in runs:
            if run not in open_:
                open_[run] = iy
        prev = iy
    out = []
    for x0, y0, x1, y1 in sorted(rects, key=lambda r: (r[1], r[0])):
        lo_x, lo_y, hi_x, hi_y = (round(x0 * cell, 4), round(y0 * cell, 4), round((x1 + 1) * cell, 4),
                                  round((y1 + 1) * cell, 4))
        out.append([[lo_x, lo_y], [hi_x, lo_y], [hi_x, hi_y], [lo_x, hi_y]])
    return out


def door_record(door_id: str, owner_ids: Sequence[int], triangles: np.ndarray, global_id: Optional[str] = None,
                elements: Optional[Sequence[str]] = None) -> dict:
    """One door's record (module docstring) from its triangles: its footprint (``door_footprint``), its centre (the
    footprint's area centroid), the lowest and highest z."""
    pts = np.asarray(triangles, float).reshape(-1, 3)
    rings = door_footprint(triangles)
    area = sum((r[1][0] - r[0][0]) * (r[2][1] - r[1][1]) for r in rings)
    cx = sum((r[1][0] - r[0][0]) * (r[2][1] - r[1][1]) * (r[0][0] + r[1][0]) / 2 for r in rings) / area
    cy = sum((r[1][0] - r[0][0]) * (r[2][1] - r[1][1]) * (r[1][1] + r[2][1]) / 2 for r in rings) / area
    return {"id": door_id, "kind": "doors", "elements": sorted(set(elements or [door_id])),
            "owners": sorted(int(i) for i in owner_ids), "footprint": rings,
            "centre": [round(float(cx), 4), round(float(cy), 4)],
            "level_m": round(float(pts[:, 2].min()), 4), "top_m": round(float(pts[:, 2].max()), 4),
            "global_id": global_id}


def door_records(triangles: np.ndarray, owner: np.ndarray, owners: Sequence[dict],
                 groups: Optional[Dict[str, dict]] = None) -> List[dict]:
    """Every door of a product's parts (each owner naming its ``door``), by id (``door_record``); ``groups``: the
    doors ``group_doors`` made ({door id: {"elements", "global_id"}}), else each id a door of its own."""
    by: Dict[str, List[int]] = {}
    for i, o in enumerate(owners):
        if o.get("door"):
            by.setdefault(o["door"], []).append(i)
    out = []
    for did in sorted(by):
        sel = np.isin(owner, by[did])
        if not sel.any():
            raise GeometryError(f"door {did} has no triangle")
        g = (groups or {}).get(did, {})
        out.append(door_record(did, by[did], triangles[sel], g.get("global_id"), g.get("elements")))
    return out


__all__ = ["BAD_PRODUCT", "DOOR_KEYS", "FOOTPRINT_CELL_M", "GeometryError", "door_footprint", "door_record", "door_records", "group_doors", "validate_doors", "GeometryProduct", "ROUND_SIDES", "SCHEMA", "box_triangles",
           "capsule_triangles", "cone_triangles", "content_sha256", "convex_hull_triangles", "cylinder_triangles",
           "from_boxes", "load", "polygon_mesh_triangles", "sphere_triangles", "transform", "validate"]
