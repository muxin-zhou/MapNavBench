"""Collision triangles into column spans: what is solid over each cell of a square grid, exactly (numpy only).

The grid covers the product's region with square cells of side ``cell_m``; cell (i, j) is
[x0 + i c, x0 + (i + 1) c] x [y0 + j c, y0 + (j + 1) c], its centre at + c/2. For every triangle and every cell it
touches, the part of the triangle inside the cell's column (and the product's band) is found exactly: its lowest and
highest z are taken over the vertices of that clipped polygon, which are the triangle's vertices inside the column,
its edges' crossings of the column's six faces, and the column's twelve edges' crossings of the triangle. So a
triangle that touches a cell anywhere counts over the whole cell (a cell is never emptier than the geometry), and no
height is rounded: heights are the triangles' own float32 values.

The pieces of one column are merged where they overlap or lie within ``MERGE_GAP_M`` of each other, into spans
(bottom, top) sorted upward; each span keeps the vertical part of the normal of the triangle that forms its top (the
most level one where several reach it), which the slope rule reads. A triangle is a sheet, so a closed solid (a slab,
a wall) gives spans at its faces and an empty inside, as PhysX's triangle meshes are hollow; the walkable field never
needs the inside (no body fits in a slab, and a wall's faces block a body before its centre reaches the inside).
"""
from __future__ import annotations

from dataclasses import dataclass
import math
from typing import List, Optional, Tuple

import numpy as np

MERGE_GAP_M = 0.001          # pieces of a column closer than this are one span (1 mm: float32 seams of one surface)
SPLIT_CELLS = 256            # triangles wider than this many cells are halved first (memory: one piece's pairs fit a
                             # chunk); the cells a triangle is tested in are those of its exact xy projection, row by row
EPS_M = 1e-6                 # a point this close to a column face counts as inside it
PAIR_CHUNK = 400_000         # (triangle, cell) pairs computed at once (memory)


@dataclass(frozen=True)
class Grid:
    """The square grid over a region."""
    x0: float
    y0: float
    cell_m: float
    nx: int
    ny: int

    @classmethod
    def over(cls, region, cell_m: float) -> "Grid":
        x0, x1, y0, y1 = (float(v) for v in region)
        if not cell_m > 0:
            raise ValueError("cell_m must be positive")
        nx, ny = int(math.ceil((x1 - x0) / cell_m - 1e-9)), int(math.ceil((y1 - y0) / cell_m - 1e-9))
        return cls(x0, y0, float(cell_m), max(1, nx), max(1, ny))

    @property
    def columns(self) -> int:
        return self.nx * self.ny

    def centre(self, i, j) -> Tuple[np.ndarray, np.ndarray]:
        return self.x0 + (np.asarray(i) + 0.5) * self.cell_m, self.y0 + (np.asarray(j) + 0.5) * self.cell_m

    def index(self, x: float, y: float) -> Optional[Tuple[int, int]]:
        """The cell holding (x, y), or None outside the grid."""
        i = int(math.floor((x - self.x0) / self.cell_m))
        j = int(math.floor((y - self.y0) / self.cell_m))
        if 0 <= i < self.nx and 0 <= j < self.ny:
            return i, j
        return None

    def as_dict(self) -> dict:
        return {"x0": self.x0, "y0": self.y0, "cell_m": self.cell_m, "nx": self.nx, "ny": self.ny}


@dataclass
class ColumnSpans:
    """Spans of every column, sorted by column then height (column = j * nx + i)."""
    grid: Grid
    band: Tuple[float, float]
    col: np.ndarray            # int64 (S,)
    bottom: np.ndarray         # float32 (S,)
    top: np.ndarray            # float32 (S,)
    top_nz: np.ndarray         # float32 (S,): |normal z| of the triangle forming the top
    pairs: int = 0             # (triangle, cell) pairs tested

    def merged(self, gap_m: float) -> "ColumnSpans":
        """Spans of a column closer than ``gap_m`` joined (a body of that height fits in no smaller gap)."""
        if len(self.col) == 0:
            return self
        col, bot, top, nz = _merge(self.col, self.bottom, self.top, self.top_nz, gap_m, self.band)
        return ColumnSpans(self.grid, self.band, col, bot, top, nz, self.pairs)

    def layers(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Dense (K, ny, nx) arrays of bottom, top and top normal z, NaN where a column has fewer than K spans."""
        g = self.grid
        n = np.bincount(self.col, minlength=g.columns)
        k = int(n.max()) if len(n) else 0
        first = np.concatenate([[0], np.cumsum(n)[:-1]])
        rank = np.arange(len(self.col)) - first[self.col]
        out = []
        for arr in (self.bottom, self.top, self.top_nz):
            dense = np.full((max(k, 1), g.columns), np.nan, dtype=np.float32)
            dense[rank, self.col] = arr
            out.append(dense.reshape(max(k, 1), g.ny, g.nx))
        return tuple(out)


def rasterize(triangles: np.ndarray, region, band, cell_m: float) -> ColumnSpans:
    """The column spans of ``triangles`` over the grid of ``region`` at ``cell_m``, inside ``band`` (module docstring)."""
    grid = Grid.over(region, cell_m)
    z0, z1 = float(band[0]), float(band[1])
    x0, y0 = grid.x0, grid.y0
    x1, y1 = x0 + grid.nx * cell_m, y0 + grid.ny * cell_m
    tri = np.asarray(triangles, dtype=np.float64).reshape(-1, 3, 3)
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    keep = ((hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1) & (hi[:, 2] >= z0)
            & (lo[:, 2] <= z1))
    n = np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0])
    keep &= np.linalg.norm(n, axis=1) > 1e-12              # a triangle of no area: PhysX's cooking drops it too
    tri = tri[keep]
    tri = _clip_to_box(tri, (x0, x1, y0, y1, z0, z1))
    tri = _split(tri, SPLIT_CELLS * cell_m)
    ext = tri.max(axis=1) - tri.min(axis=1) if len(tri) else np.zeros((0, 3))
    est = (ext[:, 0] / cell_m + 2) * (ext[:, 1] / cell_m + 2)       # at most this many pairs per triangle
    cuts = np.searchsorted(np.cumsum(est), np.arange(PAIR_CHUNK, est.sum() + PAIR_CHUNK, PAIR_CHUNK))
    edges = np.unique(np.concatenate([[0], np.minimum(cuts + 1, len(tri)), [len(tri)]]))
    pieces = [_pieces(tri[a:b], grid, z0, z1) for a, b in zip(edges[:-1], edges[1:]) if b > a]
    pairs = sum(p[4] for p in pieces)
    if pieces:
        col = np.concatenate([p[0] for p in pieces])
        zlo = np.concatenate([p[1] for p in pieces])
        zhi = np.concatenate([p[2] for p in pieces])
        nz = np.concatenate([p[3] for p in pieces])
    else:
        col, zlo, zhi, nz = (np.zeros(0, np.int64), np.zeros(0), np.zeros(0), np.zeros(0))
    order = np.lexsort((zlo, col))
    col, zlo, zhi, nz = col[order], zlo[order], zhi[order], nz[order]
    if len(col):
        col, zlo, zhi, nz = _merge(col, zlo, zhi, nz, MERGE_GAP_M, (z0, z1))
    return ColumnSpans(grid, (z0, z1), col.astype(np.int64), zlo.astype(np.float32), zhi.astype(np.float32),
                       nz.astype(np.float32), pairs)


def _merge(col, bot, top, nz, gap, band):
    """Join sorted pieces of one column that overlap or lie within ``gap``; a span's normal is its top's."""
    col = np.asarray(col, np.int64)
    bot, top, nz = (np.asarray(a, np.float64) for a in (bot, top, nz))
    z0 = float(band[0]) - 1.0
    width = float(band[1]) - z0 + 2.0
    key = (top - z0) + col * width                      # running max of top within a column, never across one
    run = np.maximum.accumulate(key)
    prev = np.concatenate([[-np.inf], run[:-1] - col[:-1] * width + z0])
    start = np.ones(len(col), bool)
    start[1:] = (col[1:] != col[:-1]) | (bot[1:] > prev[1:] + gap)
    idx = np.flatnonzero(start)
    g_top = np.maximum.reduceat(top, idx)
    gid = np.cumsum(start) - 1
    at_top = top >= g_top[gid] - EPS_M
    g_nz = np.maximum.reduceat(np.where(at_top, nz, -1.0), idx)
    return col[idx], bot[idx], g_top, g_nz


def _clip_polygon(poly: List[np.ndarray], axis: int, value: float, keep_below: bool) -> List[np.ndarray]:
    out = []
    n = len(poly)
    for k in range(n):
        a, b = poly[k], poly[(k + 1) % n]
        da = (value - a[axis]) if keep_below else (a[axis] - value)
        db = (value - b[axis]) if keep_below else (b[axis] - value)
        if da >= 0:
            out.append(a)
        if (da >= 0) != (db >= 0):
            t = da / (da - db)
            out.append(a + t * (b - a))
    return out


def _clip_to_box(tri: np.ndarray, box) -> np.ndarray:
    """Triangles reaching outside the region's box (xmin, xmax, ymin, ymax, zmin, zmax) cut to it and fanned again;
    the rest unchanged. A 5 km ground plane becomes two triangles the size of the floor."""
    x0, x1, y0, y1, z0, z1 = box
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    out_of = (lo[:, 0] < x0) | (hi[:, 0] > x1) | (lo[:, 1] < y0) | (hi[:, 1] > y1) | (lo[:, 2] < z0) | (hi[:, 2] > z1)
    if not out_of.any():
        return tri
    pad = 1e-9
    cut = []
    for t in tri[out_of]:
        poly = [t[0], t[1], t[2]]
        for axis, value, below in ((0, x0 - pad, False), (0, x1 + pad, True), (1, y0 - pad, False),
                                   (1, y1 + pad, True), (2, z0 - pad, False), (2, z1 + pad, True)):
            poly = _clip_polygon(poly, axis, value, below)
            if len(poly) < 3:
                break
        if len(poly) >= 3:
            cut += [[poly[0], poly[i], poly[i + 1]] for i in range(1, len(poly) - 1)]
    cut = np.asarray(cut, dtype=np.float64).reshape(-1, 3, 3)
    return np.concatenate([tri[~out_of], cut])


def _split(tri: np.ndarray, size: float) -> np.ndarray:
    """Triangles whose xy extent passes ``size`` halved at the midpoint of their longest edge in xy, until none does.
    Halving along xy only keeps a tall wall from being cut into thousands of pieces it never needed."""
    done = []
    while len(tri):
        ext = tri.max(axis=1) - tri.min(axis=1)
        big = (ext[:, 0] > size) | (ext[:, 1] > size)
        done.append(tri[~big])
        t = tri[big]
        if not len(t):
            break
        e = np.stack([np.hypot(*(t[:, (q + 1) % 3, :2] - t[:, q, :2]).T) for q in range(3)], axis=1)
        q = np.argmax(e, axis=1)
        r = np.arange(len(t))
        a, b, c = t[r, q], t[r, (q + 1) % 3], t[r, (q + 2) % 3]
        mid = (a + b) / 2
        tri = np.concatenate([np.stack((a, mid, c), axis=1), np.stack((mid, b, c), axis=1)])
    return np.concatenate(done) if done else np.zeros((0, 3, 3))


def _row_spans(tri: np.ndarray, grid: Grid):
    """For each triangle and each cell row its xy projection meets: (triangle, row, first column, last column), the
    columns those of the projection's exact x-range inside the row's strip."""
    c = grid.cell_m
    lo, hi = tri.min(axis=1), tri.max(axis=1)
    j0 = np.clip(np.floor((lo[:, 1] - EPS_M - grid.y0) / c).astype(np.int64), 0, grid.ny - 1)
    j1 = np.clip(np.floor((hi[:, 1] + EPS_M - grid.y0) / c).astype(np.int64), 0, grid.ny - 1)
    rows = j1 - j0 + 1
    t_idx = np.repeat(np.arange(len(tri)), rows)
    j = j0[t_idx] + (np.arange(rows.sum()) - np.repeat(np.cumsum(rows) - rows, rows))
    ya, yb = grid.y0 + j * c - EPS_M, grid.y0 + (j + 1) * c + EPS_M
    v = tri[t_idx][:, :, :2]
    xmin = np.full(len(j), np.inf)
    xmax = np.full(len(j), -np.inf)
    for q in range(3):
        ok = (v[:, q, 1] >= ya) & (v[:, q, 1] <= yb)
        xmin = np.where(ok, np.minimum(xmin, v[:, q, 0]), xmin)
        xmax = np.where(ok, np.maximum(xmax, v[:, q, 0]), xmax)
        a, b = v[:, q], v[:, (q + 1) % 3]
        dy = b[:, 1] - a[:, 1]
        safe = np.where(np.abs(dy) > 1e-15, dy, 1.0)
        for y in (ya, yb):
            t = (y - a[:, 1]) / safe
            ok = (np.abs(dy) > 1e-15) & (t >= 0) & (t <= 1)
            x = a[:, 0] + t * (b[:, 0] - a[:, 0])
            xmin = np.where(ok, np.minimum(xmin, x), xmin)
            xmax = np.where(ok, np.maximum(xmax, x), xmax)
    keep = np.isfinite(xmin)
    i0 = np.clip(np.floor((xmin[keep] - EPS_M - grid.x0) / c).astype(np.int64), 0, grid.nx - 1)
    i1 = np.clip(np.floor((xmax[keep] + EPS_M - grid.x0) / c).astype(np.int64), 0, grid.nx - 1)
    return t_idx[keep], j[keep], i0, i1


def _pieces(tri: np.ndarray, grid: Grid, z0: float, z1: float):
    """For each (triangle, cell) pair whose clipped part is not empty: (column, zmin, zmax, |nz|) and the number of
    pairs tested. The triangles are already cut to the band, so only the column's four sides clip them."""
    c = grid.cell_m
    if not len(tri):
        e = np.zeros(0)
        return np.zeros(0, np.int64), e, e, e, 0
    rt, rj, ri0, ri1 = _row_spans(tri, grid)
    width = ri1 - ri0 + 1
    t_idx = np.repeat(rt, width)
    cj = np.repeat(rj, width)
    ci = np.repeat(ri0, width) + (np.arange(width.sum()) - np.repeat(np.cumsum(width) - width, width))
    v = tri[t_idx]                                                  # (M, 3, 3)
    bx0, by0 = grid.x0 + ci * c, grid.y0 + cj * c
    bx1, by1 = bx0 + c, by0 + c
    zmin = np.full(len(ci), np.inf)
    zmax = np.full(len(ci), -np.inf)

    def take(p, ok):
        nonlocal zmin, zmax
        ok = (ok & (p[:, 0] >= bx0 - EPS_M) & (p[:, 0] <= bx1 + EPS_M) & (p[:, 1] >= by0 - EPS_M)
              & (p[:, 1] <= by1 + EPS_M))
        z = np.where(ok, p[:, 2], np.nan)
        zmin = np.fmin(zmin, z)
        zmax = np.fmax(zmax, z)
    true = np.ones(len(ci), bool)
    for q in range(3):                                              # (a) vertices inside the column
        take(v[:, q], true)
    for q in range(3):                                              # (b) edges through the column's sides
        a, b = v[:, q], v[:, (q + 1) % 3]
        d = b - a
        for axis, bounds in ((0, (bx0, bx1)), (1, (by0, by1))):
            den = d[:, axis]
            nz_den = np.abs(den) > 1e-15
            safe = np.where(nz_den, den, 1.0)
            for bound in bounds:
                t = (bound - a[:, axis]) / safe
                ok = nz_den & (t >= -1e-12) & (t <= 1 + 1e-12)
                take(a + t[:, None] * d, ok)
    n = np.cross(v[:, 1] - v[:, 0], v[:, 2] - v[:, 0])
    nn = np.linalg.norm(n, axis=1)
    off = np.einsum("ij,ij->i", n, v[:, 0])
    nz_den = np.abs(n[:, 2]) > 1e-12 * nn
    safe = np.where(nz_den, n[:, 2], 1.0)
    for x in (bx0, bx1):                                            # (c) the column's vertical edges through it
        for y in (by0, by1):
            z = (off - n[:, 0] * x - n[:, 1] * y) / safe
            p = np.stack([x, y, z], axis=1)
            inside = nz_den.copy()
            for q in range(3):
                a, b = v[:, q], v[:, (q + 1) % 3]
                s2 = np.einsum("ij,ij->i", np.cross(b - a, p - a), n)
                inside &= s2 >= -1e-9 * nn * np.maximum(np.linalg.norm(b - a, axis=1), 1e-9)
            take(p, inside)
    found = np.isfinite(zmin)
    nzv = np.abs(n[:, 2]) / np.maximum(nn, 1e-300)
    col = cj * grid.nx + ci
    return col[found], zmin[found], zmax[found], nzv[found], len(ci)


__all__ = ["ColumnSpans", "Grid", "MERGE_GAP_M", "rasterize"]
