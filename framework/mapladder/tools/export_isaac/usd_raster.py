"""Top-down rasterisation of USD meshes by point sampling (pure numpy + OpenUSD; no GPU).

A z-buffer at pixel centres: for every pixel the highest triangle above its centre wins. Used by the stage scan
(overview), by the USD-only dry run of the inputs, and by the exporter's validation (an independent class raster
to compare with the renderer's).
"""
import math

import numpy as np
from pxr import Usd, UsdGeom

ZQ = 100.0      # height quantisation in the packed key: centimetres
KEY_MUL = 256   # packed key = zq * 256 + code (codes 0..255)


class Grid:
    """A north-up raster over [x0, x1] x [y0, y1] (world metres): column u grows with +x, row v with -y; pixel
    centres at integers."""

    def __init__(self, x0, y0, x1, y1, mpp):
        self.mpp = float(mpp)
        self.x0, self.y1 = float(x0), float(y1)
        self.W = int(math.ceil((x1 - x0) / mpp - 1e-9))
        self.H = int(math.ceil((y1 - y0) / mpp - 1e-9))
        self.x1, self.y0 = self.x0 + self.W * self.mpp, self.y1 - self.H * self.mpp

    def to_px(self, xy):
        xy = np.asarray(xy, float)
        return np.stack([(xy[..., 0] - self.x0) / self.mpp - 0.5, (self.y1 - xy[..., 1]) / self.mpp - 0.5], -1)

    def to_world(self, uv):
        uv = np.asarray(uv, float)
        return np.stack([self.x0 + (uv[..., 0] + 0.5) * self.mpp, self.y1 - (uv[..., 1] + 0.5) * self.mpp], -1)


class ZBuffer:
    def __init__(self, grid, zmin):
        self.g = grid
        self.zmin = float(zmin)
        self.key = np.full(grid.W * grid.H, -1, np.int64)

    def put_samples(self, pix, z, code):
        if np.size(code) and int(np.max(code)) > KEY_MUL - 1:
            # a class id above 255 does not fit the packed key nor the 8-bit raster: refused, never wrapped (1.3.2)
            raise ValueError('class id %d above %d cannot be rasterised (8-bit class raster, 1.3)'
                             % (int(np.max(code)), KEY_MUL - 1))
        k = np.round((np.asarray(z) - self.zmin) * ZQ).astype(np.int64) * KEY_MUL + np.asarray(code, np.int64)
        np.maximum.at(self.key, pix, k)

    def tris(self, P, Z, code, small=6):
        """P (N,3,2) pixel coords, Z (N,3) heights, code (N,) or scalar class codes."""
        g = self.g
        W, H = g.W, g.H
        if np.isscalar(code):
            code = np.full(len(P), code, np.int64)
        u, v = P[..., 0], P[..., 1]
        umin = np.maximum(np.ceil(u.min(1)), 0).astype(np.int64)
        umax = np.minimum(np.floor(u.max(1)), W - 1).astype(np.int64)
        vmin = np.maximum(np.ceil(v.min(1)), 0).astype(np.int64)
        vmax = np.minimum(np.floor(v.max(1)), H - 1).astype(np.int64)
        w = umax - umin + 1
        h = vmax - vmin + 1
        x0, y0 = u[:, 0], v[:, 0]
        x1, y1 = u[:, 1], v[:, 1]
        x2, y2 = u[:, 2], v[:, 2]
        area = (x1 - x0) * (y2 - y0) - (x2 - x0) * (y1 - y0)
        ok = (w > 0) & (h > 0) & (np.abs(area) > 1e-9)
        sm = ok & (w <= small) & (h <= small)

        def put(idx, uu, vv):
            a = area[idx]
            l1 = ((uu - x0[idx]) * (y2[idx] - y0[idx]) - (x2[idx] - x0[idx]) * (vv - y0[idx])) / a
            l2 = ((x1[idx] - x0[idx]) * (vv - y0[idx]) - (uu - x0[idx]) * (y1[idx] - y0[idx])) / a
            l0 = 1.0 - l1 - l2
            ins = (l0 >= -1e-6) & (l1 >= -1e-6) & (l2 >= -1e-6)
            if not ins.any():
                return
            zz = l0 * Z[idx, 0] + l1 * Z[idx, 1] + l2 * Z[idx, 2]
            pix = vv.astype(np.int64) * W + uu.astype(np.int64)
            self.put_samples(pix[ins], zz[ins], code[idx][ins])

        si = np.nonzero(sm)[0]
        for a_ in range(small):
            for b_ in range(small):
                sel = si[(a_ < w[si]) & (b_ < h[si])]
                if len(sel):
                    put(sel, (umin[sel] + a_).astype(float), (vmin[sel] + b_).astype(float))
        for i in np.nonzero(ok & ~sm)[0]:
            uu, vv = np.meshgrid(np.arange(umin[i], umax[i] + 1), np.arange(vmin[i], vmax[i] + 1))
            uu = uu.ravel().astype(float)
            vv = vv.ravel().astype(float)
            put(np.full(len(uu), i), uu, vv)

    def disc(self, cx, cy, r, z, code):
        g = self.g
        (u, v), = g.to_px(np.array([[cx, cy]]))
        rp = r / g.mpp
        u0, u1 = max(int(math.ceil(u - rp)), 0), min(int(math.floor(u + rp)), g.W - 1)
        v0, v1 = max(int(math.ceil(v - rp)), 0), min(int(math.floor(v + rp)), g.H - 1)
        if u1 < u0 or v1 < v0:
            return
        uu, vv = np.meshgrid(np.arange(u0, u1 + 1), np.arange(v0, v1 + 1))
        m = (uu - u) ** 2 + (vv - v) ** 2 <= rp * rp
        pix = (vv[m] * g.W + uu[m]).astype(np.int64)
        self.put_samples(pix, np.full(len(pix), z), np.full(len(pix), code))

    def box(self, corners_xy, z, code):
        """A filled quadrilateral (world corners, 4 x 2) at height z."""
        P = self.g.to_px(np.asarray(corners_xy, float))
        T = np.array([[P[0], P[1], P[2]], [P[0], P[2], P[3]]])
        self.tris(T, np.full((2, 3), z), np.full(2, code), small=0)

    def result(self, empty_code=0):
        k = self.key.reshape(self.g.H, self.g.W)
        code = np.where(k >= 0, k % KEY_MUL, empty_code).astype(np.uint8)
        z = np.where(k >= 0, (k // KEY_MUL) / ZQ + self.zmin, np.nan).astype(np.float32)
        return code, z


def mesh_triangles(prim, xf, mpu=1.0):
    """World triangles (N,3,3) of a mesh prim, fan-triangulated, in metres."""
    m = UsdGeom.Mesh(prim)
    pts = m.GetPointsAttr().Get()
    cnt = m.GetFaceVertexCountsAttr().Get()
    idx = m.GetFaceVertexIndicesAttr().Get()
    if not pts or not cnt or not idx:
        return np.zeros((0, 3, 3))
    pts = np.asarray(pts, dtype=np.float64)
    M = np.asarray(xf.GetLocalToWorldTransform(prim), dtype=np.float64)
    wp = (np.c_[pts, np.ones(len(pts))] @ M)[:, :3] * mpu
    cnt = np.asarray(cnt)
    idx = np.asarray(idx)
    if (cnt == 3).all():
        return wp[idx.reshape(-1, 3)]
    tris = []
    start = np.concatenate([[0], np.cumsum(cnt)[:-1]])
    for k in range(3, int(cnt.max()) + 1):
        f = start[cnt == k]
        for j in range(1, k - 1):
            tris.append(np.stack([idx[f], idx[f + j], idx[f + j + 1]], 1))
    return wp[np.concatenate(tris)] if tris else np.zeros((0, 3, 3))


def clip_tris(T, x0, y0, x1, y1, min_nz=0.0):
    """Triangles whose xy box meets the rectangle; optionally only those whose |normal z| share exceeds min_nz
    (edge-on walls add nothing to a top view)."""
    if not len(T):
        return T
    lo = T[..., :2].min(1)
    hi = T[..., :2].max(1)
    keep = (hi[:, 0] >= x0) & (lo[:, 0] <= x1) & (hi[:, 1] >= y0) & (lo[:, 1] <= y1)
    if min_nz > 0:
        n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
        ln = np.linalg.norm(n, axis=1)
        keep &= np.abs(n[:, 2]) > min_nz * np.maximum(ln, 1e-12)
    return T[keep]


def labelled_meshes(prim):
    for q in Usd.PrimRange(prim):
        if q.IsA(UsdGeom.Mesh):
            img = UsdGeom.Imageable(q)
            if img.GetVisibilityAttr().Get() == UsdGeom.Tokens.invisible:
                continue
            yield q
