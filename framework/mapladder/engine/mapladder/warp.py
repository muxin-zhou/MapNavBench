"""C.3 the warp W: world (capture px) -> master page px, its inverse, fold check and the scorer's piecewise form."""
import math

import cv2
import numpy as np
from scipy.interpolate import RBFInterpolator
from scipy.spatial import Delaunay


class Warp:
    """TPS (thin_plate_spline, smoothing 0, degree 1) fitted on control pairs, optionally composed with a page
    rotation about a centre (applied after the layout)."""

    kind = 'tps'

    def __init__(self, ctrl_w, ctrl_p, rot_deg=0.0, rot_centre=(0.0, 0.0), kernel='thin_plate_spline'):
        ctrl_w = np.asarray(ctrl_w, float)
        ctrl_p = np.asarray(ctrl_p, float)
        # drop duplicate world controls (keep the first)
        _, idx = np.unique(np.round(ctrl_w, 3), axis=0, return_index=True)
        idx = np.sort(idx)
        self.cw = ctrl_w[idx]
        self.cp = ctrl_p[idx]
        self.f = RBFInterpolator(self.cw, self.cp, kernel=kernel, smoothing=0.0, degree=1)
        # the backward TPS (page -> world: only the inverse's start value, Newton runs on the forward one) on the
        # controls with distinct page places (1.7.0: two world points laid out onto one page point made it singular;
        # such a W is not one-to-one and fails the fold check, but it is still built and checked)
        _, jdx = np.unique(np.round(self.cp, 6), axis=0, return_index=True)
        jdx = np.sort(jdx)
        self.b = RBFInterpolator(self.cp[jdx], self.cw[jdx], kernel=kernel, smoothing=0.0, degree=1)
        self.rot = math.radians(rot_deg)
        self.rc = np.asarray(rot_centre, float)
        c, s = math.cos(self.rot), math.sin(self.rot)
        # page v axis points down: a counter-clockwise page rotation by +rot is [c, s; -s, c] in (u, v)
        self.R = np.array([[c, s], [-s, c]])
        self.Ri = self.R.T

    def fwd_unrot(self, w):
        w = np.atleast_2d(np.asarray(w, float))
        return self.f(w)

    def __call__(self, w):
        p = self.fwd_unrot(w)
        return (p - self.rc) @ self.R.T + self.rc

    def inv(self, p, iters=8, tol=1e-6, h=0.5, restart_px=1e-3):
        """Newton on the forward TPS from the backward TPS's guess; only the points not yet converged are iterated
        (Jacobian by forward differences). A point still off by more than restart_px starts again from the world
        place of the nearest control on the page, with damped steps (each halved until the residual drops)."""
        p = np.atleast_2d(np.asarray(p, float))
        q = (p - self.rc) @ self.Ri.T + self.rc
        w = self.b(q)
        fw = self.f(w)
        r = fw - q
        ex = np.array([h, 0.0])
        ey = np.array([0.0, h])
        for _ in range(iters):
            act = np.nonzero(np.abs(r).max(1) >= tol)[0]
            if len(act) == 0:
                break
            wa, fa = w[act], fw[act]
            J = np.stack([(self.f(wa + ex) - fa) / h, (self.f(wa + ey) - fa) / h], -1)
            try:
                dw = np.linalg.solve(J, r[act][..., None])[..., 0]
            except np.linalg.LinAlgError:
                break
            w[act] = wa - dw
            fw[act] = self.f(w[act])
            r[act] = fw[act] - q[act]
        for i in np.nonzero(np.hypot(*r.T) > restart_px)[0]:
            wi = self.cw[int(np.argmin(np.hypot(*(self.cp - q[i]).T)))].copy()
            ri = self.f(wi[None])[0] - q[i]
            for _ in range(60):
                if np.abs(ri).max() < tol:
                    break
                fi = ri + q[i]
                J = np.stack([(self.f((wi + ex)[None])[0] - fi) / h, (self.f((wi + ey)[None])[0] - fi) / h], -1)
                try:
                    dw = np.linalg.solve(J, ri)
                except np.linalg.LinAlgError:
                    break
                step = 1.0
                while step > 1e-4:
                    wn = wi - step * dw
                    rn = self.f(wn[None])[0] - q[i]
                    if np.hypot(*rn) < np.hypot(*ri):
                        break
                    step *= 0.5
                if step <= 1e-4:
                    break
                wi, ri = wn, rn
            if np.hypot(*ri) < np.hypot(*r[i]):
                w[i], r[i] = wi, ri
        return w, np.hypot(*r.T)

    def jac_unrot(self, w, h=0.5):
        w = np.atleast_2d(np.asarray(w, float))
        ex = np.array([h, 0.0])
        ey = np.array([0.0, h])
        fx = (self.f(w + ex) - self.f(w - ex)) / (2 * h)
        fy = (self.f(w + ey) - self.f(w - ey)) / (2 * h)
        return np.stack([fx, fy], -1)  # [..., out, in]

    def jac_det(self, w):
        J = self.jac_unrot(w)
        return J[:, 0, 0] * J[:, 1, 1] - J[:, 0, 1] * J[:, 1, 0]


class PAWarp:
    """Piecewise-affine W on the Delaunay triangulation (in the world) of the control points, composed with the page
    rotation (C.3: used when the TPS folds). Exact inverse per triangle."""

    kind = 'piecewise_affine'

    def __init__(self, ctrl_w, ctrl_p, rot_deg=0.0, rot_centre=(0.0, 0.0), page_size=(3640, 4100)):
        ctrl_w = np.asarray(ctrl_w, float)
        ctrl_p = np.asarray(ctrl_p, float)
        _, idx = np.unique(np.round(ctrl_w, 3), axis=0, return_index=True)
        idx = np.sort(idx)
        self.cw = ctrl_w[idx]
        self.rot = math.radians(rot_deg)
        self.rc = np.asarray(rot_centre, float)
        c, s = math.cos(self.rot), math.sin(self.rot)
        self.R = np.array([[c, s], [-s, c]])
        self.cp = ctrl_p[idx]
        self.cpr = (self.cp - self.rc) @ self.R.T + self.rc
        self.tri = Delaunay(self.cw)
        S = self.tri.simplices
        a, b = self.cw[S], self.cpr[S]
        # affine per triangle: page = M w + t
        self.M = np.zeros((len(S), 2, 2))
        self.t = np.zeros((len(S), 2))
        for k in range(len(S)):
            Wm = np.array([a[k, 1] - a[k, 0], a[k, 2] - a[k, 0]]).T
            Pm = np.array([b[k, 1] - b[k, 0], b[k, 2] - b[k, 0]]).T
            M = Pm @ np.linalg.inv(Wm)
            self.M[k] = M
            self.t[k] = b[k, 0] - M @ a[k, 0]
        self.det = self.M[:, 0, 0] * self.M[:, 1, 1] - self.M[:, 0, 1] * self.M[:, 1, 0]
        self.flipped = int(np.sum(self.det <= 0))
        # page index raster of the triangles for the inverse
        self.W_, self.H_ = int(page_size[0]), int(page_size[1])
        self.idx = np.full((self.H_, self.W_), -1, np.int32)
        order = np.argsort(-self.det)          # flipped (negative) triangles painted last are irrelevant: none expected
        for k in order:
            pts = np.round(b[k] * 4).astype(np.int32)
            cv2.fillPoly(self.idx, [pts], int(k), lineType=cv2.LINE_8, shift=2)
        self.centres_p = b.mean(1)
        self.centres_w = a.mean(1)

    def _simplex_w(self, w):
        s = self.tri.find_simplex(w)
        bad = s < 0
        if bad.any():
            d = ((w[bad, None, :] - self.centres_w[None, :, :]) ** 2).sum(-1)
            s[bad] = d.argmin(1)
        return s

    def __call__(self, w):
        w = np.atleast_2d(np.asarray(w, float))
        s = self._simplex_w(w)
        return np.einsum('nij,nj->ni', self.M[s], w) + self.t[s]

    def fwd_unrot(self, w):
        p = self(w)
        return (p - self.rc) @ self.R + self.rc

    def inv(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        u = np.clip(np.floor(p[:, 0]).astype(int), 0, self.W_ - 1)
        v = np.clip(np.floor(p[:, 1]).astype(int), 0, self.H_ - 1)
        s = self.idx[v, u]
        bad = (s < 0) | (p[:, 0] < 0) | (p[:, 1] < 0) | (p[:, 0] >= self.W_) | (p[:, 1] >= self.H_)
        if bad.any():
            d = ((p[bad, None, :] - self.centres_p[None, :, :]) ** 2).sum(-1)
            s[bad] = d.argmin(1)
        # a degenerate (collinear) triangle has no inverse: the pseudo-inverse keeps the map defined there
        Mi = np.linalg.pinv(self.M[s])
        w = np.einsum('nij,nj->ni', Mi, p - self.t[s])
        return w, np.zeros(len(p))

    def jac_det(self, w):
        w = np.atleast_2d(np.asarray(w, float))
        return self.det[self._simplex_w(w)]


class SimWarp:
    """A similarity page = (w + 0.5) * s + off (capture px -> master px), as a Warp-like object."""

    def __init__(self, s, off):
        self.s = float(s)
        self.off = np.asarray(off, float)

    def __call__(self, w):
        return (np.atleast_2d(np.asarray(w, float)) + 0.5) * self.s + self.off

    def inv(self, p):
        p = np.atleast_2d(np.asarray(p, float))
        return (p - self.off) / self.s - 0.5, np.zeros(len(p))

    def jac_det(self, w):
        return np.full(len(np.atleast_2d(w)), self.s * self.s)


def fold_check(warp, inp, body, step_m, pad_m):
    """Jacobian sign of W at every world point (C.3: a 1 u grid with a 12 u pad, given in metres by the caller) whose
    page place is inside the body."""
    N = inp.N
    st = step_m / inp.mpp
    pad = pad_m / inp.mpp
    g = np.arange(-pad, N + pad, st)
    U, V = np.meshgrid(g, g)
    pts = np.stack([U.ravel(), V.ravel()], 1)
    pg = getattr(warp, 'fwd_unrot', warp)(pts)
    x0, y0, x1, y1 = body
    inside = (pg[:, 0] >= x0) & (pg[:, 0] <= x1) & (pg[:, 1] >= y0) & (pg[:, 1] <= y1)
    det = warp.jac_det(pts[inside]) if inside.any() else np.array([1.0])
    # capture px (v down) -> page (v down): the north-up similarity has a positive determinant in this frame; the raw
    # determinant world(nav, y up) -> page is its negative
    return {'points': int(inside.sum()), 'det_min_normalised': float(det.min()), 'det_max_normalised': float(det.max()),
            'raw_det_nav_to_page_min': float(-det.max()), 'raw_det_nav_to_page_max': float(-det.min()),
            'fold_free': bool(det.min() > 0)}


def fold_points(warp, inp, body, step_m, pad_m):
    """The world points of fold_check's grid (the same grid and body test) where the Jacobian determinant of W is not
    positive (1.7.0: the folds the release of C.3 works on); capture px."""
    N = inp.N
    st = step_m / inp.mpp
    pad = pad_m / inp.mpp
    g = np.arange(-pad, N + pad, st)
    U, V = np.meshgrid(g, g)
    pts = np.stack([U.ravel(), V.ravel()], 1)
    pg = getattr(warp, 'fwd_unrot', warp)(pts)
    x0, y0, x1, y1 = body
    inside = (pg[:, 0] >= x0) & (pg[:, 0] <= x1) & (pg[:, 1] >= y0) & (pg[:, 1] <= y1)
    if not inside.any():
        return np.zeros((0, 2))
    w = pts[inside]
    det = warp.jac_det(w)
    return w[det <= 0]


def piecewise_export(warp, inp, body_master, master_size, reader_size, step_reader=40.0, extra=None, extra_gap=6.0,
                     pad_reader=0.0):
    """The scorer's form (6.2): W sampled every 40 px (reader copy) over the body plus the four frame corners, plus
    the drawn nodes (extra: world capture px of each drawn node; grid samples within extra_gap reader px of one are
    left out); triangles = Delaunay(control_px); control_world in navigation metres."""
    sx = reader_size[0] / master_size[0]
    sy = reader_size[1] / master_size[1]
    x0, y0, x1, y1 = body_master
    rx0, ry0, rx1, ry1 = x0 * sx - pad_reader, y0 * sy - pad_reader, x1 * sx + pad_reader, y1 * sy + pad_reader
    us = np.arange(rx0, rx1 + 1e-6, step_reader)
    vs = np.arange(ry0, ry1 + 1e-6, step_reader)
    if us[-1] < rx1 - 1e-6:
        us = np.append(us, rx1)
    if vs[-1] < ry1 - 1e-6:
        vs = np.append(vs, ry1)
    U, V = np.meshgrid(us, vs)
    cp_r = np.stack([U.ravel(), V.ravel()], 1)
    N = inp.N
    corners_w = np.array([[-0.5, -0.5], [N - 0.5, -0.5], [N - 0.5, N - 0.5], [-0.5, N - 0.5]])
    corners_p = warp(corners_w)
    corners_r = corners_p * np.array([sx, sy])
    keep = np.ones(len(cp_r), bool)
    for c in corners_r:
        keep &= np.hypot(*(cp_r - c).T) > 1.0
    ex_w = np.zeros((0, 2))
    if extra is not None and len(extra):
        ex_w = np.asarray(extra, float)
        ex_r = warp(ex_w) * np.array([sx, sy])
        for c in ex_r:
            keep &= np.hypot(*(cp_r - c).T) > extra_gap
    else:
        ex_r = np.zeros((0, 2))
    cp_r = np.vstack([cp_r[keep], corners_r, ex_r])
    cp_m = cp_r / np.array([sx, sy])
    w, res = warp.inv(cp_m)
    nc = 4 + len(ex_w)
    w[len(w) - nc:len(w) - len(ex_w)] = corners_w
    if len(ex_w):
        w[len(w) - len(ex_w):] = ex_w
    cw_nav = inp.pix_to_nav(w)
    tri = Delaunay(cp_r)
    # flipped triangles: orientation in page (v down) vs world (y up) must be consistently opposite
    a = cp_r[tri.simplices]
    b = cw_nav[tri.simplices]
    def orient(t):
        return np.sign((t[:, 1, 0] - t[:, 0, 0]) * (t[:, 2, 1] - t[:, 0, 1])
                       - (t[:, 1, 1] - t[:, 0, 1]) * (t[:, 2, 0] - t[:, 0, 0]))
    op = orient(a)
    ow = orient(b)
    flipped = int(np.sum(op == ow))
    return {'control_px': cp_r, 'control_px_master': cp_m, 'control_world': cw_nav, 'triangles': tri.simplices,
            'flipped': flipped, 'inverse_newton_residual_max_px': float(res.max()), 'tri': tri}


def piecewise_page_to_world(pw, uv_reader):
    """Apply the exported piecewise-affine map page (reader px) -> world (nav m)."""
    tri = pw['tri']
    uv = np.atleast_2d(np.asarray(uv_reader, float))
    s = tri.find_simplex(uv)
    out = np.full((len(uv), 2), np.nan)
    ok = s >= 0
    T = tri.transform[s[ok]]
    bary2 = np.einsum('nij,nj->ni', T[:, :2, :], uv[ok] - T[:, 2, :])
    bary = np.concatenate([bary2, 1 - bary2.sum(1, keepdims=True)], 1)
    verts = pw['control_world'][tri.simplices[s[ok]]]
    out[ok] = np.einsum('ni,nij->nj', bary, verts)
    return out


def piecewise_world_to_page(pw, nav):
    """1.8.1: the exported piecewise-affine map read the other way, world (nav m) -> page (reader px): through the
    triangle that holds the point in the world (NaN outside every triangle). The scorer's warp, as warp.json gives it."""
    P_ = np.atleast_2d(np.asarray(nav, float))
    T = np.asarray(pw['triangles'])
    A = np.asarray(pw['control_world'], float)[T]
    B = np.asarray(pw['control_px'], float)[T]
    v0 = A[:, 1] - A[:, 0]
    v1 = A[:, 2] - A[:, 0]
    den = v0[:, 0] * v1[:, 1] - v0[:, 1] * v1[:, 0]
    good = np.abs(den) > 1e-12
    out = np.full((len(P_), 2), np.nan)
    for i, p in enumerate(P_):
        w = p - A[:, 0]
        with np.errstate(divide='ignore', invalid='ignore'):
            a = (w[:, 0] * v1[:, 1] - w[:, 1] * v1[:, 0]) / den
            b = (v0[:, 0] * w[:, 1] - v0[:, 1] * w[:, 0]) / den
        k = np.nonzero(good & (a >= -1e-9) & (b >= -1e-9) & (a + b <= 1 + 1e-9))[0]
        if len(k):
            j = k[0]
            out[i] = B[j, 0] + a[j] * (B[j, 1] - B[j, 0]) + b[j] * (B[j, 2] - B[j, 0])
    return out


def inverse_grid(warp, inp, master_size, reader_size, step=4):
    """Dense inverse grid every 4 px of the reader copy: world (nav m) and the Newton residual (px)."""
    sx = reader_size[0] / master_size[0]
    sy = reader_size[1] / master_size[1]
    us = np.arange(0.5, reader_size[0], step)
    vs = np.arange(0.5, reader_size[1], step)
    U, V = np.meshgrid(us, vs)
    pr = np.stack([U.ravel(), V.ravel()], 1)
    pm = pr / np.array([sx, sy])
    w, res = warp.inv(pm)
    nav = inp.pix_to_nav(w)
    shape = U.shape
    return (nav[:, 0].reshape(shape).astype(np.float32), nav[:, 1].reshape(shape).astype(np.float32),
            (res * sx).reshape(shape).astype(np.float32), us.astype(np.float32), vs.astype(np.float32))
