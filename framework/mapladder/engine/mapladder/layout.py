"""C.2 skeleton schematisation: edge targets, pins, frame active set, fold barrier, layout fraction."""
import math

import numpy as np
from scipy.spatial import Delaunay

from .util import angle_wrap


class LevelSim:
    """The north-up similarity that maps the frame (capture px) onto the level's body box (master px)."""

    def __init__(self, N, body):
        x0, y0, x1, y1 = body
        self.s = min((x1 - x0) / N, (y1 - y0) / N)
        self.off = np.array([x0 + 0.5 * ((x1 - x0) - self.s * N), y0 + 0.5 * ((y1 - y0) - self.s * N)])
        self.N = N
        self.body = body
        # the square image of the frame under this similarity: the effective body of a schematic level, where the
        # frame corners, the exit pins and the frame active set agree
        self.frame_box = [float(self.off[0]), float(self.off[1]), float(self.off[0] + self.s * N),
                          float(self.off[1] + self.s * N)]

    def __call__(self, p):
        p = np.asarray(p, float)
        return (p + 0.5) * self.s + self.off

    def inv(self, q):
        q = np.asarray(q, float)
        return (q - self.off) / self.s - 0.5


def solve_layout(nodes, edges, sim, params, pins, seed, body, weights, fill_px, log=None):
    """nodes: {id: world px}; edges: [(id, u, v, true_len_m, true_bearing_deg (page frame, v down), chain_world_px)];
    pins: dict(hub=(id or None, world px), exits={id: side}, ring=...). Returns {id: page px} and the solve record."""
    ids = sorted(nodes)
    k = {n: i for i, n in enumerate(ids)}
    n = len(ids)
    rng = np.random.default_rng(seed)
    w_snap = params['angle_snap_w']
    snap = params['angle_snap_deg'] or 45.0
    gamma = params['length_gamma']
    sigma = params['length_noise_sigma']
    # targets (noise drawn per edge in edge-id order)
    tg = []
    for (eid, u, v, L, brg, _) in sorted(edges, key=lambda e: e[0]):
        noise = float(np.exp(rng.normal(0.0, sigma))) if sigma > 0 else 1.0
        sb = round(brg / snap) * snap
        th = brg + w_snap * angle_wrap(sb - brg)
        ell = (max(L, 0.5) ** gamma) * noise
        tg.append((eid, u, v, ell, th, noise, brg, sb))
    # unknowns: x (2n) + s
    sim_pos = {m: sim(nodes[m]) for m in ids}
    # initial scale: match the similarity's px per (m ** gamma)
    num = den = 0.0
    for (eid, u, v, ell, th, noise, brg, sb) in tg:
        d = np.hypot(*(sim_pos[v] - sim_pos[u]))
        num += d * ell
        den += ell * ell
    s0 = num / den if den > 0 else 1.0
    if params.get('min_len_px') and s0 > 0:
        # 1.8.0 (L3, a subgraph): a stretch's target is at least min_len_px on the page at the initial scale
        lo = float(params['min_len_px']) / s0
        tg = [(eid, u, v, max(ell, lo), th, noise, brg, sb) for (eid, u, v, ell, th, noise, brg, sb) in tg]
    x0, y0, x1, y1 = body
    margin = weights['margin_px']
    em = weights['exit_margin_px']
    # bearing pins of a contracted hub's lines (pins['arms']): the true bearing blended toward the snap like the edge
    # targets; the hub's star (the hub and two lines next to each other around it, less than 180 deg apart) joins the
    # fold barrier's triangles
    arm_pins, star = [], []
    ap = pins.get('arms')
    if ap and ap['hub'] in k:
        hub_ = ap['hub']
        for far, brg in ap['arms']:
            if far not in k:
                continue
            sb_ = round(brg / snap) * snap
            arm_pins.append((far, brg + w_snap * angle_wrap(sb_ - brg), brg))
        ang = sorted(((math.atan2(*(sim_pos[f_] - sim_pos[hub_])[::-1]), f_) for f_, _, _ in arm_pins))
        for i in range(len(ang)):
            (a1, f1), (a2, f2) = ang[i], ang[(i + 1) % len(ang)]
            gap_ = (a2 - a1) % (2 * math.pi)
            if len(ang) >= 3 and 0 < gap_ < math.pi:
                star.append((hub_, f1, f2))

    # 1.5.0: the corners of an enclosed plaza's outline (pins['corners']): each spoke's bearing pinned like an arm's,
    # the place and each pair of consecutive corners in the fold barrier's star
    corner_pins = []
    cp_ = pins.get('corners') or {}
    for c_, far, brg in cp_.get('pins', []):
        if far in k and c_ in k:
            sb_ = round(brg / snap) * snap
            corner_pins.append((c_, far, brg + w_snap * angle_wrap(sb_ - brg), brg))
    for c_, keys_ in cp_.get('rings', []):
        ks_ = [q for q in keys_ if q in k]
        if c_ in k and len(ks_) >= 3:
            for i in range(len(ks_)):
                star.append((c_, ks_[i], ks_[(i + 1) % len(ks_)]))

    def build(active, fold_terms):
        rows, rhs, wts = [], [], []
        nv = 2 * n + 1
        for (eid, u, v, ell, th, noise, brg, sb) in tg:
            c, s_ = math.cos(math.radians(th)), math.sin(math.radians(th))
            for dim, comp in ((0, c), (1, s_)):
                r = np.zeros(nv)
                r[2 * k[v] + dim] += 1
                r[2 * k[u] + dim] -= 1
                r[-1] = -ell * comp
                rows.append(r)
                rhs.append(0.0)
                wts.append(1.0)
        # hub centre pin (weight 3) at its similarity page place
        if pins.get('hub') is not None:
            hid = pins['hub']
            if hid in k:
                for dim in (0, 1):
                    r = np.zeros(nv)
                    r[2 * k[hid] + dim] = 1
                    rows.append(r)
                    rhs.append(sim_pos[hid][dim])
                    wts.append(weights['centre'])
        # the bearing pins of a contracted hub's lines: the line's offset across its target direction is 0
        for far, th, _ in arm_pins:
            nx_, ny_ = -math.sin(math.radians(th)), math.cos(math.radians(th))
            r = np.zeros(nv)
            r[2 * k[far]] += nx_
            r[2 * k[far] + 1] += ny_
            r[2 * k[ap['hub']]] -= nx_
            r[2 * k[ap['hub']] + 1] -= ny_
            rows.append(r)
            rhs.append(0.0)
            wts.append(weights['pin'])
        for c_, far, th, _ in corner_pins:
            nx_, ny_ = -math.sin(math.radians(th)), math.cos(math.radians(th))
            r = np.zeros(nv)
            r[2 * k[far]] += nx_
            r[2 * k[far] + 1] += ny_
            r[2 * k[c_]] -= nx_
            r[2 * k[c_] + 1] -= ny_
            rows.append(r)
            rhs.append(0.0)
            wts.append(weights['pin'])
        # exits on their true frame side (weight 40), free along the side
        for eid_, side in pins.get('exits', {}).items():
            if eid_ not in k:
                continue
            i = k[eid_]
            r = np.zeros(nv)
            if side in ('W', 'E'):
                r[2 * i] = 1
                rows.append(r)
                rhs.append(x0 if side == 'W' else x1)
            else:
                r[2 * i + 1] = 1
                rows.append(r)
                rhs.append(y0 if side == 'N' else y1)
            wts.append(weights['pin'])
        # fill pins: sides without exits, the extreme node of that side pulled to fill_px from the frame
        for side, nid_ in pins.get('fill', {}).items():
            i = k[nid_]
            r = np.zeros(nv)
            if side == 'W':
                r[2 * i] = 1
                rhs.append(x0 + fill_px)
            elif side == 'E':
                r[2 * i] = 1
                rhs.append(x1 - fill_px)
            elif side == 'N':
                r[2 * i + 1] = 1
                rhs.append(y0 + fill_px)
            else:
                r[2 * i + 1] = 1
                rhs.append(y1 - fill_px)
            rows.append(r)
            wts.append(weights['pin'] * 0.25)
        # active-set frame bounds
        for (nid_, dim, val) in active:
            r = np.zeros(nv)
            r[2 * k[nid_] + dim] = 1
            rows.append(r)
            rhs.append(val)
            wts.append(weights['frame'])
        # exits along their side stay >= exit_margin_px from the corners (added to the active set as needed)
        # fold barrier terms: keep a triangle's edge vectors near their similarity shape
        for (a, b, c_) in fold_terms:
            for (p, q) in ((a, b), (b, c_), (c_, a)):
                dv = sim_pos[q] - sim_pos[p]
                for dim in (0, 1):
                    r = np.zeros(nv)
                    r[2 * k[q] + dim] += 1
                    r[2 * k[p] + dim] -= 1
                    r[-1] = -dv[dim] / s0
                    rows.append(r)
                    rhs.append(0.0)
                    wts.append(weights['fold'])
        # weak regulariser toward the similarity (keeps isolated degrees of freedom defined)
        for m in ids:
            for dim in (0, 1):
                r = np.zeros(nv)
                r[2 * k[m] + dim] = 1
                rows.append(r)
                rhs.append(sim_pos[m][dim])
                wts.append(0.01)
        A = np.array(rows)
        b = np.array(rhs)
        w = np.sqrt(np.array(wts))[:, None]
        sol, *_ = np.linalg.lstsq(A * w, b * w[:, 0], rcond=None)
        pos = {m: sol[2 * k[m]:2 * k[m] + 2].copy() for m in ids}
        # with no line the scale is free (no row holds it): keep the similarity's
        return pos, (sol[-1] if tg else s0)

    if n == 0:
        # nothing to lay out (an empty level graph: no hub, no exit, no landmark front); the level draws what exists
        return {}, {'targets': [], 'arm_pins': [], 'star_triangles': [], 'scale': float(s0), 'scale_init': float(s0),
                    'iterations': [], 'active_set': [], 'fold_terms': [], 'empty': True}
    tri = None
    if n >= 3:
        P0 = np.array([sim_pos[m] for m in ids])
        try:
            tri = Delaunay(P0)
        except Exception:  # noqa (collinear sets)
            tri = None
    active = []
    fold_terms = []
    it_log = []
    for it in range(weights['iterations']):
        pos, s = build(active, fold_terms)
        changed = False
        for m in ids:
            p = pos[m]
            for dim, lo, hi in ((0, x0, x1), (1, y0, y1)):
                if p[dim] < lo - margin and (m, dim, lo) not in active:
                    active.append((m, dim, lo))
                    changed = True
                if p[dim] > hi + margin and (m, dim, hi) not in active:
                    active.append((m, dim, hi))
                    changed = True
        for eid_, side in pins.get('exits', {}).items():
            if eid_ not in pos:
                continue
            p = pos[eid_]
            dim = 1 if side in ('W', 'E') else 0
            lo, hi = (y0, y1) if dim == 1 else (x0, x1)
            if p[dim] < lo + em and (eid_, dim, lo + em) not in active:
                active.append((eid_, dim, lo + em))
                changed = True
            if p[dim] > hi - em and (eid_, dim, hi - em) not in active:
                active.append((eid_, dim, hi - em))
                changed = True
        tris = [tuple(ids[j] for j in simp) for simp in tri.simplices] if tri is not None else []
        if tris or star:
            for a, b, c_ in tris + star:
                A0 = _area(sim_pos[a], sim_pos[b], sim_pos[c_])
                A1 = _area(pos[a], pos[b], pos[c_])
                if A0 != 0 and (A1 / A0 < weights['fold_min_area_frac']) and (a, b, c_) not in fold_terms:
                    fold_terms.append((a, b, c_))
                    changed = True
        it_log.append({'iteration': it, 'active': len(active), 'fold_terms': len(fold_terms), 'scale': float(s)})
        if not changed:
            break
    rec = {'targets': [{'edge': t[0], 'u': t[1], 'v': t[2], 'len_term': t[3], 'bearing_target_deg': t[4],
                        'noise': t[5], 'true_bearing_deg': t[6], 'snapped_deg': t[7]} for t in tg],
           'arm_pins': [{'place': int(f_), 'true_bearing_deg': round(b_, 3), 'target_deg': round(t_, 3)}
                        for f_, t_, b_ in arm_pins], 'star_triangles': [list(map(int, t_)) for t_ in star],
           'scale': float(s), 'scale_init': float(s0), 'iterations': it_log, 'active_set': [list(a) for a in active],
           'fold_terms': [list(f) for f in fold_terms]}
    if corner_pins:
        rec['corner_pins'] = [{'place': int(c_), 'corner': int(f_), 'true_bearing_deg': round(b_, 3),
                               'target_deg': round(t_, 3)} for c_, f_, t_, b_ in corner_pins]
    return pos, rec


def _area(a, b, c):
    return 0.5 * ((b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]))


def blend(pos_sim, pos_solved, f):
    return {m: (1 - f) * pos_sim[m] + f * pos_solved[m] for m in pos_sim}


def distortion(world_pts, page_pts, edges_true, edges_page, extent_px, min_chord_frac):
    """4.3 measures: fit p = s R F w + t (here w in capture px, v down: F is the identity for that frame), then
    displacement (share of the larger side of the drawn bounding box), direction change and length ratio of lines whose
    true chord is >= 5 % of the frame's extent, and the fitted rotation."""
    W = np.asarray(world_pts, float)
    Pp = np.asarray(page_pts, float)
    if W.ndim != 2 or len(W) == 0:
        # no drawn place (an empty level graph): nothing is distorted
        return {'scale': 1.0, 'rotation_deg': 0.0, 'displacement_max': 0.0, 'displacement_mean': 0.0,
                'direction_change_max_deg': 0.0, 'length_ratio_min': 1.0, 'length_ratio_max': 1.0,
                'lines_measured': 0, 'empty': True}
    # complex least squares in the v-down frame (both capture px and page px are v-down: no reflection)
    zw = W[:, 0] + 1j * W[:, 1]
    zp = Pp[:, 0] + 1j * Pp[:, 1]
    mw, mp = zw.mean(), zp.mean()
    a = np.sum(np.conj(zw - mw) * (zp - mp)) / max(np.sum(np.abs(zw - mw) ** 2), 1e-12)
    pred = a * (zw - mw) + mp
    s = abs(a)
    rot = math.degrees(np.angle(a))
    bb = Pp.max(0) - Pp.min(0)
    side = max(bb[0], bb[1], 1e-9)
    disp = np.abs(zp - pred) / side
    dirs, ratios = [], []
    for (pa, pb), (qa, qb) in zip(edges_true, edges_page):
        chord = abs(complex(*pb) - complex(*pa))
        if chord < min_chord_frac * extent_px:
            continue
        tw = (complex(*pb) - complex(*pa)) * a
        tp = complex(*qb) - complex(*qa)
        if abs(tp) < 1e-9:
            dirs.append(180.0)
            ratios.append(0.0)
            continue
        dirs.append(abs(math.degrees(np.angle(tp / tw))))
        ratios.append(abs(tp) / abs(tw))
    return {'scale': float(s), 'rotation_deg': float(rot), 'displacement_max': float(disp.max()) if len(disp) else 0.0,
            'displacement_mean': float(disp.mean()) if len(disp) else 0.0,
            'direction_change_max_deg': float(max(dirs)) if dirs else 0.0,
            'length_ratio_min': float(min(ratios)) if ratios else 1.0,
            'length_ratio_max': float(max(ratios)) if ratios else 1.0, 'lines_measured': len(dirs)}
