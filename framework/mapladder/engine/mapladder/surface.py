"""Class roles, the walkable surface, lawns, yards, kerbs and plazas (PROMPT.md B.1, G.1).

Two steps around the adapter hook `refine_surfaces` (README): `masks()` derives the roles and the masks, `finish()`
derives the plazas and way strips from the (possibly refined) walkable surface: a wide part that is ELONGATED (1.7.2,
`strip_aspect`) is a way strip, the compact wide parts are the plazas.
"""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import connected_components, dijkstra as sp_dijkstra

from . import graph as G
from . import roles as RL
from . import scale as SC
from . import words as WD
from .roles import R_CODE
from .params import um
from .util import cells, douglas_peucker, polyline_length


def edt(mask):
    return ndi.distance_transform_edt(mask)


def edt_le(mask, r_px):
    """edt(mask) <= r_px, exactly (the same booleans as scipy's transform), by OpenCV's exact Euclidean transform
    (Felzenszwalb; float32): a pixel within 1e-3 px of the radius is decided on its squared distance, a whole number
    recovered from the float32 distance (exact below 2048 px), with scipy's sqrt; `mask` must hold a False pixel."""
    if r_px >= 2048:
        return edt(mask) <= r_px
    d = cv2.distanceTransform(mask.astype(np.uint8), cv2.DIST_L2, cv2.DIST_MASK_PRECISE)
    r32 = np.float32(r_px)
    out = d <= r32
    band = np.abs(d - r32) < 1e-3
    if band.any():
        out[band] = np.sqrt(np.rint(d[band].astype(np.float64) ** 2)) <= r_px
    return out


def _window(mask, pad):
    """The mask's bounding box grown by `pad` pixels (clipped to the raster), as slices."""
    rows, cols = np.flatnonzero(mask.any(1)), np.flatnonzero(mask.any(0))
    H, W = mask.shape
    return (slice(max(int(rows[0]) - pad, 0), min(int(rows[-1]) + 1 + pad, H)),
            slice(max(int(cols[0]) - pad, 0), min(int(cols[-1]) + 1 + pad, W)))


def erode_r(mask, r_px):
    if mask.all():
        return mask.copy()      # no background to measure from (an EDT of an all-True mask is not defined; 1.5.1)
    out = np.zeros_like(mask)
    if not mask.any():
        return out
    # the EDT on the mask's box with a ring of one background pixel: the nearest background pixel of every mask pixel
    # lies in it, so the values are those of the whole raster (exact), at the cost of the box only
    w = _window(mask, 1)
    out[w] = ~edt_le(mask[w], r_px)
    return out


def dilate_r(mask, r_px):
    if not mask.any():
        return mask.copy()
    # only pixels within r_px of the mask can be set: the EDT on the mask's box grown by more than r_px (exact)
    out = np.zeros_like(mask)
    w = _window(mask, int(np.ceil(r_px)) + 1)
    out[w] = edt_le(~mask[w], r_px)
    return out


def open_r(mask, r_px):
    return dilate_r(erode_r(mask, r_px), r_px) & mask


def close_r(mask, r_px):
    if not mask.any():
        return mask.copy()      # closing nothing gives nothing (never a quarter disc at the frame corner; 1.5.1)
    return ~erode_r(~dilate_r(mask, r_px), r_px)


def geodesic_dilate(seed, domain, r_px):
    """Grow seed by r_px inside domain (alternating square and cross steps, an octagonal approximation)."""
    cur = (seed & domain).astype(np.uint8)
    dom = domain.astype(np.uint8)
    sq = np.ones((3, 3), np.uint8)
    cr = np.array([[0, 1, 0], [1, 1, 1], [0, 1, 0]], np.uint8)
    n = int(round(r_px / 1.207))
    for i in range(n):
        k = sq if i % 2 == 0 else cr
        nxt = cv2.dilate(cur, k) & dom
        if np.array_equal(nxt, cur):
            break
        cur = nxt
    return cur.astype(bool)


def label8(mask):
    return ndi.label(mask, structure=np.ones((3, 3), int))


def drop_small(mask, min_px):
    lab, n = label8(mask)
    if n == 0:
        return mask.copy()
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    keep = np.zeros(n + 1, bool)
    keep[1:] = sizes >= min_px
    return keep[lab]


def fill_small_holes(mask, max_px, forbid):
    """Fill holes of mask (components of ~mask not touching the border) smaller than max_px with no forbid pixel."""
    lab, n = label8(~mask)
    if n == 0:
        return mask.copy()
    sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
    border = np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]]))
    has_forbid = ndi.maximum(forbid.astype(np.uint8), lab, index=np.arange(1, n + 1))
    fill = np.zeros(n + 1, bool)
    fill[1:] = (sizes < max_px) & (has_forbid == 0)
    fill[border] = False
    fill[0] = False
    out = mask.copy()
    out[fill[lab]] = True
    return out


def skeleton_path(sk):
    """The longest shortest path through a 1-px skeleton (8-connected pixels; steps of 1 and sqrt 2), by an iterated
    double sweep in each connected piece (at most four sweeps; exact on a tree, half its length on a loop), each piece
    swept from its first pixel in raster order. Returns (the path's pixels as an (n, 2) array of (row, col), its
    length in pixels); an empty skeleton gives an empty path of length 0."""
    rr, cc = np.nonzero(sk)
    n = len(rr)
    if n == 0:
        return np.zeros((0, 2), int), 0.0
    idx = np.full(sk.shape, -1, np.int64)
    idx[rr, cc] = np.arange(n)
    H, W = sk.shape
    src, dst, wt = [], [], []
    for dr, dc, w in ((0, 1, 1.0), (1, -1, math.sqrt(2.0)), (1, 0, 1.0), (1, 1, math.sqrt(2.0))):
        r2, c2 = rr + dr, cc + dc
        ok = (r2 >= 0) & (r2 < H) & (c2 >= 0) & (c2 < W)
        j = np.full(n, -1, np.int64)
        j[ok] = idx[r2[ok], c2[ok]]
        m = j >= 0
        src.append(np.flatnonzero(m))
        dst.append(j[m])
        wt.append(np.full(int(m.sum()), w))
    src, dst, wt = np.concatenate(src), np.concatenate(dst), np.concatenate(wt)
    gm = csr_matrix((np.concatenate([wt, wt]), (np.concatenate([src, dst]), np.concatenate([dst, src]))),
                    shape=(n, n))
    ncomp, lab = connected_components(gm, directed=False)
    best_len, best_path = -1.0, None
    for k in range(ncomp):
        members = np.flatnonzero(lab == k)
        d = sp_dijkstra(gm, directed=False, indices=int(members[0]))
        cur, path = -1.0, None
        for _ in range(4):
            a = int(members[int(np.argmax(d[members]))])
            d, pred = sp_dijkstra(gm, directed=False, indices=a, return_predecessors=True)
            b = int(members[int(np.argmax(d[members]))])
            if float(d[b]) <= cur + 1e-9:
                break
            cur = float(d[b])
            path = [b]
            while path[-1] != a:
                path.append(int(pred[path[-1]]))
        if cur > best_len:
            best_len, best_path = cur, path
    pix = np.stack([rr[best_path], cc[best_path]], 1)
    return pix, max(best_len, 0.0)


def prune_by_width(g, D):
    """Remove, round after round, every end branch of the skeleton graph `g` whose length is at most the width at its
    root (twice the distance transform `D` at the junction it leaves: a branch into a corner or a bump of the edge,
    not a way); a branch between two ends, or the last node, is kept. Degree-2 nodes are merged after each round."""
    for _ in range(64):
        A = g.adj()
        drop = []
        for e in sorted(g.edges):
            d = g.edges[e]
            a, b = d['a'], d['b']
            if a == b or (len(A[a]) == 1) == (len(A[b]) == 1):
                continue
            end, root = (a, b) if len(A[a]) == 1 else (b, a)
            u, v = g.nodes[root]['p']
            r = float(D[int(np.clip(round(v), 0, D.shape[0] - 1)), int(np.clip(round(u), 0, D.shape[1] - 1))])
            if polyline_length(d['pts']) <= 2.0 * r:
                drop.append((e, end))
        if not drop:
            break
        for e, end in drop:
            del g.edges[e]
            del g.nodes[end]
        g.merge_degree2()


def part_shape(comp, f, cell_m):
    """B.1 (1.7.2): the skeleton length and the median width of one wide part, in metres. `comp` is the part's mask on
    its bounding box (capture pixels), measured on cells of f x f pixels (a cell is the part's when at least half of it
    is; the frame is an edge of the part, as everywhere in the area): its skeleton (Guo-Hall thinning, traced into a
    graph), the end branches no longer than the width at their root pruned (`prune_by_width`: the branches into the
    corners and bumps of its edge), the longest shortest path through what is left (its length end to end:
    `skeleton_path`), the length of that path (simplified to one cell, so that a staircase of pixels counts as the line
    it is) and the median width along it (twice the median of the part's distance transform at the path's pixels).
    Returns (length_m, median_width_m)."""
    h, w = comp.shape
    hs, ws = -(-h // f), -(-w // f)
    m = np.zeros((hs * f, ws * f), np.float32)
    m[:h, :w] = comp
    small = np.pad(m.reshape(hs, f, ws, f).mean(axis=(1, 3)) >= 0.5, 1)
    if not small.any():
        return 0.0, 0.0
    D = ndi.distance_transform_edt(small)
    g = G.skeleton_graph(G.guo_hall(small))
    prune_by_width(g, D)
    canvas = np.zeros(small.shape, np.uint8)
    for e in sorted(g.edges):
        pts = np.round(g.edges[e]['pts']).astype(np.int32)
        cv2.polylines(canvas, [pts.reshape(-1, 1, 2)], False, 1, thickness=1, lineType=cv2.LINE_8)
    for n in sorted(g.nodes):
        u, v = np.round(g.nodes[n]['p']).astype(int)
        canvas[int(np.clip(v, 0, canvas.shape[0] - 1)), int(np.clip(u, 0, canvas.shape[1] - 1))] = 1
    pix, _ = skeleton_path((canvas > 0) & small)
    if len(pix) == 0:
        return 0.0, 0.0
    width = 2.0 * float(np.median(D[pix[:, 0], pix[:, 1]])) * cell_m
    length = polyline_length(douglas_peucker(pix[:, ::-1].astype(float), 1.0)) * cell_m if len(pix) > 1 else 0.0
    return length, width


def class_roles(class_table):
    """{id: {'role', 'rule', 'names'[, 'kind_word']}} for every class of the table (G.1; an entry's `role` overrides the
    rule); `kind_word` for a class of the no-match row, whose objects are candidates of that kind (B.2)."""
    out = {}
    for cid in sorted(class_table):
        entry = class_table[cid]
        role, rule = RL.role_of_entry(entry)
        out[cid] = {'role': role, 'rule': rule, 'names': RL.entry_names(entry)}
        kw = RL.kind_class_word(entry)
        if kw:
            out[cid]['kind_word'] = kw
    return out


class Surface:
    def __init__(self, inp, P, closed_points_px=(), log=None):
        self.inp = inp
        self.P = P
        self.mpp = inp.mpp
        self.closed_points_px = list(closed_points_px)
        self.log = log or (lambda m: None)
        self.record = {}

    # ------------------------------------------------------------------------------------------------------------------
    def masks(self):
        inp, P, mpp = self.inp, self.P, self.mpp
        tags = inp.tags
        self.class_roles = class_roles(inp.class_table)
        self.role_of_id = {cid: v['role'] for cid, v in self.class_roles.items()}
        lut = np.full(256, R_CODE[RL.OCCLUDER], np.uint8)
        for cid, r in self.role_of_id.items():
            if 0 <= cid < 256:
                lut[cid] = R_CODE.get(r, R_CODE[RL.OCCLUDER])
        raw = lut[tags]
        self.raw_role = raw
        # occluders (vegetation included in the raster) take the role of the nearest other pixel within 3 m (G.1); a
        # pixel of role `none` (not part of the area) is neither filled nor a source of the fill
        occ = (raw == R_CODE[RL.OCCLUDER]) | (raw == R_CODE[RL.VEGETATION])
        none = raw == R_CODE[RL.NONE]
        self.occ = occ
        reach = P['occluder_reach_m'] / mpp
        src_bad = (occ | none) if none.any() else occ
        if occ.any() and (~src_bad).any():
            dist, idx = ndi.distance_transform_edt(src_bad, return_indices=True)
            res = raw[idx[0], idx[1]]
            role = np.where(occ, np.where(dist <= reach, res, R_CODE[RL.UNKNOWN]), raw).astype(np.uint8)
            del idx
        else:
            role = raw.copy()
        self.role = role
        self.none = role == R_CODE[RL.NONE]
        self.opening = role == R_CODE[RL.OPENING]
        # the grass rule on open ground (G.1): colours box-smoothed over 3.2 m, sampled >= 1 m from occluders
        og = role == R_CODE[RL.OPEN_GROUND]
        self.open_ground = og
        valid = (raw == R_CODE[RL.OPEN_GROUND]) & (edt(~occ) >= P['grass_sample_clear_m'] / mpp)
        k = int(round(P['grass_smooth_m'] / mpp))
        k = k + 1 if k % 2 == 0 else k
        rgb = inp.rgb.astype(np.float32)
        vf = valid.astype(np.float32)
        num = np.stack([cv2.boxFilter(rgb[..., c] * vf, -1, (k, k), normalize=False,
                                      borderType=cv2.BORDER_CONSTANT) for c in range(3)], -1)
        den = cv2.boxFilter(vf, -1, (k, k), normalize=False, borderType=cv2.BORDER_CONSTANT)
        has = den > 0.5
        sm = np.zeros_like(rgb)
        sm[has] = num[has] / den[has][:, None]
        if (~has).any() and has.any():
            _, idx = ndi.distance_transform_edt(~has, return_indices=True)
            sm = sm[idx[0], idx[1]]
            del idx
        hsv = cv2.cvtColor(np.clip(sm + 0.5, 0, 255).astype(np.uint8), cv2.COLOR_RGB2HSV)
        self.grass_band = self._grass_band(hsv, og)
        band = self.grass_band['band']
        grass = (hsv[..., 1] > P['grass_sat_min']) & (hsv[..., 0] >= band[0]) & (hsv[..., 0] <= band[1])
        lawn = open_r(og & grass, 0.5 * P['lawn_open_m'] / mpp) & og
        lawn |= role == R_CODE[RL.LAWN]
        self.hsv_smoothed = hsv
        side = role == R_CODE[RL.SIDEWALK]
        road = np.isin(role, [R_CODE[r] for r in RL.CARRIAGEWAY])
        barrier0 = np.isin(role, [R_CODE[r] for r in RL.BARRIERS])
        # 1.5: the way width and the unit, on the raw walkable surface, before any threshold in u
        self._measure_scale(side, og & ~lawn, barrier0, role)
        # yards: the open-ground component of each closed point (1.3, B.2), the gaps between its barriers sealed by
        # the smallest closing that leaves it clear of every road and sidewalk (walls missing from the raster)
        self.yards = []
        yard = np.zeros_like(og)
        if self.closed_points_px:
            dpub = edt(~(side | road)) * mpp
            for (u, v) in self.closed_points_px:
                iu = int(np.clip(round(u), 0, og.shape[1] - 1))
                iv = int(np.clip(round(v), 0, og.shape[0] - 1))
                chosen = None
                for r in um(P, 'yard_seal_radii_u'):
                    sealed = close_r(barrier0, r / mpp) if r > 0 else barrier0
                    lab, n = label8(og & ~sealed)
                    L = lab[iv, iu]
                    if L == 0:
                        if n == 0:
                            break
                        _, (qy, qx) = ndi.distance_transform_edt(lab == 0, return_indices=True)
                        L = lab[qy[iv, iu], qx[iv, iu]]
                    comp = lab == L
                    clear = float(dpub[comp].min()) if comp.any() else 0.0
                    chosen = (r, comp, clear)
                    if clear >= um(P, 'yard_clear_u'):
                        break
                if chosen is None:
                    continue
                r, comp, clear = chosen
                self.yards.append({'point_px': [float(u), float(v)], 'seal_radius_m': r,
                                   'clear_of_public_m': round(clear, 2), 'area_m2': float(comp.sum() * mpp * mpp),
                                   'sealed': clear >= um(P, 'yard_clear_u')})
                self.log('yard at px (%d, %d): seal radius %g m, %.0f m2, %.1f m clear of roads and sidewalks'
                         % (iu, iv, r, comp.sum() * mpp * mpp, clear))
                yard |= comp
        self.yard = yard
        paved = og & ~lawn
        # bridges: walkable where they join the walkable surface at both ends (G.1); openings are walkable (G.1)
        base = (side | paved | self.opening) & ~yard
        bridge = role == R_CODE[RL.BRIDGE]
        if bridge.any():
            lab, n = label8(bridge)
            for i in range(1, n + 1):
                comp = lab == i
                ring = dilate_r(comp, 2) & ~comp & base
                _, nc = label8(ring)
                if nc >= 2:
                    base |= comp
        barrier = barrier0 | (bridge & ~base)
        self.barrier = barrier
        W0 = base & ~barrier
        W0 = fill_small_holes(W0, um(P, 'hole_fill_u2') / mpp ** 2, (barrier | yard | self.none) if self.none.any()
                              else barrier | yard)
        W1 = open_r(W0, 0.5 * um(P, 'kerb_width_u') / mpp)
        self.kerb = W0 & ~W1
        self.walkable = drop_small(W1, um(P, 'min_component_u2') / mpp ** 2)
        self.lawn = lawn & ~barrier & ~yard
        self.paved = paved & ~yard
        self.sidewalk = side
        self.road_raw = road
        self.road = close_r(road, um(P, 'road_close_u') / mpp)
        self.road_line = role == R_CODE[RL.ROAD_LINE]
        self.road_line_raw = raw == R_CODE[RL.ROAD_LINE]
        self.parking = role == R_CODE[RL.PARKING]
        self.building = role == R_CODE[RL.BUILDING]
        self.water = role == R_CODE[RL.WATER]
        self.fence = np.isin(role, [R_CODE[r] for r in RL.FENCE_LIKE])
        self.unknown = role == R_CODE[RL.UNKNOWN]
        return self

    # ------------------------------------------------------------------------------------------------------------------
    def _measure_scale(self, side, paved, barrier0, role):
        """1.5: the way width w and the unit u, written into the parameters (`way_width_m`, `unit_m`) before any
        threshold in u is used. The evidence: the pieces of the opening role as the capture paints them (before the
        occluder fill); the sidewalk role; the raw walkable surface (sidewalk, paved open ground, openings and the
        bridges that join it at both ends; no lawn; occluders filled; minus barriers and water; no kerb, hole or
        component threshold)."""
        P = self.P
        meas = (side | paved | self.opening) & ~barrier0
        bridge = role == R_CODE[RL.BRIDGE]
        if bridge.any():
            lab, n = label8(bridge)
            for i in range(1, n + 1):
                comp = lab == i
                ring = dilate_r(comp, 2) & ~comp & meas
                _, nc = label8(ring)
                if nc >= 2:
                    meas |= comp
        rec = SC.measure(self.raw_role == R_CODE[RL.OPENING], side & meas, meas, self.mpp, P)
        rec['openings_painted_meta'] = getattr(self.inp, 'openings_painted', None)
        self.scale = rec
        P['way_width_m'] = rec['way_width_m']
        P['unit_m'] = rec['unit_m']
        self.log('scale (1.5): way width w = %.3f m (evidence: %s, %d ways measured); unit u = %g m (k = %d)'
                 % (rec['way_width_m'], rec['evidence'], rec['ways_measured'], rec['unit_m'], rec['k']))

    def scale_record(self):
        """The spec's scale block (Appendix A): way_width_m, unit_m, evidence, ways_measured."""
        s = self.scale
        return {'way_width_m': s['way_width_m'], 'unit_m': s['unit_m'], 'evidence': s['evidence'],
                'ways_measured': s['ways_measured']}

    # ------------------------------------------------------------------------------------------------------------------
    def _grass_band(self, hsv, og):
        """G.1 grass rule, its hue band taken from the data (an engine rule, recorded): among the open-ground pixels
        whose smoothed saturation is above grass_sat_min, the hue histogram within grass_band_range is split in two
        clusters (Otsu); when it dips between the clusters' peaks to grass_valley_frac of the lower one, the band is
        the side of that valley holding the median green (the median hue of those pixels within the G.1 band); with
        one mode, a green one, the band is the whole range (the mode with its dry or shaded tails). The G.1 numbers
        are the fallback: too little saturated ground for a lawn, no green, or a mode that is not green."""
        P = self.P
        hmin, hmax = int(P['grass_hue_min']), int(P['grass_hue_max'])
        lo, hi = (int(x) for x in P['grass_band_range'])
        out = {'band': [hmin, hmax], 'from': 'G.1 numbers', 'range': [lo, hi], 'sat_min': P['grass_sat_min']}
        if not P['grass_band_auto']:
            out['from'] = 'G.1 numbers (grass_band_auto off)'
            return out
        h = hsv[..., 0][og & (hsv[..., 1] > P['grass_sat_min'])].astype(np.int64)
        hist = np.bincount(h, minlength=181)[lo:hi + 1].astype(np.float64)
        if hist.sum() * self.mpp ** 2 < um(P, 'lawn_min_u2'):
            out['from'] = 'G.1 numbers (saturated open ground under lawn_min_u2)'
            return out
        green = h[(h >= hmin) & (h <= hmax)]
        if green.size == 0:
            out['from'] = 'G.1 numbers (no saturated open ground in the G.1 band)'
            return out
        med = float(np.median(green))
        k = np.arange(lo, hi + 1, dtype=np.float64)
        best = None
        for t in range(1, len(hist)):
            w0, w1 = hist[:t].sum(), hist[t:].sum()
            if w0 <= 0 or w1 <= 0:
                continue
            m0, m1 = (hist[:t] * k[:t]).sum() / w0, (hist[t:] * k[t:]).sum() / w1
            var = w0 * w1 * (m0 - m1) ** 2
            if best is None or var > best[0]:
                best = (var, t)
        sm = np.convolve(hist, np.ones(3) / 3.0, mode='same')
        out.update({'median_green': med, 'histogram_m2': {str(lo + i): round(float(v) * self.mpp ** 2, 1)
                                                          for i, v in enumerate(hist) if v > 0}})
        if best is not None:
            t = best[1]
            p0, p1 = int(np.argmax(sm[:t])), t + int(np.argmax(sm[t:]))
            v = p0 + int(np.argmin(sm[p0:p1 + 1]))
            out.update({'split': lo + t, 'peaks': [lo + p0, lo + p1], 'valley': lo + v})
            if sm[v] <= P['grass_valley_frac'] * min(sm[p0], sm[p1]):
                out['band'] = [lo + v, hi] if med >= lo + v else [lo, lo + v]
                out['from'] = 'two modes: the side of the valley holding the median green'
                return out
        peak = lo + int(np.argmax(sm))
        out['peak'] = peak
        if hmin <= peak <= hmax:
            out['band'] = [lo, hi]
            out['from'] = 'one green mode: the whole range'
        else:
            out['from'] = 'G.1 numbers (the one mode is not green)'
        return out

    # ------------------------------------------------------------------------------------------------------------------
    def finish(self):
        """Plazas (where the walkable surface is wider than plaza_width_m) and way strips (B.1)."""
        P, mpp = self.P, self.mpp
        W = self.walkable
        self.walk_ground = W | (self.lawn & ~self.yard)
        r = 0.5 * um(P, 'plaza_width_u') / mpp
        core = erode_r(W, r)
        # 1.5.0: a plaza never grows across an opening (B.1: the openings lie ON a plaza's outline, a door on the
        # outlines of the rooms it joins); without opening pixels the rule changes nothing
        has_op = bool((W & self.opening).any())
        Wp = W & ~self.opening if has_op else W
        Pz = geodesic_dilate(core, Wp, um(P, 'plaza_width_u') / mpp)
        Pz = close_r(Pz, um(P, 'plaza_close_u') / mpp) & Wp
        # strip pockets smaller than the minimum component that touch a plaza belong to it (slivers at notches); a
        # pocket holding an opening stays a way strip (1.5.0)
        S = W & ~Pz
        lab, n = label8(S)
        if n:
            sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
            touch = ndi.maximum(dilate_r(Pz, 1.5).astype(np.uint8), lab, index=np.arange(1, n + 1))
            fold = np.zeros(n + 1, bool)
            fold[1:] = (sizes < um(P, 'min_component_u2') / mpp ** 2) & (touch > 0)
            if has_op:
                fold[1:] &= ndi.maximum(self.opening.astype(np.uint8), lab, index=np.arange(1, n + 1)) == 0
            Pz = Pz | fold[lab]
        # 1.7.2 (B.1): an ELONGATED wide part (its skeleton longer than strip_aspect x its median width: a corridor, a
        # promenade, a wide pavement) is a way strip whatever its width; the compact wide parts are the plazas
        Pz, self.wide_parts = self._wide_parts(Pz, core)
        self.plaza = Pz
        self.strips = W & ~Pz
        a = mpp * mpp
        extra_areas = {}
        if self.opening.any():
            extra_areas[RL.OPENING] = float(self.opening.sum() * a)
        if self.none.any():
            extra_areas[RL.NONE] = float(self.none.sum() * a)
        self.record = {
            'class_roles': {str(k): dict({'role': v['role'], 'rule': v['rule'], 'names': v['names']},
                                         **({'kind_word': v['kind_word']} if v.get('kind_word') else {}))
                            for k, v in sorted(self.class_roles.items())},
            'grass_rule': {'smooth_m': P['grass_smooth_m'], 'sat_min': P['grass_sat_min'],
                           'hue': [P['grass_hue_min'], P['grass_hue_max']], 'sample_clear_m': P['grass_sample_clear_m'],
                           'lawn_open_m': P['lawn_open_m'], 'hue_band_used': self.grass_band['band'],
                           'band': self.grass_band},
            'yards': self.yards,
            'scale': self.scale,
            'areas_m2': {'walkable': float(W.sum() * a), 'kerb': float(self.kerb.sum() * a),
                         WD.LAWN: float(self.lawn.sum() * a), 'paved_open_ground': float(self.paved.sum() * a),
                         RL.SIDEWALK: float(self.sidewalk.sum() * a), 'plaza': float(Pz.sum() * a),
                         'strips': float(self.strips.sum() * a), RL.ROAD: float(self.road.sum() * a),
                         WD.YARD: float(self.yard.sum() * a), WD.WATER: float(self.water.sum() * a),
                         WD.BUILDING: float(self.building.sum() * a), RL.UNKNOWN: float(self.unknown.sum() * a),
                         **extra_areas},
            'kerb_rule': 'opening of the walkable surface by a disc of diameter %.2f m' % um(P, 'kerb_width_u'),
            'plaza_rule': 'core = walkable pixels farther than %.1f m from its edge (width > %.1f m), grown back '
                          'geodesically inside the walkable surface by %.1f m, closed by a disc of diameter 1 m'
                          % (r * mpp, um(P, 'plaza_width_u'), um(P, 'plaza_width_u')),
            'strip_aspect_rule': 'a wide part (a component of the plaza mask that holds wide core) whose skeleton is '
                                 'longer end to end (the longest shortest path through its Guo-Hall skeleton on cells '
                                 'of %.3f m, the end branches no longer than the width at their root pruned) than '
                                 'strip_aspect = %g x its median width along that path (twice the median of its '
                                 'distance transform) is elongated: a way strip, not a plaza, but for its pieces wider '
                                 'than square_min_width_u (grown back by that width) that are not elongated themselves'
                                 % (self.wide_cell_m, P['strip_aspect']),
            'wide_parts': self.wide_parts,
        }
        return self

    def _wide_parts(self, Pz, core):
        """B.1 (1.7.2): every wide part (an 8-connected component of the plaza mask that holds a pixel of the wide core;
        a pocket or sliver without one is no wide part and stays as it was), in label order, measured by `part_shape`;
        a part whose skeleton length exceeds strip_aspect x its median width is ELONGATED and leaves the plaza mask (it
        joins the way strips), but for its SQUARES: where the elongated part is wider than square_min_width_u (B.2: a
        square holds a circle that wide), grown back inside it by that width as the plaza rule grows its wide part, a
        piece that is not elongated itself stays a plaza (a square on a promenade, a hall on a corridor). Returns (the
        plaza mask of the compact parts and pieces, the records: part, area, centre, skeleton length, median width,
        aspect, decision, the pieces kept)."""
        P, mpp = self.P, self.mpp
        f = cells(um(P, 'strip_aspect_cell_u'), mpp)
        self.wide_cell_m = cell_m = f * mpp
        lim = float(P['strip_aspect'])
        lab, n = label8(Pz)
        recs = []
        self.elongated = np.zeros_like(Pz)
        if n == 0:
            return Pz, recs
        sl = ndi.find_objects(lab)
        has_core = ndi.maximum(core.astype(np.uint8), lab, index=np.arange(1, n + 1)) > 0
        rsq = 0.5 * um(P, 'square_min_width_u') / mpp
        H, W = Pz.shape
        out = Pz.copy()

        def centre(m, s0):
            ys, xs = np.nonzero(m)
            c = np.array([[xs.mean() + s0[1].start, ys.mean() + s0[0].start]], float)
            return [round(float(v), 3) for v in self.inp.pix_to_nav(c)[0]]

        for i in range(1, n + 1):
            if not has_core[i - 1]:
                continue
            s = sl[i - 1]
            comp = lab[s] == i
            length_m, width_m = part_shape(comp, f, cell_m)
            aspect = length_m / width_m if width_m > 0 else 0.0
            rec = {'part': len(recs) + 1, 'area_m2': round(float(comp.sum()) * mpp * mpp, 1),
                   'centre_world': centre(comp, s), 'skeleton_length_m': round(length_m, 2),
                   'median_width_m': round(width_m, 2), 'aspect': round(aspect, 3), 'decision': 'plaza'}
            recs.append(rec)
            if not aspect > lim:
                continue
            rec['decision'] = 'way strip (elongated)'
            # its squares: the part's own wide core at the square's width, grown back by that width inside the part
            pad = int(np.ceil(2 * rsq)) + 2
            w = (slice(max(s[0].start - pad, 0), min(s[0].stop + pad, H)),
                 slice(max(s[1].start - pad, 0), min(s[1].stop + pad, W)))
            m = lab[w] == i
            sq = erode_r(m, rsq)
            keep = np.zeros_like(m)
            pieces = []
            if sq.any():
                grown = geodesic_dilate(sq, m, 2 * rsq) & m
                plab, pn = label8(grown)
                psl = ndi.find_objects(plab)
                for j in range(1, pn + 1):
                    ps = psl[j - 1]
                    pc = plab[ps] == j
                    pl, pw = part_shape(pc, f, cell_m)
                    pa = pl / pw if pw > 0 else 0.0
                    ok = not pa > lim
                    pieces.append({'area_m2': round(float(pc.sum()) * mpp * mpp, 1),
                                   'centre_world': centre(pc, (slice(ps[0].start + w[0].start, None),
                                                               slice(ps[1].start + w[1].start, None))),
                                   'skeleton_length_m': round(pl, 2), 'median_width_m': round(pw, 2),
                                   'aspect': round(pa, 3), 'decision': 'plaza (a square of the part)' if ok
                                   else 'way strip (elongated)'})
                    if ok:
                        keep[ps] |= pc
            rec['square_pieces'] = pieces
            out[w] &= ~(m & ~keep)
            self.elongated[w] |= m & ~keep
        el = [r for r in recs if r['decision'] != 'plaza']
        if el:
            self.log('B.1 strip_aspect: %d of %d wide parts are elongated (way strips; %d square pieces kept as '
                     'plazas): %s' % (len(el), len(recs), sum(1 for r in el for q in r['square_pieces']
                                                                if q['decision'].startswith('plaza')),
                                      '; '.join('%.0f m2, %.1f m x %.1f m' % (r['area_m2'], r['skeleton_length_m'],
                                                                             r['median_width_m']) for r in el)))
        return out, recs
