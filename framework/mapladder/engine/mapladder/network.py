"""The pedestrian network: way strips, crossings, plaza walks, dead-end links and fronts (B.1, G.4 steps 2-4, 7)."""
import math

import cv2
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra as sp_dijkstra
import shapely
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from . import graph as G
from .surface import dilate_r, label8
from .util import cells, polyline_length
from .params import um

OFFS16 = [(0, 1), (1, 0), (1, 1), (1, -1), (1, 2), (2, 1), (1, -2), (2, -1)]


class GeoGrid:
    """A coarse grid over a walkable mask with 16-neighbour geodesic distances."""

    def __init__(self, mask_full, f, snap_cells):
        self.f = f
        self.snap2 = snap_cells ** 2
        H, W = mask_full.shape
        small = cv2.resize(mask_full.astype(np.uint8), (W // f, H // f), interpolation=cv2.INTER_AREA)
        self.m = small > 0
        self.h, self.w = self.m.shape
        self.idx = -np.ones(self.m.shape, np.int64)
        ys, xs = np.nonzero(self.m)
        self.cells = np.stack([ys, xs], 1)
        self.idx[ys, xs] = np.arange(len(ys))
        rows, cols, wts = [], [], []

        def inside(yy, xx, ok):
            okk = ok & (yy >= 0) & (yy < self.h) & (xx >= 0) & (xx < self.w)
            res = np.zeros_like(ok)
            res[okk] = self.m[yy[okk], xx[okk]]
            return res
        for dy, dx in OFFS16:
            L = math.hypot(dy, dx)
            y2, x2 = ys + dy, xs + dx
            ok = np.ones(len(ys), bool)
            ok = inside(y2, x2, ok)
            sy, sx = int(np.sign(dy)), int(np.sign(dx))
            if abs(dy) == 1 and abs(dx) == 1:          # diagonal: no corner cutting
                ok = inside(ys + dy, xs, ok) & inside(ys, xs + dx, ok)
            elif abs(dy) == 1 and abs(dx) == 2:        # knight moves: the two cells the segment passes
                ok = inside(ys, xs + sx, ok) & inside(ys + dy, xs + sx, ok)
            elif abs(dy) == 2 and abs(dx) == 1:
                ok = inside(ys + sy, xs, ok) & inside(ys + sy, xs + dx, ok)
            rows.append(self.idx[ys[ok], xs[ok]])
            cols.append(self.idx[y2[ok], x2[ok]])
            wts.append(np.full(int(ok.sum()), L))
        r = np.concatenate(rows)
        c = np.concatenate(cols)
        wv = np.concatenate(wts)
        n = len(ys)
        self.csr = csr_matrix((np.concatenate([wv, wv]), (np.concatenate([r, c]), np.concatenate([c, r]))),
                              shape=(n, n))
        self.n = n

    def cell_of(self, p):
        """Nearest grid cell index (inside the mask) of a full-res point."""
        cx = int(np.clip(round((p[0] + 0.5) / self.f - 0.5), 0, self.w - 1))
        cy = int(np.clip(round((p[1] + 0.5) / self.f - 0.5), 0, self.h - 1))
        if self.idx[cy, cx] >= 0:
            return int(self.idx[cy, cx])
        d = (self.cells[:, 0] - cy) ** 2 + (self.cells[:, 1] - cx) ** 2
        k = int(np.argmin(d))
        if d[k] > self.snap2 + 1e-9:
            return None
        return k

    def full(self, k):
        cy, cx = self.cells[k]
        return np.array([(cx + 0.5) * self.f - 0.5, (cy + 0.5) * self.f - 0.5])

    def run(self, sources, limit=np.inf):
        D, Pr, S = sp_dijkstra(self.csr, directed=False, indices=sources, return_predecessors=True,
                               min_only=True, limit=limit)
        return D, Pr, S

    def runs(self, sources, limit=np.inf):
        D, Pr = sp_dijkstra(self.csr, directed=False, indices=sources, return_predecessors=True, limit=limit)
        return D, Pr

    def path(self, Pr, dst):
        out = [dst]
        while Pr[out[-1]] >= 0:
            out.append(int(Pr[out[-1]]))
        return out[::-1]


def los(mask, a, b, step=0.5):
    L = math.hypot(b[0] - a[0], b[1] - a[1])
    n = max(2, int(L / step) + 1)
    t = np.linspace(0, 1, n)
    u = np.rint(a[0] + t * (b[0] - a[0])).astype(int)
    v = np.rint(a[1] + t * (b[1] - a[1])).astype(int)
    H, W = mask.shape
    ok = (u >= 0) & (u < W) & (v >= 0) & (v < H)
    if not ok.all():
        return False
    return bool(mask[v, u].all())


def string_pull(pts, mask):
    pts = np.asarray(pts, float)
    if len(pts) <= 2:
        return pts
    out = [pts[0]]
    i = 0
    m = len(pts)
    while i < m - 1:
        # exponential then binary search for the farthest visible point
        step = 1
        j = i + 1
        while i + step < m and los(mask, pts[i], pts[i + step]):
            j = i + step
            step *= 2
        lo, hi = j, min(m - 1, i + step)
        while lo < hi:
            mid = (lo + hi + 1) // 2
            if los(mask, pts[i], pts[mid]):
                lo = mid
            else:
                hi = mid - 1
        j = max(lo, i + 1)
        out.append(pts[j])
        i = j
    return np.array(out)


def node_walks_planar(g, tol_px, min_area_px):
    """B.1 (1.6.2): the walks across the plazas are noded where they meet. In the final G*, a node lying within tol_px
    of an open_area edge's interior splits that edge there, two open_area edges that cross or come within tol_px of
    each other without a common node get a junction where they meet, and two walks between the same nodes that
    enclose less than min_area_px are one walk (the shorter kept). Returns the number of nodes added or used."""
    from shapely.strtree import STRtree
    done = 0

    def split_at(e, n):
        d = g.edges[e]
        pts = d['pts']
        q = g.nodes[n]['p']
        best = None
        for i in range(len(pts) - 1):
            a_, b_ = pts[i], pts[i + 1]
            ab = b_ - a_
            L2 = float(ab @ ab)
            t = 0.0 if L2 == 0 else float(np.clip((q - a_) @ ab / L2, 0, 1))
            dist = float(np.hypot(*(q - (a_ + t * ab))))
            if best is None or dist < best[0]:
                best = (dist, i)
        i = best[1]
        extra = {k: v for k, v in d.items() if k not in ('a', 'b', 'pts', 'kind')}
        p1 = np.vstack([pts[:i + 1], [q]])
        p2 = np.vstack([[q], pts[i + 1:]])
        del g.edges[e]
        g.add_edge(d['a'], n, p1, d['kind'], **extra)
        g.add_edge(n, d['b'], p2, d['kind'], **extra)
    for _round in range(100000):
        eids = sorted(e for e, d in g.edges.items() if d['kind'] == 'open_area')
        if not eids:
            break
        lines = [LineString(g.edges[e]['pts']) for e in eids]
        tree = STRtree(lines)
        hit = None
        # a node on an open_area edge's interior
        for n in sorted(g.nodes):
            pt = Point(*g.nodes[n]['p'])
            for j in sorted(int(x) for x in tree.query(pt.buffer(tol_px))):
                e = eids[j]
                d = g.edges[e]
                if n in (d['a'], d['b']) or lines[j].distance(pt) > tol_px:
                    continue
                if min(np.hypot(*(g.nodes[n]['p'] - d['pts'][0])), np.hypot(*(g.nodes[n]['p'] - d['pts'][-1]))) \
                        <= tol_px:
                    continue
                hit = ('node', e, n)
                break
            if hit:
                break
        if hit is None:
            # two open_area edges meeting without a common node
            for i, e in enumerate(eids):
                for j in sorted(int(x) for x in tree.query(lines[i].buffer(tol_px))):
                    if j <= i:
                        continue
                    e2 = eids[j]
                    a, b = g.edges[e], g.edges[e2]
                    if {a['a'], a['b']} & {b['a'], b['b']}:
                        continue
                    if lines[i].distance(lines[j]) > tol_px:
                        continue
                    x = lines[i].intersection(lines[j])
                    if not x.is_empty:
                        q = np.array(x.representative_point().coords[0], float)
                    else:
                        from shapely.ops import nearest_points
                        p1_, p2_ = nearest_points(lines[i], lines[j])
                        q = np.array([(p1_.x + p2_.x) / 2.0, (p1_.y + p2_.y) / 2.0])
                    hit = ('cross', e, e2, q)
                    break
                if hit:
                    break
        if hit is None:
            break
        if hit[0] == 'node':
            split_at(hit[1], hit[2])
        else:
            n = g.add_node(hit[3], kind='junction')
            split_at(hit[1], n)
            split_at(hit[2], n)
        done += 1
    if done:
        G.remove_degenerate(g, min_area_px)
    return done


class Network:
    """Builds the network graph from the surface: G.4 steps 2 (ways, plazas, crossings) and 7 (redone walks)."""

    def __init__(self, inp, surf, P, zebras):
        self.inp, self.surf, self.P = inp, surf, P
        self.mpp = inp.mpp
        self.N = inp.N
        self.zebras = zebras
        self.walk_grid = None
        self.record = {}
        self._strip_graph = None

    # -------------------------------------------------------------------------------------------------
    def at_frame(self, p, tol=3.0):
        N = self.N
        return min(p[0] + 0.5, p[1] + 0.5, N - 0.5 - p[0], N - 0.5 - p[1]) <= tol

    def frame_side(self, p):
        N = self.N
        d = {'W': p[0] + 0.5, 'N': p[1] + 0.5, 'E': N - 0.5 - p[0], 'S': N - 0.5 - p[1]}
        return min(sorted(d), key=lambda k: d[k])

    def in_mask(self, mask, p):
        u = int(np.clip(round(p[0]), 0, self.N - 1))
        v = int(np.clip(round(p[1]), 0, self.N - 1))
        return bool(mask[v, u])

    # -------------------------------------------------------------------------------------------------
    def strip_graph(self):
        """Skeleton of the way strips, cut at the plaza boundaries (portals) and at the frame (exits)."""
        if self._strip_graph is not None:
            return self._strip_graph.copy()
        s, mpp, P = self.surf, self.mpp, self.P
        Sx = s.strips | (s.plaza & dilate_r(s.strips, um(P, 'strip_plaza_reach_u') / mpp))
        f = cells(um(P, 'strip_cell_u'), mpp)
        small = cv2.resize(Sx.astype(np.uint8), (self.N // f, self.N // f), interpolation=cv2.INTER_AREA) > 0
        pad = 40
        sk = G.zhang_suen(np.pad(small, pad, mode='edge'))[pad:-pad, pad:-pad]
        g = G.skeleton_graph(sk, scale=f)
        G.contract_short(g, um(P, 'skeleton_contract_u') / mpp)
        prot = lambda n: self.at_frame(g.nodes[n]['p'], 2.5 * f) or self.in_mask(s.plaza, g.nodes[n]['p'])
        G.prune_spurs(g, um(P, 'spur_prune_u') / mpp, protect=prot, min_area_px=um(P, 'hole_fill_u2') / mpp ** 2)
        G.heal_dead_ends(g, 4.0, protect=prot)
        G.prune_spurs(g, um(P, 'spur_prune_u') / mpp, protect=prot, min_area_px=um(P, 'hole_fill_u2') / mpp ** 2)
        self._prune_wide_spurs(g, prot)
        # cut at plaza boundaries
        out = G.Graph()
        nmap = {}
        plab, _ = label8(s.plaza)
        self.plaza_lab = plab

        def node_for(p, kind, **kw):
            key = (round(float(p[0]), 1), round(float(p[1]), 1))
            if key not in nmap:
                nmap[key] = out.add_node(p, kind=kind, **kw)
            return nmap[key]

        for e in sorted(g.edges):
            d = g.edges[e]
            pts = d['pts']
            inP = np.array([self.in_mask(s.plaza, p) for p in pts])
            # runs outside the plaza, each extended by one vertex into the plaza where it touches it
            i = 0
            n = len(pts)
            while i < n:
                if inP[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < n and not inP[j + 1]:
                    j += 1
                a_i = i - 1 if i > 0 else i
                b_i = j + 1 if j + 1 < n else j
                run = pts[a_i:b_i + 1]
                if len(run) >= 2 and polyline_length(run) > 0:
                    pa, pb = run[0], run[-1]

                    def endkind(idx, p, orig_node):
                        if inP[idx]:
                            return 'portal', {'plaza': int(plab[int(round(p[1])), int(round(p[0]))])}
                        if self.at_frame(p, 2.5 * f):
                            return 'boundary_exit', {}
                        return g.nodes[orig_node]['kind'] if orig_node is not None else 'junction', {}
                    ka, kwa = endkind(a_i, pa, d['a'] if a_i == 0 else None)
                    kb, kwb = endkind(b_i, pb, d['b'] if b_i == n - 1 else None)
                    if ka == 'boundary_exit':
                        pa = self._snap_to_frame(pa)
                    if kb == 'boundary_exit':
                        pb = self._snap_to_frame(pb)
                    na = node_for(pa, ka, **kwa)
                    nb = node_for(pb, kb, **kwb)
                    run = run.copy()
                    run[0], run[-1] = pa, pb
                    if na != nb:
                        out.add_edge(na, nb, run, 'walkway')
                    elif len(run) >= 4:
                        # a closed loop whose two ends are one node (a ring walkway joined by one way): kept as a
                        # loop; the loops enclosing less than hole_fill_u2 are dropped below as before (1.5.1)
                        out.add_edge(na, nb, run, 'walkway')
                i = j + 1
        keepk = lambda n: out.nodes[n]['kind'] in ('portal', 'boundary_exit')
        G.simplify_edges(out, um(P, 'simplify_u') / mpp)
        G.heal_dead_ends(out, 4.0, protect=keepk)
        G.prune_spurs(out, um(P, 'spur_prune_u') / mpp, protect=keepk, min_area_px=um(P, 'hole_fill_u2') / mpp ** 2)
        out.merge_degree2(keep=keepk)
        G.simplify_edges(out, um(P, 'simplify_u') / mpp)
        for n, nd in out.nodes.items():
            if nd['kind'] not in ('portal', 'boundary_exit'):
                nd['kind'] = 'junction'
        self._join_elongated(out)
        self._strip_graph = out
        return out.copy()

    # -------------------------------------------------------------------------------------------------
    # 1.7.2 (B.1 strip_aspect): an elongated wide part is a way strip; the strip skeleton of a part many metres wide
    # needs three things a narrow strip never did. Each acts only on the elongated parts (surf.elongated), so an area
    # without one keeps its network exactly.
    def _elongated(self):
        el = getattr(self.surf, 'elongated', None)
        return el if el is not None and el.any() else None

    def _prune_wide_spurs(self, g, prot):
        """A spur of the raw skeleton lying (at least half) in an elongated part and no longer than the part's width at
        its root (twice the walkable surface's distance transform at the junction it leaves) runs into a corner or a
        notch of the part, not along a way: it is pruned, round after round (as `surface.prune_by_width` for the
        part's measure); a spur at the frame or in a plaza keeps the B.1 rule."""
        el = self._elongated()
        if el is None:
            return
        D = ndi.distance_transform_edt(self.surf.walkable)
        N = self.N
        removed = 0
        for _ in range(64):
            A = g.adj()
            drop = []
            for e in sorted(g.edges):
                d = g.edges[e]
                a, b = d['a'], d['b']
                if a == b or (len(A[a]) == 1) == (len(A[b]) == 1):
                    continue
                end, root = (a, b) if len(A[a]) == 1 else (b, a)
                if prot(end) or len(A[root]) < 3:
                    continue
                pts = d['pts']
                u = np.clip(np.rint(pts[:, 0]).astype(int), 0, N - 1)
                v = np.clip(np.rint(pts[:, 1]).astype(int), 0, N - 1)
                if el[v, u].mean() < 0.5:
                    continue
                ru, rv = (int(np.clip(round(x), 0, N - 1)) for x in g.nodes[root]['p'])
                if polyline_length(pts) <= 2.0 * float(D[rv, ru]):
                    drop.append((e, end))
            if not drop:
                break
            for e, end in drop:
                if e in g.edges:
                    del g.edges[e]
                if end in g.nodes:
                    del g.nodes[end]
                removed += 1
            g.merge_degree2(keep=prot)
        self.record['wide_spurs_pruned'] = removed

    def _join_elongated(self, g):
        """The skeleton of an elongated part can fall apart where the part runs along the frame (the skeleton is taken
        with the frame padded by its edge pixels, so that a way leaving the frame ends at it, and the medial axis of a
        wide part cut by the frame lies outside it): two pieces of the network that touch one elongated part are
        joined by the shortest walk inside the part (geodesic grid, string-pulled), a walkway, until the pieces
        touching each part are one; recorded as wide_joins."""
        el = self._elongated()
        joins = []
        self.record['wide_joins'] = joins
        if el is None:
            return
        from .util import resample_polyline
        P, mpp, N = self.P, self.mpp, self.N
        elab, ne = label8(el)
        tried = set()
        for _ in range(4 * ne + 16):
            comps, seen = g.components()
            touch = {}
            for e in sorted(g.edges):
                d = g.edges[e]
                rp = resample_polyline(d['pts'], 2.0)
                u = np.clip(np.rint(rp[:, 0]).astype(int), 0, N - 1)
                v = np.clip(np.rint(rp[:, 1]).astype(int), 0, N - 1)
                for k in sorted(set(elab[v, u].tolist()) - {0}):
                    touch.setdefault(k, {}).setdefault(seen[d['a']], []).append(e)
            pair = None
            for k in sorted(touch):
                cs = sorted(touch[k])
                if len(cs) >= 2 and (k, cs[0], cs[1]) not in tried:
                    pair = (k, cs[0], cs[1])
                    break
            if pair is None:
                break
            tried.add(pair)
            k, ca, cb = pair
            piece = elab == k
            gg = self.geogrid(piece)

            def cells_of(es):
                out = set()
                for e in es:
                    rp = resample_polyline(g.edges[e]['pts'], gg.f * 0.5)
                    for q in rp:
                        if piece[int(np.clip(round(q[1]), 0, N - 1)), int(np.clip(round(q[0]), 0, N - 1))]:
                            c = gg.cell_of(q)
                            if c is not None:
                                out.add(c)
                return sorted(out)
            src, dst = cells_of(touch[k][ca]), cells_of(touch[k][cb])
            if not src or not dst:
                continue
            D, Pr, S = gg.run(src)
            dd = D[dst]
            if not np.isfinite(dd).any():
                continue
            best = dst[int(np.argmin(dd))]
            path = [gg.full(c) for c in gg.path(Pr, best)]
            ends = []
            for q, es in ((path[0], touch[k][ca]), (path[-1], touch[k][cb])):
                bd = None
                for e in es:
                    dist = LineString(g.edges[e]['pts']).distance(Point(q))
                    if bd is None or dist < bd[0]:
                        bd = (dist, e)
                ls = LineString(g.edges[bd[1]]['pts'])
                qq = np.array(ls.interpolate(ls.project(Point(q))).coords[0])
                ends.append(g.split_edge(bd[1], qq, kind='junction'))
            path[0], path[-1] = g.nodes[ends[0]]['p'], g.nodes[ends[1]]['p']
            pulled = string_pull(np.array(path), dilate_r(piece, um(P, 'pull_tolerance_u') / mpp))
            g.add_edge(ends[0], ends[1], pulled, 'walkway', link='wide_join')
            joins.append({'length_m': round(polyline_length(pulled) * mpp, 2),
                          'a_px': np.round(path[0], 1).tolist(), 'b_px': np.round(path[-1], 1).tolist()})

    def _snap_to_frame(self, p):
        N = self.N
        side = self.frame_side(p)
        q = np.array(p, float)
        if side == 'W':
            q[0] = -0.5
        elif side == 'E':
            q[0] = N - 0.5
        elif side == 'N':
            q[1] = -0.5
        else:
            q[1] = N - 0.5
        return q

    # -------------------------------------------------------------------------------------------------
    def _join_reach_m(self, p):
        """How far a crossing's end may join a way strip's skeleton (B.1): front_join_max_u; on an elongated wide part
        (1.7.2; within the kerb width of it) also its full width there, whose centre line can lie farther than that
        from its kerb (twice the largest distance transform of the walkable surface within twice front_join_max_u
        of the end)."""
        reach = um(self.P, 'front_join_max_u')
        el = self._elongated()
        if el is None:
            return reach
        k = um(self.P, 'kerb_width_u') / self.mpp
        u, v = int(np.clip(round(p[0]), 0, self.N - 1)), int(np.clip(round(p[1]), 0, self.N - 1))
        r0 = int(np.ceil(k)) + 1
        if not el[max(v - r0, 0):v + r0 + 1, max(u - r0, 0):u + r0 + 1].any():
            return reach
        if getattr(self, '_walk_dt', None) is None:
            self._walk_dt = ndi.distance_transform_edt(self.surf.walkable)
        r = int(np.ceil(2.0 * reach / self.mpp))
        win = self._walk_dt[max(v - r, 0):v + r + 1, max(u - r, 0):u + r + 1]
        return max(reach, 2.0 * float(win.max()) * self.mpp)

    def add_crossings(self, g):
        s = self.surf
        recs = []
        for k, z in enumerate(self.zebras):
            a, b = np.array(z['a_px']), np.array(z['b_px'])
            ends = []
            for p, reached in ((a, z['reached'][0]), (b, z['reached'][1])):
                if not reached:
                    ends.append(('dead', p, None))
                elif self.in_mask(s.plaza, p):
                    ends.append(('plaza', p, int(self.plaza_lab[int(round(p[1])), int(round(p[0]))])))
                else:
                    ends.append(('strip', p, None))
            pts = [a, b]
            node_ids = []
            for idx, (kind, p, pl) in enumerate(ends):
                if kind == 'plaza':
                    node_ids.append(g.add_node(p, kind='portal', plaza=pl, portal_kind='crossing'))
                elif kind == 'dead':
                    node_ids.append(g.add_node(p, kind='dead_end'))
                else:
                    # join the nearest point of a way strip skeleton (within 8 m)
                    best = None
                    for e, d in g.edges.items():
                        if d['kind'] != 'walkway':
                            continue
                        ls = LineString(d['pts'])
                        dist = ls.distance(Point(p))
                        if best is None or dist < best[0]:
                            best = (dist, e)
                    if best is not None and best[0] * self.mpp <= self._join_reach_m(p):
                        q = np.array(LineString(g.edges[best[1]]['pts']).interpolate(
                            LineString(g.edges[best[1]]['pts']).project(Point(p))).coords[0])
                        nid = g.split_edge(best[1], q, kind='junction')
                        if idx == 0:
                            pts = [g.nodes[nid]['p']] + pts
                        else:
                            pts = pts + [g.nodes[nid]['p']]
                        node_ids.append(nid)
                    else:
                        node_ids.append(g.add_node(p, kind='dead_end'))
            e = g.add_edge(node_ids[0], node_ids[1], np.array(pts), 'crossing', zebra=k,
                           source=z.get('source', 'zebra'))
            recs.append({'zebra': k, 'edge': e, 'ends': [x[0] for x in ends]})
        return recs

    # -------------------------------------------------------------------------------------------------
    def plaza_frame_portals(self):
        """One portal per contiguous run of a plaza along each side of the frame, at the run's middle."""
        plab = self.plaza_lab
        N = self.N
        out = []
        sides = {'N': (plab[0, :], lambda i: (i, -0.5)), 'S': (plab[N - 1, :], lambda i: (i, N - 0.5)),
                 'W': (plab[:, 0], lambda i: (-0.5, i)), 'E': (plab[:, N - 1], lambda i: (N - 0.5, i))}
        for side in ('N', 'E', 'S', 'W'):
            arr, pos = sides[side]
            i = 0
            while i < N:
                if arr[i] == 0:
                    i += 1
                    continue
                j = i
                while j + 1 < N and arr[j + 1] == arr[i]:
                    j += 1
                mid = 0.5 * (i + j)
                out.append({'plaza': int(arr[i]), 'p': np.array(pos(mid), float), 'kind': 'boundary_exit',
                            'side': side, 'run_px': [int(i), int(j)]})
                i = j + 1
        return out

    def plaza_walks(self, g, extra_portals=()):
        """Join every pair of portals of one plaza by the shortest walk inside it; drop a walk when the walk through
        a third portal is at most 5 % longer; node the kept walks where they meet (open_area edges)."""
        s, mpp = self.surf, self.mpp
        prune = self.P['portal_prune']
        portals = {}
        for n, nd in g.nodes.items():
            if nd['kind'] == 'portal' and nd.get('plaza'):
                portals.setdefault(nd['plaza'], []).append(n)
        for fp in self.plaza_frame_portals():
            n = g.add_node(fp['p'], kind='boundary_exit', plaza=fp['plaza'], side=fp['side'], run_px=fp['run_px'],
                           portal_kind='frame')
            portals.setdefault(fp['plaza'], []).append(n)
        for ep in extra_portals:
            pl = int(self.plaza_lab[int(round(ep['p'][1])), int(round(ep['p'][0]))])
            if pl <= 0:
                continue
            n = g.add_node(ep['p'], kind='place_front', plaza=pl, portal_kind='front', place=ep['place'])
            ep['node'] = n
            portals.setdefault(pl, []).append(n)
        self.record.setdefault('plazas', {})
        tol_mask = dilate_r(s.plaza, um(self.P, 'pull_tolerance_u') / mpp)
        for pl in sorted(portals):
            ns = portals[pl]
            # merge portals closer than portal_merge_u (keep the first)
            keep = []
            for n in ns:
                # a landmark's front portal is never merged away: its node is the landmark's front (1.5.1)
                if g.nodes[n]['kind'] == 'place_front' or \
                        all(np.hypot(*(g.nodes[n]['p'] - g.nodes[k]['p'])) * mpp > um(self.P, 'portal_merge_u')
                            for k in keep):
                    keep.append(n)
                else:
                    k = min(keep, key=lambda k: np.hypot(*(g.nodes[n]['p'] - g.nodes[k]['p'])))
                    self._merge_nodes(g, k, n)
            ns = keep
            comp = self.plaza_lab == pl
            area = float(comp.sum() * mpp * mpp)
            rec = {'area_m2': area, 'portals': len(ns), 'walks_all': 0, 'walks_kept': 0}
            self.record['plazas'][str(pl)] = rec
            if len(ns) < 2:
                continue
            gg = self.geogrid(comp)
            cells = [gg.cell_of(g.nodes[n]['p']) for n in ns]
            ok = [c is not None for c in cells]
            ns = [n for n, o in zip(ns, ok) if o]
            cells = [c for c in cells if c is not None]
            if len(ns) < 2:
                continue
            D, Pr = gg.runs(cells)
            k = len(ns)
            paths = {}
            Lm = np.full((k, k), np.inf)
            for i in range(k):
                Lm[i, i] = 0
                for j in range(i + 1, k):
                    if not np.isfinite(D[i, cells[j]]):
                        continue
                    cp = gg.path(Pr[i], cells[j])
                    pts = np.array([gg.full(c) for c in cp])
                    pts[0] = g.nodes[ns[i]]['p']
                    pts[-1] = g.nodes[ns[j]]['p']
                    pulled = string_pull(pts, tol_mask)
                    paths[(i, j)] = pulled
                    Lm[i, j] = Lm[j, i] = polyline_length(pulled)
            kept = []
            for (i, j), pts in sorted(paths.items()):
                drop = False
                for b in range(k):
                    if b in (i, j):
                        continue
                    if Lm[i, b] + Lm[b, j] <= (1 + prune) * Lm[i, j]:
                        drop = True
                        break
                if not drop:
                    kept.append((i, j, pts))
            rec['walks_all'] = len(paths)
            rec['walks_kept'] = len(kept)
            self._node_walks(g, [(ns[i], ns[j], pts) for i, j, pts in kept])
        return g

    def _merge_nodes(self, g, keep, drop):
        for e, d in g.edges.items():
            if d['a'] == drop:
                d['a'] = keep
                d['pts'][0] = g.nodes[keep]['p']
            if d['b'] == drop:
                d['b'] = keep
                d['pts'][-1] = g.nodes[keep]['p']
        if g.nodes[drop]['kind'] == 'boundary_exit':
            g.nodes[keep]['kind'] = 'boundary_exit'
        del g.nodes[drop]

    def _node_walks(self, g, walks):
        """Add walks as open_area edges, noded where they cross or share vertices."""
        if not walks:
            return
        lines = []
        for a, b, pts in walks:
            if polyline_length(pts) <= 0:
                continue
            lines.append(LineString(pts))
        grid = 0.25
        merged = unary_union([shapely.set_precision(l, grid) for l in lines])
        segs = list(merged.geoms) if hasattr(merged, 'geoms') else [merged]
        endpoints = {}
        anchor = {}
        for a, b, pts in walks:
            for n in (a, b):
                anchor[n] = g.nodes[n]['p']

        def nid_for(xy):
            key = (round(xy[0] / grid) * grid, round(xy[1] / grid) * grid)
            if key in endpoints:
                return endpoints[key]
            # an existing portal within 1 px
            for n, p in anchor.items():
                if abs(p[0] - xy[0]) <= 1.0 and abs(p[1] - xy[1]) <= 1.0:
                    endpoints[key] = n
                    return n
            n = g.add_node(np.array(xy, float), kind='junction')
            endpoints[key] = n
            return n
        for sgm in segs:
            c = np.array(sgm.coords)
            if len(c) < 2:
                continue
            na = nid_for(c[0])
            nb = nid_for(c[-1])
            if na == nb and polyline_length(c) < 1.0:
                continue
            c[0] = g.nodes[na]['p']
            c[-1] = g.nodes[nb]['p']
            g.add_edge(na, nb, c, 'open_area')

    def geogrid(self, mask):
        """The geodesic walk grid over a mask: cells of geodesic_cell_u, snapping within geodesic_snap_u."""
        f = cells(um(self.P, 'geodesic_cell_u'), self.mpp)
        return GeoGrid(mask, f, um(self.P, 'geodesic_snap_u') / (f * self.mpp))

    # -------------------------------------------------------------------------------------------------
    def walk_ground_grid(self):
        if self.walk_grid is None:
            self.walk_grid = self.geogrid(self.surf.walk_ground)
        return self.walk_grid

    def raster_edges(self, g, gg, exclude=()):
        lab = -np.ones((gg.h, gg.w), np.int64)
        for e in sorted(g.edges):
            if e in exclude:
                continue
            pts = g.edges[e]['pts']
            from .util import resample_polyline
            rp = resample_polyline(pts, gg.f * 0.5)
            cx = np.clip(np.rint((rp[:, 0] + 0.5) / gg.f - 0.5).astype(int), 0, gg.w - 1)
            cy = np.clip(np.rint((rp[:, 1] + 0.5) / gg.f - 0.5).astype(int), 0, gg.h - 1)
            lab[cy, cx] = e
        return lab

    def deadend_links(self, g):
        """Join a dead end to the nearest other way over walkable ground when the walk is at most 30 m and the
        network detour is more than 3 times the walk (open_area links)."""
        P = self.P
        mpp = self.mpp
        gg = self.walk_ground_grid()
        added = []
        A = g.adj()
        dead = [n for n in sorted(g.nodes) if len(A[n]) == 1 and g.nodes[n]['kind'] in ('junction', 'dead_end')]
        for n in dead:
            if n not in g.nodes:
                continue
            A = g.adj()
            if len(A[n]) != 1:
                continue
            # the dead end's own chain up to the first branching node
            own = set()
            x, prev_e = n, None
            while True:
                es = [e for e in A[x] if e != prev_e]
                if len(A[x]) > 2 and x != n:
                    break
                if not es:
                    break
                e = es[0]
                own.add(e)
                prev_e = e
                x = g.other(e, x)
                if len(A[x]) != 2:
                    break
            lab = self.raster_edges(g, gg, exclude=own)
            c0 = gg.cell_of(g.nodes[n]['p'])
            if c0 is None:
                continue
            D, Pr, S = gg.run([c0], limit=um(P, 'deadend_link_max_u') / (mpp * gg.f))
            cand = np.nonzero(np.isfinite(D))[0]
            if len(cand) == 0:
                continue
            cy, cx = gg.cells[cand, 0], gg.cells[cand, 1]
            hit = lab[cy, cx] >= 0
            if not hit.any():
                continue
            cand = cand[hit]
            best = cand[np.argmin(D[cand])]
            walk_m = float(D[best] * gg.f * mpp)
            if walk_m > um(P, 'deadend_link_max_u'):
                continue
            e_t = int(lab[gg.cells[best, 0], gg.cells[best, 1]])
            q = np.array(LineString(g.edges[e_t]['pts']).interpolate(
                LineString(g.edges[e_t]['pts']).project(Point(gg.full(best)))).coords[0])
            # network detour from the dead end to q
            dist, _ = g.dijkstra(n, mpp)
            d_e = g.edges[e_t]
            ls = LineString(d_e['pts'])
            t = ls.project(Point(q))
            via = min(dist.get(d_e['a'], np.inf) + t * mpp, dist.get(d_e['b'], np.inf) + (ls.length - t) * mpp)
            if via <= P['deadend_detour_factor'] * walk_m:
                continue
            path = [gg.full(c) for c in gg.path(Pr, best)]
            path[0] = g.nodes[n]['p']
            m_t = g.split_edge(e_t, q, kind='junction')
            path[-1] = g.nodes[m_t]['p']
            pulled = string_pull(np.array(path), dilate_r(self.surf.walk_ground, um(self.P, 'pull_tolerance_u') / mpp))
            g.add_edge(n, m_t, pulled, 'open_area', link='dead_end')
            added.append({'from': n, 'to': m_t, 'walk_m': walk_m, 'detour_m': float(via) if np.isfinite(via) else None})
        self.record['deadend_links'] = added
        return added

    # -------------------------------------------------------------------------------------------------
    def cleanup(self, g):
        """Drop degenerate loops and parallel duplicates, contract sub-metre edges between plain junctions, merge
        degree-2 nodes of one way kind."""
        keep = lambda n: g.nodes[n]['kind'] in ('boundary_exit', 'place_front') or bool(g.nodes[n].get('places'))
        G.remove_degenerate(g, um(self.P, 'hole_fill_u2') / self.mpp ** 2)
        G.contract_short(g, um(self.P, 'skeleton_contract_u') / self.mpp, protect=keep)
        G.remove_degenerate(g, um(self.P, 'hole_fill_u2') / self.mpp ** 2)
        g.merge_degree2(keep=lambda n: keep(n) or g.nodes[n]['kind'] == 'portal')
        return g

    def half_crossings(self, g):
        """G.3, 3.1 (an engine rule, recorded): a crossing way that ends in a dead end off the walk ground (in the
        carriageway, or on a refuge that is no walkable surface) is a zebra cut short where the frame clips its stripes;
        drawn, it would show a dead end the world lacks, so it is removed with that node (a node it leaves between two
        ways of one kind is merged by the degree-2 rule of the cleanup)."""
        A = g.adj()
        cut = []
        for e, d in sorted(g.edges.items()):
            if d['kind'] != 'crossing':
                continue
            for n in (d['a'], d['b']):
                nd = g.nodes[n]
                if len(A[n]) == 1 and nd['kind'] != 'boundary_exit' and not nd.get('places') and \
                        not self.in_mask(self.surf.walk_ground, nd['p']):
                    cut.append((e, n))
        out = []
        for e, n in cut:
            if e not in g.edges or n not in g.nodes:
                continue
            other = g.other(e, n)
            out.append({'length_m': round(g.length(e, self.mpp), 2),
                        'dead_end_px': np.round(g.nodes[n]['p'], 2).tolist()})
            g.remove_node(n)
            if other in g.nodes and not g.adj()[other] and g.nodes[other]['kind'] != 'boundary_exit':
                g.remove_node(other)
        self.record['half_crossings'] = out
        return out

    def assemble(self, extra_portals=()):
        g = self.strip_graph()
        cross = self.add_crossings(g)
        self.plaza_walks(g, extra_portals)
        g.merge_degree2(keep=lambda n: g.nodes[n]['kind'] in ('boundary_exit', 'place_front', 'portal'))
        self.deadend_links(g)
        self.half_crossings(g)
        self.cleanup(g)
        self.record['crossings'] = cross
        return g

    # -------------------------------------------------------------------------------------------------
    def front_of(self, g, band_mask_full, centroid_px, max_walk_m=None):
        """The network point with the shortest walk over walkable ground from the band (walkable ground within 3 u of a
        footprint), within front_walk_max_u; ties (within front_tie_u of walk) go to the point nearest to its centroid.
        Returns dict(walk_m, edge, point, stand) or None when no walk reaches the network."""
        if max_walk_m is None:
            max_walk_m = um(self.P, 'front_walk_max_u')
        gg = self.walk_ground_grid()
        f = gg.f
        small = cv2.resize(band_mask_full.astype(np.uint8), (gg.w, gg.h), interpolation=cv2.INTER_AREA) > 0
        src = gg.idx[small & gg.m]
        src = src[src >= 0]
        if len(src) == 0:
            return None
        D, Pr, S = gg.run(np.sort(src), limit=max_walk_m / (self.mpp * f))
        lab = getattr(self, '_front_lab', None)
        if (lab is None or getattr(self, '_front_lab_g', None) is not g
                or getattr(self, '_front_lab_n', None) != len(g.edges)):
            lab = self.raster_edges(g, gg)
            self._front_lab, self._front_lab_g, self._front_lab_n = lab, g, len(g.edges)
        cand = np.nonzero(np.isfinite(D))[0]
        cy, cx = gg.cells[cand, 0], gg.cells[cand, 1]
        hit = lab[cy, cx] >= 0
        if not hit.any():
            return None
        cand = cand[hit]
        dmin = D[cand].min()
        near = cand[D[cand] <= dmin + um(self.P, 'front_tie_u') / (self.mpp * f)]
        pos = np.array([gg.full(c) for c in near])
        k = int(np.argmin(np.hypot(pos[:, 0] - centroid_px[0], pos[:, 1] - centroid_px[1])))
        best = near[k]
        e = int(lab[gg.cells[best, 0], gg.cells[best, 1]])
        ls = LineString(g.edges[e]['pts'])
        q = np.array(ls.interpolate(ls.project(Point(gg.full(best)))).coords[0])
        stand_cell = int(S[best])
        path = [gg.full(c) for c in gg.path(Pr, best)]
        return {'walk_m': float(D[best] * f * self.mpp), 'edge': e, 'point': q, 'stand': gg.full(stand_cell),
                'path': np.array(path)}
