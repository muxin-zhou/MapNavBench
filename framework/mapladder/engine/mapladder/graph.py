"""A small planar graph type, Zhang-Suen thinning and skeleton-to-graph tracing (B.1)."""
import heapq

import numpy as np
from scipy import ndimage as ndi

from .util import douglas_peucker, polyline_length


class Graph:
    """Nodes {id: {'p': np.array([u, v]), 'kind': str, ...}}, edges {id: {'a', 'b', 'pts' (a -> b), 'kind'}}.
    Coordinates are full-resolution capture pixels (u right, v down)."""

    def __init__(self):
        self.nodes = {}
        self.edges = {}
        self._nid = 0
        self._eid = 0

    def add_node(self, p, kind='junction', **kw):
        i = self._nid
        self._nid += 1
        self.nodes[i] = dict(p=np.asarray(p, float), kind=kind, **kw)
        return i

    def add_edge(self, a, b, pts, kind='walkway', **kw):
        pts = np.asarray(pts, float)
        if len(pts) < 2:
            pts = np.stack([self.nodes[a]['p'], self.nodes[b]['p']])
        pts = pts.copy()
        pts[0] = self.nodes[a]['p']
        pts[-1] = self.nodes[b]['p']
        i = self._eid
        self._eid += 1
        self.edges[i] = dict(a=a, b=b, pts=pts, kind=kind, **kw)
        return i

    def remove_edge(self, e):
        del self.edges[e]

    def remove_node(self, n):
        for e in [e for e, d in self.edges.items() if d['a'] == n or d['b'] == n]:
            del self.edges[e]
        del self.nodes[n]

    def adj(self):
        A = {n: [] for n in self.nodes}
        for e, d in self.edges.items():
            A[d['a']].append(e)
            if d['b'] != d['a']:
                A[d['b']].append(e)
            else:
                A[d['a']].append(e)
        return A

    def degree(self, n, A=None):
        A = A or self.adj()
        return len(A[n])

    def other(self, e, n):
        d = self.edges[e]
        return d['b'] if d['a'] == n else d['a']

    def pts_from(self, e, n):
        d = self.edges[e]
        return d['pts'] if d['a'] == n else d['pts'][::-1]

    def length(self, e, mpp=1.0):
        return polyline_length(self.edges[e]['pts']) * mpp

    def split_edge(self, e, q, kind='junction', snap_px=0.5, **kw):
        """Split edge e at the point of its polyline nearest to q; returns the node id there."""
        d = self.edges[e]
        pts = d['pts']
        best = None
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            ab = b - a
            L2 = float(ab @ ab)
            t = 0.0 if L2 == 0 else float(np.clip((q - a) @ ab / L2, 0, 1))
            c = a + t * ab
            dist = float(np.hypot(*(q - c)))
            if best is None or dist < best[0]:
                best = (dist, i, t, c)
        _, i, t, c = best
        if np.hypot(*(c - pts[0])) <= snap_px:
            return d['a']
        if np.hypot(*(c - pts[-1])) <= snap_px:
            return d['b']
        n = self.add_node(c, kind=kind, **kw)
        p1 = np.vstack([pts[:i + 1], [c]])
        p2 = np.vstack([[c], pts[i + 1:]])
        extra = {k: v for k, v in d.items() if k not in ('a', 'b', 'pts', 'kind')}
        self.add_edge(d['a'], n, p1, d['kind'], **extra)
        self.add_edge(n, d['b'], p2, d['kind'], **extra)
        del self.edges[e]
        return n

    def merge_degree2(self, keep=lambda n: False):
        """Merge degree-2 nodes whose two edges have the same kind (and no keep flag)."""
        changed = True
        while changed:
            changed = False
            A = self.adj()
            for n in list(self.nodes):
                if n not in self.nodes or keep(n):
                    continue
                es = A.get(n, [])
                if len(es) != 2 or es[0] == es[1]:
                    continue
                e1, e2 = es
                if e1 not in self.edges or e2 not in self.edges:
                    continue
                d1, d2 = self.edges[e1], self.edges[e2]
                if d1['kind'] != d2['kind']:
                    continue
                a = self.other(e1, n)
                b = self.other(e2, n)
                if a == n or b == n:
                    continue
                p = np.vstack([self.pts_from(e1, a), self.pts_from(e2, n)[1:]])
                extra = {k: v for k, v in d1.items() if k not in ('a', 'b', 'pts', 'kind')}
                kind = d1['kind']
                del self.edges[e1]
                del self.edges[e2]
                del self.nodes[n]
                self.add_edge(a, b, p, kind, **extra)
                changed = True
                A = self.adj()

    def components(self):
        A = self.adj()
        seen = {}
        comps = []
        for n in sorted(self.nodes):
            if n in seen:
                continue
            k = len(comps)
            stack = [n]
            seen[n] = k
            comp = []
            while stack:
                x = stack.pop()
                comp.append(x)
                for e in A[x]:
                    y = self.other(e, x)
                    if y not in seen:
                        seen[y] = k
                        stack.append(y)
            comps.append(sorted(comp))
        return comps, seen

    def dijkstra(self, src, mpp=1.0, weight=None, allowed_edges=None):
        A = self.adj()
        dist = {src: 0.0}
        prev = {}
        pq = [(0.0, src)]
        while pq:
            dd, x = heapq.heappop(pq)
            if dd > dist.get(x, 1e18):
                continue
            for e in A[x]:
                if allowed_edges is not None and e not in allowed_edges:
                    continue
                y = self.other(e, x)
                w = weight(e) if weight else self.length(e, mpp)
                nd = dd + w
                if nd < dist.get(y, 1e18) - 1e-12:
                    dist[y] = nd
                    prev[y] = (x, e)
                    heapq.heappush(pq, (nd, y))
        return dist, prev

    def copy(self):
        g = Graph()
        g.nodes = {k: dict(v, p=v['p'].copy()) for k, v in self.nodes.items()}
        g.edges = {k: dict(v, pts=v['pts'].copy()) for k, v in self.edges.items()}
        g._nid, g._eid = self._nid, self._eid
        return g


def path_nodes_edges(prev, src, dst):
    nodes, edges = [dst], []
    x = dst
    while x != src:
        p, e = prev[x]
        edges.append(e)
        nodes.append(p)
        x = p
    return nodes[::-1], edges[::-1]


# ------------------------------------------------------------------------------------------------
# thinning


def zhang_suen(mask):
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask.copy()
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
    img[1:-1, 1:-1] = mask[y0:y1, x0:x1]
    while True:
        changed = False
        for it in (0, 1):
            P2 = img[:-2, 1:-1]
            P3 = img[:-2, 2:]
            P4 = img[1:-1, 2:]
            P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]
            P7 = img[2:, :-2]
            P8 = img[1:-1, :-2]
            P9 = img[:-2, :-2]
            C = img[1:-1, 1:-1]
            B = (P2.astype(np.int16) + P3 + P4 + P5 + P6 + P7 + P8 + P9)
            seq = [P2, P3, P4, P5, P6, P7, P8, P9, P2]
            A = np.zeros(C.shape, np.int16)
            for k in range(8):
                A += (seq[k] == 0) & (seq[k + 1] == 1)
            if it == 0:
                m = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P6) == 0) & ((P4 * P6 * P8) == 0)
            else:
                m = (C == 1) & (B >= 2) & (B <= 6) & (A == 1) & ((P2 * P4 * P8) == 0) & ((P2 * P6 * P8) == 0)
            if m.any():
                C[m] = 0
                changed = True
        if not changed:
            break
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = img[1:-1, 1:-1].astype(bool)
    return out


def guo_hall(mask):
    """Guo-Hall thinning (1989; the two-subiteration parallel form): a one-pixel, 8-connected skeleton that keeps a
    diagonal band of any width (Zhang-Suen can erase a band at 45 degrees whose thinning passes through two pixels of
    thickness). Used to measure the wide parts (B.1 strip_aspect, 1.7.2); the way strips keep `zhang_suen`."""
    ys, xs = np.nonzero(mask)
    if len(xs) == 0:
        return mask.copy()
    y0, y1, x0, x1 = ys.min(), ys.max() + 1, xs.min(), xs.max() + 1
    img = np.zeros((y1 - y0 + 2, x1 - x0 + 2), np.uint8)
    img[1:-1, 1:-1] = mask[y0:y1, x0:x1]
    while True:
        changed = False
        for it in (0, 1):
            P2 = img[:-2, 1:-1]
            P3 = img[:-2, 2:]
            P4 = img[1:-1, 2:]
            P5 = img[2:, 2:]
            P6 = img[2:, 1:-1]
            P7 = img[2:, :-2]
            P8 = img[1:-1, :-2]
            P9 = img[:-2, :-2]
            C = img[1:-1, 1:-1]
            c = (((1 - P2) & (P3 | P4)).astype(np.int16) + ((1 - P4) & (P5 | P6)) + ((1 - P6) & (P7 | P8))
                 + ((1 - P8) & (P9 | P2)))
            n1 = (P9 | P2).astype(np.int16) + (P3 | P4) + (P5 | P6) + (P7 | P8)
            n2 = (P2 | P3).astype(np.int16) + (P4 | P5) + (P6 | P7) + (P8 | P9)
            n = np.minimum(n1, n2)
            if it == 0:
                q = (P6 | P7 | (1 - P9)) & P8
            else:
                q = (P2 | P3 | (1 - P5)) & P4
            m = (C == 1) & (c == 1) & (n >= 2) & (n <= 3) & (q == 0)
            if m.any():
                C[m] = 0
                changed = True
        if not changed:
            break
    out = np.zeros_like(mask, dtype=bool)
    out[y0:y1, x0:x1] = img[1:-1, 1:-1].astype(bool)
    return out


_NB = [(-1, -1), (-1, 0), (-1, 1), (0, -1), (0, 1), (1, -1), (1, 0), (1, 1)]


def skeleton_graph(skel, scale=1.0, offset=(0.0, 0.0)):
    """Trace a 1-px skeleton into a Graph. Pixel (r, c) of skel maps to full-res (u, v) =
    ((c + 0.5) * scale - 0.5 + offset[0], (r + 0.5) * scale - 0.5 + offset[1])."""
    sk = skel.astype(np.uint8)
    cnt = ndi.convolve(sk, np.ones((3, 3), np.uint8), mode='constant') - sk
    cnt = cnt * sk
    # crossing number: 0 -> 1 transitions around the 8-neighbourhood in cyclic order (staircase corners count 2)
    P = np.pad(sk, 1)
    ring = [P[:-2, 1:-1], P[:-2, 2:], P[1:-1, 2:], P[2:, 2:], P[2:, 1:-1], P[2:, :-2], P[1:-1, :-2], P[:-2, :-2]]
    cn = np.zeros(sk.shape, np.int16)
    for k in range(8):
        cn += (ring[k] == 0) & (ring[(k + 1) % 8] == 1)
    core = (sk == 1) & (cn >= 3)
    # a junction is its core pixel with its 8-neighbours, so that the branches leaving it are separated
    node_px = (sk == 1) & (ndi.binary_dilation(core, structure=np.ones((3, 3), bool)) | (cnt <= 1))
    nlab, nn = ndi.label(node_px, structure=np.ones((3, 3), int))
    g = Graph()

    def to_full(rc):
        rc = np.asarray(rc, float)
        return np.stack([(rc[:, 1] + 0.5) * scale - 0.5 + offset[0], (rc[:, 0] + 0.5) * scale - 0.5 + offset[1]], 1)

    cl_node = {}
    if nn:
        idx = ndi.find_objects(nlab)
        for k in range(1, nn + 1):
            sl = idx[k - 1]
            rr, cc = np.nonzero(nlab[sl] == k)
            rr = rr + sl[0].start
            cc = cc + sl[1].start
            p = to_full(np.stack([rr, cc], 1)).mean(0)
            cl_node[k] = g.add_node(p, kind='junction', npx=len(rr))
    chain = (sk == 1) & ~node_px
    clab, cn = ndi.label(chain, structure=np.ones((3, 3), int))
    H, W = sk.shape
    if cn:
        idx = ndi.find_objects(clab)
        for k in range(1, cn + 1):
            sl = idx[k - 1]
            rr, cc = np.nonzero(clab[sl] == k)
            rr = rr + sl[0].start
            cc = cc + sl[1].start
            pix = set(zip(rr.tolist(), cc.tolist()))
            # endpoints of the chain: pixels with <= 1 chain neighbour
            def nbrs(p):
                return [(p[0] + dr, p[1] + dc) for dr, dc in _NB if (p[0] + dr, p[1] + dc) in pix]
            ends = [p for p in pix if len(nbrs(p)) <= 1]
            if not ends:
                start = min(pix)
            else:
                start = min(ends)
            order = [start]
            seen = {start}
            cur = start
            while True:
                nb = [q for q in nbrs(cur) if q not in seen]
                if not nb:
                    break
                # prefer 4-neighbours
                nb.sort(key=lambda q: (abs(q[0] - cur[0]) + abs(q[1] - cur[1]), q))
                cur = nb[0]
                seen.add(cur)
                order.append(cur)
            # pixels the walk passed by (staircase corners next to the path) are redundant and dropped

            def touching_clusters(p):
                out = []
                for dr, dc in _NB:
                    r2, c2 = p[0] + dr, p[1] + dc
                    if 0 <= r2 < H and 0 <= c2 < W and nlab[r2, c2] > 0:
                        lab_ = nlab[r2, c2]
                        if lab_ not in out:
                            out.append(lab_)
                return out
            sa, sb = touching_clusters(order[0]), touching_clusters(order[-1])
            ca = sa[0] if sa else None
            cb = sb[0] if sb else None
            if ca is not None and ca == cb:
                # a chain that touches two clusters (a one-pixel chain between two junctions, whose two ends are
                # the same pixel) joins them, never a self-loop on one of them (1.5.1)
                alt_b = [c for c in sb if c != ca]
                alt_a = [c for c in sa if c != cb]
                if alt_b:
                    cb = alt_b[0]
                elif alt_a:
                    ca = alt_a[0]
            ptsf = to_full(np.array(order))
            if ca is None and cb is None and len(order) > 2 and abs(order[0][0] - order[-1][0]) <= 1 and \
                    abs(order[0][1] - order[-1][1]) <= 1:
                # an isolated loop
                na = g.add_node(ptsf[0], kind='junction')
                g.add_edge(na, na, np.vstack([ptsf, ptsf[:1]]), 'walkway')
                continue
            na = cl_node[ca] if ca is not None else g.add_node(ptsf[0], kind='dead_end')
            nb_ = cl_node[cb] if cb is not None else g.add_node(ptsf[-1], kind='dead_end')
            pts = np.vstack([g.nodes[na]['p'], ptsf, g.nodes[nb_]['p']])
            g.add_edge(na, nb_, pts, 'walkway')
    # node clusters adjacent to each other only (no chain between) are already one cluster (8-connected)
    return g


def _loop_area(pts):
    p = np.asarray(pts, float)
    x, y = p[:, 0], p[:, 1]
    return 0.5 * abs(float(np.dot(x[:-1], y[1:]) - np.dot(x[1:], y[:-1])))


def remove_degenerate(g, min_area_px):
    """Drop self-loops and pairs of parallel edges that enclose less than min_area_px (doubled spurs, loops
    around specks); of a parallel pair the shorter edge stays."""
    changed = False
    for e in [e for e, d in g.edges.items() if d['a'] == d['b']]:
        if _loop_area(g.edges[e]['pts']) < min_area_px:
            del g.edges[e]
            changed = True
    by_pair = {}
    for e, d in g.edges.items():
        if d['a'] != d['b']:
            by_pair.setdefault(tuple(sorted((d['a'], d['b']))), []).append(e)
    for pair, es in by_pair.items():
        if len(es) < 2:
            continue
        es = sorted(es, key=lambda e: polyline_length(g.edges[e]['pts']))
        keep = es[0]
        for e in es[1:]:
            pk = g.pts_from(keep, pair[0])
            pe = g.pts_from(e, pair[0])
            ring = np.vstack([pk, pe[::-1]])
            if _loop_area(ring) < min_area_px:
                del g.edges[e]
                changed = True
    return changed


def prune_spurs(g, min_len_px, protect=lambda n: False, rounds=6, min_area_px=0.0):
    for _ in range(rounds):
        A = g.adj()
        removed = False
        for e in list(g.edges):
            if e not in g.edges:
                continue
            d = g.edges[e]
            a, b = d['a'], d['b']
            if a == b:
                if polyline_length(d['pts']) < min_len_px:
                    g.remove_edge(e)
                    removed = True
                continue
            da, db = len(A[a]), len(A[b])
            L = polyline_length(d['pts'])
            if L >= min_len_px:
                continue
            if da == 1 and db == 1:
                if protect(a) or protect(b):
                    continue
                g.remove_edge(e)
                removed = True
                continue
            for end, other_deg in ((a, db), (b, da)):
                if len(A[end]) == 1 and other_deg >= 2 and not protect(end):
                    g.remove_edge(e)
                    removed = True
                    break
        for n in [n for n in g.nodes if not any(d['a'] == n or d['b'] == n for d in g.edges.values())]:
            if not protect(n):
                del g.nodes[n]
        g.merge_degree2(keep=protect)
        if remove_degenerate(g, min_area_px):
            removed = True
        g.merge_degree2(keep=protect)
        if not removed:
            break


def contract_short(g, max_len_px, protect=lambda n: False):
    """Contract edges between two junctions shorter than max_len_px (merging junction pixel clusters)."""
    changed = True
    while changed:
        changed = False
        for e in sorted(g.edges, key=lambda e: polyline_length(g.edges[e]['pts'])):
            d = g.edges[e]
            if d['a'] == d['b'] or polyline_length(d['pts']) >= max_len_px:
                continue
            a, b = d['a'], d['b']
            if protect(a) and protect(b):
                continue
            keep, drop = (a, b) if (protect(a) or not protect(b)) else (b, a)
            del g.edges[e]
            for e2, d2 in g.edges.items():
                if d2['a'] == drop:
                    d2['a'] = keep
                    d2['pts'][0] = g.nodes[keep]['p']
                if d2['b'] == drop:
                    d2['b'] = keep
                    d2['pts'][-1] = g.nodes[keep]['p']
            del g.nodes[drop]
            changed = True
            break


def heal_dead_ends(g, tol_px, protect=lambda n: False):
    """Join a dead end that lies within tol_px of another edge to that edge (tracing gaps at junctions)."""
    from shapely.geometry import LineString, Point
    changed = True
    while changed:
        changed = False
        A = g.adj()
        for n in sorted(g.nodes):
            if n not in g.nodes or len(A.get(n, [])) != 1 or protect(n):
                continue
            own = A[n][0]
            p = g.nodes[n]['p']
            best = None
            for e, d in g.edges.items():
                if e == own:
                    continue
                ls = LineString(d['pts'])
                dist = ls.distance(Point(p))
                if dist <= tol_px and (best is None or dist < best[0]):
                    best = (dist, e)
            if best is None:
                continue
            ls = LineString(g.edges[best[1]]['pts'])
            q = np.array(ls.interpolate(ls.project(Point(p))).coords[0])
            m = g.split_edge(best[1], q, kind='junction', snap_px=tol_px)
            if m == n:
                continue
            # move the dead end onto m
            d = g.edges[own]
            if d['a'] == n:
                d['a'] = m
                d['pts'][0] = g.nodes[m]['p']
            else:
                d['b'] = m
                d['pts'][-1] = g.nodes[m]['p']
            del g.nodes[n]
            changed = True
            break


def simplify_edges(g, tol_px):
    for e, d in g.edges.items():
        d['pts'] = douglas_peucker(d['pts'], tol_px)
