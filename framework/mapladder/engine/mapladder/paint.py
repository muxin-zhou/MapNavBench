"""Road paint: zebra crossings (G.3) and painted car-park bays (B.2)."""
import math

import cv2
import numpy as np
import shapely.geometry
from scipy import ndimage as ndi
from .params import um


def paint_strokes(mask, mpp):
    """Connected road-line components with their minimum-area rectangles (metres, pixel centres)."""
    lab, n = ndi.label(mask, structure=np.ones((3, 3), int))
    out = []
    for i, sl in enumerate(ndi.find_objects(lab)):
        if sl is None:
            continue
        m = lab[sl] == i + 1
        ys, xs = np.nonzero(m)
        if len(xs) < 3:
            continue
        pts = np.stack([xs + sl[1].start, ys + sl[0].start], 1).astype(np.float32)
        (cx, cy), (w, h), ang = cv2.minAreaRect(pts)
        a = math.radians(ang)
        d1 = np.array([math.cos(a), math.sin(a)])      # direction of side w
        d2 = np.array([-math.sin(a), math.cos(a)])     # direction of side h
        if w >= h:
            axis, L, W = d1, w, h
        else:
            axis, L, W = d2, h, w
        if axis[0] < 0 or (abs(axis[0]) < 1e-9 and axis[1] < 0):
            axis = -axis
        out.append({'id': i + 1, 'c': np.array([cx, cy]), 'axis': axis, 'normal': np.array([-axis[1], axis[0]]),
                    'L_m': (L + 1) * mpp, 'W_m': (W + 1) * mpp, 'npx': int(len(xs))})
    return out, lab


def _parallel(a, b, tol_deg):
    c = abs(float(np.dot(a, b)))
    return math.degrees(math.acos(min(1.0, c))) <= tol_deg


def _chains(items, mpp, tol_deg, gap_lo, gap_hi, overlap_share, min_count):
    """Chains of parallel strokes side by side (consecutive along the common normal)."""
    n = len(items)
    adj = [[] for _ in range(n)]
    for i in range(n):
        for j in range(i + 1, n):
            a, b = items[i], items[j]
            if not _parallel(a['axis'], b['axis'], tol_deg):
                continue
            ax = a['axis'] + (b['axis'] if np.dot(a['axis'], b['axis']) > 0 else -b['axis'])
            ax = ax / np.linalg.norm(ax)
            nr = np.array([-ax[1], ax[0]])
            d = (b['c'] - a['c']) * mpp
            gap = abs(float(np.dot(d, nr)))
            if not (gap_lo <= gap <= gap_hi):
                continue
            pa = float(np.dot(a['c'] * mpp, ax))
            pb = float(np.dot(b['c'] * mpp, ax))
            lo = max(pa - a['L_m'] / 2, pb - b['L_m'] / 2)
            hi = min(pa + a['L_m'] / 2, pb + b['L_m'] / 2)
            if hi - lo < overlap_share * min(a['L_m'], b['L_m']):
                continue
            adj[i].append(j)
            adj[j].append(i)
    seen = [False] * n
    groups = []
    for i in range(n):
        if seen[i] or not adj[i]:
            continue
        stack, comp = [i], []
        seen[i] = True
        while stack:
            k = stack.pop()
            comp.append(k)
            for j in adj[k]:
                if not seen[j]:
                    seen[j] = True
                    stack.append(j)
        if len(comp) >= min_count:
            groups.append(sorted(comp))
    return groups


def zebras(inp, surf, P):
    mpp = inp.mpp
    strokes, _ = paint_strokes(surf.road_line_raw, mpp)
    (w0, w1), (l0, l1), (g0, g1) = P['zebra_stripe_width_m'], P['zebra_stripe_length_m'], P['zebra_spacing_m']
    stripes = [s for s in strokes if w0 <= s['W_m'] <= w1 and l0 <= s['L_m'] <= l1]
    groups = _chains(stripes, mpp, P['paint_parallel_deg'], g0, g1, P['paint_overlap'], P['zebra_stripes_min'])
    W = surf.walkable
    N = W.shape[0]
    out = []
    dropped = []
    for g in groups:
        ss = [stripes[k] for k in g]
        ax = np.mean([s['axis'] if np.dot(s['axis'], ss[0]['axis']) > 0 else -s['axis'] for s in ss], 0)
        ax /= np.linalg.norm(ax)
        nr = np.array([-ax[1], ax[0]])
        cs = np.array([s['c'] for s in ss])
        mid_long = float(np.mean(cs @ ax))
        tn = cs @ nr
        t0, t1 = float(tn.min()), float(tn.max())
        base = ax * mid_long
        ext = P['zebra_end_reach_m'][0] / mpp
        more = P['zebra_end_reach_m'][1] / mpp
        ends = []
        reached = []
        for t_end, sgn in ((t0, -1), (t1, 1)):
            t = t_end + sgn * ext
            hit = None
            for k in range(0, int(more) + 2):
                tt = t + sgn * k
                p = base + nr * tt
                u, v = int(round(p[0])), int(round(p[1]))
                if 0 <= u < N and 0 <= v < N and W[v, u]:
                    hit = tt
                    break
            if hit is not None:
                ends.append(base + nr * hit)
                reached.append(True)
            else:
                ends.append(base + nr * t)
                reached.append(False)
        rec = {'stripes': len(ss), 'stripe_ids': [s['id'] for s in ss], 'a_px': ends[0].tolist(),
               'b_px': ends[1].tolist(), 'reached': reached, 'source': 'zebra',
               'length_m': float(np.linalg.norm(ends[1] - ends[0]) * mpp)}
        rec['dir'] = nr.tolist()
        if any(reached):
            out.append(rec)
        else:
            dropped.append(rec)
    out, joined = join_over_refuges(out, mpp, P)
    return out, dropped, {'stripes': len(stripes), 'zebra_groups': len(groups), 'joined_over_refuge': joined}


def join_over_refuges(crossings, mpp, P):
    """Two half-crossings that each reach the walkable surface at one end only, lie on one line (parallel within 10
    deg, offset under 1.5 m) and whose dead ends face each other across a refuge narrower than median_max_u are ONE
    crossing (engine rule: a zebra interrupted by a pedestrian refuge on a divided road)."""
    half = [k for k, c in enumerate(crossings) if sum(c['reached']) == 1]
    used = set()
    out = []
    joined = 0
    pairs = []
    for i in half:
        for j in half:
            if j <= i:
                continue
            a, b = crossings[i], crossings[j]
            da = np.array(a['dir'])
            db = np.array(b['dir'])
            if abs(float(np.dot(da, db))) < math.cos(math.radians(10.0)):
                continue
            ea = np.array(a['a_px'] if not a['reached'][0] else a['b_px'])
            eb = np.array(b['a_px'] if not b['reached'][0] else b['b_px'])
            gap = float(np.hypot(*(eb - ea))) * mpp
            off = abs(float(np.dot(eb - ea, np.array([-da[1], da[0]])))) * mpp
            if gap <= um(P, 'median_max_u') and off <= um(P, 'crossing_pair_offset_u'):
                pairs.append((gap, i, j))
    for gap, i, j in sorted(pairs):
        if i in used or j in used:
            continue
        used |= {i, j}
        a, b = crossings[i], crossings[j]
        pa = np.array(a['b_px'] if not a['reached'][0] else a['a_px'])
        pb = np.array(b['b_px'] if not b['reached'][0] else b['a_px'])
        out.append({'stripes': a['stripes'] + b['stripes'], 'stripe_ids': a['stripe_ids'] + b['stripe_ids'],
                    'a_px': pa.tolist(), 'b_px': pb.tolist(), 'reached': [True, True], 'source': 'zebra',
                    'joined_over_refuge_m': round(gap, 2), 'dir': a['dir'],
                    'length_m': float(np.hypot(*(pb - pa)) * mpp)})
        joined += 1
    out += [c for k, c in enumerate(crossings) if k not in used]
    return out, joined


def bay_fields(inp, surf, P):
    """Painted bays: road-line strokes 3.5-7.5 m long, side by side in rows of at least 4; rows within 30 m form one
    car park; at least 6 bays (bays counted as the gaps between consecutive strokes of a row)."""
    mpp = inp.mpp
    C = P
    strokes, lab = paint_strokes(surf.road_line_raw, mpp)
    lo, hi = C['bay_len_m']
    bays = [s for s in strokes if lo <= s['L_m'] <= hi and s['W_m'] < C['bay_line_width_max_m']]
    g0, g1 = C['bay_spacing_m']
    rows = _chains(bays, mpp, C['paint_parallel_deg'], g0, g1, C['paint_overlap'], C['bay_row_min'])
    from shapely.geometry import MultiPoint
    from shapely.ops import unary_union
    row_polys = []
    for r in rows:
        pts = []
        for k in r:
            s = bays[k]
            for sgn in (-1, 1):
                pts.append(s['c'] + sgn * s['axis'] * (s['L_m'] / mpp) / 2)
        hull = MultiPoint([tuple(p) for p in pts]).convex_hull
        row_polys.append({'strokes': [bays[k]['id'] for k in r], 'bays': len(r) - 1, 'poly_px': hull})
    # rows within 30 m form one car park (single linkage)
    n = len(row_polys)
    parent = list(range(n))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i
    for i in range(n):
        for j in range(i + 1, n):
            if row_polys[i]['poly_px'].distance(row_polys[j]['poly_px']) <= um(C, 'bay_rows_join_u') / mpp:
                parent[find(i)] = find(j)
    fields = {}
    for i in range(n):
        fields.setdefault(find(i), []).append(i)
    out = []
    for k, idx in sorted(fields.items()):
        nb = sum(row_polys[i]['bays'] for i in idx)
        if nb < C['bays_min']:
            continue
        poly = unary_union([row_polys[i]['poly_px'] for i in idx])
        out.append({'rows': len(idx), 'bays': nb, 'poly_px': poly,
                    'strokes': sum((row_polys[i]['strokes'] for i in idx), [])})
    return out, {'bay_strokes': len(bays), 'rows': len(rows)}


def inferred_crossings(inp, surf, rstar, P, given=()):
    """B.1 crossings without paint: at every R* junction, on each approach, where walkable surface lies on both sides of
    the carriageway within crossing_gap_max_u of the junction, one crossing perpendicular to the road at the point
    nearest the junction (recorded as `inferred`). 1.6.2: crossings never cross each other or another road: the point
    taken is the nearest one whose crossing intersects no crossing already there (the given ones of `given`, the zebras
    and crossings.json, then the inferred ones in the order found) and crosses no R* edge but its own approach and the
    edges running beside it (another carriageway of the same road, within crossing_road_parallel_deg); a crossing cast
    from inside the junction across another approach is no crossing of its own approach."""
    from shapely.geometry import LineString
    mpp = inp.mpp
    N = inp.N
    road = surf.road
    W = surf.walkable
    A = rstar.adj()
    out = []
    step = um(P, 'crossing_infer_step_u') / mpp
    taken = [LineString([tuple(z['a_px']), tuple(z['b_px'])]) for z in given]
    rlines = {e: LineString(np.asarray(d['pts'], float)) for e, d in rstar.edges.items() if len(d['pts']) >= 2}
    par = math.cos(math.radians(P['crossing_road_parallel_deg']))
    dedupe = um(P, 'crossing_dedupe_u') / mpp

    def other_road(seg, e, tg):
        """The segment crosses an R* edge other than its approach e that does not run beside e (within
        crossing_road_parallel_deg of the approach's direction tg where it is crossed)."""
        for f, lf in rlines.items():
            if f == e or not seg.intersects(lf):
                continue
            x = seg.intersection(lf)
            q = np.asarray((x.geoms[0] if hasattr(x, 'geoms') else x).coords[0], float) if not x.is_empty else None
            if q is None:
                continue
            d = lf.project(shapely.geometry.Point(*q))
            a_ = np.asarray(lf.interpolate(max(0.0, d - 1.0)).coords[0], float)
            b_ = np.asarray(lf.interpolate(min(lf.length, d + 1.0)).coords[0], float)
            v = b_ - a_
            nv = float(np.hypot(*v))
            if nv < 1e-9 or abs(float(np.dot(v / nv, tg))) < par:
                return True
        return False
    reach_walk = um(P, 'crossing_reach_walk_u') / mpp    # walkable surface found this far beyond the carriageway edge
    max_cross = um(P, 'crossing_max_u') / mpp            # a crossing longer than this is not a crossing of one road

    def inside(p):
        u, v = int(round(p[0])), int(round(p[1]))
        return 0 <= u < N and 0 <= v < N

    def cast(p, d):
        """From p (on the road) along d: the first non-road point, then the first walkable point within reach."""
        t = 0.0
        while t < max_cross:
            q = p + d * t
            if not inside(q):
                return None
            if not road[int(round(q[1])), int(round(q[0]))]:
                break
            t += 1.0
        else:
            return None
        edge_t = t
        while t < edge_t + reach_walk:
            q = p + d * t
            if not inside(q):
                return None
            if W[int(round(q[1])), int(round(q[0]))]:
                return q, t
            t += 1.0
        return None
    for j in sorted(rstar.nodes):
        if len(A[j]) < 3:
            continue
        for e in sorted(A[j]):
            pts = rstar.pts_from(e, j)
            seg = np.hypot(*(pts[1:] - pts[:-1]).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            found = None
            moved = []
            t = step
            while t <= min(cum[-1], um(P, 'crossing_gap_max_u') / mpp):
                c = np.array([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])
                c2 = np.array([np.interp(min(cum[-1], t + 1.0), cum, pts[:, 0]),
                               np.interp(min(cum[-1], t + 1.0), cum, pts[:, 1])])
                c1 = np.array([np.interp(max(0.0, t - 1.0), cum, pts[:, 0]),
                               np.interp(max(0.0, t - 1.0), cum, pts[:, 1])])
                tg = c2 - c1
                L = float(np.hypot(*tg))
                if L > 1e-9:
                    tg /= L
                    nrm = np.array([-tg[1], tg[0]])
                    a = cast(c, nrm)
                    b = cast(c, -nrm)
                    if a is not None and b is not None and (a[1] + b[1]) <= max_cross:
                        mid = (a[0] + b[0]) / 2.0
                        if any(float(np.hypot(*(mid - (np.array(k['a_px']) + np.array(k['b_px'])) / 2))) <= dedupe
                               for k in out):
                            # one crossing per place: a near-duplicate of one already found (two approaches of one
                            # road seen from both of its junctions) is that crossing
                            break
                        sg = LineString([tuple(b[0]), tuple(a[0])])
                        why = 'crosses a crossing' if any(sg.intersects(k) for k in taken) else \
                            'crosses another road' if other_road(sg, e, tg) else None
                        if why is None:
                            found = (b[0], a[0], t)
                            break
                        if not moved or moved[-1][1] != why:
                            moved.append((round(float(t * mpp), 2), why))
                t += step
            if found is None:
                continue
            pa, pb, tt = found
            c_ = {'a_px': pa.tolist(), 'b_px': pb.tolist(), 'reached': [True, True], 'source': 'inferred',
                  'stripes': 0, 'rstar_junction': int(j), 'rstar_edge': int(e),
                  'from_junction_m': float(tt * mpp), 'length_m': float(np.hypot(*(pb - pa)) * mpp)}
            if moved:
                c_['moved_from'] = [{'from_junction_m': m_[0], 'why': m_[1]} for m_ in moved]
            out.append(c_)
            taken.append(LineString([tuple(pa), tuple(pb)]))
    return out


def painted_replace(inferred, given, rstar, mpp, P):
    """B.1 (1.6.1): a given crossing (a zebra of G.3 or an entry of crossings.json) within crossing_gap_max_u of an
    inferred crossing of the same approach replaces it: the zebra crosses that approach (its R* edge from the
    junction) and its middle lies within crossing_gap_max_u of the inferred one's middle. Returns (the inferred
    crossings kept, the replaced ones recorded as `painted` with the crossing that replaces them)."""
    from shapely.geometry import LineString
    gap = um(P, 'crossing_gap_max_u') / mpp
    kept, painted = [], []
    for c in inferred:
        e = c.get('rstar_edge')
        if e is None or e not in rstar.edges:
            kept.append(c)
            continue
        road = LineString(np.asarray(rstar.edges[e]['pts'], float))
        mc = (np.array(c['a_px']) + np.array(c['b_px'])) / 2.0
        best = None
        for k, z in enumerate(given):
            seg = LineString([tuple(z['a_px']), tuple(z['b_px'])])
            if seg.length <= 0 or not seg.intersects(road):
                continue
            mz = (np.array(z['a_px']) + np.array(z['b_px'])) / 2.0
            dd = float(np.hypot(*(mz - mc)))
            if dd <= gap and (best is None or dd < best[0]):
                best = (dd, k)
        if best is None:
            kept.append(c)
        else:
            z = given[best[1]]
            painted.append(dict(c, source='painted', by=z.get('source', 'zebra'), by_index=int(best[1]),
                                by_a_px=list(z['a_px']), by_b_px=list(z['b_px']),
                                offset_m=float(best[0] * mpp)))
    return kept, painted
