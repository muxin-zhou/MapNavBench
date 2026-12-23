"""The road skeleton R* (B.1), the roundabout hub test (B.6) and the roads leaving the frame (B.5)."""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import Polygon

from . import graph as G
from .surface import label8, edt
from .landmarks import largest_polygon
from .util import cells, polyline_length
from .params import um


def road_skeleton(inp, surf, P):
    """R*: the skeleton of the cleaned road class, pruned and simplified like the ways (cells of rstar_cell_m)."""
    mpp = inp.mpp
    N = inp.N
    f = cells(um(P, 'rstar_cell_u'), mpp)
    small = cv2.resize(surf.road.astype(np.uint8), (N // f, N // f), interpolation=cv2.INTER_AREA) >= 0.5
    # fill tiny holes (paint specks) so that the skeleton follows the carriageway
    lab, n = label8(~small)
    if n:
        sizes = ndi.sum(np.ones_like(lab), lab, index=np.arange(1, n + 1))
        border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())
        fill = np.zeros(n + 1, bool)
        fill[1:] = sizes * (f * mpp) ** 2 < um(P, 'rstar_hole_u2')
        for b in border:
            fill[b] = False
        small = small | fill[lab]
    pad = 30
    sk = G.zhang_suen(np.pad(small, pad, mode='edge'))[pad:-pad, pad:-pad]
    g = G.skeleton_graph(sk, scale=f)

    def at_frame(n):
        p = g.nodes[n]['p']
        return min(p[0] + 0.5, p[1] + 0.5, N - 0.5 - p[0], N - 0.5 - p[1]) <= 1.5 * f
    G.contract_short(g, um(P, 'skeleton_contract_u') / mpp, protect=at_frame)
    G.simplify_edges(g, um(P, 'simplify_u') / mpp)
    G.heal_dead_ends(g, 2.0 * f, protect=at_frame)
    G.prune_spurs(g, um(P, 'spur_prune_u') / mpp, protect=at_frame, min_area_px=um(P, 'rstar_hole_u2') / mpp ** 2)
    # a road skeleton spur shorter than half the local road width is a corner artefact: prune those too
    dt = edt(surf.road)
    for _ in range(4):
        A = g.adj()
        rm = []
        for e, d in g.edges.items():
            for end in (d['a'], d['b']):
                if len(A[end]) == 1 and not at_frame(end) and d['a'] != d['b']:
                    other = d['b'] if end == d['a'] else d['a']
                    if len(A[other]) >= 3:
                        q = g.nodes[other]['p']
                        w = dt[int(np.clip(round(q[1]), 0, N - 1)), int(np.clip(round(q[0]), 0, N - 1))]
                        if polyline_length(d['pts']) < 1.5 * w:
                            rm.append(e)
                            break
        if not rm:
            break
        for e in set(rm):
            if e in g.edges:
                g.remove_edge(e)
        for n in [n for n in g.nodes if not any(d['a'] == n or d['b'] == n for d in g.edges.values())]:
            del g.nodes[n]
        g.merge_degree2(keep=at_frame)
    G.simplify_edges(g, um(P, 'simplify_u') / mpp)
    A = g.adj()
    for n, nd in g.nodes.items():
        if at_frame(n):
            nd['kind'] = 'boundary_exit'
            p = nd['p']
            d = {'W': p[0] + 0.5, 'N': p[1] + 0.5, 'E': N - 0.5 - p[0], 'S': N - 0.5 - p[1]}
            nd['side'] = min(sorted(d), key=lambda k: d[k])
            q = p.copy()
            if nd['side'] == 'W':
                q[0] = -0.5
            elif nd['side'] == 'E':
                q[0] = N - 0.5
            elif nd['side'] == 'N':
                q[1] = -0.5
            else:
                q[1] = N - 0.5
            nd['p'] = q
            for e in A[n]:
                ed = g.edges[e]
                if ed['a'] == n:
                    ed['pts'][0] = q
                if ed['b'] == n:
                    ed['pts'][-1] = q
        elif len(A[n]) == 1:
            nd['kind'] = 'dead_end'
        else:
            nd['kind'] = 'junction'
    for e, d in g.edges.items():
        d['kind'] = 'road'
    return g


# ---------------------------------------------------------------------------------------------------------------------
# the frame perimeter (clockwise from the top-left corner, in px) and the frame ends of R* (B.5)

def frame_side(p, N):
    """The frame side nearest to a point."""
    d = {'W': p[0] + 0.5, 'N': p[1] + 0.5, 'E': N - 0.5 - p[0], 'S': N - 0.5 - p[1]}
    return min(sorted(d), key=lambda k: d[k])


def perimeter_pos(p, N):
    """Position of a point along the frame perimeter (clockwise from the top-left corner), in px."""
    side = frame_side(p, N)
    if side == 'N':
        return float(p[0] + 0.5)
    if side == 'E':
        return N + float(p[1] + 0.5)
    if side == 'S':
        return 2 * N + float(N - 0.5 - p[0])
    return 3 * N + float(N - 0.5 - p[1])


def perimeter_runs(mask):
    """Runs of a mask along the frame perimeter, as [start, end] perimeter positions (a run over the top-left corner
    starts below 0)."""
    N = mask.shape[0]
    seq = np.concatenate([mask[0, :], mask[:, N - 1], mask[N - 1, ::-1], mask[::-1, 0]])
    runs = []
    i = 0
    L = len(seq)
    while i < L:
        if not seq[i]:
            i += 1
            continue
        j = i
        while j + 1 < L and seq[j + 1]:
            j += 1
        runs.append([float(i), float(j + 1)])
        i = j + 1
    if len(runs) >= 2 and runs[0][0] == 0 and runs[-1][1] == L:
        runs[0][0] = runs[-1][0] - L
        runs.pop()
    return runs


def in_run(t, run, N, tol):
    """Is perimeter position t within tol px of a run (the perimeter wraps at 4N)?"""
    return any(run[0] - tol <= x <= run[1] + tol for x in (t, t - 4 * N, t + 4 * N))


def frame_point(t, N):
    """The point of the frame line at perimeter position t, and its side."""
    t = t % (4 * N)
    if t < N:
        return np.array([t - 0.5, -0.5]), 'N'
    if t < 2 * N:
        return np.array([N - 0.5, t - N - 0.5]), 'E'
    if t < 3 * N:
        return np.array([3 * N - 0.5 - t, N - 0.5]), 'S'
    return np.array([-0.5, 4 * N - 0.5 - t]), 'W'


def _nearest_on(R, m):
    """The nearest point of R*'s polylines to m: (distance px, edge, point), ties by edge id."""
    best = None
    for e in sorted(R.edges):
        pts = np.asarray(R.edges[e]['pts'], float)
        for i in range(len(pts) - 1):
            a, b = pts[i], pts[i + 1]
            ab = b - a
            L2 = float(ab @ ab)
            s = 0.0 if L2 == 0 else float(np.clip((m - a) @ ab / L2, 0.0, 1.0))
            c = a + s * ab
            d = float(np.hypot(*(m - c)))
            if best is None or d < best[0] - 1e-9:
                best = (d, e, c)
    return best


def _on_mask_share(mask, a, b):
    """Share of the 1-px samples of the segment a-b that lie on the mask."""
    N = mask.shape[0]
    n = max(2, int(np.ceil(np.hypot(*(b - a)))) + 1)
    uv = a[None, :] + np.linspace(0.0, 1.0, n)[:, None] * (b - a)[None, :]
    u = np.clip(np.round(uv[:, 0]).astype(int), 0, N - 1)
    v = np.clip(np.round(uv[:, 1]).astype(int), 0, N - 1)
    return float(mask[v, u].mean())


def complete_frame_ends(R, road, mpp, P):
    """B.5 (an engine rule): every run of road surface along the frame at least road_exit_min_u wide holds an end of
    R*. The skeleton of a short, wide arm (a stub of carriageway between a junction and the frame, shorter than it is
    wide) can lose its frame end when the corner spurs are pruned; a run without an end then gets one at its middle,
    joined straight to the nearest point of R* when at least road_end_on_road_min of that segment lies on road surface,
    so that its road is found by B.5 like any other. Returns one record per such run (added or left, with the
    reason)."""
    N = road.shape[0]
    tol = um(P, 'frame_end_tolerance_u') / mpp
    ends_t = [perimeter_pos(nd['p'], N) for _, nd in sorted(R.nodes.items()) if nd['kind'] == 'boundary_exit']
    out = []
    for r0, r1 in perimeter_runs(road):
        width = (r1 - r0) * mpp
        if width < um(P, 'road_exit_min_u') or any(in_run(t, (r0, r1), N, tol) for t in ends_t):
            continue
        m, side = frame_point(0.5 * (r0 + r1), N)
        rec = {'side': side, 'run_px': [round(r0, 1), round(r1, 1)], 'width_m': round(width, 2),
               'end_px': [round(float(m[0]), 2), round(float(m[1]), 2)]}
        near = _nearest_on(R, m)
        if near is None:
            out.append(dict(rec, added=False, why='R* is empty'))
            continue
        d, e, q = near
        share = _on_mask_share(road, m, q)
        rec.update(join_m=round(d * mpp, 2), on_road=round(share, 3))
        if share < P['road_end_on_road_min']:
            out.append(dict(rec, added=False, why='the straight join to R* lies %.0f %% on road surface (< %.0f %%)'
                            % (100 * share, 100 * P['road_end_on_road_min'])))
            continue
        ekind = R.edges[e]['kind']
        j = R.split_edge(e, q, kind='junction')
        if R.nodes[j]['kind'] == 'dead_end':
            R.nodes[j]['kind'] = 'junction'
        b = R.add_node(m, kind='boundary_exit', side=side)
        R.add_edge(b, j, np.array([m, R.nodes[j]['p']], float), kind=ekind)
        out.append(dict(rec, added=True, why='the run held no end of R*'))
    return out


def find_hub(inp, surf, P, rstar, car_park_polys_px=()):
    """B.6: roundabout islands = holes of the cleaned road class passing SIZE, ROUND, ENCLOSED and ARMS."""
    H = P
    mpp = inp.mpp
    N = inp.N
    road = surf.road
    lab, n = label8(~road)
    border = set(np.unique(np.concatenate([lab[0], lab[-1], lab[:, 0], lab[:, -1]])).tolist())
    tested = []
    passing = []
    objs = ndi.find_objects(lab)
    for i in range(1, n + 1):
        if i in border:
            continue
        sl = objs[i - 1]
        comp = lab[sl] == i
        area = float(comp.sum() * mpp * mpp)
        if area < um(H, 'rstar_hole_u2'):     # a hole R* fills (a paint speck), never an island
            continue
        rec = {'label': i, 'area_m2': round(area, 2)}
        ys, xs = np.nonzero(comp)
        ys = ys + sl[0].start
        xs = xs + sl[1].start
        cen = np.array([xs.mean(), ys.mean()])
        rec['centre_px'] = cen.round(2).tolist()
        # outline simplified to 0.25 m
        m8 = np.zeros((sl[0].stop - sl[0].start + 2, sl[1].stop - sl[1].start + 2), np.uint8)
        m8[1:-1, 1:-1] = comp
        cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        c = max(cs, key=cv2.contourArea)[:, 0, :].astype(float)
        c[:, 0] += sl[1].start - 1
        c[:, 1] += sl[0].start - 1
        poly = largest_polygon(Polygon(c).buffer(0))
        if poly is None:
            continue
        simp = largest_polygon(poly.simplify(um(H, 'round_simplify_u') / mpp)) or poly
        per = simp.length * mpp
        circ = 4 * math.pi * area / per ** 2 if per > 0 else 0
        rect = cv2.minAreaRect(c.astype(np.float32))
        w, h = rect[1]
        aspect = max(w, h) / max(1e-9, min(w, h))
        rec['circularity'] = round(circ, 4)
        rec['aspect'] = round(aspect, 4)
        # enclosed: carriageway on the rim
        rim = cv2.dilate(m8, np.ones((3, 3), np.uint8)) - m8
        ry, rx = np.nonzero(rim)
        ry = np.clip(ry + sl[0].start - 1, 0, N - 1)
        rx = np.clip(rx + sl[1].start - 1, 0, N - 1)
        rim_road = float(road[ry, rx].mean()) if len(ry) else 0.0
        rec['rim_carriageway'] = round(rim_road, 4)
        R = math.sqrt(area / math.pi)
        rec['R_m'] = round(R, 3)
        # arms: road runs on the circle of radius R + ring_band
        rr = (R + um(H, 'ring_band_u')) / mpp
        k = 720
        ang = np.linspace(0, 2 * math.pi, k, endpoint=False)
        cu = cen[0] + rr * np.cos(ang)
        cv = cen[1] - rr * np.sin(ang)
        inside = (cu >= 0) & (cu < N) & (cv >= 0) & (cv < N)
        on = np.zeros(k, bool)
        on[inside] = road[cv[inside].astype(int), cu[inside].astype(int)]
        runs = []
        if on.any() and not on.all():
            start = int(np.argmin(on))  # a non-road sample
            seq = np.roll(on, -start)
            angs = np.roll(ang, -start)
            i = 0
            while i < k:
                if not seq[i]:
                    i += 1
                    continue
                j = i
                while j + 1 < k and seq[j + 1]:
                    j += 1
                a0, a1 = angs[i], angs[j]
                mid = math.atan2(math.sin(a0) + math.sin(a1), math.cos(a0) + math.cos(a1))
                runs.append({'deg_from': round(math.degrees(a0), 2), 'deg_to': round(math.degrees(a1), 2),
                             'mid_deg': round(math.degrees(mid) % 360, 2), 'width_m': round((j - i + 1) * 2 * math.pi
                                                                                            * rr * mpp / k, 2)})
                i = j + 1
        rec['arms'] = len(runs)
        rec['arm_runs'] = runs
        # an island inside a car park is never the hub (B.6): no car park (B.2) within car_park_gap_m of its outline
        gap = min([poly.distance(cp) * mpp for cp in car_park_polys_px] or [float('inf')])
        rec['car_park_gap_m'] = round(gap, 2) if math.isfinite(gap) else None
        tests = {'SIZE': area >= um(H, 'hub_min_area_u2'),
                 'ROUND': circ >= H['round_min'] and aspect <= H['round_aspect_max'],
                 'ENCLOSED': rim_road >= H['rim_carriageway'], 'ARMS': len(runs) >= H['arms_min'],
                 'NOT_IN_CAR_PARK': gap > um(H, 'hub_car_park_gap_u')}
        rec['tests'] = tests
        rec['passes'] = all(tests.values())
        rec['outline_px'] = np.array(simp.exterior.coords)
        tested.append(rec)
        if rec['passes']:
            passing.append(rec)
    hub = max(passing, key=lambda r: r['area_m2']) if passing else None
    return hub, tested
