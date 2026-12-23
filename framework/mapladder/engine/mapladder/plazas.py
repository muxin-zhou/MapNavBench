"""B.1 plazas, OPEN or ENCLOSED (1.5.0): their outlines, entries and openings (Appendix A `plazas`).

A plaza (a component of the wide walkable surface, surface.finish) is ENCLOSED when barrier pixels (the roles
building, wall (walls, partitions) and fence, and the generic barrier) bound at least `enclosed_share` of its outline
and it is entered only through openings or way strips (no crossing or frame portal); otherwise it is OPEN. An
outline point is bounded when a barrier
pixel lies within `enclosed_bound_u` of it (the kerb width of B.1: the walkable edge may stand that far from the
barrier). The outline is the plaza's outer contour, simplified to `plaza_outline_simplify_u`; its entries are the G*
portals of the plaza (way strips, crossings, the frame, the fronts on its edge); its openings are the pieces of the
opening role (as painted, scale.opening_pieces) within `enclosed_bound_u` of it.
"""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import Point, Polygon

from . import roles as RL
from .params import um
from .roles import R_CODE
from .scale import OPENING_SPECK_PX

KIND_ENCLOSED = 'enclosed'
KIND_OPEN = 'open'
BOUND_ROLES = (RL.BUILDING, RL.WALL, RL.FENCE, RL.BARRIER)     # "walls, partitions, fences, buildings" (B.1)


def _disc(r):
    r = max(int(np.ceil(r)), 1)
    return cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * r + 1, 2 * r + 1))


def _opening_pieces(raw_opening, mpp):
    """The 8-connected pieces of the opening role as painted (pieces under OPENING_SPECK_PX are specks), each with its
    label, slice, centre (capture px) and width along the barrier (the longer side of its minimum-area rectangle)."""
    out = []
    if not raw_opening.any():
        return out, None
    lab, n = ndi.label(raw_opening, structure=np.ones((3, 3), int))
    sl = ndi.find_objects(lab)
    for i in range(1, n + 1):
        s = sl[i - 1]
        m = lab[s] == i
        if int(m.sum()) < OPENING_SPECK_PX:
            continue
        ys, xs = np.nonzero(m)
        c = np.stack([xs + s[1].start, ys + s[0].start], 1).astype(np.float32)
        corners = np.concatenate([c + np.array(d, np.float32) for d in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])
        (cx, cy), (a, b), ang = cv2.minAreaRect(cv2.convexHull(corners))
        t_ = math.radians(ang)
        ax = np.array([math.cos(t_), math.sin(t_)]) if a >= b else np.array([-math.sin(t_), math.cos(t_)])
        out.append({'label': i, 'slice': s, 'centre_px': np.array([cx, cy], float),
                    'width_m': float(max(a, b)) * mpp, 'depth_m': float(min(a, b)) * mpp,
                    # 1.6.0: the direction along the barrier (the opening's width), for the L1 door swing (D.2)
                    'axis': ax, 'width_px': float(max(a, b)), 'depth_px': float(min(a, b))})
    out.sort(key=lambda r: (round(float(r['centre_px'][1]), 1), round(float(r['centre_px'][0]), 1)))
    return out, lab


def dominant_directions(ring_px):
    """The two dominant directions of a room's walls (D.4, 1.5.1): the length-weighted histogram of the outline's
    edge directions (mod 180 deg, 1-deg bins, smoothed over +-3 deg); the first is its peak, the second the highest
    peak at least 60 deg from it when it holds at least a tenth of the length, else the first + 90 deg. Radians."""
    r = np.asarray(ring_px, float)
    d = np.roll(r, -1, axis=0) - r
    ln = np.hypot(d[:, 0], d[:, 1])
    ang = np.degrees(np.arctan2(d[:, 1], d[:, 0])) % 180.0
    h = np.zeros(180)
    np.add.at(h, np.floor(ang).astype(int) % 180, ln)
    hs = sum(np.roll(h, k) for k in range(-3, 4))
    a1 = int(np.argmax(hs))
    far = np.array([min(abs(b - a1), 180 - abs(b - a1)) >= 60 for b in range(180)])
    a2 = int(np.argmax(np.where(far, hs, -1.0)))
    if hs[a2] < 0.1 * max(float(ln.sum()), 1e-9):
        a2 = (a1 + 90) % 180
    return math.radians(a1 + 0.5), math.radians(a2 + 0.5)


def rectilinear_corners(contour_px, kmax, eps0):
    """The outline drawn RECTILINEAR (D.4, D.5, 1.5.1): the true outline simplified (Douglas-Peucker to eps0), every
    edge snapped to the nearer of the walls' two dominant directions and kept as a line through its middle, the
    consecutive lines of one direction merged (length-weighted), then the shortest side removed (its two neighbours,
    of one direction, merged) until at most kmax corners remain; the corners are where consecutive lines meet, so
    every corner is the angle between the two directions (at least 60 deg: never a spike). A degenerate result falls
    back to the outline's rectangle along the two directions. Returns (corners, (dir1, dir2) in radians)."""
    if len(np.asarray(contour_px).reshape(-1, 2)) < 3:
        # 1.5.2: an outline under 3 points is no polygon: returned unchanged (no corners)
        return np.asarray(contour_px, float).reshape(-1, 2), (0.0, 0.5 * math.pi)
    c = np.asarray(contour_px, np.float32).reshape(-1, 1, 2)
    ring = cv2.approxPolyDP(c, max(float(eps0), 0.5), True).reshape(-1, 2).astype(float)
    if len(ring) < 3:
        ring = np.asarray(contour_px, float).reshape(-1, 2)
    t1, t2 = dominant_directions(ring)
    dirs = [np.array([math.cos(t1), math.sin(t1)]), np.array([math.cos(t2), math.sin(t2)])]
    nrm = [np.array([-v[1], v[0]]) for v in dirs]

    def rectangle():
        pr = [ring @ nrm[0], ring @ nrm[1]]
        lines_ = [(0, pr[0].min()), (1, pr[1].max()), (0, pr[0].max()), (1, pr[1].min())]
        return corners_of([(k, o, 1.0) for k, o in lines_])

    def meet(l1, l2):
        A = np.array([nrm[l1[0]], nrm[l2[0]]])
        if abs(np.linalg.det(A)) < 1e-9:
            return None
        return np.linalg.solve(A, np.array([l1[1], l2[1]]))

    def corners_of(lines_):
        out = []
        for i in range(len(lines_)):
            q = meet(lines_[i - 1], lines_[i])
            if q is None:
                return None
            out.append(q)
        return np.array(out, float)
    lines = []
    for i in range(len(ring)):
        a, b = ring[i], ring[(i + 1) % len(ring)]
        v = b - a
        L_ = float(np.hypot(*v))
        if L_ <= 1e-9:
            continue
        cosang = [abs(float(v @ dv)) / L_ for dv in dirs]
        k = int(np.argmax(cosang))
        lines.append((k, float(nrm[k] @ (0.5 * (a + b))), L_))

    def merge_runs(ls):
        changed = True
        while changed and len(ls) > 1:
            changed = False
            for i in range(len(ls)):
                j = (i + 1) % len(ls)
                if ls[i][0] == ls[j][0] and i != j:
                    w = ls[i][2] + ls[j][2]
                    m = (ls[i][0], (ls[i][1] * ls[i][2] + ls[j][1] * ls[j][2]) / w, w)
                    ls = [m if q == i else x for q, x in enumerate(ls) if q != j]
                    changed = True
                    break
        return ls
    lines = merge_runs(lines)
    while len(lines) > max(int(kmax), 4):
        cs = corners_of(lines)
        if cs is None:
            break
        side = [float(np.hypot(*(cs[(i + 1) % len(cs)] - cs[i]))) for i in range(len(cs))]
        # side i runs from corner i (lines i-1, i) to corner i+1 (lines i, i+1): it is line i
        i = int(np.argmin(side))
        lines = merge_runs([x for q, x in enumerate(lines) if q != i])
    cs = corners_of(lines) if len(lines) >= 4 else None
    poly = Polygon(cs).buffer(0) if cs is not None else Polygon()
    true = Polygon(np.asarray(contour_px, float).reshape(-1, 2)).buffer(0)
    if cs is None or not Polygon(cs).is_valid or poly.is_empty or \
            poly.symmetric_difference(true).area > 0.5 * max(true.area, 1e-9):
        cs = rectangle()
    return np.asarray(cs, float), (t1, t2)


def classify(world):
    """Every plaza of the surface: kind, outline, barrier share, entries (G* portals) and openings on its outline.
    Returns the records (capture px geometry kept under private keys for the levels)."""
    surf, P, mpp, inp = world.surf, world.P, world.mpp, world.inp
    plab = getattr(world.net, 'plaza_lab', None)
    if plab is None or not plab.any():
        return []
    G = world.G
    tol = um(P, 'enclosed_bound_u') / mpp
    bound = np.isin(surf.role, [R_CODE[r] for r in BOUND_ROLES])
    near_bound = cv2.dilate(bound.astype(np.uint8), _disc(tol)) > 0 if bound.any() else bound
    pieces, olab = _opening_pieces(surf.raw_role == R_CODE[RL.OPENING], mpp)
    world.opening_pieces = pieces          # 1.6.0: the L1 door swings (D.2)
    # the plazas each opening piece touches (its pixels grown by the tolerance)
    touch = {}
    m_ = int(np.ceil(tol)) + 2
    N = plab.shape[0]
    for k, pc in enumerate(pieces):
        s = pc['slice']
        y0, y1 = max(s[0].start - m_, 0), min(s[0].stop + m_, N)
        x0, x1 = max(s[1].start - m_, 0), min(s[1].stop + m_, plab.shape[1])
        sub = (olab[y0:y1, x0:x1] == pc['label']).astype(np.uint8)
        grown = cv2.dilate(sub, _disc(tol)) > 0
        for L in sorted(set(np.unique(plab[y0:y1, x0:x1][grown]).tolist()) - {0}):
            touch.setdefault(int(L), []).append(k)
    portals = {}
    for n in sorted(G.nodes):
        nd = G.nodes[n]
        if nd.get('plaza'):
            portals.setdefault(int(nd['plaza']), []).append(n)
    sl = ndi.find_objects(plab)
    eps = um(P, 'plaza_outline_simplify_u') / mpp
    recs = []
    for L in range(1, len(sl) + 1):
        s = sl[L - 1]
        if s is None:
            continue
        comp = (plab[s] == L).astype(np.uint8)
        cs, _ = cv2.findContours(comp, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
        if not cs:
            continue
        c = max(cs, key=cv2.contourArea).reshape(-1, 2).astype(float) + np.array([s[1].start, s[0].start], float)
        ci = np.clip(np.round(c).astype(int), 0, N - 1)
        share = float(near_bound[ci[:, 1], ci[:, 0]].mean()) if len(ci) else 0.0
        simp = cv2.approxPolyDP(c.astype(np.float32).reshape(-1, 1, 2), max(eps, 0.5), True).reshape(-1, 2).astype(float)
        poly = Polygon(simp).buffer(0) if len(simp) >= 3 else Polygon()
        if poly.geom_type == 'MultiPolygon':
            poly = max(poly.geoms, key=lambda g: g.area)
        ents = []
        for n in portals.get(L, []):
            nd = G.nodes[n]
            pk = nd.get('portal_kind') or ('frame' if nd['kind'] == 'boundary_exit' else 'way_strip')
            ents.append({'node': n, 'via': pk, 'p': np.asarray(nd['p'], float)})
        ops = [pieces[k] for k in touch.get(L, [])]
        for en in ents:
            near = [o for o in ops if float(np.hypot(*(o['centre_px'] - en['p']))) <= 0.5 * o['width_m'] / mpp + 2 * tol]
            en['opening'] = None if not near else min(
                near, key=lambda o: float(np.hypot(*(o['centre_px'] - en['p']))))['label']
        # entered through openings or way strips (B.1: a room, a courtyard with gates): at least one, and no portal of
        # a crossing or of the frame (a carriageway or the frame edge on its outline makes it OPEN: a square, a
        # forecourt, a plaza that leaves the area); a front on its edge is a place, not an entry
        entered = (bool(ops) or any(en['via'] == 'way_strip' for en in ents)) and not any(
            en['via'] in ('crossing', 'frame') for en in ents)
        # a crumb of plaza under min_component_u2 (left where the closing meets a door) is no room: never enclosed
        big = float(comp.sum()) * mpp * mpp >= um(P, 'min_component_u2')
        kind = KIND_ENCLOSED if (share >= P['enclosed_share'] and entered and big) else KIND_OPEN
        in_gstar = bool(ents) or (not poly.is_empty and any(poly.contains(Point(*G.nodes[n]['p'])) for n in G.nodes))
        cen = np.array(poly.centroid.coords[0], float) if not poly.is_empty else c.mean(0)
        if not poly.is_empty and not poly.contains(Point(*cen)):
            cen = np.array(poly.representative_point().coords[0], float)
        recs.append({'label': L, 'id': 'pz%d' % len(recs), 'kind': kind, 'barrier_share': round(share, 4),
                     'area_m2': float(comp.sum()) * mpp * mpp, 'in_gstar': in_gstar, 'entries': ents,
                     'openings': ops, 'poly_px': poly, 'outline_px': simp, 'centre_px': cen,
                     # 1.5.2: corners only for an ENCLOSED plaza (the only one drawn as its outline, D.4, D.5)
                     'corners_px': (rectilinear_corners(c, int(P['plaza_corners_max']), eps)[0]
                                    if kind == KIND_ENCLOSED else simp),
                     'name': None, 'name_source': None, 'levels': ['L0', 'L1', 'L2']})
    return recs


def opening_pieces(world):
    """1.6.0: the pieces of the opening role as painted (classify keeps them; computed here when it found no plaza)."""
    if getattr(world, 'opening_pieces', None) is None:
        world.opening_pieces = _opening_pieces(world.surf.raw_role == R_CODE[RL.OPENING], world.mpp)[0]
    return world.opening_pieces


def floor_edges(world):
    """1.6.0 (D.2, D.3): the ways of G* inside an ENCLOSED plaza, drawn at L1 and L2 as its floor (no way line, the
    floor itself is the way): a G* edge whose length lies at least half inside one enclosed plaza (its pixels grown by
    pull_tolerance_u, the tolerance its pulled walks may leave it by). Returns {G* edge: plaza id}."""
    recs = [z for z in getattr(world, 'plaza_recs', []) if z['kind'] == KIND_ENCLOSED]
    plab = getattr(world.net, 'plaza_lab', None)
    if not recs or plab is None:
        return {}
    lab = np.zeros(plab.shape, np.uint16)
    for z in recs:
        lab[plab == z['label']] = z['label']
    r = um(world.P, 'pull_tolerance_u') / world.mpp
    if r >= 0.5:
        lab = cv2.dilate(lab, _disc(r))
    id_of = {z['label']: z['id'] for z in recs}
    N = lab.shape[0]
    out = {}
    for e in sorted(world.G.edges):
        pts = np.asarray(world.G.edges[e]['pts'], float)
        if len(pts) < 2:
            continue
        seg = np.hypot(*(pts[1:] - pts[:-1]).T)
        L = float(seg.sum())
        if L <= 0:
            continue
        cum = np.concatenate([[0], np.cumsum(seg)])
        t = np.linspace(0.0, L, max(int(np.ceil(L)) + 1, 2))
        u = np.clip(np.round(np.interp(t, cum, pts[:, 0])).astype(int), 0, N - 1)
        v = np.clip(np.round(np.interp(t, cum, pts[:, 1])).astype(int), 0, N - 1)
        vals = lab[v, u].astype(int)
        nz = vals[vals > 0]
        if not len(nz):
            continue
        L_ = int(np.bincount(nz).argmax())
        if float((vals == L_).mean()) >= 0.5 and L_ in id_of:
            out[e] = id_of[L_]
    return out


def floor_of_chain(world, gstar_edges):
    """1.6.0: the enclosed plaza whose floor a drawn way (a chain of G* edges) is: the plaza of its floor edges when
    they hold at least half of its length, else None."""
    fl = getattr(world, 'floor_ways', {}) or {}
    if not fl:
        return None
    tot, by = 0.0, {}
    for x in gstar_edges:
        d = world.G.edges.get(x) if hasattr(world.G.edges, 'get') else world.G.edges[x]
        if d is None:
            continue
        pts = np.asarray(d['pts'], float)
        ln = float(np.hypot(*(pts[1:] - pts[:-1]).T).sum()) if len(pts) > 1 else 0.0
        tot += ln
        if x in fl:
            by[fl[x]] = by.get(fl[x], 0.0) + ln
    if not by or tot <= 0:
        return None
    pz, ln = max(sorted(by.items()), key=lambda kv: kv[1])
    return pz if ln >= 0.5 * tot else None


def spec_records(world):
    """Appendix A `plazas[]`: {id, kind, outline_world, barrier_share, entries[], openings[], levels[], name,
    name_source} (navigation metres; entries the portal points on the outline, with the G* node and how it enters)."""
    inp, nid = world.inp, world.nid
    out = []
    for z in getattr(world, 'plaza_recs', []):
        ow = inp.pix_to_nav(np.asarray(z['outline_px'], float)) if len(z['outline_px']) else np.zeros((0, 2))
        out.append({'id': z['id'], 'kind': z['kind'], 'outline_world': np.round(ow, 3).tolist(),
                    'barrier_share': z['barrier_share'], 'area_m2': round(z['area_m2'], 2),
                    'entries': [{'node': nid.get(e['node']), 'via': e['via'],
                                 'xy': np.round(inp.pix_to_nav(e['p'][None])[0], 3).tolist(),
                                 'opening': None if e['opening'] is None else 'o%d' % e['opening']}
                                for e in z['entries'] if e['node'] in nid],
                    'openings': [{'id': 'o%d' % o['label'],
                                  'xy': np.round(inp.pix_to_nav(o['centre_px'][None])[0], 3).tolist(),
                                  'width_m': round(o['width_m'], 3), 'depth_m': round(o['depth_m'], 3)}
                                 for o in z['openings']],
                    'in_gstar': z['in_gstar'], 'levels': list(z['levels']), 'name': z['name'],
                    'name_source': z['name_source']})
        if z['kind'] == KIND_ENCLOSED:
            # 1.6.0 (D.2, D.3): the G* ways inside it, drawn at L1 and L2 as its floor (no way line)
            fl = getattr(world, 'floor_ways', {}) or {}
            out[-1]['floor_ways'] = sorted((world.eid[e] for e, pz in fl.items() if pz == z['id'] and e in world.eid),
                                           key=lambda x: (len(x), x))
    return out
