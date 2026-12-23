"""Shared machinery of the schematic levels L2-L4: one attempt at a layout fraction (C.2-C.4: the warp, the drawn ways,
the exits, the glyph placement and the check data), the fraction search of 4.3 and the page rotation of the record."""
import math

import numpy as np
import shapely
from scipy.spatial import Delaunay, cKDTree
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from .landmarks import largest_polygon, polys_of
from . import params as PM
from . import layout as lay
from . import schematic as sch
from .checks import BLOCKING, BlockingFailure, cover_length, run_checks, search_checks
from .record import Record
from .util import polyline_length
from .warp import PAWarp, Warp, fold_check, fold_points, piecewise_export, piecewise_page_to_world, \
    piecewise_world_to_page
from .params import um

SIDE_OUT = {'N': (0.0, -1.0), 'S': (0.0, 1.0), 'W': (-1.0, 0.0), 'E': (1.0, 0.0)}


def side_sign(a, b, c):
    """Sign of the cross product (b - a) x (c - a) (both frames v down, so the signs compare directly)."""
    v = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0])
    return int(np.sign(v))


def point_along(pts, d):
    pts = np.asarray(pts, float)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    d = min(d, cum[-1])
    return np.array([np.interp(d, cum, pts[:, 0]), np.interp(d, cum, pts[:, 1])])


def densify(pts, step):
    pts = np.asarray(pts, float)
    out = [pts[0]]
    for a, b in zip(pts[:-1], pts[1:]):
        L = float(np.hypot(*(b - a)))
        k = max(1, int(math.ceil(L / step)))
        for i in range(1, k + 1):
            out.append(a + (b - a) * i / k)
    return np.array(out)


def rot_matrix(deg):
    a = math.radians(deg)
    c, s = math.cos(a), math.sin(a)
    return np.array([[c, s], [-s, c]])


def rotate_pts(pts, R, rc):
    return (np.asarray(pts, float) - rc) @ R.T + rc


def rotate_geom(g, R, rc):
    if g is None:
        return None
    a, b, d, e = R[0, 0], R[0, 1], R[1, 0], R[1, 1]
    xo = rc[0] - a * rc[0] - b * rc[1]
    yo = rc[1] - d * rc[0] - e * rc[1]
    return affinity.affine_transform(g, [a, b, d, e, xo, yo])


def min_rect(poly):
    r = poly.minimum_rotated_rectangle
    if r.geom_type != 'Polygon':
        r = poly.envelope
    return r


class Level:
    """Level-wide constants of a schematic level: the level graph, its similarity, the solved layout, the rotation."""

    def __init__(self, world, lv, P, fonts, log):
        self.world, self.lv, self.P, self.fonts, self.log = world, lv, P, fonts, log
        self.inp = world.inp
        self.body_default = list(P['page']['body_px'][lv])
        self.master = tuple(P['page']['master_px'])
        self.reader = tuple(P['page']['reader_px'])
        self.k = self.reader[0] / self.master[0]
        self.sim = lay.LevelSim(world.N, self.body_default)
        self.body = list(self.sim.frame_box)
        self.lg = sch.level_graph(world, lv)
        self.pos_solved, self.pos_sim, self.lay_rec = sch.layout_level(world, self.lg, lv, P, self.sim, log)
        # how a square hub is drawn on this level (sketch.prepare_level): its warped outline or one glyph
        self.hub_mode = None
        self.hub_drawing = None
        # the targets the previous level labels (levels.run_levels): a label at this level names one of them (I8)
        self.prev_targets = None
        self.rot = sch.rotation_for(lv, P)
        x0, y0, x1, y1 = self.body
        self.rc = np.array([(x0 + x1) / 2.0, (y0 + y1) / 2.0])
        self.R = rot_matrix(self.rot)
        self.params = PM.level_strengths(P, lv)
        self.params['page_rotation_deg'] = self.rot
        # the exits at the frame, each on its frame side (C.2); 1.7.0: an exit through an opening (B.5) stands where
        # its opening is, not at the frame (as the layout's pins, schematic.layout_level, and the exit arrows,
        # exit_tip, have it): it is laid out like any other place and never moved onto the frame
        self.exit_nodes = {ex['node']: ex['side'] for ex in world.exits if ex['node'] in self.lg['nodes'] and
                           ex.get('through_opening') is None}
        self.px_per_m_sim = self.sim.s / world.mpp
        # I13 ties (as at L1): an edge at the front within stand_radius_u (on the page at the level's similarity
        # scale) of the nearest drawn edge counts as nearest
        self.tie_px = um(P, 'stand_radius_u') * self.px_per_m_sim

    def positions(self, f):
        pos = lay.blend(self.pos_sim, self.pos_solved, f)
        x0, y0, x1, y1 = self.body
        for n, side in self.exit_nodes.items():
            p = pos[n].copy()
            if side == 'W':
                p[0] = x0
            elif side == 'E':
                p[0] = x1
            elif side == 'N':
                p[1] = y0
            else:
                p[1] = y1
            pos[n] = p
        self.chord_moves = []
        self.stretch_moves = 0
        if self.lg.get('subgraph') and not getattr(self, 'no_stretch', False):
            pos = self._min_stretch(pos)
        if self.lv in ('L3', 'L4'):
            pos = self._clear_chords(pos)
        return pos

    def _min_stretch(self, pos):
        """1.8.0 (C.2, L3 a subgraph): every stretch of a way between its places and bends at least L3_place_min_px
        long on the page at the attempt's fraction (I19: two ways one short way apart stay apart): a shorter stretch is
        lengthened about its middle along its own direction (its true direction when it has none on the page), unless
        that would make a stretch cross another it did not cross (I5), change the order of the stretches around a
        place (I2) or turn over a triangle of the places and bends (W: the Delaunay triangles of their true places keep
        their orientation on the page); an exit place stays where it stands on its frame side, and the hub's centre
        where the layout pinned it; at most 8 rounds."""
        lg = self.lg
        mn = float(self.P['L3_place_min_px'])
        allw = dict(lg['nodes'])
        allw.update(lg.get('bends', {}))
        pos = {k: np.asarray(v, float).copy() for k, v in pos.items()}
        fixed = set(self.exit_nodes) | ({lg['hub_centre']} if lg.get('hub_centre') is not None else set())
        keys = sorted((k for k in pos if k in allw), key=str)
        tris, s_true, inc_tri = [], [], {}
        if len(keys) >= 3:
            try:
                simp = Delaunay(np.array([allw[k] for k in keys], float)).simplices
            except Exception:  # noqa (a collinear set has no triangle)
                simp = []
            for i, j, k in simp:
                a_, b_, c_ = (np.asarray(allw[keys[x]], float) for x in (i, j, k))
                cr = float(np.cross(b_ - a_, c_ - a_))
                if abs(cr) < 1e-6:
                    continue
                for x in (i, j, k):
                    inc_tri.setdefault(keys[x], []).append(len(tris))
                tris.append((keys[i], keys[j], keys[k]))
                s_true.append(cr > 0)

        def flipped(p, ts):
            n_ = 0
            for t in ts:
                a_, b_, c_ = (p[x] for x in tris[t])
                cr = float(np.cross(b_ - a_, c_ - a_))
                n_ += int(abs(cr) < 1e-6 or (cr > 0) != s_true[t])
            return n_
        segs = []
        for e in lg['edges']:
            verts = [e['u']] + list(e.get('bend_keys') or []) + [e['v']]
            segs += [(a, b) for a, b in zip(verts[:-1], verts[1:]) if a != b]
        inc = {}
        for i, (a, b) in enumerate(segs):
            inc.setdefault(a, []).append(i)
            inc.setdefault(b, []).append(i)

        def crossings(p, idxs):
            n_ = 0
            for i in idxs:
                a, b = segs[i]
                la = LineString([p[a], p[b]])
                for j, (c, d) in enumerate(segs):
                    if j != i and not ({a, b} & {c, d}) and la.intersects(LineString([p[c], p[d]])):
                        n_ += 1
            return n_

        def order(p, x):
            angs = []
            for i in inc.get(x, []):
                a, b = segs[i]
                y = b if a == x else a
                angs.append((math.atan2(p[y][1] - p[x][1], p[y][0] - p[x][0]), i))
            return [i for _, i in sorted(angs)]

        def same_order(o1, o2):
            if len(o1) < 3:
                return True
            k = o2.index(o1[0]) if o1[0] in o2 else -1
            return k >= 0 and o1 == o2[k:] + o2[:k]
        n = 0
        for _ in range(8):
            moved = False
            for a, b in segs:
                d = pos[b] - pos[a]
                L_ = float(np.hypot(*d))
                if L_ >= mn - 0.5:
                    continue
                if L_ < 1e-6:
                    d = np.asarray(allw[b], float) - np.asarray(allw[a], float)
                    L_ = 0.0
                if float(np.hypot(*d)) < 1e-9:
                    continue
                t = d / float(np.hypot(*d))
                fa = 0.0 if a in fixed else 1.0
                fb = 0.0 if b in fixed else 1.0
                if fa + fb == 0:
                    continue
                need = mn - L_
                new = dict(pos)
                new[a] = pos[a] - t * need * fa / (fa + fb)
                new[b] = pos[b] + t * need * fb / (fa + fb)
                touched = set(inc.get(a, [])) | set(inc.get(b, []))
                around = {a, b} | {y for i in touched for y in segs[i]}
                tt = set(inc_tri.get(a, [])) | set(inc_tri.get(b, []))
                if crossings(new, touched) > crossings(pos, touched) or flipped(new, tt) > flipped(pos, tt) or \
                        not all(same_order(order(pos, x), order(new, x)) for x in around):
                    continue
                pos = new
                moved = True
                n += 1
            if not moved:
                break
        self.stretch_moves = n
        return pos

    def _clear_chords(self, pos):
        """L3 and L4 draw each line as strokes between its places and its bends (4.3, D.4, D.5). A place that is not on
        a stroke but lies within chord_clear_factor x I19_px (reader) of it, or across it, is moved perpendicular to the
        stroke to that clearance, on the side of the line's true path it lies on in the world (C.2: the layout and
        the warp solved together, so that the simplified lines keep the true topology, I5, I19 and W). An exit place
        moves only along its frame side; the hub place is not moved. Each move is recorded."""
        lg = self.lg
        nodes = lg['nodes']
        hk = lg.get('hub_key')
        clear = self.P['chord_clear_factor'] * self.P['I19_px'] / self.k
        lines = []
        for e in lg['edges']:
            if len(e['pts']) < 2:
                continue
            verts = [e['u']] + list(e.get('bend_keys') or []) + [e['v']]
            for j in range(len(verts) - 1):
                lines.append((e, LineString(e['pts']), verts[j], verts[j + 1], set(verts)))
        for _ in range(self.P['chord_clear_rounds']):
            changed = False
            for e, chain, u, v, own in lines:
                pu, pv = pos[u], pos[v]
                d = pv - pu
                Ld = float(np.hypot(*d))
                if Ld < 2 * clear:
                    continue
                t_hat = d / Ld
                n_hat = np.array([-t_hat[1], t_hat[0]])
                for m in sorted(nodes):
                    if m in own or m == hk or m < 0:
                        continue
                    q = pos[m]
                    along = float(np.dot(q - pu, t_hat))
                    if along <= clear or along >= Ld - clear:
                        continue
                    off = float(np.dot(q - pu, n_hat))
                    if abs(off) >= clear:
                        continue
                    # the side of the place against the true path (capture px and page px are both v-down)
                    wm = np.asarray(nodes[m], float)
                    tq = chain.project(Point(*wm))
                    a = np.array(chain.interpolate(max(tq - 1.0, 0.0)).coords[0])
                    b = np.array(chain.interpolate(min(tq + 1.0, chain.length)).coords[0])
                    c = np.array(chain.interpolate(tq).coords[0])
                    side = float(np.sign((b[0] - a[0]) * (wm[1] - c[1]) - (b[1] - a[1]) * (wm[0] - c[0])))
                    if side == 0:
                        side = 1.0 if off >= 0 else -1.0
                    if side * off >= clear - 0.5:
                        continue
                    delta = (side * clear - off) * n_hat
                    if m in self.exit_nodes:
                        along_side = np.array([0.0, 1.0]) if self.exit_nodes[m] in ('W', 'E') else np.array([1.0, 0.0])
                        k_ = float(np.dot(n_hat, along_side))
                        if abs(k_) < 0.2:
                            continue
                        delta = along_side * (side * clear - off) / k_
                    pos[m] = q + delta
                    self.chord_moves.append({'place': int(m), 'chord': e['id'], 'moved_px': round(float(np.hypot(
                        *delta)), 1)})
                    changed = True
            if not changed:
                break
        return pos

    def body_quad(self):
        x0, y0, x1, y1 = self.body
        q = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
        return rotate_pts(q, self.R, self.rc)


RELEASABLE = ('chain', 'hub_member', 'mid', 'dropped')


def way_departure(L, W):
    """1.7.1 (C.3, 4.3; information, not a check): how far W's image of each drawn way departs from its stroke (L3, L4:
    the strokes through its places and bends, master px before the page rotation), outside the places at its ends:
    the chain densified at minor_control_spacing_u, its parts inside a place left out (a contracted place's skip, a
    hub's or plaza's zone: schematic.warp_controls, place_parts; there the way is the place and no control is set).
    Returns {'lines': {id: {'max', 'median'}}, 'max', 'line', 'median'} or None where no line is drawn as strokes (L2
    draws W's image itself)."""
    world = L.world
    step = um(L.P, 'minor_control_spacing_u') / world.mpp
    lines, allv = {}, []
    for e in L.lg['edges']:
        if e.get('draw_line') is None or len(e['pts']) < 2:
            continue
        pts = np.asarray(e['pts'], float)
        q = densify(pts, step)
        t = np.concatenate([[0.0], np.cumsum(np.hypot(*np.diff(q, axis=0).T))])
        Lc = float(t[-1])
        skip_a, skip_b, in_a, in_b, zone_a, zone_b = e.get('place_parts') or (0.0, 0.0, None, None, None, None)
        keep = []
        for i, (ti, w) in enumerate(zip(t, q)):
            if ti * world.mpp < skip_a - 1e-9 or (Lc - ti) * world.mpp < skip_b - 1e-9:
                continue
            if in_a is not None and ti <= in_a and zone_a.contains(Point(*w)):
                continue
            if in_b is not None and ti >= in_b and zone_b.contains(Point(*w)):
                continue
            keep.append(i)
        if not keep:
            continue
        ln = LineString(np.asarray(e['draw_line'], float))
        d = [float(ln.distance(Point(*x))) for x in W.fwd_unrot(q[keep])]
        lines[e['id']] = {'max': round(max(d), 1), 'median': round(float(np.median(d)), 1)}
        allv.extend(d)
    if not lines:
        return None
    k_ = max(lines, key=lambda k: (lines[k]['max'], k))
    return {'lines': lines, 'max': lines[k_]['max'], 'line': k_, 'median': round(float(np.median(allv)), 1)}


def release_folds(L, cw, cp, tags):
    """C.3 (1.7.0), the release of a folding TPS: W folds where control pairs that lie close in the world are moved
    apart on the page by more than they lie apart (a chain mapped by arc length onto a line drawn straighter than the
    way, the chain of a contracted place that leaves it from a member far from the place's point). The controls of
    the lines' chains (RELEASABLE: chain, hub_member, mid, dropped) within release_step_u x round of a fold point are
    released and the TPS fitted again on the rest, up to fold_release_rounds rounds, until it is fold-free; the
    places, the outline corners, the hub centre, the frame corners and the far anchors are never released, so every
    place stays where the layout put it. Returns a dict: ok, and W, fold check, keep mask, rounds when fold-free;
    else why (1.7.1: recorded)."""
    world, P = L.world, L.P
    soft = np.array([t in RELEASABLE for t in tags], bool)
    keep = np.ones(len(cw), bool)
    step = um(P, 'release_step_u') / world.mpp
    # the folds looked for: over the body and the band around it that the scorer's form samples (40 reader px)
    g_ = 40.0 / L.k
    body = [L.body[0] - g_, L.body[1] - g_, L.body[2] + g_, L.body[3] + g_]
    for rnd in range(1, int(P['fold_release_rounds']) + 1):
        W = Warp(cw[keep], cp[keep], L.rot, L.rc)
        bad = fold_points(W, world.inp, body, um(world.P, 'fold_grid_u'), um(world.P, 'fold_pad_u'))
        if len(bad) == 0:
            fc = fold_check(W, world.inp, L.body, um(world.P, 'fold_grid_u'), um(world.P, 'fold_pad_u'))
            return {'ok': True, 'W': W, 'fold': fc, 'keep': keep, 'rounds': rnd - 1}
        d, _ = cKDTree(bad).query(cw, k=1)
        new = keep & soft & (d <= step * rnd)
        keep &= ~new
    W = Warp(cw[keep], cp[keep], L.rot, L.rc)
    fc = fold_check(W, world.inp, L.body, um(world.P, 'fold_grid_u'), um(world.P, 'fold_pad_u'))
    if fc['fold_free']:
        return {'ok': True, 'W': W, 'fold': fc, 'keep': keep, 'rounds': int(P['fold_release_rounds'])}
    return {'ok': False, 'rounds': int(P['fold_release_rounds']), 'keep': keep,
            'why': 'still folds after %d release rounds (%d controls released)' % (int(P['fold_release_rounds']),
                                                                                  int((~keep).sum()))}


def make_warp(L, pos, hub_shape=None, hub_inner=None):
    """W at this attempt: the TPS of C.3 on the control pairs; when it folds and the hub is drawn as a glyph, the TPS
    with the hub's members that lie off their lines' first strokes left free (schematic.warp_controls, free_off); 1.7.0:
    in the search's second pass (L.w_release, schem.search) when that folds too, the TPS with the chain controls near
    its folds released (release_folds); when that folds too, a piecewise-affine warp on the first control pairs'
    triangulation (each recorded)."""
    world = L.world
    rb = getattr(L, 'room_bends', None)      # 1.8.0 round 4: the lines drawn leaving a room as at its door (sketch)
    cw, cp, tags = sch.warp_controls(world, L.lg, pos, L.sim, L.lv, L.P, hub_shape, hub_inner, room_bends=rb)
    W = Warp(cw, cp, L.rot, L.rc)
    fc = fold_check(W, world.inp, L.body, um(world.P, 'fold_grid_u'), um(world.P, 'fold_pad_u'))
    kind = 'tps'
    tps_fold = fc
    freed = []
    released = None
    if not fc['fold_free'] and hub_shape is not None:
        cw2, cp2, tags2 = sch.warp_controls(world, L.lg, pos, L.sim, L.lv, L.P, hub_shape, hub_inner, True, freed,
                                            room_bends=rb)
        if freed:
            W2 = Warp(cw2, cp2, L.rot, L.rc)
            fc2 = fold_check(W2, world.inp, L.body, um(world.P, 'fold_grid_u'), um(world.P, 'fold_pad_u'))
            if fc2['fold_free']:
                W, fc, cw, cp, tags = W2, fc2, cw2, cp2, tags2
    failed_rel = None
    if not fc['fold_free'] and getattr(L, 'w_release', False):
        rel = release_folds(L, cw, cp, tags)
        keep = rel['keep']
        if rel['ok']:
            W, fc, rounds = rel['W'], rel['fold'], rel['rounds']
            released = {'controls': int((~keep).sum()), 'rounds': rounds,
                        'tags': {t: int(sum(1 for t_, k_ in zip(tags, keep) if t_ == t and not k_))
                                 for t in sorted(set(tags)) if any(t_ == t and not k_ for t_, k_ in zip(tags, keep))}}
            cw, cp, tags = cw[keep], cp[keep], [t for t, k_ in zip(tags, keep) if k_]
        else:
            # 1.7.1: the release gives no fold-free TPS (the piecewise-affine warp follows, as before): recorded
            failed_rel = {'why': rel['why'], 'rounds': rel['rounds'], 'controls': int((~keep).sum())}
    if not fc['fold_free']:
        freed = []
        W = PAWarp(cw, cp, L.rot, L.rc, L.master)
        fc = fold_check(W, world.inp, L.body, um(world.P, 'fold_grid_u'), um(world.P, 'fold_pad_u'))
        fc['flipped_triangles'] = W.flipped
        fc['fold_free'] = fc['fold_free'] and W.flipped == 0
        kind = 'piecewise_affine'
    W.kind = kind
    info = {'kind': kind, 'fold': fc, 'tps_fold': tps_fold, 'controls': len(cw),
            'control_tags': {t: tags.count(t) for t in sorted(set(tags))},
            'hub_members_free': [world.nid[n] for n in freed]}
    # 1.7.1: the departure of W's image of each way from its stroke, outside the places at its ends (information
    # for the scorer, not a check; recorded per level as way_departure_px; with a release it is the price of the
    # release, tps.released.stroke_deviation_px_max)
    dep = way_departure(L, W) if L.lv in ('L3', 'L4') else None
    info['way_departure'] = dep
    if released is not None and dep is not None:
        released['stroke_deviation_px_max'] = dep['max']
        released['stroke_deviation_line'] = dep['line']
    if released is not None and kind == 'tps':
        info['released'] = released
    if failed_rel is not None:
        info['release_failed'] = failed_rel
    return W, info, cw, cp, tags


def square_glyph(L, pos, width, lines, areas=()):
    """A square hub drawn as ONE small glyph (engine rule, recorded): its true outline north-up, its convex hull
    simplified to at most 8 corners, centred on the hub's place (convex, so that it holds the centre and every line
    toward the centre meets its outline once). Its radius: the smallest that keeps I10 against the footprint glyphs
    the level draws (`areas`, (true m2, natural page px2, least page px2) of each: larger than every smaller
    footprint drawn at its least, smaller than every larger one at its natural size), never below the base word
    height (hand_base_px); never above r_cap, the radius of the circle a roundabout hub of the square's equivalent
    radius (R_m) would get at this level (ring_enlarge), nor above the clearance to every other place and every line
    that does not meet the hub (`lines`) less I19's distance and the line width. Returns (polygon, record)."""
    world, P, lv = L.world, L.P, L.lv
    hub = world.hub
    hk = L.lg['hub_key']
    c = np.asarray(pos[hk], float)
    cen = np.asarray(hub['centre_px'], float)
    shape = largest_polygon(Polygon((np.asarray(hub['outline_px'], float) - cen) * L.sim.s).buffer(0)).convex_hull
    tol = 2.0
    while len(shape.simplify(tol).exterior.coords) - 1 > 8 and tol < 400:
        tol *= 1.5
    shape = shape.simplify(tol)
    R0 = max(float(np.hypot(*q)) for q in np.asarray(shape.exterior.coords))
    a0 = float(shape.area) / (R0 * R0)            # the glyph's area at circumradius 1
    true_m2 = float(hub.get('area_m2') or math.pi * hub['R_m'] ** 2)
    f = P['I10_area_factor']
    lo = max([pmin for ta, pa, pmin in areas if true_m2 >= f * ta] or [0.0])
    hi = min([pa for ta, pa, pmin in areas if ta >= f * true_m2] or [float('inf')])
    r_i10 = math.sqrt(1.03 * lo / a0) if lo > 0 else 0.0
    r_hi = math.sqrt(hi / 1.03 / a0) if hi < float('inf') else float('inf')
    r_min = float(P['hand_base_px'][lv])
    r_cap = hub['R_m'] / world.mpp * L.sim.s * P['ring_enlarge'][lv]
    gap = P['I19_px'] / L.k + width
    cpt = Point(*c)
    ds = [Point(*pos[m]).distance(cpt) for m in sorted(L.lg['nodes']) if m != hk and m in pos]
    ds += [ln.distance(cpt) for ln in lines]
    d_clear = (min(ds) - gap) if ds else r_cap
    want = max(r_min, r_i10)
    r = min(want, r_hi, r_cap, d_clear)
    r = max(r, P['hub_glyph_min_widths'] * width)
    by = ('the I10 order' if (r == want and r_i10 > r_min) else 'the base word height' if r == want else
          'a larger footprint (I10)' if r == r_hi else 'the roundabout circle' if r == r_cap else
          'the clearance' if r == d_clear else 'the minimum size')
    g = affinity.translate(affinity.scale(shape, r / R0, r / R0, origin=(0, 0)), *c)
    return g, {'r_px': float(r), 'r_cap_px': float(r_cap), 'clearance_px': float(d_clear), 'base_px': r_min,
               'i10_px': float(r_i10), 'limited_by': by, 'corners': len(shape.exterior.coords) - 1}


def new_record(L):
    rec = Record(L.lv, L.master, L.reader)
    rec.body = list(L.body)
    rec.frame_box = list(L.body)
    rec.extra['body_quad'] = np.round(L.body_quad(), 2).tolist()
    rec.extra['body_default_px'] = list(L.body_default)
    rec.extra['px_per_capture'] = L.sim.s * rec.k
    rec.extra['page_rotation_deg'] = L.rot
    rec.params = dict(L.params)
    # 1.8.1 (I34): the marks this attempt places on a tightened place (keep_marks_apart), {mark: round}; not exported
    rec.mark_tight = dict(getattr(L, 'mark_tight', None) or {})
    return rec


# ------------------------------------------------------------------------------------------------
# drawn ways


def drawn_edges(L, rec, Wu, chain_step_px=6.0):
    """Every edge of the level graph through W (unrotated page): the exact W image of its world chain."""
    for e in L.lg['edges']:
        pts = e['pts']
        pl = Wu(densify(pts, chain_step_px))
        rec.edges.append({'id': e['id'], 'u': e['u'], 'v': e['v'], 'gstar_edges': list(e['chain']),
                          'polyline': pl, 'kind': e['kind'], 'true_pts': np.asarray(pts, float),
                          'true_length_m': float(e['length_m']), 'chain_nodes': list(e['chain_nodes'])})
    rec.extra['node_world'] = {}
    for m, p in L.lg['nodes'].items():
        if m < 0:
            continue
        rec.nodes[m] = Wu(p)[0]
        rec.extra['node_world'][m] = np.asarray(p, float)


def junction_discs(rec, r, exclude=()):
    """Discs at the drawn junctions (degree >= 3); a place drawn as a glyph of its own (the hub at L4) excluded."""
    deg = {}
    for e in rec.edges:
        deg[e['u']] = deg.get(e['u'], 0) + 1
        deg[e['v']] = deg.get(e['v'], 0) + 1
    return [Point(*rec.nodes[n]).buffer(r) for n in sorted(deg) if deg[n] >= 3 and n in rec.nodes and n not in exclude]


# ------------------------------------------------------------------------------------------------
# exits


def exit_list(L):
    """(key, kind, node or None, road id, side, world capture px of the frame point) for every exit drawn at the level:
    L0-L3 every way exit and every road without one; L4 one arrow per road and per footpath (B.5)."""
    world = L.world
    out = []
    if L.lv == 'L4':
        kept = set(world.L4c['exits_kept'])
        for ex in world.exits:
            if ex['node'] in kept:
                out.append(('exit_%s' % world.nid[ex['node']], 'way', ex['node'], ex['road'], ex['side'],
                            world.G.nodes[ex['node']]['p']))
    else:
        for ex in world.exits:
            if ex['node'] in L.lg['nodes']:
                out.append(('exit_%s' % world.nid[ex['node']], 'way', ex['node'], ex['road'], ex['side'],
                            world.G.nodes[ex['node']]['p']))
    for r in world.roads:
        if not r['way_exits']:
            out.append(('road_%s' % r['id'], 'road', None, r['id'], r['side'], np.asarray(r['frame_point_px'], float)))
    return out


def exit_tip(L, rec, Wu, node, side, wp):
    """The exit's tip on the body side (unrotated page): the node's page place, or W of the road's frame point projected
    onto its side."""
    x0, y0, x1, y1 = L.body
    p = rec.nodes[node].copy() if node is not None and node in rec.nodes else Wu(wp)[0]
    if node is not None and L.world.G.nodes.get(node, {}).get('through_opening') is not None:
        # an exit through an opening (B.5): its arrow stands at the opening, pointing out through it
        p[0] = min(max(p[0], x0), x1)
        p[1] = min(max(p[1], y0), y1)
        return p
    if side == 'W':
        p[0] = x0
    elif side == 'E':
        p[0] = x1
    elif side == 'N':
        p[1] = y0
    else:
        p[1] = y1
    p[0] = min(max(p[0], x0), x1)
    p[1] = min(max(p[1], y0), y1)
    return p


# ------------------------------------------------------------------------------------------------
# glyph placement (C.4)


def ring_offsets(max_r, step):
    out = [(0.0, 0.0)]
    r = step
    while r <= max_r + 1e-9:
        n = max(8, int(2 * math.pi * r / step))
        for k in range(n):
            a = 2 * math.pi * k / n
            out.append((r * math.cos(a), r * math.sin(a)))
        r += step
    return out


class MarkPlace:
    """1.8.1 (W3 of the clean round: a mark never leaves its place): where a landmark's glyph may stand on the page.
    `place` is W's image of its true footprint (of the member it marks): the glyph touches it. Indoors, `room` is the
    drawn room that holds the thing (its centre lies in it) and `others` the other drawn rooms (its centre lies in
    none). place_glyph takes only the positions that keep these, so that a glyph with no clear position on its place
    at one scale is tried smaller there (its next round) before anything else; on_place gives the position on its
    place that overlaps the obstacles least when no round has a clear one."""

    def __init__(self, place, room=None, others=None, cover=None, cover_max=None, inset=0.0, core=None, own=None,
                 P=None, k=1.0, tight=0):
        self.place = place
        self.room = room if room is not None and not room.is_empty else None
        self.others = others if others is not None and not others.is_empty else None
        # 1.8.1 (I34): `core` the image of the hull of the pieces the mark stands for: a glyph larger than it has its
        # centre in it, a smaller one lies inside it (at most I34_inside_max_out outside); `own` the image of the
        # regions that hold the thing (a room, a square, the hub) with its footprint's: I34_room_share of the glyph
        # in it; tolerance I34_tol_reader_px (k: reader px per master px)
        # `tight` (keep_marks_apart, I34 rounds): a mark the check found off its thing is placed again on its thing's
        # image and its room's shrunk by I34_tight_step_px reader px a round, less of it allowed outside and more of it
        # in its room (the check reads the level's stored warp, the placement W itself: a margin between the two)
        self.core = core if core is not None and not core.is_empty else None
        self.own = own if own is not None and not own.is_empty else None
        self.core_t = self.own_t = None
        self.tight = int(tight)
        if self.core is not None:
            kk = max(float(k), 1e-9)
            tol = (float(P['I34_tol_reader_px']) - self.tight * float(P['I34_tight_step_px'])) / kk
            self.core_area = float(self.core.area)
            from .checks import fit_width
            self.core_fit = fit_width(self.core)
            self.core_t = self.core.buffer(tol)
            if self.core_t.is_empty:
                self.core_t = self.core.representative_point().buffer(1.0 / kk)
            self.out_max = max(0.0, float(P['I34_inside_max_out']) - 0.04 * self.tight)
            self.room_share = min(0.99, float(P['I34_room_share']) + 0.03 * self.tight)
            shapely.prepare(self.core_t)
            if self.own is not None:
                self.own_t = self.own.buffer(tol)
                if self.own_t.is_empty:
                    self.own_t = self.own
                shapely.prepare(self.own_t)
        # I32: the drawn ways the glyph may not cover (checks.way_cover_info) and how much of them it may
        self.cover = cover or None
        self.cover_max = cover_max
        self.inset = inset
        # I33 (keep_marks_apart): the marks and places of other things the glyph keeps off (each shared by at most
        # avoid_share of the smaller of the two), and its kind's own smallest scale (below it: shrunk to keep apart)
        self.avoid = []
        self.avoid_share = 0.0
        self.min_scale = None
        for g in (self.place, self.room, self.others):
            if g is not None:
                shapely.prepare(g)

    def keep_off(self, geoms, share):
        """1.8.1 (I33): the glyph keeps off these marks and places of other things."""
        self.avoid = [g for g in geoms if g is not None and not g.is_empty and g.area > 0]
        self.avoid_share = float(share)
        return self

    def apart(self, g):
        a = g.area
        for h in self.avoid:
            if h.intersects(g) and h.intersection(g).area > self.avoid_share * min(a, h.area):
                return False
        return True

    def on_thing(self, g):
        """1.8.1 (I34): the glyph keeps to its thing (its core) and to the regions that hold it (own)."""
        if self.core_t is None:
            return True
        a = g.area
        from .checks import mark_width
        if a > self.core_area or mark_width(g) > self.core_fit:
            if not self.core_t.contains(g.centroid):
                return False
        elif a - g.intersection(self.core_t).area > self.out_max * a:
            return False
        if self.own_t is not None and g.intersection(self.own_t).area < self.room_share * a:
            return False
        return True

    def ok(self, g):
        if not self.place.intersects(g):
            return False
        if self.core_t is not None and not self.on_thing(g):
            return False
        if self.avoid and not self.apart(g):
            return False
        if self.cover is not None and cover_length(g, self.cover, self.inset) > self.cover_max:
            return False
        if self.room is None and self.others is None:
            return True
        c = g.centroid
        if self.room is not None and not self.room.contains(c):
            return False
        if self.others is not None and self.others.contains(c):
            return False
        return True


def core_offsets(mark_place, centre, n_side=9):
    """1.8.1 (I34): offsets that put a glyph's centre on points inside its thing's image (MarkPlace.core): its centroid
    and representative point and a grid of n_side x n_side over it, those inside, nearest the centre first; for a
    thing whose image is smaller than the 12 px rings of the placement search."""
    core = getattr(mark_place, 'core', None)
    if core is None:
        return []
    x0, y0, x1, y1 = core.bounds
    pts = [core.centroid, core.representative_point()]
    for i in range(n_side):
        for j in range(n_side):
            pts.append(Point(x0 + (x1 - x0) * (i + 0.5) / n_side, y0 + (y1 - y0) * (j + 0.5) / n_side))
    out, seen = [], set()
    for q in pts:
        if not core.contains(q):
            continue
        o = (round(float(q.x - centre[0]), 3), round(float(q.y - centre[1]), 3))
        if o not in seen:
            seen.add(o)
            out.append(o)
    return sorted(out, key=lambda o: (o[0] ** 2 + o[1] ** 2, o))


def on_place(shape_at, centre, scale, body, hard, mark_place, max_r=420.0, step=12.0, margin=6.0, ok_fn=None,
             lines=None):
    """1.8.1: the position of the glyph at `scale` that keeps its place (MarkPlace.ok), tried on the rings around the
    centre and on a grid over the whole place (a place of several parts, such as the rows of a car park, is reached
    everywhere). Taken: the position that crosses none of `lines` (the drawn ways) when one does, then one that passes
    ok_fn (its front, side and relations) when one does, then the one that overlaps the hard obstacles least, then the
    nearest to the centre; inside the body when it can be. Returns (glyph, scale, offset, overlap) or None when no
    position keeps its place."""
    x0, y0, x1, y1 = body
    hard_u = unary_union([h for h in hard if h is not None and not h.is_empty]) if hard else None
    lines_u = unary_union([h for h in lines if h is not None and not h.is_empty]) if lines else None
    if lines_u is not None and lines_u.is_empty:
        lines_u = None
    base = shape_at(scale)
    bx0, by0, bx1, by1 = base.bounds
    offs = [(float(dx), float(dy)) for dx, dy in ring_offsets(max_r, step)]
    px0, py0, px1, py1 = mark_place.place.bounds
    gx = np.arange(px0 - bx1, px1 - bx0 + step, step)
    gy = np.arange(py0 - by1, py1 - by0 + step, step)
    grid = sorted(((float(x - centre[0]), float(y - centre[1])) for x in gx for y in gy),
                  key=lambda o: (o[0] ** 2 + o[1] ** 2, o))
    seen = set()
    cands = []
    for o in offs + grid + core_offsets(mark_place, centre):
        k = (round(o[0], 3), round(o[1], 3))
        if k not in seen:
            seen.add(k)
            cands.append(o)
    for pass_body in (True, False):
        best = None
        for j, (dx, dy) in enumerate(cands):
            cx, cy = centre[0] + dx, centre[1] + dy
            if pass_body and (bx0 + cx < x0 + margin or by0 + cy < y0 + margin or bx1 + cx > x1 - margin or
                              by1 + cy > y1 - margin):
                continue
            g = affinity.translate(base, cx, cy)
            if not mark_place.ok(g):
                continue
            cross = bool(lines_u is not None and lines_u.intersects(g))
            if best is not None and best[0][0] < cross:
                continue
            ov = float(hard_u.intersection(g).area) if hard_u is not None else 0.0
            if best is not None and best[0][0] == cross and best[0][1] == 0 and ov >= best[0][2] - 1e-9:
                continue
            fails = int(ok_fn is not None and not ok_fn(g))
            key = (cross, fails, ov)
            if best is None or key < best[0]:
                best = (key, g, (dx, dy))
            if best[0] == (False, 0, 0.0):
                break
        if best is not None:
            return best[1], scale, best[2], best[0][2]
    return None


def readable_scales(scales, shape_at, P, k):
    """1.8.1 (I33): a mark kept apart from another may shrink below its kind's smallest scale: the scales go on down by
    the same factor while the glyph's shorter side stays at least I33_min_side_reader_px on the reader page (k: reader
    px per master px). Returns the scales and the kind's own smallest."""
    if not scales:
        return scales, None
    lo = float(P['I33_min_side_reader_px']) / max(k, 1e-9)
    out = list(scales)
    while True:
        sc = out[-1] * 0.88
        g = shape_at(sc)
        b = g.minimum_rotated_rectangle if not g.is_empty else None
        if b is None or b.is_empty:
            break
        xy = np.asarray(b.exterior.coords)[:4]
        side = min(np.hypot(*(xy[1] - xy[0])), np.hypot(*(xy[2] - xy[1])))
        if side < lo:
            break
        out.append(sc)
    return out, scales[-1]


def on_place_apart(shape_at, centre, scales, body, hard, mark_place, ok_fn=None, lines=None):
    """1.8.1 (I33): on_place for a glyph kept apart from other marks: at its kind's smallest scale as on_place, and when
    no position there keeps its place and keeps apart, smaller (readable_scales) until one does."""
    lo = mark_place.min_scale if mark_place.min_scale is not None else scales[-1]
    for sc in [x for x in scales if x <= lo + 1e-9] or scales[-1:]:
        r = on_place(shape_at, centre, sc, body, hard, mark_place, ok_fn=ok_fn, lines=lines)
        if r is not None:
            return r
    return None


def keep_on_place_search(g, on_, searched, shape_at, centre, scales, body, hard, mark_place, ok_fn, lines):
    """1.8.1: the second look of keep_on_place at a glyph after the placement search. Returns True to keep the glyph,
    None when no position keeps its place, else on_place's (glyph, scale, offset, overlap).
    A glyph the search found (`searched`, clear of the obstacles it was placed among) is kept when it is on its place
    and keeps ok_fn, as before. A glyph a fallback drew (at its warped centre, or by the front's fallback) is placed
    again when it lies over obstacles even on its place (Gemini g5 F3: it was kept there before), from its kind's
    smallest scale down to the readable size (on_place_scales), and kept when no position there is clearer."""
    if searched:
        if on_ and (ok_fn is None or ok_fn(g)):
            return True
        if mark_place.avoid:
            r_ = on_place_apart(shape_at, centre, scales, body, hard, mark_place, ok_fn=ok_fn, lines=lines)
        else:
            lo = mark_place.min_scale if mark_place.min_scale is not None else scales[-1]
            r_ = on_place(shape_at, centre, lo, body, hard, mark_place, ok_fn=ok_fn, lines=lines)
        if on_ and r_ is not None and ok_fn is not None and not ok_fn(r_[0]):
            return True                     # on its place already, and no place there keeps the checks either
        return r_
    key_g = place_key(g, hard, lines, ok_fn) if on_ else None
    if on_ and key_g == (False, 0, 0.0):
        return True
    r_ = on_place_scales(shape_at, centre, scales, body, hard, mark_place, ok_fn=ok_fn, lines=lines)
    if on_ and (r_ is None or place_key(r_[0], hard, lines, ok_fn) >= key_g):
        return True
    return r_


def place_key(g, hard, lines, ok_fn=None):
    """1.8.1: how clear a glyph's position is, as on_place ranks positions: (it crosses a drawn way, it fails ok_fn, the
    area it overlaps of the hard obstacles); (False, 0, 0.0) is clear."""
    lines_u = unary_union([h for h in lines if h is not None and not h.is_empty]) if lines else None
    hard_u = unary_union([h for h in hard if h is not None and not h.is_empty]) if hard else None
    cross = bool(lines_u is not None and not lines_u.is_empty and lines_u.intersects(g))
    fails = int(ok_fn is not None and not ok_fn(g))
    ov = float(hard_u.intersection(g).area) if hard_u is not None and not hard_u.is_empty else 0.0
    return (cross, fails, ov)


def on_place_scales(shape_at, centre, scales, body, hard, mark_place, ok_fn=None, lines=None):
    """1.8.1 (I34, I33; Gemini g5 F3): a glyph with no clear position found by the search is placed on its place by
    on_place from its kind's smallest scale (MarkPlace.min_scale) down through the readable ones (readable_scales):
    the first scale with a clear position (place_key) is taken, else the position of the least place_key over them
    all (the larger scale on a tie). None when no scale has a position that keeps its place."""
    lo = mark_place.min_scale if mark_place.min_scale is not None else scales[-1]
    best = None
    for sc in [x for x in scales if x <= lo + 1e-9] or scales[-1:]:
        r = on_place(shape_at, centre, sc, body, hard, mark_place, ok_fn=ok_fn, lines=lines)
        if r is None:
            continue
        key = place_key(r[0], hard, lines or [], ok_fn)
        if key == (False, 0, 0.0):
            return r
        if best is None or key < best[0]:
            best = (key, r)
    return best[1] if best is not None else None


def avoid_of(L, key):
    """1.8.1 (I33): what the attempt being drawn again asks of thing `key`'s mark (keep_marks_apart): {'marks': things
    whose marks it keeps off, 'places': things whose places it keeps off, 'markers': things whose L2 markers it keeps
    off}, or None."""
    return (getattr(L, 'mark_avoid', None) or {}).get(key)


def marker_disc(rec, en, r=37.0):
    """1.8.1 (I33): where L2's numbered marker of a thing may stand: within 10 px of its front's drawn place (r 27)."""
    fp = rec.nodes.get(en.get('front_node_int')) if en is not None else None
    return None if fp is None else Point(float(fp[0]), float(fp[1])).buffer(r)


def marks_off_thing(world, rec, lv, P):
    """1.8.1 (I34): the marks of an attempt off their things or out of their rooms (checks.I34), [] when none."""
    from .checks import I34 as _I34
    if not P.get('mark_keeps_place'):
        return []
    r = _I34(world, rec, lv, P)
    return [] if r['pass'] else sorted({str(r_['mark']) for r_ in r.get('rows') or []})


def keep_marks_apart(L, attempt_fn, chosen, subset, log):
    """1.8.1 (clean round, I33 blocking): the attempt the layout search takes is drawn again, at its fraction and pass,
    while two marks of things apart in the world overlap on the page (checks.marks_apart_pairs). Each round asks more:
    the mark drawn later keeps off the earlier one (sliding along its own place and around it, keeping its room and its
    side; then smaller, down to readable_scales); a mark keeps off a numbered marker (L2), which stands at its front;
    then the mark drawn earlier keeps off the later one's place as well (it slides or shrinks). Returns the attempt
    (rec, failed, fraction, pass) that keeps I33 and the blocking checks; raises BlockingFailure when none does."""
    from .checks import marks_apart_pairs
    world, P = L.world, L.P
    rec, failed, f, ps = chosen
    pairs = marks_apart_pairs(world, rec, L.lv, P)
    if not P.get('marks_apart'):
        pairs = []
    # 1.8.1 (I34): a mark off its thing or out of its room is drawn again with its place tightened (MarkPlace tight),
    # in the same rounds, up to I34_rounds rounds of its own
    off = marks_off_thing(world, rec, L.lv, P)
    if not pairs and not off:
        return chosen
    first = list(pairs)
    avoid, rounds, tight, rounds34 = {}, [], {}, []
    n33 = n34 = 0
    rnd = 0
    while pairs or off:
        if pairs and n33 >= int(P['I33_rounds']):
            break
        if not pairs and n34 >= int(P['I34_rounds']):
            break
        rnd += 1
        if off:
            n34 += 1
            for m in off:
                tight[m] = tight.get(m, 0) + 1
        if not pairs:
            L.mark_avoid, L.mark_tight = avoid, tight
            L.w_release = ps in (2, 4)
            L.no_stretch = ps >= 3
            try:
                rec = attempt_fn(L, f)
            finally:
                L.mark_avoid = L.mark_tight = None
            pairs = marks_apart_pairs(world, rec, L.lv, P) if P.get('marks_apart') else []
            off = marks_off_thing(world, rec, L.lv, P)
            rounds34.append({'round': rnd, 'tight': dict(sorted(tight.items())), 'off_left': list(off)})
            log('%s: marks kept on their things (I34), round %d: %s' % (
                L.lv, rnd, 'every mark on its thing' if not off else 'still off: %s' % ', '.join(off)))
            continue
        n33 += 1
        order = rec.extra.get('mark_order') or []
        for a, ka, b, kb, sh, wm2 in pairs:
            if ka == 'marker' and kb == 'marker':
                continue
            if ka == 'marker' or kb == 'marker':
                mk, other = (a, b) if ka == 'marker' else (b, a)
                avoid.setdefault(other, {}).setdefault('markers', set()).add(mk)
                continue
            x, y = (a, b) if (order.index(a) if a in order else -1) <= (order.index(b) if b in order else -1) \
                else (b, a)
            if x not in avoid.get(y, {}).get('marks', set()):
                avoid.setdefault(y, {}).setdefault('marks', set()).add(x)
            else:
                avoid.setdefault(x, {}).setdefault('places', set()).add(y)
        L.mark_avoid = avoid
        L.mark_tight = tight
        L.w_release = ps in (2, 4)
        L.no_stretch = ps >= 3
        try:
            rec = attempt_fn(L, f)
        finally:
            L.mark_avoid = L.mark_tight = None
        pairs = marks_apart_pairs(world, rec, L.lv, P)
        rounds.append({'round': rnd, 'keep_off': {k: {w: sorted(v) for w, v in sorted(d.items())}
                                                  for k, d in sorted(avoid.items())},
                       'pairs_left': ['%s/%s' % (a, b) for a, _, b, _, _, _ in pairs]})
        if tight:
            rounds[-1]['tight'] = dict(sorted(tight.items()))
        log('%s: marks kept apart (I33), round %d: %s' % (L.lv, rnd, 'every mark apart' if not pairs else
                                                           'still over each other: %s' % ', '.join(
                                                               rounds[-1]['pairs_left'])))
        off = marks_off_thing(world, rec, L.lv, P)
        if off and n34 < int(P['I34_rounds']):
            continue
        if not pairs:
            break
    if pairs:
        raise BlockingFailure('%s: two marks of things apart in the world stay over each other after %d rounds (I33, '
                              '1.8.1): %s' % (L.lv, len(rounds), ', '.join(
                                  '%s (%s) / %s (%s) %.0f %%' % (a, ka, b, kb, 100 * sh)
                                  for a, ka, b, kb, sh, _ in pairs)))
    ch = run_checks(world, rec, L.lv, P, subset=subset)
    failed = [k for k, v in ch.items() if not v['pass']]
    if set(BLOCKING) & set(failed):
        raise BlockingFailure('%s: the attempt drawn again to keep its marks apart (I33, 1.8.1) fails the blocking '
                              'check%s %s' % (L.lv, 's' if len(set(BLOCKING) & set(failed)) > 1 else '',
                                              ', '.join(sorted(set(BLOCKING) & set(failed)))))
    if first:
        rec.extra['marks_apart'] = {'first': ['%s (%s) / %s (%s): %.0f %% of the smaller on the page, %.2f m2 in the '
                                              'world' % (a, ka, b, kb, 100 * sh, wm2)
                                              for a, ka, b, kb, sh, wm2 in first],
                                    'rounds': rounds, 'fraction': f, 'failed': failed,
                                    'checks': {k: _brief(v) for k, v in ch.items()}}
    if tight:
        # 1.8.1 (I34): the marks drawn again on a tightened place, and the rounds
        rec.extra['marks_tightened'] = {'tight': dict(sorted(tight.items())), 'rounds': rounds34, 'fraction': f,
                                        'failed': failed, 'off_left': list(off)}
    return rec, failed, f, ps


class PlaceMemo:
    """1.7.1, the memo of one landmark's placement search for its I13 fallback (front_fallback, 1.7.0): the fallback
    scans the same places as the placement search before it (the same shape, centre, scales, body, obstacles and
    rings) with one test of the placement checks, I13 (nearest_edge_ok), which those checks ask first. place_glyph,
    given the memo, keeps per scan the candidate places it found inside the body and clear of the obstacles, in scan
    order, and how far it went, and `near` keeps the I13 verdict of every candidate it is asked about; a later scan of
    the same places reuses both (the places, the order and the verdicts are the same, so the outputs are those of a
    full scan) and scans as before only where the earlier one did not reach. One memo per landmark: the record's
    edges do not change while its glyph is placed."""

    def __init__(self, rec, node_set, tol, place_geom=None):
        self.rec, self.node_set, self.tol, self.place_geom = rec, node_set, tol, place_geom
        self.verdict = {}
        self.scans = {}
        self.keep = []          # the shape functions and obstacles of the scans, held so that no id is reused
        self.cur = None

    def near(self, g):
        k = self.cur
        if k is not None and k in self.verdict:
            return self.verdict[k]
        v = nearest_edge_ok(self.rec, g, self.node_set, tol=self.tol, place_geom=self.place_geom)[0]
        if k is not None:
            self.verdict[k] = v
        return v

    def key(self, shape_at, centre, scales, body, hard, step, margin, place=None):
        """The key of a scan's places (its record) and the key of their shapes (the I13 verdicts: a candidate's
        verdict depends on its polygon only, so a scan with other obstacles shares them). 1.8.1: a scan kept to the
        mark's place (MarkPlace) has its own record."""
        self.keep.append((shape_at, hard, place))
        gkey = (id(shape_at), tuple(float(x) for x in centre), float(step))
        skey = gkey + (tuple(float(x) for x in scales), tuple(float(x) for x in body), tuple(id(h) for h in hard),
                       float(margin))
        if place is not None:
            skey = skey + (('place', id(place)),)
        return skey, gkey


def place_glyph(shape_at, centre, scales, body, hard, ok_fn, max_r=420.0, step=12.0, margin=6.0, memo=None,
                place=None):
    """The nearest position around the warped centre where the glyph (shape_at(scale) centred at the origin) is
    inside the body, clear of the hard obstacles and passes ok_fn (front and side); shrink rounds over `scales`.
    Returns (polygon, scale, offset, round) or (None, ...). 1.7.1: with a PlaceMemo, a scan that ends without a place
    records its clear candidates (per round, by ring offset), and a later scan of the same places takes the recorded
    ones in their order instead of building and clearing them again (the same candidates: the same result).
    1.8.1: with a MarkPlace (`place`), only the positions that keep the mark on its place (and in its room) count, so
    that the glyph is drawn smaller on its place before it would leave it."""
    x0, y0, x1, y1 = body
    offs = ring_offsets(max_r, step)
    skey, old, new = None, {}, None
    reach = 0
    if memo is not None:
        skey, gkey = memo.key(shape_at, centre, scales, body, hard, step, margin, place)
        rec_ = memo.scans.get(skey)
        if rec_ is not None:
            old, reach = rec_['clear'], rec_['reach']
        new = {}
    hard_u = None
    if reach < len(offs):
        hard_u = unary_union([h for h in hard if h is not None and not h.is_empty]) if hard else None
        if hard_u is not None:
            shapely.prepare(hard_u)
    try:
        for rnd, sc in enumerate(scales):
            got = []
            # the clear places of this round that an earlier complete scan of the same places recorded, in order
            for j, g in old.get(rnd, []):
                if j >= len(offs):
                    break
                got.append((j, g))
                memo.cur = (gkey, float(sc), j)
                if ok_fn is not None and not ok_fn(g):
                    continue
                return g, sc, offs[j], rnd
            if reach < len(offs):
                base = shape_at(sc)
                bx0, by0, bx1, by1 = base.bounds
                for j in range(reach, len(offs)):
                    dx, dy = offs[j]
                    cx, cy = centre[0] + dx, centre[1] + dy
                    if bx0 + cx < x0 + margin or by0 + cy < y0 + margin or bx1 + cx > x1 - margin or \
                            by1 + cy > y1 - margin:
                        continue
                    g = affinity.translate(base, cx, cy)
                    if place is not None and not place.ok(g):
                        continue
                    if hard_u is not None and hard_u.intersects(g):
                        continue
                    if memo is not None:
                        got.append((j, g))
                        memo.cur = (gkey, float(sc), j)
                    if ok_fn is not None and not ok_fn(g):
                        continue
                    return g, sc, (dx, dy), rnd
            if new is not None:
                new[rnd] = got
        if memo is not None and len(offs) > reach:
            # a complete scan without a place: its clear candidates recorded for a later scan of the same places
            memo.scans[skey] = {'clear': new, 'reach': len(offs)}
        # 1.8.1 (I34): no ring position kept the glyph on its thing: the scales again with its centre on points of the
        # thing's image (core_offsets; a small thing's image lies between the 12 px rings)
        co = core_offsets(place, centre) if place is not None else []
        if co:
            if memo is not None:
                memo.cur = None             # no recorded verdicts for these candidates
            if hard_u is None and hard:
                hard_u = unary_union([h for h in hard if h is not None and not h.is_empty])
            for rnd, sc in enumerate(scales):
                base = shape_at(sc)
                bx0, by0, bx1, by1 = base.bounds
                for dx, dy in co:
                    cx, cy = centre[0] + dx, centre[1] + dy
                    if bx0 + cx < x0 + margin or by0 + cy < y0 + margin or bx1 + cx > x1 - margin or \
                            by1 + cy > y1 - margin:
                        continue
                    g = affinity.translate(base, cx, cy)
                    if not place.ok(g):
                        continue
                    if hard_u is not None and not hard_u.is_empty and hard_u.intersects(g):
                        continue
                    if ok_fn is not None and not ok_fn(g):
                        continue
                    return g, sc, (dx, dy), rnd
        return None, scales[-1] if scales else 1.0, (0.0, 0.0), len(scales)
    finally:
        if memo is not None:
            memo.cur = None


def front_fallback(rec, g, shape_at, centre, scales, body, hard, node_set, tol, place_geom=None, memo=None,
                   place=None):
    """1.7.0 (I13 before the cosmetic checks of a placement): a landmark that found no place keeping every check of its
    placement (its front I13, its side I3, its relations I11) is drawn at its warped centre (as before); when that
    place breaks I13 (the drawn edge nearest to it is not at its front, a blocking check), the nearest clear place that
    keeps I13 alone is taken instead. Returns (polygon, scale, offset, round) or None (the warped centre stays).
    1.7.1: with the landmark's PlaceMemo the scan reuses the places and I13 verdicts of the placement search."""
    def ok13(g_):
        if memo is not None:
            return memo.near(g_)
        return nearest_edge_ok(rec, g_, node_set, tol=tol, place_geom=place_geom)[0]
    if g is None or ok13(g):
        return None
    r = place_glyph(shape_at, centre, scales, body, hard, ok13, memo=memo, place=place)
    return r if r[0] is not None else None


def i10_scales(rec, scales, shape_at, true_m2, key, factor, keep=False):
    """I10 (C.4 "the enlargement never changes a size relation"): the scales whose glyph keeps the true
    footprint-area order with every footprint glyph drawn so far; when none does, the scale nearest to the requested
    one that does (beyond a cap or below a minimum scale when it must; recorded in i10_scaled). 1.8.1 (I34, `keep`: a
    mark kept on its thing): after those, the smaller scales of the list, for a mark that finds no place on its thing
    at the size I10 asks (I34 is blocking, I10 not: the size order then gives way, and I10 reports it)."""
    def more(out):
        return out + [sc for sc in scales if sc < out[-1] - 1e-12] if (keep and out) else out
    lo, hi = 0.0, float('inf')
    for k2, v in rec.extra.get('footprint_glyphs', {}).items():
        if true_m2 >= factor * v['true_m2']:
            lo = max(lo, v['page_px2'])
        elif v['true_m2'] >= factor * true_m2:
            hi = min(hi, v['page_px2'])
    if lo == 0.0 and hi == float('inf'):
        return scales
    ok = [sc for sc in scales if lo * 1.03 < shape_at(sc).area < hi / 1.03]
    if ok:
        return more(ok)
    grid = sorted(set([round(x, 3) for x in np.arange(0.2, 4.01, 0.02)] + list(scales)))
    feas = [sc for sc in grid if lo * 1.03 < shape_at(sc).area < hi / 1.03]
    if not feas:
        return scales
    best = min(feas, key=lambda sc: abs(sc - scales[0]))
    rec.extra.setdefault('i10_scaled', {})[key] = {'requested': scales[0], 'used': best,
                                                   'page_px2_bounds': [lo, hi if hi < float('inf') else None]}
    return more([best])


def shrink_scales(f, min_scale, factor=0.88):
    out = [f]
    while out[-1] * factor >= min_scale - 1e-9:
        out.append(out[-1] * factor)
    if out[-1] > min_scale + 1e-9:
        out.append(min_scale)
    return out


# ------------------------------------------------------------------------------------------------
# check data


class PlaceChecks:
    """I3 and I11 for the many places one glyph's placement search tries (place_glyph): the parts that do not depend on
    the glyph's place (the way at the front, its first stretch and the true side; the true relations to the glyphs
    placed before) are computed once, and again only when the record's edges or the placed glyphs change; per place
    only the page side and the page relations. I11 here: against every glyph placed before it (and the hub), the page
    signs of dx and dy equal the true ones whenever the true relation is clear (|true d| >= clear x distance)."""

    def __init__(self, L, rec, front, node_set, centre_world, clear, body=None):
        self.L, self.rec, self.front, self.node_set, self.clear = L, rec, front, node_set, clear
        self.cw = np.asarray(centre_world, float)
        self.body = body
        self._ref = self._rel = None

    def side(self, glyph_centre_page):
        L, rec = self.L, self.rec
        if getattr(L, 'hub_mode', None) == 'glyph' and L.lg.get('hub_key') in self.node_set and \
                L.lg['hub_key'] in rec.nodes:
            return _hub_side(L, rec, glyph_centre_page, self.cw)
        # the edges and their arrays by identity (kept referenced, so that no id is reused while cached)
        objs = [(e, e.get('polyline'), e.get('true_pts'), e.get('chain_nodes')) for e in rec.edges]
        sig = tuple(id(x) for o in objs for x in o)
        if self._ref is None or self._ref[0] != sig:
            self._ref = (sig, side_ref(L, rec, self.front, self.node_set, self.cw, body=self.body), objs)
        return side_info(L, rec, self.front, self.node_set, glyph_centre_page, self.cw, ref=self._ref[1])

    def keeps_side(self, glyph_centre_page):
        """I3 at a place: the glyph lies on the landmark's true side of the way at its front (or it has no side)."""
        si = self.side(glyph_centre_page)
        return si['true'] in (None, 0) or si['page'] == si['true']

    def relations(self, centre_p):
        centres = self.rec.extra['centres']
        sig = tuple((k, tuple(v['world']), tuple(v['page'])) for k, v in centres.items())
        if self._rel is None or self._rel[0] != sig:
            rows = []
            for k, v in centres.items():
                wa, pa = np.asarray(v['world'], float), np.asarray(v['page'], float)
                dw = self.cw - wa
                dist = float(np.hypot(*dw))
                if dist <= 0:
                    continue
                for dim in (0, 1):
                    if abs(dw[dim]) >= self.clear * dist:
                        rows.append((dim, pa[dim], np.sign(dw[dim])))
            self._rel = (sig, rows)
        cp = np.asarray(centre_p, float)
        return all(np.sign(cp[dim] - pa_d) == s for dim, pa_d, s in self._rel[1])


def room_place_ok(g, room_pg, pc, side=True):
    """The placement checks of a landmark inside a room drawn as one place (an enclosed plaza drawn as its outline, D.4,
    D.5): its glyph inside the drawn outline (`room_pg`, less its stroke) with its relations kept (I11), and (1.8.0
    round 4) on its true side of the way at its front (I3) as every other landmark's glyph; `side` False is the rule
    before round 4, taken only when no place inside the room keeps the side."""
    if not room_pg.contains(g):
        return False
    gc = np.array(g.centroid.coords[0])
    if side and not pc.keeps_side(gc):
        return False
    return pc.relations(gc)


def edges_at(rec, node_set):
    out = []
    for e in rec.edges:
        if e['u'] in node_set:
            out.append((e, True))
        if e['v'] in node_set:
            out.append((e, False))
    return out


def _edge_lines(rec):
    """The drawn edges as LineStrings, cached on the record while their polylines stay the same objects."""
    sig = tuple(id(e['polyline']) for e in rec.edges)
    c = getattr(rec, '_edge_lines_cache', None)
    if c is None or c[0] != sig:
        c = (sig, np.array([LineString(e['polyline']) for e in rec.edges], dtype=object))
        rec._edge_lines_cache = c
    return c[1]


def nearest_edge_ok(rec, glyph, node_set, tol=1.0, place_geom=None):
    """I13: the drawn edge nearest to the glyph is incident to its front (an incident edge within tol px of the
    nearest one counts: the level's tie_px, stand_radius_u on the page). A front whose place is drawn as a glyph of its
    own (place_geom: a square hub drawn as one glyph) is also met when that glyph is as near (engine rule)."""
    if not rec.edges:
        return False, None
    d = shapely.distance(glyph, _edge_lines(rec))
    k = int(np.argmin(d))
    dmin = float(d[k])
    ok = any((e['u'] in node_set or e['v'] in node_set) and d[i] <= dmin + tol for i, e in enumerate(rec.edges))
    if not ok and place_geom is not None and float(glyph.distance(place_geom)) <= dmin + tol:
        return True, 'hub glyph'
    return ok, rec.edges[k]['id']


def head_of(pts, d):
    """The first d (px) of a polyline."""
    pts = np.asarray(pts, float)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    k = int(np.searchsorted(cum, d))
    out = list(pts[:max(k, 1)])
    out.append(point_along(pts, d))
    return np.array(out)


def _hub_side(L, rec, glyph_centre_page, centre_world):
    """I3 for a landmark whose front is a square hub drawn as one glyph (one contracted place): around the hub, the
    side of the landmark against the hub line nearest to it in bearing, in the world (bearings from the hub's centre:
    the line's at the member it leaves from) and on the page (from the glyph's centre: the line's at its start on the
    glyph)."""
    hk = L.lg['hub_key']
    G = L.world.G
    cw = np.asarray(L.world.hub['centre_px'], float)
    cp = np.asarray(rec.nodes[hk], float)
    tl = math.atan2(*(np.asarray(centre_world, float) - cw)[::-1])
    pl_ = math.atan2(*(np.asarray(glyph_centre_page, float) - cp)[::-1])
    best = None
    for e, from_u in edges_at(rec, {hk}):
        cn = e['chain_nodes'] if from_u else e['chain_nodes'][::-1]
        pl = np.asarray(e['polyline'], float)
        st = pl[0] if from_u else pl[-1]
        ta = math.atan2(*(np.asarray(G.nodes[cn[0]]['p'], float) - cw)[::-1])
        pa = math.atan2(*(st - cp)[::-1])
        dt = (tl - ta + math.pi) % (2 * math.pi) - math.pi
        dp = (pl_ - pa + math.pi) % (2 * math.pi) - math.pi
        if best is None or abs(dt) < best[0]:
            best = (abs(dt), e['id'], dt, dp)
    if best is None:
        return {'true': None, 'page': None, 'way': None}
    return {'true': int(np.sign(best[2])), 'page': int(np.sign(best[3])), 'way': best[1],
            'front': L.world.nid.get(hk), 'note': 'around the hub glyph: against the hub line nearest in bearing'}


def landmark_body(world, en):
    """1.8.0 (round 2): a landmark's true body in capture px where its centre is measured (I3): a group's
    representative, else the union of its members' footprints."""
    ms = [en['rep']] if en.get('group') else en['members']
    gs = [g for m in ms for g in polys_of(world.C.items[m]['footprint_px'])]
    return unary_union(gs).buffer(0) if gs else None


def at_way_end(p0, q, centre, body):
    """1.8.0 (round 2, I3; 2.1 C: the side of a landmark beside its way): a landmark that stands at the END of its way
    lies on neither side of it: its centre lies past the front (behind the way's first stretch from p0, the front, to
    q) and the line of that stretch, continued past the front, passes within the landmark's half-width across that
    line of its centre (the way runs into the landmark's middle)."""
    if body is None or body.is_empty:
        return False
    p0 = np.asarray(p0, float)
    u = np.asarray(q, float) - p0
    n_ = float(np.hypot(*u))
    if n_ < 1e-9:
        return False
    u /= n_
    nv = np.array([-u[1], u[0]])
    c = np.asarray(centre, float) - p0
    if float(c @ u) >= 0.0:
        return False
    lat = [float((np.asarray(xy, float) - p0) @ nv) for g in polys_of(body) for xy in g.exterior.coords]
    return bool(lat) and abs(float(c @ nv)) <= 0.5 * (max(lat) - min(lat))


def side_ref(L, rec, front, node_set, centre_world, body=None):
    """The part of side_info that does not depend on the glyph's place: the way at the front (the drawn edge incident
    to the front's place whose chain starts at the front, else the nearest such edge; oriented away from the front),
    its first stretch on the page and in the world, and the true side; None when the front's place has no edge.
    1.8.0 (round 2): the true side 0 when the landmark (its true `body`) stands at the end of that way (at_way_end)."""
    best = None
    for e, from_u in edges_at(rec, node_set):
        pl = np.asarray(e['polyline'], float)
        tp = np.asarray(e['true_pts'], float)
        cn = e['chain_nodes']
        if not from_u:
            pl, tp, cn = pl[::-1], tp[::-1], cn[::-1]
        starts = cn[0] == front
        dw = LineString(tp).distance(Point(*centre_world))
        key = (0 if starts else 1, dw)
        if best is None or key < best[0]:
            best = (key, e, pl, tp)
    if best is None:
        return None
    _, e, pl, tp = best
    Lp = polyline_length(pl)
    Lt = polyline_length(tp)
    dq = min(60.0, 0.5 * Lp)
    qp = point_along(pl, dq)
    qt = point_along(tp, Lt * dq / max(Lp, 1e-9))
    s_true = side_sign(tp[0], qt, centre_world)
    end = bool(s_true) and at_way_end(tp[0], qt, centre_world, body)
    return e, pl, tp, Lp, Lt, dq, qp, (0 if end else s_true), end


_NO_REF = object()


def side_info(L, rec, front, node_set, glyph_centre_page, centre_world, footprint=None, ref=_NO_REF, body=None):
    """I3: the sign of the cross product against the drawn way at the landmark's front and against the same world
    way (side_ref; `ref` its result when the caller has it). A front in a square hub drawn as one glyph: around the
    glyph (_hub_side). `body`: the landmark's true body (an area's: its footprint), for at_way_end."""
    if getattr(L, 'hub_mode', None) == 'glyph' and L.lg.get('hub_key') in node_set and \
            L.lg['hub_key'] in rec.nodes:
        return _hub_side(L, rec, glyph_centre_page, centre_world)
    if ref is _NO_REF:
        ref = side_ref(L, rec, front, node_set, centre_world, body=body if body is not None else footprint)
    if ref is None:
        return {'true': None, 'page': None, 'way': None}
    e, pl, tp, Lp, Lt, dq, qp, s_true, end = ref
    s_page = side_sign(pl[0], qp, glyph_centre_page)
    out = {'true': s_true, 'page': s_page, 'way': e['id'], 'front': L.world.nid.get(front)}
    if end:
        out['note'] = 'the landmark stands at the end of its way (the way runs into it past the front): no side'
    if footprint is not None and Lt > 0:
        # an area whose way at the front runs into it lies on both sides of that way: no side to keep
        head = LineString(head_of(tp, max(Lt * dq / max(Lp, 1e-9), um(L.world.P, 'side_head_min_u') / L.world.mpp)))
        if head.length > 0 and head.intersection(footprint.buffer(0)).length >= 0.5 * head.length:
            out['true'] = 0
            out['note'] = 'the way at the front runs into the area: it lies on both sides'
    return out


def distortion_data(L, rec, W):
    """4.3 measures on the drawn record (after the page rotation): drawn places (G* nodes; at L4 the hub at its true
    centre, other branch sets at their representative), lines between them."""
    world = L.world
    lg = L.lg
    wpts, ppts = [], []
    keys = [m for m in sorted(lg['nodes']) if m >= 0]
    for m in keys:
        wpts.append(lg['nodes'][m])
        ppts.append(W(lg['nodes'][m])[0])
    et, ep = [], []
    for e in lg['edges']:
        et.append((lg['nodes'][e['u']], lg['nodes'][e['v']]))
        ep.append((W(lg['nodes'][e['u']])[0], W(lg['nodes'][e['v']])[0]))
    d = lay.distortion(wpts, ppts, et, ep, world.N, world.P['min_chord_frac'])
    return d


def warp_data(L, rec, W, extra_nodes_w):
    """W check data: fold (from make_warp), round trip of W at the drawn nodes (Newton) and through the scorer's
    piecewise form, its flipped triangles."""
    inp = L.inp
    q = L.body_quad()
    box = [float(q[:, 0].min()), float(q[:, 1].min()), float(q[:, 0].max()), float(q[:, 1].max())]
    pw = piecewise_export(W, inp, box, L.master, L.reader, extra=extra_nodes_w, pad_reader=40.0)
    if pw['flipped'] and getattr(L, 'w_release', False):
        # 1.7.0 (C.3, 6.2), the second pass: a flipped triangle of the scorer's form of a W that does not fold is a
        # sliver between a drawn node and a grid sample beside it: the samples within twice the gap of a node are left
        # out, up to export_node_gap_max_px (recorded)
        gap = 6.0
        while pw['flipped'] and gap * 2 <= L.P['export_node_gap_max_px']:
            gap *= 2
            pw2 = piecewise_export(W, inp, box, L.master, L.reader, extra=extra_nodes_w, extra_gap=gap, pad_reader=40.0)
            if pw2['flipped'] < pw['flipped']:
                pw = pw2
                pw['node_gap_reader_px'] = gap
    wp = np.asarray(extra_nodes_w, float)
    if len(wp):
        pg = W(wp)
        back = W.inv(pg)[0]
        rt_newton = float(np.max(np.hypot(*(back - wp).T)) * inp.mpp)
        nav_true = inp.pix_to_nav(wp)
        nav_pw = piecewise_page_to_world(pw, pg * rec.k)
        err = np.hypot(*(nav_pw - nav_true).T)
        rt_pw = float(np.nanmax(err)) if len(err) else 0.0
        if np.isnan(err).any():
            rt_pw = float('inf')
    else:
        # no drawn node (an empty level graph): no round trip to measure at the nodes
        rt_newton = rt_pw = 0.0
    return pw, {'round_trip_m_max': max(rt_newton, rt_pw), 'round_trip_newton_m_max': rt_newton,
                'round_trip_piecewise_m_max': rt_pw, 'piecewise_flipped': pw['flipped'],
                'piecewise_controls': len(pw['control_px'])}


def check_map(L, rec, W):
    """1.8.1 (I34): the map the check measures a mark with, for the placement: the scorer's piecewise form of W (the
    level's warp.json; warp_data, as the attempt exports it at its end), world capture px -> the page before its rotation
    (master px), so that a mark kept on its thing's image here is on it where I34 and the scorer read it (W itself can
    lie a few px off the piecewise form, more inside a small or thin image). A point outside every triangle goes
    through W. Returns (T, (nodes, pw, wd)): the export, to be reused at the attempt's end when its places are the same."""
    nodes = sorted(rec.nodes)
    pw, wd = warp_data(L, rec, W, [L.lg['nodes'][m] for m in nodes])
    R, rc = np.asarray(L.R, float), np.asarray(L.rc, float)
    inp = L.inp

    def T(pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        Q = piecewise_world_to_page(pw, inp.pix_to_nav(pts)) / rec.k
        bad = ~np.all(np.isfinite(Q), axis=1)
        if bad.any():
            Q[bad] = np.asarray(W(pts[bad]), float)
        return (Q - rc) @ R + rc                       # the page rotation undone: rotate_pts the other way
    return T, (nodes, pw, wd)


def warp_data_reused(L, rec, W, early):
    """warp_data at an attempt's end, the early export (check_map) reused when the drawn places are the same."""
    if early is not None and early[0] == sorted(rec.nodes):
        return early[1], early[2]
    return warp_data(L, rec, W, [L.lg['nodes'][m] for m in sorted(rec.nodes)])


def scale_spread(L, rec, W):
    """W px/m min / median / max over the body (central differences on a 10 u grid) and drawn px/m per way."""
    world = L.world
    N = world.N
    g = np.arange(0, N, um(world.P, 'spread_grid_u') / world.mpp)
    U, V = np.meshgrid(g, g)
    pts = np.stack([U.ravel(), V.ravel()], 1)
    h = um(world.P, 'spread_step_u') / world.mpp
    fx = (W(pts + [h, 0]) - W(pts - [h, 0])) / (2 * h)
    fy = (W(pts + [0, h]) - W(pts - [0, h])) / (2 * h)
    sc = np.sqrt(np.abs(fx[:, 0] * fy[:, 1] - fx[:, 1] * fy[:, 0])) / world.mpp
    per_way = {}
    for e in rec.edges:
        per_way[e['id']] = polyline_length(e['polyline']) / max(e['true_length_m'], 1e-9)
    vals = np.array(list(per_way.values())) if per_way else np.array([L.px_per_m_sim])
    return {'W_px_per_m': {'min': float(sc.min()), 'median': float(np.median(sc)), 'max': float(sc.max())},
            'drawn_px_per_m_per_way': {k: round(v, 4) for k, v in per_way.items()},
            'drawn_px_per_m_median': float(np.median(vals))}


def rotate_record(rec, R, rc):
    """Every recorded page coordinate is after the page rotation (C.3)."""
    if abs(R[0, 1]) < 1e-12:
        return
    for n in list(rec.nodes):
        rec.nodes[n] = rotate_pts([rec.nodes[n]], R, rc)[0]
    for e in rec.edges:
        e['polyline'] = rotate_pts(e['polyline'], R, rc)
    for k in list(rec.glyphs):
        rec.glyphs[k] = rotate_geom(rec.glyphs[k], R, rc)
    for lab in rec.labels:
        lab['poly'] = rotate_geom(lab['poly'], R, rc)
    for it in rec.items:
        if it.get('poly') is not None and not it.get('_rotated'):
            it['poly'] = rotate_geom(it['poly'], R, rc)
            it['_rotated'] = True
    for ex in rec.exits:
        ex['tip'] = rotate_pts([ex['tip']], R, rc)[0].tolist()
        if ex.get('poly') is not None:
            ex['poly'] = rotate_geom(ex['poly'], R, rc)
    for key in ('hub_island_page', ):
        if rec.extra.get(key) is not None:
            rec.extra[key] = rotate_geom(rec.extra[key], R, rc)
    rec.extra['junction_discs'] = [rotate_geom(g, R, rc) for g in rec.extra.get('junction_discs', [])]
    for k, v in rec.extra.get('nameable_others', {}).items():
        rec.extra['nameable_others'][k] = rotate_geom(v, R, rc)
    for k, v in rec.extra.get('centres', {}).items():
        v['page'] = rotate_pts([v['page']], R, rc)[0].tolist()
    for k, v in rec.extra.get('hub_corridors', {}).items():
        rec.extra['hub_corridors'][k] = rotate_geom(v, R, rc)
    for k, v in rec.extra.get('plaza_outline_lines', {}).items():
        rec.extra['plaza_outline_lines'][k] = [rotate_pts(pc, R, rc) for pc in v]
    for k, v in rec.extra.get('area_polys', {}).items():
        # the areas the L3/L4 area words stand on (I15, 1.5.1: rotated with the words)
        rec.extra['area_polys'][k] = rotate_geom(v, R, rc)
    for k, v in rec.extra.get('attach_to', {}).items():
        # 1.7.1: the leaders the leader words are measured from (I15)
        rec.extra['attach_to'][k] = rotate_geom(v, R, rc)
    for k, v in rec.extra.get('region_outlines', {}).items():
        # 1.8.0: the outline strokes of the regions drawn as their outlines (I15)
        rec.extra['region_outlines'][k] = rotate_geom(v, R, rc)
    for k, v in rec.extra.get('leader_words', {}).items():
        v['leader_px'] = np.round(rotate_pts(v['leader_px'], R, rc), 1).tolist()
    for k, v in (rec.extra.get('plaza_outlines') or {}).items():
        # 1.8.1: a room's drawn corners (georef plaza_outlines), as drawn (1.8.0 recorded them before the rotation)
        if isinstance(v, dict) and v.get('corners_page') is not None and not v.get('_rotated'):
            v['corners_page'] = np.round(rotate_pts(v['corners_page'], R, rc), 2).tolist()
            v['_rotated'] = True


# ------------------------------------------------------------------------------------------------
# the fraction search of 4.3


def search(L, attempt_fn, log):
    """Build the drawn record at each fraction (1, 0.75, ... 0) and check it (I1-I5, I9-I11, I17-I20, W); take the
    first that passes every check; else, among the attempts that pass I17 and W (else I17 alone, 1.7.0: else W alone,
    else all of them), the one with the fewest failures (ties: the larger fraction, then the first pass). The lines
    keep their real turns at every fraction (4.3 BENDS: a less distorted fraction, never more corners). 1.7.0 (C.3):
    when the attempt so taken folds W, the fractions are tried once more with the release of a folding TPS
    (L.w_release, make_warp), and the choice is made again over both passes; every attempt is recorded. 1.7.1: the
    layout checks are search_checks(level) (at L3 and L4 also I6 and I16, the required names); when no attempt of
    either pass is fold-free the level keeps its W failure and records why (release_pass). 1.8.0: at a level drawn as a
    subgraph (L3), when no attempt of these passes is fold-free and the stretches were lengthened (_min_stretch), the
    fractions are tried again without the lengthening, first without and then with the release (passes 3 and 4), and
    the choice is made over all passes. 1.8.0 (round 2; 2.1: L2 is out of scale): L2 never takes fraction 0 (the
    similarity itself) and I25 is one of its search checks; when no fraction above 0 passes every search check, the
    fractions are tried with the release as well when one of them folds W, and the one taken is the attempt with the
    fewest failed definition checks (W, I1, I2, I3, I5, I25), then the fewest failed gate checks (I4, I17), then the
    fewest failures, then the larger fraction (recorded)."""
    world, P = L.world, L.P
    attempts = []
    tried = []
    out_of_scale = L.lv == 'L2'
    subset = search_checks(L.lv) + (['I25'] if out_of_scale else [])
    fractions = [f for f in P['layout_fractions'] if f > 0] if out_of_scale else list(P['layout_fractions'])
    pin = (P.get('layout_fraction_pin') or {}).get(L.lv)
    if pin is not None:
        # 1.8.1 (a recorded switch): a redraw that keeps a drawn map's layout tries only the fraction it took
        fractions = [pin]
        log('%s: the layout fraction pinned at %s (layout_fraction_pin)' % (L.lv, pin))
    names = {1: '', 2: 'second pass (release), ', 3: 'third pass (no lengthening), ',
             4: 'fourth pass (no lengthening, release), '}
    DEF = ('W', 'I1', 'I2', 'I3', 'I5', 'I25')
    GATE = ('I4', 'I17')

    def run_pass(release, ps):
        L.w_release = release
        L.no_stretch = ps >= 3
        for f in fractions:
            rec = attempt_fn(L, f)
            ch = run_checks(world, rec, L.lv, P, subset=subset)
            failed = [k for k, v in ch.items() if not v['pass']]
            at = {'fraction': f, 'failed': failed, 'warp': rec.extra.get('warp_kind'),
                  'distortion': rec.extra.get('distortion'),
                  'checks': {k: _brief(v) for k, v in ch.items()}}
            if L.lg.get('subgraph'):
                at['stretch_moves'] = int(getattr(L, 'stretch_moves', 0))
            if ps > 1:
                at['pass'] = ps
            if release:
                at['released'] = (rec.extra.get('tps') or {}).get('released')
                if (rec.extra.get('tps') or {}).get('release_failed'):
                    at['release_failed'] = rec.extra['tps']['release_failed']
            attempts.append(at)
            log('%s: %sfraction %.3f -> %s' % (L.lv, names[ps], f,
                                              'all search checks pass' if not failed else 'failed ' +
                                              ', '.join(failed)))
            tried.append((rec, failed, f, ps))
            if not failed:
                return

    def choose():
        # 1.8.1: an attempt that fails a blocking check (BLOCKING: I2, I31) is never taken
        ok_b = [t for t in tried if not set(BLOCKING) & set(t[1])]
        if not ok_b:
            return None, None
        pool = [t for t in ok_b if not t[1]]
        if pool:
            return pool[0], 'every search check passes'
        if out_of_scale:
            best = min(ok_b, key=lambda t: (sum(1 for k in t[1] if k in DEF), sum(1 for k in t[1] if k in GATE),
                                            len(t[1]), -t[2], t[3]))
            return best, ('no fraction above 0 passes every search check (L2 is out of scale, never fraction 0): the '
                          'fewest failed definition checks (W, I1, I2, I3, I5, I25), then gate checks (I4, I17), then '
                          'failures, then the larger fraction')
        for need, why in ((('I17', 'W'), 'the fewest failures among the attempts that pass I17 and W'),
                          (('I17',), 'the fewest failures among the attempts that pass I17 (none passes W)'),
                          (('W',), 'the fewest failures among the attempts that pass W (none passes I17)'),
                          ((), 'the fewest failures (none passes I17 or W)')):
            pool = [t for t in ok_b if not set(need) & set(t[1])]
            if pool:
                return min(pool, key=lambda t: (len(t[1]), -t[2], t[3])), why
        return None, None

    run_pass(False, 1)
    chosen, rule = choose()
    failed = chosen[1] if chosen is not None else list(BLOCKING)
    release_pass = None
    folds = chosen is None or 'W' in failed or (out_of_scale and failed and any('W' in t[1] for t in tried))
    if folds and P['fold_release_rounds'] > 0:
        log('%s: %s: second pass with the release of a folding TPS (C.3)'
            % (L.lv, 'no attempt keeps the blocking checks (%s)' % ', '.join(BLOCKING) if chosen is None else
               'the attempt taken folds W' if 'W' in failed else
               'no fraction above 0 passes every search check and one folds W'))
        n1 = len(attempts)
        run_pass(True, 2)
        chosen, rule = choose()
        failed = chosen[1] if chosen is not None else list(BLOCKING)
        if chosen is not None:
            rule += ' (over both passes)'
        if chosen is not None and 'W' in failed:
            # 1.7.1: no attempt of either pass is fold-free: the level keeps its W failure; why, per fraction of the
            # second pass
            release_pass = {'w_fold_free': False,
                            'fractions': [{'fraction': a['fraction'], 'why': _release_why(a)} for a in attempts[n1:]]}
            log('%s: the release pass found no fold-free W (recorded)' % L.lv)
    if (chosen is None or 'W' in failed) and L.lg.get('subgraph') and any(a.get('stretch_moves') for a in attempts):
        # 1.8.0: the lengthened stretches fold W at every fraction: the fractions again without the lengthening
        log('%s: no fold-free W with the stretches lengthened: the fractions again without the lengthening' % L.lv)
        run_pass(False, 3)
        chosen, rule = choose()
        failed = chosen[1] if chosen is not None else list(BLOCKING)
        if (chosen is None or 'W' in failed) and P['fold_release_rounds'] > 0:
            run_pass(True, 4)
            chosen, rule = choose()
            failed = chosen[1] if chosen is not None else list(BLOCKING)
        if chosen is not None:
            rule += ' (over all passes)'
            if 'W' not in failed:
                release_pass = None
    if chosen is None:
        # 1.8.1: no attempt keeps the blocking checks: the level is not drawn
        bad = {}
        for t in tried:
            for k in t[1]:
                if k in BLOCKING:
                    bad.setdefault(k, []).append(t[2])
        where = sorted({str(x) for a in attempts for k in BLOCKING
                        for x in (((a.get('checks') or {}).get(k) or {}).get('bad_detail') or
                                  ((a.get('checks') or {}).get(k) or {}).get('bad') or [])})
        raise BlockingFailure('%s: no layout attempt keeps the blocking check%s %s (1.8.1); failed at the fractions %s; '
                              'at %s' % (L.lv, 's' if len(bad) > 1 else '', ', '.join(sorted(bad)),
                                         '; '.join('%s: %s' % (k, ', '.join('%g' % x for x in v))
                                                   for k, v in sorted(bad.items())), ', '.join(where) or '?'))
    # 1.8.1 (I33): the attempt taken is drawn again while two marks of things apart in the world overlap
    chosen = keep_marks_apart(L, attempt_fn, chosen, subset, log)
    rec, failed, f, ps = chosen
    # 1.8.1 (I34, blocking on the attempt taken): every mark on its thing and in its room; the placement keeps it
    # (MarkPlace: on its thing, smaller down to the readable size), and when it cannot the level is not drawn
    from .checks import I34 as _I34
    r34 = _I34(world, rec, L.lv, P)
    rec.extra['marks_on_thing'] = {'pass': bool(r34['pass']), 'marks': r34.get('marks'), 'rows': r34.get('rows', [])}
    if not r34['pass']:
        log('%s: marks off their things (I34): %s' % (L.lv, '; '.join(r34.get('bad_detail') or r34.get('bad') or [])))
        if P.get('I34_blocking', True):
            raise BlockingFailure('%s: a mark stays off its thing or out of its room (I34, 1.8.1) at the attempt taken '
                                  '(fraction %s): %s' % (L.lv, f, '; '.join(r34.get('bad_detail') or [])))
    L.w_release = False
    L.no_stretch = False
    if failed:
        log('%s: no fraction passes every search check: fraction %s taken (%s)' % (L.lv, f, rule))
    rec.attempts = attempts
    rec.extra['fraction'] = f
    rec.extra['search_flagged'] = bool(failed)
    rec.extra['search_failed'] = failed
    rec.extra['search_rule'] = rule
    if ps >= 2:
        rec.extra['search_pass'] = ps        # 2: the release; 1.8.0: 3, 4 without the lengthening
    rec.extra['search_checks'] = list(subset)
    if release_pass is not None:
        rec.extra['release_pass'] = release_pass
    return rec


def _release_why(at):
    """1.7.1: why a second-pass attempt gave no fold-free W (the georef's release_pass)."""
    rf = at.get('release_failed')
    if rf:
        return rf['why']
    w = at['checks'].get('W', {})
    if w.get('pass'):
        return 'W passes'
    return '%s; W fails: fold_free %s, round trip %s m, flipped triangles %s' % (
        'released' if at.get('released') else 'no release (the TPS itself is fold-free)', w.get('fold_free'),
        w.get('round_trip_m_max'), w.get('piecewise_flipped'))


def _brief(v):
    out = {'pass': v.get('pass')}
    for k, x in v.items():
        if k in ('pass', 'rows', 'glyphs', 'measures', 'limits'):
            continue
        if isinstance(x, (int, float, str, bool)) or x is None:
            out[k] = x
        elif isinstance(x, list) and len(x) <= 12:
            out[k] = x
    if 'measures' in v:
        out['measures'] = {k: round(x, 4) if isinstance(x, float) else x for k, x in v['measures'].items()}
    return out
