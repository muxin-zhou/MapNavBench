"""1.8.1 (clean round, for the map text's binding): what a level inks that a walker cannot cross, and the insides of the
rooms, the hub and the areas it draws, from the drawing itself, in page master px after the page's rotation. The
runner writes it into each level's marks file (mapladder_marks, version 2) in the picture's pixels.

A polygon is [exterior, hole, hole, ...], each ring a closed list of [x, y] (its first point repeated at its end).

- barriers: [{id, kind (wall, fence, water, building, room outline, hub outline, box), of (the room, the hub or the
  landmark it outlines, else None), rings_px (polygons: the ink as drawn, with its holes; a gap in the ink stays a gap),
  ink (hex: the colour its pixels are drawn in; None where the picture's own colours are drawn: L2's illustrated
  models, which the runner reads off the picture), width_px (the stroke's width, master px; None for a fill),
  drawn_as}]. L3 and L4: the ink of each room's outline, of the hub's and of each landmark's box as the stroke engine
  drew it (its wobble, its overshoot, its second pass: the label raster render.TEE fills beside the page), the hub's
  cut where its ways meet it. L2: its walls (the wall role's lines), its models and boxes, its water. L1: the wall,
  fence, building and water roles as filled. L0 (the real view with L1's lines): the lines along the walls' and
  fences' edges and the buildings' rims.
- open_areas: [{id (the room's plaza id, 'hub', or the area's id), kind (room, hub, square, area), drawn_as (floor,
  outline, fill), polygon_px (one polygon: the inside as drawn), openings_px (segments [[x0, y0], [x1, y1]] across
  each doorway, outline gap or way's way in), ink, width_px}].
- covers: [{id, kind, of, rings_px}]: L2's items painted after the paths that lie over a drawn way's line (an exit's
  box, the hub's island), where the picture hides the way's ink.
- not_recorded: [{id, kind, of, ink, reason}]: what the level draws that the record does not hold.
"""
import cv2
import numpy as np
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import unary_union

from . import plazas as PZ
from . import roles as RL
from . import words as WD
from .roles import R_CODE

INK_L1 = {'fence': '#e08a3c', 'blue': '#9cc9e8', 'bldg': '#7b7b7b', 'bldg_rim_l0': '#3c3c3c'}
INK_L2 = {'wall': '#8f8d86', 'blue': '#a8d4ef', 'box': '#fdf6e6'}      # level2.COL: a flat box's fill under its rim
SIMPLIFY_PX = 0.6
MIN_AREA_PX = 4.0
COVER_MIN_PX = 6.0


def _closed(P, nd=2):
    P = np.round(np.asarray(P, float), nd)
    if len(P) and not np.allclose(P[0], P[-1]):
        P = np.vstack([P, P[:1]])
    return P.tolist()


def poly_rings(g, nd=2):
    """A shapely polygon as [exterior, hole, ...] (closed rings)."""
    return [_closed(g.exterior.coords, nd)] + [_closed(h.coords, nd) for h in g.interiors]


def polygons(g, nd=2, simplify=SIMPLIFY_PX, min_area=MIN_AREA_PX):
    """The polygons of a geometry, each [exterior, hole, ...], the largest first."""
    if g is None or g.is_empty:
        return []
    if simplify:
        g = g.simplify(simplify, preserve_topology=True)
    ps = [q for q in getattr(g, 'geoms', [g]) if q.geom_type == 'Polygon' and q.area >= min_area]
    ps.sort(key=lambda q: (-q.area, round(q.bounds[1], 1), round(q.bounds[0], 1)))
    return [poly_rings(q, nd) for q in ps]


def mask_polys(mask, shift=0.0):
    """The pieces of a boolean raster as polygons with holes, along the pixels' edges (pixel (x, y) the square of side
    1 about (x + shift, y + shift))."""
    m = np.ascontiguousarray(np.asarray(mask).astype(np.uint8))
    if not m.any():
        return []
    cs, hier = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None:
        return []
    hier = hier[0]
    out = []
    for i, c in enumerate(cs):
        if hier[i][3] != -1:
            continue                                   # a hole: taken with its outer contour
        outer = c[:, 0, :].astype(float) + shift
        g = (Polygon(outer).buffer(0) if len(outer) >= 3 else
             LineString(np.vstack([outer, outer]) if len(outer) == 1 else outer))
        g = g.buffer(0.5, join_style=2, cap_style=3)
        j = hier[i][2]
        while j != -1:
            h = cs[j][:, 0, :].astype(float) + shift
            if len(h) >= 3:
                hole = Polygon(h).buffer(0).buffer(-0.5, join_style=2)
                if not hole.is_empty:
                    g = g.difference(hole)
            j = hier[j][0]
        if not g.is_empty:
            out.append(g)
    return out


def label_polys(lab, value):
    """The ink of one label of a label raster (render.TEE), as polygons [exterior, hole, ...] (master px)."""
    m = lab == value
    if not m.any():
        return []
    ys, xs = np.nonzero(m)
    y0, y1, x0, x1 = max(int(ys.min()) - 2, 0), int(ys.max()) + 3, max(int(xs.min()) - 2, 0), int(xs.max()) + 3
    gs = mask_polys(m[y0:y1, x0:x1])
    from shapely import affinity
    g = unary_union([affinity.translate(q, x0, y0) for q in gs]) if gs else None
    return polygons(g)


def _map_geom(g, T, step=None):
    """A polygon (with holes) through a map of points: its vertices (a similarity), or densified every `step` px."""
    out = []
    for p in getattr(g, 'geoms', [g]):
        if p.geom_type != 'Polygon' or p.is_empty:
            continue
        f = (lambda r: T(np.asarray(r, float))) if step is None else (lambda r: T(_densify(r, step)))
        q = Polygon(f(p.exterior.coords), [f(h.coords) for h in p.interiors]).buffer(0)
        if not q.is_empty:
            out.append(q)
    return unary_union(out) if out else None


def _densify(ring, step):
    P = np.asarray(ring, float)
    o = []
    for a, b in zip(P[:-1], P[1:]):
        n = max(1, int(np.hypot(*(b - a)) / step))
        o += [a + (b - a) * i / n for i in range(n)]
    o.append(P[-1])
    return np.asarray(o, float)


def _seg(a, b, nd=2):
    return [[round(float(a[0]), nd), round(float(a[1]), nd)], [round(float(b[0]), nd), round(float(b[1]), nd)]]


def gaps(ring_pts, pieces):
    """The gaps of an outline drawn as pieces along a closed ring: a segment across each stretch of the ring that no
    piece covers."""
    R = np.asarray(ring_pts, float)
    if not np.allclose(R[0], R[-1]):
        R = np.vstack([R, R[:1]])
    ring = LineString(R)
    Lr = ring.length
    if Lr <= 0:
        return []
    segs = []
    for pc in pieces:
        pc = np.asarray(pc, float)
        if len(pc) < 2:
            continue
        ln = LineString(pc).length
        if ln >= Lr - 1.0:
            return []
        a, b = ring.project(Point(*pc[0])), ring.project(Point(*pc[-1]))
        fw, bw = (b - a) % Lr, (a - b) % Lr
        a, span = (a, fw) if abs(fw - ln) <= abs(bw - ln) else (b, bw)
        if a + span <= Lr:
            segs.append((a, a + span))
        else:
            segs += [(a, Lr), (0.0, a + span - Lr)]
    segs.sort()
    merged = []
    for a, b in segs:
        if merged and a <= merged[-1][1] + 1e-6:
            merged[-1] = (merged[-1][0], max(merged[-1][1], b))
        else:
            merged.append((a, b))
    if not merged:
        return []
    out = []
    for (a0, b0), (a1, b1) in zip(merged, merged[1:] + [(merged[0][0] + Lr, merged[0][1] + Lr)]):
        if a1 - b0 > 1e-6:
            p, q = ring.interpolate(b0 % Lr), ring.interpolate(a1 % Lr if a1 < Lr else a1 - Lr)
            out.append(_seg((p.x, p.y), (q.x, q.y)))
    return out


def _openings(world, T, z):
    """The openings of an enclosed plaza as the floor plans draw them (the opening role's pieces at its outline): a
    segment along each, across the doorway, through the level's map T."""
    out = []
    poly = z['poly_px']
    for pc in PZ.opening_pieces(world) or []:
        c, ax, w = np.asarray(pc['centre_px'], float), np.asarray(pc['axis'], float), float(pc['width_px'])
        if w < 1.0 or poly.distance(Point(*c)) > float(pc.get('depth_px') or 0.0) + 3.0:
            continue
        a, b = T(np.array([c - ax * w / 2.0, c + ax * w / 2.0]))
        out.append(_seg(a, b))
    return out


def _T(rec):
    W = rec.warp
    return lambda p: np.atleast_2d(np.asarray(W(np.atleast_2d(np.asarray(p, float))), float))


def hub_cut(band_polys, centre, ends, width):
    """The hub's band cut where its ways meet it: a wedge about the centre at each way's end, as wide as the stroke
    and 2 px more each side. Returns (the cut band, the openings: a segment across the band at each way)."""
    band = unary_union([Polygon(p[0], p[1:]).buffer(0) for p in band_polys]) if band_polys else None
    if band is None or band.is_empty:
        return None, []
    c = np.asarray(centre, float)
    x0, y0, x1, y1 = band.bounds
    R = float(max(np.hypot(x - c[0], y - c[1]) for x in (x0, x1) for y in (y0, y1))) + 4.0 * width + 10.0
    wedges, opens = [], []
    for q in ends:
        q = np.asarray(q, float)
        r = float(np.hypot(*(q - c)))
        if r < 1e-6:
            continue
        half = (width / 2.0 + 2.0) / max(r, 1.0)
        a0 = float(np.arctan2(q[1] - c[1], q[0] - c[0]))
        ts = np.linspace(a0 - half, a0 + half, 9)
        wedges.append(Polygon(np.vstack([c, c + R * np.c_[np.cos(ts), np.sin(ts)]])))
        u = (q - c) / r
        opens.append(_seg(q - u * 1.5 * width, q + u * 0.5 * width))
    cut = band.difference(unary_union(wedges)) if wedges else band
    return cut, opens


def ink_record(world, rec, lv, P):
    T = _T(rec)
    bars, opens, covers, missing = [], [], [], []
    items = list(getattr(rec, 'items', []) or [])
    n_of = {}

    def nid(kind):
        n_of[kind] = n_of.get(kind, 0) + 1
        return '%s_%d' % (kind.replace(' ', '_'), n_of[kind])

    def bar(kind, of, polys, ink, width, drawn_as):
        if polys:
            bars.append({'id': nid(kind), 'kind': kind, 'of': of, 'rings_px': polys, 'ink': ink,
                         'width_px': None if width is None else round(float(width), 2), 'drawn_as': drawn_as})

    def miss(kind, of, ink, reason):
        missing.append({'id': nid('not_recorded_' + kind), 'kind': kind, 'of': of, 'ink': ink, 'reason': reason})

    role = world.surf.role
    l0_lines = lv == 'L0' and (P.get('L0_form') == 'l1_over_real' or bool(rec.extra.get('draws_ways')))
    if lv == 'L0' and not l0_lines:
        miss('wall', None, None, 'L0 is the real view: its walls and fences are the photograph\'s, not drawn')
    if lv == 'L0' and l0_lines:
        # L0 (1.8.0): L1's lines along the walls' and fences' edges (3 px), and the buildings' rims (4 px)
        wm = np.isin(role, [R_CODE[RL.FENCE], R_CODE[RL.WALL]]).astype(np.uint8)
        cs, _ = cv2.findContours(wm, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        lines = {'wall': [], 'fence': []}
        for c in cs:
            if len(c) < 2:
                continue
            pts = c[:, 0, :]
            vals = role[np.clip(pts[:, 1], 0, role.shape[0] - 1), np.clip(pts[:, 0], 0, role.shape[1] - 1)]
            kind = 'wall' if int((vals == R_CODE[RL.WALL]).sum()) * 2 >= len(vals) else 'fence'
            pp = T(pts.astype(float))
            lines[kind].append(LineString(np.vstack([pp, pp[:1]])).buffer(1.5, cap_style=1, join_style=1))
        for kind in ('wall', 'fence'):
            for g in sorted(lines[kind], key=lambda q: (round(q.bounds[1], 1), round(q.bounds[0], 1))):
                bar(kind, None, polygons(g), INK_L1['fence'], 3.0, 'a line along its edge')
        from .params import um
        bm = world.surf.building.astype(np.uint8)
        cs, _ = cv2.findContours(bm, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            if cv2.contourArea(c) * world.mpp ** 2 < um(world.P, 'contour_min_u2'):
                continue
            pp = T(c[:, 0, :].astype(float))
            g = LineString(np.vstack([pp, pp[:1]])).buffer(2.0, cap_style=1, join_style=1)
            bar('building', None, polygons(g), INK_L1['bldg_rim_l0'], 4.0, 'its rim')
    elif lv == 'L1':
        # L1: the roles filled (one capture pixel, s page px square)
        for kind, code, ink in (('wall', R_CODE[RL.WALL], INK_L1['fence']),
                                ('fence', R_CODE[RL.FENCE], INK_L1['fence']),
                                ('building', R_CODE[RL.BUILDING], INK_L1['bldg']),
                                ('water', R_CODE[RL.WATER], INK_L1['blue'])):
            for g in mask_polys(role == code, shift=0.5):
                bar(kind, None, polygons(_map_geom(g, T)), ink, None, 'fill')
    elif lv == 'L2':
        # a building's `of` is the landmark it stands for, else none (a context building's source is a capture id)
        named = {it.get('source') for it in items if it['kind'] in ('landmark', 'lot', 'icon', 'marker')
                 and isinstance(it.get('source'), str)}
        for it in items:
            k, src, g = it['kind'], it.get('source'), it.get('poly')
            if g is None or g.is_empty:
                continue
            if k == 'wall':
                bar('wall', None, polygons(g), it.get('ink') or INK_L2['wall'], it.get('width'),
                    'a line along the wall role')
            elif k == 'building':
                bar('building', src if src in named else None, polygons(g, simplify=0), None, None,
                    'an illustrated model')
            elif k == 'landmark' and isinstance(src, str):
                # a flat labelled box (D.3) is its fill within a thin rim (the item's ink): its pixels hold the fill
                bar('box', src, polygons(g, simplify=0), INK_L2['box'] if it.get('form') == WD.FORM_BOX
                    else it.get('ink'), it.get('width'), str(it.get('step') or 'box'))
            elif k == 'area' and isinstance(src, str) and src.startswith('water'):
                bar('water', src, polygons(g), it.get('ink') or INK_L2['blue'], None, 'fill with its rim')
        # covers: an exit's box and the hub's island are painted after the paths (level2.render)
        lines = [LineString(np.asarray(e['polyline'], float)) for e in rec.edges
                 if not e.get('floor') and len(e['polyline']) >= 2]
        for it in items:
            if it['kind'] not in ('exit', 'hub') or it.get('poly') is None or it['poly'].is_empty:
                continue
            if any(ln.intersection(it['poly']).length >= COVER_MIN_PX for ln in lines):
                covers.append({'id': 'cover_%d' % (len(covers) + 1), 'kind': it['kind'],
                               'of': it.get('source') if isinstance(it.get('source'), str) else None,
                               'rings_px': polygons(it['poly'], simplify=0)})
    else:
        drawn = rec.extra.get('ink_drawn') or {}
        ink_of = {}
        for it in items:
            if it.get('ink') and isinstance(it.get('source'), str):
                ink_of.setdefault((it['kind'], it['source']), it['ink'])
        width = next((it.get('width') for it in items if it['kind'] == 'way'), None)
        hub_it = next((it for it in items if it['kind'] == 'hub'), None)
        lo = getattr(rec, 'level_obj', None)
        hk = lo.lg.get('hub_key') if lo is not None else None
        for (kind, id_), polys in sorted(drawn.items(), key=lambda kv: (kv[0][0], str(kv[0][1]))):
            if kind == 'room outline':
                bar('room outline', id_, polys, ink_of.get(('plaza_outline', id_)), width,
                    'a stroke with its gaps open')
            elif kind == 'box':
                bar('box', id_, polys, ink_of.get(('landmark', id_)) or ink_of.get(('lot', id_)), width,
                    'the box as drawn')
            elif kind == 'hub outline' and hub_it is not None and 'hub' in rec.glyphs:
                c = np.asarray(rec.glyphs['hub'].centroid.coords[0], float)
                ends = [np.asarray(e['polyline'][j], float) for e in rec.edges
                        for tag, j in (('u', 0), ('v', -1)) if hk is not None and e[tag] == hk]
                wd = float(hub_it.get('width') or width or 7.0)
                cut, ops = hub_cut(polys, c, ends, wd)
                bar('hub outline', 'hub', polygons(cut, simplify=0), hub_it.get('ink'), hub_it.get('width'),
                    'its outline as drawn, cut where its ways meet it')
                inside = rec.extra.get('hub_island_page')
                ps = polygons(inside, simplify=0.5) if inside is not None else []
                if ps:
                    opens.append({'id': 'hub', 'kind': 'hub', 'drawn_as': 'outline', 'polygon_px': ps[0],
                                  'openings_px': ops, 'ink': hub_it.get('ink'), 'width_px': hub_it.get('width')})
        if not drawn:
            miss('room outline', None, None, 'no ink of this level was recorded (no label raster)')
    # rooms (the enclosed plazas) as the level draws them
    recs = {z['id']: z for z in getattr(world, 'plaza_recs', []) or [] if z.get('kind') == PZ.KIND_ENCLOSED}
    if lv in ('L0', 'L1', 'L2'):
        for rid, z in sorted(recs.items()):
            ps = polygons(_map_geom(z['poly_px'], T, step=None if lv != 'L2' else 4.0), simplify=0.5)
            if ps:
                opens.append({'id': rid, 'kind': 'room', 'drawn_as': 'floor', 'polygon_px': ps[0],
                              'openings_px': _openings(world, T, z), 'ink': None, 'width_px': None})
    else:
        po = rec.extra.get('plaza_outlines') or {}
        pl = rec.extra.get('plaza_outline_lines') or {}
        width = next((it.get('width') for it in items if it['kind'] == 'way'), None)
        for rid in sorted(po):
            v = po[rid] if isinstance(po[rid], dict) else {}
            cp = v.get('corners_page')
            if cp is None or len(cp) < 3:
                miss('room outline', rid, None, 'its drawn corners are not recorded')
                continue
            cp = np.asarray(cp, float)
            opens.append({'id': rid, 'kind': 'room', 'drawn_as': 'outline', 'polygon_px': [_closed(cp)],
                          'openings_px': gaps(cp, pl.get(rid) or []), 'ink': None, 'width_px': width})
    # the hub at L0 to L2, the areas at L0 to L2 (L3 and L4 write an area's word only)
    for it in items:
        k, src, g = it['kind'], it.get('source'), it.get('poly')
        if g is None or g.is_empty or not isinstance(src, str) or lv not in ('L0', 'L1', 'L2'):
            continue
        if k == 'hub':
            ps = polygons(g, simplify=0.5)
            if ps:
                opens.append({'id': 'hub', 'kind': 'hub', 'drawn_as': 'outline' if lv == 'L0' else 'fill',
                              'polygon_px': ps[0], 'openings_px': [], 'ink': it.get('ink'),
                              'width_px': it.get('width')})
        elif k == 'area':
            for j, q in enumerate(polygons(g, simplify=0.5)):
                opens.append({'id': src if j == 0 else '%s#%d' % (src, j + 1),
                              'kind': 'square' if src.startswith('square') else 'area',
                              'drawn_as': 'outline' if lv == 'L0' else 'fill', 'polygon_px': q, 'openings_px': [],
                              'ink': it.get('ink'), 'width_px': it.get('width')})
    return {'frame': 'page master px after the page rotation', 'barriers': bars, 'open_areas': opens,
            'covers': covers, 'not_recorded': missing}
