"""L2, the schematic map drawn as an illustrated park map (D.3): the attempt at one layout fraction (the drawn record)
and the renderer (clean vector, stroke_wobble_px 0)."""
import math
import re

import cv2
import numpy as np
from PIL import Image, ImageDraw
from scipy import ndimage as ndi
from shapely import affinity
from shapely.geometry import LineString, Point, Polygon, box as sbox
from shapely.ops import unary_union

from . import checks as CK
from . import exitwords as EW
from . import glyphs as GL
from . import plazas as PZ
from .landmarks import flat_form
from . import graph as GR
from . import params as PM
from . import roles as RL
from . import schem as S
from . import words as WD
from .record import covered_nodes, label_table
from .render import Occupancy, make_room, place_box, text_size
from .roles import R_CODE
from .spec import nav, poly_world
from .util import polyline_length
from .params import um

HEX = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
LEGEND_FOOT = 110      # page px under the legend panel: the note "Illustrated park map" (D.3)
COL = {'page': '#f6efd9', 'banner': '#3d4b35', 'body': '#8fc470', 'grass_large': '#b7d77f', 'grass': '#7dbb57',
       'paved': '#e7dab8', 'blue': '#a8d4ef', 'blue_rim': '#6fa9cf', 'road': '#b9b7b0', 'road_rim': '#8f8d86',
       'path': '#f1e3c2', 'path_rim': '#d8c49a', 'lot': '#a7a7a2', 'lot_rim': '#7d7d78', 'marker': '#c0392b',
       'pill': '#fffaf0', 'pill_rim': '#9c8a64', 'text': '#2b2b2b', 'ribbon': '#4f8a3a', 'hub_banner': '#7a2e22',
       'icon': '#2f6db5', 'ruler': '#d9b77e', 'ruler_rim': '#8a6236', 'exit': '#ffffff', 'exit_rim': '#5a5a5a',
       'zebra': '#ffffff', 'centre_line': '#ecebe6', 'closed': '#dccfb2', 'closed_rim': '#9c8a64', 'wall': '#8f8d86',
       # 1.6.0 (D.3): a landmark whose role is not building, a flat labelled box in a light tint with its glyph
       'box': '#fdf6e6', 'box_rim': '#8a7a5a', 'glyph': '#6b5f4b'}
# roof families of G.2 drawn as the nearest pair of a small palette (roof, wall)
ROOFS = {'terracotta': ('#c4673f', '#ecd9c4'), 'slate': ('#6a7480', '#dcdcd8'), 'olive': ('#7f8a4a', '#e6e2cc'),
         'beige': ('#d8c59a', '#f3ead6'), 'brown': ('#8b5e3c', '#eadbc8'), 'grey': ('#9a9a96', '#e4e4e0'),
         'white': ('#e9e9e6', '#f7f7f4'), 'black': ('#4a4a4a', '#d7d7d4'), 'red': ('#b5443a', '#efd8d2'),
         'orange': ('#d4823f', '#f3e0cc'), 'yellow': ('#d8c050', '#f5edc8'), 'green': ('#5f8f52', '#e1e9d6'),
         'blue': ('#5677b0', '#dde3ef')}
PATH_W = 60.0
WALL_W = 6.0       # D.3: walls as thin dark lines, 6 px on the master
SPIRE_H, SPIRE_W = 150.0, 56.0      # D.3 "about 150 px tall"; the plinth's width


def world_polys(mask, simplify_px=1.5, min_px=40):
    """Polygons (with holes) of a capture mask, in capture px."""
    m8 = np.pad(mask.astype(np.uint8), 1)
    cs, hier = cv2.findContours(m8, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    if hier is None:
        return out
    hier = hier[0]
    for i, c in enumerate(cs):
        if hier[i][3] != -1 or len(c) < 3:
            continue
        ext = c[:, 0, :].astype(float) - 1.0
        holes = []
        j = hier[i][2]
        while j != -1:
            h = cs[j][:, 0, :].astype(float) - 1.0
            if len(h) >= 3 and cv2.contourArea(cs[j]) >= min_px:
                holes.append(h)
            j = hier[j][0]
        p = Polygon(ext, holes).buffer(0)
        if p.area >= min_px:
            out.append(p.simplify(simplify_px))
    return out


def warp_poly(poly, Wu, step=10.0):
    geoms = getattr(poly, 'geoms', [poly])
    out = []
    for g in geoms:
        if g.is_empty or g.geom_type != 'Polygon':
            continue
        ext = Wu(S.densify(np.array(g.exterior.coords), step))
        holes = [Wu(S.densify(np.array(h.coords), step)) for h in g.interiors]
        out.append(Polygon(ext, holes).buffer(0))
    if not out:
        return Polygon()
    return unary_union(out)


def flat_rect(fps, Wu):
    """1.6.2 (D.3): the base of a flat box keeps its footprint's proportions: the minimum-area rectangle of the true
    footprint (capture px) through the similarity W is at its place (its centre through W; the rotation of the
    least-squares similarity of its corners through W; the scale that gives it the area of its W image), so that a
    local squash of W never draws a piece of furniture as a sliver."""
    r = S.min_rect(fps)
    c = np.array(r.exterior.coords, float)[:4]
    q = Wu(c)
    za = (c[:, 0] - c[:, 0].mean()) + 1j * (c[:, 1] - c[:, 1].mean())
    zb = (q[:, 0] - q[:, 0].mean()) + 1j * (q[:, 1] - q[:, 1].mean())
    ang = float(np.angle(np.sum(np.conj(za) * zb)))
    sc = math.sqrt(max(warp_poly(r, Wu, 8.0).area, 1e-9) / max(r.area, 1e-9))
    ctr = np.array(r.centroid.coords[0], float)
    out = affinity.rotate(affinity.scale(r, sc, sc, origin=Point(*ctr)), ang, origin=Point(*ctr), use_radians=True)
    cw = Wu(ctr)[0]
    return affinity.translate(out, cw[0] - ctr[0], cw[1] - ctr[1])


def room_scales(world, kept, rects):
    """1.6.2 (D.3, as D.4 and D.5 at L3 and L4): the flat boxes of one enclosed plaza's kept landmarks share one scale
    factor (by 0.88 from 1) until no two of them overlap (10 px apart) at their warped places, so that no box of a room
    falls onto another one's place. rects: {landmark id: (base rectangle, requested scale)}. Returns {id: factor} and
    the record {plaza: {landmarks, common_scale}}."""
    out, recd = {}, {}
    for z in getattr(world, 'plaza_recs', []) or []:
        if z['kind'] != PZ.KIND_ENCLOSED or z['poly_px'].is_empty:
            continue
        zone = z['poly_px'].buffer(um(world.P, 'enclosed_bound_u') / world.mpp)
        boxes = [(en['id'],) + rects[en['id']] for en in kept if en['id'] in rects and en['id'] not in out and
                 zone.contains(Point(*np.asarray(en['centroid_px'], float)))]
        if len(boxes) < 2:
            continue
        k = 1.0
        while k > 0.05:
            gs = [affinity.scale(r_, f_ * k, f_ * k, origin=r_.centroid) for _, r_, f_ in boxes]
            if not any(gs[i].buffer(10).intersects(gs[j]) for i in range(len(gs)) for j in range(i + 1, len(gs))):
                break
            k *= 0.88
        for id_, _, _ in boxes:
            out[id_] = k
        recd[z['id']] = {'landmarks': [b[0] for b in boxes], 'common_scale': round(k, 4)}
    return out, recd


def model_shape(rect, scale, h):
    """A 2.5D building model about the origin: base = the rectangle scaled, roof = the base shifted up-page by h;
    the glyph is their hull."""
    c = rect.centroid
    base = affinity.translate(affinity.scale(rect, scale, scale, origin=c), -c.x, -c.y)
    roof = affinity.translate(base, 0, -h)
    return unary_union([base, roof]).convex_hull


def inside_body(g, body, margin=6.0, k_min=0.7):
    """D.3 (1.5.1): no model or icon crosses the body's frame: the scale about the glyph's centre (down to k_min) and
    then the shift inward that bring it inside the body (less `margin`). Returns (k, (dx, dy), centre); (1, (0, 0))
    for a glyph already inside."""
    x0, y0, x1, y1 = body[0] + margin, body[1] + margin, body[2] - margin, body[3] - margin
    b = g.bounds
    cx, cy = g.centroid.x, g.centroid.y
    if b[0] >= x0 and b[1] >= y0 and b[2] <= x1 and b[3] <= y1:
        return 1.0, (0.0, 0.0), (cx, cy)
    ks = [1.0]
    for lo_, c_, lim, out_ in ((b[0], cx, x0, True), (b[1], cy, y0, True), (b[2], cx, x1, False),
                               (b[3], cy, y1, False)):
        if (out_ and lo_ < lim) or (not out_ and lo_ > lim):
            ks.append((c_ - lim) / max(c_ - lo_, 1e-9) if out_ else (lim - c_) / max(lo_ - c_, 1e-9))
    k = min(1.0, max(k_min, min(ks)))
    nb = [cx + (b[0] - cx) * k, cy + (b[1] - cy) * k, cx + (b[2] - cx) * k, cy + (b[3] - cy) * k]
    dx = max(0.0, x0 - nb[0]) - max(0.0, nb[2] - x1)
    dy = max(0.0, y0 - nb[1]) - max(0.0, nb[3] - y1)
    return k, (dx, dy), (cx, cy)


def _fit(geom, k, d, c):
    return affinity.translate(affinity.scale(geom, k, k, origin=Point(*c)), d[0], d[1])


def body_paint(world):
    """D.3: the paint of the body, chosen once per area from the role-filled surface (the roles after the occluder fill
    of G.1): the park green where open ground and lawns (the open_ground and lawn roles) make the larger part of the
    walkable surface, the walking paths' light tan where the sidewalk role does (pavements, floors); a tie, or no such
    ground at all, keeps the green. The shares are of their sum. Recorded in the georef as `body_paint`."""
    bp = getattr(world, 'l2_body_paint', None)
    if bp is not None:
        return bp
    role, a = world.surf.role, world.mpp * world.mpp
    green = float(np.isin(role, [R_CODE[RL.OPEN_GROUND], R_CODE[RL.LAWN]]).sum()) * a
    tan = float((role == R_CODE[RL.SIDEWALK]).sum()) * a
    tot = green + tan
    tan_wins = tan > green
    bp = {'paint': 'path tan' if tan_wins else 'park green', 'colour': COL['path'] if tan_wins else COL['body'],
          'open_ground_and_lawn_m2': round(green, 2), 'sidewalk_m2': round(tan, 2),
          'open_ground_and_lawn_share': round(green / tot, 4) if tot > 0 else 0.0,
          'sidewalk_share': round(tan / tot, 4) if tot > 0 else 0.0,
          'rule': 'D.3: park green where the open_ground and lawn roles make the larger part of the walkable surface, '
                  'the walking paths\' light tan where the sidewalk role does (role-filled raster, after the occluder '
                  'fill; shares of their sum; a tie keeps the green)'}
    world.l2_body_paint = bp
    return bp


def wall_lines(world):
    """D.3: the walls (the wall role of the role-filled raster: wall, partition and window pixels, and occluder pixels
    the fill made wall) as lines along their raster: the Zhang-Suen skeleton of the role on scale_cells_per_frame cells
    (a cell is wall when any of its pixels is), cut into the branches of its graph; each branch carries the class under
    its middle (the captured class of the nearest pixel of the wall role as painted). Once per area, in capture px:
    [(class name, polyline)]."""
    cached = getattr(world, 'l2_wall_lines', None)
    if cached is not None:
        return cached
    out = []
    m = world.surf.role == R_CODE[RL.WALL]
    if m.any():
        N = m.shape[0]
        f = max(1, int(round(N / float(world.P['scale_cells_per_frame']))))
        n = N // f
        small = m[:n * f, :n * f].reshape(n, f, n, f).any(axis=(1, 3))
        g = GR.skeleton_graph(GR.zhang_suen(small), scale=f)
        raw = world.surf.raw_role == R_CODE[RL.WALL]
        _, (iy, ix) = ndi.distance_transform_edt(~raw, return_indices=True) if raw.any() else (None, (None, None))
        names = {cid: (v['names'][0] if v.get('names') else str(cid)) for cid, v in world.surf.class_roles.items()}
        tags = world.inp.tags
        for e in sorted(g.edges):
            pts = np.asarray(g.edges[e]['pts'], float)
            if len(pts) < 2:
                continue
            mu, mv = [int(np.clip(round(c), 0, N - 1)) for c in pts[len(pts) // 2]]
            cid = int(tags[iy[mv, mu], ix[mv, mu]]) if iy is not None else -1
            out.append((names.get(cid, RL.WALL), pts))
    world.l2_wall_lines = out
    return out


def _l2_rooms(world, Wu):
    """1.8.1: L2 draws every wall: each enclosed plaza as {id: (its true polygon (capture px), W's image of it)}."""
    out = {}
    for z in getattr(world, 'plaza_recs', []) or []:
        if z['kind'] != PZ.KIND_ENCLOSED or z['poly_px'].is_empty:
            continue
        pg = warp_poly(z['poly_px'], Wu, 8.0)
        if not pg.is_empty:
            out[z['id']] = (z['poly_px'], pg)
    return out


def _l2_mark_place(world, P, polys, Wu, centre_w, rooms, en=None, rec=None, Tc=None):
    """1.8.1 (mark_keeps_place): the MarkPlace of an L2 glyph: W's image of its footprint polygons (touched within
    mark_place_tol_px), its centre in the room that holds the thing and in no other room."""
    if en is not None and en.get('front_node_int') in world.G.nodes:      # the group of pieces at its front
        polys = CK.front_group(polys, world.G.nodes[en['front_node_int']]['p'], float(P['mark_group_gap_m']) / world.mpp)[0]
    fp = unary_union(polys)
    place = warp_poly(fp, Wu, 8.0)
    if place.is_empty:
        return None
    # the rooms that hold W's image of the footprint's representative point: the glyph's centre keeps to them;
    # 1.8.1 (I34): the rooms that hold the thing (I34_own_share of its footprint), else none (its centre then keeps
    # out of every room)
    rp = fp.representative_point()
    q = Point(*np.asarray(Wu(np.array([[rp.x, rp.y]])), float)[0])
    if P.get('mark_keeps_place'):
        mine = [rid for rid, (tp, _) in rooms.items() if CK.holds_thing(tp, fp, float(P['I34_own_share']))]
    else:
        mine = [rid for rid, (_, pg) in rooms.items() if pg.contains(q)]
    room = unary_union([rooms[rid][1] for rid in mine]) if mine else None
    rest = [pg for rid, (_, pg) in rooms.items() if rid not in mine]
    # 1.8.1 (I34): its core (the image of the hull of its pieces) and the images of the regions that hold the thing
    # (a room, a square, the hub's square or island) with its footprint's
    # (through the check's map Tc, the level's exported piecewise warp, when given)
    T_ = Tc if Tc is not None else Wu
    hull = fp.convex_hull
    core = warp_poly(hull, T_, 8.0) if hull.geom_type == 'Polygon' else place
    ids = CK.own_regions(CK.mark_regions(world), fp, float(P['I34_own_share']))
    own = None
    if ids:
        regs = CK.mark_regions(world)
        own = unary_union([warp_poly(regs[r], T_, 8.0) for r in ids] + [warp_poly(fp, T_, 8.0)])
    place = place.buffer(float(P.get('mark_place_tol_px', 0.0)))
    cover = CK.way_cover_info(world, rec, en) if (en is not None and rec is not None) else None
    return S.MarkPlace(place, room=room, others=unary_union(rest) if rest else None, cover=cover,
                       cover_max=float(P['I32_max_cover_px']), inset=float(P['I32_inset_px']), core=core, own=own,
                       P=P, k=rec.k if rec is not None else 1.0,
                       tight=(getattr(rec, 'mark_tight', None) or {}).get(en['id'], 0) if en is not None else 0)


def _keep_on_place(rec, key, mp_, g, sc, off, rnd, shape_at, c, scales, body, hard, okf=None, lines=None,
                   searched=False):
    """1.8.1: a glyph still off its place after every search is drawn on it at its smallest scale, where it overlaps
    the obstacles least (keeping its front, side and relations when it can; recorded). `searched`: the glyph was found
    by the placement search (clear), not drawn by a fallback (schem.keep_on_place_search)."""
    if mp_ is None or g is None:
        return g, sc, off, rnd
    on_ = mp_.ok(g)
    r_ = S.keep_on_place_search(g, on_, searched, shape_at, c, scales, body, hard, mp_, okf, lines or [])
    if r_ is True:
        return g, sc, off, rnd              # on its place already, and no place there is better
    if r_ is None:
        rec.extra.setdefault('marks_off_place', []).append(key)
        return g, sc, off, rnd
    rec.extra.setdefault('marks_on_place', {})[key] = {'scale': round(float(r_[1]), 4), 'overlap_px2': round(r_[3], 1)}
    rec.extra['caps'][key] = dict(rec.extra['caps'].get(key, {}), placement=(
        'no clear position on its place: drawn on it at its smallest scale over the obstacles it overlaps least '
        '(1.8.1)'))
    return r_[0], r_[1], r_[2], len(scales)


def attempt(L, f):
    world, P = L.world, L.P
    fonts = L.fonts
    C, hub, inp = world.C, world.hub, world.inp
    rng = np.random.default_rng(P['seed'] + 20)
    pos = L.positions(f)
    W, winfo, cw, cp, tags = S.make_warp(L, pos)
    Wu = W.fwd_unrot
    rec = S.new_record(L)
    rec.warp = W
    rec.warp_type = 'piecewise'
    rec.extra['body_paint'] = body_paint(world)
    rec.extra['warp_kind'] = winfo['kind']
    rec.extra['control_pairs'] = {'world_nav': np.round(inp.pix_to_nav(cw), 4).tolist(),
                                  'page_master_px': np.round(cp, 3).tolist(), 'tags': tags}
    rec.extra['tps'] = {'kernel': 'thin_plate_spline', 'smoothing': 0.0, 'degree': 1, 'controls': winfo['controls'],
                        'control_tags': winfo['control_tags'], 'kind_used': winfo['kind'],
                        'tps_fold_free': winfo['tps_fold']['fold_free']}
    if winfo.get('released'):
        # 1.7.0 (C.3): the chain controls released near the folds of the TPS (schem.release_folds)
        rec.extra['tps']['released'] = winfo['released']
    if winfo.get('release_failed'):
        # 1.7.1 (C.3): the release gave no fold-free TPS (why)
        rec.extra['tps']['release_failed'] = winfo['release_failed']
    S.drawn_edges(L, rec, Wu)
    occ = Occupancy()
    draw = {'paths': [], 'zebras': [], 'buildings': [], 'lots': [], 'icons': [], 'spires': [], 'markers': [],
            'labels': [],
            'exits': [], 'trees': [], 'hub': None, 'areas': [], 'roads': [], 'centre_lines': [], 'legend': [],
            'furniture': [], 'walls': [], 'boxes': []}
    body = L.body
    body_box = sbox(*body)
    # ---- roads (R* through W as grey bands) as obstacles for buildings; their centre lines
    road_polys = [warp_poly(p, Wu) for p in world_polys(world.surf.road, 2.0, 400)]
    road_u = unary_union(road_polys) if road_polys else Polygon()
    for e in sorted(world.rstar.edges):
        pts = world.rstar.edges[e]['pts']
        pl = Wu(S.densify(pts, 10.0))
        draw['centre_lines'].append(pl)
    rec.add_item('road', 'R*', road_u, ink=COL['road'], width=None, note='roads as grey bands (W of the road class)')
    # ---- walls (D.3): the wall role as thin dark lines along its raster, under the paths and buildings as the roads
    # are; one drawn item per class (the source), so that the truth records them
    by_class = {}
    for cname, pts in wall_lines(world):
        pl = Wu(S.densify(pts, 10.0))
        draw['walls'].append(pl)
        by_class.setdefault(cname, []).append(LineString(pl).buffer(WALL_W / 2, cap_style=1))
    for cname in sorted(by_class):
        rec.add_item(WD.DRAWN.WALL, cname, unary_union(by_class[cname]), ink=COL['wall'], width=WALL_W, passes=1,
                     note='walls (D.3): the wall role as thin dark lines along its raster')
    # ---- paths (G* ways widened into walking paths)
    path_geoms = []
    for e in rec.edges:
        fz = PZ.floor_of_chain(world, e['gstar_edges'])
        if fz is not None:
            # 1.6.0 (D.3): no way line inside an enclosed plaza (its floor is the way; walls and door gaps bound it):
            # the way stays in the drawn graph, drawn as the floor
            e['floor'] = fz
            rec.extra.setdefault('floor_ways', []).append({'edge': e['id'], 'plaza': fz})
            continue
        g = LineString(e['polyline']).buffer(PATH_W / 2, cap_style=1)
        path_geoms.append(g)
        draw['paths'].append(e['polyline'])
        rec.add_item('way', [world.eid[x] for x in e['gstar_edges']], g, ink=COL['path'], width=PATH_W, passes=1,
                     note=e['kind'])
        if e['kind'] == 'crossing':
            # 1.6.2 (D.3, G.3): the stripes cover the crossing's own extent only, its stretches over the carriageway
            # through W, never the walks that join it to the ways
            runs = [Wu(r) for r in crossing_runs(world, e['true_pts'])]
            runs = [r for r in runs if polyline_length(r) > 0] or [e['polyline']]
            draw['zebras'] += runs
            zg = unary_union([LineString(r).buffer(PATH_W / 2, cap_style=2) for r in runs])
            rec.add_item('crossing', [world.eid[x] for x in e['gstar_edges']], zg, ink=COL['zebra'], width=PATH_W,
                         note='zebra stripes over the carriageway')
            rec.extra.setdefault('zebra_extents', []).append({'edge': e['id'], 'runs': len(runs),
                                                              'length_px': round(sum(polyline_length(r)
                                                                                     for r in runs), 1)})
    paths_u = unary_union(path_geoms)
    for g in path_geoms:
        occ.add_soft(g)
    # 1.6.0: a junction whose every drawn way is a floor (inside an enclosed plaza) draws nothing and holds no disc
    inc = {}
    for e in rec.edges:
        for n_ in (e['u'], e['v']):
            inc.setdefault(n_, []).append(bool(e.get('floor')))
    rec.extra['junction_discs'] = S.junction_discs(rec, 18.0, exclude={n_ for n_, fs in inc.items() if all(fs)})
    for jd in rec.extra['junction_discs']:
        occ.add_hard(jd, tag='junction')
    # ---- areas: soft blobs (W of the outline, smoothed), named with a ribbon banner
    area_polys = {}
    fp_areas = {}
    for a in world.areas:
        if 'L2' not in a['levels']:
            continue
        ap = warp_poly(a['footprint_px'], Wu, 12.0)
        blob = ap.buffer(40, join_style=1).buffer(-40, join_style=1).simplify(3)
        if blob.is_empty:
            blob = ap
        blob = blob.intersection(sbox(*body)).buffer(0)
        if blob.is_empty:
            continue
        area_polys[a['id']] = blob
        colr = {WD.SQUARE: COL['paved'], WD.YARD: COL['closed'], WD.WATER: COL['blue']}.get(
            a['kind'], COL['grass_large'] if a['area_m2'] >= um(world.P, 'grass_large_u2') else COL['grass'])
        draw['areas'].append((blob, colr, a['kind']))
        rec.add_item('area', a['id'], blob, ink=colr, note='soft blob')
        fp_areas[a['id']] = {'true_m2': float(a['area_m2']), 'page_px2': float(blob.area)}
    rec.extra['area_polys'] = area_polys
    rec.extra['area_keys'] = set(area_polys)
    # ---- the hub island (island hub: no ring walkway, no spokes)
    hub_glyph = None
    rec.extra['footprint_glyphs'] = dict(fp_areas)
    rec.extra['centres'] = {}
    if hub.get('island_outline_px') is not None:
        isl = Polygon(Wu(S.densify(np.asarray(hub['island_outline_px'], float), 8.0))).buffer(0)
        hub_glyph = isl
        draw['hub'] = isl
        draw['hub_kind'] = hub['kind']
        rec.glyphs['hub'] = isl
        rec.extra['hub_island_page'] = isl
        rec.add_item('hub', 'hub', isl, ink=COL['paved'] if hub['kind'] == WD.HUB_SQUARE else COL['grass'],
                     note='hub glyph (island planted, square paved)')
        rec.extra['footprint_glyphs']['hub'] = {'true_m2': float(hub['R_m'] ** 2 * math.pi),
                                                'page_px2': float(isl.area)}
        rec.extra['centres']['hub'] = {'world': np.asarray(hub['centre_px'], float).tolist(),
                                       'page': list(isl.centroid.coords[0])}
        occ.add_hard(isl, tag=('glyph', 'hub'))
    # ---- exits: small white rounded boxes with an arrow glyph where the drawn way or road meets the frame
    for key, kind, node, road, side, wp in S.exit_list(L):
        tip = S.exit_tip(L, rec, Wu, node, side, wp)
        out = np.array(S.SIDE_OUT[side])
        c = tip - out * 44
        bx = sbox(c[0] - 40, c[1] - 40, c[0] + 40, c[1] + 40)
        draw['exits'].append((c, side))
        occ.add_hard(bx.buffer(6), tag='arrow')
        rec.add_item('exit', key, bx, ink=COL['exit'], width=4)
        rec.exits.append({'key': key, 'side': side, 'kind': kind, 'node': node, 'road': road, 'tip': tip.tolist(),
                          'tip_body': tip.tolist(), 'poly': bx, 'label': None})
    exits_u = unary_union([ex['poly'] for ex in rec.exits]) if rec.exits else Polygon()
    # the exit words (4.2 exits row: every exit as an edge label with its arrow)
    exit_groups = EW.word_groups(world, rec, 'L2', P, L.log)
    EW.register(rec, exit_groups)
    # ---- landmarks by how L2 draws their kind (4.2, D.3): a building or row as a small 2.5D model, enlarged (C.4);
    # a car park as a lot; a tall thin object as spires; a point facility as circled icons; an area as its blob
    hmax = max([it['height_m'] for it in world.context_buildings] +
               [C.items[m]['height_m'] for en in world.Lambda if WD.draw_class(en['kind'], en.get('tall_thin')) ==
                WD.DRAW_BLOCK for m in en['members']] or [1])
    blocks = []
    kept = [en for en in world.Lambda if 'L2' in en['levels']]
    rec.extra['sides'], rec.extra['fronts'], rec.extra['caps'] = {}, {}, {}
    # the heaviest ink belongs to the first entry of the prominence order (B.7): a hub that is not first is drawn
    # with the ink and word size of its place
    hub_first = bool(world.prominence) and world.prominence[0] == 'hub'
    rec.extra['ink_weight'] = {'hub': 3.0 if hub_first else 2.0}
    rec.extra['rep_step'] = {'hub': 'island (true outline)'}
    glyph_of = {}
    e_max = P['landmark_enlarge']['L2']
    model_h = [0.0]

    def _check_centre(g, dk):
        # a building model's place is its base (the footprint), the roof being shifted up-page by its height
        c = np.array(g.centroid.coords[0])
        if dk == WD.DRAW_BLOCK:
            c = c + np.array([0.0, model_h[0] / 2.0])
        elif dk == WD.DRAW_SPIRE:
            c = c + np.array([0.0, SPIRE_H / 2.0])
        return c

    def hard_now():
        return [paths_u, exits_u] + blocks + ([hub_glyph] if hub_glyph is not None else [])

    # 1.6.2 (D.3): the bases of the flat boxes (true proportions) and their rooms' common scale
    flat_rects = {}
    for en in kept:
        if WD.draw_class(en['kind'], en.get('tall_thin')) == WD.DRAW_BLOCK and flat_form(world, en):
            fps_ = unary_union([C.items[m]['footprint_px'] for m in en['members']])
            r_ = flat_rect(fps_, Wu)
            fcap_ = math.sqrt(e_max * max(warp_poly(fps_, Wu, 8.0).area, 1e-9) / max(r_.area, 1e-9))
            flat_rects[en['id']] = (r_, min(1 + (e_max - 1) * en['s'], fcap_))
    room_k, room_rec = room_scales(world, kept, flat_rects)
    if room_rec:
        rec.extra['room_places'] = room_rec
    keep_place = bool(P.get('mark_keeps_place'))
    rooms_l2 = _l2_rooms(world, Wu) if keep_place else {}
    # 1.8.1 (I34): the check's map (the piecewise form of W the level exports) for the marks' things and rooms
    Tc, early_pw = S.check_map(L, rec, W) if keep_place else (None, None)
    en_of = {en['id']: en for en in getattr(world, 'entries', None) or world.Lambda}
    rec.extra['mark_order'] = []

    def keep_off(mp_, av_, kind_min=None):
        # 1.8.1 (I33, schem.keep_marks_apart): the marks drawn before, the places and the markers of other things
        # this mark keeps off, and its kind's own smallest scale
        if mp_ is None:
            return mp_
        mp_.min_scale = kind_min
        if not av_:
            return mp_
        gs = []
        for x in sorted(av_.get('marks', ())):
            gs.append(glyph_of.get(x) if x in glyph_of else area_polys.get(x))
        for x in sorted(av_.get('places', ())):
            F_ = CK.mark_footprint(world, P, 'L2', en_of[x]) if x in en_of else None
            gs.append(warp_poly(F_, Wu, 8.0).buffer(float(P.get('mark_place_tol_px', 0.0)))
                      if F_ is not None and not F_.is_empty else None)
        for x in sorted(av_.get('markers', ())):
            gs.append(S.marker_disc(rec, en_of.get(x)))
        mp_.keep_off(gs, P['I33_max_page_share'])
        mp_.min_scale = kind_min
        return mp_

    for en in kept:
        k_ = en['id']
        members = [C.items[m] for m in en['members']]
        rep = C.items[en['rep']]
        front = en.get('front_node_int')
        node_set = {front}
        centre_w = np.asarray(rep['centroid_px'] if en['group'] else en['centroid_px'], float)
        rec.extra['mark_order'].append(k_)
        # 1.8.1 (clean round): a mark of a footprint whose pieces lie apart stands for the group at its front: its
        # centre (placement, side, relations) and its true area (size order) are that group's
        area_m2 = en['area_m2']
        grp_ = CK.mark_group(world, P, 'L2', en) if keep_place else None
        if grp_ is not None:
            centre_w, area_m2 = grp_
        av_ = S.avoid_of(L, k_)
        kmin_ = [None]
        kind = en['kind']
        dk = WD.draw_class(kind, en.get('tall_thin'))

        # 1.8.1 (mark_keeps_place): the glyph touches W's image of its footprint, its centre in the thing's room; a
        # thing standing in the hub's square or on its island is drawn on its place there (the hub no obstacle to it)
        hub_out = hub.get('outline_px') if hub['kind'] == WD.HUB_SQUARE else None
        if hub_out is None:
            hub_out = hub.get('island_outline_px')
        hub_free = keep_place and hub_glyph is not None and hub_out is not None and \
            Polygon(np.asarray(hub_out, float)).buffer(0).contains(Point(*centre_w))

        def hard_lm(free=False):
            # 1.8.1: free, for a thing in the hub's square or on its island with no clear position on its place
            # beside the hub: the hub no obstacle to it (its searches are tried so again; its fallbacks so)
            hs = hard_now()
            return [h for h in hs if h is not hub_glyph] if (free and hub_free) else hs

        def place_lm2(shape_at, c, scales, hs_extra, okf, **kw):
            r = S.place_glyph(shape_at, c, scales, body, hard_lm() + hs_extra, okf, **kw)
            if r[0] is None and hub_free:
                r = S.place_glyph(shape_at, c, scales, body, hard_lm(True) + hs_extra, okf, **kw)
            return r
        mark_place = _l2_mark_place(world, P, [m['footprint_px'] for m in members], Wu, centre_w, rooms_l2,
                                    en=en, rec=rec, Tc=Tc) \
            if keep_place else None

        # 1.7.1: the memo of this landmark's placement search for its I13 fallback (the same places and verdicts)
        memo = S.PlaceMemo(rec, node_set, L.tie_px)

        def ok_fn(g, node_set=node_set, front=front, centre_w=centre_w, dk=dk,
                  pc=S.PlaceChecks(L, rec, front, node_set, centre_w, P['I11_clear'],
                                   body=S.landmark_body(world, en)), memo=memo):
            if not memo.near(g):
                return False
            cg = _check_centre(g, dk)
            if not pc.keeps_side(cg):
                return False
            return pc.relations(cg)
        fr = 1 + (e_max - 1) * en['s']
        solid = True
        if dk == WD.DRAW_AREA:
            # the area's soft blob is its glyph (drawn with the areas); a background, never an obstacle
            glyph = area_polys.get(k_)
            if glyph is None:
                continue
            check_glyph = glyph
            step = 'soft blob'
            solid = False
            rec.extra['caps'][k_] = {'requested': 1.0, 'note': 'area blob (W of its outline)'}
        elif dk == WD.DRAW_LOT:
            # 1.8.1 (clean round): a lot whose pieces lie apart in groups is marked on the group at its front (its
            # walkway end, CK.front_group); the other pieces are drawn as lots of no name (context), as before
            fps_ = [m['footprint_px'] for m in members]
            keep_, idx_ = (CK.front_group(fps_, world.G.nodes[front]['p'], float(P['mark_group_gap_m']) / world.mpp)
                           if keep_place and front in world.G.nodes else (fps_, None))
            rest_ = []
            if idx_ is not None:
                pcs_ = [q for g_ in fps_ for q in getattr(g_, 'geoms', [g_]) if q is not None and not q.is_empty]
                rp_ = warp_poly(unary_union([pcs_[i] for i in range(len(pcs_)) if i not in idx_]), Wu, 8.0)
                if not rp_.is_empty:
                    rest_.append(rp_)
            lot = warp_poly(unary_union(keep_), Wu, 8.0)
            c0 = np.array(lot.centroid.coords[0])
            shape_at = lambda sc, lot=lot, c0=c0: affinity.translate(affinity.scale(lot, sc, sc, origin=Point(*c0)),
                                                                     -c0[0], -c0[1])
            sc0_ = S.shrink_scales(fr, P['min_scale'][WD.CAR_PARK])
            if av_ or keep_place:
                sc0_, kmin_[0] = S.readable_scales(sc0_, shape_at, P, rec.k)
            scales = S.i10_scales(rec, sc0_, shape_at, area_m2, k_, P['I10_area_factor'], keep=keep_place)
            keep_off(mark_place, av_, kmin_[0])
            g, sc, off, rnd = place_lm2(shape_at, c0, scales, [], ok_fn, memo=memo, place=mark_place)
            if g is None:
                g = affinity.translate(shape_at(scales[-1]), *c0)
                rec.extra['caps'][k_] = {'placement': 'no clear place: drawn at its warped centre'}
                ff = S.front_fallback(rec, g, shape_at, c0, scales, body, hard_lm(True), node_set, L.tie_px, memo=memo,
                                      place=mark_place)
                if ff is not None:
                    g, sc, off, rnd = ff
                    rec.extra['caps'][k_] = {'placement': 'no place keeps every placement check: the nearest place that keeps its front (I13)'}
                g, sc, off, rnd = _keep_on_place(rec, k_, mark_place, g, sc, off, rnd, shape_at, c0, scales, body,
                                                 hard_lm(True), okf=ok_fn, lines=[paths_u])
            draw['lots'].append((g, k_, int(rng.integers(6, 13))))
            if rest_:
                # the cars shared by area, as one lot of all the pieces had them
                n_ = draw['lots'][-1][2]
                a_ = float(g.area) + sum(float(r_.area) for r_ in rest_)
                n1_ = max(1, int(round(n_ * float(g.area) / max(a_, 1e-9))))
                draw['lots'][-1] = (g, k_, n1_)
                for r_ in rest_:
                    draw.setdefault('lots_context', []).append((r_, k_ + '#context', max(1, n_ - n1_)))
                    rec.add_item('lot', 'context', r_, ink=COL['lot'],
                                 step='lot with tiny cars (context: the pieces of %s away from its front)' % k_)
                rec.extra.setdefault('mark_pieces', {})[k_] = idx_
            step = 'lot with tiny cars'
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), requested=fr, scale=sc, offset_px=list(off),
                                         rounds=rnd)
            rec.extra['footprint_glyphs'][k_] = {'true_m2': float(area_m2), 'page_px2': float(g.area)}
            glyph = g
            check_glyph = g
        elif dk in (WD.DRAW_POINT, WD.DRAW_SPIRE):
            # spires (D.3, about SPIRE_H px tall on a plinth) or circled icons (1.5 x enlarged), at the nearest free
            # place to each member's true place
            gs = []
            for m in members:
                cm = Wu(m['centroid_px'])[0]
                if dk == WD.DRAW_SPIRE:
                    shape_at = lambda sc: sbox(-SPIRE_W / 2 * sc, -SPIRE_H * sc, SPIRE_W / 2 * sc, 14 * sc)
                    scales = S.shrink_scales(1.0, P['min_scale']['tall_thin'])
                else:
                    r_ic = 1.5 * 30.0
                    shape_at = lambda sc, r_ic=r_ic: Point(0, 0).buffer(r_ic * sc)
                    # 1.8.1: an icon with no clear position on its place is tried smaller there
                    scales = S.shrink_scales(1.0, P['min_scale']['point']) if keep_place else [1.0]
                if av_ or keep_place:
                    scales, kmin_[0] = S.readable_scales(scales, shape_at, P, rec.k)
                mp_ = _l2_mark_place(world, P, [m['footprint_px']], Wu, centre_w, rooms_l2, en=en, rec=rec, Tc=Tc) \
                    if keep_place else None
                keep_off(mp_, av_, kmin_[0])
                okm = ok_fn if m is rep else None
                g1, sc, off, rnd = place_lm2(shape_at, cm, scales, gs, okm, max_r=260,
                                             memo=memo if m is rep else None, place=mp_)
                if g1 is None:
                    g1, sc, off, rnd = place_lm2(shape_at, cm, scales, gs, None, max_r=260, place=mp_)
                found_ = g1 is not None         # 1.8.1: found by the search (clear), not drawn by a fallback
                if g1 is None:
                    g1 = affinity.translate(shape_at(scales[-1]), *cm)
                    sc = scales[-1]
                if m is rep:
                    ff = S.front_fallback(rec, g1, shape_at, cm, scales, body, hard_lm(True) + gs, node_set,
                                          L.tie_px, memo=memo, place=mp_)
                    if ff is not None:
                        g1, sc, off, rnd = ff
                        found_ = False
                        rec.extra.setdefault('front_fallbacks', []).append(k_)
                g1, sc, off, rnd = _keep_on_place(rec, k_, mp_, g1, sc, off, rnd, shape_at, cm, scales, body,
                                                  hard_lm(True) + gs, okf=okm, lines=[paths_u], searched=found_)
                kf, df, cf = inside_body(g1, body)
                if kf != 1.0 or df != (0.0, 0.0):
                    g1, sc = _fit(g1, kf, df, cf), sc * kf
                    rec.extra.setdefault('frame_fits', {})[m['id']] = {'scale': round(kf, 3),
                                                                       'shift_px': [round(df[0], 1), round(df[1], 1)]}
                gs.append(g1)
                if dk == WD.DRAW_SPIRE:
                    b = g1.bounds
                    draw['spires'].append((np.array([(b[0] + b[2]) / 2.0, b[3] - 14 * sc]), SPIRE_H * sc,
                                           m.get('roof_family'), m['id'], kind))
                    rec.add_item('landmark', m['id'], g1, ink=None, note='%s spire' % kind)
                else:
                    draw['icons'].append((np.array(g1.centroid.coords[0]), r_ic * sc, kind, m['id']))
                    rec.add_item('icon', m['id'], g1, ink=COL['icon'], note='%s icon' % kind)
            glyph = unary_union(gs)
            check_glyph = gs[[m['id'] for m in members].index(rep['id'])]
            step = 'spire' if dk == WD.DRAW_SPIRE else 'pictogram (icon)'
            rec.extra['caps'][k_] = {'requested': 1.0 if dk == WD.DRAW_SPIRE else 1.5, 'glyphs': len(gs)}
        else:
            fps = unary_union([m['footprint_px'] for m in members])
            wf = warp_poly(fps, Wu, 8.0)
            flat = flat_form(world, en)
            rect = flat_rects[k_][0] if flat else S.min_rect(wf)
            # 1.6.0 (D.3): a landmark whose role is not building is a flat box (no height), never a 2.5D model
            h = 0.0 if flat else (70.0 if max(m['height_m'] for m in members) >= 0.85 * hmax else 42.0)
            c0 = np.array(rect.centroid.coords[0])
            shape_at = lambda sc, rect=rect, h=h: model_shape(rect, sc, h)
            # 1.6.2: a flat box of a room starts at its room's common scale (its requested scale capped, times the
            # room's factor) and may shrink by the same factor further
            rk = room_k.get(k_)
            f0 = fr if rk is None else flat_rects[k_][1] * rk
            scales = S.shrink_scales(f0, P['min_scale'][WD.BUILDING if not en['group'] else WD.ROW] * (rk or 1.0))
            if av_ or keep_place:
                scales, kmin_[0] = S.readable_scales(scales, shape_at, P, rec.k)
            if not en['group']:
                scales = S.i10_scales(rec, scales, shape_at, area_m2, k_, P['I10_area_factor'], keep=keep_place)
            keep_off(mark_place, av_, kmin_[0])
            # D.3 (1.5.1): the model's footprint never exceeds landmark_enlarge x its true footprint through W (its
            # base rectangle, whose area can exceed the warped footprint's, scaled down to that area at most)
            fcap = math.sqrt(e_max * max(wf.area, 1e-9) / max(rect.area, 1e-9))
            if scales and max(scales) > fcap:
                scales = sorted({min(x, fcap) for x in scales}, reverse=True)
                rec.extra.setdefault('footprint_caps', {})[k_] = {'cap': round(fcap, 4), 'requested': round(fr, 4)}
            model_h[0] = h
            g, sc, off, rnd = place_lm2(shape_at, c0, scales, [road_u], ok_fn, memo=memo, place=mark_place)
            if g is None:
                g, sc, off, rnd = place_lm2(shape_at, c0, scales, [], ok_fn, memo=memo, place=mark_place)
            if g is None:
                g = affinity.translate(shape_at(scales[-1]), *c0)
                sc, off = scales[-1], (0.0, 0.0)
                rec.extra['caps'][k_] = {'placement': 'no clear place: drawn at its warped centre'}
                ff = S.front_fallback(rec, g, shape_at, c0, scales, body, hard_lm(True), node_set, L.tie_px, memo=memo,
                                      place=mark_place)
                if ff is not None:
                    g, sc, off, rnd = ff
                    rec.extra['caps'][k_] = {'placement': 'no place keeps every placement check: the nearest place that keeps its front (I13)'}
                g, sc, off, rnd = _keep_on_place(rec, k_, mark_place, g, sc, off, rnd, shape_at, c0, scales, body,
                                                 hard_lm(True), okf=ok_fn, lines=[paths_u])
            base = affinity.translate(affinity.scale(rect, sc, sc, origin=rect.centroid), off[0], off[1])
            kf, df, cf = inside_body(g, body)
            hk_ = h
            if kf != 1.0 or df != (0.0, 0.0):
                g, base, hk_, sc = _fit(g, kf, df, cf), _fit(base, kf, df, cf), h * kf, sc * kf
                rec.extra.setdefault('frame_fits', {})[k_] = {'scale': round(kf, 3),
                                                              'shift_px': [round(df[0], 1), round(df[1], 1)]}
            if flat:
                gid = WD.glyph_of_kind(kind)
                draw['boxes'].append((base, gid, k_, rec.nodes.get(front)))
                step = WD.FORM_BOX
                rec.extra.setdefault('landmark_forms', {})[k_] = {'form': WD.FORM_BOX, 'kind': kind, 'glyph': gid}
            else:
                draw['buildings'].append((base, hk_, members[0].get('roof_family') or 'grey',
                                          bool(members[0].get('glass')), k_, True))
                step = 'illustrated model'
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), requested=fr, scale=sc, offset_px=list(off),
                                         rounds=rnd)
            rec.extra['footprint_glyphs'][k_] = {'true_m2': float(area_m2), 'page_px2': float(g.area)}
            glyph = g
            check_glyph = g
        if keep_place and not av_ and dk != WD.DRAW_AREA and kmin_[0] is not None and \
                float(sc) < float(kmin_[0]) - 1e-9:
            # 1.8.1 (I34): drawn on its thing below its kind's smallest scale (recorded)
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), below_kind_min={
                'scale': round(float(sc), 4), 'kind_min_scale': round(float(kmin_[0]), 4),
                'readable_min_side_reader_px': float(P['I33_min_side_reader_px'])})
        if av_ and dk != WD.DRAW_AREA:
            # 1.8.1 (I33): what this mark kept off, and its scale against its kind's smallest (recorded)
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), kept_apart={
                'keeps_off': {w_: sorted(v_) for w_, v_ in sorted(av_.items())},
                'scale': round(float(sc), 4), 'kind_min_scale': None if kmin_[0] is None else round(float(kmin_[0]), 4),
                'readable_min_side_reader_px': float(P['I33_min_side_reader_px'])})
        if solid:
            blocks.append(glyph.buffer(8))
            occ.add_hard(glyph, tag=('glyph', k_))
        rec.glyphs[k_] = glyph
        glyph_of[k_] = glyph
        if dk in (WD.DRAW_BLOCK, WD.DRAW_LOT) and step == WD.FORM_BOX:
            lf = rec.extra['landmark_forms'][k_]
            rec.add_item('landmark', k_, glyph, ink=COL['box_rim'], step=step, form=WD.FORM_BOX,
                         glyph=lf['glyph'] or 'none')
        elif dk in (WD.DRAW_BLOCK, WD.DRAW_LOT):
            rec.add_item('landmark' if dk == WD.DRAW_BLOCK else 'lot', k_, glyph,
                         ink=COL['lot'] if dk == WD.DRAW_LOT else None, step=step)
        rec.extra['rep_step'][k_] = step
        rec.extra['ink_weight'][k_] = 2.0
        okf, near = S.nearest_edge_ok(rec, check_glyph, node_set, tol=L.tie_px)
        rec.extra['fronts'][k_] = {'ok': okf, 'nearest_edge': near, 'front': world.nid.get(front),
                                   'tie_tol_px': round(L.tie_px, 2)}
        cgp = _check_centre(check_glyph, dk)
        rec.extra['sides'][k_] = S.side_info(L, rec, front, node_set, cgp, centre_w,
                                             footprint=rep['footprint_px'] if dk == WD.DRAW_AREA else None,
                                             body=S.landmark_body(world, en))
        rec.extra['centres'][k_] = {'world': centre_w.tolist(), 'page': np.asarray(cgp, float).tolist()}
    # context buildings: through W, rectified, shrunk to >= 0.7 when they meet a path, then shifted away
    ctx_glyphs = {}

    def glyph_list():
        return list(glyph_of.values()) + ([hub_glyph] if hub_glyph is not None else [])
    for it in world.context_buildings:
        wf = warp_poly(it['footprint_px'], Wu, 8.0)
        if wf.is_empty:
            continue
        rect = S.min_rect(wf)
        h = 70.0 if it['height_m'] >= 0.85 * hmax else 42.0
        c0 = np.array(rect.centroid.coords[0])
        shape_at = lambda sc, rect=rect, h=h: model_shape(rect, sc, h)
        scales = S.shrink_scales(1.0, 0.7)
        big = [body[0] - 400, body[1] - 400, body[2] + 400, body[3] + 400]
        how = 'clear of paths, roads and blocks'
        g, sc, off, rnd = S.place_glyph(shape_at, c0, scales, big, hard_now() + [road_u], None, max_r=200)
        if g is None:
            how = 'clear of paths and blocks'
            g, sc, off, rnd = S.place_glyph(shape_at, c0, scales, big, hard_now(), None, max_r=200)
        if g is None:
            how = 'clear of paths'
            g, sc, off, rnd = S.place_glyph(shape_at, c0, scales, big, [paths_u, exits_u] + glyph_list(), None,
                                            max_r=200)
        if g is None:
            how = 'no clear place: drawn at 0.7 at its warped centre (overlaps a path, recorded)'
            sc, off, rnd = 0.7, (0.0, 0.0), len(scales)
            g = affinity.translate(shape_at(sc), *c0)
            rec.extra.setdefault('context_overlaps', []).append(it['id'])
        base = affinity.translate(affinity.scale(rect, sc, sc, origin=rect.centroid), off[0], off[1])
        kf, df, cf = inside_body(g, body)
        if kf != 1.0 or df != (0.0, 0.0):
            # D.3 (1.5.1): a context model never crosses the body's frame either
            g, base, h, sc = _fit(g, kf, df, cf), _fit(base, kf, df, cf), h * kf, sc * kf
            rec.extra.setdefault('frame_fits', {})['ctx_%s' % it['id']] = {
                'scale': round(kf, 3), 'shift_px': [round(df[0], 1), round(df[1], 1)]}
        draw['buildings'].append((base, h, it.get('roof_family') or 'grey', bool(it.get('glass')), it['id'], False))
        blocks.append(g.buffer(6))
        occ.add_hard(g, tag=('ctx', it['id']))
        ctx_glyphs['ctx_%s' % it['id']] = g
        rec.add_item('building', it['id'], g, ink=None, step='illustrated model (context)',
                     note='scale %.2f; %s' % (sc, how))
    rec.extra['context_glyphs'] = ctx_glyphs
    # ---- numbered markers at the fronts (54 px), nudged 10 px off the path toward the place
    order = [k for k in world.prominence if k == 'hub' or any(en['id'] == k for en in kept)]
    numbers = {}
    num = 0
    for k_ in order:
        if k_ == 'hub':
            continue
        num += 1
        numbers[k_] = num
        en = next(e for e in kept if e['id'] == k_)
        fp = rec.nodes.get(en.get('front_node_int'))
        if fp is None:
            continue
        gc = np.array(glyph_of[k_].centroid.coords[0])
        d = gc - fp
        d = d / max(np.hypot(*d), 1e-9)
        mc = fp + d * 10.0
        mk = Point(*mc).buffer(27)
        draw['markers'].append((mc, num))
        occ.add_hard(mk, tag=('marker', k_))
        rec.add_item('marker', k_, mk, ink=COL['marker'], width=54, note='numbered marker %d' % num)
    rec.extra['numbers'] = numbers
    markers_u = unary_union([Point(*m[0]).buffer(27) for m in draw['markers']]) if draw['markers'] else Polygon()
    # ---- labels: the hub banner (largest), then in prominence order pills beside things; areas as ribbons
    # 1.6.2 (D.3, 4.4): the compass rose's fixed place (top-right of the body) is held free of every word from the
    # start (the rose itself is drawn and recorded below, after the trees, as before)
    occ.add_hard(Point(body[2] - 150, body[1] + 150).buffer(120), tag='compass')
    labels_on = []
    pill_px = P['L2_pill_px']
    others_all = dict(glyph_of)
    if hub_glyph is not None:
        others_all['hub'] = hub_glyph
    for g in exit_groups:
        others_all[g['key']] = g['target']
    ceiling = float('inf')
    first_size = float('inf')
    # a square hub is paved open ground named across itself: like the areas, a background to the other names (never
    # an obstacle to them nor a competitor of theirs; I15, recorded interpretation)
    sq_bg = hub_glyph is not None and hub['kind'] == WD.HUB_SQUARE
    lab_ign = [('glyph', 'hub')] if sq_bg else []
    if sq_bg:
        rec.extra['area_keys'] = set(rec.extra['area_keys']) | {'hub'}

    def i15_mult(font, th):
        """1.6.2: a pill or banner is placed within I15_word_heights of its thing measured in the word height I15
        uses (the font's 'Hg' height, recorded with the label), not in the height of its text: a text taller than
        'Hg' (a two-line pill, ascenders with descenders) never lands beyond I15's distance."""
        wh_ = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
        return P['I15_word_heights'] * min(1.0, wh_ / max(th, 1e-9))

    def place_name(key, occ_in, fsize=None, two_lines=False):
        """One name of the order on the body in its style (the hub's banner, an area's ribbon, a pill), at fsize or
        at its ladder size, a pill on two lines when two_lines (a required name, 1.5.1); returns (box, info) or None."""
        if key == 'hub':
            text = hub['labels']['L2']
            font = fonts.get('typeset', fsize if fsize is not None else
                             (P['L2_hub_banner_px'] if hub_first else min(pill_px, ceiling)))
            tw, th = text_size(font, text)
            w, h = tw + 70, th + 44
            target = hub_glyph
            cc = np.array(hub_glyph.centroid.coords[0])
            poly = sbox(cc[0] - w / 2, cc[1] - h / 2, cc[0] + w / 2, cc[1] + h / 2)
            oth = [g for k2, g in others_all.items() if k2 != 'hub']
            free = not occ_in.hits(poly, ignore=[('glyph', 'hub')]) and body_box.contains(poly)
            if not free or poly.intersects(paths_u):
                # at the island when it is clear of the paths, else beside it clear of the paths, else at the island
                p2, cc2 = place_box(_with(occ_in, [paths_u, markers_u]), target, w, h, body, th, others=oth,
                                    ignore=[('glyph', 'hub')], max_mult=i15_mult(font, th))
                if p2 is None and not free:
                    p2, cc2 = place_box(occ_in, target, w, h, body, th, others=oth, ignore=[('glyph', 'hub')],
                                        max_mult=i15_mult(font, th))
                if p2 is not None:
                    poly, cc = p2, np.array(cc2)
                elif not free:
                    poly, cc = None, None
            style = 'banner'
        else:
            en = next(e for e in kept if e['id'] == key)
            text = en['labels']['L2']
            target = glyph_of[key]
            if WD.draw_class(en['kind'], en.get('tall_thin')) == WD.DRAW_AREA:
                # an area: a ribbon banner on the area (D.3), its size no larger than the names before it (I9)
                font = fonts.get('typeset', fsize if fsize is not None else min(P['L2_banner_px'], ceiling))
                tw, th = text_size(font, text.upper())
                w, h = tw + 80, th + 30
                poly, cc = place_box(_with(occ_in, [paths_u, markers_u, road_u]), target, w, h, body, th, others=[],
                                     on_target=True)
                if poly is None:
                    poly, cc = place_box(_with(occ_in, [paths_u, markers_u]), target, w, h, body, th, others=[],
                                         on_target=True)
                if poly is None and required(key):
                    # 1.6.2 (I15, D.3): a name the checks require lies on its area over the ways that cross it (soft:
                    # the label placer prefers the least covered place); labels, glyphs, markers, junctions and
                    # arrows stay hard
                    poly, cc = place_box(_with(occ_in, [markers_u, road_u]), target, w, h, body, th, others=[],
                                         on_target=True)
                style = 'ribbon'
            else:
                font = fonts.get('typeset', fsize if fsize is not None else min(pill_px, ceiling))
                if two_lines and len(text.split()) >= 2:
                    ws_ = text.split()
                    text = ' '.join(ws_[:(len(ws_) + 1) // 2]) + '\n' + ' '.join(ws_[(len(ws_) + 1) // 2:])
                if '\n' in text:
                    tw = max(text_size(font, l_)[0] for l_ in text.split('\n'))
                    th = text_size(font, 'Hg')[1] * 2.25
                else:
                    tw, th = text_size(font, text)
                w, h = tw + 44, th + 26
                others = [g for k2, g in others_all.items() if k2 != key and k2 not in area_polys and
                          not (sq_bg and k2 == 'hub')]
                ign = [('glyph', key)] + lab_ign
                occ2 = _with(occ_in, [paths_u, markers_u])
                mm = i15_mult(font, th)
                poly, cc = place_box(occ2, target, w, h, body, th, others=others, ignore=ign, max_mult=mm)
                if poly is None:
                    poly, cc = place_box(occ_in, target, w, h, body, th, others=others, ignore=ign, max_mult=mm)
                if poly is None and WD.draw_class(en['kind']) == WD.DRAW_LOT:
                    # a car park's name on its lot (its true place) when nothing beside it is free
                    poly, cc = place_box(occ_in, target, w, h, body, th, others=others, ignore=ign, on_target=True,
                                         max_mult=mm)
                style = 'pill'
        if poly is None:
            return None
        return poly, {'poly': poly, 'cc': cc, 'font': font, 'w': w, 'h': h, 'style': style, 'text': text}

    def required(key):
        if key == 'hub':
            return hub['kind'] != WD.HUB_POINT
        en = next((e for e in kept if e['id'] == key), None)
        return bool(en is not None and (en.get('is_destination') or en.get('top_k')))
    def ladder_size(key):
        """The size place_name gives a name of the order when no size is passed."""
        if key == 'hub':
            return P['L2_hub_banner_px'] if hub_first else min(pill_px, ceiling)
        en = next(e for e in kept if e['id'] == key)
        if WD.draw_class(en['kind'], en.get('tall_thin')) == WD.DRAW_AREA:
            return min(P['L2_banner_px'], ceiling)
        return min(pill_px, ceiling)

    def word_h(px):
        f_ = fonts.get('typeset', px)
        return f_.getbbox('Hg')[3] - f_.getbbox('Hg')[1]
    floor_wh = P['I15_min_word_px'] / rec.k
    placed = {}
    left = None     # the first name without a free place (D.3: it and the later names go to the legend)
    for key in order:
        if key == 'hub' and (hub_glyph is None or not hub.get('name')):
            continue
        req = required(key)
        if left is not None and not req:
            continue    # after a name without a place the further names go to the legend (D.3), the required ones
            #             (I6, I16) excepted: they are still tried (engine rule, recorded)
        text_of = hub['labels']['L2'] if key == 'hub' else next(e for e in kept if e['id'] == key)['labels']['L2']
        got = place_name(key, occ)
        if got is None and req:
            # a name the checks require (I6, I16) makes room by nudging the names already placed (recorded), at its
            # ladder size, then smaller by label_floor_step down to the I15 floor (each size free, then with room made)
            size0 = ladder_size(key)
            sizes = [None]
            f_ = size0 * P['label_floor_step']
            while word_h(f_) >= floor_wh:
                sizes.append(f_)
                f_ *= P['label_floor_step']
            tries = [(fs, two) for fs in sizes for two in (False, True)]
            for fs, two in tries:
                if fs is not None or two:
                    got = place_name(key, occ, fsize=fs, two_lines=two)
                    if got is not None:
                        break
                got, moved, occ_new = make_room(occ, {k: v['poly'] for k, v in placed.items()}, key,
                                                lambda o, key=key, fs=fs, two=two: place_name(key, o, fsize=fs,
                                                                                             two_lines=two),
                                                lambda k, o: place_name(k, o, fsize=placed[k]['font'].size,
                                                                        two_lines='\n' in placed[k]['text']), order)
                if got is not None:
                    occ.assign(occ_new)
                    for k, (_, r) in moved.items():
                        old = placed[k]['cc']
                        placed[k] = r
                        rec.extra.setdefault('labels_nudged', {})[k] = {
                            'for': key, 'moved_master_px': round(float(np.hypot(*(np.asarray(r['cc'], float) -
                                                                                np.asarray(old, float)))), 1)}
                        L.log('L2: the label %r nudged %.0f px to make room for %r (recorded)'
                              % (r['text'], rec.extra['labels_nudged'][k]['moved_master_px'], key))
                    break
            if got is not None and (got[1]['font'].size < size0 or '\n' in got[1]['text']):
                rec.extra.setdefault('labels_shrunk', {})[key] = {'from_px': round(float(size0), 1),
                                                                  'to_px': round(float(got[1]['font'].size), 1),
                                                                  'two_lines': '\n' in got[1]['text']}
                L.log('L2: the required name %r placed at %.0f px instead of %.0f px%s (recorded)'
                      % (text_of, got[1]['font'].size, size0, ' on two lines' if '\n' in got[1]['text'] else ''))
        if got is None:
            if left is None:
                L.log('L2: no free place for %r on the body: it and every later name go to the legend only, the '
                      'names the checks require excepted (recorded)' % text_of)
            else:
                L.log('L2: no free place for the required name %r on the body either (recorded)' % text_of)
            rec.extra.setdefault('labels_left_out', []).append(key)
            if left is None:
                left = key
            continue
        info = got[1]
        ceiling = min(ceiling, info['font'].size)
        if first_size == float('inf'):
            first_size = info['font'].size
        if not any(tg == ('label', key) for tg in occ.hard_tags):
            occ.add_hard(info['poly'], tag=('label', key))
        placed[key] = info
    # drawn in the order of the names, once every place is settled
    for key in order:
        if key not in placed:
            continue
        info = placed[key]
        poly, cc, font, w, h, style, text = (info[k] for k in ('poly', 'cc', 'font', 'w', 'h', 'style', 'text'))
        word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
        draw['labels'].append((style, text.upper() if style == 'ribbon' else text, font.size,
                               tuple(np.asarray(cc, float)), w, h))
        text = text.replace('\n', ' ')      # a pill on two lines is one name in the records
        if key == 'hub':
            wa = nav(world, hub['centre_px']).tolist()
            fpw = [nav(world, hub['island_outline_px']).round(3).tolist()]
        else:
            en = next(e for e in kept if e['id'] == key)
            wa = nav(world, C.items[en['rep']]['centroid_px']).tolist()
            fpw = [p for m in en['members'] for p in poly_world(world, C.items[m]['footprint_px'])]
        lab = rec.add_label('lab_%s' % key, text, key, True, poly, word_h, font.size, key, wa, footprint_world=fpw,
                            style=style, ink='#ffffff' if style in ('banner', 'ribbon') else COL['text'],
                            weight='bold %d' % font.size, cls='full name')
        if style == 'ribbon':
            lab['area_label'] = True
        labels_on.append(key)
    for a in world.areas:
        if a['id'] not in area_polys or a['landmark']:
            continue
        text = a['labels']['L2'].upper()
        # no larger than the first name of the prominence order (I9 "the first entry has the largest label")
        font = fonts.get('typeset', min(P['L2_banner_px'], first_size))
        tw, th = text_size(font, text)
        w, h = tw + 80, th + 30
        occ2 = _with(occ, [paths_u, markers_u, road_u])
        poly, cc = place_box(occ2, area_polys[a['id']], w, h, body, th, others=[], on_target=True)
        if poly is None:
            poly, cc = place_box(_with(occ, [paths_u, markers_u]), area_polys[a['id']], w, h, body, th, others=[],
                                 on_target=True)
        if poly is None:
            rec.extra.setdefault('labels_left_out', []).append(a['id'])
            # 1.8.0 (round 5; D.3, I21): a named area whose ribbon finds no free place on its area is left to the
            # legend as a landmark's name is: its number, a numbered marker on its area and a legend entry
            area_to_legend(rec, occ, a['id'], area_polys[a['id']], body, [paths_u, road_u], numbers, draw)
            continue
        word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
        draw['labels'].append(('ribbon', text, font.size, tuple(np.asarray(cc, float)), w, h))
        occ.add_hard(poly, tag='label')
        rec.add_label('lab_%s' % a['id'], a['labels']['L2'], a['id'], True, poly, word_h, font.size, a['id'],
                      nav(world, np.array(a['footprint_px'].representative_point().coords[0])).tolist(),
                      footprint_world=poly_world(world, a['footprint_px']), style='ribbon', ink='#ffffff',
                      weight='bold %d' % font.size, cls='full name')
        rec.labels[-1]['area_label'] = True
    # ---- the exit words: an edge label beside its arrow on the body, no larger than the names (I9); a word with no
    # free place clear of the paths is tried smaller (exit_word_shrink), then over the paths
    for g in exit_groups:
        def measure(mult):
            font = fonts.get('typeset', min(pill_px, ceiling) * mult)
            tw, th = text_size(font, g['text'])
            return [(tw + 44, th + 26, font.getbbox('Hg')[3] - font.getbbox('Hg')[1], (font, tw + 44, th + 26, mult))]
        others = EW.competitors(rec, g, [g_ for k2, g_ in others_all.items() if k2 != g['key'] and
                                         k2 not in area_polys])
        poly, cc, got, _ = EW.place(g, EW.sizes(P, rec, measure), body, others,
                                    [(_with(occ, [paths_u, markers_u]), None), (occ, None)])
        if poly is None:
            L.log('L2: no free place for the exit word %r beside its arrow (recorded)' % g['text'])
            rec.extra.setdefault('labels_left_out', []).append(g['key'])
            continue
        font, w, h, mult = got
        word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
        if mult < 1.0:
            rec.extra.setdefault('labels_shrunk', {})[g['key']] = round(mult, 3)
        draw['labels'].append(('pill', g['text'], font.size, tuple(cc), w, h))
        occ.add_hard(poly, tag='label')
        lab = rec.add_label('lab_%s' % g['key'], g['text'], g['key'], True, poly, word_h, font.size, g['key'],
                            EW.anchor_world(world, g), world_position=EW.anchor_world(world, g), style='pill',
                            ink=COL['text'], weight='bold %d' % font.size, cls='exit word')
        EW.record(world, rec, g, lab)
    # ---- trees: at most 70 illustrated canopies at true places (priority island, lawns, then farthest-point)
    occ = occ.without(drop_tags=('compass',))
    trees_drawn = _trees(L, rec, Wu, occ, paths_u, road_u, markers_u, rng)
    draw['trees'] = trees_drawn
    # ---- compass rose (top-right) and the approximate ruler (D.7, drawn last)
    x0, y0, x1, y1 = body
    cr = np.array([x1 - 150, y0 + 150])
    occ.add_hard(Point(*cr).buffer(120), tag='compass')
    draw['furniture'].append(('compass', cr))
    rec.add_item('symbol', 'compass', Point(*cr).buffer(120), note='8-point compass rose')
    sb = _ruler(L, rec, occ, draw, fonts) if P['scale_info']['L2'] != PM.SCALE_NONE else \
        {'scale_bar': None, 'scale_info': PM.SCALE_NONE}
    rec.extra['scale'] = sb
    # 1.8.0 (2.1, I29): whether the page carries a scale bar (L2 is out of scale: none by default)
    rec.extra['scale_bar_drawn'] = bool(sb.get('scale_bar'))
    rec.extra['north_sign'] = True
    rec.extra['draw'] = draw
    rec.extra['paths_union'] = None
    # ---- check data
    terms = {en.get('front_node_int') for en in kept}
    terms |= {n for n in hub.get('arm_terminals', []) if n in rec.nodes}
    terms |= {ex['node'] for ex in rec.exits if ex.get('node') is not None}
    rec.extra['terminals'] = sorted(t for t in terms if t in rec.nodes)
    rec.extra['distortion'] = S.distortion_data(L, rec, W)
    rec.extra['fold'] = winfo['fold']
    rec.extra['hub'] = {'kind': hub['kind'], 'island_page_area_px2': float(hub_glyph.area) if hub_glyph else None,
                        'ring_enlarge': P['ring_enlarge']['L2'],
                        'note': 'an island hub is drawn as its warped island with trees, no ring walkway, no spokes'}
    words = sum(len(re.findall(r'[A-Za-z0-9]+', l['text'])) for l in rec.labels)
    rec.extra['words_on_body'] = words
    rec.extra['lines_drawn'] = len(rec.edges)
    rec.content = {'landmarks': [en['id'] for en in kept], 'areas': list(area_polys),
                   'exits': [ex['node'] for ex in rec.exits if ex.get('node') is not None],
                   'road_exits': [ex['road'] for ex in rec.exits if ex['kind'] == WD.EXIT_ROAD],
                   'nodes': sorted(rec.nodes), 'gstar_nodes': covered_nodes(world, rec),
                   'gstar_edges_used': sorted({x for e in rec.edges for x in e['gstar_edges']}),
                   'edges': sorted(world.G.edges), 'labels': labels_on, 'trees': len(trees_drawn),
                   'buildings': len(ctx_glyphs)}
    pw, wd = S.warp_data_reused(L, rec, W, early_pw)
    rec.piecewise = pw
    rec.extra.update(wd)
    rec.extra['scale_spread'] = S.scale_spread(L, rec, W)
    rec.extra['layout'] = {'pins': L.lay_rec.get('pins'), 'active_set': L.lay_rec.get('active_set'),
                           'noise_seed': P['seed'] + 2, 'fraction': f, 'scale': L.lay_rec.get('scale'),
                           'iterations': len(L.lay_rec.get('iterations', []))}
    rec.extra['drawn_graph_note'] = 'L2 paths are the W images of the G* ways'
    rec.extra['label_table'] = label_table(world, 'L2')
    return rec


def area_to_legend(rec, occ, key, target, body, avoid, numbers, draw):
    """1.8.0 (round 5; D.3, I21): a named area whose ribbon finds no free place on its area is left to the legend as a
    landmark's name is (D.3: every named place has a numbered marker and a legend entry; a name with no free place on
    the body is named by them only): it takes the number after the last one given, a numbered marker (54 px) at the
    nearest free place on its area to the area's representative point (clear of `avoid` first, else of the hard
    obstacles only; with none, at that point, recorded) and an entry in the legend (_legend). Returns the number."""
    num = max(numbers.values(), default=0) + 1
    numbers[key] = num
    mc, how = None, 'on its area'
    for o_ in (_with(occ, avoid), occ):
        p_, c_ = place_box(o_, target, 54, 54, body, 54, others=[], on_target=True)
        if p_ is not None:
            mc = np.asarray(c_, float)
            break
    if mc is None:
        mc = np.array(target.representative_point().coords[0], float)
        how = 'no free place on its area: at its representative point'
    mk = Point(*mc).buffer(27)
    draw['markers'].append((mc, num))
    occ.add_hard(mk, tag=('marker', key))
    rec.add_item('marker', key, mk, ink=COL['marker'], width=54, note='numbered marker %d' % num)
    rec.extra.setdefault('legend_areas', {})[key] = {'number': num, 'marker': how}
    return num


def _with(occ, extra):
    o2 = Occupancy()
    for g, t in zip(occ.hard, occ.hard_tags):
        o2.add_hard(g, t)
    for g in extra:
        if g is not None and not g.is_empty:
            o2.add_hard(g, 'extra')
    for g in occ.soft:
        o2.add_soft(g)
    return o2


def _trees(L, rec, Wu, occ, paths_u, road_u, markers_u, rng):
    world, P = L.world, L.P
    hub = world.hub
    x0, y0, x1, y1 = L.body
    isl = Polygon(hub['island_outline_px']) if (hub.get('island_outline_px') is not None and
                                                hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND)) else None
    lawn = world.surf.lawn
    cands = []
    for t in world.trees:
        p = np.asarray(t['p'], float)
        q = Wu(p)[0]
        if not (x0 + 30 <= q[0] <= x1 - 30 and y0 + 30 <= q[1] <= y1 - 30):
            continue
        u, v = int(round(p[0])), int(round(p[1]))
        on_isl = isl is not None and isl.contains(Point(*p))
        on_lawn = 0 <= v < lawn.shape[0] and 0 <= u < lawn.shape[1] and bool(lawn[v, u])
        cands.append((0 if on_isl else (1 if on_lawn else 2), t['id'], q))
    cands.sort(key=lambda c: (c[0], c[1]))
    blockers = unary_union([paths_u, road_u, markers_u] + list(occ.hard))
    chosen = []
    maxn = P['trees_L2_max']
    for prio in (0, 1, 2):
        group = [c for c in cands if c[0] == prio]
        # farthest-point thinning, seeded order by id
        while group and len(chosen) < maxn:
            if not chosen:
                pick = group[0]
            else:
                cp = np.array([c[2] for c in chosen])
                dists = [np.min(np.hypot(*(cp - c[2]).T)) for c in group]
                pick = group[int(np.argmax(dists))]
            group.remove(pick)
            r = float(rng.uniform(16, 26))
            disc = Point(*pick[2]).buffer(r + 4)
            if disc.intersects(blockers):
                continue
            if chosen and np.min(np.hypot(*(np.array([c[2] for c in chosen]) - pick[2]).T)) < 2 * r + 4:
                continue
            chosen.append((prio, pick[1], pick[2], r))
            rec.add_item('tree', pick[1], Point(*pick[2]).buffer(r), ink='#3f7f2f', width=None,
                         note='illustrated canopy')
            occ.add_hard(Point(*pick[2]).buffer(r), tag='tree')
    return [(c[2], c[3]) for c in chosen]


def _ruler(L, rec, occ, draw, fonts):
    world = L.world
    B = world.scale_B
    vals = [polyline_length(e['polyline']) / max(e['true_length_m'], 1e-9) for e in rec.edges]
    ppm = float(np.median(vals)) if vals else L.px_per_m_sim
    Lb = B * ppm
    font = fonts.get('typeset', 40)
    text = WD.APPROX_B % B
    tw, th = text_size(font, text)
    bw, bh = max(Lb, tw) + 40, 54 + th + 40
    x0, y0, x1, y1 = L.body
    m = world.P['scale_corner_margin_px']
    corners = [('bottom-left', x0 + m, y1 - m - bh), ('bottom-right', x1 - m - bw, y1 - m - bh),
               ('top-left', x0 + m, y0 + m), ('top-right', x1 - m - bw, y0 + m)]
    allink = unary_union(occ.hard + occ.soft)
    choice = None
    for name, bx, by in corners:
        if not sbox(bx - m, by - m, bx + bw + m, by + bh + m).intersects(allink):
            choice = (name, bx, by)
            break
    if choice is None:
        # D.7: under the frame, never over ink: the legend panel under the body is occupied, so the ruler goes below
        # the legend, which ends higher to leave it room above the note (always visible)
        Hm = L.master[1]
        gap = 20
        rec.extra['legend_bottom'] = Hm - LEGEND_FOOT - bh - 2 * gap
        choice = ('under the frame, below the legend', x0 + 40, Hm - LEGEND_FOOT - bh - gap)
    name, bx, by = choice
    xa, ya = bx + 20, by + th + 30
    draw['furniture'].append(('ruler', np.array([xa, ya]), Lb, text, font.size))
    boxg = sbox(bx, by, bx + bw, by + bh)
    occ.add_hard(boxg, tag='scale')
    rec.add_item('symbol', 'scale_bar', boxg, ink=COL['ruler'], note='approximate %g m ruler' % B, text=text)
    return {'scale_bar': {'B_m': B, 'px': Lb, 'px_per_m': ppm, 'ends': [[xa, ya], [xa + Lb, ya]],
                          'box_px': list(boxg.bounds), 'corner': name, 'words': text.split(),
                          'scale_info': L.P['scale_info']['L2']}}


# ------------------------------------------------------------------------------------------------
# rendering


def _poly_pts(g):
    return [tuple(p) for p in np.array(g.exterior.coords)]


def _fill(d, geom, fill, outline=None, width=1):
    for g in getattr(geom, 'geoms', [geom]):
        if g.is_empty or g.geom_type != 'Polygon':
            continue
        d.polygon(_poly_pts(g), fill=fill, outline=outline, width=width)
        for h in g.interiors:
            d.polygon([tuple(p) for p in np.array(h.coords)], fill=None, outline=outline, width=width)


def _warped_mask(L, W, mask, step=8, outside=0):
    """A world mask through W^-1 onto the page body (nearest of an inverse grid every `step` px, upsampled); a page
    point whose world point lies outside the frame takes `outside` (0 or 255)."""
    x0, y0, x1, y1 = [int(round(v)) for v in L.body]
    us = np.arange(x0, x1 + step, step, dtype=np.float64)
    vs = np.arange(y0, y1 + step, step, dtype=np.float64)
    U, V = np.meshgrid(us, vs)
    pts = np.stack([U.ravel(), V.ravel()], 1)
    if not hasattr(L, '_inv_cache'):
        L._inv_cache = {}
    key = (id(W), step)
    if key not in L._inv_cache:
        w, _ = W.inv(pts)
        L._inv_cache[key] = w
    w = L._inv_cache[key]
    mx = w[:, 0].reshape(U.shape).astype(np.float32)
    my = w[:, 1].reshape(U.shape).astype(np.float32)
    Wd, Hd = x1 - x0, y1 - y0
    mx = cv2.resize(mx, (Wd, Hd), interpolation=cv2.INTER_LINEAR)
    my = cv2.resize(my, (Wd, Hd), interpolation=cv2.INTER_LINEAR)
    out = cv2.remap(mask.astype(np.uint8) * 255, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT,
                    borderValue=outside)
    return out, (x0, y0)


def render(L, rec):
    world, P, fonts = L.world, L.P, L.fonts
    Wm, Hm = L.master
    rng = np.random.default_rng(P['seed'] + 200)
    draw = rec.extra['draw']
    img = Image.new('RGBA', (Wm, Hm), HEX(COL['page']) + (255,))
    x0, y0, x1, y1 = [int(round(v)) for v in L.body]
    # body: saturated park green, or the walking paths' light tan where the sidewalk role makes the larger part of the
    # walkable surface (D.3, `body_paint`), subtly mottled
    n = rng.normal(0, 1, ((y1 - y0) // 40 + 2, (x1 - x0) // 40 + 2)).astype(np.float32)
    n = cv2.GaussianBlur(cv2.resize(n, (x1 - x0, y1 - y0), interpolation=cv2.INTER_CUBIC), (0, 0), 18)
    n = n / max(np.abs(n).max(), 1e-6)
    body_hex = (rec.extra.get('body_paint') or {}).get('colour', COL['body'])
    bodyc = np.array(HEX(body_hex), np.float32)[None, None, :] * (1 + 0.045 * n[..., None])
    arr = np.array(img).astype(np.float32)
    arr[y0:y1, x0:x1, :3] = np.clip(bodyc, 0, 255)
    img = Image.fromarray(arr.astype(np.uint8))
    # G.1: the role none (no geometry, the outside of a building) is not part of the area and is drawn as nothing: the
    # paper, not the park green (and so is the page beyond the frame when the area has such pixels)
    if world.surf.none.any():
        nm, (ox, oy) = _warped_mask(L, _UnrotW(rec.warp), world.surf.none, outside=255)
        arr = np.array(img)
        sub = arr[oy:oy + nm.shape[0], ox:ox + nm.shape[1]]
        sub[nm > 127] = HEX(COL['page']) + (255,)
        img = Image.fromarray(arr)
    d = ImageDraw.Draw(img, 'RGBA')
    # area blobs
    for blob, colr, kind in draw['areas']:
        rim = {WD.WATER: (HEX(COL['blue_rim']), 9), WD.YARD: (HEX(COL['closed_rim']), 7)}.get(
            kind, (tuple(int(c * 0.85) for c in HEX(colr)), 5))
        _fill(d, blob, HEX(colr) + (255,), outline=rim[0] + (255,), width=rim[1])
    # roads as grey bands (W of the road class), outline, faint dashed centre line
    W = rec.warp
    rm, (ox, oy) = _warped_mask(L, _UnrotW(W), world.surf.road)
    rm = cv2.GaussianBlur(rm, (0, 0), 1.2)
    band = rm > 127
    rim = cv2.morphologyEx(band.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((5, 5), np.uint8)) > 0
    arr = np.array(img)
    sub = arr[oy:oy + band.shape[0], ox:ox + band.shape[1]]
    sub[band] = HEX(COL['road']) + (255,)
    sub[rim] = HEX(COL['road_rim']) + (255,)
    img = Image.fromarray(arr)
    d = ImageDraw.Draw(img, 'RGBA')
    for pl in draw['centre_lines']:
        _dash(d, pl, HEX(COL['centre_line']) + (200,), 4, 28, 26)
    # walls (D.3): thin dark lines along the wall role, under the paths and buildings as the roads are
    for pl in draw.get('walls', []):
        d.line([tuple(map(float, p)) for p in pl], fill=HEX(COL['wall']) + (255,), width=int(WALL_W), joint='curve')
    # lots with tiny cars and a P icon
    car_cols = [(196, 64, 52, 255), (58, 98, 160, 255)]
    for g, k_, ncar in draw['lots'] + draw.get('lots_context', []):
        _fill(d, g, HEX(COL['lot']) + (255,), outline=HEX(COL['lot_rim']) + (255,), width=4)
        parts = sorted(getattr(g, 'geoms', [g]), key=lambda p: -p.area)
        cars = 0
        tot = sum(p.area for p in parts)
        for p in parts:
            k = max(1, int(round(ncar * p.area / tot))) if cars < ncar else 0
            rr = S.min_rect(p)
            pts = np.array(rr.exterior.coords)[:4]
            e1, e2 = pts[1] - pts[0], pts[2] - pts[1]
            long_e, short_e = (e1, e2) if np.hypot(*e1) >= np.hypot(*e2) else (e2, e1)
            ang = math.degrees(math.atan2(-long_e[1], long_e[0]))
            for i in range(k):
                if cars >= ncar:
                    break
                t = (i + 0.5) / k
                cc = np.array(rr.centroid.coords[0]) + (t - 0.5) * long_e
                car = _rot_rect(cc, 30, 16, ang + 90)
                if p.buffer(-2).contains(Polygon(car)):
                    d.polygon(car, fill=car_cols[cars % 2], outline=(40, 40, 40, 255))
                    cars += 1
        # P circle icon at the lot (a landmark's lot: not at the pieces of it drawn as lots of no name)
        if not str(k_).endswith('#context'):
            pc = np.array(g.representative_point().coords[0])
            _p_icon(d, fonts, pc, 30)
    # paths (tan, outlined): the union of the widened ways, filled as polygons; zebra stripes on the crossings
    lines = [LineString(pl) for pl in draw['paths'] if len(pl) >= 2]
    if lines:
        arr = np.array(img)
        _fill_mask(arr, unary_union([l.buffer(PATH_W / 2 + 4, cap_style=1, join_style=1) for l in lines]),
                   HEX(COL['path_rim']))
        _fill_mask(arr, unary_union([l.buffer(PATH_W / 2, cap_style=1, join_style=1) for l in lines]), HEX(COL['path']))
        img = Image.fromarray(arr)
        d = ImageDraw.Draw(img, 'RGBA')
    for pl in draw['zebras']:
        _zebra(d, pl)
    # the hub island, planted
    if draw['hub'] is not None:
        if draw.get('hub_kind') == WD.HUB_SQUARE:
            # a square hub is paved, not planted
            _fill(d, draw['hub'], HEX(COL['paved']) + (255,), outline=tuple(int(c * 0.8) for c in HEX(COL['paved']))
                  + (255,), width=6)
        else:
            _fill(d, draw['hub'], HEX(COL['grass']) + (255,), outline=(70, 120, 50, 255), width=6)
    # trees
    for q, r in draw['trees']:
        _tree(d, q, r)
    # 1.6.0 (D.3): the flat labelled boxes of the landmarks whose role is not building, each with its glyph
    for base, gid, k_, fr in draw.get('boxes', []):
        _fill(d, base, HEX(COL['box']) + (255,), outline=HEX(COL['box_rim']) + (255,), width=4)
        if gid:
            ok_ = GL.draw_glyph(d, np.array(base.exterior.coords)[:4], gid, HEX(COL['glyph']) + (255,), front=fr)
            lf = rec.extra.get('landmark_forms', {}).get(k_)
            if lf is not None:
                lf['glyph_drawn'] = bool(ok_)
    # buildings, north first (2.5D, viewer south)
    for base, h, fam, glass, k_, is_lm in sorted(draw['buildings'], key=lambda b: b[0].bounds[3]):
        _model(d, base, h, fam, glass, rng)
    # spires (tall thin objects), south last
    for p_, hgt, fam, mid, kind in sorted(draw['spires'], key=lambda t: (t[0][1], t[3])):
        _spire(d, p_, hgt, fam, rng)
    # icons and markers
    for c, r_ic, kind, mid in draw['icons']:
        _point_icon(d, fonts, c, r_ic, kind)
    for c, num in draw['markers']:
        d.ellipse([c[0] - 27, c[1] - 27, c[0] + 27, c[1] + 27], fill=HEX(COL['marker']) + (255,),
                  outline=(255, 255, 255, 255), width=5)
        f = fonts.get('typeset', 32)
        d.text((c[0], c[1]), str(num), font=f, fill=(255, 255, 255, 255), anchor='mm')
    # labels
    for style, text, size, cc, w, h in draw['labels']:
        f = fonts.get('typeset', size)
        x, y = cc
        if style == 'banner':
            d.rounded_rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2], radius=14,
                                fill=HEX(COL['hub_banner']) + (255,), outline=(255, 255, 255, 255), width=5)
            d.text((x, y), text, font=f, fill=(255, 255, 255, 255), anchor='mm')
        elif style == 'ribbon':
            notch = 18
            d.polygon([(x - w / 2, y - h / 2), (x + w / 2, y - h / 2), (x + w / 2 - notch, y), (x + w / 2, y + h / 2),
                       (x - w / 2, y + h / 2), (x - w / 2 + notch, y)], fill=HEX(COL['ribbon']) + (255,))
            d.text((x, y), text, font=f, fill=(255, 255, 255, 255), anchor='mm')
        else:
            lines_ = text.split('\n')
            d.rounded_rectangle([x - w / 2, y - h / 2, x + w / 2, y + h / 2],
                                radius=h / 2 if len(lines_) == 1 else min(h, 2 * (h - 26)) / 4,
                                fill=HEX(COL['pill']) + (240,), outline=HEX(COL['pill_rim']) + (255,), width=3)
            if len(lines_) == 1:
                d.text((x, y), text, font=f, fill=HEX(COL['text']) + (255,), anchor='mm')
            else:
                lh = (f.getbbox('Hg')[3] - f.getbbox('Hg')[1]) * 1.25
                for i_, l_ in enumerate(lines_):
                    d.text((x, y + (i_ - (len(lines_) - 1) / 2.0) * lh), l_, font=f, fill=HEX(COL['text']) + (255,),
                           anchor='mm')
    # furniture: compass, ruler (a ruler under the frame is drawn after the page around the body, below)
    for item in draw['furniture']:
        if item[0] == 'compass':
            _compass(d, fonts, item[1])
        elif item[0] == 'ruler' and item[1][1] <= y1:
            _, a, Lb, text, size = item
            _ruler_draw(d, fonts, a, Lb, text, size)
    # frame, title banner, legend, note
    # everything outside the body is page: clip what spilled over the frame (buildings cut by the frame)
    pc = HEX(COL['page']) + (255,)
    d.rectangle([0, 0, Wm, y0 - 1], fill=pc)
    d.rectangle([0, y1 + 1, Wm, Hm], fill=pc)
    d.rectangle([0, 0, x0 - 1, Hm], fill=pc)
    d.rectangle([x1 + 1, 0, Wm, Hm], fill=pc)
    for c, side in draw['exits']:
        _exit_box(d, c, side)
    d.rectangle([x0, y0, x1, y1], outline=(60, 72, 50, 255), width=6)
    _title(d, fonts, world.titles.get('L2'), Wm, y0)
    _legend(L, rec, d, fonts, Wm, Hm)
    for item in draw['furniture']:
        if item[0] == 'ruler' and item[1][1] > y1:
            _, a, Lb, text, size = item
            _ruler_draw(d, fonts, a, Lb, text, size)
    rec.image = img.convert('RGB')
    rec.extra.pop('draw', None)
    L.__dict__.pop('_inv_cache', None)
    return rec.image


def _fill_mask(arr, geom, colour):
    """Fill a (multi)polygon with holes into an RGBA array (exteriors 1, holes 0, then the colour where 1)."""
    m = np.zeros(arr.shape[:2], np.uint8)
    for g in getattr(geom, 'geoms', [geom]):
        if g.is_empty or g.geom_type != 'Polygon':
            continue
        cv2.fillPoly(m, [np.round(np.array(g.exterior.coords) * 4).astype(np.int32)], 1, cv2.LINE_AA, shift=2)
        for h in g.interiors:
            cv2.fillPoly(m, [np.round(np.array(h.coords) * 4).astype(np.int32)], 0, cv2.LINE_AA, shift=2)
    arr[m > 0, :3] = colour
    arr[m > 0, 3] = 255


class _UnrotW:
    """L2 has no page rotation: W itself (kept as a wrapper so the inverse map is cached per attempt)."""

    def __init__(self, W):
        self.W = W

    def inv(self, p):
        return self.W.inv(p)


def _rot_rect(c, w, h, ang):
    a = math.radians(ang)
    cs, sn = math.cos(a), math.sin(a)
    pts = []
    for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        pts.append((c[0] + cs * dx + sn * dy, c[1] - sn * dx + cs * dy))
    return pts


def _dash(d, pl, col, w, on, off):
    pts = np.asarray(pl, float)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = 0.0
    while t < cum[-1]:
        t2 = min(cum[-1], t + on)
        a = (np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1]))
        b = (np.interp(t2, cum, pts[:, 0]), np.interp(t2, cum, pts[:, 1]))
        d.line([a, b], fill=col, width=w)
        t += on + off


def crossing_runs(world, pts):
    """1.6.2 (D.3, G.3): a crossing's own extent, the stretches of its true polyline (capture px) over the carriageway
    (the road mask of B.1), densified to one capture pixel; a gap off the road shorter than kerb_width_u (a speck of
    paint, the kerb's edge) is bridged; [] when no stretch lies on the road."""
    road = world.surf.road
    N = road.shape[0]
    pts = S.densify(np.asarray(pts, float), 1.0)
    uv = np.clip(np.round(pts).astype(int), 0, N - 1)
    on = road[uv[:, 1], uv[:, 0]]
    idx = np.nonzero(on)[0]
    if not len(idx):
        return []
    gap = um(world.P, 'kerb_width_u') / world.mpp
    runs, start, prev = [], idx[0], idx[0]
    for i in idx[1:]:
        if i - prev > gap + 1:
            runs.append((start, prev))
            start = i
        prev = i
    runs.append((start, prev))
    return [pts[a:b + 1] for a, b in runs if b > a]


def _zebra(d, pl):
    pts = np.asarray(pl, float)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    for t in np.arange(10, L - 5, 16):
        a = np.array([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])
        b = np.array([np.interp(min(L, t + 1), cum, pts[:, 0]), np.interp(min(L, t + 1), cum, pts[:, 1])])
        dv = b - a
        dv = dv / max(np.hypot(*dv), 1e-9)
        nv = np.array([-dv[1], dv[0]])
        p1, p2 = a - nv * (PATH_W / 2 - 4), a + nv * (PATH_W / 2 - 4)
        d.line([tuple(p1), tuple(p2)], fill=(255, 255, 255, 255), width=8)
        d.line([tuple(p1 + dv * 8), tuple(p2 + dv * 8)], fill=(120, 120, 116, 255), width=6)


def _tree(d, q, r):
    x, y = q
    d.ellipse([x - r + 0.35 * r, y - r + 0.35 * r, x + r + 0.35 * r, y + r + 0.35 * r], fill=(46, 92, 38, 150))
    d.ellipse([x - r, y - r, x + r, y + r], fill=(58, 120, 46, 255))
    r2 = 0.62 * r
    d.ellipse([x - 0.3 * r - r2, y - 0.3 * r - r2, x - 0.3 * r + r2, y - 0.3 * r + r2], fill=(104, 168, 76, 255))


def _model(d, base, h, fam, glass, rng):
    roof_c, wall_c = ROOFS.get(fam, ROOFS['grey'])
    roof_c, wall_c = HEX(roof_c), HEX(wall_c)
    b = np.array(base.exterior.coords)[:4]
    r = b - np.array([0, h])
    # walls facing down-page: for each base edge whose outward normal points down-page, the quad base edge -> roof edge
    cen = b.mean(0)
    quads = []
    for i in range(4):
        p, q = b[i], b[(i + 1) % 4]
        mid = (p + q) / 2
        nrm = np.array([-(q - p)[1], (q - p)[0]])
        if np.dot(nrm, mid - cen) < 0:
            nrm = -nrm
        if nrm[1] > 0:
            shade = 0.78 if nrm[0] > 0 else 0.92
            col = tuple(int(c * shade) for c in wall_c) + (255,)
            quads.append(([tuple(p), tuple(q), tuple(q - [0, h]), tuple(p - [0, h])], col, p, q))
    for qd, col, p, q in quads:
        d.polygon(qd, fill=col, outline=(90, 80, 70, 255))
        # 2-4 windows per facade
        L = np.hypot(*(q - p))
        nw = int(np.clip(L // 70, 2, 4))
        for k in range(nw):
            t = (k + 0.5) / nw
            c = p + (q - p) * t - np.array([0, h * 0.55])
            ww, wh = min(16, L / (nw * 2.5)), h * 0.32
            d.rectangle([c[0] - ww / 2, c[1] - wh / 2, c[0] + ww / 2, c[1] + wh / 2], fill=(120, 150, 175, 255))
    d.polygon([tuple(p) for p in r], fill=roof_c + (255,), outline=(80, 70, 60, 255))
    e1, e2 = r[1] - r[0], r[2] - r[1]
    if glass:
        for t in np.linspace(0.2, 0.8, 4):
            d.line([tuple(r[0] + e1 * t), tuple(r[3] + e1 * t)], fill=(220, 235, 245, 255), width=3)
    elif h < 60:
        # pitched roof: a ridge along the long axis, the far half darker
        if np.hypot(*e1) >= np.hypot(*e2):
            a, bq = r[0] + e2 / 2, r[1] + e2 / 2
            half = [tuple(r[0]), tuple(r[1]), tuple(bq), tuple(a)]
        else:
            a, bq = r[0] + e1 / 2, r[3] + e1 / 2
            half = [tuple(r[0]), tuple(a), tuple(bq), tuple(r[3])]
        d.polygon(half, fill=tuple(int(c * 0.86) for c in roof_c) + (255,))
        d.line([tuple(a), tuple(bq)], fill=(70, 60, 50, 255), width=3)


def _spire(d, p, hgt, fam, rng):
    """D.3: a spire of 7-9 stacked, slightly rotated, tapering ellipses in the roof colour family (neutral grey
    without one) on a round plinth, a soft shadow to the south-east."""
    roof = HEX(ROOFS.get(fam or 'grey', ROOFS['grey'])[0])
    x, y = float(p[0]), float(p[1])
    d.ellipse([x - 8, y - 6, x + 52, y + 18], fill=(38, 60, 30, 80))
    d.ellipse([x - 28, y - 10, x + 28, y + 12], fill=(176, 170, 156, 255), outline=(112, 106, 96, 255), width=3)
    n = int(rng.integers(7, 10))
    top = hgt - 22.0
    for k in range(n):
        t = k / max(n - 1, 1)
        cy = y - 8 - t * top
        rx = 22.0 * (1 - 0.6 * t)
        ry = 0.62 * top / n + 3
        a = math.radians(float(rng.uniform(-9, 9)))
        th = np.linspace(0, 2 * math.pi, 28, endpoint=False)
        ex, ey = rx * np.cos(th), ry * np.sin(th)
        pts = [(x + ex[i] * math.cos(a) - ey[i] * math.sin(a), cy + ex[i] * math.sin(a) + ey[i] * math.cos(a))
               for i in range(len(th))]
        shade = 0.84 if k % 2 else 1.0
        d.polygon(pts, fill=tuple(int(c * shade) for c in roof) + (255,), outline=tuple(int(c * 0.6) for c in roof)
                  + (255,))


def _p_icon(d, fonts, c, r):
    d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=(47, 109, 181, 255), outline=(255, 255, 255, 255), width=4)
    d.text((c[0], c[1] + 1), WD.P_MARK, font=fonts.get('typeset', int(r * 1.3)), fill=(255, 255, 255, 255),
           anchor='mm')


def _point_icon(d, fonts, c, r, kind):
    """D.3 circled icons: a shelter, a panel ("i" / "AD" board), a kiosk, a fountain drawn as pictograms; any other
    point kind a circle with the capital initial of its kind word."""
    ic = HEX(COL['icon']) + (255,)
    x, y = float(c[0]), float(c[1])
    d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255), outline=ic, width=5)
    if kind in WD.PANEL_KINDS:
        bw, bh = 0.68 * r, 0.42 * r
        d.rectangle([x - bw, y - bh - 0.2 * r, x + bw, y + bh - 0.2 * r], fill=ic)
        d.line([(x, y + bh - 0.2 * r), (x, y + 0.8 * r)], fill=ic, width=5)
        t = WD.PANEL_MARK.get(kind, '')
        if t:
            d.text((x, y - 0.2 * r), t, font=fonts.get('typeset', int(0.55 * r)), fill=(255, 255, 255, 255),
                   anchor='mm')
    elif kind in WD.SHELTER_KINDS:
        # a shelter: a roof over a back wall on two posts, a bench
        d.polygon([(x - 0.72 * r, y - 0.42 * r), (x + 0.72 * r, y - 0.42 * r), (x + 0.6 * r, y - 0.6 * r),
                   (x - 0.6 * r, y - 0.6 * r)], fill=ic)
        d.rectangle([x - 0.55 * r, y - 0.42 * r, x + 0.55 * r, y + 0.1 * r], outline=ic, width=4)
        for sx in (-0.6, 0.6):
            d.line([(x + sx * r, y - 0.42 * r), (x + sx * r, y + 0.6 * r)], fill=ic, width=5)
        d.line([(x - 0.4 * r, y + 0.3 * r), (x + 0.4 * r, y + 0.3 * r)], fill=ic, width=5)
    elif kind == WD.KIOSK:
        d.rectangle([x - 0.5 * r, y - 0.2 * r, x + 0.5 * r, y + 0.6 * r], outline=ic, width=4)
        d.polygon([(x - 0.65 * r, y - 0.2 * r), (x + 0.65 * r, y - 0.2 * r), (x, y - 0.7 * r)], fill=ic)
    elif kind == WD.FOUNTAIN:
        d.chord([x - 0.7 * r, y - 0.1 * r, x + 0.7 * r, y + 0.7 * r], 0, 180, fill=ic)
        for sx in (-0.35, 0.0, 0.35):
            d.arc([x + sx * r - 0.25 * r, y - 0.75 * r, x + sx * r + 0.25 * r, y + 0.1 * r], 180, 360, fill=ic, width=4)
    else:
        d.text((x, y), kind[:1].upper(), font=fonts.get('typeset', int(r)), fill=ic, anchor='mm')


def _exit_box(d, c, side):
    x, y = c
    d.rounded_rectangle([x - 40, y - 40, x + 40, y + 40], radius=14, fill=(255, 255, 255, 255),
                        outline=HEX(COL['exit_rim']) + (255,), width=4)
    out = np.array(S.SIDE_OUT[side])
    nrm = np.array([-out[1], out[0]])
    tip = np.array(c) + out * 26
    tail = np.array(c) - out * 24
    d.line([tuple(tail), tuple(tip - out * 6)], fill=(60, 60, 60, 255), width=8)
    d.polygon([tuple(tip), tuple(tip - out * 20 + nrm * 16), tuple(tip - out * 20 - nrm * 16)], fill=(60, 60, 60, 255))


def _compass(d, fonts, c):
    x, y = c
    R, r = 110, 26
    for k in range(8):
        a = math.radians(90 - 45 * k)
        L = R if k % 2 == 0 else 0.62 * R
        tip = (x + L * math.cos(a), y - L * math.sin(a))
        left = (x + r * math.cos(a + math.pi / 2), y - r * math.sin(a + math.pi / 2))
        right = (x + r * math.cos(a - math.pi / 2), y - r * math.sin(a - math.pi / 2))
        col = (60, 60, 60, 255) if k % 2 == 0 else (140, 140, 140, 255)
        d.polygon([tip, left, (x, y)], fill=col)
        d.polygon([tip, right, (x, y)], fill=(250, 250, 245, 255), outline=col)
    d.ellipse([x - 12, y - 12, x + 12, y + 12], fill=(250, 250, 245, 255), outline=(60, 60, 60, 255), width=3)
    f = fonts.get('typeset', 34)
    d.text((x, y - R - 8), WD.NORTH_LETTER, font=f, fill=(40, 40, 40, 255), anchor='md')


def _ruler_draw(d, fonts, a, Lb, text, size):
    x, y = a
    hgt = 26
    d.rectangle([x, y, x + Lb, y + hgt], fill=HEX(COL['ruler']) + (255,), outline=HEX(COL['ruler_rim']) + (255,),
                width=4)
    for k in range(1, 4):
        xx = x + Lb * k / 4
        d.line([(xx, y), (xx, y + hgt)], fill=HEX(COL['ruler_rim']) + (255,), width=3)
    for xx in (x, x + Lb):
        d.line([(xx, y - 14), (xx, y + hgt + 14)], fill=HEX(COL['ruler_rim']) + (255,), width=5)
    d.text((x + Lb / 2, y - 18), text, font=fonts.get('typeset', size), fill=(60, 45, 25, 255), anchor='md')


def _title(d, fonts, title, Wm, y0):
    if not title:
        return
    f = fonts.get('typeset', 54)
    tw, th = text_size(f, title)
    w = tw + 160
    x = Wm / 2
    y = y0 / 2
    d.rounded_rectangle([x - w / 2, y - 64, x + w / 2, y + 64], radius=24, fill=HEX(COL['banner']) + (255,))
    d.text((x, y), title, font=f, fill=(255, 250, 235, 255), anchor='mm')


def _legend(L, rec, d, fonts, Wm, Hm):
    world = L.world
    x0, y0, x1, y1 = L.body
    top = y1 + 40
    bot = rec.extra.get('legend_bottom', Hm - LEGEND_FOOT)
    d.rounded_rectangle([x0, top, x1, bot], radius=20, fill=(255, 251, 240, 255), outline=(150, 130, 95, 255), width=4)
    size = L.P['L2_legend_px']
    f = fonts.get('typeset', size)
    d.text((x0 + 40, top + 24), world.titles.get('L2') or WD.LEGEND, font=f, fill=(40, 40, 40, 255))
    # the numbered entries, then one entry per icon, spire and mark the map draws (never a kind it does not show)
    draw = rec.extra['draw']
    entries = []
    nums = rec.extra.get('numbers', {})
    for k_ in world.prominence:
        if k_ in nums:
            en = next(e for e in world.Lambda if e['id'] == k_)
            entries.append(('num', nums[k_], en['labels']['L2']))
    # 1.8.0 (round 5): the named areas left to the legend (area_to_legend), after the places of the order
    for a in world.areas:
        if not a['landmark'] and a['id'] in nums:
            entries.append(('num', nums[a['id']], a['labels']['L2']))
    if draw['lots']:
        entries.append(('P', None, WD.L2_LEGEND_CAR_PARK))
    for k in sorted({ic[2] for ic in draw['icons']}):
        entries.append(('icon', k, WD.cap(k)))
    for k in sorted({sp[4] for sp in draw['spires']}):
        entries.append(('spire', k, WD.cap(k)))
    if draw['exits']:
        entries.append(('exit', None, WD.L2_LEGEND_EXIT))
    # two columns, more when the entries' rows (52 px each) would not fit the panel
    ncol = 2
    while ncol < 4 and int(math.ceil(len(entries) / ncol)) * 52 > bot - top - 90:
        ncol += 1
    rows = int(math.ceil(len(entries) / ncol))
    colw = (x1 - x0 - 80) / ncol
    rowh = max(52, (bot - top - 90) / max(rows, 1))
    for i, (kind, v, text) in enumerate(entries):
        cx = x0 + 40 + (i // rows) * colw
        cy = top + 100 + (i % rows) * rowh
        if kind == 'num':
            d.ellipse([cx, cy - 22, cx + 44, cy + 22], fill=HEX(COL['marker']) + (255,), outline=(255, 255, 255, 255),
                      width=4)
            d.text((cx + 22, cy), str(v), font=fonts.get('typeset', 26), fill=(255, 255, 255, 255), anchor='mm')
        elif kind == 'P':
            _p_icon(d, fonts, (cx + 22, cy), 22)
        elif kind == 'icon':
            _point_icon(d, fonts, (cx + 22, cy), 24, v)
        elif kind == 'spire':
            _spire(d, (cx + 22, cy + 22), 64, None, np.random.default_rng(0))
        elif kind == 'exit':
            d.rounded_rectangle([cx + 2, cy - 20, cx + 42, cy + 20], radius=8, fill=(255, 255, 255, 255),
                                outline=HEX(COL['exit_rim']) + (255,), width=3)
            d.line([(cx + 10, cy), (cx + 32, cy)], fill=(60, 60, 60, 255), width=5)
            d.polygon([(cx + 36, cy), (cx + 26, cy - 9), (cx + 26, cy + 9)], fill=(60, 60, 60, 255))
        d.text((cx + 64, cy), text, font=f, fill=(40, 40, 40, 255), anchor='lm')
    d.text((Wm / 2, Hm - 60), WD.NOTE_L2, font=fonts.get('typeset_regular', 30), fill=(90, 80, 60, 255),
           anchor='mm')
    rec.add_item('symbol', 'legend', sbox(x0, top, x1, bot), note='legend box (numbered places, icon entries)')
    wc = WD.count_words
    words = sum(wc(l['text']) for l in rec.labels)                       # names on the body
    words += len(draw['markers']) + len(draw['lots'])                     # marker numbers, the lots' P icons
    words += sum(1 for ic in draw['icons'] if WD.PANEL_MARK.get(ic[2]))  # "i" / "AD" boards
    words += sum(1 for ic in draw['icons'] if WD.draw_class(ic[2]) == WD.DRAW_POINT and ic[2] not in
                 WD.PANEL_KINDS + WD.SHELTER_KINDS + (WD.KIOSK, WD.FOUNTAIN))   # initials
    sb_ = rec.extra['scale']['scale_bar']
    words += 1 + (wc(' '.join(sb_['words'])) if sb_ else 0)               # compass N, the ruler's words
    words += 2 * wc(world.titles.get('L2'))                               # title banner, legend title
    words += sum(wc(str(e[2])) + (1 if e[0] in ('num', 'P') else 0) + (1 if e[0] == 'icon' and WD.PANEL_MARK.get(e[1])
                 else 0) for e in entries)
    words += wc(WD.NOTE_L2)                                               # the note
    rec.extra['words_on_page'] = words
    rec.add_item('symbol', 'note', sbox(Wm / 2 - 300, Hm - 80, Wm / 2 + 300, Hm - 40), note=WD.NOTE_L2)
    rec.extra['legend'] = [e[2] for e in entries]
