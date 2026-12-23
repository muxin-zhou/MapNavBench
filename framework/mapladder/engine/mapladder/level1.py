"""L1, the scale map drawn as a visitor map (D.2): the similarity, ground from the class roles, G* by kind."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, LineString, box as sbox
from shapely.ops import unary_union

from .landmarks import flat_form, polys_of
from . import glyphs as GL
from . import plazas as PZ
from .layout import LevelSim
from .level0 import arrow_poly, exit_positions
from .record import Record, covered_nodes, label_table
from .render import Occupancy, make_room, place_box, render_text, paste_centered, text_size
from . import params as PM
from . import roles as RL
from . import words as WD
from . import exitwords as EW
from .roles import R_CODE
from .spec import nav, poly_world
from .warp import SimWarp
from .params import um

HEX = lambda h: tuple(int(h[i:i + 2], 16) for i in (1, 3, 5))
COL = {'road': '#c3c7cf', 'line': '#ffffff', 'sidewalk': '#f4c48e', 'paved': '#d5cfc4', 'grass': '#cde3a4',
       'canopy': '#6fa84c', 'bays': '#a9b2c3', 'blue': '#9cc9e8', 'bldg': '#7b7b7b', 'fence': '#e08a3c',
       'way': '#d9472b', 'ground': '#ebe6dc', 'page': '#ffffff', 'closed': '#8a5a3a', 'road_exit': '#6e6e6e',
       'symbol': '#5b2a86', 'shelter': '#1f5fbf', 'panel': '#3b3b3b',
       # 1.6.0 (D.2): a landmark that is not a building, its true footprint outlined (a floor plan); doors as swings
       'furniture': '#fffdf7', 'furniture_rim': '#5e574c', 'glyph': '#6b6357', 'door': '#4a4a4a',
       # 1.8.0 (L0 over the real view): the outlines of the car parks, the canopies and the buildings
       'bays_rim': '#4f5d7a', 'canopy_rim': '#3f7f2a', 'bldg_rim': '#3c3c3c'}
# the outline of each area kind (4.2 "drawn with their true outline")
OUTLINE = {WD.LAWN: '#8fb36a', WD.SQUARE: '#a89e8e', WD.YARD: '#7a4a2a', WD.WATER: '#5f9cc6'}


def ground_layer(world, sim, W, H):
    """The body ground at 1:1 (L1 maps one capture pixel to s page px)."""
    s = world.surf
    role = s.role
    lut = np.zeros((len(R_CODE), 3), np.uint8)
    lut[:] = HEX(COL['ground'])
    lut[R_CODE[RL.ROAD]] = HEX(COL['road'])
    lut[R_CODE[RL.PARKING]] = HEX(COL['road'])
    lut[R_CODE[RL.ROAD_LINE]] = HEX(COL['line'])
    lut[R_CODE[RL.SIDEWALK]] = HEX(COL['sidewalk'])
    lut[R_CODE[RL.OPEN_GROUND]] = HEX(COL['paved'])
    lut[R_CODE[RL.LAWN]] = HEX(COL['grass'])
    lut[R_CODE[RL.WATER]] = HEX(COL['blue'])
    lut[R_CODE[RL.BUILDING]] = HEX(COL['bldg'])
    lut[R_CODE[RL.FENCE]] = HEX(COL['fence'])
    lut[R_CODE[RL.WALL]] = HEX(COL['fence'])
    # G.1: an opening is walkable ground; `none` is not part of the area and is drawn as nothing (the page)
    lut[R_CODE[RL.OPENING]] = HEX(COL['paved'])
    lut[R_CODE[RL.NONE]] = HEX(COL['page'])
    g = lut[role]
    g[s.lawn & (role == R_CODE[RL.OPEN_GROUND])] = HEX(COL['grass'])
    g[s.road_line_raw] = HEX(COL['line'])
    return g


def photo_ground(world, P, flat):
    """The body ground of L0 under L0_form = l1_over_real (1.8.0, mx 16 Nov): the real top view (L0's painted ground,
    D.1), with what is no part of the area (role none) as the blank page L1 draws; L1's ground colours are not laid over
    it: its area features, walls and fences are drawn as outlines (build_L1)."""
    from .level0 import paint_ground
    photo, _ = paint_ground(world, P)
    g = photo.copy()
    solid = world.surf.role == R_CODE[RL.NONE]
    g[solid] = flat[solid]
    return g


def build_L1(world, fonts, P, rec0, log, lv='L1'):
    """L1, or with lv = 'L0' (L0_form = l1_over_real) every layer of L1 drawn over the real top view (1.8.0, mx 16 Nov:
    M0 holds M1's ways, places and names): the same page, similarity, ways, footprints, doors, exits, names, title,
    north arrow and exact scale bar; its area features as OUTLINES, never fills (car parks, areas, canopies, floor-plan
    footprints, the hub's island), so that the real view shows under them; the legend names only what L0 draws."""
    photo = lv == 'L0'
    fill_a = 0 if photo else 255
    N = world.N
    Wm, Hm = P['page']['master_px']
    body = P['page']['body_px']['L1']
    rec = Record(lv, (Wm, Hm), tuple(P['page']['reader_px']))
    rec.body = body
    sim = LevelSim(N, body)
    rec.warp = SimWarp(sim.s, sim.off)
    rec.warp_type = 'similarity'
    rec.frame_extent_px = sim.s * N
    rec.frame_offset_px = tuple(sim.off)
    page = Image.new('RGB', (Wm, Hm), COL['page'])
    g = ground_layer(world, sim, Wm, Hm)
    if photo:
        g = photo_ground(world, P, g)
    if abs(sim.s - 1.0) < 1e-9:
        body_img = Image.fromarray(g)
    else:
        body_img = Image.fromarray(g).resize((int(round(N * sim.s)), int(round(N * sim.s))),
                                             Image.LANCZOS if photo else Image.NEAREST)
    page.paste(body_img, (int(round(sim.off[0])), int(round(sim.off[1]))))
    img = page.convert('RGBA')
    d = ImageDraw.Draw(img, 'RGBA')
    T = lambda p: np.atleast_2d(sim(np.asarray(p, float)))
    occ = Occupancy()
    legend = []
    # D.2 (1.5.0): each role named by the family of its class words (spec.legend_words)
    LG = dict(WD.L1_LEGEND, **getattr(world, 'legend_word_of', {}))
    role = world.surf.role
    present = lambda *rs: any(bool((role == R_CODE[r]).any()) for r in rs)  # noqa: E731
    # building outlines (true shapes from the class raster) as a darker edge
    bmask = world.surf.building.astype(np.uint8)
    cs, _ = cv2.findContours(bmask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    for c in cs:
        if cv2.contourArea(c) * world.mpp ** 2 < um(world.P, 'contour_min_u2'):
            continue
        pts = T(c[:, 0, :].astype(float))
        d.line([tuple(p) for p in np.vstack([pts, pts[:1]])], fill=(HEX(COL['bldg_rim']) + (255,)) if photo else
               (80, 80, 80, 255), width=4 if photo else 3)
    if photo:
        # L0 (1.8.0): the walls and fences as L1's lines along their edges over the real view, never filled
        wmask = np.isin(world.surf.role, [R_CODE[RL.FENCE], R_CODE[RL.WALL]]).astype(np.uint8)
        cs_w, _ = cv2.findContours(wmask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs_w:
            if len(c) < 2:
                continue
            pts = T(c[:, 0, :].astype(float))
            d.line([tuple(p) for p in np.vstack([pts, pts[:1]])], fill=HEX(COL['fence']) + (255,), width=3)
    # car parking bays hatched
    lots = [it for it in world.C.items if it['kind'] == WD.CAR_PARK]
    for cp in lots:
        for gg in polys_of(cp['footprint_px']):
            pts = T(np.array(gg.exterior.coords))
            if photo:
                # L0 (1.8.0): the car park's outline only
                d.line([tuple(p) for p in np.vstack([pts, pts[:1]])], fill=HEX(COL['bays_rim']) + (255,), width=5)
                continue
            d.polygon([tuple(p) for p in pts], fill=HEX(COL['bays']) + (fill_a,), outline=(120, 128, 145, 255))
            _hatch(d, Polygon(pts), 22, (140, 148, 165, 255), 2)
    # areas: their true outlines; a closed area (a yard) hatched
    area_polys = {}
    for a in world.areas:
        if 'L1' not in a['levels']:
            continue
        ap = unary_union([Polygon(T(np.array(gg.exterior.coords))) for gg in polys_of(a['footprint_px'])]).buffer(0)
        area_polys[a['id']] = ap
        if a['kind'] == WD.YARD and not photo:
            for gg in polys_of(ap):
                _hatch(d, gg, 46, HEX(COL['closed']) + (150,), 3)
        for gg in polys_of(ap):
            d.line([tuple(p) for p in np.array(gg.exterior.coords)], fill=HEX(OUTLINE[a['kind']]) + (255,),
                   width=6 if a['kind'] == WD.YARD else 4)
    # trees: canopy discs at the true places
    for t in world.trees:
        c = T(t['p'])[0]
        r = t['r_px'] * sim.s
        if photo:
            # L0 (1.8.0): the canopy's outline only
            d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], outline=HEX(COL['canopy_rim']) + (255,), width=4)
            continue
        d.ellipse([c[0] - r, c[1] - r, c[0] + r, c[1] + r], fill=HEX(COL['canopy']) + (int(0.8 * 255),),
                  outline=(80, 130, 60, 200))
    # G* by kind
    G = world.G
    kinds_drawn = set()
    floor = getattr(world, 'floor_ways', {}) or {}
    for e in sorted(G.edges):
        dd = G.edges[e]
        pts = T(dd['pts'])
        kind = dd['kind']
        if e in floor:
            # 1.6.0 (D.2): inside an enclosed plaza no way line is drawn, the floor itself is the way; the edge stays in
            # the drawn graph (drawn as the floor)
            rec.edges.append({'id': 'd%s' % world.eid[e], 'u': dd['a'], 'v': dd['b'], 'gstar_edges': [e],
                              'polyline': pts, 'kind': kind, 'floor': floor[e]})
            rec.extra.setdefault('floor_ways', []).append({'edge': 'd%s' % world.eid[e], 'plaza': floor[e]})
            continue
        kinds_drawn.add(kind)
        if kind == 'walkway':
            d.line([tuple(p) for p in pts], fill=HEX(COL['way']) + (255,), width=7)
        elif kind == 'crossing':
            _dashed(d, pts, HEX(COL['way']) + (255,), 7, 26, 16)
            # zebra stripes under the dashed way are the raster paint already
        else:
            _dotted(d, pts, HEX(COL['way']) + (255,), 5, 20)
        rec.edges.append({'id': 'd%s' % world.eid[e], 'u': dd['a'], 'v': dd['b'], 'gstar_edges': [e], 'polyline': pts,
                          'kind': kind})
        rec.add_item('way', world.eid[e], LineString(pts).buffer(4), ink=COL['way'], width=7 if kind != 'open_area'
                     else 5, passes=1, note=kind)
        occ.add_soft(LineString(pts).buffer(4))
    for n, nd in G.nodes.items():
        rec.nodes[n] = T(nd['p'])[0]
    A = G.adj()
    for n in G.nodes:
        if len(A[n]) >= 3:
            occ.add_hard(Point(*rec.nodes[n]).buffer(14), tag='junction')
    if forms_doors(world, d, rec, T, occ):
        kinds_drawn.add(WD.GLYPH_DOOR)
    # the legend: one entry per symbol, colour and line style the map draws (D.2), never a kind it does not show
    for kind, sym in (('walkway', 'line'), ('crossing', 'dash'), ('open_area', 'dots')):
        if kind in kinds_drawn:
            legend.append((sym, COL['way'], LG[kind]))
    if photo:
        # L0 (1.8.0): over the real view the ground is the view itself; the legend names the outlines, lines and
        # symbols L0 draws on it
        if present(RL.BUILDING):
            legend.append(('outline', COL['bldg_rim'], LG['building']))
        if lots:
            legend.append(('outline', COL['bays_rim'], LG['bays']))
        if world.trees:
            legend.append(('ring', COL['canopy_rim'], LG['canopy']))
        kinds_a = {a['kind'] for a in world.areas if a['id'] in area_polys}
        for kk, word in ((WD.LAWN, LG['grass']), (WD.WATER, LG['water']), (WD.SQUARE, LG['square_hub']),
                         (WD.YARD, WD.L0_LEGEND_CLOSED)):
            if kk in kinds_a:
                legend.append(('outline', OUTLINE[kk], word))
        if present(RL.FENCE, RL.WALL):
            legend.append(('fence', COL['fence'], LG['fence']))
        if WD.GLYPH_DOOR in kinds_drawn and 'door' in LG:
            legend.append(('door_swing', COL['door'], LG['door']))
    else:
        if present(RL.SIDEWALK) or world.surf.kerb.any():
            legend.append(('swatch', COL['sidewalk'], LG['sidewalk']))
        if present(RL.OPEN_GROUND):
            legend.append(('swatch', COL['paved'], LG['paved']))
        if present(RL.ROAD, RL.PARKING):
            legend.append(('swatch', COL['road'], LG['road']))
        if any(z.get('source') == 'zebra' for z in world.zebras) and not world.paint_absent:
            # painted zebras only (1.6.1: world.zebras also holds the crossings inferred at every junction, B.1)
            legend.append(('zebra', '#ffffff', LG['zebra']))
        if present(RL.LAWN) or world.surf.lawn.any():
            legend.append(('swatch', COL['grass'], LG['grass']))
        if present(RL.WATER):
            legend.append(('swatch', COL['blue'], LG['water']))
        if lots:
            legend.append(('hatch', COL['bays'], LG['bays']))
        if world.trees:
            legend.append(('disc', COL['canopy'], LG['canopy']))
        if present(RL.BUILDING):
            legend.append(('swatch', COL['bldg'], LG['building']))
        if present(RL.FENCE, RL.WALL):
            legend.append(('fence', COL['fence'], LG['fence']))
        if present(RL.OPENING) and 'door' in LG:
            # the opening role is drawn as walkable ground in the paved colour (G.1): "Door" (D.2, 1.5.0); with its
            # swing (1.6.0) when the map draws the doors' swings
            legend.append(('door' if WD.GLYPH_DOOR in kinds_drawn else 'swatch', COL['paved'], LG['door']))
        if any(a['kind'] == WD.YARD for a in world.areas if a['id'] in area_polys):
            legend.append(('closed', COL['closed'], LG['closed']))
    # exits
    exit_kinds = set()
    for key, p, side, kind, ref in exit_positions(world):
        tip = T(p)[0]
        tip = np.array([np.clip(tip[0], body[0], body[2]), np.clip(tip[1], body[1], body[3])])
        out = {'N': (0, -1), 'S': (0, 1), 'W': (-1, 0), 'E': (1, 0)}[side]
        tip2 = tip + np.array(out) * 34
        poly = arrow_poly(tip2, side, 46, 46)
        col = HEX(COL['way']) if kind == 'way' else HEX(COL['road_exit'])
        d.polygon([tuple(q) for q in np.array(poly.exterior.coords)], fill=col + (255,))
        occ.add_hard(poly.buffer(4), tag='arrow')
        rec.add_item('exit', key, poly, ink='#%02x%02x%02x' % col, width=None)
        rec.exits.append({'key': key, 'side': side, 'kind': kind, 'tip': tip.tolist(), 'poly': poly,
                          'node': ref['node'] if kind == 'way' else None,
                          'road': ref['road'] if kind == 'way' else ref['id'], 'label': None})
        exit_kinds.add(kind)
    # the exit words (4.2 exits row: the mark named when a name exists)
    exit_groups = EW.word_groups(world, rec, 'L1', P, log)   # L0 under l1_over_real: L1's words
    EW.register(rec, exit_groups)
    # landmark glyphs: footprints (blocks, lots), outlines (areas), small symbols (point things)
    C = world.C
    glyph_of = {}
    symbols = []
    forms = {}
    for en in world.Lambda:
        ms = [C.items[m] for m in en['members']]
        dk = WD.draw_class(en['kind'], en.get('tall_thin'))
        if dk in (WD.DRAW_POINT, WD.DRAW_SPIRE):
            sym = _point_symbol_kind(en['kind'], dk)
            gs = [_point_symbol(d, T(m['centroid_px'])[0], sym, en['kind'], fonts) for m in ms]
            glyph_of[en['id']] = unary_union(gs)
            if (sym, en['kind']) not in symbols:
                symbols.append((sym, en['kind']))
        elif dk == WD.DRAW_AREA:
            glyph_of[en['id']] = area_polys.get(en['id']) or Polygon(T(np.array(C.items[en['rep']]['footprint_px']
                                                                                   .exterior.coords)))
        else:
            fps = [Polygon(T(np.array(gg.exterior.coords))) for m in ms for gg in polys_of(m['footprint_px'])]
            glyph_of[en['id']] = unary_union(fps)
            if flat_form(world, en):
                # 1.6.0 (D.2): a landmark that is not a building: its true footprint outlined with its name (a floor
                # plan), the plan-view glyph of its kind inside (glyphs.py; the plain outline without one)
                gid = WD.glyph_of_kind(en['kind'])
                fr = rec.nodes.get(en.get('front_node_int'))
                drawn = False
                for fp in fps:
                    for gg in polys_of(fp):
                        q = [tuple(p) for p in np.array(gg.exterior.coords)]
                        if not photo:
                            d.polygon(q, fill=HEX(COL['furniture']) + (fill_a,))
                        d.line(q + [q[0]], fill=HEX(COL['furniture_rim']) + (255,), width=4, joint='curve')
                        if gid:
                            rr = gg.minimum_rotated_rectangle
                            if rr.geom_type == 'Polygon':
                                drawn = GL.draw_glyph(d, np.array(rr.exterior.coords)[:4], gid,
                                                      HEX(COL['glyph']) + (255,), front=fr) or drawn
                forms[en['id']] = {'form': WD.FORM_FOOTPRINT, 'kind': en['kind'], 'glyph': gid, 'glyph_drawn': drawn}
    for a in world.areas:
        if not a['landmark'] and a['id'] in area_polys:
            rec.add_item('area', a['id'], area_polys[a['id']], ink=OUTLINE[a['kind']])
    for sym, kind in symbols:
        legend.append(('point', sym, WD.cap(kind)))
    hk = world.hub['kind']
    if world.hub.get('island_outline_px') is not None:
        glyph_of['hub'] = Polygon(T(world.hub['island_outline_px'])).buffer(0)
        if hk == WD.HUB_SQUARE:
            d.line([tuple(p) for p in np.array(glyph_of['hub'].exterior.coords)], fill=(90, 90, 90, 255), width=5)
            legend.append(('square_hub' if not photo else 'outline', '#5a5a5a', LG['square_hub']))
        elif photo:
            # L0 (1.8.0): the island's outline over the real view
            for gg in polys_of(glyph_of['hub']):
                d.line([tuple(p) for p in np.array(gg.exterior.coords)], fill=HEX(OUTLINE[WD.LAWN]) + (255,), width=5)
            legend.append(('outline', OUTLINE[WD.LAWN], LG['island']))
        else:
            legend.append(('swatch', COL['grass'], LG['island']))
    if 'road' in exit_kinds:
        legend.append(('tri_grey', COL['road_exit'], LG['road_exit']))
    if 'way' in exit_kinds:
        legend.append(('tri_red', COL['way'], LG['way_exit']))
    ctx = [unary_union([Polygon(T(np.array(gg.exterior.coords))) for gg in polys_of(it['footprint_px'])])
           for it in world.context_buildings]
    # 1.6.2 (I15): where a context building's footprint overlaps a landmark drawn as its footprint (adjoining
    # footprints of the stage that overlap by a sliver), the page there is the landmark's glyph: the context
    # building is that much smaller, as an obstacle to the landmark's own name and in the record
    lam_fp = unary_union([g_ for k_, g_ in glyph_of.items() if k_ != 'hub' and k_ not in area_polys and
                          WD.draw_class(next(e for e in world.Lambda if e['id'] == k_)['kind'],
                                        next(e for e in world.Lambda if e['id'] == k_).get('tall_thin'))
                          in (WD.DRAW_BLOCK,)]) if glyph_of else Polygon()
    if not lam_fp.is_empty:
        cut = []
        for i, cg in enumerate(ctx):
            if cg.intersects(lam_fp) and cg.intersection(lam_fp).area > 0:
                cg = cg.difference(lam_fp)
                cut.append(world.context_buildings[i]['id'])
            ctx[i] = cg
        if cut:
            rec.extra['context_cut_by_landmarks'] = cut
    area_keys = set(area_polys)
    # a square hub, drawn by its outline, is open ground named across itself: like the areas, a background to the
    # other names (never an obstacle to them nor a competitor of theirs; I15, recorded interpretation)
    bg_keys = area_keys | ({'hub'} if hk == WD.HUB_SQUARE and 'hub' in glyph_of else set())
    rec.extra['area_keys'] = bg_keys
    for k_, gph in glyph_of.items():
        if k_ not in bg_keys:
            # areas are background regions: never obstacles to another thing's label (I15, recorded interpretation)
            occ.add_hard(gph, tag=('glyph', k_))
        rec.glyphs[k_] = gph
        if k_ in forms:
            rec.add_item('landmark', k_, gph, ink=COL['furniture_rim'], width=4, form=forms[k_]['form'],
                         glyph=forms[k_]['glyph'] or 'none')
            continue
        rec.add_item('landmark' if k_ != 'hub' else 'hub', k_, gph,
                     ink=COL['bldg'] if k_ != 'hub' else COL['grass'])
    for i, cg in enumerate(ctx):
        occ.add_hard(cg, tag=('ctx', i))
        rec.add_item('building', world.context_buildings[i]['id'], cg, ink=COL['bldg'])
    # labels in prominence order (sizes non-increasing; a name with no free place is tried smaller, and every later
    # name is then no larger), then the areas that are not landmarks
    order = world.prominence
    sizes = np.linspace(72, 50, max(2, len(order)))
    others_all = dict(glyph_of)
    for i, cg in enumerate(ctx):
        others_all['ctx%d' % i] = cg
    for g in exit_groups:
        others_all[g['key']] = g['target']
    labels_on = []
    ceiling = float('inf')
    jobs = []
    for r, key in enumerate(order):
        if key == 'hub':
            jobs.append((key, world.hub['labels']['L1'], float(sizes[r]), 'typeset'))
        else:
            en = next(e for e in world.Lambda if e['id'] == key)
            jobs.append((key, en['labels']['L1'], float(sizes[r]), 'typeset'))
    for a in world.areas:
        if not a['landmark'] and a['id'] in area_polys and a['labels'].get('L1'):
            jobs.append((a['id'], a['labels']['L1'], 50.0, 'typeset_regular'))
    floor_wh = P['I15_min_word_px'] / rec.k
    job_of = {}
    placed = {}
    order_keys = [j[0] for j in jobs]
    for key, text, fpx0, frole in jobs:
        in_order = key in order
        is_area = key in area_keys
        if key == 'hub':
            target = glyph_of.get('hub', Point(*T(world.hub['centre_px'])[0]).buffer(10))
            wa = nav(world, world.hub['centre_px']).tolist()
            fpw = None
            required = world.hub['kind'] != WD.HUB_POINT
        elif is_area:
            target = area_polys[key]
            a = next(x for x in world.areas if x['id'] == key)
            wa = nav(world, np.array(a['footprint_px'].representative_point().coords[0])).tolist()
            fpw = poly_world(world, a['footprint_px'])
            required = False
        else:
            en = next(e for e in world.Lambda if e['id'] == key)
            target = glyph_of[key]
            wa = nav(world, C.items[en['rep']]['centroid_px']).tolist()
            fpw = [p for m in en['members'] for p in poly_world(world, C.items[m]['footprint_px'])]
            required = bool(en.get('is_destination') or en.get('top_k'))
        # areas are background regions with their own names: not competitors of another thing's label (I15)
        others = [g_ for k2, g_ in others_all.items() if k2 != key and k2 not in bg_keys and
                  not str(k2).startswith('ctx')]
        job = {'key': key, 'text': text, 'frole': frole, 'target': target, 'others': others, 'is_area': is_area,
               'in_order': in_order, 'wa': wa, 'fpw': fpw, 'fpx0': fpx0}
        job_of[key] = job
        # the sizes: the shrink steps; a name the checks require (a destination, a top-K landmark, the hub: I6, I16)
        # then smaller by label_floor_step down to the I15 floor
        top = min(fpx0, ceiling) if in_order else fpx0
        # 1.6.2 (I15): a shrink step never goes below the floor of 16 px words in the reader copy
        sizes_try = [top * m for m in P['L0_label_shrink']
                     if fonts.get(frole, top * m).getbbox('Hg')[3] - fonts.get(frole, top * m).getbbox('Hg')[1]
                     >= floor_wh] or [top]
        if required:
            f_ = sizes_try[-1] * P['label_floor_step']
            while fonts.get(frole, f_).getbbox('Hg')[3] - fonts.get(frole, f_).getbbox('Hg')[1] >= floor_wh:
                sizes_try.append(f_)
                f_ *= P['label_floor_step']

        def try_at(fpx, o, job=job):
            font = fonts.get(job['frole'], fpx)
            r = _place_L1(job['key'], job['text'], font, job['target'], o, body, job['others'], job['is_area'],
                          world, glyph_of)
            return None if r is None else (r[0], {'got': r, 'font': font, 'fpx': fpx})
        got = None
        for fpx in sizes_try:
            got = try_at(fpx, occ)
            if got is not None:
                break
        if got is None:
            # make room by nudging the names already placed (render.make_room, recorded); 1.8.0: for every name (no
            # level drops a named place)
            for fpx in sizes_try:
                res, moved, occ_new = make_room(occ, {k: v['got'][0] for k, v in placed.items()}, key,
                                                lambda o, fpx=fpx, try_at=try_at: try_at(fpx, o),
                                                lambda k, o: (lambda jb: (lambda r: None if r is None else (
                                                    r[0], {'got': r, 'font': placed[k]['font'],
                                                           'fpx': placed[k]['fpx']}))(_place_L1(
                                                    k, jb['text'], placed[k]['font'], jb['target'], o, body,
                                                    jb['others'], jb['is_area'], world, glyph_of)))(job_of[k]),
                                                order_keys)
                if res is not None:
                    got = res
                    occ.assign(occ_new)
                    for k, (_, r) in moved.items():
                        old = placed[k]['got'][1]
                        placed[k] = r
                        rec.extra.setdefault('labels_nudged', {})[k] = {
                            'for': key, 'moved_master_px': round(float(np.hypot(*(np.asarray(r['got'][1]) -
                                                                                np.asarray(old)))), 1)}
                        log(lv + ': the label %r nudged %.0f px to make room for %r (recorded)'
                            % (job_of[k]['text'], rec.extra['labels_nudged'][k]['moved_master_px'], text))
                    break
        if got is None and not is_area:
            # 1.8.0 (no level drops a named place): the name at the nearest free place of the body with a leader line
            # to its thing (recorded as leader_words), at its sizes in turn
            boxes = [v['got'][0] for v in placed.values()] + [g_ for k2, g_ in glyph_of.items()
                                                               if k2 != key and k2 not in bg_keys]
            for fpx in sizes_try:
                font = fonts.get(frole, fpx)
                lw = _leader_L1(text, font, target, occ, body, boxes, key)
                if lw is not None:
                    got = (lw[0], {'got': lw[:4], 'font': font, 'fpx': fpx, 'leader': lw[4]})
                    occ.add_hard(lw[4].buffer(4.0), tag=('leader', key))
                    log(lv + ': the name %r written with a leader of %.0f px (recorded)' % (text, lw[4].length))
                    break
        if got is None:
            log(lv + ': no free place for %r beside its thing, none for a leader (recorded)' % text)
            rec.extra.setdefault('labels_left_out', []).append(key)
            rec.extra.setdefault('labels_left_out_why', {})[key] = ('no free place beside its thing, none with room '
                                                                    'made, none for a leader (D.1, D.2)')
            continue    # 1.8.0: the later names are still placed
        r = got[1]
        fpx = r['fpx']
        if fpx < fpx0 - 1e-9:
            rec.extra.setdefault('labels_shrunk', {})[key] = round(fpx / fpx0, 3)
        if in_order:
            ceiling = min(ceiling, fpx)
        if not any(tg == ('label', key) for tg in occ.hard_tags):
            occ.add_hard(r['got'][0], tag=('label', key))
        placed[key] = r
    # drawn in the order of the names, once every place is settled
    for key in order_keys:
        if key not in placed:
            continue
        job = job_of[key]
        text, is_area, in_order = job['text'], job['is_area'], job['in_order']
        poly, cc, ang, word_h = placed[key]['got']
        font, fpx = placed[key]['font'], placed[key]['fpx']
        ink = (25, 25, 25, 255) if not (is_area and not in_order) else (60, 95, 40, 255)
        ld = placed[key].get('leader')
        if ld is not None:
            # 1.8.0: the leader line from the name to its thing (I15 measures the name from it)
            d.line([tuple(q) for q in np.asarray(ld.coords, float)], fill=(40, 40, 40, 255), width=3)
            rec.extra.setdefault('attach_to', {})[key] = ld
            rec.extra.setdefault('leader_words', {})[key] = {
                'text': text, 'leader_px': np.round(np.asarray(ld.coords, float), 1).tolist(),
                'length_px': round(float(ld.length), 1),
                'length_word_heights': round(float(ld.length) / max(word_h, 1e-9), 2)}
        im = render_text(text, font, ink, stroke=3, stroke_fill=(255, 255, 255, 235), angle=ang)
        paste_centered(img, im, cc)
        lab = rec.add_label('lab_%s' % key, text, key, True, poly, word_h, font.size, key, job['wa'],
                            footprint_world=job['fpw'], angle=ang, ink='#%02x%02x%02x' % ink[:3],
                            weight='bold %.0f' % fpx, cls='full name')
        if is_area:
            lab['area_label'] = True
        if in_order:
            labels_on.append(key)
    # the exit words beside their marks, after the names, no larger than the last name placed (I9); a word with no
    # free place is tried smaller (exit_word_shrink)
    for g in exit_groups:
        def measure(mult):
            font = fonts.get('typeset_regular', min(50.0, ceiling) * mult)
            w, h = text_size(font, g['text'], 3)
            return [(w, h, font.getbbox('Hg')[3] - font.getbbox('Hg')[1], (font, mult))]
        others = EW.competitors(rec, g, [g_ for k2, g_ in others_all.items() if k2 != g['key'] and
                                         k2 not in bg_keys and not str(k2).startswith('ctx')])
        poly, cc, got, _ = EW.place(g, EW.sizes(P, rec, measure), body, others, [(occ, None)])
        if poly is None:
            log(lv + ': no free place for the exit word %r beside its mark (recorded)' % g['text'])
            rec.extra.setdefault('labels_left_out', []).append(g['key'])
            continue
        font, mult = got
        word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
        if mult < 1.0:
            rec.extra.setdefault('labels_shrunk', {})[g['key']] = round(mult, 3)
        im = render_text(g['text'], font, (25, 25, 25, 255), stroke=3, stroke_fill=(255, 255, 255, 235), angle=0.0)
        paste_centered(img, im, cc)
        occ.add_hard(poly, tag='label')
        lab = rec.add_label('lab_%s' % g['key'], g['text'], g['key'], True, poly, word_h, font.size, g['key'],
                            EW.anchor_world(world, g), world_position=EW.anchor_world(world, g), ink='#191919',
                            weight='regular %.0f' % font.size, cls='exit word')
        EW.record(world, rec, g, lab)
    # frame, title, subtitle
    d.rectangle(body, outline=(40, 40, 40, 255), width=4)
    tfont = fonts.get('typeset', 96)
    title = world.titles['L0'] if photo else world.titles['L1']     # 1.8.0: L0 is the real top view
    im = render_text(title, tfont, (25, 25, 25, 255))
    paste_centered(img, im, (Wm / 2, 120))
    sfont = fonts.get('typeset_regular', 50)
    im = render_text(world.titles['L1_subtitle'], sfont, (70, 70, 70, 255))
    paste_centered(img, im, (Wm / 2, 225))
    rec.add_item('symbol', 'title', sbox(Wm / 2 - 1500, 60, Wm / 2 + 1500, 260), note='title and subtitle')
    # legend in columns under the body, north arrow and the exact scale bar under the legend
    facts = [f['sentence'] for f in world.access_legend if f.get('sentence')]
    leg = draw_legend_L1(world, d, img, fonts, legend, body, Wm, Hm, facts)
    sb = scale_bar_L1(world, d, img, fonts, sim, leg['scale_xy']) if P['scale_info'][lv] != PM.SCALE_NONE else \
        {'scale_bar': None, 'scale_info': PM.SCALE_NONE}
    # 1.8.0 (2.1, I29): whether the page carries a scale bar; L0 and L1 draw every way of G* (I1, I24)
    rec.extra['scale_bar_drawn'] = bool(sb.get('scale_bar'))
    rec.extra['draws_ways'] = True
    north_arrow(d, img, fonts, leg['north_xy'])
    rec.add_item('symbol', 'north', sbox(leg['north_xy'][0] - 40, leg['north_xy'][1] - 90, leg['north_xy'][0] + 40,
                                         leg['north_xy'][1] + 60), note='north arrow')
    rec.add_item('symbol', 'legend', sbox(*leg['box']), note='legend')
    rec.image = img.convert('RGB')
    if forms:
        rec.extra['landmark_forms'] = forms
    rec.extra.update({'scale': sb, 'legend': [x[2] for x in legend] + facts,
                      'drawn_graph_note': 'L1 draws every way of G* through the similarity' if not photo else
                      'L0 (l1_over_real) draws every way of G* through the similarity over the real top view',
                      'fraction': 1.0})
    if not photo:
        world.legend_L1 = [x[2] for x in legend] + facts
    # 6.2: every word on the page (names, title, subtitle, legend with its access sentences, scale, north letter)
    wc = WD.count_words
    rec.extra['words_on_page'] = (sum(wc(lab['text']) for lab in rec.labels) + wc(title) +
                                  wc(world.titles['L1_subtitle']) + wc(WD.LEGEND) +
                                  sum(wc(str(t)) for t in rec.extra['legend']) +
                                  (wc(' '.join(sb['scale_bar']['words'])) if sb['scale_bar'] else 0) +
                                  wc(WD.NORTH_LETTER))
    rec.extra['label_table'] = label_table(world, lv)
    rec.extra['area_polys'] = area_polys
    rec.extra['north_sign'] = True
    rec.params = PM.level_strengths(P, 'L1')
    if photo:
        rec.params['scale_info'] = P['scale_info'][lv]
        rec.params['L0_form'] = P['L0_form']
    rec.params['similarity'] = {'px_per_capture_px': sim.s, 'px_per_m': sim.s / world.mpp,
                                'offset_px': sim.off.tolist()}
    rec.content = {'landmarks': [en['id'] for en in world.Lambda], 'areas': [a['id'] for a in world.areas],
                   'exits': [ex['node'] for ex in world.exits], 'road_exits': [r['id'] for r in world.roads
                                                                              if not r['way_exits']],
                   'nodes': sorted(world.G.nodes), 'edges': sorted(world.G.edges), 'labels': labels_on,
                   'gstar_edges_used': sorted({x for e in rec.edges for x in e['gstar_edges']}),
                   'gstar_nodes': covered_nodes(world, rec),
                   'trees': len(world.trees), 'buildings': len(world.context_buildings)}
    return rec


def forms_doors(world, d, rec, T, occ):
    """1.6.0 (D.2): every piece of the opening role at most `door_swing_max_m` wide (metres, 1.6.3) as a door swing (a
    floor plan's door): the leaf from the hinge (the jamb first in page x, then y) perpendicular to the opening into the
    side that holds more plaza pixels, and the quarter arc to the other jamb, its radius the opening's width along the
    barrier. Recorded as symbol items and in the georef (`doors`). A wider opening is a gap (the walls end at it, no
    swing; georef `door_gaps`). Returns the number of swings drawn."""
    pieces = PZ.opening_pieces(world)
    if not pieces:
        return 0
    plaza = world.surf.plaza
    N = plaza.shape[0]
    wmax = world.P['door_swing_max_m']
    out, gaps = [], []
    for pc in pieces:
        c, ax, w = np.asarray(pc['centre_px'], float), np.asarray(pc['axis'], float), float(pc['width_px'])
        if w < 2.0:
            continue
        if pc['width_m'] > wmax:
            gaps.append({'opening': 'o%d' % pc['label'], 'width_m': round(pc['width_m'], 3)})
            continue
        ends = sorted([c - ax * w / 2.0, c + ax * w / 2.0], key=lambda q: (round(float(T(q)[0][0]), 3),
                                                                             round(float(T(q)[0][1]), 3)))
        hinge, jamb = ends
        nrm = np.array([-ax[1], ax[0]])
        cnt = []
        for sg in (1.0, -1.0):
            k = 0
            for r_ in np.linspace(0.25, 1.0, 4) * w:
                for a_ in np.linspace(-0.4, 0.4, 5):
                    q = c + sg * nrm * r_ * math.cos(a_) + ax * r_ * math.sin(a_)
                    u_, v_ = int(round(q[0])), int(round(q[1]))
                    if 0 <= u_ < N and 0 <= v_ < N and plaza[v_, u_]:
                        k += 1
            cnt.append(k)
        sg = 1.0 if cnt[0] >= cnt[1] else -1.0
        hp, jp = T(hinge)[0], T(jamb)[0]
        lp = T(hinge + sg * nrm * w)[0] - hp
        ln_ = float(np.hypot(*lp))
        if ln_ < 4.0:
            continue
        leaf, arc = GL.door_swing(hp, jp, lp / ln_)
        ink = HEX(COL['door']) + (255,)
        d.line(leaf, fill=ink, width=4)
        d.line(arc, fill=ink, width=3, joint='curve')
        gm = LineString(list(leaf) + list(arc[::-1])).buffer(3)
        occ.add_soft(gm)
        rec.add_item('symbol', 'door_o%d' % pc['label'], gm, ink=COL['door'], width=3,
                     note='door swing (opening o%d, D.2)' % pc['label'])
        out.append({'opening': 'o%d' % pc['label'], 'width_m': round(pc['width_m'], 3),
                    'hinge_px': [round(float(hp[0]), 1), round(float(hp[1]), 1)],
                    'swing_side': 'left' if sg > 0 else 'right'})
    if out:
        rec.extra['doors'] = out
    if gaps:
        rec.extra['door_gaps'] = gaps
    return len(out)


def _hatch(d, poly, spacing, col, width):
    """Diagonal hatching (45 deg) over a polygon."""
    b = poly.bounds
    for t in np.arange(b[0] - (b[3] - b[1]), b[2], spacing):
        ln = LineString([(t, b[3]), (t + (b[3] - b[1]), b[1])]).intersection(poly)
        for seg in getattr(ln, 'geoms', [ln]):
            if seg.geom_type == 'LineString' and not seg.is_empty:
                d.line([tuple(q) for q in seg.coords], fill=col, width=width)


def _point_symbol_kind(kind, dk):
    """D.2 "point landmarks as small symbols (a shelter outline, a sculpture dot)"; a panel as a board; any other point
    kind as a circle with the capital initial of its kind word."""
    if dk == WD.DRAW_SPIRE or kind in WD.POINT_LIKE_KINDS:
        return 'dot'
    if kind in WD.SHELTER_KINDS:
        return 'shelter'
    if kind in WD.PANEL_KINDS:
        return 'board'
    return 'initial'


def _point_symbol(d, c, sym, kind, fonts):
    x, y = float(c[0]), float(c[1])
    if sym == 'dot':
        r = 16
        d.ellipse([x - r, y - r, x + r, y + r], fill=HEX(COL['symbol']) + (255,), outline=(255, 255, 255, 255), width=4)
        return Point(x, y).buffer(r + 2)
    if sym == 'shelter':
        d.rectangle([x - 26, y - 13, x + 26, y + 13], fill=(255, 255, 255, 255), outline=HEX(COL['shelter']) + (255,),
                    width=5)
        d.line([(x - 30, y - 15), (x + 30, y - 15)], fill=HEX(COL['shelter']) + (255,), width=6)
        return Polygon([(x - 32, y - 19), (x + 32, y - 19), (x + 32, y + 16), (x - 32, y + 16)])
    if sym == 'board':
        return _panel_symbol(d, c, kind)
    r = 22
    d.ellipse([x - r, y - r, x + r, y + r], fill=(255, 255, 255, 255), outline=HEX(COL['symbol']) + (255,), width=4)
    d.text((x, y), kind[:1].upper(), font=fonts.get('typeset', 26), fill=HEX(COL['symbol']) + (255,), anchor='mm')
    return Point(x, y).buffer(r + 2)


def _axis(geom):
    """The long-axis angle (degrees, counter-clockwise) of a geometry at least twice as long as wide, else None."""
    rr = geom.minimum_rotated_rectangle
    if rr.geom_type != 'Polygon':
        return None
    cs = np.array(rr.exterior.coords)[:4]
    e1, e2 = cs[1] - cs[0], cs[2] - cs[1]
    l1, l2 = np.hypot(*e1), np.hypot(*e2)
    if min(l1, l2) <= 0 or max(l1, l2) < 2 * min(l1, l2):
        return None
    ax = e1 if l1 >= l2 else e2
    return (math.degrees(math.atan2(-ax[1], ax[0])) + 90) % 180 - 90


def _leader_L1(text, font, target, occ, body, boxes, key):
    """1.8.0 (D.1, D.2; no level drops a named place): a name with no free place beside its thing, written at the
    nearest free place of the body with a LEADER, a thin dark line from the name's near edge to its thing (its part on
    the body), at least half a word height long, crossing no other name or thing. Returns (box, centre, angle, word
    height, leader) or None."""
    from shapely.ops import nearest_points
    w, h = text_size(font, text, 3)
    word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
    tgt = target.intersection(sbox(*body))
    if tgt.is_empty or tgt.area <= 0:
        return None
    boxes = [g for g in boxes if g is not None and not g.intersects(target)]

    def leader_of(poly):
        a, b = nearest_points(poly, tgt)
        return LineString([a.coords[0], b.coords[0]])

    def accept(poly):
        ld = leader_of(poly)
        if ld.length < 0.5 * word_h:
            return False
        return not any(ld.intersects(g) for g in boxes)
    x0, y0, x1, y1 = body
    reach = math.hypot(x1 - x0, y1 - y0) / max(word_h, 1e-9)
    poly, cc = place_box(occ, tgt, w, h, body, word_h, others=[], ignore=[('glyph', key)], max_mult=reach,
                         step=0.5 * word_h, accept=accept)
    if poly is None:
        return None
    return poly, np.array(cc), 0.0, word_h, leader_of(poly)


def _place_L1(key, text, font, target, occ, body, others, is_area, world, glyph_of):
    """One L1 label by the attachment rule (I15): the hub's name on its island; an area's name on the area; a
    building's on its footprint along its long axis or beside it; a car park's on its lot or beside it; a point
    thing's beside its symbols. Returns (box, centre, angle, word height) or None."""
    w, h = text_size(font, text, 3)
    word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
    ign = [('glyph', key)]
    if key == 'hub':
        c = np.array(target.centroid.coords[0])
        poly = sbox(c[0] - w / 2, c[1] - h / 2, c[0] + w / 2, c[1] + h / 2)
        if not occ.hits(poly, ignore=ign):
            return poly, c, 0.0, word_h
        poly, cc = place_box(occ, target, w, h, body, word_h, others=[], on_target=False, ignore=ign)
        return (poly, np.array(cc), 0.0, word_h) if poly is not None else None
    if is_area:
        poly, cc = place_box(occ, target, w, h, body, word_h, others=[], on_target=True, ignore=ign)
        return (poly, np.array(cc), 0.0, word_h) if poly is not None else None
    en = next((e for e in world.Lambda if e['id'] == key), None)
    dk = WD.draw_class(en['kind'], en.get('tall_thin')) if en else WD.DRAW_BLOCK
    ax = _axis(target)
    tries = []
    if dk in (WD.DRAW_BLOCK, WD.DRAW_LOT):
        if ax is not None:
            tries.append((True, ax))
        tries.append((True, 0.0))
    tries.append((False, 0.0))
    if ax is not None:
        tries.append((False, ax))
    for on, ang in tries:
        poly, cc = place_box(occ, target, w, h, body, word_h, others=others, on_target=on, angle=ang, ignore=ign)
        if poly is not None:
            return poly, np.array(cc), ang, word_h
    return None


def _dashed(d, pts, col, w, on, off):
    pts = np.asarray(pts, float)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    t = 0.0
    while t < L:
        t2 = min(L, t + on)
        a = np.array([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])
        b = np.array([np.interp(t2, cum, pts[:, 0]), np.interp(t2, cum, pts[:, 1])])
        d.line([tuple(a), tuple(b)], fill=col, width=w)
        t += on + off


def _dotted(d, pts, col, r, gap):
    pts = np.asarray(pts, float)
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    for t in np.arange(0, cum[-1] + 1e-6, gap):
        x, y = np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])
        d.ellipse([x - r, y - r, x + r, y + r], fill=col)


def _panel_symbol(d, c, kind):
    x, y = c
    d.line([(x, y - 4), (x, y + 26)], fill=(60, 60, 60, 255), width=5)
    d.rectangle([x - 22, y - 30, x + 22, y - 2], fill=(255, 255, 255, 255), outline=(50, 50, 50, 255), width=4)
    return Polygon([(x - 24, y - 32), (x + 24, y - 32), (x + 24, y + 28), (x - 24, y + 28)])


def draw_legend_L1(world, d, img, fonts, entries, body, Wm, Hm, facts=()):
    """The legend below the body in columns (D.2): the symbol entries, then one sentence per measured access fact;
    the north arrow and the scale bar at its right end."""
    x0, y0 = body[0], body[3] + 40
    x1, y1 = body[2], Hm - 30
    d.rectangle([x0, y0, x1, y1], fill=(249, 248, 244, 255), outline=(200, 200, 195, 255), width=3)
    tfont = fonts.get('typeset', 46)
    d.text((x0 + 30, y0 + 18), WD.LEGEND, font=tfont, fill=(25, 25, 25, 255))
    ncol = 3
    colw = (x1 - x0 - 700) / ncol
    rows = int(math.ceil(len(entries) / ncol)) if entries else 0
    nrows = rows + len(facts)
    rowh = min(62.0, (y1 - y0 - 100) / max(nrows, 1))
    fsz = int(min(40, rowh * 0.66))
    font = fonts.get('typeset_regular', fsz)
    # every text fits its column (symbol entries) or the width left of the north arrow and scale (fact sentences)
    need = max([text_size(font, t)[0] / max(colw - 110, 1) for _, _, t in entries] +
               [text_size(font, t)[0] / max(x1 - x0 - 760, 1) for t in facts] + [1.0])
    if need > 1.0:
        fsz = int(fsz / need)
        font = fonts.get('typeset_regular', fsz)
    sw = int(min(40, rowh * 0.65))
    for i, (sym, col, text) in enumerate(entries):
        cidx, ridx = i // rows, i % rows
        x = x0 + 30 + cidx * colw
        y = y0 + 90 + ridx * rowh
        _legend_symbol(d, fonts, sym, col, x, y, sw, text)
        d.text((x + 90, y + 2), text, font=font, fill=(30, 30, 30, 255))
    for j, sentence in enumerate(facts):
        y = y0 + 90 + (rows + j) * rowh
        d.text((x0 + 30, y + 2), sentence, font=font, fill=(30, 30, 30, 255))
    return {'box': [x0, y0, x1, y1], 'north_xy': (x1 - 560, y0 + 170), 'scale_xy': (x1 - 430, y0 + 330)}


def _legend_symbol(d, fonts, sym, col, x, y, sw, text=''):
    c = HEX(col) + (255,) if isinstance(col, str) and col.startswith('#') else None
    if sym == 'swatch':
        d.rectangle([x, y, x + 70, y + sw], fill=c, outline=(150, 150, 150, 255), width=2)
    elif sym == 'door':
        # 1.6.0: the door's swing over the opening's swatch (D.2)
        d.rectangle([x, y + sw - 8, x + 70, y + sw], fill=c, outline=(150, 150, 150, 255), width=2)
        leaf, arc = GL.door_swing((x + 8, y + sw - 4), (x + 8 + sw, y + sw - 4), (0.0, -1.0))
        d.line(leaf, fill=HEX(COL['door']) + (255,), width=3)
        d.line(arc, fill=HEX(COL['door']) + (255,), width=2)
    elif sym == 'hatch':
        d.rectangle([x, y, x + 70, y + sw], fill=c, outline=(120, 128, 145, 255), width=2)
        for t in range(0, 70, 14):
            d.line([(x + t, y + sw), (x + t + 12, y)], fill=(140, 148, 165, 255), width=2)
    elif sym == 'closed':
        d.rectangle([x, y, x + 70, y + sw], fill=HEX(COL['paved']) + (255,), outline=HEX(OUTLINE[WD.YARD]) + (255,),
                    width=5)
        for t in range(0, 70, 18):
            d.line([(x + t, y + sw), (x + t + 14, y)], fill=c, width=3)
    elif sym == 'disc':
        d.ellipse([x + 15, y, x + 15 + sw, y + sw], fill=HEX(col) + (204,), outline=(80, 130, 60, 255))
    elif sym == 'outline':
        # 1.8.0 (L0): an area feature drawn by its outline
        d.rectangle([x, y, x + 70, y + sw], outline=c, width=5)
    elif sym == 'ring':
        d.ellipse([x + 15, y, x + 15 + sw, y + sw], outline=c, width=4)
    elif sym == 'door_swing':
        leaf, arc = GL.door_swing((x + 8, y + sw - 4), (x + 8 + sw, y + sw - 4), (0.0, -1.0))
        d.line(leaf, fill=c, width=3)
        d.line(arc, fill=c, width=2)
    elif sym == 'line':
        d.line([(x, y + sw / 2), (x + 70, y + sw / 2)], fill=c, width=7)
    elif sym == 'dash':
        d.rectangle([x, y + 6, x + 70, y + sw - 6], fill=HEX(COL['road']) + (255,))
        _dashed(d, np.array([[x, y + sw / 2], [x + 70, y + sw / 2]]), c, 7, 20, 10)
    elif sym == 'dots':
        _dotted(d, np.array([[x, y + sw / 2], [x + 70, y + sw / 2]]), c, 5, 18)
    elif sym == 'zebra':
        d.rectangle([x, y, x + 70, y + sw], fill=HEX(COL['road']) + (255,))
        for t in range(4, 70, 12):
            d.rectangle([x + t, y + 4, x + t + 6, y + sw - 4], fill=(255, 255, 255, 255))
    elif sym == 'fence':
        d.line([(x, y + sw / 2), (x + 70, y + sw / 2)], fill=c, width=4)
    elif sym == 'square_hub':
        d.rectangle([x, y, x + 70, y + sw], fill=HEX(COL['paved']) + (255,), outline=c, width=5)
    elif sym in ('tri_grey', 'tri_red'):
        d.polygon([(x + 20, y + 4), (x + 60, y + sw / 2), (x + 20, y + sw - 4)], fill=c)
    elif sym == 'point':
        # col is the symbol kind here; text is the kind word (its initial for an 'initial' symbol)
        _point_symbol(d, (x + 35, y + sw / 2), col, text.lower(), fonts)


def north_arrow(d, img, fonts, xy):
    x, y = xy
    d.polygon([(x, y - 80), (x + 34, y + 40), (x, y + 14), (x - 34, y + 40)], fill=(30, 30, 30, 255))
    f = fonts.get('typeset', 52)
    d.text((x, y - 100), WD.NORTH_LETTER, font=f, fill=(30, 30, 30, 255), anchor='ms')


def scale_bar_L1(world, d, img, fonts, sim, xy):
    B1 = world.scale_B1
    ppm = sim.s / world.mpp
    L = B1 * ppm
    x, y = xy
    x = x - L / 2 + 120
    font = fonts.get('typeset_regular', 38)
    d.text((x, y - 70), WD.SCALE_WORD, font=fonts.get('typeset_regular', 40), fill=(30, 30, 30, 255))
    for k in range(4):
        xa, xb = x + k * L / 4, x + (k + 1) * L / 4
        d.rectangle([xa, y, xb, y + 22], fill=(30, 30, 30, 255) if k % 2 == 0 else (255, 255, 255, 255),
                    outline=(30, 30, 30, 255), width=3)
    for k in range(5):
        txt = '%g' % (B1 * k / 4) + (' m' if k == 4 else '')
        d.text((x + k * L / 4, y + 34), txt, font=font, fill=(30, 30, 30, 255), anchor='ma')
    words = [WD.SCALE_WORD] + ['%g' % (B1 * k / 4) for k in range(5)] + ['m']
    return {'scale_bar': {'B1_m': B1, 'px': L, 'px_per_m': ppm, 'corner': 'under the legend',
                          'box_px': [x, y - 70, x + L + 60, y + 80], 'words': words}}
