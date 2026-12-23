"""L3, the main-way sketch (D.4: pen on paper, two inks) and L4, the landmark sketch (D.5: one ballpoint, a napkin):
the attempt at one layout fraction (the drawn record) and the stroke renderer."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely import affinity
from shapely.errors import GEOSException
from shapely.geometry import LineString, MultiPoint, Point, Polygon, box as sbox
from shapely.ops import nearest_points, unary_union

from . import checks as CK
from . import exitwords as EW
from . import params as PM
from .params import um
from . import schem as S
from . import words as WD
from . import render as RN
from .render import Ink, Occupancy, StrokeEngine, paper, rot_box
from .spec import nav, poly_world
from .landmarks import largest_polygon, polys_of
from .schematic import _ray_exit as ray_exit
from .record import covered_nodes, label_table
from .util import common_prefix, polyline_length

INK = {'L3': (0x1d, 0x2a, 0x48), 'L3b': (0xa3, 0x32, 0x2a), 'L4': (0x23, 0x42, 0xa6)}
PAPER = {'L3': ((252, 252, 249), 0.08), 'L4': ((250, 249, 244), 0.05)}
WIDTH = {'L3': 8.0, 'L4': 7.0}
K = 3640 / 2000.0


# ------------------------------------------------------------------------------------------------
# handwriting



def _union_for_rect(fps):
    """The union of a landmark's warped footprints, of which only the minimum-area rectangle is used; when a warp has
    made a footprint self-intersect and GEOS refuses the union, the convex hull of their vertices (the same rectangle).
    Engine robustness (1.4.1): the fallback runs only where the union raised."""
    try:
        return unary_union(fps)
    except GEOSException:
        return MultiPoint(np.vstack([np.array(p.exterior.coords) for p in fps])).convex_hull

def font_for_height(fonts, role, text, h):
    b = fonts.get(role, 100).getbbox(text)
    return fonts.get(role, 100.0 * h / max(b[3] - b[1], 1))


def word_h_of(font):
    b = font.getbbox('Hg')
    return b[3] - b[1]


def hand_label(text, fonts, sizes, ink, rng, angle=0.0):
    """A handwritten label rendered word by word on one baseline (baseline jitter +-3 px), rotated by angle.
    Returns the RGBA image, the tight (unrotated) width and height of its ink, and the smallest word font size."""
    ws = text.split()
    fs = [fonts.get('handwriting', s) for s in sizes]
    space = 0.28 * max(sizes)
    widths = [f.getbbox(w)[2] - f.getbbox(w)[0] for w, f in zip(ws, fs)]
    asc = max(-f.getbbox(w, anchor='ls')[1] for w, f in zip(ws, fs))
    desc = max(f.getbbox(w, anchor='ls')[3] for w, f in zip(ws, fs))
    pad = 10
    Wt = int(sum(widths) + space * (len(ws) - 1) + 2 * pad)
    Ht = int(asc + desc + 2 * pad + 8)
    im = Image.new('RGBA', (max(Wt, 4), max(Ht, 4)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    x = pad
    base = pad + 4 + asc
    for w, f, wd in zip(ws, fs, widths):
        jit = float(rng.uniform(-3, 3))
        d.text((x - f.getbbox(w, anchor='ls')[0], base + jit), w, font=f, fill=tuple(ink) + (255,), anchor='ls')
        x += wd + space
    bb = im.getchannel('A').getbbox() or (0, 0, im.size[0], im.size[1])
    im = im.crop(bb)
    w0, h0 = im.size
    if abs(angle) > 1e-3:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
    return im, w0, h0, min(sizes)


def ladder_sizes(base, n, rng, hub_word, drop):
    """D.4 sizes: rank r of n kept gets base (1 - drop (r - 1) / max(n - 1, 1)), drop = `rank_drop`; jitter +-8 %
    capped at half the step."""
    nom = [base * (1 - drop * (r - 1) / max(n - 1, 1)) for r in range(1, n + 1)]
    steps = [nom[i] - nom[i + 1] for i in range(n - 1)]
    out = []
    for i, s in enumerate(nom):
        cap = min([steps[j] for j in (i - 1, i) if 0 <= j < len(steps)] or [s]) / 2.0
        out.append((s, cap))
    hub_cap = (hub_word - nom[0]) / 2.0 if nom else hub_word * 0.08
    return out, (hub_word, hub_cap)


def jittered(nom, cap, rng, nwords):
    j = min(0.08 * nom, cap)
    return [float(nom + rng.uniform(-j, j)) for _ in range(nwords)]


# ------------------------------------------------------------------------------------------------
# glyph shapes (centred at the origin)


def pbox_shape(side):
    h = side / 2.0
    return Polygon([(-h, -h), (h, -h), (h, h), (-h, h)])


def board_shape(size):
    # a board on a stick: board 0.62 x 0.42 of the size, the stick below
    bw, bh = 0.62 * size, 0.42 * size
    return Polygon([(-bw / 2, -size / 2), (bw / 2, -size / 2), (bw / 2, -size / 2 + bh), (0.06 * size, -size / 2 + bh),
                    (0.06 * size, size / 2), (-0.06 * size, size / 2), (-0.06 * size, -size / 2 + bh),
                    (-bw / 2, -size / 2 + bh)])


def rect_shape(rect_poly, scale):
    c = rect_poly.centroid
    g = affinity.scale(rect_poly, scale, scale, origin=c)
    return affinity.translate(g, -c.x, -c.y)


def box_inside(g, room):
    """1.7.3 (D.4, D.5): a room landmark's box `g` moved inside the room's drawn outline less its stroke (`room`) by
    the least move along the way to the nearest place where its circumscribed circle fits (a thing that stands at a
    wall is drawn against the inside of that wall: scaling it about its centre never takes it off the stroke); `g`
    itself when it lies inside, None when the room has no such place."""
    if room.contains(g):
        return g
    c = np.array(g.centroid.coords[0])
    rho = float(np.max(np.hypot(*(np.asarray(g.exterior.coords) - c).T)))
    reg = room.buffer(-rho)
    if reg.is_empty:
        return None
    _, q = nearest_points(Point(*c), reg)
    d = np.array(q.coords[0]) - c
    lo, hi = 0.0, 1.0
    for _ in range(30):
        mid = 0.5 * (lo + hi)
        if room.contains(affinity.translate(g, *(mid * d))):
            hi = mid
        else:
            lo = mid
    moved = affinity.translate(g, *(hi * d))
    return moved if room.contains(moved) else None


def rect_axis(poly):
    pts = np.array(poly.exterior.coords)[:4]
    e1 = pts[1] - pts[0]
    e2 = pts[2] - pts[1]
    long_e = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
    ang = math.degrees(math.atan2(-long_e[1], long_e[0]))
    while ang > 90:
        ang -= 180
    while ang <= -90:
        ang += 180
    return ang, max(np.hypot(*e1), np.hypot(*e2)), min(np.hypot(*e1), np.hypot(*e2))


# ------------------------------------------------------------------------------------------------
# the attempt


def prepare_level(L):
    """How a square hub is drawn on this level (recorded in the georef as hub_drawing): at L3 and L4 ONE small glyph
    where its lines meet (4.2: a plaza is one place, its walks never drawn; D.4, D.5), its branch set contracted into
    that place by the level's minor, every line that leaves the hub starting on the glyph."""
    world, lv = L.world, L.lv
    hub = world.hub
    if hub['kind'] != WD.HUB_SQUARE or hub.get('outline_px') is None or L.lg.get('hub_key') is None:
        return
    L.hub_mode = 'glyph'
    L.hub_drawing = {'mode': 'glyph', 'reason': '%s: the hub is one place (its plaza, contracted) drawn as one small '
                                                'glyph where its lines meet (4.2, %s)' % (lv, 'D.4' if lv == 'L3'
                                                                                          else 'D.5'),
                     'members': [world.nid[n] for n in L.lg['members'][L.lg['hub_key']]]}


def _block_areas(L, Wu=None):
    """(true m2, natural page px2, least page px2) of each kept landmark the level draws as a block (I10's footprint
    glyphs): the box of its footprint through Wu (or the level's similarity), enlarged by f = 1 + (e - 1) s, capped
    (C.4); and at its min_scale."""
    world, P, lv = L.world, L.P, L.lv
    C = world.C
    T = Wu if Wu is not None else L.sim
    out = []
    for en in world.Lambda:
        if lv not in en['levels'] or WD.draw_class(en['kind'], en.get('tall_thin')) in (
                WD.DRAW_AREA, WD.DRAW_LOT, WD.DRAW_SPIRE, WD.DRAW_POINT):
            continue
        fps = [Polygon(T(np.array(gg.exterior.coords))) for m in en['members']
               for gg in polys_of(C.items[m]['footprint_px'])]
        rect = S.min_rect(_union_for_rect(fps))
        _, Lr, _ = rect_axis(rect)
        f_req = 1 + (P['landmark_enlarge'][lv] - 1) * en['s']
        f_cap = min(f_req, P['enlarge_cap_px'][lv] / max(Lr, 1e-9))
        ms = P['min_scale'][WD.ROW if en['group'] else WD.BUILDING]
        out.append((float(en['area_m2']), float(rect.area * f_cap * f_cap), float(rect.area * ms * ms)))
    return out


def _shared_starts(rec, hk):
    """The line ends at a square hub drawn as one glyph, grouped by where they leave it: the member their chain leaves
    from and their start on the glyph. At L3 the lines that leave from one member are the W image of one chord from the
    hub's centre to that member first, so they share one stroke from the glyph to the member (the stub) and fork there.
    For each line end ('<edge>:u' or '<edge>:v'): its group (the member's node id and the index of the start), the
    stub's length (page px; 0 when the line is alone in its group), the number of points it spans, and whether the line
    is the one that draws it."""
    groups = {}
    for e in rec.edges:
        for first in (True, False):
            if (e['u'] if first else e['v']) != hk:
                continue
            cn = e['chain_nodes']
            pl = np.asarray(e['polyline'], float)
            pl = pl if first else pl[::-1]
            m = int(cn[0] if first else cn[-1])
            g = next((k for k in groups if k[0] == m and np.allclose(groups[k][0][1][0], pl[0], atol=1e-6)),
                     (m, sum(1 for k in groups if k[0] == m)))
            groups.setdefault(g, []).append(('%s:%s' % (e['id'], 'u' if first else 'v'), pl))
    out = {}
    for g, lst in groups.items():
        k = common_prefix([pl for _, pl in lst]) if len(lst) > 1 else 1
        stub = polyline_length(lst[0][1][:k]) if k > 1 else 0.0
        for i, (key, _) in enumerate(lst):
            out[key] = {'group': g, 'stub_px': float(stub), 'stub_n': int(k), 'draws_stub': i == 0}
    return out


def _hub_crossing(world, rec, hk, members):
    """The ports of a square hub drawn as one glyph (I20): one port per group of its line ends (_shared_starts: the
    member they leave from and their start on the glyph), with the stub its lines share from the glyph to the member
    where they fork; every pair of ports with its crossing, drawn (the straight distance between the starts) and true
    (the shortest walk of G* inside the hub's branch set between the members, else their straight distance; 0 for one
    member)."""
    G = world.G
    ms = set(members)
    inner = {e for e, d in G.edges.items() if d['a'] in ms and d['b'] in ms}
    sh = _shared_starts(rec, hk)
    ports, lines = {}, {}
    for e in rec.edges:
        for end, first in ((e['u'], True), (e['v'], False)):
            if end != hk:
                continue
            key = '%s:%s' % (e['id'], 'u' if first else 'v')
            m, j = sh[key]['group']
            pk = '%s/%d' % (world.nid[m], j)
            pl = np.asarray(e['polyline'], float)
            ports.setdefault(pk, {'start': (pl[0] if first else pl[-1]).tolist(), 'member': m,
                                  'stub_px': sh[key]['stub_px'], 'lines': []})['lines'].append(key)
            lines[key] = pk
    cross = {}
    keys = sorted(ports)
    for i, a in enumerate(keys):
        dist, _ = G.dijkstra(ports[a]['member'], world.mpp, allowed_edges=inner)
        for b in keys[i + 1:]:
            mb = ports[b]['member']
            dt = dist.get(mb)
            if dt is None:
                dt = float(np.hypot(*(G.nodes[ports[a]['member']]['p'] - G.nodes[mb]['p']))) * world.mpp
            dd = float(np.hypot(*(np.asarray(ports[a]['start']) - np.asarray(ports[b]['start']))))
            cross['%s|%s' % (a, b)] = [dd, float(dt)]
    return {'hub': hk, 'ports': ports, 'lines': lines, 'cross': cross}


# 1.8.1 (the ink record): the draw commands of the items that bound walking (rooms' outlines, the hub's, landmarks'
# boxes), {draw index: (kind, id)}; render inks them into a label raster beside the page (render.TEE)
INK_KINDS = {'room outline': ('stroke',), 'hub outline': ('outline', 'circle'),
             'box': ('block', 'pbox', 'board', 'zigzag', 'bus')}


def _tag_draw(rec, draw, i0, kind, id_):
    tags = rec.extra.setdefault('draw_tags', {})
    for i in range(i0, len(draw)):
        if draw[i][0] in INK_KINDS[kind]:
            tags.setdefault(i, (kind, id_))


def outline_strokes(L, pos, ol, ends):
    """An enclosed plaza's drawn outline (1.5.0, D.4, D.5): the ring of its laid-out corners cut at its gaps, one gap
    per opening on it (centred where the opening lies on the true outline, as wide as the opening drawn there and at
    least gap_min_px) and one of gap_min_px at each entering line's start that no opening's gap holds with half
    gap_min_px to spare. Returns (the open strokes, the record)."""
    P, mpp = L.P, L.world.mpp
    C = np.asarray(ol['corners_px'], float)
    n = len(C)
    ring = np.array([pos[k] for k in ol['keys']] + [pos[ol['keys'][0]]], float)
    seg = np.hypot(*(ring[1:] - ring[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    per = float(cum[-1])
    gmin = float(P['gap_min_px'])
    gaps = []
    # the outline's own drawn scale (page px per capture px): its drawn perimeter over its true one
    per_w = float(sum(np.hypot(*(C[(i + 1) % n] - C[i])) for i in range(n)))
    k_ = float(cum[-1]) / per_w if per_w > 1e-9 else L.sim.s
    for o in ol['openings']:
        q, (i, t), dist = S.sch.outline_point(ol, pos, o['centre_px'])
        gaps.append({'s': float(cum[i] + t * seg[i]), 'width_px': max(o['width_m'] / mpp * k_, gmin),
                     'opening': 'o%d' % o['label'], 'off_outline_m': round(dist * mpp, 3)})
    rl = LineString(ring)

    def cd(a, b):
        d = (a - b) % per if per > 0 else 0.0
        return min(d, per - d)
    line_gaps = {}
    for key, q in ends:
        s_q = float(rl.project(Point(*q)))
        own = [g for g in gaps if g.get('opening') and cd(s_q, g['s']) <= g['width_px'] / 2 - gmin / 4]
        if own:
            line_gaps[key] = own[0]['opening']
            continue
        gaps.append({'s': s_q, 'width_px': gmin, 'line': key})
        line_gaps[key] = 'its own gap'
    if per <= 0:
        return [], {'corners_page': ring[:-1].tolist(), 'gaps': gaps, 'lines': line_gaps}
    ss = np.unique(np.concatenate([np.arange(0.0, per, 2.0), cum[:-1]]))
    cut = np.zeros(len(ss), bool)
    for g in gaps:
        cut |= np.array([cd(x, g['s']) <= g['width_px'] / 2 for x in ss])
    pts = np.stack([np.interp(ss, cum, ring[:, 0]), np.interp(ss, cum, ring[:, 1])], 1)
    if not cut.any():
        pieces = [np.vstack([pts, pts[:1]])]
    else:
        start = int(np.argmax(cut))
        order = list(range(start, len(ss))) + list(range(0, start))
        pieces, cur = [], []
        for j in order:
            if cut[j]:
                if len(cur) >= 2:
                    pieces.append(np.array(cur))
                cur = []
            else:
                cur.append(pts[j])
        if len(cur) >= 2:
            pieces.append(np.array(cur))
    return pieces, {'corners_page': np.round(ring[:-1], 2).tolist(),
                    'gaps': [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in g.items()} for g in gaps],
                    'lines': line_gaps, 'perimeter_px': round(per, 1)}


def _prefix(pg, length):
    """The first `length` page px of a polyline."""
    pg = np.asarray(pg, float)
    seg = np.hypot(*(pg[1:] - pg[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    k = int(np.searchsorted(cum, length))
    out = list(pg[:max(k, 1)])
    out.append(S.point_along(pg, length))
    return np.array(out)


def _sub_rooms(L, rec, Wu, width):
    """1.8.0 (D.4, L3 a subgraph): every enclosed plaza (a room) that a kept way enters, drawn as W's image of its
    rectilinear outline (so that the room and the ways through it keep their true arrangement), one stroke cut at a
    gap at each opening (its drawn width, at least gap_min_px) and where a drawn way crosses it for a crossing of its
    chain with the true outline (each true crossing paired with its own drawn crossing, the nearest first; the gap
    spanning the way's drawn crossings within gap_min_px x 3 of it). A drawn way that crosses the outline with no
    true crossing to pair gets no gap (I5 reports it). Returns {room id: {'pieces', 'info', 'poly_page'}}."""
    world, P = L.world, L.P
    mpp = world.mpp
    gmin = float(P['gap_min_px'])
    ids = set((world.L3c.get('lines') or {}).get('outlines', []))
    out = {}
    for z in getattr(world, 'plazas', []):
        if not z.get('enclosed') or z['id'] not in ids:
            continue
        zr = z['rec']
        C = np.asarray(zr['corners_px'], float)
        if len(C) < 3:
            continue
        ring_w = np.vstack([C, C[:1]])
        ring = Wu(S.densify(ring_w, 3.0))
        seg = np.hypot(*(ring[1:] - ring[:-1]).T)
        cum = np.concatenate([[0], np.cumsum(seg)])
        per = float(cum[-1])
        per_w = float(np.sum(np.hypot(*(ring_w[1:] - ring_w[:-1]).T)))
        k_ = per / per_w if per_w > 1e-9 else L.sim.s
        rl = LineString(ring)
        tl = LineString(ring_w)

        def cd(a, b):
            d = (a - b) % per if per > 0 else 0.0
            return min(d, per - d)
        gaps = []
        for o in zr['openings']:
            q = Wu(np.asarray(o['centre_px'], float))[0]
            gaps.append({'s': float(rl.project(Point(*q))), 'width_px': max(o['width_m'] / mpp * k_, gmin),
                         'opening': 'o%d' % o['label']})
        crossings = []
        for e in rec.edges:
            cut = LineString(np.asarray(e['true_pts'], float)).intersection(tl)
            tpts = [np.asarray(g.coords[0], float) for g in getattr(cut, 'geoms', [cut])
                    if not g.is_empty and g.geom_type == 'Point']
            if not tpts:
                continue
            dcut = LineString(np.asarray(e['polyline'], float)).intersection(rl)
            dpts = [np.asarray(g.coords[0], float) for g in getattr(dcut, 'geoms', [dcut])
                    if not g.is_empty and g.geom_type == 'Point']
            ds = [float(rl.project(Point(*q))) for q in dpts]
            # each true crossing of the way with the outline is paired with its own drawn crossing of that way, the
            # nearest first (one to one, however far the stroke departs from W's image of the chain); its gap spans
            # every drawn crossing of the way within 3 x gap_min_px of it along the outline (a stroke that crosses
            # the wall line more than once at its door), so that the way passes the outline at a gap; a drawn
            # crossing paired with no true one keeps no gap (I5 reports it)
            wqs = [Wu(tp)[0] for tp in tpts]
            pairs = sorted((float(np.hypot(*(q - wq))), i, j) for i, wq in enumerate(wqs) for j, q in enumerate(dpts))
            match, used = {}, set()
            for _, i, j in pairs:
                if i not in match and j not in used:
                    match[i] = j
                    used.add(j)
            for i, wq in enumerate(wqs):
                s_q = ds[match[i]] if i in match else float(rl.project(Point(*wq)))
                near = [s for s in ds if cd(s, s_q) <= 3.0 * gmin]
                # the span of those crossings about s_q (on the shorter arc each side)
                lo = min([-cd(s, s_q) if ((s - s_q) % per) > per / 2 else 0.0 for s in near] + [0.0])
                hi = max([cd(s, s_q) if ((s - s_q) % per) <= per / 2 else 0.0 for s in near] + [0.0])
                s_c = (s_q + (lo + hi) / 2) % per
                w_c = (hi - lo) + gmin
                crossings.append({'line': e['id'], 's': round(s_q, 1), 'drawn_crossings_spanned': len(near)})
                if not any(cd(s_c, g['s']) <= g['width_px'] / 2 - w_c / 2 + gmin / 4 for g in gaps):
                    gaps.append({'s': s_c, 'width_px': w_c, 'line': e['id']})
        ss = np.unique(np.concatenate([np.arange(0.0, per, 2.0), cum[:-1]]))
        cutm = np.zeros(len(ss), bool)
        for g in gaps:
            cutm |= np.array([cd(x, g['s']) <= g['width_px'] / 2 for x in ss])
        pts = np.stack([np.interp(ss, cum, ring[:, 0]), np.interp(ss, cum, ring[:, 1])], 1)
        if not cutm.any():
            pieces = [np.vstack([pts, pts[:1]])]
        else:
            start = int(np.argmax(cutm))
            order = list(range(start, len(ss))) + list(range(0, start))
            pieces, cur = [], []
            for j in order:
                if cutm[j]:
                    if len(cur) >= 2:
                        pieces.append(np.array(cur))
                    cur = []
                else:
                    cur.append(pts[j])
            if len(cur) >= 2:
                pieces.append(np.array(cur))
        out[z['id']] = {'pieces': pieces, 'poly_page': Polygon(ring).buffer(0),
                        'info': {'drawn_as': 'W image of the rectilinear outline (1.8.0)',
                                 'corners_page': np.round(Wu(C), 2).tolist(),
                                 'gaps': [{k: (round(v, 2) if isinstance(v, float) else v) for k, v in g.items()}
                                          for g in gaps],
                                 'crossings': crossings, 'perimeter_px': round(per, 1)}}
    return out


def _room_side_lines(L, rec, Wu, rooms):
    """1.8.0 (round 3; D.4, I5): a way of L3 whose drawn line crosses a room's drawn outline between its gaps (the
    gentle curve through its places bulging over a wall its chain runs along, or crossing a wall where its chain has no
    door) is drawn as W's exact image of its chain (schem.drawn_edges): W is one-to-one, so that image crosses the
    room's outline, W's image of the true one, only where the chain crosses it, and there _sub_rooms cuts the gap. The
    visual stroke of such a way is drawn through that image. Returns (the ids of the ways so drawn, {stroke index: its
    curve} for the strokes they belong to)."""
    lg = L.lg
    by_id = {e['id']: e for e in lg['edges']}
    walls = [LineString(pc) for rm in rooms.values() for pc in rm['pieces'] if len(pc) >= 2]
    redrawn = []
    for e in rec.edges:
        pl = e.get('polyline')
        if pl is None or len(pl) < 2 or not walls:
            continue
        ln = LineString(np.asarray(pl, float))
        if not any(ln.intersects(w) for w in walls):
            continue
        img = np.asarray(Wu(S.densify(np.asarray(e['true_pts'], float), 6.0)), float)
        pl = np.asarray(pl, float)
        if np.hypot(*(img[0] - pl[0])) > np.hypot(*(img[-1] - pl[0])):
            img = img[::-1].copy()
        img[0], img[-1] = pl[0], pl[-1]
        e['polyline'] = img
        if e['id'] in by_id:
            by_id[e['id']]['draw_line'] = img
        redrawn.append(e['id'])
    curves = {}
    if redrawn:
        line_of = {e['id']: np.asarray(e['polyline'], float) for e in rec.edges}
        for si, s_ in enumerate(lg.get('strokes', [])):
            if not set(s_['edges']) & set(redrawn):
                continue
            cur, pts = s_['nodes'][0], []
            for eid in s_['edges']:
                ed = by_id[eid]
                fwd = ed['u'] == cur
                part = line_of[eid] if fwd else line_of[eid][::-1]
                pts += list(part if not pts else part[1:])
                cur = ed['v'] if fwd else ed['u']
            curves[si] = np.asarray(pts, float)
    return redrawn, curves


def _stubs(L, rec, Wu, width):
    """1.8.0 (D.4, L3 a subgraph): a drawn place where two drawn ways meet but G* has more (its side ways dropped)
    stays visible as a place: a STUB along each dropped way, the W image of the way's first stub_px from the place (at
    most 0.45 of the way's drawn length, so that it never reaches the place at its other end). Records each drawn place
    of two drawn ways with its mark (the georef's place_marks). Returns [{'pts', 'width', 'source', 'place'}]."""
    world, P = L.world, L.P
    G = world.G
    kept = {x for e in rec.edges for x in e['gstar_edges']}
    deg = {}
    for e in rec.edges:
        for n in (e['u'], e['v']):
            deg[n] = deg.get(n, 0) + 1
    A = G.adj()
    out, marks = [], {}
    for n in sorted(rec.nodes):
        if n < 0 or deg.get(n, 0) != 2:
            continue
        dropped = sorted({e for e in A[n] if e not in kept})
        if not dropped:
            marks[world.nid[n]] = {'mark': 'none needed: two ways in G* too', 'dropped_ways': []}
            continue
        drawn_st = []
        for e in dropped:
            pg = Wu(S.densify(np.asarray(G.pts_from(e, n), float), 2.0))
            Lp = polyline_length(pg)
            stub = float(P['stub_px'])
            Ls = min(stub, max(12.0, 0.45 * Lp), max(Lp - 6.0, 0.0))
            if Ls >= 0.6 * stub:
                pts = _prefix(pg, Ls)
            else:
                # a way too short on the page for a stub of its own line: a straight tick toward its far end
                d = np.asarray(pg[-1], float) - np.asarray(pg[0], float)
                if float(np.hypot(*d)) < 1e-6:
                    continue
                pts = np.array([pg[0], pg[0] + d / float(np.hypot(*d)) * 0.6 * stub])
            out.append({'pts': pts, 'width': max(3.0, 0.6 * width), 'source': world.eid[e], 'place': n})
            drawn_st.append(world.eid[e])
        mark = 'stub'
        if not drawn_st:
            # no dropped way long enough on the page for a stub: a small ring around the place
            c = np.asarray(rec.nodes[n], float)
            r = max(10.0, 1.2 * width)
            a = np.linspace(0.0, 2.0 * np.pi, 25)
            out.append({'pts': np.stack([c[0] + r * np.cos(a), c[1] + r * np.sin(a)], 1),
                        'width': max(3.0, 0.6 * width), 'source': world.eid[dropped[0]], 'place': n})
            mark = 'ring'
        marks[world.nid[n]] = {'mark': mark, 'dropped_ways': [world.eid[e] for e in dropped], 'stubs': drawn_st}
    rec.extra['place_marks'] = marks
    return out


def _left_out(rec, key, why):
    """A label left out of the level, with its reason (the georef's labels_left_out)."""
    rec.extra.setdefault('labels_left_out', []).append(key)
    rec.extra.setdefault('labels_left_out_why', {})[key] = why


def _w_image(T, polys):
    """1.8.1: W's image (through the map T) of footprint polygons, densified so that a bend of W is followed."""
    out = []
    for gg in polys:
        for pg in polys_of(gg):
            ring = S.densify(np.asarray(pg.exterior.coords, float), 8.0)
            q = Polygon(T(ring)).buffer(0)
            if not q.is_empty:
                out.append(q)
    return unary_union(out) if out else None


def _drawn_rooms(world, sub, sub_rooms, outl, pos):
    """1.8.1: the rooms this level draws: {room id: (its true polygon (capture px), its polygon on the page)}; L3 (a
    subgraph) W's image of each room it draws, L4 each enclosed plaza laid out as its outline."""
    out = {}
    if sub:
        for rid, rm in sorted((sub_rooms or {}).items()):
            zr = next((z['rec'] for z in getattr(world, 'plazas', []) if z['id'] == rid), None)
            if zr is not None and rm.get('poly_page') is not None:
                out[rid] = (zr['poly_px'], rm['poly_page'])
    for p_, ol in sorted((outl or {}).items()):
        out[ol['id']] = (ol['poly_px'], Polygon([pos[k] for k in ol['keys']]).buffer(0))
    return out


def mark_place_of(world, P, polys, T, centre_w, rooms, en=None, rec=None, Tc=None):
    """1.8.1 (mark_keeps_place): the MarkPlace of a landmark's glyph: W's image of its footprint polygons `polys`
    through T, and, when the thing stands in a room the level draws (its centre within enclosed_bound_u of the room),
    that room's page polygon; the other drawn rooms its centre must stay out of."""
    # a footprint of several groups of pieces: the group at the front (CK.front_group)
    if en is not None and en.get('front_node_int') in world.G.nodes:
        polys = CK.front_group(polys, world.G.nodes[en['front_node_int']]['p'], float(P['mark_group_gap_m']) / world.mpp)[0]
    place = _w_image(T, polys)
    if place is None:
        return None
    # the drawn rooms that hold the image of the footprint's representative point: the glyph's centre keeps to them;
    # 1.8.1 (I34): the drawn rooms that hold the thing (I34_own_share of its footprint), else none (its centre then
    # keeps out of every drawn room)
    F_ = unary_union([pg for gg in polys for pg in polys_of(gg)])
    rp = F_.representative_point()
    q = Point(*np.asarray(T(np.array([[rp.x, rp.y]])), float)[0])
    if P.get('mark_keeps_place'):
        mine = [rid for rid, (tp, _) in rooms.items() if CK.holds_thing(tp, F_, float(P['I34_own_share']))]
    else:
        mine = [rid for rid, (_, pg) in rooms.items() if pg.contains(q)]
    if not mine and not P.get('mark_keeps_place'):
        # the image of the point fell outside every drawn room (a thing at its room's wall, the room drawn as its
        # rectilinear outline): the room that holds the point in the world
        mine = [rid for rid, (tp, _) in rooms.items() if tp.buffer(0.3 / world.mpp).contains(rp)][:1]
    room = unary_union([rooms[rid][1] for rid in mine]) if mine else None
    rest = [pg for rid, (_, pg) in rooms.items() if rid not in mine]
    core, own = thing_images(world, P, polys, Tc if Tc is not None else T, place)
    place = place.buffer(float(P.get('mark_place_tol_px', 0.0)))
    cover = CK.way_cover_info(world, rec, en) if (en is not None and rec is not None) else None
    return S.MarkPlace(place, room=room, others=unary_union(rest) if rest else None, cover=cover,
                       cover_max=float(P['I32_max_cover_px']), inset=float(P['I32_inset_px']), core=core, own=own,
                       P=P, k=rec.k if rec is not None else 1.0,
                       tight=(getattr(rec, 'mark_tight', None) or {}).get(en['id'], 0) if en is not None else 0)


def _held_by(world, P, lv, en, poly_px):
    """1.8.1 (I34): the room `poly_px` (capture px) holds the thing of entry `en` (its mark's footprint at `lv`)."""
    return CK.holds_thing(poly_px, CK.mark_footprint(world, P, lv, en), float(P['I34_own_share']))


def thing_images(world, P, polys, T, place):
    """1.8.1 (I34): what a mark keeps to, through the map T its glyph is placed by: the image of the hull of the pieces
    it stands for (its core), and, when the thing stands in enclosing regions (a room, a square, the hub's square or
    island: checks.mark_regions, I34_own_share of its footprint), their images with its footprint's (`place`)."""
    pieces = [pg for gg in polys for pg in polys_of(gg)]
    if not pieces:
        return None, None
    F_ = unary_union(pieces)
    hull = F_.convex_hull
    core = _w_image(T, [hull]) if hull.geom_type == 'Polygon' else place
    ids = CK.own_regions(CK.mark_regions(world), F_, float(P['I34_own_share']))
    own = None
    if ids:
        regs = CK.mark_regions(world)
        own = unary_union([g for g in [_w_image(T, [regs[r]]) for r in ids] + [_w_image(T, [F_])] if g is not None])
    return core, own


def in_hub_area(hub, centre_w):
    """1.8.1: the thing stands in the hub's square (its outline) or on its island."""
    out = hub.get('outline_px') if hub.get('kind') == WD.HUB_SQUARE else hub.get('island_outline_px')
    if out is None or len(out) < 3:
        return False
    return Polygon(np.asarray(out, float)).buffer(0).contains(Point(*np.asarray(centre_w, float)))


def attempt(L, f, room_bends=None, bend_for=None):
    world, P, lv = L.world, L.P, L.lv
    fonts = L.fonts
    C = world.C
    hub = world.hub
    rng = np.random.default_rng(P['seed'] + {'L3': 30, 'L4': 40}[lv])
    width = WIDTH[lv]
    base = P['hand_base_px'][lv]
    ink = INK[lv]
    ink2 = INK['L3b'] if lv == 'L3' else INK['L4']
    pos = L.positions(f)
    hub_r = None
    hk = L.lg.get('hub_key')
    M_lv = world.L3c if lv == 'L3' else world.L4c
    # 1.8.0 (2.1): L3 is a subgraph of G*: no place is contracted, every way is drawn as itself
    sub = bool(L.lg.get('subgraph'))
    # the largest word, the heaviest ink and the only double stroke belong to the first entry of the prominence
    # order: a hub that is not first is drawn with the word size and ink of its place (B.7)
    hub_first = bool(world.prominence) and world.prominence[0] == 'hub'
    # a square hub drawn as one glyph (prepare_level), sized before the warp (its lines start on it)
    sq_glyph = hk is not None and hub['kind'] == WD.HUB_SQUARE and L.hub_mode == 'glyph'
    glyph0, ginfo, warp_shape, warp_inner = None, None, None, None
    inset = width + P['I5_island_inset_master_px']
    if hk is not None and hub.get('R_m') and hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND):
        # the hub's circle at its warped island radius (D.4, D.5): every line of its place starts on it, never inside
        # the island under its stroke (I5)
        hub_r = hub['R_m'] / world.mpp * L.sim.s * P['ring_enlarge'][lv]
        warp_shape = Point(*pos[hk]).buffer(hub_r)
        warp_inner = Point(*pos[hk]).buffer(hub_r - inset)
    if sq_glyph:
        # the glyph sized against the lines that do not meet the hub (their strokes through their places and bends)
        far = [LineString(S.sch.drawn_line([pos[e['u']]] + [pos[k] for k in e.get('bend_keys') or []] + [pos[e['v']]],
                                           lv)[0]) for e in L.lg['edges'] if hk not in (e['u'], e['v'])]
        glyph0, ginfo = S.square_glyph(L, pos, width, far, _block_areas(L))
        warp_shape, warp_inner = glyph0, glyph0.buffer(-inset)
    # 1.8.0 round 4 (D.5, I3): room_bends {line id: its ends 'a'/'b'}: the lines drawn leaving a room as their chain
    # leaves its door (schematic.room_door_turn), asked for by the first drawing of this attempt (below)
    L.room_bends = room_bends
    try:
        W, winfo, cw, cp, tags = S.make_warp(L, pos, hub_shape=warp_shape, hub_inner=warp_inner)
    finally:
        L.room_bends = None
    Wu = W.fwd_unrot
    rec = S.new_record(L)
    # 1.8.1 (clean round, Gemini g5 F3): the level's minor is known before any mark is placed, so that a mark's own
    # place (checks.way_cover_info, I32) is found at L4 when its front is contracted into a dead-end place
    rec.extra['minor'] = {'branch_sets': M_lv['branch_sets'], 'connections': M_lv['connections']}
    rec.warp = W
    rec.warp_type = 'piecewise'
    rec.extra['warp_kind'] = winfo['kind']
    rec.extra['chord_clearance'] = list(L.chord_moves)
    rec.extra['control_pairs'] = {'world_nav': np.round(world.inp.pix_to_nav(cw), 4).tolist(),
                                  'page_master_px': np.round(S.rotate_pts(cp, L.R, L.rc), 3).tolist(), 'tags': tags}
    rec.extra['tps'] = {'kernel': 'thin_plate_spline', 'smoothing': 0.0, 'degree': 1, 'controls': winfo['controls'],
                        'control_tags': winfo['control_tags'], 'kind_used': winfo['kind'],
                        'tps_fold_free': winfo['tps_fold']['fold_free'],
                        'hub_members_free': winfo['hub_members_free']}
    if winfo.get('released'):
        # 1.7.0 (C.3): the chain controls released near the folds of the TPS (schem.release_folds)
        rec.extra['tps']['released'] = winfo['released']
    if winfo.get('release_failed'):
        # 1.7.1 (C.3): the release gave no fold-free TPS (why)
        rec.extra['tps']['release_failed'] = winfo['release_failed']
    # 1.7.1: the departure of W's image of each way from its stroke, outside the places at its ends (information)
    rec.extra['way_departure'] = winfo.get('way_departure')
    S.drawn_edges(L, rec, Wu)
    if room_bends:
        rec.extra['room_bends'] = {e['id']: dict(e['room_bend'], landmarks=sorted((bend_for or {}).get(e['id'], [])))
                                   for e in L.lg['edges'] if e.get('room_bend')}
    draw = []
    occ = Occupancy()
    strokes = []
    lines = {e['id']: e.get('draw_line') for e in L.lg['edges']}
    for e in rec.edges:
        if lines.get(e['id']) is not None:
            # the line through its places and bends (4.3): straight strokes at L4, a gentle curve at L3; the drawn and
            # recorded line (W maps its chain onto it, schematic.warp_controls)
            e['polyline'] = np.asarray(lines[e['id']], float)
    # 1.8.0 (round 3; D.4, I5): the rooms a kept way enters, cut at their gaps before any line is drawn, and every way
    # whose line crosses a room's drawn outline between its gaps drawn as W's image of its chain (_room_side_lines)
    sub_rooms, curves = {}, {}
    if sub:
        curves = dict(L.lg.get('stroke_curves', {}))
        sub_rooms = _sub_rooms(L, rec, Wu, width)
        redrawn = []
        for _ in range(3):
            new, cv = _room_side_lines(L, rec, Wu, sub_rooms)
            if not new:
                break
            redrawn += new
            curves.update(cv)
            sub_rooms = _sub_rooms(L, rec, Wu, width)
        if redrawn:
            rec.extra['room_side_lines'] = sorted(set(redrawn))
            rec.extra['way_departure'] = S.way_departure(L, W)
    # the lines that leave a square hub glyph from one member and start at one point share their stroke from the
    # glyph to the member: drawn once, by the first of them
    shared = _shared_starts(rec, hk) if sq_glyph else {}
    for e in rec.edges:
        pl = e['polyline']
        dpl = pl
        for tag in ('u', 'v'):
            sd = shared.get('%s:%s' % (e['id'], tag))
            if sd and sd['stub_n'] > 1 and not sd['draws_stub']:
                dpl = dpl[sd['stub_n'] - 1:] if tag == 'u' else dpl[:len(dpl) - sd['stub_n'] + 1]
        if not sub:
            draw.append(('stroke', dpl, ink, width, lv == 'L3'))
        geom = LineString(pl).buffer(width / 2 + 2)
        strokes.append(geom)
        occ.add_soft(geom)
        rec.add_item('way', [world.eid[x] for x in e['gstar_edges']], geom, ink='#%02x%02x%02x' % ink, width=width,
                     passes=2 if lv == 'L3' else 1, note=e['kind'])
    outl = L.lg.get('outline', {})
    if sub:
        # 1.8.0: each visual stroke (a chain of ways through the places where two meet) drawn as one curve (round 3:
        # through W's image of the chain of a way redrawn by _room_side_lines)
        for si in sorted(curves):
            draw.append(('stroke', np.asarray(curves[si], float), ink, width, lv == 'L3'))
        # the rooms a kept way enters (D.4): W's image of each room's outline, with a gap at each opening and where a
        # way crosses it in the world (cut above)
        for rid, rm in sorted(sub_rooms.items()):
            i0_ = len(draw)
            for pc in rm['pieces']:
                draw.append(('stroke', pc, ink, width, lv == 'L3'))
            _tag_draw(rec, draw, i0_, 'room outline', rid)
            geom = unary_union([LineString(pc).buffer(width / 2 + 2) for pc in rm['pieces'] if len(pc) >= 2])
            strokes.append(geom)
            occ.add_soft(geom)
            rec.add_item(WD.DRAWN.PLAZA_OUTLINE, rid, geom, ink='#%02x%02x%02x' % ink, width=width,
                         passes=2 if lv == 'L3' else 1,
                         note='enclosed plaza: W\'s image of its outline with %d gaps (D.4)' % len(rm['info']['gaps']))
            rec.extra.setdefault('plaza_outlines', {})[rid] = rm['info']
            rec.extra.setdefault('plaza_outline_lines', {})[rid] = [np.asarray(pc, float) for pc in rm['pieces']]
        # a drawn place whose side ways L3 drops: a stub along each dropped way (D.4: the place stays visible)
        for st in _stubs(L, rec, Wu, width):
            draw.append(('stroke', st['pts'], ink, st['width'], False))
            geom = LineString(st['pts']).buffer(st['width'] / 2 + 2)
            strokes.append(geom)
            occ.add_soft(geom)
            rec.add_item('symbol', st['source'], geom, ink='#%02x%02x%02x' % ink, width=st['width'], passes=1,
                         note='stub: a way of G* that L3 drops, at its place (D.4)')
    rec.extra['junction_discs'] = S.junction_discs(rec, 16.0, exclude=((hk,) if hk is not None else ()) +
                                                   tuple(sorted(outl)))
    for jd in rec.extra['junction_discs']:
        occ.add_hard(jd, tag='junction')
    # ---- the enclosed plazas (B.1; D.4, D.5; 1.5.0): each as its laid-out outline of at most 8 corners, one stroke
    # with a gap at each opening on it (the opening's drawn width, at least gap_min_px) and at each entering line that
    # meets it elsewhere; the entering lines start at the gaps (schematic.warp_controls), none is drawn inside
    if outl:
        rec.extra['plaza_outlines'] = {}
        rec.extra['plaza_outline_lines'] = {}
    for p_, ol in sorted(outl.items()):
        ends = []
        for e in rec.edges:
            if e['u'] == p_:
                ends.append((e['id'], np.asarray(e['polyline'][0], float)))
            if e['v'] == p_:
                ends.append((e['id'], np.asarray(e['polyline'][-1], float)))
        pieces, oinfo = outline_strokes(L, pos, ol, ends)
        i0_ = len(draw)
        for pc in pieces:
            draw.append(('stroke', pc, ink, width, lv == 'L3'))
        _tag_draw(rec, draw, i0_, 'room outline', ol['id'])
        geom = unary_union([LineString(pc).buffer(width / 2 + 2) for pc in pieces if len(pc) >= 2])
        strokes.append(geom)
        occ.add_soft(geom)
        rec.add_item(WD.DRAWN.PLAZA_OUTLINE, ol['id'], geom, ink='#%02x%02x%02x' % ink, width=width,
                     passes=2 if lv == 'L3' else 1,
                     note='enclosed plaza: its outline (%d corners) with %d gaps (%s)' % (
                         len(ol['keys']), len(oinfo['gaps']), 'D.4' if lv == 'L3' else 'D.5'))
        rec.extra['plaza_outlines'][ol['id']] = oinfo
        rec.extra['plaza_outline_lines'][ol['id']] = [np.asarray(pc, float) for pc in pieces]
    # ---- the hub glyph
    hub_i0_ = len(draw)
    corridors = {}
    hub_glyph = None
    hub_info = {}
    if sq_glyph:
        # a square hub as ONE glyph (prepare_level, schem.square_glyph): its lines start on it (I18), nothing stands
        # between it and them (the corridors), no place or line inside it (I5)
        c = pos[hk]
        op = glyph0
        ring_pts = np.array(op.exterior.coords)
        draw.append(('outline', ring_pts, ink, width, lv == 'L3' and hub_first))
        hub_glyph = op.buffer(width / 2)
        rec.extra['hub_island_page'] = op.buffer(-width) if op.buffer(-width).area > 0 else op
        starts = []
        for e in rec.edges:
            if e['u'] == hk or e['v'] == hk:
                pl = e['polyline'] if e['u'] == hk else e['polyline'][::-1]
                starts.append(float(op.exterior.distance(Point(*pl[0]))))
                seg = LineString(pl).intersection(Point(*c).buffer(ginfo['r_px'] + 80))
                if not seg.is_empty:
                    corridors['line_%s' % e['id']] = seg.buffer(12).difference(op)
        dmin = min(LineString(e['polyline']).distance(op.exterior) for e in rec.edges) if rec.edges else 0.0
        hub_info = {'kind': 'glyph', 'centre_page': c.tolist(), 'r_px': ginfo['r_px'], 'corners': ginfo['corners'],
                    'nearest_way_px': dmin, 'line_start_gaps_px': starts, 'line_width_px': width, 'size': ginfo,
                    'branch_set': [world.nid[n] for n in L.lg['members'].get(hk, [])]}
        hub_touch_ok = (dmin <= width) and all(x <= L.P['I18_start_master_px'] for x in starts)
        occ.add_hard(hub_glyph, tag=('glyph', 'hub'))
        for k_, g_ in corridors.items():
            occ.add_hard(g_, tag='corridor')
        rec.glyphs['hub'] = hub_glyph
        rec.add_item('hub', 'hub', hub_glyph, ink='#%02x%02x%02x' % ink, width=width,
                     passes=2 if (lv == 'L3' and hub_first) else 1, step='glyph (simplified outline)')
        rec.extra['footprint_glyphs'] = {'hub': {'true_m2': float(hub.get('area_m2') or math.pi * hub['R_m'] ** 2),
                                                 'page_px2': float(hub_glyph.area)}}
        rec.extra['centres'] = {'hub': {'world': np.asarray(hub['centre_px'], float).tolist(), 'page': c.tolist()}}
    elif hk is not None and hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND):
        # the hub is ONE place at L3 and L4 (its branch set contracted): its circle at the warped island radius,
        # double at L3 when the hub is first in the order (D.4: radius -34 px), every line of the place starting on it
        c = pos[hk]
        r = hub_r
        dbl = lv == 'L3' and hub_first
        r_in = max(r - 34.0, 0.6 * r) if dbl else r
        draw.append(('circle', c, r, ink, width, lv == 'L3'))
        if dbl:
            draw.append(('circle', c, r_in, ink, width, True))
        hub_glyph = Point(*c).buffer(r + width / 2)
        rec.extra['hub_island_page'] = Point(*c).buffer(max(r - width, 1.0))
        starts = []
        for e in rec.edges:
            if e['u'] == hk or e['v'] == hk:
                pl = e['polyline'] if e['u'] == hk else e['polyline'][::-1]
                starts.append(float(abs(np.hypot(*(pl[0] - c)) - r)))
                seg = LineString(pl).intersection(Point(*c).buffer(r + 80))
                if not seg.is_empty:
                    corridors['line_%s' % e['id']] = seg.buffer(12).difference(Point(*c).buffer(r))
        rim = Point(*c).buffer(r).exterior
        dmin = min(LineString(e['polyline']).distance(rim) for e in rec.edges) if rec.edges else 0.0
        hub_info = {'kind': ('double circle' if dbl else 'circle (the hub is not first in the order)')
                    if lv == 'L3' else 'circle', 'centre_page': c.tolist(), 'r_px': r, 'r_inner_px': r_in,
                    'nearest_way_px': dmin, 'line_start_gaps_px': starts, 'line_width_px': width,
                    'branch_set': [world.nid[n] for n in L.lg['members'].get(hk, [])]}
        hub_touch_ok = (dmin <= width) and all(s <= L.P['I18_start_master_px'] for s in starts)
        occ.add_hard(hub_glyph, tag=('glyph', 'hub'))
        for k_, g_ in corridors.items():
            occ.add_hard(g_, tag='corridor')
        rec.glyphs['hub'] = hub_glyph
        rec.add_item('hub', 'hub', hub_glyph, ink='#%02x%02x%02x' % ink, width=width, passes=2 if lv == 'L3' else 1,
                     step='circle')
        true_m2 = float(hub['R_m'] ** 2 * math.pi)
        rec.extra['footprint_glyphs'] = {'hub': {'true_m2': true_m2, 'page_px2': float(hub_glyph.area)}}
        rec.extra['centres'] = {'hub': {'world': np.asarray(hub['centre_px'], float).tolist(), 'page': c.tolist()}}
    elif sub and L.lg.get('hub_centre') is not None and L.lg['hub_centre'] in pos:
        # 1.8.0 (L3 a subgraph): the hub is no contracted place; its glyph stands among the ways around it, at its
        # true centre (a node of the layout): a ring or island hub its circle grown or shrunk to touch the nearest
        # drawn way (4.4, I18), double when the hub is first in the order; a square hub W's image of its outline,
        # simplified to at most 8 corners, crossed by its ways (as at L2)
        c = np.asarray(pos[L.lg['hub_centre']], float)
        cw = np.asarray(hub['centre_px'], float)
        dbl = lv == 'L3' and hub_first
        lines_p = [LineString(np.asarray(e['polyline'], float)) for e in rec.edges]
        d_p = min([ln.distance(Point(*c)) for ln in lines_p] or [0.0])
        d_w = min([LineString(np.asarray(e['true_pts'], float)).distance(Point(*cw)) for e in rec.edges] or [0.0])
        if hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND):
            r = max(d_p - 0.6 * width, 0.5 * d_p, 1.0)
            r_in = max(r - 34.0, 0.6 * r) if dbl else r
            draw.append(('circle', c, r, ink, width, lv == 'L3'))
            if dbl:
                draw.append(('circle', c, r_in, ink, width, True))
            hub_glyph = Point(*c).buffer(r + width / 2)
            rec.extra['hub_island_page'] = Point(*c).buffer(max(r - width, 1.0))
            rim = Point(*c).buffer(r).exterior
            dmin = min([ln.distance(rim) for ln in lines_p] or [0.0])
            r_w = r * d_w / max(d_p, 1e-9)
            true_m2 = float(math.pi * (r_w * world.mpp) ** 2)
            hub_info = {'kind': ('double circle' if dbl else 'circle'), 'centre_page': c.tolist(), 'r_px': r,
                        'r_inner_px': r_in, 'nearest_way_px': dmin, 'line_width_px': width,
                        'clearance_px': round(d_p, 1), 'clearance_world_m': round(d_w * world.mpp, 2),
                        'island_r_px': round(hub['R_m'] / world.mpp * L.sim.s * P['ring_enlarge'][lv], 1),
                        'drawn_as': 'the hub\'s circle among the ways around it, touching the nearest (L3 a '
                                    'subgraph, 1.8.0)', 'true_m2_of': 'the disc inside the nearest way around it'}
            hub_touch_ok = dmin <= width
            occ.add_hard(hub_glyph, tag=('glyph', 'hub'))
            step_h = 'circle'
        else:
            op = Polygon(Wu(S.densify(np.vstack([np.asarray(hub['outline_px'], float),
                                                 np.asarray(hub['outline_px'], float)[:1]]), 3.0))).buffer(0)
            op = largest_polygon(op)
            tol = 2.0
            while len(op.simplify(tol).exterior.coords) - 1 > 8 and tol < 400:
                tol *= 1.5
            op = op.simplify(tol)
            ring_pts = np.array(op.exterior.coords)
            draw.append(('outline', ring_pts, ink, width, dbl))
            og = LineString(ring_pts).buffer(width / 2 + 2)
            strokes.append(og)
            occ.add_soft(og)
            hub_glyph = op
            # a region drawn as its outline (as an area is drawn as its region): a word or a box may lie inside it,
            # never on its outline stroke (I15 measures the overlap with the hub on this stroke)
            rec.extra.setdefault('region_outlines', {})['hub'] = og
            rec.extra['hub_island_page'] = op
            dmin = min([ln.distance(op.exterior) for ln in lines_p] or [0.0])
            true_m2 = float(hub.get('area_m2') or math.pi * hub['R_m'] ** 2)
            hub_info = {'kind': 'outline', 'centre_page': c.tolist(), 'corners': len(ring_pts) - 1,
                        'nearest_way_px': dmin, 'line_width_px': width,
                        'drawn_as': 'W\'s image of the square\'s outline, crossed by its ways (L3 a subgraph, 1.8.0)'}
            hub_touch_ok = dmin <= width
            step_h = 'outline (W image)'
        rec.glyphs['hub'] = hub_glyph
        rec.add_item('hub', 'hub', hub_glyph, ink='#%02x%02x%02x' % ink, width=width,
                     passes=2 if (lv == 'L3' and dbl) else 1, step=step_h)
        rec.extra['footprint_glyphs'] = {'hub': {'true_m2': true_m2, 'page_px2': float(hub_glyph.area)}}
        rec.extra['centres'] = {'hub': {'world': cw.tolist(), 'page': c.tolist()}}
    else:
        rec.extra['footprint_glyphs'] = {}
        rec.extra['centres'] = {}
        hub_touch_ok = True
    rec.extra['hub_corridors'] = corridors
    _tag_draw(rec, draw, hub_i0_, 'hub outline', 'hub')
    # ---- exits (second ink at L3): a stroke from 40 px inside to 130 px outside the body with a two-stroke head
    for key, kind, node, road, side, wp in S.exit_list(L):
        tip = S.exit_tip(L, rec, Wu, node, side, wp)
        out = np.array(S.SIDE_OUT[side])
        a, b = tip - out * 40, tip + out * 130
        nrm = np.array([-out[1], out[0]])
        h1 = b - out * 46 + nrm * 30
        h2 = b - out * 46 - nrm * 30
        draw.append(('arrow', a, b, h1, h2, ink2, width))
        poly = unary_union([LineString([a, b]).buffer(width), LineString([h1, b, h2]).buffer(width)]).convex_hull
        occ.add_hard(poly.buffer(6), tag='arrow')
        rec.add_item('exit', key, poly, ink='#%02x%02x%02x' % ink2, width=width, passes=2 if lv == 'L3' else 1)
        rec.exits.append({'key': key, 'side': side, 'kind': kind, 'node': node, 'road': road, 'tip': tip.tolist(),
                          'tip_body': tip.tolist(), 'poly': poly, 'label': None})
    # the exit words (4.2 exits row: L3 "to <short name>" in the second ink, L4 the short name of a kept exit)
    exit_groups = EW.word_groups(world, rec, lv, P, L.log)
    EW.register(rec, exit_groups)
    # ---- landmarks by how the level draws their kind (D.4, D.5): blocks, "P" boxes, zigzags, pictograms; an area is
    # its word only (placed with the labels below, on the area beside its front)
    kept = [en for en in world.Lambda if lv in en['levels']]
    order = [k for k in world.prominence if k == 'hub' or any(en['id'] == k for en in kept)]
    blocks = []
    rec.extra['sides'] = {}
    rec.extra['fronts'] = {}
    rec.extra['caps'] = {}
    rec.extra['ink_weight'] = {'hub': width * (2 if (lv == 'L3' and hub_first) else 1)}
    # the keys that share the label ladder: the kept landmarks after a first hub, else the whole order
    lad_seq = [en['id'] for en in kept] if hub_first else list(order)
    rec.extra['rep_step'] = {}
    glyph_of = {}
    block_axis = {}
    area_kept = {}
    lot_p = {}          # a car park whose label is "P": the "P" in its box is its label (D.4, D.5)
    pict_min = P['pictogram_min'] * base
    cap_px = P['enlarge_cap_px'][lv]
    e_max = P['landmark_enlarge'][lv]
    ZW, ZH = 60.0, 200.0 if lv == 'L3' else 160.0      # D.4 "a zigzag of 7 segments about 200 px tall"

    def room_T(sm):
        # 1.7.3: the room's similarity is solved with the layout (schematic.layout_level, the full fraction); an
        # attempt at a fraction f draws every place, the room's corners with them, blended from the level's similarity
        # toward that layout (lay.blend), so the room's similarity is blended the same way: its landmarks stay inside
        # the outline drawn (the solved similarity itself at f = 1)
        def T(xy, sm=sm):
            p = np.atleast_2d(np.asarray(xy, float))
            q = p - np.asarray(sm['centre_capture_px'], float)
            zq = (q[:, 0] + 1j * q[:, 1]) * complex(*sm['a'])
            solved = np.stack([zq.real, zq.imag], 1) + np.asarray(sm['centre_page_px'], float)
            return (1 - f) * L.sim(p) + f * solved
        return T
    # 1.5.1 (D.4, D.5): the boxes of a room's kept landmarks are scaled down TOGETHER (one factor per room, by 0.88)
    # until no two overlap and none crosses the room's drawn outline; each at its place through the room's similarity;
    # 1.7.3: a box that crosses the outline at its place (a thing that stands at a wall) is first moved inside it by
    # the least move (box_inside), so that the factor answers the overlaps and the room's size, never the wall
    room_k = {}
    room_move = {}
    for p_, ol in sorted(outl.items()):
        sm = ol.get('similarity')
        if sm is None:
            continue
        T_ = room_T(sm)
        rpg = Polygon([pos[k] for k in ol['keys']]).buffer(0).buffer(-width)
        near_w = ol['poly_px'].buffer(um(P, 'enclosed_bound_u') / world.mpp)
        boxes = []
        for en in kept:
            if WD.draw_class(en['kind'], en.get('tall_thin')) in (WD.DRAW_AREA, WD.DRAW_LOT, WD.DRAW_SPIRE,
                                                                   WD.DRAW_POINT):
                continue
            front = en.get('front_node_int')
            ns_ = {next((q for q, ms in M_lv['branch_sets'].items() if front in ms), front)}
            cw_ = np.asarray(C.items[en['rep']]['centroid_px'] if en['group'] else en['centroid_px'], float)
            if p_ not in ns_ or not (_held_by(world, P, lv, en, ol['poly_px']) if P.get('mark_keeps_place') else
                                     near_w.contains(Point(*cw_))):
                continue
            fps_ = [Polygon(T_(np.array(gg.exterior.coords))) for m in en['members']
                    for gg in polys_of(C.items[m]['footprint_px'])]
            r_ = S.min_rect(_union_for_rect(fps_))
            f_ = min(1 + (e_max - 1) * en['s'], cap_px / max(rect_axis(r_)[1], 1e-9))
            boxes.append((en['id'], r_, f_))
        if not boxes:
            continue
        k = 1.0
        while k > 0.05:
            gs = [box_inside(affinity.scale(r_, f_ * k, f_ * k, origin=r_.centroid), rpg) for _, r_, f_ in boxes]
            if all(g_ is not None for g_ in gs) and not any(
                    gs[i].buffer(10).intersects(gs[j]) for i in range(len(gs)) for j in range(i + 1, len(gs))):
                break
            k *= 0.88
        for (id_, r_, _), g_ in zip(boxes, gs):
            room_k[id_] = k
            if g_ is not None:
                room_move[id_] = np.array(g_.centroid.coords[0]) - np.array(r_.centroid.coords[0])
        rec.extra.setdefault('room_places', {})[ol['id']] = {'landmarks': [b[0] for b in boxes],
                                                             'common_scale': round(k, 4)}
    # 1.8.0 (L3 a subgraph): the rooms L3 draws as W's image of their outlines: the boxes of a room's landmarks through
    # W, scaled down together (by 0.88) until no two overlap and each fits inside the outline (moved inside it by the
    # least move, box_inside), as 1.5.1 and 1.7.3 do for a room drawn as one place; then, while a move inside the
    # outline turns a clear left/right or above/below relation of two of them (I11), smaller still, down to a quarter
    # of that factor (else the first factor, I11 reporting the pair)
    for rid, rm in sorted(sub_rooms.items()):
        zr = next((z['rec'] for z in getattr(world, 'plazas', []) if z['id'] == rid), None)
        rpg = rm['poly_page'].buffer(-width)
        if zr is None or rpg.is_empty:
            continue
        near_w = zr['poly_px'].buffer(um(P, 'enclosed_bound_u') / world.mpp)
        boxes = []
        cws = []
        for en in kept:
            if WD.draw_class(en['kind'], en.get('tall_thin')) in (WD.DRAW_AREA, WD.DRAW_LOT, WD.DRAW_SPIRE,
                                                                   WD.DRAW_POINT):
                continue
            cw_ = np.asarray(C.items[en['rep']]['centroid_px'] if en['group'] else en['centroid_px'], float)
            if not (_held_by(world, P, lv, en, zr['poly_px']) if P.get('mark_keeps_place') else
                    near_w.contains(Point(*cw_))) or en['id'] in room_k:
                continue
            fps_ = [Polygon(Wu(np.array(gg.exterior.coords))) for m in en['members']
                    for gg in polys_of(C.items[m]['footprint_px'])]
            r_ = S.min_rect(_union_for_rect(fps_))
            f_ = min(1 + (e_max - 1) * en['s'], cap_px / max(rect_axis(r_)[1], 1e-9))
            boxes.append((en['id'], r_, f_))
            cws.append(cw_)
        if not boxes:
            continue

        def fits(k):
            gs = [box_inside(affinity.scale(r_, f_ * k, f_ * k, origin=r_.centroid), rpg) for _, r_, f_ in boxes]
            ok = all(g_ is not None for g_ in gs) and not any(
                gs[i].buffer(10).intersects(gs[j]) for i in range(len(gs)) for j in range(i + 1, len(gs)))
            return gs, ok

        def violations(gs):
            # the clear left/right and above/below relations of two of the room's landmarks that the boxes turn (I11)
            out = []
            for i in range(len(gs)):
                for j in range(i + 1, len(gs)):
                    dw = cws[j] - cws[i]
                    dist = float(np.hypot(*dw))
                    if dist <= 0:
                        continue
                    dp = np.array(gs[j].centroid.coords[0]) - np.array(gs[i].centroid.coords[0])
                    for dim in (0, 1):
                        if abs(dw[dim]) >= P['I11_clear'] * dist and np.sign(dp[dim]) != np.sign(dw[dim]):
                            out.append((i, j, dim, float(np.sign(dw[dim]))))
            return out

        def repair(gs):
            # a box that box_inside moved past another along an axis is moved back along that axis (else the other
            # box the other way) until the two keep their true order, when it stays inside the outline and clear of
            # the others (at most a few rounds; what stays turned, I11 reports)
            gs = list(gs)
            for _ in range(2 * len(gs) + 2):
                vs = violations(gs)
                if not vs:
                    break
                moved = False
                for i, j, dim, sg in vs:
                    ci, cj = np.array(gs[i].centroid.coords[0]), np.array(gs[j].centroid.coords[0])
                    need = 4.0 - sg * (cj[dim] - ci[dim])
                    for who, d_ in ((j, sg), (i, -sg)):
                        mv = [0.0, 0.0]
                        mv[dim] = d_ * need
                        cand = affinity.translate(gs[who], *mv)
                        trial = gs[:who] + [cand] + gs[who + 1:]
                        if rpg.contains(cand) and not any(cand.buffer(10).intersects(gs[t]) for t in range(len(gs))
                                                          if t != who) and len(violations(trial)) < len(vs):
                            gs = trial
                            moved = True
                            break
                    if moved:
                        break
                if not moved:
                    break
            return gs
        k = 1.0
        while k > 0.05:
            gs, ok = fits(k)
            if ok:
                break
            k *= 0.88
        if ok and violations(gs):
            k1 = k
            best = (k1, repair(gs))
            kk = k1
            while violations(best[1]) and kk > 0.25 * k1:
                kk *= 0.88
                g2, ok2 = fits(kk)
                if not ok2:
                    continue
                g2 = repair(g2)
                if not violations(g2):
                    best = (kk, g2)
            k, gs = best
        for (id_, r_, _), g_ in zip(boxes, gs):
            room_k[id_] = k
            if g_ is not None:
                room_move[id_] = np.array(g_.centroid.coords[0]) - np.array(r_.centroid.coords[0])
        rec.extra.setdefault('room_places', {})[rid] = {'landmarks': [b[0] for b in boxes], 'common_scale': round(k, 4),
                                                        'drawn_as': 'W image of the room (L3 a subgraph)'}
    en_of = {en['id']: en for en in getattr(world, 'entries', None) or world.Lambda}
    rec.extra['mark_order'] = []

    def keep_off(mp_, av_, kind_min=None):
        # 1.8.1 (I33, schem.keep_marks_apart): the marks drawn before and the places of other things this mark keeps
        # off, and its kind's own smallest scale
        if mp_ is None:
            return mp_
        mp_.min_scale = kind_min
        if not av_:
            return mp_
        gs = []
        for x in sorted(av_.get('marks', ())):
            gs.append(glyph_of.get(x))
        for x in sorted(av_.get('places', ())):
            F_ = CK.mark_footprint(world, P, lv, en_of[x]) if x in en_of else None
            im_ = _w_image(Wu, [F_]) if F_ is not None and not F_.is_empty else None
            gs.append(im_.buffer(float(P.get('mark_place_tol_px', 0.0))) if im_ is not None else None)
        mp_.keep_off(gs, P['I33_max_page_share'])
        mp_.min_scale = kind_min
        return mp_

    # 1.8.1 (I34): the check's map (the piecewise form of W the level exports) for the marks' things and rooms
    Tc, early_pw = S.check_map(L, rec, W) if P.get('mark_keeps_place') else (None, None)
    box_at_ = None                  # (landmark id, its first draw index): its boxes, for the ink record
    for en in kept:
        if box_at_ is not None:
            _tag_draw(rec, draw, box_at_[1], 'box', box_at_[0])
        box_at_ = (en['id'], len(draw))
        k_ = en['id']
        members = [C.items[m] for m in en['members']]
        rep = C.items[en['rep']]
        front = en.get('front_node_int')
        # its front's place on the level's minor (a contracted plaza, stub or crossing: the place it joins)
        node_set = {next((p for p, ms in M_lv['branch_sets'].items() if front in ms), front)}
        centre_w = np.asarray(rep['centroid_px'] if en['group'] else en['centroid_px'], float)
        rec.extra['mark_order'].append(k_)
        # 1.8.1 (clean round): a mark of a footprint whose pieces lie apart stands for the group at its front: its
        # centre (placement, side, relations) and its true area (size order) are that group's
        area_m2 = en['area_m2']
        grp_ = CK.mark_group(world, P, lv, en) if P.get('mark_keeps_place') else None
        if grp_ is not None:
            centre_w, area_m2 = grp_
        av_ = S.avoid_of(L, k_)
        kmin_ = [None]
        cpage = Wu(centre_w)[0]
        # a landmark inside a square hub drawn as one glyph is placed beside the glyph, on its true bearing from the
        # hub's centre (its search starts just outside the glyph there)
        in_hub = sq_glyph and Polygon(np.asarray(hub['outline_px'], float)).buffer(0).contains(Point(*centre_w))

        def centre_for(c0, shape_at, sc0, in_hub=in_hub, centre_w=centre_w):
            if not in_hub:
                return c0
            dv = np.asarray(centre_w, float) - np.asarray(hub['centre_px'], float)
            if float(np.hypot(*dv)) < 1e-9:
                dv = np.asarray(c0, float) - np.asarray(pos[hk], float)
            a = math.atan2(dv[1], dv[0])
            b = ray_exit(glyph0, pos[hk], a)
            bx = shape_at(sc0).bounds
            half = 0.5 * math.hypot(bx[2] - bx[0], bx[3] - bx[1])
            return b + np.array([math.cos(a), math.sin(a)]) * (half + width + 12.0)
        kind = en['kind']
        dk = WD.draw_class(kind, en.get('tall_thin'))
        hard = strokes + blocks + [hub_glyph] + list(corridors.values()) + [ex['poly'].buffer(6) for ex in rec.exits]
        keep_place = bool(P.get('mark_keeps_place'))
        # 1.8.1: a thing standing in the hub's square drawn as its outline (a region a box may lie in) with no clear
        # position on its place outside the region is placed again with the region no obstacle to it (the outline's
        # stroke stays one); its fallbacks are taken so as well
        hub_retry = keep_place and hub_glyph is not None and not sq_glyph and in_hub_area(hub, centre_w)

        # a front in a square hub drawn as one glyph: the glyph is drawn at the front's place
        place_g = hub_glyph if (sq_glyph and hk in node_set) else None

        # a landmark inside an enclosed plaza drawn as its outline is drawn at its warped place within the outline
        # (D.4, 1.5.0): its glyph stays inside the drawn outline, whatever line is nearest
        room_pg = None
        room_S = None
        for p_, ol in outl.items():
            if p_ in node_set and (_held_by(world, P, lv, en, ol['poly_px']) if keep_place else
                                   ol['poly_px'].buffer(um(P, 'enclosed_bound_u') / world.mpp).contains(
                                       Point(*centre_w))):
                room_pg = Polygon([pos[k] for k in ol['keys']]).buffer(0).buffer(-width)
                room_S = ol.get('similarity')
        if sub and room_pg is None:
            # 1.8.0 (L3 a subgraph): a landmark inside a room L3 draws stays inside W's image of the room's outline
            for rid, rm in sorted(sub_rooms.items()):
                zr = next((z['rec'] for z in getattr(world, 'plazas', []) if z['id'] == rid), None)
                if zr is not None and (_held_by(world, P, lv, en, zr['poly_px']) if keep_place else
                                       zr['poly_px'].buffer(um(P, 'enclosed_bound_u') / world.mpp).contains(
                                           Point(*centre_w))):
                    rpg_ = rm['poly_page'].buffer(-width)
                    if not rpg_.is_empty:
                        room_pg = rpg_
                    break
        # 1.5.1 (D.4, D.5): a kept landmark inside a room keeps its place relative to the room's walls: its centre and
        # footprint through the room's own similarity (true outline -> drawn outline), first at exactly that place
        # (smaller when it would overlap a box placed before it or cross the outline), then searched around it
        Tl = Wu
        if room_S is not None:
            Tl = room_T(room_S)
            cpage = Tl(centre_w)[0]

        # 1.8.1 (mark_keeps_place): the glyph touches W's image of its footprint (through Tl, as its box is made),
        # indoors with its centre in the drawn room that holds the thing and in no other drawn room
        rooms_drawn = _drawn_rooms(world, sub, sub_rooms if sub else None, outl, pos) if keep_place else {}
        mark_place = mark_place_of(world, P, [m['footprint_px'] for m in members], Wu, centre_w, rooms_drawn,
                                   en=en, rec=rec, Tc=Tc) if keep_place else None

        stroke_ids = {id(h) for h in strokes}

        def keep_on_place(g, sc, off, rnd, shape_at, c, scales, hard_, mp_=None, okf=None, searched=False):
            # 1.8.1: a glyph still off its place after every search is drawn on it at its smallest scale, where it
            # overlaps the obstacles least (keeping its front, side and relations when it can; recorded)
            mp_ = mark_place if mp_ is None else mp_
            if mp_ is None or g is None:
                return g, sc, off, rnd
            if hub_retry:
                hard_ = [h for h in hard_ if h is not hub_glyph]
            on_ = mp_.ok(g)
            lines_ = [h for h in hard_ if id(h) in stroke_ids]
            r_ = S.keep_on_place_search(g, on_, searched, shape_at, c, scales, L.body, hard_, mp_, okf, lines_)
            if r_ is True:
                return g, sc, off, rnd          # on its place already, and no place there is better
            if r_ is None:
                rec.extra.setdefault('marks_off_place', []).append(k_)
                return g, sc, off, rnd
            rec.extra.setdefault('marks_on_place', {})[k_] = {'scale': round(float(r_[1]), 4),
                                                              'overlap_px2': round(r_[3], 1)}
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), placement=(
                'no clear position on its place: drawn on it at its smallest scale over the obstacles it overlaps '
                'least (1.8.1)'))
            return r_[0], r_[1], r_[2], len(scales)

        # 1.7.1: the memo of this landmark's placement search for its I13 fallback (the same places and verdicts)
        memo = S.PlaceMemo(rec, node_set, L.tie_px, place_geom=place_g)

        # 1.8.0 (L3 a subgraph): a landmark in a room is placed inside the room's drawn outline when a place there keeps
        # its front, side and relations (the room's ways are drawn), else like any other landmark
        in_room = [sub and room_pg is not None]
        # a landmark inside a room drawn as one place (L4; its enclosed plaza drawn as its outline): placed inside the
        # outline (schem.room_place_ok); 1.8.0 round 4 (D.4, D.5, I3): a place there on the other side of the way at
        # its front than in truth is taken again with the side kept (the nearest place inside the outline that keeps
        # it), else it stays (recorded, room_sides)
        room_path = room_pg is not None and not sub
        room_side = [False]
        pc_ = S.PlaceChecks(L, rec, front, node_set, centre_w, P['I11_clear'], body=S.landmark_body(world, en))

        def place_lm(shape_at, c, scales, body, hard_, okf, room=room_S is not None, memo_=None, place_=None):
            place_ = mark_place if place_ is None else place_
            def once(hard_):
                if room:
                    r0 = S.place_glyph(shape_at, c, scales, body, hard_, okf, max_r=0.0, place=place_)
                    if r0[0] is not None:
                        return r0
                r0 = S.place_glyph(shape_at, c, scales, body, hard_, okf, memo=memo_, place=place_)
                if r0[0] is None and in_room[0] and okf is not None:
                    in_room[0] = False
                    r0 = S.place_glyph(shape_at, c, scales, body, hard_, okf, memo=memo_, place=place_)
                return r0
            r_ = once(hard_)
            if r_[0] is None and hub_retry and any(h is hub_glyph for h in hard_):
                hard_ = [h for h in hard_ if h is not hub_glyph]
                r_ = once(hard_)
            if room_path and okf is not None and r_[0] is not None and \
                    not pc_.keeps_side(np.array(r_[0].centroid.coords[0])):
                room_side[0] = True
                r2 = once(hard_)
                room_side[0] = False
                moved = None if r2[0] is None else round(float(r2[0].centroid.distance(r_[0].centroid)), 1)
                ref = S.side_ref(L, rec, front, node_set, centre_w, body=S.landmark_body(world, en))
                rec.extra.setdefault('room_sides', {})[k_] = {
                    'side_kept': r2[0] is not None, 'moved_px': moved,
                    'line': ref[0]['id'] if ref is not None else None,
                    'end': None if ref is None else ('a' if np.allclose(ref[1][0], ref[0]['polyline'][0]) else 'b'),
                    'note': 'moved inside its room to keep its side of the way at its front (I3)' if r2[0] is not None
                    else 'no place inside its room keeps its side of the way at its front: placed as before (I3)'}
                if r2[0] is not None:
                    return r2
            return r_

        def ok_fn(g, node_set=node_set, front=front, centre_w=centre_w, place_g=place_g, room_pg=room_pg, pc=pc_,
                  memo=memo):
            if room_path:
                return S.room_place_ok(g, room_pg, pc, side=room_side[0])
            if in_room[0] and not room_pg.contains(g):
                return False
            if not memo.near(g):
                return False
            gc_ = np.array(g.centroid.coords[0])
            if not pc.keeps_side(gc_):
                return False
            # I11: left/right and above/below against every glyph placed before it and the hub, as at L2
            return pc.relations(gc_)
        if dk == WD.DRAW_AREA:
            area_kept[k_] = (en, node_set, front)
            continue
        if dk == WD.DRAW_LOT:
            side = max(1.2, P['pictogram_min']) * base
            shape_at = lambda sc, side=side: pbox_shape(side * sc)
            scales = S.shrink_scales(1.0, P['min_scale'][WD.CAR_PARK])
            if av_ or keep_place:
                scales, kmin_[0] = S.readable_scales(scales, shape_at, P, rec.k)
            keep_off(mark_place, av_, kmin_[0])
            step = 'pictogram (P box)'
            # a "P" box that is its car park's label stays off the junctions as every label does (I15)
            hard_p = hard + (rec.extra['junction_discs'] if en['labels'][lv] == WD.P_MARK else [])
            g, sc, off, rnd = place_lm(shape_at, centre_for(cpage, shape_at, scales[0]), scales, L.body, hard_p,
                                       ok_fn, memo_=memo)
            if g is None:
                g = affinity.translate(shape_at(scales[-1]), *cpage)
                sc, off = scales[-1], (0.0, 0.0)
                rec.extra['caps'][k_] = {'placement': 'no clear place: drawn at its warped centre'}
                ff = None if (room_pg is not None and not sub) else S.front_fallback(
                    rec, g, shape_at, centre_for(cpage, shape_at, scales[0]), scales, L.body, hard_p, node_set,
                    L.tie_px, place_geom=place_g, memo=memo, place=mark_place)
                if ff is not None:
                    g, sc, off, rnd = ff
                    rec.extra['caps'][k_] = {'placement': 'no place keeps every placement check: the nearest place that keeps its front (I13)'}
                g, sc, off, rnd = keep_on_place(g, sc, off, rnd, shape_at, centre_for(cpage, shape_at, scales[0]),
                                                scales, hard_p, okf=ok_fn)
            if en['labels'][lv] == WD.P_MARK:
                lot_p[k_] = len(draw)
            draw.append(('pbox', np.array(g.centroid.coords[0]), side * sc, ink2, width, lv == 'L3', base))
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), requested=1.0, scale=sc, offset_px=list(off),
                                         rounds=rnd, side_px=side * sc)
            parts = [g]
        elif dk == WD.DRAW_SPIRE:
            # L3: one zigzag per member at its place; L4: three zigzags side by side at the thing's place (D.5)
            if lv == 'L3':
                spots = [(Tl(m['centroid_px'])[0], m is rep) for m in members]
                shape_at = lambda sc: sbox(-ZW / 2 * sc, -ZH / 2 * sc, ZW / 2 * sc, ZH / 2 * sc)
            else:
                spots = [(cpage, True)]
                gw = 3 * ZW + 2 * 16.0
                shape_at = lambda sc, gw=gw: sbox(-gw / 2 * sc, -ZH / 2 * sc, gw / 2 * sc, ZH / 2 * sc)
            scales = S.shrink_scales(1.0, P['min_scale']['tall_thin'])
            if av_ or keep_place:
                scales, kmin_[0] = S.readable_scales(scales, shape_at, P, rec.k)
            parts = []
            mps = [mark_place_of(world, P, [m['footprint_px']], Wu, centre_w, rooms_drawn, en=en, rec=rec, Tc=Tc)
                   if keep_place else None
                   for m in members] if lv == 'L3' else [mark_place]
            for mp_ in mps:
                keep_off(mp_, av_, kmin_[0])
            for (cm, is_rep), mp_ in zip(spots, mps):
                cm_ = centre_for(cm, shape_at, scales[0])
                g1, sc, off, rnd = place_lm(shape_at, cm_, scales, L.body, hard + parts, ok_fn if is_rep else None,
                                            memo_=memo if is_rep else None, place_=mp_)
                if g1 is None:
                    g1, sc, off, rnd = place_lm(shape_at, cm_, scales, L.body, hard + parts, None, place_=mp_)
                found_ = g1 is not None         # 1.8.1: found by the search (clear), not drawn by a fallback
                if g1 is None:
                    g1, sc = affinity.translate(shape_at(scales[-1]), *cm), scales[-1]
                if is_rep and (room_pg is None or sub):
                    ff = S.front_fallback(rec, g1, shape_at, cm_, scales, L.body, hard + parts, node_set, L.tie_px,
                                          place_geom=place_g, memo=memo, place=mp_ if mp_ is not None else None)
                    if ff is not None:
                        g1, sc, off, rnd = ff
                        found_ = False
                        rec.extra.setdefault('front_fallbacks', []).append(k_)
                g1, sc, off, rnd = keep_on_place(g1, sc, off, rnd, shape_at, cm_, scales, hard + parts, mp_=mp_,
                                                 okf=ok_fn if is_rep else None, searched=found_)
                parts.append(g1)
                b = g1.bounds
                n_z = 1 if lv == 'L3' else 3
                zw = (b[2] - b[0] - (n_z - 1) * 16.0 * sc) / n_z
                for z in range(n_z):
                    xa = b[0] + z * (zw + 16.0 * sc)
                    draw.append(('zigzag', (xa, b[1], xa + zw, b[3]), ink, width, lv == 'L3'))
            step = 'pictogram (zigzag)'
            rec.extra['caps'][k_] = {'requested': 1.0, 'glyphs': len(parts)}
        elif dk == WD.DRAW_POINT:
            if kind in WD.SHELTER_KINDS:
                bw_, bh_ = max(pict_min * 1.6, 2.2 * base), max(pict_min, base)
                if lv == 'L4':
                    # D.5 "a bus shelter as a small box with its L4 label inside"
                    nom4 = ladder_nominal(base, en['id'], lad_seq, P['rank_drop'])
                    im_, w_, h_, _ = hand_label(en['labels']['L4'], fonts, [nom4] * len(en['labels']['L4'].split()),
                                                ink, np.random.default_rng(0), 0.0)
                    bw_, bh_ = max(bw_ * 0.6, w_ + 50), max(bh_ * 0.7, h_ + 46)
                shape_at = lambda sc, bw_=bw_, bh_=bh_: sbox(-bw_ / 2 * sc, -bh_ / 2 * sc, bw_ / 2 * sc, bh_ / 2 * sc)
                pkind = 'shelter'
            elif kind in WD.PANEL_KINDS:
                size = pict_min
                shape_at = lambda sc, size=size: board_shape(size * sc)
                pkind = 'board'
            else:
                bw_ = pict_min
                if lv == 'L4':
                    nom4 = ladder_nominal(base, en['id'], lad_seq, P['rank_drop'])
                    im_, w_, h_, _ = hand_label(en['labels']['L4'], fonts, [nom4] * len(en['labels']['L4'].split()),
                                                ink, np.random.default_rng(0), 0.0)
                    shape_at = lambda sc, w_=w_, h_=h_: sbox(-(w_ + 50) / 2 * sc, -(h_ + 46) / 2 * sc,
                                                             (w_ + 50) / 2 * sc, (h_ + 46) / 2 * sc)
                else:
                    shape_at = lambda sc, bw_=bw_: sbox(-bw_ / 2 * sc, -bw_ / 2 * sc, bw_ / 2 * sc, bw_ / 2 * sc)
                pkind = 'initial'
            scales = S.shrink_scales(1.0, P['min_scale']['point'])
            if av_ or keep_place:
                scales, kmin_[0] = S.readable_scales(scales, shape_at, P, rec.k)
            keep_off(mark_place, av_, kmin_[0])
            g, sc, off, rnd = place_lm(shape_at, centre_for(cpage, shape_at, scales[0]), scales, L.body, hard,
                                      ok_fn, memo_=memo)
            if g is None:
                g = affinity.translate(shape_at(scales[-1]), *cpage)
                sc, off = scales[-1], (0.0, 0.0)
                rec.extra['caps'][k_] = {'placement': 'no clear place: drawn at its warped centre'}
                ff = None if (room_pg is not None and not sub) else S.front_fallback(
                    rec, g, shape_at, centre_for(cpage, shape_at, scales[0]), scales, L.body, hard, node_set,
                    L.tie_px, place_geom=place_g, memo=memo, place=mark_place)
                if ff is not None:
                    g, sc, off, rnd = ff
                    rec.extra['caps'][k_] = {'placement': 'no place keeps every placement check: the nearest place that keeps its front (I13)'}
                g, sc, off, rnd = keep_on_place(g, sc, off, rnd, shape_at, centre_for(cpage, shape_at, scales[0]),
                                                scales, hard, okf=ok_fn)
            gc = np.array(g.centroid.coords[0])
            if pkind == 'board':
                txt = WD.PANEL_MARK.get(kind) if lv == 'L3' else None
                draw.append(('board', gc, size * sc, ink, width, lv == 'L3', txt, base))
            else:
                b = g.bounds
                corners = np.array([[b[0], b[1]], [b[2], b[1]], [b[2], b[3]], [b[0], b[3]]])
                draw.append(('block', corners, ink, width, False, 0.0))
                if pkind == 'shelter' and lv == 'L3':
                    draw.append(('bus', b, ink, width))
                elif pkind == 'initial' and lv == 'L3':
                    draw.append(('initial', gc, kind[:1].upper(), ink, 0.8 * base))
                if lv == 'L4':
                    block_axis[k_] = (0.0, b[2] - b[0], b[3] - b[1])
            step = 'pictogram'
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), requested=1.0, scale=sc, offset_px=list(off),
                                         rounds=rnd)
            parts = [g]
        else:
            # a building or a row: the box of its warped footprint, f = 1 + (e - 1) s, capped (C.4)
            fps = [Polygon(Tl(np.array(gg.exterior.coords))) for m in members for gg in polys_of(m['footprint_px'])]
            rect = S.min_rect(_union_for_rect(fps))
            ang, Lr, Wr = rect_axis(rect)
            f_req = 1 + (e_max - 1) * en['s']
            f_cap = min(f_req, cap_px / max(Lr, 1e-9))
            # the room's common factor (1.5.1; 1.8.0 also for a room drawn as W's image of its outline at L3)
            in_room_k = (room_S is not None or (sub and room_pg is not None)) and k_ in room_k
            if in_room_k:
                f_cap *= room_k[k_]
            rc_ = np.array(rect.centroid.coords[0])
            if in_room_k and k_ in room_move:
                rc_ = rc_ + room_move[k_]     # 1.7.3: inside the room's outline, against its wall (box_inside)
            shape_at = lambda sc, rect=rect: rect_shape(rect, sc)
            scales = S.shrink_scales(f_cap, P['min_scale'][WD.BUILDING] if not en['group'] else P['min_scale'][WD.ROW])
            if av_ or keep_place:
                scales, kmin_[0] = S.readable_scales(scales, shape_at, P, rec.k)
            if not en['group']:
                scales = S.i10_scales(rec, scales, shape_at, area_m2, k_, P['I10_area_factor'], keep=keep_place)
            keep_off(mark_place, av_, kmin_[0])
            step = 'block (hatched)' if lv == 'L3' else 'block'
            g, sc, off, rnd = place_lm(shape_at, centre_for(rc_, shape_at, scales[0]), scales, L.body, hard,
                                      ok_fn, memo_=memo)
            if g is None:
                g = affinity.translate(shape_at(scales[-1]), *rc_)
                sc, off = scales[-1], (0.0, 0.0)
                rec.extra['caps'][k_] = {'placement': 'no clear place: drawn at its warped centre'}
                ff = None if (room_pg is not None and not sub) else S.front_fallback(
                    rec, g, shape_at, centre_for(rc_, shape_at, scales[0]), scales, L.body, hard, node_set,
                    L.tie_px, place_geom=place_g, memo=memo, place=mark_place)
                if ff is not None:
                    g, sc, off, rnd = ff
                    rec.extra['caps'][k_] = {'placement': 'no place keeps every placement check: the nearest place that keeps its front (I13)'}
                g, sc, off, rnd = keep_on_place(g, sc, off, rnd, shape_at, centre_for(rc_, shape_at, scales[0]),
                                                scales, hard, okf=ok_fn)
            corners = np.array(g.exterior.coords)[:4]
            glass = bool(members[0].get('glass'))
            draw.append(('block', corners, ink, width, 'glass' if (lv == 'L3' and glass) else lv == 'L3', ang))
            if glass and lv == 'L3':
                step = 'block (glass lines)'
            block_axis[k_] = rect_axis(g)
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), requested=f_req, cap_px=cap_px, capped=f_cap,
                                         scale=sc, offset_px=list(off), rounds=rnd, extent_px=Lr * sc)
            rec.extra['footprint_glyphs'][k_] = {'true_m2': float(area_m2), 'page_px2': float(g.area)}
            parts = [g]
        if keep_place and not av_ and kmin_[0] is not None and float(sc) < float(kmin_[0]) - 1e-9:
            # 1.8.1 (I34): drawn on its thing below its kind's smallest scale (recorded)
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), below_kind_min={
                'scale': round(float(sc), 4), 'kind_min_scale': round(float(kmin_[0]), 4),
                'readable_min_side_reader_px': float(P['I33_min_side_reader_px'])})
        if av_:
            # 1.8.1 (I33): what this mark kept off, and its scale against its kind's smallest (recorded)
            rec.extra['caps'][k_] = dict(rec.extra['caps'].get(k_, {}), kept_apart={
                'keeps_off': {w_: sorted(v_) for w_, v_ in sorted(av_.items())},
                'scale': round(float(sc), 4), 'kind_min_scale': None if kmin_[0] is None else round(float(kmin_[0]), 4),
                'readable_min_side_reader_px': float(P['I33_min_side_reader_px'])})
        g = unary_union(parts)
        for pg in parts:
            blocks.append(pg.buffer(10))
            occ.add_hard(pg, tag=('glyph', k_))
        rec.glyphs[k_] = g
        glyph_of[k_] = g
        rec.add_item('landmark', k_, g, ink='#%02x%02x%02x' % (ink2 if dk == WD.DRAW_LOT else ink), width=width,
                     passes=2 if lv == 'L3' else 1, step=step)
        rec.extra['rep_step'][k_] = step
        rec.extra['ink_weight'][k_] = width
        chk = parts[0] if dk != WD.DRAW_SPIRE or lv == 'L4' else parts[[m['id'] for m in members].index(rep['id'])]
        okf, near = S.nearest_edge_ok(rec, chk, node_set, tol=L.tie_px, place_geom=place_g)
        rec.extra['fronts'][k_] = {'ok': okf, 'nearest_edge': near, 'front': world.nid.get(front),
                                   'tie_tol_px': round(L.tie_px, 2)}
        si = S.side_info(L, rec, front, node_set, np.array(chk.centroid.coords[0]), centre_w,
                         body=S.landmark_body(world, en))
        rec.extra['sides'][k_] = si
        rec.extra['centres'][k_] = {'world': centre_w.tolist(), 'page': list(chk.centroid.coords[0])}
    if box_at_ is not None:
        _tag_draw(rec, draw, box_at_[1], 'box', box_at_[0])
    if room_bends is None:
        # 1.8.0 round 4 (D.5, I3): a landmark inside a room drawn as one place that keeps its side of the way at its
        # front nowhere inside the room: this attempt is drawn again with that way leaving the room as its chain
        # leaves the door (its first real turn kept as a bend through the room's own similarity), once
        need, why = {}, {}
        for k2, v in sorted((rec.extra.get('room_sides') or {}).items()):
            if not v['side_kept'] and v.get('line') and v.get('end'):
                need[v['line']] = ''.join(sorted(set(need.get(v['line'], '') + v['end'])))
                why.setdefault(v['line'], []).append(k2)
        if need:
            return attempt(L, f, room_bends=need, bend_for=why)
    # ---- labels (handwriting, the prominence ladder)
    ladder, (hub_nom, hub_cap) = ladder_sizes(base, max(len(lad_seq), 1), rng, P['hub_word'] * base, P['rank_drop'])
    rank = {k: i for i, k in enumerate(lad_seq)}
    if not hub_first and 'hub' in rank:
        hub_nom, hub_cap = ladder[rank['hub']]
    rec.extra['label_sizes_nominal'] = {'hub': hub_nom, 'ladder': [round(s, 2) for s, _ in ladder]}
    others_all = dict(glyph_of)
    if hub_glyph is not None:
        others_all['hub'] = hub_glyph
    for g in exit_groups:
        others_all[g['key']] = g['target']
    labels_on = []
    stop = False

    def required(key):
        # the names the checks require (I6, I16): the hub (not a point hub), a destination, a top-K landmark
        if key == 'hub':
            return world.hub['kind'] != WD.HUB_POINT
        en_ = next((e for e in kept if e['id'] == key), None)
        return bool(en_ is not None and (en_.get('is_destination') or en_.get('top_k')))
    for key in order:
        req = required(key)
        if stop and not req:
            # after a name without a place the later names are left out (the names on the page stay a prefix of the
            # order, I9); 1.7.1: the required ones excepted, as at L2 (they are still tried)
            continue
        if L.prev_targets is not None and key not in L.prev_targets:
            # I8: a label names only what the previous level names
            _left_out(rec, key, 'not named at the previous level (I8)')
            continue
        if key == 'hub':
            if hub_glyph is None or not hub.get('name'):
                continue
            text = hub['labels'][lv]
            target = hub_glyph
            nom, capj = hub_nom, hub_cap
        else:
            en = next(e for e in kept if e['id'] == key)
            text = en['labels'][lv]
            target = glyph_of.get(key)
            nom, capj = ladder[rank[key]]
        nw = len(text.split())
        sizes = jittered(nom, capj, rng, nw)
        angle = float(rng.uniform(-4, 4))
        im, w0, h0, smin = hand_label(text, fonts, sizes, ink, rng, angle)
        word_h = word_h_of(fonts.get('handwriting', smin))
        others = [g_ for k2, g_ in others_all.items() if k2 != key]
        poly, cc = None, None
        inside = False
        if key == 'hub':
            # inside the (inner) circle when it fits at a size above every other label, else beside
            r_in = hub_info.get('r_inner_px', hub_info.get('r_px', 0)) - width
            # the hub's page centre: its place, or (L3 a subgraph, 1.8.0) its centre among the ways around it
            hcen = np.asarray(pos[hk] if hk is not None else pos[L.lg['hub_centre']], float)
            if hub_info.get('kind') in ('outline', 'glyph'):
                cc0 = Point(*hcen)
                hip = rec.extra['hub_island_page']          # a polygon or, cut by the frame, a multipolygon
                r_in = getattr(hip, 'exterior', hip.boundary).distance(cc0) - width
            top_other = ladder[0][0] + ladder[0][1] if ladder else 0
            s_fit = nom
            while s_fit >= (max(base, top_other + 2) if hub_first else nom - capj):
                im2, w2, h2, sm2 = hand_label(text, fonts, [s_fit] * nw, ink, rng, 0.0)
                if math.hypot(w2 / 2, h2 / 2) <= r_in:
                    cc_ = tuple(hcen)
                    poly_ = rot_box(cc_[0], cc_[1], w2, h2, 0.0)
                    if sub and strokes and unary_union(strokes).intersects(poly_):
                        # a square crossed by its ways (L3 a subgraph): the name inside only clear of them
                        s_fit -= 4
                        continue
                    im, w0, h0, smin, angle = im2, w2, h2, sm2, 0.0
                    word_h = word_h_of(fonts.get('handwriting', smin))
                    cc, poly = cc_, poly_
                    inside = True
                    break
                s_fit -= 4
        if poly is None and lv == 'L4' and key in block_axis:
            # D.5: the word written inside the box along its long axis
            ang_b, Lb_, Wb_ = block_axis[key]
            im2, w2, h2, sm2 = hand_label(text, fonts, sizes, ink, rng, ang_b)
            if w2 <= 0.9 * Lb_ and h2 <= 0.8 * Wb_:
                g0 = glyph_of[key]
                cc = tuple(np.array(g0.centroid.coords[0]))
                poly = rot_box(cc[0], cc[1], w2, h2, ang_b)
                im, w0, h0, smin, angle = im2, w2, h2, sm2, ang_b
                word_h = word_h_of(fonts.get('handwriting', smin))
                inside = True
        p_inside = False
        if poly is None and key in lot_p:
            # the "P" inside the car park's box is its label, at its rank's size (I9)
            g0 = glyph_of[key]
            cc = tuple(np.array(g0.centroid.coords[0]))
            poly, inside, p_inside = g0, True, True
            smin, angle = nom, 0.0
            word_h = word_h_of(fonts.get('handwriting', nom))
            draw[lot_p[key]] = draw[lot_p[key]] + (nom,)
        if poly is None and key in area_kept:
            # an area is its word only (4.2): on the area, beside its front (I13, I15)
            en_a, ns_a, fr_a = area_kept[key]
            ap = Polygon(Wu(S.densify(np.array(largest_polygon(C.items[en_a['rep']]['footprint_px']).exterior.coords),
                                      12.0))).buffer(0).intersection(sbox(*L.body))
            poly, cc = _area_word(L, rec, occ, strokes, ap, ns_a, w0, h0, word_h, angle, front=fr_a,
                                  footprint=C.items[en_a['rep']]['footprint_px'])
            if poly is not None:
                rec.extra.setdefault('area_polys', {})[key] = ap
        if poly is None and target is not None:
            # beside its thing: strokes hard first, then soft (never across a stroke when a free place exists)
            occ2 = _occ_with(occ, strokes)
            poly, cc = _place(occ2, target, w0, h0, L.body, word_h, others, angle, key)
            if poly is None:
                poly, cc = _place(occ, target, w0, h0, L.body, word_h, others, angle, key)
        leader = None
        if poly is None and target is not None:
            # 1.7.1 (D.4, D.5); 1.8.0 every name (no level drops a named place): a name with no free place beside its
            # thing is written at the nearest free place with a leader stroke to its thing (recorded as leader_words);
            # else smaller (L0_label_shrink, never under the I15 floor), beside its thing or with a leader
            boxes = [l_['poly'] for l_ in rec.labels] + [g_ for k2, g_ in glyph_of.items() if k2 != key] + \
                ([hub_glyph] if key != 'hub' and hub_glyph is not None else [])
            lw = _leader_word(L, occ, strokes, target, key, w0, h0, word_h, angle, boxes)
            if lw is not None:
                poly, cc, leader = lw
            else:
                for mult in P['L0_label_shrink'][1:]:
                    im_s, w_s, h_s, sm_s = hand_label(text, fonts, [x * mult for x in sizes], ink, rng, angle)
                    wh_s = word_h_of(fonts.get('handwriting', sm_s))
                    if wh_s * rec.k < P['I15_min_word_px']:
                        break
                    poly, cc = _place(_occ_with(occ, strokes), target, w_s, h_s, L.body, wh_s, others, angle, key)
                    if poly is None:
                        poly, cc = _place(occ, target, w_s, h_s, L.body, wh_s, others, angle, key)
                    if poly is None:
                        lw = _leader_word(L, occ, strokes, target, key, w_s, h_s, wh_s, angle, boxes)
                        if lw is not None:
                            poly, cc, leader = lw
                    if poly is not None:
                        im, w0, h0, smin, word_h = im_s, w_s, h_s, sm_s, wh_s
                        rec.extra.setdefault('labels_shrunk', {})[key] = mult
                        break
        if poly is None:
            # 1.8.0: the later names are still placed (no level drops a named place); this one is recorded
            L.log('%s: no free place for the label %r, none for a leader word, none smaller (recorded)' % (lv, text))
            rec.extra.setdefault('labels_left_out', []).append(key)
            rec.extra.setdefault('labels_left_out_why', {})[key] = ('no free place beside its thing, none for a '
                                                                    'leader word, none at a smaller size (D.4, D.5)')
            continue
        if not p_inside:
            draw.append(('image', im, cc))
        occ.add_hard(poly, tag='label')
        if leader is not None:
            draw.append(('leader', np.asarray(leader.coords, float), ink, max(2.0, 0.5 * width)))
            occ.add_hard(leader.buffer(max(2.0, 0.5 * width) + 2.0), tag='leader')
            rec.extra.setdefault('attach_to', {})[key] = leader
            rec.extra.setdefault('leader_words', {})[key] = {
                'text': text, 'leader_px': np.round(np.asarray(leader.coords, float), 1).tolist(),
                'length_px': round(float(leader.length), 1),
                'length_word_heights': round(float(leader.length) / max(word_h, 1e-9), 2)}
            L.log('%s: the required name %r written with a leader of %.0f px (recorded)' % (lv, text, leader.length))
        if key == 'hub':
            wa = nav(world, hub['centre_px']).tolist()
            fpw = [nav(world, hub['island_outline_px']).round(3).tolist()] if hub.get('island_outline_px') is not None \
                else None
        else:
            en = next(e for e in kept if e['id'] == key)
            wa = nav(world, C.items[en['rep']]['centroid_px']).tolist()
            fpw = [p for m in en['members'] for p in poly_world(world, C.items[m]['footprint_px'])]
        lab = rec.add_label('lab_%s' % key, text, key, True, poly, word_h, smin, key, wa, footprint_world=fpw,
                            angle=angle, style='handwriting', ink='#%02x%02x%02x' % ink, weight=round(smin, 1),
                            cls=_cls(world, key, lv))
        lab['inside_glyph'] = inside
        labels_on.append(key)
        if key in area_kept:
            # the word is the area's glyph on this level: its front, side and place are measured on it
            en_a, ns_a, fr_a = area_kept[key]
            lab['area_label'] = True
            rec.glyphs[key] = poly
            glyph_of[key] = poly
            others_all[key] = poly
            rec.add_item('area', key, poly, ink='#%02x%02x%02x' % ink, note='area word, no outline (4.2)')
            rec.extra['rep_step'][key] = 'word'
            rec.extra['ink_weight'][key] = width
            okf, near = S.nearest_edge_ok(rec, poly, ns_a, tol=L.tie_px)
            rec.extra['fronts'][key] = {'ok': okf, 'nearest_edge': near, 'front': world.nid.get(fr_a),
                                        'tie_tol_px': round(L.tie_px, 2)}
            cw_ = inv_unrot(rec.warp, np.asarray(cc, float))
            rec.extra['sides'][key] = S.side_info(L, rec, fr_a, ns_a, np.asarray(cc, float), cw_,
                                                  footprint=C.items[en_a['rep']]['footprint_px'])
            rec.extra['centres'][key] = {'world': cw_.tolist(), 'page': list(np.asarray(cc, float))}
    # ---- areas (L3; 1.8.0 L4 too: no level drops a named place): one handwritten word on the area, no outline
    area_keys = set()
    plaza_at = {pid: p for p, pid in L.lg.get('plaza', {}).items()}
    if lv in ('L3', 'L4'):
        from .render import place_box
        for a in world.areas:
            if a['landmark'] or lv not in a['levels'] or not a['labels'].get(lv):
                continue
            area_keys.add(a['id'])
            if L.prev_targets is not None and a['id'] not in L.prev_targets:
                _left_out(rec, a['id'], 'not named at the previous level (I8)')
                continue
            ap = Polygon(Wu(np.array(a['footprint_px'].exterior.coords))).buffer(0)
            text = a['labels'][lv]
            sz = 0.8 * base
            sizes = jittered(sz, 0.04 * sz, rng, len(text.split()))
            angle = float(rng.uniform(-4, 4))
            poly = None
            # 1.8.0: clear of the strokes, else over them; then smaller (L0_label_shrink, never under the I15 floor)
            for mult in P['L0_label_shrink']:
                im, w0, h0, smin = hand_label(text, fonts, [x * mult for x in sizes], ink, rng, angle)
                word_h = word_h_of(fonts.get('handwriting', smin))
                if mult < 1.0 and word_h * rec.k < P['I15_min_word_px']:
                    break
                meet = plaza_at.get(a['id'])
                for o_ in (_occ_with(occ, strokes), occ):
                    if meet is not None and meet in rec.nodes:
                        # a plaza that is not the hub: its word on it where its entering lines meet (4.2, D.4)
                        near = ap.intersection(Point(*rec.nodes[meet]).buffer(P['I15_word_heights'] * word_h))
                        poly, cc = place_box(o_, near if not near.is_empty else ap, w0, h0, L.body, word_h,
                                             others=[], on_target=True, angle=angle)
                    else:
                        poly, cc = place_box(o_, ap, w0, h0, L.body, word_h, others=[], on_target=True, angle=angle)
                    if poly is not None:
                        break
                if poly is not None:
                    if mult < 1.0:
                        rec.extra.setdefault('labels_shrunk', {})[a['id']] = mult
                    break
            if poly is None:
                rec.extra.setdefault('labels_left_out', []).append(a['id'])
                rec.extra.setdefault('labels_left_out_why', {})[a['id']] = 'no free place on its area (D.4, D.5)'
                continue
            draw.append(('image', im, cc))
            occ.add_hard(poly, tag='label')
            rec.add_label('lab_%s' % a['id'], text, a['id'], True, poly, word_h, smin, a['id'],
                          nav(world, np.array(a['footprint_px'].representative_point().coords[0])).tolist(),
                          footprint_world=poly_world(world, a['footprint_px']), angle=angle, style='handwriting',
                          ink='#%02x%02x%02x' % ink, weight=round(smin, 1), cls='area word')
            rec.labels[-1]['area_label'] = True
            rec.extra.setdefault('area_polys', {})[a['id']] = ap
            rec.add_item('area', a['id'], poly, ink='#%02x%02x%02x' % ink, note='area word, no outline (4.2)')
    rec.extra['area_keys'] = area_keys
    # ---- the exit words beside their arrows (D.4, D.5), at the last rung of the ladder (I9), L3 in the second ink; a
    # word with no free place clear of the strokes is tried smaller (exit_word_shrink), then over the strokes
    for g in exit_groups:
        nom = ladder[-1][0] if ladder else base
        ink_e = ink2 if lv == 'L3' else ink
        angle = float(rng.uniform(-4, 4))

        def measure(mult):
            im, w0, h0, smin = hand_label(g['text'], fonts, [nom * mult] * len(g['text'].split()), ink_e, rng, angle)
            return [(w0, h0, word_h_of(fonts.get('handwriting', smin)), (im, smin, mult))]
        others = EW.competitors(rec, g, [g_ for k2, g_ in others_all.items() if k2 != g['key']])
        poly, cc, got, _ = EW.place(g, EW.sizes(P, rec, measure), L.body, others,
                                    [(_occ_with(occ, strokes), None), (occ, None)], angle=angle)
        if poly is None:
            L.log('%s: no free place for the exit word %r beside its arrow (recorded)' % (lv, g['text']))
            rec.extra.setdefault('labels_left_out', []).append(g['key'])
            continue
        im, smin, mult = got
        word_h = word_h_of(fonts.get('handwriting', smin))
        if mult < 1.0:
            rec.extra.setdefault('labels_shrunk', {})[g['key']] = round(mult, 3)
        draw.append(('image', im, tuple(cc)))
        occ.add_hard(poly, tag='label')
        lab = rec.add_label('lab_%s' % g['key'], g['text'], g['key'], True, poly, word_h, smin, g['key'],
                            EW.anchor_world(world, g), world_position=EW.anchor_world(world, g), angle=angle,
                            style='handwriting', ink='#%02x%02x%02x' % ink_e, weight=round(smin, 1),
                            cls='exit word')
        EW.record(world, rec, g, lab)
    rec.extra['north_sign'] = lv == 'L3'
    # the level's minor (I1, I2, I8, I13, I19): its places with their branch sets and its lines
    rec.extra['minor'] = {'branch_sets': M_lv['branch_sets'], 'connections': M_lv['connections']}
    if sub:
        # 1.8.0 (2.1): L3 draws a subgraph of G*: every drawn place one G* place, every drawn way one G* way; its
        # visual strokes (chains through the places where two ways meet) and the marks of its places
        rec.extra['subgraph'] = True
        rec.extra['strokes'] = [list(s_['edges']) for s_ in L.lg.get('strokes', [])]
    if hk is not None:
        rec.extra['hub_place'] = hk
        rec.extra['hub_place_key'] = hk
    if sq_glyph:
        # I20 through a square hub drawn as one glyph: a route that passes the hub crosses the glyph between the
        # starts of its two lines on the page, and the square between the members they leave from in the world
        rec.extra['hub_crossing'] = _hub_crossing(world, rec, hk, L.lg['members'].get(hk, []))
    if L.hub_drawing is not None:
        rec.extra['hub_drawing'] = L.hub_drawing
    # ---- page furniture: N arrow (L3), title (L3); the scale bar last (D.7)
    Wm = L.master[0]
    if lv == 'L3':
        nx, ny = L.body[2] - 40, 30
        draw.append(('north', np.array([nx, ny + 150.0]), np.array([nx, ny + 10.0]), ink))
        rec.add_item('symbol', 'north', sbox(nx - 50, ny, nx + 50, ny + 170), ink='#%02x%02x%02x' % ink, note='N arrow')
        if world.titles.get('L3'):
            tsz = 96
            im, w0, h0, smin = hand_label(world.titles['L3'], fonts, [tsz] * len(world.titles['L3'].split()), ink, rng,
                                          0.0)
            draw.append(('image', im, (Wm / 2.0, L.body[1] / 2.0)))
            rec.add_item('symbol', 'title', sbox(Wm / 2 - w0 / 2, L.body[1] / 2 - h0 / 2, Wm / 2 + w0 / 2,
                                                 L.body[1] / 2 + h0 / 2), note='title', text=world.titles['L3'])
    sb = _scale_bar(L, rec, occ, draw, fonts, ink2, base, rng) if P['scale_info'][lv] != PM.SCALE_NONE else \
        {'scale_bar': None, 'scale_info': PM.SCALE_NONE}
    rec.extra['scale'] = sb
    # 1.8.0 (2.1, I29): whether the page carries a scale bar
    rec.extra['scale_bar_drawn'] = bool(sb.get('scale_bar'))
    rec.extra['draw'] = draw
    # ---- check data
    terms = set()
    for en in kept:
        fr = en.get('front_node_int')
        terms.add(next((p for p, ms in M_lv['branch_sets'].items() if fr in ms), fr))
    if hk is not None:
        terms.add(hk)
    terms |= {ex['node'] for ex in rec.exits if ex.get('node') is not None}
    rec.extra['terminals'] = sorted(t for t in terms if t in rec.nodes)
    blocking = []
    for k_, cg in corridors.items():
        for lab in rec.labels:
            if lab['poly'].intersects(cg):
                blocking.append('%s over %s' % (lab['label_id'], k_))
        for g_k, g_ in rec.glyphs.items():
            if g_k != 'hub' and g_.intersects(cg):
                blocking.append('%s over %s' % (g_k, k_))
    hub_info['blocking'] = blocking
    hub_info['ok'] = bool(hub_touch_ok and not blocking)
    rec.extra['hub_touch'] = hub_info
    rec.extra['hub'] = hub_info
    rec.extra['distortion'] = S.distortion_data(L, rec, W)
    rec.extra['fold'] = winfo['fold']
    words = 0
    for lab in rec.labels:
        words += WD.count_words(lab['text'])
    p_beside = sum(1 for d in draw if d[0] == 'pbox' and len(d) <= 7)     # a "P" box beside its car park's word
    words += p_beside
    words += sum(1 for d in draw if d[0] == 'board' and d[6])
    words += sum(1 for d in draw if d[0] == 'initial')
    scale_w = WD.count_words(' '.join(sb['scale_bar']['words'])) if sb.get('scale_bar') else 0
    words += scale_w
    if lv == 'L3':
        words += 1 + WD.count_words(world.titles.get('L3') or '')
    rec.extra['words_on_page'] = words
    # the 4.2 budget on the drawn page: L3 names (hub, named exits, landmarks, area words), L4 words (hub, exits,
    # landmarks with their "P" boxes, the scale cue)
    wc = WD.count_words
    lm_ids = {en['id'] for en in kept}
    area_ids = {a['id'] for a in world.areas if not a['landmark']}
    parts = {'hub': [l for l in rec.labels if l['target'] == 'hub'],
             'exits': [l for l in rec.labels if str(l['target']).startswith(('exit_', 'road_'))],
             'landmarks': [l for l in rec.labels if l['target'] in lm_ids],
             'areas': [l for l in rec.labels if l['target'] in area_ids]}
    if lv == 'L3':
        counts = {k: len(v) for k, v in parts.items()}
        mx = P['L3_names_max']
        rec.extra['names_on_page'] = sum(counts.values())
    else:
        counts = {k: sum(wc(l['text']) for l in v) for k, v in parts.items()}
        counts['landmarks'] += p_beside
        counts['scale'] = scale_w
        mx = P['L4_words_max']
    plan = world.budgets[lv]
    rec.extra['budget'] = {'unit': 'names' if lv == 'L3' else 'words', 'max': mx, 'count': sum(counts.values()),
                           'parts': counts, 'planned_count': plan['count'], 'planned_excess': plan['excess'],
                           'excess_reason': plan['excess_reason'], 'exit_words_dropped': plan['exit_words_dropped']}
    rec.extra['lines_drawn'] = len(rec.edges)
    # 4.2 LINES and 4.3 BENDS on the drawn page (I8, I17): the drawn lines with the turns of each (before the wobble)
    lp = M_lv['lines']
    turns = {e['id']: CK.drawn_turns(e['polyline'], rec.k, P) for e in rec.edges}
    # 1.8.0 (4.2 LINES): at L3 (a subgraph) a line is one visual stroke, a chain of ways through the places where two
    # of them meet, and a room's outline one line; at L4 a line of the minor
    n_lines = (len(L.lg.get('strokes', [])) + len(sub_rooms)) if sub else len(rec.edges)
    rec.extra['lines'] = {'count': n_lines, 'unit': 'strokes' if sub else 'lines of the minor',
                          'max': lp['max'], 'planned_count': lp['count'],
                          'planned_excess': lp['excess'], 'excess_reason': lp['excess_reason'],
                          'dropped_landmarks': lp['dropped_landmarks'], 'dropped_closures': lp['dropped_closures'],
                          'bends_max': P['%s_bends_max' % lv],
                          'bends_drawn_max': max([len(v) for v in turns.values()] or [0]),
                          'turns_per_line_deg': {k_: v for k_, v in sorted(turns.items())},
                          'bends_world': {e['id']: [t for _, t in e.get('turns') or []] for e in L.lg['edges']}}
    rec.content = _content(L, rec, kept, labels_on)
    S.rotate_record(rec, L.R, L.rc)
    pw, wd = S.warp_data_reused(L, rec, W, early_pw)
    rec.piecewise = pw
    rec.extra.update(wd)
    rec.extra['scale_spread'] = S.scale_spread(L, rec, W)
    rec.extra['layout'] = {'pins': L.lay_rec.get('pins'), 'active_set': L.lay_rec.get('active_set'),
                           'noise_seed': P['seed'] + {'L3': 3, 'L4': 4}[lv], 'fraction': f,
                           'scale': L.lay_rec.get('scale'), 'iterations': len(L.lay_rec.get('iterations', [])),
                           'chord_clearance': rec.extra.get('chord_clearance', [])}
    rec.extra['drawn_graph_note'] = ('L4 lines are the W images of their source chains, trimmed at the hub circle'
                                     if lv == 'L4' else 'L3 draws a subgraph of G*: each way the W image of its own '
                                     'chain, every place on it drawn as itself (1.8.0)' if sub else
                                     'L3 strokes are the W images of the kept chains')
    rec.extra['label_table'] = label_table(world, lv)
    return rec


def _cls(world, key, lv):
    if key == 'hub':
        return 'full name'
    i = world.label_class.get(lv, {}).get(key, 0)
    return ['full name', 'short name', 'head noun'][i]


def ladder_nominal(base, key, seq, drop):
    """D.4: the nominal word size of a kept landmark by its rank in the ladder sequence (the kept ones; with the hub
    when the hub is not first in the order)."""
    i = seq.index(key)
    return base * (1 - drop * i / max(len(seq) - 1, 1))


def inv_unrot(W, q):
    """The world place (capture px) of an unrotated page point."""
    q = np.atleast_2d(np.asarray(q, float))
    w, _ = W.inv((q - W.rc) @ W.R.T + W.rc)
    return np.asarray(w[0], float)


def _area_word(L, rec, occ, strokes, ap, node_set, w0, h0, word_h, angle, front=None, footprint=None):
    """An area's word on the area (I15), as near to its front as it can be so that the nearest drawn way is the one
    at its front (I13): the free places on the area within growing distances of the front. 1.8.0: a place where the
    word also lies on the area's own side of the way at its front (I3) first; that side is the one of the word's place
    in the world, so a short way that ends at the area (drawn as itself at a subgraph L3) is read the way it runs."""
    from .render import place_box
    if ap.is_empty:
        return None, None
    fr = [rec.nodes[n] for n in node_set if n in rec.nodes]
    occ2 = _occ_with(occ, strokes)

    def side_ok(poly):
        if front is None:
            return True
        c = np.array(poly.centroid.coords[0])
        si = S.side_info(L, rec, front, node_set, c, inv_unrot(rec.warp, c), footprint=footprint)
        return si['true'] in (None, 0) or si['page'] == si['true']
    first, near_ok = None, None
    for R in (240.0, 420.0, 700.0, None):
        t = ap if (R is None or not fr) else ap.intersection(Point(*fr[0]).buffer(R))
        if t.is_empty or t.area < w0 * h0 * 0.25:
            continue
        for o in (occ2, occ):
            for acc in ((side_ok, None) if front is not None else (None,)):
                poly, cc = place_box(o, t, w0, h0, L.body, word_h, others=[], on_target=True, angle=angle,
                                     accept=acc)
                if poly is None:
                    continue
                if not ap.buffer(0.5 * word_h).contains(poly.centroid):
                    continue
                if first is None:
                    first = (poly, cc)
                if S.nearest_edge_ok(rec, poly, node_set, tol=L.tie_px)[0]:
                    if acc is not None or front is None:
                        return poly, cc
                    if near_ok is None:
                        near_ok = (poly, cc)
    if near_ok is not None:
        return near_ok
    return first if first is not None else (None, None)


def _occ_with(occ, extra):
    o2 = Occupancy()
    for g, t in zip(occ.hard, occ.hard_tags):
        o2.add_hard(g, t)
    for g in extra:
        o2.add_hard(g, 'stroke')
    for g in occ.soft:
        o2.add_soft(g)
    return o2


def _leader_word(L, occ, strokes, target, key, w, h, word_h, angle, boxes):
    """1.7.1 (D.4, D.5): a required name (the hub, a top-K landmark, a destination) that finds no free place beside its
    thing is written at the nearest free place of the body, clear of the strokes by I19's distance, with a LEADER: a
    thin single stroke in the line ink from the word's near edge to its thing's box (its part on the body), at least
    half a word height long, crossing no other word or box (but a box its thing's box lies on); never a line of the
    path graph. Returns (word box,
    centre, leader) or None (also when the thing's box lies off the body)."""
    from shapely.ops import nearest_points
    from .render import place_box
    # the leader ends on the part of its thing's box that lies on the body (none: no leader); the boxes its thing's box
    # lies on (drawn over another, no clear place) are the only boxes it may cross
    boxes = [g for g in boxes if g is not None and not g.intersects(target)]
    target = target.intersection(sbox(*L.body))
    if target.is_empty or target.area <= 0:
        return None
    clear = L.P['I19_px'] / L.k
    su = unary_union(strokes) if strokes else None

    def leader_of(poly):
        a, b = nearest_points(poly, target)
        return LineString([a.coords[0], b.coords[0]])

    def accept(poly):
        if su is not None and su.distance(poly) < clear:
            return False
        ld = leader_of(poly)
        if ld.length < 0.5 * word_h:
            return False
        return not any(ld.intersects(g) for g in boxes)
    x0, y0, x1, y1 = L.body
    reach = math.hypot(x1 - x0, y1 - y0) / max(word_h, 1e-9)
    poly, cc = place_box(_occ_with(occ, strokes), target, w, h, L.body, word_h, others=[], angle=angle,
                         ignore=[('glyph', key)], max_mult=reach, step=0.5 * word_h, accept=accept)
    if poly is None:
        return None
    return poly, cc, leader_of(poly)


def _place(occ, target, w, h, body, word_h, others, angle, key):
    from .render import place_box
    return place_box(occ, target, w, h, body, word_h, others=others, angle=angle, ignore=[('glyph', key)])


def _content(L, rec, kept, labels_on):
    world = L.world
    used = sorted({x for e in rec.edges for x in e['gstar_edges']})
    bsets = (rec.extra.get('minor') or {}).get('branch_sets')
    return {'landmarks': [en['id'] for en in kept], 'areas': [a['id'] for a in world.areas if L.lv in a['levels']
                                                              and not a['landmark']],
            'exits': [ex['node'] for ex in rec.exits if ex.get('node') is not None],
            'road_exits': [ex['road'] for ex in rec.exits if ex['kind'] == WD.EXIT_ROAD],
            'nodes': sorted(rec.nodes), 'gstar_edges_used': used, 'gstar_nodes': covered_nodes(world, rec, bsets),
            'labels': labels_on, 'dropped_nodes': L.lg.get('dropped', []), 'trees': 0, 'buildings': 0}


def _scale_bar(L, rec, occ, draw, fonts, ink2, base, rng):
    """D.7: one stroke of B m x the median drawn px per walked m, end ticks 60 px, words above; the first free body
    corner (bottom-left, bottom-right, top-left, top-right) with a 40 px margin, else under the frame."""
    world = L.world
    B = world.scale_B
    vals = [polyline_length(e['polyline']) / max(e['true_length_m'], 1e-9) for e in rec.edges]
    ppm = float(np.median(vals)) if vals else L.px_per_m_sim
    Lb = B * ppm
    text = (WD.APPROX_B % B) if L.lv == 'L3' else (WD.TILDE_B % B)
    size = base
    im, w0, h0, smin = hand_label(text, fonts, [size] * len(text.split()), ink2, rng, 0.0)
    bw = max(Lb, w0) + 40
    bh = h0 + 60 + 50
    x0, y0, x1, y1 = L.body
    m = world.P['scale_corner_margin_px']
    corners = [('bottom-left', x0 + m, y1 - m - bh), ('bottom-right', x1 - m - bw, y1 - m - bh),
               ('top-left', x0 + m, y0 + m), ('top-right', x1 - m - bw, y0 + m)]
    choice = None
    allink = unary_union(occ.hard + occ.soft) if (occ.hard or occ.soft) else None
    for name, bx, by in corners:
        boxg = sbox(bx - m, by - m, bx + bw + m, by + bh + m)
        if allink is None or not boxg.intersects(allink):
            choice = (name, bx, by)
            break
    if choice is None:
        # D.7: under the frame when the page has room there, else above the frame: always on the page, never over ink
        Hm = L.master[1]
        if y1 + 20 + bh <= Hm - 10 or y0 - 20 - bh < 10:
            choice = ('under the frame', x0 + 40, y1 + 20)
        else:
            choice = ('above the frame', x0 + 40, y0 - 20 - bh)
    name, bx, by = choice
    ya = by + h0 + 40
    xa = bx + 20
    draw.append(('scalebar', np.array([xa, ya]), np.array([xa + Lb, ya]), ink2, WIDTH[L.lv]))
    draw.append(('image', im, (xa + Lb / 2.0, by + h0 / 2.0 + 6)))
    boxg = sbox(bx, by, bx + bw, by + bh)
    occ.add_hard(boxg, tag='scale')
    rec.add_item('symbol', 'scale_bar', boxg, ink='#%02x%02x%02x' % ink2, width=WIDTH[L.lv],
                 note='hand-drawn %g m bar' % B, text=text)
    return {'scale_bar': {'B_m': B, 'px': Lb, 'px_per_m': ppm, 'ends': [[xa, ya], [xa + Lb, ya]],
                          'box_px': list(boxg.bounds), 'corner': name, 'words': text.split(),
                          'scale_info': L.P['scale_info'][L.lv]}}


# ------------------------------------------------------------------------------------------------
# rendering


def render(L, rec):
    """Paper, the ink layers by the stroke engine (D.6), handwriting composited after the ink; the drawing turned by
    the page rotation about the body centre."""
    lv = L.lv
    P = L.P
    Wm, Hm = L.master
    rng = np.random.default_rng(P['seed'] + {'L3': 300, 'L4': 400}[lv])
    base_col, vig = PAPER[lv]
    pap = paper(Wm, Hm, base_col, vig, rng)
    ink = Ink(Wm, Hm)
    eng = StrokeEngine(rng, P['stroke_wobble_px'][lv], K, WIDTH[lv], double=(lv == 'L3'))
    texts = Image.new('RGBA', (Wm, Hm), (0, 0, 0, 0))
    # 1.8.1 (the ink record): the tagged commands (rooms' outlines, the hub's, landmarks' boxes) also ink their label
    tags = rec.extra.get('draw_tags') or {}
    tee_ids = sorted(set(tags.values()))
    lab = np.zeros((Hm, Wm), np.uint16) if tee_ids else None
    for i_, d in enumerate(rec.extra['draw']):
        t_ = tags.get(i_)
        RN.TEE = None if t_ is None else (lab, tee_ids.index(t_) + 1)
        kind = d[0]
        if kind == 'stroke':
            _, pts, col, w, dbl = d
            m = ink.mask(col, 1.0)
            m2 = ink.mask(col, 0.6) if dbl else None
            eng.double = dbl
            eng.stroke(m, pts, width=w, second_mask=m2)
        elif kind == 'leader':
            # 1.7.1 (D.4, D.5): a leader, one thin single stroke without overshoot
            _, pts, col, w = d
            eng.double = False
            eng.stroke(ink.mask(col, 1.0), pts, width=w, overshoot=False)
        elif kind == 'outline':
            _, pts, col, w, dbl = d
            eng.double = dbl
            eng.stroke(ink.mask(col, 1.0), np.asarray(pts, float), closed=True, width=w,
                       second_mask=ink.mask(col, 0.6) if dbl else None)
        elif kind == 'circle':
            _, c, r, col, w, dbl = d
            eng.double = dbl
            eng.circle(ink.mask(col, 1.0), c, r, width=w, second_mask=ink.mask(col, 0.6) if dbl else None)
        elif kind == 'arrow':
            _, a, b, h1, h2, col, w = d
            eng.double = lv == 'L3'
            m2 = ink.mask(col, 0.6) if lv == 'L3' else None
            eng.stroke(ink.mask(col, 1.0), [a, b], width=w, second_mask=m2)
            eng.stroke(ink.mask(col, 1.0), [h1, b], width=w, overshoot=False, second_mask=m2)
            eng.stroke(ink.mask(col, 1.0), [h2, b], width=w, overshoot=False, second_mask=m2)
        elif kind == 'pbox':
            c, side, col, w, dbl, base = d[1:7]
            h = side / 2.0
            corners = np.array([[c[0] - h, c[1] - h], [c[0] + h, c[1] - h], [c[0] + h, c[1] + h], [c[0] - h, c[1] + h]])
            eng.double = False
            # corner overshoot at most 8 % of the side
            _rect_limited(eng, ink.mask(col, 1.0), corners, w, 0.08 * side)
            f = L.fonts.get('handwriting', d[7]) if len(d) > 7 else font_for_height(L.fonts, 'handwriting', WD.P_MARK,
                                                                                     0.8 * base)
            _text_on(texts, WD.P_MARK, f, col, c)
        elif kind == 'board':
            _, c, size, col, w, dbl, txt, base = d
            bw, bh = 0.62 * size, 0.42 * size
            top = c[1] - size / 2
            corners = np.array([[c[0] - bw / 2, top], [c[0] + bw / 2, top], [c[0] + bw / 2, top + bh],
                                [c[0] - bw / 2, top + bh]])
            eng.double = False
            eng.rect(ink.mask(col, 1.0), corners, width=w)
            eng.stroke(ink.mask(col, 1.0), [[c[0], top + bh], [c[0], c[1] + size / 2]], width=w)
            if txt:
                f = L.fonts.get('handwriting', 0.32 * size)
                _text_on(texts, txt, f, col, (c[0], top + bh / 2))
        elif kind == 'block':
            _, corners, col, w, hatch, ang = d
            eng.double = lv == 'L3'
            eng.rect(ink.mask(col, 1.0), corners, width=w, second_mask=ink.mask(col, 0.6) if lv == 'L3' else None)
            if hatch == 'glass':
                # D.4 "a building whose class says glass gets a few parallel glass lines instead"
                cs_ = np.asarray(corners, float)
                e1, e2 = cs_[1] - cs_[0], cs_[3] - cs_[0]
                long_, short_ = (e1, e2) if np.hypot(*e1) >= np.hypot(*e2) else (e2, e1)
                for t in (0.3, 0.5, 0.7):
                    a_ = cs_[0] + short_ * t + long_ * 0.12
                    eng.stroke(ink.mask(col, 0.55), [a_, a_ + long_ * 0.76], width=3, overshoot=False)
            elif hatch:
                poly = Polygon(corners)
                sp = float(rng.uniform(28, 34))
                ha = 45 + float(rng.uniform(-5, 5))
                eng.hatch(ink.mask(col, float(rng.uniform(0.35, 0.45))), poly, sp, ha, 3)
        elif kind == 'zigzag':
            # D.4 "a tall thin object as a zigzag of 7 segments"
            _, (xa, ya, xb, yb), col, w, dbl = d
            pts = [(xa if k % 2 == 0 else xb, yb - (yb - ya) * k / 7.0) for k in range(8)]
            eng.double = dbl
            eng.stroke(ink.mask(col, 1.0), pts, width=w, overshoot=False,
                       second_mask=ink.mask(col, 0.6) if dbl else None)
        elif kind == 'bus':
            # D.4 "a bus shelter as a box with three windows and two wheels"
            _, (bx0, by0, bx1, by1), col, w = d
            Wb, Hb = bx1 - bx0, by1 - by0
            eng.double = False
            for k in range(3):
                wx0 = bx0 + Wb * (0.1 + 0.28 * k)
                wx1 = wx0 + Wb * 0.2
                eng.rect(ink.mask(col, 1.0), np.array([[wx0, by0 + Hb * 0.18], [wx1, by0 + Hb * 0.18],
                                                         [wx1, by0 + Hb * 0.5], [wx0, by0 + Hb * 0.5]]),
                         width=max(3.0, w - 3))
            for fx in (0.25, 0.75):
                eng.circle(ink.mask(col, 1.0), (bx0 + Wb * fx, by1), Hb * 0.12, width=max(3.0, w - 2))
        elif kind == 'initial':
            _, c, letter, col, size = d
            _text_on(texts, letter, L.fonts.get('handwriting', size), col, c)
        elif kind == 'image':
            _, im, cc = d
            x = int(round(cc[0] - im.size[0] / 2.0))
            y = int(round(cc[1] - im.size[1] / 2.0))
            texts.alpha_composite(im, (max(0, x), max(0, y)), (max(0, -x), max(0, -y)))
        elif kind == 'north':
            _, a, b, col = d
            eng.double = False
            eng.stroke(ink.mask(col, 1.0), [a, b], width=WIDTH[lv])
            eng.stroke(ink.mask(col, 1.0), [b + [-26, 40], b], width=WIDTH[lv], overshoot=False)
            eng.stroke(ink.mask(col, 1.0), [b + [26, 40], b], width=WIDTH[lv], overshoot=False)
            f = L.fonts.get('handwriting', 90)
            _text_on(texts, WD.NORTH_LETTER, f, col, (a[0] - 60, (a[1] + b[1]) / 2))
        elif kind == 'scalebar':
            _, a, b, col, w = d
            eng.double = False
            eng.stroke(ink.mask(col, 1.0), [a, b], width=w)
            for p in (a, b):
                eng.stroke(ink.mask(col, 1.0), [p + [0, -30], p + [0, 30]], width=w, overshoot=False)
    RN.TEE = None
    out = pap.copy()
    # the drawing turned by the page rotation (C.3), composited over the paper
    rot = L.rot
    M = cv2.getRotationMatrix2D((float(L.rc[0]), float(L.rc[1])), rot, 1.0)
    for key in ink.order:
        ink.layers[key] = cv2.warpAffine(ink.layers[key], M, (Wm, Hm), flags=cv2.INTER_LINEAR)
    if lab is not None:
        # the ink of each tagged item, turned as the page is, as polygons with their holes (master px)
        lab = cv2.warpAffine(lab, M, (Wm, Hm), flags=cv2.INTER_NEAREST)
        from .inkrec import label_polys
        rec.extra['ink_drawn'] = {t_: label_polys(lab, j + 1) for j, t_ in enumerate(tee_ids)}
    rec.extra.pop('draw_tags', None)
    out = ink.composite(out)
    tarr = np.array(texts)
    if abs(rot) > 1e-9:
        tarr = cv2.warpAffine(tarr, M, (Wm, Hm), flags=cv2.INTER_LINEAR)
    a = tarr[..., 3:4].astype(np.float32) / 255.0
    out = out * (1 - a) + tarr[..., :3].astype(np.float32) * a
    rec.image = Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))
    rec.extra.pop('draw', None)
    return rec.image


def _rect_limited(eng, mask, corners, w, max_over):
    rng = eng.rng
    cs = np.asarray(corners, float)
    for i in range(4):
        p, q = cs[i], cs[(i + 1) % 4]
        d = q - p
        Ld = np.hypot(*d)
        if Ld < 1e-6:
            continue
        d /= Ld
        o1, o2 = rng.uniform(0.2, 1.0, 2) * max_over
        eng.stroke(mask, [p - d * o1, q + d * o2], width=w, overshoot=False, amp_scale=0.5)


def _text_on(img, text, font, col, centre):
    d = ImageDraw.Draw(img)
    d.text((float(centre[0]), float(centre[1])), text, font=font, fill=tuple(col) + (255,), anchor='mm')
