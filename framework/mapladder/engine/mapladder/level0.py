"""L0, the real scene: the labelled top-down view (D.1)."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Point, Polygon, box as sbox

from .record import Record, label_table
from .render import (Occupancy, make_room, place_box, render_text, render_lines, paste_centered, rot_box,
                     text_size)
from . import roles as RL
from .roles import R_CODE
from .params import um
from .spec import nav, poly_world
from .warp import SimWarp
from . import words as WD
from . import exitwords as EW
from . import params as PM
from shapely.ops import unary_union


def luminance(rgb):
    return (0.2126 * rgb[..., 0] + 0.7152 * rgb[..., 1] + 0.0722 * rgb[..., 2]) / 255.0


def paint_ground(world, P):
    inp, s = world.inp, world.surf
    img = inp.rgb.astype(np.float32)
    role = s.role
    rec = {}
    road = np.isin(role, [R_CODE[RL.ROAD], R_CODE[RL.PARKING]])
    lines = s.road_line_raw | (role == R_CODE[RL.ROAD_LINE])
    pave = (role == R_CODE[RL.SIDEWALK]) | s.paved
    for name, m, target in (('road', road & ~lines, P['road_lum']),
                            ('pavement', pave & ~lines, P['pavement_lum'])):
        if not m.any():
            continue
        med = float(np.median(luminance(img[m])))
        f = target / max(med, 1e-6)
        img[m] = np.clip(img[m] * f, 0, 255)
        rec[name] = {'median_luminance_before': med, 'factor': f, 'target': target, 'pixels': int(m.sum())}
    img[lines] = np.maximum(img[lines], 240)
    # registration check: road kerb pixels of the class raster vs the strongest RGB edge within 2 px
    if road.any():
        edge = cv2.morphologyEx(s.road.astype(np.uint8), cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8)) > 0
        gray = cv2.cvtColor(inp.rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
        gm = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
        thr = np.percentile(gm, 90)
        strong = cv2.dilate((gm >= thr).astype(np.uint8), np.ones((5, 5), np.uint8)) > 0
        share = float(strong[edge].mean()) if edge.any() else 1.0
        rec['registration'] = {'kerb_pixels': int(edge.sum()), 'share_with_rgb_edge_within_2px': share}
    return np.clip(img + 0.5, 0, 255).astype(np.uint8), rec


def cap_height_ratio(font):
    b = font.getbbox('H')
    return (b[3] - b[1]) / font.size


def build_L0(world, fonts, P, log):
    inp = world.inp
    N = inp.N
    rec = Record('L0', (N, N), (2000, 2000))
    rec.body = [0, 0, N, N]
    rec.warp = SimWarp(1.0, (0.0, 0.0))
    rec.warp_type = 'similarity'
    rec.frame_extent_px = N
    rec.frame_offset_px = (0.0, 0.0)
    ground, paint_rec = paint_ground(world, P)
    img = Image.fromarray(ground).convert('RGBA')
    cap_lo, cap_hi = (f * N for f in P['L0_cap_height_frac'])
    occ = Occupancy()
    kerb_zebra = world.surf.kerb.copy()
    for z in world.zebras:
        a, b = np.array(z['a_px']), np.array(z['b_px'])
        cv2.line(kerb_zebra.view(np.uint8), tuple(np.round(a).astype(int)), tuple(np.round(b).astype(int)), 1, 60)
    kz = cv2.dilate(kerb_zebra.astype(np.uint8), np.ones((5, 5), np.uint8))
    order = world.prominence
    n_ord = len(order)
    things = []   # (key, text, anchor_geom, glyph_geom, kind, is_point)
    C = world.C
    for r, key in enumerate(order):
        cap = cap_hi - (cap_hi - cap_lo) * r / max(n_ord - 1, 1)
        if key == 'hub':
            c = world.hub['centre_px']
            isl = world.hub.get('island_outline_px')
            things.append({'key': 'hub', 'text': world.hub['labels']['L0'], 'anchor': Point(*c),
                           'glyph': Polygon(isl) if isl is not None else Point(*c).buffer(12), 'cap': cap,
                           'mode': 'centre', 'dots': [], 'angle': 0.0, 'world': nav(world, c).tolist(), 'fp': None,
                           'required': world.hub['kind'] != WD.HUB_POINT,
                           # a square is open ground named across itself: a background to the other names
                           'background': world.hub['kind'] == WD.HUB_SQUARE})
            continue
        en = next(e for e in world.Lambda if e['id'] == key)
        ms = [C.items[m] for m in en['members']]
        rep = C.items[en['rep']]
        fp = rep['footprint_px']
        dk = WD.draw_class(en['kind'], en.get('tall_thin'))
        angle = 0.0
        fpw = [p for m in ms for p in poly_world(world, m['footprint_px'])]
        if dk == WD.DRAW_AREA:
            # D.1 "area names across their areas"
            things.append({'key': key, 'text': en['labels']['L0'], 'anchor': fp.representative_point(), 'glyph': fp,
                           'cap': cap, 'mode': 'area', 'dots': [], 'angle': 0.0,
                           'world': nav(world, np.array(fp.representative_point().coords[0])).tolist(), 'fp': fpw,
                           'required': bool(en.get('is_destination') or en.get('top_k'))})
            continue
        if rep['shape'] == WD.SHAPE_LONG and not en['group'] and dk == WD.DRAW_BLOCK:
            rr = fp.minimum_rotated_rectangle
            cs = np.array(rr.exterior.coords)[:4]
            e1, e2 = cs[1] - cs[0], cs[2] - cs[1]
            ax = e1 if np.hypot(*e1) >= np.hypot(*e2) else e2
            angle = math.degrees(math.atan2(-ax[1], ax[0]))
            angle = (angle + 90) % 180 - 90
        # D.1 "a small dot where the name refers to a point: a shelter, a panel, a sculpture group, the middle of a
        #  car park"
        point_kind = en['group'] or dk != WD.DRAW_BLOCK or rep['area_m2'] < um(world.P, 'point_draw_max_u2')
        if dk == WD.DRAW_LOT:
            dots = [np.array(fp.representative_point().coords[0])]
            glyph = unary_union([m['footprint_px'] for m in ms] + [Point(*dots[0]).buffer(12)])
        elif point_kind:
            dots = [m['centroid_px'] for m in ms]
            glyph = unary_union([Point(*d).buffer(12) for d in dots])
        else:
            dots = []
            glyph = fp
        things.append({'key': key, 'text': en['labels']['L0'], 'anchor': Point(*rep['centroid_px']),
                       'axis_angle': _axis_angle(glyph) if point_kind else None,
                       'glyph': glyph, 'cap': cap, 'mode': 'dot' if point_kind else 'centre', 'dots': dots,
                       'angle': angle, 'world': nav(world, rep['centroid_px']).tolist(), 'fp': fpw,
                       'lot': unary_union([m['footprint_px'] for m in ms]) if dk == WD.DRAW_LOT else None,
                       'attach': unary_union([Point(*d).buffer(12) for d in dots]) if dots else None,
                       'required': bool(en.get('is_destination') or en.get('top_k'))})
    for a in world.areas:
        if a['landmark'] or 'L0' not in a['levels']:
            continue
        fp = a['footprint_px']
        things.append({'key': a['id'], 'text': a['labels']['L0'], 'anchor': fp.representative_point(), 'glyph': fp,
                       'cap': cap_lo, 'mode': 'area', 'dots': [], 'angle': 0.0,
                       'world': nav(world, np.array(fp.representative_point().coords[0])).tolist(),
                       'fp': poly_world(world, fp), 'required': False})
    # exits first (arrows are obstacles for the labels)
    arrows = exit_arrows(world, rec, img, occ)
    # the exit words (4.2 exits row: "to <name>" beside the arrow; an unnamed exit is an arrow only)
    exit_groups = EW.word_groups(world, rec, 'L0', P, log)
    EW.register(rec, exit_groups)
    labels_out = []
    # I15: a name within I15_word_heights of its thing (of the dot for a thing named at a point), its words no smaller
    # than I15_min_word_px in the reader copy
    floor_wh = P['I15_min_word_px'] / rec.k
    near = P['I15_word_heights']

    def try_place(t, cap, occ_in):
        font = fonts.get('typeset', cap / 0.729)
        cr = cap_height_ratio(font)
        font = fonts.get('typeset', cap / cr)
        stroke = max(3, int(font.size * 0.09))
        txt = t['text']
        w, h = text_size(font, txt, stroke)
        word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
        if word_h < floor_wh - 1e-9:
            return None
        placed = None
        nudge = 0.0
        tries = [txt]
        if len(txt.split()) >= 2:
            ws = txt.split()
            k = (len(ws) + 1) // 2
            tries.append(' '.join(ws[:k]) + '\n' + ' '.join(ws[k:]))
        angles = [t['angle']]
        if t['mode'] == 'dot' and t.get('axis_angle') is not None and abs(t['axis_angle']) > 10:
            angles.append(t['axis_angle'])
        lh = text_size(font, 'Hg', stroke)[1] * 1.15
        covered_kerb = False
        own = t['glyph']
        # areas are background regions named across themselves: never competitors of another thing's label and
        # never obstacles to it (I15, recorded interpretation); every other thing's glyph is both
        others = [t2['glyph'] for t2 in things if t2 is not t and t2['mode'] != 'area' and not t2.get('background')]
        others += [g_['target'] for g_ in exit_groups]
        occ2 = Occupancy()
        for g_, tg_ in zip(occ_in.hard, occ_in.hard_tags):
            occ2.add_hard(g_, tg_)
        for o in others:
            occ2.add_hard(o, 'glyph')
        for allow_kerb in (False, True):
            for ang in angles:
                for variant in tries:
                    lines = variant.split('\n')
                    w = max(text_size(font, l, stroke)[0] for l in lines)
                    h = lh * len(lines)
                    if t['mode'] in ('centre', 'area'):
                        # at the true place: centred on the thing, nudged along it when it covers a kerb or crossing
                        c = np.array(t['anchor'].coords[0])
                        ax = np.array([math.cos(math.radians(ang)), -math.sin(math.radians(ang))])
                        for step in [0] + [s_ * d for s_ in range(1, 40) for d in (1, -1)]:
                            for perp in (0, 1, -1, 2, -2):
                                cc = c + ax * step * 20 + np.array([-ax[1], ax[0]]) * perp * 20
                                poly = rot_box(cc[0], cc[1], w, h, ang)
                                if not sbox(0, 0, N, N).contains(poly):
                                    continue
                                if occ2.hits(poly):
                                    continue
                                if t['mode'] == 'area' and not own.buffer(0.5 * word_h).contains(poly.centroid):
                                    continue
                                if _covers(kz, poly) and not allow_kerb:
                                    continue
                                if t['mode'] != 'area' and any(poly.distance(o) < poly.distance(own) for o in others):
                                    continue
                                placed = (poly, cc)
                                nudge = float(np.hypot(*(cc - c)))
                                break
                            if placed:
                                break
                    else:
                        # a car park's name on its lot first (its true place) within I15_word_heights of its dot, then
                        # beside its dot (a point thing's name refers to the dot, D.1)
                        poly = None
                        dotg = t['attach']
                        if t.get('lot') is not None:
                            poly, cc = place_box(occ2, t['lot'], w, h, (0, 0, N, N), word_h, others=others,
                                                 angle=ang, on_target=True,
                                                 accept=lambda b, wh=word_h: b.distance(dotg) <= near * wh)
                            if poly is not None and _covers(kz, poly) and not allow_kerb:
                                poly = None
                        if poly is None:
                            poly, cc = place_box(occ2, dotg, w, h, (0, 0, N, N), word_h, others=others, angle=ang,
                                                 max_mult=near)
                            if poly is not None and _covers(kz, poly) and not allow_kerb:
                                poly = None
                        if poly is not None:
                            placed = (poly, np.array(cc))
                    if placed:
                        txt_draw, ang_used = variant, ang
                        covered_kerb = allow_kerb and _covers(kz, placed[0])
                        break
                if placed:
                    break
            if placed:
                break
        if not placed:
            return None
        return {'placed': placed, 'txt_draw': txt_draw, 'ang': ang_used, 'kerb': covered_kerb, 'nudge': nudge,
                'font': font, 'stroke': stroke, 'word_h': word_h, 'lh': lh, 'cap': cap}

    def caps_of(t, top):
        """The sizes a name is tried at: the L0_label_shrink steps; a name the checks require or a name at a point
        then smaller by label_floor_step down to the I15 floor."""
        out = [top * m for m in P['L0_label_shrink']]
        if t['required'] or t['mode'] == 'dot':
            c = out[-1]
            while True:
                c *= P['label_floor_step']
                f = fonts.get('typeset', c / cap_height_ratio(fonts.get('typeset', c / 0.729)))
                if f.getbbox('Hg')[3] - f.getbbox('Hg')[1] < floor_wh:
                    break
                out.append(c)
        return out

    # the names in prominence order at their ladder sizes; a name that finds no place is tried smaller (and every
    # later name is then no larger, so that the sizes stay non-increasing along the order, I9); a name the checks
    # require (a destination, a top-K landmark, the hub: I6, I16) that finds no place at any size makes room by
    # nudging the names already placed (render.make_room, recorded)
    ceiling = float('inf')
    got_of = {}
    by_key = {t['key']: t for t in things}
    order_keys = [t['key'] for t in things]
    for t in things:
        got = None
        caps = caps_of(t, min(t['cap'], ceiling))
        for cap in caps:
            got = try_place(t, cap, occ)
            if got is not None:
                break
        if got is None and t['required']:
            for cap in caps:
                got, moved, occ_new = make_room(
                    occ, {k: g_['placed'][0] for k, g_ in got_of.items()}, t['key'],
                    lambda o, cap=cap, t=t: (lambda r: (r['placed'][0], r) if r else None)(try_place(t, cap, o)),
                    lambda k, o: (lambda r: (r['placed'][0], r) if r else None)(
                        try_place(by_key[k], got_of[k]['cap'], o)), order_keys)
                if got is not None:
                    got = got[1]
                    occ.assign(occ_new)
                    for k, (_, r) in moved.items():
                        old = got_of[k]['placed'][1]
                        got_of[k] = r
                        rec.extra.setdefault('labels_nudged', {})[k] = {
                            'for': t['key'], 'moved_master_px': round(float(np.hypot(*(np.asarray(r['placed'][1]) -
                                                                                      np.asarray(old)))), 1)}
                        log('L0: the label %r nudged %.0f px to make room for %r (recorded)'
                            % (by_key[k]['text'], rec.extra['labels_nudged'][k]['moved_master_px'], t['text']))
                    break
        if got is None:
            log('L0: no free place for the label %r (left out, recorded)' % t['text'])
            rec.extra.setdefault('labels_left_out', []).append(t['key'])
            continue
        if got['cap'] < t['cap'] - 1e-9:
            rec.extra.setdefault('labels_shrunk', {})[t['key']] = round(got['cap'] / t['cap'], 3)
        if t['key'] in world.prominence:
            ceiling = min(ceiling, got['cap'])
        if not any(tg == ('label', t['key']) for tg in occ.hard_tags):
            occ.add_hard(got['placed'][0], tag=('label', t['key']))
        got_of[t['key']] = got
    # drawn in the order of the names, once every place is settled
    for t in things:
        got = got_of.get(t['key'])
        if got is None:
            continue
        txt = t['text']
        poly, cc = got['placed']
        txt_draw, ang_used, covered_kerb, nudge = got['txt_draw'], got['ang'], got['kerb'], got['nudge']
        font, stroke, word_h, lh = got['font'], got['stroke'], got['word_h'], got['lh']
        lines = txt_draw.split('\n')
        im = render_lines(lines, font, (255, 255, 255, 255), stroke=stroke, stroke_fill=(20, 20, 20, 255),
                          angle=ang_used, line_h=lh)
        paste_centered(img, im, cc)
        for d in t['dots']:
            r = max(10, int(t['cap'] * 0.14))
            dr = ImageDraw.Draw(img)
            dr.ellipse([d[0] - r, d[1] - r, d[0] + r, d[1] + r], fill=(255, 255, 255, 255), outline=(20, 20, 20, 255),
                       width=max(3, r // 3))
            rec.add_item('marker', t['key'], Point(*d).buffer(r), ink='#ffffff', width=r)
        ink_h = word_h
        lab = rec.add_label('lab_%s' % t['key'], t['text'], t['key'], t['key'] != 'hub' or True, poly, ink_h, font.size,
                            t['key'], t['world'], footprint_world=t['fp'], angle=ang_used, ink='#ffffff',
                            weight='bold halo', cls='full name')
        lab['nudge_px'] = nudge
        if t['mode'] == 'area':
            lab['area_label'] = True
        lab['lines'] = len(lines)
        if covered_kerb:
            lab['covers_kerb'] = True
            rec.extra.setdefault('labels_over_kerb', []).append(t['key'])
            log('L0: the label %r found no place clear of kerbs and crossings: it covers a kerb (recorded)' % txt)
        if t['mode'] == 'dot':
            rec.extra.setdefault('attach_to', {})[t['key']] = t['attach']
        rec.glyphs[t['key']] = t['glyph']
        labels_out.append(t['key'])
    # the exit words, after the names (the budgets drop them first, 4.2), no larger than the last name placed (I9);
    # a word with no free place beside its arrow is tried smaller and on two lines, clear of kerbs and crossings first
    glyphs = [t['glyph'] for t in things if t['mode'] != 'area' and not t.get('background')]
    rec.extra['area_keys'] = {t['key'] for t in things if t.get('background')}
    for g in exit_groups:
        def measure(mult, g=g):
            cap = min(cap_lo, ceiling) * mult
            font = fonts.get('typeset', cap / 0.729)
            font = fonts.get('typeset', cap / cap_height_ratio(font))
            stroke = max(3, int(font.size * 0.09))
            lh = text_size(font, 'Hg', stroke)[1] * 1.15
            word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
            ws = g['text'].split()
            variants = [[g['text']]] + ([[' '.join(ws[:(len(ws) + 1) // 2]), ' '.join(ws[(len(ws) + 1) // 2:])]]
                                        if len(ws) >= 2 else [])
            return [(max(text_size(font, l_, stroke)[0] for l_ in v), lh * len(v) if len(v) > 1 else
                     text_size(font, v[0], stroke)[1], word_h, (font, stroke, lh, v, mult)) for v in variants]
        occ2 = Occupancy()
        for g_, tg_ in zip(occ.hard, occ.hard_tags):
            occ2.add_hard(g_, tg_)
        for o in glyphs:
            occ2.add_hard(o, 'glyph')
        others = EW.competitors(rec, g, glyphs + [g2['target'] for g2 in exit_groups if g2 is not g])
        poly, cc, got, npass = EW.place(g, EW.sizes(P, rec, measure), (0, 0, N, N), others,
                                        [(occ2, lambda b: not _covers(kz, b)), (occ2, None)])
        if poly is None:
            log('L0: no free place for the exit word %r (left out, recorded)' % g['text'])
            rec.extra.setdefault('labels_left_out', []).append(g['key'])
            continue
        font, stroke, lh, lines, mult = got
        occ.add_hard(poly, tag='label')
        im = render_lines(lines, font, (255, 255, 255, 255), stroke=stroke, stroke_fill=(20, 20, 20, 255),
                          angle=0.0, line_h=lh)
        paste_centered(img, im, cc)
        word_h = font.getbbox('Hg')[3] - font.getbbox('Hg')[1]
        lab = rec.add_label('lab_%s' % g['key'], g['text'], g['key'], True, poly, word_h, font.size, g['key'],
                            EW.anchor_world(world, g), world_position=EW.anchor_world(world, g), ink='#ffffff',
                            weight='bold halo', cls='exit word')
        lab['lines'] = len(lines)
        if mult < 1.0:
            rec.extra.setdefault('labels_shrunk', {})[g['key']] = round(mult, 3)
        if npass:
            lab['covers_kerb'] = True
            rec.extra.setdefault('labels_over_kerb', []).append(g['key'])
            log('L0: the exit word %r found no place clear of kerbs and crossings: it covers a kerb (recorded)'
                % g['text'])
        EW.record(world, rec, g, lab)
    # scale bar 0-B1 m in four parts, in the corner with the least content (none when scale_info is 'none', 4.2)
    sb = scale_bar_L0(world, rec, img, fonts, occ) if P['scale_info']['L0'] != PM.SCALE_NONE else \
        {'scale_bar': None, 'scale_info': PM.SCALE_NONE}
    rec.image = img.convert('RGB')
    rec.extra.update({'paint': paint_rec, 'scale': sb, 'arrows': arrows,
                      'drawn_graph_note': 'L0 draws no ways: the nodes and edges are G* at their true image places'})
    # 6.2: the words on the page (the names and the scale bar's words) and the label table of the level
    rec.extra['words_on_page'] = (sum(WD.count_words(lab['text']) for lab in rec.labels) +
                                  (WD.count_words(' '.join(sb['scale_bar']['words'])) if sb['scale_bar'] else 0))
    rec.extra['label_table'] = label_table(world, 'L0')
    # the drawn graph of L0 = G* through the identity (truth only)
    for n, nd in world.G.nodes.items():
        rec.nodes[n] = nd['p'] + 0.5
    for e, d in world.G.edges.items():
        rec.edges.append({'id': 'd%s' % world.eid[e], 'u': d['a'], 'v': d['b'], 'gstar_edges': [e],
                          'polyline': d['pts'] + 0.5, 'kind': d['kind']})
    rec.params = {'paint': {'road_lum': P['road_lum'], 'pavement_lum': P['pavement_lum']},
                  'cap_height_px': [cap_lo, cap_hi],
                  'scale_info': ('exact bar 0-%g m' % world.scale_B1) if sb['scale_bar'] else PM.SCALE_NONE}
    rec.extra['area_polys'] = {a['id']: a['footprint_px'] for a in world.areas if 'L0' in a['levels']}
    rec.extra['nudges'] = {l['target']: round(l.get('nudge_px', 0.0), 1) for l in rec.labels}
    rec.content = {'landmarks': [en['id'] for en in world.Lambda], 'areas': [a['id'] for a in world.areas],
                   'exits': [ex['node'] for ex in world.exits], 'road_exits': [r['id'] for r in world.roads
                                                                              if not r['way_exits']],
                   'labels': labels_out}
    return rec


def _axis_angle(geom):
    """The long-axis angle (degrees, counter-clockwise, in (-90, 90]) of a geometry's minimum rotated rectangle when
    it is at least twice as long as wide, else None."""
    rr = geom.minimum_rotated_rectangle
    if rr.geom_type != 'Polygon':
        return None
    cs = np.array(rr.exterior.coords)[:4]
    e1, e2 = cs[1] - cs[0], cs[2] - cs[1]
    l1, l2 = np.hypot(*e1), np.hypot(*e2)
    if min(l1, l2) <= 0 or max(l1, l2) < 2 * min(l1, l2):
        return None
    ax = e1 if l1 >= l2 else e2
    a = math.degrees(math.atan2(-ax[1], ax[0]))
    return (a + 90) % 180 - 90


def _covers(mask_u8, poly):
    b = [int(v) for v in poly.bounds]
    H, W = mask_u8.shape
    x0, y0, x1, y1 = max(0, b[0]), max(0, b[1]), min(W, b[2] + 1), min(H, b[3] + 1)
    if x1 <= x0 or y1 <= y0:
        return False
    sub = mask_u8[y0:y1, x0:x1]
    if not sub.any():
        return False
    m = np.zeros(sub.shape, np.uint8)
    pts = np.round(np.array(poly.exterior.coords) - [x0, y0]).astype(np.int32)
    cv2.fillPoly(m, [pts], 1)
    return bool((sub & m).any())


def exit_positions(world):
    """(key, frame point (capture px), side, kind) for every way exit and every road without a way exit."""
    out = []
    for ex in world.exits:
        out.append(('exit_%s' % world.nid[ex['node']], world.G.nodes[ex['node']]['p'], ex['side'], 'way', ex))
    for r in world.roads:
        if not r['way_exits']:
            out.append(('road_%s' % r['id'], r['frame_point_px'], r['side'], 'road', r))
    return out


def arrow_poly(tip, side, L, W_):
    d = {'N': (0, -1), 'S': (0, 1), 'W': (-1, 0), 'E': (1, 0)}[side]
    d = np.array(d, float)
    nrm = np.array([-d[1], d[0]])
    base = tip - d * L
    head = tip - d * L * 0.45
    pts = [base + nrm * W_ * 0.18, head + nrm * W_ * 0.18, head + nrm * W_ * 0.5, tip, head - nrm * W_ * 0.5,
           head - nrm * W_ * 0.18, base - nrm * W_ * 0.18]
    return Polygon([tuple(p) for p in pts])


def exit_arrows(world, rec, img, occ):
    N = world.N
    d = ImageDraw.Draw(img)
    out = []
    for key, p, side, kind, ref in exit_positions(world):
        tip = np.array(p, float) + 0.5
        tip = np.clip(tip, 2, N - 2)
        L, W_ = 110.0, 80.0
        poly = arrow_poly(tip, side, L, W_)
        pts = [tuple(q) for q in np.array(poly.exterior.coords)]
        d.polygon(pts, fill=(255, 255, 255, 255), outline=(20, 20, 20, 255), width=5)
        occ.add_hard(poly.buffer(6), tag='arrow')
        rec.add_item('exit', key, poly, ink='#ffffff', width=5)
        rec.exits.append({'key': key, 'side': side, 'kind': kind, 'tip': tip.tolist(), 'poly': poly,
                          'node': ref['node'] if kind == 'way' else None, 'road': ref['road'] if kind == 'way'
                          else ref['id'], 'label': None})
        out.append({'key': key, 'side': side, 'tip_px': tip.tolist()})
    return out


def scale_bar_L0(world, rec, img, fonts, occ):
    N = world.N
    B1 = world.scale_B1
    ppm = 1.0 / world.inp.mpp
    L = B1 * ppm
    font = fonts.get('typeset', 44)
    pad = 60
    gray = cv2.cvtColor(np.array(img.convert('RGB')), cv2.COLOR_RGB2GRAY).astype(np.float32)
    gm = np.hypot(cv2.Sobel(gray, cv2.CV_32F, 1, 0), cv2.Sobel(gray, cv2.CV_32F, 0, 1))
    bw, bh = L + 260, 150
    corners = {'bottom-right': (N - pad - bw, N - pad - bh), 'bottom-left': (pad, N - pad - bh),
               'top-right': (N - pad - bw, pad), 'top-left': (pad, pad)}
    best = None
    for name, (x, y) in corners.items():
        bx = sbox(x, y, x + bw, y + bh)
        if occ.hits(bx):
            continue
        content = float(gm[int(y):int(y + bh), int(x):int(x + bw)].mean())
        if best is None or content < best[0]:
            best = (content, name, x, y, bx)
    if best is None:
        name, (x, y) = 'bottom-right', corners['bottom-right']
        bx = sbox(x, y, x + bw, y + bh)
    else:
        _, name, x, y, bx = best
    d = ImageDraw.Draw(img)
    y0 = y + 90
    x0 = x + 30
    for k in range(4):
        xa, xb = x0 + k * L / 4, x0 + (k + 1) * L / 4
        fill = (255, 255, 255, 255) if k % 2 == 0 else (30, 30, 30, 255)
        d.rectangle([xa, y0, xb, y0 + 22], fill=fill, outline=(20, 20, 20, 255), width=4)
    for k in range(5):
        xa = x0 + k * L / 4
        txt = '%g' % (B1 * k / 4) + (' m' if k == 4 else '')
        im = render_text(txt, font, (255, 255, 255, 255), stroke=4, stroke_fill=(20, 20, 20, 255))
        paste_centered(img, im, (xa + (14 if k == 4 else 0), y0 - 40))
    occ.add_hard(bx, tag='scale')
    rec.add_item('symbol', 'scale_bar', bx, ink='#ffffff', width=4, note='exact scale bar 0-%g m' % B1)
    return {'scale_bar': {'B1_m': B1, 'px': L, 'px_per_m': ppm, 'corner': name, 'box_px': list(bx.bounds),
                          'words': ['%g' % (B1 * k / 4) for k in range(5)] + ['m']}}
