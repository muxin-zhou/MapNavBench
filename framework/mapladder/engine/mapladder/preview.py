"""The world stage's previews (review/<area>/world/): surfaces.png, network.png, candidates.png, hub.png and world.md.

They show what the world model derived, so that an agent can judge it (and write an adapter) before any map is drawn.
Deterministic: fixed sizes, fixed colours, no timestamps.
"""
import math
import os

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon

from . import roles as RL
from . import words as WD
from .landmarks import polys_of
from .roles import R_CODE
from .util import save_png, write_text
from .params import um

PREVIEW_PX = 1600
ROLE_COLOURS = {RL.ROAD: (120, 128, 150), RL.PARKING: (150, 140, 190), RL.ROAD_LINE: (255, 255, 255),
                RL.SIDEWALK: (245, 170, 80), RL.LAWN: (120, 200, 90), RL.OPEN_GROUND: (215, 200, 170),
                RL.BUILDING: (70, 70, 70), RL.WALL: (200, 90, 40), RL.FENCE: (230, 120, 40), RL.WATER: (70, 140, 230),
                RL.BRIDGE: (170, 90, 200), RL.BARRIER: (20, 20, 20), RL.UNKNOWN: (255, 0, 255),
                RL.OCCLUDER: (255, 0, 255), RL.VEGETATION: (40, 120, 40)}
KIND_COLOURS = {WD.BUILDING: (220, 40, 40), WD.CAR_PARK: (40, 90, 220), WD.LAWN: (30, 150, 30),
                WD.SQUARE: (200, 120, 0), WD.WATER: (0, 120, 200), WD.YARD: (150, 60, 150)}


class _View:
    def __init__(self, world, fonts):
        self.w = world
        self.N = world.N
        self.k = PREVIEW_PX / float(self.N)
        self.font = fonts.get('typeset_regular', 15)
        self.font_b = fonts.get('typeset', 17)
        self.font_t = fonts.get('typeset', 24)

    def base(self, lighten=0.0):
        rgb = cv2.resize(self.w.inp.rgb, (PREVIEW_PX, PREVIEW_PX), interpolation=cv2.INTER_AREA).astype(np.float32)
        if lighten:
            g = rgb.mean(2, keepdims=True)
            rgb = (rgb * 0.5 + g * 0.5) * (1 - lighten) + 255 * lighten
        return np.clip(rgb + 0.5, 0, 255).astype(np.uint8)

    def small(self, mask):
        return cv2.resize(mask.astype(np.uint8), (PREVIEW_PX, PREVIEW_PX), interpolation=cv2.INTER_NEAREST) > 0

    def P(self, pts):
        pts = np.atleast_2d(np.asarray(pts, float))
        return [(float((p[0] + 0.5) * self.k), float((p[1] + 0.5) * self.k)) for p in pts]

    def page(self, arr, band=0):
        img = Image.new('RGB', (PREVIEW_PX, PREVIEW_PX + band), (255, 255, 255))
        img.paste(Image.fromarray(arr), (0, 0))
        return img, ImageDraw.Draw(img, 'RGBA')

    def text(self, d, xy, s, fill=(0, 0, 0), font=None, halo=True):
        font = font or self.font
        if halo:
            d.text(xy, s, font=font, fill=fill, stroke_width=2, stroke_fill=(255, 255, 255))
        else:
            d.text(xy, s, font=font, fill=fill)


def _legend(v, d, y0, entries, title):
    v.text(d, (12, y0 + 6), title, font=v.font_t, halo=False)
    x, y = 12, y0 + 42
    for col, label in entries:
        if x > PREVIEW_PX - 330:
            x, y = 12, y + 26
        d.rectangle([x, y, x + 22, y + 18], fill=tuple(col) + (255,), outline=(0, 0, 0, 255))
        d.text((x + 28, y), label, font=v.font, fill=(0, 0, 0))
        x += 330


def surfaces_png(world, v, path):
    s = world.surf
    arr = v.base().astype(np.float32)
    role = cv2.resize(s.role, (PREVIEW_PX, PREVIEW_PX), interpolation=cv2.INTER_NEAREST)
    lut = np.zeros((len(RL.ROLES), 3), np.float32)
    for r, c in ROLE_COLOURS.items():
        lut[R_CODE[r]] = c
    col = lut[role]
    lawn = v.small(s.lawn)
    paved = v.small(s.paved)
    col[lawn] = ROLE_COLOURS[RL.LAWN]
    col[paved & ~lawn] = ROLE_COLOURS[RL.OPEN_GROUND]
    arr = arr * 0.45 + col * 0.55
    yard = v.small(s.yard)
    yy, xx = np.mgrid[0:PREVIEW_PX, 0:PREVIEW_PX]
    hatch = ((xx + yy) % 14) < 3
    arr[yard & hatch] = (150, 30, 150)
    img, d = v.page(np.clip(arr, 0, 255).astype(np.uint8), band=150)
    for mask, colr, w in ((s.walkable, (0, 90, 0, 255), 2), (s.plaza, (230, 0, 160, 255), 2)):
        m = v.small(mask).astype(np.uint8)
        cs, _ = cv2.findContours(m, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        for c in cs:
            if len(c) >= 3:
                pts = [tuple(map(float, p[0])) for p in c]
                d.line(pts + [pts[0]], fill=colr, width=w)
    areas = world.surf.record['areas_m2']
    # only the roles that the raster shows (a role of the class table with no pixel is not in the legend)
    present = set(int(x) for x in np.unique(s.role))
    used = [r for r in RL.ROLES if R_CODE[r] in present]
    entries = [(ROLE_COLOURS[r], '%s' % r) for r in used if r in ROLE_COLOURS]
    if s.yard.any():
        entries.append(((150, 30, 150), '%s (closed, hatched) %.0f m2' % (WD.YARD, areas[WD.YARD])))
    entries += [((0, 90, 0), 'walkable outline %.0f m2' % areas['walkable']),
                ((230, 0, 160), 'plaza outline %.0f m2' % areas['plaza'])]
    _legend(v, d, PREVIEW_PX, entries, 'surfaces: class roles (G.1) and the walkable surface (B.1)')
    save_png(img, path)


def network_png(world, v, path):
    img, d = v.page(v.base(lighten=0.45), band=110)
    R = world.rstar
    for e in sorted(R.edges):
        d.line(v.P(R.edges[e]['pts']), fill=(30, 80, 230, 255), width=5)
    for fg in getattr(world, 'fragment_graphs', []):
        for e in sorted(fg.edges):
            d.line(v.P(fg.edges[e]['pts']), fill=(120, 120, 120, 255), width=4)
    G = world.G
    kc = {'walkway': (220, 20, 20, 255), 'crossing': (255, 140, 0, 255), 'open_area': (230, 60, 160, 255)}
    for e in sorted(G.edges):
        dd = G.edges[e]
        d.line(v.P(dd['pts']), fill=kc.get(dd['kind'], (220, 20, 20, 255)), width=4)
    for n in sorted(G.nodes):
        p = v.P(G.nodes[n]['p'])[0]
        kind = G.nodes[n]['kind']
        r = 6 if kind in ('junction', 'boundary_exit', 'place_front') else 4
        fill = {'boundary_exit': (0, 0, 0, 255), 'place_front': (0, 160, 0, 255)}.get(kind, (255, 255, 255, 255))
        d.ellipse([p[0] - r, p[1] - r, p[0] + r, p[1] + r], fill=fill, outline=(150, 0, 0, 255), width=2)
        v.text(d, (p[0] + 6, p[1] - 8), world.nid[n], fill=(120, 0, 0))
    for r_ in world.roads:
        p = v.P(r_['frame_point_px'])[0]
        v.text(d, (min(p[0] + 4, PREVIEW_PX - 80), min(p[1] + 4, PREVIEW_PX - 22)), r_['id'], fill=(30, 60, 200),
               font=v.font_b)
    L = sum(G.length(e, world.mpp) for e in G.edges)
    entries = [((220, 20, 20), 'G* walkway'), ((255, 140, 0), 'G* crossing'), ((230, 60, 160), 'G* open_area'),
               ((120, 120, 120), 'fragments (context, never drawn as ways)'), ((30, 80, 230), 'R* (road skeleton)'),
               ((0, 0, 0), 'boundary_exit node'), ((0, 160, 0), 'place_front node')]
    _legend(v, d, PREVIEW_PX, entries, 'network: G* %d nodes, %d edges, %.0f m; %d fragments; R* %d edges'
            % (len(G.nodes), len(G.edges), L, len(getattr(world, 'fragment_graphs', [])), len(R.edges)))
    save_png(img, path)


def _short_reason(r):
    r = r or ''
    for key, short in (('look-alike', 'context look-alike'), ('not eligible', 'not eligible'),
                       ('never a candidate', 'never a candidate'), ('not nameable', 'not nameable'),
                       ('max_landmarks', 'beyond max_landmarks')):
        if key in r:
            return short
    return r[:28]


def candidates_png(world, v, path):
    img, d = v.page(v.base(lighten=0.35), band=110)
    C = world.C
    lam = {en['id']: en for en in world.Lambda}
    rank = {en['id']: i + 1 for i, en in enumerate(world.ranking)}
    member_of = {}
    for en in world.entries:
        for m in en['members']:
            member_of[C.items[m]['id']] = en
    excluded = {}
    for x in world.excluded:
        excluded.setdefault(x['id'], x['reason'])
    for i, it in enumerate(C.items):
        en = member_of.get(it['id'])
        key = en['id'] if en else it['id']
        col = KIND_COLOURS.get(it['kind'], (230, 90, 0))
        for poly in polys_of(it['footprint_px']):
            pts = v.P(np.array(poly.exterior.coords))
            if key in lam:
                d.polygon(pts, fill=col + (70,), outline=col + (255,), width=3)
            else:
                d.polygon(pts, fill=None, outline=col + (200,), width=2)
                # hatched: excluded or context
                bx = Polygon(pts).bounds
                ph = Polygon(pts)
                for t in np.arange(bx[0] - (bx[3] - bx[1]), bx[2], 9):
                    seg = ph.intersection(Polygon([(t, bx[3]), (t + 2, bx[3]), (t + 2 + (bx[3] - bx[1]), bx[1]),
                                                   (t + (bx[3] - bx[1]), bx[1])]))
                    for g in polys_of(seg):
                        d.polygon([tuple(q) for q in np.array(g.exterior.coords)], fill=col + (140,))
    done = set()
    for en in world.entries:
        c = v.P(en['centroid_px'])[0]
        if en['id'] in done:
            continue
        done.add(en['id'])
        if en['id'] in lam:
            txt = '#%d %s s=%.2f' % (lam[en['id']]['rank'], lam[en['id']]['labels']['L1'], en['s'])
            v.text(d, (c[0] - 40, c[1] - 9), txt, fill=(0, 0, 0), font=v.font_b)
        else:
            r = excluded.get(en['id'])
            sc = (' s=%.2f r%d' % (en['s'], rank[en['id']])) if en.get('s') is not None and en['id'] in rank else ''
            v.text(d, (c[0] - 30, c[1] - 8), '%s: %s%s' % (en['kind'], _short_reason(r), sc), fill=(90, 0, 0))
    for it in C.items:
        if it.get('context'):
            c = v.P(it['centroid_px'])[0]
            v.text(d, (c[0] - 10, c[1] - 8), 'ctx', fill=(90, 0, 0))
    entries = [(c, k) for k, c in KIND_COLOURS.items()] + [((230, 90, 0), 'point kinds (G.2)')]
    _legend(v, d, PREVIEW_PX, entries, 'candidates: filled = Lambda (#rank, L1 name, s); hatched = excluded (reason)')
    save_png(img, path)


def hub_png(world, v, path):
    img, d = v.page(v.base(lighten=0.3), band=150)
    hub = world.hub
    for t in world.hub_tested:
        if 'centre_px' not in t:
            continue
        c = v.P(t['centre_px'])[0]
        ok = t.get('passes')
        col = (0, 170, 0, 255) if ok else (220, 0, 0, 255)
        if t.get('outline_px') is not None:
            d.line(v.P(t['outline_px']), fill=col, width=3)
        tests = t.get('tests', {})
        lab = '%.0f m2 circ %.2f asp %.2f arms %s %s' % (t['area_m2'], t.get('circularity', 0), t.get('aspect', 0),
                                                         t.get('arms'), ' '.join(k[:4] + ('+' if v_ else '-')
                                                                                 for k, v_ in tests.items()))
        if t['area_m2'] >= 50:
            v.text(d, (c[0] + 8, c[1] + 8), lab, fill=(0, 100, 0) if ok else (160, 0, 0))
    if hub.get('centre_px') is not None:
        c = v.P(hub['centre_px'])[0]
        if hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND):
            rr = (hub['R_m'] + um(world.P, 'ring_band_u')) / world.mpp * v.k
            d.ellipse([c[0] - rr, c[1] - rr, c[0] + rr, c[1] + rr], outline=(0, 90, 220, 255), width=3)
            r0 = hub['R_m'] / world.mpp * v.k
            d.ellipse([c[0] - r0, c[1] - r0, c[0] + r0, c[1] + r0], outline=(0, 0, 0, 255), width=2)
            for run in hub.get('arm_runs', []):
                for a_deg in (run['deg_from'], run['deg_to']):
                    a = math.radians(a_deg)
                    q = (c[0] + rr * math.cos(a), c[1] - rr * math.sin(a))
                    d.line([c, q], fill=(0, 90, 220, 120), width=1)
                a = math.radians(run['mid_deg'])
                q = (c[0] + rr * math.cos(a), c[1] - rr * math.sin(a))
                d.ellipse([q[0] - 7, q[1] - 7, q[0] + 7, q[1] + 7], fill=(0, 90, 220, 255))
        elif hub['kind'] == WD.HUB_SQUARE:
            d.line(v.P(hub['outline_px']), fill=(0, 90, 220, 255), width=4)
        G = world.G
        for e in sorted(G.edges):
            d.line(v.P(G.edges[e]['pts']), fill=(220, 20, 20, 160), width=2)
        rn = set(hub.get('ring_nodes', []))
        at = set(hub.get('arm_terminals', []))
        bs = set(hub.get('branch_set_L4', []))
        for n in sorted(rn | at | bs):
            p = v.P(G.nodes[n]['p'])[0]
            fill = (255, 200, 0, 255) if n in at else (255, 255, 255, 255)
            d.ellipse([p[0] - 6, p[1] - 6, p[0] + 6, p[1] + 6], fill=fill,
                      outline=(0, 0, 0, 255) if n not in bs else (0, 160, 0, 255), width=3)
            v.text(d, (p[0] + 7, p[1] - 8), world.nid[n], fill=(0, 0, 0))
    title = 'hub: %s (%s); central %s, walk share %s' % (
        hub.get('name'), hub['kind'], hub.get('central'),
        ('%.2f' % hub['walk_share']) if isinstance(hub.get('walk_share'), (int, float)) and
        math.isfinite(hub['walk_share']) else hub.get('walk_share'))
    entries = [((0, 170, 0), 'island passing every test'), ((220, 0, 0), 'island failing a test'),
               ((0, 90, 220), 'ring band R + ring_band_u; arm runs (dots)'), ((255, 200, 0), 'arm terminal'),
               ((0, 160, 0), 'L4 branch set (green rim)')]
    _legend(v, d, PREVIEW_PX, entries, title)
    save_png(img, path)


def world_md(world, spec):
    w = world
    hub = w.hub
    L = ['# World model of %s\n' % w.area,
         'Derived by the engine from inputs/%s/ (PROMPT.md Appendix B, order G.4). Previews: surfaces.png, '
         'network.png, candidates.png, hub.png.\n' % w.area]
    sc = w.surf.scale
    L.append('## Scale (1.5)\n')
    L.append('Way width w = %.3f m (evidence: %s, %d ways measured); unit u = %g m (k = %d); raw walkable surface '
             '%.0f m2, sidewalk role %.0f m2. Rule: %s.' % (
                 sc['way_width_m'], sc['evidence'], sc['ways_measured'], sc['unit_m'], sc['k'], sc['raw_walkable_m2'],
                 sc['sidewalk_m2'], sc['rule']))
    if sc.get('tried'):
        L.append('Evidence not used: %s.' % '; '.join(sc['tried']))
    if sc.get('openings_painted_meta') is not None:
        L.append('Openings painted by the capture (meta openings_painted): %d.' % sc['openings_painted_meta'])
    if sc.get('opening_pieces'):
        L.append('\n| opening piece at (px) | width m (along the barrier) | depth m | px |')
        L.append('|---|---|---|---|')
        for c in sc['opening_pieces']:
            L.append('| %s | %.3f | %.3f | %d |' % (c['centre_uv'], c['width_m'], c['depth_m'], c['px']))
    sk = sc.get('skeleton')
    if sk:
        L.append('\nSkeleton (%s): %.0f m long, %d branches; width deciles (m) %s; %.0f m2 measured, %.0f m2 of strips '
                 'narrower than walker_width_m removed.' % (sk['evidence'], sk['skeleton_length_m'],
                                                            sc['ways_measured'], sk['width_deciles_m'],
                                                            sk['measured_m2'], sk['narrow_removed_m2']))
    L.append('\n## Class roles used (G.1)\n')
    L.append('| id | names | role | rule |')
    L.append('|---|---|---|---|')
    used = set(int(x) for x in np.unique(w.inp.tags)) | {int(o['type_id']) for o in w.inp.objects}
    for cid, v in sorted(w.surf.class_roles.items()):
        if cid in used:
            kw = v.get('kind_word')
            L.append('| %d | %s | %s | %s |' % (cid, ', '.join(v['names']), v['role'], v['rule'] + (
                ('; objects are candidates of kind "%s"' % kw if not WD.never_candidate(kw.split()) else
                 '; class word "%s" is a never-candidate word (G.2)' % kw) if kw else '')))
    if getattr(w.C, 'class_kind_candidates', None):
        L.append('\nObjects taken as candidates by their class word (G.1 no-match row, B.2): %s.' % ', '.join(
            '%s %d' % kv for kv in sorted(w.C.class_kind_candidates.items())))
    L.append('\n## Surfaces (m2)\n')
    L.append(', '.join('%s %.0f' % (k, v) for k, v in w.surf.record['areas_m2'].items()))
    gr = w.surf.record['grass_rule']
    hb = gr.get('hue_band_used', gr['hue'])
    L.append('\nGrass rule: saturation > %s, hue %s-%s (of 180; %s), smoothed over %s m, sampled >= %s m from '
             'occluders.' % (gr['sat_min'], hb[0], hb[1], (gr.get('band') or {}).get('from', 'G.1 numbers'),
                             gr['smooth_m'], gr['sample_clear_m']))
    for y in w.surf.yards:
        L.append('Yard at px %s: sealed by %g m, %.0f m2, %.1f m clear of roads and sidewalks%s.' % (
            [round(x) for x in y['point_px']], y['seal_radius_m'], y['area_m2'], y['clear_of_public_m'],
            '' if y['sealed'] else ' (NOT sealed: no radius reached the clearance)'))
    if w.C.footprint_sources:
        L.append('Building footprints from the raster outline (box over %g x the building pixels in it): %s.' % (
            w.P['box_raster_ratio_max'], '; '.join('%s box %.0f m2, raster %.0f m2, outline %.0f m2' % (
                f['id'], f['box_m2'], f['raster_m2'], f['outline_m2']) for f in w.C.footprint_sources)))
    if w.C.merged:
        L.append('Co-located objects merged: %s.' % '; '.join(
            '%s (%s): %s' % (m['id'], m['kind'], ', '.join(m['objects'])) for m in w.C.merged))
    if getattr(w.C, 'nested', None):
        by = {}
        for x in w.C.nested:
            by.setdefault((x['part_of'], x['part_of_kind']), []).append(x)
        L.append('Nesting (B.2, part of a larger candidate: %d objects): %s.' % (len(w.C.nested), '; '.join(
            '%s %s holds %s' % (k, pk, ', '.join('%s %s' % (x['kind'], x['id']) for x in xs))
            for (k, pk), xs in sorted(by.items()))))
    pr = w.paint_record
    L.append('Crossings: %d zebras (%s stripes), %d from crossings.json, %d inferred at the R* junction approaches '
             'and %d more replaced by a given crossing (painted) (B.1, 1.6.1; road paint %s, informational); '
             'painted bay fields %d.' % (
                 len([z for z in w.zebras if z.get('source') == 'zebra']), pr['zebras'].get('stripes'),
                 len([z for z in w.zebras if z.get('source') == 'crossings.json']), len(w.inferred),
                 len(getattr(w, 'painted', [])), w.inp.road_paint, len(w.bay_fields)))
    G = w.G
    Lg = sum(G.length(e, w.mpp) for e in G.edges)
    kinds = {}
    for e in G.edges.values():
        kinds[e['kind']] = kinds.get(e['kind'], 0) + 1
    L.append('\n## G* and R*\n')
    L.append('G*: %d nodes, %d edges (%s), %.0f m walked. R*: %d nodes, %d edges.' % (
        len(G.nodes), len(G.edges), ', '.join('%s %d' % kv for kv in sorted(kinds.items())), Lg, len(w.rstar.nodes),
        len(w.rstar.edges)))
    if w.final_fragments:
        L.append('\nFragments (context only, never drawn as ways, never scored):\n')
        L.append('| fragment | nodes | length m | way exits | candidate fronts in it |')
        L.append('|---|---|---|---|---|')
        for k, f in enumerate(w.final_fragments):
            L.append('| %d | %d | %.0f | %d | %s |' % (k + 1, f['nodes'], f['length_m'], f['exits'],
                                                       ', '.join(f['fronts']) or '-'))
    else:
        L.append('\nNo fragments: G* is the whole network.')
    L.append('\n## Hub (B.6, B.7)\n')
    for t in w.hub_tested:
        if 'tests' in t:
            L.append('- island %.0f m2 at px %s: circularity %.3f, aspect %.2f, rim %.2f, arms %d: %s -> %s' % (
                t['area_m2'], [round(x) for x in t['centre_px']], t['circularity'], t['aspect'], t['rim_carriageway'],
                t['arms'], ', '.join('%s %s' % (k, 'pass' if v else 'FAIL') for k, v in t['tests'].items()),
                'PASSES' if t['passes'] else 'fails'))
        else:
            L.append('- %s: %s' % (t.get('test'), {k: v for k, v in t.items() if k != 'test'}))
    L.append('\nVerdict: kind **%s**, name %s (%s); ring nodes %s; arm terminals %s; L4 branch set %s; central: %s '
             '(walk share %s: %s walks through the hub, %s through the most-walked junction outside it); place in the '
             'prominence order: %s.' % (
                 hub['kind'], hub.get('name'), hub.get('name_source'),
                 [w.nid[n] for n in hub.get('ring_nodes', []) if n in w.nid],
                 [w.nid[n] for n in hub.get('arm_terminals', []) if n in w.nid],
                 [w.nid[n] for n in hub.get('branch_set_L4', []) if n in w.nid], hub.get('central'),
                 ('%.2f' % hub['walk_share']) if isinstance(hub.get('walk_share'), float) and
                 math.isfinite(hub['walk_share']) else hub.get('walk_share'), hub.get('walks_through_band'),
                 hub.get('walks_through_top_junction'), hub.get('place_in_order')))
    L.append('\n## Exits and roads (B.5)\n')
    L.append('| road | side | width m | divided | way exits | L4 arrow |')
    L.append('|---|---|---|---|---|---|')
    for r in w.roads:
        L.append('| %s | %s | %.1f | %s | %s | %s |' % (
            r['id'], r['side'], r['width_m'], r.get('divided'), ', '.join(w.nid[n] for n in r['way_exits']) or
            '(none: arrow at the road end)', w.nid.get(w.exit_choice_L4.get(r['id'])) or 'road end'))
    foot = [ex for ex in w.exits if ex['kind'] == WD.EXIT_FOOTPATH]
    L.append('\nWay exits: %d (%s); footpaths: %s.' % (
        len(w.exits), ', '.join('%s %s->%s%s' % (w.nid[ex['node']], ex['side'], ex['road'] or 'footpath',
                                                 (' "%s"' % ex['name']) if ex.get('name') else '') for ex in w.exits),
        ', '.join(w.nid[ex['node']] for ex in foot) or 'none'))
    for oe in getattr(w, 'opening_exits', []) or []:
        L.append('Exit through opening %d (B.5): side %s, outer edge at px %s, %d face(s) (%d continuing, %d ending), '
                 'joined to G* by a walk of %.2f m.' % (oe['piece'], oe['side'], [round(x) for x in oe['outer_px']],
                                                       oe['faces'], oe['continuing'], oe['ending'],
                                                       oe['walk_to_network_m']))
    L.append('\n## Ranking (B.2) and Lambda\n')
    L.append('| rank | id | kind | name (L1) | area m2 | height m | n(area) | n(height) | distinct | public | s | '
             'Lambda |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|')
    lam = {en['id']: en for en in w.Lambda}
    for k, en in enumerate(w.ranking):
        L.append('| %d | %s | %s | %s | %.0f | %.1f | %.3f | %.3f | %.1f | %.0f | %.3f | %s |' % (
            k + 1, en['id'], en['kind'], (lam[en['id']]['labels']['L1'] if en['id'] in lam else en['name']),
            en['area_m2'], en['height_m'], en['n_area'], en['n_height'], en['distinctness'], en['public_use'], en['s'],
            ('#%d%s' % (lam[en['id']]['rank'], ' top K' if lam[en['id']]['top_k'] else ''))
            if en['id'] in lam else '-'))
    L.append('\nProminence order: %s. Area name: %s (%s).' % (
        ', '.join(('hub (%s)' % hub.get('name')) if x == 'hub' else lam[x]['labels']['L1'] for x in w.prominence),
        w.area_name['text'], w.area_name['source']))
    L.append('\n## Excluded candidates\n')
    for x in w.excluded:
        L.append('- %s (%s): %s' % (x['id'], x['kind'], x['reason']))
    L.append('\n## Adapter\n')
    ar = w.adapter_record
    if ar.get('file'):
        L.append('Adapter %s (sha256 %s) defines %s.' % (ar['file'], ar['sha256'], ', '.join(ar['names'])))
        for p in ar.get('params', []):
            L.append('- parameter %s%s = %s (%s)' % (p['param'], (' ' + p['level']) if p.get('level') else '',
                                                    p['value'], p['source']))
        if ar.get('literal_sweep'):
            L.append('- literal sweep: %s' % ar['literal_sweep'])
        for e in ar.get('log', []):
            L.append('- [%s] %s' % (e['hook'], e['reason']))
    else:
        L.append('No adapter (work/%s/adapter.py absent): the engine defaults throughout.' % w.area)
    for s_ in ar.get('switches', []):
        L.append('- approval switch %s = %s' % (s_['param'], s_['value']))
    L.append('\n## Warnings\n')
    L.extend(['- %s' % m for m in w.warnings] or ['None.'])
    return '\n'.join(L) + '\n'


def write_previews(world, spec, paths, fonts):
    out = os.path.join(paths['review'], 'world')
    os.makedirs(out, exist_ok=True)
    v = _View(world, fonts)
    surfaces_png(world, v, os.path.join(out, 'surfaces.png'))
    network_png(world, v, os.path.join(out, 'network.png'))
    candidates_png(world, v, os.path.join(out, 'candidates.png'))
    hub_png(world, v, os.path.join(out, 'hub.png'))
    write_text(os.path.join(out, 'world.md'), world_md(world, spec))
