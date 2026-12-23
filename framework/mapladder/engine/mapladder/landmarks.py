"""Landmark candidates (B.2): objects and ground areas, co-located objects merged, look-alike groups.

Coordinates are capture pixels (u right, v down, pixel centres at integers), as everywhere in the world model; the
spec and the truth convert to navigation metres.
"""
import collections
import math

import cv2
import numpy as np
from shapely.affinity import translate as affinity_translate
from shapely.geometry import Point, Polygon, box as sbox
from shapely.ops import unary_union

from . import roles as RL
from . import words as WD
from .surface import label8, edt
from .util import box_corners
from .params import um


def colour_family(rgb):
    lab = cv2.cvtColor(np.array([[rgb]], np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0, 0]
    best = None
    for name, c in WD.COLOUR_FAMILIES:
        l2 = cv2.cvtColor(np.array([[c]], np.float32) / 255.0, cv2.COLOR_RGB2Lab)[0, 0]
        d = float(np.sum((lab - l2) ** 2))
        if best is None or d < best[0]:
            best = (d, name)
    return best[1]


def polys_of(geom):
    """The polygons of a (multi)polygon or geometry collection."""
    if geom is None or geom.is_empty:
        return []
    if geom.geom_type == 'Polygon':
        return [geom]
    return [g for g in getattr(geom, 'geoms', []) if g.geom_type == 'Polygon' and not g.is_empty]


def largest_polygon(geom):
    ps = polys_of(geom)
    return max(ps, key=lambda p: p.area) if ps else None


def mask_contour_poly(mask, simplify_px):
    """The largest outline of a mask as one polygon (capture px)."""
    m8 = np.pad(mask.astype(np.uint8), 1)
    cs, _ = cv2.findContours(m8, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    polys = []
    for c in cs:
        c = c[:, 0, :].astype(float) - 1.0
        if len(c) < 3:
            continue
        p = largest_polygon(Polygon(c).buffer(0))
        if p is not None and p.area > 0:
            s = largest_polygon(p.simplify(simplify_px))
            if s is not None:
                polys.append(s)
    if not polys:
        return None
    return max(polys, key=lambda p: p.area)


def poly_mask(poly, shape):
    m = np.zeros(shape, np.uint8)
    for gg in polys_of(poly):
        pts = np.round(np.array(gg.exterior.coords) * 4).astype(np.int32)
        cv2.fillPoly(m, [pts], 1, cv2.LINE_8, shift=2)
    return m.astype(bool)


def shape_class(poly, long_aspect):
    r = poly.minimum_rotated_rectangle
    if r.geom_type != 'Polygon':
        return WD.SHAPE_COMPACT, 1.0
    c = np.array(r.exterior.coords)[:4]
    a = math.hypot(*(c[1] - c[0]))
    b = math.hypot(*(c[2] - c[1]))
    asp = max(a, b) / max(1e-9, min(a, b))
    return (WD.SHAPE_LONG if asp >= long_aspect else WD.SHAPE_COMPACT), asp


def sign_text(inp, P, polys):
    """G.2: the text of the readable sign of signs.json nearest to the footprints (within sign_radius_u), or None."""
    signs = (inp.signs or {}).get('signs') or []
    best = None
    for sg in signs:
        if 'xy' not in sg or not sg.get('text'):
            continue
        uv = inp.nav_to_pix(np.array([sg['xy']], float))[0]
        for fp in polys:
            d = fp.distance(Point(*uv)) * inp.mpp
            if d <= um(P, 'sign_radius_u') and (best is None or d < best[0]):
                best = (d, sg['text'])
    return best[1] if best else None


def largest_extent_m(poly, mpp):
    r = poly.minimum_rotated_rectangle
    if r.geom_type != 'Polygon':
        return 0.0
    c = np.array(r.exterior.coords)[:4]
    return max(math.hypot(*(c[1] - c[0])), math.hypot(*(c[2] - c[1]))) * mpp


class Candidates:
    def __init__(self, inp, surf, P, bay_fields, log=None):
        self.inp, self.surf, self.P = inp, surf, P
        self.mpp = inp.mpp
        self.bay_fields = bay_fields
        self.items = []
        self.excluded = []
        self.merged = []
        self.nested = []
        self.footprint_sources = []
        self.log = log or (lambda m: None)

    # ---------------------------------------------------------------------------------------------
    def asset_word_table(self):
        names = [o['name'] for o in self.inp.objects]
        raw = [WD.asset_words_raw(n) for n in names]
        cnt = collections.Counter(w for ws in raw for w in set(ws))
        common = {w for w, c in cnt.items() if c >= WD.TOOL_WORD_SHARE * len(names)}
        self.common_words = sorted(common)
        return {str(o['id']): [w for w in ws if w not in common] for o, ws in zip(self.inp.objects, raw)}

    def obj_footprint_px(self, o):
        cx, cy, cz = o['bbox_centre']
        ex, ey, ez = o['bbox_extent']
        corners = box_corners(cx, cy, ex, ey, o['bbox_rotation'][1])
        return Polygon(self.inp.cap_to_pix(np.array(corners, float)))

    def _building_outline(self, fp):
        """A building object's footprint: its box, or the raster outline when the box is more than
        box_raster_ratio_max times the building-role pixels inside it (the box then covers ground beside the building,
        an object box not aligned with the building or around an L shape). The outline is the largest 8-connected
        piece of those pixels, simplified like a ground area's (engine rule, recorded)."""
        N, a = self.inp.N, self.mpp * self.mpp
        x0, y0, x1, y1 = fp.bounds
        x0, y0 = max(0, int(math.floor(x0)) - 2), max(0, int(math.floor(y0)) - 2)
        x1, y1 = min(N, int(math.ceil(x1)) + 3), min(N, int(math.ceil(y1)) + 3)
        if x1 <= x0 or y1 <= y0:
            return fp, None
        crop = poly_mask(affinity_translate(fp, -x0, -y0), (y1 - y0, x1 - x0))
        nb = int(crop.sum())
        if nb == 0:
            return fp, None
        b = crop & self.surf.building[y0:y1, x0:x1]
        nr = int(b.sum())
        ratio = nb / max(nr, 1)
        if nr == 0 or ratio <= self.P['box_raster_ratio_max']:
            return fp, None
        lab, n = label8(b)
        big = 1 + int(np.argmax(np.bincount(lab[b])[1:]))
        poly = mask_contour_poly(lab == big, um(self.P, 'area_simplify_u') / self.mpp)
        if poly is None or poly.area <= 0:
            return fp, None
        poly = affinity_translate(poly, x0, y0)
        return poly, {'source': 'raster outline', 'box_m2': round(nb * a, 1), 'raster_m2': round(nr * a, 1),
                      'ratio': round(ratio, 3), 'outline_m2': round(float(poly.area * a), 1), 'pieces': int(n),
                      'rule': 'box over box_raster_ratio_max (%g) times the building pixels inside it'
                              % self.P['box_raster_ratio_max']}

    def build(self):
        inp, s, P, mpp = self.inp, self.surf, self.P, self.mpp
        N = inp.N
        frame = sbox(-0.5, -0.5, N - 0.5, N - 0.5)
        words = self.asset_word_table()
        self.words = words
        objs = []
        kind_of_class = {cid: v.get('kind_word') for cid, v in s.class_roles.items()}
        self.class_kind_candidates = {}
        for o in inp.objects:
            oid = str(o['id'])
            ws = words[oid]
            entry = inp.class_table.get(int(o['type_id']), '')
            role = s.role_of_id.get(int(o['type_id']), RL.OCCLUDER)
            kind = WD.kind_of_words(ws)
            if role != RL.BUILDING and kind is None:
                # G.1 "every other name (no match)", B.2: an object of a class that no row of G.1 lists is a candidate
                # of the kind its class word names, unless that word is a never-candidate word of G.2 (a car, a light,
                # a cabinet: never a candidate, as before)
                ck = kind_of_class.get(int(o['type_id']))
                if not ck or WD.never_candidate(ck.split()):
                    continue
                kind = ck
                self.class_kind_candidates[ck] = self.class_kind_candidates.get(ck, 0) + 1
            fp = self.obj_footprint_px(o)
            if not fp.is_valid:
                fp = fp.buffer(0)
            share = fp.intersection(frame).area / max(fp.area, 1e-9)
            if share < P['inside_share']:
                continue
            kind = kind or WD.BUILDING
            rec = {'id': oid, 'name_asset': o['name'], 'words': ws, 'kind': kind}
            if role == RL.VEGETATION:
                self.excluded.append(dict(rec, reason='class role %s: never a candidate (B.2)' % role))
                continue
            if RL.is_traffic_equipment(entry):
                self.excluded.append(dict(rec, reason='class is traffic equipment: never a candidate (G.2)'))
                continue
            nw = WD.never_candidate(ws)
            if nw:
                self.excluded.append(dict(rec, reason='asset word %r: never a candidate (G.2)' % nw))
                continue
            cx, cy, cz = o['bbox_centre']
            ex, ey, ez = o['bbox_extent']
            top = float(cz + ez)
            ground = inp.ground_at_capture(cx, cy)
            fp, fsrc = self._building_outline(fp) if role == RL.BUILDING else (fp, None)
            if fsrc is not None:
                self.footprint_sources.append(dict(fsrc, id=oid, name_asset=o['name']))
                self.log('building %s: footprint from the raster outline, %.0f m2 (box %.0f m2 is %.2f x the %.0f m2 '
                         'of building pixels inside it)' % (oid, fsrc['outline_m2'], fsrc['box_m2'], fsrc['ratio'],
                                                           fsrc['raster_m2']))
            objs.append(dict(rec, role=role, fp=fp, top=top, height=max(0.0, top - ground), share=share,
                             display_name=o.get('display_name'), side_colour=o.get('side_colour'),
                             class_names=RL.entry_names(entry), bottom=float(cz - ez),
                             volume=float(8.0 * abs(ex) * abs(ey) * abs(ez))))
        objs = self._nesting(objs)
        # co-located objects of one kind (overlap >= colocated_overlap of the smaller footprint) are one structure:
        # its footprint the union, its height and shape class from the member with the highest top (engine rule)
        n = len(objs)
        parent = list(range(n))

        def find(i):
            while parent[i] != i:
                parent[i] = parent[parent[i]]
                i = parent[i]
            return i
        for i in range(n):
            for j in range(i + 1, n):
                a, b = objs[i], objs[j]
                if a['kind'] != b['kind'] or not a['fp'].intersects(b['fp']):
                    continue
                if a['fp'].intersection(b['fp']).area >= P['colocated_overlap'] * min(a['fp'].area, b['fp'].area):
                    ri, rj = find(i), find(j)
                    if ri != rj:
                        parent[max(ri, rj)] = min(ri, rj)
        groups = collections.defaultdict(list)
        for i in range(n):
            groups[find(i)].append(i)
        for k in sorted(groups):
            ms = [objs[i] for i in groups[k]]
            rep = max(ms, key=lambda m: (m['top'], m['fp'].area, m['id']))
            fp = unary_union([m['fp'] for m in ms])
            if len(ms) > 1:
                self.merged.append({'id': rep['id'], 'kind': rep['kind'], 'objects': sorted(m['id'] for m in ms),
                                    'names': [m['name_asset'] for m in ms]})
                self.log('co-located objects %s (%s) form one structure, represented by %s (highest top)'
                         % (sorted(m['id'] for m in ms), rep['kind'], rep['id']))
            sc, asp = shape_class(rep['fp'], P['long_aspect'])
            item = {'id': rep['id'], 'name_asset': rep['name_asset'], 'words': rep['words'], 'kind': rep['kind'],
                    'source': 'object', 'objects': sorted(m['id'] for m in ms), 'footprint_px': fp,
                    'area_m2': float(fp.area * mpp * mpp), 'height_m': max(m['height'] for m in ms), 'shape': sc,
                    'aspect': asp, 'centroid_px': np.array(fp.centroid.coords[0]), 'inside_share': rep['share'],
                    'display_name': next((m['display_name'] for m in ms if m.get('display_name')), None),
                    'side_colour': rep.get('side_colour'), 'role': rep['role']}
            item['extent_m'] = largest_extent_m(rep['fp'], mpp)
            item['tall_thin'] = bool(item['kind'] in WD.TALL_THIN_KINDS and
                                     item['height_m'] >= WD.TALL_THIN_RATIO * max(item['extent_m'], 1e-9))
            m = poly_mask(fp, (N, N))
            med = np.median(inp.rgb[m], axis=0) if m.any() else np.array([128, 128, 128])
            item['roof_rgb'] = [float(x) for x in med]
            item['roof_family'] = colour_family(med)
            item['glass'] = any(WD.says_glass(mm['words']) or
                                any(WD.says_glass(WD.asset_words_raw(cn)) for cn in mm['class_names']) for mm in ms)
            if item['side_colour'] is not None:
                item['side_family'] = colour_family(np.array(item['side_colour'], float))
            self.items.append(item)
        # ground areas (B.2)
        C = P
        simp = um(P, 'area_simplify_u') / mpp
        lab, nl = label8(s.lawn)
        for i in range(1, nl + 1):
            m = lab == i
            a = float(m.sum() * mpp * mpp)
            if a < um(C, 'lawn_min_u2'):
                continue
            self._ground('lawn_%d' % i, WD.LAWN, m, a, simp)
        plab = getattr(s, 'plaza_lab', None)
        if plab is None:
            plab, _ = label8(s.plaza)
            s.plaza_lab = plab
        for i in range(1, int(plab.max()) + 1):
            m = plab == i
            a = float(m.sum() * mpp * mpp)
            if a < um(C, 'square_min_u2'):
                continue
            # the inscribed circle; the frame counts as a boundary
            mm = np.pad(m, 1)
            wide = 2 * edt(mm).max() * mpp
            if wide < um(C, 'square_min_width_u'):
                continue
            it = self._ground('square_%d' % i, WD.SQUARE, m, a, simp)
            if it is not None:
                it['inscribed_m'] = wide
                it['plaza_label'] = i
        for k, f in enumerate(self.bay_fields):
            poly = f['poly_px']
            sc, asp = shape_class(poly, P['long_aspect'])
            self.items.append({'id': 'carpark_%d' % (k + 1), 'kind': WD.CAR_PARK, 'source': 'bays', 'objects': [],
                               'footprint_px': poly, 'area_m2': float(poly.area * mpp * mpp), 'height_m': 0.0,
                               'bays': f['bays'], 'shape': sc, 'aspect': asp,
                               'centroid_px': np.array(poly.centroid.coords[0]), 'words': []})
        if s.parking.any():
            lab, nl = label8(s.parking)
            for i in range(1, nl + 1):
                m = lab == i
                a = float(m.sum() * mpp * mpp)
                if a < um(C, 'parking_min_u2'):
                    continue
                self._ground('parking_%d' % i, WD.CAR_PARK, m, a, simp, source='parking')
        if s.water.any():
            lab, nl = label8(s.water)
            for i in range(1, nl + 1):
                m = lab == i
                a = float(m.sum() * mpp * mpp)
                if a < um(C, 'water_min_u2'):
                    continue
                self._ground('water_%d' % i, WD.WATER, m, a, simp)
        if s.yard.any():
            lab, nl = label8(s.yard)
            for i in range(1, nl + 1):
                m = lab == i
                self._ground('yard_%d' % i, WD.YARD, m, float(m.sum() * mpp * mpp), simp, source='access_evidence')
        for it in self.items:
            it.setdefault('tall_thin', False)
            it['pictogram'] = None
        return self

    def _nesting(self, objs):
        """B.2: an object whose footprint lies within a larger candidate's footprint (larger by box volume) and whose
        box lies above that candidate's bottom is PART of it (a blanket on a bed, a television on its stand, books in a
        shelf): never a candidate of its own. Engine tolerances, recorded: "within" = at least nest_inside_share of the
        object's footprint inside the candidate's; "above" = the object's bottom at least nest_above_u above the
        candidate's (a thing standing on the same floor is not on it). The container is the smallest such candidate
        (by box volume); each part is recorded (`nested`) and dropped before the co-location merge."""
        P = self.P
        if len(objs) < 2:
            return objs
        share_min = float(P['nest_inside_share'])
        above = um(P, 'nest_above_u')
        bnd = np.array([o['fp'].bounds for o in objs], float)
        part_of = {}
        for i, a in enumerate(objs):
            ax0, ay0, ax1, ay1 = bnd[i]
            cand = np.nonzero((bnd[:, 0] < ax1) & (bnd[:, 2] > ax0) & (bnd[:, 1] < ay1) & (bnd[:, 3] > ay0))[0]
            best = None
            for j in cand:
                b = objs[j]
                if j == i or not b['volume'] > a['volume'] or a['bottom'] < b['bottom'] + above:
                    continue
                inter = a['fp'].intersection(b['fp']).area
                sh = inter / max(a['fp'].area, 1e-9)
                if sh >= share_min:
                    key = (b['volume'], b['id'])
                    if best is None or key < best[0]:
                        best = (key, j, sh)
            if best is not None:
                part_of[i] = (best[1], best[2])
        for i in sorted(part_of, key=lambda k: objs[k]['id']):
            j, sh = part_of[i]
            a, b = objs[i], objs[j]
            self.nested.append({'id': a['id'], 'name_asset': a['name_asset'], 'kind': a['kind'], 'part_of': b['id'],
                                'part_of_name_asset': b['name_asset'], 'part_of_kind': b['kind'],
                                'inside_share': round(float(sh), 3), 'bottom_m': round(a['bottom'], 3),
                                'part_of_bottom_m': round(b['bottom'], 3), 'volume_m3': round(a['volume'], 4),
                                'part_of_volume_m3': round(b['volume'], 4)})
        if part_of:
            by = collections.Counter('%s in %s' % (objs[i]['kind'], objs[j]['kind']) for i, (j, _) in part_of.items())
            self.log('B.2 nesting: %d objects are part of a larger candidate (%s)' % (
                len(part_of), ', '.join('%s %d' % kv for kv in sorted(by.items()))))
        return [o for i, o in enumerate(objs) if i not in part_of]

    def _ground(self, gid, kind, m, area, simp, source='ground'):
        poly = mask_contour_poly(m, simp)
        if poly is None:
            return None
        sc, asp = shape_class(poly, self.P['long_aspect'])
        it = {'id': gid, 'kind': kind, 'source': source, 'objects': [], 'footprint_px': poly, 'area_m2': area,
              'height_m': 0.0, 'shape': sc, 'aspect': asp,
              'centroid_px': np.array(poly.representative_point().coords[0]), 'words': []}
        self.items.append(it)
        return it

    # ---------------------------------------------------------------------------------------------
    def bands(self):
        """Legal walkable ground within stand_radius_u of each candidate's footprint (full-res masks, cropped)."""
        s, mpp = self.surf, self.mpp
        N = self.inp.N
        r = um(self.P, 'stand_radius_u') / mpp
        for it in self.items:
            fp = it['footprint_px']
            x0, y0, x1, y1 = fp.bounds
            pad = int(r) + 4
            u0, v0 = max(0, int(x0) - pad), max(0, int(y0) - pad)
            u1, v1 = min(N, int(x1) + pad + 1), min(N, int(y1) + pad + 1)
            m = np.zeros((N, N), bool)
            if u1 > u0 and v1 > v0:
                sub = poly_mask(fp, (N, N))[v0:v1, u0:u1]
                near = edt(~sub) <= r
                m[v0:v1, u0:u1] = near & s.walk_ground[v0:v1, u0:u1]
            it['band_px'] = int(m.sum())
            it['_band'] = m

    def lookalike_groups(self):
        """B.2 look-alikes inside the frame: same kind, not differing in side colour family (when recorded), shape
        class or size (ratio >= 2; bay count for car parks with bays); a thing with a name of its own never looks alike
        (1.6.2). Connected sets whose members are all within group_radius_u of each other (complete linkage) form ONE
        group landmark; wider sets are context."""
        P = self.P
        by_kind = collections.defaultdict(list)
        for i, it in enumerate(self.items):
            by_kind[it['kind']].append(i)
            # 1.6.2 (B.2): a thing with a name of its own (a display name, a sign, an approval) never looks alike
            src = self.own_name(it)
            if src is not None:
                it['own_name'] = src
        self.groups = []
        for kind, idx in sorted(by_kind.items()):
            n = len(idx)
            adj = {i: [] for i in idx}
            for a in range(n):
                for b in range(a + 1, n):
                    A, B = self.items[idx[a]], self.items[idx[b]]
                    if A.get('own_name') or B.get('own_name'):
                        continue
                    if self.differ(A, B) is None:
                        adj[idx[a]].append(idx[b])
                        adj[idx[b]].append(idx[a])
            seen = set()
            for i in idx:
                if i in seen:
                    continue
                comp, st = [], [i]
                seen.add(i)
                while st:
                    x = st.pop()
                    comp.append(x)
                    for y in adj[x]:
                        if y not in seen:
                            seen.add(y)
                            st.append(y)
                comp.sort()
                if len(comp) == 1:
                    self.items[comp[0]]['lookalikes'] = []
                    continue
                cs = np.array([self.items[c]['centroid_px'] for c in comp]) * self.mpp
                diam = max(float(np.hypot(*(cs[a] - cs[b]))) for a in range(len(comp)) for b in range(a + 1, len(comp)))
                for c in comp:
                    self.items[c]['lookalikes'] = [self.items[x]['id'] for x in comp if x != c]
                    self.items[c]['lookalike_diameter_m'] = diam
                if diam <= um(P, 'group_radius_u'):
                    self.groups.append({'kind': kind, 'members': comp, 'diameter_m': diam})
                    for c in comp:
                        self.items[c]['group'] = len(self.groups) - 1
                else:
                    for c in comp:
                        self.items[c]['context'] = True

    def own_name(self, it):
        """B.2, G.2 (1.6.2): where a thing's name of its own comes from, or None: its display name when that is not a
        kind word (`words.is_kind_word`), a readable sign of signs.json within sign_radius_u of its footprint, or a key
        of approval.json `names` that is its id or the env_objects id of one of its objects."""
        dn = it.get('display_name')
        if dn and not WD.is_kind_word(dn, it['kind']):
            return 'display_name'
        if sign_text(self.inp, self.P, [it['footprint_px']]):
            return 'signs.json'
        keys = {str(k) for k in ((self.inp.approval or {}).get('names') or {})}
        if keys & ({str(it['id'])} | {str(o) for o in it.get('objects', [])}):
            return 'approval.json'
        return None

    def differ(self, A, B):
        """The first attribute (side colour family, shape, size) in which A and B differ, or None (look alike)."""
        P = self.P
        if A.get('side_family') and B.get('side_family') and A['side_family'] != B['side_family']:
            return 'colour'
        if A['shape'] != B['shape']:
            return 'shape'
        if A['kind'] == WD.CAR_PARK and A.get('bays') and B.get('bays'):
            r = max(A['bays'], B['bays']) / max(1, min(A['bays'], B['bays']))
        else:
            r = max(A['area_m2'], B['area_m2']) / max(1e-9, min(A['area_m2'], B['area_m2']))
        if r >= P['size_ratio']:
            return 'size'
        return None


def flat_form(world, en):
    """1.6.0 (D.2, D.3): True for a landmark drawn as a block (not an area, a lot, a spire or a point thing) whose
    class role is not building (furniture, a store): at L1 its true footprint outlined, at L2 a flat labelled box,
    each with the plan-view glyph of its kind (glyphs.py); a building keeps its 2.5D model."""
    if WD.draw_class(en['kind'], en.get('tall_thin')) != WD.DRAW_BLOCK:
        return False
    role = world.C.items[en['rep']].get('role')
    return role is not None and role != RL.BUILDING
