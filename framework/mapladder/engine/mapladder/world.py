"""The world model in the order of G.4: surface, network, R*, candidates, G*, hub, exits, ranking, Lambda, final G*,
names. The adapter hooks (README) are called at their fixed places; every hook action is logged by ctx.log."""
import collections
import math

import numpy as np
from scipy import ndimage as ndi
from shapely.geometry import LineString, Point, Polygon
from shapely.ops import polygonize, unary_union

from . import paint, roads
from . import roles as RL
from . import words as WD
from .graph import Graph, path_nodes_edges
from .landmarks import Candidates, poly_mask, sign_text
from .network import Network, string_pull
from .surface import Surface, dilate_r
from .params import um

cap = WD.cap
HUB_GLYPH_KINDS = (WD.HUB_RING, WD.HUB_ISLAND, WD.HUB_SQUARE)


class AdapterRefused(Exception):
    pass


def _goal_key(x):
    """A name of goals.json compared with a landmark's name: case-folded, underscores as spaces, single spaces."""
    return ' '.join(str(x).casefold().replace('_', ' ').split())


class World:
    def __init__(self, inp, P, log=print, adapter=None, ctx=None):
        self.inp, self.P, self.log = inp, P, log
        self.mpp = inp.mpp
        self.N = inp.N
        self.notes = []
        self.warnings = []
        self.adapter = adapter
        self.ctx = ctx

    def warn(self, msg):
        self.warnings.append(msg)
        self.log('WARNING: ' + msg)

    def _hook(self, name, *args):
        """Call an adapter hook (adapter.call_hook: digests of the inputs and FIXED parameters before and after)."""
        from . import adapter as AD
        return AD.call_hook(self.adapter, name, self.ctx, *args)

    # ------------------------------------------------------------------------------------------------
    def build(self):
        inp, P = self.inp, self.P
        log = self.log
        # 1. class roles and the walkable surface (closed areas from access evidence); hook refine_surfaces
        closed = self._closed_points()
        self.surf = Surface(inp, P, closed, log).masks()
        res = self._hook('refine_surfaces', self.surf)
        if res is not None:
            if not isinstance(res, Surface):
                raise AdapterRefused('refine_surfaces returned a %s: it edits the surfaces in place or returns them '
                                     '(a Surface)' % type(res).__name__)
            self.surf = res
        self.surf.finish()
        log('surface (m2): %s' % {k: round(v) for k, v in self.surf.record['areas_m2'].items()})
        # 2. R*, way strips, plazas, crossings (G.3 zebras, crossings.json, inferred crossings without paint)
        self.rstar = roads.road_skeleton(inp, self.surf, P)
        # B.5: every road run along the frame holds an end of R* (an engine rule, recorded)
        self.rstar_frame_ends = roads.complete_frame_ends(self.rstar, self.surf.road, self.mpp, P)
        for fe in self.rstar_frame_ends:
            log('B.5: a road run of %.1f m along the %s side held no R* end: %s' % (
                fe['width_m'], fe['side'], 'an end added at its middle, joined %.1f m straight to R* (%.0f %% on road)'
                % (fe['join_m'], 100 * fe['on_road']) if fe['added'] else 'left as it is (%s)' % fe['why']))
        self.zebras, self.zebras_dropped, zinfo = paint.zebras(inp, self.surf, P)
        self.zebras += self._crossings_json()
        # 1.6.1 (B.1): road paint is informational: crossings are inferred at EVERY R* junction approach with walkable
        # surface on both sides within crossing_gap_max_u, whatever the meta says; the zebras and crossings.json are
        # added, and one within crossing_gap_max_u of an inferred crossing of the same approach replaces it (painted)
        self.paint_absent = (str(inp.road_paint).lower() == 'absent') or not self.surf.road_line_raw.any()
        inferred = paint.inferred_crossings(inp, self.surf, self.rstar, P, given=self.zebras)
        self.inferred, self.painted = paint.painted_replace(inferred, self.zebras, self.rstar, self.mpp, P)
        self.zebras += self.inferred
        log('B.1 crossings: %d approaches with walkable ground on both sides; %d inferred, %d replaced by a given '
            'crossing (painted); %d zebras, road paint %s (informational)' % (
                len(inferred), len(self.inferred), len(self.painted),
                len([z for z in self.zebras if z.get('source') == 'zebra']), inp.road_paint))
        self.bay_fields, binfo = paint.bay_fields(inp, self.surf, P)
        self.paint_record = {'zebras': zinfo, 'bays': binfo, 'road_paint_absent': self.paint_absent,
                             'inferred_crossings': len(self.inferred), 'painted_crossings': len(self.painted)}
        self.net = Network(inp, self.surf, P, self.zebras)
        g1 = self.net.assemble()
        hc = self.net.record.get('half_crossings') or []
        if hc:
            log('G.3: %d crossing way(s) ending in a dead end off the walk ground removed with that node (zebras cut '
                'short where the frame clips their stripes): %s m' % (len(hc), ', '.join('%.1f' % h['length_m']
                                                                                  for h in hc)))
        log('network: %d nodes %d edges; R*: %d nodes %d edges' % (len(g1.nodes), len(g1.edges), len(self.rstar.nodes),
                                                                   len(self.rstar.edges)))
        # 3. candidates (hook refine_candidates) and their fronts on that network
        C = Candidates(inp, self.surf, P, self.bay_fields, log).build()
        names_before = {str(it['id']): it.get('display_name') for it in C.items}
        fields_before = {str(it['id']): {f: it.get(f) for f in ('kind', 'shape', 'roof_family', 'side_family',
                                                                 'display_name')} for it in C.items}
        res = self._hook('refine_candidates', C.items)
        if res is not None:
            if isinstance(res, (str, bytes, dict)) or not hasattr(res, '__iter__'):
                raise AdapterRefused('refine_candidates returned a %s: it edits the list in place or returns the '
                                     'candidates' % type(res).__name__)
            C.items = list(res)
        if self.adapter is not None and hasattr(self.adapter, 'refine_candidates'):
            from . import adapter as AD
            bad = AD.check_candidates(C.items, fields_before, inp)
            if bad:
                raise AdapterRefused('refine_candidates left candidates outside the engine\'s vocabulary or changed '
                                     'their naming fields: %s' % '; '.join(bad[:10]))
        self._names_untouched(C.items, names_before)
        C.bands()
        self.C = C
        for it in C.items:
            it['front1'] = self.net.front_of(g1, it['_band'], it['centroid_px'])
        # 4. G* = the component holding the most candidate fronts (ties: the longest)
        comps, of = g1.components()
        score = collections.Counter()
        for it in C.items:
            if it['front1'] is not None:
                score[of[g1.edges[it['front1']['edge']]['a']]] += 1
        comp_len = collections.Counter()
        for e, d in g1.edges.items():
            comp_len[of[d['a']]] += g1.length(e, self.mpp)
        best = max(range(len(comps)), key=lambda k: (score[k], comp_len[k], -k)) if comps else 0
        self.gstar_comp1 = best
        for it in C.items:
            fr = it['front1']
            it['front_in_gstar'] = bool(fr is not None and of[g1.edges[fr['edge']]['a']] == best)
        g1s = self._subgraph(g1, set(comps[best]) if comps else set())
        self.g1, self.g1_comps, self.g1_of = g1, comps, of
        # B.1, B.2 (an engine rule, recorded): a ground area walked onto is reached on its own ground
        self.walled_off = self._walled_off_areas(C, g1s)
        for w_ in self.walled_off:
            log('B.2: ground area %s (%.0f m2 of walk ground under its footprint) holds no node or way of G*: its '
                'front met G* only across a barrier, in a fragment; not eligible, it stays a named area'
                % (w_['id'], w_['m2']))
        # 5. the hub (B.6): a roundabout island, else the largest square that >= 3 ways enter, else a point
        cp_polys = [it['footprint_px'] for it in C.items if it['kind'] == WD.CAR_PARK]
        self.hub_island, self.hub_tested = roads.find_hub(inp, self.surf, P, self.rstar, cp_polys)
        self.g5 = g1s.copy()
        self.hub_square = None
        if self.hub_island is None:
            self.hub_square = self._square_hub(C, self.g5)
            if self.hub_square is not None:
                C.items = [it for it in C.items if it['id'] != self.hub_square['id']]
        self._hub_from(self.g5)
        hub_outline = (Polygon(self.hub_island['outline_px']).buffer(0) if self.hub_island is not None else
                       self.hub_square['footprint_px'] if self.hub_square is not None else None)
        if hub_outline is not None:
            # the planted island of a roundabout (or the square) that is the hub is not also an area (as "the square
            # that is the hub (B.6) is not also a candidate", B.2): a ground area lying mostly on it is part of it
            keep = []
            for it in C.items:
                fp = it['footprint_px']
                if it['kind'] in WD.AREA_KINDS and fp.area > 0 and fp.intersection(hub_outline).area >= 0.5 * fp.area:
                    C.excluded.append({'id': it['id'], 'kind': it['kind'], 'reason': 'lies on the hub (B.6): part '
                                       'of the hub, not a separate area'})
                    continue
                keep.append(it)
            C.items = keep
        # 6. eligibility, look-alikes, ranking, Lambda, top K
        C.lookalike_groups()
        self._rank(C)
        # 7. plaza walks redone with Lambda's fronts as portals, access edges, final G*
        self._final_gstar()
        # 8. hub ring nodes, arm terminals, branch set; central test; prominence; exits
        self._hub_from(self.G, final=True)
        self._central_test(self.G)
        self._prominence()
        self._exits()
        # B.1 (1.5.0): every plaza OPEN or ENCLOSED, with its outline, entries and openings (Appendix A `plazas`)
        from . import plazas as PZ
        self.plaza_recs = PZ.classify(self)
        # 1.6.0 (D.2, D.3): the G* ways inside an enclosed plaza, drawn at L1 and L2 as its floor (no way line)
        self.floor_ways = PZ.floor_edges(self)
        enc = [z for z in self.plaza_recs if z['kind'] == PZ.KIND_ENCLOSED]
        log('plazas (B.1): %d, %d enclosed (%s)' % (len(self.plaza_recs), len(enc), ', '.join(
            '%s %.0f m2 barrier %.2f, %d entries, %d openings%s' % (z['id'], z['area_m2'], z['barrier_share'],
                                                                     len(z['entries']), len(z['openings']),
                                                                     '' if z['in_gstar'] else ', not in G*')
            for z in enc) or 'none'))
        # hook refine_world: after G*, R*, hub, exits and Lambda; the names are derived after it, never by it
        before = self._name_snapshot()
        res = self._hook('refine_world', self)
        w = self
        if res is not None:
            if not isinstance(res, World):
                raise AdapterRefused('refine_world returned a %s: it edits the world in place or returns it'
                                     % type(res).__name__)
            w = res
        if w._name_snapshot() != before:
            raise AdapterRefused('the adapter changed a name in refine_world: names come only from the data and '
                                 'from inputs/<area>/approval.json (1.3, 3.2)')
        w._names()
        w._areas()
        w._context()
        return w

    def _names_untouched(self, items, before):
        """refine_candidates may drop, add or reshape candidates but never supply a name (1.3, 3.2): a candidate keeps
        the display name the data gave it, and a new one carries only a display name of its own objects."""
        data = {str(o['id']): o.get('display_name') for o in self.inp.objects}
        for it in items:
            dn = it.get('display_name')
            key = str(it.get('id'))
            ok = before[key] == dn if key in before else (
                dn is None or dn in [data.get(str(o)) for o in it.get('objects', [])])
            if not ok:
                raise AdapterRefused('the adapter gave candidate %s the name %r in refine_candidates: names come only '
                                     'from the data and from inputs/<area>/approval.json (1.3, 3.2)' % (key, dn))

    def _name_snapshot(self):
        return (repr([(en.get('id'), en.get('name'), en.get('name_source')) for en in getattr(self, 'entries', [])]),
                repr([(ex.get('node'), ex.get('name')) for ex in getattr(self, 'exits', [])] +
                     [(r.get('id'), r.get('name')) for r in getattr(self, 'roads', []) if r.get('name')]),
                repr(self.hub.get('name')))

    # ------------------------------------------------------------------------------------------------
    def _closed_points(self):
        ae = self.inp.access
        pts = []
        self.access_facts = []
        if not ae:
            return pts
        for i, a in enumerate(ae.get('areas', []) or []):
            xy = a.get('xy')
            if xy is None:
                for k, v in sorted(a.items()):
                    if k.startswith('world_xy_'):
                        xy = v
            if xy is None:
                continue
            closed = a.get('public_access') is False or str(a.get('access', '')).lower().startswith(WD.NO_PUBLIC_ACCESS)
            uv = self.inp.nav_to_pix(np.array([xy], float))[0]
            self.access_facts.append({'fact': 'areas[%d]' % i, 'xy': list(xy), 'uv': uv.tolist(),
                                      'access': a.get('access'), 'barrier': a.get('barrier'), 'closed': closed})
            if closed:
                pts.append(tuple(uv))
        for k, v in sorted((ae.get('objects') or {}).items()):
            self.access_facts.append({'fact': 'objects[%s]' % k, 'object': k, 'access': v.get('description'),
                                      'barrier': v.get('barrier'), 'closed': False})
        return pts

    def _crossings_json(self):
        cj = self.inp.crossings
        out = []
        if not cj:
            return out
        for c in cj.get('crossings', []):
            a = self.inp.nav_to_pix(np.array([c['a']], float))[0]
            b = self.inp.nav_to_pix(np.array([c['b']], float))[0]
            out.append({'a_px': a.tolist(), 'b_px': b.tolist(), 'reached': [True, True], 'source': 'crossings.json',
                        'stripes': 0, 'length_m': float(np.hypot(*(b - a)) * self.mpp)})
        return out

    def _subgraph(self, g, nodes):
        h = Graph()
        h.nodes = {n: dict(g.nodes[n], p=g.nodes[n]['p'].copy()) for n in nodes}
        h.edges = {e: dict(d, pts=d['pts'].copy()) for e, d in g.edges.items() if d['a'] in nodes}
        h._nid, h._eid = g._nid, g._eid
        return h

    def _insert_front(self, g, fr, place, access_min=None):
        """Insert a front (from Network.front_of) as a node: on the edge when the walk is short, else at the stand point
        with an open_area access edge."""
        access_min = um(self.P, 'access_edge_min_u') if access_min is None else access_min
        e = fr['edge']
        if e not in g.edges:
            best = None
            for e2, d in sorted(g.edges.items()):
                dd = LineString(d['pts']).distance(Point(fr['point']))
                if best is None or dd < best[0]:
                    best = (dd, e2)
            e = best[1]
        m = g.split_edge(e, fr['point'], kind='junction', snap_px=1.0)
        if fr['walk_m'] <= access_min:
            if g.nodes[m]['kind'] in ('junction', 'waypoint', 'portal'):
                g.nodes[m]['kind'] = 'place_front'
            g.nodes[m].setdefault('places', []).append(place)
            return m
        n = g.add_node(fr['stand'], kind='place_front', places=[place])
        path = np.array(fr['path'])[::-1] if len(fr['path']) else np.array([fr['stand'], fr['point']])
        pts = np.vstack([[fr['stand']], path[1:-1] if len(path) > 2 else np.zeros((0, 2)), [g.nodes[m]['p']]])
        pulled = string_pull(pts, dilate_r(self.surf.walk_ground, um(self.P, 'pull_tolerance_u') / self.mpp))
        g.add_edge(n, m, pulled, 'open_area', access=True)
        return n

    # ------------------------------------------------------------------------------------------------
    def _rank(self, C):
        """Eligibility, distinctness, public use, obviousness, nameability, Lambda, top K (B.2)."""
        P = self.P
        W = P['obviousness_weights']
        items = C.items
        goals = set(str(x) for x in ((self.inp.goals or {}).get('goals') or []))
        goal_names = {_goal_key(x): x for x in sorted(goals)}
        entries = []
        for i, it in enumerate(items):
            if it.get('context') or 'group' in it:
                continue
            entries.append({'members': [i], 'group': False})
        for gi, gr in enumerate(C.groups):
            entries.append({'members': gr['members'], 'group': True, 'group_id': gi})
        for en in entries:
            ms = [items[m] for m in en['members']]
            kind = ms[0]['kind']
            en['kind'] = kind
            largest = max(ms, key=lambda m: m['area_m2'])
            en['area_m2'] = largest['area_m2']
            en['height_m'] = max(m['height_m'] for m in ms)
            rep = max(ms, key=lambda m: (math.log(max(m['area_m2'], 1e-6)) + math.log(1 + m['height_m']),
                                         -items.index(m)))
            en['rep'] = items.index(rep)
            en['id'] = rep['id'] if not en['group'] else 'group_%d' % en['group_id']
            en['centroid_px'] = np.mean([m['centroid_px'] for m in ms], 0)
            en['tall_thin'] = all(m.get('tall_thin') for m in ms)
            en['distinctness'] = 0.0 if en['group'] else self._distinctness(C, en['members'][0])
            pu = 1.0 if kind in WD.PUBLIC_USE_KINDS else 0.0
            if kind == WD.YARD:
                pu = 0.0
            # a goal of goals.json is an object id, a landmark id or a landmark NAME (1.3): the name the engine gives
            # (B.3) or a display name of its objects, compared normalised (case, spaces, underscores; 1.5.1)
            en['name'], en['name_source'], en['attribute'] = self._canonical_name(C, en)
            by_id = any(m['id'] in goals or any(o in goals for o in m.get('objects', [])) for m in ms) or \
                en['id'] in goals
            nms = ({_goal_key(en['name'])} if en['name'] else set()) | \
                {_goal_key(m['display_name']) for m in ms if m.get('display_name')}
            by_name = sorted(goal_names[k] for k in nms if k in goal_names)
            en['is_goal'] = bool(by_id or by_name)
            if by_name:
                en['goal_names'] = by_name
            if en['is_goal']:
                pu = 1.0
            en['public_use'] = pu
            en['eligible'] = bool(rep['front_in_gstar'] and rep['band_px'] > 0)
            en['front1'] = rep['front1']
        elig = [en for en in entries if en['eligible']]
        la = [math.log(en['area_m2']) for en in elig]
        lh = [math.log(1 + en['height_m']) for en in elig]

        def nrm(v, arr):
            if not arr or max(arr) == min(arr):
                return 0.5
            return (v - min(arr)) / (max(arr) - min(arr))
        self.norm = {'log_area': [min(la), max(la)] if la else None, 'log_height': [min(lh), max(lh)] if lh else None}
        cx = cy = (self.N - 1) / 2.0
        for en in entries:
            en['n_area'] = nrm(math.log(en['area_m2']), la) if en['eligible'] else None
            en['n_height'] = nrm(math.log(1 + en['height_m']), lh) if en['eligible'] else None
            if en['eligible']:
                en['s'] = (W['area'] * en['n_area'] + W['height'] * en['n_height'] + W['distinctness'] *
                           en['distinctness'] + W['public_use'] * en['public_use'])
            else:
                en['s'] = None
            en['dist_centre_m'] = float(np.hypot(en['centroid_px'][0] - cx, en['centroid_px'][1] - cy) * self.mpp)
        elig.sort(key=lambda en: (-en['s'], en['dist_centre_m'], en['id']))
        self.entries = entries
        lam = []
        excluded = [dict(x) for x in C.excluded]
        for en in elig:
            if en['name'] is None:
                excluded.append({'id': en['id'], 'kind': en['kind'], 'reason': 'not nameable: only its bare kind word '
                                 'while other things of its kind stand in the frame (B.2, B.3)'})
                continue
            if len(lam) < P['max_landmarks'] or en.get('is_goal'):
                lam.append(en)
            else:
                excluded.append({'id': en['id'], 'kind': en['kind'], 'reason': 'beyond max_landmarks = %d'
                                 % P['max_landmarks']})
        for en in entries:
            if not en['eligible']:
                rep = items[en['rep']]
                why = 'front not in G* (in a fragment)' if rep['front1'] is not None else \
                    'no legal walkable ground within %g m connects to the network' % um(P, 'stand_radius_u')
                if rep.get('walled_off'):
                    why = ('front not in G*: its own walk ground holds no node or way of G* (the front met G* only '
                           'across a barrier, in a fragment); %s' % ('it stays a named area' if en['name'] else
                                                                    'not nameable either (B.3): unnamed ground'))
                excluded.append({'id': en['id'], 'kind': en['kind'], 'reason': 'not eligible: ' + why})
        for i, it in enumerate(items):
            if it.get('context'):
                excluded.append({'id': it['id'], 'kind': it['kind'], 'reason': 'look-alike of %d things of its kind '
                                 'spread over %.0f m (> %g m): context, never named' % (
                                     len(it['lookalikes']), it['lookalike_diameter_m'], um(P, 'group_radius_u'))})
        for r, en in enumerate(lam):
            en['rank'] = r + 1
            en['top_k'] = r < P['top_k']
        self.Lambda = lam
        self.excluded = excluded
        self.ranking = elig
        goal_ids = goals - {en['id'] for en in lam} - {o for en in lam for m in en['members']
                                                       for o in items[m].get('objects', [])} - \
            {g for en in lam for g in en.get('goal_names', [])}
        self.goals_not_drawn = sorted(goal_ids)
        # how each goal met its landmark (1.5.1; the spec's goal_matches when goals.json is given)
        self.goal_matches = []
        for en in lam:
            ids = sorted(({en['id']} | {o for m in en['members'] for o in items[m].get('objects', [])}) & goals)
            self.goal_matches += [{'goal': g, 'landmark': en['id'], 'by': 'id'} for g in ids]
            self.goal_matches += [{'goal': g, 'landmark': en['id'], 'by': 'name'} for g in en.get('goal_names', [])]
        for g in self.goals_not_drawn:
            self.warn('goal %s of goals.json is not an eligible candidate: listed, drawn nowhere (B.2)' % g)

    def _walled_off_areas(self, C, g):
        """B.1, B.2 (an engine rule, recorded): a ground area a visitor walks onto (no scene object, at least half of
        its footprint on walk ground: a lawn or a square) is reached on its own ground. When no walk-ground component
        under its footprint holds a node or a way of G*, the 3 m band met G* only across a barrier (a fence, a wall, a
        building): its front lies in a fragment, so it is not eligible; it stays a named area (4.2)."""
        wg = self.surf.walk_ground
        lab, _ = ndi.label(wg, structure=np.ones((3, 3), int))
        N = wg.shape[0]

        def at(p):
            u = int(round(min(max(float(p[0]), 0.0), N - 1.0)))
            v = int(round(min(max(float(p[1]), 0.0), N - 1.0)))
            return int(lab[v, u])
        on = {at(nd['p']) for nd in g.nodes.values()}
        for d in g.edges.values():
            on |= {at(p) for p in d['pts']}
        on.discard(0)
        out = []
        for it in C.items:
            if it.get('objects') or not it.get('front_in_gstar'):
                continue
            m = poly_mask(it['footprint_px'], wg.shape)
            under = m & wg
            if not m.any() or under.sum() < self.P['walked_onto_share'] * m.sum():
                continue
            own = set(np.unique(lab[under]).tolist()) - {0}
            if own and not own & on:
                it['front_in_gstar'] = False
                it['walled_off'] = True
                out.append({'id': it['id'], 'kind': it['kind'], 'm2': float(under.sum()) * self.mpp ** 2})
        return out

    def _distinctness(self, C, i):
        it = C.items[i]
        same = [x for j, x in enumerate(C.items) if j != i and x['kind'] == it['kind']]
        if not same:
            return 1.0
        if all(x['shape'] != it['shape'] for x in same):
            return 1.0
        if it.get('side_family') and all(x.get('side_family') and x['side_family'] != it['side_family'] for x in same):
            return 1.0
        return 0.5

    def _canonical_name(self, C, en):
        """B.3: a display name when the data gives one; else the kind word plus the one attribute that separates it
        from the others of its kind (colour family, shape, size; two when no single one does); groups take the plural
        of their kind ("Row of <kind>s" for a row)."""
        items = C.items
        ms = [items[m] for m in en['members']]
        kind = en['kind']
        # 1.6.1 (G.2): a display name is the thing's own name when it is not a kind word ("Building 12" is none)
        disp = [m.get('display_name') for m in ms if m.get('display_name') and
                not WD.is_kind_word(m.get('display_name'), kind)]
        sign = self._sign_name(ms)
        if disp or sign:
            nm = disp[0] if disp else sign
            src = 'display_name' if disp else 'signs.json'
            # G.2 "the display name followed by the kind word, except that the kind "building" is not added" (nor a
            # kind the name already ends with: "Eiffel Tower" stays one tower, 1.6.1)
            has_kind = WD.norm_kind(nm).endswith(WD.norm_kind(kind))
            full = nm if (kind == WD.BUILDING or has_kind) else '%s %s' % (nm, kind)
            return cap(full), src, None
        others = [x for j, x in enumerate(items) if j not in en['members'] and x['kind'] == kind]
        hs = getattr(self, 'hub_square', None)
        if hs is not None and hs['kind'] == kind:
            # B.3 "other things of its kind": the square that is the hub is no candidate any more (B.2) but is still a
            # square in the frame, named "Square" (B.7), and no two labels share a text
            others = others + [hs]
        if en['group']:
            row = self._is_row(ms)
            base = (WD.ROW_OF % WD.plural(kind)) if row else cap(WD.plural(kind))
            if not others:
                return base, 'kind_word', None
            fams = {m.get('roof_family') if kind == WD.BUILDING else m.get('side_family') for m in ms}
            if len(fams) == 1 and None not in fams and all((o.get('roof_family') if kind == WD.BUILDING else
                                                            o.get('side_family')) not in fams for o in others):
                f = fams.pop()
                word = (WD.ROOFED % f) if kind == WD.BUILDING else f
                return cap('%s %s' % (word, base[:1].lower() + base[1:])), 'kind_word+appearance', ['colour']
            return None, None, None
        it = ms[0]
        if not others:
            return cap(kind), 'kind_word', None

        def fam(x):
            return x.get('roof_family') if kind == WD.BUILDING else x.get('side_family')

        def attr_word(a):
            if a == 'colour':
                return (WD.ROOFED % fam(it)) if kind == WD.BUILDING else fam(it)
            if a == 'shape':
                return it['shape']
            if a == 'size':
                return WD.SIZE_LARGE if all(it['area_m2'] > o['area_m2'] for o in others) else WD.SIZE_SMALL

        def separates(a, o):
            if a == 'colour':
                return fam(it) is not None and fam(o) is not None and fam(it) != fam(o)
            if a == 'shape':
                return it['shape'] != o['shape']
            if a == 'size':
                if kind == WD.CAR_PARK and it.get('bays') and o.get('bays'):
                    r = max(it['bays'], o['bays']) / max(1, min(it['bays'], o['bays']))
                else:
                    r = max(it['area_m2'], o['area_m2']) / max(1e-9, min(it['area_m2'], o['area_m2']))
                return r >= self.P['size_ratio'] and \
                    (all(it['area_m2'] > x['area_m2'] for x in others) or all(it['area_m2'] < x['area_m2']
                                                                            for x in others))
        order = ['colour', 'shape', 'size']
        for a in order:
            if all(separates(a, o) for o in others):
                return cap('%s %s' % (attr_word(a), kind)), 'kind_word+appearance', [a]
        for i1 in range(3):
            for i2 in range(i1 + 1, 3):
                a1, a2 = order[i1], order[i2]
                if all(separates(a1, o) or separates(a2, o) for o in others):
                    words = {a: attr_word(a) for a in (a1, a2)}
                    seq = [words[a] for a in ('size', 'shape', 'colour') if a in words]
                    return cap('%s %s' % (' '.join(seq), kind)), 'kind_word+appearance', [a1, a2]
        return None, None, None

    def _sign_name(self, ms):
        """G.2: a readable sign of signs.json within sign_radius_u (20 m) of the thing's footprint gives its display
        name."""
        return sign_text(self.inp, self.P, [m['footprint_px'] for m in ms])

    def _is_row(self, ms):
        if len(ms) < WD.ROW_MIN:
            return False
        cs = np.array([m['centroid_px'] for m in ms]) * self.mpp
        c0 = cs.mean(0)
        u, s_, vt = np.linalg.svd(cs - c0)
        d = vt[0]
        t = (cs - c0) @ d
        order = np.argsort(t)
        line = LineString([tuple(cs[k]) for k in order])
        if any(Point(tuple(c)).distance(LineString([tuple(c0 + d * t.min()), tuple(c0 + d * t.max())])) >
               um(self.P, 'row_line_u')
               for c in cs):
            return False
        G = getattr(self, 'g5', None)
        if G is None or not G.edges:
            return False
        lines = [LineString(e['pts'] * self.mpp) for e in G.edges.values()]
        return min(line.distance(l) for l in lines) <= um(self.P, 'row_way_u')

    # ------------------------------------------------------------------------------------------------
    def _final_gstar(self):
        """G.4 step 7: the plaza walks redone with Lambda's fronts as portals, the access edges, the final G*."""
        C = self.C
        P = self.P
        extra = []
        access = []
        for en in self.Lambda:
            rep = C.items[en['rep']]
            fr = rep['front1']
            stand = fr['stand'] if fr['walk_m'] > um(P, 'access_edge_min_u') else fr['point']
            if self.net.in_mask(self.surf.plaza, stand) and fr['walk_m'] > um(P, 'access_edge_min_u'):
                extra.append({'p': np.array(stand, float), 'place': en['id']})
            elif self.net.in_mask(self.surf.plaza, fr['point']) and fr['walk_m'] <= um(P, 'access_edge_min_u'):
                extra.append({'p': np.array(fr['point'], float), 'place': en['id']})
            else:
                access.append(en)
        g = self.net.assemble(extra_portals=extra)
        front_node = {}
        for ep in extra:
            if 'node' in ep and ep['node'] in g.nodes:
                front_node[ep['place']] = ep['node']
        for en in access:
            rep = C.items[en['rep']]
            fr = self.net.front_of(g, rep['_band'], rep['centroid_px'])
            en['front'] = fr
            if fr is not None:
                front_node[en['id']] = self._insert_front(g, fr, en['id'])
        comps, of = g.components()
        cnt = collections.Counter(of[n] for n in front_node.values() if n in of)
        comp_len = collections.Counter()
        for e, d in g.edges.items():
            comp_len[of[d['a']]] += g.length(e, self.mpp)
        # (an empty network has no component: G* is empty, and the levels draw what exists)
        best = max(range(len(comps)), key=lambda k: (cnt[k], comp_len[k], -k)) if comps else -1
        G = self._subgraph(g, set(comps[best]) if comps else set())
        self.fragment_graphs = [self._subgraph(g, set(c)) for k, c in enumerate(comps) if k != best]
        self.fronts_refound = []
        for en in self.Lambda:
            n = front_node.get(en['id'])
            if n is None or n not in G.nodes:
                # 1.7.0 (B.1, B.2, I13): a kept landmark keeps a front in the final G*. Its front on the rebuilt network
                # was lost (no front point reached it, its plaza portal was merged away, or the point lies on a
                # fragment that is not G*): its front is found again on G* itself, by the same rule (the shortest
                # walk over walkable ground from its band, Network.front_of) and inserted the same way
                rep = C.items[en['rep']]
                lost = 'no front on the rebuilt network' if n is None else 'its front lay on a fragment, not on G*'
                fr = self.net.front_of(G, rep['_band'], rep['centroid_px']) if G.edges else None
                if fr is not None:
                    en['front'] = fr
                    n = self._insert_front(G, fr, en['id'])
                    self.fronts_refound.append({'landmark': en['id'], 'why': lost,
                                                'walk_m': round(float(fr['walk_m']), 2)})
                    self.log('B.1: landmark %s: %s; its front found again on G* (walk %.1f m)'
                             % (en['id'], lost, fr['walk_m']))
            if n is None or n not in G.nodes:
                en['front_node_int'] = None
                self.warn('landmark %s lost its front in the final G* (B.1)' % en['id'])
            else:
                en['front_node_int'] = n
                G.nodes[n]['kind'] = 'place_front'
                G.nodes[n].setdefault('places', [])
                if en['id'] not in G.nodes[n]['places']:
                    G.nodes[n]['places'].append(en['id'])
        self.opening_exits = self._opening_exits(G)
        self.net.cleanup(G)
        G.merge_degree2(keep=lambda n: G.nodes[n]['kind'] in ('boundary_exit', 'place_front', 'portal') or
                        bool(G.nodes[n].get('places')))
        # 1.6.2 (B.1): the walks across the plazas noded where they meet (walks that cross without a node or touch
        # within walk_node_tol_u, a node on a walk, a doubled walk: left by the 0.25 px noding and the contraction)
        from .network import node_walks_planar
        k_ = node_walks_planar(G, um(P, 'walk_node_tol_u') / self.mpp, um(P, 'hole_fill_u2') / self.mpp ** 2)
        if k_:
            self.log('B.1: %d place(s) where walks across a plaza met without a node noded (walk_node_tol_u %g)'
                     % (k_, P['walk_node_tol_u']))
        self.walks_noded = k_
        self._finalise_kinds(G)
        self.G = G
        # the fragments (context only): their length, exits and the candidate fronts that lie in them
        self.final_fragments = []
        for k, c in enumerate(comps):
            if k == best:
                continue
            fr_in = []
            for it in C.items:
                f1 = it.get('front1')
                if f1 is None:
                    continue
                q = np.asarray(f1['point'], float)
                near = min(c, key=lambda n: np.hypot(*(g.nodes[n]['p'] - q)))
                if np.hypot(*(g.nodes[near]['p'] - q)) * self.mpp < um(self.P, 'front_in_fragment_u'):
                    fr_in.append(it['id'])
            ex = [n for n in c if g.nodes[n]['kind'] == 'boundary_exit']
            self.final_fragments.append({'nodes': len(c), 'length_m': round(comp_len[k], 1), 'fronts': fr_in,
                                         'exits': len(ex), 'bbox_px': [float(min(g.nodes[n]['p'][0] for n in c)),
                                                                       float(min(g.nodes[n]['p'][1] for n in c)),
                                                                       float(max(g.nodes[n]['p'][0] for n in c)),
                                                                       float(max(g.nodes[n]['p'][1] for n in c))]})
        self.fragments = self.final_fragments

    def _opening_exits(self, G):
        """B.5: a footpath leaves the area through an OPENING (G.1: a door, a gate) beyond which the walkable surface
        ends within opening_exit_u. An engine rule, recorded: for every 8-connected piece O of the `opening` role, the
        walk ground (the walkable surface and the lawns, openings excluded) within opening_exit_u of O is cut into the
        pieces that touch O (its faces); a face CONTINUES when it reaches farther than opening_exit_u from O, else it
        ENDS. O is an exit when exactly one face continues and either another face ends or O has no other walk ground
        beside it while something that is not walk ground (none, unknown, a barrier, the frame) borders it. The exit is
        a boundary_exit node at O's outer edge (the centroid of its pixels that border what is not walk ground, in the
        farther half from the continuing face), joined to G* by the shortest walk from that face (a walkway through the
        opening); its side is the compass direction from the continuing face to the outer edge."""
        s = self.surf
        out = []
        op = s.opening
        if not op.any() or not G.nodes:
            return out
        mpp, N = self.mpp, self.N
        R = um(self.P, 'opening_exit_u') / mpp
        wg = s.walk_ground & ~op
        lab, n = ndi.label(op, structure=np.ones((3, 3), int))
        for i in range(1, n + 1):
            O = lab == i
            if O.sum() < 4:
                continue
            ys, xs = np.nonzero(O)
            pad = int(math.ceil(R)) + 4
            y0, y1 = max(0, ys.min() - pad), min(N, ys.max() + pad + 1)
            x0, x1 = max(0, xs.min() - pad), min(N, xs.max() + pad + 1)
            Oc = O[y0:y1, x0:x1]
            dist = ndi.distance_transform_edt(~Oc)
            wgc = wg[y0:y1, x0:x1]
            near = wgc & (dist <= R)
            flab, nf = ndi.label(near, structure=np.ones((3, 3), int))
            ring = (dist <= 2.0) & ~Oc
            faces = sorted(set(np.unique(flab[ring & near]).tolist()) - {0})
            if not faces:
                continue
            cont = [f for f in faces if float(dist[flab == f].max()) > R - 2.0]
            ends = [f for f in faces if f not in cont]
            border_other = bool((ring & ~wgc).any()) or y0 == 0 or x0 == 0 or y1 == N or x1 == N
            if len(cont) != 1 or not (ends or (len(faces) == 1 and border_other)):
                continue
            inner = (flab == cont[0]) & ring
            dfi = ndi.distance_transform_edt(~inner)
            # the outer edge: the pixels of O that border what is not walk ground (the outside), farthest from the
            # continuing face
            outside = ~wgc & ~Oc
            edge = Oc & ndi.binary_dilation(outside, structure=np.ones((3, 3), bool))
            if not edge.any():
                edge = Oc
            # (its far half: a handle or a frame that sticks out does not move the edge)
            dO = np.where(edge, dfi, -1.0)
            far = edge & (dO >= 0.5 * dO.max())
            fy, fx = np.nonzero(far)
            outer = np.array([fx.mean() + x0, fy.mean() + y0])
            iy, ix = np.nonzero(inner)
            vec = outer - np.array([ix.mean() + x0, iy.mean() + y0])
            side = ('E' if vec[0] > 0 else 'W') if abs(vec[0]) >= abs(vec[1]) else ('S' if vec[1] > 0 else 'N')
            # the walk to G* starts anywhere on the continuing face within opening_exit_u of the opening
            band = np.zeros_like(op)
            band[y0:y1, x0:x1] = flab == cont[0]
            fr = self.net.front_of(G, band, outer)
            if fr is None:
                self.warn('opening %d at px (%.0f, %.0f): an exit by B.5, but no walk joins it to G*' % (i, outer[0],
                                                                                                    outer[1]))
                continue
            e = fr['edge']
            if e not in G.edges:
                continue
            m = G.split_edge(e, fr['point'], kind='junction', snap_px=1.0)
            path = np.array(fr['path'])[::-1] if len(fr['path']) else np.zeros((0, 2))
            pts = np.vstack([[G.nodes[m]['p']], path[1:] if len(path) > 1 else np.zeros((0, 2)), [outer]])
            pulled = string_pull(pts, dilate_r(s.walk_ground | op, um(self.P, 'pull_tolerance_u') / mpp))
            if len(pulled) < 2 or float(np.hypot(*(pulled[-1] - pulled[0]))) < 1e-6:
                pulled = np.vstack([[G.nodes[m]['p']], [outer + 1e-3]])
            x = G.add_node(outer, kind='boundary_exit', through_opening=i, side=side)
            G.add_edge(m, x, pulled, 'walkway', through_opening=i)
            info = {'piece': i, 'node': x, 'side': side, 'outer_px': outer.tolist(), 'faces': len(faces),
                    'continuing': len(cont), 'ending': len(ends), 'opening_m2': float(O.sum() * mpp * mpp),
                    'walk_to_network_m': round(fr['walk_m'], 3)}
            out.append(info)
            self.log('B.5: opening %d is an exit (a footpath through it; the walkable surface ends within '
                     'opening_exit_u beyond it): side %s at px (%.0f, %.0f)' % (i, side, outer[0], outer[1]))
        return out

    def _finalise_kinds(self, G):
        A = G.adj()
        for n, nd in G.nodes.items():
            if nd['kind'] in ('boundary_exit',):
                continue
            if nd.get('places'):
                nd['kind'] = 'place_front'
                continue
            es = A[n]
            if any(G.edges[e]['kind'] == 'crossing' for e in es):
                nd['kind'] = 'crossing' if len(es) <= 2 else 'junction'
                if len(es) <= 2:
                    continue
            if len(es) >= 3:
                nd['kind'] = 'junction'
            elif len(es) == 1:
                nd['kind'] = 'dead_end'
            elif len(es) == 2:
                nd['kind'] = 'waypoint'

    # ------------------------------------------------------------------------------------------------
    def _square_hub(self, C, g):
        """B.6: without a roundabout island, the largest SQUARE (B.2) that at least 3 ways of G* enter."""
        best = None
        for it in C.items:
            if it['kind'] != WD.SQUARE:
                continue
            poly = it['footprint_px']
            ring = poly.exterior
            entering = 0
            entries = []
            for e, d in sorted(g.edges.items()):
                ls = LineString(d['pts'])
                if ls.crosses(ring) or (poly.buffer(1.0).contains(Point(*g.nodes[d['a']]['p'])) !=
                                        poly.buffer(1.0).contains(Point(*g.nodes[d['b']]['p']))):
                    entering += 1
            for n, nd in g.nodes.items():
                if poly.exterior.distance(Point(*nd['p'])) * self.mpp <= um(self.P, 'square_entry_u'):
                    entries.append(n)
            rec = {'id': it['id'], 'area_m2': it['area_m2'], 'ways_entering': entering, 'entry_nodes': len(entries)}
            self.hub_tested.append(dict(rec, test='square hub (B.6)',
                                        passes=entering >= self.P['square_hub_ways_min']))
            if entering >= self.P['square_hub_ways_min'] and (best is None or it['area_m2'] > best['area_m2']):
                best = dict(it)
        return best

    def _hub_from(self, g, final=False):
        """B.6: the hub on a graph (ring nodes, kind, arm terminals; the branch set on the final G*)."""
        P = self.P
        mpp = self.mpp
        isl = self.hub_island
        sq = self.hub_square
        hub = {'kind': WD.HUB_POINT}
        if isl is not None:
            c = np.array(isl['centre_px'], float)
            R = isl['R_m']
            band = (R + um(P, 'ring_band_u')) / mpp
            ring = [n for n, nd in g.nodes.items() if np.hypot(*(nd['p'] - c)) <= band]

            def ang(n):
                p = g.nodes[n]['p'] - c
                return math.degrees(math.atan2(-p[1], p[0])) % 360
            ring.sort(key=lambda n: -ang(n))  # clockwise from east
            cyc = self._encloses(g, c)
            kind = WD.HUB_RING if (len(ring) >= P['ring_min_nodes'] and cyc) else WD.HUB_ISLAND
            hub = {'kind': kind, 'centre_px': c, 'R_m': R, 'island_outline_px': isl['outline_px'],
                   'circularity': isl['circularity'], 'aspect': isl['aspect'], 'arm_runs': isl['arm_runs'],
                   'arms': isl['arms'], 'ring_nodes': ring, 'ring_angles_deg': [ang(n) for n in ring],
                   'band_px': band, 'cycle_around': cyc, 'area_m2': isl['area_m2']}
            A = g.adj()
            terms = []
            for n in ring:
                for e in A[n]:
                    pts = g.edges[e]['pts']
                    if np.any(np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1]) > band):
                        terms.append(n)
                        break
            hub['arm_terminals'] = terms
        elif sq is not None:
            poly = sq['footprint_px']
            c = np.array(poly.centroid.coords[0])
            area = sq['area_m2']
            entries = sorted(n for n, nd in g.nodes.items() if poly.exterior.distance(Point(*nd['p'])) * mpp <=
                             um(self.P, 'square_entry_u'))
            inside = sorted(n for n, nd in g.nodes.items() if poly.buffer(um(self.P, 'square_entry_u') / mpp).contains(
                Point(*nd['p'])))
            hub = {'kind': WD.HUB_SQUARE, 'centre_px': c, 'R_m': math.sqrt(area / math.pi), 'square_id': sq['id'],
                   'island_outline_px': np.array(poly.exterior.coords), 'outline_px': np.array(poly.exterior.coords),
                   'ring_nodes': inside, 'arm_terminals': entries, 'band_px': 0.0, 'area_m2': area,
                   'circularity': None, 'aspect': sq.get('aspect')}
        self.hub = hub
        if final:
            if hub['kind'] == WD.HUB_POINT:
                self._point_hub(g)
            else:
                self._branch_set(g)
        return hub

    def _point_hub(self, g):
        """B.6: without an island or a square, the junction with the highest betweenness over the shortest walks
        between the candidates' fronts and the exits; it gets no glyph."""
        terms = self._walk_terms(g)
        A = g.adj()
        cnt = collections.Counter()
        for i, a in enumerate(terms):
            dist, prev = g.dijkstra(a, self.mpp)
            for b in terms[i + 1:]:
                if b not in dist:
                    continue
                ns, es = path_nodes_edges(prev, a, b)
                for n in ns[1:-1]:
                    if len(A[n]) >= 3:
                        cnt[n] += 1
        juncs = sorted((n for n in g.nodes if len(A[n]) >= 3), key=lambda n: (-cnt[n], n))
        hub = self.hub
        if juncs:
            n0 = juncs[0]
            hub.update({'node': n0, 'centre_px': g.nodes[n0]['p'].copy(), 'betweenness': cnt[n0],
                        'ring_nodes': [n0], 'arm_terminals': [n0], 'branch_set_L4': [n0],
                        'branch_representative': n0})
        elif g.nodes:
            # no junction (an engine rule, recorded): the point hub is the node at the walk-share centre, the node the
            # most shortest walks between the fronts and the exits pass or end at (ties: nearest to the centroid of
            # G*'s nodes), so that L3 and L4 still have one place to draw from (B.6)
            share = collections.Counter()
            for i, a in enumerate(terms):
                dist, prev = g.dijkstra(a, self.mpp)
                for b in terms[i + 1:]:
                    if b not in dist:
                        continue
                    ns, es = path_nodes_edges(prev, a, b)
                    share.update(ns)
            cen = np.mean([nd['p'] for nd in g.nodes.values()], 0)
            n0 = min(sorted(g.nodes), key=lambda n: (-share[n], float(np.hypot(*(g.nodes[n]['p'] - cen))), n))
            hub.update({'node': n0, 'centre_px': g.nodes[n0]['p'].copy(), 'betweenness': share[n0],
                        'ring_nodes': [n0], 'arm_terminals': [n0], 'branch_set_L4': [n0],
                        'branch_representative': n0, 'walk_share_centre': True})
            self.warn('G* has no junction: the point hub is the node at the walk-share centre (%d of the shortest '
                      'walks between the fronts and the exits pass or end there; B.6)' % share[n0])
        else:
            hub.update({'node': None, 'ring_nodes': [], 'arm_terminals': [], 'branch_set_L4': []})
            self.warn('G* is empty: no hub, and L3 and L4 draw no line (B.6)')

    def _walk_terms(self, g):
        terms = set()
        for it in self.C.items:
            fr = it.get('front1')
            if fr is not None and it.get('front_in_gstar'):
                q = fr['stand'] if fr['walk_m'] > um(self.P, 'access_edge_min_u') else fr['point']
                terms.add(self._nearest_node(g, q))
        terms |= {n for n, nd in g.nodes.items() if nd['kind'] == 'boundary_exit'}
        return sorted(terms)

    def _encloses(self, g, c):
        lines = [LineString(d['pts']) for d in g.edges.values() if len(d['pts']) >= 2]
        if not lines:
            return False
        polys = list(polygonize(unary_union(lines)))
        pt = Point(float(c[0]), float(c[1]))
        return any(p.contains(pt) for p in polys)

    def _branch_set(self, g):
        hub = self.hub
        ring = set(hub.get('ring_nodes', []))
        exits = {n for n, nd in g.nodes.items() if nd['kind'] == 'boundary_exit'}
        parent = {n: n for n in g.nodes}

        def find(x):
            while parent[x] != x:
                parent[x] = parent[parent[x]]
                x = parent[x]
            return x
        # crossing contraction (a crossing that ends at an exit is not contracted: every road keeps its own arrow)
        for e, d in sorted(g.edges.items()):
            if d['kind'] == 'crossing' and d['a'] not in exits and d['b'] not in exits:
                parent[find(d['a'])] = find(d['b'])
        groups = collections.defaultdict(set)
        for n in g.nodes:
            groups[find(n)].add(n)
        ring_c = {find(n) for n in ring if n not in exits}
        adj = collections.defaultdict(set)
        for e, d in g.edges.items():
            a, b = find(d['a']), find(d['b'])
            if a in ring_c and b in ring_c and a != b:
                adj[a].add(b)
                adj[b].add(a)
        seen, sets = set(), []
        for r in sorted(ring_c):
            if r in seen:
                continue
            st, comp = [r], []
            seen.add(r)
            while st:
                x = st.pop()
                comp.append(x)
                for y in sorted(adj[x]):
                    if y not in seen:
                        seen.add(y)
                        st.append(y)
            sets.append(comp)
        if not sets:
            hub['branch_set_L4'] = []
            return
        best = max(sets, key=lambda s_: (sum(len(groups[x] & ring) for x in s_), -min(s_)))
        members = sorted(set().union(*[groups[x] for x in best]) - exits)
        hub['branch_set_L4'] = members
        hub['ring_sets'] = [sorted(set().union(*[groups[x] for x in s_])) for s_ in sets]
        cen = np.mean([g.nodes[n]['p'] for n in members], 0)
        hub['branch_representative'] = min(members, key=lambda n: (np.hypot(*(g.nodes[n]['p'] - cen)), n))

    def _central_test(self, g):
        """B.7: walk_share = walks through the ring band (a square: its outline) / walks through the most-walked
        junction outside it."""
        hub = self.hub
        if hub['kind'] == WD.HUB_POINT:
            hub['central'] = None
            return
        terms = self._walk_terms(g)
        c = hub['centre_px']
        if hub['kind'] == WD.HUB_SQUARE:
            area = Polygon(hub['outline_px']).buffer(um(self.P, 'square_entry_u') / self.mpp)
            in_band = {n for n, nd in g.nodes.items() if area.contains(Point(*nd['p']))}
            e_band = {e for e, d in g.edges.items() if LineString(d['pts']).intersects(area)}
        else:
            band = hub['band_px']
            in_band = {n for n, nd in g.nodes.items() if np.hypot(*(nd['p'] - c)) <= band}
            e_band = {e for e, d in g.edges.items()
                      if np.any(np.hypot(d['pts'][:, 0] - c[0], d['pts'][:, 1] - c[1]) <= band)}
        A = g.adj()
        junc = {n for n in g.nodes if len(A[n]) >= 3 and n not in in_band}
        cnt_band = 0
        cnt_j = collections.Counter()
        for i, a in enumerate(terms):
            dist, prev = g.dijkstra(a, self.mpp)
            for b in terms[i + 1:]:
                if b not in dist:
                    continue
                ns, es = path_nodes_edges(prev, a, b)
                if set(ns) & in_band or set(es) & e_band:
                    cnt_band += 1
                for n in ns:
                    if n in junc:
                        cnt_j[n] += 1
        mx = max(cnt_j.values()) if cnt_j else 0
        share = cnt_band / mx if mx > 0 else (float('inf') if cnt_band > 0 else 0.0)
        hub['walks_through_band'] = cnt_band
        hub['walks_through_top_junction'] = mx
        hub['top_junction_outside'] = (max(cnt_j, key=lambda n: (cnt_j[n], -n)) if cnt_j else None)
        hub['walk_share'] = share
        hub['central'] = bool(share >= self.P['junction_share'])

    def _nearest_node(self, g, q):
        return min(sorted(g.nodes), key=lambda n: np.hypot(*(g.nodes[n]['p'] - q)))

    def _prominence(self):
        hub = self.hub
        order = [en['id'] for en in self.Lambda]
        if hub['kind'] in HUB_GLYPH_KINDS:
            if hub.get('central'):
                order = ['hub'] + order
                hub['place_in_order'] = 'first (central)'
            else:
                W = self.P['obviousness_weights']
                la = self.norm['log_area']
                area = hub.get('area_m2') or math.pi * hub['R_m'] ** 2
                na = 0.5 if not la or la[0] == la[1] else min(1, max(0, (math.log(area) - la[0]) / (la[1] - la[0])))
                lh = self.norm['log_height']
                nh = 0.5 if not lh or lh[0] == lh[1] else min(1, max(0, (0 - lh[0]) / (lh[1] - lh[0])))
                s_h = W['area'] * na + W['height'] * nh + W['distinctness'] * 1 + W['public_use'] * \
                    (1 if hub['kind'] == WD.HUB_SQUARE else 0)
                hub['s'] = s_h
                k = 0
                while k < len(self.Lambda) and self.Lambda[k]['s'] >= s_h:
                    k += 1
                order = order[:k] + ['hub'] + order[k:]
                hub['place_in_order'] = 'by score %.3f' % s_h
        else:
            hub['place_in_order'] = 'not in the order (point hub)'
        self.prominence = order

    # ------------------------------------------------------------------------------------------------
    def _perimeter(self, p):
        """Position along the frame perimeter (clockwise from the top-left corner), in px."""
        return roads.perimeter_pos(p, self.N)

    def _perimeter_runs(self, mask):
        """Runs of a mask along the frame perimeter, as [start, end] perimeter positions."""
        return roads.perimeter_runs(mask)

    def _exits(self):
        """B.5: roads (R* ends at the frame with road surface >= 4 m along it; divided roads merged), way exits
        (boundary_exit nodes of G*) assigned to roads or footpaths; names from signs within 20 m or approval."""
        P = self.P
        mpp = self.mpp
        G = self.G
        road_runs = self._perimeter_runs(self.surf.road)
        walk_runs = self._perimeter_runs(self.surf.walkable)
        ends = []
        for n, nd in sorted(self.rstar.nodes.items()):
            if nd['kind'] != 'boundary_exit':
                continue
            t = self._perimeter(nd['p'])
            run = None
            for r in road_runs:
                if roads.in_run(t, r, self.N, um(P, 'frame_end_tolerance_u') / mpp):
                    run = r
            if run is None:
                continue
            width = (run[1] - run[0]) * mpp
            if width < um(P, 'road_exit_min_u'):
                continue
            ends.append({'rstar_node': n, 't': t, 'run': run, 'width_m': width, 'side': nd['side'], 'p': nd['p']})
        ends.sort(key=lambda e: e['t'])
        # the exits through an opening (B.5) are footpaths of their own, never at the frame
        way_exits = sorted(n for n, nd in G.nodes.items() if nd['kind'] == 'boundary_exit' and
                           nd.get('through_opening') is None)
        opening_exits = sorted(n for n, nd in G.nodes.items() if nd['kind'] == 'boundary_exit' and
                               nd.get('through_opening') is not None)
        wt = {n: self._perimeter(G.nodes[n]['p']) for n in way_exits}
        # divided roads: consecutive ends whose runs are separated by a median < median_max_u with no way exit in it
        roads_ = []
        for e in ends:
            if roads_:
                last = roads_[-1]
                if e['run'] in last['runs']:
                    last['ends'].append(e)
                    continue
                gap0, gap1 = last['runs'][-1][1], e['run'][0]
                if 0 <= (gap1 - gap0) * mpp < um(P, 'median_max_u') and not any(gap0 <= t <= gap1 for t in wt.values()):
                    last['ends'].append(e)
                    last['runs'].append(e['run'])
                    last['divided'] = True
                    continue
            roads_.append({'ends': [e], 'runs': [e['run']], 'divided': False})
        for k, r in enumerate(roads_):
            r['id'] = 'road_%d' % (k + 1)
            r['side'] = r['ends'][0]['side']
            r['t'] = float(np.mean([e['t'] for e in r['ends']]))
            r['frame_point_px'] = r['ends'][0]['p']
            r['width_m'] = float(sum((ru[1] - ru[0]) * mpp for ru in r['runs']))
            r['way_exits'] = []
            r['r_star_chain'] = self._rstar_chain(r['ends'][0]['rstar_node'])
        exits = []
        L4 = 4 * self.N     # the perimeter wraps at 4N: a run over the top-left corner starts below 0 (1.5.1)
        for n in sorted(way_exits, key=lambda n: wt[n]):
            t = wt[n]
            wrun = None
            for w in walk_runs:
                for tc in (t, t - L4, t + L4):
                    if w[0] - 3 <= tc <= w[1] + 3:
                        wrun = [w[0] + t - tc, w[1] + t - tc]
            if wrun is None:
                wrun = [t - 1, t + 1]
            best = None
            for r in roads_:
                for run0 in r['runs']:
                    # the road run's copy along the perimeter nearest to t
                    sh = min((0.0, L4, -L4), key=lambda s_: abs(0.5 * (run0[0] + run0[1]) + s_ - t))
                    run = [run0[0] + sh, run0[1] + sh]
                    gap = max(0.0, max(run[0] - wrun[1], wrun[0] - run[1]))
                    lo, hi = sorted([t, run[0] if run[0] > t else run[1]])
                    between = any(lo < tc < hi for m2, t2 in wt.items() if m2 != n for tc in (t2, t2 - L4, t2 + L4))
                    if between:
                        continue
                    key = (gap, abs(0.5 * (run[0] + run[1]) - t))
                    if best is None or key < best[0]:
                        best = (key, r)
            ex = {'node': n, 'side': self.net.frame_side(G.nodes[n]['p']), 't': t, 'walk_run': wrun}
            if best is not None and best[0][0] * mpp <= um(P, 'exit_adjoin_u'):
                ex['road'] = best[1]['id']
                ex['assign'] = 'adjoins'
            elif best is not None and best[0][0] * mpp <= um(P, 'sidewalk_band_u'):
                ex['road'] = best[1]['id']
                ex['assign'] = 'within %.0f m' % um(P, 'sidewalk_band_u')
            else:
                ex['road'] = None
                ex['assign'] = 'footpath'
            ex['kind'] = WD.EXIT_ROAD if ex['road'] else WD.EXIT_FOOTPATH
            exits.append(ex)
            if ex['road']:
                for r in roads_:
                    if r['id'] == ex['road']:
                        r['way_exits'].append(n)
        # B.5 (1.5.1): a run of open ground along the frame (a plaza's frame portal) that no road takes is a portal of
        # G*, not a footpath: no arrow, unless it is the only way out on that side (then the longest run stays a
        # footpath); recorded in the spec's frame_portals
        self.frame_portals = []
        open_runs = [ex for ex in exits if ex['road'] is None and G.nodes[ex['node']].get('portal_kind') == 'frame']

        def run_len(ex):
            r = G.nodes[ex['node']].get('run_px') or [0, 0]
            return r[1] - r[0] + 1
        for side in ('N', 'E', 'S', 'W'):
            lst = [ex for ex in open_runs if ex['side'] == side]
            if not lst:
                continue
            others = [ex for ex in exits if ex['side'] == side and ex not in open_runs] + \
                [r for r in roads_ if r['side'] == side]
            keep = None
            if not others:
                keep = min(lst, key=lambda ex: (-run_len(ex), ex['t']))
                keep['assign'] = 'footpath (open ground along the frame, the only way out on the %s side)' % side
            for ex in lst:
                if ex is keep:
                    continue
                G.nodes[ex['node']]['kind'] = 'portal'
                self.frame_portals.append({'node': ex['node'], 'side': side, 'run_m': round(run_len(ex) * mpp, 1),
                                           'why': 'a run of open ground along the frame: a portal of G*, not a '
                                                  'footpath (B.5): no arrow'})
            if len(lst) > (1 if keep is not None else 0):
                self.log('B.5: %d run(s) of open ground along the %s side are portals of G*, not footpaths (no arrow)%s'
                         % (len(lst) - (1 if keep is not None else 0), side,
                            '; the longest stays a footpath, the only way out on that side' if keep is not None else ''))
        exits = [ex for ex in exits if G.nodes[ex['node']]['kind'] == 'boundary_exit']
        for n in opening_exits:
            nd = G.nodes[n]
            exits.append({'node': n, 'side': nd['side'], 't': self._perimeter(nd['p']), 'walk_run': None,
                          'road': None, 'assign': WD.EXIT_THROUGH_OPENING, 'kind': WD.EXIT_FOOTPATH,
                          'through_opening': int(nd['through_opening'])})
        self.roads = roads_
        self.exits = exits
        signs = (self.inp.signs or {}).get('signs') or []

        def sign_at(p):
            best = None
            for sg in signs:
                if 'xy' not in sg or not sg.get('text'):
                    continue
                uv = self.inp.nav_to_pix(np.array([sg['xy']], float))[0]
                d = np.hypot(*(uv - p)) * mpp
                if d <= um(self.P, 'sign_radius_u') and (best is None or d < best[0]):
                    best = (d, sg['text'])
            return best[1] if best else None
        for ex in exits:
            nm = sign_at(G.nodes[ex['node']]['p'])
            ex['name'], ex['name_source'] = nm, 'signs.json' if nm else None
            if nm is None and ex.get('through_opening') is not None:
                # B.5: an opening's exit is named by the opening's asset words (G.2: a proper name only from what a
                # visitor could read: the display name of the opening's object) or a sign
                dn = self._opening_display_name(G.nodes[ex['node']]['p'])
                if dn:
                    ex['name'], ex['name_source'] = dn, 'display_name'
        # a road without a way exit is an exit at its own end on the frame (B.5): named like any exit
        for r in roads_:
            nm = sign_at(np.asarray(r['frame_point_px'], float)) if not r['way_exits'] else None
            r['name'], r['name_source'] = nm, 'signs.json' if nm else None

    def _opening_display_name(self, p):
        """The display name of the object of role opening whose footprint lies nearest to p (within 1 u)."""
        best = None
        for o in self.inp.objects:
            if self.surf.role_of_id.get(int(o['type_id'])) != RL.OPENING or not o.get('display_name'):
                continue
            cx, cy, _ = o['bbox_centre']
            ex, ey, _ = o['bbox_extent']
            from .util import box_corners
            fp = Polygon(self.inp.cap_to_pix(np.array(box_corners(cx, cy, ex, ey, o['bbox_rotation'][1]), float)))
            d = fp.distance(Point(*p)) * self.mpp
            if d <= um(self.P, 'touch_u') and (best is None or d < best[0]):
                best = (d, o['display_name'])
        return best[1] if best else None

    def _rstar_chain(self, n0):
        """The R* edges from a frame end inward to the first junction (the road's chain of R*)."""
        R = self.rstar
        A = R.adj()
        out = []
        cur, prev = n0, None
        while True:
            es = [e for e in A[cur] if e != prev]
            if not es:
                break
            e = es[0]
            out.append(e)
            prev = e
            cur = R.other(e, cur)
            if len(A[cur]) != 2:
                break
        return out

    # ------------------------------------------------------------------------------------------------
    def _names(self):
        """Hub name, area name (B.7) and the label table (B.4), with the approval applied (1.3)."""
        hub = self.hub
        appr = (self.inp.approval or {}).get('names') or {}
        if hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND):
            hub['name'], hub['name_source'] = WD.HUB_WORD_ISLAND, 'kind_word (roundabout island, B.7)'
        elif hub['kind'] == WD.HUB_SQUARE:
            sq_name = self._sign_name([{'footprint_px': Polygon(hub['outline_px'])}])
            if sq_name:
                hub['name'], hub['name_source'] = sq_name, 'signs.json'
            else:
                hub['name'], hub['name_source'] = WD.HUB_WORD_SQUARE, 'kind_word (square hub, B.7)'
        else:
            hub['name'], hub['name_source'] = None, None
        self.approval_applied, self.approval_unused = [], []

        def unused(key, why):
            self.approval_unused.append({'key': key, 'why': why})
            self.warn('approval.json name key %r: %s; not applied (1.3: a key is hub, area, an env_objects id, a '
                      'landmark id or xy:<x>,<y>)' % (key, why))

        def apply(key, thing, kind, nm):
            if any(a['thing'] == thing.get('id', thing.get('node')) for a in self.approval_applied):
                self.warn('approval.json names %s twice; key %r replaces the earlier name' % (
                    thing.get('id', thing.get('node')), key))
            thing['name'], thing['name_source'] = nm, 'approval.json'
            self.approval_applied.append({'key': key, 'thing': thing.get('id', thing.get('node')), 'kind': kind,
                                          'name': nm})
        if 'hub' in appr:
            if hub['kind'] != WD.HUB_POINT:
                hub['name'], hub['name_source'] = appr['hub'], 'approval.json'
                self.approval_applied.append({'key': 'hub', 'thing': 'hub', 'kind': 'hub', 'name': appr['hub']})
            else:
                unused('hub', 'a point hub has no name (B.7)')
        # 1.3: an env_objects id (of a landmark's objects), then a landmark id of the spec or the id of an area that is
        # not a landmark, then xy:<x>,<y> in navigation metres (the nearest landmark, named area or exit)
        lam_ids = {en['id']: en for en in self.Lambda}
        areas_ = {en['id']: en for en in self.entries if en['kind'] in WD.AREA_KINDS and en['id'] not in lam_ids}
        obj_of = {}
        for en in self.Lambda:
            for m in en['members']:
                for o in self.C.items[m].get('objects', []):
                    obj_of.setdefault(str(o), en)
        env_ids = {str(o['id']) for o in self.inp.objects}
        keys = sorted(k for k in appr if k not in ('hub', 'area') and not str(k).startswith('xy:'))
        for key in [k for k in keys if k in obj_of and k not in lam_ids]:
            apply(key, obj_of[key], 'landmark', appr[key])
        for key in keys:
            if key in lam_ids:
                apply(key, lam_ids[key], 'landmark', appr[key])
            elif key in areas_:
                apply(key, areas_[key], 'area', appr[key])
            elif key not in obj_of:
                unused(key, 'an env_objects id of no landmark' if key in env_ids else
                       'neither an env_objects id nor a landmark or area id of the spec')
        for key, nm in sorted(appr.items()):
            if not str(key).startswith('xy:'):
                continue
            try:
                xy = [float(v) for v in key[3:].split(',')]
                assert len(xy) == 2
            except (ValueError, AssertionError):
                unused(key, 'not xy:<x>,<y>')
                continue
            q = self.inp.nav_to_pix(np.array([xy], float))[0]
            cands = []
            for en in self.Lambda:
                d = min(self.C.items[m]['footprint_px'].distance(Point(*q)) for m in en['members'])
                cands.append((float(d), 0, en['id'], 'landmark', en))
            for en in areas_.values():
                if en.get('name'):
                    d = min(self.C.items[m]['footprint_px'].distance(Point(*q)) for m in en['members'])
                    cands.append((float(d), 1, en['id'], 'area', en))
            for ex in self.exits:
                d = float(np.hypot(*(self.G.nodes[ex['node']]['p'] - q)))
                cands.append((d, 2, str(ex['node']), 'exit', ex))
            for r in self.roads:
                if not r['way_exits']:
                    d = float(np.hypot(*(np.asarray(r['frame_point_px'], float) - q)))
                    cands.append((d, 2, r['id'], 'exit', r))
            if not cands:
                unused(key, 'no landmark, named area or exit')
                continue
            best = min(cands, key=lambda c: c[:3])
            apply(key, best[4], best[3], nm)
        if 'area' in appr:
            self.area_name = {'text': appr['area'], 'source': 'approval.json'}
        elif self.prominence and self.prominence[0] == 'hub' and hub.get('name'):
            self.area_name = {'text': WD.AREA_NAME % hub['name'], 'source': 'hub name (B.7)'}
        elif self.Lambda:
            first = next(en for en in self.Lambda if en['id'] == [k for k in self.prominence if k != 'hub'][0])
            self.area_name = {'text': WD.AREA_NAME % first['name'], 'source': 'first landmark name (B.7)'}
        else:
            self.area_name = {'text': None, 'source': None}
        # label table (B.4)
        table = {}
        cps = [en for en in self.Lambda if en['kind'] == WD.CAR_PARK]
        for en in self.Lambda:
            L1 = en['name']
            L3, L4 = self._short_labels(en, len(cps))
            table[en['id']] = {'L0': L1, 'L1': L1, 'L2': L1, 'L3': L3, 'L4': L4}
        # uniqueness: when a shortening makes two labels equal, both keep the longer form of their own chain
        for lev, prev in (('L3', 'L2'), ('L4', 'L3')):
            changed = True
            while changed:
                changed = False
                seen = collections.defaultdict(list)
                for k, v in sorted(table.items()):
                    seen[v[lev].lower()].append(k)
                for txt, ks in sorted(seen.items()):
                    clash = len(ks) + (1 if hub.get('name') and hub['name'].lower() == txt else 0)
                    if clash >= 2:
                        for k in ks:
                            if table[k][lev] != table[k][prev]:
                                table[k][lev] = table[k][prev]
                                changed = True
        # 2.2 / I9: along the prominence order the label class never gets richer
        chain = {en['id']: [en['name']] + list(self._short_labels(en, len(cps))) for en in self.Lambda}
        order = [k for k in self.prominence if k in table]

        def matches(k, lev):
            return [i for i, x in enumerate(chain[k]) if x == table[k][lev]] or [0]

        def assign(lev):
            """The label class of each label along the order: the richest class its text is that is no richer than
            the class before it (a text can be several classes at once: "Sculptures" is a full name and a head noun).
            Returns (assignment, None) or (partial assignment, (first key that must be richer, its poorest class))."""
            prev, out = 0, {}
            for k in order:
                ms = matches(k, lev)
                ok = [m for m in ms if m >= prev]
                if not ok:
                    return out, (k, max(ms))
                out[k] = prev = min(ok)
            return out, None
        self.label_class_raised = []
        self.label_class = {}
        for lev in ('L3', 'L4'):
            for _round in range(4 * len(order) + 4):
                got, bad = assign(lev)
                if bad is None:
                    break
                kb, m = bad
                for k in order:
                    if k == kb:
                        break
                    if got[k] > m and table[k][lev] != chain[k][m]:
                        self.label_class_raised.append({'level': lev, 'id': k, 'from': table[k][lev],
                                                        'to': chain[k][m], 'because': kb})
                        table[k][lev] = chain[k][m]
        for k in order:
            # nesting (I8): an L4 label is a shortening of the L3 label; when it is richer, L3 shows it too
            if max(matches(k, 'L4')) < min(matches(k, 'L3')):
                table[k]['L3'] = table[k]['L4']
        self.label_class['L3'] = assign('L3')[0]
        self.label_class['L4'] = assign('L4')[0]
        self.label_chain = chain
        for en in self.Lambda:
            en['labels'] = table[en['id']]
        hub['labels'] = {lv: hub.get('name') for lv in ('L0', 'L1', 'L2', 'L3', 'L4')}
        self.label_table = table

    def _proper_name(self, en):
        """The proper name inside a thing's name (B.4): the display name or sign text the name was made from (B.3
        appends the kind after it, except for a building), or an approved name without trailing kind words; "building"
        dropped. None for a name made of kind words."""
        if en.get('name_source') not in ('display_name', 'approval.json', 'signs.json'):
            return None
        ws = en['name'].split()
        kw = en['kind'].split()
        if len(ws) > len(kw) and [w.lower() for w in ws[-len(kw):]] == [w.lower() for w in kw]:
            ws = ws[:-len(kw)]
        return ' '.join([w for w in ws if w.lower() != WD.BUILDING] or ws)

    def _short_labels(self, en, n_carparks):
        """B.4 by kind, whatever the name's source: L3 = at most three words, the head noun plus the one attribute
        that distinguishes it (the proper name when there is one, at most two words of it beside a head noun); "P" for
        a car park ("P" alone only when the area has one car park, else "<attribute> P"); one word for an area; a
        building with a proper name is that name without "building". L4 = one or two words: the proper name or the
        head noun only ("P" for a car park, the area's word for an area). 1.6.3: a cut of a name never ends on a
        preposition or an article (`label_stop_words`): the whole phrase is dropped (`words.cut_words`)."""
        kind = en['kind']
        name = en['name']
        words = name.split()
        stop = self.P['label_stop_words']
        proper = self._proper_name(en)
        if proper is not None:
            pw = proper.split()

            def cut(n):
                return WD.cut_words(pw, n, stop)
            if kind == WD.CAR_PARK:
                if n_carparks <= 1:
                    return WD.P_MARK, WD.P_MARK
                return cap('%s %s' % (' '.join(cut(2)), WD.P_MARK)), WD.P_MARK
            if kind in WD.AREA_KINDS:
                return cap(kind.split()[-1]), cap(kind.split()[-1])
            if kind == WD.BUILDING:
                return cap(' '.join(cut(3))), cap(' '.join(cut(2)))
            head = WD.plural(WD.head_noun(kind)).split()[-1] if en['group'] else WD.head_noun(kind)
            return cap(' '.join(cut(2) + [head])), cap(' '.join(cut(2)))
        if kind == WD.CAR_PARK:
            if n_carparks <= 1:
                return WD.P_MARK, WD.P_MARK
            attr = words[0].lower() if len(words) > 2 else None
            L3 = cap('%s %s' % (attr, WD.P_MARK)) if attr else WD.P_MARK
            return L3, WD.P_MARK
        if kind in WD.AREA_KINDS:
            return cap(kind.split()[-1]), cap(kind.split()[-1])
        if en['group']:
            head = WD.plural(WD.head_noun(kind)).split()[-1]
            attr = words[:-len(kind.split())][-1:] if len(words) > len(kind.split()) else []
            if attr and attr[-1].lower() in {w.lower() for w in stop}:
                attr = []
            L3 = cap(' '.join(attr + [head]))
            return L3, cap(head)
        head = WD.head_noun(kind)
        if len(words) >= 2:
            L3 = cap(' '.join(words[:-len(kind.split())][-1:] + [head]))
        else:
            L3 = cap(head)
        return L3, cap(head)

    # ------------------------------------------------------------------------------------------------
    def _areas(self):
        """Named ground areas (lawns, squares, yards, water) that are not landmarks: drawn as areas (4.2)."""
        lam_ids = {en['id'] for en in self.Lambda}
        out = []
        for en in self.entries:
            if en['kind'] not in WD.AREA_KINDS:
                continue
            rep = self.C.items[en['rep']]
            out.append({'id': en['id'], 'kind': en['kind'], 'footprint_px': rep['footprint_px'],
                        'name': en['name'], 'name_source': en['name_source'], 'landmark': en['id'] in lam_ids,
                        'area_m2': en['area_m2'], 'obviousness': en['s'], 'eligible': en['eligible']})
        out.sort(key=lambda a: (-a['area_m2'], a['id']))
        self.areas = out

    def _context(self):
        """Context things: buildings not in Lambda, car parks not in Lambda, trees (G.1 vegetation objects >= 3 m)."""
        lam_members = {m for en in self.Lambda for m in en['members']}
        self.context_buildings = [it for i, it in enumerate(self.C.items) if it['kind'] == WD.BUILDING
                                  and i not in lam_members]
        self.context_carparks = [it for i, it in enumerate(self.C.items) if it['kind'] == WD.CAR_PARK
                                 and i not in lam_members]
        self.context_points = [it for i, it in enumerate(self.C.items) if it['kind'] in WD.POINT_KINDS
                               and i not in lam_members]
        trees = []
        inp = self.inp
        N = self.N
        for o in inp.objects:
            role = self.surf.role_of_id.get(int(o['type_id']), RL.OCCLUDER)
            if role != RL.VEGETATION:
                continue
            cx, cy, cz = o['bbox_centre']
            ex, ey, ez = o['bbox_extent']
            h = cz + ez - inp.ground_at_capture(cx, cy)
            if h < um(self.P, 'tree_min_height_u'):
                continue
            u, v = inp.cap_to_pix([[cx, cy]])[0]
            if not (-0.5 <= u <= N - 0.5 and -0.5 <= v <= N - 0.5):
                continue
            trees.append({'id': str(o['id']), 'p': np.array([u, v]), 'r_px': max(ex, ey) / inp.mpp, 'height_m': h})
        trees.sort(key=lambda t: (t['p'][1], t['p'][0], t['id']))
        self.trees = trees
