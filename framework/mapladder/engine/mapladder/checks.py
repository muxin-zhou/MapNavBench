"""The checks of 5.2, computed from a level's drawn record."""
import collections
import itertools
import math

import numpy as np
from shapely.geometry import LineString, Point
from shapely.ops import unary_union

from . import exitwords as EW
from . import words as WD
from .record import legend_names
from .util import polyline_length, resample_polyline, turn_deg


def _res(ok, **kw):
    d = {'pass': bool(ok)}
    d.update(kw)
    return d


def _na(note):
    """A check that does not apply at this level (5.2): it holds (never flags the map) and is shown as n/a."""
    return _res(True, na=True, note=note)


def status_word(v, fail='FAIL'):
    """How a check result is written in the records: pass, FAIL or n/a."""
    return 'n/a' if v.get('na') else ('pass' if v['pass'] else fail)


def bearing(p, q):
    return math.degrees(math.atan2(-(q[1] - p[1]), q[0] - p[0])) % 360


def start_dir(pts, from_start, L):
    pts = np.asarray(pts, float)
    if not from_start:
        pts = pts[::-1]
    seg = np.hypot(*(pts[1:] - pts[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = min(L, cum[-1])
    q = np.array([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])
    return bearing(pts[0], q)


def cyclic_order(angles):
    idx = sorted(range(len(angles)), key=lambda i: angles[i])
    return idx


def same_cyclic_ties(page, true, tie_deg):
    """1.8.1: the ways round a junction leave it on the page in their true cyclic order, ways whose true directions
    lie within tie_deg of each other (consecutive in the true order) counting as one (either order holds: two ways
    that truly leave together have no order to keep)."""
    n = len(true)
    if n < 3:
        return True
    to = sorted(range(n), key=lambda i: true[i])
    grp = [0] * n
    g = 0
    for j in range(1, n):
        if (true[to[j]] - true[to[j - 1]]) % 360.0 >= tie_deg:
            g += 1
        grp[to[j]] = g
    if g > 0 and (true[to[0]] - true[to[-1]]) % 360.0 < tie_deg:
        # the last group closes the circle onto the first
        for j in range(n):
            if grp[j] == g:
                grp[j] = 0
        g -= 1
    k = g + 1
    if k < 3:
        return True
    po = sorted(range(n), key=lambda i: page[i])
    seq = [grp[i] for i in po]
    runs = [x for j, x in enumerate(seq) if j == 0 or x != seq[j - 1]]
    if len(runs) > 1 and runs[0] == runs[-1]:
        runs = runs[:-1]
    if len(runs) != k or len(set(runs)) != k:
        return False
    r0 = runs.index(0)
    runs = runs[r0:] + runs[:r0]
    return runs == list(range(k))


def same_cyclic(a, b):
    if len(a) != len(b):
        return False
    if not a:
        return True
    k = b.index(a[0]) if a[0] in b else -1
    if k < 0:
        return False
    return a == b[k:] + b[:k]


# ------------------------------------------------------------------------------------------------


def _draws_ways(rec, lv):
    """1.8.0: an L0 drawn as L1 over the real view (L0_form = l1_over_real) draws every way of G*."""
    return lv != 'L0' or bool(rec.extra.get('draws_ways'))


def I1(world, rec, lv, P):
    """Drawn path graph a subgraph (L0-L2; 1.8.0 L3) or a minor (L4) of G*."""
    G = world.G
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    bad = []
    if lv in ('L0', 'L1', 'L2') or rec.extra.get('subgraph'):
        drawn_nodes = set(rec.nodes)
        bsets = {}
        place = {}
        for e in rec.edges:
            ch = e['gstar_edges']
            # the chain must connect u to v through dropped degree-2 nodes
            cur = e['u']
            if cur in bsets and ch:
                d0 = G.edges.get(ch[0])
                cur = next((m for m in (d0['a'], d0['b']) if place.get(m) == e['u']), cur) if d0 else cur
            ok = True
            for k, x in enumerate(ch):
                d = G.edges.get(x)
                if d is None:
                    ok = False
                    break
                if d['a'] == cur:
                    cur = d['b']
                elif d['b'] == cur:
                    cur = d['a']
                else:
                    ok = False
                    break
                if k < len(ch) - 1 and (cur in drawn_nodes or cur in place):
                    ok = False
                    break
            if not ok or (cur != e['v'] and place.get(cur) != e['v']):
                bad.append(e['id'])
        return _res(not bad, edges=len(rec.edges), bad=bad)
    # L3 and L4: the minor check (5.2; L3 draws a plaza as one place and contracts its access stubs, 4.2): branch sets
    # disjoint and connected (the hub's too), every connection a G* path between its two branch sets whose interior
    # avoids every branch set, no G* edge used twice
    L4 = rec.extra['minor']
    bsets = L4['branch_sets']
    nid = world.nid
    allm = [n for p in bsets for n in bsets[p]]
    if len(allm) != len(set(allm)):
        bad.append('branch sets not disjoint')
    adj = G.adj()
    for p, ms in sorted(bsets.items()):
        ms = set(ms)
        seen = {min(ms)}
        st = list(seen)
        while st:
            x = st.pop()
            for e in adj[x]:
                y = G.other(e, x)
                if y in ms and y not in seen:
                    seen.add(y)
                    st.append(y)
        if seen != ms:
            bad.append('branch set of %s not connected' % nid[p])
    used = []
    owner = {n: p for p in bsets for n in bsets[p]}
    for c in L4['connections']:
        used += c['edges']
        ns = c['nodes']
        tag = '%s-%s' % (nid[c['u']], nid[c['v']])
        path_ok = len(ns) == len(c['edges']) + 1 and all(
            {G.edges[x]['a'], G.edges[x]['b']} == {ns[i], ns[i + 1]} for i, x in enumerate(c['edges'])
            if x in G.edges) and all(x in G.edges for x in c['edges'])
        if not path_ok:
            bad.append('connection %s is not a G* path' % tag)
        ends = {owner.get(ns[0]), owner.get(ns[-1])} if ns else set()
        if ends != {c['u'], c['v']}:
            bad.append('connection %s does not join its two branch sets' % tag)
        for n in ns[1:-1]:
            if n in owner:
                bad.append('connection %s passes branch set of %s' % (tag, nid[owner[n]]))
    if len(used) != len(set(used)):
        bad.append('a G* edge used twice')
    return _res(not bad, bad=bad, branch_sets=len(bsets), connections=len(L4['connections']))


def I2(world, rec, lv, P):
    """At every drawn junction (degree >= 3) the cyclic order of its drawn edges equals the true order."""
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    G = world.G
    deg = {}
    for e in rec.edges:
        deg.setdefault(e['u'], []).append((e, True))
        deg.setdefault(e['v'], []).append((e, False))
    bad = []
    detail = []
    nj = 0
    for n, lst in deg.items():
        if len(lst) < 3:
            continue
        nj += 1
        bs = (rec.extra.get('minor') or {}).get('branch_sets', {}).get(n) if lv in ('L3', 'L4') else None
        if bs and len(bs) > 1:
            # a contracted place (the hub, a junction cluster): the order of its lines around the place, measured from
            # the place's centre to each line where it leaves the place (on the page) and its chain (in the world)
            pa, ta = _around_place(world, rec, n, bs, lst, P['I2_first_px'])
            if not same_cyclic_ties(pa, ta, P['I2_tie_deg']):
                bad.append(str(n))
                detail.append('%s (place): %s' % (n, ', '.join('%s page %.0f true %.0f' % (e['id'], a, b)
                                                               for (e, _), a, b in zip(lst, pa, ta))))
            continue
        # 1.8.1: each line and each chain read from the end at this junction, whichever way it was stored (a line
        # and chain stored from their other end were read from there: the direction at the other junction, a false
        # failure where it differs)
        cp_n = np.asarray(rec.nodes[n], float) if rec.nodes.get(n) is not None else None
        pa = []
        for e, fs in lst:
            pl = np.asarray(e['polyline'], float)
            if cp_n is not None and e['u'] != e['v']:
                fs_p = np.hypot(*(pl[0] - cp_n)) <= np.hypot(*(pl[-1] - cp_n))
            else:
                fs_p = fs
            pa.append(start_dir(pl, fs_p, P['I2_first_px'] / rec.k))
        ta = []
        for e, fs in lst:
            pts = e.get('true_pts')
            if pts is None:
                pts = G.edges[e['gstar_edges'][0]]['pts'] if len(e['gstar_edges']) == 1 else \
                    np.vstack([G.edges[x]['pts'] for x in e['gstar_edges']])
            pts = np.asarray(pts, float)
            pn = np.asarray(G.nodes[n]['p'], float)
            if e['u'] != e['v']:
                if np.hypot(*(pts[0] - pn)) > np.hypot(*(pts[-1] - pn)):
                    pts = pts[::-1]
            elif not fs:
                pts = pts[::-1]
            ta.append(start_dir(pts, True, P['I2_first_px'] / max(rec.extra.get('px_per_capture', 1.0), 1e-6)))
        if not same_cyclic_ties(pa, ta, P['I2_tie_deg']):
            bad.append(str(n))
            detail.append('%s: %s' % (n, ', '.join('%s page %.0f true %.0f' % (e['id'], a, b)
                                                   for (e, _), a, b in zip(lst, pa, ta))))
    return _res(not bad, junctions=nj, bad=bad, bad_detail=detail[:12])



def front_group(polys, front_p, gap_px):
    """1.8.1 (clean round): the pieces of a landmark's footprint its mark stands for: every piece, but when the pieces
    lie apart in groups (pieces closer than gap_px, outline to outline, are one group) only the group nearest its front
    (its walkway end), as the arrival zone takes it. Returns (the polygons kept, the indices of the pieces kept in the
    order of polys' pieces, or None when every piece is kept)."""
    pieces = [q for g in polys for q in getattr(g, 'geoms', [g]) if q is not None and not q.is_empty]
    if len(pieces) < 2 or front_p is None:
        return list(polys), None
    par = list(range(len(pieces)))

    def find(i):
        while par[i] != i:
            par[i] = par[par[i]]
            i = par[i]
        return i
    for i in range(len(pieces)):
        for j in range(i + 1, len(pieces)):
            if pieces[i].distance(pieces[j]) < gap_px:
                par[find(i)] = find(j)
    groups = {}
    for i in range(len(pieces)):
        groups.setdefault(find(i), []).append(i)
    if len(groups) < 2:
        return list(polys), None
    fp = Point(float(front_p[0]), float(front_p[1]))
    best = min(groups.values(), key=lambda g_: (min(pieces[i].distance(fp) for i in g_), g_))
    return [pieces[i] for i in best], sorted(best)


def _own_place(rec, n):
    if n is None:
        return None
    if n in rec.nodes:
        return n
    for p, ms in ((rec.extra.get('minor') or {}).get('branch_sets') or {}).items():
        if n in ms and p in rec.nodes:
            return p
    return None


def way_cover_info(world, rec, en):
    """1.8.1 (I32): the drawn ways a mark of landmark `en` may not cover: each drawn way whose true chain does not
    cross the thing's footprint, as (its page line, 'u' or 'v' when it is the one way that ends at the mark's own place
    (its front's drawn place): the way that leads to it, whose end there it may cover, else None)."""
    from shapely.geometry import LineString
    items = world.C.items                      # a list (by item index) or a dict
    fps = []
    for m in en.get('members') or []:
        try:
            fps.append(items[m]['footprint_px'])
        except (KeyError, IndexError, TypeError):
            pass
    fp = unary_union([g for g in fps if g is not None and not g.is_empty]) if fps else None
    own = _own_place(rec, en.get('front_node_int'))
    deg = sum((e['u'] == own) + (e['v'] == own) for e in rec.edges) if own is not None else 0
    out = []
    for e in rec.edges:
        tp = e.get('true_pts')
        if fp is not None and tp is not None and len(tp) >= 2 and LineString(np.asarray(tp, float)).intersects(fp):
            continue
        Q = np.asarray(e['polyline'], float)
        if len(Q) < 2:
            continue
        end = None
        if deg == 1:
            end = 'u' if e['u'] == own else ('v' if e['v'] == own else None)
        out.append((LineString(Q), end))
    return out


def _cut_own_end(line, g, at_start):
    from shapely.geometry import LineString
    from shapely.ops import substring
    if not at_start:
        line = LineString(list(line.coords)[::-1])
    if not g.buffer(3.0).contains(Point(*line.coords[0])):
        return line
    b = line.intersection(g.boundary)
    # 1.8.1 (clean round, Gemini g5 F3): the line meets the border in points, or (running along it: collinear) in
    # stretches; each is read by its points (a stretch by its ends), never projected whole (GEOSException)
    import shapely
    ds = sorted(line.project(Point(*xy)) for xy in shapely.get_coordinates(b)) if not b.is_empty else []
    ds = [d for d in ds if d > 1.0]
    s_ = ds[0] if ds else line.length
    return substring(line, s_, line.length) if s_ < line.length else LineString()


def cover_length(g, info, inset):
    """1.8.1 (I32): the length of the drawn ways of `info` (way_cover_info) under the mark g, inside it less inset;
    the end of the way that leads to it is not counted up to where that way first leaves the mark."""
    inner = g.buffer(-inset)
    if inner.is_empty:
        return 0.0
    tot = 0.0
    for ln, end in info:
        if not ln.intersects(inner):
            continue
        if end is not None:
            ln = _cut_own_end(ln, g, end == 'u')
            if ln.is_empty:
                continue
        tot += ln.intersection(inner).length
    return tot


def I32(world, rec, lv, P):
    """1.8.1 (clean round): no landmark's mark covers a drawn way where the world puts no way across the thing: the
    drawn ways under a mark (inside it less I32_inset_px) whose true chain does not cross its footprint come to at most
    I32_max_cover_px, the end of the one way that leads to a mark at a dead end not counted. A mark over a junction its
    ways pass hides the route. Blocking: the layout search never takes an attempt that fails it."""
    if lv == 'L0' or not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    lim, inset = float(P['I32_max_cover_px']), float(P['I32_inset_px'])
    bad, rows, worst, n = [], [], 0.0, 0
    for en in world.Lambda:
        g = rec.glyphs.get(en['id'])
        if g is None or g.is_empty:
            continue
        n += 1
        c = cover_length(g, way_cover_info(world, rec, en), inset)
        worst = max(worst, c)
        if c > 0.5:
            rows.append('%s covers %.0f px' % (en['id'], c))
        if c > lim:
            bad.append(en['id'])
    return _res(not bad, marks=n, limit_px=lim, worst_px=round(worst, 1), bad=bad, rows=rows,
                bad_detail=['%s covers a way' % b for b in bad])

# 1.8.1 (clean round): the drawn items that are marks of a thing (the marks file's: a box, a model, a lot, an icon, an
# area's or a room's outline, L2's numbered marker)
MARK_ITEMS = ('landmark', 'icon', 'lot', 'area', 'building', 'plaza_outline', 'marker')


def _things(world):
    """{item source: (the landmark's entry, the member's index or None)}: a drawn item names a landmark (Lambda, the
    area spec's landmarks: the marks file's) by its id, or (L2's icons, L3's zigzags) by the id of the member it stands
    for. Context buildings and areas that are no landmark make no mark."""
    out = {}
    for en in world.Lambda:
        for m in en.get('members') or []:
            mid = world.C.items[m].get('id') if isinstance(world.C.items[m], dict) else None
            if isinstance(mid, str) and mid != en['id']:
                out.setdefault(mid, (en, m))
        out[en['id']] = (en, None)
    return out


def _pieces(g):
    return [q for q in getattr(g, 'geoms', [g]) if q is not None and not q.is_empty]


def holds_thing(room_poly, F, share):
    """1.8.1 (I34): a room (or square, or the hub's island) holds a thing when at least `share` of the thing's footprint
    `F` lies in it (I34_own_share; both capture px): the thing's mark then keeps to the room."""
    if F is None or F.is_empty or room_poly is None or room_poly.is_empty or F.area <= 0:
        return False
    return F.intersection(room_poly).area >= share * F.area


def mark_footprint(world, P, lv, en, member=None):
    """The world footprint (capture px) a mark of `en` stands for: its member's, or every member's; at L2 to L4 (1.8.1)
    the group of pieces at its front when they lie apart (front_group); L0 and L1 draw every piece."""
    polys = [world.C.items[m]['footprint_px'] for m in ([member] if member is not None else en.get('members') or [])]
    polys = [g for g in polys if g is not None]
    front = en.get('front_node_int')
    if member is None and lv in ('L2', 'L3', 'L4') and front in world.G.nodes:
        polys = front_group(polys, world.G.nodes[front]['p'], float(P['mark_group_gap_m']) / world.mpp)[0]
    return unary_union([q.buffer(0) for g in polys for q in _pieces(g)]) if polys else None


def mark_group(world, P, lv, en):
    """1.8.1 (clean round): a mark at L2 to L4 of a footprint whose pieces lie apart in groups stands for the group at
    its front (front_group): (the group's centre (capture px), its area m2), the centre its placement, side and
    relations read (I3, I11, I34) and the area its size order (I10) reads; None when the mark stands for every piece."""
    front = en.get('front_node_int')
    if lv not in ('L2', 'L3', 'L4') or front not in world.G.nodes or len(en.get('members') or []) == 0:
        return None
    polys = [world.C.items[m]['footprint_px'] for m in en['members']]
    keep, idx = front_group([g for g in polys if g is not None], world.G.nodes[front]['p'],
                            float(P['mark_group_gap_m']) / world.mpp)
    if idx is None:
        return None
    u = unary_union([q.buffer(0) for q in keep])
    return np.asarray(u.centroid.coords[0], float), float(u.area) * world.mpp ** 2


def level_marks(world, rec, lv):
    """1.8.1 (I33): every mark of a thing the level draws, as the marks file has it: (thing id, item source, item kind,
    its page polygon inside the body)."""
    from shapely.geometry import Polygon, box
    q = rec.extra.get('body_quad')
    body = Polygon(q).buffer(0) if q else (box(*rec.body) if rec.body else None)
    things = _things(world)
    out = []
    for it in rec.items:
        src = it.get('source')
        g = it.get('poly')
        if it['kind'] not in MARK_ITEMS or not isinstance(src, str) or src not in things or g is None or g.is_empty:
            continue
        g = g if g.is_valid else g.buffer(0)
        if body is not None:
            g = g.intersection(body)
        if g.is_empty or g.area <= 0:
            continue
        out.append((things[src][0]['id'], src, it['kind'], g))
    return out


def marks_apart_pairs(world, rec, lv, P):
    """1.8.1 (clean round, I33): the pairs of marks of two different things that overlap on the page by more than
    I33_max_page_share of the smaller mark while the footprints they stand for do not overlap in the world (by more
    than I33_world_min_m2). Each: (thing a, item kind a, thing b, item kind b, page share, world overlap m2), a's mark
    drawn first."""
    marks = level_marks(world, rec, lv)
    if len(marks) < 2:
        return []
    things = _things(world)
    share, wmin = float(P['I33_max_page_share']), float(P['I33_world_min_m2'])
    fps = {}

    def fp(src):
        if src not in fps:
            en, m = things[src]
            fps[src] = mark_footprint(world, P, lv, en, m)
        return fps[src]
    out = []
    for i in range(len(marks)):
        for j in range(i + 1, len(marks)):
            (a, sa, ka, ga), (b, sb, kb, gb) = marks[i], marks[j]
            if a == b or not ga.intersects(gb):
                continue
            sh = float(ga.intersection(gb).area) / max(min(ga.area, gb.area), 1e-9)
            if sh <= share:
                continue
            fa, fb = fp(sa), fp(sb)
            wm2 = float(fa.intersection(fb).area) * world.mpp ** 2 if fa is not None and fb is not None else 0.0
            if wm2 > wmin:
                continue
            out.append((a, ka, b, kb, round(sh, 4), round(wm2, 4)))
    return out


def I33(world, rec, lv, P):
    """1.8.1 (clean round): two marks of different things overlap on the page (by more than I33_max_page_share of the
    smaller one) only where the footprints they stand for overlap in the world (by more than I33_world_min_m2): a
    thing drawn on, in or under another stands so in the world. Blocking: the attempt the layout search takes is drawn
    again with its marks kept apart (schem.keep_marks_apart) until it passes; when it cannot, the level is not drawn."""
    pairs = marks_apart_pairs(world, rec, lv, P)
    rows = ['%s (%s) over %s (%s): %.0f %% of the smaller on the page, %.2f m2 in the world'
            % (a, ka, b, kb, 100 * sh, wm2) for a, ka, b, kb, sh, wm2 in pairs]
    return _res(not pairs, marks=len(level_marks(world, rec, lv)), limit_share=float(P['I33_max_page_share']),
                bad=['%s/%s' % (a, b) for a, _, b, _, _, _ in pairs], rows=rows, bad_detail=rows)


def mark_regions(world):
    """1.8.1 (I34): every enclosing region of the world a mark keeps to, {id: polygon (capture px)}: each plaza (a room:
    an enclosed plaza; a square: an open one), and the hub's square (its outline) or island; a point hub has none."""
    from shapely.geometry import Polygon
    out = {}
    for z in getattr(world, 'plaza_recs', []) or []:
        g = z.get('poly_px')
        if g is not None and not g.is_empty:
            out[str(z['id'])] = g if g.is_valid else g.buffer(0)
    hub = getattr(world, 'hub', None) or {}
    ol = hub.get('outline_px') if hub.get('kind') == WD.HUB_SQUARE else hub.get('island_outline_px')
    if hub.get('kind') != WD.HUB_POINT and ol is not None and len(ol) >= 3:
        out['hub'] = Polygon(np.asarray(ol, float)).buffer(0)
    return out


def own_regions(regions, F, share=0.5):
    """1.8.1 (I34): the regions that hold the thing: at least `share` of its footprint F (capture px) in each."""
    if F is None or F.is_empty or F.area <= 0:
        return []
    return sorted(rid for rid, g in regions.items() if g.intersects(F) and g.intersection(F).area >= share * F.area)


def mark_width(M):
    """1.8.1 (I34): the shorter side of a mark's least rotated rectangle (its px)."""
    b = M.minimum_rotated_rectangle
    if b is None or b.is_empty or b.geom_type != 'Polygon':
        return 0.0
    xy = np.asarray(b.exterior.coords)[:4]
    return float(min(np.hypot(*(xy[1] - xy[0])), np.hypot(*(xy[2] - xy[1]))))


def fit_width(core):
    """1.8.1 (I34): the diameter of the largest disc inside a thing's image (its px): no mark wider than this lies in it."""
    import shapely
    try:
        return 2.0 * float(shapely.maximum_inscribed_circle(core, tolerance=0.5).length)
    except Exception:       # noqa: BLE001 (an empty or broken image: no disc)
        return 0.0


def mark_larger(M, core, core_fit=None):
    """1.8.1 (I34): a mark counts as larger than its thing's image when its area is, or when it is wider than the
    image (its shorter side over the diameter of the largest disc inside the image, fit_width): it cannot lie inside
    the image, a thin one along a wall or a way, whatever its area, so its centre keeps to the image."""
    return M.area > core.area or mark_width(M) > (fit_width(core) if core_fit is None else core_fit)


def mark_on_thing(M, core, own, P, k):
    """1.8.1 (I34): does mark M (master px) keep to its thing: (a) a mark larger than `core` (the image of the hull of the
    pieces it stands for; or wider than it: mark_larger) has its centre in it; a smaller one lies inside it, at most
    I34_inside_max_out of it outside;
    (b) with `own` (the image of the regions that hold the thing, with its footprint's), at least I34_room_share of it
    lies in own. Tolerance I34_tol_reader_px (k: reader px per master px). Returns (ok, why, numbers)."""
    tol = float(P['I34_tol_reader_px']) / max(k, 1e-9)
    ct = core.buffer(tol)
    c = M.centroid
    if mark_larger(M, core):
        ok_a = bool(ct.contains(c))
        gap = float(core.distance(c))
        why_a = None if ok_a else 'its centre %.0f reader px off the image of its thing' % (gap * k)
        num = {'rule': 'centre', 'centre_gap_px': round(gap * k, 1)}
    else:
        out = float(M.difference(ct).area) / max(M.area, 1e-9)
        ok_a = out <= float(P['I34_inside_max_out'])
        why_a = None if ok_a else '%.0f %% of it outside the image of its thing' % (100 * out)
        num = {'rule': 'inside', 'outside_share': round(out, 3)}
    ok_b, why_b = True, None
    if own is not None:
        sh = float(M.intersection(own.buffer(tol)).area) / max(M.area, 1e-9)
        ok_b = sh >= float(P['I34_room_share'])
        why_b = None if ok_b else 'only %.0f %% of it in its room' % (100 * sh)
        num['in_own'] = round(sh, 3)
    why = '; '.join(w for w in (why_a, why_b) if w)
    return ok_a and ok_b, why, num


def _image_of(world, rec, g, step_master=3.0):
    """1.8.1 (I34): the image of a world polygon (capture px) on the page (master px) through the level's piecewise warp
    (what warp.json holds: what the scorer reads), else through W; its outline sampled every step_master px."""
    from shapely.geometry import Polygon
    pw = getattr(rec, 'piecewise', None)
    sim = getattr(rec, '_sim_cache', None)
    sc = sim[0] if sim else 1.0
    out = []
    for q in _pieces(g):
        ring = np.asarray(q.exterior.coords, float)
        pts = []
        for a, b in zip(ring[:-1], ring[1:]):
            n = max(1, int(np.hypot(*(b - a)) * sc / step_master))
            pts += [a + (b - a) * i / n for i in range(n)]
        if len(pts) < 3:
            continue
        pts = np.asarray(pts, float)
        Q = None
        if pw is not None:
            from .warp import piecewise_world_to_page
            Q = piecewise_world_to_page(pw, world.inp.pix_to_nav(pts)) / rec.k
            if not np.all(np.isfinite(Q)):
                Q = None
        if Q is None and getattr(rec, 'warp', None) is not None:
            Q = np.asarray(rec.warp(pts), float)
        if Q is None:
            continue
        out.append(Polygon(Q).buffer(0))
    return unary_union(out) if out else None


def I34(world, rec, lv, P):
    """1.8.1 (clean round; Gemini's review g5 F1, the coordinator's rule): every mark keeps to its thing, measured with
    geometry of its own (the level's piecewise warp, as warp.json holds it; not the placement's): (a) a mark larger
    (or wider: mark_larger) than the image of the hull of the pieces it stands for (the group at its front at L2 to L4;
    the hull, as a car park's rows have aisles between them) has its centre in that image; a smaller mark lies inside
    it, at most I34_inside_max_out of it outside; (b) a thing that stands in an enclosing region (I34_own_share of its footprint in
    a room, a square or the hub's square or island: mark_regions) has at least I34_room_share of its mark in the images
    of those regions and of its own footprint. Tolerance I34_tol_reader_px. Every mark of every landmark the level
    draws (not the L2 numbered markers, which stand at the front). Blocking: the attempt the search takes must keep it,
    else the level is not drawn (schem.search)."""
    marks = [m for m in level_marks(world, rec, lv) if m[2] != 'marker']
    if not marks:
        return _na('no mark')
    sim = level_similarity(world, rec, lv)
    rec._sim_cache = sim
    things = _things(world)
    regions = mark_regions(world)
    rimg = {}
    bad, rows, n = [], [], 0
    try:
        for tid, src, kind, M in marks:
            en, m = things[src]
            F = mark_footprint(world, P, lv, en, m)
            if F is None or F.is_empty:
                continue
            core = _image_of(world, rec, F.convex_hull)
            if core is None or core.is_empty:
                continue
            own = None
            ids = own_regions(regions, F, float(P['I34_own_share']))
            if ids:
                for rid in ids:
                    if rid not in rimg:
                        rimg[rid] = _image_of(world, rec, regions[rid])
                fimg = _image_of(world, rec, F)
                own = unary_union([g for g in [rimg[r] for r in ids] + [fimg] if g is not None and not g.is_empty])
            n += 1
            ok, why, num = mark_on_thing(M, core, own, P, rec.k)
            if not ok:
                bad.append('%s/%s' % (tid, kind))
                rows.append(dict({'mark': tid, 'source': src, 'kind': kind, 'why': why, 'regions': ids}, **num))
    finally:
        rec._sim_cache = None
    return _res(not bad, marks=n, bad=bad, rows=rows,
                bad_detail=['%s %s: %s' % (r_['mark'], r_['kind'], r_['why']) for r_ in rows][:12])


def _wrap(a):
    return (a + 180.0) % 360.0 - 180.0


def _front_place(world, rec, lv, front):
    """The drawn place of a front: the front's own node, at L3 and L4 the place whose branch set holds it."""
    if front in rec.nodes:
        return front
    M_ = getattr(world, 'L3c' if lv == 'L3' else 'L4c', None) if lv in ('L3', 'L4') else None
    for p_, ms in ((M_ or {}).get('branch_sets') or {}).items():
        if front in ms and p_ in rec.nodes:
            return p_
    return None


def I35(world, rec, lv, P):
    """1.8.1 (clean round; a report, never blocking; I34 until the coordinator's I34): seen from a thing's front, its
    mark lies on the page within I35_max_deg of the true direction to the thing, both read against the ways at the front: per drawn way at the
    front's place (its first stretch: on the page min(I35_page_px reader px, half the line), in the world the same
    share of its true chain), the angle from the way to the mark on the page against the angle from the way to the
    thing in the world (the centre of the footprint its mark stands for); the way that agrees best counts. Only the ways
    whose true chain starts at the front itself count (at L4 a place may stand for members a hundred metres apart). A
    front inside its footprint (within 0.5 m) has no direction to the thing, a mark within 4 reader px of its front's
    place none to the mark, a front no drawn way starts at no way to read: not counted."""
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    from shapely.geometry import Point as _Pt
    from .schem import edges_at, point_along
    lim = float(P['I35_max_deg'])
    bad, rows, n, worst = [], [], 0, 0.0
    for en in world.Lambda:
        k = en['id']
        g = rec.glyphs.get(k)
        front = en.get('front_node_int')
        if g is None or g.is_empty or front not in world.G.nodes:
            continue
        place = _front_place(world, rec, lv, front)
        F = mark_footprint(world, P, lv, en)
        if place is None or F is None or F.is_empty:
            continue
        pw = np.asarray(world.G.nodes[front]['p'], float)
        if F.distance(_Pt(*pw)) * world.mpp < 0.5:
            rows.append('%s: its front lies in its footprint (no direction)' % k)
            continue
        c = F.centroid
        uv = np.asarray(rec.nodes[place], float)
        mc = np.asarray(g.centroid.coords[0], float)
        if np.hypot(*(mc - uv)) * rec.k < 4.0:
            continue
        tw = math.degrees(math.atan2(c.y - pw[1], c.x - pw[0]))
        tp = math.degrees(math.atan2(mc[1] - uv[1], mc[0] - uv[0]))
        diffs = []
        for e, from_u in edges_at(rec, {place}):
            if e['u'] == e['v']:
                continue
            pl = np.asarray(e['polyline'], float)
            ch = np.asarray(e['true_pts'], float)
            cn = list(e.get('chain_nodes') or [])
            if not from_u:
                pl, ch, cn = pl[::-1], ch[::-1], cn[::-1]
            if not cn or cn[0] != front:
                continue        # a way whose chain starts at another member of the front's place
            Lp, Lt = polyline_length(pl), polyline_length(ch)
            if Lp <= 0 or Lt <= 0:
                continue
            dq = min(float(P['I35_page_px']) / max(rec.k, 1e-9), 0.5 * Lp)
            qp = np.asarray(point_along(pl, dq), float) - pl[0]
            qt = np.asarray(point_along(ch, Lt * dq / Lp), float) - ch[0]
            if np.hypot(*qp) < 1e-9 or np.hypot(*qt) < 1e-9:
                continue
            dw = _wrap(tw - math.degrees(math.atan2(qt[1], qt[0])))
            dp = _wrap(tp - math.degrees(math.atan2(qp[1], qp[0])))
            diffs.append((abs(_wrap(dp - dw)), e['id']))
        if not diffs:
            rows.append('%s: no drawn way starts at its front (not counted)' % k)
            continue
        n += 1
        best = min(diffs)
        worst = max(worst, best[0])
        if best[0] > lim:
            bad.append(k)
            rows.append('%s: the mark lies %.0f deg off the true direction to the thing (best way %s; all: %s)'
                        % (k, best[0], best[1], ', '.join('%.0f' % d for d, _ in diffs)))
    return _res(not bad, marks=n, limit_deg=lim, worst_deg=round(worst, 1), bad=bad, rows=rows,
                bad_detail=['%s lies off its direction' % b for b in bad])


def place_world(world, rec, lv, n, bsets=None, nw=None):
    """1.8.1: the world point (capture px) a drawn place stands for: the level's record of it (node_world), else, at L3
    and L4, a contracted place's members' mean, else its node's."""
    nw = (rec.extra.get('node_world') or {}) if nw is None else nw
    if nw.get(n) is not None:
        return np.asarray(nw[n], float)
    ms = [m for m in ((bsets or {}).get(n) or []) if m in world.G.nodes]
    if ms:
        return np.mean(np.asarray([world.G.nodes[m]['p'] for m in ms], float), axis=0)
    if n in world.G.nodes:
        return np.asarray(world.G.nodes[n]['p'], float)
    return None


def level_similarity(world, rec, lv):
    """1.8.1 (I31): the level's ONE similarity from the world (capture px) to the page (master px): rotation, scale and
    shift fitted by least squares to every drawn place (the world point it stands for -> its page point; no reflection).
    Returns (s, R, t), page = s R w + t, or None with fewer than two places."""
    bsets = ((rec.extra.get('minor') or {}).get('branch_sets') or {}) if lv in ('L3', 'L4') else {}
    nw = rec.extra.get('node_world') or {}
    W_, Q_ = [], []
    for n, uv in sorted(rec.nodes.items(), key=lambda t: str(t[0])):
        w_ = place_world(world, rec, lv, n, bsets, nw)
        if w_ is not None and uv is not None:
            W_.append(w_)
            Q_.append(np.asarray(uv, float))
    if len(W_) < 2:
        return None
    W_, Q_ = np.asarray(W_, float), np.asarray(Q_, float)
    mw, mq = W_.mean(0), Q_.mean(0)
    A, B = W_ - mw, Q_ - mq
    var = float((A ** 2).sum(1).mean())
    if var <= 0:
        return None
    U, Sv, Vt = np.linalg.svd(B.T @ A / len(W_))
    D = np.diag([1.0, 1.0 if np.linalg.det(U @ Vt) >= 0 else -1.0])
    R = U @ D @ Vt
    sc = float(np.trace(np.diag(Sv) @ D) / var)
    return sc, R, mq - sc * R @ mw


def way_turns(world, rec, lv, P):
    """1.8.1 (I31): every drawn way's turn on the page against its true direction through the level's one similarity:
    [{'way', 'u', 'v', 'drawn_px' (reader px), 'readings': [(turn deg, true chord m, which)], 'turn_deg' (the reading it
    agrees with better), 'true_m' (that reading's chord)}]. Read from its u end: the drawn chord from the line's first
    point to its last; the true chord from the world point the line starts at to the one it ends at: the points its
    places stand for ('places': a line drawn from a hub's centre), and, at a contracted place (L3/L4), the members its
    chain starts and ends at ('chain': a line drawn from a door in a room's outline). A loop has no chord; a drawn chord
    shorter than I31_min_chord_px reader px no direction."""
    sim = level_similarity(world, rec, lv)
    if sim is None:
        return None
    sc, R, _ = sim
    bsets = ((rec.extra.get('minor') or {}).get('branch_sets') or {}) if lv in ('L3', 'L4') else {}
    nw = rec.extra.get('node_world') or {}
    mn = float(P['I31_min_chord_px']) / max(rec.k, 1e-9)
    G_ = world.G
    out = []
    for e in rec.edges:
        if e['u'] == e['v']:
            continue
        Q = np.asarray(e['polyline'], float)
        if len(Q) < 2:
            continue
        pu_, pv_ = rec.nodes.get(e['u']), rec.nodes.get(e['v'])
        if pu_ is not None and pv_ is not None and not _runs_from(Q[0], Q[-1], pu_, pv_):
            Q = Q[::-1]
        if np.hypot(*(Q[-1] - Q[0])) < mn:
            continue
        reads = []
        wu, wv = place_world(world, rec, lv, e['u'], bsets, nw), place_world(world, rec, lv, e['v'], bsets, nw)
        if wu is not None and wv is not None:
            reads.append(('places', wv - wu))
        tp = e.get('true_pts')
        if tp is not None and len(tp) >= 2 and (e['u'] in bsets or e['v'] in bsets):
            tp = np.asarray(tp, float)
            mu = np.asarray([G_.nodes[m]['p'] for m in (bsets.get(e['u']) or [e['u']]) if m in G_.nodes], float)
            mv = np.asarray([G_.nodes[m]['p'] for m in (bsets.get(e['v']) or [e['v']]) if m in G_.nodes], float)
            if len(mu) and len(mv):
                def dset(p_, M_):
                    return float(np.min(np.hypot(M_[:, 0] - p_[0], M_[:, 1] - p_[1])))
                if dset(tp[0], mu) + dset(tp[-1], mv) > dset(tp[0], mv) + dset(tp[-1], mu):
                    tp = tp[::-1]
            reads.append(('chain', tp[-1] - tp[0]))
        rows_ = []
        for which, wch in reads:
            tc = sc * (R @ np.asarray(wch, float))
            if np.hypot(*tc) < 1e-9:
                continue
            t = (bearing(Q[0], Q[-1]) - bearing(np.zeros(2), tc) + 180.0) % 360.0 - 180.0
            rows_.append((round(float(t), 1), round(float(np.hypot(*wch)) * world.mpp, 2), which))
        if not rows_:
            continue
        best = min(rows_, key=lambda r_: (abs(r_[0]), r_[2]))
        out.append({'way': e['id'], 'u': e['u'], 'v': e['v'],
                    'drawn_px': round(float(np.hypot(*(Q[-1] - Q[0]))) * rec.k, 1), 'readings': rows_,
                    'turn_deg': best[0], 'true_m': best[1], 'reading': best[2]})
    return out


def I31(world, rec, lv, P):
    """1.8.1 (clean round; Gemini's review g5 F3 and the coordinator's rule): every drawn way keeps its true direction.
    The chord of its drawn line (its first point to its last, read from its u end) is compared with its true chord
    through the level's ONE similarity (level_similarity: rotation and scale fitted to every drawn place), not through
    the warp: W interpolates the drawn places, so through W a way between two of them could never fail. At a contracted
    place (L3/L4) the reading the way agrees with better counts (way_turns: from the point the place stands for, or from
    the member its chain starts at); both angles are listed, and every way whose two readings fall on different sides
    of I31_max_turn_deg. A way turned more than I31_max_turn_deg fails only when its true chord is at least
    I31_min_true_m long, the study's arrival radius at the area (3 m outdoors, 1 m indoors): a shorter way carries no
    direction a robot could follow, for a robot at one end has already arrived at the other by the study's own radius;
    it is listed with its angle and never fails. Every way turned more than I31_report_deg is listed (rows). Blocking:
    the layout search never takes an attempt that fails it (schem.search, BLOCKING)."""
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    turns = way_turns(world, rec, lv, P)
    if turns is None:
        return _na('fewer than two drawn places: no similarity')
    lim, rep = float(P['I31_max_turn_deg']), float(P['I31_report_deg'])
    rmin = float(P['I31_min_true_m'])
    bad, rows, short, split = [], [], [], []
    worst = 0.0
    for t in turns:
        a = abs(t['turn_deg'])
        if t['true_m'] >= rmin:
            worst = max(worst, a)
        sides = {abs(r_[0]) > lim for r_ in t['readings']}
        if len(sides) > 1:
            split.append({'way': t['way'], 'readings': t['readings']})
        if a > rep:
            rows.append({k: t[k] for k in ('way', 'u', 'v', 'turn_deg', 'true_m', 'drawn_px', 'reading', 'readings')})
        if a > lim:
            if t['true_m'] >= rmin:
                bad.append(str(t['way']))
            else:
                short.append('%s turned %.0f deg, its true chord %.2f m (under %g m: listed, never blocking)'
                             % (t['way'], t['turn_deg'], t['true_m'], rmin))
    return _res(not bad, ways=len(turns), limit_deg=lim, report_deg=rep, min_true_m=rmin, worst_deg=round(worst, 1),
                bad=bad, rows=rows, short=short, readings_split=split,
                bad_detail=['%s turned %.0f deg' % (r_['way'], r_['turn_deg']) for r_ in rows
                            if str(r_['way']) in bad][:12])


def _runs_from(a0, a1, pu, pv):
    """True when a piece with ends a0, a1 runs from pu to pv (its ends nearer them that way round)."""
    a0, a1, pu, pv = (np.asarray(x, float) for x in (a0, a1, pu, pv))
    return np.hypot(*(a0 - pu)) + np.hypot(*(a1 - pv)) <= np.hypot(*(a0 - pv)) + np.hypot(*(a1 - pu))


def _first_beyond(pts, c, r):
    """The first point of a polyline farther than r from c (its last point when none is)."""
    pts = np.asarray(pts, float)
    d = np.hypot(pts[:, 0] - c[0], pts[:, 1] - c[1])
    k = np.nonzero(d > r)[0]
    return pts[k[0]] if len(k) else pts[-1]


def _around_place(world, rec, n, members, lst, first_px):
    """The order of the lines around a contracted place (the hub, a plaza, a junction cluster): the bearings from its
    centre to where each line leaves it on the page (first_px beyond the hub's glyph, when it has one) and to where each
    chain leaves the disc of its members in the world (first_px beyond the farthest)."""
    G = world.G
    hub = world.hub
    if rec.extra.get('hub_place_key') == n and hub.get('centre_px') is not None:
        ct = np.asarray(hub['centre_px'], float)
    else:
        ct = np.mean([G.nodes[m]['p'] for m in members], 0)
    rt = max(np.hypot(*(G.nodes[m]['p'] - ct)) for m in members) + first_px / max(rec.extra.get('px_per_capture',
                                                                                                    1.0), 1e-6)
    cp = np.asarray(rec.nodes[n], float)
    hp = (rec.extra.get('hub') or {}).get('r_px') if rec.extra.get('hub_place_key') == n else None
    rp = (hp or 0.0) + first_px / rec.k
    pa, ta = [], []
    for e, fs in lst:
        pl = np.asarray(e['polyline'], float)
        pl = pl if fs else pl[::-1]
        pa.append(bearing(cp, _first_beyond(pl, cp, rp)))
        tp = np.asarray(e.get('true_pts'), float)
        if np.hypot(*(tp[0] - ct)) > np.hypot(*(tp[-1] - ct)):
            tp = tp[::-1]
        ta.append(bearing(ct, _first_beyond(tp, ct, rt)))
    return pa, ta


def I3(world, rec, lv, P):
    """Every drawn landmark lies on the same side of its own way (the way at its front) as in truth."""
    if lv == 'L0' and not rec.extra.get('sides'):
        return _res(True, note='true places')
    bad, rows = [], []
    for k, info in rec.extra.get('sides', {}).items():
        rows.append(dict(info, landmark=k))
        if info.get('true') is not None and info.get('page') is not None and info['true'] != 0 and \
                info['page'] != info['true']:
            bad.append(k)
    return _res(not bad, rows=rows, bad=bad)


def I4(world, rec, lv, P):
    """Every drawn exit leaves the frame on its true side (nearest frame side, within I4_frame_px of the frame)."""
    bad = []
    rows = []
    body = rec.frame_box if hasattr(rec, 'frame_box') else rec.body
    x0, y0, x1, y1 = body
    for ex in rec.exits:
        if ex.get('node') is not None and world.G.nodes.get(ex['node'], {}).get('through_opening') is not None:
            # an exit through an opening (B.5) leaves the area at its opening, not at the frame: judged by I13
            rows.append({'exit': ex['key'], 'true_side': ex['side'], 'drawn_side': None, 'through_opening': True})
            continue
        t = np.array(ex['tip_body'] if 'tip_body' in ex else ex['tip'], float)
        d = {'W': abs(t[0] - x0), 'E': abs(x1 - t[0]), 'N': abs(t[1] - y0), 'S': abs(y1 - t[1])}
        side = min(sorted(d), key=lambda s: d[s])
        ok = side == ex['side'] and d[side] * rec.k <= P['I4_frame_px'] + 1e-6
        rows.append({'exit': ex['key'], 'true_side': ex['side'], 'drawn_side': side, 'dist_reader_px': d[side] * rec.k})
        if not ok:
            bad.append(ex['key'])
    return _res(not bad, rows=rows, bad=bad)


def I5(world, rec, lv, P):
    """No two drawn edges cross where the true ones do not; no node inside the hub island; no spoke through it; no line
    crosses an enclosed plaza's outline except at a gap (1.5.0)."""
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    G = world.G
    bad = []
    es = rec.edges
    for i, j in itertools.combinations(range(len(es)), 2):
        a, b = es[i], es[j]
        if {a['u'], a['v']} & {b['u'], b['v']}:
            continue
        la, lb = LineString(a['polyline']), LineString(b['polyline'])
        if not la.intersects(lb):
            continue
        ta = LineString(np.vstack([G.edges[x]['pts'] for x in a['gstar_edges']]))
        tb = LineString(np.vstack([G.edges[x]['pts'] for x in b['gstar_edges']]))
        if not ta.intersects(tb):
            bad.append('%s x %s' % (a['id'], b['id']))
    # the hub island is clear (nobody walks on a planted island); a square hub is crossed by its ways, except at L4,
    # where it is one contracted place drawn as its outline
    hg = rec.extra.get('hub_island_page')
    if world.hub['kind'] == WD.HUB_SQUARE and lv != 'L4' and (rec.extra.get('hub') or {}).get('kind') != 'glyph':
        hg = None
    inside = []
    if hg is not None:
        for n, uv in rec.nodes.items():
            if n == rec.extra.get('hub_place'):
                continue
            if hg.contains(Point(*uv)):
                inside.append(str(n))
        for e in es:
            if hg.buffer(-P['I5_island_inset_master_px']).intersects(LineString(e['polyline'])):
                inside.append(e['id'])
    else:
        inside = inside if hg is not None else []
    # 1.5.0: no line crosses an enclosed plaza's outline except at a gap (its drawn strokes, between the gaps)
    ol_lines = rec.extra.get('plaza_outline_lines') or {}
    if ol_lines:
        across = []
        for pid in sorted(ol_lines):
            segs = [LineString(pc) for pc in ol_lines[pid] if len(pc) >= 2]
            for e in es:
                le = LineString(e['polyline'])
                if any(le.intersects(sg) for sg in segs):
                    across.append('%s x %s' % (e['id'], pid))
        return _res(not bad and not inside and not across, crossings=bad, inside_island=inside,
                    outline_crossings=across)
    return _res(not bad and not inside, crossings=bad, inside_island=inside)


def I6(world, rec, lv, P):
    bad = []
    names = {l['target'] for l in rec.labels}
    for en in world.Lambda:
        if not en.get('is_destination'):
            continue
        if lv not in en['levels']:
            bad.append(en['id'] + ' not kept')
            continue
        if en['id'] not in rec.glyphs and lv != 'L0':
            bad.append(en['id'] + ' not drawn')
        if en['id'] not in names:
            bad.append(en['id'] + ' not named')
    return _res(not bad, bad=bad)


def I7(world, rec, lv, P):
    rot = rec.extra.get('page_rotation_deg', 0.0)
    pr = P['page_rotation_deg'].get(lv, 0.0) or 0.0
    allowed = max(abs(x) for x in pr) if isinstance(pr, (list, tuple)) else abs(pr)
    north = rec.extra.get('north_sign', lv in ('L0', 'L4'))
    need = lv in ('L1', 'L2', 'L3')
    ok = abs(rot) <= allowed + 1e-9 and (north or not need)
    return _res(ok, page_rotation_deg=rot, north_sign=north)


def I8(world, rec, lv, P, prev):
    if prev is None:
        return _res(True, note='first level')
    bad = []
    for key in ('landmarks', 'areas', 'exits', 'road_exits'):
        a = set(rec.content.get(key, []))
        b = set(prev.content.get(key, []))
        if not a <= b:
            bad.append('%s not nested: %s' % (key, sorted(a - b)))
    nest = {}
    if lv in ('L2', 'L3', 'L4'):
        for key in ('gstar_edges_used', 'gstar_nodes'):
            a, b = set(rec.content.get(key, [])), set(prev.content.get(key, []))
            nest[key] = {'level': len(a), 'previous': len(b), 'not_in_previous': len(a - b)}
            if key not in rec.content or key not in prev.content or not a <= b:
                bad.append('%s not nested: %d not in %s' % (key, len(a - b), prev.level))
    budget = rec.extra.get('budget')
    if budget is not None:
        over = budget['count'] - budget['max']
        if over > 0 and not (budget['excess_reason'] and over <= budget['planned_excess']):
            bad.append('the 4.2 budget does not hold on the drawn page: %d %s for at most %d, no excess recorded'
                       % (budget['count'], budget['unit'], budget['max']))
    lines = rec.extra.get('lines') if lv in ('L3', 'L4') else None
    if lines is not None:
        over = lines['count'] - lines['max']
        if over > 0 and not (lines['excess_reason'] and over <= lines['planned_excess']):
            bad.append('the 4.2 line budget does not hold on the drawn page: %d lines for at most %d, no excess '
                       'recorded' % (lines['count'], lines['max']))
    # labels: every label at k+1 is the table's shortening of a label at k; an exit word (whose arrows group
    # differently from level to level) is the shortening of an exit word at k on an arrow of the same road or footpath
    # (an L4 arrow carries its road's name, which L3 may write beside another arrow of that road, B.5)
    prev_t = {l['target']: l['text'] for l in prev.labels}
    # 1.6.3: a name that the previous level leaves to its legend (D.3) counts as its label there
    leg = legend_names(world, prev)
    for k_, t_ in leg.items():
        prev_t.setdefault(k_, t_)
    prev_x = {}
    for l in prev.labels:
        for o in _exit_owners(prev, l):
            prev_x.setdefault(o, []).append(l['text'])
    for l in rec.labels:
        t = l['target']
        if l.get('exits'):
            cands = [b for o in sorted(_exit_owners(rec, l), key=str) for b in prev_x.get(o, [])]
            if not cands:
                bad.append('exit word %r of %s appears anew' % (l['text'], t))
            elif not any(_is_shortening(l['text'], b) for b in cands):
                bad.append('%r is not a shortening of %r' % (l['text'], cands[0]))
            continue
        if t not in prev_t:
            if not t.startswith('exit') and not t.startswith('scale'):
                bad.append('label of %s appears anew' % t)
            continue
        a, b = l['text'], prev_t[t]
        if not _is_shortening(a, b):
            bad.append('%r is not a shortening of %r' % (a, b))
    out = _res(not bad, bad=bad)
    if budget is not None:
        out['budget'] = {k: budget[k] for k in ('unit', 'count', 'max', 'parts', 'planned_excess', 'excess_reason')}
    if lines is not None:
        out['lines'] = {k: lines[k] for k in ('count', 'max', 'planned_excess', 'excess_reason')}
    out['nesting'] = nest
    used = {k_: t_ for k_, t_ in leg.items() if any(l['target'] == k_ for l in rec.labels)}
    if used:
        out['legend_names'] = used
    return out


def _exit_owners(rec, lab):
    """The roads and footpaths whose arrows an exit word names: ('road', id) or ('foot', node)."""
    by_key = {ex['key']: ex for ex in rec.exits}
    return {EW.owner(by_key[k]) for k in lab.get('exits') or [] if k in by_key}


def _is_shortening(a, b):
    if a == b:
        return True
    wa = a.lower().replace('-', ' ').split()
    wb = b.lower().replace('-', ' ').split()
    if a.lower() in b.lower():
        return True
    # e.g. abbreviated parking label
    wb2 = ' '.join(wb).replace(WD.CAR_PARK, WD.P_MARK.lower()).split()
    it = iter(wb2)
    if all(w in it for w in wa):
        return True
    it = iter(wb)
    return all(any(w == x or (x.endswith('s') and w == x[:-1]) or w == x + 's' for x in it) for w in wa)


def I9(world, rec, lv, P):
    """Prominence: label size and ink weight non-increasing along the order, names a prefix, the first entry the
    largest label on the body; detail non-increasing."""
    order = [k for k in world.prominence]
    labs = {l['target']: l for l in rec.labels}
    present = [k in labs for k in order]
    prefix = all(present[i] or not any(present[i + 1:]) for i in range(len(present)))
    hs = [labs[k]['word_h_reader'] for k in order if k in labs]
    tol = P['I9_size_tol_px']
    nonincr = all(hs[i] >= hs[i + 1] - tol for i in range(len(hs) - 1))
    weights = [rec.extra.get('ink_weight', {}).get(k) for k in order if k in labs]
    weights = [w for w in weights if w is not None]
    w_ok = all(weights[i] >= weights[i + 1] - 1e-9 for i in range(len(weights) - 1))
    body_labels = [l for l in rec.labels if l.get('on_body', True)]
    first = order[0] if order else None
    first_ok = True
    if first in labs:
        mx = max(l['word_h_reader'] for l in body_labels) if body_labels else 0
        first_ok = labs[first]['word_h_reader'] >= mx - tol
    # detail non-increasing (2.2): the label class along the order never gets richer (full name > short name > head
    # noun); within a kind the representation step never gets richer (one level draws one kind one way: equal steps)
    rank = {'full name': 0, 'short name': 1, 'head noun': 2}
    cl = [rank.get(labs[k].get('class'), 0) for k in order if k in labs and k != 'hub']
    cls_ok = all(cl[i] <= cl[i + 1] for i in range(len(cl) - 1))
    steps = rec.extra.get('rep_step', {})
    kinds = {en['id']: en['kind'] for en in world.Lambda}
    by_kind = {}
    for k in order:
        if k in kinds and steps.get(k) is not None:
            by_kind.setdefault(kinds[k], []).append(steps[k])
    step_ok = all(len(set(v)) == 1 for v in by_kind.values())
    return _res(prefix and nonincr and w_ok and first_ok and cls_ok and step_ok, names_prefix=prefix,
                label_sizes_reader=hs, sizes_nonincreasing=nonincr, ink_weights=weights, weights_nonincreasing=w_ok,
                first_largest=first_ok, label_classes=cl, classes_nonincreasing=cls_ok,
                steps_by_kind=by_kind, steps_ok=step_ok)


def I10(world, rec, lv, P):
    """Size order of footprint glyphs: true footprint-area order kept when the true areas differ by at least
    I10_area_factor."""
    fps = rec.extra.get('footprint_glyphs', {})
    bad = []
    keys = sorted(fps)
    for a, b in itertools.combinations(keys, 2):
        ta, tb = fps[a]['true_m2'], fps[b]['true_m2']
        if max(ta, tb) / max(min(ta, tb), 1e-9) < P['I10_area_factor']:
            continue
        pa, pb = fps[a]['page_px2'], fps[b]['page_px2']
        if (ta > tb) != (pa > pb):
            bad.append('%s vs %s' % (a, b))
    glyphs = {k: {'true_m2': round(v['true_m2'], 1), 'reader_px2': round(v['page_px2'] * rec.k ** 2, 1)}
              for k, v in fps.items()}
    return _res(not bad, glyphs=glyphs, bad=bad)


def I11(world, rec, lv, P):
    """Left/right and above/below of every pair of landmarks (and landmark vs hub) when the true relation is clear."""
    cen = rec.extra.get('centres', {})
    bad = []
    n = 0
    for a, b in itertools.combinations(sorted(cen), 2):
        wa, wb = np.array(cen[a]['world']), np.array(cen[b]['world'])
        pa, pb = np.array(cen[a]['page']), np.array(cen[b]['page'])
        d = np.hypot(*(wb - wa))
        if d <= 0:
            continue
        for dim in (0, 1):
            comp = (wb - wa)[dim]
            if abs(comp) < P['I11_clear'] * d:
                continue
            n += 1
            if np.sign((pb - pa)[dim]) != np.sign(comp):
                bad.append('%s/%s %s' % (a, b, 'dx' if dim == 0 else 'dy'))
    return _res(not bad, relations=n, bad=bad)


def _similarity_residuals(world, rec):
    """Every drawn node of a similarity level read back through the published similarity (warp.json, master) against
    its true place, in metres."""
    from .record import similarity_world
    out = []
    for n, uv in sorted(rec.nodes.items()):
        if n not in world.G.nodes:
            continue
        w = similarity_world(rec.sim_params_master, uv)[0]
        t = world.inp.pix_to_nav(np.asarray(world.G.nodes[n]['p'], float))
        out.append(float(np.hypot(*(w - t))))
    return out


def I12(world, rec, lv, P):
    """L1 similarity residual (4.3): the drawn walkways lie on the similarity within similarity_residual_max of the
    frame's extent: every drawn node read back through the published similarity against its true place (1.8.0: L0
    too when it draws L1's ways over the real view)."""
    if lv != 'L1' and not (lv == 'L0' and rec.extra.get('draws_ways')):
        return _na('L1 only')
    res = _similarity_residuals(world, rec)
    ext = world.inp.extent_m
    mx = max(res) / ext if res else 0.0
    p90 = float(np.percentile(res, 90)) / ext if res else 0.0
    return _res(mx <= P['similarity_residual_max'], residual_share_max=round(mx, 6), residual_share_p90=round(p90, 6),
                nodes=len(res), limit=P['similarity_residual_max'])


def I13(world, rec, lv, P):
    """Connected drawn graph; every kept landmark drawn at its own front; every road and footpath has its arrow."""
    if not _draws_ways(rec, lv):
        roads_ok = _arrows_ok(world, rec, lv)
        return _res(roads_ok[0], arrows=roads_ok[1], note='L0: arrows only')
    adj = {}
    for e in rec.edges:
        adj.setdefault(e['u'], set()).add(e['v'])
        adj.setdefault(e['v'], set()).add(e['u'])
    nodes = set(rec.nodes)
    seen = set()
    if nodes:
        st = [next(iter(sorted(nodes)))]
        seen.add(st[0])
        while st:
            x = st.pop()
            for y in adj.get(x, ()):
                if y not in seen:
                    seen.add(y)
                    st.append(y)
    connected = seen == nodes
    bad = []
    for k, info in rec.extra.get('fronts', {}).items():
        if not info.get('ok', True):
            bad.append(k)
    arrows = _arrows_ok(world, rec, lv)
    return _res(connected and not bad and arrows[0], connected=connected, fronts_bad=bad, arrows=arrows[1])


def _arrows_ok(world, rec, lv):
    roads = {ex.get('road') for ex in rec.exits}
    missing = [r['id'] for r in world.roads if r['id'] not in roads]
    foot = [ex for ex in world.exits if ex['kind'] == WD.EXIT_FOOTPATH]
    fm = [ex['node'] for ex in foot if ex['node'] not in {e.get('node') for e in rec.exits}]
    if lv == 'L4':
        per = {}
        for ex in rec.exits:
            per.setdefault(ex.get('road') or ('foot', ex.get('node')), 0)
            per[ex.get('road') or ('foot', ex.get('node'))] += 1
        dup = [k for k, v in per.items() if v != 1]
        return (not missing and not fm and not dup, {'missing_roads': missing, 'missing_footpaths': fm,
                                                     'not_one_arrow': [str(d) for d in dup]})
    return (not missing and not fm, {'missing_roads': missing, 'missing_footpaths': fm, 'arrows': len(rec.exits)})


NAME_SOURCES = {'display_name', 'signs.json', 'kind_word', 'kind_word+appearance', 'approval.json',
                'kind_word (roundabout island, B.7)', 'kind_word (square hub, B.7)', 'hub name (B.7)'}


def I14(world, rec, lv, P):
    bad = []
    srcs = {en['id']: en['name_source'] for en in world.Lambda}
    srcs.update({a['id']: a['name_source'] for a in world.areas})
    srcs['hub'] = world.hub.get('name_source')
    for l in rec.labels:
        t = l['target']
        if t in srcs and srcs[t] not in NAME_SOURCES:
            bad.append('%s name_source %s' % (t, srcs[t]))
    for it in rec.items:
        if it['source'] is None:
            bad.append('item without a source: %s' % it['kind'])
    return _res(not bad, bad=bad, items=len(rec.items))


def I15(world, rec, lv, P):
    """Labels attached (within 3 word heights, nearer to their thing than to any other nameable thing; a thing named
    at a point measured from its dot), no overlap with another label, glyph, junction or arrow, words >= 16 px tall in
    the reader copy."""
    bad = []
    rows = []
    glyphs = rec.glyphs
    things = dict(glyphs)
    things.update(rec.extra.get('nameable_others', {}))
    areas = rec.extra.get('area_polys', {})
    junc = rec.extra.get('junction_discs', [])
    arrows = [ex['poly'] for ex in rec.exits if ex.get('poly') is not None]
    labs = rec.labels
    # a thing named at a point (D.1 "a small dot where the name refers to a point") is measured from its dot
    attach = rec.extra.get('attach_to', {})
    # 1.8.0: the regions a level draws as their outlines (a square hub at a subgraph L3): another thing's word may
    # lie inside one, never on its outline stroke; its own word is measured on the region
    regions = rec.extra.get('region_outlines') or {}
    for i, l in enumerate(labs):
        poly = l['poly']
        t = l['target']
        own = things.get(t) if t not in areas else areas[t]
        if attach.get(t) is not None:
            own = attach[t]
        wh = l['word_h_master']
        row = {'label': l['label_id'], 'text': l['text'], 'word_h_reader': round(l['word_h_reader'], 1)}
        if l['word_h_reader'] < P['I15_min_word_px'] - 1e-6:
            bad.append('%s words %.1f px' % (l['label_id'], l['word_h_reader']))
        if own is not None:
            dist = poly.distance(own)
            row['dist_word_heights'] = round(dist / max(wh, 1e-9), 2)
            if dist > P['I15_word_heights'] * wh + 1e-6:
                bad.append('%s too far (%.1f word heights)' % (l['label_id'], dist / wh))
            if l.get('area_label'):
                if not own.buffer(wh * P['I15_area_label_wh']).contains(poly.centroid):
                    bad.append('%s not on its area' % l['label_id'])
            else:
                # an area is a background region named by its own word or banner: a label lying on it is not
                # attached to it, so areas are not competitors here (recorded interpretation); an exit word could
                # also name any other drawn arrow, named or not
                comp = things
                if l.get('exits'):
                    comp = dict(things)
                    comp.update({'arrow %s' % ex['key']: ex['poly'] for ex in rec.exits
                                 if ex['key'] not in l['exits'] and ex.get('poly') is not None})
                for k2, g2 in comp.items():
                    if k2 == t or g2 is None or k2 in areas or k2 in rec.extra.get('area_keys', set()):
                        continue
                    g2 = regions.get(k2, g2)
                    if poly.distance(g2) < dist - 1e-6:
                        bad.append('%s nearer to %s' % (l['label_id'], k2))
                        break
        for j, l2 in enumerate(labs):
            if j <= i:
                continue
            if poly.intersection(l2['poly']).area > P['I15_overlap_master_px2']:
                bad.append('%s overlaps %s' % (l['label_id'], l2['label_id']))
        for k2, g2 in list(glyphs.items()) + sorted(rec.extra.get('context_glyphs', {}).items()):
            if k2 == t or g2 is None:
                continue
            # an area drawn as a region (L0-L2) is a background a label may lie on (recorded interpretation)
            if k2 in areas or k2 in rec.extra.get('area_keys', set()):
                continue
            # 1.8.0: a region drawn as its outline (a square hub at a subgraph L3) is measured on its outline stroke
            g2 = regions.get(k2, g2)
            if poly.intersection(g2).area > P['I15_overlap_master_px2']:
                bad.append('%s over the glyph of %s' % (l['label_id'], k2))
        for jd in junc:
            if poly.intersects(jd):
                bad.append('%s over a junction' % l['label_id'])
                break
        for ap in arrows:
            if poly.intersects(ap):
                bad.append('%s over an arrow' % l['label_id'])
                break
        rows.append(row)
    return _res(not bad, bad=bad, rows=rows)


def I16(world, rec, lv, P):
    labs = {l['target'] for l in rec.labels}
    need = [en['id'] for en in world.Lambda if en['top_k']]
    if world.hub['kind'] != WD.HUB_POINT:
        need = ['hub'] + need
    miss = [k for k in need if k not in labs or (lv != 'L0' and k not in rec.glyphs and k != 'hub')]
    return _res(not miss, missing=miss)


def drawn_turns(pl, k, P):
    """I17 bends of a drawn line (its polyline before the wobble, master px): resampled every 5 reader px; at each
    point the direction change between the I17_turn_window_px before and after it; every run of points where that
    change is at least I17_turn_deg is one turn (its largest change). Returns the turns in degrees, in order."""
    r = resample_polyline(np.asarray(pl, float) * k, 5.0)
    w = max(1, int(round(P['I17_turn_window_px'] / 5.0)))
    out, run = [], None
    for i in range(w, len(r) - w):
        t = turn_deg(r[i - w], r[i], r[i + w])
        if t >= P['I17_turn_deg']:
            run = t if run is None else max(run, t)
        elif run is not None:
            out.append(round(run, 1))
            run = None
    if run is not None:
        out.append(round(run, 1))
    return out


def I17(world, rec, lv, P):
    if lv in ('L0', 'L1'):
        return _res(True, note='similarity')
    lim = P['distortion_limits'][lv]
    d = rec.extra['distortion']
    ok = (d['displacement_max'] <= lim['displacement'] + 1e-9 and d['direction_change_max_deg'] <= lim['direction_deg']
          + 1e-9 and d['length_ratio_min'] >= lim['length_ratio'][0] - 1e-9 and d['length_ratio_max'] <=
          lim['length_ratio'][1] + 1e-9 and abs(d['rotation_deg']) <= lim['rotation_deg'] + 1e-9)
    if lv not in ('L3', 'L4'):
        return _res(ok, measures=d, limits=lim)
    # 4.3 BENDS: the turns of every drawn line, at most L3_bends_max / L4_bends_max
    bmax = P['%s_bends_max' % lv]
    bends = {e['id']: drawn_turns(e['polyline'], rec.k, P) for e in rec.edges}
    over = sorted('%s %d' % (k_, len(v)) for k_, v in bends.items() if len(v) > bmax)
    return _res(ok and not over, measures=d, limits=dict(lim, bends_max=bmax), bends_over=over,
                bends_max_drawn=max([len(v) for v in bends.values()] or [0]),
                bends_per_line={k_: len(v) for k_, v in sorted(bends.items())})


def I18(world, rec, lv, P):
    if lv not in ('L3', 'L4') or world.hub['kind'] == WD.HUB_POINT:
        return _na('L3/L4 only, with a hub that has arms')
    info = rec.extra.get('hub_touch', {})
    return _res(info.get('ok', False), **{k: v for k, v in info.items() if k != 'ok'})


def I19(world, rec, lv, P):
    if lv not in ('L3', 'L4'):
        return _na('L3/L4 only')
    es = rec.edges
    k = rec.k
    bad = []
    mind = math.inf
    for i, j in itertools.combinations(range(len(es)), 2):
        a, b = es[i], es[j]
        if {a['u'], a['v']} & {b['u'], b['v']}:
            continue
        d = LineString(a['polyline']).distance(LineString(b['polyline'])) * k
        mind = min(mind, d)
        if d < P['I19_px']:
            bad.append('%s-%s %.1f px' % (a['id'], b['id'], d))
    # every drawn junction is one point: the lines that meet there end at the node's page point
    jbad = []
    for e in es:
        for end, uv in ((e['u'], e['polyline'][0]), (e['v'], e['polyline'][-1])):
            q = rec.nodes.get(end)
            if q is None:
                continue
            if np.hypot(*(np.asarray(uv) - q)) * k > P['I19_junction_px'] and end != rec.extra.get('hub_place'):
                jbad.append('%s at %s' % (e['id'], end))
    return _res(not bad and not jbad, min_distance_reader_px=None if mind == math.inf else round(mind, 1),
                close=bad, junction_gaps=jbad)


def I20(world, rec, lv, P):
    """Routes: shortest path on the drawn graph by drawn length is a real route at most I20_stretch x the true
    shortest."""
    if lv in ('L0', 'L1'):
        return _na('L2-L4 only')
    import heapq
    adj = {}
    # a square hub drawn as one glyph (hub_crossing): its lines end at ports, one per member and start on the glyph;
    # the lines of one port share a stub from the glyph to their member and fork there (L3). A route through the hub
    # crosses it between two ports (drawn: between the starts on the glyph; true: inside the square) or turns at a
    # fork; a route that starts or ends at the hub does neither
    hc = rec.extra.get('hub_crossing')
    hub = hc['hub'] if hc else None
    for e in rec.edges:
        Ld = polyline_length(e['polyline'])
        Lt = e['true_length_m']
        ends = []
        for end, tag in ((e['u'], 'u'), (e['v'], 'v')):
            if end == hub:
                pk = hc['lines']['%s:%s' % (e['id'], tag)]
                Ld -= hc['ports'][pk]['stub_px']
                ends.append(('fork', pk))
            else:
                ends.append(end)
        u, v = ends
        adj.setdefault(u, []).append((v, Ld, Lt))
        adj.setdefault(v, []).append((u, Ld, Lt))
    if hc:
        for pk, pt in hc['ports'].items():
            adj.setdefault(('port', pk), []).append((('fork', pk), pt['stub_px'], 0.0))
            adj.setdefault(('fork', pk), []).append((('port', pk), pt['stub_px'], 0.0))
        for k, (dd, dt) in hc['cross'].items():
            a, b = k.split('|')
            adj.setdefault(('port', a), []).append((('port', b), dd, dt))
            adj.setdefault(('port', b), []).append((('port', a), dd, dt))
        hub_ports = [('port', k) for k in sorted(hc['ports'])]

    def sp(src, w):
        srcs = hub_ports if (hc and src == hub) else [src]
        dist = {x: (0.0, 0.0) for x in srcs}
        pq = [(0.0, 0.0, x) for x in srcs]
        while pq:
            d0, t0, x = heapq.heappop(pq)
            if d0 > dist[x][0] + 1e-9:
                continue
            for y, Ld, Lt in adj.get(x, []):
                dd = d0 + (Ld if w == 'drawn' else Lt)
                tt = t0 + Lt
                if y not in dist or dd < dist[y][0] - 1e-9:
                    dist[y] = (dd, tt)
                    heapq.heappush(pq, (dd, tt, y))
        return dist
    terms = rec.extra.get('terminals', [])
    worst = 1.0
    bad = []
    def at(dist, b):
        if hc and b == hub:
            got = [dist[x] for x in hub_ports if x in dist]
            return min(got) if got else None
        return dist.get(b)
    for a in terms:
        dd = sp(a, 'drawn')
        dt = sp(a, 'true')
        for b in terms:
            db, tb = at(dd, b), at(dt, b)
            if b == a or db is None or tb is None:
                continue
            r = db[1] / max(tb[0], 1e-9)
            worst = max(worst, r)
            if r > P['I20_stretch'] + 1e-9:
                bad.append('%s-%s %.2f' % (a, b, r))
    return _res(not bad, worst_ratio=round(worst, 4), bad=bad[:20], terminals=len(terms))


def Wcheck(world, rec, lv, P):
    """W fold-free (C.3), round trip below round_trip_max_m at the drawn nodes, no flipped triangle in the scorer's
    piecewise form; the dense inverse grid's interpolation error is recorded (5.2 W; known once the level is final,
    the layout search runs without it)."""
    gi = rec.extra.get('grid_interp_error_m')
    if lv in ('L0', 'L1'):
        rt = max(_similarity_residuals(world, rec) or [0.0]) if hasattr(rec, 'sim_params_master') else 0.0
        return _res(rt < P['round_trip_max_m'], note='similarity', fold_free=True,
                    round_trip_m_max=round(rt, 6), grid_interp_error_m=gi)
    fold = rec.extra.get('fold', {})
    rt = rec.extra.get('round_trip_m_max', math.inf)
    ok = fold.get('fold_free', False) and rt < P['round_trip_max_m'] and rec.extra.get('piecewise_flipped', 0) == 0
    return _res(ok, fold_free=fold.get('fold_free'), round_trip_m_max=rt,
                piecewise_flipped=rec.extra.get('piecewise_flipped'), grid_interp_error_m=gi)


# ------------------------------------------------------------------------------------------------
# 1.8.0: the ladder as the paper defines it (2.1, Def. 3; mx 16 Nov), each computed from the levels' drawn records


def _drawn_records(world):
    """The drawn records of the levels finished so far (levels.finish), by level."""
    return getattr(world, 'drawn_records', None) or {}


def _components(rec):
    """The pieces of a level's drawn graph (its drawn places joined by its drawn ways), as node sets."""
    adj = {n: set() for n in rec.nodes}
    for e in rec.edges:
        adj.setdefault(e['u'], set()).add(e['v'])
        adj.setdefault(e['v'], set()).add(e['u'])
    seen, comps = set(), []
    for n in sorted(adj, key=str):
        if n in seen:
            continue
        c, st = {n}, [n]
        seen.add(n)
        while st:
            x = st.pop()
            for y in adj[x]:
                if y not in seen:
                    seen.add(y)
                    c.add(y)
                    st.append(y)
        comps.append(c)
    return comps


def _place_of(rec, n):
    """The drawn place that stands for G* place n: n itself, or the place whose branch set holds it (L4)."""
    if n in rec.nodes:
        return n
    for p, ms in ((rec.extra.get('minor') or {}).get('branch_sets') or {}).items():
        if n in ms and p in rec.nodes:
            return p
    return None


def _one_way(G, e):
    """A drawn way that is exactly one G* way between that way's own two places."""
    ch = e['gstar_edges']
    return len(ch) == 1 and ch[0] in G.edges and {G.edges[ch[0]]['a'], G.edges[ch[0]]['b']} == {e['u'], e['v']}


def _names_of(world, rec):
    """The names a level gives: the targets of its labels, the places it names in its legend by their number (L2,
    D.3), and the roads and footpaths its exit words name."""
    out = {l['target'] for l in rec.labels if not l.get('exits')}
    out |= set(legend_names(world, rec))
    owners = set()
    for l in rec.labels:
        if l.get('exits'):
            owners |= {str(o) for o in _exit_owners(rec, l)}
    return out, owners


def I21(world, rec, lv, P):
    """No level drops a named place (2.1): every place L0 names (the hub, every landmark, every named area) is named
    at the level, on the body or (L2, D.3) in the legend by its number, and every road and footpath L0 names keeps a
    word that names it; at L0 every landmark, the hub (not a point hub) and every named area is named."""
    r0 = rec if lv == 'L0' else _drawn_records(world).get('L0')
    if r0 is None:
        return _na('no L0 record')
    places = {en['id'] for en in world.Lambda} | {a['id'] for a in world.areas} | {'hub'}
    need, need_x = _names_of(world, r0)
    need = {t for t in need if t in places}
    have, have_x = _names_of(world, rec)
    missing = sorted(str(t) for t in need - have)
    missing_x = sorted(need_x - have_x)
    out = {}
    if lv == 'L0':
        want = {en['id'] for en in world.Lambda} | {a['id'] for a in world.areas if not a['landmark'] and a.get('name')}
        if world.hub.get('name') and world.hub['kind'] != WD.HUB_POINT:
            want.add('hub')
        missing = sorted(str(t) for t in want - have)
        out['L0_content_named'] = len(want) - len(missing)
        out['L0_content'] = len(want)
    return _res(not missing and not missing_x, named_at_L0=len(need), roads_footpaths_named_at_L0=len(need_x),
                missing=missing, missing_roads_footpaths=missing_x, **out)


def I22(world, rec, lv, P):
    """Every destination's front place lies on the level's drawn graph: a drawn place (its own, or at L4 the place whose
    branch set holds it) with a drawn way."""
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    deg = collections.Counter()
    for e in rec.edges:
        deg[e['u']] += 1
        deg[e['v']] += 1
    bad, n = [], 0
    for en in world.Lambda:
        if not en.get('is_destination'):
            continue
        n += 1
        f = en.get('front_node_int')
        p = _place_of(rec, f) if f is not None else None
        if p is None or (deg[p] == 0 and len(rec.nodes) > 1):
            bad.append(en['id'])
    return _res(not bad, destinations=n, bad=bad)


def I23(world, rec, lv, P):
    """Every level's drawn graph is connected (2.1): its drawn places all joined by its drawn ways."""
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    comps = _components(rec)
    return _res(len(comps) <= 1, places=len(rec.nodes), ways=len(rec.edges), pieces=len(comps),
                piece_sizes=sorted((len(c) for c in comps), reverse=True)[:6])


def I24(world, rec, lv, P):
    """L0-L2 draw every place and every way of G* (Def. 3: M0-M2 hold all of G*), each as itself: a drawn way is one
    G* way between that way's own two places, every G* way drawn once, every G* place drawn."""
    if lv not in ('L0', 'L1', 'L2'):
        return _na('L0-L2 only')
    if not _draws_ways(rec, lv):
        return _res(False, note='L0 draws no ways')
    G = world.G
    drawn = collections.Counter()
    bad = []
    for e in rec.edges:
        if not _one_way(G, e):
            bad.append(e['id'])
            continue
        drawn[e['gstar_edges'][0]] += 1
    miss_e = set(G.edges) - set(drawn)
    twice = [x for x, c in drawn.items() if c > 1]
    miss_n = set(G.nodes) - set(rec.nodes)
    return _res(not bad and not miss_e and not twice and not miss_n, gstar_ways=len(G.edges),
                gstar_places=len(G.nodes), not_itself=len(bad), ways_missing=len(miss_e), ways_twice=len(twice),
                places_missing=len(miss_n))


def _along(pts, f):
    """The point at the share f of a polyline's length."""
    pts = np.asarray(pts, float)
    cum = np.concatenate([[0], np.cumsum(np.hypot(*(pts[1:] - pts[:-1]).T))])
    t = f * cum[-1]
    return np.array([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])


def _similarity_fit(world, rec):
    """The best similarity (least squares, no reflection) of the true map onto the drawn one, its drawn places and its
    drawn ways (each way's line and its true chain sampled at every tenth of their lengths), and its largest residual
    as a share of the frame's extent on the page under it; None with fewer than 3 points."""
    G = world.G
    nw = rec.extra.get('node_world') or {}
    A, B = [], []
    for n in sorted(rec.nodes, key=str):
        if n in G.nodes:
            A.append(nw.get(n, G.nodes[n]['p']))
            B.append(rec.nodes[n])
    for e in rec.edges:
        tp, pl = e.get('true_pts'), e.get('polyline')
        if tp is None or pl is None or len(tp) < 2 or len(pl) < 2:
            continue
        for f in np.linspace(0.0, 1.0, 11):
            A.append(_along(tp, f))
            B.append(_along(pl, f))
    if len(A) < 3:
        return None
    A = np.array(A, float)
    B = np.array(B, float)
    za = (A - A.mean(0)) @ np.array([1.0, 1j])
    zb = (B - B.mean(0)) @ np.array([1.0, 1j])
    a = complex(np.sum(np.conj(za) * zb) / max(float(np.sum(np.abs(za) ** 2)), 1e-12))
    res = np.abs(a * za - zb)
    ext = abs(a) * world.N
    return float(res.max() / max(ext, 1e-9)), abs(a)


def I25(world, rec, lv, P):
    """Def. 3 (pi a similarity at L0 and L1 only): L0 and L1 are drawn through a similarity (the published one: every
    drawn place within similarity_residual_max of the frame's extent of its true place, I12's measure); L2-L4 are out
    of scale: no similarity puts their drawn places within that share of their true places."""
    lim = P['similarity_residual_max']
    if lv in ('L0', 'L1'):
        if rec.warp_type != 'similarity' or not hasattr(rec, 'sim_params_master'):
            return _res(False, warp=rec.warp_type)
        res = _similarity_residuals(world, rec)
        mx = max(res) / world.inp.extent_m if res else 0.0
        return _res(mx <= lim, warp='similarity', residual_share_max=round(mx, 6), limit=lim)
    fit = _similarity_fit(world, rec)
    share = fit[0] if fit else 0.0
    return _res(rec.warp_type != 'similarity' and share > lim, warp=rec.warp_type,
                best_similarity_residual_share=round(share, 4), limit=lim)


def I26(world, rec, lv, P):
    """Def. 3 (M3 a subgraph H of G*): at L3 every drawn place is one G* place and every drawn way one G* way between
    its own two places; every G* place on a drawn way is drawn; at least one way of G* is dropped; it is connected and
    holds every kept landmark's front; and a drawn place where two drawn ways meet but G* has more is drawn visibly
    (its mark, place_marks)."""
    if lv != 'L3':
        return _na('L3 only')
    G = world.G
    not_place = sorted(str(n) for n in rec.nodes if n not in G.nodes)
    not_way = [e['id'] for e in rec.edges if not _one_way(G, e)]
    ways = {x for e in rec.edges for x in e['gstar_edges'] if x in G.edges}
    ends = {G.edges[x][k] for x in ways for k in ('a', 'b')}
    undrawn = sorted(str(n) for n in ends - set(rec.nodes))
    dropped = len(set(G.edges) - ways)
    comps = _components(rec)
    off = sorted(en['id'] for en in world.Lambda if lv in en['levels'] and en.get('front_node_int') not in rec.nodes)
    marks = rec.extra.get('place_marks') or {}
    need_mark = [k for k, v in marks.items() if v.get('dropped_ways')]
    missing_marks = sorted(k for k, v in marks.items() if v.get('mark') == 'MISSING')
    ok = (not not_place and not not_way and not undrawn and dropped >= 1 and len(comps) <= 1 and not off and
          not missing_marks)
    return _res(ok, places=len(rec.nodes), ways=len(ways), gstar_ways_dropped=dropped, not_a_place=not_place,
                not_one_way=not_way, places_on_ways_undrawn=undrawn, pieces=len(comps), landmark_fronts_off=off,
                places_marked=len(need_mark) - len(missing_marks), places_needing_a_mark=len(need_mark),
                marks_missing=missing_marks)


def I27(world, rec, lv, P):
    """Def. 3 (M4 a minor of M3, keeping the landmarks and how they connect): at L4 the branch sets are disjoint, each
    joined by L3's drawn ways; every line is a walk over L3's drawn ways between its two branch sets whose inside avoids
    every branch set, no way used twice; the drawn graph is connected; every kept landmark's front is in a drawn place
    (each in a place of its own: I30); and at least one place is contracted (a branch set of more than one place, or a
    line through a place it does not draw): L4 is no subgraph."""
    if lv != 'L4':
        return _na('L4 only')
    r3 = _drawn_records(world).get('L3')
    if r3 is None:
        return _na('no L3 record')
    G = world.G
    nid = world.nid
    w3 = {x for e in r3.edges for x in e['gstar_edges']}
    n3 = set(r3.nodes)
    M = rec.extra.get('minor') or {}
    bsets = {p: list(ms) for p, ms in (M.get('branch_sets') or {}).items() if p in rec.nodes}
    bad = []
    allm = [n for p in bsets for n in bsets[p]]
    if len(allm) != len(set(allm)):
        bad.append('branch sets not disjoint')
    outside = set(allm) - n3
    if outside:
        bad.append('%d places of branch sets not drawn at L3' % len(outside))
    adj3 = collections.defaultdict(set)
    for x in w3:
        adj3[G.edges[x]['a']].add(G.edges[x]['b'])
        adj3[G.edges[x]['b']].add(G.edges[x]['a'])
    for p, ms in sorted(bsets.items()):
        ms_ = set(ms)
        seen = {min(ms_)}
        st = list(seen)
        while st:
            x = st.pop()
            for y in adj3[x]:
                if y in ms_ and y not in seen:
                    seen.add(y)
                    st.append(y)
        if seen != ms_:
            bad.append('branch set of %s not joined by the ways of L3' % nid.get(p, p))
    owner = {n: p for p in bsets for n in bsets[p]}
    used, through = [], 0
    for c in M.get('connections') or []:
        tag = '%s-%s' % (nid.get(c['u'], c['u']), nid.get(c['v'], c['v']))
        used += c['edges']
        if not set(c['edges']) <= w3:
            bad.append('line %s stands for a way L3 does not draw' % tag)
        ns = c['nodes']
        if {owner.get(ns[0]), owner.get(ns[-1])} != {c['u'], c['v']}:
            bad.append('line %s does not join its two branch sets' % tag)
        if any(n in owner for n in ns[1:-1]):
            bad.append('line %s passes another branch set' % tag)
        if len(ns) > 2:
            through += 1
    if len(used) != len(set(used)):
        bad.append('a way used twice')
    comps = _components(rec)
    if len(comps) > 1:
        bad.append('not connected (%d pieces)' % len(comps))
    for en in world.Lambda:
        if lv not in en['levels'] or en.get('front_node_int') is None:
            continue
        if _place_of(rec, en['front_node_int']) is None:
            bad.append('the front of %s is on no drawn place' % en['id'])
    merged = sum(1 for ms in bsets.values() if len(ms) > 1)
    if merged + through == 0:
        bad.append('no place contracted: L4 is a subgraph')
    return _res(not bad, bad=bad[:12], places=len(bsets), lines=len(M.get('connections') or []),
                branch_sets_merged=merged, lines_through_places=through, pieces=len(comps))


def I28(world, rec, lv, P):
    """L4's ways are among L3's (Def. 3: M4 a minor of M3): every G* way an L4 line stands for is a way L3 draws, and
    every place L4 draws or contracts is a place L3 draws."""
    if lv != 'L4':
        return _na('L4 only')
    r3 = _drawn_records(world).get('L3')
    if r3 is None:
        return _na('no L3 record')
    w3 = {x for e in r3.edges for x in e['gstar_edges']}
    w4 = {x for e in rec.edges for x in e['gstar_edges']}
    n3 = set(r3.nodes)
    bs = (rec.extra.get('minor') or {}).get('branch_sets') or {}
    n4 = {n for p in rec.nodes for n in bs.get(p, [p])}
    return _res(w4 <= w3 and n4 <= n3, L3_ways=len(w3), L4_ways=len(w4), ways_not_in_L3=len(w4 - w3),
                places_not_in_L3=len(n4 - n3), L4_fewer_ways=len(w4) < len(w3))


def I30(world, rec, lv, P):
    """Every landmark its own place (2.1, Def. 3; 1.8.0 round 2): no drawn place holds the front places of two
    landmarks of Lambda (the place itself at L0-L3, its branch set at L4); landmarks that share one front place in
    G* count once (no level can part them)."""
    if not _draws_ways(rec, lv):
        return _na('L0 draws no ways')
    at = collections.defaultdict(set)
    off = 0
    for en in world.Lambda:
        f = en.get('front_node_int')
        if f is None or lv not in en.get('levels', []):
            continue
        p = _place_of(rec, f)
        if p is None:
            off += 1
            continue
        at[p].add(f)
    bad = sorted((len(fs), str(world.nid.get(p, p))) for p, fs in at.items() if len(fs) >= 2)
    return _res(not bad, places_with_two_or_more=len(bad), fronts_in_them=[k for k, _ in bad],
                places=['%s holds %d' % (p, k) for k, p in bad][:12], fronts_on_no_place=off)


def I29(world, rec, lv, P):
    """A scale bar only where the map is to scale (2.1, mx 16 Nov): at L0 and L1 (similarities), none at L2-L4."""
    drawn = rec.extra.get('scale_bar_drawn')
    if drawn is None:
        drawn = bool((rec.extra.get('scale') or {}).get('scale_bar'))
    want = lv in ('L0', 'L1')
    return _res(bool(drawn) == want, scale_bar_drawn=bool(drawn), wanted=want)


SEARCH = ['I1', 'I2', 'I3', 'I4', 'I5', 'I9', 'I10', 'I11', 'I17', 'I18', 'I19', 'I20', 'I31', 'I32', 'W']

# 1.8.1 (clean round): the checks a drawn map may never fail. The layout search never takes an attempt that fails one
# of them; when no attempt does, the level is not drawn (the engine stops): I2, the order of the ways round every
# junction and place (the paper's Definition 3), I31, the direction of every drawn way, and I32, no mark over a way
# the world does not put across the thing.
BLOCKING = ('I2', 'I31', 'I32')
# 1.8.1 (clean round): I33 (no two marks of things apart in the world drawn over each other) is blocking too, kept by
# drawing the attempt the search takes again (schem.keep_marks_apart); not a search check, so that the search takes
# the attempt it took before
BLOCKING_DRAWN = BLOCKING + ('I33', 'I34')
# 1.8.1 (clean round): I34 (every mark on its thing and in its room) is blocking on the attempt the search takes
# (schem.search, after keep_marks_apart): the placement keeps it (MarkPlace), and when it cannot the level is not drawn


class BlockingFailure(Exception):
    """1.8.1: no layout attempt of a level keeps the blocking checks: the level is not drawn (the engine stops)."""


def search_checks(lv):
    """The layout checks of the fraction search (4.3) at a level: SEARCH; 1.7.1: at L3 and L4, where I6 blocks, also
    the required names, I6 (every destination drawn and named) and I16 (the top K and the hub drawn and named), so
    that an attempt that leaves a required name without a place is rejected like any other layout check and the
    search takes a fraction where the names fit (a label with no free place leaves it and every later name out)."""
    if lv in ('L3', 'L4'):
        return ['I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'I9', 'I10', 'I11', 'I16', 'I17', 'I18', 'I19', 'I20', 'I31',
                'I32', 'W']
    return list(SEARCH)


def run_checks(world, rec, lv, P, prev=None, subset=None):
    fns = {'I8': lambda: I8(world, rec, lv, P, prev)}
    for k_, fn in (('I1', I1), ('I2', I2), ('I3', I3), ('I4', I4), ('I5', I5), ('I6', I6), ('I7', I7), ('I9', I9),
                   ('I10', I10), ('I11', I11), ('I12', I12), ('I13', I13), ('I14', I14), ('I15', I15), ('I16', I16),
                   ('I17', I17), ('I18', I18), ('I19', I19), ('I20', I20), ('I21', I21), ('I22', I22),
                   ('I23', I23), ('I24', I24), ('I25', I25), ('I26', I26), ('I27', I27), ('I28', I28), ('I29', I29),
                   ('I30', I30), ('I31', I31), ('I32', I32), ('I33', I33), ('I34', I34), ('I35', I35),
                   ('W', Wcheck)):
        fns[k_] = (lambda f_: lambda: f_(world, rec, lv, P))(fn)
    keys = subset or list(fns)
    out = {}
    for k in keys:
        try:
            out[k] = fns[k]()
        except Exception as e:  # noqa: a check that cannot be computed is reported as failed
            out[k] = {'pass': False, 'error': '%s: %s' % (type(e).__name__, e)}
    return out
