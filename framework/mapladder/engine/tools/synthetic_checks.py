"""Checks of engine rules on small synthetic worlds, no area needed (1.8.0, rounds 2 and 3).

L4 keeps every landmark as its own place (content.l4_groups, content.l4_build, content.minor): no branch set holds two
landmarks' fronts, every front is on a place of the minor and the minor is connected, when
  - the hub's group holds the fronts of two or more landmarks (the hub keeps the one nearest its centre; the hub
    tree's roots are those in the hub's piece, so that every walk of L4 starts at the hub). The same world with the
    roots NOT kept to the hub's piece (the engine before round 3) must break the minor, so that the check is known to
    reach that case;
  - a plaza holds the fronts of two landmarks (it is split, no place of L4);
  - a crossing joins two landmarks' fronts (the contraction is refused and recorded).
I3 (schem.at_way_end): a landmark that stands at the end of its way has no side; one beside it keeps its side.
I3 inside a room drawn as one place at L4 (round 4): a way leaves the room's door for a short stretch and then turns
(4.3 BENDS drops that turn), and a landmark inside the room lies on the other side of the straightened line than of the
way's first stretch:
  - the room's placement (schem.room_place_ok) refuses a place on the wrong side and finds one inside the room on the
    true side; the rule before round 4 (inside the room, relations only) takes the wrong side;
  - the line drawn leaving the room as its chain leaves the door (schematic.room_door_turn: a bend at the chain's
    first real turn, through the room's own similarity) keeps the landmark on its true side; the straight line the
    engine drew before round 4 puts it on the other side.
A named area whose ribbon finds no free place on its area at L2 (round 5; D.3, I21):
  - the ribbon has no free place on the area while a marker has one (the case is reached); level2.area_to_legend gives
    the area the next number, a marker on the area clear of every obstacle and a record; with no free place at all the
    marker stands at the area's representative point, recorded;
  - record.legend_names names the area left to the legend by its number (so that I8 and I21 count it and L3 may name
    it), not an area named on the body, and the rule before round 5 (landmarks only) misses it.
The L4 word plan (round 5; 4.2 BUDGETS, I8): spec.l4_area_words counts each planned area by the words of its settled
L4 label (two words for a name), as the page counts them; a plan whose areas have one-word labels is left unchanged.

A landmark's glyph keeps its place (1.8.1, mark_keeps_place): a crowded place makes it smaller there, a place of two
parts has it touch one, a covered place has it drawn on it over the obstacle (on_place), and indoors its centre stays in
the thing's room; each case also runs the 1.8.0 search, which must leave the place.
Every way keeps its true direction and every junction its order (1.8.1, I31 and I2, both blocking): a way turned by
118 deg fails I31, one turned by 45 deg passes, a chain stored from its other end is read from the way's u end, a way too
short to have a direction is left; a junction in its true order passes I2, also with a bent way stored from its far end,
one in another order fails, and two ways that truly leave together are a tie.

    python engine/tools/synthetic_checks.py

Exit 0 when every check holds, 1 otherwise (each failure printed).
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
from shapely.geometry import Point, Polygon, box
from shapely.ops import unary_union

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from mapladder import content  # noqa: E402
from mapladder import level2  # noqa: E402
from mapladder import params as PM  # noqa: E402
from mapladder import record  # noqa: E402
from mapladder import schem  # noqa: E402
from mapladder import schematic  # noqa: E402
from mapladder import spec  # noqa: E402
from mapladder.graph import Graph  # noqa: E402
from mapladder.params import um  # noqa: E402
from mapladder.render import Occupancy, place_box  # noqa: E402
from mapladder.util import real_turns  # noqa: E402

MPP = 0.1          # metres per capture px of the synthetic worlds


def world_of(nodes, edges):
    """A world of named places {name: (point, kind)} and ways [(a, b, kind)], the ways straight."""
    G = Graph()
    ids = {}
    for name, (p, kind) in nodes.items():
        ids[name] = G.add_node(p, kind=kind)
    for a, b, kind in edges:
        G.add_edge(ids[a], ids[b], [], kind=kind)
    return SimpleNamespace(G=G, mpp=MPP), ids


def l4(world, ids, hub, roots, fronts, exits, pzs=(), centre=None, keep_roots_to_hub=True):
    """L4 as spec.level_bounds builds it (hub_tree_loops): the groups, then the walks and the minor."""
    G = world.G
    allowed = set(G.edges)
    f = sorted(ids[n] for n in fronts)
    x = sorted(ids[n] for n in exits)
    grp = content.l4_groups(G, allowed, sorted(ids[n] for n in hub) if hub else None, [ids[n] for n in roots], f,
                            [dict(z, members=[ids[n] for n in z['members']]) for z in pzs], set(G.nodes), centre)
    if not keep_roots_to_hub:
        grp = dict(grp, roots=[ids[n] for n in roots])
    tset = sorted(set(f) | set(x))
    m = content.l4_build(world, allowed, tset, grp, grp['hub_group'], (), f, x, True, 0.05, 0.05, 1.5)
    return grp, m, f


def faults(m, fronts):
    """What breaks the L4 rules in a minor: a front on no place, a place holding two fronts, more than one piece."""
    out = []
    bs = m['branch_sets']
    placed = {n: p for p in m['places'] for n in bs[p]}
    out += ['a front on no place of the minor' for n in fronts if n not in placed]
    out += ['a place holding %d fronts' % len(set(bs[p]) & set(fronts)) for p in m['places']
            if len(set(bs[p]) & set(fronts)) >= 2]
    adj = {p: set() for p in m['places']}
    for c in m['connections']:
        adj[c['u']].add(c['v'])
        adj[c['v']].add(c['u'])
    if adj:
        seen = {min(adj)}
        st = list(seen)
        while st:
            q = st.pop()
            for r in adj[q] - seen:
                seen.add(r)
                st.append(r)
        if len(seen) != len(adj):
            out.append('the minor in pieces (%d of %d places reached)' % (len(seen), len(adj)))
    return out


def room_record(line):
    """A drawn record of one L4 line from the room's place R (page polyline `line`) with its true chain, the level
    and the record PlaceChecks reads (no hub glyph, no glyph placed before)."""
    lv = SimpleNamespace(hub_mode=None, lg={}, world=SimpleNamespace(nid={}, P=PM.defaults()))
    rec = SimpleNamespace(edges=[{'id': 'dR', 'u': 'R', 'v': 'X', 'polyline': np.asarray(line, float),
                                  'true_pts': ROOM_CHAIN.copy(), 'chain_nodes': ['door', 'turn', 'end']}],
                          extra={'centres': {}})
    return lv, rec


# the room of the round-4 cases: the square (0, 0)-(100, 100) of capture px, its door (100, 50) on its east wall; the
# way leaves the door east for 4 m, turns 90 deg and runs 40 m north; a landmark inside the room at (60, 80)
ROOM_CORNERS = np.array([[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]])
ROOM_CHAIN = np.array([[100.0, 50.0], [140.0, 50.0], [140.0, -350.0]])
ROOM_LANDMARK = np.array([60.0, 80.0])
ROOM_BODY = box(50, 70, 70, 90)


def check(name, cond, why, bad):
    print('%s %s' % ('ok  ' if cond else 'FAIL', name) + ('' if cond else ': %s' % why))
    if not cond:
        bad.append(name)


def room_cases(bad):
    """I3 at L4 inside a room drawn as one place (round 4)."""
    P = PM.defaults()
    true_side = schem.side_sign(ROOM_CHAIN[0], ROOM_CHAIN[1], ROOM_LANDMARK)
    check('room: the landmark has a side of the way\'s first stretch (not at its end)',
          true_side != 0 and not schem.at_way_end(ROOM_CHAIN[0], ROOM_CHAIN[1], ROOM_LANDMARK, ROOM_BODY),
          'no side', bad)
    check('room: the straightened line puts the landmark on the other side (the case is reached)',
          schem.side_sign(ROOM_CHAIN[0], ROOM_CHAIN[-1], ROOM_LANDMARK) == -true_side, 'the same side', bad)
    check('room: 4.3 BENDS drops the turn at the door (its stretch is short)',
          not real_turns(ROOM_CHAIN, P['bend_min_deg'], P['L4_bends_max'], um(P, 'bend_dp_u') / MPP,
                         um(P, 'bend_stretch_min_u') / MPP), 'the turn kept', bad)
    # the room's placement: the page is the world; the line leaves the gap 60 deg off the way's first stretch (1000 px)
    d = np.array([0.5, -np.sqrt(3) / 2])
    lv, rec = room_record([ROOM_CHAIN[0], ROOM_CHAIN[0] + 1000.0 * d])
    pc = schem.PlaceChecks(lv, rec, 'f', {'R'}, ROOM_LANDMARK, 0.25, body=ROOM_BODY)
    room_pg = Polygon(ROOM_CORNERS).buffer(-2.0)
    shape = lambda sc: box(-10 * sc, -10 * sc, 10 * sc, 10 * sc)
    g0 = schem.place_glyph(shape, ROOM_LANDMARK, [1.0], (-1e4, -1e4, 1e4, 1e4), [], None, max_r=0.0)[0]
    check('room placement: its place in the room, on the wrong side, is refused',
          not schem.room_place_ok(g0, room_pg, pc), 'taken', bad)
    g = schem.place_glyph(shape, ROOM_LANDMARK, [1.0], (-1e4, -1e4, 1e4, 1e4), [],
                          lambda g_: schem.room_place_ok(g_, room_pg, pc))[0]
    check('room placement: a place inside the room on the true side is found',
          g is not None and room_pg.contains(g) and pc.keeps_side(np.array(g.centroid.coords[0])), 'none', bad)
    g3 = schem.place_glyph(shape, ROOM_LANDMARK, [1.0], (-1e4, -1e4, 1e4, 1e4), [],
                           lambda g_: schem.room_place_ok(g_, room_pg, pc, side=False))[0]
    check('room placement, the rule before round 4 (inside the room, relations): the wrong side taken',
          g3 is not None and not pc.keeps_side(np.array(g3.centroid.coords[0])), 'the case is not reached', bad)
    # the door's line: the room drawn by a similarity (20 deg, x 2, moved); the line's far end through it as well
    a = 2.0 * np.exp(1j * np.radians(20.0))

    def sim(p):
        z = complex(p[0], p[1]) * a + complex(500.0, 500.0)
        return np.array([z.real, z.imag])
    keys = [-3000, -3001, -3002, -3003]
    ol = {'corners_px': ROOM_CORNERS, 'keys': keys, 'poly_px': Polygon(ROOM_CORNERS)}
    pos = {k: sim(c) for k, c in zip(keys, ROOM_CORNERS)}
    rt = schematic.room_door_turn(SimpleNamespace(mpp=MPP), ol, pos, ROOM_CHAIN, 'a', [], P)
    check('room door: the bend is the chain\'s first real turn, through the room\'s similarity',
          rt is not None and abs(rt[0] - 40.0) < 1e-6 and np.allclose(rt[1], sim(ROOM_CHAIN[1])) and
          abs(rt[2] - 90.0) < 1e-6, rt, bad)
    gap, far, lm = sim(ROOM_CHAIN[0]), sim(ROOM_CHAIN[-1]), sim(ROOM_LANDMARK)
    if rt is not None:
        lv, rec = room_record(schematic.drawn_line([gap, rt[1], far], 'L4')[0])
        pc = schem.PlaceChecks(lv, rec, 'f', {'R'}, ROOM_LANDMARK, 0.25, body=ROOM_BODY)
        check('room door: the line bent at the door keeps the landmark on its true side', pc.keeps_side(lm),
              'the other side', bad)
    lv, rec = room_record(schematic.drawn_line([gap, far], 'L4')[0])
    pc = schem.PlaceChecks(lv, rec, 'f', {'R'}, ROOM_LANDMARK, 0.25, body=ROOM_BODY)
    check('room door, the straight line the engine drew before round 4: the landmark on the other side',
          not pc.keeps_side(lm), 'the case is not reached', bad)


def legend_area_cases(bad):
    """A named area whose ribbon finds no free place on its area at L2 (round 5): its number, marker and legend name."""
    body = (-2000.0, -2000.0, 2000.0, 2000.0)
    area = box(0, 0, 600, 300)                       # the area's blob on the page (px)
    gap = box(440, 100, 530, 190)                    # the one free spot on it, too small for the ribbon
    cover = [box(-50, -50, 650, 100), box(-50, 190, 650, 350), box(-50, 100, 440, 190), box(530, 100, 650, 190)]

    def occ_of(geoms):
        o = Occupancy()
        for i, g in enumerate(geoms):
            o.add_hard(g, tag=('ctx', i))
        return o
    check('area legend: the ribbon finds no free place on the area (the case is reached)',
          place_box(occ_of(cover), area, 480, 70, body, 40, others=[], on_target=True)[0] is None, 'a place found', bad)
    items = []
    rec = SimpleNamespace(extra={}, add_item=lambda *a, **k: items.append(a))
    numbers = {'lmA': 1, 'lmB': 2}
    draw = {'markers': [(np.array([0.0, 0.0]), 1), (np.array([10.0, 0.0]), 2)]}
    occ = occ_of(cover)
    n = level2.area_to_legend(rec, occ, 'arX', area, body, [], numbers, draw)
    mc, num = draw['markers'][-1]
    disc = Polygon(np.c_[mc[0] + 27 * np.cos(np.linspace(0, 2 * np.pi, 33)),
                         mc[1] + 27 * np.sin(np.linspace(0, 2 * np.pi, 33))])
    check('area legend: the next number, a marker on the area clear of every obstacle, recorded',
          n == 3 and numbers.get('arX') == 3 and num == 3 and gap.buffer(1e-6).contains(disc) and
          not occ_of(cover).hits(disc) and rec.extra.get('legend_areas') == {'arX': {'number': 3, 'marker': 'on its area'}}
          and [a[:2] for a in items] == [('marker', 'arX')] and ('marker', 'arX') in occ.hard_tags,
          (n, numbers, rec.extra, items), bad)
    rec2 = SimpleNamespace(extra={}, add_item=lambda *a, **k: None)
    draw2 = {'markers': []}
    level2.area_to_legend(rec2, occ_of(cover + [gap]), 'arY', area, body, [], {}, draw2)
    check('area legend, no free place at all: the marker at the area\'s representative point, recorded',
          np.allclose(draw2['markers'][0][0], area.representative_point().coords[0]) and draw2['markers'][0][1] == 1 and
          rec2.extra['legend_areas']['arY']['marker'].startswith('no free place'), rec2.extra, bad)
    world = SimpleNamespace(Lambda=[{'id': 'lm1', 'labels': {'L2': 'Tall tower'}}],
                            areas=[{'id': 'ar1', 'landmark': False, 'labels': {'L2': 'East square'}},
                                   {'id': 'ar2', 'landmark': False, 'labels': {'L2': 'West lawn'}}])
    rec3 = SimpleNamespace(extra={'numbers': {'lm1': 1, 'ar1': 2}}, labels=[{'target': 'ar2'}], level='L2')
    ln = record.legend_names(world, rec3)
    check('area legend: legend_names names the area left to the legend, not the one named on the body',
          ln == {'lm1': 'Tall tower', 'ar1': 'East square'}, ln, bad)
    before = {en['id'] for en in world.Lambda if en['id'] in rec3.extra['numbers']}
    check('area legend, the rule before round 5 (landmarks only): the area is missed', 'ar1' not in before,
          'the case is not reached', bad)


def plan_cases(bad):
    """The L4 word plan counts each planned area by the words of its L4 label (round 5)."""
    def plan_world(labels):
        areas = [{'id': 'a%d' % i, 'landmark': False, 'levels': ['L0', 'L1', 'L2', 'L3', 'L4'], 'labels': {'L4': t}}
                 for i, t in enumerate(labels)]
        n = 10 + len(labels)
        b4 = {'unit': 'words', 'max': 12, 'count': n, 'area_units': len(labels), 'areas': [a['id'] for a in areas],
              'excess': max(0, n - 12), 'excess_reason': 'kept over the budget: no level drops a named place (2.1; '
                                                         '1.8.0)' if n > 12 else None}
        return SimpleNamespace(budgets={'L4': b4}, areas=areas, L4_words=n)
    w = plan_world(['North lawn', 'South lawn', 'Square'])
    spec.l4_area_words(w)
    b4 = w.budgets['L4']
    check('L4 plan: two-word names counted as two words each (the page\'s count)',
          b4['area_units'] == 5 and b4['count'] == 15 and b4['excess'] == 3 and w.L4_words == 15 and
          b4['excess_reason'] is not None, b4, bad)
    w = plan_world(['Lawn', 'Square'])
    b0 = dict(w.budgets['L4'])
    spec.l4_area_words(w)
    check('L4 plan: one-word area labels leave the plan as it is', w.budgets['L4'] == b0, w.budgets['L4'], bad)


def place_cases(bad):
    """1.8.1 (mark_keeps_place): schem.place_glyph with a MarkPlace keeps the glyph on W's image of its footprint;
    each case also runs the search of 1.8.0 (no place) on the same world, which must leave the place, so that the case
    is known to reach the fault."""
    from shapely.geometry import Point
    body = (-1000.0, -1000.0, 1000.0, 1000.0)

    def square(side):
        return lambda sc: box(-side / 2 * sc, -side / 2 * sc, side / 2 * sc, side / 2 * sc)
    scales = schem.shrink_scales(1.0, 0.45)
    # (a) a crowded place: two ways 50 px apart run along it; the 60 px glyph fits between them only smaller
    place = box(0, 0, 40, 40)
    ways = [box(-300, 45, 300, 60), box(-300, -20, 300, -5)]
    g0, sc0, _, _ = schem.place_glyph(square(60), (20.0, 20.0), scales, body, ways, None)
    g1, sc1, _, _ = schem.place_glyph(square(60), (20.0, 20.0), scales, body, ways, None,
                                      place=schem.MarkPlace(place))
    check('a crowded place, 1.8.0: the glyph leaves its place at full scale (the case is reached)',
          g0 is not None and not g0.intersects(place) and sc0 == 1.0, 'scale %s, on its place %s' % (
              sc0, g0 is not None and g0.intersects(place)), bad)
    check('a crowded place, 1.8.1: the glyph is drawn smaller on its place, clear of the ways',
          g1 is not None and g1.intersects(place) and sc1 < 1.0 and not any(g1.intersects(w) for w in ways),
          'glyph %s scale %s' % (None if g1 is None else (g1.bounds,), sc1), bad)
    # (b) a place of two parts (two rows of a car park) with the warped centre between them
    rows = box(-100, 0, -40, 20).union(box(40, 0, 100, 20))
    g0, _, off0, _ = schem.place_glyph(square(30), (0.0, 10.0), scales, body, [], None)
    g1, _, _, _ = schem.place_glyph(square(30), (0.0, 10.0), scales, body, [], None, place=schem.MarkPlace(rows))
    check('two rows, 1.8.0: the glyph stands between the rows, on neither (the case is reached)',
          g0 is not None and not g0.intersects(rows), 'offset %s' % (off0,), bad)
    check('two rows, 1.8.1: the glyph touches a row', g1 is not None and g1.intersects(rows),
          'glyph %s' % (None if g1 is None else (g1.bounds,)), bad)
    # (c) a place covered by another glyph: no clear position on it at any scale
    small = box(0, 0, 20, 20)
    cover = [box(-10, -10, 30, 30)]
    g0, _, _, _ = schem.place_glyph(square(20), (10.0, 10.0), scales, body, cover, None)
    g1, _, _, _ = schem.place_glyph(square(20), (10.0, 10.0), scales, body, cover, None,
                                    place=schem.MarkPlace(small))
    r = schem.on_place(square(20), (10.0, 10.0), scales[-1], body, cover, schem.MarkPlace(small))
    check('a covered place, 1.8.0: the glyph is moved off it (the case is reached)',
          g0 is not None and not g0.intersects(small), 'on its place', bad)
    check('a covered place, 1.8.1: no clear position on it, then drawn on it at its smallest scale (on_place)',
          g1 is None and r is not None and r[0].intersects(small) and abs(r[1] - scales[-1]) < 1e-12,
          'search %s, on_place %s' % (g1 is not None, None if r is None else (r[0].bounds,)), bad)
    # (d) a room: the thing's footprint straddles the line between its room (east, x > 0) and another; a block covers
    # the footprint's east part. The nearest clear position touching the footprint has its centre in the other room
    room, other = box(0, -100, 200, 100), box(-200, -100, 0, 100)
    fp = box(-10, 0, 10, 20)
    block = [box(2, 0, 12, 20)]
    mp = schem.MarkPlace(fp, room=room, others=other)
    g0, _, _, _ = schem.place_glyph(square(8), (0.0, 10.0), scales, body, block, None,
                                    place=schem.MarkPlace(fp))
    g1, _, _, _ = schem.place_glyph(square(8), (0.0, 10.0), scales, body, block, None, place=mp)
    r = schem.on_place(square(8), (0.0, 10.0), scales[-1], body, block, mp)
    check('a room, the place alone: the glyph touches its footprint with its centre in the other room (reached)',
          g0 is not None and g0.intersects(fp) and other.contains(g0.centroid), 'glyph %s' % (
              None if g0 is None else (g0.bounds,)), bad)
    check('a room, 1.8.1: the glyph is on its footprint with its centre in its own room',
          g1 is None and r is not None and r[0].intersects(fp) and room.contains(r[0].centroid) and
          not other.contains(r[0].centroid), 'search %s, on_place %s' % (
              g1 is not None, None if r is None else (r[0].bounds,)), bad)
    check('MarkPlace: a glyph on its place with its centre in another room is refused, in its own room taken',
          not mp.ok(box(-14, 6, -6, 14)) and mp.ok(box(3, -6, 11, 2)) and not mp.ok(box(30, 30, 40, 40)),
          'MarkPlace.ok', bad)
    # (e) the switch: mark_keeps_place is on by default (1.8.1); False draws as 1.8.0
    check('params: mark_keeps_place is on by default', PM.DEFAULTS.get('mark_keeps_place') is True,
          PM.DEFAULTS.get('mark_keeps_place'), bad)


def way_record(nodes_true, nodes_page, ways, k=1.0):
    """A level record of straight drawn ways for I2 and I31: the world's places {name: capture px}, their drawn places
    {name: page px}, ways [(id, u, v, true chain [names or points], drawn line [page points] or None)] (None: straight
    between the drawn places). W is the identity (page px = capture px), the reader copy the master (k)."""
    G = Graph()
    ids = {nm: G.add_node(np.asarray(p, float), kind='junction') for nm, p in nodes_true.items()}
    edges = []
    for wid, u, v, chain, line in ways:
        tp = np.array([nodes_true[c] if isinstance(c, str) else c for c in chain], float)
        pl = np.array(line, float) if line is not None else np.array([nodes_page[u], nodes_page[v]], float)
        edges.append({'id': wid, 'u': ids[u], 'v': ids[v], 'polyline': pl, 'true_pts': tp, 'gstar_edges': []})
    rec = SimpleNamespace(edges=edges, nodes={ids[nm]: np.asarray(p, float) for nm, p in nodes_page.items()}, k=k,
                          warp=lambda w: np.asarray(w, float), piecewise=None, extra={'px_per_capture': 1.0})
    world = SimpleNamespace(G=G, mpp=MPP, hub={}, inp=None, ids=ids)
    return world, rec


def way_cases(bad):
    """1.8.1 (clean round): I31 (every way keeps its true direction, blocking) and I2 (the order round a junction,
    blocking): the cases they must catch and the ones they must leave."""
    from mapladder import checks as CK
    P = PM.defaults()
    # I31 (1.8.1, the coordinator's rule): the drawn chord against the true chord through the level's ONE similarity,
    # fitted to every drawn place. Eight places on a 400 px grid, drawn as they are; then B alone drawn turned about A
    # (Gemini's g5 case: a way turned by 118 deg between two places W interpolates)
    tw = {'A': (0.0, 0.0), 'B': (400.0, 0.0), 'C': (0.0, 400.0), 'D': (400.0, 400.0), 'E': (800.0, 0.0),
          'F': (800.0, 400.0), 'G': (0.0, 800.0), 'H': (400.0, 800.0)}
    ways = [('dAB', 'A', 'B', ['A', 'B'], None), ('dAC', 'A', 'C', ['A', 'C'], None),
            ('dCD', 'C', 'D', ['C', 'D'], None)]

    def drawn_b(deg, r=400.0):
        a = np.radians(deg)
        return dict(tw, B=(r * np.cos(a), -r * np.sin(a)))
    w, r = way_record(tw, tw, ways)
    res = CK.I31(w, r, 'L4', P)
    check('I31: ways drawn in their true directions pass', res['pass'] and res['ways'] == 3 and not res['rows'],
          res, bad)
    w, r = way_record(tw, drawn_b(118.0), ways)
    res = CK.I31(w, r, 'L4', P)
    check('I31: a way drawn turned by 118 deg between two places fails (W through its ends would not see it)',
          not res['pass'] and res['bad'] == ['dAB'] and [x['way'] for x in res['rows']] == ['dAB'], res, bad)
    w, r = way_record(tw, drawn_b(118.0), [('dAB', 'A', 'B', ['B', 'A'], None)] + ways[1:])
    res = CK.I31(w, r, 'L4', P)
    check('I31: a chain stored from its other end is read from the way\'s u end (still fails)',
          not res['pass'] and res['bad'] == ['dAB'], res, bad)
    w, r = way_record(tw, drawn_b(40.0), ways)
    res = CK.I31(w, r, 'L4', P)
    check('I31: a way turned by about 40 deg (within 60, under the 45 deg report) passes', res['pass'] and
          not res['rows'], res, bad)
    w, r = way_record(tw, drawn_b(55.0), ways)
    res = CK.I31(w, r, 'L4', P)
    check('I31: a way turned by about 52 deg passes and is listed (over I31_report_deg)',
          res['pass'] and [x['way'] for x in res['rows']] == ['dAB'], res, bad)
    w, r = way_record(tw, drawn_b(180.0), ways)
    res = CK.I31(w, r, 'L4', P)
    check('I31: a way drawn the wrong way round fails', not res['pass'] and 'dAB' in res['bad'], res, bad)
    # a way whose true chord is shorter than the arrival radius (I31_min_true_m): listed, never blocking
    ts = dict(tw, B=(10.0, 0.0))
    w, r = way_record(ts, dict(ts, B=(-30.0, 0.0)), ways)
    Ps = dict(P, I31_min_true_m=2.0)                   # 10 px x MPP = 1 m: under 2 m
    res = CK.I31(w, r, 'L4', Ps)
    check('I31: a turned way shorter than the arrival radius is listed and never blocks',
          res['pass'] and len(res['short']) == 1 and res['short'][0].startswith('dAB'), res, bad)
    res = CK.I31(w, r, 'L4', dict(P, I31_min_true_m=0.5))
    check('I31: the same way with a radius under its chord fails', not res['pass'] and res['bad'] == ['dAB'], res,
          bad)
    check('I31: the arrival radius is the area\'s (an adapter sets 1 m indoors); the limits are fixed',
          'I31_min_true_m' not in PM.FIXED and {'I31_max_turn_deg', 'I31_report_deg'} <= set(PM.FIXED) and
          P['I31_min_true_m'] == 3.0 and P['I31_report_deg'] == 45.0, 'params', bad)
    # a drawn chord under I31_min_chord_px has no direction to read
    w, r = way_record(ts, dict(ts, B=(-10.0, 0.0)), ways)
    res = CK.I31(w, r, 'L4', P)
    check('I31: a way drawn shorter than I31_min_chord_px is not read', res['ways'] == 2, res, bad)
    # a contracted place H (L4) of members H1 (0, 0) and H2 (0, 400); its way to E (100, 200) starts at H2 in the
    # world: read from the place's point (the members' mean, (0, 200)) it runs east, read from its chain's first
    # member it runs north-east (63 deg off east). Drawn east: the readings fall on two sides of 60 deg; the better
    # one counts (passes) and the way is listed for the reviewer
    tc = {'H1': (0.0, 0.0), 'H2': (0.0, 400.0), 'E': (100.0, 200.0), 'F': (400.0, 400.0), 'G': (400.0, 0.0)}
    w, r = way_record(tc, {'H1': (0.0, 200.0), 'E': (100.0, 200.0), 'F': (400.0, 400.0), 'G': (400.0, 0.0)},
                      [('dHE', 'H1', 'E', ['H2', 'E'], None)])
    r.extra['minor'] = {'branch_sets': {w.ids['H1']: [w.ids['H1'], w.ids['H2']]}}
    res = CK.I31(w, r, 'L4', P)
    split = res.get('readings_split') or []
    check('I31: at a contracted place both readings are kept; the better counts; a split across 60 deg is listed',
          res['pass'] and [x['way'] for x in split] == ['dHE'] and
          sorted(q[2] for q in split[0]['readings']) == ['chain', 'places'], res, bad)
    check('I2, I31 and I32 are blocking in the layout search', set(CK.BLOCKING) == {'I2', 'I31', 'I32'} and
          all(c in CK.search_checks(lv) for c in ('I31', 'I32') for lv in ('L2', 'L3', 'L4')), [CK.BLOCKING], bad)
    # I2 at a junction J of three ways: east to E, north to N, and a bent chain west, then south-west to S (read from
    # S, it heads north-east: between E and N)
    nt = {'J': (0.0, 0.0), 'E': (300.0, 0.0), 'N': (0.0, -300.0), 'S': (-300.0, 150.0)}
    bent = ['J', (-150.0, 0.0), 'S']
    w, r = way_record(nt, nt, [('dE', 'J', 'E', ['J', 'E'], None), ('dN', 'J', 'N', ['J', 'N'], None),
                               ('dS', 'J', 'S', bent, [(0.0, 0.0), (-150.0, 0.0), (-300.0, 150.0)])])
    res = CK.I2(w, r, 'L2', P)
    check('I2: a junction drawn in its true order passes', res['pass'], res, bad)
    # the bent way's line drawn from J (its u end) but its chain stored from S: read from S, the chain's direction is
    # that of its far end (north-east): the order looks broken (the false failure before 1.8.1)
    w, r = way_record(nt, nt, [('dE', 'J', 'E', ['J', 'E'], None), ('dN', 'J', 'N', ['J', 'N'], None),
                               ('dS', 'J', 'S', bent[::-1], [(0.0, 0.0), (-150.0, 0.0), (-300.0, 150.0)])])
    res = CK.I2(w, r, 'L2', P)
    check('I2: a bent way stored from its far end is read at the junction (passes)', res['pass'], res, bad)
    # the same junction drawn with the west way leaving east of north (the order broken)
    w, r = way_record(nt, nt, [('dE', 'J', 'E', ['J', 'E'], None), ('dN', 'J', 'N', ['J', 'N'], None),
                               ('dS', 'J', 'S', bent, [(0.0, 0.0), (150.0, -150.0), (-300.0, 150.0)])])
    res = CK.I2(w, r, 'L2', P)
    check('I2: a junction whose ways leave in another order fails', not res['pass'], res, bad)
    check('I2: two ways that truly leave together (within I2_tie_deg) have no order to keep',
          CK.same_cyclic_ties([91.0, 273.0, 271.0], [88.0, 269.0, 271.0], P['I2_tie_deg']) and
          not CK.same_cyclic_ties([189.4, 186.6, 42.4], [163.2, 243.4, 84.7], P['I2_tie_deg']), 'ties', bad)



def cover_cases(bad):
    """1.8.1 (clean round): I32, no landmark's mark covers a drawn way the world does not put across the thing (the
    end of the one way that leads to a mark at a dead end excepted), and the group of a footprint's pieces a mark
    stands for (CK.front_group)."""
    from mapladder import checks as CK
    P = PM.defaults()
    # a junction J with ways east (to E) and north (to N), and a dead end D at the end of a way from J: the thing's
    # front is D; its footprint a 20 x 20 square north-east of D, which no true chain crosses
    nodes = {'J': (0.0, 0.0), 'E': (300.0, 0.0), 'N': (0.0, -300.0), 'D': (-200.0, 0.0)}
    ways = [('jE', 'J', 'E', ['J', 'E'], None), ('jN', 'J', 'N', ['J', 'N'], None), ('jD', 'J', 'D', ['J', 'D'], None)]
    w, r = way_record(nodes, nodes, ways)
    ids = {nm: next(n for n in w.G.nodes if np.allclose(w.G.nodes[n]['p'], p)) for nm, p in nodes.items()}

    def setup(front, fp, glyph):
        w.C = SimpleNamespace(items=[{'footprint_px': fp}])          # the content's items: a list, by index
        w.Lambda = [{'id': 'lm', 'members': [0], 'front_node_int': ids[front]}]
        r.glyphs = {'lm': glyph}
        return CK.I32(w, r, 'L3', P)
    fp = box(-230, -60, -210, -40)
    res = setup('D', fp, box(-240, -30, -190, 20))
    check('I32: a mark over the end of the one way that leads to it (a dead end) passes', res['pass'], res, bad)
    res = setup('J', fp, box(-25, -25, 25, 25))
    check('I32: a mark over a junction its ways pass fails', not res['pass'] and res['worst_px'] > 50, res, bad)
    res = setup('D', fp, box(100, -10, 150, 10))
    check('I32: a mark over the middle of a way fails', not res['pass'], res, bad)
    res = setup('D', box(90, -30, 160, 30), box(100, -10, 150, 10))
    check('I32: a way whose true chain crosses the thing may cross its mark', res['pass'], res, bad)
    res = setup('D', fp, box(100, 2, 150, 40))
    check('I32: a mark that only touches a way passes', res['pass'], res, bad)
    # the pieces of a footprint: three pieces, two of them 5 apart (one group), one 40 away near the front (its own)
    pcs = [box(0, 0, 10, 10), box(15, 0, 25, 10), box(60, 0, 70, 10)]
    keep, idx = CK.front_group(pcs, (75.0, 5.0), 20.0)
    check('a mark of a footprint in groups stands for the group at its front', idx == [2] and len(keep) == 1, idx, bad)
    keep, idx = CK.front_group(pcs, (75.0, 5.0), 50.0)
    check('a footprint of one group is marked whole', idx is None and len(keep) == 3, idx, bad)

def apart_world(things, fronts):
    """A world of things {id: (footprint polygon(s), front name)} and front places {name: capture px} for I33 and I34;
    W the identity (page px = capture px), 1 m = 1 px."""
    G = Graph()
    ids = {nm: G.add_node(np.asarray(p, float), kind='junction') for nm, p in fronts.items()}
    items, entries = [], []
    for tid, (fp, front) in things.items():
        items.append({'id': tid, 'footprint_px': fp})
        entries.append({'id': tid, 'members': [len(items) - 1], 'front_node_int': ids.get(front)})
    w = SimpleNamespace(G=G, mpp=1.0, C=SimpleNamespace(items=items), entries=entries, Lambda=entries, hub={})
    return w, ids


def apart_record(marks, nodes=None, edges=()):
    """A record whose drawn items are `marks` [(kind, source, page polygon)] in a 1000 px body."""
    rec = SimpleNamespace(items=[{'kind': k, 'source': s_, 'poly': g} for k, s_, g in marks], body=[0, 0, 1000, 1000],
                          extra={'body_quad': [[0, 0], [1000, 0], [1000, 1000], [0, 1000]]}, k=1.0,
                          nodes=dict(nodes or {}), edges=list(edges),
                          glyphs={s_: g for k, s_, g in marks if k != 'marker'})
    return rec


def apart_cases(bad):
    """1.8.1 (clean round): I33, two marks of different things over each other on the page only where their footprints
    overlap in the world; the placement that keeps them apart (MarkPlace.keep_off: the later mark slides along its own
    place, then shrinks down to a readable size; keep_marks_apart: then the earlier one keeps off the later one's place,
    the attempt drawn again at its own fraction); the centre and area of a mark of a footprint in groups; I34, the
    direction of a mark from its front."""
    from mapladder import checks as CK
    P = PM.defaults()
    body = (0.0, 0.0, 1000.0, 1000.0)

    def square(side):
        return lambda sc: box(-side / 2 * sc, -side / 2 * sc, side / 2 * sc, side / 2 * sc)
    # I33: a and b 30 px apart in the world, their boxes drawn over each other; c inside a (a thing on a table)
    w, ids = apart_world({'a': (box(100, 100, 200, 200), 'fa'), 'b': (box(230, 100, 260, 130), 'fb'),
                          'c': (box(150, 150, 170, 170), 'fa')}, {'fa': (150, 250), 'fb': (245, 250)})
    res = CK.I33(w, apart_record([('landmark', 'a', box(100, 100, 220, 220)), ('landmark', 'b', box(200, 100, 240, 140))]),
                 'L3', P)
    check('I33: two marks over each other whose things lie apart fail', not res['pass'] and res['bad'] == ['a/b'], res,
          bad)
    res = CK.I33(w, apart_record([('landmark', 'a', box(100, 100, 220, 220)), ('landmark', 'c', box(150, 150, 180, 180))]),
                 'L3', P)
    check('I33: a mark over another where the thing stands on the other passes', res['pass'], res, bad)
    res = CK.I33(w, apart_record([('landmark', 'a', box(100, 100, 200, 200)), ('landmark', 'b', box(199, 100, 239, 140))]),
                 'L3', P)
    check('I33: two marks sharing no more than 5 % of the smaller pass', res['pass'], res, bad)
    res = CK.I33(w, apart_record([('landmark', 'a', box(100, 100, 200, 200)), ('marker', 'b', box(180, 180, 210, 210))]),
                 'L2', P)
    check('I33: a numbered marker counts as a mark of its thing', not res['pass'], res, bad)
    w.Lambda = [en for en in w.entries if en['id'] != 'b']
    res = CK.I33(w, apart_record([('landmark', 'a', box(100, 100, 220, 220)), ('building', 'b', box(200, 100, 240, 140))]),
                 'L2', P)
    w.Lambda = w.entries
    check('I33: a thing that is no landmark (a context building, an area) makes no mark', res['pass'], res, bad)
    # the later mark slides along its own place: its place's west part lies under the earlier mark M
    place, M = box(0, 0, 40, 20), box(-50, -50, 25, 70)
    r0 = schem.on_place(square(20), (10.0, 10.0), 1.0, body, [], schem.MarkPlace(place))
    mp = schem.MarkPlace(place).keep_off([M], P['I33_max_page_share'])
    r1 = schem.on_place(square(20), (10.0, 10.0), 1.0, body, [], mp)
    check('keep apart, 1.8.1 before: the glyph on its place drawn over the other mark (the case is reached)',
          r0 is not None and r0[0].intersection(M).area > 0.05 * r0[0].area, r0 and r0[0].bounds, bad)
    check('keep apart: the glyph slides along its place, clear of the other mark',
          r1 is not None and r1[0].intersects(place) and r1[0].intersection(M).area <= 0.05 * r1[0].area,
          r1 and r1[0].bounds, bad)
    check('MarkPlace.keep_off: over the other mark by more than 5 % of the smaller refused, by less taken',
          not mp.ok(box(15, 0, 35, 20)) and mp.ok(box(24.5, 0, 44.5, 20)), 'MarkPlace.ok', bad)
    # then smaller: the place's only free side is a notch 44 x 40 px in the other mark, narrower than the glyph at its
    # kind's smallest scale (54 px); the readable size (I33_min_side_reader_px, reader page = master) is lower
    place, M = box(0, 0, 60, 60), box(-200, -200, 300, 300).difference(box(60, 10, 104, 50))
    sc_, kmin = schem.readable_scales(schem.shrink_scales(1.0, 0.6), square(90), P, 1.0)
    mp = schem.MarkPlace(place).keep_off([M], P['I33_max_page_share'])
    mp.min_scale = kmin
    r = schem.on_place_apart(square(90), (30.0, 30.0), sc_, body, [], mp)
    check('keep apart: readable scales go below the kind\'s smallest, no shorter side under the readable size',
          kmin == 0.6 and sc_[-1] < 0.6 and 90 * sc_[-1] >= P['I33_min_side_reader_px'] - 1e-9 and
          90 * sc_[-1] * 0.88 < P['I33_min_side_reader_px'], sc_, bad)
    check('keep apart: no position at the kind\'s smallest scale, then drawn smaller on its place, apart',
          r is not None and r[1] < 0.6 and r[0].intersects(place) and r[0].intersection(M).area <= 0.05 * r[0].area,
          r and (r[0].bounds, r[1]), bad)
    # keep_marks_apart: a stand-in attempt draws b over a unless asked; asked, b keeps off a when it can (case 1); when
    # it cannot (case 2), a keeps off b's place and b then keeps off a; a pair no round parts (case 3) stops the engine
    w, ids = apart_world({'a': (box(100, 100, 200, 200), 'fa'), 'b': (box(205, 100, 235, 130), 'fb')},
                         {'fa': (150, 250), 'fb': (220, 250)})
    calls = []

    def attempt_for(case):
        def attempt_fn(L_, f_):
            calls.append((f_, L_.w_release, L_.no_stretch))
            av = getattr(L_, 'mark_avoid', None) or {}
            ga = box(100, 100, 215, 215)
            gb = box(205, 100, 235, 130)
            if case == 1 and 'a' in av.get('b', {}).get('marks', ()):
                gb = box(216, 100, 246, 130)
            if case == 2 and 'b' in av.get('a', {}).get('places', ()):
                ga = box(90, 100, 200, 210)
                gb = box(205, 100, 235, 130) if 'a' in av.get('b', {}).get('marks', ()) else gb
            r_ = apart_record([('landmark', 'a', ga), ('landmark', 'b', gb)])
            r_.extra['mark_order'] = ['a', 'b']
            return r_
        return attempt_fn
    Lw = SimpleNamespace(world=w, P=P, lv='L3', mark_avoid=None, w_release=False, no_stretch=False)
    got = {}
    for case in (1, 2, 3):
        del calls[:]
        fn = attempt_for(case)
        first = fn(Lw, 0.5)
        del calls[:]
        try:
            rr = schem.keep_marks_apart(Lw, fn, (first, [], 0.5, 2), ['I33'], lambda *a: None)
            got[case] = (rr[0].extra['marks_apart']['rounds'], list(calls))
        except CK.BlockingFailure as e:
            got[case] = ('stopped', str(e), list(calls))
    check('keep_marks_apart: the later mark keeps off the earlier one, drawn again at its fraction and pass (round 1)',
          got[1][0][-1]['round'] == 1 and got[1][0][0]['keep_off'] == {'b': {'marks': ['a']}} and
          got[1][1] == [(0.5, True, False)] and Lw.mark_avoid is None, got[1], bad)
    check('keep_marks_apart: then the earlier mark keeps off the later one\'s place (round 2)',
          len(got[2][0]) == 2 and got[2][0][1]['keep_off'] == {'a': {'places': ['b']}, 'b': {'marks': ['a']}} and
          not got[2][0][1]['pairs_left'], got[2], bad)
    check('keep_marks_apart: marks no round parts stop the engine (BlockingFailure, I33)',
          got[3][0] == 'stopped' and 'I33' in got[3][1] and len(got[3][2]) == P['I33_rounds'], got[3], bad)
    check('I33 is blocking on the drawn map (BLOCKING_DRAWN) and not a search check (the search takes what it took)',
          'I33' in CK.BLOCKING_DRAWN and all('I33' not in CK.search_checks(lv) for lv in ('L2', 'L3', 'L4')),
          CK.BLOCKING_DRAWN, bad)
    # a footprint of pieces apart (a car park's lots): its mark's centre and area are the front group's at L2-L4
    w, ids = apart_world({'p': ([box(0, 0, 40, 20), box(45, 0, 60, 20), box(200, 0, 300, 20)], 'fp')},
                         {'fp': (310, 30)})
    w.C.items[0]['footprint_px'] = unary_union([box(0, 0, 40, 20), box(45, 0, 60, 20), box(200, 0, 300, 20)])
    g3 = CK.mark_group(w, dict(P, mark_group_gap_m=20.0), 'L3', w.entries[0])
    g1 = CK.mark_group(w, dict(P, mark_group_gap_m=20.0), 'L1', w.entries[0])
    check('a mark of a footprint in groups: its centre and area are the front group\'s (L2-L4); L0, L1 draw all',
          g3 is not None and np.allclose(g3[0], (250, 10)) and abs(g3[1] - 2000) < 1e-6 and g1 is None, (g3, g1), bad)
    # I35 (the direction report, the I34 of the first 1.8.1 drawing): the front F with one way east; the thing north of F (y up the page is -y)
    w, ids = apart_world({'t': (box(-10, -120, 10, -100), 'F'), 'u': (box(-30, -10, 30, 10), 'F')},
                         {'F': (0, 0), 'E': (300, 0)})
    way = {'id': 'fe', 'u': ids['F'], 'v': ids['E'], 'polyline': np.array([[0.0, 0.0], [300.0, 0.0]]),
           'true_pts': np.array([[0.0, 0.0], [300.0, 0.0]]), 'gstar_edges': [], 'chain_nodes': [ids['F'], ids['E']]}
    nodes = {ids['F']: np.array([0.0, 0.0]), ids['E']: np.array([300.0, 0.0])}
    w.Lambda = w.entries[:1]
    res_n = CK.I35(w, apart_record([('landmark', 't', box(-10, -60, 10, -40))], nodes, [way]), 'L3', P)
    res_s = CK.I35(w, apart_record([('landmark', 't', box(-10, 40, 10, 60))], nodes, [way]), 'L3', P)
    w.Lambda = w.entries[1:]
    res_in = CK.I35(w, apart_record([('landmark', 'u', box(-10, 40, 10, 60))], nodes, [way]), 'L3', P)
    check('I35: a mark on the thing\'s side of the way at its front passes, one on the other side fails',
          res_n['pass'] and res_n['marks'] == 1 and not res_s['pass'] and res_s['bad'] == ['t'], (res_n, res_s), bad)
    check('I35: a front inside its footprint has no direction to the thing (not counted)',
          res_in['pass'] and res_in['marks'] == 0, res_in, bad)
    w.Lambda = w.entries[:1]
    other = dict(way, chain_nodes=[ids['E'], ids['E']])      # its chain starts at E, not at the front F
    res_o = CK.I35(w, apart_record([('landmark', 't', box(-10, 40, 10, 60))], nodes, [other]), 'L3', P)
    check('I35: a way whose chain starts at another member of the front\'s place is not read',
          res_o['pass'] and res_o['marks'] == 0, res_o, bad)
    check('params: marks_apart on by default; I33 5 % of the smaller mark; readable 24 reader px; I35 90 deg',
          PM.DEFAULTS.get('marks_apart') is True and P['I33_max_page_share'] == 0.05 and
          P['I33_min_side_reader_px'] == 24.0 and P['I35_max_deg'] == 90.0, 'params', bad)


def thing_cases(bad):
    """1.8.1 (clean round): I34, every mark on its thing and in its room (blocking, geometry of its own); the placement
    that keeps it (MarkPlace, keep_marks_apart's tightened rounds); the three bugs of Gemini's review g5 F3."""
    from shapely.geometry import LineString
    from mapladder import checks as CK
    from mapladder import sketch
    import inspect
    P = PM.defaults()

    def rec_of(marks):
        r = apart_record(marks)
        r.warp = lambda w_: np.asarray(w_, float)       # W the identity, no stored piecewise warp
        r.piecewise = None
        return r
    w, ids = apart_world({'t': (box(100, 100, 140, 140), 'ft'), 'u': (box(150, 150, 190, 190), 'fu')},
                         {'ft': (120, 300), 'fu': (170, 300)})
    w.plaza_recs = [{'id': 'pz1', 'kind': 'enclosed', 'poly_px': box(0, 0, 200, 200)}]
    w.Lambda = w.entries[:1]
    res = CK.I34(w, rec_of([('landmark', 't', box(110, 110, 130, 130))]), 'L3', P)
    check('I34: a mark smaller than its thing\'s image and inside it passes', res['pass'] and res['marks'] == 1,
          res, bad)
    res = CK.I34(w, rec_of([('landmark', 't', box(130, 110, 150, 130))]), 'L3', P)
    check('I34: a smaller mark half outside its thing\'s image fails', not res['pass'] and res['bad'] == ['t/landmark'],
          res, bad)
    res = CK.I34(w, rec_of([('landmark', 't', box(90, 90, 170, 170))]), 'L3', P)
    check('I34: a mark larger than its thing\'s image with its centre in it passes', res['pass'], res, bad)
    res = CK.I34(w, rec_of([('landmark', 't', box(130, 130, 210, 210))]), 'L3', P)
    check('I34: a larger mark with its centre off its thing fails', not res['pass'] and res['rows'][0]['rule'] == 'centre',
          res, bad)
    w.Lambda = w.entries[1:]
    res = CK.I34(w, rec_of([('landmark', 'u', box(130, 130, 195, 195))]), 'L3', P)
    check('I34: a thing in a room: a mark inside the room passes', res['pass'], res, bad)
    res = CK.I34(w, rec_of([('landmark', 'u', box(120, 120, 220, 220))]), 'L3', P)
    check('I34: a thing in a room: a mark 64 % in its room fails (90 %)', not res['pass'] and
          res['rows'][0]['regions'] == ['pz1'], res, bad)
    check('I34 is blocking on the drawn map and not a search check', 'I34' in CK.BLOCKING_DRAWN and
          all('I34' not in CK.search_checks(lv) for lv in ('L2', 'L3', 'L4')) and P['I34_room_share'] == 0.9 and
          P['I34_inside_max_out'] == 0.1 and P['I34_own_share'] == 0.5, CK.BLOCKING_DRAWN, bad)
    check('I34: a room holds a thing when it holds half its footprint or more',
          CK.holds_thing(box(0, 0, 200, 200), box(150, 150, 250, 190), 0.5) and
          not CK.holds_thing(box(0, 0, 200, 200), box(170, 150, 250, 190), 0.5), 'holds_thing', bad)
    # the placement keeps it: MarkPlace with the thing's image (core) and its room (own)
    mp = schem.MarkPlace(box(100, 100, 140, 140), core=box(100, 100, 140, 140), own=None, P=P, k=1.0)
    check('MarkPlace (I34): inside its thing passes, half outside fails, a larger glyph needs its centre on it',
          mp.ok(box(110, 110, 130, 130)) and not mp.ok(box(125, 110, 145, 130)) and mp.ok(box(90, 90, 170, 170)) and
          not mp.ok(box(120, 120, 200, 200)), 'MarkPlace', bad)
    mpt = schem.MarkPlace(box(100, 100, 140, 140), core=box(100, 100, 140, 140), own=None, P=P, k=1.0, tight=2)
    check('MarkPlace (I34): a tightened place asks more (the glyph 3 px into the thing\'s edge fails at round 2)',
          mp.ok(box(97, 110, 117, 130)) and not mpt.ok(box(97, 110, 117, 130)) and mpt.ok(box(110, 110, 130, 130)),
          'tight', bad)
    co = schem.core_offsets(mp, (300.0, 300.0))
    check('core_offsets: points of the thing\'s image, nearest the centre first',
          co and all(box(100, 100, 140, 140).contains(Point(300 + dx, 300 + dy)) for dx, dy in co) and
          np.hypot(*co[0]) <= np.hypot(*co[-1]), co[:3], bad)
    # keep_marks_apart's I34 rounds: a stand-in attempt draws t off its thing unless its place is tightened
    w.Lambda = w.entries[:1]
    calls = []

    def attempt_fn(L_, f_):
        calls.append(dict(getattr(L_, 'mark_tight', None) or {}))
        on = (getattr(L_, 'mark_tight', None) or {}).get('t', 0) >= 1
        r_ = rec_of([('landmark', 't', box(110, 110, 130, 130) if on else box(150, 110, 170, 130))])
        r_.extra['mark_order'] = ['t']
        return r_
    Lw = SimpleNamespace(world=w, P=P, lv='L3', mark_avoid=None, mark_tight=None, w_release=False, no_stretch=False)
    first = attempt_fn(Lw, 0.5)
    del calls[:]
    rr = schem.keep_marks_apart(Lw, attempt_fn, (first, [], 0.5, 2), [], lambda *a: None)
    mt = rr[0].extra.get('marks_tightened') or {}
    check('keep_marks_apart (I34): a mark off its thing is drawn again on a tightened place until it is on it',
          mt.get('tight') == {'t': 1} and calls == [{'t': 1}] and not mt.get('off_left') and Lw.mark_tight is None,
          (mt, calls), bad)
    r0 = rec_of([('landmark', 't', box(110, 110, 130, 130))])
    check('keep_marks_apart: an attempt with every mark on its thing and apart is taken as it is',
          schem.keep_marks_apart(Lw, attempt_fn, (r0, [], 0.5, 2), [], lambda *a: None)[0] is r0, 'kept', bad)
    # Gemini g5 F3 (a): the level's minor is set before any mark's place is made (way_cover_info reads it)
    src = inspect.getsource(sketch.attempt)
    check('bug (a): sketch.attempt sets rec.extra[\'minor\'] before it makes the first mark\'s place',
          0 <= src.find("rec.extra['minor'] = {'branch_sets'") < src.find('mark_place_of('), 'order', bad)
    # (b) keep_on_place: a glyph a fallback drew on its place over an obstacle is placed again clear of it; a glyph the
    # search found is kept as before
    mp2 = schem.MarkPlace(box(0, 0, 300, 300))
    hard = [box(0, 0, 60, 60)]
    sa = lambda sc: box(-15 * sc, -15 * sc, 15 * sc, 15 * sc)  # noqa: E731
    g0 = box(10, 10, 40, 40)
    r_fb = schem.keep_on_place_search(g0, True, False, sa, (25.0, 25.0), [1.0, 0.8], (0, 0, 1000, 1000), hard, mp2,
                                      None, [])
    r_se = schem.keep_on_place_search(g0, True, True, sa, (25.0, 25.0), [1.0, 0.8], (0, 0, 1000, 1000), hard, mp2,
                                      None, [])
    check('bug (b): a fallback glyph on its place over an obstacle is placed again clear of it; a found one is kept',
          isinstance(r_fb, tuple) and not r_fb[0].intersects(hard[0]) and r_se is True, (r_fb and r_fb[0].bounds, r_se),
          bad)
    # (c) _cut_own_end on a line along the border of its own end (collinear): no GEOSException
    try:
        out = CK._cut_own_end(LineString([(50, 0), (100, 0), (200, 0)]), box(0, 0, 100, 100), True)
        ok = True
    except Exception as e:      # noqa: BLE001
        out, ok = repr(e), False
    check('bug (c): _cut_own_end on a line along its end\'s border cuts without an error', ok, out, bad)


def ink_cases(bad):
    """1.8.1 (clean round): the marks kept on a thin thing's image (a mark wider than the image keeps its centre in
    it), the size order giving way to a mark kept on its thing (i10_scales keep), and the ink record (inkrec, the
    label raster render.TEE fills beside the page: polygons with their holes, gaps, the hub's cut)."""
    from shapely.geometry import LineString
    from mapladder import checks as CK
    from mapladder import inkrec as IR
    from mapladder import render as RN
    P = PM.defaults()
    # a thin image (a sliver along a wall, 6 px wide): a 20 px square has a smaller area but cannot lie inside it
    core = box(0, 0, 200, 6)
    sq = box(90, -7, 110, 13)
    check('I34: a mark wider than its thing\'s image counts as larger', CK.mark_larger(sq, core) and sq.area < core.area,
          [CK.mark_width(sq), CK.fit_width(core)], bad)
    from shapely.affinity import translate
    res = CK.mark_on_thing(sq, core, None, P, 1.0)
    check('I34: a wider mark with its centre in a thin image is on its thing', bool(res[0]), list(res), bad)
    res = CK.mark_on_thing(translate(sq, 0, 20), core, None, P, 1.0)
    check('I34: a wider mark with its centre off a thin image is off it', not res[0], list(res), bad)
    mp = schem.MarkPlace(core.buffer(30), core=core, own=None, P=P, k=1.0)
    check('MarkPlace: a wider glyph keeps its centre on a thin image', mp.on_thing(sq) and
          not mp.on_thing(translate(sq, 0, 20)), 'on_thing', bad)
    # i10_scales: with `keep` the smaller scales follow the ones the size order allows
    r_ = apart_record([])
    r_.glyphs = {}
    # drawn so far: a larger thing at 400 px2 and a smaller one at 100 px2; this one (100 m2) between them: 1.5 only
    r_.extra['footprint_glyphs'] = {'big': {'true_m2': 400.0, 'page_px2': 400.0},
                                    'small': {'true_m2': 25.0, 'page_px2': 100.0}}
    shape_at = lambda sc: box(0, 0, 10 * sc, 10 * sc)
    scl = [3.0, 2.5, 2.0, 1.5, 1.0, 0.8, 0.6]
    sc0 = schem.i10_scales(r_, scl, shape_at, 100.0, 'k', P['I10_area_factor'])
    sc1 = schem.i10_scales(r_, scl, shape_at, 100.0, 'k', P['I10_area_factor'], keep=True)
    check('i10_scales: keep adds the smaller scales after the ones the order allows',
          sc0 == [1.5] and sc1 == [1.5, 1.0, 0.8, 0.6],
          [sc0, sc1], bad)
    # the ink record's polygons: a ring of ink keeps its hole; a gap stays a gap
    m = np.zeros((60, 60), bool)
    m[10:50, 10:50] = True
    m[16:44, 16:44] = False
    ps = IR.mask_polys(m)
    check('inkrec: a closed ring of ink is one polygon with its hole', len(ps) == 1 and len(ps[0].interiors) == 1 and
          abs(ps[0].area - (40 * 40 - 28 * 28)) <= 2.0, [q.area for q in ps], bad)
    enc = IR.polygons(ps[0], simplify=0)
    check('inkrec: a polygon is [exterior, hole] of closed rings', len(enc) == 1 and len(enc[0]) == 2 and
          all(r[0] == r[-1] for r in enc[0]), enc, bad)
    m[28:32, 10:16] = False
    ps = IR.mask_polys(m)
    check('inkrec: a ring cut by a gap has no hole', len(ps) == 1 and not ps[0].interiors, 'holes', bad)
    # the label raster: a stroke drawn with render.TEE set inks the same pixels into the label, the page unchanged
    a = np.zeros((80, 80), np.uint8)
    b = np.zeros((80, 80), np.uint8)
    lab = np.zeros((80, 80), np.uint16)
    pts, w = np.array([[10.0, 10.0], [70.0, 40.0]]), np.array([6.0, 6.0])
    RN.draw_poly_stroke(a, pts, w)
    RN.TEE = (lab, 7)
    try:
        RN.draw_poly_stroke(b, pts, w)
    finally:
        RN.TEE = None
    hit = (lab == 7) & (b > 0)
    check('render.TEE: the label raster takes the stroke, the page is drawn as without it',
          np.array_equal(a, b) and hit.sum() >= 0.8 * (lab == 7).sum() and (lab == 7).sum() > 100,
          [int((lab == 7).sum()), int(hit.sum())], bad)
    lp = IR.label_polys(lab, 7)
    check('inkrec: the label\'s ink as polygons', len(lp) == 1 and Polygon(lp[0][0]).buffer(0).area >= 0.9 * (lab == 7).sum(),
          len(lp), bad)
    # the gaps of an outline drawn as two pieces of a square ring
    ring = np.array([[0, 0], [100, 0], [100, 100], [0, 100]], float)
    pcs = [np.array([[10, 0], [100, 0], [100, 100], [0, 100], [0, 60]], float), np.array([[0, 40], [0, 0]], float)]
    gp = IR.gaps(ring, pcs)
    check('inkrec: an outline\'s gaps between its pieces', len(gp) == 2 and
          sorted(round(np.hypot(*(np.array(g[1]) - np.array(g[0]))), 1) for g in gp) == [10.0, 20.0], gp, bad)
    # the hub's band cut where its ways meet it
    band = Point(0, 0).buffer(54).difference(Point(0, 0).buffer(46))
    cut, ops = IR.hub_cut(IR.polygons(band, simplify=0), (0.0, 0.0), [np.array([50.0, 0.0]), np.array([0.0, -50.0])],
                          8.0)
    check('inkrec: the hub\'s band cut at each way, an opening each', cut is not None and len(ops) == 2 and
          not cut.contains(Point(50, 0)) and not cut.contains(Point(0, -50)) and cut.contains(Point(-50, 0)) and
          getattr(cut, 'geom_type', '') in ('MultiPolygon', 'Polygon') and len(getattr(cut, 'geoms', [cut])) == 2,
          [len(ops), getattr(cut, 'geom_type', None)], bad)


def main():
    bad = []
    # the hub's group (a square of four places, all roots of the hub tree) holds two landmarks' fronts, h1 nearer the
    # centre than h2; an exit beyond h0 and a third landmark beyond h2
    hub_world = ({'h0': ((0, 0), 'junction'), 'h1': ((80, 20), 'junction'), 'h2': ((100, 100), 'junction'),
                  'h3': ((0, 100), 'junction'), 'a': ((-100, 0), 'junction'), 'x0': ((-200, 0), 'boundary_exit'),
                  'b': ((200, 100), 'junction'), 'f3': ((300, 100), 'junction')},
                 [('h0', 'h1', 'walkway'), ('h1', 'h2', 'walkway'), ('h2', 'h3', 'walkway'), ('h3', 'h0', 'walkway'),
                  ('h0', 'a', 'walkway'), ('a', 'x0', 'walkway'), ('h2', 'b', 'walkway'), ('b', 'f3', 'walkway')])
    args = dict(hub=['h0', 'h1', 'h2', 'h3'], roots=['h0', 'h1', 'h2', 'h3'], fronts=['h1', 'h2', 'f3'],
                exits=['x0'], centre=(50.0, 50.0))
    world, ids = world_of(*hub_world)
    grp, m, f = l4(world, ids, **args)
    fl = faults(m, f)
    check('hub with two fronts: every front its own place, on the minor, the minor connected', not fl, fl, bad)
    hb = m['branch_sets'].get(m['hub_place'], [])
    check('hub with two fronts: the hub keeps the front nearest its centre', ids['h1'] in hb and ids['h2'] not in hb,
          'the hub holds %s' % sorted(hb), bad)
    check('hub with two fronts: the hub tree\'s roots are in the hub\'s piece', set(grp['roots']) <= set(grp['hub_group']),
          'roots outside the hub', bad)
    world, ids = world_of(*hub_world)
    _, m0, f0 = l4(world, ids, keep_roots_to_hub=False, **args)
    check('hub with two fronts, roots not kept to the hub (the engine before round 3): the minor breaks',
          bool(faults(m0, f0)), 'the synthetic world does not reach the case', bad)
    # a plaza (a room) holds two landmarks' fronts p0 and p2; the hub is r0, an exit beyond p2
    world, ids = world_of({'r0': ((100, 100), 'junction'), 'p0': ((0, 0), 'junction'), 'p1': ((100, 0), 'junction'),
                           'p2': ((200, 0), 'junction'), 'x1': ((300, 0), 'boundary_exit')},
                          [('r0', 'p1', 'walkway'), ('p0', 'p1', 'walkway'), ('p1', 'p2', 'walkway'),
                           ('p2', 'x1', 'walkway')])
    grp, m, f = l4(world, ids, hub=['r0'], roots=['r0'], fronts=['p0', 'p2'], exits=['x1'],
                   pzs=[{'id': 'pzT', 'hub': False, 'enclosed': True, 'members': ['p0', 'p1', 'p2']}])
    fl = faults(m, f)
    check('plaza with two fronts: split, every front its own place, the minor connected',
          not fl and grp['plazas_split'] == ['pzT'] and not grp['enclosed'], fl or grp['plazas_split'], bad)
    # a crossing joins two landmarks' fronts q0 and q1 (the two sides of a road)
    world, ids = world_of({'r': ((100, 0), 'junction'), 'q0': ((0, 0), 'junction'), 'q1': ((0, 50), 'junction'),
                           'x2': ((-100, 50), 'boundary_exit')},
                          [('r', 'q0', 'walkway'), ('q0', 'q1', 'crossing'), ('q1', 'x2', 'walkway')])
    grp, m, f = l4(world, ids, hub=['r'], roots=['r'], fronts=['q0', 'q1'], exits=['x2'])
    fl = faults(m, f)
    check('crossing between two fronts: the contraction refused and recorded, every front its own place',
          not fl and [sorted(x) for x in m['named_merges_refused']] == [sorted([ids['q0'], ids['q1']])],
          fl or m['named_merges_refused'], bad)
    # I3: a way from the front p0 = (0, 0) toward q = (0, 10)
    p0, q = np.array([0.0, 0.0]), np.array([0.0, 10.0])
    end = box(-2, -10, 2, -6)
    check('I3: a landmark at the end of its way has no side', schem.at_way_end(p0, q, (0.0, -8.0), end),
          'a side kept', bad)
    check('I3: a landmark beside its way keeps its side',
          not schem.at_way_end(p0, q, (10.0, 5.0), box(8, 3, 12, 7)), 'no side', bad)
    check('I3: a landmark behind the front but off the way\'s line keeps its side',
          not schem.at_way_end(p0, q, (6.0, -8.0), box(4, -10, 8, -6)), 'no side', bad)
    room_cases(bad)
    place_cases(bad)
    way_cases(bad)
    cover_cases(bad)
    apart_cases(bad)
    thing_cases(bad)
    ink_cases(bad)
    legend_area_cases(bad)
    plan_cases(bad)
    print('%d check(s) failed' % len(bad) if bad else 'every check holds')
    return 1 if bad else 0


if __name__ == '__main__':
    sys.exit(main())
