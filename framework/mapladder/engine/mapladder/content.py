"""Level content bounds of 4.2: the L3 main walkway network (the hub tree, or a recorded switch), the minor every
sketch level draws (places, lines) and the L4 minor."""
import collections
import heapq
import itertools
import math

import numpy as np
from shapely.geometry import Point, Polygon

from . import words as WD
from .graph import path_nodes_edges
from .surface import edt
from .util import real_turns, resample_polyline
from .params import um


def shortest(G, mpp, allowed=None):
    """All-pairs shortest walks restricted to allowed edges: returns a function (a, b) -> (length, nodes, edges)."""
    cache = {}

    def f(a, b):
        if a not in cache:
            cache[a] = G.dijkstra(a, mpp, allowed_edges=allowed)
        dist, prev = cache[a]
        if b not in dist:
            return math.inf, None, None
        ns, es = path_nodes_edges(prev, a, b)
        return dist[b], ns, es
    return f


def l3_network(world, terminals, mode, stretch):
    """4.2 L3: pairs of terminals from the nearest to the farthest by shortest walk in G* (ties by node ids); add a
    pair's shortest walk only when the ways kept so far give no walk within stretch times it."""
    G, mpp = world.G, world.mpp
    terms = sorted(set(terminals))
    sp = shortest(G, mpp)
    pairs = []
    for a, b in itertools.combinations(terms, 2):
        L, ns, es = sp(a, b)
        if math.isfinite(L):
            pairs.append((L, a, b, es))
    pairs.sort(key=lambda t: (round(t[0], 6), t[1], t[2]))
    kept = set()
    log = []
    if mode == 'all':
        kept = set(G.edges)
    else:
        for L, a, b, es in pairs:
            if mode == 'shortest_walks':
                kept |= set(es)
                continue
            if kept:
                Lk, _, _ = shortest(G, mpp, allowed=kept)(a, b)
            else:
                Lk = math.inf
            if Lk <= stretch * L + 1e-9:
                log.append({'pair': [a, b], 'walk_m': round(L, 2), 'kept_walk_m': round(Lk, 2), 'added': False})
                continue
            kept |= set(es)
            log.append({'pair': [a, b], 'walk_m': round(L, 2), 'kept_walk_m': (round(Lk, 2) if math.isfinite(Lk)
                                                                                else None), 'added': True})
    keep_nodes = sorted({G.edges[e]['a'] for e in kept} | {G.edges[e]['b'] for e in kept} | set(terms))
    drop_edges = sorted(set(G.edges) - kept)
    return {'mode': mode, 'stretch': stretch, 'terminals': terms, 'keep_edges': sorted(kept), 'keep_nodes': keep_nodes,
            'drop_edges': drop_edges, 'pairs': log}


def loop_chains(world, kept, terminals, groups, exclude=()):
    """4.2 L3 under l3_network = hub_tree_loops: the ways that close a loop between two places the hub tree draws.
    Over G* without the excluded ways (lawn walks, removed second pavements) and without its dead ends that lead to no
    place of the network or terminal (C.2), a CLOSURE is a chain of ways outside the kept network whose inner nodes are
    off the network with two such ways each, and whose two ends are nodes of the network in different places (a plaza
    or the hub's branch set is one place). Returns the closures, shortest first:
    [{'ends': (a, b), 'edges': [...], 'length_m': ...}]."""
    G, mpp = world.G, world.mpp
    kept = set(kept)
    knodes = nodes_of(G, kept)
    place = {}
    for i, gr in enumerate(groups):
        for n in gr:
            place.setdefault(n, ('group', i))
    on = knodes | {n for gr in groups if set(gr) & knodes for n in gr}
    usable = prune_dead_ends(G, set(G.edges) - set(exclude), on | set(terminals))
    cand = usable - kept
    A = collections.defaultdict(list)
    for e in sorted(cand):
        A[G.edges[e]['a']].append(e)
        A[G.edges[e]['b']].append(e)
    seen, out = set(), []
    for e0 in sorted(cand):
        if e0 in seen:
            continue
        d0 = G.edges[e0]
        start = d0['a'] if d0['a'] in on else (d0['b'] if d0['b'] in on else None)
        if start is None:
            continue
        chain, cur, e, end = [], start, e0, None
        while True:
            chain.append(e)
            nxt = G.other(e, cur)
            if nxt in on:
                end = nxt
                break
            if len(A[nxt]) != 2:
                break
            e = A[nxt][0] if A[nxt][1] == e else A[nxt][1]
            cur = nxt
            if e in chain:
                break
        seen.update(chain)
        if end is not None and place.get(start, start) != place.get(end, end):
            out.append({'ends': (start, end), 'edges': chain,
                        'length_m': float(sum(G.length(x, mpp) for x in chain))})
    out.sort(key=lambda c: (round(c['length_m'], 6), sorted(c['edges'])))
    return out


def chain_pts(G, nodes, edges):
    """Concatenated world polyline of a chain of G* edges following the node sequence (jumps across contracted
    joints are kept as straight steps)."""
    out = []
    cur = nodes[0]
    for e in edges:
        d = G.edges[e]
        if d['a'] == cur:
            p = d['pts']
            cur = d['b']
        elif d['b'] == cur:
            p = d['pts'][::-1]
            cur = d['a']
        else:
            # contracted joint: orient by proximity
            pa, pb = d['pts'][0], d['pts'][-1]
            last = out[-1] if out else G.nodes[cur]['p']
            if np.hypot(*(pa - last)) <= np.hypot(*(pb - last)):
                p = d['pts']
                cur = d['b']
            else:
                p = d['pts'][::-1]
                cur = d['a']
        if out:
            out.extend(p[1:] if np.hypot(*(p[0] - out[-1])) < 1e-6 else p)
        else:
            out.extend(p)
    return np.array(out)


def multi_dijkstra(G, mpp, sources, allowed=None):
    """Shortest walks from the nearest of several sources (ties by node id): (dist, prev)."""
    A = G.adj()
    dist, prev, pq = {}, {}, []
    for x in sorted(set(sources)):
        dist[x] = 0.0
        pq.append((0.0, x))
    heapq.heapify(pq)
    while pq:
        dd, x = heapq.heappop(pq)
        if dd > dist.get(x, math.inf):
            continue
        for e in A[x]:
            if allowed is not None and e not in allowed:
                continue
            y = G.other(e, x)
            nd = dd + G.length(e, mpp)
            if nd < dist.get(y, math.inf) - 1e-12:
                dist[y] = nd
                prev[y] = (x, e)
                heapq.heappush(pq, (nd, y))
    return dist, prev


def walk_back(prev, t):
    """The edges of the walk that ends at t (from its source), in order from the source."""
    es = []
    while t in prev:
        t, e = prev[t]
        es.append(e)
    return es[::-1]


def plazas(world):
    """4.2 L3 "a plaza is one place": the square hub (B.6: its nodes inside its outline or within square_entry_u of it)
    and every other square of B.2 with its members, the G* nodes inside its outline or within square_entry_u of it;
    each the largest piece of those joined by ways of G* between them (most members, then the lowest node id), never
    an exit; the place stands at the square's centre."""
    G, P, mpp, hub = world.G, world.P, world.mpp, world.hub
    A = G.adj()

    def piece(inside):
        pieces, seen = [], set()
        for n0 in sorted(inside):
            if n0 in seen:
                continue
            comp, st = [], [n0]
            seen.add(n0)
            while st:
                x = st.pop()
                comp.append(x)
                for e in A[x]:
                    y = G.other(e, x)
                    if y in inside and y not in seen:
                        seen.add(y)
                        st.append(y)
            pieces.append(sorted(comp))
        return max(pieces, key=lambda c_: (len(c_), -c_[0])) if pieces else []
    # an exit is never inside a plaza's place: the way that leaves the frame there keeps its own arrow (B.5)
    out, taken = [], {n for n, nd in G.nodes.items() if nd['kind'] == 'boundary_exit'}
    if hub['kind'] == WD.HUB_SQUARE and hub.get('ring_nodes'):
        ms = piece(set(hub['ring_nodes']) - taken)
        if ms:
            taken |= set(ms)
            out.append({'id': hub.get('square_id'), 'members': ms, 'hub': True, 'area_m2': hub.get('area_m2'),
                        'centre_px': np.asarray(hub['centre_px'], float),
                        'zone_px': Polygon(np.asarray(hub['outline_px'], float)).buffer(um(P, 'square_entry_u') / mpp)})
    items = sorted((it for it in world.C.items if it['kind'] == WD.SQUARE and not it.get('context')),
                   key=lambda it: (-it['area_m2'], it['id']))
    for it in items:
        poly = it['footprint_px']
        zone = poly.buffer(um(P, 'square_entry_u') / mpp)
        ms = piece({n for n, nd in G.nodes.items() if n not in taken and zone.contains(Point(*nd['p']))})
        if not ms:
            continue
        taken |= set(ms)
        out.append({'id': it['id'], 'members': ms, 'hub': False, 'area_m2': it['area_m2'],
                    'centre_px': np.array(poly.centroid.coords[0], float), 'zone_px': zone})
    # 1.5.0: every ENCLOSED plaza of B.1 in G* (a room, a courtyard) is one place too: its members the G* nodes inside
    # its outline or within enclosed_bound_u of it; drawn at L3 and L4 as its outline with gaps (D.4, D.5)
    for z in getattr(world, 'plaza_recs', []):
        if z['kind'] != 'enclosed' or not z['in_gstar'] or z['poly_px'].is_empty:
            continue
        zone = z['poly_px'].buffer(um(P, 'enclosed_bound_u') / mpp)
        ms = piece({n for n, nd in G.nodes.items() if n not in taken and zone.contains(Point(*nd['p']))})
        if not ms:
            continue
        taken |= set(ms)
        out.append({'id': z['id'], 'members': ms, 'hub': False, 'enclosed': True, 'area_m2': z['area_m2'],
                    'centre_px': np.asarray(z['centre_px'], float), 'zone_px': zone, 'rec': z})
    return out


def outlines_in(pzs, m):
    """The enclosed plazas a minor `m` holds as places (a kept line enters them): each outline is one line (4.2
    LINES)."""
    placed = {n for p in m['places'] for n in m['branch_sets'][p]}
    return [z for z in pzs if z.get('enclosed') and set(z['members']) & placed]


def hub_roots(world, pzs):
    """Where the hub tree starts (4.2 L3), the hub as ONE place: a ring or island hub's branch set (B.6: the ring nodes
    the ways around it join, with the nodes contracted into them; each terminal's walk leaves it at the arm terminal
    nearest to that terminal; a ring node across an uncrossed carriageway is beside the circle, not the hub), else its
    arm terminals; a square hub's plaza (any of its members); a point hub's node."""
    hub = world.hub
    if hub['kind'] == WD.HUB_SQUARE:
        hp = next((z for z in pzs if z['hub']), None)
        if hp is not None:
            return list(hp['members'])
    if hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND) and hub.get('branch_set_L4'):
        return sorted(set(hub['branch_set_L4']))
    return sorted(set(hub.get('arm_terminals', [])))


def hub_inner(G, members):
    """The ways of G* inside a place (both ends among its members)."""
    ms = set(members)
    return {e for e, d in G.edges.items() if d['a'] in ms and d['b'] in ms and d['a'] != d['b']}


def exit_choice(world, roots):
    """One exit per road and per footpath (B.5, the way exit L4 keeps; 4.2 L3's terminals): a road's way exit with
    the shortest walk in G* to the hub (its roots; ties by node id), each footpath's own way exit. Returns (the kept
    exit nodes, {road id or footpath_<node>: node})."""
    G, mpp = world.G, world.mpp
    dist, _ = multi_dijkstra(G, mpp, roots) if roots else ({}, {})
    kept, choice = [], {}
    for r in world.roads:
        cands = [n for n in r['way_exits'] if n in G.nodes]
        if not cands:
            continue
        best = min(cands, key=lambda n: (dist.get(n, math.inf), n))
        kept.append(best)
        choice[r['id']] = best
    for ex in world.exits:
        if ex['kind'] == WD.EXIT_FOOTPATH:
            kept.append(ex['node'])
            choice['footpath_%d' % ex['node']] = ex['node']
    return sorted(set(kept)), choice


def _on_share(world, e, mask_fn):
    """The share of a way's length (sampled every resample_u) where mask_fn holds."""
    pts = resample_polyline(world.G.edges[e]['pts'], um(world.P, 'resample_u') / world.mpp)
    N = world.N
    iu = np.clip(np.round(pts[:, 0]).astype(int), 0, N - 1)
    iv = np.clip(np.round(pts[:, 1]).astype(int), 0, N - 1)
    return float(np.mean(mask_fn(iv, iu))) if len(pts) else 0.0


def way_classes(world):
    """The street ways (walkways along a road: at least half of the way within sidewalk_band_u of the road surface,
    B.5's band of a road's sidewalks) and the lawn walks (ways other than an access stub to a front with at least half
    of their length on lawn: 4.2 "a lawn is a word, never a walk")."""
    G, s, P = world.G, world.surf, world.P
    road_d = edt(~s.road) * world.mpp
    lawn = s.lawn & ~s.walkable
    street, lawn_w = set(), set()
    for e, d in sorted(G.edges.items()):
        if d['kind'] == 'walkway' and _on_share(world, e, lambda v, u: road_d[v, u] <= um(P, 'sidewalk_band_u')) >= 0.5:
            street.add(e)
        if not d.get('access') and _on_share(world, e, lambda v, u: lawn[v, u]) >= 0.5:
            lawn_w.add(e)
    return street, lawn_w


def hub_tree(world, roots, terminals, exclude=()):
    """4.2 L3 HUB TREE: the union of the shortest walks in G* from the hub (its roots) to each terminal, avoiding the
    excluded ways where a walk without them exists. Returns (kept edges, {terminal: walk edges}, unreachable)."""
    G, mpp = world.G, world.mpp
    allowed = set(G.edges) - set(exclude)
    dist, prev = multi_dijkstra(G, mpp, roots, allowed)
    dist_all = prev_all = None
    kept, walks, lost = set(), {}, []
    for t in sorted(set(terminals)):
        if t in dist:
            es = walk_back(prev, t)
        else:
            if dist_all is None:
                dist_all, prev_all = multi_dijkstra(G, mpp, roots)
            if t not in dist_all:
                lost.append(t)
                continue
            es = walk_back(prev_all, t)
        walks[t] = es
        kept |= set(es)
    return kept, walks, lost


def nodes_of(G, edges):
    out = set()
    for e in edges:
        out.add(G.edges[e]['a'])
        out.add(G.edges[e]['b'])
    return out


def street_closures(world, kept, street, groups):
    """4.2 L3: every street way that joins two kept nodes directly (not inside one plaza), so that a street loop a
    visitor sees stays closed."""
    G = world.G
    kn = nodes_of(G, kept)
    owner = {m: i for i, g in enumerate(groups) for m in g}
    out = []
    for e in sorted(street - set(kept)):
        d = G.edges[e]
        if d['a'] == d['b'] or d['a'] not in kn or d['b'] not in kn:
            continue
        if owner.get(d['a']) is not None and owner.get(d['a']) == owner.get(d['b']):
            continue
        out.append(e)
    return out


def _chains(G, edges, places_fn, find=lambda n: n):
    """The chains of a set of ways between places (after `find` contraction): [(place a, place b, edges, nodes)]."""
    A = collections.defaultdict(list)
    ce = {}
    for e in sorted(edges):
        d = G.edges[e]
        a, b = find(d['a']), find(d['b'])
        if a == b:
            continue
        ce[e] = (a, b)
        A[a].append(e)
        A[b].append(e)
    places = {n for n in A if len(A[n]) != 2 or places_fn(n)}
    used, out = set(), []
    for p in sorted(places):
        for e in sorted(A[p]):
            if e in used:
                continue
            es, ns, cur = [], [p], p
            while True:
                used.add(e)
                es.append(e)
                a, b = ce[e]
                cur = b if a == cur else a
                ns.append(cur)
                if cur in places:
                    break
                nxt = [x for x in A[cur] if x not in used]
                if not nxt:
                    break
                e = nxt[0]
            out.append((p, cur, es, ns))
    return out


def one_pavement(world, kept, terminals, usage, street, ratio):
    """4.2 L3 ONE PAVEMENT PER STREET: with every crossing contracted (the two sides of a road at a junction one
    place), two chains of street ways that join the same two places with walked lengths within `ratio` of each other
    are the two pavements of one street: the one more hub-to-terminal walks use is kept (ties: the shorter, then the
    lower first way id), the other removed. Returns (kept edges, removed chains)."""
    G, mpp = world.G, world.mpp
    parent = {n: n for n in G.nodes}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    exits = {n for n, nd in G.nodes.items() if nd['kind'] == 'boundary_exit'}
    for e in sorted(kept):
        d = G.edges[e]
        if d['kind'] == 'crossing' and d['a'] not in exits and d['b'] not in exits:
            ra, rb = find(d['a']), find(d['b'])
            if ra != rb:
                parent[max(ra, rb)] = min(ra, rb)
    tset = {find(t) for t in terminals}
    groups = collections.defaultdict(list)
    for a, b, es, _ in _chains(G, kept, lambda n: n in tset, find):
        if a != b and all(x in street for x in es):
            groups[tuple(sorted((a, b)))].append(es)
    removed = []
    kept = set(kept)
    for key in sorted(groups):
        cs = groups[key]
        while len(cs) >= 2:
            cs.sort(key=lambda es: (-max(usage.get(x, 0) for x in es), sum(G.length(x, mpp) for x in es), min(es)))
            best = cs[0]
            Lb = sum(G.length(x, mpp) for x in best)
            twin = next((c for c in cs[1:] if max(Lb, sum(G.length(x, mpp) for x in c)) <=
                         ratio * min(Lb, sum(G.length(x, mpp) for x in c))), None)
            if twin is None:
                break
            kept -= set(twin)
            removed.append(twin)
            cs.remove(twin)
    return kept, removed


def prune_dead_ends(G, kept, protect):
    """Remove dead ends that lead to nothing kept (C.2): a way whose end node has no other kept way and is not
    protected, repeatedly."""
    kept = set(kept)
    while True:
        deg = collections.Counter()
        for e in kept:
            d = G.edges[e]
            deg[d['a']] += 1
            deg[d['b']] += 1
        gone = [e for e in sorted(kept) if any(deg[x] == 1 and x not in protect for x in (G.edges[e]['a'],
                                                                                          G.edges[e]['b']))]
        if not gone:
            return kept
        kept -= set(gone)


def walk_to(world, src, kept_nodes, exclude=()):
    """1.8.0 (4.2 L3): the shortest walk in G* from `src` to the nearest of `kept_nodes` (ties by node id), avoiding
    the excluded ways (lawn walks) where a walk without them exists. Returns its edges ([] when src is one of them) or
    None when no walk exists."""
    G, mpp = world.G, world.mpp
    kn = set(kept_nodes)
    if src in kn:
        return []
    for allowed in ((set(G.edges) - set(exclude)) if exclude else None, None):
        dist, prev = multi_dijkstra(G, mpp, [src], allowed)
        best = min((n for n in kn if n in dist), key=lambda n: (dist[n], n), default=None)
        if best is not None:
            return walk_back(prev, best)
        if allowed is None:
            break
    return None


def components(G, edges, extra=()):
    """The pieces of a set of ways (and of the extra nodes, each its own piece when no way meets it): a list of node
    sets, sorted by their smallest node id."""
    parent = {}

    def find(x):
        parent.setdefault(x, x)
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for e in sorted(edges):
        a, b = find(G.edges[e]['a']), find(G.edges[e]['b'])
        if a != b:
            parent[max(a, b)] = min(a, b)
    for n in extra:
        find(n)
    out = collections.defaultdict(set)
    for n in list(parent):
        out[find(n)].add(n)
    return [out[k] for k in sorted(out, key=lambda r: min(out[r]))]


def connect(world, kept, anchor, extra=(), exclude=()):
    """1.8.0 (2.1: every level is connected): the pieces of the kept ways (with the extra nodes: terminals that must
    be on it) joined to the piece that holds `anchor` (a node set: the hub's roots) by the shortest walk in G* from
    that piece to each other piece, the nearest piece first (ties by node ids), avoiding the excluded ways where it
    can. Returns (kept ways, [joins: {'to': smallest node of the piece, 'edges': [...]}])."""
    G, mpp = world.G, world.mpp
    kept = set(kept)
    joins = []
    for _ in range(len(G.nodes) + 1):
        comps = components(G, kept, extra)
        if len(comps) <= 1:
            break
        main = next((c for c in comps if c & set(anchor)), max(comps, key=lambda c: (len(c), -min(c))))
        rest = [c for c in comps if c is not main]
        best = None
        for allowed in ((set(G.edges) - set(exclude)) if exclude else None, None):
            dist, prev = multi_dijkstra(G, mpp, sorted(main), allowed)
            for c in rest:
                t = min((n for n in c if n in dist), key=lambda n: (dist[n], n), default=None)
                if t is not None and (best is None or (dist[t], t) < (best[0], best[1])):
                    best = (dist[t], t, walk_back(prev, t), min(c))
            if best is not None or allowed is None:
                break
        if best is None:
            break
        kept |= set(best[2])
        joins.append({'to': best[3], 'edges': list(best[2]), 'length_m': round(best[0], 3)})
    return kept, joins


def pieces_in(G, edges, members):
    """1.8.0: the members split into the pieces that the given ways join among themselves (a way counts when both its
    ends are members): a list of sorted node lists, sorted by their smallest node."""
    ms = set(members)
    inner = {e for e in edges if G.edges[e]['a'] in ms and G.edges[e]['b'] in ms}
    return [sorted(c) for c in components(G, inner, ms)]


def join_in(world, edges, members, avoid=()):
    """1.8.0 (a minor of L3's ways): the members made one connected piece of the given ways: the pieces they form
    joined to the largest by the shortest walks over the ways (the nearest piece first, ties by node ids), through no
    avoided node (a named place) where another walk exists. Returns the node set (members and the walks' places)."""
    G, mpp = world.G, world.mpp
    ms = set(members)
    edges = set(edges)
    for _ in range(len(ms) + 1):
        comps = pieces_in(G, edges, ms)
        if len(comps) <= 1:
            break
        main = max(comps, key=lambda c: (len(c), -min(c)))
        rest = [c for c in comps if c is not main]
        bad_e = {e for e in edges if any(x in avoid and x not in ms for x in (G.edges[e]['a'], G.edges[e]['b']))}
        path = None
        for allowed in (edges - bad_e, edges):
            dist, prev = multi_dijkstra(G, mpp, sorted(main), allowed)
            best = None
            for c in rest:
                t = min((n for n in c if n in dist), key=lambda n: (dist[n], n), default=None)
                if t is not None and (best is None or (dist[t], t) < best):
                    best = (dist[t], t)
            if best is not None:
                path = walk_back(prev, best[1])
                break
        if path is None:
            break
        for e in path:
            ms |= {G.edges[e]['a'], G.edges[e]['b']}
    return ms


def join_inside(world, kept, members):
    """1.8.0 (L3 a subgraph, L4 a minor of it): the places of a plaza (its `members`) that the kept ways reach, joined
    by the shortest walks INSIDE the plaza (over its own ways, both ends among its members), the nearest piece to the
    largest first (ties by node ids), so that L4 can contract the plaza into one place joined by L3's ways. Returns the
    ways added."""
    G, mpp = world.G, world.mpp
    ms = set(members)
    inner = {e for e, d in G.edges.items() if d['a'] in ms and d['b'] in ms and d['a'] != d['b']}
    kept = set(kept)
    added = set()
    for _ in range(len(ms) + 1):
        now = kept | added
        on = ms & nodes_of(G, now)
        if len(on) < 2:
            break
        comps = pieces_in(G, now & inner, on)
        if len(comps) <= 1:
            break
        main = max(comps, key=lambda c: (len(c), -min(c)))
        dist, prev = multi_dijkstra(G, mpp, sorted(main), inner)
        best = None
        for c in comps:
            if c is main:
                continue
            t = min((n for n in c if n in dist), key=lambda n: (dist[n], n), default=None)
            if t is not None and (best is None or (dist[t], t) < best):
                best = (dist[t], t)
        if best is None:
            break
        added |= set(walk_back(prev, best[1]))
    return added


def strokes(G, edges):
    """1.8.0 (4.2 LINES at L3): the visual strokes of a drawn subgraph: the maximal chains of its ways through the
    places where exactly two of them meet, each from a place where another number meet (a junction, an end) or, for a
    closed chain of two-way places, from its smallest node. Returns [{'edges': [...], 'nodes': [...]}] in a fixed
    order."""
    A = collections.defaultdict(list)
    for e in sorted(edges):
        d = G.edges[e]
        A[d['a']].append(e)
        A[d['b']].append(e)
    used, out = set(), []

    def run(n, e):
        es, ns, cur = [], [n], n
        while True:
            used.add(e)
            es.append(e)
            cur = G.other(e, cur)
            ns.append(cur)
            if len(A[cur]) != 2:
                break
            nxt = [x for x in A[cur] if x not in used]
            if not nxt:
                break
            e = nxt[0]
        return {'edges': es, 'nodes': ns}
    for n in sorted(A):
        if len(A[n]) == 2:
            continue
        for e in sorted(A[n]):
            if e not in used:
                out.append(run(n, e))
    for e in sorted(edges):
        if e not in used:
            d = G.edges[e]
            out.append(run(min(d['a'], d['b']), e))
    return out


def one_line_walk(world, front, kept_nodes, allowed=None):
    """4.2 L3: a further landmark's walk to the network when that walk is one line: the shortest walk in G* from its
    front to the nearest kept node, passing no junction of G* (every node inside it has two ways). Returns its edges or
    None."""
    G, mpp = world.G, world.mpp
    dist, prev = multi_dijkstra(G, mpp, [front], allowed)
    best = min((n for n in kept_nodes if n in dist), key=lambda n: (dist[n], n), default=None)
    if best is None:
        return None
    es = walk_back(prev, best)
    A = G.adj()
    ns = [front]
    for e in es:
        ns.append(G.other(e, ns[-1]))
    if any(len(A[n]) != 2 for n in ns[1:-1]):
        return None
    return es


def chain_turns(world, pts, lv, zone_a=None, zone_b=None):
    """4.3 BENDS of a line's world chain at a level: [(index, turn deg)]. A line that starts (ends) at a place drawn as
    a glyph or a word at its centre (the hub, a plaza) starts on it: the turns its chain makes inside that place's zone
    (zone_a, zone_b: the ring band of a ring or island hub, a square's outline within square_entry_m) are no turns of
    the drawn line."""
    P = world.P
    pts = np.asarray(pts, float)
    i0, i1 = 0, len(pts) - 1
    if zone_a is not None:
        while i0 < i1 and zone_a.contains(Point(*pts[i0 + 1])):
            i0 += 1
    if zone_b is not None:
        while i1 > i0 and zone_b.contains(Point(*pts[i1 - 1])):
            i1 -= 1
    if i1 - i0 < 2:
        return []
    return [(i + i0, t) for i, t in real_turns(pts[i0:i1 + 1], P['bend_min_deg'], P['%s_bends_max' % lv],
                                                 um(P, 'bend_dp_u') / world.mpp,
                                                 um(P, 'bend_stretch_min_u') / world.mpp)]


def allowed_nodes(G, allowed):
    out = set()
    for e in allowed:
        out.add(G.edges[e]['a'])
        out.add(G.edges[e]['b'])
    return out


def hub_piece(G, allowed, hub_branch, hub_ring=()):
    """B.6 on a kept network: the members of the hub's branch set that lie on it, of which the largest piece joined
    by kept ways (most ring nodes, then most members, then the lowest node id); sorted node ids."""
    A = collections.defaultdict(list)
    for e in allowed:
        d = G.edges[e]
        A[d['a']].append(e)
        A[d['b']].append(e)
    anodes = allowed_nodes(G, allowed)
    hb_in = set(n for n in hub_branch if n in anodes)
    ring_set = set(hub_ring)
    pieces, seen = [], set()
    for n0 in sorted(hb_in):
        if n0 in seen:
            continue
        comp, st = [], [n0]
        seen.add(n0)
        while st:
            x = st.pop()
            comp.append(x)
            for e in A[x]:
                d = G.edges[e]
                y = d['b'] if d['a'] == x else d['a']
                if y in hb_in and y not in seen:
                    seen.add(y)
                    st.append(y)
        pieces.append(sorted(comp))
    return max(pieces, key=lambda c_: (len(ring_set & set(c_)), len(c_), -c_[0])) if pieces else []


def minor(world, allowed, terminals, groups=(), hub_group=None, hub_ring=(), crossings=False, fronts=(), exits=(),
          spur_min_m=None, usage=None, ratio=None, lv='L4', near_m=0.0, fixed_groups=(), rebridge=False,
          keep_named=False, key_pin=None):
    """The minor a sketch level draws (4.2, C.2) of the kept ways `allowed` on the terminals: every `crossing` way
    contracted when `crossings` (L4: one line per road); every group (a plaza, the hub's branch set) one place, the hub
    the group `hub_group` (with a ring hub's ring nodes outside it separate places beside the circle); dead ends that
    lead to no terminal pruned; a dead-end chain shorter than spur_min_u to a landmark front (never the hub or an exit)
    contracted into the place it hangs from (the front joins that place); a line shorter than near_m between a landmark
    front and another place contracted the same way (the front is at that place); degree-2 places that are no terminal
    bridged;
    two lines that join the same two places: at L4 (ratio) the one more hub-to-terminal walks use when their walked
    lengths are within `ratio` of each other, else the shorter (NO ALTERNATIVE ROUTE; C.2 "parallel edges keep the
    shorter"); at L3 both stay (a street loop) unless neither turns (they would be drawn as one line), then the more
    used. Every place is keyed by its representative (B.6). Returns places, branch sets, the hub's place, the lines
    (connections: places, G* path, walked length), the contracted stubs and the parallel lines removed."""
    G, mpp = world.G, world.mpp
    usage = usage or {}
    allowed = set(allowed)
    parent = {n: n for n in G.nodes}
    # 1.8.0 (round 2; 2.1, Def. 3: M4 keeps every landmark as its own place): with keep_named, no contraction puts the
    # fronts of two landmarks into one branch set (the count of fronts each set holds; a merge that would hold two is
    # refused and recorded)
    fset = set(fronts) if keep_named else set()
    nfr = {n: (1 if n in fset else 0) for n in G.nodes}
    refused = []

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x

    def union(a, b):
        ra, rb = find(a), find(b)
        if ra == rb:
            return
        if nfr[ra] and nfr[rb]:
            refused.append((a, b))
            return
        lo, hi = min(ra, rb), max(ra, rb)
        parent[hi] = lo
        nfr[lo] = nfr[ra] + nfr[rb]
    exit_nodes = {n for n, nd in G.nodes.items() if nd['kind'] == 'boundary_exit'}
    if crossings:
        for e in sorted(allowed):
            d = G.edges[e]
            # a crossing that ends at an exit is not contracted: every road keeps its own arrow at the frame
            if d['kind'] == 'crossing' and d['a'] not in exit_nodes and d['b'] not in exit_nodes:
                union(d['a'], d['b'])
    anodes = allowed_nodes(G, allowed)

    def contract(gr):
        # 1.8.0 (round 2, keep_named): a group contracted along its own kept ways, one way at a time (each union joins
        # two connected sets by a way between them), so that a refused union leaves every branch set connected
        gs = set(gr)
        for e in sorted(allowed):
            if G.edges[e]['a'] in gs and G.edges[e]['b'] in gs:
                union(G.edges[e]['a'], G.edges[e]['b'])
    for gr in groups:
        if keep_named:
            contract(gr)
            continue
        ms = [n for n in gr if n in anodes] or list(gr)
        for n in gr:
            union(ms[0], n)
    HUB = None
    hub_left_out = []
    if hub_group is not None and len(hub_group):
        hb = [n for n in hub_group if n in anodes]
        hub_left_out = sorted(n for n in hub_group if n not in set(hb))
        if keep_named:
            contract(hb)
            # the hub is the piece of its group that holds the most of its members (one piece unless a union refused)
            rs = sorted({find(n) for n in hb})
            HUB = max(rs, key=lambda r: sum(1 for n in hb if find(n) == r)) if rs else None
        else:
            for n in hb[1:]:
                union(hb[0], n)
            HUB = find(hb[0]) if hb else None
    tset_nodes = set(terminals)
    if HUB is not None:
        tset_nodes |= {n for n in hub_ring if n in anodes and find(n) != HUB}
        tset_nodes.add(HUB)
    tset = {find(n) for n in tset_nodes}
    # the contracted graph over the kept ways
    cadj = collections.defaultdict(list)
    cedges = {}
    for e in sorted(allowed):
        d = G.edges[e]
        a, b = find(d['a']), find(d['b'])
        if a == b:
            continue
        cedges[e] = (a, b)
        cadj[a].append(e)
        cadj[b].append(e)
    places = set(tset)
    for n in list(cadj):
        if len(cadj[n]) >= 3:
            places.add(n)
    # prune dead-end chains that lead to no terminal (repeat)
    changed = True
    while changed:
        changed = False
        for n in sorted(cadj):
            if n in tset:
                continue
            live = [e for e in cadj[n] if e in cedges]
            if len(live) == 1:
                e = live[0]
                a, b = cedges.pop(e)
                cadj[a].remove(e)
                cadj[b].remove(e)
                changed = True
                places.discard(n)
    for n in list(cadj):
        if len([e for e in cadj[n] if e in cedges]) >= 3:
            places.add(n)
    # 1.5.0: an enclosed plaza (a room) that a kept line enters stays a place of its own: never passed through by a
    # chain, never contracted as a stub into another place, never bridged (its outline is drawn, D.4, D.5)
    fixed = {find(gr[0]) for gr in fixed_groups if len(gr)}
    for n in sorted(fixed):
        if any(e in cedges for e in cadj.get(n, [])):
            places.add(n)

    def chains():
        out = []
        used = set()
        for p in sorted(places):
            for e in sorted(cadj[p]):
                if e not in cedges or e in used:
                    continue
                chain_e, chain_n = [e], [p]
                used.add(e)
                cur = cedges[e][1] if cedges[e][0] == p else cedges[e][0]
                while cur not in places:
                    nxt = [x for x in cadj[cur] if x in cedges and x not in used]
                    if not nxt:
                        break
                    chain_n.append(cur)
                    e2 = nxt[0]
                    used.add(e2)
                    chain_e.append(e2)
                    cur = cedges[e2][1] if cedges[e2][0] == cur else cedges[e2][0]
                chain_n.append(cur)
                L = sum(G.length(x, mpp) for x in chain_e)
                out.append({'u': p, 'v': cur, 'edges': chain_e, 'groups': chain_n, 'length_m': L})
        return out
    conns = chains()
    # access stubs: a dead-end chain ending at a landmark front shorter than spur_min_u is contracted; so is a line
    # shorter than near_m from a landmark front to another place (the front is at that place)
    stubs = []
    changed = True
    while changed:
        changed = False
        lf_places = {find(n): n for n in fronts}
        ex_places = {find(x) for x in exits}
        hub_r = find(HUB) if HUB is not None else None
        fixed_r = {find(n) for n in fixed}
        degp = collections.Counter()
        for c in conns:
            degp[find(c['u'])] += 1
            degp[find(c['v'])] += 1
        # 1.8.0 (2.1: a minor keeps the landmarks): a front is never contracted into a place that holds another named
        # place (another landmark's front, the hub)
        named_r = ({find(n) for n in fronts} | ({hub_r} if hub_r is not None else set())) if keep_named else set()
        for c in conns:
            cu, cv = find(c['u']), find(c['v'])
            if cu == cv:
                continue
            for end, other in ((cu, cv), (cv, cu)):
                if end not in lf_places or end == hub_r or end in ex_places or end in fixed_r:
                    continue
                if other in named_r:
                    continue
                stub = degp[end] == 1 and c['length_m'] < spur_min_m
                if not stub and c['length_m'] >= near_m:
                    continue
                stubs.append({'front': lf_places[end], 'into': other, 'length_m': round(c['length_m'], 2),
                              'kind': 'stub' if stub else 'near'})
                # the front and the line's interior join `other`'s branch set (kept connected by the line's ways)
                gone = {find(g) for g in c['groups']} - {other}
                for n in list(parent):
                    if find(n) in gone:
                        parent[n] = other
                for g in gone:
                    parent[g] = other
                conns.remove(c)
                changed = True
                break
            if changed:
                break
    # bridge degree-2 places that are not terminals (an enclosed plaza is never bridged)
    tset = {find(n) for n in tset_nodes} | {find(n) for n in fixed}
    changed = True
    while changed:
        changed = False
        degp = collections.defaultdict(list)
        for k, c in enumerate(conns):
            degp[find(c['u'])].append(k)
            degp[find(c['v'])].append(k)
        for p in sorted(degp):
            ks = degp[p]
            if len(ks) == 2 and p not in tset and ks[0] != ks[1]:
                c1, c2 = conns[ks[0]], conns[ks[1]]
                a = c1['u'] if find(c1['v']) == p else c1['v']
                b = c2['u'] if find(c2['v']) == p else c2['v']
                n1 = c1['groups'] if find(c1['groups'][-1]) == p else c1['groups'][::-1]
                e1 = c1['edges'] if find(c1['groups'][-1]) == p else c1['edges'][::-1]
                n2 = c2['groups'] if find(c2['groups'][0]) == p else c2['groups'][::-1]
                e2 = c2['edges'] if find(c2['groups'][0]) == p else c2['edges'][::-1]
                new = {'u': a, 'v': b, 'edges': e1 + e2, 'groups': n1 + n2[1:],
                       'length_m': c1['length_m'] + c2['length_m']}
                conns = [c for k, c in enumerate(conns) if k not in ks] + [new]
                changed = True
                break
    branch = collections.defaultdict(list)
    for n in G.nodes:
        branch[find(n)].append(n)
    for c in conns:
        c['u'], c['v'] = find(c['u']), find(c['v'])
        c['nodes'], c['edges'] = _gstar_path(G, mpp, allowed, find, c['u'], c.pop('groups'), c['edges'])
        c['length_m'] = sum(G.length(x, mpp) for x in c['edges'])
        c['usage'] = max([usage.get(x, 0) for x in c['edges']] or [0])
    # two lines between the same two places (a line that returns to its own place is no line)
    loops = [c for c in conns if c['u'] == c['v']]
    by = collections.defaultdict(list)
    for c in conns:
        if c['u'] != c['v']:
            by[tuple(sorted((c['u'], c['v'])))].append(c)
    kept_c, removed = [], []
    for key in sorted(by):
        cs = sorted(by[key], key=lambda c: (-c['usage'], c['length_m'], min(c['edges'])))
        if len(cs) == 1:
            kept_c += cs
            continue
        if ratio is not None:
            best = cs[0]
            if max(c['length_m'] for c in cs) > ratio * min(c['length_m'] for c in cs):
                best = min(cs, key=lambda c: (c['length_m'], min(c['edges'])))
            kept_c.append(best)
            removed += [c for c in cs if c is not best]
        else:
            straight = [c for c in cs if not chain_turns(world, chain_pts(G, c['nodes'], c['edges']), lv)]
            keep = [c for c in cs if c not in straight] + straight[:1]
            kept_c += keep
            removed += [c for c in cs if c not in keep]
    if rebridge:
        # (hub_tree_loops) a place the parallel removal left with two lines, and no terminal, is bridged again
        changed = True
        while changed:
            changed = False
            degp = collections.defaultdict(list)
            for k, c in enumerate(kept_c):
                degp[c['u']].append(k)
                degp[c['v']].append(k)
            for p in sorted(degp):
                ks = degp[p]
                if len(ks) != 2 or p in tset or ks[0] == ks[1]:
                    continue
                c1, c2 = kept_c[ks[0]], kept_c[ks[1]]
                n1, e1 = (c1['nodes'], c1['edges']) if c1['v'] == p else (c1['nodes'][::-1], c1['edges'][::-1])
                n2, e2 = (c2['nodes'], c2['edges']) if c2['u'] == p else (c2['nodes'][::-1], c2['edges'][::-1])
                a = c1['u'] if c1['v'] == p else c1['v']
                b = c2['v'] if c2['u'] == p else c2['u']
                if a == b:
                    continue
                new = {'u': a, 'v': b, 'nodes': list(n1) + list(n2[1:]), 'edges': list(e1) + list(e2),
                       'length_m': c1['length_m'] + c2['length_m'], 'usage': max(c1['usage'], c2['usage'])}
                kept_c = [c for k, c in enumerate(kept_c) if k not in ks] + [new]
                changed = True
                break
    conns = sorted(kept_c, key=lambda c: (min(c['u'], c['v']), max(c['u'], c['v']), min(c['edges'])))
    used_places = sorted({c['u'] for c in conns} | {c['v'] for c in conns} | ({HUB} if HUB is not None else set()))
    # every place is keyed by its REPRESENTATIVE (B.6: the member nearest to the set's centroid, ties by node id); a
    # place that holds an exit (a stub contracted into it) by the exit, where its arrow is drawn
    # 1.8.1: an adapter's l4_place_key (key_pin: member -> member) keys the place that holds both by the second
    def keyed(p):
        ms = branch[p]
        for a, b in sorted((key_pin or {}).items()):
            if a in ms and b in ms and not any(n in exit_nodes for n in ms):
                return b
        return min([n for n in ms if n in exit_nodes] or [representative(G, ms)])
    key = {p: keyed(p) for p in used_places}
    for c in conns:
        c['u'], c['v'] = key[c['u']], key[c['v']]
    for st in stubs:
        st['into'] = key.get(find(st['into']), st['into'])
    bsets = {key[p]: sorted(branch[p]) for p in used_places}
    return {'places': sorted(bsets), 'branch_sets': bsets, 'hub_place': key.get(HUB), 'connections': conns,
            'stubs': stubs, 'terminals': sorted(tset_nodes), 'hub_members_left_out': hub_left_out,
            'parallel_removed': [{'u': min(c['u'], c['v']), 'v': max(c['u'], c['v']), 'edges': c['edges'],
                                  'length_m': round(c['length_m'], 2), 'usage': c['usage']} for c in removed],
            'loops_dropped': [c['edges'] for c in loops], 'named_merges_refused': [list(x) for x in refused]}


def l4_groups(G, allowed, hub_group, roots, fronts, pzs, places3, centre=None):
    """1.8.0 (rounds 2 and 3; 2.1, Def. 3: M4 keeps every landmark as its own place): the groups L4 contracts on L3's
    ways (`allowed`), each holding at most one landmark's front (`fronts`). The hub's group with two or more keeps the
    one nearest the hub's centre (`centre`, capture px), and its piece that holds the most of the hub's roots is the
    hub; a plaza's piece with two or more gives up every front; each front given up is its own place, the other places
    of the group are the pieces L3's ways join among them, and a room (an enclosed plaza) so split is no place of L4.
    Round 3: when the hub's group is split, the hub tree's roots are those in the hub's piece (else its places), so
    that L4's walks start at the hub: a root left outside it (a front given its own place, a piece of the group) would
    start a walk of its own and keep no way to the hub. Returns {'hub_group' (None without one), 'groups', 'enclosed'
    (the groups that are rooms), 'roots', 'group_of' (node -> group index, the hub's first), 'hub_fronts_own_places'
    (nodes), 'plazas_split' (plaza ids)}."""
    P3 = set(places3)
    fset = set(fronts)
    out = {'hub_group': hub_group, 'groups': [], 'enclosed': [], 'roots': list(roots), 'hub_fronts_own_places': [],
           'plazas_split': []}
    if hub_group is not None:
        hf = [n for n in hub_group if n in fset]
        if len(hf) >= 2:
            hc = np.asarray(centre, float) if centre is not None else None
            keep_f = min(hf, key=lambda n: (float(np.hypot(*(np.asarray(G.nodes[n]['p'], float) - hc)))
                                            if hc is not None else 0.0, n))
            out_f = {n for n in hf if n != keep_f}
            pcs = pieces_in(G, allowed, [n for n in hub_group if n not in out_f])
            main = max(pcs, key=lambda c_: (len(set(c_) & set(roots)), len(c_), -min(c_)))
            out['hub_group'] = sorted(main)
            out['groups'] += [c_ for c_ in pcs if c_ is not main]
            out['hub_fronts_own_places'] = sorted(out_f)
            ms = set(main)
            out['roots'] = [n for n in roots if n in ms] or sorted(main)
    for z in pzs:
        if z['hub'] and hub_group is not None:
            continue
        cs = pieces_in(G, allowed, [n for n in z['members'] if n in P3])
        if any(sum(1 for n in c_ if n in fset) >= 2 for c_ in cs):
            out['groups'] += pieces_in(G, allowed, [n for n in z['members'] if n in P3 and n not in fset])
            out['plazas_split'].append(z['id'])
            continue
        out['groups'] += cs
        if z.get('enclosed'):
            out['enclosed'] += cs
    group_of = {}
    for i, gr in enumerate(([out['hub_group']] if out['hub_group'] else []) + out['groups']):
        for n in gr:
            group_of.setdefault(n, i)
    out['group_of'] = group_of
    return out


def l4_build(world, allowed, terminals, grp, hub_group, hub_ring, fronts, exits, loops, spur_min_m, near_m, ratio,
             key_pin=None):
    """1.8.0 (4.2): L4's minor of L3's ways (`allowed`) on the terminals, with the groups of l4_groups (`grp`): the
    shortest walks from the hub tree's roots (grp['roots']) to every terminal; under `loops` (hub_tree_loops) only the
    ways those walks use and the ways inside one group (NO ALTERNATIVE ROUTE); then the minor that keeps every landmark
    its own place (minor, keep_named). `hub_group`: the hub's group for the minor (None for a hub drawn as a point)."""
    G, mpp = world.G, world.mpp
    dist, prev = multi_dijkstra(G, mpp, grp['roots'], allowed)
    use = collections.Counter()
    for t in terminals:
        if t in dist:
            use.update(walk_back(prev, t))
    al = allowed
    if loops:
        gof = grp['group_of']
        al = {e for e in allowed if use[e] or (gof.get(G.edges[e]['a']) is not None and
                                               gof.get(G.edges[e]['a']) == gof.get(G.edges[e]['b']))}
    return minor(world, al, terminals, groups=grp['groups'], hub_group=hub_group, hub_ring=hub_ring, crossings=True,
                 fronts=fronts, exits=exits, spur_min_m=spur_min_m, usage=use, ratio=ratio, lv='L4', near_m=near_m,
                 fixed_groups=grp['enclosed'], keep_named=True, key_pin=key_pin)


def representative(G, members):
    """B.6: the member of a branch set nearest to the set's centroid (ties by node id)."""
    ms = sorted(members)
    cx = sum(float(G.nodes[m]['p'][0]) for m in ms) / len(ms)
    cy = sum(float(G.nodes[m]['p'][1]) for m in ms) / len(ms)
    return min(ms, key=lambda m: (math.hypot(float(G.nodes[m]['p'][0]) - cx, float(G.nodes[m]['p'][1]) - cy), m))


def _gstar_path(G, mpp, allowed, find, u, groups, edges):
    """A connection of the minor as the G* path it stands for: its chain of ways between contracted places, with the
    ways inside each contracted place it passes (a crossing of a road) put back, so that the path starts in u's branch
    set, ends in v's and its interior avoids every branch set (the minor check of I1)."""
    d0 = G.edges[edges[0]]
    cur = d0['a'] if find(d0['a']) == u else d0['b']
    nodes, path = [cur], []
    for e in edges:
        d = G.edges[e]
        if cur not in (d['a'], d['b']):
            tgt = d['a'] if find(d['a']) == find(cur) else d['b']
            ns_, es_ = _inside(G, mpp, allowed, find, cur, tgt)
            nodes += ns_[1:]
            path += es_
            cur = tgt
        nxt = d['b'] if d['a'] == cur else d['a']
        path.append(e)
        nodes.append(nxt)
        cur = nxt
    return nodes, path


def _inside(G, mpp, allowed, find, x, y):
    """Shortest walk from x to y over the kept ways inside their contracted place (ties by node ids)."""
    g = find(x)
    adj = collections.defaultdict(list)
    for e in sorted(allowed):
        d = G.edges[e]
        if find(d['a']) == g and find(d['b']) == g:
            adj[d['a']].append(e)
            adj[d['b']].append(e)
    dist, prev, pq = {x: 0.0}, {}, [(0.0, x)]
    while pq:
        dx, n = heapq.heappop(pq)
        if n == y:
            break
        if dx > dist[n]:
            continue
        for e in adj[n]:
            d = G.edges[e]
            m = d['b'] if d['a'] == n else d['a']
            nd = dx + G.length(e, mpp)
            if nd < dist.get(m, float('inf')) - 1e-9:
                dist[m] = nd
                prev[m] = (n, e)
                heapq.heappush(pq, (nd, m))
    if y not in dist:
        raise RuntimeError('L4 minor: no walk inside a contracted place between %d and %d' % (x, y))
    ns, es = [y], []
    while ns[-1] != x:
        n, e = prev[ns[-1]]
        ns.append(n)
        es.append(e)
    return ns[::-1], es[::-1]


def budget_select(cands, unit, fixed, exit_items, max_units):
    """4.2 BUDGETS, one rule at L3 (names) and L4 (words): count = fixed (the hub word; at L4 also the scale cue's
    words) + the exit words + the landmark words. The top K and the destinations are always kept; the further
    landmarks are the longest prefix of the order that fits with them. When the top K and the destinations do not fit
    with the exit words, exit words are dropped first (their arrows stay): the exits' words are kept in the order given
    (`exit_items`, (key, units), the most important first) as long as they fit, the rest dropped; then the budget is
    exceeded, and the excess recorded, only to keep a top-K landmark or a destination. Returns (kept, dropped,
    record)."""
    must = [en for en in cands if en['top_k'] or en.get('is_goal')]
    need = fixed + sum(unit(en) for en in must)
    exit_kept, exit_gone, exit_units = [], [], 0
    for key, u in exit_items:
        if not exit_gone and need + exit_units + u <= max_units:
            exit_kept.append(key)
            exit_units += u
        else:
            exit_gone.append(key)
    exit_dropped = bool(exit_gone)
    total = need + exit_units
    kept, dropped, open_ = [], [], True
    for en in cands:
        if en['top_k'] or en.get('is_goal'):
            kept.append(en)
        elif open_ and total + unit(en) <= max_units:
            kept.append(en)
            total += unit(en)
        else:
            open_ = False
            dropped.append(en)
    excess = max(0, total - max_units)
    reason = None
    if excess:
        reason = 'kept over the budget: %s (a top-K landmark or a destination is never dropped, 4.2)' % ', '.join(
            '%s (%s)' % (en['id'], 'top K' if en['top_k'] else 'destination') for en in must)
    rec = {'max': max_units, 'count': total, 'fixed': fixed, 'exit_units': exit_units,
           'exit_words_dropped': exit_dropped, 'landmark_units': {en['id']: unit(en) for en in kept},
           'kept': [en['id'] for en in kept], 'dropped': [en['id'] for en in dropped],
           'excess': excess, 'excess_reason': reason}
    if exit_items:
        rec['exit_words_kept'], rec['exit_words_dropped_keys'] = exit_kept, exit_gone
    return kept, dropped, rec

