"""L2-L4: the level graph, the layout (C.2), the warp W (C.3) and the fraction search of 4.3."""
import math

import numpy as np
from shapely.geometry import LineString, Point

from . import content
from .content import chain_pts
from . import params as PM
from . import words as WD
from . import layout as lay
from .util import catmull_rom, point_along, polyline_length, real_turns
from .params import um


def level_graph(world, lv):
    """The graph a schematic level lays out and draws: L2 every way of G*; L3 and L4 the level's minor (content.minor:
    places keyed by their representative, at the hub's centre, at a plaza's centre or at the representative's own
    point; lines = chains of ways), each line with its real turns (4.3 BENDS, content.chain_turns) and a key for each
    bend, which the layout places like a node."""
    G = world.G
    mpp = world.mpp
    hub = world.hub
    lg = {'level': lv, 'nodes': {}, 'edges': [], 'members': {}, 'hub_key': None, 'dropped': [], 'plaza': {},
          'bends': {}, 'zone': {}}
    if lv == 'L2' and hub.get('centre_px') is not None and hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND, WD.HUB_SQUARE):
        # the hub centre is an unknown of the layout (C.2), pinned at its true page place; key -1 (not a G* node)
        lg['nodes'][-1] = np.array(hub['centre_px'], float)
        lg['members'][-1] = []
        lg['hub_key'] = -1
    if lv == 'L2':
        for n in sorted(G.nodes):
            lg['nodes'][n] = G.nodes[n]['p'].copy()
            lg['members'][n] = [n]
        for e in sorted(G.edges):
            d = G.edges[e]
            lg['edges'].append({'id': 'd%s' % world.eid[e], 'u': d['a'], 'v': d['b'], 'chain': [e],
                                'chain_nodes': [d['a'], d['b']], 'pts': d['pts'].copy(),
                                'length_m': polyline_length(d['pts']) * mpp, 'kind': d['kind']})
        return lg
    M = world.L3c if lv == 'L3' else world.L4c
    if M.get('subgraph'):
        return _subgraph_graph(world, lv, M, lg)
    hp = M['hub_place']
    pz_of = {}
    split = set(M.get('plazas_split') or [])
    for z in getattr(world, 'plazas', []):
        if z['id'] in split:
            # 1.8.0 (round 2): a plaza that would join two landmarks is no place of L4 (its places are drawn as places)
            continue
        cands = [q for q in M['places'] if set(M['branch_sets'][q]) & set(z['members'])]
        if z.get('hub') and hp is not None and hp in cands:
            cands = [hp]
        p = cands[0] if cands else None
        if p is not None:
            pz_of[p] = z
    zone = lg['zone']
    for p in M['places']:
        lg['members'][p] = M['branch_sets'][p]
        if p == hp and hub.get('centre_px') is not None:
            lg['nodes'][p] = np.array(hub['centre_px'], float)
            lg['hub_key'] = p
            if p in pz_of:
                zone[p] = pz_of[p]['zone_px']
            elif hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND) and hub.get('R_m'):
                # the ring band (B.6): the region the hub's circle stands for
                zone[p] = Point(*hub['centre_px']).buffer((hub['R_m'] + um(world.P, 'ring_band_u')) / mpp)
        elif p in pz_of:
            # a plaza that is not the hub: one place at its centre, where the ways entering it meet (4.2, D.4)
            lg['nodes'][p] = np.array(pz_of[p]['centre_px'], float)
            lg['plaza'][p] = pz_of[p]['id']
            zone[p] = pz_of[p]['zone_px']
        else:
            # a place is keyed by its representative (content.minor): its true position
            lg['nodes'][p] = G.nodes[p]['p'].copy()
            lg.setdefault('rep', {})[p] = p
        if p in pz_of and pz_of[p].get('enclosed'):
            # 1.5.0: an ENCLOSED plaza (B.1) is drawn as its outline of at most 8 corners (D.4, D.5); the corners are
            # unknowns of the layout, each on a spoke from the place at its true bearing (C.2, like a glyph's entries)
            z = pz_of[p]['rec']
            j = len(lg.setdefault('outline', {}))
            lg['outline'][p] = {'id': z['id'], 'corners_px': np.asarray(z['corners_px'], float),
                                'keys': [-3000 - 100 * j - i for i in range(len(z['corners_px']))],
                                'openings': z['openings'], 'poly_px': z['poly_px']}
    nb = 0
    for c in M['connections']:
        pts = chain_pts(G, c['nodes'], c['edges'])
        turns = content.chain_turns(world, pts, lv, zone.get(c['u']), zone.get(c['v']))
        keys = []
        for i, t in turns:
            nb += 1
            keys.append(-1000 - nb)
            lg['bends'][keys[-1]] = np.asarray(pts[i], float).copy()
        lg['edges'].append({'id': 'd%s' % '_'.join(world.eid[x] for x in c['edges']), 'u': c['u'], 'v': c['v'],
                            'chain': c['edges'], 'chain_nodes': c['nodes'], 'pts': pts, 'length_m': c['length_m'],
                            'kind': 'connection', 'turns': [(int(i), round(float(t), 2)) for i, t in turns],
                            'bend_keys': keys})
    return lg


def _subgraph_graph(world, lv, M, lg):
    """1.8.0 (2.1, Def. 3): the graph L3 lays out and draws, a SUBGRAPH of G*: every place of its kept ways at its
    true position (each its own place, keyed by its node), every kept way one line with its real turns (4.3 BENDS); two
    ways between the same two places that keep no turn get a bend at the middle of their chain, so that they are drawn
    apart, and a way that returns to its own place two bends. The hub's centre (a ring, island or square hub) is a node
    of the layout, -1, pinned at its true page place like L2's, where the hub's glyph is drawn among the ways around
    it; it is no place of the drawn graph. The visual strokes (chains through the places where two ways meet) are
    drawn as one curve each (stroke_lines)."""
    G = world.G
    hub = world.hub
    if hub.get('centre_px') is not None and hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND, WD.HUB_SQUARE):
        lg['nodes'][-1] = np.array(hub['centre_px'], float)
        lg['members'][-1] = []
        lg['hub_centre'] = -1
    for p in M['places']:
        lg['nodes'][p] = G.nodes[p]['p'].copy()
        lg['members'][p] = [p]
        lg.setdefault('rep', {})[p] = p
    lg['subgraph'] = True
    nb = 0
    seen_pairs = {}
    for c in M['connections']:
        e = c['edges'][0]
        d = G.edges[e]
        pts = np.asarray(d['pts'], float).copy()
        a, b = d['a'], d['b']
        turns = content.chain_turns(world, pts, lv)
        pair = (min(a, b), max(a, b))
        need = 2 if a == b else (1 if pair in seen_pairs else 0)
        seen_pairs[pair] = True
        if len(turns) < need:
            # two ways between the same places drawn apart, a loop way drawn as a loop: bends at their chain's
            # thirds or middle (recorded as the line's turns)
            cum = np.concatenate([[0], np.cumsum(np.hypot(*(pts[1:] - pts[:-1]).T))])
            fr = (0.5,) if need == 1 else (1.0 / 3.0, 2.0 / 3.0)
            idx = sorted({int(min(max(np.searchsorted(cum, f * cum[-1]), 1), len(pts) - 2)) for f in fr})
            turns = [(i, 0.0) for i in idx if 0 < i < len(pts) - 1]
        keys = []
        for i, t in turns:
            nb += 1
            keys.append(-1000 - nb)
            lg['bends'][keys[-1]] = np.asarray(pts[i], float).copy()
        lg['edges'].append({'id': 'd%s' % world.eid[e], 'u': a, 'v': b, 'chain': [e], 'chain_nodes': [a, b],
                            'pts': pts, 'length_m': c['length_m'], 'kind': d['kind'],
                            'turns': [(int(i), round(float(t), 2)) for i, t in turns], 'bend_keys': keys})
    by_e = {e['chain'][0]: e for e in lg['edges']}
    lg['strokes'] = [{'edges': [by_e[x]['id'] for x in s_['edges']], 'nodes': list(s_['nodes'])}
                     for s_ in M.get('strokes', [])]
    return lg


def stroke_lines(lg, pos, lv):
    """1.8.0: the drawn line of every way of a subgraph level (L3): each visual stroke (a chain of ways through the
    places where two of them meet) drawn as ONE gentle curve through its places and bends (D.4: a centripetal
    Catmull-Rom), cut at its places into the lines of its ways. Returns {edge id: (dense line, arc length of each of the
    edge's vertices along its own line)} and {stroke index: the stroke's dense curve}."""
    by_id = {e['id']: e for e in lg['edges']}
    out, curves = {}, {}
    for si, s_ in enumerate(lg.get('strokes', [])):
        verts, cuts, cur = [], [], s_['nodes'][0]
        for eid in s_['edges']:
            e = by_id[eid]
            fwd = e['u'] == cur
            bk = list(e.get('bend_keys') or [])
            if not fwd:
                bk = bk[::-1]
            if not verts:
                verts.append(pos[cur])
            nxt = e['v'] if fwd else e['u']
            start = len(verts) - 1
            verts += [pos[q] for q in bk] + [pos[nxt]]
            cuts.append((eid, start, len(verts) - 1, fwd))
            cur = nxt
        V = np.asarray(verts, float)
        if lv == 'L4' or len(V) < 3:
            # straight strokes: the vertex indices along the dense line
            dense, at = [V[0]], [0]
            for a, b in zip(V[:-1], V[1:]):
                k_ = max(1, int(math.ceil(float(np.hypot(*(b - a))) / 24.0)))
                for i in range(1, k_ + 1):
                    dense.append(a + (b - a) * i / k_)
                at.append(len(dense) - 1)
            line = np.array(dense)
        else:
            line, at = catmull_rom(V, 6.0)
        curves[si] = line
        for eid, i0, i1, fwd in cuts:
            part = np.asarray(line[at[i0]:at[i1] + 1], float)
            idx = [at[j] - at[i0] for j in range(i0, i1 + 1)]
            if not fwd:
                part = part[::-1]
                idx = [len(part) - 1 - x for x in idx[::-1]]
            cum = np.concatenate([[0], np.cumsum(np.hypot(*(part[1:] - part[:-1]).T))]) if len(part) > 1 else \
                np.array([0.0])
            out[eid] = (part, [float(cum[x]) for x in idx])
    return out, curves


def bearing_page(a, b):
    """Bearing in the page frame (v down): degrees counter-clockwise from +u with v up."""
    return math.degrees(math.atan2(-(b[1] - a[1]), b[0] - a[0]))


def layout_level(world, lg, lv, P, sim, log):
    """Solve the C.2 layout for the level graph; returns page positions (pre-rotation) and the record."""
    params = PM.level_strengths(P, lv)
    nodes = lg['nodes']
    allnodes = dict(nodes)
    allnodes.update(lg.get('bends', {}))
    edges = []
    hk0 = lg.get('hub_key')
    # places drawn at their centre (a plaza, the hub's place at L3 and L4): a line's length runs from the centre
    centred = set(lg.get('plaza', {})) | ({hk0} if lv in ('L3', 'L4') and hk0 is not None else set())
    for e in lg['edges']:
        # a line is laid out on its real turns (4.3 BENDS, C.2): one target per stretch between its places and bends,
        # each stretch's length its share of the walked length
        verts = [e['u']] + list(e.get('bend_keys') or []) + [e['v']]
        pts = np.asarray(e['pts'], float)
        cum = np.concatenate([[0], np.cumsum(np.hypot(*(pts[1:] - pts[:-1]).T))])
        ti = [0.0] + [float(cum[i]) for i, _ in e.get('turns') or []] + [float(cum[-1])]
        for j in range(len(verts) - 1):
            a_, b_ = verts[j], verts[j + 1]
            brg = bearing_page(allnodes[a_], allnodes[b_])
            if len(verts) == 2:
                length = e['length_m']
            else:
                length = e['length_m'] * (ti[j + 1] - ti[j]) / max(cum[-1], 1e-9)
            if j == 0 and e['u'] in centred:
                # a line of a place drawn at its centre (the square hub, a plaza): its length from the centre, through
                # the member it leaves from (the walk inside the square is part of the way the line stands for)
                length += float(np.hypot(*(pts[0] - nodes[e['u']]))) * world.mpp
            if j == len(verts) - 2 and e['v'] in centred:
                length += float(np.hypot(*(pts[-1] - nodes[e['v']]))) * world.mpp
            sid = e['id'] if len(verts) == 2 else '%s#%d' % (e['id'], j)
            # targets in page coordinates (v down): store the bearing in that frame
            edges.append((sid, a_, b_, length, -brg, pts))
    # pins
    pins = {'exits': {}, 'fill': {}}
    # 1.5.0: the corners of an enclosed plaza's outline (D.4, D.5) on spokes from its place: each spoke a target of
    # its true length and bearing, the bearing pinned (blended toward the snap) as a glyph's entries are (C.2), the
    # place and its consecutive corners guarded by the fold barrier; spoke ids sort after every line's, so that the
    # lines' length noise is drawn as before
    cpins, rings = [], []
    for p, ol in sorted(lg.get('outline', {}).items()):
        c_w = np.asarray(nodes[p], float)
        for i, (key, cw_) in enumerate(zip(ol['keys'], ol['corners_px'])):
            cw_ = np.asarray(cw_, float)
            allnodes[key] = cw_
            brg = bearing_page(c_w, cw_)
            edges.append(('~%s#c%d' % (ol['id'], i), p, key, float(np.hypot(*(cw_ - c_w))) * world.mpp, -brg,
                          np.array([c_w, cw_])))
            cpins.append((p, key, -brg))
        rings.append((p, list(ol['keys'])))
    if cpins:
        pins['corners'] = {'pins': cpins, 'rings': rings}
    hk = lg.get('hub_key')
    if hk is not None:
        pins['hub'] = hk
    elif lg.get('hub_centre') is not None:
        # 1.8.0 (L3, a subgraph): the hub's centre among the ways around it, pinned at its true page place
        pins['hub'] = lg['hub_centre']
    elif world.hub.get('centre_px') is not None and lv in ('L2', 'L3'):
        # island hub at L2/L3: its centre is pinned through the nearest ring node
        pins['hub'] = None
    exits = {}
    for ex in world.exits:
        # an exit through an opening (B.5) stands where its opening is, not at the frame: no frame pin
        if ex['node'] in nodes and ex.get('through_opening') is None:
            exits[ex['node']] = ex['side']
    pins['exits'] = exits
    if lv == 'L4' and hk is not None and world.hub['kind'] == WD.HUB_SQUARE:
        # a square hub is one contracted place drawn as one glyph with many lines: each line keeps its true bearing
        # from the hub (blended toward 45 deg like the edge targets, weight like the exits), and the hub's star of
        # lines is guarded by the fold barrier (engine rule for C.2, recorded)
        arms = []
        for e in lg['edges']:
            if hk not in (e['u'], e['v']) or e['u'] == e['v']:
                continue
            verts = [e['u']] + list(e.get('bend_keys') or []) + [e['v']]
            far = verts[1] if e['u'] == hk else verts[-2]
            d = allnodes[far] - nodes[hk]
            arms.append((far, math.degrees(math.atan2(d[1], d[0]))))
        pins['arms'] = {'hub': hk, 'arms': sorted(arms)}
    body = sim.frame_box
    sides_with = set(exits.values())
    for side in ('N', 'E', 'S', 'W'):
        if side in sides_with or not nodes:
            continue
        key = {'W': lambda m: nodes[m][0], 'E': lambda m: -nodes[m][0], 'N': lambda m: nodes[m][1],
               'S': lambda m: -nodes[m][1]}[side]
        ext = min((m for m in nodes if m >= 0), key=key)
        pins['fill'][side] = ext
    if lg.get('subgraph'):
        # 1.8.0 (C.2): every place of G* is its own place at L3: each stretch is laid out at least L3_place_min_px
        # long, so that two places stay apart on the page (I19)
        params = dict(params, min_len_px=float(P['L3_place_min_px']))
    pos, rec = lay.solve_layout(allnodes, edges, sim, params, pins, P['seed'] + {'L2': 2, 'L3': 3, 'L4': 4}[lv], body,
                                P['layout_weights'], P['fill_px'], log)
    rec['pins'] = {'hub': hk, 'exits': {str(k): v for k, v in exits.items()},
                   'fill': {k: v for k, v in pins['fill'].items()}}
    if pins.get('arms'):
        rec['pins']['hub_arms'] = rec.get('arm_pins', [])
    # 1.5.1 (D.4, D.5): an enclosed plaza is drawn RECTILINEAR: its laid-out corners replaced by the room's own
    # similarity (least squares, no reflection) of its true rectilinear corners, so that every drawn side keeps one of
    # the walls' two directions and every corner its angle; W's controls stand at these corners
    for p_, ol in sorted(lg.get('outline', {}).items()):
        keys = [q for q in ol['keys'] if q in pos]
        if len(keys) != len(ol['keys']) or len(keys) < 3:
            continue
        Cw = np.asarray(ol['corners_px'], float)
        Dp = np.array([pos[q] for q in keys], float)
        mc, md = Cw.mean(0), Dp.mean(0)
        z = (Cw - mc) @ np.array([1.0, 1j])
        w = (Dp - md) @ np.array([1.0, 1j])
        a = complex(np.sum(np.conj(z) * w) / max(float(np.sum(np.abs(z) ** 2)), 1e-12))
        new = np.stack([md[0] + (a * z).real, md[1] + (a * z).imag], 1)
        for q, xy in zip(keys, new):
            pos[q] = np.asarray(xy, float)
        ol['similarity'] = {'a': (a.real, a.imag), 'centre_capture_px': mc.tolist(), 'centre_page_px': md.tolist()}
        rec.setdefault('outline_similarity', {})[ol['id']] = {
            'scale': round(abs(a), 6), 'rotation_deg': round(math.degrees(math.atan2(a.imag, a.real)), 3),
            'corner_moves_px_max': round(float(np.max(np.hypot(*(new - Dp).T))), 2)}
    # the hub centre's page place (pinned at its similarity place)
    pos_sim = {m: sim(allnodes[m]) for m in allnodes}
    return pos, pos_sim, rec


def rotation_for(lv, P):
    pr = P['page_rotation_deg'][lv]
    if not isinstance(pr, (list, tuple)):
        return float(pr)
    rng = np.random.default_rng(P['seed'] + 101 + {'L3': 3, 'L4': 4}[lv])
    mag = float(rng.uniform(pr[0], pr[1]))
    sign = 1.0 if rng.uniform() < 0.5 else -1.0
    return sign * mag


def _ray_exit(shape, pc, a):
    """Where the ray from pc at angle a (page px, v down) leaves the convex glyph `shape`."""
    R = 4.0 * max(shape.bounds[2] - shape.bounds[0], shape.bounds[3] - shape.bounds[1]) + 10.0
    far = np.asarray(pc, float) + R * np.array([math.cos(a), math.sin(a)])
    cut = LineString([pc, far]).intersection(shape.exterior)
    pts = [np.array(g.coords[0]) for g in getattr(cut, 'geoms', [cut]) if not g.is_empty and g.geom_type == 'Point']
    if not pts:
        return np.asarray(pc, float).copy()
    return max(pts, key=lambda q: float(np.hypot(*(q - np.asarray(pc, float)))))


def hub_shape_start(shape, pc, other, bearing_vec=None, inner=None, lim_deg=80.0):
    """Where a line of a square hub drawn as one glyph (`shape`, convex, about the hub's place `pc`) starts toward its
    far end `other`: on the glyph at the bearing of the member it leaves from (bearing_vec: the member's world offset
    from the hub centre; the glyph is the square scaled about its centre, so this keeps the square's inside a
    scaling), turned toward the far end by at most lim_deg, and further toward it as far as needed for the line to stay
    out of `inner` (the glyph's island, I5); without a bearing, where the line toward pc meets the glyph."""
    pc = np.asarray(pc, float)
    other = np.asarray(other, float)
    to = other - pc
    ang_o = math.atan2(to[1], to[0])
    if bearing_vec is None or float(np.hypot(*bearing_vec)) < 1e-9:
        return _ray_exit(shape, pc, ang_o)
    ang_m = math.atan2(bearing_vec[1], bearing_vec[0])
    dd = (ang_m - ang_o + math.pi) % (2 * math.pi) - math.pi
    lim = math.radians(lim_deg)
    if abs(dd) > lim:
        dd = math.copysign(lim, dd)
    q = _ray_exit(shape, pc, ang_o + dd)
    if inner is not None and not inner.is_empty and LineString([q, other]).intersects(inner):
        lo, hi = 0.0, 1.0
        for _ in range(40):
            mid = 0.5 * (lo + hi)
            if LineString([_ray_exit(shape, pc, ang_o + mid * dd), other]).intersects(inner):
                hi = mid
            else:
                lo = mid
        q = _ray_exit(shape, pc, ang_o + lo * dd)
    return q


def room_exit(ol, pts, which, default, tol_px=0.0):
    """Where a line's chain leaves (which 'a': the first crossing along it) or enters (which 'b': the last crossing)
    an enclosed plaza's true outline (capture px); the chain's end member when it does not cross it (1.5.1). 1.7.3: a
    member that lies on the outline (within tol_px of it: a door the chain comes in by from the room beyond) is where
    the chain enters the room, not where it leaves it: when the chain crosses the outline again farther than tol_px
    along it from that member, the door it leaves by is that crossing (a walk across a room from one door to another
    starts its line at the second door, never inside the room)."""
    poly = ol.get('poly_px')
    if poly is None or poly.is_empty or len(pts) < 2:
        return default
    line = LineString(np.asarray(pts, float))
    cut = line.intersection(poly.exterior)
    cands = []
    for g in getattr(cut, 'geoms', [cut]):
        if g.is_empty:
            continue
        cands.extend(np.asarray(g.coords, float).tolist())
    if not cands:
        return default
    d = [line.project(Point(*c)) for c in cands]
    k = int(np.argmin(d)) if which == 'a' else int(np.argmax(d))
    end = np.asarray(pts[0] if which == 'a' else pts[-1], float)
    if tol_px > 0 and poly.exterior.distance(Point(*end)) <= tol_px:
        L = line.length
        far = [i for i, x in enumerate(d) if (x > tol_px if which == 'a' else x < L - tol_px)]
        if far:
            k = min(far, key=lambda i: d[i]) if which == 'a' else max(far, key=lambda i: d[i])
    return np.asarray(cands[k], float)


def outline_point(ol, pos, w):
    """Where a world point w (capture px) lies on an enclosed plaza's drawn outline: projected onto the true outline
    (its corners, a closed ring), at the same fraction of the same side between the laid-out corners. Returns (page
    point, (side, fraction), distance of w from the true outline in capture px)."""
    C = np.asarray(ol['corners_px'], float)
    n = len(C)
    w = np.asarray(w, float)
    best = None
    for i in range(n):
        a, b = C[i], C[(i + 1) % n]
        d = b - a
        L2 = float(np.dot(d, d))
        t = 0.0 if L2 <= 1e-12 else min(max(float(np.dot(w - a, d)) / L2, 0.0), 1.0)
        dist = float(np.hypot(*(a + t * d - w)))
        if best is None or dist < best[0] - 1e-9:
            best = (dist, i, t)
    dist, i, t = best
    pa, pb = np.asarray(pos[ol['keys'][i]], float), np.asarray(pos[ol['keys'][(i + 1) % n]], float)
    return pa + t * (pb - pa), (i, t), dist


def room_similarity(ol, pos):
    """1.8.0 round 4 (D.5): an enclosed plaza's own similarity at this attempt, a function of world capture px: the
    least-squares similarity (no reflection) of its true rectilinear corners onto their drawn places (layout_level
    draws the corners as that similarity's image of the true ones, the landmarks inside the room are placed through
    it); None when a corner has no place."""
    keys = list(ol['keys'])
    if len(keys) < 2 or any(q not in pos for q in keys):
        return None
    C = np.asarray(ol['corners_px'], float)
    D = np.array([pos[q] for q in keys], float)
    mc, md = C.mean(0), D.mean(0)
    z = (C - mc) @ np.array([1.0, 1j])
    w = (D - md) @ np.array([1.0, 1j])
    a = complex(np.sum(np.conj(z) * w) / max(float(np.sum(np.abs(z) ** 2)), 1e-12))

    def T(p):
        q = complex((np.asarray(p, float) - mc) @ np.array([1.0, 1j])) * a
        return np.array([md[0] + q.real, md[1] + q.imag])
    return T


def room_door_turn(world, ol, pos, pts, which, bt, P):
    """1.8.0 round 4 (D.5, I3): the bend of a line that leaves a room drawn as one place (its enclosed plaza's outline)
    at its gap, so that the line leaves the room as its chain leaves the door: the chain's first real turn beyond the
    door (4.3 BENDS: a turn of at least bend_min_deg once the chain is simplified at bend_dp_u, whatever the length of
    its stretch from the door) when the line keeps no bend before it, drawn through the room's own similarity
    (room_similarity: the map of the room's outline and of the landmarks inside it). `which` 'a': the room at the
    chain's first point, 'b': at its last; `bt` the arc lengths of the line's kept bends. Returns (the turn's arc length
    from the chain's first point, its page point, the turn in degrees, its stretch from the door in capture px) or
    None."""
    T = room_similarity(ol, pos)
    pts = np.asarray(pts, float)
    if T is None or len(pts) < 3:
        return None
    mpp = world.mpp
    po = pts if which == 'a' else pts[::-1]
    cum = np.concatenate([[0], np.cumsum(np.hypot(*(po[1:] - po[:-1]).T))])
    door = room_exit(ol, pts, which, pts[0] if which == 'a' else pts[-1], um(P, 'enclosed_bound_u') / mpp)
    s_door = float(LineString(po).project(Point(*np.asarray(door, float))))
    turns = [(i, t) for i, t in real_turns(po, P['bend_min_deg'], len(po), um(P, 'bend_dp_u') / mpp, 0.0)
             if cum[i] > s_door + 1e-6]
    if not turns:
        return None
    i, t = turns[0]
    s_b = float(cum[i]) if which == 'a' else float(cum[-1] - cum[i])
    if any((x <= s_b + 1e-6) if which == 'a' else (x >= s_b - 1e-6) for x in bt):
        return None
    return s_b, T(po[i]), float(t), float(cum[i]) - s_door


def drawn_line(verts, lv):
    """A sketch line through its page vertices (its places and bends, 4.3): straight strokes at L4 (D.5), a gentle
    curve at L3 (D.4: a centripetal Catmull-Rom through them). Returns (the dense polyline, the arc length of each
    vertex along it)."""
    V = np.asarray(verts, float)
    if lv == 'L4' or len(V) < 3:
        out, at = [V[0]], [0]
        for a, b in zip(V[:-1], V[1:]):
            k = max(1, int(math.ceil(float(np.hypot(*(b - a))) / 24.0)))
            for i in range(1, k + 1):
                out.append(a + (b - a) * i / k)
            at.append(len(out) - 1)
        line = np.array(out)
    else:
        line, at = catmull_rom(V, 6.0)
    cum = np.concatenate([[0], np.cumsum(np.hypot(*(line[1:] - line[:-1]).T))])
    return line, [float(cum[i]) for i in at]


def warp_controls(world, lg, pos, sim, lv, P, hub_shape=None, hub_inner=None, free_off=False, freed=None,
                  room_bends=None):
    """C.3 control pairs (world capture px -> master page px, before the page rotation). L3 and L4 draw each line
    through its places and bends (drawn_line); every vertex and every minor_control_spacing_u of its source chain is
    mapped by arc length onto the drawn line, stretch by stretch between its bends, so that the drawn line is W's image
    of the chain. A hub drawn as one glyph (hub_shape about its place: a square's simplified outline, a ring or island
    hub's circle) starts each of its lines on the glyph; a line at a place drawn at its centre (that hub, a plaza)
    starts its chain where the member it leaves from lies on the first stroke at its true offset from the centre.
    free_off: a hub member that lies more than hub_member_free_deg off its line's first stroke is left free (no
    control, none on its chain within contracted_skip_m), each such member appended to `freed`. room_bends (1.8.0 round
    4; {line id: its ends at a room, 'a', 'b' or 'ab'}): the lines that leave a room drawn as one place at that end as
    their chain leaves its door, with a bend at the chain's first real turn through the room's own similarity
    (room_door_turn; recorded on the line as `room_bend`)."""
    G = world.G
    mpp = world.mpp
    cw, cp, tags = [], [], []
    freed = [] if freed is None else freed

    def add(w, p, tag):
        cw.append(np.asarray(w, float))
        cp.append(np.asarray(p, float))
        tags.append(tag)
    nodes = lg['nodes']
    hk = lg.get('hub_key')
    parts = None
    if lg.get('subgraph'):
        # 1.8.0: each visual stroke of the subgraph drawn as one curve, cut into its ways' lines (stroke_lines)
        parts, lg['stroke_curves'] = stroke_lines(lg, pos, lv)
    for m in sorted(nodes):
        add(nodes[m], pos[m], 'node')
    outl = lg.get('outline', {})
    for p, ol in sorted(outl.items()):
        # the corners of an enclosed plaza's outline on their laid-out places (W keeps the room's shape, 1.5.0)
        for key, cw_ in zip(ol['keys'], ol['corners_px']):
            add(cw_, pos[key], 'outline')
    for e in lg['edges']:
        pts = e['pts']
        a, b = nodes[e['u']], nodes[e['v']]
        pa, pb = pos[e['u']], pos[e['v']]
        if lv in ('L3', 'L4'):
            # a chain that leaves a contracted place from another member than its representative gets no controls
            # within skip_m of that member, so that W stays one-to-one where the place is contracted (the line itself
            # starts at the place's point)
            reps = lg.get('rep', {})
            plz = lg.get('plaza', {})
            skip_m = um(P, 'contracted_skip_u')
            seg = np.hypot(*(pts[1:] - pts[:-1]).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            L = cum[-1]
            bp = [np.asarray(pos[k], float) for k in e.get('bend_keys') or []]
            bt = [float(cum[i]) for i, _ in e.get('turns') or []]
            # 1.8.0 round 4 (D.5, I3): a line at whose room end a landmark inside the room keeps its side nowhere in the
            # room (sketch.attempt) leaves the room as its chain leaves the door: a bend at its first real turn
            e.pop('room_bend', None)
            for rbw in [c for c in (room_bends or {}).get(e['id'], '') if c in 'ab']:
                end_ = e['u'] if rbw == 'a' else e['v']
                if parts is not None or len(bp) >= P['%s_bends_max' % lv] or end_ not in outl:
                    continue
                rb = room_door_turn(world, outl[end_], pos, pts, rbw, bt, P)
                if rb is not None:
                    s_b, vb, t_deg, st = rb
                    if rbw == 'a':
                        bp, bt = [vb] + bp, [s_b] + bt
                    else:
                        bp, bt = bp + [vb], bt + [s_b]
                    e.setdefault('room_bend', {})[rbw] = {'turn_deg': round(t_deg, 1), 'stretch_m': round(st * mpp, 2)}
            sa, sb = pa.copy(), pb.copy()
            lam_a = lam_b = 0.0
            skip_a = skip_b = 0.0
            free = set()
            # the walk of a hub line inside the hub's zone (its ring band, a square within square_entry_m) is the
            # hub's own: the line starts on the glyph, and that part of its chain gets no controls but its member
            zone_a = lg['zone'].get(e['u']) if (e['u'] == hk or e['u'] in outl) else None
            zone_b = lg['zone'].get(e['v']) if (e['v'] == hk or e['v'] in outl) else None
            in_a = in_b = None
            if zone_a is not None:
                k_ = 0
                while k_ < len(pts) - 1 and zone_a.contains(Point(*pts[k_ + 1])):
                    k_ += 1
                in_a = float(cum[min(k_ + 1, len(cum) - 1)])
            if zone_b is not None:
                k_ = len(pts) - 1
                while k_ > 0 and zone_b.contains(Point(*pts[k_ - 1])):
                    k_ -= 1
                in_b = float(cum[max(k_ - 1, 0)])
            for end, wpt, which in ((e['u'], pts[0], 'a'), (e['v'], pts[-1], 'b')):
                other = (bp[0] if which == 'a' else bp[-1]) if bp else (pb if which == 'a' else pa)
                if end in outl:
                    # an enclosed plaza (1.5.0): the line starts on its drawn outline where the member it leaves from
                    # lies on the true outline (its gap, D.4), and its chain from that member; 1.5.1: where the chain
                    # itself crosses the room's true outline (the door it leaves by, so that two rooms joined by one
                    # door are joined through that door, never by a line drawn inside one of them); 1.7.3: a member
                    # on the outline that the chain comes in by is not the door it leaves by when the chain crosses
                    # the outline again
                    q, _, dm = outline_point(outl[end], pos, room_exit(outl[end], pts, which, wpt,
                                                                       um(P, 'enclosed_bound_u') / mpp))
                    if which == 'a':
                        sa, lam_a = q, 0.0
                    else:
                        sb, lam_b = q, 0.0
                    if dm > um(P, 'enclosed_bound_u') / mpp + 2.0:
                        free.add('m' + which)
                    continue
                if (end == hk and hk is not None and hub_shape is not None) or end in plz:
                    # the hub's glyph: the line starts on it at the bearing of its member (turned toward the line's
                    # next vertex); a plaza: at its centre. Its chain starts where the member lies on the first stroke
                    # at its true offset from the centre (the hub's place is not squeezed into the glyph: no fold
                    # where the members lie far apart)
                    off = np.asarray(wpt, float) - nodes[end]
                    q = hub_shape_start(hub_shape, pos[end], other, off, hub_inner) if end == hk and \
                        hub_shape is not None else np.asarray(pos[end], float).copy()
                    d = other - q
                    lam = float(np.dot(pos[end] + off * sim.s - q, d) / max(float(np.dot(d, d)), 1e-9))
                    if free_off and end == hk and lam * float(np.hypot(*d)) < \
                            math.cos(math.radians(P['hub_member_free_deg'])) * float(np.hypot(*off)) * sim.s:
                        # (the second W of an attempt whose first folds, C.3) a member off its line's first stroke
                        # (the line leaves the hub across or away from it) is not pinned onto the stroke, and its
                        # chain gets no controls within contracted_skip_u of it: W is left free there
                        free.add(which)
                        freed.append(int(e['chain_nodes'][0] if which == 'a' else e['chain_nodes'][-1]))
                        if which == 'a':
                            skip_a = skip_m
                        else:
                            skip_b = skip_m
                    lam = min(max(lam, 0.0), P['hub_member_max_frac'])
                    if which == 'a':
                        sa, lam_a = q, lam
                    else:
                        sb, lam_b = q, lam
                    continue
                if end in reps or end == hk:
                    # a hub drawn as a point (no circle) is a contracted place like any other: its own point is the
                    # hub centre, and a chain that leaves it from a member elsewhere gets no controls near it
                    ms = lg['members'].get(end, [end])
                    m0 = min(ms, key=lambda m: np.hypot(*(G.nodes[m]['p'] - wpt)))
                    if end in reps:
                        elsewhere = m0 != reps[end]
                    else:
                        elsewhere = np.hypot(*(G.nodes[m0]['p'] - nodes[end])) * mpp > um(P, 'place_member_u')
                    if elsewhere:
                        if which == 'a':
                            skip_a = skip_m
                        else:
                            skip_b = skip_m
            if parts is not None and e['id'] in parts:
                line, sv = parts[e['id']]
            else:
                line, sv = drawn_line([sa] + bp + [sb], lv)
            # 1.7.1: the parts of the chain inside a place at its ends (a contracted place's skip, a hub's or a
            # plaza's zone), where the way is the place and no control is set: left out of the way's departure
            # (schem.way_departure)
            e['place_parts'] = (skip_a, skip_b, in_a, in_b, zone_a, zone_b)
            # the stretches of the chain (between its bends) on the stretches of the drawn line
            SB = [lam_a * sv[1]] + sv[1:-1] + [sv[-1] - lam_b * (sv[-1] - sv[-2])]
            T = [0.0] + bt + [float(L)]
            e['draw_ends'] = (sa, sb)
            e['draw_line'] = line
            e['ctrl_ends'] = (point_along(line, SB[0]), point_along(line, SB[-1]))
            step = um(P, 'minor_control_spacing_u') / mpp
            ts = sorted(set(np.round(np.concatenate([cum, np.arange(0, L, step)]), 3).tolist()))
            for t in ts:
                if t * mpp < skip_a - 1e-9 or (L - t) * mpp < skip_b - 1e-9:
                    continue
                j = min(max(int(np.searchsorted(T, t, side='right')) - 1, 0), len(T) - 2)
                fr = (t - T[j]) / (T[j + 1] - T[j]) if T[j + 1] > T[j] else 0.0
                w = np.array([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])
                if 0 < t < L and (in_a is not None and t <= in_a and zone_a.contains(Point(*w)) or
                                  in_b is not None and t >= in_b and zone_b.contains(Point(*w))):
                    continue
                p = point_along(line, SB[j] + fr * (SB[j + 1] - SB[j]))
                if (t == 0 and e['u'] == hk) or (t >= L - 1e-6 and e['v'] == hk):
                    if ('a' if t == 0 else 'b') not in free:
                        add(w, p, 'hub_member')
                elif (t == 0 and 'ma' in free) or (t >= L - 1e-6 and 'mb' in free):
                    # a member inside an enclosed plaza, off its outline: no control (the corners hold W there)
                    continue
                else:
                    add(w, p, 'chain')
            continue
        # similarity of the world chain onto the drawn straight edge
        za, zb = complex(*a), complex(*b)
        qa, qb = complex(*pa), complex(*pb)
        if abs(zb - za) < 1e-9:
            continue
        k = (qb - qa) / (zb - za)
        m_ = lambda w: (k * (complex(*w) - za) + qa)
        Lm = e['length_m']
        # dropped chain nodes
        for nn in e['chain_nodes'][1:-1]:
            q = m_(G.nodes[nn]['p'])
            add(G.nodes[nn]['p'], (q.real, q.imag), 'dropped')
        if Lm > um(P, 'mid_edge_min_u'):
            seg = np.hypot(*(pts[1:] - pts[:-1]).T)
            cum = np.concatenate([[0], np.cumsum(seg)])
            for fr in (0.25, 0.5, 0.75):
                t = fr * cum[-1]
                w = np.array([np.interp(t, cum, pts[:, 0]), np.interp(t, cum, pts[:, 1])])
                q = m_(w)
                add(w, (q.real, q.imag), 'mid')
    # the hub centre (not inside an enclosed plaza drawn as its outline: its corners hold W there, 1.5.0)
    if world.hub.get('centre_px') is not None and hk is None and not any(
            ol['poly_px'].contains(Point(*world.hub['centre_px'])) for ol in outl.values()):
        c = world.hub['centre_px']
        add(c, sim(c), 'hub_centre')
    # the four frame corners and 12 far anchors on the level similarity
    N = world.N
    for c in ([-0.5, -0.5], [N - 0.5, -0.5], [N - 0.5, N - 0.5], [-0.5, N - 0.5]):
        add(c, sim(c), 'corner')
    cen = np.array([(N - 1) / 2, (N - 1) / 2])
    R = 1.6 * N
    for i in range(12):
        a = 2 * math.pi * i / 12
        w = cen + R * np.array([math.cos(a), math.sin(a)])
        add(w, sim(w), 'far')
    cw = np.array(cw)
    cp = np.array(cp)
    # de-duplicate world points (keep the first)
    keep = []
    seen = set()
    for i, w in enumerate(cw):
        key = (round(w[0], 2), round(w[1], 2))
        if key in seen:
            continue
        seen.add(key)
        keep.append(i)
    return cw[keep], cp[keep], [tags[i] for i in keep]
