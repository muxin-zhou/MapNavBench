"""The area spec (Appendix A), the truth graphs gt_graph / r_star (6.2) and salience.md."""
import collections
import datetime

import numpy as np

from . import content
from . import plazas as PZ
from . import roles as RL
from . import params as PM
from . import words as WD
from .util import engine_identity, polyline_length
from .params import um


def assign_ids(world):
    G = world.G
    world.nid = {n: 'n%d' % k for k, n in enumerate(sorted(G.nodes))}
    world.eid = {e: 'e%d' % k for k, e in enumerate(sorted(G.edges))}
    R = world.rstar
    world.rnid = {n: 'r%d' % k for k, n in enumerate(sorted(R.nodes))}
    world.reid = {e: 're%d' % k for k, e in enumerate(sorted(R.edges))}


def nav(world, p):
    return world.inp.pix_to_nav(np.asarray(p, float))


def poly_world(world, poly):
    geoms = poly.geoms if hasattr(poly, 'geoms') else [poly]
    return [nav(world, np.array(g.exterior.coords)).round(3).tolist() for g in geoms]


def gt_graph(world):
    G = world.G
    nodes = []
    for n in sorted(G.nodes):
        nd = G.nodes[n]
        x, y = nav(world, nd['p'])
        names = []
        for pl in nd.get('places', []) or []:
            en = next((e for e in world.Lambda if e['id'] == pl), None)
            if en:
                names.append(en['labels']['L1'])
        nodes.append({'id': world.nid[n], 'x': round(float(x), 4), 'y': round(float(y), 4), 'kind': nd['kind'],
                      'component': 0, 'names': names})
    edges = []
    for e in sorted(G.edges):
        d = G.edges[e]
        pl = nav(world, d['pts'])
        edges.append({'id': world.eid[e], 'u': world.nid[d['a']], 'v': world.nid[d['b']], 'kind': d['kind'],
                      'length_m': round(polyline_length(pl), 4), 'polyline': pl.round(4).tolist()})
    dests = []
    for en in world.Lambda:
        if not en.get('is_destination'):
            continue
        fps = []
        for m in en['members']:
            fps += poly_world(world, world.C.items[m]['footprint_px'])
        dests.append({'id': en['id'], 'name': en['labels']['L1'], 'label_id': 'lab_%s' % en['id'], 'footprint': fps,
                      'front_node': world.nid.get(en.get('front_node_int'))})
    return {'world_frame': WD.WORLD_FRAME, 'nodes': nodes, 'edges': edges, 'destinations': dests}


def r_star(world):
    R = world.rstar
    nodes = []
    for n in sorted(R.nodes):
        x, y = nav(world, R.nodes[n]['p'])
        nodes.append({'id': world.rnid[n], 'x': round(float(x), 4), 'y': round(float(y), 4), 'kind': R.nodes[n]['kind'],
                      'component': 0, 'names': []})
    edges = []
    for e in sorted(R.edges):
        d = R.edges[e]
        pl = nav(world, d['pts'])
        edges.append({'id': world.reid[e], 'u': world.rnid[d['a']], 'v': world.rnid[d['b']], 'kind': 'road',
                      'length_m': round(polyline_length(pl), 4), 'polyline': pl.round(4).tolist()})
    return {'world_frame': WD.WORLD_FRAME, 'nodes': nodes, 'edges': edges}


def exit_entries(world):
    """Every exit drawn at L0-L3 (B.5): each way exit (key exit_<node>) and each road without a way exit (key
    road_<id>, an arrow at its own end), with its name, its road, its kind and its place along the frame; in the order
    of importance the budgets keep their words in (roads by width, then footpaths; each by its place along the
    frame)."""
    road_of = {r['id']: r for r in world.roads}
    out = []
    for ex in world.exits:
        out.append({'key': 'exit_%s' % world.nid[ex['node']], 'name': ex.get('name'), 'road': ex.get('road'),
                    'kind': ex['kind'], 't': ex['t'], 'node': ex['node'], 'thing': ex})
    for r in world.roads:
        if not r['way_exits']:
            out.append({'key': 'road_%s' % r['id'], 'name': r.get('name'), 'road': r['id'], 'kind': WD.EXIT_ROAD,
                        't': r['t'], 'node': None, 'thing': r})

    def rank(e):
        w = road_of[e['road']]['width_m'] if e['road'] else 0.0
        return (0 if e['road'] else 1, -w, e['t'], e['key'])
    return sorted(out, key=rank)


def exit_forms(world):
    """B.4 exit word chains with the uniqueness rule, per exit name: L0-L2 "to <name>"; L3 "to <short name>", or the
    L2 form when that equals another label of L3 (the hub's, a landmark's, or the L3 form of an exit of another name);
    L4 "<short name>", or the L3 form when that equals another label of L4 (the same competitors). An area's L3 word is
    one word and an exit's L3 form at least two, so they never meet; the landmarks' labels are fixed by the label table
    before the exits are counted, so an exit word that meets one keeps the longer form of its own chain."""
    names = sorted({e['name'] for e in exit_entries(world) if e['name']})
    hub_n = (world.hub.get('name') or '').lower()
    out = {n: {'L2': WD.EXIT_TO % n} for n in names}
    stop = world.P['label_stop_words']
    for lv, form, longer in (('L3', lambda n: WD.EXIT_TO % WD.exit_short(n, stop), 'L2'),
                             ('L4', lambda n: WD.exit_short(n, stop), 'L3')):
        taken = {hub_n} | {(en['labels'].get(lv) or '').lower() for en in world.Lambda}
        short = {n: form(n) for n in names}
        for n in names:
            t = short[n]
            if t.lower() in taken or any(m != n and short[m].lower() == t.lower() for m in names):
                t = out[n][longer]
            out[n][lv] = t
    return out


def l4_exit_names(world, exits_l4):
    """The name each L4 arrow carries (4.2: one arrow per road and per footpath, + one word when it is named): a
    road's name is its kept way exit's name, else the name of another of its way exits, else its own end's name;
    only a name whose word L3 keeps (labels never appear anew, I8)."""
    ex_by_node = {ex['node']: ex for ex in world.exits}
    at3 = world.L3_exit_words_kept
    out = {}
    for r in world.roads:
        kept = world.exit_choice_L4.get(r['id']) if exits_l4 is not None else None
        names = [ex_by_node[n].get('name') for n in ([kept] if kept is not None else []) + sorted(r['way_exits'])
                 if 'exit_%s' % world.nid[n] in at3]
        names = [n for n in names if n] + ([r['name']] if r.get('name') and not r['way_exits'] and
                                           'road_%s' % r['id'] in at3 else [])
        out['road:%s' % r['id']] = names[0] if names else None
    for ex in world.exits:
        if ex['kind'] == WD.EXIT_FOOTPATH:
            out['foot:%s' % world.nid[ex['node']]] = ex.get('name') if 'exit_%s' % world.nid[ex['node']] in at3 \
                else None
    return out


def _level_bounds_173(world):
    """1.8.0: the level bounds of engine 1.7.3 at its defaults (l3_network hub_tree, the hand-drawn bar's words in the
    L4 word budget), computed only for the DESTINATIONS (B.2: the landmarks a request may name, each drawn and named at
    every level): without a goals file they stay the landmarks the 1.7.3 budgets kept at L4 (the top K, then the
    further prefix of the order that fits 12 words and 12 lines), so that the truth's destinations and the episodes
    drawn from them do not change when every level keeps every landmark. Leaves world.L4_landmarks (and the other
    level attributes, which level_bounds then sets anew)."""
    P = world.P
    G = world.G
    mpp = world.mpp
    hub = world.hub
    words = WD.count_words
    mode = 'hub_tree'
    tree = mode in ('hub_tree', 'hub_tree_loops')
    loops = mode == 'hub_tree_loops'
    alts = []
    pzs = world.plazas = content.plazas(world)
    groups = [z['members'] for z in pzs]
    enc_groups = [z['members'] for z in pzs if z.get('enclosed')]
    hub_pz = next((z for z in pzs if z['hub']), None)
    roots = content.hub_roots(world, pzs)
    # the hub is ONE place at L3 and L4 (4.2 hub row: drawn where its arms meet; C.2): a square hub its plaza, a ring
    # or island hub its B.6 branch set, whose own ways are drawn as its circle and never as lines
    ring_hub = hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND) and bool(hub.get('branch_set_L4'))
    hub_group3 = hub_pz['members'] if hub_pz else (sorted(hub['branch_set_L4']) if ring_hub else None)
    exits_kept, world.exit_choice_L4 = content.exit_choice(world, roots)
    # the exits L3 draws: one per road and per footpath (the hub tree's terminals), every way exit under a switch
    drawn3 = set(exits_kept) if tree else {ex['node'] for ex in world.exits}
    # L3 budget (names): the hub word, the named exits L3 draws, one name per landmark (4.2, content.budget_select);
    # the areas' words then fill what is left (an area is no entry of the prominence order: it never displaces a
    # landmark)
    named3 = [(e['key'], 1) for e in exit_entries(world) if e['name'] and (e['node'] is None or e['node'] in drawn3)]
    l3, _, b3 = content.budget_select(list(world.Lambda), lambda en: 1, 1 if hub.get('name') else 0,
                                      named3, P['L3_names_max'])
    world.L3_exit_words_dropped = b3['exit_words_dropped']
    world.L3_exit_words_kept = set(b3.get('exit_words_kept', []))
    front = {en['id']: en.get('front_node_int') for en in world.Lambda}
    must = [en for en in l3 if en['top_k'] or en.get('is_goal')]
    further = [en for en in l3 if not (en['top_k'] or en.get('is_goal'))]
    street, lawn_w = content.way_classes(world)
    rootset = set(roots)
    attached, left_out, closures, pav_removed, lost = {}, [], [], [], []
    usage = collections.Counter()
    if tree:
        terms = sorted({front[en['id']] for en in must if front[en['id']] is not None} | set(exits_kept))
        kept, walks, lost = content.hub_tree(world, roots, terms, exclude=lawn_w)
        for es in walks.values():
            usage.update(es)
        closures = content.street_closures(world, kept, street, groups + ([hub_group3] if ring_hub else []))
        kept |= set(closures)
        kept, pav_removed = content.one_pavement(world, kept, terms + roots, usage, street, P['parallel_chain_ratio'])
        kept = content.prune_dead_ends(G, kept, set(terms) | rootset)
        closures = [e for e in closures if e in kept]
        # a further landmark joins the network at its front, else by its shortest walk to it when that walk is one
        # line; otherwise it is left out, and so is every later one of its kind (I9: a kind's kept set is a prefix)
        gone_kinds = set()
        for en in further:
            f = front[en['id']]
            if f is None or en['kind'] in gone_kinds:
                left_out.append((en['id'], 'no front' if f is None else 'an earlier landmark of its kind left out'))
                continue
            kn = content.nodes_of(G, kept) | rootset
            kn |= {m for g in groups if set(g) & kn for m in g}
            if f in kn:
                attached[en['id']] = []
                continue
            es = content.one_line_walk(world, f, kn)
            if es is None:
                left_out.append((en['id'], 'its walk to the network is more than one line'))
                gone_kinds.add(en['kind'])
                continue
            kept |= set(es)
            attached[en['id']] = es
        if loops:
            # 4.2 (hub_tree_loops): every way that closes a loop between two places the hub tree draws (two doors into
            # one hall, a corridor ring), never a lawn walk or a removed second pavement
            terms_l = set(terms) | {front[k] for k in attached if front[k] is not None} | rootset
            excl = set(lawn_w) | {e for es in pav_removed for e in es}
            alts = content.loop_chains(world, kept, terms_l, groups + ([hub_group3] if ring_hub else []),
                                       exclude=excl)
            for a_ in alts:
                kept |= set(a_['edges'])
            # and the rooms that open onto the network: an enclosed plaza no kept way enters, joined to the network
            # by its door way when that walk is one line (content.one_line_walk); the nearest room first
            kn = content.nodes_of(G, kept) | rootset
            kn |= {m for g in groups if set(g) & kn for m in g}
            rooms = []
            for z in sorted((z for z in pzs if z.get('enclosed')), key=lambda z: z['id']):
                if set(z['members']) & kn:
                    continue
                best = None
                for m in sorted(z['members']):
                    es = content.one_line_walk(world, m, kn, allowed=set(G.edges) - excl)
                    if es:
                        L = float(sum(G.length(e, mpp) for e in es))
                        if best is None or L < best[0]:
                            best = (L, m, es)
                if best is not None:
                    end = best[1]
                    for e in best[2]:
                        end = G.other(e, end)
                    rooms.append({'ends': (best[1], end), 'edges': list(best[2]), 'length_m': best[0],
                                  'room': best[1], 'plaza': z['id']})
            rooms.sort(key=lambda r: (round(r['length_m'], 6), r['plaza']))
            for r in rooms:
                kept |= set(r['edges'])
            alts += rooms
    else:
        terms = [front[en['id']] for en in l3 if front[en['id']] is not None]
        terms += [ex['node'] for ex in world.exits]
        terms += list(hub.get('arm_terminals', []))
        sw = content.l3_network(world, terms, mode=mode, stretch=P['l3_stretch'])
        kept = set(sw['keep_edges'])
        attached = {en['id']: [] for en in further}
    if ring_hub:
        kept |= content.hub_inner(G, hub_group3)
    exits3 = world.L3_exits = sorted(drawn3)
    excess_why = ('kept over the budget: every line left serves a top-K landmark, a destination, the hub or an exit '
                  '(4.2)') if tree else ('kept over the budget: the recorded switch l3_network = %s keeps these ways '
                                         '(4.2)' % mode)

    def build3(kept_=None, attached_=None):
        kept_ = kept if kept_ is None else kept_
        attached_ = attached if attached_ is None else attached_
        fr = sorted({front[k] for k in [en['id'] for en in must] + list(attached_) if front[k] is not None})
        tset = sorted(set(fr) | set(exits3) | rootset | {a_['room'] for a_ in alts if a_.get('room') is not None})
        return content.minor(world, kept_, tset, groups=groups, hub_group=hub_group3, rebridge=loops,
                             hub_ring=hub.get('ring_nodes', []) if hub['kind'] == WD.HUB_RING else (),
                             crossings=False, fronts=fr, exits=exits3, spur_min_m=um(P, 'spur_min_u'), usage=usage,
                             ratio=None, lv='L3', near_m=um(P, 'stand_radius_u'), fixed_groups=enc_groups)
    m3 = build3()
    lines3 = {'max': P['L3_lines_max'], 'dropped_landmarks': [], 'dropped_closures': []}
    if loops:
        lines3['dropped_alternatives'] = []

    def nlines(m):
        # 4.2 LINES: a line is one stroke between two places; an enclosed plaza's outline is one line (1.5.0)
        return len(m['connections']) + len(content.outlines_in(pzs, m))
    while nlines(m3) > P['L3_lines_max']:
        if len(alts) > 1:
            # hub_tree_loops: the rooms (the farthest first), then the closures (the longest first) go first; one
            # stays, so that L3 keeps more ways than L4
            a_ = alts.pop()
            kept -= set(a_['edges'])
            lines3['dropped_alternatives'].append([world.nid[n] for n in a_['ends']])
            m3 = build3()
            continue
        # the further landmarks go first, from the end of the order, when lines serve only them (without every one
        # of them the network has fewer lines)
        own = set(e for v in attached.values() for e in v)
        if attached and nlines(build3(kept - own, {})) < nlines(m3):
            k = [en['id'] for en in further if en['id'] in attached][-1]
            es = attached.pop(k)
            others = set(e for v in attached.values() for e in v)
            kept -= set(es) - others
            lines3['dropped_landmarks'].append(k)
            left_out.append((k, 'the L3 line budget (4.2: lines that serve only landmarks beyond the top K go '
                                'first)'))
        elif closures:
            e = min(closures, key=lambda x: (G.length(x, mpp), x))
            closures.remove(e)
            kept.discard(e)
            lines3['dropped_closures'].append(world.eid[e])
        else:
            break
        m3 = build3()
    lines3['count'] = nlines(m3)
    if enc_groups:
        lines3['outlines'] = [z['id'] for z in content.outlines_in(pzs, m3)]
    lines3['excess'] = max(0, lines3['count'] - P['L3_lines_max'])
    lines3['excess_reason'] = excess_why if lines3['excess'] else None
    l3 = [en for en in l3 if en in must or en['id'] in attached]
    b3['kept'] = [en['id'] for en in l3]
    gone3 = [k for k, _ in left_out]
    b3['dropped'] = b3['dropped'] + [k for k in gone3 if k not in b3['dropped']]
    b3['count'] -= sum(1 for k in gone3 if k in b3.get('landmark_units', {}))
    b3['landmark_units'] = {k: v for k, v in b3.get('landmark_units', {}).items() if k not in gone3}
    areas3, areas3_dropped = [], []
    for a in world.areas:
        if a['landmark'] or a['name'] is None:
            continue
        if b3['count'] + 1 <= P['L3_names_max']:
            areas3.append(a['id'])
            b3['count'] += 1
        else:
            areas3_dropped.append(a['id'])
    b3.update({'unit': 'names', 'areas': areas3, 'areas_dropped': areas3_dropped})
    world.L3_areas = areas3
    world.L3_landmarks = [en['id'] for en in l3]
    world.L3_names = b3['count']
    owner3 = {m: p for p, ms in m3['branch_sets'].items() for m in ms}
    conn3 = {e for c in m3['connections'] for e in c['edges']}
    keep3 = sorted(conn3 | {e for e in kept if owner3.get(G.edges[e]['a']) is not None and
                            owner3.get(G.edges[e]['a']) == owner3.get(G.edges[e]['b'])})
    L3 = dict(m3, mode=mode, stretch=P['l3_stretch'], keep_edges=keep3,
              keep_nodes=sorted(content.nodes_of(G, keep3) | {n for p in m3['places'] for n in m3['branch_sets'][p]}),
              drop_edges=sorted(set(G.edges) - set(keep3)), closures=sorted(e for e in closures if e in conn3),
              pavements_removed=pav_removed, attached={k: v for k, v in attached.items()}, left_out=left_out,
              unreachable=lost, lawn_walks=sorted(lawn_w), street_ways=len(street), lines=lines3,
              alternatives=[dict(a_) for a_ in alts],
              plazas=[{'id': z['id'], 'members': z['members'], 'hub': z['hub'],
                       'place': next((p for p, ms in m3['branch_sets'].items() if set(ms) & set(z['members'])), None)}
                      for z in pzs])
    L3['why'] = ('4.2 L3 %s: %s' % (mode, 'the union of the shortest walks from the hub to the top-K fronts and one '
                                          'exit per road and per footpath, the street closures, one pavement per '
                                          'street, the further landmarks joined by one line; plazas one place, access '
                                          'stubs under spur_min_u contracted, degree-2 places bridged' if tree else
                                    'a recorded switch over every landmark front, way exit and hub arm terminal'))
    if loops:
        L3['why'] += ('; plus every way that closes a loop between two places it draws (a chain of ways off the '
                      'network, its dead ends cut, whose ends are two different places) and the door way of every '
                      'room (an enclosed plaza) that opens onto the network by one line')
    # L4 budget (words): the hub word and the scale cue's words, the exit words (one arrow per road and per footpath:
    # a road counts the longest name among its way exits), the landmark words (a "P" box beside another word counts
    # its "P"), by the same rule as L3
    B = world.scale_B
    scale_words = words(WD.TILDE_B % B)      # 1.7.3's default L4 scale cue, "~B m"

    def unit4(en):
        lab = en['labels']['L4']
        return words(lab) + (1 if WD.draw_class(en['kind'], en.get('tall_thin')) == WD.DRAW_LOT and lab != WD.P_MARK
                             else 0)
    # the exit words of L4, planned before the kept exit of each road is known: a road counts the longest L4 form
    # (B.4, with the uniqueness rule) among the names of its exits whose word L3 keeps (labels never appear anew),
    # in the order of exit_entries
    forms = world.exit_forms = exit_forms(world)
    ents = exit_entries(world)
    plan4, seen4 = [], set()
    for e in ents:
        k4 = ('road:%s' % e['road']) if e['road'] else ('foot:%s' % world.nid[e['node']])
        if k4 in seen4:
            continue
        seen4.add(k4)
        mine = [x for x in ents if x['road'] == e['road']] if e['road'] else [e]
        nms = [x['name'] for x in mine if x['name'] and x['key'] in world.L3_exit_words_kept]
        u = max([words(forms[n]['L4']) for n in nms] or [0])
        if u:
            plan4.append((k4, u))
    l4, _, b4 = content.budget_select(l3, unit4, words(hub.get('name')) + scale_words, plan4,
                                      P['L4_words_max'])
    b4.update({'unit': 'words', 'scale_words': scale_words, 'areas': [], 'areas_dropped': []})
    allowed4 = set(keep3)
    exits_l4 = [n for n in exits_kept if n in L3['keep_nodes']]
    must4 = [en for en in l4 if en['top_k'] or en.get('is_goal')]
    further4 = [en['id'] for en in l4 if not (en['top_k'] or en.get('is_goal'))]
    hub_group4 = hub_pz['members'] if hub_pz else (
        content.hub_piece(G, allowed4, hub.get('branch_set_L4', []), hub.get('ring_nodes', []))
        if hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND) else None)
    roots4 = [n for n in roots if n in L3['keep_nodes']] or roots
    closures4 = set(L3['closures'])
    lines4 = {'max': P['L4_lines_max'], 'dropped_landmarks': [], 'dropped_closures': []}

    def build4(further_=None):
        further_ = further4 if further_ is None else further_
        fr = sorted({front[en['id']] for en in must4 if front[en['id']] is not None} |
                    {front[k] for k in further_ if front[k] is not None})
        tset = sorted(set(fr) | set(exits_l4) | (set(roots4) if hub['kind'] == WD.HUB_POINT else set()))
        dist, prev = content.multi_dijkstra(G, mpp, roots4, allowed4)
        use4 = collections.Counter()
        for t in tset:
            if t in dist:
                use4.update(content.walk_back(prev, t))
        hg = hub_group4 if hub['kind'] != WD.HUB_POINT else None
        al4 = allowed4
        if loops:
            # 4.2 (hub_tree_loops): L4 is the hub tree within L3's ways, one walk from the hub to each place it keeps
            # (NO ALTERNATIVE ROUTE); the ways inside one L3 place (a plaza, the hub's ring, a contracted stub) stay
            al4 = {e for e in allowed4 if use4[e] or (owner3.get(G.edges[e]['a']) is not None and
                                                     owner3.get(G.edges[e]['a']) == owner3.get(G.edges[e]['b']))}
        return content.minor(world, al4, tset, groups=groups, hub_group=hg, hub_ring=hub.get('ring_nodes', [])
                             if hub['kind'] == WD.HUB_RING else (), crossings=True, fronts=fr, exits=exits_l4,
                             spur_min_m=um(P, 'spur_min_u'), usage=use4, ratio=P['parallel_chain_ratio'], lv='L4',
                             near_m=um(P, 'stand_radius_u'), fixed_groups=enc_groups)
    m4 = build4()
    while nlines(m4) > P['L4_lines_max']:
        if further4 and nlines(build4([])) < nlines(m4):
            k = further4.pop()
            lines4['dropped_landmarks'].append(k)
        else:
            cl = [c for c in m4['connections'] if set(c['edges']) & closures4]
            if not cl:
                break
            c = min(cl, key=lambda c: (c['length_m'], min(c['edges'])))
            allowed4 -= set(c['edges'])
            closures4 -= set(c['edges'])
            lines4['dropped_closures'].append([world.eid[e] for e in c['edges']])
        m4 = build4()
    lines4['count'] = nlines(m4)
    if enc_groups:
        lines4['outlines'] = [z['id'] for z in content.outlines_in(pzs, m4)]
    lines4['excess'] = max(0, lines4['count'] - P['L4_lines_max'])
    # the levels of each plaza (Appendix A): every plaza is ground at L0-L2; an enclosed plaza is drawn at L3 and L4
    # when a kept line of that level enters it
    for z in getattr(world, 'plaza_recs', []):
        z['levels'] = ['L0', 'L1', 'L2'] + [lv for lv, ln in (('L3', lines3), ('L4', lines4))
                                            if z['id'] in ln.get('outlines', [])]
    lines4['excess_reason'] = excess_why if lines4['excess'] else None
    if lines4['dropped_landmarks']:
        l4 = [en for en in l4 if en['id'] not in lines4['dropped_landmarks']]
        b4['kept'] = [en['id'] for en in l4]
        b4['dropped'] = b4['dropped'] + lines4['dropped_landmarks']
        b4['count'] -= sum(b4['landmark_units'].get(k, 0) for k in lines4['dropped_landmarks'])
        b4['landmark_units'] = {k: v for k, v in b4['landmark_units'].items() if k not in lines4['dropped_landmarks']}
    world.L4_landmarks = [en['id'] for en in l4]
    world.L4_exit_words_dropped = b4['exit_words_dropped']
    world.L4_exit_words_kept = set(b4.get('exit_words_kept', []))
    world.L4_exit_names = l4_exit_names(world, exits_l4)
    if plan4:
        # the arrows actually kept carry at most the words planned for them
        actual = sum(words(forms[world.L4_exit_names[k]]['L4']) for k in world.L4_exit_words_kept
                     if world.L4_exit_names.get(k))
        b4['count'] += actual - b4['exit_units']
        b4['exit_units'] = actual
    world.L4_words = b4['count']
    world.budgets = {'L3': b3, 'L4': b4}
    L4 = dict(m4, exits_kept=sorted(exits_l4), lines=lines4)
    L4['why'] = ('4.2 minor of the L3 network on the landmark fronts kept at L4, the hub and one exit per road / '
                 'footpath; crossings contracted, plazas one place, access stubs under %.0f m contracted, degree-2 '
                 'places bridged, two lines between the same places reduced to one (within parallel_chain_ratio '
                 '%.1f the more used, else the shorter)' % (um(P, 'spur_min_u'), P['parallel_chain_ratio']))
    if loops:
        L4['why'] += '; under hub_tree_loops only the hub tree within the L3 network (one walk to each place)'
    w3 = set(L3['keep_edges'])
    w4 = {e for c in L4['connections'] for e in c['edges']}
    L4['ways_vs_L3'] = {'L3_ways': len(w3), 'L4_ways': len(w4), 'L4_within_L3': w4 <= w3,
                        'L3_lines': len(L3['connections']), 'L4_lines': len(L4['connections']),
                        'L3_strictly_more': w4 < w3 and len(L3['connections']) > len(L4['connections'])}
    world.L3c, world.L4c = L3, L4
    return L3, L4


def level_bounds(world):
    """The level content bounds of 4.2 (frozen in the spec before drawing), 1.8.0 (2.1, the paper's Def. 3, mx 16
    Nov): L3 draws a SUBGRAPH H of G*: the ways it keeps (the hub tree, or a recorded switch), each drawn as itself,
    every G* place on them drawn as its own place, connected, holding every landmark's front, at least one way of G*
    dropped; L4 draws a MINOR of L3's ways that keeps every named place and how they connect and contracts other
    places. No level drops a named place: the name and word budgets of 4.2 are recorded with their excess, and the
    line budget removes only the alternative routes and street closures, never a landmark."""
    _level_bounds_173(world)
    world.L4_landmarks_173 = list(world.L4_landmarks)
    P = world.P
    G = world.G
    mpp = world.mpp
    hub = world.hub
    words = WD.count_words
    mode = ((world.inp.approval or {}).get('switches') or {}).get('l3_network', P['l3_network'])
    tree = mode in ('hub_tree', 'hub_tree_loops')
    loops = mode == 'hub_tree_loops'
    pzs = world.plazas = content.plazas(world)
    groups = [z['members'] for z in pzs]
    enc_groups = [z['members'] for z in pzs if z.get('enclosed')]
    hub_pz = next((z for z in pzs if z['hub']), None)
    roots = content.hub_roots(world, pzs)
    rootset = set(roots)
    ring_hub = hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND) and bool(hub.get('branch_set_L4'))
    hub_group3 = hub_pz['members'] if hub_pz else (sorted(hub['branch_set_L4']) if ring_hub else None)
    exits_kept, world.exit_choice_L4 = content.exit_choice(world, roots)
    # the exits L3 draws: one per road and per footpath (the hub tree's terminals), every way exit under a switch
    drawn3 = set(exits_kept) if tree else {ex['node'] for ex in world.exits}
    front = {en['id']: en.get('front_node_int') for en in world.Lambda}
    lam = list(world.Lambda)
    must = [en for en in lam if en['top_k'] or en.get('is_goal')]
    further = [en for en in lam if not (en['top_k'] or en.get('is_goal'))]
    fronts_all = sorted({front[en['id']] for en in lam if front[en['id']] is not None})
    street, lawn_w = content.way_classes(world)
    attached, left_out, closures, pav_removed, lost, alts = {}, [], [], [], [], []
    usage = collections.Counter()
    if tree:
        terms = sorted({front[en['id']] for en in must if front[en['id']] is not None} | set(exits_kept))
        kept, walks, lost = content.hub_tree(world, roots, terms, exclude=lawn_w)
        for es in walks.values():
            usage.update(es)
        closures = content.street_closures(world, kept, street, groups + ([hub_group3] if ring_hub else []))
        kept |= set(closures)
        kept, pav_removed = content.one_pavement(world, kept, terms + roots, usage, street, P['parallel_chain_ratio'])
        kept = content.prune_dead_ends(G, kept, set(terms) | rootset)
        closures = [e for e in closures if e in kept]
        # every further landmark joins the network at its front, else by its shortest walk to it (1.8.0: no level
        # drops a named place, so the walk is kept whatever its length)
        for en in further:
            f = front[en['id']]
            if f is None:
                left_out.append((en['id'], 'no front'))
                continue
            kn = content.nodes_of(G, kept) or set(rootset)
            es = content.walk_to(world, f, kn, exclude=lawn_w)
            if es is None:
                left_out.append((en['id'], 'no walk in G* to the network'))
                continue
            kept |= set(es)
            usage.update(es)
            attached[en['id']] = es
        if loops:
            # 4.2 (hub_tree_loops): every way that closes a loop between two places the hub tree draws (two doors into
            # one hall, a corridor ring), never a lawn walk or a removed second pavement
            terms_l = set(terms) | {front[k] for k in attached if front[k] is not None} | rootset
            excl = set(lawn_w) | {e for es in pav_removed for e in es}
            alts = content.loop_chains(world, kept, terms_l, groups + ([hub_group3] if ring_hub else []),
                                       exclude=excl)
            for a_ in alts:
                kept |= set(a_['edges'])
            # and the rooms that open onto the network: an enclosed plaza no kept way enters, joined to the network
            # by its door way when that walk is one line (content.one_line_walk); the nearest room first
            kn = content.nodes_of(G, kept) | rootset
            rooms = []
            for z in sorted((z for z in pzs if z.get('enclosed')), key=lambda z: z['id']):
                if set(z['members']) & kn:
                    continue
                best = None
                for m in sorted(z['members']):
                    es = content.one_line_walk(world, m, kn, allowed=set(G.edges) - excl)
                    if es:
                        L_ = float(sum(G.length(e, mpp) for e in es))
                        if best is None or L_ < best[0]:
                            best = (L_, m, es)
                if best is not None:
                    end = best[1]
                    for e in best[2]:
                        end = G.other(e, end)
                    rooms.append({'ends': (best[1], end), 'edges': list(best[2]), 'length_m': best[0],
                                  'room': best[1], 'plaza': z['id']})
            rooms.sort(key=lambda r: (round(r['length_m'], 6), r['plaza']))
            for r in rooms:
                kept |= set(r['edges'])
            alts += rooms
    else:
        terms = fronts_all + [ex['node'] for ex in world.exits] + list(hub.get('arm_terminals', []))
        sw = content.l3_network(world, terms, mode=mode, stretch=P['l3_stretch'])
        kept = set(sw['keep_edges'])
        attached = {en['id']: [] for en in further}
    if ring_hub:
        # the ways around a ring or island hub's island (B.6: its branch set), drawn around the hub's circle
        kept |= content.hub_inner(G, hub_group3)
    exits3 = world.L3_exits = sorted(drawn3)
    # the terminals L3 must hold: every landmark's front, the exits it draws, the hub's roots on it
    need3 = set(fronts_all) | set(exits3)
    anchor = rootset if rootset else set(fronts_all[:1])
    plaza_joins = {}

    def finish3(k):
        """L3 is connected (2.1): every plaza it enters at two or more of its places joined inside by the plaza's own
        ways (so that L4 contracts it into one place of L3's ways), the pieces that hold no terminal dropped, the
        others joined by their shortest walks, then the dead ends that lead to no terminal pruned."""
        k = set(k)
        for z in pzs:
            add = content.join_inside(world, k, z['members'])
            if add:
                k |= add
                plaza_joins.setdefault(z['id'], set()).update(add)
        live = set()
        for c in content.components(G, k):
            if c & (need3 | rootset):
                live |= c
        k = {e for e in k if G.edges[e]['a'] in live}
        k, js = content.connect(world, k, anchor, extra=need3, exclude=lawn_w)
        k = content.prune_dead_ends(G, k, need3 | (rootset & content.nodes_of(G, k)))
        return k, js
    kept, joins = finish3(kept)
    excess_why = ('kept over the budget: every line left serves a landmark, the hub or an exit (4.2; 1.8.0: no level '
                  'drops a named place)') if tree else ('kept over the budget: the recorded switch l3_network = %s '
                                                        'keeps these ways (4.2)' % mode)
    lines3 = {'max': P['L3_lines_max'], 'dropped_landmarks': [], 'dropped_closures': [], 'dropped_alternatives': [],
              'unit': 'strokes: chains of ways through the places where two of them meet; an enclosed plaza\'s '
                      'outline one stroke'}

    def entered(k):
        kn = content.nodes_of(G, k)
        return [z for z in pzs if z.get('enclosed') and set(z['members']) & kn]

    def nlines(k):
        # 4.2 LINES (1.8.0): a line is one visual stroke, a chain of ways through the places where two of them meet
        # (a place of the subgraph drawn on a stroke is no new line); an enclosed plaza's outline is one line
        return len(content.strokes(G, k)) + len(entered(k))
    while nlines(kept) > P['L3_lines_max']:
        if len(alts) > 1:
            # the alternative routes go first: the rooms (the farthest first), then the closures (the longest first);
            # one stays, so that L3 keeps more ways than L4
            a_ = alts.pop()
            kept -= set(a_['edges'])
            lines3['dropped_alternatives'].append([world.nid[n] for n in a_['ends']])
        elif closures:
            e = min(closures, key=lambda x: (G.length(x, mpp), x))
            closures.remove(e)
            kept.discard(e)
            lines3['dropped_closures'].append(world.eid[e])
        else:
            break
        kept, js = finish3(kept)
        joins += js
    # 2.1: a subgraph drops some ways: when L3 would keep every way of G*, the longest closure or alternative whose
    # removal keeps L3 connected is dropped
    all_dropped_none = set(kept) >= set(G.edges)
    if all_dropped_none:
        cands = sorted(set(closures) | {e for a_ in alts for e in a_['edges']},
                       key=lambda x: (-G.length(x, mpp), x))
        for e in cands:
            k2 = set(kept) - {e}
            if len(content.components(G, k2, need3)) == 1:
                kept = k2
                lines3['dropped_to_be_a_subgraph'] = world.eid[e]
                break
    lines3['count'] = nlines(kept)
    lines3['strokes'] = len(content.strokes(G, kept))
    if enc_groups:
        lines3['outlines'] = [z['id'] for z in entered(kept)]
    lines3['excess'] = max(0, lines3['count'] - P['L3_lines_max'])
    lines3['excess_reason'] = excess_why if lines3['excess'] else None
    keep3 = sorted(kept)
    places3 = sorted(content.nodes_of(G, keep3))
    conns3 = [{'u': G.edges[e]['a'], 'v': G.edges[e]['b'], 'edges': [e], 'nodes': [G.edges[e]['a'], G.edges[e]['b']],
               'length_m': G.length(e, mpp), 'usage': usage.get(e, 0)} for e in keep3]
    world.L3_landmarks = [en['id'] for en in lam if en['id'] not in {k for k, _ in left_out}]
    # the names of L3 (4.2 BUDGETS, recorded): the hub word, every named exit L3 draws, every landmark and every named
    # area; none is dropped (1.8.0), the excess over L3_names_max is recorded
    named3 = [(e['key'], 1) for e in exit_entries(world) if e['name'] and (e['node'] is None or e['node'] in drawn3)]
    world.L3_exit_words_kept = {k for k, _ in named3}
    world.L3_exit_words_dropped = False
    areas3 = [a['id'] for a in world.areas if not a['landmark'] and a['name'] is not None]
    world.L3_areas = areas3
    n3 = (1 if hub.get('name') else 0) + len(named3) + len(world.L3_landmarks) + len(areas3)
    b3 = {'unit': 'names', 'max': P['L3_names_max'], 'count': n3, 'fixed': 1 if hub.get('name') else 0,
          'exit_units': len(named3), 'exit_words_dropped': False, 'exit_words_kept': [k for k, _ in named3],
          'exit_words_dropped_keys': [], 'landmark_units': {k: 1 for k in world.L3_landmarks},
          'kept': list(world.L3_landmarks), 'dropped': [k for k, _ in left_out], 'areas': areas3, 'areas_dropped': [],
          'excess': max(0, n3 - P['L3_names_max'])}
    b3['excess_reason'] = ('kept over the budget: no level drops a named place (2.1; 1.8.0)' if b3['excess'] else None)
    world.L3_names = n3
    L3 = {'subgraph': True, 'places': places3, 'branch_sets': {n: [n] for n in places3}, 'hub_place': None,
          'connections': conns3, 'stubs': [], 'terminals': sorted(need3 | (rootset & set(places3))),
          'hub_members_left_out': [], 'parallel_removed': [], 'loops_dropped': [],
          'mode': mode, 'stretch': P['l3_stretch'], 'keep_edges': keep3, 'keep_nodes': places3,
          'drop_edges': sorted(set(G.edges) - set(keep3)), 'closures': sorted(e for e in closures if e in kept),
          'pavements_removed': pav_removed, 'attached': {k: v for k, v in attached.items()}, 'left_out': left_out,
          'unreachable': lost, 'lawn_walks': sorted(lawn_w), 'street_ways': len(street), 'lines': lines3,
          'alternatives': [dict(a_) for a_ in alts], 'joins': joins,
          'plaza_joins': {k: sorted(e for e in v if e in kept) for k, v in sorted(plaza_joins.items())},
          'strokes': content.strokes(G, keep3),
          'plazas': [{'id': z['id'], 'members': z['members'], 'hub': z['hub'], 'place': None} for z in pzs]}
    L3['why'] = ('4.2 L3 %s, drawn as a subgraph of G* (2.1; 1.8.0): %s; every kept way drawn as itself and every G* '
                 'place on it as its own place, the pieces joined by their shortest walks, dead ends that lead to no '
                 'terminal pruned' % (mode, 'the union of the shortest walks from the hub to the top-K fronts and one '
                                            'exit per road and per footpath, the street closures, one pavement per '
                                            'street, every further landmark joined by its shortest walk' if tree else
                                      'a recorded switch over every landmark front, way exit and hub arm terminal'))
    if loops:
        L3['why'] += ('; plus every way that closes a loop between two places it draws (a chain of ways off the '
                      'network, its dead ends cut, whose ends are two different places) and the door way of every '
                      'room (an enclosed plaza) that opens onto the network by one line')
    if ring_hub:
        L3['why'] += '; the ways around the hub\'s island (its branch set), drawn around the hub\'s circle'
    # ---- L4: the minor of L3's ways on every landmark's front, the hub and one exit per road and per footpath
    allowed4 = set(keep3)
    P3 = set(places3)
    exits_l4 = [n for n in exits_kept if n in P3]
    roots4 = [n for n in roots if n in P3] or roots
    fronts4 = [n for n in fronts_all if n in P3]
    # a minor of L3's ways (2.1): every place of L4 contracts places L3 draws, joined by L3's ways. The hub: its
    # members on L3 (with the roots of its tree) joined by L3's shortest walks between them, through no other named
    # place where it can; a plaza: each piece of its members that L3's ways inside it join
    hub_group4 = hub_pz['members'] if hub_pz else (
        content.hub_piece(G, allowed4, hub.get('branch_set_L4', []), hub.get('ring_nodes', []))
        if hub['kind'] in (WD.HUB_RING, WD.HUB_ISLAND) else None)
    if hub_group4 is not None:
        hub_group4 = sorted(content.join_in(world, allowed4, ({n for n in hub_group4 if n in P3} |
                                                              {n for n in roots4 if n in P3}),
                                            avoid=set(fronts4) | set(exits_l4)))
    # 1.8.0 (rounds 2 and 3; 2.1, Def. 3: M4 keeps every landmark as its own place): L4's groups, each holding at most
    # one landmark's front (a room so split is no place of L4: its walls are not drawn, its landmarks joined by L3's
    # ways), and the hub tree's roots in the hub's piece, where every walk of L4 starts (content.l4_groups)
    # 1.8.1: an adapter's pin of L4's places (l4_place_key: a place keyed by another of its members), for a level whose
    # every layout fails a blocking check otherwise (recorded)
    inv_ = {v: k for k, v in world.nid.items()}
    kpin4_ = {inv_[a]: inv_[b] for a, b in (P.get('l4_place_key') or []) if a in inv_ and b in inv_}
    grp4 = content.l4_groups(G, allowed4, hub_group4, roots4, fronts4, pzs, P3, hub.get('centre_px'))
    hub_group4, roots4 = grp4['hub_group'], grp4['roots']
    named4 = {'hub_fronts_own_places': sorted(world.nid[n] for n in grp4['hub_fronts_own_places']),
              'plazas_split': list(grp4['plazas_split'])}
    if kpin4_:
        named4['place_key_pinned'] = sorted([world.nid[a], world.nid[b]] for a, b in kpin4_.items())
    split4 = set(named4['plazas_split'])
    closures4 = set(L3['closures'])
    lines4 = {'max': P['L4_lines_max'], 'dropped_landmarks': [], 'dropped_closures': []}

    def build4():
        # 4.2 (hub_tree_loops): L4 is the hub tree within L3's ways, one walk from the hub to each place it keeps (NO
        # ALTERNATIVE ROUTE); the ways inside one place of the minor (the hub's branch set, a plaza) stay
        tset = sorted(set(fronts4) | set(exits_l4) | (set(roots4) if hub['kind'] == WD.HUB_POINT else set()))
        return content.l4_build(world, allowed4, tset, grp4, hub_group4 if hub['kind'] != WD.HUB_POINT else None,
                                hub.get('ring_nodes', []) if hub['kind'] == WD.HUB_RING else (), fronts4, exits_l4,
                                loops, um(P, 'spur_min_u'), um(P, 'stand_radius_u'), P['parallel_chain_ratio'],
                                key_pin=kpin4_)

    def rooms4(m):
        # the rooms L4 draws: the enclosed plazas it holds as places (a split room is none, 1.8.0 round 2)
        return [z for z in content.outlines_in(pzs, m) if z['id'] not in split4]

    def nlines4(m):
        return len(m['connections']) + len(rooms4(m))
    m4 = build4()
    while nlines4(m4) > P['L4_lines_max']:
        cl = [c for c in m4['connections'] if set(c['edges']) & closures4]
        if not cl:
            break
        c = min(cl, key=lambda c: (c['length_m'], min(c['edges'])))
        allowed4 -= set(c['edges'])
        closures4 -= set(c['edges'])
        lines4['dropped_closures'].append([world.eid[e] for e in c['edges']])
        m4 = build4()
    lines4['count'] = nlines4(m4)
    if enc_groups:
        lines4['outlines'] = [z['id'] for z in rooms4(m4)]
    lines4['excess'] = max(0, lines4['count'] - P['L4_lines_max'])
    lines4['excess_reason'] = ('kept over the budget: every line left serves a landmark, the hub or an exit (4.2; '
                               '1.8.0: no level drops a named place)') if lines4['excess'] else None
    # the levels of each plaza (Appendix A): every plaza is ground at L0-L2; an enclosed plaza is drawn at L3 when a
    # kept way enters it and at L4 when a kept line of the minor enters it
    for z in getattr(world, 'plaza_recs', []):
        z['levels'] = ['L0', 'L1', 'L2'] + [lv for lv, ln in (('L3', lines3), ('L4', lines4))
                                            if z['id'] in ln.get('outlines', [])]
    # L4 words (4.2 BUDGETS, recorded): the hub word, the exit words (one arrow per road and per footpath: a road
    # counts the longest name among its way exits that L3 names), every landmark (a "P" box beside another word
    # counts its "P") and every named area; none is dropped (1.8.0), the excess over L4_words_max is recorded
    forms = world.exit_forms = exit_forms(world)
    ents = exit_entries(world)
    plan4, seen4 = [], set()
    for e in ents:
        k4 = ('road:%s' % e['road']) if e['road'] else ('foot:%s' % world.nid[e['node']])
        if k4 in seen4:
            continue
        seen4.add(k4)
        mine = [x for x in ents if x['road'] == e['road']] if e['road'] else [e]
        nms = [x['name'] for x in mine if x['name'] and x['key'] in world.L3_exit_words_kept]
        u = max([words(forms[n]['L4']) for n in nms] or [0])
        if u:
            plan4.append((k4, u))

    def unit4(en):
        lab = en['labels']['L4']
        return words(lab) + (1 if WD.draw_class(en['kind'], en.get('tall_thin')) == WD.DRAW_LOT and lab != WD.P_MARK
                             else 0)
    world.L4_landmarks = [en['id'] for en in lam if en['id'] in world.L3_landmarks]
    world.L4_exit_words_kept = {k for k, _ in plan4}
    world.L4_exit_words_dropped = False
    world.L4_exit_names = l4_exit_names(world, exits_l4)
    exit_units = sum(words(forms[world.L4_exit_names[k]]['L4']) for k in world.L4_exit_words_kept
                     if world.L4_exit_names.get(k))
    area_units = sum(words(WD.cap(a['kind'].split()[-1])) for a in world.areas if a['id'] in areas3)
    lm_units = {en['id']: unit4(en) for en in lam if en['id'] in world.L4_landmarks}
    n4 = words(hub.get('name')) + exit_units + sum(lm_units.values()) + area_units
    b4 = {'unit': 'words', 'max': P['L4_words_max'], 'count': n4, 'fixed': words(hub.get('name')), 'scale_words': 0,
          'exit_units': exit_units, 'exit_words_dropped': False, 'exit_words_kept': sorted(world.L4_exit_words_kept),
          'exit_words_dropped_keys': [], 'landmark_units': lm_units, 'kept': list(world.L4_landmarks), 'dropped': [],
          'areas': list(areas3), 'areas_dropped': [], 'area_units': area_units, 'excess': max(0, n4 - P['L4_words_max'])}
    b4['excess_reason'] = ('kept over the budget: no level drops a named place (2.1; 1.8.0)' if b4['excess'] else None)
    world.L4_words = n4
    world.budgets = {'L3': b3, 'L4': b4}
    L4 = dict(m4, exits_kept=sorted(exits_l4), lines=lines4, named_places=named4, plazas_split=sorted(split4))
    L4['why'] = ('4.2 minor of the L3 network on every landmark\'s front, the hub and one exit per road / footpath '
                 '(1.8.0: it keeps every named place, each landmark its own place); crossings contracted, plazas one '
                 'place unless that would join two landmarks, access stubs under %.0f '
                 'm contracted (never into another named place), degree-2 places bridged, two lines between the same '
                 'places reduced to one (within parallel_chain_ratio %.1f the more used, else the shorter)'
                 % (um(P, 'spur_min_u'), P['parallel_chain_ratio']))
    if loops:
        L4['why'] += '; under hub_tree_loops only the hub tree within the L3 network (one walk to each place)'
    w3 = set(keep3)
    w4 = {e for c in L4['connections'] for e in c['edges']}
    L4['ways_vs_L3'] = {'L3_ways': len(w3), 'L4_ways': len(w4), 'L4_within_L3': w4 <= w3,
                        'L3_strokes': lines3['strokes'], 'L4_lines': len(L4['connections']),
                        'L3_strictly_more': w4 < w3}
    world.L3c, world.L4c = L3, L4
    return L3, L4


def scale_values(world):
    E = world.inp.extent_m
    b1 = max(v * 10 ** k for k in range(-1, 6) for v in (1, 2, 4, 5) if v * 10 ** k <= E / 6)
    b = max(v * 10 ** k for k in range(-1, 6) for v in (1, 2, 5) if v * 10 ** k <= 0.4 * E)
    world.scale_B1, world.scale_B = b1, b
    return b1, b


def build_spec(world, area, fonts, created=True):
    inp, P = world.inp, world.P
    hub = world.hub
    nid = world.nid
    approval = inp.approval
    spec = {
        'area': area,
        'what': 'MapLadder area spec: the five ladder human maps L0-L4 (PROMPT.md, Appendix A)',
        'engine': engine_identity(),
        'created': datetime.datetime.now().isoformat(timespec='seconds') if created else None,
        'inputs': {k: v for k, v in inp.files.items()},
        'class_table_source': inp.class_table_source,
        'input_check': {'passed': True, 'problems': [], 'notes': inp.notes, 'summary': inp.summary()},
        'class_roles': world.surf.record['class_roles'],
        'adapter': world.adapter_record,
        'warnings': list(world.warnings),
        'yards': world.surf.yards,
        'merged_objects': world.C.merged,
        'nested_objects': world.C.nested,
        'building_footprints_from_raster': world.C.footprint_sources,
        'crossings': {'zebras': len([z for z in world.zebras if z.get('source') == 'zebra']),
                      'crossings_json': len([z for z in world.zebras if z.get('source') == 'crossings.json']),
                      'inferred': [dict({'a': nav(world, z['a_px']).round(3).tolist(),
                                         'b': nav(world, z['b_px']).round(3).tolist(),
                                         'from_junction_m': z.get('from_junction_m')},
                                        **({'moved_from': z['moved_from']} if z.get('moved_from') else {}))
                                   for z in world.inferred],
                      # 1.6.1 (B.1): the inferred crossings a given one replaced, and the meta's road paint (informational)
                      'painted': [{'a': nav(world, z['a_px']).round(3).tolist(),
                                   'b': nav(world, z['b_px']).round(3).tolist(),
                                   'from_junction_m': z.get('from_junction_m'), 'by': z['by'],
                                   'by_a': nav(world, z['by_a_px']).round(3).tolist(),
                                   'by_b': nav(world, z['by_b_px']).round(3).tolist(),
                                   'offset_m': round(z['offset_m'], 3)} for z in getattr(world, 'painted', [])],
                      'road_paint': world.inp.road_paint,
                      'road_paint_absent': world.paint_absent},
        'goals_not_drawn': world.goals_not_drawn,
        'access_facts': [{k: v for k, v in f.items() if k != 'uv'} for f in world.access_facts],
        'access_legend': world.access_legend,
        'surface': world.surf.record,
        # 1.7.2 (B.1 strip_aspect): the strip skeleton's handling of the elongated wide parts (only where one exists)
        **({'wide_strips': {'joins': world.net.record.get('wide_joins') or [],
                            'spurs_pruned': world.net.record.get('wide_spurs_pruned', 0)}}
           if getattr(world.surf, 'elongated', None) is not None and world.surf.elongated.any() else {}),
        'paint': world.paint_record,
        'frame': {'x0': inp.fx0, 'y0': inp.fy0, 'extent_m': inp.extent_m, 'mpp': inp.mpp, 'north': 'up',
                  'world_frame': WD.WORLD_FRAME, 'capture_frame': inp.capture_world_frame, 'pixel_to_nav': {
                      'A': inp.A_pix.tolist(), 'b': inp.b_pix.tolist(),
                      'note': 'nav(u, v) = A [u, v] + b for capture pixel centres (u, v); the manifest applied with '
                              'z = the median tile z_ref'}},
        'page': {'master_px': P['page']['master_px'], 'reader_px': P['page']['reader_px'],
                 'L0_master_px': [inp.N, inp.N], 'L0_reader_px': [2000, 2000],
                 'body_px': P['page']['body_px'], 'titles': world.titles, 'legend_L1': world.legend_L1,
                 'legend_L2_icons': world.legend_L2_icons, 'fill_px': {'L3': P['fill_px'], 'L4': P['fill_px']},
                 'fonts': fonts},
        'hub': {'kind': hub['kind'],
                'centre_world': nav(world, hub['centre_px']).round(3).tolist() if 'centre_px' in hub else None,
                'island_outline_world': (nav(world, hub['island_outline_px']).round(3).tolist()
                                         if 'island_outline_px' in hub else None),
                'island_r_m': hub.get('R_m'), 'circularity': hub.get('circularity'), 'aspect': hub.get('aspect'),
                'arms': hub.get('arms'), 'arm_runs': hub.get('arm_runs'),
                'islands_tested': [{k: v for k, v in t.items() if k != 'outline_px'} for t in world.hub_tested],
                'ring_nodes_cyclic': [nid[n] for n in hub.get('ring_nodes', []) if n in nid],
                'ring_angles_deg': hub.get('ring_angles_deg'), 'cycle_around_island': hub.get('cycle_around'),
                'arm_terminals': [nid[n] for n in hub.get('arm_terminals', []) if n in nid],
                'branch_set_L4': [nid[n] for n in hub.get('branch_set_L4', []) if n in nid],
                'branch_representative': nid.get(hub.get('branch_representative')),
                'central': hub.get('central'), 'walk_share': hub.get('walk_share'),
                'walks_through_band': hub.get('walks_through_band'),
                'walks_through_top_junction': hub.get('walks_through_top_junction'),
                'ring_snap_deg': P['ring_snap_deg'], 'name': hub.get('name'), 'name_source': hub.get('name_source'),
                'labels': hub.get('labels')},
        'area_name': world.area_name,
        'prominence_order': world.prominence,
        'approval': {'source': 'approval.json' if approval else 'none', 'names': (approval or {}).get('names', {}),
                     'switches': (approval or {}).get('switches', {}),
                     'accept_deviations': (approval or {}).get('accept_deviations', []),
                     'applied': [{k: (nid.get(v, v) if k == 'thing' and not isinstance(v, str) else v)
                                  for k, v in a.items()} for a in world.approval_applied],
                     'not_applied': world.approval_unused,
                     'verbatim': approval} if approval else 'none',
        'landmarks': [],
        'excluded_candidates': world.excluded,
        'areas': [],
        'plazas': PZ.spec_records(world),
        'exits': [],
        'roads': [],
        'destinations': [],
        'level_content': {},
        'params': {lv: PM.level_strengths(P, lv) for lv in ('L1', 'L2', 'L3', 'L4')},
        'params_all': P,
        'distortion_limits': P['distortion_limits'],
        'obviousness_weights': P['obviousness_weights'], 'obviousness_normalisation': world.norm,
        'top_k': P['top_k'], 'max_landmarks': P['max_landmarks'],
        'road_params': {k: P[k] for k in ('road_exit_min_u', 'sidewalk_band_u', 'median_max_u', 'road_end_on_road_min',
                                          'frame_end_tolerance_u', 'opening_exit_u')},
        'r_star_frame_ends': [{('end_world' if k == 'end_px' else k):
                               (nav(world, np.array(v, float)).round(3).tolist() if k == 'end_px' else v)
                               for k, v in fe.items()} for fe in world.rstar_frame_ends],
        'spur_min_u': P['spur_min_u'], 'seed': P['seed'],
        'scale': dict({'B1_m': world.scale_B1, 'B_m': world.scale_B}, **world.surf.scale_record()),
        'fragments': world.fragments, 'final_fragments': world.final_fragments,
        **({'fronts_refound': world.fronts_refound} if getattr(world, 'fronts_refound', None) else {}),
        'decisions': world.decisions,
        'label_table': world.label_table,
        'label_chains': world.label_chain,
        'label_class_raised': world.label_class_raised,
        'label_class': world.label_class,
    }
    for en in world.Lambda:
        members = [world.C.items[m] for m in en['members']]
        fps = []
        for m in members:
            fps += poly_world(world, m['footprint_px'])
        spec['landmarks'].append({
            'id': en['id'], 'kind': en['kind'], 'group': en['group'],
            'objects': [o for m in members for o in m['objects']],
            'members': [m['id'] for m in members], 'front_node': nid.get(en.get('front_node_int')),
            'footprint_world': fps, 'area_m2': en['area_m2'], 'height_m': en['height_m'],
            'distinctness': en['distinctness'], 'public_use': en['public_use'],
            'is_destination': en.get('is_destination'),
            'obviousness': en['s'], 'obviousness_terms': {'n_log_area': en['n_area'], 'n_log_height': en['n_height']},
            'rank': en['rank'], 'top_k': en['top_k'], 'levels': en['levels'], 'labels': en['labels'],
            'name_source': en['name_source'], 'attribute': en.get('attribute'), 'pictogram': en.get('pictogram'),
            'shape': members[0]['shape'], 'roof_family': members[0].get('roof_family'),
            'front_walk_m': (en.get('front') or en.get('front1') or {}).get('walk_m')})
    for a in world.areas:
        spec['areas'].append({'id': a['id'], 'kind': a['kind'], 'outline_world': poly_world(world, a['footprint_px']),
                              'label_world': nav(world, np.array(a['footprint_px'].representative_point().coords[0]))
                              .round(3).tolist(),
                              'obviousness': a['obviousness'], 'levels': a['levels'], 'labels': a['labels'],
                              'name_source': a['name_source'], 'landmark': a['landmark'], 'area_m2': a['area_m2']})
    for ex in world.exits:
        spec['exits'].append({'node': nid[ex['node']], 'side': ex['side'], 'road': ex['road'], 'kind': ex['kind'],
                              'assign': ex['assign'], 'name': ex.get('name'), 'name_source': ex.get('name_source'),
                              'levels': ex['levels'], 'labels': ex['labels']})
        if ex.get('through_opening') is not None:
            spec['exits'][-1]['through_opening'] = ex['through_opening']
    if getattr(world, 'frame_portals', None):
        # B.5 (1.5.1): the runs of open ground along the frame that are portals of G*, not footpaths (no arrow)
        spec['frame_portals'] = [dict(fp, node=nid[fp['node']]) for fp in world.frame_portals]
    for r in world.roads:
        spec['roads'].append({'id': r['id'], 'side': r['side'],
                              'frame_point': nav(world, r['frame_point_px']).round(3).tolist(),
                              'width_m': r['width_m'], 'r_star_chain': r.get('r_star_chain', []),
                              'r_star_ends': [world.rnid[e['rstar_node']] for e in r['ends']],
                              'way_exits': [nid[n] for n in r['way_exits']], 'road_exit': not r['way_exits'],
                              'L4_arrow': (nid.get(world.exit_choice_L4.get(r['id']))
                                           if world.exit_choice_L4.get(r['id']) is not None else 'road end')})
        if r.get('name'):
            # a road without a way exit is an exit at its own end: its name and labels (B.4, B.5)
            spec['roads'][-1].update({'name': r['name'], 'name_source': r.get('name_source'),
                                      'labels': r.get('labels')})
    for en in world.Lambda:
        if en.get('is_destination'):
            spec['destinations'].append({'goal': (en.get('goal_names') or [en['id']])[0], 'landmark': en['id']})
    if (world.inp.goals or {}).get('goals'):
        spec['goal_matches'] = world.goal_matches      # 1.5.1: by id or by name (1.3)
    L3, L4 = world.L3c, world.L4c

    def minor_rec(M):
        return {'places': [{'place': nid[p], 'branch_set': [nid[n] for n in M['branch_sets'][p]]} for p in M['places']],
                'lines': [{'u': nid[c['u']], 'v': nid[c['v']], 'chain': [world.eid[e] for e in c['edges']],
                           'length_m': round(c['length_m'], 3), 'hub_to_terminal_walks': c.get('usage', 0)}
                          for c in M['connections']],
                'hub_place': nid.get(M['hub_place']),
                'stubs_contracted': [{'front': nid[s_['front']], 'into': nid[s_['into']], 'length_m': s_['length_m'],
                                      'why': 'an access stub under spur_min_u' if s_['kind'] == 'stub' else
                                      'a line under stand_radius_u: the front is at that place'}
                                     for s_ in M['stubs']],
                'parallel_removed': [{'u': nid[c['u']], 'v': nid[c['v']], 'chain': [world.eid[e] for e in c['edges']],
                                      'length_m': c['length_m'], 'hub_to_terminal_walks': c['usage']}
                                     for c in M['parallel_removed']],
                'loops_dropped': [[world.eid[e] for e in es] for es in M['loops_dropped']],
                'line_budget': M['lines']}
    spec['level_content'] = {
        'L3': dict(minor_rec(L3), **{
            'l3_network': L3['mode'], 'l3_stretch': L3['stretch'], 'terminals': [nid[n] for n in L3['terminals']],
            'keep_nodes': [nid[n] for n in L3['keep_nodes']], 'keep_edges': [world.eid[e] for e in L3['keep_edges']],
            'drop_edges': [world.eid[e] for e in L3['drop_edges']], 'landmarks': world.L3_landmarks,
            'exits_drawn': [nid[n] for n in world.L3_exits],
            'street_closures': [world.eid[e] for e in L3['closures']],
            'pavements_removed': [[world.eid[e] for e in es] for es in L3['pavements_removed']],
            'further_landmarks_joined': {k: [world.eid[e] for e in v] for k, v in L3['attached'].items()},
            'landmarks_left_out': [{'landmark': k, 'why': w} for k, w in L3['left_out']],
            'terminals_unreachable': [nid[n] for n in L3['unreachable']],
            'lawn_walks': [world.eid[e] for e in L3['lawn_walks']], 'street_ways': L3['street_ways'],
            'plazas': [{'id': z['id'], 'hub': z['hub'], 'members': [nid[n] for n in z['members']],
                        'place': nid.get(z['place'])} for z in L3['plazas']],
            'areas': world.L3_areas, 'names_on_page': world.L3_names, 'budget': world.budgets['L3'],
            'why': L3['why']}),
        'L4': dict(minor_rec(L4), **{
            'keep_nodes': sorted({nid[n] for p in L4['places'] for n in L4['branch_sets'][p]}),
            'exits_kept': [nid[n] for n in L4['exits_kept']],
            'hub_members_left_out': [nid[n] for n in L4.get('hub_members_left_out', [])],
            'hub_members_left_out_why': ('members of the B.6 branch set that are not on L3\'s kept network or not '
                                         'joined to its largest piece by kept ways (L4 keeps nothing L3 dropped)'),
            'landmarks': world.L4_landmarks, 'words_on_page': world.L4_words,
            'exit_words_dropped': world.L4_exit_words_dropped, 'budget': world.budgets['L4'], 'why': L4['why']}),
    }
    if L3['mode'] == 'hub_tree_loops':
        # 4.2 (hub_tree_loops): the alternative routes L3 keeps, and L3's ways against L4's
        spec['level_content']['L3']['ways_added'] = [
            {'what': 'room door way' if a_.get('room') is not None else 'closure of a loop',
             'ends': [nid[n] for n in a_['ends']], 'length_m': round(a_['length_m'], 2),
             'edges': [world.eid[e] for e in a_['edges']], 'room': a_.get('plaza')} for a_ in L3['alternatives']]
    spec['level_content']['L4']['ways_vs_L3'] = L4['ways_vs_L3']
    # 1.8.0 (round 2): every landmark its own place of L4: the hub's fronts given their own places, the plazas split
    # (no place of L4), the contractions refused because they would join two landmarks
    if L4.get('named_places') is not None:
        spec['level_content']['L4']['named_places'] = dict(
            L4['named_places'], merges_refused=[[nid[a], nid[b]] for a, b in L4.get('named_merges_refused', [])])
    # 1.8.0 (2.1): L3 is a subgraph of G* (every place and way drawn as itself), its visual strokes, the walks that
    # joined its pieces; the destinations' rule
    spec['level_content']['L3'].update({
        'subgraph': bool(L3.get('subgraph')),
        'strokes': [[world.eid[e] for e in s_['edges']] for s_ in L3.get('strokes', [])],
        'joins': [{'to': nid[j['to']], 'edges': [world.eid[e] for e in j['edges']], 'length_m': j['length_m']}
                  for j in L3.get('joins', [])],
        'plaza_joins': {k: [world.eid[e] for e in v] for k, v in (L3.get('plaza_joins') or {}).items()}})
    spec['destinations_rule'] = ('the goals file\'s goals' if (world.inp.goals or {}).get('goals') else
                                 'the landmarks the 1.7.3 budgets kept at L4 (top K, then the further prefix of the '
                                 'order within 12 words and 12 lines); every level keeps every landmark (1.8.0)')
    return spec


def salience_md(world):
    L = []
    L.append('# Salience (obviousness ranking) of %s\n' % world.area)
    L.append('Obviousness s = 0.30 n(log area) + 0.30 n(log(1 + height)) + 0.20 distinctness + 0.20 public_use '
             '(B.2), normalised over the eligible candidates; ties: nearer to the frame centre, then the smaller id.\n')
    L.append('| rank | id | kind | name (L1) | area m2 | height m | n(log area) | n(log(1+h)) | distinctness | '
             'public use | s | in Lambda | top K |')
    L.append('|---|---|---|---|---|---|---|---|---|---|---|---|---|')
    lam = {en['id']: en for en in world.Lambda}
    for k, en in enumerate(world.ranking):
        L.append('| %d | %s | %s | %s | %.1f | %.1f | %.3f | %.3f | %.1f | %.0f | %.3f | %s | %s |' % (
            k + 1, en['id'], en['kind'], en['name'], en['area_m2'], en['height_m'], en['n_area'], en['n_height'],
            en['distinctness'], en['public_use'], en['s'], 'yes' if en['id'] in lam else 'no',
            'yes' if en['id'] in lam and lam[en['id']]['top_k'] else 'no'))
    L.append('\nHub: %s (%s); central = %s (walk share %.2f: %d walks through the ring band, %d through the '
             'most-walked junction outside it); place in the prominence order: %s.\n' % (
                 world.hub.get('name'), world.hub['kind'], world.hub.get('central'), world.hub.get('walk_share') or 0,
                 world.hub.get('walks_through_band') or 0, world.hub.get('walks_through_top_junction') or 0,
                 world.hub.get('place_in_order')))
    L.append('Prominence order: ' + ', '.join('hub' if x == 'hub' else lam[x]['name'] for x in world.prominence) + '\n')
    L.append('## Kept set per level\n')
    L.append('| level | landmarks kept | hub | areas named |')
    L.append('|---|---|---|---|')
    for lv in ('L0', 'L1', 'L2', 'L3', 'L4'):
        kept = [en['labels'][lv] for en in world.Lambda if lv in en['levels']]
        ar = [a['labels'][lv] for a in world.areas if lv in a['levels']]
        L.append('| %s | %s | %s | %s |' % (lv, ', '.join(kept) or '-', world.hub['labels'][lv] if world.hub.get('name')
                                            else '-', ', '.join(ar) or '-'))
    L.append('\n## Excluded candidates\n')
    for x in world.excluded:
        L.append('- %s (%s): %s' % (x['id'], x['kind'], x['reason']))
    L.append('\nFragments of the network (context only, never drawn as ways): %s\n' % (world.final_fragments,))
    return '\n'.join(L) + '\n'


def pictogram_of(en):
    """The pictogram of a landmark (D.3, D.4): recorded in the spec."""
    kind = en['kind']
    if kind == WD.CAR_PARK:
        return 'P box'
    if en.get('tall_thin'):
        return 'spire (L2), zigzag (L3, L4)'
    if kind in WD.SHELTER_KINDS:
        return 'shelter'
    if kind in WD.PANEL_KINDS:
        return 'board %s' % WD.PANEL_MARK.get(kind, '')
    if kind in WD.POINT_KINDS or kind in WD.TALL_THIN_KINDS:
        return 'initial %s' % kind[:1].upper()
    return None


def exit_labels(world):
    """B.4 exits: L0-L2 "to <name>", L3 "to <short name>", L4 "<short name>" (kept exits only), each when the 4.2
    budget keeps its word, by the forms of exit_forms (a short form equal to another label of its level keeps the
    longer form of its chain)."""
    kept4 = set(world.L4c['exits_kept'])
    forms = world.exit_forms
    for e in exit_entries(world):
        nm = e['name']
        if e['node'] is not None:
            levels = ['L0', 'L1', 'L2'] + (['L3'] if e['node'] in world.L3_exits else []) + (
                ['L4'] if e['node'] in kept4 else [])
        else:
            levels = ['L0', 'L1', 'L2', 'L3', 'L4']      # a road's own end keeps its arrow at every level (B.5)
        k4 = ('road:%s' % e['road']) if e['road'] else ('foot:%s' % world.nid[e['node']])
        nm4 = world.L4_exit_names.get(k4) if 'L4' in levels else None
        to = forms[nm]['L2'] if nm else None
        e['thing']['labels'] = {'L0': to, 'L1': to, 'L2': to,
                                'L3': forms[nm]['L3'] if nm and e['key'] in world.L3_exit_words_kept and 'L3' in levels
                                else None,
                                'L4': forms[nm4]['L4'] if nm4 and k4 in world.L4_exit_words_kept else None}
        if e['node'] is not None:
            e['thing']['levels'] = levels


def l4_area_words(world):
    """1.8.0 (round 5; 4.2 BUDGETS): L4 names every named area by its L4 label (the kind word, or the area's name when
    two areas share the kind word or it is met among the landmarks' and the hub's words), settled only here, after the
    plan of level_bounds: the L4 word plan counts each planned area by the words of that label, as the page counts them
    (I8), not by its kind word. A plan whose areas each have a one-word label is left as it is."""
    b4 = (getattr(world, 'budgets', None) or {}).get('L4')
    if not b4 or b4.get('unit') != 'words' or 'area_units' not in b4:
        return
    planned = set(b4.get('areas') or [])
    au = sum(WD.count_words(a['labels']['L4']) for a in world.areas
             if a['id'] in planned and not a['landmark'] and 'L4' in (a.get('levels') or []) and a['labels'].get('L4'))
    if au == b4['area_units']:
        return
    b4['count'] += au - b4['area_units']
    b4['area_units'] = au
    b4['excess'] = max(0, b4['count'] - b4['max'])
    b4['excess_reason'] = 'kept over the budget: no level drops a named place (2.1; 1.8.0)' if b4['excess'] else None
    world.L4_words = b4['count']


def finalise_world(world):
    """Per-thing levels and labels, destinations, titles, legends and the recorded decisions."""
    L3s, L4s = set(world.L3_landmarks), set(world.L4_landmarks)
    goals = (world.inp.goals or {}).get('goals')
    for en in world.Lambda:
        lv = ['L0', 'L1', 'L2']
        if en['id'] in L3s:
            lv.append('L3')
        if en['id'] in L4s:
            lv.append('L4')
        en['levels'] = lv
        # 1.8.0: the destinations without a goals file stay those of the 1.7.3 budgets (_level_bounds_173)
        en['is_destination'] = bool(en.get('is_goal')) if goals else (en['id'] in set(world.L4_landmarks_173))
        en['pictogram'] = pictogram_of(en)
    # areas: named at L0-L3 (one word at L3, unique); at L4 only a kept landmark
    words3 = {}
    for a in world.areas:
        if a['landmark']:
            en = next(e for e in world.Lambda if e['id'] == a['id'])
            a['labels'] = dict(en['labels'])
            a['levels'] = list(en['levels'])
            continue
        if a['name'] is None:
            a['labels'] = {lv: None for lv in ('L0', 'L1', 'L2', 'L3', 'L4')}
            a['levels'] = []
            continue
        one = WD.cap(a['kind'].split()[-1])
        at3 = a['id'] in world.L3_areas
        if at3:
            words3.setdefault(one, []).append(a)
        # 1.8.0: a named area keeps its word at L3 and at L4 (no level drops a named place)
        a['labels'] = {'L0': a['name'], 'L1': a['name'], 'L2': a['name'], 'L3': one if at3 else None,
                       'L4': one if at3 else None}
        a['levels'] = ['L0', 'L1', 'L2'] + (['L3', 'L4'] if at3 else [])
    used = {en['labels']['L3'].lower() for en in world.Lambda} | {(world.hub.get('name') or '').lower()}
    used4 = {en['labels']['L4'].lower() for en in world.Lambda} | {(world.hub.get('name') or '').lower()}
    for one, al in sorted(words3.items()):
        if len(al) > 1 or one.lower() in used:
            for a in al:
                a['labels']['L3'] = a['name']
        if len(al) > 1 or one.lower() in used4:
            for a in al:
                a['labels']['L4'] = a['labels']['L3']
    l4_area_words(world)
    exit_labels(world)
    area = world.area_name['text']
    kinds = []
    for x in world.prominence:
        if x == 'hub':
            k = (world.hub.get('name') or '').lower() if world.hub.get('name_source', '').startswith('kind_word') \
                else WD.SQUARE if world.hub['kind'] == WD.HUB_SQUARE else WD.HUB_WORD_ISLAND.lower()
        else:
            en = next(e for e in world.Lambda if e['id'] == x)
            k = en['kind'] if not en['group'] else WD.plural(en['kind'])
        if k and k not in kinds:
            kinds.append(k)
    cnt = {}
    for en in world.Lambda:
        cnt[en['kind']] = cnt.get(en['kind'], 0) + 1
    kinds = [WD.plural(k) if cnt.get(k, 0) > 1 and not k.endswith('s') else k for k in kinds]
    sub = ', '.join(kinds)
    sub = (sub[:1].upper() + sub[1:] + '; ' if sub else '') + WD.SUBTITLE_END
    world.titles = {'L0': (WD.TITLE_L0 % area) if area else WD.TITLE_L0_PLAIN,
                    'L1': (WD.TITLE_L1 % area) if area else WD.TITLE_L1_PLAIN, 'L1_subtitle': sub,
                    'L2': area, 'L3': (WD.TITLE_L3 % area) if area else None, 'L4': None}
    world.legend_words = legend_words(world)
    world.legend_L1 = []
    world.legend_L2_icons = sorted({en['pictogram'] for en in world.Lambda if en.get('pictogram')})
    world.access_legend = access_legend(world)
    world.decisions = (DECISIONS + decisions_160(world) + decisions_170(world) + decisions_171(world)
                       + decisions_172(world))


def legend_words(world):
    """D.2 (1.5.0): the legend entries and layer words of L1 and L2 name each role by the family of the class words
    the capture used for it: the most frequent class name of the role in the frame (by pixels, as captured;
    normalised), "Floor" for floor and flooring, "Wall" for wall and partition (the fence-like roles drawn as one line
    kind), "Door" for the opening role, "Plant" for vegetation when no object of the role reaches tree_min_height_u;
    the accepted maps' words otherwise. Returns {legend key: word} for the keys that change, and the record."""
    inp, surf, P = world.inp, world.surf, world.P
    counts = np.bincount(np.asarray(inp.tags).ravel(), minlength=256)
    roles = surf.class_roles

    def top_class(rs):
        best = None
        for cid in sorted(roles):
            if roles[cid]['role'] in rs and 0 <= cid < len(counts) and counts[cid] > 0:
                if best is None or counts[cid] > counts[best]:
                    best = cid
        return (roles[best]['names'][0] if roles[best]['names'] else None) if best is not None else None
    rec, words = {}, {}
    side = top_class((RL.SIDEWALK,))
    fam = RL.class_family(side) if side else None
    rec['sidewalk'] = {'class': side, 'family': fam or 'sidewalk'}
    if fam == RL.FAMILY_FLOOR:
        for k in ('sidewalk', 'walkway'):
            words[k] = WD.FAMILY_LEGEND[(k, fam)]
        if not (surf.open_ground.any() or surf.lawn.any()):
            words['open_area'] = WD.FAMILY_LEGEND[('open_area', fam)]
    og = top_class((RL.OPEN_GROUND, RL.LAWN))
    rec['open_ground'] = {'class': og, 'family': 'terrain'}
    fw = top_class(RL.FENCE_LIKE)
    fam_w = RL.class_family(fw) if fw else None
    rec['fence'] = {'class': fw, 'family': fam_w or 'fence'}
    if fam_w == RL.FAMILY_WALL:
        words['fence'] = WD.FAMILY_LEGEND[('fence', fam_w)]
    veg = top_class((RL.VEGETATION,))
    tall = bool(getattr(world, 'trees', None))
    # "Plant" when the role's most frequent class name is plant (1.5.1) or no object of it reaches tree_min_height_u
    plant = (not tall) or (veg is not None and RL.class_family(veg) == RL.FAMILY_PLANT)
    rec['vegetation'] = {'class': veg, 'family': WD.FAMILY_PLANT if plant else 'tree',
                         'objects_reach_tree_min_height': tall}
    if plant:
        words['canopy'] = WD.FAMILY_LEGEND[('canopy', WD.FAMILY_PLANT)]
    op = top_class((RL.OPENING,))
    rec['opening'] = {'class': op, 'family': 'door' if op else None}
    if op:
        words['door'] = WD.L1_LEGEND_DOOR
    out = {k: dict(v, word=words.get({'open_ground': 'paved', 'vegetation': 'canopy', 'opening': 'door'}.get(k, k),
                                     WD.L1_LEGEND.get({'open_ground': 'paved', 'vegetation': 'canopy'}.get(k, k))))
           for k, v in rec.items()}
    out['walkway'] = {'word': words.get('walkway', WD.L1_LEGEND['walkway'])}
    out['open_area'] = {'word': words.get('open_area', WD.L1_LEGEND['open_area'])}
    out['rule'] = ('D.2: each role named by the family of its most frequent class name in the frame (pixels as '
                   'captured); the accepted maps\' words for the outdoor families')
    world.legend_word_of = words
    return out


def access_legend(world):
    """D.2: one legend sentence per measured access fact. <name> is the L1 name of the place the fact refers to, or,
    when that place is not named on the map, of the named place whose footprint contains or touches it; else the fact
    stays out of the legend (recorded)."""
    from shapely.geometry import Point
    C = world.C
    named = []      # (id, L1 name, footprint polygons in capture px)
    for en in world.Lambda:
        named.append((en['id'], en['labels']['L1'], [C.items[m]['footprint_px'] for m in en['members']],
                      {o for m in en['members'] for o in C.items[m].get('objects', [])} |
                      {C.items[m]['id'] for m in en['members']}))
    for a in world.areas:
        if not a['landmark'] and a['labels'].get('L1'):
            named.append((a['id'], a['labels']['L1'], [a['footprint_px']], {a['id']}))
    touch = um(world.P, 'touch_u') / world.mpp      # "touches": within one unit u

    def by_geom(g):
        hit = [(sum(f.area for f in fps), k, nm) for k, nm, fps, _ in named if any(f.contains(g) for f in fps)]
        if not hit:
            hit = [(sum(f.area for f in fps), k, nm) for k, nm, fps, _ in named
                   if any(f.distance(g) <= touch for f in fps)]
        return min(hit) if hit else None
    out = []
    objs = {}
    for o in world.inp.objects:
        objs.setdefault(str(o.get('name')), o)
        objs.setdefault(str(o.get('id')), o)
    for f in world.access_facts:
        text = f.get('access')
        hit = None
        how = None
        if f.get('object') is not None:
            o = objs.get(str(f['object']))
            if o is not None:
                oid = str(o['id'])
                own = [(k, nm) for k, nm, _, ids in named if oid in ids]
                if own:
                    hit, how = (None,) + own[0], 'the named place the object belongs to'
                else:
                    r = by_geom(C.obj_footprint_px(o))
                    if r is not None:
                        hit, how = r, 'the named place whose footprint contains or touches the object'
        elif f.get('uv') is not None:
            r = by_geom(Point(*f['uv']))
            if r is not None:
                hit, how = r, 'the named place whose footprint contains or touches the point'
        if hit is None:
            out.append({'fact': f['fact'], 'sentence': None, 'reason': 'no named place contains or touches it: left '
                        'out of the legend (D.2)'})
            continue
        out.append({'fact': f['fact'], 'place': hit[1], 'name': hit[2], 'how': how,
                    'sentence': WD.access_sentence(hit[2], text, f.get('barrier'))})
    return out


DECISIONS = [
    {'what': 'L3 and L4 strokes clear the places they do not join',
     'choice': 'after the layout fraction is applied, a place within chord_clear_factor x I19_px (reader) of a '
               'stroke (a line between two of its places and bends) it is not on is moved perpendicular to the '
               "stroke to that clearance, on the side of the line's true path it lies on (an exit place only along "
               'its frame side; the hub place never); every move is recorded in the georef layout',
     'why': 'D.4 and D.5 draw each line as strokes between its places and its real turns (4.3 BENDS); C.3 says to '
            'solve the layout and the warp together when the simplified lines fold W; a stroke through a place it '
            'bypasses in truth breaks I5/I19 and folds W at every fraction'},
    {'what': 'a hub drawn as a point at L4',
     'choice': 'its branch set is a contracted place like any other: its point is the hub centre, and a chain that '
               'leaves it from a member elsewhere gets no W controls within contracted_skip_u of that member',
     'why': 'C.2 contracts the hub to ONE place at L4; two world points mapped to one page point make W singular'},
    {'what': 'a hub that is not first in the prominence order',
     'choice': 'its word takes the size of its place in the order (L2 banner capped by the names before it; L3/L4 the '
               "ladder over the order with the hub in it), its ink the landmarks' weight, and at L3 a single circle "
               '(or a single outline); the first landmark keeps the common weight',
     'why': 'B.7 "a hub that is not first is drawn with the word size and ink of its place in the order"; I9 asks for '
            'non-increasing weights, which equal weights meet'},
    {'what': 'checks that do not apply',
     'choice': 'a check of 5.2 that does not apply at a level (I1, I2, I5 at L0; I12 outside L1; I18, I19 outside '
               'L3/L4 or with a point hub; I20 at L0/L1) holds and is written n/a',
     'why': '5.2 names the levels each check measures; n/a keeps the records honest about what was measured'},
    {'what': 'a ring or island hub at L3 and L4 (4.2 hub row, D.4, D.5, I10, I18)',
     'choice': 'ONE place at both levels, its B.6 branch set (the ways among its members are its own: kept, drawn as '
               'its circle, never as lines); its circle centred on its place at the warped island radius (R x the '
               "level's similarity scale x ring_enlarge), double at L3 (inner radius 34 px less, at least 0.6 of it) "
               'when the hub is first in the order; every line of the place starts on the circle; I10 compares pi R2 '
               'with the circle',
     'why': '4.2: at L3 the hub is a double circle where its arms meet and the hub tree starts at its arm terminals: '
            'with a tree there are no ways around the island to draw, and the arms meet only at the hub (I13 asks '
            'for one connected drawing); D.5 sizes the circle by the warped island radius'},
    {'what': 'I2 at a contracted place (L3, L4)',
     'choice': 'the cyclic order of the lines around a branch set (the hub, drawn as a circle or a glyph; a plaza; a '
               'junction cluster) is measured from its centre to where each line leaves it (page: I2_first_px beyond '
               "the hub's glyph) and to where each chain leaves the disc of its members (world)",
     'why': 'C.2 the hub is ONE place; the start directions of chains at different members do not give the order '
            'around it, nor do the bearings of members that lie together on one side of a large square'},
    {'what': 'I13 ties (every level)',
     'choice': 'the drawn edge nearest to a glyph counts as an edge at its front when an edge at the front lies '
               "within stand_radius_u of the nearest one (on the page: stand_radius_u at the level's similarity "
               'scale); C.4 placement uses the same test',
     'why': 'a front is chosen from the band within stand_radius_u of the footprint (B.1, B.2): every way in that '
            'band is beside the thing, and at L1, where every thing is at its true place, a way that runs along a '
            'long footprint makes the strict nearest-edge test fail on a correct map; the same tie holds on the '
            'warped levels'},
    {'what': 'areas as background (I15)',
     'choice': "an area drawn as a region (L0-L2) is never a competitor of another thing's label nor an obstacle to "
               'it; its own name lies on it',
     'why': 'areas are named across themselves (4.2, D.1-D.3); a label on a lawn names the thing beside it, not the '
            'lawn'},
    {'what': 'the hub island',
     'choice': 'a ground area lying mostly on the roundabout island (or on the square) that is the hub is part of the '
               'hub, not a separate area or candidate',
     'why': 'B.2 "the square that is the hub is not also a candidate", by analogy'},
    {'what': 'label class (I9)',
     'choice': 'a label whose text is several classes at once (a name that cannot be shortened) takes the richest '
               'class that is no richer than the one before it in the prominence order',
     'why': '2.2 detail non-increasing; label_class in the spec'},
    {'what': 'yards (B.2, G.1)',
     'choice': 'the open-ground component of a closed point, its barriers closed by the smallest radius of '
               'yard_seal_radii_m that leaves it yard_clear_m from every road and sidewalk',
     'why': 'walls between houses are often missing from the class raster; an unsealed yard swallows the plazas'},
    {'what': 'co-located objects (B.2)',
     'choice': 'candidate objects of one kind whose footprints overlap by at least colocated_overlap of the smaller '
               'are one structure: footprint the union, height and shape from the member with the highest top',
     'why': 'one placed thing exported as several prims (a stacked sculpture, a building and its platform) is one '
            'thing for a visitor'},
    {'what': 'crossings without paint (B.1)',
     'choice': 'at each R* junction approach, the first point along the R* edge (crossing_infer_step_u steps, up '
               'to crossing_gap_max_m) whose perpendicular leaves the carriageway on both sides into walkable surface '
               'within crossing_reach_walk_u, at most crossing_max_u long; crossings within crossing_dedupe_u of each '
               'other are one',
     'why': 'B.1 "the point nearest the junction"'},
    {'what': 'plaza reconstruction',
     'choice': 'the wide core (distance to the edge > plaza_width_u / 2) grown back geodesically inside the walkable '
               'surface by plaza_width_u, then closed by 1 m',
     'why': 'B.1 "the wide part grown back by its width"; a plain opening left pockets at building notches as ways'},
    {'what': 'strip pockets',
     'choice': 'way-strip components under min_component_m2 that touch a plaza belong to it',
     'why': 'slivers along walls are not ways'},
    {'what': 'skeleton junctions',
     'choice': 'crossing number >= 3 marks a junction; its 8-neighbours join it',
     'why': 'diagonal staircases of the thinning have 3-4 neighbours without being junctions'},
    {'what': 'plaza frame portals',
     'choice': 'one portal per contiguous run of a plaza along a frame side, at the run middle',
     'why': 'B.1 lists the frame as a portal; a run along the frame is one place where the plaza leaves it'},
    {'what': 'plaza walks',
     'choice': 'shortest walks on a 16-neighbour grid of geodesic_cell_u cells, string-pulled inside the plaza '
               '(pull_tolerance_m), pruned by the portal_prune rule, then noded where they meet',
     'why': 'B.1 direct walks'},
    {'what': 'fronts',
     'choice': 'the network point with the shortest walk over walkable ground from the band (walkable ground within '
               'stand_radius_u of the footprint); ties within 0.5 m go to the point nearest the footprint centroid',
     'why': 'B.1/B.2; the tie-break makes the front the middle of the side that faces the network'},
    {'what': 'look-alike sets',
     'choice': 'connected components of the pairwise look-alike relation within a kind; a set whose members are all '
               'within group_radius_u (complete linkage on centres) is one group landmark, a wider set is context',
     'why': 'B.2; the relation is not transitive, the connected set is what a visitor cannot tell apart'},
    {'what': 'most obvious member of a group',
     'choice': 'largest log(area) + log(1 + height)',
     'why': 'the size and height terms of s with equal weights (distinctness and public use are shared)'},
    {'what': 'hub island inside a car park',
     'choice': 'an island with a car park (B.2) within hub_car_park_gap_m of its outline fails the test '
               'NOT_IN_CAR_PARK',
     'why': 'B.6 says an island inside a car park is never the hub; a rounded lawn island of a car park can pass '
            'SIZE, ROUND, ENCLOSED and ARMS'},
    {'what': 'hub branch set (B.6, 4.2)',
     'choice': 'exit nodes never join the branch set, and a crossing that ends at an exit is not contracted',
     'why': 'every road keeps its own arrow at the frame (3.1)'},
    {'what': 'naming attribute words',
     'choice': 'colour -> "<family>-roofed" (buildings), shape -> "long"/"compact", size -> "large"/"small"',
     'why': 'B.3 order colour family, shape, size; "compact" is the shape class of B.2'},
    {'what': 'car park L3/L4 labels with two car parks',
     'choice': '"<attribute> P"',
     'why': 'B.4 "P" for a car park, "P" stands alone only with one car park; the L4 shortening "P" would repeat, so '
            'both keep the L3 form'},
    {'what': 'way exit to road assignment',
     'choice': 'along the frame perimeter (corners included): adjoining when the walkable and road runs are within '
               'exit_adjoin_u, else the road within sidewalk_band_u with no other way exit between',
     'why': 'B.5; a sidewalk can leave across a corner from its road'},
    {'what': 'label class along the prominence order',
     'choice': 'the class of a label is the richest B.4 step whose string equals it (full name, short name, head '
               'noun); when a later entry of the prominence order is richer at a level, the earlier entry keeps the '
               'longer form of its own chain (label_class_raised)',
     'why': '2.2 and I9 (FIXED): detail is non-increasing along the order; the uniqueness rule of B.4 can keep a '
            'later label long'},
    {'what': 'named areas',
     'choice': 'ground-area candidates (lawns, squares, yards, water) that are not landmarks are drawn as named areas '
               'at L0-L3 (4.2 areas row); not in the prominence order',
     'why': '4.2 content table, areas row'},
    {'what': 'access facts (D.2)',
     'choice': 'the first keyword found in the text (earliest position) chooses the group',
     'why': 'D.2 "the first keyword group found in the fact\'s text"'},
    {'what': 'frame ends of R* (B.5)',
     'choice': 'right after R* is built, every run of road surface along the frame at least road_exit_min_u wide that '
               'holds no end of R* gets one at its middle, joined straight to the nearest point of R* when at least '
               'road_end_on_road_min of that segment lies on road surface (else the run is recorded and left); the '
               'roads, the hub test and the exits then use it',
     'why': 'B.5 makes a road of every R* end at the frame with road surface >= road_exit_min_u, and 3.1 keeps an '
            'arrow for every road that leaves the frame; the skeleton of a short, wide arm loses its frame end when '
            'the corner spurs are pruned, so that its sidewalks pass for footpaths and the road is never drawn'},
    {'what': 'budgets of 4.2 (L3 names, L4 words)',
     'choice': 'one rule at both levels: count = the hub word (at L4 also the scale cue\'s words) + the exit words + '
               'the landmark words; at L4 a "P" box beside a word counts its "P", and a road counts the longest name '
               'among its way exits; the top K and the destinations are kept, then the longest prefix of the order '
               'that fits; exit words are dropped first; the budget is exceeded, with the excess recorded, only for a '
               'top-K landmark or a destination; at L3 the names of areas (no entry of the prominence order) fill what '
               'is left',
     'why': '4.2 budgets; an area never displaces a landmark of the order'},
    {'what': 'the L4 minor on L3\'s kept network (4.2, B.6)',
     'choice': 'the hub place is the largest piece of the B.6 branch set that lies on L3\'s kept network, joined by '
               'kept ways (most ring nodes, then most members, then the lowest node id); its other members stay '
               'separate places (or drop with L3); every place is keyed by its representative (B.6: the member '
               'nearest the centroid, ties by node id), a place that holds an exit by the exit (where its arrow is); '
               'a connection is recorded as the whole G* path it stands for, the ways inside a contracted place it '
               'passes (a crossing) put back; an access stub contracted into a node takes the stub\'s ways into that '
               'node\'s branch set',
     'why': '4.2 "L4 keeps nothing L3 dropped"; I1 asks every connection to be a G* path between its two branch sets '
            'whose interior avoids every branch set, and every branch set connected'},
    {'what': 'approval.json name keys (1.3)',
     'choice': 'hub, area, the id of an env_objects object of a landmark, a landmark id of the spec or the id of an '
               'area that is not a landmark (these replace an object-id name), and xy:<x>,<y> in navigation metres '
               'naming the nearest landmark, named area or exit (footprint or node distance; ties: landmark, area, '
               'exit, then id); any other key is recorded in the spec (approval.not_applied) with a warning',
     'why': '1.3 lists exactly these keys so that an approval can be written before any run'},
    {'what': 'exit words (4.2 exits row, B.4, B.5)',
     'choice': 'an exit\'s short name is its name\'s first two words; its word is placed after the names, beside its '
               'arrow (L1: its mark) on the body by the attachment rule, no larger than the last name placed (L0 '
               'cap_lo, L1 50 px, L2 the pill size, L3/L4 the last rung of the ladder), at L3 in the second ink; exits '
               'on one side with the same word within exit_share_master_px of each other share one word beside their '
               'arrows; the budgets keep exit words in the order roads by width, then footpaths, each along the frame, '
               'and drop the rest first; an L4 arrow carries its road\'s name (its kept way exit\'s, else another way '
               'exit\'s, else its own end\'s); a road without a way exit is named by a sign within sign_radius_u of '
               'its frame end; a short form equal to the hub\'s, a landmark\'s or another exit name\'s label of its '
               'level keeps the longer form of its own chain (the landmarks\' labels stay), and the L4 budget counts '
               'that form; a word with no free place is tried smaller along exit_word_shrink (at L0 also on two '
               'lines), never under the I15 floor, else left out and recorded; every other arrow, named or not, is a '
               'competitor of an exit word (I15)',
     'why': '4.2 exits row ("to <name>", the mark named, the edge label, "to <short name>" in the second ink, one '
            'word per kept arrow); B.4 shortenings and uniqueness; B.5 shared words; 4.2 "exit words are dropped '
            'first"; I15'},
    {'what': 'label shortening by kind (B.4)',
     'choice': 'every label follows B.4 by its kind, whatever the source of its name; a proper name (a display name '
               'or sign text, or an approved name without trailing kind words, "building" dropped) is the attribute: '
               'a car park is "P" when the area has one car park, else "<first two words of the proper name> P" at '
               'L3 and "P" at L4 (raised by the uniqueness rule); an area is its kind\'s word; a building is its '
               'proper name, at most three words at L3 and two at L4; any other thing is "<first two words of the '
               'proper name> <head noun>" at L3 and those two words at L4; 1.6.3: a cut of a name (an exit\'s short '
               'name alike) never ends on a word of label_stop_words (prepositions and articles): the whole phrase is '
               'dropped',
     'why': 'B.4: L3 at most three words, the head noun plus the one attribute that distinguishes it, "P" for a car '
            'park, one word for an area, "building" dropped when a proper name exists; L4 one or two words, the '
            'proper name or the head noun only; a shortening never ends on a preposition or an article, the chain '
            'drops the whole phrase instead'},
    {'what': 'walled-off ground areas (B.1, B.2)',
     'choice': 'a ground area walked onto (no scene object, at least walked_onto_share of its footprint on walk '
               'ground: a lawn or a square) whose own walk-ground component holds no node or way of G* has its front '
               'in a fragment (the 3 m band met G* only across a barrier): not eligible; it stays a named area (4.2)',
     'why': 'B.2: a candidate whose front lies in a fragment is not eligible; 3.1: no map joins a place to a way that '
            'does not reach it'},
    {'what': 'half crossings (G.3, 3.1)',
     'choice': 'a crossing way that ends in a dead end off the walk ground (in the carriageway, or on a refuge that is '
               'no walkable surface) is a zebra cut short where the frame clips its stripes: removed with that node; '
               'a node it leaves between two ways of one kind is merged (B.1 degree-2 rule)',
     'why': '3.1: drawn, it would show a dead end the world lacks; 4.4: keep less and keep it true'},
    {'what': 'one arrow per road at L4 (4.2, B.5, I5)',
     'choice': 'a road\'s way exits other than its L4 arrow are no places of the L4 minor (not even as ring nodes '
               'beside the hub): they are contracted into the chain they join, so that no line ends at the frame '
               'without its road\'s arrow; a hub line that would leave the circle beside its far end (along the rim) '
               'starts turned toward the far end\'s bearing, as far as needed never to enter the island',
     'why': '4.2: the second sidewalk of each road and its exit are contracted at L4, one line per road; I5'},
    {'what': 'scale bar fallback (D.7)',
     'choice': 'when no body corner is free, L2\'s ruler goes under the frame below the legend panel (the panel ends '
               'higher to leave it room above the note, with more columns when its rows need them); the L3/L4 bar '
               'goes under the frame when the page has room there, else above the frame',
     'why': 'D.7: when no corner is free the bar goes under the frame and never overlaps ink; the legend panel under '
            'L2\'s body is ink; the scale cue the georef records is always visible'},
    {'what': 'grass rule from the data (G.1)',
     'choice': 'the lawn hue band is read from the image: the open-ground pixels saturated above grass_sat_min (40) '
               'with a smoothed hue in grass_band_range (5-60 of 180); their hue histogram split in two (Otsu); two '
               'modes when the smoothed valley is at most grass_valley_frac of the lower peak, and the band is the '
               'side of the valley that holds the median green (the median hue of the pixels inside the G.1 band '
               '18-50); one mode: the whole range; no saturated open ground or no green: the G.1 numbers. The band '
               'used, its modes and its source are recorded (world record grass_rule)',
     'why': 'G.1: grass in shade or dry grass falls outside the fixed thresholds; two areas needed adapters (hue 12, '
            'saturation 40) for dry grass under trees'},
    {'what': 'a building box larger than its footprint (B.2, C.4)',
     'choice': 'when a building\'s object box covers more than box_raster_ratio_max (1.5) times the building raster '
               'inside it, its footprint is the largest 8-connected building piece in the box (simplified like an '
               'area); recorded in the spec (building_footprints_from_raster) and the log',
     'why': 'an axis-aligned box of a rotated building (an export without its yaw) claims ground the building does '
            'not cover; the raster is what the capture shows'},
    {'what': 'labels of point things and required names at L0-L2 (I15, I6, I16)',
     'choice': 'a point thing\'s label (a dot, a car park\'s lot) is placed within I15_word_heights of the dot, '
               'shrinking by label_floor_step down to the 16 px floor and then on two lines; a destination, a top-K '
               'landmark or the hub that still finds no place makes room: the labels already placed that block it '
               'are moved to their next free place (each move recorded in labels_nudged) and are never dropped; an '
               'area drawn as a region and a square hub drawn as its true outline are background (no obstacle, no '
               'competitor); I15 measures a dot\'s label against its dot (attach_to)',
     'why': 'I15 "within 3 word heights of its own thing", "every word at least 16 px"; 3.3 destinations and the top '
            'K are named at every level; D.3 "make room by moving the thing\'s glyph or the nearby labels"'},
    {'what': 'square hub at L3 and L4 (D.4, D.5, C.2, I5, I18)',
     'choice': 'at both levels the hub is ONE place (its plaza, contracted) drawn as one small glyph: the convex hull '
               'of its warped outline (at most 8 corners) centred on its place, its radius the larger of the base '
               'word height and the I10 lower bound (the footprints it must exceed), capped by the I10 upper bound, by '
               'the roundabout circle (R x ring_enlarge) and by the clearance to the nearest line not at the hub less '
               'I19_px, never under hub_glyph_min_widths line widths; every line starts on the glyph; a landmark '
               'inside the outline stands beside the glyph at its true bearing from the hub (I3, I6); the glyph size '
               'is recorded per level (hub_drawing)',
     'why': '4.2: a plaza is one place, its walks never drawn; D.4 a square hub as a small glyph no larger than a '
            "roundabout's double circle would be; C.2 the hub is one place whose arms start on it"},
    {'what': 'lines that leave the hub glyph from one point (I20)',
     'choice': 'lines of one member whose starts on the glyph coincide share that start; I20 routes over one port '
               'per member and start (drawn: between the starts on the glyph; true: the walk inside the branch set); '
               'I2 orders the lines around the glyph by the contracted-place rule',
     'why': 'a route through the hub crosses it between the places where its lines leave it'},
    {'what': 'lines at a hub glyph and its arms in the layout (L3, L4; C.2, C.3)',
     'choice': "a line starts on the glyph (a square's outline, a ring or island hub's circle) at its member's "
               'bearing turned toward its next vertex by at most 80 deg, and further as needed to stay off the island '
               "under the glyph's stroke (I5); its chain's first W control stands where the member lies on its first "
               'stroke at its true offset from the hub centre (at most hub_member_max_frac of the stroke); the '
               "chain's ways inside the hub's zone (a square within square_entry_u, a ring or island hub's ring band) "
               "are the hub's own walk and get no W controls; the line's length in the layout runs from the hub "
               'centre, its member\'s offset included; at L4 each arm of a square hub is pinned at its true bearing '
               "blended toward a multiple of 45 deg with the exits' weight, and the fold barrier holds the hub "
               'star\'s triangles',
     'why': 'C.2 asks for per-arm bearing pins and the fold barrier on the hub\'s star; squeezing the hub\'s place '
            'into the glyph folds W where the members lie far apart; a walk around the island (an exit inside the '
            'ring band) is drawn as the hub itself'},
    {'what': 'the layout search\'s choice (C.2, 4.3)',
     'choice': 'the first fraction (1, 0.75, ... 0) whose attempt passes every search check is taken; else the '
               'fewest failures among the attempts that pass I17 and W, else I17, else all (ties: the larger '
               'fraction); the lines keep their real turns at every fraction (no corner fallback); the rule used is '
               'recorded (search_rule)',
     'why': '4.3 BENDS: "when the limits cannot be met the search takes a less distorted fraction, never more '
            'corners"'},
    {'what': 'labels nested from level to level (I8)',
     'choice': 'at L3 and L4 a landmark word or an area word is written only when the previous level labels the '
               'same target (1.6.3: a name that L2 leaves to its legend, D.3, counts as its L2 label); otherwise it '
               'is left out with that reason (labels_left_out_why)',
     'why': 'I8: every label at k+1 is the shortening of a label at k (a name that L2 leaves to the legend, D.3, '
            'counts as its L2 label)'},
    {'what': 'the hub glyph in the placement tests of L3/L4 (I3, I11, I13)',
     'choice': 'a landmark whose front is the hub place takes its side from the glyph (the side of the glyph\'s '
               'line toward it); the glyph counts as a drawn thing at that front (the nearest drawn thing may be the '
               'glyph); a glyph is placed only where I11\'s orientation relations to the things already placed '
               'hold',
     'why': 'C.2: the hub is one place; I3, I11 and I13 measure the drawn record as a reader sees it'},
    {'what': 'the hub tree (4.2 L3, B.6)',
     'choice': "its roots are the hub as ONE place: a square hub's plaza, a ring or island hub's B.6 branch set (a "
               'ring node across an uncrossed carriageway is beside the circle, not the hub; with no branch set, its '
               "arm terminals), a point hub's node; each terminal's walk leaves from the nearest root (ties by node "
               'id); the terminals are the fronts of the top K and of the destinations and one exit per road and per '
               'footpath; a walk avoids the lawn walks where one without them exists; a terminal G* cannot reach is '
               'recorded (terminals_unreachable); under the switches spanner, shortest_walks and all the earlier '
               'networks are kept, with the hub and the plazas contracted the same way',
     'why': '4.2 L3 HUB TREE; a destination, like a top-K landmark, is never dropped (3.3, the budgets of 4.2)'},
    {'what': 'the exit kept per road (B.5, 4.2)',
     'choice': "per road the way exit with the shortest walk in G* to the hub tree's roots (ties by node id), each "
               'footpath its own way exit; L3 draws these exits (every line that reaches the frame ends in an arrow, a '
               'road without a way exit keeps its arrow at its own end) and L4 keeps the same',
     'why': "B.5 measures the walk on L3's kept network, which the hub tree builds from these very exits; G* gives "
            'the same choice wherever the tree holds that walk'},
    {'what': 'street ways and lawn walks (4.2 L3)',
     'choice': 'a street way is a walkway with at least half of its length within sidewalk_band_u of road surface; '
               'a lawn walk is a way other than an access stub with at least half of its length on lawn that is not '
               'walkable surface',
     'why': "4.2 names street ways and lawns; B.5's band of a road's sidewalks; G.1's lawn class"},
    {'what': 'plazas (4.2 L3, D.4)',
     'choice': 'the hub square (its B.6 ring nodes) and every other square of B.2 that is not context, largest '
               'first: its members are the largest piece, joined by ways between them, of the G* nodes inside its '
               'outline or within square_entry_u of it, never an exit or a member of an earlier plaza; one place at '
               "the square's centre, drawn as the hub glyph or, for any other plaza, as its word at that meeting point "
               '(placed within I15_word_heights of the place, on the area)',
     'why': '4.2 "a plaza is one place: its walks across it are never drawn; the ways entering it meet at its node"'},
    {'what': 'street closures and one pavement per street (4.2 L3)',
     'choice': 'a closure is a street way off the tree that joins two kept nodes directly (not inside one place); '
               'with every crossing contracted, two chains of street ways that join the same two places (junctions, '
               "the tree's terminals and roots) with walked lengths within parallel_chain_ratio are the two pavements "
               'of a street: the one more hub-to-terminal walks use stays (ties: the shorter, then the lower way id), '
               'the other is removed (after the closures are added, so that the second pavement of a street is never '
               'kept as a closure); a pavement that holds a kept front or exit is split there into other chains and '
               'is never removed, so that its landmark keeps its front',
     'why': '4.2: a street loop a visitor sees stays closed; one pavement per street; every landmark on its true '
            'side (I3)'},
    {'what': 'further landmarks at L3 (4.2)',
     'choice': 'in the prominence order, a further landmark within the L3 budget whose front is on the network (or '
               'in a place) joins it; else its shortest walk in G* to the nearest kept node joins when no node inside '
               'that walk is a junction of G* (one line); else it is left out, and so is every later one of its kind '
               "(I9: a kind's kept set is a prefix)",
     'why': '4.2 "joins this network at its front when the front lies on it, else by its shortest walk to it when '
            'that walk is one line"'},
    {'what': 'line budgets (4.2 LINES, I8)',
     'choice': "lines are counted on the level's minor after bridging; over the budget, while some lines serve only "
               'the further landmarks (without all of them the network has fewer lines), the last further landmark '
               'in the order is dropped with its walk; then the shortest street closure (L4: the shortest line that '
               'holds one), until the budget holds; else the excess is recorded with its reason; the counts are '
               'written under I8 (lines) and in the georef (lines)',
     'why': '4.2: the lines that serve only the landmarks beyond the top K go first, then the closures of street '
            'loops'},
    {'what': 'two lines between the same two places (4.2, C.2)',
     'choice': 'at L4 the one more hub-to-terminal walks use when their walked lengths are within '
               'parallel_chain_ratio, else the shorter; at L3 both stay (a street loop) unless neither has a real '
               'turn (they would be drawn as one line), then the more used',
     'why': '4.2 NO ALTERNATIVE ROUTE at L4; C.2 "parallel edges after bridging keep the shorter"'},
    {'what': 'L3 drawn as a minor (4.2, I1, I13, I19)',
     'choice': 'L3 draws the minor of its kept network on its terminals: the hub and every plaza one place, access '
               'stubs under spur_min_u contracted into the place they hang from, degree-2 places bridged; at L3 and '
               'L4 a line shorter than stand_radius_u from a landmark front to another place is contracted the same '
               'way (the front is at that place); I1 checks L3 by the minor check and I13 a front by its place',
     'why': "5.2's subgraph test of I1 cannot hold where 4.2 makes a plaza one place and removes access stubs; "
            "I13's tie distance is stand_radius_u; I19 and 5.1 ask for no near-miss junctions"},
    {'what': 'real turns (4.3 BENDS, C.2)',
     'choice': "a line's chain is simplified by Douglas-Peucker at bend_dp_m; then, while a kept vertex turns by less "
               "than bend_min_deg, joins a stretch shorter than bend_stretch_min_u, or more than the level's "
               'bends_max are kept, the smallest such turn is removed; the turns inside the zone of a place drawn as '
               "a glyph or at its centre (the hub's ring band or square zone, a plaza's zone) are not counted, since "
               'the line starts on the glyph',
     'why': '3.8: "a bend that is not a real turn" is removed; a kink of a few metres at a junction or at the frame '
            'is not what a short look retains'},
    {'what': 'drawn lines and their W (4.3, C.2, C.3, D.4, D.5)',
     'choice': "each bend is an unknown of the layout, a stretch's target length its share of the walked length; L4 "
               'draws straight strokes between the places and the bends, L3 a centripetal Catmull-Rom curve through '
               'them; W controls stand at every vertex and every minor_control_spacing_u of the chain, mapped by arc '
               'length stretch by stretch onto the drawn line',
     'why': '4.3 "between bends a line is one stroke, straight at L4 and gently curved at L3"; the L4 controls of C.3 '
            'at both levels'},
    {'what': 'bends on the drawn page (I17)',
     'choice': 'the drawn polyline (before the wobble) resampled every 5 reader px; at each point the direction '
               'change between the I17_turn_window_px before and after it; each run of points where it is at least '
               'I17_turn_deg is one turn; recorded per line (turns_per_line_deg) beside the planned turns '
               '(bends_world)',
     'why': '5.2 I17 "the turns of 15 degrees or more in each drawn polyline before the wobble"'},
    {'what': 'a second W of an attempt, and the inverse (C.3, W)',
     'choice': "when an attempt's TPS folds and the hub is drawn as a glyph, the TPS is fitted again with the hub's "
               "members that lie more than hub_member_free_deg off their lines' first strokes left free (no control, "
               'none on their chains within contracted_skip_m) and taken when fold-free (hub_members_free); else the '
               'piecewise-affine warp; a point of the Newton inverse still off by more than 0.001 px is solved again '
               'from the nearest control with damped steps',
     'why': 'C.3: solve the layout and W together when the TPS folds; a line that leaves the hub across its member '
            "would pin the member on a stroke that does not pass it; the scorer's piecewise form is built from the "
            'inverse'},
    {'what': 'a "P" box that is its car park\'s label (I15)',
     'choice': 'it is placed clear of the junction discs, as every label',
     'why': 'I15: no label over a junction'},
    # ---- 1.4.0: the area's unit (1.5), the new roles of G.1, exits through openings (B.5), the empty layout ----
    {'what': "the way width w and the unit u (1.5)",
     'choice': 'the evidence in the order of 1.5: (a) the pieces of the opening role as the capture paints them '
               '(8-connected, before the occluder fill; a piece under 4 px is a speck), when at least openings_min: w '
               '= the median of their widths along the barrier, the longer sides of their minimum-area rectangles '
               '(over the corners of their pixels); (b) the sidewalk role on the raw walkable surface, when its '
               'skeleton holds at least ways_min branches: the length-weighted median width; (c) the raw walkable '
               'surface (the sidewalk role, the paved open ground of the grass rule, the opening role and the bridges '
               'that join it at both ends, minus barriers and water, after the occluder fill and before every '
               'threshold in u): the all_quantile of the length-weighted width; (d) w = way_width_ref_m (fallback) '
               'when no way is left. For (b) and (c): strips narrower than walker_width_m removed by an opening with a '
               'disc of that diameter; Zhang-Suen skeleton on scale_cells_per_frame cells across the frame; width at '
               'a skeleton point = twice the ridge of the full-resolution distance transform (its largest value '
               'within one cell); every branch of the skeleton graph cut into segments weighted by their length, each '
               'with the mean width of its ends; the branches are the ways counted (openings: the pieces); u = '
               'unit_base_m x 4^k, k = floor(log4(w / way_width_ref_m) + 0.5); the adapter may tune openings_min, '
               'ways_min and all_quantile and never sets unit_m or way_width_m (FIXED, digested around every hook)',
     'why': '1.5 fixes the order of evidence and the measures but not their raster details: a coarse skeleton point '
            'lies off the medial line (hence the ridge); the openings are measured as painted, so that the occluder '
            'fill never widens a door; weighting by length makes a long way count more than a short one'},
    {'what': 'the role none (G.1: exterior, outside, void)',
     'choice': 'a pixel of role none is never walkable, never a barrier, never filled by the occluder rule, never a '
               'source of it (an occluder pixel takes the nearest role other than occluder and none within '
               'occluder_reach_m) and never filled as a hole of the walkable surface; it is drawn as nothing',
     'why': 'G.1 "not part of the area ... never walkable, no barrier, not an occluder; drawn as nothing"'},
    {'what': 'the paint of the L2 body (D.3)',
     'choice': 'chosen once per area from the role-filled raster (after the occluder fill): the park green when the '
               'open_ground and lawn roles together cover at least the area of the sidewalk role, else the walking '
               'paths\' light tan, mottled like the green with the same noise; the shares are of their sum; recorded '
               'in the L2 georef as body_paint {paint, colour, the two areas and shares}',
     'why': 'D.3 "park green where open ground and lawns make the larger part of the walkable surface ... the '
            'walking paths\' light tan where the sidewalk role does"; a tie keeps the green; the same noise keeps '
            'every later draw of the seeded generator unchanged'},
    {'what': 'objects of a class that no row of G.1 lists',
     'choice': 'their class word (the class name read like an asset name, G.2) is their kind when their asset words '
               'name no kind of G.2; an object whose class word is a never-candidate word of G.2 (a light, a '
               'cabinet) is never a candidate; the listed occluders (pole, ..., vehicle, car, truck, bus, train, '
               'motorcycle, bicycle, person, ..., unlabeled in either spelling) never make an object a candidate by '
               'their class, while asset words naming a kind of G.2 still do (as 1.3.0 did)',
     'why': 'G.1 splits the occluder row: the listed names are occluders whose objects are never candidates, every '
            'other name an occluder whose objects are candidates of the kind its class word names (B.2); G.2 keeps '
            'vehicles, street furniture and traffic equipment out; the asset-word kinds of B.2 are independent of the '
            'class'},
    {'what': 'nesting (B.2): a part of a larger candidate',
     'choice': 'a candidate object (after the never-candidate rules and the frame test) is part of another candidate '
               'object when at least nest_inside_share of its footprint lies inside the other\'s footprint, the '
               'other\'s box volume is larger, and its bottom lies at least nest_above_u above the other\'s bottom; '
               'its container is the smallest such candidate; a part is never a candidate of its own and is recorded '
               '(spec nested_objects, world.md); nesting runs before the co-location merge',
     'why': 'B.2 "an object whose footprint lies within a larger candidate\'s footprint (larger by box volume) and '
            'whose box lies above that candidate\'s bottom is PART of it"; the tolerances read "within" and "above" '
            'on boxes that are fitted to meshes (a footprint edge a few centimetres out, a chair under a table on the '
            'same floor)'},
    {'what': 'exits through an opening (B.5)',
     'choice': 'for every 8-connected piece of the opening role: the walk ground (openings excluded) within '
               'opening_exit_u of it is cut into its faces; a face continues when it reaches farther than '
               'opening_exit_u, else it ends; the piece is an exit when exactly one face continues and another ends, '
               'or when that face is its only one and something that is not walk ground borders it; the exit is a '
               'boundary_exit node at its outer edge (the centroid of its pixels that border what is not walk ground, '
               'in the farther half from the continuing face), joined to G* by the shortest walk from that face, a '
               'footpath with no road, side = the compass direction from the face to the outer edge; it is not '
               'pinned to the frame in the layout and its arrow stands at the opening; I4 (drawn at the frame) does '
               'not apply to it; its name is a sign within sign_radius_u or the display name of an object of role '
               'opening within touch_u',
     'why': 'B.5 "a footpath also leaves the area through an OPENING ... beyond which the walkable surface ends within '
            'opening_exit_u ... placed at its outer edge"; an interior door has two continuing faces and is no exit'},
    {'what': 'a G* without a junction, and an empty level graph',
     'choice': 'the point hub is then the node that the most shortest walks between the fronts and the exits pass or '
               'end at (ties: nearest to the centroid of G*), recorded as a warning; with no node at all there is no '
               'hub; a layout with nothing to solve returns no position and L3/L4 draw what exists (warning)',
     'why': 'B.6 makes the point hub a junction; a G* with no junction (one corridor, one room) still needs one place '
            'for L3 and L4 to start from, and an empty level must not stop the run (6.1 one pass)'},
    {'what': 'plazas stop at openings (B.1, 1.5.0)',
     'choice': 'the plaza core is grown back (and closed) inside the walkable surface without the opening role, and '
               'a small strip pocket holding an opening is not folded into a plaza; an opening is then a way strip '
               'between the plazas it joins; without opening pixels nothing changes',
     'why': 'B.1 records "the openings on its outline": a door lies ON the outlines of the rooms it joins; grown '
            'across it, two rooms would be one plaza with the door inside'},
    {'what': 'enclosed or open (B.1, 1.5.0)',
     'choice': 'an outline point (the plaza\'s outer contour, every pixel) is bounded when a pixel of the roles '
               'building, wall (walls, partitions, windows), fence or barrier lies within enclosed_bound_u (1 u) of '
               'it; barrier_share = the bounded share; entered = an opening piece (as painted, 4 px or more) within '
               'enclosed_bound_u of the plaza, or a G* portal of a way strip, and no portal of a crossing or of the '
               'frame (entered ONLY through openings or way strips: a carriageway or the frame edge on its outline '
               'makes it a square, a forecourt or a plaza that leaves the area); ENCLOSED when barrier_share >= '
               'enclosed_share and entered and the plaza holds at least min_component_u2 (a smaller piece is a crumb '
               'the closing leaves beside a door); entries = its G* portals (way strip, crossing, frame, front) with the '
               'opening each lies at; the outline simplified to plaza_outline_simplify_u (0.3 u)',
     'why': 'B.1 "barrier pixels bound at least enclosed_share of its outline"; the walkable edge stands up to the '
            'kerb width (1 u) from the barrier after the kerb opening of B.1'},
    {'what': 'an enclosed plaza on the sketches (4.2, D.4, D.5, 1.5.0)',
     'choice': 'every enclosed plaza of G* is one place of the L3 and L4 minors (its members the G* nodes inside its '
               'outline grown by enclosed_bound_u), never passed through by a chain, contracted as a stub or '
               'bridged; it is drawn at a level when a kept line of that level enters it (L3 as L4: the rooms passed '
               'through, 3.8); its outline is one line of the LINES budget; its place stands at its centre (a '
               'landmark front inside is part of the place)',
     'why': '3.8 "its outline with its openings, the way a person sketches the rooms passed through"; 4.2 L4 "an '
            'enclosed plaza that a kept line enters or crosses keeps its outline"; 4.2 LINES'},
    {'what': 'the outline drawn (D.4, D.5, C.2, C.3, 1.5.0)',
     'choice': 'at most plaza_corners_max corners: the 0.3 u outline, then the corner whose removal changes the area '
               'least removed one at a time (Visvalingam-Whyatt); each corner a layout unknown on a spoke from the '
               'place (target: its true length and bearing; the bearing pinned with weight pin, blended toward the '
               'snap; the place and consecutive corners in the fold barrier), and a W control at its laid-out place; '
               'the hub-centre control is left out inside a drawn outline; the outline drawn through its laid-out '
               'corners (straight sides at both levels); a gap per opening on it, centred where the opening lies on '
               'the true outline, as wide as the opening at the outline\'s drawn scale (drawn perimeter over true '
               'perimeter) and at least gap_min_px; each entering line starts on the outline where the member it '
               'leaves from lies on the true outline, in its opening\'s gap or in a gap of gap_min_px of its own; a '
               'member off the outline gets no W control; a kept landmark inside is placed inside the drawn outline '
               '(the nearest-line rule waived there)',
     'why': 'D.4 "its warped outline simplified to at most 8 corners, one stroke with a gap of the opening\'s drawn '
            'width ... the entering lines ending at the gaps"; the corners pinned like a glyph\'s entries so that W '
            'does not fold around a room'},
    {'what': 'legend words by class family (D.2, 1.5.0)',
     'choice': 'per role the most frequent class name in the frame (pixels as captured): floor/flooring -> "Floor" '
               '(the sidewalk swatch, "Walkway along the floor", and "Path across the floor (dotted)" when no open '
               'ground or lawn is drawn), wall/partition among the fence-like roles -> "Wall", the opening role -> a '
               '"Door" swatch, vegetation with no tree (no object reaching tree_min_height_u) -> "Plant"; the accepted '
               'maps\' words otherwise; the L1 subtitle names landmark kinds only (no role word); recorded in the L1 '
               'and L2 georefs (legend_words); the L2 legend names no role',
     'why': 'D.2 "the legend entries, the layer words and the L1 subtitle name each role by the family of the class '
            'words the capture used for it"'},
]


def decisions_170(world):
    """1.7.0: the rules that remove the blocking failures of the 1.6.3 maps (W, I13, I17), the second and third listed
    only where they apply (a landmark whose front was found again; an exit through an opening)."""
    out = [{'what': 'the fraction search when W folds (4.3, C.3, 1.7.0)',
            'choice': 'when the attempt the search takes folds W (every fraction folded), the fractions are tried once '
                      'more, in the same order, with the release of a folding TPS: the controls of the lines\' chains '
                      '(chain, hub member, mid-edge and dropped-node controls) within release_step_u x round of a fold '
                      'point are released and the TPS fitted again on the rest, at most fold_release_rounds rounds, '
                      'until it is fold-free (the places, outline corners, hub centre, frame corners and far anchors '
                      'are never released, so every place stays where the layout put it; else the piecewise-affine '
                      'warp as before); the choice is made over both passes; among attempts that pass every check the '
                      'first, else those that pass I17 and W, else I17, else W, else all, the fewest failures (ties: '
                      'the larger fraction, then the first pass); the georef records each attempt\'s pass and released '
                      'controls and the largest distance between a line drawn and W\'s image of its chain '
                      '(tps.released.stroke_deviation_px_max)',
            'why': 'W is FIXED (5.2: fold-free inside the body); C.3: when the TPS folds, solve the layout and the warp '
                   'together; the 1.6.3 maps folded at every fraction where a line\'s chain is mapped by arc length onto '
                   'a stroke drawn away from it (a contracted place left from a far member, a way straightened between '
                   'its bends) beside controls that are not moved: the controls disagree, not the layout; an attempt '
                   'that already passes keeps its exact controls (the first pass is unchanged)'}]
    if getattr(world, 'fronts_refound', None):
        out.append({'what': 'a landmark front lost in the final G* (B.1, B.2, I13, 1.7.0)',
                    'choice': 'a kept landmark whose front found no point on the rebuilt network, or a point on a '
                              'fragment that is not G*, gets its front found again on G* itself by the same rule (the '
                              'shortest walk over walkable ground from its band, Network.front_of) and inserted the same '
                              'way (on the edge, or at the stand point with an access edge); the spec lists them '
                              '(fronts_refound)',
                    'why': 'I13 "every kept landmark is drawn at its own front"; B.2 a landmark\'s front is on G*; the '
                           'front was lost late (the plaza walks redone, the final G* the largest component), not '
                           'because the landmark has no walk to G*'})
    if any(ex.get('through_opening') is not None for ex in getattr(world, 'exits', [])):
        out.append({'what': 'an exit through an opening in the schematic layouts (B.5, C.2, 1.7.0)',
                    'choice': 'an exit through an opening is laid out like any other place at L2-L4: it is neither '
                              'pinned to a frame side (as before) nor moved onto the frame side by the layout fraction '
                              'or the chord clearance (it was); its arrow stands at its opening (as before)',
                    'why': 'B.5 "an exit through an opening stands where its opening is, not at the frame"; moved onto '
                           'the frame it was displaced by its opening\'s distance from the frame (a door 4-8 m inside '
                           'the square frame of a home: 23-45 % of the body at fraction 0), which failed I17 and folded '
                           'W at every fraction'})
    # 1.7.1: the records of 1.7.0's fixes 4 and 5 (the CHANGELOG had them, the spec did not); every area
    out.append({'what': 'a landmark\'s place when no place keeps every placement check (C.4, D.3-D.5, I13, 1.7.0)',
                'choice': 'a landmark whose placement search finds no clear place that keeps its front (I13), its side '
                          '(I3) and its relations (I11) is drawn at its warped centre, as before, unless that place '
                          'breaks I13 (the drawn edge nearest to it is not at its front); then the nearest clear place '
                          'that keeps I13 alone is taken, by the same search around the warped centre with the same '
                          'shrink rounds (never for a landmark inside a room); the georef records it (caps placement, '
                          'front_fallbacks)',
                'why': 'I13 blocks and I3 and I11 do not: a landmark drawn away from its own front misleads about '
                       'where it is reached; the warped centre is kept whenever it holds I13, so a placement that held '
                       'I13 is unchanged'})
    out.append({'what': 'the start value of the inverse warp (C.3, W, 1.7.0)',
                'choice': 'the backward TPS, only the start value of the exact inverse (Newton on W), is fitted on the '
                          'control pairs with distinct page places (a pair whose page place another pair already has is '
                          'left out of it); identical to before where no two controls share a page place',
                'why': 'two controls laid out onto one page point (an exit at its opening) made the backward TPS '
                       'singular and stopped the run (LinAlgError); such a W is not one-to-one and fails the fold '
                       'check, but it is built and checked like any other; the inverse stays exact'})
    return out


def decisions_171(world):
    """1.7.1: the required names at L3 and L4 (in the search, and written with a leader when they find no place beside
    their thing), and the departure of W's image of the ways from their strokes (recorded); every area."""
    return [{'what': 'the required names in the fraction search of L3 and L4 (4.3, 5.2 I6 and I16, 1.7.1)',
             'choice': 'at L3 and L4 the layout checks of the search also include I6 (every destination drawn and '
                       'named) and I16 (the top K and the hub drawn and named): an attempt that leaves a required '
                       'name without a place fails them like any other layout check, so the search prefers a fraction '
                       'where the names fit; the georef records the checks of the search (search_checks)',
             'why': 'I6 blocks at L3 and L4 (the gate); the names are placed in every attempt; an attempt that names '
                    'them all is taken as before, so a level that held I6 and I16 is unchanged'},
            {'what': 'a required name with no free place beside its thing at L3 and L4 (D.4, D.5, I6, I15, 1.7.1)',
             'choice': 'a required name (the hub, a destination, a top-K landmark) that finds no free place within the '
                       'band beside its thing is written at the nearest free place of the body, clear of the strokes '
                       'by I19\'s distance, with a leader: a thin single stroke in the line ink from the word\'s near '
                       'edge to its thing\'s box (at least half a word height long), crossing no other word or box (but a box '
                       'its thing\'s box lies on), '
                       'never a line of the path graph; I15 measures the word from its leader; as at L2, the required '
                       'names after a name without a place are still tried; recorded as leader_words; when no leader '
                       'place exists either, the name is left out and recorded (labels_left_out_why)',
             'why': 'I6 blocks at L3 and L4: a destination must be named so that its request can be grounded; a room '
                    'drawn narrow (an exit at its door, 1.7.0) can leave a name no free place beside its box at any '
                    'fraction; a leader is the cartographer\'s attachment for a name set apart from its thing'},
            {'what': 'the departure of W\'s image of the ways from their strokes (C.3, 4.3, 1.7.1; information)',
             'choice': 'at L3 and L4 the georef records, per level, how far W\'s image of each drawn way departs from '
                       'its stroke (the strokes through its places and bends), outside the places at its ends (a '
                       'contracted place\'s skip, a hub\'s or a plaza\'s zone, where the way is the place and no '
                       'control is set): the largest and the median per line and over the level (way_departure_px, '
                       'master px); checks.md states it as an information line; a release of a folding TPS is never '
                       'refused by it (tps.released.stroke_deviation_px_max is the same measure)',
             'why': 'a release removes a fold, which makes a level unscorable, at the price of a departure that '
                    'degrades only the queries between a way\'s places; the scorer is told the price; the chain ends '
                    'inside contracted places are left out because there the way is the place by definition'}]


def decisions_172(world):
    """1.7.2: an elongated wide part is a way strip (B.1 strip_aspect); listed where the area has a wide part."""
    if not getattr(world.surf, 'wide_parts', None):
        return []
    return [{'what': 'an elongated wide part is a way strip (B.1 strip_aspect, 1.7.2)',
             'choice': 'every wide part (an 8-connected component of the plaza mask: the walkable surface wider than '
                       'plaza_width_u, grown back by that width, never across an opening, closed by 1 u, with the strip '
                       'pockets folded into it; a piece without a pixel of the wide core is a pocket, not a wide part) '
                       'is measured on cells of strip_aspect_cell_u: its skeleton (Guo-Hall thinning, the end branches '
                       'no longer than the width at their root pruned: they run into its corners and the bumps of its '
                       'edge), the longest shortest path through it (its length end to end) and the median width '
                       'along that path (twice the median of its distance transform); a part whose skeleton length '
                       'exceeds strip_aspect x its median width is ELONGATED and joins the way strips (skeletonised, '
                       'kind walkway), but for its squares: where it is wider than square_min_width_u, grown back '
                       'inside it by that width, a piece that is not elongated itself stays a plaza; the spec records '
                       'every wide part and its square pieces (surface.wide_parts: area, centre, skeleton length, '
                       'median width, aspect, decision); in the strip skeleton of an elongated part a spur no longer '
                       'than the width at its root is pruned (a corner or a notch of the part, not a way), a crossing '
                       'joins its skeleton within its width (its centre line lies farther than front_join_max_u from '
                       'its kerb), and two pieces of the network that touch one elongated part are joined by the '
                       'shortest walk inside it (its medial axis can lie outside the frame where it runs along it); '
                       'spec wide_strips',
             'why': 'B.1 "a part whose skeleton is longer than strip_aspect = 4 x its median width (a corridor, a '
                    'promenade, a wide pavement) is a WAY STRIP whatever its width, since a person walks along it and '
                    'not across it"; a corridor system or a wide pavement grown into one plaza made a floor or a street '
                    'one place; the longest path measures a part end to end, so that the branches of its skeleton into '
                    'the corners of a room or a square do not make it long and a ring around an obstacle counts half '
                    'its loop; a square on a promenade is a square (B.2: a square holds a circle of '
                    'square_min_width_u; a widened pavement or a long paved strip does not)'}]


def decisions_160(world):
    """1.6.0: the engine rules of the indoor forms (D.2, D.3), listed only where they apply (an area without an
    enclosed plaza, a landmark whose role is not building or an opening records none of them)."""
    from .landmarks import flat_form
    out = []
    if getattr(world, 'floor_ways', None):
        out.append({'what': 'the floor of an enclosed plaza (D.2, D.3, 1.6.0)',
                    'choice': 'a G* edge whose length lies at least half inside one enclosed plaza (its pixels grown '
                              'by pull_tolerance_u) is drawn at L1 and L2 as the floor: no way line, no path; it stays '
                              'in the drawn graph (drawn_as floor) so that the checks see the rooms joined; the ways '
                              'through the doors keep their lines; open plazas, strips, L0, L3 and L4 unchanged; the '
                              'spec lists them per enclosed plaza (floor_ways), the L1 and L2 georefs as floor_ways',
                    'why': 'D.2 "in an ENCLOSED plaza ... no way line is drawn, the floor itself is the way"; D.3 '
                           '"No way line inside an enclosed plaza (its floor is the way; walls and door gaps bound '
                           'it)"'})
    if any(flat_form(world, en) for en in world.Lambda):
        out.append({'what': 'landmarks whose role is not building (D.2, D.3, 1.6.0)',
                    'choice': 'a landmark drawn as a block whose class role is not building: at L1 its true '
                              'footprints outlined and lightly filled with the plan-view glyph of its kind inside '
                              'each footprint\'s rectangle (glyphs.py; the pool words.GLYPH_POOL keyed by the '
                              'normalised kind word, whole or by its last words; a kind without a glyph keeps the '
                              'plain outline), its name as before; at L2 a flat box, its footprint through W '
                              'rectified to its minimum-area rectangle, placed, capped and fitted inside the body as a '
                              'model base is (C.4, D.3), filled in a light tint with the glyph, its name pill and '
                              'numbered marker as before; a glyph faces the landmark\'s front; point things keep '
                              'their icons and pictograms, buildings their models; drawn_items kind landmark with '
                              'form and glyph, the georefs landmark_forms',
                    'why': 'D.2 "a landmark that is not a building is its true footprint outlined with its name (a '
                           'floor plan)"; D.3 "a flat labelled box: its footprint through W, rectified, filled in a '
                           'light tint with its name or number, never a 2.5D model"'})
    if getattr(world, 'inferred', None) or getattr(world, 'painted', None):
        out.append({'what': 'crossings at every junction approach (B.1, 1.6.1)',
                    'choice': 'crossings are inferred at every R* junction approach with walkable ground on both sides '
                              'within crossing_gap_max_u, whatever topdown_meta.json says about road paint (road_paint '
                              'is recorded, informational); the zebras of G.3 and the entries of crossings.json are '
                              'added; a given crossing replaces an inferred one of the same approach when its segment '
                              'crosses that approach (the R* edge from the junction) and its middle lies within '
                              'crossing_gap_max_u of the inferred one\'s middle (the nearest such); the replaced ones '
                              'are listed in the spec as crossings.painted (with the crossing that replaced them); '
                              '1.6.2: an inferred crossing never crosses another crossing (a given one, or one '
                              'inferred before it in the order of the junctions and their approaches) nor an R* edge '
                              'but its own approach and a carriageway beside it (within crossing_road_parallel_deg): '
                              'the nearest point of the approach where it does neither is taken (crossings.inferred '
                              'moved_from records why it moved), and a near-duplicate (within crossing_dedupe_u) of '
                              'one already found is that crossing',
                    'why': 'B.1 "people cross where the ways meet the road, and hardly notice paint ... a zebra within '
                           'crossing_gap_max_u of an inferred crossing of the same approach replaces it (recorded as '
                           'painted)"'})
    if PZ.opening_pieces(world):
        out.append({'what': 'doors at L1 (D.2, 1.6.0; 1.6.3)',
                    'choice': 'each piece of the opening role (as painted, 4 px or more) at most door_swing_max_m '
                              '(metres) wide is drawn at L1 as a door swing: the leaf from the hinge (the jamb first in page x, '
                              'then y) perpendicular to the opening into the side holding more plaza pixels, and the '
                              'quarter arc to the other jamb, its radius the opening\'s width along the barrier; symbol '
                              'items and the L1 georef doors; a wider piece is a gap (the walls end at it, no swing; '
                              'georef door_gaps); the legend\'s Door entry shows the swing when one is drawn; L2-L4 '
                              'unchanged',
                    'why': 'D.2 "a door of the opening role as a swing arc when the opening is at most '
                           'door_swing_max_m = 2 m wide (a door is a physical size, like the walker: metres, not u), '
                           'else as a gap (a gateway), the forms of the Yas-style floor plans"'})
    return out
