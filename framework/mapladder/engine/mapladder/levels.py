"""Draw L0, L1, L2, L3, L4 in that order, each once (6.1): build the drawn record, compute every check of 5.2 on it,
write the level's maps and truth (6.2) before the next level."""
import time

import numpy as np

from . import layout as lay
from . import level2, sketch
from . import schem as S
from . import exitwords as EW
from . import words as WD
from .checks import run_checks
from .level0 import build_L0
from .level1 import build_L1
from .record import legend_names, prepare_truth, write_level
from .params import um


class _Lite:
    """The few Level fields the check-data helpers need at L1 (similarity)."""

    def __init__(self, world):
        self.world = world


def l1_check_data(world, rec):
    """I3, I10, I11 and I13 data at L1 (drawn at true places through the similarity)."""
    G, C = world.G, world.C
    sim = rec.warp
    Lw = _Lite(world)
    for e in rec.edges:
        d = G.edges[e['gstar_edges'][0]]
        e['true_pts'] = np.asarray(d['pts'], float)
        e['chain_nodes'] = [d['a'], d['b']]
        e['true_length_m'] = G.length(e['gstar_edges'][0], world.mpp)
    rec.extra['sides'], rec.extra['fronts'], rec.extra['centres'] = {}, {}, {}
    rec.extra['footprint_glyphs'] = {}
    for en in world.Lambda:
        k = en['id']
        g = rec.glyphs.get(k)
        if g is None:
            continue
        front = en.get('front_node_int')
        rep = C.items[en['rep']]
        dk = WD.draw_class(en['kind'], en.get('tall_thin'))
        cw = np.asarray(rep['centroid_px'] if en['group'] else en['centroid_px'], float)
        cp = sim(cw)[0]
        # at L1 every thing is drawn at its true place: ties between ways that run along a footprint are resolved
        # within the stand radius of B.2 (an edge at the front within stand_radius_u of the nearest one counts)
        tol = um(world.P, 'stand_radius_u') / world.mpp * sim.s
        ok, near = S.nearest_edge_ok(rec, g, {front}, tol=tol)
        rec.extra['fronts'][k] = {'ok': ok, 'nearest_edge': near, 'front': world.nid.get(front), 'tie_tol_px': tol}
        rec.extra['sides'][k] = S.side_info(Lw, rec, front, {front}, cp, cw,
                                            footprint=rep['footprint_px'] if dk == WD.DRAW_AREA else None,
                                            body=S.landmark_body(world, en))
        rec.extra['centres'][k] = {'world': cw.tolist(), 'page': cp.tolist()}
        if not en['group'] and dk in (WD.DRAW_BLOCK, WD.DRAW_LOT, WD.DRAW_AREA):
            rec.extra['footprint_glyphs'][k] = {'true_m2': float(en['area_m2']), 'page_px2': float(g.area)}
    if world.hub.get('island_outline_px') is not None and 'hub' in rec.glyphs:
        rec.extra['centres']['hub'] = {'world': np.asarray(world.hub['centre_px'], float).tolist(),
                                       'page': sim(world.hub['centre_px'])[0].tolist()}
        rec.extra['footprint_glyphs']['hub'] = {'true_m2': float(world.hub['R_m'] ** 2 * np.pi),
                                                'page_px2': float(rec.glyphs['hub'].area)}
        rec.extra['hub_island_page'] = rec.glyphs['hub']
    rec.extra['terminals'] = []
    rec.extra['ink_weight'] = {}
    rec.extra['junction_discs'] = S.junction_discs(rec, 14.0)
    # the 4.3 measures of the drawn L1 (a similarity: displacement 0, direction 0, length ratio 1 up to rounding)
    keys = sorted(n for n in rec.nodes if n in G.nodes)
    et = [(G.nodes[e['u']]['p'], G.nodes[e['v']]['p']) for e in rec.edges]
    ep = [(rec.nodes[e['u']], rec.nodes[e['v']]) for e in rec.edges]
    rec.extra['distortion'] = lay.distortion([G.nodes[n]['p'] for n in keys], [rec.nodes[n] for n in keys], et, ep,
                                             world.N, world.P['min_chord_frac'])


def _hub_drawing(world, rec):
    """How the level draws a square hub (recorded per level): its true outline at L0 and L1, its warped outline at L2,
    the choice of sketch.prepare_level at L3 and L4."""
    if world.hub['kind'] != WD.HUB_SQUARE:
        return None
    if rec.extra.get('hub_drawing') is not None:
        return rec.extra['hub_drawing']
    return {'mode': {'L0': 'true outline (named across it)', 'L1': 'true outline',
                     'L2': 'warped outline (paved)'}.get(rec.level, 'warped outline')}


def finish(world, rec, prev, P, paths, fonts, log, t0):
    lv = rec.level
    if not hasattr(world, 'exit_word_owners'):
        world.exit_word_owners = {}
    world.exit_word_owners[lv] = EW.owners_drawn(rec)
    # 1.8.0: the drawn records so far, for the checks across levels (I21: L0's names; I27, I28: L3's ways)
    if not hasattr(world, 'drawn_records'):
        world.drawn_records = {}
    world.drawn_records[lv] = rec
    prepare_truth(world, rec, P)
    rec.checks = run_checks(world, rec, lv, P, prev=prev)
    failed = [k for k, v in rec.checks.items() if not v['pass']]
    rec.extra['checks_failed'] = failed
    if P.get('ink_record', True):
        # 1.8.1 (clean round): the level's barriers and open areas as it drew them (inkrec), for the map text's binding
        from .inkrec import ink_record
        rec.extra['ink_record'] = ink_record(world, rec, lv, P)
    extra = {'attempts': rec.attempts, 'search_flagged': rec.extra.get('search_flagged', False),
             'search_failed': rec.extra.get('search_failed', []), 'search_rule': rec.extra.get('search_rule'),
             'caps': rec.extra.get('caps'),
             'sides': rec.extra.get('sides'), 'fronts': rec.extra.get('fronts'),
             'labels_left_out': rec.extra.get('labels_left_out', []), 'lines_drawn': rec.extra.get('lines_drawn'),
             'warp_kind': rec.extra.get('warp_kind', 'similarity'), 'legend': rec.extra.get('legend'),
             'label_sizes_nominal': rec.extra.get('label_sizes_nominal'),
             'context_overlaps': rec.extra.get('context_overlaps'), 'nudges': rec.extra.get('nudges'),
             'labels_over_kerb': rec.extra.get('labels_over_kerb'), 'paint': rec.extra.get('paint'),
             'arrows': rec.extra.get('arrows'), 'body_default_px': rec.extra.get('body_default_px'),
             'page_rotation_deg': rec.extra.get('page_rotation_deg', 0.0), 'flagged': bool(failed),
             'i10_scaled': rec.extra.get('i10_scaled'), 'labels_shrunk': rec.extra.get('labels_shrunk'),
             'labels_nudged': rec.extra.get('labels_nudged'), 'hub_drawing': _hub_drawing(world, rec)}
    if rec.extra.get('search_pass'):
        extra['search_pass'] = rec.extra['search_pass']      # 1.7.0: taken from the second pass (release, C.3)
    if rec.extra.get('search_checks'):
        extra['search_checks'] = rec.extra['search_checks']  # 1.7.1: the layout checks of the search (4.3; I6, I16)
    if rec.extra.get('release_pass'):
        extra['release_pass'] = rec.extra['release_pass']    # 1.7.1: why no release gave a fold-free W (C.3)
    if lv in ('L3', 'L4'):
        # 1.7.1: the departure of W's image of each way from its stroke outside the places at its ends, master px
        # (largest and median per line; information for the scorer, not a check)
        extra['way_departure_px'] = rec.extra.get('way_departure')
    if rec.extra.get('room_side_lines'):
        # 1.8.0 round 3 (D.4, I5): the ways of L3 drawn as W's image of their chain, their curve having crossed a room's
        # drawn outline between its gaps (sketch._room_side_lines)
        extra['room_side_lines'] = rec.extra['room_side_lines']
    if rec.extra.get('room_sides'):
        # 1.8.0 round 4 (D.4, D.5, I3): the landmarks inside a room drawn as one place whose place there lay on the other
        # side of the way at their front than in truth: moved inside the room to keep it, or not (sketch.attempt)
        extra['room_sides'] = rec.extra['room_sides']
    if rec.extra.get('room_bends'):
        # 1.8.0 round 4 (D.5, I3): the lines drawn leaving a room as their chain leaves its door (a bend at the chain's
        # first real turn), for the landmarks inside the room that kept their side nowhere in it with the straight line
        extra['room_bends'] = rec.extra['room_bends']
    if rec.extra.get('legend_areas'):
        # 1.8.0 round 5 (D.3, I21): the named areas L2 left to its legend (no free place for the ribbon on the area):
        # their numbers and where their markers stand (level2.area_to_legend)
        extra['legend_areas'] = rec.extra['legend_areas']
    if rec.extra.get('leader_words'):
        extra['leader_words'] = rec.extra['leader_words']    # 1.7.1 (D.4, D.5): required names written with a leader
    if rec.extra.get('labels_left_out_why'):
        extra['labels_left_out_why'] = rec.extra['labels_left_out_why']
    if rec.extra.get('body_paint') is not None:
        extra['body_paint'] = rec.extra['body_paint']          # D.3 (L2 only)
    if rec.extra.get('lines'):
        extra['lines'] = rec.extra['lines']
    if rec.extra.get('marks_apart'):
        # 1.8.1 (clean round, I33): the marks of things apart in the world that the attempt taken drew over each
        # other, and the rounds it was drawn again with them kept apart (schem.keep_marks_apart)
        extra['marks_apart'] = rec.extra['marks_apart']
    if rec.extra.get('marks_on_thing'):
        extra['marks_on_thing'] = rec.extra['marks_on_thing']     # 1.8.1 (I34): the attempt taken, every mark
    if rec.extra.get('ink_record'):
        # 1.8.1 (clean round, for the map text's binding): what the level inks that a walker cannot cross and the
        # rooms it draws, page px (master), from the drawing itself (record.ink_record)
        extra['ink_record'] = rec.extra['ink_record']
    for k_ in ('frame_fits', 'footprint_caps', 'room_places', 'floor_ways', 'landmark_forms', 'doors', 'door_gaps',
               'zebra_extents', 'context_cut_by_landmarks'):
        if rec.extra.get(k_):
            extra[k_] = rec.extra[k_]       # 1.5.1: D.3 models fitted inside the body / capped; D.4 rooms' landmarks;
            # 1.6.0: the floor ways of enclosed plazas (D.2, D.3), the forms of landmarks that are not buildings, doors;
            # 1.6.2: the openings drawn as gaps (D.2), the stripes' extents (D.3), the L2 rooms' common box scale,
            # the context buildings drawn at L1 without the landmark footprints they overlapped
    write_level(world, rec, paths, fonts, P, extra)
    log('%s written: %s; layout fraction %s; failed checks: %s' % (
        lv, rec.extra.get('warp_kind', 'similarity'), rec.extra.get('fraction'), ', '.join(failed) or 'none'))
    return rec


def run_levels(world, fonts, paths, P, stop_after, log):
    t0 = time.time()
    records = {}
    # L0_form (4.2): the labelled real view (D.1), or every layer of L1 over the real view
    rec0 = build_L1(world, fonts, P, None, log, lv='L0') if P['L0_form'] == 'l1_over_real' else \
        build_L0(world, fonts, P, log)
    if rec0.extra.get('draws_ways'):
        # 1.8.0: an L0 that draws L1's ways and places (l1_over_real) is checked like L1 (I1-I3, I5, I10-I13)
        l1_check_data(world, rec0)
    rec0.extra['fraction'] = None
    records['L0'] = finish(world, rec0, None, P, paths, fonts, log, t0)
    if stop_after == 'L0':
        return records
    rec1 = build_L1(world, fonts, P, rec0, log)
    l1_check_data(world, rec1)
    records['L1'] = finish(world, rec1, rec0, P, paths, fonts, log, t0)
    if stop_after == 'L1':
        return records
    prev = rec1
    for lv, attempt, render in (('L2', level2.attempt, level2.render), ('L3', sketch.attempt, sketch.render),
                                ('L4', sketch.attempt, sketch.render)):
        L = S.Level(world, lv, P, fonts, log)
        # I8: what the previous level names; 1.6.3: a name L2 leaves to its legend (D.3) counts as its L2 label
        L.prev_targets = {lab['target'] for lab in prev.labels} | set(legend_names(world, prev))
        if lv in ('L3', 'L4'):
            sketch.prepare_level(L)
        rec = S.search(L, attempt, log)
        rec.level_obj = L
        render(L, rec)
        records[lv] = finish(world, rec, prev, P, paths, fonts, log, t0)
        prev = rec
        if stop_after == lv:
            return records
    return records
