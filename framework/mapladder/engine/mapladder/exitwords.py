"""The exit words of 4.2 (the exits row), B.4 and B.5: which drawn arrows carry a word at a level, which arrows share
one word, and where the word goes. L0 "to <name>" beside the arrow at the frame (an unnamed exit is an arrow only), L1
the mark named, L2 the edge label with its arrow, L3 "to <short name>" beside the arrow in the second ink, L4 the short
name beside the arrow of a kept exit; the level modules draw the word in their own style."""
import numpy as np
from shapely.ops import unary_union

from .render import place_box


PREVIOUS = {'L1': 'L0', 'L2': 'L1', 'L3': 'L2', 'L4': 'L3'}


def owner(ex):
    """The road or footpath an arrow stands for: ('road', id) or ('foot', node)."""
    return ('road', ex['road']) if ex.get('road') else ('foot', ex.get('node'))


def owners_drawn(rec):
    """The roads and footpaths that carry an exit word on the drawn level (I8 nesting of the next level)."""
    by_key = {ex['key']: ex for ex in rec.exits}
    return {owner(by_key[k]) for lab in rec.labels for k in (lab.get('exits') or []) if k in by_key}


def word_groups(world, rec, lv, P, log=None):
    """The words of the arrows drawn at a level (rec.exits), one per group: two exits on the same frame side with the
    same word within exit_share_master_px of each other (chained along the side) share one word between their arrows
    (B.5). Labels never appear anew (I8): an arrow whose road or footpath carried no word at the level before (its word
    found no free place there) carries none here either. Each group: {'key' (the label's target: the arrows' keys
    joined by '+'), 'text', 'side', 'exits', 'target' (the arrows' union), 'world' (capture px of the exits' frame
    points)}."""
    ex_by_node = {ex['node']: ex for ex in world.exits}
    road_by_id = {r['id']: r for r in world.roads}
    before = getattr(world, 'exit_word_owners', {}).get(PREVIOUS.get(lv))
    items = []
    for d in rec.exits:
        node = d.get('node')
        thing = ex_by_node.get(node) if node is not None else road_by_id.get(d.get('road'))
        text = ((thing or {}).get('labels') or {}).get(lv)
        if not text:
            continue
        if before is not None and owner(d) not in before:
            if log is not None:
                log('%s: the exit word %r of %s is left out: it had no word at %s and labels never appear anew (I8)'
                    % (lv, text, d['key'], PREVIOUS[lv]))
            rec.extra.setdefault('labels_left_out', []).append(d['key'])
            continue
        wp = world.G.nodes[node]['p'] if node is not None else np.asarray(thing['frame_point_px'], float)
        items.append((d, text, np.asarray(wp, float)))

    def along(d):
        return float(d['tip'][0] if d['side'] in ('N', 'S') else d['tip'][1])
    groups = []
    for d, text, wp in sorted(items, key=lambda it: (it[0]['side'], it[1], along(it[0]), it[0]['key'])):
        g = groups[-1] if groups else None
        if g is not None and g['side'] == d['side'] and g['text'] == text and \
                float(np.hypot(*(np.asarray(d['tip'], float) - np.asarray(g['exits'][-1]['tip'], float)))) <= \
                P['exit_share_master_px']:
            g['exits'].append(d)
            g['world'].append(wp)
        else:
            groups.append({'side': d['side'], 'text': text, 'exits': [d], 'world': [wp]})
    for g in groups:
        g['key'] = '+'.join(e['key'] for e in g['exits'])
        g['target'] = unary_union([e['poly'] for e in g['exits']])
    return groups


def register(rec, groups):
    """The named arrows are things a label could name (I15): the competitors of every other label."""
    for g in groups:
        rec.extra.setdefault('nameable_others', {})[g['key']] = g['target']


def competitors(rec, g, others):
    """The things the word could be read as naming besides its own arrows (I15): the level's others (the glyphs, the
    hub, the other named arrows) and every other drawn arrow, named or not (an exit word could name any exit)."""
    own = {e['key'] for e in g['exits']}
    return list(others) + [ex['poly'] for ex in rec.exits if ex['key'] not in own and ex.get('poly') is not None]


def sizes(P, rec, measure):
    """The candidate boxes of a word along the shrink ladder (exit_word_shrink), in order of preference: measure(mult)
    gives [(w, h, word_h, payload)] for one size (at L0 the word on one line, then on two); a size whose words fall
    under the I15 floor in the reader copy is not tried (the first size always is)."""
    out = []
    for mult in P['exit_word_shrink']:
        cs = measure(mult)
        if out and min(c[2] for c in cs) * rec.k < P['I15_min_word_px'] - 1e-6:
            break
        out += cs
    return out


def place(g, cands, body, others, passes, angle=0.0):
    """The nearest free place beside the group's arrows by the attachment rule (render.place_box) for the first
    candidate box that has one, pass by pass: passes = [(occupancy, accept or None)], e.g. every size clear of the
    soft obstacles (strokes, paths) first, so that a word never crosses a stroke when any free place exists (D.4), then
    over them. Returns (poly, centre, payload, pass index) or (None, None, None, None)."""
    for i, (o, accept) in enumerate(passes):
        for w, h, word_h, payload in cands:
            poly, cc = place_box(o, g['target'], w, h, body, word_h, others=others, angle=angle, accept=accept)
            if poly is not None:
                return poly, np.asarray(cc, float), payload, i
    return None, None, None, None


def record(world, rec, g, lab):
    """Tie the drawn arrows to their word."""
    for e in g['exits']:
        e['label'] = lab['label_id']
    lab['exits'] = [e['key'] for e in g['exits']]


def anchor_world(world, g):
    """The navigation place of the word's exits (their frame points; the middle of a shared word's exits)."""
    from .spec import nav
    return nav(world, np.mean(np.array(g['world'], float), 0)).round(4).tolist()
