"""The drawn record of a level and the truth files of 6.2."""
import math
import os

import numpy as np
from PIL import Image

from .fonts import libraries
from .util import engine_identity, exact_inverse, save_pdf, save_png, sha256_file, write_json, write_npz
from . import warp as warpmod
from . import words as WD


class Record:
    def __init__(self, level, master_size, reader_size):
        self.level = level
        self.master = tuple(master_size)
        self.reader = tuple(reader_size)
        self.k = reader_size[0] / master_size[0]
        self.ky = reader_size[1] / master_size[1]
        self.items = []
        self.labels = []
        self.nodes = {}      # gstar node (internal id) -> master uv
        self.edges = []      # {id, u, v, gstar_edges, polyline (master), kind}
        self.glyphs = {}     # thing id -> polygon (master)
        self.exits = []
        self.params = {}
        self.attempts = []
        self.checks = {}
        self.extra = {}
        self.body = None
        self.warp = None
        self.content = {}

    def rbox(self, poly):
        b = poly.bounds
        return [b[0] * self.k, b[1] * self.ky, b[2] * self.k, b[3] * self.ky]

    def add_item(self, kind, source, poly, ink=None, width=None, passes=1, **kw):
        it = {'kind': kind, 'source': source, 'poly': poly, 'ink': ink, 'width': width, 'passes': passes}
        it.update(kw)
        self.items.append(it)
        return it

    def add_label(self, label_id, text, target, is_place, poly, word_h_master, font_px, attached_to, world_anchor,
                  footprint_world=None, world_position=None, angle=0.0, style=None, ink=None, weight=None, cls=None):
        lab = {'label_id': label_id, 'text': text, 'target': target, 'is_place': is_place, 'poly': poly,
               'word_h_master': word_h_master, 'word_h_reader': word_h_master * self.k, 'font_px': font_px,
               'attached_to': attached_to, 'anchor_world': world_anchor, 'footprint_world': footprint_world,
               'world_position': world_position, 'angle': angle, 'style': style, 'ink': ink, 'weight': weight,
               'class': cls}
        self.labels.append(lab)
        self.add_item('label', target, poly, ink=ink, width=None, passes=1, text=text,
                      word_h_reader=word_h_master * self.k, attached_to=attached_to, font_px=font_px)
        return lab


def covered_nodes(world, rec, branch_sets=None):
    """The G* nodes a level's drawn graph stands for (I8): the ends of every G* edge it draws and every drawn place (at
    L4 every member of a place's branch set)."""
    G = world.G
    out = set()
    for e in rec.edges:
        for x in e['gstar_edges']:
            out.update((G.edges[x]['a'], G.edges[x]['b']))
    for n in rec.nodes:
        if branch_sets is not None and n in branch_sets:
            out.update(branch_sets[n])
        elif n in G.nodes:
            out.add(n)
    return sorted(out)


def legend_names(world, rec):
    """I8 (1.6.3): the names a level leaves to its legend, {target: its label at the level}: the numbered places of L2
    (D.3) whose names found no free place on the body are named by their legend entries only. For nesting they count
    as the level's labels (the next level may name them, by a shortening)."""
    nums = rec.extra.get('numbers') or {}
    on = {lab['target'] for lab in rec.labels}
    out = {en['id']: en['labels'][rec.level] for en in world.Lambda if en['id'] in nums and en['id'] not in on}
    # 1.8.0 (round 5): a named area L2 leaves to its legend (level2.area_to_legend) is named there by its number too
    out.update({a['id']: a['labels'][rec.level] for a in world.areas
                if not a['landmark'] and a['id'] in nums and a['id'] not in on})
    return out


def label_table(world, lv):
    """The label table of a level (6.2, B.4): the hub, every landmark and every named area, its label at the level."""
    out = {'hub': world.hub.get('labels', {}).get(lv)}
    out.update({k: v[lv] for k, v in world.label_table.items()})
    out.update({a['id']: a['labels'][lv] for a in world.areas if not a['landmark'] and a.get('labels')})
    # named exits (B.4: "to <name>", "to <short name>", "<short name>")
    for ex in world.exits:
        if ex.get('name'):
            out['exit_%s' % world.nid[ex['node']]] = ex['labels'][lv]
    for r in world.roads:
        if r.get('name') and not r['way_exits']:
            out['road_%s' % r['id']] = r['labels'][lv]
    return out


def kept_and_dropped(world, rec):
    """6.2: the kept and dropped nodes, edges, landmarks, areas and exits of a level (published ids), with the
    obviousness ranking and the drop order (2.2: the least obvious first)."""
    nid, eid = world.nid, world.eid
    c = rec.content
    lam = [en['id'] for en in world.Lambda]
    drop_order = list(reversed(lam))
    kl, ka, kx = c.get('landmarks', []), c.get('areas', []), set(c.get('exits', []))
    kept = {'landmarks': list(kl), 'areas': list(ka), 'exits': [nid[n] for n in sorted(kx)],
            'road_exits': list(c.get('road_exits', [])), 'labels': list(c.get('labels', []))}
    dropped = {'landmarks': [k for k in drop_order if k not in kl],
               'areas': [a['id'] for a in world.areas if a['id'] not in ka and a.get('name') and
                         not (a.get('landmark') and a['id'] in kl)],      # an area kept as a landmark is not dropped
               'exits': [nid[ex['node']] for ex in world.exits if ex['node'] not in kx]}
    if 'gstar_nodes' in c:
        kn, ke = set(c['gstar_nodes']), set(c['gstar_edges_used'])
        kept['nodes'] = [nid[n] for n in sorted(kn)]
        kept['edges'] = [eid[e] for e in sorted(ke)]
        dropped['nodes'] = [nid[n] for n in sorted(world.G.nodes) if n not in kn]
        dropped['edges'] = [eid[e] for e in sorted(world.G.edges) if e not in ke]
    else:
        kept['nodes'] = kept['edges'] = dropped['nodes'] = dropped['edges'] = None      # L0 draws no ways
    ranking = [{'rank': i + 1, 'id': en['id'], 's': round(float(en['s']), 4), 'in_lambda': en['id'] in lam}
               for i, en in enumerate(world.ranking)]
    return {'kept': kept, 'dropped': dropped, 'ranking': ranking, 'drop_order': drop_order}


def poly_px_list(poly):
    if poly is None:
        return None
    geoms = poly.geoms if hasattr(poly, 'geoms') else [poly]
    out = []
    for g in geoms:
        if g.geom_type == 'Polygon':
            out.append(np.round(np.array(g.exterior.coords), 2).tolist())
        elif g.geom_type in ('LineString', 'LinearRing'):
            out.append(np.round(np.array(g.coords), 2).tolist())
        elif g.geom_type == 'Point':
            out.append([[round(g.x, 2), round(g.y, 2)]])
    return out


def similarity_params(inp, size_px, extent_px_on_page, offset_px):
    """world (nav m) = s R(theta) F (p - px0) + w0 for a page whose frame occupies [offset, offset + extent] px."""
    N = inp.N
    # page p <-> capture px c: p = (c + 0.5) * k + offset, k = extent / N
    k = extent_px_on_page / N
    A = inp.A_pix / k                      # nav per page px (2 x 2), including the y flip
    centre_c = np.array([(N - 1) / 2.0, (N - 1) / 2.0])
    px0 = (centre_c + 0.5) * k + np.asarray(offset_px, float)
    w0 = inp.pix_to_nav(centre_c)
    # A = s R(theta) F, F = diag(1, -1): A F = s R
    AF = A @ np.diag([1.0, -1.0])
    s = math.sqrt(abs(np.linalg.det(AF)))
    theta = math.degrees(math.atan2(AF[1, 0], AF[0, 0]))
    return {'s': s, 'theta_deg': theta, 'px0': px0.tolist(), 'w0': w0.tolist()}


def similarity_world(params, uv):
    """world (nav m) of page points through published similarity params: s R(theta) F (p - px0) + w0."""
    th = math.radians(params['theta_deg'])
    R = np.array([[math.cos(th), -math.sin(th)], [math.sin(th), math.cos(th)]])
    d = (np.atleast_2d(np.asarray(uv, float)) - np.asarray(params['px0'], float)) * np.array([1.0, -1.0])
    return params['s'] * d @ R.T + np.asarray(params['w0'], float)


def prepare_truth(world, rec, P):
    """The truth numbers the checks read (before the checks, 6.2): the published similarity (L0, L1), the dense
    inverse grid and its interpolation error at every drawn node."""
    inp = world.inp
    k, ky = rec.k, rec.ky
    step = P['inverse_grid_step_px']
    if rec.warp_type == 'similarity':
        rec.sim_params = similarity_params(inp, rec.reader, rec.frame_extent_px * k, np.array(rec.frame_offset_px) * k)
        rec.sim_params_master = similarity_params(inp, rec.master, rec.frame_extent_px, rec.frame_offset_px)
        us = np.arange(0.5, rec.reader[0], step, dtype=np.float64)
        vs = np.arange(0.5, rec.reader[1], step, dtype=np.float64)
        U, V = np.meshgrid(us, vs)
        pm = np.stack([U.ravel() / k, V.ravel() / ky], 1)
        cap = rec.warp.inv(pm)[0]
        nav = inp.pix_to_nav(cap)
        gx = nav[:, 0].reshape(U.shape).astype(np.float32)
        gy = nav[:, 1].reshape(U.shape).astype(np.float32)
        gr = np.zeros(U.shape, np.float32)
    else:
        gx, gy, gr, us, vs = warpmod.inverse_grid(rec.warp, inp, rec.master, rec.reader, step)
    rec.truth_grid = (gx, gy, gr, us, vs)
    # the inverse grid's interpolation error (6.2, C.3): at every drawn node inside the sampled grid, the bilinear
    # reading of the grid against the exact inverse of W at the same page point (a node beyond the last sample, in the
    # strip of less than one step at the right or bottom edge, is counted, not measured)
    errs, outside = [], 0
    us_a, vs_a = np.asarray(us, float), np.asarray(vs, float)
    pts = []
    for n, uv in sorted(rec.nodes.items()):
        u, v = uv[0] * k, uv[1] * ky
        if not (us_a[0] <= u <= us_a[-1] and vs_a[0] <= v <= vs_a[-1]):
            outside += 1
            continue
        pts.append((u, v))
    if pts:
        pr = np.array(pts, float)
        exact = inp.pix_to_nav(rec.warp.inv(pr / np.array([k, ky]))[0])
        for (u, v), t in zip(pts, exact):
            fi = float(np.interp(u, us_a, np.arange(len(us_a))))
            fj = float(np.interp(v, vs_a, np.arange(len(vs_a))))
            i0, j0 = min(int(fi), len(us_a) - 2), min(int(fj), len(vs_a) - 2)
            a, b = fi - i0, fj - j0
            gxv = (1 - a) * (1 - b) * gx[j0, i0] + a * (1 - b) * gx[j0, i0 + 1] + (1 - a) * b * gx[j0 + 1, i0] + \
                a * b * gx[j0 + 1, i0 + 1]
            gyv = (1 - a) * (1 - b) * gy[j0, i0] + a * (1 - b) * gy[j0, i0 + 1] + (1 - a) * b * gy[j0 + 1, i0] + \
                a * b * gy[j0 + 1, i0 + 1]
            errs.append(float(np.hypot(gxv - t[0], gyv - t[1])))
    rec.extra['grid_interp_error_m'] = {'max': round(max(errs), 6) if errs else 0.0,
                                        'median': round(float(np.median(errs)), 6) if errs else 0.0,
                                        'nodes': len(errs), 'nodes_beyond_last_sample': outside}


def write_level(world, rec, paths, fonts, P, extra_georef):
    """Write the maps and truth of one level (6.2); prepare_truth ran before the checks."""
    lv = rec.level
    inp = world.inp
    mdir = os.path.join(paths['maps'], lv)
    tdir = os.path.join(paths['truth'], lv)
    os.makedirs(mdir, exist_ok=True)
    os.makedirs(tdir, exist_ok=True)
    img = rec.image
    save_png(img, os.path.join(mdir, 'map.png'))
    reader = img.resize(rec.reader, Image.LANCZOS)
    rec.reader_image = reader
    save_png(reader, os.path.join(mdir, 'map_2000.png'))
    save_pdf(img, os.path.join(mdir, 'map.pdf'), title='%s %s' % (world.area, lv))
    k, ky = rec.k, rec.ky
    nid = world.nid
    # warp (a similarity's s_inv is 1 / s as written, at full precision: the scorer checks s * s_inv = 1, 6.2)
    if rec.warp_type == 'similarity':
        top, mst = rec.sim_params, rec.sim_params_master
        wj = {'level': lv, 'world_frame': WD.WORLD_FRAME, 'map_size_px': list(rec.reader), 'type': 'similarity',
              'params': top, 'inverse_params': {'s_inv': exact_inverse(top['s']), 'theta_deg': top['theta_deg'],
                                                'px0': top['px0'], 'w0': top['w0']},
              'master': {'map_size_px': list(rec.master), 'type': 'similarity', 'params': mst,
                         'inverse_params': {'s_inv': exact_inverse(mst['s']), 'theta_deg': mst['theta_deg'],
                                            'px0': mst['px0'], 'w0': mst['w0']}}}
    else:
        pw = rec.piecewise
        wj = {'level': lv, 'world_frame': WD.WORLD_FRAME, 'map_size_px': list(rec.reader), 'type': 'piecewise',
              'params': {'method': 'piecewise_affine', 'control_px': np.round(pw['control_px'], 4).tolist(),
                         'control_world': np.round(pw['control_world'], 5).tolist(),
                         'triangles': pw['triangles'].tolist()},
              'inverse_params': {'method': 'piecewise_affine'},
              'master': {'map_size_px': list(rec.master), 'type': 'piecewise',
                         'params': {'method': 'piecewise_affine',
                                    'control_px': np.round(pw['control_px_master'], 4).tolist(),
                                    'control_world': np.round(pw['control_world'], 5).tolist(),
                                    'triangles': pw['triangles'].tolist()},
                         'inverse_params': {'method': 'piecewise_affine'}}}
    data = write_json(os.path.join(tdir, 'warp_PRIVATE.json'), wj)
    with open(os.path.join(tdir, 'warp.json'), 'wb') as f:
        f.write(data)
    # inverse grid (computed by prepare_truth)
    gx, gy, gr, us, vs = rec.truth_grid
    grid_path = os.path.join(tdir, 'inverse_grid_PRIVATE.npz')
    write_npz(grid_path, x=gx, y=gy, newton_residual_px=gr, u=np.asarray(us, np.float32), v=np.asarray(vs, np.float32))
    # labels
    labs = []
    for lab in rec.labels:
        b = lab['poly'].bounds
        e = {'label_id': lab['label_id'], 'level': lv, 'text': lab['text'], 'is_place': lab['is_place'],
             'target': lab['target'], 'anchor_xy': lab['anchor_world'],
             'page_box_px': [round(b[0] * k, 2), round(b[1] * ky, 2), round(b[2] * k, 2), round(b[3] * ky, 2)],
             'page_box_px_master': [round(b[0], 2), round(b[1], 2), round(b[2], 2), round(b[3], 2)],
             'word_height_reader_px': round(lab['word_h_reader'], 2)}
        if lab.get('footprint_world') is not None:
            rings = lab['footprint_world']
            if len(rings) == 1:
                e['footprint'] = rings[0]
            else:
                pts = [q for r in rings for q in r]
                from shapely.geometry import MultiPoint
                hull = MultiPoint([tuple(q) for q in pts]).convex_hull
                e['footprint'] = np.round(np.array(hull.exterior.coords), 3).tolist() if hull.geom_type == 'Polygon' \
                    else rings[0]
                e['footprint_rings'] = rings
        else:
            e['world_position'] = lab['world_position'] or lab['anchor_world']
        labs.append(e)
    write_json(os.path.join(tdir, 'labels_PRIVATE.json'), {'world_frame': WD.WORLD_FRAME, 'labels': labs})
    # drawn graph
    dn = []
    bsets = rec.extra.get('minor', {}).get('branch_sets', {}) if lv in ('L3', 'L4') else {}
    for n, uv in sorted(rec.nodes.items()):
        row = {'id': 'd%s' % nid[n], 'gstar_node': nid[n], 'uv': [round(uv[0] * k, 3), round(uv[1] * ky, 3)],
               'uv_master': [round(uv[0], 3), round(uv[1], 3)]}
        tw = rec.extra.get('node_world', {}).get(n)
        if tw is not None:
            row['true_xy'] = inp.pix_to_nav(np.asarray(tw, float)).round(4).tolist()
        if n in bsets:
            row['branch_set'] = [nid[m] for m in bsets[n]]
        dn.append(row)
    de = []
    for e in rec.edges:
        pl = np.asarray(e['polyline'], float)
        de.append({'id': e['id'], 'u': 'd%s' % nid[e['u']], 'v': 'd%s' % nid[e['v']],
                   'gstar_edges': [world.eid[x] for x in e['gstar_edges']], 'kind': e.get('kind'),
                   'polyline_px': np.round(pl * np.array([k, ky]), 3).tolist(),
                   'polyline_px_master': np.round(pl, 3).tolist()})
        if e.get('floor'):
            # 1.6.0 (D.2, D.3): a way inside an enclosed plaza, drawn as its floor (no way line)
            de[-1]['drawn_as'] = '%s of %s' % (WD.FORM_FLOOR, e['floor'])
    write_json(os.path.join(tdir, 'drawn_graph_PRIVATE.json'), {'world_frame': WD.WORLD_FRAME, 'nodes': dn, 'edges': de,
                                                               'note': rec.extra.get('drawn_graph_note')})
    # georef
    items = []
    for it in rec.items:
        e = {'kind': it['kind'], 'source': it['source'], 'page_polygon_px': poly_px_list(it['poly']),
             'reader_box_px': rec.rbox(it['poly']) if it['poly'] is not None else None, 'ink': it.get('ink'),
             'width': it.get('width'), 'passes': it.get('passes')}
        for key in ('text', 'word_h_reader', 'attached_to', 'font_px', 'name_source', 'step', 'label_class', 'note',
                    'form', 'glyph'):
            if key in it and it[key] is not None:
                e[key if key != 'word_h_reader' else 'word_height_reader_px'] = it[key]
        items.append(e)
    g = {
        'level': lv, 'seed': P['seed'], 'world_frame': WD.WORLD_FRAME, 'engine': engine_identity(),
        'page_sizes': {'master_px': list(rec.master), 'reader_px': list(rec.reader)},
        'body_box_px_master': list(rec.body) if rec.body is not None else None,
        'body_quad_px_master': rec.extra.get('body_quad'),
        'frame_bounds_world': [inp.fx0, inp.fy0, inp.fx1, inp.fy1],
        'params': rec.params,
        'distortion': rec.extra.get('distortion'),
        'layout_fraction': rec.extra.get('fraction'),
        'warp': {'type': rec.warp_type, 'control_pairs': rec.extra.get('control_pairs'),
                 'tps': rec.extra.get('tps'), 'round_trip_m_max': rec.extra.get('round_trip_m_max'),
                 'inverse_grid': {'file': os.path.relpath(grid_path, paths['base']), 'sha256': sha256_file(grid_path),
                                  'step_px': P['inverse_grid_step_px'],
                                  'interpolation_error_m': rec.extra.get('grid_interp_error_m')},
                 'fold': rec.extra.get('fold'), 'scale_spread': rec.extra.get('scale_spread')},
        'hub': rec.extra.get('hub'),
        'hub_world': {'kind': world.hub.get('kind'),
                      'centre_world': inp.pix_to_nav(world.hub['centre_px']).round(4).tolist()
                      if world.hub.get('centre_px') is not None else None, 'island_r_m': world.hub.get('R_m'),
                      'ring_nodes': [nid[n] for n in world.hub.get('ring_nodes', []) if n in nid],
                      'ring_angles_deg': world.hub.get('ring_angles_deg'),
                      'branch_set_L4': [nid[n] for n in world.hub.get('branch_set_L4', []) if n in nid]},
        'layout': rec.extra.get('layout'),
        'drawn_items': items,
        'checks': rec.checks,
        'words_on_page': rec.extra.get('words_on_page'),
        'names_on_page': rec.extra.get('names_on_page'),
        'budget': rec.extra.get('budget'),
        'label_table': rec.extra.get('label_table'),
        'scale': rec.extra.get('scale'),
        'fonts': fonts.record(), 'libraries': libraries(),
        'inputs_sha256': {k_: v['sha256'] for k_, v in inp.files.items()},
    }
    if lv in ('L1', 'L2') and getattr(world, 'legend_words', None) is not None:
        # 1.5.0: the legend and layer words of each role by the family of its class words (D.2)
        g['legend_words'] = world.legend_words
    if rec.extra.get('plaza_outlines'):
        # 1.5.0: the enclosed plazas drawn as outlines (D.4, D.5): corners on the page, gaps, the lines at each gap
        g['plaza_outlines'] = {k: ({kk: vv for kk, vv in v.items() if kk != '_rotated'} if isinstance(v, dict) else v)
                               for k, v in rec.extra['plaza_outlines'].items()}
    g.update(kept_and_dropped(world, rec))
    g.update(extra_georef or {})
    write_json(os.path.join(tdir, 'georef_PRIVATE.json'), g)
    return reader
