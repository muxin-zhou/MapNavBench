"""Evaluate once (5.3): the review files of 6.2 (overlays, warp grids, the contact sheet, levels_params.md,
sides_L<k>.md, checks.md and the numbers of evaluation.md), computed from the final records."""
import itertools
import json
import os

import numpy as np
from PIL import Image, ImageDraw

from .checks import status_word
from .util import save_png, write_engine_part, write_text
from .params import um

LEVELS = ('L0', 'L1', 'L2', 'L3', 'L4')
CHECK_IDS = ['I%d' % i for i in range(1, 36)] + ['W']
WHAT = {'I1': 'subgraph / minor of G*', 'I2': 'cyclic order at junctions', 'I3': 'landmark sides', 'I4': 'exit sides',
        'I5': 'no false crossings; hub island clear', 'I6': 'destinations drawn and named',
        'I7': 'north up, north sign', 'I8': 'nesting, label shortening, word and line budgets',
        'I9': 'prominence order', 'I10': 'size order', 'I11': 'orientation relations',
        'I12': 'L0/L1 similarity residual', 'I13': 'connected; fronts; every arrow', 'I14': 'names from data',
        'I15': 'labels attached and readable', 'I16': 'top K and hub kept', 'I17': 'distortion limits, bends per line',
        'I18': 'hub where its arms meet', 'I19': 'clear lines', 'I20': 'routes',
        # 1.8.0: the ladder as the paper defines it (2.1, Def. 3)
        'I21': 'every place L0 names named at every level', 'I22': 'destination fronts on the drawn graph',
        'I23': 'drawn graph connected', 'I24': 'L0-L2 draw all of G*, each place and way as itself',
        'I25': 'similarity at L0 and L1 only', 'I26': 'L3 a subgraph of G*', 'I27': 'L4 a minor of L3',
        'I28': 'L4 ways among L3 ways', 'I29': 'scale bar at L0 and L1 only',
        'I30': 'no drawn place holds two landmarks', 'I31': 'every way keeps its true direction (1.8.1)',
        'I32': 'no mark covers a way the world does not put there (1.8.1)',
        'I33': 'no two marks over each other where the things lie apart (1.8.1)',
        'I34': 'every mark on its thing and in its room (1.8.1)',
        'I35': 'each mark in its thing\'s direction from its front (1.8.1, a report)',
        'W': 'warp fold-free, round trip'}


def _short(v, n=420):
    s = json.dumps({k: x for k, x in v.items() if k not in ('rows', 'glyphs', 'limits')}, default=str)
    return s if len(s) <= n else s[:n] + ' ...'


def kept_edges(world, rec):
    lv = rec.level
    if lv in ('L0', 'L1', 'L2'):
        return set(world.G.edges)
    return {x for e in rec.edges for x in e['gstar_edges']}


def walked(world, edges):
    return sum(world.G.length(e, world.mpp) for e in edges)


def overlay(world, rec, path):
    """The reader copy with G* through W on top: kept ways in red, dropped in grey (the consistency proof)."""
    img = rec.reader_image.convert('RGB').copy()
    d = ImageDraw.Draw(img, 'RGBA')
    k, ky = rec.k, rec.ky
    keep = kept_edges(world, rec)
    for e in sorted(world.G.edges):
        pts = np.asarray(world.G.edges[e]['pts'], float)
        seg = []
        for a, b in zip(pts[:-1], pts[1:]):
            n = max(1, int(np.hypot(*(b - a)) / 6))
            for i in range(n):
                seg.append(a + (b - a) * i / n)
        seg.append(pts[-1])
        pg = rec.warp(np.array(seg)) * np.array([k, ky])
        col = (220, 20, 20, 230) if e in keep else (120, 120, 120, 200)
        d.line([tuple(p) for p in pg], fill=col, width=4 if e in keep else 3)
    for n, nd in world.G.nodes.items():
        p = rec.warp(nd['p'])[0] * np.array([k, ky])
        d.ellipse([p[0] - 5, p[1] - 5, p[0] + 5, p[1] + 5], outline=(220, 20, 20, 255), width=2)
    save_png(img, path)


def warp_grid(world, rec, path):
    """W as a deformed 25 u grid (warp_grid_u x unit_m nav metres) with the control points, at the reader size."""
    inp = world.inp
    Wr, Hr = rec.reader
    img = Image.new('RGB', (Wr, Hr), (255, 255, 255))
    d = ImageDraw.Draw(img, 'RGBA')
    k, ky = rec.k, rec.ky
    x0, y0, x1, y1 = inp.fx0, inp.fy0, inp.fx1, inp.fy1
    step = um(world.P, 'warp_grid_u')
    xs = np.arange(np.ceil(x0 / step) * step, x1 + 1e-6, step)
    ys = np.arange(np.ceil(y0 / step) * step, y1 + 1e-6, step)
    for x in xs:
        nav = np.stack([np.full(120, x), np.linspace(y0, y1, 120)], 1)
        cap = inp.nav_to_pix(nav)
        pg = rec.warp(cap) * np.array([k, ky])
        d.line([tuple(p) for p in pg], fill=(40, 90, 200, 255), width=2)
    for y in ys:
        nav = np.stack([np.linspace(x0, x1, 120), np.full(120, y)], 1)
        cap = inp.nav_to_pix(nav)
        pg = rec.warp(cap) * np.array([k, ky])
        d.line([tuple(p) for p in pg], fill=(40, 90, 200, 255), width=2)
    b = rec.body
    q = rec.extra.get('body_quad')
    if q:
        d.polygon([(p[0] * k, p[1] * ky) for p in q], outline=(30, 30, 30, 255))
    elif b is not None:
        d.rectangle([b[0] * k, b[1] * ky, b[2] * k, b[3] * ky], outline=(30, 30, 30, 255), width=2)
    cps = rec.extra.get('control_pairs') or {}
    for p in cps.get('page_master_px', []):
        d.ellipse([p[0] * k - 4, p[1] * ky - 4, p[0] * k + 4, p[1] * ky + 4], fill=(220, 40, 40, 255))
    d.text((20, 20), '%s: W as a 25 m grid; red dots = control points (%s)' % (rec.level, rec.extra.get('warp_kind',
                                                                                                     'similarity')),
           fill=(0, 0, 0, 255))
    save_png(img, path)


def contact_sheet(records, path, height=900):
    ims = []
    for lv in LEVELS:
        im = records[lv].reader_image
        w = int(round(im.size[0] * height / im.size[1]))
        ims.append(im.resize((w, height), Image.LANCZOS))
    W = sum(im.size[0] for im in ims) + 20 * (len(ims) + 1)
    sheet = Image.new('RGB', (W, height + 40), (255, 255, 255))
    x = 20
    for im in ims:
        sheet.paste(im, (x, 20))
        x += im.size[0] + 20
    save_png(sheet, path)


def sides_md(world, rec):
    lv = rec.level
    L = ['# Sides and order: %s\n' % lv, 'Every landmark\'s side of its own way (the way at its front), world vs page '
         '(sign of the cross product; I3), and its left/right and above/below relations (I11).\n',
         '| landmark | front | way | true side | page side | same |', '|---|---|---|---|---|---|']
    for k, v in (rec.extra.get('sides') or {}).items():
        name = world.label_table.get(k, {}).get(lv, k)
        L.append('| %s | %s | %s | %s | %s | %s |' % (name, v.get('front'), v.get('way'), v.get('true'), v.get('page'),
                                                       'yes' if v.get('true') == v.get('page') or v.get('true') in
                                                       (None, 0) else 'NO'))
    if lv == 'L0':
        L.append('| (all) | - | - | true places | true places | yes |')
    cen = rec.extra.get('centres') or {}
    L.append('\n| pair | true dx | page dx | true dy | page dy | clear dims | same |')
    L.append('|---|---|---|---|---|---|---|')
    for a, b in itertools.combinations(sorted(cen), 2):
        wa, wb = np.array(cen[a]['world']), np.array(cen[b]['world'])
        pa, pb = np.array(cen[a]['page']), np.array(cen[b]['page'])
        dw, dp = wb - wa, pb - pa
        dist = np.hypot(*dw)
        clear = [dim for dim in (0, 1) if abs(dw[dim]) >= 0.25 * dist]
        same = all(np.sign(dp[dim]) == np.sign(dw[dim]) for dim in clear)
        na = 'hub' if a == 'hub' else world.label_table.get(a, {}).get('L1', a)
        nb = 'hub' if b == 'hub' else world.label_table.get(b, {}).get('L1', b)
        L.append('| %s / %s | %.0f | %.0f | %.0f | %.0f | %s | %s |' % (na, nb, dw[0], dp[0], dw[1], dp[1],
                                                                       ','.join('xy'[d] for d in clear) or '-',
                                                                       'yes' if same else 'NO'))
    # order along a way: landmark fronts on the same drawn edge
    on = {}
    for k, v in (rec.extra.get('sides') or {}).items():
        on.setdefault(v.get('way'), []).append(k)
    multi = {w: ks for w, ks in on.items() if w and len(ks) >= 2}
    L.append('\nOrder along a way: %s' % ('; '.join('%s: %s' % (w, ', '.join(ks)) for w, ks in multi.items())
                                         if multi else 'no drawn way carries two landmark fronts at this level.'))
    return '\n'.join(L) + '\n'


def evaluate(world, records, paths, P, t0, log):
    rv = paths['review']
    os.makedirs(rv, exist_ok=True)
    for lv in LEVELS:
        rec = records[lv]
        overlay(world, rec, os.path.join(rv, 'overlay_%s.png' % lv))
        warp_grid(world, rec, os.path.join(rv, 'warp_%s.png' % lv))
        write_text(os.path.join(rv, 'sides_%s.md' % lv), sides_md(world, rec))
    contact_sheet(records, os.path.join(rv, 'contact_sheet_L0_L4.png'))
    # checks.md
    C = ['# Checks of 5.2, per level\n', 'Computed once on every final map from its drawn record.\n',
         '| check | what | ' + ' | '.join(LEVELS) + ' |', '|---|---|' + '---|' * len(LEVELS)]
    for cid in CHECK_IDS:
        C.append('| %s | %s | %s |' % (cid, WHAT[cid], ' | '.join(status_word(records[lv].checks[cid], '**FAIL**')
                                                                  for lv in LEVELS)))
    # 1.7.1: the way departure, information (not a check)
    dep = []
    for lv in ('L3', 'L4'):
        d = records[lv].extra.get('way_departure')
        dep.append('%s %s' % (lv, ('max %.1f px (%s), median %.1f px' % (d['max'], d['line'], d['median'])) if d else
                              'none measured'))
    C.append('\nWay departure (information, not a check: the distance in master px of W\'s image of a drawn way from '
             'its stroke, outside the places at its ends; L0-L2 draw the ways through W itself): %s.' % '; '.join(dep))
    for lv in LEVELS:
        C.append('\n## %s\n' % lv)
        for cid in CHECK_IDS:
            v = records[lv].checks[cid]
            C.append('- %s %s: %s' % (cid, status_word(v), _short(v, 700 if cid == 'I8' else 420)))
    write_text(os.path.join(rv, 'checks.md'), '\n'.join(C) + '\n')
    # levels_params.md
    l2_edges = kept_edges(world, records['L2'])
    l2_lines = len(records['L2'].edges)
    l2_len = walked(world, l2_edges)
    M = ['# Levels: parameters, distortion, checks\n']
    summary = {}
    for lv in LEVELS:
        rec = records[lv]
        ke = kept_edges(world, rec)
        lines = len(rec.edges) if lv not in ('L0',) else 0
        wl = walked(world, ke)
        d = rec.extra.get('distortion') or {}
        failed = [c for c in CHECK_IDS if not rec.checks[c]['pass']]
        summary[lv] = {'lines': lines, 'walked_m': wl, 'fraction': rec.extra.get('fraction'), 'distortion': d,
                       'failed': failed, 'words': rec.extra.get('words_on_page')}
        M.append('## %s\n' % lv)
        M.append('- parameters: `%s`' % json.dumps(rec.params, default=str))
        if lv in ('L2', 'L3', 'L4'):
            M.append('- layout fraction taken: %s; attempts: %s' % (rec.extra.get('fraction'), '; '.join(
                '%s -> %s' % (a['fraction'], ', '.join(a['failed']) or 'pass') for a in rec.attempts)))
            M.append('- warp: %s; round trip max %.4f m; inverse-grid interpolation error %s' % (
                rec.extra.get('warp_kind'), rec.extra.get('round_trip_m_max', 0.0),
                rec.extra.get('grid_interp_error_m')))
            lim = P['distortion_limits'][lv]
            M.append('- distortion: displacement max %.2f %% (limit %.0f %%), direction change max %.1f deg '
                     '(limit %.0f), length ratio %.2f-%.2f (limit %.1f-%.1f), fitted rotation %.2f deg (limit %.0f)' % (
                         100 * d.get('displacement_max', 0), 100 * lim['displacement'],
                         d.get('direction_change_max_deg', 0), lim['direction_deg'], d.get('length_ratio_min', 1),
                         d.get('length_ratio_max', 1), lim['length_ratio'][0], lim['length_ratio'][1],
                         d.get('rotation_deg', 0), lim['rotation_deg']))
            M.append('- scale spread: %s' % json.dumps((rec.extra.get('scale_spread') or {}).get('W_px_per_m')))
        M.append('- lines drawn: %d (%.0f %% of L2\'s), walked length %.0f m (%.0f %% of L2\'s); words on the page: '
                 '%s' % (lines, 100.0 * lines / max(l2_lines, 1), wl, 100.0 * wl / max(l2_len, 1e-9),
                         rec.extra.get('words_on_page')))
        M.append('- checks failed: %s\n' % (', '.join(failed) or 'none'))
    write_text(os.path.join(rv, 'levels_params.md'), '\n'.join(M) + '\n')
    # evaluation.md: the numbers (E1, E2); E3 is written by hand after looking at each map once
    E = ['# Evaluation (5.1, 5.3)\n', 'E1 and E2 from the checks of 5.2 on the final records (the engine\'s part, '
         'rewritten by every run). E3 per level (usable by a first-time visitor) is written after looking at each map '
         'once, below this part, outside the engine markers, so that it survives a rerun.\n']
    for lv in LEVELS:
        rec = records[lv]
        s = summary[lv]
        e1 = ['I1', 'I2', 'I3', 'I4', 'I5', 'I6', 'I13', 'I15', 'I18', 'I19', 'I20', 'I31', 'I32', 'I33', 'I34', 'I35']
        E.append('## %s\n' % lv)
        E.append('- E1 correct: %s' % ', '.join('%s %s' % (c, status_word(rec.checks[c])) for c in e1))
        E.append('- E2 this level: %s; lines %d, walked %.0f m, fraction %s, words %s' % (
            ', '.join('%s %s' % (c, status_word(rec.checks[c])) for c in
                      ('I7', 'I8', 'I9', 'I10', 'I11', 'I12', 'I14', 'I16', 'I17', 'W')), s['lines'], s['walked_m'],
            s['fraction'], s['words']))
        E.append('')
    write_engine_part(os.path.join(rv, 'evaluation.md'), '\n'.join(E))
    log('review written: overlays, warp grids, contact sheet, checks.md, levels_params.md, sides, evaluation numbers')
    return summary
