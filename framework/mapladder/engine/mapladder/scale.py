"""PROMPT.md 1.5: the area's unit u, from the way width w measured before any threshold.

The evidence, in this order (1.5):

- OPENINGS: when the frame holds at least `openings_min` pieces of the `opening` role (the 8-connected pieces of the
  role as the capture paints it, before the occluder fill; a piece of fewer than 4 px is a raster speck), w = the median
  of their widths, the width of a piece being measured ALONG the barrier it passes through: the longer side of its
  footprint's minimum-area rectangle (taken over the corners of its pixels; a closed leaf's short side is its thickness);
- the SIDEWALK role (pavements, paths, floors: the ways the capture labels), when its skeleton holds at least
  `ways_min` branches: w = the median width along that skeleton, weighted by skeleton length;
- else the whole raw walkable surface without lawns (the walkable roles of G.1 without lawns, occluders filled, minus
  barriers and water, before the kerb, hole and component thresholds of B.1), where ways and open ground mix: w = the
  `all_quantile` (lower quartile) of the length-weighted width along its skeleton;
- a frame with no ways at all: w = `way_width_ref_m`, the fallback.

The skeleton measurement (engine raster details, recorded in DECISIONS): strips narrower than `walker_width_m` are
removed first (an opening by a disc of that diameter); the rest is skeletonised (Zhang-Suen) on
`scale_cells_per_frame` cells across the frame; the width at a skeleton point is twice the ridge of the full-resolution
distance transform there (its largest value within one coarse cell: a coarse skeleton point lies up to a cell off the
medial line); every branch of the skeleton graph is cut into its segments, each weighted by its length and carrying the
mean width of its two ends; w is the length-weighted median (sidewalk) or `all_quantile` (all), and the branches
measured are the ways counted.

u = `unit_base_m` x 4^k, k = floor(log4(w / `way_width_ref_m`) + 0.5) (the integer nearest, halves up).
"""
import math

import cv2
import numpy as np
from scipy import ndimage as ndi

from . import graph as G

EVIDENCE_OPENINGS = 'openings'
EVIDENCE_SIDEWALK = 'sidewalk'
EVIDENCE_ALL = 'all'
EVIDENCE_FALLBACK = 'fallback'
OPENING_SPECK_PX = 4          # a piece of the opening role under this many pixels is a raster speck (as in B.5)


def _wquantiles(w, wt, qs):
    """Length-weighted quantiles (the smallest value whose cumulative weight reaches q of the total)."""
    o = np.argsort(w, kind='stable')
    w, wt = np.asarray(w, float)[o], np.asarray(wt, float)[o]
    c = np.cumsum(wt)
    tot = c[-1]
    out = []
    for q in qs:
        i = int(np.searchsorted(c, q * tot, side='left'))
        out.append(float(w[min(i, len(w) - 1)]))
    return out


def opening_pieces(raw_opening, mpp):
    """The pieces of the opening role and their footprints: [{width_m (the longer side: along the barrier), depth_m
    (the shorter side: through it), angle_deg, px, centre_uv}], sorted by position."""
    out = []
    if not raw_opening.any():
        return out
    lab, n = ndi.label(raw_opening, structure=np.ones((3, 3), int))
    sl = ndi.find_objects(lab)
    for i in range(1, n + 1):
        s = sl[i - 1]
        m = lab[s] == i
        npx = int(m.sum())
        if npx < OPENING_SPECK_PX:
            continue
        ys, xs = np.nonzero(m)
        xs = xs + s[1].start
        ys = ys + s[0].start
        c = np.stack([xs, ys], 1).astype(np.float32)
        # the corners of the pixels (pixel centres at integers): the rectangle of the footprint, not of the centres
        corners = np.concatenate([c + np.array(d, np.float32) for d in ((-.5, -.5), (.5, -.5), (.5, .5), (-.5, .5))])
        hull = cv2.convexHull(corners)
        (cx, cy), (a, b), ang = cv2.minAreaRect(hull)
        out.append({'width_m': round(float(max(a, b)) * mpp, 4), 'depth_m': round(float(min(a, b)) * mpp, 4),
                    'angle_deg': round(float(ang), 2), 'px': npx, 'centre_uv': [round(float(cx), 1),
                                                                                round(float(cy), 1)]})
    out.sort(key=lambda r: (r['centre_uv'][1], r['centre_uv'][0]))
    return out


def skeleton_widths(mask, mpp, P):
    """The length-weighted way widths of a surface (1.5): strips narrower than walker_width_m removed first, the
    skeleton on scale_cells_per_frame cells, width = 2 x the ridge of the distance transform. Returns (widths_m,
    weights_m, branches, record)."""
    N = mask.shape[0]
    walker = float(P['walker_width_m'])
    r = 0.5 * walker / mpp
    if mask.any():
        # an opening by a disc of diameter walker_width_m (the kerb rule of B.1 at a walker's width)
        er = ndi.distance_transform_edt(mask) > r
        M = (ndi.distance_transform_edt(~er) <= r) & mask if er.any() else np.zeros_like(mask)
    else:
        M = mask
    rec = {'measured_m2': round(float(M.sum()) * mpp * mpp, 2), 'narrow_removed_m2':
           round(float((mask & ~M).sum()) * mpp * mpp, 2)}
    if not M.any():
        return np.zeros(0), np.zeros(0), 0, rec
    f = max(1, int(round(N / float(P['scale_cells_per_frame']))))
    n_small = N // f
    small = cv2.resize(M[:n_small * f, :n_small * f].astype(np.uint8) * 255, (n_small, n_small),
                       interpolation=cv2.INTER_AREA) >= 128
    D = ndi.maximum_filter(ndi.distance_transform_edt(M).astype(np.float32), size=2 * f + 1)
    sk = G.zhang_suen(small)
    g = G.skeleton_graph(sk, scale=f)
    ws, wt = [], []
    branches = 0
    for e in sorted(g.edges):
        pts = np.asarray(g.edges[e]['pts'], float)
        if len(pts) < 2:
            continue
        iu = np.clip(np.round(pts[:, 0]).astype(int), 0, N - 1)
        iv = np.clip(np.round(pts[:, 1]).astype(int), 0, N - 1)
        wp = 2.0 * D[iv, iu].astype(np.float64) * mpp
        seg = np.hypot(*(np.diff(pts, axis=0).T)) * mpp
        keep = seg > 0
        if not keep.any():
            continue
        branches += 1
        ws.append((0.5 * (wp[:-1] + wp[1:]))[keep])
        wt.append(seg[keep])
    rec.update({'cell_px': f, 'skeleton_nodes': len(g.nodes), 'skeleton_branches': len(g.edges)})
    if not ws:
        return np.zeros(0), np.zeros(0), 0, rec
    return np.concatenate(ws), np.concatenate(wt), branches, rec


def unit_of(w_m, P):
    k = int(math.floor(math.log(w_m / float(P['way_width_ref_m']), 4) + 0.5)) if w_m > 0 else 0
    return float(P['unit_base_m']) * (4.0 ** k), k


def measure(raw_opening, sidewalk, raw_walkable, mpp, P):
    """The way width and the unit of 1.5. raw_opening: the opening role as painted (bool, capture px); sidewalk: the
    sidewalk role on the raw walkable surface; raw_walkable: the raw walkable surface without lawns. Returns the
    record: way_width_m, unit_m, k, evidence, ways_measured, the evidence tried and the rule's parameters."""
    walker = float(P['walker_width_m'])
    rec = {'openings_min': int(P['openings_min']), 'ways_min': int(P['ways_min']),
           'all_quantile': float(P['all_quantile']), 'walker_width_m': walker, 'way_width_ref_m': P['way_width_ref_m'],
           'unit_base_m': P['unit_base_m'], 'raw_walkable_m2': round(float(raw_walkable.sum()) * mpp * mpp, 2),
           'sidewalk_m2': round(float(sidewalk.sum()) * mpp * mpp, 2), 'tried': []}
    pieces = opening_pieces(raw_opening, mpp)
    rec['opening_pieces'] = pieces
    w_m, evidence, n = None, None, 0
    qs = [i / 10.0 for i in range(1, 10)]
    if len(pieces) >= int(P['openings_min']):
        w_m = float(np.median([p['width_m'] for p in pieces]))
        evidence, n = EVIDENCE_OPENINGS, len(pieces)
        rec['rule'] = ('openings: the median width of the %d pieces of the opening role (at least openings_min = %d), '
                       'each measured along the barrier it passes through: the longer side of its minimum-area '
                       'rectangle' % (n, int(P['openings_min'])))
    else:
        rec['tried'].append('openings: %d pieces, fewer than openings_min = %d' % (len(pieces), int(P['openings_min'])))
        ws, wt, br, srec = skeleton_widths(sidewalk, mpp, P)
        srec['evidence'] = EVIDENCE_SIDEWALK
        if br >= int(P['ways_min']):
            q = _wquantiles(ws, wt, qs)
            srec.update({'skeleton_length_m': round(float(wt.sum()), 1), 'width_deciles_m': [round(x, 3) for x in q]})
            rec['skeleton'] = srec
            w_m, evidence, n = _wquantiles(ws, wt, [0.5])[0], EVIDENCE_SIDEWALK, br
            rec['rule'] = ('sidewalk: the median width along the skeleton of the sidewalk role (%d branches, at least '
                           'ways_min = %d; 2 x the ridge of the distance transform, weighted by skeleton length; strips '
                           'narrower than walker_width_m = %g m removed first; skeleton on %d cells across the frame)'
                           % (br, int(P['ways_min']), walker, int(P['scale_cells_per_frame'])))
        else:
            rec['tried'].append('sidewalk: %d skeleton branches at least walker_width_m (%g m) wide, fewer than '
                                'ways_min = %d' % (br, walker, int(P['ways_min'])))
            rec.setdefault('skeleton_tried', []).append(srec)
            ws, wt, br, srec = skeleton_widths(raw_walkable, mpp, P)
            srec['evidence'] = EVIDENCE_ALL
            if len(ws):
                q = _wquantiles(ws, wt, qs)
                srec.update({'skeleton_length_m': round(float(wt.sum()), 1),
                             'width_deciles_m': [round(x, 3) for x in q]})
                rec['skeleton'] = srec
                w_m, evidence, n = _wquantiles(ws, wt, [float(P['all_quantile'])])[0], EVIDENCE_ALL, br
                rec['rule'] = ('all: the %g quantile of the width along the skeleton of the raw walkable surface without '
                               'lawns (2 x the ridge of the distance transform, weighted by skeleton length; strips '
                               'narrower than walker_width_m = %g m removed first; skeleton on %d cells across the '
                               'frame)' % (float(P['all_quantile']), walker, int(P['scale_cells_per_frame'])))
            else:
                rec['tried'].append('all: no way at least walker_width_m (%g m) wide' % walker)
                rec.setdefault('skeleton_tried', []).append(srec)
    if w_m is None or not w_m > 0:
        w_m, evidence, n = float(P['way_width_ref_m']), EVIDENCE_FALLBACK, 0
        rec['rule'] = 'fallback: no ways at all; w = way_width_ref_m'
    unit, k = unit_of(w_m, P)
    rec.update({'way_width_m': round(w_m, 3), 'unit_m': unit, 'k': k, 'evidence': evidence, 'ways_measured': n})
    return rec
