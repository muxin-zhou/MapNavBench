"""PROMPT.md 1.2 item 9: validate an exported frame before hand-over.

- KERBS: the class raster and the RGB image agree at the kerbs within 2 px: in every direction a kerb runs, the RGB
  gradient profile across the class boundary between the carriageway and the classes beside it has a local maximum
  within 2 px of the boundary, and the shift of the class raster against the RGB fitted from those maxima over all
  directions is at most 2 px (kerb_check explains why a single global shift search is only a diagnostic).
- REGISTRATION: on boundaries that are one physical edge in both images (road paint, roof outlines) the RGB gradient
  peaks at zero shift within 1 px.
- BUILDING BOXES ON THEIR ROOFS: every building box (env_objects) mostly inside the frame lies on building pixels of
  the class raster (rendered with the RGB by the same camera), and the shift that best aligns all boxes with the
  building pixels is zero within 2 px.
- ROAD PAINT is its own class: a class of role road_line exists, covers pixels, and is lighter than the road.
  "untested" (passed null) when the frame has no pixel of a class of role road.
- NORTH UP: the boxes align best with the unflipped raster (not with its mirror images), and the rendered class
  raster agrees best, at zero shift and without flips, with an independent rasterisation of the stage's labelled
  meshes (OpenUSD, numpy) on the same grid (only the surfaces below the cut plane when the cut raster is kept, 1.2
  item 4). "untested" (passed null) when the frame has no pixel of a class of role road: without a carriageway the
  groups it compares (carriageway, sidewalk, open ground, building) cannot tell a mirror image apart.
- UNLABELLED share under 5 % of the non-void pixels (class 0 = labelless geometry); the void share (class `void`, no
  geometry, 1.3) is reported apart and never fails.
A check that could not be made reports passed null ("untested"); the export passes when no check fails.

    validate_export.py --out <inputs/area> --stage S [--log-dir DIR] [--capture-dir DIR]   (stand-alone, OpenUSD
    python; with a kept cut raster, the checks against the RGB read tags_uncut.png from the exporter's log folder)
"""
import argparse
import json
import math
import os
import sys
import time

import cv2
import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
try:
    import usd_raster as R  # noqa: E402
    import usd_scene as U  # noqa: E402
except ImportError:     # pip Isaac Sim: pxr only once Kit has started; main() starts it first (kit_boot.py)
    R = U = None

CARRIAGEWAY = ('road', 'road_line', 'parking')
BESIDE = ('sidewalk', 'open_ground', 'lawn')
GROUPS = {'road': 1, 'road_line': 1, 'parking': 1, 'sidewalk': 2, 'open_ground': 3, 'lawn': 3, 'building': 4}
MAX_SHIFT = 6
VALIDATOR_VERSION = '1.3'   # 1.1: kerbs by per-direction edge profiles (1.0: one global shift search); registration
#                             1.2: building boxes also judged without the flip search; per-box coverage reported
#                             1.3: road paint and north up untested without a road class; unlabelled share of the
#                                  non-void pixels, void share apart; the USD reference cut like the kept raster


def shifted(a, dx, dy, fill=0):
    """a shifted by (dx, dy) pixels (content moves right by dx, down by dy)."""
    out = np.full_like(a, fill)
    H, W = a.shape[:2]
    xs, xd = (slice(0, W - dx), slice(dx, W)) if dx >= 0 else (slice(-dx, W), slice(0, W + dx))
    ys, yd = (slice(0, H - dy), slice(dy, H)) if dy >= 0 else (slice(-dy, H), slice(0, H + dy))
    out[yd, xd] = a[ys, xs]
    return out


def rgb_gradient(rgb):
    g = cv2.GaussianBlur(cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32), (3, 3), 0)
    return np.hypot(cv2.Sobel(g, cv2.CV_32F, 1, 0), cv2.Sobel(g, cv2.CV_32F, 0, 1))


def kerb_check(tags, rgb, role_of, mag=None):
    """The class boundary between the carriageway and the classes beside it lies on an RGB edge, within 2 px, in every
    direction a kerb runs. Per kerb pixel (a carriageway pixel touching a beside pixel) the RGB gradient is sampled
    along the boundary normal (+ toward the beside class; the boundary itself is at +0.5 px). Per direction bin of 45
    degrees holding at least 5 % of the kerb pixels, the local maximum of the bin's mean profile nearest to the boundary
    is located (sub-pixel). A shift s of the class raster against the RGB image moves these peaks by s.n, in opposite
    directions on opposite kerbs, while a kerb's own build (gutter, kerb stone, edge line) moves them alike on every
    kerb: fitting peak_b - 0.5 = s.n_b + c over the bins separates the two. Pass: a peak within 2 px of the boundary in
    every bin and |s| <= 2 px. The plain search over global shifts is kept as a diagnostic only: edges parallel to a
    kerb (kerb stone, gutter, edge line) pull it away from zero when kerb directions are unevenly represented."""
    car = np.isin(tags, [k for k, v in role_of.items() if v in CARRIAGEWAY])
    bes = np.isin(tags, [k for k, v in role_of.items() if v in BESIDE])
    k3 = np.ones((3, 3), np.uint8)
    edge = car & cv2.dilate(bes.astype(np.uint8), k3).astype(bool)
    n = int(edge.sum())
    if n < 50:
        return {'kerb_pixels': n, 'passed': None, 'note': 'too few kerb pixels to test'}
    if mag is None:
        mag = rgb_gradient(rgb)
    H, W = tags.shape
    ys, xs = np.nonzero(edge)
    sm = cv2.GaussianBlur(car.astype(np.float32), (0, 0), 3)
    gx, gy = -cv2.Sobel(sm, cv2.CV_32F, 1, 0), -cv2.Sobel(sm, cv2.CV_32F, 0, 1)
    nx, ny = gx[ys, xs], gy[ys, xs]
    nn = np.hypot(nx, ny)
    ok = nn > 1e-6
    ys, xs, nx, ny = ys[ok], xs[ok], nx[ok] / nn[ok], ny[ok] / nn[ok]
    ang = (np.degrees(np.arctan2(ny, nx)) + 360.0) % 360.0
    offs = np.arange(-MAX_SHIFT, MAX_SHIFT + 1)
    bins, rows, rhs, wts = [], [], [], []
    for b0 in range(0, 360, 45):
        m = ((ang - b0 + 22.5) % 360.0) < 45.0
        cnt = int(m.sum())
        if cnt < max(100, 0.05 * len(ys)):
            continue
        prof = []
        for t in offs:
            yy = np.clip(np.round(ys[m] + t * ny[m]).astype(int), 0, H - 1)
            xx = np.clip(np.round(xs[m] + t * nx[m]).astype(int), 0, W - 1)
            prof.append(float(mag[yy, xx].mean()))
        prof = np.array(prof)
        peaks = [i for i in range(1, len(offs) - 1) if prof[i] >= prof[i - 1] and prof[i] >= prof[i + 1]
                 and -2 <= offs[i] <= 3 and prof[i] >= 1.25 * prof.min()]
        rec = {'normal_deg': b0, 'kerb_pixels': cnt, 'profile': [round(v, 1) for v in prof]}
        if peaks:
            i = min(peaks, key=lambda i: abs(offs[i] - 0.5))
            den = prof[i - 1] - 2 * prof[i] + prof[i + 1]
            sub = float(offs[i] + (0.5 * (prof[i - 1] - prof[i + 1]) / den if den < 0 else 0.0))
            rec.update({'edge_at_px': round(sub, 2), 'edge_gradient': round(float(prof[i]), 1),
                        'within_2px': bool(abs(sub - 0.5) <= 2.0)})
            nb = math.radians(b0)
            rows.append([math.cos(nb), math.sin(nb), 1.0])
            rhs.append(sub - 0.5)
            wts.append(math.sqrt(cnt))
        else:
            rec.update({'edge_at_px': None, 'within_2px': False})
        rec['strongest_at_px'] = int(offs[int(np.argmax(prof))])
        bins.append(rec)
    shift = None
    if rows:
        A = np.array(rows) * np.array(wts)[:, None]
        sol = np.linalg.lstsq(A, np.array(rhs) * np.array(wts), rcond=None)[0]
        shift = [round(float(sol[0]), 2), round(float(sol[1]), 2)]
        common = round(float(sol[2]), 2)
    # diagnostics: the plain global shift search and the share of kerb pixels with a strong RGB edge within 2 px
    prof2 = {}
    eys, exs = np.nonzero(edge)
    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
            yy, xx = eys + dy, exs + dx
            okk = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
            prof2[(dx, dy)] = float(mag[yy[okk], xx[okk]].mean())
    best = max(prof2.items(), key=lambda kv: kv[1])
    strong = mag >= np.percentile(mag, 80)
    near = cv2.dilate(strong.astype(np.uint8), np.ones((5, 5), np.uint8)).astype(bool)
    share = float(near[edge].mean())
    passed = bool(bins and all(b['within_2px'] for b in bins) and shift is not None and
                  math.hypot(*shift) <= 2.0)
    return {'kerb_pixels': n, 'direction_bins': bins, 'registration_shift_px': shift,
            'common_offset_px': common if rows else None,
            'share_with_strong_rgb_edge_within_2px': round(share, 3),
            'global_shift_search_diagnostic': {'best_shift_px': [best[0][0], best[0][1]],
                                               'gradient_at_best': round(best[1], 2),
                                               'gradient_at_zero': round(prof2[(0, 0)], 2)},
            'passed': passed}


def registration_check(tags, rgb, role_of, mag=None):
    """Boundaries that are one physical edge in both images (road paint against the carriageway, roof outlines):
    the RGB gradient sampled on them, searched over global shifts of up to 6 px, must peak at zero within 1 px."""
    if mag is None:
        mag = rgb_gradient(rgb)
    H, W = tags.shape
    k3 = np.ones((3, 3), np.uint8)
    out = {}
    for name, roles in (('road_paint', ('road_line',)), ('roofs', ('building',))):
        m = np.isin(tags, [k for k, v in role_of.items() if v in roles]).astype(np.uint8)
        e = cv2.dilate(m, k3) != cv2.erode(m, k3)
        ys, xs = np.nonzero(e)
        if len(ys) < 50:
            out[name] = {'boundary_pixels': int(len(ys)), 'passed': None}
            continue
        prof = {}
        for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
            for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
                yy, xx = ys + dy, xs + dx
                ok = (yy >= 0) & (yy < H) & (xx >= 0) & (xx < W)
                prof[(dx, dy)] = float(mag[yy[ok], xx[ok]].mean())
        best = max(prof.items(), key=lambda kv: kv[1])
        out[name] = {'boundary_pixels': int(len(ys)), 'best_shift_px': [best[0][0], best[0][1]],
                     'gradient_at_best': round(best[1], 2), 'gradient_at_zero': round(prof[(0, 0)], 2),
                     'passed': bool(max(abs(best[0][0]), abs(best[0][1])) <= 1)}
    res = [v['passed'] for v in out.values() if v['passed'] is not None]
    out['passed'] = bool(res and all(res)) if res else None
    return out


def box_px(o, mpp, x0, y1):
    cs = U_box(o)
    return np.stack([(cs[:, 0] - x0) / mpp - 0.5, (y1 - cs[:, 1]) / mpp - 0.5], 1)


def U_box(o):
    cx, cy, _ = o['bbox_centre']
    ex, ey, _ = o['bbox_extent']
    a = math.radians(o['bbox_rotation'][1])
    c, s = math.cos(a), math.sin(a)
    return np.array([(cx + c * sx * ex - s * sy * ey, cy + s * sx * ex + c * sy * ey)
                     for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1))])


def building_check(tags, objects, role_of, mpp, x0, y1):
    bid = [k for k, v in role_of.items() if v == 'building']
    bmask = np.isin(tags, bid).astype(np.uint8)
    H, W = tags.shape
    boxes = []
    for o in objects:
        if role_of.get(int(o['type_id'])) != 'building':
            continue
        P = box_px(o, mpp, x0, y1)
        m = np.zeros((H, W), np.uint8)
        cv2.fillPoly(m, [np.round(P * 16).astype(np.int32)], 1, lineType=cv2.LINE_8, shift=4)
        full = cv2.contourArea(P.astype(np.float32))
        if full <= 0 or m.sum() < 0.5 * full:
            continue        # less than half inside the frame
        boxes.append((o, m.astype(bool), P))
    if not boxes:
        return {'boxes': 0, 'passed': None, 'note': 'no building box at least half inside the frame'}

    def total(bm):
        return sum(float(bm[m].mean()) for _, m, _ in boxes) / len(boxes)

    prof = {}
    for dy in range(-MAX_SHIFT, MAX_SHIFT + 1):
        for dx in range(-MAX_SHIFT, MAX_SHIFT + 1):
            prof[(dx, dy)] = total(shifted(bmask, -dx, -dy).astype(bool))
    best = max(prof.items(), key=lambda kv: kv[1])
    flips = {'none': prof[(0, 0)], 'flip_up_down': total(bmask[::-1].astype(bool)),
             'flip_left_right': total(bmask[:, ::-1].astype(bool)), 'rot180': total(bmask[::-1, ::-1].astype(bool))}
    per = []
    for o, m, P in boxes:
        cov = float(bmask.astype(bool)[m].mean())
        c = np.round(P.mean(0)).astype(int)
        on = bool(0 <= c[1] < H and 0 <= c[0] < W and bmask[c[1], c[0]])
        per.append({'id': o['id'], 'name': o['name'], 'coverage': round(cov, 3), 'centre_on_building': on})
    low = [p for p in per if p['coverage'] < 0.4]
    off = math.hypot(*best[0])
    return {'boxes': len(boxes), 'best_shift_px': list(best[0]), 'mean_coverage_at_best': round(best[1], 3),
            'mean_coverage_at_zero': round(prof[(0, 0)], 3),
            'coverage_flips': {k: round(v, 3) for k, v in flips.items()},
            'boxes_under_40pct_coverage': low, 'median_coverage': round(float(np.median([p['coverage'] for p in per])), 3),
            'per_box': per,
            'passed_without_flip_search': bool(off <= 2.0 and not low),
            'passed': bool(off <= 2.0 and flips['none'] >= max(v for k, v in flips.items() if k != 'none') and
                           not low)}


def has_road(tags, role_of):
    return bool(np.isin(tags, [k for k, v in role_of.items() if v == 'road']).any())


def paint_check(tags, rgb, role_of):
    paint = [k for k, v in role_of.items() if v == 'road_line']
    road = [k for k, v in role_of.items() if v == 'road']
    lum = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY).astype(np.float32)
    pm = np.isin(tags, paint)
    rm = np.isin(tags, road)
    res = {'road_line_classes': paint, 'road_line_share': round(float(pm.mean()), 5)}
    if not rm.any():
        res.update({'passed': None, 'result': 'untested', 'note': 'the frame has no pixel of a class of role road'})
        return res
    if pm.any() and rm.any():
        res['luminance_paint'] = round(float(lum[pm].mean()), 1)
        res['luminance_road'] = round(float(lum[rm].mean()), 1)
    res['passed'] = bool(paint and pm.any() and rm.any() and res['luminance_paint'] > res['luminance_road'] + 15)
    return res


def usd_raster(stage_path, frame, mpp, ct, sem_type='class', log=print, zmax=None):
    """An independent class raster of the frame from the stage's labelled meshes (top surface at pixel centres);
    vegetation from its object boxes; grouped as carriageway / sidewalk / open ground / building. zmax (metres): the
    cut plane of a kept cut raster; triangles wholly above it are left out."""
    from pxr import Usd, UsdGeom
    x0, y0, x1, y1 = frame
    stage = Usd.Stage.Open(stage_path)
    mpu = UsdGeom.GetStageMetersPerUnit(stage)
    labelled, _ = U.scan_labels(stage, '/', sem_type)
    g = R.Grid(x0, y0, x1, y1, mpp)
    zb = R.ZBuffer(g, -1000.0)
    xf = UsdGeom.XformCache(Usd.TimeCode.Default())
    cache = UsdGeom.BBoxCache(Usd.TimeCode.Default(), ['default', 'render'], useExtentsHint=True)
    for prim, lab in labelled:
        role = U.g1_role(lab)
        grp = GROUPS.get(role, 9)
        if role == 'vegetation':
            continue
        r = cache.ComputeWorldBound(prim).ComputeAlignedRange()
        lo, hi = r.GetMin() * mpu, r.GetMax() * mpu
        if hi[0] < x0 or lo[0] > x1 or hi[1] < y0 or lo[1] > y1:
            continue
        for q in R.labelled_meshes(prim):
            T = R.clip_tris(R.mesh_triangles(q, xf, mpu), x0, y0, x1, y1, min_nz=0.02)
            if zmax is not None and len(T):
                T = T[T[:, :, 2].min(1) <= zmax]
            if len(T):
                P = g.to_px(T[..., :2])
                for s in range(0, len(T), 300000):
                    zb.tris(P[s:s + 300000], T[s:s + 300000, :, 2], grp)
    code, _ = zb.result(0)
    return code


def north_check(tags, ref, role_of):
    grp = np.zeros(tags.shape, np.uint8)
    for k, v in role_of.items():
        grp[tags == k] = GROUPS.get(v, 9)
    valid = (ref > 0) & (ref < 9)

    def agree(a):
        v = valid & (a > 0) & (a < 9)
        return float((a[v] == ref[v]).mean()) if v.any() else 0.0

    prof = {}
    for dy in range(-3, 4):
        for dx in range(-3, 4):
            prof[(dx, dy)] = agree(shifted(grp, -dx, -dy))
    best = max(prof.items(), key=lambda kv: kv[1])
    flips = {'none': prof[(0, 0)], 'flip_up_down': agree(grp[::-1]), 'flip_left_right': agree(grp[:, ::-1]),
             'rot180': agree(grp[::-1, ::-1])}
    return {'agreement_at_zero': round(prof[(0, 0)], 4), 'best_shift_px': list(best[0]),
            'agreement_at_best': round(best[1], 4), 'agreement_flips': {k: round(v, 4) for k, v in flips.items()},
            'passed': bool(max(abs(best[0][0]), abs(best[0][1])) <= 1 and
                           flips['none'] > max(v for k, v in flips.items() if k != 'none') + 0.1)}


def validate(a, facts, tags, rgb, ct, log=print, zmax=None, tags_rgb=None):
    """tags: the kept class raster; zmax: the cut plane (world metres) when that is the cut raster (1.2 item 4), else
    None; tags_rgb: the uncut class raster of the same camera when the cut one is kept. The checks against the RGB
    image (kerbs, registration, building boxes on their roofs, road paint) use the raster that the RGB shows (the
    uncut one: the RGB is never cut; the cut raster has the same grid and camera); north up and the unlabelled share
    use the kept raster."""
    t0 = time.time()
    role_of = {int(k): e['role'] for k, e in ct['classes'].items()}
    trgb = tags if tags_rgb is None else tags_rgb
    res = {'frame': [a.x0, a.y0, a.x1, a.y1], 'mpp': a.mpp, 'N': int(tags.shape[0]),
           'class_raster': 'cut at z %.3f m' % zmax if zmax is not None else 'uncut',
           'rgb_checks_on': 'the uncut class raster (the RGB is uncut)' if tags_rgb is not None else 'the kept raster'}
    mag = rgb_gradient(rgb)
    res['kerbs'] = kerb_check(trgb, rgb, role_of, mag)
    res['registration'] = registration_check(trgb, rgb, role_of, mag)
    res['building_boxes'] = building_check(trgb, facts['objects'], role_of, a.mpp, a.x0, a.y1)
    res['road_paint'] = paint_check(trgb, rgb, role_of)
    if has_road(tags, role_of):
        ref = usd_raster(a.stage, (a.x0, a.y0, a.x1, a.y1), a.mpp, ct, a.sem_type, log, zmax=zmax)
        res['north_up'] = north_check(tags, ref, role_of)
    else:
        res['north_up'] = {'passed': None, 'result': 'untested', 'note': 'the frame has no pixel of a class of role '
                           'road: the compared groups cannot tell a mirror image apart'}
    res['north_up']['image_axes'] = 'image right = world +X, image down = world -Y'
    vid = U.void_class_id(ct)
    void_ids = [] if vid is None else [vid]
    vm = np.isin(tags, void_ids)
    nv = ~vm
    unl = float((tags[nv] == 0).mean()) if nv.any() else 0.0
    res['unlabelled'] = {'share': round(unl, 5), 'share_of': 'the non-void pixels',
                         'share_of_frame': round(float((tags == 0).mean()), 5), 'passed': bool(unl < 0.05)}
    res['void'] = {'share': round(float(vm.mean()), 5), 'class_ids': void_ids,
                   'note': 'pixels where the camera meets no geometry (not part of the area); not a failure'}
    names = ('kerbs', 'registration', 'building_boxes', 'road_paint', 'north_up', 'unlabelled')
    checks = [res[k]['passed'] for k in names]
    for k in names:
        if res[k]['passed'] is None:
            res[k].setdefault('result', 'untested')
    res['passed'] = bool(all(c is not False for c in checks))
    res['validator'] = 'validate_export.py %s' % VALIDATOR_VERSION
    res['seconds'] = round(time.time() - t0, 1)
    log('validation (%s): %s; void share %.2f %%' % (VALIDATOR_VERSION, ', '.join(
        '%s %s' % (k, 'untested' if c is None else c) for k, c in zip(names, checks)), 100 * res['void']['share']))
    return res


def main():
    global R, U
    app = None
    if R is None:
        import kit_boot
        app = kit_boot.ensure_pxr()
        import usd_raster as R
        import usd_scene as U
    try:
        return _main()
    finally:
        if app is not None:
            app.close()


def _main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--out', required=True)
    ap.add_argument('--stage', required=True)
    ap.add_argument('--log-dir', default=None, help='where to write validation.json')
    ap.add_argument('--capture-dir', default=None,
                    help='the exporter\'s log folder (capture.json, tags_uncut.png) when the cut raster was kept; '
                         'default: --log-dir')
    ap.add_argument('--sem-type', default='class')
    a = ap.parse_args()
    meta = json.load(open(os.path.join(a.out, 'topdown_meta.json')))
    ct = json.load(open(os.path.join(a.out, 'class_table.json')))
    objs = json.load(open(os.path.join(a.out, 'env_objects.json')))['objects']
    tags = cv2.imread(os.path.join(a.out, 'topdown_tags.png'), cv2.IMREAD_UNCHANGED)
    rgb = cv2.cvtColor(cv2.imread(os.path.join(a.out, 'topdown_rgb.png')), cv2.COLOR_BGR2RGB)
    a.x0, a.y0, a.x1, a.y1, a.mpp = (float(meta[k]) for k in ('x0', 'y0', 'x1', 'y1', 'metres_per_pixel'))
    zmax, tags_rgb = None, None
    if 'cut_height_m' in meta:   # the cut raster is kept: the cut plane from capture.json (else the ground height +
        g = meta.get('ground_z', meta.get('ground_z_median'))   # cut_height_m), the uncut raster from the log folder
        zmax = float(g) + float(meta['cut_height_m']) if g is not None else None
        for d in [x for x in (a.capture_dir, a.log_dir) if x]:
            cj, tu = os.path.join(d, 'capture.json'), os.path.join(d, 'tags_uncut.png')
            if os.path.isfile(cj) and zmax is not None:
                zmax = json.load(open(cj)).get('cut', {}).get('cut_plane_z_m', zmax)
            if os.path.isfile(tu) and tags_rgb is None:
                tags_rgb = cv2.imread(tu, cv2.IMREAD_UNCHANGED)
    res = validate(a, {'objects': objs}, tags, rgb, ct, zmax=zmax, tags_rgb=tags_rgb)
    s = json.dumps(res, indent=1)
    if a.log_dir:
        os.makedirs(a.log_dir, exist_ok=True)
        open(os.path.join(a.log_dir, 'validation.json'), 'w').write(s + '\n')
    print(s)


if __name__ == '__main__':
    main()
