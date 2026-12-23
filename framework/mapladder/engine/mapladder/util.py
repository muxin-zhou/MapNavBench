"""Small shared helpers: hashing, deterministic writers, geometry."""
import hashlib
import io
import json
import math
import os
import re
import time
import zipfile

import numpy as np

FIXED_ZIP_TIME = (1980, 1, 1, 0, 0, 0)
FIXED_PDF_TIME = time.struct_time((2000, 1, 1, 0, 0, 0, 5, 1, 0))


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, 'rb') as f:
        for chunk in iter(lambda: f.read(1 << 20), b''):
            h.update(chunk)
    return h.hexdigest()


ENGINE_OPEN, ENGINE_CLOSE = '<!-- engine -->', '<!-- /engine -->'
ENGINE_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


_IDENTITY = []


def engine_identity():
    """The engine's version (computed once per run)."""
    if not _IDENTITY:
        _IDENTITY.append(_engine_identity())
    return dict(_IDENTITY[0])


def _engine_identity():
    """The engine's version (engine/VERSION) and the sha256 of its code: every .py file under engine/, in sorted order
    of their paths, hashed as "<path>\0<sha256 of the file>\n" lines."""
    try:
        with open(os.path.join(ENGINE_ROOT, 'VERSION'), encoding='utf-8') as f:
            version = f.read().strip()
    except OSError:
        version = None
    files = []
    for r, ds, fs in os.walk(ENGINE_ROOT):
        ds[:] = sorted(d for d in ds if not d.startswith('.') and d != '__pycache__')
        files += [os.path.relpath(os.path.join(r, f), ENGINE_ROOT) for f in fs if f.endswith('.py')]
    h = hashlib.sha256()
    for rel in sorted(p.replace(os.sep, '/') for p in files):
        h.update(('%s\0%s\n' % (rel, sha256_file(os.path.join(ENGINE_ROOT, rel)))).encode())
    return {'version': version, 'code_sha256': h.hexdigest(), 'files': len(files)}


_ABS_PATH = re.compile(r'(?<![\w.~-])(?:/[^\s/;,:"\'()\[\]{}<>|]+){2,}')


def local_paths(text, *roots):
    """`text` with every absolute path written relative to the first of `roots` that holds it, else as its bare file
    name: no record names a local absolute path (an input's free text, a traceback, the working folder)."""
    if not isinstance(text, str):
        return text

    def one(m):
        p = m.group(0)
        for r in roots:
            rel = os.path.relpath(p, r)
            if rel != os.pardir and not rel.startswith(os.pardir + os.sep):
                return rel
        return os.path.basename(p.rstrip('/')) or p
    return _ABS_PATH.sub(one, text)


def write_engine_part(path, text):
    """Write the engine's part of a record between the engine markers, keeping everything outside them (3.7, H): a
    file without the markers keeps its text and gets the engine part appended."""
    body = '%s\n%s\n%s' % (ENGINE_OPEN, text.rstrip('\n'), ENGINE_CLOSE)
    old = None
    if os.path.isfile(path):
        with open(path, encoding='utf-8') as f:
            old = f.read()
    if not old:
        new = body + '\n'
    elif ENGINE_OPEN in old and ENGINE_CLOSE in old.split(ENGINE_OPEN, 1)[1]:
        head, rest = old.split(ENGINE_OPEN, 1)
        new = head + body + rest.split(ENGINE_CLOSE, 1)[1]
    else:
        new = old.rstrip('\n') + '\n\n' + body + '\n'
    write_text(path, new)


class Exact(float):
    """A float written at full precision (repr) by write_json, never rounded to 6 decimals: the inverse scale of a
    published similarity (6.2), so that s * s_inv = 1 to the last bit for the scorer's cross-check."""


def exact_inverse(s):
    """1 / s as the published file states s (rounded to 6 decimals by write_json), at full precision."""
    return Exact(1.0 / round(float(s), 6))


def _clean(o):
    """Make an object JSON-safe and deterministic (numpy scalars, tuples, non-finite floats)."""
    if isinstance(o, Exact):
        return float(o)
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if isinstance(o, np.ndarray):
        return _clean(o.tolist())
    if isinstance(o, (np.integer,)):
        return int(o)
    if isinstance(o, (np.floating, float)):
        v = float(o)
        if not math.isfinite(v):
            return None
        return round(v, 6)
    if isinstance(o, (np.bool_,)):
        return bool(o)
    return o


def dumps(obj, indent=1):
    return json.dumps(_clean(obj), indent=indent, ensure_ascii=False)


def write_json(path, obj, indent=1):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    data = dumps(obj, indent).encode('utf-8')
    with open(path, 'wb') as f:
        f.write(data)
    return data


def write_text(path, text):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, 'w', encoding='utf-8') as f:
        f.write(text)


def write_npz(path, **arrays):
    """np.savez with fixed zip timestamps, so that two runs give identical bytes."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, 'w', compression=zipfile.ZIP_DEFLATED) as zf:
        for name in sorted(arrays):
            buf = io.BytesIO()
            np.lib.format.write_array(buf, np.ascontiguousarray(arrays[name]), allow_pickle=False)
            zi = zipfile.ZipInfo(name + '.npy', date_time=FIXED_ZIP_TIME)
            zi.compress_type = zipfile.ZIP_DEFLATED
            zi.external_attr = 0o644 << 16
            zf.writestr(zi, buf.getvalue())


def save_png(img, path):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.save(path, format='PNG', optimize=False, compress_level=3)


def save_pdf(img, path, title):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    img.convert('RGB').save(path, format='PDF', resolution=150.0, title=title, author='mapladder',
                            creator='mapladder', producer='mapladder', creationDate=FIXED_PDF_TIME,
                            modDate=FIXED_PDF_TIME)


# ----------------------------------------------------------------------------------------------
# geometry


def box_corners(cx, cy, ex, ey, yaw_deg):
    """Corners of a box centred at (cx, cy) with half extents ex, ey, the yaw turning +x toward +y."""
    a = math.radians(yaw_deg)
    c, s = math.cos(a), math.sin(a)
    pts = []
    for sx, sy in ((1, 1), (-1, 1), (-1, -1), (1, -1)):
        dx, dy = sx * ex, sy * ey
        pts.append((cx + c * dx - s * dy, cy + s * dx + c * dy))
    return pts


def cells(m, mpp):
    """A length in metres as a whole number of capture pixels (at least 1): the cell of a coarse raster."""
    return max(1, int(round(m / mpp)))


def polyline_length(pts):
    p = np.asarray(pts, float)
    if len(p) < 2:
        return 0.0
    return float(np.sum(np.hypot(*(p[1:] - p[:-1]).T)))


def common_prefix(pls, atol=1e-6):
    """The number of leading points that every polyline of pls shares (equal within atol)."""
    n = min(len(p) for p in pls)
    k = 0
    while k < n and all(np.allclose(p[k], pls[0][k], atol=atol) for p in pls[1:]):
        k += 1
    return k


def point_along(pts, d):
    """The point at arc length d along a polyline (its last point when the polyline is shorter)."""
    p = np.asarray(pts, float)
    if len(p) < 2:
        return p[0].copy()
    seg = np.hypot(*(p[1:] - p[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    t = min(d, cum[-1])
    return np.array([np.interp(t, cum, p[:, 0]), np.interp(t, cum, p[:, 1])])


def resample_polyline(pts, step):
    p = np.asarray(pts, float)
    if len(p) < 2:
        return p
    seg = np.hypot(*(p[1:] - p[:-1]).T)
    cum = np.concatenate([[0], np.cumsum(seg)])
    L = cum[-1]
    if L <= 0:
        return p[:1]
    n = max(2, int(math.ceil(L / step)) + 1)
    t = np.linspace(0, L, n)
    x = np.interp(t, cum, p[:, 0])
    y = np.interp(t, cum, p[:, 1])
    return np.stack([x, y], 1)


def douglas_peucker(pts, tol):
    p = np.asarray(pts, float)
    if len(p) <= 2:
        return p
    keep = np.zeros(len(p), bool)
    keep[0] = keep[-1] = True
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = p[i], p[j]
        ab = b - a
        L = math.hypot(*ab)
        seg = p[i + 1:j]
        if L < 1e-12:
            d = np.hypot(*(seg - a).T)
        else:
            d = np.abs(ab[0] * (seg[:, 1] - a[1]) - ab[1] * (seg[:, 0] - a[0])) / L
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep[m] = True
            stack.append((i, m))
            stack.append((m, j))
    return p[keep]


def corner_indices(pts, tol):
    """The corners of a polyline kept by Douglas-Peucker at tolerance tol, with the distance to the SEGMENT between the
    kept ends (so that a hairpin, whose far end lies along its chord's line, keeps its turn): sorted indices, the two
    ends included."""
    p = np.asarray(pts, float)
    keep = {0, len(p) - 1}
    stack = [(0, len(p) - 1)]
    while stack:
        i, j = stack.pop()
        if j <= i + 1:
            continue
        a, b = p[i], p[j]
        ab = b - a
        L2 = float(np.dot(ab, ab))
        seg = p[i + 1:j]
        if L2 < 1e-12:
            d = np.hypot(*(seg - a).T)
        else:
            t = np.clip(((seg - a) @ ab) / L2, 0.0, 1.0)
            d = np.hypot(*(seg - (a + t[:, None] * ab)).T)
        k = int(np.argmax(d))
        if d[k] > tol:
            m = i + 1 + k
            keep.add(m)
            stack.append((i, m))
            stack.append((m, j))
    return sorted(keep)


def turn_deg(a, b, c):
    """The turn at b of the polyline a-b-c, in degrees (0: straight on)."""
    u = np.asarray(b, float) - np.asarray(a, float)
    w = np.asarray(c, float) - np.asarray(b, float)
    nu, nw = math.hypot(*u), math.hypot(*w)
    if nu < 1e-9 or nw < 1e-9:
        return 0.0
    return math.degrees(math.acos(max(-1.0, min(1.0, float(np.dot(u, w)) / (nu * nw)))))


def real_turns(pts, min_deg, max_n, tol, min_stretch=0.0):
    """4.3 BENDS: the vertices where a polyline really turns: simplified by Douglas-Peucker at tol (distance to the
    segment), then, while a kept vertex turns by less than min_deg, joins a stretch (along the polyline, to its kept
    neighbour) shorter than min_stretch, or more than max_n are kept, the vertex with the smallest turn among those
    (all of them when only the count is over) is removed (each turn measured between its kept neighbours; ties: the
    later vertex), so that at most max_n of the largest turns stay. Returns [(index into pts, turn in degrees)] in
    order along the polyline."""
    p = np.asarray(pts, float)
    if len(p) < 3:
        return []
    cum = np.concatenate([[0], np.cumsum(np.hypot(*(p[1:] - p[:-1]).T))])
    keep = corner_indices(p, tol)
    while len(keep) > 2:
        turns = [turn_deg(p[keep[j - 1]], p[keep[j]], p[keep[j + 1]]) for j in range(1, len(keep) - 1)]
        bad = [i for i in range(len(turns)) if turns[i] < min_deg or
               min(cum[keep[i + 1]] - cum[keep[i]], cum[keep[i + 2]] - cum[keep[i + 1]]) < min_stretch]
        if not bad and len(turns) <= max_n:
            break
        j = min(bad or range(len(turns)), key=lambda i: (turns[i], -keep[i + 1]))
        del keep[j + 1]
    return [(keep[j], turn_deg(p[keep[j - 1]], p[keep[j]], p[keep[j + 1]])) for j in range(1, len(keep) - 1)]


def catmull_rom(pts, step):
    """A smooth curve through the points (centripetal Catmull-Rom, the end tangents by reflection), sampled about
    every `step` along each span; the points themselves are on it. Returns (curve, index of each point in the
    curve)."""
    P = np.asarray(pts, float)
    if len(P) < 3:
        out = resample_polyline(P, step) if len(P) == 2 else P.copy()
        return out, [0, len(out) - 1][:len(P)]
    ext = np.vstack([2 * P[0] - P[1], P, 2 * P[-1] - P[-2]])
    out, at = [P[0]], [0]
    for i in range(1, len(ext) - 2):
        p0, p1, p2, p3 = ext[i - 1], ext[i], ext[i + 1], ext[i + 2]

        def tj(ti, a, b):
            return ti + max(math.hypot(*(b - a)), 1e-6) ** 0.5
        t0 = 0.0
        t1 = tj(t0, p0, p1)
        t2 = tj(t1, p1, p2)
        t3 = tj(t2, p2, p3)
        n = max(2, int(math.ceil(math.hypot(*(p2 - p1)) / step)))
        for t in np.linspace(t1, t2, n + 1)[1:]:
            a1 = (t1 - t) / (t1 - t0) * p0 + (t - t0) / (t1 - t0) * p1
            a2 = (t2 - t) / (t2 - t1) * p1 + (t - t1) / (t2 - t1) * p2
            a3 = (t3 - t) / (t3 - t2) * p2 + (t - t2) / (t3 - t2) * p3
            b1 = (t2 - t) / (t2 - t0) * a1 + (t - t0) / (t2 - t0) * a2
            b2 = (t3 - t) / (t3 - t1) * a2 + (t - t1) / (t3 - t1) * a3
            out.append((t2 - t) / (t2 - t1) * b1 + (t - t1) / (t2 - t1) * b2)
        at.append(len(out) - 1)
    return np.array(out), at


def angle_wrap(a):
    return (a + 180.0) % 360.0 - 180.0
