"""1.6.0 (D.2, D.3): the plan-view glyphs of the landmarks whose role is not building, drawn by the engine's own
vector code (no icon files), like the symbols of a floor plan. A glyph is drawn inside an oriented box (a footprint's
rectangle on the page) in the box's own frame: s along the side that faces the thing's front, t toward its front
(the back of a bed or a sofa away from the way it is reached by), both in [-1, 1] of the box INSET by a margin, so
that no glyph leaves its box. The glyph ids and their kind words are the pool of words.GLYPH_POOL; a kind without a
glyph keeps the plain box (the caller draws the box itself). A door is a swing arc at an opening (L1).
"""
import math

import numpy as np

INSET = 0.12          # the glyph's margin inside its box, a share of the box's shorter side
MIN_SIDE_PX = 10.0    # a box whose inset shorter side is under this many page px gets no glyph (too small to read)


class Frame:
    """The box's frame: centre, the axis toward the front (ev) and across it (eu), the inset half extents."""

    def __init__(self, corners, front=None):
        c = np.asarray(corners, float)[:4]
        self.c = c.mean(0)
        e1, e2 = c[1] - c[0], c[2] - c[1]
        l1, l2 = float(np.hypot(*e1)), float(np.hypot(*e2))
        a1 = e1 / max(l1, 1e-9)
        a2 = e2 / max(l2, 1e-9)
        cands = [(a1, l1, a2, l2), (-a1, l1, a2, l2), (a2, l2, a1, l1), (-a2, l2, a1, l1)]
        if front is not None and float(np.hypot(*(np.asarray(front, float) - self.c))) > 1e-6:
            f = np.asarray(front, float) - self.c
            f = f / float(np.hypot(*f))
            k = max(range(4), key=lambda i: (round(float(cands[i][0] @ f), 9), -i))
            ev, lv, eu, lu = cands[k]
        else:
            # no front: the glyph faces down-page across the box's longer side
            short = (a1, l1, a2, l2) if l1 <= l2 else (a2, l2, a1, l1)
            ev, lv, eu, lu = short if short[0][1] >= 0 else (-short[0], short[1], short[2], short[3])
        m = INSET * min(l1, l2)
        self.ev, self.eu = ev, np.array([-ev[1], ev[0]])
        self.hu, self.hv = max(lu / 2.0 - m, 0.0), max(lv / 2.0 - m, 0.0)
        self.ok = 2.0 * min(self.hu, self.hv) >= MIN_SIDE_PX

    def p(self, s, t):
        return tuple((self.c + s * self.hu * self.eu + t * self.hv * self.ev).tolist())

    def lw(self):
        return int(np.clip(0.06 * min(self.hu, self.hv), 2, 5))


def _rect(d, F, s0, t0, s1, t1, ink, lw, fill=None):
    pts = [F.p(s0, t0), F.p(s1, t0), F.p(s1, t1), F.p(s0, t1)]
    if fill is not None:
        d.polygon(pts, fill=fill)
    d.line(pts + [pts[0]], fill=ink, width=lw, joint='curve')


def _ell(d, F, sc, tc, rs, rt, ink, lw, fill=None, n=28):
    th = np.linspace(0, 2 * math.pi, n, endpoint=False)
    pts = [F.p(sc + rs * math.cos(a), tc + rt * math.sin(a)) for a in th]
    if fill is not None:
        d.polygon(pts, fill=fill)
    d.line(pts + [pts[0]], fill=ink, width=lw, joint='curve')


def _line(d, F, s0, t0, s1, t1, ink, lw):
    d.line([F.p(s0, t0), F.p(s1, t1)], fill=ink, width=lw)


def _round_r(F, frac=0.5):
    """Radii (in s, t units) of a circle of frac x the shorter half extent."""
    r = frac * min(F.hu, F.hv)
    return r / max(F.hu, 1e-9), r / max(F.hv, 1e-9)


def _bed(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    two = F.hu >= 1.25 * F.hv
    if two:
        _rect(d, F, -0.88, -0.9, -0.08, -0.62, ink, lw)
        _rect(d, F, 0.08, -0.9, 0.88, -0.62, ink, lw)
    else:
        _rect(d, F, -0.8, -0.9, 0.8, -0.62, ink, lw)
    _line(d, F, -1, -0.42, 1, -0.42, ink, lw)


def _sofa(d, F, ink, lw, seats=None):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _line(d, F, -1, -0.45, 1, -0.45, ink, lw)            # the back
    _line(d, F, -0.72, -0.45, -0.72, 1, ink, lw)         # the arms
    _line(d, F, 0.72, -0.45, 0.72, 1, ink, lw)
    n = seats or (3 if F.hu >= 2.2 * F.hv else 2)
    for k in range(1, n):
        s = -0.72 + 1.44 * k / n
        _line(d, F, s, -0.45, s, 1, ink, max(1, lw - 1))


def _armchair(d, F, ink, lw):
    _sofa(d, F, ink, lw, seats=1)


def _table(d, F, ink, lw):
    if max(F.hu, F.hv) <= 1.3 * min(F.hu, F.hv):
        rs, rt = _round_r(F, 0.58)
        _ell(d, F, 0, 0, rs, rt, ink, lw)
        cs, ct = _round_r(F, 0.17)
        for s, t in ((0, -1 + ct), (0, 1 - ct), (-1 + cs, 0), (1 - cs, 0)):
            _rect(d, F, s - cs, t - ct, s + cs, t + ct, ink, max(1, lw - 1))
    else:
        _rect(d, F, -0.8, -0.55, 0.8, 0.55, ink, lw)
        cs, ct = 0.14, 0.17
        n = 3 if F.hu >= 2.0 * F.hv else 2
        for k in range(n):
            s = -0.8 + 1.6 * (k + 0.5) / n
            for t in (-1 + ct, 1 - ct):
                _rect(d, F, s - cs, t - ct, s + cs, t + ct, ink, max(1, lw - 1))


def _chair(d, F, ink, lw):
    _rect(d, F, -0.8, -0.55, 0.8, 1, ink, lw)
    _rect(d, F, -0.8, -1, 0.8, -0.7, ink, lw)


def _desk(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 0.45, ink, lw)
    _line(d, F, -0.45, -0.75, 0.45, -0.75, ink, lw)       # a screen at the back
    rs, rt = _round_r(F, 0.3)
    _ell(d, F, 0, 0.98 - rt, min(rs, 0.3), min(rt, 0.5), ink, max(1, lw - 1))   # the chair at the front


def _shelf(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    n = 4 if F.hu >= 3 * F.hv else 3
    for k in range(1, n):
        s = -1 + 2.0 * k / n
        _line(d, F, s, -1, s, 1, ink, max(1, lw - 1))
    _line(d, F, -1, 0.0, 1, 0.0, ink, max(1, lw - 1))


def _cabinet(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _line(d, F, -1, 0.62, 1, 0.62, ink, lw)               # the doors' face
    _line(d, F, 0, 0.62, 0, 1, ink, max(1, lw - 1))       # two doors
    for s in (-0.15, 0.15):
        _line(d, F, s, 0.38, s, 0.52, ink, lw)            # handles


def _refrigerator(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _line(d, F, -1, 0.7, 1, 0.7, ink, lw)                 # the door
    _line(d, F, 0.55, 0.85, 0.85, 0.85, ink, lw + 1)      # its handle
    _line(d, F, -0.2, -1, -0.2, 0.7, ink, max(1, lw - 1))  # freezer and fridge


def _oven(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _rect(d, F, -0.8, -0.6, 0.3, 0.6, ink, max(1, lw - 1))   # the window or the hob
    rs, rt = _round_r(F, 0.22)
    _ell(d, F, 0.65, -0.3, rs, rt, ink, max(1, lw - 1))      # dials
    _ell(d, F, 0.65, 0.35, rs, rt, ink, max(1, lw - 1))


def _sink(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _ell(d, F, 0, 0.15, 0.7, 0.6, ink, lw)
    rs, rt = _round_r(F, 0.08)
    _ell(d, F, 0, -0.75, rs, rt, ink, lw, fill=ink)


def _toilet(d, F, ink, lw):
    _rect(d, F, -0.8, -1, 0.8, -0.55, ink, lw)            # the tank
    _ell(d, F, 0, 0.25, 0.65, 0.72, ink, lw)              # the bowl


def _bath(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _ell(d, F, 0, 0, 0.82, 0.72, ink, lw)
    rs, rt = _round_r(F, 0.07)
    _ell(d, F, -0.65, 0, rs, rt, ink, lw, fill=ink)


def _washer(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    rs, rt = _round_r(F, 0.62)
    _ell(d, F, 0, 0.05, rs, rt, ink, lw)
    rs2, rt2 = _round_r(F, 0.4)
    _ell(d, F, 0, 0.05, rs2, rt2, ink, max(1, lw - 1))


def _tv(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _line(d, F, -0.85, 0.45, 0.85, 0.45, ink, lw + 1)     # the screen, facing the front


def _piano(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, 1, ink, lw)
    _line(d, F, -1, 0.45, 1, 0.45, ink, lw)
    n = 9
    for k in range(1, n):
        s = -1 + 2.0 * k / n
        _line(d, F, s, 0.45, s, 1, ink, max(1, lw - 1))


def _plant(d, F, ink, lw):
    rs, rt = _round_r(F, 0.85)
    _ell(d, F, 0, 0, rs, rt, ink, lw)
    for a in range(0, 360, 60):
        x, y = math.cos(math.radians(a)), math.sin(math.radians(a))
        _line(d, F, 0.15 * x * rs, 0.15 * y * rt, 0.8 * x * rs, 0.8 * y * rt, ink, max(1, lw - 1))


def _lamp(d, F, ink, lw):
    rs, rt = _round_r(F, 0.6)
    _ell(d, F, 0, 0, rs, rt, ink, lw)
    k = 0.42
    _line(d, F, -k * rs * 1.4, -k * rt * 1.4, k * rs * 1.4, k * rt * 1.4, ink, lw)
    _line(d, F, -k * rs * 1.4, k * rt * 1.4, k * rs * 1.4, -k * rt * 1.4, ink, lw)


def _picture(d, F, ink, lw):
    _rect(d, F, -1, -1, 1, -0.35, ink, lw)                # a thin board on the wall side


DRAW = {'bed': _bed, 'sofa': _sofa, 'armchair': _armchair, 'table': _table, 'chair': _chair, 'desk': _desk,
        'shelf': _shelf, 'cabinet': _cabinet, 'refrigerator': _refrigerator, 'oven': _oven, 'sink': _sink,
        'toilet': _toilet, 'bath': _bath, 'washer': _washer, 'tv': _tv, 'piano': _piano, 'plant': _plant,
        'lamp': _lamp, 'picture': _picture}


def draw_glyph(d, corners, gid, ink, front=None):
    """Draw glyph gid inside the oriented box `corners` (4 page points), its front toward `front` (a page point or
    None). Returns True when drawn (a glyph of the pool and a box large enough), else False."""
    fn = DRAW.get(gid)
    if fn is None:
        return False
    F = Frame(corners, front)
    if not F.ok:
        return False
    fn(d, F, ink, F.lw())
    return True


def door_swing(hinge, jamb, leaf_dir, n=16):
    """A door's swing in page px: the leaf from the hinge along leaf_dir (unit, perpendicular to the opening) with the
    opening's width, and the quarter arc from the leaf's end to the other jamb. Returns (leaf [2 pts], arc [n pts])."""
    h = np.asarray(hinge, float)
    j = np.asarray(jamb, float)
    r = float(np.hypot(*(j - h)))
    a0 = math.atan2(leaf_dir[1], leaf_dir[0])
    a1 = math.atan2(j[1] - h[1], j[0] - h[0])
    da = (a1 - a0 + math.pi) % (2 * math.pi) - math.pi
    arc = [tuple((h + r * np.array([math.cos(a0 + da * k / (n - 1)), math.sin(a0 + da * k / (n - 1))])).tolist())
           for k in range(n)]
    return [tuple(h.tolist()), arc[0]], arc
