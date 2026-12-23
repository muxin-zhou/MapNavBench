"""Rendering toolkit: text, label placement, the stroke engine (D.6), paper and ink layers."""
import math

import cv2
import numpy as np
from PIL import Image, ImageDraw
from shapely.geometry import Polygon, LineString
from shapely.strtree import STRtree


# ------------------------------------------------------------------------------------------------
# text


def text_ink_box(font, text, stroke=0):
    b = font.getbbox(text, stroke_width=stroke)
    return b  # (x0, y0, x1, y1) relative to the drawing origin (anchor 'la')


def text_size(font, text, stroke=0):
    b = text_ink_box(font, text, stroke)
    return b[2] - b[0], b[3] - b[1]


def render_text(text, font, fill, stroke=0, stroke_fill=None, angle=0.0, pad=4):
    """Text as an RGBA image (rotated by angle degrees counter-clockwise) and the offset of its centre."""
    b = font.getbbox(text, stroke_width=stroke)
    w, h = b[2] - b[0] + 2 * pad, b[3] - b[1] + 2 * pad
    im = Image.new('RGBA', (int(w), int(h)), (0, 0, 0, 0))
    d = ImageDraw.Draw(im)
    d.text((pad - b[0], pad - b[1]), text, font=font, fill=fill, stroke_width=stroke,
           stroke_fill=stroke_fill)
    if abs(angle) > 1e-3:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
    return im


def render_lines(lines, font, fill, stroke=0, stroke_fill=None, angle=0.0, line_h=None, pad=4):
    """One or more centred lines as one RGBA image, rotated by angle degrees counter-clockwise as a whole."""
    if len(lines) == 1:
        return render_text(lines[0], font, fill, stroke=stroke, stroke_fill=stroke_fill, angle=angle, pad=pad)
    ims = [render_text(l, font, fill, stroke=stroke, stroke_fill=stroke_fill, pad=pad) for l in lines]
    lh = line_h or max(i.size[1] for i in ims)
    W = max(i.size[0] for i in ims)
    H = int(round(lh * (len(ims) - 1) + ims[-1].size[1]))
    im = Image.new('RGBA', (W, H), (0, 0, 0, 0))
    for k, li in enumerate(ims):
        cy = ims[0].size[1] / 2.0 + k * lh
        im.alpha_composite(li, (int(round((W - li.size[0]) / 2.0)), int(round(cy - li.size[1] / 2.0))))
    if abs(angle) > 1e-3:
        im = im.rotate(angle, resample=Image.BICUBIC, expand=True)
    return im


def paste_centered(base, im, centre):
    cx, cy = centre
    x = int(round(cx - im.size[0] / 2.0))
    y = int(round(cy - im.size[1] / 2.0))
    base.alpha_composite(im, (max(0, x), max(0, y)), (max(0, -x), max(0, -y)))
    return (x, y, x + im.size[0], y + im.size[1])


def rot_box(cx, cy, w, h, angle_deg):
    a = math.radians(angle_deg)
    c, s = math.cos(a), math.sin(a)
    pts = []
    for dx, dy in ((-w / 2, -h / 2), (w / 2, -h / 2), (w / 2, h / 2), (-w / 2, h / 2)):
        pts.append((cx + c * dx + s * dy, cy - s * dx + c * dy))
    return Polygon(pts)


# ------------------------------------------------------------------------------------------------
# label placement


class Occupancy:
    """Hard and soft obstacles as shapely geometries with an STR-tree, rebuilt lazily."""

    def __init__(self):
        self.hard = []
        self.hard_tags = []
        self.soft = []
        self._th = None
        self._ts = None

    def add_hard(self, geom, tag=None):
        if geom is None or geom.is_empty:
            return
        self.hard.append(geom)
        self.hard_tags.append(tag)
        self._th = None

    def add_soft(self, geom):
        if geom is None or geom.is_empty:
            return
        self.soft.append(geom)
        self._ts = None

    def hits(self, geom, ignore=()):
        if not self.hard:
            return []
        if self._th is None:
            self._th = STRtree(self.hard)
        idx = self._th.query(geom, predicate='intersects')
        return [int(i) for i in idx if self.hard_tags[int(i)] not in ignore]

    def without(self, drop_tags=()):
        """A copy without the hard obstacles whose tag is in drop_tags (the soft ones kept)."""
        o = Occupancy()
        for g, t in zip(self.hard, self.hard_tags):
            if t not in drop_tags:
                o.add_hard(g, t)
        o.soft = list(self.soft)
        return o

    def assign(self, other):
        """Take over another occupancy's obstacles (after make_room)."""
        self.hard, self.hard_tags, self.soft = list(other.hard), list(other.hard_tags), list(other.soft)
        self._th = self._ts = None

    def soft_cost(self, geom):
        if not self.soft:
            return 0.0
        if self._ts is None:
            self._ts = STRtree(self.soft)
        idx = self._ts.query(geom, predicate='intersects')
        return float(sum(self.soft[int(i)].intersection(geom).length + self.soft[int(i)].intersection(geom).area
                         for i in idx))


def place_box(occ, target, w, h, body, word_h, others=(), own_tag=None, on_target=False, max_mult=3.0,
              angle=0.0, prefer=None, ignore=(), step=None, soft_weight=1.0, accept=None):
    """The nearest free box (w x h, rotated by angle) beside (or on) its target, by the attachment rule: within
    max_mult word heights of the target, nearer to it than to any other thing in `others`, never over a hard
    obstacle, and (when given) a box that accept(box) admits. Returns (polygon, centre) or (None, None)."""
    x0, y0, x1, y1 = body
    tb = target.bounds
    best = None
    step = step or max(6.0, word_h * 0.25)
    maxd = max_mult * word_h
    cands = []
    if on_target:
        # positions inside the target first, from its representative point outward
        rp = target.representative_point()
        for r in np.arange(0, max(tb[2] - tb[0], tb[3] - tb[1]) / 2 + 1, step * 2):
            for k in range(16 if r > 0 else 1):
                a = 2 * math.pi * k / 16
                cands.append((rp.x + r * math.cos(a), rp.y + r * math.sin(a), r))
    else:
        dirs = [(1, 0), (-1, 0), (0, -1), (0, 1), (1, -1), (-1, -1), (1, 1), (-1, 1)]
        if prefer:
            dirs = [prefer] + [d for d in dirs if d != prefer]
        for gap in np.arange(2.0, maxd + 1e-6, step):
            for dx, dy in dirs:
                # box beside the target's bounding box in direction (dx, dy)
                if dx > 0:
                    cx = tb[2] + gap + w / 2
                elif dx < 0:
                    cx = tb[0] - gap - w / 2
                else:
                    cx = 0.5 * (tb[0] + tb[2])
                if dy > 0:
                    cy = tb[3] + gap + h / 2
                elif dy < 0:
                    cy = tb[1] - gap - h / 2
                else:
                    cy = 0.5 * (tb[1] + tb[3])
                cands.append((cx, cy, gap))
                # slide along the side
                if dy == 0:
                    for sh in (-0.5, 0.5, -1.0, 1.0):
                        cands.append((cx, cy + sh * h, gap + abs(sh) * h * 0.5))
                if dx == 0:
                    for sh in (-0.25, 0.25, -0.5, 0.5):
                        cands.append((cx + sh * w, cy, gap + abs(sh) * w * 0.3))
        # positions along the target's own outline (diagonal or thin targets): the box just outside each point
        ring = target.buffer(0.5).exterior if target.geom_type == 'Polygon' else target.convex_hull.exterior
        per = ring.length
        nb = int(min(160, max(16, per / max(step * 2, 1))))
        cxy = np.array(target.centroid.coords[0])
        for i in range(nb):
            p0 = np.array(ring.interpolate(per * i / nb).coords[0])
            p1 = np.array(ring.interpolate(per * (i + 0.5) / nb).coords[0])
            t = p1 - p0
            nvec = np.array([t[1], -t[0]])
            if np.hypot(*nvec) < 1e-9:
                continue
            nvec /= np.hypot(*nvec)
            if np.dot(nvec, p0 - cxy) < 0:
                nvec = -nvec
            sup = abs(nvec[0]) * w / 2 + abs(nvec[1]) * h / 2
            for gap in np.arange(2.0, maxd + 1e-6, step * 2):
                c = p0 + nvec * (gap + sup)
                cands.append((c[0], c[1], gap + 0.5))
    for (cx, cy, d0) in cands:
        poly = rot_box(cx, cy, w, h, angle)
        bx = poly.bounds
        if bx[0] < x0 or bx[1] < y0 or bx[2] > x1 or bx[3] > y1:
            continue
        if occ.hits(poly, ignore=ignore):
            continue
        if accept is not None and not accept(poly):
            continue
        dist_t = poly.distance(target)
        if not on_target and dist_t > maxd:
            continue
        if on_target and not target.buffer(word_h * 0.5).contains(poly.centroid):
            continue
        ok = True
        for o in others:
            if o is target:
                continue
            if poly.distance(o) <= dist_t:
                ok = False
                break
        if not ok:
            continue
        cost = d0 + soft_weight * occ.soft_cost(poly) * 0.05
        if best is None or cost < best[0]:
            best = (cost, poly, (cx, cy))
    if best is None:
        return None, None
    return best[1], best[2]


def make_room(occ, placed, new_key, place_new, replace, order, tries=8):
    """Room for a name the checks require (a destination, a top-K landmark, the hub; engine rule, recorded) when it
    finds no free place: the names already placed may be nudged. `placed` maps a key to its label box, held in occ as
    a hard obstacle tagged ('label', key); place_new(occ) returns a result whose [0] is the new name's box, or None;
    replace(key, occ) does the same for a placed name, by its own rule and at its own size. The new name takes its
    best place among every obstacle but the names; the names its box covers are placed again around it, in `order`;
    when one of them finds no place, that box is barred and the next place is tried. Returns (result, {key: result},
    occupancy with every name in it) or (None, {}, None)."""
    keys = [k for k in order if k in placed]
    base = occ.without({('label', k) for k in keys})
    barred = []
    for _ in range(tries):
        trial = base.without(())
        for b in barred:
            trial.add_hard(b, 'barred')
        got = place_new(trial)
        if got is None:
            return None, {}, None
        box = got[0]
        blockers = [k for k in keys if placed[k].intersects(box)]
        trial = base.without(())
        for k in keys:
            if k not in blockers:
                trial.add_hard(placed[k], ('label', k))
        trial.add_hard(box, ('label', new_key))
        moved = {}
        for k in blockers:
            r = replace(k, trial)
            if r is None:
                break
            trial.add_hard(r[0], ('label', k))
            moved[k] = r
        else:
            return got, moved, trial
        barred.append(box)
    return None, {}, None


# ------------------------------------------------------------------------------------------------
# paper and ink


def paper(W, H, base, vignette, rng, fibres=True, noise=2.0):
    img = np.empty((H, W, 3), np.float32)
    img[:] = np.array(base, np.float32)
    n = rng.normal(0, noise, (H // 4 + 1, W // 4 + 1)).astype(np.float32)
    n = cv2.resize(n, (W, H), interpolation=cv2.INTER_LINEAR)
    img += n[..., None]
    if fibres:
        k = int(W * H / 9000)
        fib = np.zeros((H, W), np.uint8)
        xs = rng.uniform(0, W, k)
        ys = rng.uniform(0, H, k)
        ls = rng.uniform(8, 40, k)
        an = rng.uniform(0, math.pi, k)
        for x, y, l, a in zip(xs, ys, ls, an):
            dx, dy = math.cos(a) * l / 2, math.sin(a) * l / 2
            cv2.line(fib, (int(x - dx), int(y - dy)), (int(x + dx), int(y + dy)), 255, 1, cv2.LINE_AA)
        img -= (fib.astype(np.float32) / 255.0)[..., None] * 9.0
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
    r = np.hypot((xx - W / 2) / (W / 2), (yy - H / 2) / (H / 2)) / math.sqrt(2)
    img *= (1 - vignette * r ** 2)[..., None]
    return np.clip(img, 0, 255)


class Ink:
    """Coverage masks per (colour, alpha), composited over the paper at the end."""

    def __init__(self, W, H):
        self.W, self.H = W, H
        self.layers = {}
        self.order = []

    def mask(self, colour, alpha=1.0):
        key = (tuple(colour), round(alpha, 3))
        if key not in self.layers:
            self.layers[key] = np.zeros((self.H, self.W), np.uint8)
            self.order.append(key)
        return self.layers[key]

    def composite(self, img):
        out = img.astype(np.float32)
        for key in self.order:
            col, a = key
            m = self.layers[key].astype(np.float32) / 255.0 * a
            out = out * (1 - m[..., None]) + np.array(col, np.float32)[None, None, :] * m[..., None]
        return out


# 1.8.1 (clean round, the ink record): while set, (label raster, label): every stroke drawn also writes its label into
# the raster (the same segments and widths, no anti-aliasing), so that the drawing knows which item each inked pixel
# belongs to (sketch.render: the barriers and rooms of the map text's binding). It draws nothing on the page.
TEE = None


def draw_poly_stroke(mask, pts, widths):
    pts = np.asarray(pts, float)
    tee = TEE
    for i in range(len(pts) - 1):
        w = int(max(1, round(0.5 * (widths[i] + widths[i + 1]))))
        p, q = pts[i], pts[i + 1]
        cv2.line(mask, (int(round(p[0] * 4)), int(round(p[1] * 4))), (int(round(q[0] * 4)), int(round(q[1] * 4))),
                 255, w, cv2.LINE_AA, shift=2)
        if tee is not None:
            cv2.line(tee[0], (int(round(p[0] * 4)), int(round(p[1] * 4))),
                     (int(round(q[0] * 4)), int(round(q[1] * 4))), int(tee[1]), w, cv2.LINE_8, shift=2)


class StrokeEngine:
    """D.6: resampled every 5 px, displaced along the normal by two low-frequency sinusoids plus smoothed jitter,
    ramped at the ends, overshoot, pressure, double pass."""

    def __init__(self, rng, wobble_px, K, width, double=False):
        self.rng = rng
        self.A = wobble_px * K
        self.K = K
        self.width = width
        self.double = double

    def _displace(self, pts, amp_scale=1.0, closed=False):
        rng = self.rng
        pts = np.asarray(pts, float)
        seg = np.hypot(*(pts[1:] - pts[:-1]).T)
        L = float(seg.sum())
        if L < 1e-6:
            return pts
        n = max(2, int(L / 5.0) + 1)
        cum = np.concatenate([[0], np.cumsum(seg)])
        t = np.linspace(0, L, n)
        x = np.interp(t, cum, pts[:, 0])
        y = np.interp(t, cum, pts[:, 1])
        P = np.stack([x, y], 1)
        d = np.gradient(P, axis=0)
        nrm = np.stack([-d[:, 1], d[:, 0]], 1)
        nrm /= np.maximum(np.hypot(*nrm.T), 1e-9)[:, None]
        A = self.A * amp_scale
        if A > 0:
            l1 = rng.uniform(260, 620) * self.K / 1.8
            l2 = rng.uniform(90, 200) * self.K / 1.8
            ph1, ph2 = rng.uniform(0, 2 * math.pi, 2)
            off = 0.75 * A * np.sin(2 * math.pi * t / l1 + ph1) + 0.35 * A * np.sin(2 * math.pi * t / l2 + ph2)
            jit = rng.normal(0, 0.45 * A, n)
            k5 = min(5, n)          # a stroke shorter than the 5-sample smoothing window: smoothed over its length
            jit = np.convolve(jit, np.ones(k5) / k5, mode='same')
            off = off + jit
            if not closed:
                ramp = np.clip(np.minimum(t, L - t) / max(1e-6, min(60.0 * self.K / 1.8, L / 3)), 0, 1)
                off *= ramp
            P = P + nrm * off[:, None]
        return P

    def stroke(self, ink_mask, pts, closed=False, width=None, overshoot=True, amp_scale=1.0, second_mask=None):
        rng = self.rng
        width = width or self.width
        pts = np.asarray(pts, float)
        if len(pts) < 2:
            return []
        P = self._displace(pts, amp_scale, closed)
        if overshoot and not closed and len(P) >= 2:
            for end in (0, -1):
                q = P[end]
                r = P[1] if end == 0 else P[-2]
                dvec = q - r
                dn = np.hypot(*dvec)
                if dn > 1e-9:
                    dvec /= dn
                    o = rng.uniform(3, 8) * self.K
                    if rng.uniform() < 0.8:
                        newp = q + dvec * o
                    else:
                        newp = q - dvec * min(o, dn * 0.5)
                    if end == 0:
                        P = np.vstack([[newp], P])
                    else:
                        P = np.vstack([P, [newp]])
        if closed:
            miss = rng.normal(0, 2.5 * self.K, 2)
            P = np.vstack([P, [P[0] + miss]])
        n = len(P)
        ph = rng.integers(0, 12)
        segs = (np.arange(n) + ph) // 12
        levels = rng.uniform(0.82, 1.12, segs.max() + 1)
        widths = width * levels[segs]
        draw_poly_stroke(ink_mask, P, widths)
        out = [P]
        if self.double and second_mask is not None:
            off = rng.normal(0, 1, 2) * 0.8 * self.K
            P2 = self._displace(pts, 0.8 * amp_scale, closed) + off
            draw_poly_stroke(second_mask, P2, np.full(len(P2), width * 0.55))
            out.append(P2)
        return out

    def circle(self, ink_mask, c, r, width=None, second_mask=None):
        rng = self.rng
        a0 = rng.uniform(0, 2 * math.pi)
        span = 2 * math.pi + rng.uniform(0.15, 0.35)
        n = max(24, int(span * r / 5))
        a = a0 + np.linspace(0, span, n)
        wob = 1 + 0.012 * np.sin(3 * a + rng.uniform(0, 6.28))
        pts = np.stack([c[0] + r * wob * np.cos(a), c[1] + 0.985 * r * wob * np.sin(a)], 1)
        return self.stroke(ink_mask, pts, closed=False, width=width, overshoot=False, amp_scale=0.3,
                           second_mask=second_mask)

    def rect(self, ink_mask, corners, width=None, second_mask=None):
        rng = self.rng
        cs = np.asarray(corners, float)
        out = []
        for i in range(4):
            p, q = cs[i], cs[(i + 1) % 4]
            d = q - p
            L = np.hypot(*d)
            if L < 1e-6:
                continue
            d /= L
            o1, o2 = rng.uniform(2, 9, 2) * self.K
            out += self.stroke(ink_mask, [p - d * o1, q + d * o2], width=width, overshoot=False,
                               second_mask=second_mask)
        return out

    def hatch(self, ink_mask, poly, spacing, angle_deg, width):
        rng = self.rng
        c = poly.centroid
        from shapely import affinity
        inner = affinity.scale(poly, 0.88, 0.88, origin=c)
        a = math.radians(angle_deg)
        d = np.array([math.cos(a), -math.sin(a)])
        nvec = np.array([-d[1], d[0]])
        b = inner.bounds
        R = math.hypot(b[2] - b[0], b[3] - b[1])
        t = -R
        lines = []
        while t <= R:
            cpt = np.array([c.x, c.y]) + nvec * t
            ln = LineString([tuple(cpt - d * R), tuple(cpt + d * R)]).intersection(inner)
            geoms = getattr(ln, 'geoms', [ln])
            for gg in geoms:
                if gg.is_empty or gg.geom_type != 'LineString':
                    continue
                pts = np.array(gg.coords)
                draw_poly_stroke(ink_mask, pts, [width, width])
                lines.append(pts)
            t += spacing + rng.uniform(-2, 2)
        return lines
