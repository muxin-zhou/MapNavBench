"""Input check and loading (PROMPT.md 1.3)."""
import glob
import json
import os
import re

import numpy as np
from PIL import Image

from .util import local_paths, sha256_file

REQUIRED = ['topdown_rgb.png', 'topdown_tags.png', 'topdown_meta.json', 'env_objects.json']
OPTIONAL = ['class_table.json', 'transplant_manifest.json', 'access_evidence.json', 'signs.json', 'goals.json',
            'crossings.json', 'approval.json']
AXES = {'+X': (1, 0), '-X': (-1, 0), '+Y': (0, 1), '-Y': (0, -1)}


class InputError(Exception):
    def __init__(self, problems):
        super().__init__('\n'.join(problems))
        self.problems = problems


def _agree(name_a, name_b):
    a = re.sub(r'[^a-z]', '', str(name_a).lower())
    b = re.sub(r'[^a-z]', '', str(name_b).lower())
    a = a[:-1] if a.endswith('s') else a
    b = b[:-1] if b.endswith('s') else b
    return a == b


def _entry_names(entry):
    if isinstance(entry, str):
        return [entry]
    names = [entry.get('name', '')]
    names += list(entry.get('aliases', []) or [])
    return names


def _first_number(v):
    if isinstance(v, (int, float)):
        return float(v)
    m = re.search(r'[-+]?\d*\.?\d+', str(v))
    return float(m.group(0)) if m else None


class Inputs:
    """Everything read from inputs/<area>/, with the capture -> navigation frame transform."""

    def __init__(self, root, area):
        self.root = root
        self.area = area
        self.dir = os.path.join(root, 'inputs', area)
        self.problems = []
        self.notes = []
        self.files = {}

    # ------------------------------------------------------------------------------------------
    def check_and_load(self):
        """The input check of 1.3: a missing or malformed file is a problem of HANDBACK.md (InputError), never a
        traceback (1.5.1: an unreadable image, a non-numeric meta field, a type_id that is not a whole number)."""
        try:
            return self._check_and_load()
        except InputError:
            raise
        except Exception as e:  # noqa: a malformed input of any kind
            raise InputError(list(self.problems) + ['malformed input: %s: %s' % (type(e).__name__, e)])

    def _check_and_load(self):
        P = self.problems
        d = self.dir
        if not os.path.isdir(d):
            raise InputError(['inputs/%s/ does not exist' % self.area])
        for f in REQUIRED:
            if not os.path.isfile(os.path.join(d, f)):
                P.append('required file missing: inputs/%s/%s' % (self.area, f))
        for f in REQUIRED + OPTIONAL:
            p = os.path.join(d, f)
            if os.path.isfile(p):
                self.files[f] = {'path': os.path.relpath(p, self.root), 'sha256': sha256_file(p)}
        if P:
            raise InputError(P)
        # images
        rgb_im = Image.open(os.path.join(d, 'topdown_rgb.png'))
        tag_im = Image.open(os.path.join(d, 'topdown_tags.png'))
        if rgb_im.size[0] != rgb_im.size[1]:
            P.append('topdown_rgb.png is not square: %s' % (rgb_im.size,))
        if rgb_im.mode not in ('RGB', 'RGBA'):
            P.append('topdown_rgb.png is not 8-bit RGB (mode %s)' % rgb_im.mode)
        if tag_im.mode not in ('L', 'P'):
            P.append('topdown_tags.png is not single-channel 8-bit (mode %s)' % tag_im.mode)
        if tag_im.size != rgb_im.size:
            P.append('topdown_tags.png size %s differs from topdown_rgb.png %s' % (tag_im.size, rgb_im.size))
        self.N = rgb_im.size[0]
        # meta
        try:
            meta = json.load(open(os.path.join(d, 'topdown_meta.json')))
        except Exception as e:  # noqa
            raise InputError(P + ['topdown_meta.json unreadable: %s' % e])
        self.meta = meta
        for k in ('x0', 'y0', 'x1', 'y1', 'metres_per_pixel', 'image_axes', 'pixel_to_world'):
            if k not in meta:
                P.append('topdown_meta.json: field %s missing' % k)
        if P:
            raise InputError(P)
        x0, y0, x1, y1 = (float(meta[k]) for k in ('x0', 'y0', 'x1', 'y1'))
        mpp = float(meta['metres_per_pixel'])
        if abs((x1 - x0) - (y1 - y0)) > 1e-6:
            P.append('topdown_meta.json: frame is not square (%g x %g)' % (x1 - x0, y1 - y0))
        if abs((x1 - x0) / mpp - self.N) > 0.5:
            P.append('topdown_meta.json: N = (x1 - x0) / metres_per_pixel = %g differs from the image size %d'
                     % ((x1 - x0) / mpp, self.N))
        m = re.match(r'\s*image right\s*=\s*world\s*([+-][XY])\s*,\s*image down\s*=\s*world\s*([+-][XY])',
                     str(meta['image_axes']))
        if not m:
            P.append('topdown_meta.json: image_axes not of the form "image right = world <+X|-X|+Y|-Y>, image down'
                     ' = world <...>": %r' % meta['image_axes'])
            raise InputError(P)
        self.axis_right = AXES[m.group(1)]
        self.axis_down = AXES[m.group(2)]
        # ground
        if 'ground_z' in meta:
            self.tiles = None
            self.ground_z = float(meta['ground_z'])
        elif 'tiles' in meta:
            for k in ('tile_m', 'capture_fov_deg', 'max_lean_at_tile_edge'):
                if k not in meta:
                    P.append('topdown_meta.json: tiled capture lacks %s' % k)
            tiles = []
            for t in meta['tiles']:
                if not all(k in t for k in ('cx', 'cy', 'z_ref')):
                    P.append('topdown_meta.json: a tile lacks cx, cy or z_ref')
                    break
                tiles.append((float(t['cx']), float(t['cy']), float(t['z_ref']), float(t.get('cam_z', float('nan')))))
            self.tiles = np.array(tiles, float) if tiles else None
            self.tile_m = float(meta.get('tile_m', 0) or 0)
            self.lean_share = _first_number(meta.get('max_lean_at_tile_edge'))
            self.ground_z = float(np.median(self.tiles[:, 2])) if self.tiles is not None else 0.0
        else:
            P.append('topdown_meta.json: neither ground_z nor tiles is given')
        self.road_paint = str(meta.get('road_paint', 'present'))
        # 1.3 `openings_painted` (optional): the number of opening prims painted into the class raster (1.2 item 4),
        # recorded only (the engine reads the openings from the raster); any other key (a former `cut_height_m`) is
        # ignored
        self.openings_painted = None
        if meta.get('openings_painted') is not None:
            try:
                self.openings_painted = int(meta['openings_painted'])
            except (TypeError, ValueError):
                P.append('topdown_meta.json: openings_painted is not a whole number')
        self.capture_world_frame = meta.get('world_frame')
        self.x0c, self.y0c, self.x1c, self.y1c, self.mpp = x0, y0, x1, y1, mpp
        # objects
        try:
            env = json.load(open(os.path.join(d, 'env_objects.json')))
            objs = env['objects']
        except Exception as e:  # noqa
            raise InputError(P + ['env_objects.json unreadable or without "objects": %s' % e])
        ids = set()
        bad = 0
        for o in objs:
            ok = all(k in o for k in ('id', 'name', 'type', 'type_id', 'bbox_centre', 'bbox_extent', 'bbox_rotation'))
            ok = ok and len(o['bbox_centre']) == 3 and len(o['bbox_extent']) == 3 and len(o['bbox_rotation']) == 3
            if not ok:
                bad += 1
                continue
            if o['id'] in ids:
                P.append('env_objects.json: id %s is not unique' % o['id'])
            ids.add(o['id'])
        if bad:
            P.append('env_objects.json: %d objects lack a required field' % bad)
        self.objects = objs
        # class table
        tag_arr = np.array(tag_im.convert('L') if tag_im.mode == 'P' else tag_im)
        self.tags = tag_arr
        used_ids = sorted(int(v) for v in np.unique(tag_arr))
        pairs = sorted({(int(o['type_id']), str(o['type'])) for o in objs if 'type_id' in o})
        ct_path = os.path.join(d, 'class_table.json')
        if os.path.isfile(ct_path):
            try:
                ct = json.load(open(ct_path))
                self.class_table = {int(k): v for k, v in ct['classes'].items()}
                self.class_table_source = {'file': self.files['class_table.json']['path'],
                                           'sha256': self.files['class_table.json']['sha256'],
                                           'source': local_paths(ct.get('source'), self.root)}
            except Exception as e:  # noqa
                P.append('class_table.json unreadable: %s' % e)
                self.class_table = {}
        else:
            chosen = None
            for tp in sorted(glob.glob(os.path.join(self.root, 'templates', 'class_table_*.json'))):
                try:
                    tj = json.load(open(tp))
                    table = {int(k): v for k, v in tj['classes'].items()}
                except Exception:  # noqa
                    continue
                agree = all(tid in table and any(_agree(n, tname) for n in _entry_names(table[tid]))
                            for tid, tname in pairs)
                if agree:
                    chosen = (tp, table, tj.get('source'))
                    break
            if chosen is None:
                P.append('class_table.json absent and no template of templates/ agrees with every (type_id, type) pair'
                         ' of env_objects.json: please supply class_table.json')
                self.class_table = {}
            else:
                self.class_table = chosen[1]
                self.class_table_source = {'template': os.path.relpath(chosen[0], self.root),
                                           'sha256': sha256_file(chosen[0]), 'source': chosen[2]}
                self.notes.append('class table from template %s' % os.path.relpath(chosen[0], self.root))
        for i in used_ids:
            if i not in self.class_table:
                P.append('class id %d of topdown_tags.png has no name in the class table' % i)
        for tid, tname in pairs:
            if tid not in self.class_table:
                P.append('type_id %d (%s) of env_objects.json has no name in the class table' % (tid, tname))
        self.tag_ids_used = used_ids
        # manifest
        man_path = os.path.join(d, 'transplant_manifest.json')
        if os.path.isfile(man_path):
            try:
                man = json.load(open(man_path))
                M = np.array(man['frame']['M'], float)
                t = np.array(man['frame']['t'], float)
                assert M.shape == (3, 3) and t.shape == (3,)
            except Exception as e:  # noqa
                P.append('transplant_manifest.json: frame.M (3 x 3) and frame.t (3) not readable: %s' % e)
                M, t = np.eye(3), np.zeros(3)
            self.manifest = True
        else:
            M, t = np.eye(3), np.zeros(3)
            self.manifest = False
        self.M, self.t = M, t
        # north check: image right and image up must follow +x and +y of the navigation frame
        r = np.array([self.axis_right[0], self.axis_right[1], 0.0])
        up = -np.array([self.axis_down[0], self.axis_down[1], 0.0])
        rn = M @ r
        un = M @ up
        if not (rn[0] > 0.99 and abs(rn[1]) < 0.01 and un[1] > 0.99 and abs(un[0]) < 0.01):
            P.append('north check failed: image right maps to navigation %s and image up to %s (must be +x and +y)'
                     % (np.round(rn, 3).tolist(), np.round(un, 3).tolist()))
        # optional files
        self.access = self._load_opt('access_evidence.json')
        self.signs = self._load_opt('signs.json')
        self.goals = self._load_opt('goals.json')
        self.crossings = self._load_opt('crossings.json')
        self.approval = self._load_opt('approval.json')
        if P:
            raise InputError(P)
        self.rgb = np.array(rgb_im.convert('RGB'))
        self._setup_frame()
        return self

    def _load_opt(self, f):
        p = os.path.join(self.dir, f)
        if not os.path.isfile(p):
            return None
        try:
            return json.load(open(p))
        except Exception as e:  # noqa
            self.problems.append('%s unreadable: %s' % (f, e))
            return None

    # ------------------------------------------------------------------------------------------
    def _setup_frame(self):
        """Pixel (u, v) -> capture (xc, yc) -> navigation (x, y): one affine map on the raster grid."""
        mpp = self.mpp
        zg = self.ground_z
        # capture point of pixel centre (u, v): c0 + u * du + v * dv
        c0 = np.array([self.x0c + 0.5 * mpp, self.y0c + 0.5 * mpp])
        # the pixel_to_world formula of the meta: x = x0 + (u + .5) mpp, y = y0 + (v + .5) mpp for axes +X, +Y;
        # general axes: the image right / down directions in the capture frame
        du = np.array(self.axis_right, float) * mpp
        dv = np.array(self.axis_down, float) * mpp
        if self.axis_right == (1, 0) and self.axis_down == (0, 1):
            origin_c = np.array([self.x0c, self.y0c])
        else:  # frame bounds still give the extent; the origin is the corner the image starts at
            ox = self.x0c if self.axis_right[0] > 0 or self.axis_down[0] > 0 else self.x1c
            oy = self.y0c if self.axis_right[1] > 0 or self.axis_down[1] > 0 else self.y1c
            origin_c = np.array([ox, oy])
        c0 = origin_c + 0.5 * du + 0.5 * dv
        self.cap_c0 = c0
        self.cap_D = np.stack([du, dv], 1)          # capture xy = cap_c0 + cap_D @ [u, v]
        self.cap_Dinv = np.linalg.inv(self.cap_D)
        M2 = self.M[:2, :2]
        off = self.M[:2, 2] * zg + self.t[:2]
        # nav(u, v) = A @ [u, v] + b
        self.A_pix = M2 @ np.stack([du, dv], 1)
        self.b_pix = M2 @ c0 + off
        self.A_inv = np.linalg.inv(self.A_pix)
        corners = [self.pix_to_nav(np.array([[-0.5, -0.5], [self.N - 0.5, -0.5], [self.N - 0.5, self.N - 0.5],
                                             [-0.5, self.N - 0.5]]))][0]
        self.frame_nav = corners
        self.fx0, self.fy0 = corners[:, 0].min(), corners[:, 1].min()
        self.fx1, self.fy1 = corners[:, 0].max(), corners[:, 1].max()
        self.extent_m = float(self.fx1 - self.fx0)

    def pix_to_nav(self, uv):
        uv = np.asarray(uv, float)
        return uv @ self.A_pix.T + self.b_pix

    def nav_to_pix(self, xy):
        xy = np.asarray(xy, float)
        return (xy - self.b_pix) @ self.A_inv.T

    def cap_to_pix(self, xy):
        """Capture-frame metres (x, y) -> capture pixels (u, v), pixel centres at integers."""
        xy = np.atleast_2d(np.asarray(xy, float))
        return (xy - self.cap_c0) @ self.cap_Dinv.T

    def ground_at_capture(self, xc, yc):
        """Ground height (capture z) under a capture-frame point: the z_ref of the tile that contains it."""
        if self.tiles is None:
            return self.ground_z
        tl = self.tiles
        h = self.tile_m / 2.0 if self.tile_m else 0.0
        inside = (np.abs(tl[:, 0] - xc) <= h + 1e-9) & (np.abs(tl[:, 1] - yc) <= h + 1e-9)
        if inside.any():
            return float(tl[np.argmax(inside), 2])
        k = int(np.argmin((tl[:, 0] - xc) ** 2 + (tl[:, 1] - yc) ** 2))
        return float(tl[k, 2])

    def summary(self):
        return {
            'N': self.N, 'metres_per_pixel': self.mpp, 'capture_bounds': [self.x0c, self.y0c, self.x1c, self.y1c],
            'image_axes': self.meta['image_axes'], 'manifest_applied': self.manifest,
            'M': self.M.tolist(), 't': self.t.tolist(), 'frame_nav': [self.fx0, self.fy0, self.fx1, self.fy1],
            'extent_m': self.extent_m, 'ground_z_median': self.ground_z, 'tiled': self.tiles is not None,
            'lean_share_at_tile_edge': getattr(self, 'lean_share', None), 'road_paint': self.road_paint,
            'objects': len(self.objects), 'tag_ids_used': self.tag_ids_used,
            'optional_present': [f for f in OPTIONAL if f in self.files],
        }
