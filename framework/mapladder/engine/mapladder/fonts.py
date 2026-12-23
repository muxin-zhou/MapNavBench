"""The repository's fonts (D.0): exactly the files of fonts/, verified by sha256; no fallback."""
import os

import PIL
from PIL import ImageFont

from .util import sha256_file


class Fonts:
    def __init__(self, root):
        self.root = root
        self.rows = {}
        tsv = os.path.join(root, 'fonts', 'FONTS.tsv')
        with open(tsv, encoding='utf-8') as f:
            lines = [l.rstrip('\n').split('\t') for l in f if l.strip()]
        head = lines[0]
        for row in lines[1:]:
            r = dict(zip(head, row))
            path = os.path.join(root, 'fonts', r['file'])
            sha = sha256_file(path)
            if sha != r['sha256']:
                raise RuntimeError('font %s sha256 %s differs from FONTS.tsv %s (no fallback)'
                                   % (r['file'], sha, r['sha256']))
            r['path'] = path
            self.rows[r['role']] = r
        self._cache = {}

    def get(self, role, size):
        size = max(4, int(round(size)))
        key = (role, size)
        if key not in self._cache:
            r = self.rows[role]
            f = ImageFont.truetype(r['path'], size)
            var = r.get('variation', '-')
            if var and var != '-':
                axes = {}
                for part in var.split(','):
                    k, v = part.split('=')
                    axes[k.strip()] = float(v)
                names = [a['name'] if isinstance(a['name'], str) else a['name'].decode()
                         for a in f.get_variation_axes()]
                vals = []
                for a, nm in zip(f.get_variation_axes(), names):
                    tag = {'Weight': 'wght'}.get(nm, nm.lower()[:4])
                    vals.append(axes.get(tag, a.get('default', a['minimum'])))
                f.set_variation_by_axes(vals)
            self._cache[key] = f
        return self._cache[key]

    def record(self):
        return {role: {'file': os.path.relpath(r['path'], self.root), 'sha256': r['sha256'],
                       'variation': r['variation']} for role, r in sorted(self.rows.items())}


def load_fonts(root):
    return Fonts(root)


def libraries():
    import numpy, scipy, cv2, networkx, shapely
    return {'python': '.'.join(map(str, __import__('sys').version_info[:3])), 'numpy': numpy.__version__,
            'scipy': scipy.__version__, 'pillow': PIL.__version__, 'opencv': cv2.__version__,
            'networkx': networkx.__version__, 'shapely': shapely.__version__}
