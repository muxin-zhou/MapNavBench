"""Byte comparison of two runs of one area (3.7, 6.1 step 5): every file of maps/, truth/ and review/ byte-identical
(review/<area>/evaluation.md excepted: it carries your own sections), and the spec areas/<area>.json identical except
its `created` field. STATUS.md, DEVIATIONS.md and HANDBACK.md are not compared (they carry times and your sections).

    python engine/tools/bytecompare.py <run folder A> <run folder B> <area>

A run folder is the working folder of a run, or the --out folder of a rerun (e.g. work/<area>/rerun). Exit 0 when the
two runs are identical, 1 otherwise (the differing files are listed).
"""
import hashlib
import json
import os
import sys

OWN_RECORDS = ('evaluation.md', 'HANDBACK.md', 'DEVIATIONS.md', 'STATUS.md')


def files(root, area):
    out = {}
    for sub in ('maps', 'truth', 'review'):
        base = os.path.join(root, sub, area)
        for r, _, fs in os.walk(base):
            for f in fs:
                if f in OWN_RECORDS:
                    continue
                p = os.path.join(r, f)
                with open(p, 'rb') as fh:
                    out[os.path.relpath(p, root)] = hashlib.sha256(fh.read()).hexdigest()
    return out


def main(a, b, area):
    fa, fb = files(a, area), files(b, area)
    if not fa and not fb:
        print('no outputs of %s under %s or %s' % (area, a, b))
        return 1
    same = sorted(k for k in fa if fb.get(k) == fa[k])
    diff = sorted(k for k in fa if k in fb and fb[k] != fa[k])
    only = sorted(set(fa) ^ set(fb))
    specs = []
    for root in (a, b):
        with open(os.path.join(root, 'areas', area + '.json'), encoding='utf-8') as fh:
            specs.append(json.load(fh))
    created = [s.pop('created', None) for s in specs]
    spec_same = specs[0] == specs[1]
    print('%s: %d files compared, %d identical, %d differ, %d only in one run; spec identical except created: %s '
          '(created %s vs %s)' % (area, len(set(fa) | set(fb)), len(same), len(diff), len(only), spec_same, *created))
    for k in diff:
        print('  DIFFERS', k)
    for k in only:
        print('  ONLY IN ONE RUN', k)
    return 0 if not diff and not only and spec_same else 1


if __name__ == '__main__':
    if len(sys.argv) != 4:
        print(__doc__)
        sys.exit(2)
    sys.exit(main(*sys.argv[1:]))
