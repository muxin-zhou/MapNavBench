"""MapLadder engine: the reference implementation of PROMPT.md for any area.

Run from the working folder (the folder that holds inputs/<area>/, fonts/ and templates/):

    OPENBLAS_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1 python <engine>/run.py --area <area> --stage world|maps|all

Options: --seed (default 0), --work DIR (the working folder; default the current folder), --out DIR (write every
output under DIR instead of the working folder, e.g. for a byte-comparison rerun). The area id is only ever this
argument.
"""
import argparse
import os
import sys

# determinism (3.7): string hashing fixed and BLAS single-threaded, so that two runs give the same bytes
if os.environ.get('PYTHONHASHSEED') != '0' or os.environ.get('OPENBLAS_NUM_THREADS') != '1':
    os.environ['PYTHONHASHSEED'] = '0'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['PYTHONDONTWRITEBYTECODE'] = '1'
    os.execv(sys.executable, [sys.executable] + sys.argv)

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import cv2  # noqa: E402

cv2.setNumThreads(1)

from mapladder.main import main  # noqa: E402

if __name__ == '__main__':
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--area', required=True, help='the area id (inputs/<area>/)')
    ap.add_argument('--stage', required=True, choices=('world', 'maps', 'all'))
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--work', default=os.getcwd(), help='the working folder (default: the current folder)')
    ap.add_argument('--out', default=None, help='write the outputs under this folder instead of the working folder')
    a = ap.parse_args()
    sys.exit(main(a.area, a.work, a.seed, a.stage, a.out))
