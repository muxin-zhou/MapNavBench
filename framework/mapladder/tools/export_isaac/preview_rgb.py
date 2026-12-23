"""Downscale an area's topdown_rgb.png to a preview (area-averaged), e.g.
    python preview_rgb.py inputs/<area>/topdown_rgb.png overview/<area>_rgb_800.png --size 800"""
import argparse

import cv2

ap = argparse.ArgumentParser()
ap.add_argument('src')
ap.add_argument('dst')
ap.add_argument('--size', type=int, default=800)
a = ap.parse_args()
im = cv2.imread(a.src, cv2.IMREAD_COLOR)
if im is None:
    raise SystemExit('cannot read %s' % a.src)
out = cv2.resize(im, (a.size, a.size), interpolation=cv2.INTER_AREA)
cv2.imwrite(a.dst, out)
print('%s %dx%d -> %s %dx%d' % (a.src, im.shape[1], im.shape[0], a.dst, a.size, a.size))
