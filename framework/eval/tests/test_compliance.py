"""The compliance columns (``mapnav_eval.score.compliance``, owner decision Q3): metres and separate entries on
carriageway outside marked crossings, over the frame + 20 m band raster when the GT directory has it (owner decision
2026-10-14), and area C's band raster around its frame. CPU only."""
import json
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mapnav_eval import paths
from mapnav_eval.score import compliance as C

FRAME = {"carla_to_isaac": {"M": [[1, 0, 0], [0, -1, 0], [0, 0, 1]], "t": [0, 0, 0]}}


def _gt_dir(root: Path, band: bool) -> Path:
    """A 10 m frame of way (class 1) at 1 m/px; with ``band``: the frame + 10 m raster with a carriageway strip (class
    4) at CARLA x in [-8, -6] outside the frame."""
    g = root / ("gt_band" if band else "gt")
    g.mkdir()
    (g / "gt_graph.json").write_text(json.dumps({"raster": {"x0": 0.0, "y0": 0.0, "metres_per_pixel": 1.0, "tiles": [],
                                                            "carla_to_isaac": FRAME["carla_to_isaac"]}, "nodes": []}))
    Image.fromarray(np.ones((10, 10), np.uint8)).save(g / "walkable_classes.png")
    if band:
        b = g / "band_20m"
        b.mkdir()
        cls = np.full((30, 30), 2, np.uint8)
        cls[10:20, 10:20] = 1
        cls[:, 2:4] = 4                                              # x = -10 + 2 .. -10 + 4 = [-8, -6]
        Image.fromarray(cls).save(b / "walkable_classes_band20.png")
        (b / "band_20m_classes.json").write_text(json.dumps({"grid": {"x0": -10.0, "y0": -10.0, "metres_per_pixel": 1.0,
                                                                      "carla_to_isaac": FRAME["carla_to_isaac"]}}))
    return g


def test_compliance_over_frame_and_band(tmp_path):
    t = np.arange(0, 13, 1.0)
    xs = 2.0 - t                                                     # CARLA x from 2 to -10 (across the strip)
    traj = np.column_stack([t, xs, -np.full_like(t, 5.0), np.zeros_like(t)])   # world y = -CARLA y (CARLA y = 5)
    rescue = np.zeros(len(t), bool)
    with_band = C.carriageway_compliance(traj, rescue, _gt_dir(tmp_path, True))
    frame_only = C.carriageway_compliance(traj, rescue, _gt_dir(tmp_path, False))
    assert with_band[0] == pytest.approx(2.0, abs=0.15) and with_band[1] == 1
    assert frame_only == (None, None)                                # the frame raster has no carriageway at all
    assert C.band_raster_path(tmp_path / "gt_band").name == "walkable_classes_band20.png"
    assert C.band_raster_path(tmp_path / "gt") is None
    assert C.carriageway_compliance(None, None, tmp_path / "gt_band") == (None, None)       # no trajectory
    assert C.carriageway_compliance(traj, rescue, None) == (None, None)                     # no GT directory


def test_area_c_band_raster_keeps_the_frame():
    gt = paths.require_repo() / "data" / "truth" / "area_C" / "gt_graph"
    cls, fr = C.gt_raster(gt)                                        # with the band (the default)
    wc = np.array(Image.open(gt / "walkable_classes.png"))
    assert cls.shape == (3712, 3712) and fr.x0 == 296.0 and fr.mpp == 0.078125
    assert (cls[256:3456, 256:3456] == wc).all()                     # the frame is the GT, unchanged
    r, c = fr.world_to_rc(np.array([[316.04, -495.98]]))[0]          # B02, at the frame edge
    assert 3700 > int(r) > 0 and 260 > int(c) > 250
    frame_cls, frame_fr = C.gt_raster(gt, band=False)                # the frame-only raster, same grid 20 m in
    assert frame_cls.shape == (3200, 3200) and (frame_cls == wc).all() and frame_fr.x0 == 316.0
    assert frame_fr.mpp == fr.mpp and np.allclose(frame_fr.world_to_rc(np.array([[316.04, -495.98]])) + 256.0,
                                                  fr.world_to_rc(np.array([[316.04, -495.98]])))
