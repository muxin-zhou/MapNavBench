"""The walls rule in the scorer (clean round W2, ``mapnav_eval.score.walls``): a row whose goal stores the wall cells
near it (``goal.walls``) arrives only where no wall stands between the end and the goal; the distance stays the
distance; a row without them is scored as before; the second score (``goal.before``) is reported beside. Synthetic
dumps on area C's row (its headline zone 3 m), CPU only."""
import json
from pathlib import Path

import numpy as np
import pytest

from mapnav_eval import score
from mapnav_eval.score import episode as E
from mapnav_eval.score import walls as W

SQUARE = [[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]
CELL = 0.05


def _walls(radius=3.0, wall_x=(3.0, 3.15)):
    """A goal's stored walls: a 15 cm wall at x = 3.0 .. 3.15 m across the box of the 2 m square goal and r."""
    i0, j0, ni, nj = -80, -80, 200, 200                  # the box: x, y from -4 m to 6 m, in 5 cm cells
    cells = np.zeros((nj, ni), bool)
    a, b = int(round(wall_x[0] / CELL)) - i0, int(round(wall_x[1] / CELL)) - i0
    cells[:, a:b] = True
    return {"rule": W.RULE, "radius_m": radius, "own_m": W.OWN_M, "grid": {"x0": 0.0, "y0": 0.0, "cell_m": CELL},
            "box": [i0, j0, ni, nj], "cells": W.encode(cells.tolist()), "source_sha256": "0" * 64}


def _dump(d: Path, end, goal, ref_id="D1") -> Path:
    d.mkdir(parents=True)
    traj = [{"t": 0.0, "x": -3.0, "y": -3.0}, {"t": 1.0, "x": end[0], "y": end[1]}]
    (d / "trajectory.jsonl").write_text("".join(json.dumps(r) + "\n" for r in traj))
    doc = {"schema_version": "mapnav-truth-1", "episode": {"area": "area_C"},
           "goal": {"front_nodes_source": "gt_graph", "destination_id": "D1", "front_nodes_world": {"P1": [1.0, 1.0]},
                    **goal},
           "start_pose": {"x": -3.0, "y": -3.0, "yaw_deg": 0.0}, "final_pose": {"x": end[0], "y": end[1], "yaw_deg": 0.0},
           "ref_length_m": 4.0, "ref_footprint_id": ref_id, "ref_front_node": "P1", "trajectory_file": "trajectory.jsonl"}
    (d / "episode_truth.json").write_text(json.dumps(doc))
    return d


def _outcome(d: Path, declared=True):
    rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id=d.name, seed=1, map_level="L1")
    rec["outcome"]["declared_arrival"] = declared
    out, _ = E.score_episode(rec, d, purpose="diagnostic")
    assert score.validate(out) == []
    return out["outcome"]


@pytest.mark.parametrize("end, d, side, success", [
    ((4.0, 1.0), 2.0, "far", False),       # within r, behind the wall: no arrival, the distance unchanged
    ((1.0, 3.5), 1.5, "own", True),        # within r on the goal's side
    ((2.9, 1.0), 0.9, "own", True),        # against the wall's near face: its face is no crossing
    ((8.0, 1.0), 6.0, None, False),        # beyond r: by distance, no side
])
def test_an_end_behind_a_wall_within_the_radius_has_not_arrived(tmp_path, end, d, side, success):
    o = _outcome(_dump(tmp_path / "w", end, {"footprint_polygon": SQUARE[:-1], "walls": _walls()}))
    assert o["d_footprint_m"] == d and o["goal_side"] == side
    assert o["success"] is success and o["false_arrival"] is (not success)
    assert o["success_outer_zone"] is True or d > E.ZONE_SCALES["outdoor"]["outer_m"]   # distances stay distances
    if side == "far":
        assert o["success_middle_zone"] is True and o["spl"] == 0.0


def test_a_run_that_stops_behind_a_wall_never_reached_the_zone(tmp_path):
    """reached_zone (version 2) takes the arrival's own test: a path that comes within r of the goal only behind its
    wall never reached the zone, so its declared stop there fails as stopped_short (declared without ever reaching
    the zone), not walked_past_goal; the same run on a row without walls reached it by distance, as before."""
    from mapnav_eval.score import failure, metrics

    def block(goal, name):
        rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id=name, seed=1,
                               map_level="L1")
        rec["outcome"]["declared_arrival"] = True
        out, _ = E.score_episode(rec, _dump(tmp_path / name, (4.0, 1.0), goal), purpose="diagnostic")
        return out["outcome"], out["metrics"]
    o, m = block({"footprint_polygon": SQUARE[:-1], "walls": _walls()}, "w")
    assert o["goal_side"] == "far" and o["success"] is False and o["false_arrival"] is True
    assert m["values"]["reached_zone"] == {"version": metrics.REGISTRY["reached_zone"].version, "value": False}
    assert m["failure_reason"] == {"version": failure.FAILURE_REASON_VERSION, "reason": "stopped_short"}
    o, m = block({"footprint_polygon": SQUARE[:-1]}, "n")
    assert o["success"] is True and m["values"]["reached_zone"]["value"] is True
    o, m = block({"footprint_polygon": SQUARE[:-1], "walls": _walls(wall_x=(5.5, 5.65))}, "o")   # the wall beyond
    assert o["goal_side"] == "own" and o["success"] is True and m["values"]["reached_zone"]["value"] is True


def test_a_row_without_walls_is_scored_by_distance_as_before(tmp_path):
    o = _outcome(_dump(tmp_path / "n", (4.0, 1.0), {"footprint_polygon": SQUARE[:-1]}))
    assert o["goal_side"] is None and o["success"] is True and o["false_arrival"] is False
    assert o["goal_before"] is None


def test_the_goal_before_is_scored_beside_by_distance(tmp_path):
    """The second score: success and SPL on the goal's pieces as they were (``goal.before``), by distance, with the
    run's declaration; the headline columns go by the zone and the walls."""
    zone = {"members": [{"id": "D1#zone", "footprint": [[[0, 0], [2, 0], [2, 2], [0, 2], [0, 0]]],
                         "front_nodes_world": {"P1": [1.0, 1.0]}}],
            "before": {"rule": "footprint", "ref_length_m": 6.0,
                       "members": [{"id": "D1#0", "footprint": [[[0, 0], [0.5, 0], [0.5, 0.5], [0, 0.5], [0, 0]]]}]},
            "walls": _walls()}
    o = _outcome(_dump(tmp_path / "b", (4.0, 1.0), zone, "D1#zone"))
    assert o["goal_side"] == "far" and o["success"] is False
    assert o["goal_before"]["success"] is False and o["goal_before"]["d_footprint_m"] == pytest.approx(3.536, abs=1e-3)
    o = _outcome(_dump(tmp_path / "c", (0.5, 3.0), zone, "D1#zone"))
    assert o["success"] is True and o["goal_before"]["success"] is True and o["goal_before"]["spl"] is not None


def test_stored_walls_are_checked_when_read():
    region = _walls()
    with pytest.raises(ValueError, match="lack"):
        W.Walls({k: v for k, v in region.items() if k != "cells"})
    with pytest.raises(ValueError, match="runs of 0 and 1"):
        W.Walls({**region, "cells": [2, 5]})
    with pytest.raises(ValueError, match="not their box"):
        W.Walls({**region, "cells": [0, 5]})
    assert W.read({"walls": None}) is None and W.read(None) is None
    assert W.arrived(0.5, 1.0, "own") and not W.arrived(0.5, 1.0, "far") and not W.arrived(None, 1.0, None)
    assert W.arrived(1.0, 1.0, None) and not W.arrived(1.01, 1.0, None)
