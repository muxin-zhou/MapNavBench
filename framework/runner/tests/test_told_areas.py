"""The told pose's acceptance tests (``mapnav_eval.score.told_check``, clean round W1b, track A: ways and hubs only,
every mark a label) on every level of the test areas and N02, with a store at hand: ``MAPNAV_TOLD_STORE`` (a store
whose ``area_ml<A>/truth`` holds the maps, e.g. the store of record's ``sealed_areas``) with ``MAPNAV_TOLD_ROWS_STORE``
(other rows; else the same store), ``MAPNAV_TOLD_AREAS`` (the development areas' store, for N02, e.g. the store of
record's ``areas``) and ``MAPNAV_TOLD_WALKS`` (round 1's runs, ``<dir>/<agent>/<run>/evaluation/trace/trajectory.jsonl``:
the gates along its pose walks), or else the sealed store of ``MAPNAV_PHASE1_PROFILE`` (T1, D, I24, I36) or
``MAPNAV_STAGE1_PROFILE`` (BUDAPEST_1, I13). Read only; an assertion names areas, levels, line ids, row ids and
numbers, never a goal or a place. The same check on every level is one command:
``python -m mapnav_eval.score.told_check --store STORE --rows-store ROWS_STORE --out told_all.jsonl``.

The exceptions below belong to one map set: the store of record of 19 Dec 2026 (its maps are cr/maps', as on 18 Dec;
the six areas' rows those pinned at cr/rows 9be2dc2c, I24's c8cd76eb, with the second draw's marks, a field no gate
reads; N02's rows those of its closure record, 439490d0), each with its reason here and in docs/KNOWN_GAPS.md ("The
told pose on a drawing"). Replace them when the maps or rows change, from the command's output."""
import os
from pathlib import Path

import pytest

from mapnav_runner import machine as machine_mod

PROFILE = {"mlT1": "MAPNAV_PHASE1_PROFILE", "mlD": "MAPNAV_PHASE1_PROFILE", "mlI24": "MAPNAV_PHASE1_PROFILE",
           "mlI36": "MAPNAV_PHASE1_PROFILE", "mlBUDAPEST1": "MAPNAV_STAGE1_PROFILE", "mlI13": "MAPNAV_STAGE1_PROFILE",
           "mlN02": "MAPNAV_STAGE1_PROFILE"}
LEVELS = ["L0", "L1", "L2", "L3", "L4"]
# P2, the map set's faults, the same on a4ddde71 (P2 is held to its numbers there, ``told_check.PINNED``): a G*
# chain's end doubling back on itself (the drawing draws the fold, its arc lengths do not match the chain's).
P2_MAP_FAULTS = {("mlD", "L2"): {"de24"}, ("mlD", "L3"): {"de97", "de23"}, ("mlD", "L4"): {"de99_e100"},
                 ("mlT1", "L3"): {"de38", "de37"}, ("mlN02", "L4"): {"de39_e177"}}
# The gates P6, P7, P7b, P8 and P9 that fail on the map set, as the told position's own run records them (5273e692, from
# a clean export under the import guard, all 35 levels, with round 1's walks: reports/W1b/A_5273e692.../gates; 87d909bc
# keeps its told position byte for byte but for two docstrings), each with its cause in docs/KNOWN_GAPS.md. Without
# the walks (GATES_FAILING): P6 where the dense ground within r0 of a pin or the trips' reference routes are over C (N02
# L4 near hub dn98, drawn some 377 px off its warp place: 4 points and 46 of 1,779 route points; BUDAPEST1 L4 8 of 3,893
# and T1 L4 137 of 6,909 route points); P7 where folds remain outside the named regions (P7_PINS; the target is none);
# P7b and P9 on I36 L4 beside de9_e175. Along round 1's walks besides (GATES_FAILING_ON_WALKS, with MAPNAV_TOLD_WALKS):
# P8, which reads only the walks; P6 at the walks' poses and steps (D L3); P7 where a walk's pose lies on folded ground
# that the dense ground misses (D L2, I13 L3).
GATES_FAILING = {
    ("mlBUDAPEST1", "L2"): {"P7"}, ("mlBUDAPEST1", "L3"): {"P7"}, ("mlBUDAPEST1", "L4"): {"P6", "P7"},
    ("mlD", "L3"): {"P7"}, ("mlD", "L4"): {"P7"},
    ("mlI13", "L2"): {"P7"}, ("mlI13", "L4"): {"P7"},
    ("mlI24", "L4"): {"P7"},
    ("mlI36", "L4"): {"P7", "P7b", "P9"},
    ("mlN02", "L2"): {"P7"}, ("mlN02", "L4"): {"P6", "P7"},
    ("mlT1", "L3"): {"P7"}, ("mlT1", "L4"): {"P6", "P7"}}
GATES_FAILING_ON_WALKS = {
    ("mlBUDAPEST1", "L2"): {"P8"}, ("mlBUDAPEST1", "L4"): {"P8"},
    ("mlD", "L2"): {"P7"}, ("mlD", "L3"): {"P6", "P8"}, ("mlD", "L4"): {"P8"},
    ("mlI13", "L3"): {"P7", "P8"}, ("mlI13", "L4"): {"P8"},
    ("mlI24", "L3"): {"P8"}, ("mlI24", "L4"): {"P8"},
    ("mlI36", "L3"): {"P8"}, ("mlI36", "L4"): {"P8"},
    ("mlT1", "L3"): {"P8"}, ("mlT1", "L4"): {"P8"}}
# Per level ("<area> <level>"), from the same run: P7's folds outside the named regions as track A's told place has them
# (the target stays none; none may get worse; a level not named has none; walk_steps_share is round 1's walks') and
# P6's open ground on every sketch level (farther than r0 from every pin; not held, not passed by any device; it may
# not grow unseen).
P7_PINS = {
    "BUDAPEST1 L2": {"folds": 11, "folds_in_cells": 36, "share": 0.00021, "walk_steps_share": 0.0,
                     "nearest_way_m": 1.3},
    "BUDAPEST1 L3": {"folds": 1, "folds_in_cells": 2, "share": 2e-05, "walk_steps_share": 0.0, "nearest_way_m": 0.1},
    "BUDAPEST1 L4": {"folds": 310, "folds_in_cells": 1501, "share": 0.01329, "walk_steps_share": 0.01813,
                     "nearest_way_m": 0.0},
    "D L2": {"folds": 0, "folds_in_cells": 0, "share": 0.0, "walk_steps_share": 0.00029, "nearest_way_m": None},
    "D L3": {"folds": 0, "folds_in_cells": 4, "share": 6e-05, "walk_steps_share": 0.00149, "nearest_way_m": 6.4},
    "D L4": {"folds": 82, "folds_in_cells": 354, "share": 0.00647, "walk_steps_share": 0.00888, "nearest_way_m": 0.0},
    "I13 L2": {"folds": 0, "folds_in_cells": 2, "share": 0.00016, "walk_steps_share": 0.0, "nearest_way_m": 5.15},
    "I13 L3": {"folds": 0, "folds_in_cells": 0, "share": 0.0, "walk_steps_share": 3e-05, "nearest_way_m": None},
    "I13 L4": {"folds": 26, "folds_in_cells": 73, "share": 0.01679, "walk_steps_share": 0.03985, "nearest_way_m": 0.14},
    "I24 L4": {"folds": 1, "folds_in_cells": 5, "share": 0.00212, "walk_steps_share": 0.00227, "nearest_way_m": 1.58},
    "I36 L4": {"folds": 6, "folds_in_cells": 15, "share": 0.00675, "walk_steps_share": 0.00464, "nearest_way_m": 0.0},
    "N02 L2": {"folds": 0, "folds_in_cells": 1, "share": 2e-05, "walk_steps_share": 0.0, "nearest_way_m": 0.31},
    "N02 L4": {"folds": 96, "folds_in_cells": 356, "share": 0.03677, "walk_steps_share": 0.0, "nearest_way_m": 0.0},
    "T1 L3": {"folds": 1, "folds_in_cells": 1, "share": 3e-05, "walk_steps_share": 3e-05, "nearest_way_m": 0.0},
    "T1 L4": {"folds": 56, "folds_in_cells": 276, "share": 0.00569, "walk_steps_share": 0.01639, "nearest_way_m": 0.0}}
P6_OPEN_PINS = {
    "BUDAPEST1 L2": {"over": 0, "over_first_form": 0, "ratio_max": 1.28, "ratio_max_first_form": 1.28},
    "BUDAPEST1 L3": {"over": 0, "over_first_form": 0, "ratio_max": 2.22, "ratio_max_first_form": 2.34},
    "BUDAPEST1 L4": {"over": 57, "over_first_form": 196, "ratio_max": 4.09, "ratio_max_first_form": 4.27},
    "D L2": {"over": 0, "over_first_form": 0, "ratio_max": 1.05, "ratio_max_first_form": 1.07},
    "D L3": {"over": 0, "over_first_form": 1, "ratio_max": 2.03, "ratio_max_first_form": 3.49},
    "D L4": {"over": 0, "over_first_form": 5, "ratio_max": 2.5, "ratio_max_first_form": 4.84},
    "I13 L2": {"over": 0, "over_first_form": 0, "ratio_max": 1.03, "ratio_max_first_form": 1.18},
    "I13 L3": {"over": 0, "over_first_form": 0, "ratio_max": 1.1, "ratio_max_first_form": 1.19},
    "I13 L4": {"over": 0, "over_first_form": 0, "ratio_max": 1.66, "ratio_max_first_form": 2.05},
    "I24 L2": {"over": 0, "over_first_form": 0, "ratio_max": 1.02, "ratio_max_first_form": 1.04},
    "I24 L3": {"over": 0, "over_first_form": 0, "ratio_max": 1.19, "ratio_max_first_form": 1.44},
    "I24 L4": {"over": 0, "over_first_form": 1, "ratio_max": 1.95, "ratio_max_first_form": 3.64},
    "I36 L2": {"over": 0, "over_first_form": 0, "ratio_max": 1.05, "ratio_max_first_form": 1.06},
    "I36 L3": {"over": 0, "over_first_form": 0, "ratio_max": 1.01, "ratio_max_first_form": 1.05},
    "I36 L4": {"over": 0, "over_first_form": 0, "ratio_max": 1.53, "ratio_max_first_form": 1.58},
    "N02 L2": {"over": 0, "over_first_form": 0, "ratio_max": 1.41, "ratio_max_first_form": 1.41},
    "N02 L3": {"over": 0, "over_first_form": 0, "ratio_max": 1.47, "ratio_max_first_form": 1.78},
    "N02 L4": {"over": 33, "over_first_form": 82, "ratio_max": 3.87, "ratio_max_first_form": 8.98},
    "T1 L2": {"over": 0, "over_first_form": 0, "ratio_max": 1.07, "ratio_max_first_form": 1.07},
    "T1 L3": {"over": 0, "over_first_form": 1, "ratio_max": 1.76, "ratio_max_first_form": 4.6},
    "T1 L4": {"over": 15, "over_first_form": 24, "ratio_max": 5.04, "ratio_max_first_form": 5.04}}
# Continuity: the edges of the rule (told_check.continuity's C_jumps), where no jump may remain but those listed by
# (kind, id), each with its reason (and in docs/KNOWN_GAPS.md); the kinds still open (told_check.CONT_OPEN) are
# reported in C_open, not held. Both listed jumps are of the heading alone (the told place 0.1 and 0.2 px, 2 mm on the
# ground), and neither is the named line's: it weighs 0.001 at its 2 r0 edge, where the pair happened to fall.
C_JUMPS_REASONED: dict = {
    # 2.8 deg: de28 and de47 meet at a node, and here the robot is nearer that node than any other point of either, so
    # the two lie exactly as far (a tie); whether their two distances come out equal to the last bit decides the order
    # in which the tie's swapped variant fades them in (drawing.LevelDrawing._ways_heading moves the pairs' ranks by
    # 1e-9 for the swap, not the distances its steps are ordered by), and the heading flips with it, here and
    # elsewhere in that tie
    ("mlI13", "L3"): {("ways blend 2 r0", "de49")},
    # 3.6 deg: de40's pairs are drawn within 0.004 deg of de15's and lie 4 deg from them on the ground; kept_pairs keeps
    # de40's only while its drawn direction lies on the same side of de15's as on the ground, and de15's drawn
    # direction, read at the robot's foot, swings across it when the robot moves 0.25 mm
    ("mlI24", "L2"): {("ways blend 2 r0", "de44")}}
# P4 (standing still along the reference routes) held at its measured value on the one level where it is worse than
# a4ddde71's, by the code and not by the rows: N02 L4, row slot 6 (in both row sets: 72224648... before store change 8
# and 439490d0... after), 17.2 to 17.7 m along its route, inside the named region of hub dn93 (11 G* nodes drawn as one
# point), where track A's sheet tells three steps of r0 / 6 under 0.5 px each (its smaller singular value there 0.68
# px/m, the warp's 19.7): 0.5 m still, a4ddde71's own code 0.17 m on either row set. No arm of the clean round reads
# N02's told place on L4 (scripts/clean_round_plan.json: N02 on L0 and on its silent level). The level fails P4 as
# told_check says; held here so that it cannot get worse and so that a repair is seen.
P4_WORSE_THAN_A4DD = {("mlN02", "L4"): 0.5}
MS_PER_POSE = 20.0
# The levels the local softening touches (``drawing.LevelDrawing._close``: two drawn things within 3 h of each other,
# one told more than 3 px off its line by the sheet at h); on every other level the sheet is the uniform one, sample
# for sample.
TOUCHED = {("mlBUDAPEST1", "L3"), ("mlD", "L4"), ("mlI13", "L4"), ("mlI24", "L3"), ("mlI24", "L4"), ("mlI36", "L3"),
           ("mlI36", "L4"), ("mlN02", "L4")}
_CHECKED: dict = {}


def _stores(area):
    if area == "mlN02" and os.environ.get("MAPNAV_TOLD_AREAS"):
        store = Path(os.environ["MAPNAV_TOLD_AREAS"])
        return store, store
    if area != "mlN02" and os.environ.get("MAPNAV_TOLD_STORE"):
        maps = Path(os.environ["MAPNAV_TOLD_STORE"])
        return maps, Path(os.environ.get("MAPNAV_TOLD_ROWS_STORE") or maps)
    if not os.environ.get(PROFILE[area]):
        pytest.skip(f"needs MAPNAV_TOLD_STORE (MAPNAV_TOLD_AREAS for N02) or a stage profile (MAPNAV_STAGE1_PROFILE) whose store holds {area}"
                    f" ({PROFILE[area]})")
    prof = machine_mod.load(os.environ[PROFILE[area]])
    store = Path(prof.area_store if area == "mlN02" else prof.sealed_area_store)
    return store, store


def _checked(area, level):
    """The level's drawing and its check (every gate; along round 1's walks with ``MAPNAV_TOLD_WALKS``), once."""
    from mapnav_eval.score import told_check
    if (area, level) not in _CHECKED:
        maps, rows_store = _stores(area)
        truth = maps / f"area_{area}" / "truth"
        if not (truth / level / "warp.json").is_file():
            pytest.skip(f"{area} {level}: no level in {maps}")
        rows = told_check.episodes(rows_store / f"area_{area}" / "truth", level)
        d = told_check.load(truth, level, rows=rows)
        walks = told_check.walks_of(os.environ.get("MAPNAV_TOLD_WALKS"), area, level) if level not in ("L0", "L1") \
            else []
        out = told_check.check(d, rows, points=300, ground=told_check.Ground(truth), level=level, truth_dir=truth,
                               walks=walks, area=area)        # the store's name: told_check.pinned_key
        _CHECKED[(area, level)] = (d, out)
    return _CHECKED[(area, level)]


@pytest.mark.parametrize("area", sorted(PROFILE))
@pytest.mark.parametrize("level", LEVELS)
def test_each_level_tells_the_pose_on_its_ways_turning_once_and_passes_its_gates(area, level):
    """P1 (the told place on the drawn line), P2 (the told heading along each drawn way, either way, no worse than
    a4ddde71's), P3 (a full turn on the spot turns the told heading once round, one way), P4 (along each reference
    route the told place moves, no worse than a4ddde71's), the time a pose takes, every row's told start passing the
    start check 0 m off (R2), no jump across a boundary of the rule (C), and the gates in absolute form (the
    coordinator's of 18 Dec): P6 (no jump: within r0 of every pin, at every round-1 pose and every reference-route
    point, across every hub pin and along the walks), P7 (no fold grows past its pinned count), P7b (a metre beside
    each way told on its side), P8 (the told turn over a walk step), P9 (the frame and back); L0 and L1 plain (the
    warp's numbers). The marks are labels: read and reported (``marks_read``, P5), not held. But at the faults and
    failing gates listed for the map set, and P4 on the one level held at its own measured value
    (``P4_WORSE_THAN_A4DD``)."""
    from mapnav_eval.score import told_check
    d, out = _checked(area, level)
    assert out["pinned"] == f"{area[2:]} {level}", (area, level, out["pinned"])     # compared with its own pin
    assert out["plain"] == (level in ("L0", "L1")), (area, level, out["plain"])
    assert out["passes"]["P1"], (area, level, out["P1_px"], out["P1_worst"])
    assert out["passes"]["P3"], (area, level, out["P3_failing"])
    assert {w[0] for w in out["P2_over_45"]} <= P2_MAP_FAULTS.get((area, level), set()), (
        area, level, out["P2_over_45"])
    assert out["passes"]["P2"], (area, level, out["P2_deg"], out["pinned_worse"])
    if (area, level) in P4_WORSE_THAN_A4DD:         # fails P4, no worse than measured (a repair is seen: update it)
        assert not out["passes"]["P4"] and out["P4_longest_still_m"] <= \
            P4_WORSE_THAN_A4DD[(area, level)] + told_check.PIN_STEP + 1e-9, (area, level, out["P4_longest_still_m"],
                                                                              out["pinned_worse"])
    else:
        assert out["passes"]["P4"], (area, level, out["P4_longest_still_m"], out["pinned_worse"])
    assert out["ms_per_pose"] < MS_PER_POSE, (area, level)
    assert not out["S_fail"], (area, level, out["S_fail"])        # every told start passes the start check, 0 m off
    assert {(j[0], j[1]) for j in out["C_jumps"]} <= C_JUMPS_REASONED.get((area, level), set()), (
        area, level, out["C_jumps"][:10])
    if GATES_FAILING is None:
        return
    failing = {g for g, ok in out["passes"].items() if not ok and g in ("P6", "P7", "P7b", "P8", "P9")}
    expected = GATES_FAILING.get((area, level), set())
    if os.environ.get("MAPNAV_TOLD_WALKS"):
        expected = expected | (GATES_FAILING_ON_WALKS or {}).get((area, level), set())
    assert failing == expected, (
        area, level, failing, out.get("P6_worst"), out.get("pinned_worse"), out.get("P8_worst"), out.get("P9_worst"))


@pytest.mark.parametrize("area", sorted(PROFILE))
@pytest.mark.parametrize("level", LEVELS)
def test_the_softening_touches_the_levels_named_and_leaves_every_other_levels_sheet_as_it_was(area, level,
                                                                                               monkeypatch):
    """The local softening (W1b (a), the coordinator's of 18 Dec): it triggers on the levels named (``TOUCHED``) and
    on no other; there the told place at the dense ground's points is the uniform sheet's (h = r0 / 6 everywhere) to
    1e-9 px."""
    import numpy as np

    from mapnav_eval.score import drawing as drawing_mod
    from mapnav_eval.score import told_check
    d, _ = _checked(area, level)
    if d.plain:
        assert (area, level) not in TOUCHED
        return
    touched = d.sheet()["close"] > 0
    assert touched == ((area, level) in TOUCHED), (area, level, d.sheet()["close"])
    if touched:
        return
    maps, rows_store = _stores(area)
    truth = maps / f"area_{area}" / "truth"
    monkeypatch.setattr(drawing_mod, "CLOSE_OFF_PX", float("inf"))
    uniform = told_check.load(truth, level, rows=told_check.episodes(rows_store / f"area_{area}" / "truth", level))
    P = np.vstack([v for v in told_check.dense_ground(d).values() if len(v)])
    P = P[np.random.default_rng(0).choice(len(P), size=min(len(P), 4000), replace=False)]
    assert np.max(np.abs(d.told_px(P) - uniform.told_px(P))) <= 1e-9, (area, level)


@pytest.mark.parametrize("area", sorted(PROFILE))
@pytest.mark.parametrize("level", LEVELS)
def test_p6_open_ground_over_3_does_not_grow_under_either_form_of_the_forced_scale(area, level):
    """P6 in open ground (farther than r0 from every pin; the coordinator's of 18 Dec): not held, not passed by any
    device; the dense points over 3 and the largest ratio there, under the forced scale and under its first form (the
    pins within 2 r0 and the hub term alone), pinned per level (``P6_OPEN_PINS``) so that they cannot grow unseen."""
    from mapnav_eval.score import told_check
    if P6_OPEN_PINS is None:
        pytest.skip("pinned by the commit after this commit's own run")
    d, out = _checked(area, level)
    if d.plain:
        return
    pin = P6_OPEN_PINS.get(f"{area[2:]} {level}")
    assert pin is not None, (area, level, "not pinned")
    open_bands = [b for name, b in out["P6_bands"].items() if name != told_check.P6_BAND_NAMES[0]]
    assert out["P6_open_over"] <= pin["over"] and out["P6_open_over_first_form"] <= pin["over_first_form"], (
        area, level, out["P6_open_over"], out["P6_open_over_first_form"], pin)
    rmax = max((b["ratio_max"] or 0.0) for b in open_bands)
    rnmax = max((b["ratio_max_first_form"] or 0.0) for b in open_bands)
    assert rmax <= pin["ratio_max"] + 0.01 and rnmax <= pin["ratio_max_first_form"] + 0.01, (area, level, rmax, rnmax,
                                                                                              pin)


@pytest.mark.parametrize("area", sorted(PROFILE))
@pytest.mark.parametrize("level", LEVELS)
def test_p7_folds_outside_the_named_regions_do_not_grow_past_their_pinned_counts(area, level):
    """P7 (the coordinator's of 18 Dec): the target stays no fold outside the named regions (``told_check`` holds P7
    to none); the folds track A's told place leaves are pinned per level (``P7_PINS``: their count on the dense ground
    and inside its cells, their share of it, the share of round 1's pose walk steps on such ground, the nearest drawn
    way's distance) and none may get worse."""
    if P7_PINS is None:
        pytest.skip("pinned by the commit after this commit's own run")
    d, out = _checked(area, level)
    pin = P7_PINS.get(f"{area[2:]} {level}", {"folds": 0, "folds_in_cells": 0, "share": 0.0, "walk_steps_share": 0.0,
                                               "nearest_way_m": None})
    assert out.get("P7_folds", 0) <= pin["folds"] and out.get("P7_folds_in_cells", 0) <= pin["folds_in_cells"], (
        area, level, out.get("P7_folds"), out.get("P7_folds_in_cells"), pin)
    assert (out.get("P7_share") or 0.0) <= pin["share"] + 1e-9, (area, level, out.get("P7_share"), pin)
    if os.environ.get("MAPNAV_TOLD_WALKS"):
        assert (out.get("P7_walk_steps_share") or 0.0) <= pin["walk_steps_share"] + 1e-9, (area, level, pin)
    near = out.get("P7_nearest_way_m")
    assert near is None or (pin["nearest_way_m"] is not None and near >= pin["nearest_way_m"] - 1e-9), (area, level,
                                                                                                        near, pin)


class _Server:
    """An in-process simulator as the oracle source reads it (its logged true pose and its time)."""
    def __init__(self, x, y, yaw):
        self.at = {"x": float(x), "y": float(y), "yaw_deg": float(yaw)}

    def _oracle_true_pose(self):
        return dict(self.at)

    def sim_time(self):
        return 0.0


@pytest.mark.parametrize("area", sorted(PROFILE))
@pytest.mark.parametrize("level", LEVELS)
def test_every_teller_tells_the_one_told_pose_on_each_level(area, level):
    """W1b (W6's F5): on each level, for every row's world start and a pose 1 m on from it, the runner's own drawing of
    the level (``oracle_rows.level_drawing``: the marks, body and landmarks beside its warp) tells the same place and
    heading as the check's (``told_check.load``), and so do the oracle's pose at a step (``oracle-pose``; ask_where reads
    the same channel) and setting K's start (``gate.k_start_pose_map``: K's words and arrow, and the start the
    start-route row's route runs from), rounded as a pinned pose is."""
    import math

    from mapnav_eval.score import EvalChannel, told_check
    from mapnav_runner import gate, oracle_rows
    maps, rows_store = _stores(area)
    truth = maps / f"area_{area}" / "truth"
    if not (truth / level / "warp.json").is_file():
        pytest.skip(f"{area} {level}: no level in {maps}")
    rows = told_check.episodes(rows_store / f"area_{area}" / "truth", level)
    files = told_check.level_files(truth, level)
    check = told_check.load(truth, level, rows=rows)               # at the rows' one radius, the headline radius
    runner = oracle_rows.level_drawing({k: files[k] for k in ("warp", "drawn_graph", "labels")},
                                       truth / "gt_graph" / "gt_graph.json", r0_m=check.r0)
    assert runner.plain == check.plain and runner.ways_plain == check.ways_plain, (area, level)
    poses = []
    for r in rows:
        s = r["start"]
        x, y, yaw = float(s["x"]), float(s["y"]), float(s["yaw_deg"])
        poses += [(x, y, yaw), (x + math.cos(math.radians(yaw)), y + math.sin(math.radians(yaw)), yaw)]
    assert poses, (area, level)
    for x, y, yaw in poses:
        told = runner.pose(x, y, yaw)
        same = check.pose(x, y, yaw)
        oracle = EvalChannel(_Server(x, y, yaw)).oracle_source(warp=files["warp"], drawing=runner).pose_map()
        k_row = {"settings": {"K": {"oracle_channels": ["start_pose"],
                                    "start_pose_map": {"fx": 0.5, "fy": 0.5, "heading_map_deg": 0.0},
                                    "start_pose_world": {"x": x, "y": y, "yaw_deg": yaw}}}}
        k = gate.k_start_pose_map(k_row, {"x": x, "y": y, "yaw_deg": yaw}, runner)
        for got, tol in ((same, 1e-9), (oracle, 1e-9), (k, 5e-7)):
            assert abs(got["fx"] - told["fx"]) <= tol and abs(got["fy"] - told["fy"]) <= tol, (area, level, x, y)
            turn = abs((got["heading_map_deg"] - told["heading_map_deg"] + 180.0) % 360.0 - 180.0)
            assert turn <= max(tol, 5e-4 if tol > 1e-9 else 1e-6), (area, level, x, y, turn)
