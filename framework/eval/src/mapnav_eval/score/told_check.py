"""The told pose's acceptance tests on one level of an area (``drawing.LevelDrawing.pose``; clean round W1b,
2026-12-18, track A: the told place is the sheet's, pinned by the drawn ways and hubs alone, and every mark is a
label). EVALUATION SIDE ONLY: it reads truth.

The gates (``passes``; the store command exits 1 when any fails on any level):

- **P1, the place on a way**: along every drawn way, at its chain's points every r0 / 2, halfway between each two of
  the sheet's samples on it and at each G* node it passes, the told place's distance from the drawn line (px); passes
  when 95 % lie within ``P1_P95_PX`` and all within ``P1_MAX_PX``; a point within r0 / 6 of a line's end at a node
  whose lines start on a rim round it (a hub of several G* nodes drawn as one point, or a node whose lines start
  farther than tau from it) is counted apart (``P1_hub_ports_px``, with those nodes, ``rimmed_nodes``); the worst
  points are listed by line (``P1_worst``: line, metres along its chain, px, and the nearest landmark footprint's
  distance, m);
- **P2, the direction along a way**: facing along the chain, either way (its direction over the next r0 / 6), the
  told heading against the drawn line's direction over the same stretch (deg); passes when the median is under
  ``P2_MEDIAN_DEG``, 95 % under ``P2_P95_DEG`` and none over ``P2_MAX_DEG``; a stretch whose chain folds back on
  itself (runs straight less than ``P2_FOLD`` of its length), or whose drawn stretch is shorter than ``P2_FOLD`` of
  the chain's image there, is not measured;
- **P3, the turning sense**: at points along the drawn ways and G*'s and round them, a full turn on the spot (every
  5 deg, 72 headings, as finely as a turn is blended, ``drawing.TURN_STEP_DEG``) turns the told heading once round,
  one way;
- **P4, standing still**: along each episode's reference route in steps of r0 / 6, the longest stretch over which the
  told place does not move (m) is no longer than a4ddde71's on the level (``PINNED``); the steps themselves (px; the
  warp's beside them) and the worst are reported;
- **C, continuity** (``continuity``): across every boundary the told pose has (the heading's blend edges beside each
  line and round each hub), the told place and heading do not jump; the kinds still open (a line's end, anywhere near
  the true ways) reported, not held (``C_open``);
- **S, the start back** (given the truth folder): every row's told start read back by the start check is the true
  start (``start_back``);
- **P6, no jump** (``sheet_gates``): the told map's largest singular value at most ``P6_C`` (3) times the scale the
  drawing forces there (``Forced``: the warp's largest singular value; the along-line scale of every drawn way within
  2 r0; over pairs of pins on different ways or hubs within 2 r0, and of a hub's pin and a pin of a line leaving it
  within 3 r0, their drawn distance over their ground distance; and over every two ways or hubs that carry at least
  ``P6_HEAVY`` of the told place's weight there, at any distance, the same for their pins nearest it), at steps of
  0.05, 0.2 and 1 m: held within r0 of every pin on the dense ground (``dense_ground``: on and beside the drawn ways,
  in the marked footprints, a grid over the ways' hull, and 0.25 to 1 m round every hub pin), at every pose of round
  1's walks (``--walks``) and every 0.2 m of the trips' reference routes; every step of 0.05, 0.2 and 1 m straddling
  a hub pin and along the walks told at most C times the forced scale at its middle times the step, plus
  ``P6_WALK_PX``. The dense ground farther than r0 from every pin is reported by bands of that distance, under the
  forced scale and under its first form (without the ways and hubs read from, which left open ground to the warp
  alone: the check as first fixed failed at 224 such points on BUDAPEST1 L4, T1 L4 and D L4) and pinned
  (``PINNED``), with the sheet's own smooth bound (``blend_bound``) and the largest told move over 0.2 m. The mirror
  (the smallest singular value against the smallest forced scale) is reported;
- **P7, no fold** (``sheet_gates``, ``PINNED``): outside the named regions (``named_regions``: each hub drawn as one
  point, its G* nodes' hull and r0 round it, and where the drawing itself crosses lines or turns a node's exits) the
  told map's Jacobian keeps the warp's sign, read at the dense ground's points and inside each of its cells. The target
  is none; track A's told place still folds on a few levels, so the gate holds every level to its measured state (the
  count, its share of the dense ground, the share of round 1's walking on such ground, the nearest drawn way's
  distance) and fails when any of them gets worse;
- **P8, heading** (``sheet_gates``): along round 1's walks read every ``P8_STEP_M``, the told turn over one step
  differs from the robot's by at most ``P8_EXCESS_DEG`` (``p8_error``; where both feet are within r0 of one way
  alone, no tie, no hub within r0, less that way's own change of drawn-minus-true direction between the feet; the
  named regions counted in full, their share printed); inside a hub's hull, facing an exit's point r0 past its port
  is told facing that point's drawn place (``P8_HUB_DEG``, stated);
- **P9, the frame and back** (``sheet_gates``): ground of the level's own extent whose warp place lies in the frame is
  told at most ``P9_FRAME_PX`` (1 px) outside it, the told place never clipped (a robot off the drawn ground is told
  beyond the frame, as the warp tells it); outside the named regions the frame's inverse
  (``LevelDrawing.frac_to_world``) returns the ground within ``P9_BACK_M``.

Reported, not gates:

- **the marks** (``marks_read``): how much of each marked footprint's ground is told inside its mark;
- **P5, the goal** (``p5``): W2's rule 1 measured with the told place (the ground told inside a goal's mark, its
  farthest from the goal's zone against the success radius; rule 1 itself is W2's test), and how much of the footprint
  the goal's mark is drawn for is told inside the mark;
- the time a pose takes (ms).

On a plain drawing the told pose is the warp's, so P1 and P2 measure how far the drawn ways lie from the warp's images.

    python -m mapnav_eval.score.told_check TRUTH_DIR LEVEL [--r0 M] [--split SPLIT] [--points N] [--marks FILE]
    python -m mapnav_eval.score.told_check --store STORE [--rows-store STORE] [--areas A ...] [--levels L ...]
                                           [--procs N] [--points N] [--walks DIR] [--out FILE.jsonl]

TRUTH_DIR: an area's truth folder (``<L>/warp.json``, ``<L>/drawn_graph.json``, ``<L>/labels.json``,
``<L>/marks.json`` and ``<L>/georef.json`` when there are, ``area.json``, ``gt_graph/gt_graph.json``,
``episodes/<split>/episodes.jsonl``). r0 defaults to the episodes' success radius. ``--store``: the same check on
every level of every area of a store (``<store>/area_<A>/truth``), the goals from ``--rows-store``'s rows (W2's
store), one JSON line per level and a line of numbers each: the one command to run again on each new set of maps. It
prints which stores it read, ids and numbers, never a label's text or a goal's name; exit status 1 when any gate fails
on any level."""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path
from typing import List, Mapping, Optional, Sequence

import numpy as np

from ..jsonl import jsonl_lines
from .drawing import (R0_DEFAULT_M, SHEET_POWER, TIE_R0, LevelDrawing, _at, arc, foot, hull_dist, map_bearing,
                      seg_dist)

P1_P95_PX, P1_MAX_PX = 3.0, 10.0
P2_MEDIAN_DEG, P2_P95_DEG, P2_MAX_DEG = 3.0, 20.0, 45.0
CONT_EPS_M = 0.01          # continuity: the two points of a pair straddle a boundary this far apart
CONT_PX = 1.0              # ... told farther apart than this (px), or
CONT_DEG = 2.0             # ... their headings (at four yaws) further apart than this, is a jump
CONT_MAX_POINTS = 3000     # at most this many pairs a level (a fixed sample)
CONT_OPEN = {"line end", "line end at a hub", "anywhere"}   # reported, not held (C)
P2_FOLD = 0.6             # a stretch whose chain runs straight less than this share of its length folds: not measured
P3_POINTS = 1500
P3_YAW_STEP_DEG = 5.0      # as finely as a turn is blended (drawing.TURN_STEP_DEG; W1b, the ring at 72)
P4_STILL_PX = 0.5          # a step that moves the told place less than this does not move it
P5_EDGE_PX = 3.0            # a mark holding no told ground: the ground told within this of it, or the nearest (W2)
P5_REVERSE_PX = 10.0       # reported: a robot at the goal's footprint told farther than this from its mark
P6_C = 3.0                 # no jump: the told map's largest singular value at most this many times the scale the drawing
#                            forces there (``Forced``; the coordinator's constant, fixed 18 Dec before any number)
P6_STEPS_M = (0.05, 0.2, 1.0)   # its Jacobians (central differences) and a walk's steps, at these lengths
P6_WALK_PX = 2.0           # a walk's told step may exceed C times the forced scale times the step by this (px)
P6_NEAR_R0 = 2.0           # the pins within this many r0 of a point force its scale
P6_BESIDE_M = (1.0, 2.0, 4.0, 8.0)   # dense ground: on the drawn ways' chains (every r0 / 2) and this far beside them
P6_MARK_STEP = 300         # ... and inside every footprint with a mark, on a grid of about this many points each
P6_GRID_M, P6_GRID_MAX = 2.0, 20000   # ... and a grid this fine (coarser past this many points) over the ways' hull
P8_STEP_M = 0.2            # the heading along a walk: read every this far
P8_EXCESS_DEG = 45.0       # ... the told turn differs from the robot's by at most this over one step (``p8_error``)
P8_HUB_DEG = 1.0           # inside a hub's hull, facing an exit's point r0 past its port is told facing its drawn place
P7_BESIDE_M = 1.0          # where the rarer sign lies on a drawn way, a robot this far left and right of it is told
P7_BESIDE_PX = 10.0        # ... on the wrong side of the drawn line by at most this (Gemini's bar, the coordinator's)
P9_FRAME_PX = 1.0          # ground whose warp place is in the frame is told at most this far outside it
P9_BACK_M = 0.1            # the inverse returns the ground within this (m), outside the named regions
P9_BACK_PX = 1.0           # ... and the told place of what it returns lies within this of the map point (px)
P6_HEAVY = 0.05            # ... and over the drawn things carrying at least this share of the told place's weight there
P6_HUB_R0 = 3.0            # the forced scale also takes (hub pin, pin of a line leaving that hub) pairs this near (r0)
GATE_POINTS = 2000         # the dense ground's inverse and other samples: at most this many a level
P8_STEPS_MAX = 40000       # the heading along walks: every step, a fixed sample beyond this many a level
BACK_POINTS = 1000         # the inverse: at most this many points a level (a fixed sample)
HUB_POINTS = 40            # the heading inside a hub's hull: at most this many points a hub

# Each level's pinned state ("<area> <level>", the area by its short name: BUDAPEST1, N02; ``pinned_key`` makes the key
# from any name a caller holds): P2
# and P4 as a4ddde71's told place has them (its own code, from a clean export of a4ddde71 under the import guard, on the
# store of record of 18 Dec: maps cr/maps', rows those pinned at cr/rows 9be2dc2c, I24's c8cd76eb;
# reports/W1b/p2p4_a4dd.py, its output tmp/reader/q4/p2p4_a4dd.jsonl, all 35 levels by one code file);
# ``against_pinned`` fails a level where either gets worse. P7's folds outside the named regions are held to none here
# (the target stays none); their counts as track A's told place has them are pinned by the store test
# (runner/test_told_areas.py), so that none gets worse.
PINNED: dict = {
    "BUDAPEST1 L0": {"P2_deg": [0.0, 0.01, 17.99], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "BUDAPEST1 L1": {"P2_deg": [0.0, 0.01, 17.99], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "BUDAPEST1 L2": {"P2_deg": [0.0, 0.0, 35.13], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "BUDAPEST1 L3": {"P2_deg": [0.0, 0.0, 18.93], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "BUDAPEST1 L4": {"P2_deg": [0.0, 0.0, 43.49], "P2_over_45_count": 0, "P4_longest_still_m": 11.0},
    "D L0": {"P2_deg": [0.0, 0.0, 8.3], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "D L1": {"P2_deg": [0.0, 0.0, 8.3], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "D L2": {"P2_deg": [0.0, 0.0, 129.02], "P2_over_45_count": 1, "P4_longest_still_m": 0.0},
    "D L3": {"P2_deg": [0.0, 0.0, 91.01], "P2_over_45_count": 2, "P4_longest_still_m": 0.0},
    "D L4": {"P2_deg": [0.0, 0.0, 122.33], "P2_over_45_count": 1, "P4_longest_still_m": 0.0},
    "I13 L0": {"P2_deg": [0.0, 0.0, 3.93], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I13 L1": {"P2_deg": [0.0, 0.0, 3.93], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I13 L2": {"P2_deg": [0.0, 0.0, 6.3], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I13 L3": {"P2_deg": [0.0, 0.66, 8.51], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I13 L4": {"P2_deg": [0.0, 0.0, 36.94], "P2_over_45_count": 0, "P4_longest_still_m": 0.17},
    "I24 L0": {"P2_deg": [0.0, 0.01, 1.72], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I24 L1": {"P2_deg": [0.0, 0.01, 1.72], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I24 L2": {"P2_deg": [0.0, 0.16, 1.78], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I24 L3": {"P2_deg": [0.0, 1.32, 30.28], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I24 L4": {"P2_deg": [0.0, 5.0, 32.0], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I36 L0": {"P2_deg": [0.0, 0.01, 0.53], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I36 L1": {"P2_deg": [0.0, 0.01, 0.53], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I36 L2": {"P2_deg": [0.0, 0.52, 2.51], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I36 L3": {"P2_deg": [0.0, 4.87, 15.31], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "I36 L4": {"P2_deg": [0.0, 0.0, 0.0], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "N02 L0": {"P2_deg": [0.0, 0.0, 7.9], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "N02 L1": {"P2_deg": [0.0, 0.0, 7.9], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "N02 L2": {"P2_deg": [0.0, 0.0, 14.26], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "N02 L3": {"P2_deg": [0.0, 0.0, 16.95], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "N02 L4": {"P2_deg": [0.0, 0.0, 61.16], "P2_over_45_count": 1, "P4_longest_still_m": 0.17},
    "T1 L0": {"P2_deg": [0.0, 0.64, 14.41], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "T1 L1": {"P2_deg": [0.0, 0.64, 14.41], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "T1 L2": {"P2_deg": [0.0, 0.0, 23.34], "P2_over_45_count": 0, "P4_longest_still_m": 0.0},
    "T1 L3": {"P2_deg": [0.0, 0.0, 89.7], "P2_over_45_count": 2, "P4_longest_still_m": 0.0},
    "T1 L4": {"P2_deg": [0.0, 0.0, 12.59], "P2_over_45_count": 0, "P4_longest_still_m": 0.5},
}


def _q(v) -> Optional[list]:
    v = np.asarray(v, float)
    if not len(v):
        return None
    return [round(float(np.median(v)), 2), round(float(np.percentile(v, 95)), 2), round(float(v.max()), 2)]


def _wrap180(a):
    return (np.asarray(a, float) + 180.0) % 360.0 - 180.0


def level_files(truth_dir, level: str) -> dict:
    t = Path(truth_dir)
    return {"warp": t / level / "warp.json", "drawn_graph": t / level / "drawn_graph.json",
            "labels": t / level / "labels.json", "marks": t / level / "marks.json",
            "georef": t / level / "georef.json", "gstar": t / "gt_graph" / "gt_graph.json", "area": t / "area.json"}


def engine_files(level_dir) -> dict:
    """A level's files as the map engine writes them (``<run>/area_<A>/out/truth/area_<A>/<L>/``: ``warp.json``,
    ``drawn_graph_PRIVATE.json``, ``labels_PRIVATE.json``, ``georef_PRIVATE.json`` for its marks, until W3's
    ``marks.json``)."""
    t = Path(level_dir)
    return {"warp": t / "warp.json", "drawn_graph": t / "drawn_graph_PRIVATE.json", "labels": t / "labels_PRIVATE.json",
            "marks": t / "marks.json" if (t / "marks.json").is_file() else t / "georef_PRIVATE.json",
            "georef": t / "georef_PRIVATE.json"}


def episodes(truth_dir, level: str, split: Optional[str] = None) -> List[dict]:
    """The level's episode rows (every split's, or ``split``'s), their goal decoded."""
    out = []
    root = Path(truth_dir) / "episodes"
    for path in sorted(root.glob(f"{split or '*'}/episodes.jsonl")):
        for line in jsonl_lines(path.read_text()):
            if line.strip():
                row = json.loads(line)
                if isinstance(row.get("goal"), str):
                    row["goal"] = json.loads(row["goal"])
                if row.get("map_level") == level:
                    out.append(row)
    return out


def load(truth_dir, level: str, r0_m: Optional[float] = None, rows: Sequence[dict] = (), marks=None,
         files: Optional[Mapping] = None) -> LevelDrawing:
    """The level's drawing as the oracle source builds it, at r0 (default: the rows' one success radius); its marks
    ``marks`` (default: the level's ``marks.json`` when there is one), ``files`` in place of ``level_files``."""
    if r0_m is None:
        radii = {float(r["goal"]["success_radius_m"]) for r in rows if (r.get("goal") or {}).get("success_radius_m")}
        r0_m = radii.pop() if len(radii) == 1 else R0_DEFAULT_M
    f = dict(level_files(truth_dir, level), **(files or {}))
    if marks is None and Path(f["marks"]).is_file():
        marks = f["marks"]
    georef = f.get("georef")
    return LevelDrawing.from_files(f["warp"], f["drawn_graph"], f["gstar"],
                                   labels=f["labels"] if Path(f["labels"]).is_file() else None, r0_m=r0_m,
                                   marks=marks, landmarks=f["area"] if Path(f["area"]).is_file() else None,
                                   body=georef if georef is not None and Path(georef).is_file() else None)


def _node_arcs(d: LevelDrawing, way) -> np.ndarray:
    """The arc lengths along a way's chain of the G* nodes it passes (within 1 mm of it), its ends included."""
    G = np.asarray(list(d.gpos.values()), float).reshape(-1, 2)
    if not len(G) or len(way.chain) < 2:
        return np.zeros(0)
    on = G[seg_dist(G, way.chain) <= 1e-3]
    return np.unique(np.r_[0.0, [foot(way.chain, q)[0] for q in on], way.L])


def ways_gates(d: LevelDrawing) -> dict:
    """P1 and P2 (module text): P1 at the chain's points every r0 / 2, halfway between each two of the sheet's samples
    on the way and at each G* node it passes (reported apart: ``P1_between_pins_px``, ``P1_at_nodes_px``, and the
    worst node of each way, ``P1_nodes_worst``); P2 every r0 / 2."""
    r0 = d.r0
    ways = d.sheet()["ways"]
    out = {}
    p1, p1_ports, p1_at, p1_mid, p1_node, node_worst, p2 = [], [], [], [], [], [], []
    hubs = set(d.merged) | {n for n in d.uv if d.rim(n) > d.tau}
    out["rimmed_nodes"] = sorted(hubs)
    for e in d.ids:
        way = ways[e]
        if way.L <= 0:
            continue
        s = np.unique(np.r_[np.arange(0.0, way.L, r0 / 2.0), way.L])
        ps = getattr(way, "pin_s", way.s)                    # the sheet's samples on the way (finer where close)
        s_mid = 0.5 * (ps[:-1] + ps[1:])
        s_node = _node_arcs(d, way)
        s_all = np.r_[s, s_mid, s_node]
        kind = np.r_[np.zeros(len(s), int), np.ones(len(s_mid), int), np.full(len(s_node), 2)]
        P = _at(way.chain, s_all)
        off = seg_dist(d.told_px(P), way.line)
        port = ((s_all < r0 / 6.0) & (way.u in hubs)) | ((s_all > way.L - r0 / 6.0) & (way.v in hubs))
        p1 += off[~port].tolist()
        p1_ports += off[port].tolist()
        p1_mid += off[~port & (kind == 1)].tolist()
        p1_node += off[~port & (kind == 2)].tolist()
        if (kind == 2).any():
            k = int(np.flatnonzero(kind == 2)[np.argmax(off[kind == 2])])
            node_worst.append([round(float(off[k]), 1), e, round(float(s_all[k]), 1), bool(port[k])])
        p1_at += [(float(off[k]), e, round(float(s_all[k]), 1), P[k]) for k in np.flatnonzero(~port)
                  if off[k] > P1_P95_PX]
        for s0, a in zip(s, P[:len(s)]):
            for sign in (1, -1):
                s1 = s0 + sign * r0 / 6.0
                if s1 < -1e-9 or s1 > way.L + 1e-9:
                    continue
                b = _at(way.chain, [s1])[0]
                A, B = way.drawn([s0, s1])
                ia, ib = d.to_map(np.vstack([a, b]))
                if (np.hypot(*(B - A)) < 1.0 or np.hypot(*(b - a)) < P2_FOLD * r0 / 6.0
                        or np.hypot(*(B - A)) < P2_FOLD * np.hypot(*(ib - ia))):
                    continue                        # too short drawn, or the chain or its drawing folds back there
                yaw = math.degrees(math.atan2(b[1] - a[1], b[0] - a[0]))
                err = abs(float(_wrap180(d.pose(a[0], a[1], yaw)["heading_map_deg"] - map_bearing(A, B))))
                p2.append((err, e, round(float(s0), 1), sign))
    e2 = np.array([x[0] for x in p2])
    out["P1_points"] = len(p1)
    out["P1_px"] = _q(p1)
    out["P1_between_pins_px"] = _q(p1_mid)
    out["P1_at_nodes_px"] = _q(p1_node)
    out["P1_hub_ports_px"] = _q(p1_ports)
    out["P1_share_over_3px"] = round(float(np.mean(np.asarray(p1) > 3.0)), 4) if p1 else None
    out["P1_worst"] = [[e, s0, round(px, 1), _footprint_m(d, q)] for px, e, s0, q in
                       sorted(p1_at, key=lambda x: -x[0])[:10]]
    out["P1_nodes_worst"] = sorted(node_worst, reverse=True)[:5]
    out["P2_deg"] = _q(e2)
    over = sorted((x for x in p2 if x[0] > P2_MAX_DEG), reverse=True)
    out["P2_over_45"] = [[x[1], x[2], x[3], round(x[0], 1)] for x in over[:20]]
    out["P2_over_45_count"] = len(over)
    out["P2_worst"] = [[x[1], x[2], x[3], round(x[0], 1)] for x in sorted(p2, reverse=True)[:5]]
    out["_P1_ok"] = bool(p1) and out["P1_px"][1] <= P1_P95_PX and out["P1_px"][2] <= P1_MAX_PX
    out["_P2_ok"] = (not len(e2)) or (out["P2_deg"][0] < P2_MEDIAN_DEG and out["P2_deg"][1] < P2_P95_DEG
                                      and not over)
    return out


def p4(d: LevelDrawing, rows: Sequence[dict]) -> dict:
    """P4 (module text): along each episode's reference route in steps of r0 / 6, the told place's steps (px; the
    warp's beside them), the worst, and the longest stretch over which it does not move (m)."""
    steps, wsteps, worst, frozen = [], [], [], 0.0
    step_m = d.r0 / 6.0
    for r in rows:
        line = np.asarray(r["reference_route"]["polyline"], float)
        if len(line) < 2:
            continue
        Q = _at(line, np.arange(0.0, arc(line)[-1] + 1e-9, step_m))
        st = np.hypot(*np.diff(d.told_px(Q), axis=0).T)
        steps += st.tolist()
        wsteps += np.hypot(*np.diff(d.to_map(Q), axis=0).T).tolist()
        k = int(np.argmax(st)) if len(st) else 0
        if len(st):
            worst.append([round(float(st[k]), 1), r["episode_id"], round(k * step_m, 1)])
        run = best = 0.0
        for v in st:
            run = run + step_m if v < P4_STILL_PX else 0.0
            best = max(best, run)
        frozen = max(frozen, best)
    return {"P4_step_m": round(step_m, 3), "P4_step_px": _q(steps), "P4_warp_step_px": _q(wsteps),
            "P4_worst": sorted(worst, reverse=True)[:5], "P4_longest_still_m": round(frozen, 2)}


def p3(d: LevelDrawing, points: int = P3_POINTS, seed: int = 0) -> dict:
    """P3 (module text): a full turn on the spot every ``P3_YAW_STEP_DEG`` at points along the drawn ways and G*'s,
    round them, 1.5 r0 beside every line and round every hub's rim; and the time a pose takes."""
    r0 = d.r0
    ways = d.sheet()["ways"]
    out = {}
    pts = [_at(ways[e].chain, np.arange(0.0, ways[e].L + 1e-9, r0)) for e in d.ids if ways[e].L > 0]
    for g in d.gedges.values():
        line = np.asarray(g["polyline"], float).reshape(-1, 2)
        if len(line) > 1:
            pts.append(_at(line, np.arange(0.0, arc(line)[-1] + 1e-9, 2.0 * r0)))
    P = np.vstack(pts) if pts else np.zeros((0, 2))
    rng = np.random.default_rng(seed)
    if len(P):
        k = min(400, len(P))
        P = np.vstack([P, P[rng.integers(0, len(P), k)] + rng.normal(0.0, r0, (k, 2))])
    if len(P) > points:
        P = P[rng.choice(len(P), points, replace=False)]
    band_pts = _band_points(d, rng)            # always: 1.5 r0 beside every line, and round every hub's rim (R3, R5)
    P = np.vstack([P, band_pts]) if len(band_pts) else P
    yaws = np.arange(0.0, 360.0, P3_YAW_STEP_DEG)
    bad = []
    t0 = time.perf_counter()
    for p in P:
        h = np.array([d.pose(p[0], p[1], y)["heading_map_deg"] for y in yaws])
        st = _wrap180(np.diff(np.r_[h, h[:1]]))
        if not (np.all(st < 0) and abs(st.sum() + 360.0) < 1e-6):
            near = d.near_ways(p, 1e9)[:1]
            bad.append([near[0][1], round(near[0][0], 1)] if near else ["off", None])
    out["ms_per_pose"] = round((time.perf_counter() - t0) / max(1, len(P) * len(yaws)) * 1000.0, 3)
    out["P3_points"] = int(len(P))
    out["P3_band_points"] = int(len(band_pts))
    moving = P[rng.permutation(len(P))[:200]] + rng.normal(0.0, 0.05, (min(200, len(P)), 2)) if len(P) else P
    t1 = time.perf_counter()
    for k, q in enumerate(moving):                 # a new place each call: nothing kept from the last
        d.pose(q[0], q[1], float(k * 37 % 360))
    out["ms_per_moving_pose"] = round((time.perf_counter() - t1) / max(1, len(moving)) * 1000.0, 2)
    out["P3_not_one_turn"] = len(bad)
    out["P3_failing"] = bad[:10]
    return out


PIN_STEP = 0.01            # the pins' rounding step (P2 in degrees, P4 in metres): worse is more than one step worse


def pinned_key(area: Optional[str], level: str) -> Optional[str]:
    """A level's key in ``PINNED``: "<area> <level>", the area by its short name (I24). A caller may hold the area as
    the store names its folder (area_mlI24) or as a manifest names it (mlI24): each is the short name's key, so that
    no caller is compared with no pin by its spelling (Gemini's audit of 1c2928e9: ``--store`` and the one-level
    command gave mlI24 and found no pin on any level). None for no area."""
    if not area:
        return None
    name = str(area)
    for prefix in ("area_", "ml"):
        if name.startswith(prefix):
            name = name[len(prefix):]
    return f"{name} {level}"


def against_pinned(out: Mapping, key: Optional[str]) -> dict:
    """The gates held to a level's pinned state (``PINNED[key]``, key "<area> <level>", ``pinned_key``): P7's folds
    outside the named regions (their count on the dense ground and inside its cells, their share of it, the share of
    round 1's pose walk steps on such ground, the nearest drawn way's distance: none may get worse), P2 and P4 no
    worse than a4ddde71's on the level. Both sides of P2 and P4 are rounded to ``PIN_STEP``, so worse is more than
    one step worse (a value at a rounding edge may round either way on another machine). A level whose pin has P2
    and whose check has none fails ("P2 missing"), as does one with another count of numbers. A level not pinned is
    held to none for P7 and is not compared for P2 and P4."""
    pin = PINNED.get(key or "", {})
    bad = []
    p7 = pin.get("P7", {"folds": 0, "folds_in_cells": 0, "share": 0.0, "walk_steps_share": 0.0, "nearest_way_m": None})
    if out.get("P7_folds", 0) > p7["folds"] or out.get("P7_folds_in_cells", 0) > p7["folds_in_cells"]:
        bad.append("P7 count")
    if (out.get("P7_share") or 0.0) > p7["share"] + 1e-9 or \
            (out.get("P7_walk_steps_share") or 0.0) > p7["walk_steps_share"] + 1e-9:
        bad.append("P7 share")
    near, pinned_near = out.get("P7_nearest_way_m"), p7["nearest_way_m"]
    if near is not None and (pinned_near is None or near < pinned_near - 1e-9):
        bad.append("P7 nearest way")
    if pin.get("P2_deg"):
        got = out.get("P2_deg")
        if not got or len(got) != len(pin["P2_deg"]):
            bad.append("P2 missing")
        elif any(a > b + PIN_STEP + 1e-9 for a, b in zip(got, pin["P2_deg"])) or \
                out.get("P2_over_45_count", 0) > pin.get("P2_over_45_count", 0):
            bad.append("P2 worse than a4ddde71")
    if "P4_longest_still_m" in pin and \
            (out.get("P4_longest_still_m") or 0.0) > pin["P4_longest_still_m"] + PIN_STEP + 1e-9:
        bad.append("P4 worse than a4ddde71")
    return {"pinned": key if key in PINNED else None, "pinned_worse": bad}


def check(d: LevelDrawing, rows: Sequence[dict] = (), points: int = P3_POINTS, seed: int = 0,
          ground: Optional[Ground] = None, level: str = "", truth_dir=None, walks: Sequence = (),
          area: Optional[str] = None) -> dict:
    """Every gate and every reported number on one level (module text); ``area`` names the level's pinned state
    (``PINNED``, "<area> <level>"; by any of the area's names, ``pinned_key``)."""
    out = {"plain": bool(d.plain), "r0_m": d.r0, "lines": len(d.ids), "built_with": d.built_with}
    out.update(ways_gates(d))
    rng = np.random.default_rng(seed)
    out.update(p3(d, points, seed))
    out.update(p4(d, rows))
    out.update(marks_read(d))
    out.update(continuity(d, rng))
    if truth_dir is not None:
        out.update(start_back(d, rows, truth_dir, level))
    out.update(p5(d, rows, ground, level))
    routes = [(r.get("episode_id"), np.asarray(r["reference_route"]["polyline"], float)) for r in rows
              if len((r.get("reference_route") or {}).get("polyline") or []) > 1]
    out.update(sheet_gates(d, walks, ground, level, routes=routes))
    key = pinned_key(area, level)
    out.update(against_pinned(out, key))
    worse = out["pinned_worse"]
    p2_abs = out.pop("_P2_ok")
    out["P2_abs_ok"] = p2_abs                      # the absolute bars, reported; the gate is parity with a4ddde71
    p2_pinned = "P2_deg" in PINNED.get(key or "", {})
    out["passes"] = {
        "P1": out.pop("_P1_ok"), "P2": (not any(w.startswith("P2") for w in worse)) if p2_pinned else p2_abs,
        "P3": not out["P3_not_one_turn"], "P4": not any(w.startswith("P4") for w in worse),
        "C": not out["C_jumps"],
        "P6": not out["P6_fail"] and not out["P6_walk_fail"] and not out["P6_hub_fail"]
              and not out.get("P6_walk_steps_over") and not out.get("P6_routes_over"),
        "P7": not any(w.startswith("P7") for w in worse), "P7b": not out["P7_beside_fail"],
        "P8": not out["P8_fail"],                      # the hub-facing reads (P8_hub_fail) are stated
        "P9": not out["P9_out"] and not out["P9_back_fail"] and not out.get("P9_back_px_fail")}
    if "S_fail" in out:
        out["passes"]["S"] = not out["S_fail"]
    return out


def _pin_owners(d: LevelDrawing) -> np.ndarray:
    """Which drawn thing each of the sheet's pins (``sheet()["X"]``) belongs to: its way's id or ``hub:<node>``."""
    return np.asarray(d.sheet()["own"], dtype=object)


def p8_error(told_turn: float, robot_turn: float, dphi: float = 0.0) -> float:
    """P8's error over one walk step (deg): |wrap180(told turn - robot's turn - dphi)|. Every turn is in the map's
    heading convention (degrees clockwise on the map, as ``heading_map_deg``): the told turn is the told heading's
    change, the robot's the warp's heading's change for its yaw (``warp_pose``; a robot turning left, its yaw growing,
    turns the map heading the way the warp draws it). ``dphi`` is the change, between the step's two feet on one way,
    of phi = (the way's drawn direction - its true direction, through the warp) at the robot's foot (``_p8_dphi``; 0
    off a way). On a way whose true line bends +58 deg where its drawn line runs straight (dphi = +58), a told turn
    of +58 gives 0 and passes; one of -58 gives 116 and fails."""
    return abs(float(_wrap180(told_turn - robot_turn - dphi)))


def _p8_scope(d: LevelDrawing, p, here: Mapping):
    """(way, foot's arc length) where a robot at world point p is on one way in P8's sense (the coordinator's of 18
    Dec, Gemini's note 62): within r0 of a single drawn way, not in a tie (the two nearest lines or hubs within
    ``TIE_R0`` r0 of each other) and not within r0 of a hub; else None. ``here`` is the drawing's reading at p
    (``pose``'s, with each line's and hub's distance)."""
    dist = dict(here.get("dist") or {})
    if not dist or here.get("key") != (float(p[0]), float(p[1])):
        return None
    lines = sorted((v, k[5:]) for k, v in dist.items() if k.startswith("line ") and v <= d.r0)
    if len(lines) != 1:
        return None
    if any(k.startswith("hub ") and v <= d.r0 for k, v in dist.items()):
        return None
    for n, (hull, _) in d.sheet()["hubs"].items():
        if hull_dist(hull, p) <= d.r0:
            return None
    near2 = sorted(v for v in dist.values() if v <= 2.0 * d.r0)[:2]
    if len(near2) == 2 and near2[1] - near2[0] < TIE_R0 * d.r0:
        return None
    e = lines[0][1]
    for _, ee, s in d.near_ways(p, d.r0):
        if ee == e:
            return e, float(s)
    return None


def _p8_phi(d: LevelDrawing, way, s: float, sign: int) -> Optional[float]:
    """phi at a foot: the drawn line's direction minus the chain's direction through the warp (map degrees), read
    between the points ``along_points`` reads the line's direction between, forward (``sign`` 1) or back."""
    ab = d.along_points(way, s, sign)
    if ab is None:
        return None
    a, b, A, B = ab
    ia, ib = d.to_map(np.vstack([a, b]))
    return float(_wrap180(map_bearing(A, B) - map_bearing(ia, ib)))


def _p8_dphi(d: LevelDrawing, e: str, s_a: float, s_b: float, robot_heading_map: float) -> Optional[float]:
    """The change of phi along way ``e`` from the foot at s_a to the foot at s_b, both read the way (forward or back)
    whose true direction lies nearer the robot's map heading at the first foot."""
    way = d.sheet()["ways"][e]
    best = None
    for sign in (1, -1):
        ab = d.along_points(way, s_a, sign)
        if ab is None:
            continue
        ia, ib = d.to_map(np.vstack(ab[:2]))
        dev = abs(float(_wrap180(map_bearing(ia, ib) - robot_heading_map)))
        if best is None or dev < best[0]:
            best = (dev, sign)
    if best is None:
        return None
    pa, pb = _p8_phi(d, way, s_a, best[1]), _p8_phi(d, way, s_b, best[1])
    if pa is None or pb is None:
        return None
    return float(_wrap180(pb - pa))


def _warp_sv(d: LevelDrawing, P, h: float = 0.05) -> np.ndarray:
    """The warp's singular values at each point (central differences of ``h`` m): (n, 2), largest first."""
    P = np.asarray(P, float).reshape(-1, 2)
    J = np.stack([(d.to_map(P + [h, 0.0]) - d.to_map(P - [h, 0.0])) / (2 * h),
                  (d.to_map(P + [0.0, h]) - d.to_map(P - [0.0, h])) / (2 * h)], axis=2)
    return np.linalg.svd(J, compute_uv=False)


class Forced:
    """The scale the drawing forces at a point (px per m; Gemini's definition, the coordinator's of 18 Dec, with its
    note 62's hub term): the largest of the warp's largest singular value there; the along-line scale of every drawn
    way whose samples lie within ``P6_NEAR_R0`` r0 of it (on the way's own samples every h: the finer samples where two
    things run close do not raise it); over pairs of pins (the sheet's samples: drawn ways and hubs) on different
    chains or hubs within that reach and at least their softening apart (the larger of the two: h, or the local one
    where two things run close), their drawn distance over their ground distance; and over pairs of a hub's pin and a
    pin of a line leaving that hub, both within ``P6_HUB_R0`` r0 of the point, the same. ``low`` the smallest of the
    first three; ``by`` the two things whose pair, or the way whose along-line scale, sets the largest. A property of
    the drawing: only what it draws counts."""

    def __init__(self, d: LevelDrawing):
        from scipy.spatial import cKDTree
        sh = d.sheet()
        self.d, self.h, self.R = d, float(sh["h"]), P6_NEAR_R0 * d.r0
        self.own = _pin_owners(d)
        self.soft = np.sqrt(np.asarray(sh["e2"], float))      # each pin's softening: h, or less where things run close
        self.X = np.asarray(sh["X"], float)
        self.Pd = d.to_map(self.X) + np.asarray(sh["C"], float)
        # the along-line scale on each way's own samples every h (finer samples where things run close do not raise it)
        AX, AL, AO = [], [], []
        for e, way in sh["ways"].items():
            if len(way.P) < 2:
                continue
            Pd = d.to_map(way.P) + way.C
            g = np.hypot(*np.diff(way.P, axis=0).T)
            a = np.where(g > 1e-9, np.hypot(*np.diff(Pd, axis=0).T) / np.maximum(g, 1e-12), np.nan)
            al = np.full(len(way.P), np.nan)
            al[:-1] = a
            al[1:] = np.fmax(al[1:], a)
            AX.append(way.P)
            AL.append(al)
            AO += [e] * len(way.P)
        AX = np.vstack(AX) if AX else np.zeros((0, 2))
        AL = np.concatenate(AL) if AL else np.zeros(0)
        keep = np.isfinite(AL)
        self.al_X, self.al_v, self.al_own = AX[keep], AL[keep], np.asarray(AO, dtype=object)[keep]
        self.tree = cKDTree(self.X) if len(self.X) else None
        self.al_tree = cKDTree(self.al_X) if len(self.al_X) else None
        # a hub's pins and the pins of the lines that leave it
        self.hub_of = np.asarray([str(o)[4:] if str(o).startswith("hub:") else "" for o in self.own], dtype=object)
        leaves = {n: set(d.at_node[n]) for n in d.merged}
        self.leaves = {n: np.asarray([str(o) in es for o in self.own], bool) for n, es in leaves.items()}
        self.R_hub = P6_HUB_R0 * d.r0
        # the drawn things the told place reads from: each pin's weight, its thing
        self.w, self.e2 = np.asarray(sh["w"], float), np.asarray(sh["e2"], float)
        names, self.own_i = np.unique(self.own.astype(str), return_inverse=True)
        self.own_names = names.astype(object)

    def heavy(self, P, pins: str = "nearest") -> dict:
        """The forced scale's term over the drawn things the told place reads from at each point (the coordinator's
        of 18 Dec, W1's (i), Gemini's note 66): every two chains or hubs each carrying at least ``P6_HEAVY`` of the
        told place's weight there, at any distance; their pins nearest the point, drawn distance over ground distance
        (at least their softening apart). ``F`` (0 where fewer than two things carry that share), ``by``. ``pins``
        "ten" (each thing's ten pins nearest the point, every pair) or "mean" (each thing's weighted mean place) only
        for the sensitivity line printed once (W1b's report), never the gate."""
        P = np.asarray(P, float).reshape(-1, 2)
        F = np.zeros(len(P))
        by = np.full(len(P), "", dtype=object)
        n = len(self.own_names)
        for k, p in enumerate(P):
            Wt = self.w / (((self.X - p) ** 2).sum(1) + self.e2) ** (SHEET_POWER / 2)
            share = np.bincount(self.own_i, Wt, minlength=n) / Wt.sum()
            heavy = np.flatnonzero(share >= P6_HEAVY)
            if len(heavy) < 2:
                continue
            reps = []
            for t in heavy:
                idx = np.flatnonzero(self.own_i == t)
                dist = np.hypot(*(self.X[idx] - p).T)
                if pins == "mean":
                    wt = Wt[idx] / Wt[idx].sum()
                    reps.append((wt @ self.X[idx], wt @ self.Pd[idx], float(wt @ self.soft[idx]), t))
                    continue
                for i in idx[np.argsort(dist)[:10 if pins == "ten" else 1]]:
                    reps.append((self.X[i], self.Pd[i], float(self.soft[i]), t))
            for a in range(len(reps)):
                for b in range(a + 1, len(reps)):
                    if reps[a][3] == reps[b][3]:
                        continue
                    gw = float(np.hypot(*(reps[a][0] - reps[b][0])))
                    if gw < max(reps[a][2], reps[b][2]) or gw <= 1e-12:
                        continue
                    r = float(np.hypot(*(reps[a][1] - reps[b][1]))) / gw
                    if r > F[k]:
                        F[k], by[k] = r, f"{self.own_names[reps[a][3]]} / {self.own_names[reps[b][3]]} (heavy)"
        return {"F": F, "by": by}

    def bounds(self, P) -> dict:
        """Cheap bounds: ``F_low`` (the warp's and the along-line terms: the forced scale is at least this) and
        ``low_high`` (the smallest is at most this), so that only points near a bound need the pairs (``__call__``)."""
        P = np.asarray(P, float).reshape(-1, 2)
        sv = _warp_sv(self.d, P)
        hi, lo = sv[:, 0].copy(), sv[:, 1].copy()
        if self.al_tree is not None:
            for k, near in enumerate(self.al_tree.query_ball_point(P, self.R)):
                if near:
                    al = self.al_v[near]
                    hi[k] = max(hi[k], float(al.max()))
                    lo[k] = min(lo[k], float(al.min()))
        return {"F_low": hi, "low_high": lo}

    def __call__(self, P) -> dict:
        P = np.asarray(P, float).reshape(-1, 2)
        sv = _warp_sv(self.d, P)
        hi, lo = sv[:, 0].copy(), sv[:, 1].copy()
        by = np.full(len(P), "warp", dtype=object)
        if self.tree is None:
            return {"F": hi, "F_near": hi.copy(), "low": lo, "by": by}
        if self.al_tree is not None:
            for k, near in enumerate(self.al_tree.query_ball_point(P, self.R)):
                if near:
                    al = self.al_v[near]
                    j = int(np.argmax(al))
                    if al[j] > hi[k]:
                        hi[k], by[k] = float(al[j]), str(self.al_own[near[j]])
                    lo[k] = min(lo[k], float(al.min()))
        if self.leaves:                     # a hub pin and a pin of a line leaving that hub, both within 3 r0
            for k, near in enumerate(self.tree.query_ball_point(P, self.R_hub)):
                if not near:
                    continue
                near = np.asarray(near)
                for n, leaving in self.leaves.items():
                    hp = near[self.hub_of[near] == n]
                    lp = near[leaving[near]]
                    if not len(hp) or not len(lp):
                        continue
                    gw = np.hypot(self.X[hp, None, 0] - self.X[None, lp, 0], self.X[hp, None, 1] - self.X[None, lp, 1])
                    gm = np.hypot(self.Pd[hp, None, 0] - self.Pd[None, lp, 0],
                                  self.Pd[hp, None, 1] - self.Pd[None, lp, 1])
                    ok = gw >= np.maximum(self.soft[hp][:, None], self.soft[lp][None, :])
                    if not ok.any():
                        continue
                    r = np.where(ok, gm / np.maximum(gw, 1e-12), -1.0)
                    i, j = np.unravel_index(int(np.argmax(r)), r.shape)
                    if r[i, j] > hi[k]:
                        hi[k], by[k] = float(r[i, j]), f"hub:{n} / {self.own[lp[j]]}"
        for k, near in enumerate(self.tree.query_ball_point(P, self.R)):
            if not near:
                continue
            near = np.asarray(near)
            own = self.own[near]
            if len(set(own)) < 2:
                continue
            Xn, Pn = self.X[near], self.Pd[near]
            gw = np.hypot(Xn[:, None, 0] - Xn[None, :, 0], Xn[:, None, 1] - Xn[None, :, 1])
            gm = np.hypot(Pn[:, None, 0] - Pn[None, :, 0], Pn[:, None, 1] - Pn[None, :, 1])
            sn = self.soft[near]
            ok = (own[:, None] != own[None, :]) & (gw >= np.maximum(sn[:, None], sn[None, :]))
            if not ok.any():
                continue
            r = np.where(ok, gm / np.maximum(gw, 1e-12), -1.0)
            i, j = np.unravel_index(int(np.argmax(r)), r.shape)
            if r[i, j] > hi[k]:
                hi[k], by[k] = float(r[i, j]), f"{own[i]} / {own[j]}"
            lo[k] = min(lo[k], float(np.min(np.where(ok, r, np.inf))))
        near = hi.copy()
        hv = self.heavy(P)
        up = hv["F"] > hi
        hi[up], by[up] = hv["F"][up], hv["by"][up]
        return {"F": hi, "F_near": near, "low": lo, "by": by}


def _cell_grid(poly, g: float):
    """A grid of step ``g`` over a polygon: its points inside (the cells' corners) and, for each cell with a corner
    inside, the points a quarter, a half and three quarters across it (five a cell) that lie inside."""
    import shapely
    x0, y0, x1, y1 = poly.bounds
    X, Y = np.meshgrid(np.arange(x0 + g / 2, x1, g), np.arange(y0 + g / 2, y1, g))
    Q = np.c_[X.ravel(), Y.ravel()]
    Q = Q[shapely.contains_xy(poly, Q[:, 0], Q[:, 1])]
    off = g * np.array([[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75], [0.5, 0.5]])
    C = (Q[:, None, :] + off[None]).reshape(-1, 2) if len(Q) else np.zeros((0, 2))
    C = C[shapely.contains_xy(poly, C[:, 0], C[:, 1])] if len(C) else C
    return Q, C


def dense_ground(d: LevelDrawing, cells: bool = False):
    """The gates' dense ground, by set: the drawn ways' chains every r0 / 2, ``P6_BESIDE_M`` beside them (both sides),
    inside every footprint with a mark (a grid of about ``P6_MARK_STEP`` points each, at least 0.5 m apart), a grid of
    ``P6_GRID_M`` (at most ``P6_GRID_MAX`` points) over the hull of the chains and that far round it, and 0.25, 0.5,
    0.75 and 1 m round every hub pin (eight ways). With ``cells``, also the points inside each cell of each set
    (a quarter, a half and three quarters of the way between two points along a way; five inside each grid cell), by
    set: (sets, cells)."""
    from shapely.geometry import Polygon
    import shapely
    ways = d.sheet()["ways"]
    B, N, Bc, Nc = [], [], [], []
    for e in d.ids:
        way = ways[e]
        if way.L <= 0:
            continue
        s = np.unique(np.r_[np.arange(0.0, way.L, d.r0 / 2.0), way.L])
        sc = (s[:-1, None] + np.array([0.25, 0.5, 0.75])[None] * np.diff(s)[:, None]).ravel()
        for ss, BB, NN in ((s, B, N), (sc, Bc, Nc)):
            t = _at(way.chain, np.clip(ss + 0.05, 0.0, way.L)) - _at(way.chain, np.clip(ss - 0.05, 0.0, way.L))
            n = np.c_[-t[:, 1], t[:, 0]]
            ok = np.hypot(*n.T) > 1e-9
            BB.append(_at(way.chain, ss)[ok])
            NN.append(n[ok] / np.hypot(*n[ok].T)[:, None])
    stack = lambda L: np.vstack(L) if L else np.zeros((0, 2))   # noqa: E731
    B, N, Bc, Nc = stack(B), stack(N), stack(Bc), stack(Nc)
    sets, inner = {"on the ways": B}, {"on the ways": Bc}
    for b in P6_BESIDE_M:
        sets[f"{b:g} m beside the ways"] = np.vstack([B + b * N, B - b * N])
        inner[f"{b:g} m beside the ways"] = np.vstack([Bc + b * Nc, Bc - b * Nc])
    G, Gc = [], []
    for _, F, _, _ in d.pairs:
        poly = shapely.make_valid(Polygon(F))
        if poly.is_empty or poly.area <= 0:
            continue
        Q, C = _cell_grid(poly, max(0.5, math.sqrt(poly.area / P6_MARK_STEP)))
        G.append(Q)
        Gc.append(C)
    sets["in marked footprints"], inner["in marked footprints"] = stack(G), stack(Gc)
    chains = [ways[e].chain for e in d.ids if len(ways[e].chain)]
    if chains:
        hull = shapely.MultiPoint(np.vstack(chains)).convex_hull.buffer(max(P6_BESIDE_M))
        Q, C = _cell_grid(hull, max(P6_GRID_M, math.sqrt(hull.area / P6_GRID_MAX)))
    else:
        Q = C = np.zeros((0, 2))
    sets["grid over the ways' hull"], inner["grid over the ways' hull"] = Q, C
    pins = [d.hub_pins(n)[0] for n in d.merged]
    ang = np.radians(np.arange(0.0, 360.0, 45.0))
    U = np.c_[np.cos(ang), np.sin(ang)]
    ring = np.vstack([r * U for r in (0.25, 0.5, 0.75, 1.0)])
    H = stack([(X[:, None, :] + ring[None]).reshape(-1, 2) for X in pins])
    sets["round the hub pins"] = H
    if not cells:
        return sets
    ring_c = np.vstack([r * np.c_[np.cos(ang + math.pi / 8), np.sin(ang + math.pi / 8)] for r in (0.375, 0.625, 0.875)])
    inner["round the hub pins"] = stack([(X[:, None, :] + ring_c[None]).reshape(-1, 2) for X in pins])
    return sets, inner


def hub_pins_all(d: LevelDrawing) -> np.ndarray:
    """Every hub pin (world): the sheet's points of each hub drawn as one point (``LevelDrawing.hub_pins``)."""
    pins = [d.hub_pins(n)[0] for n in d.merged]
    return np.vstack(pins) if pins else np.zeros((0, 2))


def _exits(d: LevelDrawing, n: str, R: float) -> list:
    """Each line's exit at drawn node n: [(line id, "u" or "v", chain point (world) and drawn point (px) R m along it
    (at most half the line), that arc length)]; a line both of whose ends are at n gives two."""
    ways = d.sheet()["ways"]
    out = []
    for e in d.at_node[n]:
        w = ways[e]
        if w.L <= 0:
            continue
        r = min(R, 0.5 * w.L)
        for end, s in (("u", r), ("v", w.L - r)):
            if d.ends[e][0 if end == "u" else 1] == n:
                out.append((e, end, _at(w.chain, [s])[0], w.drawn([s])[0], s))
    return out


def _turning(seq: list) -> list:
    k = seq.index(min(seq))
    return seq[k:] + seq[:k]


def named_regions(d: LevelDrawing) -> list:
    """Where the drawing itself folds or collapses the ground, so that no reader can keep the told map's sign there:
    [kind, label, world polygon, detail] for
    - a hub drawn as one point (its G* nodes' hull and r0 round it: the drawing collapses it);
    - a node whose exits the drawing puts in another turning order than the warp's image of the ground (each exit's
      chain within 2 r0 of the node and the node's nodes, r0 round them);
    - two drawn lines crossing where their chains do not, or two chains crossing where their lines do not (each chain
      within 2 r0 of the place, r0 round them); lines that share a node do not cross there (within the node's rim and
      2 px of its drawn point).
    Where none of these is drawn the drawing keeps the ground's order: a homeomorphism takes each chain onto its drawn
    line (face by face), so a fold there is the reader's."""
    from shapely.geometry import LineString, MultiPoint, Point
    import shapely
    ways = d.sheet()["ways"]
    out = []
    for n in d.merged:
        out.append(["hub drawn as one point", str(n), MultiPoint([d.gpos[m] for m in d.members[n]]).convex_hull
                    .buffer(d.r0), None])
    for n in sorted(d.uv):
        pts = np.asarray([d.gpos[m] for m in d.members[n]], float)
        c = pts.mean(axis=0)
        rad = float(np.hypot(*(pts - c).T).max()) if len(pts) > 1 else 0.0
        ex = _exits(d, n, rad + d.r0)
        if len(ex) < 3:
            continue
        ci = d.to_map(c[None])[0]
        a_img = [math.atan2(*(d.to_map(x[2][None])[0] - ci)[::-1]) for x in ex]
        a_drn = [math.atan2(*(x[3] - d.uv[n])[::-1]) for x in ex]
        o_img = [f"{ex[i][0]}:{ex[i][1]}" for i in np.argsort(a_img)]
        o_drn = [f"{ex[i][0]}:{ex[i][1]}" for i in np.argsort(a_drn)]
        if _turning(o_img) != _turning(o_drn):
            hull = [Point(*q) for q in pts]
            for e, end, _, _, sx in ex:
                w = ways[e]
                keep = (w.s <= sx + 2 * d.r0) if end == "u" else (w.s >= sx - 2 * d.r0)
                hull += [Point(*q) for q in w.P[keep]]
            out.append(["exits in another turning order", str(n), MultiPoint(hull).convex_hull.buffer(d.r0),
                        {"image": o_img, "drawn": o_drn}])
    ids = [e for e in d.ids if ways[e].L > 0 and len(ways[e].line) > 1 and len(ways[e].chain) > 1]
    lines = [LineString(ways[e].line) for e in ids]
    chains = [LineString(ways[e].chain) for e in ids]

    def region(A, B, q_px=None, q_world=None):
        hull = []
        for w in (A, B):
            if q_px is not None:
                k = int(np.argmin(np.hypot(*(w.drawn(w.s) - q_px).T)))
            else:
                k = int(np.argmin(np.hypot(*(w.P - q_world).T)))
            keep = np.abs(w.s - w.s[k]) <= 2.0 * d.r0
            hull += [Point(*q) for q in w.P[keep]]
        return MultiPoint(hull).convex_hull.buffer(d.r0)

    def places(g):
        return [np.asarray(q.centroid.coords)[0] for q in getattr(g, "geoms", [g]) if not q.is_empty]

    for i in range(len(ids)):
        for j in range(i + 1, len(ids)):
            A, B = ways[ids[i]], ways[ids[j]]
            shared = {A.u, A.v} & {B.u, B.v}
            if lines[i].intersects(lines[j]):
                xs = places(lines[i].intersection(lines[j]))
                xs = [q for q in xs if all(float(np.hypot(*(q - d.uv[n]))) > d.rim(n) + 2.0 for n in shared)]
                ca = chains[i].intersects(chains[j]) and not shared
                for q in ([] if ca else xs):
                    out.append(["lines drawn crossing", f"{ids[i]} x {ids[j]}", region(A, B, q_px=q),
                                {"drawn_px": [round(float(v), 1) for v in q]}])
            if chains[i].intersects(chains[j]) and not shared:
                xs = places(chains[i].intersection(chains[j]))
                if not lines[i].intersects(lines[j]):
                    for q in xs:
                        out.append(["chains crossing, lines not", f"{ids[i]} x {ids[j]}", region(A, B, q_world=q),
                                    {"world": [round(float(v), 1) for v in q]}])
    return out


def _jac(fn, P, h: float):
    """The map's Jacobian at each point by central differences of ``h`` m: its singular values (n, 2) and sign."""
    J = np.stack([(fn(P + [h, 0.0]) - fn(P - [h, 0.0])) / (2 * h), (fn(P + [0.0, h]) - fn(P - [0.0, h])) / (2 * h)],
                 axis=2)
    return np.linalg.svd(J, compute_uv=False), np.sign(np.linalg.det(J))


def _inside_frame_px(T, W: float, H: float) -> np.ndarray:
    """How far each map point lies outside the frame (px; 0 inside)."""
    dx = np.maximum(np.maximum(-T[:, 0], T[:, 0] - W), 0.0)
    dy = np.maximum(np.maximum(-T[:, 1], T[:, 1] - H), 0.0)
    return np.hypot(dx, dy)


def _side_px(line, T) -> np.ndarray:
    """Each map point's signed distance from a drawn line (px): positive on its left as the line runs (the sign of the
    cross product of the nearest segment's direction and the point's offset from it)."""
    L = np.asarray(line, float).reshape(-1, 2)
    T = np.asarray(T, float).reshape(-1, 2)
    A, AB = L[:-1], np.diff(L, axis=0)
    L2 = np.maximum(np.einsum("ij,ij->i", AB, AB), 1e-12)
    t = np.clip(((T[:, None, :] - A[None]) * AB[None]).sum(-1) / L2[None], 0.0, 1.0)
    F = A[None] + t[..., None] * AB[None]
    dist = np.hypot(*(T[:, None, :] - F).transpose(2, 0, 1))
    k = np.argmin(dist, axis=1)
    i = np.arange(len(T))
    cross = AB[k, 0] * (T[:, 1] - F[i, k, 1]) - AB[k, 1] * (T[:, 0] - F[i, k, 0])
    return np.sign(cross) * dist[i, k]


def _beside(d: LevelDrawing, P) -> dict:
    """Of the points ``P`` (world; where the told map has the rarer sign), those on a drawn way's chain (within 1 cm):
    a robot ``P7_BESIDE_M`` left and right of the way there, told on which side of the drawn line and how far; the
    side the warp puts it on is the right one. Fails where one is told on the wrong side by more than
    ``P7_BESIDE_PX``."""
    ways = d.sheet()["ways"]
    rec, worst = [], 0.0
    for q in np.asarray(P, float).reshape(-1, 2):
        near = d.near_ways(q, 0.01)
        if not near:
            continue
        _, e, s0 = near[0]
        way = ways[e]
        a, b = _at(way.chain, [max(0.0, s0 - 0.05), min(way.L, s0 + 0.05)])
        t = (b - a) / max(float(np.hypot(*(b - a))), 1e-12)
        n = np.array([-t[1], t[0]])
        for side, name in ((1.0, "left"), (-1.0, "right")):
            r = q + side * P7_BESIDE_M * n
            Wq, Wr = d.to_map(np.vstack([q, r]))
            want = np.sign(_side_px(d.to_map(way.chain), [Wr])[0])          # the side the warp puts it on
            got = float(_side_px(way.line, d.told_px(r))[0])
            wrong = abs(got) if want != 0 and np.sign(got) == -want else 0.0
            worst = max(worst, wrong)
            rec.append([e, round(float(s0), 1), name, round(got, 1), round(wrong, 1)])
    fails = [x for x in rec if x[4] > P7_BESIDE_PX]
    return {"P7_beside_checked": len(rec), "P7_beside_wrong_px_max": round(worst, 1), "P7_beside_fail": len(fails),
            "P7_beside_worst": sorted(rec, key=lambda x: -x[4])[:5]}


def _walk_points(walks: Sequence, step: float) -> list:
    """Each walk read every ``step`` m along its path: [(id, points (n, 2), arc length of each)]."""
    out = []
    for wid, path in walks:
        Q = np.asarray(path, float)[:, :2]
        if len(Q) < 2:
            continue
        L = float(arc(Q)[-1])
        if L < step:
            continue
        s = np.arange(0.0, L + 1e-9, step)
        out.append((str(wid), _at(Q, s), s))
    return out


P6_BANDS_R0 = (1.0, 2.0, 4.0)    # P6 reported in bands of the distance to the nearest pin: [0, r0], (r0, 2 r0], ...
P6_BAND_NAMES = ("[0, r0]", "(r0, 2 r0]", "(2 r0, 4 r0]", "beyond 4 r0")


class _Ratios:
    """P6's ratio at points: the largest over ``P6_STEPS_M`` of the told map's largest singular value, over the forced
    scale (``Forced``: ``F``, with the drawn things the told place reads from) and over its first form (``F_near``,
    the pins within ``P6_NEAR_R0`` r0 and the hub term alone). ``ub`` bounds both from above (over ``F_low``); the
    exact ones are filled where they may pass ``P6_C`` and, through ``top``, where a band's largest is asked for."""

    def __init__(self, d: LevelDrawing, forced, P, sv=None, F_low=None):
        self.d, self.forced = d, forced
        self.P = np.asarray(P, float).reshape(-1, 2)
        if sv is None:
            sv = np.max([_jac(d.told_px, self.P, h)[0][:, 0] for h in P6_STEPS_M], axis=0) if len(self.P) else \
                np.zeros(0)
        if F_low is None:
            F_low = forced.bounds(self.P)["F_low"] if len(self.P) else np.zeros(0)
        self.sv, self.ub = np.asarray(sv, float), np.asarray(sv, float) / np.maximum(F_low, 1e-9)
        self.r, self.rn = np.full(len(self.P), np.nan), np.full(len(self.P), np.nan)
        self.F, self.by = np.full(len(self.P), np.nan), np.full(len(self.P), "", dtype=object)
        self.fill(np.flatnonzero(self.ub > P6_C))

    def fill(self, idx):
        idx = np.asarray(idx, int)
        idx = idx[np.isnan(self.r[idx])]
        for k in range(0, len(idx), 256):
            j = idx[k:k + 256]
            f = self.forced(self.P[j])
            self.F[j], self.by[j] = f["F"], f["by"]
            self.r[j] = self.sv[j] / np.maximum(f["F"], 1e-9)
            self.rn[j] = self.sv[j] / np.maximum(f["F_near"], 1e-9)

    def over(self, near: bool = False) -> np.ndarray:
        r = self.rn if near else self.r
        return np.nan_to_num(r, nan=0.0) > P6_C

    def top(self, mask) -> tuple:
        """The exact largest ratio under both forms among the points of ``mask`` (and the index of the first)."""
        idx = np.flatnonzero(mask)
        if not len(idx):
            return None, None, None
        order = idx[np.argsort(-self.ub[idx])]
        best = -np.inf
        for k in range(0, len(order), 64):
            if self.ub[order[k]] <= best:
                break
            self.fill(order[k:k + 64])
            best = max(best, float(np.nanmax(self.r[order[:k + 64]])))
        done = order[~np.isnan(self.r[order])]
        i = int(done[np.argmax(self.r[done])])
        return float(self.r[i]), float(np.nanmax(self.rn[done])), i


def blend_bound(d: LevelDrawing, P) -> np.ndarray:
    """The sheet's own bound on its corrections' Jacobian at points P (px per m): the told place is the warp's plus a
    power-p blend of the pins' corrections c_i with weights w_i, whose gradient sum_i w_i (c_i - c_bar) grad(ln phi_i)
    (sum_i w_i (c_i - c_bar) = 0) is at most p D / d_min, D the weighted mean of |c_i - c_bar| and d_min the distance
    to the nearest pin (the softening only lowers it). True of every such blend on any input: what the sheet is, not
    a jump gate (the coordinator's and Gemini's of 18 Dec)."""
    sh = d.sheet()
    P = np.asarray(P, float).reshape(-1, 2)
    out = np.zeros(len(P))
    for k, p in enumerate(P):
        D2 = ((sh["X"] - p) ** 2).sum(1)
        Wt = sh["w"] / (D2 + sh["e2"]) ** (SHEET_POWER / 2)
        Wt = Wt / Wt.sum()
        cbar = Wt @ sh["C"]
        D = float(Wt @ np.hypot(*(sh["C"] - cbar).T))
        out[k] = SHEET_POWER * D / max(math.sqrt(float(D2.min())), 1e-12)
    return out


def _p6_points(d: LevelDrawing, forced, Q):
    """P6 at world points (a walk's poses, a route's points), each distinct point read once: (over, over under the
    first form, ratio, ratio under the first form), per point."""
    Q = np.asarray(Q, float).reshape(-1, 2)
    if not len(Q):
        z = np.zeros(0)
        return z.astype(bool), z.astype(bool), z, z
    U, inv = np.unique(np.round(Q, 3), axis=0, return_inverse=True)
    inv = np.asarray(inv).reshape(-1)
    R = _Ratios(d, forced, U)
    r, rn = np.nan_to_num(R.r, nan=0.0), np.nan_to_num(R.rn, nan=0.0)
    return R.over()[inv], R.over(near=True)[inv], r[inv], rn[inv]


def _p6_bands(d: LevelDrawing, R: "_Ratios", px02, warp_sv, walks: Sequence = (), routes: Sequence = ()) -> dict:
    """P6 as the coordinator fixed it on 18 Dec (W1's (i), Gemini's note 66), reported: in bands of the distance to
    the nearest pin, the dense points, those over ``P6_C`` and the largest ratio under the forced scale and under its
    first form (``F_near``: the pins within 2 r0 and the hub term, which left open ground to the warp alone), the
    largest singular value (px per m) and the largest told move over a 0.2 m step (px); beyond r0 the worst points
    with the sheet's own smooth bound (``blend_bound``); the share of round 1's pose walk steps and of the prepared
    trips' reference routes over C (each under both forms), with the largest on one trip, and where they are."""
    from scipy.spatial import cKDTree
    sh = d.sheet()
    dn = cKDTree(sh["X"]).query(R.P)[0]
    edges = [0.0] + [k * d.r0 for k in P6_BANDS_R0] + [math.inf]
    over, over_n = R.over(), R.over(near=True)
    bands = {}
    for k, nm in enumerate(P6_BAND_NAMES):
        m = (dn > edges[k] if k else dn >= 0.0) & (dn <= edges[k + 1])
        rmax, rnmax, i = R.top(m)
        rec = {"points": int(m.sum()), "over": int((m & over).sum()), "over_first_form": int((m & over_n).sum()),
               "ratio_max": None if rmax is None else round(rmax, 2),
               "ratio_max_first_form": None if rnmax is None else round(rnmax, 2),
               "sv_max": round(float(R.sv[m].max()), 1) if m.any() else None,
               "px_per_0.2m_max": round(float(px02[m].max()), 1) if m.any() else None}
        idx = np.flatnonzero(m & over)
        if len(idx):
            idx = idx[np.argsort(-R.r[idx])][:5]
            bb = blend_bound(d, R.P[idx])
            rec["worst"] = [{"x": round(float(R.P[i, 0]), 1), "y": round(float(R.P[i, 1]), 1),
                             "ratio": round(float(R.r[i]), 2), "pin_m": round(float(dn[i]), 2),
                             "sv": round(float(R.sv[i]), 1), "warp_sv": round(float(warp_sv[i]), 1),
                             "F": round(float(R.F[i]), 1), "by": str(R.by[i]),
                             "blend_bound": round(float(b), 1), "px_per_0.2m": round(float(px02[i]), 1)}
                            for i, b in zip(idx, bb)]
        bands[nm] = rec
    out = {"P6_bands": bands,
           "P6_fail": int((over & (dn <= d.r0)).sum()),
           "P6_open_over": int((over & (dn > d.r0)).sum()),
           "P6_open_over_first_form": int((over_n & (dn > d.r0)).sum()),
           "P6_over_first_form": int(over_n.sum())}
    for key, items, ws in (("walk_steps", walks, None), ("routes", routes, 0.2)):
        n = nf = nfn = 0
        most, where = [0.0, None], []
        for tid, path in items:
            Q = np.asarray(path, float)
            if ws is None:
                Q = Q[:, :2]
            else:
                Q = Q.reshape(-1, 2)
                if len(Q) < 2 or arc(Q)[-1] < ws:
                    continue
                Q = _at(Q, np.arange(ws / 2, arc(Q)[-1], ws))
            if not len(Q):
                continue
            f, fn, r, _ = _p6_points(d, R.forced, Q)
            n, nf, nfn = n + len(Q), nf + int(f.sum()), nfn + int(fn.sum())
            if f.mean() > most[0]:
                most = [round(float(f.mean()), 5), str(tid)]
            for i in np.flatnonzero(f)[:3]:
                where.append([str(tid), round(float(Q[i, 0]), 2), round(float(Q[i, 1]), 2), round(float(r[i]), 2)])
        out[f"P6_{key}"] = int(n)
        out[f"P6_{key}_over"] = int(nf)
        out[f"P6_{key}_over_share"] = round(nf / n, 5) if n else None
        out[f"P6_{key}_over_share_first_form"] = round(nfn / n, 5) if n else None
        out[f"P6_{key}_over_most_on_one"] = most
        out[f"P6_{key}_over_where"] = sorted(where, key=lambda w: -w[3])[:10]
    return out


def sheet_gates(d: LevelDrawing, walks: Sequence = (), ground: Optional["Ground"] = None, level: str = "",
                sets: Optional[Mapping] = None, routes: Sequence = (), cells: Optional[Mapping] = None) -> dict:
    """The told place's gates in absolute form (the coordinator's of 18 Dec; the forced scale Gemini's): on the dense
    ground (``dense_ground``) and along ``walks`` ([id, (n, 3) world path with the robot's yaw] each, round 1's poses
    on L2 to L4).
    - P6, no jump: at steps of ``P6_STEPS_M``, the told map's largest singular value at most ``P6_C`` times the scale
      the drawing forces (``Forced``); along a walk read every 0.05 m, each step of 0.05, 0.2 and 1.0 m told at most C
      times the forced scale at its middle times the step, plus ``P6_WALK_PX``; the mirror (the smallest singular value
      under the smallest forced scale over C) reported, not held. Inside hub regions too.
    - P7, no fold: outside the named regions (``named_regions``: a hub's G* nodes' hull and r0 round it, and where the
      drawing itself crosses or turns its exits) the told map's Jacobian keeps the warp's sign. Reported: the points
      that do not (count, share of the dense ground), the share of round 1's walking on such ground, the nearest
      drawn way's distance; each named region with its share of the ground (the grid set) and of the walking.
    - P8, heading: along a walk read every ``P8_STEP_M`` the told turn over one step differs from the robot's by at
      most ``P8_EXCESS_DEG`` (``p8_error``, signed on one way; the named regions counted in full); inside a hub's
      hull, facing an exit's point r0 past its port is told facing that point's drawn place within ``P8_HUB_DEG``
      (the stated answer).
    - P9, frame and back: ground whose warp place is in the frame is told at most ``P9_FRAME_PX`` outside it (the
      level's own extent; beyond it a robot is told beyond the frame, as the warp tells it); outside the named regions
      the frame's inverse (``frac_to_world``, from the true point) returns the ground within ``P9_BACK_M``, and
      everywhere tells it back within 1 px."""
    import shapely
    out = {"P6_C": P6_C, "P6_steps_m": list(P6_STEPS_M)}
    W, H = d.size
    rng = np.random.default_rng(0)
    if sets is None:
        sets, cells = dense_ground(d, cells=True)
    cells = cells or {}
    regions = named_regions(d) if not d.plain else []
    RU = shapely.union_all([r[2] for r in regions]) if regions else None

    def in_region(Q):
        return shapely.contains_xy(RU, Q[:, 0], Q[:, 1]) if RU is not None else np.zeros(len(Q), bool)
    allP = np.vstack([v for v in sets.values() if len(v)]) if sets else np.zeros((0, 2))
    ws = _jac(d.to_map, allP[:2000], 0.05)[1] if len(allP) else np.ones(1)
    warp_sign = 1.0 if (ws > 0).sum() >= (ws < 0).sum() else -1.0
    forced = Forced(d) if not d.plain else None
    walked = _walk_points(walks, 0.05)
    total_m = sum(float(s[-1]) for _, _, s in walked)
    out["walks"], out["walked_m"] = len(walked), round(total_m, 1)
    # P6 and P7 on the dense ground
    recs, folds, mirror = {}, [], 0
    dP, dsv, dlow, dpx, dwarp = [], [], [], [], []
    for name, P in sets.items():
        if not len(P):
            continue
        rec = {"points": int(len(P))}
        if d.plain:
            recs[name] = rec
            continue
        b = forced.bounds(P)
        svs = []
        for h in P6_STEPS_M:
            sv, sg = _jac(d.told_px, P, h)
            svs.append(sv[:, 0])
            if h == P6_STEPS_M[0]:
                cm = np.flatnonzero(sv[:, 1] < b["low_high"] / P6_C)
                if len(cm):
                    Fm = forced(P[cm])
                    under = int((sv[cm, 1] < Fm["low"] / P6_C).sum())
                else:
                    under = 0
                rec["mirror_under"] = under
                mirror += under
                flip = sg == -warp_sign
                inr = in_region(P)
                rec["folds_outside_regions"] = int((flip & ~inr).sum())
                rec["folds_inside_regions"] = int((flip & inr).sum())
                folds += [P[i] for i in np.flatnonzero(flip & ~inr)]
        dP.append(P)
        dsv.append(np.max(svs, axis=0))
        dlow.append(b["F_low"])
        dpx.append(0.2 * _jac(d.told_px, P, 0.1)[0][:, 0])       # the told move over a 0.2 m step
        dwarp.append(_warp_sv(d, P)[:, 0])
        recs[name] = rec
    out["P6_sets"] = recs
    out["P6_mirror_under"] = int(mirror)
    if dP:
        R = _Ratios(d, forced, np.vstack(dP), np.concatenate(dsv), np.concatenate(dlow))
        k0 = 0
        for name, P in sets.items():
            if len(P) and name in recs and not d.plain:
                sl = slice(k0, k0 + len(P))
                recs[name]["over"] = int(R.over()[sl].sum())
                recs[name]["over_first_form"] = int(R.over(near=True)[sl].sum())
                k0 += len(P)
        out.update(_p6_bands(d, R, np.concatenate(dpx), np.concatenate(dwarp), walks, routes))
        bad = np.flatnonzero(R.over())
        out["P6_worst"] = [[round(float(R.P[i, 0]), 2), round(float(R.P[i, 1]), 2), round(float(R.r[i]), 2),
                            round(float(R.sv[i]), 1), round(float(R.F[i]), 1), str(R.by[i]),
                            [[w[1], round(w[0], 1)] for w in d.near_ways(R.P[i], 1e9)[:2]]]
                           for i in bad[np.argsort(-R.r[bad])][:10]]
    else:
        out.update(P6_fail=0, P6_open_over=0, P6_open_over_first_form=0, P6_over_first_form=0, P6_worst=[])
    # the steepest told places and what forces them (the sketch, not a fault, when the ratio is low)
    if len(allP) and not d.plain:
        sv0 = _jac(d.told_px, allP, P6_STEPS_M[0])[0][:, 0]
        top = np.argsort(-sv0)[:5]
        Ft = forced(allP[top])
        out["P6_steepest"] = [[round(float(allP[i, 0]), 2), round(float(allP[i, 1]), 2), round(float(sv0[i]), 1),
                               round(float(Ft["F"][k]), 1), str(Ft["by"][k])] for k, i in enumerate(top)]
    # P7 inside the dense ground's cells
    in_cells, cell_pts = [], 0
    if not d.plain:
        for name, C in cells.items():
            if not len(C):
                continue
            cell_pts += len(C)
            sg = _jac(d.told_px, C, P6_STEPS_M[0])[1]
            flip = (sg == -warp_sign) & ~in_region(C)
            recs.setdefault(name, {})["folds_in_cells_outside_regions"] = int(flip.sum())
            in_cells += [C[i] for i in np.flatnonzero(flip)]
    # P7: the fold points outside the named regions, the walking on folded ground, the nearest way
    folds = np.asarray(folds) if folds else np.zeros((0, 2))
    in_cells = np.asarray(in_cells) if in_cells else np.zeros((0, 2))
    every = np.vstack([folds, in_cells])
    out["P7_points"], out["P7_cell_points"] = int(len(allP)), int(cell_pts)
    out["P7_folds"], out["P7_folds_in_cells"] = int(len(folds)), int(len(in_cells))
    out["P7_share"] = round(len(every) / max(1, len(allP) + cell_pts), 5)
    out["P7_nearest_way_m"] = round(float(min(d.near_ways(q, 1e9)[0][0] for q in every)), 2) if len(every) else None
    out["P7_where"] = [[round(float(q[0]), 1), round(float(q[1]), 1)] for q in every[:10]]

    def on_folds(Q):
        """Which world points lie on folded ground outside the named regions, and which inside a named region."""
        if d.plain or not len(Q):
            return np.zeros(len(Q), bool), np.zeros(len(Q), bool)
        inr = in_region(Q)
        sg = _jac(d.told_px, Q, P6_STEPS_M[0])[1]
        return (sg == -warp_sign) & ~inr, inr
    n_pose = n_fold = n_in = 0
    fold_m = 0.0
    trip_w, trip_r = [0.0, None], [0.0, None]       # the largest share on any one walk, and on any one route
    for wid, path in walks:                     # round 1's pose walk steps: every pose recorded (10 Hz)
        Q = np.asarray(path, float)[:, :2]
        f, inr = on_folds(Q)
        n_pose, n_fold, n_in = n_pose + len(Q), n_fold + int(f.sum()), n_in + int(inr.sum())
        if len(Q) and f.mean() > trip_w[0]:
            trip_w = [round(float(f.mean()), 5), str(wid)]
    for _, Q, s in walked:
        Qs = Q[::4]                                     # every 0.2 m of the path
        fold_m += 0.2 * float(on_folds(Qs)[0].sum())
    out["P7_walk_steps"] = int(n_pose)
    out["P7_walk_steps_share"] = round(n_fold / n_pose, 5) if n_pose else None
    out["P7_walk_steps_in_regions_share"] = round(n_in / n_pose, 5) if n_pose else None
    out["P7_walk_share"] = round(fold_m / total_m, 5) if total_m > 0 else None
    out["P7_walk_steps_share_most_on_one"] = trip_w
    r_m = r_fold = r_in = 0.0
    for rid, line in routes:
        line = np.asarray(line, float).reshape(-1, 2)
        if len(line) < 2 or arc(line)[-1] < 0.2:
            continue
        Q = _at(line, np.arange(0.1, arc(line)[-1], 0.2))
        f, inr = on_folds(Q)
        r_m, r_fold, r_in = r_m + 0.2 * len(Q), r_fold + 0.2 * float(f.sum()), r_in + 0.2 * float(inr.sum())
        if len(Q) and f.mean() > trip_r[0]:
            trip_r = [round(float(f.mean()), 5), str(rid)]
    out["P7_routes_m"] = round(r_m, 1)
    out["P7_routes_share"] = round(r_fold / r_m, 5) if r_m > 0 else None
    out["P7_routes_in_regions_share"] = round(r_in / r_m, 5) if r_m > 0 else None
    out["P7_routes_share_most_on_one"] = trip_r
    # one metre beside the way: where the rarer sign lies on a drawn way, a robot 1 m left and right of it is told on
    # the side of the drawn line the warp puts it, or past the line by at most P7_BESIDE_PX
    out.update(_beside(d, every))
    # the named regions: their ground (the grid set's share) and walking
    grid = sets.get("grid over the ways' hull", np.zeros((0, 2))) if sets else np.zeros((0, 2))
    regs = []
    for kind, label, poly, detail in regions:
        g_in = float(np.mean(shapely.contains_xy(poly, grid[:, 0], grid[:, 1]))) if len(grid) else None
        w_in = 0.0
        for _, Q, s in walked:
            m = shapely.contains_xy(poly, Q[:, 0], Q[:, 1])
            w_in += float(np.sum(np.diff(s)[m[:-1] & m[1:]]))
        n_in_steps = sum(int(shapely.contains_xy(poly, np.asarray(path, float)[:, 0],
                                                  np.asarray(path, float)[:, 1]).sum()) for _, path in walks)
        rr_in = 0.0
        for _, line in routes:
            line = np.asarray(line, float).reshape(-1, 2)
            if len(line) > 1 and arc(line)[-1] >= 0.2:
                Q = _at(line, np.arange(0.1, arc(line)[-1], 0.2))
                rr_in += 0.2 * float(shapely.contains_xy(poly, Q[:, 0], Q[:, 1]).sum())
        rec = {"kind": kind, "id": label, "area_m2": round(float(poly.area), 1),
               "ground_share": round(g_in, 4) if g_in is not None else None,
               "walk_share": round(w_in / total_m, 4) if total_m > 0 else None,
               "walk_steps_share": round(n_in_steps / n_pose, 4) if n_pose else None,
               "routes_share": round(rr_in / r_m, 4) if r_m > 0 else None}
        if kind == "hub drawn as one point":
            rec["rim_px"] = round(d.rim(label), 1)
            rec["g_nodes"] = len(d.members[label])
        if detail:
            rec["detail"] = detail
        regs.append(rec)
    out["P7_regions"] = regs
    # P6 across every hub pin: steps of 0.05, 0.2 and 1.0 m straddling it, eight ways
    hf, hst, hworst = 0, 0, []
    if not d.plain and d.merged:
        X = hub_pins_all(d)
        ang = np.radians(np.arange(0.0, 180.0, 22.5))
        U = np.c_[np.cos(ang), np.sin(ang)]
        F = forced(X)["F"]
        for h in P6_STEPS_M:
            A = (X[:, None, :] - 0.5 * h * U[None]).reshape(-1, 2)
            Bq = (X[:, None, :] + 0.5 * h * U[None]).reshape(-1, 2)
            st = np.hypot(*(d.told_px(Bq) - d.told_px(A)).T)
            lim = np.repeat(P6_C * F * h + P6_WALK_PX, len(U))
            bad = np.flatnonzero(st > lim)
            hst += len(st)
            hf += len(bad)
            for j in bad[:3]:
                i = j // len(U)
                hworst.append([h, round(float(X[i, 0]), 2), round(float(X[i, 1]), 2), round(float(st[j]), 1),
                               round(float(lim[j]), 1)])
    out["P6_hub_steps"], out["P6_hub_fail"] = int(hst), int(hf)
    out["P6_hub_worst"] = sorted(hworst, key=lambda w: -(w[3] - w[4]))[:10]
    # P6 along the walks: told every 0.05 m, steps of 0.05, 0.2 and 1.0 m
    wf, wst, wworst = 0, 0, []
    if not d.plain:
        for wid, Q, s in walked:
            T = d.told_px(Q)
            for h in P6_STEPS_M:
                k = int(round(h / 0.05))
                idx = np.arange(0, len(Q), k)
                if len(idx) < 2:
                    continue
                st = np.hypot(*np.diff(T[idx], axis=0).T)
                if k == 1:
                    mid = 0.5 * (Q[idx[1:]] + Q[idx[:-1]])
                elif k % 2 == 0:
                    mid = Q[idx[:-1] + k // 2]
                else:
                    mid = 0.5 * (Q[idx[1:]] + Q[idx[:-1]])
                step_m = np.hypot(*np.diff(Q[idx], axis=0).T)
                lb = forced.bounds(mid)["F_low"]
                cand = np.flatnonzero(st > P6_C * lb * step_m + P6_WALK_PX)
                wst += len(st)
                if len(cand):
                    F = forced(mid[cand])["F"]
                    bad = cand[st[cand] > P6_C * F * step_m[cand] + P6_WALK_PX]
                    wf += len(bad)
                    for j in bad[:2]:
                        wworst.append([wid, h, round(float(s[idx[j]]), 2), round(float(st[j]), 1),
                                       round(float(P6_C * F[np.searchsorted(cand, j)] * step_m[j] + P6_WALK_PX), 1)])
    out["P6_walk_steps"], out["P6_walk_fail"] = int(wst), int(wf)
    out["P6_walk_worst"] = sorted(wworst, key=lambda w: -(w[3] - w[4]))[:10]
    # P8 along the walks: every step of P8_STEP_M (a fixed sample beyond P8_STEPS_MAX), signed on a way (p8_error)
    steps = []
    for wid, path in walks:
        Q = np.asarray(path, float)
        if len(Q) < 2 or Q.shape[1] < 3:
            continue
        sq = arc(Q[:, :2])
        if sq[-1] < P8_STEP_M:
            continue
        si = np.arange(0.0, sq[-1] + 1e-9, P8_STEP_M)
        xy = _at(Q[:, :2], si)
        keep = np.r_[True, np.diff(sq) > 0]
        yaw = np.interp(si, sq[keep], np.degrees(np.unwrap(np.radians(Q[keep, 2]))))
        steps += [(str(wid), float(si[k]), xy[k], float(yaw[k]), xy[k + 1], float(yaw[k + 1])) for k in range(len(si) - 1)]
    if len(steps) > P8_STEPS_MAX:
        steps = [steps[i] for i in sorted(rng.choice(len(steps), P8_STEPS_MAX, replace=False))]
    errs, raws, p8_worst, per_trip = [], [], [], {}
    n_scoped = 0
    memo = {}

    def read(p, yaw):
        key = (float(p[0]), float(p[1]), float(yaw))
        if key not in memo:
            if len(memo) > 4:
                memo.clear()
            told = d.pose(p[0], p[1], yaw)
            here = getattr(d, "_here", None) or {}
            memo[key] = (told["heading_map_deg"], d.warp_pose(p[0], p[1], yaw)["heading_map_deg"],
                         None if d.plain else _p8_scope(d, p, here))
        return memo[key]
    for wid, s0, a, ya, b, yb in steps:
        ha, wa, sc_a = read(a, ya)
        hb, wb, sc_b = read(b, yb)
        told_turn, robot_turn = float(_wrap180(hb - ha)), float(_wrap180(wb - wa))
        raw = p8_error(told_turn, robot_turn)
        dphi = None
        if sc_a is not None and sc_b is not None and sc_a[0] == sc_b[0]:
            dphi = _p8_dphi(d, sc_a[0], sc_a[1], sc_b[1], wa)
        err = raw if dphi is None else p8_error(told_turn, robot_turn, dphi)
        n_scoped += dphi is not None
        errs.append(err)
        raws.append(raw)
        t = per_trip.setdefault(wid, [0, 0])
        t[0] += 1
        t[1] += raw > P8_EXCESS_DEG
        if err > P8_EXCESS_DEG:
            inside = bool(in_region(np.vstack([a, b])).any())
            p8_worst.append([wid, round(s0, 1), round(err, 1), round(raw, 1),
                             None if dphi is None else round(dphi, 1), "in a named region" if inside else ""])
    out["P8_steps"] = len(steps)
    out["P8_steps_on_one_way"] = int(n_scoped)
    out["P8_fail"] = int(len(p8_worst))                         # the named regions counted in full
    out["P8_fail_in_regions"] = int(sum(1 for w in p8_worst if w[5]))
    out["P8_err_deg"] = _q(errs) if errs else None
    out["P8_raw_over_share"] = round(float(np.mean(np.asarray(raws) > P8_EXCESS_DEG)), 5) if raws else None
    most = max(((v[1] / v[0], k) for k, v in per_trip.items() if v[0]), default=(0.0, None))
    out["P8_raw_over_most_on_one"] = [round(most[0], 5), most[1]]
    out["P8_worst"] = sorted(p8_worst, key=lambda w: -w[2])[:10]
    # P8 inside each hub's hull: facing an exit's point r0 past its port, told facing its drawn place
    hub_err, hub_rec = [], {}
    if not d.plain:
        ways = d.sheet()["ways"]
        for n in d.merged:
            hull = shapely.MultiPoint([d.gpos[m] for m in d.members[n]]).convex_hull
            if hull.area <= 0:
                Q = np.asarray([d.gpos[m] for m in d.members[n]], float)
            else:
                x0, y0, x1, y1 = hull.bounds
                g = max(0.25, math.sqrt(hull.area / HUB_POINTS))
                X, Y = np.meshgrid(np.arange(x0 + g / 2, x1, g), np.arange(y0 + g / 2, y1, g))
                Q = np.c_[X.ravel(), Y.ravel()]
                Q = Q[shapely.contains_xy(hull, Q[:, 0], Q[:, 1])][:HUB_POINTS]
            if not len(Q):                          # a hull too thin for the grid: its nodes and its middle
                Q = np.vstack([[d.gpos[m] for m in d.members[n]], np.asarray(hull.centroid.coords)])
            errs = []
            for p in Q:
                told = d.told_px(p)[0]
                for e in d.at_node[n]:
                    way = ways[e]
                    for sign, end in ((1, way.u), (-1, way.v)):
                        if end != n or way.L <= 0:
                            continue
                        s0 = 0.0 if sign > 0 else way.L
                        s1 = min(max(s0 + sign * d.r0, 0.0), way.L)
                        Xp = _at(way.chain, [s1])[0]
                        Yp = way.drawn([s1])[0]
                        if np.hypot(*(Xp - p)) < 1e-6 or np.hypot(*(Yp - told)) < 1e-6:
                            continue
                        yaw = math.degrees(math.atan2(Xp[1] - p[1], Xp[0] - p[0]))
                        got = d.pose(p[0], p[1], yaw)["heading_map_deg"]
                        errs.append(abs(float(_wrap180(got - map_bearing(told, Yp)))))
            hub_rec[n] = {"points": int(len(Q)), "max_deg": round(max(errs), 2) if errs else None}
            hub_err += errs
    out["P8_hub"] = hub_rec
    out["P8_hub_fail"] = int(sum(e > P8_HUB_DEG for e in hub_err))
    # P9: the frame, and back
    if len(allP):
        Tw, Tt = d.to_map(allP), d.told_px(allP)
        o = _inside_frame_px(Tt, W, H)
        win = _inside_frame_px(Tw, W, H) == 0
        out["P9_out"] = int((win & (o > P9_FRAME_PX)).sum())
        out["P9_out_any"] = int((win & (o > 0)).sum())
        out["P9_out_max_px"] = round(float(o[win].max()), 2) if win.any() else 0.0
        free = np.flatnonzero(~in_region(allP) & (o == 0)) if not d.plain else np.zeros(0, int)
        pick = free if len(free) <= BACK_POINTS else np.sort(rng.choice(free, BACK_POINTS, replace=False))
        err, err_px = [], []
        for k in pick:
            x, y = d.frac_to_world(Tt[k, 0] / W, Tt[k, 1] / H, near=allP[k])
            err.append(float(np.hypot(x - allP[k, 0], y - allP[k, 1])))
            err_px.append(float(np.hypot(*(d.told_px([[x, y]])[0] - Tt[k]))))
        out["P9_back_points"] = int(len(pick))
        out["P9_back_fail"] = int(sum(e > P9_BACK_M for e in err))
        out["P9_back_px_fail"] = int(sum(e > P9_BACK_PX for e in err_px))
        out["P9_back_max_m"] = round(max(err), 3) if err else None
        out["P9_back_px_max"] = round(max(err_px), 3) if err_px else None
    else:
        out.update(P9_out=0, P9_out_any=0, P9_out_max_px=0.0, P9_back_points=0, P9_back_fail=0, P9_back_px_fail=0,
                   P9_back_max_m=None, P9_back_px_max=None)
    return out


def walks_of(walks_dir, area: str, level: str, at_most: Optional[int] = None) -> list:
    """The walks of a run folder (``<dir>/<agent>/<run>/evaluation/trace/trajectory.jsonl``, the run's name holding
    ``area_<area>-<level>-``): [run name, (n, 3) world path and the robot's yaw (deg)] each, in name order."""
    out = []
    if not walks_dir:
        return out
    pat = f"*/*{area}-{level}-*/evaluation/trace/trajectory.jsonl"
    for path in sorted(Path(walks_dir).glob(pat))[:at_most]:
        xy = []
        for line in jsonl_lines(path.read_text()):
            if line.strip():
                r = json.loads(line)
                xy.append((float(r["x"]), float(r["y"]), float(r.get("yaw_deg", 0.0))))
        if len(xy) > 1:
            out.append([path.parents[2].name, np.asarray(xy)])
    return out


def _band_points(d: LevelDrawing, rng) -> np.ndarray:
    """P3's points where the heading blends: 1.5 r0 beside every line (both sides, every 2 r0 along it) and at 0.5,
    1, 1.5 and 2 r0 off every hub's rim (every 45 degrees)."""
    from .drawing import _ray_hits
    sh, r0, out = d.sheet(), d.r0, []
    for e in d.ids:
        ch = sh["ways"][e].chain
        L = arc(ch)[-1] if len(ch) > 1 else 0.0
        if L <= 0:
            continue
        for s0 in np.arange(0.0, L + 1e-9, 2.0 * r0):
            a, b = _at(ch, [s0, min(s0 + 0.1, L)]) if s0 + 0.1 <= L else _at(ch, [max(s0 - 0.1, 0.0), s0])
            t = (b - a) / max(np.hypot(*(b - a)), 1e-12)
            n = np.array([-t[1], t[0]])
            foot = _at(ch, [s0])[0]
            out += [foot + 1.5 * r0 * n, foot - 1.5 * r0 * n]
    for hull, _ in sh["hubs"].values():
        ring = np.asarray(hull, float).reshape(-1, 2)
        c = ring.mean(axis=0)
        for a in np.radians(np.arange(0.0, 360.0, 45.0)):
            u = np.array([math.cos(a), math.sin(a)])
            rim = _ray_hits(np.vstack([ring, ring[:1]]), c, u[None, :], 1e6)[0]
            if np.all(np.isfinite(rim)):
                out += [rim + k * r0 * u for k in (0.5, 1.0, 1.5, 2.0)]
    return np.asarray(out, float).reshape(-1, 2)


def _pairs(d: LevelDrawing) -> list:
    """Pairs of points straddling each boundary the told pose has, (kind, id, a, b): the heading's blend edges (r0,
    2 r0) beside each line; a hub's r0 and 2 r0 off its rim; across a line's end; and anywhere near the true ways."""
    from .drawing import _ray_hits
    eps, r0, sh, out = CONT_EPS_M, d.r0, d.sheet(), []
    for e in d.ids:
        ch = sh["ways"][e].chain
        L = arc(ch)[-1] if len(ch) > 1 else 0.0
        for s0 in np.linspace(0.0, L, max(2, min(12, int(L / r0) + 1)))[1:-1] if L > 0 else []:
            a, b = _at(ch, [s0 - 0.05, s0 + 0.05])
            t = (b - a) / max(np.hypot(*(b - a)), 1e-12)
            n = np.array([-t[1], t[0]])
            foot = _at(ch, [s0])[0]
            for kind, dd in (("ways blend r0", r0), ("ways blend 2 r0", 2 * r0)):
                for sg in (1, -1):
                    out.append((kind, e, foot + sg * (dd - eps) * n, foot + sg * (dd + eps) * n))
    for hid, (hull, _) in sh["hubs"].items():
        ring = np.asarray(hull, float).reshape(-1, 2)
        c = ring.mean(axis=0)
        for a in np.radians(np.arange(0.0, 360.0, 45.0)):
            u = np.array([math.cos(a), math.sin(a)])
            rim = _ray_hits(np.vstack([ring, ring[:1]]), c, u[None, :], 1e6)[0]
            if np.all(np.isfinite(rim)):
                for kind, dd in (("hub r0", r0), ("hub 2 r0", 2 * r0)):
                    out.append((kind, hid, rim + (dd - eps) * u, rim + (dd + eps) * u))
    # across a line's end: its perpendicular there (the foot reaching the end), at 0.25 to 1.5 r0 aside, and the
    # circle of h round an end at a hub (where the line yields to the hub's exits)
    h = r0 / 6.0
    for e in d.ids:
        way = sh["ways"][e]
        ch = way.chain
        L = arc(ch)[-1] if len(ch) > 1 else 0.0
        if L <= 1e-6:
            continue
        for s_end, sg, node in ((0.0, -1.0, way.u), (L, 1.0, way.v)):
            a, b = _at(ch, [max(0.0, min(L, s_end - sg * min(0.1, L))), s_end])
            t = (b - a) / max(np.hypot(*(b - a)), 1e-12)
            n = np.array([-t[1], t[0]])
            for k in (-1.5, -1.0, -0.5, -0.25, 0.25, 0.5, 1.0, 1.5):
                m = b + k * r0 * n
                out.append(("line end", e, m - eps * t, m + eps * t))
            if node in sh["hubs"]:
                for ang in (-60.0, 0.0, 60.0):
                    ca, sa = math.cos(math.radians(ang)), math.sin(math.radians(ang))
                    u = np.array([ca * t[0] - sa * t[1], sa * t[0] + ca * t[1]])
                    out.append(("line end at a hub", e, b + (h - eps) * u, b + (h + eps) * u))
    # anywhere near the true ways (an edge the rule has that no kind above names, e.g. where the sheet's ring
    # radius changes): pairs at random within 3 r0 of G*'s edges, in random directions (a fixed seed)
    rng = np.random.default_rng(1)
    for g in d.gedges.values():
        line = np.asarray(g["polyline"], float).reshape(-1, 2)
        L = arc(line)[-1] if len(line) > 1 else 0.0
        for _ in range(max(1, min(20, int(L / (2 * r0))))):
            m = _at(line, [rng.uniform(0.0, L)])[0] + rng.uniform(-3 * r0, 3 * r0, 2)
            a = rng.uniform(0.0, 2.0 * math.pi)
            u = np.array([math.cos(a), math.sin(a)])
            out.append(("anywhere", str(g["id"]), m - eps * u, m + eps * u))
    return out


def _safe_id(ident) -> str:
    """An id fit for a report: a way's, a hub's, an edge's or a hashed landmark id as it is; any other landmark id as
    a token of its hash (it may hold words)."""
    import hashlib
    import re
    s_ = str(ident)
    if re.fullmatch(r"[0-9a-f]{16}|(de|dn|e|n)?\d+(_(de|dn|e|n)?\d+)*", s_):
        return s_
    return "mark-" + hashlib.sha1(s_.encode()).hexdigest()[:8]


def continuity(d: LevelDrawing, rng) -> dict:
    """Continuity of the told place and heading across every boundary (``_pairs``): each pair straddles its boundary
    2 ``CONT_EPS_M`` apart and again a tenth of that; a jump is a difference (told place, px; heading at yaws 0, 90,
    180, 270, deg) that does not shrink with the gap (at the smaller gap still over half of it, and over ``CONT_PX``
    or ``CONT_DEG``). Per kind the largest difference at the smaller gap, and the jumps (kind, id, px, deg), but
    those of the kinds still open (``CONT_OPEN``: a line's end where three ways meet; anywhere) reported per kind
    (count, worst px and deg, up to five ids) and not held (``C_open``)."""
    empty = {"C_pairs": 0, "C_worst": {}, "C_jumps": [], "C_jump_count": 0, "C_open": {}}
    if d.plain:
        return empty
    pairs = _pairs(d)
    if len(pairs) > CONT_MAX_POINTS:
        pairs = [pairs[i] for i in sorted(rng.choice(len(pairs), CONT_MAX_POINTS, replace=False))]
    if not pairs:
        return empty
    A = np.array([q[2] for q in pairs]); B = np.array([q[3] for q in pairs])
    M, U = (A + B) / 2.0, (B - A) / 2.0
    a2, b2 = M - 0.1 * U, M + 0.1 * U
    sep1 = np.hypot(*(d.told_px(A) - d.told_px(B)).T)
    sep2 = np.hypot(*(d.told_px(a2) - d.told_px(b2)).T)
    yaws = (0.0, 90.0, 180.0, 270.0)

    def turn(x, y):
        h = [d.pose(x[0], x[1], yy)["heading_map_deg"] for yy in yaws]
        g = [d.pose(y[0], y[1], yy)["heading_map_deg"] for yy in yaws]
        return max(abs(float(_wrap180(u - v))) for u, v in zip(h, g))
    worst, jumps = {}, []
    for k, (kind, ident, a, b) in enumerate(pairs):
        deg2 = turn(a2[k], b2[k])
        deg1 = turn(a, b) if deg2 > CONT_DEG else deg2
        px_jump = sep2[k] > CONT_PX and sep2[k] > 0.5 * sep1[k]
        deg_jump = deg2 > CONT_DEG and deg2 > 0.5 * deg1
        w = worst.setdefault(kind, [0.0, 0.0])
        w[0], w[1] = max(w[0], round(float(sep2[k]), 2)), max(w[1], round(deg2, 2))
        if px_jump or deg_jump:
            jumps.append([kind, _safe_id(ident), round(float(sep2[k]), 1), round(deg2, 1)])
    jumps.sort(key=lambda j: (-j[3], -j[2]))
    held = [j for j in jumps if j[0] not in CONT_OPEN]
    open_ = {}
    for j in jumps:
        if j[0] in CONT_OPEN:
            o = open_.setdefault(j[0], [0, 0.0, 0.0, []])
            o[0] += 1
            o[1], o[2] = max(o[1], j[2]), max(o[2], j[3])
            if j[1] not in o[3] and len(o[3]) < 5:
                o[3].append(j[1])
    return {"C_pairs": len(pairs), "C_worst": worst, "C_jumps": held, "C_jump_count": len(held), "C_open": open_}


def start_back(d: LevelDrawing, rows: Sequence[dict], truth_dir, level: str) -> dict:
    """Every row's told start (``LevelDrawing.pose`` of its world start) put back through the start check
    (``start_check.GroundShare``, the pointed place nearest the true start): it passes, 0 m off (R2)."""
    from .start_check import GroundShare, walkway_segments, warp_floor_m
    t = Path(truth_dir)
    gstar = json.loads((t / "gt_graph" / "gt_graph.json").read_text())
    judge = GroundShare(walkway_segments(gstar), d, warp_floor_m(json.loads((t / level / "warp.json").read_text())))
    fails, worst = [], 0.0
    for r in rows:
        sx, sy, yaw = float(r["start"]["x"]), float(r["start"]["y"]), float(r["start"]["yaw_deg"])
        q = d.pose(sx, sy, yaw)
        v = judge.verdict([q["fx"], q["fy"]], (sx, sy))
        worst = max(worst, float(v["predicted_m"]))
        if not v["pass"] or float(v["predicted_m"]) > 0.01:
            fails.append([r.get("episode_id"), round(float(v["predicted_m"]), 2), round(float(v["r_m"]), 2)])
    return {"S_rows": len(rows), "S_fail": fails, "S_worst_m": round(worst, 3)}


def marks_read(d: LevelDrawing, cells: int = 300) -> dict:
    """The marks read, a reported number (no mark pins the told place: every mark is a label): for each drawn mark
    paired with a footprint (``LevelDrawing.pairs``), the share of the footprint's ground (a grid of about ``cells``
    points inside it) told inside the mark, and its farthest told point from the mark (px). Per level: the marks, the
    shares (median, 5th percentile, least) and the five marks that hold least of their footprint (a safe id, the kind,
    the share, the mark's distance from the warp's image of its footprint, px)."""
    import shapely
    from shapely.geometry import Polygon
    shares, rows = [], []
    for k, (lid, F, M, kind) in enumerate(d.pairs):
        foot = shapely.make_valid(Polygon(np.asarray(F, float)))
        mark = shapely.make_valid(Polygon(np.asarray(M, float)))
        if foot.is_empty or foot.area <= 0 or mark.is_empty:
            continue
        x0, y0, x1, y1 = foot.bounds
        st = max(math.sqrt(foot.area / cells), 1e-3)
        X, Y = np.meshgrid(np.arange(x0 + st / 2, x1, st), np.arange(y0 + st / 2, y1, st))
        G = np.c_[X.ravel(), Y.ravel()]
        G = G[shapely.contains_xy(foot, G[:, 0], G[:, 1])]
        if not len(G):
            G = np.asarray(foot.representative_point().coords, float)
        T = d.told_px(G)
        inside = shapely.contains_xy(mark, T[:, 0], T[:, 1])
        far = np.asarray(shapely.distance(mark, shapely.points(T)))
        share = float(inside.mean())
        shares.append(share)
        rows.append([_safe_id(lid), kind, round(share, 3), round(float(far.max()), 1), round(float(d.mark_off[k]), 1)])
    v = np.asarray(shares, float)
    return {"marks": len(d.pairs), "marks_read": len(shares),
            "marks_footprint_told_inside": [round(float(np.median(v)), 3), round(float(np.percentile(v, 5)), 3),
                                            round(float(v.min()), 3)] if len(v) else None,
            "marks_least": sorted(rows, key=lambda r: r[2])[:5]}


def _footprint_m(d: LevelDrawing, q) -> Optional[float]:
    """The distance (m) from world point ``q`` to the nearest landmark footprint the drawing reads (None without one)."""
    from shapely.geometry import Point, Polygon
    if not d.footprints:
        return None
    return round(min(Polygon(f).distance(Point(float(q[0]), float(q[1]))) for f in d.footprints), 2)


class Ground:
    """Where a robot may stand (W2's rule 1, ``reports/W2/w2lib.standable``): indoors the area's free floor (O91,
    ``free_floor/``), outdoors every class of the comparison raster but 0 (``gt_graph/``: not walkable or not public);
    the grid W2 measures on: 0.04 m indoors within 1.5 m, 0.5 m outdoors (1.0 m on L4) within 12 m; its tolerance
    one grid step (0.05 m, 0.5 m). Without either file every point is ground (indoor grid when ``indoor``)."""

    def __init__(self, truth_dir=None, indoor: Optional[bool] = None):
        self.floor = self.raster = None
        t = Path(truth_dir) if truth_dir is not None else None
        if t is not None and (t / "free_floor" / "free_floor.json").is_file():
            rec = json.loads((t / "free_floor" / "free_floor.json").read_text())
            self.floor = (np.load(t / "free_floor" / "floor_k.npy"), rec["grid"], rec.get("no_floor", -32768))
        elif t is not None and (t / "gt_graph").is_dir() and not indoor:
            try:
                from .compliance import gt_raster
                self.raster = gt_raster(t / "gt_graph")
            except (OSError, KeyError, ValueError):
                self.raster = None
        self.indoor = bool(self.floor is not None) if indoor is None else bool(indoor)

    def step(self, level: str) -> float:
        return 0.04 if self.indoor else (1.0 if level == "L4" else 0.5)

    @property
    def margin(self) -> float:
        return 1.5 if self.indoor else 12.0

    @property
    def tol(self) -> float:
        return 0.05 if self.indoor else 0.5

    def __call__(self, xy) -> np.ndarray:
        xy = np.asarray(xy, float).reshape(-1, 2)
        if self.floor is not None:
            fk, g, no = self.floor
            i = np.floor((xy[:, 0] - g["x0"]) / g["cell_m"]).astype(int)
            j = np.floor((xy[:, 1] - g["y0"]) / g["cell_m"]).astype(int)
            ok = (i >= 0) & (j >= 0) & (i < fk.shape[1]) & (j < fk.shape[0])
            out = np.zeros(len(xy), bool)
            out[ok] = fk[j[ok], i[ok]] != no
            return out
        if self.raster is not None:
            cls, fr = self.raster
            rc = np.floor(fr.world_to_rc(xy) + 0.5).astype(int)
            ok = (rc[:, 0] >= 0) & (rc[:, 1] >= 0) & (rc[:, 0] < cls.shape[0]) & (rc[:, 1] < cls.shape[1])
            out = np.zeros(len(xy), bool)
            out[ok] = cls[rc[ok, 0], rc[ok, 1]] != 0
            return out
        return np.ones(len(xy), bool)


def _grid(geom, margin: float, step: float) -> np.ndarray:
    x0, y0, x1, y1 = geom.bounds
    X, Y = np.meshgrid(np.arange(x0 - margin, x1 + margin + step / 2, step),
                       np.arange(y0 - margin, y1 + margin + step / 2, step))
    return np.column_stack([X.ravel(), Y.ravel()])


def goal_mark(d: LevelDrawing, goal: Mapping):
    """The goal's drawn mark on the level (map px; W2's ``mark_px``): the union of the marks drawn for the goal's
    landmark, its members or its objects; a hub goal drawn as one point of several G* nodes: the disc its lines
    start on; None when the level draws none."""
    from shapely.geometry import Point, Polygon
    from shapely.ops import unary_union
    gid = str(goal.get("destination_id"))
    lm = d.landmark_spec.get(gid) or {}
    ids = {gid, *map(str, lm.get("members") or []), *map(str, lm.get("objects") or [])}
    polys = [Polygon(m["outline"]).buffer(0) for m in d.marks if ids & set(m["ids"])]
    polys = [q for q in polys if not q.is_empty]
    if polys:
        return unary_union(polys)
    targets = set(goal.get("target_nodes") or [])
    hub = [n for n in d.merged if targets & set(d.members[n])] if goal.get("goal_kind") == "hub" else []
    if hub:
        return Point(*d.uv[hub[0]]).buffer(max(d.rim(hub[0]), 1.0))
    return None


def _mark_kinds(d: LevelDrawing, goal: Mapping) -> set:
    """The kinds of the marks drawn for the goal (``goal_mark``'s)."""
    gid = str(goal.get("destination_id"))
    lm = d.landmark_spec.get(gid) or {}
    ids = {gid, *map(str, lm.get("members") or []), *map(str, lm.get("objects") or [])}
    return {str(m.get("kind")) for m in d.marks if ids & set(m["ids"])}


def _drawn_footprints(d: LevelDrawing, goal: Mapping) -> list:
    """The footprints (shapely, world) the drawing pairs with the goal's marks (``LevelDrawing.pairs``: its pieces, or
    its groups of pieces, each drawn as a mark); empty when none is."""
    from shapely.geometry import Polygon
    gid = str(goal.get("destination_id"))
    lm = d.landmark_spec.get(gid) or {}
    ids = {gid, *map(str, lm.get("members") or []), *map(str, lm.get("objects") or [])}
    return [Polygon(f).buffer(0) for lid, f, _, _ in d.pairs if lid in ids]


def _points_of(geom, step: float) -> np.ndarray:
    """A footprint's outline every ``step`` and its inside on a grid (at most about 40 x 40 points)."""
    from shapely import contains_xy
    bd = geom.boundary
    L = float(bd.length)
    F = np.array([bd.interpolate(t).coords[0] for t in np.arange(0.0, L, step)]) if L > 0 else np.zeros((0, 2))
    x0, y0, x1, y1 = geom.bounds
    G = _grid(geom, 0.0, max(step, max(x1 - x0, y1 - y0) / 40.0))
    G = G[contains_xy(geom, G[:, 0], G[:, 1])]
    return np.vstack([F, G]) if len(G) else F


def p5(d: LevelDrawing, rows: Sequence[dict], ground: Optional[Ground] = None, level: str = "",
       reverse_max_px: float = P5_REVERSE_PX) -> dict:
    """P5, reported (rule 1 is W2's test, run apart): for each goal of the rows with a drawn mark (its zone the union of
    its members' footprints, as the scorer measures it), W2's rule 1 measured with the told place: the standable ground
    near the zone, its walkway ends and the warp's pre-image of the goal's drawn mark (W2's grid: the box round them,
    widened by its margin), told inside the mark (a mark that holds none: the ground told within ``P5_EDGE_PX`` of it,
    or the nearest; a place marker drawn where the warp draws it: its middle read back through the warp), its farthest
    from the zone (m) against the success radius r plus one grid step; and the other way round, the footprint the
    goal's mark is drawn for (each piece or group of pieces the drawing pairs with a mark of the goal, else the zone;
    its outline every grid step and inside it): the share of it told inside the mark and its farthest told point from
    the mark (px; over ``reverse_max_px`` listed). Per goal: the first row's episode id and its rows, r, the farthest
    such ground (m), the share beyond r, how far a robot on the zone's standable ground is told from the mark (px, and
    m through the warp's scale at the zone), and the mark's middle read back through the level's frame, its distance
    from the zone (m)."""
    from shapely import contains_xy
    from shapely.geometry import MultiPoint, Point, Polygon
    from shapely.ops import unary_union
    import shapely
    from .episode import goal_members
    ground = ground or Ground()
    W, H = d.size
    per, seen = [], {}
    for r in rows:
        goal = r.get("goal") or {}
        try:
            members = goal_members({"goal": goal})
        except (ValueError, KeyError):
            continue
        zone = unary_union([m["geom"] for m in members])
        key = (str(goal.get("destination_id")), zone.wkb)
        if key in seen:
            seen[key]["episodes"].append(r.get("episode_id"))
            continue
        radius = float(goal.get("success_radius_m") or d.r0)
        mark = goal_mark(d, goal)
        rec = {"episode": r.get("episode_id"), "episodes": [r.get("episode_id")], "r": radius,
               "kind": goal.get("goal_kind"), "mark": mark is not None}
        seen[key] = rec
        if mark is None:
            per.append(rec)
            continue
        fronts = [tuple(v) for m in members for v in (m["fronts"] or {}).values()]
        hull = mark.convex_hull
        ring = np.asarray(hull.exterior.coords if hull.geom_type == "Polygon" else hull.coords, float)
        pre = np.asarray(d.warp.map_to_world(ring), float).reshape(-1, 2)
        near = unary_union([zone, *([MultiPoint(fronts)] if fronts else []), Polygon(pre).buffer(0)])
        step = ground.step(level)
        G = _grid(near, ground.margin, step)          # W2's grid: the box round them all, widened by the margin
        G = G[ground(G)]
        T = d.told_px(G)
        inside = contains_xy(mark, T[:, 0], T[:, 1]) if len(G) else np.zeros(0, bool)
        edge_px = icon_far = None
        if len(G) and not inside.any() and d.plain and "icon" in _mark_kinds(d, goal):
            # a place marker drawn where the warp draws it, holding no told ground: its middle read back (W2)
            c = mark.centroid
            icon_far = float(zone.distance(Point(*np.asarray(d.warp.map_to_world([[c.x, c.y]]), float).reshape(2))))
        elif len(G) and not inside.any():
            # a mark that holds no told standable ground (drawn over the thing itself): the ground told nearest it,
            # within P5_EDGE_PX or as near as told ground gets (W2's final_check, the reference)
            e = np.asarray(shapely.distance(mark, shapely.points(T)))
            edge_px = float(e.min())
            inside = e <= max(P5_EDGE_PX, edge_px)
        Gi = G[inside]
        dz = np.array([zone.distance(Point(*g)) for g in Gi]) if inside.any() else np.zeros(0)
        far = float(dz.max()) if len(dz) else None
        if icon_far is not None:
            far = icon_far
        drawn = _drawn_footprints(d, goal) or [zone]
        F = np.vstack([_points_of(f, step) for f in drawn])
        TF = d.told_px(F)
        back = np.asarray(shapely.distance(mark, shapely.points(TF))) if len(F) else np.zeros(0)
        Z = G[contains_xy(zone, G[:, 0], G[:, 1])] if len(G) else G
        zoff = np.asarray(shapely.distance(mark, shapely.points(d.told_px(Z)))) if len(Z) else np.zeros(0)
        zc = zone.representative_point()
        z_ppm = float(np.hypot(*np.diff(d.to_map(np.array([[zc.x, zc.y], [zc.x + 1.0, zc.y]])), axis=0)[0]))
        m_ = lambda v: round(float(np.max(v)), 2) if len(v) else None   # noqa: E731
        mid = mark.representative_point() if mark.geom_type != "Polygon" or not mark.contains(mark.centroid) \
            else mark.centroid
        mx, my = d.frac_to_world(mid.x / W, mid.y / H)
        rec.update(ground=int(len(G)), told_inside=int(inside.sum()),
                   rule1_edge_px=None if edge_px is None else round(edge_px, 1),
                   far_m=None if far is None else round(far, 2),
                   share_beyond_r=None if far is None or not len(dz) else round(float((dz > radius).mean()), 3),
                   rule1=far is None or far <= radius + ground.tol,
                   footprint_told_inside_share=round(float((back <= 0.0).mean()), 3) if len(back) else None,
                   at_zone_told_off_mark_px=round(float(back.max()), 1) if len(back) else None,
                   reverse=bool(len(back)) and float(back.max()) <= reverse_max_px,
                   zone_ground=int(len(Z)),
                   zone_told_inside_share=round(float((zoff <= 0.0).mean()), 3) if len(Z) else None,
                   zone_told_off_mark_px=m_(zoff),
                   zone_told_off_mark_m=m_(zoff / z_ppm) if z_ppm > 0 and len(zoff) else None,
                   mark_back_off_zone_m=round(float(zone.distance(Point(mx, my))), 2))
        per.append(rec)
    marked = [x for x in per if x["mark"]]
    return {"P5_goals": len(per), "P5_goals_marked": len(marked),
            "P5_rule1_fail": [[x["episode"], x["far_m"], x["r"]] for x in marked if not x["rule1"]],
            "P5_rule1_edge": [[x["episode"], x["rule1_edge_px"], x["far_m"], x["r"]] for x in marked
                              if x.get("rule1_edge_px") is not None],
            # the goal-mark property for every goal: [its rows, r, the farthest told-on-mark ground from the zone (m),
            # by how much beyond r, the nearest told ground's distance off the mark when it holds none (px), the share
            # of the footprint the mark is drawn for told inside it]
            "P5_goal_marks": [[x["episodes"], x["r"], x["far_m"],
                               None if x["far_m"] is None else round(max(0.0, x["far_m"] - x["r"]), 2),
                               x.get("rule1_edge_px"), x.get("footprint_told_inside_share")] for x in marked],
            "P5_far_minus_r_m": round(max((x["far_m"] - x["r"] for x in marked if x["far_m"] is not None),
                                          default=0.0), 2),
            "P5_reverse_fail": [[x["episode"], x["at_zone_told_off_mark_px"]] for x in marked if not x["reverse"]],
            "P5_footprint_told_inside": _q([x["footprint_told_inside_share"] for x in marked
                                            if x.get("footprint_told_inside_share") is not None]),
            "P5_zone_told_off_mark_m": _q([x["zone_told_off_mark_m"] for x in marked
                                           if x.get("zone_told_off_mark_m") is not None]),
            "P5_at_zone_told_off_mark_px": _q([x["at_zone_told_off_mark_px"] for x in marked
                                               if x["at_zone_told_off_mark_px"] is not None]),
            "P5_mark_back_off_zone_m": _q([x["mark_back_off_zone_m"] for x in marked]),
            "P5_mark_back_outside_r": [[x["episode"], x["mark_back_off_zone_m"], x["r"]] for x in marked
                                       if x["mark_back_off_zone_m"] > x["r"]],
            "P5_per_goal": per}


LEVELS = ("L0", "L1", "L2", "L3", "L4")


def _one(job) -> dict:
    """One level of ``run_all``: its drawing (the store's files), the rows' goals (the rows' store), its check."""
    truth, rows_truth, level, points, walks_dir = job
    t0 = time.perf_counter()
    rows = episodes(rows_truth, level)
    d = load(truth, level, rows=rows)
    area = Path(truth).parent.name.replace("area_", "", 1)
    out = check(d, rows, points=points, ground=Ground(truth), level=level, truth_dir=truth,
                walks=walks_of(walks_dir, area, level) if level not in ("L0", "L1") else (), area=area)
    out.update(area=Path(truth).parent.name, level=level, ways_plain=bool(d.ways_plain), maps_store=str(truth),
               rows_store=str(rows_truth), walks_from=str(walks_dir) if walks_dir else None,
               ways_off_max_px=round(max(d.way_off.values(), default=0.0), 1),
               marks_off_max_px=round(max(d.mark_off, default=0.0), 1), seconds=round(time.perf_counter() - t0, 1))
    return out


def run_all(store, rows_store=None, areas: Optional[Sequence[str]] = None,
            levels: Sequence[str] = LEVELS, procs: int = 1, points: int = P3_POINTS, walks=None) -> List[dict]:
    """The check (every gate, the marks, P5) on every level of every area of a store (``<store>/area_<A>/truth``),
    the goals from ``rows_store``'s rows (default: the store's own): one record per level, in order."""
    root = Path(store)
    rows_root = Path(rows_store) if rows_store else root
    jobs = []
    for area in sorted(p for p in root.glob("area_*") if (p / "truth").is_dir()):
        if areas and area.name.replace("area_", "").replace("ml", "", 1) not in areas and area.name not in areas:
            continue
        rows_truth = rows_root / area.name / "truth"
        for level in levels:
            if (area / "truth" / level / "warp.json").is_file():
                jobs.append((area / "truth", rows_truth if rows_truth.is_dir() else area / "truth", level, points,
                             walks))
    if procs <= 1:
        return [_one(j) for j in jobs]
    from concurrent.futures import ProcessPoolExecutor
    with ProcessPoolExecutor(max_workers=procs) as pool:
        return list(pool.map(_one, jobs))


def _summary(recs: Sequence[dict]) -> str:
    """The all-level run as lines of numbers, after the stores it read: per level its rule (plain or sheet), how far
    its ways and marks lie off the warp's images, P1 (all, between pins, at nodes), P2, P3, P4's longest stretch
    standing still, P6 (dense ground, hub pins, walks), P7 (folds outside the named regions, in their cells, the share
    of round 1's pose walk steps on them), P8, P9, the gates failing, and the marks and P5 as reported."""
    stores = sorted({(r.get("maps_store", "").rsplit("/area_", 1)[0], r.get("rows_store", "").rsplit("/area_", 1)[0])
                     for r in recs})
    lines = [f"maps store {m}; rows store {w}" for m, w in stores]
    head = ("area", "level", "rule", "ways_off", "marks_off", "P1_p95/max", "P1_mid_max", "P1_node_max",
            "P2_med/p95/max", "P3_bad", "P4_still_m", "P6_fail", "P6_hub_fail", "P6_walk_fail", "P6_walk_steps_over",
            "P6_routes_over", "P6_open_over", "P7_folds", "P7_in_cells", "P7_walk_steps", "P8_fail", "P9_out",
            "P9_back_fail", "failing", "marks_inside_med", "P5_rule1_fail")
    lines.append("\t".join(head))
    for r in recs:
        rule = "plain" if r["plain"] else "sheet"
        q = lambda v, i: "-" if not v else f"{v[i]}"   # noqa: E731
        lines.append("\t".join(str(x) for x in (
            r["area"], r["level"], rule, r["ways_off_max_px"], r["marks_off_max_px"],
            f"{q(r['P1_px'], 1)}/{q(r['P1_px'], 2)}", q(r.get("P1_between_pins_px"), 2), q(r.get("P1_at_nodes_px"), 2),
            f"{q(r['P2_deg'], 0)}/{q(r['P2_deg'], 1)}/{q(r['P2_deg'], 2)}", r["P3_not_one_turn"],
            r["P4_longest_still_m"], r.get("P6_fail"), r.get("P6_hub_fail"), r.get("P6_walk_fail"),
            r.get("P6_walk_steps_over"), r.get("P6_routes_over"), r.get("P6_open_over"), r.get("P7_folds"),
            r.get("P7_folds_in_cells"), r.get("P7_walk_steps_share"), r.get("P8_fail"), r.get("P9_out"),
            r.get("P9_back_fail"), ",".join(k for k, v in r["passes"].items() if not v) or "-",
            q(r.get("marks_footprint_told_inside"), 0), len(r["P5_rule1_fail"]))))
    return "\n".join(lines)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m mapnav_eval.score.told_check", description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("truth_dir", nargs="?", help="an area's truth folder (one level), or with --store none")
    ap.add_argument("level", nargs="?")
    ap.add_argument("--store", default=None, help="every level of every area of this store (<store>/area_<A>/truth): "
                    "one record per level to --out, a summary on the screen")
    ap.add_argument("--rows-store", default=None, help="with --store: the store whose rows give the goals (default: "
                    "--store's own)")
    ap.add_argument("--areas", nargs="*", default=None, help="with --store: these areas only (e.g. D T1)")
    ap.add_argument("--levels", nargs="*", default=list(LEVELS), help="with --store: these levels only")
    ap.add_argument("--procs", type=int, default=1, help="with --store: levels checked at once")
    ap.add_argument("--out", default=None, help="with --store: write one JSON line per level here")
    ap.add_argument("--r0", type=float, default=None, help="r0 in metres (default: the episodes' success radius)")
    ap.add_argument("--split", default=None, help="the episodes' split (default: every split)")
    ap.add_argument("--points", type=int, default=P3_POINTS, help="P3's points at most")
    ap.add_argument("--marks", default=None, help="the level's marks: W3's marks.json or a georef record (default: "
                    "the level's marks.json, else none)")
    ap.add_argument("--level-dir", default=None, help="read the level's drawing from the map engine's own files "
                    "here (engine_files) in place of the store's")
    ap.add_argument("--rows", default=None, help="the episodes (a jsonl) in place of the truth folder's")
    ap.add_argument("--walks", default=None, help="P6 along the walks of this run folder (<dir>/<agent>/<run>/"
                    "evaluation/trace/trajectory.jsonl; with --store, L2 to L4)")
    a = ap.parse_args(argv)
    if a.store:
        recs = run_all(a.store, a.rows_store, a.areas, a.levels, a.procs, a.points, a.walks)
        if a.out:
            Path(a.out).write_text("".join(json.dumps(r) + "\n" for r in recs))
        print(_summary(recs))
        return 0 if all(all(r["passes"].values()) for r in recs) else 1          # every gate on every level (R6)
    if not a.truth_dir or not a.level:
        ap.error("TRUTH_DIR and LEVEL, or --store")
    if a.rows:
        rows = [r for r in (json.loads(x) for x in jsonl_lines(Path(a.rows).read_text()) if x.strip())
                if r.get("map_level") == a.level]
    else:
        rows = episodes(a.truth_dir, a.level, a.split)
    d = load(a.truth_dir, a.level, a.r0, rows, a.marks, engine_files(a.level_dir) if a.level_dir else None)
    area = Path(a.truth_dir).resolve().parent.name.replace("area_", "", 1)
    out = {"level": a.level, "episodes": len(rows),
           **check(d, rows, points=a.points, ground=Ground(a.truth_dir), level=a.level, truth_dir=a.truth_dir,
                   walks=walks_of(a.walks, area, a.level), area=area)}
    out.pop("P5_per_goal", None)
    print(json.dumps(out))
    return 0 if all(out["passes"].values()) else 1


if __name__ == "__main__":
    sys.exit(main())
