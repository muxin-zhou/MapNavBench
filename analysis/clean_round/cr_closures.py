"""The blocked-way arm (README.md, "The blocked-way arm"): W9's start-closure pairs of area mlN02 (one trip each; the
clean round's final set is 8 pairs on 4 closures: 3, 2, 2 and 1), each run with the map that draws the way (M0) and
the one that leaves it out (M0-), in the open world and in
the blocked one, by both models, all with the position told always (oracle-pose; the coordinator, 18 Dec). Its measure
is SPL with each world's own L*.

Its table is one line per run (``cr_tables.CLOSURE_FIELDS``, written from the results file by ``cr_tables.py``):
run, pair, closure, start (the trip), goal, map (M0 or M0-), world (open or blocked), model, repeat, spl, success,
path_length_m, ref_length_m, and in the blocked world the depth into the branch (entered, depth_m, short_of_slab_m).
Per pair and model, the repeats averaged:

- the open world's cost of leaving the way out: SPL(M0, open) - SPL(M0-, open) (B1);
- the blocked world's gain: SPL(M0-, blocked) - SPL(M0, blocked) (B2).

B1 and B2 are the arm's tests (the secondary family): SPL of every run, a run that did not arrive counting with SPL 0,
so no pair is chosen by its outcome. A pair is measured when every model has both effects; its value is the mean over
the models (each model alone in lines of its own). With fewer than ``cr_plan.CLOSURE_TEST_MIN`` (6) closures the
closures are fixed effects and the pairs are the units (t with its 95 % interval, the exact sign flip, a bootstrap over
pairs); the claim is about "these four blocked ways, to this goal, in this building" (``scope_sentence``). From 6
closures on the closures are the units (a closure's measured pairs averaged; t, the exact sign flip and a crossed
bootstrap that draws closures and goals apart) and the pair test is printed beside. A trip with two pairs is refused
unless the plan shares trips on purpose (``shared_trips``); then a second analysis keeps one pair per trip, drawn with
the plan's seed.

Beside B1 and B2, descriptive (intervals, no verdict words; each model's own lines beside the pooled ones; the same
contrasts by detour, each with its pairs, runs and successes per arm, adding up to the pooled line's counts, and the
stretch from the junction to the slab that two of its pairs share, by W9's branch file or route note; the pooled
lines' ``label`` says that the pairs are treated as independent units though the pairs of one detour end at the same
closed place):

- B0, conditional on arrival (a walked length exists only for a run that arrives), on run 1 of each cell alone, so that
  a cell's entry never hangs on how many runs it had (Gemini's SC3; beside it, with more runs per cell, the touch line
  over every run, marked as depending on the runs made, with the runs arrived per map): on the (pair, model) where both
  map arms arrived in the blocked world, the walked length with the way drawn minus the one with it left out (the
  robot's general wandering cancels), against W9's predicted detour 2 d_c (``cr_plan.PREDICTION_MODELS``: the touch
  model first, first sight and clear view within 10 m beside it): the matched share (n both / N), the means, their ratio
  and, when the predictions span enough (``cr_plan.B0_MIN_PAIRS``, ``B0_MIN_RANGE_M``), the slope and intercept, the
  bootstrap drawing pairs; the (pair, model) left out with their predicted detours. The one-arm form (with the way drawn
  minus the blocked world's L*) beside it;
- the spread of d_c and of d_c / L* over the chosen pairs (``predictor_range``; ``python cr_closures.py
  --predictions CSV`` prints it before any run);
- B3: the closure probability where leaving the way out starts to pay, p* = cost / (cost + gain), beside W9's
  frozen predictions (``cr_plan.W9_FROZEN_P_STAR``);
- B4: per measured pair the observed gain minus W9's frozen predicted gain (each of the three models), and the
  observed cost minus the predicted cost; and, when the reference reader's own walks are given (``reference``: its
  table, ``cr_tables.CLOSURE_REFERENCE_FILE``), beside them: what it walked with the way left out, in each world,
  as a share of the blocked world's shortest walk Lc (the predictions take 1 in both: the silent map's route is
  the blocked world's shortest walk), what it walked with the way drawn in the open world as a share of L0 (its own
  path excess), pair by pair (``reference_row``); and the observed cost minus the reference reader's own cost
  (``REFERENCE_COST``). The reader is no model of the arm: its table is its own, and no line of B1 or B2 reads it;
- B5: the measured depth into the blocked branch (``branch_depth``, every run in the blocked world, arrived or not):
  whether the robot entered the branch from the junction, the largest distance it walked along it and how far short
  of the slab it turned, beside each of W9's three models' depths; the cell (pair, model) the unit, its runs
  averaged, and the runs behind printed (Gemini's SC3).

Every descriptive line of the arm has the cell as its unit (a cell's runs averaged, or its run 1 alone where a line
selects by arrival): none weighs a cell by its number of runs."""
from __future__ import annotations

import argparse
import csv
import json
import math
import sys
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Tuple

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import cr_plan as P  # noqa: E402
import cr_stats as S  # noqa: E402

DRAWN, LEFT_OUT, OPEN, BLOCKED = "M0", "M0-", "open", "blocked"
# The reference reader (harnesses/reference/ideal_reader: fixed rules, its pose told, no model) beside B4's frozen
# predictions (the lead of the repair, 18 Dec 2026, before any run). It walks the three cells in which following a
# map is defined; in the fourth (way drawn, blocked world) it has no rule that leaves its map's route, and W9's three
# models of where a robot turns back are the references there.
REFERENCE = "the reference reader"          # the model column of its own table: never a model of the arm
REFERENCE_CELLS = ((DRAWN, OPEN), (LEFT_OUT, OPEN), (LEFT_OUT, BLOCKED))
REFERENCE_WALKS = "B4 the reference reader's walks beside the lengths the predictions take"
REFERENCE_COST = "B4 observed - the reference reader's cost"
PREDICTED_EXTRA = "predicted_extra_m"      # B0's prediction: W9's 2 d_c of the robot that turns where it touches the slab
ENTERED_M = 1.0              # a run entered the branch when a point within the width lies this far past the junction
# W9's stations lie every 0.05 m along the branch: a stretch beside floor across a wall is widened by one station.
ACROSS_WALL_PAD_M = 0.05
NUMBER_WORDS = {1: "one", 2: "two", 3: "three", 4: "four", 5: "five", 6: "six", 7: "seven", 8: "eight", 9: "nine"}


# Pool rule S (the coordinator, 18 Dec): a pair is in the set only if the slab cannot be seen from the open world's
# route up to ENTERED_M past the junction, s_v >= s_B + ENTERED_M (where the slab is in view where the routes part, a
# robot that looks loses nothing under the stale map): the claim is about such closures.
SIGHT_WORDS = "closures that cannot be seen from the place where the routes part"
DOSE_2F = "dose_2f_m"        # B0's second dose: 2 f, f = s_v - s_B, the least a robot that looks must pay
# Rule S's two readings (the coordinator, 18 Dec), one in force by W9's count before the builds (A if every detour
# reaches three pairs under A, else Q); under Q, B2 is printed again over the pairs that also pass A (descriptive).
READINGS = {"A": "no point of the slab's face in view", "Q": "less than a quarter of the slab's face in view"}
A_SUBSET = " [the pairs that also pass rule S's reading A]"


def _flag(v) -> Optional[bool]:
    """A yes/no column of a CSV or JSON (True, False, or their words), else None."""
    if isinstance(v, bool):
        return v
    return {"true": True, "1": True, "false": False, "0": False}.get(str(v).strip().lower()) if v is not None else None


def sight_rule(pairs: Mapping[str, dict], pred: Mapping[str, dict]) -> Optional[dict]:
    """Pool rule S over ``pairs`` by W9's predictions: {"reading": "A" or "Q", the one in force
    (``rule_S_reading``; none named: A, the stricter), "named": whether the predictions name it, "misses": the pairs
    that break it (``rule_S`` false; where it is not given and A is in force, ``f_m`` = s_v - s_B below
    ``ENTERED_M``), "pass_a": the pairs that pass reading A (``rule_S_A``; None when not given for every pair)}, or
    None when the predictions do not say it for every pair. Two readings named at once are refused."""
    if not pairs:
        return None
    named = sorted({str(pred.get(p, {}).get("rule_S_reading") or "").strip() for p in pairs} - {""})
    if len(named) > 1 or (named and named[0] not in READINGS):
        raise SystemExit(f"refused: the predictions name rule S's readings {named}, not one of {sorted(READINGS)}")
    reading = named[0] if named else "A"
    misses, pass_a = [], []
    for p in pairs:
        row = pred.get(p, {})
        ok = _flag(row.get("rule_S"))
        if ok is None:
            f = _num(row.get("f_m"))
            if f is None or reading != "A":
                return None
            ok = f >= ENTERED_M
        if not ok:
            misses.append(p)
        a = ok if reading == "A" else _flag(row.get("rule_S_A"))
        if pass_a is not None:
            pass_a = None if a is None else pass_a + ([p] if a else [])
    return {"reading": reading, "named": bool(named), "misses": sorted(misses),
            "pass_a": None if pass_a is None else sorted(pass_a)}


def sight_words(rule: Optional[dict], pairs: int) -> str:
    """The claim line's words on rule S."""
    if rule is None:
        return "; rule S not checked (no sight line in the predictions)"
    reading = rule["reading"]
    words = (f"; rule S, reading {reading}: {READINGS[reading]} within {ENTERED_M:g} m past J"
             + ("" if rule["named"] else " (the predictions name no reading: A, the stricter)"))
    if reading == "Q":
        words += ("; reading A not given" if rule["pass_a"] is None else
                  f"; {len(rule['pass_a'])} of {pairs} pairs pass reading A too")
    if rule["misses"]:
        words += f"; RULE S NOT MET (reading {reading}): {', '.join(rule['misses'])}"
    return words


def scope_sentence(pairs: Mapping[str, dict]) -> str:
    """What the arm's claim is about (the coordinator, 18 Dec): the units are independent detours (W9: closures on one
    detour, behind each other, are one unit; the unit id beside the closure id). With detours fixed, "these <n>
    detours to one goal in one building (<k> slab positions; closures that cannot be seen ...)", n and k in words as
    the measured pairs end (read from the branch file and the runs, never a fixed count); from ``cr_plan.CLOSURE_TEST_MIN`` detours on, detours like these. Then the pairs of each
    detour, and whether the pair mean is the mean of the detour means too (only when every detour has as many
    measured pairs; the tables print both). The runs of more than one building are refused before."""
    units = sorted({v["unit"] for v in pairs.values()})
    closures = sorted({v["closure"] for v in pairs.values()})
    goals = sorted({v["goal"] for v in pairs.values()})
    n, k, g = len(units), len(closures), len(goals)
    where = "to one goal" if g == 1 else f"to {NUMBER_WORDS.get(g, str(g))} goals"
    slabs = f"{NUMBER_WORDS.get(k, str(k))} slab positions; " if k > n else ""
    head = (f"these {NUMBER_WORDS.get(n, str(n))} detour{'s' if n != 1 else ''} {where} in one building "
            f"({slabs}{SIGHT_WORDS})" if unit_rule(n) == "pairs" else
            f"detours like these ({n} detours as units; {slabs}{SIGHT_WORDS}), {where} in one building")
    counts = [sum(1 for v in pairs.values() if v["unit"] == u) for u in units]
    mean = (f"the pair mean is the mean of the detour means too ({counts[0]} pair{'s' if counts[0] != 1 else ''} "
            "per detour)" if len(set(counts)) == 1 else
            "the pair mean, not the mean of the detour means (pairs per detour: "
            + ", ".join(f"{u} {c}" for u, c in zip(units, counts)) + ")")
    told = "" if any(v["unit"] != v["closure"] for v in pairs.values()) else \
        "; each closure its own detour (no unit ids given)"
    return f"{head}; {mean}{told}"


def trips_with_two_pairs(pairs: Mapping[str, dict]) -> List[str]:
    """The trips (``start``) that have more than one pair."""
    count: Dict[str, int] = {}
    for v in pairs.values():
        count[v["start"]] = count.get(v["start"], 0) + 1
    return sorted(t for t, k in count.items() if k > 1)


def across_wall_stretch(branch: Mapping) -> Optional[Tuple[float, float]]:
    """(from, to) in metres from J: the stretch of W9's branch line beside which free floor within the band lies
    across a wall on J's side of the slab line, or None when there is none. W9's ``stretch_m_j_side`` (those cells
    alone; None when there are none) when the file has it; else, when ``other_way_within_w`` has cells on J's side
    (its cells less those beyond the slab), its ``stretch_m``, which spans the cells beyond the slab too."""
    other = branch.get("other_way_within_w")
    if not isinstance(other, Mapping):
        return None
    if "stretch_m_j_side" in other:
        j_side = other["stretch_m_j_side"]
        return None if not j_side else (float(j_side[0]), float(j_side[1]))
    if (other.get("cells") or 0) - (other.get("beyond_slab") or 0) <= 0:
        return None
    lo, hi = other["stretch_m"]
    return float(lo), float(hi)


def branch_depth(points, branch_xy, width_m: float, entered_m: float = ENTERED_M, *, slab_line=None,
                 baseline_m: float = 0.0, across_wall_m: Optional[Tuple[float, float]] = None) -> dict:
    """The measured depth into the blocked branch of one run (defined with W9 before any run): ``points`` the run's
    true (x, y) in order, ``branch_xy`` W9's branch line from the junction J to the touch point T (the stale way's
    walk P0 from s_B to s_touch, every 0.05 m). A point is in the band when it lies within ``width_m`` of the line
    and, when ``slab_line`` (two points of the slab's middle line) is given, on J's side of that line (floor beyond the
    slab is not the branch: a robot that comes round by the detour never entered). Its depth is the arc length, from
    J, of its nearest point on the line. Every point in the band counts (in open floor a robot may enter the band at
    an angle, past J), except beside ``across_wall_m`` (from, to: the stretch of the line beside which W9 found free
    floor within the band across a wall, a parallel way or the next room; ``across_wall_stretch``): there a point
    counts only in a stretch of consecutive points in the band that began before that stretch, from J's end, since
    floor across a wall is reached from elsewhere. ``baseline_m``: the depth this rule gives the blocked world's own shortest walk, which
    never enters (W9's ``Pc_depth_m``, when the detour runs beside the branch). Returns {entered: a counted point lies
    ``entered_m`` beyond the baseline (None when the line is not that much longer than the baseline: the depth cannot
    tell entering there), depth_m: the largest depth (0 when none), short_of_slab_m: the line's length less the
    depth, branch_m: the line's length}."""
    b = np.asarray(branch_xy, dtype=float)
    seg = b[1:] - b[:-1]
    seg_len = np.linalg.norm(seg, axis=1)
    keep = seg_len > 0
    b0, seg, seg_len = b[:-1][keep], seg[keep], seg_len[keep]
    start = np.concatenate([[0.0], np.cumsum(seg_len)[:-1]])
    total = float(seg_len.sum())
    side = None
    if slab_line is not None:
        a, c = np.asarray(slab_line[0], dtype=float), np.asarray(slab_line[-1], dtype=float)

        def side(q):
            return np.sign((c[0] - a[0]) * (q[1] - a[1]) - (c[1] - a[1]) * (q[0] - a[0]))
        j_side = side(b[0])
    lo = hi = None
    if across_wall_m is not None:
        lo, hi = across_wall_m[0] - ACROSS_WALL_PAD_M, across_wall_m[1] + ACROSS_WALL_PAD_M
    depth, began = 0.0, None             # began: where the present stretch of points in the band entered it
    for x, y in points:
        q = np.array([x, y], dtype=float)
        if side is not None and side(q) != j_side:
            began = None
            continue
        t = np.clip(((q - b0) * seg).sum(axis=1) / seg_len ** 2, 0.0, 1.0)
        near = b0 + t[:, None] * seg
        dist = np.linalg.norm(near - q, axis=1)
        i = int(np.argmin(dist))
        if dist[i] > width_m:
            began = None
            continue
        here = float(start[i] + t[i] * seg_len[i])
        began = here if began is None else began
        if lo is not None and lo <= here <= hi and began >= lo:
            continue                     # beside floor across a wall, and reached from there: not the branch
        depth = max(depth, here)
    entered = None if total - baseline_m < entered_m else depth >= baseline_m + entered_m
    return {"entered": entered, "depth_m": depth, "short_of_slab_m": total - depth, "branch_m": total}


def _num(v):
    return None if v in ("", None) else float(v)


def read_table(path: Path) -> List[dict]:
    with Path(path).open(newline="", encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    need = {"pair", "closure", "goal", "map", "world", "model", "spl"}
    if rows and not need <= set(rows[0]):
        raise SystemExit(f"refused: the closure table needs columns {sorted(need)}")
    for r in rows:
        r["spl"] = _num(r["spl"])
        r["start"] = r.get("start") or r["pair"]
        r["unit"] = (r.get("unit") or "").strip() or r["closure"]      # W9's detour id; else the closure is its own
        for k in ("depth_m", "short_of_slab_m"):
            r[k] = _num(r.get(k))
        e = str(r.get("entered", "")).strip().lower()
        r["entered"] = None if e in ("", "none") else e in ("1", "true")
        for k in ("path_length_m", "ref_length_m"):
            r[k] = _num(r.get(k))
        r["success"] = str(r.get("success", "")).strip().lower() in ("1", "true")
    return rows


def pair_effects(rows: List[dict]) -> Dict[tuple, dict]:
    """{(pair, model): {closure, goal, start, cost, gain}} from the run lines (repeats averaged); a pair missing a cell
    has no value for the effect that needs it."""
    cells: Dict[tuple, list] = {}
    meta = {}
    for r in rows:
        if r["spl"] is None:
            continue
        cells.setdefault((r["pair"], r["model"], r["map"], r["world"]), []).append(r["spl"])
        meta[r["pair"]] = (r["closure"], r["goal"], r["start"], r.get("unit") or r["closure"])
    mean = {k: float(np.mean(v)) for k, v in cells.items()}
    out = {}
    for pair, model in sorted({(p, m) for p, m, _, _ in cells}):
        def get(mp, w):
            return mean.get((pair, model, mp, w))
        cost = None if None in (get(DRAWN, OPEN), get(LEFT_OUT, OPEN)) else get(DRAWN, OPEN) - get(LEFT_OUT, OPEN)
        gain = None if None in (get(LEFT_OUT, BLOCKED), get(DRAWN, BLOCKED)) else \
            get(LEFT_OUT, BLOCKED) - get(DRAWN, BLOCKED)
        out[(pair, model)] = {"closure": meta[pair][0], "goal": meta[pair][1], "start": meta[pair][2],
                              "unit": meta[pair][3], "cost": cost, "gain": gain}
    return out


def reference_walks(path: Optional[Path]) -> Dict[str, dict]:
    """{pair: {(map, world): {"spl", "walked_m", "ref_m", "arrived"}}} from the reference reader's own table (the
    arm's columns, its model ``REFERENCE``; ``cr_tables.reference_closure_lines`` writes it): one run a cell, a walked
    length only where it arrived. Refused: a line of another model (the arm's runs have their own table: no line of
    the reader may be read as a model's, nor a model's as the reader's) and two runs of one cell. {} without a table."""
    if path is None:
        return {}
    out: Dict[str, dict] = {}
    for r in read_table(path):
        if r["model"] != REFERENCE:
            raise SystemExit(f"refused: the reference reader's table {path} holds a line of {r['model']!r} "
                             f"({r['pair']}): it holds the reader's own walks alone")
        cell = (r["map"], r["world"])
        mine = out.setdefault(r["pair"], {})
        if cell in mine:
            raise SystemExit(f"refused: the reference reader's table {path} holds two runs of {r['pair']} with "
                             f"{cell[0]} in the {cell[1]} world: one run a cell")
        mine[cell] = {"spl": r["spl"], "arrived": r["success"], "ref_m": r["ref_length_m"],
                      "walked_m": r["path_length_m"] if r["success"] else None}
    return out


def reference_cost(walks: Mapping[tuple, dict]) -> Optional[float]:
    """The reference reader's own cost of leaving the way out (B1's contrast, in the open world): its SPL with the
    way drawn minus its SPL with the way left out, a walk that did not arrive counting with SPL 0 as everywhere in
    the arm; None unless it walked both cells."""
    drawn, left_out = walks.get((DRAWN, OPEN)), walks.get((LEFT_OUT, OPEN))
    if drawn is None or left_out is None or drawn["spl"] is None or left_out["spl"] is None:
        return None
    return drawn["spl"] - left_out["spl"]


def reference_row(ref: Mapping[str, dict], pred: Mapping[str, dict], models) -> dict:
    """``REFERENCE_WALKS``: pair by pair, what the reference reader walked beside the lengths W9's frozen predictions
    take. The predictions take the walk with the way left out to be Lc, the blocked world's shortest walk, in both
    worlds (cost 1 - L0 / Lc, gain 1 - Lc / (Lc + the detour)): so each of the reader's two walks with the way left
    out is given as a share of Lc (1 where the predictions' assumption holds for a follower of the silent map), and
    its walk with the way drawn in the open world as a share of L0 (its own path excess: what a share above 1 owes
    to the reader and not to the map). Lc is the predictions' (``Lc_m``), else the blocked world's L* of the
    reader's own run there; L0 the predictions' (``L0_m``), else the open world's L* of its runs. A cell it did not
    walk, or where it did not arrive, has no share and is named. ``estimate``: the mean share with the way left out
    in the blocked world; the other two means beside it; ``n`` the pairs with that share."""
    shares: Dict[str, Dict[str, float]] = {"blocked": {}, "open": {}, "drawn": {}}
    words = []
    for pair in sorted(ref):
        walks, row = ref[pair], pred.get(pair, {})
        blocked, left_open, drawn = (walks.get(c) for c in (REFERENCE_CELLS[2], REFERENCE_CELLS[1], REFERENCE_CELLS[0]))
        lc = _num(row.get("Lc_m")) or (blocked or {}).get("ref_m")
        l0 = _num(row.get("L0_m")) or (left_open or {}).get("ref_m") or (drawn or {}).get("ref_m")
        said = []
        for key, cell, length, name in (("blocked", blocked, lc, "way left out, blocked world"),
                                        ("open", left_open, lc, "way left out, open world"),
                                        ("drawn", drawn, l0, "way drawn, open world")):
            unit = "L0" if key == "drawn" else "Lc"
            if cell is None:
                said.append(f"{name}: not walked")
            elif not cell["arrived"] or cell["walked_m"] is None:
                said.append(f"{name}: did not arrive")
            elif not length:
                said.append(f"{name}: walked {cell['walked_m']:.1f} m ({unit} not given)")
            else:
                shares[key][pair] = cell["walked_m"] / length
                said.append(f"{name}: {shares[key][pair]:.2f} of {unit} (walked {cell['walked_m']:.1f} m, {unit} "
                            f"{length:.1f} m)")
        words.append(f"{pair}: " + ", ".join(said))

    def mean(key):
        return float(np.mean(list(shares[key].values()))) if shares[key] else None
    return {"family": "descriptive", "comparison": REFERENCE_WALKS, "measure": "walked_m", "models": "+".join(models),
            "units": "pairs", "n": len(shares["blocked"]), "pairs": len(ref), "estimate": mean("blocked"),
            "left_out_open_share": mean("open"), "drawn_open_share": mean("drawn"),
            "note": "the predictions take 1 of Lc with the way left out, in both worlds; " + "; ".join(words)}


RUNS_NAME = "B the runs per cell"           # cr_tables.CLOSURE_RUNS_NAME: its line in the summary
B0_EVERY_RUN = " [every run: depends on the runs made]"   # B0's touch line over every run, beside run 1's (SC3)


def run_spread(rows: List[dict], pairs) -> dict:
    """The run spread s of one pair and model's difference at one run per cell (the coordinator, 18 Dec: printed beside
    the value the chances assumed, ``cr_plan.CLOSURE_ASSUMED_S``), from the cells of ``pairs`` with two or more
    counting runs: for B1 (the open world) and B2 (the blocked one), s^2 = the mean over the M0 cells of their runs'
    variance plus the same over the M0- cells (a difference of two cells, each run once); None where a map has no such
    cell. Also the cells of ``pairs`` by their number of counting runs."""
    by_cell: Dict[tuple, list] = {}
    for r in rows:
        if r["pair"] in pairs and r["spl"] is not None:
            by_cell.setdefault((r["pair"], r["model"], r["map"], r["world"]), []).append(float(r["spl"]))
    out = {"cells": len(by_cell), "runs": {}}
    for x in by_cell.values():
        out["runs"][len(x)] = out["runs"].get(len(x), 0) + 1
    for name, world in (("B1", OPEN), ("B2", BLOCKED)):
        parts, counts = [], {}
        for mp in (DRAWN, LEFT_OUT):
            v = [float(np.var(x, ddof=1)) for (_, _, a, w), x in by_cell.items() if a == mp and w == world
                 and len(x) >= 2]
            counts[mp] = len(v)
            parts.append(float(np.mean(v)) if v else None)
        out[name] = {"s": None if None in parts else math.sqrt(sum(parts)), "cells": counts}
    return out


def runs_row(rows: List[dict], pairs, models, runs_per_cell: Optional[int], losses_as_failures: bool = False) -> dict:
    """The arm's line on its runs per cell: how many cells of the measured pairs have two runs, one, ..., and the run
    spread s of B1 and B2 (``run_spread``) beside the value the chances assumed, computed before s was known. In the
    second table (``losses_as_failures``) a void or lost run is a line of SPL 0 beside the counting ones: the counts
    are of runs started and ended, and s is the first table's alone."""
    got = run_spread(rows, pairs)
    if losses_as_failures:
        got["B1"]["s"] = got["B2"]["s"] = None
    planned = (f"{runs_per_cell} planned (analysis.{P.CLOSURE_RUNS_KEY})" if runs_per_cell is not None else
               "not planned (an old round)")
    counts = ", ".join(f"{n} with {k} run{'s' if k != 1 else ''}" for k, n in sorted(got["runs"].items(), reverse=True))
    def spread(name):
        g = got[name]
        where = f"M0 {g['cells'][DRAWN]} cells, M0- {g['cells'][LEFT_OUT]}"
        return f"{name} {g['s']:.3f} ({where})" if g["s"] is not None else f"{name} not measured ({where})"
    lo, hi = P.CLOSURE_ASSUMED_S_RANGE
    if losses_as_failures:
        note = (f"{planned}; of the {got['cells']} cells of the measured pairs, {counts or 'none run'} (in this table "
                f"a cell's value is the mean of its runs started and ended, a void or lost run as 0; a run cut before "
                f"it started is none); the run spread s: in the first table")
    else:
        note = (f"{planned}; of the {got['cells']} cells of the measured pairs, {counts or 'none run'} (a cell's value "
                f"is the mean of its counting runs); the run spread s of a pair and model's difference at one run per "
                f"cell, from the cells with two runs: {spread('B1')}, {spread('B2')}; the chances (README) assumed "
                f"{P.CLOSURE_ASSUMED_S:.2f} ({lo:.2f} to {hi:.2f}), computed before s was known")
    return {"family": "descriptive", "comparison": RUNS_NAME, "models": "+".join(models), "n": got["cells"],
            "s_B1": got["B1"]["s"], "s_B2": got["B2"]["s"], "cells_two_runs": got["runs"].get(2, 0),
            "note": note}


def pair_values(effects: Mapping[tuple, dict], models) -> Dict[str, dict]:
    """{pair: {closure, goal, start, cost, gain}}: per pair the mean over ``models`` of each effect, only for a pair
    that has both effects of every model (a measured pair: the one set every test and interval of the arm uses)."""
    pairs: Dict[str, dict] = {}
    for (pair, model), e in effects.items():
        if model in models and e["cost"] is not None and e["gain"] is not None:
            p = pairs.setdefault(pair, {"closure": e["closure"], "goal": e["goal"], "start": e.get("start") or pair,
                                        "unit": e.get("unit") or e["closure"], "cost": [], "gain": []})
            p["cost"].append(e["cost"])
            p["gain"].append(e["gain"])
    return {pair: {**{k: v[k] for k in ("closure", "goal", "start", "unit")}, "cost": float(np.mean(v["cost"])),
                   "gain": float(np.mean(v["gain"]))}
            for pair, v in sorted(pairs.items()) if len(v["cost"]) == len(models)}


def unit_values(effects: Mapping[tuple, dict], which: str, models) -> Dict[str, float]:
    """{detour: mean over its measured pairs (``pair_values``: both effects of every model) of ``which``}."""
    by_unit: Dict[str, list] = {}
    for v in pair_values(effects, models).values():
        by_unit.setdefault(v["unit"], []).append(v[which])
    return {u: float(np.mean(v)) for u, v in sorted(by_unit.items())}


# The two arms of B1 and B2, first minus second (module docstring): their runs and successes, pooled and by detour (the
# coordinator, 18 Dec: the pairs of one detour end at the same closed place, so each detour's part stands beside the
# pooled line, and the parts add up to it).
EFFECT_ARMS = {"cost": ((DRAWN, OPEN), (LEFT_OUT, OPEN)), "gain": ((LEFT_OUT, BLOCKED), (DRAWN, BLOCKED))}


def arm_counts(rows: List[dict], pairs, scope, which: str) -> dict:
    """The runs of ``pairs`` and of the models of ``scope`` (every cell: ``runs``), and per arm of B1 (``which``
    "cost") or B2 ("gain") its runs and successes; ``success_difference``: the first arm's share of successes minus
    the second's (over runs)."""
    use = [r for r in rows if r["pair"] in pairs and r["model"] in scope and r["spl"] is not None]
    out: dict = {"runs": len(use)}
    for k, (mp, world) in enumerate(EFFECT_ARMS[which], start=1):
        got = [r for r in use if r["map"] == mp and r["world"] == world]
        out.update({f"arm_{k}": f"{mp} {world}", f"runs_{k}": len(got),
                    f"successes_{k}": sum(r["success"] for r in got)})
    out["success_difference"] = (out["successes_1"] / out["runs_1"] - out["successes_2"] / out["runs_2"]
                                 if out["runs_1"] and out["runs_2"] else None)
    return out


def _pair_key(name: str) -> str:
    """W9's route note names a pair "<trip> <closure>", the tables and the branch file "<trip>:<closure>"."""
    return ":".join(str(name).split())


def read_route_note(path: Optional[Path]) -> Optional[List[dict]]:
    """Per two pairs of one detour, how much of their ways from the junction J to the slab they share (W9), as
    [{"pairs": (p1, p2), "J_to_slab_m": (a, b), "shared_m": (x, y)}], measured along each pair's way: from W9's
    branch file (rule v5.1 on: its ``per_unit``, ``shared_J_to_slab`` with ``together_m`` and ``own_m``, its pair keys
    the tables') or from its route note (``reports/W9/order2/route_note.json``: ``notes`` with ``together_J_to_slab_m``
    and ``J_to_slab_m``, its pairs named "<trip> <closure>"). None without a file, or a file with neither."""
    if not path:
        return None
    doc = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(doc.get("per_unit"), dict):
        return [{"pairs": tuple(_pair_key(p) for p in e["pairs"]), "J_to_slab_m": tuple(float(x) for x in e["own_m"]),
                 "shared_m": tuple(float(x) for x in e["together_m"])}
                for unit in doc["per_unit"].values() for e in unit.get("shared_J_to_slab") or []]
    if not isinstance(doc.get("notes"), list):
        return None
    return [{"pairs": tuple(_pair_key(p) for p in n["pairs"]), "J_to_slab_m": tuple(float(x) for x in n["J_to_slab_m"]),
             "shared_m": tuple(float(x) for x in n["together_J_to_slab_m"])} for n in doc["notes"]]


def shared_stretch(note: Optional[List[dict]], pairs) -> dict:
    """The stretch from the junction to the slab that two of ``pairs`` (one detour's measured pairs) share, by W9's
    shares (``read_route_note``): per two pairs the smaller of its two measures; ``shared_to_slab_min_m`` and ``_max_m``
    over the detour's twos, and ``shared_to_slab`` in words (each two, with both ways' lengths from the junction)."""
    if note is None:
        return {"shared_to_slab": "no shares from the junction to the slab given"}
    twos = [e for e in note if all(p in pairs for p in e["pairs"])]
    if not twos:
        return {"shared_to_slab": "one measured pair: nothing to share" if len(pairs) < 2 else
                "W9's shares name no two of these pairs"}
    vals = [min(e["shared_m"]) for e in twos]
    return {"shared_to_slab_min_m": min(vals), "shared_to_slab_max_m": max(vals),
            "shared_to_slab": "; ".join(
                f"{e['pairs'][0]} and {e['pairs'][1]} share {min(e['shared_m']):.2f} m of their "
                f"{e['J_to_slab_m'][0]:.2f} and {e['J_to_slab_m'][1]:.2f} m" for e in twos)}


def pooled_label(pairs: Mapping[str, dict], rule: str) -> str:
    """What the B1 and B2 lines treat as independent, and what their result speaks of (the coordinator, 18 Dec: in
    the same plain way as the within-trip label), counted from the measured pairs."""
    n, d = len(pairs), len({v["unit"] for v in pairs.values()})
    g = len({v["goal"] for v in pairs.values()})
    where = "to one goal" if g == 1 else f"to {NUMBER_WORDS.get(g, str(g))} goals"
    words = f"{NUMBER_WORDS.get(d, str(d))} detour{'s' if d != 1 else ''} {where} in one building"
    if rule == "pairs":
        return (f"treats these {n} pairs as independent units and their {d} detours as fixed; {words}, and the "
                f"pairs of one detour end at the same closed place, so they are not {n} independent trips; it speaks "
                "of these detours, not of other detours or buildings")
    return (f"treats the {d} detours as independent units, a detour's pairs averaged first; {words}, and the pairs of "
            "one detour end at the same closed place; it speaks of detours like these")


def unit_rule(detours: int) -> str:
    """The units of B1 and B2 (``cr_plan.CLOSURE_TEST_MIN``; the coordinator, 18 Dec): the independent detours from 6
    detours on, else the pairs."""
    return "detours" if detours >= P.CLOSURE_TEST_MIN else "pairs"


def one_pair_per_trip(pairs: Mapping[str, dict], seed: int = S.SEED) -> Dict[str, dict]:
    """The pairs with one pair per trip (``start``): of a trip's two or more pairs one is kept, drawn with the plan's
    seed (numpy default_rng, one draw per such trip in the order of the trips' names, each over its pairs' names)."""
    rng = np.random.default_rng(seed)
    by_start: Dict[str, list] = {}
    for pair, v in sorted(pairs.items()):
        by_start.setdefault(v["start"], []).append(pair)
    keep = []
    for start in sorted(by_start):
        names = by_start[start]
        keep.append(names[int(rng.integers(0, len(names)))] if len(names) > 1 else names[0])
    return {p: pairs[p] for p in keep}


def crossed_bootstrap(effects: Mapping[tuple, dict], models, *, seed: int = S.SEED, resamples: int = S.BOOT):
    """Resamples of (mean cost, mean gain) drawing the units (detours) and goals with replacement apart (the
    pigeonhole bootstrap for two crossed factors). Each draw gives detour c weight wc (times drawn) and goal g weight
    wg; a detour's value is the wg-weighted mean of its pairs (two pairs of one detour and goal both count, never one
    over the other), and the statistic is the wc-weighted mean of the detours' values: with every weight 1 it is the
    point estimate, the mean over detours of the mean over their pairs. With one goal it is a bootstrap over the
    detours alone."""
    pairs = pair_values(effects, models)
    closures = sorted({v["unit"] for v in pairs.values()})
    goals = sorted({v["goal"] for v in pairs.values()})
    if len(closures) < 2 or len(goals) < 1:
        return None
    ci = np.array([closures.index(v["unit"]) for v in pairs.values()])
    gi = np.array([goals.index(v["goal"]) for v in pairs.values()])
    vals = np.array([[v["cost"], v["gain"]] for v in pairs.values()])
    rng = np.random.default_rng(seed)
    out = np.full((resamples, 2), np.nan)
    for b in range(resamples):
        wc = np.bincount(rng.integers(0, len(closures), len(closures)), minlength=len(closures)).astype(float)
        wg = np.bincount(rng.integers(0, len(goals), len(goals)), minlength=len(goals)).astype(float)
        w_pair = wg[gi]
        num = np.zeros((len(closures), 2))
        den = np.zeros(len(closures))
        np.add.at(num, ci, w_pair[:, None] * vals)
        np.add.at(den, ci, w_pair)
        has = (den > 0) & (wc > 0)
        if not has.any():
            continue
        out[b] = (wc[has, None] * num[has] / den[has, None]).sum(axis=0) / wc[has].sum()
    return out[np.isfinite(out).all(axis=1)]


def pair_bootstrap(pairs: Mapping[str, dict], *, seed: int = S.SEED, resamples: int = S.BOOT) -> Optional[np.ndarray]:
    """Resamples of (mean cost, mean gain) drawing the pairs with replacement."""
    if len(pairs) < 2:
        return None
    vals = np.array([[v["cost"], v["gain"]] for v in pairs.values()])
    idx = np.random.default_rng(seed).integers(0, len(vals), size=(resamples, len(vals)))
    return vals[idx].mean(axis=1)


def break_even(cost: float, gain: float) -> Optional[float]:
    """The closure probability above which leaving the way out pays. With closure probability p, leaving it out
    loses ``cost`` when the way is open and wins ``gain`` when it is blocked: it pays when p gain > (1 - p) cost,
    so p* = cost / (cost + gain). None unless both are positive (otherwise one map is better at every p)."""
    if cost is None or gain is None or cost <= 0 or gain <= 0:
        return None
    return cost / (cost + gain)


def run_k(r: Mapping) -> int:
    """A table line's run index (its ``repeat``: "0", "r1"; empty in a table of one run per cell: run 1, index 0)."""
    v = str(r.get("repeat") or "").strip()
    return int(v[1:] if v[:1] in ("r", "R") else v) if v else 0


def walked_points(rows: List[dict], models, *, first_run_only: bool = True) -> Dict[str, tuple]:
    """B0's points, conditional on arrival, one per (pair, model) of ``models`` in the blocked world. "two": the walked
    length of the arrived runs with the way drawn (M0) minus that of the arrived runs with it left out (M0-), where
    both arrived; "one": the walked length with the way drawn minus the blocked world's L* (``ref_length_m``), where it
    arrived. Each is (points, planned, left out): planned, the (pair, model) with a counting run of every map the form
    needs; left out, those of them without a point. ``first_run_only`` (the default, Gemini's SC3, the coordinator,
    18 Dec): run 1 of each cell alone (``run_k`` 0), so whether a cell enters never hangs on how many runs it had;
    else every run, a cell entering when any of its runs arrived (more runs, more chances: the line says so).
    Also "arrived": per map, (runs arrived, runs) over the planned (pair, model) of the two-arm form."""
    per: Dict[tuple, dict] = {}
    for r in rows:
        if r["world"] != BLOCKED or r["model"] not in models or (first_run_only and run_k(r) != 0):
            continue
        c = per.setdefault((r["pair"], r["model"]), {DRAWN: [], LEFT_OUT: [], "ran": set(), "ref": [],
                                                     "tries": {DRAWN: 0, LEFT_OUT: 0}})
        c["ran"].add(r["map"])
        c["tries"][r["map"]] = c["tries"].get(r["map"], 0) + 1
        if r["ref_length_m"] is not None:
            c["ref"].append(r["ref_length_m"])
        if r["success"] and r["path_length_m"] is not None:
            c[r["map"]].append(r["path_length_m"])
    out: Dict[str, tuple] = {"two": ([], [], []), "one": ([], [], [])}
    two = [c for c in per.values() if {DRAWN, LEFT_OUT} <= c["ran"]]
    out["arrived"] = {mp: (sum(len(c[mp]) for c in two), sum(c["tries"][mp] for c in two)) for mp in (DRAWN, LEFT_OUT)}
    for (pair, model), c in sorted(per.items()):
        if {DRAWN, LEFT_OUT} <= c["ran"]:
            out["two"][1].append((pair, model))
            if c[DRAWN] and c[LEFT_OUT]:
                out["two"][0].append({"pair": pair, "model": model,
                                      "observed": float(np.mean(c[DRAWN]) - np.mean(c[LEFT_OUT]))})
            else:
                out["two"][2].append((pair, model))
        if DRAWN in c["ran"]:
            out["one"][1].append((pair, model))
            if c[DRAWN] and c["ref"]:
                out["one"][0].append({"pair": pair, "model": model,
                                      "observed": float(np.mean(c[DRAWN]) - np.mean(c["ref"]))})
            else:
                out["one"][2].append((pair, model))
    return out


def _q(values) -> tuple:
    values = np.asarray(values, dtype=float)
    return (float(np.quantile(values, 0.025)), float(np.quantile(values, 0.975))) if len(values) else (None, None)


def fit_against(x, y, groups, *, units=None, seed: int = S.SEED, resamples: int = S.BOOT) -> dict:
    """Observed ``y`` against predicted ``x`` (a point per pair and model; ``groups``: each point's pair): the
    means, their ratio (sum y / sum x) and, only when at least ``cr_plan.B0_MIN_PAIRS`` pairs enter and ``x`` spans
    at least ``cr_plan.B0_MIN_RANGE_M``, the least-squares slope and intercept; each with the percentile interval
    over ``resamples`` bootstrap draws of the units (``units``: each point's unit, its detour when the detours are
    the arm's units (Gemini, 18 Dec); else its pair; a unit drawn k times weighs k; a draw whose x values are all
    equal has no slope)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    names = sorted(set(groups))
    drawn = list(groups if units is None else units)
    kinds = sorted(set(drawn))
    out = {"points": len(x), "pairs": len(names), "observed_mean": float(y.mean()) if len(y) else None,
           "predicted_mean": float(x.mean()) if len(x) else None, "range_m": float(np.ptp(x)) if len(x) else None,
           "ratio": None, "ratio_lo": None, "ratio_hi": None, "slope": None, "slope_lo": None, "slope_hi": None,
           "intercept": None, "intercept_lo": None, "intercept_hi": None, "draws_without_slope": None}
    allowed = len(names) >= P.B0_MIN_PAIRS and len(x) and np.ptp(x) >= P.B0_MIN_RANGE_M
    out["no_slope"] = None if allowed else (
        f"no slope: {len(names)} pairs, predictions spanning {out['range_m'] or 0:.1f} m (a slope needs at least "
        f"{P.B0_MIN_PAIRS} pairs and {P.B0_MIN_RANGE_M:g} m)")
    if not len(x) or x.sum() <= 0:
        return out
    out["ratio"] = float(y.sum() / x.sum())
    if allowed:
        slope, intercept = np.polyfit(x, y, 1)
        out.update(slope=float(slope), intercept=float(intercept))
    if len(kinds) < 2:
        return out
    gi = np.array([kinds.index(g) for g in drawn], dtype=int)
    draws = np.random.default_rng(seed).integers(0, len(kinds), size=(resamples, len(kinds)))
    weight = np.zeros((resamples, len(kinds)))
    np.add.at(weight, (np.repeat(np.arange(resamples), len(kinds)), draws.ravel()), 1.0)
    w = weight[:, gi]
    sw, sx, sy = w.sum(axis=1), w @ x, w @ y
    out["ratio_lo"], out["ratio_hi"] = _q(sy[sx > 0] / sx[sx > 0])
    if allowed:
        xbar, ybar = sx / sw, sy / sw
        vxx = (w @ (x * x)) / sw - xbar ** 2
        cxy = (w @ (x * y)) / sw - xbar * ybar
        has = vxx > 1e-9 * (1.0 + xbar ** 2)
        b = cxy[has] / vxx[has]
        out["slope_lo"], out["slope_hi"] = _q(b)
        out["intercept_lo"], out["intercept_hi"] = _q(ybar[has] - b * xbar[has])
        out["draws_without_slope"] = int(resamples - has.sum())
    return out


def predictor_range(pred: Mapping[str, dict]) -> Optional[dict]:
    """The spread over the chosen pairs (the predictions table) of d_c, half the touch model's predicted detour, and
    of d_c / L* (L*: the blocked world's shortest length, ``Lc_m``): min, median and max; and whether B0's slope can
    be printed at all (``cr_plan.B0_MIN_PAIRS`` pairs and a span of 2 d_c of ``cr_plan.B0_MIN_RANGE_M``)."""
    dc = {p: float(v[PREDICTED_EXTRA]) / 2 for p, v in pred.items() if _num(v.get(PREDICTED_EXTRA)) is not None}
    if not dc:
        return None
    rel = [dc[p] / float(pred[p]["Lc_m"]) for p in dc if (_num(pred[p].get("Lc_m")) or 0) > 0]

    def three(v):
        return [float(np.min(v)), float(np.median(v)), float(np.max(v))] if v else None
    span = 2 * (max(dc.values()) - min(dc.values()))
    ok = len(dc) >= P.B0_MIN_PAIRS and span >= P.B0_MIN_RANGE_M
    return {"pairs": len(dc), "d_c_m": three(list(dc.values())), "d_c_over_L": three(rel), "span_2dc_m": span,
            "slope_possible": ok}


def range_words(r: Optional[dict]) -> str:
    if not r:
        return "no predictions: no range"
    rel = r["d_c_over_L"]
    return (f"{r['pairs']} pairs: d_c {r['d_c_m'][0]:.1f} / {r['d_c_m'][1]:.1f} / {r['d_c_m'][2]:.1f} m (min / median / "
            f"max), d_c / L* " + (f"{rel[0]:.2f} / {rel[1]:.2f} / {rel[2]:.2f}" if rel else "not given") +
            f"; the predicted detour 2 d_c spans {r['span_2dc_m']:.1f} m: B0's slope "
            + ("can be printed" if r["slope_possible"] else "cannot be printed") +
            f" (it needs {P.B0_MIN_PAIRS} pairs and {P.B0_MIN_RANGE_M:g} m)")


def _test_row(name, family, units_name, values, scope, *, pairs, closures, runs, boot=None, boot_name="", note="",
              detours=None):
    t = S.test_units(values, margin=P.MARGIN["spl"])
    lo_b, hi_b = t["bootstrap_95"] if boot is None else boot
    return {"family": family, "comparison": name, "measure": "spl_world", "models": "+".join(scope),
            "units": units_name, "n": t["t"]["n"], "pairs": pairs, "closures": closures, "detours": detours,
            "runs": runs,
            "estimate": t["t"]["mean"], "lo": t["t"]["lo"], "hi": t["t"]["hi"], "p_t": t["t"]["p"],
            "p_sign_flip": t["sign_flip"]["p"], "sign_flip": t["sign_flip"]["method"], "boot_lo": lo_b,
            "boot_hi": hi_b, "boot": boot_name or f"over {units_name}", "lo90": t["equivalence"]["lo90"],
            "hi90": t["equivalence"]["hi90"], "equivalent": t["equivalence"]["equivalent"], "note": note}


RANGE_NAME = "B the range of the chosen pairs"


def read_predictions(path: Optional[Path]) -> Dict[str, dict]:
    """W9's frozen predictions per pair (CSV, ``cr_tables.PREDICTION_FIELDS``), or none; with B0's second dose
    (``DOSE_2F``: 2 max(0, f), W9's ``f_m`` = s_v - s_B) where f is given."""
    if not path:
        return {}
    with Path(path).open(newline="", encoding="utf-8") as fh:
        out = {r["pair"]: r for r in csv.DictReader(fh)}
    for r in out.values():
        f = _num(r.get("f_m"))
        r[DOSE_2F] = None if f is None else 2.0 * max(0.0, f)
    return out


def depth_rows(rows: List[dict], scope, pred: Mapping[str, dict]) -> List[dict]:
    """The measured depth into the blocked branch (``branch_depth``, columns entered, depth_m, short_of_slab_m of the
    table), per map in the blocked world, the cell (pair, model) the unit (Gemini's SC3, the coordinator, 18 Dec: a
    cell of two runs never weighs twice a cell of one): each cell's runs averaged (its depth, its distance short of
    the slab, the share of its runs that entered), then the cells pooled: the cells measured and the runs behind
    them, the share that entered (the mean over the cells whose pair can tell it), the median depth and the median
    distance short of the slab; beside them the median over the pairs of each of W9's models' depths (the
    predictions' columns depth_touch_m, depth_sight_m, depth_sight10_m, when given)."""
    out = []
    for mp in (DRAWN, LEFT_OUT):
        runs = [r for r in rows if r["map"] == mp and r["world"] == BLOCKED and r["model"] in scope
                and r.get("depth_m") is not None]
        if not runs:
            continue
        cells: Dict[tuple, list] = {}
        for r in runs:
            cells.setdefault((r["pair"], r["model"]), []).append(r)
        measured = sorted({r["pair"] for r in runs})
        models = {}
        for words, k in (("touch", "depth_touch_m"), ("first sight", "depth_sight_m"),
                         ("clear view within 10 m", "depth_sight10_m")):
            vals = [float(pred[p][k]) for p in measured if p in pred and _num(pred[p].get(k)) is not None]
            if vals:            # a pair without the value (W9: no such sight) is left out and the words say so
                models[words] = f"{np.median(vals):.1f} m" + (
                    f" ({len(vals)} of {len(measured)} pairs)" if len(vals) < len(measured) else "")
        entered = [float(np.mean([bool(r["entered"]) for r in c if r["entered"] is not None]))
                   for c in cells.values() if any(r["entered"] is not None for r in c)]
        blind = sorted({r["pair"] for r in runs if r["entered"] is None})
        out.append({"family": "descriptive", "comparison": f"B5 measured depth into the blocked branch: {mp} in the "
                    "blocked world", "measure": "depth_m", "models": "+".join(scope), "units": "cells (pair x model)",
                    "n": len(cells), "runs": len(runs),
                    "entered_share": float(np.mean(entered)) if entered else None, "entered_cells": len(entered),
                    "estimate": float(np.median([np.mean([r["depth_m"] for r in c]) for c in cells.values()])),
                    "short_of_slab_median_m": float(np.median([np.mean([r["short_of_slab_m"] for r in c])
                                                               for c in cells.values()])),
                    "note": "; ".join([f"{k} {v}" for k, v in models.items()] + (
                        [f"entered not told on {', '.join(blind)} (the detour itself runs beside the branch)"]
                        if blind else []))})
    return out


DOSE_NAME = "B6 the same detour at two depths: gain at the deeper slab - at the shallower"


def dose_row(pairs: Mapping[str, dict], pred: Mapping[str, dict], scope) -> Optional[dict]:
    """The within-detour dose contrast (the coordinator, 18 Dec: a detour with two slab positions, the same detour at
    two depths), descriptive: per detour with two or more closures, the mean gain over the measured pairs of its
    deepest closure (the largest mean predicted detour, W9's ``predicted_extra_m``) minus that of its shallowest;
    beside it the same difference of the predicted detours and of W9's predicted gain (touch). None when no detour
    has two closures, or the predictions do not say which is deeper."""
    by: Dict[str, Dict[str, list]] = {}
    for p, v in pairs.items():
        by.setdefault(v["unit"], {}).setdefault(v["closure"], []).append(p)
    diffs, extra, gain, named = [], [], [], []
    for u, closures in sorted(by.items()):
        if len(closures) < 2:
            continue
        depth = {c: [_num(pred.get(p, {}).get(PREDICTED_EXTRA)) for p in ps] for c, ps in closures.items()}
        if any(x is None for xs in depth.values() for x in xs):
            return None
        order = sorted(closures, key=lambda c: float(np.mean(depth[c])))
        deep, shallow = order[-1], order[0]
        diffs.append(float(np.mean([pairs[p]["gain"] for p in closures[deep]])
                           - np.mean([pairs[p]["gain"] for p in closures[shallow]])))
        extra.append(float(np.mean(depth[deep]) - np.mean(depth[shallow])))
        g = [[_num(pred.get(p, {}).get("predicted_gain")) for p in closures[c]] for c in (deep, shallow)]
        gain.append(None if any(x is None for xs in g for x in xs) else float(np.mean(g[0]) - np.mean(g[1])))
        named.append(f"{u}: {deep} - {shallow} {diffs[-1]:+.3f} (predicted detour {extra[-1]:+.1f} m"
                     + (f", gain {gain[-1]:+.3f})" if gain[-1] is not None else ")"))
    if not diffs:
        return None
    t = S.paired_t(diffs)
    return {"family": "descriptive", "comparison": DOSE_NAME, "measure": "spl_world", "models": "+".join(scope),
            "units": "detours with two depths", "n": t["n"], "estimate": t["mean"], "lo": t["lo"], "hi": t["hi"],
            "predicted_extra_m": float(np.mean(extra)),
            "predicted_gain": None if None in gain else float(np.mean(gain)), "note": "; ".join(named)}


def tests_from(path: Path, predictions: Optional[Path] = None, *, seed: int = S.SEED,
               shared_trips: bool = False, models: Optional[List[str]] = None,
               runs_per_cell: Optional[int] = None, losses_as_failures: bool = False,
               route_note: Optional[Path] = None, reference: Optional[Path] = None) -> List[dict]:
    """Every line of the arm (module docstring). ``shared_trips``: the plan shares trips between pairs on purpose;
    without it a trip with two pairs is refused. ``models``: the plan's (the results file's cells); without them, the
    table's. A model whose runs are all missing leaves the lines of both models together with no pair (Gemini's S7):
    the other model's own lines stay exploratory. ``runs_per_cell``: the plan's (``runs_row``; None: an old round);
    ``losses_as_failures``: this is the second table's (``runs_row``). ``route_note``: W9's branch file (rule v5.1
    on) or route note (``read_route_note``), for the stretch the pairs of one detour share. B1 and B2 carry their
    ``label`` (``pooled_label``) and their arms' runs and successes (``arm_counts``); by detour the same counts, which
    add up to the pooled ones. ``reference``: the reference reader's own table (``reference_walks``): its lines
    stand beside B4's, and no other line reads it."""
    rows = read_table(path)
    if any(r["model"] == REFERENCE for r in rows):
        raise SystemExit(f"refused: the arm's table {path} holds lines of {REFERENCE}: its walks have a table of "
                         "their own (reference), so that no test of the arm can read one as a model's run")
    ref = reference_walks(reference)
    note_of_routes = read_route_note(route_note)
    # a pair the shares name but the table lacks is said, never dropped unsaid (a key spelt otherwise, as W9's route
    # note's "g54.3" against the plan's "g54_3", would leave its detour's stretch out)
    unnamed = sorted({p for e in note_of_routes or [] for p in e["pairs"]} - {r["pair"] for r in rows})
    unit_of = {r["pair"]: r["unit"] for r in rows}
    effects = pair_effects(rows)
    models = list(models or []) or [m for m in P.MODELS if any(r["model"] == m for r in rows)] or \
        sorted({r["model"] for r in rows})
    pred = read_predictions(predictions)
    out = []
    for scope in [models] + ([[m] for m in models] if len(models) > 1 else []):
        both = scope == models
        pairs = pair_values(effects, scope)
        closures = sorted({v["closure"] for v in pairs.values()})
        detours = sorted({v["unit"] for v in pairs.values()})
        rule = unit_rule(len(detours))
        runs = sum(1 for r in rows if r["spl"] is not None and r["model"] in scope and r["pair"] in pairs)
        unmeasured = len({p for p, m in effects if m in scope} - set(pairs))
        note = (f"{unmeasured} pair(s) not fully measured, left out; " if unmeasured else "") + (
            f"detours fixed ({len(detours)} < {P.CLOSURE_TEST_MIN}): the claim is about these blocked ways"
            if rule == "pairs" else f"detours as units ({len(detours)} >= {P.CLOSURE_TEST_MIN})")
        crossed = crossed_bootstrap(effects, scope, seed=seed) if rule == "detours" else None
        one_goal = len({v["goal"] for v in pairs.values()}) <= 1      # then the crossed draw is over detours alone
        crossed_words = "over detours (one goal)" if one_goal else "crossed: detours and goals drawn apart"
        # both models together: B0 and B5 too use only the measured pairs, as B1 to B4 do (every pooled number only
        # where both halves have ended; each model's own lines use all of its pairs)
        seen = [r for r in rows if r["pair"] in pairs] if both and len(scope) > 1 else rows
        shared = trips_with_two_pairs(pairs)
        if shared and not shared_trips:
            raise SystemExit(f"refused: trips with two pairs ({', '.join(shared)}), and the plan does not share trips "
                             "on purpose: every pair needs its own trip (the coordinator, 18 Dec)")
        scope_words = scope_sentence(pairs) if pairs else ""
        sight_check = sight_rule(pairs, pred) if both else None
        if both:
            sight = sight_words(sight_check, len(pairs))
            out.append({"family": "descriptive", "comparison": "B the claim is about", "models": "+".join(scope),
                        "units": rule, "n": len(pairs), "closures": len(closures), "detours": len(detours),
                        "note": scope_words + sight + ("; every trip has one pair" if not shared else
                                                       f"; trips shared on purpose: {', '.join(shared)}")
                        + (f"; the shares from the junction to the slab name pairs not in this table: "
                           f"{', '.join(unnamed)}" if unnamed else "")})
            out.append(runs_row(rows, pairs, scope, runs_per_cell, losses_as_failures))
        for col, (name, which) in enumerate(zip(P.CLOSURE_SECONDARY, ("cost", "gain"))):
            by_pair = {p: v[which] for p, v in pairs.items()}
            family = "secondary" if both else "exploratory"
            counts = {**arm_counts(rows, set(pairs), scope, which), "label": pooled_label(pairs, rule)}
            if rule == "detours":
                q = ((float(np.quantile(crossed[:, col], 0.025)), float(np.quantile(crossed[:, col], 0.975)))
                     if crossed is not None and len(crossed) else (None, None))
                out.append({**_test_row(name, family, "detours", unit_values(effects, which, scope), scope,
                                        pairs=len(pairs), closures=len(closures), detours=len(detours), runs=runs,
                                        boot=q, boot_name=crossed_words, note=note), **counts})
                out.append({**_test_row(f"{name} [over pairs]", "exploratory", "pairs", by_pair, scope,
                                        pairs=len(pairs), closures=len(closures), detours=len(detours), runs=runs,
                                        note="the pair test beside the detour test"), **counts})
            else:
                row = _test_row(name, family, "pairs", by_pair, scope, pairs=len(pairs), closures=len(closures),
                                detours=len(detours), runs=runs, note=f"{note}; {scope_words}")
                means = list(unit_values(effects, which, scope).values())
                row["detour_mean"] = float(np.mean(means)) if means else None
                out.append({**row, **counts})
            if which == "gain" and sight_check and sight_check["reading"] == "Q" and sight_check["pass_a"]:
                keep = {p: v for p, v in pairs.items() if p in set(sight_check["pass_a"])}
                values = {p: v["gain"] for p, v in keep.items()}
                if rule == "detours":
                    values = {u: float(np.mean([v["gain"] for v in keep.values() if v["unit"] == u]))
                              for u in sorted({v["unit"] for v in keep.values()})}
                t = S.paired_t(list(values.values()))
                out.append({"family": "descriptive", "comparison": name + A_SUBSET, "measure": "spl_world",
                            "models": "+".join(scope), "units": rule, "n": t["n"], "pairs": len(keep),
                            "detours": len({v["unit"] for v in keep.values()}), "estimate": t["mean"], "lo": t["lo"],
                            "hi": t["hi"], "note": f"rule S in force: reading Q; {len(keep)} of {len(pairs)} pairs "
                                                   "pass reading A too"})
            for u in detours:             # always: the same contrast by detour, a description below 6 detours
                mine = {p for p, v in pairs.items() if v["unit"] == u}
                t = S.paired_t([pairs[p][which] for p in sorted(mine)])
                out.append({"family": "descriptive" if rule == "pairs" else "exploratory",
                            "comparison": f"{name} [detour {u}]", "measure": "spl_world", "models": "+".join(scope),
                            "units": "pairs of one detour", "n": t["n"], "pairs": t["n"], "estimate": t["mean"],
                            "lo": t["lo"], "hi": t["hi"], **arm_counts(rows, mine, scope, which),
                            **shared_stretch(note_of_routes, mine),
                            "note": ("descriptive, no test: the pairs of one detour end at the same closed place"
                                     if rule == "pairs" else "by detour")})
            if both and shared:
                once = one_pair_per_trip(pairs, seed)
                if len(once) < len(pairs):
                    out.append(_test_row(f"{name} [one pair per trip]", "exploratory", "pairs",
                                         {p: v[which] for p, v in once.items()}, scope, pairs=len(once),
                                         closures=len({v["closure"] for v in once.values()}), runs=None,
                                         note=f"one pair per trip, drawn with seed {seed}: {len(pairs) - len(once)} "
                                              f"pair(s) of shared trips left out"))
        # B3: p* from the measured means, beside W9's frozen predictions
        if rule == "pairs":
            cost_u, gain_u = {p: v["cost"] for p, v in pairs.items()}, {p: v["gain"] for p, v in pairs.items()}
            boot = pair_bootstrap(pairs, seed=seed)
        else:
            cost_u, gain_u = unit_values(effects, "cost", scope), unit_values(effects, "gain", scope)
            boot = crossed
        p_star = break_even(float(np.mean(list(cost_u.values()))) if cost_u else None,
                            float(np.mean(list(gain_u.values()))) if gain_u else None)
        ps = [break_even(c, g) for c, g in (boot if boot is not None else [])]
        ps = [p for p in ps if p is not None]
        frozen = ", ".join(f"{v:.2f} ({k})" for k, v in P.W9_FROZEN_P_STAR.items())
        out.append({"family": "descriptive", "comparison": "B3 break-even closure probability p*",
                    "measure": "spl_world", "models": "+".join(scope), "units": rule, "n": len(cost_u),
                    "estimate": p_star, "boot_lo": float(np.quantile(ps, 0.025)) if ps else None,
                    "boot_hi": float(np.quantile(ps, 0.975)) if ps else None,
                    "boot": f"over {rule}; draws where cost or gain is not positive have no p* "
                            f"({0 if boot is None else len(boot) - len(ps)} of {0 if boot is None else len(boot)})",
                    "note": (f"W9's frozen predictions: {frozen}" if p_star is not None else
                             f"cost or gain not positive: one map wins at every p; W9's frozen predictions: {frozen}")})
        # B0, conditional on arrival: walked lengths against the predicted detour, the touch model first; run 1 of
        # each cell alone (its entry never hangs on how many runs it had), and with more runs per cell beside it the
        # touch line over every run, which says that its entry depends on the runs made (Gemini's SC3)
        many = any(run_k(r) > 0 for r in seen if r["model"] in scope)
        doses = [P.PREDICTION_MODELS[0][:2], ("dose 2 f, the least a robot that looks pays", DOSE_2F)] + \
            [m[:2] for m in P.PREDICTION_MODELS[1:]]
        for first, version, name in [(True, "two", P.B0_NAME), (True, "one", P.B0_ONE_ARM_NAME)] + (
                [(False, "two", P.B0_NAME + B0_EVERY_RUN), (False, "one", P.B0_ONE_ARM_NAME + B0_EVERY_RUN)]
                if many else []):
            pts = walked_points(seen, scope, first_run_only=first)
            points, planned, left = pts[version]
            arrived = pts["arrived"]
            for label, column in doses if first else doses[:1]:
                if not any(_num(v.get(column)) is not None for v in pred.values()):
                    continue
                use = [q for q in points if _num(pred.get(q["pair"], {}).get(column)) is not None]
                fit = fit_against([float(pred[q["pair"]][column]) for q in use], [q["observed"] for q in use],
                                  [q["pair"] for q in use], seed=seed,
                                  units=[unit_of[q["pair"]] for q in use] if rule == "detours" else None)
                gone = ", ".join(f"{p} ({m}" + (f"; predicted {float(pred[p][column]):.1f} m)" if _num(
                    pred.get(p, {}).get(column)) is not None else ")") for p, m in left)
                out.append({"family": "descriptive", "comparison": name + ("" if label == "touch" else f" [{label}]"),
                            "measure": "walked_m", "models": "+".join(scope), "units": "pairs x models",
                            "n": fit["points"], "pairs": fit["pairs"], "matched": f"{len(points)}/{len(planned)}",
                            "estimate": fit["ratio"], "lo": fit["ratio_lo"], "hi": fit["ratio_hi"],
                            **{k: fit[k] for k in ("observed_mean", "predicted_mean", "range_m", "slope", "slope_lo",
                                                   "slope_hi", "intercept", "intercept_lo", "intercept_hi")},
                            "boot": f"over {rule} ({S.BOOT} draws; {fit['draws_without_slope']} without a slope)",
                            "note": "; ".join(x for x in (
                                "conditional on arrival", ("run 1 of each cell alone" if many else "") if first else (
                                    f"every run: a cell enters when any of its runs arrived, so its entry depends on "
                                    f"the runs made; runs arrived (pairs x models with both maps): with the way "
                                    f"drawn {arrived[DRAWN][0]} of {arrived[DRAWN][1]}, left out "
                                    f"{arrived[LEFT_OUT][0]} of {arrived[LEFT_OUT][1]}"), fit["no_slope"],
                                f"{len(points) - len(use)} point(s) without a prediction" if len(use) < len(points)
                                else "", f"left out (did not arrive): {gone}" if left else "") if x)})
        out += depth_rows(seen, scope, pred)
        # B4: observed minus W9's frozen predictions, the gain under each model (touch first) and the cost
        for which, label, column in [("gain", lab, col) for lab, _, col in P.PREDICTION_MODELS] + \
                [("cost", "", "predicted_cost")]:
            dev = {p: v[which] - float(pred[p][column]) for p, v in pairs.items()
                   if p in pred and _num(pred[p].get(column)) is not None}
            if not dev:
                continue
            units = dev if rule == "pairs" else {
                u: float(np.mean([d for p, d in dev.items() if pairs[p]["unit"] == u]))
                for u in sorted({pairs[p]["unit"] for p in dev})}
            t = S.paired_t(list(units.values()))
            out.append({"family": "descriptive", "comparison": f"B4 observed - predicted {which}"
                        + (f" ({label})" if label else ""), "measure": "spl_world", "models": "+".join(scope),
                        "units": rule, "n": t["n"], "estimate": t["mean"], "lo": t["lo"], "hi": t["hi"],
                        "note": "every measured pair (a run that did not arrive counts with SPL 0)"})
        # beside it: observed minus the reference reader's own cost (its walks with the way drawn and left out in
        # the open world), over the measured pairs it walked both ways
        dev = {p: v["cost"] - reference_cost(ref[p]) for p, v in pairs.items()
               if p in ref and reference_cost(ref[p]) is not None}
        if dev:
            units = dev if rule == "pairs" else {
                u: float(np.mean([d for p, d in dev.items() if pairs[p]["unit"] == u]))
                for u in sorted({pairs[p]["unit"] for p in dev})}
            t = S.paired_t(list(units.values()))
            out.append({"family": "descriptive", "comparison": REFERENCE_COST, "measure": "spl_world",
                        "models": "+".join(scope), "units": rule, "n": t["n"], "pairs": len(dev),
                        "estimate": t["mean"], "lo": t["lo"], "hi": t["hi"],
                        "note": f"the measured pairs the reference reader walked with the way drawn and with it left "
                                f"out in the open world ({len(dev)} of {len(pairs)}); its cost is its own SPL "
                                "difference there"})
        dose = dose_row(pairs, pred, scope)
        if dose:
            out.append(dose)
    if pred:
        span = predictor_range(pred)
        out.append({"family": "descriptive", "comparison": RANGE_NAME, "models": "+".join(models),
                    "n": span["pairs"] if span else 0, "note": range_words(span), "range": span})
    if ref:
        out.append(reference_row(ref, pred, models))
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--runs-table", type=Path, help="the arm's run table; without it, only the chosen pairs' range")
    ap.add_argument("--predictions", type=Path)
    ap.add_argument("--route-note", type=Path,
                    help="W9's branch file (its per_unit, rule v5.1 on) or route note (reports/W9/order2/"
                         "route_note.json): the stretch from the junction to the slab two pairs of one detour share")
    ap.add_argument("--reference", type=Path,
                    help="the reference reader's own table (cr_tables.py writes closures_reference.csv): its walks "
                         "beside B4's predictions")
    a = ap.parse_args(argv)
    if not a.runs_table:
        if not a.predictions:
            ap.error("give --runs-table, --predictions or both")
        print(range_words(predictor_range(read_predictions(a.predictions))))
        return 0
    for r in tests_from(a.runs_table, a.predictions, route_note=a.route_note, reference=a.reference):
        print({k: v for k, v in r.items() if v not in (None, "")})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
