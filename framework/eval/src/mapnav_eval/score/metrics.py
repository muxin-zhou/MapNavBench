"""The metric registry and the map-navigation ladder. EVALUATION SIDE ONLY.

A ``Metric`` is ``(name, version, kind, compute(record, truth), interval)``: ``kind`` "rate" (a 0/1 value per run) or
"mean" (a number per run); ``interval`` "auto" (Wilson when every episode is one 0/1 run, else the cluster bootstrap)
or "cluster_bootstrap". The statistics (``stats.row_summaries``, ``stats.paired_difference``) iterate over the
registry, so a new metric needs no statistics code.

Where a value lives:
- a metric with a ``field`` has its one home in the record's ``outcome`` (success, SPL, false arrival: the scorer's
  columns since mapnav-episode-5); it is read there, never stored twice, so old records give their old values;
- every other metric is stored in the record's ``metrics`` block (``METRICS_SCHEMA``) as ``{version, value}``, filled by
  the scorer (``metrics_block``). A record without the block, or with another version of a metric, has that metric
  "not recorded" unless the metric needs only the record (``needs_truth`` False), which is then computed on read.
  Rescoring a run (``python -m mapnav_eval.score <run>/evaluation/score_inputs.json``) writes a new block and keeps the
  old values beside the new ones (``with_previous``): a stored value of another version than the registry's, a failure
  reason of another rules version, and an ``outcome`` home value the new scorer changed go to the block's
  ``previous`` map, ``"<name>@<version>"`` (an outcome value's version is the scorer that gave it:
  ``"outcome.<field>@<scorer sha256 12 hex>"``), and stay there through later rescores.

The ladder (``LADDER``, in order): the start check (setting U, version 2 since P24: under its record's rule; version 3 since P25: under its rule and share), reached the headline zone at any time, declared-arrival
success (the headline), SPL, false arrival, blind arrival (declared with no look since the last motion, read from the
method's event rows: ``events``), goal progress (``goals``), cost per metre and calls per metre (of the true path
walked; None for a run that walked nothing). Beside it (``BESIDE``): the geodesic progress and the excess walked over
the run's motions (``geodesic``), and the correct and false "can't" (``embodiment``). For a world's own truth
(``WORLD``, Stage 2): SPL against the world's own L* (``spl_world``), whether the run entered its closed corridor, how
deep (``turnaround_depth_m``, d_c), its walk beyond the world's L* (``turnaround_excess_m``) and d_c over that L*
(``closure``; None where the world names no closure geometry, or in W0 but ``spl_world``, which there is ``spl``). The
block also carries the run's failure reason and its navigation failure mode (``failure``: the reason's rules, then
how the walk failed, read off the true trace), its goal result (``goals.evaluate``), its per-motion rows
(``motions``, when the truth dump recorded motions and the area has a band raster), its scored "can't" (``cant``, a
declared_unreachable ending only) and its closure telemetry's inputs (``closure``, a world that names closure geometry
only).

An ``optional`` metric (``WORLD``'s) is reported only where it was recorded: a row summary (``stats.row_summaries``)
holds it when one of the row's runs recorded it, a paired comparison (``stats.paired_difference``) when one pair holds
it on both sides, so a folder of runs scored before it reads exactly as before (its text and its JSON).

``register`` adds a metric, and an installed distribution adds one (a ``Metric``) as an entry point of
``map2world.metrics`` (``mapnav_eval.extensions``), which ``registered()`` installs on first use; a second metric of a
name, or a name the row summary uses for its own keys (``RESERVED_NAMES``), is refused. A value a metric computes is
stored as JSON can hold it: a bool, a finite number as a float, anything else None (``_json_value``).
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Callable, Dict, Optional, Tuple

import numpy as np

from . import closure as C
from . import goals as G
from ..extensions import Group
from .embodiment import cant_column, cant_verdict
from .events import blind_arrival
from .failure import (FAILURE_REASON_VERSION, NAV_FAILURE_MODE_VERSION, StuckRule, failure_reason, is_stuck,
                      nav_failure_mode)
from .geodesic import totals as geodesic_totals
from .refusal import SpecRefused

METRICS_SCHEMA = "mapnav.metrics/1"
KINDS = ("rate", "mean")
INTERVALS = ("auto", "cluster_bootstrap")
# The keys of a row summary that are not metrics (stats.row_summaries' own, its row key, compare's additions): a
# metric of one of these names would overwrite them, or be overwritten.
RESERVED_NAMES = frozenset({"method", "code", "variant", "row_label", "setting", "map_level", "condition",
                            "harness_version", "identity", "n_episodes", "n_runs", "n_class_d", "failure_reasons",
                            "nav_failure_modes",
                            "cost_usd_mean", "end_reasons", "table", "start_check", "start_check_reasons",
                            "inputs_used", "inputs_used_runs", "metrics", "blind_bar", "pointing_check",
                            "purpose"})


@dataclass(frozen=True)
class Truth:
    """What the metrics read of a scored episode's truth: the truth dump, the true trajectory (rows t, x, y, yaw) or
    None, the spawn and final positions, the distance of each true position to the goal (``path_d``, over ``path``: the
    spawn, the trajectory, the final pose), the success zones, the goal tree and its result on the trace, evaluated
    once (``truth_of``)."""
    doc: dict
    traj: Optional[np.ndarray]
    path: np.ndarray
    path_d: np.ndarray
    final_xy: np.ndarray
    zones: dict
    goal: G.Goal
    goal_result: G.GoalResult
    zone_distance: Callable[[np.ndarray], np.ndarray]
    events: Optional[Tuple[dict, ...]] = None      # the method's event rows (``events.read_events``); None: not given
    motions: Optional[Tuple[dict, ...]] = None     # the per-motion geodesic rows (``geodesic``); None: not computed
    # the walls rule's side of each position of ``path`` (``walls.Walls.sides``: 0 beyond the goal's stored radius, 1
    # its own side, 2 behind a wall); None: the goal stores no walls (clean round W2)
    path_side: Optional[np.ndarray] = None


def truth_of(record: dict, *, doc, traj, path, final_xy, zones, goal, zone_distance, declared, gate_failed,
             events=None, motions=None, walls=None, zone=None) -> Truth:
    """The ``Truth`` of a scored episode, its goal evaluated once: a class-D or trace-less run is a failed run (progress
    0 over the tree's fixed denominator, ``goals.failed_run``), any other on the true trace (``goals.evaluate``) with
    the record's declared arrival and the init gate's verdict. ``events``: the method's event rows; ``motions``: the
    per-motion geodesic rows (``geodesic.motion_rows``); None when not known. ``walls``: the goal's stored walls
    (``walls.read``) and ``zone`` the union of its zones, the side of each position of the path taken from them
    (``Truth.path_side``); None: no walls."""
    path = np.asarray(path, float)
    if record.get("failure_class") == "D" or traj is None:
        result = G.failed_run(goal)
    else:
        result = G.evaluate(goal, path, final_xy, zone_distance=zone_distance, zones=zones, declared=declared,
                            gate_failed=gate_failed)
    side = None if walls is None or zone is None else np.asarray(walls.sides(path[:, 0], path[:, 1], zone))
    return Truth(doc=doc, traj=traj, path=path, path_d=zone_distance(path), final_xy=final_xy, zones=zones, goal=goal,
                 goal_result=result, zone_distance=zone_distance,
                 events=None if events is None else tuple(events), motions=None if motions is None else tuple(motions),
                 path_side=side)


@dataclass(frozen=True)
class Metric:
    name: str
    version: int
    kind: str
    compute: Callable[[dict, Optional[Truth]], Optional[float]]
    interval: str = "auto"
    field: Optional[str] = None          # its home in ``outcome``
    needs_truth: bool = False
    paired: bool = False                 # a paired comparison requires it (success, SPL)
    optional: bool = False               # reported only where recorded (module docstring)

    def read(self, record: dict) -> Optional[float]:
        """This metric's value in ``record`` (module docstring), as a float; None when unknown or not recorded."""
        if self.field is not None:
            v = (record.get("outcome") or {}).get(self.field)
        else:
            stored = ((record.get("metrics") or {}).get("values") or {}).get(self.name)
            if isinstance(stored, dict):
                v = stored.get("value") if stored.get("version") == self.version else None
            else:
                v = None if self.needs_truth else self.compute(record, None)
        if isinstance(v, bool):
            return 1.0 if v else 0.0
        return float(v) if isinstance(v, (int, float)) and math.isfinite(v) else None


REGISTRY: Dict[str, Metric] = {}


def register(metric: Metric) -> Metric:
    """Add ``metric`` to the registry; ``SpecRefused`` for a name already registered or a kind or interval unknown."""
    if metric.name in RESERVED_NAMES:
        raise SpecRefused("metric.reserved", f"{metric.name!r} is a key of the row summary, not a metric name",
                          f"name the metric otherwise (not one of {sorted(RESERVED_NAMES)})")
    if metric.name in REGISTRY:
        raise SpecRefused("metric.duplicate", f"a metric named {metric.name!r} is already registered",
                          "give the new metric its own name, or bump the version of the existing one")
    if metric.kind not in KINDS or metric.interval not in INTERVALS:
        raise SpecRefused("metric.kind", f"metric {metric.name!r} has kind {metric.kind!r}, interval "
                          f"{metric.interval!r}", f"use a kind of {list(KINDS)} and an interval of {list(INTERVALS)}")
    REGISTRY[metric.name] = metric
    return metric


def registered() -> Tuple[Metric, ...]:
    """Every registered metric, the ladder first, in registration order (the ``map2world.metrics`` plug-ins
    after it)."""
    _PLUGINS.ensure()
    return tuple(REGISTRY.values())


def plugin_record() -> list:
    """The installed ``map2world.metrics`` plug-ins, each {name, distribution, version, sha256}, in name order: what
    the scoring meta records, and folds into the scorer's sha256, beside the scorer's own files."""
    return [{k: p.as_dict()[k] for k in ("name", "distribution", "version", "sha256")}
            for _, p in sorted(_PLUGINS.ensure().items())]


# ------------------------------------------------------------------------------------------------- the ladder
def _outcome(field):
    return lambda record, truth: (record.get("outcome") or {}).get(field)


def _start_check(record, truth):
    """The init gate's verdict (setting U), under the rule its gate names (``start_check``: ground_share or
    nearest_nodes); None where it does not apply (setting K, a map-free harness)."""
    gate = ((record.get("localization") or {}).get("initial") or {}).get("gate") or {}
    return gate.get("pass") if isinstance(gate.get("pass"), bool) else None


def _reached_zone(record, truth):
    """The path was ever in the headline zone, by the arrival's own test (``walls.arrived``): within its radius and,
    where the goal stores walls, on its own side (a place behind a wall from the goal is not in its zone)."""
    near = np.asarray(truth.path_d, float) <= truth.zones["headline_m"]
    if truth.path_side is not None:
        near &= np.asarray(truth.path_side) != 2
    return bool(near.any())


def _per_metre(key):
    def compute(record, truth):
        v = (record.get("cost") or {}).get(key)
        walked = (record.get("outcome") or {}).get("path_length_m")
        if not (isinstance(v, (int, float)) and isinstance(walked, (int, float))) or isinstance(v, bool) \
                or walked <= 0:
            return None
        return round(float(v) / float(walked), 6)
    return compute


def _progress(record, truth):
    return truth.goal_result.progress


def _blind_arrival(record, truth):
    return None if truth.events is None else blind_arrival(truth.events)


def _geodesic(key):
    return lambda record, truth: None if truth.motions is None else geodesic_totals(truth.motions)[key]


def _cant(which):
    return lambda record, truth: cant_column(record, truth.doc, which, truth.events)


def _spl_world(record, truth):
    return C.spl_world(record, truth.doc)


def _turnaround(key):
    return lambda record, truth: C.turnaround(record, truth.doc, truth.traj)[key]


_PLUGINS = Group("metrics", register, lookup=lambda name: REGISTRY.get(name))
LADDER = tuple(register(m) for m in (
    # version 2 (2026-11-08, P24): the start check under its record's rule, ground_share for a new record (a map point
    # within the radius holding the share of G*), nearest_nodes for an old one; a value stored at version 1 is "not
    # recorded" until rescored, and a row of two rules is refused (row_identity.check_start_check_rules); version 3
    # (2026-11-08, P25): a new record's ground_share at share 0.05 (P24's at 0.2 keep theirs, a row of two shares is
    # refused the same way), so a value stored at version 2 is "not recorded" until rescored, with its old value kept
    Metric("start_check_passed", 3, "rate", _start_check),
    # version 2 (2026-12-18, clean round W2): the walls rule, as the arrival: a position behind a wall from the goal
    # (its stored walls, ``walls.Walls.side`` "far") is not in its zone, so a run that declares there never reached
    # it (the failure reason stopped_short, not walked_past_goal); a record without walls keeps its value, a value
    # stored at version 1 is "not recorded" until rescored, its old value kept beside the new one
    Metric("reached_zone", 2, "rate", _reached_zone, needs_truth=True),
    Metric("success", 1, "rate", _outcome("success"), field="success", paired=True),
    Metric("spl", 1, "mean", _outcome("spl"), field="spl", paired=True),
    Metric("false_arrival", 1, "rate", _outcome("false_arrival"), field="false_arrival"),
    # version 2 (clean round, W8): a compound tool's own result is no motion and the scan ends at the declaring call
    # (``events`` module docstring); version 1 made every arrival declared inside mip_nav's step blind, so a value
    # stored at version 1 is "not recorded" until rescored
    Metric("blind_arrival", 2, "rate", _blind_arrival, needs_truth=True),
    Metric("progress", 1, "mean", _progress, interval="cluster_bootstrap", needs_truth=True),
    Metric("cost_per_metre", 1, "mean", _per_metre("usd_list_equiv"), interval="cluster_bootstrap"),
    Metric("calls_per_metre", 1, "mean", _per_metre("calls"), interval="cluster_bootstrap"),
))
# Beside the ladder: the geodesic progress and excess walked over the run's motions (``geodesic``), and the scored
# "can't" ending (``embodiment``).
BESIDE = tuple(register(m) for m in (
    Metric("geodesic_progress_m", 1, "mean", _geodesic("geodesic_progress_m"), interval="cluster_bootstrap",
           needs_truth=True),
    Metric("excess_walked_m", 1, "mean", _geodesic("excess_walked_m"), interval="cluster_bootstrap", needs_truth=True),
    Metric("correct_cant", 1, "rate", _cant("correct_cant"), needs_truth=True),
    Metric("false_cant", 1, "rate", _cant("false_cant"), needs_truth=True),
))
# A world's own truth (Stage 2, ``closure``): SPL against the world's own L* (L_-^*; W0's frozen L* in W0, where it is
# ``spl``) and a closure world's turnaround telemetry, the true walk into its closed corridor (d_c) and beyond L_-^*.
WORLD = tuple(register(m) for m in (
    Metric("spl_world", 1, "mean", _spl_world, needs_truth=True, optional=True),
    Metric("entered_closed_corridor", 1, "rate", _turnaround("entered"), needs_truth=True, optional=True),
    Metric("turnaround_depth_m", 1, "mean", _turnaround("depth_m"), interval="cluster_bootstrap", needs_truth=True,
           optional=True),
    Metric("turnaround_excess_m", 1, "mean", _turnaround("excess_m"), interval="cluster_bootstrap", needs_truth=True,
           optional=True),
    Metric("dc_over_l_minus", 1, "mean", _turnaround("dc_over_l_minus"), interval="cluster_bootstrap",
           needs_truth=True, optional=True),
))


# ------------------------------------------------------------------------------------------------- the block
def _json_value(v):
    """A computed value as the record stores it: a bool, a finite number as a float, else None (numpy scalars too)."""
    if isinstance(v, (bool, np.bool_)):
        return bool(v)
    if isinstance(v, (int, float, np.integer, np.floating)) and math.isfinite(float(v)):
        return float(v)
    return None


def metrics_block(record: dict, truth: Truth, localization_record: Optional[dict] = None) -> dict:
    """The record's ``metrics`` block: every registered metric without an ``outcome`` home, the failure reason (with
    the run's ``localization_record`` when its localizations are optional and recorded, fw-19) and the goal result
    (``truth.goal_result``)."""
    values = {m.name: {"version": m.version, "value": _json_value(m.compute(record, truth))}
              for m in registered() if m.field is None}
    reached = values.get("reached_zone", {}).get("value")
    stuck = is_stuck(truth.traj, StuckRule.of(truth.doc))
    result = truth.goal_result
    reason = failure_reason(record, reached_zone=reached, stuck=stuck,
                            missed_stage=truth.goal.declared and not result.in_order,
                            localization_record=localization_record)
    nav = nav_failure_mode(record, path_d=truth.path_d, near_m=float(truth.zones["outer_m"]), traj=truth.traj,
                           stuck=stuck, trapped=C.ended_in_corridor(truth.doc, truth.final_xy),
                           localization_record=localization_record)
    block = {"schema": METRICS_SCHEMA, "values": values,
             "failure_reason": {"version": FAILURE_REASON_VERSION, "reason": reason},
             "nav_failure_mode": {"version": NAV_FAILURE_MODE_VERSION, "mode": None if nav is None else nav["mode"],
                                  "evidence": None if nav is None else nav["evidence"]},
             "goal": {"sha256": truth.goal.sha256, "declared": truth.goal.declared, **result.as_dict()}}
    if truth.motions is not None:
        block["motions"] = [dict(m) for m in truth.motions]
    cant = cant_verdict(record, truth.doc)
    if cant is not None:
        block["cant"] = cant
    closure = C.detail(record, truth.doc, truth.traj)
    if closure is not None:
        block["closure"] = closure
    return block


def with_previous(block: dict, record: dict, prior: Optional[dict], prior_scorer_sha256: Optional[str]) -> dict:
    """``block`` (a rescored record's, ``record``) with the values of ``prior`` (the record it replaces; None: none)
    kept beside the new ones in ``previous`` (module docstring). ``prior_scorer_sha256``: the scorer that scored
    ``prior`` (its scoring meta's ``sha256``; None: not known, and an outcome value it changed is kept under
    ``@unknown``)."""
    if not isinstance(prior, dict):
        return block
    old = prior.get("metrics") if isinstance(prior.get("metrics"), dict) else {}
    previous = dict(old.get("previous") or {})
    for name, stored in (old.get("values") or {}).items():
        now = block["values"].get(name)
        if isinstance(stored, dict) and (now is None or now.get("version") != stored.get("version")):
            previous[f"{name}@{stored.get('version')}"] = stored.get("value")
    fr = old.get("failure_reason")
    if isinstance(fr, dict) and fr.get("version") != block["failure_reason"]["version"]:
        previous[f"failure_reason@{fr.get('version')}"] = fr.get("reason")
    nm, now_nm = old.get("nav_failure_mode"), block.get("nav_failure_mode") or {}
    if isinstance(nm, dict) and nm.get("version") != now_nm.get("version"):
        previous[f"nav_failure_mode@{nm.get('version')}"] = nm.get("mode")
    was, now = prior.get("outcome") or {}, record.get("outcome") or {}
    tag = (prior_scorer_sha256 or "unknown")[:12]
    for m in registered():
        if m.field is not None and m.field in was and was[m.field] != now.get(m.field):
            previous[f"outcome.{m.field}@{tag}"] = was[m.field]
    return {**block, "previous": dict(sorted(previous.items()))} if previous else block
