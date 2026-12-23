"""The failure reason of a run: WHY a navigation failed, computed on the evaluation side from the true trace and the
record's events (its end reason, failure class, declared arrival and first localization), and for a run whose
localizations are optional and recorded (fw-19, mip_nav's ``localize=yes``) the runner's judgement of them (report.json
``localization_record``, ``mapnav_runner.scoring.recorded_localizations``: each judged at its own ``t_s``). EVALUATION
SIDE ONLY.

The end reason (``outcome.end_reason``) stays: it says how a run ended; the failure reason says what to fix. One
reason per run, the first rule that applies, infrastructure first, then localization, then navigation:

1. ``provider_failure`` / ``simulator_failure``: class D (``failure.type`` ProviderUnavailable / SimCrashed,
   SpawnFailed, SpawnDrift: every other class-D type), or the runner's end reason provider_failed / simulator_failed;
2. ``method_error``: class C, the method's own process failed (an error, a stall), except a wall timeout (rule 8);
3. ``never_localized``: setting U, a start check applied (an init gate that is not "not_applicable"), and no first
   localization. A run with a localization record (no start check: its localizations are optional and never gated)
   is not given this reason: never localizing was allowed, so its reason is what its walk did, and the record's
   ``never_localized`` stays a diagnostic beside it (version 5; ``RECORDED_NEVER_LOCALIZED_IS_REASON``);
4. ``localized_wrong``: the start check failed (the init gate's ``pass`` false: under ``ground_share`` the first
   localization's map point lies beyond the radius holding the share of G* around the true start; under the old
   records' ``nearest_nodes`` it named a node not among the nearest); for a run with a localization record, its first
   localization was judged wrong at its own time (``first_wrong``: its map point beyond the same radius around the true
   position then, or, a row with a node and no point, not the node nearest that position; unjudged: not this reason,
   and a point on a blank map is recorded unjudged, ``mapnav_runner.scoring.recorded_localizations``);
5. ``missed_stage``: a declared goal tree (``goals``) whose stages before the last did not hold in order, or whose avoid
   region was entered, on a trace that reached the headline zone;
6. ``walked_past_goal``: the true trace reached the headline zone at some time, and the run did not succeed there;
7. ``stopped_short``: arrival declared without the trace ever reaching the headline zone (in 5 to 7, "reached" is
   what the record's ``reached_zone`` metric says, its version stored beside it: once that metric counts a place
   behind a wall from the zone as not reached, a declaration there reads ``stopped_short``, not ``walked_past_goal``,
   with these rules unchanged);
8. ``stuck_or_blocked``: no arrival declared and the robot moved less than ``StuckRule.radius_m`` over the last
   ``StuckRule.window_s`` of simulated time, or the rescue limit ended the episode;
9. ``out_of_budget``: an episode or method budget ended the run (``budget:*``, ``execution_budget``,
   ``session_full``, ``wall_timeout``);
10. ``left_area``: the out-of-area rule ended the episode;
11. ``gave_up``: the method ended its trip without declaring arrival, none of the above.

Not yet: a ``fall`` reason (fw-7's taxonomy), and stuck thresholds from the body record (``mapnav.robot/1``
limits, the sim package's): until it carries them, ``StuckRule``'s defaults or the truth dump's ``body.limits.stuck``.

Beside the reason, the run's navigation failure mode (``nav_failure_mode``, Stage 2 Phase 0): HOW the walk failed,
read off the true trace alone, so a run whose reason is a localization rule's (``never_localized``: the method never
said where it was, under setting U) still says what its walk did. ``U`` is the area's outer success zone
(``success_zones.outer_m``, O25: 2 m indoors, 10 m outdoors), one length for "near the goal", "closer" and "farther"
at the area's own scale; the distances are to the goal's success region (the scorer's ``zone_distance``) at the
spawn, along the trace and at the end. One mode per run, the first rule that applies:

1. ``goal_miss_near``: the trace came within U of the goal and the run did not succeed;
2. ``dead_end_trap``: the run ended in a closure world's closed corridor (``closure.ended_in_corridor``: at least
   ``closure.ENTRY_DEPTH_M`` past its mouth);
3. ``start_localization_fail``: the method said where it started and was wrong (the init gate's ``pass`` false on
   a localization, or a localization record's ``first_wrong``; a gate failed for no localization at all is not this
   rule's, so a never-localized run is classified by its walk), or the trace never came U closer to the goal than
   its spawn: it set off the wrong way, or never;
4. ``stalled_loop``: the run ended stuck (``is_stuck``), at the rescue limit, or going over its own ground: at least
   ``LOOP_MIN_WALK_M`` walked and ``LOOP_PASSES`` passes over it (``ground_passes``: more than an out-and-back);
5. ``wrong_branch``: it ended U or more farther from the goal than its closest approach: it turned away from where it
   had got to;
6. ``budget_exhausted``: an episode or method budget ended it on its way (``BUDGET_ENDS``, ``budget:*``);
7. ``stopped_en_route``: none of these: it stopped on its way, short of the goal (declared there, gave up, left the
   area).

No mode (None) for a successful run, a class-D one, a method error (rule 2 of the reasons) or a spawn whose distance
to the goal is unknown. ``NAV_FAILURE_MODE_VERSION`` versions these rules; the failure reason's are unchanged by them.

A successful run has no failure reason (None). ``FAILURE_REASON_VERSION`` versions the rules; a record scored under
another version is not counted as this version's reason. Version 2 (2026-11-05) added the localization record to rules
3 and 4; a run without one scores as under version 1. Version 3 (2026-11-08, P24): a localization is a point on the
map; rule 3 counts a ground_share gate that holds a map point as a localization (its committed node may be none), and
rule 4 reads the ground_share verdict and a record's point verdicts; an ``unjudged`` gate (the evaluation side lacked
what to judge it on) fires neither rule 3 nor rule 4. A record judged under ``nearest_nodes`` (no map
point anywhere) gets the reason it got under version 2; records scored under versions 1 and 2 keep their scoring (their
stored reason is "not recorded" under this version until they are scored again). Version 4 (2026-11-08, P25): the same
rules; what rules 3 and 4 read is judged at the share its record names, ground_share's 0.05 for a new record (P24's
0.2 for a record judged before), so a count names one share: a record scored under version 3 is "not recorded" under
this version until it is scored again, and its stored reason stays beside the new one (``metrics.with_previous``).
Version 5 (clean round, W8; the owner's question, see ``RECORDED_NEVER_LOCALIZED_IS_REASON``): rule 3 no longer reads a
localization record, since fw-19 made those localizations optional; under version 4 it named failed setting-U
runs ``never_localized`` and hid what their walks did. The start check's
rule 3 and every other rule are unchanged.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional, Tuple

import numpy as np

from ..episode_end import END_OUT_OF_AREA, END_RESCUE_LIMIT

# The switch for the owner's question (clean round, W8): True gives fw-19's rule as approved (version 4), a run whose
# optional, recorded localizations never happened failing as never_localized in setting U; False, the default, gives
# version 5 (module docstring, rule 3). The version follows the switch, so a count always names one rule.
RECORDED_NEVER_LOCALIZED_IS_REASON = False
FAILURE_REASON_VERSION = 4 if RECORDED_NEVER_LOCALIZED_IS_REASON else 5
FAILURE_REASONS = ("provider_failure", "simulator_failure", "method_error", "never_localized", "localized_wrong",
                   "missed_stage", "walked_past_goal", "stopped_short", "stuck_or_blocked", "out_of_budget", "left_area",
                   "gave_up")
BUDGET_ENDS = ("execution_budget", "session_full", "wall_timeout")       # and every "budget:<cap>"
NAV_FAILURE_MODE_VERSION = 1
NAV_FAILURE_MODES = ("goal_miss_near", "dead_end_trap", "start_localization_fail", "stalled_loop", "wrong_branch",
                     "budget_exhausted", "stopped_en_route")
LOOP_CELL_M = 1.0              # the ground a pass is counted on: squares of a robot's length
LOOP_PASSES = 2.5              # more than an out-and-back (2 passes) over the ground the run covered
LOOP_MIN_WALK_M = 10.0         # a loop needs at least this much walked
GATE_NOT_APPLICABLE = "not_applicable"
GATE_UNJUDGED = "unjudged"      # P24: the evaluation side lacked what to judge the start check on (start_check)


@dataclass(frozen=True)
class StuckRule:
    """Stuck: less than ``radius_m`` of net motion over the last ``window_s`` simulated seconds. Defaults until the
    body record carries its own (the truth dump's ``body.limits.stuck``, when present, overrides them)."""
    window_s: float = 30.0
    radius_m: float = 1.0

    @classmethod
    def of(cls, truth_doc: Optional[dict]) -> "StuckRule":
        limits = (((truth_doc or {}).get("body") or {}).get("limits") or {}).get("stuck") or {}
        return cls(**{k: float(limits[k]) for k in ("window_s", "radius_m") if k in limits})


def is_stuck(traj: Optional[np.ndarray], rule: StuckRule) -> Optional[bool]:
    """Whether the trace (rows t, x, y, ...) moved less than the rule's radius over its last window; None when the
    trace is shorter than the window (nothing to say)."""
    if traj is None or len(traj) < 2 or traj[-1, 0] - traj[0, 0] < rule.window_s:
        return None
    tail = traj[traj[:, 0] >= traj[-1, 0] - rule.window_s, 1:3]
    return bool(np.max(np.linalg.norm(tail - tail[-1], axis=1)) < rule.radius_m)


def failure_reason(record: dict, *, reached_zone: Optional[bool], stuck: Optional[bool],
                   missed_stage: bool = False, localization_record: Optional[dict] = None,
                   recorded_never_localized_is_reason: Optional[bool] = None) -> Optional[str]:
    """The run's failure reason (module docstring), from its scored record, whether the true trace ever reached the
    headline zone (``reached_zone``), whether it ended stuck (``is_stuck``), whether a declared goal tree's earlier
    stages were missed (``missed_stage``: not ``in_order``) and, for a run whose localizations are optional and
    recorded, the runner's judgement of them (``localization_record``; None for every other run).
    ``recorded_never_localized_is_reason``: None reads ``RECORDED_NEVER_LOCALIZED_IS_REASON`` (version 5 when false,
    the stored version: ``FAILURE_REASON_VERSION``); True or False chooses the rule for this call alone."""
    if recorded_never_localized_is_reason is None:
        recorded_never_localized_is_reason = RECORDED_NEVER_LOCALIZED_IS_REASON
    out = record.get("outcome") or {}
    if out.get("success") is True:
        return None
    cls, ftype = record.get("failure_class"), (record.get("failure") or {}).get("type")
    end = out.get("end_reason") or ""
    if (cls == "D" and ftype == "ProviderUnavailable") or end == "provider_failed":
        return "provider_failure"
    if cls == "D" or end == "simulator_failed":            # every other class-D type is the simulator side's
        return "simulator_failure"
    if cls == "C" and end != "wall_timeout":
        return "method_error"
    setting_u = (record.get("ids") or {}).get("setting") == "U"
    if localization_record is not None:            # fw-19: recorded, never gated; judged at each one's own time
        if (recorded_never_localized_is_reason and setting_u          # version 4 only: optional, so no reason (v5)
                and localization_record.get("never_localized") is True):
            return "never_localized"
        if localization_record.get("first_wrong") is True:
            return "localized_wrong"
    initial = (record.get("localization") or {}).get("initial") or {}
    gate = initial.get("gate") or {}
    applicable = (setting_u and bool(gate)                                             # a start check was applied
                  and gate.get("status") not in (GATE_NOT_APPLICABLE, GATE_UNJUDGED))   # v3: unjudged is neither
    localized = initial.get("committed_node") is not None or gate.get("map_point") is not None    # v3: a point too
    if applicable and not localized and gate.get("pass") is not True:
        return "never_localized"
    if gate.get("pass") is False:
        return "localized_wrong"
    if reached_zone and missed_stage:
        return "missed_stage"
    if reached_zone:
        return "walked_past_goal"
    if out.get("declared_arrival"):
        return "stopped_short"
    if stuck or end == END_RESCUE_LIMIT:
        return "stuck_or_blocked"
    if end.startswith("budget") or end in BUDGET_ENDS:
        return "out_of_budget"
    if end == END_OUT_OF_AREA:
        return "left_area"
    return "gave_up"


# ------------------------------------------------------------------------------------------------- the navigation mode
def ground_passes(traj: Optional[np.ndarray], cell_m: float = LOOP_CELL_M) -> Tuple[Optional[float], float]:
    """(passes, walked_m) of a true trace (rows t, x, y, ...): the metres walked (a rescue's jump, two rows at one
    time, is not walked) and how many times over the ground it covered they went: walked over the ground's metres,
    the distinct ``cell_m`` squares the walked segments pass through (sampled every half cell) times ``cell_m``. A
    straight walk is about 1 pass, an out-and-back 2; passes is None for a trace that walked nothing."""
    if traj is None or len(traj) < 2:
        return None, 0.0
    rows = np.asarray(traj, float)
    walked, cells = 0.0, set()
    for i in range(len(rows) - 1):
        if rows[i + 1, 0] == rows[i, 0]:
            continue                                     # a rescue's jump: not walked
        a, b = rows[i, 1:3], rows[i + 1, 1:3]
        seg = float(np.linalg.norm(b - a))
        if seg <= 0:
            continue
        walked += seg
        n = int(math.ceil(seg / (cell_m / 2.0)))
        pts = a + np.outer(np.linspace(0.0, 1.0, n + 1), b - a)
        cells.update(map(tuple, np.floor(pts / cell_m).astype(np.int64).tolist()))
    if walked <= 0:
        return None, 0.0
    return walked / (len(cells) * cell_m), walked


def nav_failure_mode(record: dict, *, path_d, near_m: float, traj: Optional[np.ndarray], stuck: Optional[bool],
                     trapped: Optional[bool] = None, localization_record: Optional[dict] = None) -> Optional[dict]:
    """The run's navigation failure mode (module docstring) with its evidence, ``{"mode", "evidence"}``, or None (no
    mode: a success, class D, a method error, a spawn whose distance to the goal is unknown). ``path_d``: the
    distance to the goal of the spawn, each trace row and the end, in order (``metrics.Truth.path_d``); ``near_m``:
    U; ``traj``: the true trace; ``stuck``: ``is_stuck``'s verdict; ``trapped``: whether the run ended in a closed
    corridor (None: the world names none); ``localization_record``: as for ``failure_reason``."""
    out = record.get("outcome") or {}
    if out.get("success") is True:
        return None
    cls, end = record.get("failure_class"), out.get("end_reason") or ""
    if cls == "D" or end in ("provider_failed", "simulator_failed") or (cls == "C" and end != "wall_timeout"):
        return None
    d = np.asarray(path_d, float).reshape(-1)
    if len(d) == 0 or not math.isfinite(float(d[0])):
        return None
    start, best = float(d[0]), float(np.min(d[np.isfinite(d)]))
    last = float(d[-1]) if math.isfinite(float(d[-1])) else None
    passes, walked = ground_passes(traj)
    initial = (record.get("localization") or {}).get("initial") or {}
    gate = initial.get("gate") or {}
    localized = initial.get("committed_node") is not None or gate.get("map_point") is not None
    # wrong where it said it started; a gate failed for want of any localization is not (rule 3)
    start_wrong = (gate.get("pass") is False and localized) or (localization_record or {}).get("first_wrong") is True
    looped = passes is not None and walked >= LOOP_MIN_WALK_M and passes >= LOOP_PASSES
    if best <= near_m:
        mode = "goal_miss_near"
    elif trapped:
        mode = "dead_end_trap"
    elif start_wrong or best > start - near_m:
        mode = "start_localization_fail"
    elif stuck or end == END_RESCUE_LIMIT or looped:
        mode = "stalled_loop"
    elif last is not None and last >= best + near_m:
        mode = "wrong_branch"
    elif end.startswith("budget") or end in BUDGET_ENDS:
        mode = "budget_exhausted"
    else:
        mode = "stopped_en_route"
    evidence = {"near_m": round(float(near_m), 3), "start_m": round(start, 3), "best_m": round(best, 3),
                "end_m": None if last is None else round(last, 3), "walked_m": round(walked, 3),
                "passes": None if passes is None else round(passes, 3),
                "stuck": None if stuck is None else bool(stuck), "trapped": None if trapped is None else bool(trapped),
                "start_check_failed": start_wrong}
    return {"mode": mode, "evidence": evidence}
