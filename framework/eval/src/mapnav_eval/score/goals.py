"""Goals as declared predicates (``mapnav.goal/1``): a small typed tree in the episode row, evaluated on the TRUE trace
on the evaluation side. EVALUATION SIDE ONLY.

An episode row may carry ``goal_spec``::

    {"schema": "mapnav.goal/1",
     "tree": {"any_of": [{"sequence": [{"pass": {"circle": {"x": 10, "y": 4, "r": 3}}}, {"reach": "headline"}]},
                         {"sequence": [{"avoid": {"polygon": [[0, 0], [5, 0], [5, 5]]}}, {"reach": "headline"}]}]}}

Nodes: ``reach(zone)`` (zone "headline", "middle" or "outer": the episode's success zones around its goal footprint, or
a region), ``pass(region)`` (the true trace enters the region), ``sequence[...]`` (stages in order, plus ``avoid``
items), ``any_of[...]`` (options: sequences or single stages; not nested inside a sequence) and ``avoid(region)``
(a constraint on the whole option, not a stage: entering the region fails it). A region is ``{"circle": {x, y, r}}``
or ``{"polygon": [[x, y], ...]}`` in the simulator's world frame, kept in the sealed truth like the rest of the row.
Every option must end in ``reach("headline")``: success stays the headline, so a declared tree's success implies the
footprint's (the false arrival, the zone columns and SPL's reference length stay the footprint's and never contradict
it; SPL's L* is the shortest route to the goal, not through the stages). A row without ``goal_spec`` has the default
goal, ``sequence[reach("headline")]``, whose success is exactly ``outcome.success``.

``evaluate`` gives per run:
- ``success``: some option has every stage but the last satisfied in order on the trace, its last stage holding at the
  FINAL pose, no avoid region entered, a declared arrival and an init gate that did not fail (unknown declaration:
  None);
- ``progress``: 1.0 for a successful option (full success is full credit, as BEHAVIOR's Q-score); else the stages
  newly satisfied in order over the option's stages. A stage that held at spawn earns credit only after the trace left
  it and came back (no credit for what held at spawn); an option whose avoid region was entered scores 0.
- the option reported (``option``, its ``stages_total`` the denominator): a successful one if any, else the one with
  the most progress (the first on a tie); a run with no trace to score reports the first option with progress 0. The
  denominator is fixed by the tree and that rule, never by how far the run went.
- ``in_order``: whether the reported option's stages before the last held in order on the trace with no avoid region
  entered (``failure``: a run that misses them fails with ``missed_stage``).
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from typing import Callable, Optional, Tuple, Union

import numpy as np

from .refusal import SpecRefused

GOAL_SCHEMA = "mapnav.goal/1"
ZONES = ("headline", "middle", "outer")
DEFAULT_SPEC = {"schema": GOAL_SCHEMA, "tree": {"sequence": [{"reach": "headline"}]}}


class GoalSpecError(SpecRefused):
    """An episode row's ``goal_spec`` the scorer cannot read."""


@dataclass(frozen=True)
class Region:
    """A circle ``(x, y, r)`` or a polygon ``((x, y), ...)`` in the world frame."""
    kind: str
    coords: Tuple

    def contains(self, xy: np.ndarray) -> np.ndarray:
        """Per point of ``xy`` (N x 2): inside or on the boundary."""
        if self.kind == "circle":
            x, y, r = self.coords
            return np.hypot(xy[:, 0] - x, xy[:, 1] - y) <= r
        import shapely
        poly = shapely.Polygon(self.coords)
        return shapely.intersects_xy(poly, xy[:, 0], xy[:, 1])


@dataclass(frozen=True)
class Reach:
    zone: Optional[str] = None           # one of ZONES, or None with a region
    region: Optional[Region] = None


@dataclass(frozen=True)
class Pass:
    region: Region


@dataclass(frozen=True)
class Avoid:
    region: Region


Stage = Union[Reach, Pass]


@dataclass(frozen=True)
class Sequence:
    stages: Tuple[Stage, ...]
    avoid: Tuple[Avoid, ...] = ()


@dataclass(frozen=True)
class Goal:
    """A goal in canonical form: any of its options (sequences); ``sha256`` of the spec it was read from."""
    options: Tuple[Sequence, ...]
    sha256: str
    declared: bool                       # False: the row had no goal_spec (the default goal)


@dataclass(frozen=True)
class GoalResult:
    success: Optional[bool]
    progress: float
    stages_done: int
    stages_total: int
    option: int
    avoid_entered: bool
    in_order: bool

    def as_dict(self) -> dict:
        return {"success": self.success, "progress": self.progress, "stages_done": self.stages_done,
                "stages_total": self.stages_total, "option": self.option, "avoid_entered": self.avoid_entered,
                "in_order": self.in_order}


# ------------------------------------------------------------------------------------------------- reading
def _refuse(code: str, problem: str, fix: str):
    raise GoalSpecError(code, problem, fix)


def _num(v) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool) and np.isfinite(v)


def _region(d) -> Region:
    if isinstance(d, dict) and set(d) == {"circle"} and isinstance(d["circle"], dict):
        c = d["circle"]
        if set(c) == {"x", "y", "r"} and all(_num(c[k]) for k in "xyr") and c["r"] > 0:
            return Region("circle", (float(c["x"]), float(c["y"]), float(c["r"])))
    if isinstance(d, dict) and set(d) == {"polygon"} and isinstance(d["polygon"], list) and len(d["polygon"]) >= 3:
        pts = d["polygon"]
        if all(isinstance(p, list) and len(p) == 2 and all(_num(v) for v in p) for p in pts):
            return Region("polygon", tuple((float(x), float(y)) for x, y in pts))
    _refuse("goal.region", f"not a region: {json.dumps(d)[:120]}",
            'give {"circle": {"x", "y", "r" > 0}} or {"polygon": [[x, y], ...] with at least 3 points}')


def _stage(d) -> Optional[Union[Stage, Avoid]]:
    """A stage or avoid node, or None for a node that is neither."""
    if not (isinstance(d, dict) and len(d) == 1):
        return None
    (key, val), = d.items()
    if key == "reach":
        if isinstance(val, str):
            if val not in ZONES:
                _refuse("goal.zone", f"reach names zone {val!r}", f"name one of {list(ZONES)} or give a region")
            return Reach(zone=val)
        return Reach(region=_region(val))
    if key == "pass":
        return Pass(_region(val))
    if key == "avoid":
        return Avoid(_region(val))
    return None


def _sequence(items) -> Sequence:
    if not isinstance(items, list) or not items:
        _refuse("goal.sequence", "a sequence is not a non-empty list", "list its stages in order")
    stages, avoid = [], []
    for it in items:
        node = _stage(it)
        if node is None:
            what = "an any_of" if isinstance(it, dict) and "any_of" in it else json.dumps(it)[:80]
            _refuse("goal.sequence_item", f"a sequence holds {what}",
                    "a sequence holds reach, pass and avoid nodes only; put the any_of at the top")
        (avoid if isinstance(node, Avoid) else stages).append(node)
    if not stages or stages[-1] != Reach(zone="headline"):
        _refuse("goal.last_stage", "an option does not end in reach(\"headline\")", "end every option with "
                '{"reach": "headline"}: success stays the headline (declared arrival in the headline zone)')
    return Sequence(tuple(stages), tuple(avoid))


def _option(node) -> Sequence:
    if isinstance(node, dict) and set(node) == {"sequence"}:
        return _sequence(node["sequence"])
    return _sequence([node])


def read_goal(spec: Optional[dict]) -> Goal:
    """The canonical goal of an episode row's ``goal_spec`` (None: the default goal); ``GoalSpecError`` otherwise."""
    declared = spec is not None
    spec = DEFAULT_SPEC if spec is None else spec
    if not isinstance(spec, dict) or spec.get("schema") != GOAL_SCHEMA or set(spec) != {"schema", "tree"}:
        _refuse("goal.schema", f"goal_spec is not a {GOAL_SCHEMA} document: {json.dumps(spec)[:120]}",
                f'give {{"schema": "{GOAL_SCHEMA}", "tree": ...}}')
    tree = spec["tree"]
    if isinstance(tree, dict) and set(tree) == {"any_of"}:
        if not isinstance(tree["any_of"], list) or not tree["any_of"]:
            _refuse("goal.any_of", "any_of is not a non-empty list", "list its options")
        options = tuple(_option(n) for n in tree["any_of"])
    else:
        options = (_option(tree),)
    digest = hashlib.sha256(json.dumps(spec, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return Goal(options, digest, declared)


# ------------------------------------------------------------------------------------------------- evaluation
def stage_holds(stage: Stage, xy: np.ndarray, zone_distance: Callable[[np.ndarray], np.ndarray],
                zones: dict) -> np.ndarray:
    """Per point of ``xy`` (N x 2): whether ``stage`` holds there. ``zone_distance``: the distance of each point to the
    goal's footprints (0 inside); ``zones``: the episode's success zones (``episode.success_zones``)."""
    if isinstance(stage, Reach) and stage.zone is not None:
        return zone_distance(xy) <= zones[f"{stage.zone}_m"]
    return stage.region.contains(xy)


def _first(mask: np.ndarray, start: int) -> Optional[int]:
    hit = np.nonzero(mask[start:])[0]
    return None if hit.size == 0 else start + int(hit[0])


def _option_result(opt: Sequence, path: np.ndarray, final_xy: np.ndarray, holds, declared, gate_failed):
    entered = False
    for av in opt.avoid:
        inside = av.region.contains(path)
        entered |= bool((inside & np.logical_or.accumulate(~inside)).any())   # entered after being outside it
    done, at = 0, 0
    for stage in opt.stages:
        h = holds(stage, path)
        armed = np.r_[False, np.logical_or.accumulate(~h)[:-1]] if h[0] else np.ones(len(h), bool)
        k = _first(h & armed, at)
        if k is None:
            break
        done, at = done + 1, k
    n, at, in_order = len(opt.stages), 0, True
    for stage in opt.stages[:-1]:                       # success: the stages before the last, in order on the trace
        k = _first(holds(stage, path), at)
        if k is None:
            in_order = False
            break
        at = k
    last_ok = bool(holds(opt.stages[-1], final_xy[None, :])[0])
    if declared is None:
        success = None
    else:
        success = bool(declared and not gate_failed and not entered and in_order and last_ok)
    progress = 1.0 if success else (0.0 if entered else done / n)
    return success, progress, (n if success else 0 if entered else done), n, entered, in_order and not entered


def evaluate(goal: Goal, path_xy: np.ndarray, final_xy, *, zone_distance, zones: dict,
             declared: Optional[bool], gate_failed: bool) -> GoalResult:
    """The goal on a true trace (module docstring). ``path_xy``: the true positions in time order, the spawn first and
    the final pose last (N x 2)."""
    path = np.asarray(path_xy, float).reshape(-1, 2)
    final_xy = np.asarray(final_xy, float)

    def holds(stage, xy):
        return stage_holds(stage, xy, zone_distance, zones)

    results = [_option_result(o, path, final_xy, holds, declared, gate_failed) for o in goal.options]
    # the option reported (module docstring): a successful one, else the most progress; max keeps the first on a tie
    best = max(range(len(results)), key=lambda i: (results[i][0] is True, results[i][1]))
    success = None if declared is None else any(r[0] for r in results)
    _, progress, done, n, entered, in_order = results[best]
    return GoalResult(success, round(float(progress), 4), done, n, best, entered, in_order)


def failed_run(goal: Goal) -> GoalResult:
    """A run with no trace to score (class D, nothing walked): the first option, progress 0 over its stages."""
    return GoalResult(None, 0.0, 0, len(goal.options[0].stages), 0, False, False)


__all__ = ["GOAL_SCHEMA", "ZONES", "DEFAULT_SPEC", "GoalSpecError", "Region", "Reach", "Pass", "Avoid", "Sequence",
           "Goal", "GoalResult", "read_goal", "stage_holds", "evaluate", "failed_run"]
