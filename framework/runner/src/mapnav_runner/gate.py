"""The start of an episode on the evaluation side: the live init gate (setting U) and the given start pose (setting K).

Setting U: the method's FIRST counted ``localization`` row (mapnav.events/1: ``event_rows.counted_localizations``, a
row with a ``map_point`` or a node; in an old stream, the leading hypothesis region, rank 1, of its first
``stop_decision`` event that localizes), read live from its events.jsonl, must pass the start check under one of two
rules (``mapnav_eval.score``, module ``start_check``):

- ``ground_share`` (P24, amends O21), a row that carries ``map_point`` [fx, fy] (fractions of the level's map picture):
  the point is placed in the world through the level's warp, and passes when it lies within ``r`` of the settled true
  start, ``r`` the radius holding ``GROUND_SHARE_SHARE`` (0.05 since P25) of the area's G* by walkway length, floored by the warp's stated
  uncertainty (``ground_judge``: G* through ``truth.gstar``, a MapLadder area's from its store; the warp through
  ``truth.warp``). It needs no parse of the method's on the evaluation side.
- ``nearest_nodes`` (O21), a row with a node and no map point (an old record, scored as before): on the level's node
  table (the method's own topology with each node's world position), the node must be one of the nodes nearest the
  settled true start, ``NEAREST_NODES_SHARE`` (0.2) of the table's nodes and at least one. Without a node table (a level built
  with its map alone) such a row cannot be judged and fails, saying why.

The verdict keeps the rule and its numbers and, as diagnostics where the level's node table is held, the named node, the
true start node (the node nearest the settled true start, ``truth.nearest_node``) and the named node's undirected hop
count to it. A ``stop_decision`` with an empty ``localize`` (a fallback without localization) is not judged. The method
never receives the true node, the verdict or a coordinate.

Setting U for a harness that reads no map (its contract declares ``map_free``: ``mapnav_agent.config.Contract``,
which the runner checks again, ``designs.Design.map_free``): a localization is judged on the method's own map,
which a map-free method never reads, so the start check does not apply. It is recorded as NOT APPLICABLE
(``not_applicable_gate``: status ``not_applicable``, ``pass`` null, with its reason), never as passed or failed: the
episode is not stopped and not failed for it, and success is the declared arrival within the radius alone. Only the
declaration decides it: a harness that does not declare ``map_free`` and never localizes has not passed its gate
(METHOD_ENDED_BEFORE_INIT), so the check cannot be dropped by omission. (Why: a start check on a map the method
never reads would fail every map-free run for what it does not claim, and the declaration is checked against its
roles' channels, tools and inputs and, after the trip, its pictures and localizations; the score inputs refuse any
other gate whose pass is null. A default; owner review pending.)

Setting U for a harness that reads the map but names no place on it (its contract declares ``localization_free``,
checked again by the runner, ``designs.Design.localization_free``): it never localizes on the map, so the start check
does not apply either; it is recorded as not applicable with its own reason (``not_applicable_gate``), and a run that
localizes after all is a failed method after its trip (``scoring.localization_breach``). As for ``map_free``, only
the declaration decides it. A run of such a harness that chooses one of its contract's ``localizing`` values
(``designs.Design.localizing_in``, fw-19: the owner's "optional and recorded, no gate") may localize whenever it
likes: its start check is not applicable with its own reason (``LOCALIZING_REASON``), a localization is no breach, and
every counted localization is judged at its own time (``scoring.recorded_localizations``: a map point by its error in
metres and the same ground_share rule around the true position then, ``judge_point``; a node, as a diagnostic, by
``judge_node``), never against the start; a run that never localizes is a diagnostic, not a status.

Setting K: the episode row's start pose on the map (``settings.K.start_pose_map``, the public K oracle channel) is
given to the method at t = 0, so there is no live gate; it is recorded as passed. Its first localization with a map
point is the pointing check (``scoring.pointing_check``, report.json ``pointing_check``): its error against the given
start, which measures the model's pointing alone.
"""
from __future__ import annotations

from collections import deque
import math

from mapnav_eval.score import (GATE_UNJUDGED, GROUND_SHARE_RULE, GROUND_SHARE_SHARE, LOCALIZING_REASON,
                               NEAREST_NODES_RULE, NEAREST_NODES_SHARE, START_CHECK_RULE, START_CHECK_SHARE,
                               start_check_verdict)

GATE_EVENT_KIND = "localization"         # mapnav.events/1: the first counted localization (a map point or a node)
OLD_GATE_EVENT_KIND = "stop_decision"    # an old stream (rows without schema_version)
K_POSE_MATCH_M = 0.01            # the row's K start_pose_world vs the start actually used
K_POSE_MATCH_DEG = 0.01


def hops(edges, a, b):
    """Undirected hop count between two topology nodes (None when either is unknown or they are disconnected)."""
    graph = {}
    for u, v in edges:
        graph.setdefault(u, set()).add(v)
        graph.setdefault(v, set()).add(u)
    if a not in graph or b not in graph:
        return None
    seen, queue = {a: 0}, deque([a])
    while queue:
        node = queue.popleft()
        if node == b:
            return seen[node]
        for other in graph[node]:
            if other not in seen:
                seen[other] = seen[node] + 1
                queue.append(other)
    return None


def judge_node(node, t_s, trajectory, nodes_world):
    """A claimed node judged at time ``t_s`` as the gate judges the first one: (the node of the node table nearest the
    true position at t_s, its distance rounded to 0.01 m, the claimed node's undirected hop distance to it on the
    table's edges (None without a claim), the true position (x, y)); four Nones without a true position (no time, no
    trajectory) or without a node table. ``trajectory``: a ``truth.trajectory_array``."""
    from . import truth
    pose = truth.pose_at(trajectory, t_s)
    if pose is None or not nodes_world:
        return None, None, None, None
    true_node, d = truth.nearest_node(nodes_world, *pose)
    return true_node, round(d, 2), (hops(nodes_world["edges"], node, true_node) if node else None), pose


HOP_TOLERANCES = (0, 1, 2)       # the harnesses' summaries report localization accuracy at these hop errors


def hop_accuracy(hop_errors, tolerances=HOP_TOLERANCES) -> dict:
    """Localization accuracy over the judged localizations (``hop_errors``: each one's hop error, None when unknown
    or unreachable): the share of them within each hop tolerance, their count, the mean known hop error and the count
    unknown or unreachable."""
    known = [h for h in hop_errors if h is not None]
    n = len(hop_errors)
    return {**{f"within_{k}_hops": (sum(1 for h in known if h <= k) / n if n else None) for k in tolerances},
            "judged": n, "mean_hop_error": sum(known) / len(known) if known else None,
            "unknown_or_unreachable": n - len(known)}


def leading_region(decision):
    """The rank-1 region of a recorded decision dict (None if it has no hypothesis)."""
    hypotheses = [h for h in (decision or {}).get("localize") or [] if isinstance(h, dict) and h.get("region")]
    return min(hypotheses, key=lambda h: h.get("rank", math.inf))["region"] if hypotheses else None


def judge_point(map_point, t_s, trajectory, ground):
    """A map point judged at time ``t_s`` by the ground_share rule (P24): its placed position's error in metres from the
    true position at t_s (the scorer's ``truth.pose_at``) and the verdict around that position (``ground``: a
    ``mapnav_eval.score.GroundShare``); None without a true position (no time, no trajectory) or without a judge."""
    from . import truth
    pose = truth.pose_at(trajectory, t_s)
    if pose is None or ground is None:
        return None
    v = ground.verdict(map_point, pose)
    return {"map_point": v["map_point"], "error_m": v["predicted_m"], "r_m": v["r_m"],
            "share_radius_m": v["share_radius_m"], "warp_floor_m": v["warp_floor_m"], "pass": v["pass"]}


def ground_judge(area: str, level: str, share: float = GROUND_SHARE_SHARE):
    """The ground_share judge of a level (``mapnav_eval.score.GroundShare``): the area's G* walkways
    (``truth.gstar``: area C's from data/truth, a MapLadder area's from its store), the level's frame (``truth.frame``:
    its drawing, where the pose is told, the warp's own numbers on a plain drawing; ``truth.warp`` without
    ``JUDGE_IN_DRAWING``) and the uncertainty its warp.json states (``mapnav_eval.score.warp_floor_m``, None when none).
    ValueError for a G* the planar rule refuses (``GraphFloorsError``) or a warp's malformed uncertainty."""
    import json
    from pathlib import Path
    from mapnav_eval.score import GroundShare, walkway_segments, warp_floor_m
    from . import truth
    doc = json.loads(Path(truth.level_files(area, level)["warp"]).read_text())
    frame = truth.frame(area, level) if JUDGE_IN_DRAWING else truth.warp(area, level)
    return GroundShare(walkway_segments(truth.gstar(area)), frame, warp_floor_m(doc), share)


def level_blind_bar(area: str, level: str, split=None, episode_levels=None, share: float = GROUND_SHARE_SHARE) -> dict:
    """The blind bars of a map level (P24, P25) over the episodes (``truth``: the area's episode rows of the levels
    ``episode_levels``, default the level itself: a ladder rung may run another level's episodes; each row's REQUESTED
    start, not the settled one, which lies within 1 m of it), under the ground_share rule at ``share`` (the share the
    row's records were judged at: 0.05 since P25, 0.2 for P24's), each start's radius from the map level's
    ``ground_judge`` (its warp floor), the candidates G*'s nodes and points along its edges every ``BLIND_BAR_STEP_M``
    (``blind_bar_candidates``):

    - ``held_out`` (P25, the bar printed beside the start check and the one the chance-corrected score uses): the best
      point chosen on one half of the episodes and tested on the other, both ways, the two test rates averaged
      (``mapnav_eval.score.held_out_blind_bar``); the halves from each row's requested start alone
      (``held_out_halves`` of ``start_key``), so they are the same at every level of a ladder whose rows share their
      starts and do not depend on the rows' order; a half with no episode: status "not computed", bar null, why;
    - ``in_sample`` (a diagnostic): the best point chosen and scored on every episode (``blind_bar``).

    Returns {area, level, episode_levels, rule, share, step_m, warp_floor_m, split, held_out, in_sample}. ValueError
    when there is no such episode or its truth cannot be read."""
    from mapnav_eval.score import (BLIND_BAR_STEP_M, START_KEY_DECIMALS, blind_bar, blind_bar_candidates,
                                   held_out_blind_bar, held_out_halves, start_key)
    from . import truth
    levels = tuple(episode_levels or (level,))
    rows = [r for r in truth.read_episodes(area, split) if r.get("map_level") in levels]
    if not rows:
        raise ValueError(f"area {area} has no episode at level {'/'.join(levels)}")
    judge = ground_judge(area, level, share)
    starts = [(float(r["start"]["x"]), float(r["start"]["y"])) for r in rows]
    radii = [judge.radius(s) for s in starts]
    candidates = blind_bar_candidates(truth.gstar(area))
    halves = held_out_halves([start_key(*s) for s in starts])
    return {"area": area, "level": level, "episode_levels": list(levels), "rule": GROUND_SHARE_RULE,
            "share": judge.share, "step_m": BLIND_BAR_STEP_M, "warp_floor_m": judge.warp_floor_m,
            "split": {"key": f"requested start, x and y to {START_KEY_DECIMALS} decimals",
                      "episodes": [halves.count(0), halves.count(1)],
                      "starts": [len({start_key(*s) for s, h in zip(starts, halves) if h == k}) for k in (0, 1)]},
            "held_out": held_out_blind_bar(starts, radii, candidates, halves),
            "in_sample": blind_bar(starts, radii, candidates)}


def map_point(event):
    """The ``map_point`` of a localization row (``data.map_point``), None for a row without one (an old record's)."""
    data = event.get("data") if isinstance(event, dict) else None
    return data.get("map_point") if isinstance(data, dict) and event.get("kind") == GATE_EVENT_KIND else None


def first_localization(events):
    """The first localization the gate judges: a mapnav.events/1 ``localization`` row with ``counted`` true and a
    map point or a node, or in an old stream a stop_decision with a leading hypothesis (fallbacks carry an empty ``localize``). A
    row of an unknown format version is never judged (it is read live, inside the supervision loop; the post-run events
    check fails the method for it)."""
    from .event_rows import counted_localizations, row_format
    for e in events:
        try:
            version = row_format(e)
        except ValueError:
            continue
        if version is not None:
            if counted_localizations([e]):
                return e
        elif e.get("kind") == OLD_GATE_EVENT_KIND and leading_region((e.get("data") or {}).get("decision")) is not None:
            return e
    return None


START_CHECK_KEYS = ("rule", "share", "nodes", "allowed_nodes", "radius_m", "predicted_m", "hops")   # nearest_nodes
# ground_share's (P24): the share radius, the warp floor, the radius applied, the point's distance and the point itself
# (the named node's hops a diagnostic, where the row names one and the level's node table is held)
GROUND_SHARE_KEYS = ("rule", "share", "share_radius_m", "warp_floor_m", "r_m", "predicted_m", "map_point", "hops")
RULE_KEYS = {NEAREST_NODES_RULE: START_CHECK_KEYS, GROUND_SHARE_RULE: GROUND_SHARE_KEYS}


def gate_verdict(event, true_start, nodes_world, ground=None, share=NEAREST_NODES_SHARE):
    """The init gate from the method's first localization (``first_localization``) against the settled true start
    ``(x, y)``: a row with a map point under ``ground_share`` (``ground``: the level's ``ground_judge``), any other under
    ``nearest_nodes`` on the level's node table ``nodes_world`` (``{"nodes": {id: {"x", "y"}}, "edges"}``; a node the
    table does not hold fails it) at ``share`` (``NEAREST_NODES_SHARE``, the old records'; a map point is judged at its
    judge's share, ``ground.share``, and an unjudged one names ``GROUND_SHARE_SHARE``). A map point that is not two fractions in [0, 1] fails: it is the method's own answer.
    What the evaluation side lacks never fails the method: no judge for a map point, or no node table for a node with
    no point (a level built with its map alone; the runner cannot tell before the run which form a harness will write,
    since no contract declares it), makes the gate ``unjudged`` (``pass`` null, its reason: ``is_unjudged``), which
    neither stops the method nor counts toward start_check_passed or localized_wrong. The named node, the true start
    node and the hops are kept where the node table is held."""
    from . import truth
    data = event.get("data") or {}
    node = data.get("node") if event.get("kind") == GATE_EVENT_KIND else leading_region(data.get("decision"))
    point = map_point(event)
    true_node = None if not nodes_world else truth.nearest_node(nodes_world, *true_start)[0]
    head = {"setting": "U", "event_kind": event.get("kind"), "event_seq": event.get("seq"),
            "gate_stop_id": event.get("stop_id"), "loc_index": data.get("loc_index"), "trigger": data.get("trigger"),
            "predicted_node": node, "true_start_node": true_node}
    hop = hops(nodes_world["edges"], node, true_node) if node is not None and nodes_world else None
    if point is not None:
        if ground is None:                   # the evaluation side's lack, never the method's failure
            return {**head, **dict.fromkeys(GROUND_SHARE_KEYS), "rule": GROUND_SHARE_RULE, "share": GROUND_SHARE_SHARE,
                    "map_point": point, "hops": hop, "pass": None, "status": GATE_UNJUDGED,
                    "reason": "a localization with a map point and no ground_share judge of the level"}
        try:
            check = ground.verdict(point, tuple(true_start))
        except ValueError as exc:            # a map point that is not two fractions in [0, 1]: no point on the map
            return {**head, **dict.fromkeys(GROUND_SHARE_KEYS), "rule": GROUND_SHARE_RULE, "share": ground.share,
                    "map_point": point, "hops": hop, "pass": False, "reason": str(exc)}
        return {**head, **{k: check[k] for k in GROUND_SHARE_KEYS if k != "hops"}, "hops": hop,
                "pass": check["pass"]}
    if not nodes_world:                      # the evaluation side's lack (no parse of the level): unjudged, not failed
        return {**head, **dict.fromkeys(START_CHECK_KEYS), "rule": NEAREST_NODES_RULE, "share": share, "pass": None,
                "status": GATE_UNJUDGED,
                "reason": "a localization with a node and no map point on a level whose node table the evaluation "
                          "side does not hold (built with its map alone)"}
    table = nodes_world["nodes"]
    named = table.get(node) if node is not None else None
    check = start_check_verdict(None if named is None else (named["x"], named["y"]), tuple(true_start),
                                [(p["x"], p["y"]) for p in table.values()], share)
    return {**head, **{k: check[k] for k in START_CHECK_KEYS if k != "hops"}, "hops": hop, "pass": check["pass"]}


def k_gate():
    """K has no live init gate: the start pose is given (it counts as passed in scoring and status)."""
    return {"setting": "K", "pass": True, "note": "start pose given on the map (K oracle channel)"}


NOT_APPLICABLE = "not_applicable"       # a gate's ``status`` when the start check does not apply (U, map-free)
MAP_FREE_REASON = "map-free: no localization on a map"
LOCALIZATION_FREE_REASON = "localization-free: names no place on the map"
# What a record's start check is (``start_check``): the live gate passed or failed, the start given (K, an oracle row),
# not applicable (U, a map-free harness), unjudged (the evaluation side lacked what to judge it on, P24), or not
# recorded (no gate in the record).
START_CHECKS = ("passed", "failed", "given", NOT_APPLICABLE, GATE_UNJUDGED, "not_recorded")


def not_applicable_gate(localization_free: bool = False, localizing: bool = False):
    """Setting U for a map-free harness, (``localization_free``) one that names no place on the map, or
    (``localizing``) a run whose localizations are optional and recorded only (fw-19, ``designs.Design.localizing_in``):
    no start check applies (module text). ``pass`` is null, never true: the start check was not passed, it does not
    exist for this method."""
    if localizing:
        return {"setting": "U", "status": NOT_APPLICABLE, "pass": None, "reason": LOCALIZING_REASON,
                "note": "the run may localize on the map whenever it likes (optional and recorded, fw-19): every "
                        "localization is judged at its own time on the record, none gates the trip"}
    if localization_free:
        return {"setting": "U", "status": NOT_APPLICABLE, "pass": None, "reason": LOCALIZATION_FREE_REASON,
                "note": "the harness's contract declares localization_free: it reads the map but names no place on "
                        "it, so it never localizes on it"}
    return {"setting": "U", "status": NOT_APPLICABLE, "pass": None, "reason": MAP_FREE_REASON,
            "note": "the harness's contract declares map_free: it reads no map and never localizes on one"}


def is_not_applicable(gate) -> bool:
    """The gate is setting U's not-applicable start check of a map-free harness."""
    return isinstance(gate, dict) and gate.get("status") == NOT_APPLICABLE


def is_unjudged(gate) -> bool:
    """The gate is a setting-U start check the evaluation side could not judge (``gate_verdict``: status unjudged)."""
    return isinstance(gate, dict) and gate.get("status") == GATE_UNJUDGED


def gate_failed(gate) -> bool:
    """A gate that stops the method and fails its success: any gate that is neither passed nor not applicable (a gate
    whose ``pass`` is missing or null counts as failed unless it says it is not applicable). None (no gate yet) is not
    a failed gate: the caller decides (``scoring.episode_status``, ``scoring.scoring_gate``)."""
    return gate is not None and gate.get("pass") is not True and not is_not_applicable(gate) and not is_unjudged(gate)


def start_check(gate) -> str:
    """One word for a record's or report's gate (``START_CHECKS``): ``given`` (K, an oracle row), ``passed``,
    ``failed``, ``not_applicable`` or ``not_recorded`` (None)."""
    if not isinstance(gate, dict):
        return "not_recorded"
    if is_not_applicable(gate):
        return NOT_APPLICABLE
    if is_unjudged(gate):
        return GATE_UNJUDGED
    if gate.get("given") or (gate.get("setting") != "U" and gate.get("pass") is True):
        return "given"
    return "passed" if gate.get("pass") is True else "failed"


def oracle_gate(setting, channels):
    """A labelled oracle row has no live init gate either: the start is given through its oracle channels (it counts
    as passed in scoring and status, as K's)."""
    return {"setting": setting, "pass": True, "oracle_channels": list(channels),
            "note": "the start is given through the oracle row's channels"}


# Clean round W1b: setting K's start is told in the level's drawing's frame, as an oracle row's pose (False: the row's
# pinned pose, the warp's, on every level; an owner question of W1b's report).
K_START_IN_DRAWING = True
# Clean round W1b: a localization's map point is judged in the level's drawing's frame (``truth.frame``), where the
# pose is told (False: through the warp, as before).
JUDGE_IN_DRAWING = True


def k_start_pose_map(row, start, drawing=None):
    """The row's K start pose on the map, after checking that it belongs to the start actually used: given the level's
    ``drawing``, the told pose (W1b: ``LevelDrawing.pose``, the one function every teller calls, of
    ``settings.K.start_pose_world``, rounded as the pinned pose is: on a plain drawing the warp's own numbers, the
    pinned pose), else the row's pinned pose (``settings.K.start_pose_map``, the warp's)."""
    k = (row.get("settings") or {}).get("K") or {}
    if "start_pose" not in (k.get("oracle_channels") or []):
        raise ValueError("episode row has no K start_pose channel")
    pose_map, pose_world = k.get("start_pose_map"), k.get("start_pose_world")
    if not pose_map or not all(isinstance(pose_map.get(f), (int, float)) for f in ("fx", "fy", "heading_map_deg")):
        raise ValueError(f"bad settings.K.start_pose_map: {pose_map!r}")
    if not pose_world:
        raise ValueError("episode row has no settings.K.start_pose_world")
    d = math.hypot(pose_world["x"] - start["x"], pose_world["y"] - start["y"])
    dyaw = abs((pose_world["yaw_deg"] - start["yaw_deg"] + 180.0) % 360.0 - 180.0)
    if d > K_POSE_MATCH_M or dyaw > K_POSE_MATCH_DEG:
        raise ValueError(f"settings.K.start_pose_world is not the start used ({d:.3f} m, {dyaw:.3f} deg apart)")
    if drawing is not None:
        p = drawing.pose(float(pose_world["x"]), float(pose_world["y"]), float(pose_world["yaw_deg"]))
        return {"fx": round(float(p["fx"]), 6), "fy": round(float(p["fy"]), 6),
                "heading_map_deg": round(float(p["heading_map_deg"]), 3) % 360.0}
    return {f: float(pose_map[f]) for f in ("fx", "fy", "heading_map_deg")}
