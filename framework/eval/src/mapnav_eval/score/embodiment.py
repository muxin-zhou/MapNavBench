"""Can THIS robot get there? The way-verdict table and the scoring of a "can't" ending. EVALUATION SIDE ONLY.

The way-verdict table (moved from hm_rd's route-choice scorer, fw-20): each kind of way a route needs (stairs, ramp,
lift, ...) is judged against a robot's declared limits (the card's ``limits`` values, ``mapnav_toolkit.robot_card``)
as ``ok``, ``no`` or ``unknown`` (the map or the limits do not settle it): stairs, lift and escalator from the limit of
that name; a ramp is assumed no steeper than ``RAMP_SLOPE_DEG`` (1:12, the common accessibility limit); a road
crossing may have a kerb of ``KERB_M`` on each side; a door needs ``doors`` "push_open"; open ground needs
``rough_ground``. A route is ``no`` when any need is, else ``unknown`` when any is, else ``ok``.

A trip that ends ``declared_unreachable`` (``END_DECLARED_UNREACHABLE``, the method's "this robot cannot get there")
is scored against the episode's truth (``unreachable_truth``), in this order:
1. the world rung's declared reachability (the truth dump's ``world_rung.reachable``, false only on a rung that
   declares ``goal_may_be_unreachable`` and cuts the goal off; written by the runner's plan,
   ``mapnav_runner.world_truth``). A rung above W0 whose dump carries no reachability (None: planned over a base world
   the evaluation side cannot see) is unknown: the base world or its events may have closed the way;
2. the episode row's ``route_needs`` (one list of way kinds per way to the goal) against the EXECUTED body's limits
   (the truth dump's ``body.limits``, values only): unreachable when every route is ``no``, reachable when one is
   ``ok``, else unknown;
3. otherwise reachable: today's episodes were drawn with a legal reference route and no route needs.
``cant_verdict`` gives ``correct_cant`` (declared, and truly unreachable), ``false_cant`` (declared, and reachable)
or ``unknown_cant`` (declared, truth unknown: both columns None); a run that did not declare scores neither: both
columns False when it could have (its trip_start offered ``DECLARE_TOOL`` among its ``step_actions``), else None (not recorded: nothing was
measured, so a harness without the action never shows a rate of 0). Success is unchanged: a "can't" is never a
success.
"""
from __future__ import annotations

from typing import Mapping, Optional, Sequence

RAMP_SLOPE_DEG = 4.76      # a 1:12 ramp, the common accessibility limit: a ramp on a map is assumed no steeper
KERB_M = 0.15              # a road crossing may have a kerb this high on each side, unless it is dropped
END_DECLARED_UNREACHABLE = "declared_unreachable"
DECLARE_TOOL = "declare_unreachable"     # the step action that ends a trip declared_unreachable (fw-20)
OK, NO, UNKNOWN = "ok", "no", "unknown"
REACHABLE, UNREACHABLE = "reachable", "unreachable"


def need_verdict(need: str, limits: Mapping) -> str:
    """``ok``, ``no`` or ``unknown`` for one kind of way, from a robot's declared limits (values only)."""
    if need in ("stairs", "lift", "escalator"):
        value = limits.get(need)
        return UNKNOWN if value is None else (OK if value else NO)
    if need == "ramp":
        slope = limits.get("max_slope_deg")
        return UNKNOWN if slope is None else (OK if slope >= RAMP_SLOPE_DEG else NO)
    if need == "crossing":
        up, down = limits.get("max_step_up_m"), limits.get("max_step_down_m")
        return OK if up is not None and down is not None and min(up, down) >= KERB_M else UNKNOWN
    if need == "door":
        return OK if limits.get("doors") == "push_open" else UNKNOWN
    if need == "open_area":
        return OK if limits.get("rough_ground") else UNKNOWN
    return UNKNOWN             # a way the map does not name


def route_verdict(needs: Sequence[str], limits: Mapping) -> str:
    verdicts = [need_verdict(n, limits) for n in needs]
    return NO if NO in verdicts else UNKNOWN if UNKNOWN in verdicts else OK


def unreachable_truth(doc: Mapping) -> dict:
    """{"truth": reachable | unreachable | unknown, "source": world_rung | route_needs | default} of an episode's truth
    dump (module docstring)."""
    rung = doc.get("world_rung") if isinstance(doc.get("world_rung"), Mapping) else {}
    if isinstance(rung.get("reachable"), bool):
        return {"truth": REACHABLE if rung["reachable"] else UNREACHABLE, "source": "world_rung"}
    if rung:
        return {"truth": UNKNOWN, "source": "world_rung"}
    episode = doc.get("episode") if isinstance(doc.get("episode"), Mapping) else {}
    routes = episode.get("route_needs")
    if isinstance(routes, list) and routes:
        limits = ((doc.get("body") or {}).get("limits") or {}) if isinstance(doc.get("body"), Mapping) else {}
        verdicts = {route_verdict(list(needs), limits) for needs in routes}
        truth = REACHABLE if OK in verdicts else UNREACHABLE if verdicts == {NO} else UNKNOWN
        return {"truth": truth, "source": "route_needs"}
    return {"truth": REACHABLE, "source": "default"}


def declared_unreachable(record: Mapping) -> bool:
    return (record.get("outcome") or {}).get("end_reason") == END_DECLARED_UNREACHABLE


def cant_verdict(record: Mapping, doc: Mapping) -> Optional[dict]:
    """The scored "can't" of a run (module docstring): None for a run that did not declare it, else
    {"verdict": correct_cant | false_cant | unknown_cant, "truth", "source"}."""
    if not declared_unreachable(record):
        return None
    truth = unreachable_truth(doc)
    verdict = {UNREACHABLE: "correct_cant", REACHABLE: "false_cant"}.get(truth["truth"], "unknown_cant")
    return {"verdict": verdict, **truth}


def could_declare(events: Optional[Sequence[Mapping]]) -> bool:
    """Whether a trip was offered the "can't" action: a ``trip_start`` row whose ``step_actions`` (the optional actions
    inside step, ``mapnav_agent.tools.OPTIONAL_STEP_ACTIONS``) include ``DECLARE_TOOL``, or, in a stream written
    before that field, whose tools do."""
    def offered(data: Mapping) -> bool:
        return (DECLARE_TOOL in (data.get("step_actions") or ())
                or any(isinstance(t, Mapping) and t.get("name") == DECLARE_TOOL for t in data.get("tools") or ()))
    return any(row.get("kind") == "trip_start" and offered(row.get("data") or {}) for row in events or ())


def cant_column(record: Mapping, doc: Mapping, which: str,
                events: Optional[Sequence[Mapping]] = None) -> Optional[bool]:
    """One column (``correct_cant`` or ``false_cant``) of a run: None when its truth is unknown; without a
    declaration, False when the trip could have declared (``could_declare`` of its event rows), else None."""
    v = cant_verdict(record, doc)
    if v is None:
        return False if could_declare(events) else None
    return None if v["verdict"] == "unknown_cant" else v["verdict"] == which
