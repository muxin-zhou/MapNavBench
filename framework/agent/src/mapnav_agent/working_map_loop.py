"""The working map in the loop, the pure part (W2b-1): what a harness that offers the working map's step actions
(``tools.WORKING_MAP_ACTIONS``) writes into the toolkit's working map (``mapnav_toolkit.working_map``) and checks
against it, as functions of what the model sent and what the step tool answered. mip_nav's option ``working_map`` calls
all but ``place_reply``, which nothing calls yet (W2b-2b); its words a model would read are behind
``tools.WORKING_MAP_LOOP_WORDS_APPROVED``.

- ``moves_of``: the harness's ``moved`` entries of one step, a pure function of the step's result as sent (the dict
  MIP's step tool dumps: ``{"ran", "asked", "results": [...], "walked_total_m", "episode_over"}``), never of anything
  else the harness knows (no odometry, no unrounded metres). The harness writes ``moved`` only: a walk's result names no
  way (it is straight ahead), so ``tried`` is never written.
- ``step_mark_problems``: the step-wide check of the marks before anything runs: the step's own localizes replayed on
  a copy of the map (the stated position changes only by ``at``, so this is exact), each mark checked by the core's
  own rules, each problem in the words the model reads, keyed by the core's refusal code.
- ``mark_operation``, ``localize_operation``: an action as the core's operation.
- ``place_reply``: the observe target ``place``'s answer or refusal.
"""
from __future__ import annotations

from dataclasses import dataclass
import json
from typing import Any, Mapping, Sequence

from mapnav_toolkit.working_map import Base, WorkingMap
from mapnav_toolkit.working_map_text import place_answer

from .tools import (LOCALIZE, MARK_PLACE, MARK_WAY, OPTIONAL_STEP_ACTIONS, PLACE_REFUSAL, PLACE_UNKNOWN, REMARK,
                    REMARK_SHAPE, WORKING_MAP_ACTIONS, WORKING_MAP_AT, WORKING_MAP_ON_WAY, WORKING_MAP_REFUSALS,
                    WORKING_MAP_SEEN,
                    is_number, localize_problem, step_action, working_map_action_problem)

# The reference and stop the step-wide check gives the operations it tries on its copy (never logged).
_CHECK_REF = "event:0"


# ----- moved: a pure function of the step's result as sent ----------------------------------------------------------

def moves_of(step_result: Mapping[str, Any],
             pending: float | int | None = 0) -> tuple[tuple[tuple[int, dict], ...], float | int | None]:
    """The ``moved`` entries of one step, each as (the index of the walk row it comes from, its args), in row order,
    and the turn still waiting for a walk after the step.

    ``step_result`` is the step's result as sent; ``pending`` is the turn waiting from the steps before (0: none; None:
    a turn whose degrees were not reported). Its ``results`` rows are read in order:
    - a row with ``refused`` ran nothing: it writes nothing and adds no turn;
    - a turn row adds its ``turned_deg`` to the waiting turn; a null ``turned_deg``, or none, makes it unknown (None);
    - a walk row gives one ``moved`` {turn_deg: the waiting turn, walked_m: its ``walked_m``, None when the row has
      none (a walk the trip's end cut short)}, and nothing is waiting after it;
    - a localize row drops the waiting turn (the core resets the moves at an ``at``, and a turn before it is no part of
      a walk after it); every move is kept, the ones before the localize too;
    - any other row (declare_arrival, the marks, an attached tool's) changes nothing.
    The numbers are the shown ones, unchanged (a sum of shown degrees for a turn of several rows). Turns after the
    step's last walk wait for the next walk (the returned ``pending``). ValueError for what is not a step's result.

    **What the caller does with the indexes:** it writes a step's entries in the order its rows ran: a ``moved`` whose
    walk row comes before a localize row goes into the log before that localize's ``at``, and one after it after it;
    otherwise a walk made before the localize would count as walked since it."""
    if not (isinstance(step_result, Mapping) and isinstance(step_result.get("results"), list)):
        raise ValueError(f"a step's result is an object with a list of results, not {step_result!r}")
    if not (pending is None or is_number(pending)):
        raise ValueError(f"the waiting turn is a number of degrees or None, not {pending!r}")
    moves: list[tuple[int, dict]] = []
    for index, row in enumerate(step_result["results"]):
        if not isinstance(row, Mapping):
            raise ValueError(f"results[{index}] is an object, not {row!r}")
        if "refused" in row:
            continue
        if LOCALIZE in row:
            pending = 0
        elif "turn" in row:
            turned = row.get("turned_deg")
            if not (turned is None or is_number(turned)):
                raise ValueError(f"results[{index}]: turned_deg is a number of degrees or null, not {turned!r}")
            pending = None if pending is None or turned is None else pending + turned
        elif "walk" in row:
            walked = row.get("walked_m")
            if not (walked is None or (is_number(walked) and walked >= 0)):
                raise ValueError(f"results[{index}]: walked_m is a number of metres or absent, not {walked!r}")
            moves.append((index, {"turn_deg": pending, "walked_m": walked}))
            pending = 0
    return tuple(moves), pending


# ----- the marks: as the core's operations, and checked for the whole step -------------------------------------------

def localize_operation(value: Sequence[float], picture: Sequence[int]) -> tuple[str, dict]:
    """A localize's point (pixels of the map picture as sent, ``picture``: (W, H)) as the core's ``at``."""
    return "at", {"point": list(value), "picture": list(picture)}


def mark_operation(base: Base, kind: str, value: Sequence[str]) -> tuple[str, dict]:
    """A working-map action whose shape passed (``tools.working_map_action_problem``) as the core's operation:
    mark_way as ``way`` {edge, state}; mark_place as ``place_seen`` {node, seen} ("seen" is ``confirmed``); remark as
    ``remark`` {node, text} when the id is a node of ``base``, else {edge, text} when it is an edge, else {node, text}
    (which the core refuses, UNKNOWN_NODE)."""
    target, second = value[0], value[1]
    if kind == MARK_WAY:
        return "way", {"edge": target, "state": second}
    if kind == MARK_PLACE:
        return "place_seen", {"node": target, "seen": WORKING_MAP_SEEN[second]}
    if kind == REMARK:
        key = "edge" if target not in base.topology.nodes and target in base.topology.edges else "node"
        return "remark", {key: target, "text": second}
    raise ValueError(f"{kind!r} is not a working-map action ({', '.join(WORKING_MAP_ACTIONS)})")


@dataclass(frozen=True)
class MarkProblem:
    """One mark of a step the step-wide check refuses: its index in the step, the core's refusal code (``ARGS`` for a
    shape, as the core names a bad shape) and the words the model reads."""
    index: int
    code: str
    text: str

    @property
    def line(self) -> str:
        """The problem as a step's problems write it (``tools.step_problems``: "actions[i]: ...")."""
        return f"actions[{self.index}]: {self.text}"


def _position_words(working_map: WorkingMap) -> str:
    where = working_map.state.located.position
    return (WORKING_MAP_AT.format(node=where.node) if where.node is not None
            else WORKING_MAP_ON_WAY.format(edge=where.edge))


def step_mark_problems(working_map: WorkingMap, actions: Any) -> tuple[MarkProblem, ...]:
    """Every mark of a step that may not enter ``working_map``, before any of it runs (none: every mark may). The
    step's actions are read in order on a copy (the map is immutable; nothing is logged): a localize is applied as its
    ``at`` (``localize_operation``, on the base's picture, which is the map picture as sent), so a mark after it in
    the same step is checked against it; a localize whose shape the step's own check refuses, or whose ``at`` the core
    refuses, is left out of the replay, since it moves no stated position when the step runs either (the step's own
    check refuses the whole step for the first; the second cannot happen while the base's picture is the one the step's
    check holds the point to, which the harness must ensure); each mark's shape is checked first (``tools.working_map_action_problem``,
    code ``ARGS``), then the mark is applied by the core's own rules (``mark_operation``) and a refusal is given in the
    words of ``tools.WORKING_MAP_REFUSALS`` by its code (a value the core refuses as BAD_VALUE or REMARK_LENGTH, which
    the shape check already rules out, in the shape's words). An accepted mark is kept on the copy. A step that is not
    a list of actions has no marks to check. The consistency rule it holds is not verification: an agent satisfies it
    by saying where it is first."""
    if not isinstance(actions, (list, tuple)):
        return ()
    copy, base, found = working_map, working_map.base, []
    for index, action in enumerate(actions):
        kind, value = step_action(action)
        if kind == LOCALIZE:
            if localize_problem(value, base.picture) is not None:      # the step's own check refuses it
                continue
            op, args = localize_operation(value, base.picture)
            copy = copy.apply("agent", op, args, stop=copy.state.last_stop, ref=_CHECK_REF).map
            continue
        if kind not in WORKING_MAP_ACTIONS:
            continue
        shape = working_map_action_problem(kind, value)
        if shape is not None:
            found.append(MarkProblem(index, "ARGS", shape))
            continue
        op, args = mark_operation(base, kind, value)
        outcome = copy.apply("agent", op, args, stop=copy.state.last_stop, ref=_CHECK_REF)
        if outcome.accepted:
            copy = outcome.map
            continue
        code = outcome.refusal.code
        table = WORKING_MAP_REFUSALS[kind]
        if code in table:
            text = table[code].format(id=json.dumps(value[0], ensure_ascii=False),
                                      position=_position_words(copy) if copy.state.located is not None else "")
        elif code in ("ARGS", "BAD_VALUE", "REMARK_LENGTH"):
            text = (REMARK_SHAPE.format(most=copy.rules.remark_max_chars) if kind == REMARK
                    else OPTIONAL_STEP_ACTIONS[kind][1])     # a remark's limit as the map's own rules set it
        else:                                   # a stop or a reference refused: the check's own bug, never the model's
            raise ValueError(f"the step-wide check's {op} was refused: {code}: {outcome.refusal.reason}")
        found.append(MarkProblem(index, code, text))
    return tuple(found)


# ----- the observe target "place" -----------------------------------------------------------------------------------

def place_reply(base: Base, value: Any) -> tuple[str, bool]:
    """The observe target ``place``'s reply to ``value`` and whether it is a refusal: ``value`` must be {"id": "<node
    id>"} (one key, a text that is more than spaces), else ``tools.PLACE_REFUSAL``; a node ``base`` lacks is
    ``tools.PLACE_UNKNOWN``; else ``working_map_text.place_answer`` of that node."""
    if not (isinstance(value, Mapping) and set(value) == {"id"} and isinstance(value["id"], str)
            and value["id"].strip()):
        return PLACE_REFUSAL, True
    node = value["id"]
    if node not in base.topology.nodes:
        return PLACE_UNKNOWN.format(id=json.dumps(node, ensure_ascii=False)), True
    return place_answer(base, node), False


__all__ = ["MarkProblem", "localize_operation", "mark_operation", "moves_of", "place_reply", "step_mark_problems"]
