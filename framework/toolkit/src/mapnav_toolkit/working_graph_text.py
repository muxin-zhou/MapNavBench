"""The working graph's answers (``working_graph``): deterministic text, every line ending in ``\\n``, every word in
``working_graph_words`` (a draft for the owner, page P31; sent to a model only once approved), pinned by
``tests/test_working_graph.py``; every echo of the model's input is ``given_text``'s.

- ``call_text``: the answer to one call: each statement's lines in the order given (what changed; what the agent's
  judgments and rules took out or let back in; a refused statement's reason), at most ``answer_lines`` lines and then
  "and N more lines" (and the places in the list of refused statements among those not shown); then where the agent
  last said it is, when no ``at`` of the call was accepted; then the question's answer.
- ``question_text``: the answer to ``here`` or ``way_to``, kept in the log with the question.
- ``away_text``: a position stated by a picture point more than ``node_radius_px`` from where the map put it says the
  distance in whole pixels, in every telling of it (the at's answer, ``LAST_AT``, ``here``, ``way_to``'s walks line).
- Facts are written ``name = value``, a value as JSON unless it is a text that reads as no other JSON value and needs
  no quotes (``working_map_text.name_text``'s rule); each with where it is from and, for the agent's, its age in stops.
- Directions are on the picture, not the compass: up is the picture's top edge; eight words, each 45 degrees wide,
  clockwise from up, a direction on a boundary taking the word clockwise of it. Lengths only under the parameters'
  switches: pixels (``coordinates``) and metres where the seed's scale bar gives them (``metres``).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Sequence

from . import working_graph_words as words
from .records import canonical_json
from .working_map import METRE_STEP, number_text, round_half_up, whole_px
from .working_map_text import name_text


def words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of every word constant (``working_graph_words.WORDS``), by name: what
    the log's header names."""
    data = {name: _jsonable(getattr(words, name)) for name in words.WORDS}
    return hashlib.sha256(canonical_json(data).encode("utf-8")).hexdigest()


def _jsonable(value: Any) -> Any:
    return list(value) if isinstance(value, tuple) else value


def _lines(lines: Sequence[str]) -> str:
    return "".join(line + "\n" for line in lines)


def given_text(value: Any) -> str:
    """The model's own input as an answer echoes it, the one renderer of every echo: its canonical JSON (sorted keys, no
    spaces, ASCII), cut after ``GIVEN_MOST`` characters with ``GIVEN_CUT``; ``NOT_PLAIN`` for a value JSON cannot hold
    (a number that is not finite, a value nested past the reader's depth). Never Python's ``repr``, never a type's
    name; no line break of the model's choosing, and never longer than the bound."""
    try:
        text = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True, allow_nan=False)
    except (ValueError, TypeError, RecursionError):
        return words.NOT_PLAIN
    return text if len(text) <= words.GIVEN_MOST else text[:words.GIVEN_MOST] + words.GIVEN_CUT


def type_text(value: Any) -> str:
    """What kind of value the model gave, in words (``TYPES``)."""
    return words.TYPES.get(type(value).__name__, words.TYPE_OTHER)


def _items(items: Sequence[str], most: int) -> str:
    shown = words.ITEMS_JOIN.join(items[:most])
    return shown + (words.ITEMS_MORE.format(count=len(items) - most) if len(items) > most else "")


# ----- values, facts, elements --------------------------------------------------------------------------------------

def value_text(value: Any) -> str:
    """A fact's value: true / false, a number as JSON, a text bare when it reads as no other JSON value and needs no
    quotes, else as a JSON string. A number past ``GIVEN_MOST`` characters is cut as an echo is (``given_text``)."""
    if isinstance(value, str):
        bare = name_text(value) == value
        if bare:
            try:
                json.loads(value)
            except ValueError:
                return value
        return json.dumps(value, ensure_ascii=False)
    text = canonical_json(value)
    return text if len(text) <= words.GIVEN_MOST else text[:words.GIVEN_MOST] + words.GIVEN_CUT


def fact_text(name: str, value: Any) -> str:
    return words.FACT.format(name=name, value=value_text(value))


def age_text(stop: int, now: int) -> str:
    age = now - stop
    if age <= 0:
        return words.AGE_NOW
    return words.AGE_ONE if age == 1 else words.AGE_STOPS.format(count=age)


def source_text(fact, region: str | None, now: int) -> str:
    """Where a fact is from: the map (the seed's), or the agent's ``known`` and its age; a region's names the region."""
    if fact.writer == "seed":
        own = words.KNOWN_MAP
    else:
        own = words.SOURCE_JOIN.join((words.KNOWN_AGENT.format(known=fact.known), age_text(fact.stop, now)))
    return own if region is None else words.SOURCE_JOIN.join((words.FROM_REGION.format(region=region), own))


def short_text(state, element: str) -> str:
    return words.ELEMENT_SHORT.format(kind=words.KINDS[state.kind_of(element)], id=element)


def element_text(state, element: str) -> str:
    kind = state.kind_of(element)
    if kind == "node":
        return words.ELEMENT_NODE.format(id=element)
    if kind == "way":
        way = state.ways[element]
        return words.ELEMENT_WAY.format(id=element, u=way.u, v=way.v)
    return words.ELEMENT_REGION.format(id=element, name=name_text(state.regions[element].name))


def out_text(out, now: int) -> str:
    if out.rule is not None:
        fact = fact_text(out.fact.name, out.fact.value)
        return words.OUT_RULE.format(fact=fact, source=source_text(out.fact, out.region, now))
    if out.region is not None:
        return words.OUT_JUDGED_REGION.format(region=out.region)
    return words.OUT_JUDGED


def outs_text(outs, now: int) -> str:
    return words.REASONS_JOIN.join(out_text(o, now) for o in outs)


def position_text(position) -> str:
    if position.node is not None:
        return words.POSITION_NODE.format(node=position.node)
    return words.POSITION_WAY.format(way=position.way, fraction=number_text(position.fraction))


def away_text(position, point, away) -> str:
    """The sentence a position stated by a point carries when the point is more than ``node_radius_px`` from where the
    map put it (``point`` the point the at gave; ``away``: ``State.point_away``'s (pixels, beyond), or None):
    ``POINT_AWAY_NODE`` or ``POINT_AWAY_WAY``, the distance in whole pixels; "" when the position was stated by a node or
    a way, or the point is within the radius (there)."""
    if away is None or not away[1]:
        return ""
    fill = {"x": number_text(point[0]), "y": number_text(point[1]), "px": whole_px(away[0])}
    if position.node is not None:
        return words.POINT_AWAY_NODE.format(node=position.node, **fill)
    return words.POINT_AWAY_WAY.format(way=position.way, **fill)


def _away(state, located) -> str:
    """``away_text`` of ``located`` as the graph stands now."""
    return away_text(located.position, located.point, state.point_away(located))


def _why(why: str | None) -> str:
    return words.WHY.format(why=why) if why else ""


def _point(x: float, y: float) -> dict:
    return {"x": whole_px(x), "y": whole_px(y)}


# ----- a call's statements ------------------------------------------------------------------------------------------

def op_text(op: Any) -> str:
    """A statement's word as ``NOT_DONE`` names it: a word of the map's as it is, ``OP_NONE`` for a statement that is no
    one-word mapping, any other the model's echo (``given_text``)."""
    from .working_graph import WRITER_OF
    if op is None:
        return words.OP_NONE
    return op if isinstance(op, str) and op in WRITER_OF else given_text(op)


def statement_lines(state, statement, now: int) -> list[str]:
    """The lines one statement is answered with (module docstring)."""
    most = state.parameters.answer_lines
    if statement.refusal is not None:
        return [words.NOT_DONE.format(op=op_text(statement.op), reason=statement.refusal.reason)]
    e = statement.effect
    op = e["op"]
    lines: list[str] = []
    if op == "at":
        position = e["position"]
        if position.node is not None:
            line = words.AT_NODE.format(node=position.node)
        else:
            way = state.ways[position.way]
            line = words.AT_WAY.format(way=way.id, fraction=number_text(position.fraction), u=way.u, v=way.v)
        if e["half"]:
            line += words.AT_HALF
        if e["point"] is not None:
            # beyond node_radius_px the distance, as it stood when the at was applied; within it, there
            line += away_text(position, e["point"], e["away"]) or words.AT_POINT.format(x=number_text(e["point"][0]),
                                                                                        y=number_text(e["point"][1]))
        lines.append(line)
    elif op == "moved":
        turn = (words.STEP_TURN_NONE if e["turn"] is None else
                words.STEP_TURN.format(turn=number_text(round_half_up(e["turn"], "1"))))
        walked = (words.STEP_WALK_NONE if e["walked"] is None else
                  words.STEP_WALK.format(walked=number_text(round_half_up(e["walked"], METRE_STEP))))
        lines.append(words.STEP_MOVED.format(turn=turn, walked=walked))
    elif op == "add":
        facts = ""
        if e["facts"]:
            facts = words.ADDED_FACTS.format(items=words.ITEMS_JOIN.join(fact_text(n, v) for n, v in e["facts"].items()),
                                             known=e["known"])
        if e["kind"] == "node":
            name = words.NAME.format(name=name_text(e["name"])) if e["name"] else ""
            lines.append(words.ADDED_NODE.format(id=e["id"], name=name, **_point(*e["point"]), facts=facts))
            if e["joins"]:
                verb = words.NOTE_NAME_VERB_ONE if len(e["joins"]) == 1 else words.NOTE_NAME_VERB
                lines.append(words.NOTE_NAME.format(nodes=_items(list(e["joins"]), most), verb=verb,
                                                    name=name_text(e["name"])))
        elif e["kind"] == "way":
            lines.append(words.ADDED_WAY.format(id=e["id"], u=e["u"], v=e["v"], facts=facts))
            for note in e["notes"]:
                if note[0] == "longer":
                    lines.append(words.NOTE_LONGER.format(id=e["id"]))
                elif note[0] == "unjoined":
                    lines.append(words.NOTE_UNJOINED.format(u=e["u"], v=e["v"]))
                else:
                    lines.append(words.NOTE_DETOUR.format(u=e["u"], v=e["v"], times=number_text(note[1]), id=e["id"]))
        else:
            count = len(e["members"])
            members = words.MEMBERS_ONE if count == 1 else words.MEMBERS.format(count=count)
            facts = words.REGION_FACTS.format(items=words.ITEMS_JOIN.join(fact_text(n, v) for n, v in e["facts"].items()),
                                              known=e["known"]) if e["facts"] else ""
            lines.append(words.ADDED_REGION.format(id=e["id"], name=name_text(e["name"]), members=members,
                                                   items=_items(list(e["members"]), most), facts=facts))
    elif op == "move":
        was = _point(*e["was"])
        lines.append(words.MOVED_NODE.format(node=e["node"], **_point(*e["point"]), was_x=was["x"], was_y=was["y"]))
    elif op == "set":
        fact, before = e["fact"], e["earlier"]
        seed = before is not None and before.writer == "seed"
        if fact.value is None:
            earlier = "" if before is None else (
                words.TOOK_EARLIER_MAP.format(value=value_text(before.value)) if seed else
                words.TOOK_EARLIER_YOURS.format(value=value_text(before.value), stop=before.stop))
            lines.append(words.TOOK_OFF.format(element=short_text(state, e["on"]), name=fact.name, earlier=earlier))
        else:
            earlier = "" if before is None else (
                words.EARLIER_MAP.format(value=value_text(before.value)) if seed else
                words.EARLIER_YOURS.format(value=value_text(before.value), stop=before.stop))
            why = words.CHANGED_WHY.format(why=fact.why) if fact.why else ""
            lines.append(words.CHANGED.format(element=short_text(state, e["on"]), fact=fact_text(fact.name, fact.value),
                                              known=fact.known, earlier=earlier, why=why))
        if e["own"]:
            own = (words.REGION_OWN_ONE if len(e["own"]) == 1 else words.REGION_OWN)
            lines.append(own.format(count=len(e["own"]), name=fact.name))
    elif op == "judge":
        judgment, element = e["judgment"], short_text(state, e["on"])
        template = {"no": words.JUDGED_NO, "yes": words.JUDGED_YES, "unknown": words.JUDGED_UNKNOWN}[judgment.verdict]
        lines.append(template.format(element=element, why=_why(judgment.why)))
        if e["earlier"] is not None:
            lines.append(words.JUDGED_EARLIER.format(verdict=e["earlier"].verdict, stop=e["earlier"].stop))
        if e["lifted"]:                               # computed when the judgment was applied
            lines.append(words.LIFTS.format(element=element, reasons=outs_text(e["lifted"], now)))
        if e["still"]:
            lines.append(words.STILL_OUT.format(element=element[0].upper() + element[1:],
                                                reasons=outs_text(e["still"], now)))
    elif op == "retire":
        element = short_text(state, e["on"])
        lines.append((words.BACK if e["back"] else words.RETIRED).format(element=element, why=_why(e["why"])))
        if e["with_ways"]:
            lines.append((words.BACK_WAYS if e["back"] else words.RETIRED_WAYS).format(
                items=_items(list(e["with_ways"]), most)))
        if e["was_position"] and not e["back"]:
            lines.append(words.RETIRED_POSITION)
    else:
        rule = e["rule"]
        fact = fact_text(rule.name, rule.value)
        lines.append(words.RULE_DROPPED.format(fact=fact) if e["drop"] else
                     words.RULE.format(fact=fact, why=_why(rule.why)))
    if statement.taken_out:
        items = [words.WAY_TAKEN_ITEM.format(element=element_text(state, k), reasons=outs_text(v, now))
                 for k, v in statement.taken_out.items()]
        lines.append(words.TAKES_OUT.format(items=_items(items, most)))
    elif op == "rule" and not e["drop"]:
        lines.append(words.TAKES_OUT_NOTHING)
    if statement.brought_back:
        lines.append(words.BRINGS_BACK.format(items=_items([element_text(state, k) for k in statement.brought_back],
                                                           most)))
    return lines


def call_text(state, statements, question_entry, question_refusal, now: int) -> str:
    """The answer to one call made at stop ``now`` (module docstring)."""
    most = state.parameters.answer_lines
    asks_here = question_entry is not None and "here" in question_entry.args   # here says the position itself
    rows: list[tuple[int, str]] = []
    for statement in statements:
        if asks_here and statement.accepted and statement.op == "at":     # said once, by here's answer
            continue
        rows += [(statement.index, line) for line in statement_lines(state, statement, now)]
    lines = [line for _, line in rows[:most]]
    if len(rows) > most:
        lines.append(words.LINES_MORE.format(count=len(rows) - most))
        shown = {index for index, _ in rows[:most]}
        hidden = [str(s.index) for s in statements if s.refusal is not None and s.index not in shown]
        if hidden:
            lines.append(words.NOT_DONE_HIDDEN.format(items=words.ITEMS_JOIN.join(hidden)))
    if not asks_here and not any(s.accepted and s.op == "at" for s in statements):
        if state.located is None:
            lines.append(words.NO_AT)
        else:
            lines.append(words.LAST_AT.format(position=position_text(state.located.position),
                                              stop=state.located.stop) + _away(state, state.located))
    text = _lines(lines)
    if question_entry is not None:
        text += question_entry.answer
    elif question_refusal is not None:
        text += _lines([words.NOT_DONE.format(op=op_text("ask"), reason=question_refusal.reason)])
    return text


def step_line_text(state, refused: Sequence = (), now: int = 0) -> str:
    """The line after a step (a harness's, P31): where the agent last said it is (``LAST_AT``) and the metres the step tool
    reported since (``HERE_WALKED``, ``HERE_NOT_WALKED`` or ``HERE_WALKED_UNKNOWN``), as ``STEP_LINE``; ``NO_AT`` before
    any position. No newline at its end. ``refused``: statements the harness made for the agent during the step that the
    core refused (a localize's ``at``), each answered first in its own line (``NOT_DONE``)."""
    first = _lines([line for statement in refused for line in statement_lines(state, statement, now)])
    located = state.located
    if located is None:
        return first + words.NO_AT
    said = words.LAST_AT.format(position=position_text(located.position), stop=located.stop) + _away(state, located)
    if not located.walked:
        walked = words.HERE_NOT_WALKED
    elif located.walked_m is None:
        walked = words.HERE_WALKED_UNKNOWN
    else:
        walked = words.HERE_WALKED.format(walked=number_text(located.walked_m))
    return first + words.STEP_LINE.format(said=said, walked=walked)


# ----- the questions ------------------------------------------------------------------------------------------------

def direction_text(degrees: float | None) -> str:
    """One of the eight picture directions (module docstring)."""
    if degrees is None:
        return words.NO_DIRECTION
    return words.DIRECTIONS[int(((degrees + 22.5) % 360.0) // 45.0)]


def _name(state, node: str) -> str:
    name = state.nodes[node].name
    return words.NAME.format(name=name_text(name)) if name else ""


def here_text(state, result) -> str:
    p, now = state.parameters, result.now
    located = result.located
    position = located.position
    if position.node is not None:
        lines = [words.HERE_NODE.format(node=position.node, name=_name(state, position.node), stop=located.stop)]
    else:
        way = state.ways[position.way]
        lines = [words.HERE_WAY.format(way=way.id, fraction=number_text(position.fraction), u=way.u, v=way.v,
                                       stop=located.stop)]
    lines[0] += _away(state, located)
    if not located.walked:
        lines.append(words.HERE_NOT_WALKED)
    elif located.walked_m is None:
        lines.append(words.HERE_WALKED_UNKNOWN)
    else:
        lines.append(words.HERE_WALKED.format(walked=number_text(located.walked_m)))
    if result.out and position.node is not None:
        lines.append(words.HERE_STATED_OUT.format(reasons=outs_text(result.out, now)))
    if not result.ways:
        lines.append(words.HERE_NO_WAYS)
    else:
        lines.append(words.HERE_WAYS)
        rows = []
        for w in result.ways:
            length = ""
            if p.coordinates:
                length += words.LENGTH_PX.format(px=whole_px(w.length_px))
            if p.metres and w.metres is not None:
                length += words.LENGTH_M.format(metres=number_text(round_half_up(w.metres, METRE_STEP)))
            seed = [fact_text(f.name, f.value) for f, region in w.facts if f.writer == "seed"]
            mine = [words.HERE_OWN_FACT.format(fact=fact_text(f.name, f.value), source=source_text(f, region, now))
                    for f, region in w.facts if f.writer != "seed"]
            facts = (words.HERE_MAP_FACTS.format(items=words.ITEMS_JOIN.join(seed)) if seed else "") + (
                words.HERE_FACTS.format(items=words.ITEMS_JOIN.join(mine)) if mine else "")
            out = words.HERE_OUT.format(reasons=outs_text(w.out, now)) if w.out else ""
            if w.node_out:
                out += words.HERE_NODE_OUT.format(node=w.node, reasons=outs_text(w.node_out, now))
            template = words.HERE_ALONG if w.along else words.HERE_WAY_OUT
            rows.append(template.format(way=w.way, node=w.node, name=_name(state, w.node),
                                        direction=direction_text(w.direction), length=length, facts=facts, out=out))
        lines += rows[:p.answer_lines]
        if len(rows) > p.answer_lines:
            lines.append(words.LINES_MORE.format(count=len(rows) - p.answer_lines))
    return _lines(lines)


def _steps(nodes: Sequence[str], ways: Sequence[str]) -> list[str]:
    steps = [nodes[0]]
    for way, node in zip(ways, nodes[1:]):
        steps += [way, node]
    return steps


def _share(share: float) -> str:
    return number_text(round_half_up(share * 100, "1"))


def way_to_text(state, result) -> str:
    now, most = result.now, state.parameters.answer_lines
    goal = name_text(result.goal)
    lines = []
    located = result.located
    if located is not None and located.walked:
        template = words.WAY_SINCE_UNKNOWN if located.walked_m is None else words.WAY_SINCE
        lines.append(template.format(position=position_text(located.position), stop=located.stop,
                                     walked=number_text(located.walked_m or 0)) + _away(state, located))
    unsure = list(result.unsure)
    if result.found and result.legs:
        lines.append(words.WAY_LEGS.format(goal=goal, way=result.start_way,
                                           reasons=outs_text(result.start_way_out, now)))
        for leg in result.legs:
            fill = {"share": _share(leg.share), "way": result.start_way, "end": leg.end}
            if leg.found and len(leg.nodes) == 1:
                lines.append(words.WAY_LEG_THERE.format(**fill))
            elif leg.found:
                lines.append(words.WAY_LEG.format(**fill, steps=words.STEPS_JOIN.join(_steps(leg.nodes, leg.ways)[1:])))
            elif leg.end_out:
                lines.append(words.WAY_LEG_END_OUT.format(**fill, reasons=outs_text(leg.end_out, now)))
            else:
                lines.append(words.WAY_LEG_NONE.format(**fill))
            unsure += [w for w in leg.unsure if w not in unsure]
    elif result.found:
        if result.start_way is None and len(result.nodes) == 1:
            lines.append(words.WAY_ALREADY.format(goal=goal))
        else:
            steps = _steps(result.nodes, result.ways)
            if result.start_way is not None:
                steps[0] = words.WAY_FROM_WAY.format(way=result.start_way, node=result.nodes[0])
            lines.append(words.WAY_FOUND.format(goal=goal, steps=words.STEPS_JOIN.join(steps)))
        if result.start_out:
            lines.append(words.WAY_START_OUT.format(reasons=outs_text(result.start_out, now)))
        if result.goal_out:
            lines.append(words.WAY_GOAL_OUT.format(goal=result.nodes[-1], reasons=outs_text(result.goal_out, now)))
    elif not result.connected:
        lines.append(words.WAY_NONE_MAP.format(goal=goal))
    else:
        items = [words.WAY_TAKEN_ITEM.format(element=short_text(state, k), reasons=outs_text(v, now))
                 for k, v in result.taken]
        lines += [words.WAY_NONE.format(goal=goal), words.WAY_NONE_TAKEN.format(items=_items(items, most))]
    if unsure:
        lines.append(words.WAY_UNSURE.format(items=_items(unsure, most)))
    return _lines(lines)


def question_text(state, result) -> str:
    """The answer to a question (``here`` or ``way_to``), as the log keeps it."""
    from .working_graph import Here
    return here_text(state, result) if isinstance(result, Here) else way_to_text(state, result)
