"""The working map's text views (``working_map``): deterministic text, every line ending in ``\\n``, rendered and
pinned to the byte (``tests/test_working_map_text.py``); the wording is a draft for the owner, all of it in
``working_map_words``. Only ``compact_base`` is offered to a model, by mip_nav's ``map_text`` values ``list`` and
``list_xy``, approved for test rows (docs/DECISIONS.md fw-35) and refused while the agent core's switch
``WORKING_MAP_WORDS_APPROVED`` is off (rule 4.18); ``map_now`` (sent by mip_nav's option ``working_map``) and
``place_answer`` (not served yet) are behind a switch of their own; the other views are sent to no one yet.

- ``compact_base``, the map as a list: its first line (``working_map_words.LEGEND``), a sentence for each switch
  that is on (coordinates, then metres), the sentence on quoted names only when the list holds a quoted name (in a
  row or in the places block), then one row per node with its ways, then the named places. Rows run breadth-first
  from the lowest-id ``entrance`` node, else the reading's first node, then each further component from its lowest-id
  node not yet listed; neighbours by id. A row: ``id | name | kind[ | x,y] | ways: edge:neighbour/kind[/uncertain]
  [/metres]``, or ``ways: none``. The name is the node's label, then each of its other names (`` / `` between them). ``uncertain`` is
  the reader's ``status`` (how sure it was that the map draws the link); the working map's state of a way is not
  in the base. **Coordinates and metres are two switches** (``coordinates``, ``metres``), each off by default: the
  toolkit's rule says the navigation view holds no page coordinates or drawn lengths (``maps``), one study found a
  coordinate map scored below no map, and mip_nav today sends both; the owner and the format probe decide, and all
  four combinations are pinned. Coordinates are the node's position on the picture in whole pixels (half away from
  zero); metres are the scale bar's metres to ``working_map.METRE_STEP``, and an edge whose length is not in metres
  shows none.
- The places block (``Named places: name | its nodes | what the map says about it``) lists every place entry in the
  reading's order, ``name | id, id | description``: the entry's description on one line (each run of whitespace one
  space, the edges stripped), written as a name is (bare unless it holds ``|`` or a control character, then a JSON
  string, which brings the sentence on quoted names); an entry with no description, or an empty one, is ``name | id,
  id``. A name given to several places is one line per place, each with the same name and no mark.
- ``map_now``, "Your map now" (P30 section 2): the whole snapshot of a state, bounded, sent with every step result
  that ran while its own switch is on (the agent core's ``WORKING_MAP_LOOP_WORDS_APPROVED``); ``place_answer``, what
  the observe target ``place`` answers for a node (P30 section 3), behind the same flag. Their words are
  ``working_map_words.LOOP_WORDS`` (``loop_words_sha256``).
- ``state_block``: the position, the candidates, what changed since a given entry (each change with its writer and
  stop index), the frontier: the engineering view, for the records; no model reads it.
- ``node_detail``, ``edge_detail``, ``place_detail``, ``notes_view``: the stored prose and landmarks the rows drop,
  on demand; the map notes without the scale bar, the north arrow and the metric annotations (as
  ``MapTopology.policy_dict`` leaves them out).
- ``route_view``: a route over the state as ``TopoTools.route_line`` writes it without its cost (the navigation view
  holds no drawn lengths, ``maps``), or the no-route answer.

**Names and separators.** An id is printed bare (the base refuses an id outside ``A-Z a-z 0-9 _ . -``). In the
compact base a name is printed bare unless it holds ``|`` or a control character, starts or ends with a space,
starts with a double quote, or is empty (``list_name_text``): its field is closed by `` | ``, so a comma, a slash or a
colon needs no quoting. A row's other names leave out one that equals the label or one of its `` / ``-separated parts,
and no name twice (``list_node_name``). In every
other view a name or a
landmark is printed bare unless it holds a separator of the views (``|``, ``/``, ``,``, ``:``, ``;`` between
landmarks, ``[`` of the ``[k of n]`` marker), a double quote, a backslash or a control character, starts or ends with a space, or is empty: then it is printed as a JSON string
(double quotes, JSON escapes, non-ASCII kept as it is). Prose (descriptions, notes) is printed as it is unless it holds
a control character, then as a JSON string. A remark is always a JSON string.

**What a navigator shown only the compact base no longer sees:** the node and edge descriptions, the landmarks and
the landmark sides, the map notes (style, legend items, frame semantics, floors, distortion
warnings), and (with the switches off) every position and length: each of these is one ``*_detail`` or
``notes_view`` away (positions with ``coordinates``, lengths with ``metres``). Dropped by every view: the scale bar,
the north arrow and the metric annotations (as ``MapTopology.policy_dict`` drops them) and the cyclic orders the
reader recorded. The reader's length source is shown only by ``edge_detail`` with ``metres``.

What is kept of ``TopoTools.listing_text``: nothing of its layout (it lists nodes, then edges, then places; these rows
are incident rows, a node with its links); it stays as it was for its callers. Reused: ``TopoTools``' adjacency,
``pixel``, ``places`` and ``place_entries``, and ``route_line`` for the route view.
"""
from __future__ import annotations

from collections import deque
import hashlib
import json
import re
from typing import Sequence

from . import working_map_words as words
from .records import canonical_json
from .working_map import (METRE_STEP, Base, Candidate, Rules, State, WorkingMap, locate, number_text,
                          round_half_up, state_routes, whole_px)

_NEEDS_QUOTES = re.compile(r'[|/,:;\["\\\x00-\x1f\x7f]')
_CONTROL = re.compile(r"[\x00-\x1f\x7f]")
_LIST_NEEDS_QUOTES = re.compile(r"[|\x00-\x1f\x7f]")


def name_text(name: str) -> str:
    """A name as the views print it (module docstring, "Names and separators")."""
    if name == "" or name != name.strip() or _NEEDS_QUOTES.search(name):
        return json.dumps(name, ensure_ascii=False)
    return name


def list_name_text(name: str) -> str:
    """A name as the compact base prints it (module docstring, "Names and separators"): bare unless it holds ``|`` or
    a control character, starts or ends with a space, starts with a double quote (it would read as a JSON string), or
    is empty; then a JSON string."""
    if name == "" or name != name.strip() or name.startswith('"') or _LIST_NEEDS_QUOTES.search(name):
        return json.dumps(name, ensure_ascii=False)
    return name


def prose_text(text: str) -> str:
    """Prose as the views print it: as it is, or a JSON string when it holds a control character (a line break)."""
    return json.dumps(text, ensure_ascii=False) if _CONTROL.search(text) else text


def _lines(lines: Sequence[str]) -> str:
    return "".join(line + "\n" for line in lines)


# ----- the compact base ---------------------------------------------------------------------------------------------

def row_order(base: Base) -> tuple[str, ...]:
    """The rows' order (module docstring): breadth-first, neighbours by id, component after component."""
    nodes = base.topology.nodes
    entrances = sorted(n for n, node in nodes.items() if node.kind == "entrance")
    first = entrances[0] if entrances else next(iter(nodes))
    order: list[str] = []
    seen: set[str] = set()
    pending = [first, *sorted(nodes)]
    for root in pending:
        if root in seen:
            continue
        seen.add(root)
        queue = deque([root])
        while queue:
            node = queue.popleft()
            order.append(node)
            for other in sorted(base.tools.neighbours(node)):
                if other not in seen:
                    seen.add(other)
                    queue.append(other)
    return tuple(order)


def node_name(base: Base, node: str) -> str:
    """The name the detail views show: the label, then each other name the reading gives (each printed by
    ``name_text``). The list's rows use ``list_node_name``."""
    label = base.topology.nodes[node].label
    others = [n for n in dict.fromkeys(base.topology.nodes[node].names) if n != label]
    return " / ".join(name_text(n) for n in (label, *others))


def list_node_name(base: Base, node: str) -> str:
    """The name a list row shows: the label, then each other name the reading gives, each printed by
    ``list_name_text``, leaving out an other name that equals the label or one of the label's `` / ``-separated parts
    (compared after stripping), and never writing one name twice in a row."""
    label = base.topology.nodes[node].label
    parts = {label.strip(), *(part.strip() for part in label.split(" / "))}
    shown, seen = [label], {label.strip()}
    for other in base.topology.nodes[node].names:
        key = other.strip()
        if key in parts or key in seen:
            continue
        seen.add(key)
        shown.append(other)
    return " / ".join(list_name_text(n) for n in shown)


def _coords(base: Base, node: str) -> str:
    x, y = base.pixel(node)
    return f"{whole_px(x)},{whole_px(y)}"


def _metres_text(base: Base, edge: str) -> str | None:
    metres = base.metres(edge)
    return None if metres is None else number_text(round_half_up(metres, METRE_STEP))


def links(base: Base, node: str, *, metres: bool = False) -> list[str]:
    """A node's links, by neighbour id then edge id: ``edge:neighbour/kind[/uncertain][/metres m]``."""
    out = []
    for eid, edge in base.topology.edges.items():
        if node not in (edge.u, edge.v):
            continue
        other = edge.v if edge.u == node else edge.u
        parts = [f"{eid}:{other}", edge.kind]
        if not edge.supported:
            parts.append(words.UNCERTAIN)
        if metres and (length := _metres_text(base, eid)) is not None:
            parts.append(f"{length}m")
        out.append((other, eid, "/".join(parts)))
    return [text for _, _, text in sorted(out)]


def compact_base(base: Base, *, coordinates: bool = False, metres: bool = False) -> str:
    """The compact base, the map as a list (module docstring)."""
    rows = []
    for node in row_order(base):
        fields = [node, list_node_name(base, node), base.topology.nodes[node].kind]
        if coordinates:
            fields.append(_coords(base, node))
        fields.append(words.LINKS_HEAD + (", ".join(links(base, node, metres=metres)) or words.NO_LINKS))
        rows.append(" | ".join(fields))
    places = places_lines(base)
    quoted = any(list_name_text(name) != name for name in _list_names(base))
    head = [words.LEGEND.format(coords=words.LEGEND_COORDS if coordinates else "")]
    head += [words.COORDS_SENTENCE] if coordinates else []
    head += [words.METRES_SENTENCE] if metres else []
    head += [words.QUOTED_SENTENCE] if quoted else []
    return _lines([*head, *rows, words.PLACES_HEAD, *places])


def _list_names(base: Base) -> list[str]:
    """Every name the compact base prints, and every place description (folded): each node's label and other names,
    each place entry's name and description."""
    out = []
    for node in base.topology.nodes.values():
        out += [node.label, *node.names]
    out += [place.name for place in base.tools.place_entries]
    return out + [text for place in base.tools.place_entries if (text := folded(place.description))]


def folded(text: str | None) -> str:
    """A place's description on one line: each run of whitespace (line breaks included) one space, the edges stripped."""
    return " ".join((text or "").split())


def places_lines(base: Base) -> list[str]:
    """Every place entry in the reading's order, ``name | id, id | description``: the entry's description folded onto
    one line (``folded``) and written as a name is (``list_name_text``); an entry with no description, or an empty
    one, is ``name | id, id``. A name given to several places is one line per place, each with the same name."""
    out = []
    for place in base.tools.place_entries:
        line = f"{list_name_text(place.name)} | {', '.join(place.nodes)}"
        text = folded(place.description)
        out.append(f"{line} | {list_name_text(text)}" if text else line)
    return out


def list_words() -> dict[str, str]:
    """The word constants the compact base renders (``working_map_words.LIST_WORDS``), by name."""
    return {name: getattr(words, name) for name in words.LIST_WORDS}


def list_words_sha256() -> str:
    """The sha256 of the canonical JSON (``records.canonical_json``, UTF-8) of ``list_words``: what a run that sends
    the list records of its words (mip_nav's result.json ``map_view.words_sha256``)."""
    return hashlib.sha256(canonical_json(list_words()).encode("utf-8")).hexdigest()


# ----- the state block ----------------------------------------------------------------------------------------------

def _edge_point(base: Base, edge: str, fraction: float) -> dict:
    e = base.topology.edges[edge]
    return {"edge": edge, "fraction": number_text(fraction), "u": e.u, "v": e.v}


def position_line(base: Base, state: State) -> str:
    located = state.located
    if located is None:
        return words.POSITION_NONE
    where = located.position
    if where.node is not None:
        return words.POSITION_NODE.format(node=where.node, seq=located.seq, stop=located.stop)
    return words.POSITION_EDGE.format(**_edge_point(base, where.edge, where.fraction), seq=located.seq,
                                      stop=located.stop)


def _candidate_text(base: Base, candidate: Candidate) -> str:
    where, distance = candidate.position, number_text(candidate.distance_m)
    if where.node is not None:
        return words.CANDIDATE_NODE.format(node=where.node, distance=distance)
    return words.CANDIDATE_EDGE.format(**_edge_point(base, where.edge, where.fraction), distance=distance)


def candidates_line(base: Base, state: State) -> str:
    found = state.candidates
    if not found.items:                       # an unknown distance (walked_m None) has none: its reason says so
        return words.CANDIDATES_NONE.format(reason=found.reason)
    items = "; ".join(_candidate_text(base, c) for c in found.items)
    more = words.CANDIDATES_MORE.format(count=found.more) if found.more else ""
    note = words.CANDIDATES_NOTE.format(reason=found.reason) if found.reason else ""
    return words.CANDIDATES.format(moves=found.moves, seq=found.since_seq, walked=number_text(found.walked_m),
                                   items=items, more=more) + note


def change_summary(base: Base, op: str, args: dict, rules: Rules | None = None) -> str:
    """One entry's change in words (``working_map_words.CHANGE_*``), an ``at`` located under ``rules``."""
    if op == "at":
        if "node" in args:
            return words.CHANGE_AT_NODE.format(node=args["node"])
        where = locate(base, *args["point"], rules)
        if where.node is not None:
            return words.CHANGE_AT_NODE.format(node=where.node)
        return words.CHANGE_AT_EDGE.format(edge=where.edge, fraction=number_text(where.fraction))
    if op == "way":
        return words.CHANGE_WAY.format(edge=args["edge"], state=args["state"])
    if op == "place_seen":
        return words.CHANGE_PLACE.format(node=args["node"], seen=args["seen"])
    if op == "remark":
        target = args.get("node", args.get("edge"))
        return words.CHANGE_REMARK.format(target=target, text=json.dumps(args["text"], ensure_ascii=False))
    if op == "tried":
        if args["outcome"] == "through":
            return words.CHANGE_TRIED_THROUGH.format(edge=args["edge"])
        return words.CHANGE_TRIED_STOPPED.format(edge=args["edge"],
                                                 walked=number_text(round_half_up(args["walked_m"], METRE_STEP)))
    turn, walked = args["turn_deg"], args["walked_m"]
    return words.CHANGE_MOVED.format(
        turn=words.NOT_REPORTED if turn is None else number_text(round_half_up(turn, "1")),
        walked=words.NOT_REPORTED if walked is None else number_text(round_half_up(walked, METRE_STEP)))


def state_block(working_map: WorkingMap, *, since: int = 0) -> str:
    """The state block: position, candidates, the changes after entry ``since`` (0: every entry), the frontier."""
    base, state = working_map.base, working_map.state
    changes = [e for e in working_map.entries if e.seq > since]
    lines = [position_line(base, state), candidates_line(base, state)]
    if changes:
        lines.append(words.CHANGES.format(since=since))
        lines += [words.CHANGE.format(seq=e.seq, stop=e.stop, writer=e.writer,
                                      summary=change_summary(base, e.op, e.args, state.rules)) for e in changes]
    else:
        lines.append(words.CHANGES_NONE.format(since=since))
    lines.append(words.FRONTIER.format(items=", ".join(state.frontier) or words.NONE))
    return _lines(lines)


# ----- "Your map now": the snapshot sent with a step's result -------------------------------------------------------

# Each bounded line's most items (docs/DECISIONS.md, "Pending review": defaults for the owner).
NOW_MARKS_MAX, NOW_NOTES_MAX, NOW_VISITED_MAX, NOW_NEXT_MAX = 12, 6, 12, 12


def _bounded(items: Sequence[str], most: int, separator: str) -> str:
    """``items`` joined by ``separator``, the first ``most`` of them, then ``NOW_MORE`` counting the rest."""
    shown = separator.join(items[:most])
    return shown + (words.NOW_MORE.format(count=len(items) - most) if len(items) > most else "")


def _now_position(base: Base, state: State) -> str:
    located = state.located
    if located is None:
        return words.NOW_NOWHERE
    where = located.position
    if where.node is not None:
        return words.NOW_AT.format(node=where.node, name=list_node_name(base, where.node))
    edge = base.topology.edges[where.edge]
    return words.NOW_ON_WAY.format(edge=where.edge, u=edge.u, v=edge.v)


def _now_candidates(base: Base, state: State) -> str | None:
    """The candidates line, only when something was walked since the stated position and every walk since reported its
    metres, on a reading whose lengths are all in metres (the core gives no candidates otherwise, and the line is left
    out). Nodes first, then the ways (each way once), each group in the core's order; the core's bound, and
    ``NOW_MORE`` for its ``more``. When the core finds none at that distance, ``NOW_NO_CANDIDATE`` says so."""
    found = state.candidates
    if state.located is None or found.walked_m is None or not found.walked_m > 0 or base.edges_without_metres:
        return None
    if not found.items:
        return words.NOW_NO_CANDIDATE.format(walked=number_text(found.walked_m))
    nodes = [c.position.node for c in found.items if c.position.node is not None]
    ways = list(dict.fromkeys(c.position.edge for c in found.items if c.position.node is None))
    items = nodes + [words.NOW_CANDIDATE_WAY.format(edge=e) for e in ways]
    if found.more:
        text = ", ".join(items) + words.NOW_MORE.format(count=found.more)
    else:
        text = items[0] if len(items) == 1 else ", ".join(items[:-1]) + words.NOW_OR + items[-1]
    if nodes:
        text = words.NOW_CANDIDATES_AT.format(items=text)
    return words.NOW_CANDIDATES.format(walked=number_text(found.walked_m), items=text)


def map_now(state: State, base: Base, *, marks: int = NOW_MARKS_MAX, notes: int = NOW_NOTES_MAX,
            visited: int = NOW_VISITED_MAX, next_to: int = NOW_NEXT_MAX) -> str:
    """"Your map now" (P30 section 2): the whole snapshot of ``state`` on ``base``, each line only when it has something
    to say, in this order:
    - the head;
    - where the agent last said it is (a node with its name as its list row writes it, or a way with its two ends), or
      that it has not said yet;
    - the candidates since then, or that the map shows nothing at the distance walked (``_now_candidates``);
    - its marks, the latest of each way and each node, newest first (a way's state; a node's ``seen`` for the core's
      ``confirmed``, or ``missing``), at most ``marks``;
    - its notes, the latest per node or way, newest first, each ``<id>: <text>`` (``_note_text``), at most ``notes``;
    - the nodes it said it was at, in the order it said them (``State.said``: a run of one node once, a return shown
      again), the latest ``visited`` of them, the line naming how many of how many when older ones are left out;
    - their neighbours it has not said it was at (the core's frontier, by id), at most ``next_to``.
    A bounded line ends ``and N more`` (the visited line names its cut instead). Nothing in it names a stop, an entry
    or a sequence number."""
    lines = [words.NOW_HEAD, _now_position(base, state)]
    candidates = _now_candidates(base, state)
    if candidates is not None:
        lines.append(candidates)
    latest = sorted((*state.ways.values(), *state.places_seen.values()), key=lambda mark: -mark.seq)
    if latest:
        items = [words.NOW_MARK_WAY.format(edge=m.target, state=m.value) if m.op == "way" else
                 words.NOW_MARK_NODE.format(node=m.target, seen=words.NOW_SEEN if m.value == "confirmed" else m.value)
                 for m in latest]
        lines.append(words.NOW_MARKS.format(items=_bounded(items, marks, "; ")))
    remarks = sorted(state.remarks.items(), key=lambda item: -item[1][1])
    if remarks:
        items = [words.NOW_NOTE.format(target=key.split(":", 1)[1], text=_note_text(text))
                 for key, (text, _) in remarks]
        lines.append(words.NOW_NOTES.format(items=_bounded(items, notes, "; ")))
    if state.said:
        shown = state.said[-visited:] if visited > 0 else ()
        if len(shown) < len(state.said):
            lines.append(words.NOW_VISITED_LATEST.format(shown=len(shown), count=len(state.said),
                                                         items=", ".join(shown)))
        else:
            lines.append(words.NOW_VISITED.format(items=", ".join(shown)))
    if state.frontier:
        lines.append(words.NOW_NEXT.format(items=_bounded(list(state.frontier), next_to, ", ")))
    return _lines(lines)


def _note_text(text: str) -> str:
    """A note in the notes line: as it is, or a JSON string when it holds ``;`` (the separator between notes), a
    control character (a line break) or starts with a double quote (it would read as a JSON string)."""
    if ";" in text or _CONTROL.search(text) or text.startswith('"'):
        return json.dumps(text, ensure_ascii=False)
    return text


def place_answer(base: Base, node: str) -> str:
    """What the observe target ``place`` answers for ``node`` (P30 section 3; KeyError for an unknown node): ``<id> |
    <name> | <kind>`` (the name as the node's list row writes it), then its description (``Description: ...``, folded
    onto one line, ``prose_text``) and its landmarks (``Landmarks: ...``, ``; `` between them, each as a list name is
    written and quoted too when it holds ``;``) when the reading gives them, then one line per named place the node
    belongs to that the reading describes (``Named place <name>: <its description>``, in the reading's order, the name
    as the list writes it, the description folded); a place entry without a description has no line."""
    n = base.topology.nodes[node]
    lines = [words.PLACE_ANSWER_HEAD.format(id=node, name=list_node_name(base, node), kind=n.kind)]
    if folded(n.description):
        lines.append(words.PLACE_ANSWER_DESCRIPTION.format(text=prose_text(folded(n.description))))
    if n.visible_landmarks:
        lines.append(words.PLACE_ANSWER_LANDMARKS.format(items="; ".join(_landmark_text(x) for x in n.visible_landmarks)))
    for place in base.tools.place_entries:
        if node in place.nodes and folded(place.description):
            lines.append(words.PLACE_ANSWER_NAMED.format(name=list_name_text(place.name),
                                                         text=prose_text(folded(place.description))))
    return _lines(lines)


def _landmark_text(name: str) -> str:
    """A landmark in the place answer: as a list name is written (``list_name_text``), and a JSON string too when it
    holds ``;``, the separator between landmarks."""
    return json.dumps(name, ensure_ascii=False) if ";" in name else list_name_text(name)


def loop_words() -> dict[str, str]:
    """The word constants the snapshot and the place answer render (``working_map_words.LOOP_WORDS``), by name."""
    return {name: getattr(words, name) for name in words.LOOP_WORDS}


def loop_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``loop_words``: what a run that sends the snapshot records of its
    words."""
    return hashlib.sha256(canonical_json(loop_words()).encode("utf-8")).hexdigest()


# ----- detail on demand ---------------------------------------------------------------------------------------------

def node_detail(base: Base, node: str, *, coordinates: bool = False) -> str:
    """One node's stored prose and landmarks (KeyError for an unknown node)."""
    n = base.topology.nodes[node]
    lines = [words.DETAIL_NODE.format(id=node, name=node_name(base, node), kind=n.kind,
                                      coords=f" | {_coords(base, node)}" if coordinates else "")]
    if n.description:
        lines.append(words.DETAIL_DESCRIPTION.format(text=prose_text(n.description)))
    if n.visible_landmarks:
        lines.append(words.DETAIL_LANDMARKS.format(items="; ".join(name_text(x) for x in n.visible_landmarks)))
    return _lines(lines)


def edge_detail(base: Base, edge: str, *, metres: bool = False) -> str:
    """One edge's stored prose and landmark sides, and the reader's confidence (KeyError for an unknown edge)."""
    e = base.topology.edges[edge]
    length = ""
    if metres and (value := _metres_text(base, edge)) is not None:
        length = words.DETAIL_LENGTH.format(value=value, unit="m", source=e.length.get("source"))
    lines = [words.DETAIL_EDGE.format(id=edge, u=e.u, v=e.v, kind=e.kind, status=e.status, length=length)]
    if e.description:
        lines.append(words.DETAIL_DESCRIPTION.format(text=prose_text(e.description)))
    if e.landmark_sides:
        lines.append(words.DETAIL_SIDES.format(
            items="; ".join(f"{name_text(side['name'])} ({side['side']})" for side in e.landmark_sides)))
    return _lines(lines)


def place_detail(base: Base, name: str) -> str:
    """Every entry of a place name (exact), each with its nodes and description; KeyError for an unknown name."""
    entries = [p for p in base.tools.place_entries if p.name == name]
    if not entries:
        raise KeyError(name)
    lines = []
    for k, place in enumerate(entries, start=1):
        shown = name_text(place.name)
        if len(entries) > 1:
            shown = words.PLACE_REPEAT.format(name=shown, k=k, n=len(entries))
        lines.append(words.DETAIL_PLACE.format(name=shown, nodes=", ".join(place.nodes)))
        if place.description:
            lines.append(words.DETAIL_DESCRIPTION.format(text=prose_text(place.description)))
    return _lines(lines)


NOTE_KEYS = ("style", "legend_items", "frame_semantics", "floors", "distortion_warnings", "other")


def notes_view(base: Base) -> str:
    """The reading's map notes the rows drop: ``NOTE_KEYS`` in that order, a list's items one per line."""
    notes = base.topology.map_notes
    lines = [words.DETAIL_NOTES_HEAD]
    for key in NOTE_KEYS:
        value = notes.get(key)
        if value is None or value == "" or value == ():
            continue
        if isinstance(value, str):
            lines.append(words.DETAIL_NOTE.format(key=key, value=prose_text(value)))
        else:
            lines.append(words.DETAIL_NOTE_LIST.format(key=key))
            lines += [words.DETAIL_NOTE_ITEM.format(value=prose_text(item)) for item in value]
    return _lines(lines)


# ----- a route over the state ---------------------------------------------------------------------------------------

def route_view(working_map: WorkingMap, goal: str) -> str:
    """The cheapest route over the state from the stated position to ``goal`` as ``TopoTools.route_line`` writes it,
    without its drawn cost (the navigation view holds no drawn lengths), or the no-route answer naming the banned edges on the cheapest route over the map (``working_map.state_routes``,
    whose refusals it raises: no stated position, an unknown goal)."""
    base, state = working_map.base, working_map.state
    found = state_routes(base, state, goal)
    start = found.start
    if found.routes:
        return _lines([base.tools.route_line(start.start(), found.goal_nodes, banned_edges=found.banned_edges,
                                             show_cost=False)])
    if not found.connected:
        return _lines([words.ROUTE_NONE_MAP.format(start=start.text(), goal=goal)])
    return _lines([words.ROUTE_NONE_BANNED.format(start=start.text(), goal=goal, edges=", ".join(found.blocking))])


__all__ = ["compact_base", "edge_detail", "links", "list_name_text", "list_words", "list_words_sha256", "loop_words",
           "loop_words_sha256", "map_now", "name_text", "node_detail", "notes_view", "place_answer", "place_detail",
           "places_lines", "prose_text", "route_view", "row_order", "state_block"]
