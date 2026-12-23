"""The working graph (proposal P31, its core G1a): a map the agent owns. The seed is a model's one-time reading of a
map picture (``working_map.Base``, unchanged, and its identity); a log of small typed statements, the agent's and the
harness's, makes the graph the agent keeps correcting while it travels; the state is a pure function of the two
(``replay``). Nothing is erased: a superseded fact, a retired element and a dropped rule stay in the log, and the state
names the entry that counts.

mip_nav's option ``working_map=graph`` offers it to a model as a tool, behind a switch the owner opened for test rows
once every word was approved (``mapnav_agent.tools.WORKING_GRAPH_WORDS_APPROVED``; docs/DECISIONS.md fw-36); every word it sends is in
``working_graph_words``, this module's code holds none (a test of its AST), and every echo of the model's input is
``working_graph_text.given_text``'s. Today's working map
(``working_map``) stays beside it unchanged, so the frozen map and the owned map can be compared at one commit.

**The core knows nothing about the world or a body.** It gives no fact name a meaning, starts with no rule, reads no
embodiment card and has no notion of bodies. What takes a node or a way out of a search is the agent's own word only:
a ``no`` judgment that counts for it, or a rule of the agent's that matches a fact that counts for it.

**Elements.** The seed's nodes and ways, with their ids; the agent's (``add``), with ids the core gives, ``x1``,
``x2``, ... (nodes and ways share the sequence), and regions, ``g1``, ``g2``, ..., each skipping any id the seed
holds. A point (an ``at``'s, an added node's, a move's) is in pixels of the picture; one whose two numbers are both below
1 is refused as fractions of it (``POINT_FRACTIONS``: a reading's JSON gives positions so). A seed's ids are at most
``SEED_ID_MAX_CHARS`` long (``SEED_ID_LONG``). An added way joins two nodes that exist and are not retired; an added node has a point on the picture (or the
point of the node the agent last said it is at), an optional name (a place name ``way_to`` reaches) and optional
facts. A region is a name and a list of member nodes and ways. A retired element is out of the views and the search,
can be brought back, and a retired node takes its ways out with it (a way is out while it or an end is retired, so
bringing the node back brings back the ways that were not retired on their own). A moved node keeps its id, ways,
facts and place names; lengths and directions follow its newest point, and the state keeps every point it had. A
node on a way (splitting it) and two nodes merged into one are not built. At most ``max_added`` elements are added in
a trip; an added way longer than the seed's longest drawn way, or one whose ends the graph joined before only by a
way more than ``long_way_factor`` times as long, or not at all, is accepted with a note.

**Facts.** A name (``[a-z][a-z0-9_]{0,23}``) and a value (a text of at most ``value_max_chars``, a number or a
boolean) on an element or a region; values compare as exact JSON (``true`` is not ``"yes"``). The seed's own
attributes are facts, known from the map, written by the seed: each way's ``kind`` and ``status``, each node's
``kind``; the agent overrides one by setting the same name, and takes a fact off by setting it to null. An agent's
fact carries ``known`` (``map``, ``seen``, ``tried``, ``guess``: the agent's word, not checked; the entry's ``stop``
lets the evaluation judge it afterwards from where the robot was) and an optional ``why``. A region's fact counts for
each member that has no fact of that name of its own (the seed's included); between regions the latest statement wins.

**Judgments and rules, the particular before the general.** ``judge`` (an element or a region; ``yes``, ``no`` or
``unknown``): the agent's verdict for its own body. ``rule``: avoid every element that has a given fact with a given
value (now or later); ``drop`` ends it. The order: the element's own judgment (its own ``yes`` lifts every rule and
every region's judgment for it, and the answer says what it lifted; its own ``no`` takes it out whatever else says;
its own ``unknown`` stands against its regions'), then its regions' (the latest wins; a ``no`` takes it out), then
the rules. The start and the goal of a search are never taken out; the answer says when either would be.

**Statements** (``WorkingGraph.call``): a list, applied in order, each accepted or refused on its own with a stable
code and words, and answered together (``working_graph_text.call_text``). The agent's: ``at``, ``add``, ``move``,
``set``, ``judge``, ``retire``, ``rule``; the harness's: ``moved`` (what the step tool reported, as today's working
map takes it). An ``at`` by a picture point is placed by ``locate`` (the nearest node within ``node_radius_px``, else
the nearest way or node, however far); the state keeps the point, and every telling of that position (the ``at``'s
answer, ``LAST_AT``, ``here``, ``way_to``'s line on the walks since) says how far the point is from where it was put,
in whole pixels, when that is more than ``node_radius_px`` (``State.point_away``, measured as the graph stands).
**Questions** (one per call, logged with the text of its answer): ``here`` and ``way_to``. ``way_to``
searches the graph as it stands (``topo.cheapest_path``) at today's cost: the drawn length on the picture plus the
reader's penalty (fixed from the seed, as ``TopoTools`` computes it) on a seed way the reader did not mark
``supported``, so that on an untouched graph it answers as ``working_map.state_routes`` does. The reader's doubt is
the agent's to lift: it counts on a way only while the agent has stated nothing about that way (a fact or a
judgment), and when it changes a found way the answer names the ways the map draws unsurely. From a point on a way
the search leaves by either end at its part of the way and never walks that way whole; from a point on a way that is
taken out it does not choose between the ends by cost: it gives the way on from each end that is not itself taken
out, each with the share of the taken-out way walked to it. An answer from a position stated before walks the step
tool reported says the metres reported since.

**The log** (``log_bytes``, schema ``mapnav.working_graph_log/1``): a header naming the seed (its identity), the
core's parameters and the words' sha256, then one canonical line per accepted statement and per question: ``seq``,
``stop``, ``ref``, ``writer``, ``op``, ``args``, ``prev_sha256`` (the sha256 of the line before it), and for a
question its ``answer``. ``read_log`` reads it under its own header (its parameters; under other words its answers
are kept as written, and the result says so) and refuses one of another seed or unknown parameters, a line that is
not canonical, a broken chain, an entry out of sequence or refused by the rules, a question whose kept answer is not
the one the graph gives there (under the current words), and, given what a run's record keeps (the log's sha256 and
number of entries), a log that differs from it. A refused statement
changes nothing and is kept in a refusal log of its own (``refusals_bytes``) with its code and reason.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import Decimal
import hashlib
import json
import math
import re
import statistics
import unicodedata
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from . import working_graph_words as words
from .contracts import ContractError, strict_json_loads
from .working_graph_text import given_text, type_text
from .records import canonical_json, canonical_line
from .topo import cheapest_path, resolve_place
from .working_map import METRE_STEP, NODE_RADIUS_PX, REF_PATTERN, Base, Refusal, round_half_up

LOG_SCHEMA = "mapnav.working_graph_log/1"
REFUSALS_SCHEMA = "mapnav.working_graph_refusals/1"
STATE_SCHEMA = "mapnav.working_graph_state/1"
PARAMETERS_VERSION = 1

# ----- defaults (docs/DECISIONS.md, "Pending review": each is the owner's to set) ----------------------------------
FRACTION_STEP = "0.05"           # a position along a way, in twentieths (today's working map's)
DEFAULT_FRACTION = "0.5"         # an at on a way with no fraction: half way, said back
MAX_ADDED = 24                   # nodes, ways and regions the agent adds in one trip
MAX_FACTS = 12                   # facts on one element or region, the seed's included
VALUE_MAX_CHARS = 40
WHY_MAX_CHARS = 120
NAME_MAX_CHARS = 60
LONG_WAY_FACTOR = 3              # an added way whose ends were joined only by a way this many times as long: a note
ANSWER_LINES = 12                # lines of a call's statement part, then "and N more"
SEED_ID_MAX_CHARS = 64           # a seed's node or edge id (every answer that names it echoes it whole; the longest cached: 19)
FACT_NAME = re.compile(r"[a-z][a-z0-9_]{0,23}")
KNOWN = ("map", "seen", "tried", "guess")
VERDICTS = ("yes", "no", "unknown")
SEED_WRITER = "seed"
WRITER_OF = MappingProxyType({"at": "agent", "add": "agent", "move": "agent", "set": "agent", "judge": "agent",
                              "retire": "agent", "rule": "agent", "moved": "harness", "ask": "agent"})
STATEMENTS = ("at", "add", "move", "set", "judge", "retire", "rule", "moved")
# The characters a text of the agent's may not hold (a line break or a control character): Unicode's control, line
# separator and paragraph separator classes (U+0085, U+2028 and U+2029 among them, not only \x00 to \x1f and \x7f).
_BREAKS = frozenset({"Cc", "Zl", "Zp"})


def _breaks(value: str) -> bool:
    """Whether a text holds a line break or a control character of any kind (``_BREAKS``)."""
    return any(unicodedata.category(ch) in _BREAKS for ch in value)


class WorkingGraphError(ContractError):
    """A seed, a call or a log refused: ``code`` (stable) and ``reason`` (``working_graph_words``)."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


class LogError(WorkingGraphError):
    """A log refused when it is read back or replayed: ``index`` is the entry (1, 2, ...; 0: the header)."""

    def __init__(self, code: str, reason: str, index: int):
        super().__init__(code, reason)
        self.index = index


class _Refuse(Exception):
    def __init__(self, code: str, **fill):
        super().__init__(code)
        self.code, self.reason = code, words.REFUSALS[code].format(**fill)


# ----- copies of today's private helpers (``working_map``), each held equal by a test -------------------------------

def _is_number(value: Any) -> bool:
    """A finite number that is not a bool; an integer too large for a float is not one (``working_map._is_number``)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def _thawed(value: Any) -> Any:
    """Mappings to dicts and tuples to lists, all the way down (``working_map._thawed``)."""
    if isinstance(value, Mapping):
        return {k: _thawed(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thawed(v) for v in value]
    if isinstance(value, list):
        return [_thawed(v) for v in value]
    return value


def _size_text(size: Sequence[int]) -> str:
    """``working_map._size_text``."""
    return words.PICTURE_SIZE.format(width=size[0], height=size[1])


# ----- the parameters a log is written under ------------------------------------------------------------------------

@dataclass(frozen=True)
class Parameters:
    """Every parameter that changes a state or an answer, and their version: a log's header names them, and a log is
    replayed only under the parameters it was written under. ``coordinates`` and ``metres`` are the answers' two
    switches (a way's length in pixels, in metres where the seed's scale bar gives them), each off by default."""
    node_radius_px: int = NODE_RADIUS_PX
    fraction_step: str = FRACTION_STEP
    default_fraction: str = DEFAULT_FRACTION
    max_added: int = MAX_ADDED
    max_facts: int = MAX_FACTS
    value_max_chars: int = VALUE_MAX_CHARS
    why_max_chars: int = WHY_MAX_CHARS
    name_max_chars: int = NAME_MAX_CHARS
    long_way_factor: int = LONG_WAY_FACTOR
    answer_lines: int = ANSWER_LINES
    coordinates: bool = False
    metres: bool = False
    version: int = PARAMETERS_VERSION

    def to_json(self) -> dict:
        return {"version": self.version, "node_radius_px": self.node_radius_px, "fraction_step": self.fraction_step,
                "default_fraction": self.default_fraction, "max_added": self.max_added, "max_facts": self.max_facts,
                "value_max_chars": self.value_max_chars, "why_max_chars": self.why_max_chars,
                "name_max_chars": self.name_max_chars, "long_way_factor": self.long_way_factor,
                "answer_lines": self.answer_lines, "coordinates": self.coordinates, "metres": self.metres}


def default_parameters(**changes: Any) -> Parameters:
    """The module's defaults (read when called), with ``changes`` (``coordinates=True``, say)."""
    values = {"node_radius_px": NODE_RADIUS_PX, "fraction_step": FRACTION_STEP, "default_fraction": DEFAULT_FRACTION,
              "max_added": MAX_ADDED, "max_facts": MAX_FACTS, "value_max_chars": VALUE_MAX_CHARS,
              "why_max_chars": WHY_MAX_CHARS, "name_max_chars": NAME_MAX_CHARS, "long_way_factor": LONG_WAY_FACTOR,
              "answer_lines": ANSWER_LINES, "coordinates": False, "metres": False}
    unknown = set(changes) - set(values)
    if unknown:
        raise TypeError(words.NO_SUCH_PARAMETER.format(names=words.ITEMS_JOIN.join(sorted(unknown))))
    return Parameters(**{**values, **changes})


# ----- the parts of a state -----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Node:
    """A node: ``origin`` ``seed`` or ``added``; ``frac`` its newest point as fractions of the picture and ``pixel`` in
    pixels (a seed node's as ``TopoTools.pixel`` computes it); ``points`` every point it had, (x, y, seq), the seed's
    first with seq 0; ``retired`` the (seq, stop) of its own retirement, or None."""
    id: str
    origin: str
    name: str | None
    frac: tuple[float, float]
    pixel: tuple[float, float]
    points: tuple[tuple[float, float, int], ...]
    retired: tuple[int, int] | None = None

    def to_json(self) -> dict:
        return {"id": self.id, "origin": self.origin, "name": self.name,
                "points": [{"x": x, "y": y, "seq": s} for x, y, s in self.points],
                "retired": None if self.retired is None else {"seq": self.retired[0], "stop": self.retired[1]}}


@dataclass(frozen=True)
class Way:
    """A way between two nodes, ``u`` to ``v`` (a fraction along it is from ``u``); ``retired`` its own retirement."""
    id: str
    origin: str
    u: str
    v: str
    retired: tuple[int, int] | None = None

    def to_json(self) -> dict:
        return {"id": self.id, "origin": self.origin, "u": self.u, "v": self.v,
                "retired": None if self.retired is None else {"seq": self.retired[0], "stop": self.retired[1]}}


@dataclass(frozen=True)
class Region:
    id: str
    name: str
    members: tuple[str, ...]
    retired: tuple[int, int] | None = None

    def to_json(self) -> dict:
        return {"id": self.id, "name": self.name, "members": list(self.members),
                "retired": None if self.retired is None else {"seq": self.retired[0], "stop": self.retired[1]}}


@dataclass(frozen=True)
class Fact:
    """One statement of a fact: ``value`` None takes it off; the seed's have writer ``seed``, known ``map``, seq 0 and
    no stop."""
    name: str
    value: Any
    known: str | None
    why: str | None
    writer: str
    seq: int
    stop: int | None

    def to_json(self) -> dict:
        return {"name": self.name, "value": self.value, "known": self.known, "why": self.why, "writer": self.writer,
                "seq": self.seq, "stop": self.stop}


@dataclass(frozen=True)
class Judgment:
    verdict: str
    why: str | None
    seq: int
    stop: int

    def to_json(self) -> dict:
        return {"verdict": self.verdict, "why": self.why, "seq": self.seq, "stop": self.stop}


@dataclass(frozen=True)
class Rule:
    """Avoid every element with fact ``name`` = ``value`` (exact JSON), from entry ``seq``."""
    name: str
    value: Any
    why: str | None
    seq: int
    stop: int

    @property
    def key(self) -> tuple[str, str]:
        return self.name, canonical_json(self.value)

    def to_json(self) -> dict:
        return {"name": self.name, "value": self.value, "why": self.why, "seq": self.seq, "stop": self.stop}


@dataclass(frozen=True)
class Out:
    """Why an element is out of every search: a rule (``rule``, the ``fact`` it matched, from ``region`` when the
    fact is a region's) or a ``no`` judgment (``judgment``, ``region`` when it is a region's)."""
    rule: Rule | None = None
    fact: Fact | None = None
    judgment: Judgment | None = None
    region: str | None = None


@dataclass(frozen=True)
class Position:
    """A node, or a way and a fraction along it from its ``u`` (strictly between 0 and 1)."""
    node: str | None = None
    way: str | None = None
    fraction: float | None = None

    def to_json(self) -> dict:
        return {"node": self.node} if self.node is not None else {"way": self.way, "fraction": self.fraction}


@dataclass(frozen=True)
class Located:
    """The stated position, the entry that stated it, and the walks the step tool reported since (metres, None when a
    walk did not report them); ``point`` the picture point the ``at`` gave (pixels), None for a position stated by a
    node or by a way (``State.point_away`` gives its distance from where the map put it)."""
    position: Position
    seq: int
    stop: int
    walked: tuple[float | None, ...] = ()
    point: tuple[float, float] | None = None

    @property
    def walked_m(self) -> float | None:
        """The metres reported since, to ``METRE_STEP``; None when one walk did not report them."""
        if any(w is None for w in self.walked):
            return None
        return round_half_up(sum(self.walked), METRE_STEP)



@dataclass(frozen=True)
class Entry:
    """One accepted statement or question (module docstring, "The log"). ``args`` is held as its canonical JSON text;
    ``answer`` is a question's answer text (None for a statement)."""
    seq: int
    stop: int
    ref: str
    writer: str
    op: str
    args_json: str
    answer: str | None = None

    @property
    def args(self) -> Any:
        return json.loads(self.args_json)

    def to_json(self) -> dict:
        out = {"seq": self.seq, "stop": self.stop, "ref": self.ref, "writer": self.writer, "op": self.op,
               "args": self.args}
        if self.answer is not None:
            out["answer"] = self.answer
        return out


# ----- the state ----------------------------------------------------------------------------------------------------

class State:
    """The graph a seed and a log give (module docstring). Built entry by entry (``_advance``); a ``WorkingGraph``
    never changes one it has handed out (each call works on a copy). Read it through its properties and methods."""

    def __init__(self, base: Base, parameters: Parameters):
        self.base, self.parameters = base, parameters
        width, height = base.picture
        topology = base.topology
        both = set(topology.nodes) & set(topology.edges)
        if both:
            raise WorkingGraphError("SEED_ID_TWICE", words.SEED_ID_TWICE.format(id=sorted(both)[0]))
        long = sorted(i for i in (*topology.nodes, *topology.edges) if len(i) > SEED_ID_MAX_CHARS)
        if long:
            raise WorkingGraphError("SEED_ID_LONG", words.SEED_ID_LONG.format(id=given_text(long[0]), count=len(long[0]),
                                                                              most=SEED_ID_MAX_CHARS))
        self.nodes: dict[str, Node] = {}
        for nid, n in topology.nodes.items():
            pixel = (n.fx * width, n.fy * height)
            self.nodes[nid] = Node(nid, "seed", n.label, (n.fx, n.fy), pixel, ((pixel[0], pixel[1], 0),))
        self.ways: dict[str, Way] = {eid: Way(eid, "seed", e.u, e.v) for eid, e in topology.edges.items()}
        self.regions: dict[str, Region] = {}
        self.facts: dict[str, dict[str, tuple[Fact, ...]]] = {}
        for nid, n in topology.nodes.items():
            self.facts[nid] = {"kind": (Fact("kind", n.kind, "map", None, SEED_WRITER, 0, None),)}
        for eid, e in topology.edges.items():
            self.facts[eid] = {"kind": (Fact("kind", e.kind, "map", None, SEED_WRITER, 0, None),),
                               "status": (Fact("status", e.status, "map", None, SEED_WRITER, 0, None),)}
        self.judgments: dict[str, tuple[Judgment, ...]] = {}
        self.rules: dict[tuple[str, str], Rule] = {}
        self.rule_log: tuple[tuple[Rule, int | None], ...] = ()      # every rule written, with the seq that dropped it
        self.member_of: dict[str, tuple[str, ...]] = {}
        self.located: Located | None = None
        self.last_seq, self.last_stop, self.added = 0, 0, 0
        self.seed_ids = frozenset(topology.nodes) | frozenset(topology.edges)
        # The reader's penalty, fixed from the seed as TopoTools computes it (topo.TopoTools._edge_costs).
        lengths = [self._drawn(self.nodes[e.u].pixel, self.nodes[e.v].pixel) for e in topology.edges.values()]
        self.penalty = base.tools.uncertainty_penalty * (statistics.median(lengths) if lengths else 1.0)
        self.seed_longest_px = max(lengths) if lengths else 0.0
        self.unsupported = frozenset(eid for eid, e in topology.edges.items() if not e.supported)
        self.places: dict[str, tuple[str, ...]] = dict(base.tools.places)

    def copy(self) -> "State":
        out = object.__new__(State)
        out.__dict__.update(self.__dict__)
        out.nodes, out.ways, out.regions = dict(self.nodes), dict(self.ways), dict(self.regions)
        out.facts = {k: dict(v) for k, v in self.facts.items()}
        out.judgments, out.rules, out.member_of = dict(self.judgments), dict(self.rules), dict(self.member_of)
        out.places = dict(self.places)
        return out

    # ----- geometry ---------------------------------------------------------------------------------------------
    @staticmethod
    def _drawn(a: tuple[float, float], b: tuple[float, float]) -> float:
        return math.hypot(b[0] - a[0], b[1] - a[1])

    def length_px(self, way: str) -> float:
        """A way's drawn length on the picture, between its ends' newest points."""
        w = self.ways[way]
        return self._drawn(self.nodes[w.u].pixel, self.nodes[w.v].pixel)

    def said_about(self, element: str) -> bool:
        """Whether the agent has stated anything about ``element`` itself: a fact (null included) or a judgment."""
        return element in self.judgments or any(f.writer != SEED_WRITER for history in
                                                self.facts.get(element, {}).values() for f in history)

    def doubted(self, way: str) -> bool:
        """The reader's doubt counts on a seed way the reader did not mark ``supported`` only while the agent has
        stated nothing about that way (``said_about``): any fact it sets on it, or a judgment, lifts it."""
        return way in self.unsupported and not self.said_about(way)

    def cost(self, way: str, *, doubt: bool = True) -> float:
        """The search's cost of a way: its drawn length, plus the reader's penalty (fixed from the seed) while the
        reader's doubt counts on it (``doubted``); ``doubt`` False: without the penalty."""
        return self.length_px(way) + (self.penalty if doubt and self.doubted(way) else 0.0)

    def metres(self, way: str) -> float | None:
        """A seed way's metres from the map's scale bar, while neither end has moved; else None."""
        w = self.ways[way]
        if w.origin != "seed" or any(len(self.nodes[n].points) > 1 for n in (w.u, w.v)):
            return None
        length = self.base.topology.edges[way].length
        value = length.get("value")
        return float(value) if length.get("unit") == "m" and _is_number(value) else None

    def point_away(self, located: Located) -> tuple[float, bool] | None:
        """How far the point an ``at`` gave is from where the map put it, as the graph stands now: (pixels, beyond), where
        beyond is True when that is more than ``node_radius_px``. In pixels of the picture, as ``locate`` measures a way:
        to a node's point; to a way, to its nearest point (the projection, while it falls inside the way). (``locate``'s
        node rule goes through fractions of the picture, which can put a point exactly at the radius a rounding error
        beyond it; this measure says such a point is there.) None for a position stated by a node or by a way. A move of
        the node (or of a way's end) changes it: it is measured to the newest point."""
        if located.point is None:
            return None
        px, py = located.point
        position = located.position
        if position.node is not None:
            nx, ny = self.nodes[position.node].pixel
            squared = (px - nx) ** 2 + (py - ny) ** 2
        else:
            w = self.ways[position.way]
            (ux, uy), (vx, vy) = self.nodes[w.u].pixel, self.nodes[w.v].pixel
            dx, dy = vx - ux, vy - uy
            length2 = dx * dx + dy * dy
            t = 0.0 if length2 == 0.0 else min(1.0, max(0.0, ((px - ux) * dx + (py - uy) * dy) / length2))
            squared = (px - (ux + t * dx)) ** 2 + (py - (uy + t * dy)) ** 2
        return math.sqrt(squared), squared > self.parameters.node_radius_px ** 2

    def point_of(self, position: Position) -> tuple[float, float]:
        if position.node is not None:
            return self.nodes[position.node].pixel
        w = self.ways[position.way]
        (ux, uy), (vx, vy) = self.nodes[w.u].pixel, self.nodes[w.v].pixel
        f = position.fraction
        return ux + f * (vx - ux), uy + f * (vy - uy)

    # ----- what is in the graph ---------------------------------------------------------------------------------
    def kind_of(self, element: str) -> str | None:
        if element in self.nodes:
            return "node"
        if element in self.ways:
            return "way"
        if element in self.regions:
            return "region"
        return None

    def retired_by(self, element: str) -> tuple[int, int] | None:
        """The (seq, stop) that keeps ``element`` out as retired: its own retirement, else (a way) an end's."""
        kind = self.kind_of(element)
        if kind == "node":
            return self.nodes[element].retired
        if kind == "region":
            return self.regions[element].retired
        w = self.ways[element]
        return w.retired or self.nodes[w.u].retired or self.nodes[w.v].retired

    def live(self, element: str) -> bool:
        return self.retired_by(element) is None

    def live_nodes(self) -> list[str]:
        return [n for n, node in self.nodes.items() if node.retired is None]

    def live_ways(self) -> list[str]:
        return [w for w in self.ways if self.live(w)]

    # ----- facts, judgments, rules ------------------------------------------------------------------------------
    def own_fact(self, element: str, name: str) -> Fact | None:
        """The latest statement of fact ``name`` on ``element`` itself (the seed's included), or None."""
        history = self.facts.get(element, {}).get(name)
        return history[-1] if history else None

    def counting_facts(self, element: str) -> dict[str, tuple[Fact, str | None]]:
        """The facts that count for an element: its own (the latest of each name that is not taken off), then for each
        other name the latest of its live regions' ((fact, region id); region None for its own)."""
        out: dict[str, tuple[Fact, str | None]] = {}
        own_names = set()
        for name, history in self.facts.get(element, {}).items():
            if history[-1].value is not None:
                out[name] = (history[-1], None)
                own_names.add(name)
        best: dict[str, tuple[Fact, str]] = {}
        for region in self.member_of.get(element, ()):
            if self.regions[region].retired is not None:
                continue
            for name, history in self.facts.get(region, {}).items():
                fact = history[-1]
                if name in own_names or fact.value is None:
                    continue
                if name not in best or fact.seq > best[name][0].seq:
                    best[name] = (fact, region)
        for name in sorted(best):
            out[name] = best[name]
        return out

    def counting_judgment(self, element: str, *, own: bool = True) -> tuple[Judgment, str | None] | None:
        """The judgment that counts for an element: its own latest, else its live regions' latest (``own`` False:
        its regions' only)."""
        mine = self.judgments.get(element) if own else None
        if mine:
            return mine[-1], None
        best = None
        for region in self.member_of.get(element, ()):
            history = self.judgments.get(region)
            if history and self.regions[region].retired is None and (best is None or history[-1].seq > best[0].seq):
                best = (history[-1], region)
        return best

    def out_reasons(self, element: str, *, own: bool = True) -> tuple[Out, ...]:
        """Why a live node or way is out of every search, the particular before the general: the element's own
        judgment first (its own ``yes`` lifts every rule and every region's judgment; its own ``no`` takes it out),
        then its regions' (a ``no``), then each rule that matches a fact that counts for it (in the order the rules
        were written). Empty: it is not out. ``own`` False: as if the element had no judgment of its own."""
        reasons = []
        judged = self.counting_judgment(element, own=own)
        if judged is not None and judged[1] is None and judged[0].verdict == "yes":
            return ()
        if judged is not None and judged[0].verdict == "no":
            reasons.append(Out(judgment=judged[0], region=judged[1]))
        if self.rules:
            for name, (fact, region) in self.counting_facts(element).items():
                rule = self.rules.get((name, canonical_json(fact.value)))
                if rule is not None:
                    reasons.append(Out(rule=rule, fact=fact, region=region))
        reasons.sort(key=lambda o: (o.rule is not None, o.rule.seq if o.rule else 0))
        return tuple(reasons)

    def taken_out(self) -> dict[str, tuple[Out, ...]]:
        """Every live node and way a judgment or a rule takes out, with why."""
        out = {}
        for element in [*self.live_nodes(), *self.live_ways()]:
            reasons = self.out_reasons(element)
            if reasons:
                out[element] = reasons
        return out

    # ----- the graph a search walks -----------------------------------------------------------------------------
    def adjacency(self) -> dict[Any, list[tuple[Any, Any]]]:
        """The live graph, in the seed's order then the order added (as ``TopoTools`` orders the seed's)."""
        adjacency: dict[Any, list[tuple[Any, Any]]] = {n: [] for n in self.live_nodes()}
        for wid in self.live_ways():
            w = self.ways[wid]
            adjacency[w.u].append((w.v, wid))
            adjacency[w.v].append((w.u, wid))
        return adjacency

    def goal_name(self, goal: str) -> str:
        """The map's own name of what ``goal`` resolves to (``goal_nodes``' rule): a node id as it is, a place name as the
        places hold it (the forgiving match takes case and spaces from the model; the answer takes neither). KeyError if
        nothing resolves."""
        if goal in self.nodes or goal in self.places:
            return goal
        key = " ".join(goal.split()).casefold()
        for name in self.places:
            if " ".join(name.split()).casefold() == key:
                return name
        raise KeyError(goal)

    def goal_nodes(self, goal: str) -> tuple[str, ...]:
        """A node id, else a place name (the seed's places and the added nodes' names; ``topo.resolve_place``):
        every node of it, retired ones included (the caller refuses those)."""
        if goal in self.nodes:
            return (goal,)
        return tuple(resolve_place(self.places, goal))

    def to_json(self) -> dict:
        """The whole state, every value with the entry that set it: what "replay gives the same bytes" compares."""
        located = None if self.located is None else {**self.located.position.to_json(), "seq": self.located.seq,
                                                     "stop": self.located.stop, "walked": list(self.located.walked)}
        if self.located is not None and self.located.point is not None:      # optional: only a position stated by a point
            located["point"] = list(self.located.point)
        return {"schema": STATE_SCHEMA, "seed": dict(self.base.identity), "parameters": self.parameters.to_json(),
                "last_seq": self.last_seq, "last_stop": self.last_stop, "added": self.added, "position": located,
                "nodes": [n.to_json() for n in self.nodes.values()], "ways": [w.to_json() for w in self.ways.values()],
                "regions": [r.to_json() for r in self.regions.values()],
                "facts": {e: {n: [f.to_json() for f in h] for n, h in v.items()} for e, v in self.facts.items()},
                "judgments": {e: [j.to_json() for j in h] for e, h in self.judgments.items()},
                "rules": [{**r.to_json(), "dropped_seq": d} for r, d in self.rule_log],
                "taken_out": sorted(self.taken_out())}


def state_bytes(state: State) -> bytes:
    return canonical_line(state.to_json())


# ----- locating a point (today's ``working_map.locate`` over the graph as it stands; a test holds them equal) -------

def nearest_node(state: State, x: float, y: float) -> tuple[str, float]:
    """The live node nearest the picture point (x, y) and its squared distance in pixels, by today's rule
    (``working_map.nearest_node``: fractions of the picture times its size, ties by node id)."""
    width, height = state.base.picture
    fx, fy = float(x) / width, float(y) / height
    nodes = state.nodes
    live = state.live_nodes()
    if not live:
        raise _Refuse("NOTHING_HERE")
    best = min(live, key=lambda n: (((nodes[n].frac[0] - fx) * width) ** 2 + ((nodes[n].frac[1] - fy) * height) ** 2,
                                    n))
    return best, ((nodes[best].frac[0] - fx) * width) ** 2 + ((nodes[best].frac[1] - fy) * height) ** 2


def locate(state: State, x: float, y: float) -> Position:
    """The position a picture point names over the live graph, by today's rule (``working_map.locate``): the nearest
    node within ``node_radius_px``, the boundary included; else the live way of smallest perpendicular distance whose
    projection falls inside it (ties by way id), only when that way is nearer than the nearest node, at the
    projection's fraction rounded to ``fraction_step`` (an end's node when that rounds to 0 or 1); else the nearest
    node."""
    node, squared = nearest_node(state, x, y)
    if squared <= state.parameters.node_radius_px ** 2:
        return Position(node=node)
    px, py = float(x), float(y)
    best: tuple[float, str, float] | None = None
    for wid in sorted(state.live_ways()):
        w = state.ways[wid]
        (ux, uy), (vx, vy) = state.nodes[w.u].pixel, state.nodes[w.v].pixel
        dx, dy = vx - ux, vy - uy
        length2 = dx * dx + dy * dy
        if length2 == 0.0:
            continue
        t = ((px - ux) * dx + (py - uy) * dy) / length2
        if not 0.0 <= t <= 1.0:
            continue
        distance2 = (px - (ux + t * dx)) ** 2 + (py - (uy + t * dy)) ** 2
        if best is None or distance2 < best[0]:
            best = (distance2, wid, t)
    if best is None or not best[0] < squared:
        return Position(node=node)
    _, wid, t = best
    return _on_way(state, wid, round_half_up(min(1.0, max(0.0, t)), state.parameters.fraction_step))


def _on_way(state: State, way: str, fraction: float) -> Position:
    w = state.ways[way]
    if fraction <= 0.0:
        return Position(node=w.u)
    if fraction >= 1.0:
        return Position(node=w.v)
    return Position(way=way, fraction=fraction)


# ----- checking a statement -----------------------------------------------------------------------------------------

_SHAPES = {
    "at": ({"node"}, {"way"}, {"way", "fraction"}, {"point"}),
    "move": ({"node", "point"}, {"node", "point", "known"}, {"node", "point", "why"},
             {"node", "point", "known", "why"}),
    "set": ({"on", "name", "value"}, {"on", "name", "value", "known"}, {"on", "name", "value", "why"},
            {"on", "name", "value", "known", "why"}),
    "judge": ({"on", "for_me"}, {"on", "for_me", "why"}),
    "retire": ({"on"}, {"on", "why"}, {"on", "back"}, {"on", "back", "why"}),
    "rule": ({"avoid"}, {"avoid", "why"}, {"drop"}),
    "moved": ({"turn_deg", "walked_m"},),
    "ask": ({"here"}, {"way_to"}),
}
_ADD_OPTIONAL = {"node": {"name", "facts", "known", "why"}, "way": {"facts", "known", "why"},
                 "region": {"name", "facts", "known", "why"}}
_ADD_REQUIRED = {"node": set(), "way": set(), "region": {"name"}}


def _shape_text(op: str) -> str:
    return words.SHAPES[op]


def _shape(op: str, args: Any) -> None:
    ok = isinstance(args, Mapping) and all(isinstance(k, str) for k in args)
    if ok and op == "add":
        kinds = [k for k in ("node", "way", "region") if k in args]
        ok = (len(kinds) == 1 and _ADD_REQUIRED[kinds[0]] <= set(args)
              and set(args) <= {kinds[0]} | _ADD_OPTIONAL[kinds[0]])
    elif ok:
        ok = set(args) in _SHAPES[op]
    if not ok:
        given = given_text(sorted(args, key=str)) if isinstance(args, Mapping) else type_text(args)
        raise _Refuse("ARGS", op=op, shape=_shape_text(op), given=given)


def _text(value: Any, what: str, most: int) -> str:
    if not (isinstance(value, str) and 0 < len(value) <= most and value.strip() and not _breaks(value)):
        raise _Refuse("BAD_VALUE", what=words.BAD_TEXT.format(what=what, most=most, value=given_text(value)))
    return value


def _known(value: Any) -> str:
    if not (isinstance(value, str) and value in KNOWN):
        raise _Refuse("BAD_VALUE", what=words.BAD_KNOWN.format(value=given_text(value)))
    return value


def _fact_name(value: Any) -> str:
    if not (isinstance(value, str) and FACT_NAME.fullmatch(value)):
        raise _Refuse("BAD_VALUE", what=words.BAD_FACT_NAME.format(value=given_text(value)))
    return value


def _fact_value(value: Any, parameters: Parameters, *, null: bool) -> Any:
    if value is None and null:
        return value
    if isinstance(value, bool) or _is_number(value):
        return value
    if isinstance(value, str):
        return _text(value, words.TEXT_FACT_VALUE, parameters.value_max_chars)
    raise _Refuse("BAD_VALUE", what=words.BAD_FACT_VALUE.format(null=words.FACT_VALUE_NULL if null else "",
                                                                value=given_text(value)))


def _facts(value: Any, parameters: Parameters) -> dict:
    if not (isinstance(value, Mapping) and value):
        raise _Refuse("BAD_VALUE", what=words.BAD_FACTS.format(value=given_text(value)))
    if len(value) > parameters.max_facts:
        raise _Refuse("BAD_VALUE", what=words.TOO_MANY_GIVEN_FACTS.format(most=parameters.max_facts, count=len(value)))
    for name, v in value.items():
        _fact_name(name)
        _fact_value(v, parameters, null=False)
    return dict(value)


def _point(state: State, value: Any) -> tuple[float, float]:
    if not (isinstance(value, list) and len(value) == 2 and all(_is_number(v) for v in value)):
        raise _Refuse("BAD_VALUE", what=words.BAD_POINT.format(value=given_text(value)))
    width, height = state.base.picture
    if not (0 <= value[0] <= width and 0 <= value[1] <= height):
        raise _Refuse("OUTSIDE", x=given_text(value[0]), y=given_text(value[1]), picture=_size_text(state.base.picture))
    if value[0] < 1 and value[1] < 1:        # both below 1: fractions of the picture (the JSON reading's fx, fy), not pixels
        raise _Refuse("POINT_FRACTIONS", x=given_text(value[0]), y=given_text(value[1]),
                      picture=_size_text(state.base.picture))
    return float(value[0]), float(value[1])


def _element(state: State, value: Any, *wanted: str, live: bool = True) -> str:
    """An id of an element of one of the ``wanted`` kinds; when ``live``, refused when it is retired."""
    kind = state.kind_of(value) if isinstance(value, str) else None
    if kind is None:
        raise _Refuse("UNKNOWN_ID", id=given_text(value))
    if kind not in wanted:
        raise _Refuse("NOT_A", id=value, kind=words.KINDS[kind], wanted=words.KINDS_JOIN.join(words.KINDS[w] for w in wanted))
    if live:
        retired = state.retired_by(value)
        if retired is not None:
            if kind == "way" and state.ways[value].retired is None:
                end = state.ways[value].u if state.nodes[state.ways[value].u].retired else state.ways[value].v
                raise _Refuse("END_RETIRED", id=value, node=end)
            raise _Refuse("RETIRED", id=value, stop=retired[1])
    return value


def _fact_count(state: State, element: str, name: str, value: Any) -> None:
    names = {n for n, h in state.facts.get(element, {}).items() if h[-1].value is not None}
    names = names | {name} if value is not None else names - {name}
    if len(names) > state.parameters.max_facts:
        raise _Refuse("TOO_MANY_FACTS", most=state.parameters.max_facts, id=element, count=len(names))


def _check(state: State, writer: Any, op: Any, args: Any, stop: Any, ref: Any) -> None:
    """Refuse (``_Refuse``) a statement or a question that may not enter the log after ``state``."""
    if not (isinstance(op, str) and op in WRITER_OF):
        raise _Refuse("UNKNOWN_OP", op=given_text(op))
    if writer != WRITER_OF[op]:
        raise _Refuse("WRITER", op=op, owner=words.WRITERS[WRITER_OF[op]],
                      writer=words.WRITERS.get(writer, given_text(writer)) if isinstance(writer, str) else given_text(writer))
    if not (isinstance(stop, int) and not isinstance(stop, bool) and stop >= state.last_stop):
        raise _Refuse("STOP", least=state.last_stop, value=given_text(stop))
    if not (isinstance(ref, str) and REF_PATTERN.fullmatch(ref)):
        raise _Refuse("REF", value=given_text(ref))
    _shape(op, args)
    p = state.parameters
    if "why" in args:
        _text(args["why"], words.TEXT_WHY, p.why_max_chars)
    if "known" in args:
        _known(args["known"])
    if op == "at":
        if "node" in args:
            _element(state, args["node"], "node")
        elif "way" in args:
            _element(state, args["way"], "way")
            if "fraction" in args and not (_is_number(args["fraction"]) and 0 < args["fraction"] < 1):
                raise _Refuse("BAD_VALUE", what=words.BAD_FRACTION.format(value=given_text(args["fraction"])))
        else:
            x, y = _point(state, args["point"])
            nearest_node(state, x, y)
        return
    if op == "add":
        if state.added >= p.max_added:
            raise _Refuse("TOO_MANY", most=p.max_added, count=state.added)
        if "facts" in args:
            _facts(args["facts"], p)
            if "known" not in args:
                raise _Refuse("BAD_VALUE", what=words.FACTS_UNKNOWN)
        elif "known" in args:
            raise _Refuse("BAD_VALUE", what=words.KNOWN_NO_FACTS)
        if "name" in args:
            _text(args["name"], words.TEXT_NAME, p.name_max_chars)
        if "node" in args:
            where = args["node"]
            if where == "here":
                if state.located is None:
                    raise _Refuse("NO_POSITION", what=words.NO_POSITION_ADD_HERE)
                if state.located.position.node is None:
                    raise _Refuse("NOT_BUILT", what=words.NOT_BUILT_NODE_ON_WAY)
                _element(state, state.located.position.node, "node")
            else:
                _point(state, where)
        elif "way" in args:
            ends = args["way"]
            if not (isinstance(ends, list) and len(ends) == 2):
                raise _Refuse("BAD_VALUE", what=words.BAD_WAY_ENDS.format(value=given_text(ends)))
            for end in ends:
                _element(state, end, "node")
            if ends[0] == ends[1]:
                raise _Refuse("SAME_NODE", node=ends[0])
        else:
            members = args["region"]
            if not (isinstance(members, list) and members and len(set(map(repr, members))) == len(members)):
                raise _Refuse("BAD_VALUE", what=words.BAD_MEMBERS.format(value=given_text(members)))
            for member in members:
                _element(state, member, "node", "way")
        return
    if op == "move":
        _element(state, args["node"], "node")
        _point(state, args["point"])
        return
    if op == "set":
        element = _element(state, args["on"], "node", "way", "region")
        name = _fact_name(args["name"])
        value = _fact_value(args["value"], p, null=True)
        if value is not None and "known" not in args:
            raise _Refuse("BAD_VALUE", what=words.FACT_UNKNOWN)
        _fact_count(state, element, name, value)
        return
    if op == "judge":
        _element(state, args["on"], "node", "way", "region")
        if not (isinstance(args["for_me"], str) and args["for_me"] in VERDICTS):
            raise _Refuse("BAD_VALUE", what=words.BAD_VERDICT.format(value=given_text(args["for_me"])))
        return
    if op == "retire":
        element = _element(state, args["on"], "node", "way", "region", live=False)
        own = {"node": state.nodes, "way": state.ways, "region": state.regions}[state.kind_of(element)][element].retired
        if "back" in args:
            if args["back"] is not True:
                raise _Refuse("BAD_VALUE", what=words.BAD_BACK.format(value=given_text(args["back"])))
            if own is None:
                raise _Refuse("NOT_RETIRED", id=element)
            if state.kind_of(element) == "way":
                for end in (state.ways[element].u, state.ways[element].v):
                    if state.nodes[end].retired is not None:
                        raise _Refuse("END_RETIRED", id=element, node=end)
        elif own is not None:
            raise _Refuse("ALREADY_RETIRED", id=element, stop=own[1])
        return
    if op == "rule":
        given = args.get("avoid", args.get("drop"))
        if not (isinstance(given, Mapping) and len(given) == 1):
            raise _Refuse("BAD_VALUE", what=words.BAD_RULE.format(value=given_text(given)))
        (name, value), = given.items()
        _fact_name(name)
        _fact_value(value, p, null=False)
        key = (name, canonical_json(value))
        if "avoid" in args and key in state.rules:
            raise _Refuse("RULE_EXISTS", fact=_fact_words(name, value), stop=state.rules[key].stop)
        if "drop" in args and key not in state.rules:
            raise _Refuse("NO_SUCH_RULE", fact=_fact_words(name, value))
        return
    if op == "moved":
        if not (_is_number(args["turn_deg"]) or args["turn_deg"] is None):
            raise _Refuse("BAD_VALUE", what=words.BAD_TURN.format(value=given_text(args["turn_deg"])))
        walked = args["walked_m"]
        if not ((_is_number(walked) and walked >= 0) or walked is None):
            raise _Refuse("BAD_VALUE", what=words.BAD_WALKED.format(value=given_text(walked)))
        return
    # ask
    if state.located is None:
        raise _Refuse("NO_POSITION", what=words.NO_POSITION_QUESTION)
    position = state.located.position
    held = position.node if position.node is not None else position.way
    if not state.live(held):
        raise _Refuse("POSITION_RETIRED", position=_position_words(position))
    if "here" in args:
        if args["here"] is not True:
            raise _Refuse("BAD_VALUE", what=words.BAD_HERE.format(value=given_text(args["here"])))
        return
    goal = args["way_to"]
    if not isinstance(goal, str) or _breaks(goal):       # a goal with a line break names no place, whatever it folds to
        raise _Refuse("UNKNOWN_GOAL", goal=given_text(goal))
    try:
        nodes = state.goal_nodes(goal)
    except KeyError:
        raise _Refuse("UNKNOWN_GOAL", goal=given_text(goal)) from None
    if not any(state.live(n) for n in nodes):
        raise _Refuse("GOAL_RETIRED", goal=state.goal_name(goal))      # the map's own name, never the model's text


def _fact_words(name: str, value: Any) -> str:
    from .working_graph_text import value_text
    return words.FACT.format(name=name, value=value_text(value))


def _position_words(position: Position) -> str:
    from .working_graph_text import position_text
    return position_text(position)


# ----- advancing the state ------------------------------------------------------------------------------------------

def _next_id(state: State, prefix: str, taken: Mapping) -> str:
    k = 1
    while f"{prefix}{k}" in state.seed_ids or f"{prefix}{k}" in taken:
        k += 1
    return f"{prefix}{k}"


def _set_fact(state: State, element: str, fact: Fact) -> Fact | None:
    """Add a statement of a fact; return the one that counted on the element itself before it (or None)."""
    history = state.facts.setdefault(element, {}).get(fact.name, ())
    state.facts[element][fact.name] = history + (fact,)
    return history[-1] if history else None


def _advance(state: State, entry: Entry) -> dict:
    """Apply one entry ``_check`` accepted to ``state`` (a copy the caller owns); return what the answer needs."""
    args, op, seq, stop = entry.args, entry.op, entry.seq, entry.stop
    p = state.parameters
    state.last_seq, state.last_stop = seq, stop
    if op == "at":
        half = by_point = None
        if "node" in args:
            position = Position(node=args["node"])
        elif "way" in args:
            half = "fraction" not in args
            fraction = round_half_up(float(Decimal(p.default_fraction)) if half else args["fraction"], p.fraction_step)
            position = _on_way(state, args["way"], fraction)
        else:
            by_point = args["point"]
            position = locate(state, *args["point"])
        point = None if by_point is None else (float(by_point[0]), float(by_point[1]))
        state.located = Located(position, seq, stop, point=point)
        # the point's distance from where it was put, as it stood at this statement (the answer is the state's then)
        return {"op": op, "position": position, "half": half, "point": by_point, "away": state.point_away(state.located)}
    if op == "moved":
        if state.located is not None:
            state.located = replace(state.located, walked=state.located.walked + (
                None if args["walked_m"] is None else float(args["walked_m"]),))
        return {"op": op, "turn": args["turn_deg"], "walked": args["walked_m"]}
    if op == "add":
        known, why = args.get("known"), args.get("why")
        facts = args.get("facts", {})
        state.added += 1
        if "region" in args:
            rid = _next_id(state, "g", state.regions)
            members = tuple(args["region"])
            state.regions[rid] = Region(rid, args["name"], members)
            for member in members:
                state.member_of[member] = state.member_of.get(member, ()) + (rid,)
            element, extra = rid, {"members": members, "name": args["name"]}
        else:
            xid = _next_id(state, "x", {**state.nodes, **state.ways})
            if "node" in args:
                if args["node"] == "here":
                    x, y = state.nodes[state.located.position.node].pixel
                else:
                    x, y = float(args["node"][0]), float(args["node"][1])
                width, height = state.base.picture
                state.nodes[xid] = Node(xid, "added", args.get("name"), (x / width, y / height), (x, y), ((x, y, seq),))
                joins: tuple[str, ...] = ()
                if "name" in args:
                    try:
                        joins = tuple(n for n in resolve_place(state.places, args["name"]) if state.live(n))
                    except KeyError:
                        pass
                    state.places[args["name"]] = state.places.get(args["name"], ()) + (xid,)
                element, extra = xid, {"point": (x, y), "name": args.get("name"), "joins": joins}
            else:
                u, v = args["way"]
                notes = _way_notes(state, u, v)
                state.ways[xid] = Way(xid, "added", u, v)
                element, extra = xid, {"u": u, "v": v, "notes": notes}
        for name, value in facts.items():
            _set_fact(state, element, Fact(name, value, known, why, "agent", seq, stop))
        return {"op": op, "kind": "region" if "region" in args else "node" if "node" in args else "way",
                "id": element, "facts": facts, "known": known, **extra}
    if op == "move":
        node = state.nodes[args["node"]]
        x, y = float(args["point"][0]), float(args["point"][1])
        width, height = state.base.picture
        state.nodes[node.id] = replace(node, frac=(x / width, y / height), pixel=(x, y),
                                       points=node.points + ((x, y, seq),))
        return {"op": op, "node": node.id, "point": (x, y), "was": node.pixel}
    if op == "set":
        element = args["on"]
        fact = Fact(args["name"], args["value"], args.get("known"), args.get("why"), "agent", seq, stop)
        before = _set_fact(state, element, fact)
        earlier = None
        if before is not None and before.value is not None and canonical_json(before.value) != canonical_json(
                fact.value):
            earlier = before
        own = ()
        if state.kind_of(element) == "region":
            own = tuple(m for m in state.regions[element].members if (f := state.own_fact(m, fact.name)) is not None
                        and f.value is not None)
        return {"op": op, "on": element, "fact": fact, "earlier": earlier, "own": own}
    if op == "judge":
        element = args["on"]
        before = state.judgments.get(element, ())
        judgment = Judgment(args["for_me"], args.get("why"), seq, stop)
        state.judgments[element] = before + (judgment,)
        earlier = before[-1] if before and before[-1].verdict != judgment.verdict else None
        lifted = still = ()
        if state.kind_of(element) != "region":
            if judgment.verdict == "yes":
                lifted = state.out_reasons(element, own=False)       # what its own yes lifts, at this statement
            elif judgment.verdict == "unknown":
                still = state.out_reasons(element)                  # what still takes it out, at this statement
        return {"op": op, "on": element, "judgment": judgment, "earlier": earlier, "lifted": lifted, "still": still}
    if op == "retire":
        element = args["on"]
        kind = state.kind_of(element)
        table = {"node": state.nodes, "way": state.ways, "region": state.regions}[kind]
        back = "back" in args
        with_ways = ()
        if kind == "node":
            with_ways = tuple(w for w, way in state.ways.items() if element in (way.u, way.v) and way.retired is None
                              and state.nodes[way.v if way.u == element else way.u].retired is None)
        table[element] = replace(table[element], retired=None if back else (seq, stop))
        here = state.located is not None and element in (state.located.position.node, state.located.position.way)
        return {"op": op, "on": element, "back": back, "why": args.get("why"), "with_ways": with_ways,
                "was_position": here}
    # rule
    if "avoid" in args:
        (name, value), = args["avoid"].items()
        rule = Rule(name, value, args.get("why"), seq, stop)
        state.rules[rule.key] = rule
        state.rule_log = state.rule_log + ((rule, None),)
        return {"op": op, "rule": rule, "drop": False}
    (name, value), = args["drop"].items()
    rule = state.rules.pop((name, canonical_json(value)))
    state.rule_log = tuple((r, seq if r is rule and d is None else d) for r, d in state.rule_log)
    return {"op": op, "rule": rule, "drop": True}


def _way_notes(state: State, u: str, v: str) -> tuple[tuple, ...]:
    """The notes an added way between ``u`` and ``v`` is accepted with (module docstring, "Elements"): longer than the
    seed's longest drawn way; joined before only by a way ``long_way_factor`` times as long (drawn), or not at all."""
    straight = State._drawn(state.nodes[u].pixel, state.nodes[v].pixel)
    notes = []
    if straight > state.seed_longest_px:
        notes.append(("longer",))
    adjacency = state.adjacency()
    drawn = {w: state.length_px(w) for w in state.live_ways()}
    found = cheapest_path(adjacency, drawn, u, frozenset({v}), set(), set())
    if found is None:
        notes.append(("unjoined",))
    elif straight > 0:
        before = sum(drawn[w] for w in found[1])
        if before > state.parameters.long_way_factor * straight:
            notes.append(("detour", round_half_up(before / straight, "0.1")))
    return tuple(notes)


# ----- the questions ------------------------------------------------------------------------------------------------

_START, _TO_U, _TO_V = object(), object(), object()     # a start on a way: a node and two part ways no id can name


@dataclass(frozen=True)
class WayOut:
    """One way out of the stated position (``here``): the way, the node it leads to, its direction on the picture in
    degrees clockwise from up (None: the two points are one), its drawn length (the part toward that end from a point
    on a way), its metres (the seed's scale bar, the part of it), the facts that count for it, and why it and the
    node are out (empty: not out). ``along``: the way the stated position is on."""
    way: str
    node: str
    direction: float | None
    length_px: float
    metres: float | None
    facts: tuple[tuple[Fact, str | None], ...]
    out: tuple[Out, ...]
    node_out: tuple[Out, ...]
    along: bool = False


@dataclass(frozen=True)
class Here:
    located: Located
    out: tuple[Out, ...]
    ways: tuple[WayOut, ...]
    now: int


@dataclass(frozen=True)
class Leg:
    """From a point on a way that is taken out: the way on from one of its ends. ``end``, the ``share`` of the taken-out
    way walked to it, then ``nodes`` and ``ways`` from that end (``found``); or none: ``end_out`` the reasons the end
    itself is out, or nothing when no way on from it keeps the agent's judgments and rules."""
    end: str
    share: float
    found: bool
    nodes: tuple[str, ...] = ()
    ways: tuple[str, ...] = ()
    end_out: tuple[Out, ...] = ()
    unsure: tuple[str, ...] = ()


@dataclass(frozen=True)
class WayTo:
    """The answer to ``way_to``: ``found`` (``nodes`` and the whole ``ways`` between them, from the end a start on a way
    leaves by; ``start_way`` that way), or not, with ``taken``: the elements taken out on the cheapest way over the
    graph with nothing taken out (``connected`` False when the graph holds none). From a point on a way that is taken
    out (``start_way_out``), ``legs``: one per end, each its own way on. ``unsure``: the ways the map draws unsurely
    that the found way goes round only because of the reader's doubt. ``located``: the stated position it runs from,
    with the walks reported since."""
    goal: str
    found: bool
    nodes: tuple[str, ...] = ()
    ways: tuple[str, ...] = ()
    start_way: str | None = None
    start_way_out: tuple[Out, ...] = ()
    start_out: tuple[Out, ...] = ()
    goal_out: tuple[Out, ...] = ()
    taken: tuple[tuple[str, tuple[Out, ...]], ...] = ()
    connected: bool = True
    now: int = 0
    legs: tuple[Leg, ...] = ()
    unsure: tuple[str, ...] = ()
    located: Located | None = None


def _direction(a: tuple[float, float], b: tuple[float, float]) -> float | None:
    if a == b:
        return None
    return math.degrees(math.atan2(b[0] - a[0], -(b[1] - a[1]))) % 360.0


def here(state: State, now: int) -> Here:
    position = state.located.position
    out = state.out_reasons(position.node or position.way)
    ways = []
    if position.node is not None:
        origin = state.nodes[position.node].pixel
        for other, wid in state.adjacency()[position.node]:
            metres = state.metres(wid)
            ways.append(WayOut(wid, other, _direction(origin, state.nodes[other].pixel), state.length_px(wid), metres,
                               tuple(state.counting_facts(wid).values()), state.out_reasons(wid),
                               state.out_reasons(other)))
    else:
        w = state.ways[position.way]
        origin = state.point_of(position)
        whole, metres = state.length_px(w.id), state.metres(w.id)
        facts, way_out = tuple(state.counting_facts(w.id).values()), state.out_reasons(w.id)
        for end, share in ((w.u, position.fraction), (w.v, 1.0 - position.fraction)):
            ways.append(WayOut(w.id, end, _direction(origin, state.nodes[end].pixel), share * whole,
                               None if metres is None else share * metres, facts, way_out, state.out_reasons(end),
                               along=True))
    return Here(state.located, out, tuple(ways), now)


def _search(state: State, adjacency: Mapping, source: Any, goals: frozenset, banned_nodes: set, banned_edges: set,
            *, doubt: bool = True):
    """``topo.cheapest_path`` over the live graph from ``source`` (a node, or ``_START`` on the stated way), at the
    cost with or without the reader's doubt; (nodes, ways) with the start's part ways left out, or None."""
    cost: dict[Any, float] = {w: state.cost(w, doubt=doubt) for w in state.live_ways()}
    if source is _START:
        position = state.located.position
        whole = cost[position.way]
        cost[_TO_U], cost[_TO_V] = position.fraction * whole, (1.0 - position.fraction) * whole
    found = cheapest_path(adjacency, cost, source, goals, banned_nodes, banned_edges)
    if found is None:
        return None
    nodes, edges = found
    if source is _START:
        nodes, edges = nodes[1:], edges[1:]
    return tuple(nodes), tuple(edges)


def _unsure(state: State, adjacency: Mapping, source: Any, goals: frozenset, banned_nodes: set, banned_edges: set,
            found: tuple) -> tuple[str, ...]:
    """The ways the map draws unsurely that the way found goes round only because of the reader's doubt: those on the
    way the same search finds without the doubt, when that way differs."""
    if not any(state.doubted(w) for w in state.live_ways()):
        return ()
    free = _search(state, adjacency, source, goals, banned_nodes, banned_edges, doubt=False)
    if free is None or free == found:
        return ()
    return tuple(w for w in free[1] if state.doubted(w))


def way_to(state: State, goal: str, now: int) -> WayTo:
    """The cheapest way from the stated position to ``goal`` over the graph as it stands (module docstring). From a
    point on a way that is taken out it does not choose between the way's ends: it gives the way on from each end
    that is itself not taken out (``legs``)."""
    located = state.located
    position = located.position
    goals = frozenset(n for n in state.goal_nodes(goal) if state.live(n))
    goal = state.goal_name(goal)                         # the answer names the place by the map's own name
    out = state.taken_out()
    adjacency = state.adjacency()
    banned_edges = {w for w in out if w in state.ways}
    start_node, start_way = position.node, position.way
    banned_nodes = {n for n in out if n in state.nodes} - set(goals) - {start_node}
    start_way_out = out.get(start_way, ()) if start_way else ()
    if start_way is not None:
        w = state.ways[start_way]
        adjacency[_START] = [(w.u, _TO_U), (w.v, _TO_V)]
        banned_edges.add(start_way)                  # never walked whole from a point on it
    if start_way_out:
        legs = []
        for end, share in ((w.u, position.fraction), (w.v, 1.0 - position.fraction)):
            if end in out and end not in goals:
                legs.append(Leg(end, share, False, end_out=out[end]))
                continue
            found = _search(state, adjacency, end, goals, banned_nodes - {end}, banned_edges)
            if found is None:
                legs.append(Leg(end, share, False))
            else:
                unsure = _unsure(state, adjacency, end, goals, banned_nodes - {end}, banned_edges, found)
                legs.append(Leg(end, share, True, found[0], found[1], unsure=unsure))
        if any(leg.found for leg in legs):
            return WayTo(goal, True, start_way=start_way, start_way_out=start_way_out, now=now, legs=tuple(legs),
                         located=located)
    else:
        source = _START if start_way is not None else start_node
        found = _search(state, adjacency, source, goals, banned_nodes, banned_edges)
        if found is not None:
            nodes, ways = found
            return WayTo(goal, True, nodes, ways, start_way, (), state.out_reasons(start_node) if start_node else (),
                         out.get(nodes[-1], ()), now=now,
                         unsure=_unsure(state, adjacency, source, goals, banned_nodes, banned_edges, found),
                         located=located)
    source = _START if start_way is not None else start_node
    free = _search(state, adjacency, source, goals, set(), {start_way} if start_way else set())
    if free is None:
        return WayTo(goal, False, start_way=start_way, start_way_out=start_way_out, connected=False, now=now,
                     located=located)
    taken = []
    for element in _interleaved(*free):
        if element in out and element != start_node and element not in goals:
            taken.append((element, out[element]))
    return WayTo(goal, False, start_way=start_way, start_way_out=start_way_out, taken=tuple(taken), now=now,
                 located=located)


def _interleaved(nodes: Sequence, edges: Sequence) -> list:
    """A path's nodes and ways in walking order, the start's part ways left out."""
    out = []
    for i, node in enumerate(nodes):
        if node is not _START:
            out.append(node)
        if i < len(edges) and edges[i] not in (_TO_U, _TO_V):
            out.append(edges[i])
    return out


def question(state: State, args: Mapping, now: int) -> Here | WayTo:
    return here(state, now) if "here" in args else way_to(state, args["way_to"], now)


# ----- the working graph --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Statement:
    """One statement of a call as it was answered: its place in the call's list (1, 2, ...), its word, and the entry
    logged or the refusal kept; ``effect`` what the answer says of it; ``taken_out`` the elements it took out (with
    why) and ``brought_back`` those it let back in."""
    index: int
    op: Any
    entry: Entry | None
    refusal: Refusal | None
    effect: Mapping | None = None
    taken_out: Mapping[str, tuple[Out, ...]] = field(default_factory=dict)
    brought_back: tuple[str, ...] = ()

    @property
    def accepted(self) -> bool:
        return self.entry is not None


@dataclass(frozen=True)
class Called:
    """What ``WorkingGraph.call`` gives: the graph after it, each statement as answered, the question's entry or
    refusal and its result, and the whole answer's text (``working_graph_text.call_text``)."""
    graph: "WorkingGraph"
    statements: tuple[Statement, ...]
    question: Entry | None
    question_refusal: Refusal | None
    result: Here | WayTo | None
    text: str

    @property
    def state(self) -> State:
        return self.graph.state


@dataclass(frozen=True)
class WorkingGraph:
    """A seed, its log and its refusal log, and the state they give (immutable: ``call`` returns a new one)."""
    base: Base
    entries: tuple[Entry, ...]
    refusals: tuple[Refusal, ...]
    state: State = field(compare=False, repr=False)
    # A graph read from a log (``read_log``): True when each question's kept answer was re-derived and compared, False
    # when the log was written under other words and its answers were kept as written (the chain holds them).
    answers_rederived: bool = field(default=True, compare=False)

    @classmethod
    def start(cls, base: Base, parameters: Parameters | None = None) -> "WorkingGraph":
        """The graph of a seed and no statement, under ``parameters`` (default: ``default_parameters()``)."""
        return cls(base, (), (), State(base, parameters or default_parameters()))

    @property
    def parameters(self) -> Parameters:
        return self.state.parameters

    def call(self, statements: Sequence[Mapping], ask: Mapping | None = None, *, stop: int, ref: str,
             writer: str = "agent") -> Called:
        """Apply ``statements`` in order, each a one-word mapping ``{word: args}``, each accepted or refused on its own,
        then answer ``ask`` (``{"here": true}`` or ``{"way_to": goal}``) when given; all with one ``stop`` and ``ref``.
        An accepted statement or question is logged with the next sequence number; a refused one changes nothing and
        is kept in the refusal log with its code and reason."""
        from . import working_graph_text as text
        if not isinstance(statements, (list, tuple)):
            raise WorkingGraphError("CALL", words.CALL_NOT_LIST.format(given=type_text(statements)))
        state = self.state.copy()
        entries, refusals, answered = list(self.entries), list(self.refusals), []
        for index, statement in enumerate(statements, start=1):
            op = args = None
            try:
                if not (isinstance(statement, Mapping) and len(statement) == 1):
                    raise _Refuse("SHAPE", given=given_text(_thawed(statement)))
                (op, args), = statement.items()
                if op == "ask":                              # a question is the call's ask, never a statement
                    raise _Refuse("UNKNOWN_OP", op=op)
                _check(state, writer, op, args, stop, ref)
                canonical = canonical_json(_thawed(args))
                canonical_line({"args": canonical, "ref": ref})
            except _Refuse as refused:
                refusal = Refusal.of(state.last_seq, stop, ref, writer, op, args, refused.code, refused.reason)
                refusals.append(refusal)
                answered.append(Statement(index, op, None, refusal))
                continue
            except (ValueError, RecursionError):        # canonical JSON of what was accepted: never the exception's words
                refusal = Refusal.of(state.last_seq, stop, ref, writer, op, args, "BAD_VALUE", _not_plain(args))
                refusals.append(refusal)
                answered.append(Statement(index, op, None, refusal))
                continue
            before = state.taken_out()
            entry = Entry(state.last_seq + 1, stop, ref, writer, op, canonical)
            effect = _advance(state, entry)
            after = state.taken_out()
            entries.append(entry)
            answered.append(Statement(index, op, entry, None, effect,
                                      {k: v for k, v in after.items() if k not in before},
                                      tuple(k for k in before if k not in after and state.live(k))))
        q_entry = q_refusal = result = None
        if ask is not None:
            try:
                _check(state, writer, "ask", ask, stop, ref)
                canonical = canonical_json(_thawed(ask))
            except _Refuse as refused:
                q_refusal = Refusal.of(state.last_seq, stop, ref, writer, "ask", ask, refused.code, refused.reason)
                refusals.append(q_refusal)
            else:
                result = question(state, ask, stop)
                q_entry = Entry(state.last_seq + 1, stop, ref, writer, "ask", canonical,
                                text.question_text(state, result))
                state.last_seq, state.last_stop = q_entry.seq, stop
                entries.append(q_entry)
        graph = WorkingGraph(self.base, tuple(entries), tuple(refusals), state)
        answered_t = tuple(answered)
        return Called(graph, answered_t, q_entry, q_refusal, result,
                      text.call_text(state, answered_t, q_entry, q_refusal, stop))


def _not_plain(value: Any) -> str:
    """Why a value the rules accepted cannot be logged, in fixed words: a text UTF-8 cannot hold, a number that is not
    finite, else a value that is not plain JSON."""
    stack, seen = [value], 0
    while stack and seen < 100_000:
        item, seen = stack.pop(), seen + 1
        if isinstance(item, str):
            try:
                item.encode("utf-8")
            except UnicodeEncodeError:
                return words.NOT_UTF8
        elif isinstance(item, float) and not math.isfinite(item):
            return words.NOT_FINITE
        elif isinstance(item, Mapping):
            stack += [*item.keys(), *item.values()]
        elif isinstance(item, (list, tuple)):
            stack += list(item)
    return words.NOT_PLAIN


def replay(base: Base, entries: Sequence[Entry], parameters: Parameters | None = None, *,
           rederive: bool = True) -> State:
    """The state of ``base`` and ``entries`` (``parameters``: default ``default_parameters()``), each entry checked as
    ``call`` checks it, and (``rederive``) a question's kept answer against the answer the graph gives there: a pure
    function. ``LogError`` names the first entry that is out of sequence, refused or whose answer differs. With
    ``rederive`` False a question's answer is kept as written (a log written under other words)."""
    from . import working_graph_text as text
    state = State(base, parameters or default_parameters())
    for index, entry in enumerate(entries, start=1):
        if entry.seq != index:
            raise LogError("LOG_ENTRY", words.LOG_ENTRY.format(
                index=index, line=index + 1, reason=words.LOG_SEQUENCE.format(given=entry.seq, index=index)), index)
        try:
            _check(state, entry.writer, entry.op, entry.args, entry.stop, entry.ref)
        except _Refuse as refused:
            raise LogError(refused.code, words.LOG_ENTRY.format(index=index, line=index + 1, reason=refused.reason),
                           index) from None
        if entry.op == "ask":
            if not isinstance(entry.answer, str):
                raise LogError("LOG_ENTRY", words.LOG_ENTRY.format(
                    index=index, line=index + 1, reason=words.LOG_SHAPE.format(given=entry.to_json())), index)
            if rederive and text.question_text(state, question(state, entry.args, entry.stop)) != entry.answer:
                raise LogError("LOG_ANSWER", words.LOG_ENTRY.format(index=index, line=index + 1,
                                                                    reason=words.LOG_ANSWER), index)
            state.last_seq, state.last_stop = entry.seq, entry.stop
        elif entry.answer is not None:
            raise LogError("LOG_ENTRY", words.LOG_ENTRY.format(
                index=index, line=index + 1, reason=words.LOG_SHAPE.format(given=entry.to_json())), index)
        else:
            _advance(state, entry)
    return state


# ----- the log as bytes ---------------------------------------------------------------------------------------------

def _header(graph: WorkingGraph, schema: str) -> dict:
    from .working_graph_text import words_sha256
    return {"schema": schema, **graph.base.identity, "parameters": graph.parameters.to_json(),
            "words_sha256": words_sha256()}


def _sha256(line: bytes) -> str:
    return hashlib.sha256(line).hexdigest()


def log_bytes(graph: WorkingGraph) -> bytes:
    """The log as canonical JSON lines: the header, then one line per accepted statement and question, each naming
    the sha256 of the line before it (``prev_sha256``; the header's for the first), so an entry dropped, changed or
    moved breaks the chain at the entry after it. What a run's record keeps of a log is its sha256 and its number of
    entries (``read_log``'s ``record_sha256`` and ``record_entries``), which also catch a log cut short or its last
    entry changed."""
    lines = [canonical_line(_header(graph, LOG_SCHEMA))]
    for entry in graph.entries:
        lines.append(canonical_line({**entry.to_json(), "prev_sha256": _sha256(lines[-1])}))
    return b"".join(lines)


def refusals_bytes(graph: WorkingGraph) -> bytes:
    """The refusal log as JSON lines, keys sorted, no spaces, every non-ASCII character escaped (a refused statement
    holds what the model sent, line breaks of any kind included, so no line of it can split): the header, then one line
    per refused statement or question."""
    def line(value: Mapping) -> bytes:
        return (json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=True) + "\n").encode("ascii")
    return b"".join([line(_header(graph, REFUSALS_SCHEMA)), *(line(r.to_json()) for r in graph.refusals)])


_ENTRY_KEYS = {"seq", "stop", "ref", "writer", "op", "args", "prev_sha256"}
READABLE_PARAMETER_VERSIONS = (1,)


def _parameters_of(header: Any) -> Parameters:
    """The parameters a log's header names, read as they were written (a known version, every key, the types)."""
    given = header.get("parameters") if isinstance(header, dict) else None
    ours = default_parameters().to_json()
    problem = None
    if not (isinstance(given, dict) and set(given) == set(ours)):
        problem = words.LOG_PARAMETERS_KEYS.format(given=given_text(sorted(given) if isinstance(given, dict) else given),
                                                   keys=given_text(sorted(ours)))
    elif given["version"] not in READABLE_PARAMETER_VERSIONS or isinstance(given["version"], bool):
        problem = words.LOG_PARAMETERS_VERSION.format(given=given_text(given["version"]),
                                                      versions=given_text(list(READABLE_PARAMETER_VERSIONS)))
    else:
        wrong = [k for k, v in ours.items() if type(given[k]) is not type(v)]
        if wrong:
            problem = words.LOG_PARAMETERS_TYPES.format(names=words.ITEMS_JOIN.join(wrong))
    if problem:
        raise LogError("LOG_PARAMETERS", words.LOG_PARAMETERS.format(why=problem), 0)
    return Parameters(**given)


def read_log(base: Base, data: bytes, *, record_sha256: str | None = None,
             record_entries: int | None = None) -> WorkingGraph:
    """A log written by ``log_bytes``, read back under its own header and replayed on ``base`` (its refusal log is not
    part of it). The parameters are the header's. Under the current words each question's kept answer is re-derived
    and compared; under other words the answers are kept as written and ``answers_rederived`` is False. Given what a
    run's record keeps (``record_sha256``, ``record_entries``), a log that differs from it is refused. Refused with
    the reason (``LogError``): bytes that are not UTF-8 lines each ending in one ``\\n``; a line that is not the
    canonical JSON of its value; a header of another schema or another seed, or parameters that are not a known set;
    an entry that is not {seq, stop, ref, writer, op, args, prev_sha256} (a question's with its answer), that does
    not name the sha256 of the line before it, out of sequence, refused, or a question whose answer differs (named by
    its index)."""
    from .working_graph_text import words_sha256
    if not isinstance(data, bytes):
        raise LogError("LOG_BYTES", words.LOG_BYTES.format(why=words.LOG_NOT_BYTES.format(given=type_text(data))), 0)
    if record_sha256 is not None and _sha256(data) != record_sha256:
        raise LogError("LOG_RECORD", words.LOG_RECORD.format(what=words.LOG_RECORD_SHA256, given=_sha256(data),
                                                             kept=record_sha256), 0)
    if not data:
        raise LogError("LOG_BYTES", words.LOG_BYTES.format(why=words.LOG_EMPTY), 0)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError:
        raise LogError("LOG_BYTES", words.LOG_BYTES.format(why=words.LOG_NOT_UTF8), 0) from None
    if not text.endswith("\n") or "\r" in text:
        raise LogError("LOG_BYTES", words.LOG_BYTES.format(why=words.LOG_NO_NEWLINE), 0)
    raw = [line + "\n" for line in text[:-1].split("\n")]
    values = []
    for number, line in enumerate(raw, start=1):
        try:
            value = strict_json_loads(line[:-1])
            same = canonical_json(value) == line[:-1]
        except (ContractError, ValueError):
            same = False
        if not same:
            raise LogError("LOG_NOT_CANONICAL", words.LOG_NOT_CANONICAL.format(line=number), number - 1)
        values.append(value)
    header, rows = values[0], values[1:]
    if not (isinstance(header, dict) and set(header) == {"schema", "topology_sha256", "picture", "parameters",
                                                         "words_sha256"} and header["schema"] == LOG_SCHEMA):
        raise LogError("LOG_HEADER", words.LOG_HEADER.format(schema=LOG_SCHEMA, given=header), 0)
    if record_entries is not None and len(rows) != record_entries:
        raise LogError("LOG_RECORD", words.LOG_RECORD.format(what=words.LOG_RECORD_ENTRIES, given=len(rows),
                                                             kept=record_entries), 0)
    given = {"topology_sha256": header["topology_sha256"], "picture": header["picture"]}
    picture = header["picture"]
    if not (isinstance(picture, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in picture)) \
            or given != base.identity:
        raise LogError("LOG_OTHER_BASE", words.LOG_OTHER_BASE.format(given=given, base=base.identity), 0)
    parameters = _parameters_of(header)
    rederive = header["words_sha256"] == words_sha256()
    entries = []
    for index, row in enumerate(rows, start=1):
        keys = set(row) if isinstance(row, dict) else set()
        question_row = isinstance(row, dict) and row.get("op") == "ask"
        if not (keys == (_ENTRY_KEYS | {"answer"} if question_row else _ENTRY_KEYS)
                and isinstance(row["seq"], int) and not isinstance(row["seq"], bool)
                and (not question_row or isinstance(row["answer"], str))):
            raise LogError("LOG_ENTRY", words.LOG_ENTRY.format(
                index=index, line=index + 1, reason=words.LOG_SHAPE.format(given=row)), index)
        if row["prev_sha256"] != _sha256(raw[index - 1].encode("utf-8")):
            raise LogError("LOG_CHAIN", words.LOG_ENTRY.format(index=index, line=index + 1, reason=words.LOG_CHAIN),
                           index)
        entries.append(Entry(row["seq"], row["stop"], row["ref"], row["writer"], row["op"], canonical_json(row["args"]),
                             row.get("answer")))
    entries = tuple(entries)
    return WorkingGraph(base, entries, (), replay(base, entries, parameters, rederive=rederive), rederive)


__all__ = ["Called", "Entry", "Fact", "Here", "Judgment", "Leg", "Located", "LogError", "Node", "Out", "Parameters",
           "Position", "Region", "Rule", "State", "Statement", "Way", "WayOut", "WayTo", "WorkingGraph",
           "WorkingGraphError", "default_parameters", "here", "locate", "log_bytes", "nearest_node", "question",
           "read_log", "refusals_bytes", "replay", "state_bytes", "way_to"]
