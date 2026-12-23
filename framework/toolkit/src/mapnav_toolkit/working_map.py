"""The working map: an immutable base (a model's one-time reading of a map picture) plus an append-only log of small
typed updates written by the agent or by the harness; the state is a pure function of the two.

Nothing here is sent to a model, offered as a tool or wired into a harness or the runner: a later package offers
the operations and the views (``working_map_text``), each behind its approval flag. **Offering routes to a model in a
main row is not decided: the owner's ruling fw-22 makes routes an ablation only, and the package that offers them
must ask the owner first.**

**The base** (``make_base``, ``load_base``) is a reading's ``topology.json`` bytes, read as the toolkit reads them
(``maps.MapTopology``), named by the sha256 of those bytes, computed here and never taken from the caller (a claimed
sha256 that differs is refused), and by the picture size the map is sent at, (W, H) in pixels: the reading gives positions as fractions of the picture, so no point is placed without it. It keeps every
node, edge, place entry (repeats too, ``TopoTools.place_entries``) and ``map_notes``, and the reader's edge ``status``
(``supported``/``uncertain``: how sure the reader was that the map draws the link) as the reader gave it. Refused with
the reason, never coerced: a reading with a floor on any node (several levels: not built), a one-way edge (not
built), an id the views cannot print bare. The base cannot tell a method's own reading from any other graph in the
same format (an hm3-map-1 wrapper with a claimed level is read too): which reading a run may use is its caller's.

**The operations** (``WorkingMap.apply``), by ids, each with one writer:

| op | writer | args | what |
|---|---|---|---|
| ``at`` | agent | ``{point: [x, y], picture: [W, H]}`` or ``{node}`` | where the agent says it is (``locate``) |
| ``way`` | agent | ``{edge, state}``, state ``open``/``blocked``/``impassable`` | a way's state in the world |
| ``place_seen`` | agent | ``{node, seen}``, seen ``confirmed``/``missing`` | a place seen where the map says, or not there |
| ``remark`` | agent | ``{node, text}`` or ``{edge, text}`` | a short text (``Rules.remark_max_chars``) |
| ``tried`` | harness | ``{edge, outcome: "through"}`` or ``{edge, outcome: "stopped", walked_m}`` | what the step tool reported |
| ``moved`` | harness | ``{turn_deg, walked_m}``, either null | one turn then one walk a step reported |

The harness never writes ``way``: a stopped walk does not say which way was blocked. ``declared_arrival`` is the
entry point for ``declare_arrival``'s node: an ``at`` on that node.

**A number the step did not report** (rules version 2): ``moved`` takes null for ``turn_deg`` (a turn whose degrees
the step's result does not give) or for ``walked_m`` (a walk whose metres it does not give, one cut short by the end of
the trip). After a ``moved`` whose ``walked_m`` is null the distance since the stated position is unknown: the state
offers no candidates, with that reason, until the next ``at``. A null turn only keeps the turn rule from being applied
(a walk whose heading change is not known is never called straight). Under rules version 1 a null is refused, as it
was: a log written under version 1 is read back under version 1 (``read_log``) and replays as it did.

**The consistency rule** (it is not verification): ``place_seen`` is accepted only when the agent's stated position
is that node, and ``way`` only when it is an end of that edge or on it; the stated position is the latest ``at`` by
sequence number, so an ``at`` then a mark in one step count in that order. An agent can always satisfy the rule by
stating a position first: the rule ties each mark to a stated position the evaluation can score later; it does not
prove the agent was there.

**The log** is canonical JSON lines (``log_bytes``, schema ``mapnav.working_map_log/2``): a header naming the base
and the rules it was written under (``Rules``: a rules version and every parameter that changes a state), then one
entry per accepted operation: ``seq`` (1, 2, ...), ``stop`` (the caller's stop index, the harness's stop id; never
lower than the entry before), ``ref`` (``call:<n>`` or ``event:<n>``: the tool call or the event of the run it follows
from), ``writer``, ``op``, ``args`` (the point as given; nothing derived). A log replayed under other rules is refused,
naming the difference. **What the core checks of an entry's origin, and what it does not:** it enforces the writer
label each operation takes and the reference's form; that the reference names a real tool result, and that a harness
entry's numbers are that result's, is checked by the packages that bind the core to a run (the tool entries and the
run records), not here. A refused operation changes nothing; it is kept in a refusal log of
its own (``refusals_bytes``) with its code and reason.

**The state** (``replay``, ``State``) is a pure function of base and log: the position, the visited nodes, each edge's
latest ``way`` and each node's latest ``place_seen`` with the entry that set it, the latest remark per target, the
latest try per edge, the candidates, the frontier (unvisited neighbours of visited nodes). A later entry supersedes
an earlier one on the same target and nothing is deleted; a repeated identical operation gets its own sequence
number, leaves every value as it was, and the state names the latest entry as the one that set it.

**Rounding** (``round_half_up``: half away from zero, on the decimal text of the value, never Python's ``round``):
fractions along an edge to ``FRACTION_STEP``, pixels to whole pixels, metres to ``METRE_STEP``, degrees to whole
degrees. The point an ``at`` gives is logged exactly as given.

**Candidates** (``candidates``) and **routes** (``state_routes``) over the state: their docstrings. The turn rule of
the candidates is a switch, off by default (``TURN_RULE``): candidates are by distance alone until the rule has been
measured against true positions.
"""
from __future__ import annotations

from dataclasses import dataclass, field, replace
from decimal import ROUND_HALF_UP, Decimal
import hashlib
import json
import math
from pathlib import Path
import re
from types import MappingProxyType
from typing import Any, Mapping, Sequence

from . import working_map_words as words
from .contracts import ContractError, strict_json_loads
from .maps import MapTopology
from .records import canonical_json, canonical_line
from .routes import RouteAlternative, alternatives
from .topo import EdgePoint, TopoTools, resolve_place, shortest_tree

LOG_SCHEMA = "mapnav.working_map_log/2"
REFUSALS_SCHEMA = "mapnav.working_map_refusals/2"
STATE_SCHEMA = "mapnav.working_map_state/2"
RULES_VERSION = 2                # the rules' code: bumped when a rule changes what a log's state is
# Version 2 (W2b): ``moved`` takes null for a number the step did not report (module docstring). A log written under
# an older version that differs in nothing else is replayed under its own version (``read_log``).
READABLE_RULES_VERSIONS = (1, 2)

# ----- defaults (docs/DECISIONS.md, "Pending review": each is the owner's to set) ----------------------------------
# A point within this many pixels of a node (the boundary included) is that node: 1% of the longest side Claude is sent
# (1568 px), and half the 5th percentile of drawn edge length over the 41 cached readings at that size (33 px). Past
# it, a point is on an edge only when that edge is nearer than the nearest node.
NODE_RADIUS_PX = 16
FRACTION_STEP = "0.05"           # a position along an edge, in twentieths
METRE_STEP = "0.1"               # metres shown and compared, to a tenth
DEGREE_STEP = "1"                # degrees shown, whole
# Candidates: a node is consistent when its drawn distance from the stated position is within this share of the
# walked distance (both ways), since a hand-drawn map's metres are drawn lengths and a walk slides along walls.
CANDIDATE_TOLERANCE = 0.5
MAX_CANDIDATES = 8               # candidates kept, the most consistent first
# The turn rule: a switch, off until it has been measured against true positions (a later package). When on, a net
# heading change no larger than STRAIGHT_TURN_DEG since walking began is a straight walk, which rules out a way that
# bends more than BEND_DEG at a node, unless that would leave no candidate.
TURN_RULE = False
STRAIGHT_TURN_DEG = 30.0
BEND_DEG = 60.0
REMARK_MAX_CHARS = 200           # (the registry's ``note`` tool, 1,000 characters, is another thing)
# A reference: the tool call or the event of the run an entry follows from, by its number in the run.
REF_PATTERN = re.compile(r"(?:call|event):(?:0|[1-9][0-9]*)")

WRITERS = ("agent", "harness")
WRITER_OF = MappingProxyType({"at": "agent", "way": "agent", "place_seen": "agent", "remark": "agent",
                              "tried": "harness", "moved": "harness"})
WAY_STATES = ("open", "blocked", "impassable")
BANNED_WAYS = frozenset({"blocked", "impassable"})
SEEN = ("confirmed", "missing")
OUTCOMES = ("through", "stopped")
ID_PATTERN = re.compile(r"[A-Za-z0-9_.-]+")
SHA256_PATTERN = re.compile(r"[0-9a-f]{64}")


class WorkingMapError(ContractError):
    """A base, a log or a route request refused: ``code`` (stable) and ``reason`` (``working_map_words``)."""

    def __init__(self, code: str, reason: str):
        super().__init__(reason)
        self.code, self.reason = code, reason


class LogError(WorkingMapError):
    """A log refused when it is read back or replayed: ``index`` is the entry (1, 2, ...; 0: the header)."""

    def __init__(self, code: str, reason: str, index: int):
        super().__init__(code, reason)
        self.index = index


# ----- numbers ------------------------------------------------------------------------------------------------------

def round_half_up(value: float, step: str) -> float:
    """``value`` to the nearest multiple of ``step`` (a decimal text: "0.05", "1"), half away from zero, computed
    on the shortest decimal text of the float (``repr``), so 0.125 to "0.05" is 0.15 and 2.5 to "1" is 3.0."""
    unit = Decimal(step)
    return float((Decimal(repr(float(value))) / unit).quantize(Decimal(1), rounding=ROUND_HALF_UP) * unit)


def whole_px(value: float) -> int:
    """A pixel value as a whole pixel, half away from zero."""
    return int(round_half_up(value, "1"))


def _is_number(value: Any) -> bool:
    """A finite number that is not a bool; an integer too large for a float is not one (no OverflowError)."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        return False


def number_text(value: float) -> str:
    """A rounded number as the views and the state write it: no exponent, no trailing zeros, no "-0"."""
    text = format(Decimal(repr(float(value))).normalize(), "f")
    return "0" if text in ("-0", "0") else text


# ----- the rules a log is written under ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Rules:
    """Every parameter that changes a state, and the rules' version: a log's header names them, its state names them,
    and a log is replayed only under the rules it was written under (``read_log``)."""
    node_radius_px: int
    fraction_step: str
    candidate_tolerance: float
    turn_rule: bool
    straight_turn_deg: float
    bend_deg: float
    max_candidates: int
    remark_max_chars: int
    version: int = RULES_VERSION

    def to_json(self) -> dict:
        return {"version": self.version, "node_radius_px": self.node_radius_px, "fraction_step": self.fraction_step,
                "candidate_tolerance": self.candidate_tolerance, "turn_rule": self.turn_rule,
                "straight_turn_deg": self.straight_turn_deg, "bend_deg": self.bend_deg,
                "max_candidates": self.max_candidates, "remark_max_chars": self.remark_max_chars}


def default_rules(**changes: Any) -> Rules:
    """The module's defaults (read when called), with ``changes`` (``turn_rule=True``, say)."""
    rules = {"node_radius_px": NODE_RADIUS_PX, "fraction_step": FRACTION_STEP,
             "candidate_tolerance": CANDIDATE_TOLERANCE, "turn_rule": TURN_RULE, "straight_turn_deg": STRAIGHT_TURN_DEG,
             "bend_deg": BEND_DEG, "max_candidates": MAX_CANDIDATES, "remark_max_chars": REMARK_MAX_CHARS}
    unknown = set(changes) - set(rules)
    if unknown:
        raise TypeError(f"no such rule: {', '.join(sorted(unknown))}")
    return Rules(**{**rules, **changes})


# ----- the base -----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Base:
    """One reading as a working map's base (module docstring). ``tools``: the reading's ``TopoTools`` on the
    picture's size (route costs in drawn pixels plus the reader's uncertainty penalty)."""
    topology: MapTopology
    topology_sha256: str
    picture: tuple[int, int]
    tools: TopoTools = field(compare=False, repr=False)

    @property
    def identity(self) -> dict:
        return {"topology_sha256": self.topology_sha256, "picture": list(self.picture)}

    def pixel(self, node: str) -> tuple[float, float]:
        return self.tools.pixel(node)

    def metres(self, edge: str) -> float | None:
        """An edge's length in metres from the map's scale bar, as the reader gave it; None when not in metres."""
        length = self.topology.edges[edge].length
        value = length.get("value")
        return float(value) if length.get("unit") == "m" and _is_number(value) else None

    @property
    def edges_without_metres(self) -> tuple[str, ...]:
        return tuple(eid for eid in self.topology.edges if self.metres(eid) is None)


def make_base(reading: bytes, topology_sha256: str | None, picture: Sequence[int]) -> Base:
    """The base of one reading's ``topology.json`` bytes (module docstring): its identity is the sha256 of those
    bytes, computed here; ``topology_sha256``, when the caller gives one (the sha256 a parse entry records, say), must
    be it. ``WorkingMapError`` with the reason for what is not built."""
    if not isinstance(reading, bytes):
        raise WorkingMapError("BASE_TYPE", words.BASE_TYPE.format(kind=type(reading).__name__))
    computed = hashlib.sha256(reading).hexdigest()
    if topology_sha256 is not None and not (isinstance(topology_sha256, str)
                                            and SHA256_PATTERN.fullmatch(topology_sha256)):
        raise WorkingMapError("BASE_IDENTITY", words.BASE_IDENTITY.format(value=topology_sha256))
    if topology_sha256 is not None and topology_sha256 != computed:
        raise WorkingMapError("BASE_IDENTITY", words.BASE_CLAIM.format(claimed=topology_sha256, computed=computed))
    try:
        topology = MapTopology.from_dict(strict_json_loads(reading.decode("utf-8")))
    except UnicodeDecodeError as exc:
        raise WorkingMapError("BASE_TYPE", words.BASE_NOT_UTF8.format(why=exc.reason)) from None
    if not (isinstance(picture, (tuple, list)) and len(picture) == 2
            and all(isinstance(v, int) and not isinstance(v, bool) and v > 0 for v in picture)):
        raise WorkingMapError("BASE_PICTURE", words.BASE_PICTURE.format(value=picture))
    for nid, node in topology.nodes.items():
        if not ID_PATTERN.fullmatch(nid):
            raise WorkingMapError("BASE_ID", words.BASE_ID.format(kind="node", value=nid))
        if node.floor is not None:
            raise WorkingMapError("BASE_FLOOR", words.BASE_FLOOR.format(node=nid, floor=node.floor))
    for eid, edge in topology.edges.items():
        if not ID_PATTERN.fullmatch(eid):
            raise WorkingMapError("BASE_ID", words.BASE_ID.format(kind="edge", value=eid))
        if edge.directed:
            raise WorkingMapError("BASE_DIRECTED", words.BASE_DIRECTED.format(edge=eid))
    size = (picture[0], picture[1])
    return Base(topology, computed, size, TopoTools(topology, size))


def load_base(topology_path: str | Path, picture: Sequence[int]) -> Base:
    """The base of a reading's ``topology.json`` (a raw parse, as ``map_parses/<key>/`` holds it, or an hm3-map-1
    wrapper): its identity is the sha256 of the file's bytes (``make_base``)."""
    return make_base(Path(topology_path).read_bytes(), None, picture)


# ----- positions ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Position:
    """A node, or an edge and a fraction along it from its ``u`` (strictly between 0 and 1)."""
    node: str | None = None
    edge: str | None = None
    fraction: float | None = None

    def to_json(self) -> dict:
        return {"node": self.node} if self.node is not None else {"edge": self.edge, "fraction": self.fraction}

    def text(self) -> str:
        return self.node if self.node is not None else f"{self.edge} at {number_text(self.fraction)}"

    def start(self) -> "str | EdgePoint":
        """The position as a route search's start (``topo.EdgePoint`` on an edge)."""
        return self.node if self.node is not None else EdgePoint(self.edge, self.fraction)


def nearest_node(base: Base, x: float, y: float) -> tuple[str, float]:
    """The node nearest the picture point (x, y) and its squared distance in pixels, by the harness's rule (mip_nav's
    ``trip.nearest_node``: the point as fractions of the picture, x / W and y / H, each node's distance as the
    fraction differences times the picture's size, ties by node id), in the same arithmetic, so both name one node."""
    width, height = base.picture
    fx, fy = float(x) / width, float(y) / height
    nodes = base.topology.nodes
    best = min(nodes, key=lambda n: (((nodes[n].fx - fx) * width) ** 2 + ((nodes[n].fy - fy) * height) ** 2, n))
    return best, ((nodes[best].fx - fx) * width) ** 2 + ((nodes[best].fy - fy) * height) ** 2


def locate(base: Base, x: float, y: float, rules: Rules | None = None) -> Position:
    """The position a picture point (pixels) names, under ``rules`` (default: ``default_rules()``): the nearest node
    (``nearest_node``) when it lies within ``node_radius_px``, the boundary included; otherwise the edge of smallest
    perpendicular pixel distance whose projection falls inside the segment (ties by edge id), **only when that edge is
    nearer than the nearest node**, at the projection's fraction from its ``u`` clamped to [0, 1] and rounded to
    ``fraction_step`` (an end's node when that rounds to 0 or 1); otherwise the nearest node."""
    rules = rules or default_rules()
    node, squared = nearest_node(base, x, y)
    if squared <= rules.node_radius_px ** 2:
        return Position(node=node)
    px, py = float(x), float(y)
    best: tuple[float, str, float] | None = None
    for eid in sorted(base.topology.edges):
        edge = base.topology.edges[eid]
        (ux, uy), (vx, vy) = base.pixel(edge.u), base.pixel(edge.v)
        dx, dy = vx - ux, vy - uy
        length2 = dx * dx + dy * dy
        if length2 == 0.0:
            continue                         # two ends drawn on one point: no segment to project on
        t = ((px - ux) * dx + (py - uy) * dy) / length2
        if not 0.0 <= t <= 1.0:
            continue
        distance2 = (px - (ux + t * dx)) ** 2 + (py - (uy + t * dy)) ** 2
        if best is None or distance2 < best[0]:
            best = (distance2, eid, t)
    if best is None or not best[0] < squared:
        return Position(node=node)                  # no edge nearer than the nearest node
    _, eid, t = best
    fraction = round_half_up(min(1.0, max(0.0, t)), rules.fraction_step)
    edge = base.topology.edges[eid]
    if fraction <= 0.0:
        return Position(node=edge.u)
    if fraction >= 1.0:
        return Position(node=edge.v)
    return Position(edge=eid, fraction=fraction)


# ----- the log's entries --------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Entry:
    """One accepted operation (module docstring, "The log"). ``args`` is held as its canonical JSON text."""
    seq: int
    stop: int
    ref: str
    writer: str
    op: str
    args_json: str

    @property
    def args(self) -> dict:
        return json.loads(self.args_json)

    def to_json(self) -> dict:
        return {"seq": self.seq, "stop": self.stop, "ref": self.ref, "writer": self.writer, "op": self.op,
                "args": self.args}


@dataclass(frozen=True)
class Refusal:
    """One refused operation: what was asked, after which accepted entry (``after_seq``), its code and reason. What was
    asked is a frozen copy (``of``): the canonical JSON text of each value that is JSON, else its ``repr``, so a
    caller that changes its arguments afterwards changes nothing here."""
    after_seq: int
    stop: Any
    ref: Any
    writer: Any
    op: Any
    args: Any
    code: str
    reason: str

    @classmethod
    def of(cls, after_seq: int, stop: Any, ref: Any, writer: Any, op: Any, args: Any, code: str,
           reason: str) -> "Refusal":
        frozen = {key: _frozen(value) for key, value in
                  (("stop", stop), ("ref", ref), ("writer", writer), ("op", op), ("args", args))}
        return cls(after_seq, frozen["stop"], frozen["ref"], frozen["writer"], frozen["op"], frozen["args"], code,
                   reason)

    def to_json(self) -> dict:
        out = {"after_seq": self.after_seq, "code": self.code, "reason": self.reason}
        for key in ("stop", "ref", "writer", "op", "args"):
            kind, text = getattr(self, key)
            value = json.loads(text) if kind == "json" else text
            out[key] = {"not_json": value} if key == "args" and kind != "json" else value
        try:
            canonical_line(out)
        except UnicodeEncodeError:                      # a lone surrogate: written escaped, never lost
            out = _utf8_safe(out)
        return out


def _frozen(value: Any) -> tuple[str, str]:
    """A refused operation's value as ("json", its canonical JSON text) or ("repr", its repr)."""
    try:
        if not (_plain_json(value) or isinstance(value, (dict, list))):
            raise ValueError("not JSON")
        return "json", canonical_json(value)
    except (ValueError, RecursionError):
        return "repr", repr(value)


def _utf8_safe(value: Any) -> Any:
    """A JSON value whose texts are all encodable in UTF-8: a text that is not is written with backslash escapes."""
    if isinstance(value, str):
        return value.encode("utf-8", "backslashreplace").decode("utf-8")
    if isinstance(value, dict):
        return {_utf8_safe(k): _utf8_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [_utf8_safe(v) for v in value]
    return value


def _plain_json(value: Any) -> bool:
    return value is None or isinstance(value, (str, bool)) or _is_number(value)


class _Refuse(Exception):
    def __init__(self, code: str, **fill):
        super().__init__(code)
        self.code, self.reason = code, words.REFUSALS[code].format(**fill)


# ----- the state ----------------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Located:
    """The stated position, the ``at`` entry that stated it, and what that entry gave."""
    position: Position
    seq: int
    stop: int


@dataclass(frozen=True)
class Mark:
    """A ``way`` or ``place_seen`` mark: its value, the entry that made it, and the stated position it was made from."""
    target: str
    op: str
    value: str
    seq: int
    stop: int
    ref: str
    position: Position

    def to_json(self) -> dict:
        return {"target": self.target, "op": self.op, "value": self.value, "seq": self.seq, "stop": self.stop,
                "ref": self.ref, "position": self.position.to_json()}


@dataclass(frozen=True)
class Candidate:
    position: Position
    distance_m: float               # drawn metres from the stated position, rounded to METRE_STEP

    def to_json(self) -> dict:
        return {**self.position.to_json(), "distance_m": self.distance_m}


@dataclass(frozen=True)
class Candidates:
    """The candidate positions (``candidates``): at most ``max_candidates``, the most consistent first; ``more``
    counts those past the bound. ``reason`` is never empty when ``items`` is (why there are none), and is also given
    with items when the turn rule was not applied because it would have left none. ``walked_m`` is None when the
    distance since the stated position is unknown (a ``moved`` whose ``walked_m`` is null)."""
    items: tuple[Candidate, ...] = ()
    walked_m: float | None = 0.0
    moves: int = 0
    since_seq: int | None = None
    more: int = 0
    reason: str | None = None

    def to_json(self) -> dict:
        return {"items": [c.to_json() for c in self.items], "walked_m": self.walked_m, "moves": self.moves,
                "since_seq": self.since_seq, "more": self.more, "reason": self.reason}


@dataclass(frozen=True)
class State:
    """The state of a base and a log (module docstring). Mappings are read-only; each value names its entry."""
    identity: Mapping[str, Any]
    last_seq: int
    last_stop: int
    located: Located | None
    visited: Mapping[str, int]                  # node -> the latest at on it, in the order first visited
    ways: Mapping[str, Mark]
    places_seen: Mapping[str, Mark]
    marks: tuple[Mark, ...]                     # every way and place_seen mark, in log order
    remarks: Mapping[str, tuple[str, int]]      # "node:<id>" / "edge:<id>" -> (text, seq), the latest
    tried: Mapping[str, tuple[str, float | None, int]]   # edge -> (outcome, walked_m, seq), the latest
    moves: tuple[tuple[float | None, float | None, int], ...]  # (turn_deg, walked_m, seq) since the stated position;
    #                                                                   None: a number the step did not report
    candidates: Candidates
    frontier: tuple[str, ...]
    rules: Rules
    # The nodes the agent said it was at, in the order it said them, a run of the same node once (an at on an edge is
    # not a node and leaves the run as it was); a return to an earlier node is in it again. Like ``marks``, it is
    # derived from the log and not in ``to_json`` (the visited nodes and the log hold what it says).
    said: tuple[str, ...] = ()

    @property
    def banned_edges(self) -> tuple[str, ...]:
        """The edges a route over the state never walks: those whose latest way is blocked or impassable."""
        return tuple(sorted(e for e, mark in self.ways.items() if mark.value in BANNED_WAYS))

    def to_json(self) -> dict:
        located = None if self.located is None else {**self.located.position.to_json(), "seq": self.located.seq,
                                                     "stop": self.located.stop}
        return {"schema": STATE_SCHEMA, "base": dict(self.identity), "rules": self.rules.to_json(),
                "last_seq": self.last_seq,
                "last_stop": self.last_stop, "position": located,
                "visited": [{"node": n, "seq": s} for n, s in self.visited.items()],
                "ways": {e: m.to_json() for e, m in self.ways.items()},
                "places_seen": {n: m.to_json() for n, m in self.places_seen.items()},
                "remarks": {t: {"text": text, "seq": seq} for t, (text, seq) in self.remarks.items()},
                "tried": {e: {"outcome": o, "walked_m": w, "seq": s} for e, (o, w, s) in self.tried.items()},
                "moves": [{"turn_deg": t, "walked_m": w, "seq": s} for t, w, s in self.moves],
                "candidates": self.candidates.to_json(), "frontier": list(self.frontier),
                "banned_edges": list(self.banned_edges)}


def empty_state(base: Base, rules: Rules | None = None) -> State:
    return State(MappingProxyType(base.identity), 0, 0, None, MappingProxyType({}), MappingProxyType({}),
                 MappingProxyType({}), (), MappingProxyType({}), MappingProxyType({}), (),
                 Candidates(reason=words.NO_CANDIDATES_NO_POSITION), (), rules or default_rules())


def state_bytes(state: State) -> bytes:
    """The state as one canonical JSON line (what "replay gives the same bytes" compares)."""
    return canonical_line(state.to_json())


# ----- checking one operation ---------------------------------------------------------------------------------------

def _shape(op: str, args: Any) -> None:
    shapes = {"at": ({"point", "picture"}, {"node"}), "way": ({"edge", "state"},),
              "place_seen": ({"node", "seen"},), "remark": ({"node", "text"}, {"edge", "text"}),
              "tried": ({"edge", "outcome"}, {"edge", "outcome", "walked_m"}), "moved": ({"turn_deg", "walked_m"},)}
    if not (isinstance(args, Mapping) and all(isinstance(k, str) for k in args) and set(args) in shapes[op]):
        shape = " or ".join("{" + ", ".join(sorted(s)) + "}" for s in shapes[op])
        given = sorted(args) if isinstance(args, Mapping) else type(args).__name__
        raise _Refuse("ARGS", op=op, shape=shape, given=given)


def _known_node(base: Base, node: Any) -> str:
    if not (isinstance(node, str) and node in base.topology.nodes):
        raise _Refuse("UNKNOWN_NODE", node=node)
    return node


def _known_edge(base: Base, edge: Any) -> str:
    if not (isinstance(edge, str) and edge in base.topology.edges):
        raise _Refuse("UNKNOWN_EDGE", edge=edge)
    return edge


def _one_of(value: Any, allowed: Sequence[str], what: str) -> str:
    if not (isinstance(value, str) and value in allowed):
        raise _Refuse("BAD_VALUE", what=f"{what} is one of {', '.join(allowed)}, not {value!r}")
    return value


def _metres(value: Any, what: str, alternative: str = "") -> float:
    if not (_is_number(value) and value >= 0):
        raise _Refuse("BAD_VALUE", what=f"{what} is a number of metres of at least 0{alternative}, not {value!r}")
    return float(value)


def _check(base: Base, state: State, writer: Any, op: Any, args: Any, stop: Any, ref: Any) -> None:
    """Refuse (``_Refuse``) an operation that may not enter the log after ``state``; return when it may."""
    if not (isinstance(op, str) and op in WRITER_OF):
        raise _Refuse("UNKNOWN_OP", op=op)
    if writer != WRITER_OF[op]:
        raise _Refuse("WRITER", op=op, owner=WRITER_OF[op], writer=writer)
    if not (isinstance(stop, int) and not isinstance(stop, bool) and stop >= state.last_stop):
        raise _Refuse("STOP", least=state.last_stop, value=stop)
    if not (isinstance(ref, str) and REF_PATTERN.fullmatch(ref)):
        raise _Refuse("REF", value=ref)
    _shape(op, args)
    if op == "at":
        if "node" in args:
            _known_node(base, args["node"])
            return
        point, picture = args["point"], args["picture"]
        if not (isinstance(picture, list) and len(picture) == 2
                and all(isinstance(v, int) and not isinstance(v, bool) for v in picture)):
            raise _Refuse("BAD_VALUE", what=f"picture is [width, height] in whole pixels, not {picture!r}")
        if tuple(picture) != base.picture:
            raise _Refuse("PICTURE", given=_size_text(picture), picture=_size_text(base.picture))
        if not (isinstance(point, list) and len(point) == 2 and all(_is_number(v) for v in point)):
            raise _Refuse("BAD_VALUE", what=f"point is [x, y], two finite numbers of pixels, not {point!r}")
        if not (0 <= point[0] <= base.picture[0] and 0 <= point[1] <= base.picture[1]):
            raise _Refuse("OUTSIDE", x=point[0], y=point[1], picture=_size_text(base.picture))
        return
    if op == "way":
        edge = _known_edge(base, args["edge"])
        _one_of(args["state"], WAY_STATES, "state")
        if state.located is None:
            raise _Refuse("NO_POSITION", op=op)
        here, ends = state.located.position, base.topology.edges[edge]
        if not (here.edge == edge or here.node in (ends.u, ends.v)):
            raise _Refuse("NOT_AT_EDGE", edge=edge, u=ends.u, v=ends.v, position=here.text())
        return
    if op == "place_seen":
        node = _known_node(base, args["node"])
        _one_of(args["seen"], SEEN, "seen")
        if state.located is None:
            raise _Refuse("NO_POSITION", op=op)
        if state.located.position.node != node:
            raise _Refuse("NOT_AT_NODE", node=node, position=state.located.position.text())
        return
    if op == "remark":
        if "node" in args:
            _known_node(base, args["node"])
        else:
            _known_edge(base, args["edge"])
        text = args["text"]
        if not isinstance(text, str):
            raise _Refuse("BAD_VALUE", what=f"a remark's text is a text, not {type(text).__name__}")
        if not 0 < len(text) <= state.rules.remark_max_chars:
            raise _Refuse("REMARK_LENGTH", most=state.rules.remark_max_chars, count=len(text))
        if not text.strip():
            raise _Refuse("BAD_VALUE", what="a remark's text is more than spaces")
        return
    if op == "tried":
        _known_edge(base, args["edge"])
        outcome = _one_of(args["outcome"], OUTCOMES, "outcome")
        if (outcome == "stopped") != ("walked_m" in args):
            raise _Refuse("BAD_VALUE", what="a stopped try gives walked_m, and only a stopped try")
        if outcome == "stopped":
            _metres(args["walked_m"], "walked_m")
        return
    # moved: a null is a number the step did not report (rules version 2; refused under version 1, as it was)
    unknown = state.rules.version >= 2
    if not (_is_number(args["turn_deg"]) or (unknown and args["turn_deg"] is None)):
        raise _Refuse("BAD_VALUE", what=f"turn_deg is a finite number of degrees{_OR_NULL if unknown else ''}, "
                                        f"not {args['turn_deg']!r}")
    if not (unknown and args["walked_m"] is None):
        _metres(args["walked_m"], "walked_m", _OR_NULL if unknown else "")


_OR_NULL = " or null (not reported)"


def _size_text(size: Sequence[int]) -> str:
    return f"{size[0]} x {size[1]}"


# ----- advancing the state ------------------------------------------------------------------------------------------

def _advance(base: Base, state: State, entry: Entry) -> State:
    """The state after one entry that ``_check`` accepted (the one step of every replay)."""
    args = entry.args
    located, moves = state.located, state.moves
    visited, ways, places = dict(state.visited), dict(state.ways), dict(state.places_seen)
    remarks, tried, marks, said = dict(state.remarks), dict(state.tried), state.marks, state.said
    if entry.op == "at":
        position = Position(node=args["node"]) if "node" in args else locate(base, *args["point"], state.rules)
        located, moves = Located(position, entry.seq, entry.stop), ()
        if position.node is not None:
            visited[position.node] = entry.seq       # a node keeps its place in the visiting order; the latest at names it
            if not said or said[-1] != position.node:
                said = said + (position.node,)
    elif entry.op in ("way", "place_seen"):
        target = args["edge"] if entry.op == "way" else args["node"]
        value = args["state"] if entry.op == "way" else args["seen"]
        mark = Mark(target, entry.op, value, entry.seq, entry.stop, entry.ref, located.position)
        (ways if entry.op == "way" else places)[target] = mark
        marks = marks + (mark,)
    elif entry.op == "remark":
        key = f"node:{args['node']}" if "node" in args else f"edge:{args['edge']}"
        remarks[key] = (args["text"], entry.seq)
    elif entry.op == "tried":
        walked = round_half_up(args["walked_m"], METRE_STEP) if "walked_m" in args else None
        tried[args["edge"]] = (args["outcome"], walked, entry.seq)
    else:
        turn, walked = args["turn_deg"], args["walked_m"]
        moves = moves + ((None if turn is None else float(turn), None if walked is None else float(walked), entry.seq),)
    frontier = _frontier(base, visited)
    out = State(state.identity, entry.seq, entry.stop, located, MappingProxyType(visited), MappingProxyType(ways),
                MappingProxyType(places), marks, MappingProxyType(remarks), MappingProxyType(tried), moves,
                Candidates(), frontier, state.rules, said)
    return _with_candidates(base, out)


def _frontier(base: Base, visited: Mapping[str, int]) -> tuple[str, ...]:
    out = {other for node in visited for other in base.tools.neighbours(node) if other not in visited}
    return tuple(sorted(out))


def _with_candidates(base: Base, state: State) -> State:
    return State(state.identity, state.last_seq, state.last_stop, state.located, state.visited, state.ways,
                 state.places_seen, state.marks, state.remarks, state.tried, state.moves, candidates(base, state),
                 state.frontier, state.rules, state.said)


# ----- candidates ---------------------------------------------------------------------------------------------------

def _bend(a: float, b: float) -> float:
    """The size of the turn from drawn direction a to drawn direction b, in degrees, [0, 180]."""
    turn = abs(a - b) % 360.0
    return min(turn, 360.0 - turn)


def candidates(base: Base, state: State) -> Candidates:
    """The positions consistent with the stated position and the moves the harness logged since (HAM-Nav's pruning,
    from agent-visible inputs only), under the state's rules. With W the metres walked since the stated position:
    - a node is a candidate when its drawn distance from the stated position over ways not banned (the shortest, in
      the reading's metres) lies within ``candidate_tolerance`` of W, both ways: [W (1 - t), W (1 + t)];
    - a point on an edge is a candidate when it lies at exactly W along the shortest way (its fraction rounded to
      ``fraction_step``; an end when that rounds to 0 or 1); on the stated position's own edge, the points W either
      way along it;
    - the turn rule, only when the rules switch it on (``turn_rule``; off by default): when the net heading change
      reported since walking began (the sum of the turns after the first walk, a turn before it being free since
      the reading gives no heading) is at most ``straight_turn_deg``, the walk was straight, and a candidate whose
      shortest way bends by more than ``bend_deg`` at a node (drawn directions on the picture) is dropped; if that
      would drop every candidate, none is dropped and ``reason`` says the rule was not applied;
    - ranked by error (how far the distance is from W), then nodes before edge points, then by id and fraction; at
      most ``max_candidates``, ``more`` counting the rest. An edge point lies at exactly W, so its error is 0 and it
      ranks before every node off W (docs/DECISIONS.md, "Pending review": the alternative gives edge points the
      nodes' tolerance).
    An empty set always carries a reason: no stated position, lengths not all in metres, a walk since the stated
    position whose metres the step did not report (``walked_m`` None: the distance is unknown), or none within the
    tolerance.
    Limits, stated: the walked distance is along the robot's heading and includes sliding along obstacles (a measured
    case: a 20 m walk that moved 27 m along a wall, owner decision O73), and the reading's metres are drawn lengths
    times the scale bar, so they carry every distortion of a hand-drawn map: the tolerance is wide and is the owner's
    to set. A reading whose lengths are not all in metres gets no candidates, with that reason; no stated position,
    none. The shortest way is one route among those the robot may have walked; a robot that went round a loop is
    not followed."""
    if state.located is None:
        return Candidates(reason=words.NO_CANDIDATES_NO_POSITION)
    since = state.located.seq
    if any(w is None for _, w, _ in state.moves):
        return Candidates(walked_m=None, moves=len(state.moves), since_seq=since,
                          reason=words.NO_CANDIDATES_UNKNOWN_DISTANCE)
    walked = sum(w for _, w, _ in state.moves)
    walked_m = round_half_up(walked, METRE_STEP)
    rules = state.rules
    missing = base.edges_without_metres
    if missing:
        return Candidates(walked_m=walked_m, moves=len(state.moves), since_seq=since,
                          reason=words.NO_CANDIDATES_RELATIVE.format(count=len(missing)))
    metres = {eid: base.metres(eid) for eid in base.topology.edges}
    here = state.located.position
    banned = set(state.banned_edges)
    graph = base.tools.search_graph(here.start(), banned, cost=metres)
    distance, parent = shortest_tree(graph.adjacency, graph.cost, graph.source, set(graph.banned_edges))
    low, high = walked * (1 - rules.candidate_tolerance), walked * (1 + rules.candidate_tolerance)
    found: dict[tuple, tuple[float, Position, list]] = {}

    def path_to(node: Any) -> list:
        """The shortest way from the stated position to ``node``: node ids, None first for a point on an edge."""
        nodes = [node]
        while parent.get(nodes[-1]) is not None:
            nodes.append(parent[nodes[-1]][0])
        return [n if isinstance(n, str) else None for n in nodes[::-1]]

    def add(position: Position, d: float, path: list) -> None:
        key = (position.node, position.edge, position.fraction)
        if key not in found or d < found[key][0]:
            found[key] = (d, position, path)

    def on_edge(eid: str, from_node: str, along: float, d: float, path: list) -> None:
        """The point ``along`` metres from ``from_node`` on ``eid``, reached by the way ``path`` (which runs along
        the edge in its last step)."""
        edge = base.topology.edges[eid]
        length = metres[eid]
        if length <= 0.0:
            return
        share = along / length if from_node == edge.u else 1.0 - along / length
        fraction = round_half_up(min(1.0, max(0.0, share)), rules.fraction_step)
        if fraction <= 0.0:
            add(Position(node=edge.u), d, path)
        elif fraction >= 1.0:
            add(Position(node=edge.v), d, path)
        else:
            add(Position(edge=eid, fraction=fraction), d, path)

    for node, d in distance.items():
        if isinstance(node, str) and low <= d <= high:
            add(Position(node=node), d, path_to(node))
    for eid, edge in base.topology.edges.items():
        if eid in banned or eid == here.edge:
            continue
        length = metres[eid]
        for a, b in ((edge.u, edge.v), (edge.v, edge.u)):
            if a not in distance:
                continue
            along = walked - distance[a]
            if 0.0 < along < length and distance[a] + along <= distance.get(b, math.inf) + (length - along):
                on_edge(eid, a, along, walked, path_to(a) + [b])
    if here.edge is not None:
        edge, length = base.topology.edges[here.edge], metres[here.edge]
        at = here.fraction * length
        for along_from_u in (at - walked, at + walked):
            if 0.0 <= along_from_u <= length:
                toward = edge.u if along_from_u < at else edge.v
                on_edge(here.edge, edge.u, along_from_u, walked, [None, toward] if walked > 0 else [None])
    rows = [(abs(d - walked), 0 if position.node is not None else 1, position.node or position.edge,
             position.fraction or 0.0, Candidate(position, round_half_up(d, METRE_STEP)), path)
            for d, position, path in found.values()]
    reason = None if rows else words.NO_CANDIDATES_DISTANCE.format(
        share=number_text(round_half_up(rules.candidate_tolerance * 100, "1")), walked=number_text(walked_m))
    if rows and rules.turn_rule and _walked_straight(state.moves, rules.straight_turn_deg):
        straight = [row for row in rows if not _bends_too_much(base, here, row[5], rules.bend_deg)]
        if straight:
            rows = straight
        else:
            reason = words.TURN_RULE_NOT_APPLIED
    rows.sort(key=lambda row: row[:4])
    items = tuple(row[4] for row in rows[:rules.max_candidates])
    return Candidates(items, walked_m, len(state.moves), since, max(0, len(rows) - rules.max_candidates), reason)


def _walked_straight(moves: Sequence[tuple[float | None, float | None, int]], straight_turn_deg: float) -> bool:
    """Whether the walk was straight: something was walked, and the net heading change since walking began (the sum
    of the turns reported after the first walk, unwrapped: four turns of 90 degrees are 360, not straight) is at
    most ``straight_turn_deg``. A turn not reported (None) after walking began leaves the heading change unknown: not
    straight."""
    begun, net = False, 0.0
    for turn, walked, _ in moves:
        if begun:
            if turn is None:
                return False
            net += turn
        begun = begun or walked > 0              # never None here: an unknown distance has no candidates
    return begun and abs(net) <= straight_turn_deg


def _bends_too_much(base: Base, here: Position, path: list, bend_deg: float) -> bool:
    """Whether the drawn way ``path`` (node ids from the stated position; None is the stated point on its edge) bends
    by more than ``bend_deg`` at a node."""
    points = []
    for step in path:
        if step is not None:
            points.append(base.pixel(step))
        else:
            edge = base.topology.edges[here.edge]
            (ux, uy), (vx, vy) = base.pixel(edge.u), base.pixel(edge.v)
            points.append((ux + here.fraction * (vx - ux), uy + here.fraction * (vy - uy)))
    directions = []
    for (ax, ay), (bx, by) in zip(points, points[1:]):
        if (ax, ay) != (bx, by):
            directions.append(math.degrees(math.atan2(bx - ax, -(by - ay))) % 360.0)
    return any(_bend(a, b) > bend_deg for a, b in zip(directions, directions[1:]))


# ----- the working map ----------------------------------------------------------------------------------------------

@dataclass(frozen=True)
class Outcome:
    """What ``WorkingMap.apply`` gives: the working map after it, and the entry it logged or the refusal it kept."""
    map: "WorkingMap"
    entry: Entry | None
    refusal: Refusal | None

    @property
    def state(self) -> State:
        return self.map.state

    @property
    def accepted(self) -> bool:
        return self.entry is not None


@dataclass(frozen=True)
class WorkingMap:
    """A base, its log and its refusal log, and the state they give (immutable: ``apply`` returns a new one)."""
    base: Base
    entries: tuple[Entry, ...] = ()
    refusals: tuple[Refusal, ...] = ()
    state: State | None = field(default=None, compare=False, repr=False)

    @classmethod
    def start(cls, base: Base, rules: Rules | None = None) -> "WorkingMap":
        """An empty working map of ``base`` under ``rules`` (default: ``default_rules()``)."""
        return cls(base, (), (), empty_state(base, rules))

    @property
    def rules(self) -> Rules:
        return self.state.rules

    def apply(self, writer: str, op: str, args: Mapping[str, Any], *, stop: int, ref: str) -> Outcome:
        """Apply one operation (module docstring): an accepted one is logged with the next sequence number; a refused
        one changes neither the log nor the state and is kept in the refusal log with its code and reason."""
        state = self.state
        try:
            _check(self.base, state, writer, op, args, stop, ref)
            canonical = canonical_json(_thawed(args))
            canonical_line({"args": canonical, "ref": ref})        # every text of it is UTF-8 (no lone surrogate)
        except _Refuse as refused:
            refusal = Refusal.of(state.last_seq, stop, ref, writer, op, args, refused.code, refused.reason)
            return Outcome(WorkingMap(self.base, self.entries, self.refusals + (refusal,), state), None, refusal)
        except ValueError as exc:
            refusal = Refusal.of(state.last_seq, stop, ref, writer, op, args, "BAD_VALUE", str(exc))
            return Outcome(WorkingMap(self.base, self.entries, self.refusals + (refusal,), state), None, refusal)
        entry = Entry(state.last_seq + 1, stop, ref, writer, op, canonical)
        return Outcome(WorkingMap(self.base, self.entries + (entry,), self.refusals, _advance(self.base, state, entry)),
                       entry, None)


def _thawed(value: Any) -> Any:
    if isinstance(value, Mapping):
        return {k: _thawed(v) for k, v in value.items()}
    if isinstance(value, tuple):
        return [_thawed(v) for v in value]
    if isinstance(value, list):
        return [_thawed(v) for v in value]
    return value


def declared_arrival(working_map: WorkingMap, node: str, *, stop: int, ref: str) -> Outcome:
    """``declare_arrival``'s node, when a caller passes one: an agent's ``at`` on that node."""
    return working_map.apply("agent", "at", {"node": node}, stop=stop, ref=ref)


def replay(base: Base, entries: Sequence[Entry], rules: Rules | None = None) -> State:
    """The state of ``base`` and ``entries`` under ``rules`` (default: ``default_rules()``), checked entry by entry
    as ``apply`` checks them: a pure function. ``LogError`` names the first entry that is out of sequence or would be
    refused, with the reason."""
    state = empty_state(base, rules)
    for index, entry in enumerate(entries, start=1):
        if entry.seq != index:
            raise LogError("LOG_ENTRY", words.LOG_ENTRY.format(
                index=index, line=index + 1, reason=words.LOG_SEQUENCE.format(given=entry.seq, index=index)), index)
        try:
            _check(base, state, entry.writer, entry.op, entry.args, entry.stop, entry.ref)
        except _Refuse as refused:
            raise LogError(refused.code, words.LOG_ENTRY.format(index=index, line=index + 1, reason=refused.reason),
                           index) from None
        state = _advance(base, state, entry)
    return state


def marks(state: State) -> tuple[Mark, ...]:
    """Every ``way`` and ``place_seen`` mark in log order, each with the stated position it was made from (the
    evaluation's belief-fidelity input, scored against the world after the run)."""
    return state.marks


# ----- the log as bytes ---------------------------------------------------------------------------------------------

def log_bytes(working_map: WorkingMap) -> bytes:
    """The log as canonical JSON lines: the header {schema, topology_sha256, picture, rules}, then one line per
    entry."""
    header = {"schema": LOG_SCHEMA, **working_map.base.identity, "rules": working_map.rules.to_json()}
    return b"".join([canonical_line(header), *(canonical_line(e.to_json()) for e in working_map.entries)])


def refusals_bytes(working_map: WorkingMap) -> bytes:
    """The refusal log as canonical JSON lines: the header, then one line per refused operation."""
    header = {"schema": REFUSALS_SCHEMA, **working_map.base.identity, "rules": working_map.rules.to_json()}
    return b"".join([canonical_line(header), *(canonical_line(r.to_json()) for r in working_map.refusals)])


def read_log(base: Base, data: bytes, rules: Rules | None = None) -> WorkingMap:
    """A log written by ``log_bytes``, read back and replayed on ``base`` under ``rules`` (default:
    ``default_rules()``; its refusal log is not part of it). A header whose rules differ from ``rules`` in their
    version alone, an older one of ``READABLE_RULES_VERSIONS``, is replayed under that version, so a log written
    under version 1 gives the state it gave and its bytes again. Refused with the reason (``LogError``): bytes that
    are not UTF-8 lines each ending in one ``\\n``; a line that is not the canonical JSON of its value; a header of
    another schema, of another base (sha256 or picture size, the picture two whole numbers) or written under other
    rules (each difference named, the version too when it is not a readable one); an entry that is not {seq, stop,
    ref, writer, op, args}, out of sequence, or refused by the rules (named by its index)."""
    rules = rules or default_rules()
    if not isinstance(data, bytes):
        raise LogError("LOG_BYTES", words.LOG_BYTES.format(why=f"not bytes but {type(data).__name__}"), 0)
    try:
        text = data.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise LogError("LOG_BYTES", words.LOG_BYTES.format(why=f"not UTF-8 ({exc.reason})"), 0) from None
    if not text.endswith("\n") or "\r" in text:
        raise LogError("LOG_BYTES", words.LOG_BYTES.format(why="the last line has no \\n, or a \\r is in it"), 0)
    lines = text[:-1].split("\n")
    values = []
    for number, line in enumerate(lines, start=1):
        try:
            value = strict_json_loads(line)
            same = canonical_json(value) == line
        except (ContractError, ValueError):
            same = False
        if not same:
            raise LogError("LOG_NOT_CANONICAL", words.LOG_NOT_CANONICAL.format(line=number), number - 1)
        values.append(value)
    header, rows = values[0], values[1:]
    if not (isinstance(header, dict) and set(header) == {"schema", "topology_sha256", "picture", "rules"}
            and header["schema"] == LOG_SCHEMA):
        raise LogError("LOG_HEADER", words.LOG_HEADER.format(schema=LOG_SCHEMA, given=header), 0)
    given = {"topology_sha256": header["topology_sha256"], "picture": header["picture"]}
    picture = header["picture"]
    if not (isinstance(picture, list) and all(isinstance(v, int) and not isinstance(v, bool) for v in picture)):
        raise LogError("LOG_HEADER", words.LOG_PICTURE.format(given=picture), 0)
    if given != base.identity:
        raise LogError("LOG_OTHER_BASE", words.LOG_OTHER_BASE.format(given=given, base=base.identity), 0)
    older = header["rules"].get("version") if isinstance(header["rules"], dict) else None
    if (older != rules.version and older in READABLE_RULES_VERSIONS and isinstance(older, int)
            and not isinstance(older, bool) and older < rules.version
            and {**header["rules"], "version": rules.version} == rules.to_json()):
        rules = replace(rules, version=older)          # an older version, all else the same: replayed as it was
    if header["rules"] != rules.to_json():
        theirs = header["rules"] if isinstance(header["rules"], dict) else {}
        ours = rules.to_json()
        differ = "; ".join(f"{key}: {theirs.get(key)!r} in the log, {ours.get(key)!r} here"
                           for key in sorted(set(theirs) | set(ours)) if theirs.get(key) != ours.get(key))
        raise LogError("LOG_OTHER_RULES", words.LOG_OTHER_RULES.format(differ=differ or repr(header["rules"])), 0)
    entries = []
    for index, row in enumerate(rows, start=1):
        if not (isinstance(row, dict) and set(row) == {"seq", "stop", "ref", "writer", "op", "args"}
                and isinstance(row["seq"], int) and not isinstance(row["seq"], bool) and isinstance(row["args"], dict)):
            raise LogError("LOG_ENTRY", words.LOG_ENTRY.format(
                index=index, line=index + 1, reason=words.LOG_SHAPE.format(given=row)), index)
        entries.append(Entry(row["seq"], row["stop"], row["ref"], row["writer"], row["op"], canonical_json(row["args"])))
    entries = tuple(entries)
    return WorkingMap(base, entries, (), replay(base, entries, rules))


# ----- routes over the state ----------------------------------------------------------------------------------------

@dataclass(frozen=True)
class StateRoutes:
    """Routes from the stated position to a node or a place (``state_routes``): the offered routes, or none with
    the banned edges that lie on the cheapest route over the reading with nothing banned (``blocking``; empty and
    ``connected`` False when the reading itself holds no route)."""
    start: Position
    goal: str
    goal_nodes: tuple[str, ...]
    banned_edges: tuple[str, ...]
    routes: tuple[RouteAlternative, ...]
    blocking: tuple[str, ...] = ()
    connected: bool = True

    def to_json(self) -> dict:
        return {"start": self.start.to_json(), "goal": self.goal, "goal_nodes": list(self.goal_nodes),
                "banned_edges": list(self.banned_edges), "routes": [r.to_dict() for r in self.routes],
                "blocking": list(self.blocking), "connected": self.connected}


def goal_nodes(base: Base, goal: str) -> tuple[str, ...]:
    """A route's goal: a node id; else a place name, every entry of it (``TopoTools.places``: the union of the nodes
    of all entries of that name; the name exact, then ignoring case and spaces, ``topo.resolve_place``)."""
    if goal in base.topology.nodes:
        return (goal,)
    try:
        return tuple(resolve_place(base.tools.places, goal))
    except KeyError:
        raise WorkingMapError("ROUTE_UNKNOWN_GOAL", words.ROUTE_UNKNOWN_GOAL.format(goal=goal)) from None


def state_routes(base: Base, state: State, goal: str, *, max_routes: int | None = None) -> StateRoutes:
    """The routes over the state (``routes.alternatives``) from the stated position (from a point on an edge: both
    ends, each at its part of the edge) to ``goal`` (``goal_nodes``), never over an edge whose latest way is
    ``blocked`` or ``impassable``. The reader's uncertainty penalty stays on every edge it marked ``uncertain``: an
    ``open`` way or a walked-through try does not lift it, since the penalty is the reader's doubt that the map draws
    the link and the reader's status is never overwritten (the owner's to change). No route is an answer: the banned
    edges on the cheapest route over the reading with nothing banned. Not decided: offering this to a model in a main
    row (fw-22: routes are an ablation; module docstring)."""
    if state.located is None:
        raise WorkingMapError("ROUTE_NO_POSITION", words.ROUTE_NO_POSITION)
    goals = goal_nodes(base, goal)
    start, banned = state.located.position, state.banned_edges
    kwargs = {} if max_routes is None else {"max_routes": max_routes}
    try:
        offered = alternatives(base.tools, start.start(), goals, banned_edges=banned, **kwargs)
    except ValueError:
        try:
            free = base.tools.route(start.start(), goals)
        except ValueError:
            return StateRoutes(start, goal, goals, banned, (), (), False)
        blocking = tuple(e for e in free["edges"] if e in banned)
        return StateRoutes(start, goal, goals, banned, (), blocking, True)
    return StateRoutes(start, goal, goals, banned, offered)


__all__ = ["Base", "Candidate", "Candidates", "Entry", "LogError", "Mark", "Outcome", "Position", "Refusal", "Rules",
           "State", "StateRoutes", "WorkingMap", "WorkingMapError", "candidates", "declared_arrival", "default_rules",
           "goal_nodes", "load_base",
           "locate", "log_bytes", "make_base", "marks", "nearest_node", "read_log", "refusals_bytes", "replay",
           "round_half_up", "state_bytes", "state_routes", "whole_px"]
