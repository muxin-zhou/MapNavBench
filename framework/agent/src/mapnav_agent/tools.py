"""The tools a model may call, one definition each (``ToolSpec``), each harness's allowlist of them (``ToolSet``) and
the records of a tool call.

A tool's ONE definition holds:
- its name, its handler method and its arguments (``ToolArg``: type, whether required, bounds, the value an
  argument left out takes);
- its JSON Schema (``json_schema``, generated from the arguments): the contract each model call's ``tools.json``
  records for the tools its role is offered (``tools_offered``), the trip_start row's ``spec_sha256``, and what every
  request is checked against;
- how it is served (``serve``): the handler's method answers with its text and pictures (``Answer``, or a
  ``(text, images)`` pair) or refuses with a ``ToolRefusal`` (a code of ``CODES`` and a message); the result is a typed
  ``ToolResult`` (a status of ``STATUSES``, a code, the text and pictures the model reads, the picture bytes served).
  A refusal's text is the tool's ``refusal_words`` and the message, the one home of each failure text; a handler's
  unexpected exception comes back as "The <tool> tool failed: <error>" (``server_error``); a result past the
  session's picture room is refused (``serve(room=...)``);
- its effect class (``EFFECTS``: read, move or end-trip). A tool of any effect is served by
  ``mapnav_agent.actions.ToolCalls`` (its tool_call and tool_result rows with the effect, the call-order rules, the
  trip's end on an end-trip tool).

``REGISTRY`` holds every tool this framework offers; ``framework/agent/TOOLS.md`` is generated from it (from the
repository root: ``PYTHONPATH=framework/toolkit/src:framework/agent/src python -B -m mapnav_agent.tools > framework/agent/TOOLS.md``;
a test keeps it equal). A harness allows tools by name (``REGISTRY.allow``); before any model call it checks that its
handler serves every allowed tool (``ToolSet.check_handler``).

A request is ``ToolRequest(tool, args)``: the tool's name and a JSON object of its arguments, checked when it is made
(``ToolSpec.problems``: the JSON Schema, no key the tool does not take, finite numbers, and the conditions the schema
states only in words, such as a walk's one target), and deep-frozen once checked; a request that fails is refused with
``ToolRequestError`` (code, problem, fix). A new tool is one ``ToolSpec`` in ``REGISTRY`` and the handler method it
names, plus, for mip_nav, a MIP tool module (its FastMCP signature is what the model is offered, not yet generated
from the registry; mip_nav's ``tests/test_mip_code.py`` holds its arguments to the registry tool's).

A model reaches the tools over MCP (fw-1): mip_nav's model calls ``observe`` (target "world": the rig's views now;
target "map": the map the trip gives, refused with ``no_map`` when the run withholds it) and ``step`` (a list of
actions run in order: walk straight ahead up to m metres, turn d degrees, declare arrival) natively through MIP's
bridge, whose descriptions are this registry's texts (``observe_parts``, ``step_parts``; approved, owner decision O36,
MAINTAINING.md rule 9.3), and its env serves each through the action tools: ``walk`` (a leg: a bearing or a pixel of
the last look's views, and a cap in metres), ``turn`` (degrees, clockwise), ``look`` (the rig's views now, as
pictures), ``declare_arrival`` (ends the trip with a declared arrival) and ``note`` (a progress note the model keeps
for itself). Their handler is ``mapnav_agent.actions.ActionTools`` (the shared point controller through
``loop.execute``, so the simulator's end of the episode and the run ledger's caps end the trip as every executor call
does).

Which tools a model call used goes into that call's record (``GatewayTurn.tools``, written by the gateway as
``tools.json``: ``ToolSet.used``, from real results, whether the model called the tool or the harness ran it for the
turn), beside the JSON Schemas of the tools its role is offered (``tools_offered``). A served call's ``tool_result``
row (``result_data``) is built here, once.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import hashlib
import json
import math
from types import MappingProxyType
from typing import Any, Callable, Mapping, Sequence

import jsonschema

from .canonical import canonical_sha256
from .gateways.base import TOOLS_FILE  # noqa: F401  (a model call's record of the tools it used)
from .gateways.base import _file_bytes  # how a sent picture's bytes are counted: the gateway's own count, one home
from .prompt_text import count_noun, directions_words, number, whole_number

READ, MOVE, END_TRIP = "read", "move", "end_trip"
EFFECTS = (READ, MOVE, END_TRIP)
OK, REFUSED, FAILED = "ok", "refused", "failed"
STATUSES = (OK, REFUSED, FAILED)
# The code of a result that is not OK (an OK result's code is None): the one vocabulary of tools.json and the
# tool_result rows (configs/schemas/events/v1/kinds/tool_result.schema.json lists them too).
UNKNOWN_VIEW, BAD_BBOX, UNKNOWN_RECORD, UNKNOWN_PLACE = "unknown_view", "bad_bbox", "unknown_record", "unknown_place"
NO_START_POSE, PICTURE_BOUND, SERVER_ERROR = "no_start_pose", "picture_bound", "server_error"
BAD_TARGET, GATE, BUDGET, TRIP_ENDED = "bad_target", "gate", "budget", "trip_ended"
NO_MAP = "no_map"
NO_DOOR = "no_door"
BAD_ARGUMENTS = "bad_arguments"
CODES = {
    UNKNOWN_VIEW: "walk: the view is not in the last look, or the robot moved since it (zoom, in records made before "
                  "2026-11-03: not a current view)",
    BAD_BBOX: "zoom (records before 2026-11-03): the box lies outside the image, is too small, or is not four finite numbers",
    UNKNOWN_RECORD: "recall (records before 2026-11-03): none of the records named exists",
    UNKNOWN_PLACE: "routes (records before 2026-11-03): the goal place is not listed, or none was named before a destination was grounded",
    NO_START_POSE: "you_are_here (records before 2026-11-03): the setting gives the method no start pose",
    PICTURE_BOUND: "the result's pictures would pass the session's image bound; they are not sent",
    SERVER_ERROR: "the handler failed (an exception, or a broken store)",
    BAD_TARGET: "walk: the point controller cannot make a leg toward the target (a pixel outside the view, no range)",
    GATE: "a call-order rule of the harness refused the call (mapnav_agent.rules); the problems name rule and code",
    BUDGET: "a run-ledger cap ended the trip during the call (its limit row is written before)",
    TRIP_ENDED: "the trip ended during the call: the simulator ended the episode, or the executor failed",
    NO_MAP: "observe: the run withholds the map (a run that reads no map), so the map cannot be observed",
    NO_DOOR: "open_door: the body's door policy found no closed door close in front of the robot (fw-27 (1))",
    BAD_ARGUMENTS: "observe: the value is not what its target takes (Jev's tool: one question and two or more "
                   "different options, owner decision O85)",
}
HARNESS, MODEL = "harness", "model"  # who called a tool: the harness (its result pushed into a turn) or the model
# The tools' JSON Schemas (``ToolSpec.json_schema``): the dialect, the argument types a ``ToolArg.type`` names, and the
# keywords of ``ToolArg.limits`` that bound a list itself (any other limit of a list argument bounds its items).
JSON_SCHEMA_DIALECT = "https://json-schema.org/draft/2020-12/schema"
JSON_TYPES = {"string": "string", "int": "integer", "number": "number", "bool": "boolean", "null": "null",
              "object": "object"}
ARRAY_KEYWORDS = ("minItems", "maxItems", "uniqueItems")


def json_type(text: str) -> dict:
    """A ``ToolArg.type`` as JSON Schema: "string" -> {"type": "string"}, "list[int]" -> {"type": "array", "items":
    {"type": "integer"}}, "string | null" -> {"type": ["string", "null"]} (alternatives of plain types; a list among
    alternatives gives ``anyOf``). An unknown type name raises ValueError."""
    def one(part: str) -> dict:
        part = part.strip()
        if part.startswith("list[") and part.endswith("]"):
            return {"type": "array", "items": one(part[5:-1])}
        if part not in JSON_TYPES:
            raise ValueError(f"tool argument type {part!r} is not one of {', '.join(JSON_TYPES)} or list[...]")
        return {"type": JSON_TYPES[part]}
    parts = [one(p) for p in text.split("|")]
    if len(parts) == 1:
        return parts[0]
    if all(set(p) == {"type"} for p in parts):
        return {"type": [p["type"] for p in parts]}
    return {"anyOf": parts}


class Problems(list):
    """Every problem found in one request, as "path: message" lines."""

    def add(self, path: str, message: str) -> None:
        self.append(f"{path}: {message}")


def is_number(value: Any) -> bool:
    """A finite int or float, never a bool; an int too large for a float (a model's 400-digit number) is none."""
    if not isinstance(value, (int, float)) or isinstance(value, bool):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:                 # int too large to convert to float
        return False


@dataclass(frozen=True)
class ToolArg:
    """One argument of a tool request: its key, its JSON type (``JSON_TYPES`` names, ``list[<type>]``, alternatives
    joined by " | "), whether it is required, its bounds in words, the bounds a JSON Schema can state (``limits``:
    (keyword, value) pairs of JSON Schema validation keywords, e.g. ("minItems", 1); a bound that depends on the
    harness or the trip, such as the longest walk or the image size, stays in words only), and the value a request
    that leaves it out records and passes (``default``; not part of the schema)."""
    name: str
    type: str
    required: bool | str        # True, False, or the condition in words ("while the destination is not grounded")
    bounds: str = ""
    limits: tuple[tuple[str, Any], ...] = ()
    default: Any = None

    def json_schema(self) -> dict:
        """This argument as a JSON Schema (draft 2020-12) property: its type, its ``limits``, its bounds in words as
        the description, and a condition in words as ``x-required-when``."""
        out = dict(json_type(self.type))
        if self.type.startswith("list[") and " | " not in self.type:
            out.update({k: v for k, v in self.limits if k in ARRAY_KEYWORDS})
            if any(k not in ARRAY_KEYWORDS for k, _ in self.limits):
                out["items"] = {**out["items"], **{k: v for k, v in self.limits if k not in ARRAY_KEYWORDS}}
        else:
            out.update(dict(self.limits))
        if self.bounds:
            out["description"] = self.bounds
        if isinstance(self.required, str):
            out["x-required-when"] = self.required
        return out


class ToolRequestError(ValueError):
    """A request the registry does not take: ``code`` (``REQUEST_CODES``), the problems ("path: message" lines) and
    the fix. A harness that builds a request from a model's reply reads ``problems`` back to the model; one built in
    code that fails is the harness's bug."""

    def __init__(self, code: str, problems: Sequence[str], fix: str):
        self.code, self.problems, self.fix = code, tuple(problems), fix
        super().__init__(f"{code}: {'; '.join(self.problems)} ({fix})")


UNKNOWN_TOOL, BAD_REQUEST = "TOOL-UNKNOWN", "TOOL-ARGS"
REQUEST_CODES = {UNKNOWN_TOOL: "the request names no registered tool",
                 BAD_REQUEST: "the request's arguments fail the tool's JSON Schema or its conditions in words"}


@dataclass(frozen=True)
class ToolRequest:
    """A tool request: ``tool``, a tool of ``REGISTRY``, and ``args``, the JSON object of its arguments, deep-frozen
    when made (nested objects read-only, arrays tuples), so a checked request cannot change after its check, and it
    hashes by its canonical JSON. It is checked when it is made (``ToolSpec.problems``); ``ToolRequestError``
    otherwise. ``get`` hands out a fresh JSON copy (lists and dicts) of a value."""
    tool: str
    args: Mapping[str, Any] = field(default_factory=dict)

    def __hash__(self) -> int:
        return hash((self.tool, json.dumps(_json_value(self.args), sort_keys=True)))

    def __post_init__(self):
        if self.tool not in REGISTRY:
            raise ToolRequestError(UNKNOWN_TOOL, [f"tool: {self.tool!r} is not registered"],
                                   f"name one of {', '.join(REGISTRY.names())}")
        if not isinstance(self.args, Mapping):
            raise ToolRequestError(BAD_REQUEST, [f"args: must be an object, not {type(self.args).__name__}"],
                                   "give the arguments as a JSON object")
        object.__setattr__(self, "args", _frozen(self.args))
        problems = REGISTRY[self.tool].problems(self.args)
        if problems:
            raise ToolRequestError(BAD_REQUEST, problems, f"hold the arguments to {self.tool}'s JSON Schema "
                                                          "(python -m mapnav_agent.tools --json-schema)")

    def get(self, key: str) -> Any:
        """An argument's value (a fresh JSON copy); a key the request leaves out has its ``ToolArg.default``."""
        if key in self.args:
            return _json_value(self.args[key])
        return next((a.default for a in REGISTRY[self.tool].args if a.name == key), None)


@dataclass(frozen=True)
class Answer:
    """What a handler's method answers: the text and pictures the model reads, the problems of a partial answer, a
    refusal code when the answer is a refusal that keeps its own text, and a typed value for a harness that writes its
    own words."""
    text: str
    images: tuple[str, ...] = ()
    problems: tuple[str, ...] = ()
    refused: str | None = None
    value: Any = None


class ToolRefusal(ValueError):
    """A handler's refusal of a request it cannot serve: a code of CODES and the message (after the tool's
    ``refusal_words`` in the model's text). ``status`` is REFUSED (the request; the model can correct it) or FAILED
    (the server: a picture it cannot read)."""

    def __init__(self, code: str, message: str, *, status: str = REFUSED):
        if code not in CODES:
            raise ValueError(f"tool refusal code {code!r} is not one of {', '.join(CODES)}")
        if status not in (REFUSED, FAILED):
            raise ValueError(f"a refusal's status is {REFUSED} or {FAILED}, not {status!r}")
        super().__init__(message)
        self.code, self.message, self.status = code, message, status

    @classmethod
    def of(cls, code: str, exc: BaseException, *, status: str = REFUSED) -> "ToolRefusal":
        """The refusal for a caught exception: its first argument as the message (a KeyError's without quotes)."""
        return cls(code, f"{exc.args[0] if exc.args else exc}", status=status)


@dataclass(frozen=True)
class ToolResult:
    """What one tool call returned: ``status`` (STATUSES) and ``code`` (None when OK, else a code of CODES) for the
    records; ``text`` and ``images`` what the model reads; ``error`` the exception as recorded, if any; ``problems``
    what went wrong in words; ``image_bytes`` the bytes of the pictures served; ``value`` the handler's typed value."""
    tool: str
    status: str
    code: str | None
    text: str
    images: tuple[str, ...] = ()
    error: str | None = None
    problems: tuple[str, ...] = ()
    image_bytes: int = 0
    value: Any = None

    def __post_init__(self):
        if self.status not in STATUSES:
            raise ValueError(f"tool status {self.status!r} is not one of {', '.join(STATUSES)}")
        if (self.status == OK) != (self.code is None) or (self.code is not None and self.code not in CODES):
            raise ValueError(f"tool {self.tool}: status {self.status} with code {self.code!r}")

    @property
    def ok(self) -> bool:
        return self.status == OK

    def record(self, by: str = MODEL) -> dict:
        """The call record's entry for this result (``tools.json``)."""
        return {"tool": self.tool, "by": by, "status": self.status, "code": self.code, "image_bytes": self.image_bytes}


def _answer(value: Any) -> Answer:
    if isinstance(value, Answer):
        return value
    text, images = value
    return Answer(text, tuple(images))


@dataclass(frozen=True)
class ToolSpec:
    """One tool. ``params``: the arguments the handler's ``method`` is called with, in order (each an argument's
    name); ``conditions``: what the schema states only in words (``x-required-when``), as a function of the arguments
    giving problem lines."""
    name: str
    args: tuple[ToolArg, ...]
    effect: str
    method: str                                     # the handler's method that serves it
    params: tuple[str, ...]                         # the arguments it is called with, in order
    refusal_words: str                              # the start of a refusal's text ("walk error: ")
    description: str = ""
    conditions: Callable[[Mapping[str, Any]], list[str]] | None = None

    def __post_init__(self):
        if self.effect not in EFFECTS:
            raise ValueError(f"tool {self.name}: effect {self.effect!r} is not one of {', '.join(EFFECTS)}")
        unknown = [p for p in self.params if p not in self.keys]
        if unknown:
            raise ValueError(f"tool {self.name}: its method takes {unknown}, which are not its arguments")

    @property
    def keys(self) -> tuple[str, ...]:
        return tuple(a.name for a in self.args)

    def problems(self, args: Mapping[str, Any]) -> list[str]:
        """What is wrong with these arguments, as "path: message" lines (none: they are taken): the JSON Schema
        (``json_schema``, with ``tool`` set to this tool), no key the tool does not take, then ``conditions``."""
        obj = {"tool": self.name, **_json_value(dict(args))}
        errors = sorted(_validator(self).iter_errors(obj), key=lambda e: [str(p) for p in e.path])
        found = [f"{'.'.join(map(str, e.path)) or 'call'}: {e.message}" for e in errors]
        found += [f"{key}: not an argument of {self.name}" for key in args if key not in self.keys]
        found += _non_finite(obj)
        if not found and self.conditions is not None:
            found += self.conditions(args)
        return found

    def arguments(self, request: "ToolRequest") -> dict:
        """Every argument of this tool with the request's value or its default, in the tool's order, as its
        ``tool_call`` row keeps them."""
        return {key: request.get(key) for key in self.keys}

    def json_schema(self) -> dict:
        """The tool's request as a JSON Schema (draft 2020-12): an object with ``tool`` (its name, a constant) and one
        property per argument (``ToolArg.json_schema``); ``required``: ``tool`` and every argument required always (one
        required under a condition says so in its ``x-required-when``); ``x-effect``: its effect class. Keys outside
        the properties are not described here: each harness's reply check decides on them. This is what each model
        call's ``tools.json`` records as the contract of the tools its role is offered (``tools_offered``)."""
        return {"$schema": JSON_SCHEMA_DIALECT, "title": self.name, "description": self.description,
                "type": "object",
                "properties": {"tool": {"const": self.name}, **{a.name: a.json_schema() for a in self.args}},
                "required": ["tool", *(a.name for a in self.args if a.required is True)],
                "x-effect": self.effect}

    @property
    def schema_sha256(self) -> str:
        """The sha256 of the canonical JSON of ``json_schema()`` (``mapnav_agent.canonical``): the trip_start row's
        ``spec_sha256`` of each tool a role is offered."""
        return canonical_sha256(self.json_schema())

    def serve(self, handler: Any, request: ToolRequest, *, room: int | None = None) -> ToolResult:
        """Run the tool on ``handler``. A ToolRefusal comes back as the tool's refusal text; any other exception as
        "The <tool> tool failed: ..." (server_error). ``room``: the picture bytes the session can still take (None: no
        bound); a result whose pictures would pass it is refused (picture_bound) and its pictures are not sent; the
        handler, which has already answered, is then told with ``withheld(name)`` when it has that method (a handler
        that keeps state on what the model has seen, ``actions.ActionTools`` after a look, undoes it)."""
        try:
            answer = _answer(getattr(handler, self.method)(*(request.get(p) for p in self.params)))
        except ToolRefusal as refusal:
            return ToolResult(self.name, refusal.status, refusal.code, f"{self.refusal_words}{refusal.message}",
                              problems=(refusal.message,))
        except Exception as exc:  # noqa: BLE001 - one broken tool call must not end the trip
            error = f"{type(exc).__name__}: {exc}"
            return ToolResult(self.name, FAILED, SERVER_ERROR, f"The {self.name} tool failed: {error}", (), error,
                              problems=(error,))
        images = tuple(str(path) for path in answer.images)
        image_bytes = sum(_file_bytes(path) for path in images)
        if room is not None and image_bytes > room:
            message = (f"its pictures ({image_bytes} bytes) would pass this session's image bound ({max(room, 0)} "
                       "bytes left); ask for less")
            withheld = getattr(handler, "withheld", None)
            if callable(withheld):
                withheld(self.name)
            return ToolResult(self.name, REFUSED, PICTURE_BOUND, f"{self.refusal_words}{message}", problems=(message,))
        return ToolResult(self.name, REFUSED if answer.refused else OK, answer.refused, answer.text, images,
                          problems=tuple(answer.problems), image_bytes=image_bytes, value=answer.value)


def _json_value(value: Any) -> Any:
    """A value as the JSON a model sends: tuples as lists (a request made in code may hold a tuple)."""
    if isinstance(value, (list, tuple)):
        return [_json_value(v) for v in value]
    if isinstance(value, Mapping):
        return {k: _json_value(v) for k, v in value.items()}
    return value


def _frozen(value: Any) -> Any:
    """A JSON value made read-only all the way down: objects as read-only mappings, arrays as tuples."""
    if isinstance(value, (list, tuple)):
        return tuple(_frozen(v) for v in value)
    if isinstance(value, Mapping):
        return MappingProxyType({k: _frozen(v) for k, v in value.items()})
    return value


def _non_finite(value: Any, path: str = "") -> list[str]:
    """A "path: message" line for each number that is NaN or infinite (JSON has none; a request built in code may)."""
    if isinstance(value, float) and not math.isfinite(value):
        return [f"{path or 'call'}: {value!r} is not a finite number"]
    if isinstance(value, Mapping):
        return [line for k, v in value.items() for line in _non_finite(v, f"{path}.{k}" if path else str(k))]
    if isinstance(value, (list, tuple)):
        return [line for i, v in enumerate(value) for line in _non_finite(v, f"{path}.{i}" if path else str(i))]
    return []


_VALIDATORS: dict[str, Any] = {}        # by the schema's sha256: a ToolSpec rebuilt under a name gets its own


def _validator(spec: "ToolSpec") -> Any:
    key = spec.schema_sha256
    if key not in _VALIDATORS:
        _VALIDATORS[key] = jsonschema.Draft202012Validator(spec.json_schema())
    return _VALIDATORS[key]


REASON = ToolArg("reason", "string", False, "why the tool could change the decision", default="")


# ---------------------------------------------------------------------------------------------- the action tools

# A note's longest text, in characters: a progress note is a few sentences; a longer one is refused like any bad
# argument (decision, 2026-10-22: no source fixes it; 1000 characters is about 200 words, the order of a turn's reply).
NOTE_MAX_CHARS = 1000


def _walk_target(args: Mapping[str, Any]) -> list[str]:
    """What walk's schema states only in words (its ``x-required-when``): a bearing, or a view_id with a pixel; never
    both, never neither."""
    by_bearing = args.get("bearing_deg") is not None
    view, pixel = args.get("view_id") is not None, args.get("pixel") is not None
    if by_bearing and (view or pixel):
        return ["bearing_deg: give a bearing or a view_id with a pixel, not both"]
    if not by_bearing and not (view or pixel):
        return ["bearing_deg: give a bearing (degrees) or a view_id with a pixel"]
    if view != pixel:
        return ["view_id: must come with pixel" if view else "pixel: must come with view_id"]
    return []


WALK = ToolSpec(
    name="walk", effect=MOVE, refusal_words="walk error: ",
    description="a leg by the point controller: it turns to the bearing or the pixel's direction, then walks up to "
                "cap_m metres, checking every step for obstacles; returns how far it walked and how the leg ended",
    args=(ToolArg("bearing_deg", "number | null", "unless view_id and pixel are given",
                  "[-180, 180], clockwise from ahead", (("minimum", -180), ("maximum", 180))),
          ToolArg("view_id", "string | null", "with pixel, instead of bearing_deg", "a view of the last look",
                  (("minLength", 1),)),
          ToolArg("pixel", "list[number] | null", "with view_id", "[u, v] inside that view",
                  (("minItems", 2), ("maxItems", 2), ("items", {"type": "number", "minimum": 0}))),
          ToolArg("cap_m", "number", True, "> 0 metres; at most the harness's max_cap_m", (("exclusiveMinimum", 0),)),
          REASON),
    method="walk", params=("bearing_deg", "view_id", "pixel", "cap_m"), conditions=_walk_target)
TURN = ToolSpec(
    name="turn", effect=MOVE, refusal_words="turn error: ",
    description="a turn in place by the point controller; returns the degrees turned by odometry",
    args=(ToolArg("degrees", "number", True, "0 < |degrees| <= 180, clockwise (negative: counter-clockwise)",
                  (("minimum", -180), ("maximum", 180), ("not", {"const": 0}))), REASON),
    method="turn", params=("degrees",))
LOOK = ToolSpec(
    name="look", effect=READ, refusal_words="look error: ",
    description="a capture of the rig's views now (the cameras the harness gives the role), as pictures with their "
                "view ids and directions; the robot does not move",
    args=(REASON,),
    method="look", params=())
DECLARE_ARRIVAL = ToolSpec(
    name="declare_arrival", effect=END_TRIP, refusal_words="declare_arrival error: ",
    description="ends the trip with a declared arrival (the one arrival_declared event, with the evidence and node)",
    args=(ToolArg("evidence", "string", True, "what shows the robot is at the goal", (("pattern", r"\S"),)),
          ToolArg("node", "string | null", False, "the map node the model believes it is at"), REASON),
    method="declare_arrival", params=("evidence", "node"))
# open_door's words (fw-27 (1)): one text, approved by the owner on 2026-11-10 (docs/DECISIONS.md fw-32 (a), (b)), the
# registry tool's description and step's sentence after its "=" (``OPEN_DOOR_SENTENCE``)
OPEN_DOOR_WORDS = "open the closed door in front of the robot; the robot must face the door and be close to it"
OPEN_DOOR_TOOL = ToolSpec(
    name="open_door", effect=MOVE, refusal_words="open_door: ", description=OPEN_DOOR_WORDS,
    args=(REASON,), method="open_door", params=())
NOTE = ToolSpec(
    name="note", effect=READ, refusal_words="note error: ",
    description="a progress note the model keeps for itself (recorded in the tool_call row); returns the count kept",
    args=(ToolArg("text", "string", True, f"1 to {NOTE_MAX_CHARS} characters",
                  (("pattern", r"\S"), ("maxLength", NOTE_MAX_CHARS))), REASON),
    method="note", params=("text",))


# ---------------------------------------------------------------------------------------------- observe and step

OBSERVE_TARGETS = ("world", "map")
STEP_ACTIONS = ("walk", "turn", "declare_arrival")
# The step actions a harness offers under an option (the hm_rd adoptions: fw-20's declare_unreachable, approved
# 2026-11-08 and on by default in mip_nav; fw-19's localize, approved in P24's point form and on by default in mip_nav,
# the owner's yes of 2026-11-08 to P24 part C, rule 9.3): their sentence in step's text (``step_parts``) and their
# bound (``step_action_problem``). ``localize``: where the model believes the robot is, a point [x, y] in pixels of
# the map picture as sent ({W} x {H}: ``step_parts``' ``picture``), which the harness records as a localization row's
# map_point [x / W, y / H] (``localize_map_point``); the robot does not move. ``declare_unreachable``: ends the trip
# ``declared_unreachable``, with the model's reason (scored on the evaluation side, ``mapnav_eval.score.embodiment``).
# Offered in this order, before declare_arrival's sentence ends the list.
LOCALIZE, DECLARE_UNREACHABLE = "localize", "declare_unreachable"
# localize's refusal when the point lies off the picture (P24 part C); {W} and {H} are the picture's size as sent.
LOCALIZE_OUTSIDE = "[x, y] is outside your map picture ({W} x {H} pixels)"
# The door action (fw-27 (1), the owner's ruling of 2026-11-10: opening a door is a callable action like the locomotion
# ones; the body's door policy, a placeholder that opens it at once, serves it: ``mapnav_eval.sim.doors``). Its texts
# are approved (the owner's yes of 2026-11-10, docs/DECISIONS.md fw-32 (a) to (d); MAINTAINING 9.3): its sentence in
# step's text and its refusal when no closed door is close in front of the robot, whatever the door policy's reason.
# Offered to a model only where a harness offers it (mip_nav's option open_door, off by default); harness code that is
# no model calls it too (oracle_route). Its value has one form, true; any other is refused with the step's shapes line.
OPEN_DOOR = "open_door"
OPEN_DOOR_SENTENCE = '{"open_door": true} = ' + OPEN_DOOR_WORDS
OPEN_DOOR_REFUSAL = "open_door: there is no closed door close in front of the robot"
# The working map in the loop (W2b; P30 section 3, the words drafted for the owner, verbatim): three optional step
# actions offered together, the agent's own marks on its working map (``mapnav_toolkit.working_map``), none of which
# moves the robot. mark_way's value is [way id, "open" | "blocked" | "impassable"] (the core's ``way``), mark_place's
# [node id, "seen" | "missing"] ("seen" is the core's ``confirmed``: ``WORKING_MAP_SEEN``), remark's [node or way id,
# note of 1 to REMARK_MAX_CHARS characters] (a node is looked up first). Their shapes are checked here
# (``step_action_problem``); the ids and the consistency rule, for the whole step before anything runs, by
# ``working_map_loop.step_mark_problems``, in the words of ``WORKING_MAP_REFUSALS``. Behind their own flag
# (``WORKING_MAP_LOOP_WORDS_APPROVED``, True since the owner's yes for test rows, fw-35): refused by
# ``model_offer_problems`` while it is switched off.
MARK_WAY, MARK_PLACE, REMARK = "mark_way", "mark_place", "remark"
WORKING_MAP_ACTIONS = (MARK_WAY, MARK_PLACE, REMARK)
WAY_MARKS = ("open", "blocked", "impassable")             # the core's WAY_STATES, in the words' order
PLACE_MARKS = ("seen", "missing")
WORKING_MAP_SEEN = {"seen": "confirmed", "missing": "missing"}   # mark_place's word -> the core's place_seen value
REMARK_MAX_CHARS = 200                                    # the core's Rules.remark_max_chars (a test holds them equal)
# remark's shape refusal, {most} its longest note: REMARK_MAX_CHARS in step's text; the working map's own rules' limit
# when the core refuses a note's length (``working_map_loop.step_mark_problems``).
REMARK_SHAPE = "remark takes an id of your map and a note of 1 to {most} characters"
# The tracked position (P35; mip_nav's option position=tracked, behind TRACKED_POSITION_WORDS_APPROVED, on since fw-38): the
# first action of every step states where the agent is on its map picture, ``at`` (its words below, "The tracked
# position's words"). Offered in place of localize, never with it.
AT = "at"
AT_TRACKED, AT_LOST = "tracked", "lost"
AT_SENTENCE = ('{"at": ...} = the first action of every step, and only the first: it says where you believe the robot is '
               'now and does not move the robot, in one of three forms: {"at": {"point": [x, y], "facing": d}} = a point on '
               'your map picture, which is {W} x {H} pixels (x pixels from its left edge, y pixels from its top edge), and '
               'the way the robot faces (the way its ahead view looks), d degrees clockwise from the top of the picture (0 '
               'toward the top edge, 90 toward the right edge); {"at": "tracked"} = keep the position the harness carried '
               'forward from the last one you gave, by the robot\'s own odometry; {"at": "lost"} = you do not know where the '
               'robot is')
AT_SHAPE = 'at takes {"point": [x, y], "facing": d}, "tracked" or "lost"'
# Point and go (round 3 T5, P34; mip_nav's option go_to=point, behind GO_TO_WORDS_APPROVED, on since fw-42 for test rows): walk to a point the model
# marks in one picture of its last look, the point controller's approach (``PointController.investigate``, kind approach), and
# be told the distance the robot's depth camera measured to it. Its words are below ("The go_to action's words").
GO_TO = "go_to"
GO_TO_SHAPE = '{"go_to": {"view": "<view>", "point": [x, y]}}'
GO_TO_SENTENCE = (GO_TO_SHAPE + " = walk to a point you mark in one picture of your last look. view is that picture's direction as "
                  "it is written in the picture, and point is in pixels of the picture as you were sent it, x right and y down. "
                  "The robot turns to face the point and walks toward it, up to {max}, to stop about {stop} short of it. The "
                  "result gives measured_m, how far the point was from the robot by its depth camera before it moved, walked_m, "
                  "and left_m, how far the point is from the robot where it stopped. go_to works from your last look, so nothing "
                  "that moves the robot or changes the scene may come between that look and the go_to: in a step, put it before "
                  "any walk, turn or other go_to")
GO_TO_SHAPE_REFUSAL = 'go_to takes {"view": "<view>", "point": [x, y]}'
OPTIONAL_STEP_ACTIONS = {
    GO_TO: (GO_TO_SENTENCE, GO_TO_SHAPE_REFUSAL),
    OPEN_DOOR: (OPEN_DOOR_SENTENCE, OPEN_DOOR_REFUSAL),
    AT: (AT_SENTENCE, AT_SHAPE),
    LOCALIZE: ('{"localize": [x, y]} = say where you believe the robot is now, as a point on your map picture, which is '
               '{W} x {H} pixels: x pixels from its left edge, y pixels from its top edge; it does not move the robot',
               "localize takes a point [x, y] of your map picture, in pixels"),
    MARK_WAY: ('{"mark_way": ["<way id>", "blocked"]} = note on your map what you found about one of its ways: "blocked" '
               '(something is in the way now), "impassable" (this robot cannot pass it at all) or "open"; only for a way '
               'you are on or at an end of, by where you last said you are; it does not move the robot',
               'mark_way takes a way id of your map and one of "open", "blocked", "impassable"'),
    MARK_PLACE: ('{"mark_place": ["<node id>", "seen"]} = note on your map whether a node is where the map draws it: '
                 '"seen" (you are there and see it) or "missing" (you are where the map draws it and it is not there); '
                 'only for the node you last said you are at; it does not move the robot',
                 'mark_place takes a node id of your map and one of "seen", "missing"'),
    REMARK: ('{"remark": ["<node or way id>", "<note>"]} = keep a short note, at most 200 characters, on a node or a way '
             'of your map; it comes back in "Your map now"; it does not move the robot',
             REMARK_SHAPE.format(most=REMARK_MAX_CHARS)),
    DECLARE_UNREACHABLE: ('{"declare_unreachable": "<why>"} = permanently ENDS the episode, declaring that this robot '
                          'cannot get to the destination \u2014 issue it only when you believe no way there is open to it',
                          "declare_unreachable takes why the robot cannot get there"),
}
# Each working-map action's refusals beyond its shape, keyed by the core's refusal codes (``working_map.REFUSALS``):
# {id} is the id the model gave as a JSON string ("x9"), {position} where it last said it is (``WORKING_MAP_AT`` or
# ``WORKING_MAP_ON_WAY``). P30 section 3's words; the tail on a way is the same sentence's other form.
WORKING_MAP_REFUSALS = {
    MARK_WAY: {"UNKNOWN_EDGE": "your map has no way {id}",
               "NO_POSITION": "mark_way needs you to say where you are first (localize)",
               "NOT_AT_EDGE": "mark_way is only for a way you are on or at an end of; you last said you are {position}"},
    MARK_PLACE: {"UNKNOWN_NODE": "your map has no node {id}",
                 "NO_POSITION": "mark_place needs you to say where you are first (localize)",
                 "NOT_AT_NODE": "mark_place is only for the node you last said you are at; you last said you are "
                                "{position}"},
    REMARK: {"UNKNOWN_NODE": "your map has no node or way {id}"},
}
WORKING_MAP_AT, WORKING_MAP_ON_WAY = "at {node}", "on way {edge}"
# The step's closing sentence with the working map's actions offered: its last clause, before the full stop.
WORKING_MAP_LINES = ", then your map's lines"
# The observe target "place" (P30 section 3): what the working map says about one node, served by the harness with the
# toolkit's ``working_map_text.place_answer``; its line among observe's targets and its two refusals ({id} as above).
PLACE_TARGET = "place"
PLACE_TARGET_WORDS = '"place" with value {"id": "<node id>"}: what your map says about that node'
PLACE_REFUSAL = 'place takes a value {"id": "<node id>"}'
PLACE_UNKNOWN = "your map has no node {id}"
# A step's actions as JSON Schema items: exactly one of {"walk": m > 0}, {"turn": d, 0 < |d| <= 180} or
# {"declare_arrival": "<evidence>"} (the longest walk depends on the harness: in words only).
STEP_ACTION_SCHEMAS = [
    {"type": "object", "properties": {"walk": {"type": "number", "exclusiveMinimum": 0}}, "required": ["walk"],
     "additionalProperties": False},
    {"type": "object", "properties": {"turn": {"type": "number", "minimum": -180, "maximum": 180, "not": {"const": 0}}},
     "required": ["turn"], "additionalProperties": False},
    {"type": "object", "properties": {"declare_arrival": {"type": "string", "pattern": r"\S"}},
     "required": ["declare_arrival"], "additionalProperties": False}]


def observe_parts(views: Sequence[str], view_width_deg: float | None, map_observable: bool,
                  tracked: bool = False) -> tuple[str, str]:
    """observe's text without its name (MIP appendix F.9), in two parts: what an attached tool says of its own targets
    goes between them (mip_nav's cells, O85). The views a look returns and their width come from the harness; the map
    sentence only when the trip gives a map. mip_nav's MCP description renders it from its trip's facts. ``tracked``:
    the tracked position is drawn on the map (P35): ``TRACKED_OBSERVE`` after the map sentence (refused while its words
    are switched off, and without a map)."""
    if not (views and view_width_deg):
        raise ValueError("observe's text needs the views a look returns and their width")
    if tracked:
        gate = tracked_position_offer_problems()
        if gate or not map_observable:
            raise ValueError("; ".join(gate) or "the tracked position is drawn on a map: observe offers none here")
    shown_map = ' target "map": the map you were given.' if map_observable else ""
    shown_map += TRACKED_OBSERVE if tracked else ""
    return (f'Look without moving. target "world": the robot\'s {count_noun(len(views), "camera view", in_words=True)} '
            f"now ({directions_words(views, last=', ')}; each {number(view_width_deg)} degrees wide), each labeled."
            f"{shown_map}", " Pure read \u2014 does not move the robot.")


def model_offer_problems(actions: Sequence[str]) -> list[str]:
    """Why these names (optional step actions, or registry tools) cannot be offered to a model (empty: they can): the
    working map's three actions while their switch is off (``WORKING_MAP_LOOP_WORDS_APPROVED`` False,
    ``WORKING_MAP_LOOP_GATE``; on since fw-35; the map as a list has a switch of its own, ``working_map_offer_problems``).
    Every other name's words are approved (open_door's since fw-32). Step's text (``step_parts``), a model's tool calls
    (``actions.ToolCalls`` by ``MODEL``), the tools a trip offers a role (``events.trip_start_data``,
    ``events.offered_tool_schemas``) and a harness's option check (mip_nav's ``check_options``) all ask it; and the
    owned map's tool ``map`` while its switch is off (``WORKING_GRAPH_WORDS_APPROVED`` False, ``WORKING_GRAPH_GATE``; on
    since fw-36); and the tracked position's ``at`` while its switch is off (``TRACKED_POSITION_WORDS_APPROVED`` False,
    ``TRACKED_POSITION_GATE``; on since fw-38, P35). Read at each call."""
    found = working_map_loop_offer_problems() if any(name in WORKING_MAP_ACTIONS for name in actions) else []
    if MAP in actions:
        found += working_graph_offer_problems()
    if AT in actions:                       # the tracked position's at (P35), while its switch is off
        found += tracked_position_offer_problems()
    if GO_TO in actions:                    # the go_to action and its registry tool (round 3 T5), while its switch is off
        found += go_to_offer_problems()
    if ODOMETRY in actions:                 # the odometry tool (W6), while its switch (or the line's) is off
        found += odometry_tool_offer_problems()
    if ASK_WHERE in actions:                # the ask_where tool (W6), while its switch is off
        found += ask_where_offer_problems()
    return found


# Registry tools a harness runs itself and no model is ever offered as a tool (round 3 T6, the review's F1): go_to's registry
# tool (``GO_TO_TOOL``), which mip_nav runs by HARNESS under step. Its description and argument texts are registry words that no
# owner approved: fw-42 approves step's go_to action (``go_to_model_words``), not them. So a role offered it as a tool is refused
# whatever any switch says, in ``HARNESS_ONLY_TOOL`` (read by no model). Step's go_to action is another name in another place
# (``step_actions``), governed by ``GO_TO_WORDS_APPROVED`` alone (``model_offer_problems``).
HARNESS_ONLY_TOOLS = (GO_TO,)
HARNESS_ONLY_TOOL = ("the registry tool {name} is run by a harness only (by HARNESS): its description and argument texts are "
                     "words no owner approved, so no model is offered it as a tool, whatever any switch says (MAINTAINING "
                     "4.23); step's {name} action is offered by step_actions, behind its own switch")


def model_tool_problems(names: Sequence[str]) -> list[str]:
    """Why these registry tools cannot be offered to a model as tools (empty: they can): a harness-only tool
    (``HARNESS_ONLY_TOOLS``, ``HARNESS_ONLY_TOOL``), whatever any switch says, then each name's switch
    (``model_offer_problems``). A model's tool calls (``actions.ToolCalls`` by ``MODEL``) and the tools a trip offers a role
    (``events.trip_start_data``'s ``tools``, ``events.offered_tool_schemas``) ask it; step's optional actions ask
    ``model_offer_problems`` alone. Read at each call."""
    return [HARNESS_ONLY_TOOL.format(name=n) for n in dict.fromkeys(names) if n in HARNESS_ONLY_TOOLS] + model_offer_problems(names)


# The working map's words (P30 section 1: the map as a list, ``mapnav_toolkit.working_map_words``, which the toolkit's
# ``working_map_text.compact_base`` renders). They are NEW words a model reads (MAINTAINING 9.3), drafted for the
# owner on P30, and approved for test rows on 11 Nov 2026 (docs/DECISIONS.md fw-35: the runs with and without the
# working map; not as the method's main row, whose default stays map_text parse). ``WORKING_MAP_WORDS_APPROVED`` is a
# switch: while it is False every way a model could be sent them asks ``working_map_offer_problems`` and is refused
# with its reason: mip_nav's
# ``map_text`` values ``list`` and ``list_xy``, at the harness's own option check (so the runner's plan, its dry and
# diagnostic runs and the harness's ``navigate`` are refused before any run folder or record is written; a sweep writes
# its own manifest, its first run is refused and it stops, with no run folder made) and when a trip is made
# (``mip_nav.trip.MipNavTrip``). The runner does not ask it itself (DECISIONS "Pending review").
WORKING_MAP_WORDS_APPROVED = True     # the working map's gate: the owner's yes for test rows, docs/DECISIONS.md fw-35 (P30, 9.3)
WORKING_MAP_GATE = ("the working map's words (the map as a list: its first line, its rows' ways, the named places, "
                    "the sentences on positions and on quoted names) are switched off (MAINTAINING 4.18, P30): no "
                    "model is sent the map as a list while mapnav_agent.tools.WORKING_MAP_WORDS_APPROVED is False "
                    "(the owner's yes for test rows is docs/DECISIONS.md fw-35)")


# The working map in the loop's words (P30 sections 2 and 3: the snapshot "Your map now", ``mapnav_toolkit.
# working_map_text.map_now``; the three actions' sentences and refusals and the step's closing clause, above; the
# observe target ``place``, its line, answer and refusals). NEW words a model reads (MAINTAINING 9.3), drafted for the
# owner on P30, behind this flag of their own: the owner's yes to the list (``WORKING_MAP_WORDS_APPROVED``) does not
# open them. True since the owner's yes for test rows (docs/DECISIONS.md fw-35, 11 Nov 2026); a switch, which a test
# turns off only by a patch in its own process. Asked by ``model_offer_problems`` for the three action names (so ``step_parts`` refuses them) and by
# ``working_map_loop_offer_problems``, which a harness asks for the snapshot and the target.
WORKING_MAP_LOOP_WORDS_APPROVED = True    # the loop's gate: the owner's yes for test rows, docs/DECISIONS.md fw-35 (P30, 9.3)
WORKING_MAP_LOOP_GATE = ("the working map in the loop's words (\"Your map now\", the actions mark_way, mark_place and "
                         "remark with their refusals, step's closing clause, observe's target \"place\") are switched "
                         "off (MAINTAINING 4.19, P30): no model is sent them while "
                         "mapnav_agent.tools.WORKING_MAP_LOOP_WORDS_APPROVED is False (the owner's yes for test rows is "
                         "docs/DECISIONS.md fw-35)")


def working_map_loop_offer_problems() -> list[str]:
    """Why the working map in the loop's words cannot be sent to a model (empty: they can): while they are switched off
    (``WORKING_MAP_LOOP_WORDS_APPROVED`` False, ``WORKING_MAP_LOOP_GATE``). Read at each call."""
    return [] if WORKING_MAP_LOOP_WORDS_APPROVED else [WORKING_MAP_LOOP_GATE]


def working_map_offer_problems() -> list[str]:
    """Why the working map's words cannot be sent to a model (empty: they can): while they are switched off
    (``WORKING_MAP_WORDS_APPROVED`` False, ``WORKING_MAP_GATE``). Read at each call, so a test turns it off only by
    patching the flag in its own process."""
    return [] if WORKING_MAP_WORDS_APPROVED else [WORKING_MAP_GATE]


# The owned map (P31, its wiring G2; mip_nav's ``working_map=graph``): the working graph of ``mapnav_toolkit.
# working_graph``, offered as a tool of its own, ``map`` (one call: a list of statements and at most one question,
# answered in the core's words, ``mapnav_toolkit.working_graph_words``), plus one line after each step that ran clean
# (where the agent last said it is and the metres the step tool reported since, in the core's words) and the clause
# step's closing sentence gains for it. Every text below is a word a model reads (MAINTAINING 9.3), written once here:
# the briefing's tool line and step's clause are P31 section 7's (page version 47) verbatim, which the owner approved on
# 11 Nov 2026 ("words approved"); the tool's description is that page's but for one sentence the G2 second fix pass adds,
# on how added ids are made (``MAP_DESCRIPTION_ADDED``); ``MAP_CALL_REFUSAL`` and its prefix are not on that page (new
# words of the wiring). Every text a graph run can send, as ``graph_model_words`` lists them, is approved for test rows
# (docs/DECISIONS.md fw-36: the runs with and without the owned map; not the method's main row, whose default stays
# working_map off), the list held by its sha256 there. Behind a switch of their own, ``WORKING_GRAPH_WORDS_APPROVED``,
# True since that yes: while it is False, ``model_offer_problems`` refuses the tool's name (so a trip_start row, the
# offered schemas and a harness's option check refuse it), step's clause is refused (``step_parts``), and a harness asks
# ``working_graph_offer_problems`` before each answer and each line it sends (MAINTAINING 4.20).
WORKING_GRAPH_WORDS_APPROVED = True       # the owned map's gate: the owner's yes for test rows, docs/DECISIONS.md fw-36 (P31, 9.3)
WORKING_GRAPH_GATE = ("the owned map's words (the map tool's name, description and schema, its answers and refusals, "
                      "mapnav_toolkit.working_graph_words, the line after a step and step's clause for it, the "
                      "briefing's tool line) are switched off (MAINTAINING 4.20, P31): no model is offered the map tool "
                      "or sent those words while mapnav_agent.tools.WORKING_GRAPH_WORDS_APPROVED is False (the owner's "
                      "yes for test rows is docs/DECISIONS.md fw-36)")
MAP = "map"                               # the tool's name (P31 section 7)
MAP_DESCRIPTION = (
    'Your own map: the reading of the map you were sent (its edges are your ways, by the same ids), which you keep '
    'correct as you travel. Ask it the way to a '
    'place: it keeps to what you have told it. It does not move the robot. One call: {"do": [statements], "ask": '
    'question}; either may be left out. Statements run in order and each is accepted or refused on its own; the answer '
    'says what changed. {"at": {"node": id}} (or {"way": id, "fraction": f}, or {"point": [x, y]} (pixels of your map '
    'picture, as localize takes them)) = where you are. '
    '{"add": {"way": [id, id]}} (or {"node": [x, y], "name": "..."}, or {"region": [ids], "name": "..."}) = something '
    'the map lacks. An added node or way is named x1, x2, and so on in order, a region g1, g2 (an id your map already '
    'has is skipped); the answer names it. {"move": {"node": id, "point": [x, y]}} = a place drawn in the wrong spot. {"set": {"on": id, '
    '"name": "kind", "value": "stairs", "known": "seen"}} = a fact ("known": map, seen, tried or guess; value null '
    'takes it off). {"judge": {"on": id, "for_me": "no", "why": "..."}} = whether this robot can use it (yes, no, '
    'unknown). {"retire": {"on": id}} = not there ("back": true restores it). {"rule": {"avoid": {"kind": "stairs"}, '
    '"why": "..."}} = avoid everything that has a fact ({"drop": ...} ends it). Ask {"here": true}: where you said you '
    'are, the metres walked since, the ways out. Ask {"way_to": "<node or place>"}: a way there that leaves out what you '
    'judged no and what your rules avoid.')
MAP_DESCRIPTION_ADDED = ("An added node or way is named x1, x2, and so on in order, a region g1, g2 (an id your map "
                         "already has is skipped); the answer names it.")      # NOT on P31: in MAP_DESCRIPTION after "lacks."
# NOT on P31 (G3's fix pass, 12 Nov 2026; approved for test rows with the rest, fw-36): a run on map_text parse reads the JSON's "edges" and its positions as
# fractions, so the description ties a way to an edge, after "you were sent", and says a point is pixels, at its first point
MAP_DESCRIPTION_EDGES = " (its edges are your ways, by the same ids)"
MAP_DESCRIPTION_PIXELS = " (pixels of your map picture, as localize takes them)"
MAP_BRIEFING_LINE = ("- map(do, ask): your own map of this place. You correct it as you travel and ask it the way; it "
                     "keeps to what you have told it.")
MAP_STEP_CLAUSE = ", then where you last said you are on your map"     # step's closing sentence, before its full stop
MAP_MOST_STATEMENTS = 16                  # the statements one map call may carry; more is one refusal of the call
MAP_REFUSAL_PREFIX = "map error: "        # NOT on P31: the start of a refusal of the whole call (observe's form)
# NOT on P31: the one refusal of a whole call: its do not a list, more than {most} statements, neither do nor ask given
# (a misnamed argument, which FastMCP drops, included; do [] with no ask too), or a call that is not plain JSON
MAP_CALL_REFUSAL = 'one call is {{"do": [statements], "ask": question}}: at most {most} statements, and at least one of the two'
# How the model's client shows the tool and its arguments, as the Claude CLI sends them (mip_nav's wire test holds both:
# the client's prefix mcp__<server>__ and FastMCP's schema of mip/tools/map2world/map.py, its top title the function's).
MAP_CLIENT_NAME = "mcp__env__" + MAP
MAP_SCHEMA = {"type": "object", "properties": {"do": {"default": None, "title": "Do"}, "ask": {"default": None, "title": "Ask"}},
              "title": "mapArguments"}
MAP_OVER = "the episode is over"          # MIP's inside.OVER, a map call's answer after the end (mip_nav holds them equal)
MAP_WORDS = ("MAP", "MAP_DESCRIPTION", "MAP_DESCRIPTION_ADDED", "MAP_DESCRIPTION_EDGES", "MAP_DESCRIPTION_PIXELS", "MAP_BRIEFING_LINE", "MAP_STEP_CLAUSE", "MAP_MOST_STATEMENTS", "MAP_REFUSAL_PREFIX",
             "MAP_CALL_REFUSAL", "MAP_CLIENT_NAME", "MAP_SCHEMA", "MAP_OVER")   # every word above: what map_words_sha256 hashes


def working_graph_offer_problems() -> list[str]:
    """Why the owned map's words cannot be offered or sent to a model (empty: they can): while they are switched off
    (``WORKING_GRAPH_WORDS_APPROVED`` False, ``WORKING_GRAPH_GATE``; on since fw-36, for test rows). Read at each call,
    so a test turns it off only by patching the flag in its own process."""
    return [] if WORKING_GRAPH_WORDS_APPROVED else [WORKING_GRAPH_GATE]


def map_call_refusal() -> str:
    """The words of a refused map call (``MAP_CALL_REFUSAL``'s cases), prefix and all."""
    return MAP_REFUSAL_PREFIX + MAP_CALL_REFUSAL.format(most=MAP_MOST_STATEMENTS)


READ_BY_MODEL = "model"    # an entry a model can read (graph_model_words' third field); any other value says why none can
_OPERATOR = "none: an operator's word (a seed, a log read back, a parameter)"
_HARNESS = "none: the harness's moved only (its answer is never sent, its refusal is a close error)"
_BEFORE = "none: refused before the core (the env refuses a do that is no list; map.py a value that is not plain JSON)"
_GIVEN = "none: the harness gives a call's stop, ref and writer"
_NO_JSON = "none: JSON holds no such value"
# The entries of the core's words module no model can read, each with why (``graph_model_words``; mip_nav's
# test_working_graph_run renders every other entry through the verb and none of these).
GRAPH_UNREAD = {"SEED_ID_TWICE": _OPERATOR, "SEED_ID_LONG": _OPERATOR, "NO_SUCH_PARAMETER": _OPERATOR,
                "BAD_TURN": _HARNESS, "BAD_WALKED": _HARNESS, "STEP_MOVED": _HARNESS, "STEP_TURN": _HARNESS,
                "STEP_TURN_NONE": _HARNESS, "STEP_WALK": _HARNESS, "STEP_WALK_NONE": _HARNESS,
                "SHAPES.moved": "none: a model's moved is refused as the harness's (WRITER) before its shape",
                "CALL_NOT_LIST": _BEFORE, "NOT_UTF8": _BEFORE, "NOT_FINITE": _BEFORE, "NOT_PLAIN": _BEFORE,
                "REFUSALS.STOP": _GIVEN, "REFUSALS.REF": _GIVEN, "WRITERS.seed": _GIVEN,
                "TYPES.tuple": _NO_JSON, "TYPE_OTHER": _NO_JSON,
                "TYPES.dict": "none: a mapping given where a statement's arguments go is echoed by its keys, not its type",
                "ELEMENT_REGION": "none: only nodes and ways are taken out or brought back (a region is named short)",
                "HERE_WALKED_UNKNOWN": "none: a walk's metres go unknown only when the trip's end cuts it, after which nothing is sent",
                "WAY_SINCE_UNKNOWN": "none: a walk's metres go unknown only when the trip's end cuts it, after which nothing is sent",
                "LENGTH_PX": "none: the parameter coordinates is off in every graph run (mip_nav's TripGraph)",
                "LENGTH_M": "none: the parameter metres is off in every graph run (mip_nav's TripGraph)",
                "GIVEN_MOST": "none: a bound (an echo's length in characters), not a word"}


def graph_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the owned map (mip_nav's ``working_map=graph``) can send, as ordered (name, text, reader)
    triples: the tool's name as the client shows it, its description, its schema as the client sends it (the client's
    bytes, in its key order), the briefing's line, step's clause, the call refusal, the answer after the end, then every
    entry of the core's words module (``mapnav_toolkit.working_graph_words.WORDS``: a mapping by key, a sequence by
    place, a number as its text). The reader is ``READ_BY_MODEL`` for an entry a model can read, else why none can
    (``GRAPH_UNREAD``: every ``LOG_`` entry too, an operator's). ``graph_model_words_sha256`` hashes the list."""
    from mapnav_toolkit import working_graph_words as core
    out = [("MAP_CLIENT_NAME", MAP_CLIENT_NAME), ("MAP_DESCRIPTION", MAP_DESCRIPTION),
           ("MAP_SCHEMA", json.dumps(MAP_SCHEMA, separators=(",", ":"))),
           ("MAP_BRIEFING_LINE", MAP_BRIEFING_LINE), ("MAP_STEP_CLAUSE", MAP_STEP_CLAUSE),
           ("MAP_CALL_REFUSAL", map_call_refusal()), ("MAP_OVER", MAP_OVER)]
    for name in core.WORDS:
        value = getattr(core, name)
        if isinstance(value, dict):
            out += [(f"{name}.{key}", str(text)) for key, text in value.items()]
        elif isinstance(value, (tuple, list)):
            out += [(f"{name}[{index}]", str(text)) for index, text in enumerate(value)]
        else:
            out.append((name, str(value)))
    return [(name, text, GRAPH_UNREAD.get(name, _OPERATOR if name.startswith("LOG_") else READ_BY_MODEL)) for name, text in out]


def graph_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``graph_model_words`` as a list of [name, text, reader] triples."""
    return canonical_sha256([list(entry) for entry in graph_model_words()])


def map_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of the map tool's own words (``MAP_WORDS``, by name), which the core's
    ``working_graph_text.words_sha256`` does not cover."""
    return canonical_sha256({name: globals()[name] for name in MAP_WORDS})


# The tracked position's words (P35, the coordinator's proposal; mip_nav's option position=tracked): step's ``at`` action
# (its sentence ``AT_SENTENCE`` and shape refusal ``AT_SHAPE``, above), its refusals, step's closing clause, observe's
# sentence on the drawn position and the line after a step (``tracked_line``; the numbers are the toolkit's pure tracker,
# ``mapnav_toolkit.tracked_position``). Words a model reads (MAINTAINING 9.3), drafted by the builder (T1): every text a
# tracked run can send, as ``tracked_model_words`` lists them, is approved for test rows (docs/DECISIONS.md fw-38: the runs
# with and without the tracked position; not the method's main row, whose default stays position off), the list held by
# its sha256 there. Behind a switch of their own, ``TRACKED_POSITION_WORDS_APPROVED``, True since that yes: while it is
# False, ``model_offer_problems`` refuses the at action (so step's text, a trip_start row and a harness's option check
# refuse it), and a harness asks ``tracked_position_offer_problems`` before each line and each marked picture it sends
# (MAINTAINING 4.21). A point outside the picture is refused in localize's words (``LOCALIZE_OUTSIDE``, approved with P24
# part C).
TRACKED_POSITION_WORDS_APPROVED = True    # the tracked position's gate: the owner's yes for test rows, docs/DECISIONS.md fw-38 (P35)
TRACKED_POSITION_GATE = ("the tracked position's words (step's at action with its sentence and refusals, step's closing "
                         "clause for it, the line after a step, observe's sentence on the position drawn on the map) are "
                         "switched off (MAINTAINING 4.21, P35): no model is offered position=tracked or sent those words "
                         "while mapnav_agent.tools.TRACKED_POSITION_WORDS_APPROVED is False (the owner's yes for test rows "
                         "is docs/DECISIONS.md fw-38)")
AT_FIRST = ('the first action of every step says where the robot is: {"at": {"point": [x, y], "facing": d}}, '
            '{"at": "tracked"} or {"at": "lost"}')
AT_ONCE = "at is the first action of a step, and only the first"
AT_FACING = "facing takes degrees clockwise from the top of your map picture, 0 <= d <= 360"
AT_NONE = ('there is no tracked position (you have given none, or you last said lost): give {"at": {"point": [x, y], '
           '"facing": d}} or {"at": "lost"}')
TRACKED_STEP_CLAUSE = ", then the robot's position as tracked on your map picture, or that none is tracked"     # step's closing sentence, before its full stop
TRACKED_OBSERVE = (" While the robot's tracked point is on your map picture, the map comes with it drawn on: a dot at the "
                   "point and a short arrow the way the robot faces.")         # observe's text, after its map sentence
TRACKED_LINE = ("Tracked by the robot's odometry from the position you gave: at [{x}, {y}] on your map picture, facing "
                "{facing} degrees; about {walked} m walked since you gave it.")
TRACKED_LINE_NO_SCALE = ("Tracked by the robot's odometry from the position you gave: facing {facing} degrees; about {walked} m "
                         "walked since you gave it. Your map has no scale bar the harness can read, so the point is not "
                         "tracked.")
TRACKED_OUTSIDE = " That point is outside your map picture."
TRACKED_CHECK = (" Your last position, carried to the moment you gave this one, was at [{x}, {y}] facing {facing} degrees, "
                 "about {walked} m walked: {px} pixels ({metres} m) from the point you gave; the facing you gave differs from "
                 "it by {turn} degrees (positive: clockwise).")
TRACKED_CHECK_NO_SCALE = (" Your last position, carried to the moment you gave this one, faced {facing} degrees, about {walked} m "
                          "walked; the facing you gave differs from it by {turn} degrees (positive: clockwise).")
TRACKED_LOST = "You said you do not know where the robot is: there is no tracked position."
# Every text above with where it is sent, in this order: what ``tracked_model_words`` lists (no word is drawn on a picture:
# the mark is a dot and an arrow, ``mapnav_agent.pictures.mark_position``).
TRACKED_WORDS = (("AT_SENTENCE", "step's description, among its actions ({W} and {H}: the map picture's size as sent)"),
                 ("TRACKED_STEP_CLAUSE", "step's description, its closing sentence, before the full stop"),
                 ("TRACKED_OBSERVE", "observe's description, after its map sentence"),
                 ("AT_SHAPE", "a refused step: an at whose value is no point and facing, tracked or lost"),
                 ("AT_FACING", "a refused step: a facing that is no number from 0 to 360"),
                 ("AT_FIRST", "a refused step: its first action is no at"),
                 ("AT_ONCE", "a refused step: an at after the first action"),
                 ("AT_NONE", "a refused step: at tracked with no tracked position"),
                 ("LOCALIZE_OUTSIDE", "a refused step: an at's point off the picture (localize's words, approved: P24 part C)"),
                 ("TRACKED_LINE", "the line after a step: the tracked point and facing"),
                 ("TRACKED_LINE_NO_SCALE", "the line after a step on a map with no scale bar"),
                 ("TRACKED_OUTSIDE", "the line after a step: after TRACKED_LINE, a tracked point off the picture"),
                 ("TRACKED_CHECK", "the line after a step: after the tracked line, a new fix while one was held"),
                 ("TRACKED_CHECK_NO_SCALE", "the line after a step: the same, on a map with no scale bar"),
                 ("TRACKED_LOST", "the line after a step that said lost"))


def tracked_position_offer_problems() -> list[str]:
    """Why the tracked position's words cannot be offered or sent to a model (empty: they can): while they are switched
    off (``TRACKED_POSITION_WORDS_APPROVED`` False, ``TRACKED_POSITION_GATE``; on since fw-38, for test rows). Read at each
    call, so a test turns it off only by patching the flag in its own process."""
    return [] if TRACKED_POSITION_WORDS_APPROVED else [TRACKED_POSITION_GATE]


def tracked_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the tracked position (mip_nav's ``position=tracked``) can send that a run without it does
    not, as ordered (name, text, where it is sent) triples (``TRACKED_WORDS``): the templates as written, their slots
    unfilled. ``tracked_model_words_sha256`` hashes the list."""
    return [(name, globals()[name], where) for name, where in TRACKED_WORDS]


def tracked_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``tracked_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in tracked_model_words()])


def tracked_line(tracked: Any, check: Any = None, *, lost: bool = False) -> str:
    """The line after a step under position=tracked, from the toolkit's numbers (``mapnav_toolkit.tracked_position``:
    ``Tracked`` after the step's moves and, after a new fix while one was held, its ``FixCheck``); ``lost``: the step said
    lost. Pixels and degrees whole, metres to a tenth, each rounded half away from zero (the owned map's rounding,
    ``working_map.round_half_up``); a facing that rounds to 360 is 0."""
    from mapnav_toolkit.tracked_position import facing_of
    from mapnav_toolkit.working_map import METRE_STEP, number_text, round_half_up, whole_px

    def degrees(value: float) -> str:
        return number_text(facing_of(round_half_up(value, "1")))

    def metres(value: float) -> str:
        return number_text(round_half_up(value, METRE_STEP))

    if lost:
        return TRACKED_LOST
    if tracked is None:
        raise ValueError("a line after a step needs a tracked position, or lost")
    if tracked.point is None:
        text = TRACKED_LINE_NO_SCALE.format(facing=degrees(tracked.facing), walked=metres(tracked.walked_m))
    else:
        text = TRACKED_LINE.format(x=whole_px(tracked.point[0]), y=whole_px(tracked.point[1]),
                                   facing=degrees(tracked.facing), walked=metres(tracked.walked_m))
        if not tracked.inside:
            text += TRACKED_OUTSIDE
    if check is not None:
        carried, turn = check.carried, number_text(round_half_up(check.facing_difference, "1"))
        if carried.point is None:
            text += TRACKED_CHECK_NO_SCALE.format(facing=degrees(carried.facing), walked=metres(check.walked_m), turn=turn)
        else:
            text += TRACKED_CHECK.format(x=whole_px(carried.point[0]), y=whole_px(carried.point[1]),
                                         facing=degrees(carried.facing), walked=metres(check.walked_m),
                                         px=whole_px(check.distance_px), metres=metres(check.distance_m), turn=turn)
    return text


# The odometry line's words (round 3 T3, the coordinator's draft; mip_nav's option odometry=line): step's closing clause, the line
# after a step (the robot's pose by its own odometry measured from the trip's start: ``odometry_line``, the numbers the
# toolkit's ``tracked_position.from_start``) and, with position=tracked too, the sentence after a fix's tracked line that says
# where the trip started by that fix (``odometry_start``, the toolkit's ``start_of``). Words a model reads (MAINTAINING 9.3),
# drafted by the coordinator: every text an odometry run can send that a run without it does not, as ``odometry_model_words``
# lists them, is approved for test rows (docs/DECISIONS.md fw-40: the runs with and without the odometry line; not the method's
# main row, whose default stays odometry off), the list held by its sha256 there. Behind a switch of their own,
# ``ODOMETRY_WORDS_APPROVED``, True since that yes: while it is False, step's text with the clause (``step_parts``), mip_nav's
# option check, its trip, navigate and the overrides refuse ``odometry=line`` in ``ODOMETRY_GATE``, and a harness asks
# ``odometry_offer_problems`` before each line it sends (MAINTAINING 4.22).
ODOMETRY_WORDS_APPROVED = True      # the odometry line's gate: the owner's yes for test rows, docs/DECISIONS.md fw-40 (round 3 T4)
ODOMETRY_GATE = ("the odometry line's words (step's closing clause for it, the line after a step, the trip's start said "
                 "after a fix) are switched off (MAINTAINING 4.22, round 3 T3): no model is offered odometry=line or sent "
                 "those words while mapnav_agent.tools.ODOMETRY_WORDS_APPROVED is False (the owner's yes for test rows is "
                 "docs/DECISIONS.md fw-40)")
ODOMETRY_STEP_CLAUSE = ", then where the robot is by its own odometry, measured from where the trip started"   # step's closing sentence, before its full stop
ODOMETRY_LINE = ("By the robot's own odometry, it is now {ahead_m} m {ahead_or_behind} and {right_m} m to the {right_or_left}, "
                 "measured from where the trip started (ahead is the way it first faced), facing {facing} degrees clockwise "
                 "from the way it first faced.")
ODOMETRY_AHEAD, ODOMETRY_BEHIND, ODOMETRY_RIGHT, ODOMETRY_LEFT = "ahead", "behind", "right", "left"
ODOMETRY_START = (" By the position you gave, the trip started at [{x}, {y}] on your map picture, and the way the robot first "
                  "faced is {facing} degrees clockwise from the top of the picture.")
ODOMETRY_START_NO_SCALE = (" By the position you gave, the way the robot first faced is {facing} degrees clockwise from the top "
                           "of the picture.")
ODOMETRY_START_OUTSIDE = " That starting point is outside your map picture."
ODOMETRY_BREAK = "\n"     # the line follows the text sent before it in the same part of the step's result (step.py sends one)
# Every text above with where it is sent, in this order: what ``odometry_model_words`` lists.
ODOMETRY_WORDS = (("ODOMETRY_STEP_CLAUSE", "step's description, its closing sentence, before the full stop (after the tracked "
                                           "position's or a working map's clause when one is offered)"),
                  ("ODOMETRY_LINE", "the line after a step: the robot's pose by its odometry from the trip's start"),
                  ("ODOMETRY_AHEAD", "the line's word for a distance along the way the robot first faced, 0 included"),
                  ("ODOMETRY_BEHIND", "the line's word for a distance against that way"),
                  ("ODOMETRY_RIGHT", "the line's word for a distance to the right of that way, 0 included"),
                  ("ODOMETRY_LEFT", "the line's word for a distance to its left"),
                  ("ODOMETRY_BREAK", "the step's result: between the text before the line (the tracked position's line, a "
                                     "working map's) and the line"),
                  ("ODOMETRY_START", "with position=tracked, after a fix's tracked line: where the trip started by the fix"),
                  ("ODOMETRY_START_NO_SCALE", "the same on a map with no scale bar"),
                  ("ODOMETRY_START_OUTSIDE", "after ODOMETRY_START, a starting point off the picture"))


def odometry_offer_problems() -> list[str]:
    """Why the odometry line's words cannot be offered or sent to a model (empty: they can): while they are switched off
    (``ODOMETRY_WORDS_APPROVED`` False, ``ODOMETRY_GATE``; on since fw-40, for test rows). Read at each call, so a test turns it
    off only by patching the flag in its own process."""
    return [] if ODOMETRY_WORDS_APPROVED else [ODOMETRY_GATE]


def odometry_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the odometry line (mip_nav's ``odometry=line``) can send that a run without it does not, as ordered
    (name, text, where it is sent) triples (``ODOMETRY_WORDS``): the templates as written, their slots unfilled.
    ``odometry_model_words_sha256`` hashes the list."""
    return [(name, globals()[name], where) for name, where in ODOMETRY_WORDS]


def odometry_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``odometry_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in odometry_model_words()])


def _signed_metres(value: float, positive: str, negative: str) -> tuple[str, str]:
    """A distance to one decimal, half away from zero, and its word: a value that rounds to zero is "0.0" with ``positive``."""
    from mapnav_toolkit.working_map import METRE_STEP, round_half_up
    rounded = round_half_up(value, METRE_STEP)
    return f"{abs(rounded):.1f}", negative if rounded < 0 else positive


def odometry_line(pose: Any) -> str:
    """The line after a step under odometry=line, from the toolkit's numbers (``tracked_position.FromStart``): metres to one decimal
    with their words (a rounded zero is "0.0 m ahead", "0.0 m to the right"), the facing in whole degrees 0 to 359, each rounded
    half away from zero (as ``tracked_line``)."""
    from mapnav_toolkit.tracked_position import facing_of
    from mapnav_toolkit.working_map import number_text, round_half_up
    ahead, ahead_word = _signed_metres(pose.ahead_m, ODOMETRY_AHEAD, ODOMETRY_BEHIND)
    right, right_word = _signed_metres(pose.right_m, ODOMETRY_RIGHT, ODOMETRY_LEFT)
    return ODOMETRY_LINE.format(ahead_m=ahead, ahead_or_behind=ahead_word, right_m=right, right_or_left=right_word,
                                facing=number_text(facing_of(round_half_up(pose.facing, "1"))))


def odometry_start(start: Any) -> str:
    """The sentence after a fix's tracked line under odometry=line and position=tracked, from the toolkit's ``tracked_position.Start``:
    the start point in whole pixels (none without a scale) and the facing in whole degrees, rounded as ``tracked_line``; a point
    off the picture is said, never clipped."""
    from mapnav_toolkit.tracked_position import facing_of
    from mapnav_toolkit.working_map import number_text, round_half_up, whole_px
    facing = number_text(facing_of(round_half_up(start.facing, "1")))
    if start.point is None:
        return ODOMETRY_START_NO_SCALE.format(facing=facing)
    text = ODOMETRY_START.format(x=whole_px(start.point[0]), y=whole_px(start.point[1]), facing=facing)
    return text + ("" if start.inside else ODOMETRY_START_OUTSIDE)


# The odometry tool's words (W6, the clean round of Dec 2026: one skill as its own MCP tool, the example of the design in the W6
# report; mip_nav's option odometry=tool): the tool's description as it is offered (``ODOMETRY_DESCRIPTION``) and the briefing's line
# for it in its list of tools (``ODOMETRY_BRIEFING_LINE``); its answer is the odometry line (``odometry_line``), approved for test
# rows (fw-40). Words a model reads (MAINTAINING 9.3): every text a run with the tool can send that a run without the option does
# not, as ``odometry_tool_model_words`` lists them. NOT approved: behind a switch of their own, ``ODOMETRY_TOOL_WORDS_APPROVED``,
# False until the owner's yes: while it is False, mip_nav's option check, its trip, navigate, the overrides and the env's verb refuse
# ``odometry=tool`` in ``ODOMETRY_TOOL_GATE``; the line's own gate (``odometry_offer_problems``) holds it too.
ODOMETRY = "odometry"                    # the tool's name
ODOMETRY_TOOL_WORDS_APPROVED = False     # the odometry tool's gate: closed until the owner's yes (W6)
ODOMETRY_TOOL_GATE = ("the odometry tool's words (its description, the briefing's line for it) are switched off (MAINTAINING 9.3; "
                      "W6, the clean round): no model is offered odometry=tool while "
                      "mapnav_agent.tools.ODOMETRY_TOOL_WORDS_APPROVED is False")
ODOMETRY_DESCRIPTION = ("Where the robot is by its own odometry, measured from where the trip started: the metres ahead or behind "
                        "and to the right or left of the way it first faced, and the way it faces now. It does not move the robot "
                        "and takes no arguments.")
ODOMETRY_BRIEFING_LINE = "- odometry(): where the robot is by its own odometry, measured from where the trip started."
ODOMETRY_TOOL_WORDS = (("ODOMETRY_DESCRIPTION", "the odometry tool's description, as the tool is offered"),
                       ("ODOMETRY_BRIEFING_LINE", "the briefing's list of tools, after step's line (and the map tool's)"),
                       ("ODOMETRY_LINE", "the tool's answer: the robot's pose by its odometry from the trip's start (fw-40's)"),
                       ("ODOMETRY_AHEAD", "the answer's word for a distance along the way the robot first faced, 0 included"),
                       ("ODOMETRY_BEHIND", "the answer's word for a distance against that way"),
                       ("ODOMETRY_RIGHT", "the answer's word for a distance to the right of that way, 0 included"),
                       ("ODOMETRY_LEFT", "the answer's word for a distance to its left"))


def odometry_tool_offer_problems() -> list[str]:
    """Why the odometry tool cannot be offered or answered (empty: it can): its answer's gate (``odometry_offer_problems``), then its
    own (``ODOMETRY_TOOL_WORDS_APPROVED`` False: ``ODOMETRY_TOOL_GATE``). Read at each call, so a test turns it on only by patching
    the flag in its own process."""
    return odometry_offer_problems() + ([] if ODOMETRY_TOOL_WORDS_APPROVED else [ODOMETRY_TOOL_GATE])


def odometry_tool_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the odometry tool can send that a run without the option does not, as ordered (name, text, where it is
    sent) triples (``ODOMETRY_TOOL_WORDS``): the templates as written. ``odometry_tool_model_words_sha256`` hashes the list."""
    return [(name, globals()[name], where) for name, where in ODOMETRY_TOOL_WORDS]


def odometry_tool_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``odometry_tool_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in odometry_tool_model_words()])


# The ask_where tool's words (W6, the clean round of Dec 2026, the coordinator's request; mip_nav's option ask_where=<questions> in its
# labelled oracle row oracle-ask-where): the robot asks a person nearby where it is on its map and which way it faces, a few times at
# most. The answer is the oracle level's told position (mip's ``inside.POSITION``, O75's words, approved, formatted by MIP's own
# module from the relay's pose read, which the level's drawing places: O102), then how many questions are left
# (``ASK_WHERE_LEFT``); once none is left, the call reads nothing and says so (``ASK_WHERE_NONE_LEFT``). Words a model reads
# (MAINTAINING 9.3): every text a run with the tool can send that a run of setting U does not, but the told position, as
# ``ask_where_model_words`` lists them. In use since 18 Dec 2026 by the decision of the lead of the repair (docs/DECISIONS.md
# fw-65, and fw-66 for the words as they are since 19 Dec 2026: not the owner's own yes to these words), behind a switch of their
# own, ``ASK_WHERE_WORDS_APPROVED``: while it is False,
# mip_nav's option check, its trip, navigate, the overrides and the env's verb refuse any ask_where above 0 in ``ASK_WHERE_GATE``.
ASK_WHERE = "ask_where"                  # the tool's name
ASK_WHERE_WORDS_APPROVED = True          # the ask_where tool's gate: open, docs/DECISIONS.md fw-65 (decided by the repair's lead)
ASK_WHERE_GATE = ("the ask_where tool's words (its description, the briefing's line and rule for it, the count of questions left) are "
                  "switched off (MAINTAINING 9.3; W6, the clean round): no model is offered ask_where while "
                  "mapnav_agent.tools.ASK_WHERE_WORDS_APPROVED is False (the decision that opened it is docs/DECISIONS.md "
                  "fw-65)")
ASK_WHERE_DESCRIPTION = ("Ask a person nearby where you are on the map and which way you face. It takes no arguments and does not "
                         "move the robot. You can ask only a limited number of times; each answer says how many questions are left.")
ASK_WHERE_BRIEFING_LINE = ("- ask_where(): ask a person nearby where you are on the map and which way you face; questions you can "
                           "ask in this trip: {questions}.")
# The row's own form of the briefing's last rule (MIP's ``rule_autonomous``: "... nobody can answer questions."): beside a tool that
# asks a person, that rule is false, and a model that keeps it never asks (found by reading the row's start words as rendered,
# 19 Dec 2026; docs/DECISIONS.md fw-66). It is that rule with the tool named as the one way to an answer; a test holds the two alike.
ASK_WHERE_AUTONOMY_RULE = "- Work autonomously until you declare arrival; nobody can answer questions except through ask_where."
ASK_WHERE_LEFT = "Questions left: {left}."
ASK_WHERE_NONE_LEFT = "You have no questions left; nobody was asked."
ASK_WHERE_WORDS = (("ASK_WHERE_DESCRIPTION", "the ask_where tool's description, as the tool is offered"),
                   ("ASK_WHERE_BRIEFING_LINE", "the briefing's list of tools, after step's line (and the odometry tool's), "
                                               "{questions} the run's count"),
                   ("ASK_WHERE_AUTONOMY_RULE", "the briefing's last rule, in the place of the rule that nobody can answer "
                                               "questions"),
                   ("ASK_WHERE_LEFT", "the answer's last part, after the told position (O75's words): the questions left"),
                   ("ASK_WHERE_NONE_LEFT", "the answer to a question past the count: nothing is read"))


def ask_where_offer_problems() -> list[str]:
    """Why the ask_where tool cannot be offered or answered (empty: it can): ``ASK_WHERE_WORDS_APPROVED`` False
    (``ASK_WHERE_GATE``). Read at each call, so a test turns it off by patching the flag in its own process."""
    return [] if ASK_WHERE_WORDS_APPROVED else [ASK_WHERE_GATE]


def ask_where_briefing_line(questions: int) -> str:
    """The briefing's line for the tool, with the run's count of questions (a whole number, 1 or more)."""
    if isinstance(questions, bool) or not isinstance(questions, int) or questions < 1:
        raise ValueError(f"ask_where's count of questions is a whole number of 1 or more, not {questions!r}")
    return ASK_WHERE_BRIEFING_LINE.format(questions=questions)


def ask_where_left(left: int) -> str:
    """The answer's count of the questions left after it (a whole number, 0 or more)."""
    if isinstance(left, bool) or not isinstance(left, int) or left < 0:
        raise ValueError(f"the questions left are a whole number of 0 or more, not {left!r}")
    return ASK_WHERE_LEFT.format(left=left)


def ask_where_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the ask_where tool can send that a run of setting U does not, but the told position (O75's), as
    ordered (name, text, where it is sent) triples (``ASK_WHERE_WORDS``): the templates as written. ``ask_where_model_words_sha256``
    hashes the list."""
    return [(name, globals()[name], where) for name, where in ASK_WHERE_WORDS]


def ask_where_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``ask_where_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in ask_where_model_words()])


# The go_to action's words (round 3 T5, the coordinator's draft from proposal P34; mip_nav's option go_to=point): step's sentence for
# it among the optional actions (``GO_TO_SENTENCE``, with {max} and {stop} filled by ``go_to_metres``), its shape in the line of an
# unknown action (``GO_TO_SHAPE``), its refusals, and the key of the distance in its entry of step's result. Words a model reads
# (MAINTAINING 9.3): every text a go_to run can send that a run without it does not, as ``go_to_model_words`` lists them, is
# approved for test rows (docs/DECISIONS.md fw-42: the runs with and without go_to=point; not the method's main row, whose default
# stays go_to off), the list held by its sha256 there. Behind a switch of their own, ``GO_TO_WORDS_APPROVED``, True since that yes:
# while it is False, step's text with the action (``step_parts``, through ``model_offer_problems``), the trip's first row
# (``events.trip_start_data``), mip_nav's option check, its trip, navigate and the overrides refuse ``go_to=point`` in
# ``GO_TO_GATE``, and a harness asks ``go_to_offer_problems`` before each go_to it runs (MAINTAINING 4.23).
GO_TO_WORDS_APPROVED = True         # the go_to action's gate: the owner's yes for test rows, docs/DECISIONS.md fw-42 (round 3 T6)
GO_TO_GATE = ("the go_to action's words (step's sentence for it, its shape, its refusals, the keys measured_m and left_m of its result) are "
              "switched off (MAINTAINING 4.23, round 3 T5, P34): no model is offered go_to=point or sent those words while "
              "mapnav_agent.tools.GO_TO_WORDS_APPROVED is False (the owner's yes for test rows is docs/DECISIONS.md fw-42)")
GO_TO_METER, GO_TO_METERS = "meter", "meters"     # {max} and {stop}: a number of metres and its word, "1 meter", "1.5 meters"
GO_TO_NO_LOOK = ("go_to works only from your last look, with nothing after it that moves the robot or changes the scene: observe "
                 "the world, then put go_to before any walk, turn or other go_to of the step")
GO_TO_VIEW = "view must be one of your last look's views: {views}"
GO_TO_VIEW_JOIN = ", "              # between the views GO_TO_VIEW names, in the look's order
GO_TO_POINT = "point must be inside that picture, {width} by {height} pixels"
GO_TO_NO_DEPTH = "the robot's depth camera measures nothing at that point: mark a point on the ground or on an object"
GO_TO_MEASURED = "measured_m"       # the key of the measured distance in go_to's entry of step's result
GO_TO_LEFT = "left_m"               # the key of the distance from the robot to the point where it stopped, by odometry (after walked_m)
GO_TO_AFTER = ("walk", "turn", GO_TO)     # the actions after which a go_to of the same step has no fresh look (``step_problems``)
# Every text above that a model can read, with where it is sent, in this order: what ``go_to_model_words`` lists.
GO_TO_WORDS = (("GO_TO_SENTENCE", "step's description, among its optional actions ({max}: the longest go_to, {stop}: the "
                                  "controller's stop distance, each a number and GO_TO_METER or GO_TO_METERS)"),
               ("GO_TO_METER", "after the number of {max} or {stop} when it is 1"),
               ("GO_TO_METERS", "after the number of {max} or {stop} when it is not 1"),
               ("GO_TO_SHAPE", "step's refusal of an unknown action: go_to's shape among the actions it lists"),
               ("GO_TO_SHAPE_REFUSAL", "step's refusal of a go_to whose value is not that shape"),
               ("GO_TO_NO_LOOK", "step's refusal of a go_to with no look since the robot last moved or turned (by the step's "
                                 "list, before anything runs, or by the action when it comes)"),
               ("GO_TO_VIEW", "step's refusal of a go_to whose view is not one of the last look's ({views}: their directions)"),
               ("GO_TO_VIEW_JOIN", "between the views GO_TO_VIEW names"),
               ("GO_TO_POINT", "step's refusal of a point off that picture as sent ({width} by {height}: its size)"),
               ("GO_TO_NO_DEPTH", "step's refusal of a point where the depth camera has no return"),
               ("GO_TO_MEASURED", "the key of go_to's entry in step's result that holds the measured distance"),
               ("GO_TO_LEFT", "the key of go_to's entry in step's result that holds the distance from the robot to the point "
                              "where it stopped, by odometry"))


def go_to_offer_problems() -> list[str]:
    """Why the go_to action's words cannot be offered or sent to a model (empty: they can): while they are switched off
    (``GO_TO_WORDS_APPROVED`` False, ``GO_TO_GATE``; on since fw-42, for test rows). Read at each call, so a test turns it off only
    by patching the flag in its own process."""
    return [] if GO_TO_WORDS_APPROVED else [GO_TO_GATE]


def go_to_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the go_to action (mip_nav's ``go_to=point``) can send that a run without it does not, as ordered (name,
    text, where it is sent) triples (``GO_TO_WORDS``): the templates as written, their slots unfilled. ``go_to_model_words_sha256``
    hashes the list."""
    return [(name, globals()[name], where) for name, where in GO_TO_WORDS]


def go_to_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``go_to_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in go_to_model_words()])


def go_to_metres(value: float) -> str:
    """A number of metres as GO_TO_SENTENCE's {max} and {stop} say it: the number (``prompt_text.number``) and its word,
    ``GO_TO_METER`` for exactly 1, else ``GO_TO_METERS``."""
    text = number(value)
    return f"{text} {GO_TO_METER if text == '1' else GO_TO_METERS}"


def go_to_sentence(max_m: float, stop_m: float) -> str:
    """step's sentence for go_to, its {max} the longest go_to and its {stop} the controller's stop distance (``go_to_metres``)."""
    if not (is_number(max_m) and max_m > 0 and is_number(stop_m) and stop_m >= 0):
        raise ValueError(f"go_to's sentence states its longest walk (> 0) and its stop distance (>= 0), not {max_m!r} and {stop_m!r}")
    return GO_TO_SENTENCE.replace("{max}", go_to_metres(max_m)).replace("{stop}", go_to_metres(stop_m))


def go_to_view_refusal(views: Sequence[str]) -> str:
    """GO_TO_VIEW with the last look's views (their directions, as written in its pictures), in its order."""
    return GO_TO_VIEW.replace("{views}", GO_TO_VIEW_JOIN.join(views))


def go_to_point_refusal(width: int, height: int) -> str:
    """GO_TO_POINT with the picture's size as sent."""
    return GO_TO_POINT.replace("{width}", str(width)).replace("{height}", str(height))


def go_to_shape_problem(value: Any) -> str | None:
    """What is wrong with the shape of a go_to's value, in its refusal's words (``GO_TO_SHAPE_REFUSAL``), or None: an object of
    exactly ``view`` (a text that is more than spaces) and ``point`` (two finite numbers; a list, or a tuple as a frozen request
    holds it). Which views the last look has, and the picture's size, are the harness's to say (``GO_TO_VIEW``, ``GO_TO_POINT``)."""
    if not (isinstance(value, Mapping) and set(value) == {"view", "point"}):
        return GO_TO_SHAPE_REFUSAL
    view, point = value["view"], value["point"]
    if not (isinstance(view, str) and view.strip()):
        return GO_TO_SHAPE_REFUSAL
    if not (isinstance(point, (list, tuple)) and len(point) == 2 and all(is_number(v) for v in point)):
        return GO_TO_SHAPE_REFUSAL
    return None


# A declared arrival that is measured (round 3 T8; mip_nav's option arrival_mark=depth, the coordinator's draft from the review page's
# proposal of 15 Nov 2026): the declaration carries a mark, a point in one picture of the last look (go_to's view and point, read by
# the same code), and the harness measures how far that point is from the robot by the depth camera, with no motion
# (``PointController.target``). Within the radius step's words state (``arrival_m``) the declaration stands and ends the trip as a
# declared arrival ends it today; farther, it is refused, nothing ends, and the step's result says the measured distance. Its words:
# step's sentence for the declaration in the place of the base one (``ARRIVAL_MARK_SENTENCE``, {arrival} filled by ``go_to_metres``),
# the declaration's shape in the line of an unknown action, its refusals, and the key of the distance in a refused entry. Words a
# model reads (MAINTAINING 9.3): every text an arrival_mark run can send that a run without it does not, as
# ``arrival_mark_model_words`` lists them, approved for test rows (docs/DECISIONS.md fw-45: the runs with and without
# arrival_mark=depth; not the method's main row, whose default stays arrival_mark off), the list held by its sha256 there. Behind a
# switch of their own, ``ARRIVAL_MARK_WORDS_APPROVED``, True since that yes: while it is False, step's text with the mark
# (``step_parts``), mip_nav's option check, its trip, navigate and the overrides refuse ``arrival_mark=depth`` in
# ``ARRIVAL_MARK_GATE``, and a harness asks ``arrival_mark_offer_problems`` before each declaration it measures (MAINTAINING 4.24).
ARRIVAL_MARK_WORDS_APPROVED = True      # the measured arrival's gate: the owner's yes for test rows, docs/DECISIONS.md fw-45 (round 3 T9)
ARRIVAL_MARK_GATE = ("the measured arrival's words (step's sentence for the declaration with a mark, its shape, its refusals, the key "
                     "measured_m of a refused declaration) are switched off (MAINTAINING 4.24, round 3 T8): no model is offered "
                     "arrival_mark=depth or sent those words while mapnav_agent.tools.ARRIVAL_MARK_WORDS_APPROVED is False (the "
                     "owner's yes for test rows is docs/DECISIONS.md fw-45)")
ARRIVAL_MARK_SHAPE = '{"declare_arrival": {"evidence": "<what shows you are there>", "view": "<view>", "point": [x, y]}}'
ARRIVAL_MARK_SENTENCE = (ARRIVAL_MARK_SHAPE + " = ENDS the episode when the point you mark is within {arrival} of the robot by its "
                         "depth camera. Mark the nearest part of the destination itself in one picture of your last look: view is "
                         "that picture's direction as it is written in the picture, and point is in pixels of the picture as you "
                         "were sent it, x right and y down. If the point is farther, the declaration is refused, the result gives "
                         "measured_m, and the episode goes on. It needs a look since the robot last moved, turned or opened a door, "
                         "so it stands alone in its step or after actions that do none of these.")
# The briefing's line for step (MIP's prompts/fragments/map2world.yaml ``step_line``) names the plain declaration: under the option
# its declaration's clause is this one instead (mip_nav overrides the line on the command line; MIP's file stays byte for byte).
ARRIVAL_MARK_STEP_LINE = (ARRIVAL_MARK_SHAPE + " = declare you have reached the destination, with a point you mark on it in one "
                          "picture of your last look; it permanently ends the episode when that point is within {arrival} of the "
                          "robot by its depth camera.")
ARRIVAL_MARK_SHAPE_REFUSAL = 'declare_arrival takes {"evidence": "<what shows you are there>", "view": "<view>", "point": [x, y]}'
ARRIVAL_MARK_NO_LOOK = ("declare_arrival works only from your last look, with nothing after it that moves the robot or changes the "
                        "scene: observe the world first")
ARRIVAL_MARK_NO_DEPTH = "the robot's depth camera measures nothing at that point: mark a point on the destination itself"
ARRIVAL_MARK_TOO_FAR = ("the point you marked is {measured} from the robot by its depth camera; an arrival is declared within "
                        "{arrival}. The episode goes on.")
# The actions after which a declaration of the same step has no fresh look (``step_problems``): those that move the robot, and the
# door action, which changes the scene the look shows (``ActionTools.open_door`` voids the look).
ARRIVAL_MARK_AFTER = ("walk", "turn", GO_TO, OPEN_DOOR)
# Every text a model can read under the option, with where it is sent, in this order: what ``arrival_mark_model_words`` lists. The
# unit words, the view's and the point's refusals and the key measured_m are go_to's own strings, listed here too.
ARRIVAL_MARK_WORDS = (
    ("ARRIVAL_MARK_SENTENCE", "step's description, in the place of the base declaration's sentence ({arrival}: the arrival radius "
                              "step states, a number and GO_TO_METER or GO_TO_METERS)"),
    ("ARRIVAL_MARK_STEP_LINE", "the briefing's line for step (the system prompt), in the place of its plain declaration's clause "
                               "({arrival}: as in ARRIVAL_MARK_SENTENCE)"),
    ("GO_TO_METER", "after the number of {arrival} or {measured} when it is 1"),
    ("GO_TO_METERS", "after the number of {arrival} or {measured} when it is not 1"),
    ("ARRIVAL_MARK_SHAPE", "step's refusal of an unknown action: the declaration's shape, last among the actions it lists"),
    ("ARRIVAL_MARK_SHAPE_REFUSAL", "step's refusal of a declaration whose value is not that shape (the plain text form too)"),
    ("ARRIVAL_MARK_NO_LOOK", "step's refusal of a declaration with no look since the robot last moved, turned or opened a door (by "
                             "the step's list, before anything runs, or by the robot's state, at the check or at the action)"),
    ("GO_TO_VIEW", "step's refusal of a declaration whose view is not one of the last look's ({views}: their directions)"),
    ("GO_TO_VIEW_JOIN", "between the views GO_TO_VIEW names"),
    ("GO_TO_POINT", "step's refusal of a declaration whose point is off that picture as sent ({width} by {height}: its size)"),
    ("ARRIVAL_MARK_NO_DEPTH", "step's refusal of a declaration whose point has no range by the depth camera (no return there, so "
                              "no range or one from level ground alone)"),
    ("ARRIVAL_MARK_TOO_FAR", "the refusal in step's result of a declaration whose range, told to one decimal, is more than the radius "
                             "({measured}: that range as told, {arrival}: the radius, each a number and GO_TO_METER or "
                             "GO_TO_METERS)"),
    ("GO_TO_MEASURED", "the key of a refused declaration's entry in step's result that holds the measured distance"))


def arrival_mark_offer_problems() -> list[str]:
    """Why the measured arrival's words cannot be offered or sent to a model (empty: they can): while they are switched off
    (``ARRIVAL_MARK_WORDS_APPROVED`` False, ``ARRIVAL_MARK_GATE``; on since fw-45, for test rows). Read at each call, so a test turns
    it off only by patching the flag in its own process."""
    return [] if ARRIVAL_MARK_WORDS_APPROVED else [ARRIVAL_MARK_GATE]


def arrival_mark_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the measured arrival (mip_nav's ``arrival_mark=depth``) can send that a run without it does not, as
    ordered (name, text, where it is sent) triples (``ARRIVAL_MARK_WORDS``): the templates as written, their slots unfilled.
    ``arrival_mark_model_words_sha256`` hashes the list."""
    return [(name, globals()[name], where) for name, where in ARRIVAL_MARK_WORDS]


def arrival_mark_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``arrival_mark_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in arrival_mark_model_words()])


def arrival_mark_sentence(arrival_m: float) -> str:
    """step's sentence for the declaration with a mark, its {arrival} the radius step states (``go_to_metres``)."""
    if arrival_mark_radius_problem(arrival_m):
        raise ValueError(arrival_mark_radius_problem(arrival_m))
    return ARRIVAL_MARK_SENTENCE.replace("{arrival}", go_to_metres(arrival_m))


def arrival_mark_step_line(arrival_m: float) -> str:
    """The briefing's declaration clause under the option, its {arrival} the radius step states (``go_to_metres``)."""
    if arrival_mark_radius_problem(arrival_m):
        raise ValueError(arrival_mark_radius_problem(arrival_m))
    return ARRIVAL_MARK_STEP_LINE.replace("{arrival}", go_to_metres(arrival_m))


# A radius the measured arrival can judge by (round 3 T8, the review's N1): the number told decides (``arrival_mark_verdict``), and it
# has one decimal, so the radius must be a number of meters with at most one decimal, written as it is (``prompt_text.number``).
# Read by no model: the plan's check, navigate and the trip refuse a run with another radius in it, before the trip.
ARRIVAL_MARK_RADIUS = ("arrival_mark depth compares the range it tells, to one decimal, with the arrival radius: the radius must be a "
                       "number of meters above 0 with at most one decimal, not {radius!r}")


def arrival_mark_radius_problem(arrival_m: Any) -> str | None:
    """Why the measured arrival cannot judge by this radius (``ARRIVAL_MARK_RADIUS``), or None: a finite number above 0 with at most one
    decimal, which ``number`` writes as it is (no exponent)."""
    ok = (is_number(arrival_m) and arrival_m > 0 and round(float(arrival_m), 1) == float(arrival_m)
          and number(float(arrival_m)) == f"{float(arrival_m):.1f}".removesuffix(".0"))
    return None if ok else ARRIVAL_MARK_RADIUS.format(radius=arrival_m)


def arrival_mark_told(measured_m: float) -> int | float:
    """A measured range as step's result tells it, and as the rule compares it: to one decimal (Python's ``round`` of the binary
    value), a whole number without its ".0" (as walk's metres)."""
    return whole_number(round(float(measured_m), 1))


def arrival_mark_too_far(measured_m: float, arrival_m: float) -> str:
    """ARRIVAL_MARK_TOO_FAR with the measured range as told (``arrival_mark_told``) and the radius, each with its unit word."""
    return (ARRIVAL_MARK_TOO_FAR.replace("{measured}", go_to_metres(arrival_mark_told(measured_m)))
            .replace("{arrival}", go_to_metres(arrival_m)))


ARRIVAL_MARK_VERDICTS = ("no_depth", "stands", "too_far")


def arrival_mark_verdict(measured_m: Any, arrival_m: float) -> str:
    """The rule (round 3 T8, the coordinator's R1 and the review's N2): a range that is not a finite number above 0 is no depth
    ("no_depth": refused in the no-depth words, never too far and never standing); else the range as told (``arrival_mark_told``,
    one decimal), the one number the result shows, stands when it is at most the radius ("stands"), and is too far otherwise."""
    if not (is_number(measured_m) and float(measured_m) > 0):
        return "no_depth"
    return "stands" if arrival_mark_told(measured_m) <= float(arrival_m) else "too_far"


def arrival_mark_stands(measured_m: float, arrival_m: float) -> bool:
    """Whether a declaration with this range stands (``arrival_mark_verdict``)."""
    return arrival_mark_verdict(measured_m, arrival_m) == "stands"


def arrival_mark_shape_problem(value: Any) -> str | None:
    """What is wrong with the shape of a declaration's value under the measured arrival, in its refusal's words
    (``ARRIVAL_MARK_SHAPE_REFUSAL``), or None: an object of exactly ``evidence`` and ``view`` (texts that are more than spaces) and
    ``point`` (two finite numbers; a list, or a tuple as a frozen request holds it). The plain text form is refused. Which views the
    last look has, and the picture's size, are the harness's to say (``GO_TO_VIEW``, ``GO_TO_POINT``)."""
    if not (isinstance(value, Mapping) and set(value) == {"evidence", "view", "point"}):
        return ARRIVAL_MARK_SHAPE_REFUSAL
    if not all(isinstance(value[key], str) and value[key].strip() for key in ("evidence", "view")):
        return ARRIVAL_MARK_SHAPE_REFUSAL
    point = value["point"]
    if not (isinstance(point, (list, tuple)) and len(point) == 2 and all(is_number(v) for v in point)):
        return ARRIVAL_MARK_SHAPE_REFUSAL
    return None


# The map gap (round 3 T12; mip_nav's option map_gap, the coordinator's drafts of 16 Nov 2026, from the owner's words of that day: "You
# just need to tell him the possibility of domain gap or error and see if it can reason and identify and still benefit within the
# agentic loop"). A briefing that shows a map says nothing today of how the map may differ from the place, and a harness that hands
# the agent a reader's graph of the map picture hands it over as if it were the map. Two texts, each written once here: the gap
# sentence (``MAP_GAP_SENTENCE``), a task word any harness may place in its own briefing (it states a possibility and gives no
# instruction), and the words that name a reader's graph as a reading (``MAP_GAP_READING``), in the place of the line a harness puts
# before that graph. Words a model reads (MAINTAINING 9.3), as ``map_gap_model_words`` lists them, approved for test rows
# (docs/DECISIONS.md fw-47: not the method's main row, whose default stays map_gap off), the list held by its sha256 there. Behind a
# switch of their own, ``MAP_GAP_WORDS_APPROVED``, True since that yes: while it is False, mip_nav's option check, its trip, navigate
# and the overrides refuse ``map_gap=stated`` and ``map_gap=stated_reading`` in ``MAP_GAP_GATE``, and its env asks
# ``map_gap_offer_problems`` again before each reading it names as one (MAINTAINING 4.25).
MAP_GAP_WORDS_APPROVED = True       # the map gap's gate: the owner's yes for test rows, docs/DECISIONS.md fw-47 (round 3 T17)
MAP_GAP_GATE = ("the map gap's words (the briefing's sentence that the map may differ from the place, and the words that name the "
                "map's reading as a reading) are switched off (MAINTAINING 4.25, round 3 T12): no model is told map_gap stated or "
                "stated_reading or sent those words while mapnav_agent.tools.MAP_GAP_WORDS_APPROVED is False (the owner's yes for "
                "test rows is docs/DECISIONS.md fw-47)")
MAP_GAP_SENTENCE = ("The map may differ from the place: it may not be to scale, and things on it may be missing, misplaced or "
                    "changed.")
MAP_GAP_READING = "this is a reading of your map, made from the picture alone; it may be wrong where the map is unclear:"
# Every text a model can read under the option, with where it is sent and under which value, in this order: what
# ``map_gap_model_words`` lists.
MAP_GAP_WORDS = (
    ("MAP_GAP_SENTENCE", "the briefing (the system prompt), once, as a line of its own at the start of the paragraph after the "
                         "request, directly before the sentence on where the robot is on the map (setting U: \"The map does "
                         "not show where you are.\"; setting K: \"Your map marks your start: ...\"); under map_gap stated "
                         "and stated_reading"),
    ("MAP_GAP_READING", "observe's answer for the map, in the place of the line before the map's reading (\"this is the "
                        "topological map of your map:\"), the blank line and the reading after it unchanged; under map_gap "
                        "stated_reading"))


def map_gap_offer_problems() -> list[str]:
    """Why the map gap's words cannot be sent to a model (empty: they can): while they are switched off (``MAP_GAP_WORDS_APPROVED``
    False, ``MAP_GAP_GATE``; on since fw-47, for test rows). Read at each call, so a test turns it off only by patching the flag in
    its own process."""
    return [] if MAP_GAP_WORDS_APPROVED else [MAP_GAP_GATE]


def map_gap_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the map gap (mip_nav's ``map_gap`` stated or stated_reading) can send that a run without it does not,
    as ordered (name, text, where it is sent and under which value) triples (``MAP_GAP_WORDS``). ``map_gap_model_words_sha256``
    hashes the list."""
    return [(name, globals()[name], where) for name, where in MAP_GAP_WORDS]


def map_gap_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``map_gap_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in map_gap_model_words()])


# The rules that end a trip (round 3 T22; mip_nav's option trip_rules, the coordinator's drafts of 17 Nov 2026, from the owner's words
# of that day: "Most failed trips ended on a rule the agent is never told maybe told them this can improve theirs efficiency?", then
# "Then don't say a exact amount, just let agent know there are a limit associated with the ture distance"). The model is never told
# a cap's value (O42); the walk cap's value, max(2 L*, L* + 100 m) under the cap table, gives the route's length, so these words state
# no number: that there is a walk limit, that it grows with the true length of the shortest route from the start, and that leaving the
# area of the task by too much ends the episode too. Two texts: the briefing's rule line (``TRIP_RULES_LINE``, directly after the
# arrival rule's line), and the end of a step the step's check refused whole, before any of its actions ran
# (``TRIP_RULES_NOTHING_DONE``, after ``TRIP_RULES_FULL_STOP`` when the refusal does not end with one: ``trip_rules_refusal_end``).
# Words a model reads (MAINTAINING 9.3), as ``trip_rules_model_words`` lists them, held by its sha256 when the owner approves them.
# Behind a switch of their own, ``TRIP_RULES_WORDS_APPROVED``, False (nobody has approved them): while it is False, mip_nav's option
# check, navigate, its trip and the overrides refuse ``trip_rules=told`` in ``TRIP_RULES_GATE``, and its env asks
# ``trip_rules_offer_problems`` again before each refusal it would end with the sentence.
TRIP_RULES_WORDS_APPROVED = False      # the trip rules' gate: closed; the owner's yes opens it in a commit of its own (round 3 T22)
TRIP_RULES_GATE = ("the trip rules' words (the briefing's line on the walk limit and the area, and the sentence that a refused step did "
                   "nothing) are switched off (round 3 T22): no model is told trip_rules told or sent those words while "
                   "mapnav_agent.tools.TRIP_RULES_WORDS_APPROVED is False (the owner has not approved them)")
TRIP_RULES_LINE = ("- There is a limit on how far the robot may walk in total. It depends on the true length of the shortest route from "
                   "the start to the destination: the farther the destination, the more the robot may walk. When the limit is reached "
                   "the episode ends, without an arrival. The episode ends too when the robot goes too far outside the area of this "
                   "task.")
TRIP_RULES_FULL_STOP = "."
TRIP_RULES_NOTHING_DONE = " Nothing in this step was done."
# Every text a model can read under the option, with where it is sent and under which value, in this order: what
# ``trip_rules_model_words`` lists.
TRIP_RULES_WORDS = (
    ("TRIP_RULES_LINE", "the briefing (the system prompt), once, as a line of its own directly after the arrival rule's line "
                        "(\"- You succeed only if you declare arrival while within ...\"); under trip_rules told"),
    ("TRIP_RULES_FULL_STOP", "step's refusal of a whole step by its check, before any action ran: after the refusal's last words when "
                             "they do not end with a full stop, before TRIP_RULES_NOTHING_DONE; under trip_rules told"),
    ("TRIP_RULES_NOTHING_DONE", "step's refusal of a whole step by its check, before any action ran: last; under trip_rules told"))


def trip_rules_offer_problems() -> list[str]:
    """Why the trip rules' words cannot be sent to a model (empty: they can): while they are switched off (``TRIP_RULES_WORDS_APPROVED``
    False, ``TRIP_RULES_GATE``). Read at each call, so a test turns it on only by patching the flag in its own process."""
    return [] if TRIP_RULES_WORDS_APPROVED else [TRIP_RULES_GATE]


def trip_rules_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the trip rules (mip_nav's ``trip_rules`` told) can send that a run without it does not, as ordered (name,
    text, where it is sent and under which value) triples (``TRIP_RULES_WORDS``). ``trip_rules_model_words_sha256`` hashes the list."""
    return [(name, globals()[name], where) for name, where in TRIP_RULES_WORDS]


def trip_rules_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``trip_rules_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in trip_rules_model_words()])


def trip_rules_refusal_end(refusal: str) -> str:
    """What a step's refusal by its check (the whole step refused, nothing run) ends with under the trip rules: a full stop when
    ``refusal`` (its words as sent) does not end with one, then ``TRIP_RULES_NOTHING_DONE``. ValueError while the words are switched
    off."""
    gate = trip_rules_offer_problems()
    if gate:
        raise ValueError("; ".join(gate))
    return ("" if refusal.endswith(TRIP_RULES_FULL_STOP) else TRIP_RULES_FULL_STOP) + TRIP_RULES_NOTHING_DONE


# Stage 2 Phase 0.5's arms (experiments/stage2_phase05_diag_spec.md; mip_nav's option route_form, mip_nav.route_form): how the start and
# its route row (oracle-start-route, O105) tells its route. ``list`` (the default) is R1, the row as batch A ran it: its paragraph is
# map2world_k_route.yaml's own (``ROUTE_PARAGRAPH``, approved: O27, pack (b) of 26 Nov 2026). The three arms replace that paragraph,
# each changing one thing: drawn (A: the route drawn on the map picture, ``mapnav_agent.pictures.ROUTE_RGB``, and one sentence that
# says so), suggested (B: the same points told as a suggestion) and checkpoints (C: the same points, each a checkpoint to confirm by
# sight). Drafted by the coordinator on 8 Dec 2026 and approved by the owner the same day for diagnostic rows (O107, O27, MAINTAINING
# 9.3: exactly ``route_form_model_words`` at the sha256 O107 names). Behind a switch of their own, ``ROUTE_FORM_WORDS_APPROVED``, on
# since O107: while it is False, mip_nav's option check, navigate, its trip and the briefing's override refuse every value but list
# (``mip_nav.route_form.route_form_refusal``), so no model reads them.
ROUTE_FORM_VALUES = ("list", "drawn", "suggested", "checkpoints")
ROUTE_FORM_ARMS = {"list": "R1", "drawn": "A", "suggested": "B", "checkpoints": "C"}
ROUTE_FORM_WORDS_APPROVED = True       # open: the owner's yes of 8 Dec 2026 (O107), for diagnostic rows
ROUTE_FORM_GATE = ("the route_form arms' words (Stage 2 Phase 0.5, arms A, B and C: DRAFT) are switched off: no model is sent them "
                   "while mapnav_agent.tools.ROUTE_FORM_WORDS_APPROVED is False (the owner has not approved them, O27)")
# R1's paragraph, as map2world_k_route.yaml's system text holds it (one line; the O27 yes of 26 Nov 2026, pack (b)).
ROUTE_PARAGRAPH = ("Your route on the map, from your start to the goal, passes these points in order: ${prompts.route}. A point that "
                   "is a node of the topological map of your map is given by its id and label; any other point is given by its place "
                   "on the map, in percent of the map's width from its left edge and of its height from its top edge.")
_POINTS = ("A point that is a node of the topological map of your map is given by its id and label; any other point is given by its "
           "place on the map, in percent of the map's width from its left edge and of its height from its top edge.")
# Approved (O107): arm A.
DRAWN_PARAGRAPH = ("Your route on the map, from your start to the goal, is drawn on your map as a magenta line: it starts at the blue "
                   "arrow and ends at the goal.")
# Approved (O107): arm B.
SUGGESTED_PARAGRAPH = ("A suggested route on the map, from your start to the goal, passes these points in order: ${prompts.route}. "
                       + _POINTS + " The route is a suggestion, not an order: check it against what your camera views show, and "
                       "where they disagree, go by what you see.")
# Approved (O107): arm C.
CHECKPOINTS_PARAGRAPH = ("Your route on the map, from your start to the goal, passes these points in order: ${prompts.route}. "
                         + _POINTS + " Each point of your route is a checkpoint: before you go on past one, confirm from your "
                         "camera views that you have reached it (for a point given by its id and label, the place its label "
                         "names), and say which checkpoint you have reached when you confirm it.")
ROUTE_FORM_PARAGRAPHS = {"drawn": "DRAWN_PARAGRAPH", "suggested": "SUGGESTED_PARAGRAPH", "checkpoints": "CHECKPOINTS_PARAGRAPH"}
# Every text an arm can send that R1 does not, with where it is sent and under which value: what ``route_form_model_words`` lists.
ROUTE_FORM_WORDS = (
    ("DRAWN_PARAGRAPH", "the briefing (the system prompt), once, in the place of R1's route paragraph; under route_form drawn, with "
                        "the told route drawn on the map picture in magenta (mapnav_agent.pictures.ROUTE_RGB)"),
    ("SUGGESTED_PARAGRAPH", "the briefing (the system prompt), once, in the place of R1's route paragraph, the told route's text at "
                            "${prompts.route}; under route_form suggested"),
    ("CHECKPOINTS_PARAGRAPH", "the briefing (the system prompt), once, in the place of R1's route paragraph, the told route's text "
                              "at ${prompts.route}; under route_form checkpoints"))


def route_form_offer_problems() -> list[str]:
    """Why the arms' words cannot be sent (empty: they can): while they are switched off. Read at each call, so a test opens the
    switch only by patching the flag in its own process."""
    return [] if ROUTE_FORM_WORDS_APPROVED else [ROUTE_FORM_GATE]


def route_form_model_words() -> list[tuple[str, str, str]]:
    """Every text a run of an arm can send that R1 does not, as ordered (name, text, where) triples (``ROUTE_FORM_WORDS``)."""
    return [(name, globals()[name], where) for name, where in ROUTE_FORM_WORDS]


def route_form_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``route_form_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in route_form_model_words()])


def at_problem(value: Any, picture: Sequence[int] | None) -> str | None:
    """What is wrong with an at's value, in the words the model reads, or None: "tracked", "lost", or {"point": [x, y],
    "facing": d}, the point as localize takes it (``localize_problem``'s bounds; a point off the picture is refused in
    its words) and d a finite number, 0 <= d <= 360 (360 is stored as 0). Whether a tracked position is held is the
    harness's to say (``AT_NONE``)."""
    if isinstance(value, str):
        return None if value in (AT_TRACKED, AT_LOST) else AT_SHAPE
    if not (isinstance(value, Mapping) and set(value) == {"point", "facing"}):
        return AT_SHAPE
    point, facing = value["point"], value["facing"]
    if not (isinstance(point, (list, tuple)) and len(point) == 2 and all(is_number(v) for v in point)):
        return AT_SHAPE
    if not (is_number(facing) and 0 <= facing <= 360):
        return AT_FACING
    picture_words("{W}", picture)                  # the size, or ValueError
    if not (0 <= point[0] <= picture[0] and 0 <= point[1] <= picture[1]):
        return picture_words(LOCALIZE_OUTSIDE, picture)
    return None


def offered_step_actions(actions: Sequence[str]) -> tuple[str, ...]:
    """The optional step actions offered, in ``OPTIONAL_STEP_ACTIONS``' order; ValueError for any other name."""
    unknown = sorted(set(actions) - set(OPTIONAL_STEP_ACTIONS))
    if unknown:
        raise ValueError(f"the optional step actions are {list(OPTIONAL_STEP_ACTIONS)}, not {unknown}")
    return tuple(name for name in OPTIONAL_STEP_ACTIONS if name in actions)


def picture_words(text: str, picture: Sequence[int] | None) -> str:
    """``text`` with its {W} and {H} the map picture's size as sent (``picture``: (width, height) in pixels); ValueError
    when the text names the size and no picture is given (localize names a point on a picture: no picture, no localize)."""
    if "{W}" not in text and "{H}" not in text:
        return text
    if not (picture is not None and len(picture) == 2 and all(isinstance(v, int) and not isinstance(v, bool) and v > 0
                                                              for v in picture)):
        raise ValueError(f"localize's words name the map picture's size: give the picture as sent, (width, height), not "
                         f"{picture!r}")
    return text.replace("{W}", str(picture[0])).replace("{H}", str(picture[1]))


# Where a walk ended beside its straight line (clean round W4: the robot steps around a small obstacle or slides along a wall, and the
# model read only how far it walked). A walk that ended at least ASIDE_MIN_M to one side of the straight line it set out on has, in
# its entry of step's result, how far to that side (ASIDE_KEY: metres to one decimal, positive to the right and negative to the left,
# as a turn's degrees), from the robot's own odometry before and after the walk (never the truth); step's closing sentence says so
# (ASIDE_STEP_CLAUSE). The same in every run of a harness that asks for it (mip_nav: every cell but the localizer cells, whose words
# O108 pins; ``step_parts``' ``aside``), whatever its map. ASIDE_MIN_M: half the indoor success radius (1 m, O33), so smaller is
# left out; see the W4 report for round 1's sideways drift by the robot's odometry. Words a model reads (MAINTAINING 9.3): on, as the
# clean round's order W4 asks, and drafted for the owner's yes in its report (Words for the owner): every text a run sends with them
# that it does not send without, as ``aside_model_words`` lists them, the list held by its sha256. ASIDE_WORDS_ON is their switch:
# False sends neither the key nor the clause (the words before W4).
ASIDE_WORDS_ON = True
ASIDE_MIN_M = 0.5
ASIDE_KEY = "aside_m"
ASIDE_STEP_CLAUSE = (" and, for a walk that ended {min} m or more to the side of its straight line, how far to the side (aside_m, by the "
                     "robot's own odometry: positive to the right, negative to the left)")
# Every text above with where it is sent, in this order: what ``aside_model_words`` lists.
ASIDE_WORDS = (("ASIDE_STEP_CLAUSE", "step's description, its closing sentence, after \"whether a walk was blocked\" ({min}: ASIDE_MIN_M)"),
               ("ASIDE_KEY", "the key in a walk's entry of step's result, its value metres to one decimal, positive to the right"))


def aside_model_words() -> list[tuple[str, str, str]]:
    """Every text a run with the aside words on can send that a run without them does not, as ordered (name, text, where it is sent)
    triples (``ASIDE_WORDS``), the clause with its threshold filled. ``aside_model_words_sha256`` hashes the list."""
    texts = {"ASIDE_STEP_CLAUSE": ASIDE_STEP_CLAUSE.format(min=number(ASIDE_MIN_M)), "ASIDE_KEY": ASIDE_KEY}
    return [(name, texts[name], where) for name, where in ASIDE_WORDS]


def aside_model_words_sha256() -> str:
    """The sha256 of the canonical JSON (UTF-8) of ``aside_model_words`` as a list of [name, text, where] triples."""
    return canonical_sha256([list(entry) for entry in aside_model_words()])


def aside_clause() -> str:
    """step's closing sentence's clause for ``ASIDE_KEY`` (after "whether a walk was blocked"), its threshold filled; empty while its words
    are switched off."""
    return ASIDE_STEP_CLAUSE.format(min=number(ASIDE_MIN_M)) if ASIDE_WORDS_ON else ""


def aside_m(before: Any, after: Any) -> int | float | None:
    """How far a walk ended to the side of the straight line it set out on, from the robot's odometry before and after it (objects with
    ``x_m``, ``y_m`` and ``yaw_rad``, REP-103: x forward, y left, yaw counter-clockwise): the displacement across the heading the walk
    set out on, positive to the right, to one decimal (as ``walked_m``). None when it is under ``ASIDE_MIN_M``, either pose is
    missing, or the words are switched off."""
    if not ASIDE_WORDS_ON or before is None or after is None:
        return None
    dx, dy, yaw = float(after.x_m) - float(before.x_m), float(after.y_m) - float(before.y_m), float(before.yaw_rad)
    right = dx * math.sin(yaw) - dy * math.cos(yaw)
    return whole_number(round(right, 1)) if abs(right) >= ASIDE_MIN_M else None


def step_parts(max_walk_m: float | None, arrival_m: float | None, actions: Sequence[str] = (),
               picture: Sequence[int] | None = None, graph: bool = False, odometry: bool = False,
               go_to_max_m: float | None = None, go_to_stop_m: float | None = None,
               arrival_mark: bool = False, aside: bool = False) -> tuple[str, str]:
    """step's text without its name (MIP appendix F.9, without its calls used and left: no budget is told, O36), with
    the harness's longest walk and arrival radius, in two parts: an attached tool's actions go between them. ``actions``:
    the optional step actions offered (``OPTIONAL_STEP_ACTIONS``), each one sentence after turn's; none: the approved
    text, byte for byte; the working map's three actions only together, and with them the closing sentence ends
    ``WORKING_MAP_LINES``. ``picture``: the map picture's size as sent, (width, height), which localize's sentence
    states (needed exactly when localize is offered). ``graph``: the owned map's line follows each step (P31), and the
    closing sentence ends ``MAP_STEP_CLAUSE`` (refused while its words are switched off, and with the working map's
    actions, whose clause it would contradict). With ``AT`` among ``actions`` (the tracked position, P35; refused while
    its words are switched off), its sentence is among the actions and the closing sentence ends
    ``TRACKED_STEP_CLAUSE``; never with localize, the working map's actions or the owned map's line. ``odometry``: the odometry
    line follows each step (round 3 T3): the closing sentence ends ``ODOMETRY_STEP_CLAUSE``, after any clause above (refused
    while its words are switched off). With ``GO_TO`` among ``actions`` (round 3 T5; refused while its words are switched off), its
    sentence is the first of the optional actions, its longest walk ``go_to_max_m`` and its stop distance ``go_to_stop_m``
    (both given exactly then). ``arrival_mark``: the declaration carries a mark that the harness measures (round 3 T8): its
    sentence (``arrival_mark_sentence``) takes the base declaration's place, last (refused while its words are switched off).
    ``aside``: a walk's entry says how far it ended to the side (``ASIDE_KEY``, clean round W4): the closing sentence holds
    ``aside_clause`` after "whether a walk was blocked" (nothing while its words are switched off)."""
    if max_walk_m is None or arrival_m is None:
        raise ValueError("step's text needs the longest walk and the arrival radius")
    gate = (model_offer_problems(actions) + (working_graph_offer_problems() if graph else [])
            + (odometry_offer_problems() if odometry else []) + (arrival_mark_offer_problems() if arrival_mark else []))
    if gate:
        raise ValueError("; ".join(gate))
    offered = offered_step_actions(actions)
    if (GO_TO in offered) != (go_to_max_m is not None) or (go_to_max_m is None) != (go_to_stop_m is None):
        raise ValueError("go_to's sentence states its longest walk and its stop distance: give both exactly when go_to is offered")
    loop = [name for name in WORKING_MAP_ACTIONS if name in offered]
    if loop and len(loop) != len(WORKING_MAP_ACTIONS):
        raise ValueError(f"the working map's actions are offered together ({', '.join(WORKING_MAP_ACTIONS)}), not "
                         f"{', '.join(loop)} alone")
    if graph and loop:
        raise ValueError("the owned map's line after a step and the working map's actions are not offered together")
    tracked = AT in offered
    if tracked and (LOCALIZE in offered or loop or graph):
        raise ValueError("the tracked position's at is offered without localize, the working map's actions and the owned "
                         "map's line: they are other ways of saying where the robot is")
    extra = "".join((go_to_sentence(go_to_max_m, go_to_stop_m) if name == GO_TO
                     else picture_words(OPTIONAL_STEP_ACTIONS[name][0], picture)) + "; " for name in offered)
    lines = WORKING_MAP_LINES if loop else MAP_STEP_CLAUSE if graph else TRACKED_STEP_CLAUSE if tracked else ""
    lines += ODOMETRY_STEP_CLAUSE if odometry else ""
    declaration = (arrival_mark_sentence(arrival_m) if arrival_mark else
                   '{"declare_arrival": "<what shows you are there>"} = permanently ENDS the episode \u2014 issue it only '
                   f"when you believe the robot is within {number(arrival_m)} meters of the destination.")
    return ("Execute a sequence of actions, in order.\n\n"
            f'Actions: {{"walk": m}} = walk straight ahead up to m meters (0 < m <= {number(max_walk_m)}); '
            '{"turn": d} = turn in place d degrees, positive to the right, negative to the left (0 < |d| <= 180); '
            f"{extra}{declaration}",
            "\n\nExecutes sequentially and halts early if the episode ends or a walk is blocked. Returns, for each "
            f"action that ran, the meters walked or degrees turned and whether a walk was blocked{aside_clause() if aside else ''}, "
            f"then whether the episode is over{lines}. The camera views change after stepping \u2014 call observe(\"world\") to "
            "see the result.")


def step_action(action: Any) -> tuple[Any, Any]:
    """One action of a step as (kind, value): a one-key object's key and value; (None, None) for anything else."""
    return next(iter(action.items())) if isinstance(action, dict) and len(action) == 1 else (None, None)


def localize_map_point(value: Any, picture: Sequence[int]) -> tuple[float, float]:
    """A localize's point [x, y], in pixels of the map picture as sent (``picture``: (W, H)), as the localization row's
    map_point [x / W, y / H] (events minor 1.3): fractions of the picture, fx to the right and fy down from its top-left
    corner. The value must have passed ``step_action_problem`` (two finite numbers inside [0, W] x [0, H], the edges
    included: x = W is the right edge, fx 1.0); ValueError otherwise."""
    if localize_problem(value, picture) is not None:
        raise ValueError(f"not a point of the {picture[0]} x {picture[1]} picture: {value!r}")
    return float(value[0]) / picture[0], float(value[1]) / picture[1]


def localize_problem(value: Any, picture: Sequence[int] | None) -> str | None:
    """What is wrong with a localize's value, in the words the model reads (P24 part C), or None: a pair [x, y] of
    finite numbers (no bool, NaN or infinity) inside the map picture as sent, [0, W] x [0, H] in pixels, the edges
    included. ValueError without a picture: a harness that offers localize gives the picture's size."""
    if not (isinstance(value, (list, tuple)) and len(value) == 2 and all(is_number(v) for v in value)):
        return OPTIONAL_STEP_ACTIONS[LOCALIZE][1]
    picture_words("{W}", picture)                  # the size, or ValueError
    width, height = picture
    if not (0 <= value[0] <= width and 0 <= value[1] <= height):
        return picture_words(LOCALIZE_OUTSIDE, picture)
    return None


def step_action_problem(kind: Any, value: Any, max_cap_m: float | None, offered: Sequence[str] = (),
                        picture: Sequence[int] | None = None, arrival_mark: bool = False) -> str | None:
    """What is wrong with one action of a step, in the words its refusal gives, or None: walk's metres (bounded by
    ``max_cap_m``, None: no bound), turn's degrees, declare_arrival's evidence, an ``offered`` optional action's text
    (``OPTIONAL_STEP_ACTIONS``), and localize's point on the map picture as sent (``picture``, (W, H);
    ``localize_problem``). The bounds of every harness's step: the registry's check and mip_nav's env both hold the
    model to them. ``arrival_mark`` (round 3 T8): declare_arrival takes the shape with a mark (``arrival_mark_shape_problem``; its
    plain text form is refused), and the line of an unknown action ends with that shape."""
    offered = offered_step_actions(offered)
    if kind == GO_TO and kind in offered:
        return go_to_shape_problem(value)
    if kind == LOCALIZE and kind in offered:
        return localize_problem(value, picture)
    if kind == AT and kind in offered:
        return at_problem(value, picture)
    if kind in WORKING_MAP_ACTIONS and kind in offered:
        return working_map_action_problem(kind, value)
    if kind == OPEN_DOOR and kind in offered:
        if value is True:
            return None
        kind = None                                 # any other value: the step's shapes line
    if kind in offered:
        return None if isinstance(value, str) and value.strip() else OPTIONAL_STEP_ACTIONS[kind][1]
    if kind == "walk":
        if is_number(value) and value > 0 and (max_cap_m is None or value <= max_cap_m):
            return None
        return "walk takes meters, " + ("m > 0" if max_cap_m is None else f"0 < m <= {number(max_cap_m)}")
    if kind == "turn":
        return None if is_number(value) and 0 < abs(value) <= 180 else "turn takes degrees, 0 < |d| <= 180"
    if kind == "declare_arrival" and arrival_mark:
        return arrival_mark_shape_problem(value)
    if kind == "declare_arrival":
        return None if isinstance(value, str) and value.strip() else "declare_arrival takes what shows you are there"
    shapes = ["{\"walk\": m}", "{\"turn\": d}", *(OPTIONAL_STEP_ACTIONS[name][0].split(" = ")[0] for name in offered
                                                    if name != AT)]     # an at is the first action only: AT_FIRST, AT_ONCE
    if arrival_mark:
        return f'must be {", ".join(shapes)} or {ARRIVAL_MARK_SHAPE}'
    return f'must be {", ".join(shapes)} or {{"declare_arrival": "<what shows you are there>"}}'


def working_map_action_problem(kind: str, value: Any) -> str | None:
    """What is wrong with the shape of a working-map action's value, in its refusal's words (``OPTIONAL_STEP_ACTIONS``),
    or None: a pair (a list; a tuple, as a frozen request holds it) of an id (a text that is more than spaces) and, for
    mark_way, one of ``WAY_MARKS``; for mark_place, one of ``PLACE_MARKS``; for remark, a note of 1 to
    ``REMARK_MAX_CHARS`` characters that is more than spaces. Whether the id is on the map, and the consistency rule,
    are the step's (``working_map_loop.step_mark_problems``)."""
    refusal = OPTIONAL_STEP_ACTIONS[kind][1]
    if not (isinstance(value, (list, tuple)) and len(value) == 2 and all(isinstance(v, str) for v in value)
            and value[0].strip()):
        return refusal
    second = value[1]
    if kind == MARK_WAY:
        return None if second in WAY_MARKS else refusal
    if kind == MARK_PLACE:
        return None if second in PLACE_MARKS else refusal
    return None if 0 < len(second) <= REMARK_MAX_CHARS and second.strip() else refusal


def step_problems(actions: Any, *, max_cap_m: float | None, max_actions: int | None,
                  outside: Sequence[str] = (), offered: Sequence[str] = (),
                  picture: Sequence[int] | None = None, arrival_mark: bool = False) -> Problems:
    """What is wrong with a step's actions, before any of them runs, as "path: message" lines (none: nothing): a
    non-empty list, at most ``max_actions`` of them (None: no bound), each within ``step_action_problem``'s bounds
    (``offered``: the optional step actions the harness offers; ``picture``: the map picture's size as sent, which
    localize's bound reads). An action whose kind ``outside`` names is an attached tool's (mip_nav, O85), whose value
    its tool judges. With ``AT`` offered (the tracked position, P35) the first action must be an at (``AT_FIRST``) and no
    later one may be (``AT_ONCE``); the step's limit counts the actions after a first at, so a tracked step holds as many
    moves as any other; and the shapes line of an unknown action leaves the at out (its rule is AT_FIRST's and AT_ONCE's). With
    ``GO_TO`` offered (round 3 T5) a go_to after a walk, a turn or a go_to of the same step is refused (``GO_TO_NO_LOOK``): its
    look is gone by the time it would run. With ``arrival_mark`` (round 3 T8) a declaration takes its shape with a mark, and one after a
    walk, a turn, a go_to or an open_door of the same step is refused (``ARRIVAL_MARK_NO_LOOK``) for the same reason."""
    e = Problems()
    if not (isinstance(actions, list) and actions):
        e.add("actions", "must be a non-empty list of actions")
        return e
    at_first = AT in offered_step_actions(offered)
    go_to = GO_TO in offered_step_actions(offered)
    moves = len(actions) - (1 if at_first and step_action(actions[0])[0] == AT else 0)    # the at takes no move's place
    if max_actions is not None and moves > max_actions:
        e.add("actions", f"at most {max_actions} actions per step")
    for i, action in enumerate(actions):
        kind, value = step_action(action)
        if at_first and i == 0 and kind != AT:
            e.add("actions[0]", AT_FIRST)
            continue
        if at_first and i > 0 and kind == AT:
            e.add(f"actions[{i}]", AT_ONCE)
            continue
        problem = None if kind in outside else step_action_problem(kind, value, max_cap_m, offered, picture,
                                                                   **({"arrival_mark": True} if arrival_mark else {}))
        if problem:
            e.add(f"actions[{i}]", problem)
        elif arrival_mark and kind == "declare_arrival" and kind not in outside and any(
                step_action(earlier)[0] in ARRIVAL_MARK_AFTER for earlier in actions[:i]):
            e.add(f"actions[{i}]", ARRIVAL_MARK_NO_LOOK)    # its look is gone by the time it comes: refused before anything runs
        elif go_to and kind == GO_TO and kind not in outside and any(step_action(earlier)[0] in GO_TO_AFTER
                                                                     for earlier in actions[:i]):
            e.add(f"actions[{i}]", GO_TO_NO_LOOK)    # its look is gone by the time it comes: refused before anything runs
    return e


OBSERVE = ToolSpec(
    name="observe", effect=READ, refusal_words="observe error: ",
    description='a look without moving: target "world" returns the rig\'s views now (a look; each picture after its '
                'direction label), target "map" the map the trip gives (refused, no_map, when the run withholds it)',
    args=(ToolArg("target", "string", True, '"world" or "map"', (("enum", list(OBSERVE_TARGETS)),)),), method="observe", params=("target",))
STEP = ToolSpec(
    name="step", effect=MOVE, refusal_words="step error: ",
    description="a list of actions run in order through the action tools: walk straight ahead up to m metres (a walk "
                "at bearing 0 with cap m), turn d degrees clockwise, declare arrival (ends the trip); it halts early "
                "when a walk is blocked or the trip ends, and returns what each action that ran did",
    args=(ToolArg("actions", "list[object]", True,
                  '1 to the harness\'s max_actions actions in order, each {"walk": m} (0 < m <= the harness\'s '
                  'longest walk), {"turn": d} (0 < |d| <= 180, clockwise) or {"declare_arrival": "<evidence>"}',
                  (("minItems", 1), ("oneOf", STEP_ACTION_SCHEMAS))),),
    method="step", params=("actions",))
# The owned map's tool (P31, G2; mip_nav's working_map=graph, behind WORKING_GRAPH_WORDS_APPROVED): ``env.called``
# writes its tool_call row's effect from here, and mip_nav's test_mip_code holds MIP's FastMCP schema of it (both
# arguments typed loosely there) against this one. What the model reads about it is MAP_DESCRIPTION and MAP_SCHEMA:
# this description and the arguments' bounds are registry words that no model reads today (TOOLS.md); a client offering
# the tool from the registry would send them, and they would need the owner's yes first (MAINTAINING 9.3).
MAP_TOOL = ToolSpec(
    name=MAP, effect=READ, refusal_words=MAP_REFUSAL_PREFIX,
    description="the agent's own map of the map's reading (mapnav_toolkit.working_graph): a list of statements, each "
                "accepted or refused on its own, and at most one question (here, way_to), answered in the core's words; "
                "it moves nothing",
    args=(ToolArg("do", "list[object] | null", False,
                  f"at most {MAP_MOST_STATEMENTS} statements in order, each one word and what it takes "
                  '({"at": {...}}, {"add": {...}}, {"move": {...}}, {"set": {...}}, {"judge": {...}}, {"retire": {...}} '
                  'or {"rule": {...}})'),
          ToolArg("ask", "object | null", False, '{"here": true} or {"way_to": "<node or place>"}')),
    method="map", params=("do", "ask"))


# ---------------------------------------------------------------------------------------------- registry, allowlist

class ToolRegistry:
    """The tools offered, by name; ``allow(*names)`` gives a harness's ``ToolSet``."""

    def __init__(self, specs: Sequence[ToolSpec]):
        self.specs = {}
        for spec in specs:
            if spec.name in self.specs:
                raise ValueError(f"tool {spec.name} is registered twice")
            self.specs[spec.name] = spec

    def __getitem__(self, name: str) -> ToolSpec:
        return self.specs[name]

    def __contains__(self, name: object) -> bool:
        return name in self.specs

    def names(self) -> tuple[str, ...]:
        return tuple(self.specs)

    def allow(self, *names: str) -> "ToolSet":
        """The allowlist of these tools, in this order (none: a method that offers its models no tool)."""
        unknown = [n for n in names if n not in self.specs]
        if unknown or len(set(names)) != len(names):
            raise ValueError(f"an allowlist names registered tools, each once: {names} (registered: "
                             f"{', '.join(self.specs)})")
        return ToolSet(tuple(self.specs[n] for n in names))


# The go_to action's tool (round 3 T5; mip_nav's go_to=point runs it by the harness under step, behind GO_TO_WORDS_APPROVED): the
# point controller's approach of a pixel of a view of the last look. Its description and arguments are registry words that no model
# reads (TOOLS.md; it is never offered to a model as a tool: HARNESS_ONLY_TOOLS); what a model reads of it is step's sentence and its result's entry. Its refusals are its whole text (no
# prefix): they are step's go_to refusals, the model's words (``GO_TO_NO_LOOK``, ``GO_TO_VIEW``, ``GO_TO_NO_DEPTH``).
GO_TO_TOOL = ToolSpec(
    name=GO_TO, effect=MOVE, refusal_words="",
    description="an approach by the point controller toward a pixel of a view of the last look: refused before any motion when the "
                "robot moved or turned since that look, the view is not one of its views, or the depth at the pixel has no return; "
                "else it turns to the pixel's direction and walks until the controller's stop distance short of the point by "
                "that measured range, at most cap_m metres; returns the range measured, how far it walked, how far the point is "
                "where it stopped (by odometry) and how it ended",
    args=(ToolArg("view_id", "string", True, "a view of the last look", (("minLength", 1),)),
          ToolArg("pixel", "list[number]", True, "[u, v] inside that view, in the frame's own pixels",
                  (("minItems", 2), ("maxItems", 2), ("minimum", 0))),
          ToolArg("cap_m", "number", True, "> 0 metres; at most the controller's approach cap", (("exclusiveMinimum", 0),)),
          REASON),
    method="go_to", params=("view_id", "pixel", "cap_m"))
# The odometry tool (W6's example of one skill as its own MCP tool; mip_nav's odometry=tool, behind ODOMETRY_TOOL_WORDS_APPROVED):
# ``env.called`` writes its tool_call row's effect from here, and mip_nav's test_mip_code holds MIP's FastMCP schema of it (no
# argument) against this one. What the model reads about it is ODOMETRY_DESCRIPTION; this description is registry words that no
# model reads (TOOLS.md).
ODOMETRY_TOOL = ToolSpec(
    name=ODOMETRY, effect=READ, refusal_words="odometry error: ",
    description="the robot's pose by its own odometry measured from the trip's start (metres ahead or behind and right or left of "
                "the way it first faced, and its facing), in the odometry line's words; it moves nothing and takes no argument",
    args=(), method="odometry", params=())
# The ask_where tool (W6; mip_nav's ask_where=<questions> in its row oracle-ask-where, behind ASK_WHERE_WORDS_APPROVED): as the
# odometry tool's, its description here is registry words no model reads; the model reads ASK_WHERE_DESCRIPTION.
ASK_WHERE_TOOL = ToolSpec(
    name=ASK_WHERE, effect=READ, refusal_words="ask_where error: ",
    description="the true pose on the map now, as the oracle level tells it (a labelled oracle row's, read through its relay), "
                "then the questions left; a question past the run's count reads nothing; it moves nothing and takes no argument",
    args=(), method="ask_where", params=())
REGISTRY = ToolRegistry((WALK, TURN, LOOK, DECLARE_ARRIVAL, NOTE, OBSERVE, STEP, OPEN_DOOR_TOOL, MAP_TOOL, GO_TO_TOOL, ODOMETRY_TOOL,
                         ASK_WHERE_TOOL))


@dataclass(frozen=True)
class ToolSet:
    """One harness's allowed tools, in the order its prompt lists them."""
    specs: tuple[ToolSpec, ...]
    names: tuple[str, ...] = field(init=False)

    def __post_init__(self):
        object.__setattr__(self, "names", tuple(s.name for s in self.specs))

    def __contains__(self, name: object) -> bool:
        return name in self.names

    def spec(self, name: str) -> ToolSpec:
        if name not in self.names:
            raise KeyError(f"{name!r} is not an allowed tool ({', '.join(self.names) or 'none allowed'})")
        return next(s for s in self.specs if s.name == name)

    def check_handler(self, handler: Any, where: str = "the harness") -> None:
        """Refuse (ValueError) a handler that does not serve every allowed tool: run before any model call, so a
        method never sends its model a tool it cannot serve."""
        serves = getattr(handler, "serves", None)
        missing = [s.name for s in self.specs if not callable(getattr(handler, s.method, None))
                   or (callable(serves) and not serves(s.name))]
        if missing:
            raise ValueError(f"{where}: its tool handler ({type(handler).__name__}) does not serve "
                             f"{', '.join(missing)}, which it allows ({', '.join(self.names)})")

    def serve(self, handler: Any, request: ToolRequest, *, room: int | None = None) -> ToolResult:
        return self.spec(request.tool).serve(handler, request, room=room)

    # -- records
    def used(self, *results: ToolResult, harness: Sequence[ToolResult] = ()) -> tuple[dict, ...]:
        """The call record's entries (``GatewayTurn.tools``): the results the turn carries (called by the model) and
        the results of the tools the harness ran for the turn (``harness``); each tool must be allowed."""
        for result in (*results, *harness):
            self.spec(result.tool)
        return tuple([r.record(MODEL) for r in results] + [r.record(HARNESS) for r in harness])


# ---------------------------------------------------------------------------------------------- a result's row

def result_data(result: ToolResult) -> dict:
    """A typed result as its tool_result row's data."""
    return {"tool": result.tool, "status": result.status, "code": result.code,
            "problems": [str(p) for p in result.problems], "text_chars": len(result.text),
            "text_sha256": hashlib.sha256(result.text.encode("utf-8")).hexdigest(),
            "images": [str(p) for p in result.images], "truncated": None}


# ---------------------------------------------------------------------------------------------- the reference

def _required(arg: ToolArg) -> str:
    return "yes" if arg.required is True else "no" if arg.required is False else str(arg.required)


def reference_markdown() -> str:
    """``framework/agent/TOOLS.md``: every registered tool from its one definition."""
    out = ["# Tools", "",
           "Generated from `mapnav_agent.tools.REGISTRY`; from the repository root: `PYTHONPATH=framework/toolkit/src:"
           "framework/agent/src python -B -m mapnav_agent.tools > framework/agent/TOOLS.md`. `tests/test_tools.py` keeps "
           "this file equal to it: edit the registry, never this file. Each tool's JSON Schema is the contract every "
           "model call's `tools.json` records for the tools its role is offered (`tools_offered`); `python -B -m "
           "mapnav_agent.tools --json-schema` prints them all.", "",
           "Effects: a tool of any effect is served by `mapnav_agent.actions.ToolCalls`, which writes its "
           "`tool_call` row (with the effect) and `tool_result` row, applies the harness's call-order rules "
           "(`mapnav_agent.rules`; a refusal is a `gate` result the model reads) and ends the trip after an `end_trip` "
           "tool. The action tools' handler is `mapnav_agent.actions.ActionTools`.", "",
           "| Tool | Effect | Handler method | What it returns | Refusal text starts |", "|---|---|---|---|---|"]
    out += [f"| `{s.name}` | {s.effect} | `{s.method}` | {_cell(s.description)} | `{_cell(s.refusal_words)}` |"
            for s in REGISTRY.specs.values()]
    for s in REGISTRY.specs.values():
        out += ["", f"## `{s.name}`", "",
                "| Argument | Type | Required | Bounds |", "|---|---|---|---|"]
        out += [f"| `{a.name}` | {_cell(a.type)} | {_cell(_required(a))} | {_cell(a.bounds)} |" for a in s.args]
        out += ["", f"JSON Schema (`ToolSpec.json_schema`; `spec_sha256` {s.schema_sha256}):", "", "```json",
                json.dumps(s.json_schema(), indent=1), "```"]
    out += ["", "## Results", "", "Status: " + ", ".join(f"`{s}`" for s in STATUSES)
            + " (an `ok` result's code is null).", "", "| Code | Meaning |", "|---|---|"]
    out += [f"| `{code}` | {_cell(meaning)} |" for code, meaning in CODES.items()]
    return "\n".join(out) + "\n"


def _cell(text: str) -> str:
    """A markdown table cell's text: its pipes escaped (a type such as ``string | null`` would split the cell)."""
    return str(text).replace("|", "\\|")


def json_schemas() -> dict:
    """{name: ``ToolSpec.json_schema()``} of every registered tool."""
    return {name: spec.json_schema() for name, spec in REGISTRY.specs.items()}


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--json-schema"]:
        print(json.dumps(json_schemas(), indent=1))
    elif sys.argv[1:]:
        raise SystemExit("usage: python -m mapnav_agent.tools [--json-schema]")
    else:
        print(reference_markdown(), end="")
