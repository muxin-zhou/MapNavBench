"""What a model is shown, by channel: the one vocabulary of every role's declaration (``config.Role.sees``), the tags a
harness puts on each piece of a prompt where it inserts it, and the check of a call's channels against its role's
declaration before the call is sent (owner decision R9 a: the "what each role sees" table is generated from the
declarations, and a declaration that does not match what a role is sent cannot pass a test or a run).

The vocabulary (``CHANNELS``): generic names any harness can use, each with its one-line meaning (the table's legend).
Some are parameterized, ``<name>:<parameter>``: a camera channel takes the id of the camera whose frame is inserted
(``rgb:front``), ``message_from`` and ``verdict_from`` a role name, ``tool_result`` a tool name, ``controller_note``
the way the note is worded (``measured`` or ``range_free``, ``mapnav_toolkit.blocked_notes``). A declaration may name
a parameterized channel with ``*`` (``rgb:*``: every camera of the rig the role is given); a tag never does.

Tagging (``Prompt``): a harness builds each model-facing text from pieces, each piece with its channels (``tag``) or
none (``fixed``: the harness's own words, its instructions, reply format, ids and counters, which tell the model
nothing about the world and are no channel). A ``Prompt`` renders to exactly the text a plain string build gives, and
carries the union of its pieces' channels and its pictures with theirs. ``fill`` fills a ``string.Template`` and
refuses a plain ``str`` value: every ``$slot`` of a template is either a tagged piece, ``fixed`` words or an ``int``
(an id, a count). An empty piece carries no channel (nothing was shown).

Checking (``undeclared``, ``ChannelError``): a gateway given its role's declaration (``SessionGateway.declare``, which
``events.RecordedGateway`` calls) refuses, before anything is sent or recorded, a call that carries an untagged part or
a channel the declaration does not cover. The refusal is a harness bug, never retried (``ChannelError`` is not a
``GatewayError``): a test fails, a run stops with the error and spends nothing.

Decisions:
- the harness's own words are no channel; numbers and ids the harness writes are ``fixed``; a role's budget and its
  counters are ``budget``;
- a picture the harness crops from an earlier frame around a landmark the walker boxed is ``landmark_snapshot``, not a
  camera channel: it is not the camera's current frame;
- a route the harness computes on the method's own parse (the routes tool, ``mapnav_toolkit.topo``) is
  ``harness_route``; what a registry tool returns, whether the model asked for it or the harness ran it for the
  model, is ``tool_result:<tool>``;
- the re-ask that quotes the problems of a role's own reply, and its own earlier decisions, are ``own_history``.
"""
from __future__ import annotations

from dataclasses import dataclass, field
import re
from string import Template
from typing import Any, Iterable, Mapping, Sequence

WILDCARD = "*"
# Parameter kinds: what a parameterized channel's parameter names, and the form a value takes.
CAMERA, ROLE, TOOL, MODE = "camera", "role", "tool", "mode"
PARAMETER_FORMS = {CAMERA: re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]*"), ROLE: re.compile(r"[a-z]+(_[a-z]+)*"),
                   TOOL: re.compile(r"[a-z][a-z0-9_]*"), MODE: re.compile(r"measured|range_free")}


@dataclass(frozen=True)
class Channel:
    """One channel of the vocabulary: its name, the kind of its parameter (None: not parameterized) and its meaning."""
    name: str
    parameter: str | None
    meaning: str


_VOCABULARY = (
    Channel("map_image", None, "the map image the method was given, with any mark the harness draws on it"),
    Channel("map_text", None, "the method's own parse of the map rendered as text: nodes, places, edges"),
    Channel("request", None, "the navigation request"),
    Channel("start_pose", None, "the start pose on the map (setting K), as a mark on the map or in words"),
    Channel("true_pose", None, "a labelled oracle row's true position and heading on the map now, in words, read from "
                               "the evaluation side through its oracle channel"),
    Channel("told_route", None, "a labelled oracle row's told route on the map, from the start to the goal, in words "
                                "(its points in order), read from the evaluation side through its oracle channel"),
    Channel("level", None, "the map's claimed level, in words"),
    Channel("robot_card", None, "the robot card (robot_card option): the body, its walking policy and its limits"),
    Channel("odometry", None, "odometry in words: metres walked, net displacement and degrees turned"),
    Channel("controller_note", MODE, "the point controller's note on why an action ended early (a blocked walk): "
                                     "measured, as it wrote it, with its depth-measured ranges; range_free, no range "
                                     "and no digit"),
    Channel("controller_state", None, "the point controller's own numbers for the step it checks: the target bearing "
                                      "from the heading, the step length, the go-arounds used and left"),
    Channel("depth_numbers", None, "depth-measured numbers as typed values: each corridor's nearest obstacle, its "
                                   "measured-free and unobserved shares, terrain beyond the body's capability"),
    Channel("depth_point", None, "the depth-measured distance from the robot to a point the model marked in one of its "
                                 "camera pictures (a number of metres, or that it lies within a stated radius, read from that "
                                 "camera's depth at the point)"),
    Channel("detections", None, "the method's detector's generic objects as typed values: category, bearing, range"),
    Channel("camera_note", CAMERA, "a note computed from that camera's calibration: its height above the ground and "
                                   "the image row of a ground point at given distances (a distance cue)"),
    Channel("rgb", CAMERA, "that camera's current RGB picture, with its view id, bearing or direction and size"),
    Channel("depth", CAMERA, "that camera's depth picture"),
    Channel("landmark_snapshot", None, "a crop of an earlier camera picture around a landmark the walker boxed"),
    Channel("harness_route", None, "a route the harness computed on the method's own parse: the route's nodes with "
                                   "the map's words, turn sides, exits, the ways it needs"),
    Channel("own_history", None, "the role's own earlier turns, decisions and directions, and the harness's reading "
                                 "of its own last reply (a re-ask's problems)"),
    Channel("message_from", ROLE, "words that role wrote: its message, heading, printed log or directions"),
    Channel("verdict_from", ROLE, "that role's verdict as its choices (never its probabilities)"),
    Channel("tool_result", TOOL, "what that tool returned, its text and pictures, asked for by the model or run by "
                                 "the harness for it"),
    Channel("skill", None, "a skill's text from the shared library (harnesses/skills), rendered at a moment the harness "
                           "declares, between its sha256 markers"),
    Channel("memory", None, "the trip's memory of earlier stops: one line per stop and the landmarks visited"),
    Channel("budget", None, "the trip's limits and how much of them is used"),
)
CHANNELS: dict[str, Channel] = {channel.name: channel for channel in _VOCABULARY}


class ChannelError(ValueError):
    """A model call that carries an untagged part or a channel its role does not declare: a harness bug, raised before
    anything is sent. Not a GatewayError, so a model call is never made again for it."""


def split(name: str) -> tuple[str, str | None]:
    """(base name, parameter or None) of a channel name."""
    base, sep, parameter = name.partition(":")
    return base, (parameter if sep else None)


def check(name: Any, *, declaration: bool = False) -> str:
    """``name`` when it is a channel of the vocabulary (a parameterized one with its parameter, or ``*`` in a
    declaration); ValueError otherwise."""
    if not isinstance(name, str):
        raise ValueError(f"a channel is a name, not {name!r}")
    base, parameter = split(name)
    channel = CHANNELS.get(base)
    if channel is None:
        raise ValueError(f"unknown channel {name!r}: one of {sorted(CHANNELS)}")
    if channel.parameter is None:
        if parameter is not None:
            raise ValueError(f"channel {base!r} takes no parameter, not {name!r}")
        return name
    if parameter is None:
        raise ValueError(f"channel {base!r} needs its {channel.parameter}: {base}:<{channel.parameter}>"
                         + (f" or {base}:{WILDCARD}" if declaration else ""))
    if parameter == WILDCARD:
        if not declaration:
            raise ValueError(f"{name!r}: a wildcard only in a declaration, never on a piece of a prompt")
        return name
    if not PARAMETER_FORMS[channel.parameter].fullmatch(parameter):
        raise ValueError(f"{name!r}: {parameter!r} is not a {channel.parameter} name")
    return name


def check_declaration(names: Iterable[Any], where: str = "a declaration") -> tuple[str, ...]:
    """A role's declaration as given (each a channel name or a wildcard, each once, none covered by a wildcard it also
    names); ValueError naming ``where`` otherwise."""
    names = tuple(names)
    for name in names:
        try:
            check(name, declaration=True)
        except ValueError as exc:
            raise ValueError(f"{where}: {exc}") from None
    if len(set(names)) != len(names):
        raise ValueError(f"{where}: each channel once, not {list(names)}")
    wild = {split(n)[0] for n in names if split(n)[1] == WILDCARD}
    shadowed = [n for n in names if split(n)[0] in wild and split(n)[1] != WILDCARD]
    if shadowed:
        raise ValueError(f"{where}: {shadowed} are already covered by a wildcard it names")
    return names


def covers(declared: Iterable[str], channel: str) -> bool:
    """Whether a declaration covers ``channel``: it names it, or its base with the wildcard."""
    base, parameter = split(channel)
    declared = set(declared)
    return channel in declared or (parameter is not None and f"{base}:{WILDCARD}" in declared)


def undeclared(declared: Iterable[str], channels: Iterable[str]) -> list[str]:
    """The channels of ``channels`` the declaration does not cover, sorted."""
    declared = tuple(declared)
    return sorted({c for c in channels if not covers(declared, c)})


def unrendered(declared: Iterable[str], channels: Iterable[str]) -> list[str]:
    """The entries of a declaration that cover none of ``channels`` (a channel declared but never sent), in order."""
    channels = set(channels)
    return [d for d in declared if not any(covers((d,), c) for c in channels)]


def legend(names: Iterable[str] | None = None) -> list[dict]:
    """The legend of the roles table: {channel, meaning} for each base channel named in ``names`` (all when None), in
    vocabulary order; a parameterized one as ``name:<parameter>``."""
    bases = None if names is None else {split(n)[0] for n in names}
    return [{"channel": f"{c.name}:<{c.parameter}>" if c.parameter else c.name, "meaning": c.meaning}
            for c in _VOCABULARY if bases is None or c.name in bases]


# ----- tagged pieces ------------------------------------------------------------------------------------------------
def _channel_set(channels: str | Iterable[str]) -> frozenset:
    names = (channels,) if isinstance(channels, str) else tuple(channels)
    if not names:
        raise ValueError("a tagged piece names at least one channel (fixed() for the harness's own words)")
    return frozenset(check(name) for name in names)


@dataclass(frozen=True)
class Prompt:
    """A model-facing text built from tagged pieces: the text, the union of the channels of its non-empty pieces, and
    its pictures in order, each (path, channels). ``+`` joins two prompts; a ``str`` is not accepted (``fixed``)."""
    text: str = ""
    channels: frozenset = frozenset()
    images: tuple = ()                 # ((path, frozenset of channels), ...)

    def __post_init__(self):
        if not isinstance(self.text, str):
            raise TypeError(f"a prompt's text is a str, not {type(self.text).__name__}")

    def __add__(self, other: "Prompt") -> "Prompt":
        if not isinstance(other, Prompt):
            return NotImplemented
        return Prompt(self.text + other.text, self.channels | other.channels, self.images + other.images)

    def __bool__(self) -> bool:
        return bool(self.text or self.images)

    @property
    def image_paths(self) -> tuple[str, ...]:
        return tuple(str(path) for path, _ in self.images)

    @property
    def all_channels(self) -> tuple[str, ...]:
        """Every channel of its text and its pictures, sorted."""
        found = set(self.channels)
        for _, channels in self.images:
            found |= channels
        return tuple(sorted(found))

    def map_text(self, function) -> "Prompt":
        """The same pieces with ``function`` applied to the text (strip, tidy); a text that becomes blank shows
        nothing, so it keeps no channel."""
        text = function(self.text)
        return Prompt(text, self.channels if text.strip() else frozenset(), self.images)

    def strip(self) -> "Prompt":
        return self.map_text(str.strip)

    def otherwise(self, text: str) -> "Prompt":
        """Itself, or the harness's ``text`` (fixed) when its text is blank."""
        return self if self.text.strip() else Prompt(text, frozenset(), self.images)

    def with_images(self, *pictures: "Prompt") -> "Prompt":
        """The same text with the pictures of ``pictures`` appended."""
        out = self
        for picture_prompt in pictures:
            out = Prompt(out.text, out.channels, out.images + picture_prompt.images)
        return out

    def turn(self, tools: Sequence[dict] = ()):
        """The gateway turn of this prompt: its text, its pictures, the tools whose results it carries and its
        channels."""
        from .gateways.base import GatewayTurn
        return GatewayTurn(text=self.text, image_paths=self.image_paths, tools=tuple(tools),
                           channels=self.all_channels)


def tag(channels: str | Iterable[str], text: Any) -> Prompt:
    """A piece of the given channel(s); a blank text shows nothing and carries none."""
    if not isinstance(text, str):
        raise TypeError(f"a tagged piece is a str, not {type(text).__name__}")
    found = _channel_set(channels)
    return Prompt(text, found if text.strip() else frozenset())


def fixed(text: str) -> Prompt:
    """The harness's own words (instructions, reply format, ids, counters): no channel."""
    if not isinstance(text, str):
        raise TypeError(f"fixed words are a str, not {type(text).__name__}")
    return Prompt(text)


def picture(channels: str | Iterable[str], path: Any) -> Prompt:
    """A picture of the given channel(s), with no text."""
    return Prompt("", frozenset(), ((str(path), _channel_set(channels)),))


def pictures(channel_of: Any, paths: Iterable[Any]) -> Prompt:
    """Pictures, each of ``channel_of(index, path)``'s channel(s) (or of the one channel ``channel_of`` names)."""
    out = Prompt()
    for index, path in enumerate(paths):
        out = out + picture(channel_of(index, path) if callable(channel_of) else channel_of, path)
    return out


def piece(value: Any, where: str = "a value") -> Prompt:
    """A value as a piece: a Prompt as it is, an int (an id or a count) as fixed words; anything else is refused."""
    if isinstance(value, Prompt):
        return value
    if isinstance(value, int) and not isinstance(value, bool):
        return fixed(str(value))
    raise TypeError(f"{where}: an untagged {type(value).__name__}; tag it with its channel (tag) or mark it as the "
                    f"harness's own words (fixed)")


def cat(*parts: Any) -> Prompt:
    """The parts joined: a str is the harness's own words, a Prompt keeps its channels."""
    out = Prompt()
    for part in parts:
        out = out + (fixed(part) if isinstance(part, str) else piece(part))
    return out


def join(separator: str, parts: Iterable[Any]) -> Prompt:
    """The parts (Prompts, or ints) joined by the harness's ``separator``."""
    out, first = Prompt(), True
    for part in parts:
        out = out + (piece(part) if first else fixed(separator) + piece(part))
        first = False
    return out


def fill(template: str | Template, /, **values: Any) -> Prompt:
    """``string.Template(template).substitute(values)`` as a Prompt: the template's own text is fixed, each ``$name``
    the piece its value gives (``piece``: a Prompt or an int; a plain str is refused). The text is exactly the one
    ``substitute`` gives (same escapes, a missing name a KeyError, an invalid placeholder a ValueError)."""
    template = template if isinstance(template, Template) else Template(template)
    source, out, position = template.template, Prompt(), 0
    for match in template.pattern.finditer(source):
        out = out + fixed(source[position:match.start()])
        position = match.end()
        named = match.group("named") or match.group("braced")
        if named is not None:
            out = out + piece(values[named], f"${named}")
        elif match.group("escaped") is not None:
            out = out + fixed(template.delimiter)
        else:
            raise ValueError(f"invalid placeholder in the template at position {match.start()}")
    return out + fixed(source[position:])


def fill_fixed(template: str | Template, values: Mapping[str, Any]) -> Prompt:
    """A template whose every value is the harness's own words (instructions with their numbers and the shared
    words of its protocol)."""
    return fill(template, **{name: fixed(str(value)) for name, value in values.items()})


__all__ = ["CAMERA", "CHANNELS", "Channel", "ChannelError", "MODE", "PARAMETER_FORMS", "Prompt", "ROLE", "TOOL",
           "WILDCARD", "cat", "check", "check_declaration", "covers", "fill", "fill_fixed", "fixed", "join", "legend",
           "piece", "picture", "pictures", "split", "tag", "undeclared", "unrendered"]
