"""A harness's command contract, declared once, in its package, as data (``Contract``): the models it calls (``Role``,
none for a reference bound), the inputs it takes beyond the shared ones (``level``, ``start_pose_map``, ``seed``,
``oracle``), its settings (U: the start is unknown; K: the start pose on the map is given; a labelled oracle row
``oracle-<what>``, with the oracle channels it reads, alone or as one row beside U and K), whether its method reads a
parse of the map
(``reads_map_parse``: only then does ``preflight`` demand a cached one, and not for a run that shows no map,
``reads_map_parse_in``), whether its method reads no map
(``map_free``: in setting U the evaluation side then records the start check as not applicable) or reads none in the
runs that choose one option's value (``map_free_option``: a harness that runs with or without the map), whether its
runs can show an all-white picture of the map's size in place of the map (``blank_map_option``: the map ladder's no-map
rung), whether it reads the map but names no place on it (``localization_free``: in setting U the start check is not
applicable either),
its options (``Option``: a fixed list of values, the default first, and how a value reaches the command), the event
kinds that mean a model call is pending (what the runner's watchdog reads), its budgets (a dataclass of ints and
floats, ``budgets_from``) and its one-line summary; and the blocked check's role a harness that asks a model for it
declares (``BLOCKED_CHECK``: MapGPT 0.2.0 alone in the code as it is), the blocked-note option every harness offers (``blocked_note_option``) and the benchmark caps
every harness runs under (``Caps``, the run ledger's limits from them: ``ledger_limits``).

The command every harness keeps is built from it (``command``). The runner reads it (``python -m <harness> describe``,
in a process of its own) and gives a run's models and options through it (``Role.argv``, ``option_flags``); the
providers whose keys a run needs are ``providers_used``.
"""
from __future__ import annotations

import argparse
import dataclasses
from dataclasses import dataclass
import json
import math
import re
import typing
from typing import Any, Callable, Mapping, Sequence

from mapnav_toolkit.blocked_notes import BLOCKED_NOTES
from mapnav_toolkit.decisions import PROVIDERS, family_words, provider_of
from mapnav_toolkit.refusal import Refused
from .channels import check_declaration
from .gateways import BACKENDS, CLI_EFFORTS, DEFAULT_FRONTIER_MODEL, MODEL_FAMILIES, NO_EFFORT, model_family

SETTINGS = ("U", "K")                       # U: the start is unknown; K: the start pose on the map is given
# A labelled oracle row's setting, "oracle-<what>" (the evaluation side's run config holds the same rule and the
# channel names, mapnav_eval.run_config: SETTING_RE, ORACLE_CHANNELS; the runner checks a contract against them).
ORACLE_SETTING = re.compile(r"oracle-[a-z0-9_-]+")
# The inputs a harness may take beyond the shared ones: the map's level, the start pose on the map (setting K), the
# run's seed (a harness whose own choices are random: the runner gives the episode's), the oracle channel's socket (a
# labelled oracle row: its reads are labelled and logged on the evaluation side), the robot card of the robot the
# method is told it has (``mapnav_toolkit.robot_card``: the runner gives the told robot's card, by default the card of
# the body that executes the run), and the run's public episode identity (the episode row's ``public.episode_id`` and the
# run's repeat index, O109: a harness whose own draws must be one per episode and repeat and shared across a paired
# comparison's arms; nothing of the evaluation side, not the simulator's seed, reaches it by this).
INPUTS = ("level", "start_pose_map", "seed", "oracle", "robot_card", "episode")
# A map-free harness (``Contract.map_free``): its method reads no map. It is still handed the raw map (the shared input,
# owner decision R10) but none of its roles is shown anything of it (MAP_CHANNELS, the channels made from the map or
# placed on it) and it takes no input about it (MAP_INPUTS: the map's level; the oracle relay, which hands truth about
# the map). In setting U the evaluation side then has no start check to apply (a localization is judged on the method's
# own topology, which a map-free method has none of): the runner records it as not applicable (mapnav_runner.gate). A
# harness declares nothing to read the map (the default, False), so the start check can never be dropped by omission.
MAP_CHANNELS = ("map_image", "map_text", "start_pose", "true_pose", "level", "harness_route", "told_route")
MAP_INPUTS = ("level", "oracle")
# The channels only a labelled oracle row may show (``setting_sees``): a role that holds one declares it once, as it
# declares setting K's ``start_pose``, and a run in setting U or K gives its gateway the declaration without it, so that
# gateway refuses the channel. Owner review pending (docs/DECISIONS.md, O75). ``told_route``: the route the
# evaluation side tells a row whose channels hold ``route`` (O105).
ORACLE_ROW_CHANNELS = ("true_pose", "told_route")
# The declaration each such channel is shown as, by the relay channel that carries it (``mapnav_eval.run_config.
# ORACLE_CHANNELS``): in a harness of several labelled oracle rows beside U and K (``Contract.oracle_channels`` a
# mapping), a row's declaration holds only the ones its own channels carry (``setting_sees``).
ORACLE_ROW_SHOWS = {"pose": "true_pose", "route": "told_route"}
# The tools whose results are made from the map: the route planner on the method's own parse and "you are here" (the
# parse's node nearest the start pose), neither registered since the text tool path went (fw-1; the names stay so a
# declaration naming one is still refused); and ``map``, the owned map (P31, ``mapnav_agent.tools.MAP_TOOL``), made
# from the method's reading of the map, whose ``way_to`` names places on it. A map-free role is neither offered one
# nor shown its result (``tool_result:<tool>``, or ``tool_result:*``, which covers them); a localization-free harness
# offers one only by an option value it declares localizing (``Contract.option_tools``).
MAP_TOOLS = ("routes", "you_are_here", "map")
# Checked against every channel of the vocabulary (mapnav_agent.channels) and every input (INPUTS): a role shown
# ``tool_result:routes`` or ``tool_result:you_are_here`` (a route or a node of the map's parse), or offered either
# tool, is not map-free; the channel's base name alone would miss it. ``start_pose_map`` stays off
# MAP_INPUTS on purpose: every harness that runs K
# must take it (Contract), so a map-free harness is handed it in K and leaves it unread, as it does the raw map (R10),
# and no role of it may be shown it (``start_pose`` is a MAP_CHANNEL); the runner says "handed, unread (map-free)" for
# both (``mapnav_runner.designs.Design.inputs_used``, ``./mapnav roles``). Owner review pending.
# A harness whose method names no place on the map (``Contract.localization_free``): it may read the map and its own
# parse of it (``map_text``, owner decision O70), but none of its roles is shown a route on the map (PLACE_CHANNELS) or
# the result of a tool made from the parse (MAP_TOOLS, or ``tool_result:*``), nor offered such a tool, so it has no way
# to name a place and never localizes on the map. In setting U the evaluation side then has no start check to apply (a
# localization names a node of the method's own parse): the runner records it as not applicable (mapnav_runner.gate),
# and a run that localizes is a failed method after its trip (mapnav_runner.scoring.localization_breach). A harness
# declares nothing to name places (the default, False), so the start check can never be dropped by omission.
# ``told_route`` is not among them although it names places: it is an oracle row's channel (``ORACLE_ROW_CHANNELS``), so no run in
# setting U, the one whose start check a place channel would void, is ever shown it (``setting_sees``), and such a row's start is given.
PLACE_CHANNELS = ("harness_route",)
START_POSE_KEYS = ("fx", "fy", "heading_map_deg")
# How an option's value reaches the navigate command (Option.reaches).
VALUE, SWITCH, CARD, CAMERAS = "value", "switch", "card", "cameras"
SWITCH_VALUES = ("no", "yes")               # a switch option: its flag for "yes", nothing for "no"
NO_CARD = "none"                            # a card option's first value: no card, no flag
CARD_ENVIRONMENT = "simulation"             # a card option offers the cards for simulation (every run here is one)
# A role's cameras (``camera_option``): "all" (every camera of the run's rig, in its order: the default, today's
# behaviour) or a comma-separated list of the rig's camera ids (``mapnav_eval.sim.rig``: plain names). What a role
# needs of them (``CAMERA_NEEDS``): "any" (at least one camera), "four_directions" (exactly one camera nearest each of
# ahead, right, behind and left: a role whose request names those four views). The runner checks a run's choice against
# its rig before the run folder exists (``camera_problems``); the harness keeps the chosen views
# (``mapnav_agent.memory.select_views``).
ALL_CAMERAS = "all"
CAMERA_LIST = re.compile(r"[a-z][a-z0-9_]{0,31}(,[a-z][a-z0-9_]{0,31})*")
CAMERA_NEEDS = ("any", "four_directions")
# What a method's tools may read on the method side (``tool_input_option``): a set of the rig's channel data types
# (``mapnav_eval.sim.sensors``, fw-16), spelled as its data types joined by "+" with rgb first and always held (the
# model's own pictures), e.g. "rgb", "rgb+normals", "rgb+lidar0.ranges" (a full channel name: one sensor's channel,
# for a sensor that is not a camera). "rgbd" is the one v1 spelling ({rgb, depth}), kept so every record
# and config of before reads the same. A harness's option offers the spellings of what its tools can read (its
# declaration, not a framework table), and a run's value is the spelling of what its tools read
# (``tool_input_problem``); the plan checks the data types against the rig's method channels (``read_problems``).
TOOL_INPUT_OPTION = "tool_input"
DEFAULT_TOOL_INPUT = "rgb"
TOOL_INPUT_V1 = {"rgbd": ("rgb", "depth")}
READS_REFUSED = "SENSOR-READS"


def backend_of(model: str) -> str | None:
    """The backend a model id names by its prefix (its family's, ``gateways.MODEL_FAMILIES``); None for an id no
    prefix names."""
    family = model_family(model)
    return family.backend if family is not None else None


@dataclass(frozen=True)
class Role:
    """One model a harness calls: its name (the runner's ``--model ROLE=MODEL``, the records' ``models`` key), the stem
    of its navigate flags, what it does, and what is the role's own. A CLI role runs a frontier model on a model's
    command-line client, or on a backend that stands for one (Jev's API, which reads a key, ``providers_used``, and
    takes no effort): it declares only its default effort; its model is the framework's default frontier model
    (``gateways.DEFAULT_FRONTIER_MODEL``) unless a run names another, on any backend of ``gateways.BACKENDS``. An API
    role runs a decision model over System One's HTTP API: it declares its default model (``model``, an id that names
    its provider, ``decisions.DECISION_FAMILIES``); a run may name another model and its provider, any of
    ``decisions.PROVIDERS`` (the role's backend)."""
    name: str
    stem: str
    help: str
    effort: str | None = None                                    # a CLI role: its default effort
    model: str | None = None                                     # an API role: its model
    # What it is shown per call: its declaration in mapnav_agent.channels' vocabulary (a camera channel may name the
    # wildcard, rgb:*). Every call is checked against it before it is sent (RecordedGateway, SessionGateway.declare)
    # and each harness's golden trips send exactly it; ``./mapnav roles`` prints it (owner decision R9 a).
    sees: tuple[str, ...] = ()

    def __post_init__(self):
        where = f"role {self.name!r}"
        if not re.fullmatch(r"[a-z]+(_[a-z]+)*", self.name) or not re.fullmatch(r"[a-z]+(-[a-z]+)*", self.stem):
            raise ValueError(f"{where}: its name is lower-case words joined by _, its stem words joined by -")
        if (self.effort is None) == (self.model is None):
            raise ValueError(f"{where}: give its default effort (a CLI role) or its one model (an API role)")
        if self.effort is not None and self.effort not in CLI_EFFORTS:
            raise ValueError(f"{where}: effort {self.effort!r} is not one of {list(CLI_EFFORTS)}")
        if self.model is not None and not self.model.strip():
            raise ValueError(f"{where}: its model id is empty")
        if self.model is not None and provider_of(self.model) is None:
            raise ValueError(f"{where}: its model {self.model!r} names no provider by its id ({self._families()})")
        check_declaration(self.sees, f"{where}: what it sees")

    @property
    def cli(self) -> bool:
        """It runs a frontier model on a backend of ``gateways.BACKENDS``: a model's command-line client, or what stands
        for one (it takes a backend, an effort unless its backend takes none, and gateway options)."""
        return self.effort is not None

    @property
    def backends(self) -> tuple[str, ...]:
        """The backends a run may give it: every registered CLI backend for a CLI role (``gateways.BACKENDS``), every
        provider for an API role (``decisions.PROVIDERS``)."""
        return tuple(BACKENDS) if self.cli else tuple(PROVIDERS)

    def _named(self, model: str) -> str | None:
        """The backend (a CLI role) or provider (an API role) a model id names by its family; None if none does."""
        return backend_of(model) if self.cli else provider_of(model)

    def _families(self) -> str:
        """The model families and the backend or provider each names, as words for a refusal."""
        if not self.cli:
            return family_words()
        return ", ".join(f"{prefix}*: {family.backend}" for prefix, family in MODEL_FAMILIES.items())

    def flag(self, what: str) -> str:
        """Its navigate flag: ``what`` is model, backend, effort or option."""
        return f"--{self.stem}-{what}"

    def resolve(self, model: str | None = None, backend: str | None = None, effort: str | None = None) -> dict:
        """The model it runs: {model, backend, and effort (a CLI role)}, the given values over its defaults. Its model
        is the given one, else its default (a CLI role: the framework's, ``gateways.DEFAULT_FRONTIER_MODEL``; an API
        role: its own); its backend (a CLI role's backend, an API role's provider) the given one, else the one its
        model's id names (``gateways.MODEL_FAMILIES``, ``decisions.DECISION_FAMILIES``); its effort the given one, else
        its default, or ``gateways.NO_EFFORT`` on a backend that takes none. ValueError for an empty model id, an
        unknown backend or effort, an effort given to an API role or on a backend that takes none, a model of another
        backend than the one given, a model of no family given without its backend, a model its backend does not run
        (``SessionGateway.models``), and a backend given without a model when the default model runs on another
        backend."""
        if model is not None and not model.strip():
            raise ValueError(f"{self.name}: the model id is empty")
        kind = "backend" if self.cli else "provider"
        if backend is not None and backend not in self.backends:
            raise ValueError(f"{self.name}: {kind} {backend!r} is not one of {list(self.backends)}")
        if effort is not None and not self.cli:
            raise ValueError(f"{self.name}: this model takes no effort")
        if effort is not None and effort not in (*CLI_EFFORTS, NO_EFFORT):
            raise ValueError(f"{self.name}: effort {effort!r} is not one of {list(CLI_EFFORTS)}")
        chosen = (DEFAULT_FRONTIER_MODEL if self.cli else self.model) if model is None else model
        own = self._named(chosen)
        if backend is None and own is None:
            raise ValueError(f"{self.name}: model {chosen!r} names no {kind} by its id ({self._families()}): give its "
                             f"{kind} too (one of {list(self.backends)})")
        if backend is not None and own not in (None, backend):
            if model is None:
                raise ValueError(f"{self.name}: {kind} {backend!r} needs a model of its own: the default model "
                                 f"{chosen!r} runs on {own}")
            raise ValueError(f"{self.name}: model {chosen!r} runs on {own}, not on {backend}")
        resolved = {"model": chosen, "backend": backend or own}
        if not self.cli:
            return resolved
        runs = BACKENDS[resolved["backend"]].models
        if runs is not None and chosen not in runs:
            raise ValueError(f"{self.name}: backend {resolved['backend']} runs {list(runs)}, not {chosen!r}")
        if not BACKENDS[resolved["backend"]].takes_effort:
            if effort not in (None, NO_EFFORT):
                raise ValueError(f"{self.name}: backend {resolved['backend']} takes no effort, not {effort!r}")
            return {**resolved, "effort": NO_EFFORT}
        if effort == NO_EFFORT:
            raise ValueError(f"{self.name}: effort {effort!r} is not one of {list(CLI_EFFORTS)}")
        return {**resolved, "effort": effort or self.effort}

    def argv(self, resolved: Mapping[str, str], executable: str | None = None) -> list:
        """The navigate flags that give this role the model ``resolved`` (``resolve``'s) and, for a CLI role, the
        client ``executable`` (none: the one on the method's PATH); a backend without an effort has no effort flag."""
        out = [self.flag("backend"), resolved["backend"], self.flag("model"), resolved["model"]]
        if self.cli and resolved["effort"] != NO_EFFORT:
            out += [self.flag("effort"), resolved["effort"]]
        if executable:
            if not self.cli:
                raise ValueError(f"{self.name}: only a CLI model takes an executable")
            out += [self.flag("option"), f"executable={executable}"]
        return out

    def as_dict(self) -> dict:
        return {**dataclasses.asdict(self), "sees": list(self.sees)}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Role":
        return cls(**{**data, "sees": tuple(data.get("sees") or ())})


@dataclass(frozen=True)
class Option:
    """A harness option: its name (the runner's ``--option NAME=VALUE``), its navigate flag, what it does, how a value
    reaches the command (``reaches``) and its values, the default first. VALUE: the flag with the value; SWITCH
    (values ``SWITCH_VALUES``): the flag alone for "yes"; CARD: the flag with the file of the repository's robot card
    of that id, nothing for ``NO_CARD`` (its values, NO_CARD and the cards for simulation, are found when asked for)."""
    name: str
    flag: str
    help: str
    reaches: str = VALUE
    values: tuple[str, ...] = ()
    needs: str | None = None                                     # a camera option only: what its role needs

    def __post_init__(self):
        where = f"option {self.name!r}"
        if self.reaches not in (VALUE, SWITCH, CARD, CAMERAS) or not self.flag.startswith("--"):
            raise ValueError(f"{where}: reaches one of {[VALUE, SWITCH, CARD, CAMERAS]} through a --flag")
        if (self.reaches == CAMERAS) != (self.needs is not None):
            raise ValueError(f"{where}: a camera option (and only one) names what its role needs")
        if self.reaches == CAMERAS and (tuple(self.values) != (ALL_CAMERAS,) or self.needs not in CAMERA_NEEDS):
            raise ValueError(f"{where}: a camera option's default is {ALL_CAMERAS!r} and it needs one of "
                             f"{list(CAMERA_NEEDS)}")
        if self.reaches == VALUE and (not self.values or len(set(self.values)) != len(self.values)):
            raise ValueError(f"{where}: its distinct values, the default first")
        if self.reaches == SWITCH and tuple(self.values) != SWITCH_VALUES:
            raise ValueError(f"{where}: a switch takes {list(SWITCH_VALUES)}")
        if self.reaches == CARD and self.values and self.values[0] != NO_CARD:
            raise ValueError(f"{where}: a card option's first value is {NO_CARD!r}")

    @classmethod
    def switch(cls, name: str, flag: str, help: str) -> "Option":
        return cls(name, flag, help, SWITCH, SWITCH_VALUES)

    @classmethod
    def card(cls, name: str, flag: str, help: str) -> "Option":
        return cls(name, flag, help, CARD)

    def allowed(self) -> tuple[str, ...]:
        """Its values, the default first."""
        if self.reaches == CARD and not self.values:
            from mapnav_toolkit.robot_card import CardError, card_ids
            try:
                return (NO_CARD, *card_ids(CARD_ENVIRONMENT))
            except CardError as exc:                 # a repository card the loader refuses
                raise Refused(str(exc)) from None
        return tuple(self.values)

    def accepts(self, value: Any) -> bool:
        """Whether ``value`` is one of its values (a camera option: "all" or a list of distinct camera ids)."""
        if self.reaches == CAMERAS:
            return isinstance(value, str) and camera_selection(value) is not False
        return value in self.allowed()

    def argv(self, value: str) -> list:
        """The navigate flags that give the method this value."""
        if self.reaches in (VALUE, CAMERAS):
            return [self.flag, value]
        if self.reaches == SWITCH:
            return [self.flag] if value == SWITCH_VALUES[1] else []
        if value == NO_CARD:
            return []
        from mapnav_toolkit.robot_card import card_path
        return [self.flag, str(card_path(value))]

    def as_dict(self) -> dict:
        out = {"name": self.name, "flag": self.flag, "help": self.help, "reaches": self.reaches,
               "values": list(self.allowed())}
        if self.needs is not None:
            out["needs"] = self.needs
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Option":
        return cls(**{**data, "values": tuple(data["values"])})


def camera_selection(value: str) -> "tuple[str, ...] | None | bool":
    """A camera option's value: None for "all", the camera ids in order for a list; False when it is neither (an
    empty, malformed or repeating list)."""
    if value == ALL_CAMERAS:
        return None
    if not isinstance(value, str) or not CAMERA_LIST.fullmatch(value):
        return False
    ids = tuple(value.split(","))
    return ids if len(set(ids)) == len(ids) and ALL_CAMERAS not in ids else False


def camera_option(role: Role, needs: str = "any") -> Option:
    """The option choosing the cameras ``role`` is shown (``<role>_cameras``, flag ``--<stem>-cameras``): "all" (the
    default: every camera of the run's rig) or a comma-separated list of the rig's camera ids; ``needs`` is what the
    role needs of them (``CAMERA_NEEDS``)."""
    words = {"any": "at least one camera",
             "four_directions": "exactly one camera nearest each of ahead, right, behind and left"}
    return Option(f"{role.name}_cameras", f"--{role.stem}-cameras",
                  f"the cameras the {role.name.replace('_', ' ')} is shown: all (every camera of the run's rig) or a "
                  f"comma-separated list of the rig's camera ids; it needs {words.get(needs, needs)}",
                  CAMERAS, (ALL_CAMERAS,), needs)


def camera_problems(options: Sequence[Option], values: Mapping[str, str], rig: Mapping[str, Mapping]) -> list:
    """Why a run's rig cannot serve its harness's camera options (empty: it can). ``rig``: {camera id: {bearing_deg,
    pitch_deg}} in the rig's order (``mapnav_eval.sim.rig.Rig.summary``); ``values``: each option's value."""
    from .memory import nearest_direction
    out = []
    for option in options:
        if option.reaches != CAMERAS:
            continue
        value = values.get(option.name, ALL_CAMERAS)
        chosen = camera_selection(value)
        if chosen is False:
            out.append(f"option {option.name}: {value!r} is not 'all' or a list of distinct camera ids")
            continue
        ids = list(rig) if chosen is None else list(chosen)
        missing = [c for c in ids if c not in rig]
        if missing:
            out.append(f"option {option.name}: the rig has no camera {missing} (its cameras: {list(rig)})")
            continue
        if not ids:
            out.append(f"option {option.name}: the rig has no camera")
        elif option.needs == "four_directions":
            seen: dict = {}
            for c in ids:
                seen.setdefault(nearest_direction(float(rig[c]["bearing_deg"])), []).append(c)
            bad = {word: cams for word, cams in seen.items() if len(cams) > 1}
            lacking = [w for w in ("ahead", "right", "behind", "left") if w not in seen]
            if bad or lacking:
                why = "; ".join([f"{', '.join(cams)} all look {word}" for word, cams in bad.items()]
                                + ([f"none looks {', '.join(lacking)}"] if lacking else []))
                out.append(f"option {option.name} ({value}): the role needs exactly one camera nearest each of ahead, "
                           f"right, behind and left: {why}; name four cameras of the rig with --option "
                           f"{option.name}=ID,ID,ID,ID")
    return out


def read_problems(reads: Sequence[str], options: Sequence[Option], values: Mapping[str, str],
                  channels: Mapping[str, Mapping]) -> list:
    """Why a run's rig cannot serve what its harness reads (empty: it can). A read is a full channel name
    (``<sensor>.<channel>``, ``lidar0.ranges``: that channel of the rig) or a camera data type (``depth``: that channel
    of every camera its roles are shown, their camera options; none: every camera); each must be in the rig and
    ``method``-privileged. ``channels``: the rig's channels (``mapnav_eval.sim.rig.Rig.channel_summary``). A labelled
    oracle row's own channels go through its oracle input, never here."""
    cameras = list(dict.fromkeys(ch["sensor"] for ch in channels.values() if ch["kind"] == "camera"))
    shown: list = []
    for option in options:
        if option.reaches == CAMERAS:
            chosen = camera_selection(values.get(option.name, ALL_CAMERAS))
            shown += cameras if chosen in (None, False) else [c for c in chosen if c in cameras]
    out = []
    for read in dict.fromkeys(reads):
        if "." in read:
            names, where = [read], None
        else:
            names, where = [f"{cam}.{read}" for cam in dict.fromkeys(shown or cameras)], "camera"
        for name in names:
            ch = channels.get(name)
            if ch is None and where is None:
                out.append(f"{READS_REFUSED}: the harness reads {read!r} and the rig has no such channel (its "
                           f"channels: {sorted(channels)}); give a rig whose sensors carry it")
            elif ch is None:
                cam = name.rsplit(".", 1)[0]
                out.append(f"{READS_REFUSED}: the harness reads {read!r} and camera {cam!r} of the rig gives none (its "
                           f"channels: {[n for n, c in channels.items() if c['sensor'] == cam]}); give a rig whose "
                           f"cameras carry it")
            elif ch["privilege"] != "method":
                out.append(f"{READS_REFUSED}: the harness reads {read!r} and {name} is {ch['privilege']}-privileged;"
                           " a method reads method channels only")
    return out


def tool_input_reads(value: str) -> tuple[str, ...]:
    """The data types a ``tool_input`` value holds (``TOOL_INPUT_V1``'s spelling, or its "+"-joined data types)."""
    return TOOL_INPUT_V1.get(value) or tuple(value.split("+"))


def tool_input_value(reads: Sequence[str]) -> str:
    """The spelling of what tools read: rgb (always held) first, then the rest sorted, joined by "+" (``{rgb,
    depth}``: its v1 spelling, "rgbd")."""
    held = (DEFAULT_TOOL_INPUT, *sorted(set(reads) - {DEFAULT_TOOL_INPUT}))
    return next((name for name, kinds in TOOL_INPUT_V1.items() if set(kinds) == set(held)), "+".join(held))


def reads_in(reads: Sequence[str], reads_option: str | None, options: Sequence[Option],
             values: Mapping[str, Any], option_reads: Mapping[str, Mapping[str, Sequence[str]]] | None = None) -> tuple[str, ...]:
    """The camera data types a run reads: a contract's ``reads``, plus the data types of its ``reads_option``'s value
    (``tool_input_reads``; not given: the option's default), plus those its ``option_reads`` names for the run's option values
    (one not given: its default). One rule for ``Contract.reads_in`` and the runner's ``Design.reads_in``."""
    extra: tuple = ()
    if reads_option is not None:
        default = next(o.values[0] for o in options if o.name == reads_option)
        extra = tool_input_reads(values.get(reads_option, default))
    defaults = {o.name: o.values[0] for o in options}
    for name, by_value in (option_reads or {}).items():
        extra += tuple(by_value.get(values.get(name, defaults.get(name)), ()))
    return tuple(dict.fromkeys((*reads, *extra)))


def tool_input_option(reads: Sequence[Sequence[str]] = ()) -> Option:
    """What a method's tools may read on the method side (the owner's word of 2 Nov 2026, O83, and fw-16: "friendly to
    every sensory input that isaac sim supports, so no hard coded rule"): the spellings of the data types the
    harness's tools can read (``reads``: one set each, as the harness declares them), rgb alone first and by default.
    Its own check of its options refuses a value that is not the spelling of what its tools read
    (``tool_input_problem``, through ``Contract.check_options``). It sets what a tool may read and nothing else: a
    model's own pictures are its role's channels, the same in every type, and the point controller's own reader of
    depth does not look at it."""
    values = tuple(dict.fromkeys(tool_input_value(r) for r in ((), *reads)))
    types = "; ".join(f"{name}: {', '.join(tool_input_reads(name))}" for name in values)
    return Option(TOOL_INPUT_OPTION, "--tool-input", f"what the method's tools may read on the method side ({types}); the "
                                                     "model's own pictures are the same in every type",
                  values=values)


def tool_input_problem(chosen: str, reads: Sequence[str]) -> str | None:
    """Why a run's ``tool_input`` is not its tools', or None: it is the spelling of the data types its tools read
    (``reads``, ``tool_input_value``), so a value that lacks one is refused, and so is one that holds more than they
    read: a run's value says what its tools read, no more."""
    needed = set(reads)
    read = sorted(needed)
    fits = tool_input_value(read)
    if chosen == fits:
        return None
    lacks = not needed <= set(tool_input_reads(chosen))
    return (f"{TOOL_INPUT_OPTION} {chosen} {'does not hold what its tools read' if lacks else 'holds more than its tools read'}, "
            f"{read}: its type is {fits}")


def option_flags(options: Sequence[Option], values: Mapping[str, str]) -> list:
    """The navigate flags of every option's value, in the options' order."""
    return [arg for option in options for arg in option.argv(values[option.name])]


@dataclass(frozen=True)
class Contract:
    """A harness's command contract (see the module text). ``check_options``: the harness's own check of its options'
    flags (the parsed navigate arguments), run by ``preflight`` and by ``describe --check-options``; it returns what
    it loaded (merged into preflight's result) or raises Refused.

    A harness with no role calls no model (a reference bound, ``harnesses/reference/``): it declares no pending kinds,
    and its ``navigate`` needs only ``--execute``. A harness with a labelled oracle row (``ORACLE_SETTING``) names the
    channels the row reads (``oracle_channels``) and takes the ``oracle`` input, the socket of the evaluation side's
    relay of those channels; no other harness takes either. It runs only in its oracle settings (a reference bound), or
    in setting U or K and one such row (owner review pending, docs/DECISIONS.md O75), or in U or K and several such rows,
    each named with its own channels (``oracle_channels`` a mapping {row: channels}; O105): the variants share all
    its code but the compared part, the socket reaches its oracle rows alone, and its runs in U and K open no channel."""
    package: str
    summary: str
    settings: tuple[str, ...]
    roles: tuple[Role, ...]
    budgets_class: type
    inputs: tuple[str, ...] = ()
    options: tuple[Option, ...] = ()
    pending_kinds: tuple[str, ...] = ()
    check_options: Callable[[argparse.Namespace], Mapping[str, Any]] | None = None
    oracle_channels: tuple[str, ...] | Mapping[str, tuple[str, ...]] = ()
    # C9: the tools each frontier role is offered ({role: (names)}: the tool registry's allowlist) and the folder of
    # its prompt set inside its package (None: it ships none; a harness names its folder, which ``describe`` checks
    # and hashes); both fixed per harness version.
    tools: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The tools a run adds by its options beyond ``tools`` (mip_nav's ``working_map=graph`` adds ``map``, P31): {option
    # name: {value: {role: (tool names, ...)}}}. A run choosing such a value offers the role ``tools`` and these
    # (``tools_in``) and is shown each one's result (``tool_result:<tool>``, ``sees_in``); ``tools`` stays what every
    # run is offered. A tool made from the map (MAP_TOOLS) is added so only by a localization-free harness's value that
    # it declares ``localizing`` (``option_tools_problems``). Empty: every run is offered ``tools``.
    option_tools: Mapping[str, Mapping[str, Mapping[str, tuple[str, ...]]]] = dataclasses.field(default_factory=dict)
    prompts: str | None = None
    # The skills it renders (``mapnav_agent.skills``): its plan, {moment: (skill ids)}, from the library at
    # ``skills_root`` (a folder; the repository's is harnesses/skills/). None declared: no skill bundle (its hash null).
    skills: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    skills_root: str | None = None
    # Its method reads no map (MAP_CHANNELS, MAP_INPUTS; map_free_problems): True only when declared, checked here and
    # again by the runner (the evaluation side), which then records setting U's start check as not applicable.
    map_free: bool = False
    # Its method reads the map but names no place on it (PLACE_CHANNELS, MAP_TOOLS; localization_free_problems):
    # True only when declared, checked here and again by the runner, which then records setting U's start check as
    # not applicable and fails a run that localizes. A map-free harness declares map_free instead.
    localization_free: bool = False
    # Its method reads a parse of the map (the method's own, from its parse cache, ``mapnav_toolkit.map_parse``):
    # ``preflight`` refuses a map without a cached parse only for such a harness's run that reads it
    # (``reads_map_parse_in``, owner decision O70), and hands the others none (the owner's choice (a), 28 Oct). True
    # unless declared, so the demand is never dropped by omission.
    reads_map_parse: bool = True
    # A harness that runs with or without the map (mip_nav): the option and the value whose runs read no map, (name,
    # value). Such a run is checked as a map-free harness is: each role's declaration narrowed to what a run without
    # the map may show (``map_free_sees``) must pass ``map_free_problems``, and the harness gives its gateways the
    # narrowed declaration in those runs; the runner treats the run as a map-free harness's
    # (``mapnav_runner.designs.Design.map_free_in``). None: every run reads what ``map_free`` says. Pending review.
    map_free_option: tuple[str, str] | None = None
    # A harness whose runs can show the model an all-white picture of the map's size in place of the map (mip_nav; the
    # map ladder's no-map rung, owner decision O40): the option and the value whose runs do so, (name, value). Nothing
    # else of such a run changes but the parse a white picture has none of (``reads_map_parse_in``, owner decision O70):
    # it is a map run (its roles' declarations, inputs and tools are a shown run's) whose model sees a white map. It
    # must stand (``blank_map_option_problems``): one of its options' values but the default, not its
    # ``map_free_option``, of a harness that names no place on the map. None: no run shows a white map. Pending review.
    blank_map_option: tuple[str, str] | None = None
    # The decision-model providers a run calls through its options, beyond its roles' (a tool behind one of its
    # functions that asks a decision model; owner decision O85): {option name: {value: (provider, ...)}}, each a
    # provider of ``decisions.PROVIDERS``. preflight requires their keys and the runner reads them for a run that
    # chooses such a value (``providers_in``), and for no other run. Empty: its options call none.
    option_providers: Mapping[str, Mapping[str, tuple[str, ...]]] = dataclasses.field(default_factory=dict)
    # The rig's camera data types its method reads (fw-16: a harness declares its reads and the plan checks them
    # against the rig's method channels, ``read_problems``): ``reads`` in every run (its model's pictures: rgb), and
    # those of the value of its ``reads_option`` (a ``tool_input`` option: what its tools read). Empty and None: it
    # reads no camera (a reference bound).
    reads: tuple[str, ...] = ()
    reads_option: str | None = None
    # The camera data types the runs of an option value read beyond ``reads`` (round 3 T5: mip_nav's ``go_to=point`` tells its
    # model a distance read from depth): {option name: {value: (data type, ...)}}; ``reads_in`` adds them, so the plan checks
    # them against the rig as it checks ``reads``. Empty: no option value reads more.
    option_reads: Mapping[str, Mapping[str, tuple[str, ...]]] = dataclasses.field(default_factory=dict)
    # The channels a role is shown in the runs of an option value beyond its ``sees`` (round 3 T5: mip_nav's ``go_to=point``
    # shows its navigator ``depth_point``): {option name: {value: {role: (channel, ...)}}}; ``sees_in`` adds them, so a run
    # without the value declares exactly its role's ``sees``. Empty: no option value shows more.
    option_sees: Mapping[str, Mapping[str, Mapping[str, tuple[str, ...]]]] = dataclasses.field(default_factory=dict)
    # The option values whose runs attach an outside MCP server (code nobody reviewed, as this user; fw-5): {option
    # name: (value, ...)}. The runner refuses such a run on a test area below sandbox level L1
    # (``mapnav_runner.sandbox.outside_tool_problem``). Empty: no option attaches one.
    outside_tools: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The option values whose runs tell the model no robot card although the harness takes the ``robot_card`` input
    # (mip_nav's ``robot_words=small_robot``): {option name: (value, ...)}. The runner gives such a run no card and
    # records none (``mapnav_runner.designs.Design.reads_card``), so report.json and the row identity never name a card
    # the model did not see. Empty: every run of a harness taking the input is told the told robot's card, if it has one.
    card_free: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The option values whose runs name places on the map although the harness declares ``localization_free``
    # (mip_nav's ``localize=yes``: the model may say where it believes it is, fw-19): {option name: (value, ...)}. The
    # runner applies setting U's start check to such a run and reads its localization rows
    # (``mapnav_runner.designs.Design.place_free_in``). Empty: every run of a localization-free harness names none.
    localizing: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The option values whose runs read no parse of the map although they show it (mip_nav's ``map_text=none``, the
    # picture-only ablation of P24 B2): {option name: (value, ...)}. ``reads_map_parse_in`` is False for such a run, so
    # it obtains no parse and its map reader is "none". Empty: a harness that reads a parse reads one in every run that
    # shows the map.
    parse_free: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The option values whose runs call no model at all, whatever the run's other options (a scripted endpoint in place
    # of every model; fw-13): {option name: (value, ...)}. A free run of a harness with model roles (``./mapnav
    # conformance``'s runner trip under its hook's OFFLINE_RUN) is allowed only with one of them
    # (``mapnav_runner.designs.Design.free_in``). None is a value its ``option_providers`` calls a provider for. Empty:
    # every run with a model role calls a model.
    free_options: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The file-name patterns (fnmatch) of the model-facing texts its records hold beyond the framework's own (a
    # gateway's prompt.txt, request bodies, tools.json, a picture's mark): the leak scan reads those too
    # (``mapnav_runner.leak_scan``, fw-5), so the scan names no harness's files. Empty: the framework's only.
    model_facing: tuple[str, ...] = ()
    # The seat each backend of its roles runs on (``mapnav_agent.seats``, fw-4): {backend: seat name}, "*" for every
    # backend not named. Empty: a CLI role runs on its backend's own framework seat, an API role on system_one. The
    # runner records each role's seat and client in the row identity (``seats.identity``).
    seats: Mapping[str, str] = dataclasses.field(default_factory=dict)
    # The option values whose runs are an ablation (mip_nav's routes cells, fw-22): {option name: (value, ...)}. Such a
    # run's record is a row of its own (``mapnav_runner.episode.row_label``: "ablation <name>=<value>"), so it never
    # pools into the main row its config would otherwise be refused from. Empty: no run is an ablation.
    ablations: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The client binary a seat of its own runs when the run hands it no CLI, found on this machine when the runner asks
    # (``describe``): a callable giving {seat name: path} (mip_nav: the CLI bundled in MIP's Agent SDK). The runner
    # hashes it into the row identity (``seats.identity.client_path``). None: its seats' defaults.
    seat_clients: Callable[[], Mapping[str, str]] | None = None
    # The least client version a seat must run for a model: {seat name: {model id: "major.minor.patch"}}, each with its
    # source beside the harness's constant (mip_nav: the API's own refusal of an older Claude Code CLI). Before a full
    # run that calls a listed model starts its folder, the runner asks the seat's client its version and refuses an
    # older one or one that does not answer (``mapnav_runner.episode.check_client_minimums``: SEAT_CLIENT_TOO_OLD);
    # ``./mapnav doctor`` reports each against it. Empty: no minimum.
    seat_client_minimums: Mapping[str, Mapping[str, str]] = dataclasses.field(default_factory=dict)
    # What a seat's wire was captured on: {seat name: {"version": "major.minor.patch", "models": (model id, ...)}}
    # (MAINTAINING.md 9.8, 9.9; mip_nav: ``client_text.CAPTURED_ON`` and ``client_text.MODEL_LINES``, the CLI and the models
    # whose own text its closed list pins). Before a full comparison run starts its folder, the runner refuses a role on
    # such a seat whose model is not one of those models, or whose client is another version or does not answer
    # (``mapnav_runner.episode.check_client_wire``: SEAT_CLIENT_UNPINNED); a diagnostic run is warned and goes ahead;
    # ``./mapnav doctor`` reports each client. Empty: no seat's wire is pinned.
    seat_client_wire: Mapping[str, Mapping[str, Any]] = dataclasses.field(default_factory=dict)
    # Whether its runs offer the door action, ``open_door`` (fw-27 (1), ``mapnav_agent.tools.OPEN_DOOR``): every run
    # (``opens_doors``: a harness that calls it itself, oracle_route), or the runs choosing these option values
    # (``door_options``: {option name: (value, ...)}; mip_nav's ``open_door=yes``). The runner refuses, when the run is
    # planned, an episode whose route crosses a door (its row's ``doors_on_route``) by a run that does not offer it
    # (``mapnav_runner.designs.Design.opens_doors_in``). Neither: no run offers it.
    opens_doors: bool = False
    door_options: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The option values whose runs tell the model that its walk limit follows the cap table's rule, that is, grows with the
    # true length of the shortest route from the start (round 3 T22: mip_nav's ``trip_rules=told``; never the cap's value
    # or the rule's numbers): {option name: (value, ...)}. The runner refuses, when the run is planned, such a run whose
    # walk cap has no rule (a walk cap ``--caps`` gives as a number: ``mapnav_runner.episode.make_spec``, WALK-RULE-NEEDED),
    # which the method side cannot tell from the table's (its caps' walk cap is null, its run.json withholds both). Its
    # out-of-area rule needs no check: every run's simulator is given the area frame (``mapnav_runner.lease.server_args``).
    # Empty: no run tells the walk rule.
    walk_rule_options: Mapping[str, tuple[str, ...]] = dataclasses.field(default_factory=dict)
    # The option whose value names the run's map reader (W7, ``mapnav_toolkit.map_parse.READERS``: "model", Claude's
    # reading of the picture, the default; "drawn", the exact text of the drawing, written from its record): its values
    # reader names, "model" first (``reader_option_problems``). A run that reads a parse reads it by that reader's step
    # (``reading_step_in``, the map-reading stage's), and the runner derives the same step and places the same
    # reader's parse on the evaluation side (``mapnav_runner.designs.Design.reading_step_in``). None: every run that
    # reads a parse reads the model's.
    reader_option: str | None = None

    def __post_init__(self):
        where = f"{self.package}'s contract"
        if self.reads_option is not None and self.reads_option not in [o.name for o in self.options]:
            raise ValueError(f"{where}: reads_option {self.reads_option!r} is none of its options")
        problems = option_reads_problems(self.option_reads, [o.as_dict() for o in self.options])
        if problems:
            raise ValueError(f"{where}: its option_reads: " + "; ".join(problems))
        problems = option_sees_problems(self.option_sees, [o.as_dict() for o in self.options], [r.name for r in self.roles])
        if problems:
            raise ValueError(f"{where}: its option_sees: " + "; ".join(problems))
        if not isinstance(self.map_free, bool):
            raise ValueError(f"{where}: map_free is True or False, not {self.map_free!r}")
        if not isinstance(self.reads_map_parse, bool):
            raise ValueError(f"{where}: reads_map_parse is True or False, not {self.reads_map_parse!r}")
        if not isinstance(self.localization_free, bool):
            raise ValueError(f"{where}: localization_free is True or False, not {self.localization_free!r}")
        problems = (localization_free_problems([r.as_dict() for r in self.roles], self.tools, self.map_free)
                    if self.localization_free else [])
        if problems:
            raise ValueError(f"{where}: it declares localization_free, but " + "; ".join(problems))
        problems = (map_free_problems([r.as_dict() for r in self.roles], self.inputs, self.tools) if self.map_free
                    else [])
        if problems:
            raise ValueError(f"{where}: it declares map_free, but " + "; ".join(problems))
        if self.map_free_option is not None:
            problems = map_free_option_problems(self.map_free_option, self.map_free,
                                                [o.as_dict() for o in self.options],
                                                [r.as_dict() for r in self.roles],
                                                every_run_inputs(self.inputs, self.settings), self.tools)
            if problems:
                raise ValueError(f"{where}: its map_free_option {self.map_free_option!r}: " + "; ".join(problems))
        if self.blank_map_option is not None:
            problems = blank_map_option_problems(self.blank_map_option, [o.as_dict() for o in self.options],
                                                 map_free=self.map_free, map_free_option=self.map_free_option,
                                                 localization_free=self.localization_free)
            if problems:
                raise ValueError(f"{where}: its blank_map_option {self.blank_map_option!r}: " + "; ".join(problems))
        oracle = [s for s in self.settings if isinstance(s, str) and ORACLE_SETTING.fullmatch(s)]
        if not self.settings or set(self.settings) - set(SETTINGS) - set(oracle):
            raise ValueError(f"{where}: its settings are some of {list(SETTINGS)}, or labelled oracle rows "
                             "'oracle-<what>'")
        by_row = isinstance(self.oracle_channels, Mapping)      # several rows beside U and K: each row's own channels
        if len(oracle) > 1 and len(oracle) != len(self.settings) and not by_row:
            raise ValueError(f"{where}: a harness that runs {[s for s in self.settings if s not in oracle]} beside "
                             f"labelled oracle rows names each row's channels ({{row: channels}}), not one list for "
                             f"{oracle}")
        if bool(oracle) != bool(self.oracle_channels) or bool(oracle) != ("oracle" in self.inputs):
            raise ValueError(f"{where}: a design names its oracle channels and takes the oracle input exactly when it "
                             "runs in a labelled oracle setting")
        if by_row:
            if set(self.oracle_channels) != set(oracle):
                raise ValueError(f"{where}: its oracle channels name each of its labelled oracle rows {oracle} and "
                                 f"no other setting, not {sorted(self.oracle_channels)}")
            for row, channels in self.oracle_channels.items():
                if isinstance(channels, str) or not channels:
                    raise ValueError(f"{where}: its row {row!r} names its oracle channels, a tuple of names")
                if len(set(channels)) != len(channels):
                    raise ValueError(f"{where}: the oracle channels of its row {row!r} repeat: {list(channels)}")
        elif len(set(self.oracle_channels)) != len(self.oracle_channels):
            raise ValueError(f"{where}: its oracle channels repeat: {list(self.oracle_channels)}")
        if set(self.inputs) - set(INPUTS):
            raise ValueError(f"{where}: its inputs are some of {list(INPUTS)}")
        if ("start_pose_map" in self.inputs) != ("K" in self.settings):    # in K runs only, when it also runs U
            raise ValueError(f"{where}: a design takes the start pose on the map exactly when it runs in setting K")
        for what, names in (("role names", [r.name for r in self.roles]), ("role stems", [r.stem for r in self.roles]),
                            ("option names", [o.name for o in self.options]),
                            ("option flags", [o.flag for o in self.options])):
            if len(set(names)) != len(names):
                raise ValueError(f"{where}: its {what} repeat: {names}")
        if self.pending_kinds and not self.roles:
            raise ValueError(f"{where}: the event kinds that mean a model call is pending, only when it has a model "
                             "role (a design with none calls no model; a mapnav.events/1 stream needs none: its "
                             "pending call is a model_call start)")
        if bool(self.skills) != (self.skills_root is not None):
            raise ValueError(f"{where}: a skill plan and the library it is loaded from go together")
        if self.prompts is not None and not re.fullmatch(r"[a-z0-9_.-]+", self.prompts):
            raise ValueError(f"{where}: its prompt set is a folder name inside its package, not {self.prompts!r}")
        cli_roles = {r.name for r in self.roles if r.cli}
        if set(self.tools) - cli_roles:
            raise ValueError(f"{where}: only its frontier roles {sorted(cli_roles)} are offered tools, not "
                             f"{sorted(set(self.tools) - cli_roles)}")
        problems = option_providers_problems(self.option_providers, [o.as_dict() for o in self.options])
        if problems:
            raise ValueError(f"{where}: its option_providers: " + "; ".join(problems))
        problems = option_values_problems(self.outside_tools, [o.as_dict() for o in self.options])
        if problems:
            raise ValueError(f"{where}: its outside_tools: " + "; ".join(problems))
        problems = option_values_problems(self.card_free, [o.as_dict() for o in self.options])
        if self.card_free and "robot_card" not in self.inputs:
            problems.append("only a harness taking the robot_card input names the runs told no card")
        if problems:
            raise ValueError(f"{where}: its card_free: " + "; ".join(problems))
        problems = option_values_problems(self.localizing, [o.as_dict() for o in self.options])
        if self.localizing and not self.localization_free:
            problems.append("only a harness that declares localization_free names the runs that localize (any other "
                            "harness's runs all do)")
        if problems:
            raise ValueError(f"{where}: its localizing: " + "; ".join(problems))
        problems = option_tools_problems(self.option_tools, [o.as_dict() for o in self.options], cli_roles,
                                         localizing=self.localizing, localization_free=self.localization_free)
        if problems:
            raise ValueError(f"{where}: its option_tools: " + "; ".join(problems))
        if not isinstance(self.opens_doors, bool):
            raise ValueError(f"{where}: opens_doors is True or False, not {self.opens_doors!r}")
        problems = option_values_problems(self.door_options, [o.as_dict() for o in self.options])
        if self.door_options and self.opens_doors:
            problems.append("a harness whose every run offers open_door names no option for it")
        if problems:
            raise ValueError(f"{where}: its door_options: " + "; ".join(problems))
        problems = option_values_problems(self.walk_rule_options, [o.as_dict() for o in self.options])
        if problems:
            raise ValueError(f"{where}: its walk_rule_options: " + "; ".join(problems))
        problems = option_values_problems(self.parse_free, [o.as_dict() for o in self.options])
        if self.parse_free and not self.reads_map_parse:
            problems.append("only a harness that reads a parse of the map names the runs that read none")
        if problems:
            raise ValueError(f"{where}: its parse_free: " + "; ".join(problems))
        if self.reader_option is not None:
            problems = reader_option_problems(self.reader_option, [o.as_dict() for o in self.options],
                                              reads_map_parse=self.reads_map_parse)
            if problems:
                raise ValueError(f"{where}: its reader_option: " + "; ".join(problems))
        problems = free_options_problems(self.free_options, [o.as_dict() for o in self.options], self.option_providers)
        if problems:
            raise ValueError(f"{where}: its free_options: " + "; ".join(problems))
        problems = option_values_problems(self.ablations, [o.as_dict() for o in self.options])
        if problems:
            raise ValueError(f"{where}: its ablations: " + "; ".join(problems))
        if (isinstance(self.model_facing, str) or not isinstance(self.model_facing, tuple)
                or not all(isinstance(p, str) and p and "/" not in p for p in self.model_facing)):
            raise ValueError(f"{where}: model_facing is a tuple of file-name patterns, not {self.model_facing!r}")
        from .seats.identity import seats_problems
        problems = seats_problems(self.seats)
        if self.seat_clients is not None and not callable(self.seat_clients):
            problems.append(f"seat_clients is a callable giving {{seat: path}}, not {self.seat_clients!r}")
        problems += client_minimums_problems(self.seat_client_minimums)
        problems += client_wire_problems(self.seat_client_wire)
        if problems:
            raise ValueError(f"{where}: its seats: " + "; ".join(problems))

    def prompt_dir(self) -> "Path | None":
        """The folder of its prompt set inside its package (None: it ships none); ValueError when the package or the
        folder is not there."""
        if self.prompts is None:
            return None
        import importlib.util
        from pathlib import Path
        try:
            spec = importlib.util.find_spec(self.package)
        except (ImportError, ValueError):
            spec = None
        folders = list(spec.submodule_search_locations or ()) if spec is not None else []
        if not folders:
            raise ValueError(f"{self.package}'s contract: its package is not importable, so its prompt set "
                             f"{self.prompts!r} cannot be found")
        folder = Path(folders[0]) / self.prompts
        if not folder.is_dir():
            raise ValueError(f"{self.package}'s contract names the prompt set {self.prompts!r}, but {folder} is not a "
                             "folder")
        return folder

    def prompt_set(self) -> dict | None:
        """{name: ``<package>/<folder>``, sha256: the folder's tree hash (``events.tree_sha256``, the hash trip_start
        records)}, or None."""
        folder = self.prompt_dir()
        if folder is None:
            return None
        from .events import tree_sha256
        return {"name": f"{self.package}/{self.prompts}", "sha256": tree_sha256(folder)}

    def skill_bundle_sha256(self) -> str | None:
        """The bundle hash of the skills it declares (``skills.bundle_sha256`` of the files ``skills.load_bundle``
        hashes), or None for a harness that declares none. It refuses a skill its plan shows at a moment the skill's
        header does not list. The vocabulary lint is not run here: ``load_bundle`` needs the harness's own parse of
        the map (``vocabulary=``) and runs it at trip start; the hash does not depend on it."""
        if not self.skills:
            return None
        from .skills import SkillError, bundle_sha256, load_skill
        files = {}
        for moment, ids in self.skills.items():
            for skill_id in ((ids,) if isinstance(ids, str) else ids):
                skill = load_skill(self.skills_root, skill_id)
                if moment not in skill.moments:
                    raise SkillError(f"skill {skill_id!r} is not to be shown at {moment!r} (its moments: "
                                     f"{', '.join(skill.moments)})")
                files[skill.file] = skill.sha256
        return bundle_sha256(files)

    def role(self, name: str) -> Role:
        """Its role of that name (KeyError for none): a harness gives its gateways ``role(name).sees``."""
        for role in self.roles:
            if role.name == name:
                return role
        raise KeyError(f"{self.package} has no role {name!r}")

    def _chooses(self, chosen: tuple[str, str] | None, options: Mapping[str, Any]) -> bool:
        """Whether a run with these options ({option name: value}; an option not given takes its default) chooses this
        (option, value) of the contract's (None: it declares none)."""
        if chosen is None:
            return False
        name, value = chosen
        default = next(o.values[0] for o in self.options if o.name == name)
        return options.get(name, default) == value

    def map_free_in(self, options: Mapping[str, Any]) -> bool:
        """Whether a run with these options ({option name: value}; an option not given takes its default) reads no
        map: every run of a map-free harness, or a run that chooses the value of ``map_free_option``."""
        return self.map_free or self._chooses(self.map_free_option, options)

    def reads_map_parse_in(self, options: Mapping[str, Any]) -> bool:
        """Whether a run with these options reads a parse of the map (owner decision O70): a harness that reads one
        (``reads_map_parse``), unless the run chooses its ``map_free_option`` (it has no map) or its
        ``blank_map_option`` (a white picture has no parse) or one of its ``parse_free`` values (it shows the map and
        reads no parse: P24's picture-only ablation), so such a run reads none and is not refused for a map the parse
        cache lacks. A map-free harness with no such option is as it was: ``map_free`` alone does not answer
        this. ``preflight`` asks it."""
        return self.reads_map_parse and not (self._chooses(self.map_free_option, options)
                                             or self._chooses(self.blank_map_option, options)
                                             or bool(chosen_option_values(self.parse_free,
                                                                          [o.as_dict() for o in self.options],
                                                                          options)))

    def reader_in(self, options: Mapping[str, Any]) -> str | None:
        """The map reader a run with these options reads its parse by (W7: a name of ``map_parse.READERS``, the value of
        its ``reader_option``, else "model"), None for a run that reads no parse (``reads_map_parse_in``)."""
        from mapnav_toolkit.map_parse import DEFAULT_READER
        if not self.reads_map_parse_in(options):
            return None
        if self.reader_option is None:
            return DEFAULT_READER
        default = next(o.values[0] for o in self.options if o.name == self.reader_option)
        return options.get(self.reader_option, default)

    def reading_step_in(self, options: Mapping[str, Any]):
        """The parse step a run with these options reads its map's parse by (``reader_in``: the map-reading stage's,
        ``command.map_reading``), None for a run that reads none."""
        from mapnav_toolkit.map_parse import reader_step
        reader = self.reader_in(options)
        return None if reader is None else reader_step(reader)

    def sees_in(self, role: str, options: Mapping[str, Any], setting: str | None = None) -> tuple[str, ...]:
        """The declaration a run with these options in this setting gives the role's gateway: its ``sees``, without what
        only a labelled oracle row shows unless the run is one (``setting_sees``; no setting named: a run in U or K), and
        narrowed to what a run without the map may show (``map_free_sees``) when the run reads no map by
        ``map_free_option``."""
        sees = widened_sees(setting_sees(self.role(role).sees, setting,
                                         self.oracle_channels_of(setting) if isinstance(self.oracle_channels, Mapping)
                                         else None),
                            self.option_tools, self.option_sees, [o.as_dict() for o in self.options], options, role)
        return map_free_sees(sees) if self.map_free_option is not None and self.map_free_in(options) else sees

    def tools_in(self, role: str, options: Mapping[str, Any]) -> tuple[str, ...]:
        """The tools a run with these options offers the role: its ``tools``, then those its options add
        (``option_tools``), each once."""
        base = tuple(self.tools.get(role, ()))
        added = tools_added_in(self.option_tools, [o.as_dict() for o in self.options], options, role)
        return (*base, *(name for name in added if name not in base))

    @property
    def oracle_rows(self) -> tuple[str, ...]:
        """Its labelled oracle rows (``ORACLE_SETTING``), in its settings' order."""
        return tuple(s for s in self.settings if ORACLE_SETTING.fullmatch(s))

    def oracle_channels_of(self, setting: str | None) -> tuple[str, ...]:
        """The relay channels a run in ``setting`` opens: its labelled oracle row's (the mapping's entry, or the one list
        a harness of one row names, which its every row reads); none in setting U or K (None)."""
        if setting is None or not ORACLE_SETTING.fullmatch(setting):
            return ()
        if isinstance(self.oracle_channels, Mapping):
            return tuple(self.oracle_channels.get(setting) or ())
        return tuple(self.oracle_channels)

    def providers_in(self, options: Mapping[str, Any]) -> list:
        """The decision-model providers a run with these options calls through them (``option_providers``; an option
        not given takes its default), each once: the keys it needs beyond its roles' (``providers_used``)."""
        return providers_of_options(self.option_providers, [o.as_dict() for o in self.options], options)

    def reads_in(self, options: Mapping[str, Any]) -> tuple[str, ...]:
        """The camera data types a run with these options reads (``reads_in``)."""
        return reads_in(self.reads, self.reads_option, self.options, options, self.option_reads)

    def describe(self) -> dict:
        """The contract as the runner reads it (``describe``); ``caps``: the benchmark caps its navigate takes
        (``--caps``, every harness's); ``prompts``: its prompt set with its tree hash; ``skill_bundle_sha256``: its
        skills' bundle hash (null: none); ``harness_version``: the version its trip_start row will name
        (``events.harness_version``; null for a package that declares none), which enters the row identity."""
        from .events import harness_version
        try:
            version = harness_version(self.package)
        except (ImportError, ValueError):
            version = None
        out = {"design": self.package, "harness_version": version, "summary": self.summary,
               "settings": list(self.settings),
               "inputs": list(self.inputs), "roles": [r.as_dict() for r in self.roles],
               "options": [o.as_dict() for o in self.options], "pending_kinds": list(self.pending_kinds),
               "caps": list(CAP_FIELDS), "tools": {role: list(names) for role, names in self.tools.items()},
               "prompts": self.prompt_set(), "skill_bundle_sha256": self.skill_bundle_sha256()}
        if self.oracle_channels:            # a labelled oracle row only: the other harnesses' contracts read as before
            out["oracle_channels"] = ({row: list(channels) for row, channels in self.oracle_channels.items()}
                                      if isinstance(self.oracle_channels, Mapping) else list(self.oracle_channels))
        if self.map_free:                   # a map-free harness only: the other harnesses' contracts read as before
            out["map_free"] = True
        if not self.reads_map_parse:        # likewise: only a harness that reads no parse of the map
            out["reads_map_parse"] = False
        if self.localization_free:          # likewise: only a harness that names no place on the map
            out["localization_free"] = True
        if self.map_free_option is not None:     # likewise: only a harness that runs with or without the map
            out["map_free_option"] = list(self.map_free_option)
        if self.blank_map_option is not None:    # likewise: only a harness whose runs can show a white map
            out["blank_map_option"] = list(self.blank_map_option)
        if self.reads:                           # likewise: only a harness that declares the camera data it reads
            out["reads"] = list(self.reads)
        if self.reads_option is not None:
            out["reads_option"] = self.reads_option
        if self.option_reads:                    # likewise: only a harness whose option values read more (round 3 T5)
            out["option_reads"] = {name: {value: list(kinds) for value, kinds in by_value.items()}
                                   for name, by_value in self.option_reads.items()}
        if self.option_sees:                     # likewise: only a harness whose option values show a role more (round 3 T5)
            out["option_sees"] = {name: {value: {role: list(channels) for role, channels in by_role.items()}
                                         for value, by_role in by_value.items()}
                                  for name, by_value in self.option_sees.items()}
        if self.option_providers:                # likewise: only a harness whose options call a decision model
            out["option_providers"] = {name: {value: list(providers) for value, providers in by_value.items()}
                                       for name, by_value in self.option_providers.items()}
        if self.outside_tools:                   # likewise: only a harness whose options attach an outside tool
            out["outside_tools"] = {name: list(values) for name, values in self.outside_tools.items()}
        if self.card_free:                       # likewise: only a harness whose options can drop the robot card
            out["card_free"] = {name: list(values) for name, values in self.card_free.items()}
        if self.localizing:                      # likewise: only a harness whose options can make a run localize
            out["localizing"] = {name: list(values) for name, values in self.localizing.items()}
        if self.option_tools:                    # likewise: only a harness whose options add a tool (P31)
            out["option_tools"] = {name: {value: {role: list(tools) for role, tools in by_role.items()}
                                          for value, by_role in by_value.items()}
                                   for name, by_value in self.option_tools.items()}
        if self.opens_doors:                     # likewise: only a harness whose every run offers open_door (fw-27)
            out["opens_doors"] = True
        if self.door_options:                    # likewise: only a harness whose options can offer open_door
            out["door_options"] = {name: list(values) for name, values in self.door_options.items()}
        if self.walk_rule_options:               # likewise: only a harness whose options can tell the walk cap's rule
            out["walk_rule_options"] = {name: list(values) for name, values in self.walk_rule_options.items()}
        if self.parse_free:                      # likewise: only a harness whose options can drop its parse
            out["parse_free"] = {name: list(values) for name, values in self.parse_free.items()}
        if self.reader_option is not None:       # likewise: only a harness whose runs choose their map reader (W7)
            out["reader_option"] = self.reader_option
        if self.free_options:                    # likewise: only a harness with option values whose runs call no model
            out["free_options"] = {name: list(values) for name, values in self.free_options.items()}
        if self.model_facing:                    # likewise: only a harness with model-facing files of its own
            out["model_facing"] = list(self.model_facing)
        if self.seats:                           # likewise: only a harness whose roles run on seats of their own
            out["seats"] = dict(self.seats)
        if self.ablations:                       # likewise: only a harness with option values that make an ablation
            out["ablations"] = {name: list(values) for name, values in self.ablations.items()}
        if self.seat_client_minimums:            # likewise: only a harness that declares a client minimum
            out["seat_client_minimums"] = {seat: dict(models) for seat, models in self.seat_client_minimums.items()}
        if self.seat_client_wire:                # likewise: only a harness whose seat's wire is pinned
            out["seat_client_wire"] = {seat: {"version": wire["version"], "models": list(wire["models"])}
                                       for seat, wire in self.seat_client_wire.items()}
        clients = self.seat_clients() if self.seat_clients is not None else {}
        if clients:                              # likewise: only a harness that names a seat's client on this machine
            from .seats.identity import seats_problems
            problems = seats_problems({seat: seat for seat in clients}) + [
                f"{seat}: its client is a path, not {path!r}" for seat, path in clients.items()
                if not isinstance(path, str) or not path]
            if problems:
                raise ValueError(f"{self.package}'s contract: its seat_clients: " + "; ".join(problems))
            out["seat_clients"] = dict(clients)
        return out


CLIENT_VERSION = re.compile(r"\d+(\.\d+)*")     # a client minimum: a dotted version number, compared part by part


def client_minimums_problems(declared) -> list:
    """What is wrong with a contract's ``seat_client_minimums`` ([] when nothing): {seat: {model id: version}}, each
    seat a registered CLI seat, each model id a non-empty string, each version a dotted number (``CLIENT_VERSION``)."""
    from .seats.registry import SEATS
    if not isinstance(declared, Mapping):
        return [f"seat_client_minimums is an object {{seat: {{model: version}}}}, not {declared!r}"]
    problems = []
    for seat_name, models in declared.items():
        if not isinstance(seat_name, str) or seat_name not in SEATS or not SEATS[seat_name].cli:
            problems.append(f"seat_client_minimums: {seat_name!r} is not a registered seat that runs a client")
            continue
        if not isinstance(models, Mapping) or not models:
            problems.append(f"seat_client_minimums: {seat_name}: an object {{model: version}}, not {models!r}")
            continue
        problems += [f"seat_client_minimums: {seat_name}: {model!r}: {version!r} is not a model id and a dotted version"
                     for model, version in models.items() if not isinstance(model, str) or not model
                     or not isinstance(version, str) or not CLIENT_VERSION.fullmatch(version)]
    return problems


def client_wire_problems(declared) -> list:
    """What is wrong with a contract's ``seat_client_wire`` ([] when nothing): {seat: {"version", "models"}}, each seat a
    registered CLI seat, each version a dotted number (``CLIENT_VERSION``), the models a non-empty list of model ids."""
    from .seats.registry import SEATS
    if not isinstance(declared, Mapping):
        return [f"seat_client_wire is an object {{seat: {{version, models}}}}, not {declared!r}"]
    problems = []
    for seat_name, wire in declared.items():
        if not isinstance(seat_name, str) or seat_name not in SEATS or not SEATS[seat_name].cli:
            problems.append(f"seat_client_wire: {seat_name!r} is not a registered seat that runs a client")
        elif not isinstance(wire, Mapping) or set(wire) != {"version", "models"}:
            problems.append(f"seat_client_wire: {seat_name}: an object {{version, models}}, not {wire!r}")
        elif not isinstance(wire["version"], str) or not CLIENT_VERSION.fullmatch(wire["version"]):
            problems.append(f"seat_client_wire: {seat_name}: {wire['version']!r} is not a dotted version")
        elif (isinstance(wire["models"], str) or not isinstance(wire["models"], (list, tuple)) or not wire["models"]
              or not all(isinstance(m, str) and m for m in wire["models"])):
            problems.append(f"seat_client_wire: {seat_name}: models is a non-empty list of model ids, not {wire['models']!r}")
    return problems


def version_parts(version: str) -> tuple:
    """A dotted version as a tuple of numbers, compared part by part (2.1.191 < 2.1.280 < 2.10.0); a missing part is
    0 (2.1 == 2.1.0). ValueError for anything but a dotted number."""
    if not isinstance(version, str) or not CLIENT_VERSION.fullmatch(version):
        raise ValueError(f"not a dotted version number: {version!r}")
    parts = [int(p) for p in version.split(".")]
    while len(parts) > 1 and parts[-1] == 0:
        parts.pop()
    return tuple(parts)


def map_free_problems(roles: Sequence[Mapping[str, Any]], inputs: Sequence[str],
                      tools: Mapping[str, Sequence[str]] | None = None) -> list:
    """Why a contract that declares ``map_free`` does not read as map-free ([] when it does): a role shown a channel
    made from the map or placed on it (``MAP_CHANNELS``, each named with its role), shown the result of a tool made
    from the map (``tool_result:<tool>`` for a tool on ``MAP_TOOLS``, or ``tool_result:*``), offered such a tool
    (``tools``: {role: tool names}, the contract's), or an input about the map (``MAP_INPUTS``). ``roles``: the roles as
    ``describe`` prints them (``Role.as_dict``). The harness's contract (``Contract``) and the runner
    (``mapnav_runner.designs.Design.map_free``) both ask it."""
    from .channels import WILDCARD, split
    problems = []
    for r in roles:
        for name in r.get("sees") or ():
            base, parameter = split(str(name))
            if base in MAP_CHANNELS:
                problems.append(f"its role {r.get('name')!r} is shown {name!r}, made from the map or placed on it")
            elif base == "tool_result" and (parameter in MAP_TOOLS or parameter == WILDCARD):
                problems.append(f"its role {r.get('name')!r} is shown {name!r}, the result of a tool made from the "
                                f"map ({', '.join(MAP_TOOLS)})")
    problems += [f"its role {role!r} is offered the tool {name!r}, made from the map"
                 for role, names in (tools or {}).items() for name in names if name in MAP_TOOLS]
    problems += [f"it takes the input {name!r}, about the map" for name in inputs if name in MAP_INPUTS]
    return problems


def localization_free_problems(roles: Sequence[Mapping[str, Any]], tools: Mapping[str, Sequence[str]] | None = None,
                                map_free: Any = False) -> list:
    """Why a contract that declares ``localization_free`` does not read as one ([] when it does): a role shown what
    names the map's places (``PLACE_CHANNELS``, each named with its role) or the result of a tool made from the parse
    (``tool_result:<tool>`` for a tool on ``MAP_TOOLS``, or ``tool_result:*``), offered such a tool (``tools``: {role:
    tool names}), or the harness declares ``map_free`` too (a map-free harness has no start check already). ``roles``
    as ``describe`` prints them. The harness's contract (``Contract``) and the runner
    (``mapnav_runner.designs.Design.localization_free``) both ask it."""
    from .channels import WILDCARD, split
    problems = ["it declares map_free too: a map-free harness reads no map, so it has no place to name"] if (
        map_free is True) else []
    for r in roles:
        for name in r.get("sees") or ():
            base, parameter = split(str(name))
            if base in PLACE_CHANNELS:
                problems.append(f"its role {r.get('name')!r} is shown {name!r}, which names the map's places")
            elif base == "tool_result" and (parameter in MAP_TOOLS or parameter == WILDCARD):
                problems.append(f"its role {r.get('name')!r} is shown {name!r}, the result of a tool made from the "
                                f"map's parse ({', '.join(MAP_TOOLS)})")
    problems += [f"its role {role!r} is offered the tool {name!r}, made from the map's parse"
                 for role, names in (tools or {}).items() for name in names if name in MAP_TOOLS]
    return problems


def setting_sees(sees: Sequence[str], setting: str | None,
                 row_channels: Sequence[str] | None = None) -> tuple[str, ...]:
    """A role's declaration in a run of ``setting``: as it is in a labelled oracle row (``ORACLE_SETTING``), and without
    the channels only such a row shows (``ORACLE_ROW_CHANNELS``) in any other run (None: a run in U or K). In a harness
    of several rows (``row_channels``: the run's row's relay channels), a row's declaration holds only the row channels
    its own relay channels carry (``ORACLE_ROW_SHOWS``), so one row's gateway refuses what only another row shows."""
    if setting is not None and ORACLE_SETTING.fullmatch(setting):
        if row_channels is None:
            return tuple(sees)
        shown = {ORACLE_ROW_SHOWS[c] for c in row_channels if c in ORACLE_ROW_SHOWS}
        return tuple(name for name in sees if name not in ORACLE_ROW_CHANNELS or name in shown)
    return tuple(name for name in sees if name not in ORACLE_ROW_CHANNELS)


def every_run_inputs(inputs: Sequence[str], settings: Sequence[str]) -> tuple[str, ...]:
    """The inputs a harness's runs that are no labelled oracle row may take: all it takes, less the ``oracle`` input when
    it also runs U or K, whose runs are given no socket (``mapnav_runner.designs.Design.command``). What a run that reads
    no map may take (``map_free_option_problems``): such a run in an oracle row is refused, before any record or call, by
    the harness's ``preflight`` and by the runner (``episode.make_spec``), so a map-free run still takes no input about
    the map (``MAP_INPUTS``)."""
    return tuple(name for name in inputs if name != "oracle" or not set(settings) & set(SETTINGS))


def map_free_sees(sees: Sequence[str]) -> tuple[str, ...]:
    """A role's declaration narrowed to what a run that reads no map may show it: without the channels made from the
    map or placed on it (``MAP_CHANNELS``) and the results of the tools made from the map (``tool_result:<tool>`` of
    ``MAP_TOOLS``). A wildcard ``tool_result:*`` stays, so ``map_free_problems`` still refuses it."""
    from .channels import split
    return tuple(name for name in sees if split(name)[0] not in MAP_CHANNELS
                 and not (split(name)[0] == "tool_result" and split(name)[1] in MAP_TOOLS))


def map_free_option_problems(option: Any, map_free: bool, options: Sequence[Mapping[str, Any]],
                             roles: Sequence[Mapping[str, Any]], inputs: Sequence[str],
                             tools: Mapping[str, Sequence[str]] | None = None) -> list:
    """Why a contract's ``map_free_option`` cannot stand ([] when it can): it is not an option's name and one of its
    values, other than its default (a run that reads the map must be the default), the harness declares ``map_free``
    already (every run reads no map), or a run that chooses it would read the map (``map_free_problems`` of the roles
    with their declarations narrowed by ``map_free_sees``). ``options`` and ``roles`` as ``describe`` prints them. The
    harness's contract (``Contract``) and the runner (``mapnav_runner.designs.Design.map_free_option``) both ask it."""
    if not (isinstance(option, (tuple, list)) and len(option) == 2 and all(isinstance(x, str) for x in option)):
        return ["it is (an option's name, one of its values)"]
    name, value = option
    found = next((o for o in options if o.get("name") == name), None)
    if found is None:
        return [f"{name!r} is not one of its options ({', '.join(str(o.get('name')) for o in options) or 'none'})"]
    values = list(found.get("values") or ())
    if value not in values[1:]:
        return [f"{value!r} is not one of the option's values but its default ({values[1:]})"]
    if map_free:
        return ["the harness declares map_free: every run reads no map, so no option chooses it"]
    narrowed = [{**dict(r), "sees": list(map_free_sees(r.get("sees") or ()))} for r in roles]
    return [f"a run that chooses it would read the map: {problem}"
            for problem in map_free_problems(narrowed, inputs, tools)]


def blank_map_option_problems(option: Any, options: Sequence[Mapping[str, Any]], *, map_free: Any = False,
                              map_free_option: Any = None, localization_free: Any = False) -> list:
    """Why a contract's ``blank_map_option`` cannot stand ([] when it can): it is not an option's name and one of its
    values other than its default (a run shows the drawn map unless it chooses otherwise), it is the harness's
    ``map_free_option`` (a run without the map is not a run with a white one), the harness declares ``map_free`` (it
    reads no map, so it has none to blank), or it names places on the map (no ``localization_free``: in setting U a
    white picture leaves no place to name, so its start check could never pass). A harness that reads a parse of the
    map may have one: its blank run reads none (``Contract.reads_map_parse_in``). ``options`` as ``describe`` prints
    them. The harness's contract (``Contract``) and the runner (``mapnav_runner.designs.Design.blank_map_option``) both
    ask it."""
    if not (isinstance(option, (tuple, list)) and len(option) == 2 and all(isinstance(x, str) for x in option)):
        return ["it is (an option's name, one of its values)"]
    name, value = option
    found = next((o for o in options if o.get("name") == name), None)
    if found is None:
        return [f"{name!r} is not one of its options ({', '.join(str(o.get('name')) for o in options) or 'none'})"]
    values = list(found.get("values") or ())
    if value not in values[1:]:
        return [f"{value!r} is not one of the option's values but its default ({values[1:]})"]
    problems = []
    if map_free_option is not None and list(map_free_option) == [name, value]:
        problems.append("it is the harness's map_free_option: a run without the map is not a run with a white one")
    if map_free is True:
        problems.append("the harness declares map_free: it reads no map, so it has none to blank")
    if localization_free is not True:
        problems.append("the harness names places on the map (no localization_free): in setting U a white picture "
                        "leaves no place to name")
    return problems


def budgets_from(budgets_class: type, values: Mapping[str, Any]) -> Any:
    """The harness's budgets with ``values`` over its defaults; Refused for an unknown field or a value that is not a
    non-negative number of the field's type (an int field takes an int; a float field an int or a float; never a
    bool). Values are kept as given, so the records show what was asked."""
    types = typing.get_type_hints(budgets_class)
    names = [f.name for f in dataclasses.fields(budgets_class)]
    unknown = sorted(set(values) - set(names))
    if unknown:
        raise Refused(f"unknown budget fields: {unknown}")
    for name, value in values.items():
        kind = types[name]
        if kind not in (int, float):
            raise TypeError(f"{budgets_class.__name__}.{name} is a {kind}; budgets hold ints and floats")
        number = isinstance(value, (int, float) if kind is float else int) and not isinstance(value, bool)
        if not (number and math.isfinite(value) and value >= 0):
            raise Refused(f"budget {name} must be a non-negative {kind.__name__}, not {json.dumps(value)}")
    return budgets_class(**values)


# The benchmark caps a run hands every harness (navigate's ``--caps``): the evaluation side's cap table's four
# (``mapnav_eval.run_config.CAP_NAMES``, the protocol's home; the runner's tests keep the names equal,
# framework/runner/tests/test_designs.py, as this package never imports the evaluation side). The walk cap may be null:
# the evaluation side's alone (``Caps``).
CAP_FIELDS = ("max_wall_s", "max_walk_m", "max_model_calls", "max_cost_usd")
# The run ledger's limits the caps set (``ledger_limits``): its field for each cap.
LEDGER_FIELD_OF_CAP = {"max_wall_s": "max_wall_s", "max_walk_m": "max_distance_m", "max_model_calls": "max_model_calls",
                       "max_cost_usd": "max_cost_usd"}


@dataclass(frozen=True)
class Caps:
    """The benchmark caps of a run (``CAP_FIELDS``), all four given, each a positive number (``max_model_calls`` a
    positive integer), except that the walk cap may be null: then it is the evaluation side's alone (the runner gives
    it so: the simulator ends a trip at the episode's walk cap, whose value tells the episode's frozen length, so the
    method is never told it, owner decision O31); Refused otherwise. A harness runs its trip under them: its run
    ledger's limits (``ledger_limits``: the wall time, the walked distance (none for a null walk cap), every model
    call charged on the ledger (frontier and decision-model calls, ``loop.charge_model_call``), and the cost of the
    priced calls) and its own wall check. A run without caps (a hand run) keeps the ledger's defaults."""
    max_wall_s: float
    max_walk_m: float | None
    max_model_calls: int
    max_cost_usd: float

    def __post_init__(self):
        for name in CAP_FIELDS:
            value = getattr(self, name)
            if name == "max_walk_m" and value is None:        # the evaluation side's alone
                continue
            kind = int if name == "max_model_calls" else (int, float)
            if isinstance(value, bool) or not isinstance(value, kind) or not math.isfinite(value) or value <= 0:
                what = "a positive integer" if name == "max_model_calls" else "a positive number"
                raise Refused(f"cap {name} must be {what}, not {json.dumps(value)}")

    @classmethod
    def from_mapping(cls, values: Mapping[str, Any]) -> "Caps":
        """The caps a JSON object names: exactly the four fields; Refused for an unknown or a missing one."""
        unknown, missing = sorted(set(values) - set(CAP_FIELDS)), [n for n in CAP_FIELDS if n not in values]
        problems = ([f"unknown {unknown}"] if unknown else []) + ([f"missing {missing}"] if missing else [])
        if problems:
            raise Refused(f"--caps names exactly the caps {list(CAP_FIELDS)} ({'; '.join(problems)})")
        return cls(**{name: values[name] for name in CAP_FIELDS})

    def as_dict(self) -> dict:
        return dataclasses.asdict(self)


def ledger_limits(caps: "Caps | None", **own: Any) -> Any:
    """The run ledger's limits (``mapnav_toolkit.runtime.BudgetLimits``) of a trip: under ``caps``, the caps' wall time,
    distance (max_walk_m; none when the walk cap is null), model calls and cost (``LEDGER_FIELD_OF_CAP``) with the
    harness's ``own`` other limits (a harness that sets one of the caps' fields under caps is a bug: ValueError);
    without caps (a hand run), the ledger's defaults with ``own`` over them."""
    from mapnav_toolkit.runtime import BudgetLimits
    if caps is None:
        return BudgetLimits(**own)
    clash = sorted(set(own) & set(LEDGER_FIELD_OF_CAP.values()))
    if clash:
        raise ValueError(f"the caps set the ledger's {clash}; a harness gives them only without caps")
    return BudgetLimits(**own, **{field: getattr(caps, cap) for cap, field in LEDGER_FIELD_OF_CAP.items()})


def providers_used(roles: Sequence[Role], models: Mapping[str, Mapping[str, str]]) -> list:
    """The providers (``decisions.PROVIDERS``) the resolved ``models`` call, each once, in role order: an API role's
    backend, a frontier role's backend's when it reads a provider's key (``SessionGateway.provider``). The providers
    whose keys a run needs."""
    used = (BACKENDS[models[role.name]["backend"]].provider if role.cli else models[role.name]["backend"]
            for role in roles)
    return list(dict.fromkeys(provider for provider in used if provider is not None))


def option_providers_problems(declared: Any, options: Sequence[Mapping[str, Any]]) -> list:
    """What is wrong with a contract's ``option_providers`` (its options as ``Option.as_dict`` gives them): each name one
    of its options, each value one of that option's values, its providers some of ``decisions.PROVIDERS``, each once.
    The runner checks a harness's contract with it too (``mapnav_runner.designs.Design.providers_in``)."""
    if not isinstance(declared, Mapping):
        return [f"an object of options, not {declared!r}"]
    values = {o["name"]: list(o.get("values") or ()) for o in options}
    out = []
    for name, by_value in declared.items():
        if name not in values:
            out.append(f"{name!r} is not one of its options {sorted(values)}")
            continue
        if not isinstance(by_value, Mapping) or not by_value:
            out.append(f"{name}: an object of its values, not {by_value!r}")
            continue
        for value, providers in by_value.items():
            if value not in values[name]:
                out.append(f"{name}: {value!r} is not one of its values")
            if (isinstance(providers, str) or not isinstance(providers, (list, tuple)) or not providers
                    or len(set(providers)) != len(providers) or set(providers) - set(PROVIDERS)):
                out.append(f"{name}={value}: its providers are some of {sorted(PROVIDERS)}, each once, not "
                           f"{providers!r}")
    return out


def reader_option_problems(name: Any, options: Sequence[Mapping[str, Any]], *, reads_map_parse: bool = True) -> list:
    """What is wrong with a contract's ``reader_option`` (W7; its options as ``Option.as_dict`` gives them): one of its
    options, a value option whose values are map readers (``mapnav_toolkit.map_parse.READERS``), the default
    (``DEFAULT_READER``, "model") first, of a harness that reads a parse. The runner checks it too
    (``mapnav_runner.designs.Design.reader_option``)."""
    from mapnav_toolkit.map_parse import DEFAULT_READER, READERS
    if not reads_map_parse:
        return ["only a harness that reads a parse of the map chooses its map reader"]
    option = next((o for o in options if o.get("name") == name), None)
    if option is None:
        return [f"{name!r} is none of its options"]
    values = list(option.get("values") or ())
    if option.get("reaches") != VALUE or not values or values[0] != DEFAULT_READER or set(values) - set(READERS):
        return [f"{name}: a value option whose values are map readers {list(READERS)}, {DEFAULT_READER!r} first, not "
                f"{values!r}"]
    return []


def option_values_problems(declared: Any, options: Sequence[Mapping[str, Any]]) -> list:
    """What is wrong with a contract's table of option values, {option name: (value, ...)} (``outside_tools``,
    ``localizing``, ``card_free``, ``free_options``; its options as ``Option.as_dict`` gives them): each name one of its
    options, each value one of that option's values, each once. The runner checks them too (``mapnav_runner.designs.Design``)."""
    if not isinstance(declared, Mapping):
        return [f"an object of options, not {declared!r}"]
    values = {o["name"]: list(o.get("values") or ()) for o in options}
    out = []
    for name, given in declared.items():
        if name not in values:
            out.append(f"{name!r} is not one of its options {sorted(values)}")
        elif (isinstance(given, str) or not isinstance(given, (list, tuple)) or not given
              or len(set(given)) != len(given) or set(given) - set(values[name])):
            out.append(f"{name}: some of its values {values[name]}, each once, not {given!r}")
    return out


def option_reads_problems(declared: Any, options: Sequence[Mapping[str, Any]]) -> list:
    """What is wrong with a contract's ``option_reads``, {option name: {value: (data type, ...)}}: each name one of its options,
    each value one of that option's values, each data type a non-empty name without a dot (a camera's data type), once."""
    if not isinstance(declared, Mapping):
        return [f"an object of options, not {declared!r}"]
    values = {o["name"]: list(o.get("values") or ()) for o in options}
    out = []
    for name, by_value in declared.items():
        if name not in values:
            out.append(f"{name!r} is not one of its options {sorted(values)}")
            continue
        if not isinstance(by_value, Mapping) or not by_value:
            out.append(f"{name}: an object of some of its values {values[name]}, not {by_value!r}")
            continue
        for value, kinds in by_value.items():
            if value not in values[name]:
                out.append(f"{name}: {value!r} is not one of its values {values[name]}")
            elif (isinstance(kinds, str) or not isinstance(kinds, (list, tuple)) or not kinds or len(set(kinds)) != len(kinds)
                  or not all(isinstance(k, str) and k and "." not in k for k in kinds)):
                out.append(f"{name}={value}: camera data types, each once, not {kinds!r}")
    return out


def option_sees_problems(declared: Any, options: Sequence[Mapping[str, Any]], roles: Sequence[str]) -> list:
    """What is wrong with a contract's ``option_sees``, {option name: {value: {role: (channel, ...)}}}: each name one of its
    options, each value one of that option's values, each role one of its roles, each channel one of the vocabulary's
    (``channels.check``, no wildcard), once."""
    from .channels import check as check_channel
    if not isinstance(declared, Mapping):
        return [f"an object of options, not {declared!r}"]
    values = {o["name"]: list(o.get("values") or ()) for o in options}
    out = []
    for name, by_value in declared.items():
        if name not in values:
            out.append(f"{name!r} is not one of its options {sorted(values)}")
            continue
        if not isinstance(by_value, Mapping) or not by_value:
            out.append(f"{name}: an object of some of its values {values[name]}, not {by_value!r}")
            continue
        for value, by_role in by_value.items():
            if value not in values[name]:
                out.append(f"{name}: {value!r} is not one of its values {values[name]}")
                continue
            if not isinstance(by_role, Mapping) or not by_role:
                out.append(f"{name}={value}: an object of roles, not {by_role!r}")
                continue
            for role, channels in by_role.items():
                if role not in roles:
                    out.append(f"{name}={value}: {role!r} is not one of its roles {list(roles)}")
                    continue
                if isinstance(channels, str) or not isinstance(channels, (list, tuple)) or not channels \
                        or len(set(channels)) != len(channels):
                    out.append(f"{name}={value}: {role}: channels, each once, not {channels!r}")
                    continue
                for channel in channels:
                    try:
                        check_channel(channel)
                    except ValueError as exc:
                        out.append(f"{name}={value}: {role}: {exc}")
    return out


def free_options_problems(declared: Any, options: Sequence[Mapping[str, Any]],
                          providers: Mapping[str, Mapping[str, Sequence[str]]]) -> list:
    """What is wrong with a contract's ``free_options``: what ``option_values_problems`` finds, and a value whose runs
    its ``option_providers`` says call a decision model (a run of it is not free)."""
    problems = option_values_problems(declared, options)
    if problems:
        return problems
    return [f"{name}={value}: its option_providers calls {list(providers[name][value])} in a run of it, so it is not free"
            for name, values in declared.items() for value in values if value in (providers.get(name) or {})]


def option_tools_problems(declared: Any, options: Sequence[Mapping[str, Any]], roles: Any, *,
                          localizing: Mapping[str, Sequence[str]] | None = None, localization_free: Any = False) -> list:
    """What is wrong with a contract's ``option_tools``, {option name: {value: {role: (tool names, ...)}}}: each name
    one of its options and each value one of that option's values, each role one of its frontier roles (``roles``),
    each tool a name, once; and a tool made from the map (``MAP_TOOLS``) added by a localization-free harness for a
    value it does not declare ``localizing`` (such a run names places on the map). The runner checks it too
    (``mapnav_runner.designs.Design.localization_free``)."""
    if not isinstance(declared, Mapping):
        return [f"an object of options, not {declared!r}"]
    values = {o["name"]: list(o.get("values") or ()) for o in options}
    out = []
    for name, by_value in declared.items():
        if name not in values:
            out.append(f"{name!r} is not one of its options {sorted(values)}")
            continue
        if not isinstance(by_value, Mapping) or not by_value:
            out.append(f"{name}: an object of some of its values {values[name]}, not {by_value!r}")
            continue
        for value, by_role in by_value.items():
            if value not in values[name]:
                out.append(f"{name}: {value!r} is not one of its values {values[name]}")
                continue
            if not isinstance(by_role, Mapping) or not by_role:
                out.append(f"{name}={value}: an object of roles, not {by_role!r}")
                continue
            for role, tools in by_role.items():
                if role not in roles:
                    out.append(f"{name}={value}: {role!r} is not one of its frontier roles {sorted(roles)}")
                elif (isinstance(tools, str) or not isinstance(tools, (list, tuple)) or not tools
                      or not all(isinstance(t, str) and t for t in tools) or len(set(tools)) != len(tools)):
                    out.append(f"{name}={value}: {role}: tool names, each once, not {tools!r}")
                elif localization_free is True and set(tools) & set(MAP_TOOLS) \
                        and value not in ((localizing or {}).get(name) or ()):
                    out.append(f"{name}={value} offers {role!r} {sorted(set(tools) & set(MAP_TOOLS))}, made from the "
                               f"map, and is not one of its localizing values: such a run names places on the map")
    return out


def widened_sees(sees: Sequence[str], option_tools: Mapping[str, Any], option_sees: Mapping[str, Any],
                 options: Sequence[Mapping[str, Any]], chosen: Mapping[str, Any] | None, role: str) -> tuple:
    """A role's declaration widened by what a run with these options ({option: value}; one left out: its default) adds for it: the
    results of the tools its ``option_tools`` add (``tool_result:<tool>``) and the channels its ``option_sees`` add (round 3 T5), each
    once, after ``sees``. One rule for ``Contract.sees_in`` and the runner's ``Design.roles_in``."""
    out = list(sees)
    for name in tools_added_in(option_tools, options, chosen, role):
        if f"tool_result:{name}" not in out:
            out.append(f"tool_result:{name}")
    defaults = {o["name"]: (list(o.get("values") or ()) or [None])[0] for o in options}
    chosen = dict(chosen or {})
    for name, by_value in option_sees.items():
        for channel in (by_value.get(chosen.get(name, defaults.get(name))) or {}).get(role, ()):
            if channel not in out:
                out.append(channel)
    return tuple(out)


def tools_added_in(declared: Mapping[str, Mapping[str, Mapping[str, Sequence[str]]]],
                   options: Sequence[Mapping[str, Any]], chosen: Mapping[str, Any] | None, role: str) -> tuple:
    """The tools a run with these options ({option: value}; one left out: its default) adds for ``role`` (a contract's
    ``option_tools``), in the order declared, each once."""
    defaults = {o["name"]: (list(o.get("values") or ()) or [None])[0] for o in options}
    chosen = dict(chosen or {})
    out: list = []
    for name, by_value in declared.items():
        for tool in (by_value.get(chosen.get(name, defaults.get(name))) or {}).get(role, ()):
            if tool not in out:
                out.append(tool)
    return tuple(out)


def chosen_option_values(declared: Mapping[str, Sequence[str]], options: Sequence[Mapping[str, Any]],
                         chosen: Mapping[str, Any] | None) -> list:
    """The options of a run ({option: value}; one left out: its default) whose value a contract's table of option
    values names (``outside_tools``: they attach an outside MCP server; ``free_options``: they call no model), as
    ``name=value`` in the order declared."""
    defaults = {o["name"]: (list(o.get("values") or ()) or [None])[0] for o in options}
    chosen = dict(chosen or {})
    return [f"{name}={chosen.get(name, defaults.get(name))}" for name, values in declared.items()
            if chosen.get(name, defaults.get(name)) in values]


def providers_of_options(declared: Mapping[str, Mapping[str, Sequence[str]]], options: Sequence[Mapping[str, Any]],
                         chosen: Mapping[str, Any] | None) -> list:
    """The providers a run with these options ({option: value}; one left out: its default, its first value) calls
    through them (a contract's ``option_providers``), each once, in the order declared."""
    defaults = {o["name"]: (list(o.get("values") or ()) or [None])[0] for o in options}
    chosen = dict(chosen or {})
    out = []
    for name, by_value in declared.items():
        for provider in by_value.get(chosen.get(name, defaults.get(name)), ()):
            if provider not in out:
                out.append(provider)
    return out


def cli_backends_used(roles: Sequence[Role], models: Mapping[str, Mapping[str, str]]) -> list:
    """The frontier roles' backends that run on a command-line client, sorted: the CLIs a run needs (a backend over an
    API needs its key instead, ``providers_used``)."""
    return sorted({models[role.name]["backend"] for role in roles
                   if role.cli and BACKENDS[models[role.name]["backend"]].provider is None})


# The blocked check inside a step (mapnav_toolkit.blocked_check), Jev 1.13 by default: the role a harness that asks a
# model for it declares (in the tree of 10 Nov 2026, MapGPT 0.2.0 alone; mip_nav and the reference harnesses walk on the
# rule, ``RuleBlockedCheck``, and declare no such role; MapGPT's move to the rule, DECISIONS fw-28, was then parked).
# Its request's typed state (mapnav_toolkit.controller.PointController._state), key by key, by channel: what it is
# shown is the channels of the keys its state holds (``blocked_check_channels``; an unknown key is refused, so a key
# the controller adds cannot reach the model unnamed: tests/test_channels.py builds the real state).
BLOCKED_CHECK_STATE_CHANNELS = {
    "target_bearing_deg": "controller_state", "step_m": "controller_state", "corridor_distance_m": "controller_state",
    "go_around_turn_deg": "controller_state", "go_arounds_used": "controller_state",
    "go_arounds_left": "controller_state", "corridors": "depth_numbers", "detections": "detections"}
BLOCKED_CHECK = Role("blocked_check", "blocked-check", "the blocked check inside a step", model="jev-1.13.0",
                     sees=("controller_state", "depth_numbers", "detections"))


def blocked_check_channels(body: Mapping[str, Any]) -> list:
    """The channels a blocked check's request body shows (its instructions and choices are fixed words): those of its
    state's keys (``BLOCKED_CHECK_STATE_CHANNELS``), a list counting only when it is not empty, sorted. ValueError for
    a key of no channel."""
    state = body.get("state") or {}
    unknown = sorted(set(state) - set(BLOCKED_CHECK_STATE_CHANNELS))
    if unknown:
        raise ValueError(f"the blocked check's state holds {unknown}, which no channel names "
                         f"(config.BLOCKED_CHECK_STATE_CHANNELS)")
    return sorted({BLOCKED_CHECK_STATE_CHANNELS[key] for key, value in state.items()
                   if not (isinstance(value, (list, tuple, dict)) and not value)})


def blocked_note_option(default: str) -> Option:
    """The ``blocked_note`` option every harness offers (owner decision N9, 2026-10-21): how its frontier models read
    the point controller's blocked note, ``measured`` (as the controller wrote it, with its depth-measured ranges) or
    ``range_free`` (``mapnav_toolkit.blocked_notes.range_free_note``: no range, no digit). ``default``, its first
    value, is the harness's own choice. The blocked check's request keeps its typed numbers under either."""
    if default not in BLOCKED_NOTES:
        raise ValueError(f"blocked_note: the default is one of {list(BLOCKED_NOTES)}, not {default!r}")
    return Option("blocked_note", "--blocked-note",
                  "how the frontier models read the point controller's blocked note: measured (as the controller "
                  "wrote it, with its depth-measured ranges) or range_free (no range, no digit)",
                  values=(default, *(value for value in BLOCKED_NOTES if value != default)))
