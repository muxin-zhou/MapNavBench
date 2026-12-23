"""The axes an experiment file sweeps (``experiment``): the map ladder, the execution ladder, the world ladder, the
told robot, the routes ablation, the option arms and the weather.

Each axis is a registry of named rungs. A rung says how it reaches ``./mapnav run`` (its run flags) and, when this
checkout cannot run it yet, why (``unavailable``): the plan refuses such a rung in those words instead of running
something else under its name. The execution rungs are the simulator's (``mapnav_eval.sim.execution``, which owns what
a rung does and its plug-in group ``map2world.execution_rungs``): this module only reads them as an axis. The world
rungs are the area as mapped plus USD layers and an event timeline, applied by the simulator server, while the map file
never changes (fw-15); outside code adds one with ``register`` (one name, one rung: a second is refused), or an
installed distribution declares one (a ``Rung``) in ``map2world.world_rungs`` (``mapnav_eval.extensions``), which
``axes()`` installs on first use. The routes ablation (fw-22) is off in every main row; its rungs set a harness's
options (``ROUTES``: the routes cell and the localize option it needs), so only a harness offering those values runs
them. Its runs are rows of their own: the plan names them "/routes:<rung>", and the harness's contract declares the
routes cells an ablation, so their records carry the row label "ablation cell=<cell>" and stats and compare never pool
them into a main row. Like the blank-map row, an ablation row is set beside a main row only when compare is asked to
pair the two (``--a``/``--b``): that is the ablation's question.

The options axis (``axes.options``, round 3 T11) is not a registry of rungs: its arms are option values that give a
harness's runs a row label of their own (``episode.option_row_labels``: a value its contract declares an ablation,
its ``blank_map_option`` or its ``map_free_option``). An arm is ``none`` (the main row, the default; not ``off``,
which a hand-written YAML file reads as a boolean) or one or more ``name=value`` joined by ``+`` (``arm_parts``: its
parts sorted by option name, so the file's order never names another row). Its runs are rows of their own
("/options:<arm>"), each run carries the arm's ``--option`` flags, and its record the row label parts of its values
("blank map", "map withheld", "ablation <name>=<value>"). The options of ``ROUTES`` are the routes axis's, never an
arm's (``ROUTES_OPTIONS``).

The weather axis (``axes.weather``, round 3 T19): ``default`` is today's light (no condition composed, no flag, the row
and identity of every earlier run); every other rung is a named condition of the BIM-USD corpus's conditions catalogue
(``mapnav_eval.sim.weather``), found through the machine profile's ``conditions`` folder (``conditions_catalogue``).
The built-in rungs are the corpus's released conditions (BIM-USD v0.2.2, ``WEATHER_CONDITIONS``); outside code adds
one with ``register("weather", rung)``. Without a catalogue on this machine, or with one that lacks the condition, a
rung is unavailable here (``weather_rung``), in words that say so. A run under one takes ``--weather NAME,...`` (its
values, drawn by ``experiment``), and its record the row label part "weather <name>@<catalogue sha8>" (with " lamp
on" or " exposure comparable" when the run chose them: ``mapnav_eval.sim.weather.row_part_of``). A comparison run
takes a rung only from a catalogue the repository pins (``data/bim/conditions.json``, ``pinned_catalogues``); a
diagnostic run and the probe take any catalogue of the schema.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

from mapnav_eval.extensions import Group
from mapnav_eval.sim import execution

from .areas import LEVELS

EXECUTED = "executed"
OFF = "off"
# The routes ablation's rungs (fw-22): the options each sets. "on" offers the model planned routes (mip_nav's
# map2world_routes cell, which starts its routes at the last localize); "on_free" is the same cell on MIP's scripted
# endpoint (no model, no cost).
ROUTES = {"on": {"cell": "map2world_routes", "localize": "yes"},
          "on_free": {"cell": "map2world_free_routes", "localize": "yes"}}
ROUTES_OPTIONS = tuple(sorted({name for options in ROUTES.values() for name in options}))   # the routes axis's own
# The options axis's main arm (``arm_parts``): "none", never "off", which YAML 1.1 reads as a boolean.
NONE = "none"
# The weather axis's rung of today's light: nothing composed, no flag, no row name part, no row label part.
WEATHER_DEFAULT = "default"
# The BIM-USD corpus's released conditions (v0.2.2, ladder_release/v02p2, 17 Nov 2026), by name.
WEATHER_CONDITIONS = {"clear_noon": "a clear sky and a high sun", "low_sun": "a clear sky and a sun 6 to 18 degrees up",
                      "misty": "a misty sky and a weak sun", "overcast": "an overcast sky, no sun",
                      "night": "no sky and no sun: the stage's own lamps and the robot lamp"}
UNRELEASED = ("the BIM-USD corpus's light and weather conditions are not installed here (the machine profile names no "
              "conditions folder: its key conditions, the install ROOT holding CONDITIONS.json and r3/)")
# The conditions catalogues the repository pins (one per release): a comparison run's catalogue must be one of them.
CONDITIONS_PIN = "data/bim/conditions.json"         # mapnav_eval.sim.weather.CONDITIONS_PIN


def arm_parts(text: str) -> Tuple[Tuple[str, str], ...]:
    """The parts of an option arm (``axes.options``): () for ``NONE``, else each ``name=value`` of the ``+``-joined
    text, sorted by option name, so an arm is one row whatever the order a file writes its parts in. ValueError for a
    part without ``=`` (the schema's pattern refuses it first)."""
    if text == NONE:
        return ()
    parts = [tuple(part.split("=", 1)) for part in text.split("+")]
    if any(len(part) != 2 or not part[0] or not part[1] for part in parts):
        raise ValueError(f"arm {text!r}: each part is name=value, joined by +")
    return tuple(sorted(parts))


def arm_name(parts) -> str:
    """The arm's name in a row and in a run's axes: its parts as ``arm_parts`` orders them, joined by ``+``;
    ``NONE`` for no part."""
    return "+".join(f"{name}={value}" for name, value in parts) or NONE


def option_flags(options) -> Tuple[str, ...]:
    """``--option name=value`` for each of ``options``, in order."""
    return tuple(flag for name, value in options.items() for flag in ("--option", f"{name}={value}"))


@dataclass(frozen=True)
class Rung:
    """One rung of an axis: its name (what a file writes), what it isolates, the flags it adds to each run, and why
    this checkout cannot run it (None: it can)."""
    name: str
    label: str
    run_flags: Tuple[str, ...] = ()
    unavailable: Optional[str] = None


@dataclass(frozen=True)
class Axis:
    """A ladder: its rungs in order, and the rung a file that names none of them gets."""
    name: str
    label: str
    default: str
    rungs: Dict[str, Rung] = field(default_factory=dict)

    def problem(self, value: str) -> Optional[str]:
        """Why ``value`` cannot be run on this axis, or None."""
        rung = self.rungs.get(value)
        if rung is None:
            return f"{self.name} {value!r} is not a rung of the {self.label} (its rungs: {', '.join(self.rungs)})"
        if rung.unavailable:
            return f"{self.name} {value} ({rung.label}) cannot run in this checkout: {rung.unavailable}"
        return None


# The axes this module owns; the execution axis is read from the simulator's registry on every ``axes()``.
AXES: Dict[str, Axis] = {
    "map_level": Axis("map_level", "map ladder", "L2", {
        level: Rung(level, f"map level {level}") for level in LEVELS}),
    "world": Axis("world", "world ladder", "W0", {
        "W0": Rung("W0", "the area as mapped"),
    }),
    # The robot the method is told it has (``--told-robot``): by default the executed one; any robot of
    # ``mapnav_runner.robots`` (``told_robot_rung``).
    "told_robot": Axis("told_robot", "told robot", EXECUTED, {
        EXECUTED: Rung(EXECUTED, "the robot that executes the run"),
    }),
    # The weather (round 3 T19): default (today's light) in every row that does not name the axis.
    "weather": Axis("weather", "weather", WEATHER_DEFAULT, {
        WEATHER_DEFAULT: Rung(WEATHER_DEFAULT, "today's light: no condition composed"),
        **{name: Rung(name, f"weather {name}: {label}", ("--weather", name))
           for name, label in WEATHER_CONDITIONS.items()}}),
    # The routes ablation (fw-22): never in a main row; a rung sets the options of ``ROUTES``.
    "routes": Axis("routes", "routes ablation", OFF, {
        OFF: Rung(OFF, "the map and its parse are the model's only plan source (every main row)"),
        "on": Rung("on", "planned routes offered to the model (ablation only)", option_flags(ROUTES["on"])),
        "on_free": Rung("on_free", "planned routes on MIP's scripted endpoint (ablation only, no model)",
                        option_flags(ROUTES["on_free"])),
    }),
}


def _execution_axis() -> Axis:
    """The execution ladder as an axis: each of ``sim.execution``'s rungs (its plug-ins included) by id, run by its
    body, or by ``--execution-rung`` for a rung under a follower other than the harness executor (the server gets
    ``--follower``, ``episode.axis_server_args``)."""
    from mapnav_eval.sim.followers import DEFAULT_FOLLOWER
    return Axis("execution", "execution ladder", "E1", {
        r.id: Rung(r.id, f"{r.name}: {r.isolates}",
                   ("--body", r.body) if r.follower == DEFAULT_FOLLOWER else ("--execution-rung", r.id))
        for r in execution.registry().values()})


def is_world_file(value: str) -> bool:
    """Whether a world-axis value names a world file (a path ending .json) rather than a rung of ``AXES``."""
    return value.endswith(".json")


def world_file_rung(path) -> Rung:
    """The rung of a world file (``mapnav_eval.sim.world.load``; ``SimRefusal`` for a file that is not one): its
    name is the rung and the first 8 hex digits of its sha256, so two files of one rung id are two rows."""
    from mapnav_eval.sim import world
    rung = world.load(path)
    if rung.is_base:
        return AXES["world"].rungs["W0"]
    return Rung(f"{rung.rung}-{rung.sha256[:8]}", rung.summary, ("--world", str(path)))


def told_robot_rung(value: str) -> Optional[Rung]:
    """The told-robot rung of a robot name (None: not a robot of ``mapnav_runner.robots``)."""
    from . import robots
    if value == EXECUTED or value not in robots.robots():
        return AXES["told_robot"].rungs.get(value)
    return Rung(value, f"told it is {value}", ("--told-robot", value))


def conditions_catalogue(machine):
    """The conditions catalogue of this machine (``sim.weather.read_catalogue`` of its profile's ``conditions``
    folder); ``WeatherUnavailable`` (a ValueError) in ``UNRELEASED``'s words when the profile names none, and the
    catalogue's own refusal (``sim.weather.WeatherRefused``) for one that is not readable or not as pinned."""
    from mapnav_eval.sim import weather
    folder = getattr(machine, "conditions", None)
    if folder is None:
        raise WeatherUnavailable(UNRELEASED)
    return weather.read_catalogue(folder)


def pinned_catalogues() -> Dict[str, str]:
    """{catalogue sha256: the release's name} of the conditions catalogues this checkout pins
    (``mapnav_eval.sim.weather.pinned_catalogues`` of this repository: the reader the simulator server uses too)."""
    from mapnav_eval.sim import weather
    from .paths import REPO
    return weather.pinned_catalogues(REPO)


def unpinned_catalogue(catalogue) -> Optional[str]:
    """Why a comparison run may not take a weather rung from ``catalogue`` (its whole sha256 not pinned in
    ``CONDITIONS_PIN``), or None."""
    from mapnav_eval.sim import weather
    return weather.unpinned_words(catalogue.sha256, catalogue.folder, pinned_catalogues())


class WeatherUnavailable(ValueError):
    """A weather rung that cannot run on this machine (``weather_rung``)."""


def weather_rung(name: str, machine) -> Rung:
    """The weather axis's rung ``name`` for this machine: ``default``, or a registered rung whose condition this
    machine's catalogue holds; a registered rung without it is ``unavailable`` here (``UNRELEASED``, or the catalogue
    lacks it), in those words. ValueError for a name that is no rung, or a catalogue refused."""
    axis = AXES["weather"]
    rung = axis.rungs.get(name)
    if rung is None:
        raise ValueError(f"weather {name!r} is not a rung of the weather axis (its rungs: {', '.join(axis.rungs)})")
    if name == WEATHER_DEFAULT:
        return rung
    try:
        catalogue = conditions_catalogue(machine)
    except WeatherUnavailable as exc:
        return Rung(rung.name, rung.label, rung.run_flags, str(exc))
    if name not in catalogue.conditions:
        return Rung(rung.name, rung.label, rung.run_flags,
                    f"the conditions catalogue at {catalogue.folder} ({catalogue.sha256[:8]}) has no condition {name}")
    return rung


def register(axis: str, rung: Rung) -> None:
    """Add a rung to an axis this module owns (a plug-in's); a name the axis has already is refused. An execution rung
    is the simulator's to add (``mapnav_eval.sim.execution.register``)."""
    if axis == "execution":
        raise ValueError("the execution ladder is the simulator's: add the rung with "
                         "mapnav_eval.sim.execution.register or the map2world.execution_rungs entry-point group")
    if axis not in AXES:
        raise ValueError(f"no axis {axis!r} (the axes: execution, {', '.join(AXES)})")
    if rung.name in AXES[axis].rungs:
        raise ValueError(f"the {AXES[axis].label} has a rung {rung.name} already")
    AXES[axis].rungs[rung.name] = rung


# The world ladder's plug-in group (the map ladder's levels are the areas' own; the execution ladder's is sim's).
_PLUGINS = Group("world_rungs", lambda rung: register("world", rung),
                 lookup=lambda name: AXES["world"].rungs.get(name))


def axes() -> Dict[str, Axis]:
    """Every axis with its rungs: the built-in ones and those of the installed plug-ins (a plug-in refused:
    ``mapnav_eval.extensions.PluginError``, a ValueError)."""
    _PLUGINS.ensure()
    return {"map_level": AXES["map_level"], "execution": _execution_axis(), "world": AXES["world"],
            "told_robot": AXES["told_robot"], "routes": AXES["routes"], "weather": AXES["weather"]}
