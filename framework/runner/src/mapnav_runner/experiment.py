"""One experiment file drives plan, run, resume and report (fw-3).

    ./mapnav plan   FILE.yaml [--json] [--machine M] [RUN OPTIONS]
    ./mapnav run    FILE.yaml [--allow-model-calls] [--max-total-usd X] [--retry-failed] [--stop-on-failed]
                              [--wait-gpu S] [--count-unknown-usd X] [--machine M] [RUN OPTIONS]
    ./mapnav resume FILE.yaml ...          (the same as run, refused when the file has no manifest yet)
    ./mapnav report FILE.yaml [--json]

The file (``mapnav.experiment/1``, configs/schemas/experiment/v1/experiment.schema.json) names the harnesses (each
with its options, models per role, budgets and config/variant files; mip_nav's ``cell`` is its MIP cell), the
settings, the episodes (ids, or areas x splits x slots crossed with the map-level axis), the execution and world axes
(``experiment_axes``), the repeats, the rig, the cap table and the purpose. Each run is one ``./mapnav run`` with the
flags the file gives; run options on the command line only override them, appended after them (refused for a
comparison file, whose approval is its bytes). A ROW is one condition: one harness, setting, map level, execution rung,
world rung and weather; the sweep's identity checks run per row (``sweep.run_plan``, the one executor).

The weather axis (``axes.weather``, round 3 T19, ``_weather_arms``): ``default`` (today's light, the default) adds
nothing to a run, its row or its record; every other rung is a condition of this machine's conditions catalogue
(``experiment_axes.weather_rung``; unavailable without one). Its rows are named ``<row>/wx:<name>`` (before any
routes or options part), its runs carry ``--weather NAME,sky=..,elevation=..,azimuth=..,strength=..`` with the values
drawn for that run (``mapnav_eval.sim.weather.draw``) from the file's ``weather_seed``, the episode and the repeat and
from nothing else, so every harness and arm of one episode and repeat sees the same sky; a file may fix a value
(``weather: {low_sun: {azimuth_deg: 135}}``) and make the run's choices, which are never drawn (``lamp: on`` where the
condition's lamp is optional, ``exposure: comparable``). Its records carry the row label part "weather
<name>@<catalogue sha8>" (``episode.weather_row_part``, with " lamp on" or " exposure comparable" for those choices),
so a row is one condition of one catalogue. A comparison file takes its conditions only from a catalogue the
repository pins (``data/bim/conditions.json``) and pins that catalogue itself (``weather_catalogue_sha256``).

Two axes make rows beside a main row, each a row of its own whose records carry their row label: the routes axis
(``axes.routes``, fw-22) and the option arms (``axes.options``, round 3 T11). An arm of the latter is ``none`` (the
main row, the default) or ``name=value`` parts joined by ``+``, each a value that gives every harness of the file's
runs a row label of their own (``episode.option_row_labels``: a declared ablation, the blank map, the map withheld;
``_option_arms``: never an option of the routes axis, a harness section or the run options); its rows are named
``<row>/options:<arm>`` (parts sorted by name), its runs carry the arm's ``--option`` flags, and
within one episode and repeat the arms run one after the other, episode i of repeat k starting with arm (i + k) mod n,
so each arm goes first as often as the others. A file without the axis plans as before. Two rows of one harness whose
tags would name one run folder are refused (``_check_tags``). The text only shows what the file and the run options
say; a harness's config or variant file sets options too, so ``check_rows`` judges every arm and routes rung on its
resolved run (``_resolved_problems``), and ``plan`` prints each row's row label as its run resolves it (the name
``./mapnav compare --a/--b`` takes as METHOD/LABEL).

``plan`` checks every episode the file names against its area's list, resolves the first run of every row as
``./mapnav run`` would (``sweep.planned_run``: the harness's own option check, which for mip_nav refuses a missing MIP
interpreter and, for a cell that attaches tools, composes the cell once in that interpreter with mip_nav's timeout),
prints the runs, each row's resolved options and its estimate from earlier runs of its config and cap table, and every
refused episode and row (not only the first); it writes nothing. A refusal of the file itself (its schema, an unknown
harness, an axis, two sources for one value, a pinned file changed) stops the plan at the first, since no run can be
listed from such a file. ``run`` refuses while ``plan`` would, then runs, keeping a manifest (``<stem>.manifest.json``)
and a results table (``<stem>.results.jsonl``, one row per finished attempt, ``RESULT_SCHEMA``) beside the file, each
of this file alone; ``./mapnav compare --results FILE`` reads the table. A file changed after its manifest was made is
refused: a different value is a different experiment, a copy under a new name.

No comparison sweep yet (owner decision R3): a file of purpose comparison runs only when its sha256 is a line of
experiments/APPROVED (shipped empty), and every file it reads (config, variant, a rig file) is pinned by sha256 inside
it, so the approved hash covers what the runs read.
"""
from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Sequence

from mapnav_eval.jsonl import jsonl_lines

from . import bim_rungs, experiment_axes, sweep
from .exits import EXIT_OK, say_refused
from .paths import REPO
from .run_records import read_json

SCHEMA = "mapnav.experiment/1"
RESULT_SCHEMA = "mapnav.experiment_result/1"
SCHEMA_FILE = REPO / "configs" / "schemas" / "experiment" / "v1" / "experiment.schema.json"
APPROVED = REPO / "experiments" / "APPROVED"
RESULTS = ".results.jsonl"                    # <stem>.results.jsonl: one table per file, as its manifest
# The fields every result row holds, the ones report and compare read (a row without one is refused, named).
RESULT_FIELDS = ("experiment_sha256", "key", "row", "status", "run_dir")
SUFFIXES = (".yaml", ".yml")
COMMANDS = ("plan", "run", "resume", "report")
# The run flags the file owns: the sweep's, the body (the execution axis or ``body``) and the setting (a row's).
OWNED_FLAGS = (*sweep.OWNED_FLAGS, "--body", "--setting", "--execution-rung", "--world", "--told-robot", "--weather")


class ExperimentRefused(ValueError):
    """A refusal of an experiment file: a short code, the problem and the fix."""

    def __init__(self, code: str, problem: str, fix: str):
        self.code, self.problem, self.fix = code, problem, fix
        super().__init__(f"[{code}] {problem}; fix: {fix}")


@dataclass(frozen=True)
class Experiment:
    path: Path
    sha256: str
    name: str
    doc: Mapping

    @property
    def results(self) -> Path:
        return self.path.with_name(self.path.stem + RESULTS)

    @property
    def manifest(self) -> Path:
        return self.path.with_name(self.path.stem + ".manifest.json")


def is_experiment_file(token: str) -> bool:
    return token.endswith(SUFFIXES)


def load(path) -> Experiment:
    """The experiment file at ``path``, checked against its schema; ExperimentRefused for a file it refuses."""
    import jsonschema
    import yaml
    path = Path(path).resolve()
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ExperimentRefused("experiment.unreadable", f"{path}: {exc.strerror}", "name an existing file") from None
    try:
        doc = yaml.safe_load(data)
    except yaml.YAMLError as exc:
        raise ExperimentRefused("experiment.yaml", f"{path.name} is not YAML ({' '.join(str(exc).split())})",
                                "correct the file") from None
    _no_yaml_booleans(path, doc)
    errors = sorted(jsonschema.Draft202012Validator(json.loads(SCHEMA_FILE.read_text())).iter_errors(doc),
                    key=lambda e: list(e.absolute_path))
    if errors:
        e = errors[0]
        where = "/".join(str(p) for p in e.absolute_path) or "(the file)"
        raise ExperimentRefused("experiment.schema", f"{path.name}: {where}: {e.message}"
                                + (f" (and {len(errors) - 1} more)" if len(errors) > 1 else ""),
                                f"write it as {SCHEMA} ({SCHEMA_FILE.relative_to(REPO)})")
    return Experiment(path, hashlib.sha256(data).hexdigest(), doc.get("name") or path.stem, doc)


def _no_yaml_booleans(path: Path, doc) -> None:
    """ExperimentRefused for an axis value that YAML read as a boolean (YAML 1.1: a bare off, on, no, yes, false or
    true), before the schema's type message, which would not say why: the fix is to quote the word. The options
    axis's main arm is ``none`` for this reason (``experiment_axes.NONE``)."""
    axes = doc.get("axes") if isinstance(doc, dict) else None
    for axis, values in (axes.items() if isinstance(axes, dict) else ()):
        for n, value in enumerate(values if isinstance(values, list) else ()):
            if isinstance(value, bool):                 # the word itself is lost: say each it may have been
                words = "off, no or false" if value is False else "on, yes or true"
                fix = (f"write {experiment_axes.NONE} for the main arm" if axis == "options" and value is False
                       else 'quote the word you wrote, as "off" or "on" for the routes rungs')
                raise ExperimentRefused("experiment.yaml_boolean", f"{path.name}: axes/{axis}/{n} is the YAML "
                                        f"boolean {str(value).lower()}, not a name: the word you wrote ({words}) is "
                                        "read bare as one", fix)


def approved(sha256: str, approved_file: Path = APPROVED) -> bool:
    """Whether the owner approved the file of this sha256: its hash is the first word of a line of APPROVED."""
    try:
        lines = approved_file.read_text().splitlines()
    except FileNotFoundError:
        return False
    return any(line.split("#", 1)[0].split()[:1] == [sha256] for line in lines)


# ----- the runs ------------------------------------------------------------------------------------------------------
def _file_flag(exp: Experiment, where: str, flag: str, value, comparison: bool, check_pins: bool = True) -> List[str]:
    """``flag`` and a file the runs read (``where``: its place in the file, for a refusal): its path from the file's
    folder, its sha256 checked when pinned (unless ``check_pins`` is False: ``report``, which runs nothing); a
    comparison file must pin it (its approval is its bytes, so they must cover what the runs read)."""
    if value is None:
        return []
    rel, pin = (value, None) if isinstance(value, str) else (value["path"], value["sha256"])
    path = (exp.path.parent / rel).resolve()
    if comparison and pin is None:
        raise ExperimentRefused("experiment.unpinned_file", f"{where}: {rel} is not pinned, and a comparison file's "
                                "approval must cover every file its runs read",
                                f"write it as {{path: {rel}, sha256: <its sha256>}}")
    if pin is not None and check_pins:
        try:
            got = hashlib.sha256(path.read_bytes()).hexdigest()
        except OSError as exc:
            raise ExperimentRefused("experiment.unreadable", f"{where}: {path}: {exc.strerror}",
                                    "name an existing file") from None
        if got != pin:
            raise ExperimentRefused("experiment.file_changed", f"{where}: {rel} has sha256 {got}, the file pins {pin}",
                                    "restore the file, or pin the new hash (a new approval)")
    return [flag, str(path)]


def _rig_flags(exp: Experiment, rig, comparison: bool, check_pins: bool) -> List[str]:
    """``--rig``: a shipped rig's name as written, or a rig file (``{path, sha256}``, or a path ending .json) as a
    pinned file (``_file_flag``)."""
    if rig is None:
        return []
    if isinstance(rig, str) and not rig.endswith(".json"):
        return ["--rig", rig]
    return _file_flag(exp, "rig", "--rig", rig, comparison, check_pins)


def _section_options(harness: str, section: Optional[Mapping]) -> dict:
    """A harness section's options: ``options`` plus its top-level ``cell`` (mip_nav's MIP cell); naming the cell in
    both is refused (experiment.two_sources)."""
    section = section or {}
    options = dict(section.get("options") or {})
    if "cell" in section:
        if "cell" in options:
            raise ExperimentRefused("experiment.two_sources", f"harnesses.{harness} names its cell twice (cell and "
                                    "options.cell)", "keep one")
        options["cell"] = section["cell"]
    return options


def _override_options(overrides: Sequence[str]) -> List[str]:
    """The option names the run options set (``--option NAME=V`` or ``--option=NAME=V``), in order."""
    values = [overrides[i + 1] for i, token in enumerate(overrides[:-1]) if token == "--option"]
    values += [token.split("=", 1)[1] for token in overrides if token.startswith("--option=")]
    return [value.split("=", 1)[0] for value in values]


def _harness_flags(exp: Experiment, harness: str, section: Mapping, comparison: bool, check_pins: bool) -> List[str]:
    options = _section_options(harness, section)
    flags = []
    for key, value in options.items():
        flags += ["--option", f"{key}={str(value).lower() if isinstance(value, bool) else value}"]
    for role, chosen in (section.get("models") or {}).items():
        for field in ("model", "backend", "effort"):
            if field in chosen:
                flags += [f"--{field}", f"{role}={chosen[field]}"]
    if section.get("budgets"):
        flags += ["--budgets", json.dumps(section["budgets"], sort_keys=True)]
    for which in ("config", "variant"):
        flags += _file_flag(exp, f"harnesses.{harness}.{which}", f"--{which}", section.get(which), comparison,
                            check_pins)
    return flags


def _axis_values(exp: Experiment, axis: str) -> List[str]:
    values = list((exp.doc.get("axes") or {}).get(axis) or [experiment_axes.axes()[axis].default])
    for value in values:
        problem = experiment_axes.axes()[axis].problem(value)
        if problem and axis == "told_robot" and experiment_axes.told_robot_rung(value) is not None:
            continue
        if problem and not (axis == "world" and experiment_axes.is_world_file(value)):
            raise ExperimentRefused(f"experiment.{axis}", problem, f"name a rung the {axis} axis can run")
    return values


def _overridden(what: str, wanted, overrides: Sequence[str]) -> None:
    """ExperimentRefused (two sources) when the run options set an option ``what`` (an axis value) sets: the last
    ``--option`` would win and run another condition under the axis value's name."""
    overridden = sorted(set(wanted) & set(_override_options(overrides)))
    if overridden:
        raise ExperimentRefused("experiment.two_sources", f"{what} sets {', '.join(overridden)}, and the "
                                f"run options set it too (--option {overridden[0]}=...)",
                                f"drop --option {', '.join(overridden)}")


def _set_by_section(what: str, wanted, h: str, section: Optional[Mapping]) -> None:
    """ExperimentRefused (two sources) when harness ``h``'s section (its ``options`` or ``cell``) sets an option
    ``what`` (an axis value) sets."""
    given = sorted(set(wanted) & set(_section_options(h, section)))
    if given:
        raise ExperimentRefused("experiment.two_sources", f"{what} sets {', '.join(given)}, and "
                                f"harnesses.{h} sets it too", f"drop {', '.join(given)} from harnesses.{h}")


def _check_routes(harnesses: Mapping, value: str, overrides: Sequence[str]) -> None:
    """ExperimentRefused when a routes rung other than off (fw-22, ``experiment_axes.ROUTES``) meets a harness that
    does not offer its option values, or an option of the rung is also set by a harness section or by the run options
    (two sources: the last ``--option`` would win and run another cell under the ablation's name)."""
    from . import designs
    if value == experiment_axes.OFF:
        return
    wanted = experiment_axes.ROUTES[value]
    what = f"axes.routes {value}"
    _overridden(what, wanted, overrides)
    for h, section in harnesses.items():
        offered = {o.name: tuple(o.values or ()) for o in designs.get(h).options}
        missing = [f"{name}={v}" for name, v in wanted.items() if v not in offered.get(name, ())]
        if missing:
            raise ExperimentRefused("experiment.routes", f"axes.routes {value} sets {', '.join(missing)}, which {h} "
                                    "does not offer (the routes ablation is mip_nav's cell)",
                                    "keep axes.routes to harnesses that offer it, in a file of their own")
        _set_by_section(what, wanted, h, section)


def _option_arms(doc: Mapping, overrides: Sequence[str]) -> List[tuple]:
    """The arms of ``axes.options`` (default ``none``, the main row alone), in the file's order: (name, parts), each
    arm's parts sorted by option name (``experiment_axes.arm_parts``). ExperimentRefused, naming the arm, for an
    option named twice in one arm, two arms that are one set of parts, an option of the routes axis
    (``experiment_axes.ROUTES_OPTIONS``, its own even where the file has no axes.routes), an option the run options or
    a harness section sets too (two sources, as ``_check_routes``), or a value that gives a harness of the file no row
    label of its own (``episode.option_row_labels``, the rule ``episode.row_label`` applies: a declared ablation, the
    harness's ``blank_map_option`` or ``map_free_option``)."""
    from . import designs
    from .episode import option_row_labels
    arms, seen = [], {}
    for text in (doc.get("axes") or {}).get("options") or [experiment_axes.NONE]:
        try:
            parts = experiment_axes.arm_parts(text)
        except ValueError as exc:
            raise ExperimentRefused("experiment.options", f"axes.options: {exc}",
                                    f"write {experiment_axes.NONE}, or name=value parts joined by +") from None
        name = experiment_axes.arm_name(parts)
        names = [n for n, _ in parts]
        twice = sorted({n for n in names if names.count(n) > 1})
        if twice:
            raise ExperimentRefused("experiment.options", f"axes.options {text} sets {', '.join(twice)} twice",
                                    "give each option once in an arm (one arm per value)")
        if name in seen:
            raise ExperimentRefused("experiment.options", f"axes.options {text} and {seen[name]} are one arm "
                                    f"({name}: its parts in any order)", "keep one of them")
        seen[name] = text
        what = f"axes.options {text}"
        routes = sorted(set(names) & set(experiment_axes.ROUTES_OPTIONS))
        if routes:
            raise ExperimentRefused("experiment.two_sources", f"{what} sets {', '.join(routes)}, which the routes axis "
                                    "sets (experiment_axes.ROUTES): one row would have two names",
                                    "set a harness's cell in harnesses.<harness>.cell (or localize in its options), "
                                    "one per file; the routes cells are swept by axes.routes")
        _overridden(what, names, overrides)
        for h, section in doc["harnesses"].items():
            design = designs.get(h)
            main = option_row_labels(design, {})
            plain = [f"{n}={v}" for n, v in parts if not set(option_row_labels(design, {n: v})) - set(main)]
            if plain:
                ablations = design.contract.get("ablations") or {}
                offers = "; ".join(f"{n}: {', '.join(v)}" for n, v in ablations.items()) or "none"
                own = [f"{o[0]}={o[1]}" for o in (design.blank_map_option, design.map_free_option) if o]
                raise ExperimentRefused("experiment.options", f"{what}: {', '.join(plain)} gives {h}'s runs no row "
                                        f"label of their own (its contract's ablations: {offers}; its own rows: "
                                        f"{', '.join(own) or 'none'}), so its runs would carry no row label and "
                                        "compare would refuse them in the main row for their config",
                                        f"set a plain option in harnesses.{h}.options, or keep the arm to harnesses "
                                        "that give it a row, in a file of their own")
            _set_by_section(what, names, h, section)
        arms.append((name, parts))
    return arms


def _axis_rung(exp: Experiment, axis: str, value: str, comparison: bool, check_pins: bool) -> experiment_axes.Rung:
    """The rung a file's axis value names: a registered rung, a robot (told_robot) or a world file, read from the
    file's folder (world: ``experiment_axes.world_file_rung``, a comparison file must pin it as it pins any file)."""
    if axis == "told_robot":
        return experiment_axes.told_robot_rung(value)
    if axis == "world" and experiment_axes.is_world_file(value):
        path = _file_flag(exp, "axes.world", "--world", value, comparison, check_pins)[1]
        try:
            return experiment_axes.world_file_rung(path)
        except ValueError as exc:                                 # SimRefusal: not a world rung
            raise ExperimentRefused("experiment.world", f"axes.world: {value}: {exc}", "correct the world file") \
                from None
    return experiment_axes.axes()[axis].rungs[value]


@dataclass(frozen=True)
class WeatherArm:
    """One rung of ``axes.weather``: its name, its condition in this machine's catalogue (None for ``default``, and
    for every rung of a ``report``, which draws nothing), the values the file fixes and the catalogue."""
    name: str
    condition: Optional[object] = None
    fixed: Optional[Mapping] = None
    catalogue: Optional[object] = None

    @property
    def is_default(self) -> bool:
        return self.name == experiment_axes.WEATHER_DEFAULT


def _yaml_lamp(values):
    """A condition's fixed values with ``lamp`` read as YAML writes it bare: ``on`` / ``off`` are YAML 1.1's true /
    false (a hand-written ``lamp: on``), read as the words "on" / "off"; any other value is left for the weather
    check to refuse."""
    if not isinstance(values, dict) or not isinstance(values.get("lamp"), bool):
        return values
    return {**values, "lamp": "on" if values["lamp"] else "off"}


def _weather_arms(exp: Experiment, machine, comparison: bool, gate: bool) -> List[WeatherArm]:
    """The rungs of ``axes.weather`` (default ``default``, today's light: no flag, no row part), in the file's order.
    ExperimentRefused, naming the rung, for a name that is no rung of the weather axis, a rung unavailable on this
    machine (``experiment_axes.weather_rung``: no conditions catalogue, or one without the condition, in its words), a
    file without ``weather_seed`` beside a rung other than ``default``, fixed values (``weather.<name>``) of a rung
    the axis does not name or of a value the condition lacks or outside its range (or a lamp or exposure choice the
    condition refuses), and, for a comparison file, a catalogue the repository does not pin
    (``experiment_axes.unpinned_catalogue``) or other than the one ``weather_catalogue_sha256`` pins (its approval
    must cover the conditions its runs compose). ``gate`` False (``report``) reads no catalogue and draws nothing."""
    from mapnav_eval.sim import weather
    doc = exp.doc
    names = list((doc.get("axes") or {}).get("weather") or [experiment_axes.WEATHER_DEFAULT])
    fixed = {name: _yaml_lamp(values) for name, values in (doc.get("weather") or {}).items()}
    stray = sorted(set(fixed) - (set(names) - {experiment_axes.WEATHER_DEFAULT}))
    if stray:
        raise ExperimentRefused("experiment.weather", f"weather fixes values of {', '.join(stray)}, which axes.weather "
                                "does not name as a condition", "name the condition in axes.weather, or drop its values")
    for name in names:
        if name not in experiment_axes.AXES["weather"].rungs:
            raise ExperimentRefused("experiment.weather", f"weather {name!r} is not a rung of the weather axis (its "
                                    f"rungs: {', '.join(experiment_axes.AXES['weather'].rungs)})",
                                    "name a rung the weather axis has, or register one (experiment_axes.register)")
    conditions = [n for n in names if n != experiment_axes.WEATHER_DEFAULT]
    if not conditions:
        return [WeatherArm(experiment_axes.WEATHER_DEFAULT)]
    if "weather_seed" not in doc:
        raise ExperimentRefused("experiment.weather", f"axes.weather names {', '.join(conditions)}, and the file has no "
                                "weather_seed, from which (with the episode and the repeat) each run's values are drawn",
                                "add weather_seed: <a whole number>")
    if not gate:
        return [WeatherArm(n) for n in names]
    if machine is None:
        from . import machine as machine_mod
        try:
            machine = machine_mod.load(None)
        except (OSError, ValueError) as exc:
            raise ExperimentRefused("experiment.weather", f"the machine profile cannot be read for the conditions "
                                    f"catalogue: {exc}", "fix the machine profile") from None
    arms = []
    catalogue = None
    for name in names:
        if name == experiment_axes.WEATHER_DEFAULT:
            arms.append(WeatherArm(name))
            continue
        try:
            rung = experiment_axes.weather_rung(name, machine)
            if rung.unavailable:
                raise ExperimentRefused("experiment.weather", f"axes.weather {name} ({rung.label}) cannot run here: "
                                        f"{rung.unavailable}", "install the corpus's conditions and name their folder "
                                        "in the machine profile (conditions), or drop the rung")
            catalogue = catalogue or experiment_axes.conditions_catalogue(machine)
            cond = weather.condition(catalogue, name)
            weather.check_given(cond, fixed.get(name))                # the fixed values and choices, checked here
        except weather.WeatherRefused as exc:
            raise ExperimentRefused("experiment.weather", f"axes.weather {name}: {exc}",
                                    "correct the file's weather values, or the catalogue") from None
        arms.append(WeatherArm(name, cond, dict(fixed.get(name) or {}), catalogue))
    unpinned = experiment_axes.unpinned_catalogue(catalogue) if comparison else None
    if unpinned:
        raise ExperimentRefused("experiment.weather_unpinned", f"axes.weather names {', '.join(conditions)}: "
                                f"{unpinned}", "run the file as purpose diagnostic, or install a pinned release and "
                                "name its ROOT in the machine profile (conditions)")
    pin = doc.get("weather_catalogue_sha256")
    if comparison and pin is None:
        raise ExperimentRefused("experiment.unpinned_file", f"axes.weather names {', '.join(conditions)}, and a "
                                "comparison file's approval must cover the conditions catalogue its runs compose",
                                f"add weather_catalogue_sha256: {catalogue.sha256}")
    if pin is not None and pin != catalogue.sha256:
        raise ExperimentRefused("experiment.file_changed", f"the conditions catalogue at {catalogue.folder} has sha256 "
                                f"{catalogue.sha256}, the file pins {pin}",
                                "restore the catalogue, or pin the new hash (a new approval)")
    return arms


def _episodes(exp: Experiment) -> List[tuple]:
    """(episode id, map level) of every episode the file names."""
    from .episode_draw import episode_id
    from .inputs import parse_episode_id
    episodes = exp.doc["episodes"]
    if "ids" in episodes:
        if "map_level" in (exp.doc.get("axes") or {}):
            raise ExperimentRefused("experiment.two_sources", "episodes.ids name their map levels, and axes.map_level "
                                    "names levels too", "drop axes.map_level, or name areas, splits and slots")
        return [(e, parse_episode_id(e)[1]) for e in episodes["ids"]]
    return [(episode_id(area, level, split, slot), level) for level in _axis_values(exp, "map_level")
            for area in episodes["areas"] for split in episodes["splits"] for slot in episodes["slots"]]


def make_plan(exp: Experiment, overrides: Sequence[str] = (), *, machine_arg: Optional[str] = None,
              allow_model_calls: bool = False, approved_file: Path = APPROVED, gate: bool = True,
              machine=None) -> dict:
    """The sweep plan of an experiment file (``sweep.run_plan`` runs it): every run's own run options, its row and its
    axes. ExperimentRefused for a file or override it refuses, at the first (module docstring); ``gate`` (False only
    for ``report``, which runs nothing) applies R3's approval and the pinned files' check. ``machine``: the machine
    profile a weather rung's conditions catalogue is read through (None: the default profile, read only when
    ``axes.weather`` names a condition)."""
    from . import designs
    doc = exp.doc
    unknown = sorted(set(doc["harnesses"]) - set(designs.DESIGNS_BY_NAME))
    if unknown:
        raise ExperimentRefused("experiment.harness", f"harnesses: no harness {', '.join(unknown)}",
                                f"name one of {', '.join(sorted(designs.DESIGNS_BY_NAME))} (./mapnav harnesses)")
    owned = sorted({t.split("=", 1)[0] for t in overrides if t.split("=", 1)[0] in (*OWNED_FLAGS, "--rerun-of")})
    if owned:
        raise ExperimentRefused("experiment.owned_flag", f"the file sets {', '.join(owned)} itself",
                                "write it in the file (the axes, body or episodes)")
    if doc.get("caps") and any(t.split("=", 1)[0] == "--caps" for t in overrides):
        raise ExperimentRefused("experiment.owned_flag", f"the file names its cap table (caps: {doc['caps']}), and "
                                "--caps would set another", "drop --caps, or drop caps from the file (a copy under a "
                                "new name)")
    purpose = sweep.option_value(overrides, "--purpose") or doc["purpose"]
    mode = sweep.option_value(overrides, "--mode") or doc["mode"]
    comparison = purpose == "comparison"
    if comparison and overrides:
        raise ExperimentRefused("experiment.override", f"a comparison file takes no run options ({' '.join(overrides)})"
                                ": its approval is its bytes", "write them in the file, a copy under a new name")
    if gate and comparison and not approved(exp.sha256, approved_file):
        raise ExperimentRefused("experiment.r3", f"{exp.path.name} is of purpose comparison and its sha256 "
                                f"{exp.sha256} is not in {approved_file.name}: no comparison sweep yet (owner "
                                "decision R3)",
                                "run it as purpose diagnostic, or ask the owner to approve this file's hash")
    if mode not in sweep.SWEEP_MODES:
        raise ExperimentRefused("experiment.mode", f"--mode {mode}: an experiment runs full or placement runs",
                                "./mapnav plan lists the runs for free")
    if "body" in doc and "execution" in (doc.get("axes") or {}):
        raise ExperimentRefused("experiment.two_sources", "body and axes.execution both name the body",
                                "keep one (an execution rung is a body plus its controller stack)")
    common = ["--purpose", doc["purpose"], "--mode", doc["mode"]]
    common += _rig_flags(exp, doc.get("rig"), comparison, gate)
    harness_flags = {h: _harness_flags(exp, h, s or {}, comparison, gate) for h, s in doc["harnesses"].items()}
    executions = ([None] if "body" in doc else _axis_values(exp, "execution"))
    worlds = [_axis_rung(exp, "world", w, comparison, gate) for w in _axis_values(exp, "world")]
    told = [_axis_rung(exp, "told_robot", t, comparison, gate) for t in _axis_values(exp, "told_robot")]
    unread = [h for h, section in doc["harnesses"].items() if not designs.get(h).reads_card(_section_options(h, section))]
    if unread and any(t.name != experiment_axes.EXECUTED for t in told):
        raise ExperimentRefused("experiment.told_robot_unread", f"axes.told_robot names a robot, and {', '.join(unread)} "
                                "reads no robot card (TOLD-ROBOT-UNREAD): its told rows would differ from the executed "
                                "robot's by their name only", "keep told_robot to harnesses that are told a card (mip_nav "
                                "with robot_words card), in a file of their own")
    routes = _axis_values(exp, "routes")
    for value in routes:
        _check_routes(doc["harnesses"], value, overrides)
    arms = _option_arms(doc, overrides)
    weathers = _weather_arms(exp, machine, comparison, gate)
    episodes = _episodes(exp)
    settings = [(h, setting) for h, section in doc["harnesses"].items()
                for setting in (section or {}).get("settings") or doc.get("settings") or ["U"]]
    runs, left_out = [], []
    verdict_keys: dict = {}                     # each stage-rung area's verdict keys, read once for the plan
    stage_rungs = {w.name: _stage_rung(w) for w in worlds}
    for k in range(doc.get("repeats", 1)):
        for i, (episode, level) in enumerate(episodes):
            first = (i + k) % len(arms)          # the arms take turns going first: episode i at repeat k starts with
            turn = arms[first:] + arms[:first]   # arm (i + k) mod n, then the others in the file's order
            for e_rung in executions:
                body = (["--body", doc["body"]] if e_rung is None
                        else list(experiment_axes.axes()["execution"].rungs[e_rung].run_flags))
                body_name = body[1] if body[0] == "--body" else _execution_body(e_rung)
                for w, t, x, r, (arm, parts) in ((w, t, x, r, a) for w in worlds for t in told for x in weathers
                                                 for r in routes for a in turn):
                    w_rung, world = w.name, [*w.run_flags, *t.run_flags]
                    sr = stage_rungs[w.name]
                    if sr is not None and _episode_area(episode) != sr.stage.area:
                        raise ExperimentRefused("experiment.stage_rung_area", f"axes.world: {w_rung} is a stage of "
                                                f"area {sr.stage.area}, and episode {episode} is not of that area",
                                                "give a stage rung only with its own area's episodes")
                    try:
                        why = bim_rungs.no_effect_rows(sr, body_name, verdict_keys)    # P26 part B: reported
                    except bim_rungs.RungsRefused as exc:                              # a stale verdict drops nothing
                        raise ExperimentRefused("experiment.stale_rung_verdict", f"axes.world: {w_rung}: {exc}",
                                                "measure the area's rung truth again before the experiment") from None
                    if why:
                        if k == 0:
                            left_out.append({"episode": episode, "world": w_rung, "body": body_name, "why": why})
                        continue
                    axes = {"map_level": level, "execution": e_rung or f"body:{doc['body']}", "world": w_rung}
                    told_part = ""
                    if t.name != experiment_axes.EXECUTED:     # a row told another robot; a default row keeps its name
                        axes["told_robot"], told_part = t.name, f"/told:{t.name}"
                    drawn = None
                    if not x.is_default:                       # a weather row (before routes and options, which end it)
                        axes["weather"], told_part = x.name, f"{told_part}/wx:{x.name}"
                        if x.condition is not None:            # drawn from the seed, episode and repeat alone
                            from mapnav_eval.sim import weather as weather_mod
                            drawn = weather_mod.draw(x.condition, doc["weather_seed"], episode, k, x.fixed)
                            world = [*world, "--weather", weather_mod.choice_text(x.name, drawn)]
                    if r != experiment_axes.OFF:               # an ablation row of its own; a main row keeps its name
                        axes["routes"], told_part = r, f"{told_part}/routes:{r}"
                    ablation = list(experiment_axes.AXES["routes"].rungs[r].run_flags)
                    if parts:                                  # an option arm's row; the main arm keeps its name
                        axes["options"], told_part = arm, f"{told_part}/options:{arm}"
                        ablation += experiment_axes.option_flags(dict(parts))
                    for h, setting in settings:
                        row = f"{h}/{setting}/{level}/{axes['execution']}/{w_rung}{told_part}"
                        runs.append({"key": f"{row}/{episode}/r{k}", "harness": h, "episode": episode,
                                     "repeat": k, "row": row, "setting": setting, "axes": axes,
                                     "tag": re.sub(r"[^A-Za-z0-9_.-]", "_", row.split("/", 1)[1].replace("/", "-")),
                                     "run_options": [*common, "--setting", setting, *body, *world,
                                                     *harness_flags[h], *ablation, *overrides],
                                     **({"weather": {"condition": x.name, "values": drawn}} if drawn else {})})
    _check_tags(runs)
    harnesses = list(doc["harnesses"])
    return {"harnesses": harnesses, "episodes": [e for e, _ in episodes], "repeats": doc.get("repeats", 1),
            "run_options": list(overrides), "mode": mode, "purpose": purpose,
            "paid": (mode == "full" or allow_model_calls) and any(sweep.has_model_role(h) for h in harnesses),
            "machine": machine_arg, "runs": runs, "caps": doc.get("caps"),
            **({"left_out_no_effect": left_out} if left_out else {}),
            "experiment": {"name": exp.name, "path": str(exp.path), "sha256": exp.sha256}}


def _check_tags(runs: Sequence[Mapping]) -> None:
    """ExperimentRefused when two rows of one harness share a tag: the tag names their run folders
    (``<sweep id>-<tag>-<episode>-r<k>-a<n>`` under ``runs/<harness>/``, ``sweep.run_plan``), so their runs of one
    episode and repeat would be one folder. A tag is its row's name with every character but letters, digits, _ . and -
    read as _, so two arms such as ``a_b=c`` and ``a=b_c`` would share one."""
    rows: Dict[tuple, str] = {}
    for run in runs:
        other = rows.setdefault((run["harness"], run["tag"]), run["row"])
        if other != run["row"]:
            raise ExperimentRefused("experiment.tag", f"the rows {other} and {run['row']} share the tag {run['tag']}, "
                                    "which names their run folders, so two runs would write one folder",
                                    "run one of the two in a file of its own")


def _execution_body(e_rung: str) -> str:
    from mapnav_eval.sim import execution
    return execution.get(e_rung).body


def _episode_area(episode: str) -> Optional[str]:
    """The area of an episode id ``area_<A>-<level>-<split>-<slot>`` (the scorer's ``pairing.episode_area`` rule)."""
    if not episode.startswith("area_") or "-" not in episode:
        return None
    return episode[len("area_"):].split("-", 1)[0] or None


def _stage_rung(rung):
    """The stage rung a world-axis rung's file names (P26 part B), else None."""
    flags = list(rung.run_flags)
    if "--world" not in flags:
        return None
    from mapnav_eval.sim import world
    found = world.load(flags[flags.index("--world") + 1])
    return found if found.stage is not None else None


def episode_problem(episode: str) -> Optional[str]:
    """Why ./mapnav run would refuse ``episode`` for its id alone, or None: its area's list cannot be read, does not
    hold it, or holds it at another map level (``truth.episode``, the lookup a run makes; read once per list)."""
    from . import truth
    from .inputs import parse_episode_id
    try:
        level = parse_episode_id(episode)[1]
        row = truth.episode(episode)
    except (OSError, KeyError) as exc:
        return f"{episode}: its area's episode list cannot be read ({exc})"
    except ValueError as exc:
        return " ".join(str(exc).split())
    if row.get("map_level") != level:
        return f"episode {episode}: its row's map_level is {row.get('map_level')}"
    return None


def check_rows(plan: dict, machine) -> tuple:
    """({row: what its runs would record}, [every refusal]): every distinct episode checked once (``episode_problem``),
    then each row's first run whose episode is good resolved as ./mapnav run would (the cell composed once per row);
    a row whose every episode is refused is not resolved. Under ``caps: comparison`` a row whose runs would run under
    another cap table is refused. Then the resolved runs judge the routes rungs and options arms
    (``_resolved_problems``): a row they refuse is listed and left out."""
    from mapnav_eval.run_config import COMPARISON_CAPS, WALK_CAP_RULES, cap_table, cap_table_words
    refusals, bad = [], set()
    for episode in plan["episodes"]:
        why = episode_problem(episode)
        if why is not None:
            bad.add(episode)
            refusals.append(f"episode {episode}: its runs would be refused: {why}")
    good = {**plan, "runs": [r for r in plan["runs"] if r["episode"] not in bad]}
    # the comparison cap table: its walk cap the table's rule of the row's frozen length or, a closure trip's run in
    # its closure world, of that world's own L* (WALK_CAP_RULES)
    tables = [cap_table(COMPARISON_CAPS, rule) for rule in WALK_CAP_RULES] if plan.get("caps") == "comparison" \
        else None
    planned = {}
    for row in sweep.rows_of(good):
        try:
            got = sweep.row_config_of(good, row, machine)
        except ValueError as exc:
            refusals.append(str(exc))
            continue
        if tables is not None and dict(got["cap_table"]) not in tables:
            refusals.append(f"{row}: its runs would run under {cap_table_words(got['cap_table'])}, not the comparison "
                            f"cap table the file names ({cap_table_words(tables[0])})")
            continue
        planned[row] = got
    for row, why in _resolved_problems(good, planned, machine).items():     # on the resolved runs (good episodes)
        refusals.append(why)
        planned.pop(row, None)
    return planned, refusals


def _label_parts(label: Optional[str]) -> set:
    return set(label.split(", ")) if label else set()


def _text(value) -> str:
    """An option value as a run's flag writes it (``_harness_flags``: a boolean lower-case)."""
    return str(value).lower() if isinstance(value, bool) else str(value)


def _files_read(run_options: Sequence[str]) -> str:
    """The config and variant files a run reads (its ``--config``/``--variant`` flags: a harness section's or the run
    options'), in words, or that it reads none."""
    files = [f"{t} {run_options[i + 1]}" for i, t in enumerate(run_options[:-1]) if t in ("--config", "--variant")]
    files += [t.replace("=", " ", 1) for t in run_options if t.startswith(("--config=", "--variant="))]
    return ("a file its runs read (" + ", ".join(files) + ")") if files else "the harness's own default"


def _without(tokens: Sequence[str], flags: Sequence[str]) -> List[str]:
    """``tokens`` without the last run of ``flags`` in them (an arm's ``--option`` flags, which ``make_plan`` puts
    in one piece)."""
    tokens, flags = list(tokens), list(flags)
    for i in range(len(tokens) - len(flags), -1, -1):
        if tokens[i:i + len(flags)] == flags:
            return tokens[:i] + tokens[i + len(flags):]
    raise ValueError(f"the arm's flags {' '.join(flags)} are not in its run's options")


def _resolved_problems(plan: Mapping, planned: Mapping[str, Mapping], machine) -> Dict[str, str]:
    """{row: why} for the rows the plan's resolved runs refuse, beyond what the file's text shows (a harness's config
    or variant file, ``--config``/``--variant`` in the run options, is a source of options too), judged on each row's
    first run as ./mapnav run resolves it (``sweep.planned_run``), never on a reading of the flags:
    - an options arm's row (``axes.options``) whose row without the arm (its main row; resolved without the arm's
      flags when the file has no ``none`` arm) already runs one of the arm's values (the main row would be the arm);
    - an arm's row whose run does not hold each of the arm's values, or whose row label is not its main row's plus
      exactly the arm's own parts (``episode.option_row_labels``), so that its records would carry another label;
    - two rows of one harness and setting that differ only by their routes rung or options arm and resolve to one
      config: one condition under two names, whichever axis made them (the routes axis too)."""
    from . import designs
    from .episode import option_row_labels
    firsts: Dict[str, Mapping] = {}
    for run in plan["runs"]:
        firsts.setdefault(run["row"], run)
    problems: Dict[str, str] = {}
    for row, got in planned.items():
        run = firsts[row]
        arm = run["axes"].get("options")
        if not arm:
            continue
        parts = experiment_axes.arm_parts(arm)
        main = row[:-len(f"/options:{arm}")]
        options = sweep.run_options_of(plan, run)
        base = planned.get(main)
        if base is None:
            try:
                base = sweep.planned_run(run["harness"], run["episode"],
                                         _without(options, experiment_axes.option_flags(dict(parts))), machine)
            except ValueError as exc:
                problems[row] = (f"{row}: its row without the arm ({main}) would be refused, so the arm cannot be "
                                 f"checked against it: {' '.join(str(exc).split())}")
                continue
        held = [f"{n}={v}" for n, v in parts if _text(base["options"].get(n)) == v]
        if held:
            problems[row] = (f"{row}: its main row {main} already runs {', '.join(held)}, set by "
                             f"{_files_read(options)}, so the arm's row would run its main row's options under the "
                             f"arm's name; fix: drop {', '.join(h.split('=')[0] for h in held)} from that file, or "
                             "drop the arm")
            continue
        wrong = [f"{n}={v} (it resolves {n}={_text(got['options'].get(n))})" for n, v in parts
                 if _text(got["options"].get(n)) != v]
        if wrong:
            problems[row] = (f"{row}: its runs do not run the arm's {', '.join(wrong)}; fix: drop the option from "
                             f"{_files_read(options)} and from the run options")
            continue
        design = designs.get(run["harness"])
        own = set().union(*(option_row_labels(design, {n: v}) for n, v in parts)) - set(option_row_labels(design, {}))
        want = _label_parts(base["row_label"]) | own
        if _label_parts(got["row_label"]) != want:
            problems[row] = (f"{row}: its runs would record the row label {got['row_label']!r}, not its main row's "
                             f"{base['row_label']!r} with the arm's own parts ({', '.join(sorted(own))}): a value "
                             f"of the arm replaces one its main row gets from {_files_read(options)}; fix: drop "
                             "from that file the options the arm sets, or drop the arm")
    seen: Dict[tuple, str] = {}
    for row, got in planned.items():
        if row in problems:
            continue
        run = firsts[row]
        key = (run["harness"], run["setting"], re.sub(r"/(routes|options):[^/]*", "", row), got["config_sha256"])
        other = seen.setdefault(key, row)
        if other != row:
            problems[row] = (f"{row}: its runs resolve to the config of {other} ({got['config_sha256'][:12]}), so the "
                             "two rows would be one condition under two names; fix: drop from the files its runs "
                             f"read ({_files_read(sweep.run_options_of(plan, run))}) the options its routes rung "
                             "or options arm sets")
    return problems


# ----- results -------------------------------------------------------------------------------------------------------
def result_row(plan: dict, run: Mapping, attempt: Mapping) -> dict:
    return {"schema": RESULT_SCHEMA, "experiment": plan["experiment"]["name"],
            "experiment_sha256": plan["experiment"]["sha256"], "key": run["key"], "row": run["row"],
            "harness": run["harness"], "episode": run["episode"], "repeat": run["repeat"], "setting": run["setting"],
            "axes": dict(run["axes"]), "status": run["status"], "attempt": attempt["name"],
            "run_dir": attempt["run_dir"], "exit_status": attempt["exit_status"],
            "usd_list_equiv": attempt["usd_list_equiv"], "wall_s": attempt["wall_s"],
            "start_utc": attempt["start_utc"], "end_utc": attempt["end_utc"],
            **({"report_status": attempt["report_status"]} if "report_status" in attempt else {})}


def append_result(path: Path, row: Mapping) -> None:
    """One line, appended and flushed: a crash leaves every earlier line whole."""
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row, sort_keys=True) + "\n")
        f.flush()


def read_results(path: Path, sha256: Optional[str] = None) -> List[dict]:
    """The result rows in ``path`` (of one experiment's sha256 when given); a malformed line, or a row without one of
    ``RESULT_FIELDS``, is refused, named."""
    rows = []
    try:
        lines = jsonl_lines(Path(path).read_text(encoding="utf-8"))
    except FileNotFoundError:
        return rows
    for n, line in enumerate(lines, 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            raise ValueError(f"{path}:{n}: not a JSON line") from None
        if not isinstance(row, dict) or row.get("schema") != RESULT_SCHEMA:
            raise ValueError(f"{path}:{n}: not a {RESULT_SCHEMA} row")
        missing = [k for k in RESULT_FIELDS if k not in row]
        if missing:
            raise ValueError(f"{path}:{n}: a {RESULT_SCHEMA} row without {', '.join(missing)}")
        if sha256 is None or row["experiment_sha256"] == sha256:
            rows.append(row)
    return rows


def last_attempts(rows: Sequence[Mapping]) -> Dict[str, dict]:
    """Each run key's last result row (its latest attempt)."""
    return {r["key"]: dict(r) for r in rows}


def done_run_dirs(path: Path) -> List[Path]:
    """The run folders of every run whose last attempt is done (``compare --results``)."""
    return [Path(r["run_dir"]) for r in last_attempts(read_results(path)).values() if r["status"] == "done"]


# ----- commands ------------------------------------------------------------------------------------------------------
def add_parsers(sub) -> None:
    for name in ("plan", "resume", "report"):
        p = sub.add_parser(name)
        p.add_argument("file", metavar="FILE.yaml")
        p.add_argument("--machine")
        if name == "plan":
            p.add_argument("--json", action="store_true")
            p.add_argument("--allow-model-calls", action="store_true")
        elif name == "report":
            p.add_argument("--json", action="store_true")
        else:
            _run_flags(p)


def _run_flags(p) -> None:
    p.add_argument("--allow-model-calls", action="store_true")
    p.add_argument("--max-total-usd", type=float)
    p.add_argument("--retry-failed", action="store_true")
    p.add_argument("--stop-on-failed", action="store_true", help=sweep.STOP_HELP)
    p.add_argument("--wait-gpu", type=float, metavar="SECONDS")
    p.add_argument("--count-unknown-usd", type=float, metavar="X")


def parse_run(argv: Sequence[str]):
    """``run FILE.yaml ...``: (its arguments, the run options it did not take)."""
    from .exits import RefusingParser
    p = RefusingParser(prog="./mapnav run FILE.yaml")
    p.add_argument("file", metavar="FILE.yaml")
    p.add_argument("--machine")
    _run_flags(p)
    args, rest = p.parse_known_args(list(argv))
    args.experiment_command = "run"
    return args, rest


def print_plan(plan: dict, est: dict, planned: Mapping[str, Mapping], refusals: Sequence[str], out=print) -> None:
    e = plan["experiment"]
    out(f"experiment {e['name']} ({e['sha256'][:12]}): {len(plan['runs'])} runs in {len(sweep.rows_of(plan))} "
        f"row(s), purpose {plan['purpose']}, mode {plan['mode']}, {'PAID' if plan['paid'] else 'free'}")
    for r in plan["runs"]:
        wx = r.get("weather")                     # a weather row's run: the values drawn for it
        out(f"  {r['key']}" + ("" if not wx else "  weather " + ", ".join(f"{k}={v}" for k, v in wx["values"].items())))
    sweep.print_plan_estimates(plan, est, out)
    for row, got in planned.items():              # what each row runs, resolved (mip_nav's cell among its options)
        if got.get("options"):
            out(f"  {row}: options {json.dumps(got['options'], sort_keys=True)}")
        if "row_label" in got:                    # the label its records carry: compare's --a/--b METHOD/LABEL
            out(f"  {row}: row label " + (repr(got["row_label"]) if got["row_label"] else "none"))
    for why in refusals:
        out(f"REFUSED {why}")


def run(args, overrides: Sequence[str], machine, **inject) -> int:
    """``plan``, ``run``, ``resume`` or ``report`` of one experiment file; returns the exit status."""
    try:
        exp = load(args.file)
        if args.experiment_command == "report":
            return report(exp, as_json=args.json)
        plan = make_plan(exp, overrides, machine_arg=args.machine,
                         allow_model_calls=bool(getattr(args, "allow_model_calls", False)), machine=machine)
    except (ExperimentRefused, ValueError) as exc:
        return say_refused(exc)
    planned, refusals = check_rows(plan, machine)
    if args.experiment_command == "plan":
        est = sweep.estimates({**plan, "runs": [r for r in plan["runs"] if r["row"] in planned]},
                              machine.experiments, planned)
        if args.json:
            print(json.dumps({"plan": plan, "estimates": est, "resolved": planned, "refusals": refusals}, indent=2))
        else:
            print_plan(plan, est, planned, refusals)
        return say_refused(f"{len(refusals)} refusal(s) (above)") if refusals else EXIT_OK
    if refusals:
        return say_refused(f"{len(refusals)} refusal(s) before any run: " + " | ".join(refusals))
    if args.experiment_command == "resume" and not exp.manifest.exists():
        return say_refused(f"[experiment.nothing_to_resume] {exp.path.name} has no manifest ({exp.manifest.name}); "
                           f"fix: ./mapnav run {args.file} starts it")
    if exp.manifest.exists():
        try:
            manifest = read_json(exp.manifest)
            old = (manifest.get("plan") or {}).get("experiment") or {}
        except (OSError, ValueError, AttributeError) as exc:
            return say_refused(f"[experiment.manifest] {exp.manifest.name} cannot be read as a sweep manifest "
                               f"({type(exc).__name__}: {' '.join(str(exc).split())}); fix: restore it, or move it "
                               "away to start the file again")
        if not isinstance(old, dict) or old.get("sha256") != exp.sha256:
            then = old.get("sha256") if isinstance(old, dict) else None
            return say_refused(f"[experiment.changed] {exp.path.name} changed since its manifest was made (sha256 "
                               f"{then} then, {exp.sha256} now); fix: a different value is a different experiment: "
                               "copy the file under a new name")
    return sweep.run_plan(plan, exp.manifest, machine, allow_model_calls=args.allow_model_calls,
                          max_total_usd=args.max_total_usd, retry_failed=args.retry_failed,
                          stop_on_failed=args.stop_on_failed, wait_gpu=args.wait_gpu,
                          count_unknown_usd=args.count_unknown_usd,
                          on_attempt=lambda r, a: append_result(exp.results, result_row(plan, r, a)), **inject)


def _completion_words(t: Mapping) -> str:
    """After a row's "N/M done" in ``report``: its done runs that did not complete, with their statuses, and those
    whose completion its results table does not record; "" when there are neither (the line as before)."""
    parts = []
    if t["not_completed"]:
        statuses = ", ".join(f"{n} {s}" for s, n in sorted(t["not_completed_statuses"].items()))
        parts.append(f"{t['not_completed']} did not complete: {statuses}")
    if t["completion_not_recorded"]:
        parts.append(f"{t['completion_not_recorded']} completion not recorded")
    return f" ({'; '.join(parts)})" if parts else ""


def report(exp: Experiment, *, as_json: bool = False, out=print) -> int:
    """Per row of this file's runs: planned, done, failed, other, not yet run, and the cost so far, from its results
    table. Its pinned files are not checked (``gate`` False): what was recorded stays reportable after one changed.
    It names no row label: it resolves no run (``plan`` shows each row's label, from its resolved run). Of the done
    runs, those that did not complete (``sweep.not_completed`` of the report.json status their result row recorded,
    ``report_status``: scored, but not COMPLETED or INIT_GATE_FAILED) are counted with their statuses, and those whose
    row records no status (a row written before round 3 T13) as not recorded: never guessed, never read back from the
    run folder. A row with neither prints as before."""
    plan = make_plan(exp, gate=False)
    attempts = read_results(exp.results, exp.sha256)
    rows = last_attempts(attempts)
    keys = {r["key"]: r["row"] for r in plan["runs"]}
    for key, r in rows.items():
        keys.setdefault(key, r["row"])
    table: Dict[str, dict] = {}
    for key, row in keys.items():
        t = table.setdefault(row, {"planned": 0, "done": 0, "failed": 0, "other": 0, "not_run": 0, "usd": 0.0,
                                   "not_completed": 0, "not_completed_statuses": {}, "completion_not_recorded": 0})
        t["planned"] += 1
        r = rows.get(key)
        status = None if r is None else r["status"]
        if status == "done" and "report_status" not in r:
            t["completion_not_recorded"] += 1
        elif status == "done" and sweep.not_completed(plan["mode"], r["report_status"]):
            t["not_completed"] += 1
            shown = r["report_status"] or "no report.json"
            t["not_completed_statuses"][shown] = t["not_completed_statuses"].get(shown, 0) + 1
        t["done" if status == "done" else "failed" if status == "failed" else "not_run" if status is None
          else "other"] += 1
    for r in attempts:                                       # every attempt's cost, retries included
        if r.get("usd_list_equiv") is not None:
            table[r["row"]]["usd"] += r["usd_list_equiv"]
    if as_json:
        print(json.dumps({"experiment": exp.name, "sha256": exp.sha256, "results": str(exp.results), "rows": table},
                         indent=2))
        return EXIT_OK
    out(f"experiment {exp.name} ({exp.sha256[:12]}), results {exp.results}")
    for row, t in table.items():
        out(f"  {row}: {t['done']}/{t['planned']} done{_completion_words(t)}, {t['failed']} failed, {t['other']} "
            f"stopped, {t['not_run']} not run, {t['usd']:.4f} USD list-equivalent")
    out(f"statistics: ./mapnav compare --results {exp.results}")
    return EXIT_OK
