"""The harnesses the runner can run, and the one builder of their commands.

A harness is a package, ``harnesses/ours/<name>/src/<name>/`` (or ``harnesses/baselines/<name>/...``, or
``harnesses/reference/<name>/...``: ``paths.harness_folders``, one name once across the groups), whose command runs on the agent core's scaffold
(``mapnav_agent.command``), where the harness declares its command contract once (``mapnav_agent.config``):
``python -m <name> describe`` prints its model roles, the inputs it takes beyond the shared ones, its settings, its
options, the event kinds that mean a model call is pending (the watchdog's), its summary and the benchmark caps its
navigate takes; ``budgets`` prints its budgets; ``navigate`` runs one trip, under the run's caps (``--caps``).
The runner asks each harness in a process of its own, under the harness's PYTHONPATH (it never imports method code), keeps
the answers for the life of its process, and builds every harness's command with one builder (``Design.command``) from
them. The harnesses are the packages found there (the module and class keep the old name, ``designs.Design``); the runner
keeps nothing of its own per harness.

The commands are pinned case by case in tests/data/design_contract.json.
"""
from __future__ import annotations

import json
from dataclasses import dataclass
from functools import lru_cache
import os
from pathlib import Path
import subprocess
import sys
from typing import Dict, Mapping, Optional, Tuple

from mapnav_agent.config import (ORACLE_SETTING, SETTINGS, Option, Role, blank_map_option_problems, chosen_option_values,
                                 cli_backends_used, every_run_inputs, free_options_problems, localization_free_problems,
                                 map_free_option_problems, map_free_problems, option_flags, option_providers_problems,
                                 option_tools_problems, reader_option_problems, widened_sees,
                                 option_values_problems, providers_of_options, providers_used)
# ERROR_TERMINATIONS: a bug, failed model calls, the executor raised (every harness's)
from mapnav_agent.protocol import ERROR_TERMINATIONS, EXIT_ARRIVED, EXIT_ENDED, EXIT_REFUSED

from mapnav_eval.jsonl import jsonl_lines

from .paths import AGENT_SRC, EVAL_SRC, TOOLKIT_SRC, harness_folders

METHOD_WALL_MARGIN_S = 600.0         # the runner's wall limit = the run's cap max_wall_s + this
DESIGN_COMMAND_TIMEOUT_S = 60.0      # a harness's describe and budgets commands answer in well under a second
# navigate's exit status after a trip that ran: declared arrival, ended without one (mapnav_agent.protocol, the
# statuses of the command every harness runs on; its others: refused before any record, interrupted)
TRIP_EXITS = (EXIT_ARRIVED, EXIT_ENDED)


@dataclass(frozen=True)
class MethodCall:
    """Everything one harness command needs (paths are absolute)."""
    python: str
    map_path: Path                          # the raw map image: each method parses it itself (owner decision R10)
    request: str
    level: str
    adapter_path: Path
    records: Path
    models: Mapping[str, dict]
    budgets: Mapping
    executables: Mapping[str, str]          # role -> CLI path ("" or absent: on PATH)
    options: Mapping
    model_timeout_s: float
    start_pose_map: Optional[dict] = None   # setting K only
    plugins: Tuple[str, ...] = ()           # method plug-in modules (navigate's --plugin)
    caps: Optional[Mapping] = None          # the caps the method is told (navigate's --caps: episode.method_caps)
    success_radius_m: Optional[float] = None    # the headline success radius it is told (--success-radius-m: O33)
    seed: Optional[int] = None              # the run's seed (a harness taking the seed input)
    oracle_socket: Optional[str] = None     # the oracle relay's socket (a labelled oracle row)
    oracle_row: Optional[str] = None        # the row the socket serves (with it; navigate's --oracle-row where needed)
    robot_card: Optional[str] = None        # the told robot's card, copied into inputs/ (Design.reads_card; None: none)
    episode: Optional[Mapping] = None       # {episode_id, repeat}: the run's public episode identity (a harness taking it, O109)


def _number(value) -> str:
    """1500 and 1500.0 both as "1500" (whole seconds as an integer)."""
    value = float(value)
    return str(int(value)) if value.is_integer() else str(value)


@lru_cache(maxsize=None)
def _ask(package: str, src: str, python_path: Tuple[str, ...], args: Tuple[str, ...], what: str):
    """``python -m <package> ARGS`` in a process of its own (the runner never imports method code): its JSON answer.
    A refusal (exit status EXIT_REFUSED, one JSON line on stderr), a failure or no answer within
    DESIGN_COMMAND_TIMEOUT_S raises ValueError, prefixed by ``what``. It runs in the package's ``src`` folder."""
    cmd = [sys.executable, "-B", "-m", package, *args]
    env = {"PATH": os.environ.get("PATH", ""), "PYTHONPATH": os.pathsep.join(python_path),
           "PYTHONDONTWRITEBYTECODE": "1"}
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=env, cwd=src,
                              timeout=DESIGN_COMMAND_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise ValueError(f"{what}: python -m {package} {' '.join(args[:1])} gave no answer in "
                         f"{DESIGN_COMMAND_TIMEOUT_S:g} s") from None
    if proc.returncode == EXIT_REFUSED:         # the harness refused: one JSON line on stderr
        lines = jsonl_lines(proc.stderr.strip())
        try:
            message = json.loads(lines[-1])["message"]
        except (IndexError, ValueError, KeyError, TypeError):
            message = proc.stderr.strip()
        raise ValueError(f"{what}: {message}")
    if proc.returncode != 0:
        raise ValueError(f"{what}: python -m {package} {' '.join(args[:1])} failed with exit status "
                         f"{proc.returncode}: {proc.stderr.strip()[-800:]}")
    return json.loads(proc.stdout)


@dataclass(frozen=True)
class Design:
    """A harness of this repository: its contract and budgets come from its own commands (``_ask``)."""
    name: str

    @property
    def folder(self) -> Path:
        """Its folder, ``harnesses/ours/<name>/``, ``harnesses/baselines/<name>/`` or ``harnesses/reference/<name>/``
        (``HARNESS_FOLDERS``)."""
        return HARNESS_FOLDERS[self.name]

    @property
    def package(self) -> str:
        return self.name

    def python_path(self) -> list:
        """What the method's PYTHONPATH starts with: the toolkit, the agent core and its own src/ (no design imports
        another)."""
        return [str(TOOLKIT_SRC), str(AGENT_SRC), str(self.folder / "src")]

    def _ask(self, *args: str, what: str):
        # the runner asking the harness, not the run's method (whose path is python_path() + the staged eval client,
        # spawn.method_path): describe and budgets still get all of EVAL_SRC (docs/architecture/sandbox.md, "Not yet");
        # describe hashes its prompt set with mapnav_eval.hashing (via mapnav_agent.events.tree_sha256), as trip_start does
        return _ask(self.package, str(self.folder / "src"), (*self.python_path(), str(EVAL_SRC)), args,
                    f"{self.name} {what}")

    @property
    def contract(self) -> dict:
        """Its command contract (``python -m <design> describe``)."""
        return self._ask("describe", what="describe")

    @property
    def summary(self) -> str:
        return self.contract["summary"]

    @property
    def settings(self) -> Tuple[str, ...]:
        return tuple(self.contract["settings"])

    @property
    def inputs(self) -> Tuple[str, ...]:
        """The inputs it takes beyond the shared ones (level, start_pose_map)."""
        return tuple(self.contract["inputs"])

    @property
    def oracle_channels(self):
        """The oracle channels its labelled oracle rows read, as its contract names them (none for any other harness):
        one list, or {row: channels} for a harness of several rows beside U and K (O105)."""
        named = self.contract.get("oracle_channels") or ()
        return {row: tuple(c) for row, c in named.items()} if isinstance(named, Mapping) else tuple(named)

    @property
    def oracle_rows(self) -> Tuple[str, ...]:
        """Its labelled oracle rows, in its settings' order."""
        return tuple(s for s in self.settings if ORACLE_SETTING.fullmatch(s))

    def oracle_channels_of(self, setting: str) -> Tuple[str, ...]:
        """The relay channels a run in ``setting`` opens: its labelled oracle row's; none in U or K."""
        if not ORACLE_SETTING.fullmatch(setting or ""):
            return ()
        named = self.oracle_channels
        return tuple(named.get(setting) or ()) if isinstance(named, Mapping) else tuple(named)

    @property
    def map_free(self) -> bool:
        """Its method reads no map: its contract declares ``map_free`` true, and none of its roles is shown anything
        made from the map nor does it take an input about it (``mapnav_agent.config.map_free_problems``, asked again
        here: the evaluation side does not take the harness's word for it). In setting U its start check is then not
        applicable (``gate.not_applicable_gate``). Not declared: False, so the check applies by default. ValueError for
        a declaration that is not a boolean or that its roles or inputs contradict."""
        declared = self.contract.get("map_free", False)
        if type(declared) is not bool:
            raise ValueError(f"{self.name}'s contract: map_free is true or false, not {declared!r}")
        problems = (map_free_problems(self.contract["roles"], self.inputs, self.contract.get("tools") or {})
                    if declared else [])
        if problems:
            raise ValueError(f"{self.name}'s contract declares map_free, but " + "; ".join(problems))
        return declared

    @property
    def localization_free(self) -> bool:
        """Its method reads the map but names no place on it: its contract declares ``localization_free`` true, none of
        its roles is shown a route on the map or a parse tool's result nor offered such a tool, and it is not
        map-free too (``mapnav_agent.config.localization_free_problems``, asked again here: the evaluation side does
        not take the harness's word for it). In setting U its start check is then not applicable
        (``gate.not_applicable_gate``), and a run that localizes fails after its trip
        (``scoring.localization_breach``). Not declared: False, so the check applies by default. ValueError for a
        declaration that is not a boolean or that its contract contradicts."""
        declared = self.contract.get("localization_free", False)
        if type(declared) is not bool:
            raise ValueError(f"{self.name}'s contract: localization_free is true or false, not {declared!r}")
        problems = (localization_free_problems(self.contract["roles"], self.contract.get("tools") or {},
                                               self.contract.get("map_free", False)) if declared else [])
        option_tools = self.contract.get("option_tools") or {}
        if option_tools:                # a harness whose options add a tool (P31): a map-made one only by a localizing value
            problems += option_tools_problems(option_tools, self.contract["options"],
                                              {r["name"] for r in self.contract["roles"] if r.get("effort") is not None},
                                              localizing=self.contract.get("localizing") or {}, localization_free=declared)
        if problems:
            raise ValueError(f"{self.name}'s contract declares localization_free, but " + "; ".join(problems))
        return declared

    def place_free_in(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options names no place on a map it reads: a localization-free harness's run that
        reads the map (a run that reads none is a map-free run, ``map_free_in``) and chooses none of its contract's
        ``localizing`` values (a run that may localize is ``localizing_in``: neither place-free nor gated)."""
        if not self.localization_free or self.map_free_in(options):
            return False
        return not self.localizing_in(options)

    def localizing_in(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options may localize on the map, optionally, with every localization recorded and
        none gated (fw-19, the owner's choice: "optional and recorded, no gate"): a localization-free harness's run
        that reads the map and chooses one of its contract's ``localizing`` values. In setting U its start check is
        not applicable with its own reason (``gate.LOCALIZING_REASON``), it is no localization breach, and its
        localization rows are each judged at their own time (``scoring.recorded_localizations``). ValueError for a
        ``localizing`` declaration its options contradict."""
        if not self.localization_free or self.map_free_in(options):
            return False
        declared = self.contract.get("localizing") or {}
        problems = option_values_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares localizing, but " + "; ".join(problems))
        return bool(chosen_option_values(declared, self.contract["options"], options))

    def opens_doors_in(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options offers the door action ``open_door`` (fw-27 (1)): its contract's
        ``opens_doors`` (every run), or one of its ``door_options`` values chosen. ValueError for a declaration its
        options contradict."""
        if self.contract.get("opens_doors"):
            return True
        declared = self.contract.get("door_options") or {}
        problems = option_values_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares door_options, but " + "; ".join(problems))
        return bool(chosen_option_values(declared, self.contract["options"], options))

    def walk_rule_in(self, options: Optional[Mapping] = None) -> list:
        """The options of a run with these options whose words tell the model that its walk limit follows the cap
        table's rule (its contract's ``walk_rule_options``, round 3 T22), as ``name=value``: such a run needs a walk cap
        set by the rule (``episode.make_spec``). ValueError for a declaration its options contradict."""
        declared = self.contract.get("walk_rule_options") or {}
        problems = option_values_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares walk_rule_options, but " + "; ".join(problems))
        return chosen_option_values(declared, self.contract["options"], options)

    def ablations_in(self, options: Optional[Mapping] = None) -> list:
        """The options of a run with these options that make it an ablation (its contract's ``ablations``), as
        ``name=value``: its record is a row of its own (``episode.row_label``, fw-22). ValueError for a declaration its
        options contradict."""
        declared = self.contract.get("ablations") or {}
        problems = option_values_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares ablations, but " + "; ".join(problems))
        return chosen_option_values(declared, self.contract["options"], options)

    @property
    def map_free_option(self) -> Optional[Tuple[str, str]]:
        """The option and value whose runs read no map (a harness that runs with or without the map: its contract's
        ``map_free_option``), or None. Checked here as a map-free contract is (``mapnav_agent.config.
        map_free_option_problems``: one of its options and of that option's values but the default, no map_free, and
        its roles, narrowed to what such a run may show, are shown nothing made from the map nor does it take an input
        about it). ValueError for a declaration that fails."""
        declared = self.contract.get("map_free_option")
        if declared is None:
            return None
        problems = map_free_option_problems(declared, self.contract.get("map_free", False), self.contract["options"],
                                            self.contract["roles"], every_run_inputs(self.inputs, self.settings),
                                            self.contract.get("tools") or {})
        if problems:
            raise ValueError(f"{self.name}'s contract declares map_free_option {declared!r}, but " + "; ".join(problems))
        return declared[0], declared[1]

    def providers_in(self, options: Optional[Mapping] = None) -> list:
        """The decision-model providers a run with these options (the run's resolved {option: value}; None or an
        option left out: its default) calls through them, beyond its roles': the contract's ``option_providers``
        (owner decision O85), checked as the harness checks it. The keys such a run reads, and no other run does
        (``episode.run_providers``)."""
        declared = self.contract.get("option_providers") or {}
        problems = option_providers_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares option_providers, but " + "; ".join(problems))
        return providers_of_options(declared, self.contract["options"], options)

    def outside_tools_in(self, options: Optional[Mapping] = None) -> list:
        """The options of a run with these options (None or one left out: its default) that attach an outside MCP
        server, as ``name=value`` (the contract's ``outside_tools``, checked as the harness checks it; fw-5)."""
        declared = self.contract.get("outside_tools") or {}
        problems = option_values_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares outside_tools, but " + "; ".join(problems))
        return chosen_option_values(declared, self.contract["options"], options)

    def free_in(self, options: Optional[Mapping] = None) -> list:
        """The options of a run with these options (None or one left out: its default) whose value makes it call no
        model, as ``name=value`` (the contract's ``free_options``, checked as the harness checks it; fw-13). Empty: the
        run calls its roles' models."""
        declared = self.contract.get("free_options") or {}
        problems = free_options_problems(declared, self.contract["options"], self.contract.get("option_providers") or {})
        if problems:
            raise ValueError(f"{self.name}'s contract declares free_options, but " + "; ".join(problems))
        return chosen_option_values(declared, self.contract["options"], options)

    def reads_card(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options (None or one left out: its default) is told the told robot's card: the
        harness takes the ``robot_card`` input and the run chooses none of its contract's ``card_free`` values (fw-1).
        A run that is not gets no ``--robot-card``, records no ``robot_card`` and takes no ``--told-robot``."""
        if "robot_card" not in self.inputs:
            return False
        declared = self.contract.get("card_free") or {}
        problems = option_values_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares card_free, but " + "; ".join(problems))
        return not chosen_option_values(declared, self.contract["options"], options)

    def map_free_in(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options (the run's resolved {option: value}; None or an option left out: its
        default) reads no map: every run of a map-free harness (``map_free``), or a run that chooses the value of its
        ``map_free_option``. The runner treats such a run as a map-free harness's: its inputs used, setting U's start
        check (not applicable) and the breach check after the trip (``scoring.map_free_breach``)."""
        if self.map_free:
            return True
        chosen = self.map_free_option
        if chosen is None:
            return False
        name, value = chosen
        default = next(o.values[0] for o in self.options if o.name == name)
        return dict(options or {}).get(name, default) == value

    @property
    def blank_map_option(self) -> Optional[Tuple[str, str]]:
        """The option and value whose runs show the model an all-white picture of the map's size in place of the map
        (the map ladder's no-map rung, owner decision O40: its contract's ``blank_map_option``), or None. Checked here
        as the contract checks it (``mapnav_agent.config.blank_map_option_problems``: one of its options' values but
        the default, not its map_free_option, of a harness that names no place on the map): the evaluation side does not
        take the harness's word for it. ValueError for a declaration that fails."""
        declared = self.contract.get("blank_map_option")
        if declared is None:
            return None
        problems = blank_map_option_problems(declared, self.contract["options"],
                                             map_free=self.contract.get("map_free", False),
                                             map_free_option=self.contract.get("map_free_option"),
                                             localization_free=self.contract.get("localization_free", False))
        if problems:
            raise ValueError(f"{self.name}'s contract declares blank_map_option {declared!r}, but "
                             + "; ".join(problems))
        return declared[0], declared[1]

    def blank_map_in(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options (the run's resolved {option: value}; None or an option left out: its
        default) shows the model a white map: it chooses the value of the harness's ``blank_map_option``. Such a run is
        a map run in every other way (its inputs used, its start check, its declarations)."""
        chosen = self.blank_map_option
        if chosen is None:
            return False
        name, value = chosen
        default = next(o.values[0] for o in self.options if o.name == name)
        return dict(options or {}).get(name, default) == value

    def map_shown_in(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options shows the model the map: not when it chooses a white map
        (``blank_map_in``) nor when the map is withheld (``map_free_in``, the clean round's no-map arm). A point such a run
        names names no place on the map, so it is recorded unjudged (``scoring.recorded_localizations``; W8)."""
        return not (self.blank_map_in(options) or self.map_free_in(options))

    def reads_map_parse_in(self, options: Optional[Mapping] = None) -> bool:
        """Whether a run with these options (the run's resolved {option: value}; None or an option left out: its
        default) reads a parse of the map, on the method's side, as the harness's own preflight asks it
        (``mapnav_agent.config.Contract.reads_map_parse_in``, owner decision O70): a harness that reads one, unless the
        run chooses its ``map_free_option`` or its ``blank_map_option``. A map-free harness with no such option is
        handed the parse as it was. The evaluation side's parse is another question (``episode.PARSE_NEEDED``, O38)."""
        if not self.contract.get("reads_map_parse", True):
            return False
        chosen = self.map_free_option
        if chosen is not None and self.map_free_in(options):
            return False
        declared = self.contract.get("parse_free") or {}
        problems = option_values_problems(declared, self.contract["options"])
        if problems:
            raise ValueError(f"{self.name}'s contract declares parse_free, but " + "; ".join(problems))
        if chosen_option_values(declared, self.contract["options"], options):
            return False          # it shows the map and reads no parse (P24's picture-only ablation)
        return not self.blank_map_in(options)

    def map_reader_in(self, options: Optional[Mapping] = None) -> Optional[str]:
        """The map reader of a run with these options (P24, fw-24: the row-identity key ``map_reader``): the reader of
        the toolkit's parse step (``mapnav_toolkit.map_parse.PARSE_STEP.reader``, "<seat>:<model>:<prompt version>")
        for a run that reads a parse (``reads_map_parse_in``), "none" for a run of such a harness that reads none (a
        withheld or blank map, or a ``parse_free`` value), and None for a harness that reads no parse at all, so its
        identity and every record made before P24 read as before. Rows of two readers never pool."""
        if not self.contract.get("reads_map_parse", True):
            return None
        step = self.reading_step_in(options)
        if step is None:
            from mapnav_toolkit.map_parse import NO_READER
            return NO_READER
        return step.reader

    @property
    def reader_option(self) -> Optional[str]:
        """The option whose value names a run's map reader (W7: its contract's ``reader_option``), None for a harness
        whose runs read the model's parse alone; ValueError for a declaration that fails (``reader_option_problems``:
        the evaluation side does not take the harness's word for it)."""
        declared = self.contract.get("reader_option")
        if declared is None:
            return None
        problems = reader_option_problems(declared, self.contract["options"],
                                          reads_map_parse=self.contract.get("reads_map_parse", True))
        if problems:
            raise ValueError(f"{self.name}'s contract declares reader_option {declared!r}, but " + "; ".join(problems))
        return declared

    def reader_in(self, options: Optional[Mapping] = None) -> Optional[str]:
        """The map reader a run with these options reads its parse by (W7: a name of
        ``mapnav_toolkit.map_parse.READERS``, the value of the harness's ``reader_option``, else "model"), None for a
        run that reads no parse (``reads_map_parse_in``). The evaluation side places that reader's parse of the level
        (``truth.level_files``, ``inputs.Inputs.level``), so the method and the evaluation side read one reading."""
        if not self.reads_map_parse_in(options):
            return None
        from mapnav_toolkit.map_parse import DEFAULT_READER
        name = self.reader_option
        if name is None:
            return DEFAULT_READER
        default = next(o["values"][0] for o in self.contract["options"] if o["name"] == name)
        return dict(options or {}).get(name, default)

    def eval_reader_in(self, options: Optional[Mapping] = None) -> str:
        """The reader whose parse the evaluation side places for a run with these options: the run's (``reader_in``),
        "model" for a run that reads none (as before the switch)."""
        from mapnav_toolkit.map_parse import DEFAULT_READER
        return self.reader_in(options) or DEFAULT_READER

    def reading_step_in(self, options: Optional[Mapping] = None):
        """The parse step a run with these options reads its map's parse by (round 3, R: the one place it is derived;
        ``map_reader_in`` names it, ``planned_reading`` looks its entry up), None for a run that reads no parse
        (``reads_map_parse_in``): its map reader's (``reader_in``; W7: the model's parse step,
        ``mapnav_toolkit.map_parse.PARSE_STEP``, or the drawn reader's, ``DRAWN_STEP``), the step the harness's own
        map-reading stage derives from the same options (``mapnav_agent.command.map_reading``)."""
        reader = self.reader_in(options)
        if reader is None:
            return None
        from mapnav_toolkit.map_parse import reader_step
        return reader_step(reader)

    def map_free_words(self, options: Optional[Mapping] = None) -> str:
        """Why a map-free run reads no map, in the records' words: the contract's map_free, or the run's option."""
        if self.map_free or self.map_free_option is None:
            return "the harness's contract declares map_free"
        name, value = self.map_free_option
        return f"the run chooses {name}={value}, the harness's map_free_option"

    def inputs_used(self, setting: str, options: Optional[Mapping] = None) -> Dict[str, bool]:
        """What a run of it in ``setting`` with ``options`` (the run's resolved options; None: the defaults) reads,
        from its contract: ``map`` (not map-free, ``map_free_in``; every harness is handed the raw map) and
        ``start_pose`` (setting K, or a labelled oracle row whose channels give the pose or the start pose; never for a
        map-free run, which is handed the start pose in K, as every K harness must take it, and leaves it unread: a
        pose on a map it does not read; owner review pending).
        A run records it in report.json (``inputs_used``), which ``./mapnav compare`` reads."""
        map_free = self.map_free_in(options)
        oracle_row = bool(ORACLE_SETTING.fullmatch(setting))     # a harness's runs in U and K read no channel of its row
        return {"map": not map_free,
                "start_pose": not map_free and (setting == "K" or (
                    oracle_row and bool({"pose", "start_pose"} & set(self.oracle_channels_of(setting)))))}

    @property
    def pending_kinds(self) -> Tuple[str, ...]:
        """A model call is pending while its last event is one of these (the watchdog's)."""
        return tuple(self.contract["pending_kinds"])

    @property
    def roles(self) -> Tuple[Role, ...]:
        """Its roles as its contract declares them (``sees``: every run's, before any option widens it; ``roles_in`` for a run)."""
        return tuple(Role.from_dict(r) for r in self.contract["roles"])

    def roles_in(self, options: Optional[Mapping] = None) -> Tuple[Role, ...]:
        """Its roles as a run with these options declares them (one left out: its default): each role's ``sees`` widened by the
        results of the tools its options add (``option_tools``) and the channels they show (``option_sees``, round 3 T5), by the
        contract's own rule (``mapnav_agent.config.widened_sees``). What the runner checks a run's recorded calls against."""
        import dataclasses
        option_tools, option_sees = self.contract.get("option_tools") or {}, self.contract.get("option_sees") or {}
        return tuple(dataclasses.replace(role, sees=widened_sees(role.sees, option_tools, option_sees, self.contract["options"],
                                                                 options, role.name))
                     for role in self.roles)

    @property
    def options(self) -> Tuple[Option, ...]:
        return tuple(Option.from_dict(o) for o in self.contract["options"])

    def reads_in(self, options: Mapping[str, str]) -> Tuple[str, ...]:
        """The rig's camera data types a run with these options reads (fw-16): its contract's ``reads`` and the data
        types of its ``reads_option``'s value (``mapnav_agent.config.tool_input_reads``) and those its ``option_reads`` names for
        the run's option values (round 3 T5); the plan checks them
        against the rig (``read_problems``)."""
        from mapnav_agent.config import reads_in
        return reads_in(tuple(self.contract.get("reads", ())), self.contract.get("reads_option"), self.options, options,
                        self.contract.get("option_reads") or {})

    def role(self, name: str) -> Role:
        for role in self.roles:
            if role.name == name:
                return role
        raise ValueError(f"{self.name} has no {name} model (its models: {[r.name for r in self.roles]})")

    def models(self, chosen: Optional[Mapping[str, Mapping]] = None) -> Dict[str, dict]:
        """Every role's model, backend (a frontier role's CLI, a decision role's provider) and effort (a frontier
        role's): the defaults, overridden by ``chosen`` {role: {model, backend, effort}} (``Role.resolve``: a model of
        another backend than the one chosen is refused)."""
        chosen = dict(chosen or {})
        roles = self.roles
        for name in chosen:
            self.role(name)
        return {r.name: r.resolve(**dict(chosen.get(r.name) or {})) for r in roles}

    def resolve_options(self, chosen: Optional[Mapping] = None) -> dict:
        """Every option's value: the defaults, or the chosen ones once the harness's own ``describe --check-options``
        accepts them (an unknown option, a value not in its list, a combination the method would refuse: ValueError)."""
        if not chosen:
            return {o.name: o.values[0] for o in self.options}
        return dict(self._ask("describe", "--check-options", json.dumps(dict(chosen), sort_keys=True),
                              what="options"))

    def budget_defaults(self) -> Dict[str, object]:
        """The harness's own budget fields and their defaults (its `budgets` command)."""
        return dict(self._ask("budgets", what="budgets"))

    def check_budgets(self, budgets: Mapping) -> dict:
        """The given budgets, once the harness's own `budgets --check` accepts their names, types and values."""
        if not isinstance(budgets, Mapping):
            raise ValueError("--budgets must be a JSON object")
        unknown = set(budgets) - set(self.budget_defaults())
        if unknown:
            raise ValueError(f"{self.name} has no budget {sorted(unknown)} (its budgets: "
                             f"{sorted(self.budget_defaults())})")
        if budgets:
            self._ask("budgets", "--check", json.dumps(dict(budgets), sort_keys=True), what="budgets")
        return dict(budgets)

    @property
    def caps(self) -> Tuple[str, ...]:
        """The benchmark caps its navigate takes (``--caps``; its describe's ``caps``)."""
        return tuple(self.contract.get("caps") or ())

    @staticmethod
    def method_wall_s(caps: Mapping) -> float:
        """The runner's wall limit: the run's cap max_wall_s plus a margin."""
        return float(caps["max_wall_s"]) + METHOD_WALL_MARGIN_S

    def command(self, c: MethodCall) -> list:
        """The method's command, the same flags for every harness (the toolkit's scheme): the method plug-ins (none:
        no flag), the shared inputs (the map, the request, the success radius) and the ones it takes (the level, the K
        start pose, the seed, the oracle relay's socket, the told robot's card), every role's model (and a CLI role's executable), the model
        timeout, the budgets, the run's caps, every option's flags, and both authorizations."""
        cmd = [c.python, "-m", self.package, "navigate", *[a for module in c.plugins for a in ("--plugin", module)],
               "--map", str(c.map_path), "--request", c.request]
        if c.success_radius_m is not None:
            cmd += ["--success-radius-m", _number(c.success_radius_m)]
        if "level" in self.inputs:
            cmd += ["--level", c.level]
        if "start_pose_map" in self.inputs and (c.start_pose_map is not None or "U" not in self.settings):
            if c.start_pose_map is None:            # a harness of U and K gets it in its K runs only
                raise ValueError(f"{self.name} needs the start pose on the map (setting K)")
            cmd += ["--start-pose-map", json.dumps(c.start_pose_map, separators=(",", ":"))]
        if "seed" in self.inputs:
            if c.seed is None:
                raise ValueError(f"{self.name} needs the run's seed")
            cmd += ["--seed", str(int(c.seed))]
        if "episode" in self.inputs:
            if c.episode is None:
                raise ValueError(f"{self.name} needs the run's public episode identity (its episode id and repeat)")
            cmd += ["--episode-id", str(c.episode["episode_id"]), "--repeat", str(int(c.episode["repeat"]))]
        if "oracle" in self.inputs and (c.oracle_socket is not None or not set(self.settings) & set(SETTINGS)):
            if c.oracle_socket is None:             # a harness that also runs U or K gets it in its oracle row only
                raise ValueError(f"{self.name} needs the oracle relay's socket (a labelled oracle row)")
            cmd += ["--oracle-socket", str(c.oracle_socket)]
            if len(self.oracle_rows) > 1 and set(self.settings) & set(SETTINGS):     # several rows: name the run's
                if c.oracle_row not in self.oracle_rows:
                    raise ValueError(f"{self.name} runs several labelled oracle rows {list(self.oracle_rows)}: the "
                                     f"socket comes with the row it serves, not {c.oracle_row!r}")
                cmd += ["--oracle-row", c.oracle_row]
        if c.robot_card is not None:                 # the told robot's card (reads_card), when it has one
            if not self.reads_card(c.options):
                raise ValueError(f"{self.name} reads no robot card in a run with these options; it was given one")
            cmd += ["--robot-card", str(c.robot_card)]
        cmd += ["--adapter-config", str(c.adapter_path), "--records", str(c.records)]
        for role in self.roles:
            cmd += role.argv(c.models[role.name], c.executables.get(role.name))
        cmd += ["--model-timeout-s", _number(c.model_timeout_s)]
        if c.budgets:
            cmd += ["--budgets", json.dumps(dict(c.budgets), separators=(",", ":"))]
        if c.caps:
            cmd += ["--caps", json.dumps(dict(c.caps), separators=(",", ":"))]
        return cmd + option_flags(self.options, c.options) + ["--execute", "--allow-model-calls"]

    def describe(self) -> dict:
        return {"design": self.name, "summary": self.summary, "folder": str(self.folder),
                "settings": list(self.settings), "inputs": list(self.inputs),
                **({"oracle_channels": ({row: list(c) for row, c in self.oracle_channels.items()}
                                        if isinstance(self.oracle_channels, Mapping) else list(self.oracle_channels))}
                   if self.oracle_channels else {}),
                "map_free": self.map_free,
                **({"localization_free": True} if self.localization_free else {}),
                **({"map_free_option": list(self.map_free_option)} if self.map_free_option else {}),
                **({"blank_map_option": list(self.blank_map_option)} if self.blank_map_option else {}),
                "models": {r.name: {**r.resolve(), "backends": list(r.backends), "flags": f"--{r.stem}-*"}
                           for r in self.roles},
                "options": {o.name: list(o.values) for o in self.options}, "pending_kinds": list(self.pending_kinds),
                "budgets": self.budget_defaults(), "caps": list(self.caps)}


def _found() -> Dict[str, Path]:
    """This checkout's harnesses plus the installed ones (``map2world.harnesses``, ``paths.installed_harness_folders``).
    A refused plug-in raises ValueError (``mapnav_eval.extensions.PluginError`` is one)."""
    from mapnav_eval.extensions import group_of, load
    return harness_folders(installed=load(group_of("harnesses")))


HARNESS_FOLDERS: Dict[str, Path] = _found()     # {name: folder}; two of one name: ValueError at import
DESIGNS_BY_NAME: Dict[str, Design] = {name: Design(name)
                                      for name in sorted(HARNESS_FOLDERS)}


def rediscover() -> None:
    """Find the harnesses again (``paths.harness_folders``) and update HARNESS_FOLDERS and DESIGNS_BY_NAME in place:
    ``./mapnav new-harness`` calls it after writing a harness, so the same process can ask that harness's contract.
    ValueError when two harnesses share a name."""
    found = _found()
    HARNESS_FOLDERS.clear()
    HARNESS_FOLDERS.update(found)
    DESIGNS_BY_NAME.clear()
    DESIGNS_BY_NAME.update({name: Design(name) for name in sorted(found)})


def get(name: str) -> Design:
    if name not in DESIGNS_BY_NAME:
        raise ValueError(f"unknown design {name!r} (designs: {sorted(DESIGNS_BY_NAME)})")
    return DESIGNS_BY_NAME[name]


def decision_models(machine) -> list:
    """The decision-model library (``mapnav_toolkit.decisions.DECISION_MODELS``) as rows for ``./mapnav
    decision-models``: each model, its provider and endpoint, this machine's key file for that provider (its path and
    whether it exists; the key is never read) and the ``<harness>/<role>`` pairs that run it by default."""
    from mapnav_toolkit.decisions import DECISION_MODELS, PROVIDERS
    defaults = {}
    for d in DESIGNS_BY_NAME.values():
        for role, chosen in d.models().items():
            defaults.setdefault(chosen.get("model"), []).append(f"{d.name}/{role}")
    rows = []
    for m in DECISION_MODELS.values():
        key = machine.decision_keys.get(m.provider)
        rows.append({"model": m.id, "provider": m.provider, "endpoint": PROVIDERS[m.provider].endpoint,
                     "key_file": None if key is None else str(key),
                     "key_file_present": None if key is None else Path(key).expanduser().is_file(),
                     "default_for": sorted(defaults.get(m.id, [])), "note": m.note})
    return rows


def default_providers() -> list:
    """The decision-model providers the harnesses' decision roles use by default: the key files a full run with the
    default models needs (``./mapnav machine``)."""
    return sorted({p for d in DESIGNS_BY_NAME.values() for p in providers_used(d.roles, d.models())})


def full_run_needs(design: Design) -> dict:
    """What a full run of one harness with its default models needs of a machine besides Isaac and the method inputs,
    by its contract (``./mapnav machine --harness``; the runner's own check of a run, ``episode.machine_problems``):
    the CLI of each of its frontier roles' backends that runs on one and the key file of each provider its models call
    (none for a harness without a decision role or a backend over an API)."""
    models = design.models()
    return {"backends": cli_backends_used(design.roles, models),
            "providers": sorted(providers_used(design.roles, models))}


def planned_reading(design: "Design", options: Optional[Mapping], map_sha256: str) -> Optional[dict]:
    """The reading a run's method will read (round 3, R; the ladder's ``rung_parse``, owner decision O70):
    {key_id, topology_sha256} of the map's entry in the method's parse cache by the run's reading step
    (``Design.reading_step_in``; ``mapnav_toolkit.map_parse.cached``, the lookup the method's own map-reading stage
    makes, ``read_map``); None for a run that reads none (a harness that reads none, a withheld or blank map, a
    ``parse_free`` value). ValueError when the cache holds no entry of that map or refuses the one it holds: a trip
    never parses, so the method's map-reading stage would refuse it too. The runner plans with it before the run
    (``episode.planned_parse``) and reads the entry again after it (``post_checks.cache_after``)."""
    step = design.reading_step_in(options)
    if step is None:
        return None
    from mapnav_toolkit.map_parse import PARSE_COMMAND, cached
    from mapnav_toolkit.refusal import Refused as CacheRefused
    try:
        found = cached(map_sha256, step=step)
    except CacheRefused as exc:
        raise ValueError(str(exc)) from None
    if found is None:
        raise ValueError(f"{design.name} reads a parse of its map, and the method's parse cache holds none of that map "
                         f"(sha256 {map_sha256[:12]}...): parse it first, with {PARSE_COMMAND}")
    return {"key_id": found.key.id, "topology_sha256": found.topology_sha256}
