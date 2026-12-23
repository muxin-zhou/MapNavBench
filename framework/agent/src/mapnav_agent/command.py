"""The command line every harness keeps, built here from the contract the harness declares once, in its package, as
data (``config.Contract``: the models it calls, its inputs, settings and options, the event kinds that mean a model
call is pending, its budgets and its one-line summary). From it this module builds the parser (``build_parser``) of
three commands:

- ``python -m <harness> navigate ...``: one trip through an already reset harness;
- ``python -m <harness> budgets [--check JSON]``: the budget defaults as JSON, or the budgets that JSON object (or a
  file holding one) resolves to, or a refusal;
- ``python -m <harness> describe [--check-options JSON]``: the contract as JSON (the runner reads it in a process of
  its own, as it reads the budgets), or every option's value once that JSON object's choices (the defaults filled in)
  pass the checks ``navigate`` makes: each value one of its option's, and the harness's own check of the combination
  (``Contract.check_options``); or a refusal.

The flags are the same scheme for every harness:

- shared: --map, --request, --success-radius-m, --adapter-config, --records, --model-timeout-s, --budgets, --caps,
  --execute and --allow-model-calls; the inputs a harness takes: --level, --start-pose-map, --seed (an integer, the run's),
  --robot-card PATH (the told robot's card, ``mapnav.robot_card/1``, for simulation; a hand run may give none),
  --episode-id and --repeat (the run's public episode identity, the input ``episode``: O109),
  --oracle-socket (a labelled oracle row: the evaluation side's relay of its channels; a harness that also runs U or K
  takes it in that row alone, which it names; of several rows beside U and K, --oracle-row names which, O105);
  --plugin MODULE (repeatable: a
  method plug-in, imported before anything else of the trip, ``mapnav_toolkit.method_plugins.import_plugins``); --caps
  JSON: the benchmark caps the trip runs under (``config.Caps``: exactly its four fields, which the runner always
  gives, its walk cap null; without it, a hand run, the run ledger keeps its defaults, ``config.ledger_limits``);
  --success-radius-m METRES: the episode's headline success radius, part of the task (owner decision O33: the runner
  always gives it, its area's headline zone in the scorer config, the one source the scorer uses; a hand run may give
  none, and a harness whose texts state the radius then refuses: no harness option sets it);
- per role, from its stem: --<stem>-backend and --<stem>-model; a CLI role also --<stem>-effort (a backend that takes
  none refuses it, and the runner gives none) and --<stem>-option
  KEY=VALUE (options of its gateway; the runner passes executable=<path>) (``config.Role.resolve``: a CLI role runs
  the framework's default frontier model, ``gateways.DEFAULT_FRONTIER_MODEL``, unless one is given, on a backend of
  ``gateways.BACKENDS``, the one its id names, ``gateways.MODEL_FAMILIES``, or the one given; an API role runs its own
  default decision model unless one is given, at a provider of ``decisions.PROVIDERS``, the one its id names,
  ``decisions.DECISION_FAMILIES``, or the one given; a model of another backend than the one given, a model of no
  family given without its backend and a backend given without a model when the default model runs elsewhere are
  refused);
- per option, its flag (``config.Option.reaches``): the value passed to the flag, a switch flag, or a robot card id
  passed as the file of that card in the repository.

The navigate contract, the same for every harness:

- authorization: nothing moves and no model is called unless both --execute and --allow-model-calls are given and the
  key of every provider the run's models call (``config.providers_used``) and its options call
  (``Contract.option_providers``, a tool that asks a decision model) is set and not empty in that provider's
  environment variable (``decisions.PROVIDERS``: ``DecisionProvider.key_env``); a key's value is never read into a
  record or a message. A harness with no role calls no model: it needs --execute only (it takes --allow-model-calls,
  which authorizes nothing there);
- plug-ins: each --plugin module is imported, in order, before the inputs are checked and before anything of the trip
  loads, so the inputs can name what it registers (a perception model family the adapter configuration's semantics
  name, ``semantic_families``); a module that fails to import is a refusal;
- inputs, all checked before any record: --map and --adapter-config are files (the adapter configuration holds a
  JSON object; no parse of the map is handed to any run: the benchmark serves the map alone, R10 and P24, fw-24, and
  a harness that reads a parse obtains it in its own run, its map-reading stage, ``mapnav_toolkit.map_parse.read_map``
  when ``Contract.reads_map_parse_in`` says the run reads one), --records is
  new or an empty folder, the request is not empty, --model-timeout-s is positive, --level (for a harness that takes
  one) is not empty, --oracle-socket (when given) exists, comes with no --start-pose-map (a run is in one setting) and
  with a run that reads the map (``MAP_INPUTS``: a run that reads none takes no input about it), --budgets is a JSON
  object (or a file holding one) of the harness's budget fields with values of their types (``resolve_budgets``), and
  names no cap when
  --caps is given (a cap has one home: the caps), --caps is a JSON object (or a file holding one) of the four caps, each
  positive, the walk cap positive or null (``resolve_caps``), --success-radius-m (when given) is a positive number,
  every role's model is one its backend runs, every KEY=VALUE option is one, the start pose (for a harness that takes
  one) holds numbers, and the harness's own check accepts its options;
- messages: one line on stderr and never a traceback, ``{"status": "refused", "message": ...}`` for a refusal
  (argument errors included), ``{"status": "error", "type": ..., "message": ...}`` for a setup error and
  ``{"status": "interrupted"}``; after a trip, its summary on stdout;
- exit status (``protocol``): 0 the trip declared arrival, 1 it ended without one, 2 refused or a setup error before
  the trip ran, 130 interrupted.

The configuration's hash (C9): ``preflight`` resolves the method's own configuration from the flags it parsed
(``harness_config.navigate_config``: the setting its inputs imply, every role's model, the model timeout, every budget
field, every option's value) and returns its ``config_sha256``, which the harness puts into trip_start; the runner
compares it with the one config.resolved.json records (a mismatch is a failed method). It is null when the flags
cannot name a config (a card option given a file that is not one of the repository's cards: a hand run).

A harness hands its contract and its ``navigate`` to ``main``; its ``navigate`` checks the inputs with ``preflight``
(which returns them checked, every role's model resolved), reads its own parse of the map if it reads one
(``mapnav_toolkit.map_parse.read_map``: a cache hit, or a refusal before any record) and opens its parts inside
``closed_on_error``; once its records folder is made, a harness that reads a parse writes which one it used there
(``MapParse.write_record``: ``map_parse.json``) and its result names its map reading (``map_reading``).
"""
from __future__ import annotations

import argparse
from contextlib import contextmanager
import dataclasses
import json
import math
import os
from pathlib import Path
import sys
import typing
from typing import Any, Callable, Iterator, Mapping, Sequence

from mapnav_toolkit.contracts import ContractError, strict_json_loads
from mapnav_toolkit.decisions import PROVIDERS
from mapnav_toolkit.method_plugins import import_plugins
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.retired_names import install as refuse_retired_names
from .config import (CAMERAS, CAP_FIELDS, NO_CARD, ORACLE_SETTING, SETTINGS, START_POSE_KEYS, SWITCH, SWITCH_VALUES, VALUE,
                     Caps, Contract, Option, Role, budgets_from, option_flags, providers_used)
from .gateways import CLI_EFFORTS, DEFAULT_MODEL_TIMEOUT_S
from .protocol import EXIT_INTERRUPTED, EXIT_REFUSED, trip_exit


def say(message: Mapping[str, Any], code: int) -> int:
    """One JSON line on stderr; returns the exit status."""
    print(json.dumps(dict(message)), file=sys.stderr)
    return code


class CommandParser(argparse.ArgumentParser):
    """An argument error is a refusal too: one line, exit status 2. A flag is taken only as written (no
    abbreviations: an old or mistyped flag is refused, never read as another one)."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{**kwargs, "allow_abbrev": False})

    def error(self, message: str) -> typing.NoReturn:
        raise SystemExit(say({"status": "refused", "message": f"{self.prog}: {message}"}, EXIT_REFUSED))


def _add_role_flags(parser: argparse.ArgumentParser, role: Role) -> None:
    default = role.resolve()
    parser.add_argument(role.flag("model"), metavar="MODEL",
                        help=f"{role.help}: its model (default {default['model']})")
    parser.add_argument(role.flag("backend"), choices=role.backends,
                        help=f"its {'CLI' if role.cli else 'provider'} (default: the one its model's id names; "
                             f"{default['backend']} for {default['model']})")
    if role.cli:
        parser.add_argument(role.flag("effort"), choices=CLI_EFFORTS, help=f"its effort (default {role.effort})")
        parser.add_argument(role.flag("option"), action="append", default=[], metavar="KEY=VALUE",
                            help="an option of its gateway (VALUE parsed as JSON when it is JSON); repeatable")


def _camera_value(option: Option):
    def check(value: str) -> str:
        if not option.accepts(value):
            raise argparse.ArgumentTypeError(f"{value!r} is not 'all' or a comma-separated list of distinct camera ids")
        return value
    return check


def _add_option_flags(parser: argparse.ArgumentParser, options: Sequence[Option]) -> None:
    for option in options:
        if option.reaches == VALUE:
            parser.add_argument(option.flag, choices=option.values, default=option.values[0], help=option.help)
        elif option.reaches == CAMERAS:
            parser.add_argument(option.flag, dest=option.name, type=_camera_value(option), default=option.values[0],
                                metavar="CAMERAS",
                                help=option.help)
        elif option.reaches == SWITCH:
            parser.add_argument(option.flag, action="store_true", help=option.help)
        else:
            parser.add_argument(option.flag, default=None, metavar="PATH", help=option.help)


def build_parser(contract: Contract, description: str | None = None) -> argparse.ArgumentParser:
    """The harness's parser: navigate (the shared flags, its inputs', its roles' and its options'), budgets, describe."""
    parser = CommandParser(prog=contract.package, description=description,
                           formatter_class=argparse.RawDescriptionHelpFormatter)
    commands = parser.add_subparsers(dest="command", required=True)
    nav = commands.add_parser("navigate", help="run one trip through an already reset harness")
    nav.add_argument("--plugin", action="append", default=[], metavar="MODULE",
                     help="a method plug-in module, imported before anything else (repeatable)")
    nav.add_argument("--map", required=True, help="the human-drawn map image")
    nav.add_argument("--request", required=True, help="the natural-language navigation request")
    nav.add_argument("--success-radius-m", type=float, metavar="METRES",
                     help="the episode's headline success radius (the runner gives it, from the scorer config; "
                          "a hand run may give none)")
    if "level" in contract.inputs:
        nav.add_argument("--level", required=True, help="the map's claimed level (L0-L4)")
    if "start_pose_map" in contract.inputs:            # a harness that also runs U takes it in K runs only
        nav.add_argument("--start-pose-map", required="U" not in contract.settings,
                         help='JSON {"fx", "fy", "heading_map_deg"} (setting K)')
    if "seed" in contract.inputs:
        nav.add_argument("--seed", required=True, type=int, help="the run's seed (an integer): the design's own "
                                                                 "random choices start from it")
    if "episode" in contract.inputs:                   # the run's public episode identity (O109)
        nav.add_argument("--episode-id", required=True, help="the episode's public id (the episode row's public.episode_id)")
        nav.add_argument("--repeat", required=True, type=int, help="the run's repeat index (0 for the first)")
    if "oracle" in contract.inputs:                    # a harness that also runs U or K takes it in its oracle row only
        channels = ({row: list(c) for row, c in contract.oracle_channels.items()}
                    if isinstance(contract.oracle_channels, Mapping) else list(contract.oracle_channels))
        nav.add_argument("--oracle-socket", required=not set(contract.settings) & set(SETTINGS), metavar="PATH",
                         help=f"the evaluation side's relay of the oracle channels {channels} (a labelled oracle row)")
        if len(contract.oracle_rows) > 1 and set(contract.settings) & set(SETTINGS):
            nav.add_argument("--oracle-row", choices=list(contract.oracle_rows), default=None,
                             help="the labelled oracle row this run is, given with --oracle-socket (a harness of "
                                  "several rows beside U and K)")
    if "robot_card" in contract.inputs:                # the runner always gives it; a hand run may give none
        nav.add_argument("--robot-card", metavar="PATH", help="the robot card of the robot the method is told it has "
                                                              "(mapnav.robot_card/1; the runner gives the told robot's)")
    nav.add_argument("--adapter-config", required=True, help="JSON: harness socket, geometry, semantics, capability")
    nav.add_argument("--records", required=True, help="the trip directory (must be new or empty)")
    for role in contract.roles:
        _add_role_flags(nav, role)
    nav.add_argument("--model-timeout-s", type=float, default=DEFAULT_MODEL_TIMEOUT_S,
                     help="time limit of one model call, in seconds")
    nav.add_argument("--budgets", help="JSON object (or a file holding one) overriding the design's budget fields")
    nav.add_argument("--caps", metavar="JSON",
                     help=f"JSON object (or a file holding one): the benchmark caps {list(CAP_FIELDS)} the trip runs "
                          "under, the walk cap a number or null (the evaluation side's alone: the runner gives them, "
                          "its walk cap null; without it the run ledger keeps its defaults)")
    _add_option_flags(nav, contract.options)
    nav.add_argument("--execute", action="store_true", help="authorize motion in the harness")
    nav.add_argument("--allow-model-calls", action="store_true", help="authorize the design's model calls")
    budgets = commands.add_parser("budgets", help="print the budget defaults as JSON")
    budgets.add_argument("--check", metavar="JSON",
                         help="print the budgets this JSON object (or a file holding one) resolves to, or refuse it")
    describe = commands.add_parser("describe", help="print the command contract as JSON")
    describe.add_argument("--check-options", metavar="JSON",
                          help="print every option's value once this JSON object's choices pass navigate's checks, "
                               "or refuse them")
    return parser




def read_json_object(text: str, flag: str) -> dict:
    """A JSON object given as text or as a file holding it (a string that names no file is read as JSON)."""
    try:
        value = strict_json_loads(Path(text).read_text(encoding="utf-8") if os.path.isfile(text) else text)
    except (OSError, ContractError) as exc:
        raise Refused(f"{flag} is not a JSON object: {exc}")
    if not isinstance(value, dict):
        raise Refused(f"{flag} must be a JSON object")
    return value


def resolve_budgets(budgets_class: type, text: str | None, *, flag: str = "--budgets") -> Any:
    """The budgets a --budgets value resolves to."""
    return budgets_from(budgets_class, read_json_object(text, flag) if text else {})


def resolve_caps(text: str | None) -> Caps | None:
    """The benchmark caps a --caps value gives (``config.Caps``), or None without one (a hand run)."""
    return None if text is None else Caps.from_mapping(read_json_object(text, "--caps"))


def parse_options(items: Sequence[str], flag: str) -> dict:
    """KEY=VALUE options (VALUE parsed as JSON when it is JSON, else kept as text)."""
    out = {}
    for item in items:
        key, sep, value = item.partition("=")
        if not sep or not key:
            raise Refused(f"{flag} {item!r} is not KEY=VALUE")
        try:
            out[key] = json.loads(value)
        except ValueError:
            out[key] = value
    return out


def read_start_pose(text: str) -> dict:
    """The start pose on the map (setting K): a JSON object whose fx, fy and heading_map_deg are numbers, never
    booleans."""
    try:
        pose = strict_json_loads(text)
    except ContractError as exc:
        raise Refused(f"--start-pose-map is not JSON: {exc}")
    numbers = isinstance(pose, dict) and all(
        isinstance(pose.get(k), (int, float)) and not isinstance(pose.get(k), bool) for k in START_POSE_KEYS)
    if not numbers:
        raise Refused("--start-pose-map needs numeric fx, fy and heading_map_deg")
    return pose


def resolve_roles(contract: Contract, args: argparse.Namespace) -> dict:
    """{role name: the model it runs} from the role flags (``Role.resolve``); Refused for a model it cannot run."""
    out = {}
    for role in contract.roles:
        dest = role.stem.replace("-", "_")
        try:
            out[role.name] = role.resolve(getattr(args, f"{dest}_model"), getattr(args, f"{dest}_backend", None),
                                          getattr(args, f"{dest}_effort", None))
        except ValueError as exc:
            raise Refused(f"{role.flag('model')}: {exc}") from None
    return out


def navigate_setting(contract: Contract, args: argparse.Namespace) -> str | None:
    """The setting a navigate command runs in, from its contract and inputs: its one setting; a harness's one labelled
    oracle row exactly when its socket is given, or, of several rows beside U and K, the row ``--oracle-row`` names with
    the socket; else its one other setting, or (of U and K) K exactly when the start pose on the map is given; None when
    the inputs cannot tell."""
    if len(contract.settings) == 1:
        return contract.settings[0]
    oracle = [s for s in contract.settings if ORACLE_SETTING.fullmatch(s)]
    if getattr(args, "oracle_socket", None) is not None:
        if len(oracle) == 1:
            return oracle[0]
        row = getattr(args, "oracle_row", None)
        if row in oracle:
            return row
    others = [s for s in contract.settings if s not in oracle]
    if len(others) == 1:
        return others[0]
    if set(others) == {"U", "K"}:
        return "K" if getattr(args, "start_pose_map", None) is not None else "U"
    return None


def option_values(contract: Contract, args: argparse.Namespace) -> dict | None:
    """Every option's value as the runner named it (``--option NAME=VALUE``), read back from the flags: a value, a
    switch ("yes" when its flag is given) or a card (the id of the repository card whose file was given; NO_CARD for
    none). None when a card file is not one of the repository's cards (a hand run)."""
    out = {}
    for option in contract.options:
        if option.reaches == CAMERAS:          # parsed under its name (_add_option_flags): "all" or a list of ids
            out[option.name] = getattr(args, option.name)
            continue
        given = getattr(args, option.flag.lstrip("-").replace("-", "_"))
        if option.reaches == VALUE:
            out[option.name] = given
        elif option.reaches == SWITCH:
            out[option.name] = SWITCH_VALUES[1] if given else SWITCH_VALUES[0]
        elif given is None:
            out[option.name] = NO_CARD
        else:
            from mapnav_toolkit.robot_card import card_path
            path = Path(given).resolve()
            ids = [i for i in option.allowed() if i != NO_CARD and Path(card_path(i)).resolve() == path]
            if len(ids) != 1:
                return None
            out[option.name] = ids[0]
    return out


def read_robot_card(path: str) -> Any:
    """The told robot's card (``mapnav_toolkit.robot_card.RobotCard``), refused when it does not load or is not for
    simulation (every run here is one)."""
    from mapnav_toolkit.robot_card import CardError, load_card
    try:
        card = load_card(path)
    except (OSError, CardError) as exc:
        raise Refused(f"--robot-card {path}: {exc}") from None
    if "simulation" not in card.environments:
        raise Refused(f"--robot-card {path}: card {card.id} is not for simulation (its environments: "
                      f"{list(card.environments)})")
    return card


def method_config_sha256(contract: Contract, args: argparse.Namespace, models: Mapping, budgets: Any) -> str | None:
    """The config_sha256 of the method's own resolved configuration (module text), or None when its flags cannot
    name one."""
    from . import harness_config as hc
    setting, options = navigate_setting(contract, args), option_values(contract, args)
    if setting is None or options is None:
        return None
    described = contract.describe()
    defaults = dataclasses.asdict(contract.budgets_class())
    try:
        config = hc.navigate_config(described, defaults, setting=setting, models=models,
                                    model_timeout_s=args.model_timeout_s, budget_values=dataclasses.asdict(budgets),
                                    options=options)
    except hc.ConfigError as exc:
        raise Refused(f"the flags do not make a configuration of {contract.package}: {exc}") from None
    return hc.config_sha256(config)


def map_reading(args: argparse.Namespace, contract: Contract):
    """The run's map-reading stage (P24, fw-24), which a harness that reads a parse calls in its own ``navigate``,
    after ``preflight`` and before any record: ``mapnav_toolkit.map_parse.read_map`` of ``--map`` when the run reads a
    parse (``Contract.reads_map_parse_in`` of its options: a cache hit at no new cost, else ``Refused``, never a model
    call), by the step of the run's map reader (``Contract.reading_step_in``: the model's parse step, or the drawn
    reader's, W7), else ``map_parse.no_reading()`` (reader "none"). Returns the ``map_parse.MapReading``."""
    from mapnav_toolkit.map_parse import no_reading, read_map
    step = contract.reading_step_in(option_values(contract, args) or {})      # its reader (W7): the model's or drawn
    if step is not None:
        return read_map(args.map, step=step)
    return no_reading()


def preflight(args: argparse.Namespace, contract: Contract) -> dict:
    """The refusals every harness makes, before any record, model call or motion. Returns {request (stripped),
    records (a Path), adapter_config (a dict), budgets (the harness's budgets), caps (``config.Caps``, None without
    --caps), models ({role: {model, backend, effort (a CLI role)}}), role_options ({CLI role: its gateway options}),
    config_sha256 (the method's own,
    ``method_config_sha256``), success_radius_m (None without one: a hand run), start_pose_map, seed, robot_card (the
    told robot's card, None for a hand run that gives none) and oracle_socket
    (a harness taking it; oracle_socket None: a run of a harness that also runs U or K outside its oracle row)}, and what
    the harness's own
    option check returns. A harness with no role needs no
    --allow-model-calls: it calls no model."""
    if not args.execute:
        raise Refused("motion is disabled; pass --execute for an authorized run")
    if contract.roles and not args.allow_model_calls:
        raise Refused("model calls are disabled; pass --allow-model-calls")
    models = resolve_roles(contract, args)
    options = {option.name: getattr(args, option.name, None) for option in contract.options}
    from .pictures import tile_rule_problem
    for role, chosen in models.items():               # one map size for every seat (P24, fw-24): no tile-rule model
        problem = tile_rule_problem((chosen or {}).get("model"))
        if problem:
            raise Refused(f"role {role}: {problem}")
    for provider in dict.fromkeys([*providers_used(contract.roles, models), *contract.providers_in(options)]):
        variable = PROVIDERS[provider].key_env
        if not os.environ.get(variable):
            raise Refused(f"the {provider} key's environment variable {variable} is unset or empty")
    for flag, path in (("--map", args.map), ("--adapter-config", args.adapter_config)):
        if not Path(path).is_file():
            raise Refused(f"{flag} {path} is not a file")
    records = Path(args.records)
    if records.exists() and (not records.is_dir() or any(records.iterdir())):
        raise Refused(f"--records {records} is not empty; a trip never reuses a record directory")
    if not args.request.strip():
        raise Refused("the navigation request is empty")
    if "level" in contract.inputs and not args.level.strip():
        raise Refused("--level is empty")
    oracle_socket = getattr(args, "oracle_socket", None)
    oracle_row = getattr(args, "oracle_row", None)
    if oracle_row is not None and oracle_socket is None:
        raise Refused("--oracle-row comes with --oracle-socket: it names which labelled oracle row the relay serves")
    if oracle_socket is not None and len(contract.oracle_rows) > 1 and set(contract.settings) & set(SETTINGS) \
            and oracle_row is None:
        raise Refused(f"--oracle-socket comes with --oracle-row in a harness of several labelled oracle rows "
                      f"{list(contract.oracle_rows)}: the socket alone does not name the row")
    if oracle_socket is not None:
        if not Path(oracle_socket).exists():
            raise Refused(f"--oracle-socket {oracle_socket} does not exist (the evaluation side's oracle relay)")
        if getattr(args, "start_pose_map", None) is not None:
            raise Refused("--oracle-socket comes with no --start-pose-map: a labelled oracle row is a setting of its own")
        if contract.map_free_in(option_values(contract, args) or {}):
            raise Refused("--oracle-socket comes with a run that reads the map: a run that reads none takes no oracle "
                          "input, which hands truth about the map")
    if not args.model_timeout_s > 0:
        raise Refused("--model-timeout-s must be positive")
    caps = resolve_caps(args.caps)
    radius = args.success_radius_m
    if radius is not None and not (math.isfinite(radius) and radius > 0):
        raise Refused(f"--success-radius-m must be a positive number, not {radius:g}")
    budgets = resolve_budgets(contract.budgets_class, args.budgets)
    if caps is not None and args.budgets:
        named = sorted(set(read_json_object(args.budgets, "--budgets")) & set(CAP_FIELDS))
        if named:
            raise Refused(f"--budgets names the caps {named}: under --caps a cap is given there only")
    checked = {"request": args.request.strip(), "records": records,
               "adapter_config": read_json_object(args.adapter_config, "--adapter-config"),
               "budgets": budgets, "caps": caps, "success_radius_m": radius,
               "models": models, "config_sha256": method_config_sha256(contract, args, models, budgets),
               "role_options": {role.name: parse_options(getattr(args, f"{role.stem.replace('-', '_')}_option"),
                                                         role.flag("option"))
                                for role in contract.roles if role.cli}}
    if "start_pose_map" in contract.inputs:            # None: a run in setting U of a harness that runs U and K
        checked["start_pose_map"] = None if args.start_pose_map is None else read_start_pose(args.start_pose_map)
    if "seed" in contract.inputs:
        checked["seed"] = args.seed
    if "episode" in contract.inputs:
        if not args.episode_id.strip() or args.episode_id != args.episode_id.strip():
            raise Refused(f"--episode-id is the episode's public id, not {args.episode_id!r}")
        if args.repeat < 0:
            raise Refused(f"--repeat is a whole number from 0, not {args.repeat}")
        checked["episode"] = {"episode_id": args.episode_id, "repeat": args.repeat}
    if "oracle" in contract.inputs:
        checked["oracle_socket"] = oracle_socket
    if "robot_card" in contract.inputs:
        checked["robot_card"] = None if args.robot_card is None else read_robot_card(args.robot_card)
    if contract.check_options is not None:
        checked.update(contract.check_options(args))
    return checked


def check_options(contract: Contract, chosen: Mapping[str, Any]) -> dict:
    """Every option's value: the chosen ones over the defaults, once each is one of its option's values and the
    harness's own check accepts the combination (through the flags the values give, as navigate gets them)."""
    names = [o.name for o in contract.options]
    unknown = sorted(set(chosen) - set(names))
    if unknown:
        raise Refused(f"unknown options {unknown} (its options: {names})")
    resolved = {}
    for option in contract.options:
        allowed = option.allowed()
        value = chosen.get(option.name, allowed[0])
        if not option.accepts(value):
            raise Refused(f"option {option.name}: {value!r} is not one of {list(allowed)}"
                          + (" or a comma-separated list of distinct camera ids" if option.reaches == CAMERAS else ""))
        resolved[option.name] = value
    if contract.check_options is not None:
        parser = CommandParser(prog=f"{contract.package} options", add_help=False)
        _add_option_flags(parser, contract.options)
        try:
            contract.check_options(parser.parse_args(option_flags(contract.options, resolved)))
        except Refused as exc:
            raise Refused(f"{exc} (options {json.dumps(resolved, sort_keys=True)})") from None
    return resolved


@contextmanager
def closed_on_error() -> Iterator[list]:
    """Collects the parts a harness opens for a trip (gateways, clients, the executor); when opening one fails, closes
    the ones already open (their own close errors are dropped: the setup error is the one reported) and re-raises."""
    opened: list = []
    try:
        yield opened
    except BaseException:
        for part in reversed(opened):
            closer = getattr(part, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception:  # noqa: BLE001
                    pass
        raise


def budgets_command(budgets_class: type, check: str | None) -> int:
    try:
        budgets = budgets_class() if check is None else resolve_budgets(budgets_class, check, flag="--check")
    except Refused as exc:
        return say({"status": "refused", "message": str(exc)}, EXIT_REFUSED)
    print(json.dumps(dataclasses.asdict(budgets), indent=2))
    return 0


def describe_command(contract: Contract, check: str | None) -> int:
    try:
        out = (contract.describe() if check is None else
               check_options(contract, read_json_object(check, "--check-options")))
    except (Refused, ValueError) as exc:          # ValueError: a prompt set or skill library it names is not there
        return say({"status": "refused", "message": str(exc)}, EXIT_REFUSED)
    print(json.dumps(out, indent=2))
    return 0


def main(argv: Sequence[str] | None, contract: Contract, *, navigate: Callable[[argparse.Namespace], Mapping[str, Any]],
         summary_keys: Sequence[str], description: str | None = None) -> int:
    """Run the harness's command; every failure before the trip ran is one line on stderr (see the module text). A
    retired package name is refused at import in its process (``retired_names.install``)."""
    try:
        refuse_retired_names()
    except ImportError as exc:
        return say({"status": "refused", "message": str(exc)}, EXIT_REFUSED)
    args = build_parser(contract, description).parse_args(argv)
    if args.command == "budgets":
        return budgets_command(contract.budgets_class, args.check)
    if args.command == "describe":
        return describe_command(contract, args.check_options)
    try:                                # before anything of the trip loads: its inputs may name what one registers
        import_plugins(args.plugin)
    except Refused as exc:
        return say({"status": "refused", "message": f"--plugin {exc}"}, EXIT_REFUSED)
    try:
        result = navigate(args)
    except Refused as exc:
        return say({"status": "refused", "message": str(exc)}, EXIT_REFUSED)
    except KeyboardInterrupt:
        return say({"status": "interrupted"}, EXIT_INTERRUPTED)
    except Exception as exc:  # noqa: BLE001 - a setup error (topology, gateway, client or executor construction)
        return say({"status": "error", "type": type(exc).__name__, "message": str(exc)}, EXIT_REFUSED)
    print(json.dumps({k: result.get(k) for k in summary_keys}, indent=2))
    return trip_exit(result)
