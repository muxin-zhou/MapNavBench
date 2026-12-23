"""One mip_nav trip: the world goes up behind MIP's env seam, and MIP's own code runs the model (mip_code/, the repository at its pinned
commit: mip_code/UPSTREAM.md).

    model -> CLI -> MIP's bridge -> observe / step (mip_code/mip/tools/map2world) -> Map2WorldEnv (env.py) -> point controller -> simulator

The trip makes its first capture, for the facts its words state; picks the cell (an experiment of MIP's: mip_code/mip/configs/experiments)
and the briefing's variant; serves the env on this thread; launches ``python runner.py <cell> harness=<seat> ...`` in MIP's interpreter;
and when MIP's run has ended it writes the benchmark's result. The env's verbs do the rest (env.py). Method side only: nothing here reads
truth but a labelled oracle row's channels, read through the evaluation side's relay: the oracle level's ``pose``, or the start and its
route row's ``start_pose`` and ``route``, both once at the start (O105).

Records: ``events.jsonl``, ``looks/``, ``inputs/`` (the map as sent; under ``inputs/tools/``, what the run's type of input hands an outside
tool beyond the pictures), ``navigator/calls/NNNN/``, ``result.json``, scored as any run's; on the Claude seat ``navigator/client_text.json``,
what its client added on the trip (``client_text.record``); MIP's own run, the CLI's session record and the runner's log go under ``mip/``.
"""
from __future__ import annotations

import contextlib
import errno
from dataclasses import asdict, dataclass
from functools import cached_property
from http.server import HTTPServer
import json
import os
from pathlib import Path
import re
import shutil
import signal
import socket
import subprocess
import sys
import tempfile
import threading
import time
from typing import Any, Callable, Mapping, Sequence
import uuid

from mapnav_agent.actions import ActionTools, ToolCalls
from mapnav_agent.config import DEFAULT_TOOL_INPUT, START_POSE_KEYS, tool_input_option
from mapnav_agent.events import EventLog, trip_end_error, trip_start_data, usage_by_role
from mapnav_agent.gateways.codex_cli import DISABLED_FEATURES as CODEX_DISABLED, SETTINGS as CODEX_SETTINGS
from mapnav_agent.loop import TRIP_ENDINGS, TripEnd, execute, trip_ending, write_result
from mapnav_agent.memory import Rig, rig_of
from mapnav_agent.pictures import map_picture, start_arrow_problem
from mapnav_agent.prompt_text import count_noun, directions_words, number, start_pose_words
from mapnav_agent.protocol import (CLIENT_TEXT_MISSING, CLIENT_TEXT_PIN, GATEWAY_ERROR, USAGE_SOURCE, USAGE_SOURCE_MISSING)
from mapnav_agent import tools as agent_tools
from mapnav_agent.tools import HARNESS, LOCALIZE, OPEN_DOOR, observe_parts, offered_step_actions, step_parts
from mapnav_eval.root import resource
from mapnav_toolkit.decisions import PROVIDERS
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.runtime import BudgetLimits

from . import __version__
from . import client_text
from .env import ASK_WHERE_ROW, CLAUDE_SEAT, ROLE, STAGE, TOKENS, Map2WorldEnv, actions_for
from .trip_go_to import GO_TO_VALUES
from .trip_arrival_mark import ARRIVAL_MARK_VALUES
from .route_form import (ROUTE_FORM_VALUES, route_form_record, route_form_refusal, route_form_system,
                         route_line as told_route_line_of)
from .trip_odometry import ODOMETRY_VALUES

HARNESS_NAME = "mip_nav"
ORACLE_POSE = "oracle-pose"                     # the labelled oracle level: told its position on the map (O75)
# The labelled row told its start and its route at the start (O105): setting K's picture and words, the start read from the relay
# (setting K's pinned pose, never a second reading of it), and the route on the map from the start to the goal, in the briefing's words.
ORACLE_START_ROUTE = "oracle-start-route"
# The labelled row whose robot may ask a person where it is (W6, the clean round): setting U's picture and words, and the tool ask_where
# (option ask_where, 1 or more questions), each answer one read of the relay's pose (the oracle level's, O102), and nothing else told.
ORACLE_ASK_WHERE = ASK_WHERE_ROW
ORACLE_ROWS = (ORACLE_POSE, ORACLE_START_ROUTE, ORACLE_ASK_WHERE)
# The option ask_where (W6): the questions the robot may ask in the row oracle-ask-where; 0 (the default): the tool is not offered.
ASK_WHERE_VALUES = ("0", "1", "2", "3")
ASK_WHERE_NEEDS_ROW = ("ask_where {questions} offers the tool ask_where, whose answers are read from the relay's pose: it runs in "
                       "the labelled oracle row oracle-ask-where alone (give --setting oracle-ask-where), not in setting {setting}")
ASK_WHERE_ROW_NEEDS_QUESTIONS = ("the labelled oracle row oracle-ask-where is the row whose robot may ask where it is: give "
                                 "--ask-where 1 (or more), not 0")
ASK_WHERE_NEEDS_SHOWN = ("ask_where {questions} answers with a place on the map picture: it needs map_condition shown (a blank picture "
                         "has no place to point at, and a withheld map no picture), not {map_condition}")
SESSION_ENDED = "session_ended"                 # the model ended its session without declaring arrival
MIP_CODE = resource("mip_nav", "mip_code")
EXPERIMENTS = MIP_CODE / "mip" / "configs" / "experiments"
DEFAULT_CELL = "map2world_minimal"
TOKENS_SCRIPT = "mip.tools.map2world.tokens"    # the tokens a cell's outside tools are passed, the cell as MIP composes it
COMPOSE_TIMEOUT_S = 120
PYTHON_ENV = "MAPNAV_MIP_PYTHON"                # MIP's interpreter, for a hand run; a run of the runner's reaches the default
# What MIP's processes never get of the harness's environment: Python's search paths, and every decision-model provider's key. A tool that
# asks a decision model (Jev's, O85) runs on the harness's side, so MIP's runner, its bridge and the model's CLI hold no key.
# And the Claude CLI's config folder: CLAUDE_CONFIG_DIR would move the CLI's session file away from ~/.claude, where MIP's recorder reads each
# call's usage (mip/tools/map2world/recorder.py) and the trip its client's text (client_text.session_file), and the picture line's path
# off the pinned one (client_text.PICTURE_LINE).
KEPT_OUT = ("PYTHONPATH", "PYTHONHOME", "CLAUDE_CONFIG_DIR", *sorted(provider.key_env for provider in PROVIDERS.values()))
DEFAULT_PYTHON = "~/.local/share/mapnav/mip/bin/python"
# The CLIs' working folders: the Claude CLI tells its model its working folder and, after every picture, a file under a folder named
# from it (client_text.PICTURE_LINE), so the name says nothing of the study (it was "mapnav_cli" before the clean round, W4). The folder
# above it is the temp folder the runner hands the method (TMPDIR), told to the model as well: a run names it so that it says nothing.
# The neutral name: decided by the lead of the repair.
WORK_ROOT = Path(tempfile.gettempdir()) / "cli_work"
FREE_CELLS = "map2world_free"                  # the cells that run MIP's scripted endpoint (``api: fake``): no model, no tokens
SEATS = {"claude": CLAUDE_SEAT, "codex": "codex"}      # a backend's seat of MIP's; any other's is mini
CLI_PATHS = ("cc", "codex")                     # the seats that run a CLI the machine profile can name
# What the Claude CLI needs for tools over MCP: every tool listed up front, and the map's text and pictures whole. And no compaction, its own or
# reactive: it would take the pictures out of the model's memory past what the record shows, and session_percent ends the trip first (O39).
# Its session history stays on (no CLAUDE_CODE_SKIP_PROMPT_HISTORY): the session file it writes is where MIP's recorder reads each call's
# usage (mip/tools/map2world/recorder.py) and where the trip reads what the client added (client_text.record). Without it every call's
# usage would be the stream's start-of-message figure, too low, and a stopped session would settle with none; a trip that finds no session
# file takes its usage as unknown (``MipNavTrip.run``: result.json usage_source "missing", the ledger's usage unknown).
# tests/test_usage_source.py holds the variable unset.
CLI_ENVIRONMENT = {"ENABLE_TOOL_SEARCH": "false", "MCP_CONNECTION_NONBLOCKING": "false", "MAX_MCP_OUTPUT_TOKENS": "100000000",
                   "DISABLE_COMPACT": "1", "DISABLE_AUTO_COMPACT": "1"}
# Whether MIP's runner hands the CLI the run's cost cap as a money limit of its own (MIP's task.max_budget_usd): off since the clean round
# (W4). Given one, the Claude CLI tells the model its budget in its environment message ("USD budget: $0/$5; $5 remaining") and after
# every tool result ("USD budget: $0.018/$5; $4.982 remaining"); the Codex CLI has no such limit and tells nothing, so the two models
# were told different things. Off, the run's ledger alone holds the cost cap, for both seats alike, as it holds every other cap: it charges
# each call and checks at each call's start and reply (env.Map2WorldEnv._begin_call, _reply; tests/test_caps_both_seats.py). On (a test
# that makes such a session, tests/test_client_record.py), the trip also judges its client's record against that budget (_client_text).
# Off (no CLI money limit; the ledger alone holds the cap): decided by the lead of the repair.
CLI_MONEY_LIMIT = False
def usage_source(seat: str, *, calls: int, kept: int, seen: bool, read: bool = True) -> str | None:
    """Where a trip's usage came from (result.json ``usage_source``, ``mapnav_agent.protocol.USAGE_SOURCE``): on the Claude seat, for a trip
    that made model calls, ``CLI_SESSION`` when the CLI's session file was seen at a reply (``env.Map2WorldEnv.session_seen``), kept, and
    read on to the end (``read``: the env's reader did not fail, ``env.Map2WorldEnv.usage_reader_failed``); ``USAGE_SOURCE_MISSING`` when
    any is not so; None for a trip that made no model call and for every other seat."""
    if seat != CLAUDE_SEAT or not calls:
        return None
    return CLI_SESSION if kept and seen and read else USAGE_SOURCE_MISSING


CLI_SESSION = "cli_session"                     # the Claude seat's usage source: the CLI's session file (result.json usage_source)
# A usage row's fields that are unknown when that file was not there (env.Map2WorldEnv._look_for_session)
UNKNOWN_WITHOUT_SESSION = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "context_tokens", "cost_usd",
                           "cost_source")
CODEX_SEAT = "mip.harnesses.codex_closed.ClosedCodexAdapter"
CODEX_TOOL_TIMEOUT_S = 7200                     # the CLI's 60 s would answer a long walk's call with a timeout, the walk still going
CODEX_STARTUP_TIMEOUT_S = 60                    # and its 10 s may be short of the bridge's start on a busy machine
CODEX_NO_COMPACTION = 1_000_000_000             # its own compaction's limit, past any session: session_percent ends the trip first (O39)
FINISH_GRACE_S = 300.0                          # after a declared arrival: the model's last reply, which MIP's session ends with and tells its totals
STOP_GRACE_S = 30.0                             # after its session stopped: what MIP's runner has to do
# The endpoint server's listening socket waits this long in an accept: a connection its poll reported may be gone at the accept. A blocking
# accept then held the trip after MIP's runner had ended, until the runner's watchdog or wall limit sent SIGINT: the trip ended `interrupted`,
# its own ending lost, the run WATCHDOG_STALL (or WALL_TIMEOUT). A trip started by hand held until it was stopped.
ACCEPT_TIMEOUT_S = 1.0


LOCALIZER_CELLS = ("map2world_loc_vo", "map2world_loc_vo_mvl")
# Stage 2 Phase 3's localizer cells' words (observe's targets vo, vo_anchor, map_match: the goldens map2world_loc_vo.json and
# map2world_loc_vo_mvl.json at the sha256s O108 names), approved for test rows on 8 Dec 2026 (O108, MAINTAINING 9.3, 4.28); while the
# switch is off, a localizer cell is refused before any trip or connection.
LOCALIZER_WORDS_APPROVED = True


def aside_told(cell: str | None) -> bool:
    """Whether a trip of ``cell`` is told where a walk ended beside its straight line (clean round W4: step's clause and a walk's
    ``aside_m``, ``mapnav_agent.tools.ASIDE_*``, sent while ``ASIDE_WORDS_ON``): every cell but the localizer cells, whose words are
    the goldens O108 approved by their sha256."""
    return cell not in LOCALIZER_CELLS


def localizer_refusal(cell: str) -> None:
    if cell in LOCALIZER_CELLS and not LOCALIZER_WORDS_APPROVED:
        raise Refused("Phase-3 localizer words are DRAFT while trip.LOCALIZER_WORDS_APPROVED is off (MAINTAINING 9.3, 4.28); "
                      "owner approval is required before runs")


def cells() -> tuple[str, ...]:
    """The experiments a run can name, the default first: one file each, MIP's way (a tool attached is a cell)."""
    return (DEFAULT_CELL, *sorted(p.stem for p in EXPERIMENTS.glob("map2world*.yaml") if p.stem != DEFAULT_CELL))


# What every MIP process is given so that no price comes from the network (decided by the lead of the repair):
# the path of the one pinned price table,
# the framework's (``mapnav_agent.seats.prices``: models.json), which our recorder prices MIP's calls by (``mip.tools.map2world.prices``
# reads it, never litellm's; MIP's own pricing stays as pinned) as the run ledger's money cap and the study's money limit do; and
# litellm's switch that keeps its own price map local (MIP's modules import litellm, which would otherwise download its map at
# import). tests/test_prices_pinned.py holds both.
PRICE_TABLE_ENV = "MIP_PRICE_TABLE"


def price_environment() -> dict[str, str]:
    """The two variables above, the table's path as this checkout's framework holds it."""
    from importlib import resources
    return {PRICE_TABLE_ENV: str(resources.files("mapnav_agent.seats").joinpath("models.json")),
            "LITELLM_LOCAL_MODEL_COST_MAP": "True"}


def mip_environment() -> dict[str, str]:
    """A MIP process's environment: the harness's own but KEPT_OUT, no bytecode written, and the pinned prices."""
    return {**{k: v for k, v in os.environ.items() if k not in KEPT_OUT}, "PYTHONDONTWRITEBYTECODE": "1", **price_environment()}


def cell_tokens(cell: str) -> list[str]:
    """The tokens a cell's outside tools are passed, the cell as MIP composes it, in MIP's interpreter (``mip.tools.map2world.tokens``).
    Refused when MIP cannot compose the cell."""
    env = mip_environment()
    try:
        done = subprocess.run([mip_python(), "-m", TOKENS_SCRIPT, cell], cwd=MIP_CODE, env=env, capture_output=True, text=True,
                              timeout=COMPOSE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise Refused(f"cell {cell}: MIP did not compose it in {COMPOSE_TIMEOUT_S} s") from None
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        why = (done.stderr.strip().splitlines() or ["no answer"])[-1]
        raise Refused(f"cell {cell}: MIP cannot compose it ({why})")
    return list(json.loads(lines[-1]))


def reads_of(cell: str, tokens: Sequence[str]) -> tuple[str, ...]:
    """The data kinds (the rig's data types, ``config.tool_input_reads``) of the tokens a cell's rows pass (``env.TOKENS``); refused for a token no verb serves."""
    unknown = sorted(token for token in tokens if token not in TOKENS)
    if unknown:
        raise Refused(f"cell {cell} passes {unknown}, which no verb serves (the tokens a row may pass: {sorted(TOKENS)})")
    return tuple(sorted({kind for token in tokens for kind in TOKENS[token]}))


def cell_reads(cell: str) -> tuple[str, ...]:
    """The data kinds a cell's outside tools read: those of the tokens their rows pass, the cell as MIP composes it. The default cell
    attaches no tool and reads nothing (tests/test_tool_input.py holds it to that), so it is not composed: a run of it needs no second
    interpreter before its trip."""
    return () if cell == DEFAULT_CELL else reads_of(cell, cell_tokens(cell))


def mip_python() -> str:
    """MIP's interpreter (mip_code/requirements.txt with overrides.txt): ``MAPNAV_MIP_PYTHON``, else the default outside any checkout. Refused when it is
    not there."""
    path = os.path.expanduser(os.environ.get(PYTHON_ENV) or DEFAULT_PYTHON)
    if not Path(path).exists():
        raise Refused(f"MIP's interpreter {path} is not there: make it as harnesses/ours/mip_nav/README.md says")
    return path


# The least Claude Code CLI the cc seat must run for a model (the contract's ``seat_client_minimums``; the runner refuses a full run on an
# older one, SEAT_CLIENT_TOO_OLD). Source: the API's own answer to the first paid mip_nav trip, 10 Nov 2026, on the CLI then bundled in
# MIP's pinned SDK (claude-agent-sdk 0.2.110, CLI 2.1.191): "400 Claude Code 2.1.191 does not support this model; version 2.1.280 or newer
# is required" for claude-opus-5-5 (runs/mip_nav/area_C-L2-dev-0029-r0-20261110T105907Z). A model not listed has no known minimum.
CC_CLIENT_MINIMUMS = {"claude-opus-5-5": "2.1.280"}
# The Agent SDK mip_nav pins over MIP's own (harnesses/ours/mip_nav/overrides.txt, which setup.sh applies) and the Claude Code CLI it
# bundles: claude-agent-sdk 0.2.180's _cli_version.py and its _bundled/claude --version both answer 2.1.321 (read 10 Nov 2026).
# tests hold the overrides' pin to the first and the second to every CC_CLIENT_MINIMUMS, so a pin moved back fails offline.
CC_SDK_PIN = ("0.2.180", "2.1.321")
# The Claude Code CLI MIP's cc seat is pinned to, the one its wire was read on (client_text.CAPTURED_ON): the standalone CLI 2.1.339 (the
# owner's yes of 8 Dec 2026, DECISIONS O106). No Agent SDK release bundles it (0.2.190, the newest on 8 Dec 2026, bundles 2.1.337), so the
# seat runs it as a file beside the SDK: the machine profile's cli.claude (the runner hands it to the seat), else, for a run or a test
# handed none, the native installer's file of that version (CC_CLI_INSTALLED); the SDK's bundled CLI only when that file is not there (a
# comparison run on it is refused: SEAT_CLIENT_UNPINNED).
CC_CLI_PIN = "2.1.339"
CC_CLI_INSTALLED = "~/.local/share/claude/versions/" + CC_CLI_PIN
BUNDLED_CLI_FIND = ("import importlib.util as u; s = u.find_spec('claude_agent_sdk'); "
                    "print(s.submodule_search_locations[0] if s else '')")
BUNDLED_CLI_TIMEOUT_S = 30.0


def seat_clients() -> dict:
    """{"mip:cc": the Claude Code CLI MIP's cc seat runs when handed none} (so the runner can hash it into the row identity, fw-4): the
    pinned CLI's installed file (CC_CLI_INSTALLED) when it is there, else the CLI bundled in MIP's Agent SDK, found by MIP's interpreter
    without importing the SDK; {} when neither is there (the runner then refuses a comparison run: SEAT_CLIENT_UNNAMED)."""
    installed = Path(CC_CLI_INSTALLED).expanduser()
    if installed.is_file():
        return {f"mip:{SEATS['claude']}": str(installed)}
    try:
        found = subprocess.run([mip_python(), "-I", "-c", BUNDLED_CLI_FIND], capture_output=True, text=True,
                               timeout=BUNDLED_CLI_TIMEOUT_S, check=True).stdout.strip()
    except (Refused, OSError, subprocess.SubprocessError):
        return {}
    cli = Path(found) / "_bundled" / "claude" if found else None
    return {f"mip:{SEATS['claude']}": str(cli)} if cli is not None and cli.is_file() else {}


class Seat:
    """Which of MIP's harnesses runs the navigator (``SEATS``), with its model, effort and CLI (None: ``seat_clients``'s, the pinned CLI's
    installed file on the cc seat when it is there, else the seat's own), MIP's interpreter
    (refused when it is not there) and a working folder of no meaning: what navigate opens before the executor, and closes if that fails."""

    def __init__(self, *, backend: str, model: str, effort: str | None, executable: str | None = None):
        self.python = mip_python()
        self.name = SEATS.get(backend, "mini")
        if executable is None and self.name == SEATS["claude"]:     # handed none: the pinned CLI's installed file, when it is there (O106)
            executable = seat_clients().get(f"mip:{SEATS['claude']}")
        self.backend, self.model, self.effort, self.executable = backend, model, effort, executable
        self.work = WORK_ROOT / uuid.uuid4().hex[:12]
        self.work.mkdir(parents=True)

    def close(self) -> None:
        shutil.rmtree(self.work, ignore_errors=True)


@dataclass(frozen=True)
class MipNavBudgets:
    """The trip's own bounds (all reported; the benchmark caps are the run's, ``--caps``). ``longest_walk_m``: a walk action's longest
    walk (the words state it), at most the point controller's longest leg; ``max_step_actions``: the most actions in one step, named only
    in its refusal; ``session_percent``: the percent of the one session window (``mapnav_agent.gateways.SESSION_WINDOW_TOKENS``, the
    same for every model: 85 % is 231,200 tokens, since 0.9.3) one session may fill before the trip ends ``session_full`` (O39): the
    CLI would compact past it, and then the model's memory would not be what the record shows."""
    longest_walk_m: float = 20.0
    max_step_actions: int = 10
    session_percent: int = 85

    def __post_init__(self):
        from mapnav_toolkit.controller import WalkLimits
        if self.max_step_actions < 1:
            raise Refused("budget max_step_actions must be 1 or more")
        if not 0 < self.longest_walk_m <= WalkLimits().max_leg_cap_m:
            raise Refused(f"budget longest_walk_m must be more than 0 and at most the point controller's longest leg, "
                          f"{WalkLimits().max_leg_cap_m:g} m")
        if not 0 < self.session_percent < 100:
            raise Refused("budget session_percent must be more than 0 and less than 100")


def codex_closing() -> list[str]:
    """What follows ``codex exec`` on the Codex seat's command line: no user config, and what the framework's Codex gateway turns off, so what the
    model reads and calls comes from the briefing, the tools and the catalog ``mip.harnesses.codex_closed`` rewrites."""
    words = ["--ignore-user-config", "--ignore-rules"]
    for setting in (*CODEX_SETTINGS, f"mcp_servers.env.tool_timeout_sec={CODEX_TOOL_TIMEOUT_S}",
                    f"mcp_servers.env.startup_timeout_sec={CODEX_STARTUP_TIMEOUT_S}", f"model_auto_compact_token_limit={CODEX_NO_COMPACTION}"):
        words += ["-c", setting]
    for feature in CODEX_DISABLED:
        words += ["--disable", feature]
    return words


def nearest_node(topology: Any, picture: Sequence[int] | None, map_point: Sequence[float]) -> str | None:
    """The node of a parse (``mapnav_toolkit.maps.MapTopology``: node fractions fx, fy) nearest a localized map point [fx, fy] (P22's routes
    start, P24: method side, no truth): the distance on the picture, fractions times its size as sent (W, H; so a wide map's x counts as its
    y does), ties broken by node id. None without a parse, a node or a picture."""
    if topology is None or picture is None or not topology.nodes:
        return None
    width, height = picture
    fx, fy = map_point
    return min(topology.nodes, key=lambda n: (((topology.nodes[n].fx - fx) * width) ** 2 + ((topology.nodes[n].fy - fy) * height) ** 2, n))


def quoted(value: str) -> str:
    """A value as a Hydra override spells a string."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


NO_MAP_VARIANT = "map2world_no_map"     # the briefing of a trip that withholds the map: observe offers no "map" target
# The briefings of a run with the owned map (P31, working_map graph; a graph run shows the map and is no oracle level): each the
# briefing of its setting byte for byte but for the map tool's line in the list of tools (new variant files, rule 9.3).
GRAPH_VARIANTS = {"map2world_u": "map2world_u_graph", "map2world_k": "map2world_k_graph"}
# The briefing's prompt versions, the fragments group each composes (mip/prompts/fragments/): the robot told from its card, the default since
# 2026-11-04 (owner, 2026-11-03: "then we should fix this"), and the first version, "a small robot" whatever body runs, kept so its rows
# stay reproducible (rule 9.3: a prompt set is never edited in place).
CARD_WORDS, SMALL_ROBOT_WORDS = "card", "small_robot"
FRAGMENTS = {CARD_WORDS: "map2world_card", SMALL_ROBOT_WORDS: "map2world"}


def prompt_overrides(rig: Rig, *, longest_walk_m: float, arrival_m: float, start_pose: Mapping[str, Any] | None,
                     variant: str, card: Any = None, show_limits: bool = False, step_actions: Sequence[str] = (),
                     picture: Sequence[int] | None = None, graph: bool = False, tracked: bool = False,
                     odometry: bool = False, go_to: Sequence[float] | None = None, arrival_mark: bool = False,
                     map_gap: str = "off", trip_rules: str = "untold", route: str | None = None,
                     route_form: str = "list", odometry_tool: bool = False, ask_where: int = 0, aside: bool = True) -> list[str]:
    """The briefing's variant and the facts its sentences leave open (mip/prompts/fragments/map2world.yaml: its ???), as overrides. Among them
    the two tools' descriptions: the registry's text (``mapnav_agent.tools.observe_parts``, ``step_parts``), in two parts around the place
    an attached tool's words go. With ``card`` (a ``mapnav_toolkit.robot_card.RobotCard``), the card's version of the fragments
    (``FRAGMENTS``) and its two facts: the card's kind in words and its text, its declared limits only with ``show_limits`` (their doors' line
    the door action's when ``step_actions`` offers open_door: ``RobotCard.text``'s ``door_action``, fw-32 (e)); without one,
    the first version, as the cell composes it. ``step_actions``: the optional step actions offered (fw-19, fw-20: one sentence each in
    step's description, ``mapnav_agent.tools.step_parts``); none: step's approved text. ``picture``: the map picture's size as sent,
    (width, height), which localize's sentence states (P24 part C). ``graph``: a run with the owned map (working_map graph, P31):
    step's closing sentence gains its clause (``mapnav_agent.tools.step_parts``), and the map tool is added to the cell's tools with
    its description (``map_tool_overrides``; refused while its words are switched off), and the briefing (a graph variant,
    ``GRAPH_VARIANTS``) gains the map tool's line (``mapnav_agent.tools.MAP_BRIEFING_LINE``). ``tracked``: a run with the tracked
    position (position tracked, P35; give ``at`` in ``step_actions``): observe's text gains its sentence on the drawn position
    (``mapnav_agent.tools.observe_parts``), and step's its at and its clause; refused while their words are switched off. The
    briefing does not change. ``odometry``: a run with the odometry line (odometry line, round 3 T3): step's closing sentence gains
    its clause, last (``mapnav_agent.tools.step_parts``); refused while its words are switched off. ``go_to``: a run with the go_to
    action (go_to point, round 3 T5; give ``go_to`` in ``step_actions``): (its longest walk, the controller's stop distance), which
    step's sentence for it states (``mapnav_agent.tools.step_parts``); refused while its words are switched off. ``arrival_mark``: a
    run with the measured arrival (arrival_mark depth, round 3 T8): step's declaration takes its sentence with a mark, at
    ``arrival_m`` (``mapnav_agent.tools.step_parts``), and the briefing's line for step its marked clause (``marked_step_line``,
    the override ``prompts.fragments.step_line``); refused while its words are switched off. ``map_gap``: off, or a run with the map
    gap (stated or stated_reading, round 3 T12): the briefing's system text is the variant's own with the gap sentence added
    (``map_gap_system``, the override ``prompts.system``; the reading's words are the env's, at each map turn); refused while its
    words are switched off, and for the no-map briefing. ``trip_rules``: untold, or told (round 3 T22): the briefing's rules gain the
    trip rules' line after the arrival rule's (``trip_rules_system``, the same override ``prompts.system``, ``briefing_override``;
    the refused step's sentence is the env's, at each refusal); refused while its words are switched off. ``route``: the start and
    its route row's told route, its briefing's ``route`` (map2world_k_route; O105), given with that variant alone. ``route_form``: list
    (R1, the default), or one of the Phase 0.5 arms (drawn, suggested, checkpoints: ``mip_nav.route_form``, DRAFT words behind their
    closed switch): the route row's briefing with the arm's paragraph in the place of R1's (the override ``prompts.system``,
    ``briefing_override``). ``odometry_tool``: a run with the odometry tool (odometry tool, W6's example of one skill as its own
    MCP tool; not with ``odometry``): the tool is added to the cell's tools with its description (``tool_overrides``) and the
    briefing's list of tools gains its line (``tool_lines_system``, the override ``prompts.system``); step and observe are as
    without it; refused while its words are switched off. ``ask_where``: the questions a run of the row oracle-ask-where may ask
    (0: none, the tool not offered; W6): likewise the tool ask_where and its line, which states the count, after the odometry
    tool's, and the briefing's rule that nobody can answer questions in the row's own form (``ask_where_rule_system``); refused
    while its words are switched off.
    ``aside``: step's closing sentence says a walk's entry tells how far it ended to the side (clean round W4,
    ``aside_told``; nothing while ``mapnav_agent.tools.ASIDE_WORDS_ON`` is off). Nothing else changes."""
    if (route is not None) != (variant == "map2world_k_route"):
        raise ValueError("the told route is the start and its route row's, and its briefing alone states it")
    if show_limits and card is None:
        raise ValueError("the card's limits are shown only with a card")
    if tracked != (agent_tools.AT in step_actions):
        raise ValueError("the tracked position's at is offered exactly when the position is tracked")
    if (go_to is not None) != (agent_tools.GO_TO in step_actions):
        raise ValueError("go_to is offered exactly when its longest walk and stop distance are given")
    if map_gap not in MAP_GAP_VALUES:
        raise ValueError(f"map_gap is one of {list(MAP_GAP_VALUES)}, not {map_gap!r}")
    if odometry and odometry_tool:
        raise ValueError("the odometry is a line after each step or a tool, not both")
    if isinstance(ask_where, bool) or not isinstance(ask_where, int) or ask_where < 0:
        raise ValueError(f"ask_where is the count of questions, a whole number of 0 or more, not {ask_where!r}")
    briefing = briefing_override(variant, map_gap=map_gap, trip_rules=trip_rules, route_form=route_form)   # each option's gate first
    lines = []                   # the tools of their own: each gate first; the briefing's list of tools gains each one's line
    if odometry_tool:
        gate = agent_tools.odometry_tool_offer_problems()
        if gate:
            raise ValueError("; ".join(gate))
        lines.append(agent_tools.ODOMETRY_BRIEFING_LINE)
    if ask_where:
        gate = agent_tools.ask_where_offer_problems()
        if gate:
            raise ValueError("; ".join(gate))
        lines.append(agent_tools.ask_where_briefing_line(ask_where))
    if lines:
        briefing = tool_lines_system(briefing_system(variant) if briefing is None else briefing, tuple(lines))
    if ask_where:                # beside a tool that asks a person, the rule that nobody can answer questions is the row's own
        briefing = ask_where_rule_system(briefing)
    system = [] if briefing is None else [f"prompts.system={quoted(briefing)}"]
    observe_before, observe_after = observe_parts(rig.labels, rig.width_deg, map_observable=variant != NO_MAP_VARIANT,
                                                  tracked=tracked)
    step_before, step_after = step_parts(longest_walk_m, arrival_m, step_actions, picture, graph=graph, odometry=odometry,
                                         **({} if go_to is None else {"go_to_max_m": go_to[0], "go_to_stop_m": go_to[1]}),
                                         **({"arrival_mark": True} if arrival_mark else {}),
                                         aside=aside)    # a walk's entry says how far it ended to the side (env.Map2WorldEnv.act)
    facts = {"camera_height": f"{rig.height_m:.1f}", "camera_views": count_noun(len(rig.labels), "camera view", in_words=True),
             "view_directions": directions_words(rig.labels), "first_direction": rig.labels[0], "view_width": number(rig.width_deg),
             "max_walk": number(longest_walk_m), "arrival_radius": number(arrival_m), "observe_before": observe_before,
             "observe_after": observe_after, "step_before": step_before, "step_after": step_after,
             **({"step_line": marked_step_line(arrival_m)} if arrival_mark else {})}
    fragments = []
    if card is not None:
        from mapnav_toolkit.robot_card import KIND_WORDS
        told = card.text(show_limits=show_limits, door_action=OPEN_DOOR in step_actions)    # the doors' line with open_door: fw-32 (e)
        facts.update(robot_kind=KIND_WORDS[card.kind], robot_card=told)
        fragments = [f"prompts/fragments={FRAGMENTS[CARD_WORDS]}"]
    start = {} if start_pose is None else {f"prompts.start_{key}": words for key, words in start_pose_words(start_pose).items()}
    told = {} if route is None else {"prompts.route": route}
    return [*fragments, f"prompts={variant}", *(f"prompts.fragments.{key}={quoted(value)}" for key, value in facts.items()),
            *(f"{key}={quoted(value)}" for key, value in {**start, **told}.items()),
            *tool_overrides(graph=graph, odometry_tool=odometry_tool, ask_where=bool(ask_where)),
            *([f"prompts.map_line={quoted(agent_tools.MAP_BRIEFING_LINE)}"] if graph else []), *system]


# The owned map's tool (P31, working_map graph) is a module of ours (mip/tools/map2world/map.py) that no cell names: a graph run adds
# it to the cell's tools and gives its description, both by override (so no cell and no upstream file of MIP's changes, and every
# other run keeps its exact tool list). ``++``: the prompts group's tools hold observe and step only. It is registered first: the
# Claude CLI sends its tools in the order of their names (map, observe, step; observe and step were in that order already), and the
# call records' tools_offered (MIP's registration order) must be the request's (client_text.tools_problem, which the wire test asks).
GRAPH_TOOLS = ("map2world.map", "map2world.observe", "map2world.step")


def map_tool_overrides() -> list[str]:
    """The two overrides that offer the map tool (``GRAPH_TOOLS``, ``mapnav_agent.tools.MAP_DESCRIPTION``); refused (ValueError)
    while the owned map's words are switched off (``mapnav_agent.tools.working_graph_offer_problems``)."""
    return tool_overrides(graph=True)


# Skills as MCP tools of their own (W6): each is a module of ours in MIP's layout (mip/tools/map2world/<name>.py) that no cell names,
# answered by its env verb, its words behind a switch of their own, offered by one value of its own option. A run that offers one
# adds it to the cell's tools by override, all of them in the order of their names (the Claude CLI sends its tools in that order, and
# the call records' tools_offered, MIP's registration order, must be the request's: see GRAPH_TOOLS), with each one's description;
# with none offered there is no override, so observe, step and every main run's command line stay as they were.
ODOMETRY_TOOL_REF = "map2world.odometry"
ASK_WHERE_TOOL_REF = "map2world.ask_where"


def tool_overrides(*, graph: bool = False, odometry_tool: bool = False, ask_where: bool = False) -> list[str]:
    """The overrides that offer the tools of their own a run adds to observe and step: the owned map's (``graph``: ``map``), the
    odometry tool (``odometry_tool``: ``odometry``, W6) and the ask_where tool (``ask_where``, W6): ``agent.tools.use`` in name
    order, then each one's description; [] with none. Refused (ValueError) while a tool's words are switched off."""
    tools, texts = list(GRAPH_TOOLS[1:]), []
    if graph:
        gate = agent_tools.working_graph_offer_problems()
        if gate:
            raise ValueError("; ".join(gate))
        tools.append(GRAPH_TOOLS[0])
        texts.append(f"++prompts.tools.map.text={quoted(agent_tools.MAP_DESCRIPTION)}")
    if odometry_tool:
        gate = agent_tools.odometry_tool_offer_problems()
        if gate:
            raise ValueError("; ".join(gate))
        tools.append(ODOMETRY_TOOL_REF)
        texts.append(f"++prompts.tools.odometry.text={quoted(agent_tools.ODOMETRY_DESCRIPTION)}")
    if ask_where:
        gate = agent_tools.ask_where_offer_problems()
        if gate:
            raise ValueError("; ".join(gate))
        tools.append(ASK_WHERE_TOOL_REF)
        texts.append(f"++prompts.tools.ask_where.text={quoted(agent_tools.ASK_WHERE_DESCRIPTION)}")
    if not texts:
        return []
    tools.sort(key=lambda ref: ref.split(".", 1)[1])
    return [f"agent.tools.use=[{','.join(tools)}]", *texts]


def tool_lines_system(system: str, lines: Sequence[str]) -> str:
    """A briefing's ``system`` text with each tool line of ``lines`` added to its list of tools: after step's line, and after the
    owned map's line when the variant has it (``${prompts.map_line}``). ValueError when step's line is not there once (ours: MIP's
    layout moved)."""
    rows = system.split("\n")
    if rows.count(STEP_LINE) != 1:
        raise ValueError(f"the briefing's system text holds step's line {rows.count(STEP_LINE)} times, not once")
    at = rows.index(STEP_LINE) + 1
    if at < len(rows) and rows[at] == MAP_LINE_SLOT:
        at += 1
    return "\n".join([*rows[:at], *lines, *rows[at:]])


def ask_where_rule_system(system: str) -> str:
    """A briefing's ``system`` text with its last rule, that nobody can answer questions (``RULE_AUTONOMOUS_LINE``), given in the
    ask_where row's own form (``mapnav_agent.tools.ASK_WHERE_AUTONOMY_RULE``: nobody but through the tool): the run offers a tool
    that asks a person, and the rule as MIP holds it says nobody answers. ValueError when that line is not there once (ours: MIP's
    layout moved)."""
    rows = system.split("\n")
    if rows.count(RULE_AUTONOMOUS_LINE) != 1:
        raise ValueError(f"the briefing's system text holds its rule on questions {rows.count(RULE_AUTONOMOUS_LINE)} times, not once")
    return "\n".join(agent_tools.ASK_WHERE_AUTONOMY_RULE if row == RULE_AUTONOMOUS_LINE else row for row in rows)


STEP_LINE = "${prompts.fragments.step_line}"      # step's line in every briefing's list of tools (mip/prompts/map2world_*.yaml)
RULE_AUTONOMOUS_LINE = "${prompts.fragments.rule_autonomous}"   # the rule that nobody can answer questions, the last of every briefing
MAP_LINE_SLOT = "${prompts.map_line}"             # the owned map's line, after it, in the graph variants


# The claim on MIP's endpoint start (``EndpointStart``): an abstract Unix socket's name, held by binding it, and the longest a claim is held.
ENDPOINT_START_NAME = f"mapnav-mip-endpoint-start.{os.getuid()}"
ENDPOINT_START_WAIT_S = 180.0
# The port pool of MIP's scripted endpoint (mip/core/api/fake_wire.py, ``FakeWireGateway.PORT_POOL``; tests/test_endpoint_start.py holds it
# equal): the one loopback endpoint a map2world cell starts.
SCRIPTED_ENDPOINT_PORTS = range(4120, 4130)
PORT_POLL_S = 0.5
SESSION_VERBS = ("called", "replied", "settled")      # the env's verbs that only a session whose endpoint answered can post


def endpoint_ports(cell: str) -> range:
    """The ports of MIP's loopback endpoint a run of ``cell`` starts: the scripted endpoint's for a free cell (``api: fake``), none for the
    others (``api: native``: the seat calls its vendor's API itself, through no gateway of MIP's). tests/test_endpoint_start.py holds this
    against every map2world cell of MIP's."""
    return SCRIPTED_ENDPOINT_PORTS if cell.startswith(FREE_CELLS) else range(0)


class EndpointStart:
    """The claim on MIP's endpoint ports during one run's endpoint start. MIP's loopback endpoint (``mip/core/api/service.py``,
    ``LoopbackService``) takes the first port of a fixed pool that a probe bind finds free and binds it later, in a process of its own: two
    runs starting at once can take the same port, and one endpoint dies on startup. A port an endpoint closed stays taken to that probe for a
    minute (TIME_WAIT), so trips in quick succession can find the pool used up ("no free port"). So runs start their endpoints one at a
    time: the claim is an abstract Unix socket's name (``ENDPOINT_START_NAME``), which lives in the network namespace, the same space the
    ports live in, whatever a run's TMPDIR or private /tmp (an L1 sandbox's); the kernel frees it when its holder dies. The holder first
    waits until a port of ``ports`` is free, then holds the claim until one of the ports free at that moment accepts a connection (the run's
    endpoint is listening), with ``release`` (a session's answer, the runner's end) and ``wait_s`` as fallbacks. A run that starts no
    endpoint (``ports`` empty) claims nothing. MIP's own code stays as pinned. ``clock`` and ``sleep`` are the time it runs on (tests)."""

    def __init__(self, ports: Sequence[int], *, name: str = ENDPOINT_START_NAME, wait_s: float = ENDPOINT_START_WAIT_S,
                 clock: Callable[[], float] = time.monotonic, sleep: Callable[[float], None] = time.sleep, watch: bool = True) -> None:
        self._guard = threading.Lock()
        self._clock, self._sleep = clock, sleep
        self._holder: socket.socket | None = None
        self._fresh: tuple[int, ...] = ()
        self._deadline = clock()
        if not ports:
            return
        self._holder = _claim(name, sleep)
        self._deadline = clock() + wait_s
        while not (fresh := _free_ports(ports)) and clock() < self._deadline:
            sleep(PORT_POLL_S)
        self._fresh = tuple(fresh)
        if watch:
            threading.Thread(target=self._watch, daemon=True).start()

    @property
    def held(self) -> bool:
        return self._holder is not None

    def check(self) -> bool:
        """One look: the claim is released once a port free at the claim accepts a connection, or its wait is over. Whether it is held."""
        if self.held and (self._clock() >= self._deadline or any(_listening(port) for port in self._fresh)):
            self.release()
        return self.held

    def _watch(self) -> None:
        while self.check():
            self._sleep(PORT_POLL_S)

    def release(self) -> None:
        with self._guard:
            if self._holder is not None:
                self._holder.close()
                self._holder = None


def _claim(name: str, sleep: Callable[[float], None]) -> socket.socket:
    """The abstract Unix socket ``name``, bound: the claim, once no other process holds it."""
    while True:
        holder = socket.socket(socket.AF_UNIX, socket.SOCK_STREAM)
        try:
            holder.bind("\0" + name)
            return holder
        except OSError as exc:
            holder.close()
            if exc.errno != errno.EADDRINUSE:
                raise
        sleep(PORT_POLL_S)


def _free_ports(ports: Sequence[int]) -> list[int]:
    """The ports MIP's probe (``LoopbackService._free_port``: a bind with no address reuse) finds free."""
    free = []
    for port in ports:
        with socket.socket() as probe:
            try:
                probe.bind(("127.0.0.1", port))
            except OSError:
                continue
            free.append(port)
    return free


def _listening(port: int) -> bool:
    """Whether a process listens on ``port`` (a connection is accepted)."""
    with socket.socket() as probe:
        probe.settimeout(1.0)
        return probe.connect_ex(("127.0.0.1", port)) == 0


def _quiet_handler(env: Any, answered: Callable[[], None] = lambda: None) -> Any:
    """MIP's env server over ``env``, without its line per request or a trace for a client stopped mid-reply: MIP's runner, stopped at the
    trip's end. ``answered`` is called on each post of a verb of ``SESSION_VERBS`` (the session's endpoint has answered)."""
    if str(MIP_CODE) not in sys.path:
        sys.path.insert(0, str(MIP_CODE))
    from mip.core.envserver import make_handler         # the standard library alone: no MIP dependency reaches this process

    class Handler(make_handler(env)):
        def log_message(self, *_args: Any) -> None:
            pass

        def do_POST(self) -> None:
            if self.path.strip("/") in SESSION_VERBS:
                answered()
            super().do_POST()

        def _send(self, code: int, payload: Any) -> None:
            try:
                super()._send(code, payload)
            except (BrokenPipeError, ConnectionResetError):
                pass

    return Handler


def endpoint_server(env: Any, answered: Callable[[], None] = lambda: None) -> HTTPServer:
    """The trip's endpoint server on a free loopback port: MIP's env server over ``env`` (``_quiet_handler``). Its listening socket has
    a timeout (``ACCEPT_TIMEOUT_S``): when the connection a poll of ``serve_forever`` reported is gone at the accept, the accept times out,
    ``socketserver`` takes that as no request and the loop sees a shutdown. A connection it accepts has no timeout (``socket.accept`` puts
    it back in blocking mode when no default timeout is set): a verb can run for minutes inside its handler."""
    server = HTTPServer(("127.0.0.1", 0), _quiet_handler(env, answered))
    server.socket.settimeout(ACCEPT_TIMEOUT_S)
    return server


def _children(pid: int) -> list[int]:
    """The processes a process started, from the kernel's list. A Codex or mini session and a scripted endpoint sit in sessions of their own, so
    a signal to the runner's group does not reach them."""
    found: list[str] = []
    for task in Path(f"/proc/{pid}/task").glob("*/children"):
        with contextlib.suppress(OSError):
            found += task.read_text().split()
    return [int(child) for child in found]


def _signal(pid: int, stop: int) -> None:
    """A process, with its group when it leads one (a session's MCP bridge goes with it)."""
    with contextlib.suppress(OSError):
        if os.getpgid(pid) == pid:
            os.killpg(pid, stop)
        else:
            os.kill(pid, stop)


def _stop_run(proc: subprocess.Popen | None) -> None:
    """MIP's runner ends by its own path: what it started goes first, so it sees a session that ended and closes its records. An interrupt would
    land in whatever its event loop is running, and one inside a task takes the run down past its finally, with its session and its endpoint
    still up. Harder signals are for a runner that does not end, and what it started goes with it."""
    if proc is None or proc.poll() is not None:
        return
    started = _children(proc.pid)
    for child in started:
        _signal(child, signal.SIGTERM)
    try:
        proc.wait(timeout=STOP_GRACE_S if started else 0)
        return
    except subprocess.TimeoutExpired:
        pass
    for stop, wait_s in ((signal.SIGTERM, 10.0), (signal.SIGKILL, 5.0)):
        for pid in (proc.pid, *started):
            _signal(pid, stop)
        try:
            proc.wait(timeout=wait_s)
            break
        except subprocess.TimeoutExpired:
            pass
    for child in started:
        _signal(child, signal.SIGKILL)


def _stop_when_done(proc: subprocess.Popen, server: HTTPServer, env: Map2WorldEnv, ended: Callable[[], None] = lambda: None) -> None:
    """The server stops when MIP's runner has ended, and until then it answers, since MIP's finally may still call a verb. What ended the trip
    ends the session here, not in the verb that found it: the client that asked has its answer first. After a declared arrival the runner
    has the model's last reply to wait for, and no more than that; so has one after a declared "can't". ``ended`` is called once the runner
    has ended."""
    while proc.poll() is None:
        try:
            proc.wait(timeout=0.2)
        except subprocess.TimeoutExpired:
            if env.ended is not None:
                _stop_run(proc)
            elif env.finished is not None:
                try:
                    proc.wait(timeout=FINISH_GRACE_S)
                except subprocess.TimeoutExpired:
                    _stop_run(proc)
    ended()
    server.shutdown()


def _session_error(work: Path) -> str | None:
    """The error MIP's run recorded for the session, if any."""
    summary = next(work.glob("*/summary.json"), work / "summary.json")
    try:
        episodes = json.loads(summary.read_text()).get("episodes") or {}
    except (OSError, ValueError):
        return "MIP's run wrote no summary: see mip_runner.log"
    rows = episodes.values() if isinstance(episodes, Mapping) else episodes
    return next((str(row["error"]) for row in rows if isinstance(row, Mapping) and row.get("error")), None)


# map_text's values that send the map's reading as the working map's compact list (``mapnav_toolkit.working_map_text.
# compact_base``) in place of its JSON, behind the working map's gate (P30; ``mapnav_agent.tools.WORKING_MAP_WORDS_
# APPROVED``): {value: whether the list holds each node's position on the map picture as sent}.
MAP_LIST_TEXTS = {"list": False, "list_xy": True}
MAP_TEXTS = ("parse", "none", *MAP_LIST_TEXTS)       # cli.MAP_TEXT's values: what the map turn sends after the picture
READING_TEXTS = ("parse", *MAP_LIST_TEXTS)           # the values whose map turn reads the map's parse


def working_map_gate(map_text: str) -> None:
    """Refused (the gate's reason) when a run of ``map_text`` would send the working map's words while their switch is
    off (``mapnav_agent.tools.working_map_offer_problems``; on since fw-35, for test rows); nothing for ``parse`` and
    ``none``."""
    if map_text in MAP_LIST_TEXTS:
        problems = agent_tools.working_map_offer_problems()
        if problems:
            raise Refused(f"map_text {map_text}: " + "; ".join(problems))


LIST_NEEDS_SHOWN = ("map_text {map_text} sends the map's reading as a list: it needs map_condition shown (a blank or a withheld map "
                    "has no reading to list)")


def map_sent_picture(map_path: str | Path) -> tuple[int, int]:
    """The size the map picture is sent at (``mapnav_agent.pictures.map_sent_size`` of the map file's size; setting K's
    arrow keeps the map's size), known before the trip: what ``run`` sends (``map_picture``) and the list's positions'
    frame."""
    from PIL import Image
    from mapnav_agent.pictures import map_sent_size
    with Image.open(map_path) as image:
        return map_sent_size(*image.size)


def build_map_base(map_text: str, reading: bytes, topology_sha256: str | None, picture: Sequence[int], *,
                   graph: bool = False) -> Any:
    """The working map's base (``mapnav_toolkit.working_map.Base``) of the reading's ``topology.json`` bytes, named by
    ``topology_sha256`` (the parse entry's), at the map picture's size as sent: what a run of ``map_text``
    (``MAP_LIST_TEXTS``) lists, what under working_map on keeps its working map on, and what under working_map graph
    (``graph``: any of ``READING_TEXTS``, P31 G3) seeds its owned map, the seed's rules held here too
    (``graph_seed_refusal``). A reading the working map does not build (``WorkingMapError``, or a reading out of the
    topology schema, ``ContractError``) is Refused, naming why; a list run never falls back to the JSON."""
    from mapnav_toolkit.contracts import ContractError
    from mapnav_toolkit.working_map import make_base
    try:
        base = make_base(reading, topology_sha256, tuple(picture))
    except ContractError as exc:         # WorkingMapError is one
        what = "be sent as a list" if map_text in MAP_LIST_TEXTS else "seed the owned map"
        raise Refused(f"map_text {map_text}: the map's reading cannot {what}: {exc}") from None
    if graph:
        graph_seed_refusal(base)
    return base


def graph_seed_refusal(base: Any) -> None:
    """Refused, naming why, when ``base`` cannot seed the owned map (``mapnav_toolkit.working_graph.WorkingGraph.start``:
    the core's seed rules, an id that names both a node and a way among them, ``SEED_ID_TWICE``): asked with the base, before
    any record, so a graph run of any reading text is refused where a list run's unbuilt reading is (P31 G3, ruling 2)."""
    from mapnav_toolkit.contracts import ContractError
    from mapnav_toolkit.working_graph import WorkingGraph
    try:
        WorkingGraph.start(base)
    except ContractError as exc:         # WorkingGraphError is one
        raise Refused(f"working_map graph: the map's reading cannot seed the owned map: {exc}") from None


def map_list_text(map_text: str, base: Any) -> str:
    """The compact list a run of ``map_text`` sends of ``base``: ``compact_base``, with positions for ``list_xy``."""
    from mapnav_toolkit.working_map_text import compact_base
    return compact_base(base, coordinates=MAP_LIST_TEXTS[map_text])


def build_map_list(map_text: str, reading: bytes, topology_sha256: str | None, picture: Sequence[int]) -> str:
    """The map's reading as the working map's compact list a run of ``map_text`` (``MAP_LIST_TEXTS``) sends:
    ``map_list_text`` of ``build_map_base`` (Refused as it is)."""
    return map_list_text(map_text, build_map_base(map_text, reading, topology_sha256, picture))


# The option working_map (P30, W2b-2a): off (the default), or on: the trip keeps the agent's working map on the base of the map's
# reading (``trip_map.TripMap``); step offers mark_way, mark_place and remark, and sends the snapshot after each step that ran; or
# graph (P31, G2): the trip keeps the agent's owned map, a working graph seeded with that base (``trip_graph.TripGraph``), offers it as
# the tool ``map`` and sends the line after each step that ran (``working_graph_refusal``).
WORKING_MAP_VALUES = ("off", "on", "graph")
WORKING_MAP_NEEDS = "working_map on keeps the agent's working map of the map's reading as a list: it needs {need}"
WORKING_MAP_NEED_LIST = "map_text list or list_xy"
WORKING_MAP_NEED_LOCALIZE = "localize=yes (a mark is tied to where the agent last said it is)"
WORKING_MAP_NEED_CELL = ("a cell that serves no tool of its own inside observe's or step's parentheses (cell {cell} serves {tools}): how "
                         "a working-map run combines with the routes, Jev and outside-tool cells is not built yet")
WORKING_MAP_ORACLE = ("working_map on is refused at the oracle level (oracle-pose) and in the start and its route row (oracle-start-route): "
                      "the working map holds only the agent's own statements, and those rows tell the agent where it is or its way")
INSIDE_SCRIPT = ("import json, sys; from mip.tools.map2world.tokens import inside_table; t = inside_table(sys.argv[1], []); "
                 "print(json.dumps(sorted(side + ':' + str(row.get('target') or row.get('kind')) "
                 "for side in ('observe', 'step') for row in (t.get(side) or []))))")


def cell_tools(cell: str) -> tuple[str, ...]:
    """The tools a cell serves inside observe's and step's parentheses (its ``agent.tools.inside`` rows, the cell as MIP composes
    it, ``mip.tools.map2world.tokens.inside_table``), each ``observe:<target>`` or ``step:<kind>``. The default cell serves none
    (tests/test_tool_input.py holds it to that) and is not composed. Refused when MIP cannot compose the cell."""
    if cell == DEFAULT_CELL:
        return ()
    env = mip_environment()
    try:
        done = subprocess.run([mip_python(), "-c", INSIDE_SCRIPT, cell], cwd=MIP_CODE, env=env, capture_output=True, text=True,
                              timeout=COMPOSE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise Refused(f"cell {cell}: MIP did not compose it in {COMPOSE_TIMEOUT_S} s") from None
    lines = done.stdout.strip().splitlines()
    if done.returncode != 0 or not lines:
        why = (done.stderr.strip().splitlines() or ["no answer"])[-1]
        raise Refused(f"cell {cell}: MIP cannot compose it ({why})")
    return tuple(json.loads(lines[-1]))


WORKING_GRAPH_NEEDS = "working_map graph keeps the agent's own map, seeded with the map's reading: it needs {need}"
WORKING_GRAPH_NEED_READING = ("map_text parse, list or list_xy (a map turn that reads the map's parse: the owned map is seeded with "
                              "that reading)")
WORKING_GRAPH_NEED_SHOWN = "map_condition shown (a blank or a withheld map has no reading to seed the owned map with)"
WORKING_GRAPH_NEED_LOCALIZE = ("localize=yes (a run that states where it is on its map is a localizing run: localize and the map's at "
                               "each write a counted localization row)")
WORKING_GRAPH_NEED_CELL = ("a cell that serves no tool of its own inside observe's or step's parentheses (cell {cell} serves {tools}): "
                           "how the owned map combines with the routes, Jev and outside-tool cells is not built yet")
WORKING_GRAPH_ORACLE = ("working_map graph is refused at the oracle level (oracle-pose): the owned map holds only the agent's own "
                        "statements, and that level tells the agent where it is")


def working_graph_refusal(*, map_text: str, shown: bool, localize: bool, cell: str, oracle: bool = False) -> None:
    """Refused, naming why, when a run with working_map graph cannot be made, in this order: while the owned map's words are switched
    off (``mapnav_agent.tools.working_graph_offer_problems``; the list's gate is ``working_map_gate``, asked before this, and a list
    needs a shown map, ``LIST_NEEDS_SHOWN``); without a map_text whose map turn reads the map's parse (``READING_TEXTS``: parse, the
    main row's JSON, or list or list_xy; P31 G3: the graph is seeded with that reading); without a shown map (``shown``: a blank or
    withheld map reads no parse); without localize; at the oracle level (``oracle``: the trip and navigate know it, the runner's plan
    does not); with a cell that serves a tool of its own (``cell_tools``, composed last)."""
    gate = agent_tools.working_graph_offer_problems()
    if gate:
        raise Refused("working_map graph: " + "; ".join(gate))
    if map_text not in READING_TEXTS:
        raise Refused(WORKING_GRAPH_NEEDS.format(need=WORKING_GRAPH_NEED_READING))
    if not shown:
        raise Refused(WORKING_GRAPH_NEEDS.format(need=WORKING_GRAPH_NEED_SHOWN))
    if not localize:
        raise Refused(WORKING_GRAPH_NEEDS.format(need=WORKING_GRAPH_NEED_LOCALIZE))
    if oracle:
        raise Refused(WORKING_GRAPH_ORACLE)
    tools = cell_tools(cell)
    if tools:
        raise Refused(WORKING_GRAPH_NEEDS.format(need=WORKING_GRAPH_NEED_CELL.format(cell=cell, tools=", ".join(tools))))


# The option position (P35): off (the default), or tracked: the first action of every step states where the agent is on its map
# picture (step's at, in place of localize), the trip carries the last fix forward by the robot's odometry (``trip_position``),
# the line after each step that ran says the tracked point and facing, and observe("map") draws it. Behind its gate
# (``mapnav_agent.tools.TRACKED_POSITION_WORDS_APPROVED``; its words approved for test rows, fw-38), asked first.
POSITION_VALUES = ("off", "tracked")
TRACKED_NEEDS = "position tracked carries the agent's stated position on its map picture by the robot's own odometry: it needs {need}"
TRACKED_NEED_SHOWN = ("map_condition shown (a withheld map has no picture to state a position on, and a blank one no reading to give "
                      "its scale)")
TRACKED_NEED_LOCALIZE = ("localize=yes (the at takes localize's place: a run that states where it is on its map is a localizing run, "
                         "each fix a counted localization row)")
TRACKED_NEED_CELL = ("a cell that serves no tool of its own inside observe's or step's parentheses (cell {cell} serves {tools}): how "
                     "the tracked position combines with the routes, Jev and outside-tool cells is not built yet")
TRACKED_ORACLE = ("position tracked is refused at the oracle level (oracle-pose): the tracked position holds only the agent's own "
                  "statements, and that level tells the agent where it is")
TRACKED_START = ("position tracked is refused in setting K (a start pose given): the start pose as the first fix is not built "
                 "(docs/KNOWN_GAPS.md)")
TRACKED_WORKING = ("position tracked is refused with working_map {working}: the working map's and the owned map's positions are "
                   "other ways of saying where the agent is; joining them with the tracked position is not built (docs/KNOWN_GAPS.md)")


def tracked_position_refusal(*, shown: bool, localize: bool, working: str, cell: str, oracle: bool = False,
                             start_pose: bool = False) -> None:
    """Refused, naming why, when a run with position tracked cannot be made, in this order: while its words are switched off
    (``mapnav_agent.tools.tracked_position_offer_problems``; on since fw-38, for test rows); without a shown map; at
    the oracle level and in setting K (``oracle``, ``start_pose``: the trip and navigate know them, the runner's plan does not);
    with working_map on or graph; without localize; with a cell that serves a tool of its own (``cell_tools``, composed last)."""
    gate = agent_tools.tracked_position_offer_problems()
    if gate:
        raise Refused("position tracked: " + "; ".join(gate))
    if not shown:
        raise Refused(TRACKED_NEEDS.format(need=TRACKED_NEED_SHOWN))
    if oracle:
        raise Refused(TRACKED_ORACLE)
    if start_pose:
        raise Refused(TRACKED_START)
    if working != "off":
        raise Refused(TRACKED_WORKING.format(working=working))
    if not localize:
        raise Refused(TRACKED_NEEDS.format(need=TRACKED_NEED_LOCALIZE))
    tools = cell_tools(cell)
    if tools:
        raise Refused(TRACKED_NEEDS.format(need=TRACKED_NEED_CELL.format(cell=cell, tools=", ".join(tools))))


# The option odometry (round 3 T3): off (the default), or line: each step that ran ends with the robot's pose by its own odometry
# measured from the trip's start (``trip_odometry``), and with position tracked a fix also says where the trip started by it. It
# needs no map, no scale and no reading, and every cell's step is map2world.step, whose primitives all run through the env's act:
# nothing of a run refuses it but its gate (``mapnav_agent.tools.ODOMETRY_WORDS_APPROVED``; its words approved for test rows, fw-40).


def odometry_refusal() -> None:
    """Refused while the odometry line's words are switched off (``mapnav_agent.tools.odometry_offer_problems``), in its one
    sentence; nothing else of a run refuses it (the comment above)."""
    gate = agent_tools.odometry_offer_problems()
    if gate:
        raise Refused("odometry line: " + "; ".join(gate))


def odometry_tool_refusal() -> None:
    """Refused while the odometry tool's words are switched off (``mapnav_agent.tools.odometry_tool_offer_problems``: the line's gate
    and the tool's own, closed until the owner's yes), in its one sentence; like the line, nothing else of a run refuses it."""
    gate = agent_tools.odometry_tool_offer_problems()
    if gate:
        raise Refused("odometry tool: " + "; ".join(gate))


def ask_where_record(state: Mapping[str, Any]) -> dict:
    """result.json's ``ask_where`` from the env's state (``Map2WorldEnv.ask_where``): the words' sha256, the questions allowed,
    asked (past the count too) and answered, and each answer (its call's seq, which question, the steps taken before it, the model
    call, the pose read and its numbers as told, the questions left)."""
    return {"words_sha256": agent_tools.ask_where_model_words_sha256(), "questions": state["questions"], "asked": state["asked"],
            "answered": state["answered"], "answers": [dict(answer) for answer in state["answers"]]}


def ask_where_refusal(questions: int | str, setting: str | None = None, map_condition: str | None = None) -> None:
    """Refused for ask_where above 0 while its words are switched off (``mapnav_agent.tools.ask_where_offer_problems``: open since
    docs/DECISIONS.md fw-65); with a map not shown (``map_condition`` blank or withheld, when known: ``ASK_WHERE_NEEDS_SHOWN``); and, when
    the setting is known (navigate, the trip; the runner's plan does not see it), outside the row oracle-ask-where
    (``ASK_WHERE_NEEDS_ROW``); and the row with no question (``ASK_WHERE_ROW_NEEDS_QUESTIONS``). Nothing for 0 in any other
    setting."""
    count = int(questions)
    if count:
        gate = agent_tools.ask_where_offer_problems()
        if gate:
            raise Refused("ask_where: " + "; ".join(gate))
        if map_condition is not None and map_condition != "shown":
            raise Refused(ASK_WHERE_NEEDS_SHOWN.format(questions=count, map_condition=map_condition))
        if setting is not None and setting != ORACLE_ASK_WHERE:
            raise Refused(ASK_WHERE_NEEDS_ROW.format(questions=count, setting=setting))
    elif setting == ORACLE_ASK_WHERE:
        raise Refused(ASK_WHERE_ROW_NEEDS_QUESTIONS)


# The option go_to (round 3 T5, proposal P34): off (the default), or point: step also offers {"go_to": {"view", "point"}}, the robot
# walks to a point the agent marks in one picture of its last look by the point controller's approach, and its entry says the distance
# the depth camera measured (``trip_go_to``). It needs a body whose rig has depth (the contract's ``option_reads``: the runner's plan
# checks the rig) and an executor that keeps it (``PointController.keeps_depth``: the trip refuses one that does not); nothing else
# of a run refuses it: every cell's step is map2world.step, whose primitives all run through the env's act, and it states nothing
# about the map, so any map, setting, map_text, working_map and position takes it. Behind its gate
# (``mapnav_agent.tools.GO_TO_WORDS_APPROVED``; its words approved for test rows, fw-42), asked first.
GO_TO_KEEPS_NO_DEPTH = ("go_to point walks to a point by the range the robot's depth camera measured to it: it needs an executor that "
                        "keeps the latest capture's depth (mapnav_toolkit.controller.connect with depth_tap), and this one keeps none")
GO_TO_RIG_NO_DEPTH = ("go_to point walks to a point by the range the robot's depth camera measured to it: the trip's first capture "
                      "came with no depth for a view the navigator is shown")
GO_TO_SAME_LABEL = ("go_to point names a picture by its direction: two views the navigator is shown share one ({labels}), so one of "
                    "them could not be named")


_UNSEEN = object()      # go_to_refusal's executor not given: the plan's check and navigate before it connects one


def go_to_refusal(executor: Any = _UNSEEN) -> None:
    """Refused, naming why, when a run with go_to point cannot be made: while its words are switched off
    (``mapnav_agent.tools.go_to_offer_problems``; on since fw-42, for test rows); with an executor that keeps no depth (``executor``
    given: the trip's and navigate's check; the plan's has none, and the runner's plan checks the rig's depth by the contract's
    ``option_reads``)."""
    gate = agent_tools.go_to_offer_problems()
    if gate:
        raise Refused("go_to point: " + "; ".join(gate))
    if executor is not _UNSEEN and not getattr(executor, "keeps_depth", False):
        raise Refused(GO_TO_KEEPS_NO_DEPTH)


# The option arrival_mark (round 3 T8): off (the default), or depth: step's declaration carries a mark, a point in one picture of the
# last look, and stands only when the depth camera measures that point within the radius step's words state; farther, it is refused
# with the measured distance and the trip goes on (``trip_arrival_mark``). It needs a body whose rig has depth (the contract's
# ``option_reads``: the runner's plan checks the rig) and an executor that keeps it (``PointController.keeps_depth``: the trip refuses
# one that does not), and every view the navigator is shown must hold depth and a label of its own at the trip's first capture (the
# mark names a picture by its direction). It also refuses a radius that is not a number of meters with at most one decimal, and a
# cell whose own script declares in the plain form (``arrival_mark_refusal``). Nothing else of a run refuses it: every cell's step is
# map2world.step, whose primitives all run through the env's act, and it states nothing about the map, so any map, setting,
# map_text, working_map, position, odometry and go_to takes it. Behind its gate (``mapnav_agent.tools.ARRIVAL_MARK_WORDS_APPROVED``; its words approved for test rows, fw-45), asked
# first.
ARRIVAL_MARK_KEEPS_NO_DEPTH = ("arrival_mark depth measures a declaration's mark by the robot's depth camera: it needs an executor "
                               "that keeps the latest capture's depth (mapnav_toolkit.controller.connect with depth_tap), and this "
                               "one keeps none")
ARRIVAL_MARK_RIG_NO_DEPTH = ("arrival_mark depth measures a declaration's mark by the robot's depth camera: the trip's first capture "
                             "came with no depth for a view the navigator is shown")
ARRIVAL_MARK_SAME_LABEL = ("arrival_mark depth names a picture by its direction: two views the navigator is shown share one "
                           "({labels}), so one of them could not be named")


def arrival_mark_refusal(executor: Any = _UNSEEN, *, arrival_m: Any = None, cell: str | None = None) -> None:
    """Refused, naming why, when a run with arrival_mark depth cannot be made, in this order: while its words are switched off
    (``mapnav_agent.tools.arrival_mark_offer_problems``; on since fw-45, for test rows); with a radius that is not a number of meters
    with at most one decimal (``arrival_m`` given: navigate's check, through preflight, and the trip's; the runner's plan gives the
    harness no radius, ``mapnav_agent.tools.arrival_mark_radius_problem``, the review's N1); with a cell whose own script declares
    in the plain form (``cell`` given: the plan's check and navigate's, ``plain_declaring_cell``, the review's N3); with an executor
    that keeps no depth (``executor`` given: the trip's check; the runner's plan checks the rig's depth by ``option_reads``)."""
    gate = agent_tools.arrival_mark_offer_problems()
    if gate:
        raise Refused("arrival_mark depth: " + "; ".join(gate))
    if arrival_m is not None and agent_tools.arrival_mark_radius_problem(arrival_m):
        raise Refused(agent_tools.arrival_mark_radius_problem(arrival_m))
    if cell is not None and plain_declaring_cell(cell):
        raise Refused(ARRIVAL_MARK_PLAIN_CELL.format(cell=cell))
    if executor is not _UNSEEN and not getattr(executor, "keeps_depth", False):
        raise Refused(ARRIVAL_MARK_KEEPS_NO_DEPTH)


# A cell's own script (MIP's scripted endpoint: ``api.gateway_script``, the cell as MIP composes it) that declares arrival in the plain
# form, which the option refuses: such a trip never declares and spends its budget (the review's N3). Read from the cell itself, so no
# cell is named here; a cell without a script, or whose script declares nothing, is admitted.
ARRIVAL_MARK_PLAIN_CELL = ("arrival_mark depth refuses the plain declaration, and cell {cell}'s own script declares in that form: "
                           "under the option its trip would never declare")
SCRIPT_SCRIPT = """import json, sys
from hydra import compose, initialize_config_dir
from omegaconf import OmegaConf
from runner import resolve_experiment
from mip.core.paths import CONFIGS, REPO_ROOT
from mip.tools.map2world.tokens import SEAT
path = resolve_experiment(sys.argv[1])
with initialize_config_dir(config_dir=str(path.parent), version_base=None):
    cfg = compose(config_name=path.stem, overrides=[f"hydra.searchpath=[file://{CONFIGS},file://{REPO_ROOT / 'mip'}]", *SEAT])
print(json.dumps(OmegaConf.select(cfg, "api.gateway_script")))
"""


def cell_script(cell: str) -> list | None:
    """A cell's own scripted endpoint's script (``api.gateway_script``, as MIP composes the cell: the ``inside_table`` way,
    ``mip.tools.map2world.tokens``), as [[tool, args], ...]; None for a cell with none. The default cell runs a model and is not
    composed. Refused when MIP cannot compose the cell."""
    if cell == DEFAULT_CELL:
        return None
    env = mip_environment()
    try:
        done = subprocess.run([mip_python(), "-c", SCRIPT_SCRIPT, cell], cwd=MIP_CODE, env=env, capture_output=True, text=True,
                              timeout=COMPOSE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        raise Refused(f"cell {cell}: MIP did not compose it in {COMPOSE_TIMEOUT_S} s") from None
    lines = [line for line in done.stdout.strip().split("\n") if line]     # one JSON value on the last line
    if done.returncode != 0 or not lines:
        why = ([line for line in done.stderr.strip().split("\n") if line] or ["no answer"])[-1]
        raise Refused(f"cell {cell}: MIP cannot compose it ({why})")
    script = json.loads(lines[-1])
    return None if script is None else json.loads(script) if isinstance(script, str) else script


def plain_declaring_cell(cell: str) -> bool:
    """Whether a cell's own script has a step that declares arrival in the plain form (a text value)."""
    script = cell_script(cell) or []
    return any(tool == "step" and isinstance(args, dict) and any(
        isinstance(action, dict) and isinstance(action.get("declare_arrival"), str) for action in args.get("actions") or [])
        for tool, args in script)


# The briefing's line for step (MIP's prompts/fragments/map2world.yaml, ``step_line``, which every briefing of ours uses) names the
# plain declaration. Under arrival_mark depth the line is overridden on the command line with that one clause replaced by
# ``mapnav_agent.tools.ARRIVAL_MARK_STEP_LINE`` (the review's MF1); MIP's file stays byte for byte, and the rest of the line is its own.
STEP_LINE_FRAGMENTS = MIP_CODE / "mip" / "prompts" / "fragments" / "map2world.yaml"
PLAIN_DECLARATION_CLAUSE = ('{"declare_arrival": "<what shows you are there>"} = permanently end the episode, declaring you have '
                            'reached the destination.')


def marked_step_line(arrival_m: float) -> str:
    """MIP's ``step_line`` as its file holds it (its ${...} left for MIP to fill), its plain declaration's clause replaced by the
    marked one (``mapnav_agent.tools.arrival_mark_step_line``). ValueError when the file's line does not hold that clause once (ours:
    MIP's words moved)."""
    lines = [line for line in STEP_LINE_FRAGMENTS.read_text(encoding="utf-8").split("\n") if line.startswith("step_line: ")]
    if len(lines) != 1:
        raise ValueError(f"{STEP_LINE_FRAGMENTS} holds {len(lines)} step_line lines, not one")
    line = json.loads(lines[0][len("step_line: "):])         # a YAML double-quoted scalar of JSON's escapes alone
    if line.count(PLAIN_DECLARATION_CLAUSE) != 1:
        raise ValueError(f"MIP's step_line does not hold its plain declaration's clause once: {line!r}")
    return line.replace(PLAIN_DECLARATION_CLAUSE, agent_tools.arrival_mark_step_line(arrival_m))


# The option map_gap (round 3 T12): off (the default: every word as before), stated (the briefing's paragraph on the map and the robot's
# place, the one after the request, starts with the gap sentence, ``mapnav_agent.tools.MAP_GAP_SENTENCE``, a line of its own before
# the sentence on where the robot is on the map, so that a given fact, setting K's start, stands after it as an assertion), or
# stated_reading (that, and observe's map turn names the map's reading as a reading, ``mapnav_agent.tools.MAP_GAP_READING``, in the
# place of the line ``this is the topological map of your map:`` before it; the reading itself is sent as before, byte for byte).
# The briefing is the variant's own (MIP's file stays byte for byte): its ``system`` text, read from the file, with the one line added,
# passed as the override ``prompts.system`` (``map_gap_system``). Refused (``map_gap_refusal``): while its words are switched off
# (``mapnav_agent.tools.MAP_GAP_WORDS_APPROVED``; its words approved for test rows, fw-47), asked first; a withheld map (no map to
# speak of); stated_reading where the map turn sends no reading (a blank map, O40/O70: the white picture alone; map_text none); and
# stated_reading with a routes cell (``MAP_GAP_ROUTES``, below). A blank map takes stated: the blank rung is the
# shown rung but for the picture (O40), so its briefing says what the shown run's says (the coordinator's ruling, 16 Nov 2026). The
# reading's words are the same line before the parse's JSON, before the working map's list (map_text list and list_xy) and in an
# owned-map run (working_map graph, whose map turn is the main row's), so stated_reading takes every map_text that sends a reading.
# Nothing else of a run refuses it: any setting and other option, and any cell (stated_reading: any but the routes cells).
MAP_GAP_VALUES = ("off", "stated", "stated_reading")
MAP_GAP_WITHHELD = ("map_gap {value} tells the agent that its map may differ from the place: a run that withholds the map has no map "
                    "to speak of")
# The routes ablation's cells (fw-22): their routes start at the last localize, on mip_nav's own parse. Their own words (the cell's
# observe target and the env's routes refusals) call the reading "your topological map": under stated_reading one request would name
# it two ways, so that value is refused with them (the T12 review's S1); stated is not.
ROUTES_CELLS = ("map2world_routes", "map2world_free_routes")
MAP_GAP_ROUTES = ("map_gap stated_reading names the map's reading as a reading, and cell {cell}'s own words (its routes target and "
                  "their refusals) call it 'your topological map': one request would name the reading two ways")
MAP_GAP_NO_READING = ("map_gap stated_reading names the map's reading as a reading: under {cause} the map turn sends no reading (it "
                      "needs map_condition shown and map_text parse, list or list_xy)")
BRIEFINGS = MIP_CODE / "mip" / "prompts"
REQUEST_LINE = '"{instruction}"'          # the briefing's line of the request, which MIP fills per trip


def map_gap_refusal(value: str, *, map_condition: str, map_text: str, cell: str | None = None) -> None:
    """Refused, naming why, when a run with map_gap ``value`` cannot be made, in this order: while its words are switched off
    (``mapnav_agent.tools.map_gap_offer_problems``); with a withheld map; stated_reading where the map turn sends no reading (a blank
    map, then map_text none; ``MAP_GAP_NO_READING`` names which); stated_reading with a routes cell (``cell``, ``MAP_GAP_ROUTES``).
    Nothing for off. The plan's check, navigate and the trip each ask it, in the same words."""
    if value == MAP_GAP_VALUES[0]:
        return
    if value not in MAP_GAP_VALUES:
        raise ValueError(f"map_gap is one of {list(MAP_GAP_VALUES)}, not {value!r}")
    gate = agent_tools.map_gap_offer_problems()
    if gate:
        raise Refused(f"map_gap {value}: " + "; ".join(gate))
    if map_condition == "withheld":
        raise Refused(MAP_GAP_WITHHELD.format(value=value))
    if value == "stated_reading" and map_condition == "blank":
        raise Refused(MAP_GAP_NO_READING.format(cause="map_condition blank"))
    if value == "stated_reading" and map_text not in READING_TEXTS:
        raise Refused(MAP_GAP_NO_READING.format(cause=f"map_text {map_text}"))
    if value == "stated_reading" and cell in ROUTES_CELLS:
        raise Refused(MAP_GAP_ROUTES.format(cell=cell))


# The map reader (W7, the contract's reader_option): model (the default, a model's reading of the picture) or drawn (the map's exact text
# from the record of its drawing, mapnav_toolkit.map_parse.DRAWN_STEP). drawn is refused where the map turn sends no reading (a withheld
# or blank map, map_text none), with map_gap stated_reading, whose line names the reading as made from the picture alone, and with
# working_map graph, whose tool's description calls the map's text "the reading of the map you were sent": words true for drawn wait
# for the owner's yes (reports/W7_map_text.md, Words for the owner), and until then no drawn run sends a word that is not.
MAP_READERS = ("model", "drawn")
MAP_READER_NO_READING = "map_reader drawn chooses whose reading the map turn sends: under {cause} it sends none"
MAP_READER_STATED = ("map_reader drawn with map_gap stated_reading: that line names the reading as made from the picture alone, which "
                     "the drawn text is not")
MAP_READER_GRAPH = ("map_reader drawn with working_map graph: the map tool's description calls the map's text a reading of the map, "
                    "which the drawn text is not")


def map_reader_refusal(value: str, *, map_condition: str, map_text: str, map_gap: str, working: str = "off") -> None:
    """Refused, naming why, when a run with map_reader ``value`` cannot be made: drawn where the map turn sends no reading (a withheld
    or blank map, then map_text none), drawn with map_gap stated_reading and drawn with working_map (``working``) graph. Nothing for
    model."""
    if value == MAP_READERS[0]:
        return
    if value not in MAP_READERS:
        raise ValueError(f"map_reader is one of {list(MAP_READERS)}, not {value!r}")
    if map_condition != "shown":
        raise Refused(MAP_READER_NO_READING.format(cause=f"map_condition {map_condition}"))
    if map_text not in READING_TEXTS:
        raise Refused(MAP_READER_NO_READING.format(cause=f"map_text {map_text}"))
    if map_gap == "stated_reading":
        raise Refused(MAP_READER_STATED)
    if working == "graph":
        raise Refused(MAP_READER_GRAPH)


def briefing_system(variant: str) -> str:
    """A briefing variant's ``system`` text as its file holds it (its ${...} left for MIP to fill): the file's literal block scalar
    (``system: |``, two spaces in, its last line's newline kept and trailing blank lines dropped, as YAML reads it; a test holds it to
    YAML itself). ValueError when the file holds no such block once (ours: MIP's layout moved)."""
    lines = (BRIEFINGS / f"{variant}.yaml").read_text(encoding="utf-8").split("\n")
    starts = [i for i, line in enumerate(lines) if line == "system: |"]
    if len(starts) != 1:
        raise ValueError(f"{variant}.yaml holds {len(starts)} 'system: |' lines, not one")
    block = []
    for line in lines[starts[0] + 1:]:
        if line and not line.startswith("  "):
            break
        block.append(line[2:])
    while block and not block[-1]:
        block.pop()
    return "\n".join(block) + "\n"


def map_gap_system(variant: str) -> str:
    """The variant's ``system`` text (``briefing_system``) with the gap sentence (``mapnav_agent.tools.MAP_GAP_SENTENCE``) as a line of
    its own at the start of the paragraph after the request, directly before the sentence on where the robot is on the map, in every
    briefing that shows a map (U, K, the oracle level, the owned map's two; a blank map's briefing is the shown one's). ValueError for the no-map briefing, while the words are switched off, and when the
    request's line is not there once with a paragraph after it (ours: MIP's layout moved)."""
    if variant == NO_MAP_VARIANT:
        raise ValueError("the map gap's sentence is of a map the briefing shows: the no-map briefing shows none")
    gate = agent_tools.map_gap_offer_problems()
    if gate:
        raise ValueError("; ".join(gate))
    lines = briefing_system(variant).split("\n")
    if lines.count(REQUEST_LINE) != 1:
        raise ValueError(f"{variant}.yaml's system text holds its request's line {lines.count(REQUEST_LINE)} times, not once")
    at = lines.index(REQUEST_LINE) + 2           # the paragraph after the request: a blank line, then its lines
    if not (at < len(lines) and lines[at - 1] == "" and lines[at]):
        raise ValueError(f"{variant}.yaml's system text has no paragraph after its request's line")
    return "\n".join([*lines[:at], agent_tools.MAP_GAP_SENTENCE, *lines[at:]])


def map_gap_record(value: str) -> dict:
    """result.json's ``map_gap`` of a run with the map gap: its value and the sha256 of its words
    (``mapnav_agent.tools.map_gap_model_words_sha256``)."""
    return {"value": value, "words_sha256": agent_tools.map_gap_model_words_sha256()}


# The option trip_rules (round 3 T22): untold (the default: every word as before) or told (the briefing's rules gain one line, directly
# after the arrival rule's, ``mapnav_agent.tools.TRIP_RULES_LINE``: there is a walk limit, it grows with the true length of the
# shortest route from the start, and going too far outside the task's area ends the episode too; no number of either is told; and a
# step the step's check refuses whole, before any action runs, ends with ``mapnav_agent.tools.TRIP_RULES_NOTHING_DONE``, the env's
# ``check``). The briefing is the variant's own (MIP's file stays byte for byte): its ``system`` text, read from the file, with the line
# added (``trip_rules_system``), passed as the override ``prompts.system``, with the map gap's line too when both are chosen
# (``briefing_override``). Refused (``trip_rules_refusal``): while its words are switched off (``mapnav_agent.tools.
# TRIP_RULES_WORDS_APPROVED``, closed: nobody has approved them), asked first; and a run whose walk is bounded by the harness's own
# ledger (a hand run without --caps, or with a walk cap that is a number): that bound is a fixed number, not the route's, so the line
# would be false of it. The runner gives every run the walk cap null (the simulator's alone, O31): that run's walk limit is the
# simulator's, which under the cap table depends on the route; a runner run whose --caps gives a walk cap as a number has a fixed one
# the method side cannot tell from the table's (its run.json withholds both), so this check cannot refuse it: the runner's plan does
# (the contract's walk_rule_options, ``mapnav_runner.episode.make_spec``: WALK-RULE-NEEDED).
TRIP_RULES_VALUES = ("untold", "told")
TRIP_RULES_OWN_LIMIT = ("trip_rules told tells the agent that its walk limit depends on the true length of the shortest route: this run's "
                        "walk is bounded by the harness's own ledger, a fixed number (a hand run without --caps, or --caps with a "
                        "walk cap that is not null), so the line would be false of it; give --caps with the walk cap null, as the "
                        "runner does")
RULE_ARRIVAL_LINE = "${prompts.fragments.rule_arrival}"      # the briefing's line of the arrival rule, as every variant file holds it


def trip_rules_refusal(value: str, *, own_walk_limit: bool = False) -> None:
    """Refused, naming why, when a run with trip_rules ``value`` cannot be made, in this order: while its words are switched off
    (``mapnav_agent.tools.trip_rules_offer_problems``); with a walk the harness's own ledger bounds (``own_walk_limit``,
    ``TRIP_RULES_OWN_LIMIT``: navigate and the trip know it, the plan's options do not). Nothing for untold. The plan's check,
    navigate and the trip each ask it, in the same words."""
    if value == TRIP_RULES_VALUES[0]:
        return
    if value not in TRIP_RULES_VALUES:
        raise ValueError(f"trip_rules is one of {list(TRIP_RULES_VALUES)}, not {value!r}")
    gate = agent_tools.trip_rules_offer_problems()
    if gate:
        raise Refused(f"trip_rules {value}: " + "; ".join(gate))
    if own_walk_limit:
        raise Refused(TRIP_RULES_OWN_LIMIT)


def trip_rules_system(system: str) -> str:
    """A briefing's ``system`` text with the trip rules' line (``mapnav_agent.tools.TRIP_RULES_LINE``) as a line of its own directly
    after the arrival rule's line (``RULE_ARRIVAL_LINE``), in every variant (the no-map briefing too: its trip has the same limits).
    ValueError while the words are switched off, and when that line is not there once (ours: MIP's layout moved)."""
    gate = agent_tools.trip_rules_offer_problems()
    if gate:
        raise ValueError("; ".join(gate))
    lines = system.split("\n")
    if lines.count(RULE_ARRIVAL_LINE) != 1:
        raise ValueError(f"the briefing's system text holds its arrival rule's line {lines.count(RULE_ARRIVAL_LINE)} times, not once")
    at = lines.index(RULE_ARRIVAL_LINE) + 1
    return "\n".join([*lines[:at], agent_tools.TRIP_RULES_LINE, *lines[at:]])


def briefing_override(variant: str, *, map_gap: str = "off", trip_rules: str = "untold", route_form: str = "list") -> str | None:
    """The briefing's ``system`` text a run passes as the override ``prompts.system``, or None for the variant's own (every option at
    its default, so the command line is as before): the map gap's (``map_gap_system``) when chosen, else the file's
    (``briefing_system``), with the trip rules' line (``trip_rules_system``) when told; or, for a Phase 0.5 arm (``route_form`` not
    list), the start and its route row's own with the arm's paragraph (``mip_nav.route_form.route_form_system``), which takes neither
    of the other two (ValueError)."""
    if route_form not in ROUTE_FORM_VALUES:
        raise ValueError(f"route_form is one of {list(ROUTE_FORM_VALUES)}, not {route_form!r}")
    if route_form != ROUTE_FORM_VALUES[0]:
        if variant != "map2world_k_route" or map_gap != MAP_GAP_VALUES[0] or trip_rules != TRIP_RULES_VALUES[0]:
            raise ValueError(f"route_form {route_form} rewrites the start and its route row's briefing alone, with no map gap and the "
                             f"trip rules untold (variant {variant}, map_gap {map_gap}, trip_rules {trip_rules})")
        return route_form_system(briefing_system(variant), route_form)
    if map_gap not in MAP_GAP_VALUES:
        raise ValueError(f"map_gap is one of {list(MAP_GAP_VALUES)}, not {map_gap!r}")
    if trip_rules not in TRIP_RULES_VALUES:
        raise ValueError(f"trip_rules is one of {list(TRIP_RULES_VALUES)}, not {trip_rules!r}")
    if map_gap == MAP_GAP_VALUES[0] and trip_rules == TRIP_RULES_VALUES[0]:
        return None
    system = briefing_system(variant) if map_gap == MAP_GAP_VALUES[0] else map_gap_system(variant)
    return system if trip_rules == TRIP_RULES_VALUES[0] else trip_rules_system(system)


def trip_rules_record(value: str) -> dict:
    """result.json's ``trip_rules`` of a run with the trip rules told: its value and the sha256 of its words
    (``mapnav_agent.tools.trip_rules_model_words_sha256``)."""
    return {"value": value, "words_sha256": agent_tools.trip_rules_model_words_sha256()}


def working_map_refusal(*, map_text: str, localize: bool, cell: str, oracle: bool = False) -> None:
    """Refused, naming why, when a run with working_map on cannot be made: while the loop's switch is off (on since fw-35; the
    harness asks ``mapnav_agent.tools.working_map_loop_offer_problems`` itself; the list's gate is ``working_map_gate``); without
    map_text list or list_xy (a list needs a shown map, ``LIST_NEEDS_SHOWN``, so a blank or withheld map is refused before this); without localize; with a cell that serves a tool of its own (``cell_tools``);
    at the oracle level (``oracle``: the trip and navigate know it, the runner's plan does not). In that order; the cell is
    composed last."""
    gate = agent_tools.working_map_loop_offer_problems()
    if gate:
        raise Refused("working_map on: " + "; ".join(gate))
    if map_text not in MAP_LIST_TEXTS:
        raise Refused(WORKING_MAP_NEEDS.format(need=WORKING_MAP_NEED_LIST))
    if not localize:
        raise Refused(WORKING_MAP_NEEDS.format(need=WORKING_MAP_NEED_LOCALIZE))
    if oracle:
        raise Refused(WORKING_MAP_ORACLE)
    tools = cell_tools(cell)
    if tools:
        raise Refused(WORKING_MAP_NEEDS.format(need=WORKING_MAP_NEED_CELL.format(cell=cell, tools=", ".join(tools))))


def map_view_record(map_text: str, text: str) -> dict:
    """result.json's ``map_view`` of a run that sends the list: its value, the sha256 of the list as sent (UTF-8) and of
    the words it is written in (``working_map_text.list_words_sha256``)."""
    import hashlib
    from mapnav_toolkit.working_map_text import list_words_sha256
    return {"text": map_text, "sha256": hashlib.sha256(text.encode("utf-8")).hexdigest(),
            "words_sha256": list_words_sha256()}


class MipNavTrip:
    """One trip. ``seat``: who runs the navigator (``Seat``), closed with the trip; ``cell``: the experiment MIP runs; ``executor``: the shared point controller; ``map_path``: the level's map, None when the run withholds
    it; ``map_blank``: the map all white at its size (O40; the briefing stays the shown run's); ``map_topology``: a shown map's parse, sent
    after its picture (O70); ``start_pose``: setting K's start pose on the map; ``arrival_m``: the radius the words state; ``view_size``: a
    key of ``env.VIEW_SIZES``; ``cameras``: the navigator's (None: all); ``sees``: its declaration for this run (None: the contract's);
    ``tool_input``: the run's type of input, what its outside tools may read (``config.tool_input_option``'s values for ``env.TOKENS``, O83);
    ``ledger``: the run ledger (None offline); ``oracle``: a labelled oracle row's channel, read through the relay, given with a map and
    no start pose; ``oracle_row``: which row (``ORACLE_ROWS``; None with an oracle: the oracle level, ``ORACLE_POSE``): the start and its
    route row reads its start pose and its route once, here, before any step; ``card``: the told robot's card
    (``mapnav_toolkit.robot_card.RobotCard``), which the briefing's card version tells (None: the first version, "a small robot"), its
    declared limits only with ``show_limits``; ``step_actions``: the optional step actions step offers (``mapnav_agent.tools.
    OPTIONAL_STEP_ACTIONS``: localize, fw-19 in P24's point form, which needs a map picture; declare_unreachable, fw-20; the command
    offers both by default, ``cli.DEFAULT_STEP_ACTIONS``, and a trip made here none unless asked); ``map_text``: parse, or none for the
    picture-only ablation (P24 B2: no parse, ``map_topology`` None), or list / list_xy (``MAP_LIST_TEXTS``: the parse read as for parse,
    its map turn sending the working map's compact list in place of the JSON; Refused while the working map's gate is closed);
    ``map_list``: that list as the command made it (``build_map_list``; None: made here from ``map_topology`` and the map picture);
    ``map_base``: its base as the command made it (``build_map_base``; None: made here), also the owned map's seed under
    ``working_graph``, of any reading text (``READING_TEXTS``; under parse the map turn is the main row's, byte for byte, P31 G3);
    ``overrides``: more of the runner's command line (a test's script); ``map_reading``: the run's map-reading stage
    (``mapnav_toolkit.map_parse.MapReading.record``, P24), written into result.json (None: a hand-made trip names none); ``position``:
    off, or tracked (P35: the at in ``step_actions`` in localize's place, ``trip_position.TripPosition``; Refused while its words are
    switched off and by ``tracked_position_refusal``'s needs, before any record); ``odometry``: off, or line (round 3 T3:
    ``trip_odometry.TripOdometry``; Refused while its words are switched off, before any record); ``go_to``: off, or point (round 3
    T5: give ``go_to`` in ``step_actions``, ``trip_go_to``; Refused while its words are switched off and with an executor that keeps
    no depth, before any record); ``arrival_mark``: off, or depth (round 3 T8: the declaration carries a mark the harness measures,
    ``trip_arrival_mark``; Refused while its words are switched off and with an executor that keeps no depth, before any record);
    ``map_gap``: off, stated or stated_reading (round 3 T12: the briefing tells the agent its map may differ from the place, and under
    stated_reading the map turn names the reading as a reading; Refused by ``map_gap_refusal``, before any record); ``trip_rules``:
    untold or told (round 3 T22: the briefing tells the agent the rules that end a trip, and a step refused whole says nothing in it
    was done; Refused by ``trip_rules_refusal``, before any record, with a ledger whose walk is bounded too)."""

    def __init__(self, *, request: str, seat: Seat, cell: str = DEFAULT_CELL, executor: Any, trip_dir: str | Path, budgets: MipNavBudgets = MipNavBudgets(),
                 map_path: str | Path | None = None, map_blank: bool = False, map_topology: str | Path | None = None, map_text: str = "parse",
                 start_pose: Mapping[str, Any] | None = None, arrival_m: float, view_size: str = "640x360",
                 cameras: Sequence[str] | None = None, sees: Sequence[str] | None = None, tool_input: str = DEFAULT_TOOL_INPUT,
                 ledger: Any = None, role_info: Mapping[str, Any] | None = None,
                 run_info: Mapping[str, Any] | None = None, clock: Callable[[], float] = time.monotonic, oracle: Any = None,
                 card: Any = None, show_limits: bool = False, step_actions: Sequence[str] = (), overrides: Sequence[str] = (),
                 map_reading: Mapping[str, Any] | None = None, map_list: str | None = None, map_base: Any = None,
                 working_map: bool = False, working_graph: bool = False, position: str = "off", odometry: str = "off",
                 go_to: str = "off", arrival_mark: str = "off", map_gap: str = "off", trip_rules: str = "untold",
                 oracle_row: str | None = None, route_form: str = "list", ask_where: int = 0):
        localizer_refusal(cell)
        if cell in LOCALIZER_CELLS and not (run_info or {}).get("episode_id"):
            raise Refused("localizer cells need run_info.episode_id (and repeat, default 0) for paired drift seeds")
        if isinstance(arrival_m, bool) or not float(arrival_m) > 0:
            raise ValueError(f"the arrival radius the words state is a positive number of meters, not {arrival_m!r}")
        if map_blank and map_path is None:
            raise ValueError("a blank map takes the size of the map it replaces: give map_path")
        if map_text not in MAP_TEXTS:
            raise ValueError(f"map_text is one of {list(MAP_TEXTS)}, not {map_text!r}")
        working_map_gate(map_text)           # Refused while the working map's switch is off (P30, fw-35)
        if map_text in MAP_LIST_TEXTS and (map_path is None or map_blank):
            raise Refused(LIST_NEEDS_SHOWN.format(map_text=map_text))
        if (map_topology is not None) != (map_path is not None and not map_blank and map_text in READING_TEXTS):
            raise ValueError("a shown map's turn sends its parse, and a run that shows no map or chooses map_text none reads none (O70, "
                             "P24 B2): give map_topology with a shown map of map_text parse, list or list_xy and with nothing else")
        if map_list is not None and (map_topology is None or map_text not in MAP_LIST_TEXTS):
            raise ValueError("a list is sent only by a shown map's turn of map_text list or list_xy: give map_list with map_topology")
        if map_base is not None and (map_topology is None or not (map_text in MAP_LIST_TEXTS or working_graph)):
            raise ValueError("a base is of a shown map's reading sent as a list or seeding the owned map: give map_base with map_topology "
                             "and map_text list or list_xy, or with working_graph")
        self.working_map = bool(working_map)       # the option on: the frozen map (P30)
        self.working_graph = bool(working_graph)   # the option graph: the owned map (P31)
        if self.working_map and self.working_graph:
            raise ValueError("working_map is off, on or graph: a trip keeps the frozen map or the owned map, not both")
        self.working_option = "graph" if self.working_graph else "on" if self.working_map else "off"
        named = [o for o in overrides if "map2world.map" in str(o) or "prompts.tools.map" in str(o) or "map_line" in str(o)]
        if named and not self.working_graph:    # the map tool by a raw override: only the trip's own, for a graph run
            raise ValueError(f"overrides name the owned map's tool {named}: it is offered by working_graph alone")
        named = [o for o in overrides if ODOMETRY_TOOL_REF in str(o) or "prompts.tools.odometry" in str(o)]
        if named and odometry != "tool":        # likewise the odometry tool: only the trip's own, for odometry=tool
            raise ValueError(f"overrides name the odometry tool {named}: it is offered by odometry=tool alone")
        if isinstance(ask_where, bool) or str(ask_where) not in ASK_WHERE_VALUES:
            raise ValueError(f"ask_where is one of {list(ASK_WHERE_VALUES)}, not {ask_where!r}")
        self.ask_where = int(ask_where)
        named = [o for o in overrides if ASK_WHERE_TOOL_REF in str(o) or "prompts.tools.ask_where" in str(o)]
        if named and not self.ask_where:        # likewise the ask_where tool: only the trip's own, for ask_where 1 or more
            raise ValueError(f"overrides name the ask_where tool {named}: it is offered by ask_where alone")
        if self.working_map:                 # Refused, naming why, before any record (working_map_refusal)
            working_map_refusal(map_text=map_text, localize=LOCALIZE in step_actions,
                                cell=cell, oracle=oracle is not None)
        if self.working_graph:               # likewise (working_graph_refusal)
            working_graph_refusal(map_text=map_text, shown=map_path is not None and not map_blank, localize=LOCALIZE in step_actions,
                                  cell=cell, oracle=oracle is not None)
        if position not in POSITION_VALUES:
            raise ValueError(f"position is one of {list(POSITION_VALUES)}, not {position!r}")
        self.position = position
        if position == "tracked":            # Refused, naming why, before any record (tracked_position_refusal)
            tracked_position_refusal(shown=map_path is not None and not map_blank,
                                     localize=agent_tools.AT in step_actions,
                                     working=self.working_option, cell=cell, oracle=oracle is not None, start_pose=start_pose is not None)
        if odometry not in ODOMETRY_VALUES:
            raise ValueError(f"odometry is one of {list(ODOMETRY_VALUES)}, not {odometry!r}")
        self.odometry = odometry
        if odometry == "line":               # Refused while its words are switched off, before any record (odometry_refusal)
            odometry_refusal()
        elif odometry == "tool":             # likewise the odometry tool (odometry_tool_refusal)
            odometry_tool_refusal()
        if go_to not in GO_TO_VALUES:
            raise ValueError(f"go_to is one of {list(GO_TO_VALUES)}, not {go_to!r}")
        self.go_to = go_to
        if go_to == "point":                 # Refused while its words are switched off, or with no depth kept, before any record
            go_to_refusal(executor)
        if (agent_tools.GO_TO in step_actions) != (go_to == "point"):
            raise ValueError("step offers go_to exactly when the option go_to is point")
        if arrival_mark not in ARRIVAL_MARK_VALUES:
            raise ValueError(f"arrival_mark is one of {list(ARRIVAL_MARK_VALUES)}, not {arrival_mark!r}")
        self.arrival_mark = arrival_mark
        if arrival_mark == "depth":          # Refused while its words are switched off, with no depth kept, or with a radius it cannot
            arrival_mark_refusal(executor, arrival_m=arrival_m)     # judge by, before any record
        if map_gap not in MAP_GAP_VALUES:
            raise ValueError(f"map_gap is one of {list(MAP_GAP_VALUES)}, not {map_gap!r}")
        self.map_gap = map_gap               # Refused while its words are switched off, and by its needs, before any record
        map_gap_refusal(map_gap, map_condition="withheld" if map_path is None else "blank" if map_blank else "shown", map_text=map_text,
                        cell=cell)
        if trip_rules not in TRIP_RULES_VALUES:
            raise ValueError(f"trip_rules is one of {list(TRIP_RULES_VALUES)}, not {trip_rules!r}")
        self.trip_rules = trip_rules         # Refused while its words are switched off, and with the ledger's own walk bound, before any record
        trip_rules_refusal(trip_rules, own_walk_limit=getattr(getattr(ledger, "limits", None), "max_distance_m", None) is not None)
        if (agent_tools.AT in step_actions) != (position == "tracked") or (agent_tools.AT in step_actions and LOCALIZE in step_actions):
            raise ValueError("step offers the at exactly when position is tracked, and then no localize")
        if any(name in step_actions for name in agent_tools.WORKING_MAP_ACTIONS) != self.working_map or (
                self.working_map and not all(name in step_actions for name in agent_tools.WORKING_MAP_ACTIONS)):
            raise ValueError(f"step offers {', '.join(agent_tools.WORKING_MAP_ACTIONS)} together, exactly when working_map is on")
        served = tool_input_option(tuple(TOKENS.values())).values
        if tool_input not in served:
            raise ValueError(f"the run's type of input is one of {list(served)}, not {tool_input!r}")
        if show_limits and card is None:
            raise ValueError("the card's limits are shown only with a card")
        if oracle is not None and (map_path is None or start_pose is not None):
            raise ValueError("the oracle level tells a position on a map, and is a setting of its own: give its channel with a map and "
                             "with no start pose")
        self.step_actions = offered_step_actions(step_actions)        # ValueError for a name that is not one
        if LOCALIZE in self.step_actions and map_path is None:
            raise ValueError("localize names a point on the map picture: give map_path (a shown or blank map)")
        self.map_text = map_text
        self.picture: tuple[int, int] | None = None     # the map picture's size as sent (run, from map_picture): localize's frame
        self.request, self.seat, self.executor, self.budgets, self.cell = request, seat, executor, budgets, cell
        self.parse_text = None if map_topology is None else Path(map_topology).read_bytes().decode("utf-8")     # byte for byte
        self.map_list = None            # the working map's compact list a run of map_text list or list_xy sends in place of parse_text
        self.map_base = None            # its base (``build_map_base``): the working map's, under working_map on; the owned map's seed under graph
        if map_topology is not None and (map_text in MAP_LIST_TEXTS or self.working_graph):
            if map_base is None and (map_list is None or self.working_map or self.working_graph):
                map_base = build_map_base(map_text, Path(map_topology).read_bytes(), None, map_sent_picture(map_path),
                                          graph=self.working_graph)
            elif self.working_graph:     # a base the command made: the seed's rules held all the same, before any record
                graph_seed_refusal(map_base)
            self.map_base = map_base
            if map_text in MAP_LIST_TEXTS:      # under parse the map turn sends parse_text, byte for byte (P31 G3)
                self.map_list = map_list if map_list is not None else map_list_text(map_text, map_base)
        self.map_path, self.map_blank, self.start_pose, self.arrival_m = map_path, bool(map_blank), start_pose, float(arrival_m)
        self.oracle, self.reads = oracle, 0
        if oracle is None and oracle_row is not None:
            raise ValueError("a labelled oracle row is read through its channel: give oracle_row with oracle")
        self.oracle_row = None if oracle is None else (oracle_row or ORACLE_POSE)
        if self.oracle_row not in (None, *ORACLE_ROWS):
            raise ValueError(f"mip_nav's labelled oracle rows are {list(ORACLE_ROWS)}, not {self.oracle_row!r}")
        self.told_route: str | None = None     # the start and its route row's route, read below
        self.card, self.show_limits = card, bool(show_limits)
        self.map_reading = None if map_reading is None else dict(map_reading)     # its map-reading stage (P24), as the command read it
        self.setting = self.oracle_row if oracle is not None else "U" if start_pose is None else "K"
        ask_where_refusal(self.ask_where, self.setting,     # its gate, its map, its row and the row's question: before any record
                          map_condition="withheld" if map_path is None else "blank" if self.map_blank else "shown")
        if sees is None:                # the contract's declaration for this run (one home: cli.NAVIGATOR)
            from .cli import CONTRACT
            sees = CONTRACT.sees_in(ROLE, {"map_condition": self.map_word, "working_map": self.working_option, "go_to": self.go_to,
                                           "arrival_mark": self.arrival_mark, "odometry": self.odometry,
                                           "ask_where": str(self.ask_where)}, setting=self.setting)
        self.view_size, self.cameras, self.sees, self.ledger = view_size, cameras, tuple(sees), ledger
        if self.oracle_row == ORACLE_START_ROUTE:      # both once, now, at t = 0: before the first step, as setting K's start is given
            missing = [name for name in ("start_pose", "told_route") if name not in self.sees]
            if missing:
                raise ValueError(f"the start and its route row shows {missing}: its declaration must hold them")
            told = oracle.read("start_pose")
            self.start_pose = {key: float(told[key]) for key in START_POSE_KEYS}
            self.told_route = str(oracle.read("route"))
            self.reads += 2
            if not self.told_route.strip():
                raise ValueError("the relay told an empty route")
        if route_form not in ROUTE_FORM_VALUES:
            raise ValueError(f"route_form is one of {list(ROUTE_FORM_VALUES)}, not {route_form!r}")
        self.route_form = route_form         # Refused while its words are switched off, and by its needs, before any record
        route_form_refusal(route_form, setting=self.setting, map_condition=self.map_word, map_text=map_text, map_gap=map_gap,
                           trip_rules=trip_rules)
        self.route_line = None               # route_form drawn: the told route's line on the map picture (Phase 0.5, arm A)
        if route_form == "drawn":
            if self.parse_text is None:
                raise Refused("route_form drawn draws the told route's named points where the method's reading places them: it "
                              "needs map_text parse")
            self.route_line = told_route_line_of(self.told_route, self.parse_text, self.start_pose)
        self.tool_input = tool_input
        limits = getattr(ledger, "limits", None)
        self.max_calls = int(limits.max_model_calls if limits is not None else BudgetLimits().max_model_calls)
        self.max_wall_s, self.max_cost_usd = getattr(limits, "max_wall_s", None), getattr(limits, "max_cost_usd", None)
        self.role_info = dict(role_info or {"model": seat.model, "backend": seat.backend, "effort": seat.effort})
        self.run_info, self.clock, self.overrides = dict(run_info or {}), clock, list(overrides)
        self.dir = Path(trip_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.events = EventLog(self.dir / "events.jsonl", clock, harness=HARNESS_NAME)    # mapnav.events/1
        self.calls = 0                  # the model calls seen so far
        self._tool_stop: int | None = None  # an open tool keeps its event context while the recorder advances

    def stop(self) -> int:
        """An executing tool's event context, otherwise the latest model call."""
        active = getattr(self, "_tool_stop", None)
        return self.calls if active is None else active

    @property
    def map_turn_text(self) -> str | None:
        """What the map turn sends after the picture (``env.map``'s ``topology``): the working map's list under map_text list or list_xy,
        else the parse byte for byte; None without a parse."""
        return self.map_list if self.map_list is not None else self.parse_text

    @property
    def map_turn_head(self) -> str | None:
        """Under map_gap stated_reading, the words the map turn puts before its reading in the place of the line observe's own words
        put there (``mapnav_agent.tools.MAP_GAP_READING``, given as ``env.map``'s ``topology_head``); None otherwise."""
        return agent_tools.MAP_GAP_READING if getattr(self, "map_gap", "off") == "stated_reading" else None

    @cached_property
    def topology(self) -> Any:
        """The parse the model is sent, read once as ``mapnav_toolkit.maps.MapTopology`` (a wrapped hm3-map-1 parse or a raw one, as
        ``TopoTools.load`` reads it): the one reading of it that localize's ids and the routes tool share. None without a parse."""
        if self.parse_text is None:
            return None
        from mapnav_toolkit.maps import MapTopology
        from mapnav_toolkit.contracts import strict_json_loads
        return MapTopology.from_dict(strict_json_loads(self.parse_text))

    def nearest_node(self, map_point: Sequence[float]) -> str | None:
        """The node of the parse the model is sent nearest a localized map point (``nearest_node``); None without a parse or a picture."""
        return nearest_node(self.topology, self.picture, map_point)

    @cached_property
    def routes_topo(self) -> Any:
        """The parse as ``mapnav_toolkit.topo.TopoTools`` (drawn costs on the map's size), for the routes ablation's tool (fw-22)."""
        from PIL import Image
        from mapnav_toolkit.topo import TopoTools
        if self.map_path is None:
            return TopoTools(self.topology, None)
        with Image.open(self.map_path) as image:
            return TopoTools(self.topology, image.size)

    @property
    def tools(self) -> tuple[str, ...]:
        """The tools the navigator is offered: observe and step, and under working_map graph the map tool, under odometry tool the
        odometry tool and under ask_where (1 or more) the ask_where tool (the contract's ``option_tools``)."""
        from .cli import CONTRACT
        return CONTRACT.tools_in(ROLE, {"working_map": self.working_option, "odometry": getattr(self, "odometry", "off"),
                                        "ask_where": str(getattr(self, "ask_where", 0))})

    @property
    def go_to_numbers(self) -> tuple[float, float] | None:
        """Under go_to point: (its longest walk, its stop distance), as step's sentence states them and the env runs them: the trip's
        longest walk held to the controller's approach cap (``WalkLimits.approach_cap_m``), and the controller's own stop distance
        (``ControllerParams.default_stop_distance_m``). None under go_to off."""
        if getattr(self, "go_to", "off") != "point":
            return None
        from mapnav_toolkit.controller import ControllerParams, WalkLimits
        limits = getattr(self.executor, "limits", None) or WalkLimits()
        params = getattr(self.executor, "params", None) or ControllerParams()
        return min(float(self.budgets.longest_walk_m), float(limits.approach_cap_m)), float(params.default_stop_distance_m)

    @property
    def map_word(self) -> str:
        return ("blank" if self.map_blank else "shown") if self.map_path is not None else "withheld"

    @property
    def robot_words(self) -> dict:
        """What the briefing tells of the robot, for the records: its prompt version and the card's identity (none in the first version)."""
        if self.card is None:
            return {"version": SMALL_ROBOT_WORDS, "card": None}
        return {"version": CARD_WORDS, "card": {"id": self.card.id, "sha256": self.card.sha256, "kind": self.card.kind},
                "show_limits": self.show_limits}

    @property
    def tells_pose(self) -> bool:
        """Whether its row is told its pose at every map view and after every step: the oracle level alone (``ORACLE_POSE``)."""
        return self.oracle_row == ORACLE_POSE

    @property
    def variant(self) -> str:
        """The briefing: mip/prompts/map2world_*.yaml."""
        if self.map_path is None:
            return NO_MAP_VARIANT
        if self.oracle_row is not None and self.oracle_row != ORACLE_ASK_WHERE:     # the ask_where row: U's words (and its tool)
            variant = "map2world_k_route" if self.oracle_row == ORACLE_START_ROUTE else "map2world_oracle"
        else:
            variant = "map2world_k" if self.start_pose is not None else "map2world_u"
        return GRAPH_VARIANTS[variant] if self.working_graph else variant

    def _first_channels(self, rig: Rig) -> list[str]:
        """What the briefing itself shows."""
        shown = self.map_path is not None
        return ["request", f"camera_note:{rig.camera}", *(["start_pose"] if self.start_pose is not None and shown else []),
                *(["told_route"] if self.told_route is not None and shown else []),
                *(["robot_card"] if self.card is not None else [])]

    def _runner(self, url: str, rig: Rig) -> subprocess.Popen:
        """MIP's runner, in its own interpreter and its own process group: ``python runner.py <cell> harness=<seat> ...``."""
        seat, work = self.seat, self.seat.work
        Path(os.path.realpath(MIP_CODE / "outputs")).mkdir(parents=True, exist_ok=True)     # where MIP logs a scripted endpoint
        overrides = [f"harness={seat.name}", f"+models.navigator.{seat.name}.id={seat.model}", "model=navigator",
                     f"effort={seat.effort or 'default'}", f"run.servers=[{url}]", f"run.dir={work / 'run'}",
                     f"task.max_turns={self.max_calls}",
                     *prompt_overrides(rig, longest_walk_m=self.budgets.longest_walk_m, arrival_m=self.arrival_m,
                                       start_pose=self.start_pose if self.map_path is not None else None, variant=self.variant,
                                       card=self.card, show_limits=self.show_limits, step_actions=self.step_actions,
                                       picture=self.picture, graph=getattr(self, "working_graph", False),    # a test's stub trip has none
                                       tracked=getattr(self, "position", "off") == "tracked",
                                       odometry=getattr(self, "odometry", "off") == "line", go_to=getattr(self, "go_to_numbers", None),
                                       odometry_tool=getattr(self, "odometry", "off") == "tool",
                                       ask_where=getattr(self, "ask_where", 0),
                                       arrival_mark=getattr(self, "arrival_mark", "off") == "depth",
                                       map_gap=getattr(self, "map_gap", "off"), trip_rules=getattr(self, "trip_rules", "untold"),
                                       aside=aside_told(getattr(self, "cell", None)),
                                       route=getattr(self, "told_route", None) if self.map_path is not None else None,
                                       route_form=getattr(self, "route_form", "list")),
                     *self.overrides]
        if self.max_wall_s:
            overrides.append(f"task.episode_timeout={int(self.max_wall_s)}")
        if CLI_MONEY_LIMIT and self.max_cost_usd is not None:      # off: no CLI is handed a money limit of its own (CLI_MONEY_LIMIT)
            overrides.append(f"++task.max_budget_usd={self.max_cost_usd}")
        if seat.executable and seat.name in CLI_PATHS:
            overrides.append(f"harness.cli_path={seat.executable}")
        if seat.name == "codex":
            overrides += [f"harness._target_={CODEX_SEAT}", "+harness.closing=[" + ",".join(quoted(word) for word in codex_closing()) + "]"]
        env = {**mip_environment(), **CLI_ENVIRONMENT}
        self._log = (self.dir / "mip_runner.log").open("wb")
        return subprocess.Popen([seat.python, str(MIP_CODE / "runner.py"), self.cell, *overrides], cwd=work, env=env, stdout=self._log,
                                stderr=subprocess.STDOUT, start_new_session=True)

    def _keep_records(self) -> list[Path]:
        """MIP's run and the CLI's session record go with the run's records: nothing of a trip stays outside them. The CLI's session files
        as kept (``mip/cli_session/<folder>/<session>.jsonl``)."""
        work = self.seat.work
        if not work.exists():
            return []
        kept = self.dir / "mip"
        shutil.move(str(work), str(kept))
        sessions = list((Path.home() / ".claude" / "projects").glob(re.sub(r"[^A-Za-z0-9]", "-", str(work)) + "-*"))     # the CLI's name
        if sessions:
            (kept / "cli_session").mkdir()
        for session in sessions:
            shutil.move(str(session), str(kept / "cli_session" / session.name))
        return sorted((kept / "cli_session").glob("*/*.jsonl")) if sessions else []

    def _client_text(self, sessions: Sequence[Path]) -> tuple[str, dict] | None:
        """The Claude seat's record of what its client added on this trip (``client_text.record``, from the CLI's session file, judged
        against the closed list): written to ``navigator/client_text.json``; (its path relative to the trip's folder, the record). None
        for a seat that runs no Claude CLI. Whatever the record raises, the trip still ends with its result: the record then says it
        could not be made (verdict missing) and the error goes to ``close_errors``."""
        if self.seat.name != CLAUDE_SEAT:
            return None
        try:
            if len(sessions) != 1:
                made = client_text.missing(f"{len(sessions)} session files of the CLI's were kept for this trip, not one")
            else:
                calls = sorted((self.dir / ROLE / "calls").glob("[0-9][0-9][0-9][0-9]"))
                prompts = [(c / "prompt.txt").read_text(encoding="utf-8") for c in calls if (c / "prompt.txt").is_file()]
                made = client_text.record(sessions[0], call_prompts=prompts, tools_offered=client_text.trip_tools(self.dir), model=self.seat.model, work=re.escape(str(self.seat.work)) + r"/[A-Za-z0-9_.-]+/workdir_\d+",
                                          effort=self.seat.effort, budget_usd=self.max_cost_usd if CLI_MONEY_LIMIT else None,
                                          call_pictures=client_text.trip_pictures(self.dir))
        except Exception as exc:        # noqa: BLE001 - a record never costs the trip its result
            self._close_errors.append({"type": type(exc).__name__, "message": f"the client's record could not be made: {exc}"})
            made = client_text.missing(f"the record could not be made ({type(exc).__name__}: {exc})")
        path = self.dir / ROLE / client_text.RECORD_FILE
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps(made, indent=1, sort_keys=True), encoding="utf-8")
        except OSError as exc:
            self._close_errors.append({"type": type(exc).__name__, "message": f"the client's record could not be written: {exc}"})
        return str(path.relative_to(self.dir)), made

    def _seat_record(self, env: Any) -> dict:
        """The navigator's seat in the framework's seat schema (``mapnav_agent.seats``, ``mapnav.seat/1``): MIP's own
        record of its seat (summary.json ``harness_inherent``, kept under ``mip/``) bridged, with the CLI MIP pinned and
        the price table's row for the model on this seat."""
        from mapnav_agent.seats import from_mip
        from mapnav_agent.seats.prices import price_row
        inherent = None
        for summary in sorted((self.dir / "mip").glob("**/summary.json")):
            try:
                inherent = json.loads(summary.read_text()).get("harness_inherent")
            except (OSError, ValueError):
                continue
            if inherent:
                break
        client = getattr(env, "_client", None) if not (inherent or {}).get("cli") else None
        try:            # as the trip ends: a seat record never costs the trip its result
            row = price_row(self.seat.model, f"mip:{self.seat.name}")
            return from_mip(self.seat.name, inherent, client=client,
                            price_row=None if row is None else row.id).as_dict()
        except Exception as exc:        # noqa: BLE001
            return {"error": f"{type(exc).__name__}: {exc}"}

    def _start_arrow_problem(self, sent_map: Mapping[str, Any]) -> str | None:
        """``mapnav_agent.pictures.start_arrow_problem`` on the map picture as written (``sent_map``, ``map_picture``'s
        record) against setting U's picture of the same map, made in a folder of its own: why the picture lacks the
        start arrow it was told (None when the arrow is there). The runner checked the same rule's picture and its pin
        before the run's folder existed (``mapnav_runner.start_picture``); this checks the file a model would read."""
        with tempfile.TemporaryDirectory(prefix="mip_nav_start_arrow_") as tmp:
            plain = map_picture(self.map_path, None, Path(tmp), blank=self.map_blank)
            return start_arrow_problem(sent_map["sent"], plain["sent"], self.start_pose)

    def run(self) -> dict:
        started = self.clock()
        events = self.events
        start = trip_start_data(     # an optional step action offered is a value of step, named in step_actions (the evaluation side reads it)
            harness=HARNESS_NAME, setting=self.setting, roles={ROLE: self.role_info}, tools={ROLE: self.tools},
            prompt_dir=MIP_CODE, config_sha256=self.run_info.get("config_sha256"), version=__version__, step_actions=self.step_actions)
        for tool in start["tools"]:     # the model is offered FastMCP's schemas of MIP's functions, not the registry's (rule 4.12, O82):
            tool["spec_sha256"] = None  # each call's tools.json holds the schemas offered
        events.emit("trip_start", None, **start,
            x={"budgets": asdict(self.budgets), "map": self.map_word, "view_size": self.view_size, "arrival_m": self.arrival_m,
               "max_calls": self.max_calls, "cell": self.cell, "tool_input": self.tool_input, "seat": self.seat.name,
               "robot_words": self.robot_words, "run_info": self.run_info,
               **({"position": self.position} if self.position != "off" else {}),
               **({"odometry": self.odometry} if self.odometry != "off" else {}),
               **({"ask_where": self.ask_where} if self.ask_where else {}),
               **({"go_to": self.go_to} if self.go_to != "off" else {}),
               **({"arrival_mark": self.arrival_mark} if self.arrival_mark != "off" else {}),
               **({"map_gap": self.map_gap} if self.map_gap != "off" else {}),
               **({"trip_rules": self.trip_rules} if self.trip_rules != "untold" else {}),
               **({"route_form": self.route_form} if getattr(self, "route_form", "list") != "list" else {})})
        actions = ActionTools(self.executor, trip_dir=self.dir, events=events, ledger=self.ledger, stop_id=self.stop, cameras=self.cameras)
        termination, details, declared = None, {}, False
        env, sent_map, proc, sessions, trip_map, trip_graph, tracking, odometer = None, None, None, [], None, None, None, None
        go_to = arrival_mark = None
        try:
            route_line = getattr(self, "route_line", None)          # route_form drawn alone: every other call as before
            sent_map = (map_picture(self.map_path, self.start_pose, self.dir / "inputs", blank=self.map_blank,
                                    **({"route": route_line} if route_line is not None else {}))
                        if self.map_path is not None else None)
            if sent_map is not None and self.start_pose is not None:   # told its start: the arrow on the picture as
                problem = self._start_arrow_problem(sent_map)            # written, before any model call
                if problem:
                    raise ValueError(f"START-ARROW-MISSING: the map picture this trip would send ({sent_map['sent']}): "
                                     f"{problem}; a bug of ours, found before any model call")
            self.picture = None if sent_map is None else (int(sent_map["width"]), int(sent_map["height"]))
            if self.working_map or self.working_graph:    # the map's base is the picture as sent, or the run is ours to fix: before any
                if tuple(self.map_base.picture) != tuple(self.picture or ()):      # model call
                    raise ValueError(f"the working map's base is of a {self.map_base.picture[0]} x {self.map_base.picture[1]} picture, "
                                     f"and the map picture is sent at {self.picture}: a bug of ours")
            if self.working_map:
                from .trip_map import WORKING_MAP_DIR, TripMap
                trip_map = TripMap(self.map_base, self.dir / WORKING_MAP_DIR)
            if self.working_graph:
                from .trip_graph import WORKING_GRAPH_DIR, TripGraph
                trip_graph = TripGraph(self.map_base, self.dir / WORKING_GRAPH_DIR)
            if self.position == "tracked":
                from .trip_position import POSITION_DIR, TripPosition
                tracking = TripPosition(self.picture, None if self.topology is None else self.topology.map_notes,
                                        self.dir / POSITION_DIR)
            first = execute(self.executor.capture, events=events, ledger=self.ledger, stop_id=0)
            if self.odometry in ("line", "tool"):     # its origin: the odometry of this, the trip's first capture, made before MIP's
                from .trip_odometry import TripOdometry      # runner starts (so before the first model call); none is NoOdometry, which
                observation = getattr(self.executor, "last_observation", None)      # ends the trip
                odometer = TripOdometry(None if observation is None else observation.odom, form=self.odometry)
            rig = rig_of(first, self.cameras)
            if self.go_to == "point":       # its stop and cap, and the rig's depth, before MIP's runner starts
                from .trip_go_to import TripGoTo
                go_to = TripGoTo(stop_m=self.go_to_numbers[1], cap_m=self.go_to_numbers[0])
                if any(self.executor.depth_frame(first.id, frame.camera_id) is None for frame in first.frames
                       if self.cameras is None or frame.camera_id in self.cameras):
                    raise ValueError(GO_TO_RIG_NO_DEPTH)     # every view the navigator is shown, as the plan's check (F6)
                if len(set(rig.labels)) != len(rig.labels):
                    raise ValueError(GO_TO_SAME_LABEL.format(labels=", ".join(rig.labels)))
            if self.arrival_mark == "depth":     # its radius, and the rig's depth and labels, before MIP's runner starts
                from .trip_arrival_mark import TripArrivalMark
                arrival_mark = TripArrivalMark(self.arrival_m)
                if any(self.executor.depth_frame(first.id, frame.camera_id) is None for frame in first.frames
                       if self.cameras is None or frame.camera_id in self.cameras):
                    raise ValueError(ARRIVAL_MARK_RIG_NO_DEPTH)     # every view the navigator is shown, as the plan's check
                if len(set(rig.labels)) != len(rig.labels):
                    raise ValueError(ARRIVAL_MARK_SAME_LABEL.format(labels=", ".join(rig.labels)))
            env = Map2WorldEnv(self, actions, ToolCalls(actions_for(self.step_actions), actions, events, stop_id=self.stop, by=HARNESS), sent_map=sent_map,
                               first_channels=self._first_channels(rig), working_map=trip_map, working_graph=trip_graph,
                               position=tracking, odometry=odometer, go_to=go_to, arrival_mark=arrival_mark,
                               ask_where=self.ask_where, aside=aside_told(self.cell))
            claim = EndpointStart(endpoint_ports(self.cell))
            server = endpoint_server(env, claim.release)
            try:
                proc = self._runner(f"http://127.0.0.1:{server.server_address[1]}", rig)
            except BaseException:
                claim.release()
                raise
            threading.Thread(target=_stop_when_done, args=(proc, server, env, claim.release), daemon=True).start()
            try:
                server.serve_forever(poll_interval=0.2)     # the verbs run here, on the trip's own thread
            finally:
                server.server_close()
            if env.finished is not None:
                raise env.finished
            if env.ended is not None:
                raise env.ended
            error = _session_error(self.seat.work)
            if error:
                raise TripEnd(GATEWAY_ERROR, error={"type": "SessionError", "message": error, "kind": "failed"})
            raise TripEnd(SESSION_ENDED)
        except TRIP_ENDINGS as exc:
            termination, details, declared = trip_ending(exc)
        finally:
            _stop_run(proc)
            if hasattr(self, "_log"):
                self._log.close()
            if env is not None:
                env.closing()
            if trip_map is not None:        # state.json at the close; what went wrong on our side, a close error
                try:
                    trip_map.close()
                except Exception as exc:  # noqa: BLE001 - recorded; the result is still written
                    trip_map.errors.append({"type": type(exc).__name__, "message": f"the working map's state could not be written: {exc}"})
                details.setdefault("close_errors", []).extend(trip_map.errors)
            if tracking is not None:        # what went wrong on our side with the tracked position, a close error
                details.setdefault("close_errors", []).extend(tracking.errors)
            if odometer is not None:        # likewise for the odometry line
                details.setdefault("close_errors", []).extend(odometer.errors)
            if env is not None and env.ask_where is not None:      # likewise for the ask_where tool
                details.setdefault("close_errors", []).extend(env.ask_where["errors"])
            if go_to is not None:           # likewise for the go_to action
                details.setdefault("close_errors", []).extend(go_to.errors)
            if arrival_mark is not None:    # likewise for the measured arrival
                details.setdefault("close_errors", []).extend(arrival_mark.errors)
            if trip_graph is not None:      # likewise for the owned map
                try:
                    trip_graph.close()
                except Exception as exc:  # noqa: BLE001 - recorded; the result is still written
                    trip_graph.errors.append({"type": type(exc).__name__, "message": f"the owned map's state could not be written: {exc}"})
                details.setdefault("close_errors", []).extend(trip_graph.errors)
            try:
                self.executor.close()
            except Exception as exc:  # noqa: BLE001 - recorded; the result is still written
                details.setdefault("close_errors", []).append({"type": type(exc).__name__, "message": str(exc)})
            if self.oracle is not None:
                self.oracle.close()
            try:
                sessions = self._keep_records()
            except OSError as exc:      # recorded; the result is still written, and what was not moved stays where it is
                details.setdefault("close_errors", []).append({"type": type(exc).__name__, "message": str(exc)})
            else:
                self.seat.close()
        rows = [] if env is None else env.rows
        used = self.ledger.summary()["counts"]["model_calls"] if self.ledger is not None else len(rows)
        source = usage_source(self.seat.name, calls=len(rows) or used, kept=len(sessions), seen=env is not None and env.session_seen,
                              read=env is None or not env.usage_reader_failed)
        if env is not None and env.usage_reader_failed:
            details.setdefault("usage_reader", f"the CLI's session file could not be read on: {env.usage_reader_failed}")
        if source == USAGE_SOURCE_MISSING:   # every value the seat told is unknown, never low: the rows as the result reports them (a session
            rows = [{**row, **dict.fromkeys(UNKNOWN_WITHOUT_SESSION)} for row in rows]     # that ended by itself had the CLI's own totals in
            if self.ledger is not None:      # its stream: discarded on purpose, as no stopped session has them), and the ledger
                self.ledger.record_usage_unknown(STAGE, "the Claude CLI's session file, which MIP's recorder reads each call's "
                                                        "usage from, was not there")
        self._close_errors = details.setdefault("close_errors", [])
        made = self._client_text(sessions)
        if not self._close_errors:
            details.pop("close_errors")
        text, pin = (None, None) if made is None else (made[0], {"verdict": made[1]["verdict"], "reasons": made[1]["reasons"]})
        if pin is not None and source is None:      # no model call: the client sent no model anything to judge
            pin = None
        usage = usage_by_role([{**row, "role": ROLE} for row in rows], roles=[ROLE])
        served = dict(env.served) if env is not None else {}
        result = {"declared_arrival": declared, "termination": termination, "calls": used, "tool_calls": served, "looks": actions.looks,
                  "walked_m": round(actions.walked_m, 3), "map": self.map_word, "map_sent": sent_map, "view_size": self.view_size,
                  "arrival_m": self.arrival_m, "max_calls": self.max_calls, "usage_by_role": usage,
                  "wall_s": round(self.clock() - started, 1), "budgets": asdict(self.budgets), "details": details, "cell": self.cell,
                  "seat": self.seat.name, "seats": {ROLE: self._seat_record(env)}, "robot_words": self.robot_words,
                  **({"oracle_reads": self.reads} if self.oracle is not None else {}),
                  **({"map_reading": self.map_reading} if self.map_reading is not None else {}),
                  **({"map_view": map_view_record(self.map_text, self.map_list)} if self.map_list is not None else {}),
                  **({"working_map": trip_map.record()} if trip_map is not None else {}),
                  **({"working_graph": trip_graph.record()} if trip_graph is not None else {}),
                  **({"tracked_position": tracking.record(self.dir)} if tracking is not None else {}),
                  **({"odometry": odometer.record()} if odometer is not None else {}),
                  **({"ask_where": ask_where_record(env.ask_where)} if env is not None and env.ask_where is not None else {}),
                  **({"go_to": go_to.record()} if go_to is not None else {}),
                  **({"arrival_mark": arrival_mark.record()} if arrival_mark is not None else {}),
                  **({"map_gap": map_gap_record(self.map_gap)} if self.map_gap != "off" else {}),
                  **({"trip_rules": trip_rules_record(self.trip_rules)} if self.trip_rules != "untold" else {}),
                  **({"route_form": route_form_record(self.route_form, self.route_line)}
                     if getattr(self, "route_form", "list") != "list" else {}),
                  **({"step_actions": list(self.step_actions)} if self.step_actions else {}),
                  **({"localized": list(env.localized) if env is not None else []} if LOCALIZE in self.step_actions else {}),
                  **({"unsettled_usage": env.unsettled} if env is not None and env.unsettled is not None else {}),
                  **({USAGE_SOURCE: source} if source is not None else {}),
                  **({CLIENT_TEXT_PIN: pin} if pin is not None else {}),
                  **({"usage_rows_stream_start": list(env.stream_rows)} if source == CLI_SESSION else {}),
                  **({"client_text": text} if text is not None else {})}
        write_result(self.dir, result, emit=events.emit)
        events.emit("trip_end", None, termination=termination, declared_arrival=declared, wall_s=result["wall_s"], usage_by_role=usage,
                    error=trip_end_error(termination, details), x={"calls": used, "tool_calls": served})
        events.close()
        return result
