"""The world behind MIP's env seam (``mip.core.envserver``): every public method of ``Map2WorldEnv`` is a verb, served one at a time on
the trip's own thread, where the simulator's connection, the event log and the run ledger live. MIP's tools and its recorder reach
it over HTTP from MIP's own interpreter:

    info, configure, place, evaluate    MIP's run
    look, map, position                 what observe reads: raw pictures and facts (the words are the tool's, mip/tools/map2world)
    check, act                          what step runs: an action primitive, through the point controller
    inputs                              what an outside tool may be given (``TOKENS``, as the run's type of input holds them)
    jev                                 Jev as a tool the model asks inside observe's parentheses (O85, ``mapnav_agent.jev_tool``)
    routes                              the routes ablation's tool inside observe's parentheses (fw-22, ``mapnav_toolkit.routes``)
    map_call                            the owned map's tool ``map`` (P31, under working_map graph; ``trip_graph.TripGraph``)
    called, answered                    a model tool call's rows on the event log
    told, replied, settled              the recorder's: each model call as the seat's stream shows it: its record, its rows, its charge

A call's record is ``navigator/calls/NNNN/``: ``prompt.txt`` and ``tools.json`` (what the leak scan reads: as every gateway's, the tool
results its turn carries and the MCP schemas of the tools the session is offered) and ``request.json`` (what the picture check reads). A call's end row comes when its reply's first tool result is seen, when the seat's own record holds what it used, so the rows of
the tools it asked for lie between its start row and its end row, under its ``stop_id``. Whatever ends the trip (a cap, the simulator's end of the episode, a bug) is kept in ``ended``, and the trip stops
MIP's runner on seeing it; a declared arrival is kept in ``arrival`` and a declared "this robot cannot get there" in ``cant``
(fw-20, under the ``declare_unreachable`` option, on by default), and the model's session ends by itself, as MIP's does.

Under the ``localize`` option (fw-19 in P24's point form, on by default) a step's ``{"localize": [x, y]}`` is one more action primitive of
``act``: the point, in pixels of the map picture as sent, is checked against the picture (off it, or not a point, is a refusal the model
reads, ``mapnav_agent.tools.localize_problem``) and each one writes a counted ``localization`` row whose ``map_point`` is [x / W, y / H]
(events minor 1.3; no node: the evaluation side places the point through the level's warp); the robot does not move.

Under the ``working_map`` option (P30, W2b-2a; off by default, its words behind their flags) the env keeps the trip's working map
(``trip_map.TripMap``): ``check`` also checks a step's marks against it, the step's own localizes replayed
(``mapnav_agent.working_map_loop.step_mark_problems``), and a step with a bad mark is refused whole; ``act`` runs mark_way,
mark_place and remark in a branch of their own (they never move the robot) and writes each row's entries as the row runs; and
``answered`` gives step.py the snapshot (``mapnav_toolkit.working_map_text.map_now``, key ``MAP_NOW``) for a step that ran a row,
whose result holds no error, in an episode that is not over. Each step that wrote an entry, was refused for a mark or was sent the
snapshot gets one ``mip_nav.working_map`` row, after its ``tool_result`` row, caused by its ``tool_call`` row.

Under ``working_map=graph`` (P31, G2; off by default, its words approved for test rows, fw-36, behind the switch
``mapnav_agent.tools.WORKING_GRAPH_WORDS_APPROVED``) the env
keeps the trip's owned map (``trip_graph.TripGraph``, an attribute of its own: the frozen map's check and snapshot never see it):
``map_call`` answers the model's ``map`` tool (its statements and question, in the core's words, on the ``map_text`` channel, the
call's own); ``act`` writes each localize's ``at`` and each walk's ``moved`` as the row runs; each ``at`` a map call's statements
state, and each localize, is one counted localization row (``trip_graph.MAP_AT_SOURCE``, ``LOCALIZE_SOURCE``); and ``answered``
gives step.py the line after a step (``trip_graph.TripGraph.line``, under the same key ``MAP_NOW`` and the same three conditions as
the frozen map's snapshot). Each map call, and each step that wrote an entry or was sent the line, gets one
``mip_nav.working_graph`` row after its ``tool_result`` row, caused by its ``tool_call`` row.

Under ``position=tracked`` (P35; off by default, its words approved for test rows, fw-38, behind the switch
``mapnav_agent.tools.TRACKED_POSITION_WORDS_APPROVED``) the env keeps the trip's tracked position (``trip_position.TripPosition``): ``check`` also refuses a step whose at is
``tracked`` while no position is tracked (the registry's check refuses a step whose first action is no at, and an at after the
first); ``act`` runs the at in a branch of its own (no motion: a fix is one counted localization row, ``trip_position.FIX_SOURCE``;
a tracked one uncounted row, ``TRACKED_SOURCE``; lost none) and gives the tracker the robot's odometry after every other action;
``answered`` gives step.py the line after a step (``mapnav_agent.tools.tracked_line``, under the key ``MAP_NOW`` and the same three
conditions as the owned map's line); and ``map`` sends the map with the tracked position drawn on it while one is tracked on the
picture. Each step, and each observe of the map that sent a marked picture, gets one ``mip_nav.tracked_position`` row after its
``tool_result`` row, caused by its ``tool_call`` row.

Under ``odometry=line`` (round 3 T3; off by default, its words approved for test rows, fw-40, behind the switch
``mapnav_agent.tools.ODOMETRY_WORDS_APPROVED``) the env keeps the robot's pose from the trip's start (``trip_odometry.TripOdometry``,
its origin the trip's first capture): ``act`` gives it the robot's odometry after every action that ran, and ``answered`` adds its
line (``mapnav_agent.tools.odometry_line``) to step.py's last text part (key ``MAP_NOW``), after whatever that part holds
(``ODOMETRY_BREAK`` between), under the same three conditions as the other lines. With position tracked too, a step whose at is a
fix also gets, right after its tracked line, where the trip started by that fix (``mapnav_agent.tools.odometry_start``). Each line
sent gets one ``mip_nav.odometry`` row after the call's tool_result row (and its tracked position row).

Under ``ask_where=<questions>`` (W6, the clean round; off by default, ``0``; its words in use since docs/DECISIONS.md fw-65, behind
the switch ``mapnav_agent.tools.ASK_WHERE_WORDS_APPROVED``; in the labelled oracle row ``oracle-ask-where`` alone) the verb ``ask_where_call``
answers the tool of its own (mip/tools/map2world/ask_where.py): while questions are left, one read of the relay's pose (the oracle
level's, on the ``true_pose`` channel), told as the oracle level's numbers (``start_pose_words``) and the questions left after it
(``mapnav_agent.tools.ask_where_left``); past the count, nothing is read and the answer says so. Nothing else of the row reads the
truth (``trip.tells_pose`` is the oracle level's alone). Each call gets one ``mip_nav.ask_where`` row after its tool_result row.

Under ``go_to=point`` (round 3 T5, proposal P34; off by default, its words approved for test rows, fw-42, behind the switch
``mapnav_agent.tools.GO_TO_WORDS_APPROVED``) a step's ``{"go_to": {"view", "point"}}`` is one more action primitive (``trip_go_to``): ``check``
refuses a step whose go_to has no look since the robot last moved or turned (by the step's own list: the registry's check; by the
robot's state now), names a view the last look does not have, a point off that picture as sent, or a point where the depth camera
has no return, before anything of the step runs; ``act`` maps the point to the frame's pixels (``pictures.sent_to_frame``) and runs
the registry's ``go_to`` (``ActionTools.go_to``: the same rules again, then the point controller's approach), and its entry gives the
action as given, ``measured_m``, ``turned_deg``, ``walked_m``, ``left_m`` and ``blocked`` (the ``depth_point`` channel). The trackers are fed
after it as after any action. Each go_to that ran gets one ``mip_nav.go_to`` row after its step's tool_result row.

Under ``arrival_mark=depth`` (round 3 T8; off by default, its words approved for test rows, fw-45, behind the switch
``mapnav_agent.tools.ARRIVAL_MARK_WORDS_APPROVED``) a step's declaration is ``{"declare_arrival": {"evidence", "view", "point"}}`` (``trip_arrival_mark``):
``check`` refuses, before anything of the step runs, a declaration of another shape (the plain text form too), one with no look since
the robot last moved, turned or opened a door (by the step's own list: the registry's check; by the robot's state), a view or a
point go_to would refuse, and a point where the depth camera has no return, by go_to's own aim (``_aim``: the same view lookup,
the same pixel mapping and ``PointController.target``, no motion); ``act`` aims again and compares the depth camera's range,
unrounded, with the radius step's words state: within it, the declaration ends the trip as a declared arrival does without the
option; farther, it is refused (its entry: the action as given, ``measured_m`` and the refusal's words), nothing ends and the step
halts as after any refused action. Each declaration measured gets one ``mip_nav.arrival_mark`` row after its step's tool_result row.
The env never reads the episode's goal: the mark is the model's, the range the robot's own sensor.
"""
from __future__ import annotations

import base64
from collections import Counter, deque
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path
import time
from typing import Any, Callable, Mapping, Sequence

from mapnav_agent.channels import ChannelError, undeclared
from mapnav_agent.config import START_POSE_KEYS as POSE_KEYS, tool_input_reads
from mapnav_agent.jsonl import jsonl_lines
from mapnav_agent.events import ended_by_limit, localization_data, odometry_t_s
from mapnav_agent.gateways import CLAUDE_MAX_SESSION_IMAGE_BYTES
from mapnav_agent.gateways.base import (REFUSAL_KIND, TOOLS_FILE, VERSION_NUMBER, provider_error, provider_failure_kind,
                                        session_limit_tokens)
from mapnav_agent.gateways.ledger import CLIENT_FIELD, SNAPSHOT_FIELD, model_snapshot
from mapnav_agent import jev_tool
from mapnav_agent.loop import (TRIP_ENDINGS, TripEnd, cancel_model_call, charge_model_call, execute, ledger_cap,
                               record_model_call)
from mapnav_agent.memory import camera_of_view, direction_of
from mapnav_agent.pictures import VIEW_SIZES, fitted, marked_jpeg, sent_to_frame
from mapnav_agent.prompt_text import start_pose_words, turned_words, whole_number
from mapnav_agent.protocol import DECLARED_UNREACHABLE as CANT, FRONTIER_STAGE_PREFIX, GATEWAY_ERROR
from mapnav_agent.tool_inputs import SENSORS_DIR, look_rows
from mapnav_agent.tools import (AT, BAD_ARGUMENTS, BAD_TARGET, BUDGET, DECLARE_UNREACHABLE, FAILED, GATE, LOCALIZE, MAP as MAP_TOOL,
                                MAP_MOST_STATEMENTS, MODEL, NO_MAP, OK, OPEN_DOOR, REFUSED,
                                REGISTRY, WORKING_MAP_ACTIONS, map_call_refusal, working_graph_offer_problems,
                                SERVER_ERROR, TRIP_ENDED, ToolRequest, ToolResult, localize_map_point, result_data, step_action_problem,
                                step_problems, tracked_position_offer_problems, working_map_loop_offer_problems,
                                ODOMETRY_BREAK, odometry_offer_problems, odometry_start, GO_TO, GO_TO_AFTER, GO_TO_MEASURED,
                                ODOMETRY as ODOMETRY_TOOL, odometry_tool_offer_problems,
                                ASK_WHERE as ASK_WHERE_TOOL, ASK_WHERE_NONE_LEFT, ask_where_left, ask_where_offer_problems,
                                GO_TO_LEFT, GO_TO_NO_DEPTH, GO_TO_NO_LOOK, go_to_offer_problems, go_to_point_refusal, go_to_shape_problem,
                                go_to_view_refusal, ARRIVAL_MARK_AFTER, ARRIVAL_MARK_NO_DEPTH, ARRIVAL_MARK_NO_LOOK,
                                arrival_mark_offer_problems, arrival_mark_shape_problem, arrival_mark_told, arrival_mark_too_far,
                                arrival_mark_verdict, map_gap_offer_problems, trip_rules_offer_problems, trip_rules_refusal_end,
                                ASIDE_KEY, aside_m)
from mapnav_toolkit.controller import ControllerParams

from . import client_text
from .trip_position import NoOdometry

ROLE = "navigator"
LEDGER_FIELDS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens")   # a usage row's counts (``_counts``)
CLAUDE_SEAT = "cc"                           # MIP's Claude Code seat (trip.SEATS["claude"])
STAGE = FRONTIER_STAGE_PREFIX + ROLE         # the run ledger's stage of its calls
REASON = "act"                               # a model_call row's reason
SESSION_FULL = "session_full"                # the session's context share or its picture bound ended the trip
ACTIONS = REGISTRY.allow("look", "walk", "turn", "declare_arrival")    # what observe and step run, by the harness
# ... and with the door action, for a run that offers open_door (fw-27 (1); option open_door, off by default)
DOOR_ACTIONS = REGISTRY.allow("look", "walk", "turn", "declare_arrival", OPEN_DOOR)


def actions_for(step_actions) -> Any:
    """The harness's allowlist for a run offering these optional step actions: ``ACTIONS``, with open_door when it is one (fw-27 (1))
    and the go_to tool when go_to is one (round 3 T5)."""
    names = ("look", "walk", "turn", "declare_arrival", *((OPEN_DOOR,) if OPEN_DOOR in step_actions else ()),
             *((GO_TO,) if GO_TO in step_actions else ()))
    return ACTIONS if names == ACTIONS.names else DOOR_ACTIONS if names == DOOR_ACTIONS.names else REGISTRY.allow(*names)
MARK = "look {look}: {direction}"            # the words drawn in each camera picture (O55)
# What a cell's ``pass`` may name, each token with the data kinds it reads (the rig's data types, ``config.tool_input_reads``): ``$value`` is the action's own value
# (``inside.filled``), the others the ``inputs`` verb's: the map's file, the last look's views as the model was sent them, and those views
# with each camera's depth (``mapnav_agent.tool_inputs``). The verb serves a token only when the run's type of input holds its kinds, and
# the command refuses, before the trip, a cell whose tokens the run's type is not the first to hold (``cli.check_options``, O83).
TOKENS = {"$value": (), "$map.path": (), "$odom.trace": (), "$look.views": ("rgb",), "$look.views_depth": ("rgb", "depth")}
TOOL_DATA_DIR = "inputs/tools"             # what a look hands a tool beyond its pictures: a depth file a view (tool_inputs.look_rows)
JEV_DIR = "navigator/jev"                  # Jev's requests as a tool, one NNNN/ each (mapnav_agent.jev_tool)
# What Jev is shown, as a tool (rule 4.2's vocabulary, mapnav_agent.channels): the navigator's words (its question and options), the
# last look's pictures and the map; jev_tool's own words before each are the harness's. Each request is checked against it before
# it is sent, and its check row records what it was shown.
JEV_SEES = (f"message_from:{ROLE}", "rgb:*", "map_image")
JEV_ROLE, JEV_QUESTION = "jev", "asked"     # its check rows' role and question (a request's own words are in its record)
LOCALIZE_SOURCE = "localize"                # a localize action's localization rows (counted: the model's own word, fw-19)
ASK_WHERE_ROW = "oracle-ask-where"          # the labelled oracle row the ask_where tool answers in (trip.ORACLE_ASK_WHERE, one home there)
ASK_WHERE_EVENT = "mip_nav.ask_where"       # its row, one per question (``Map2WorldEnv._ask_where_row``)
# The words of the routes tool (fw-22: approved as an ablation only). ROUTES_FIRST still names localize's node form: P24 part C changed
# only the routes cell's observe phrase, so its words wait for the owner (rule 9.3).
ROUTES_VALUE = 'value: target "routes" takes {"to": "<node id or place name>"}'
ROUTES_FIRST = 'routes: localize first, with step([{"localize": [x, y]}]): the routes start at the node you last localized at'
ROUTES_UNKNOWN = 'routes: "{to}" is neither a node id nor a place name of your topological map'
ROUTES_NONE = "routes: your topological map shows no route from {start} to {to}"
ROUTES_HEAD = "Routes from {start} to {to}, cheapest first:"
MAP_NOW = "map_now"                         # the key of answered's reply that holds the working map's snapshot: step.py's MAP_NOW,
                                            # its second home (MIP's process imports no mip_nav), pinned equal by a test


class AimFault(RuntimeError):
    """A point the harness could not aim at through no fault of the model's (``Map2WorldEnv._aim``): the trip ends, no words of it
    are sent."""


class GoToFault(AimFault):
    """A go_to the harness could not aim through no fault of the model's (round 3 T5): the trip ends, no words of it are sent."""


class ArrivalMarkFault(AimFault):
    """A declaration's mark the harness could not aim at through no fault of the model's (round 3 T8): the trip ends, no words of it
    are sent."""


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _base64(path: str | Path) -> str:
    return base64.b64encode(Path(path).read_bytes()).decode("ascii")


def _counts(tokens: Mapping[str, int] | None) -> dict[str, int | None]:
    """MIP's ledger row (mip.core.pricing) as a usage row's fields, or none known. input_tokens is the whole prompt, its cached part
    included (mapnav_agent.gateways.ledger's convention)."""
    if tokens is None:
        return {"input_tokens": None, "cache_read_tokens": None, "cache_write_tokens": None, "output_tokens": None}
    read, write = int(tokens["cache_read"]), int(tokens["cache_write_5m"]) + int(tokens["cache_write_1h"])
    return {"input_tokens": int(tokens["input"]) + read + write, "cache_read_tokens": read, "cache_write_tokens": write,
            "output_tokens": int(tokens["output"])}


@dataclass
class _Parts:
    """What one model call is sent besides its words, as the tool calls whose results it carries made it: the pictures' paths, the
    channels, the tool results (``tools.json``'s ``tools_used``)."""
    sent: list = field(default_factory=list)
    channels: set = field(default_factory=set)
    used: list = field(default_factory=list)


class Map2WorldEnv:
    """One trip's world. ``trip``: what the verbs read of it (its events, ledger, budgets, words of the run: mip_nav.trip.MipNavTrip);
    ``actions``: its ``ActionTools``; ``calls``: the ``ToolCalls`` that serve ``ACTIONS`` on them by the harness; ``first_channels``: what
    the briefing itself shows; ``aside``: a walk that ended ``ASIDE_MIN_M`` or more beside its straight line, by the robot's odometry,
    says how far in its entry (``ASIDE_KEY``; clean round W4; nothing while ``mapnav_agent.tools.ASIDE_WORDS_ON`` is off)."""

    def __init__(self, trip: Any, actions: Any, calls: Any, *, sent_map: Mapping[str, Any] | None, first_channels: Sequence[str],
                 working_map: Any = None, working_graph: Any = None, position: Any = None, odometry: Any = None,
                 go_to: Any = None, arrival_mark: Any = None, ask_where: int = 0, aside: bool = True):
        self._trip, self._actions, self._calls = trip, actions, calls
        self._aside = aside                          # a walk's entry says how far it ended to the side (trip.aside_told; W4)
        info = getattr(trip, "run_info", {})
        episode = info.get("episode_id", getattr(trip, "episode_id", "trip"))
        repeat = info.get("repeat", getattr(trip, "repeat", 0))
        self._odom_seed = int(_sha256(f"{episode}:{0 if repeat is None else repeat}")[:8], 16)
        self._odom_captures: list[dict] = []
        self._capture_odometry()
        self._arrival_mark = arrival_mark            # the trip's measured arrival (trip_arrival_mark.TripArrivalMark) under depth; None: off
        self._arrival_step: list | None = None       # the declarations the tool call in progress measured (``_arrival_mark_row``), its seq
        self._go_to = go_to                          # the trip's go_to (trip_go_to.TripGoTo) under go_to point; None: off
        self._go_to_step: list | None = None         # the go_tos the tool call in progress ran (``_go_to_row``), with its seq
        self._odometer = odometry                    # the trip's pose from its start (trip_odometry.TripOdometry) under odometry line
        # ask_where (W6): the questions the run allows (0: the tool is not offered), the questions asked (past the count too) and
        # answered, the answers given, and the call in progress's
        self.ask_where = None if not ask_where else {"questions": int(ask_where), "asked": 0, "answered": 0, "answers": [],
                                                     "errors": []}
        self._ask_where_step: dict | None = None
        self._odometry_step: dict | None = None      # what the tool call in progress was sent of it (``_odometry_note``)
        self._tracking = position                    # the trip's tracked position (trip_position.TripPosition) under position tracked
        self._position_step: dict | None = None      # what the tool call in progress stated and was sent (``_position_note``)
        self._map = working_map                      # the trip's working map (trip_map.TripMap) under working_map on; None: off
        self._map_step: dict | None = None           # what the step in progress did to it: {seq, entries, refusals, snapshot}
        self._graph = working_graph                  # the trip's owned map (trip_graph.TripGraph) under working_map graph; None: not
        self._graph_step: dict | None = None         # what the tool call in progress did to it (``_graph_note``)
        self.sent_map = None if sent_map is None else dict(sent_map)
        self.ended: BaseException | None = None      # what ended the trip, but a declared arrival
        self.arrival: TripEnd | None = None          # a step's declared arrival
        self.cant: TripEnd | None = None             # a step's declared "this robot cannot get there" (fw-20)
        self.localized: list[dict] = []              # the model's localizations, in order: {"point": [x, y], "map_point": [fx, fy]} (fw-19, P24)
        self.served: Counter = Counter()             # the model's tool calls
        self.rows: list[dict] = []                   # the model calls' usage rows
        self._told: list[str] = []                   # what the next model call reads ...
        # ... and its pictures, channels and tool results: each model tool call keeps its own (``_tool``); a finished one waits
        # (``_done``) until the recorder tells its result (``told``), which moves it to the next call's (``_pending``). So a call holds
        # exactly the tool results the recorder had told when it began, whatever the next reply's tool did meanwhile.
        self._pending = _Parts(channels=set(first_channels))
        self._tool: _Parts | None = None
        self._done: deque[_Parts] = deque()
        self._offered: Any = None                    # ... and the tools the session is offered (MIP's record of its MCP schemas)
        self._client: Mapping[str, Any] | None = None    # the CLI the seat runs, as MIP's seat pinned it; None: a seat with none
        self._start: int | None = None               # the open model call's start row ...
        self._charged = False                        # ... and whether the ledger holds its charge ...
        self._began: float | None = None             # ... and when it began, as the harness sees it (its row's elapsed_s)
        self.unsettled: Mapping[str, Any] | None = None   # session totals told with no call open to take them up
        self.session_seen = False                    # the Claude seat's session file was there at a reply (``_look_for_session``)
        self._session = SessionUsage()               # ... what it holds of each message's usage, read on as it grows
        self._ledger_has = dict.fromkeys(LEDGER_FIELDS, 0)     # what the ledger holds of this trip's calls, tokens ...
        self._ledger_cost = 0.0                      # ... and cost
        self._advance = dict.fromkeys(LEDGER_FIELDS, 0)    # what the ledger took from the session file ahead of the rows that report it
        self._advance_cost = 0.0
        self.stream_rows: list[int] = []             # the calls whose row holds the stream's start figure (``_label_row``)
        self.usage_reader_failed: str | bool = False   # why reading the session file failed (``_keep_up``), else False
        self._session_bytes = 0                      # every picture's bytes the session will send (the CLI's bound, ``_sending``) ...
        self._called_bytes = 0                       # ... and those of the model calls begun so far (each start row's)
        self._open: tuple[int, str] | None = None    # the model tool call in progress: its tool_call row, its tool
        self._call_images: list[str] = []            # that call's pictures, its value and its refusal's code
        self._call_value: Any = None
        self._call_code: str | None = None
        self._last_look: Mapping[str, Any] | None = None
        self._look_data: dict | None = None          # the last look's views as captured, each one's depth when the run holds it, its rows
        self._jev: Any = None                        # Jev as a tool, made at its first request (``jev``)

    # -- what ended the trip ------------------------------------------------------------------------------------------------
    @property
    def finished(self) -> TripEnd | None:
        """The model's own end of the trip: a declared arrival, or a declared "can't"; None while it has declared neither."""
        return self.arrival or self.cant

    def _end(self, end: BaseException) -> None:
        if self.ended is not None:
            return
        self.ended = end
        if self._open is not None:          # the tool call it cut short gets its result row, as any action tool's
            seq, tool = self._open
            capped = isinstance(end, TripEnd) and ledger_cap(self._trip.ledger, end) is not None
            self._row(seq, ToolResult(tool, FAILED, BUDGET if capped else TRIP_ENDED, "",
                                      problems=(getattr(end, "termination", type(end).__name__),)))

    # -- MIP's run -----------------------------------------------------------------------------------------------------------
    def info(self) -> dict:
        return {"name": type(self).__name__}

    def configure(self, **_ignored: Any) -> dict:
        return {}

    def place(self, index: int) -> dict:
        return {"episode_id": "trip", "scene_id": "trip", "task": self._trip.request, "task_word": "nav"}

    def evaluate(self) -> dict:
        """For MIP's records alone: the trip is scored by the evaluation side, after this process has ended."""
        return {"declared_arrival": self.arrival is not None, "walked_m": self._actions.walked_m}

    # -- a model tool call's rows -----------------------------------------------------------------------------------------------
    def called(self, tool: str, args: Mapping[str, Any]) -> dict:
        if self.ended is not None:      # the session is being stopped: nothing more goes on the record
            return {"seq": None}
        self.served[tool] += 1
        self._call_images, self._call_value, self._call_code = [], None, None
        self._tool = _Parts()
        self._map_step = self._graph_step = self._position_step = self._odometry_step = self._go_to_step = None
        self._arrival_step = self._ask_where_step = None
        # Recorder and tool bridge requests can interleave. Keep this tool's child
        # actions and result in its opening step even if model accounting advances.
        self._trip._tool_stop = self._trip.stop()
        seq = self._trip.events.emit("tool_call", self._trip.stop(), tool=tool, args=args, round=1, rounds_left=0,
                                     effect=REGISTRY[tool].effect)
        self._open = (seq, tool)
        return {"seq": seq}

    def answered(self, seq: int | None, tool: str, text: str, value: Any = None, failed: bool = False, refused: bool = False) -> dict:
        """A model tool call's result row. Under working_map on, for a step that ran, {MAP_NOW: the snapshot} (``_snapshot``);
        else {}."""
        if self.ended is not None or seq is None:
            return {}
        snapshot = None
        if not (failed or refused):
            try:
                snapshot = self._snapshot(seq, tool, value)
                if snapshot is None:
                    snapshot = self._graph_line(seq, tool, value)
                if snapshot is None:
                    snapshot = self._position_line(seq, tool, value)
                    if snapshot is not None:
                        snapshot += self._start_sentence(seq)
                line = self._odometry_text(seq, tool, value)
                if line is not None:
                    snapshot = line if snapshot is None else snapshot + ODOMETRY_BREAK + line
            except ChannelError as end:      # a harness bug: the trip ends with nothing sent
                self._end(end)
                return {}
        if failed:
            result = ToolResult(tool, FAILED, SERVER_ERROR, text, problems=(text,))
        elif refused:
            result = ToolResult(tool, REFUSED, self._call_code or BAD_TARGET, text, problems=(text,))
        else:
            size = sum(Path(path).stat().st_size for path in self._call_images)
            result = ToolResult(tool, OK, None, text, images=tuple(self._call_images), image_bytes=size,
                                value=self._call_value if value is None else value)
        self._parts().channels.add(f"tool_result:{tool}")
        self._row(seq, result)
        return {} if snapshot is None else {MAP_NOW: snapshot}

    def _row(self, seq: int, result: ToolResult) -> None:
        x = {"image_bytes": result.image_bytes, "by": MODEL, **({"value": result.value} if result.value is not None else {})}
        self._trip.events.emit("tool_result", self._trip.stop(), cause=seq, x=x, **result_data(result))
        self._parts().used.append(result.record(MODEL))
        self._open = None
        if self._tool is not None:          # finished: it waits for the recorder to tell its result
            self._done.append(self._tool)
            self._tool = None
        try:
            self._map_row(seq)
            self._graph_row(seq)
            self._position_row(seq, result)
            self._odometry_row(seq)
            self._go_to_row(seq)
            self._arrival_mark_row(seq)
            self._ask_where_row(seq)
        finally:
            self._trip._tool_stop = None

    def _parts(self) -> _Parts:
        """Where what a verb sends goes: the model tool call in progress's, else (no model tool call open: the briefing's, a test's
        direct verb) the next model call's."""
        return self._tool if self._tool is not None else self._pending

    @property
    def _sent(self) -> list[str]:
        """Every picture held for a model call not yet begun (the pending call's, the finished tool calls', the open one's)."""
        return [*self._pending.sent, *(path for parts in self._done for path in parts.sent), *(self._tool.sent if self._tool else [])]

    # -- the working map (option working_map) ------------------------------------------------------------------------------------
    def _map_note(self, seq: int) -> dict:
        """What the step of this tool_call row did to the working map so far."""
        if self._map_step is None or self._map_step["seq"] != seq:
            self._map_step = {"seq": seq, "entries": [], "refusals": [], "snapshot_sha256": None}
        return self._map_step

    def _map_row(self, seq: int) -> None:
        """The step's ``mip_nav.working_map`` row, right after its tool_result row (whichever path wrote that): its entries' seqs,
        its step refusals and the sha256 of the snapshot sent (or null); none for a step that did none of these."""
        step, self._map_step = self._map_step, None
        if self._map is None or step is None or step["seq"] != seq:
            return
        if step["entries"] or step["refusals"] or step["snapshot_sha256"] is not None:
            from .trip_map import EVENT_KIND
            self._trip.events.emit(EVENT_KIND, self._trip.stop(), cause=seq, entries=step["entries"], step_refusals=step["refusals"],
                                   snapshot_sha256=step["snapshot_sha256"])

    def _map_entries(self, kind: str, value: Any, entry: Mapping[str, Any], *, ran: bool) -> None:
        """One row's entries, written as the row runs (``trip_map.TripMap.row``), under the step's tool_call row. What goes wrong
        here is ours: a close error, never the model's to read, and never the end of the trip."""
        if self._map is None:
            return
        if self._open is None:
            self._map.errors.append({"type": "WorkingMapRow", "message": f"a {kind} row ran outside a step's tool call: not written"})
            return
        seq = self._open[0]
        from .trip_map import ref_of
        try:
            written = self._map.row(kind, value, entry, stop=self._trip.stop(), ref=ref_of(seq), ran=ran)
        except Exception as exc:        # noqa: BLE001 - recorded; the trip goes on
            self._map.errors.append({"type": type(exc).__name__, "message": f"the working map's entries of a {kind} row: {exc}"})
            return
        self._map_note(seq)["entries"].extend(written)

    def _snapshot(self, seq: int, tool: str, value: Any) -> str | None:
        """The working map's snapshot step.py sends after a step's result: only under working_map on, only for step, only when the
        step ran at least one row, its result holds no error and the episode is not over (no snapshot on a refused or failed step:
        ``answered`` is not asked then), with the loop's words approved (asked at each snapshot; a closed gate sends none and is a
        close error of ours). It is made from the map's reading: the ``map_text`` channel."""
        if self._map is None or tool != "step" or not isinstance(value, Mapping):
            return None
        ran = value.get("ran")
        if not (isinstance(ran, int) and ran >= 1) or "error" in value or value.get("episode_over") or self.finished is not None:
            return None
        gate = working_map_loop_offer_problems()
        if gate:
            self._map.errors.append({"type": "Refused", "message": "no snapshot sent: " + "; ".join(gate)})
            return None
        from mapnav_toolkit.working_map_text import map_now
        text = map_now(self._map.map.state, self._map.base)
        self._seen(["map_text"])
        self._map_note(seq)["snapshot_sha256"] = _sha256(text)
        return text

    # -- the owned map (option working_map graph) ----------------------------------------------------------------------------------
    def _graph_note(self, seq: int, tool: str) -> dict:
        """What the tool call of this tool_call row did to the owned map so far."""
        if self._graph_step is None or self._graph_step["seq"] != seq:
            self._graph_step = {"seq": seq, "tool": tool, "rows": 0, "entries": [], "refused": [], "question": None,
                                "text_sha256": None}
        return self._graph_step

    def _graph_row(self, seq: int) -> None:
        """The tool call's ``mip_nav.working_graph`` row, right after its tool_result row (whichever path wrote that): the log's
        entries it wrote, its refused statements, its question and the sha256 of the text sent; one for every map call that reached
        the verb, and for a step that wrote an entry or was sent the line."""
        note, self._graph_step = self._graph_step, None
        if self._graph is None or note is None or note["seq"] != seq:
            return
        if note["tool"] == MAP_TOOL or note["entries"] or note["refused"] or note["text_sha256"] is not None:
            from .trip_graph import EVENT_KIND
            self._trip.events.emit(EVENT_KIND, self._trip.stop(), cause=seq, entries=note["entries"], refused=note["refused"],
                                   question=note["question"], text_sha256=note["text_sha256"])

    def _graph_entries(self, kind: str, value: Any, entry: Mapping[str, Any], *, ran: bool) -> None:
        """One row's entries, written as the row runs (``trip_graph.TripGraph.row``), under the step's tool_call row. What goes wrong
        here is ours: a close error, never the model's to read, and never the end of the trip."""
        if self._graph is None:
            return
        if self._open is None:
            self._graph.errors.append({"type": "WorkingGraphRow", "message": f"a {kind} row ran outside a step's tool call: not written"})
            return
        seq = self._open[0]
        from .trip_graph import ref_of
        note = self._graph_note(seq, self._open[1])
        index, note["rows"] = note["rows"], note["rows"] + 1
        try:
            written, refused = self._graph.row(kind, value, entry, index=index, stop=self._trip.stop(), ref=ref_of(seq), ran=ran)
        except Exception as exc:        # noqa: BLE001 - recorded; the trip goes on
            self._graph.errors.append({"type": type(exc).__name__, "message": f"the owned map's entries of a {kind} row: {exc}"})
            return
        note["entries"].extend(written)
        note["refused"].extend(refused)

    def _graph_line(self, seq: int, tool: str, value: Any) -> str | None:
        """The line after a step under working_map graph (``trip_graph.TripGraph.line``): only for step, only when the step ran at least
        one row, its result holds no error and the episode is not over (as the frozen map's snapshot), with the owned map's words
        switched on (asked at each line; a closed gate sends none and is a close error of ours). It names the reading's ids: the
        ``map_text`` channel. Kept whole in ``answers.jsonl``."""
        if self._graph is None or tool != "step" or not isinstance(value, Mapping):
            return None
        ran = value.get("ran")
        if not (isinstance(ran, int) and ran >= 1) or "error" in value or value.get("episode_over") or self.finished is not None:
            return None
        gate = working_graph_offer_problems()
        if gate:
            self._graph.errors.append({"type": "Refused", "message": "no line sent after a step: " + "; ".join(gate)})
            return None
        from .trip_graph import ref_of
        text = self._graph.line(ref_of(seq), self._trip.stop())
        self._seen(["map_text"])
        self._graph_note(seq, tool)["text_sha256"] = self._graph.sent(tool, text, stop=self._trip.stop(), ref=ref_of(seq))
        return text

    def map_call(self, do: Any = None, ask: Any = None) -> dict:
        """The owned map's tool, ``map`` (P31; under working_map graph): ``do`` a list of statements (at most
        ``MAP_MOST_STATEMENTS``; absent and [] are the same), each accepted or refused on its own by the core, and ``ask`` one
        question or none, which the core refuses in its own words when it is not one; with one stop (the trip's) and one ref (the
        call's tool_call row). {"text"}: the answer, made from the reading (the ``map_text`` channel, the call's own), ok in status
        even when every statement was refused; {"refused"}: the one refusal of the call (``MAP_CALL_REFUSAL``, code bad_arguments,
        nothing applied): ``do`` not a list, more than ``MAP_MOST_STATEMENTS``, neither a statement nor a question (a misnamed
        argument, which FastMCP drops, included; and a call that is not plain JSON, which map.py sends with neither); {"over":
        True}: the trip has ended, or the model has declared its end. Of the ``at``s the core accepts in a call, the last is one
        counted localization row (``MAP_AT_SOURCE``), its map point the stated point, or the node's, or the point on the way at its
        fraction, as they stood at that statement; the others are in the graph's log alone. With no owned map, outside the map
        tool's call, with its words switched off, or on any exception of ours after that, the trip ends with nothing sent (the
        exception is a close error of the owned map's, and result.json's working_graph names it and its call); its termination
        is error, which the scorer counts as the method's failure (class C): a fault of our harness is the method's fault. The
        records stay even: the event row lists the entries the log holds from this call, and no answer is said to be sent."""
        if self.ended is not None or self.finished is not None:     # after a declared arrival or "can't" too, as step
            return {"over": True}
        graph = self._graph
        problem = ("no owned map is kept in this run" if graph is None else
                   "it came outside a map tool call" if self._open is None or self._open[1] != MAP_TOOL else
                   "; ".join(working_graph_offer_problems()) or None)
        if problem:
            self._end(RuntimeError(f"the map tool: {problem}"))
            return {"over": True}
        try:
            return self._map_answer(graph, do, ask)
        except Exception as exc:        # noqa: BLE001 - a bug of ours: the trip ends, the model is sent nothing of it
            from .trip_graph import ref_of
            seq = self._open[0]
            note = self._graph_note(seq, MAP_TOOL)          # even records: the log is the truth, no answer is claimed
            note["entries"] = [e.seq for e in graph.graph.entries if e.ref == ref_of(seq)]
            note["refused"], note["text_sha256"] = [], None
            graph.ended_by = {"ref": ref_of(seq), "type": type(exc).__name__}
            graph.errors.append({"type": type(exc).__name__, "message": f"the owned map failed on the map call of {ref_of(seq)}: {exc}"})
            self._end(exc)
            return {"over": True}

    def _map_answer(self, graph: Any, do: Any, ask: Any) -> dict:
        from .trip_graph import ref_of
        seq, stop = self._open[0], self._trip.stop()
        note = self._graph_note(seq, MAP_TOOL)
        if ask is not None:
            kinds = list(ask) if isinstance(ask, Mapping) else []
            note["question"] = {"kind": kinds[0] if len(kinds) == 1 else None, "code": None}
        if (not (do is None or isinstance(do, list)) or (isinstance(do, list) and len(do) > MAP_MOST_STATEMENTS)
                or (not do and ask is None)):
            text = map_call_refusal()
            self._call_code = BAD_ARGUMENTS
            graph.call_refusals += 1
            note["text_sha256"] = graph.sent(MAP_TOOL, text, stop=stop, ref=ref_of(seq))
            self._call_value = {"entries": [], "refused": "call", "question": None}
            return {"refused": text}
        self._seen(["map_text"])                # before anything is applied: a harness bug ends the trip with nothing sent
        called = graph.call(do or [], ask, stop=stop, ref=ref_of(seq))
        self._map_at_row(seq, stop, called)
        note["entries"] += [s.entry.seq for s in called.statements if s.accepted]
        note["entries"] += [called.question.seq] if called.question is not None else []
        note["refused"] += [{"index": s.index, "code": s.refusal.code} for s in called.statements if s.refusal is not None]
        if note["question"] is not None and called.question_refusal is not None:
            note["question"]["code"] = called.question_refusal.code
        note["text_sha256"] = graph.sent(MAP_TOOL, called.text, stop=stop, ref=ref_of(seq))
        self._call_value = {"entries": list(note["entries"]), "refused": list(note["refused"]),
                            "question": None if note["question"] is None else note["question"]["code"]}
        return {"text": called.text}

    def _map_at_row(self, seq: int, stop: int, called: Any) -> None:
        """One counted localization row for the last ``at`` of a map call the core accepted (``MAP_AT_SOURCE``), if any."""
        from .trip_graph import MAP_AT_SOURCE, stated_point
        accepted = [statement for statement in called.statements if statement.accepted and statement.op == "at"]
        if not accepted:
            return
        width, height = self._graph.base.picture
        observation = getattr(self._trip.executor, "last_observation", None)
        t_s = odometry_t_s(observation.odom.to_dict()) if observation is not None else None
        x, y = stated_point(called.state, accepted[-1])
        fx, fy = x / width, y / height
        self._trip.events.emit("localization", stop, cause=seq,
                               **localization_data(source=MAP_AT_SOURCE, counted=True, node=None, loc_index=len(self.localized),
                                                   t_s=t_s, map_point=(fx, fy)))
        self.localized.append({"point": [x, y], "map_point": [fx, fy], "source": MAP_AT_SOURCE})

    # -- what observe reads -------------------------------------------------------------------------------------------------------
    def _seen(self, channels: Sequence[str]) -> None:
        """What a verb is about to answer the model with, against the navigator's declaration (rule 4.2), before it is answered: a channel it
        does not declare is a harness bug (``ChannelError``) that ends the trip with nothing sent, not one found after the CLI has sent it."""
        missing = undeclared(self._trip.sees, channels)
        if missing:
            raise ChannelError(f"role {ROLE!r} would be sent {missing}, which its declaration {list(self._trip.sees)} does not hold")
        self._parts().channels.update(channels)

    def _sending(self, paths: Sequence[str]) -> None:
        """The session's picture bound (the Claude CLI's) ends the trip before these pictures go."""
        size = sum(Path(path).stat().st_size for path in paths)
        total = self._session_bytes + size
        if total > CLAUDE_MAX_SESSION_IMAGE_BYTES:
            raise ended_by_limit(self._trip.events, self._trip.stop(), name="session_image_bytes", value=total,
                                 limit=CLAUDE_MAX_SESSION_IMAGE_BYTES, termination=SESSION_FULL, reason="image_bytes",
                                 next_image_bytes=size)
        self._session_bytes = total
        self._parts().sent.extend(paths)
        self._call_images.extend(paths)

    def look(self) -> dict:
        """The rig's views now, each fitted to the run's view size with its mark drawn in it: {"look", "views": [{"label", "jpeg"}]}."""
        if self.ended is not None:
            return {"over": True}
        try:
            look = self._calls.call(ToolRequest("look"))        # by the harness: its own tool_call and tool_result rows
            if not look.ok:
                return {"refused": look.problems[0] if look.problems else look.text}
            views, size, label_of = [], VIEW_SIZES[self._trip.view_size], self._actions.looks
            for view in look.value["views"]:                    # the stored views, in the capture's order
                png = Path(view["image_path"])
                if size is not None:
                    png = fitted(png, size, png.with_name(f"{png.stem}.{self._trip.view_size}.png"))
                pitch = float((view.get("calibration") or {}).get("pitch_deg") or 0.0)
                label = direction_of(float(view["bearing_deg"]), pitch)
                mark = MARK.format(look=label_of, direction=label)
                views.append({"label": label, "view_id": view["view_id"], "mark": mark,
                              "sent": str(marked_jpeg(png, mark, png.with_suffix(".jpg")))})
            self._seen([f"rgb:{view['view_id']}" for view in views])
            self._sending([view["sent"] for view in views])
            depth = self._kept_depth(look.value) if "depth" in tool_input_reads(self._trip.tool_input) else {}
        except TRIP_ENDINGS as end:
            self._end(end)
            return {"over": True}
        self._last_look = self._call_value = {"target": "world", "look": label_of, "views": views,
                                              "observation_id": look.value.get("observation_id")}
        self._look_data = {"views": look.value["views"], "depth": depth, "rows": {}}
        return {"look": label_of, "views": [{"label": view["label"], "jpeg": _base64(view["sent"])} for view in views]}

    def map(self) -> dict:
        """The map, every time it is asked: {"jpeg", "topology" (a shown map's own parse, byte for byte, or under map_text list or
        list_xy the working map's compact list of it, ``trip.map_turn_text``), "position" (the oracle level's)}, and under map_gap
        stated_reading "topology_head" (``trip.map_turn_head``: the words observe puts before the reading in the place of its own; asked
        of the gate at each turn, and a closed gate ends the trip); {"jpeg": None} when the run withholds it."""
        if self.ended is not None:
            return {"over": True}
        if self.sent_map is None:
            self._call_code = NO_MAP
            return {"jpeg": None}
        head = getattr(self._trip, "map_turn_head", None)       # map_gap stated_reading (round 3 T12): its gate asked at each turn,
        if head is not None and map_gap_offer_problems():       # before anything is sent; a closed gate ends the trip (ours)
            self._end(RuntimeError("map_gap stated_reading: " + "; ".join(map_gap_offer_problems())))
            return {"over": True}
        try:
            marked = self._marked_map()
            self._seen(["map_image", *(["start_pose"] if self._trip.start_pose is not None else []),
                        *(["map_text"] if self._trip.parse_text is not None else []),
                        *(["true_pose"] if self._trip.tells_pose else []), *(["odometry"] if marked else [])])
            sent = marked["path"] if marked else self.sent_map["sent"]
            self._sending([sent])
            if marked:                      # sent: named on the call's row
                note = self._position_note(self._open[0], self._open[1])
                note["picture"] = Path(marked["path"]).relative_to(self._trip.dir).as_posix()
                note["picture_sha256"] = marked["sha256"]
                note["mark"] = [*marked["point"], marked["facing"]]
            position = self._position()
        except TRIP_ENDINGS as end:
            self._end(end)
            return {"over": True}
        self._call_value = {"target": "map", **self.sent_map, **({"sent": sent, "position_mark": marked} if marked else {})}
        return {"jpeg": _base64(sent), "topology": self._trip.map_turn_text, "position": position,
                **({"topology_head": head} if head is not None and self._trip.map_turn_text is not None else {})}

    def _marked_map(self) -> dict | None:
        """Under position tracked, while a position is tracked on the picture and its words are switched on (asked at each
        picture; a closed gate sends the plain map and is a close error of ours): the map as sent with the position drawn on it
        (``trip_position.TripPosition.picture``), noted for the call's row. None otherwise: the plain map."""
        if self._tracking is None or self._open is None:
            return None
        mark = self._tracking.mark()
        if mark is None:
            return None
        gate = tracked_position_offer_problems()
        if gate:
            self._tracking.errors.append({"type": "Refused", "message": "no marked map sent: " + "; ".join(gate)})
            return None
        return self._tracking.marked_picture(self.sent_map["png"], mark)

    def position(self) -> dict:
        """The oracle level's position after a step; none in any other run: no truth is read."""
        if self.ended is not None:
            return {"position": None}
        try:
            return {"position": self._position()}
        except TRIP_ENDINGS as end:
            self._end(end)
            return {"position": None}

    def _position(self) -> dict | None:
        oracle = self._trip.oracle
        if oracle is None or not self._trip.tells_pose:      # the start and its route row reads its two channels once, at the start
            return None
        self._seen(["true_pose"])                 # before the truth is read
        pose = oracle.read("pose")
        self._trip.reads += 1
        return start_pose_words({key: pose[key] for key in POSE_KEYS})     # its nearest node and goal distance stop here

    # -- a tool the harness serves inside observe's parentheses (inside.HARNESS_TOOLS) ---------------------------------------------------
    def jev(self, ask: Any = None, stand_in: bool = False) -> dict:
        """Jev as a tool the model asks inside observe's parentheses (O85, ``mapnav_agent.jev_tool``). ``ask``: the model's value,
        {"question", "options"}; Jev reads them as written, the last look's pictures as the model was sent them after
        ``jev_tool.LOOK_WORDS`` and the map as the model is given it after ``jev_tool.MAP_WORDS``. The request is charged on the run
        ledger as a decision-model call before it is sent, beside the navigator's call that asked for it, which is open while its tools
        run (a cap reached ends the trip there), and taken back when nothing was sent.
        ``stand_in``: the scripted cells' Jev, which sends nothing. {"text"}: the answer the model reads; {"refused"}: a value that is
        not one question and its options; {"failed"}: no answer came; {"over": True}: the trip has ended."""
        if self.ended is not None:
            return {"over": True}
        asked = jev_tool.asked(ask)
        if asked is None:
            self._call_code = BAD_ARGUMENTS
            return {"refused": jev_tool.REFUSAL}
        question, options = asked
        state: list = []
        shown = [f"message_from:{ROLE}"]            # what Jev is shown, by channel (``JEV_SEES``)
        if self._last_look is not None:
            views = self._last_look["views"]
            state += [("text", jev_tool.LOOK_WORDS.format(view_list=", ".join(view["label"] for view in views))),
                      *(("image", view["sent"]) for view in views)]
            shown += [f"rgb:{view['view_id']}" for view in views]
        if self.sent_map is not None:
            state += [("text", jev_tool.MAP_WORDS), ("image", self.sent_map["sent"])]
            shown.append("map_image")
        trip = self._trip
        missing = undeclared(JEV_SEES, shown)
        if missing:                                 # a harness bug: the trip ends before anything is sent
            self._end(ChannelError(f"Jev would be shown {missing}, which its declaration {list(JEV_SEES)} does not hold"))
            return {"over": True}
        try:
            if self._jev is None:
                self._jev = jev_tool.JevTool(record_dir=Path(trip.dir) / JEV_DIR,
                                             transport=jev_tool.stand_in if stand_in else None)
            charge_model_call(trip.ledger, jev_tool.STAGE, events=trip.events, stop_id=trip.stop(), within=STAGE)
        except jev_tool.JevAskError as exc:          # no key: nothing charged, nothing sent
            return {"failed": str(exc)}
        except TRIP_ENDINGS as end:
            self._end(end)
            return {"over": True}
        try:
            answer = self._jev.ask(question, options, state)
        except jev_tool.JevAskError as exc:
            if exc.kind == "image":                 # refused before anything was sent: the charge is taken back
                cancel_model_call(trip.ledger, jev_tool.STAGE)
            else:
                record_model_call(trip.ledger, jev_tool.STAGE, exc.usage, error=exc.kind)
            self._jev_row(shown, None, exc)
            return {"failed": str(exc)}
        record_model_call(trip.ledger, jev_tool.STAGE, answer.usage, elapsed_s=answer.elapsed_s)
        self._jev_row(shown, answer, None)
        self._call_value = {"target": "jev", "question": question, "options": options,
                            "probabilities": [probability for _, probability in answer.probabilities], "model": answer.model,
                            "stand_in": self._jev.stand_in}
        return {"text": answer.words()}

    def _jev_row(self, shown: Sequence[str], answer: Any, failure: Any) -> None:
        """One Jev request as a ``check`` row, as the blocked check's (``events.BlockedCheckRows``): the likeliest option as its verdict, its
        probability, each option's, the request's record folder, the error of one that brought no answer; ``x``: what it was shown (by
        channel), the model asked and the model the reply names, and whether it was the scripted cells' stand-in."""
        folder = getattr(answer if failure is None else failure, "record", None)
        record = None if folder is None else Path(folder).relative_to(self._trip.dir).as_posix()
        probabilities = None if failure is not None else dict(answer.probabilities)
        verdict, confidence = (None, None) if probabilities is None else max(answer.probabilities, key=lambda item: item[1])
        error = None if failure is None else {"type": type(failure).__name__, "message": str(failure), "kind": failure.kind,
                                              "record_path": record}
        self._trip.events.emit("check", self._trip.stop(), role=JEV_ROLE, question=JEV_QUESTION, verdict=verdict, confidence=confidence,
                               probabilities=probabilities, record=record, error=error,
                               x={"channels": sorted(set(shown)), "model": self._jev.model,
                                  "model_reported": None if failure is not None else answer.model, "stand_in": self._jev.stand_in})

    # -- what step runs --------------------------------------------------------------------------------------------------------------
    def _problem(self, kind: Any, value: Any) -> str | None:
        """What is wrong with one action primitive: the registry's step bounds, for the model's and for an outside tool's."""
        return step_action_problem(kind, value, self._trip.budgets.longest_walk_m, self._trip.step_actions, self._trip.picture,
                                   **({"arrival_mark": True} if self._arrival_mark is not None else {}))

    def check(self, actions: Any, outside: Sequence[str] = ()) -> dict:
        """What is wrong with a step's actions, before any of them runs, by the registry's step bounds; an outside action's value is its tool's
        to judge. Under trip_rules told (round 3 T22), a step with problems also gets "refused_end": what step.py's refusal of the whole step
        ends with (``mapnav_agent.tools.trip_rules_refusal_end`` of the problems as step.py joins them; step.py puts it after them only
        where it refuses the whole step, before any action ran, and not after an outside tool's motion, which it checks here too), its
        gate asked at each refusal: a closed gate ends the trip and sends none of its words (ours)."""
        budgets = self._trip.budgets
        problems = list(step_problems(actions, max_cap_m=budgets.longest_walk_m, max_actions=budgets.max_step_actions,
                                      outside=outside, offered=self._trip.step_actions, picture=self._trip.picture,
                                      **({"arrival_mark": True} if self._arrival_mark is not None else {})))
        if self._map is not None and self._open is not None and isinstance(actions, list):
            problems += self._mark_problems(actions)
        if self._go_to is not None and isinstance(actions, list):     # the go_to's look, view, point and depth, before anything runs
            problems += [line for line in self._go_to_problems(actions) if line not in problems]
        if self._arrival_mark is not None and isinstance(actions, list):     # the declaration's look, view, point and depth, likewise
            problems += [line for line in self._arrival_mark_problems(actions) if line not in problems]
        if self._tracking is not None and self._open is not None:     # the tracked position's own rule, and the step's record
            problems += [line for line in self._tracking.problems(actions) if line not in problems]
            if problems and self._open is not None:
                self._position_note(self._open[0], self._open[1])["refused"] = list(problems)
        if problems and getattr(self._trip, "trip_rules", "untold") == "told":
            if trip_rules_offer_problems():
                self._end(RuntimeError("trip_rules told: " + "; ".join(trip_rules_offer_problems())))
                return {"problems": problems}
            return {"problems": problems, "refused_end": trip_rules_refusal_end("; ".join(problems))}
        return {"problems": problems}

    def _mark_problems(self, actions: list) -> list[str]:
        """Under working_map on: the step's marks checked against the working map, its own localizes replayed
        (``working_map_loop.step_mark_problems``), each written to ``step_refusals.jsonl``; the lines the model reads, after the
        registry's, each with its ``actions[i]: `` prefix. A mark whose shape the registry's check already refused (code ARGS) is
        recorded and not said twice."""
        from mapnav_agent.working_map_loop import step_mark_problems
        from .trip_map import ref_of
        found = step_mark_problems(self._map.map, actions)
        if not found:
            return []
        seq = self._open[0]
        self._map_note(seq)["refusals"].extend(self._map.step_refusals(found, actions, stop=self._trip.stop(), ref=ref_of(seq)))
        return [problem.line for problem in found if problem.code != "ARGS"]

    def act(self, kind: str, value: Any) -> dict:
        """One action primitive, through the point controller: {"entry" (what it did, in step's words), "walked_total_m", "episode_over"}."""
        def walked() -> int | float:
            return whole_number(round(self._actions.walked_m, 1))

        if self.ended is not None or self.finished is not None:     # after the end: step writes the refusal (inside.OVER)
            return {"entry": {kind: value}, "over": True, "walked_total_m": walked(), "episode_over": True}
        problem = self._problem(kind, value)
        if problem:
            if kind == "declare_arrival" and self._arrival_mark is not None:     # its shape, counted as at the check
                self._arrival_mark.refused(problem)
            return {"entry": {kind: value, "refused": problem}, "walked_total_m": walked(), "episode_over": False}
        self._parts().channels.add("odometry")
        odom_before, trace_length = self._odometry(), len(self._odom_captures)
        try:
            entry = self._run(kind, value)
            if "refused" not in entry:
                self._capture_odometry()
            if self._aside and kind == "walk" and "walked_m" in entry:     # where it ended beside its line, by its own odometry (W4)
                aside = aside_m(odom_before, self._odometry())
                if aside is not None:
                    entry[ASIDE_KEY] = aside
            if self._tracking is not None and kind != AT:      # the tracker reads the robot's own odometry after each action
                self._tracking.moved(self._odometry())
            if self._odometer is not None:                     # so does the pose from the trip's start, after every action that ran
                self._odometer.moved(self._odometry())
        except NoOdometry as bug:            # a fix with no capture to tie it to: ours, never guessed (trip_position)
            self._end(bug)
            return {"entry": {kind: value}, "walked_total_m": walked(), "episode_over": True}
        except TRIP_ENDINGS as end:          # a cap, or the simulator's end of the episode: not a declared arrival
            # An action may capture its partial motion and then end the trip. Keep that capture once;
            # a cap reached before motion leaves the observation unchanged and adds nothing.
            if len(self._odom_captures) == trace_length and self._odometry() is not odom_before:
                self._capture_odometry()
            for row_kind, row_value, row in self._as_moves(kind, value, {kind: value}):     # a walk cut short: its metres unknown
                self._map_entries(row_kind, row_value, row, ran=False)
                self._graph_entries(row_kind, row_value, row, ran=False)
            if self._odometer is not None:     # the robot may have moved: the record's last pose is the capture it stands at now,
                odom = self._odometry()        # when one is held (none: the last one fed stays; never a guess); no line is sent
                if odom is not None:
                    self._odometer.moved(odom)
            self._end(end)
            return {"entry": {kind: value}, "walked_total_m": walked(), "episode_over": True}
        for row_kind, row_value, row in self._as_moves(kind, value, entry):
            self._map_entries(row_kind, row_value, row, ran=True)
            self._graph_entries(row_kind, row_value, row, ran=True)
        return {"entry": entry, "walked_total_m": walked(), "episode_over": self.finished is not None}

    @staticmethod
    def _as_moves(kind: str, value: Any, entry: Mapping[str, Any]) -> list[tuple[str, Any, Mapping[str, Any]]]:
        """One action's rows as the working map and the owned map take them (``working_map_loop.moves_of``: a turn row's degrees wait
        for the next walk row, which gives one ``moved``): the action itself, but a go_to that ran (round 3 T5), which is its turn and
        its walk, the numbers its entry shows; a go_to the trip's end cut short is a turn and a walk of unknown degrees and metres; a
        refused one, itself (it wrote nothing)."""
        if kind != GO_TO or "refused" in entry:
            return [(kind, value, entry)]
        if "walked_m" not in entry:                  # cut short by the trip's end: what it did is not known
            return [("turn", None, {"turn": None, "turned_deg": None}), ("walk", None, {"walk": None})]
        return [("turn", entry["turned_deg"], {"turn": entry["turned_deg"], "turned_deg": entry["turned_deg"]}),
                ("walk", entry["walked_m"], {"walk": entry["walked_m"], "walked_m": entry["walked_m"], "blocked": entry["blocked"]})]

    def _run(self, kind: str, value: Any) -> dict:
        if kind == LOCALIZE:
            return self._localize(value)
        if kind == AT:                   # the tracked position's at (P35): no motion
            return self._at(value)
        if kind == GO_TO:                # round 3 T5: the controller's approach of a point the model marked
            return self._go_to_run(value)
        if kind == OPEN_DOOR:            # fw-27 (1): the body's door policy; its refusal in the owner's words (fw-32 (c))
            result = self._calls.call(ToolRequest(OPEN_DOOR, {}))
            return {OPEN_DOOR: True} if result.ok else {OPEN_DOOR: True, "refused": result.text}
        if kind in WORKING_MAP_ACTIONS:      # a mark on the working map (offered under working_map on): the action as given, no motion
            return {kind: value}
        if kind == DECLARE_UNREACHABLE:
            self.cant = TripEnd(CANT, stop_id=self._trip.stop(), reason=value.strip(),
                                tool_call=None if self._open is None else self._open[0])
            return {DECLARE_UNREACHABLE: value}
        if kind == "declare_arrival" and self._arrival_mark is not None:     # round 3 T8: the declaration's mark, measured
            return self._arrival_mark_run(value)
        if kind == "declare_arrival":
            self._declare(value)
            return {"declare_arrival": value}
        if kind == "walk":
            result = self._calls.call(ToolRequest("walk", {"bearing_deg": 0.0, "cap_m": float(value)}))
            if not result.ok:
                return {"walk": whole_number(value), "refused": result.text}
            shortest = float(getattr(getattr(self._actions.executor, "params", None), "min_step_m", ControllerParams().min_step_m))
            return {"walk": whole_number(value), "walked_m": whole_number(round(float(result.value["walked_m"]), 1)),
                    "blocked": result.value.get("outcome") == "blocked", **({"too_short": True} if value < shortest else {})}
        result = self._calls.call(ToolRequest("turn", {"degrees": float(value)}))
        if not result.ok:
            return {"turn": whole_number(value), "refused": result.text}
        return {"turn": whole_number(value), "turned_deg": turned_words(float(value), result.value.get("turned_deg"))}

    def _declare(self, evidence: str) -> None:
        """A declared arrival with this evidence: the registry's declare_arrival by the harness, whose TripEnd is kept in ``arrival``."""
        try:
            self._calls.call(ToolRequest("declare_arrival", {"evidence": evidence.strip()}))
        except TripEnd as end:
            if not end.details.get("declared"):
                raise
            self.arrival = end

    def _localize(self, point: Any) -> dict:
        """One localize action (fw-19, P24 part C): a point [x, y] in pixels of the map picture as sent (checked by ``_problem`` first)
        becomes a counted ``localization`` row with its ``map_point`` [x / W, y / H] and no node, judged at the odometry time of the capture
        the robot stands at. Its entry in step's results is the point as the model gave it."""
        fx, fy = localize_map_point(point, self._trip.picture)
        observation = getattr(self._trip.executor, "last_observation", None)
        t_s = odometry_t_s(observation.odom.to_dict()) if observation is not None else None
        self._trip.events.emit("localization", self._trip.stop(), cause=None if self._open is None else self._open[0],
                               **localization_data(source=LOCALIZE_SOURCE, counted=True, node=None, loc_index=len(self.localized),
                                                   t_s=t_s, map_point=(fx, fy)))
        self.localized.append({"point": list(point), "map_point": [fx, fy]})
        return {LOCALIZE: point}

    # -- the tracked position (option position tracked, P35) ---------------------------------------------------------------------------
    def _odometry(self) -> Any:
        """The odometry of the capture the robot stands at (``OdomPose``, the robot's own estimate), or None before any capture."""
        observation = getattr(self._trip.executor, "last_observation", None)
        return None if observation is None else observation.odom

    def _capture_odometry(self) -> None:
        """Only the method's four odometry fields, never observation metadata or evaluation pose."""
        odom = self._odometry()
        if odom is not None:
            self._odom_captures.append({key: float(getattr(odom, key))
                                       for key in ("t_s", "x_m", "y_m", "yaw_rad")})

    def _position_note(self, seq: int, tool: str) -> dict:
        """What the tool call of this tool_call row stated and was sent under position tracked."""
        if self._position_step is None or self._position_step["seq"] != seq:
            self._position_step = {"seq": seq, "tool": tool, "stated": None, "form": None, "refused": [], "check": None,
                                   "text_sha256": None, "picture": None, "picture_sha256": None, "mark": None}
        return self._position_step

    def _at(self, value: Any) -> dict:
        """The step's at (``at_problem`` held it first): the tracker takes it at the odometry of the capture the robot stands at
        (``trip_position.TripPosition.state``; none: ``NoOdometry``). A fix is one counted localization row (``FIX_SOURCE``, its
        map point [x / W, y / H]), a tracked one row that does not count (``TRACKED_SOURCE``, its map point the tracked point's
        while it lies on the picture), lost none. Its entry in step's results is the at as the model gave it."""
        from .trip_position import FIX_SOURCE, TRACKED_SOURCE
        odom, stop = self._odometry(), self._trip.stop()
        stated = self._tracking.state(value, odom, stop)
        seq = None if self._open is None else self._open[0]
        if seq is not None:
            note = self._position_note(seq, self._open[1])
            note.update(stated=value, form=stated["form"], check=stated["check"])
        t_s = odometry_t_s(odom.to_dict()) if odom is not None else None
        width, height = self._trip.picture
        if stated["form"] == "fix":
            x, y = float(value["point"][0]), float(value["point"][1])
            self._trip.events.emit("localization", stop, cause=seq,
                                   **localization_data(source=FIX_SOURCE, counted=True, node=None, loc_index=len(self.localized),
                                                       t_s=t_s, map_point=(x / width, y / height)))
            self.localized.append({"point": [x, y], "map_point": [x / width, y / height], "source": FIX_SOURCE})
            if self._odometer is not None and self._odometer.form == "line":     # where the trip started by this fix: on its
                # record, and said after its tracked line; the odometry line's alone (fw-40), never the odometry tool's
                from .trip_odometry import start_json
                start = start_json(self._odometer.start(self._tracking.tracker.fix, self._tracking.m_per_px, self._tracking.picture))
                self._tracking.fixes[-1]["start"] = start
                if seq is not None:
                    self._odometry_note(seq)["start"] = start
        elif stated["form"] == "tracked":
            tracked = self._tracking.tracker.now()
            point = (None if tracked.point is None or not tracked.inside
                     else (tracked.point[0] / width, tracked.point[1] / height))
            self._trip.events.emit("localization", stop, cause=seq,
                                   **localization_data(source=TRACKED_SOURCE, counted=False, node=None, t_s=t_s, map_point=point))
        return {AT: value}

    def _position_line(self, seq: int, tool: str, value: Any) -> str | None:
        """The line after a step under position tracked (``trip_position.TripPosition.line``): only for step, only when the step ran
        at least one row, its result holds no error and the episode is not over (as the owned map's line), with the tracked
        position's words switched on (asked at each line; a closed gate sends none and is a close error of ours). It is made from
        the robot's odometry (the ``odometry`` channel) and, with a scale, the reading's scale bar (``map_text``)."""
        if self._tracking is None or tool != "step" or not isinstance(value, Mapping):
            return None
        ran = value.get("ran")
        if not (isinstance(ran, int) and ran >= 1) or "error" in value or value.get("episode_over") or self.finished is not None:
            return None
        gate = tracked_position_offer_problems()
        if gate:
            self._tracking.errors.append({"type": "Refused", "message": "no line sent after a step: " + "; ".join(gate)})
            return None
        note = self._position_note(seq, tool)
        text = self._tracking.line(note["check"])
        self._seen(["odometry", *(["map_text"] if self._tracking.m_per_px is not None else [])])
        note["text_sha256"] = _sha256(text)
        self._tracking.lines += 1
        return text

    # -- the odometry line (option odometry line, round 3 T3) -------------------------------------------------------------------------
    def _odometry_note(self, seq: int) -> dict:
        """What the tool call of this tool_call row was sent under odometry line."""
        if self._odometry_step is None or self._odometry_step["seq"] != seq:
            self._odometry_step = {"seq": seq, "start": None, "start_sha256": None, "pose": None, "odom": None, "text_sha256": None}
        return self._odometry_step

    def _odometry_text(self, seq: int, tool: str, value: Any) -> str | None:
        """The odometry line after a step under odometry line (``trip_odometry.TripOdometry.line``): only for step, only when the step ran
        at least one row, its result holds no error and the episode is not over (as every other line), with its words switched on
        (asked at each line; a closed gate sends none and is a close error of ours). Made from the robot's odometry alone."""
        if self._odometer is None or self._odometer.form != "line" or tool != "step" or not isinstance(value, Mapping):
            return None
        ran = value.get("ran")
        if not (isinstance(ran, int) and ran >= 1) or "error" in value or value.get("episode_over") or self.finished is not None:
            return None
        gate = odometry_offer_problems()
        if gate:
            self._odometer.errors.append({"type": "Refused", "message": "no odometry line sent after a step: " + "; ".join(gate)})
            return None
        from .trip_odometry import _pose_json, pose_json
        text = self._odometer.line()
        self._seen(["odometry"])
        note = self._odometry_note(seq)
        note.update(pose=pose_json(self._odometer.now()), odom=_pose_json(self._odometer.last), text_sha256=_sha256(text))
        self._odometer.lines += 1
        return text

    def odometry_call(self) -> dict:
        """The odometry tool, ``odometry`` (``odometry=tool``; W6's example of one skill as its own MCP tool): {"text"}: the robot's
        pose by its own odometry from the trip's start, in the odometry line's words (``trip_odometry.TripOdometry.line``), made from
        the capture the robot stands at, on the ``odometry`` channel; its ``mip_nav.odometry`` row follows the call's tool_result row
        (``_odometry_row``). {"over": True}: the trip has ended or the model has declared its end. With no odometry kept as a tool (none,
        or the line's), outside the tool's call, with its words switched off, or on any exception of ours after that, the trip ends
        with nothing sent (a close error of the odometry's; its termination is error, which the scorer counts as the method's
        failure, class C)."""
        if self.ended is not None or self.finished is not None:     # after a declared arrival or "can't" too, as step
            return {"over": True}
        odometer = self._odometer
        problem = ("no odometry is kept as a tool in this run" if odometer is None or odometer.form != "tool" else
                   "it came outside an odometry tool call" if self._open is None or self._open[1] != ODOMETRY_TOOL else
                   "; ".join(odometry_tool_offer_problems()) or None)
        if problem:
            if odometer is not None:
                odometer.errors.append({"type": "Refused", "message": f"the odometry tool: {problem}"})
            self._end(RuntimeError(f"the odometry tool: {problem}"))
            return {"over": True}
        try:
            from .trip_odometry import _pose_json, pose_json
            text = odometer.line()
            self._seen(["odometry"])
            note = self._odometry_note(self._open[0])
            note.update(pose=pose_json(odometer.now()), odom=_pose_json(odometer.last), text_sha256=_sha256(text))
            odometer.lines += 1
            self._call_value = pose_json(odometer.now())
            return {"text": text}
        except Exception as exc:        # noqa: BLE001 - a bug of ours: the trip ends, the model is sent nothing of it
            odometer.errors.append({"type": type(exc).__name__, "message": f"the odometry tool failed: {exc}"})
            self._end(exc)
            return {"over": True}

    def _start_sentence(self, seq: int) -> str:
        """After a fix's tracked line under odometry line: where the trip started by the fix (``mapnav_agent.tools.odometry_start``),
        with the odometry line's words switched on; "" for any other step, with the option off, and under odometry tool (whose
        sentence is the tool's answer alone, and whose step writes no odometry row to log one)."""
        if self._odometer is None or self._odometer.form != "line":
            return ""
        note = self._odometry_note(seq)
        if note["start"] is None:
            return ""
        gate = odometry_offer_problems()
        if gate:
            self._odometer.errors.append({"type": "Refused", "message": "no start sent after a fix: " + "; ".join(gate)})
            return ""
        from mapnav_toolkit.tracked_position import Start
        start = note["start"]
        text = odometry_start(Start(None if start["point"] is None else tuple(start["point"]), start["facing"], start["inside"]))
        note["start_sha256"] = _sha256(text)
        return text

    def _odometry_row(self, seq: int) -> None:
        """The call's ``mip_nav.odometry`` row, right after its tool_result row (and its tracked position row): one for every line
        sent (``trip_odometry.EVENT_KIND``)."""
        note, self._odometry_step = self._odometry_step, None
        if self._odometer is None or note is None or note["seq"] != seq or note["text_sha256"] is None:
            return
        from .trip_odometry import EVENT_KIND
        self._trip.events.emit(EVENT_KIND, self._trip.stop(), cause=seq, **note["pose"], odom=note["odom"],
                               start=None if note["start_sha256"] is None else {**note["start"], "text_sha256": note["start_sha256"]},
                               text_sha256=note["text_sha256"])

    def ask_where_call(self) -> dict:
        """The ask_where tool (``ask_where=<questions>``, W6: the robot asks a person nearby where it is), in its labelled oracle row
        (``trip.ORACLE_ASK_WHERE``): while questions are left, {"position": {fx, fy, h}, "text"}: one read of the relay's pose (the
        oracle level's, on the ``true_pose`` channel, its numbers as the oracle level tells them: ``start_pose_words``; its nearest node
        and goal distance stop here) and the questions left after it (``mapnav_agent.tools.ask_where_left``); past the count, {"text":
        ``ASK_WHERE_NONE_LEFT``}, nothing read. Its ``mip_nav.ask_where`` row follows the call's tool_result row (``_ask_where_row``).
        {"over": True}: the trip has ended or the model has declared its end. With no questions allowed, outside the tool's call, in
        another row, with its words switched off, or on any exception of ours after that, the trip ends with nothing sent (a close
        error of the tool's; its termination is error, which the scorer counts as the method's failure, class C)."""
        if self.ended is not None or self.finished is not None:     # after a declared arrival or "can't" too, as step
            return {"over": True}
        asked = self.ask_where
        problem = ("no questions are allowed in this run" if asked is None else
                   "it came outside an ask_where tool call" if self._open is None or self._open[1] != ASK_WHERE_TOOL else
                   "the run is not the ask_where row" if self._trip.oracle is None
                   or getattr(self._trip, "oracle_row", None) != ASK_WHERE_ROW else
                   "; ".join(ask_where_offer_problems()) or None)
        if problem:
            if asked is not None:
                asked["errors"].append({"type": "Refused", "message": f"the ask_where tool: {problem}"})
            self._end(RuntimeError(f"the ask_where tool: {problem}"))
            return {"over": True}
        try:
            asked["asked"] += 1                         # every question is counted and numbered, past the count too
            note = {"seq": self._open[0], "question": asked["asked"], "steps": int(self.served["step"]),
                    "model_call": self._trip.stop(), "pose": None, "told": None}
            if asked["answered"] >= asked["questions"]:       # past the count: nothing is read
                note.update(left=0, text_sha256=_sha256(ASK_WHERE_NONE_LEFT))
                self._ask_where_step = note
                self._call_value = {"answered": False, "left": 0}
                return {"text": ASK_WHERE_NONE_LEFT}
            self._seen(["true_pose"])                 # before the truth is read
            pose = self._trip.oracle.read("pose")
            self._trip.reads += 1
            asked["answered"] += 1
            told = start_pose_words({key: pose[key] for key in POSE_KEYS})     # the oracle level's numbers, as it tells them
            left = asked["questions"] - asked["answered"]
            text = ask_where_left(left)
            note.update(pose={key: float(pose[key]) for key in POSE_KEYS}, told=dict(told), left=left, text_sha256=_sha256(text))
            asked["answers"].append({key: note[key] for key in ("seq", "question", "steps", "model_call", "pose", "told", "left")})
            self._ask_where_step = note
            self._call_value = {"answered": True, "told": dict(told), "left": left}
            return {"position": told, "text": text}
        except TRIP_ENDINGS as end:
            self._end(end)
            return {"over": True}
        except Exception as exc:        # noqa: BLE001 - a bug of ours: the trip ends, the model is sent nothing of it
            asked["errors"].append({"type": type(exc).__name__, "message": f"the ask_where tool failed: {exc}"})
            self._end(exc)
            return {"over": True}

    def _ask_where_row(self, seq: int) -> None:
        """The call's ``mip_nav.ask_where`` row, right after its tool_result row: one for every question asked, answered or past the
        count (``ASK_WHERE_EVENT``): which question, the steps taken and the model call it came in, the pose read (null past the count)
        and its numbers as told, the questions left, and the sha256 of the count's words as sent."""
        note, self._ask_where_step = self._ask_where_step, None
        if self.ask_where is None or note is None or note["seq"] != seq:
            return
        self._trip.events.emit(ASK_WHERE_EVENT, self._trip.stop(), cause=seq,
                               **{key: note[key] for key in ("question", "steps", "model_call", "pose", "told", "left", "text_sha256")})

    def _position_row(self, seq: int, result: ToolResult) -> None:
        """The call's ``mip_nav.tracked_position`` row, right after its tool_result row (whichever path wrote that): one for every
        step (refused or run) and for every observe that sent a marked map (``trip_position.EVENT_KIND``)."""
        from .trip_position import EVENT_KIND, _check_json, refusal_code
        note, self._position_step = self._position_step, None
        if self._tracking is None:
            return
        if note is None or note["seq"] != seq:
            if result.tool != "step":
                return
            note = {"seq": seq, "tool": result.tool, "stated": None, "form": None, "refused": [], "check": None,
                    "text_sha256": None, "picture": None, "picture_sha256": None, "mark": None}
        if note["tool"] == "step":
            self._tracking.steps += 1
            codes = [refusal_code(line) for line in note["refused"]]
            if codes:
                self._tracking.refused_steps += 1
                self._tracking.refused.update(codes)
        else:
            codes = []
        ran = note["tool"] == "step" and not codes and note["form"] is not None
        self._trip.events.emit(EVENT_KIND, self._trip.stop(), cause=seq, tool=note["tool"], stated=note["stated"],
                               form=note["form"], refused=codes, tracked=self._tracking.tracked_now() if ran else None,
                               check=_check_json(note["check"]), text_sha256=note["text_sha256"], picture=note["picture"],
                               picture_sha256=note["picture_sha256"], mark=note["mark"])

    # -- the go_to action (option go_to point, round 3 T5) -------------------------------------------------------------------------------
    def _go_to_aim(self, value: Any) -> dict | str:
        """Where a go_to of this shape would aim now, or the words of its refusal (``_aim`` with go_to's words: ``GO_TO_NO_LOOK``,
        ``GO_TO_NO_DEPTH``; its faults ``GoToFault``, the go_to's close errors)."""
        return self._aim(value, no_look=GO_TO_NO_LOOK, no_depth=GO_TO_NO_DEPTH, name=GO_TO, fault=GoToFault, errors=self._go_to.errors)

    def _arrival_aim(self, value: Any) -> dict | str:
        """Where a declaration's mark of this shape lies now, or the words of its refusal (``_aim`` with the measured arrival's words:
        ``ARRIVAL_MARK_NO_LOOK``, ``ARRIVAL_MARK_NO_DEPTH``; its faults ``ArrivalMarkFault``, the measured arrival's close errors). A
        range that is not a finite number above 0 is no depth too (``arrival_mark_verdict``: the rule's own guard)."""
        aim = self._aim(value, no_look=ARRIVAL_MARK_NO_LOOK, no_depth=ARRIVAL_MARK_NO_DEPTH, name="declare_arrival",
                        fault=ArrivalMarkFault, errors=self._arrival_mark.errors)
        if isinstance(aim, dict) and arrival_mark_verdict(aim["measured_m"], self._arrival_mark.radius_m) == "no_depth":
            self._seen(["depth_point"])
            return ARRIVAL_MARK_NO_DEPTH
        return aim

    def _aim(self, value: Any, *, no_look: str, no_depth: str, name: str, fault: type, errors: list) -> dict | str:
        """Where a point of this shape ({"view", "point"}, more keys ignored) lies now, or the words of its refusal: a look since the
        robot last moved or turned whose capture the robot still stands at (``no_look``); its view named as the model was shown it
        (``GO_TO_VIEW``); its point inside that picture as sent, 0 <= x <= W and 0 <= y <= H (``GO_TO_POINT``), mapped to the frame's
        pixel (``pictures.sent_to_frame``, by the picture's size as sent and the frame's own); and a range there by the depth camera
        (``PointController.target``, no motion; a range from level ground or none: ``no_depth``). The aim: {view, view_id, point,
        sent, pixel, frame, bearing_deg, measured_m, range_source}. A ValueError of ``target`` (the view's own camera has no frame,
        or the pixel lies off it: with the right camera a point inside the picture is inside the frame) is ours: a close error in
        ``errors``, and ``fault``, which ends the trip with no words of it sent. go_to's aim and the declaration's mark are this one
        reading (round 3 T5, T8): ``name`` names the action in the close error."""
        from PIL import Image
        look, data, actions = self._last_look, self._look_data, self._actions
        seen = getattr(actions, "seen", None)
        current = getattr(self._trip.executor, "last_observation", None)
        if (look is None or data is None or seen is None or getattr(actions, "moved_since_look", True) or current is None
                or current.id != seen.id or look.get("observation_id") != seen.id):
            return no_look
        index = next((i for i, view in enumerate(look["views"]) if view["label"] == value["view"]), None)
        if index is None:
            return go_to_view_refusal([view["label"] for view in look["views"]])
        view, stored = look["views"][index], data["views"][index]
        with Image.open(view["sent"]) as picture:
            sent = picture.size
        x, y = float(value["point"][0]), float(value["point"][1])
        if not (0 <= x <= sent[0] and 0 <= y <= sent[1]):
            return go_to_point_refusal(*sent)
        frame = (int(stored["calibration"]["width"]), int(stored["calibration"]["height"]))
        pixel = sent_to_frame((x, y), sent, frame)
        try:
            target = self._trip.executor.target(view["view_id"], pixel, seen)
        except ValueError as exc:
            errors.append({"type": fault.__name__, "message": f"{name} of {value!r} could not be aimed: {exc}"})
            raise fault(f"{name} could not be aimed (a fault of ours): {exc}") from None
        if target.range_source != "depth" or target.range_m is None:
            self._seen(["depth_point"])         # the refusal tells what the depth camera measured there: nothing
            return no_depth
        return {"view": value["view"], "view_id": view["view_id"], "point": [value["point"][0], value["point"][1]], "sent": list(sent),
                "pixel": [pixel[0], pixel[1]], "frame": list(frame), "bearing_deg": target.bearing_deg, "measured_m": target.range_m,
                "range_source": target.range_source}

    def _go_to_problems(self, actions: list) -> list[str]:
        """Under go_to point, before anything of the step runs: each go_to of the step refused, as "actions[i]: <words>", by its shape,
        by the step's own list (a walk, a turn or a go_to before it: the registry's ``step_problems`` says it, and it is counted here),
        or by where it would aim now (``_go_to_aim``); each refusal counted by kind once."""
        out = []
        for i, action in enumerate(actions):
            if not (isinstance(action, dict) and len(action) == 1 and GO_TO in action):
                continue
            value = action[GO_TO]
            words = go_to_shape_problem(value)
            if words is None and any(isinstance(earlier, dict) and len(earlier) == 1 and next(iter(earlier)) in GO_TO_AFTER
                                     for earlier in actions[:i]):
                words = GO_TO_NO_LOOK
            if words is None:
                try:
                    aim = self._go_to_aim(value)
                except (GoToFault, ChannelError) as fault:   # ours: the trip ends, the step is answered with the end's words
                    self._end(fault)
                    return out
                words = aim if isinstance(aim, str) else None
            if words is not None:
                self._go_to.refused(words)
                out.append(f"actions[{i}]: {words}")
        return out

    def _go_to_run(self, value: Any) -> dict:
        """One go_to (its shape held by ``_problem`` first): its gate asked (switched off: the trip ends with nothing sent, a close error
        of ours); its aim (``_go_to_aim``: a refusal is the entry's, counted); then the registry's go_to by the harness
        (``ActionTools.go_to``: the controller's approach, its cap the trip's ``TripGoTo.cap_m``). The entry: the action as given,
        ``measured_m`` (the range before the robot moved), ``turned_deg``, ``walked_m``, ``left_m`` (how far the point is where the
        robot stopped, by odometry), ``blocked``; numbers as walk's are written."""
        gate = go_to_offer_problems()
        if gate:
            self._go_to.errors.append({"type": "Refused", "message": "no go_to run: " + "; ".join(gate)})
            raise RuntimeError("go_to: " + "; ".join(gate))
        aim = self._go_to_aim(value)
        if isinstance(aim, str):
            self._go_to.refused(aim)
            return {GO_TO: value, "refused": aim}
        self._seen(["depth_point"])             # the entry tells a depth-measured distance: declared, or nothing is sent
        note = {**aim, "walked_m": None, "left_m": None, "turned_deg": None, "go_arounds": None, "ending": "trip_ended",
                "blocked_note": None}
        if self._open is not None:
            if self._go_to_step is None or self._go_to_step[0] != self._open[0]:
                self._go_to_step = [self._open[0], []]
            self._go_to_step[1].append(note)
        self._go_to.ran += 1
        result = self._calls.call(ToolRequest(GO_TO, {"view_id": aim["view_id"], "pixel": aim["pixel"], "cap_m": self._go_to.cap_m}))
        if not result.ok:                       # the tool's own rules, asked again: the step and the action disagree
            self._go_to.ran -= 1
            if self._go_to_step is not None and note in self._go_to_step[1]:
                self._go_to_step[1].remove(note)
            words = result.text
            try:
                self._go_to.refused(words)
            except ValueError:                  # not one of the option's words: ours, never the model's to read
                raise RuntimeError(f"go_to: the tool refused in words that are not the option's: {words!r}") from None
            return {GO_TO: value, "refused": words}
        done = result.value
        note.update(walked_m=done["walked_m"], left_m=done["left_m"], turned_deg=done["turned_deg"], go_arounds=done["go_arounds"],
                    ending=done["outcome"], blocked_note=done["blocked_note"])
        return {GO_TO: value, GO_TO_MEASURED: whole_number(round(float(done["measured_m"]), 1)),
                "turned_deg": turned_words(float(done["bearing_deg"]), done["turned_deg"]),
                "walked_m": whole_number(round(float(done["walked_m"]), 1)),
                GO_TO_LEFT: whole_number(round(float(done["left_m"]), 1)), "blocked": done["outcome"] == "blocked"}

    def _go_to_row(self, seq: int) -> None:
        """The call's ``mip_nav.go_to`` rows, right after its tool_result row: one for each go_to that ran (``trip_go_to.EVENT_KIND``)."""
        step, self._go_to_step = self._go_to_step, None
        if self._go_to is None or step is None or step[0] != seq:
            return
        from .trip_go_to import EVENT_KIND
        for note in step[1]:
            self._trip.events.emit(EVENT_KIND, self._trip.stop(), cause=seq, **note)

    # -- the measured arrival (option arrival_mark depth, round 3 T8) ---------------------------------------------------------------
    def _arrival_mark_problems(self, actions: list) -> list[str]:
        """Under arrival_mark depth, before anything of the step runs: each declaration of the step refused, as "actions[i]: <words>",
        by its shape (the plain text form too), by the step's own list (a walk, a turn, a go_to or an open_door before it: the
        registry's ``step_problems`` says it, and it is counted here), or by where its mark lies now (``_arrival_aim``: no fresh look,
        the view, the point, no depth there); each refusal counted by kind once. The radius is the action's to judge (``act``): a
        declaration that is too far is the step's result, with its measured distance. With the gate closed (a patch mid-trip) the trip
        ends with nothing of the option sent."""
        mark, out = self._arrival_mark, []
        declared = [i for i, action in enumerate(actions) if isinstance(action, dict) and len(action) == 1 and "declare_arrival" in action]
        if declared and arrival_mark_offer_problems():
            gate = arrival_mark_offer_problems()
            mark.errors.append({"type": "Refused", "message": "no declaration checked: " + "; ".join(gate)})
            self._end(RuntimeError("declare_arrival: " + "; ".join(gate)))
            return out
        for i in declared:
            value = actions[i]["declare_arrival"]
            words = arrival_mark_shape_problem(value)
            if words is None and any(isinstance(earlier, dict) and len(earlier) == 1 and next(iter(earlier)) in ARRIVAL_MARK_AFTER
                                     for earlier in actions[:i]):
                words = ARRIVAL_MARK_NO_LOOK
            if words is None:
                try:
                    aim = self._arrival_aim(value)
                except (AimFault, ChannelError) as fault:   # ours: the trip ends, the step is answered with the end's words
                    self._end(fault)
                    return out
                words = aim if isinstance(aim, str) else None
            if words is not None:
                mark.refused(words)
                out.append(f"actions[{i}]: {words}")
        return out

    def _arrival_mark_run(self, value: Any) -> dict:
        """One declaration (its shape held by ``_problem`` first): its gate asked (switched off: the trip ends with nothing sent, a
        close error of ours); where its mark lies (``_arrival_aim``: a refusal is the entry's, counted); then the rule
        (``arrival_mark_verdict``: the depth camera's range as told, one decimal, at most the radius step's words state). It stands: the
        trip ends as a declared arrival ends it without the option (``_declare``, with the evidence; the entry is the action as given).
        Farther: refused, nothing ends; the entry is the action as given, ``measured_m`` (that one number) and the refusal's words
        (``arrival_mark_too_far``). Each declaration measured gets its row (``_arrival_mark_row``): the told range, the unrounded one
        (``range_m``) and the marked point's height above the level ground (``height_m``, by the controller's own reading; told to
        no model)."""
        mark = self._arrival_mark
        gate = arrival_mark_offer_problems()
        if gate:
            mark.errors.append({"type": "Refused", "message": "no declaration measured: " + "; ".join(gate)})
            raise RuntimeError("declare_arrival: " + "; ".join(gate))
        aim = self._arrival_aim(value)
        if isinstance(aim, str):
            mark.refused(aim)
            return {"declare_arrival": value, "refused": aim}
        self._seen(["depth_point"])             # the result tells a depth-measured distance, or its end tells it was within: declared
        told = arrival_mark_told(aim["measured_m"])
        stood = arrival_mark_verdict(aim["measured_m"], mark.radius_m) == "stands"
        height = self._trip.executor.point_height(aim["view_id"], tuple(aim["pixel"]), self._actions.seen)
        mark.measured += 1
        if self._open is not None:
            if self._arrival_step is None or self._arrival_step[0] != self._open[0]:
                self._arrival_step = [self._open[0], []]
            self._arrival_step[1].append({**aim, "measured_m": told, "range_m": aim["measured_m"],
                                          "height_m": None if height is None else round(float(height), 3) + 0.0,     # never -0.0
                                          "radius_m": mark.radius_m, "stood": stood})
        if not stood:
            mark.too_far += 1
            return {"declare_arrival": value, GO_TO_MEASURED: told, "refused": arrival_mark_too_far(aim["measured_m"], mark.radius_m)}
        mark.stood += 1
        self._declare(value["evidence"])
        return {"declare_arrival": value}

    def _arrival_mark_row(self, seq: int) -> None:
        """The call's ``mip_nav.arrival_mark`` rows, right after its tool_result row: one for each declaration measured
        (``trip_arrival_mark.EVENT_KIND``); a declaration that stood gets its ``arrival_declared`` row when the trip's result is
        written, after these."""
        step, self._arrival_step = self._arrival_step, None
        if self._arrival_mark is None or step is None or step[0] != seq:
            return
        from .trip_arrival_mark import EVENT_KIND
        for note in step[1]:
            self._trip.events.emit(EVENT_KIND, self._trip.stop(), cause=seq, **note)

    # -- the routes ablation's tool (fw-22) ---------------------------------------------------------------------------------------------
    def routes(self, ask: Any = None) -> dict:
        """Up to three routes on the method's own parse (``mapnav_toolkit.routes``) from its node nearest the point the model last
        localized (``trip.nearest_node``, P24: method side, map fractions, no truth) to the one
        it names, ``ask`` = {"to": "<node id or place name>"}: each as its node ids and the ways it needs. {"text"}: the answer; {"refused"}:
        a value that is not one destination, no localization yet, a name the parse does not hold, or no route; {"over": True}: the trip
        has ended. Its routes go on the record (the call's value), the cheapest first."""
        if self.ended is not None or self.finished is not None:     # after a declared arrival or "can't" too, as step
            return {"over": True}
        from mapnav_toolkit.routes import alternatives, routes_text
        from mapnav_toolkit.topo import resolve_place
        topo = self._trip.routes_topo
        to = ask.get("to") if isinstance(ask, Mapping) and set(ask) == {"to"} else None
        if not (isinstance(to, str) and to.strip()):
            self._call_code = BAD_ARGUMENTS
            return {"refused": ROUTES_VALUE}
        to = to.strip()
        if not self.localized:
            self._call_code = GATE                 # a call-order rule: localize first
            return {"refused": ROUTES_FIRST}
        start = self._trip.nearest_node(self.localized[-1]["map_point"])     # P24: the parse's node nearest the point
        if to in topo.nodes:
            goals = (to,)
        else:
            try:
                goals = resolve_place(topo.places, to)
            except KeyError:
                self._call_code = BAD_ARGUMENTS
                return {"refused": ROUTES_UNKNOWN.format(to=to)}
        try:
            offered = alternatives(topo, start, goals)
        except ValueError:
            self._call_code = BAD_ARGUMENTS        # a destination the parse holds no route to
            return {"refused": ROUTES_NONE.format(start=start, to=to)}
        try:
            self._seen(["map_text"])            # made from the parse: a run that shows it
        except ChannelError as end:
            self._end(end)
            return {"over": True}
        self._call_value = {"target": "routes", "from": start, "from_map_point": self.localized[-1]["map_point"], "to": to,
                            "goal_nodes": list(goals),
                            "routes": [route.to_dict() for route in offered]}
        return {"text": ROUTES_HEAD.format(start=start, to=to) + "\n" + routes_text(topo, offered)}

    def inputs(self) -> dict:
        """What a cell's ``pass`` may name for an outside tool (``TOKENS``), as the run's type of input holds it: the map's file, the last
        look's views as the model was sent them, those views with each camera's depth, and the method's odometry trace.
        The trace starts at construction (after the trip's first capture), then grows per action that ran. Metadata
        comes from run_info or trip attributes; hand-built trips without identity use the deterministic trip:0 seed."""
        held = set(tool_input_reads(self._trip.tool_input))
        served = {"$map.path": lambda: (self.sent_map or {}).get("sent"),
                  "$odom.trace": lambda: {"seed": self._odom_seed, "captures": [dict(row) for row in self._odom_captures]},
                  "$look.views": lambda: [{"label": view["label"], "path": view["sent"]} for view in (self._last_look or {}).get("views", [])],
                  "$look.views_depth": lambda: self._views_with(TOKENS["$look.views_depth"])}
        return {token: value() for token, value in served.items() if set(TOKENS[token]) <= held}

    def _kept_depth(self, look: Mapping[str, Any]) -> dict:
        """Each view's depth of the look's capture, kept with the look: the executor keeps depth only of the capture the robot stands at."""
        cameras = [frame.camera_id for frame in self._actions.seen.frames]
        return {view["view_id"]: self._trip.executor.depth_frame(look["observation_id"], camera_of_view(view["view_id"], cameras)
                                                                 or view["view_id"])
                for view in look["views"]}

    def _views_with(self, kinds: Sequence[str]) -> list:
        """The last look's views with these data kinds (``mapnav_agent.tool_inputs.look_rows``), each with its label and the picture the
        model was sent; made once a look."""
        data = self._look_data
        if data is None:
            return []
        if tuple(kinds) not in data["rows"]:
            record_dir = getattr(self._trip.ledger, "record_dir", None)
            rows = look_rows(data["views"], kinds, depth_of=data["depth"].get, folder=self._trip.dir / TOOL_DATA_DIR,
                             recorded=None if record_dir is None else Path(record_dir) / SENSORS_DIR)
            data["rows"][tuple(kinds)] = [{"label": view["label"], "path": view["sent"], **row}
                                          for view, row in zip(self._last_look["views"], rows)]
        return data["rows"][tuple(kinds)]

    # -- the recorder's ----------------------------------------------------------------------------------------------------------------
    def _guarded(self, step: Callable[..., None], *args: Any) -> dict:
        """A cap reached here ends the trip, so the model is not called again; past an arrival nothing is left to stop."""
        try:
            step(*args)
        except TRIP_ENDINGS as end:
            if self.finished is None:
                self._end(end)
        return {}

    def told(self, text: str, tools: Any = None, asks: bool = False, client: Mapping[str, Any] | None = None) -> dict:
        """What the next model call reads, from the seat's own stream; ``asks``: all of it is there, and the call has begun. With the briefing come
        the tools the session is offered and ``client``, the CLI the seat runs as MIP's seat pinned it ({"path", "sha256", "version": what its
        ``--version`` printed, probed once}), None for a seat that runs none."""
        if self.ended is not None:
            return {}
        self._told.append(text)
        if self._done:      # a tool result told (the recorder tells once per result): the oldest finished tool call's parts go with it
            done = self._done.popleft()
            self._pending.sent.extend(done.sent)
            self._pending.channels.update(done.channels)
            self._pending.used.extend(done.used)
        if tools is not None:
            self._offered = tools
        if client is not None:
            self._client = dict(client)
        return self._guarded(self._begin_call) if asks else {}

    def replied(self, tokens: Mapping[str, int] | None, cost_usd: float | None, session_id: str | None, reply: str,
                model: str | None = None) -> dict:
        """A model call's reply: ``tokens`` MIP's ledger row of it (mip.core.pricing), None while the seat has not told them; ``model`` the id the
        client reported for it (the Claude seat's message names one, the Codex seat's none)."""
        return self._guarded(self._reply, tokens, cost_usd, session_id, reply, model)

    def settled(self, tokens: Mapping[str, int] | None, cost_usd: float | None, session_id: str | None, reply: str | None,
                failure: Mapping[str, Any] | None = None, stopped: bool = False, model: str | None = None,
                cost_source: str = "price_table") -> dict:
        """The session's totals, from the seat at its end or, ``stopped``, from its record of a session stopped before that: the call still open
        takes up what the rows so far do not hold. ``failure``: what the seat reports of a session that failed: {"message", "status" (the API's HTTP
        status) or "refusal"}. ``model``: the id the client reported for the last reply, as ``replied``'s. ``cost_source``: where ``cost_usd``
        comes from, in the gateway's words: "cli", the CLI's own figure for the session, or "price_table", MIP's prices of its tokens."""
        return self._guarded(self._settle, tokens, cost_usd, session_id, reply, failure, stopped, model, cost_source)

    def _begin_call(self) -> None:
        """A model call has begun: what it reads goes on the record, the ledger charges it (a cap reached ends the trip), and its start
        row says it is pending, which is what the runner's watchdog waits on."""
        if self._start is not None:
            return
        self._began = time.monotonic()
        trip, index = self._trip, len(self.rows) + 1
        parts = self._pending
        text, sent, channels = "\n\n".join(self._told), list(parts.sent), sorted(parts.channels)
        missing = undeclared(trip.sees, channels)
        if missing:
            raise ChannelError(f"role {ROLE!r} is sent {missing}, which its declaration {list(trip.sees)} does not hold")
        self._told, self._pending = [], _Parts()
        image_bytes = sum(Path(path).stat().st_size for path in sent)
        self._called_bytes += image_bytes
        self._write_call(index, text, sent, parts.used)
        trip.calls = index
        over = None
        try:
            charge_model_call(trip.ledger, STAGE, events=trip.events, stop_id=index)
        except TripEnd as end:          # the seat may have sent it all the same: it keeps its rows
            over = end
        self._charged = over is None
        self._start = trip.events.emit("model_call", index, role=ROLE, phase="start", reason=REASON, session_index=0,
                                       first_in_session=index == 1, images=len(sent), image_bytes=image_bytes,
                                       session_image_bytes=self._called_bytes, text_sha256=_sha256(text), channels=channels)
        if over is not None:
            raise over

    def _close_call(self, counts: Mapping[str, int | None], cost_usd: float | None, session_id: str | None, reply: str | None,
                    error: str | None = None, model: str | None = None, cost_source: str = "price_table") -> dict:
        if self._start is None:         # a reply with no tool result before it
            self._begin_call()
        trip, index = self._trip, len(self.rows) + 1
        known = counts.get("input_tokens") is not None and counts.get("output_tokens") is not None
        elapsed = None if self._began is None else round(time.monotonic() - self._began, 3)
        record = {"call_index": index, "backend": trip.seat.backend, "model": trip.seat.model, "model_reported": model, "effort": trip.seat.effort,
                  "session_id": session_id, "session_index": 0, "first_in_session": index == 1, "elapsed_s": elapsed, **counts,
                  "reasoning_tokens": None, "context_tokens": counts["input_tokens"] + counts["output_tokens"] if known else None,
                  "cost_usd": cost_usd, "cost_source": None if cost_usd is None else cost_source, "error": error}
        if self._client is not None:    # a call through a command-line client: its version and the snapshot it reported (rule 10.5), as a gateway's
            version = VERSION_NUMBER.search(str(self._client.get("version") or ""))
            record[CLIENT_FIELD] = version.group(0) if version else None
            record[SNAPSHOT_FIELD] = model_snapshot(trip.seat.model, model)
        start, self._start = self._start, None
        if self._charged:
            charged = self._net_of_advance(record)
            record_model_call(trip.ledger, STAGE, charged, elapsed_s=elapsed, error=error)
            self._took(charged, charged["cost_usd"])
        trip.events.emit("model_call", index, role=ROLE, phase="end", cause=start, ok=error is None, call_index=index,
                         record=f"calls/{index:04d}", usage=record, reply_sha256=None if error is not None else _sha256(reply or ""),
                         error=None if error is None else {"type": "TripEnded", "message": error}, attempt=None, final=None)
        self.rows.append(record)
        return record

    def _look_for_session(self, session_id: str | None) -> None:
        """The Claude seat: whether the CLI's session file has been seen at a reply (``client_text.session_file``). MIP's recorder reads
        each call's usage from it; without it the seat tells the stream's figures of each message as it began, too low, and a stopped
        session settles with none, so a trip that made calls and never saw it has its usage unknown (``trip.MipNavTrip.run``). Looked for
        at each reply until found, never waited for: a verb held here would hold the session's next tool call behind it."""
        if self._trip.seat.name == CLAUDE_SEAT and not self.session_seen and client_text.session_file(session_id) is not None:
            self.session_seen = True

    # -- the ledger, kept up with the session file (the Claude seat) -------------------------------------------------------------------
    def _keep_up(self, step: Callable[..., None], *args: Any) -> None:
        """A step of keeping the ledger up with the session file (``_label_row``, ``_catch_up``), which never ends the call it serves:
        whatever it raises, the reader is taken as failed (``usage_reader_failed``), and the trip then takes its usage as unknown, as
        it does a missing session file (``trip.usage_source``): no path ends with a low usage under a clean label."""
        if self.usage_reader_failed:
            return
        try:
            step(*args)
        except Exception as exc:        # noqa: BLE001 - recorded, and the usage is then unknown
            self.usage_reader_failed = f"{type(exc).__name__}: {exc}"

    def _took(self, counts: Mapping[str, Any], cost: float | None) -> None:
        """What was just charged on the ledger for this trip's calls."""
        for key in LEDGER_FIELDS:
            self._ledger_has[key] += counts.get(key) or 0
        self._ledger_cost += cost or 0.0

    def _net_of_advance(self, usage: Mapping[str, Any]) -> dict:
        """``usage`` (a row's or a session rest's) less what the ledger already took of it ahead (``_catch_up``'s advance): a figure the
        session file showed before the row that reports it is never charged twice. Unknown values stay unknown."""
        out = dict(usage)
        for key in LEDGER_FIELDS:
            if isinstance(out.get(key), int):
                taken = min(out[key], self._advance[key])
                out[key], self._advance[key] = out[key] - taken, self._advance[key] - taken
        if isinstance(out.get("cost_usd"), (int, float)):
            taken = min(out["cost_usd"], self._advance_cost)
            out["cost_usd"], self._advance_cost = out["cost_usd"] - taken, self._advance_cost - taken
        return out

    def _charge_rest(self, delta: Mapping[str, int], cost: float | None, *, ahead: bool = False) -> None:
        """Charge on the ledger what a session spent beyond what it holds (``Ledger.record_session_rest``, counting no call)."""
        trip = self._trip
        if trip.ledger is None or not (any(delta.values()) or cost):
            return
        trip.ledger.record_session_rest(STAGE, {"input_tokens": delta["input_tokens"], "output_tokens": delta["output_tokens"],
                                                "cost_usd": cost})
        self._took(delta, cost)
        if ahead:                       # taken before the row or the rest that reports it: netted out of that (``_net_of_advance``)
            for key in LEDGER_FIELDS:
                self._advance[key] += delta[key]
            self._advance_cost += cost or 0.0

    def _label_row(self, record: Mapping[str, Any], session_id: str | None) -> None:
        """A Claude call's row as the recorder gave it holds its message whole when the CLI had written the message to its session file by
        the reply, else the stream's figure of the message as it began (too low: 0 output tokens on every message seen so). The row stays
        as it is (rule 3.13); a row whose figure is not the session file's for that call's message is named in ``stream_rows``
        (result.json ``usage_rows_stream_start``), and the ledger and the totals are made right (``_catch_up``, ``_true_up``)."""
        if self._trip.seat.name != CLAUDE_SEAT:
            return
        whole = self._session.message(session_id, record["call_index"])
        if whole is None or (whole["input_tokens"], whole["output_tokens"]) != (record["input_tokens"], record["output_tokens"]):
            self.stream_rows.append(record["call_index"])

    def _catch_up(self, session_id: str | None) -> None:
        """At each reply, the ledger takes what the CLI's session file now holds of this session beyond what the ledger holds, priced by
        the framework's table (``mapnav_agent.seats.prices``), so the cost threshold trails the truth by at most what the CLI has not yet
        written. Since 0.9.3 the recorder prices each row by the same table (``mip.tools.map2world.prices``, named by
        ``trip.price_environment``) and the table holds the rates the CLI bills (cache
        read 0.20, write 8.00 per million; before, the framework's said cache read 0.40 and litellm's write 5.00 for 5 minutes); what
        is taken ahead is netted out of the row that later reports it, and the settle trues the ledger up to result.json, so the ledger
        ends at result.json's tokens and cost, never below (a catch-up usually takes output tokens only, since the stream's start figure
        holds the prompt's; every trip measured so far ended equal). The other seats: nothing."""
        if self._trip.seat.name != CLAUDE_SEAT or self._trip.ledger is None:
            return
        totals = self._session.totals(session_id)
        if totals is None:
            return
        delta = {key: max(totals[key] - self._ledger_has[key], 0) for key in LEDGER_FIELDS}
        self._charge_rest(delta, priced(self._trip.seat.model, delta), ahead=True)

    def _true_up(self) -> None:
        """At the session's settle: the ledger holds exactly what the result reports (every row and the session's rest), tokens and cost,
        whatever it was charged on the way: a call over a cap that the ledger did not charge, a row the settle closed, a figure that came
        late. What it holds beyond that (a catch-up priced by another table) stays: never low."""
        rest = (self.unsettled or {}).get("tokens") or {}
        target = {key: sum(row.get(key) or 0 for row in self.rows) + (rest.get(key) or 0) for key in LEDGER_FIELDS}
        cost = sum(row.get("cost_usd") or 0.0 for row in self.rows) + ((self.unsettled or {}).get("cost_usd") or 0.0)
        delta = {key: max(target[key] - self._ledger_has[key], 0) for key in LEDGER_FIELDS}
        self._charge_rest(delta, max(cost - self._ledger_cost, 0.0) or None)

    def _reply(self, tokens: Mapping[str, int] | None, cost_usd: float | None, session_id: str | None, reply: str, model: str | None) -> None:
        trip = self._trip
        if self.ended is not None and self._start is None:      # no call is left to take it: the session's totals will
            return
        self._look_for_session(session_id)
        record = self._close_call(_counts(tokens), cost_usd, session_id, reply, model=model)
        self._keep_up(self._label_row, record, session_id)
        if self.ended is not None:
            return
        self._keep_up(self._catch_up, session_id)
        if trip.ledger is not None:
            execute(trip.ledger.check, events=trip.events, ledger=trip.ledger, stop_id=trip.stop())
        limit = session_limit_tokens(trip.budgets.session_percent)      # the same number of tokens for every model
        if record["context_tokens"] is not None and record["context_tokens"] >= limit:      # O39: its limit row first
            raise ended_by_limit(trip.events, trip.stop(), name="session_context_tokens", value=record["context_tokens"], limit=limit,
                                 termination=SESSION_FULL, reason="context_tokens")

    def _settle(self, tokens: Mapping[str, int] | None, cost_usd: float | None, session_id: str | None, reply: str | None,
                failure: Mapping[str, Any] | None, stopped: bool, model: str | None, cost_source: str = "price_table") -> None:
        trip = self._trip
        self._look_for_session(session_id)
        counts = _counts(tokens)
        rest = {key: None if value is None else max(value - sum(row[key] or 0 for row in self.rows), 0) for key, value in counts.items()}
        cost = None if cost_usd is None else max(cost_usd - sum(row["cost_usd"] or 0.0 for row in self.rows), 0.0)
        used = any(rest.values())
        if self._start is None:         # nothing is open to take it up: tokens spent all the same are the session's rest, charged on the
            if used:                    # ledger counting no call, beside the calls, whose rows stay as they ended (rules 3.13, 7.16); a cost
                self.unsettled = {"tokens": rest, "cost_usd": cost, "cost_source": cost_source}     # with no tokens is a price's rounding
                if trip.ledger is not None:
                    charged = self._net_of_advance({**rest, "cost_usd": cost})
                    trip.ledger.record_session_rest(STAGE, charged)
                    self._took(charged, charged["cost_usd"])
        elif used or not stopped:       # a stopped session's open call holds nothing yet: closing says its reply was never seen
            self._close_call(rest, cost, session_id, reply, error=None if failure is None else str(failure["message"]), model=model,
                             cost_source=cost_source)
        self._true_up()
        if failure is not None:
            raise self._failed(failure)
        if self.ended is None and trip.ledger is not None:
            execute(trip.ledger.check, events=trip.events, ledger=trip.ledger, stop_id=trip.stop())

    def _failed(self, failure: Mapping[str, Any]) -> TripEnd:
        """A session its seat reports failed, as the framework's gateways record one: the runner reads a provider's own failure (class D: counted for
        no method) from this error and the call record beside it, and any other is the method's."""
        message, provider = str(failure["message"]), provider_error(failure.get("status"))
        kind = REFUSAL_KIND if failure.get("refusal") else provider_failure_kind(provider) or "failed"
        folder = self._trip.dir / ROLE / "calls" / f"{max(len(self.rows), 1):04d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "invocation.json").write_text(json.dumps({"error": message, "error_kind": kind, "provider": provider}, sort_keys=True))
        return TripEnd(GATEWAY_ERROR, error={"type": "SessionError", "message": message, "kind": kind, "record_path": str(folder),
                                             **({"provider": provider} if provider else {})})

    def _write_call(self, index: int, text: str, sent: Sequence[str], used: Sequence[dict]) -> None:
        folder = self._trip.dir / ROLE / "calls" / f"{index:04d}"
        folder.mkdir(parents=True, exist_ok=True)
        (folder / "prompt.txt").write_text(text, encoding="utf-8")
        (folder / "request.json").write_text(json.dumps({"model": self._trip.seat.model, "sent_image_paths": list(sent)}, sort_keys=True))
        tools = {"tools_used": list(used), **({"tools_offered": self._offered} if self._offered is not None else {})}
        (folder / TOOLS_FILE).write_text(json.dumps(tools, sort_keys=True))

    def closing(self) -> None:
        """What is still open when the trip ends: a tool call cut short gets its result row, and a model call's reply was never seen, so
        what it used is not known."""
        if self._open is not None:
            seq, tool = self._open
            self._row(seq, ToolResult(tool, FAILED, TRIP_ENDED, "", problems=("the session ended during the call",)))
        if self._start is not None:
            self._close_call(_counts(None), None, None, None, error="the trip ended before its reply")


def priced(model: str, counts: Mapping[str, int]) -> float | None:
    """The cost of ``counts`` (``LEDGER_FIELDS``: input the whole prompt, its cached parts inside it) at the framework's price of ``model``
    on the Claude seat (``mapnav_agent.seats.prices``), which is not MIP's for cache tokens (``Map2WorldEnv._catch_up`` says why the ledger
    still ends at result.json's cost); None when unpriced there."""
    from mapnav_agent.seats.prices import prices_for
    prices = prices_for(model, "mip:" + CLAUDE_SEAT)
    if not prices:
        return None
    read, write = counts.get("cache_read_tokens") or 0, counts.get("cache_write_tokens") or 0
    plain = max((counts.get("input_tokens") or 0) - read - write, 0)
    rate = {"input": prices["input"], "cache_read": prices.get("cache_read", prices["input"]),
            "cache_write": prices.get("cache_write", prices["input"]), "output": prices["output"]}
    return (plain * rate["input"] + read * rate["cache_read"] + write * rate["cache_write"]
            + (counts.get("output_tokens") or 0) * rate["output"]) / 1e6


class SessionUsage:
    """What the Claude CLI's session file holds of each message's usage, read on from where the last read stopped, whole lines only, as MIP's
    recorder reads it (``mip/tools/map2world/recorder.py``: each assistant row of a message names its usage, the last the whole): the
    session's main messages in order, each its last usage as a usage row's counts. Never raises on the file's content; a file it read once that cannot be read any more raises (the reader has stopped)."""

    def __init__(self) -> None:
        self._path: Path | None = None
        self._seen = False                  # the file has been read once
        self._offset = 0
        self._messages: dict[str, dict] = {}

    def _read(self, session_id: str | None) -> bool:
        self._path = self._path or client_text.session_file(session_id)
        if self._path is None:
            return False
        try:
            with self._path.open("rb") as file:
                file.seek(self._offset)
                data = file.read()
        except OSError:
            if self._seen:          # it was read, and cannot be now: the reader has stopped (``Map2WorldEnv._keep_up`` takes it as failed)
                raise
            return False
        self._seen = True
        whole = data[: data.rfind(b"\n") + 1]
        self._offset += len(whole)
        for line in jsonl_lines(whole):
            try:
                row = json.loads(line.decode("utf-8", errors="replace"))
            except ValueError:
                continue
            if not isinstance(row, dict):        # a line that is JSON but no object: no row of the CLI's
                continue
            message = row.get("message")
            usage = message.get("usage") if isinstance(message, dict) else None
            if row.get("type") != "assistant" or row.get("isSidechain") or not isinstance(usage, dict):
                continue
            counts = _session_counts(usage)
            if counts is not None:
                self._messages[str(message.get("id"))] = counts
        return True

    def totals(self, session_id: str | None) -> dict | None:
        """The session's usage so far, summed over its messages; None when its file is not there."""
        if not self._read(session_id):
            return None
        return {key: sum(counts[key] for counts in self._messages.values()) for key in LEDGER_FIELDS}

    def message(self, session_id: str | None, index: int) -> dict | None:
        """The ``index``-th message's usage (1 the first), None when the file does not hold it yet."""
        self._read(session_id)
        found = list(self._messages.values())
        return found[index - 1] if 0 < index <= len(found) else None


def _session_counts(usage: Mapping[str, Any]) -> dict | None:
    """A session row's usage as a usage row's counts (``_counts``'s shape: input the whole prompt); None when it is not numbers."""
    def number(value: Any) -> int:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(value)
        return int(value)
    try:
        read = number(usage.get("cache_read_input_tokens") or 0)
        creation = usage.get("cache_creation")
        write = (sum(number(v or 0) for v in creation.values()) if isinstance(creation, dict) and creation
                 else number(usage.get("cache_creation_input_tokens") or 0))
        return {"input_tokens": number(usage.get("input_tokens") or 0) + read + write, "cache_read_tokens": read,
                "cache_write_tokens": write, "output_tokens": number(usage.get("output_tokens") or 0)}
    except (ValueError, AttributeError, OverflowError, TypeError):
        return None
