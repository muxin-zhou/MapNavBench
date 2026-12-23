"""`python -m mip_nav navigate`: one mip_nav trip (setting U, K, oracle-pose, oracle-start-route or oracle-ask-where) on the harness adapter (the runner launches it);
`python -m mip_nav budgets`: the budget defaults as JSON (`--check JSON` resolves an override or refuses it);
`python -m mip_nav describe`: its command contract, CONTRACT, as JSON.

mip_nav (README.md) is MIP's own code (arXiv 2607.26148; mip_code/) on the map ladder: one frontier model, the navigator, drives the robot
through two functions, observe (the views now, or the map) and step (walk straight ahead, turn, declare arrival), over MIP's MCP bridge,
in MIP's one session. What else sits inside those functions, a perception tool or a navigation tool on an outside MCP server, is one
experiment file (`cell`). The point controller walks with its own bounds (`mapnav_toolkit.controller.WalkLimits`) and a blocked check
that calls no model (`mapnav_toolkit.blocked_check.RuleBlockedCheck`, its `go_around` rule). One cell asks a decision model, as a tool the
navigator calls: `map2world_jev`, Jev inside observe's parentheses (O85, `mapnav_agent.jev_tool`), served by the harness itself, so its
key is in the harness's process alone (the contract's `option_providers`: the runner reads it for a run of that cell, and MIP's
processes never get it, `trip.KEPT_OUT`) and each request is charged on the run ledger under the run's caps; no other run needs a key.
It connects without the two vision models (O67), so of the adapter configuration the runner gives every method it passes on all but
`semantics`.

Settings: U, the study's primary one (the start not given: the level's map as it is, no arrow, and the briefing says the map does not show
where the robot is); K (the start pose given: its arrow on the map and its words); and the labelled oracle level `oracle-pose` (U's map,
and the model told where it is on it each time it observes the map and after each step, read through the evaluation side's relay of the
`pose` channel, `--oracle-socket`, O75); and the labelled row `oracle-start-route` (K's map and words, its start read from the relay's
`start_pose` channel, setting K's pinned pose, and the briefing telling the route on the map from the start to the goal, read once from
its `route` channel: the map's own route, its points in the words of the topological map or as places on the map; O105); and the
labelled row `oracle-ask-where` (W6, the clean round: U's map and words, and the tool ask_where, by which the robot asks a person
nearby where it is, `--ask-where` times at most, each answer one read of the relay's `pose` channel told in the oracle level's words;
its words are the lead's decision, docs/DECISIONS.md fw-65), each named with `--oracle-row` beside the socket, as a harness of several rows needs. It names no place on the map (`localization_free`), so in setting U the runner records the start
check as not applicable and success is the declared arrival within the radius alone. Under the ``localize`` option (fw-19 in P24's point
form, on by default since 0.8.0, the owner's yes of 2026-11-08 to P24 part C; ``--option localize=no`` turns it off) step also offers
{"localize": [x, y]}, a point in pixels of the map picture as sent, whenever a picture is shown (map_condition shown or blank; a run that
withholds the map is offered none): each localize is a counted localization row whose map_point is [x / W, y / H] (events minor 1.3),
optional and recorded (the owner's choice, no gate; the contract's ``localizing``), judged on the evaluation side. Under ``declare_unreachable`` (fw-20, on by
default since 0.7.0, the owner's yes of 2026-11-08; ``--option declare_unreachable=no`` turns it off) step offers
{"declare_unreachable": "<why>"}, which ends the trip ``declared_unreachable``, scored on the evaluation side. The routes ablation cell
``map2world_routes`` (fw-22; its free twin ``map2world_free_routes``) needs localize and its parse: its routes start at the node of its
own parse nearest the point last localized (method side, map fractions, no truth). Its map reading (P24 B1): the parse is mip_nav's own
map-reading stage, ``mapnav_toolkit.map_parse.read_map`` inside its run (a cached parse, its reader in the row identity); ``map_text=none``
(the picture-only ablation, P24 B2) reads none and leaves the parse block out of the map turn, with no new words; ``map_text=list`` and
``list_xy`` (P30, ablations) read the same parse and send it as the working map's compact list (``list_xy`` with each node's position on
the map picture as sent), approved for test rows (docs/DECISIONS.md fw-35) and refused while their switch is off
(``mapnav_agent.tools.WORKING_MAP_WORDS_APPROVED``).
Under ``working_map=on`` (P30, W2b-2a; an ablation, off by default) the trip keeps the agent's working map on the base of that list
(``trip_map.TripMap``): each localize also states the agent's position on it, step offers mark_way, mark_place and remark, and after
each step that ran without an error its result ends with the map's lines ("Your map now"); the map's log is saved under
``working_map/``. It needs map_text list or list_xy, a shown map, localize and a cell with no tool of its own; approved for test rows
(fw-35), it is refused while either switch is off (the list's and the loop's, ``mapnav_agent.tools.WORKING_MAP_LOOP_WORDS_APPROVED``);
at the oracle level it is
refused by navigate and by the trip (the runner's plan does not see the setting).
Under ``working_map=graph`` (P31, G2; an ablation, off by default) the trip keeps the agent's owned map instead, a working graph
seeded with the base of the map's reading (``trip_graph.TripGraph``, ``mapnav_toolkit.working_graph``; G3: under ``map_text=parse``
the map turn is the main row's, byte for byte, and the graph is seeded from that same reading): the navigator is also offered the tool
``map`` (statements and one question a call, answered in the core's words; the contract's ``option_tools``), each localize and each
``at`` it accepts is a counted localization row, and after each step that ran without an error its result ends with one line, where
the agent last said it is and the metres walked since; the graph's log and every answer it gave are saved under ``working_graph/``.
Its needs: a map_text whose map turn reads the map's parse (parse, list or list_xy; not none), a shown map, localize, a cell with no
tool of its own, not the oracle level; approved for test rows (docs/DECISIONS.md fw-36), it is refused while the owned map's words
are switched off (``mapnav_agent.tools.WORKING_GRAPH_WORDS_APPROVED``), and with list or list_xy while the list's are too.
Under ``position=tracked`` (P35; an ablation, off by default) the first action of every step states where the agent is on its map
picture (``{"at": ...}``: a point and a facing, ``tracked`` or ``lost``; it takes localize's place), the trip carries the last
point and facing forward by the robot's own odometry (``trip_position.TripPosition``, ``mapnav_toolkit.tracked_position``), each
step that ran ends with the tracked point and facing, and observe("map") draws them on the map. Its words are approved for test
rows (docs/DECISIONS.md fw-38); it is refused while their switch is off (``mapnav_agent.tools.TRACKED_POSITION_WORDS_APPROVED``),
and its needs are a shown map, localize, working_map off, a cell with no tool of its own, setting U (not K, not the oracle level).
Under ``odometry=line`` (round 3 T3; an ablation, off by default) each step that ran ends with the robot's pose by its own odometry
measured from the trip's start (``trip_odometry.TripOdometry``, ``mapnav_toolkit.tracked_position.from_start``): metres ahead or
behind, metres right or left, the facing; with ``position=tracked`` too, a fix also says where the trip started by it. It needs no
map and no scale, so any map condition, map_text, working_map, position, cell and setting takes it. Its words are approved for test
rows (docs/DECISIONS.md fw-40); it is refused on every path while their switch is off (``mapnav_agent.tools.ODOMETRY_WORDS_APPROVED``).
Under ``go_to=point`` (round 3 T5, proposal P34; an ablation, off by default) step also offers {"go_to": {"view": "<view>", "point": [x,
y]}}: the robot walks to a point the agent marks in one picture of its last look, by the point controller's approach, and stops the
controller's stop distance short of it by the range its depth camera measured, which the step's result gives (``trip_go_to``). It
reads the rig's depth (the contract's ``option_reads``) and shows the navigator ``depth_point`` (``option_sees``); any map, setting,
map_text, working_map, position, odometry and cell takes it. Its words are approved for test rows (docs/DECISIONS.md fw-42); it is
refused on every path while their switch is off (``mapnav_agent.tools.GO_TO_WORDS_APPROVED``), and with an executor that keeps no depth.

Under ``arrival_mark=depth`` (round 3 T8; an ablation, off by default) step's declaration is {"declare_arrival": {"evidence": ...,
"view": "<view>", "point": [x, y]}}: the harness measures the marked point's distance from the robot by its depth camera, with no
motion, and the declaration stands only within the radius step's words state; farther, it is refused with the measured distance and
the trip goes on (``trip_arrival_mark``). It reads the rig's depth (``option_reads``) and shows the navigator ``depth_point``
(``option_sees``); any map, setting, map_text, working_map, position, odometry and go_to takes it, and any cell whose own script
does not declare in the plain form. Its words are approved for test rows (docs/DECISIONS.md fw-45); it is refused on every path while their switch is off
(``mapnav_agent.tools.ARRIVAL_MARK_WORDS_APPROVED``), and with an executor that keeps no depth.

Under ``map_gap=stated`` (round 3 T12; an ablation, off by default) the briefing's paragraph on the map and the robot's place starts
with one sentence more, a line of its own before the sentence on where the robot is on the map: the map may differ from the place
(``mapnav_agent.tools.MAP_GAP_SENTENCE``); under
``map_gap=stated_reading`` also the map turn names the map's reading as a reading (``MAP_GAP_READING``) in the place of the line
"this is the topological map of your map:", the reading after it unchanged. Its words are approved for test rows
(docs/DECISIONS.md fw-47); it is refused on every path while their switch is off (``mapnav_agent.tools.MAP_GAP_WORDS_APPROVED``),
and with a withheld map, and stated_reading where the map turn sends no reading (a blank map, map_text none;
``trip.map_gap_refusal``) or with a routes cell, whose own words call the reading "your topological map"; a blank map takes stated
(O40: its briefing is the shown run's), and so does any setting, cell and other option; stated_reading takes any setting, any cell
but the two routes cells, and any other option.

Under ``trip_rules=told`` (round 3 T22; an ablation, untold by default) the briefing's rules gain one line after the arrival rule's:
there is a limit on how far the robot may walk in total, which grows with the true length of the shortest route from the start, and
the episode ends too when the robot goes too far outside the task's area (``mapnav_agent.tools.TRIP_RULES_LINE``; no number of either
is told); and a step the step's check refuses whole, before any of its actions runs, ends with the sentence that nothing in it was
done (``TRIP_RULES_NOTHING_DONE``). Its words are not approved: it is refused on every path while their switch is off
(``mapnav_agent.tools.TRIP_RULES_WORDS_APPROVED``, closed), and by navigate and the trip when the harness's own ledger bounds the walk
(a hand run without --caps, or a walk cap given as a number: ``trip.trip_rules_refusal``); any map, setting, cell and other option
takes it.

Its options: `map_condition` (`shown`: the level's map through observe, then its topological map, O70; `blank`: an all-white picture of its
size and no parse, O40; `withheld`: no map at all), `view_size` (`640x360`, or `full`), the navigator's cameras, and `cell`, the experiment
of MIP's it runs (mip_code/mip/configs/experiments/map2world*.yaml, default `map2world_minimal`; the `map2world_free_*` cells run MIP's
scripted endpoint: the real CLI and bridge, no model, no tokens), and `tool_input`, the run's type of input: what the cell's outside tools
may read, the spelling of the rig's data types its tokens read (`env.TOKENS`, `mapnav_agent.config.tool_input_option`: `rgb`, the default,
and `rgbd`, O83, fw-16). The run's value is the spelling of what the cell's tools read, the kinds of the tokens their rows pass as MIP
composes the cell, and any other is refused before the trip (`check_options`, which the runner's plan runs too); the plan checks those data
types against the rig's method channels (the contract's `reads` and `reads_option`). The model's own pictures are the RGB views in every type (rule 5.16).
The arrival radius its words state is the run's success radius
(`--success-radius-m`: the runner gives the episode's headline zone, O33); a run without one is refused. The trip runs under the run's
benchmark caps (--caps).

The flags, refusals, messages and exit status are every harness's (mapnav_agent.command): 0 declared arrival, 1 the trip ended otherwise,
2 refused / setup error, 130 interrupted.
"""
from __future__ import annotations

from pathlib import Path

from mapnav_agent.command import closed_on_error, main as run_command, map_reading, navigate_setting, preflight
from mapnav_agent.config import (Contract, Option, Role, camera_option, camera_selection, ledger_limits as limits_of, tool_input_option,
                                 tool_input_problem)
from mapnav_toolkit.refusal import Refused

from mapnav_agent.pictures import VIEW_SIZES
from .client_text import CAPTURED_ON, MODEL_LINES
from .env import TOKENS
from mapnav_agent.tools import ASK_WHERE as ASK_WHERE_TOOL, ODOMETRY as ODOMETRY_TOOL
from mapnav_agent.tools import (AT, DECLARE_UNREACHABLE, GO_TO, LOCALIZE, MAP as MAP_TOOL, OPEN_DOOR, WORKING_MAP_ACTIONS,
                                model_offer_problems)
from .trip_go_to import GO_TO_VALUES
from .trip_arrival_mark import ARRIVAL_MARK_VALUES
from .trip import ROUTES_CELLS     # the routes ablation (fw-22): its routes start at the last localize
from .trip import (ASK_WHERE_VALUES, ORACLE_ASK_WHERE, CARD_WORDS, CC_CLIENT_MINIMUMS, FREE_CELLS, MAP_GAP_VALUES, MAP_READERS, TRIP_RULES_VALUES, MAP_LIST_TEXTS, MAP_TEXTS, ODOMETRY_VALUES, ORACLE_POSE,
                   ORACLE_START_ROUTE, POSITION_VALUES, SEATS, SMALL_ROBOT_WORDS, WORKING_GRAPH_ORACLE, WORKING_MAP_ORACLE, WORKING_MAP_VALUES,
                   MipNavBudgets, cells, seat_clients)

SUMMARY_KEYS = ("termination", "declared_arrival", "calls", "tool_calls", "map", "walked_m", "wall_s")
# What the navigator is shown (mapnav_agent.channels): the request, setting K's start pose (in the briefing's words and as the arrow on the
# map), the oracle level's true pose, the map and its own parse of it, the told robot's card (robot_words card), the camera height, the
# views a look returns, and observe's and step's results with step's odometry (no budget is told: O36). A run that withholds the map is
# shown none of the map's.
NAVIGATOR = Role("navigator", "nav", "the one model: calls observe (the views now, or the map) and step (walk, turn, declare arrival) over "
                                     "MIP's bridge", effort="xhigh",
                 sees=("request", "start_pose", "true_pose", "told_route", "map_image", "map_text", "robot_card", "camera_note:*", "rgb:*", "tool_result:observe",
                       "tool_result:step", "odometry"))
MAP_CONDITION = Option("map_condition", "--map-condition",
                       "the map: shown (the level's map, setting K's start arrow on it, observed as a picture, then its topological map, "
                       "the map's own parse), blank (the same, the picture all white at the map's size and no parse: the ladder's no-map "
                       "rung) or withheld (no map: the no-map briefing; the run reads no map)",
                       values=("shown", "blank", "withheld"))
VIEW_SIZE = Option("view_size", "--view-size", "the views observe sends: 640x360 (each view fitted within 640 x 360) or full (the rig's "
                                               "frames)", values=tuple(VIEW_SIZES))
CELL = Option("cell", "--cell", "the experiment MIP runs, one file of mip_code/mip/configs/experiments: map2world_minimal, or one that "
                                "attaches an outside tool or runs the scripted endpoint (no model, no tokens)", values=cells())
TOOL_INPUT = tool_input_option(tuple(TOKENS.values()))
ROBOT_WORDS = Option("robot_words", "--robot-words",
                     "what the briefing tells of the robot: card (the told robot's card, --robot-card: its kind instead of \"a small robot\", "
                     "then its body and walking policy; a run given no card, a body that has none yet, keeps the first version's words) or "
                     "small_robot (the first version's \"a small robot\", whatever body runs; the runner gives it no card)",
                     values=(CARD_WORDS, SMALL_ROBOT_WORDS))
# On by default (P19 in P24's point form, the owner's yes of 2026-11-08, fw-19): a value option, its default first, as declare_unreachable's;
# a record made before 0.8.0 was made with it off or in the node form.
LOCALIZE_OPTION = Option(LOCALIZE, "--localize",
                         "yes (the default, P24 part C approved 2026-11-08): step also offers {\"localize\": [x, y]}, a point in pixels of the map "
                         "picture as sent, whenever a picture is shown (map_condition shown or blank); recorded as localization rows with their "
                         "map point, each judged at its own time; no: step offers it not", values=("yes", "no"))
# The parse block of the map turn (P24 B2): parse (the default: mip_nav's own parse after the picture, O70), none (the picture-only
# ablation: the parse block left out, no new words, and the run reads no parse; the contract's parse_free), or list and list_xy (P30:
# the same parse read, sent as the working map's compact list, list_xy with each node's position on the picture; ablations, approved
# for test rows (fw-35), refused while the working map's switch is off, trip.working_map_gate).
MAP_TEXT = Option("map_text", "--map-text", "parse (the default: after the map's picture, its topological map, mip_nav's own parse of it), "
                                            "none (the picture-only ablation: no parse is read or shown), list (the same parse sent as the "
                                            "working map's compact list in place of its JSON) or list_xy (that list with each node's "
                                            "position on the map picture as sent); list and list_xy are ablations for test rows (P30's words, "
                                            "approved for them: fw-35), not the main row", values=MAP_TEXTS)
# The map reader (W7): model (the default: the map's reading by a model from its picture, the parse cache's model entry, O70) or drawn
# (the map's exact text, written by the evaluation side's program from the map maker's record of the drawing: map_parse.DRAWN_STEP).
# The map turn's words are the same for both; the row identity names the reader (map_reader, planned_parse), so the two never pool.
MAP_READER = Option("map_reader", "--map-reader",
                    "model (the default: the map's reading made by a model from its picture) or drawn (the map's exact text, written "
                    "from the record of its drawing); the map turn's words are the same; drawn needs a map turn that sends a reading, "
                    "and neither map_gap stated_reading nor working_map graph (their words call it a reading)", values=MAP_READERS)
# On by default (P20, approved 2026-11-08, fw-20): a value option, its default first, so a run may still turn it off (an ablation, or a
# comparison with the rows made before it); a record made before 0.7.0 was made with it off (its trip_start names no step_actions).
UNREACHABLE_OPTION = Option(DECLARE_UNREACHABLE, "--declare-unreachable",
                            "yes (the default, P20 approved 2026-11-08): step also offers {\"declare_unreachable\": \"<why>\"}, which ends "
                            "the trip declared_unreachable, scored right or wrong against the episode's truth; no: step offers it not (the "
                            "words before 0.7.0, approved 2 Nov)", values=("yes", "no"))
# Off by default (fw-27 (1)): step also offers {"open_door": true}, the door action (the body's door policy). Its words are approved
# (fw-32, the owner's yes of 2026-11-10; MAINTAINING 9.3), and so is the card's door line a run choosing yes is told with show_limits.
DOOR_OPTION = Option(OPEN_DOOR, "--open-door",
                     "no (the default): step offers no door action; yes: step also offers {\"open_door\": true}, which opens the closed door "
                     "close in front of the robot (fw-27 (1))",
                     values=("no", "yes"))
# Off by default (P30, W2b-2a): on, the trip keeps the agent's working map (trip_map.TripMap) and step offers its three actions. Its
# words, P30's, are approved for test rows (fw-35) behind two switches (the list's and the loop's): refused while either is off.
# graph (P31, G2): the trip keeps the agent's owned map (trip_graph.TripGraph) and offers it as the tool map; its words approved for
# test rows (fw-36) behind their own switch (WORKING_GRAPH_WORDS_APPROVED), and with a list behind the list's too: refused while one
# it needs is off.
WORKING_MAP_OPTION = Option("working_map", "--working-map",
                            "off (the default) or on: the trip keeps the agent's working map of the map's list; each localize also states "
                            "the agent's position on it, step also offers mark_way, mark_place and remark, and each step that ran ends with "
                            "the map's lines; needs map_text list or list_xy, a shown map, localize and a cell with no tool of its own; an "
                            "ablation for test rows (P30's words, approved for them: fw-35), not the main row; or graph: the trip keeps "
                            "the agent's own map, seeded with the map's reading, offered as one more tool, map (statements and a question "
                            "a call), and each step that ran ends with where the agent last said it is; the same needs but map_text "
                            "parse, list or list_xy; an ablation for test rows (P31's words, approved for them: fw-36), not the main row",
                            values=WORKING_MAP_VALUES)
# Off by default (P35): tracked, the first action of every step states the agent's position on its map picture and the trip carries
# it by the robot's odometry (trip_position). Its words are approved for test rows (fw-38) behind their own switch
# (TRACKED_POSITION_WORDS_APPROVED): refused while it is off.
POSITION_OPTION = Option("position", "--position",
                         "off (the default) or tracked: the first action of every step says where the agent is on its map picture "
                         "(a point and a facing, tracked or lost; in place of localize), the trip carries the last one forward by the "
                         "robot's own odometry, each step that ran ends with the tracked point and facing, and observe(\"map\") draws "
                         "them on the map; needs a shown map, localize, working_map off, a cell with no tool of its own and setting U; "
                         "an ablation for test rows (P35's words, approved for them: fw-38), not the main row", values=POSITION_VALUES)
# Off by default (round 3 T3): line, each step that ran ends with the robot's pose by its own odometry from the trip's start
# (trip_odometry). Its words are approved for test rows (fw-40) behind their own switch (ODOMETRY_WORDS_APPROVED): refused while it is off.
ODOMETRY_OPTION = Option("odometry", "--odometry",
                         "off (the default) or line: each step that ran ends with the robot's pose by its own odometry measured from "
                         "where the trip started (metres ahead or behind, metres right or left, the facing), and with position "
                         "tracked a fix also says where the trip started by it; any map, setting and cell; an ablation for test "
                         "rows (its words approved for them: fw-40), not the main row; or tool: the same pose as an MCP tool of its "
                         "own, odometry(), answered when the model calls it and after no step (W6's example of a skill as its own "
                         "tool; its words await the owner's yes)",
                         values=ODOMETRY_VALUES)
# 0 by default (W6, the clean round): 1 or more, the robot may ask a person nearby where it is, that many times, by a tool of its own
# (ask_where), in the labelled row oracle-ask-where alone. Its words are in use by the decision of the lead of the repair
# (docs/DECISIONS.md fw-65; ASK_WHERE_WORDS_APPROVED): refused while they are switched off.
ASK_WHERE_OPTION = Option("ask_where", "--ask-where",
                          "0 (the default: not offered) or the count of questions, 1 to 3: the tool ask_where, by which the robot "
                          "asks a person nearby where it is on the map and which way it faces, each answer the oracle level's told "
                          "position (one read of the relay's pose) and the questions left; in the labelled oracle row "
                          "oracle-ask-where alone, which needs 1 or more; an ablation (W6; its words: docs/DECISIONS.md fw-65)",
                          values=ASK_WHERE_VALUES)
# Off by default (round 3 T5, proposal P34): point, step also offers go_to, the controller's approach of a point the agent marks in a
# picture of its last look, and says the distance the depth camera measured (trip_go_to). Its words are approved for test rows (fw-42)
# behind their own switch (GO_TO_WORDS_APPROVED): refused while it is off.
GO_TO_OPTION = Option("go_to", "--go-to",
                      "off (the default) or point: step also offers {\"go_to\": {\"view\": ..., \"point\": [x, y]}}: the robot "
                      "turns to a point the agent marks in one picture of its last look and walks toward it, stopping the point "
                      "controller's stop distance short of it by the range its depth camera measured, which the step's result "
                      "gives; it needs a rig with depth; any map, setting and cell; an ablation for test rows (its words approved "
                      "for them: fw-42), not the main row", values=GO_TO_VALUES)
# Off by default (round 3 T8): depth, step's declaration carries a mark the harness measures by the depth camera, and stands only within
# the radius (trip_arrival_mark). Its words are approved for test rows (fw-45) behind their own switch (ARRIVAL_MARK_WORDS_APPROVED):
# refused while it is off.
ARRIVAL_MARK_OPTION = Option("arrival_mark", "--arrival-mark",
                             "off (the default) or depth: step's declaration of arrival also marks a point in one picture of the "
                             "last look ({\"declare_arrival\": {\"evidence\": ..., \"view\": ..., \"point\": [x, y]}}), and stands "
                             "only when the robot's depth camera measures that point within the arrival radius; farther, it is "
                             "refused with the measured distance and the trip goes on; it needs a rig with depth and a radius of "
                             "at most one decimal; any map and setting, and any cell whose own script does not declare in the "
                             "plain form; an ablation for test rows (its words approved for them: fw-45), not the main row",
                             values=ARRIVAL_MARK_VALUES)
# Off by default (round 3 T12): stated, the briefing tells the agent its map may differ from the place; stated_reading, that, and the
# map turn names the map's reading as a reading. Its words are approved for test rows (fw-47) behind their own switch
# (MAP_GAP_WORDS_APPROVED): refused while it is off.
MAP_GAP_OPTION = Option("map_gap", "--map-gap",
                        "off (the default) or stated: the briefing's paragraph on the map and the robot's place starts with "
                        "one sentence more, before the one on where the robot is, that the map may differ from the place (not to scale; things on it missing, misplaced or "
                        "changed); or stated_reading: that, and the map turn names the map's reading as a reading made from the "
                        "picture alone in the place of its line \"this is the topological map of your map:\"; it needs a map "
                        "(shown or blank), and stated_reading a map turn that sends a reading (a shown map, map_text parse, list or "
                        "list_xy) and a cell other than the two routes cells; any setting; "
                        "an ablation for test rows (its words approved for them: fw-47), not the main row",
                        values=MAP_GAP_VALUES)
# Untold by default (round 3 T22): told, the briefing tells the agent the rules that end a trip (a walk limit that grows with the true
# shortest route, and leaving the area), with no number, and a step refused whole says nothing in it was done. Its words are not
# approved: refused while their switch (TRIP_RULES_WORDS_APPROVED) is off.
TRIP_RULES_OPTION = Option("trip_rules", "--trip-rules",
                           "untold (the default) or told: the briefing's rules also say that there is a limit on how far the robot "
                           "may walk in total, which grows with the true length of the shortest route from the start, and that the "
                           "episode ends too when the robot goes too far outside the task's area (no number of either is told), and "
                           "a step refused whole, before any of its actions ran, ends with the sentence that nothing in it was done; "
                           "it needs the walk cap null in --caps (as the runner gives it); any map, setting and cell; an ablation "
                           "whose words are not approved (refused while their switch is off)",
                           values=TRIP_RULES_VALUES)
# Stage 2 Phase 0.5's arms (experiments/stage2_phase05_diag_spec.md): how the start and its route row tells its route. list (the
# default) is R1, every byte as before; drawn (arm A), suggested (B) and checkpoints (C) are words behind their switch
# (mapnav_agent.tools.ROUTE_FORM_WORDS_APPROVED), on since the owner's yes for diagnostic rows (O107): refused while it is off.
ROUTE_FORM_OPTION = Option("route_form", "--route-form",
                           "list (the default: the start and its route row's route as a list of points, R1) or one of Stage 2 Phase "
                           "0.5's arms: drawn (the route drawn on the map picture as a magenta line from the blue arrow, and one "
                           "sentence that says so in the place of the route's paragraph), suggested (the same list, told as a "
                           "suggestion to check against the camera views) or checkpoints (the same list, each point a checkpoint "
                           "to confirm by sight and name); it needs the setting oracle-start-route, a shown map, no map gap and the "
                           "trip rules untold, and drawn map_text parse; diagnostic arms whose words are not approved (refused "
                           "while their switch is off)",
                           values=("list", "drawn", "suggested", "checkpoints"))
SHOW_LIMITS = Option.switch("show_limits", "--show-limits", "ablation: the briefing also tells the card's declared limits (needs "
                                                            "robot_words card)")


def step_actions_in(options) -> tuple:
    """The optional step actions (``mapnav_agent.tools.OPTIONAL_STEP_ACTIONS``) a run with these options offers ({option: value}, as the
    runner names them; one left out: its default): localize under localize=yes (on by default since 0.8.0, fw-19 in P24's point form) when
    a picture is shown (map_condition shown or blank: a withheld map has no picture to point at), declare_unreachable under
    declare_unreachable=yes (on by default since 0.7.0, fw-20), and mark_way, mark_place and remark, all three, under working_map=on
    (P30, W2b-2a); under position=tracked (P35) the at in localize's place; go_to under go_to=point (round 3 T5)."""
    pictured = options.get(MAP_CONDITION.name, MAP_CONDITION.values[0]) != "withheld"
    working = options.get(WORKING_MAP_OPTION.name, WORKING_MAP_OPTION.values[0]) == "on"
    tracked = options.get(POSITION_OPTION.name, POSITION_OPTION.values[0]) == "tracked"
    pointing = options.get(GO_TO_OPTION.name, GO_TO_OPTION.values[0]) == "point"
    return (*((GO_TO,) if pointing else ()),
            *(AT if tracked and o is LOCALIZE_OPTION else o.name for o in (DOOR_OPTION, LOCALIZE_OPTION, UNREACHABLE_OPTION)
              if options.get(o.name, o.values[0]) == "yes" and (o is not LOCALIZE_OPTION or pictured)),
            *(WORKING_MAP_ACTIONS if working else ()))


DEFAULT_STEP_ACTIONS = step_actions_in({})       # what a run that names neither option offers: ("localize", "declare_unreachable")


def check_options(args) -> dict:
    """mip_nav's own refusal of its options: MIP's interpreter is there (``trip.mip_python``: every cell's trip runs in it, so the runner's
    plan refuses its absence for the default cell too), and the run's type of input (``tool_input``) is the first row of the framework's
    table that holds what its cell's outside tools read (``trip.cell_reads``: the kinds of the tokens their rows pass, the cell as MIP
    composes it), so a type that lacks a kind they read is refused, and so is one that holds more. Returns {"cell_reads": those kinds}."""
    from . import trip
    trip.localizer_refusal(args.cell)
    if args.show_limits and args.robot_words != CARD_WORDS:
        raise Refused("show_limits tells the card's limits: it needs robot_words card")
    if args.cell in ROUTES_CELLS and (getattr(args, LOCALIZE) != "yes" or args.map_condition != "shown" or args.map_text != "parse"):
        raise Refused(f"cell {args.cell}: its routes run on mip_nav's own parse from the node nearest the point the model last localized: "
                      "it needs localize=yes, map_condition shown and map_text parse")
    trip.working_map_gate(args.map_text)      # list and list_xy: refused while the working map's switch is off (P30, fw-35)
    if args.map_text in trip.MAP_LIST_TEXTS and args.map_condition != "shown":      # a list is of a shown map's reading
        raise Refused(trip.LIST_NEEDS_SHOWN.format(map_text=args.map_text))
    working = getattr(args, WORKING_MAP_OPTION.name, WORKING_MAP_OPTION.values[0])
    if working == "on":       # the oracle level is navigate's and the trip's to refuse: the plan's options do not name the setting
        trip.working_map_refusal(map_text=args.map_text, localize=getattr(args, LOCALIZE) == "yes", cell=args.cell)
    elif working == "graph":
        trip.working_graph_refusal(map_text=args.map_text, shown=args.map_condition == "shown", localize=getattr(args, LOCALIZE) == "yes",
                                   cell=args.cell)
    position = getattr(args, POSITION_OPTION.name, POSITION_OPTION.values[0])
    if position == "tracked":     # its gate first; setting K and the oracle level are navigate's and the trip's to refuse
        trip.tracked_position_refusal(shown=args.map_condition == "shown", localize=getattr(args, LOCALIZE) == "yes", working=working,
                                      cell=args.cell)
    if getattr(args, ODOMETRY_OPTION.name, ODOMETRY_OPTION.values[0]) == "line":     # its gate; nothing else refuses it
        trip.odometry_refusal()
    elif getattr(args, ODOMETRY_OPTION.name, ODOMETRY_OPTION.values[0]) == "tool":   # likewise the odometry tool's gate (W6)
        trip.odometry_tool_refusal()
    trip.ask_where_refusal(getattr(args, ASK_WHERE_OPTION.name, ASK_WHERE_OPTION.values[0]),    # its gate and its map (W6); its row
                           map_condition=args.map_condition)                                    # is navigate's
    go_to = getattr(args, GO_TO_OPTION.name, GO_TO_OPTION.values[0])
    if go_to == "point":      # its gate; the rig's depth is the runner's plan's (option_reads), the executor's navigate's and the trip's
        trip.go_to_refusal()
    if getattr(args, ARRIVAL_MARK_OPTION.name, ARRIVAL_MARK_OPTION.values[0]) == "depth":     # its gate, the radius (navigate's
        trip.arrival_mark_refusal(arrival_m=getattr(args, "success_radius_m", None), cell=args.cell)   # args have it), the cell
    trip.map_gap_refusal(getattr(args, MAP_GAP_OPTION.name, MAP_GAP_OPTION.values[0]), map_condition=args.map_condition,
                         map_text=args.map_text, cell=args.cell)      # its gate, the map, the reading, the cell (nothing for off)
    trip.map_reader_refusal(getattr(args, MAP_READER.name, MAP_READER.values[0]), map_condition=args.map_condition,
                            map_text=args.map_text, map_gap=getattr(args, MAP_GAP_OPTION.name, MAP_GAP_OPTION.values[0]),
                            working=working)
    trip.trip_rules_refusal(getattr(args, TRIP_RULES_OPTION.name, TRIP_RULES_OPTION.values[0]))     # its gate (nothing for untold);
    from .route_form import route_form_refusal     # its gate and its needs but the setting, navigate's and the trip's (nothing for list)
    route_form_refusal(getattr(args, ROUTE_FORM_OPTION.name, ROUTE_FORM_OPTION.values[0]), map_condition=args.map_condition,
                       map_text=args.map_text, map_gap=getattr(args, MAP_GAP_OPTION.name, MAP_GAP_OPTION.values[0]),
                       trip_rules=getattr(args, TRIP_RULES_OPTION.name, TRIP_RULES_OPTION.values[0]))
    # the ledger's own walk bound is navigate's and the trip's to refuse: the plan's options do not name the caps
    door = getattr(args, OPEN_DOOR, DOOR_OPTION.values[0])
    # the step actions' gate (the working map's three marks, the tracked position's at, go_to); the owned map's gate is
    # working_graph_refusal's, above
    gate = model_offer_problems(step_actions_in({OPEN_DOOR: door, WORKING_MAP_OPTION.name: working, POSITION_OPTION.name: position,
                                                 GO_TO_OPTION.name: go_to}))
    if gate:
        raise Refused("; ".join(gate))
    trip.mip_python()
    reads = trip.cell_reads(args.cell)
    problem = tool_input_problem(args.tool_input, reads)
    if problem:
        raise Refused(f"cell {args.cell}: {problem}")
    return {"cell_reads": reads}


CONTRACT = Contract(
    package="mip_nav",
    summary="ours: MIP's own code on the map ladder, one frontier model calling observe and step over MIP's MCP bridge; settings U and K, "
            "the labelled oracle level oracle-pose and the labelled rows oracle-start-route and oracle-ask-where "
            "(harnesses/ours/mip_nav/README.md)",
    settings=("U", "K", ORACLE_POSE, ORACLE_START_ROUTE, ORACLE_ASK_WHERE), inputs=("start_pose_map", "oracle", "robot_card", "episode"),
    oracle_channels={ORACLE_POSE: ("pose",), ORACLE_START_ROUTE: ("start_pose", "route"), ORACLE_ASK_WHERE: ("pose",)},
    roles=(NAVIGATOR,), budgets_class=MipNavBudgets,
    options=(MAP_CONDITION, VIEW_SIZE, camera_option(NAVIGATOR), CELL, TOOL_INPUT, ROBOT_WORDS, SHOW_LIMITS, LOCALIZE_OPTION,
             UNREACHABLE_OPTION, MAP_TEXT, DOOR_OPTION, WORKING_MAP_OPTION, POSITION_OPTION, ODOMETRY_OPTION, GO_TO_OPTION,
             ARRIVAL_MARK_OPTION, MAP_GAP_OPTION, TRIP_RULES_OPTION, ROUTE_FORM_OPTION, ASK_WHERE_OPTION,
             MAP_READER),
    reader_option=MAP_READER.name,      # whose reading the map turn sends (W7): the model's or the drawn reader's
    check_options=check_options,
    option_providers={"cell": {"map2world_jev": ("typesafe",)}},     # Jev as a tool (O85): the one cell that calls a provider
    outside_tools={"cell": ("map2world_free_depth", "map2world_free_tool", "map2world_loc_vo", "map2world_loc_vo_mvl")},   # the cells that attach an outside MCP server (fw-5)
    card_free={ROBOT_WORDS.name: (SMALL_ROBOT_WORDS,)},      # the first version's words: the runner gives and records no card (fw-1)
    door_options={OPEN_DOOR: ("yes",)},       # a run that offers the door action (fw-27 (1)), off by default
    walk_rule_options={TRIP_RULES_OPTION.name: ("told",)},   # its line says the walk limit grows with the route (round 3 T22)
    localizing={LOCALIZE: ("yes",),        # a run that may say where it is on the map: recorded, never gated (fw-19); the owned
                WORKING_MAP_OPTION.name: ("graph",),     # map's at names places on it too (P31), and its run needs localize=yes;
                POSITION_OPTION.name: ("tracked",)},     # so does the tracked position's at (P35), which takes localize's place
    parse_free={MAP_TEXT.name: ("none",)},     # the picture-only ablation reads no parse (P24 B2)
    free_options={"cell": tuple(cell for cell in cells() if cell.startswith(FREE_CELLS))},    # MIP's scripted endpoint, no model (fw-13)
    ablations={"cell": ROUTES_CELLS, MAP_TEXT.name: ("none", *MAP_LIST_TEXTS),   # the routes, picture-only, list and working-map
               WORKING_MAP_OPTION.name: ("on", "graph"),                          # ablations: rows of their own (fw-22, P24, P30, P31)
               POSITION_OPTION.name: ("tracked",),                                # and the tracked position (P35)
               ODOMETRY_OPTION.name: ("line", "tool"),                            # and the odometry line (round 3 T3) and tool (W6)
               ASK_WHERE_OPTION.name: ASK_WHERE_VALUES[1:],                        # and the ask_where tool (W6)
               GO_TO_OPTION.name: ("point",),                                     # and go_to (round 3 T5)
               ARRIVAL_MARK_OPTION.name: ("depth",),                              # and the measured arrival (round 3 T8)
               MAP_GAP_OPTION.name: ("stated", "stated_reading"),                 # and the map gap (round 3 T12)
               TRIP_RULES_OPTION.name: ("told",),                                 # and the trip rules (round 3 T22)
               ROUTE_FORM_OPTION.name: ("drawn", "suggested", "checkpoints")},    # and Stage 2 Phase 0.5's arms
    tools={"navigator": ("observe", "step")},
    option_tools={WORKING_MAP_OPTION.name: {"graph": {"navigator": (MAP_TOOL,)}},     # the owned map's tool (P31)
                  ODOMETRY_OPTION.name: {"tool": {"navigator": (ODOMETRY_TOOL,)}},       # the odometry tool (W6)
                  ASK_WHERE_OPTION.name: {n: {"navigator": (ASK_WHERE_TOOL,)} for n in ASK_WHERE_VALUES[1:]}},   # ask_where (W6)
    seats={**{backend: f"mip:{name}" for backend, name in SEATS.items()}, "*": "mip:mini"},    # MIP's seats, in the row identity (fw-4)
    seat_clients=seat_clients,       # the CLI bundled in MIP's Agent SDK, which its cc seat runs when handed none
    seat_client_minimums={f"mip:{SEATS['claude']}": CC_CLIENT_MINIMUMS},     # the least CLI the API serves each model on
    seat_client_wire={f"mip:{SEATS['claude']}": {"version": CAPTURED_ON, "models": tuple(MODEL_LINES)}},   # what the closed list pins
    prompts="mip_code",       # the folder that holds every word the model reads: MIP's tree, with our prompts group and tools inside it
    map_free_option=("map_condition", "withheld"),
    blank_map_option=("map_condition", "blank"),
    localization_free=True,
    reads=("rgb",), reads_option=TOOL_INPUT.name,      # its views; and what its cell's tools read (fw-16)
    option_reads={GO_TO_OPTION.name: {"point": ("depth",)},       # go_to tells the model a range read from depth (round 3 T5); the
                  ARRIVAL_MARK_OPTION.name: {"depth": ("depth",)}},   # measured arrival judges by one and tells it (round 3 T8)
    option_sees={GO_TO_OPTION.name: {"point": {"navigator": ("depth_point",)}},
                 ARRIVAL_MARK_OPTION.name: {"depth": {"navigator": ("depth_point",)}}})


def motions_per_action() -> int:
    """The most motions one step action can take (each followed by a capture): a walk's turn to its bearing, its steps (the controller's
    longest leg over its step length) and its go-arounds (three motions each); a turn is one."""
    import math
    from mapnav_toolkit.controller import WalkLimits
    walk = WalkLimits()
    return 1 + math.ceil(walk.max_leg_cap_m / walk.step_m) + 3 * walk.max_go_arounds_per_leg


def ledger_limits(budgets: MipNavBudgets, caps=None):
    """The run ledger's limits (the one place they are made): under the run's benchmark caps (``--caps``) the caps' wall time, distance,
    model calls and cost, without caps the ledger's defaults; its action and capture counts raised so that the caps, never the counts, end
    a trip: each model call runs at most ``max_step_actions`` actions, each at most ``motions_per_action`` motions and captures, and a look
    one capture."""
    from mapnav_toolkit.runtime import BudgetLimits
    most = limits_of(caps).max_model_calls * (budgets.max_step_actions * motions_per_action() + 1)
    return limits_of(caps, max_actions=max(BudgetLimits().max_actions, most), max_captures=max(BudgetLimits().max_captures, most))


def navigate(args) -> dict:
    checked = preflight(args, CONTRACT)
    working = getattr(args, WORKING_MAP_OPTION.name)
    if working != "off" and checked["oracle_socket"] is not None:      # the oracle level (its socket names it): before any record
        raise Refused(WORKING_MAP_ORACLE if working == "on" else WORKING_GRAPH_ORACLE)     # or connection
    position = getattr(args, POSITION_OPTION.name)
    if position == "tracked":           # the plan's refusals (check_options, in preflight) and the setting's, before any record
        from .trip import tracked_position_refusal
        tracked_position_refusal(shown=args.map_condition == "shown", localize=getattr(args, LOCALIZE) == "yes", working=working,
                                 cell=args.cell, oracle=checked["oracle_socket"] is not None,
                                 start_pose=checked["start_pose_map"] is not None)
    odometry = getattr(args, ODOMETRY_OPTION.name)
    if odometry == "line":              # the plan's refusal (check_options, in preflight), again before any record
        from .trip import odometry_refusal
        odometry_refusal()
    elif odometry == "tool":            # likewise the odometry tool's (W6)
        from .trip import odometry_tool_refusal
        odometry_tool_refusal()
    ask_where = getattr(args, ASK_WHERE_OPTION.name)
    from .trip import ask_where_refusal        # likewise (its gate), and now the setting: its row alone, and the row with a question
    ask_where_refusal(ask_where, navigate_setting(CONTRACT, args), map_condition=args.map_condition)
    go_to = getattr(args, GO_TO_OPTION.name)
    if go_to == "point":                # likewise (its gate); the executor, connected below with its depth kept, the trip checks
        from .trip import go_to_refusal
        go_to_refusal()
    arrival_mark = getattr(args, ARRIVAL_MARK_OPTION.name)
    if arrival_mark == "depth":         # likewise (its gate, the radius); the executor, connected below with its depth kept, the trip
        from .trip import arrival_mark_refusal           # checks
        arrival_mark_refusal(arrival_m=checked["success_radius_m"])
    map_gap = getattr(args, MAP_GAP_OPTION.name)
    from .trip import map_gap_refusal          # likewise (its gate, the map, the reading), in the plan's words; nothing for off
    map_gap_refusal(map_gap, map_condition=args.map_condition, map_text=args.map_text, cell=args.cell)
    trip_rules = getattr(args, TRIP_RULES_OPTION.name)
    from .trip import trip_rules_refusal       # likewise (its gate), and a walk the run ledger would bound: no caps, or a walk cap given
    trip_rules_refusal(trip_rules, own_walk_limit=checked["caps"] is None or checked["caps"].max_walk_m is not None)
    route_form = getattr(args, ROUTE_FORM_OPTION.name)
    from .route_form import route_form_refusal     # likewise (its gate, its needs), and now the setting: the route row alone
    route_form_refusal(route_form, setting=navigate_setting(CONTRACT, args), map_condition=args.map_condition, map_text=args.map_text,
                       map_gap=map_gap, trip_rules=trip_rules)
    reading = map_reading(args, CONTRACT)      # its own map-reading stage (P24): a cached parse, or none; refused on a miss
    from .trip import build_map_base, map_list_text, map_sent_picture
    listed = base = None      # map_text list or list_xy: the parse as the working map's base and its compact list, made before any record (P30);
    graph = working == "graph"    # working_map graph, of any reading text: the base seeds the owned map, its seed's rules held here (P31 G3)
    if (args.map_text in MAP_LIST_TEXTS or graph) and reading.parse is not None:
        base = build_map_base(args.map_text, reading.parse.topology_path.read_bytes(), reading.parse.topology_sha256,
                              map_sent_picture(args.map), graph=graph)
        if args.map_text in MAP_LIST_TEXTS:
            listed = map_list_text(args.map_text, base)
    records, budgets = checked["records"], checked["budgets"]
    nav = checked["models"]["navigator"]
    if checked["success_radius_m"] is None:      # its words state the radius it is scored at: never a guess (O33)
        raise Refused("mip_nav's words state the success radius: give it with --success-radius-m (the runner gives the episode's headline "
                      "zone, from the scorer config)")
    from .trip import MipNavTrip, Seat
    if nav["backend"] not in SEATS and not args.cell.startswith(FREE_CELLS):
        raise Refused(f"mip_nav runs a model on the Claude and Codex seats ({nav['backend']} would take MIP's mini seat, which only the scripted cells "
                      "run: a text-only reply's re-ask there is MIP's words for another task, unrecorded and unpriced)")
    if args.robot_words == SMALL_ROBOT_WORDS and checked["robot_card"] is not None:
        raise Refused("robot_words small_robot tells no card: drop --robot-card (the runner gives none to such a run), or choose robot_words card")
    card = checked["robot_card"]     # None: told none (a body without a card yet): the first version's words, recorded in trip_start
    told = checked["oracle_socket"] is not None         # a labelled oracle row (its socket, with --oracle-row, names it: navigate_setting)
    setting = navigate_setting(CONTRACT, args)
    records.mkdir(parents=True, exist_ok=True)
    if reading.parse is not None:
        reading.parse.write_record(records)     # which parse of the map its map turn sends
    from mapnav_toolkit.blocked_check import GO_AROUND, RuleBlockedCheck
    from mapnav_toolkit.controller import WalkLimits, connect
    from mapnav_toolkit.runtime import Ledger
    options = {"map_condition": args.map_condition, WORKING_MAP_OPTION.name: working, GO_TO_OPTION.name: go_to,
               ARRIVAL_MARK_OPTION.name: arrival_mark, ODOMETRY_OPTION.name: odometry, ASK_WHERE_OPTION.name: ask_where}
    actions = step_actions_in({"map_condition": args.map_condition, LOCALIZE: getattr(args, LOCALIZE),
                               DECLARE_UNREACHABLE: getattr(args, DECLARE_UNREACHABLE), OPEN_DOOR: getattr(args, OPEN_DOOR),
                               WORKING_MAP_OPTION.name: getattr(args, WORKING_MAP_OPTION.name), POSITION_OPTION.name: position,
                               GO_TO_OPTION.name: go_to})
    shown = not CONTRACT.map_free_in(options)
    ledger = Ledger(ledger_limits(budgets, checked["caps"]), records / "ledger")      # charges every model call and every motion
    with closed_on_error() as opened:
        seat = Seat(backend=nav["backend"], model=nav["model"], effort=nav["effort"],
                    executable=checked["role_options"]["navigator"].get("executable"))
        opened.append(seat)
        oracle = None
        if told:                                        # the oracle level alone reaches a channel
            from mapnav_eval.sim.client import OracleClient
            oracle = OracleClient(checked["oracle_socket"])
            opened.append(oracle)
        geometry_only = {name: value for name, value in checked["adapter_config"].items() if name != "semantics"}
        executor = connect(geometry_only, ledger=ledger, checker=RuleBlockedCheck(GO_AROUND), limits=WalkLimits(),
                           records_dir=str(records / "execution"))
    trip = MipNavTrip(request=checked["request"], seat=seat, cell=args.cell, executor=executor, trip_dir=records, budgets=budgets,
                       map_path=Path(args.map) if shown else None, map_blank=args.map_condition == "blank",
                      map_topology=None if reading.parse is None else reading.parse.topology_path, start_pose=checked["start_pose_map"], arrival_m=checked["success_radius_m"],
                      view_size=args.view_size, cameras=camera_selection(args.navigator_cameras), tool_input=args.tool_input,
                      sees=CONTRACT.sees_in("navigator", options, setting=setting), ledger=ledger, role_info=nav,
                      oracle=oracle, oracle_row=setting if told else None, card=card, show_limits=args.show_limits, map_reading=reading.record,
                      step_actions=actions, map_text=args.map_text, map_list=listed, map_base=base,
                      working_map=working == "on", working_graph=working == "graph", position=position, odometry=odometry, go_to=go_to,
                      arrival_mark=arrival_mark, map_gap=map_gap, trip_rules=trip_rules, route_form=route_form, ask_where=int(ask_where),
                      run_info={"blocked_check": f"rule:{GO_AROUND}", "map_condition": args.map_condition,
                                "navigator_cameras": args.navigator_cameras, "tool_input": args.tool_input,
                                "cell_reads": list(checked["cell_reads"]), "config_sha256": checked["config_sha256"],
                                **checked["episode"],      # the public episode id and repeat (O109): the localizers' drift seed
                                **({"oracle_channels": list(CONTRACT.oracle_channels_of(setting))} if told else {})})
    return trip.run()


def main(argv=None) -> int:
    return run_command(argv, CONTRACT, navigate=navigate, summary_keys=SUMMARY_KEYS, description=__doc__)
