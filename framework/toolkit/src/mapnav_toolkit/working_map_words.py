"""Every word of the working map (``working_map``, ``working_map_text``) in one place: the refusals' reasons and the
views' wording. **All of it is a draft for the owner:** the compact base's words (``LIST_WORDS``) are offered by
mip_nav's ``map_text`` values ``list`` and ``list_xy``, approved for test rows (docs/DECISIONS.md fw-35) and refused
while the agent core's switch ``WORKING_MAP_WORDS_APPROVED`` is off (MAINTAINING.md rules 4.18 and 9.3); the snapshot
"Your map now" and the place answer (``LOOP_WORDS``) are behind a switch of their own (the agent core's
``WORKING_MAP_LOOP_WORDS_APPROVED``, approved for the same test rows); nothing else here is sent to a model yet. The goldens of
``tests/test_working_map_text.py`` pin what these render, so a change here is a deliberate re-pin.

A refusal is a code (stable, for the evaluation's counts) and a reason (these words, filled in)."""
from __future__ import annotations

# ----- refusals of a base (``working_map.make_base``) -------------------------------------------------------------
BASE_TYPE = "a working map's base is built from a reading's topology.json bytes, not from {kind}"
BASE_NOT_UTF8 = "a reading's topology.json is UTF-8 text: {why}"
BASE_IDENTITY = "the reading's topology_sha256 is 64 lowercase hexadecimal digits, not {value!r}"
BASE_CLAIM = "the claimed topology_sha256 {claimed} is not the sha256 of the reading's bytes, {computed}"
BASE_PICTURE = "the picture size is (width, height), two whole numbers of pixels above 0, not {value!r}"
BASE_FLOOR = "node {node!r} has floor {floor!r}: a reading with floors (several levels) is not built"
BASE_DIRECTED = "edge {edge!r} is one-way: a reading with one-way edges is not built"
BASE_ID = "{kind} id {value!r} holds a character other than A-Z, a-z, 0-9, '_', '.', '-': the views print ids bare"

# ----- refusals of an operation (``working_map.WorkingMap.apply``), each with its code ----------------------------
REFUSALS = {
    "UNKNOWN_OP": "{op!r} is not an operation of the working map (at, way, place_seen, remark, tried, moved)",
    "WRITER": "{op} is written by the {owner} only, not by the {writer}",
    "ARGS": "{op} takes {shape}, not {given}",
    "BAD_VALUE": "{what}",
    "STOP": "the stop index is a whole number of at least {least}, not {value!r}",
    "REF": ("every entry names the tool call or the event of the run it follows from, as call:<n> or event:<n> "
            "(n a whole number from 0), not {value!r}"),
    "PICTURE": "the point is given on a {given} picture; this working map's picture is {picture}",
    "OUTSIDE": "the point [{x}, {y}] is outside the {picture} picture",
    "UNKNOWN_NODE": "the reading has no node {node!r}",
    "UNKNOWN_EDGE": "the reading has no edge {edge!r}",
    "NO_POSITION": "{op} needs a stated position first (an at)",
    "NOT_AT_NODE": "place_seen on {node} needs the stated position to be {node}; it is {position}",
    "NOT_AT_EDGE": "way on {edge} needs the stated position on {edge} or at one of its ends, {u} or {v}; it is {position}",
    "REMARK_LENGTH": "a remark is 1 to {most} characters, not {count}",
}

# ----- refusals of a log read back (``working_map.read_log``, ``replay``) -----------------------------------------
LOG_HEADER = "line 1 is the log's header {{schema, topology_sha256, picture, rules}} of {schema}, not {given}"
LOG_PICTURE = "the header's picture is [width, height] in whole pixels, not {given}"
LOG_OTHER_RULES = "the log was written under other rules: {differ}"
LOG_OTHER_BASE = "the log is of the base {given}, not of this one, {base}"
LOG_NOT_CANONICAL = "line {line} is not the canonical JSON of its value (sorted keys, no spaces, UTF-8, one \\n)"
LOG_ENTRY = "entry {index} (line {line}) is invalid: {reason}"
LOG_SEQUENCE = "its sequence number is {given}; the entry at this place is number {index}"
LOG_SHAPE = "an entry is {{seq, stop, ref, writer, op, args}}, not {given}"
LOG_BYTES = "a log is UTF-8 text of whole lines, each ending in one \\n: {why}"

# ----- refusals of a route over the state (``working_map.state_routes``) ------------------------------------------
ROUTE_NO_POSITION = "a route starts at the stated position, and none is stated yet (an at)"
ROUTE_UNKNOWN_GOAL = "the reading has no node and no place named {goal!r}"

# ----- why a state has no candidates (``working_map.Candidates.reason``) ------------------------------------------
NO_CANDIDATES_NO_POSITION = "no position is stated yet"
NO_CANDIDATES_RELATIVE = "the reading's lengths are not all in metres ({count} of its edges are not)"
NO_CANDIDATES_DISTANCE = "no position lies within {share}% of the {walked} m walked"
NO_CANDIDATES_UNKNOWN_DISTANCE = "a walk since the stated position did not report its metres, so the distance is unknown"
TURN_RULE_NOT_APPLIED = "the turn rule was not applied: it would have left no candidate"

# ----- the views (``working_map_text``) ---------------------------------------------------------------------------
# The compact base, the map as a list (P30 section 1, the words drafted for the owner): its first line, a sentence for
# each switch that is on, the sentence on quoted names when the list holds one, one row per node, then the named
# places. {coords} is the coordinates switch's part of the first line.
LEGEND = ("Your map as a list, one line per node (a place, a junction, a bend or a way off the map): "
          "id | name | kind{coords} | ways: way id:node it leads to/kind of way. "
          "\"/uncertain\" after a way means the map may not really draw it.")
LEGEND_COORDS = " | x,y"
COORDS_SENTENCE = "x,y is where the node is on your map picture, in pixels from its left and top edges."
# The metres switch (offered to no model by any option yet): its own plain sentence, after the coordinates' one.
METRES_SENTENCE = "A way the map's scale bar measures ends in its length in metres (\"/<metres>m\")."
QUOTED_SENTENCE = "A name in quotes is written as a JSON string."
LINKS_HEAD = "ways: "
NO_LINKS = "none"
UNCERTAIN = "uncertain"                       # the reader's status "uncertain": how sure it was the map draws the link
PLACES_HEAD = "Named places: name | its nodes | what the map says about it"
# The words the compact base renders, by name: what ``working_map_text.list_words_sha256`` hashes.
LIST_WORDS = ("LEGEND", "LEGEND_COORDS", "COORDS_SENTENCE", "METRES_SENTENCE", "QUOTED_SENTENCE", "LINKS_HEAD",
              "NO_LINKS", "UNCERTAIN", "PLACES_HEAD")
PLACE_REPEAT = "{name} [{k} of {n}]"          # the place detail's mark of a repeated name (not the compact base's)

# "Your map now" (P30 section 2, the words drafted for the owner; ``working_map_text.map_now``): the snapshot sent with
# every step result that ran, each line only when it has something to say. Behind the agent core's
# ``WORKING_MAP_LOOP_WORDS_APPROVED`` (a gate of its own, not the list's). {name} is the node's name as its list row
# writes it; a bounded line ends in NOW_MORE.
NOW_HEAD = "Your map now"
NOW_AT = "You last said you are at: {node} ({name})."
NOW_ON_WAY = "You last said you are on way {edge}, between {u} and {v}."
NOW_NOWHERE = "You have not said where you are on your map yet (use localize)."
NOW_CANDIDATES = "Since you said that, you walked about {walked} m, so you could also be {items}."
NOW_NO_CANDIDATE = "Since you said that, you walked about {walked} m; your map shows nothing at that distance from there."
NOW_CANDIDATES_AT = "at: {items}"            # when a node is among them; the ways follow the nodes
NOW_CANDIDATE_WAY = "on way {edge}"
NOW_OR = " or "                              # before the last candidate
NOW_MARKS = "Your marks: {items}."
NOW_MARK_WAY = "way {edge} {state}"
NOW_MARK_NODE = "node {node} {seen}"
NOW_SEEN = "seen"                            # the core's place_seen "confirmed", as the model says it (mark_place)
NOW_NOTES = "Your notes: {items}."
NOW_NOTE = "{target}: {text}"
NOW_VISITED = "You said you were at, in order: {items}."
NOW_VISITED_LATEST = "You said you were at, in order (the latest {shown} of {count}): {items}."
NOW_NEXT = "Next to those, where you have not said you were: {items}."
NOW_MORE = " and {count} more"
# The observe target "place" (P30 section 3; ``working_map_text.place_answer``): what the map says about one node.
PLACE_ANSWER_HEAD = "{id} | {name} | {kind}"
PLACE_ANSWER_DESCRIPTION = "Description: {text}"
PLACE_ANSWER_LANDMARKS = "Landmarks: {items}"
PLACE_ANSWER_NAMED = "Named place {name}: {text}"
# The words the snapshot and the place answer render, by name: what ``working_map_text.loop_words_sha256`` hashes.
LOOP_WORDS = ("NOW_HEAD", "NOW_AT", "NOW_ON_WAY", "NOW_NOWHERE", "NOW_CANDIDATES", "NOW_NO_CANDIDATE",
              "NOW_CANDIDATES_AT", "NOW_CANDIDATE_WAY", "NOW_OR", "NOW_MARKS", "NOW_MARK_WAY", "NOW_MARK_NODE", "NOW_SEEN",
              "NOW_NOTES", "NOW_NOTE", "NOW_VISITED", "NOW_VISITED_LATEST", "NOW_NEXT", "NOW_MORE", "PLACE_ANSWER_HEAD", "PLACE_ANSWER_DESCRIPTION",
              "PLACE_ANSWER_LANDMARKS", "PLACE_ANSWER_NAMED")

# The state block.
POSITION_NODE = "Position: at {node} (stated in entry {seq}, stop {stop})"
POSITION_EDGE = "Position: on {edge} at {fraction} from {u} to {v} (stated in entry {seq}, stop {stop})"
POSITION_NONE = "Position: not stated yet"
CANDIDATES = "Candidates (from the position of entry {seq}, then {walked} m walked in moves: {moves}): {items}{more}"
CANDIDATES_NONE = "Candidates: none ({reason})"
CANDIDATES_NOTE = " ({reason})"
CANDIDATES_MORE = "; {count} more not shown"
CANDIDATE_NODE = "{node} ({distance} m)"
CANDIDATE_EDGE = "{edge} at {fraction} from {u} to {v} ({distance} m)"
CHANGES = "Changes since entry {since}:"
CHANGES_NONE = "Changes since entry {since}: none"
CHANGE = "  #{seq} stop {stop} {writer} {summary}"
FRONTIER = "Frontier (unvisited neighbours of visited nodes): {items}"
NONE = "none"

# One change, by operation.
CHANGE_AT_NODE = "at: {node}"
CHANGE_AT_EDGE = "at: {edge} at {fraction}"
CHANGE_WAY = "way {edge}: {state}"
CHANGE_PLACE = "place_seen {node}: {seen}"
CHANGE_REMARK = "remark on {target}: {text}"
CHANGE_TRIED_THROUGH = "tried {edge}: went through"
CHANGE_TRIED_STOPPED = "tried {edge}: stopped after {walked} m"
CHANGE_MOVED = "moved: turned {turn} deg, walked {walked} m"
NOT_REPORTED = "unknown"                      # a number of a moved entry the step did not report (rules version 2)

# Detail on demand.
DETAIL_NODE = "Node {id} | {name} | {kind}{coords}"
DETAIL_EDGE = "Edge {id}: {u} - {v} | {kind} | the reader: {status}{length}"
DETAIL_LENGTH = " | length {value} {unit} ({source})"
DETAIL_DESCRIPTION = "Description: {text}"
DETAIL_LANDMARKS = "Landmarks: {items}"
DETAIL_SIDES = "Landmarks beside it: {items}"
DETAIL_PLACE = "Place {name}: {nodes}"
DETAIL_NOTES_HEAD = "Map notes:"
DETAIL_NOTE = "{key}: {value}"
DETAIL_NOTE_LIST = "{key}:"
DETAIL_NOTE_ITEM = "  - {value}"

# A route over the state (``working_map_text.route_view``; the route itself is ``TopoTools.route_line``'s line).
ROUTE_NONE_BANNED = "No route from {start} to {goal}: the cheapest route on the map uses {edges}, marked blocked or impassable"
ROUTE_NONE_MAP = "No route from {start} to {goal}: the map holds none"
