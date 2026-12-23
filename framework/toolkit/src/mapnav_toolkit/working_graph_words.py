"""Every word of the working graph (``working_graph``, ``working_graph_text``) in one place: the refusals' reasons, the
answer to a call's statements and the answers of the two questions (``here``, ``way_to``), the joiners, brackets, shapes
and type words they are built with, and the operator's words of a log read back. **The owner approved these words
for test rows** (docs/DECISIONS.md fw-36, which names the sha256 of the whole list): a word changed here needs a new
row, and a test holds the list to that row. mip_nav's ``working_map=graph`` sends them behind its switch
(``mapnav_agent.tools.WORKING_GRAPH_WORDS_APPROVED``); the code of ``working_graph`` and ``working_graph_text`` holds no
word of its own (``tests/test_working_graph_words_hold.py``).

``WORDS`` names every constant below; ``working_graph_text.words_sha256`` hashes them, the log's header names that
hash, and a log written under other words is refused when it is read back (its questions' answers would differ). A
refusal is a code (stable, for the evaluation's counts) and a reason (these words, filled in)."""
from __future__ import annotations

# ----- refusals of a seed (``working_graph.WorkingGraph.start``) --------------------------------------------------
SEED_ID_TWICE = "the reading names a node and a way {id!r}: a statement could not tell which one it means"
SEED_ID_LONG = ("the reading's id {id} is {count} characters long: a seed's node and way ids are at most {most}, as every "
                "answer that names one says it whole")

# ----- refusals of a statement or a question, each with its code ---------------------------------------------------
REFUSALS = {
    "SHAPE": "a statement is one word and what it takes, as {{\"<word>\": {{...}}}}, not {given}",
    "UNKNOWN_OP": "{op} is not a word of your map (at, add, move, set, judge, retire, rule)",
    "WRITER": "{op} is written by the {owner} only, not by the {writer}",
    "ARGS": "{op} takes {shape}, not {given}",
    "BAD_VALUE": "{what}",
    "STOP": "the stop index is a whole number of at least {least}, not {value}",
    "REF": ("every entry names the tool call or the event of the run it follows from, as call:<n> or event:<n> "
            "(n a whole number from 0), not {value}"),
    "UNKNOWN_ID": "your map has no node, way or region {id}",
    "NOT_A": "{id} is a {kind}, not a {wanted}",
    "RETIRED": "{id} is retired (stop {stop}); bring it back first (retire with back)",
    "END_RETIRED": "way {id} has a retired end, {node}; bring {node} back first",
    "ALREADY_RETIRED": "{id} is already retired (stop {stop})",
    "NOT_RETIRED": "{id} is not retired",
    "OUTSIDE": "the point [{x}, {y}] is outside the {picture} picture",
    "POINT_FRACTIONS": ("the point [{x}, {y}] looks like fractions of your map picture; a point is in pixels of it, "
                        "which is {picture}"),
    "NO_POSITION": "{what} needs a stated position first (an at)",
    "NOT_BUILT": "{what} is not built",
    "TOO_MANY": "a trip adds at most {most} nodes, ways and regions, and this one has added {count}",
    "SAME_NODE": "a way joins two different nodes, not {node} to itself",
    "TOO_MANY_FACTS": "one element holds at most {most} facts; {id} would hold {count}",
    "RULE_EXISTS": "you already avoid {fact} (stop {stop})",
    "NO_SUCH_RULE": "you have no rule that avoids {fact}",
    "NOTHING_HERE": "your map has no node left to place the point on",
    "POSITION_RETIRED": "you last said you are {position}, which is retired now; say where you are (at)",
    "UNKNOWN_GOAL": "your map has no node and no place named {goal}",
    "GOAL_RETIRED": "{goal}: every node of it is retired",
}
# What NOT_BUILT names.
NOT_BUILT_NODE_ON_WAY = "a node on a way (splitting the way you are on)"
# What NO_POSITION names.
NO_POSITION_ADD_HERE = "adding a node where you are"
NO_POSITION_QUESTION = "this question"

# ----- refusals of a log read back (``working_graph.read_log``, ``replay``) --------------------------------------
LOG_HEADER = ("line 1 is the log's header {{schema, topology_sha256, picture, parameters, words_sha256}} of {schema}, "
              "not {given}")
LOG_OTHER_BASE = "the log is of the seed {given}, not of this one, {base}"
LOG_PARAMETERS = "the header's parameters are not a set this reader knows: {why}"
LOG_RECORD = "the log's {what} is {given}, and the run's record keeps {kept}"
LOG_NOT_CANONICAL = "line {line} is not the canonical JSON of its value (sorted keys, no spaces, UTF-8, one \\n)"
LOG_ENTRY = "entry {index} (line {line}) is invalid: {reason}"
LOG_SEQUENCE = "its sequence number is {given}; the entry at this place is number {index}"
LOG_SHAPE = ("an entry is {{seq, stop, ref, writer, op, args, prev_sha256}}, and a question's entry also {{answer}}, "
             "not {given}")
LOG_CHAIN = "its prev_sha256 is not the sha256 of the line before it"
LOG_ANSWER = "the answer it keeps is not the answer the graph gives at that entry"
LOG_BYTES = "a log is UTF-8 text of whole lines, each ending in one \\n: {why}"
LOG_EMPTY = "it is empty"

# ----- the answer to a call's statements (``working_graph_text.statements_text``) --------------------------------
AT_NODE = "You say you are at: {node}."
AT_WAY = "You say you are on way {way}, at {fraction} of the way from {u} to {v}."
AT_HALF = " (You gave no fraction: half way.)"
AT_POINT = " (The point [{x}, {y}] is there on your map.)"
# A position stated by a point more than node_radius_px from where the map put it (``State.point_away``): after the at's
# line (in place of AT_POINT), after LAST_AT, after here's first line and after WAY_SINCE. {px}: whole pixels.
POINT_AWAY_NODE = " The point [{x}, {y}] you gave is {px} pixels from {node} on your map."
POINT_AWAY_WAY = " The point [{x}, {y}] you gave is {px} pixels from way {way} on your map."
ADDED_NODE = "Added: node {id} (yours){name}, at [{x}, {y}]{facts}."
ADDED_WAY = "Added: way {id} (yours), {u} to {v}{facts}."
ADDED_REGION = "Added: region {id} (yours), {name}, with {members}: {items}.{facts}"
ADDED_FACTS = ", {items} ({known})"
REGION_FACTS = " Its facts: {items} ({known})."
MEMBERS_ONE = "1 member"
MEMBERS = "{count} members"
NOTE_LONGER = "Note: way {id} is longer than any way the map draws."
NOTE_DETOUR = "Note: before it, the way between {u} and {v} on your map was {times} times as long as {id}."
NOTE_UNJOINED = "Note: before it, your map had no way between {u} and {v}."
NOTE_NAME = "Note: {nodes} already {verb} that name; a way to {name} goes to whichever of them is best."
NOTE_NAME_VERB_ONE = "has"
NOTE_NAME_VERB = "have"
MOVED_NODE = "Moved: node {node} to [{x}, {y}] (it was at [{was_x}, {was_y}]); its ways follow it."
CHANGED = "Changed: {element} {fact} ({known}{earlier}){why}."
CHANGED_WHY = ": {why}"
TOOK_OFF = "Took off: {element} {name}{earlier}; it is off now."
EARLIER_MAP = "; the map said {value}"
EARLIER_YOURS = "; you said {value} at stop {stop}, and this one counts now"
TOOK_EARLIER_MAP = " (the map said {value})"
TOOK_EARLIER_YOURS = " (you said {value} at stop {stop})"
REGION_OWN_ONE = "1 of its members has a {name} of its own, which counts for it instead."
REGION_OWN = "{count} of its members have a {name} of their own, which counts for them instead."
JUDGED_NO = "Your judgment: {element} is not for you{why}."
JUDGED_YES = "Your judgment: {element} is for you{why}."
JUDGED_UNKNOWN = "Your judgment: you do not know whether {element} is for you{why}."
JUDGED_EARLIER = "You said {verdict} at stop {stop}; this one counts now."
LIFTS = "For {element} it lifts: {reasons}."
STILL_OUT = "{element} stays taken out all the same: {reasons}."
RETIRED = "Retired: {element}{why}."
RETIRED_WAYS = "Its ways are out with it: {items}."
RETIRED_POSITION = "It is where you last said you are."
BACK = "Brought back: {element}{why}."
BACK_WAYS = "Its ways are back with it: {items}."
RULE = "Your rules: you avoid {fact}{why}."
RULE_DROPPED = "Your rules: you no longer avoid {fact}."
TAKES_OUT = "That takes out: {items}."
TAKES_OUT_NOTHING = "That takes out nothing yet."
BRINGS_BACK = "That brings back: {items}."
STEP_MOVED = "The step tool reported: {turn}, {walked}."
STEP_TURN = "turned {turn} degrees"
STEP_TURN_NONE = "turn not reported"
STEP_WALK = "walked {walked} m"
STEP_WALK_NONE = "metres not reported"
NOT_DONE = "Not done ({op}): {reason}."
NOT_DONE_HIDDEN = "Not done among those not shown: statement {items} of your list."
LAST_AT = "You last said you are {position} (stop {stop})."
NO_AT = "You have not said where you are on your map yet."
LINES_MORE = "and {count} more lines"
ITEMS_MORE = " and {count} more"
WHY = " ({why})"

# Elements as the answers name them.
ELEMENT_NODE = "node {id}"
ELEMENT_WAY = "way {id}, {u} to {v}"
ELEMENT_REGION = "region {id}, {name}"
ELEMENT_SHORT = "{kind} {id}"
KINDS = {"node": "node", "way": "way", "region": "region"}
NAME = " ({name})"
POSITION_NODE = "at {node}"
POSITION_WAY = "on way {way} at {fraction}"

# A fact as the answers write it, and where it comes from.
FACT = "{name} = {value}"
KNOWN_MAP = "from the map"
KNOWN_AGENT = "{known}"
FROM_REGION = "from region {region}"
AGE_NOW = "this stop"
AGE_ONE = "1 stop ago"
AGE_STOPS = "{count} stops ago"
# Why an element is out of every search.
OUT_RULE = "{fact}, {source}: your rule"
OUT_JUDGED = "your judgment: not for you"
OUT_JUDGED_REGION = "your judgment on region {region}: not for you"

# ----- the question ``here`` (``working_graph_text.here_text``) --------------------------------------------------
HERE_NODE = "You say you are at: {node}{name}, since stop {stop}."
HERE_WAY = "You say you are on way {way}, at {fraction} of the way from {u} to {v}, since stop {stop}."
HERE_WALKED = "Since then the step tool has reported {walked} m walked."
HERE_NOT_WALKED = "Since then the step tool has reported no walk."
HERE_WALKED_UNKNOWN = "Since then a step did not report its metres, so how far you have walked is not known."
HERE_STATED_OUT = "Where you are is taken out ({reasons}); the ways from it are given all the same."
HERE_WAYS = "Ways out:"
HERE_NO_WAYS = "Ways out: none on your map."
HERE_WAY_OUT = "- {way} to {node}{name}, {direction}{length}{facts}{out}"
HERE_ALONG = "- along {way} to {node}{name}, {direction}{length}{facts}{out}"
HERE_MAP_FACTS = "; the map: {items}"
HERE_FACTS = "; {items}"
HERE_OUT = "; taken out: {reasons}"
HERE_NODE_OUT = "; {node} is taken out: {reasons}"
LENGTH_PX = ", {px} px"
LENGTH_M = ", {metres} m"
# The eight directions on the picture (up is the picture's top edge, not north), clockwise from up.
DIRECTIONS = ("up", "up and right", "right", "down and right", "down", "down and left", "left", "up and left")
NO_DIRECTION = "on the same point"

# ----- the question ``way_to`` (``working_graph_text.way_to_text``) ----------------------------------------------
WAY_SINCE = "You said you are {position} at stop {stop}; since then the step tool has reported {walked} m walked."
WAY_SINCE_UNKNOWN = ("You said you are {position} at stop {stop}; since then a step did not report its metres, so how "
                     "far you have walked is not known.")
WAY_FOUND = "A way to {goal} on your map: {steps}."
WAY_ALREADY = "You are at {goal} already."
WAY_FROM_WAY = "from where you are on {way}, {way} to {node}"
WAY_LEGS = "Ways to {goal} on your map from where you are on {way}, which is taken out ({reasons}):"
WAY_LEG = "- along {share}% of {way} to {end}, then {steps}."
WAY_LEG_THERE = "- along {share}% of {way} to {end}: you are there."
WAY_LEG_END_OUT = "- along {share}% of {way} to {end}: {end} is taken out ({reasons})."
WAY_LEG_NONE = "- along {share}% of {way} to {end}: no way on from there keeps your judgments and rules."
WAY_UNSURE = "It goes round {items}, which the map draws unsurely; anything you state about such a way lifts that."
WAY_NONE = "No way to {goal} is left on your map that keeps your judgments and rules."
WAY_NONE_TAKEN = "Taken out on the best way there if nothing were taken out: {items}."
WAY_NONE_MAP = "Your map holds no way to {goal}."
WAY_START_OUT = "Where you are is taken out ({reasons}); the way starts there all the same."
WAY_GOAL_OUT = "{goal} is taken out ({reasons}); the way ends there all the same."
WAY_TAKEN_ITEM = "{element} ({reasons})"

# ----- what a BAD_VALUE refusal says (``working_graph._check``): {value} is ``working_graph_text.given_text`` -------
BAD_TEXT = ("{what} is a text of 1 to {most} characters, not only spaces and with no line break or control character, "
            "not {value}")
TEXT_WHY = "why"                                     # what BAD_TEXT names
TEXT_NAME = "a name"
TEXT_FACT_VALUE = "a fact's value as a text"
BAD_KNOWN = "known is one of map, seen, tried, guess, not {value}"        # the list: working_graph.KNOWN, held equal
BAD_FACT_NAME = "a fact's name is a lowercase letter, then up to 23 lowercase letters, digits or '_', not {value}"
BAD_FACT_VALUE = "a fact's value is a text, a number or true or false{null}, not {value}"
FACT_VALUE_NULL = " (null takes it off)"
BAD_FACTS = "facts are a mapping of one or more names to values, not {value}"
TOO_MANY_GIVEN_FACTS = "facts are at most {most}, not {count}"
BAD_POINT = "a point is [x, y], two finite numbers of pixels, not {value}"
BAD_FRACTION = "a fraction along a way is a number strictly between 0 and 1, not {value}"
FACTS_UNKNOWN = "facts given with an add say how they are known (known)"
KNOWN_NO_FACTS = "known says how the facts of an add are known, and this add gives none"
BAD_WAY_ENDS = "a way is added as [node, node], not {value}"
BAD_MEMBERS = "a region's members are a list of different node and way ids, one or more, not {value}"
FACT_UNKNOWN = "a fact says how it is known (known: map, seen, tried or guess)"
BAD_VERDICT = "for_me is one of yes, no, unknown, not {value}"            # the list: working_graph.VERDICTS, held equal
BAD_BACK = "back is true (bring it back), not {value}"
BAD_RULE = "a rule names one fact and its value, as {{name: value}}, not {value}"
BAD_TURN = "turn_deg is a finite number of degrees or null (not reported), not {value}"      # the harness's moved only
BAD_WALKED = "walked_m is a number of metres of at least 0 or null (not reported), not {value}"  # the harness's moved only
BAD_HERE = "here is true, not {value}"
NOT_UTF8 = "a text holds a character UTF-8 cannot hold"
NOT_FINITE = "a number that is not finite is not a value of your map"
NOT_PLAIN = "a value that is not plain JSON"
CALL_NOT_LIST = "a call's statements are a list, not {given}"
# ----- the shapes an ARGS refusal names, each sent whole as ARGS's {shape} (``working_graph._shape_text``; a test holds
# each equal to what the code's own shape table, ``working_graph._SHAPES``, gives, so neither can drift) ---------------
SHAPES = {
    "at": "{node} or {way} or {fraction, way} or {point}",
    "add": ('{node: [x, y] or "here"[, name, facts, known, why]} or {way: [node, node][, facts, known, why]} or '
            "{region: [ids], name[, facts, known, why]}"),
    "move": "{node, point} or {known, node, point} or {node, point, why} or {known, node, point, why}",
    "set": "{name, on, value} or {known, name, on, value} or {name, on, value, why} or {known, name, on, value, why}",
    "judge": "{for_me, on} or {for_me, on, why}",
    "retire": "{on} or {on, why} or {back, on} or {back, on, why}",
    "rule": "{avoid} or {avoid, why} or {drop}",
    "moved": "{turn_deg, walked_m}",
    "ask": "{here} or {way_to}",
}
KINDS_JOIN = " or "                                  # NOT_A's {wanted}
PICTURE_SIZE = "{width} x {height}"                  # OUTSIDE's {picture}
OP_NONE = "?"                                        # NOT_DONE's {op} for a statement that is no one-word mapping
WRITERS = {"agent": "agent", "harness": "harness", "seed": "seed"}     # WRITER's {owner} and {writer}
# ----- the model's input as an answer echoes it (``working_graph_text.given_text``) ------------------------------
GIVEN_MOST = 80                                      # an echo's characters before it is cut
GIVEN_CUT = "..."                                    # after a cut echo
TYPES = {"str": "a text", "int": "a number", "float": "a number", "bool": "true or false", "list": "a list",
         "tuple": "a list", "dict": "a mapping", "NoneType": "null"}
TYPE_OTHER = "a value"
# ----- the joiners and brackets the answers build (``working_graph_text``) ----------------------------------------
ITEMS_JOIN = ", "
REASONS_JOIN = "; "
STEPS_JOIN = ", "
SOURCE_JOIN = ", "
HERE_OWN_FACT = "{fact} ({source})"
STEP_LINE = "{said} {walked}"                        # the line after a step (``working_graph_text.step_line_text``)
# ----- the operator's words: a log read back, a parameter (no model reads these) ----------------------------------
LOG_NOT_BYTES = "not bytes but {given}"
LOG_NOT_UTF8 = "not UTF-8"
LOG_NO_NEWLINE = "the last line has no \\n, or a \\r is in it"
LOG_PARAMETERS_KEYS = "keys {given}, not {keys}"
LOG_PARAMETERS_VERSION = "version {given}, not one of {versions}"
LOG_PARAMETERS_TYPES = "the type of {names}"
LOG_RECORD_SHA256 = "sha256"
LOG_RECORD_ENTRIES = "number of entries"
NO_SUCH_PARAMETER = "no such parameter: {names}"

# Every word constant above, by name: what ``working_graph_text.words_sha256`` hashes.
WORDS = ("SEED_ID_TWICE", "SEED_ID_LONG", "REFUSALS", "NOT_BUILT_NODE_ON_WAY", "NO_POSITION_ADD_HERE", "NO_POSITION_QUESTION",
         "LOG_HEADER", "LOG_OTHER_BASE", "LOG_PARAMETERS", "LOG_RECORD", "LOG_NOT_CANONICAL", "LOG_ENTRY",
         "LOG_SEQUENCE", "LOG_SHAPE", "LOG_CHAIN", "LOG_ANSWER", "LOG_BYTES", "LOG_EMPTY",
         "AT_NODE", "AT_WAY", "AT_HALF", "AT_POINT", "POINT_AWAY_NODE", "POINT_AWAY_WAY", "ADDED_NODE", "ADDED_WAY", "ADDED_REGION", "ADDED_FACTS",
         "REGION_FACTS", "MEMBERS_ONE", "MEMBERS", "NOTE_LONGER", "NOTE_DETOUR", "NOTE_UNJOINED", "NOTE_NAME",
         "NOTE_NAME_VERB_ONE", "NOTE_NAME_VERB", "MOVED_NODE", "CHANGED", "CHANGED_WHY", "TOOK_OFF", "EARLIER_MAP",
         "EARLIER_YOURS", "TOOK_EARLIER_MAP", "TOOK_EARLIER_YOURS", "REGION_OWN_ONE", "REGION_OWN", "JUDGED_NO",
         "JUDGED_YES", "JUDGED_UNKNOWN", "JUDGED_EARLIER", "LIFTS", "STILL_OUT",
         "RETIRED", "RETIRED_WAYS", "RETIRED_POSITION", "BACK", "BACK_WAYS", "RULE", "RULE_DROPPED", "TAKES_OUT",
         "TAKES_OUT_NOTHING", "BRINGS_BACK", "STEP_MOVED", "STEP_TURN", "STEP_TURN_NONE", "STEP_WALK",
         "STEP_WALK_NONE", "NOT_DONE", "NOT_DONE_HIDDEN", "LAST_AT", "NO_AT", "LINES_MORE", "ITEMS_MORE", "WHY",
         "ELEMENT_NODE", "ELEMENT_WAY", "ELEMENT_REGION", "ELEMENT_SHORT", "KINDS", "NAME", "POSITION_NODE",
         "POSITION_WAY", "FACT", "KNOWN_MAP", "KNOWN_AGENT", "FROM_REGION", "AGE_NOW", "AGE_ONE", "AGE_STOPS",
         "OUT_RULE", "OUT_JUDGED", "OUT_JUDGED_REGION",
         "HERE_NODE", "HERE_WAY", "HERE_WALKED", "HERE_NOT_WALKED", "HERE_WALKED_UNKNOWN", "HERE_STATED_OUT",
         "HERE_WAYS", "HERE_NO_WAYS", "HERE_WAY_OUT", "HERE_ALONG", "HERE_MAP_FACTS", "HERE_FACTS", "HERE_OUT",
         "HERE_NODE_OUT", "LENGTH_PX", "LENGTH_M", "DIRECTIONS", "NO_DIRECTION",
         "WAY_SINCE", "WAY_SINCE_UNKNOWN", "WAY_FOUND", "WAY_ALREADY", "WAY_FROM_WAY", "WAY_LEGS", "WAY_LEG",
         "WAY_LEG_THERE", "WAY_LEG_END_OUT", "WAY_LEG_NONE", "WAY_UNSURE", "WAY_NONE", "WAY_NONE_TAKEN",
         "WAY_NONE_MAP", "WAY_START_OUT", "WAY_GOAL_OUT", "WAY_TAKEN_ITEM",
         "BAD_TEXT", "TEXT_WHY", "TEXT_NAME", "TEXT_FACT_VALUE", "BAD_KNOWN", "BAD_FACT_NAME", "BAD_FACT_VALUE",
         "FACT_VALUE_NULL", "BAD_FACTS", "TOO_MANY_GIVEN_FACTS", "BAD_POINT", "BAD_FRACTION", "FACTS_UNKNOWN",
         "KNOWN_NO_FACTS", "BAD_WAY_ENDS", "BAD_MEMBERS", "FACT_UNKNOWN", "BAD_VERDICT", "BAD_BACK", "BAD_RULE",
         "BAD_TURN", "BAD_WALKED", "BAD_HERE", "NOT_UTF8", "NOT_FINITE", "NOT_PLAIN", "CALL_NOT_LIST",
         "SHAPES", "KINDS_JOIN", "PICTURE_SIZE", "OP_NONE", "WRITERS",
         "GIVEN_MOST", "GIVEN_CUT", "TYPES", "TYPE_OTHER", "ITEMS_JOIN", "REASONS_JOIN", "STEPS_JOIN", "SOURCE_JOIN",
         "HERE_OWN_FACT", "STEP_LINE", "LOG_NOT_BYTES", "LOG_NOT_UTF8", "LOG_NO_NEWLINE", "LOG_PARAMETERS_KEYS",
         "LOG_PARAMETERS_VERSION", "LOG_PARAMETERS_TYPES", "LOG_RECORD_SHA256", "LOG_RECORD_ENTRIES",
         "NO_SUCH_PARAMETER")
