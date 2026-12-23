"""Every word the working graph can send is in ``working_graph_words``, under one sha256 (P31, the G2 fix pass): (a) the
code of ``working_graph.py`` and ``working_graph_text.py`` holds no text a model reads (every ``str`` constant and every
f-string part outside a docstring is on a pinned list of things no model reads: codes, ops, field and log keys, ids'
prefixes, the vocabulary the model writes); (b) a seeded fuzz of ``WorkingGraph.call`` (shapes, types, ids, nesting,
sizes, odd Unicode, huge values): every answer line is cut exactly into word fragments, data (ids, names, facts,
numbers, ``given_text`` of what was sent) and punctuation, holds no Python rendering, and no answer passes the stated
bound; (c) the one renderer of an echo, ``given_text``."""
import ast
from pathlib import Path
import unicodedata

import pytest

from mapnav_toolkit import working_graph_words as words
from mapnav_toolkit.working_graph import WorkingGraph, refusals_bytes
from mapnav_toolkit.working_graph import log_bytes as wg_log_bytes, state_bytes as wg_state_bytes
from mapnav_toolkit.working_graph_text import given_text, step_line_text, type_text

from working_graph_fixtures import yard_base
from working_graph_fuzz import ANSWER_MOST, LINE_MOST, answer_problems, fuzz_calls

CORE = Path(__file__).resolve().parents[1] / "src" / "mapnav_toolkit"
# Every str constant the two code modules may hold, each something no model reads as a word of ours.
ALLOWED = {
    # file and text plumbing, the JSON separators of given_text, the space a place name's lookup folds whitespace to
    "", "\n", "\r", ",", ":", " ", "utf-8", "ascii",
    # the fact name's regex, the Unicode classes a text may not hold (control, line and paragraph separators), decimal
    # steps, schemas
    "[a-z][a-z0-9_]{0,23}", "Cc", "Zl", "Zp", "0.05", "0.1", "0.5", "1",
    "mapnav.working_graph_log/1", "mapnav.working_graph_refusals/1", "mapnav.working_graph_state/1",
    # refusal and log codes (stable keys for counts, never the words)
    "ALREADY_RETIRED", "ARGS", "BAD_VALUE", "CALL", "END_RETIRED", "GOAL_RETIRED", "LOG_ANSWER", "LOG_BYTES", "LOG_CHAIN",
    "LOG_ENTRY", "LOG_HEADER", "LOG_NOT_CANONICAL", "LOG_OTHER_BASE", "LOG_PARAMETERS", "LOG_RECORD", "NOTHING_HERE",
    "NOT_A", "NOT_BUILT", "NOT_RETIRED", "NO_POSITION", "NO_SUCH_RULE", "OUTSIDE", "POINT_FRACTIONS", "POSITION_RETIRED",
    "REF", "RETIRED", "RULE_EXISTS", "SAME_NODE", "SEED_ID_LONG", "SEED_ID_TWICE", "SHAPE", "STOP", "TOO_MANY", "TOO_MANY_FACTS", "UNKNOWN_GOAL",
    "UNKNOWN_ID", "UNKNOWN_OP", "WRITER",
    # the vocabulary the model writes (ops, values of known and for_me, "here") and the writers' keys: the sentences a
    # model reads that name them (BAD_KNOWN, BAD_VERDICT, UNKNOWN_OP, SHAPES) are words-module constants, held equal to
    # these tables by test_the_shapes_and_the_lists_a_model_reads_are_the_code_s
    "add", "ask", "at", "judge", "move", "moved", "retire", "rule", "set", "way_to", "here", "map", "seen", "tried",
    "guess", "yes", "no", "unknown", "agent", "harness", "seed",
    # field, state, effect and record keys: the statements' field names are words a model reads, inside the shape
    # sentences (words.SHAPES, held equal to working_graph._SHAPES by the test named above); the others are keys of the
    # state, the effects and the records, which no model reads
    "added", "answer", "answer_lines", "args", "avoid", "back", "coordinates", "default_fraction", "detour", "drop",
    "dropped_seq", "earlier", "end", "fact", "facts", "for_me", "fraction", "fraction_step", "half", "id", "joins",
    "judgment", "judgments", "kind", "known", "last_seq", "last_stop", "lifted", "long_way_factor", "longer",
    "max_added", "max_facts", "members", "metres", "name", "name_max_chars", "node", "node_radius_px", "nodes", "notes",
    "on", "op", "origin", "own", "parameters", "picture", "point", "points", "position", "prev_sha256", "ref", "region",
    "regions", "retired", "rules", "schema", "seq", "share", "status", "still", "stop", "taken_out", "topology_sha256",
    "turn", "turn_deg", "u", "unit", "m", "unjoined", "v", "value", "value_max_chars", "verdict", "version", "walked",
    "walked_m", "was", "was_position", "way", "ways", "why", "why_max_chars", "with_ways", "words_sha256", "writer",
    "x", "y",
    # G4: an at's effect key (the point's distance from where it was put) and POINT_AWAY's hole for it
    "away", "px",
    # the prefix of an added region's id (an added node's and way's is "x", above): ids, data
    "g",
    # the module's exported names
    "Called", "Entry", "Fact", "Here", "Judgment", "Leg", "Located", "LogError", "Node", "Out", "Parameters",
    "Position", "Region", "Rule", "State", "Statement", "Way", "WayOut", "WayTo", "WorkingGraph", "WorkingGraphError",
    "default_parameters", "locate", "log_bytes", "nearest_node", "question", "read_log", "refusals_bytes", "replay",
    "state_bytes",
}


def literals(path: Path) -> set:
    """Every str constant and f-string part of a module outside its docstrings."""
    tree = ast.parse(path.read_text(encoding="utf-8"))
    docs = {id(node.body[0].value) for node in ast.walk(tree)
            if isinstance(node, (ast.Module, ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) and node.body
            and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant)
            and isinstance(node.body[0].value.value, str)}
    return {node.value for node in ast.walk(tree)
            if isinstance(node, ast.Constant) and isinstance(node.value, str) and id(node) not in docs}


def test_the_core_s_code_holds_no_word_a_model_reads():
    """Each literal of the two code modules is on the pinned list (a new one fails until it is classified: into the words
    module, or onto this list with its reason), and the list holds nothing the code no longer has."""
    found = literals(CORE / "working_graph.py") | literals(CORE / "working_graph_text.py")
    assert sorted(found - ALLOWED) == [] and sorted(ALLOWED - found) == []


def test_the_instrument_sees_a_new_literal(tmp_path):
    """Control: a module that writes a reason in its own code is caught."""
    module = tmp_path / "m.py"
    module.write_text('"""doc"""\ndef f(v):\n    raise ValueError(f"a point is two numbers, not {v!r}")\n')
    assert literals(module) - ALLOWED == {"a point is two numbers, not "}


@pytest.mark.parametrize("seed", [1, 2, 3])
def test_every_answer_of_a_fuzzed_call_is_made_of_the_words_module_and_its_data(seed):
    """200 seeded calls of 1 to 16 statements and a question on the YARD reading: no call raises; every line of every
    answer cuts exactly into word fragments, data and punctuation, holds no Python rendering, is at most LINE_MOST
    characters, and every answer at most ANSWER_MOST."""
    graph = WorkingGraph.start(yard_base()).call([{"at": {"node": "yard"}}], stop=0, ref="event:0").graph
    problems = []
    for index, (do, ask) in enumerate(fuzz_calls(seed, 200), start=1):
        called = graph.call(do, ask, stop=index, ref=f"event:{index}")
        graph = called.graph
        problems += [(index, p) for p in answer_problems(called.text, called.state, [do, ask])]
        refusals_bytes(graph)                       # every refusal is loggable
    assert problems == []


@pytest.mark.parametrize("line, why", [
    ("Not done (at): your map has no node, way or region {'id': 'gate'}.", "a Python repr"),
    ("Not done (at): ask takes {here} or {way_to}, not NoneType.", "a type name"),
    ("Not done (add): 'utf-8' codec can't encode character.", "an exception's words"),
    ("You say you are at: gate, said the banana.", "a word no module holds"),
])
def test_control_the_check_refuses_a_line_that_is_not_the_words_module_s(line, why):
    graph = WorkingGraph.start(yard_base())
    assert answer_problems(line + "\n", graph.state, []) != [], why
    assert answer_problems("You say you are at: gate.\n", graph.state, []) == []


def test_the_bound_holds_for_huge_input():
    """The review's case: 16 statements, each a point of 20,000 numbers, and an op of 10,000 characters: the answer is
    short and each echo is cut."""
    graph = WorkingGraph.start(yard_base())
    called = graph.call([{"at": {"point": list(range(20_000))}}] * 15 + [{"x" * 10_000: 1}], stop=1, ref="event:1")
    assert len(called.text) < ANSWER_MOST and max(map(len, called.text.split("\n"))) <= LINE_MOST
    assert ("Not done (at): a point is [x, y], two finite numbers of pixels, not [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14,15,16,17,"
            "18,19,20,21,22,23,24,25,26,27,28,29....\n") in called.text and len(called.text) < 2_000


@pytest.mark.parametrize("value, text", [
    ("gate", '"gate"'), ("a\nb", '"a\\nb"'), ("\ud800", '"\\ud800"'), ("é", '"\\u00e9"'), (True, "true"),
    (None, "null"), ({"b": 1, "a": [1, 2]}, '{"a":[1,2],"b":1}'), (float("nan"), words.NOT_PLAIN),
    ("x" * 100, '"' + "x" * 79 + words.GIVEN_CUT),
])
def test_given_text_is_canonical_json_ascii_cut_and_never_python_s(value, text):
    assert given_text(value) == text and "\n" not in given_text(value)
    assert len(given_text(value)) <= words.GIVEN_MOST + len(words.GIVEN_CUT)


def test_type_text_names_a_type_in_words():
    assert [type_text(v) for v in ("a", 1, 1.5, True, [], {}, None, object())] == [
        "a text", "a number", "a number", "true or false", "a list", "a mapping", "null", "a value"]


def test_a_text_utf8_cannot_hold_and_a_number_that_is_not_finite_are_refused_in_fixed_words():
    """Accepted by the rules, refused when logged (``str(exc)`` is never sent): a name with a lone surrogate."""
    graph = WorkingGraph.start(yard_base())
    called = graph.call([{"add": {"node": [10, 10], "name": "a\ud800"}}], stop=1, ref="event:1")
    assert f"Not done (add): {words.NOT_UTF8}." in called.text and "codec" not in called.text


def test_here_in_the_same_call_as_an_at_states_the_position_once():
    graph = WorkingGraph.start(yard_base())
    text = graph.call([{"at": {"node": "yard"}}], {"here": True}, stop=1, ref="event:1").text
    assert "You say you are at: yard." not in text and text.startswith("You say you are at: yard (Yard), since stop 1.\n")


def test_the_line_after_a_step_is_the_core_s():
    graph = WorkingGraph.start(yard_base())
    assert step_line_text(graph.state) == words.NO_AT
    graph = graph.call([{"at": {"node": "yard"}}], stop=2, ref="event:1").graph
    graph = graph.call([{"moved": {"turn_deg": 0, "walked_m": 14.2}}], stop=3, ref="event:2", writer="harness").graph
    assert step_line_text(graph.state) == "You last said you are at yard (stop 2). Since then the step tool has reported 14.2 m walked."


def test_a_word_that_is_none_of_the_map_s_is_echoed_never_sent_as_it_is():
    """An op of the model's that is no word of the map's (a line break in it) is named by its echo, in NOT_DONE's prefix and in
    the reason: the answer's lines are the map's; a statement that is no one-word mapping is OP_NONE."""
    graph = WorkingGraph.start(yard_base())
    text = graph.call([{"a\nb": 1}, "at gate"], stop=1, ref="event:1").text
    assert text.startswith('Not done ("a\\nb"): "a\\nb" is not a word of your map (at, add, move, set, judge, retire, rule).\n'
                           'Not done (?): a statement is one word and what it takes, as {"<word>": {...}}, not "at gate".\n')


# ----- the second fix pass: goals, Unicode breaks, the sentences whole, ids of a call -------------------------------
HALL, STORE = "gate, w1, yard, w2, hall", "gate, w1, yard, w3, store"


@pytest.mark.parametrize("goal, name, steps", [("Hall" + " " * 20000, "Hall", HALL), ("  hall  ", "Hall", HALL),
                                               ("STORE", "Store", STORE), ("hall", "hall", HALL), ("  GATE ", "Gate", "")])
def test_a_goal_is_named_by_the_map_and_never_repeated(goal, name, steps):
    """A goal resolves by a lookup that forgives case and spaces: the answer names the place by the map's own name (a node
    id as it is), never the model's text, in WAY_FOUND (WAY_ALREADY) and in GOAL_RETIRED; every line stays short."""
    graph = WorkingGraph.start(yard_base()).call([{"at": {"node": "gate"}}], stop=1, ref="event:1").graph
    found = graph.call([], {"way_to": goal}, stop=2, ref="event:2").text
    assert found.endswith(f"A way to {name} on your map: {steps}.\n" if steps else f"You are at {name} already.\n")
    if steps:
        retired = graph.call([{"retire": {"on": "hall"}}, {"retire": {"on": "store"}}], {"way_to": goal}, stop=3,
                             ref="event:3").text
        assert f"Not done (ask): {name}: every node of it is retired.\n" in retired
    for text in (found, retired if steps else found):
        assert len(text) < 600 and (goal == name or goal not in text) and all(len(line) < 200 for line in text.splitlines())


@pytest.mark.parametrize("goal", ["\n\nHALL\n" + " " * 3000, "Hall\u2028", "Hall\x85", "hall\r\n"])
def test_a_goal_holding_a_line_break_names_no_place_and_is_echoed_cut(goal):
    """A goal holding a line break of any kind names no place, whatever it folds to: UNKNOWN_GOAL, with the echo (its JSON,
    ASCII, cut), never the text; the answer gains no line."""
    graph = WorkingGraph.start(yard_base()).call([{"at": {"node": "gate"}}], stop=1, ref="event:1").graph
    called = graph.call([], {"way_to": goal}, stop=2, ref="event:2")
    assert called.question_refusal.code == "UNKNOWN_GOAL" and called.text.count("\n") == 2
    assert f"no place named {given_text(goal)}." in called.text and len(called.text) < 300


BREAKS = ["\x85", "\u2028", "\u2029", "\x0b", "\x1c", "\n"]


@pytest.mark.parametrize("ch", BREAKS)
def test_a_text_with_a_unicode_line_break_is_refused_and_no_record_holds_one(ch):
    """A name, a why, a fact's value or a goal holding a line break of any Unicode kind (U+0085, U+2028, U+2029 among
    them) is refused in the words it has ("no line break or control character"); no answer, log line, refusal line or
    state of the graph then holds one (the refusal log escapes every non-ASCII character)."""
    graph = WorkingGraph.start(yard_base())
    called = graph.call([{"at": {"node": "gate"}}, {"add": {"node": [10, 10], "name": f"a{ch}b"}},
                         {"judge": {"on": "w1", "for_me": "no", "why": f"x{ch}y"}},
                         {"set": {"on": "w1", "name": "kind", "value": f"v{ch}w", "known": "seen"}}],
                        {"way_to": f"Hall{ch}"}, stop=1, ref="event:1")
    assert [s.refusal.code if s.refusal else None for s in called.statements] == [None, "BAD_VALUE", "BAD_VALUE", "BAD_VALUE"]
    assert called.question_refusal.code == "UNKNOWN_GOAL"
    assert called.text.count("not only spaces and with no line break or control character") == 3
    records = [called.text, wg_log_bytes(called.graph).decode("utf-8"), refusals_bytes(called.graph).decode("ascii"),
               wg_state_bytes(called.state).decode("utf-8")]
    for record in records:
        assert not any(b in record for b in ("\x85", "\u2028", "\u2029", "\x0b", "\x1c")), ch
    assert called.text.count("\n") == len(called.text.splitlines())        # no line of the answer splits further


def test_no_fuzzed_call_leaves_a_line_break_in_any_record():
    """The fuzz (which sends every kind of line break, in names, whys, values and goals): no answer, log, refusal log or
    state holds U+0085, U+2028, U+2029 or another control character but the lines' own newline."""
    graph = WorkingGraph.start(yard_base()).call([{"at": {"node": "yard"}}], stop=0, ref="event:0").graph
    for index, (do, ask) in enumerate(fuzz_calls(7, 150), start=1):
        called = graph.call(do, ask, stop=index, ref=f"event:{index}")
        graph = called.graph
        for record in (called.text, wg_log_bytes(graph).decode("utf-8"), refusals_bytes(graph).decode("ascii"),
                       wg_state_bytes(graph.state).decode("utf-8")):
            assert all(unicodedata.category(c) not in ("Cc", "Zl", "Zp") or c == "\n" for c in record), index


def test_the_shapes_and_the_lists_a_model_reads_are_the_code_s():
    """Each statement's and question's shape is one whole sentence in the words module, equal to what the code's own shape
    table gives; the two joined vocabularies are the code's lists as rendered."""
    from mapnav_toolkit.working_graph import _ADD_OPTIONAL, _SHAPES, KNOWN, VERDICTS, _shape_text
    for op, shapes in _SHAPES.items():
        assert words.SHAPES[op] == " or ".join("{" + ", ".join(sorted(shape)) + "}" for shape in shapes) == _shape_text(op)
    assert set(words.SHAPES) == {*_SHAPES, "add"}
    assert all(field in words.SHAPES["add"] for fields in _ADD_OPTIONAL.values() for field in fields)
    assert words.BAD_KNOWN == f"known is one of {', '.join(KNOWN)}, not {{value}}"
    assert words.BAD_VERDICT == f"for_me is one of {', '.join(VERDICTS)}, not {{value}}"


def test_the_checker_s_tables_are_its_own_and_equal_the_words_module_s():
    """The fuzz checker writes its type words and its echo from tables of its own (it never calls type_text or
    given_text), equal to the words module's, so a renderer that leaks a type's name or Python's repr fails it."""
    import working_graph_fuzz as fuzz
    assert fuzz.TYPE_WORDS == words.TYPES and (fuzz.ECHO_MOST, fuzz.ECHO_CUT) == (words.GIVEN_MOST, words.GIVEN_CUT)
    source = Path(fuzz.__file__).read_text()
    assert "import given_text" not in source and "type_text(" not in source


def test_a_refused_at_beside_here_keeps_its_line():
    """here states the position itself, so an accepted at's line is dropped; a refused at's "Not done" line stays."""
    graph = WorkingGraph.start(yard_base()).call([{"at": {"node": "gate"}}], stop=1, ref="event:1").graph
    text = graph.call([{"at": {"node": "nowhere"}}], {"here": True}, stop=2, ref="event:2").text
    assert text.startswith('Not done (at): your map has no node, way or region "nowhere".\nYou say you are at: gate (Gate)')


def test_one_call_can_add_a_node_and_a_way_to_it_and_a_refused_statement_takes_no_id():
    """Ids are given in order (x1, x2, ... for nodes and ways, g1, g2, ... for regions, each skipping an id the seed
    holds), so one call can add a node and a way to it; a refused add takes no id."""
    graph = WorkingGraph.start(yard_base()).call([{"at": {"node": "gate"}}], stop=1, ref="event:1").graph
    called = graph.call([{"add": {"node": [5000, 1]}}, {"add": {"node": [300, 300], "name": "side gate"}},
                         {"add": {"way": ["gate", "x1"]}}, {"add": {"region": ["x1", "x2"], "name": "the side"}}],
                        {"way_to": "side gate"}, stop=2, ref="event:2")
    assert [s.accepted for s in called.statements] == [False, True, True, True]
    assert "Added: node x1 (yours) (side gate), at [300, 300]." in called.text
    assert "Added: way x2 (yours), gate to x1." in called.text and "Added: region g1 (yours), the side" in called.text
    assert called.text.endswith("A way to side gate on your map: gate, x2, x1.\n")


def test_the_fuzz_reaches_both_sentences_of_a_far_point_and_each_is_made_of_the_words_module():
    """G4: the fuzz's points (mostly far from every node and way) reach POINT_AWAY_NODE and POINT_AWAY_WAY, in the at's answer
    and in the other tellings; every answer holding one cuts into the words module and its data. Control: a sentence the
    module does not hold is caught."""
    node_head, way_head = (words.POINT_AWAY_NODE.split("{px}")[1].split("{")[0],
                           words.POINT_AWAY_WAY.split("{px}")[1].split("{")[0])
    assert (node_head, way_head) == (" pixels from ", " pixels from way ")
    seen = {"node": 0, "way": 0}
    for seed in (1, 2, 3):
        graph = WorkingGraph.start(yard_base()).call([{"at": {"node": "yard"}}], stop=0, ref="event:0").graph
        for index, (do, ask) in enumerate(fuzz_calls(seed, 200), start=1):
            called = graph.call(do, ask, stop=index, ref=f"event:{index}")
            graph = called.graph
            lines = [line for line in called.text.split("\n") if " you gave is " in line]
            seen["way"] += sum(way_head in line for line in lines)
            seen["node"] += sum(node_head in line and way_head not in line for line in lines)
            if lines:
                assert answer_problems(called.text, called.state, [do, ask]) == []
    assert seen["node"] > 0 and seen["way"] > 0, seen
    graph = WorkingGraph.start(yard_base())
    assert answer_problems("You say you are at: gate. The point [1, 1] you gave is 411 pixels off gate on your map.\n",
                           graph.state, [{"at": {"point": [1, 1]}}]) != []
