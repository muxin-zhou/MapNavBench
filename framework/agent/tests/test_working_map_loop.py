"""The working map in the loop, the pure part (W2b-1): the three step actions' words and shapes behind their own switch
(``mapnav_agent.tools``, on since fw-35 for test rows), the harness's ``moved`` entries as a pure function of a step's result as sent, the step-wide
check of the marks, and the observe target ``place`` (``mapnav_agent.working_map_loop``). Offline; every refusal is
asserted by its words and code after a control that the same instrument accepts."""
import os

import pytest

import mapnav_agent.tools as T
from mapnav_agent.working_map_loop import (MarkProblem, localize_operation, mark_operation, moves_of, place_reply,
                                           step_mark_problems)
from mapnav_toolkit import working_map as wm
from mapnav_toolkit import working_map_text as wt
from mapnav_toolkit.maps import MapTopology

LOOP = ("mark_way", "mark_place", "remark")
WITH = ("localize", *LOOP, "declare_unreachable")
PICTURE = (1143, 1006)
# P30 section 3, the words shown to the owner, character for character.
P30_SENTENCES = {
    "mark_way": ('{"mark_way": ["<way id>", "blocked"]} = note on your map what you found about one of its ways: '
                 '"blocked" (something is in the way now), "impassable" (this robot cannot pass it at all) or "open"; '
                 'only for a way you are on or at an end of, by where you last said you are; it does not move the robot'),
    "mark_place": ('{"mark_place": ["<node id>", "seen"]} = note on your map whether a node is where the map draws it: '
                   '"seen" (you are there and see it) or "missing" (you are where the map draws it and it is not '
                   'there); only for the node you last said you are at; it does not move the robot'),
    "remark": ('{"remark": ["<node or way id>", "<note>"]} = keep a short note, at most 200 characters, on a node or a '
               'way of your map; it comes back in "Your map now"; it does not move the robot'),
}
P30_SHAPES = {"mark_way": 'mark_way takes a way id of your map and one of "open", "blocked", "impassable"',
              "mark_place": 'mark_place takes a node id of your map and one of "seen", "missing"',
              "remark": "remark takes an id of your map and a note of 1 to 200 characters"}


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", True)


@pytest.fixture
def switched_off(monkeypatch):
    """Both switches off in this process alone (a function's patch), as they were before fw-35."""
    monkeypatch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", False)
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", False)


# ----- the gate ------------------------------------------------------------------------------------------------------

def test_the_loop_gate_is_open_since_fw_35_and_switched_off_is_not_the_list_s(switched_off):
    assert T.WORKING_MAP_LOOP_WORDS_APPROVED is False and T.WORKING_MAP_WORDS_APPROVED is False
    assert T.working_map_loop_offer_problems() == [T.WORKING_MAP_LOOP_GATE]
    assert "are switched off" in T.WORKING_MAP_LOOP_GATE and "WORKING_MAP_LOOP_WORDS_APPROVED is False" in T.WORKING_MAP_LOOP_GATE
    assert T.model_offer_problems(("localize", "declare_unreachable")) == []            # control: no loop name
    for name in LOOP:
        assert T.model_offer_problems((name,)) == [T.WORKING_MAP_LOOP_GATE], name
    assert T.model_offer_problems(("open_door", "remark")) == [T.WORKING_MAP_LOOP_GATE]       # the door's words are approved (fw-32)
    assert T.model_offer_problems(("note",)) == []                                       # the registry's note tool is another thing


def test_by_default_the_loop_gate_is_open_since_fw_35():
    assert T.WORKING_MAP_LOOP_WORDS_APPROVED is True and T.WORKING_MAP_WORDS_APPROVED is True     # docs/DECISIONS.md fw-35
    assert T.working_map_loop_offer_problems() == []
    for name in LOOP:
        assert T.model_offer_problems((name,)) == [], name
    assert T.model_offer_problems(("open_door", "remark")) == []                         # the door's words are approved (fw-32)


def test_the_list_s_switch_does_not_turn_on_the_loop(monkeypatch, switched_off):
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    assert T.working_map_offer_problems() == []
    assert T.working_map_loop_offer_problems() == [T.WORKING_MAP_LOOP_GATE]
    with pytest.raises(ValueError, match="the working map in the loop's words"):
        T.step_parts(20.0, 3.0, WITH, PICTURE)


def test_switched_off_no_environment_variable_opens_it(monkeypatch, switched_off):
    for name in ("WORKING_MAP_LOOP_WORDS_APPROVED", "MAPNAV_WORKING_MAP_LOOP_WORDS_APPROVED"):
        monkeypatch.setenv(name, "1")
    assert os.environ["WORKING_MAP_LOOP_WORDS_APPROVED"] == "1"
    assert T.working_map_loop_offer_problems() == [T.WORKING_MAP_LOOP_GATE]


def unchanged_without_the_three():
    """Step's text without the three: no word of the loop, the closing sentence as before; the shapes line as before."""
    for actions in ((), ("localize", "declare_unreachable"), ("declare_unreachable",)):
        text = "".join(T.step_parts(20.0, 3.0, actions, PICTURE))
        assert "mark_" not in text and "remark" not in text and "your map's lines" not in text
        assert text.count("whether the episode is over. The camera views") == 1
    shapes = T.step_action_problem("fly", 1, 20.0, ("localize", "declare_unreachable"), PICTURE)
    assert shapes == ('must be {"walk": m}, {"turn": d}, {"localize": [x, y]}, {"declare_unreachable": "<why>"} or '
                      '{"declare_arrival": "<what shows you are there>"}')


def test_by_default_step_s_text_offers_the_three_and_is_unchanged_without_them():
    unchanged_without_the_three()
    text = "".join(T.step_parts(20.0, 3.0, WITH, PICTURE))
    assert all(P30_SENTENCES[name] in text for name in LOOP) and "whether the episode is over, then your map's lines." in text


def test_switched_off_step_s_text_refuses_the_three_and_is_unchanged_without_them(switched_off):
    unchanged_without_the_three()
    for name in LOOP:
        with pytest.raises(ValueError) as caught:
            T.step_parts(20.0, 3.0, ("localize", name), PICTURE)
        assert str(caught.value) == T.WORKING_MAP_LOOP_GATE


# ----- the words, once open ------------------------------------------------------------------------------------------

def test_the_three_sentences_and_shapes_are_p30_s_words(opened):
    for name in LOOP:
        assert T.OPTIONAL_STEP_ACTIONS[name] == (P30_SENTENCES[name], P30_SHAPES[name]), name
    before, after = T.step_parts(20.0, 3.0, WITH, PICTURE)
    plain_before, plain_after = T.step_parts(20.0, 3.0, ("localize", "declare_unreachable"), PICTURE)
    localize = T.picture_words(T.OPTIONAL_STEP_ACTIONS["localize"][0], PICTURE)
    assert before == plain_before.replace(f"{localize}; ", f"{localize}; " + "".join(f"{P30_SENTENCES[n]}; " for n in LOOP))
    assert after == plain_after.replace("whether the episode is over.", "whether the episode is over, then your map's lines.")
    assert after.count("then your map's lines") == 1 and T.WORKING_MAP_LINES == ", then your map's lines"
    assert T.step_action_problem("fly", 1, 20.0, WITH, PICTURE) == (
        'must be {"walk": m}, {"turn": d}, {"localize": [x, y]}, {"mark_way": ["<way id>", "blocked"]}, '
        '{"mark_place": ["<node id>", "seen"]}, {"remark": ["<node or way id>", "<note>"]}, '
        '{"declare_unreachable": "<why>"} or {"declare_arrival": "<what shows you are there>"}')


def test_the_three_are_offered_together_or_not_at_all(opened):
    assert T.step_parts(20.0, 3.0, ("declare_unreachable", *reversed(LOOP)), None)       # control: all three, any order
    for partial in (("mark_way",), ("mark_way", "remark"), ("mark_place", "remark")):
        with pytest.raises(ValueError, match="the working map's actions are offered together"):
            T.step_parts(20.0, 3.0, partial, None)


def test_the_place_target_s_words_are_p30_s():
    assert T.PLACE_TARGET == "place"
    assert T.PLACE_TARGET_WORDS == '"place" with value {"id": "<node id>"}: what your map says about that node'
    assert T.PLACE_REFUSAL == 'place takes a value {"id": "<node id>"}'
    assert T.PLACE_UNKNOWN.format(id='"x9"') == 'your map has no node "x9"'


def test_the_words_agree_with_the_core_s_rules():
    assert T.REMARK_MAX_CHARS == wm.REMARK_MAX_CHARS == wm.default_rules().remark_max_chars
    assert set(T.WAY_MARKS) == set(wm.WAY_STATES) and set(T.WORKING_MAP_SEEN.values()) == set(wm.SEEN)
    assert f"at most {T.REMARK_MAX_CHARS} characters" in P30_SENTENCES["remark"]
    assert f"1 to {T.REMARK_MAX_CHARS} characters" in P30_SHAPES["remark"]
    for kind, table in T.WORKING_MAP_REFUSALS.items():
        assert set(table) <= set(wm.words.REFUSALS), kind                             # keyed by the core's codes


# ----- the shapes (step_action_problem) ------------------------------------------------------------------------------

@pytest.mark.parametrize("kind, good, bad", [
    ("mark_way", [["l3", "blocked"], ["l3", "open"], ("l3", "impassable")],
     [["l3"], ["l3", "closed"], ["l3", "Blocked"], [" ", "open"], ["", "open"], [3, "open"], "l3", ["l3", "open", "x"],
      {"l3": "open"}, None, ["l3", None]]),
    ("mark_place", [["lawn", "seen"], ["lawn", "missing"]],
     [["lawn", "confirmed"], ["lawn", True], ["lawn"], ["  ", "seen"], "lawn"]),
    ("remark", [["lawn", "a"], ["l2", "x" * 200], ["lawn", " a note "]],
     [["lawn", ""], ["lawn", "   "], ["lawn", "x" * 201], ["lawn", 5], ["", "note"], ["lawn"], "lawn: note"]),
])
def test_each_action_s_shape_is_checked_in_its_own_branch(kind, good, bad):
    for value in good:
        assert T.step_action_problem(kind, value, 20.0, WITH, PICTURE) is None, value
    for value in bad:
        assert T.step_action_problem(kind, value, 20.0, WITH, PICTURE) == P30_SHAPES[kind], value
    # not offered: the step's shapes line, as for any kind the harness does not offer
    assert T.step_action_problem(kind, good[0], 20.0, ("localize",), PICTURE).startswith("must be ")
    problems = T.step_problems([{"walk": 3}, {kind: bad[0]}], max_cap_m=20.0, max_actions=5, offered=WITH,
                               picture=PICTURE)
    assert list(problems) == [f"actions[1]: {P30_SHAPES[kind]}"]


# ----- moved: a pure function of the step's result as sent -----------------------------------------------------------

def step(*rows, over=False):
    return {"ran": len(rows), "asked": len(rows), "results": list(rows), "walked_total_m": 0, "episode_over": over}


WALK = {"walk": 15, "walked_m": 15.1, "blocked": False}
TURN = {"turn": -90, "turned_deg": -92}


def mv(row, turn, walked):
    """One move as moves_of gives it: the index of its walk row and its args."""
    return (row, {"turn_deg": turn, "walked_m": walked})


@pytest.mark.parametrize("rows, pending, moves, after", [
    # six shapes of a walk's steps, with example numbers
    ([WALK], 0, [mv(0, 0, 15.1)], 0),
    ([TURN], 0, [], -92),
    ([{"turn": 10, "turned_deg": 12}, {"walk": 10, "walked_m": 10.1, "blocked": False}], 0, [mv(1, 12, 10.1)], 0),
    ([{"walk": 7, "walked_m": 7.1, "blocked": False}, TURN], 0, [mv(0, 0, 7.1)], -92),
    ([{"turn": 180, "turned_deg": -182}, {"walk": 5, "walked_m": 5.1, "blocked": False}, TURN], 0,
     [mv(1, -182, 5.1)], -92),
    ([{"walk": 3, "walked_m": 3, "blocked": False}, {"turn": -60, "turned_deg": -62},
      {"walk": 8, "walked_m": 5.9, "blocked": True}], 0, [mv(0, 0, 3), mv(2, -62, 5.9)], 0),
    # a walk blocked at once: 0 m, as the env writes it
    ([{"walk": 5, "walked_m": 0, "blocked": True}], 0, [mv(0, 0, 0)], 0),
    # a turn waiting from the step before, and turns across rows summed
    ([WALK], -92, [mv(0, -92, 15.1)], 0),
    ([TURN, TURN, WALK], 10, [mv(2, -174, 15.1)], 0),
    # a turn whose degrees were not reported, before a walk; one waiting from the step before
    ([{"turn": 30, "turned_deg": None}, WALK], 0, [mv(1, None, 15.1)], 0),
    ([{"turn": 30}, WALK], 0, [mv(1, None, 15.1)], 0),                            # the trip ended in the turn
    ([WALK, {"turn": 30, "turned_deg": None}], 0, [mv(0, 0, 15.1)], None),
    ([WALK], None, [mv(0, None, 15.1)], 0),
    # a walk without walked_m (cut by the trip's end)
    ([TURN, {"walk": 20}], 0, [mv(1, -92, None)], 0),
    # refused rows run nothing
    ([{"walk": 20, "refused": "walk error: ..."}], 5, [], 5),
    ([{"turn": 45, "refused": "turn error: ..."}, WALK], 0, [mv(1, 0, 15.1)], 0),
    ([{"walk": 5, "refused": "the episode is over"}], 0, [], 0),
    ([WALK, {"localize": [5000, 5], "refused": "[x, y] is outside"}, WALK], 0, [mv(0, 0, 15.1), mv(2, 0, 15.1)], 0),
    # a localize drops the waiting turn and keeps every move, each with its walk row's index
    ([{"localize": [365, 650]}, WALK], -92, [mv(1, 0, 15.1)], 0),
    ([WALK, TURN, {"localize": [365, 650]}], 0, [mv(0, 0, 15.1)], 0),
    ([WALK, {"localize": [365, 650]}, TURN, WALK], 0, [mv(0, 0, 15.1), mv(3, -92, 15.1)], 0),
    ([TURN, {"localize": [365, 650]}, WALK, {"localize": [400, 650]}, TURN], 0, [mv(2, 0, 15.1)], -92),
    # other rows change nothing
    ([{"walk": 1, "walked_m": 1.1, "blocked": False}, {"declare_arrival": "here"}], 0, [mv(0, 0, 1.1)], 0),
    ([{"mark_way": ["l3", "blocked"]}, {"remark": ["lawn", "x"]}, TURN], 0, [], -92),
])
def test_moves_are_a_pure_function_of_the_step_s_result_as_sent(rows, pending, moves, after):
    result = step(*rows)
    assert moves_of(result, pending) == (tuple(moves), after)
    assert result == step(*rows)                                                    # the result is not changed


def test_the_numbers_are_the_shown_ones_unchanged():
    moves, _ = moves_of(step({"walk": 15.149, "walked_m": 15.1, "blocked": False}))
    assert moves == ((0, {"turn_deg": 0, "walked_m": 15.1}),)                        # what the model read, never the ask
    ((_, move),), _ = moves_of(step({"turn": 180, "turned_deg": -182}, {"walk": 2, "walked_m": 2.1, "blocked": False}))
    assert move == {"turn_deg": -182, "walked_m": 2.1} and isinstance(move["turn_deg"], int)


def test_written_in_row_order_a_move_before_a_localize_does_not_count_after_its_at():
    """The caller's contract (moves_of's docstring): the step's entries in the order its rows ran. A step [walk 15.1,
    localize at a, turn, walk 15.1]: the first moved goes before the at, so the state counts only the second walk."""
    base = wm.make_base(_reading(), None, PICTURE)
    rows = [WALK, {"localize": A}, TURN, WALK]
    moves, _ = moves_of(step(*rows))
    m = wm.WorkingMap.start(base).apply("agent", "at", {"node": "b"}, stop=0, ref="event:1").map
    ats = {1: localize_operation(A, PICTURE)}
    for index in range(len(rows)):
        entries = [("agent", *ats[index])] if index in ats else []
        entries += [("harness", "moved", args) for row, args in moves if row == index]
        for writer, op, args in entries:
            out = m.apply(writer, op, args, stop=0, ref="event:2")
            assert out.accepted, out.refusal
            m = out.map
    assert [e.op for e in m.entries] == ["at", "moved", "at", "moved"]
    assert m.state.located.position.node == "a"
    assert (m.state.candidates.walked_m, m.state.candidates.moves) == (15.1, 1)          # one walk since the at, not two


def test_moves_enter_the_core_as_they_are():
    base = wm.make_base(_reading(), None, PICTURE)
    m = wm.WorkingMap.start(base).apply("agent", "at", {"node": "a"}, stop=0, ref="event:1").map
    moves, _ = moves_of(step(TURN, {"walk": 20}, ))
    for _, args in moves:
        out = m.apply("harness", "moved", args, stop=0, ref="event:2")
        assert out.accepted, out.refusal
        m = out.map
    assert m.state.candidates.walked_m is None and m.state.candidates.reason.startswith("a walk since")


@pytest.mark.parametrize("result, pending, why", [
    ([WALK], 0, "a step's result is an object"), ({"results": "x"}, 0, "a step's result is an object"),
    (step("walk"), 0, r"results\[0\] is an object"), (step({"turn": 3, "turned_deg": "3"}), 0, "turned_deg is a number"),
    (step({"turn": 3, "turned_deg": True}), 0, "turned_deg is a number"),
    (step({"walk": 3, "walked_m": -1}), 0, "walked_m is a number"), (step(WALK), "0", "the waiting turn"),
])
def test_what_is_not_a_step_s_result_is_refused(result, pending, why):
    with pytest.raises(ValueError, match=why):
        moves_of(result, pending)


# ----- the marks, checked for the whole step before anything runs -----------------------------------------------------

def _reading():
    """A small reading on 1143 x 1006: a - (w1) - b - (w2) - c, and b - (w3) - d, a place "Square" of b and d."""
    import json

    def node(nid, fx, fy):
        return {"id": nid, "label": nid.upper(), "kind": "place", "fx": fx, "fy": fy, "names": [], "description": "",
                "visible_landmarks": [], "floor": None}

    def edge(eid, u, v):
        return {"id": eid, "u": u, "v": v, "kind": "walkway", "length": {"value": 10, "unit": "m", "source": "scale_bar"},
                "status": "supported", "description": ""}
    notes = {"style": "", "scale_bar": {"present": True, "text": "10 m"}, "north_arrow": {"present": False},
             "legend_items": [], "frame_semantics": "", "floors": [], "distortion_warnings": []}
    data = {"schema_version": "wg-topology-1", "map_notes": notes, "places": [{"name": "Square", "nodes": ["b", "d"],
                                                                             "description": "A square."}],
            "nodes": [node("a", 0.1, 0.5), node("b", 0.5, 0.5), node("c", 0.9, 0.5), node("d", 0.5, 0.9)],
            "edges": [edge("w1", "a", "b"), edge("w2", "b", "c"), edge("w3", "b", "d")]}
    MapTopology.from_dict(data)
    return json.dumps(data, sort_keys=True).encode()


def _map():
    return wm.WorkingMap.start(wm.make_base(_reading(), None, PICTURE))


A, B, MID_W1 = [114.3, 503], [571.5, 503], [343, 503]          # node a, node b, the middle of w1 on the picture


def _check(actions, m=None):
    return [(p.index, p.code, p.text) for p in step_mark_problems(m or _map(), actions)]


def test_a_mark_after_a_localize_in_the_same_step_is_checked_against_it():
    assert _check([{"localize": A}, {"mark_way": ["w1", "blocked"]}, {"walk": 5}, {"mark_place": ["a", "seen"]},
                   {"remark": ["w2", "far away"]}]) == []                                   # control: all consistent
    assert _check([{"localize": MID_W1}, {"mark_way": ["w1", "impassable"]}]) == []          # on the way
    assert _check([{"mark_way": ["w1", "open"]}, {"localize": A}]) == [
        (0, "NO_POSITION", "mark_way needs you to say where you are first (localize)")]       # the order counts
    assert _check([{"localize": A}, {"localize": B}, {"mark_place": ["a", "seen"]}]) == [
        (2, "NOT_AT_NODE", "mark_place is only for the node you last said you are at; you last said you are at b")]


def test_each_refusal_is_in_p30_s_words_keyed_by_the_core_s_code():
    at_a = _map().apply("agent", "at", {"node": "a"}, stop=0, ref="event:1").map
    on_w1 = _map().apply("agent", "at", {"point": MID_W1, "picture": list(PICTURE)}, stop=0, ref="event:1").map
    assert on_w1.state.located.position.edge == "w1"
    cases = [
        (_map(), {"mark_way": ["w1", "blocked"]}, "NO_POSITION", "mark_way needs you to say where you are first (localize)"),
        (_map(), {"mark_place": ["a", "seen"]}, "NO_POSITION", "mark_place needs you to say where you are first (localize)"),
        (at_a, {"mark_way": ["x9", "blocked"]}, "UNKNOWN_EDGE", 'your map has no way "x9"'),
        (at_a, {"mark_way": ["a", "blocked"]}, "UNKNOWN_EDGE", 'your map has no way "a"'),             # a node is no way
        (at_a, {"mark_place": ["x9", "seen"]}, "UNKNOWN_NODE", 'your map has no node "x9"'),
        (at_a, {"mark_place": ["w1", "seen"]}, "UNKNOWN_NODE", 'your map has no node "w1"'),
        (at_a, {"remark": ["x9", "a note"]}, "UNKNOWN_NODE", 'your map has no node or way "x9"'),
        (at_a, {"mark_way": ["w2", "blocked"]}, "NOT_AT_EDGE",
         "mark_way is only for a way you are on or at an end of; you last said you are at a"),
        (on_w1, {"mark_way": ["w2", "open"]}, "NOT_AT_EDGE",
         "mark_way is only for a way you are on or at an end of; you last said you are on way w1"),
        (at_a, {"mark_place": ["b", "missing"]}, "NOT_AT_NODE",
         "mark_place is only for the node you last said you are at; you last said you are at a"),
        (on_w1, {"mark_place": ["a", "seen"]}, "NOT_AT_NODE",
         "mark_place is only for the node you last said you are at; you last said you are on way w1"),
        (at_a, {"mark_way": ["w1", "closed"]}, "ARGS", P30_SHAPES["mark_way"]),
        (at_a, {"remark": ["a", "x" * 201]}, "ARGS", P30_SHAPES["remark"]),
        (at_a, {"mark_way": ['x"9', "open"]}, "UNKNOWN_EDGE", 'your map has no way "x\\"9"'),          # a JSON string
    ]
    for m, action, code, text in cases:
        assert _check([action], m) == [(0, code, text)], action
    for m, action in ((at_a, {"mark_way": ["w1", "open"]}), (on_w1, {"mark_way": ["w1", "blocked"]}),
                      (at_a, {"mark_place": ["a", "missing"]}), (_map(), {"remark": ["w3", "no position needed"]})):
        assert _check([action], m) == [], action                                             # controls


def test_a_non_ascii_id_is_named_as_the_model_wrote_it():
    at_a = _map().apply("agent", "at", {"node": "a"}, stop=0, ref="event:1").map
    assert _check([{"mark_way": ["小路", "open"]}], at_a) == [(0, "UNKNOWN_EDGE", 'your map has no way "小路"')]
    assert _check([{"remark": ["café", "x"]}], at_a) == [(0, "UNKNOWN_NODE", 'your map has no node or way "café"')]
    assert place_reply(at_a.base, {"id": "広場"}) == ('your map has no node "広場"', True)


def test_a_remark_s_length_refusal_names_the_map_s_own_limit():
    base = _map().base
    short = wm.WorkingMap.start(base, wm.default_rules(remark_max_chars=50))
    assert _check([{"remark": ["a", "x" * 50]}], short) == []                                # control: at the limit
    assert _check([{"remark": ["a", "x" * 100]}], short) == [
        (0, "REMARK_LENGTH", "remark takes an id of your map and a note of 1 to 50 characters")]
    assert T.OPTIONAL_STEP_ACTIONS["remark"][1] == T.REMARK_SHAPE.format(most=200) == P30_SHAPES["remark"]


def test_every_bad_mark_of_a_step_is_named_and_the_problem_reads_as_a_step_s():
    found = step_mark_problems(_map(), [{"mark_way": ["w1", "open"]}, {"localize": A}, {"mark_place": ["c", "seen"]},
                                        {"remark": ["zz", "x"]}, {"turn": 30}])
    assert [p.index for p in found] == [0, 2, 3]
    assert found[1] == MarkProblem(2, "NOT_AT_NODE",
                                   "mark_place is only for the node you last said you are at; you last said you are at a")
    assert found[2].line == 'actions[3]: your map has no node or way "zz"'
    assert step_mark_problems(_map(), "not a list") == () and step_mark_problems(_map(), [{"walk": 3}]) == ()


def test_the_check_changes_nothing_and_reads_a_localize_off_the_picture_as_not_made():
    m = _map()
    step_mark_problems(m, [{"localize": A}, {"mark_way": ["w1", "blocked"]}])
    assert m.entries == () and m.refusals == () and m.state.located is None
    assert _check([{"localize": [5000, 5]}, {"mark_way": ["w1", "blocked"]}]) == [
        (1, "NO_POSITION", "mark_way needs you to say where you are first (localize)")]


def test_a_remark_s_id_is_looked_up_as_a_node_first():
    base = _map().base
    assert mark_operation(base, "remark", ["a", "n"]) == ("remark", {"node": "a", "text": "n"})
    assert mark_operation(base, "remark", ["w1", "n"]) == ("remark", {"edge": "w1", "text": "n"})
    assert mark_operation(base, "remark", ["zz", "n"]) == ("remark", {"node": "zz", "text": "n"})
    assert mark_operation(base, "mark_place", ["a", "seen"]) == ("place_seen", {"node": "a", "seen": "confirmed"})
    assert mark_operation(base, "mark_place", ["a", "missing"]) == ("place_seen", {"node": "a", "seen": "missing"})
    assert mark_operation(base, "mark_way", ["w1", "impassable"]) == ("way", {"edge": "w1", "state": "impassable"})
    assert localize_operation([1, 2.5], PICTURE) == ("at", {"point": [1, 2.5], "picture": [1143, 1006]})
    with pytest.raises(ValueError, match="not a working-map action"):
        mark_operation(base, "localize", [1, 2])
    import json
    data = json.loads(_reading())                              # an id that is a node and a way (no cached reading has one)
    data["edges"].append({**data["edges"][0], "id": "c", "u": "a", "v": "d"})
    both = wm.make_base(json.dumps(data).encode(), None, PICTURE)
    assert mark_operation(both, "remark", ["c", "n"]) == ("remark", {"node": "c", "text": "n"})


# ----- the observe target "place" -------------------------------------------------------------------------------------

def test_place_answers_a_node_and_refuses_what_is_not_one():
    base = _map().base
    assert place_reply(base, {"id": "b"}) == (wt.place_answer(base, "b"), False)
    assert place_reply(base, {"id": "b"})[0] == "b | B | place\nNamed place Square: A square.\n"
    for value in ({"id": "x9"}, {"id": "w1"}):
        assert place_reply(base, value) == (f'your map has no node "{value["id"]}"', True)
    for value in ("b", {"node": "b"}, {"id": "b", "x": 1}, {"id": 3}, {"id": " "}, None, ["b"]):
        assert place_reply(base, value) == ('place takes a value {"id": "<node id>"}', True), value
