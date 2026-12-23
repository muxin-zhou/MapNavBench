"""The wire of a free trip with the tracked position (P35, mip_nav's ``position=tracked``), with no patch: its gate as the code sets it
(``TRACKED_POSITION_WORDS_APPROVED``, on since the owner's yes for test rows, docs/DECISIONS.md fw-38; MIP's processes read no flag, the
trip hands them the words): the requests the real pinned Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay. One trip fixes,
walks and turns, keeps tracked, observes the marked map, is refused twice (no at; tracked with nothing tracked), fixes again far away
(the check's numbers in its line), says lost and declares arrival. Beside it an off trip of the same reading: every text the option
adds is in ``tracked_model_words`` and nothing else differs. A reading with a scale bar of 80 m over the image width on an 800 x 400
picture: 0.1 m a pixel."""
import base64
import copy
import hashlib
import io
import json

import pytest

from mip_nav import client_text as ct
from mip_nav.trip import seat_clients
from mip_nav.trip_position import EVENT_KIND, FIX_SOURCE, TRACKED_SOURCE

from graph_fixture import _fixtures
from standin import needs_mip, run
from test_wire import BUDGET_USD, MODEL, call
from wire_capture import Relay

SIZE = (800, 400)
TRACKED_MOVES = [
    ["observe", {"target": "map"}],                                                        # 0: nothing tracked: the plain map
    ["step", {"actions": [{"at": {"point": [200, 200], "facing": 90}}, {"walk": 1}]}],      # 1: a fix, a walk: (210, 200) facing 90
    ["step", {"actions": [{"at": "tracked"}, {"turn": 90}, {"walk": 1}]}],                  # 2: kept; right 90, 1 m: (210, 210), 180
    ["observe", {"target": "map"}],                                                        # 3: the marked map
    ["step", {"actions": [{"walk": 1}]}],                                                  # 4: refused: no at
    ["step", {"actions": [{"at": {"point": [700, 50], "facing": 0}}]}],                    # 5: a fix far away: the check
    ["step", {"actions": [{"at": "lost"}, {"turn": -45}]}],                                # 6: lost
    ["step", {"actions": [{"at": "tracked"}]}],                                            # 7: refused: nothing tracked
    ["step", {"actions": [{"at": "lost"}, {"declare_arrival": "here"}]}]]                  # 8: the end: no line
OFF_MOVES = [["observe", {"target": "map"}], ["step", {"actions": [{"localize": [200, 200]}, {"walk": 1}]}],
             ["step", {"actions": [{"declare_arrival": "here"}]}]]


def scaled_reading() -> bytes:
    """The core's YARD reading with a usable scale bar: 80 m over the image width."""
    maps, graphs = _fixtures()
    data = copy.deepcopy(graphs.YARD)
    data["map_notes"]["scale_bar"] = {"present": True, "text": "0 - 20 m", "units": "m", "meters_per_image_width": 80.0}
    return maps.reading_bytes(data)


def a_trip(folder, moves, **options):
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    relay = Relay(folder / "wire")
    try:
        result, events, _ = run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=moves,
                                ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), parse=scaled_reading(), map_size=SIZE,
                                **options)
    finally:
        relay.close()
    return {"trip": folder / "trip", "bodies": [r.json() for r in relay.messages()], "result": result, "events": events}


@pytest.fixture(scope="module")
def wire_tracked(tmp_path_factory):
    import mapnav_agent.tools as T
    needs_mip()
    assert T.TRACKED_POSITION_WORDS_APPROVED is True                        # the code's: on since fw-38; no patch below
    tracked = a_trip(tmp_path_factory.mktemp("wire_tracked"), TRACKED_MOVES, position="tracked",
                     step_actions=("at", "declare_unreachable"))
    off = a_trip(tmp_path_factory.mktemp("wire_tracked_off"), OFF_MOVES, step_actions=("localize", "declare_unreachable"))
    return {"tracked": tracked, "off": off}


def blocks_of(body, turn):
    return body["messages"][3 + 2 * turn]["content"][0]["content"]


def texts_of(body, turn):
    return [b["text"] for b in blocks_of(body, turn) if b["type"] == "text"]


def test_a_tracked_trip_s_lines_are_the_tracker_s_numbers_as_sent(wire_tracked):
    """Each step that ran ends with its line: the env's row's numbers rendered by tracked_line, its sha256 on the row, the hand-worked
    points within a pixel (the box world's walks are the controller's); the refused steps say their words and run nothing; the
    arrival gets no line."""
    import mapnav_agent.tools as T
    from mapnav_toolkit.tracked_position import FixCheck, Tracked
    got = wire_tracked["tracked"]
    last = got["bodies"][-1]
    assert got["result"]["termination"] == "declared_arrival" and len(got["bodies"]) == len(TRACKED_MOVES) + 1
    rows = [e["data"] for e in got["events"] if e["kind"] == EVENT_KIND and e["data"]["tool"] == "step"]
    assert [r["form"] for r in rows] == ["fix", "tracked", None, "fix", "lost", None, "lost"]
    sent = {1: texts_of(last, 1), 2: texts_of(last, 2), 5: texts_of(last, 5), 6: texts_of(last, 6)}
    for (turn, texts), row in zip(sent.items(), [rows[0], rows[1], rows[3], rows[4]]):
        assert len(texts) == 2 and hashlib.sha256(texts[1].encode()).hexdigest() == row["text_sha256"], turn
        tracked = None if row["tracked"] is None else Tracked(tuple(row["tracked"]["point"]), row["tracked"]["facing"],
                                                              row["tracked"]["walked_m"], row["tracked"]["inside"])
        check = None
        if row["check"] is not None:
            c = row["check"]
            check = FixCheck(Tracked(tuple(c["carried"]["point"]), c["carried"]["facing"], c["carried"]["walked_m"],
                                     c["carried"]["inside"]), c["distance_px"], c["distance_m"], c["facing_difference"], c["walked_m"])
        assert texts[1] == T.tracked_line(tracked, check, lost=row["form"] == "lost"), turn
    assert rows[0]["tracked"]["point"] == pytest.approx([210, 200], abs=1) and rows[0]["tracked"]["facing"] == pytest.approx(90)
    assert rows[1]["tracked"]["point"] == pytest.approx([210, 210], abs=1) and rows[1]["tracked"]["facing"] == pytest.approx(180)
    assert rows[3]["check"]["distance_px"] == pytest.approx(515.4, abs=1.5) and rows[3]["check"]["facing_difference"] == pytest.approx(180)
    assert sent[6][1] == T.TRACKED_LOST
    assert texts_of(last, 4) == ["actions[0]: " + T.AT_FIRST] and texts_of(last, 7) == ["actions[0]: " + T.AT_NONE]
    assert len(texts_of(last, 8)) == 1 and json.loads(texts_of(last, 8)[0])["episode_over"] is True
    result = got["result"]["tracked_position"]
    assert result["forms"] == {"fix": 2, "tracked": 1, "lost": 2} and result["refused_steps"] == 2 and result["steps"] == 9 - 2
    assert result["refused"] == {"at_none": 1, "no_at_first": 1} and result["lines"] == 4 and result["m_per_px"] == 0.1
    assert [f["point"] for f in result["fixes"]] == [[200.0, 200.0], [700.0, 50.0]] and result["fixes"][1]["check"] is not None


def test_a_fix_counts_as_a_localization_a_tracked_one_does_not_and_the_start_row_names_the_option(wire_tracked):
    got = wire_tracked["tracked"]
    located = [e["data"] for e in got["events"] if e["kind"] == "localization"]
    assert [(r["source"], r["counted"]) for r in located] == [(FIX_SOURCE, True), (TRACKED_SOURCE, False), (FIX_SOURCE, True)]
    assert located[0]["map_point"] == [0.25, 0.5] and located[2]["map_point"] == [0.875, 0.125]
    assert all(r["t_s"] is not None for r in located)
    (start,) = [e for e in got["events"] if e["kind"] == "trip_start"]
    assert start["data"]["step_actions"] == ["at", "declare_unreachable"] and start["x"]["position"] == "tracked"
    assert got["result"]["step_actions"] == ["at", "declare_unreachable"] and "localized" not in got["result"]
    (off_start,) = [e for e in wire_tracked["off"]["events"] if e["kind"] == "trip_start"]
    assert "position" not in off_start["x"] and "tracked_position" not in wire_tracked["off"]["result"]      # control


def test_observe_map_sends_the_marked_picture_and_it_differs_only_inside_the_mark(wire_tracked):
    """Turn 0 (nothing tracked) is the plain map as sent; turn 3 the marked one, the file kept under tracked_position/ with its
    sha256 on the call's row; decoded, the two differ only inside the mark's box (and the JPEG blocks at its edge). The
    runner's picture check verifies the marked map as the map."""
    from PIL import Image
    import numpy as np
    from mapnav_agent.pictures import position_box
    from mapnav_runner import picture_check
    got = wire_tracked["tracked"]
    last, trip = got["bodies"][-1], got["trip"]
    image = lambda turn: next(b for b in blocks_of(last, turn) if b["type"] == "image")["source"]["data"]
    plain, marked = base64.b64decode(image(0)), base64.b64decode(image(3))
    assert plain == (trip / "inputs" / "map.jpg").read_bytes() and marked != plain
    (kept,) = got["result"]["tracked_position"]["pictures"]
    assert (trip / kept["path"]).read_bytes() == marked and kept["sha256"] == hashlib.sha256(marked).hexdigest()
    (row,) = [e["data"] for e in got["events"] if e["kind"] == EVENT_KIND and e["data"]["tool"] == "observe"]
    assert row["picture"] == kept["path"] and row["picture_sha256"] == kept["sha256"]
    a = np.asarray(Image.open(io.BytesIO(plain)).convert("RGB"), dtype=int)
    b = np.asarray(Image.open(io.BytesIO(marked)).convert("RGB"), dtype=int)
    ys, xs = np.nonzero(np.abs(a - b).sum(axis=2))
    left, top, right, bottom = position_box(*kept["point"])
    block = 16 + 16           # a JPEG block of 16 pixels, and the chroma's smoothing into the next one
    assert xs.size and xs.min() >= left - block and xs.max() <= right + block
    assert ys.min() >= top - block and ys.max() <= bottom + block
    checked = picture_check.check(trip, trip / "no_truth.json", None, map_path=trip.parent / "map.png")
    rows = {r["file"]: r for r in checked["pictures"]}
    assert rows[kept["path"]]["kind"] == "map" and rows[kept["path"]]["position"] == [*kept["point"], kept["facing"]]
    assert rows["inputs/map.jpg"]["kind"] == "map"


NEVER = "(?!)"           # a pattern that matches nothing: what a text not in the list strips or matches


def test_every_text_the_option_adds_is_in_the_words_list_and_nothing_else_differs(wire_tracked):
    """Against the off trip of the same reading: the briefing is the same; observe's description is the off one's with
    TRACKED_OBSERVE after its map sentence; step's has the at's sentence in localize's place and the clause; every text of a step's
    result is the JSON result, a line made of the list's templates or a refusal in the list's words; the map turn's words are the off
    trip's. Every text is taken from the list itself (``tracked_model_words``), never from the module's constants, so a text the
    option sends and the list does not hold fails here. Control: the descriptions differ as they stand; a name the list does not
    hold matches nothing."""
    import re
    import mapnav_agent.tools as T
    tracked, off = wire_tracked["tracked"]["bodies"], wire_tracked["off"]["bodies"]
    listed = {name: text for name, text, _ in T.tracked_model_words()}

    def text(name):
        return listed.get(name)

    def rx(name, **slots):
        """The listed template ``name`` as a pattern, each {slot} a number; NEVER when the list does not hold it."""
        if name not in listed:
            return NEVER
        out = re.escape(listed[name])
        for slot in re.findall(r"\{(\w+)\}", listed[name]):
            out = out.replace(re.escape("{" + slot + "}"), r"-?[0-9]+(?:\.[0-9]+)?")
        return out
    assert rx("NOT_A_LISTED_NAME") == NEVER                                                           # control
    assert all(b["system"] == off[0]["system"] for b in tracked)
    tools = {t["name"]: t["description"] for t in tracked[0]["tools"]}
    off_tools = {t["name"]: t["description"] for t in off[0]["tools"]}
    observe, step = ct.TOOL_PREFIX + "observe", ct.TOOL_PREFIX + "step"
    assert tools[observe] != off_tools[observe] and tools[step] != off_tools[step]                  # control
    assert text("TRACKED_OBSERVE") and tools[observe].count(text("TRACKED_OBSERVE")) == 1
    assert tools[observe].replace(text("TRACKED_OBSERVE"), "") == off_tools[observe]
    at = T.picture_words(text("AT_SENTENCE") or NEVER, SIZE)
    localize = T.picture_words(T.OPTIONAL_STEP_ACTIONS["localize"][0], SIZE)                # the off trip's, approved before
    clause = text("TRACKED_STEP_CLAUSE") or NEVER
    assert tools[step].count(at) == 1 and tools[step].count(clause) == 1
    assert tools[step].replace(at, localize).replace(clause, "") == off_tools[step]
    refusals = {"actions[0]: " + listed[name] for name in ("AT_FIRST", "AT_NONE") if name in listed}
    line = ("(?:(?:" + rx("TRACKED_LINE") + "(?:" + rx("TRACKED_OUTSIDE") + ")?|" + rx("TRACKED_LINE_NO_SCALE") + ")"
            + "(?:" + rx("TRACKED_CHECK") + "|" + rx("TRACKED_CHECK_NO_SCALE") + ")?|" + rx("TRACKED_LOST") + ")")
    last = tracked[-1]
    for turn, (tool, _) in enumerate(TRACKED_MOVES):
        texts = texts_of(last, turn)
        if tool == "observe":
            assert [t for t in texts if not t.startswith("[")] == [t for t in texts_of(off[-1], 0) if not t.startswith("[")]
            continue
        first, *rest = texts
        assert first.startswith('{"ran"') or first in refusals, turn
        for sent in rest:
            assert re.fullmatch(line, sent), (turn, sent)
    assert any(re.search(rx("TRACKED_CHECK"), t) for turn in range(len(TRACKED_MOVES)) for t in texts_of(last, turn))   # control
    assert T.TRACKED_POSITION_WORDS_APPROVED is True                        # as the code sets it: the trip ran with no patch
