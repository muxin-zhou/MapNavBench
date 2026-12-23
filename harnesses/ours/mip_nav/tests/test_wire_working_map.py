"""The wire of a free list trip with the working map on (P30, W2b-2a; mip_nav's option ``working_map``): the requests the real pinned
Claude CLI sends MIP's scripted endpoint, caught by test_wire.py's relay and walked with its closed list, each step's snapshot held to
the trip's own log; and a free trip with the option off, whose records are held to the base's (5d75d2f) but for what A6 names. Its own
module, so that test_wire.py, a pin of what the option off sends, stays the base's byte for byte."""
import hashlib
import json

import pytest

from mip_nav import client_text as ct
from mip_nav.trip import seat_clients

from standin import needs_mip, run
from test_wire import ARRIVE, BUDGET_USD, HEADERS, MODEL, call, list_reading, of, parts_of
from wire_capture import Relay


# -- the working map in the loop (P30, working_map on), on area C L2's cached reading -----------------------------------------------------
# Points of the stand-in's 400 x 300 map picture, area C L2's reading at that size: on node lawn, half way along way l2 (lawn to
# sculptures), on node sculptures (mapnav_toolkit.working_map.locate places each so).
LAWN, ON_L2, SCULPTURES = [233, 221], [254, 224], [276, 226]
WORKING_MOVES = [["observe", {"target": "map"}],
                 ["step", {"actions": [{"localize": LAWN}]}],                                       # localize
                 ["step", {"actions": [{"walk": 1}]}],                                              # walk
                 ["step", {"actions": [{"localize": ON_L2}]}],                                      # localize on a way
                 ["step", {"actions": [{"mark_way": ["l2", "blocked"]}]}],                          # mark that way
                 ["step", {"actions": [{"localize": SCULPTURES}, {"mark_place": ["sculptures", "seen"]}]}],     # mark a node
                 ["step", {"actions": [{"remark": ["sculptures", "two dark columns"]}]}],          # keep a note
                 ["step", {"actions": [{"mark_place": ["lawn", "seen"]}]}],                         # a bad mark: refused whole
                 ["step", {"actions": [{"turn": 90}, {"walk": 1}]}],                                # a walk with a turn
                 ARRIVE]
WORKING_ACTIONS = ("localize", "mark_way", "mark_place", "remark", "declare_unreachable")


@pytest.fixture(scope="module")
def wire_working(tmp_path_factory):
    """A free list trip with working_map on, both switches on (the code's default since fw-35, patched so the test does not rest on it; a
    module's patch, undone after), its moves
    scripted one tool call a reply (MIP's scripted endpoint plays one tool use per reply: two step calls in one reply are not tested)."""
    import mapnav_agent.tools as T
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    needs_mip()
    folder = tmp_path_factory.mktemp("wire_working")
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
        patch.setattr(T, "WORKING_MAP_LOOP_WORDS_APPROVED", True)
        relay = Relay(folder / "wire")
        try:
            run(folder, executable=str(relay.cli(seat_clients()["mip:cc"])), moves=WORKING_MOVES,
                ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)), map_text="list", parse=list_reading(), working_map=True,
                step_actions=WORKING_ACTIONS)
        finally:
            relay.close()
    requests = relay.messages()
    return {"trip": folder / "trip", "requests": requests, "bodies": [request.json() for request in requests]}


def test_a_working_map_trip_s_requests_are_mip_nav_s_words_and_each_snapshot_is_its_log_replayed(wire_working):
    """Every request walked (no part on no list, the closed headers, mip_nav's words word for word against the trip's records); each step
    that ran ends with one more text part, after its result, which is map_now of the log replayed to that step and whose sha256 is the
    step's mip_nav.working_map row's; the refused step's result is its refusal with the actions[i]: prefix and no snapshot; the arrival
    gets none; the moved entries are the rows' metres as sent; the log replays to state.json, and result.json's working_map counts it."""
    from mapnav_toolkit.working_map import make_base, read_log, replay, state_bytes
    from mapnav_toolkit.working_map_text import map_now
    trip, bodies = wire_working["trip"], wire_working["bodies"]
    base = make_base(list_reading(), None, (400, 300))
    assert len(bodies) == len(WORKING_MOVES) + 1
    for index, (request, body) in enumerate(zip(wire_working["requests"], bodies), 1):
        assert of(parts_of(body), ct.UNKNOWN) == [], index
        names = {row.split(b":", 1)[0].strip().lower().decode() for row in request.head.split(b"\r\n")[1:]}
        assert names == HEADERS, index
    words = ct.trip_words(trip, MODEL)
    assert all(ct.words_problems(body, **words) == [] for body in bodies)
    step_text = next(t for t in bodies[0]["tools"] if t["name"] == ct.TOOL_PREFIX + "step")["description"]
    assert '{"mark_way": ["<way id>", "blocked"]}' in step_text and "then whether the episode is over, then your map's lines." in step_text
    log = (trip / "working_map" / "log.jsonl").read_bytes()
    entries = read_log(base, log).entries
    events = [json.loads(line) for line in (trip / "events.jsonl").read_text().splitlines()]
    steps = [e["seq"] for e in events if e["kind"] == "tool_call" and e["data"]["tool"] == "step"]
    map_rows = {e["cause"]: e["data"] for e in events if e["kind"] == "mip_nav.working_map"}
    last = bodies[-1]["messages"]
    texts = []
    for turn, (tool, args) in enumerate(WORKING_MOVES):
        blocks = last[3 + 2 * turn]["content"][0]["content"]
        texts.append([b["text"] for b in blocks if b["type"] == "text"])
        rendered = "\n\n".join("<image elided>" if b["type"] == "image" else b["text"] for b in blocks)
        assert rendered == call(trip, turn + 2, "prompt.txt")
    for number, seq in enumerate(steps, start=1):
        parts = texts[number]
        upto = [e for e in entries if int(e.ref.split(":")[1]) <= seq]
        if WORKING_MOVES[number] is ARRIVE:
            assert len(parts) == 1 and json.loads(parts[0])["episode_over"] is True
        elif number == 7:
            assert parts == ["actions[0]: mark_place is only for the node you last said you are at; you last said you are at sculptures"]
            assert map_rows[seq] == {"entries": [], "step_refusals": [{"index": 0, "code": "NOT_AT_NODE"}], "snapshot_sha256": None}
        else:
            assert len(parts) == 2 and parts[1] == map_now(replay(base, upto), base), number
            assert map_rows[seq]["snapshot_sha256"] == hashlib.sha256(parts[1].encode("utf-8")).hexdigest()
    assert texts[5][1].startswith("Your map now\nYou last said you are at: sculptures (Tall sculptures).\n")
    assert "Your marks: node sculptures seen; way l2 blocked." in texts[6][1] and "Your notes: sculptures: two dark columns." in texts[6][1]
    assert [(e.writer, e.op) for e in entries] == [("agent", "at"), ("harness", "moved"), ("agent", "at"), ("agent", "way"),
                                                    ("agent", "at"), ("agent", "place_seen"), ("agent", "remark"), ("harness", "moved")]
    shown = [row for part in (texts[2], texts[8]) for row in json.loads(part[0])["results"] if "walk" in row]
    turned = json.loads(texts[8][0])["results"][0]["turned_deg"]
    assert [e.args for e in entries if e.op == "moved"] == [{"turn_deg": 0, "walked_m": shown[0]["walked_m"]},
                                                            {"turn_deg": turned, "walked_m": shown[1]["walked_m"]}]
    assert (trip / "working_map" / "state.json").read_bytes() == state_bytes(replay(base, entries))
    result = json.loads((trip / "result.json").read_text())
    assert result["working_map"]["entries"] == {"agent": {"at": 3, "place_seen": 1, "remark": 1, "way": 1}, "harness": {"moved": 2}}
    assert result["working_map"]["step_refusals"] == {"NOT_AT_NODE": 1} and result["working_map"]["refusals"] == 0
    assert result["working_map"]["log_sha256"] == hashlib.sha256(log).hexdigest() and "close_errors" not in result["details"]
    assert result["client_text_pin"] == {"verdict": "pinned", "reasons": []} and result["termination"] == "declared_arrival"


# -- the option off: the records are the base's but for what moves (A6) -------------------------------------------------------------------
# A free trip with the option off, its script the fresh reviewer's (review2a, offtrips.py "moves": a localize, a turn and a walk, a
# mark_way the run does not offer, a localize off the picture, a turn and a walk of 2.25 m, the arrival), and what its records held at
# the base 5d75d2f (mip_nav 0.8.3), read from that run: its rows in order, each kind's data keys, every tool result's status, code and
# text's sha256, trip_start's data but for its version, prompt set and commit, trip_start's extras and result.json's keys.
OFF_MOVES = [["observe", {"target": "world"}],
             ["step", {"actions": [{"localize": [200, 150]}, {"turn": 30}, {"walk": 1}]}],
             ["step", {"actions": [{"mark_way": ["l2", "open"]}]}],
             ["step", {"actions": [{"localize": [5000, 1]}]}],
             ["step", {"actions": [{"turn": -45}, {"walk": 2.25}]}],
             ARRIVE]
BASE_ROWS = [('trip_start', ''), ('model_call', ''), ('tool_call', 'observe'), ('tool_call', 'look'), ('tool_result', 'look'), ('tool_result', 'observe'), ('model_call', ''), ('model_call', ''), ('tool_call', 'step'), ('localization', ''), ('tool_call', 'turn'), ('tool_result', 'turn'), ('tool_call', 'walk'), ('tool_result', 'walk'), ('tool_result', 'step'), ('model_call', ''), ('model_call', ''), ('tool_call', 'step'), ('tool_result', 'step'), ('model_call', ''), ('model_call', ''), ('tool_call', 'step'), ('tool_result', 'step'), ('model_call', ''), ('model_call', ''), ('tool_call', 'step'), ('tool_call', 'turn'), ('tool_result', 'turn'), ('tool_call', 'walk'), ('tool_result', 'walk'), ('tool_result', 'step'), ('model_call', ''), ('model_call', ''), ('tool_call', 'step'), ('tool_call', 'declare_arrival'), ('tool_result', 'declare_arrival'), ('tool_result', 'step'), ('model_call', ''), ('model_call', ''), ('model_call', ''), ('arrival_declared', ''), ('trip_end', '')]
BASE_KEYS = {'arrival_declared': ('details', 'evidence', 'node', 'termination'), 'localization': ('counted', 'facing', 'fallback', 'hypotheses', 'loc_index', 'map_point', 'node', 'source', 't_s', 'trigger'), 'model_call': ('attempt', 'call_index', 'channels', 'error', 'final', 'first_in_session', 'image_bytes', 'images', 'ok', 'reason', 'record', 'reply_sha256', 'session_image_bytes', 'session_index', 'text_sha256', 'usage'), 'tool_call': ('args', 'effect', 'round', 'rounds_left', 'tool'), 'tool_result': ('code', 'images', 'problems', 'status', 'text_chars', 'text_sha256', 'tool', 'truncated'), 'trip_end': ('declared_arrival', 'error', 'termination', 'usage_by_role', 'wall_s'), 'trip_start': ('config_sha256', 'git', 'harness', 'harness_version', 'prompt_set', 'roles', 'setting', 'step_actions', 'tools')}
BASE_RESULTS = [('look', 'ok', None, '84c1a7194dc196ec19d9621ce68f622ef7c027be27a8750c1b7cff8067415867'), ('observe', 'ok', None, 'ff59794b683775e46bdf6e1e8253bb8f60734df04b04f3e61486b02b1bcffc76'), ('turn', 'ok', None, '8a7ea6a4dc31adfeb156da17c5916ac6f898bf09694bd2eff6a41ca580b20a0e'), ('walk', 'ok', None, '6cfdb569fa26208c491adf6057994cc317183b7e5c1fc661b6d534144fb39c7c'), ('step', 'ok', None, '57e501704682c1b2bc2bfc648923d7a7eee59c138a03bd76b4f5e48b6919a9ae'), ('step', 'refused', 'bad_target', '51dd631c2a39b11eda4055ec859f2588d2be45d1255ac1f404d6504d8ea5e910'), ('step', 'refused', 'bad_target', '0a783ab0f853da75bba4635eed4c429201c8d6777578bb084623a39223840dd5'), ('turn', 'ok', None, '025a9212d32aa1fe296c69ae940e33a1f52e4264ba7ff94f232ff96ed82db7b0'), ('walk', 'ok', None, '893c73658026353c30085be890f7b9efae3543224cd7650dce753b64cdc3b1ef'), ('step', 'ok', None, 'a2fad44fedd027537bed4704d5bc13c07a88643c82fab4d880845210aef8aa9b'), ('declare_arrival', 'ok', None, '5d8264e084000e7efbdd7f25a45d8a0489a627d5215d09314ee3af8ccce8d436'), ('step', 'ok', None, '919d3a8de8734e33f4427a1ffa6bc6605c86606a13fa76a9add7d0dc86e5930a')]
BASE_TRIP_START = json.loads(r'''{"config_sha256": null, "harness": "mip_nav", "roles": {"navigator": {"backend": "claude", "effort": "xhigh", "model": "claude-opus-5-5"}}, "setting": "U", "step_actions": ["localize", "declare_unreachable"], "tools": [{"name": "observe", "role": "navigator", "spec_sha256": null, "text_sha256": null}, {"name": "step", "role": "navigator", "spec_sha256": null, "text_sha256": null}]}''')
BASE_START_X = ('arrival_m', 'budgets', 'cell', 'map', 'max_calls', 'robot_words', 'run_info', 'seat', 'tool_input', 'view_size')
BASE_RESULT_KEYS = ('arrival_m', 'budgets', 'calls', 'cell', 'client_text', 'client_text_pin', 'declared_arrival', 'details', 'localized', 'looks', 'map', 'map_sent', 'max_calls', 'robot_words', 'seat', 'seats', 'step_actions', 'termination', 'tool_calls', 'usage_by_role', 'usage_rows_stream_start', 'usage_source', 'view_size', 'walked_m', 'wall_s')


def test_with_the_option_off_a_trip_s_records_are_the_base_s_but_for_its_version_and_prompt_tree(tmp_path):
    """Nothing but what A6 names moves with the option off: the same rows in the same order (the model calls' rows by count) with the
    same keys, every tool result's
    words (their sha256) the base's, trip_start the base's but for harness_version (0.9.1: 0.8.5 the gates, fw-35, 0.8.6 the door words, O-a, 0.8.7 P31, 0.8.8 P31 G3, 0.8.9 the owned map's gate, fw-36, 0.8.10 the tracked position, P35, 0.8.11 its gate, fw-38, 0.8.12 the odometry line, T3, 0.8.13 its gate, fw-40, 0.8.14 go_to behind its closed gate, T5, 0.8.15 its gate, fw-42, 0.8.16 the approach aims again after a go-around, T7, 0.8.17 the measured arrival behind its closed gate, T8, 0.8.18 its gate, fw-45, 0.8.19 an accept that cannot block the trip's end, T10, 0.8.20 the map gap behind its closed gate, T12, 0.8.21 its gate, fw-47, 0.8.22 the trip rules behind their closed gate, T22, 0.9.0 the start and its route row, O105, 0.9.1 its arms behind their closed gate, Stage 2 Phase 0.5), prompt_set (step.py) and the commit, no
    working-map file, row or key. Control: trip_start's version and prompt set are the ones that moved."""
    from mapnav_agent.events import tree_sha256
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    from mip_nav.trip import MIP_CODE
    result, events, _ = run(tmp_path, moves=OFF_MOVES, ledger=Ledger(BudgetLimits(max_cost_usd=BUDGET_USD)),
                            step_actions=("localize", "declare_unreachable"))
    # the rows in order, but for where the model_call rows fall among them: when the recorder tells a call's start against the next
    # tool's rows is the endpoint's timing (the race the seat package's env takes apart, 5c091bb), not this package's
    rows = [(e["kind"], e["data"].get("tool") or "") for e in events]
    assert [r for r in rows if r[0] != "model_call"] == [r for r in BASE_ROWS if r[0] != "model_call"]
    assert rows.count(("model_call", "")) == BASE_ROWS.count(("model_call", ""))
    keys = {}
    for e in events:
        keys.setdefault(e["kind"], set()).update(e["data"])
    assert {kind: tuple(sorted(names)) for kind, names in sorted(keys.items())} == BASE_KEYS
    assert [(e["data"]["tool"], e["data"]["status"], e["data"]["code"], e["data"]["text_sha256"]) for e in events
            if e["kind"] == "tool_result"] == BASE_RESULTS
    (start,) = [e for e in events if e["kind"] == "trip_start"]
    assert {k: v for k, v in start["data"].items() if k not in ("git", "harness_version", "prompt_set")} == BASE_TRIP_START
    assert start["data"]["harness_version"] == "0.9.4" and start["data"]["prompt_set"]["sha256"] == tree_sha256(MIP_CODE)
    assert start["data"]["prompt_set"]["sha256"] != "c705321aed3b12e6592325fdf628ceef97286544aaeb56845c54aacb02304163"
    assert tuple(sorted(start["x"])) == BASE_START_X and tuple(sorted(result)) == BASE_RESULT_KEYS
    assert not (tmp_path / "trip" / "working_map").exists()

