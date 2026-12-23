"""The working map's core (mapnav_toolkit.working_map): the base, the operations and their writers, the consistency
rule, the log and the state, candidates and routes over the state. Hand-checkable readings (working_map_fixtures),
all 49 cached readings, offline. Each refusal is asserted by its code and its reason, after a control that the same
instrument accepts."""
import dataclasses
import json
import math
import random

import pytest

from mapnav_toolkit import working_map as wm
from mapnav_toolkit.maps import MapTopology
from mapnav_toolkit.working_map import LogError, Position, WorkingMap, WorkingMapError

import working_map_fixtures as fx

W, H = fx.PICTURE


def start(base=None, rules=None):
    return WorkingMap.start(base or fx.plaza(), rules)


def step(m, writer, op, args, stop=0, ref="call:1"):
    """Apply and require it accepted (the control of every refusal below)."""
    out = m.apply(writer, op, args, stop=stop, ref=ref)
    assert out.accepted, out.refusal
    return out.map


def at(m, x, y, stop=0, ref="call:1"):
    return step(m, "agent", "at", {"point": [x, y], "picture": [W, H]}, stop, ref)


def refused(m, writer, op, args, stop=0, ref="call:1"):
    out = m.apply(writer, op, args, stop=stop, ref=ref)
    assert not out.accepted and out.entry is None
    return out


# ----- T1: the base -------------------------------------------------------------------------------------------------

def test_the_base_is_a_reading_named_by_its_sha256_and_picture_and_keeps_all_of_it():
    base = fx.plaza()
    assert base.identity == {"topology_sha256": fx.PLAZA_SHA256, "picture": [1600, 800]}
    assert base.pixel("cafe") == (400.0, 150.0) and base.metres("e2") == 25.0
    assert [p.name for p in base.tools.place_entries] == ["Café Müller", "Toilets", "Terrace, upper / east", "Toilets",
                                                          "Kiosk", "Island"]
    assert base.tools.places["Toilets"] == ("cafe", "terrace")
    assert base.topology.edges["e2"].status == "uncertain"                     # the reader's, as it gave it
    assert base.topology.map_notes["distortion_warnings"] == ("The stairs are drawn shorter than they are.",)
    # A cached reading: its identity is the sha256 of its topology.json, the entry's own record of it.
    key, sha = fx.REPEATING
    cached = fx.cached(key, sha)
    entry = json.loads((fx.MAP_PARSES / key / "entry.json").read_text())
    assert cached.topology_sha256 == entry["topology_sha256"] == sha
    assert len(cached.tools.place_entries) == len(json.loads((fx.MAP_PARSES / key / "topology.json").read_text())["places"])


def _floor(data):
    data["nodes"][2]["floor"] = "L1"


def _one_way(data):
    data["edges"][3]["directed"] = True


def _bad_node_id(data):
    data["nodes"][0]["id"] = "gate|west"
    data["edges"][0]["u"] = "gate|west"


def _bad_edge_id(data):
    data["edges"][0]["id"] = "e 1"


@pytest.mark.parametrize("change, code, reason", [
    (_floor, "BASE_FLOOR", "node 'cafe' has floor 'L1': a reading with floors (several levels) is not built"),
    (_one_way, "BASE_DIRECTED", "edge 'e4' is one-way: a reading with one-way edges is not built"),
    (_bad_node_id, "BASE_ID", "node id 'gate|west' holds a character other than A-Z, a-z, 0-9, '_', '.', '-'"),
    (_bad_edge_id, "BASE_ID", "edge id 'e 1' holds a character other than"),
])
def test_a_reading_the_base_does_not_build_is_refused_with_the_reason(change, code, reason):
    assert fx.plaza().topology.nodes["cafe"].floor is None                          # control
    with pytest.raises(WorkingMapError) as caught:
        fx.plaza(change)
    assert caught.value.code == code and reason in caught.value.reason


def test_the_fixture_reading_is_pinned_by_its_sha256():
    assert fx.PLAZA_SHA256 == "1421eef9c19eb3cd94900230763a96c657fc8f14a702cc8921e4b8811db863c1"


@pytest.mark.parametrize("sha, picture, code, reason", [
    ("ABC", (W, H), "BASE_IDENTITY", "64 lowercase hexadecimal digits, not 'ABC'"),
    ("A" * 64, (W, H), "BASE_IDENTITY", "64 lowercase hexadecimal digits"),
    ("f" * 64, (W, H), "BASE_IDENTITY",
     "the claimed topology_sha256 " + "f" * 64 + " is not the sha256 of the reading's bytes, " + fx.PLAZA_SHA256),
    (None, (W, 0), "BASE_PICTURE", "two whole numbers of pixels above 0"), (None, (True, H), "BASE_PICTURE", ""),
    (None, (1600.0, H), "BASE_PICTURE", ""), (None, (W, H, 3), "BASE_PICTURE", ""), (None, "1600x800", "BASE_PICTURE", "")])
def test_a_base_without_a_true_identity_or_picture_size_is_refused(sha, picture, code, reason):
    reading = fx.reading_bytes(fx.PLAZA)
    assert wm.make_base(reading, None, (W, H)).topology_sha256 == fx.PLAZA_SHA256                 # control: computed
    assert wm.make_base(reading, fx.PLAZA_SHA256, (W, H)).picture == (W, H)                       # control: a true claim
    with pytest.raises(WorkingMapError) as caught:
        wm.make_base(reading, sha, picture)
    assert caught.value.code == code and reason in caught.value.reason
    with pytest.raises(WorkingMapError, match="built from a reading's topology.json bytes, not from MapTopology"):
        wm.make_base(MapTopology.from_dict(fx.PLAZA), None, (W, H))
    with pytest.raises(WorkingMapError, match="a reading's topology.json is UTF-8 text"):
        wm.make_base(b"\xff{}", None, (W, H))


def test_the_identity_is_the_content_s_so_one_log_never_replays_on_another_reading():
    def moved(data):                                    # j1 drawn 40 px further east: another reading
        data["nodes"][1]["fx"] = 4.4 / 16
    other = fx.plaza(moved)
    assert other.topology_sha256 != fx.PLAZA_SHA256
    with pytest.raises(WorkingMapError) as caught:                  # the plaza's sha256 claimed for it is refused
        wm.make_base(fx.reading_bytes({**fx.PLAZA, "nodes": other.topology.topology_dict()["nodes"]}),
                     fx.PLAZA_SHA256, fx.PICTURE)
    assert caught.value.code == "BASE_IDENTITY" and "is not the sha256 of the reading's bytes" in caught.value.reason
    data = wm.log_bytes(at(start(), 385, 400))
    assert wm.read_log(fx.plaza(), data).state.located.position == Position(node="j1")          # control
    with pytest.raises(LogError) as caught:
        wm.read_log(other, data)
    assert caught.value.code == "LOG_OTHER_BASE"


def test_every_cached_reading_builds_a_base():
    keys = fx.every_cached_key()
    # the last five: the drawn texts of N02's final closure record (L0 and the silent levels L0s7 to L0s10; clean round)
    assert len(keys) == 130       # P1's seven updated plans (fw-60) and N02's silent map M0^- (L0s3, fw-64, derived); the
    # Phase-1 test areas' 17 (O112), mlD's L2-L4 (O113) and the six L3A readings (O114); the 90th: mlN02 L0B's reading
    # aeb8bb37 (604712bb: 24 place entries, 78 edges, all in metres); then the 30 drawn texts of the six study areas
    # (the drawn reader's version 2, L0 to L4 each, entered from two clean exports of 5f6a6705 that agreed byte for
    # byte: 239 place entries and 3273 edges, the command's own counts)
    # and the five derived texts of N02's old silent levels (L0s2, L0s4 to L0s7, fw-64), which no manifest names
    # since the clean round's closure record
    bases = [fx.cached(key) for key in keys]
    for key, base in zip(keys, bases):
        entry = json.loads((fx.MAP_PARSES / key / "entry.json").read_text())
        assert base.topology_sha256 == entry["topology_sha256"]
    # N02's five drawn texts of the final closure record: 9 place entries each, 210 + 199 + 202 + 201 + 187 edges
    assert sum(len(b.tools.place_entries) for b in bases) == 1287 + 239 + 45
    assert sum(len(b.topology.edges) for b in bases) == 4357 + 3273 + 999
    # thirty-seven readings' lengths are relative: one, I13's and BUDAPEST_1's L2, L3 and L4 of engine 1.8.0, whose maps
    # show no scale (O98, O99), the four building floors' numbered plans (M0, fw-56), ctr's silent plan (M_s, RQ3's
    # Stage A) and the seven updated plans (P1, fw-60), which show none either; the Phase-1 test areas' L2 to L4 (O112,
    # O113: T1, D, I24, I36) and the six test areas' L3A (O114), whose maps show none. Of the 30 drawn texts the 12 of
    # L0 and L1 give every edge in metres and the 18 of L2 to L4 give none (a text says only what its picture draws)
    # N02's five (L0 and its silent levels, each an L0 text) give every edge in metres
    assert [len(b.edges_without_metres) for b in bases].count(0) == 58 + 12 + 5


# ----- T2: positions ------------------------------------------------------------------------------------------------

@pytest.mark.parametrize("point, expected", [
    ((400, 400), Position(node="j1")),                          # on a node
    ((410, 405), Position(node="j1")),                          # 11.2 px away: within the 16 px radius
    ((400, 415), Position(node="j1")),                          # 15 px: within the radius
    ((250, 410), Position(edge="e1", fraction=0.5)),            # off the nodes, 10 px off e1, half way
    ((260, 400), Position(edge="e1", fraction=0.55)),           # 160 / 300 = 0.533 -> 0.55
    ((400, 417), Position(edge="e5", fraction=0.05)),           # 17 px: past the radius; 17 / 250 = 0.068 -> 0.05
    ((104, 420), Position(node="gate")),                        # 20.4 px off gate; 4 / 300 rounds to 0: the end's node
    ((300, 500), Position(edge="e1", fraction=0.65)),           # 100 px from e1 and from e5: the tie goes to e1
    ((50, 50), Position(node="gate")),                          # no projection falls inside any edge: nearest node
])
def test_a_point_is_located_by_the_stated_rule(point, expected):
    assert wm.locate(fx.plaza(), *point) == expected


def test_a_node_exactly_at_the_radius_is_that_node():
    base = fx.plaza(picture=(1024, 512))           # j1 at (256, 256): fractions and pixels exact in binary
    assert wm.nearest_node(base, 256, 272) == ("j1", 256.0)                      # exactly 16 px
    assert wm.locate(base, 256, 272) == Position(node="j1")
    assert wm.locate(base, 256, 273) == Position(edge="e5", fraction=0.1)       # control: 17 px, on e5 itself


def _far_map():
    """The reviewer's map: a leaf a - b, and far to the right a vertical edge c - d (1000 x 1000 picture)."""
    pos = {"a": (0.5, 0.5), "b": (0.6, 0.5), "c": (0.9, 0.1), "d": (0.9, 0.9)}
    data = {**fx.PLAZA, "places": [],
            "nodes": [{**fx.node(k, k.upper(), "junction", 0, 0), "fx": x, "fy": y} for k, (x, y) in pos.items()],
            "edges": [fx.edge("ab", "a", "b", 10), fx.edge("cd", "c", "d", 50), fx.edge("bc", "b", "c", 40)]}
    return wm.make_base(fx.reading_bytes(data), None, (1000, 1000))


def test_a_point_is_on_an_edge_only_when_the_edge_is_nearer_than_the_nearest_node():
    far = _far_map()
    assert wm.locate(far, 483, 500) == Position(node="a")          # 17 px from a; cd is 417 px away
    assert wm.locate(far, 100, 500) == Position(node="a")          # 400 px from a; cd is 800 px away
    assert wm.locate(far, 880, 500) == Position(edge="cd", fraction=0.5)          # control: cd 20 px, a 380 px


def _distance_to_edge(base, edge, x, y):
    e = base.topology.edges[edge]
    (ux, uy), (vx, vy) = base.pixel(e.u), base.pixel(e.v)
    t = ((x - ux) * (vx - ux) + (y - uy) * (vy - uy)) / ((vx - ux) ** 2 + (vy - uy) ** 2)
    return math.hypot(x - (ux + t * (vx - ux)), y - (uy + t * (vy - uy)))


def test_on_a_cached_reading_no_point_lands_on_an_edge_farther_than_its_nearest_node():
    key, sha = fx.REPEATING
    base = fx.cached(key, sha)
    on_edges = 0
    for x in range(0, base.picture[0] + 1, 16):
        for y in range(0, base.picture[1] + 1, 16):
            where = wm.locate(base, x, y)
            if where.edge is None:
                continue
            on_edges += 1
            assert _distance_to_edge(base, where.edge, x, y) < math.sqrt(wm.nearest_node(base, x, y)[1]), (x, y)
    assert on_edges > 1000                         # control: the rule still places many points on edges


def test_the_nearest_node_breaks_a_tie_by_node_id():
    base = fx.plaza()
    assert wm.nearest_node(base, 550, 400) == ("j1", 150.0 ** 2)               # j1 and stairs_top both 150 px
    assert wm.nearest_node(base, 551, 400)[0] == "stairs_top"                  # control: off the tie


def harness_rule(topology, picture, map_point):
    """mip_nav's trip.nearest_node, copied here word for word (the toolkit may not import a harness); the harness's
    own suite holds the core to the harness's function itself (test_working_map_position.py)."""
    width, height = picture
    fx_, fy_ = map_point
    return min(topology.nodes, key=lambda n: (((topology.nodes[n].fx - fx_) * width) ** 2
                                              + ((topology.nodes[n].fy - fy_) * height) ** 2, n))


def test_the_nearest_node_is_the_harness_s_rule_on_every_cached_reading():
    rng = random.Random(7)
    checked = 0
    for key in fx.every_cached_key():
        base = fx.cached(key)
        points = [(rng.uniform(0, base.picture[0]), rng.uniform(0, base.picture[1])) for _ in range(60)]
        points += [base.pixel(n) for n in list(base.topology.nodes)[:10]]
        for x, y in points:
            ours = wm.nearest_node(base, x, y)[0]
            assert ours == harness_rule(base.topology, base.picture, (float(x) / base.picture[0],
                                                                      float(y) / base.picture[1]))
            checked += 1
    assert checked == 130 * 70


# ----- T2: the operations, their writers and the consistency rule ----------------------------------------------------

def test_each_operation_has_one_writer_and_the_harness_never_writes_a_way():
    m = at(start(), 400, 400)
    step(m, "agent", "way", {"edge": "e1", "state": "blocked"})                           # control
    step(m, "harness", "tried", {"edge": "e1", "outcome": "through"})                     # control
    cases = [("harness", "way", {"edge": "e1", "state": "blocked"}, "way is written by the agent only, not by the harness"),
             ("harness", "at", {"node": "j1"}, "at is written by the agent only"),
             ("harness", "place_seen", {"node": "j1", "seen": "confirmed"}, "place_seen is written by the agent only"),
             ("harness", "remark", {"node": "j1", "text": "x"}, "remark is written by the agent only"),
             ("agent", "tried", {"edge": "e1", "outcome": "through"}, "tried is written by the harness only, not by the agent"),
             ("agent", "moved", {"turn_deg": 0, "walked_m": 1}, "moved is written by the harness only"),
             ("model", "at", {"node": "j1"}, "not by the model")]
    for writer, op, args, reason in cases:
        out = refused(m, writer, op, args)
        assert out.refusal.code == "WRITER" and reason in out.refusal.reason


def test_the_consistency_rule_ties_a_mark_to_the_stated_position():
    m = start()
    out = refused(m, "agent", "way", {"edge": "e1", "state": "blocked"})
    assert (out.refusal.code, out.refusal.reason) == ("NO_POSITION", "way needs a stated position first (an at)")
    assert refused(m, "agent", "place_seen", {"node": "j1", "seen": "missing"}).refusal.code == "NO_POSITION"
    m = at(m, 400, 400)                                             # at j1
    for edge in ("e1", "e2", "e3", "e5"):                           # an end of each
        step(m, "agent", "way", {"edge": edge, "state": "open"})
    step(m, "agent", "place_seen", {"node": "j1", "seen": "confirmed"})
    out = refused(m, "agent", "way", {"edge": "e4", "state": "blocked"})
    assert (out.refusal.code, out.refusal.reason) == (
        "NOT_AT_EDGE", "way on e4 needs the stated position on e4 or at one of its ends, stairs_top or terrace; it is j1")
    out = refused(m, "agent", "place_seen", {"node": "cafe", "seen": "missing"})
    assert (out.refusal.code, out.refusal.reason) == (
        "NOT_AT_NODE", "place_seen on cafe needs the stated position to be cafe; it is j1")
    on_e1 = at(m, 250, 410)                                         # on e1 at 0.5
    step(on_e1, "agent", "way", {"edge": "e1", "state": "blocked"})
    out = refused(on_e1, "agent", "way", {"edge": "e2", "state": "blocked"})
    assert out.refusal.reason.endswith("it is e1 at 0.5")
    assert refused(on_e1, "agent", "place_seen", {"node": "j1", "seen": "confirmed"}).refusal.code == "NOT_AT_NODE"
    # The latest at counts, in log order: an at and a mark in one step work in that order.
    both = at(at(m, 100, 400, stop=3), 900, 400, stop=3)
    step(both, "agent", "place_seen", {"node": "terrace", "seen": "missing"}, stop=3)
    assert refused(both, "agent", "place_seen", {"node": "gate", "seen": "confirmed"}, stop=3).refusal.code == "NOT_AT_NODE"


def test_the_docs_say_the_consistency_rule_is_not_verification():
    doc = " ".join(wm.__doc__.split())
    assert "The consistency rule** (it is not verification)" in doc
    assert "An agent can always satisfy the rule by stating a position first" in doc
    assert "it does not prove the agent was there" in doc


@pytest.mark.parametrize("writer, op, args, code, reason", [
    ("agent", "teleport", {}, "UNKNOWN_OP", "'teleport' is not an operation of the working map"),
    ("agent", "at", {"point": [1, 2]}, "ARGS", "at takes {picture, point} or {node}, not ['point']"),
    ("agent", "at", {"node": "j1", "extra": 1}, "ARGS", "not ['extra', 'node']"),
    ("agent", "at", ["j1"], "ARGS", "not list"),
    ("agent", "at", {"node": "nowhere"}, "UNKNOWN_NODE", "the reading has no node 'nowhere'"),
    ("agent", "at", {"point": [1, float("nan")], "picture": [W, H]}, "BAD_VALUE", "two finite numbers of pixels"),
    ("agent", "at", {"point": [True, 2], "picture": [W, H]}, "BAD_VALUE", "two finite numbers of pixels"),
    ("agent", "at", {"point": (1, 2), "picture": [W, H]}, "BAD_VALUE", "point is [x, y]"),
    ("agent", "at", {"point": [1, 2], "picture": [800, 400]}, "PICTURE",
     "the point is given on a 800 x 400 picture; this working map's picture is 1600 x 800"),
    ("agent", "at", {"point": [1, 2], "picture": [True, H]}, "BAD_VALUE", "picture is [width, height]"),
    ("agent", "at", {"point": [1600.5, 2], "picture": [W, H]}, "OUTSIDE",
     "the point [1600.5, 2] is outside the 1600 x 800 picture"),
    ("agent", "at", {"point": [-1, 2], "picture": [W, H]}, "OUTSIDE", "outside"),
    ("agent", "way", {"edge": "e1", "state": "closed"}, "BAD_VALUE",
     "state is one of open, blocked, impassable, not 'closed'"),
    ("agent", "way", {"edge": "e9", "state": "open"}, "UNKNOWN_EDGE", "the reading has no edge 'e9'"),
    ("agent", "place_seen", {"node": "j1", "seen": "maybe"}, "BAD_VALUE", "seen is one of confirmed, missing"),
    ("agent", "remark", {"node": "j1", "text": "x" * 201}, "REMARK_LENGTH", "a remark is 1 to 200 characters, not 201"),
    ("agent", "remark", {"node": "j1", "text": ""}, "REMARK_LENGTH", "not 0"),
    ("agent", "remark", {"node": "j1", "text": "   "}, "BAD_VALUE", "a remark's text is more than spaces"),
    ("agent", "remark", {"edge": "e1", "text": 5}, "BAD_VALUE", "a remark's text is a text, not int"),
    ("agent", "remark", {"node": "j1", "edge": "e1", "text": "x"}, "ARGS", "remark takes {node, text} or {edge, text}"),
    ("agent", "remark", {"node": "j1", "text": "bad \ud800"}, "BAD_VALUE", "surrogates not allowed"),
    ("harness", "tried", {"edge": "e1", "outcome": "stopped"}, "BAD_VALUE", "a stopped try gives walked_m"),
    ("harness", "tried", {"edge": "e1"}, "ARGS", "tried takes {edge, outcome} or {edge, outcome, walked_m}"),
    ("harness", "tried", {"edge": "e1", "outcome": "through", "walked_m": 3}, "BAD_VALUE",
     "a stopped try gives walked_m, and only a stopped try"),
    ("harness", "tried", {"edge": "e1", "outcome": "stopped", "walked_m": -1}, "BAD_VALUE",
     "walked_m is a number of metres of at least 0, not -1"),
    ("harness", "tried", {"edge": "e1", "outcome": "fell"}, "BAD_VALUE", "outcome is one of through, stopped"),
    ("harness", "moved", {"turn_deg": float("inf"), "walked_m": 1}, "BAD_VALUE", "turn_deg is a finite number"),
    ("harness", "moved", {"turn_deg": 0, "walked_m": "3"}, "BAD_VALUE", "walked_m is a number of metres"),
])
def test_an_operation_s_bad_value_is_refused_with_its_reason(writer, op, args, code, reason):
    m = at(start(), 400, 400)
    step(m, "agent", "remark", {"node": "j1", "text": "x" * 200})                          # control: the bound itself
    step(m, "harness", "tried", {"edge": "e1", "outcome": "stopped", "walked_m": 0})       # control
    out = refused(m, writer, op, args)
    assert out.refusal.code == code and reason in out.refusal.reason, out.refusal


def test_the_stop_index_and_the_call_reference_are_required_and_the_stop_never_goes_back():
    m = at(start(), 400, 400, stop=4, ref="call:7")
    step(m, "agent", "at", {"node": "j1"}, stop=4, ref="call:8")                            # control: same stop
    for stop, reason in ((3, "the stop index is a whole number of at least 4, not 3"), (True, "not True"),
                         (4.0, "not 4.0"), (-1, "not -1")):
        out = refused(m, "agent", "at", {"node": "j1"}, stop=stop)
        assert out.refusal.code == "STOP" and reason in out.refusal.reason
    for ref in ("call:0", "event:0", "call:12", "event:907"):                                    # control
        step(m, "agent", "at", {"node": "j1"}, stop=5, ref=ref)
        step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 1}, stop=5, ref=ref)
    for ref in ("", None, 3, " ", "call-1", "call:", "call:01", "call:-1", "call:1 ", " call:1", "call:1\n",
                "tool:1", "CALL:1", "call:1.0", "call:\u0661", "event:x"):
        for writer, op, args in (("agent", "at", {"node": "j1"}), ("harness", "moved", {"turn_deg": 0, "walked_m": 1})):
            out = refused(m, writer, op, args, stop=5, ref=ref)
            assert out.refusal.code == "REF" and out.refusal.reason == (
                "every entry names the tool call or the event of the run it follows from, as call:<n> or event:<n> "
                f"(n a whole number from 0), not {ref!r}")


def test_a_refused_operation_changes_nothing_and_is_kept_with_its_code_and_reason():
    m = at(start(), 400, 400, ref="call:1")
    before_log, before_state = wm.log_bytes(m), wm.state_bytes(m.state)
    out = refused(m, "agent", "way", {"edge": "e4", "state": "blocked"}, stop=2, ref="call:2")
    assert wm.log_bytes(out.map) == before_log and wm.state_bytes(out.map.state) == before_state
    assert out.map.entries == m.entries and len(out.map.refusals) == 1
    assert wm.refusals_bytes(out.map).decode().splitlines()[1] == json.dumps(
        {"after_seq": 1, "args": {"edge": "e4", "state": "blocked"}, "code": "NOT_AT_EDGE",
         "op": "way", "reason": "way on e4 needs the stated position on e4 or at one of its ends, stairs_top or "
         "terrace; it is j1", "ref": "call:2", "stop": 2, "writer": "agent"}, sort_keys=True, separators=(",", ":"))
    odd = refused(m, "agent", "at", {"point": (1, float("nan")), "picture": [W, H]}).map
    line = json.loads(wm.refusals_bytes(odd).decode().splitlines()[1])
    assert line["code"] == "BAD_VALUE" and line["args"] == {"not_json": "{'point': (1, nan), 'picture': [1600, 800]}"}


def test_a_declared_arrival_is_an_at_on_its_node():
    out = wm.declared_arrival(start(), "terrace", stop=9, ref="call:9")
    assert out.entry.to_json() == {"seq": 1, "stop": 9, "ref": "call:9", "writer": "agent", "op": "at",
                                   "args": {"node": "terrace"}}
    assert out.state.located.position == Position(node="terrace")
    assert wm.declared_arrival(start(), "nowhere", stop=9, ref="call:0").refusal.code == "UNKNOWN_NODE"


# ----- T3: the log and the state ------------------------------------------------------------------------------------

def _story(base=None, rules=None):
    m = at(start(base, rules), 400, 400, stop=1, ref="call:1")                # j1
    m = step(m, "agent", "way", {"edge": "e3", "state": "blocked"}, 1, "call:1")
    m = step(m, "agent", "remark", {"edge": "e3", "text": "Grille fermée — «closed»"}, 1, "call:1")
    m = step(m, "harness", "tried", {"edge": "e3", "outcome": "stopped", "walked_m": 3.25}, 2, "call:2")
    m = step(m, "harness", "moved", {"turn_deg": -90, "walked_m": 25.0}, 2, "call:2")
    m = step(m, "agent", "at", {"point": [403, 152.5], "picture": [W, H]}, 3, "call:3")   # cafe
    m = step(m, "agent", "place_seen", {"node": "cafe", "seen": "missing"}, 3, "call:3")
    return m


RULES_JSON = ('{"bend_deg":60.0,"candidate_tolerance":0.5,"fraction_step":"0.05","max_candidates":8,"node_radius_px":16,'
              '"remark_max_chars":200,"straight_turn_deg":30.0,"turn_rule":false,"version":1}')
STORY_LOG = (
    '{"picture":[1600,800],"rules":' + RULES_JSON + ',"schema":"mapnav.working_map_log/2","topology_sha256":"'
    + fx.PLAZA_SHA256 + '"}\n'
    '{"args":{"picture":[1600,800],"point":[400,400]},"op":"at","ref":"call:1","seq":1,"stop":1,"writer":"agent"}\n'
    '{"args":{"edge":"e3","state":"blocked"},"op":"way","ref":"call:1","seq":2,"stop":1,"writer":"agent"}\n'
    '{"args":{"edge":"e3","text":"Grille fermée — «closed»"},"op":"remark","ref":"call:1","seq":3,"stop":1,'
    '"writer":"agent"}\n'
    '{"args":{"edge":"e3","outcome":"stopped","walked_m":3.25},"op":"tried","ref":"call:2","seq":4,"stop":2,'
    '"writer":"harness"}\n'
    '{"args":{"turn_deg":-90,"walked_m":25.0},"op":"moved","ref":"call:2","seq":5,"stop":2,"writer":"harness"}\n'
    '{"args":{"picture":[1600,800],"point":[403,152.5]},"op":"at","ref":"call:3","seq":6,"stop":3,"writer":"agent"}\n'
    '{"args":{"node":"cafe","seen":"missing"},"op":"place_seen","ref":"call:3","seq":7,"stop":3,"writer":"agent"}\n')


# The story's log and state as written under rules version 1 (before W2b), pinned to the byte: a log of version 1 is
# still written, read back and replayed as it was (test_a_log_of_rules_version_1_replays_as_it_did, below).
RULES_1 = dataclasses.replace(wm.default_rules(), version=1)


def test_the_log_is_canonical_json_lines_pinned_to_the_byte():
    data = wm.log_bytes(_story(rules=RULES_1))
    assert data == STORY_LOG.encode("utf-8")
    assert "fermée".encode("utf-8") in data and b"\\u" not in data           # UTF-8 as it is, no escapes
    assert data.endswith(b"\n") and b"\r" not in data


def test_the_state_is_pinned_and_names_each_value_s_entry():
    state = _story(rules=RULES_1).state
    assert state.to_json() == {
        "schema": "mapnav.working_map_state/2", "base": {"topology_sha256": fx.PLAZA_SHA256, "picture": [1600, 800]},
        "rules": json.loads(RULES_JSON),
        "last_seq": 7, "last_stop": 3, "position": {"node": "cafe", "seq": 6, "stop": 3},
        "visited": [{"node": "j1", "seq": 1}, {"node": "cafe", "seq": 6}],
        "ways": {"e3": {"target": "e3", "op": "way", "value": "blocked", "seq": 2, "stop": 1, "ref": "call:1",
                        "position": {"node": "j1"}}},
        "places_seen": {"cafe": {"target": "cafe", "op": "place_seen", "value": "missing", "seq": 7, "stop": 3,
                                 "ref": "call:3", "position": {"node": "cafe"}}},
        "remarks": {"edge:e3": {"text": "Grille fermée — «closed»", "seq": 3}},
        "tried": {"e3": {"outcome": "stopped", "walked_m": 3.3, "seq": 4}},       # 3.25 m: half up to 3.3
        "moves": [], "candidates": {"items": [{"node": "cafe", "distance_m": 0.0}], "walked_m": 0.0, "moves": 0,
                                    "since_seq": 6, "more": 0, "reason": None},
        "frontier": ["gate", "kiosk", "stairs_top"], "banned_edges": ["e3"]}
    assert [m.to_json()["position"] for m in wm.marks(state)] == [{"node": "j1"}, {"node": "cafe"}]


@pytest.mark.parametrize("value, step_text, expected", [
    (0.125, "0.05", 0.15), (0.375, "0.05", 0.4), (0.1249, "0.05", 0.1), (2.5, "1", 3.0), (-2.5, "1", -3.0),
    (3.25, "0.1", 3.3), (0.35, "0.05", 0.35), (1e-9, "0.1", 0.0), (100.5, "1", 101.0)])
def test_numbers_round_half_away_from_zero_on_their_decimal_text(value, step_text, expected):
    assert wm.round_half_up(value, step_text) == expected
    assert round(2.5) == 2 and round(0.125, 2) == 0.12             # what Python's round would have given instead


def test_number_text_has_no_exponent_and_no_negative_zero():
    assert [wm.number_text(v) for v in (0.35, 30.0, 1e-07, -0.0, 120.0, 0.1 + 0.2)] == [
        "0.35", "30", "0.0000001", "0", "120", "0.30000000000000004"]


def _random_log(seed, length=40):
    """A seeded random run of operations, refusals among them (every one drawn through WorkingMap.apply)."""
    rng = random.Random(seed)
    base = fx.plaza()
    m = start(base)
    nodes, edges = sorted(base.topology.nodes), sorted(base.topology.edges)
    stop = 0
    for _ in range(length):
        stop += rng.random() < 0.3
        kind = rng.choice(["at", "at_node", "way", "seen", "remark", "tried", "moved", "bad"])
        if kind == "at":
            m = m.apply("agent", "at", {"point": [round(rng.uniform(0, W), 1), rng.randint(0, H)], "picture": [W, H]},
                        stop=stop, ref=f"call:{stop}").map
        elif kind == "at_node":
            m = m.apply("agent", "at", {"node": rng.choice(nodes)}, stop=stop, ref=f"call:{stop}").map
        elif kind == "way":
            m = m.apply("agent", "way", {"edge": rng.choice(edges), "state": rng.choice(wm.WAY_STATES)},
                        stop=stop, ref=f"call:{stop}").map
        elif kind == "seen":
            m = m.apply("agent", "place_seen", {"node": rng.choice(nodes), "seen": rng.choice(wm.SEEN)},
                        stop=stop, ref=f"call:{stop}").map
        elif kind == "remark":
            m = m.apply("agent", "remark", {"node": rng.choice(nodes), "text": rng.choice(["ok", "fermé", "x|y"])},
                        stop=stop, ref=f"call:{stop}").map
        elif kind == "tried":
            m = m.apply("harness", "tried", {"edge": rng.choice(edges), "outcome": "stopped",
                                             "walked_m": round(rng.uniform(0, 9), 2)}, stop=stop, ref=f"event:{stop}").map
        elif kind == "moved":
            m = m.apply("harness", "moved", {"turn_deg": rng.choice([0, 10, -45, 90]),
                                             "walked_m": round(rng.uniform(0, 40), 1)}, stop=stop, ref=f"event:{stop}").map
        else:
            m = m.apply("agent", "way", {"edge": "e1", "state": "gone"}, stop=stop, ref="call:0").map
    return base, m


@pytest.mark.parametrize("seed", range(12))
def test_replay_gives_the_same_bytes_and_a_prefix_then_its_suffix_gives_the_whole(seed):
    base, m = _random_log(seed)
    assert len(m.entries) >= 15 and m.refusals                                         # a real mix
    assert wm.state_bytes(wm.replay(base, m.entries)) == wm.state_bytes(m.state)
    again = wm.read_log(base, wm.log_bytes(m))
    assert wm.log_bytes(again) == wm.log_bytes(m) and wm.state_bytes(again.state) == wm.state_bytes(m.state)
    cut = random.Random(seed).randrange(len(m.entries))
    prefix = wm.read_log(base, wm.log_bytes(WorkingMap(base, m.entries[:cut], (), wm.replay(base, m.entries[:cut]))))
    for entry in m.entries[cut:]:
        prefix = step(prefix, entry.writer, entry.op, entry.args, entry.stop, entry.ref)
    assert wm.log_bytes(prefix) == wm.log_bytes(m) and wm.state_bytes(prefix.state) == wm.state_bytes(m.state)


def test_a_log_of_another_base_is_refused():
    m = _story()
    data = wm.log_bytes(m)
    assert wm.read_log(fx.plaza(), data).entries == m.entries                         # control
    other_picture = fx.plaza(picture=(1600, 801))
    with pytest.raises(LogError) as caught:
        wm.read_log(other_picture, data)
    assert caught.value.code == "LOG_OTHER_BASE" and caught.value.index == 0
    assert "'picture': [1600, 800]" in caught.value.reason and "'picture': [1600, 801]" in caught.value.reason
    other_reading = fx.plaza(lambda d: d["nodes"][1].update(label="Crossroads (another reading)"))
    with pytest.raises(LogError, match="the log is of the base") as caught:
        wm.read_log(other_reading, data)
    assert caught.value.code == "LOG_OTHER_BASE"


def test_a_log_replayed_under_other_rules_is_refused_naming_each_difference():
    m = _story()
    data = wm.log_bytes(m)
    assert wm.state_bytes(wm.read_log(fx.plaza(), data).state) == wm.state_bytes(m.state)         # control
    with pytest.raises(LogError) as caught:
        wm.read_log(fx.plaza(), data, wm.default_rules(node_radius_px=12, turn_rule=True))
    assert caught.value.code == "LOG_OTHER_RULES" and caught.value.index == 0
    assert caught.value.reason == ("the log was written under other rules: node_radius_px: 16 in the log, 12 here; "
                                   "turn_rule: False in the log, True here")
    turned = WorkingMap.start(fx.plaza(), wm.default_rules(turn_rule=True))
    assert json.loads(wm.log_bytes(turned).decode().splitlines()[0])["rules"]["turn_rule"] is True
    assert wm.read_log(fx.plaza(), wm.log_bytes(turned), wm.default_rules(turn_rule=True)).rules.turn_rule
    with pytest.raises(TypeError, match="no such rule: radius"):
        wm.default_rules(radius=3)


def test_a_header_picture_written_as_floats_is_refused_as_an_at_s_is():
    lines = STORY_LOG.split("\n")
    floats = [lines[0].replace('"picture":[1600,800]', '"picture":[1600.0,800.0]')] + lines[1:]
    with pytest.raises(LogError) as caught:
        wm.read_log(fx.plaza(), "\n".join(floats).encode())
    assert caught.value.code == "LOG_HEADER" and caught.value.reason == (
        "the header's picture is [width, height] in whole pixels, not [1600.0, 800.0]")


def test_a_huge_integer_is_refused_never_an_overflow():
    m = at(start(), 400, 400)
    step(m, "harness", "moved", {"turn_deg": 10 ** 300, "walked_m": 1})                          # control: a float holds it
    for writer, op, args, words in (
            ("harness", "moved", {"turn_deg": 10 ** 400, "walked_m": 1}, "turn_deg is a finite number"),
            ("harness", "moved", {"turn_deg": 0, "walked_m": 10 ** 400}, "walked_m is a number of metres"),
            ("harness", "tried", {"edge": "e1", "outcome": "stopped", "walked_m": 10 ** 400}, "walked_m is a number"),
            ("agent", "at", {"point": [10 ** 400, 1], "picture": [W, H]}, "two finite numbers of pixels")):
        out = refused(m, writer, op, args)
        assert out.refusal.code == "BAD_VALUE" and words in out.refusal.reason
        assert wm.refusals_bytes(out.map).count(b"\n") == 2
    huge = ('{"args":{"turn_deg":' + str(10 ** 400) + ',"walked_m":1},"op":"moved","ref":"call:1","seq":2,"stop":0,'
            '"writer":"harness"}\n')
    with pytest.raises(LogError) as caught:
        wm.read_log(fx.plaza(), wm.log_bytes(m) + huge.encode())
    assert caught.value.code == "BAD_VALUE" and caught.value.index == 2 and "turn_deg is a finite number" in caught.value.reason


def test_a_refusal_is_a_frozen_copy_and_is_written_even_when_its_text_is_not_utf8():
    m = at(start(), 400, 400)
    args = {"edge": "e4", "state": "blocked"}
    out = refused(m, "agent", "way", args)
    before = wm.refusals_bytes(out.map)
    args["state"] = "open"
    args["extra"] = [1, 2]
    assert wm.refusals_bytes(out.map) == before                                     # the caller's dict changed, not it
    bad = refused(m, "agent", "remark", {"node": "j1", "text": "fermé \udc80"})
    assert bad.refusal.code == "BAD_VALUE"
    line = wm.refusals_bytes(bad.map).decode("utf-8").splitlines()[1]
    assert json.loads(line)["args"] == {"node": "j1", "text": "fermé \\udc80"}       # escaped, never lost


def _lines(data):
    return data.decode("utf-8").splitlines()


def _join(lines):
    return ("\n".join(lines) + "\n").encode("utf-8")


@pytest.mark.parametrize("index, edit, code, reason", [
    (3, lambda row: {**row, "seq": 9}, "LOG_ENTRY", "entry 3 (line 4) is invalid: its sequence number is 9"),
    (2, lambda row: {**row, "writer": "harness"}, "WRITER", "entry 2 (line 3) is invalid: way is written by the agent"),
    (7, lambda row: {**row, "args": {"node": "kiosk", "seen": "missing"}}, "NOT_AT_NODE",
     "entry 7 (line 8) is invalid: place_seen on kiosk needs the stated position to be kiosk; it is cafe"),
    (5, lambda row: {**row, "stop": 0}, "STOP", "entry 5 (line 6) is invalid: the stop index is a whole number of at "
     "least 2, not 0"),
    (4, lambda row: {k: v for k, v in row.items() if k != "ref"}, "LOG_ENTRY", "entry 4 (line 5) is invalid: an entry is"),
    (1, lambda row: {**row, "args": {"point": [400, 400], "picture": [800, 400]}}, "PICTURE", "entry 1 (line 2)"),
])
def test_a_log_invalid_at_entry_i_is_refused_naming_i(index, edit, code, reason):
    lines = _lines(STORY_LOG.encode())
    assert wm.read_log(fx.plaza(), _join(lines)).state.last_seq == 7                   # control
    row = json.loads(lines[index])
    lines[index] = json.dumps(edit(row), sort_keys=True, separators=(",", ":"), ensure_ascii=False)
    with pytest.raises(LogError) as caught:
        wm.read_log(fx.plaza(), _join(lines))
    assert caught.value.index == index and caught.value.code == code and reason in caught.value.reason


def test_a_log_whose_bytes_are_not_canonical_lines_is_refused():
    lines = _lines(STORY_LOG.encode())
    spaced = lines[:2] + [lines[2].replace(",", ", ", 1)] + lines[3:]
    with pytest.raises(LogError, match=r"line 3 is not the canonical JSON of its value") as caught:
        wm.read_log(fx.plaza(), _join(spaced))
    assert caught.value.code == "LOG_NOT_CANONICAL" and caught.value.index == 2
    escaped = lines[:3] + [lines[3].replace("é", "\\u00e9")] + lines[4:]
    with pytest.raises(LogError, match="line 4 is not the canonical"):
        wm.read_log(fx.plaza(), _join(escaped))
    with pytest.raises(LogError, match="each ending in one") as caught:
        wm.read_log(fx.plaza(), _join(lines)[:-1])
    assert caught.value.code == "LOG_BYTES"
    with pytest.raises(LogError, match="each ending in one"):
        wm.read_log(fx.plaza(), _join(lines).replace(b"\n", b"\r\n"))
    with pytest.raises(LogError, match="not UTF-8"):
        wm.read_log(fx.plaza(), _join(lines) + b"\xff\n")
    with pytest.raises(LogError, match="line 1 is the log's header") as caught:
        wm.read_log(fx.plaza(), _join([lines[0].replace("working_map_log/2", "working_map_log/1")] + lines[1:]))
    assert caught.value.code == "LOG_HEADER"


def test_a_later_entry_supersedes_and_a_repeat_keeps_the_value_and_names_the_latest_entry():
    m = at(start(), 400, 400)
    m = step(m, "agent", "way", {"edge": "e1", "state": "blocked"})
    m = step(m, "agent", "way", {"edge": "e1", "state": "open"})
    assert m.state.ways["e1"].value == "open" and m.state.ways["e1"].seq == 3 and m.state.banned_edges == ()
    assert [e.args["state"] for e in m.entries if e.op == "way"] == ["blocked", "open"]          # the log keeps both
    before = m.state
    for op, args, read in (
            ("way", {"edge": "e1", "state": "open"}, lambda s: (s.ways["e1"].value, s.ways["e1"].seq)),
            ("place_seen", {"node": "j1", "seen": "confirmed"},
             lambda s: (s.places_seen["j1"].value, s.places_seen["j1"].seq)),
            ("remark", {"node": "j1", "text": "a bench"}, lambda s: s.remarks["node:j1"]),
            ("at", {"node": "j1"}, lambda s: (s.located.position, s.located.seq, dict(s.visited)))):
        m = step(m, "agent", op, args)
        first = read(m.state)
        m = step(m, "agent", op, args)                                                         # the same again
        second = read(m.state)
        assert m.entries[-1].seq == m.entries[-2].seq + 1 and m.entries[-1].args == m.entries[-2].args
        if op == "at":
            assert second[0] == first[0] and second[1] == m.state.last_seq and list(second[2]) == list(first[2])
            assert second[2]["j1"] == m.state.last_seq
        else:
            assert second[0] == first[0] and second[-1] == m.state.last_seq != first[-1]
    m = step(m, "harness", "tried", {"edge": "e1", "outcome": "through"})
    m = step(m, "harness", "tried", {"edge": "e1", "outcome": "through"})
    assert m.state.tried["e1"] == ("through", None, m.state.last_seq)
    assert before.ways["e1"].seq == 3                                                           # states are immutable


# ----- T4: candidates -----------------------------------------------------------------------------------------------

def _cands(m):
    return [(c.position.text(), c.distance_m) for c in m.state.candidates.items]


def test_with_no_move_the_candidate_is_the_stated_position():
    assert _cands(at(start(), 400, 400)) == [("j1", 0.0)]
    assert _cands(at(start(), 250, 410)) == [("e1 at 0.5", 0.0)]
    assert start().state.candidates.reason == "no position is stated yet" and not start().state.candidates.items


def test_candidates_lie_within_the_tolerance_of_the_walked_distance():
    m = at(start(), 400, 400)
    m = step(m, "harness", "moved", {"turn_deg": 135, "walked_m": 30})          # a turn before walking is free
    # From j1, 30 m: gate and stairs_top at 30, cafe and kiosk at 25 (within [15, 45]); terrace (50) is not.
    assert _cands(m) == [("gate", 30.0), ("stairs_top", 30.0), ("cafe", 25.0), ("kiosk", 25.0)]
    assert m.state.candidates.walked_m == 30.0 and m.state.candidates.since_seq == 1
    blocked = step(at(start(), 400, 400), "agent", "way", {"edge": "e3", "state": "impassable"})
    blocked = step(blocked, "harness", "moved", {"turn_deg": 0, "walked_m": 30})
    assert "stairs_top" not in dict(_cands(blocked))                            # over a banned way: not reachable


TURN_ON = wm.default_rules(turn_rule=True)


def test_the_turn_rule_is_off_by_default_so_a_straight_walk_keeps_every_way():
    assert wm.default_rules().turn_rule is False and start().state.rules.turn_rule is False
    m = at(start(), 100, 400)
    straight = step(step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 30}),
                    "harness", "moved", {"turn_deg": 20, "walked_m": 22})
    assert _cands(straight) == [("e2 at 0.9", 52.0), ("e3 at 0.75", 52.0), ("e5 at 0.9", 52.0), ("cafe", 55.0),
                                ("kiosk", 55.0), ("stairs_top", 60.0), ("j1", 30.0)]
    assert straight.state.candidates.reason is None


def test_with_the_turn_rule_on_a_straight_walk_drops_a_way_that_bends_and_a_turn_lifts_that():
    m = at(start(rules=TURN_ON), 100, 400)                                      # gate
    straight = step(step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 30}),
                    "harness", "moved", {"turn_deg": 20, "walked_m": 22})       # 52 m, a net turn of 20 deg
    # gate -> j1 -> stairs_top runs straight east; cafe and kiosk lie round a 90 degree bend at j1.
    assert _cands(straight) == [("e3 at 0.75", 52.0), ("stairs_top", 60.0), ("j1", 30.0)]
    # A turn before the first walk is free (the reading gives no heading): still a straight walk.
    turned_first = step(m, "harness", "moved", {"turn_deg": 90, "walked_m": 52})
    assert _cands(turned_first) == _cands(straight)
    turned = step(step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 30}),
                  "harness", "moved", {"turn_deg": 90, "walked_m": 22})
    assert _cands(turned) == [("e2 at 0.9", 52.0), ("e3 at 0.75", 52.0), ("e5 at 0.9", 52.0), ("cafe", 55.0),
                              ("kiosk", 55.0), ("stairs_top", 60.0), ("j1", 30.0)]
    # A turn of 40 degrees, past the 30-degree limit, also lifts it.
    forty = step(step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 30}),
                 "harness", "moved", {"turn_deg": 40, "walked_m": 22})
    assert _cands(forty) == _cands(turned)


def test_with_the_turn_rule_on_four_turns_of_25_degrees_are_a_turn_of_100():
    # An L: g -(10 m east)- j -(10 m north)- t, and j -(8 m east)- s straight on (the reviewer's map).
    pos = {"g": (0.1, 0.5), "j": (0.3, 0.5), "t": (0.3, 0.3), "s": (0.46, 0.5)}
    data = {**fx.PLAZA, "places": [],
            "nodes": [{**fx.node(k, k.upper(), "junction", 0, 0), "fx": x, "fy": y} for k, (x, y) in pos.items()],
            "edges": [fx.edge("gj", "g", "j", 10), fx.edge("jt", "j", "t", 10), fx.edge("js", "j", "s", 8)]}
    base = wm.make_base(fx.reading_bytes(data), None, (1000, 1000))
    m = step(WorkingMap.start(base, TURN_ON), "agent", "at", {"node": "g"})
    m = step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 10})
    small = m
    for _ in range(4):
        small = step(small, "harness", "moved", {"turn_deg": -25, "walked_m": 2.5})
    one = step(m, "harness", "moved", {"turn_deg": -100, "walked_m": 10})
    assert "t" in dict(_cands(one)) and _cands(small) == _cands(one)                   # the true position t is kept
    zigzag = step(step(m, "harness", "moved", {"turn_deg": 25, "walked_m": 5}), "harness", "moved",
                  {"turn_deg": -25, "walked_m": 5})                                    # net 0: straight
    assert "t" not in dict(_cands(zigzag)) and "s" in dict(_cands(zigzag))


def test_with_the_turn_rule_on_a_bend_between_60_and_75_degrees_is_dropped():
    def ramp(data):                     # a node 20 m on from stairs_top, its way bending 67 degrees left of east
        a = math.radians(90 - 67)
        x, y = 700 + 200 * math.sin(a), 400 - 200 * math.cos(a)
        data["nodes"].append({**fx.node("ramp_top", "Top of the ramp", "place", 0, 0), "fx": x / W, "fy": y / H})
        data["edges"].append(fx.edge("e7", "stairs_top", "ramp_top", 20))
    on = step(step(WorkingMap.start(fx.plaza(ramp), TURN_ON), "agent", "at", {"node": "gate"}),
              "harness", "moved", {"turn_deg": 0, "walked_m": 70})
    off = step(step(WorkingMap.start(fx.plaza(ramp)), "agent", "at", {"node": "gate"}),
               "harness", "moved", {"turn_deg": 0, "walked_m": 70})
    assert "e7 at 0.5" in dict(_cands(off)) and "e4 at 0.5" in dict(_cands(off))       # control
    assert "e7 at 0.5" not in dict(_cands(on)) and "e4 at 0.5" in dict(_cands(on))


def test_with_the_turn_rule_on_a_bend_of_exactly_the_limit_is_kept():
    rules = wm.default_rules(turn_rule=True, bend_deg=90.0)          # gate -> j1 -> cafe bends exactly 90 degrees
    m = step(step(WorkingMap.start(fx.plaza(), rules), "agent", "at", {"node": "gate"}),
             "harness", "moved", {"turn_deg": 0, "walked_m": 52})
    assert "e2 at 0.9" in dict(_cands(m))
    sharper = wm.default_rules(turn_rule=True, bend_deg=89.0)
    m = step(step(WorkingMap.start(fx.plaza(), sharper), "agent", "at", {"node": "gate"}),
             "harness", "moved", {"turn_deg": 0, "walked_m": 52})
    assert "e2 at 0.9" not in dict(_cands(m))                           # control


def test_with_the_turn_rule_on_it_never_empties_a_set_and_says_so():
    # Without the kiosk's door (e5), from cafe 60 m straight: every way past j1 bends 90 degrees, west or east.
    def no_door(data):
        data["edges"] = [e for e in data["edges"] if e["id"] != "e5"]
    base = fx.plaza(no_door)
    m = step(WorkingMap.start(base, TURN_ON), "agent", "at", {"node": "cafe"})
    m = step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 60})
    off = step(step(start(base), "agent", "at", {"node": "cafe"}), "harness", "moved", {"turn_deg": 0, "walked_m": 60})
    assert _cands(off) and m.state.candidates.items == off.state.candidates.items
    assert m.state.candidates.reason == "the turn rule was not applied: it would have left no candidate"
    assert off.state.candidates.reason is None


# ----- rules version 2: a number the step did not report -------------------------------------------------------------

UNKNOWN_DISTANCE = "a walk since the stated position did not report its metres, so the distance is unknown"


def test_moved_takes_null_and_after_an_unknown_distance_offers_no_candidates_with_the_reason():
    m = at(start(), 400, 400)                                                   # j1
    known = step(m, "harness", "moved", {"turn_deg": 135, "walked_m": 30})      # control: a reported walk
    assert _cands(known) and known.state.candidates.walked_m == 30.0
    unknown = step(known, "harness", "moved", {"turn_deg": 10, "walked_m": None}, ref="call:2")
    assert unknown.entries[-1].args == {"turn_deg": 10, "walked_m": None}          # logged as null, nothing made up
    found = unknown.state.candidates
    assert (found.items, found.walked_m, found.moves, found.since_seq, found.reason) == ((), None, 2, 1, UNKNOWN_DISTANCE)
    later = step(unknown, "harness", "moved", {"turn_deg": 0, "walked_m": 5})      # a later walk does not make it known
    assert later.state.candidates.reason == UNKNOWN_DISTANCE and not later.state.candidates.items
    again = at(later, 400, 400)                                                 # the next at starts the count again
    assert _cands(again) == [("j1", 0.0)] and again.state.candidates.walked_m == 0.0
    turn = step(m, "harness", "moved", {"turn_deg": None, "walked_m": 30})      # a turn not reported: the distance is known
    assert _cands(turn) == _cands(known) and turn.state.candidates.reason is None
    assert turn.state.to_json()["moves"] == [{"turn_deg": None, "walked_m": 30.0, "seq": 2}]
    both = step(m, "harness", "moved", {"turn_deg": None, "walked_m": None})
    assert both.state.candidates.reason == UNKNOWN_DISTANCE
    assert wm.read_log(fx.plaza(), wm.log_bytes(both)).state == both.state          # it replays


def test_with_the_turn_rule_on_a_turn_not_reported_after_walking_began_is_never_straight():
    m = at(start(rules=TURN_ON), 100, 400)                                      # gate
    straight = step(step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 30}),
                    "harness", "moved", {"turn_deg": 0, "walked_m": 22})       # control: the rule drops the bends
    assert _cands(straight) == [("e3 at 0.75", 52.0), ("stairs_top", 60.0), ("j1", 30.0)]
    unknown = step(step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 30}),
                   "harness", "moved", {"turn_deg": None, "walked_m": 22})
    assert _cands(unknown) == [("e2 at 0.9", 52.0), ("e3 at 0.75", 52.0), ("e5 at 0.9", 52.0), ("cafe", 55.0),
                               ("kiosk", 55.0), ("stairs_top", 60.0), ("j1", 30.0)]
    first = step(m, "harness", "moved", {"turn_deg": None, "walked_m": 52})       # before the first walk: free, as any turn
    assert _cands(first) == _cands(straight)


def test_rules_version_2_is_the_default_and_its_log_names_it():
    assert wm.RULES_VERSION == 2 and wm.default_rules().version == 2 and start().rules.version == 2
    header = json.loads(wm.log_bytes(_story()).decode().splitlines()[0])
    assert header["rules"] == {**json.loads(RULES_JSON), "version": 2}
    assert wm.log_bytes(_story()).split(b"\n", 1)[1] == STORY_LOG.encode().split(b"\n", 1)[1]     # the entries as before


def test_under_rules_version_1_a_null_is_refused_as_it_was():
    m = at(start(rules=RULES_1), 400, 400)
    for args, reason in (({"turn_deg": None, "walked_m": 3}, "turn_deg is a finite number of degrees, not None"),
                         ({"turn_deg": 0, "walked_m": None}, "walked_m is a number of metres of at least 0, not None")):
        out = refused(m, "harness", "moved", args)
        assert (out.refusal.code, out.refusal.reason) == ("BAD_VALUE", reason)
    out = refused(at(start(), 400, 400), "harness", "moved", {"turn_deg": "x", "walked_m": 3})      # version 2's words
    assert out.refusal.reason == "turn_deg is a finite number of degrees or null (not reported), not 'x'"
    out = refused(at(start(), 400, 400), "harness", "moved", {"turn_deg": 0, "walked_m": -1})
    assert out.refusal.reason == "walked_m is a number of metres of at least 0 or null (not reported), not -1"


def test_a_log_of_rules_version_1_replays_as_it_did():
    data = STORY_LOG.encode("utf-8")                                            # written under version 1 (pinned above)
    m = wm.read_log(fx.plaza(), data)
    assert m.rules.version == 1 and m.rules == RULES_1
    assert wm.log_bytes(m) == data                                              # read back, it writes the same bytes
    assert wm.state_bytes(m.state) == wm.state_bytes(_story(rules=RULES_1).state)
    assert m.apply("harness", "moved", {"turn_deg": 0, "walked_m": None}, stop=3, ref="call:3").refusal.code == "BAD_VALUE"
    header = json.loads(STORY_LOG.splitlines()[0])
    for version, differ in ((3, "version: 3 in the log, 2 here"), (0, "version: 0 in the log, 2 here"),
                            (True, "version: True in the log, 2 here")):
        lines = [json.dumps({**header, "rules": {**header["rules"], "version": version}}, sort_keys=True,
                            separators=(",", ":"), ensure_ascii=False)] + STORY_LOG.splitlines()[1:]
        with pytest.raises(LogError) as caught:
            wm.read_log(fx.plaza(), ("\n".join(lines) + "\n").encode())
        assert (caught.value.code, caught.value.reason) == ("LOG_OTHER_RULES", "the log was written under other rules: "
                                                            + differ), version
    newer = wm.log_bytes(_story())                                              # a version-2 log asked under version 1
    assert wm.read_log(fx.plaza(), newer).rules.version == 2                   # control: under its own version
    with pytest.raises(LogError) as caught:
        wm.read_log(fx.plaza(), newer, RULES_1)
    assert (caught.value.code, caught.value.reason) == ("LOG_OTHER_RULES", "the log was written under other rules: "
                                                        "version: 2 in the log, 1 here")
    with pytest.raises(LogError) as caught:                                    # version 1 and another rule: both named
        wm.read_log(fx.plaza(), data, wm.default_rules(node_radius_px=12))
    assert caught.value.reason == ("the log was written under other rules: node_radius_px: 16 in the log, 12 here; "
                                   "version: 1 in the log, 2 here")


def test_an_empty_set_always_carries_a_reason():
    m = step(step(start(), "agent", "at", {"node": "island"}), "harness", "moved", {"turn_deg": 0, "walked_m": 500})
    assert m.state.candidates.items == () and m.state.candidates.reason == "no position lies within 50% of the 500 m walked"


def test_from_a_point_on_an_edge_the_candidates_run_both_ways():
    m = at(start(), 250, 410)                                                   # e1 at 0.5: 15 m from each end
    m = step(m, "harness", "moved", {"turn_deg": 180, "walked_m": 10})
    assert _cands(m) == [("e1 at 0.15", 10.0), ("e1 at 0.85", 10.0), ("gate", 15.0), ("j1", 15.0)]


def test_candidates_are_bounded_and_say_how_many_more():
    m = WorkingMap.start(fx.star(leaves=12))
    m = step(m, "agent", "at", {"node": "hub"})
    m = step(m, "harness", "moved", {"turn_deg": 0, "walked_m": 10})
    found = m.state.candidates
    assert len(found.items) == wm.MAX_CANDIDATES == 8 and found.more == 4
    assert [c.position.node for c in found.items] == [f"leaf{k:02d}" for k in range(8)]
    small = step(step(WorkingMap.start(fx.star(leaves=5)), "agent", "at", {"node": "hub"}),
                 "harness", "moved", {"turn_deg": 0, "walked_m": 10})
    assert len(small.state.candidates.items) == 5 and small.state.candidates.more == 0     # control


def test_a_reading_whose_lengths_are_not_all_metres_gets_no_candidates_with_that_reason():
    def relative(data):
        data["edges"][5]["length"] = {"value": 0.1, "unit": "relative", "source": "estimated"}
    m = step(at(start(fx.plaza(relative)), 400, 400), "harness", "moved", {"turn_deg": 0, "walked_m": 30})
    found = m.state.candidates
    assert found.items == () and found.reason == "the reading's lengths are not all in metres (1 of its edges are not)"
    key, sha = fx.RELATIVE
    cached = WorkingMap.start(fx.cached(key, sha))
    cached = step(cached, "agent", "at", {"node": next(iter(cached.base.topology.nodes))})
    assert cached.state.candidates.reason == "the reading's lengths are not all in metres (59 of its edges are not)"


def test_the_candidates_docstring_states_its_limits():
    doc = " ".join(wm.candidates.__doc__.split())
    for words in ("includes sliding along obstacles", "a 20 m walk that moved 27 m along a wall, owner decision O73",
                  "drawn lengths", "is the owner's to set", "not all in metres gets no candidates",
                  "no stated position, none"):
        assert words in doc


# ----- T5: routes over the state ------------------------------------------------------------------------------------

def test_routes_skip_blocked_and_impassable_ways_and_say_which_ways_block():
    m = at(start(), 400, 400)
    free = wm.state_routes(m.base, m.state, "terrace")
    assert free.routes[0].edges == ("e3", "e4") and free.banned_edges == ()           # control
    blocked = step(m, "agent", "way", {"edge": "e3", "state": "blocked"})
    found = wm.state_routes(blocked.base, blocked.state, "terrace")
    assert found.routes == () and found.blocking == ("e3",) and found.connected and found.banned_edges == ("e3",)
    reopened = step(blocked, "agent", "way", {"edge": "e3", "state": "open"})
    assert wm.state_routes(reopened.base, reopened.state, "terrace").routes[0].edges == ("e3", "e4")
    island = wm.state_routes(m.base, m.state, "Island")
    assert island.routes == () and island.blocking == () and not island.connected
    with pytest.raises(WorkingMapError, match="the reading has no node and no place named 'Moon'") as caught:
        wm.state_routes(m.base, m.state, "Moon")
    assert caught.value.code == "ROUTE_UNKNOWN_GOAL"
    with pytest.raises(WorkingMapError) as caught:
        wm.state_routes(m.base, start().state, "terrace")
    assert caught.value.code == "ROUTE_NO_POSITION"


def test_a_route_from_a_point_on_an_edge_leaves_by_either_end_and_a_place_goes_to_every_entry():
    m = at(start(), 250, 410)                                                   # e1 at 0.5
    route = wm.state_routes(m.base, m.state, "Toilets")                        # cafe or terrace
    assert route.goal_nodes == ("cafe", "terrace")
    assert route.routes[0].nodes == ("j1", "cafe") and route.routes[0].hops == 1
    tools = m.base.tools
    assert route.routes[0].cost == pytest.approx(0.5 * tools.edge_cost["e1"] + tools.edge_cost["e2"])
    assert wm.state_routes(m.base, m.state, "gate").routes[0].nodes == ("gate",)


def test_an_open_mark_or_a_walked_through_try_does_not_lift_the_reader_s_penalty():
    m = at(start(), 400, 400)
    tools = m.base.tools
    drawn = math.hypot(0, 250)
    before = wm.state_routes(m.base, m.state, "cafe").routes[0].cost
    assert before == pytest.approx(drawn + tools.uncertainty_penalty * 250.0)          # median drawn edge: 250 px
    marked = step(step(m, "agent", "way", {"edge": "e2", "state": "open"}),
                  "harness", "tried", {"edge": "e2", "outcome": "through"})
    assert wm.state_routes(marked.base, marked.state, "cafe").routes[0].cost == before
    assert marked.base.topology.edges["e2"].status == "uncertain"


def test_the_docs_say_routes_in_a_main_row_are_not_decided():
    doc = " ".join(wm.__doc__.split())
    assert ("Offering routes to a model in a main row is not decided: the owner's ruling fw-22 makes routes an "
            "ablation only, and the package that offers them must ask the owner first.") in doc


# ----- T8: hooks for the next packages ------------------------------------------------------------------------------

def test_every_mark_is_listed_with_the_position_it_was_made_from():
    m = at(start(), 400, 400, stop=1, ref="call:1")
    m = step(m, "agent", "way", {"edge": "e3", "state": "blocked"}, 1, "call:1")
    m = at(m, 250, 410, stop=2, ref="call:2")
    m = step(m, "agent", "way", {"edge": "e1", "state": "open"}, 2, "call:2")
    m = step(m, "agent", "way", {"edge": "e1", "state": "impassable"}, 2, "call:2")
    assert [x.to_json() for x in wm.marks(m.state)] == [
        {"target": "e3", "op": "way", "value": "blocked", "seq": 2, "stop": 1, "ref": "call:1",
         "position": {"node": "j1"}},
        {"target": "e1", "op": "way", "value": "open", "seq": 4, "stop": 2, "ref": "call:2",
         "position": {"edge": "e1", "fraction": 0.5}},
        {"target": "e1", "op": "way", "value": "impassable", "seq": 5, "stop": 2, "ref": "call:2",
         "position": {"edge": "e1", "fraction": 0.5}}]


def test_the_core_reads_no_truth_store_or_profile():
    import mapnav_toolkit.working_map as core
    import mapnav_toolkit.working_map_text as text
    for module in (core, text):
        source = open(module.__file__, encoding="utf-8").read()
        assert "data/truth" not in source and "mapnav_eval" not in source and "mapnav_agent" not in source
