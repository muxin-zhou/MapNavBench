"""The ideal reader's rules on their own (src/ideal_reader/reader.py; README.md, "The rules"): the goal from the
request (G1, G2), the reading's graph and plan (R1-R3: a plan made anew, and the plan it keeps), the aim along the plan
(R4), the learnt scale (R5), the walk (R6), the arrival (R7), the detour (R8) and the stop when it gets no nearer
(R10). The made-up worlds of the kept plan are the two cycles of the revision of 19 Dec 2026 (README.md)."""
import math

import pytest

from ideal_reader.reader import (DETOUR_TURNS, INDOOR, NO_PROGRESS_LEGS, OUTDOOR, Reader, ReadingGraph, along,
                                 goal_nodes, lengths_for, name_key, place_on, way_left)

SIZE = (1000, 1000)


def reading(nodes, edges, places=()):
    return {"nodes": [{"id": k, "fx": x / SIZE[0], "fy": y / SIZE[1], **extra} for k, (x, y, *rest) in nodes.items()
                      for extra in [rest[0] if rest else {}]],
            "edges": [{"u": u, "v": v} for u, v in edges],
            "places": [{"name": n, "nodes": list(ns)} for n, ns in places]}


def test_g1_the_longest_place_name_in_the_request_wins_as_whole_words():
    r = reading({"a": (0, 0), "b": (10, 0), "c": (20, 0), "d": (30, 0)}, [],
                [("Cafe", ["a"]), ("Cafe Bar", ["b"]), ("Bar", ["c"]), ("cafeteria", ["d"])])
    assert goal_nodes(r, "Please go to the cafe bar.") == (["b"], "place")
    assert goal_nodes(r, "Go to the CAFE!") == (["a"], "place")
    assert goal_nodes(r, "Go to the cafeterias") == ([], "none")          # whole words only


def test_g1_every_place_of_the_winning_name_gives_its_nodes_once():
    r = reading({"a": (0, 0), "b": (10, 0), "c": (20, 0)}, [], [("Boat house", ["a", "b"]), ("boat-house", ["b", "c"])])
    assert goal_nodes(r, "Walk to the boat house") == (["a", "b", "c"], "place")


def test_g2_a_node_label_when_no_place_is_named_and_none_otherwise():
    r = reading({"a": (0, 0, {"label": "Fountain"}), "b": (10, 0, {"names": ["Old Well"]})}, [], [("Bank", [])])
    assert goal_nodes(r, "Go to the old well") == (["b"], "node")
    assert goal_nodes(r, "Go to the bank") == ([], "none")                 # a place with no node finds nothing
    assert name_key("  Café,  KILN ") == "café kiln"


def test_r0_the_lengths_follow_the_success_radius():
    assert lengths_for(1.0) is INDOOR and lengths_for(1.5) is INDOOR and lengths_for(3.0) is OUTDOOR


def test_r3_the_plan_is_the_shortest_way_on_the_reading_and_none_when_the_goal_is_cut_off():
    g = ReadingGraph(reading({"a": (0, 0), "b": (100, 0), "c": (100, 100), "d": (0, 100), "x": (500, 500)},
                             [("a", "b"), ("b", "c"), ("a", "d"), ("d", "c")]), SIZE)
    path = g.plan((10, 5), ["c"])
    assert path[0] == (10, 5) and path[1] == pytest.approx((10, 0)) and path[-1] == (100, 100)
    assert [tuple(q) for q in path[2:]] == [(100, 0), (100, 100)]         # via b: 90 + 100 px, not 10 + 100 + 100
    assert g.plan((10, 5), ["x"]) is None


def test_r3_its_place_on_the_plan_it_has_is_the_nearest_point_ahead_within_reach_and_never_behind():
    path = [(0, 0), (10, 0), (10, 10), (0, 10)]
    assert place_on(path, (4, 3), 100) == (pytest.approx((4, 0)), 0)
    assert place_on(path, (12, 6), 100) == (pytest.approx((10, 6)), 1)
    assert place_on(path, (-5, -5), 100) == ((0, 0), 0)                    # behind its start: the start
    assert place_on(path, (2, 9), 100) == (pytest.approx((2, 10)), 2)      # the plan comes back near: within reach
    assert place_on(path, (2, 8), 12) == (pytest.approx((2, 0)), 0)        # and out of reach: not jumped to
    assert place_on(path, (10, 9), 12) == (pytest.approx((10, 2)), 1)      # no farther along than the reach
    assert place_on(path, (5, 5), 100) == (pytest.approx((5, 0)), 0)       # as near twice: the earlier on the plan
    assert way_left((4, 3), [(4, 0), (10, 0), (10, 10)]) == pytest.approx(3 + 6 + 10)


def test_r4_it_aims_at_the_point_look_along_the_plan_or_at_the_plan_s_end():
    path = [(0, 0), (10, 0), (10, 10)]
    assert along(path, 5) == pytest.approx((5, 0))
    assert along(path, 13) == pytest.approx((10, 3))                       # round the corner
    assert along(path, 50) == (10, 10)                                     # shorter than that: its end
    assert along([(3, 3)], 5) == (3, 3)


def walk_line(reader, start, heading, steps, px_per_m=10.0):
    """Drive the reader along the map's x axis as a perfect body would, returning its answers."""
    x, y = start
    out, walked = [], None
    for _ in range(steps):
        act = reader.next(100 * x / SIZE[0], 100 * y / SIZE[1], heading, walked)
        out.append(act)
        if "walk" not in act:
            break
        heading = (heading + act["turn"]) % 360
        rad = math.radians(heading)
        x, y = x + act["walk"] * px_per_m * math.sin(rad), y - act["walk"] * px_per_m * math.cos(rad)
        walked = act["walk"]
    return out, (x, y)


def test_r5_r6_r7_it_learns_the_scale_walks_no_further_than_it_aims_and_stops_at_the_mark():
    g = ReadingGraph(reading({"a": (100, 500), "b": (400, 500)}, [("a", "b")]), SIZE)
    r = Reader(g, ["b"], OUTDOOR, 3.0)
    acts, end = walk_line(r, (100, 500), 90.0, 100)
    assert acts[0] == {"turn": 0.0, "walk": OUTDOOR.first_walk_m}          # R5: no scale before the first walk
    assert r.scale() == pytest.approx(10.0, rel=0.02)
    assert all(a["walk"] <= OUTDOOR.step_m for a in acts if "walk" in a)
    assert acts[-1] == {"arrive": "at the mark"} and math.dist(end, (400, 500)) <= 1.5


def test_r7_within_the_radius_and_stalled_it_declares_nearest_the_mark():
    g = ReadingGraph(reading({"a": (100, 500), "b": (400, 500)}, [("a", "b")]), SIZE)
    r = Reader(g, ["b"], OUTDOOR, 3.0)
    r.ppm = [10.0]                       # 10 px per metre: the mark 2 m off is within the 3 m radius
    assert "walk" in r.next(38.0, 50.0, 90.0, None)
    assert "walk" in r.next(38.0, 50.0, 90.0, 0.0)                         # blocked: no nearer (stall 1)
    assert r.next(38.0, 50.0, 90.0, 0.0) == {"arrive": "nearest the mark"}


def test_r8_blocked_walks_turn_the_aim_by_the_detour_turns_in_turn():
    g = ReadingGraph(reading({"a": (100, 500), "b": (900, 500)}, [("a", "b")]), SIZE)
    r = Reader(g, ["b"], OUTDOOR, 3.0)
    r.ppm = [10.0]
    first = r.next(20.0, 50.0, 90.0, None)
    assert first["turn"] == 0.0
    turns = [r.next(20.0, 50.0, 90.0, 0.0)["turn"] for _ in range(4)]     # nothing moves: every walk blocked
    assert turns == list(DETOUR_TURNS[:4]) and r.asked_m == OUTDOOR.detour_walk_m


PX_PER_M = 20.0     # the made-up maps of the pushed body: 20 px a metre, as the development building's exact map nearly


class PushedBody:
    """A point on the map picture (pixels, y down) among solid boxes (x0, x1, y0, y1), moved as the Isaac runs of 18
    and 19 Dec 2026 showed the point body to move: a walk goes as far as it was asked along the ground it finds; it
    slides along a face it meets 40 degrees or more off the face's normal; nearer the normal it stops there, and the
    controller's go-around steps it half a metre aside at 60 degrees, to the side with the longer free run. So a leg
    is never short where the body can move at all, which is why R8 does not see these."""

    def __init__(self, boxes, x, y, heading):
        self.boxes, self.x, self.y, self.h = list(boxes), float(x), float(y), float(heading)

    def free(self, x, y):
        return not any(x0 <= x <= x1 and y0 <= y <= y1 for x0, x1, y0, y1 in self.boxes)

    def march(self, bearing, dist):
        ux, uy = math.sin(math.radians(bearing)), -math.cos(math.radians(bearing))
        moved, d = 0.0, 0.25
        while moved < dist - 1e-9:
            if self.free(self.x + ux * d, self.y + uy * d):
                self.x, self.y, moved = self.x + ux * d, self.y + uy * d, moved + d
                continue
            along_x = abs(ux) > 1e-6 and self.free(self.x + math.copysign(d, ux), self.y)
            along_y = abs(uy) > 1e-6 and self.free(self.x, self.y + math.copysign(d, uy))
            off_normal = math.degrees(math.atan2(abs(ux), abs(uy)) if along_x else math.atan2(abs(uy), abs(ux)))
            if along_x == along_y or off_normal < 40.0:
                return moved, False
            if along_x:
                self.x += math.copysign(d, ux)
            else:
                self.y += math.copysign(d, uy)
            moved += d
        return moved, True

    def free_run(self, bearing):
        ux, uy = math.sin(math.radians(bearing)), -math.cos(math.radians(bearing))
        s = 0.0
        while s < PX_PER_M and self.free(self.x + ux * (s + 0.25), self.y + uy * (s + 0.25)):
            s += 0.25
        return s

    def leg(self, turn, walk_m):
        self.h = (self.h + turn) % 360.0
        moved, done = self.march(self.h, walk_m * PX_PER_M)
        if not done:
            left, right = self.free_run(self.h - 60.0), self.free_run(self.h + 60.0)
            moved += self.march(self.h - 60.0 if left >= right else self.h + 60.0, 0.5 * PX_PER_M)[0]
        return moved / PX_PER_M


def drive(reader, body, legs=400):
    """(the reader's last answer, the rows (x, y, the answer, the reader's note) of every told pose): the pose told
    as the relay's words tell it (a tenth of a percent, whole degrees)."""
    rows, walked, act = [], None, None
    for _ in range(legs):
        act = reader.next(round(100 * body.x / SIZE[0], 1), round(100 * body.y / SIZE[1], 1), round(body.h) % 360,
                          walked)
        rows.append((body.x, body.y, act, dict(reader.note)))
        if "walk" not in act:
            break
        walked = body.leg(act["turn"], act["walk"])
    return act, rows


def turned_back(graph, goals, rows, node):
    """The rows at which a plan made anew (the rule until 19 Dec 2026: planned again after every step from the
    nearest edge) leads back through ``node``, which the reader had left."""
    at = graph.pos[node]
    return [k for k, (x, y, _act, _note) in enumerate(rows) if k and at in (graph.plan((x, y), goals) or [])[1:3]]


def test_r3_a_body_that_slides_along_a_wall_past_a_door_jamb_keeps_its_plan_and_arrives():
    """The first cycle of 19 Dec 2026 (N02, trip 55, the exact text): the short link a-b clips the end of a wall beside
    a doorway; the body slides along the wall and comes out in the doorway, nearest the link a-c, from where a plan
    made anew is shorter back through a (then a-b again: the reader walked back and forth for 40 minutes). It keeps
    its plan, steps round the jamb and walks on to the mark."""
    r = reading({"a": (500, 601), "b": (520, 587), "c": (622, 587), "n": (524, 300)},
                [("a", "b"), ("b", "c"), ("a", "c"), ("b", "n")])
    walls = [(100, 523, 590, 596), (620, 900, 590, 596)]                   # a doorway from x 523 to 620
    g = ReadingGraph(r, SIZE)
    reader = Reader(g, ["n"], INDOOR, 1.0)
    body = PushedBody(walls, 500, 601, 0.0)
    act, rows = drive(reader, body)
    assert act == {"arrive": "at the mark"} and math.dist((body.x, body.y), (524, 300)) <= 1.5
    back = turned_back(g, ["n"], rows, "a")
    assert back, "the made-up world no longer pushes the body to where a plan made anew turns back"
    assert all(rows[k][3]["plan"] == "kept" for k in back)                 # where the old rule turned back, it goes on
    assert max(note["idle"] for *_x, note in rows) <= 1 and len(rows) < 45  # no leg lost: 311 px at half a metre a leg


def test_r3_r4_a_body_pushed_aside_by_what_the_text_does_not_hold_follows_its_face_and_arrives():
    """The second cycle (the same trip on the text without its blocked way): the link d-e runs through a bench, which
    is in the picture and not in the text. The go-around steps the body aside, nearest the link a-f, from where a
    plan made anew leads back through a (a cycle of nine legs). It keeps its plan and aims ahead along it (R4), so it
    slides along the bench's face and comes back to its way behind it."""
    r = reading({"a": (800, 500), "d": (600, 500), "e": (400, 500), "g": (300, 500), "f": (300, 530)},
                [("a", "d"), ("d", "e"), ("e", "g"), ("a", "f")])
    bench = [(420, 590, 492, 508)]
    g = ReadingGraph(r, SIZE)
    reader = Reader(g, ["g"], INDOOR, 1.0)
    body = PushedBody(bench, 800, 500, 270.0)
    act, rows = drive(reader, body)
    assert act == {"arrive": "at the mark"} and math.dist((body.x, body.y), (300, 500)) <= 1.5
    back = turned_back(g, ["g"], rows, "a")
    assert back and all(rows[k][3]["plan"] == "kept" for k in back)
    beside = [(x, y) for x, y, *_ in rows if 425 < x < 585]                # beside the bench: along its face, not in it
    assert beside and all(y > 508 or y < 492 for _x, y in beside)
    assert max(note["idle"] for *_x, note in rows) <= 2


def test_r3_the_plan_is_changed_only_for_a_shorter_one():
    r = reading({"a": (100, 500), "b": (300, 500), "c": (500, 500), "d": (300, 900)},
                [("a", "b"), ("b", "c"), ("a", "d"), ("d", "c")])
    g = ReadingGraph(r, SIZE)
    reader = Reader(g, ["c"], INDOOR, 1.0)
    assert "walk" in reader.next(10.0, 50.0, 90.0, None) and reader.note["plan"] == "new"     # no plan before the first
    assert reader.kept == [(100.0, 500.0), (300.0, 500.0), (500.0, 500.0)]
    assert "walk" in reader.next(10.3, 50.0, 90.0, 0.3) and reader.note["plan"] == "kept"     # the same way: kept
    reader.kept = [(100.0, 500.0), (300.0, 900.0), (500.0, 500.0)]                             # a longer way in hand
    assert "walk" in reader.next(10.3, 50.0, 90.0, 0.0) and reader.note["plan"] == "new"      # the shorter one is taken
    assert reader.kept[-2:] == [(300.0, 500.0), (500.0, 500.0)] and reader.note["left_px"] == pytest.approx(397.0)


def test_r3_a_plan_in_hand_is_kept_where_the_nearest_edge_joins_no_goal():
    """Pushed aside beside a link that leads nowhere (a way end of the drawing, apart from the rest): a plan made anew
    from it finds no way, and the reader goes on by the plan it has. With no plan in hand it gives up."""
    r = reading({"a": (100, 500), "b": (500, 500), "x": (300, 510), "y": (300, 600)}, [("a", "b"), ("x", "y")])
    g = ReadingGraph(r, SIZE)
    reader = Reader(g, ["b"], INDOOR, 1.0)
    assert "walk" in reader.next(29.0, 50.0, 90.0, None)
    assert g.plan((300, 512), ["b"]) is None
    assert "walk" in reader.next(30.0, 51.2, 90.0, 0.5) and reader.note["plan"] == "kept"
    fresh = Reader(g, ["b"], INDOOR, 1.0)
    assert fresh.next(30.0, 51.2, 90.0, None) == {"give_up": "no way to the goal in the reading"}


def test_r10_a_way_shut_for_good_ends_the_trip_after_the_legs_without_progress_and_declares_nothing():
    """The link runs through a wall too long to feel round: the body shuttles along its face. The reader stops when
    NO_PROGRESS_LEGS legs in a row brought it no nearer, and not before."""
    r = reading({"a": (300, 500), "g": (700, 500)}, [("a", "g")])
    g = ReadingGraph(r, SIZE)
    reader = Reader(g, ["g"], INDOOR, 1.0)
    body = PushedBody([(500, 506, 100, 900)], 300, 500, 90.0)
    act, rows = drive(reader, body)
    assert act == {"stop": f"no nearer in {NO_PROGRESS_LEGS} legs"}
    idle = [note["idle"] for *_x, note in rows]
    last_nearer = max(k for k, n in enumerate(idle) if n == 0)
    assert len(rows) - 1 - last_nearer == NO_PROGRESS_LEGS and idle[-1] == NO_PROGRESS_LEGS
    assert all("arrive" not in a for _x, _y, a, _n in rows) and body.x < 500


def test_the_rules_read_every_drawn_text_of_the_parse_cache_as_they_read_a_model_s_reading():
    """0.1.1: the reader may follow the map's exact text (map_reader drawn). The rules read a reading's nodes (id,
    fx, fy, label, names), edges (u, v) and places (name, nodes) and nothing else, and every drawn text the parse
    cache holds gives them all of it: every node is placed, every edge joins two placed nodes, every place names
    placed nodes, the goal lookup (G1) finds every place by its own name, and the plan (R3) reaches it from the
    text's first node exactly where the drawn graph joins the two (a drawn text may draw a place apart from its ways:
    the reader then ends no_way_in_reading, which is what it is there to say). Only counts and node ids are compared
    here, never a name."""
    import json
    from mapnav_toolkit.map_parse import CACHE, DRAWN_STEP
    texts = places = reached = apart = 0
    for entry in sorted(CACHE.glob("*/entry.json")):
        if json.loads(entry.read_text())["provenance"].get("prompt_id") != DRAWN_STEP.prompt_id:
            continue
        key = entry.parent.name[:12]
        data = json.loads((entry.parent / "topology.json").read_text())
        text = data["topology"] if data.get("schema_version") == "hm3-map-1" else data
        texts += 1
        ids = [str(n["id"]) for n in text["nodes"]]
        graph = ReadingGraph(text, SIZE)
        assert sorted(graph.pos) == sorted(ids), key                    # every node placed, each id once
        ends = {(min(str(e["u"]), str(e["v"])), max(str(e["u"]), str(e["v"]))) for e in text["edges"]}
        assert {(min(u, v), max(u, v)) for u, v in graph.edges} == ends, key       # no edge dropped for its ends
        named: dict = {}
        for p in text["places"]:
            named.setdefault(name_key(p["name"]), []).extend(str(n) for n in p["nodes"])
        start = graph.pos[ids[0]]
        _, edge, node = graph.locate(start)                   # R2: where the reader stands on the graph
        joined, stack = set(), [node] if node is not None else list(edge or ())
        while stack:                                          # the nodes the drawn graph joins to that point
            u = stack.pop()
            if u not in joined:
                joined.add(u)
                stack.extend(v for v, _ in graph.adj[u])
        for index, p in enumerate(text["places"]):
            places += 1
            assert p["nodes"] and set(map(str, p["nodes"])) <= set(ids), (key, index)
            found, how = goal_nodes(text, f"Go to {p['name']}.")
            assert how == "place" and set(found) == set(named[name_key(p["name"])]), (key, index)
            way = graph.plan(start, found)
            assert (way is not None) == bool(set(found) & joined), (key, index)
            reached += way is not None
            apart += way is None
    assert texts >= 35 and places > 0 and reached > 0 and reached + apart == places, (texts, places, reached, apart)
