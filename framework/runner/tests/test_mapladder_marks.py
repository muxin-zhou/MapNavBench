"""The marks files of the MapLadder levels (``mapladder_marks``, ``mapnav.mapladder_marks/2``): built from the map
engine's records of a drawing, each mark's outline in the map picture's pixels, the pieces of the footprint it stands
for (the group at its front when they lie apart) and its front, its name's box, and under ``truth`` the footprint each
ring stands for (a goal's: its zone as the episode rows hold it, split between its rings); the level's ink record
(barriers, open areas, covers) in the same pixels, each barrier's ink the colour its pixels have (W7's pixel test);
pinned per level by the manifest (``marks``); with the
stores at hand (``MAPNAV_MARKS_STORE``: one split's store or both, os.pathsep between them, e.g. the copies the install
script filled; an area none of them holds is not read), every outline lies on the ink of its picture. And the georefs
(the engine's record of each level's drawing, the map text's source, pinned under ``georefs``): pinned for some or all
of the levels (the levels with marks files), the record of the level's picture, and never a method input.
Ids and numbers only."""
import json
import os
from pathlib import Path
import re

import numpy as np
import pytest
from PIL import Image, ImageDraw

from mapnav_runner import areas, mapladder_marks as MK


def _records():
    """A level of two landmarks: a box drawn north of its place, and a car park of three pieces, two of them 5 m
    apart and one 40 m away by its front (its own group). Page: master 3640 px wide, the reader copy 2000."""
    square = lambda x, y, s: [[x, y], [x + s, y], [x + s, y + s], [x, y + s]]
    spec = {"landmarks": [
        {"id": "b1", "footprint_world": [square(0, 0, 4)], "front_node": "n1"},
        {"id": "cp", "footprint_world": [square(100, 0, 10), square(115, 0, 10), square(165, 0, 10)],
         "front_node": "n2"}]}
    gt = {"nodes": [{"id": "n1", "x": 2.0, "y": -3.0}, {"id": "n2", "x": 180.0, "y": 5.0}]}
    dg = {"nodes": [{"id": "dn1", "gstar_node": "n1", "uv": [300, 420], "branch_set": ["n1"]},
                    {"id": "dn2", "gstar_node": "n2", "uv": [900, 420], "branch_set": ["n2"]}]}
    box_m = [[455, 455], [637, 455], [637, 637], [455, 637]]                  # master px
    lot_m = [[1400, 600], [1600, 600], [1600, 800], [1400, 800]]
    geo = {"page_sizes": {"master_px": [3640, 3640], "reader_px": [2000, 2000]},
           "drawn_items": [{"kind": "landmark", "source": "b1", "page_polygon_px": [box_m], "step": "block"},
                           {"kind": "lot", "source": "cp", "page_polygon_px": [lot_m], "step": "lot with tiny cars"},
                           {"kind": "label", "source": "b1", "page_polygon_px": [box_m]},
                           {"kind": "lot", "source": "context", "page_polygon_px": [lot_m]}]}
    return geo, spec, dg, gt


def _ink(img):
    a = np.asarray(img.convert("RGB"), float)
    lum = 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]
    sat = a.max(-1) - a.min(-1)
    return (lum < 235) | (sat > 25)


def _on_ink(ink, rings, step=6.0, reach=3):
    """The share of points along the rings (every `step` px) with ink within `reach` px."""
    hits = n = 0
    H, W = ink.shape
    for r in rings:
        P = np.asarray(r + [r[0]], float)
        for a, b in zip(P[:-1], P[1:]):
            for t in np.arange(0, 1, step / max(np.hypot(*(b - a)), 1e-9)):
                x, y = (a + (b - a) * t).round().astype(int)
                n += 1
                hits += bool(ink[max(0, y - reach):min(H, y + reach + 1), max(0, x - reach):min(W, x + reach + 1)].any())
    return hits / max(n, 1)


def test_a_marks_file_holds_each_landmark_mark_where_the_picture_draws_it():
    geo, spec, dg, gt = _records()
    doc = MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000])
    assert MK.problems(doc) == [] and doc["schema"] == MK.SCHEMA
    by = {m["landmark"]: m for m in doc["marks"]}
    assert sorted(by) == ["b1", "cp"]                                  # no label, no context lot
    assert by["b1"]["kind"] == "box" and by["cp"]["kind"] == "lot"
    assert by["b1"]["pieces"] == [0] and by["cp"]["pieces"] == [2] and by["cp"]["pieces_of"] == 3
    assert (by["b1"]["front_node"], by["b1"]["front_place"]) == ("n1", "dn1")
    # L0 and L1 draw the footprint as it is: their mark of the car park stands for every piece
    flat = {m["landmark"]: m for m in MK.build(geo, spec, dg, gt, "area_X", "L1", [2000, 2000])["marks"]}
    assert flat["cp"]["pieces"] == [0, 1, 2] and flat["b1"]["pieces"] == [0]
    s = 2000 / 3640
    from shapely.geometry import Polygon
    drawn = Polygon(np.asarray(geo["drawn_items"][0]["page_polygon_px"][0], float) * s)
    assert Polygon(by["b1"]["outline_px"][0]).symmetric_difference(drawn).area < 1.0
    # a mark reaching beyond the map's body (its frame) is what of it lies inside, as the picture shows it
    geo["body_box_px_master"] = [0, 0, 3640, 546]
    cut = {m["landmark"]: m for m in MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000])["marks"]}["b1"]
    assert abs(max(y for x, y in cut["outline_px"][0]) - 300.0) < 0.5
    # the outline in the file is the outline in the picture: drawn as the engine draws a box, its pixels are ink
    img = Image.new("RGB", (2000, 2000), (246, 244, 238))
    ImageDraw.Draw(img).polygon([tuple(p) for p in by["b1"]["outline_px"][0]], outline=(35, 66, 166), width=4)
    ink = _ink(img)
    assert _on_ink(ink, by["b1"]["outline_px"]) == 1.0
    assert _on_ink(ink, [[[x + 40, y] for x, y in by["b1"]["outline_px"][0]]]) < 0.5      # moved 40 px: off the ink


def test_a_marks_file_that_is_wrong_is_refused():
    geo, spec, dg, gt = _records()
    doc = MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000])
    doc["marks"][0]["pieces"] = [5]
    assert any("pieces" in p for p in MK.problems(doc))
    assert MK.problems({"schema": "other"}) == [f"not a {MK.SCHEMA} document"]


def _split_records():
    """L1 of a car park of three pieces (two 5 m apart, one 40 m away), drawn as three rings through a similarity
    (x 10 px a metre, master px), and its goal's zone in two members: the first two pieces' (closed over their gap)
    and the third's."""
    from shapely.geometry import box as sbox
    square = lambda x, y, s_: [[x, y], [x + s_, y], [x + s_, y + s_], [x, y + s_]]
    pieces = [square(100, 0, 10), square(115, 0, 10), square(165, 0, 10)]
    spec = {"landmarks": [{"id": "cp", "footprint_world": pieces, "front_node": "n2"}]}
    gt = {"nodes": [{"id": "n1", "x": 0.0, "y": 0.0}, {"id": "n2", "x": 180.0, "y": 5.0},
                    {"id": "n3", "x": 100.0, "y": 60.0}]}
    to_m = lambda x, y: [x * 10 + 100, y * 10 + 200]                      # world m -> master px
    dg = {"nodes": [{"id": "d" + n["id"], "gstar_node": n["id"], "uv_master": to_m(n["x"], n["y"]),
                     "branch_set": [n["id"]]} for n in gt["nodes"]]}
    geo = {"page_sizes": {"master_px": [3640, 3640], "reader_px": [2000, 2000]},
           "drawn_items": [{"kind": "lot", "source": "cp", "step": "lot",
                            "page_polygon_px": [[to_m(x, y) for x, y in p] for p in pieces]}]}
    a = sbox(99, -1, 126, 11)                                             # the zone's members (world m)
    b = sbox(164, -1, 176, 11)
    ring = lambda g: [[float(x), float(y)] for x, y in g.exterior.coords]
    goal = {"destination_id": "cp", "members": [{"id": "cp#1", "footprint": [ring(a)]},
                                                {"id": "cp#2", "footprint": [ring(b)]}]}
    return geo, spec, dg, gt, goal, (a, b)


def test_a_goals_rings_take_its_zone_split_between_them(tmp_path):
    from shapely.geometry import Polygon
    from shapely.ops import unary_union
    geo, spec, dg, gt, goal, (a, b) = _split_records()
    folder = tmp_path / "area_mlX"
    for split, trip in (("test", "X-0001"), ("val", "X-0002")):
        f = folder / "truth" / "episodes" / split / "episodes.jsonl"
        f.parent.mkdir(parents=True)
        hub = {"destination_id": "hub", "goal_kind": "hub", "members": [{"id": "n1", "position": [0, 0]}]}
        f.write_text(json.dumps({"ladder_episode": f"area_ml{trip}-test", "goal": goal}) + "\n"
                     + json.dumps({"ladder_episode": "area_mlX-0003-test", "goal": hub}) + "\n")
    rows = MK.read_rows(folder)
    assert sorted(rows) == ["cp"] and rows["cp"]["trips"] == ["X-0001", "X-0002"]       # a hub goal has no zone
    assert rows["cp"]["sha256"] == MK.zone_digest(goal["members"])
    doc = MK.build(geo, spec, dg, gt, "area_X", "L1", [2000, 2000], rows=rows)
    assert MK.problems(doc) == []
    m = doc["marks"][0]
    t = m["truth"]
    assert t["footprint_rule"] == MK.RULE_ZONE and t["zone_trips"] == ["X-0001", "X-0002"]
    import hashlib
    assert t["zone_sha256"] == hashlib.sha256(json.dumps([x["footprint"] for x in goal["members"]],
                                                         separators=(",", ":")).encode()).hexdigest()
    parts = [unary_union([Polygon(p[0], p[1:]) for p in fp]) for fp in t["footprint_world"]]
    near = {k: min(range(3), key=lambda i: Polygon(spec["landmarks"][0]["footprint_world"][i]).distance(parts[k]))
            for k in range(3)}
    assert sorted(m["rings_pieces"]) == [[0], [1], [2]]
    first = [k for k in range(3) if m["rings_pieces"][k] != [2]]
    # the first member tiled by the two rings of its pieces (to the mm), the third ring the second member
    assert unary_union([parts[k] for k in first]).hausdorff_distance(a) <= 1e-3
    assert parts[first[0]].intersection(parts[first[1]]).area < 1e-6
    assert parts[m["rings_pieces"].index([2])].hausdorff_distance(b) <= 1e-3
    assert all(parts[k].contains(Polygon(spec["landmarks"][0]["footprint_world"][m["rings_pieces"][k][0]]).buffer(-0.01))
               for k in range(3)) and near
    # L3 draws the group at its front (the third piece): its one ring takes the whole zone, the member of the pieces
    # not drawn too (W2: each ring takes the part of the zone nearest its own piece)
    geo3 = json.loads(json.dumps(geo))
    geo3["drawn_items"][0]["page_polygon_px"] = geo3["drawn_items"][0]["page_polygon_px"][2:]
    m3 = MK.build(geo3, spec, dg, gt, "area_X", "L3", [2000, 2000], rows=rows)["marks"][0]
    assert m3["pieces"] == [2] and len(m3["truth"]["footprint_world"]) == 1
    one = unary_union([Polygon(p[0], p[1:]) for p in m3["truth"]["footprint_world"][0]])
    assert one.hausdorff_distance(unary_union([a, b])) <= 1e-3
    # two rows of one goal with different zones: refused
    f = folder / "truth" / "episodes" / "val" / "episodes.jsonl"
    other = json.loads(json.dumps(goal))
    other["members"] = other["members"][:1]
    f.write_text(json.dumps({"ladder_episode": "area_mlX-0002-test", "goal": other}) + "\n")
    with pytest.raises(ValueError):
        MK.read_rows(folder)


def test_a_piece_outside_the_zone_takes_no_part_of_it():
    """A landmark of two pieces drawn as two rings (L1), its goal's zone one member that holds the first piece and
    reaches 40 m towards the second, which lies outside it: the first ring takes the whole zone, the second none
    (before, the far piece counted as standing in the first member and took its far part). A zone that meets no
    drawn piece keeps the pieces rule."""
    from shapely.geometry import Polygon, box as sbox
    from shapely.ops import unary_union
    square = lambda x, y, s_: [[x, y], [x + s_, y], [x + s_, y + s_], [x, y + s_]]
    pieces = [square(0, 0, 10), square(60, 0, 10)]
    spec = {"landmarks": [{"id": "cp", "footprint_world": pieces, "front_node": "n1"}]}
    gt = {"nodes": [{"id": "n1", "x": -5.0, "y": 5.0}, {"id": "n2", "x": 80.0, "y": 5.0},
                    {"id": "n3", "x": 30.0, "y": 40.0}]}
    to_m = lambda x, y: [x * 10 + 200, y * 10 + 200]
    dg = {"nodes": [{"id": "d" + n["id"], "gstar_node": n["id"], "uv_master": to_m(n["x"], n["y"]),
                     "branch_set": [n["id"]]} for n in gt["nodes"]]}
    geo = {"page_sizes": {"master_px": [3640, 3640], "reader_px": [2000, 2000]},
           "drawn_items": [{"kind": "lot", "source": "cp", "step": "lot",
                            "page_polygon_px": [[to_m(x, y) for x, y in p] for p in pieces]}]}
    ring = lambda g: [[float(x), float(y)] for x, y in g.exterior.coords]
    zone = sbox(-1, -1, 50, 11)
    goal = [{"id": "cp#1", "footprint": [ring(zone)]}]
    rows = {"cp": {"members": goal, "trips": ["X-0001"], "sha256": MK.zone_digest(goal)}}
    m = MK.build(geo, spec, dg, gt, "area_X", "L1", [2000, 2000], rows=rows)["marks"][0]
    t = m["truth"]
    assert t["footprint_rule"] == MK.RULE_ZONE and sorted(m["rings_pieces"]) == [[0], [1]]
    near, far = m["rings_pieces"].index([0]), m["rings_pieces"].index([1])
    assert t["footprint_world"][far] == []
    whole = unary_union([Polygon(p[0], p[1:]) for p in t["footprint_world"][near]])
    assert whole.hausdorff_distance(zone) <= 1e-3
    # a zone that meets none of the drawn pieces: the pieces rule, no digest
    goal = [{"id": "cp#1", "footprint": [ring(sbox(200, 0, 210, 10))]}]
    rows = {"cp": {"members": goal, "trips": ["X-0001"], "sha256": MK.zone_digest(goal)}}
    doc = MK.build(geo, spec, dg, gt, "area_X", "L1", [2000, 2000], rows=rows)
    t = doc["marks"][0]["truth"]
    assert t["footprint_rule"] == MK.RULE_PIECES and t["zone_sha256"] is None and MK.problems(doc) == []


def test_a_marks_file_records_the_names_and_the_ink_as_the_picture_holds_it():
    geo, spec, dg, gt = _records()
    labels = {"labels": [{"target": "b1", "page_box_px": [240, 200, 360, 230]},
                         {"target": "lawn_1", "page_box_px": [700, 700, 800, 730]}]}
    geo["drawn_items"].append({"kind": "area", "source": "lawn_1", "page_polygon_px": [[[1280, 1280], [1460, 1280],
                                                                                         [1460, 1330], [1280, 1330]]],
                               "note": "area word, no outline (4.2)"})
    wall = [[[100, 100], [900, 100], [900, 110], [100, 110], [100, 100]]]         # master px, a 10 px band
    ghost = [[[100, 2000], [900, 2000], [900, 2010], [100, 2010], [100, 2000]]]   # drawn nowhere in the picture
    geo["ink_record"] = {"barriers": [{"id": "wall_1", "kind": "wall", "of": None, "rings_px": [wall], "ink": "#8f8d86",
                                       "width_px": 10.0, "drawn_as": "a line"},
                                      {"id": "wall_2", "kind": "wall", "of": None, "rings_px": [ghost],
                                       "ink": "#8f8d86", "width_px": 10.0, "drawn_as": "a line"}],
                         "open_areas": [], "covers": [], "not_recorded": []}
    s = 2000 / 3640
    img = Image.new("RGB", (2000, 2000), (246, 244, 238))
    ImageDraw.Draw(img).rectangle([100 * s - 1, 100 * s - 1, 900 * s + 1, 110 * s + 1], fill=(0x8f, 0x8d, 0x86))
    doc = MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000], labels, None, np.asarray(img))
    assert MK.problems(doc) == []
    by = {m["landmark"]: m for m in doc["marks"]}
    assert by["b1"]["name_box_px"] == [240, 200, 360, 230] and by["b1"]["name_piece"] == 0
    assert by["lawn_1"]["form"] == "word only" and by["lawn_1"]["kind"] == "area word"
    assert by["b1"]["truth"]["footprint_rule"] == MK.RULE_PIECES and by["b1"]["truth"]["zone_sha256"] is None
    [w] = doc["barriers"]                                     # the wall the picture holds, in the picture's px
    assert w["id"] == "wall_1" and w["ink"] == "#8f8d86" and w["rings_px"][0][0][0] == w["rings_px"][0][0][-1]
    assert abs(w["rings_px"][0][0][1][0] - 900 * s) < 0.01 and w["width_px"] == round(10 * s, 2)
    assert MK.ink_share(np.asarray(img), w["rings_px"], w["ink"]) >= MK.INK_SHARE
    assert [(m["id"], m["kind"]) for m in doc["not_recorded"]] == [("wall_2", "wall")]   # its pixels hold no ink
    assert doc["not_recorded"][0]["ink"] == "#8f8d86"         # listed in the ink it is drawn in, not the ground's
    # drawn nowhere: a fault of the drawing, so no rings (the coordinator's test, W7's measure)
    assert doc["not_recorded"][0]["rings_px"] == [] and "not drawn" in doc["not_recorded"][0]["reason"]
    # a small box whose glyph and word take most of it (its fill the ground's colour) is listed in its rim's ink (the
    # ink of its drawn item), never in a blend or the ground's; a model whose pixels hold no one colour in none
    fill = [[[1000, 1500], [1100, 1500], [1100, 1600], [1000, 1600], [1000, 1500]]]
    geo["drawn_items"].append({"kind": "landmark", "source": "b9", "ink": "#8a7a5a", "page_polygon_px": fill})
    geo["ink_record"]["barriers"] = [{"id": "box_1", "kind": "box", "of": "b9", "rings_px": [fill], "ink": "#f6f4ee",
                                      "width_px": None, "drawn_as": "flat labelled box"},
                                     {"id": "building_1", "kind": "building", "of": None, "rings_px": [ghost],
                                      "ink": None, "width_px": None, "drawn_as": "an illustrated model"}]
    pic = np.asarray(img).copy()
    pic[822:882, 547:607] = (0x8a, 0x7a, 0x5a)                     # the box: its rim, its glyph, the fill, a word
    pic[824:880, 549:605] = (0xf6, 0xf4, 0xee)
    pic[824:847, 549:606] = (0x6b, 0x5f, 0x4b)
    pic[870:881, 549:606] = (0xc0, 0x39, 0x2b)
    pic[1098:1106, 54:200], pic[1098:1106, 200:350] = (0x10, 0x80, 0x10), (0x50, 0x50, 0xd0)   # the model: three
    pic[1098:1106, 350:496] = (0xd0, 0x50, 0x50)                                               # colours
    doc = MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000], labels, None, pic)
    by = {m["id"]: m for m in doc["not_recorded"]}
    assert doc["barriers"] == [] and sorted(by) == ["box_1", "building_1"]
    assert by["box_1"]["ink"] == "#8a7a5a" and by["building_1"]["ink"] is None
    # both drawn (their outlines differ from the floor around): held to no ink, but given their rings in the
    # picture's px, for the map text's links to keep off them
    assert by["box_1"]["rings_px"] == MK._scaled_polys([fill], s) and "not drawn" not in by["box_1"]["reason"]
    assert by["building_1"]["rings_px"] == MK._scaled_polys([ghost], s)
    assert MK.problems(doc) == []
    # a level the engine recorded no ink for says so
    del geo["ink_record"]
    doc = MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000], labels, None, np.asarray(img))
    assert doc["barriers"] == [] and doc["not_recorded"][0]["kind"] == "ink"


def test_a_barriers_ink_is_held_by_its_pixels_as_the_map_text_takes_them():
    """W7's reader takes the pixels whose centres lie in a barrier; a thin wall whose edge pixels hold the ground
    keeps the engine's ink (the whole pixels it touches held its blend before). A colour read off the picture that the
    page holds in bulk elsewhere (a paper, a floor or a fill: PAPER_SHARE) is never a barrier's ink: the wall is listed
    as not recorded, with its rings, as the picture draws it."""
    geo, spec, dg, gt = _records()
    geo["page_sizes"]["master_px"] = [2000, 2000]                       # master = reader px here
    thin = [[[100.0, 50.5], [400.0, 50.5], [400.0, 52.5], [100.0, 52.5], [100.0, 50.5]]]   # one row of centres: y 51
    dark = [[[100.0, 300.0], [400.0, 300.0], [400.0, 304.0], [100.0, 304.0], [100.0, 300.0]]]
    geo["ink_record"] = {"barriers": [
        {"id": "wall_1", "kind": "wall", "of": None, "rings_px": [thin], "ink": "#e08a3c", "width_px": 2.0,
         "drawn_as": "a line"},
        {"id": "wall_2", "kind": "wall", "of": None, "rings_px": [dark], "ink": "#e08a3c", "width_px": 4.0,
         "drawn_as": "a line"}], "open_areas": [], "covers": [], "not_recorded": []}
    pic = np.full((2000, 2000, 3), (246, 244, 238), dtype=np.uint8)
    pic[50:53, 100:400] = (0x30, 0x20, 0x10)                             # the wall's dark edge rows, its ink between
    pic[51, 100:400] = (0xe0, 0x8a, 0x3c)
    pic[300:304, 100:400] = (0x2c, 0x2c, 0x2c)                           # a wall in the plan's black ...
    pic[1200:1400, 1200:1400] = (0x2c, 0x2c, 0x2c)                       # ... which the page holds in bulk (a fill)
    doc = MK.build(geo, spec, dg, gt, "area_X", "L0", [2000, 2000], None, None, pic)
    assert MK.problems(doc) == []
    assert [(b["id"], b["ink"]) for b in doc["barriers"]] == [("wall_1", "#e08a3c")]
    [m] = doc["not_recorded"]
    assert m["id"] == "wall_2" and m["rings_px"] == [dark] and m["ink"] == "#e08a3c"
    assert MK.outline_seen(pic, [dark]) >= MK.SEEN_SHARE and MK.outline_seen(pic, [[[[900, 900], [990, 900],
                                                                                       [990, 990], [900, 990]]]]) == 0


def test_a_barrier_painted_over_a_drawn_way_covers_it():
    """A model painted over 100 px of a drawn way hides it: listed under covers with its polygons (the map text
    cuts the way there); a wall drawn across the way hides less than WAY_HIDDEN_PX and covers nothing; nor does a
    way drawn over a building."""
    geo, spec, dg, gt = _records()
    geo["page_sizes"]["master_px"] = [2000, 2000]
    geo["drawn_items"].append({"kind": "way", "source": "w1", "ink": "#f1e3c2", "width": 8.0,
                               "page_polygon_px": [[[100, 1496], [900, 1496], [900, 1504], [100, 1504]]]})
    model = [[[400.0, 1470.0], [500.0, 1470.0], [500.0, 1530.0], [400.0, 1530.0], [400.0, 1470.0]]]
    wall = [[[700.0, 1460.0], [704.0, 1460.0], [704.0, 1540.0], [700.0, 1540.0], [700.0, 1460.0]]]
    under = [[[200.0, 1480.0], [260.0, 1480.0], [260.0, 1520.0], [200.0, 1520.0], [200.0, 1480.0]]]
    geo["ink_record"] = {"barriers": [
        {"id": "building_1", "kind": "building", "of": None, "rings_px": [model], "ink": "#7b7b7b", "width_px": None,
         "drawn_as": "a block"},
        {"id": "wall_1", "kind": "wall", "of": None, "rings_px": [wall], "ink": "#e08a3c", "width_px": 4.0,
         "drawn_as": "a line"},
        {"id": "building_2", "kind": "building", "of": None, "rings_px": [under], "ink": "#7b7b7b", "width_px": None,
         "drawn_as": "a block"}], "open_areas": [], "covers": [], "not_recorded": []}
    dg["edges"] = [{"id": "de1", "u": "dn1", "v": "dn2", "kind": "walkway", "polyline_px": [[100, 1500], [900, 1500]]}]
    pic = np.full((2000, 2000, 3), (246, 244, 238), dtype=np.uint8)
    pic[1480:1520, 200:260] = (0x7b, 0x7b, 0x7b)                       # a building under the way
    pic[1496:1504, 100:900] = (0xf1, 0xe3, 0xc2)                       # the way
    pic[1470:1530, 400:500] = (0x7b, 0x7b, 0x7b)                       # a model painted over it
    pic[1460:1540, 700:704] = (0xe0, 0x8a, 0x3c)                       # a wall drawn across it
    doc = MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000], None, None, pic)
    assert MK.problems(doc) == []
    assert [(c["id"], c["kind"], c["rings_px"]) for c in doc["covers"]] == [("building_1", "building", [model])]
    assert sorted(b["id"] for b in doc["barriers"]) == ["building_1", "building_2", "wall_1"]


def test_a_marks_file_v2_that_is_wrong_is_refused():
    geo, spec, dg, gt = _records()
    doc = MK.build(geo, spec, dg, gt, "area_X", "L3", [2000, 2000])
    bad = json.loads(json.dumps(doc))
    bad["marks"][0]["form"], bad["marks"][0]["outline_px"] = "box", []
    assert any("word only" in p for p in MK.problems(bad))
    bad = json.loads(json.dumps(doc))
    bad["marks"][0]["truth"]["footprint_rule"] = MK.RULE_ZONE
    assert any("digest" in p for p in MK.problems(bad))
    bad = json.loads(json.dumps(doc))
    bad["barriers"] = [{"id": "w", "kind": "wall", "of": None, "rings_px": [[[[0, 0], [5, 0], [5, 5]]]], "ink": None,
                        "width_px": None, "drawn_as": "x"}]
    assert any("barriers[0]" in p for p in MK.problems(bad))              # a ring not closed


def test_a_manifest_pins_a_marks_file_for_some_or_all_of_its_levels_or_none():
    """Some or all of L0 to L4 (N02: L0's and L1's alone, as engine 1.8.1 does not draw its L2 to L4), never a level
    outside them, never none: an area without marks files has no ``marks``."""
    doc = areas.read_manifest("mlD")
    doc.pop(areas.GEOREFS_KEY, None)                                    # the marks alone (their levels: the next test)
    pin = {"sha256": "0" * 64, "bytes": 1, "rule": "r"}
    doc[areas.MARKS_KEY] = {"schema": MK.SCHEMA, "files": {areas.marks_rel(L): dict(pin) for L in areas.LEVELS}}
    assert not areas.manifest_problems(doc, "mlD")
    assert areas._pin_of("truth/L3/marks.json", doc)["sha256"] == "0" * 64
    del doc[areas.MARKS_KEY]["files"]["truth/L4/marks.json"]
    assert not areas.manifest_problems(doc, "mlD")
    assert areas.marks_files(doc) == [f"truth/{L}/marks.json" for L in ("L0", "L1", "L2", "L3")]
    doc[areas.MARKS_KEY]["files"]["truth/L0s5/marks.json"] = dict(pin)
    assert any("marks must be null" in p for p in areas.manifest_problems(doc, "mlD"))
    doc[areas.MARKS_KEY]["files"] = {}
    assert any("marks must be null" in p for p in areas.manifest_problems(doc, "mlD"))
    doc[areas.MARKS_KEY] = {"schema": "x", "files": {areas.marks_rel(L): dict(pin) for L in areas.LEVELS}}
    assert any("marks must be null" in p for p in areas.manifest_problems(doc, "mlD"))


def _marks_store_folder(area: str):
    """The area's folder in the first store ``MAPNAV_MARKS_STORE`` names that holds it (one or several, os.pathsep
    between them: the test areas and the development areas live in two stores); None when none holds it."""
    for store in filter(None, os.environ["MAPNAV_MARKS_STORE"].split(os.pathsep)):
        if (Path(store) / f"area_{area}").is_dir():
            return Path(store) / f"area_{area}"
    return None


@pytest.mark.skipif(not os.environ.get("MAPNAV_MARKS_STORE"),
                    reason="needs a store holding the marks files (MAPNAV_MARKS_STORE)")
def test_every_pinned_marks_file_lies_on_the_ink_of_its_picture():
    """Every pinned marks file is the pinned one and every outline lies in its picture; on L2 to L4 every drawn glyph
    (a box, an icon, a lot, a model) has ink within 3 px at 80 % or more of the points along its outline (a word
    written over its rim leaves some points off it). Not by ink: L0's marks (the photograph itself), L1's (its fills),
    an area's wash on L3 and L4 (no rim) and L2's place markers (under their numbers and words)."""
    seen = 0
    for area in areas.ids():
        doc = areas.read_manifest(area)
        folder = _marks_store_folder(area)
        if not areas.marks_files(doc) or folder is None:
            continue
        for rel in areas.marks_files(doc):                         # its levels with a marks file (N02: L0, L1)
            L = rel.split("/")[1]
            path = areas.checked_file(folder, rel, doc)
            marks = json.loads(path.read_text())
            assert MK.problems(marks) == []
            img = Image.open(folder / "maps" / L / "map.png")
            assert list(img.size) == marks["picture"]["size_px"]
            ink = _ink(img)
            W, H = img.size
            for m in marks["marks"]:
                assert all(-2 <= x <= W + 2 and -2 <= y <= H + 2 for r in m["outline_px"] for x, y in r), (area, L)
                if L in ("L2", "L3", "L4") and m["kind"] in ("box", "icon", "lot", "model"):
                    share = _on_ink(ink, m["outline_px"])
                    assert share >= 0.8, (area, L, m["landmark"], m["kind"], round(share, 2))
                    seen += 1
    assert seen > 0


def test_a_manifest_pins_a_georef_for_some_or_all_of_its_levels_and_its_marks_for_the_same_levels():
    """Georefs as marks files (the previous test), and a level's marks file only with its georef (a marks file is made
    from the engine's record of its level's drawing) and the reverse."""
    doc = areas.read_manifest("mlD")
    doc.pop(areas.MARKS_KEY, None)
    pin = {"sha256": "0" * 64, "bytes": 1, "rule": "r", "engine": "1.8.1"}
    doc[areas.GEOREFS_KEY] = {"schema": areas.GEOREF_SCHEMA,
                              "files": {areas.georef_rel(L): dict(pin) for L in areas.LEVELS}}
    assert not areas.manifest_problems(doc, "mlD")
    assert areas.georef_files(doc) == [f"truth/{L}/georef.json" for L in areas.LEVELS]
    assert areas._pin_of("truth/L2/georef.json", doc)["sha256"] == "0" * 64
    assert "install" in areas.remedy("truth/L2/georef.json", doc)
    for L in ("L2", "L3", "L4"):
        del doc[areas.GEOREFS_KEY]["files"][areas.georef_rel(L)]
    assert not areas.manifest_problems(doc, "mlD")                       # L0's and L1's alone, as N02's
    marks = {"sha256": "0" * 64, "bytes": 1, "rule": "r"}
    doc[areas.MARKS_KEY] = {"schema": MK.SCHEMA, "files": {areas.marks_rel(L): dict(marks) for L in ("L0", "L1")}}
    assert not areas.manifest_problems(doc, "mlD")
    del doc[areas.GEOREFS_KEY]["files"]["truth/L1/georef.json"]          # L1's marks without its georef
    assert any("the same levels" in p for p in areas.manifest_problems(doc, "mlD"))
    doc[areas.GEOREFS_KEY]["files"] = {}
    assert any("georefs must be null" in p for p in areas.manifest_problems(doc, "mlD"))
    doc[areas.GEOREFS_KEY] = {"schema": "x", "files": {areas.georef_rel(L): dict(pin) for L in areas.LEVELS}}
    assert any("georefs must be null" in p for p in areas.manifest_problems(doc, "mlD"))


STUDY_AREAS = ("mlBUDAPEST1", "mlD", "mlI13", "mlI24", "mlI36", "mlT1")      # the study's six test areas
FEWER_LEVELS = {"mlN02": ("L0", "L1")}          # an area whose marks name fewer than the five levels: its known gap


def test_the_study_areas_pin_marks_and_georefs_for_all_five_levels_and_n02_for_its_l0_and_l1_alone():
    """The rule of the two tests above lets a manifest pin marks and georefs for some of L0 to L4 (N02's L0 and L1).
    It must not let a study area lose a level unseen: each of the six study areas pins both for all five levels, N02
    for L0 and L1 alone, with its entry in docs/KNOWN_GAPS.md, and any other area for all five levels or none."""
    gaps = (areas.REPO / "docs" / "KNOWN_GAPS.md").read_text()
    assert set(STUDY_AREAS) | set(FEWER_LEVELS) <= set(areas.ids())
    for area in areas.ids():
        doc = areas.read_manifest(area)
        marks = tuple(rel.split("/")[1] for rel in areas.marks_files(doc))
        assert marks == tuple(rel.split("/")[1] for rel in areas.georef_files(doc)), area
        if area in STUDY_AREAS:
            assert marks == areas.LEVELS, area
        elif area in FEWER_LEVELS:
            assert marks == FEWER_LEVELS[area], area
            assert f"## {area[2:]}'s marks of record" in gaps, area
        else:
            assert marks in ((), areas.LEVELS), area


def test_a_georef_is_never_a_method_input():
    """The leak rule: a run's inputs take of a level its map and its parse alone (and its warp for the evaluation
    side's node table), so the georef, which holds the drawing's words and world numbers, reaches no model. The
    inputs' code names it in one place: the record of the files the told pose's frame read (``frame_sources``: each
    file's path and sha256, so that a changed file makes the inputs stale; W1b's R7). That place writes no file of
    the inputs and opens none."""
    src = (Path(areas.__file__).parent / "inputs.py").read_text()
    read = set(re.findall(r'level_files(?:\([^)]*\))?\["(\w+)"\]', src))
    assert read and read <= {"map", "parse", "parse_record", "warp"}, read
    record = src[src.index("    def frame_sources("):src.index("    topologies, tables = {}, {}")]
    assert src.count("georef") == record.count("georef") == 1
    assert "source(f\"{L}.frame.{key}\", Path(path))" in record
    assert not any(word in record for word in ("output(", "read_text", "read_bytes", "open(", "json.load", "copy"))


@pytest.mark.skipif(not os.environ.get("MAPNAV_MARKS_STORE"),
                    reason="needs a store holding the georefs (MAPNAV_MARKS_STORE)")
def test_every_pinned_georef_is_the_record_of_its_levels_picture():
    """Every pinned georef is the pinned file, written by the engine its pin names, of the level's picture: its reader
    page is the picture's size, and its drawn graph's and labels' own records are the level's pinned files."""
    seen = 0
    for area in areas.ids():
        doc = areas.read_manifest(area)
        folder = _marks_store_folder(area)
        if not areas.georef_files(doc) or folder is None:
            continue
        for rel in areas.georef_files(doc):                        # its levels with a georef (N02: L0, L1)
            L = rel.split("/")[1]
            geo = json.loads(areas.checked_file(folder, rel, doc).read_text())
            assert geo["engine"]["version"] == doc[areas.GEOREFS_KEY]["files"][rel]["engine"]
            assert geo["level"] == L
            img = Image.open(folder / "maps" / L / "map.png")
            assert list(img.size) == list(geo["page_sizes"]["reader_px"]), (area, L)
            assert geo["drawn_items"]
            seen += 1
    assert seen > 0
