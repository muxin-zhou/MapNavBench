"""Synthetic drawn maps: validity T1/T2/T4/T5 (A), T1/T3/T4 (B), and boundary controls."""
import copy
import io
import json
import math
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image
import pytest

from mapnav_toolkit import map_redesign as R


def a_scene():
    return {"schema":R.SCHEMA, "size":[600,800], "vertices":[
        {"id":"j", "xy":[300,300]}, {"id":"west", "xy":[100,300], "entrance":True},
        {"id":"east", "xy":[450,300], "label":"Long Garden Name"},
        {"id":"north", "xy":[300,180], "label":"Cafe"},
        {"id":"stub-mid", "xy":[310,310]}, {"id":"stub", "xy":[320,320]},
        {"id":"frame", "xy":[0,500], "frame_exit":True}, {"id":"exit", "xy":[100,500], "exit":True}],
        "ways":[{"id":"w", "u":"west", "v":"j", "name":"Main"},
                {"id":"e", "u":"j", "v":"east", "name":"Main"},
                {"id":"n", "u":"j", "v":"north"},
                {"id":"s1", "u":"j", "v":"stub-mid"}, {"id":"s2", "u":"stub-mid", "v":"stub"},
                {"id":"f", "u":"frame", "v":"exit"}]}


def b_scene():
    return {"schema":R.SCHEMA, "size":[600,800], "environment":"outdoor", "m_per_px":.036,  # ab: 100 px = 3.6 m; ac, bc: 94.3 px = 3.4 m
            "vertices":[{"id":k,"xy":xy} for k,xy in [
                ("a",[100,100]),("mid",[150,100]),("b",[200,100]),("c",[150,180]),
                ("pa",[0,100]),("pb",[300,100]),("pc",[150,300])]],
            "ways":[{"id":k,"u":u,"v":v} for k,u,v in [
                ("ab1","a","mid"),("ab2","mid","b"),("ac","a","c"),("bc","b","c"),
                ("pa","a","pa"),("pb","b","pb"),("pc","c","pc")]]}


def test_a_T1_T2_T5_prune_whole_short_chain_and_keep_all_protected_distances():
    scene = R.Scene.from_dict(a_scene())
    original = scene.to_dict()
    result = R.redesign_a(scene)
    assert result.rule == "redesign_a/1"
    assert result.metrics["stubs_pruned"] == 1 and result.metrics["ways_pruned"] == ["s1","s2"]
    assert result.metrics["junction_bits_before"] == pytest.approx(math.log2(3))
    assert result.metrics["junction_bits_after"] == 1
    assert result.metrics["callouts_added"] == 2 and result.metrics["protected_paths_unchanged"]
    assert R.protected_distances(scene) == R.protected_distances(result.scene)
    assert {n for n in scene.vertices if n.protected} <= set(result.scene.vertices)
    assert scene.to_dict() == original  # pass is pure
    glyphs = result.glyphs
    assert [(g["text"],g["target"]) for g in glyphs if g["kind"] == "callout"] == [("Long Garden ","east"),("Cafe","north")]
    assert [g["branches"] for g in glyphs if g["kind"] == "junction"] == [3]
    assert [g["number"] for g in glyphs if g["kind"] == "number"] == [1]
    assets = R.render(result)
    for label in ("Long Garden Name", "Cafe"):
        assert label.encode() in assets["svg"]  # complete original labels survive alongside short callouts
    metrics = json.loads(assets["metrics"])
    assert metrics["status"] == "APPROVED" and metrics["legend"] == R.LEGENDS["redesign_a/1"]


@pytest.mark.parametrize("protection", ["label","entrance","exit","frame_exit"])
def test_a_never_prunes_protected_leaf(protection):
    data = a_scene()
    data["vertices"][5][protection] = "Stub label" if protection == "label" else True
    result = R.redesign_a(R.Scene.from_dict(data))
    assert result.metrics["stubs_pruned"] == 0


def test_a_uses_distance_to_segments_and_preserves_long_and_threshold_stubs():
    data = a_scene()
    data["vertices"][2]["label_xy"] = [315,312]  # map anchor near the middle, not the leaf
    assert R.redesign_a(R.Scene.from_dict(data)).metrics["stubs_pruned"] == 0
    data = a_scene()
    data["vertices"][4]["xy"] = [325,300]
    data["vertices"][5]["xy"] = [350,300]  # exactly .05 * diagonal = 50
    assert R.redesign_a(R.Scene.from_dict(data)).metrics["stubs_pruned"] == 0
    data["vertices"][5]["xy"] = [349,300]
    assert R.redesign_a(R.Scene.from_dict(data)).metrics["stubs_pruned"] == 1


def test_a_iterates_after_new_chain_emerges_and_never_deletes_an_isolated_path():
    data = {"schema":R.SCHEMA,"size":[600,800],"vertices":[
        {"id":k,"xy":xy} for k,xy in [("a",[300,300]),("b",[310,300]),("c",[315,305]),
                                       ("d",[315,295]),("left",[100,300]),("right",[500,300]),
                                       ("i1",[50,50]),("i2",[55,50])]],
            "ways":[{"id":u+v,"u":u,"v":v} for u,v in [("a","b"),("b","c"),("b","d"),
                                                          ("a","left"),("a","right"),("i1","i2")]]}
    result = R.redesign_a(R.Scene.from_dict(data))
    assert result.metrics["stubs_pruned"] == 2
    assert {n.id for n in result.scene.vertices} == {"a","left","right","i1","i2"}


def test_a_callout_limit_and_numbering_are_deterministic_on_named_ways():
    data = a_scene()
    data["vertices"][3]["xy"] = [300,0]  # 300 > .25 * diagonal
    assert [g["target"] for g in R.redesign_a(R.Scene.from_dict(data)).glyphs if g["kind"] == "callout"] == ["east"]
    # Named way from lexicographically-first endpoint a0 -> two junctions -> z0.
    data = {"schema":R.SCHEMA,"size":[600,800],"vertices":[{"id":n,"xy":xy} for n,xy in [
        ("a0",[50,100]),("j2",[150,100]),("j1",[250,100]),("z0",[350,100]),("p",[150,200]),("q",[250,200])]],
        "ways":[{"id":u+v,"u":u,"v":v,**({"name":"Lane"} if name else {})} for u,v,name in [
            ("a0","j2",True),("j2","j1",True),("j1","z0",True),("j2","p",False),("j1","q",False)]]}
    numbers = [g for g in R.redesign_a(R.Scene.from_dict(data)).glyphs if g["kind"] == "number"]
    assert [(g["vertex"],g["number"]) for g in numbers] == [("j2",1),("j1",2)]


def test_b_marks_both_ends_once_by_chain_and_excludes_bridges():
    result = R.redesign_b(R.Scene.from_dict(b_scene()))
    assert result.rule == "redesign_b/1"
    assert result.metrics["eye_marks"] == 2
    assert result.metrics["junctions"] == 3
    assert result.metrics["mark_density_per_junction"] == pytest.approx(2/3)
    assert result.metrics["density_dev_target_met"] is False  # report density; never silently tune frozen thresholds
    assert [c["ways"] for c in result.metrics["marked_chains"]] == [["ab1","ab2"]]
    eyes = [g for g in result.glyphs if g["kind"] == "eye"]
    assert {g["vertex"] for g in eyes} == {"a","b"}
    assert not any(g["way"] in ("pa","pb","pc") for g in eyes)
    assert result.scene == R.Scene.from_dict(b_scene())  # B preserves every place and way


def test_b_indoor_threshold_and_detour_bound():
    data = b_scene()
    data["environment"] = "indoor"
    result = R.redesign_b(R.Scene.from_dict(data))
    assert result.metrics["d_min_m"] == R.D_MIN_M["indoor"] == 1.0 and result.metrics["eye_marks"] == 6
    data = b_scene()
    data["vertices"][3]["xy"] = [150,400]  # alternate to ab now > 3 * 100 px
    result = R.redesign_b(R.Scene.from_dict(data))
    assert not any(c["ways"] == ["ab1","ab2"] for c in result.metrics["marked_chains"])
    data = b_scene()
    data["m_per_px"] = .0349                                 # ab 3.49 m, below the outdoor d_min of 3.5 m
    assert R.D_MIN_M["outdoor"] == 3.5 and not R.redesign_b(R.Scene.from_dict(data)).metrics["eye_marks"]


def test_b_hatches_every_drawn_door_and_strictly_narrow_passage_once():
    data = b_scene()
    data["m_per_px"] = .1                                    # widths below at 0.1 m per pixel
    data["ways"][0].update(door=True, width_px=5)
    data["ways"][1]["width_px"] = 11.9
    data["ways"][2]["width_px"] = 12  # exactly 1.2 metres stays unhatched
    result = R.redesign_b(R.Scene.from_dict(data))
    assert result.metrics["hatched_passage_count"] == 2
    assert result.metrics["hatched_ways"] == ["ab1","ab2"]


def test_b_T1_pixel_diff_is_confined_to_glyph_masks_on_arbitrary_original_image():
    scene = R.Scene.from_dict(b_scene())
    x, y = np.meshgrid(np.arange(600), np.arange(800))
    pixels = np.stack((x % 256, y % 256, (x + y) % 256), axis=-1).astype("uint8")
    base = Image.fromarray(pixels)
    assets = R.render(R.redesign_b(scene), base_image=base)
    after = np.asarray(Image.open(io.BytesIO(assets["png"])))
    mask = np.asarray(Image.open(io.BytesIO(assets["mask"]))) != 0
    diff = np.any(after != pixels, axis=2)
    assert diff.any() and not diff[~mask].any()
    assert np.array_equal(np.asarray(base), pixels)  # caller image unmodified
    assert b"data:image/png;base64," in assets["svg"]


@pytest.mark.parametrize("transform,factory", [(R.redesign_a,a_scene),(R.redesign_b,b_scene)])
def test_A_T4_B_T3_input_lists_are_unread_and_outputs_are_byte_deterministic(tmp_path, transform, factory):
    data = factory()
    (tmp_path / "trips.json").write_text('{"start":"a","goal":"b"}')
    (tmp_path / "closures.json").write_text('["a"]')
    first = R.render(transform(R.Scene.from_dict(data)))
    (tmp_path / "trips.json").write_text('{"start":"c","goal":"d"}')
    (tmp_path / "closures.json").write_text('["b","c"]')
    data["vertices"].reverse()
    data["ways"].reverse()
    second = R.render(transform(R.Scene.from_dict(data)))
    assert first == second
    for forbidden in ("trips", "starts", "goals", "closures", "world", "gstar"):
        with pytest.raises(ValueError):
            R.Scene.from_dict({**data, forbidden: []})


@pytest.mark.parametrize("mutate", [lambda d:d.update(m_per_px=0), lambda d:d.update(environment="other"),
    lambda d:d.update(size=[True,800]), lambda d:d["vertices"].append(d["vertices"][0]),
    lambda d:d["vertices"][0].update(xy=[float("nan"),0]),lambda d:d["vertices"][0].update(goal=True),
    lambda d:d["ways"][0].update(u="missing"),lambda d:d["ways"][0].update(points=[[0,0],[1,1]]),
    lambda d:d["ways"][0].update(door=1),lambda d:d["ways"][0].update(width_px=-1)])
def test_closed_scene_validation(mutate):
    data = b_scene()
    mutate(data)
    with pytest.raises(ValueError):
        R.Scene.from_dict(data)


def test_refuse_missing_scale_or_unsafe_raster_redraw_and_wrong_size():
    with pytest.raises(ValueError, match="scale"):
        R.redesign_b(R.Scene.from_dict(a_scene()))
    with pytest.raises(ValueError, match="flattened"):
        R.render(R.redesign_a(R.Scene.from_dict(a_scene())),base_image=Image.new("RGB",(600,800)))
    with pytest.raises(ValueError, match="size"):
        R.render(R.redesign_b(R.Scene.from_dict(b_scene())),base_image=Image.new("RGB",(1,1)))


def test_cli_writes_reviewable_bundle_and_refuses_instead_of_guessing(tmp_path):
    root = Path(__file__).resolve().parents[3]
    script = root / "scripts/stage2_map_redesign.py"
    scene_path = tmp_path / "drawn.json"
    scene_path.write_text(json.dumps(a_scene()))
    # No PYTHONPATH: the script must select this checkout, regardless of installed packages.
    env = {k:v for k,v in os.environ.items() if k != "PYTHONPATH"}
    command = [sys.executable,"-B",str(script),"--scene",str(scene_path),"--transform","a","--out",str(tmp_path/"a")]
    run = subprocess.run(command,cwd=tmp_path,env=env,text=True,capture_output=True,timeout=30)
    assert run.returncode == 0,run.stderr
    assert set(p.name for p in (tmp_path/"a").iterdir()) == {"map.png","map.svg","glyph_mask.png","metrics.json","scene.json"}
    assert json.loads(run.stdout)["stubs_pruned"] == 1
    scene_path.write_text(json.dumps({**a_scene(),"closures":[]}))
    run = subprocess.run(command,cwd=tmp_path,env=env,text=True,capture_output=True,timeout=30)
    assert run.returncode == 2 and "refused:" in run.stderr


def test_b_overlay_preserves_alpha_outside_masks():
    scene = R.Scene.from_dict(b_scene())
    base = Image.new("RGBA",scene.size,(21,43,65,100))
    assets = R.render(R.redesign_b(scene),base_image=base)
    result = Image.open(io.BytesIO(assets["png"]))
    assert result.mode == "RGBA"
    diff = np.any(np.asarray(result) != np.asarray(base), axis=2)
    mask = np.asarray(Image.open(io.BytesIO(assets["mask"]))) != 0
    assert diff.any() and not diff[~mask].any()


def test_graph_keeps_parallel_ways_and_a_degree_two_cycle_terminates():
    data = {"schema":R.SCHEMA,"size":[600,800],"m_per_px":1,
            "vertices":[{"id":k,"xy":xy} for k,xy in [("a",[100,100]),("b",[200,100]),("c",[100,200])]],
            "ways":[{"id":k,"u":u,"v":v} for k,u,v in [("ab","a","b"),("bc","b","c"),("ca","c","a")]]}
    original = R.Scene.from_dict(data)
    assert R.redesign_a(original).scene == original
    assert R.redesign_b(original).metrics["eye_marks"] == 0  # no degree >=3 junction
    data["ways"].append({"id":"parallel","u":"a","v":"b","points":[[100,100],[150,90],[200,100]]})
    scene = R.Scene.from_dict(data)
    assert len(scene.ways) == 4
    assert R.redesign_b(scene).metrics["eye_marks"] == 6  # three distinct alternative chains, both ends


def test_a_preserves_named_way_label_on_otherwise_unlabelled_stub():
    data = a_scene()
    data["ways"][4]["name"] = "Short Way"
    result = R.redesign_a(R.Scene.from_dict(data))
    assert result.metrics["stubs_pruned"] == 0
    assert b"Short Way" in R.render(result)["svg"]


def rooms_scene(open_flags=True):
    """Two rooms, each a mesh of paths across open floor (a triangle), joined by three walkway corridors: one through a
    pass-through room C (a vertex of two ways out), two direct. Indoors, 0.05 m per pixel."""
    v = [("a1",[100,100]),("a2",[100,200]),("a3",[160,150]),("b1",[500,100]),("b2",[500,200]),("b3",[440,150]),
         ("c",[300,40])]
    ways = [("A12","a1","a2",True),("A23","a2","a3",True),("A31","a3","a1",True),
            ("B12","b1","b2",True),("B23","b2","b3",True),("B31","b3","b1",True),
            ("w1","a1","c",False),("w2","c","b1",False),("w3","a2","b2",False),("w4","a3","b3",False)]
    return {"schema":R.SCHEMA,"size":[600,300],"environment":"indoor","m_per_px":.05,
            "vertices":[{"id":k,"xy":xy} for k,xy in v],
            "ways":[{"id":k,"u":u,"v":w,**({"open":True} if o and open_flags else {})} for k,u,w,o in ways]}


def test_b_contracts_open_area_meshes_and_keeps_walkways_junctions_and_degree_two_vertices():
    scene = R.Scene.from_dict(rooms_scene())
    assert scene.to_dict()["ways"][0]["open"] is True and R.Scene.from_dict(scene.to_dict()) == scene
    node = R.contraction(scene)
    assert node["a1"] == node["a2"] == node["a3"] == "a1" and node["b1"] == node["b2"] == node["b3"] == "b1"
    assert node["c"] == "c"                                       # a walkway's vertex of degree 2 stays
    plain = R.Scene.from_dict(rooms_scene(open_flags=False))
    assert all(k == n for k, n in R.contraction(plain).items())   # no open way: nothing contracted
    # an open way with an end of degree < 3 is not contracted (a path into a dead end, or a corridor's open stretch)
    data = rooms_scene()
    data["vertices"].append({"id":"d","xy":[160,250]})
    data["ways"].append({"id":"Ad","u":"a2","v":"d","open":True})
    assert R.contraction(R.Scene.from_dict(data))["d"] == "d"
    with pytest.raises(ValueError):
        R.Scene.from_dict({**rooms_scene(), "ways":[{**rooms_scene()["ways"][0], "open":"yes"}]})


def test_b_measures_walkway_chains_between_contracted_rooms_and_marks_their_room_side_ends():
    result = R.redesign_b(R.Scene.from_dict(rooms_scene()))
    m = result.metrics
    assert m["junctions"] == 2 and m["vertex_junctions"] == 6 and m["contracted_vertices"] == 4
    chains = {tuple(c["ways"]): c for c in m["marked_chains"]}
    assert set(chains) == {("w1","w2"),("w3",),("w4",)}            # every corridor: 13.9, 20 and 14 m >= 1 m indoors
    assert chains[("w3",)]["length_m"] == pytest.approx(20.0) and chains[("w3",)]["detour_m"] < 3 * 20.0
    eyes = sorted((g["vertex"], g["way"]) for g in result.glyphs if g["kind"] == "eye")
    assert eyes == [("a1","w1"),("a2","w3"),("a3","w4"),("b1","w2"),("b2","w3"),("b3","w4")]
    assert m["eye_marks"] == 6 and m["mark_density_per_junction"] == 3.0 and result.scene == R.Scene.from_dict(rooms_scene())
    # uncontracted (the same picture read without its open-floor style), the corridors meet the triangles' corners
    plain = R.redesign_b(R.Scene.from_dict(rooms_scene(open_flags=False))).metrics
    assert plain["junctions"] == 6 and plain["contracted_vertices"] == 0


def test_b_counts_a_pass_through_room_s_crossing_and_never_marks_a_chain_of_open_floor_alone():
    data = rooms_scene()
    # C becomes a room of its own (a mesh of paths c, c2, c3, c5, each to each, crossed between its two walkways): the
    # w1-w2 chain runs through it, its crossing the shortest drawn path c -> c2
    data["vertices"] += [{"id":"c2","xy":[340,40]},{"id":"c3","xy":[320,80]},{"id":"c5","xy":[320,20]}]
    data["ways"] = [w for w in data["ways"] if w["id"] != "w2"] + [
        {"id":k,"u":u,"v":v,"open":True} for k,u,v in [("C12","c","c2"),("C13","c","c3"),("C15","c","c5"),
                                                         ("C23","c2","c3"),("C25","c2","c5"),("C35","c3","c5")]] + [
        {"id":"w2","u":"c2","v":"b1"}]
    m = R.redesign_b(R.Scene.from_dict(data)).metrics
    chain = next(c for c in m["marked_chains"] if "w1" in c["ways"])
    assert chain["ways"] == ["w1","w2"] and chain["crossing"] == ["C12"]
    w = {x.id: x for x in R.Scene.from_dict(data).ways}
    assert chain["length_m"] == pytest.approx((w["w1"].length + w["C12"].length + w["w2"].length) * .05)
    # a junction-to-junction chain drawn as open floor alone is no passage
    only_open = rooms_scene()
    only_open["ways"] = [{**x, "open":True} if x["id"] == "w3" else x for x in only_open["ways"]]
    m = R.redesign_b(R.Scene.from_dict(only_open)).metrics
    assert ("w3",) not in {tuple(c["ways"]) for c in m["marked_chains"]}
