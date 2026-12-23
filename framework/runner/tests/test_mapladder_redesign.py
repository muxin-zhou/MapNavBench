"""A MapLadder area's redesigned levels (mapladder_redesign; MAINTAINING 5.62, DECISIONS O114): L3A, M3 redrawn by
redesign_a/1 from L3's public drawn scene, a map level of its own, pinned, served with L3's warp and labels, its rows
derived from L3's."""
from __future__ import annotations

import hashlib
import inspect
import io
import json

import pytest
from PIL import Image

from mapnav_runner import areas, inputs
from mapnav_runner import mapladder_redesign as R

SIZE = (400, 300)
TEST_AREAS = ("mlBUDAPEST1", "mlI13", "mlT1", "mlD", "mlI24", "mlI36")    # Round 1's six (O114)


def toy_graph():
    """A drawn graph with a junction, a short dead end, a self-loop and private fields the scene must not copy."""
    nodes = [{"id": "a", "uv": [20, 150], "gstar": "g1", "true_xy": [1, 2]}, {"id": "j", "uv": [200, 150]},
             {"id": "b", "uv": [380, 150]}, {"id": "c", "uv": [200, 20]}, {"id": "s", "uv": [205, 160]},
             {"id": "o", "uv": [300, 250]}]
    edges = [{"id": "e1", "u": "a", "v": "j", "polyline_px": [[20, 150], [110, 150], [110, 150], [200, 150]],
              "gstar_edges": ["x"]},
             {"id": "e2", "u": "j", "v": "b", "polyline_px": [[200, 150], [380, 150]]},
             {"id": "e3", "u": "j", "v": "c", "polyline_px": [[200, 150], [200, 20]]},
             {"id": "e4", "u": "j", "v": "s", "polyline_px": [[200, 150], [205, 160]]},
             {"id": "e5", "u": "b", "v": "o", "polyline_px": [[380, 150], [300, 250]]},
             {"id": "e6", "u": "o", "v": "o", "polyline_px": [[300, 250], [320, 280], [280, 280], [300, 250]]}]
    return {"nodes": nodes, "edges": edges, "branch_sets": {"j": 3}}


def toy_labels():
    return {"labels": [{"label_id": 2, "text": "Far hall", "page_box_px": [390, 0, 400, 4]},
                       {"label_id": 1, "text": "Garden", "page_box_px": [100, 130, 130, 140], "target": "lm_1"}]}


def toy_store(tmp_path):
    """A store folder holding L3's scene inputs and a manifest pinning them."""
    folder = tmp_path / "area_mlX"
    files = {"truth/L3/drawn_graph.json": json.dumps(toy_graph()).encode(),
             "truth/L3/labels.json": json.dumps(toy_labels()).encode()}
    buf = io.BytesIO()
    Image.new("RGB", SIZE, "white").save(buf, format="PNG")
    files["maps/L3/map.png"] = buf.getvalue()
    pins = {}
    for rel, raw in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(raw)
        pins[rel] = {"from": "x/" + rel, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {"area": "mlX", "split": "dev", "dataset": {"config": "outdoor_default"}, "files": pins,
                "derived": {}, "episodes": None, "requests": None, "parses": {}}
    return folder, manifest


def test_the_scene_is_the_drawing_s_public_geometry_and_labels_and_nothing_private():
    scene, report = R.drawn_scene(toy_graph(), toy_labels(), SIZE, "outdoor")
    text = json.dumps(scene)
    for private in ("gstar", "true_xy", "branch_sets", "lm_1", "target"):
        assert private not in text, private
    ids = {v["id"] for v in scene["vertices"]}
    assert "e6_mid" in ids and report["loops_split"] == 1                       # a self-loop split at its middle
    e1 = next(w for w in scene["ways"] if w["id"].startswith("e1"))
    assert all(p != q for p, q in zip(e1["points"], e1["points"][1:]))         # repeated points dropped
    garden = next(v for v in scene["vertices"] if v.get("label") == "Garden")
    assert garden["id"] == "lab0" and garden["xy"] == [115.0, 150.0]         # attached at its foot on e1, e1 split
    assert {w["id"] for w in scene["ways"]} >= {"e1_lab0a", "e1_lab0b"}
    far = next(v for v in scene["vertices"] if v.get("label") == "Far hall")
    assert far["id"] == "lab1" and far["xy"] == far["label_xy"]                # beyond 0.15 x diagonal: isolated
    assert report["labels"] == 2 and report["labels_on_ways"] == 1 and report["labels_isolated"] == 1
    exits = {v["id"] for v in scene["vertices"] if v.get("frame_exit")}
    assert exits == {"a", "c"} and report["frame_exits"] == 2                  # one way's ends at the ways' box
    assert scene["environment"] == "outdoor" and "m_per_px" not in scene
    assert not any("open" in w for w in scene["ways"])                          # L3A's scene carries no style
    graph = toy_graph()
    graph["edges"][1]["kind"] = "open_area"
    with_open, _ = R.drawn_scene(graph, toy_labels(), SIZE, "outdoor", open_ways=True)
    assert [w["id"] for w in with_open["ways"] if w.get("open")] == ["e2"]      # the dotted path across open floor


def test_l3a_is_m3_redrawn_by_redesign_a_checked_and_the_same_bytes_again(tmp_path):
    folder, manifest = toy_store(tmp_path)
    png, record = R.make("L3A", folder, manifest)
    again, _ = R.make("L3A", folder, manifest)
    assert png == again and Image.open(io.BytesIO(png)).size == SIZE
    assert record["checks"]["T1"]["pass"] and record["checks"]["T2"]["pass"]
    assert record["checks"]["T2"]["max_change_px"] == 0.0
    assert record["metrics"]["stubs_pruned"] == 1 and record["metrics"]["protected_paths_unchanged"] is True
    assert "Garden" not in json.dumps(record) and "Far hall" not in json.dumps(record)    # counts only, no text
    (folder / "truth/L3/labels.json").write_text("{}")
    with pytest.raises(areas.AreaRefused):                                       # its inputs are checked
        R.make("L3A", folder, manifest)
    with pytest.raises(R.RedesignRefused):
        R.make("L2A", folder, manifest)


def test_the_pass_is_blind_to_trips_goals_and_closures():
    """Stage 2's T4: nothing of a trip can reach the picture: the scene builder and the maker take no such input."""
    assert list(inspect.signature(R.make).parameters) == ["level", "folder", "manifest"]
    assert list(inspect.signature(R.drawn_scene).parameters) == ["drawn_graph", "labels", "size", "environment",
                                                                 "open_ways"]
    assert R.scene_inputs("L3A") == ("truth/L3/drawn_graph.json", "truth/L3/labels.json", "maps/L3/map.png")


def test_a_failed_check_refuses_the_picture(tmp_path, monkeypatch):
    folder, manifest = toy_store(tmp_path)
    monkeypatch.setattr(R, "checks", lambda *a: {"T1": {"pass": False}, "T2": {"pass": True}})
    with pytest.raises(R.RedesignRefused, match="checks failed"):
        R.make("L3A", folder, manifest)


def block(**over):
    return {"map": "M3 ...", "kind": R.KIND, "of": "L3", "rule": "redesign_a/1", "valid": True,
            "files": {"maps/L3A/map.png": {"sha256": "a" * 64, "bytes": 1, "pixels_sha256": "b" * 64}},
            "redesign": {"checks": {"T1": {"pass": True}, "T2": {"pass": True}}},
            "pin_keys": {"code_sha256": "c" * 64}, **over}


def test_a_redesigned_level_is_a_level_of_its_own_its_block_checked_and_served_with_l3_s_warp(tmp_path):
    assert R.block_problems("L3A", block()) == []
    assert R.block_problems("L3", block()) and R.block_problems("L3A", block(kind="silent_map"))
    assert any("must pin" in p for p in R.block_problems("L3A", block(files={})))
    assert any("names the level it redraws" in p for p in R.block_problems("L3A", block(of="L2")))
    assert any("names the level it redraws" in p for p in R.block_problems("L3A", block(rule="redesign_b/1")))
    assert any("valid must be true" in p for p in R.block_problems("L3A", block(valid=False)))
    assert any("checks T1 and T2" in p for p in R.block_problems("L3A", block(redesign={"checks": {}})))
    manifest = {"files": {}, areas.REDESIGN_KEY: {"L3A": block()}}
    got = R.level_files("mlX", manifest, tmp_path, "L3A", {"key": "k" * 64, "topology_sha256": "t" * 64})
    assert got["map"] == tmp_path / "maps/L3A/map.png" and got["warp"] == tmp_path / "truth/L3/warp.json"
    assert got["labels"] == tmp_path / "truth/L3/labels.json" and got["drawn_graph"] is None
    assert got["parse"].parent.name == "k" * 64 and got["parse"].name == "topology.json"
    assert R.level_files("mlX", manifest, tmp_path, "L3A", None)["parse"] is None
    with pytest.raises(areas.AreaRefused):
        R.level_files("mlX", {"files": {}}, tmp_path, "L3A", None)
    assert inputs.drawing_level("L3A") == "L3"
    assert inputs.parse_episode_id("area_mlD-L3A-test-0007") == ("mlD", "L3A", "test")


def test_a_manifest_pins_its_redesigned_levels_and_names_their_parses_beside_l0_to_l4():
    doc = json.loads((areas.REPO / "data" / "mapladder" / "area_mlA.json").read_text())
    assert areas.REDESIGN_KEY not in doc and areas.levels_of(doc) == areas.LEVELS
    ok = {**doc, areas.REDESIGN_KEY: {"L3A": block()}, "parses": {**doc["parses"], "L3A": None}}
    assert areas.manifest_problems(ok, "mlA") == []
    assert areas.levels_of(ok) == (*areas.LEVELS, "L3A") and areas.redesign_levels(ok) == ["L3A"]
    assert areas._pin_of("maps/L3A/map.png", ok) == block()["files"]["maps/L3A/map.png"]
    assert "./mapnav area redesign mlA" in areas.remedy("maps/L3A/map.png", ok)
    unnamed = {**ok, "parses": doc["parses"]}
    assert any(p.startswith("parses must name every level") for p in areas.manifest_problems(unnamed, "mlA"))
    assert any("is not a redesign_map block" in p for p in areas.manifest_problems(
        {**ok, areas.REDESIGN_KEY: {"L3A": block(kind="x")}}, "mlA"))
    assert any(p.startswith("redesign_levels must be null") for p in areas.manifest_problems(
        {**ok, areas.REDESIGN_KEY: {}}, "mlA"))


def test_its_rows_are_l3_s_rows_but_for_the_level_s_own_fields():
    from mapnav_runner import ladder
    l3 = {"episode_id": "area_mlX-L3-test-0007", "map_level": "L3", "slot": 7, "goal": {"name": "G"},
          "public": {"episode_id": "area_mlX-L3-test-0007", "map_level": "L3", "request": "r"}}
    l2 = {**l3, "episode_id": "area_mlX-L2-test-0007", "map_level": "L2",
          "public": {**l3["public"], "episode_id": "area_mlX-L2-test-0007", "map_level": "L2"}}
    manifest = {areas.REDESIGN_KEY: {"L3A": block()}}
    (row,) = R.rows(manifest, [l2, l3])
    assert row["episode_id"] == row["public"]["episode_id"] == "area_mlX-L3A-test-0007"
    assert row["map_level"] == row["public"]["map_level"] == "L3A" and l3["map_level"] == "L3"
    assert ladder.row_differences({"L3": l3, "L3A": row}) == []                  # LEVEL_FIELDS alone differ
    assert R.rows({}, [l2, l3]) == []
    with pytest.raises(R.RedesignRefused):
        R.row_of(l2, "L3A")


def test_a_run_on_a_redesigned_level_is_a_row_of_its_own():
    from mapnav_runner.episode import RunSpec, row_label
    base = dict(design="mip_nav", run_name="r", setting="U", purpose="comparison", mode="dry", models={})
    assert row_label(RunSpec(episode_id="area_mlD-L3-test-0007", **base)) is None
    assert row_label(RunSpec(episode_id="area_mlD-L3A-test-0007", **base)) == R.ROW_LABELS["redesign_a/1"] == \
        "redesign A"


def test_the_pin_keys_name_only_definitions_the_toolkit_pass_has():
    from mapnav_runner.bim_episodes import top_level_names
    text = (areas.REPO / R.TOOLKIT_PASS).read_text()
    for rule, names in R.TOOLKIT_NAMES.items():
        assert set(names) <= set(top_level_names(text)), rule
    assert set(R.TOOLKIT_NAMES) == {spec["rule"] for spec in R.REDESIGNS.values()}


def test_the_six_round_1_test_areas_pin_m3a_with_its_checks_passed_and_its_parse_named():
    """M3^A of the pinned L3, checked; its parse named, but for an L3 the clean round drew again (engine 1.8.1): that
    L3A is made again from the new L3 and has no reading (L3A is not part of the clean round, KNOWN_GAPS)."""
    unread = []
    for area in TEST_AREAS:
        doc = areas.read_manifest(area)
        assert areas.redesign_levels(doc) == ["L3A"], area
        b = doc[areas.REDESIGN_KEY]["L3A"]
        assert R.block_problems("L3A", b) == [] and b["redesign"]["metrics"]["protected_paths_unchanged"], area
        assert b["pin_keys"]["inputs"]["maps/L3/map.png"] == doc["files"]["maps/L3/map.png"]["sha256"], area
        parse = doc["parses"]["L3A"]
        if doc["files"]["truth/L3/drawn_graph.json"].get("engine"):
            assert parse is None, area
            unread.append(area)
            continue
        assert parse is not None and len(parse["topology_sha256"]) == 64, area
        entry = areas.REPO / "framework/toolkit/src/mapnav_toolkit/map_parses" / parse["key"]
        assert hashlib.sha256((entry / "topology.json").read_bytes()).hexdigest() == parse["topology_sha256"], area
        key = json.loads((entry / "entry.json").read_text())["key"]
        assert key["map_image_sha256"] == b["files"]["maps/L3A/map.png"]["sha256"], area
    # every one of the six: BUDAPEST1's L3 too is drawn again (engine 1.8.1) since cr/maps' f953bb7a
    assert sorted(unread) == ["mlBUDAPEST1", "mlD", "mlI13", "mlI24", "mlI36", "mlT1"]


def toy_store_l0(tmp_path):
    """A store folder holding L0's scene inputs (including warp.json) and a manifest pinning them."""
    folder = tmp_path / "area_mlB"
    graph = toy_graph()
    graph["edges"][1]["kind"] = "open_area"
    warp = {"type": "similarity", "map_size_px": list(SIZE),
            "params": {"s": 0.05, "theta_deg": 0.0, "px0": [200.0, 150.0], "w0": [0.0, 0.0]}}
    files = {"truth/L0/drawn_graph.json": json.dumps(graph).encode(),
             "truth/L0/labels.json": json.dumps(toy_labels()).encode(),
             "truth/L0/warp.json": json.dumps(warp).encode()}
    buf = io.BytesIO()
    Image.new("RGB", SIZE, "white").save(buf, format="PNG")
    files["maps/L0/map.png"] = buf.getvalue()
    pins = {}
    for rel, raw in files.items():
        (folder / rel).parent.mkdir(parents=True, exist_ok=True)
        (folder / rel).write_bytes(raw)
        pins[rel] = {"from": "x/" + rel, "sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    manifest = {"area": "mlB", "split": "dev", "dataset": {"config": "indoor_grscenes"}, "files": pins,
                "derived": {}, "episodes": None, "requests": None, "parses": {}}
    return folder, manifest


def test_l0b_is_m0_overlaid_by_redesign_b_checked_and_labelled_its_own_row(tmp_path):
    from mapnav_runner.episode import RunSpec, row_label
    folder, manifest = toy_store_l0(tmp_path)
    assets, record = R.make_assets("L0B", folder, manifest)
    png, record2 = R.make("L0B", folder, manifest)
    assert assets["png"] == png and record == record2 and Image.open(io.BytesIO(png)).size == SIZE
    assert record["checks"]["T1"]["pass"] and record["checks"]["T2"]["pass"]
    assert record["checks"]["T1"]["outside_mask"] == 0 and len(record["svg_sha256"]) == 64
    assert "Garden" not in json.dumps(record) and "Far hall" not in json.dumps(record)
    assert R.scene_inputs("L0B") == ("truth/L0/drawn_graph.json", "truth/L0/labels.json",
                                     "maps/L0/map.png", "truth/L0/warp.json")
    assert inputs.drawing_level("L0B") == "L0"
    assert inputs.parse_episode_id("area_mlN02-L0B-dev-0011") == ("mlN02", "L0B", "dev")
    base = dict(design="mip_nav", run_name="r", setting="U", purpose="comparison", mode="dry", models={})
    assert row_label(RunSpec(episode_id="area_mlN02-L0B-dev-0011", **base)) == R.ROW_LABELS["redesign_b/1"] == \
        "redesign B"
    b = R.pin_block("L0B", png, record, R.pin_keys("L0B", manifest))
    assert R.block_problems("L0B", b) == []
