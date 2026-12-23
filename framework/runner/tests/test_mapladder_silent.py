"""A MapLadder area's silent maps (M0^-, ``mapladder_silent``, fw-64): the patch of a closure's chord, the mark (a light
grey fill with a one-direction hatch and a dashed outline, the words "not mapped" in a dark grey oblique at the largest
em that keeps them inside the patch, off its outline: the clean round's rule, the label inside its patch), its level of
its own (served with M0's warp and labels, its parse the manifest's), and how the closure record, the manifest and a
run read it. Offline, but for one test that reads N02's pinned maps from a store (MAPNAV_STAGE1_PROFILE)."""
from __future__ import annotations

import io
import json
import math
import os

import numpy as np
import pytest
from PIL import Image

from mapnav_runner import areas, inputs
from mapnav_runner import mapladder_closures as C
from mapnav_runner import mapladder_silent as S

CHORD = {"ends": [[-2.0, 1.0], [1.5, 1.0]], "way_direction": [-0.05, -1.0]}


def warp_file(tmp_path, size=(400, 360), s=0.05):
    doc = {"level": "L0", "world_frame": "isaac", "map_size_px": list(size), "type": "similarity",
           "params": {"s": s, "theta_deg": 0.0, "px0": [size[0] / 2, size[1] / 2], "w0": [0.0, 0.0]},
           "inverse_params": {"s_inv": 1 / s, "theta_deg": 0.0, "px0": [size[0] / 2, size[1] / 2], "w0": [0.0, 0.0]}}
    p = tmp_path / "warp.json"
    p.write_text(json.dumps(doc))
    from mapnav_runner import truth
    return truth.load_warp(p)


def picture(size=(400, 360)):
    """A map-like picture: a white page with orange wall lines, red door marks and grey floor dots."""
    w, h = size
    a = np.full((h, w, 3), 245, np.uint8)
    a[::9, :, :] = (232, 140, 40)                   # orange lines
    a[:, ::23, :] = (200, 40, 30)                   # red lines
    a[5::7, 3::7, :] = (150, 110, 90)               # floor dots
    return a


def png(a) -> bytes:
    buf = io.BytesIO()
    Image.fromarray(a, mode="RGB").save(buf, format="PNG")
    return buf.getvalue()


def test_the_patch_is_the_chord_wall_to_wall_into_each_solid_swept_along_the_way(tmp_path):
    corners, numbers = S.patch_world(CHORD)
    u = np.array([-0.05, -1.0]) / math.hypot(0.05, 1.0)
    h = min(max(3.5 / 2, 0.5), 3.0)
    A, B = np.array([-2.15, 1.0]), np.array([1.65, 1.0])
    want = [A - u * h, B - u * h, B + u * h, A + u * h]
    assert np.allclose(corners, want, atol=1e-9) and numbers["span_m"] == 3.5 and numbers["half_along_m"] == 1.75
    assert numbers["into_solid_m"] == S.INTO_SOLID_M == 0.15
    short = {"ends": [[0.0, 0.0], [0.4, 0.0]], "way_direction": [0.0, 1.0]}
    assert S.patch_world(short)[1]["half_along_m"] == S.HALF_ALONG_MIN_M          # clamped at 0.5 m
    with pytest.raises(S.SilentRefused, match="within 30 degrees"):
        S.patch_world({"ends": [[0.0, 0.0], [3.0, 0.0]], "way_direction": [1.0, 0.4]})
    warp = warp_file(tmp_path)
    px = S.patch_px(CHORD, warp)
    for (x, y), (u_, v_) in zip(corners, px):        # through the similarity warp: x right, y up on the page
        assert u_ == pytest.approx(200 + x / 0.05) and v_ == pytest.approx(180 - y / 0.05)


def test_the_mark_changes_the_patch_and_the_words_alone_in_greys_with_no_cross(tmp_path):
    """Every pixel whose centre lies inside the patch is the fill, the one-direction hatch or the dashed outline (then
    the words over them); no pixel outside the patch changes; the words are at the largest em whose ink lies inside the
    patch, every inked pixel's centre WORDS_INSET_PX (3 px) inside its edge (one em more does not fit); every colour of
    the mark is a grey (never orange or red); the hatch's lines all run one way (x - y constant: never a cross)."""
    import shapely
    from shapely.geometry import Polygon
    warp = warp_file(tmp_path)
    base = picture()
    corners = S.patch_px(CHORD, warp)
    out, rec = S.mark(base, corners, 20.0)
    poly = Polygon(corners)
    jj, ii = np.nonzero((out != base).any(axis=2))
    assert shapely.intersects_xy(poly, ii + 0.5, jj + 0.5).all()                 # nothing outside the patch changes
    assert rec["pixels"]["changed_outside_patch_px"] == 0 == rec["words"]["ink_outside_patch_px"]
    assert rec["pixels"]["farthest_changed_outside_patch_m"] == 0.0 and rec["words"]["inset_px"] == 3.0
    for colour in (S.FILL, S.HATCH, S.OUTLINE, S.TEXT):
        assert len(set(colour)) == 1                                   # a grey: R = G = B
    inside = S._inside(poly, base.shape[:2])
    ink = np.zeros(base.shape[:2], bool)
    words, middle = S.words_mask(rec["words"]["em_px"])
    placed, _ = S._place(words, middle, rec["centre_px"], base.shape[:2])
    ink = placed > 0
    clean = inside & ~ink
    greys = {S.FILL, S.HATCH, S.OUTLINE}
    assert {tuple(int(v) for v in out[j, i]) for j, i in zip(*np.nonzero(clean))} <= greys
    vv, uu = np.nonzero(clean & (out == np.array(S.HATCH, np.uint8)).all(axis=2))
    hatch_line = np.mod((uu + 0.5) - (vv + 0.5), S.HATCH_STEP_PX) < S.HATCH_WIDTH_PX
    near_edge = shapely.distance(poly.exterior, shapely.points(uu + 0.5, vv + 0.5)) <= S.OUTLINE_WIDTH_PX
    assert (hatch_line | near_edge).all() and hatch_line.sum() > 50
    inner = poly.buffer(-S.WORDS_INSET_PX, join_style="mitre")
    assert rec["words"]["lines"] == ["not", "mapped"] and S._outside_px(inner, ink) == 0
    bigger, middle = S.words_mask(rec["words"]["em_px"] + 1)
    placed, _ = S._place(bigger, middle, rec["centre_px"], base.shape[:2])
    assert S._outside_px(inner, placed > 0) > 0                                    # the largest em that fits
    assert rec["words"]["em_px"] >= S.EM_MIN_PX
    with pytest.raises(S.SilentRefused, match="fit nowhere inside the patch"):
        S.mark(base, [[10, 10], [12, 10], [12, 12], [10, 12]], 400.0)              # a patch too small for the words


def test_the_words_of_a_long_thin_patch_stay_inside_it(tmp_path):
    """A patch narrower than the words' old bound (the rule until the clean round let the words reach 0.5 m past the
    patch; N02's letters did, by 7 to 9 px): the words shrink until every inked pixel lies inside, 3 px off the edge."""
    from shapely.geometry import Polygon
    base = picture()
    corners = [[100.0, 150.0], [300.0, 165.0], [298.0, 200.0], [98.0, 185.0]]       # about 200 x 35 px, slanted
    out, rec = S.mark(base, corners, 20.0)
    poly = Polygon(corners)
    jj, ii = np.nonzero((out != base).any(axis=2))
    import shapely
    assert shapely.intersects_xy(poly, ii + 0.5, jj + 0.5).all() and rec["pixels"]["changed_outside_patch_px"] == 0
    assert rec["words"]["ink_outside_patch_px"] == 0 and rec["words"]["em_px"] < S.EM_MAX_PX


def test_a_silent_map_is_m0_s_picture_marked_and_the_same_bytes_again(tmp_path):
    warp = warp_file(tmp_path)
    m0 = png(picture())
    one, rec = S.render(m0, warp, CHORD)
    two, _ = S.render(m0, warp, CHORD)
    assert one == two and rec["m0"] == {"mode": "RGB", "size_px": [400, 360]}
    a = np.asarray(Image.open(io.BytesIO(one)).convert("RGB"))
    assert a.shape == (360, 400, 3) and (a != picture()).any(axis=2).sum() == rec["pixels"]["changed"]
    assert S.pixels_sha256(one) == S.pixels_sha256(png(a))
    with pytest.raises(S.SilentRefused, match="its warp's"):
        S.render(png(picture((300, 300))), warp, CHORD)


def block(level="L0s3", **over):
    return {"map": "M0 ...", "kind": S.KIND, "of": "L0", "closure": "e39", "valid": True,
            "files": {f"maps/{level}/map.png": {"sha256": "a" * 64, "bytes": 1, "pixels_sha256": "b" * 64}},
            "mark": {"words": {"ink_outside_patch_px": 0}, "pixels": {"changed_outside_patch_px": 0}},
            "rule": S.RULE, "pin_keys": {"code_sha256": "c" * 64}, **over}


def test_a_silent_level_whose_mark_reaches_outside_its_patch_is_refused(tmp_path):
    """The blocking check (the coordinator, 18 Dec: the label inside its patch, 0 px outside): a pin block whose mark
    records ink or changed pixels outside its patch, or records neither (a level pinned before the rule), is a
    problem of the block, and the level is not served."""
    outside = {"words": {"ink_outside_patch_px": 46}, "pixels": {"changed_outside_patch_px": 46}}
    for mark_ in (outside, {}, {"words": {"ink_outside_patch_px": 0}}):
        problems = S.block_problems("L0s3", block(mark=mark_))
        assert any("must lie inside its patch" in p for p in problems), mark_
        with pytest.raises(areas.AreaRefused, match="inside its patch"):
            S.level_files("mlX", {"files": {}, areas.SILENT_KEY: {"L0s3": block(mark=mark_)}}, tmp_path, "L0s3", None)
    assert S.block_problems("L0s3", block()) == []


@pytest.mark.skipif(not os.environ.get("MAPNAV_STAGE1_PROFILE"),
                    reason="needs a machine profile whose store holds mlN02 (MAPNAV_STAGE1_PROFILE)")
def test_n02_s_pinned_silent_maps_differ_from_m0_inside_their_patches_alone():
    """N02's pinned silent maps, from the store: each differs from M0's picture only in pixels whose centres lie inside
    its patch (patch_px), 0 outside; its pin block says the same. (The maps pinned at a10400ac fail: their words
    reached 7 to 9 px past the patch, 46 to 71 pixels each.)"""
    import shapely
    from shapely.geometry import Polygon
    from mapnav_runner import machine as machine_mod
    m = machine_mod.load(os.environ["MAPNAV_STAGE1_PROFILE"])
    manifest = areas.read_manifest("mlN02")
    folder = areas.root("mlN02", m, manifest)
    m0 = np.asarray(Image.open(folder / "maps/L0/map.png").convert("RGB"))
    assert manifest[areas.SILENT_KEY]
    for level, blk in sorted(manifest[areas.SILENT_KEY].items()):
        assert S.block_problems(level, blk) == []
        a = np.asarray(Image.open(folder / S.files_of(level)[0]).convert("RGB"))
        jj, ii = np.nonzero((a != m0).any(axis=2))
        inside = shapely.intersects_xy(Polygon(blk["mark"]["patch_px"]), ii + 0.5, jj + 0.5)
        assert len(jj) > 0 and int((~inside).sum()) == 0, (level, int((~inside).sum()))


def test_a_silent_level_is_a_level_of_its_own_its_block_checked_and_served_with_m0_s_warp(tmp_path):
    assert S.block_problems("L0s3", block()) == []
    assert S.block_problems("L0", block()) == ["'L0' is not a silent level (L0s<k>)"]
    assert any("must pin" in p for p in S.block_problems("L0s3", block(files={})))
    assert any("names the level it marks" in p for p in S.block_problems("L0s3", block(of="L1")))
    assert any("valid must be true" in p for p in S.block_problems("L0s3", block(valid=False)))
    manifest = {"files": {}, areas.SILENT_KEY: {"L0s3": block()}}
    got = S.level_files("mlX", manifest, tmp_path, "L0s3", {"key": "k" * 64, "topology_sha256": "t" * 64})
    assert got["map"] == tmp_path / "maps/L0s3/map.png" and got["warp"] == tmp_path / "truth/L0/warp.json"
    assert got["labels"] == tmp_path / "truth/L0/labels.json" and got["drawn_graph"] is None
    assert got["parse"].parent.name == "k" * 64 and got["parse"].name == "topology.json"
    assert S.level_files("mlX", manifest, tmp_path, "L0s3", None)["parse"] is None
    with pytest.raises(areas.AreaRefused):
        S.level_files("mlX", {"files": {}}, tmp_path, "L0s3", None)
    assert inputs.drawing_level("L0s3") == "L0" and inputs.drawing_level("L2") == "L2"
    assert inputs.parse_episode_id("area_mlN02-L0s3-dev-0011") == ("mlN02", "L0s3", "dev")


def test_a_manifest_pins_its_silent_levels_and_names_their_parses_beside_l0_to_l4():
    doc = json.loads((areas.REPO / "data" / "mapladder" / "area_mlN02.json").read_text())
    assert areas.manifest_problems(doc, "mlN02") == []                  # as committed, with its silent levels' texts
    doc.pop(areas.SILENT_KEY, None)
    doc.pop(areas.REDESIGN_KEY, None)
    doc["parses"] = {L: v for L, v in doc["parses"].items() if L in areas.LEVELS}
    drawn = doc.get(areas.DRAWN_KEY) or {}
    if set(drawn) - set(areas.LEVELS):                 # a drawn text of a level the manifest no longer has is refused
        assert any(p.startswith("drawn_parses must be null") for p in areas.manifest_problems(doc, "mlN02"))
        doc[areas.DRAWN_KEY] = {L: v for L, v in drawn.items() if L in areas.LEVELS}
    assert areas.manifest_problems(doc, "mlN02") == [] and areas.levels_of(doc) == areas.LEVELS
    ok = {**doc, areas.SILENT_KEY: {"L0s3": block()}, "parses": {**doc["parses"], "L0s3": None}}
    assert areas.manifest_problems(ok, "mlN02") == []
    assert areas.levels_of(ok) == (*areas.LEVELS, "L0s3") and areas.silent_levels(ok) == ["L0s3"]
    assert areas._pin_of("maps/L0s3/map.png", ok) == block()["files"]["maps/L0s3/map.png"]
    unnamed = {**ok, "parses": doc["parses"]}
    assert any(p.startswith("parses must name every level") for p in areas.manifest_problems(unnamed, "mlN02"))
    bad = {**ok, areas.SILENT_KEY: {"L0s3": block(kind="silent_plan")}}
    assert any("is not a silent_map block" in p for p in areas.manifest_problems(bad, "mlN02"))
    assert any(p.startswith("silent_levels must be null") for p in areas.manifest_problems(
        {**ok, areas.SILENT_KEY: {}}, "mlN02"))


def test_a_closure_marked_silent_gives_its_trips_rows_at_its_silent_level(tmp_path, monkeypatch):
    """The draft marks a closure ``silent`` (true, false or the level's own name); the record's closure names its silent
    level (L0s<k>, k its place in the record, or the name given); the draw's given trips of that closure take the level
    beyond the area's own."""
    from mapnav_runner import episode_draw as D
    assert C.silent_level_of(2) == "L0s3"
    draft = {"schema": C.DRAFT_SCHEMA, "area": "mlX", "design": {}, "trips": [
        {"slot": 7, "set": "pilot", "start": "n1", "goal": "lm", "closure": "c1", "level": 3, "level_source": {}}],
        "closures": [{"id": "c1", "way": "e1", "chord": {}, "silent": "yes"}]}
    assert any("silent is true, false or a silent level's name" in p for p in C._draft_problems(draft, "mlX"))
    draft["closures"][0]["silent"] = True
    assert C._draft_problems(draft, "mlX") == []
    rec = {"schema": C.SCHEMA, "area": "mlX", "design": {}, "slab_rule": {}, "ground": {}, "w0": {},
           "closures": [{"id": "c0", "world": {"file": "w0.json", "world_sha256": "0" * 64}},
                        {"id": "c1", "silent": {"level": "L0s2"}, "world": {"file": "w1.json", "world_sha256": "1" * 64}}],
           "trips": [{"id": "n0-lm", "slot": 7, "set": "pilot", "start": "n0", "goal": "lm", "closure": "c0",
                      "level": 3, "worlds": {"W_c": {"world_sha256": "0" * 64}}},
                     {"id": "n1-lm", "slot": 8, "set": "pilot", "start": "n1", "goal": "lm", "closure": "c1",
                      "level": 3, "worlds": {"W_c": {"world_sha256": "1" * 64}}}]}
    monkeypatch.setattr(C, "REPO", tmp_path)
    monkeypatch.setattr(C, "DATA", tmp_path / "data")
    C.record_path("mlX").parent.mkdir(parents=True)
    C.record_path("mlX").write_bytes(C.json_bytes(rec))
    doc = C.given_trips("mlX")
    assert D.given_problems(doc, "mlX") == []
    assert [(t["slot"], t["levels"]) for t in doc["trips"]] == [(7, []), (8, ["L0s2"])]


def test_a_run_on_a_silent_level_is_a_row_of_its_own():
    from mapnav_runner import episode
    from mapnav_runner.episode import RunSpec, row_label
    base = dict(design="mip_nav", run_name="r", setting="U", purpose="comparison", mode="dry", models={})
    m0 = RunSpec(episode_id="area_mlN02-L0-dev-0011", **base)
    silent = RunSpec(episode_id="area_mlN02-L0s3-dev-0011", **base)
    assert row_label(m0) is None and row_label(silent) == episode.SILENT_MAP_ROW_LABEL == "silent map"
    blank = RunSpec(episode_id="area_mlN02-L0s3-dev-0011", options={"map_condition": "blank"}, **base)
    assert row_label(blank) == "blank map, silent map"


def test_the_free_floor_places_a_slot_s_silent_level_row_after_the_area_s_levels():
    """The draw's rows on the free floor keep each slot's L0-L4 rows in their order, a silent level's after them."""
    from mapnav_runner import free_floor
    shuffled = ["L0s3", "L4", "L0", "L2", "L1", "L3"]
    assert sorted(shuffled, key=free_floor.level_order) == ["L0", "L1", "L2", "L3", "L4", "L0s3"]
