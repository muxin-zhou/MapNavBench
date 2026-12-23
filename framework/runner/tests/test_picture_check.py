"""The post-run picture check (``mapnav_runner.picture_check``): each distinct picture a frontier call was sent is the
input map (bytes), a frame the simulator rendered (decoded pixels against the truth dump's hash), the framework's JPEG
of such a frame (made from a PNG in the method's records that is itself a rendered frame), unverified (a crop, a
drawn picture, a JPEG of another quality, a picture whose PNG source the method made up) or missing; a marked
camera picture (owner decision O55) is such a JPEG with its mark drawn, traced through the words beside it."""
import hashlib
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image

from mapnav_agent.pictures import VIEW_JPEG_QUALITY, jpeg_bytes, mark_file, mark_view, marked_jpeg, to_jpeg
from mapnav_eval.hashing import pixels_sha256
from mapnav_runner import picture_check


def _png(path: Path, pixels: np.ndarray) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray(pixels, mode="RGB").save(path, format="PNG")
    return path


def _frame(seed: int) -> np.ndarray:
    return np.random.default_rng(seed).integers(0, 256, size=(12, 16, 3), dtype=np.uint8)


def _call(method: Path, n: int, paths) -> None:
    folder = method / "trip" / "calls" / f"{n:04d}"
    folder.mkdir(parents=True)
    (folder / "request.json").write_text(json.dumps({"sent_image_paths": [str(p) for p in paths]}))


def test_each_picture_sent_is_traced_to_the_map_or_a_rendered_frame(tmp_path):
    method, truth = tmp_path / "method", tmp_path / "trace" / "episode_truth.json"
    rendered = [_frame(1), _frame(2), _frame(3)]
    truth.parent.mkdir(parents=True)
    truth.write_text(json.dumps({"frames": [{"index": i, "rgb_sha256": pixels_sha256(12, 16, f.tobytes())}
                                            for i, f in enumerate(rendered)]}))
    map_png = _png(tmp_path / "inputs" / "level_map.png", _frame(9))                   # the map by its bytes, not name
    drawn = _png(method / "drawn" / "map.png", _frame(10))                                # a drawn picture named map.png
    view = _png(method / "memory" / "views" / "0" / "front.png", rendered[0])           # a stop's stored view
    jpeg = to_jpeg(view, view.with_suffix(".jpg"))                                       # what hm4 sends
    capture = _png(method / "ledger" / "images" / "c2.png", rendered[1])                 # the run ledger's capture
    other_name = method / "walker" / "0001" / "left.jpg"                                  # a JPEG named otherwise
    other_name.parent.mkdir(parents=True)
    other_name.write_bytes(jpeg_bytes(capture))
    crop = _png(method / "zoom" / "crop.png", rendered[2][2:8, 3:9].copy())               # a zoom crop
    made_up = _png(method / "memory" / "views" / "0" / "fake.png", _frame(7))             # not a rendered frame
    fake_jpeg = to_jpeg(made_up, made_up.with_suffix(".jpg"))
    low = method / "memory" / "views" / "0" / "low.jpg"
    Image.open(view).convert("RGB").save(low, "JPEG", quality=VIEW_JPEG_QUALITY - 30)
    _call(method, 1, [map_png, jpeg, view, drawn])
    _call(method, 2, [jpeg, other_name, crop, fake_jpeg, low, tmp_path / "gone.png"])
    result = picture_check.check(method, truth, hashlib.sha256(map_png.read_bytes()).hexdigest())
    kinds = {Path(r["file"]).name: r["kind"] for r in result["pictures"]}
    assert kinds == {"level_map.png": "map", "map.png": "unverified", "front.jpg": "frame_jpeg", "front.png": "frame", "left.jpg": "frame_jpeg",
                     "crop.png": "unverified", "fake.jpg": "unverified", "low.jpg": "unverified",
                     "gone.png": "missing"}
    counts = result["counts"]
    assert (counts["sent"], counts["map"], counts["frame"], counts["frame_jpeg"], counts["unverified"],
            counts["missing"], counts["frames_hashed"]) == (9, 1, 1, 2, 4, 1, 3)
    assert sorted(Path(f).name for f in counts["unverified_files"]) == ["crop.png", "fake.jpg", "low.jpg", "map.png"]
    assert result["jpeg_quality"] == VIEW_JPEG_QUALITY and 0 < result["jpeg_trials"] <= picture_check.MAX_JPEG_TRIALS


def test_a_marked_frame_is_traced_through_its_mark(tmp_path):
    """A JPEG with a mark's words beside it (owner decision O55: our_mip's look and direction drawn in each camera
    picture) is the framework's JPEG of a rendered frame with that mark drawn on it: frame_jpeg, its row naming the
    mark. Words that say another mark, words no mark may say, and a marked JPEG without its words stay unverified."""
    method, truth = tmp_path / "method", tmp_path / "trace" / "episode_truth.json"
    rendered = [np.random.default_rng(seed).integers(0, 256, size=(90, 160, 3), dtype=np.uint8) for seed in (1, 2)]
    truth.parent.mkdir(parents=True)                # frames of a view's shape: each mark covers only its corner
    truth.write_text(json.dumps({"frames": [{"index": i, "rgb_sha256": pixels_sha256(90, 160, f.tobytes())}
                                            for i, f in enumerate(rendered)]}))
    looks = method / "looks" / "L3"
    marked = marked_jpeg(_png(looks / "front_b000.png", rendered[0]), "look 3: ahead", looks / "front_b000.jpg")
    other = marked_jpeg(_png(looks / "front_b090.png", rendered[1]), "look 3: right", looks / "front_b090.jpg")
    mark_file(other).write_text("look 3: left\n")                     # words that say another mark
    bare = looks / "front_b180.jpg"                                     # a marked JPEG without its words
    bare.write_bytes(jpeg_bytes(mark_view(_png(looks / "front_b180.png", rendered[0]), "look 3: behind")))
    leaky = marked_jpeg(_png(looks / "front_b270.png", rendered[1]), "look 3: left", looks / "front_b270.jpg")
    mark_file(leaky).write_text("ref_front_node 301.12 77.4\n")       # words no mark may say
    _call(method, 1, [marked, other, bare, leaky])
    result = picture_check.check(method, truth, None)
    rows = {Path(r["file"]).name: r for r in result["pictures"]}
    assert {name: row["kind"] for name, row in rows.items()} == {
        "front_b000.jpg": "frame_jpeg", "front_b090.jpg": "unverified", "front_b180.jpg": "unverified",
        "front_b270.jpg": "unverified"}
    assert rows["front_b000.jpg"]["mark"] == "look 3: ahead" and not any("mark" in rows[name] for name in (
        "front_b090.jpg", "front_b180.jpg", "front_b270.jpg"))
    assert (result["counts"]["frame_jpeg"], result["counts"]["unverified"]) == (1, 3)


def test_without_frame_hashes_only_the_map_is_verified(tmp_path):
    method = tmp_path / "method"
    view = _png(method / "views" / "a.png", _frame(1))
    map_png = _png(tmp_path / "map.png", _frame(2))
    _call(method, 1, [map_png, view, to_jpeg(view, view.with_suffix(".jpg"))])
    result = picture_check.check(method, tmp_path / "no_truth.json", hashlib.sha256(map_png.read_bytes()).hexdigest())
    assert result["counts"]["frames_hashed"] == 0 and result["counts"]["map"] == 1
    assert result["counts"]["unverified"] == 2 and result["jpeg_trials"] == 0


def test_the_jpeg_a_model_is_sent_is_the_encoding_the_check_makes(tmp_path):
    """One home of the encoding: to_jpeg writes jpeg_bytes, byte for byte."""
    view = _png(tmp_path / "v.png", _frame(4))
    assert to_jpeg(view, tmp_path / "v.jpg").read_bytes() == jpeg_bytes(view)
    buffer = io.BytesIO()
    Image.open(view).convert("RGB").save(buffer, "JPEG", quality=VIEW_JPEG_QUALITY)
    assert buffer.getvalue() == jpeg_bytes(view)


def test_the_jpeg_trials_go_to_the_likeliest_sources_first(tmp_path, monkeypatch):
    """A long run's records hold far more PNGs than ``MAX_JPEG_TRIALS`` encodings (a 500-step hm_rd trip keeps
    thousands of frames in its run ledger), so the check tries the likeliest source first: the same stem in the
    JPEG's own folder (hm4's and hm_lg's view beside its JPEG), then the ledger's capture nearest in time to the JPEG
    (hm_rd's capture JPEG, written just after the ledger keeps its PNG). With the bound at 2 encodings, each JPEG
    here is still traced, where any other order would spend the bound on the wrong sources first."""
    import os
    monkeypatch.setattr(picture_check, "MAX_JPEG_TRIALS", 2)
    method, truth = tmp_path / "method", tmp_path / "trace" / "episode_truth.json"
    rendered = [_frame(20 + i) for i in range(12)]
    truth.parent.mkdir(parents=True)
    truth.write_text(json.dumps({"frames": [{"index": i, "rgb_sha256": pixels_sha256(12, 16, f.tobytes())}
                                            for i, f in enumerate(rendered)]}))
    # hm4's layout: every stop's views are front.png; the sent JPEG is the last stop's, beside its PNG
    views = [_png(method / "memory" / "views" / str(i) / "front.png", rendered[i]) for i in range(6)]
    beside = to_jpeg(views[-1], views[-1].with_suffix(".jpg"))
    # hm_rd's layout: the ledger keeps PNGs by hash name; the sent capture JPEG is written just after its PNG
    ledger = [_png(method / "ledger" / "images" / f"{i:02d}.png", rendered[6 + i]) for i in range(6)]
    for i, png in enumerate(ledger):
        os.utime(png, (1000.0 + 100 * i, 1000.0 + 100 * i))
    capture = method / "trip" / "captures" / "0" / "front_b000.jpg"     # its source sorts last by name
    capture.parent.mkdir(parents=True)
    capture.write_bytes(jpeg_bytes(ledger[-1]))
    os.utime(capture, (1000.0 + 100 * 5 + 1, 1000.0 + 100 * 5 + 1))
    _call(method, 1, [beside])
    _call(method, 2, [capture])
    result = picture_check.check(method, truth, None)
    assert {Path(r["file"]).name: r["kind"] for r in result["pictures"]} == {
        "front.jpg": "frame_jpeg", "front_b000.jpg": "frame_jpeg"}, result
    assert result["jpeg_trials"] == 2, result


def _view_frames(tmp_path, n=3):
    """Frames of a camera's shape (72 x 128, so a 64 x 36 view is their fit) and their truth dump."""
    rendered = [np.random.default_rng(40 + i).integers(0, 256, size=(72, 128, 3), dtype=np.uint8) for i in range(n)]
    truth = tmp_path / "trace" / "episode_truth.json"
    truth.parent.mkdir(parents=True, exist_ok=True)
    truth.write_text(json.dumps({"frames": [{"index": i, "rgb_sha256": pixels_sha256(72, 128, f.tobytes())}
                                            for i, f in enumerate(rendered)]}))
    return rendered, truth


def _fitted_view(looks, name, pixels, mark, size=(64, 36)):
    """A view as mip_nav sends it (env.look): the stored frame, fitted to the view size (``fitted``), its mark drawn
    and encoded (``marked_jpeg``)."""
    from mapnav_agent.pictures import fitted
    png = _png(looks / f"{name}.png", pixels)
    small = fitted(png, size, png.with_name(f"{name}.{size[0]}x{size[1]}.png"))
    return marked_jpeg(small, mark, small.with_suffix(".jpg"))


def test_a_view_fitted_to_the_view_size_is_traced_to_its_frame(tmp_path):
    """J3: mip_nav's views are each frame fitted to the view size (640 x 360 of 1280 x 720), marked, then encoded;
    the check fits the frame by the same rule (``fit_image``), draws the mark, encodes it, and matches: frame_jpeg,
    its row naming ``fitted``. Control: the JPEG at the frame's own size still matches without ``fitted``. A frame
    resized by another rule (NEAREST), one pixel changed, a view swapped for another frame's (its words kept) and a
    picture that is no frame at all stay unverified, and are named."""
    rendered, truth = _view_frames(tmp_path, 3)
    method = tmp_path / "method"
    looks = method / "looks" / "L1"
    good = _fitted_view(looks, "front_b000", rendered[0], "look 1: ahead")
    full = marked_jpeg(_png(method / "full" / "front_b090.png", rendered[1]), "look 1: right",
                       method / "full" / "front_b090.jpg")
    other_rule = looks / "front_b180.64x36.jpg"
    _png(looks / "front_b180.png", rendered[2])
    other_rule.write_bytes(jpeg_bytes(mark_view(Image.fromarray(rendered[2]).resize((64, 36), Image.Resampling.NEAREST),
                                                "look 1: behind")))
    mark_file(other_rule).write_text("look 1: behind\n")
    sent = np.asarray(Image.open(good).convert("RGB")).copy()
    sent[20, 40] = 255 - sent[20, 40]                                  # one pixel of the sent picture changed
    one_pixel = method / "doctored" / "front_b000.64x36.jpg"
    one_pixel.parent.mkdir(parents=True)
    one_pixel.write_bytes(jpeg_bytes(Image.fromarray(sent)))
    mark_file(one_pixel).write_text("look 1: ahead\n")
    elsewhere = np.random.default_rng(77).integers(0, 256, size=(72, 128, 3), dtype=np.uint8)   # another run's frame
    swapped = _fitted_view(method / "swapped", "front_b270", elsewhere, "look 1: left")
    _png(swapped.parent / "front_b270.png", rendered[2])         # its stem now names a frame of this run
    no_frame = _fitted_view(method / "made_up", "front_b000",
                            np.random.default_rng(99).integers(0, 256, size=(72, 128, 3), dtype=np.uint8),
                            "look 1: ahead")
    _call(method, 1, [good, full, other_rule, one_pixel, swapped, no_frame])
    result = picture_check.check(method, truth, None)
    rows = {r["file"]: r for r in result["pictures"]}
    assert rows["looks/L1/front_b000.64x36.jpg"]["kind"] == "frame_jpeg"
    assert rows["looks/L1/front_b000.64x36.jpg"]["fitted"] is True
    assert rows["full/front_b090.jpg"]["kind"] == "frame_jpeg" and "fitted" not in rows["full/front_b090.jpg"]
    bad = ["looks/L1/front_b180.64x36.jpg", "doctored/front_b000.64x36.jpg", "swapped/front_b270.64x36.jpg",
           "made_up/front_b000.64x36.jpg"]
    assert [rows[name]["kind"] for name in bad] == ["unverified"] * 4
    assert sorted(result["counts"]["unverified_files"]) == sorted(bad)
    assert (result["counts"]["frame_jpeg"], result["counts"]["unverified"]) == (2, 4)


def test_the_map_as_sent_is_verified_by_its_rule_and_a_map_resized_otherwise_is_not(tmp_path):
    """J3: the map a harness sends through ``map_picture`` (setting U: scaled to ``map_sent_size`` and encoded as the
    map JPEG; setting K: the start arrow from the run's start pose drawn first; a blank run's white picture) is made
    again from the run's input map and verified (``map``, its row naming the rule). The map resized by another size,
    the arrow at another pose, and a blank picture in a run that is not blank stay unverified."""
    from mapnav_agent.pictures import map_picture, map_jpeg
    big = np.random.default_rng(5).integers(0, 256, size=(1760, 2000, 3), dtype=np.uint8)
    map_png = _png(tmp_path / "inputs" / "map.png", big)                   # larger than map_sent_size: it is scaled
    pose = {"fx": 0.4, "fy": 0.6, "heading_map_deg": 30.0}
    method = tmp_path / "method"
    u = Path(map_picture(map_png, None, method / "u")["sent"])
    k = Path(map_picture(map_png, pose, method / "k")["sent"])
    blank = Path(map_picture(map_png, None, method / "blank", blank=True)["sent"])
    wrong_pose = Path(map_picture(map_png, {**pose, "fx": 0.41}, method / "k2")["sent"])
    with Image.open(map_png) as image:
        other_size = map_jpeg(_png(method / "other" / "map_1000x880.png",
                                   np.asarray(image.convert("RGB").resize((1000, 880), Image.Resampling.LANCZOS))),
                              method / "other" / "map_1000x880.jpg")
    _call(method, 1, [u, k, blank, wrong_pose, other_size])
    sha = hashlib.sha256(map_png.read_bytes()).hexdigest()
    rows = {r["file"]: r for r in picture_check.check(method, tmp_path / "none.json", sha, map_path=map_png,
                                                      start_pose=pose)["pictures"]}
    assert (rows[f"u/{u.name}"]["kind"], rows[f"u/{u.name}"]["map_rule"]) == ("map", "as_sent")
    assert (rows[f"k/{k.name}"]["kind"], rows[f"k/{k.name}"]["map_rule"]) == ("map", "start_arrow")
    assert [rows[f"{d}/{p.name}"]["kind"] for d, p in (("blank", blank), ("k2", wrong_pose), ("other", other_size))] \
        == ["unverified"] * 3
    rows = {r["file"]: r for r in picture_check.check(method, tmp_path / "none.json", sha, map_path=map_png,
                                                      blank=True)["pictures"]}
    assert (rows[f"blank/{blank.name}"]["kind"], rows[f"blank/{blank.name}"]["map_rule"]) == ("map", "blank")
    assert rows[f"k/{k.name}"]["kind"] == "unverified"               # a run that gave no start pose drew no arrow
    rows = {r["file"]: r for r in picture_check.check(method, tmp_path / "none.json", sha)["pictures"]}
    assert {r["kind"] for r in rows.values()} == {"unverified"}       # control: without the input map, none matches


def test_the_map_with_the_tracked_position_is_verified_by_its_numbers_and_nothing_else_is(tmp_path):
    """P35: the map as sent with the tracked position drawn on it (``positioned_jpeg``: the numbers beside it) is the map, its
    row naming the rule and the position, made again from the run's input map with the mark at those numbers, and named by an
    event row with the same numbers (``POSITION_ROW_FIELDS``). Numbers that say another position, numbers that are not the
    file's form, a marked map with its numbers taken away, a mark drawn on a picture that is not the map, a marked map no event
    row names and one whose row names other numbers stay unverified. Control: the plain map of the same run is verified as before."""
    from mapnav_agent.pictures import map_picture, position_file, positioned_jpeg
    big = np.random.default_rng(6).integers(0, 256, size=(1760, 2000, 3), dtype=np.uint8)
    map_png = _png(tmp_path / "inputs" / "map.png", big)
    method = tmp_path / "method"
    sent = map_picture(map_png, None, method / "inputs")
    good = positioned_jpeg(sent["png"], 300.5, 420.0, 135.0, method / "tracked" / "map_0001.jpg")
    moved = positioned_jpeg(sent["png"], 340.0, 420.0, 135.0, method / "tracked" / "map_0002.jpg")
    position_file(moved).write_text('{"facing":135.0,"point":[300.5,420.0]}')       # numbers that say another position
    loose = positioned_jpeg(sent["png"], 50.0, 60.0, 0.0, method / "tracked" / "map_0003.jpg")
    position_file(loose).write_text('{"point":[50.0,60.0],"facing":0.0}')            # not the file's form
    bare = positioned_jpeg(sent["png"], 70.0, 80.0, 10.0, method / "tracked" / "map_0004.jpg")
    position_file(bare).unlink()                                                     # its numbers taken away
    other = positioned_jpeg(_png(method / "x" / "other.png", _frame(11)), 5.0, 5.0, 0.0, method / "x" / "other.jpg")
    unnamed = positioned_jpeg(sent["png"], 90.0, 100.0, 0.0, method / "tracked" / "map_0005.jpg")    # no event row names it
    misnamed = positioned_jpeg(sent["png"], 120.0, 100.0, 0.0, method / "tracked" / "map_0006.jpg")   # a row with other numbers
    digest = lambda path: hashlib.sha256(path.read_bytes()).hexdigest()
    rows = [{"kind": "mip_nav.tracked_position", "data": {"picture_sha256": digest(good), "mark": [300.5, 420.0, 135.0]}},
            {"kind": "mip_nav.tracked_position", "data": {"picture_sha256": digest(misnamed), "mark": [121.0, 100.0, 0.0]}},
            *({"kind": "mip_nav.tracked_position", "data": {"picture_sha256": digest(p), "mark": list(n)}}
              for p, n in ((moved, (300.5, 420.0, 135.0)), (loose, (50.0, 60.0, 0.0)), (bare, (70.0, 80.0, 10.0)),
                           (other, (5.0, 5.0, 0.0))))]
    (method / "events.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    _call(method, 1, [Path(sent["sent"]), good, moved, loose, bare, other, unnamed, misnamed])
    sha = hashlib.sha256(map_png.read_bytes()).hexdigest()
    rows = {r["file"]: r for r in picture_check.check(method, tmp_path / "none.json", sha, map_path=map_png)["pictures"]}
    plain = f"inputs/{Path(sent['sent']).name}"
    assert (rows[plain]["kind"], rows[plain]["map_rule"]) == ("map", "as_sent")          # control
    assert rows["tracked/map_0001.jpg"] == {"file": "tracked/map_0001.jpg", "sha256": hashlib.sha256(good.read_bytes()).hexdigest(),
                                            "kind": "map", "map_rule": "as_sent", "position": [300.5, 420.0, 135.0]}
    assert [rows[name]["kind"] for name in ("tracked/map_0002.jpg", "tracked/map_0003.jpg", "tracked/map_0004.jpg",
                                            "x/other.jpg", "tracked/map_0005.jpg", "tracked/map_0006.jpg")] == ["unverified"] * 6
    rows = {r["file"]: r for r in picture_check.check(method, tmp_path / "none.json", sha)["pictures"]}
    assert rows["tracked/map_0001.jpg"]["kind"] == "unverified"       # without the input map nothing is made again


def test_the_check_s_temporary_folder_is_removed_when_drawing_the_mark_raises(tmp_path, monkeypatch):
    """m6: the maps made again for a marked map live in a folder of the check's own, removed in a finally even when drawing the
    mark raises. Control: without the fault the folder is removed too."""
    import pytest
    import tempfile
    from mapnav_agent.pictures import map_picture, positioned_jpeg
    map_png = _png(tmp_path / "inputs" / "map.png", np.random.default_rng(7).integers(0, 256, size=(120, 160, 3), dtype=np.uint8))
    method = tmp_path / "method"
    sent = map_picture(map_png, None, method / "inputs")
    marked = positioned_jpeg(sent["png"], 50.0, 60.0, 30.0, method / "tracked" / "map_0001.jpg")
    (method / "events.jsonl").write_text(json.dumps({"kind": "mip_nav.tracked_position", "data": {
        "picture_sha256": hashlib.sha256(marked.read_bytes()).hexdigest(), "mark": [50.0, 60.0, 30.0]}}) + "\n")
    _call(method, 1, [marked])
    made, real = [], tempfile.mkdtemp
    monkeypatch.setattr(tempfile, "mkdtemp", lambda *a, **kw: made.append(real(*a, **kw)) or made[-1])
    rows = picture_check.check(method, tmp_path / "none.json", None, map_path=map_png)["pictures"]
    made[:] = [m for m in made if "mapnav_map_check_" in m]
    assert [r["kind"] for r in rows] == ["map"] and made and not any(Path(m).exists() for m in made)      # control
    before = len(made)
    monkeypatch.setattr(picture_check, "mark_position", lambda *a: (_ for _ in ()).throw(RuntimeError("a fault")))
    with pytest.raises(RuntimeError):
        picture_check.check(method, tmp_path / "none.json", None, map_path=map_png)
    made[:] = [m for m in made if "mapnav_map_check_" in m]
    assert len(made) > before and not any(Path(m).exists() for m in made)


def test_an_unverified_picture_keeps_a_comparison_record_out_and_a_diagnostic_one_is_warned(capsys):
    """J3: a record whose picture check left a picture unverified (or missing) is refused by every comparison, as a
    leak hit is, with the files named; a diagnostic record is not refused; a clean one is taken (control)."""
    from mapnav_eval.score import integrity_refusal
    clean = {"sent": 3, "map": 1, "frame": 0, "frame_jpeg": 2, "unverified": 0, "missing": 0, "frames_hashed": 4,
             "unverified_files": []}
    record = {"integrity": {"leak_scan": "clean", "leak_hits": {"count": 0, "files": []}, "pictures": clean}}
    assert integrity_refusal(record, "comparison") is None                                          # control
    bad = {**clean, "frame_jpeg": 1, "unverified": 1, "unverified_files": ["looks/L1/front_b000.640x360.jpg"]}
    refused = integrity_refusal({"integrity": {**record["integrity"], "pictures": bad}}, "comparison")
    assert refused.startswith("its picture check verified 1 picture(s) a model was sent as neither the method's map "
                              "nor a frame the simulator rendered (looks/L1/front_b000.640x360.jpg")
    assert "no comparison takes it" in refused
    missing = {**clean, "frame_jpeg": 1, "missing": 1}
    assert integrity_refusal({"integrity": {**record["integrity"], "pictures": missing}}, "comparison")
    assert integrity_refusal({"integrity": {**record["integrity"], "pictures": bad}}, "diagnostic") is None
    old = {"integrity": {**record["integrity"], "pictures": None}}                   # a check that did not run
    assert integrity_refusal(old, "comparison") is None
    picture_check.announce({"counts": bad})
    assert "PICTURES CHECK: 1 of 3 picture(s)" in capsys.readouterr().err
    picture_check.announce({"counts": clean})
    assert capsys.readouterr().err == ""


def test_a_picture_check_that_raised_keeps_a_comparison_record_out(tmp_path, monkeypatch):
    """A picture check that raised (a sent path it cannot read, an image it cannot open) verified nothing: the guarded
    check records its error, the record names it (``integrity.pictures_error``, valid by the schema) and no
    comparison takes it, as an errored leak scan is incomplete. Control: the same check answering counts adds no
    such field and the record is taken."""
    from types import SimpleNamespace
    from mapnav_eval import score
    from mapnav_runner import post_checks
    [check] = [c for c in post_checks.CHECKS if c.name == "pictures_check"]
    ep = SimpleNamespace(method=tmp_path / "method", truth=tmp_path / "truth", trial=tmp_path, report={
        "inputs_sha256": {"map": None}}, ready={}, result=None,
        design=SimpleNamespace(blank_map_in=lambda options: False), spec=SimpleNamespace(options={}))
    clean = {"sent": 1, "map": 1, "frame": 0, "frame_jpeg": 0, "unverified": 0, "missing": 0, "frames_hashed": 0,
             "unverified_files": []}
    leak = {"clean": True, "hits_total": 0, "files_with_hits": []}
    for raised in (False, True):
        def fake(*a, **k):
            if raised:
                raise TypeError("expected str, bytes or os.PathLike object, not NoneType")
            return {"counts": dict(clean)}
        monkeypatch.setattr(picture_check, "check", fake)
        monkeypatch.setattr(picture_check, "announce", lambda result: None)
        post_checks.run_checks(ep, [check])
        integrity = score.integrity_fields(leak, ep.report["pictures_check"])
        record = {**score.new_record(), "integrity": integrity}
        assert [e for e in score.validate(record) if "integrity" in e] == []
        why = score.integrity_refusal(record, "comparison")
        if not raised:
            assert "pictures_error" not in integrity and why is None                                   # control
        else:
            assert integrity["pictures"] is None and integrity["pictures_error"] == "TypeError"
            assert why.startswith("its picture check raised (TypeError") and "no comparison takes it" in why
            assert score.integrity_refusal(record, "diagnostic") is None


def test_the_pictures_check_is_given_the_start_pose_the_map_was_drawn_with(tmp_path, monkeypatch):
    """The check re-draws the sent map with the start arrow the run's map carries: setting K's pose, or the one a
    labelled row told its start was told (mip_nav's oracle-start-route draws K's arrow there, O105), so neither row's
    arrowed map is counted unverified; a run told no start is given none."""
    from types import SimpleNamespace
    from mapnav_runner import post_checks
    [check] = [c for c in post_checks.CHECKS if c.name == "pictures_check"]
    k = {"fx": 0.25, "fy": 0.75, "heading_map_deg": 10.0}
    seen = []
    monkeypatch.setattr(picture_check, "check", lambda *a, **kw: seen.append(kw["start_pose"]) or {"counts": None})
    monkeypatch.setattr(picture_check, "announce", lambda result: None)
    for ready in ({"start_pose_map": k}, {"start_pose_map": None, "oracle_told": {"start_pose_map": k, "route": {}}},
                  {"start_pose_map": None, "oracle_told": None}, {"start_pose_map": None, "oracle_told": {"route": {}}}):
        ep = SimpleNamespace(method=tmp_path / "method", truth=tmp_path / "truth", trial=tmp_path,
                             report={"inputs_sha256": {"map": None}}, ready=ready, result=None,
                             design=SimpleNamespace(blank_map_in=lambda options: False),
                             spec=SimpleNamespace(options={}))
        post_checks.run_checks(ep, [check])
    assert seen == [k, k, None, None]


def test_the_map_with_the_told_route_drawn_is_the_map_by_the_told_text_and_the_reading(tmp_path):
    """Stage 2 Phase 0.5, arm A: the map as sent with the told route's line under the start arrow (``map_picture(route=...)``) is
    the map, its row naming the rule ``start_arrow_route``, made again here from the told text and the level's reading
    (``told_route_drawn``: its named points where the reading places them, as the harness draws them). A line through other
    points, or a run told no route, does not make it the map."""
    from mapnav_agent.pictures import map_picture, told_route_line
    big = np.full((900, 1200, 3), 235, dtype=np.uint8)
    map_png = _png(tmp_path / "inputs" / "map.png", big)
    pose = {"fx": 0.2, "fy": 0.5, "heading_map_deg": 90.0}
    parse = tmp_path / "topology.json"
    parse.write_text(json.dumps({"nodes": [{"id": "a", "label": "Gate; west", "fx": 0.3, "fy": 0.6},
                                           {"id": "b", "label": None, "fx": 0.7, "fy": 0.2}], "edges": []}))
    text = "a (Gate; west); a point 50% across and 40% down the map; b"
    line = picture_check.told_route_drawn(text, parse, pose)
    assert line == [(0.2, 0.5), (0.3, 0.6), (0.5, 0.4), (0.7, 0.2)]
    method = tmp_path / "method"
    drawn = Path(map_picture(map_png, pose, method / "a", route=line)["sent"])
    other = Path(map_picture(map_png, pose, method / "a2", route=line[:-1] + [(0.7, 0.25)])["sent"])
    _call(method, 1, [drawn, other])
    sha = hashlib.sha256(map_png.read_bytes()).hexdigest()
    rows = {r["file"]: r for r in picture_check.check(method, tmp_path / "none.json", sha, map_path=map_png, start_pose=pose,
                                                      route=line)["pictures"]}
    assert (rows[f"a/{drawn.name}"]["kind"], rows[f"a/{drawn.name}"]["map_rule"]) == ("map", "start_arrow_route")
    assert rows[f"a2/{other.name}"]["kind"] == "unverified"
    rows = {r["file"]: r for r in picture_check.check(method, tmp_path / "none.json", sha, map_path=map_png,
                                                      start_pose=pose)["pictures"]}
    assert rows[f"a/{drawn.name}"]["kind"] == "unverified"           # a run told no route drew no line
    assert picture_check.told_route_drawn(None, parse, pose) is None
    assert picture_check.told_route_drawn("c (Nowhere)", parse, pose) is None     # words the reading cannot place: no line
    assert told_route_line(text, json.loads(parse.read_text())["nodes"]) == line[1:]
