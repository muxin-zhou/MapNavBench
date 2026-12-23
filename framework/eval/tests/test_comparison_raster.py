"""A MapLadder area's comparison raster (``mapnav_eval.score.comparison_raster``; the comparison rasters, D8): its grid
in the band files' frame where the spec's pixel_to_nav puts the capture, its classes from the area's G.1 roles (the
engine's occluder rule), class 3 the corridors of the zebras the road shows (G.3; G* is not read), the frame its
capture's alone and the band its capture's beside it, the pixels of a fixed input, the scorer's compliance over it, the
pins of the scorer config (pixels, grid, sources, rule) and what stops a comparison being scored. CPU only, on invented
captures."""
import hashlib
import io
import json
import shutil
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

import mapnav_eval.score as score
import score_golden as G
from mapnav_eval import paths
from mapnav_eval.provenance import area_rule_identity, parse_area_frame
from mapnav_eval.score import comparison_raster as cr
from mapnav_eval.score import compliance as C
from mapnav_eval.score import episode as E

# class ids of the invented captures and their G.1 roles
ROLES = {0: ("occluder", ["Unlabeled"]), 1: ("road", ["Roads"]), 2: ("sidewalk", ["SideWalks"]),
         3: ("building", ["Building"]), 9: ("vegetation", ["Vegetation"]), 10: ("open_ground", ["Terrain"]),
         11: ("none", ["void"]), 14: ("occluder", ["Car"]), 24: ("road_line", ["RoadLine"]), 30: ("lawn", ["grass"]),
         40: ("bridge", ["Bridge"])}
ZEBRA = {"zebra_stripe_width_m": [0.3, 0.9], "zebra_stripe_length_m": [1.5, 8.0], "zebra_spacing_m": [0.6, 2.0],
         "zebra_stripes_min": 3, "paint_parallel_deg": 10.0, "paint_overlap": 0.5, "zebra_end_reach_m": [2.0, 4.0],
         "median_max_u": 6.0, "crossing_pair_offset_u": 1.5, "unit_m": 1.0}     # the engine's (params_all)


def spec(n=20, side=20.0, x0=100.0, y0=200.0, reach=3.0) -> dict:
    """An area spec: a ``side`` m frame at (x0, y0) captured on n x n pixels, north up (pixel_to_nav at pixel
    centres), with the engine's zebra parameters."""
    mpp = side / n
    return {"frame": {"x0": x0, "y0": y0, "extent_m": side, "mpp": round(mpp, 6), "world_frame": "isaac",
                      "pixel_to_nav": {"A": [[mpp, 0.0], [0.0, -mpp]], "b": [x0 + mpp / 2, y0 + side - mpp / 2]}},
            "class_roles": {str(k): {"role": r, "names": names} for k, (r, names) in ROLES.items()},
            "params_all": {**ZEBRA, "occluder_reach_m": reach}}


def tags(n=20, fill=2) -> np.ndarray:
    return np.full((n, n), fill, np.uint8)


def street(n=80) -> np.ndarray:
    """A 20 m frame on 80 px (0.25 m a pixel): pavement, and a 5 m road across it (rows 30-49, y 207.5..212.5)."""
    t = tags(n, 2)
    t[30:50, :] = 1
    return t


def paint_zebra(t, rows=(32, 36, 40, 44), cols=(34, 46)) -> np.ndarray:
    """Zebra stripes on the road: each 2 px (0.5 m) by 12 px (3 m) along the road, side by side 4 px (1 m) apart."""
    for r in rows:
        t[r:r + 2, cols[0]:cols[1]] = 24
    return t


# ----- the grid -----------------------------------------------------------------------------------------------------
def test_the_grid_is_the_frame_capture_grown_by_the_band_in_the_band_files_frame():
    """The grid's top-left corner in the band files' frame (x = Isaac x, y = -Isaac y), a pixel the frame's side over
    its capture's pixels, the band the margin in whole pixels; every reader of the band files reads it: the scorer's
    ``RasterFrame`` puts a frame pixel where the capture has it (north up), and ``parse_area_frame`` derives the frame
    from the grid and its band (its symmetry checked by the band's area)."""
    s = spec()
    grid = cr.grid_of(s, 20, 2.0)
    assert (grid.x0, grid.y0, grid.mpp, grid.n, grid.band_px, grid.side) == (98.0, -222.0, 1.0, 20, 2, 24)
    x, y = grid.isaac_xy([2], [2])                                # the frame's top-left capture pixel
    assert (float(x[0]), float(y[0])) == (100.5, 219.5)
    x, y = grid.isaac_xy([23], [23])                              # the band's bottom-right pixel
    assert (float(x[0]), float(y[0])) == (121.5, 198.5)
    out, grid, made = cr.classes(s, tags(), band_m=2.0, band=(np.zeros((24, 24), np.uint16), []))
    doc = cr.classes_doc("area_mlZ", out, grid, made, {})
    fr = C.RasterFrame({"x0": doc["grid"]["x0"], "y0": doc["grid"]["y0"],
                        "metres_per_pixel": doc["grid"]["metres_per_pixel"], "tiles": []},
                       doc["grid"]["carla_to_isaac"], out.shape)
    assert np.allclose(fr.world_to_rc(np.array([[100.5, 219.5], [121.5, 198.5]])), [[2, 2], [23, 23]])
    frame = parse_area_frame(doc)
    assert frame["frame_carla"] == {"x0": 100.0, "x1": 120.0, "y0": -220.0, "y1": -200.0}
    assert frame["carla_to_isaac"]["M"] == [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]]
    assert doc["band_m"] == 2.0 and doc["grid"]["frame_offset_px"] == [2, 2]
    assert cr.grid_of(s, 20, 0.0).side == 20                      # indoors: the frame alone
    with pytest.raises(cr.ComparisonRasterError, match="names 1.5"):
        cr.grid_of({**s, "frame": {**s["frame"], "mpp": 1.5}}, 20, 0.0)
    with pytest.raises(cr.ComparisonRasterError, match="not the Isaac frame"):
        cr.grid_of({**s, "frame": {**s["frame"], "world_frame": "carla"}}, 20, 0.0)


def test_the_grid_puts_each_capture_pixel_where_the_spec_s_pixel_to_nav_does():
    """Every frame pixel (row r, column c) of the grid lies where the spec's ``pixel_to_nav`` puts the capture's pixel
    centre (u = c, v = r): nav = A [u, v] + b, its numbers rounded to the micrometre as the engine writes them; a
    capture the spec puts south up, mirrored or a pixel aside is refused."""
    mpp, n = 0.078125, 3200
    s = {"frame": {"x0": 170.000004, "y0": 209.999959, "extent_m": 250.000026, "mpp": mpp, "world_frame": "isaac",
                   "pixel_to_nav": {"A": [[mpp, 0.0], [0.0, -mpp]], "b": [170.039066, 459.96092]}}}
    grid = cr.grid_of(s, n, 20.0)
    A, b = np.array(s["frame"]["pixel_to_nav"]["A"]), np.array(s["frame"]["pixel_to_nav"]["b"])
    rng = np.random.default_rng(0)
    rc = np.vstack([[[0, 0], [0, n - 1], [n - 1, 0], [n - 1, n - 1]], rng.integers(0, n, (200, 2))])
    x, y = grid.isaac_xy(rc[:, 0] + grid.band_px, rc[:, 1] + grid.band_px)
    nav = rc[:, ::-1] @ A.T + b
    assert np.abs(np.column_stack([x, y]) - nav).max() < 1e-3 and grid.band_px == 256
    assert float(y[0]) > float(y[2]) and float(x[1]) > float(x[0])          # row 0 north, column 0 west
    for A2, why in (([[mpp, 0.0], [0.0, mpp]], "not north up"), ([[-mpp, 0.0], [0.0, -mpp]], "not north up"),
                    ([[0.0, mpp], [-mpp, 0.0]], "not north up")):
        bad = {"frame": {**s["frame"], "pixel_to_nav": {"A": A2, "b": list(b)}}}
        with pytest.raises(cr.ComparisonRasterError, match=why):
            cr.grid_of(bad, n, 20.0)
    aside = {"frame": {**s["frame"], "pixel_to_nav": {"A": A.tolist(), "b": [b[0] + mpp, b[1]]}}}
    with pytest.raises(cr.ComparisonRasterError, match="does not place the capture"):
        cr.grid_of(aside, n, 20.0)


# ----- the roles ----------------------------------------------------------------------------------------------------
def test_each_role_gives_its_class_and_an_occluder_takes_the_nearest_role_in_reach():
    """Way: sidewalk; open ground: open_ground and lawn; carriageway: road and road_line; 0: building and none. An
    occluder or vegetation pixel takes the role of the nearest pixel of another role within the spec's reach (a car on
    the road is road, a tree on the lawn is lawn), else unknown (0); an id the class table lacks is an occluder."""
    t = tags(20, 11)                                              # void everywhere ...
    t[0:5, 0:20] = 2                                              # a pavement on top
    t[5:10, 0:20] = 1                                             # a road below it
    t[6, 3:6] = 24                                                # paint on the road
    t[7:9, 10:12] = 14                                            # a car on the road
    t[10:15, 0:10] = 10                                           # terrain
    t[10:15, 10:20] = 30                                          # a lawn
    t[12, 14] = 9                                                 # a tree on it
    t[15:20, 0:20] = 3                                            # a building
    t[0:20, 19] = 0                                               # an unlabelled column on the right edge
    t[2, 18] = 77                                                 # an id the table lacks
    out, _, made = cr.classes(spec(), t, band_m=0.0)
    assert (out[0:5, 0:19] == 1).all() and (out[5:10, 0:19] == 4).all()
    assert (out[10:15, 0:19] == 2).all() and (out[15:20, 0:19] == 0).all()
    assert out[12, 14] == 2 and out[7, 10] == 4 and out[6, 4] == 4
    assert [int(v) for v in out[[2, 7, 12, 17], 19]] == [1, 4, 2, 0]   # each takes its neighbour's class
    far = tags(20, 14)                                            # cars far from anything: none in reach
    far[0, 0] = 2
    far_out, _, _ = cr.classes(spec(reach=3.0), far, band_m=0.0)
    assert far_out[0, 0] == 1 and far_out[0, 3] == 1 and far_out[0, 4] == 0 and far_out[19, 19] == 0
    assert made["occluder_reach_m"] == 3.0 and made["frame_ids"] == [0, 1, 2, 3, 9, 10, 14, 24, 30, 77]


def test_an_occluder_takes_no_role_from_none_and_none_stays_none():
    """The engine's occluder rule (``surface.py``): where the raster holds ``none`` (no surface), an occluder takes the
    role of the nearest pixel that is neither occluding nor none, even when a none pixel is nearer, and none is never
    filled; a raster without none fills from every other role."""
    t = tags(20, 2)                                               # pavement ...
    t[:, 10:] = 11                                                # ... and no surface on the right half
    t[5:8, 8:12] = 14                                             # a car across the edge
    out, _, _ = cr.classes(spec(), t, band_m=0.0)
    assert (out[5:8, 8:12] == 1).all()                            # pavement, though none is nearer to column 11
    assert (out[:, 12:] == 0).all() and (out[:5, 10:] == 0).all()
    raw = cr.codes_of_ids(t, cr.roles_of(spec()))
    role = cr.fill_occluders(raw, 3.0)
    assert (role[:, 12:] == cr.CODE["none"]).all() and (role[5:8, 8:12] == cr.CODE["sidewalk"]).all()
    no_none = t.copy()
    no_none[:, 10:] = 3                                           # a building instead: a source like any other
    no_none[5:8, 8:12] = 14
    out2, _, _ = cr.classes(spec(), no_none, band_m=0.0)
    assert (out2[5:8, 8:10] == 1).all() and (out2[5:8, 10:12] == 0).all()


def test_a_role_the_rule_does_not_know_a_name_of_two_ids_and_a_bridge_are_refused():
    s = spec()
    with pytest.raises(cr.ComparisonRasterError, match="'escalator'"):
        cr.classes({**s, "class_roles": {**s["class_roles"], "41": {"role": "escalator", "names": ["x"]}}},
                   tags(), band_m=0.0)
    two = {**s["class_roles"], "41": {"role": "road", "names": ["ROAD"]}}
    with pytest.raises(cr.ComparisonRasterError, match="names two classes"):
        cr.names_of({**s, "class_roles": two})
    assert cr.normalised("SideWalks") == "sidewalk" and cr.normalised("Bus") == "bu"
    t = tags()
    t[5:8] = 40
    with pytest.raises(cr.ComparisonRasterError, match="bridge"):
        cr.classes(s, t, band_m=0.0)


# ----- the marked crossings (class 3) -------------------------------------------------------------------------------
def test_a_marked_crossing_is_the_carriageway_in_the_corridor_of_a_painted_zebra():
    """Class 3 is the carriageway inside the corridor of a zebra crossing (G.3): its stripes side by side across the
    road, the corridor from the walkable surface on one side to the other, as wide as the stripes are long; the
    pavement it reaches stays way, and the rest of the road carriageway. A road without paint, or paint that is no
    zebra (too few stripes, or stripes too far apart), has no marked crossing: nothing else marks one (G* is not
    read)."""
    out, grid, made = cr.classes(spec(80), paint_zebra(street()), band_m=0.0)
    expected = np.zeros(out.shape, bool)
    expected[30:50, 34:46] = True                                 # the road's rows, the stripes' columns
    assert ((out == 3) == expected).all()
    assert (out[30:50, :34] == 4).all() and (out[30:50, 46:] == 4).all() and (out[:30] == 1).all()
    assert made["zebras"] == {"stripes": 4, "zebra_groups": 1, "joined_over_refuge": 0, "dropped": 0, "crossings": 1}
    assert made["crossings"] == [{"a": [110.0, 213.75], "b": [110.0, 206.75], "reached": [True, True], "stripes": 4,
                                  "painted_width_m": 3.0}]
    for t, stripes in ((street(), 0), (paint_zebra(street(), rows=(32, 36)), 2),
                       (paint_zebra(street(), rows=(31, 40, 49)), 3)):          # none, two, three 2.25 m apart
        out, _, made = cr.classes(spec(80), t, band_m=0.0)
        assert not (out == 3).any() and made["zebras"]["stripes"] == stripes and made["crossings"] == []


def test_a_zebra_in_the_band_marks_its_crossing_in_the_band():
    """The zebras are found on the road-line pixels of the whole raster: one the band capture shows (its labels' road
    line) marks its crossing in the band, from the band's pavement to the frame's; the frame's roles stay its own."""
    labels = [("sidewalks",), ("roads",), ("roadline",)]
    index = np.full((120, 120), 2, np.uint16)                     # the band (20 px = 5 m): pavement ...
    index[:, 6:16] = 3                                            # ... a road down its west side ...
    for c in (7, 10, 13):
        index[50:62, c:c + 2] = 4                                 # ... and a zebra across it
    frame = tags(80, 2)
    out, grid, made = cr.classes(spec(80), frame, band_m=5.0, band=(index, labels))
    expected = np.zeros(out.shape, bool)
    expected[50:62, 6:16] = True
    assert ((out == 3) == expected).all() and (out[20:100, 20:100] == 1).all()
    assert made["crossings"] == [{"a": [100.5, 211.0], "b": [95.0, 211.0], "reached": [True, True], "stripes": 3,
                                  "painted_width_m": 3.0}]
    alone, _, _ = cr.classes(spec(80), frame, band_m=0.0)
    assert (out[20:100, 20:100] == alone).all()


def test_the_frame_is_its_capture_alone_and_the_band_its_capture_beside_it():
    """The frame's classes are the frame capture's, the same whatever the band holds; the band's are its labels' roles
    (a label named by the class table, by its first such word), an unnamed label and a surface with no label
    occluders, resolved with the frame beside them, and a pixel with no surface none; a capture with more rays on a
    surface the table does not name than on one it names is refused (a stage without the labels)."""
    t = tags(20, 2)
    t[:, 10:] = 10                                                # pavement left, terrain right
    alone, _, _ = cr.classes(spec(), t, band_m=0.0)
    labels = [("roads",), ("sidewalks",), ("statue", "terrain"), ("lamppost",)]
    index = np.zeros((24, 24), np.uint16)
    index[:2, :] = 2                                              # top band: roads
    index[22:, :] = 3                                             # bottom band: sidewalks
    index[2:22, :2] = cr.NO_LABEL                                 # left band: unlabelled, beside the pavement
    index[2:22, 22:] = 4                                          # right band: "terrain", its second word
    index[2:5, 22:] = 5                                           # an unnamed word, below the road band
    out, grid, made = cr.classes(spec(), t, band_m=2.0, band=(index, labels))
    assert (out[2:22, 2:22] == alone).all()                       # the frame as by itself
    assert (out[:2] == 4).all() and (out[22:] == 1).all() and (out[5:22, 22:] == 2).all()
    assert (out[4:22, :2] == 1).all() and out[2, 0] == 4          # the pavement beside, the road band nearer
    assert out[2, 23] == 4 and out[4, 23] == 2                    # the road band nearer, the terrain nearer
    assert made["band_labels"]["no label"] == 40 and made["band_labels"]["lamppost"] == 6
    assert made["band_labels_unnamed"] == ["lamppost"]
    nothing = np.zeros((24, 24), np.uint16)                       # no surface anywhere in the band
    out, _, made = cr.classes(spec(), t, band_m=2.0, band=(nothing, []))
    assert (out[:2] == 0).all() and made["band_labels"]["no surface"] == 24 * 24 - 400
    with pytest.raises(cr.ComparisonRasterError, match="exactly when"):
        cr.classes(spec(), t, band_m=2.0)
    with pytest.raises(cr.ComparisonRasterError, match="label index"):
        cr.classes(spec(), t, band_m=2.0, band=(np.full((24, 24), 9, np.uint16), labels))
    bare = index.copy()                                           # a stage without the labels: most rays unnamed
    bare[22:, :] = cr.NO_LABEL
    bare[:2, :] = 5
    with pytest.raises(cr.ComparisonRasterError, match="34 rays on a surface whose label the class table names and 142 "
                                                       "on one it does not"):
        cr.classes(spec(), t, band_m=2.0, band=(bare, labels))


# ----- the identity -------------------------------------------------------------------------------------------------
# the pixels of fixed_input() as the rule makes them with the engine's libraries; a change of the rule changes them
FIXED_PIXELS_SHA256 = "39c70fca9eda73f1df16933aca6a8e82d6c8f8c8a5d702511f3eb5ec7003b76e"


def fixed_input():
    """A fixed input touching every step: a frame with a zebra across its road, a car on the road, a tree on a lawn,
    a building and a patch with no surface, and a band of named, unnamed and unlabelled surfaces and none."""
    t = paint_zebra(street())
    t[60:80, 0:40] = 30                                           # a lawn ...
    t[66:70, 10:14] = 9                                           # ... a tree on it
    t[60:80, 40:60] = 3                                           # a building
    t[60:80, 60:80] = 11                                          # no surface
    t[38:42, 60:70] = 14                                          # a car on the road
    t[0:10, 70:80] = 0                                            # unlabelled, beside the pavement
    labels = [("roads",), ("sidewalks",), ("statue", "terrain"), ("lamppost",)]
    index = np.full((96, 96), 3, np.uint16)                       # the band (8 px = 2 m): pavement ...
    index[38:58, :8] = 2                                          # ... the road on, west ...
    index[38:58, 88:] = 2                                         # ... and east
    index[:8, 40:60] = 4                                          # terrain north
    index[88:, :20] = 5                                           # an unnamed surface south-west
    index[88:, 20:30] = cr.NO_LABEL
    index[88:, 30:40] = cr.NO_HIT
    return spec(80), t, (index, labels)


@pytest.mark.skipif(bool(cr.library_problems()), reason=(
    "NOT CHECKED HERE: the pixels are pinned for the libraries the MapLadder engine pins ("
    + ", ".join(f"{k} {v}" for k, v in cr.ENGINE_LIBRARIES.items()) + "), and this Python has "
    + "; ".join(cr.library_problems()) + ". This test runs only in an environment with the engine's pins (desktop1's "
    "Python 3.10 environment), never in the venv scripts/setup.sh builds or in CI (docs/KNOWN_GAPS.md)"))
def test_the_pixels_of_a_fixed_input_are_the_pinned_ones():
    """The rule's pixels of a fixed input, pinned: any change of the rule, or of the libraries it runs with, shows
    here. The PNG decodes to them (its own bytes are not pinned), and the classes file records the pixels' sha256.
    It runs only where the engine's libraries are (``ENGINE_LIBRARIES``: desktop1's Python 3.10 environment); the
    reference venv skips it, saying so (MAINTAINING 12.16, its one exception)."""
    s, t, band = fixed_input()
    out, grid, made = cr.classes(s, t, band_m=2.0, band=band)
    assert np.bincount(out.ravel(), minlength=5).tolist() == [880, 5280, 1136, 240, 1680]
    assert C.pixels_sha256(out) == FIXED_PIXELS_SHA256
    back = np.array(Image.open(io.BytesIO(cr.png_bytes(out))))
    assert back.dtype == np.uint8 and (back == out).all() and C.pixels_sha256(back) == FIXED_PIXELS_SHA256
    doc = cr.classes_doc("area_mlZ", out, grid, made, {})
    assert doc["pixels_sha256"] == FIXED_PIXELS_SHA256 and doc["made"]["libraries"] == cr.ENGINE_LIBRARIES


def test_the_same_inputs_give_the_same_pixels_and_classes_file():
    s, t, band = fixed_input()
    out, grid, made = cr.classes(s, t, band_m=2.0, band=band)
    again, grid2, made2 = cr.classes(s, t, band_m=2.0, band=band)
    assert (out == again).all()
    doc = cr.classes_doc("area_mlZ", out, grid, made, {"x": 1})
    assert cr.json_bytes(doc) == cr.json_bytes(cr.classes_doc("area_mlZ", again, grid2, made2, {"x": 1}))
    assert doc["schema_version"] == "mapnav-band-classes-1"
    assert doc["file"] == cr.RASTER == "walkable_classes_band20.png"
    assert doc["classes"]["4"] == "carriageway outside marked crossings" and doc["band_m"] == 2.0
    assert sum(doc["frame_area_m2_by_class"].values()) == 400.0
    assert C.pixels_sha256(np.zeros((3, 4), np.uint8)) != C.pixels_sha256(np.zeros((4, 3), np.uint8))   # the shape too
    with pytest.raises(ValueError, match="8-bit"):
        C.pixels_sha256(np.zeros((3, 4), np.uint16))


def test_the_engine_libraries_are_the_kit_s_pins():
    """``ENGINE_LIBRARIES`` are the versions the MapLadder kit pins (its requirements.txt; Pillow is ``PIL``)."""
    req = paths.require_repo() / "framework" / "mapladder" / "requirements.txt"
    pins = {}
    for line in req.read_text().splitlines():
        if "==" in line and not line.lstrip().startswith("#"):
            name, version = line.split("#")[0].strip().split("==")
            pins[{"pillow": "PIL"}.get(name.lower(), name.lower())] = version
    assert {k: pins[k] for k in cr.ENGINE_LIBRARIES} == cr.ENGINE_LIBRARIES


# ----- the scorer over it -------------------------------------------------------------------------------------------
def write_store(root: Path, out: np.ndarray, grid, made, area="area_mlZ", spec_doc=None, gstar=None) -> Path:
    """A MapLadder store's truth (its layout): the area spec, G* and the comparison raster beside it; the G* folder."""
    gt = root / "truth" / "gt_graph"
    (gt / cr.FOLDER).mkdir(parents=True)
    (root / "truth" / "area.json").write_text(json.dumps(spec_doc or {"area": area}))
    if gstar is not None:
        shutil.copyfile(gstar, gt / "gt_graph.json")
    else:
        (gt / "gt_graph.json").write_text(json.dumps({"world_frame": "isaac", "nodes": [], "edges": []}))
    (gt / cr.FOLDER / cr.RASTER).write_bytes(cr.png_bytes(out))
    (gt / cr.FOLDER / cr.CLASSES_FILE).write_bytes(cr.json_bytes(cr.classes_doc(area, out, grid, made, {})))
    return gt


def pins_of(gt: Path, area: str, **sources) -> dict:
    """The comparison pins of a store's raster as ``./mapnav area rasters --pin`` writes them (the rule left out)."""
    doc = json.loads((gt / cr.FOLDER / cr.CLASSES_FILE).read_text())
    return {"band_raster_sha256": {area: C.pixels_sha256(gt / cr.FOLDER / cr.RASTER)},
            "band_raster_grid": {area: cr.pin_of_grid(doc["grid"])},
            "band_raster_sources": {area: {"area_spec_sha256": hashlib.sha256(
                (gt.parent / "area.json").read_bytes()).hexdigest(), **sources}}}


def test_the_scorer_counts_carriageway_over_a_comparison_raster_alone(tmp_path):
    """A MapLadder area's GT directory holds its comparison raster and no frame raster: the compliance columns are
    measured over it (the frame and the band, in the raster's own grid), and its spawn still has no mask."""
    t = tags(20, 2)
    t[8:12, :] = 1                                                # a road, y 208..212
    index = np.full((24, 24), 2, np.uint16)                       # the band: pavement
    out, grid, made = cr.classes(spec(), t, band_m=2.0, band=(index, [("sidewalks",)]))
    gt = write_store(tmp_path, out, grid, made)
    ts = np.arange(0, 21, 1.0)
    traj = np.column_stack([ts, np.full_like(ts, 99.0), 199.0 + ts, np.zeros_like(ts)])   # north along x 99, in band
    metres, entries = C.carriageway_compliance(traj, np.zeros(len(ts), bool), gt)
    assert (metres, entries) == (0.0, 0)                          # the band beside the road is pavement
    across = np.column_stack([ts, np.full_like(ts, 110.0), 199.0 + ts, np.zeros_like(ts)])  # across the road
    metres, entries = C.carriageway_compliance(across, np.zeros(len(ts), bool), gt)
    assert metres == pytest.approx(4.0, abs=0.15) and entries == 1
    cls, fr = C.gt_raster(gt)
    assert cls.shape == (24, 24) and fr.mpp == 1.0 and not C.has_gt_raster(gt)


def test_a_comparison_needs_the_pinned_raster_grid_sources_and_rule(tmp_path):
    """``comparison_problems``: the pins the scorer config lacks; then, on this machine, the band raster missing, of
    another area, not the pinned pixels or grid, beside another area spec than it was made from, the out-of-area rule
    of the frame given not the pinned one, and the sources the caller names (this machine's area spec and stage) not
    the pinned ones, or not told (None) where the raster names one: an outdoor raster's stage this machine cannot tell;
    an indoor raster names none."""
    out, grid, made = cr.classes(spec(), tags(), band_m=0.0)
    gt = write_store(tmp_path / "a", out, grid, made)
    frame = tmp_path / "area_frame.json"
    frame.write_text(json.dumps({"frame_carla": {"x0": 100.0, "x1": 120.0, "y0": 200.0, "y1": 220.0},
                                 "carla_to_isaac": {"M": [[1, 0, 0], [0, 1, 0], [0, 0, 1]], "t": [0, 0, 0]},
                                 "margin_m": 20.0}))
    rule = area_rule_identity(frame)["area_rule_sha256"]
    cfg = {**pins_of(gt, "area_mlZ", stage_sha256="5" * 64), "area_rule_sha256": {"area_mlZ": rule}}
    here = {"area_spec_sha256": cfg["band_raster_sources"]["area_mlZ"]["area_spec_sha256"], "stage_sha256": "5" * 64}
    assert score.comparison_problems("area_mlZ", gt, frame, cfg, sources=here) == []
    assert score.comparison_problems("area_mlZ", scorer_config={}) == [
        "the scorer config pins no band raster and no band raster grid and no band raster sources and no out-of-area "
        "rule for area_mlZ"]
    assert "none under" in score.comparison_problems("area_mlZ", tmp_path / "none", None, cfg)[0]
    other = {**cfg, "band_raster_sha256": {"area_mlZ": "0" * 64}}
    assert "pixels sha256" in score.comparison_problems("area_mlZ", gt, frame, other)[0]
    moved = {**cfg, "band_raster_grid": {"area_mlZ": {**cfg["band_raster_grid"]["area_mlZ"], "x0": 101.0}}}
    assert "its grid" in score.comparison_problems("area_mlZ", gt, frame, moved)[0]
    wrong_rule = {**cfg, "area_rule_sha256": {"area_mlZ": "f" * 64}}
    assert "out-of-area rule" in score.comparison_problems("area_mlZ", gt, frame, wrong_rule)[0]
    new_stage = score.comparison_problems("area_mlZ", gt, frame, cfg, sources={**here, "stage_sha256": "6" * 64})
    assert len(new_stage) == 1 and "Isaac stage of sha256 555555555555" in new_stage[0]
    assert score.comparison_problems("area_mlZ", gt, frame, cfg, sources={**here, "stage_sha256": None}) == [
        "the band raster of area_mlZ was made from the Isaac stage of sha256 555555555555..., which this machine "
        "cannot tell"]                                  # a run's score would be refused: so is the run, before it starts
    indoors = {**cfg, "band_raster_sources": {"area_mlZ": {"area_spec_sha256": here["area_spec_sha256"]}}}
    assert score.comparison_problems("area_mlZ", gt, frame, indoors, sources={**here, "stage_sha256": None}) == []
    (gt.parent / "area.json").write_text(json.dumps({"area": "area_mlZ", "a newer spec": True}))
    assert "area spec" in score.comparison_problems("area_mlZ", gt, frame, cfg)[0]
    gt2 = write_store(tmp_path / "b", out, grid, made, area="area_mlY")
    cfg2 = {**pins_of(gt2, "area_mlY"), "area_rule_sha256": {"area_mlY": rule}}
    cfg2 = {k: {**v, "area_mlZ": v["area_mlY"]} for k, v in cfg2.items()}
    assert "of 'area_mlY', not 'area_mlZ'" in score.comparison_problems("area_mlZ", gt2, None, cfg2)[0]


def test_a_mapladder_comparison_episode_is_scored_only_with_its_pinned_raster(tmp_path):
    """``score_episode`` in comparison mode over a MapLadder store's truth (its G* folder with the comparison raster,
    the area spec beside it): scored with the raster, grid and sources the scorer config pins, the parameters naming
    the raster's pixels; refused when the raster's pixels or grid are not the pinned ones, when the G* or area spec
    beside it are not the ones it was made from, and when the run loaded another stage than its band was captured
    from."""
    dump = G.DATA / "truth" / "isaac-placement"                  # a run that enforced the pinned out-of-area rule
    truth = json.loads((dump / "episode_truth.json").read_text())
    loaded = truth["loaded_identity"]["stage_sha256"]
    s = spec(400, 100.0, x0=440.0, y0=-620.0)                     # a frame around the run's path
    t = tags(400, 2)
    t[180:220, :] = 1
    index = np.full((560, 560), 2, np.uint16)
    out, grid, made = cr.classes(s, t, band_m=20.0, band=(index, [("sidewalks",)]))
    gt = write_store(tmp_path / "store", out, grid, made, area="area_C", spec_doc=s,
                     gstar=G.gt_dir() / "gt_graph.json")
    gstar_sha = hashlib.sha256((gt / "gt_graph.json").read_bytes()).hexdigest()
    cfg = E.load_scorer_config()
    mine = pins_of(gt, "area_C", gt_graph_sha256=gstar_sha, stage_sha256=loaded)
    cfg = {**cfg, **{k: {**(cfg.get(k) or {}), **v} for k, v in mine.items()}}
    rec, P = E.score_episode(G.golden_record("isaac-placement", False), dump, gt_dir=gt, scorer_config=cfg)
    assert P["purpose"] == "comparison" and P["compliance_raster"] == cr.RASTER
    assert P["compliance_raster_sha256"] == C.pixels_sha256(out) == mine["band_raster_sha256"]["area_C"]
    assert score.validate(rec) == []
    stale = [({**cfg, "band_raster_sha256": {**cfg["band_raster_sha256"], "area_C": "0" * 64}}, "pixels"),
             ({**cfg, "band_raster_grid": {**cfg["band_raster_grid"], "area_C": {
                 **mine["band_raster_grid"]["area_C"], "metres_per_pixel": 0.5}}}, "grid"),
             ({**cfg, "band_raster_sources": {**cfg["band_raster_sources"], "area_C": {
                 **mine["band_raster_sources"]["area_C"], "stage_sha256": "7" * 64}}}, "stage"),
             ({**cfg, "band_raster_sources": {**cfg["band_raster_sources"], "area_C": {
                 **mine["band_raster_sources"]["area_C"], "gt_graph_sha256": "8" * 64}}}, "G\\*")]
    for bad, match in stale:
        with pytest.raises(E.BandRasterError, match=match):
            E.score_episode(G.golden_record("isaac-placement", False), dump, gt_dir=gt, scorer_config=bad)
    (gt.parent / "area.json").write_text(json.dumps({**s, "params_all": {}}))      # the spec changed since
    with pytest.raises(E.BandRasterError, match="area spec"):
        E.score_episode(G.golden_record("isaac-placement", False), dump, gt_dir=gt, scorer_config=cfg)
    rec2, P2 = E.score_episode(G.golden_record("isaac-placement", False), dump, gt_dir=gt, scorer_config=cfg,
                               purpose="diagnostic")              # a diagnostic scoring takes it
    assert P2["purpose"] == "diagnostic"


def test_the_pins_are_written_into_the_scorer_config_in_its_form_and_an_unchanged_pin_is_left(tmp_path, monkeypatch):
    """``write_comparison_pins``: an area's raster (pixels, grid, sources) and rule with their sources, each pin
    table's areas sorted, every other entry as it was, the file in its form; the same pins again write nothing (their
    texts stay, so the config's sha256); a pin that is no sha256, or a source the rule does not know, is refused."""
    path = tmp_path / "scorer_config.json"
    raw = E.SCORER_CONFIG.read_bytes()
    path.write_bytes(raw)
    before = json.loads(raw)
    monkeypatch.setattr(E, "SCORER_CONFIG", path)
    grid = {"x0": 1.0, "y0": -2.0, "metres_per_pixel": 0.25, "shape_hw": [4, 4],
            "carla_to_isaac": {"M": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0]}}
    pins = dict(band_raster_sha256="a" * 64, band_raster_grid=grid, band_raster_sources={"area_spec_sha256": "c" * 64},
                band_raster_source="made here", area_rule_sha256="b" * 64, area_rule_source="the frame")
    assert score.write_comparison_pins("area_mlZ", **pins) is True
    after = json.loads(path.read_text())
    for key in E.PIN_TABLES:
        assert list(after[key]) == sorted(after[key]) and set(after[key]) == set(before.get(key) or {}) | {"area_mlZ"}
        assert all(after[key][a] == before[key][a] for a in before.get(key) or {})
    assert after["band_raster_sha256"]["area_mlZ"] == "a" * 64 and after["area_rule_source"]["area_mlZ"] == "the frame"
    assert after["band_raster_grid"]["area_mlZ"] == grid
    assert {k: v for k, v in after.items() if k not in E.PIN_TABLES} == \
        {k: v for k, v in before.items() if k not in E.PIN_TABLES}
    written = path.read_bytes()
    assert written.decode() == json.dumps(after, indent=1, ensure_ascii=False) + "\n"
    assert score.load_scorer_config()["band_raster_sha256"]["area_mlZ"] == "a" * 64
    assert score.write_comparison_pins("area_mlZ", **{**pins, "band_raster_source": "made elsewhere, in other words",
                                                      "area_rule_source": "another text"}) is False
    assert path.read_bytes() == written
    with pytest.raises(ValueError, match="sha256"):
        score.write_comparison_pins("area_mlZ", **{**pins, "band_raster_sha256": "x"})
    with pytest.raises(ValueError, match="stage_sha256"):
        score.write_comparison_pins("area_mlZ", **{**pins, "band_raster_sources": {"stage_sha256": "nope"}})
    with pytest.raises(ValueError, match="not one of"):
        score.write_comparison_pins("area_mlZ", **{**pins, "band_raster_sources": {"capture_sha256": "d" * 64}})


# ----- the band capture's own pieces (the Isaac script, CPU parts) --------------------------------------------------
def test_the_band_capture_casts_one_ray_per_band_pixel_and_reads_the_nearest_label():
    """``sim.isaac.band_capture``: one ray down through every pixel centre of the band (the grid outside the frame, at
    the grid's own pixel centres), and a surface's label that of the nearest prim at or above its collider carrying
    one: USD semantics first, else a legacy label of type class; none above it: no label."""
    from mapnav_eval.sim.isaac import band_capture as bc
    grid = cr.grid_of(spec(), 20, 2.0)
    rows, cols, x, y, side = bc.grid_rays({"x0": grid.x0, "y0": grid.y0, "mpp": grid.mpp, "n": grid.n,
                                           "band_px": grid.band_px})
    assert side == 24 and len(rows) == 24 * 24 - 400
    gx, gy = grid.isaac_xy(rows, cols)
    assert np.allclose(x, gx) and np.allclose(y, gy) and (rows[:24] == 0).all()
    assert not ((rows >= 2) & (rows < 22) & (cols >= 2) & (cols < 22)).any()

    class Attr:
        def __init__(self, name, value):
            self.name, self.value = name, value

        def IsValid(self):
            return self.value is not None

        def Get(self):
            return self.value

        def GetName(self):
            return self.name

    class Prim:
        def __init__(self, path, attrs, parent=None):
            self.path, self.attrs, self.parent = path, attrs, parent

        def IsValid(self):
            return True

        def __bool__(self):
            return True

        def GetPath(self):
            return self.path

        def GetAttribute(self, name):
            return Attr(name, self.attrs.get(name))

        def GetAttributes(self):
            return [Attr(k, v) for k, v in self.attrs.items()]

        def GetParent(self):
            return self.parent

    root = Prim("/", {})
    world = Prim("/World", {}, root)
    road = Prim("/World/road", {"semantics:labels:class": ["roads"]}, world)
    mesh = Prim("/World/road/mesh", {}, road)
    legacy = Prim("/World/lamp", {"semantic:Semantics:params:semanticType": "class",
                                  "semantic:Semantics:params:semanticData": "pole"}, world)
    bare = Prim("/World/thing", {}, world)
    prims = {p.path: p for p in (root, world, road, mesh, legacy, bare)}

    class Stage:
        def GetPrimAtPath(self, path):
            return prims[path]
    cache = {}
    assert bc.label_of(Stage(), "/World/road/mesh", cache) == ("roads",)
    assert bc.label_of(Stage(), "/World/lamp", cache) == ("pole",)
    assert bc.label_of(Stage(), "/World/thing", cache) is None and "/World/thing" in cache
