"""mapnav_runner.run_map: a run's map (its node table, the frame its places were made in, the method's map image; world
-> map pixels) and the plain figure the harnesses' plot_run tools draw on (the crop around what is shown, the near
nodes, the caption)."""
import json
import os
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from mapnav_runner import inputs, run_map, truth


@pytest.fixture
def report(tmp_path):
    level = truth.level_files("C", "L2")
    nodes_world = {"warp": str(level["warp"]), "nodes": {"a": {"x": 10.0, "y": -5.0}, "b": {"x": 40.0, "y": 20.0}}}
    (tmp_path / "nodes_world.json").write_text(json.dumps(nodes_world))
    return {"nodes_world_file": str(tmp_path / "nodes_world.json"), "inputs": {"map": str(level["map"])}}


def test_a_runs_map_goes_through_the_warp_its_node_table_names(report):
    rm = run_map.RunMap(report)
    warp = truth.load_warp(truth.level_files("C", "L2")["warp"])
    pts = [[10.0, -5.0], [40.0, 20.0]]
    assert np.array_equal(rm.to_px(pts), np.atleast_2d(warp.world_to_map(np.asarray(pts, float))))
    assert rm.to_px([3.0, 4.0]).shape == (1, 2)                                   # one point: still (n, 2)
    px = rm.node_px()
    assert list(px) == ["a", "b"] and np.array_equal(px["b"], rm.to_px([[40.0, 20.0]])[0])
    assert rm.image.mode == "RGB" and rm.image.size == Image.open(report["inputs"]["map"]).size


def test_a_node_is_drawn_at_its_own_point_where_the_table_keeps_its_map_fractions(report, tmp_path):
    """The tables since the clean round keep each node's map fractions (``inputs.node_table``): a figure draws the
    node there and sends nothing back from the world. Control: the same table without them goes through the frame."""
    rm = run_map.RunMap(report)
    W, H = rm.warp.map_size_px
    table = json.loads((tmp_path / "nodes_world.json").read_text())
    table["nodes"]["a"].update(fx=0.25, fy=0.5)                # "a" keeps its fractions (not where its x, y map to)
    (tmp_path / "nodes_world.json").write_text(json.dumps(table))
    px = run_map.RunMap(report).node_px()
    assert np.array_equal(px["a"], [0.25 * W, 0.5 * H]) and not np.allclose(px["a"], rm.to_px([[10.0, -5.0]])[0])
    assert np.array_equal(px["b"], rm.to_px([[40.0, 20.0]])[0])                     # "b" keeps none: as before


def test_a_table_placed_through_a_drawing_is_never_drawn_through_the_warp_alone(report, tmp_path):
    """A node table says how it was placed (``frame``). One placed through its level's drawing is drawn through that
    drawing or refused: without the report's episode the level cannot be found; with a level whose warp is not the
    table's, or one that has no drawing, the frame would be another one. Control: the same table placed through its
    warp is drawn."""
    table = json.loads((tmp_path / "nodes_world.json").read_text())
    level = truth.level_files("C", "L2")
    sha = inputs.file_sha256(level["warp"])

    def made(frame, warp_sha256, episode="area_C-L2-dev-0001"):
        (tmp_path / "nodes_world.json").write_text(json.dumps({**table, "frame": frame, "warp_sha256": warp_sha256}))
        return run_map.RunMap({**report, "config": {"episode_id": episode} if episode else {}})
    for warp_sha256 in ("0" * 64, sha):                                             # through its warp: no check asked
        rm = made("warp", warp_sha256)
        assert rm.frame is rm.warp
    with pytest.raises(ValueError, match="its report names no episode"):
        made("drawing", sha, episode=None)
    with pytest.raises(ValueError, match="this machine's level has the warp"):
        made("drawing", "0" * 64)
    with pytest.raises(ValueError, match="this machine's level has none"):          # area C's levels have no drawing
        made("drawing", sha)


needs_store = pytest.mark.skipif(not os.environ.get("MAPNAV_STAGE1_PROFILE"),
                                 reason="needs the machine profile of a store that holds area N02 "
                                        "(MAPNAV_STAGE1_PROFILE)")


@pytest.fixture
def store_machine():
    """The store's machine profile, named for the process as a command names it (the runner's tests unset
    ``MAPNAV_MACHINE``; the root conftest puts the process's profile back after each test); nothing the truth reader
    cached under another profile is kept, before or after."""
    from mapnav_runner import areas, machine

    def forget():
        for cached in (getattr(truth, name) for name in dir(truth)):
            if callable(getattr(cached, "cache_clear", None)):
                cached.cache_clear()
    areas.use_machine(machine.load(os.environ["MAPNAV_STAGE1_PROFILE"]))
    forget()
    yield
    forget()


@needs_store
def test_on_a_sketch_a_run_s_map_goes_through_the_level_s_drawing(store_machine, tmp_path):
    """The fault this closes (the clean round, the second reviewer's note 82), on a real landmark sketch, the
    development building N02's L4: its node table is placed through the level's drawing (``truth.frame``), and read
    back through the warp alone a node lands far off its own drawn point (hundreds of map pixels at a point where the
    sketch draws several places as one). The run's map goes through the drawing: a path is drawn where the drawing
    tells it, a node at its own point (the table keeps its fractions), and a table of before, which keeps none,
    comes back through the drawing many times nearer than through the warp."""
    area, level = "mlN02", "L4"
    try:
        files = truth.level_files(area, level)
        frame = truth.frame(area, level)
    except (ValueError, OSError, KeyError) as exc:
        pytest.skip(f"this machine's store does not hold {area}'s {level}: {exc}")
    if getattr(frame, "type_name", None) != "drawing" or frame.plain:
        pytest.skip(f"{area}'s {level} has no sketch drawing here")
    W, H = frame.size
    drawn = json.loads(Path(files["drawn_graph"]).read_text())["nodes"]
    nodes = [{"id": f"t{i}", "fx": float(n["uv"][0]) / W, "fy": float(n["uv"][1]) / H, "kind": "junction"}
             for i, n in enumerate(sorted(drawn, key=lambda n: str(n["id"])))]
    (tmp_path / "topology.json").write_text(json.dumps({"nodes": nodes, "edges": []}))
    table = inputs.node_table(tmp_path / "topology.json", files["warp"], frame=frame)
    assert table["frame"] == "drawing" and all(table["nodes"][n["id"]]["fx"] == n["fx"] for n in nodes)
    report = {"nodes_world_file": str(tmp_path / "nodes_world.json"), "inputs": {"map": str(files["map"])},
              "config": {"episode_id": f"area_{area}-{level}-dev-0001"}}
    own = {n["id"]: np.array([n["fx"] * W, n["fy"] * H]) for n in nodes}

    def off(px):
        return np.array([float(np.hypot(*(np.asarray(px[k], float) - own[k]))) for k in own])
    (tmp_path / "nodes_world.json").write_text(json.dumps(table))
    rm = run_map.RunMap(report)
    assert rm.frame is frame and rm.frame is not rm.warp
    world = np.array([[v["x"], v["y"]] for v in table["nodes"].values()])
    assert np.array_equal(rm.to_px(world), frame.told_px(world))                    # a path: where the drawing tells it
    assert off(rm.node_px()).max() < 1e-6                                           # a node: at its own drawn point
    before = {**table, "nodes": {k: {f: v[f] for f in ("x", "y", "kind")} for k, v in table["nodes"].items()}}
    (tmp_path / "nodes_world.json").write_text(json.dumps(before))
    old = run_map.RunMap(report)
    through_frame = off(old.node_px())
    through_warp = off({k: np.atleast_2d(old.warp.world_to_map(np.array([[v["x"], v["y"]]])))[0]
                        for k, v in before["nodes"].items()})
    assert through_warp.max() > 100.0                                               # the fault, on this sketch
    assert through_frame.max() < 0.1 * through_warp.max() and float(np.median(through_frame)) < 0.5


def test_a_map_only_levels_run_goes_through_the_level_warp_and_has_no_nodes(report):
    """A run on a map-only level (inputs.Inputs.level) has no node table: its warp is the report's level_warp_file."""
    level = truth.level_files("C", "L2")
    rm = run_map.RunMap({"nodes_world_file": None, "level_warp_file": str(level["warp"]), "inputs": report["inputs"]})
    pts = [[10.0, -5.0], [40.0, 20.0]]
    warp = truth.load_warp(level["warp"])
    assert np.array_equal(rm.to_px(pts), np.atleast_2d(warp.world_to_map(np.asarray(pts, float))))
    assert rm.nodes_world is None and rm.node_px() == {}


def test_a_malformed_node_table_is_refused_with_its_path(report, tmp_path):
    (tmp_path / "nodes_world.json").write_text("{")
    with pytest.raises(ValueError, match=f"^{tmp_path / 'nodes_world.json'}: "):
        run_map.RunMap(report)


class Plain:                                    # Figure reads only the run map's image
    image = Image.new("RGB", (400, 300), (200, 200, 200))


def test_the_crop_keeps_a_margin_the_near_nodes_and_extends_to_what_it_must_show(tmp_path):
    focus = np.array([[100.0, 100.0], [150.0, 120.0]])
    nodes = {"in": np.array([60.0, 150.0]), "out": np.array([300.0, 250.0]), "edge": np.array([190.0, 160.0])}
    fig = run_map.Figure(Plain(), focus, 2.0, nodes)
    assert list(fig.lo) == [60, 60] and fig.crop.size == (2 * (190 - 60), 2 * (160 - 60))
    assert set(fig.near) == {"in", "edge"}                                        # inside the margin box, ends kept
    assert fig.xy((60, 60)) == (0.0, 0.0) and fig.xy((70, 65)) == (20.0, 10.0)
    wide = run_map.Figure(Plain(), focus, 1.0, nodes, extend=[nodes["out"]])
    assert set(wide.near) == {"in", "edge"}                                       # chosen before the extension
    assert list(wide.lo) == [60, 60] and wide.crop.size == (340 - 60, 290 - 60)  # "out" and its margin
    edge = run_map.Figure(Plain(), focus, 1.0, nodes, extend=[nodes["out"], np.array([390.0, 295.0])])
    assert edge.crop.size == (399 - 60, 299 - 60)                                 # clipped to the image
    size = edge.save(["first line", "second"], tmp_path / "f" / "fig.png")
    assert size == (339, 239 + 2 * (edge.big.size + 4) + 12) == Image.open(tmp_path / "f" / "fig.png").size
