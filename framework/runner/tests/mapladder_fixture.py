"""A small synthetic MapLadder archive for the tests of the MapLadder area tools (``mapnav_runner.areas``), the
episode draw (``episode_draw``) and its checks (``episode_checks``): every file an area uses, invented; nothing of a
real area.

- area_T (outdoors; the repository's mlT, a development area): a 400 m frame, a 13 x 13 grid of walkways 30 m apart
  (u = 4 m), a hub every level's map names, three top-K landmarks (the tower's zone is entered by no walk: its ideal
  walk steps off G*) and a landmark outside the top K, an R* of nine junctions; a node and an edge's polyline within
  the 10 m edge margin, and a longer second edge beside one of the grid's;
- area_U (indoors; mlU, a test area): a 20 m frame, a 12 x 12 grid 1.5 m apart (u = 0.25 m), a room, an entrance,
  four top-K landmarks, a hub the L0 map does not name (pending review, D2) and a longer second edge beside one of
  the grid's.

Each level's warp is a similarity onto a 2000 x 2000 px map (L3's turned by 180 degrees); each map is a 4 x 4 px PNG of
its level's own grey. ``write_archive(root)`` writes the archive (``DATASET_VERSION``, ``index.json``,
``data/<config>/<area>/...``); ``write_hub(hub, archive)`` a stand-in of the Hub, a folder holding the archive's maps
where the MapLadder dataset holds them and its truth where the truth dataset does (owner decision O51), which
``use_hub`` has the area tools download from (the real downloader, through ``file://`` URLs) with the tests' token in
HF_TOKEN; ``install(tmp_path,
monkeypatch)`` writes both (the Hub at ``tmp_path / "hub"``), the two areas' manifests (``areas.new_manifest``) into a
manifest folder of the test's own, names the areas' success zones (with the scorer config's) and makes this process's
machine profile one whose two area stores lie under ``tmp_path``. For the comparison rasters (``area_rasters``, D8):
``with_capture(root, rid)`` gives an area of the archive its frame capture and its spec's class table,
``band_capture`` stands in for the band's Isaac capture and ``own_scorer_config`` gives a test a scorer config of its
own to pin into (none of them is used unless a test calls it).
"""
from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import struct
from typing import Optional
import zlib

VERSION = "0.0.1-test"
HUB_TAG = "v0.0.1-test"
TOKEN = "hf_stand_in_token_of_the_runner_tests"      # the tests' access token: it reaches the Hub's host only
LEVELS = ("L0", "L1", "L2", "L3", "L4")
AREAS = {"mlT": {"dataset_area": "area_T", "split": "dev", "config": "outdoor_test_grid", "scale": "outdoor"},
         "mlU": {"dataset_area": "area_U", "split": "test", "config": "indoor_test_grid", "scale": "indoor"}}
ZONES = {f"area_{a}": v["scale"] for a, v in AREAS.items()}
MAP_PX = 2000


def png(grey: int = 0x80) -> bytes:
    """A 4 x 4 px PNG of one grey."""
    return png_rows([bytes([grey]) * 4] * 4)


def png_rows(rows) -> bytes:
    """An 8-bit grey PNG of ``rows`` (each one row's bytes, top first)."""
    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data) & 0xFFFFFFFF)
    raw = b"".join(b"\x00" + bytes(row) for row in rows)
    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", len(rows[0]), len(rows), 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))


def square(x0, y0, x1, y1):
    return [[x0, y0], [x1, y0], [x1, y1], [x0, y1]]


def length(pl) -> float:
    return sum(math.dist(pl[i], pl[i + 1]) for i in range(len(pl) - 1))


def grid(prefix: str, n: int, start: float, step: float):
    """An n x n grid of nodes ``<prefix><i>_<j>`` at (start + i step, start + j step) and its edges, each polyline
    from its u to its v (the dataset's rule); every horizontal edge's polyline holds its midpoint."""
    def nid(i, j):
        return f"{prefix}{i:02d}_{j:02d}"

    def xy(i, j):
        return [round(start + i * step, 3), round(start + j * step, 3)]
    nodes, edges = [], []
    for j in range(n):
        for i in range(n):
            deg = (i > 0) + (i < n - 1) + (j > 0) + (j < n - 1)
            nodes.append({"id": nid(i, j), "x": xy(i, j)[0], "y": xy(i, j)[1],
                          "kind": "junction" if deg >= 3 else "corner"})
    for j in range(n):
        for i in range(n):
            if i < n - 1:
                a, b = xy(i, j), xy(i + 1, j)
                edges.append({"id": f"e{len(edges)}", "u": nid(i, j), "v": nid(i + 1, j),
                              "polyline": [a, [round((a[0] + b[0]) / 2, 3), a[1]], b]})
            if j < n - 1:
                edges.append({"id": f"e{len(edges)}", "u": nid(i, j + 1), "v": nid(i, j),
                              "polyline": [xy(i, j + 1), xy(i, j)]})
    for e in edges:
        e["length_m"] = round(length(e["polyline"]), 6)
    return nodes, edges


def landmark(lid, kind, rank, front, rings, labels, top_k=True) -> dict:
    labels = labels if isinstance(labels, dict) else {L: labels for L in LEVELS}
    return {"id": lid, "kind": kind, "rank": rank, "top_k": top_k, "front_node": front, "footprint_world": rings,
            "labels": labels, "levels": list(LEVELS)}


def labels_docs(landmarks, hub, hub_place) -> dict:
    """Each level's labels: every landmark's (its footprint: one ring, or every ring of a place of several) and the
    hub's where the level names it."""
    out = {}
    for L in LEVELS:
        labs = []
        for lm in landmarks:
            lab = {"label_id": f"{L}-{lm['id']}", "text": lm["labels"][L], "target": lm["id"]}
            rings = lm["footprint_world"]
            lab.update({"footprint_rings": rings} if len(rings) > 1 else {"footprint": rings[0]})
            labs.append(lab)
        if hub["labels"].get(L):
            labs.append({"label_id": f"{L}-hub", "text": hub["labels"][L], "target": "hub", **hub_place})
        out[L] = {"level": L, "labels": labs}
    return out


def destinations(landmarks) -> list:
    return [{"id": lm["id"], "name": lm["labels"]["L1"], "label_id": f"L1-{lm['id']}", "front_node": lm["front_node"],
             "footprint": lm["footprint_world"][0]} for lm in landmarks]


def outdoor():
    """area_T: (area.json, G*, R*, each level's labels)."""
    frame = {"x0": 0.0, "y0": 0.0, "extent_m": 400.0, "world_frame": "isaac"}
    nodes, edges = grid("t", 13, 20.0, 30.0)
    bulge = next(e for e in edges if {e["u"], e["v"]} == {"t12_11", "t12_12"})
    bulge["polyline"] = [[380.0, 380.0], [392.0, 365.0], [380.0, 350.0]]       # its nodes inside, the line not ...
    bulge["length_m"] = round(length(bulge["polyline"]), 6)
    edges = [e for e in edges if {e["u"], e["v"]} != {"t11_12", "t12_12"}]      # ... and the only way to t12_12
    detour = [[170.0, 170.0], [185.0, 180.0], [200.0, 170.0]]                  # a longer way beside e(t05_05, t06_05)
    edges.append({"id": "e_detour", "u": "t05_05", "v": "t06_05", "polyline": detour, "length_m": round(length(detour), 6)})
    nodes.append({"id": "t_edge", "x": 396.0, "y": 200.0, "kind": "end"})       # a node within the edge margin
    edges.append({"id": "e_edge", "u": "t12_06", "v": "t_edge", "polyline": [[380.0, 200.0], [396.0, 200.0]],
                  "length_m": 16.0})
    landmarks = [
        landmark("lm_tower", "tower", 1, "t02_02", [square(86.0, 84.0, 96.0, 94.0)],
                 {**{L: "Clock tower" for L in LEVELS}, "L4": "Tower"}),
        landmark("lm_fountain", "group", 2, "t09_03", [square(295.0, 112.0, 305.0, 118.0)], "Fountain"),
        landmark("lm_library", "building", 3, "t04_10",
                 [square(145.0, 322.0, 160.0, 335.0), square(128.0, 336.0, 136.5, 346.0)], "Library"),
        landmark("lm_kiosk", "booth", None, "t06_09", [square(204.0, 292.0, 208.0, 296.0)], "Kiosk", top_k=False)]
    hub = {"kind": "square", "labels": {L: "Market square" for L in LEVELS},
           "branch_set_L4": ["t06_06", "t07_06", "t06_07"], "branch_representative": "t06_06"}
    rnodes, redges = [], []
    for b in range(3):
        for a in range(3):
            rnodes.append({"id": f"r{a}{b}", "x": 80.0 + 120.0 * a, "y": 80.0 + 120.0 * b, "kind": "junction"})
    at = {n["id"]: (n["x"], n["y"]) for n in rnodes}

    def road(u, v):
        redges.append({"id": f"re{len(redges)}", "u": u, "v": v, "length_m": round(math.dist(at[u], at[v]), 6)})
    for b in range(3):
        for a in range(3):
            if a < 2:
                road(f"r{a}{b}", f"r{a + 1}{b}")
            if b < 2:
                road(f"r{a}{b}", f"r{a}{b + 1}")
    for b in range(3):                       # each junction on the boundary gets a road out of the area
        for a in range(3):
            if (a, b) == (1, 1):
                continue
            x, y = at[f"r{a}{b}"]
            end = ((20.0 if a == 0 else 380.0), y) if a != 1 else (x, 20.0 if b == 0 else 380.0)
            eid = f"rx{a}{b}"
            rnodes.append({"id": eid, "x": end[0], "y": end[1], "kind": "end"})
            at[eid] = end
            road(f"r{a}{b}", eid)
    spec = {"area": "area_T", "frame": frame, "scale": {"unit_m": 4.0}, "hub": hub, "landmarks": landmarks,
            "exits": [], "plazas": [],
            "roads": [{"id": "road_0", "width_m": 8.0, "r_star_chain": list(range(len(redges)))}],
            "road_params": {"sidewalk_band_u": 1.0}, "params_all": {}, "area_name": {"text": "Grid quarter"}}
    gstar = {"world_frame": "isaac", "nodes": nodes, "edges": edges, "destinations": destinations(landmarks)}
    rstar = {"world_frame": "isaac", "nodes": rnodes, "edges": redges}
    return spec, gstar, rstar, labels_docs(landmarks, hub, {"world_position": [200.0, 200.0]})


def indoor():
    """area_U: (area.json, G*, R*, each level's labels)."""
    frame = {"x0": -5.0, "y0": -5.0, "extent_m": 20.0, "world_frame": "isaac"}
    nodes, edges = grid("u", 12, -3.5, 1.5)
    detour = [[11.5, 11.5], [12.25, 12.2], [13.0, 11.5]]                        # a longer way beside e(u10_10, u11_10)
    edges.append({"id": "e_detour", "u": "u10_10", "v": "u11_10", "polyline": detour, "length_m": round(length(detour), 6)})
    landmarks = [
        landmark("lm_piano", "piano", 1, "u02_02", [square(0.2, -0.3, 1.0, 0.3)], "Piano"),
        landmark("lm_desk", "desk", 2, "u07_03", [square(7.7, 0.4, 9.1, 0.8)], "Long desk"),
        landmark("lm_fridge", "refrigerator", 3, "u04_09", [square(3.0, 10.4, 3.4, 10.9)], "Refrigerator"),
        landmark("lm_shelf", "shelf", 4, "u05_05", [square(4.3, 4.3, 4.9, 4.9)], "Bookshelf")]
    room = square(5.0, 5.0, 9.0, 9.0)
    hub = {"kind": "room", "labels": {"L0": None, **{L: "Living room" for L in LEVELS[1:]}},
           "branch_set_L4": ["u07_07"], "branch_representative": "u07_07"}
    spec = {"area": "area_U", "frame": frame, "scale": {"unit_m": 0.25}, "hub": hub, "landmarks": landmarks,
            "exits": [{"node": "u00_06"}],
            "plazas": [{"id": "pz_living", "kind": "enclosed", "in_gstar": True, "outline_world": room,
                        "area_m2": 16.0, "entries": []}],
            "roads": [], "road_params": {},
            "params_all": {"plaza_outline_simplify_u": 0.3, "pull_tolerance_u": 0.35, "min_component_u2": 50.0},
            "area_name": {"text": "Test flat"}}
    gstar = {"world_frame": "isaac", "nodes": nodes, "edges": edges, "destinations": destinations(landmarks)}
    rstar = {"world_frame": "isaac", "nodes": [], "edges": []}
    return spec, gstar, rstar, labels_docs(landmarks, hub, {"footprint": room})


def warp(frame: dict, level: str) -> dict:
    """The level's warp: a similarity of the frame onto the map (L3's turned by 180 degrees)."""
    x0, y0, side = frame["x0"], frame["y0"], frame["extent_m"]
    theta, w0 = (180.0, [x0 + side, y0]) if level == "L3" else (0.0, [x0, y0 + side])
    return {"level": level, "map_size_px": [MAP_PX, MAP_PX], "world_frame": "isaac", "type": "similarity",
            "params": {"s": side / MAP_PX, "theta_deg": theta, "px0": [0.0, 0.0], "w0": w0, "image_y_down": True}}


def area_docs(rid: str) -> dict:
    """An area's dataset files: {path in its area folder: bytes}."""
    spec, gstar, rstar, labels = (outdoor if AREAS[rid]["scale"] == "outdoor" else indoor)()
    docs = {"area.json": spec, "truth/gt_graph/gt_graph.json": gstar, "truth/r_star/r_star.json": rstar}
    for L in LEVELS:
        docs[f"truth/{L}/warp.json"] = warp(spec["frame"], L)
        docs[f"truth/{L}/labels_PRIVATE.json"] = labels[L]
        docs[f"truth/{L}/drawn_graph_PRIVATE.json"] = {"level": L, "nodes": [], "edges": []}
        docs[f"truth/{L}/georef_PRIVATE.json"] = {"level": L, "note": "a file the repository does not use"}
    out = {rel: (json.dumps(doc, indent=1) + "\n").encode() for rel, doc in docs.items()}
    out.update({f"{L}/map_2000.png": png(0x60 + 0x10 * i) for i, L in enumerate(LEVELS)})
    return out


def write_archive(root: Path, *, version: str = VERSION, invalid=(), engines=None) -> Path:
    """The archive at ``root``; ``invalid``: (dataset area, level) pairs the index flags as not valid; ``engines``:
    {dataset area: the engine version its index entry names (``engine_version``)}, the others name none."""
    root = Path(root)
    files, entries = {}, {}
    for rid, a in AREAS.items():
        base = f"data/{a['config']}/{a['dataset_area']}"
        files.update({f"{base}/{rel}": raw for rel, raw in area_docs(rid).items()})
        entries[a["dataset_area"]] = {"config": a["config"],
                                      "valid": {L: (a["dataset_area"], L) not in invalid for L in LEVELS},
                                      "source_scene": "invented for the tests", "license": "mit"}
        if (engines or {}).get(a["dataset_area"]):
            entries[a["dataset_area"]]["engine_version"] = engines[a["dataset_area"]]
    for rel, raw in files.items():
        (root / rel).parent.mkdir(parents=True, exist_ok=True)
        (root / rel).write_bytes(raw)
    index = {"dataset": "MapLadder", "dataset_version": version, "engine": {"version": "0.0-test"}, "areas": entries,
             "files": {rel: {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
                       for rel, raw in sorted(files.items())}}
    (root / "index.json").write_text(json.dumps(index, indent=1) + "\n")
    (root / "DATASET_VERSION").write_text(version + "\n")
    return root


def area_path(root: Path, rid: str, rel: str) -> Path:
    """A file of an area's folder in the archive."""
    a = AREAS[rid]
    return Path(root) / "data" / a["config"] / a["dataset_area"] / rel


def reindex(root: Path, rid: str, rel: str) -> None:
    """Index a changed archive file again (the archive then agrees with itself, not with a manifest's pin)."""
    path = area_path(root, rid, rel)
    index = json.loads((Path(root) / "index.json").read_text())
    raw = path.read_bytes()
    index["files"][str(path.relative_to(root))] = {"sha256": hashlib.sha256(raw).hexdigest(), "bytes": len(raw)}
    (Path(root) / "index.json").write_text(json.dumps(index, indent=1) + "\n")


def edit_json(root: Path, rid: str, rel: str, change) -> None:
    """Change one JSON file of an area in the archive (``change(doc)`` edits it in place) and index it again."""
    path = area_path(root, rid, rel)
    doc = json.loads(path.read_text())
    change(doc)
    path.write_text(json.dumps(doc, indent=1) + "\n")
    reindex(root, rid, rel)


def hub_file(hub: Path, rid: str, level: str, tag: str = HUB_TAG) -> Path:
    """Where the stand-in Hub at ``hub`` holds an area's map of ``level``: the path the Hub resolves,
    ``datasets/<repo>/resolve/<tag>/`` and the map's path in the dataset (``areas.hub_path``)."""
    from mapnav_runner import areas
    a = AREAS[rid]
    return (Path(hub) / "datasets" / areas.HUB_REPO / "resolve" / tag
            / areas.hub_path({"config": a["config"], "area": a["dataset_area"]}, f"maps/{level}/map.png"))


def truth_file(hub: Path, rid: str, rel: str, tag: str = HUB_TAG) -> Path:
    """Where the stand-in Hub at ``hub`` holds an area's truth file ``rel`` (a store path, ``areas.HUB_TRUTH``): the
    truth dataset's ``datasets/<repo>/resolve/<tag>/`` and the file's archive path (``areas.archive_path``)."""
    from mapnav_runner import areas
    a = AREAS[rid]
    return (Path(hub) / "datasets" / areas.HUB_TRUTH_REPO / "resolve" / tag
            / areas.archive_path(a["config"], a["dataset_area"], rel))


def write_hub(hub: Path, archive: Path, tag: str = HUB_TAG) -> Path:
    """A stand-in of the Hub, a folder: every area's maps of ``archive`` (its ``<L>/map_2000.png``, byte for byte) where
    the MapLadder dataset holds them (``hub_file``) and its truth files where the truth dataset does (``truth_file``),
    and nothing else."""
    from mapnav_runner import areas
    for rid in AREAS:
        for L in LEVELS:
            target = hub_file(hub, rid, L, tag)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(area_path(archive, rid, f"{L}/map_2000.png").read_bytes())
        for rel in areas.HUB_TRUTH:
            target = truth_file(hub, rid, rel, tag)
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_bytes(area_path(archive, rid, areas.FILE_RULES[rel]).read_bytes())
    return Path(hub)


def use_hub(monkeypatch, hub: Path, endpoint: Optional[str] = None) -> None:
    """The area tools download from the stand-in Hub at ``hub``: ``areas.hf_download`` is the real downloader with the
    Hub's folder as its endpoint (a ``file://`` URL; ``endpoint``: another, such as a local server's), and HF_TOKEN
    holds the tests' token (``TOKEN``)."""
    import functools
    from mapnav_eval.scenes import base
    from mapnav_runner import areas
    monkeypatch.setattr(areas, "hf_download", functools.partial(base.hf_download,
                                                                endpoint=endpoint or Path(hub).as_uri()))
    monkeypatch.setenv("HF_TOKEN", TOKEN)


def install(tmp_path: Path, monkeypatch, **archive_kw):
    """(machine, archive): the archive under ``tmp_path`` and its maps on a stand-in Hub (``tmp_path / "hub"``,
    ``use_hub``), the areas' new manifests in a folder of the test's own, their success zones named, and this
    process's machine profile one with both area stores under ``tmp_path``."""
    import mapnav_eval.score as score
    from mapnav_runner import areas, machine as machine_mod
    from runner_support import zones_named
    archive = write_archive(tmp_path / "archive", **archive_kw)
    use_hub(monkeypatch, write_hub(tmp_path / "hub", archive))
    folder = tmp_path / "mapladder"
    folder.mkdir()
    monkeypatch.setattr(areas, "MANIFESTS", folder)
    for rid, a in AREAS.items():
        areas.write_manifest(rid, areas.new_manifest(rid, a["split"], a["dataset_area"], VERSION, HUB_TAG))
    m = machine_mod.Machine(experiments=tmp_path / "experiments", area_store=tmp_path / "store" / "areas",
                            sealed_area_store=tmp_path / "store" / "sealed_areas")
    monkeypatch.setattr(areas, "_MACHINE", m)
    zones_named(monkeypatch, {**score.load_scorer_config()["success_zones"], **ZONES})
    return m, archive


def drop_in(rid: str, machine, archive, **draw_kw):
    """Prepare (``--pin``) and draw (``--pin``) one area: (rows, the draw's record)."""
    from mapnav_runner import areas
    areas.prepare(rid, archive, machine=machine, pin=True)
    return areas.draw(rid, machine=machine, pin=True, **draw_kw)


# ----- the owner's slot fixes (O97: ``episode_draw.fix_slots``) -------------------------------------------------------
def slot_fixes(area: str, *fixes, decision: str = "O99") -> dict:
    """A slot fixes document of ``area``: each fix (slot, goal id, start node[, start shift]) under the tests' decision
    id; a start shift (O101) is the fix's ``{"dx_m", "dy_m"}``."""
    from mapnav_runner import episode_draw
    return {"schema_version": episode_draw.SLOT_FIXES_SCHEMA, "area": area,
            "fixes": [{"slot": f[0], "goal": f[1], "start": f[2], "decision": decision,
                       **({episode_draw.SLOT_FIX_SHIFT: f[3]} if len(f) > 3 else {})} for f in fixes]}


def own_pick(rows, slot: int):
    """(slot, goal id, start node) of the pick a slot's rows hold (the policy's, where no fix changed it)."""
    r = next(r for r in rows if r["slot"] == slot and r["map_level"] == "L1")
    return slot, r["goal"]["destination_id"], r["start"]["node"]


def inward_shift(data, rows, metres: float = 0.15):
    """(slot, start shift) for a start shift test (O101): the first slot whose start lies more than a metre beyond
    the start rule and inside the edge margin, its shift ``metres`` along x towards the frame's middle."""
    from mapnav_runner import episode_draw
    walks = episode_draw.Walks(data)
    x0, x1, y0, y1 = walks.box
    m = episode_draw.EDGE_MARGIN_M[data.scale]
    for r in rows:
        if r["map_level"] != "L1" or r["start_rule"]["margin_m"] <= 1.0:
            continue
        x, y = walks.pos[r["start"]["node"]]
        if x0 + m + 1.0 <= x <= x1 - m - 1.0 and y0 + m + 1.0 <= y <= y1 - m - 1.0:
            return r["slot"], {"dx_m": metres if x < (x0 + x1) / 2 else -metres, "dy_m": 0.0}
    raise AssertionError("no slot whose start may move a few centimetres")


def by_slot(rows) -> dict:
    """{slot: its rows, in their order}."""
    out = {}
    for r in rows:
        out.setdefault(r["slot"], []).append(r)
    return out


def another_pair(data, rows):
    """(slot, goal id, start node, its candidate) of a pair the policy did not pick that a slot's own cell admits:
    another goal than the slot's, from a start node no episode of the area uses (the first such, in slot and
    candidate order)."""
    from mapnav_runner import episode_draw
    walks = episode_draw.Walks(data)
    ids = {g["key"]: g["id"] for g in walks.goals}
    one = [r for r in rows if r["map_level"] == "L1"]
    starts = {r["start"]["node"] for r in one}
    cands = walks.candidates()
    for r in one:
        cell = (r["cell"]["length_class"], r["cell"]["start_class"])
        for c in cands:
            if (c["length_class"], c["start_class"]) == cell and ids[c["goal"]] != r["goal"]["destination_id"] \
                    and c["start"] not in starts:
                return r["slot"], ids[c["goal"]], c["start"], c
    raise AssertionError("no pair of a slot's own cell that the policy did not pick")


# ----- what a comparison raster is made from (``area_rasters``; the comparison rasters, D8) --------------------------
CAPTURE_PX = 40          # the frame capture's pixels a side: mlT's 10 m (its 20 m band 2 pixels), mlU's 0.5 m
CLASS_ROLES = {"0": {"role": "occluder", "names": ["Unlabeled"]}, "1": {"role": "road", "names": ["Roads"]},
               "2": {"role": "sidewalk", "names": ["SideWalks"]}, "3": {"role": "building", "names": ["Building"]}}
ENGINE_PARAMS = {"zebra_stripe_width_m": [0.3, 0.9], "zebra_stripe_length_m": [1.5, 8.0], "zebra_spacing_m": [0.6, 2.0],
                 "zebra_stripes_min": 3, "paint_parallel_deg": 10.0, "paint_overlap": 0.5,
                 "zebra_end_reach_m": [2.0, 4.0], "median_max_u": 6.0, "crossing_pair_offset_u": 1.5, "unit_m": 1.0,
                 "occluder_reach_m": 3.0}      # the engine's parameters the raster reads (its params_all)


def frame_capture(rid: str):
    """An area's invented frame capture (class ids, north up), as rows of bytes: pavement (2), outdoors a road across
    it (1, rows 18-21) and a building (3); indoors a wall (3) around the floor."""
    n, rows = CAPTURE_PX, []
    for r in range(n):
        if AREAS[rid]["scale"] == "indoor":
            rows.append(bytes([3]) * n if r in (0, n - 1) else bytes([3]) + bytes([2]) * (n - 2) + bytes([3]))
        elif 18 <= r < 22:
            rows.append(bytes([1]) * n)
        elif 30 <= r < 36:
            rows.append(bytes([2]) * 5 + bytes([3]) * 6 + bytes([2]) * (n - 11))
        else:
            rows.append(bytes([2]) * n)
    return rows


def with_capture(root: Path, rid: str) -> bytes:
    """The archive's area given what its comparison raster is made from: its frame capture (``inputs/topdown_tags.png``,
    indexed) and in its spec the class table of G.1 roles (``class_roles``), the capture's pin (``inputs``), the frame's
    metres a pixel and where the capture lies (``pixel_to_nav``, north up), and the engine's parameters the raster
    reads. Returns the capture's bytes."""
    raw = png_rows(frame_capture(rid))
    path = area_path(root, rid, "inputs/topdown_tags.png")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(raw)
    reindex(root, rid, "inputs/topdown_tags.png")

    def change(doc):
        doc["class_roles"] = CLASS_ROLES
        doc["inputs"] = {"topdown_tags.png": {"sha256": hashlib.sha256(raw).hexdigest()}}
        f = doc["frame"]
        mpp = f["mpp"] = f["extent_m"] / CAPTURE_PX
        f["pixel_to_nav"] = {"A": [[mpp, 0.0], [0.0, -mpp]],
                             "b": [f["x0"] + mpp / 2, f["y0"] + f["extent_m"] - mpp / 2]}
        doc["params_all"].update(ENGINE_PARAMS)
    edit_json(root, rid, "area.json", change)
    return raw


def isaac_stage(root: Path, monkeypatch, text: str = "#usda 1.0\n") -> Path:
    """An outdoor area's Isaac stage as a machine profile names it (``area_manifests``): a transplant manifest naming
    a one-layer stage (``text``), never loaded; its identity (``provenance.stage_identity``, as a run and the band
    capture record it) hashed with a cache of the test's own. Returns the manifest's path."""
    import mapnav_eval.provenance as prov
    layer = Path(root) / "stage" / "area.usda"
    layer.parent.mkdir(parents=True, exist_ok=True)
    layer.write_text(text)
    manifest = layer.parent / "transplant_manifest.json"
    manifest.write_text(json.dumps({"isaac_stage": str(layer)}) + "\n")
    real = getattr(prov.stage_identity, "real", prov.stage_identity)

    def stage_identity(stage_or_manifest, cache_dir=Path(root) / "identity_cache"):
        return real(stage_or_manifest, cache_dir)
    stage_identity.real = real
    monkeypatch.setattr(prov, "stage_identity", stage_identity)
    return manifest


def band_capture(label=("sidewalks",), calls: Optional[list] = None, loaded: Optional[str] = None):
    """A stand-in of ``area_rasters.capture_band`` (no Isaac): every band ray hits a surface labelled ``label``, and
    its record names the stage it was given (``provenance.stage_identity``), or ``loaded``; ``calls`` collects each
    call's (area, stage, grid, gpu_hold)."""
    import numpy as np

    def capture(area, stage, grid, machine, *, gpu_hold, work, log=print):
        from mapnav_eval.provenance import stage_identity
        if calls is not None:
            calls.append((area, stage, grid, gpu_hold))
        record = {"what": "a stand-in of the band capture", "rays": grid.side ** 2 - grid.n ** 2,
                  "ray": {"from_z": 1000.0, "length_m": 2000.0}, "labels": [list(label)],
                  "loaded_identity": {"stage_sha256": loaded or stage_identity(stage)["stage_sha256"]},
                  "paint": {"taken_out": 0}}
        return np.full((grid.side, grid.side), 2, np.uint16), [tuple(label)], record
    return capture


def engine_libraries(monkeypatch) -> None:
    """A stand-in for the MapLadder engine's libraries (``comparison_raster.library_problems`` finds none), for the
    tests of what a raster is made from and pinned by. The reference venv (``uv.lock``, Python 3.13) holds other
    numpy, scipy and shapely versions than the engine pins (``ENGINE_LIBRARIES``), so ``./mapnav area rasters`` there
    refuses, naming them; its refusal keeps its own test
    (``test_area_rasters.py::test_a_raster_of_another_stage_or_other_libraries_is_refused_before_its_capture``)."""
    from mapnav_eval.score import comparison_raster as cr
    monkeypatch.setattr(cr, "library_problems", lambda: [])


def own_scorer_config(tmp_path: Path, monkeypatch) -> Path:
    """The scorer config this test's comparison pins are written into and read from: a copy of the repository's, which
    the scorer's functions the runner calls about them read and write in its place (``mapnav_eval.score``'s
    ``load_scorer_config``, ``write_comparison_pins``, ``comparison_unpinned``, ``comparison_problems``; each stand-in
    keeps the scorer's own as ``real``). Returns its path."""
    import mapnav_eval.score as score
    names = ("load_scorer_config", "write_comparison_pins", "comparison_unpinned", "comparison_problems")
    real = {n: getattr(getattr(score, n), "real", getattr(score, n)) for n in names}
    own = Path(tmp_path) / "scorer_config.json"
    own.write_bytes(Path(real["load_scorer_config"]()["_path"]).read_bytes())

    def load_scorer_config(path=None):
        return real["load_scorer_config"](path or own)

    def write_comparison_pins(area, **kw):
        return real["write_comparison_pins"](area, **{"path": own, **kw})

    def comparison_unpinned(area, scorer_config=None):
        return real["comparison_unpinned"](area, load_scorer_config() if scorer_config is None else scorer_config)

    def comparison_problems(area, gt_dir=None, area_frame=None, scorer_config=None, sources=None):
        return real["comparison_problems"](area, gt_dir, area_frame,
                                           load_scorer_config() if scorer_config is None else scorer_config,
                                           sources=sources)
    for stand_in in (load_scorer_config, write_comparison_pins, comparison_unpinned, comparison_problems):
        stand_in.real = real[stand_in.__name__]
        monkeypatch.setattr(score, stand_in.__name__, stand_in)
    return own
