"""A MapLadder area's redesigned maps (Stage 2's map redesigns, MAINTAINING 5.60; Round 1's M3^A, DECISIONS O114): a
map level of the area of its own, a level's drawing redrawn by one of the toolkit's pure passes
(``mapnav_toolkit.map_redesign``) from that level's public drawn scene. ``REDESIGNS`` lists them: ``L3A``, M3
(L3) redrawn by ``redesign_a/1`` (M3^A).

    ./mapnav area redesign <A> --pin [--level L3A]      make and pin the level (the manifest pins none of it yet)
    ./mapnav area redesign <A>                          another machine: each pinned level made again into the store

THE SCENE (``drawn_scene``): what the level's picture draws, in its pixels, as a closed ``mapnav.drawn_scene/1``
document, built on the evaluation side from the level's drawn graph and labels (truth files, never a method input) by
Stage 3C's rule (8 Dec 2026, fixed on the development areas before any test area was redrawn):
- vertices and ways: the drawn graph's node ``uv`` and edge ``polyline_px``, clipped to the picture, each way's ends its
  vertices' points; repeated points dropped (a way left with one point dropped); a way from a vertex to itself split at
  its middle point by a vertex of its own; no private field (G* ids, world positions, branch sets) is copied;
- labels: each drawn label's text and box centre (labels.json ``text`` and ``page_box_px``), in label id order: a label
  whose nearest drawn way lies within ``ATTACH_SHARE`` x the picture's diagonal is attached to it (an end vertex within
  ``END_PX`` of the foot that holds no label yet takes it; else the way is split at the foot by a vertex of the label's
  own, or, where the foot is a labelled end, the label stays an isolated vertex at its box centre); any other label is
  an isolated labelled vertex at its box centre;
- frame exits: the vertices of one way within ``EXIT_SHARE`` x the diagonal of the bounding box of all drawn ways;
- environment: indoor for an area whose config is indoor, else outdoor; no scale (``redesign_a/1`` reads none);
- with ``open_ways`` (a scene for ``redesign_b/1``): each way the drawing draws as a path across open floor (its drawn
  graph's kind ``open_area``, dotted on the picture) carries ``open``; L3A's scene carries none.
No trip, goal, start, slot, closure or world input reaches it: the pass is blind to them (Stage 2's T4).

THE PICTURE (``make``): the level's rule over the scene, rendered by ``map_redesign.render`` (its PNG). It is kept only
when its checks pass (``checks``): T1, every protected vertex of the scene (a label, an exit) is in the result and every
label's text is drawn (in its SVG); T2, every protected shortest drawn path keeps its length within ``T2_TOL_PX`` and
every pair stays connected or not as it was. A redesign of A draws on a white page: the drawing's own picture is not
read, only its size.

THE LEVEL'S FILES (``files_of``): ``maps/<level>/map.png``; its warp and labels are the redrawn level's own files (the
pass keeps the picture's frame: its size and every kept vertex at its pixel), so the evaluation side reads a map point
and names a goal on it as on that level; it has no drawn graph of its own. Its reading is the paid parse of its own
picture (``./mapnav parse-map``), named under ``parses.<level>`` (null until it is made).

THE PIN (the manifest's ``redesign_levels.<level>``, ``pin_block``): what the level is, its map file by sha256 (and its
pixels' sha256), the pass's counts and checks (never a label's text or a vertex id: a test area's manifest holds pins
only, O24) and the keys its bytes depend on (``pin_keys``: this module's code, the toolkit pass's file, Pillow's and
FreeType's versions, the scene inputs' pins). Another machine makes it again, the pinned bytes, or is refused with the
keys that moved.

ITS ROWS (``rows``): each of the area's rows at the redrawn level, with the level's own fields set to the level (its
episode id, ``map_level``, the same two in its public block); the goal keeps that level's name (the labels are its
bytes) and everything else is its row's. Derived, never stored: ``truth.episode_rows`` adds them after the area's pinned
rows (``area_families``), as a BIM floor's updated plans' rows (``bim_updated``), so the pinned episodes and every pin
of the draw stay as drawn. A run on the level is a row of its own (its level, and the row label ``ROW_LABELS``).
"""
from __future__ import annotations

import copy
import hashlib
import html
import io
import json
import math
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

KIND = "redesign_map"
REDESIGNS = {"L3A": {"of": "L3", "rule": "redesign_a/1",
                     "map": "M3 redrawn by redesign_a/1 (M3^A): short unnamed dead ends pruned, junction dots, branch "
                            "pips, first-place callouts and way numbers added"},
             "L0B": {"of": "L0", "rule": "redesign_b/1",
                     "map": "M0 overlaid by redesign_b/1 (M0^B, O115): verify-before-commit eye marks on avoidable "
                            "chains (>= d_min, contracted open areas) and hatching on doors / narrow passages"}}
ROW_LABELS = {"redesign_a/1": "redesign A", "redesign_b/1": "redesign B"}   # a run on a redesigned level (episode.row_label)
ATTACH_SHARE = 0.15                 # a label attaches to the nearest drawn way within this share of the diagonal
EXIT_SHARE = 0.02                   # a vertex of one way this near the ways' bounding box is a frame exit
END_PX = 2.0                        # a foot this near a way's end vertex is that vertex
T2_TOL_PX = 1.0                     # T2: a protected shortest path keeps its length within this


class RedesignRefused(ValueError):
    """A redesigned level that cannot be made, checked or served."""


def is_redesign(level) -> bool:
    return isinstance(level, str) and level in REDESIGNS


def of_level(level: str) -> str:
    """The level whose drawing ``level`` redraws (``L3A`` -> ``L3``)."""
    return REDESIGNS[level]["of"]


def files_of(level: str) -> Tuple[str]:
    """The level's own store file: its map."""
    return (f"maps/{level}/map.png",)


def base_files(level: str) -> Tuple[str, str]:
    """(warp, labels) store paths a redesigned level reads: the redrawn level's own."""
    of = of_level(level)
    return f"truth/{of}/warp.json", f"truth/{of}/labels.json"


def scene_inputs(level: str) -> Tuple[str, ...]:
    """The store files the level's scene is built from: the redrawn level's drawn graph, labels and map (and, for
    ``redesign_b/1``, its warp for the drawn scale ``m_per_px``)."""
    of = of_level(level)
    base = (f"truth/{of}/drawn_graph.json", f"truth/{of}/labels.json", f"maps/{of}/map.png")
    if REDESIGNS[level]["rule"] == "redesign_b/1":
        return (*base, f"truth/{of}/warp.json")
    return base


# ----- the scene ------------------------------------------------------------------------------------------------------
def _foot(p, a, b):
    """(distance, t, foot point) of p on the segment a-b."""
    dx, dy = b[0] - a[0], b[1] - a[1]
    t = max(0.0, min(1.0, ((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / max(dx * dx + dy * dy, 1e-12)))
    q = (a[0] + t * dx, a[1] + t * dy)
    return math.dist(p, q), t, q


def _dedup(points):
    out = [points[0]]
    for p in points[1:]:
        if math.dist(p, out[-1]) > 1e-6:
            out.append(p)
    return out


def drawn_scene(drawn_graph: dict, labels: dict, size: Sequence[int], environment: str, *,
                open_ways: bool = False) -> Tuple[dict, dict]:
    """The level's public drawn scene (module docstring) and a report of how it was built (counts only)."""
    from mapnav_toolkit.map_redesign import SCHEMA, Scene
    W, H = int(size[0]), int(size[1])
    diag = math.hypot(W, H)

    def clip(p):
        return [min(max(float(p[0]), 0.0), float(W)), min(max(float(p[1]), 0.0), float(H))]

    verts = {n["id"]: {"id": n["id"], "xy": clip(n["uv"])} for n in drawn_graph["nodes"]}
    ways, report = [], {"loops_split": 0, "dropped_zero_ways": 0, "labels": 0, "labels_on_ways": 0,
                        "labels_isolated": 0, "frame_exits": 0}
    for e in drawn_graph["edges"]:
        flag = {"open": True} if open_ways and e.get("kind") == "open_area" else {}
        pts = [clip(p) for p in e["polyline_px"]]
        pts[0], pts[-1] = verts[e["u"]]["xy"], verts[e["v"]]["xy"]
        clean = _dedup(pts)
        if len(clean) < 2:
            report["dropped_zero_ways"] += 1
            continue
        if e["u"] == e["v"]:
            mid = len(clean) // 2
            if mid == 0 or mid == len(clean) - 1:
                report["dropped_zero_ways"] += 1
                continue
            vid = f"{e['id']}_mid"
            verts[vid] = {"id": vid, "xy": clean[mid]}
            ways.append({"id": e["id"] + "_a", "u": e["u"], "v": vid, "points": clean[:mid + 1], **flag})
            ways.append({"id": e["id"] + "_b", "u": vid, "v": e["v"], "points": clean[mid:], **flag})
            report["loops_split"] += 1
            continue
        ways.append({"id": e["id"], "u": e["u"], "v": e["v"], "points": clean, **flag})
    for i, lab in enumerate(sorted(labels["labels"], key=lambda l: l["label_id"])):
        x0, y0, x1, y1 = lab["page_box_px"]
        c = clip([(x0 + x1) / 2, (y0 + y1) / 2])
        best = None
        for wi, w in enumerate(ways):
            for si, (a, b) in enumerate(zip(w["points"], w["points"][1:])):
                d, t, q = _foot(c, a, b)
                if best is None or d < best[0]:
                    best = (d, wi, si, t, q)
        vid = f"lab{i}"
        report["labels"] += 1
        if best is None or best[0] > ATTACH_SHARE * diag:
            verts[vid] = {"id": vid, "xy": c, "label": lab["text"], "label_xy": c}
            report["labels_isolated"] += 1
            continue
        _, wi, si, _, q = best
        w, q = ways[wi], [float(q[0]), float(q[1])]
        for end, vtx in ((w["points"][0], w["u"]), (w["points"][-1], w["v"])):
            if math.dist(q, end) < END_PX and "label" not in verts[vtx]:
                verts[vtx]["label"], verts[vtx]["label_xy"] = lab["text"], c
                report["labels_on_ways"] += 1
                break
        else:
            pts = w["points"]
            first, second = _dedup(pts[:si + 1] + [q]), _dedup([q] + pts[si + 1:])
            if len(first) < 2 or len(second) < 2:       # the foot is an end that holds a label already
                verts[vid] = {"id": vid, "xy": c, "label": lab["text"], "label_xy": c}
                report["labels_isolated"] += 1
            else:
                verts[vid] = {"id": vid, "xy": q, "label": lab["text"], "label_xy": c}
                keep = {"open": True} if w.get("open") else {}
                ways[wi:wi + 1] = [{"id": w["id"] + f"_{vid}a", "u": w["u"], "v": vid, "points": first, **keep},
                                   {"id": w["id"] + f"_{vid}b", "u": vid, "v": w["v"], "points": second, **keep}]
                report["labels_on_ways"] += 1
    degree = {k: 0 for k in verts}
    for w in ways:
        degree[w["u"]] += 1
        degree[w["v"]] += 1
    if ways:
        xs = [p[0] for w in ways for p in w["points"]]
        ys = [p[1] for w in ways for p in w["points"]]
        bx0, bx1, by0, by1 = min(xs), max(xs), min(ys), max(ys)
        for k, v in verts.items():
            x, y = v["xy"]
            if degree[k] == 1 and min(x - bx0, bx1 - x, y - by0, by1 - y) <= EXIT_SHARE * diag:
                v["frame_exit"] = True
                report["frame_exits"] += 1
    scene = {"schema": SCHEMA, "size": [W, H], "environment": environment, "vertices": list(verts.values()),
             "ways": ways}
    Scene.from_dict(scene)                                  # closed and valid, or refused here
    report.update(vertices=len(verts), ways=len(ways))
    return scene, report


def checks(before, after, svg: bytes) -> dict:
    """T1 and T2 of the pass's result against its scene (module docstring), counts and verdicts only."""
    from mapnav_toolkit.map_redesign import protected_distances
    kept = {v.id for v in after.vertices}
    protected = [v for v in before.vertices if v.protected]
    text = svg.decode("utf-8")
    t1_missing = sum(1 for v in protected if v.id not in kept)
    labels_missing = sum(1 for v in before.vertices if v.label and html.escape(v.label) not in text)
    d0, d1 = protected_distances(before), protected_distances(after)
    finite_same = all(math.isfinite(d1[k]) == math.isfinite(d) for k, d in d0.items())
    change = max([0.0] + [abs(d1[k] - d) for k, d in d0.items() if math.isfinite(d) and math.isfinite(d1[k])])
    return {"T1": {"protected": len(protected), "protected_missing": t1_missing, "labels_missing": labels_missing,
                   "pass": t1_missing == 0 and labels_missing == 0},
            "T2": {"pairs": len(d0), "max_change_px": round(change, 6), "connectivity_same": finite_same,
                   "pass": finite_same and change <= T2_TOL_PX}}


def environment_of(manifest: dict) -> str:
    return "indoor" if str((manifest.get("dataset") or {}).get("config")).startswith("indoor") else "outdoor"


def m_per_px(warp_path: Path) -> float:
    """Mean local scale (metres per pixel) of a level's eval warp at its three quartile diagonals (Stage 4A, O115)."""
    import numpy as np
    from . import truth
    w = truth.load_warp(warp_path)
    W, H = w.map_size_px
    return float(np.mean(w.local_scale([[W * 0.25, H * 0.25], [W * 0.5, H * 0.5], [W * 0.75, H * 0.75]])))


def checks_b(before, after, base_image, png: bytes, mask: bytes) -> dict:
    """T1 and T2 of ``redesign_b/1``: pixel diff stays inside the glyph mask (T1) and scene vertices/ways are
    unchanged (T2); counts and verdicts only."""
    import numpy as np
    from PIL import Image
    orig = np.asarray(base_image.convert("RGB"))
    with Image.open(io.BytesIO(png)) as im:
        new = np.asarray(im.convert("RGB"))
    with Image.open(io.BytesIO(mask)) as im:
        m = np.asarray(im) > 0
    diff = np.any(orig != new, axis=-1)
    changed_px = int(diff.sum())
    outside_mask = int((diff & ~m).sum())
    vertices_same = [(v.id, v.xy, v.label) for v in before.vertices] == [(v.id, v.xy, v.label) for v in after.vertices]
    ways_same = [(w.id, w.u, w.v, w.points, w.open) for w in before.ways] == \
                [(w.id, w.u, w.v, w.points, w.open) for w in after.ways]
    return {"T1": {"changed_px": changed_px, "outside_mask": outside_mask, "pass": outside_mask == 0},
            "T2": {"vertices_same": vertices_same, "ways_same": ways_same, "pass": vertices_same and ways_same}}


def _build(level: str, folder: Path, manifest: dict) -> Tuple[dict, dict]:
    """Render a redesigned level's assets dict (``png``, ``svg``, ``mask``, ``metrics``) and its pin record."""
    from PIL import Image
    from mapnav_toolkit import map_redesign as R
    from .areas import read_checked
    if not is_redesign(level):
        raise RedesignRefused(f"{level!r} is not a redesigned level ({sorted(REDESIGNS)})")
    rule = REDESIGNS[level]["rule"]
    inputs_rels = scene_inputs(level)
    paths = {rel: read_checked(folder, rel, manifest) for rel in inputs_rels}
    graph_rel, labels_rel, map_rel = inputs_rels[:3]
    with Image.open(paths[map_rel]) as im:
        size = im.size
        base_image = im.convert("RGB") if rule == R.B_RULE else None
    scene_doc, report = drawn_scene(json.loads(paths[graph_rel].read_text()), json.loads(paths[labels_rel].read_text()),
                                    size, environment_of(manifest), open_ways=(rule == R.B_RULE))
    if rule == R.A_RULE:
        scene = R.Scene.from_dict(scene_doc)
        result = R.redesign_a(scene)
        assets = R.render(result)
        verdicts = checks(scene, result.scene, assets["svg"])
        if not all(v["pass"] for v in verdicts.values()):
            raise RedesignRefused(f"{level}: the redesign's checks failed: "
                                  + json.dumps({k: v for k, v in verdicts.items() if not v["pass"]}, sort_keys=True))
        m = result.metrics
        glyphs = {}
        for g in result.glyphs:
            glyphs[g["kind"]] = glyphs.get(g["kind"], 0) + 1
        scene_bytes = json.dumps(scene_doc, sort_keys=True, ensure_ascii=False).encode("utf-8")
        record = {"scene": {**report, "sha256": hashlib.sha256(scene_bytes).hexdigest()},
                  "metrics": {"stubs_pruned": m["stubs_pruned"], "ways_pruned": len(m["ways_pruned"]),
                              "junction_bits_before": round(m["junction_bits_before"], 6),
                              "junction_bits_after": round(m["junction_bits_after"], 6),
                              "callouts_added": m["callouts_added"],
                              "protected_paths_unchanged": bool(m["protected_paths_unchanged"]),
                              "protected_vertices": len(m["protected_vertices"]), "glyphs": glyphs},
                  "checks": verdicts, "size_px": list(size)}
        return assets, record
    if rule == R.B_RULE:
        mpp = m_per_px(paths[inputs_rels[3]])
        scene_doc["m_per_px"] = mpp
        scene = R.Scene.from_dict(scene_doc)
        result = R.redesign_b(scene)
        assets = R.render(result, base_image=base_image)
        verdicts = checks_b(scene, result.scene, base_image, assets["png"], assets["mask"])
        if not all(v["pass"] for v in verdicts.values()):
            raise RedesignRefused(f"{level}: the redesign's checks failed: "
                                  + json.dumps({k: v for k, v in verdicts.items() if not v["pass"]}, sort_keys=True))
        m = result.metrics
        glyphs = {}
        for g in result.glyphs:
            glyphs[g["kind"]] = glyphs.get(g["kind"], 0) + 1
        scene_bytes = json.dumps(scene_doc, sort_keys=True, ensure_ascii=False).encode("utf-8")
        record = {"scene": {**report, "open_ways": sum(1 for w in scene.ways if w.open),
                            "m_per_px": round(mpp, 6), "sha256": hashlib.sha256(scene_bytes).hexdigest()},
                  "metrics": {"eye_marks": m["eye_marks"], "junctions": m["junctions"],
                              "vertex_junctions": m["vertex_junctions"],
                              "contracted_vertices": m["contracted_vertices"],
                              "mark_density_per_junction": round(m["mark_density_per_junction"], 6),
                              "density_dev_target_met": bool(m["density_dev_target_met"]),
                              "d_min_m": m["d_min_m"],
                              "hatched_passage_count": m["hatched_passage_count"],
                              "marked_chains": len(m["marked_chains"]), "glyphs": glyphs},
                  "checks": verdicts, "size_px": list(size),
                  "svg_sha256": hashlib.sha256(assets["svg"]).hexdigest()}
        return assets, record
    raise RedesignRefused(f"{level}: rule {rule} is not drawn by this module")


def make(level: str, folder: Path, manifest: dict) -> Tuple[bytes, dict]:
    """The level's picture (PNG bytes) and its record (counts, the pass's metrics without any text, the checks), from
    the store's scene inputs, each checked against its pin; refused when a check fails."""
    assets, record = _build(level, folder, manifest)
    return assets["png"], record


def make_assets(level: str, folder: Path, manifest: dict) -> Tuple[dict, dict]:
    """The level's full rendered assets dict (``png``, ``svg``, ``mask``, ``metrics``) and its pin record."""
    return _build(level, folder, manifest)


def pixels_sha256(png: bytes) -> str:
    """The sha256 of a picture's RGB pixels (row-major), whatever its PNG encoding."""
    import numpy as np
    from PIL import Image
    with Image.open(io.BytesIO(png)) as im:
        return hashlib.sha256(np.asarray(im.convert("RGB")).tobytes()).hexdigest()


# ----- the rows -------------------------------------------------------------------------------------------------------
def row_of(row: dict, level: str) -> dict:
    """A row at a redesigned level: the redrawn level's row with the level's own fields set to the level."""
    from .episode_draw import episode_id
    from .inputs import parse_episode_id
    area, at, split = parse_episode_id(row["episode_id"])
    of = of_level(level)
    if at != of or row.get("map_level") != of:
        raise RedesignRefused(f"{row['episode_id']} is not a row of {of}")
    out = copy.deepcopy(row)
    eid = episode_id(area, level, split, row["slot"])
    out["episode_id"], out["map_level"] = eid, level
    out["public"]["episode_id"], out["public"]["map_level"] = eid, level
    return out


def levels_of(manifest: dict) -> List[str]:
    """The redesigned levels a manifest pins, in ``REDESIGNS``' order."""
    pinned = manifest.get("redesign_levels") or {}
    return [L for L in REDESIGNS if L in pinned]


def rows(manifest: dict, pinned_rows: Sequence[dict]) -> List[dict]:
    """The rows of the area's redesigned levels (module docstring), level by level, each in its pinned rows' order."""
    out = []
    for level in levels_of(manifest):
        out += [row_of(r, level) for r in pinned_rows if r.get("map_level") == of_level(level)]
    return out


# ----- the pin --------------------------------------------------------------------------------------------------------
RUNNER = "framework/runner/src/mapnav_runner"
TOOLKIT_PASS = "framework/toolkit/src/mapnav_toolkit/map_redesign.py"
# The toolkit pass's definitions a rule's picture depends on (its scene's reading, the pass, the renderer); a change of
# another rule's pass in the same file (redesign_b/1's) moves no key of this rule's levels.
TOOLKIT_NAMES = {"redesign_a/1": ("SCHEMA", "A_RULE", "B_RULE", "_keys", "_num", "_xy", "_text", "Vertex", "Way",
                                  "Scene", "_graph", "_distances", "protected_distances", "junction_bits", "_chain",
                                  "_segment_distance", "_along", "_numbered_junctions", "Redesign", "redesign_a",
                                  "_primitives", "_draw", "_png_bytes", "_svg", "render"),
                 "redesign_b/1": ("SCHEMA", "A_RULE", "B_RULE", "D_MIN_M", "DETOUR_MAX", "LEGENDS", "_keys", "_num",
                                  "_xy", "_text", "Vertex", "Way", "Scene", "_graph", "_distances", "_along",
                                  "Redesign", "contraction", "_inside", "redesign_b", "_primitives", "_draw",
                                  "_png_bytes", "_svg", "render")}
PIN_BOOKKEEPING = ("PIN_BOOKKEEPING", "RUNNER", "TOOLKIT_PASS", "TOOLKIT_NAMES", "pin_keys", "moved_keys", "pin_block",
                   "block_problems", "level_files", "made_again", "make_assets", "ROW_LABELS", "row_of", "rows",
                   "levels_of", "RedesignRefused", "__all__")


def pin_keys(level: str, manifest: dict, read=None) -> dict:
    """Every key the level's bytes depend on: this module's code (every top-level definition but the pin's bookkeeping
    and the rows'), the toolkit pass's definitions its rule draws with (``TOOLKIT_NAMES``), Pillow's and FreeType's
    versions and the scene inputs' pins."""
    from PIL import features
    from .bim_episodes import Except, named_sha256, repo_read
    from .bim_numbered import _pillow
    read = read or repo_read
    files = manifest.get("files") or {}
    return {"code_sha256": named_sha256([(f"{RUNNER}/mapladder_redesign.py", Except(PIN_BOOKKEEPING))], read),
            "toolkit_sha256": named_sha256([(TOOLKIT_PASS, TOOLKIT_NAMES[REDESIGNS[level]["rule"]])], read),
            "pillow": _pillow(),
            "freetype": features.version("freetype2"),
            "inputs": {rel: (files.get(rel) or {}).get("sha256") for rel in scene_inputs(level)}}


def moved_keys(block: dict, now: dict) -> List[str]:
    """Each key whose pinned value differs from ``now``'s, as ``<key> <at pin> at pin, <now> now``."""
    was = (block or {}).get("pin_keys") or {}
    shown = (lambda v: json.dumps(v, sort_keys=True) if isinstance(v, dict) else str(v))
    return [f"{k} {shown(was.get(k))} at pin, {shown(now.get(k))} now" for k in sorted(set(was) | set(now))
            if was.get(k) != now.get(k)]


def pin_block(level: str, png: bytes, record: dict, keys: dict) -> dict:
    """``redesign_levels.<level>``: what the level is, the level it redraws and the rule, its map's pin, the pass's
    record (counts and checks) and its keys."""
    (map_rel,) = files_of(level)
    spec = REDESIGNS[level]
    return {"map": spec["map"], "kind": KIND, "of": spec["of"], "rule": spec["rule"], "valid": True,
            "files": {map_rel: {"sha256": hashlib.sha256(png).hexdigest(), "bytes": len(png),
                                "pixels_sha256": pixels_sha256(png)}},
            "redesign": record, "pin_keys": keys}


def block_problems(level: str, block) -> List[str]:
    """What is wrong with a redesigned level's pin block (empty: nothing)."""
    if not is_redesign(level):
        return [f"{level!r} is not a redesigned level ({sorted(REDESIGNS)})"]
    if not isinstance(block, dict) or block.get("kind") != KIND:
        return [f"redesign_levels.{level} is not a {KIND} block"]
    out = []
    files = block.get("files")
    if not isinstance(files, dict) or sorted(files) != sorted(files_of(level)) or not all(
            isinstance(v, dict) and isinstance(v.get("sha256"), str) and len(v["sha256"]) == 64
            for v in files.values()):
        out.append(f"redesign_levels.{level}.files must pin {list(files_of(level))} by sha256")
    if block.get("of") != of_level(level) or block.get("rule") != REDESIGNS[level]["rule"]:
        out.append(f"redesign_levels.{level} names the level it redraws ({of_level(level)}) and its rule "
                   f"({REDESIGNS[level]['rule']})")
    if block.get("valid") is not True:
        out.append(f"redesign_levels.{level}.valid must be true")
    record = block.get("redesign")
    if not isinstance(record, dict) or not all((record.get("checks") or {}).get(t, {}).get("pass") is True
                                               for t in ("T1", "T2")):
        out.append(f"redesign_levels.{level}.redesign must record its checks T1 and T2, passed")
    if not isinstance(block.get("pin_keys"), dict):
        out.append(f"redesign_levels.{level}.pin_keys must hold the keys its bytes depend on")
    return out


def made_again(area: str, level: str, folder: Path, manifest: dict) -> bytes:
    """The level's picture made again here, refused (naming the keys that moved) unless it is the pinned bytes."""
    block = (manifest.get("redesign_levels") or {}).get(level)
    problems = block_problems(level, block)
    if problems:
        raise RedesignRefused(f"area {area}: " + "; ".join(problems))
    png, _ = make(level, folder, manifest)
    (map_rel,) = files_of(level)
    if hashlib.sha256(png).hexdigest() != block["files"][map_rel]["sha256"]:
        moved = moved_keys(block, pin_keys(level, manifest))
        raise RedesignRefused(f"area {area}: {level} made here is not the pinned picture"
                              + (f" (moved: {'; '.join(moved)})" if moved else ""))
    return png


def level_files(area: str, manifest: dict, folder: Path, level: str, parse: Optional[dict]) -> dict:
    """A redesigned level's files, as ``areas.level_files`` serves a level: its map (a method input, checked against
    its pin), the redrawn level's warp and labels (checked against theirs), no drawn graph, and its parse where the
    manifest names one (``parse``: ``parses.<level>``)."""
    from .areas import AreaRefused, read_checked
    block = (manifest.get("redesign_levels") or {}).get(level)
    problems = block_problems(level, block)
    if problems:
        raise AreaRefused(f"area {area}: " + "; ".join(problems))
    (map_rel,) = files_of(level)
    if manifest["files"]:
        for rel in (map_rel, *base_files(level)):
            read_checked(folder, rel, manifest)
    from mapnav_toolkit.map_parse import CACHE, ENTRY, TOPOLOGY
    entry = None if parse is None else CACHE / parse["key"]
    warp_rel, labels_rel = base_files(level)
    return {"map": folder / map_rel, "parse": None if entry is None else entry / TOPOLOGY,
            "parse_record": None if entry is None else entry / ENTRY,
            "warp": folder / warp_rel, "labels": folder / labels_rel, "drawn_graph": None}


__all__ = ["ATTACH_SHARE", "END_PX", "EXIT_SHARE", "KIND", "REDESIGNS", "ROW_LABELS", "RedesignRefused", "T2_TOL_PX",
           "base_files", "block_problems", "checks", "checks_b", "drawn_scene", "environment_of", "files_of",
           "is_redesign", "level_files", "levels_of", "m_per_px", "made_again", "make", "make_assets", "moved_keys",
           "of_level", "pin_block", "pin_keys", "pixels_sha256", "row_of", "rows", "scene_inputs"]
