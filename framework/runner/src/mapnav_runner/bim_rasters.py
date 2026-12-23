"""A BIM floor's comparison raster (the comparison rasters, D8, for the BIM family): the classes raster the scorer
reads for a comparison (``mapnav_eval.score.compliance.gt_raster``: the band classes files' form and place, beside
G*), made from map2world's own truth of the floor's W0 stage, and pinned in the area manifest's scoring block.

    ./mapnav area rasters <A> --pin     make it into the area's store and pin it in the manifest (``scoring``)
    ./mapnav area rasters <A>           another machine: make it again, each pin as pinned, into its store

THE GRID (``grid_doc``): the reference body's walkable field's grid over the floor's box (``bim_episodes.floor_box``:
the area frame's extent, so the raster covers the frame), north up (the field's rows reversed: rows southwards), in
the band files' frame (x = Isaac x, y = -Isaac y, ``carla_to_isaac`` diag(1, -1, 1)), a pixel the field's cell. No
band: a floor is indoors (O25), as a MapLadder indoor area's raster is its frame alone.

THE CLASSES (``classes_of``): ``FLOOR_CLASS`` (2, open ground: walkable, not a way) on every cell that holds a node of
the floor G* is derived from (``gstar.floor_nodes``, read as the draw reads it: ``bim_episodes.floor_of``), 0 on every
other; no way (1), crossing (3) or carriageway (4): a design plan does not tell ways from rooms, and a floor has no
road. The scorer's legal ground (classes 1 to 3) is then the floor; its carriageway columns are 0.

THE PIN, in the manifest's ``scoring`` block (``mapnav_eval.score.area_scoring``: a BIM area is scored from its
manifest, the block taken whole): ``band_raster_sha256`` (the decoded pixels' sha256, ``compliance.pixels_sha256``),
``band_raster_grid`` (``comparison_raster.pin_of_grid``), ``band_raster_sources`` (``score.episode.RASTER_SOURCES``:
the G* the raster was made with, which the scorer finds beside it; no area spec, which a BIM floor has none of, and
no stage, so a run on a stage rung of the floor is scored on its W0 raster: docs/KNOWN_GAPS.md) and
``area_rule_sha256`` (``provenance.area_rule_identity`` of the area frame). Made again, every pin must be the pinned
one, or nothing is written; a raster of another G* is made again and pinned on purpose (the four pins taken out of the
block, then ``--pin``).
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import List, Optional, Tuple

FLOOR_CLASS = 2
MADE_BY = "mapnav_runner.bim_rasters/1"
RULE = (f"{MADE_BY}: the reference body's walkable field's grid over the floor's box, north up, class 2 (open "
        "ground) on every cell of the floor G* is derived from (gstar.floor_nodes, as the draw reads it), 0 elsewhere; "
        "no band (indoors)")
PIN_KEYS = ("band_raster_sha256", "band_raster_grid", "band_raster_sources", "area_rule_sha256")


def grid_doc(grid) -> dict:
    """The classes file's ``grid`` of a field's grid (``stage_truth.raster.Grid``), north up (``RasterFrame``'s
    form, as ``comparison_raster.Grid.doc``)."""
    top = grid.y0 + grid.ny * grid.cell_m
    return {"x0": grid.x0, "y0": -top, "metres_per_pixel": grid.cell_m, "shape_hw": [grid.ny, grid.nx],
            "pixel_to_carla": f"x = {grid.x0!r} + (u + 0.5) * {grid.cell_m!r}, y = {-top!r} + (v + 0.5) * "
                              f"{grid.cell_m!r} (u = col, v = row); here x is Isaac x and y is -Isaac y",
            "carla_to_isaac": {"M": [[1.0, 0.0, 0.0], [0.0, -1.0, 0.0], [0.0, 0.0, 1.0]], "t": [0.0, 0.0, 0.0],
                               "note": "the grid's frame is Isaac x and -y, as area C's band files (north up)"},
            "frame_offset_px": [0, 0]}


def classes_of(floor):
    """The class raster (uint8, rows north to south) of the floor's nodes (a (K, ny, nx) mask, rows south to north)."""
    import numpy as np
    flat = np.asarray(floor, bool).any(axis=0)[::-1]
    return np.where(flat, FLOOR_CLASS, 0).astype(np.uint8)


def classes_doc(area: str, out, grid: dict, sources: dict, made: dict) -> dict:
    """The classes file (``comparison_raster.SCHEMA``, read by the scorer's readers as area C's band files)."""
    from mapnav_eval.score import CARRIAGEWAY_CLASS, LEGAL_CLASSES, pixels_sha256
    from mapnav_eval.score import comparison_raster as cr
    return {"schema_version": cr.SCHEMA, "area": f"area_{area}", "file": cr.RASTER, "pixels_sha256": pixels_sha256(out),
            "grid": grid, "classes": dict(cr.CLASS_KEY), "legal_classes": list(LEGAL_CLASSES),
            "carriageway_class": CARRIAGEWAY_CLASS, "rule": RULE,
            "frame_area_m2_by_class": cr.area_m2_by_class(out, grid["metres_per_pixel"]),
            "made": {"by": MADE_BY, **made}, "sources": sources}


def store_files() -> dict:
    """The raster's two files in an area's store folder (``compliance.band_raster_path``'s place)."""
    from mapnav_eval.score import comparison_raster as cr
    band = f"truth/gt_graph/{cr.FOLDER}"
    return {"raster": f"{band}/{cr.RASTER}", "classes": f"{band}/{cr.CLASSES_FILE}"}


def make(area: str, machine=None, *, pin: bool = False, log=print) -> dict:
    """``./mapnav area rasters <A> [--pin]`` of a BIM floor (module docstring); returns what the command prints."""
    import hashlib
    from mapnav_eval.provenance import area_rule_identity
    from mapnav_eval.score import comparison_raster as cr
    from mapnav_eval.score import pixels_sha256
    from . import bim_areas, bim_episodes
    from .areas import _write
    machine = machine if machine is not None else bim_areas._machine()
    manifest = bim_areas.read_manifest(area)
    folder = bim_areas.root(area, machine, manifest)
    if not (folder / bim_areas.RECORD).is_file():
        raise bim_areas.AreaRefused(f"area {area} is not prepared on this machine ({folder}): ./mapnav area prepare "
                                    f"{area}")
    block = manifest["scoring"] or {}
    pinned = {k: block.get(k) for k in PIN_KEYS}
    if pin and any(v is not None for v in pinned.values()):
        raise bim_areas.AreaRefused(f"the manifest of {area} pins its comparison raster already: re-pin on purpose by "
                                    f"taking {list(PIN_KEYS)} out of its scoring block and making it with --pin")
    if not pin and any(v is None for v in pinned.values()):
        raise bim_areas.AreaRefused(f"the manifest of {area} pins no comparison raster yet: ./mapnav area rasters "
                                    f"{area} --pin")
    if manifest["gstar"] is None:
        raise bim_areas.AreaRefused(f"area {area} has no G* pinned: ./mapnav area draw {area} --pin first")
    stale = bim_areas.stale_pins(manifest)
    if stale:
        raise bim_areas.AreaRefused(f"area {area}'s pinned G* is stale ({'; '.join(stale)}): draw it again first")
    gpath = folder / bim_areas.GSTAR_FILE
    gsha = hashlib.sha256(gpath.read_bytes()).hexdigest() if gpath.is_file() else None
    if gsha != manifest["gstar"]["sha256"]:
        raise bim_areas.AreaRefused(f"{gpath} is not the G* the manifest pins: ./mapnav area draw {area}")
    plan = json.loads(bim_areas.checked(folder, bim_areas.PLAN, manifest).read_text())
    frame = bim_areas.checked(folder, bim_areas.AREA_FRAME, manifest)
    places, _, _ = bim_episodes.places_of(area, manifest, folder, plan, machine)
    fl = bim_episodes.floor_of(area, manifest, folder, plan, places, machine, log=log)
    out = classes_of(fl["got"]["floor"])
    grid = grid_doc(fl["wf"].grid)
    sources = {"gt_graph_sha256": gsha}
    identity = {"band_raster_sha256": pixels_sha256(out), "band_raster_grid": cr.pin_of_grid(grid),
                "band_raster_sources": sources, "area_rule_sha256": area_rule_identity(frame)["area_rule_sha256"]}
    if not pin:
        moved = [k for k in PIN_KEYS if identity[k] != pinned[k]]
        if moved:
            raise bim_areas.AreaRefused(f"area {area}'s comparison raster is made here with other {moved} than the "
                                        "manifest pins: nothing is written (a changed pin is changed on purpose)")
    made = {"stage_sha256": manifest["stage"]["stage_sha256"], "reference_body": bim_episodes.REFERENCE_BODY,
            "field_grid": fl["wf"].grid.as_dict()}
    doc = classes_doc(area, out, grid, {"gt_graph": {"file": "gt_graph.json", "sha256": gsha}}, made)
    files = store_files()
    _write(folder, files["raster"], cr.png_bytes(out), manifest["split"])
    _write(folder, files["classes"], cr.json_bytes(doc), manifest["split"])
    if pin:
        manifest["scoring"] = {**block, **identity}
        bim_areas.write_manifest(area, manifest)
    log(f"{area}: {files['raster']} pixels sha256 {identity['band_raster_sha256']} ({'pinned' if pin else 'as pinned'})"
        f"; out-of-area rule {identity['area_rule_sha256']}")
    return {"area": area, "outdoor": False, **identity, "shape_hw": grid["shape_hw"],
            "metres_per_pixel": grid["metres_per_pixel"], "frame_area_m2_by_class": doc["frame_area_m2_by_class"],
            "store": str(folder), "written": True, "pinned": pin}


def check_line(area: str, manifest: dict, folder: Optional[Path]) -> Tuple[str, str]:
    """The area check's line of comparison scoring: PENDING while the manifest pins no raster or this store holds
    none; FAIL when the store's raster, its grid, the G* beside it or the area frame's rule is not the pinned one
    (``score.comparison_problems``); PASS otherwise."""
    from mapnav_eval.score import band_raster_path, comparison_problems, comparison_unpinned
    from . import bim_areas
    key = f"area_{area}"
    unpinned = comparison_unpinned(key)
    if unpinned:
        return bim_areas.PENDING, (f"no {' and no '.join(unpinned)} pinned for {key}: a comparison run is refused "
                                   f"until they are (D8: ./mapnav area rasters {area} --pin)")
    if folder is None or band_raster_path(folder / "truth" / "gt_graph") is None:
        return bim_areas.PENDING, (f"the manifest pins {key}'s raster, and this store holds none: a comparison run is "
                                   f"refused until it does (./mapnav area rasters {area})")
    problems: List[str] = comparison_problems(key, folder / "truth" / "gt_graph", folder / bim_areas.AREA_FRAME)
    if problems:
        return bim_areas.FAIL, "; ".join(problems)
    return bim_areas.PASS, "band raster and out-of-area rule pinned in the manifest, and this store holds them as pinned"
