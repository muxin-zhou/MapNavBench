"""A MapLadder area's comparison rasters (the comparison rasters, D8; docs/DECISIONS.md, "Pending review"):

    ./mapnav area rasters mlA [--dataset ARCHIVE] [--pin] [--wait-gpu [S]]

The raster a comparison is scored with and its classes file (their rule: ``mapnav_eval.score.comparison_raster``),
made into the area's store beside its G* (``truth/gt_graph/band_20m/``), where the scorer reads them
(``score.band_raster_path``): outdoors the frame and the out-of-area rule's band around it (20 m), the band captured on
the GPU from the area's Isaac stage (``mapnav_eval.sim.isaac.band_capture``, under the runner's GPU lock); indoors the
frame alone. The frame comes from the capture the area's truth was derived from, the full MapLadder archive's
``inputs/topdown_tags.png`` (``--dataset``, else the profile's ``mapladder_archives`` of the manifest's version),
checked against the area spec's own pin of it.

``--pin`` writes the scorer config's pins of the area (``score.write_comparison_pins``): the raster's identity (its
pixels' sha256, ``band_raster_sha256``; its grid, ``band_raster_grid``; what it was made from, ``band_raster_sources``:
the area spec the manifest pins and, outdoors, the stage its band was captured from) and the out-of-area rule's
(``area_rule_sha256``: ``provenance.area_rule_identity`` of the store's ``truth/area_frame.json``, which the manifest
pins), each with its source; a pin the config holds already is left as it is. Without ``--pin`` the pins must be there
and the raster made must be the pinned one, so another machine makes the same raster again, with the libraries the
MapLadder engine pins (``comparison_raster.library_problems``: refused under others). What can be told before the
capture is checked before it: the pins there, the libraries, and the area spec, the out-of-area rule and this
machine's stage against the pins (a stage this machine cannot tell is refused, ``stage_here``). A raster that is not
the pinned one is refused, nothing is written before every check has passed, and a changed pin is changed by hand,
with its reason. A test area's sealed store is unsealed for the write and sealed again. An area not prepared on this
machine (a test area before its sealed store is) is made from its archive's truth, each file checked against the
manifest's pin, and only pinned (``truth_inputs``); once prepared, the command without ``--pin`` writes the pinned
raster into its store.
"""
from __future__ import annotations

import dataclasses
import hashlib
import json
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from . import areas
from .paths import REPO

CAPTURE_TIMEOUT_S = 3600.0          # a guard, not a measurement: Isaac's start, the stage, a few million rays
EVAL_SRC = REPO / "framework" / "eval" / "src"
CAPTURE_SCRIPT = EVAL_SRC / "mapnav_eval" / "sim" / "isaac" / "band_capture.py"
FRAME_CAPTURE = "inputs/topdown_tags.png"       # in the archive's area folder (data/<config>/<area>/)


def store_files(area: str) -> dict:
    """The comparison raster's files in an area's store folder: {what: path relative to it}."""
    from mapnav_eval.score import comparison_raster as cr
    band = f"truth/gt_graph/{cr.FOLDER}"
    return {"raster": f"{band}/{cr.RASTER}", "classes": f"{band}/{cr.CLASSES_FILE}", "capture": f"{band}/{cr.CAPTURE}"}


def manifest_sources(manifest: dict) -> dict:
    """What of an area's comparison raster its manifest pins (``score.RASTER_SOURCES``): the area spec's sha256."""
    return {"area_spec_sha256": ((manifest.get("files") or {}).get("truth/area.json") or {}).get("sha256")}


def stage_here(area: str, machine) -> Tuple[Optional[str], Optional[str]]:
    """(the identity of the Isaac stage this machine loads for an outdoor area, ``provenance.stage_identity``, which a
    run records as its ``loaded_identity``; None), or (None, why this machine cannot tell it: it has no stage of the
    area, the stage's file is not on this machine, or the stage gives no identity); (None, None) indoors, where a
    raster is made from no stage."""
    if not outdoors(area):
        return None, None
    stage, why = machine.area_stage(area)
    if stage is None:
        return None, f"this machine has no Isaac stage of {area} ({why})"
    if not Path(stage).is_file():
        return None, f"its Isaac stage {stage} is not on this machine"
    from mapnav_eval.provenance import stage_identity
    try:
        return stage_identity(Path(stage))["stage_sha256"], None
    except (OSError, ValueError, KeyError) as exc:
        return None, f"its Isaac stage {stage} gives no identity here ({exc})"


def stage_sha256(area: str, machine) -> Optional[str]:
    """``stage_here``'s identity alone: None indoors, or when this machine cannot tell it."""
    return stage_here(area, machine)[0]


def current_sources(area: str, manifest: dict, machine=None) -> dict:
    """What the area's comparison raster would be made from on this machine now (``score.RASTER_SOURCES``): the area
    spec its manifest pins and, outdoors, the stage this machine loads for it (``stage_sha256``; None when it cannot
    tell it). Before a comparison run and in the area check, ``score.comparison_problems`` compares them with the pinned
    ones, and a pinned one this machine cannot tell is a problem too (``problems_here``)."""
    machine = machine if machine is not None else areas.current_machine()
    return {**manifest_sources(manifest), "stage_sha256": stage_sha256(area, machine)}


def problems_here(area: str, manifest: dict, machine=None, gt_dir=None, area_frame=None) -> List[str]:
    """What stops a comparison episode of the MapLadder area being scored with a run on this machine
    (``score.comparison_problems`` with ``current_sources``, and ``gt_dir`` and ``area_frame`` as it takes them): an
    outdoor raster's Isaac stage this machine cannot tell is one, followed by why (``stage_here``), so a full comparison
    run is refused before it starts, as its score would be. An indoor raster names no stage."""
    from mapnav_eval.score import comparison_problems, load_scorer_config
    machine = machine if machine is not None else areas.current_machine()
    key = f"area_{area}"
    stage, why = stage_here(area, machine)
    problems = comparison_problems(key, gt_dir, area_frame,
                                   sources={**manifest_sources(manifest), "stage_sha256": stage})
    named = ((load_scorer_config().get("band_raster_sources") or {}).get(key) or {}).get("stage_sha256")
    if stage is None and why is not None and named is not None:
        problems.append(why)
    return problems


def kept_rasters(area: str, folder: Path, manifest: dict) -> list:
    """The comparison raster's files an area prepared again keeps (``areas.prepare``): the store's raster, its classes
    file and its capture's record, when the scorer config pins that raster (its pixels, its grid and the area spec
    beside it: ``score.comparison_problems``) and the area spec it was made from is the one ``manifest`` pins; else
    none, so a raster of other truth never outlives it (its stage is checked before a run and by the area check)."""
    from mapnav_eval.score import comparison_problems
    files = store_files(area)
    if not (Path(folder) / files["raster"]).is_file():
        return []
    if comparison_problems(f"area_{area}", Path(folder) / "truth" / "gt_graph", sources=manifest_sources(manifest)):
        return []
    return [rel for rel in files.values() if (Path(folder) / rel).is_file()]


def outdoors(area: str) -> bool:
    """Whether the area's raster has the band: its setting in the scorer config's success zones (O25) is outdoor."""
    from mapnav_eval.score import success_zones
    return success_zones(f"area_{area}")["scale"] == "outdoor"


def frame_capture(area: str, manifest: dict, spec: dict, machine, archive=None) -> Path:
    """The frame's capture in the area's full MapLadder archive, checked against the area spec's pin of it."""
    found = areas.archive_of(manifest, machine, archive)
    version = manifest["dataset"]["version"]
    if found is None:
        raise areas.AreaRefused(f"the frame of {area}'s comparison raster is its capture in the full MapLadder "
                                f"{version} archive: none is named (give --dataset ARCHIVE, or name it in the machine "
                                f"profile's mapladder_archives, {{\"{version}\": <its folder>}})")
    ds = manifest["dataset"]
    path = Path(found) / "data" / ds["config"] / ds["area"] / FRAME_CAPTURE
    pin = ((spec.get("inputs") or {}).get("topdown_tags.png") or {}).get("sha256")
    if pin is None:
        raise areas.AreaRefused(f"the area spec of {area} pins no capture (inputs.topdown_tags.png)")
    if not path.is_file():
        raise areas.AreaRefused(f"{path} is missing (the MapLadder {version} archive's capture of {ds['area']})")
    digest = areas.file_sha256(path)
    if digest != pin:
        raise areas.AreaRefused(f"{path} has sha256 {digest}, the area spec of {area} pins {pin}")
    return path


def capture_band(area: str, stage: Path, grid, machine, *, gpu_hold, work: Path, log=print):
    """The band's labels, captured on the GPU from the area's Isaac stage (``mapnav_eval.sim.isaac.band_capture``, by
    the profile's Isaac Python under ``gpu_hold``): (the label index raster, the labels, the capture's record)."""
    import numpy as np
    from mapnav_eval.scenes.base import SceneError, child_environment, run_held
    from mapnav_eval.score import comparison_raster as cr
    if machine.isaac_python is None:
        raise areas.AreaRefused(f"the band of {area} is captured in Isaac: the machine profile names no isaac_python")
    (work / "grid.json").write_text(json.dumps(dataclasses.asdict(grid), indent=1) + "\n")
    extra = {"PYTHONPATH": str(EVAL_SRC), "PYTHONDONTWRITEBYTECODE": "1", "MAPNAV_REPO": str(REPO)}
    log(f"{area}: capturing the band ({grid.side ** 2 - grid.n ** 2} rays) on {stage}")
    try:
        code = run_held([str(machine.isaac_python), "-B", str(CAPTURE_SCRIPT), str(stage), str(work / "out"),
                         "--grid", str(work / "grid.json")], gpu_hold=gpu_hold,
                        info={"what": f"the band capture of area {area} (no model)"}, log_path=work / "capture.log",
                        cwd=work, env=child_environment(extra), timeout_s=CAPTURE_TIMEOUT_S)
    except SceneError as exc:
        raise areas.AreaRefused(str(exc).removeprefix("refused: ")) from None
    record_path, index_path = work / "out" / cr.CAPTURE, work / "out" / "band_labels.npy"
    if code != 0 or not record_path.is_file() or not index_path.is_file():
        how = f"stopped after {CAPTURE_TIMEOUT_S:.0f} s" if code is None else f"exit {code}"
        log_file = work / "capture.log"
        tail = log_file.read_text(errors="replace").splitlines()[-5:] if log_file.is_file() else []
        raise areas.AreaRefused(f"the band capture of {area} failed ({how}): " + " | ".join(tail))
    record = json.loads(record_path.read_text())
    index = cr.read_capture_index(index_path)
    if index.shape != (grid.side, grid.side) or record.get("grid") != dataclasses.asdict(grid):
        raise areas.AreaRefused(f"the band capture of {area} is not of the grid it was asked for")
    log(f"{area}: {record['rays']} rays in {record['rays_s']} s (loaded in {record['load_s']} s): "
        f"{len(record['labels'])} labels, {record['counts']['no surface']} with no surface, "
        f"{record['counts']['no label']} with no label")
    return np.asarray(index), [tuple(w) for w in record["labels"]], record


def truth_inputs(area: str, manifest: dict, machine, archive, work: Path):
    """(the store's folder or None, the area spec, the out-of-area frame's file) of an area: from its store when it is
    prepared here, else from the full MapLadder archive of its version (the spec checked against the manifest's pin,
    the frame derived from the spec as a prepare derives it, into ``work``, and checked against the manifest's derived
    pin): an area whose store is not prepared here (a test area before its sealed store is) can be pinned, not
    written."""
    try:
        folder = areas.prepared_root(area, machine)
    except areas.AreaRefused:
        folder = None
    if folder is not None:
        paths = [areas.checked_file(folder, rel, manifest) for rel in ("truth/area.json", areas.AREA_FRAME)]
        return folder, json.loads(paths[0].read_text()), paths[1]
    found = areas.archive_of(manifest, machine, archive)
    if found is None:
        raise areas.AreaRefused(f"area {area} is not prepared on this machine and no MapLadder "
                                f"{manifest['dataset']['version']} archive is named to read its truth from "
                                f"(./mapnav area prepare {area}, or --dataset ARCHIVE)")
    ds, rel = manifest["dataset"], "truth/area.json"
    path = Path(found) / areas.archive_path(ds["config"], ds["area"], rel)
    if not path.is_file() or areas.file_sha256(path) != manifest["files"][rel]["sha256"]:
        raise areas.AreaRefused(f"{path} is not the file the manifest of {area} pins as {rel}")
    spec = json.loads(path.read_bytes())
    frame = work / "area_frame.json"
    frame.write_bytes(areas.json_bytes(areas.area_frame(spec, area)))
    if areas.file_sha256(frame) != manifest["derived"][areas.AREA_FRAME]["sha256"]:
        raise areas.AreaRefused(f"the out-of-area frame of {area} derives to another file than the manifest pins")
    return None, spec, frame


def make(area: str, machine=None, *, archive=None, pin: bool = False, gpu_hold=None,
         capture: Optional[Callable] = None, log=print) -> dict:
    """Make the area's comparison raster into its store (and with ``pin`` its pins into the scorer config); returns
    what was made. An area not prepared here is made from its archive's truth (``truth_inputs``) and only pinned.
    ``capture`` stands in for ``capture_band`` (tests); ``gpu_hold``: the runner's GPU lock, which an outdoor area's
    capture needs."""
    with tempfile.TemporaryDirectory(prefix=f"area_rasters_{area}_") as tmp:
        return _make(area, machine, archive=archive, pin=pin, gpu_hold=gpu_hold, capture=capture, log=log,
                     work=Path(tmp))


def _refuse_changed(key: str, pairs: dict) -> None:
    """Refuse when a pin of ``key`` the scorer config holds (``pairs``: {what: (pinned, made here)}) is not the one
    made here: nothing is written, and a changed pin is changed by hand."""
    for what, (pinned, here) in pairs.items():
        if pinned is not None and pinned != here:
            shown = (f"{here} here, the scorer config pins {pinned}" if isinstance(here, str) else
                     f"{json.dumps(here, sort_keys=True)} here, the scorer config pins "
                     f"{json.dumps(pinned, sort_keys=True)}")
            raise areas.AreaRefused(f"the {what} of {key} is {shown}: nothing is written (a changed pin is changed by "
                                    "hand, with its reason)")


def _make(area: str, machine, *, archive, pin: bool, gpu_hold, capture, log, work: Path) -> dict:
    import numpy as np
    from PIL import Image
    from mapnav_eval.provenance import DEFAULT_AREA_MARGIN_M, area_rule_identity, parse_area_frame
    from mapnav_eval.score import comparison_raster as cr
    from mapnav_eval.score import comparison_unpinned, load_scorer_config, write_comparison_pins
    machine = machine if machine is not None else areas.current_machine()
    manifest = areas.read_manifest(area)
    key = f"area_{area}"
    cfg = load_scorer_config()
    unpinned = comparison_unpinned(key, cfg)
    if unpinned and not pin:                       # before anything is read, made or captured
        raise areas.AreaRefused(f"the scorer config pins no {' and no '.join(unpinned)} for {key}: make and pin it "
                                "with --pin")
    other = cr.library_problems()
    if other:                                      # the same pixels on every machine: the engine's libraries only
        raise areas.AreaRefused(f"the comparison raster of {area} is made with the libraries the MapLadder engine pins "
                                f"(mapnav_eval.score.comparison_raster.ENGINE_LIBRARIES): {'; '.join(other)}")
    folder, spec, frame_path = truth_inputs(area, manifest, machine, archive, work)
    if folder is None and not pin:
        raise areas.AreaRefused(f"area {area} is not prepared on this machine ({areas.root(area, machine, manifest)}): "
                                f"./mapnav area prepare {area} first (its pins alone are made with --pin)")
    outdoor = outdoors(area)
    pinned_sources = (cfg.get("band_raster_sources") or {}).get(key) or {}
    rule = area_rule_identity(frame_path)
    sources = manifest_sources(manifest)
    stage = None
    if outdoor:                                    # the stage the band is captured from, told before the capture
        sources["stage_sha256"], why = stage_here(area, machine)
        if why is not None:
            raise areas.AreaRefused(f"the band of {area} is captured from its Isaac stage, which this machine cannot "
                                    f"tell: {why}")
        stage = machine.area_stage(area)[0]
    _refuse_changed(key, {"out-of-area rule": ((cfg.get("area_rule_sha256") or {}).get(key), rule["area_rule_sha256"]),
                          **{f"raster's {what}": (pinned_sources.get(k), sources.get(k))
                             for what, k in (("area spec", "area_spec_sha256"), ("Isaac stage", "stage_sha256"))}})
    tags_path = frame_capture(area, manifest, spec, machine, archive)
    tags = np.array(Image.open(tags_path))
    margin = parse_area_frame(frame_path)["margin_m"]
    band_m = float(DEFAULT_AREA_MARGIN_M if margin is None else margin) if outdoor else 0.0
    try:
        grid = cr.grid_of(spec, tags.shape[0], band_m)
    except cr.ComparisonRasterError as exc:
        raise areas.AreaRefused(f"the comparison raster of {area}: {exc}") from None
    band, record = None, None
    if outdoor:
        (work / "capture").mkdir()
        index, labels, record = (capture or capture_band)(area, Path(stage), grid, machine, gpu_hold=gpu_hold,
                                                          work=work / "capture", log=log)
        loaded = (record.get("loaded_identity") or {}).get("stage_sha256")
        if loaded != sources["stage_sha256"]:
            raise areas.AreaRefused(f"the band capture of {area} loaded the stage {loaded}, this machine's stage of it "
                                    f"is {sources['stage_sha256']}")
        band = (index, labels)
    try:
        out, grid, made = cr.classes(spec, tags, band_m=band_m, band=band)
    except cr.ComparisonRasterError as exc:
        raise areas.AreaRefused(f"the comparison raster of {area}: {exc}") from None
    version = manifest["dataset"]["version"]
    inputs = {"area_spec": {"file": "truth/area.json", "sha256": sources["area_spec_sha256"]},
              "frame_capture": {"file": f"{FRAME_CAPTURE} of the MapLadder {version} archive's "
                                        f"{manifest['dataset']['area']} (the area spec pins it)",
                                "sha256": areas.file_sha256(tags_path)},
              "band_capture": None if record is None else {
                  "by": "mapnav_eval.sim.isaac.band_capture", "stage_sha256": sources["stage_sha256"],
                  "rays": record["rays"], "ray": record["ray"],
                  "paint_taken_out": (record.get("paint") or {}).get("taken_out")}}
    png = cr.png_bytes(out)
    doc = cr.classes_doc(key, out, grid, made, inputs)
    classes_raw = cr.json_bytes(doc)
    identity = {"band_raster_sha256": doc["pixels_sha256"], "band_raster_grid": cr.pin_of_grid(doc["grid"]),
                "band_raster_sources": sources}
    _refuse_changed(key, {"band raster": ((cfg.get("band_raster_sha256") or {}).get(key),
                                          identity["band_raster_sha256"]),
                          "band raster's grid": ((cfg.get("band_raster_grid") or {}).get(key),
                                                 identity["band_raster_grid"]),
                          "band raster's sources": ((cfg.get("band_raster_sources") or {}).get(key), sources)})
    files = store_files(area)
    for what, raw in (("raster", png), ("classes", classes_raw),
                      *([("capture", (json.dumps(record, indent=1, sort_keys=True, default=str) + "\n").encode())]
                        if record is not None else [])):
        if folder is not None:
            areas._write(folder, files[what], raw, manifest["split"])
    written = False
    if pin:
        written = write_comparison_pins(
            key, **identity, area_rule_sha256=rule["area_rule_sha256"],
            band_raster_source=(f"{files['raster']} of the area's store, made by ./mapnav area rasters {area} "
                                f"(mapnav_eval.score.comparison_raster, D8): "
                                + (f"the frame (the MapLadder {version} capture) and a {grid.band_px * grid.mpp:g} m "
                                   "band captured from its Isaac stage (mapnav_eval.sim.isaac.band_capture)"
                                   if outdoor else f"the frame (the MapLadder {version} capture), no band")),
            area_rule_source=(f"provenance.area_rule_identity of {areas.AREA_FRAME} of the area's store (sha256 "
                              f"{rule['frame_sha256']}, the manifest's derived pin), margin_m {rule['margin_m']:g}"))
    log(f"{area}: {files['raster']} pixels sha256 {identity['band_raster_sha256']} "
        f"({('pinned' if written else 'pinned already') if pin else 'as pinned'}"
        f"{'' if folder is not None else '; not written: the area is not prepared here'}); out-of-area rule "
        f"{rule['area_rule_sha256']}")
    return {"area": area, "outdoor": outdoor, "band_raster_sha256": identity["band_raster_sha256"],
            "band_raster_grid": identity["band_raster_grid"], "band_raster_sources": sources,
            "area_rule_sha256": rule["area_rule_sha256"], "png_sha256": hashlib.sha256(png).hexdigest(),
            "classes_sha256": hashlib.sha256(classes_raw).hexdigest(), "shape_hw": doc["grid"]["shape_hw"],
            "metres_per_pixel": doc["grid"]["metres_per_pixel"], "band_m": doc.get("band_m"),
            "frame_area_m2_by_class": doc["frame_area_m2_by_class"],
            "band_area_m2_by_class": doc.get("band_area_m2_by_class"), "zebras": made["zebras"],
            "store": None if folder is None else str(folder), "written": folder is not None, "pinned": written}


def comparison_status(area: str, manifest: dict, folder: Optional[Path], machine=None):
    """The area check's line of the comparison pins (PASS, FAIL or PENDING, its detail): PENDING while the scorer
    config lacks them, this machine's store holds no comparison raster, or this machine has no Isaac stage of an outdoor
    area whose raster names one (nothing else wrong); FAIL when the store's raster, its grid, the area spec beside it or
    its out-of-area rule is not the pinned one, or the area spec or this machine's Isaac stage is not the one the
    raster was made from or cannot be told (``problems_here``); PASS otherwise (``folder`` None: the area not prepared
    here, the pins and this machine's sources alone)."""
    from mapnav_eval.score import band_raster_path, comparison_problems, comparison_unpinned
    key = f"area_{area}"
    machine = machine if machine is not None else areas.current_machine()
    unpinned = comparison_unpinned(key)
    if unpinned:
        return (areas.PENDING, f"the scorer config pins no {' and no '.join(unpinned)} for {key}: a comparison run of "
                               "its episodes is refused until it does (the comparison rasters, D8: ./mapnav area "
                               f"rasters {area} --pin)")
    gt_dir = frame = None
    if folder is not None:
        gt_dir, frame = folder / "truth" / "gt_graph", folder / areas.AREA_FRAME
        if band_raster_path(gt_dir) is None:
            return (areas.PENDING, f"the scorer config pins {key}'s band raster, and this machine's store holds none: "
                                   "a comparison run of its episodes is refused until it does (./mapnav area rasters "
                                   f"{area})")
    problems = problems_here(area, manifest, machine, gt_dir, frame)
    if not problems:
        return areas.PASS, (f"the scorer config pins {key}'s band raster and out-of-area rule" if folder is None else
                            f"the scorer config pins {key}'s band raster and out-of-area rule, and this machine's "
                            "store holds them as pinned")
    if machine.area_stage(area)[0] is None and not comparison_problems(key, gt_dir, frame,
                                                                       sources=manifest_sources(manifest)):
        return (areas.PENDING, "; ".join(problems) + ": a comparison run of its episodes is refused until this machine "
                                                     "has the stage")
    return areas.FAIL, "; ".join(problems)
