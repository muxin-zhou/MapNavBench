"""A MapLadder area's comparison rasters (``area_rasters``; the comparison rasters, D8): ``./mapnav area rasters <A>
[--pin]`` on the synthetic archive (``mapladder_fixture``, its areas given a frame capture and a class table,
``with_capture``): an indoor area's raster its frame capture alone, an outdoor area's with the band its Isaac stage's
capture gives (a stand-in here, ``band_capture``), each written into the area's store and pinned (its pixels, its
grid, what it was made from) with its out-of-area rule in the scorer config (the test's own copy), the same pins again
writing nothing; a raster that is not the pinned one refused before anything is written, and what can be told before
the capture (the pins there, the libraries, the area spec, the rule, this machine's stage) told before it; an area not
prepared here pinned from its archive and written once it is, a prepare again keeping the pinned raster only, and the
area check's line. A comparison run's refusal: ``test_areas.py``."""
import dataclasses
import hashlib
import io
import json
import shutil

import numpy as np
import pytest
from PIL import Image

import mapladder_fixture as F
from mapnav_runner import area_rasters, areas
from mapnav_runner.__main__ import main
from mapnav_eval.provenance import area_rule_identity
from mapnav_eval.score import comparison_raster as cr
from mapnav_eval.score import pixels_sha256


@pytest.fixture
def ladder(tmp_path, monkeypatch):
    m, archive = F.install(tmp_path, monkeypatch)
    for rid in F.AREAS:
        F.with_capture(archive, rid)
    F.write_hub(tmp_path / "hub", archive)                          # the Hub's truth as the archive's again
    stage = F.isaac_stage(tmp_path, monkeypatch)                     # the outdoor area's Isaac stage (never loaded)
    m = dataclasses.replace(m, area_manifests={"mlT": stage})
    monkeypatch.setattr(areas, "_MACHINE", m)
    F.engine_libraries(monkeypatch)                                  # the engine's libraries (not the reference venv's)
    yield m, archive, F.own_scorer_config(tmp_path, monkeypatch)
    for store in (m.area_store, m.sealed_area_store):      # a sealed folder is left as pytest can remove it
        if store.exists():
            areas.unseal(store)


UNPINNED = ("the scorer config pins no band raster and no band raster grid and no band raster sources and no "
            "out-of-area rule for")                         # comparison_unpinned's words, all four missing


def comparison(area, m):
    return next((s, d) for s, n, d in areas.check(area, m) if n == "comparison scoring")


def quiet(line):
    pass


def never(*args, **kw):
    raise AssertionError("an indoor area's raster takes no band capture")


def band_files(folder):
    return {what: folder / rel for what, rel in area_rasters.store_files(folder.name.removeprefix("area_")).items()}


def stage_of(m, area="mlT"):
    from mapnav_eval.provenance import stage_identity
    return stage_identity(m.area_manifests[area])["stage_sha256"]


def test_an_indoor_areas_raster_is_its_frame_capture_alone_pinned_with_its_out_of_area_rule(ladder):
    """An indoor area (mlU, a test area): its raster the frame capture's classes and no band, no capture taken; refused
    until ``--pin`` pins it, then written into its sealed store (sealed again) and pinned in the scorer config (its
    pixels, its grid, the area spec it was made from) with its out-of-area rule (``area_rule_identity`` of the store's
    frame) and their sources; made again, the same pixels, which the pins accept, and pinned again, nothing written;
    the check passes it."""
    m, archive, config = ladder
    F.drop_in("mlU", m, archive)
    folder = m.sealed_area_store / "area_mlU"
    assert comparison("mlU", m)[0] == areas.PENDING and "./mapnav area rasters mlU --pin" in comparison("mlU", m)[1]
    with pytest.raises(areas.AreaRefused, match=f"{UNPINNED} area_mlU: make and pin it with --pin"):
        area_rasters.make("mlU", m, archive=archive, capture=never, log=quiet)
    assert not (folder / "truth/gt_graph" / cr.FOLDER).exists()
    before = json.loads(config.read_text())
    made = area_rasters.make("mlU", m, archive=archive, pin=True, capture=never, log=quiet)
    files = band_files(folder)
    assert made["outdoor"] is False and made["written"] and made["band_area_m2_by_class"] is None
    assert made["shape_hw"] == [F.CAPTURE_PX, F.CAPTURE_PX] and made["metres_per_pixel"] == 0.5
    assert made["band_m"] is None
    raster = np.array(Image.open(files["raster"]))
    assert raster.shape == (F.CAPTURE_PX, F.CAPTURE_PX) and not files["capture"].exists()
    assert (raster[0] == 0).all() and (raster[1:-1, 1:-1] == 1).all()            # the wall, the floor (a way)
    doc = json.loads(files["classes"].read_text())
    assert doc["area"] == "area_mlU" and "band_m" not in doc and sum(doc["frame_area_m2_by_class"].values()) == 400.0
    assert doc["sources"]["frame_capture"]["sha256"] == hashlib.sha256(F.png_rows(F.frame_capture("mlU"))).hexdigest()
    assert areas.writable(folder) == []                                           # sealed again
    after = json.loads(config.read_text())
    assert after["band_raster_sha256"]["area_mlU"] == pixels_sha256(files["raster"]) == made["band_raster_sha256"]
    assert after["band_raster_grid"]["area_mlU"] == cr.pin_of_grid(doc["grid"]) == made["band_raster_grid"]
    assert after["band_raster_sources"]["area_mlU"] == {
        "area_spec_sha256": areas.read_manifest("mlU")["files"]["truth/area.json"]["sha256"]}
    assert after["area_rule_sha256"]["area_mlU"] == area_rule_identity(folder / areas.AREA_FRAME)["area_rule_sha256"]
    assert "no band" in after["band_raster_source"]["area_mlU"]
    assert "margin_m 20" in after["area_rule_source"]["area_mlU"]
    assert {k: v for k, v in after.items() if not k.startswith(("band_raster", "area_rule"))} == \
        {k: v for k, v in before.items() if not k.startswith(("band_raster", "area_rule"))}
    assert comparison("mlU", m) == (areas.PASS, "the scorer config pins area_mlU's band raster and out-of-area rule, "
                                                "and this machine's store holds them as pinned")
    raw, pinned = files["raster"].read_bytes(), config.read_bytes()
    again = area_rasters.make("mlU", m, archive=archive, capture=never, log=quiet)       # another machine's make
    assert again["band_raster_sha256"] == made["band_raster_sha256"] and again["pinned"] is False
    assert files["raster"].read_bytes() == raw and config.read_bytes() == pinned
    lines = []
    repinned = area_rasters.make("mlU", m, archive=archive, pin=True, capture=never, log=lines.append)
    assert repinned["pinned"] is False and config.read_bytes() == pinned and "pinned already" in lines[-1]


def test_an_outdoor_areas_band_is_captured_from_its_isaac_stage(ladder):
    """An outdoor area (mlT): its band, the out-of-area rule's margin around the frame in whole pixels of the frame
    capture, is captured from the area's Isaac stage under the GPU hold the command gives (a stand-in here); the raster
    holds the frame as alone and the band's classes beside it, and the capture's record is kept beside the raster. An
    area with no Isaac stage on this machine is refused."""
    m, archive, config = ladder
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    calls = []
    hold = object()
    made = area_rasters.make("mlT", m, archive=archive, pin=True, gpu_hold=hold, capture=F.band_capture(calls=calls),
                             log=quiet)
    (area, stage, grid, held), = calls
    assert (area, stage, held) == ("mlT", m.area_manifests["mlT"], hold)
    assert (grid.n, grid.band_px, grid.mpp, grid.side) == (F.CAPTURE_PX, 2, 10.0, F.CAPTURE_PX + 4)
    files = band_files(folder)
    raster = np.array(Image.open(files["raster"]))
    assert raster.shape == (grid.side, grid.side)
    assert (raster[:2] == 1).all() and (raster[:, :2] == 1).all() and (raster[-2:] == 1).all()   # the band: a way
    assert (raster[2 + 18:2 + 22, 2:-2] == 4).all() and (raster[2 + 30:2 + 36, 2 + 5:2 + 11] == 0).all()
    doc = json.loads(files["classes"].read_text())
    assert doc["band_m"] == 20.0 and sum(doc["band_area_m2_by_class"].values()) == (44 ** 2 - 40 ** 2) * 100.0
    assert sum(doc["frame_area_m2_by_class"].values()) == 160000.0
    assert json.loads(files["capture"].read_text())["what"] == "a stand-in of the band capture"
    assert doc["sources"]["band_capture"]["stage_sha256"] == stage_of(m) == made["band_raster_sources"]["stage_sha256"]
    pins = json.loads(config.read_text())
    assert "20 m band captured from its Isaac stage" in pins["band_raster_source"]["area_mlT"]
    assert pins["band_raster_sources"]["area_mlT"] == {
        "area_spec_sha256": areas.read_manifest("mlT")["files"]["truth/area.json"]["sha256"],
        "stage_sha256": stage_of(m)}
    assert comparison("mlT", m)[0] == areas.PASS
    no_stage = dataclasses.replace(m, area_manifests={})
    with pytest.raises(areas.AreaRefused, match="captured from its Isaac stage, which this machine cannot tell: this "
                                                "machine has no Isaac stage of mlT"):
        area_rasters.make("mlT", no_stage, archive=archive, capture=F.band_capture(), log=quiet)


def test_a_raster_that_is_not_the_pinned_one_is_refused_and_nothing_is_written(ladder, tmp_path):
    """Once pinned, a raster made otherwise (another band, a changed rule) is refused and nothing is written: a changed
    pin is changed by hand. The frame capture must be the one the area spec pins, from the archive named (--dataset,
    else the profile's ``mapladder_archives``)."""
    m, archive, config = ladder
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    area_rasters.make("mlT", m, archive=archive, pin=True, capture=F.band_capture(), log=quiet)
    files = band_files(folder)
    kept = {what: p.read_bytes() for what, p in files.items()}
    pinned = config.read_bytes()
    for pin in (False, True):
        with pytest.raises(areas.AreaRefused, match=r"the band raster of area_mlT is [0-9a-f]{64} here, the scorer "
                                                    r"config pins [0-9a-f]{64}: nothing is written"):
            area_rasters.make("mlT", m, archive=archive, pin=pin, capture=F.band_capture(("roads",)), log=quiet)
    assert {what: p.read_bytes() for what, p in files.items()} == kept and config.read_bytes() == pinned
    cfg = json.loads(pinned)
    cfg["area_rule_sha256"]["area_mlT"] = "0" * 64
    config.write_text(json.dumps(cfg, indent=1) + "\n")
    calls = []
    with pytest.raises(areas.AreaRefused, match="the out-of-area rule of area_mlT is"):
        area_rasters.make("mlT", m, archive=archive, capture=F.band_capture(calls=calls), log=quiet)
    assert calls == []                                              # told before the capture
    config.write_bytes(pinned)
    with pytest.raises(areas.AreaRefused, match="none is named"):
        area_rasters.make("mlT", m, capture=F.band_capture(), log=quiet)
    named = dataclasses.replace(m, mapladder_archives={F.VERSION: archive})          # the profile names it
    assert area_rasters.make("mlT", named, capture=F.band_capture(), log=quiet)["band_raster_sha256"] == \
        cfg["band_raster_sha256"]["area_mlT"]
    F.area_path(archive, "mlT", "inputs/topdown_tags.png").write_bytes(F.png_rows([bytes([2]) * 40] * 40))
    with pytest.raises(areas.AreaRefused, match="the area spec of mlT pins"):
        area_rasters.make("mlT", m, archive=archive, capture=F.band_capture(), log=quiet)


def test_a_raster_of_another_stage_or_other_libraries_is_refused_before_its_capture(ladder, monkeypatch):
    """The stage the band was captured from is pinned (``band_raster_sources``): once this machine's stage is another
    (its identity, ``provenance.stage_identity``), the area check fails and the command is refused before it captures
    anything; a capture that loaded another stage than this machine's is refused; and a raster is made only with the
    libraries the MapLadder engine pins (``comparison_raster.library_problems``), told before anything is read."""
    m, archive, config = ladder
    F.drop_in("mlT", m, archive)
    area_rasters.make("mlT", m, archive=archive, pin=True, capture=F.band_capture(), log=quiet)
    assert comparison("mlT", m)[0] == areas.PASS
    pinned = config.read_bytes()
    with pytest.raises(areas.AreaRefused, match="the band capture of mlT loaded the stage 7{64}, this machine's stage "
                                                "of it is [0-9a-f]{64}"):
        area_rasters.make("mlT", m, archive=archive, capture=F.band_capture(loaded="7" * 64), log=quiet)
    before = stage_of(m)
    layer = m.area_manifests["mlT"].parent / "area.usda"
    layer.write_text("#usda 1.0\n# the stage changed\n")
    status, detail = comparison("mlT", m)
    assert status == areas.FAIL and f"made from the Isaac stage of sha256 {before[:12]}..., this machine's is " \
        f"{stage_of(m)[:12]}..." in detail
    calls = []
    for pin in (False, True):
        with pytest.raises(areas.AreaRefused, match=f"the raster's Isaac stage of area_mlT is {stage_of(m)} here, the "
                                                    f"scorer config pins {before}: nothing is written"):
            area_rasters.make("mlT", m, archive=archive, pin=pin, capture=F.band_capture(calls=calls), log=quiet)
    assert calls == [] and config.read_bytes() == pinned
    monkeypatch.setattr(cr, "library_problems", lambda: ["scipy 1.9.0 here, the MapLadder engine pins 1.15.3"])
    with pytest.raises(areas.AreaRefused, match="made with the libraries the MapLadder engine pins .*: scipy 1.9.0 "
                                                "here"):
        area_rasters.make("mlT", m, archive=archive, pin=True, capture=F.band_capture(calls=calls), log=quiet)
    assert calls == []


def test_a_stage_this_machine_cannot_tell_is_no_pass_and_no_capture(ladder, tmp_path, monkeypatch):
    """An outdoor raster names the stage its band was captured from, and a run's score is refused unless the run loaded
    that stage: on a machine that cannot tell its stage of the area (``area_rasters.stage_here``: it has none, the
    stage's file is not on it, or the stage gives no identity) the area check does not pass the area (PENDING while the
    machine has no stage, FAIL otherwise; a full comparison run is refused alike, ``test_areas.py``) and the command is
    refused before it captures. An indoor raster names no stage: it passes on a machine with none."""
    m, archive, config = ladder
    F.drop_in("mlT", m, archive)
    area_rasters.make("mlT", m, archive=archive, pin=True, capture=F.band_capture(), log=quiet)
    assert comparison("mlT", m)[0] == areas.PASS
    named = (f"the band raster of area_mlT was made from the Isaac stage of sha256 {stage_of(m)[:12]}..., which this "
             "machine cannot tell")
    no_stage = dataclasses.replace(m, area_manifests={})
    status, detail = comparison("mlT", no_stage)
    assert status == areas.PENDING and detail.startswith(named + "; this machine has no Isaac stage of mlT (")
    elsewhere = dataclasses.replace(m, area_manifests={"mlT": tmp_path / "on_a_site_only" / "manifest.json"})
    status, detail = comparison("mlT", elsewhere)
    assert status == areas.FAIL and detail.startswith(named) and "is not on this machine" in detail
    calls = []
    for machine in (no_stage, elsewhere):
        with pytest.raises(areas.AreaRefused, match="captured from its Isaac stage, which this machine cannot tell"):
            area_rasters.make("mlT", machine, archive=archive, capture=F.band_capture(calls=calls), log=quiet)

    def no_identity(stage, *args, **kw):
        raise ValueError("a layer it names is missing")
    from mapnav_eval import provenance
    monkeypatch.setattr(provenance, "stage_identity", no_identity)
    status, detail = comparison("mlT", m)
    assert status == areas.FAIL and detail.startswith(named) and "gives no identity here (a layer it names is " \
                                                                 "missing)" in detail
    with pytest.raises(areas.AreaRefused, match=r"which this machine cannot tell: its Isaac stage .* gives no "
                                                r"identity here"):
        area_rasters.make("mlT", m, archive=archive, capture=F.band_capture(calls=calls), log=quiet)
    assert calls == []
    F.drop_in("mlU", m, archive)                                    # indoors: no stage named, none needed
    area_rasters.make("mlU", m, archive=archive, pin=True, capture=never, log=quiet)
    assert comparison("mlU", no_stage)[0] == areas.PASS


def test_an_area_not_prepared_here_is_pinned_from_its_archive_and_written_once_it_is(ladder):
    """An area whose store is not prepared on this machine (a test area before its sealed store is) is made from its
    archive's truth, each file checked against the manifest's pin and its frame derived as a prepare derives it, and
    only pinned; the check passes its pins alone. Once the area is prepared, its store holds no raster (the check
    waits) until the command writes the pinned one."""
    m, archive, config = ladder
    F.drop_in("mlU", m, archive)
    folder = m.sealed_area_store / "area_mlU"
    areas.unseal(folder)
    shutil.rmtree(folder)
    with pytest.raises(areas.AreaRefused, match="pins no band raster .*: make and pin it with --pin"):
        area_rasters.make("mlU", m, archive=archive, capture=never, log=quiet)
    made = area_rasters.make("mlU", m, archive=archive, pin=True, capture=never, log=quiet)
    assert made["written"] is False and made["store"] is None and not folder.exists()
    with pytest.raises(areas.AreaRefused, match="is not prepared on this machine .*: ./mapnav area prepare mlU first"):
        area_rasters.make("mlU", m, archive=archive, capture=never, log=quiet)
    assert comparison("mlU", m) == (areas.PASS, "the scorer config pins area_mlU's band raster and out-of-area rule")
    areas.prepare("mlU", archive, machine=m)
    areas.draw("mlU", machine=m)                                    # its pinned episodes, drawn again
    status, detail = comparison("mlU", m)
    assert status == areas.PENDING and "this machine's store holds none" in detail
    again = area_rasters.make("mlU", m, archive=archive, capture=never, log=quiet)
    assert again["written"] and again["band_raster_sha256"] == made["band_raster_sha256"]
    assert comparison("mlU", m)[0] == areas.PASS and areas.writable(folder) == []
    areas.unseal(folder)
    shutil.rmtree(folder)
    F.edit_json(archive, "mlU", "area.json", lambda doc: doc["params_all"].update(occluder_reach_m=4.0))
    with pytest.raises(areas.AreaRefused, match="is not the file the manifest of mlU pins as truth/area.json"):
        area_rasters.make("mlU", m, archive=archive, pin=True, capture=never, log=quiet)


def test_a_prepare_again_keeps_the_pinned_raster_only(ladder):
    """``prepare --force`` keeps the store's comparison raster, its classes file and its capture's record when the
    raster is the scorer config's pin (an outdoor one took a GPU capture) made from the area spec the manifest pins,
    and drops a raster that is not."""
    m, archive, config = ladder
    F.drop_in("mlT", m, archive)
    folder = m.area_store / "area_mlT"
    area_rasters.make("mlT", m, archive=archive, pin=True, capture=F.band_capture(), log=quiet)
    files = band_files(folder)
    kept = {what: p.read_bytes() for what, p in files.items()}
    areas.prepare("mlT", machine=m, force=True)
    assert {what: p.read_bytes() for what, p in files.items()} == kept
    assert comparison("mlT", m)[0] == areas.PASS
    manifest = areas.read_manifest("mlT")
    kept_now = area_rasters.kept_rasters("mlT", folder, manifest)
    assert sorted(kept_now) == sorted(area_rasters.store_files("mlT").values())
    newer = {**manifest, "files": {**manifest["files"], "truth/area.json": {"sha256": "0" * 64}}}
    assert area_rasters.kept_rasters("mlT", folder, newer) == []    # a manifest pinning another spec: made again
    buf = io.BytesIO()
    Image.fromarray(np.zeros((44, 44), np.uint8)).save(buf, format="PNG")
    files["raster"].write_bytes(buf.getvalue())                     # not the pinned raster
    status, detail = comparison("mlT", m)
    assert status == areas.FAIL and "has pixels sha256" in detail and "the scorer config pins" in detail
    areas.prepare("mlT", machine=m, force=True)
    assert not any(p.exists() for p in files.values())
    assert "this machine's store holds none" in comparison("mlT", m)[1]


def test_the_command_prints_a_test_areas_pins_only(ladder, tmp_path, capsys):
    """``./mapnav area rasters``: a development area's summary (its class areas too), a test area's pins only (owner
    decision O24); a refusal is one line, exit 2: an area with no pins without ``--pin`` before anything is captured."""
    m, archive, config = ladder
    F.drop_in("mlU", m, archive)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"area_store": str(m.area_store), "sealed_area_store": str(m.sealed_area_store)}))
    assert main(["area", "rasters", "mlU", "--dataset", str(archive), "--pin", "--machine", str(profile)]) == 0
    out = capsys.readouterr().out
    shown = json.loads(out[out.index("{"):])
    assert sorted(shown) == ["area", "area_rule_sha256", "band_raster_sha256", "outdoor", "pinned", "written"]
    F.drop_in("mlT", m, archive)
    assert main(["area", "rasters", "mlT", "--dataset", str(archive), "--machine", str(profile)]) == 2
    err = capsys.readouterr().err
    assert err == f"refused: {UNPINNED} area_mlT: make and pin it with --pin\n"
    assert main(["area", "rasters", "mlT", "--dataset", str(archive), "--pin", "--machine", str(profile)]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: the band of mlT is captured from its Isaac stage, which this machine cannot tell: "
                          "this machine has no Isaac stage of mlT") and \
        err.count("\n") == 1
