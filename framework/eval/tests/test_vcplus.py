"""The VC+ source (``mapnav_eval.scenes.vcplus``): the pinned scene of area BUDAPEST_1 and the form of its pins (its
label layer and the class labels the layer of ours carries among them), its stage identity from the pins alone, the
catalog without its inputs, every input checked against its pin before anything is made, the layer made once with one
identity from any store, the two links, a remote site's copy, the refusals of fetch and starts (all with a stand-in
maker: no pxr), and the real maker on a small stage of the publisher's layout under a drape of MapLadder's, with a label
layer of MapLadder's (only where a Python with pxr is at hand: this one, or the one ``MAPNAV_USD_PYTHON`` names for the
tests). CPU."""
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from mapnav_eval import paths, scenes as sc
from mapnav_eval.provenance import file_sha256, stage_identity
from mapnav_eval.scenes import SceneEnv, vcplus, vcplus_stage

ROOT = paths.require_repo()
BUDAPEST = "BUDAPEST_1"
CITY_SHA256 = "2adccf4b30b57472b389a9f8e223cba13b477bedb46a3467f5ebcd4727432650"     # NavVerse's city stage
DRAPE_SHA256 = "21f02ba4fa704fab370e78edb8ba82b811fe558bfca630f33b37d23ad592992d"    # MapLadder's drape of the area
CAPTURE_SHA256 = "bdc058aec3eae4cdbf54575135724f9083f710fb9d3ebb803d6b5de24e545948"  # its capture stage (capture.json)
LABELS_SHA256 = "87ea3d7d16c30ad6b4de90d91d646e813e3ee30cf52272fe4aff710d1dc41c4b"   # MapLadder's label layer of it
# BUDAPEST_1's stage identity on every machine (rule /2, made 4 Nov 2026): the layer alone in its folder
BUDAPEST_IDENTITY = "353ac33d902e1e6e5ba4c6dbeba923f8d0bfd8c1364868cdcf1cb66d329a65ba"
TEST = "TESTCITY_1"
CITY_REL = "_data/vc_plus/TESTCITY/TESTCITY_outdoor.usd"
DRAPE_REL = "_overlays/area_TESTCITY_1/drape.usdc"
LABELS_REL = "_overlays/area_TESTCITY_1/labels.usda"
QUIET = dict(log=lambda *_: None)


def test_the_pinned_budapest_scene_names_every_input_by_sha256():
    doc = vcplus.pins(BUDAPEST)
    assert vcplus.pinned_ids() == [BUDAPEST] and doc["scene"] == BUDAPEST and doc["area"] == "area_BUDAPEST_1"
    assert doc["city"] == "_data/vc_plus/BUDAPEST/BUDAPEST_outdoor.usd" and doc["files"][doc["city"]]["sha256"] == \
        CITY_SHA256
    assert doc["drape"] == "_overlays/area_BUDAPEST_1/BUDAPEST_outdoor_osm_labels_osm_ground.usdc"
    assert doc["files"][doc["drape"]]["sha256"] == DRAPE_SHA256
    assert len(doc["files"]) == 853 and sum(rel.startswith("_overlays/") for rel in doc["files"]) == 1
    assert sum(rel.endswith(vcplus_stage.LAYER_EXTS) for rel in doc["files"]) == 221     # the city's 220 and the drape
    for rel, pin in doc["files"].items():
        assert rel.split("/", 1)[0] in vcplus.LINKS and ".." not in rel.split("/"), rel
        assert len(pin["sha256"]) == 64 and int(pin["sha256"], 16) >= 0 and isinstance(pin["bytes"], int), rel
    assert doc["known_missing"] == ["_data/vc_plus/objaverse/usd/textures/Avengers.jpg",
                                    "_data/vc_plus/objaverse/usd/textures/GoT.jpg"]
    capture = doc["capture"]
    assert capture["stage_sha256"] == CAPTURE_SHA256 and capture["exporter"] == "export_isaac.py 1.3.3"
    assert {k: capture["frame"][k] for k in ("x0", "y0", "x1", "y1", "world_frame")} == {
        "x0": -170.0, "y0": -230.0, "x1": 80.0, "y1": 20.0, "world_frame": "isaac"}
    assert capture["drape_bounds_m"] == [-200, -260, 110, 50]
    assert capture["camera_check"]["same"] is True
    assert capture["camera_check"]["ours"] == capture["camera_check"]["capture"]
    assert capture["class_check"]["same"] is True and capture["class_check"]["differing"] == 0
    assert doc["labels"] == {"file": "_overlays/area_BUDAPEST_1/BUDAPEST_outdoor_osm_labels_labels.usda",
                             "sha256": LABELS_SHA256, "bytes": 271819} and doc["labels"]["file"] not in doc["files"]
    words = {}
    for path, label in doc["targets"]["labels"].items():
        assert path.startswith(vcplus_stage.PHYSICAL + ("/World/TerrainRegions/",)), path
        words[",".join(label)] = words.get(",".join(label), 0) + 1
    assert words == {"building": 428, "static": 929, "trafficlight": 64, "trafficsign": 24, "water": 1}
    tg = doc["targets"]
    assert tg["ground"] == [f"{vcplus_stage.GROUND}/{c}" for c in ("grass", "road", "roadline", "sidewalk", "terrain")]
    assert all(p.startswith(vcplus_stage.PHYSICAL) for p in tg["colliders"]) and tg["colliders"] == sorted(
        tg["colliders"])
    assert vcplus.rule() == vcplus_stage.RULE
    for bad in ("budapest_1", "BUDAPEST", "area_BUDAPEST_1", "BUDAPEST_x", ""):
        with pytest.raises(sc.SceneError, match="<CITY>_<n>"):
            vcplus.split_id(bad)
    with pytest.raises(sc.SceneError, match="has no pins in this checkout"):
        vcplus.pins("PARIS_9")


def test_budapest_1s_stage_identity_is_its_layer_alone(tmp_path):
    """BUDAPEST_1's stage identity is its layer's folder: the layer the rule writes for its inputs and pinned targets as
    this checkout pins them, from the pins alone. A change here is another stage for every run."""
    doc, exp = vcplus.pins(BUDAPEST), vcplus.expected_inputs(BUDAPEST)
    stage = tmp_path / "stage" / "stage.usd"
    stage.parent.mkdir()
    stage.write_text(vcplus_stage.layer_text(f"../../{doc['city']}", f"../../{doc['drape']}", exp,
                                             doc["targets"]["colliders"], doc["targets"]["ground"],
                                             doc["targets"]["labels"]))
    assert stage_identity(stage)["stage_sha256"] == BUDAPEST_IDENTITY


def test_without_its_inputs_the_scene_is_listed_missing_and_every_request_says_what_to_set(tmp_path):
    env = SceneEnv(store=tmp_path / "store", repo=ROOT)
    [row] = vcplus.scenes(env)
    assert (row.name, row.state, row.manifest) == (f"vcplus:{BUDAPEST}", "missing", None)
    assert "navverse_data is not set" in row.problems[0] and "navverse.data" in row.problems[0]
    assert "vcplus_overlays is not set" in row.problems[1] and "vcplus.overlays" in row.problems[1]
    assert vcplus.catalog_problems(env) == row.problems
    assert sc.get(f"vcplus:{BUDAPEST}", env).state == "missing"
    with pytest.raises(sc.SceneError, match="navverse.data"):
        sc.prepare(f"vcplus:{BUDAPEST}", env, **QUIET)
    with pytest.raises(sc.SceneError, match="a fetch of the VC\\+ areas is not built"):
        sc.fetch("vcplus", env)
    with pytest.raises(sc.SceneError, match="episodes are the runner's"):
        sc.starts(f"vcplus:{BUDAPEST}", env)
    (tmp_path / "not_navverse").mkdir()
    elsewhere = dataclasses.replace(env, navverse_data=tmp_path / "not_navverse", vcplus_overlays=tmp_path / "none")
    problems = vcplus.scenes(elsewhere)[0].problems
    assert "is not NavVerse's release july23" in problems[0] and "is not a folder" in problems[1]
    assert not (tmp_path / "store").exists()


FAKE_MAKER = r'''
"""A stand-in for vcplus_stage.py without pxr: the real layer text from the pinned targets, fixed check facts."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, {stage_dir!r})
import vcplus_stage as real
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
for name, keys in (("make", ("city", "drape", "labels", "out", "record", "inputs", "release", "pins")),
                   ("verify", ("stage", "record", "release", "pins"))):
    q = sub.add_parser(name)
    for k in keys:
        q.add_argument("--" + k)
a = ap.parse_args()
with open({calls!r}, "a") as f:
    f.write(a.cmd + "\n")
pins = json.loads(Path(a.pins).read_text())
if a.cmd == "make":
    inputs = json.loads(Path(a.inputs).read_text())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(real.layer_text(a.city, a.drape, inputs, pins["targets"]["colliders"], pins["targets"]["ground"],
                                   pins["targets"]["labels"]))
    check = {{"problems": [], "composition": {{"digest": "d" * 64, "prims": 9}}, "physics_scenes": [real.PHYSICS_SCENE],
             "colliders": {{"prims": 2, "approximations": {{"none": 2}}}}, "lights": {{"DomeLight": 1}}}}
    rec = {{"schema": real.SCHEMA, "rule": real.RULE, "inputs": inputs, "source": {{"city": a.city, "drape": a.drape}},
           "stage": {{"file": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}}, "check": check}}
    Path(a.record).write_text(json.dumps(rec))
    print(json.dumps({{"stage_sha256": rec["stage"]["sha256"]}}))
else:
    rec = json.loads(Path(a.record).read_text())
    text = Path(a.stage).read_text()
    ok = text == real.layer_text(rec["source"]["city"], rec["source"]["drape"], rec["inputs"],
                                 pins["targets"]["colliders"], pins["targets"]["ground"], pins["targets"]["labels"])
    print(json.dumps({{"ok": ok, "problems": [] if ok else ["the layer is not the rule's"], "digest": "d" * 64,
                      "prims": 9, "layers": 3, "usd": "stand-in"}}))
    sys.exit(0 if ok else 1)
'''


def _pin(path: Path) -> dict:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}


def _inputs(root: Path):
    """A stand-in NavVerse release with one city and MapLadder's overlays with one area of it."""
    data, overlays = root / "navverse", root / "overlays"
    (data / "vc_plus" / "TESTCITY").mkdir(parents=True)
    (data / vcplus.RELEASE["marker"]).write_text(json.dumps({"archive": vcplus.RELEASE["archive"],
                                                             "release": vcplus.RELEASE["release"]}))
    (data / "vc_plus" / "TESTCITY" / "TESTCITY_outdoor.usd").write_bytes(b"#usda 1.0\n(the publisher's city)\n")
    (overlays / "area_TESTCITY_1").mkdir(parents=True)
    (overlays / "area_TESTCITY_1" / "drape.usdc").write_bytes(b"MapLadder's drape")
    (overlays / "area_TESTCITY_1" / "labels.usda").write_bytes(b"#usda 1.0\n(MapLadder's label layer)\n")
    return data, overlays


def _write_pins(pins_dir: Path, data: Path, overlays: Path, colliders=("/World/city/buildings_a",)) -> Path:
    roots = {"_data": data, "_overlays": overlays}
    doc = {"schema": vcplus.PINS_SCHEMA, "scene": TEST, "area": "area_TESTCITY_1",
           "release": {"id": vcplus.RELEASE["id"]}, "city": CITY_REL, "drape": DRAPE_REL,
           "capture": {"frame": {"x0": 0.0, "y0": 0.0, "x1": 10.0, "y1": 10.0, "world_frame": "isaac"}},
           "targets": {"colliders": list(colliders), "ground": ["/World/osm_ground/road"],
                       "labels": {"/World/city/buildings_a": ["building"]}}, "known_missing": [],
           "labels": {"file": LABELS_REL, **_pin(overlays / LABELS_REL.split("/", 1)[1])},
           "files": {rel: _pin(roots[rel.split("/", 1)[0]] / rel.split("/", 1)[1]) for rel in (CITY_REL, DRAPE_REL)}}
    pins_dir.mkdir(exist_ok=True)
    path = pins_dir / f"{TEST}.json"
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return path


@pytest.fixture
def vc(tmp_path, monkeypatch):
    """The stand-in inputs, their pins in place of the checkout's, the stand-in maker, and an env per store."""
    data, overlays = _inputs(tmp_path)
    _write_pins(tmp_path / "pins", data, overlays)
    calls = tmp_path / "maker_calls.txt"
    maker = tmp_path / "maker" / "vcplus_stage.py"
    maker.parent.mkdir()
    maker.write_text(FAKE_MAKER.format(stage_dir=str(vcplus.MAKER.parent), calls=str(calls)))
    monkeypatch.setattr(vcplus, "PINS", tmp_path / "pins")
    monkeypatch.setattr(vcplus, "MAKER", maker)

    def env(store):
        return SceneEnv(store=store, repo=ROOT, navverse_data=data, vcplus_overlays=overlays,
                        vcplus_usd_python=sys.executable)
    return dataclasses.make_dataclass("VC", ["data", "overlays", "env", "calls"])(data, overlays, env, calls)


def _made(calls: Path) -> int:
    return calls.read_text().split().count("make") if calls.exists() else 0


def test_the_stage_is_made_once_names_no_machine_path_and_has_one_identity_from_any_store(vc, tmp_path):
    env_a, env_b = vc.env(tmp_path / "store_a"), vc.env(tmp_path / "deeper" / "store_b")
    assert vcplus.scenes(env_a)[0].state == "needs prepare"
    man_a = Path(sc.prepare(f"vcplus:{TEST}", env_a, **QUIET))
    man_b = Path(sc.prepare(f"vcplus:{TEST}", env_b, **QUIET))
    a, b = json.loads(man_a.read_text()), json.loads(man_b.read_text())
    stage = vcplus.stage_path(env_a, TEST)
    assert a["isaac_stage"] == str(stage) and sorted(p.name for p in stage.parent.iterdir()) == ["stage.usd"]
    text = stage.read_text()
    assert str(tmp_path) not in text and f"@../../{CITY_REL}@" in text and f"@../../{DRAPE_REL}@" in text
    assert text.index(DRAPE_REL) < text.index(CITY_REL)                       # the drape over the city
    assert text == vcplus.stage_path(env_b, TEST).read_text()                    # the same bytes in both stores
    ident = a["mapnav_scene"]["stage_identity"]
    assert ident == b["mapnav_scene"]["stage_identity"] == stage_identity(stage)["stage_sha256"]
    assert a["mapnav_scene"]["relocated_to"] == f"{vcplus.release_dir(env_a)}/"
    scene = a["mapnav_scene"]
    assert scene["scene"] == f"vcplus:{TEST}" and scene["area"] == "area_TESTCITY_1"
    assert scene["publisher_colliders"]["commit"] == sc.navverse.COMMIT
    assert scene["publisher_colliders"]["function"] == "VLNEnvWrapper._configure_terrain_collision"
    assert scene["overlay"]["hidden"] == list(vcplus_stage.HIDDEN) and scene["frame"]["world_frame"] == "isaac"
    assert scene["rule"] == vcplus_stage.RULE
    assert scene["inputs"]["pins_sha256"] == file_sha256(vcplus.PINS / f"{TEST}.json")
    assert "start_allowance" not in a or a["start_allowance"] == vcplus.START_ALLOWANCE
    for name, target in (("_data", vc.data), ("_overlays", vc.overlays)):
        assert os.path.realpath(vcplus.release_dir(env_a) / name) == os.path.realpath(target)
    prepared = json.loads((vcplus.scene_dir(env_a, TEST) / "prepared.json").read_text())
    assert prepared["inputs_checked"]["files"] == 3 and prepared["inputs_checked"]["by"] == "sha256"
    assert scene["inputs"]["labels_sha256"] == vcplus.pins(TEST)["labels"]["sha256"]
    assert f'string labels_sha256 = "{scene["inputs"]["labels_sha256"]}"' in text
    assert _made(vc.calls) == 2
    sc.prepare(f"vcplus:{TEST}", env_a, **QUIET)                                     # inputs unchanged: checked only
    assert _made(vc.calls) == 2 and vc.calls.read_text().split().count("verify") == 3
    [row] = vcplus.scenes(env_a)
    assert row.state == "ready" and row.manifest == str(man_a) and row.info["stage_identity"] == ident
    _write_pins(vcplus.PINS, vc.data, vc.overlays, colliders=("/World/city/buildings_a", "/World/city/buildings_b"))
    assert "changed since its check" in vcplus.scenes(env_a)[0].problems[0]
    sc.prepare(f"vcplus:{TEST}", env_a, **QUIET)
    assert _made(vc.calls) == 3
    assert json.loads(man_a.read_text())["mapnav_scene"]["stage_identity"] != ident     # the layer names the pins


def test_every_input_is_checked_against_its_pin_before_anything_is_made(vc, tmp_path):
    env = vc.env(tmp_path / "store")
    drape = vc.overlays / "area_TESTCITY_1" / "drape.usdc"
    drape.write_bytes(b"MapLadder's Drape")                                         # the same size, other bytes
    with pytest.raises(sc.SceneError, match=f"not as pinned: \\['sha256 differs {DRAPE_REL}'\\]"):
        sc.prepare(f"vcplus:{TEST}", env, **QUIET)
    drape.write_bytes(b"a longer drape of MapLadder's")
    assert vcplus.scenes(env)[0].problems == [f"not as pinned: size differs {DRAPE_REL}"]
    drape.unlink()
    with pytest.raises(sc.SceneError, match=f"missing {DRAPE_REL}"):
        sc.prepare(f"vcplus:{TEST}", env, **QUIET)
    drape.write_bytes(b"MapLadder's drape")
    (vc.overlays / LABELS_REL.split("/", 1)[1]).write_bytes(b"#usda 1.0\n(MapLadder's label Layer)\n")
    with pytest.raises(sc.SceneError, match=f"sha256 differs {LABELS_REL}"):       # the label layer, like any input
        sc.prepare(f"vcplus:{TEST}", env, **QUIET)
    assert _made(vc.calls) == 0 and not vcplus.scene_dir(env, TEST).exists()


def test_the_links_are_never_silently_repointed(vc, tmp_path):
    """The layer reaches the inputs through the store's two links: a scene whose link leads elsewhere than this
    machine's input is not ready, and a prepare never re-points a link."""
    env = vc.env(tmp_path / "store")
    sc.prepare(f"vcplus:{TEST}", env, **QUIET)
    other, _ = _inputs(tmp_path / "other")
    moved = dataclasses.replace(env, navverse_data=other)
    [row] = vcplus.scenes(moved)
    assert row.state == "needs prepare" and row.manifest is None and "leads to" in row.problems[0]
    with pytest.raises(sc.SceneError, match="remove it to re-point"):
        sc.prepare(f"vcplus:{TEST}", moved, **QUIET)
    (vcplus.release_dir(env) / "_overlays").unlink()
    assert vcplus.scenes(env)[0].state == "needs prepare"               # no link: the layer reaches nothing


def test_a_remote_sites_copy_is_checked_against_the_pins_its_stage_was_made_with(vc, tmp_path):
    """A site never prepares: its copy of ``vcplus/<release id>/`` (the layer, two links to its copies of the inputs)
    is checked file by file (``site_problems``, which ``scripts/remote/make_site_manifest.py`` asks; no pxr)."""
    import shutil
    env = vc.env(tmp_path / "store")
    manifest = json.loads(Path(sc.prepare(f"vcplus:{TEST}", env, **QUIET)).read_text())
    site = tmp_path / "site" / "vcplus" / vcplus.RELEASE["id"]
    shutil.copytree(vcplus.scene_dir(env, TEST), site / TEST)
    shutil.copytree(vc.data, tmp_path / "site_navverse")
    shutil.copytree(vc.overlays, tmp_path / "site_overlays")
    os.symlink(tmp_path / "site_navverse", site / "_data")
    os.symlink(tmp_path / "site_overlays", site / "_overlays")
    assert vcplus.site_problems(manifest, site) == []
    (tmp_path / "site_overlays" / "area_TESTCITY_1" / "drape.usdc").write_bytes(b"MapLadder's Drape")
    assert vcplus.site_problems(manifest, site) == [f"not as pinned under {site}: sha256 differs {DRAPE_REL}"]
    stale = {**manifest, "mapnav_scene": {**manifest["mapnav_scene"], "inputs": {"pins_sha256": "0" * 64}}}
    assert "are not the ones its stage was made with" in vcplus.site_problems(stale, site)[0]
    other = {**manifest, "mapnav_scene": {"scene": "carla:area_C"}}
    assert vcplus.site_problems(other, site) == ["carla:area_C is not a vcplus scene"]


def test_a_layer_edited_in_the_store_is_refused(vc, tmp_path):
    env = vc.env(tmp_path / "store")
    sc.prepare(f"vcplus:{TEST}", env, **QUIET)
    stage = vcplus.stage_path(env, TEST)
    stage.write_text(stage.read_text().replace('token visibility = "invisible"', 'token visibility = "inherited"', 1))
    assert "changed since its check" in vcplus.scenes(env)[0].problems[0]
    with pytest.raises(sc.SceneError, match="the layer is not the rule's"):
        sc.prepare(f"vcplus:{TEST}", env, **QUIET)


def test_the_layer_is_the_rule_written_plainly():
    inputs = {"scene": "vcplus:X_1", "release": "r", "pins_sha256": "p", "city_sha256": "c", "drape_sha256": "d",
              "labels_sha256": "l"}
    colliders, ground = ["/World/city/b", "/World/Objaverse/o/g/m"], ["/World/osm_ground/road"]
    labels = {"/World/city/b": ["building"], "/World/store/s": ["static"]}
    text = vcplus_stage.layer_text("../../_data/c.usd", "../../_overlays/d.usdc", inputs, colliders, ground, labels)
    assert text == vcplus_stage.layer_text("../../_data/c.usd", "../../_overlays/d.usdc",
                                           dict(reversed(list(inputs.items()))), list(reversed(colliders)), ground,
                                           dict(reversed(list(labels.items()))))
    assert 'string rule = "mapnav.vcplus_stage/2"' in text and "metersPerUnit = 1" in text and 'upAxis = "Z"' in text
    assert 'string labels_sha256 = "l"' in text
    assert text.count('prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]') == 2
    assert text.count('prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", '
                      '"SemanticsLabelsAPI:class"]') == 1                   # a collider that is labelled
    assert text.count('prepend apiSchemas = ["SemanticsLabelsAPI:class"]') == 1
    assert text.count('uniform token physics:approximation = "none"') == 3
    assert text.count('token[] semantics:labels:class = ["building"]') == 1
    assert text.count('token[] semantics:labels:class = ["static"]') == 1
    assert text.count('token visibility = "invisible"') == len(vcplus_stage.HIDDEN) == 7
    assert text.count('def PhysicsScene "physicsScene"') == 1 and "physics:gravityMagnitude = 9.81" in text
    assert text.count("def ") == 1                                    # the physics scene alone is a prim of ours
    for bad in ({**inputs, "release": 'a"b'}, {**inputs, "scene": "x\ny"}):
        with pytest.raises(SystemExit, match="plain text"):
            vcplus_stage.layer_text("../../_data/c.usd", "../../_overlays/d.usdc", bad, colliders, ground, labels)
    with pytest.raises(SystemExit, match="plain text"):
        vcplus_stage.layer_text("../x@y.usd", "../../_overlays/d.usdc", inputs, colliders, ground, labels)
    with pytest.raises(SystemExit, match="cannot write plainly"):
        vcplus_stage.layer_text("../../_data/c.usd", "../../_overlays/d.usdc", inputs, ['/World/city/a"b'], ground,
                                labels)
    for words in ([], ['a"b'], ["two words"]):
        with pytest.raises(SystemExit, match="not words the layer can write plainly"):
            vcplus_stage.layer_text("../../_data/c.usd", "../../_overlays/d.usdc", inputs, colliders, ground,
                                    {"/World/city/b": words})


REAL_MAKER = r'''
"""The real maker on a small city of the publisher's layout (metres, Z up) under a drape of MapLadder's layout, with a
label layer of MapLadder's form (the city by an absolute path, its hides and class labels): pinned, made, verified,
compared with a capture stage made as MapLadder's overlay is, then refused where the inputs change. Prints one JSON
summary."""
import json, os, shutil, subprocess, sys
from pathlib import Path
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics, UsdShade

maker, root = Path(sys.argv[1]), Path(sys.argv[2])
data, overlays = root / "navverse", root / "overlays"
city_dir = data / "vc_plus" / "TESTCITY"
city_dir.mkdir(parents=True)
(data / "vc_plus" / "objaverse" / "usd").mkdir(parents=True)
(overlays / "area_TESTCITY_1").mkdir(parents=True)


def box(stage, path, lo, hi):
    m = UsdGeom.Mesh.Define(stage, path)
    (x0, y0, z0), (x1, y1, z1) = lo, hi
    pts = [(x, y, z) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    m.CreatePointsAttr([Gf.Vec3f(*p) for p in pts])
    m.CreateFaceVertexCountsAttr([4] * 6)
    m.CreateFaceVertexIndicesAttr([0, 1, 3, 2, 4, 6, 7, 5, 0, 4, 5, 1, 2, 3, 7, 6, 0, 2, 6, 4, 1, 5, 7, 3])
    return m


def city(mpu=1.0, physics=False, extra_mesh=False):
    """The city stage written (again: the layer stays open in this process, so it is cleared, not created anew)."""
    path = str(city_dir / "TESTCITY_outdoor.usd")
    layer = Sdf.Layer.FindOrOpen(path) if os.path.exists(path) else None
    if layer is None:
        layer = Sdf.Layer.CreateNew(path)
    layer.Clear()
    st = Usd.Stage.Open(layer)
    UsdGeom.SetStageMetersPerUnit(st, mpu)
    UsdGeom.SetStageUpAxis(st, "Z")
    st.SetDefaultPrim(UsdGeom.Xform.Define(st, "/World").GetPrim())
    box(st, "/World/city/buildings_a", (0, 0, 0), (4, 4, 6))
    box(st, "/World/RoadObjects/sign_1", (6, 0, 0), (6.1, 0.1, 2))
    st.DefinePrim("/World/Objaverse/bench_1").GetReferences().AddReference("../objaverse/usd/bench.usd")
    s = box(st, "/World/store/cafe_1", (0, 6, 0), (2, 8, 3))
    UsdPhysics.CollisionAPI.Apply(s.GetPrim())                    # the storefronts' colliders, as published
    UsdPhysics.MeshCollisionAPI.Apply(s.GetPrim()).CreateApproximationAttr("none")
    t = box(st, "/World/TerrainRegions/Terrain", (-20, -20, -0.1), (20, 20, 0))
    t.CreateVisibilityAttr("invisible")
    for name in ("road", "sidewalk", "green", "crosswalk", "curb", "water"):
        box(st, f"/World/TerrainRegions/{name}", (-20, -20, -0.1), (20, 20, 0))
    UsdGeom.Camera.Define(st, "/World/DefaultCamera")
    UsdGeom.Camera.Define(st, "/OmniverseKit_Persp")
    mat = UsdShade.Material.Define(st, "/World/city/_materials/Material_Ground000")
    sh = UsdShade.Shader.Define(st, "/World/city/_materials/Material_Ground000/tex")
    sh.CreateInput("file", Sdf.ValueTypeNames.Asset).Set("./ground.png")
    if physics:
        UsdPhysics.Scene.Define(st, "/World/physicsScene")
    if extra_mesh:
        box(st, "/World/city/buildings_b", (10, 10, 0), (12, 12, 5))
    st.GetRootLayer().Save()


(city_dir / "ground.png").write_bytes(b"a texture")
bench = Usd.Stage.CreateNew(str(data / "vc_plus" / "objaverse" / "usd" / "bench.usd"))
UsdGeom.SetStageMetersPerUnit(bench, 1.0)
UsdGeom.SetStageUpAxis(bench, "Z")
bench.SetDefaultPrim(UsdGeom.Xform.Define(bench, "/bench").GetPrim())
box(bench, "/bench/geo/seat", (8, 8, 0.4), (9.5, 8.5, 0.5))
bench.GetRootLayer().Save()
city()
drape = Sdf.Layer.CreateNew(str(overlays / "area_TESTCITY_1" / "drape.usda"))
dst = Usd.Stage.Open(drape)
for cls, (lo, hi) in (("road", ((-10, -10, 0.02), (10, 0, 0.05))), ("water", ((-10, 0, 0.02), (10, 10, 0.05)))):
    m = box(dst, f"/World/osm_ground/{cls}", lo, hi)
    m.GetPrim().CreateRelationship("material:binding").SetTargets(["/World/city/_materials/Material_Ground000"])
dst.GetPseudoRoot().GetChild("World").SetSpecifier(Sdf.SpecifierOver)
drape.Save()
# MapLadder's label layer: the city by an absolute path, the overlay's hides and the class labels of what it labels
labels = Sdf.Layer.CreateNew(str(overlays / "area_TESTCITY_1" / "labels.usda"))
labels.subLayerPaths = [str(city_dir / "TESTCITY_outdoor.usd")]
lst = Usd.Stage.Open(labels)
for h in ("/OmniverseKit_Persp", "/World/DefaultCamera", "/World/TerrainRegions/crosswalk", "/World/TerrainRegions/curb",
          "/World/TerrainRegions/green", "/World/TerrainRegions/road", "/World/TerrainRegions/sidewalk"):
    lst.OverridePrim(h).CreateAttribute("visibility", Sdf.ValueTypeNames.Token).Set("invisible")


def label(path, word):
    prim = lst.OverridePrim(path)
    prim.SetMetadata("apiSchemas", Sdf.TokenListOp.Create(prependedItems=["SemanticsLabelsAPI:class"]))
    prim.CreateAttribute("semantics:labels:class", Sdf.ValueTypeNames.TokenArray).Set([word])


label("/World/city/buildings_a", "building")
label("/World/store/cafe_1", "static")
labels.Save()
release = root / "store" / "vcplus" / "rel"
release.mkdir(parents=True)
os.symlink(data, release / "_data")
os.symlink(overlays, release / "_overlays")
CITY, DRAPE = "_data/vc_plus/TESTCITY/TESTCITY_outdoor.usd", "_overlays/area_TESTCITY_1/drape.usda"
LABELS = "_overlays/area_TESTCITY_1/labels.usda"
py = [sys.executable, "-I", "-B", str(maker)]


def run(*args):
    p = subprocess.run(py + [str(a) for a in args], capture_output=True, text=True)
    line = next((ln for ln in reversed(p.stdout.splitlines()) if ln.startswith("{")), "{}")
    return p.returncode, json.loads(line), p.stderr


out = {}
code, res, err = run("pin", "--city", CITY, "--drape", DRAPE, "--labels", LABELS, "--release", release, "--out",
                     root / "files.json")
listed = json.loads((root / "files.json").read_text())
out["pin"] = {"code": code, "files": sorted(listed["files"]), "targets": listed["targets"], "labels": listed["labels"],
              "printed": res.get("labels")}
pins = {"schema": "mapnav.vcplus_pins/2", "files": listed["files"], "targets": listed["targets"],
        "labels": listed["labels"], "known_missing": []}
(root / "pins.json").write_text(json.dumps(pins))
scene = release / "TESTCITY_1"
(scene / "stage").mkdir(parents=True)
(scene / "inputs.json").write_text(json.dumps({"scene": "vcplus:TESTCITY_1", "release": "rel", "pins_sha256": "p",
                                               "city_sha256": "c", "drape_sha256": "d", "labels_sha256": "l"}))
make = ["make", "--city", f"../../{CITY}", "--drape", f"../../{DRAPE}", "--labels", f"../../{LABELS}",
        "--out", scene / "stage" / "stage.usd",
        "--record", scene / "stage.json", "--inputs", scene / "inputs.json", "--release", release, "--pins",
        root / "pins.json"]
verify = ["verify", "--stage", scene / "stage" / "stage.usd", "--record", scene / "stage.json", "--release",
          release, "--pins", root / "pins.json"]
code, res, err = run(*make)
rec = json.loads((scene / "stage.json").read_text())
facts = rec["check"]
st = Usd.Stage.Open(str(scene / "stage" / "stage.usd"))
coll = sorted(str(p.GetPath()) for p in st.Traverse() if p.HasAPI(UsdPhysics.CollisionAPI))
vis = {h: UsdGeom.Imageable(st.GetPrimAtPath(h)).ComputeVisibility() for h in
       ("/World/TerrainRegions/road", "/World/TerrainRegions/water", "/World/osm_ground/water", "/OmniverseKit_Persp")}
lab = {p: list(st.GetPrimAtPath(p).GetAttribute("semantics:labels:class").Get() or [])
       for p in ("/World/city/buildings_a", "/World/store/cafe_1")}
out["make"] = {"code": code, "problems": facts["problems"], "colliders": coll, "physics": facts["physics_scenes"],
               "mpu": facts["meters_per_unit"], "visibility": vis, "reached": facts["reached"],
               "folder": sorted(p.name for p in (scene / "stage").iterdir()), "labels": lab,
               "composed_labels": facts["labels"], "recorded": rec["targets"]["labels"],
               "absolute": str(city_dir) in (scene / "stage" / "stage.usd").read_text()}
out["verify"] = run(*verify)[:2]
# a capture stage as MapLadder's overlay composes the same files: the drape over the label layer over the city
cap = Sdf.Layer.CreateNew(str(overlays / "area_TESTCITY_1" / "capture.usda"))
cap.subLayerPaths = ["drape.usda", "labels.usda"]
cap.Save()
out["compare"] = run("compare", "--stage", scene / "stage" / "stage.usd", "--capture", cap.realPath)[:2]
lst.GetPrimAtPath("/World/TerrainRegions/curb").GetAttribute("visibility").Set("inherited")
labels.Save()
out["compare_shown"] = run("compare", "--stage", scene / "stage" / "stage.usd", "--capture", cap.realPath)[:2]
out["make_shown"] = run(*make)[2].strip().splitlines()[-1:]            # a label layer that shows what it hid
lst.GetPrimAtPath("/World/TerrainRegions/curb").GetAttribute("visibility").Set("invisible")
labels.Save()
# the inputs change: a mesh more in the city (the pinned targets no longer hold), then units, then a physics scene
city(extra_mesh=True)
out["verify_more"] = run(*verify)[:2]
out["make_more"] = run(*make)[2].strip().splitlines()[-1:]
city(mpu=0.01)
out["make_cm"] = run(*make)[2].strip().splitlines()[-1:]
city(physics=True)
out["make_physics"] = run(*make)[2].strip().splitlines()[-1:]
city()
(city_dir / "ground.png").unlink()
out["verify_unresolved"] = run(*verify)[:2]
(city_dir / "ground.png").write_bytes(b"a texture")
label("/World/city/buildings_a", "static")                           # the label layer labels otherwise than pinned
labels.Save()
out["make_relabelled"] = run(*make)[2].strip().splitlines()[-1:]
label("/World/city/buildings_a", "building")
label("/World/city/no_such_building", "building")                     # a label on a prim the city does not hold
labels.Save()
out["pin_absent"] = run("pin", "--city", CITY, "--drape", DRAPE, "--labels", LABELS, "--release", release, "--out",
                        root / "files2.json")[2].strip().splitlines()[-1:]
lst.RemovePrim("/World/city/no_such_building")
lst.OverridePrim("/World/city/buildings_a").CreateAttribute("purpose", Sdf.ValueTypeNames.Token).Set("guide")
labels.Save()                                                         # an opinion more than labels and hides
out["make_opinion"] = run(*make)[2].strip().splitlines()[-1:]
print(json.dumps(out, default=str))
'''


def _usd_python():
    """This test's Python when it has pxr (the reference venv: scripts/setup.sh installs the lock's usd-core), else
    the one ``MAPNAV_USD_PYTHON`` names; a run with neither fails, naming why (it is never skipped)."""
    for py in (sys.executable, os.environ.get("MAPNAV_USD_PYTHON")):
        if py and subprocess.run([py, "-I", "-B", "-c", "import pxr"], capture_output=True).returncode == 0:
            return py
    pytest.fail("needs a Python with pxr: this one (scripts/setup.sh installs usd-core) or MAPNAV_USD_PYTHON")


def test_the_real_maker_gives_the_city_navverses_colliders_under_the_drape_and_refuses_what_changed(tmp_path):
    p = subprocess.run([_usd_python(), "-I", "-B", "-c", REAL_MAKER, str(vcplus.MAKER), str(tmp_path)],
                       capture_output=True, text=True)
    assert p.returncode == 0, p.stderr[-2000:]
    out = json.loads(p.stdout.strip().splitlines()[-1])
    assert out["pin"]["code"] == 0
    assert out["pin"]["files"] == ["_data/vc_plus/TESTCITY/TESTCITY_outdoor.usd", "_data/vc_plus/TESTCITY/ground.png",
                                   "_data/vc_plus/objaverse/usd/bench.usd", "_overlays/area_TESTCITY_1/drape.usda"]
    assert out["pin"]["targets"] == {"colliders": ["/World/Objaverse/bench_1/geo/seat", "/World/RoadObjects/sign_1",
                                                   "/World/city/buildings_a", "/World/store/cafe_1"],
                                     "ground": ["/World/osm_ground/road"],
                                     "labels": {"/World/city/buildings_a": ["building"],
                                                "/World/store/cafe_1": ["static"]}}
    assert out["pin"]["labels"]["file"] == "_overlays/area_TESTCITY_1/labels.usda"     # read, never composed
    assert len(out["pin"]["labels"]["sha256"]) == 64 and out["pin"]["printed"] == {"building": 1, "static": 1}
    assert "_overlays/area_TESTCITY_1/labels.usda" not in out["pin"]["files"]
    made = out["make"]
    assert made["code"] == 0 and made["problems"] == [] and made["folder"] == ["stage.usd"]
    assert made["colliders"] == ["/World/Objaverse/bench_1/geo/seat", "/World/RoadObjects/sign_1",
                                 "/World/city/buildings_a", "/World/osm_ground/road", "/World/store/cafe_1"]
    assert made["physics"] == ["/World/physicsScene"] and made["mpu"] == 1.0
    assert made["visibility"] == {"/World/TerrainRegions/road": "invisible", "/World/TerrainRegions/water": "inherited",
                                  "/World/osm_ground/water": "inherited", "/OmniverseKit_Persp": "invisible"}
    assert made["reached"]["layers"] == 3 and made["reached"]["assets"] == 1 and made["reached"]["unresolved"] == {}
    assert made["labels"] == {"/World/city/buildings_a": ["building"], "/World/store/cafe_1": ["static"]}
    assert made["composed_labels"] == {"building": 1, "static": 1} and made["recorded"] == 2
    assert made["absolute"] is False                                  # the label layer's city path is not composed
    assert out["verify"][0] == 0 and out["verify"][1]["ok"] is True
    assert out["compare"][0] == 0 and out["compare"][1]["same"] is True              # what a camera sees: the same
    assert out["compare_shown"][0] == 1 and out["compare_shown"][1]["same"] is False  # a region shown: not the same
    assert out["verify_more"][0] == 1 and any("colliders are not the pinned ones" in x
                                              for x in out["verify_more"][1]["problems"])
    assert "are not the pinned ones" in out["make_more"][0]
    assert "0.01 m per unit" in out["make_cm"][0]
    assert "already holds a physics scene" in out["make_physics"][0]
    assert out["verify_unresolved"][0] == 1 and any("resolve to no file the publisher does not list as missing" in x
                                                    for x in out["verify_unresolved"][1]["problems"])
    assert "authors more than class labels" in out["make_shown"][0] and "/World/TerrainRegions/curb" not in \
        out["make_shown"][0].split("not [")[0].split("it hides")[1]
    assert "class labels are not the pinned ones" in out["make_relabelled"][0] and "1 changed" in \
        out["make_relabelled"][0]
    assert "1 labelled prims are no prims of the drape over the city" in out["pin_absent"][0]
    assert "authors more than class labels" in out["make_opinion"][0] and "buildings_a.purpose" in \
        out["make_opinion"][0]
