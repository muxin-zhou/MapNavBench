"""The GRScenes source (``mapnav_eval.scenes.grscenes``, owner decision O90): the pinned scene of area H2 and the form
of its pins, the catalog without data, every input checked against its pin before anything is made, the layer made
once and its stage identity the same from any store, the data link, the refusals of fetch and starts (all with a
stand-in maker: no pxr), and the real maker on a small centimetre stage of the publisher's layout (only where a Python
with pxr is at hand: this one, or the one ``MAPNAV_USD_PYTHON`` names for the tests). CPU."""
import dataclasses
import hashlib
import json
import os
import subprocess
import sys
import zlib
from pathlib import Path

import pytest

from mapnav_eval import paths, scenes as sc
from mapnav_eval.provenance import file_sha256, stage_identity
from mapnav_eval.scenes import SceneEnv, grscenes, grscenes_stage

ROOT = paths.require_repo()
H2 = "home_MV7J6NIKTKJZ2AABAAAAAEI8"
H2_STAGE_SHA256 = "f995d960f7ec31456f219c0c4ca933de6e97d72d0afc8e08e213bac267674d3a"   # the published stage
# H2's stage identity on every machine since it was first made (3 Nov 2026): the layer alone in its folder
H2_IDENTITY = "82e5b1fa06c2abe1f52e1c8d061ff19767e69eccb192339c6e4cca2bd3449708"
I13 = "commercial_MWF4WLIKTIFZIAABAAAAABY8"                        # area I13's hospital (O32)
I13_STAGE_SHA256 = "9b113451116ae9fce589319f4fd61074f895f5c374cd5e1bcbab080ebe7bae17"  # the published stage
I13_IDENTITY = "724c8d50d2fd91685001f333ed425e3fe9f423fc05346f252da146ac601f8c46"
# what the hospital's stage names and the release does not hold: its person model's eye texture, and an MDL on
# NVIDIA's server that two potted plants' materials load at run time (15 values)
# the Stage-2 Phase-1 test areas' homes (I24, I36): their published stages, every file their metadata lists in the
# release, nothing the stage names unpublished
PHASE1 = {"home_MVUCSQAKTKJ5EAABAAAAAEA8": ("4117796a0f86653d55b0701f662072fd560619b04f98da4625c7c90750b1c15f", 1996),
          "home_MVUHLWYKTKJ5EAABAAAAACA8": ("327fe70e08b01e58a9ad16faf232baf708536f7b4d4f5d47fa8ecc0e5656f8f8", 910)}
# the Stage-2 Phase-2 test area's home (I35), pinned by the same rule
PHASE2 = {"home_MVUHLWYKTKJ5EAABAAAAABI8": ("21450e1e49e321172cb7f9a0f22808bc6a68403d3331043f763e84417bb09a75", 1052)}
I13_UNPUBLISHED = {"./Materials/Textures/eyes03A.jpg": 1, "http://omniverse-content-production.s3.us-west-2."
                   "amazonaws.com/Materials/vMaterials_2/Ground/Ground_Leaves.mdl": 15}
TEST = "home_TEST1"
STAGE_REL = "home_scenes/scenes/TEST1_usd/start_result_navigation.usd"
MODEL_NAMED = "home_scenes/scenes/TEST1_usd/models/m1/m1.usd"           # as the stage reaches them: through links
ASSET_NAMED = "home_scenes/scenes/TEST1_usd/Materials/t.png"
QUIET = dict(log=lambda *_: None)


def test_the_pinned_h2_scene_names_every_input_by_sha256_at_the_revision():
    doc = grscenes.pins(H2)
    assert grscenes.pinned_ids() == sorted([I13, H2, *PHASE1, *PHASE2])
    assert doc["scene"] == H2 and "listed_not_released" not in doc
    assert doc["release"]["revision"] == grscenes.RELEASE["revision"]
    assert doc["release"]["archives"] == sorted(grscenes.RELEASE["archives"]["home"])
    assert doc["stage"] == f"home_scenes/scenes/MV7J6NIKTKJZ2AABAAAAAEI8_usd/{grscenes.STAGE}"
    assert doc["files"][doc["stage"]]["sha256"] == H2_STAGE_SHA256
    assert len(doc["files"]) == 918 and f"home_scenes/scenes/MV7J6NIKTKJZ2AABAAAAAEI8_usd/metadata.json" in doc["files"]
    assert sum(rel.endswith(".mdl") for rel in doc["files"]) == 121          # 116 materials + the 5 modules they import
    for rel, pin in doc["files"].items():
        assert not rel.startswith(("/", "..")) and "/../" not in rel, rel
        assert len(pin["sha256"]) == 64 and int(pin["sha256"], 16) >= 0 and isinstance(pin["bytes"], int), rel
        assert len(pin["crc32"]) == 8 and int(pin["crc32"], 16) >= 0, rel
    assert grscenes.rule() == grscenes_stage.RULE
    golden = grscenes.reached(H2)                          # what the stage reaches, as it names each file
    pinned = sorted(rel for rel in doc["files"] if rel.endswith(grscenes_stage.LAYER_EXTS))
    assert len(golden["layers"]) == len(pinned) == 568 and doc["stage"] in golden["layers"]
    assert len(golden["assets"]) == 3119
    assert all(x.startswith("home_scenes/scenes/MV7J6NIKTKJZ2AABAAAAAEI8_usd/") for k in golden for x in golden[k])
    assert sum("/models/" in x for x in golden["layers"]) == 567 and golden["unpublished"] == {}
    for bad in ("home", "garden_X1", "home_", ""):
        with pytest.raises(sc.SceneError, match="<kind>_<GRScenes id>"):
            grscenes.split_id(bad)
    with pytest.raises(sc.SceneError, match="has no pins in this checkout"):
        grscenes.pins("commercial_NOPE")


def test_the_pinned_hospital_names_every_released_input_and_what_the_release_does_not_hold():
    """Area I13's hospital: every file its metadata lists that the release holds, pinned by sha256 against the
    release's own CRC-32; the two it lists and the release lacks named apart; and what its stage names but no released
    file answers, the golden's ``unpublished``, value by value."""
    doc = grscenes.pins(I13)
    assert doc["scene"] == I13 and doc["release"]["archives"] == sorted(grscenes.RELEASE["archives"]["commercial"])
    assert doc["stage"] == f"commercial_scenes/scenes/MWF4WLIKTIFZIAABAAAAABY8_usd/{grscenes.STAGE}"
    assert doc["files"][doc["stage"]]["sha256"] == I13_STAGE_SHA256
    assert len(doc["files"]) == 2067 and sum(p["bytes"] for p in doc["files"].values()) == 3_855_232_321
    assert doc["listed_not_released"] == ["commercial_scenes/Materials/Ground_Leaves.mdl",
                                          "commercial_scenes/Materials/Textures/eyes03A.jpg"]
    assert not set(doc["listed_not_released"]) & set(doc["files"])
    assert "that the release holds" in doc["rule"]
    golden = grscenes.reached(I13)
    assert (len(golden["layers"]), len(golden["assets"])) == (1470, 7645) and doc["stage"] in golden["layers"]
    assert golden["unpublished"] == I13_UNPUBLISHED
    assert all(x.startswith("commercial_scenes/scenes/MWF4WLIKTIFZIAABAAAAABY8_usd/")
               for k in ("layers", "assets") for x in golden[k])
    allowance = grscenes.start_allowance(I13)                # its server's start: 335 s and 458 s measured on desktop1
    assert allowance["server_ready_s"] == 700.0 and "335 s and 458 s" in allowance["source"]


def test_without_its_data_the_scene_is_listed_missing_and_every_request_says_what_to_set(tmp_path):
    env = SceneEnv(store=tmp_path / "store", repo=ROOT)
    rows = {r.name: r for r in grscenes.scenes(env)}
    assert sorted(rows) == sorted(f"grscenes:{x}" for x in [I13, H2, *PHASE1, *PHASE2])
    row = rows[f"grscenes:{H2}"]
    assert (row.name, row.state, row.manifest) == (f"grscenes:{H2}", "missing", None)
    assert "grscenes_data is not set" in row.problems[0] and "grscenes.data" in row.problems[0]
    assert grscenes.catalog_problems(env) == row.problems
    assert sc.get(f"grscenes:{H2}", env).state == "missing"
    with pytest.raises(sc.SceneError, match="grscenes.data"):
        sc.prepare(f"grscenes:{H2}", env, **QUIET)
    with pytest.raises(sc.SceneError, match="not built: get InternRobotics/GRScenes at 4760b903"):
        sc.fetch("grscenes", env)
    with pytest.raises(sc.SceneError, match="ships no episodes"):
        sc.starts(f"grscenes:{H2}", env)
    elsewhere = dataclasses.replace(env, grscenes_data=tmp_path / "not_grscenes")
    (tmp_path / "not_grscenes").mkdir()
    assert "holds neither home_scenes nor commercial_scenes" in grscenes.scenes(elsewhere)[0].problems[0]
    assert not (tmp_path / "store").exists()


FAKE_MAKER = r'''
"""A stand-in for grscenes_stage.py without pxr: the real layer text, a record of fixed check facts."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, {stage_dir!r})
import grscenes_stage as real
RULE = {rule!r}
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
for name, keys in (("make", ("source", "out", "record", "inputs", "data", "pins", "reached")),
                   ("verify", ("stage", "record", "data", "pins", "reached"))):
    q = sub.add_parser(name)
    for k in keys:
        q.add_argument("--" + k)
a = ap.parse_args()
with open({calls!r}, "a") as f:
    f.write(a.cmd + "\n")
if a.cmd == "make":
    inputs = json.loads(Path(a.inputs).read_text())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(real.layer_text(a.source, 0.01, inputs))
    check = {{"problems": [], "composition": {{"digest": "d" * 64, "prims": 7}}, "physics_scenes": ["/World/scene/p"],
             "colliders": {{"prims": 2, "approximations": {{"none": 2}}}}, "lights": {{"RectLight": 1}}}}
    rec = {{"schema": real.SCHEMA, "rule": RULE, "inputs": inputs,
           "source": {{"stage": a.source, "meters_per_unit": 0.01}}, "frame": {{"scene_prim": real.SCENE, "scale": 0.01}},
           "stage": {{"file": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}}, "check": check}}
    Path(a.record).write_text(json.dumps(rec))
    print(json.dumps({{"stage_sha256": rec["stage"]["sha256"]}}))
else:
    rec = json.loads(Path(a.record).read_text())
    text = Path(a.stage).read_text()
    ok = text == real.layer_text(rec["source"]["stage"], 0.01, rec["inputs"])
    print(json.dumps({{"ok": ok, "problems": [] if ok else ["the layer is not the rule's"], "digest": "d" * 64,
                      "prims": 7, "layers": 2, "usd": "stand-in"}}))
    sys.exit(0 if ok else 1)
'''


def _pin(path: Path) -> dict:
    data = path.read_bytes()
    return {"sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data), "crc32": f"{zlib.crc32(data):08x}"}


def _release(root: Path) -> Path:
    """A stand-in GRScenes release with one scene, home_TEST1: its stage, its metadata, one model and one texture, the
    stage reaching the model and the texture through the release's own links."""
    data = root / "grscenes100"
    scene = data / "home_scenes" / "scenes" / "TEST1_usd"
    (data / "home_scenes" / "models" / "m1").mkdir(parents=True)
    scene.mkdir(parents=True)
    (scene / grscenes.STAGE).write_bytes(b"#usda 1.0\n(the publisher's stage)\n")
    (scene / "metadata.json").write_text(json.dumps({"models": ["../../models/m1/m1.usd"], "materials": []}))
    (data / "home_scenes" / "models" / "m1" / "m1.usd").write_bytes(b"a model")
    (data / "home_scenes" / "Materials").mkdir()
    (data / "home_scenes" / "Materials" / "t.png").write_bytes(b"a texture")
    os.symlink("../../models", scene / "models")
    os.symlink("../../Materials", scene / "Materials")
    return data


def _write_reached(reached_dir: Path) -> Path:
    """The stand-in scene's golden of what its stage reaches."""
    reached_dir.mkdir(exist_ok=True)
    path = reached_dir / f"{TEST}.json"
    path.write_text(json.dumps({"schema": grscenes.REACHED_SCHEMA, "scene": TEST,
                                "relative_to": "home_scenes/scenes/TEST1_usd",
                                "layers": ["models/m1/m1.usd", "start_result_navigation.usd"],
                                "assets": ["Materials/t.png"]}))
    return path


def _write_pins(pins_dir: Path, data: Path, extra=()) -> Path:
    rels = [STAGE_REL, "home_scenes/scenes/TEST1_usd/metadata.json", "home_scenes/models/m1/m1.usd",
            "home_scenes/Materials/t.png", *extra]
    doc = {"schema": grscenes.PINS_SCHEMA, "scene": TEST, "stage": STAGE_REL,
           "release": {"repo": grscenes.RELEASE["repo"], "revision": grscenes.RELEASE["revision"], "archives": []},
           "files": {rel: _pin(data / rel) for rel in rels}}
    pins_dir.mkdir(exist_ok=True)
    path = pins_dir / f"{TEST}.json"
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return path


@pytest.fixture
def gr(tmp_path, monkeypatch):
    """The stand-in release, its pins in place of the checkout's, the stand-in maker, and an env per store."""
    data = _release(tmp_path)
    _write_pins(tmp_path / "pins", data)
    calls = tmp_path / "maker_calls.txt"
    maker = tmp_path / "maker" / "grscenes_stage.py"
    maker.parent.mkdir()
    maker.write_text(FAKE_MAKER.format(stage_dir=str(grscenes.MAKER.parent), rule=grscenes_stage.RULE,
                                       calls=str(calls)))
    monkeypatch.setattr(grscenes, "PINS", tmp_path / "pins")
    _write_reached(tmp_path / "reached")
    monkeypatch.setattr(grscenes, "REACHED", tmp_path / "reached")
    monkeypatch.setattr(grscenes, "MAKER", maker)

    def env(store):
        return SceneEnv(store=store, repo=ROOT, grscenes_data=data, grscenes_usd_python=sys.executable)
    return dataclasses.make_dataclass("GR", ["data", "env", "calls"])(data, env, calls)


def _made(calls: Path) -> int:
    return calls.read_text().split().count("make") if calls.exists() else 0


def test_the_stage_is_made_once_names_no_machine_path_and_has_one_identity_from_any_store(gr, tmp_path):
    env_a, env_b = gr.env(tmp_path / "store_a"), gr.env(tmp_path / "deeper" / "store_b")
    assert grscenes.scenes(env_a)[0].state == "needs prepare"
    man_a = Path(sc.prepare(f"grscenes:{TEST}", env_a, **QUIET))
    man_b = Path(sc.prepare(f"grscenes:{TEST}", env_b, **QUIET))
    a, b = json.loads(man_a.read_text()), json.loads(man_b.read_text())
    stage = grscenes.stage_path(env_a, TEST)
    assert a["isaac_stage"] == str(stage) and sorted(p.name for p in stage.parent.iterdir()) == ["stage.usd"]
    assert a["mdl_search_paths"] == [str(tmp_path / "store_a" / "grscenes" / "4760b903" / "_data" / "home_scenes" /
                                         "Materials")]                    # the publisher's MDL search path
    text = stage.read_text()
    assert str(tmp_path) not in text and f"@../../_data/{STAGE_REL}@" in text
    assert text == grscenes.stage_path(env_b, TEST).read_text()                       # the same bytes in both stores
    ident = a["mapnav_scene"]["stage_identity"]
    assert ident == b["mapnav_scene"]["stage_identity"] == stage_identity(stage)["stage_sha256"]
    assert a["mdl_search_paths"] != b["mdl_search_paths"]               # this machine's paths enter no identity
    assert a["mapnav_scene"]["relocated_to"] == f"{grscenes.release_dir(env_a)}/"
    scene = a["mapnav_scene"]
    assert scene["scene"] == f"grscenes:{TEST}" and scene["release"]["license"] == "CC BY-NC-SA 4.0"
    assert scene["publisher_finish"]["by"].startswith("InternUtopia") and "MIT" in scene["publisher_finish"]["by"]
    assert scene["publisher_finish"]["function"] == "process_scene_for_navigation"
    assert scene["rule"] == grscenes_stage.RULE and scene["inputs"]["pins_sha256"] == file_sha256(grscenes.PINS /
                                                                                                    f"{TEST}.json")
    prepared = json.loads((grscenes.scene_dir(env_a, TEST) / "prepared.json").read_text())
    assert prepared["inputs_checked"] == {"files": 4, "by": "sha256", "bytes": sum(
        (gr.data / rel).stat().st_size for rel in grscenes.pins(TEST)["files"]), "layers_reached": 2,
        "assets_reached": 1, "unpublished_values": 0}
    assert _made(gr.calls) == 2
    sc.prepare(f"grscenes:{TEST}", env_a, **QUIET)                                   # inputs unchanged: checked only
    assert _made(gr.calls) == 2 and gr.calls.read_text().split().count("verify") == 3
    [row] = grscenes.scenes(env_a)
    assert row.state == "ready" and row.manifest == str(man_a) and row.info["stage_identity"] == ident
    _write_pins(grscenes.PINS, gr.data, extra=["home_scenes/models/m1/m1.usd"])        # the pins change (same files)
    (grscenes.PINS / f"{TEST}.json").write_text((grscenes.PINS / f"{TEST}.json").read_text() + "\n")
    assert "changed since its check" in grscenes.scenes(env_a)[0].problems[0]
    sc.prepare(f"grscenes:{TEST}", env_a, **QUIET)
    assert _made(gr.calls) == 3
    assert json.loads(man_a.read_text())["mapnav_scene"]["stage_identity"] != ident     # the layer names the pins


def test_a_homes_manifest_declares_the_start_its_server_may_take(gr, tmp_path, monkeypatch):
    """A home's manifest declares how long its server may take to become ready (``start_allowance``, which the runner
    waits when it is longer than its own), with where the number comes from; once the declaration changes, the scene
    is prepared again before it is ready, so the manifest the runner reads holds it."""
    env = gr.env(tmp_path / "store")
    manifest = json.loads(Path(sc.prepare(f"grscenes:{TEST}", env, **QUIET)).read_text())
    assert manifest["start_allowance"] == grscenes.START_ALLOWANCE["home"] == grscenes.start_allowance(TEST)
    assert manifest["start_allowance"]["server_ready_s"] == 600.0
    assert "260-412 s" in manifest["start_allowance"]["source"]
    [row] = grscenes.scenes(env)
    assert row.state == "ready" and row.info["start_allowance"] == manifest["start_allowance"]
    longer = {"server_ready_s": 900.0, "source": "a slower machine"}
    monkeypatch.setattr(grscenes, "START_ALLOWANCE", {"home": longer})
    assert "changed since its check" in grscenes.scenes(env)[0].problems[0]
    made = _made(gr.calls)
    assert json.loads(Path(sc.prepare(f"grscenes:{TEST}", env, **QUIET)).read_text())["start_allowance"] == longer
    assert _made(gr.calls) == made and grscenes.scenes(env)[0].state == "ready"        # the stage is not made again
    monkeypatch.setattr(grscenes, "START_ALLOWANCE", {})                                # a kind that declares none
    assert "start_allowance" not in json.loads(Path(sc.prepare(f"grscenes:{TEST}", env, **QUIET)).read_text())


def test_every_input_is_checked_against_its_pin_before_anything_is_made(gr, tmp_path):
    env = gr.env(tmp_path / "store")
    model = gr.data / "home_scenes" / "models" / "m1" / "m1.usd"
    model.write_bytes(b"A model")                                                      # the same size, other bytes
    with pytest.raises(sc.SceneError, match="not as pinned: \\['sha256 differs home_scenes/models/m1/m1.usd'\\]"):
        sc.prepare(f"grscenes:{TEST}", env, **QUIET)
    model.write_bytes(b"a longer model")
    assert grscenes.scenes(env)[0].problems == ["not as pinned: size differs home_scenes/models/m1/m1.usd"]
    model.unlink()
    with pytest.raises(sc.SceneError, match="missing home_scenes/models/m1/m1.usd"):
        sc.prepare(f"grscenes:{TEST}", env, **QUIET)
    assert _made(gr.calls) == 0 and not grscenes.scene_dir(env, TEST).exists()


def test_a_remote_sites_copy_is_checked_against_the_pins_its_stage_was_made_with(gr, tmp_path):
    """A site never prepares: its copy of ``grscenes/<revision>/`` (the layer, a ``_data`` link to its copy of the
    release) is checked file by file, and every file the stage reaches is found through the copy's own links
    (``site_problems``, which ``scripts/remote/make_site_manifest.py`` asks; no pxr)."""
    import shutil
    env = gr.env(tmp_path / "store")
    manifest = json.loads(Path(sc.prepare(f"grscenes:{TEST}", env, **QUIET)).read_text())
    site = tmp_path / "site" / "grscenes" / "4760b903"
    shutil.copytree(grscenes.scene_dir(env, TEST), site / TEST)
    shutil.copytree(gr.data, tmp_path / "site_release", symlinks=True)              # with its links, as rsync -a
    os.symlink(tmp_path / "site_release", site / "_data")
    assert grscenes.site_problems(manifest, site) == []
    flat = tmp_path / "flat_release"                     # its links copied as the files they lead to (rsync -L)
    shutil.copytree(gr.data, flat)
    (site / "_data").unlink()
    os.symlink(flat, site / "_data")
    assert grscenes.site_problems(manifest, site) == [
        f"not as pinned under {site / '_data'}: {named} leads to {named}, not a pinned file"
        for named in (MODEL_NAMED, ASSET_NAMED)]
    (site / "_data").unlink()
    os.symlink(tmp_path / "site_release", site / "_data")
    (tmp_path / "site_release" / "home_scenes" / "scenes" / "TEST1_usd" / "Materials").unlink()
    assert grscenes.site_problems(manifest, site) == [f"not as pinned under {site / '_data'}: unreached {ASSET_NAMED}"]
    os.symlink("../../Materials", tmp_path / "site_release" / "home_scenes" / "scenes" / "TEST1_usd" / "Materials")
    other_golden = {**manifest, "mapnav_scene": {**manifest["mapnav_scene"], "inputs": {
        **manifest["mapnav_scene"]["inputs"], "reached_sha256": "0" * 64}}}
    assert "is not the one it was checked with" in grscenes.site_problems(other_golden, site)[0]
    (tmp_path / "site_release" / "home_scenes" / "models" / "m1" / "m1.usd").write_bytes(b"A model")
    assert grscenes.site_problems(manifest, site) == [
        f"not as pinned under {site / '_data'}: sha256 differs home_scenes/models/m1/m1.usd"]
    stale = {**manifest, "mapnav_scene": {**manifest["mapnav_scene"], "inputs": {"pins_sha256": "0" * 64}}}
    assert "are not the ones its stage was made with" in grscenes.site_problems(stale, site)[0]
    other = {**manifest, "mapnav_scene": {"scene": "carla:area_C"}}
    assert grscenes.site_problems(other, site) == ["carla:area_C is not a grscenes scene"]


def test_the_data_link_is_never_silently_repointed(gr, tmp_path):
    """The layer reaches the data through the store's ``_data`` link: a scene whose link leads elsewhere than this
    machine's data is not ready (the same files there or not), and a prepare never re-points the link."""
    env = gr.env(tmp_path / "store")
    sc.prepare(f"grscenes:{TEST}", env, **QUIET)
    other = _release(tmp_path / "other")
    moved = dataclasses.replace(env, grscenes_data=other)
    [row] = grscenes.scenes(moved)
    assert row.state == "needs prepare" and row.manifest is None and "leads to" in row.problems[0]
    with pytest.raises(sc.SceneError, match="remove it to re-point"):
        sc.prepare(f"grscenes:{TEST}", moved, **QUIET)
    (grscenes.release_dir(env) / "_data").unlink()
    assert grscenes.scenes(env)[0].state == "needs prepare"               # no link: the layer reaches nothing


def test_a_link_of_the_release_left_as_a_file_is_refused_before_anything_is_made(gr, tmp_path):
    """The pins name the files as they are; the stage reaches its models and textures through the release's own
    links. Unpacked by a tool that writes links as files (Python's zipfile) or skips them (rsync -r without -l), every
    pin still holds and the layer would be the same, but the stage would compose without its models or textures:
    refused by the golden of what the stage reaches."""
    env = gr.env(tmp_path / "store")
    scene = gr.data / "home_scenes" / "scenes" / "TEST1_usd"
    (scene / "models").unlink()
    (scene / "models").write_text("../../models")                # what zipfile writes for a link
    assert grscenes.scenes(env)[0].problems == [f"not as pinned: unreached {MODEL_NAMED}"]
    with pytest.raises(sc.SceneError, match=f"not as pinned: \\['unreached {MODEL_NAMED}'\\]"):
        sc.prepare(f"grscenes:{TEST}", env, **QUIET)
    (scene / "models").unlink()
    os.symlink("../../models", scene / "models")
    (scene / "Materials").unlink()                                # not copied at all
    assert grscenes.scenes(env)[0].problems == [f"not as pinned: unreached {ASSET_NAMED}"]
    assert _made(gr.calls) == 0


def test_h2s_stage_identity_stays_its_layer_alone(tmp_path):
    """H2's stage identity is its layer's folder: the layer this rule writes for H2's inputs as this checkout pins
    them. The checks added since it was first made (the golden of what the stage reaches, the assets, the data link)
    left it as it was; a change here would be another stage for every run."""
    exp = grscenes.expected_inputs(H2)
    stage = tmp_path / "stage" / "stage.usd"
    stage.parent.mkdir()
    stage.write_text(grscenes_stage.layer_text(f"../../_data/{grscenes.pins(H2)['stage']}", 0.01, exp))
    assert stage_identity(stage)["stage_sha256"] == H2_IDENTITY


def test_the_hospitals_stage_identity_stays_its_layer_alone(tmp_path):
    """Area I13's stage identity, made the way H2's is (the release's centimetres, the same rule) since it was first
    made (3 Nov 2026): a change here would be another stage for every run of the test area."""
    exp = grscenes.expected_inputs(I13)
    stage = tmp_path / "stage" / "stage.usd"
    stage.parent.mkdir()
    stage.write_text(grscenes_stage.layer_text(f"../../_data/{grscenes.pins(I13)['stage']}", 0.01, exp))
    assert stage_identity(stage)["stage_sha256"] == I13_IDENTITY


def test_a_layer_edited_in_the_store_is_refused(gr, tmp_path):
    env = gr.env(tmp_path / "store")
    sc.prepare(f"grscenes:{TEST}", env, **QUIET)
    stage = grscenes.stage_path(env, TEST)
    stage.write_text(stage.read_text().replace("0.01", "0.02"))
    assert "changed since its check" in grscenes.scenes(env)[0].problems[0]
    with pytest.raises(sc.SceneError, match="the layer is not the rule's"):
        sc.prepare(f"grscenes:{TEST}", env, **QUIET)


def test_the_layer_takes_plain_values_only():
    inputs = {"scene": "grscenes:home_X", "repo": "a/b", "revision": "r", "pins_sha256": "p", "source_sha256": "s"}
    text = grscenes_stage.layer_text("../../_data/x.usd", 0.01, inputs)
    assert text == grscenes_stage.layer_text("../../_data/x.usd", 0.01, dict(reversed(list(inputs.items()))))
    assert "double3 xformOp:scale = (0.01, 0.01, 0.01)" in text and 'string rule = "mapnav.grscenes_stage/1"' in text
    for bad in ({**inputs, "repo": 'a"b'}, {**inputs, "scene": "x\ny"}):
        with pytest.raises(SystemExit, match="plain text"):
            grscenes_stage.layer_text("../../_data/x.usd", 0.01, bad)
    with pytest.raises(SystemExit, match="plain text"):
        grscenes_stage.layer_text("../x@y.usd", 0.01, inputs)


REAL_MAKER = r'''
"""The real maker on a small stage of the publisher's layout, in centimetres (metersPerUnit unauthored): made, checked,
tampered with, and refused where the publisher's finish is not there. Prints one JSON summary."""
import json, os, subprocess, sys
from pathlib import Path
from pxr import Gf, Usd, UsdGeom
maker, root = sys.argv[1], Path(sys.argv[2])
STAGE = """#usda 1.0
(
    defaultPrim = "Root"
    upAxis = "%(up)s"%(mpu)s
)
def Xform "Root"
{
    def Scope "Meshes"
    {
        def Xform "Base"
        {
            def Xform "ground"
            {
                def Xform "model_g_0"
                {
                    def Xform "Instance"%(api)s
                    {
                        uniform token physics:approximation = "none"
                        def Mesh "SM"
                        {
                            point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0)]
                            int[] faceVertexCounts = [3]
                            int[] faceVertexIndices = [0, 1, 2]
                        }
                    }
                }
            }
        }
    }
    def Xform "__default_setting"
    {
        def Mesh "SM_Sphere"
        {
            point3f[] points = [(0, 0, 0), (1, 0, 0), (0, 1, 0)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
        }
    }
    def PhysicsScene "physicsScene"
    {
    }%(extra)s
}
"""
API = """ (
                        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI", "PhysxMeshMergeCollisionAPI"]
                    )"""
out = {}
for case, over in (("cm", {}), ("metres", {"mpu": "\n    metersPerUnit = 1"}), ("no collider", {"api": ""}),
                   ("two physics scenes", {"extra": '\n    def PhysicsScene "second"\n    {\n    }'}),
                   ("y up", {"up": "Y"})):
    v = {"up": "Z", "mpu": "", "api": API, "extra": "", **over}
    data = root / case.replace(" ", "_") / "data"
    src = data / "home_scenes" / "scenes" / "T_usd" / "start_result_navigation.usd"
    src.parent.mkdir(parents=True)
    src.write_text(STAGE % v)
    rel = os.path.relpath(src, data)
    import hashlib
    sha = hashlib.sha256(src.read_bytes()).hexdigest()
    pins = data.parent / "pins.json"
    pins.write_text(json.dumps({"files": {rel: {"sha256": sha, "bytes": src.stat().st_size}}}))
    release = data.parent / "store" / "grscenes" / "4760b903"
    release.mkdir(parents=True)
    os.symlink(data, release / "_data")
    inputs = data.parent / "inputs.json"
    inputs.write_text(json.dumps({"scene": "grscenes:home_T", "repo": "InternRobotics/GRScenes", "revision": "r",
                                  "pins_sha256": "p", "source_sha256": sha}))
    stage = release / "home_T" / "stage" / "stage.usd"
    record = release / "home_T" / "stage.json"
    common = ["--data", str(release / "_data"), "--pins", str(pins)]
    p = subprocess.run([sys.executable, "-I", "-B", maker, "make", "--source", f"../../_data/{rel}", "--out",
                        str(stage), "--record", str(record), "--inputs", str(inputs), *common],
                       capture_output=True, text=True)
    res = {"exit": p.returncode, "refused": [l for l in (p.stdout + p.stderr).splitlines() if "refused" in l][-1:]}
    if p.returncode == 0:
        rec = json.loads(record.read_text())
        st = Usd.Stage.Open(str(stage))
        sm = st.GetPrimAtPath("/World/scene/Meshes/Base/ground/model_g_0/Instance/SM")
        world = UsdGeom.Xformable(sm).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        corner = world.Transform(Gf.Vec3d(100, 0, 0))
        verify = [sys.executable, "-I", "-B", maker, "verify", "--stage", str(stage), "--record", str(record), *common]
        ok = subprocess.run(verify, capture_output=True, text=True)
        stage.write_text(stage.read_text().replace("prepend references", "prepend  references"))
        tampered = subprocess.run(verify, capture_output=True, text=True)
        res.update(scale=rec["frame"]["scale"], corner=[round(c, 6) for c in corner],
                   physics=rec["check"]["physics_scenes"], colliders=rec["check"]["colliders"]["prims"],
                   meshes=rec["check"]["colliders"]["meshes"],
                   bare=rec["check"]["colliders"]["meshes_under_no_collider"],
                   mesh_merge=rec["check"]["colliders"]["mesh_merge"], verify_exit=ok.returncode,
                   tampered_exit=tampered.returncode,
                   tampered_says=json.loads(tampered.stdout.strip().splitlines()[-1])["problems"][:1])
    out[case] = res
print(json.dumps(out))
'''


def _usd_python():
    """This test's Python when it has pxr (the reference venv: scripts/setup.sh installs the lock's usd-core), else
    the one ``MAPNAV_USD_PYTHON`` names; a run with neither fails, naming why (it is never skipped)."""
    for py in (sys.executable, os.environ.get("MAPNAV_USD_PYTHON")):
        if py and subprocess.run([py, "-I", "-B", "-c", "import pxr"], capture_output=True).returncode == 0:
            return py
    pytest.fail("needs a Python with pxr: this one (scripts/setup.sh installs usd-core) or MAPNAV_USD_PYTHON")


def test_the_real_maker_puts_the_publisher_s_centimetre_stage_in_metres_and_refuses_an_unfinished_one(tmp_path):
    p = subprocess.run([_usd_python(), "-I", "-B", "-c", REAL_MAKER, str(grscenes.MAKER), str(tmp_path)],
                       capture_output=True, text=True, cwd=str(tmp_path), timeout=600)
    assert p.returncode == 0, p.stderr[-1500:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    cm = got["cm"]
    assert cm["exit"] == 0 and cm["scale"] == 0.01 and cm["corner"] == [1.0, 0.0, 0.0]       # 100 cm is 1 m
    assert cm["physics"] == ["/World/scene/physicsScene"] and (cm["colliders"], cm["mesh_merge"]) == (1, 1)
    assert cm["meshes"] == 2 and cm["bare"] == ["/World/scene/__default_setting/SM_Sphere"]     # the sky: no model
    assert cm["verify_exit"] == 0 and cm["tampered_exit"] == 1
    assert cm["tampered_says"] == ["the layer is not the rule's for its recorded inputs"]
    assert got["metres"]["exit"] == 0 and got["metres"]["scale"] == 1.0
    assert "1 meshes of the scene's models have no collider" in got["no collider"]["refused"][0]
    assert "holds 2 active physics scenes, not one" in got["two physics scenes"]["refused"][0]
    assert "up axis Y; the rule takes a Z-up stage" in got["y up"]["refused"][0]


REACH_MAKER = r'''
"""The real maker on a stage of the publisher's layout that reaches a model, and the model its texture, through the
release's links: made from a good copy; refused with the scene's link left as a file, with the model's Materials link
gone, and with a transform on the publisher's default prim. Prints one JSON summary."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
maker, root = sys.argv[1], Path(sys.argv[2])
STAGE = """#usda 1.0
(
    defaultPrim = "Root"
    upAxis = "Z"
)
def Xform "Root"
{%s
    def Scope "Meshes"
    {
        def Xform "Base"
        {
            def Xform "ground"
            {
                def Xform "model_g_0" (
                    prepend references = @./models/g/instance.usd@
                )
                {
                }
            }
        }
    }
    def PhysicsScene "physicsScene"
    {
    }
}
"""
MODEL = """#usda 1.0
(
    defaultPrim = "model"
)
def Xform "model"
{
    def Xform "Instance" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        uniform token physics:approximation = "none"
        def Mesh "SM"
        {
            point3f[] points = [(0, 0, 0), (100, 0, 0), (100, 100, 0)]
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            custom asset texture = @./Materials/t.png@
        }
    }
}
"""
MOVED = """
    double3 xformOp:translate = (1, 0, 0)
    uniform token[] xformOpOrder = ["xformOp:translate"]"""
out = {}
GONE = "custom asset texture = @./Materials/t.png@\n            custom asset eyes = @./Materials/gone.jpg@"
for case in ("good", "link as a file", "no materials link", "transform on the default prim",
             "unpublished as the golden says", "unpublished not as the golden says"):
    data = root / case.replace(" ", "_") / "data"
    hs = data / "home_scenes"
    (hs / "scenes" / "T_usd").mkdir(parents=True)
    (hs / "models" / "g").mkdir(parents=True)
    (hs / "Materials").mkdir()
    (hs / "Materials" / "t.png").write_bytes(b"a texture")
    rels = ["home_scenes/scenes/T_usd/start_result_navigation.usd", "home_scenes/models/g/instance.usd",
            "home_scenes/Materials/t.png"]
    (data / rels[0]).write_text(STAGE % (MOVED if case.startswith("transform") else ""))
    (data / rels[1]).write_text(MODEL.replace("custom asset texture = @./Materials/t.png@", GONE)
                                if case.startswith("unpublished") else MODEL)
    os.symlink("../../models", hs / "scenes" / "T_usd" / "models")
    os.symlink("../../Materials", hs / "models" / "g" / "Materials")
    if case == "link as a file":
        (hs / "scenes" / "T_usd" / "models").unlink()
        (hs / "scenes" / "T_usd" / "models").write_text("../../models")
    if case == "no materials link":
        (hs / "models" / "g" / "Materials").unlink()
    pins = data.parent / "pins.json"
    pins.write_text(json.dumps({"files": {r: {"sha256": hashlib.sha256((data / r).read_bytes()).hexdigest()}
                                          for r in rels}}))
    reached = data.parent / "reached.json"
    unpublished = {"./Materials/gone.jpg": 1 if case == "unpublished as the golden says" else 2}
    reached.write_text(json.dumps({"relative_to": "home_scenes/scenes/T_usd", "assets": ["models/g/Materials/t.png"],
                                   "layers": ["models/g/instance.usd", "start_result_navigation.usd"],
                                   **({"unpublished": unpublished} if case.startswith("unpublished") else {})}))
    release = data.parent / "store" / "grscenes" / "4760b903"
    release.mkdir(parents=True)
    os.symlink(data, release / "_data")
    inputs = data.parent / "inputs.json"
    inputs.write_text(json.dumps({"scene": "grscenes:home_T", "repo": "InternRobotics/GRScenes", "revision": "r",
                                  "pins_sha256": "p", "source_sha256": "s"}))
    stage = release / "home_T" / "stage" / "stage.usd"
    record = release / "home_T" / "stage.json"
    p = subprocess.run([sys.executable, "-I", "-B", maker, "make", "--source", f"../../_data/{rels[0]}", "--out",
                        str(stage), "--record", str(record), "--inputs", str(inputs), "--data", str(release / "_data"),
                        "--pins", str(pins), "--reached", str(reached)], capture_output=True, text=True)
    res = {"exit": p.returncode, "refused": [l for l in (p.stdout + p.stderr).splitlines() if "refused" in l][-1:],
           "stage_folder": sorted(x.name for x in stage.parent.iterdir()) if stage.parent.is_dir() else None,
           "beside": sorted(x.name for x in stage.parent.parent.iterdir()) if stage.parent.parent.is_dir() else None}
    if p.returncode == 0:
        check = json.loads(record.read_text())["check"]
        res.update(reached=check["reached"], assets=check["assets"], colliders=check["colliders"]["prims"])
    out[case] = res
print(json.dumps(out))
'''


def test_the_real_maker_checks_that_the_stage_reaches_the_publishers_files_as_published(tmp_path):
    """The composed stage must compose every pinned layer and resolve every asset an attribute names to a pinned
    file, by the paths the golden of what it reaches names (through the release's links): a link left as a file, or a
    model's Materials link gone, is refused though every pinned file is there. A transform on the publisher's default
    prim is refused (the rule's scale would replace it). The layer is written beside its folder first, so the folder
    holds the layer alone."""
    p = subprocess.run([_usd_python(), "-I", "-B", "-c", REACH_MAKER, str(grscenes.MAKER), str(tmp_path)],
                       capture_output=True, text=True, cwd=str(tmp_path), timeout=600)
    assert p.returncode == 0, p.stderr[-1500:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    good = got["good"]
    scene = "home_scenes/scenes/T_usd"
    assert good["exit"] == 0 and good["reached"] == {
        "layers": [f"{scene}/models/g/instance.usd", f"{scene}/start_result_navigation.usd"],
        "assets": [f"{scene}/models/g/Materials/t.png"], "unpublished": {}}
    assert good["assets"] == {"values": 1, "files": 1} and good["colliders"] == 1
    assert good["stage_folder"] == ["stage.usd"] and good["beside"] == ["stage", "stage.json"]
    flat = got["link as a file"]["refused"][0]
    assert "1 pinned layers are not composed: ['home_scenes/models/g/instance.usd']" in flat
    assert "the layers the stage reaches are not the golden's: 0 not in it [], 1 of it not reached" in flat
    assert "the assets the stage reaches are not the golden's: 0 not in it [], 1 of it not reached" in flat
    assert ("1 asset values resolve to no file: ['/World/scene/Meshes/Base/ground/model_g_0/Instance/SM.texture "
            "./Materials/t.png']") in got["no materials link"]["refused"][0]
    moved = got["transform on the default prim"]
    assert "the publisher's default prim /Root has a transform of its own" in moved["refused"][0]
    assert moved["exit"] != 0 and moved["stage_folder"] is None
    named = got["unpublished as the golden says"]                  # a value no file answers, as the golden names it
    assert named["exit"] == 0 and named["reached"]["unpublished"] == {"./Materials/gone.jpg": 1}
    assert named["assets"] == {"values": 2, "files": 1}
    other = got["unpublished not as the golden says"]["refused"][0]
    assert ("the asset values the golden names unpublished are not the stage's: the golden "
            "{'./Materials/gone.jpg': 2}, the stage {'./Materials/gone.jpg': 1}") in other


@pytest.mark.parametrize("scene", sorted({**PHASE1, **PHASE2}))
def test_the_phase1_homes_pin_their_published_stage_and_every_listed_file_the_release_holds(scene):
    """The homes of the Phase-1 test areas I24 and I36 and of the Phase-2 test area I35: the stage as published, every
    file their metadata.json lists held by the release (none listed and not released), each pin checked against the
    release's CRC-32, and a stage that reaches only pinned files (nothing unpublished)."""
    stage_sha, n = {**PHASE1, **PHASE2}[scene]
    doc = grscenes.pins(scene)
    kind, sid = scene.split("_", 1)
    assert doc["stage"] == f"{kind}_scenes/scenes/{sid}_usd/{grscenes.STAGE}" and doc["scene"] == scene
    assert doc["files"][doc["stage"]]["sha256"] == stage_sha and len(doc["files"]) == n
    assert "listed_not_released" not in doc and doc["release"]["revision"] == grscenes.RELEASE["revision"]
    assert all(len(f["crc32"]) == 8 for f in doc["files"].values())
    assert grscenes.reached(scene)["unpublished"] == {}
