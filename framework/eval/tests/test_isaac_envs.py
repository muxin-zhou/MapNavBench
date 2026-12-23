"""The Isaac Sim environments' source (``mapnav_eval.scenes.isaac_envs``): the pinned Office of area N02, the form of
its pins and of its openings list (the doors its layer opens), the catalog without data, the fetch from the
publisher's server (a stand-in server: no network), every input checked against its pin before anything is made, the
layer made once and its stage identity the same from any store, the data link, a remote site's copy, the refusal of
starts (all with a stand-in maker: no pxr), and the real maker on small stages of the publisher's convention (only
where a Python with pxr is at hand: this one, or the one ``MAPNAV_USD_PYTHON`` names for the tests). CPU."""
import dataclasses
import hashlib
import io
import json
import os
import subprocess
import sys
import urllib.error
from pathlib import Path
from urllib.parse import unquote

import pytest

from mapnav_eval import paths, scenes as sc
from mapnav_eval.provenance import file_sha256, stage_identity
from mapnav_eval.scenes import SceneEnv, isaac_envs, isaac_envs_stage

ROOT = paths.require_repo()
OFFICE_STAGE = "Assets/Isaac/5.1/Isaac/Environments/Office/office.usd"
# the published Office stage: the bytes MapLadder's export of area N02 opened (its label overlay's source_root_sha256)
OFFICE_SHA256 = "32b83ba60d0b12d953ed693bb1c2ab8c51332defc4bbb8240eced5ad2e2ce8d0"
# the Office's stage identity on every machine since its ambient light was declared (4 Nov 2026; its doors opened on 3
# Nov): the layer alone in its folder
OFFICE_IDENTITY = "b613c3afa5fff536c87df7a908e8b4e54cc39b9d2c6561f7346ee08b5c704f66"
GRID = "Assets/Isaac/5.1/Isaac/Environments/Office/Materials/Textures/T_Default_Material_Grid_"
TEST = "test"
BASE = "Assets/Isaac/5.1/Isaac/Environments/Test"
FILES = {f"{BASE}/test.usd": ("layer", b"#usda 1.0\n(the publisher's stage)\n"),
         f"{BASE}/Props/p.usd": ("layer", b"a prop"),
         f"{BASE}/Materials/t.png": ("asset", b"a texture"),
         f"{BASE}/Materials/m.mdl": ("asset", b"mdl 1.6;\nimport .::Base::*;\n"),
         f"{BASE}/Materials/Base.mdl": ("module", b"mdl 1.6;\n")}
QUIET = dict(log=lambda *_: None)


def test_the_pinned_office_names_every_file_by_sha256_with_its_role_and_the_servers_own_checksum():
    doc = isaac_envs.pins("office")
    assert isaac_envs.pinned_ids() == ["office"] and doc["scene"] == "office" and doc["stage"] == OFFICE_STAGE
    assert doc["files"][OFFICE_STAGE]["sha256"] == OFFICE_SHA256
    assert doc["release"]["server"] == isaac_envs.RELEASE["server"] and "x-amz-checksum-crc64nvme" in doc["checked"]
    roles = {r: sorted(k for k, v in doc["files"].items() if v["role"] == r) for r in isaac_envs_stage.ROLES}
    assert [len(doc["files"])] + [len(roles[r]) for r in isaac_envs_stage.ROLES] == [905, 543, 357, 3, 2]
    assert "Assets/Isaac/5.1/NVIDIA/Assets/Skies/Clear/sunflowers_4k.hdr" in roles["asset"]   # the dome light's sky
    assert roles["texture"] == [f"{GRID}M.png", f"{GRID}N.png"]       # named only in WorldGridMaterial.mdl's body
    assert [k.rsplit("/", 1)[1] for k in roles["module"]] == ["OmniUe4Base.mdl", "OmniUe4Function.mdl",
                                                              "OmniUe4Translucent.mdl"]
    for key, pin in doc["files"].items():
        assert key.startswith("Assets/Isaac/5.1/") and ".." not in key.split("/"), key
        assert len(pin["sha256"]) == 64 and int(pin["sha256"], 16) >= 0 and isinstance(pin["bytes"], int), key
        assert len(pin["crc64nvme"]) == 12 and pin["etag"], key            # base64 of 8 bytes; the server's ETag
    assert isaac_envs.rule() == isaac_envs_stage.RULE
    with pytest.raises(sc.SceneError, match="has no pins in this checkout"):
        isaac_envs.pins("hospital")
    with pytest.raises(sc.SceneError, match="has no pins in this checkout"):
        isaac_envs.pins("../office")


def test_the_offices_openings_are_its_47_doors_whole_and_its_floating_cup_with_the_rule_and_its_source():
    """The doors the Office's layer deactivates, leaf and frame: the 36 the MapLadder export of area N02 classes as
    door and the publisher's 11 other door blueprints; and one scene defect the same way, the cup whose collider
    floats 0.59 to 0.69 m up with no mesh under it (fw-62: the point was refused under it where the free floor stands
    free); the list carries its rule and where it comes from, and its sha256 is an input of the stage."""
    doc = isaac_envs.openings("office")
    assert doc["schema"] == isaac_envs_stage.OPENINGS_SCHEMA and doc["scene"] == "office"
    prims = doc["prims"]
    assert len(prims) == 48 == len(set(prims)) and prims == sorted(prims) and "/" not in "".join(prims)
    doors = [p for p in prims if p != "SM_PlasticCup8_199"]
    assert len(doors) == 47 and sum(p.startswith("BP_") for p in doors) == 45
    assert {"SM_DoorEntrance_door_L", "SM_DoorEntrance_door_R_6", "BP_ToiletDoor_511"} <= set(doors)
    assert "leaf and frame" in doc["rule"] and "the 36 the MapLadder export" in doc["source"]
    assert "SM_PlasticCup8_199, a cup's collider floating 0.59 to 0.69 m up" in doc["rule"]
    assert isaac_envs.expected_inputs("office")["openings_sha256"] == file_sha256(isaac_envs.OPENINGS / "office.json")
    assert isaac_envs.openings("hospital") is None


def test_the_pins_ship_with_a_non_editable_install():
    """Every scene's pins and openings list are package data, so a non-editable install offers the scene too
    (pyproject.toml)."""
    text = (ROOT / "framework" / "eval" / "pyproject.toml").read_text()
    assert '"scenes/isaac_envs_pins/*.json"' in text and '"scenes/isaac_envs_openings/*.json"' in text
    assert all(p.suffix == ".json" for d in (isaac_envs.PINS, isaac_envs.OPENINGS) for p in d.iterdir())


def test_without_its_data_the_scene_is_listed_missing_and_every_request_says_what_to_set(tmp_path):
    env = SceneEnv(store=tmp_path / "store", repo=ROOT)
    [row] = isaac_envs.scenes(env)
    assert (row.name, row.state, row.manifest) == ("isaac_envs:office", "missing", None)
    assert "isaac_envs_data is not set" in row.problems[0] and "isaac_envs.data" in row.problems[0]
    assert isaac_envs.catalog_problems(env) == row.problems
    assert sc.get("isaac_envs:office", env).state == "missing"
    with pytest.raises(sc.SceneError, match="isaac_envs.data"):
        sc.prepare("isaac_envs:office", env, **QUIET)
    with pytest.raises(sc.SceneError, match="isaac_envs.data"):
        sc.fetch("isaac_envs", env)
    with pytest.raises(sc.SceneError, match="ship no episodes"):
        sc.starts("isaac_envs:office", env)
    nowhere = dataclasses.replace(env, isaac_envs_data=tmp_path / "nowhere")
    assert "is not a folder" in isaac_envs.scenes(nowhere)[0].problems[0]
    assert not (tmp_path / "store").exists()


FAKE_MAKER = r'''
"""A stand-in for isaac_envs_stage.py without pxr: the real layer text, a record of fixed check facts."""
import argparse, hashlib, json, sys
from pathlib import Path
sys.path.insert(0, {stage_dir!r})
import isaac_envs_stage as real
ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
for name, keys in (("make", ("source", "out", "record", "inputs", "data", "pins", "openings")),
                   ("verify", ("stage", "record", "data", "pins", "openings"))):
    q = sub.add_parser(name)
    for k in keys:
        q.add_argument("--" + k)
a = ap.parse_args()
with open({calls!r}, "a") as f:
    f.write(a.cmd + "\n")
opened = real.openings_of(json.loads(Path(a.openings).read_text())) if a.openings else []
if a.cmd == "make":
    inputs = json.loads(Path(a.inputs).read_text())
    out = Path(a.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(real.layer_text(a.source, inputs, True, opened))
    check = {{"problems": [], "composition": {{"digest": "d" * 64, "prims": 7}}, "physics_scenes": [real.PHYSICS],
             "colliders": {{"prims": 2, "approximations": {{"none": 2}}}}, "lights": {{"SphereLight": 1}}}}
    rec = {{"schema": real.SCHEMA, "rule": real.RULE, "inputs": inputs,
           "source": {{"stage": a.source, "physics_scene_added": real.PHYSICS,
                      "openings": {{"prims": len(opened), "colliders_taken_out": len(opened)}}}},
           "frame": {{"scene_prim": real.SCENE, "scale": 1.0}},
           "stage": {{"file": out.name, "sha256": hashlib.sha256(out.read_bytes()).hexdigest()}}, "check": check}}
    Path(a.record).write_text(json.dumps(rec))
    print(json.dumps({{"stage_sha256": rec["stage"]["sha256"]}}))
else:
    rec = json.loads(Path(a.record).read_text())
    ok = Path(a.stage).read_text() == real.layer_text(rec["source"]["stage"], rec["inputs"], True, opened)
    print(json.dumps({{"ok": ok, "problems": [] if ok else ["the layer is not the rule's"], "digest": "d" * 64,
                      "prims": 7, "layers": 2, "usd": "stand-in"}}))
    sys.exit(0 if ok else 1)
'''


def _data(root: Path) -> Path:
    """A stand-in copy of the server's layout with one environment, ``test``."""
    data = root / "isaac_envs_data"
    for key, (_, body) in FILES.items():
        (data / key).parent.mkdir(parents=True, exist_ok=True)
        (data / key).write_bytes(body)
    return data


def _write_pins(pins_dir: Path, server: str = isaac_envs.RELEASE["server"], changed=None) -> Path:
    files = {k: {"sha256": hashlib.sha256(b).hexdigest(), "bytes": len(b), "crc64nvme": "AAAAAAAAAAA=", "etag": "e",
                 "role": role} for k, (role, b) in FILES.items()}
    if changed:
        files[changed]["sha256"] = "0" * 64
    doc = {"schema": isaac_envs.PINS_SCHEMA, "scene": TEST, "stage": f"{BASE}/test.usd",
           "release": {"server": server, "root": "Assets/Isaac/5.1"}, "files": files}
    pins_dir.mkdir(exist_ok=True)
    path = pins_dir / f"{TEST}.json"
    path.write_text(json.dumps(doc, indent=1, sort_keys=True) + "\n")
    return path


@pytest.fixture
def ie(tmp_path, monkeypatch):
    """The stand-in data, its pins in place of the checkout's, the stand-in maker, and an env per store."""
    data = _data(tmp_path)
    _write_pins(tmp_path / "pins")
    calls = tmp_path / "maker_calls.txt"
    maker = tmp_path / "maker" / "isaac_envs_stage.py"
    maker.parent.mkdir()
    maker.write_text(FAKE_MAKER.format(stage_dir=str(isaac_envs.MAKER.parent), calls=str(calls)))
    monkeypatch.setattr(isaac_envs, "PINS", tmp_path / "pins")
    monkeypatch.setattr(isaac_envs, "MAKER", maker)
    (tmp_path / "openings").mkdir()                              # the stand-in scene opens no door unless a test
    monkeypatch.setattr(isaac_envs, "OPENINGS", tmp_path / "openings")       # writes its list

    def env(store, where=data):
        return SceneEnv(store=store, repo=ROOT, isaac_envs_data=where, isaac_envs_usd_python=sys.executable)
    return dataclasses.make_dataclass("IE", ["data", "env", "calls"])(data, env, calls)


def _made(calls: Path) -> int:
    return calls.read_text().split().count("make") if calls.exists() else 0


def test_the_stage_is_made_once_names_no_machine_path_and_has_one_identity_from_any_store(ie, tmp_path):
    env_a, env_b = ie.env(tmp_path / "store_a"), ie.env(tmp_path / "deeper" / "store_b")
    assert isaac_envs.scenes(env_a)[0].state == "needs prepare"
    man_a = Path(sc.prepare(f"isaac_envs:{TEST}", env_a, **QUIET))
    man_b = Path(sc.prepare(f"isaac_envs:{TEST}", env_b, **QUIET))
    a, b = json.loads(man_a.read_text()), json.loads(man_b.read_text())
    stage = isaac_envs.stage_path(env_a, TEST)
    assert a["isaac_stage"] == str(stage) and sorted(p.name for p in stage.parent.iterdir()) == ["stage.usd"]
    assert "mdl_search_paths" not in a and "start_allowance" not in a      # the server's layout needs no search path
    text = stage.read_text()
    assert str(tmp_path) not in text and f"@../../_data/{BASE}/test.usd@" in text
    assert 'def PhysicsScene "physicsScene"' in text and "xformOp" not in text   # no transform of ours
    assert text == isaac_envs.stage_path(env_b, TEST).read_text()                  # the same bytes in both stores
    ident = a["mapnav_scene"]["stage_identity"]
    assert ident == b["mapnav_scene"]["stage_identity"] == stage_identity(stage)["stage_sha256"]
    assert a["mapnav_scene"]["relocated_to"] == f"{isaac_envs.release_dir(env_a)}/"
    scene = a["mapnav_scene"]
    assert scene["scene"] == f"isaac_envs:{TEST}" and scene["release"]["server"] == isaac_envs.RELEASE["server"]
    assert scene["publisher"]["by"].startswith("NVIDIA") and "physics scene" in scene["publisher"]["ours"]
    assert scene["rule"] == isaac_envs_stage.RULE
    assert scene["inputs"]["pins_sha256"] == file_sha256(isaac_envs.PINS / f"{TEST}.json")
    assert scene["inputs"]["openings_sha256"] == "none" and scene["openings"] == {"prims": 0,
                                                                                 "colliders_taken_out": 0}
    assert 'string openings_sha256 = "none"' in text and "active = false" not in text
    prepared = json.loads((isaac_envs.scene_dir(env_a, TEST) / "prepared.json").read_text())
    assert prepared["inputs_checked"] == {"files": 5, "by": "sha256", "bytes": sum(len(b) for _, b in FILES.values()),
                                         "roles": {"layer": 2, "asset": 2, "module": 1, "texture": 0}}
    assert _made(ie.calls) == 2
    sc.prepare(f"isaac_envs:{TEST}", env_a, **QUIET)                                # inputs unchanged: checked only
    assert _made(ie.calls) == 2 and ie.calls.read_text().split().count("verify") == 3
    [row] = isaac_envs.scenes(env_a)
    assert row.state == "ready" and row.manifest == str(man_a) and row.info["stage_identity"] == ident
    (isaac_envs.PINS / f"{TEST}.json").write_text((isaac_envs.PINS / f"{TEST}.json").read_text() + "\n")
    assert "changed since its check" in isaac_envs.scenes(env_a)[0].problems[0]
    sc.prepare(f"isaac_envs:{TEST}", env_a, **QUIET)
    assert _made(ie.calls) == 3
    assert json.loads(man_a.read_text())["mapnav_scene"]["stage_identity"] != ident     # the layer names the pins


def test_a_scenes_openings_list_deactivates_its_doors_and_is_an_input_of_its_stage(ie, tmp_path):
    """The doors a scene's openings list names are deactivated by overs in the layer, the manifest says how many,
    and another list is another stage; a list of another form is refused before anything is made."""
    env = ie.env(tmp_path / "store")
    listed = isaac_envs.OPENINGS / f"{TEST}.json"
    doc = {"schema": isaac_envs_stage.OPENINGS_SCHEMA, "scene": TEST, "rule": "every door, leaf and frame",
           "source": "a test", "prims": ["BP_Door_2", "BP_Door_1/SM_Leaf"]}
    listed.write_text(json.dumps(doc))
    man = json.loads(Path(sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)).read_text())
    layer = isaac_envs.stage_path(env, TEST).read_text()
    assert layer.index('over "BP_Door_1"') < layer.index('over "SM_Leaf" (') < layer.index('over "BP_Door_2" (')
    assert layer.count("active = false") == 2 and man["mapnav_scene"]["openings"]["prims"] == 2
    assert man["mapnav_scene"]["inputs"]["openings_sha256"] == file_sha256(listed)
    ident = man["mapnav_scene"]["stage_identity"]
    listed.write_text(json.dumps({**doc, "prims": ["BP_Door_2"]}))
    assert "changed since its check" in isaac_envs.scenes(env)[0].problems[0]
    again = json.loads(Path(sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)).read_text())
    assert again["mapnav_scene"]["stage_identity"] != ident and again["mapnav_scene"]["openings"]["prims"] == 1
    made = _made(ie.calls)
    for prims, words in ((["BP_Door_1", "BP_Door_1/SM_Leaf"], "inside other ones"), (["A", "A"], "twice"),
                         (["a b"], "plain prim names"), ([], "not the openings list")):
        listed.write_text(json.dumps({**doc, "prims": prims}))
        with pytest.raises(sc.SceneError, match=words):
            sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)
    assert _made(ie.calls) == made


def test_a_scene_may_declare_the_start_its_server_may_take(ie, tmp_path, monkeypatch):
    env = ie.env(tmp_path / "store")
    assert "start_allowance" not in json.loads(Path(sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)).read_text())
    longer = {"server_ready_s": 900.0, "source": "a slower machine"}
    monkeypatch.setattr(isaac_envs, "START_ALLOWANCE", {TEST: longer})
    assert "changed since its check" in isaac_envs.scenes(env)[0].problems[0]
    made = _made(ie.calls)
    assert json.loads(Path(sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)).read_text())["start_allowance"] == longer
    assert _made(ie.calls) == made and isaac_envs.scenes(env)[0].state == "ready"      # the stage is not made again


def test_a_scenes_render_settings_go_to_its_manifest_and_are_an_input_of_its_layer(ie, tmp_path, monkeypatch):
    """The Office's ambient light is its publisher's render setting, which our layer's reference leaves without effect:
    a scene declares it (``RENDER_SETTINGS``), its manifest carries it for the backend, and its sha256 is an input of
    the layer, so a change of it is another stage identity."""
    assert isaac_envs.render_settings("office") == {"/rtx/sceneDb/ambientLightIntensity": 1.0}
    env = ie.env(tmp_path / "store")
    man = json.loads(Path(sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)).read_text())
    assert "render_settings" not in man and man["mapnav_scene"]["inputs"]["render_settings_sha256"] == "none"
    assert "run_lights" not in man                                     # T18: a BIM stage's only
    lit = {"/rtx/sceneDb/ambientLightIntensity": 1.0}
    monkeypatch.setattr(isaac_envs, "RENDER_SETTINGS", {TEST: lit})
    assert "changed since its check" in isaac_envs.scenes(env)[0].problems[0]
    made = _made(ie.calls)
    again = json.loads(Path(sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)).read_text())
    assert again["render_settings"] == lit and _made(ie.calls) == made + 1          # the layer made again
    assert again["mapnav_scene"]["inputs"]["render_settings_sha256"] == isaac_envs.render_settings_sha256(TEST) == \
        hashlib.sha256(b'{"/rtx/sceneDb/ambientLightIntensity":1.0}').hexdigest()
    assert again["mapnav_scene"]["stage_identity"] != man["mapnav_scene"]["stage_identity"]
    [row] = isaac_envs.scenes(env)
    assert row.state == "ready" and row.info["render_settings"] == lit


def test_every_input_is_checked_against_its_pin_before_anything_is_made(ie, tmp_path):
    env = ie.env(tmp_path / "store")
    prop = ie.data / BASE / "Props" / "p.usd"
    prop.write_bytes(b"A prop")                                                     # the same size, other bytes
    with pytest.raises(sc.SceneError, match=f"not as pinned: \\['sha256 differs {BASE}/Props/p.usd'\\]"):
        sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)
    prop.write_bytes(b"a longer prop")
    assert isaac_envs.scenes(env)[0].problems[0] == f"not as pinned: size differs {BASE}/Props/p.usd"
    prop.unlink()
    with pytest.raises(sc.SceneError, match=f"missing {BASE}/Props/p.usd"):
        sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)
    assert _made(ie.calls) == 0 and not isaac_envs.scene_dir(env, TEST).exists()


class _Server:
    """A stand-in for NVIDIA's public asset server: ``urlopen`` answering from a dict of keys (no network), counting
    what was asked and refusing any credential."""

    def __init__(self, files):
        self.files, self.asked = dict(files), []

    def urlopen(self, req, timeout=None):
        assert not any(k.lower() in ("authorization", "cookie") for k in req.headers), req.headers
        prefix = isaac_envs.RELEASE["server"] + "/"
        assert req.full_url.startswith(prefix)
        key = unquote(req.full_url[len(prefix):])
        self.asked.append(key)
        if key not in self.files:
            raise urllib.error.HTTPError(req.full_url, 404, "Not Found", {}, None)
        return io.BytesIO(self.files[key])


def test_fetch_takes_each_pinned_file_from_the_server_checked_against_its_pin_and_never_overwrites(ie, tmp_path,
                                                                                                    monkeypatch):
    server = _Server({k: b for k, (_, b) in FILES.items()})
    monkeypatch.setattr(isaac_envs.urllib.request, "urlopen", server.urlopen)
    empty = tmp_path / "empty_data"
    empty.mkdir()
    rec = sc.fetch("isaac_envs", ie.env(tmp_path / "store", empty), log=lambda *_: None)
    assert (rec["files"], rec["fetched"], rec["kept"]) == (5, 5, 0) and sorted(server.asked) == sorted(FILES)
    assert all((empty / k).read_bytes() == b for k, (_, b) in FILES.items())
    rec = sc.fetch("isaac_envs", ie.env(tmp_path / "store", empty), scene_ids=[TEST], log=lambda *_: None)
    assert (rec["fetched"], rec["kept"]) == (0, 5) and len(server.asked) == 5           # all there: nothing asked
    (empty / BASE / "Materials" / "t.png").write_bytes(b"another texture")
    with pytest.raises(sc.SceneError, match="are not as pinned and are not overwritten"):
        sc.fetch("isaac_envs", ie.env(tmp_path / "store", empty), log=lambda *_: None)
    assert (empty / BASE / "Materials" / "t.png").read_bytes() == b"another texture"
    (empty / BASE / "Materials" / "t.png").unlink()
    server.files[f"{BASE}/Materials/t.png"] = b"a texture, changed on the server"
    with pytest.raises(sc.SceneError, match="is not its pin"):
        sc.fetch("isaac_envs", ie.env(tmp_path / "store", empty), log=lambda *_: None)
    assert not (empty / BASE / "Materials" / "t.png").exists()                      # a wrong download never lands
    del server.files[f"{BASE}/Materials/t.png"]
    with pytest.raises(sc.SceneError, match="answers HTTP 404"):
        sc.fetch("isaac_envs", ie.env(tmp_path / "store", empty), log=lambda *_: None)


def test_a_remote_sites_copy_is_checked_against_the_pins_its_stage_was_made_with(ie, tmp_path):
    """A site never prepares: its copy of ``isaac_envs/<version>/`` (the layer, a ``_data`` link to its copy of the
    data) is checked file by file (``site_problems``, which ``scripts/remote/make_site_manifest.py`` asks; no pxr)."""
    import shutil
    env = ie.env(tmp_path / "store")
    manifest = json.loads(Path(sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)).read_text())
    site = tmp_path / "site" / "isaac_envs" / "5.1"
    shutil.copytree(isaac_envs.scene_dir(env, TEST), site / TEST)
    shutil.copytree(ie.data, tmp_path / "site_data")
    os.symlink(tmp_path / "site_data", site / "_data")
    assert isaac_envs.site_problems(manifest, site) == []
    (tmp_path / "site_data" / BASE / "Materials" / "t.png").write_bytes(b"A texture")
    assert isaac_envs.site_problems(manifest, site) == [
        f"not as pinned under {site / '_data'}: sha256 differs {BASE}/Materials/t.png"]
    stale = {**manifest, "mapnav_scene": {**manifest["mapnav_scene"], "inputs": {"pins_sha256": "0" * 64}}}
    assert "are not the ones its stage was made with" in isaac_envs.site_problems(stale, site)[0]
    other = {**manifest, "mapnav_scene": {"scene": "grscenes:home_X"}}
    assert isaac_envs.site_problems(other, site) == ["grscenes:home_X is not an isaac_envs scene"]


def test_the_data_link_is_never_silently_repointed(ie, tmp_path):
    env = ie.env(tmp_path / "store")
    sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)
    moved = ie.env(tmp_path / "store", _data(tmp_path / "other"))
    [row] = isaac_envs.scenes(moved)
    assert row.state == "needs prepare" and row.manifest is None and "leads to" in row.problems[0]
    with pytest.raises(sc.SceneError, match="remove it to re-point"):
        sc.prepare(f"isaac_envs:{TEST}", moved, **QUIET)
    (isaac_envs.release_dir(env) / "_data").unlink()
    assert isaac_envs.scenes(env)[0].state == "needs prepare"              # no link: the layer reaches nothing


def test_a_layer_edited_in_the_store_is_refused(ie, tmp_path):
    env = ie.env(tmp_path / "store")
    sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)
    stage = isaac_envs.stage_path(env, TEST)
    stage.write_text(stage.read_text().replace("physicsScene", "physicsScene2"))
    assert "changed since its check" in isaac_envs.scenes(env)[0].problems[0]
    with pytest.raises(sc.SceneError, match="the layer is not the rule's"):
        sc.prepare(f"isaac_envs:{TEST}", env, **QUIET)


def test_the_offices_stage_identity_stays_its_layer_alone(tmp_path):
    """The Office's stage identity is its layer's folder: the layer this rule writes for the Office's inputs as this
    checkout pins them (its physics scene ours: the published stage holds none; its 47 doors and its floating cup
    deactivated). A change
    here would be another stage for every run of area N02."""
    exp = isaac_envs.expected_inputs("office")
    stage = tmp_path / "stage" / "stage.usd"
    stage.parent.mkdir()
    doors = isaac_envs_stage.openings_of(isaac_envs.openings("office"))
    stage.write_text(isaac_envs_stage.layer_text(f"../../_data/{OFFICE_STAGE}", exp, True, doors))
    assert stage_identity(stage)["stage_sha256"] == OFFICE_IDENTITY


def test_the_layer_takes_plain_values_only_and_names_whose_physics_scene_it_is():
    inputs = {"scene": "isaac_envs:x", "server": "https://a.b", "version": "5.1", "pins_sha256": "p",
              "source_sha256": "s", "openings_sha256": "none", "render_settings_sha256": "none"}
    ours = isaac_envs_stage.layer_text("../../_data/x.usd", inputs, True)
    assert ours == isaac_envs_stage.layer_text("../../_data/x.usd", dict(reversed(list(inputs.items()))), True)
    assert 'def PhysicsScene "physicsScene"' in ours and 'string physics_scene = "ours"' in ours
    theirs = isaac_envs_stage.layer_text("../../_data/x.usd", inputs, False)
    assert "PhysicsScene" not in theirs and 'string physics_scene = "the publisher"' in theirs
    for bad in ({**inputs, "server": 'a"b'}, {**inputs, "scene": "x\ny"}):
        with pytest.raises(SystemExit, match="plain text"):
            isaac_envs_stage.layer_text("../../_data/x.usd", bad, True)
    with pytest.raises(SystemExit, match="plain text"):
        isaac_envs_stage.layer_text("../x@y.usd", inputs, True)
    with pytest.raises(SystemExit, match="plain text"):
        isaac_envs_stage.layer_text("../../_data/x.usd", inputs, True, ['a"b'])
    opened = isaac_envs_stage.layer_text("../../_data/x.usd", inputs, True, ["B/L", "A"])
    assert opened == isaac_envs_stage.layer_text("../../_data/x.usd", inputs, True, ["A", "B/L"])   # sorted
    assert opened.count("active = false") == 2 and 'over "B"\n' in opened and opened.count('over "') == 3
    for doc, words in (({"schema": "x", "prims": ["A"]}, "is mapnav.isaac_envs_openings/1"),
                       ({"schema": isaac_envs_stage.OPENINGS_SCHEMA, "prims": ["A", "A/B"]}, "inside other")):
        with pytest.raises(SystemExit, match=words):
            isaac_envs_stage.openings_of(doc)


REAL_MAKER = r'''
"""The real maker on small stages of the publisher's convention (metres, Z up, /Root, static triangle-mesh colliders,
no physics scene): made, checked, tampered with, and refused where the rule or the reach does not hold; a door (its own
layer, a collider) opened by an openings list; an MDL material that names a texture in its body. Prints one JSON
summary."""
import hashlib, json, os, subprocess, sys
from pathlib import Path
from pxr import Gf, Usd, UsdGeom
maker, root = sys.argv[1], Path(sys.argv[2])
BASE = "Assets/Isaac/5.1/Isaac/Environments/T"
STAGE = """#usda 1.0
(
    defaultPrim = "Root"%(mpu)s
    upAxis = "%(up)s"
)
def Xform "Root"
{
    def Xform "SM_Wall_1" (
        prepend references = @./Props/wall.usd@
    )
    {
        double3 xformOp:translate = (2, 3, 0)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Xform "BP_Door_1" (
        prepend references = @./Props/door.usd@
    )
    {
    }
    def Xform "Lamp"
    {
    }%(extra)s
}
"""
PROP = """#usda 1.0
(
    defaultPrim = "wall"
)
def Xform "wall"
{
    def Mesh "SM"%(api)s
    {
        point3f[] points = [(0, 0, 0), (1, 0, 0), (1, 0, 1)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        uniform token physics:approximation = "none"
        custom asset texture = @../Materials/%(texture)s@
    }
}
"""
DOOR = """#usda 1.0
(
    defaultPrim = "door"
)
def Xform "door"
{
    def Mesh "Leaf" (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )
    {
        point3f[] points = [(0, 5, 0), (1, 5, 0), (1, 5, 2)]
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        uniform token physics:approximation = "none"
    }
}
"""
API = """ (
        prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]
    )"""
PHYSICS = '\n    def PhysicsScene "physicsScene"\n    {\n    }'
NAMED = 'mdl 1.6;\nexport material M() = let { texture_2d t = texture_2d("./Textures/g.png"); } in material();\n'
out = {}
cases = (("good", {}), ("their physics scene", {"extra": PHYSICS}),
         ("two physics scenes", {"extra": PHYSICS + PHYSICS.replace('"physicsScene"', '"second"')}),
         ("centimetres", {"mpu": ""}), ("y up", {"up": "Y"}), ("no collider", {"api": "", "door_off": True}),
         ("texture not there", {"texture": "gone.png"}), ("a pinned asset not named", {"pin_extra": "x.png"}),
         ("an mdl import not pinned", {"mdl": "mdl 1.6;\nimport .::Missing::*;\n"}),
         ("doors opened", {"openings": ["BP_Door_1"]}),
         ("an opening not in the stage", {"openings": ["BP_Nope"]}),
         ("an opening with no collider", {"openings": ["Lamp"]}),
         ("an mdl texture pinned", {"texture": "m.mdl", "mdl": NAMED, "pin_texture": True}),
         ("an mdl texture not pinned", {"texture": "m.mdl", "mdl": NAMED}),
         ("a pinned texture named by no mdl", {"pin_texture": True}))
for case, over in cases:
    v = {"mpu": "\n    metersPerUnit = 1", "up": "Z", "extra": "", "api": API, "texture": "t.png", **over}
    data = root / case.replace(" ", "_") / "data"
    (data / BASE / "Props").mkdir(parents=True)
    (data / BASE / "Materials" / "Textures").mkdir(parents=True)
    (data / BASE / "t.usd").write_text(STAGE % v)
    (data / BASE / "Props" / "wall.usd").write_text(PROP % v)
    (data / BASE / "Props" / "door.usd").write_text(DOOR.replace(
        'prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"]', "") if v.get("door_off") else DOOR)
    (data / BASE / "Materials" / "t.png").write_bytes(b"a texture")
    (data / BASE / "Materials" / "x.png").write_bytes(b"another")
    (data / BASE / "Materials" / "Textures" / "g.png").write_bytes(b"a texture an MDL body names")
    (data / BASE / "Materials" / "m.mdl").write_text(v.get("mdl", "mdl 1.6;\n"))
    roles = {f"{BASE}/t.usd": "layer", f"{BASE}/Props/wall.usd": "layer", f"{BASE}/Props/door.usd": "layer"}
    roles[f"{BASE}/Materials/{'m.mdl' if v['texture'] == 'm.mdl' else 't.png'}"] = "asset"
    if "pin_extra" in v:
        roles[f"{BASE}/Materials/{v['pin_extra']}"] = "asset"
    if "mdl" in v and v["texture"] != "m.mdl":
        roles[f"{BASE}/Materials/m.mdl"] = "module"
    if v.get("pin_texture"):
        roles[f"{BASE}/Materials/Textures/g.png"] = "texture"
    pins = data.parent / "pins.json"
    pins.write_text(json.dumps({"files": {k: {"sha256": hashlib.sha256((data / k).read_bytes()).hexdigest(), "role": r}
                                          for k, r in roles.items()}}))
    release = data.parent / "store" / "isaac_envs" / "5.1"
    release.mkdir(parents=True)
    os.symlink(data, release / "_data")
    opened = []
    if "openings" in v:
        listed = data.parent / "openings.json"
        listed.write_text(json.dumps({"schema": "mapnav.isaac_envs_openings/1", "prims": v["openings"]}))
        opened = ["--openings", str(listed)]
    inputs = data.parent / "inputs.json"
    inputs.write_text(json.dumps({"scene": "isaac_envs:t", "server": "https://s", "version": "5.1", "pins_sha256": "p",
                                  "source_sha256": "s", "openings_sha256": hashlib.sha256(
                                      Path(opened[1]).read_bytes()).hexdigest() if opened else "none",
                                  "render_settings_sha256": "none"}))
    stage = release / "t" / "stage" / "stage.usd"
    record = release / "t" / "stage.json"
    common = ["--data", str(release / "_data"), "--pins", str(pins), *opened]
    p = subprocess.run([sys.executable, "-I", "-B", maker, "make", "--source", f"../../_data/{BASE}/t.usd", "--out",
                        str(stage), "--record", str(record), "--inputs", str(inputs), *common],
                       capture_output=True, text=True)
    res = {"exit": p.returncode, "refused": [l for l in (p.stdout + p.stderr).splitlines() if "refused" in l][-1:],
           "stage_folder": sorted(x.name for x in stage.parent.iterdir()) if stage.parent.is_dir() else None,
           "record": record.is_file()}
    if p.returncode == 0:
        rec = json.loads(record.read_text())
        st = Usd.Stage.Open(str(stage))
        sm = st.GetPrimAtPath("/World/scene/SM_Wall_1/SM")
        world = UsdGeom.Xformable(sm).ComputeLocalToWorldTransform(Usd.TimeCode.Default())
        corner = world.Transform(Gf.Vec3d(1, 0, 1))
        door = st.GetPrimAtPath("/World/scene/BP_Door_1")
        verify = [sys.executable, "-I", "-B", maker, "verify", "--stage", str(stage), "--record", str(record), *common]
        ok = subprocess.run(verify, capture_output=True, text=True)
        stage.write_text(stage.read_text().replace("prepend references", "prepend  references"))
        tampered = subprocess.run(verify, capture_output=True, text=True)
        res.update(added=rec["source"]["physics_scene_added"], physics=rec["check"]["physics_scenes"],
                   corner=[round(c, 6) for c in corner], colliders=rec["check"]["colliders"]["prims"],
                   reached=rec["check"]["reached"], verify_exit=ok.returncode, tampered_exit=tampered.returncode,
                   tampered_says=json.loads(tampered.stdout.strip().splitlines()[-1])["problems"][:1],
                   door_active=door.IsActive(), openings=rec["source"]["openings"],
                   inactive=rec["check"]["openings_inactive"])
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


def test_the_real_maker_keeps_the_publishers_frame_opens_the_listed_doors_and_checks_the_reach(tmp_path):
    p = subprocess.run([_usd_python(), "-I", "-B", "-c", REAL_MAKER, str(isaac_envs.MAKER), str(tmp_path)],
                       capture_output=True, text=True, cwd=str(tmp_path), timeout=600)
    assert p.returncode == 0, p.stderr[-1500:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    good = got["good"]
    assert good["exit"] == 0 and good["added"] == "/World/physicsScene" and good["physics"] == ["/World/physicsScene"]
    assert good["corner"] == [3.0, 3.0, 1.0]                     # the publisher's frame: (1, 0, 1) moved by (2, 3, 0)
    assert good["colliders"] == 2 and good["door_active"] and good["inactive"] == 0     # the wall and the door
    assert good["reached"] == {"layers": 3, "asset_values": 1, "asset_files": 1, "modules": 0, "mdl_textures": 0}
    assert good["openings"] == {"prims": 0, "colliders_taken_out": 0}
    assert good["stage_folder"] == ["stage.usd"]
    assert good["verify_exit"] == 0 and good["tampered_exit"] == 1
    assert good["tampered_says"] == ["the layer is not the rule's for its recorded inputs"]
    doors = got["doors opened"]                  # the door's layer is checked as published, though ours opens it
    assert doors["exit"] == 0 and doors["verify_exit"] == 0 and not doors["door_active"] and doors["inactive"] == 1
    assert doors["colliders"] == 1 and doors["openings"] == {"prims": 1, "colliders_taken_out": 1}
    assert doors["reached"]["layers"] == 3
    for case in ("an opening not in the stage", "an opening with no collider"):
        assert "prims of the openings list are not active prims of the publisher's stage" in got[case]["refused"][0]
    theirs = got["their physics scene"]
    assert theirs["exit"] == 0 and theirs["added"] is None and theirs["physics"] == ["/World/scene/physicsScene"]
    assert "holds 2 physics scenes" in got["two physics scenes"]["refused"][0]
    assert "authors metersPerUnit None" in got["centimetres"]["refused"][0]
    assert "up axis Y" in got["y up"]["refused"][0]
    assert "the stage carries no collider" in got["no collider"]["refused"][0]
    assert "1 asset values resolve to no file" in got["texture not there"]["refused"][0]
    assert "1 pinned assets are named by no attribute" in got["a pinned asset not named"]["refused"][0]
    mdl = got["an mdl import not pinned"]["refused"][0]
    assert "1 MDL imports are not pinned modules" in mdl                   # .::Missing:: is no pinned module
    assert "1 pinned modules are imported by no pinned MDL file" in mdl     # and nothing imports the pinned m.mdl
    named = got["an mdl texture pinned"]                                   # a texture an MDL body names: pinned
    assert named["exit"] == 0 and named["reached"]["mdl_textures"] == 1
    assert "1 files MDL materials name are not pinned" in got["an mdl texture not pinned"]["refused"][0]
    assert "1 pinned textures are named by no pinned MDL file" in got["a pinned texture named by no mdl"]["refused"][0]
    passed = ("good", "their physics scene", "doors opened", "an mdl texture pinned")
    refused = [c for c in got if c not in passed]
    assert all(got[c]["exit"] != 0 and not got[c]["record"] for c in refused)    # no record: never a prepared scene
    assert [c for c in refused if got[c]["stage_folder"] is None] == [
        "two physics scenes", "centimetres", "y up", "an opening not in the stage", "an opening with no collider"]
