"""The scene-source registry (``mapnav_eval.scenes``): names and plug-ins, both sources' store layouts and refusals,
the pinned NavVerse exporter and area C identity, machine facts only from ``SceneEnv``, the HF download (a loopback
server: no network), the transfer bundle, the GPU hold around what runs Isaac (stand-in child processes: no Isaac, no
GPU), and the composed digest the NavVerse exports are checked with (only where a Python with pxr is at hand). CPU."""
import ast
import contextlib
import dataclasses
import hashlib
import http.server
import io
import json
import math
import os
import subprocess
import sys
import tarfile
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest

from mapnav_eval import paths, scenes as sc
from mapnav_eval.provenance import file_sha256
from mapnav_eval.scenes import SceneEnv, base, carla, navverse
from mapnav_eval.scenes.navverse_export import SCHEMA, relative_asset

ROOT = paths.require_repo()                             # this repository: its data/truth/ holds area C's episodes
EXPORTER_SHA256 = "7fd45356e95831e27a26b88ad1d4ec598dd3dbc2d7ba9442365453a6d0e873ef"   # the 128 exports' exporter
AREA_C_STAGE_SHA256 = "8fa505984f23f439d69b716315c232ab757637d518e6de0b826913bd8e95bec4"
MARKER = {"archive": navverse.RELEASE["archive"], "sha256": navverse.RELEASE["sha256"]}
QUIET = dict(log=lambda *_: None)


@pytest.fixture
def env(tmp_path):
    return SceneEnv(store=tmp_path / "store", repo=ROOT)


def _episode(sid, path, yaw_deg=30.0):
    h = math.radians(yaw_deg) / 2
    return {"scene_id": sid, "scene_type": sid.split("_")[0], "path": path, "config": None, "scene_scale": 1.0,
            "align_ground": True, "collider": True, "start_position": [1.0, 2.0, 0.05],
            "start_rotation": [math.cos(h), 0.0, 0.0, math.sin(h)]}


def _navverse_data(root: Path) -> Path:
    data = root / "navverse_data"
    for fam, sid, path in (("grCommercial", "grCommercial_scene1", "grscenes_commercial/scenes/scene1/s.usd"),
                           ("vcp", "vcp_amsterdam", "vc_plus/AMSTERDAM/AMSTERDAM_outdoor.usd")):
        (data / "episodes" / fam).mkdir(parents=True)
        (data / "episodes" / fam / f"{sid}.json").write_text(json.dumps({"episodes": [_episode(sid, path, 120.0)]}))
    (data / navverse.RELEASE["marker"]).write_text(json.dumps(MARKER))
    return data


@pytest.fixture
def nv_env(env, tmp_path):
    return dataclasses.replace(env, navverse_data=_navverse_data(tmp_path))


def _fake_export(env, sid, **over):
    d = navverse.scene_dir(env, sid)
    d.mkdir(parents=True, exist_ok=True)
    (d / "stage.usdc").write_bytes(b"stage of " + sid.encode())
    exp = navverse.expected_inputs(sid, env.navverse_data)
    rec = {"schema": SCHEMA, "navverse": {"commit": exp["navverse_commit"]},
           "exporter_sha256": exp["exporter_sha256"], "episodes": {"sha256": exp["episodes_sha256"]},
           "data_release": {"sha256": exp["release_sha256"]}, "load_settings": {"scene_id": sid},
           "stage": {"sha256": file_sha256(d / "stage.usdc")}}
    rec.update(over)
    base.write_json(d / "export.json", rec)
    return d


def _checked(*_a, **_k):
    return {"ok": True, "digest": "d" * 64, "prims": 7}


def test_scene_names():
    assert sc.parse("carla:area_C") == ("carla", "area_C")
    assert sc.parse("navverse:vcp_amsterdam") == ("navverse", "vcp_amsterdam")
    for bad in ("area_C", "nope:x", "carla:", ":x"):
        with pytest.raises(sc.SceneError):
            sc.parse(bad)


def test_a_scene_source_plugs_in_by_register_or_by_entry_point(env, monkeypatch, tmp_path):
    monkeypatch.setattr(sc, "SOURCES", dict(sc.SOURCES))
    seen = []
    man = tmp_path / "toy.json"
    man.write_text("{}")

    def toy(name):
        return SimpleNamespace(
            SOURCE=name, fetch=lambda env, **kw: {"fetched": name},
            scenes=lambda env: [sc.Scene(name=f"{name}:a", source=name, id="a", kind="toy", state="ready",
                                         manifest=str(man))],
            prepare=lambda sid, env, *, force=False, gpu_hold=None, log=print: (
                seen.append((sid, force, gpu_hold)) or man),
            starts=lambda sid, env, k=3: [(0.0, 0.0, None, 0.0)] * k)

    sc.register(toy("toy"))
    assert sc.parse("toy:a") == ("toy", "a") and [s.name for s in sc.list_scenes(env, "toy")] == ["toy:a"]
    assert sc.manifest("toy:a", env) == str(man) and sc.starts("toy:a", env, 2) == [(0.0, 0.0, None, 0.0)] * 2
    hold = object()
    assert sc.prepare("toy:a", env, force=True, gpu_hold=hold, **QUIET) == man and seen == [("a", True, hold)]
    assert sc.fetch("toy", env) == {"fetched": "toy"}
    with pytest.raises(sc.SceneError, match="taken"):
        sc.register(toy("carla"))
    with pytest.raises(sc.SceneError, match="not a scene source"):
        sc.register(SimpleNamespace(SOURCE="half", scenes=lambda env: []))
    from mapnav_eval.testing import fake_distribution
    site = tmp_path / "site"
    site.mkdir()
    (site / "ext_scene_pkg.py").write_text(
        "from types import SimpleNamespace\n"
        "SOURCE = SimpleNamespace(SOURCE='ext', scenes=lambda env: [], prepare=lambda *a, **k: None,\n"
        "                         starts=lambda *a, **k: [], fetch=lambda env, **kw: {})\n")
    fake_distribution(site, "ext-scenes", entry_points={"map2world.scene_sources": {"ext": "ext_scene_pkg:SOURCE"}})
    monkeypatch.syspath_prepend(str(site))
    assert sc._PLUGINS.kind == "scene_sources"
    monkeypatch.setattr(sc._PLUGINS, "installed", None)           # the production group, installed again on use
    assert sc.parse("ext:a") == ("ext", "a") and {"carla", "navverse", "toy", "ext"} <= set(sc.sources())
    fake_distribution(site, "bad-scenes", entry_points={"map2world.scene_sources": {"bad": "no_such_scene_pkg:X"}})
    sc._PLUGINS.installed = None
    with pytest.raises(sc.SceneError, match="plugin.load: map2world.scene_sources 'bad' .*does not load"):
        sc.sources()                                                           # refused, never skipped


def test_the_store_default_and_the_token_never_shown():
    assert SceneEnv().store == Path("~/.cache/mapnav/scenes").expanduser() == sc.DEFAULT_STORE.expanduser()
    e = SceneEnv(store="~/elsewhere", hf_token="tok-secret-123", navverse_python="")
    assert e.store == Path("~/elsewhere").expanduser() and e.navverse_python is None
    assert "tok-secret-123" not in repr(e) and "tok-secret-123" not in json.dumps(e.describe())
    assert e.describe()["hf_token"] == "set" and SceneEnv().describe()["hf_token"] is None


def test_scene_code_reads_no_environment_variable_for_paths(tmp_path, monkeypatch):
    """Static: no ``getenv``, no home lookup, ``os.environ`` only where a child's environment is built (copied whole,
    never read by key), ``~`` expanded only in ``SceneEnv``. Live: the variables the earlier loader read change
    nothing."""
    pkg = Path(sc.__file__).resolve().parent
    found = []
    for path in sorted(pkg.glob("*.py")):
        tree = ast.parse(path.read_text())
        parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

        def owner(node):
            names = []
            while node in parents:
                node = parents[node]
                if isinstance(node, (ast.FunctionDef, ast.ClassDef)):
                    names.append(node.name)
            return ".".join(reversed(names))

        for node in ast.walk(tree):
            if isinstance(node, ast.Attribute) and node.attr in ("getenv", "getenvb", "environb", "home"):
                found.append(f"{path.name}:{node.lineno} {node.attr}")
            elif isinstance(node, ast.Name) and node.id in ("getenv", "environ"):
                found.append(f"{path.name}:{node.lineno} {node.id}")
            elif isinstance(node, ast.Attribute) and node.attr == "environ":
                use = parents.get(node)
                whole = (isinstance(use, ast.Attribute) and use.attr == "items"
                         and isinstance(parents.get(use), ast.Call))
                if (path.name, owner(node)) != ("base.py", "child_environment") or not whole:
                    found.append(f"{path.name}:{node.lineno} environ in {owner(node) or 'module'}")
            elif isinstance(node, ast.Attribute) and node.attr == "expanduser":
                if (path.name, owner(node)) != ("base.py", "SceneEnv.__post_init__"):
                    found.append(f"{path.name}:{node.lineno} expanduser in {owner(node) or 'module'}")
    assert found == []
    data = _navverse_data(tmp_path)
    for var, value in (("MAPNAV_SCENE_STORE", tmp_path / "other_store"), ("MAPNAV_NAVVERSE_DATA", data),
                       ("MAPNAV_NAVVERSE_REPO", data.parent), ("MAPNAV_NAVVERSE_PYTHON", sys.executable),
                       ("MAPNAV_USD_PYTHON", sys.executable), ("HF_TOKEN", "t"), ("HF_ENDPOINT", "http://x")):
        monkeypatch.setenv(var, str(value))
    e = SceneEnv(store=tmp_path / "store")
    assert SceneEnv().store == sc.DEFAULT_STORE.expanduser()
    assert e.hf_token is None and e.hf_endpoint == base.HF_ENDPOINT
    assert navverse.scenes(e) == [] and navverse.usd_python(e) is None
    with pytest.raises(sc.SceneError, match="navverse.data"):
        sc.get("navverse:vcp_amsterdam", e)
    assert not (tmp_path / "other_store").exists()


def test_the_exporter_is_the_one_every_export_was_built_with(nv_env):
    """navverse_export.py is byte-identical to the exporter of the exports on record: its sha256 is an input of every
    export, so an edit (a comment included) makes all of them stale and prepare rebuilds each one on the GPU."""
    assert hashlib.sha256(navverse.EXPORTER.read_bytes()).hexdigest() == EXPORTER_SHA256
    assert navverse.expected_inputs("vcp_amsterdam", nv_env.navverse_data)["exporter_sha256"] == EXPORTER_SHA256


def test_navverse_catalog_needs_its_release(nv_env):
    rows = {s.id: s for s in navverse.scenes(nv_env)}
    assert sorted(rows) == ["grCommercial_scene1", "vcp_amsterdam"]
    assert all(s.state == "needs prepare" and s.problems == ["not exported"] for s in rows.values())
    assert rows["vcp_amsterdam"].kind == navverse.FAMILIES["vcp"]
    (nv_env.navverse_data / navverse.RELEASE["marker"]).write_text(json.dumps({**MARKER, "sha256": "0" * 64}))
    rows = navverse.scenes(nv_env)
    assert all(s.state == "missing" and "the exports pin" in s.problems[0] for s in rows)
    with pytest.raises(sc.SceneError, match="the exports pin"):
        navverse.prepare("vcp_amsterdam", nv_env, **QUIET)


def test_without_navverse_data_every_request_says_what_to_set(env):
    assert navverse.scenes(env) == []
    for call in (lambda: sc.get("navverse:vcp_amsterdam", env), lambda: sc.starts("navverse:vcp_amsterdam", env),
                 lambda: navverse.prepare("vcp_amsterdam", env, **QUIET),
                 lambda: navverse.fetch(env, **QUIET)):
        with pytest.raises(sc.SceneError, match="navverse.data"):
            call()


def test_navverse_reuses_an_export_only_while_its_inputs_hold(nv_env, tmp_path, monkeypatch):
    data = nv_env.navverse_data
    _fake_export(nv_env, "vcp_amsterdam")
    assert navverse._stale(nv_env, "vcp_amsterdam", data) == []
    _fake_export(nv_env, "vcp_amsterdam", navverse={"commit": "f" * 40})
    assert [p.split(":")[0] for p in navverse._stale(nv_env, "vcp_amsterdam", data)] == ["navverse_commit"]
    _fake_export(nv_env, "vcp_amsterdam", data_release={"sha256": "0" * 64})
    assert [p.split(":")[0] for p in navverse._stale(nv_env, "vcp_amsterdam", data)] == ["release_sha256"]
    _fake_export(nv_env, "vcp_amsterdam")
    real, other = navverse.EXPORTER, tmp_path / "navverse_export.py"
    other.write_text(real.read_text() + "\n# changed\n")
    monkeypatch.setattr(navverse, "EXPORTER", other)
    assert [p.split(":")[0] for p in navverse._stale(nv_env, "vcp_amsterdam", data)] == ["exporter_sha256"]
    monkeypatch.setattr(navverse, "EXPORTER", real)
    assert navverse._stale(nv_env, "vcp_amsterdam", data) == []
    f = navverse.episodes_file(data, "vcp_amsterdam")
    f.write_text(f.read_text() + " ")
    assert [p.split(":")[0] for p in navverse._stale(nv_env, "vcp_amsterdam", data)] == ["episodes_sha256"]


def test_prepare_checks_and_writes_the_manifest_without_rebuilding(nv_env, monkeypatch):
    d = _fake_export(nv_env, "vcp_amsterdam")
    monkeypatch.setattr(navverse, "export", lambda *a, **k: pytest.fail("rebuilt an export whose inputs hold"))
    checked = []
    monkeypatch.setattr(navverse, "verify", lambda env, sid: checked.append(sid) or _checked())
    m = sc.prepare("navverse:vcp_amsterdam", nv_env, **QUIET)
    man = json.loads(Path(m).read_text())
    assert checked == ["vcp_amsterdam"] and man["isaac_stage"] == str(d / "stage.usdc")
    assert man["mapnav_scene"]["scene"] == "navverse:vcp_amsterdam" and set(man) == {"isaac_stage", "mapnav_scene"}
    assert sc.get("navverse:vcp_amsterdam", nv_env).state == "ready"
    assert sc.manifest("navverse:vcp_amsterdam", nv_env) == str(m)
    with pytest.raises(sc.SceneError, match="not ready"):
        sc.manifest("navverse:grCommercial_scene1", nv_env)
    (d / "stage.usdc").write_bytes(b"changed after its check")
    s = sc.get("navverse:vcp_amsterdam", nv_env)
    assert s.state != "ready" and "changed since its check" in s.problems[0]


def test_the_data_link_is_never_silently_repointed(nv_env, tmp_path):
    link = navverse.ensure_link(nv_env, nv_env.navverse_data)
    assert os.path.realpath(link) == os.path.realpath(nv_env.navverse_data)
    assert navverse.ensure_link(nv_env, nv_env.navverse_data) == link
    other = tmp_path / "other"
    other.mkdir()
    with pytest.raises(sc.SceneError, match="points at"):
        navverse.ensure_link(nv_env, other)


def test_asset_paths_under_the_data_become_relative():
    pre = ["/s/navverse/_data", "/real/navverse_data"]
    assert relative_asset("/s/navverse/_data/vc_plus/A.usd", pre, "../_data") == "../_data/vc_plus/A.usd"
    assert relative_asset("/real/navverse_data/nvidia/sky/CloudySky.usd", pre, "../_data") == \
        "../_data/nvidia/sky/CloudySky.usd"
    assert relative_asset("/s/navverse/_database/x.usd", pre, "../_data") == "/s/navverse/_database/x.usd"
    assert relative_asset("./local.usd", pre, "../_data") == "./local.usd"


def test_navverse_starts_read_the_quaternion_yaw(nv_env):
    (x, y, z, yaw), = sc.starts("navverse:vcp_amsterdam", nv_env, 1)
    assert (x, y, z) == (1.0, 2.0, 0.05) and yaw == pytest.approx(120.0)


# ------------------------------------------------------------------------------- NavVerse's loader under the hold
FAKE_EXPORTER = r'''
import hashlib, json, os, sys
from pathlib import Path
COMMIT = {commit!r}
def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()
a = sys.argv[1:]
opt = {{a[i]: a[i + 1] for i in range(1, len(a) - 1, 2)}}
if a[0] == "export":
    fd = int(os.environ.get("TEST_HOLD_FD", "-1"))
    try:
        os.fstat(fd)
        fd_open = True
    except OSError:
        fd_open = False
    Path(opt["--out"]).write_bytes(b"exported stage")
    marker = json.loads(next(Path(opt["--data"]).glob("NAVVERSE_DATA_RELEASE_*.json")).read_text())
    rec = {{"schema": "fake", "navverse": {{"commit": COMMIT}}, "exporter_sha256": sha(__file__),
           "episodes": {{"sha256": sha(opt["--episodes"])}}, "data_release": {{"sha256": marker["sha256"]}},
           "load_settings": {{"scene_id": "x"}}, "stage": {{"sha256": sha(opt["--out"])}},
           "child": {{"fd_open": fd_open, "eula": os.environ.get("OMNI_KIT_ACCEPT_EULA"),
                     "token": [os.environ.get(k) for k in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")]}}}}
    Path(opt["--record"]).write_text(json.dumps(rec))
    print("export done")
else:
    rec = json.loads(Path(opt["--record"]).read_text())
    ok = sha(opt["--stage"]) == rec["stage"]["sha256"]
    print(json.dumps({{"ok": ok, "problems": [] if ok else ["stage differs"], "digest": "e" * 64, "prims": 3}}))
    sys.exit(0 if ok else 1)
'''


class RecordingHold:
    """A GPU hold that records what was asked of it and hands the child a descriptor, as the runner's lock does."""

    def __init__(self, tmp_path):
        self.calls, self.servers, self.inside = [], [], False
        self.fd = os.open(str(tmp_path / "hold.lock"), os.O_RDWR | os.O_CREAT, 0o600)

    def __call__(self, info):
        self.calls.append(info)
        return self._held()

    @contextlib.contextmanager
    def _held(self):
        self.inside = True
        try:
            yield SimpleNamespace(fd=self.fd, add_server=self.servers.append)
        finally:
            self.inside = False


@pytest.fixture
def hold(tmp_path):
    h = RecordingHold(tmp_path)
    yield h
    os.close(h.fd)


def test_a_stale_export_is_rebuilt_by_navverse_s_loader_only_under_the_gpu_hold(nv_env, hold, tmp_path, monkeypatch):
    repo = tmp_path / "NavVerse-Benchmark"
    (repo / "navverse").mkdir(parents=True)
    (repo / "navverse" / "vln_env_wrapper.py").write_text("")
    fake = tmp_path / "fake_exporter.py"
    fake.write_text(FAKE_EXPORTER.format(commit=navverse.COMMIT))
    monkeypatch.setattr(navverse, "EXPORTER", fake)
    monkeypatch.setattr(navverse, "_git", lambda repo, *args: navverse.COMMIT if args[0] == "rev-parse" else "")
    e = dataclasses.replace(nv_env, navverse_repo=repo, navverse_python=sys.executable)
    with pytest.raises(sc.SceneError, match="no GPU hold"):
        sc.prepare("navverse:vcp_amsterdam", e, **QUIET)
    assert not (navverse.scene_dir(e, "vcp_amsterdam") / "export.json").exists()
    monkeypatch.setenv("TEST_HOLD_FD", str(hold.fd))
    monkeypatch.setenv("HF_TOKEN", "tok-never-passed-on")
    m = sc.prepare("navverse:vcp_amsterdam", e, gpu_hold=hold, **QUIET)
    rec = json.loads((navverse.scene_dir(e, "vcp_amsterdam") / "export.json").read_text())
    assert hold.calls == [{"what": "navverse scene export vcp_amsterdam"}] and len(hold.servers) == 1
    assert rec["child"] == {"fd_open": True, "eula": "YES", "token": [None, None]}
    assert json.loads(Path(m).read_text())["mapnav_scene"]["composition_digest"] == "e" * 64
    assert sc.get("navverse:vcp_amsterdam", e).state == "ready"
    sc.prepare("navverse:vcp_amsterdam", e, gpu_hold=hold, **QUIET)       # inputs hold: checked, not rebuilt
    assert len(hold.calls) == 1


# ------------------------------------------------------------------------------------------------- CARLA bundle
T = carla.TRANSPLANT
ABS = "/" + T


def _bundle_files():
    man = {"area": "C", "isaac_stage": f"{ABS}/C/isaac/area_C.usda", "lighting_layer": f"{ABS}/C/isaac/lighting_C.usda",
           "frame_fit": {"wrapped": f"{ABS}/usd_export/Town15/Town15_wrapped.usda"}, "note": "/not/in/the/bundle"}
    return {
        f"{T}/C/isaac/area_C.usda": b"#usda 1.0\n(\n    subLayers = [@lighting_C.usda@, @area_C_edits.usda@]\n)\n",
        f"{T}/C/isaac/lighting_C.usda": b"#usda 1.0\n",
        f"{T}/C/isaac/area_C_edits.usda":
            b"#usda 1.0\n(\n    subLayers = [@../../usd_export/Town15/Town15_wrapped.usda@]\n)\n",
        f"{T}/usd_export/Town15/Town15_wrapped.usda":
            b'#usda 1.0\ndef Xform "W" (prepend references = @Town15.usd@) {}\n',
        f"{T}/usd_export/Town15/Town15.usd": b"PXR-USDC not a real crate",
        f"{T}/usd_export/Town15/Props/P.usd": b"a prop",
        f"{T}/C/transplant_manifest.json": json.dumps(man).encode(),
        "home/user/Documents/work/carla/isaac_transplant/C/carla_ref/poses.json": b"{}",
    }


def _write_bundle(env, files, extra_members=()):
    dl = carla.downloads(env)
    dl.mkdir(parents=True, exist_ok=True)
    tar = dl / "desktop1_scene.tar"
    with tarfile.open(tar, "w") as t:
        for name, body in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(body)
            t.addfile(info, io.BytesIO(body))
        link = tarfile.TarInfo(f"{T}/C/carla_ref")
        link.type, link.linkname = tarfile.SYMTYPE, "/home/user/Documents/work/carla/isaac_transplant/C/carla_ref"
        t.addfile(link)
        for m in extra_members:
            t.addfile(m, io.BytesIO(b"x" * m.size))
    (dl / "desktop1_scene.sha256").write_text("".join(f"{hashlib.sha256(b).hexdigest()}  {n}\n"
                                                    for n, b in files.items()))
    (dl / "desktop1_scene.links").write_text(f"{T}/C/carla_ref -> /home/user/Documents/work/carla/isaac_transplant/"
                                           f"C/carla_ref\n")
    return tar


def _area_c(pin):
    return {"area_C": {**carla.AREAS["area_C"], "stage_sha256": pin}}


@pytest.fixture
def carla_area(env, monkeypatch):
    tar = _write_bundle(env, _bundle_files())
    monkeypatch.setattr(carla, "TARS", {"desktop1_scene.tar": file_sha256(tar)})
    monkeypatch.setattr(carla, "AREAS", _area_c(None))
    return tar


def test_carla_area_unpacks_as_packed_and_its_manifest_moves_only_bundle_paths(env, carla_area, monkeypatch):
    assert [s.state for s in carla.scenes(env)] == ["fetched"]
    m = json.loads(carla.prepare("area_C", env, **QUIET).read_text())
    r = carla.root(env)
    assert m["isaac_stage"] == str(r / T / "C/isaac/area_C.usda") and Path(m["isaac_stage"]).is_file()
    assert m["lighting_layer"] == str(r / T / "C/isaac/lighting_C.usda")
    assert m["frame_fit"]["wrapped"] == str(r / T / "usd_export/Town15/Town15_wrapped.usda")
    assert m["note"] == "/not/in/the/bundle" and m["area"] == "C"
    link = r / T / "C/carla_ref"
    assert link.is_symlink() and not os.readlink(link).startswith("/") and (link / "poses.json").is_file()
    from mapnav_eval.provenance import stage_identity
    ident = stage_identity(Path(m["isaac_stage"]), cache_dir=env.store / ".stage_identity_cache")
    assert m["mapnav_scene"]["stage_sha256"] == ident["stage_sha256"] and m["mapnav_scene"]["scene"] == "carla:area_C"
    assert "run_lights" not in m and "run_lights_sha256" not in m["mapnav_scene"]      # T18: a BIM stage's only
    assert [s.state for s in carla.scenes(env)] == ["ready"]
    assert sc.manifest("carla:area_C", env) == str(carla.manifest_path(env, "area_C"))
    # the pin: the same stage passes, another stage is refused
    monkeypatch.setattr(carla, "AREAS", _area_c(ident["stage_sha256"]))
    carla.prepare("area_C", env, **QUIET)
    monkeypatch.setattr(carla, "AREAS", _area_c("0" * 64))
    with pytest.raises(sc.SceneError, match="the pin is"):
        carla.prepare("area_C", env, **QUIET)


def test_a_prepared_carla_manifest_is_the_relocated_source_and_its_scene_key_only(env, carla_area, tmp_path):
    """Round 3 T19 adds nothing to a prepared manifest (the area's own sky and sun are declared in code, asked only
    under a weather rung): its bytes are the bundle's manifest with its paths moved and ``mapnav_scene``, written as
    the prepare writes JSON, and nothing else, as before T19."""
    from mapnav_eval.scenes.base import MANIFEST_KEY, write_json
    path = carla.prepare("area_C", env, **QUIET)
    got = json.loads(path.read_text())
    source = json.loads((carla.root(env) / carla.AREAS["area_C"]["manifest"]).read_text())
    want = tmp_path / "want.json"
    write_json(want, {**carla._relocate(source, carla.root(env), []), MANIFEST_KEY: got[MANIFEST_KEY]})
    assert path.read_bytes() == want.read_bytes()
    assert "own_sky_lights" not in got and carla.own_sky_lights("area_C") == ("/World/Lighting/Sun",
                                                                              "/World/Lighting/Sky")
    assert carla.own_sky_lights("area_A") == ()


def test_area_c_identity_is_pinned_and_checked_at_every_prepare(env, carla_area, monkeypatch):
    monkeypatch.undo()                                                    # the module's own pin, as shipped
    assert carla.AREAS["area_C"]["stage_sha256"] == AREA_C_STAGE_SHA256
    assert carla.AREAS["area_A"]["stage_sha256"] is None
    monkeypatch.setattr(carla, "TARS", {"desktop1_scene.tar": file_sha256(carla_area)})
    with pytest.raises(sc.SceneError, match=f"the pin is {AREA_C_STAGE_SHA256[:12]}"):   # a stand-in stage: refused
        carla.prepare("area_C", env, **QUIET)
    from mapnav_eval.provenance import stage_identity
    first = stage_identity(carla.root(env) / T / "C/isaac/area_C.usda", cache_dir=env.store / ".stage_identity_cache")
    monkeypatch.setattr(carla, "AREAS", _area_c(first["stage_sha256"]))
    carla.prepare("area_C", env, **QUIET)
    layer = carla.root(env) / T / "C/isaac/lighting_C.usda"               # same size, other bytes: no re-unpack
    st = layer.stat()
    layer.write_bytes(b"#usda 1.1\n")
    os.utime(layer, ns=(st.st_atime_ns, st.st_mtime_ns + 10**9))           # a later edit, past any timestamp tick
    with pytest.raises(sc.SceneError, match="the pin is"):                 # an area already prepared is checked again
        carla.prepare("area_C", env, **QUIET)


def test_a_manifest_without_the_scene_key_is_not_ready(env, carla_area):
    m = carla.prepare("area_C", env, **QUIET)
    rec = json.loads(m.read_text())
    rec["prepared_by_another_version"] = rec.pop("mapnav_scene")
    m.write_text(json.dumps(rec))
    s = sc.get("carla:area_C", env)
    assert s.state == "fetched" and s.problems == ["not prepared (./mapnav scenes prepare carla:area_C)"]
    with pytest.raises(sc.SceneError, match="not ready"):
        sc.manifest("carla:area_C", env)


def test_carla_refuses_a_tar_that_is_not_the_pinned_one(env, carla_area, monkeypatch):
    monkeypatch.setattr(carla, "TARS", {"desktop1_scene.tar": "0" * 64})
    with pytest.raises(sc.SceneError, match="not the pinned"):
        carla.prepare("area_C", env, **QUIET)


def test_carla_refuses_files_that_differ_from_the_bundle_list(env, monkeypatch):
    files = _bundle_files()
    tar = _write_bundle(env, files)
    sums = carla.downloads(env) / "desktop1_scene.sha256"
    good = hashlib.sha256(files[f"{T}/C/isaac/lighting_C.usda"]).hexdigest()
    assert sums.read_text().count(good) == 1
    sums.write_text(sums.read_text().replace(good, "0" * 64))           # the list says another lighting layer
    monkeypatch.setattr(carla, "TARS", {"desktop1_scene.tar": file_sha256(tar)})
    with pytest.raises(sc.SceneError, match="differs from its file list"):
        carla.unpack(env, ["area_C"], **QUIET)


def test_carla_refuses_a_tar_that_climbs_out(env, tmp_path, monkeypatch):
    evil = tarfile.TarInfo("home/../../evil.txt")
    evil.size = 3
    tar = _write_bundle(env, _bundle_files(), extra_members=[evil])
    monkeypatch.setattr(carla, "TARS", {"desktop1_scene.tar": file_sha256(tar)})
    with pytest.raises(sc.SceneError, match="absolute or '..'"):
        carla.unpack(env, ["area_C"], **QUIET)
    assert list(tmp_path.rglob("evil.txt*")) == [] and not carla.root(env).exists()


def test_carla_without_the_bundle_names_the_token_variable(env):
    s = sc.get("carla:area_C", env)
    assert s.state == "missing" and "HF_TOKEN" in s.problems[0] and carla.REPO in s.problems[0]
    with pytest.raises(sc.SceneError, match="unknown CARLA area"):
        carla.fetch(env, ["area_Z"], **QUIET)


def test_carla_starts_come_from_this_repository_truth(env):
    rows = sc.starts("carla:area_C", env, 2)
    assert len(rows) == 2 and all(z is None for _, _, z, _ in rows)
    with pytest.raises(sc.SceneError, match="no episodes"):
        sc.starts("carla:area_A", env, 1)
    with pytest.raises(sc.SceneError, match="repo is not set"):
        sc.starts("carla:area_C", dataclasses.replace(env, repo=None), 1)


# ------------------------------------------------------------------------------------------------- HF download
class _HF(http.server.BaseHTTPRequestHandler):
    seen = []
    files = {}
    url = ""

    def do_GET(self):
        _HF.seen.append((self.path, self.headers.get("Authorization")))
        if self.path in _HF.files:
            body = _HF.files[self.path]
            self.send_response(200)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)
            return
        if self.path == "/datasets/o/r/resolve/rev/big.tar":
            self.send_response(302)
            self.send_header("Location", "/storage/big.tar?signed=1")
            self.end_headers()
            return
        body = {"/storage/big.tar?signed=1": b"x" * 300000, "/datasets/o/r/resolve/rev/small.txt": b"hello"}.get(
            self.path)
        if body is None:
            self.send_response(404)
            self.end_headers()
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, *a):
        pass


@pytest.fixture
def hf():
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HF)
    srv.socket.settimeout(1.0)          # an accept that finds its connection gone returns, so serve_forever always sees a shutdown
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    _HF.seen, _HF.files, _HF.url = [], {}, f"http://127.0.0.1:{srv.server_address[1]}"
    yield _HF
    srv.shutdown()
    srv.server_close()


def test_hf_download_pins_the_bytes_and_keeps_the_token_on_the_hf_host(hf, tmp_path):
    p = base.hf_download("o/r", "small.txt", tmp_path / "a" / "small.txt", revision="rev", token="tok123",
                         sha256=hashlib.sha256(b"hello").hexdigest(), endpoint=hf.url)
    assert p.read_bytes() == b"hello" and hf.seen[-1] == ("/datasets/o/r/resolve/rev/small.txt", "Bearer tok123")
    base.hf_download("o/r", "big.tar", tmp_path / "big.tar", revision="rev", token="tok123", endpoint=hf.url)
    assert hf.seen[-2] == ("/datasets/o/r/resolve/rev/big.tar", "Bearer tok123")
    assert hf.seen[-1] == ("/storage/big.tar?signed=1", None)          # the redirect target never sees the token
    with pytest.raises(sc.SceneError, match="the pin is"):
        base.hf_download("o/r", "small.txt", tmp_path / "b.txt", revision="rev", sha256="0" * 64, endpoint=hf.url)
    assert not (tmp_path / "b.txt").exists() and not (tmp_path / "b.txt.part").exists()
    with pytest.raises(sc.SceneError, match="private repo"):
        base.hf_download("o/r", "absent.txt", tmp_path / "c.txt", revision="rev", endpoint=hf.url)
    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _HF)          # a port nobody answers on
    closed = f"http://127.0.0.1:{srv.server_address[1]}"
    srv.server_close()
    with pytest.raises(sc.SceneError, match="failed"):
        base.hf_download("o/r", "small.txt", tmp_path / "d.txt", revision="rev", endpoint=closed)
    assert not (tmp_path / "d.txt.part").exists()


def test_the_carla_fetch_sends_the_scene_environment_s_token_to_its_endpoint_only(env, hf, monkeypatch):
    files = _bundle_files()
    tar = _write_bundle(dataclasses.replace(env, store=env.store.parent / "packed"), files)
    dl = tar.parent
    sha = file_sha256(tar)
    monkeypatch.setattr(carla, "TARS", {"desktop1_scene.tar": sha})
    monkeypatch.setattr(carla, "AREAS", _area_c(None))
    prefix = f"/datasets/{carla.REPO}/resolve/{carla.REVISION}"
    hf.files = {f"{prefix}/TARS.sha256": f"{sha}  desktop1_scene.tar\n".encode(), f"{prefix}/README.md": b"readme",
                **{f"{prefix}/{p.name}": p.read_bytes() for p in dl.iterdir()}}
    e = dataclasses.replace(env, hf_token="tok-e", hf_endpoint=hf.url)
    res = carla.fetch(e, **QUIET)
    assert res["tars"]["desktop1_scene.tar"].startswith("fetched in ")
    assert file_sha256(carla.downloads(e) / tar.name) == sha
    assert hf.seen and all(auth == "Bearer tok-e" for _, auth in hf.seen)
    assert carla.fetch(e, **QUIET)["tars"] == {"desktop1_scene.tar": "already here"}


# ------------------------------------------------------------------------------------------------ export bundle
def test_export_bundle_round_trip_is_deterministic_and_refuses_tampering(nv_env, tmp_path, monkeypatch):
    for sid in ("vcp_amsterdam", "grCommercial_scene1"):
        _fake_export(nv_env, sid)
    monkeypatch.setattr(navverse, "verify", _checked)
    for sid in ("vcp_amsterdam", "grCommercial_scene1"):
        navverse.prepare(sid, nv_env, **QUIET)
    out = navverse.pack(nv_env, tmp_path / "b1")
    again = navverse.pack(nv_env, tmp_path / "b2")
    folder = Path(out["tar"]).parent
    assert folder.name == f"navverse_export_{navverse.COMMIT[:7]}"
    assert file_sha256(out["tar"]) == file_sha256(again["tar"])
    assert sorted(base.read_sums(out["transfer"])) == sorted(Path(out[k]).name for k in ("tar", "files", "readme"))
    assert EXPORTER_SHA256 in Path(out["readme"]).read_text()
    with tarfile.open(out["tar"]) as t:
        assert all(m.isfile() for m in t.getmembers())
        assert sorted(m.name for m in t.getmembers()) == sorted(
            f"navverse/{navverse.RELEASE['id']}/{sid}/{f}" for sid in ("vcp_amsterdam", "grCommercial_scene1")
            for f in ("export.json", "stage.usdc"))
    other = dataclasses.replace(nv_env, store=tmp_path / "another_machine")
    navverse.unpack(other, folder)
    assert (navverse.scene_dir(other, "vcp_amsterdam") / "stage.usdc").read_bytes() == b"stage of vcp_amsterdam"
    assert navverse._stale(other, "vcp_amsterdam", other.navverse_data) == []    # usable there without a rebuild
    tar = Path(out["tar"])
    b = bytearray(tar.read_bytes())
    b[700] ^= 1
    tar.write_bytes(bytes(b))
    with pytest.raises(sc.SceneError, match="TRANSFER"):
        navverse.unpack(other, folder)


def test_another_machine_pulls_the_exports_from_hf_pinned_end_to_end(nv_env, hf, tmp_path, monkeypatch):
    _fake_export(nv_env, "vcp_amsterdam")
    monkeypatch.setattr(navverse, "verify", _checked)
    navverse.prepare("vcp_amsterdam", nv_env, **QUIET)
    out = navverse.pack(nv_env, tmp_path / "upload")
    folder = Path(out["tar"]).parent
    hf.files = {f"/datasets/{navverse.EXPORTS['repo']}/resolve/rev1/{folder.name}/{p.name}": p.read_bytes()
                for p in folder.iterdir()}
    monkeypatch.setattr(navverse, "EXPORTS", {**navverse.EXPORTS, "revision": "rev1",
                                              "transfer_sha256": file_sha256(out["transfer"])})
    there = dataclasses.replace(nv_env, store=tmp_path / "another_machine", hf_token="tok", hf_endpoint=hf.url)
    res = navverse.pull(there, **QUIET)
    assert res["files"] == 2 and navverse._stale(there, "vcp_amsterdam", there.navverse_data) == []
    assert all(auth == "Bearer tok" for _, auth in hf.seen)
    monkeypatch.setattr(navverse, "EXPORTS", {**navverse.EXPORTS, "transfer_sha256": "0" * 64})
    with pytest.raises(sc.SceneError, match="the pin is"):
        navverse.pull(dataclasses.replace(there, store=tmp_path / "a_third_machine"), **QUIET)


# ------------------------------------------------------------------------------------- child processes and probe
FAKE_PROBE = r'''
import json, os, sys
out = sys.argv[2]
fd = int(os.environ.get("TEST_HOLD_FD", "-1"))
try:
    os.fstat(fd)
    fd_open = True
except OSError:
    fd_open = False
os.makedirs(out, exist_ok=True)
keys = ("PYTHONPATH", "MAPNAV_GO2_USD", "MAPNAV_REPO", "MAPNAV_ISAAC_PYTHON", "HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")
with open(os.path.join(out, "probe.json"), "w") as f:
    json.dump({"argv": sys.argv[1:], "env": {k: os.environ.get(k) for k in keys}, "fd_open": fd_open,
               "load_s": 0.0, "starts": [{"start": [1.0, 2.0, None, 30.0]}]}, f)
sys.exit(int(os.environ.get("TEST_PROBE_EXIT", "0")))
'''


def test_a_child_process_never_inherits_the_hf_token(monkeypatch):
    monkeypatch.setenv("HF_TOKEN", "tok-a")
    monkeypatch.setenv("HUGGING_FACE_HUB_TOKEN", "tok-b")
    child = base.child_environment({"EXTRA": 1})
    assert "HF_TOKEN" not in child and "HUGGING_FACE_HUB_TOKEN" not in child and child["EXTRA"] == "1"
    assert base.child_environment({"HF_TOKEN": "given"})["HF_TOKEN"] == "given"     # only when passed on purpose


def _ready_navverse_scene(nv_env, monkeypatch):
    _fake_export(nv_env, "vcp_amsterdam")
    monkeypatch.setattr(navverse, "verify", _checked)
    return Path(sc.prepare("navverse:vcp_amsterdam", nv_env, **QUIET))


def test_the_probe_runs_under_the_caller_s_gpu_hold_with_the_go2_footprint(nv_env, hold, tmp_path, monkeypatch):
    man = _ready_navverse_scene(nv_env, monkeypatch)
    fake = tmp_path / "fake_probe.py"
    fake.write_text(FAKE_PROBE)
    monkeypatch.setattr(sc, "PROBE", fake)
    go2 = tmp_path / "go2.usd"
    e = dataclasses.replace(nv_env, isaac_python=sys.executable, go2_usd=go2)
    monkeypatch.setenv("TEST_HOLD_FD", str(hold.fd))
    monkeypatch.setenv("HF_TOKEN", "tok-never-passed-on")
    out = tmp_path / "probe-out"
    rep = sc.run_probe("navverse:vcp_amsterdam", [(1.0, 2.0, None, 30.0), (3.0, 4.0, 0.05, -90.0)], out, e,
                       gpu_hold=hold, scan_m=1.5, **QUIET)
    assert hold.calls == [{"what": "scene probe navverse:vcp_amsterdam"}] and len(hold.servers) == 1
    assert rep["fd_open"] is True and rep["scene"] == "navverse:vcp_amsterdam" and "wall_s" in rep
    assert rep["argv"] == [str(man), str(out), "--walk", "2.0", "--feet", "0.39,0.3", "--body", "0.7,0.3",
                           "--start=1.0,2.0,auto,30.0", "--start=3.0,4.0,0.05,-90.0", "--scan=1.5"]
    assert rep["env"] == {"PYTHONPATH": str(sc.EVAL_SRC), "MAPNAV_GO2_USD": str(go2), "MAPNAV_REPO": str(ROOT),
                          "MAPNAV_ISAAC_PYTHON": sys.executable, "HF_TOKEN": None, "HUGGING_FACE_HUB_TOKEN": None}
    assert json.loads((out / "probe.json").read_text()) == rep and (out / "probe.log").is_file()
    assert (sc.EVAL_SRC / "mapnav_eval" / "scenes" / "__init__.py").resolve() == Path(sc.__file__).resolve()
    rep = sc.run_probe("navverse:vcp_amsterdam", [(1.0, 2.0, None, 30.0)], tmp_path / "p2", e, gpu_hold=hold,
                       feet_m=(0.5, 0.4), body_m=(0.9, 0.35), **QUIET)
    assert rep["argv"][4:8] == ["--feet", "0.5,0.4", "--body", "0.9,0.35"]
    monkeypatch.setenv("TEST_PROBE_EXIT", "1")
    with pytest.raises(sc.SceneError, match="failed .exit 1"):
        sc.run_probe("navverse:vcp_amsterdam", [(1.0, 2.0, None, 30.0)], tmp_path / "p3", e, gpu_hold=hold, **QUIET)


def test_the_probe_is_refused_before_anything_starts(nv_env, hold, tmp_path, monkeypatch):
    _ready_navverse_scene(nv_env, monkeypatch)
    starts = [(1.0, 2.0, None, 30.0)]
    with pytest.raises(sc.SceneError, match="isaac_python .*go2_usd"):
        sc.run_probe("navverse:vcp_amsterdam", starts, tmp_path / "p", nv_env, gpu_hold=hold)
    e = dataclasses.replace(nv_env, isaac_python=sys.executable, go2_usd=tmp_path / "go2.usd")
    with pytest.raises(sc.SceneError, match="no GPU hold"):
        sc.run_probe("navverse:vcp_amsterdam", starts, tmp_path / "p", e, gpu_hold=None)
    with pytest.raises(sc.SceneError, match="not ready"):
        sc.run_probe("navverse:grCommercial_scene1", starts, tmp_path / "p", e, gpu_hold=hold)
    with pytest.raises(sc.SceneError, match="positive"):
        sc.run_probe("navverse:vcp_amsterdam", starts, tmp_path / "p", e, gpu_hold=hold, feet_m=(0.0, 0.3))
    assert not (tmp_path / "p").exists() and hold.calls == []


def test_the_probe_script_takes_the_footprint_and_starts_no_isaac_on_import():
    code = ("import json, sys; sys.argv = ['probe.py']; import mapnav_eval.scenes.probe as p; "
            "print(json.dumps([p.GO2_FEET_M, p.GO2_BODY_M, p._size('0.5,0.4'), 'isaacsim' in sys.modules, "
            "'mapnav_eval.sim.isaac.backend' in sys.modules]))")
    env = dict(os.environ, PYTHONPATH=str(sc.EVAL_SRC), PYTHONDONTWRITEBYTECODE="1")
    p = subprocess.run([sys.executable, "-B", "-c", code], capture_output=True, text=True, env=env, cwd="/")
    assert p.returncode == 0, p.stderr[-800:]
    assert json.loads(p.stdout.strip().splitlines()[-1]) == [[0.39, 0.3], [0.7, 0.3], [0.5, 0.4], False, False]


# ------------------------------------------------------------------------------------------- composed digest
DIGEST_SCRIPT = r'''
import json, sys
sys.path.insert(0, sys.argv[1])
from navverse_export import composed_digest
from pxr import Gf, Sdf, Usd, UsdGeom, UsdPhysics

def build(mut):
    st = Usd.Stage.CreateInMemory()
    UsdGeom.Xform.Define(st, "/World/ground/terrain")
    m = UsdGeom.Mesh.Define(st, "/World/ground/terrain/NavVerseTerrainCollision")
    m.CreatePointsAttr([(0, 0, 0), (1, 0, 0), (0, 1, 0)])
    m.CreateFaceVertexCountsAttr([3])
    m.CreateFaceVertexIndicesAttr([0, 1, 2])
    shelf = UsdGeom.Cube.Define(st, "/World/ground/terrain/shelf").GetPrim()
    UsdPhysics.CollisionAPI.Apply(shelf)
    shelf.CreateAttribute("physics:collisionEnabled", Sdf.ValueTypeNames.Bool).Set(True)
    UsdGeom.Xform.Define(st, "/World/sky")
    if mut == "collision_off":
        shelf.GetAttribute("physics:collisionEnabled").Set(False)
    elif mut == "api_removed":
        shelf.RemoveAPI(UsdPhysics.CollisionAPI)
    elif mut == "deactivated":
        shelf.SetActive(False)
    elif mut == "moved":
        UsdGeom.Xformable(shelf).AddTranslateOp().Set(Gf.Vec3d(0, 0, 0.1))
    elif mut == "surface":
        m.GetPointsAttr().Set([(0, 0, 0), (1, 0, 0), (0, 1, 0.01)])
    elif mut == "color":
        UsdGeom.Gprim(shelf).CreateDisplayColorAttr([(1, 0, 0)])
    return composed_digest(st)[0]

ref = build(None)
print(json.dumps({k: build(k) != ref for k in ("collision_off", "api_removed", "deactivated", "moved", "surface",
                                               "color")}))
'''


def _usd_python():
    """This test's Python, or the one ``MAPNAV_USD_PYTHON`` names for the tests, when it has pxr and numpy."""
    for py in (sys.executable, os.environ.get("MAPNAV_USD_PYTHON")):
        if py and subprocess.run([py, "-I", "-B", "-c", "import pxr, numpy"], capture_output=True).returncode == 0:
            return py
    return None


@pytest.mark.skipif(_usd_python() is None, reason="no Python with pxr (this one, or MAPNAV_USD_PYTHON for the tests)")
def test_composed_digest_sees_what_the_robot_meets_and_ignores_the_paint(tmp_path):
    p = subprocess.run([_usd_python(), "-I", "-B", "-c", DIGEST_SCRIPT, str(navverse.EXPORTER.parent)],
                       capture_output=True, text=True, cwd=str(tmp_path), timeout=300)
    assert p.returncode == 0, p.stderr[-800:]
    got = json.loads(p.stdout.strip().splitlines()[-1])
    assert got == {"collision_off": True, "api_removed": True, "deactivated": True, "moved": True, "surface": True,
                   "color": False}
