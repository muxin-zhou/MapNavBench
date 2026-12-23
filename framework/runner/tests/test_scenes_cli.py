"""./mapnav scenes: the machine profile's scene keys (``scene_store``, ``navverse``, ``grscenes``, ``vcplus``,
``isaac_envs``; the HF token from ``HF_TOKEN`` only), the SceneEnv built from them, the refusals before anything
starts, the runner's GPU lock as the harness's GPU hold, and each subcommand's arguments reaching the harness.
Temporary folders only: no store, no network, no GPU."""
import argparse
import json
import math
from pathlib import Path

import pytest

import mapnav_eval.scenes as sc
from mapnav_runner import gpu, machine as machine_mod, scenes_cli
from mapnav_runner.exits import EXIT_BUSY
from mapnav_runner.paths import REPO


def parse(argv):
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="command", required=True)
    scenes_cli.add_parser(sub)
    return p.parse_args(argv)


def cli(argv, machine):
    return scenes_cli.run(parse(argv), machine, log=lambda *_: None)


def navverse_data(root: Path) -> Path:
    """A stand-in NavVerse release: its marker and one scene's episodes."""
    data = root / "navverse_data"
    (data / "episodes" / "vcp").mkdir(parents=True)
    h = math.radians(120.0) / 2
    episode = {"scene_id": "vcp_amsterdam", "scene_type": "vcp", "path": "vc_plus/AMSTERDAM/AMSTERDAM_outdoor.usd",
               "start_position": [1.0, 2.0, 0.05], "start_rotation": [math.cos(h), 0.0, 0.0, math.sin(h)]}
    (data / "episodes" / "vcp" / "vcp_amsterdam.json").write_text(json.dumps({"episodes": [episode]}))
    release = sc.navverse.RELEASE
    (data / release["marker"]).write_text(json.dumps({"archive": release["archive"], "sha256": release["sha256"]}))
    return data


def test_the_profile_names_the_scene_store_and_navverse_and_refuses_what_it_does_not_know(tmp_path, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    profile = tmp_path / "machine.json"
    nv = {"data": str(tmp_path / "nv" / "navverse_data"), "repo": str(tmp_path / "nv"), "python": "/env/nv/python",
          "usd_python": "/env/usd/python"}
    profile.write_text(json.dumps({"scene_store": str(tmp_path / "scenes"), "navverse": nv}))
    m = machine_mod.load(profile)
    assert m.scene_store == tmp_path / "scenes" == m.scene_store_dir()
    assert m.navverse == {k: Path(v) for k, v in nv.items()}
    d = m.describe()
    assert d["scene_store"] == {"path": str(tmp_path / "scenes"), "exists": False, "default": False}
    assert d["navverse"]["repo"] == {"path": str(tmp_path / "nv"), "exists": False}
    assert d["hf_token"] == {"variable": "HF_TOKEN", "set": False}
    assert machine_mod.Machine().scene_store_dir() == Path("~/.cache/mapnav/scenes").expanduser()
    assert machine_mod.Machine().describe()["scene_store"]["default"] is True
    for body, words in (({"navverse": {"data": "/d", "conda": "/c"}}, "unknown navverse keys \\['conda'\\]"),
                        ({"navverse": "/d"}, "navverse must be an object"),
                        ({"grscenes": {"data": "/d", "repo": "/r"}}, "unknown grscenes keys \\['repo'\\]"),
                        ({"grscenes": "/d"}, "grscenes must be an object"),
                        ({"vcplus": {"overlays": "/o", "data": "/d"}}, "unknown vcplus keys \\['data'\\]"),
                        ({"vcplus": "/o"}, "vcplus must be an object"),
                        ({"isaac_envs": {"data": "/d", "server": "/s"}}, "unknown isaac_envs keys \\['server'\\]"),
                        ({"isaac_envs": "/d"}, "isaac_envs must be an object"),
                        ({"scene_stores": "/s"}, "unknown keys \\['scene_stores'\\]")):
        profile.write_text(json.dumps(body))
        with pytest.raises(ValueError, match=words):
            machine_mod.load(profile)
    profile.write_text(json.dumps({"hf_token": "tok-in-a-file"}))
    with pytest.raises(ValueError, match="HF_TOKEN environment variable only") as refused:
        machine_mod.load(profile)
    assert "tok-in-a-file" not in str(refused.value)


def _prepare_area_c(store: Path) -> Path:
    """A store in which carla:area_C counts as prepared (the files the scene source checks, empty)."""
    from mapnav_eval.scenes import SceneEnv, carla
    env = SceneEnv(store=store)
    carla.downloads(env).mkdir(parents=True)
    tars = carla.AREAS["area_C"]["tars"]
    for tar in tars:
        (carla.downloads(env) / tar).write_bytes(b"")
    (carla.bundle_dir(env) / "unpack.json").write_text(json.dumps({"tars": {t: {"sha256": carla.TARS[t]} for t in tars}}))
    stage = store / "area_C.usda"
    stage.write_text("#usda 1.0\n")
    manifest = carla.manifest_path(env, "area_C")
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"isaac_stage": str(stage), "mapnav_scene": {"bundle": {"revision": carla.REVISION}}}))
    return manifest


def test_a_runs_stage_is_the_profiles_or_the_prepared_scene(tmp_path):
    bare = machine_mod.Machine(scene_store=tmp_path / "empty")
    assert bare.area_manifest("C") is None
    assert any("area C has no Isaac stage: prepare it (./mapnav scenes prepare carla:area_C)" in p
               for p in bare.problems("placement", "C"))
    prepared = machine_mod.Machine(scene_store=tmp_path / "store")
    manifest = _prepare_area_c(tmp_path / "store")
    assert prepared.area_manifest("C") == manifest and not any("stage" in p for p in prepared.problems("placement", "C"))
    assert prepared.describe()["areas"]["C"]["stage"] == {"path": str(manifest), "exists": True}
    named = machine_mod.Machine(scene_store=tmp_path / "store", area_manifests={"C": tmp_path / "own.json"})
    assert named.area_manifest("C") == tmp_path / "own.json"                     # the profile's entry wins
    assert f"area_manifests.C: {tmp_path / 'own.json'} does not exist" in named.problems("placement", "C")


def test_the_hf_token_comes_from_its_variable_only_and_is_never_shown(monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    assert machine_mod.Machine().hf_token() is None and scenes_cli.scene_env(machine_mod.Machine()).hf_token is None
    monkeypatch.setenv("HF_TOKEN", "tok-xyz-123")
    m = machine_mod.Machine()
    env = scenes_cli.scene_env(m)
    assert m.hf_token() == "tok-xyz-123" == env.hf_token
    assert m.describe()["hf_token"] == {"variable": "HF_TOKEN", "set": True}
    assert "tok-xyz-123" not in json.dumps(m.describe()) + repr(m) + repr(env) + json.dumps(env.describe())


def test_the_scene_environment_comes_from_the_profile(tmp_path):
    m = machine_mod.Machine(scene_store=tmp_path / "s", isaac_python=Path("/isaac/python"),
                            go2_usd=Path("/assets/go2.usd"),
                            navverse={"data": tmp_path / "d", "repo": tmp_path / "r", "python": Path("/nv/python")})
    env = scenes_cli.scene_env(m)
    assert (env.store, env.repo, env.navverse_data, env.navverse_repo) == (tmp_path / "s", REPO, tmp_path / "d",
                                                                           tmp_path / "r")
    assert (env.navverse_python, env.usd_python, env.isaac_python, env.go2_usd) == (
        "/nv/python", None, "/isaac/python", Path("/assets/go2.usd"))
    assert sc.navverse.usd_python(env) == "/nv/python"                    # NavVerse's env has pxr (usd-core)
    assert (env.grscenes_data, env.grscenes_usd_python) == (None, None)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"grscenes": {"data": str(tmp_path / "gr"), "usd_python": "/env/usd/python"}}))
    gm = machine_mod.load(profile)
    assert gm.grscenes == {"data": tmp_path / "gr", "usd_python": Path("/env/usd/python")}
    assert gm.describe()["grscenes"]["data"] == {"path": str(tmp_path / "gr"), "exists": False}
    env = scenes_cli.scene_env(gm)
    assert (env.grscenes_data, env.grscenes_usd_python) == (tmp_path / "gr", "/env/usd/python")
    assert (env.vcplus_overlays, env.vcplus_usd_python) == (None, None)
    assert (env.isaac_envs_data, env.isaac_envs_usd_python) == (None, None)
    profile.write_text(json.dumps({"vcplus": {"overlays": str(tmp_path / "ov"), "usd_python": "/env/usd/python"},
                                   "navverse": {"data": str(tmp_path / "nv")}}))
    vm = machine_mod.load(profile)
    assert vm.vcplus == {"overlays": tmp_path / "ov", "usd_python": Path("/env/usd/python")}
    assert vm.describe()["vcplus"]["overlays"] == {"path": str(tmp_path / "ov"), "exists": False}
    env = scenes_cli.scene_env(vm)
    assert (env.vcplus_overlays, env.vcplus_usd_python, env.navverse_data) == (tmp_path / "ov", "/env/usd/python",
                                                                               tmp_path / "nv")
    profile.write_text(json.dumps({"isaac_envs": {"data": str(tmp_path / "ie"), "usd_python": "/env/usd/python"}}))
    im = machine_mod.load(profile)
    assert im.isaac_envs == {"data": tmp_path / "ie", "usd_python": Path("/env/usd/python")}
    assert im.describe()["isaac_envs"]["data"] == {"path": str(tmp_path / "ie"), "exists": False}
    env = scenes_cli.scene_env(im)
    assert (env.isaac_envs_data, env.isaac_envs_usd_python) == (tmp_path / "ie", "/env/usd/python")


def test_every_subcommand_takes_the_machine_profile():
    for argv in (["list"], ["check", "carla:area_C"], ["fetch", "carla"], ["fetch", "navverse"],
                 ["fetch", "navverse-exports"], ["fetch", "grscenes"], ["fetch", "vcplus"], ["fetch", "isaac_envs"],
                 ["fetch", "isaac_envs", "--scene", "office"], ["prepare", "carla:area_C"], ["probe", "carla:area_C"],
                 ["pack", "--out", "o"], ["unpack", "b"]):
        assert parse(["scenes", *argv, "--machine", "p.json"]).machine == "p.json"
        assert parse(["scenes", *argv]).machine is None
    a = parse(["scenes", "fetch", "carla", "--area", "area_C", "area_A", "--machine", "p.json"])
    assert (a.source, a.area, a.machine) == ("carla", ["area_C", "area_A"], "p.json")
    a = parse(["scenes", "fetch", "isaac_envs", "--scene", "office", "lobby", "--machine", "p.json"])
    assert (a.source, a.scene, a.machine) == ("isaac_envs", ["office", "lobby"], "p.json")
    assert parse(["scenes", "fetch", "isaac_envs"]).scene is None
    a = parse(["scenes", "fetch", "navverse", "--machine", "p.json", "--", "--repo-id", "x/y", "--machine", "q"])
    assert (a.machine, a.extra) == ("p.json", ["--", "--repo-id", "x/y", "--machine", "q"])   # after --: NavVerse's
    for bad in (["fetch", "navverse", "--area", "area_C"], ["fetch", "nope"], ["fetch", "carla", "--area"]):
        with pytest.raises(SystemExit):
            parse(["scenes", *bad])


def test_the_cli_lists_every_source(tmp_path, capsys):
    m = machine_mod.Machine(scene_store=tmp_path / "store", navverse={"data": navverse_data(tmp_path)})
    assert cli(["scenes", "list", "--json"], m) == 0
    rows = json.loads(capsys.readouterr().out)
    assert {r["source"] for r in rows} == {"bim", "carla", "grscenes", "isaac_envs", "navverse", "vcplus"}  # bim: P26
    names = {r["name"] for r in rows}
    assert {"carla:area_C", "carla:area_A", "navverse:vcp_amsterdam", "grscenes:home_MV7J6NIKTKJZ2AABAAAAAEI8",
            "grscenes:commercial_MWF4WLIKTIFZIAABAAAAABY8", "vcplus:BUDAPEST_1", "isaac_envs:office"} <= names
    gr = next(r for r in rows if r["source"] == "grscenes")              # pinned in the checkout, no data here
    assert gr["state"] == "missing" and "grscenes_data is not set" in gr["problems"][0]
    vc = next(r for r in rows if r["source"] == "vcplus")                # pinned in the checkout, no overlays here
    assert vc["state"] == "missing" and any("vcplus_overlays is not set" in p for p in vc["problems"])
    ie = next(r for r in rows if r["source"] == "isaac_envs")
    assert ie["state"] == "missing" and "isaac_envs_data is not set" in ie["problems"][0]
    assert cli(["scenes", "check", "navverse:vcp_amsterdam"], m) == scenes_cli.EXIT_FAILED     # checked: not ready
    assert "NEEDS PREPARE" in capsys.readouterr().out
    assert cli(["scenes", "list"], machine_mod.Machine(scene_store=tmp_path / "store")) == 0
    out = capsys.readouterr().out
    assert f"scene store: {tmp_path / 'store'}" in out and "navverse: no scenes listed: no NavVerse data" in out
    assert cli(["scenes", "check", "nope:x"], m) == scenes_cli.EXIT_REFUSED
    assert "refused: a scene name is <source>:<id>" in capsys.readouterr().err
    for argv in (["list", "--source", "nope"], ["prepare", "--all", "nope"]):        # a source the harness lacks
        assert cli(["scenes", *argv], m) == scenes_cli.EXIT_REFUSED, argv
        assert ("unknown scene source 'nope' (sources: bim, carla, grscenes, isaac_envs, navverse, vcplus)"
                in capsys.readouterr().err)
    assert not (tmp_path / "store").exists()                              # list and check write nothing


def test_a_request_the_profile_cannot_serve_is_refused_before_anything_starts(tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("HF_TOKEN", raising=False)
    for name in ("run_probe", "prepare", "fetch", "list_scenes", "get"):
        monkeypatch.setattr(sc, name, lambda *a, **k: pytest.fail("the harness was called"))
    m = machine_mod.Machine(experiments=tmp_path / "experiments", scene_store=tmp_path / "store")
    for argv, words in ((["probe", "carla:area_C"], ["does not set isaac_python, go2_usd"]),
                        (["fetch", "carla"], ["HF_TOKEN environment variable"]),
                        (["fetch", "navverse-exports"], ["HF_TOKEN environment variable"]),
                        (["fetch", "navverse"], ["does not set navverse.data, navverse.repo, navverse.python"]),
                        (["prepare", "navverse:vcp_amsterdam"],
                         ["does not set navverse.data, navverse.usd_python or navverse.python"]),
                        (["prepare", "--all", "navverse"], ["does not set navverse.data"]),
                        (["probe", "navverse:vcp_amsterdam"],
                         ["does not set navverse.data, navverse.usd_python or navverse.python, isaac_python, "
                          "go2_usd"]),
                        (["prepare", "grscenes:home_MV7J6NIKTKJZ2AABAAAAAEI8"],
                         ["does not set grscenes.data, grscenes.usd_python"]),
                        (["prepare", "--all", "grscenes"], ["does not set grscenes.data, grscenes.usd_python"]),
                        (["prepare", "vcplus:BUDAPEST_1"],
                         ["does not set navverse.data, vcplus.overlays, vcplus.usd_python"]),
                        (["prepare", "--all", "vcplus"],
                         ["does not set navverse.data, vcplus.overlays, vcplus.usd_python"]),
                        (["prepare", "navverse:vcp_amsterdam", "vcplus:BUDAPEST_1"],          # navverse.data once
                         ["does not set navverse.data, navverse.usd_python or navverse.python, vcplus.overlays, "
                          "vcplus.usd_python"]),
                        (["prepare", "isaac_envs:office"], ["does not set isaac_envs.data, isaac_envs.usd_python"]),
                        (["probe", "isaac_envs:office"],
                         ["does not set isaac_envs.data, isaac_envs.usd_python, isaac_python, go2_usd"]),
                        (["fetch", "isaac_envs"], ["does not set isaac_envs.data"])):
        assert cli(["scenes", *argv], m) == scenes_cli.EXIT_REFUSED, argv
        err = capsys.readouterr().err
        assert err.startswith("refused: ") and all(w in err for w in words), (argv, err)
        assert "machine.json, absent" in err or "HF_TOKEN" in err
    assert not (tmp_path / "store").exists() and not (tmp_path / "experiments").exists()


def test_the_gpu_hold_is_the_runner_lock_on_the_profile_s_lock_file(tmp_path, monkeypatch, capsys):
    lock = tmp_path / "gpu.lock"
    m = machine_mod.Machine(gpu_lock=lock, scene_store=tmp_path / "store")
    holds = []

    def fake_prepare(name, env, *, force=False, gpu_hold=None, log=print):
        with gpu_hold({"what": f"prepare {name}"}) as held:
            holds.append((held.path, held.wait_s, held.record["what"], gpu.status(lock)["free"]))
        return Path("/m.json")

    monkeypatch.setattr(sc, "prepare", fake_prepare)
    assert cli(["scenes", "prepare", "carla:area_C"], m) == 0
    assert cli(["scenes", "prepare", "carla:area_C", "--wait-gpu", "5"], m) == 0
    assert cli(["scenes", "prepare", "carla:area_C", "--wait-gpu"], m) == 0
    assert holds == [(lock, w, "prepare carla:area_C", False) for w in (0.0, 5.0, None)]
    assert gpu.status(lock)["free"] is True
    capsys.readouterr()
    with gpu.Hold(lock, {"run_id": "another-run"}, log=lambda *_: None):
        assert cli(["scenes", "prepare", "carla:area_C"], m) == EXIT_BUSY
    err = capsys.readouterr().err
    assert err.startswith("refused: the GPU lock") and "another-run" in err


def test_the_probe_command_passes_its_arguments_to_the_harness(tmp_path, monkeypatch, capsys):
    seen = {}

    def fake_probe(name, starts, out, env, *, gpu_hold, **kw):
        seen.update(name=name, starts=starts, out=out, env=env, kw=kw, hold=gpu_hold({"what": "probe"}))
        return {"load_s": 1.0, "starts": [{"start": list(s)} for s in starts]}

    monkeypatch.setattr(sc, "run_probe", fake_probe)
    monkeypatch.setattr(sc, "starts", lambda name, env, k=3: [(5.0, 6.0, 0.05, 90.0)] * k)
    m = machine_mod.Machine(experiments=tmp_path / "experiments", isaac_python=Path("/isaac/python"),
                            go2_usd=Path("/assets/go2.usd"), gpu_lock=tmp_path / "gpu.lock")
    assert cli(["scenes", "probe", "carla:area_C", "--start", "1,2,auto,30", "--feet", "0.5,0.4", "--scan", "1.5",
                "--wait-gpu"], m) == 0
    assert seen["name"] == "carla:area_C" and seen["starts"] == [(1.0, 2.0, None, 30.0)]
    assert seen["kw"] == {"walk_m": 2.0, "frames": False, "scan_m": 1.5, "feet_m": (0.5, 0.4),
                          "body_m": sc.GO2_BODY_M, "kinds": [scenes_cli.GIVEN_START]}
    assert seen["out"].parent == tmp_path / "experiments" / "scene-probe"
    assert seen["out"].name.startswith("carla_area_C-") and seen["hold"].wait_s is None
    assert seen["env"].isaac_python == "/isaac/python" and seen["env"].go2_usd == Path("/assets/go2.usd")
    assert cli(["scenes", "probe", "carla:area_C", "--starts", "2", "--auto-z", "--out", str(tmp_path / "o")], m) == 0
    assert seen["starts"] == [(5.0, 6.0, None, 90.0)] * 2 and seen["out"] == tmp_path / "o"
    assert seen["kw"]["kinds"] == [sc.EPISODE_START] * 2                 # a source without labels: episode starts
    assert seen["kw"]["feet_m"] == sc.GO2_FEET_M and seen["hold"].wait_s == 0.0
    assert cli(["scenes", "probe", "carla:area_C", "--start", "1,2,30"], m) == 2
    assert "--start takes x,y,z|auto,yaw_deg" in capsys.readouterr().err
    with pytest.raises(SystemExit):
        parse(["scenes", "probe", "carla:area_C", "--feet", "0.5"])


def test_fetch_pack_and_unpack_reach_the_harness_with_the_token_and_their_arguments(tmp_path, monkeypatch, capsys):
    calls = []
    monkeypatch.setattr(sc, "fetch", lambda source, env, **kw: calls.append((source, env.hf_token, kw)) or (
        {"downloader_exit": 3} if source == "navverse" else {"tars": {}}))
    monkeypatch.setattr(sc.navverse, "pull", lambda env, log=print: calls.append(("pull", env.hf_token)) or {})
    monkeypatch.setattr(sc.navverse, "pack", lambda env, out, ids=None: calls.append(("pack", out, ids)) or {})
    monkeypatch.setattr(sc.navverse, "unpack", lambda env, bundle: calls.append(("unpack", bundle)) or {})
    monkeypatch.setenv("HF_TOKEN", "tok-f")
    nv = {"data": tmp_path / "d", "repo": tmp_path / "r", "python": Path("/nv/python")}
    m = machine_mod.Machine(scene_store=tmp_path / "store", navverse=nv)
    assert cli(["scenes", "fetch", "carla", "--area", "area_C"], m) == 0
    assert cli(["scenes", "fetch", "navverse-exports"], m) == 0
    assert cli(["scenes", "fetch", "navverse", "--", "--repo-id", "x/y"], m) == scenes_cli.EXIT_FAILED  # it failed
    assert cli(["scenes", "pack", "--out", str(tmp_path / "b"), "navverse:vcp_amsterdam", "vcp_rome"], m) == 0
    assert cli(["scenes", "unpack", str(tmp_path / "b")], m) == 0
    assert cli(["scenes", "fetch", "carla"], m) == 0
    assert calls == [("carla", "tok-f", {"areas": ["area_C"]}), ("pull", "tok-f"),
                     ("navverse", "tok-f", {"extra_args": ["--repo-id", "x/y"]}),
                     ("pack", tmp_path / "b", ["vcp_amsterdam", "vcp_rome"]), ("unpack", tmp_path / "b"),
                     ("carla", "tok-f", {"areas": None})]


def test_prepare_says_how_far_it_got(tmp_path, monkeypatch, capsys):
    """Nothing prepared: refused (2); some prepared, some refused: done, and it failed (1); all prepared: 0."""
    def prepare(name, env, force=False, gpu_hold=None):
        if name == "carla:area_A":
            raise sc.SceneError("not fetched")
        return "ready"
    monkeypatch.setattr(sc, "prepare", prepare)
    m = machine_mod.Machine(scene_store=tmp_path / "store")
    assert cli(["scenes", "prepare", "carla:area_C"], m) == scenes_cli.EXIT_OK
    assert cli(["scenes", "prepare", "carla:area_A", "carla:area_C"], m) == scenes_cli.EXIT_REFUSED
    assert cli(["scenes", "prepare", "carla:area_C", "carla:area_A"], m) == scenes_cli.EXIT_FAILED
    assert cli(["scenes", "prepare", "--keep-going", "carla:area_A", "carla:area_C"], m) == scenes_cli.EXIT_FAILED
    assert "1 of 2 refused: carla:area_A" in capsys.readouterr().err


def test_the_isaac_envs_fetch_reaches_the_harness_with_its_scenes_and_no_token(tmp_path, capsys, monkeypatch):
    """NVIDIA's asset server is public: the fetch needs the data folder only, never the HF token, and passes the
    scenes asked (none: every pinned scene) to the harness, whose record it prints."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    asked = []

    def fake_fetch(source, env, **kw):
        asked.append((source, env.isaac_envs_data, kw.get("scene_ids")))
        return {"source": source, "fetched": 0}
    monkeypatch.setattr(sc, "fetch", fake_fetch)
    m = machine_mod.Machine(scene_store=tmp_path / "store", isaac_envs={"data": tmp_path / "ie"})
    assert cli(["scenes", "fetch", "isaac_envs"], m) == scenes_cli.EXIT_OK
    assert cli(["scenes", "fetch", "isaac_envs", "--scene", "office"], m) == scenes_cli.EXIT_OK
    assert asked == [("isaac_envs", tmp_path / "ie", None), ("isaac_envs", tmp_path / "ie", ["office"])]
    assert capsys.readouterr().out.count('"source": "isaac_envs"') == 2         # each fetch's record, printed


def test_the_grscenes_fetch_is_not_built_and_says_what_to_get(tmp_path, capsys, monkeypatch):
    """No download of GRScenes is built (its homes come as split archives of about 51 GB): the command refuses,
    naming the release, its revision and where to unpack it, without the HF token and without touching the store."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    m = machine_mod.Machine(scene_store=tmp_path / "store")
    assert cli(["scenes", "fetch", "grscenes"], m) == scenes_cli.EXIT_REFUSED
    err = capsys.readouterr().err
    assert err.startswith("refused: a fetch of GRScenes is not built: get InternRobotics/GRScenes at 4760b903")
    assert "home_scenes.z01" in err and "grscenes.data" in err and "HF_TOKEN" not in err
    assert not (tmp_path / "store").exists()


def test_the_vcplus_fetch_is_not_built_and_says_where_its_inputs_come_from(tmp_path, capsys, monkeypatch):
    """No fetch of a VC+ area is built: the command refuses, naming where NavVerse's release and MapLadder's overlays
    come from and the profile keys that name them, without the HF token and without touching the store."""
    monkeypatch.delenv("HF_TOKEN", raising=False)
    m = machine_mod.Machine(scene_store=tmp_path / "store")
    assert cli(["scenes", "fetch", "vcplus"], m) == scenes_cli.EXIT_REFUSED
    err = capsys.readouterr().err
    assert err.startswith("refused: a fetch of the VC+ areas is not built: NavVerse's release (navverse_v1_july23")
    assert "./mapnav scenes fetch navverse" in err and "vcplus.overlays" in err and "navverse.data" in err
    assert "HF_TOKEN" not in err and not (tmp_path / "store").exists()
