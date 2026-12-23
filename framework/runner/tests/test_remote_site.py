"""The machine profile's remote site (``sim_site``) and how a run uses it: the profile names a site (an object or a
site file), ``./mapnav machine`` shows it and what this machine still lacks for it, and a run then starts its server
through the harness's remote shim on that site, takes no GPU lock of this machine and records the site. The episode
here runs on the loopback site with the CPU kinematic backend (no Isaac, no GPU, no ssh); a whole episode with a
stand-in method through the site is in test_episode.py."""
import dataclasses
import json
import sys
from pathlib import Path

import pytest

from mapnav_eval.sim.launch import EVAL_SRC

from mapnav_runner import episode, machine as machine_mod
from mapnav_runner.exits import EXIT_REFUSED
from mapnav_runner.paths import REPO

from runner_support import loopback_site
from test_episode import EPISODE, TRUE_START_NODE


def loopback(tmp_path, **changes) -> dict:
    return loopback_site(tmp_path, **changes)


def test_the_profile_names_a_site_inline_or_by_file(tmp_path, monkeypatch, capsys):
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"sim_site": loopback(tmp_path), "gpu_lock": str(tmp_path / "site_gpu.lock")}))
    m = machine_mod.load(profile)
    assert m.site().name == "loopback-runner" and m.site_problems() == []
    (tmp_path / "login1.json").write_text(json.dumps(loopback(tmp_path, name="by-file")))
    profile.write_text(json.dumps({"sim_site": str(tmp_path / "login1.json")}))
    assert machine_mod.load(profile).site().name == "by-file"
    for bad in (3, [], ""):
        profile.write_text(json.dumps({"sim_site": bad}))
        monkeypatch.setenv("MAPNAV_MACHINE", str(profile))
        with pytest.raises(SystemExit) as info:
            machine_mod.load_or_refuse()
        err = capsys.readouterr().err
        assert info.value.code == EXIT_REFUSED and "sim_site must be a site object or the path of a site file" in err
        assert len(err.strip().splitlines()) == 1


def test_what_a_run_on_the_site_still_needs(tmp_path):
    """No isaac_python (the site names its python), but the site itself, its executables here, the mirrors a launch
    needs by the launch's own rules (this checkout's harness under a verify mirror, the repository and the Go2 asset
    under a mirror), a local site's lock that is this machine's, and still the area's manifest and the Go2 asset (the
    site's copies are checked against them, or recorded for a site's own manifest)."""
    profile = tmp_path / "machine.json"
    m = machine_mod.Machine(profile=profile, sim_site=loopback(tmp_path, mirror=[
        {"local": str(REPO), "remote": str(REPO), "mode": "verify"},
        {"local": str(tmp_path), "remote": str(tmp_path), "mode": "verify"}]), area_manifests={"C": tmp_path / "m.json"},
        go2_usd=tmp_path / "go2.usd", gpu_lock=tmp_path / "site_gpu.lock")
    needs = m.problems("placement", "C", remote=True)
    assert needs == [f"area_manifests.C: {tmp_path / 'm.json'} does not exist",
                     f"go2_usd: {tmp_path / 'go2.usd'} does not exist"]
    unmirrored = dataclasses.replace(m, sim_site=loopback(tmp_path))         # the asset under no mirror: refused
    assert unmirrored.site_problems() == [f"sim_site loopback-runner: MAPNAV_GO2_USD {tmp_path / 'go2.usd'} is under "
                                          "no folder the site loopback-runner mirrors, and it is not copied alone: "
                                          "mirror its folder (the site's mirror)"]
    other_lock = dataclasses.replace(m, gpu_lock=tmp_path / "another.lock")
    assert other_lock.site_problems() == [f"sim_site loopback-runner: a local site is this machine, so its host holds "
                                          f"this machine's GPU lock; its gpu_lock {tmp_path / 'site_gpu.lock'} is not "
                                          f"the profile's ({tmp_path / 'another.lock'})"]
    assert not any("isaac_python" in line for line in needs)
    assert any("isaac_python" in line for line in m.problems("placement", "C"))      # a run on this machine
    narrow = dataclasses.replace(m, sim_site=loopback(tmp_path, mirror=[
        {"local": str(REPO / "data" / "truth"), "remote": "/site/truth", "mode": "verify"},
        {"local": str(tmp_path), "remote": str(tmp_path), "mode": "verify"}]))
    assert narrow.site_problems() == [
        f"sim_site loopback-runner: PYTHONPATH entry {EVAL_SRC} is under no verify mirror of the site "
        "loopback-runner: code on the site is checked by sha256 against this machine's",
        f"sim_site loopback-runner: MAPNAV_REPO {REPO} is under no folder the site loopback-runner mirrors"]
    broken = dataclasses.replace(m, sim_site={**loopback(tmp_path), "transport": "pigeon"})
    assert broken.site_problems()[0].startswith(f"sim_site: sim_site of {profile} (loopback-runner): transport "
                                                "'pigeon' is not one of")
    missing = dataclasses.replace(m, sim_site=tmp_path / "absent.json")
    assert missing.site_problems() == [f"sim_site: site file {tmp_path / 'absent.json'}: No such file or directory"]


def test_machine_shows_the_site(tmp_path):
    m = machine_mod.Machine(profile=tmp_path / "machine.json", sim_site=loopback(tmp_path),
                            gpu_lock=tmp_path / "site_gpu.lock")
    shown = m.describe()["sim_site"]
    assert shown["source"] == "inline" and shown["name"] == "loopback-runner" and shown["transport"] == "local"
    assert shown["python"] == sys.executable and shown["still_needs"] == []
    assert shown["mirror"] == [{"local": str(REPO), "remote": str(REPO), "mode": "verify"}]
    assert all(not any("isaac_python" in line for line in area["still_needs"]["placement"])
               for area in m.describe()["areas"].values())
    assert machine_mod.Machine().describe()["sim_site"] is None


def _world(tmp_path):
    world = tmp_path / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    return world


def test_a_placement_run_on_the_loopback_site(built_inputs, tmp_path):
    m = machine_mod.Machine(experiments=tmp_path / "experiments", gpu_lock=tmp_path / "this_machine.lock")
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="site")
    sim = dataclasses.replace(episode.Sim.kinematic(_world(tmp_path)), site=loopback(tmp_path))
    status = episode.execute(spec, m, inputs_root=built_inputs, sim=sim, log=lambda s: None)
    trial = m.experiments / "runs/mapgpt/site"
    report = json.loads((trial / "report.json").read_text())
    assert status == episode.EXIT_OK and report["status"] == "PLACEMENT_ONLY_OK", report.get("error")
    assert report["gpu_lock"] is None and not (tmp_path / "this_machine.lock").exists()   # no lock of this machine
    assert (report["sim"]["ready_timeout_s"], report["sim"]["start_allowance"]) == (300, None)
    site = report["sim"]["site"]
    assert (site["name"], site["transport"], site["gpu_lock"]) == ("loopback-runner", "local",
                                                                  str(tmp_path / "site_gpu.lock"))
    assert json.loads(Path(site["file"]).read_text()) == loopback(tmp_path) and site["file"] == str(
        trial / "evaluation" / episode.SITE_FILE)
    assert site["job"]["host"] and site["launch_id"] and site["job"]["gpus"] == "not asked (a CPU server)"
    # the simulator's code as the site checked it before its server started: the evaluation package's digest is this
    # checkout's (the clean round's watcher compares it with the pinned checkout's)
    from mapnav_eval.hashing import tree_sha256
    from mapnav_eval.remote.link import CODE_SUFFIXES
    verified = site["inputs_verified"]
    assert verified["mismatches"] == [] and verified["count"] >= 1
    assert tree_sha256(EVAL_SRC, CODE_SUFFIXES) in verified["code"].values()
    assert report["start_verification"]["accepted"] and report["start_verification"]["true_start_node"] == \
        TRUE_START_NODE
    assert next((trial / "harness").rglob("run.json")).is_file()                  # the run folder came back
    log = next((trial / "evaluation" / "harness").glob("server_*.log")).read_text()
    assert "launch " in log and "done: server exit 0" in log and "final copy-back complete" in log
    staged = [x for x in json.loads(log.split("): ", 1)[1].splitlines()[0])["argv"] if "/inputs/" in x]
    assert staged, "the start table and the run config were copied into the launch"


def test_a_run_on_a_site_refuses_what_belongs_to_this_machines_lock(built_inputs, tmp_path):
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    spec = episode.make_spec("mapgpt", EPISODE, m, purpose="diagnostic", mode="placement", run_name="w")
    sim = dataclasses.replace(episode.Sim.kinematic(_world(tmp_path)), site=loopback(tmp_path))
    with pytest.raises(episode.Refused, match="--wait-gpu waits for this machine's GPU lock; the simulator runs on "
                                              "the site loopback-runner"):
        episode.execute(spec, m, inputs_root=built_inputs, sim=sim, wait_gpu_s=None, log=lambda s: None)
    with pytest.raises(ValueError, match="holds the site's own GPU lock"):
        episode.episode_servers(sim, None, None, start_table=tmp_path, runs_root=tmp_path, truth={},
                                config_dir=tmp_path, log_dir=tmp_path, hold=object())


def test_a_run_reads_the_site_from_the_profile(tmp_path):
    """``Sim.remote``: the machine's paths for the server, no isaac_python, the validated site; a bad site refuses."""
    m = machine_mod.Machine(sim_site=loopback(tmp_path), area_manifests={"C": tmp_path / "m.json"},
                            go2_usd=tmp_path / "go2.usd")
    sim = episode.Sim.remote(m, "C")
    assert sim.python == "" and sim.site == loopback(tmp_path) and sim.args == ("--area-manifest",
                                                                                str(tmp_path / "m.json"))
    assert dict(sim.env) == {"MAPNAV_REPO": str(REPO), "MAPNAV_GO2_POLICY": str(
        REPO / "data/assets/policies/go2_upright_curb_isaaclab/model_2298.pt"), "MAPNAV_GO2_USD": str(tmp_path / "go2.usd")}
    bad = dataclasses.replace(m, sim_site={**loopback(tmp_path), "schema": "x"})
    with pytest.raises(episode.Refused, match="schema 'x' is not 'mapnav.sim_site/1'"):
        episode.Sim.remote(bad, "C")


def test_a_stage_that_allows_a_longer_start_keeps_it_for_the_start_on_a_site(tmp_path, monkeypatch):
    """Through a site the runner waits the cap wait every stage gets (300 s less shim.START_RESERVE_S) and then the
    start the stage's manifest allows (a GRScenes home's 600 s: 750 s in all), and the shim is told the allowance, which
    it keeps for the start (``shim.cap_wait``), so the start is never cut to START_RESERVE_S; a stage that declares
    none is waited for 300 s, as before."""
    from mapnav_eval.remote import shim
    from mapnav_eval.scenes import grscenes
    from test_episode import _launch_of
    home = grscenes.START_ALLOWANCE["home"]
    h2 = tmp_path / "h2.json"
    h2.write_text(json.dumps({"isaac_stage": str(tmp_path / "stage.usd"), "start_allowance": home}))
    m = machine_mod.Machine(sim_site=loopback(tmp_path), area_manifests={"C": tmp_path / "m.json", "mlH2": h2},
                            go2_usd=tmp_path / "go2.usd")
    c, slow = episode.Sim.remote(m, "C"), episode.Sim.remote(m, "mlH2")
    assert c.ready_timeout_s is episode.SERVER_READY_TIMEOUT_S == 300
    assert slow.ready_timeout_s == 300 - shim.START_RESERVE_S + 600 == 750
    plain, launch = _launch_of(c, tmp_path / "c", monkeypatch), _launch_of(slow, tmp_path / "h2", monkeypatch)
    assert plain["ready_timeout_s"] == 300 and "start_allowance_s" not in plain
    assert (launch["ready_timeout_s"], launch["start_allowance_s"]) == (750, 600.0)
    assert shim.cap_wait(launch["ready_timeout_s"], launch["start_allowance_s"]) == shim.cap_wait(300) == 150
