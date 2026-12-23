"""The run's camera rig (rigs are data, owner request 2026-10-22): ``./mapnav run --rig NAME|FILE`` resolves it into the
run's spec and run config (any declared rig, a comparison run included), checks every harness role's camera option
against it before anything starts (exit 2, no run folder), and refuses a malformed or unknown rig the same way."""
import json

import pytest

import pin_design_contract as pin
from mapnav_eval.sim.rig import default_rig, load
from mapnav_runner import episode, machine as machine_mod
from mapnav_runner.__main__ import main

EPISODE = "area_C-L2-dev-0029"
FOUR = "ring_b000,ring_b060,ring_b180,ring_b240"           # one ring6_down camera nearest each direction


def spec(harness, **kw):
    """A comparison run's spec (every frontier model named)."""
    return episode.make_spec(harness, EPISODE, machine_mod.Machine(), models=pin.named(harness), **kw)


def test_the_bodys_rig_unless_the_run_names_one():
    from mapnav_runner import truth
    frame = truth.files("C")["area_frame"]
    s = spec("mip_nav")                                         # the point, a run's default body: its centre rig
    centre = load("centre")
    assert s.rig == centre.as_dict() and episode.run_config(s, frame).rig_sha256 == centre.sha256
    go2 = spec("mip_nav", body="go2")                           # a body with no rig of its own
    assert go2.rig == default_rig().as_dict() and episode.run_config(go2, frame).rig_sha256 == default_rig().sha256
    assert spec("mip_nav", body="isolation_point").rig == centre.as_dict()     # it is told it is the point
    assert spec("mip_nav", rig="default").rig == default_rig().as_dict()
    ring = spec("mip_nav", rig="ring6_down")                    # a comparison run on another declared rig
    assert ring.purpose == "comparison" and ring.rig["rig_sha256"] == load("ring6_down").sha256
    assert episode.run_config(ring, frame).camera_rig().camera_ids == load("ring6_down").camera_ids
    assert episode.spec_record(ring)["rig"] == ring.rig


def test_a_rig_that_cannot_serve_a_role_is_refused_before_the_run():
    with pytest.raises(episode.Refused, match=r"the rig 'ring6_down' cannot serve mip_nav: option navigator_cameras: "
                                              r"the rig has no camera \['front_b000'\]"):
        spec("mip_nav", rig="ring6_down", options={"navigator_cameras": "front_b000"})
    s = spec("mip_nav", rig="ring6_down", options={"navigator_cameras": FOUR})
    assert s.options["navigator_cameras"] == FOUR
    assert spec("mip_nav", rig="ring6_down").options["navigator_cameras"] == "all"       # every camera it has
    with pytest.raises(episode.Refused, match=r"cannot serve mip_nav: option navigator_cameras: the rig has no camera"):
        episode.make_spec("mip_nav", EPISODE, machine_mod.Machine(), purpose="diagnostic", rig="front_pair",
                          options={"navigator_cameras": "front_b000"})


def test_a_malformed_or_unknown_rig_is_refused(tmp_path):
    with pytest.raises(episode.Refused, match="no shipped rig 'nope'"):
        spec("mip_nav", rig="nope")
    bad = tmp_path / "bad.json"
    bad.write_text(json.dumps({"schema": "mapnav.rig/1", "name": "bad", "cameras": [{"id": "a", "fov": 9}]}))
    with pytest.raises(episode.Refused, match="unknown keys"):
        spec("mip_nav", rig=str(bad))


def test_the_command_refuses_in_one_line_and_leaves_no_run_folder(tmp_path, monkeypatch, capsys):
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    monkeypatch.setenv("MAPNAV_MACHINE", str(profile))
    status = main(["run", "--harness", "mip_nav", "--episode", EPISODE, "--mode", "placement", "--rig", "ring6_down",
                   "--option", "navigator_cameras=front_b000",
                   *[a for role, model in pin.named("mip_nav").items() for a in ("--model", f"{role}={model['model']}")]])
    err = capsys.readouterr().err
    assert status == 2 and err.startswith("refused: the rig 'ring6_down' cannot serve mip_nav") and err.count("\n") == 1
    assert not (tmp_path / "experiments").exists()


def _rig2(tmp_path, channels):
    """A mapnav.rig/2 file: the centre rig's four cameras, each with these channels."""
    doc = {"schema": "mapnav.rig/2", "name": "v2", "sensors": [
        {"id": c["id"], "kind": "camera", **{k: v for k, v in c.items() if k not in ("id", "rgb", "depth")},
         "channels": list(channels)} for c in load("centre").document["cameras"]]}
    path = tmp_path / "v2.json"
    path.write_text(json.dumps(doc))
    return str(path)


def test_the_plan_checks_the_data_types_a_harness_reads_against_the_rig(tmp_path):
    """fw-16: a harness declares its reads (MapGPT: rgb and depth; mip_nav: rgb, and its cell's tools' data types through
    tool_input) and the plan refuses a rig whose cameras lack one, before the run folder exists."""
    rgb_only = _rig2(tmp_path, ["rgb"])
    assert spec("mip_nav", rig=rgb_only).rig["schema"] == "mapnav.rig/2"           # its views read rgb alone
    with pytest.raises(episode.Refused, match=r"cannot serve mapgpt: SENSOR-READS: the harness reads 'depth' and camera "
                                              r"'front_b000' of the rig gives none"):
        spec("mapgpt", rig=rgb_only)
    assert spec("mapgpt", rig=_rig2(tmp_path, ["rgb", "depth"])).rig["schema"] == "mapnav.rig/2"


def test_a_harness_may_read_a_lidar_channel_of_a_rig_that_has_one():
    """fw-16 and O83's point cloud: a declared read ``lidar0.ranges`` passes on the shipped default_lidar rig and is
    refused, by name, on the default rig, which has no lidar."""
    from mapnav_agent.config import read_problems
    assert read_problems(("rgb", "lidar0.ranges"), (), {}, load("default_lidar").channel_summary()) == []
    [refused] = read_problems(("rgb", "lidar0.ranges"), (), {}, load("default").channel_summary())
    assert refused.startswith("SENSOR-READS: the harness reads 'lidar0.ranges' and the rig has no such channel")
