"""J3 and J4, through the real binding: a whole mip_nav trip of the free cell ``map2world_free_walk`` (the real Claude Code CLI
and MIP's bridge on MIP's scripted endpoint: no model, no token) run by the runner on the CPU world, as
``./mapnav conformance``'s runner trip runs it. Every picture the trip sent (the map as mip_nav sends it, each view
fitted to 640 x 360, marked and encoded) is verified by the post-run picture check, and the record's integrity holds
the counts, which a comparison takes. On 10 Nov 2026 every such trip verified none of them (9 sent, 9 unverified).
The run ledger's depth readings are recorded compressed (``mapnav_toolkit.depth_record``), each reading back bit for
bit as the content its key names, and the run folder passes its seal and every post-run check.

It runs one mip_nav trip on MIP's fixed ports: CONTRIBUTING.md "Tests" (a mip_nav real-CLI trip test)."""
import json

import pytest

from mapnav_runner import conformance, designs, episode


@pytest.fixture
def process_kept():
    """The conformance context imports its stand-in perception plug-in into this process (``build_inputs``: the model
    family registry, ``sys.path``, the module): left as found afterwards, as ``conformance.check`` leaves it, or every
    later test of the one-process suite that registers those families is refused (found at round 2's integration)."""
    with conformance._process_kept():
        yield


@pytest.mark.parametrize("setting", ["U", "K"])
def test_every_picture_a_free_trip_sent_is_verified(tmp_path, setting, process_kept):
    ctx = conformance._Context(designs.get("mip_nav"), tmp_path)
    root = ctx.build_inputs()
    world = tmp_path / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    spec = episode.make_spec("mip_nav", conformance.EPISODE, ctx.machine, purpose="diagnostic", mode="full",
                             run_name="pictures", setting=setting, caps=dict(conformance.TRIP_CAPS),
                             options={"cell": "map2world_free_walk"}, sim="kinematic",
                             method_plugins=[conformance.STAND_IN_PERCEPTION_MODULE])
    assert designs.get("mip_nav").free_in(spec.options)          # a free cell: no model is called
    episode.execute(spec, ctx.machine, allow_model_calls=True, inputs_root=root,
                    sim=episode.Sim.kinematic(world), log=lambda line: None)
    trial = ctx.machine.experiments / "runs" / "mip_nav" / "pictures"
    report = json.loads((trial / "report.json").read_text())
    assert report["status"] in ("COMPLETED", "METHOD_ENDED_BEFORE_INIT"), (report["status"], report.get("error"))
    check = report["pictures_check"]
    counts = check["counts"]
    assert counts["sent"] >= 2 and counts["unverified"] == 0 and counts["missing"] == 0, counts
    assert counts["map"] == 1 and counts["frame_jpeg"] == counts["sent"] - 1, counts
    rows = check["pictures"]
    [shown] = [r for r in rows if r["kind"] == "map"]
    assert shown["map_rule"] == ("start_arrow" if setting == "K" else "as_sent")
    assert all(r.get("fitted") is True and r["mark"].startswith("look ") for r in rows if r["kind"] == "frame_jpeg")
    record = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert record["integrity"]["pictures"] == counts
    from mapnav_eval.score import integrity_refusal
    assert integrity_refusal(record, "comparison") is None        # its integrity is clean: a comparison would take it
    from mapnav_runner import run_manifest
    from mapnav_toolkit import depth_record
    sensors = sorted((trial / "method" / "ledger" / "sensors").iterdir())
    assert sensors and all(f.name.endswith(depth_record.SUFFIX) for f in sensors)
    for f in sensors:
        depth_record.read(f, f.name[:-len(depth_record.SUFFIX)])        # bit for bit the reading its key names
    assert run_manifest.verify(trial) is None                           # sealed as it was left
    assert report["events_check"]["valid"] is True and report["leak_scan"]["clean"] is True
    assert report["config_check"]["ok"] is True and report["arrival_check"]["ok"] is True
