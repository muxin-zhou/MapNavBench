"""The record's ``integrity`` (review 1.3.1): what the post-run leak scan and picture check found goes into the episode
record, a comparison never takes a record whose scan found truth, could not read a file or is not recorded, and the
simulator keeps each rendered frame's pixel hash in the truth dump so a picture a model was sent can be traced to it.
CPU only (kinematic backend)."""
import copy
import hashlib
import json

import numpy as np
import pytest

from eval_support import small_config
from mapnav_eval import score
from mapnav_eval.hashing import pixels_sha256
from mapnav_eval.score import EvalChannel
from mapnav_eval.sim import BackendSim, Pose2D
from mapnav_eval.sim.backend_sim import rgb_sha256
from mapnav_eval.sim.kinematic import KinematicBackend
from test_pairing import META, _meta, _rec

CLEAN = {"truth": "t", "files_scanned": 3, "hits_total": 0, "hits": [], "files_with_hits": [], "unreadable": [],
         "clean": True}


@pytest.mark.parametrize("leak, state, hits", [
    (CLEAN, "clean", {"count": 0, "files": []}),
    ({**CLEAN, "hits_total": 3, "hits": [{"file": "calls/0002/prompt.txt"}], "clean": False,
      "files_with_hits": ["calls/0002/prompt.txt", "calls/0001/tools.json"]}, "hits",
     {"count": 3, "files": ["calls/0001/tools.json", "calls/0002/prompt.txt"]}),
    ({**CLEAN, "unreadable": [{"file": "calls/0001/prompt.txt", "error": "OSError"}], "clean": None}, "incomplete",
     {"count": 0, "files": []}),
    ({"error": {"type": "KeyError", "message": "x"}, "clean": None}, "incomplete", None),
    ({"skipped": "no truth dump (t)", "skip": "no_truth", "clean": None}, "incomplete", None),
    ({"skipped": "no method records (m)", "skip": "no_records", "clean": None}, "no_records", None),
    (None, None, None),
])
def test_the_leak_scan_s_result_becomes_the_record_s_integrity(leak, state, hits):
    integrity = score.integrity_fields(leak, {"counts": {"sent": 2}})
    assert integrity == {"leak_scan": state, "leak_hits": hits, "pictures": {"sent": 2}, "channel_reads": None}
    assert score.integrity_fields(leak)["pictures"] is None


def test_a_channel_read_above_the_methods_privilege_reaches_the_record_and_keeps_it_out_of_comparisons():
    """fw-16: report.json's channel_reads becomes integrity.channel_reads, and a hit refuses the record as a leak hit
    does (a diagnostic one is warned, not refused); a record of before, without the field, still validates and pairs."""
    assert score.integrity_fields(CLEAN, None, {"clean": False, "hits_total": 1})["channel_reads"] == "hits"
    assert score.integrity_fields(CLEAN, None, {"clean": True})["channel_reads"] == "clean"
    assert score.integrity_fields(CLEAN, None, {"clean": None, "skipped": "no truth dump"})["channel_reads"] is None
    rec = _rec("hm4", "e1")
    for state in (*score.CHANNEL_READ_STATES, None):
        assert score.validate({**rec, "integrity": {**rec["integrity"], "channel_reads": state}}) == []
    assert score.validate({**rec, "integrity": {**rec["integrity"], "channel_reads": "fine"}})
    before = {**rec, "integrity": {k: v for k, v in rec["integrity"].items() if k != "channel_reads"}}
    assert score.validate(before) == [] and score.integrity_refusal(before, "comparison") is None
    hit = {**rec, "integrity": {**rec["integrity"], "channel_reads": "hits"}}
    assert "a channel above the method's privilege" in score.integrity_refusal(hit, "comparison")
    assert score.integrity_refusal(hit, "diagnostic") is None


def test_a_record_whose_usage_is_unknown_validates_and_no_comparison_takes_it():
    """integrity.usage_source "missing" (the runner's, from a result.json whose harness found no record of what its calls used):
    the record validates and stays readable, a comparison refuses it saying why, a diagnostic one is not refused here; a record of
    before, without the field, reads as before (the control), and no other value is a state."""
    rec = _rec("hm4", "e1")
    assert score.integrity_refusal(rec, "comparison") is None and score.validate(rec) == []
    unknown = {**rec, "integrity": {**rec["integrity"], "usage_source": score.USAGE_UNKNOWN}}
    assert score.validate(unknown) == []
    why = score.integrity_refusal(unknown, "comparison")
    assert "no record of what its model calls used" in why and "usage and cost are unknown" in why
    assert score.integrity_refusal(unknown, "diagnostic") is None
    assert score.validate({**rec, "integrity": {**rec["integrity"], "usage_source": "cli_session"}})


@pytest.mark.parametrize("verdict", ["unpinned", "missing"])
def test_a_record_whose_client_text_is_not_pinned_validates_and_no_comparison_takes_it(verdict):
    """integrity.client_text (the runner's, from result.json client_text_pin): "pinned" enters a comparison (the control), "unpinned"
    and "missing" are refused with their reasons and stay readable; a diagnostic one is not refused here; no other value validates;
    a record without the field reads as before."""
    rec = _rec("hm4", "e1")
    pinned = {**rec, "integrity": {**rec["integrity"], "client_text": "pinned"}}
    assert score.validate(pinned) == [] and score.integrity_refusal(pinned, "comparison") is None
    bad = {**rec, "integrity": {**rec["integrity"], "client_text": verdict, "client_text_reasons": ["the client's version is 2.1.322"]}}
    assert score.validate(bad) == []
    why = score.integrity_refusal(bad, "comparison")
    assert why.startswith(f"what its seat's client added of its own to the model's requests is {verdict}, not pinned")
    assert "the client's version is 2.1.322" in why and score.integrity_refusal(bad, "diagnostic") is None
    assert score.validate({**rec, "integrity": {**rec["integrity"], "client_text": "fine"}})
    assert "client_text" not in rec["integrity"] and score.integrity_refusal(rec, "comparison") is None


def test_the_schema_requires_the_integrity_and_knows_its_states():
    rec = _rec("hm4", "e1")
    assert score.validate(rec) == []
    for state in (*score.LEAK_STATES, None):
        assert score.validate({**rec, "integrity": {**rec["integrity"], "leak_scan": state}}) == []
    assert score.validate({**rec, "integrity": {**rec["integrity"], "leak_scan": "fine"}})
    assert score.validate({k: v for k, v in rec.items() if k != "integrity"})
    assert score.validate({**rec, "integrity": {**rec["integrity"], "leak_hits": {"count": -1, "files": []}}})


@pytest.mark.parametrize("state, refused", [("clean", False), ("no_records", False), ("hits", True),
                                            ("incomplete", True), (None, True)])
def test_a_comparison_takes_only_a_scanned_clean_record(state, refused):
    rec = _rec("hm4", "e1")
    rec["integrity"].update(leak_scan=state, leak_hits={"count": 2, "files": ["calls/0001/prompt.txt"]})
    why = score.integrity_refusal(rec, "comparison")
    assert (why is not None) == refused
    if state == "hits":
        assert "2 hit(s)" in why and "calls/0001/prompt.txt" in why
    assert score.integrity_refusal(rec, "diagnostic") is None          # a diagnostic table is warned, not refused
    assert score.integrity_refusal({k: v for k, v in rec.items() if k != "integrity"}, "comparison")


def test_pairing_refuses_a_comparison_record_with_a_leak_hit_and_names_it():
    recs = [_rec("hm4", "e1"), _rec("hm_rd", "e1"), _rec("hm4", "e2"), _rec("hm_rd", "e2")]
    meta = _meta(recs)
    assert score.pair_records(recs, ("hm4", "U"), ("hm_rd", "U"), meta)["summary"]["pairs"] == 2
    leaked = copy.deepcopy(recs)
    leaked[3]["integrity"].update(leak_scan="hits", leak_hits={"count": 1, "files": ["calls/0003/request.json"]})
    with pytest.raises(score.PairingRefused, match="hm_rd-U-e2.*calls/0003/request.json"):
        score.pair_records(leaked, ("hm4", "U"), ("hm_rd", "U"), meta)
    diagnostic = {rid: {**copy.deepcopy(META), "params": {**META["params"], "purpose": "diagnostic"}}
                  for rid in meta}                         # rows of diagnostic runs: the hit does not refuse them
    assert score.pair_records(leaked, ("hm4", "U"), ("hm_rd", "U"), diagnostic)["summary"]["pairs"] == 2
    assert score.run_purpose(leaked[0], {}) == "comparison"           # no meta: held to the comparison's rules
    unscanned = copy.deepcopy(recs)
    unscanned[0]["integrity"]["leak_scan"] = None
    with pytest.raises(score.PairingRefused, match="not recorded"):
        score.pair_records(unscanned, ("hm4", "U"), ("hm_rd", "U"), meta)


def test_pixels_hash_names_the_size_and_refuses_a_wrong_length():
    data = bytes(range(6)) * 2                              # 2 x 2 RGB
    assert pixels_sha256(2, 2, data) == hashlib.sha256(b"rgb8 2 2\n" + data).hexdigest()
    assert pixels_sha256(2, 2, data) != pixels_sha256(1, 4, data)
    with pytest.raises(ValueError):
        pixels_sha256(2, 2, data[:-1])
    image = np.arange(2 * 3 * 3, dtype=np.uint8).reshape(2, 3, 3)
    assert rgb_sha256(image) == pixels_sha256(2, 3, image.tobytes())
    assert rgb_sha256(image.astype(np.float32)) is None and rgb_sha256(None) is None


def test_the_truth_dump_holds_each_rendered_frame_s_pixel_hash(tmp_path):
    sim = BackendSim(KinematicBackend(), small_config(noise=False), runs_root=tmp_path / "runs")
    sim.reset(Pose2D(10.0, 5.0, 0.0), seed=2, run_id="t1")
    views = sim.capture_views(with_depth=False)
    files = EvalChannel(sim).dump_truth(tmp_path / "truth", episode={})
    frames = json.loads(files[1].read_text())["frames"]
    assert len(frames) == len(views.frames) > 0
    for event, frame in zip(frames, views.frames):
        assert event["camera_id"] == frame.camera_id and event["index"] == frame.index
        assert event["rgb_sha256"] == pixels_sha256(frame.rgb.shape[0], frame.rgb.shape[1], frame.rgb.tobytes())
