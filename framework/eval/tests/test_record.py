"""The episode record (``mapnav_eval.score.record``, schema ``mapnav-episode-6``): ``new_record``, ``validate``
(jsonschema, no lenient fallback), the success zones it was scored at, the failure evidence classes C and D need, the
re-run fields and the episode-set key. CPU only."""
import hashlib
import sys
import uuid

import pytest

from mapnav_eval import episode_end as EE
from mapnav_eval import score
from mapnav_eval.score.record import RUN_FIELDS, load_schema


def _evidence(tmp_path, type_="SimCrashed", problems=None):
    f = tmp_path / f"trace_{uuid.uuid4().hex[:6]}.txt"
    f.write_text("Traceback ...")
    return {"type": type_, "problems": list(problems or []), "message": "m", "trace_file": str(f),
            "trace_sha256": hashlib.sha256(f.read_bytes()).hexdigest()}


def _rec(**kw):
    r = score.new_record(method="hm4", episode_id="e1", area="C", body="point", run_id="r1", seed=1)
    r.update(kw)
    return r


def test_new_record_validates():
    rec = score.new_record(method="hm4", episode_id="C-0001", area="C", body="point", run_id="r1", seed=11)
    assert rec["schema_version"] == score.SCHEMA_VERSION == "mapnav-episode-6" and score.validate(rec) == []
    assert (rec["ids"]["seed"], rec["ids"]["repeat"], rec["outcome"]["false_arrival"]) == (11, None, None)
    assert rec["outcome"]["success"] is None and rec["cost"]["tokens_in"] is None and rec["failure_class"] is None
    assert (rec["ids"]["setting"], rec["ids"]["memory_mode"], rec["ids"]["oracle_channels"], rec["ids"]["models"]) == \
        ("U", "none", [], {})
    assert {g: list(rec[g]) for g in RUN_FIELDS} == RUN_FIELDS
    assert RUN_FIELDS["localization"] == ["initial", "moving_steps"] and "backend" not in RUN_FIELDS["ids"]
    with pytest.raises(KeyError):
        score.new_record(method="m", episode_id="e", area="C", body="point", run_id="r", nonsense=1)
    rec["ids"]["models"] = {"navigator": {"model": "claude-x", "backend": "claude-cli", "effort": "high",
                                          "snapshot": "claude-x-20261001"}}
    assert score.validate(rec) == []
    del rec["ids"]["models"]["navigator"]["snapshot"]          # the snapshot is named, null when there is none
    assert score.validate(rec)
    rec["ids"]["models"] = {"navigator": {"model": "claude-x", "backend": "claude-cli"}}     # each role: all three
    assert score.validate(rec)
    rec = _rec()
    rec["localization"]["initial"] = {"committed_node": "n3", "true_nearest_node": "n4", "hops": 1,
                                      "graph_error_m": 12.0, "gate": {"pass": True, "hops": 1}}
    assert score.validate(rec) == []
    rec["localization"]["initial"]["relocalizations"] = 2                         # only the declared keys
    assert score.validate(rec)


def test_the_record_schema_takes_every_key_the_row_identity_names():
    """A record's ``identity`` is closed (``additionalProperties`` false), and a run writes the row identity's keys
    into it (``row_identity.IDENTITY_KEYS``; ``record_identity`` reads them back): a key the identity names and the
    schema does not would make every record that carries it invalid, so its run is never scored. ``door_policy``
    was such a key from the door policy's first build until round 2's integration: no building floor with doors
    could have been scored. Control: a record with no optional key validates."""
    from mapnav_eval.score import row_identity
    identity = load_schema()["properties"]["identity"]
    assert identity["additionalProperties"] is False
    assert set(row_identity.IDENTITY_KEYS) <= set(identity["properties"]), \
        sorted(set(row_identity.IDENTITY_KEYS) - set(identity["properties"]))
    rec = _rec()
    rec["identity"] = {"config_sha256": "a" * 64, "perception_sha256": "b" * 64, "skill_bundle_sha256": "c" * 64,
                       "rig_sha256": "d" * 64}
    assert score.validate(rec) == []
    rec["identity"]["door_policy"] = "oracle_door"              # as the runner writes it for an area with doors
    assert score.validate(rec) == []
    rec["identity"]["no_such_key"] = "x"                        # the block is still closed
    assert any("no_such_key" in problem for problem in score.validate(rec))


def test_the_repeat_is_a_whole_number_from_0_or_null():
    for repeat, ok in ((0, True), (3, True), (None, True), (-1, False), (1.5, False), ("0", False)):
        rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", seed=1, repeat=repeat)
        assert (score.validate(rec) == []) is ok, (repeat, score.validate(rec))
    rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", seed=1, repeat=0)
    del rec["ids"]["repeat"]
    assert any("'repeat' is a required property" in e for e in score.validate(rec))
    rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", seed=1, repeat=0)
    del rec["outcome"]["false_arrival"]
    assert any("'false_arrival' is a required property" in e for e in score.validate(rec))
    rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", seed=1, repeat=0)
    rec["schema_version"] = "mapnav-episode-2"                  # an older record does not validate as a new one
    assert score.validate(rec)


def test_the_record_holds_the_success_zones_it_was_scored_at():
    """``outcome.success_zones`` (null until scored): the scale, one of the scorer's ``ZONE_SCALES`` (the schema's enum
    is that list), and the three radii, each positive; the columns are named by their zone, never by a radius, and a
    record of ``mapnav-episode-3`` (its columns named ``success_footprint_5m`` and ``_10m``) is not a current one."""
    from mapnav_eval.score import ZONE_SCALES
    zones = load_schema()["properties"]["outcome"]["properties"]["success_zones"]
    assert zones["properties"]["scale"]["enum"] == list(ZONE_SCALES)
    rec = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", seed=1, repeat=0)
    assert rec["outcome"]["success_zones"] is None and score.validate(rec) == []
    assert {"success_middle_zone", "success_outer_zone"} <= set(rec["outcome"])
    assert not any(k.startswith("success_footprint_") for k in rec["outcome"])
    for scale, radii in ZONE_SCALES.items():
        rec["outcome"]["success_zones"] = {"scale": scale, **radii}
        assert score.validate(rec) == [], scale
    for bad in ({"scale": "underwater", **ZONE_SCALES["indoor"]}, {"scale": "indoor", "headline_m": 1.0},
                {"scale": "indoor", **ZONE_SCALES["indoor"], "extra_m": 3.0}, {**ZONE_SCALES["indoor"], "scale": None},
                {"scale": "indoor", **ZONE_SCALES["indoor"], "headline_m": 0.0}):
        rec["outcome"]["success_zones"] = bad
        assert score.validate(rec), bad
    rec["outcome"]["success_zones"] = None
    zone_fields = ("success_middle_zone", "success_outer_zone", "success_zones")
    old = {**rec, "schema_version": "mapnav-episode-3"}
    old["outcome"] = {**{k: v for k, v in rec["outcome"].items() if k not in zone_fields},
                      "success_footprint_5m": None, "success_footprint_10m": None}
    assert score.validate(old)


def test_a_record_with_an_unknown_setting_is_invalid():
    assert score.validate(score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", setting="oracle-pose")) \
        == []
    assert score.validate(score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", setting="Z"))


def test_failure_evidence_is_required_for_class_c_and_d(tmp_path):
    assert _rec()["failure"] is None and score.validate(_rec()) == []
    assert score.validate(_rec(failure_class="D"))                              # D without evidence
    assert score.validate(_rec(failure_class="C"))                              # C without evidence
    for t in EE.D_FAILURE_TYPES:
        assert score.validate(_rec(failure_class="D", failure=_evidence(tmp_path, t))) == [], t
    for t in ("ValueError", "SimError", "SimRefused", "EpisodeEnded"):        # not on the class-D list
        assert score.validate(_rec(failure_class="D", failure=_evidence(tmp_path, t))), t
    assert score.validate(_rec(failure_class="D", failure=dict(_evidence(tmp_path), trace_file=None)))
    assert score.validate(_rec(failure_class="D", failure=dict(_evidence(tmp_path), trace_sha256="0" * 63)))
    c = dict(_evidence(tmp_path, "ValueError"), trace_file=None, trace_sha256=None)
    assert score.validate(_rec(failure_class="C", failure=c)) == []          # class C needs no trace
    assert score.validate(_rec(failure_class="C", failure=dict(c, extra=1)))   # no other key
    assert score.validate(_rec(failure_class="C", failure={k: v for k, v in c.items() if k != "problems"}))
    for gone in ("A", "B"):                                                     # the classes are null, C and D
        assert score.validate(_rec(failure_class=gone, failure=c)), gone


def test_the_schema_evidence_keys_are_the_classifiers():
    sch = load_schema()
    assert tuple(sch["properties"]["failure"]["required"]) == EE.EVIDENCE_KEYS
    assert sch["properties"]["failure_class"]["enum"] == [None, "C", "D"]


def test_the_schema_d_list_is_the_classifiers(tmp_path):
    assert tuple(load_schema()["$defs"]["d_failure_type"]["enum"]) == EE.D_FAILURE_TYPES
    assert score.validate(_rec(failure_class="D", failure=_evidence(tmp_path, "ScoreRefused")))


def test_validate_needs_jsonschema(monkeypatch):
    """No lenient fallback: without jsonschema nothing is validated."""
    monkeypatch.setitem(sys.modules, "jsonschema", None)
    with pytest.raises(ImportError):
        score.validate(_rec())


def _rr(run_id, rerun=None, supersedes=None):
    r = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id=run_id, seed=1, episode_set_key="es-" + "7" * 16)
    r["outcome"].update({"rerun": rerun, "supersedes": supersedes})
    return r


def test_the_rerun_fields():
    r = score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", seed=1)
    assert r["ids"]["episode_set_key"] is None and r["outcome"]["supersedes"] is None and score.validate(r) == []
    assert score.validate(_rr("r2", rerun=True, supersedes="r1")) == []
    assert score.validate(_rr("r2", rerun=True))                                # a re-run names its D record
    assert score.validate(_rr("r2", rerun=True, supersedes=""))
    assert score.validate(_rr("r2", rerun=False, supersedes="r1"))              # and only a re-run does
    bad = _rr("r2")
    bad["ids"]["episode_set_key"] = "v0.27-DRAFT"
    assert score.validate(bad)


def test_the_episode_set_key_is_the_files_sha256(tmp_path):
    p = tmp_path / "episodes.json"
    p.write_bytes(b'{"episodes": []}\n')
    key = score.episode_set_key(p)
    assert key == "es-" + hashlib.sha256(p.read_bytes()).hexdigest()[:16]
    assert score.validate(score.new_record(method="hm4", episode_id="e", area="C", body="point", run_id="r", episode_set_key=key)) \
        == []
    p.write_bytes(b'{"episodes": [1]}\n')
    assert score.episode_set_key(p) != key
