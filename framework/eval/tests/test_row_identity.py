"""Row identity (C9, owner decision C4): every run of one result row shares one config_sha256, one perception
checksum, one skill-bundle hash and one camera rig (rig_sha256, owner request 2026-10-22); a row that mixes them is refused (mapnav_eval.score.check_row),
also when it is built from episode records (their ``identity`` object: row_summaries and pair_records check every
row they read). Not the pairing like-key. Every run of a row also ran under one cap table (the three fixed caps and
the walk cap's rule, owner decisions R5 and O42), read from each record's scoring meta: a row of two tables, or with
a record that records none, is refused."""
import copy

import pytest

from mapnav_eval import score
from mapnav_eval.sim.world import BASE_SHA256
from mapnav_eval.run_config import COMPARISON_CAPS, WALK_CAP_COUNTS, WALK_CAP_RULE, table_caps
from mapnav_eval.score import (ROW_IDENTITY_KEYS, RowIdentityRefused, check_record_row, check_row, like_key,
                               perception_sha256, record_cap_table, record_identity, run_identity, stats)

A, B = "a" * 64, "b" * 64
SEMANTICS = {"file": "data/assets/perception/semantics.json", "sha256": "c" * 64}


def ident(config=A, perception=None, skills=None, rig=None, run="r", level="L0"):
    return {"run": run, "config_sha256": config, "perception_sha256": perception, "skill_bundle_sha256": skills,
            "rig_sha256": rig, "sandbox_level": level}


def test_a_row_of_one_identity_is_accepted_and_returned():
    p = perception_sha256(SEMANTICS)
    assert check_row([ident(perception=p, rig=B, run="r1"), ident(perception=p, rig=B, run="r2")]) == {
        "config_sha256": A, "perception_sha256": p, "skill_bundle_sha256": None, "rig_sha256": B,
        "robot_told": None, "robot_executed": None, "world_sha256": None, "sandbox_level": "L0",
        "harness_version": None}


def test_runs_at_two_sandbox_levels_never_share_a_row_and_a_run_before_the_sandbox_is_a_level_of_its_own():
    """fw-5: the level is in the row identity; a report or record of 2026-11-03 or earlier records none and reads as
    pre-L0 (its truth sat in its run folder): it never shares a row with an L0 run."""
    with pytest.raises(RowIdentityRefused, match="sandbox_level"):
        check_row([ident(level="L0", run="r1"), ident(level="L1", run="r2")])
    with pytest.raises(RowIdentityRefused, match="sandbox_level"):
        check_row([ident(level="L0", run="r1"), ident(level="pre-L0", run="r2")])
    assert run_identity({"config_sha256": A})["sandbox_level"] == "pre-L0"
    assert run_identity({"config_sha256": A, "sandbox": {"level": "L1"}})["sandbox_level"] == "L1"
    old = _record("r1", config_sha256=A)
    del old["identity"]["sandbox_level"]
    assert record_identity(old)["sandbox_level"] == "pre-L0" and score.validate(old) == []


def test_an_old_record_without_either_new_key_reads_as_pre_l0_with_its_ids_harness_version():
    """fw-5 and fw-9 each add a row-identity key with its own fallback: a record that lacks BOTH reads its sandbox
    level as pre-L0 and its harness version from ids.harness_version, and still validates."""
    old = _record("r1", config_sha256=A)
    old["identity"].pop("sandbox_level", None)
    old["identity"].pop("harness_version", None)
    old["ids"]["harness_version"] = "0.3.1"
    got = record_identity(old)
    assert got["sandbox_level"] == "pre-L0" and got["harness_version"] == "0.3.1"
    assert set(ROW_IDENTITY_KEYS) <= set(got) and score.validate(old) == []


def test_runs_on_two_rigs_never_share_a_row():
    from mapnav_eval.sim.rig import load
    default, ring = load("default").sha256, load("ring6_down").sha256
    with pytest.raises(RowIdentityRefused, match="rig_sha256"):
        check_row([ident(rig=default, run="r1"), ident(rig=ring, run="r2")])
    assert "rig_sha256" in ROW_IDENTITY_KEYS


@pytest.mark.parametrize("key", ROW_IDENTITY_KEYS)
def test_a_row_mixing_any_identity_key_is_refused(key):
    one, other = ident(), ident()
    one[key], other[key] = A, B
    with pytest.raises(RowIdentityRefused, match=key):
        check_row([one, other])


def test_a_null_and_a_hash_are_two_values_and_a_run_without_config_never_joins():
    with pytest.raises(RowIdentityRefused, match="skill_bundle_sha256"):
        check_row([ident(skills=None), ident(skills=B)])
    with pytest.raises(RowIdentityRefused, match="no config_sha256"):
        check_row([ident(config=None), ident()])
    with pytest.raises(RowIdentityRefused, match="no run"):
        check_row([])


def test_the_perception_checksum_holds_the_semantics_and_the_method_plugins():
    plain = perception_sha256(SEMANTICS)
    plugged = perception_sha256(SEMANTICS, [{"module": "toy", "sha256": "d" * 64}])
    other = perception_sha256({**SEMANTICS, "sha256": "e" * 64})
    assert len({plain, plugged, other}) == 3 and perception_sha256(None) is None
    assert perception_sha256(SEMANTICS, [{"module": "x", "sha256": A}, {"module": "y", "sha256": B}]) == \
        perception_sha256(SEMANTICS, [{"module": "y", "sha256": B}, {"module": "x", "sha256": A}])


def test_run_identity_reads_report_json():
    report = {"config_sha256": A, "inputs": {"semantics": SEMANTICS}, "rig_sha256": B,
              "config": {"method_plugins": [{"module": "toy", "file": "/x/toy.py", "sha256": B}]}}
    got = run_identity(report)
    assert got == {"config_sha256": A, "skill_bundle_sha256": None, "rig_sha256": B, "sandbox_level": "pre-L0",
                   "perception_sha256": perception_sha256(SEMANTICS, report["config"]["method_plugins"]),
                   "robot_told": None, "robot_executed": None, "world_sha256": BASE_SHA256,   # no body named
                   "harness_version": None}                                # a report written before it was recorded
    assert run_identity({**report, "row_identity": got}) == got
    assert run_identity({**report, "harness_version": "0.4.0"})["harness_version"] == "0.4.0"


def test_two_versions_of_an_installed_perception_family_never_share_a_row():
    """A ``map2world.perception`` entry point's distribution hash enters the perception checksum, as a --method-plugin
    file's does; a report with no installed family (or one written before plug-in groups) keeps its checksum."""
    family = {"name": "segmentation.toy", "value": "toy:F", "distribution": "toy-families", "version": "1.0",
              "sha256": A, "location": None, "editable": False}
    report = {"config_sha256": A, "inputs": {"semantics": SEMANTICS}, "config": {}}

    def perception(groups):
        return run_identity({**report, "plugin_groups": groups})["perception_sha256"]
    assert perception({"map2world.perception": [], "map2world.metrics": [family]}) == \
        run_identity(report)["perception_sha256"] == perception_sha256(SEMANTICS)
    v1 = perception({"map2world.perception": [family]})
    v2 = perception({"map2world.perception": [{**family, "version": "1.1", "sha256": B}]})
    assert len({v1, v2, perception_sha256(SEMANTICS)}) == 3
    assert perception({"map2world.perception": [{**family, "location": "/elsewhere"}]}) == v1   # not where it is


def test_row_identity_is_not_the_pairing_like_key():
    assert not set(ROW_IDENTITY_KEYS) & set(like_key({"params": {}}))


# ----- the identity in the episode record ---------------------------------------------------------------------------
def _record(run_id, method="hm4", ep="e1", **identity):
    rec = score.new_record(method=method, episode_id=ep, area="C", body="point", run_id=run_id, seed=1, repeat=0,
                           setting="U", row_label="U", map_level="L1", episode_set_key="es-" + "7" * 16,
                           identity=identity)
    rec["outcome"].update(success=True, spl=1.0)
    rec["integrity"]["leak_scan"] = "clean"
    return rec


def test_the_record_carries_the_identity_and_the_schema_requires_it():
    rec = _record("r1", config_sha256=A, rig_sha256=B, sandbox_level="L0")
    assert record_identity(rec) == {"config_sha256": A, "perception_sha256": None, "skill_bundle_sha256": None,
                                    "rig_sha256": B, "robot_told": "point", "robot_executed": "point",
                                    "world_sha256": BASE_SHA256, "sandbox_level": "L0",   # axes: its body, W0
                                    "harness_version": None}
    assert score.validate(rec) == []
    assert any("identity" in e for e in score.validate({k: v for k, v in rec.items() if k != "identity"}))
    assert any("identity" in e for e in score.validate({**rec, "identity": {**rec["identity"], "rig_sha256": "x"}}))
    with pytest.raises(KeyError, match="identity"):
        score.new_record(identity={"colour": A})


def _summaries(recs, meta=None):
    """``stats.row_summaries`` of records, each with a scoring meta (``test_pairing._meta``) unless ``meta`` gives
    theirs."""
    from test_pairing import _meta
    return stats.row_summaries(recs, _meta(recs) if meta is None else meta)


def test_row_summaries_refuse_a_row_whose_records_mix_configs_or_lack_one():
    (row,) = _summaries([_record("r1", config_sha256=A), _record("r2", ep="e2", config_sha256=A)])
    assert row["identity"]["config_sha256"] == A
    with pytest.raises(RowIdentityRefused, match="config_sha256"):
        _summaries([_record("r1", config_sha256=A), _record("r2", ep="e2", config_sha256=B)])
    with pytest.raises(RowIdentityRefused, match="no config_sha256"):
        _summaries([_record("r1", config_sha256=A), _record("r2", ep="e2")])
    with pytest.raises(RowIdentityRefused, match="rig_sha256"):
        _summaries([_record("r1", config_sha256=A, rig_sha256=A),
                    _record("r2", ep="e2", config_sha256=A, rig_sha256=B)])


def test_pairing_refuses_a_row_that_mixes_identities_or_holds_a_record_without_one():
    """A record without an identity (made before configuration v1) never pairs with one that has it, in either row."""
    from test_pairing import _meta
    a1, a2 = _record("a1", config_sha256=A), _record("a2", ep="e2", config_sha256=A)
    b1, b2 = _record("b1", method="hm_rd", config_sha256=B), _record("b2", method="hm_rd", ep="e2", config_sha256=B)
    recs = [a1, a2, b1, b2]
    assert score.pair_records(recs, ("hm4", "U"), ("hm_rd", "U"), _meta(recs))["summary"]["pairs"] == 2
    for spoilt in ({**a2, "identity": {k: None for k in ROW_IDENTITY_KEYS}}, {k: v for k, v in b2.items() if k != "identity"}):
        mixed = [r for r in recs if r["ids"]["run_id"] != spoilt["ids"]["run_id"]] + [spoilt]
        with pytest.raises(RowIdentityRefused, match="no config_sha256"):
            score.pair_records(mixed, ("hm4", "U"), ("hm_rd", "U"), _meta(mixed))
    other = [a1, {**a2, "identity": {**a2["identity"], "perception_sha256": B}}, b1, b2]
    with pytest.raises(RowIdentityRefused, match="perception_sha256"):
        score.pair_records(other, ("hm4", "U"), ("hm_rd", "U"), _meta(other))
    assert check_record_row([a1, a2], _meta([a1, a2]))["config_sha256"] == A


# ----- the cap table every run of a row ran under -------------------------------------------------------------------
EARLIER_RULE = "max(3 L*, L* + 100 m)"
R5 = {"max_wall_s": 10800.0, "max_model_calls": 832, "max_cost_usd": 10.0}    # the table of mapnav_eval 0.11.0
LENGTHS = {"e1": 52.33, "e2": 21.5, "e3": 314.79, "e4": 129.0}                  # four episodes: four walk caps


def earlier_rules(length):
    """The run rules a run of mapnav_eval 0.10.0 or 0.11.0 recorded: R5's three caps, the walk cap max(3 L*, L* +
    100 m)."""
    return {"episode_caps": {"max_walk_m": round(max(3 * length, length + 100), 3), "max_sim_time_s": None, **R5},
            "walk_cap_rule": EARLIER_RULE}


def table_rules(length):
    """The run rules a run of this table (owner decision O42) records."""
    return {"episode_caps": {**table_caps(length), "max_sim_time_s": None}, "walk_cap_rule": WALK_CAP_RULE,
            "walk_cap_counts": WALK_CAP_COUNTS}


def _metas(recs, rules_of):
    """The records' scoring metas (``test_pairing._meta``), each record's run rules ``rules_of(its episode)``."""
    from test_pairing import _meta
    meta = _meta(recs)
    for r in recs:
        meta[r["ids"]["run_id"]]["params"]["run_rules"].update(rules_of(r["ids"]["episode_id"]))
    return meta


def test_a_row_mixing_cap_tables_is_refused_naming_each_table():
    """A row of records whose runs ran under two cap tables (two of mapnav_eval 0.11.0's, two of O42's) is refused,
    as a row of two configs is, naming each table: by ``check_record_row`` and by the row summaries. The table is the
    three fixed caps and the walk cap's rule, read from each record's scoring meta: the walk cap's value, each
    episode's own, never splits a row, and caps are compared by value; a walk cap the run gave (no rule) is another
    table."""
    recs = [_record(f"r{i}", ep=ep, config_sha256=A) for i, ep in enumerate(LENGTHS)]
    mixed = _metas(recs, lambda ep: earlier_rules(LENGTHS[ep]) if ep in ("e1", "e2") else table_rules(LENGTHS[ep]))
    for refuse in (lambda: check_record_row(recs, mixed), lambda: _summaries(recs, mixed)):
        with pytest.raises(RowIdentityRefused, match="mixes 2 cap tables") as refused:
            refuse()
        words = str(refused.value)
        assert ("[max_wall_s 10800, max_model_calls 832, max_cost_usd 10, walk_cap_rule max(3 L*, L* + 100 m), "
                "walk_cap_counts not recorded (the odometer)] in 2 run(s) (r0, r1)") in words
        assert ("[max_wall_s 5400, max_model_calls 600, max_cost_usd 5, walk_cap_rule max(2 L*, L* + 100 m), "
                "walk_cap_counts true_path] in 2 run(s) (r2, r3)") in words
    one = _metas(recs, lambda ep: table_rules(LENGTHS[ep]))
    assert len({one[r["ids"]["run_id"]]["params"]["run_rules"]["episode_caps"]["max_walk_m"] for r in recs}) == 4
    assert check_record_row(recs, one)["config_sha256"] == A                    # four walk caps, one table
    assert record_cap_table(recs[0], one) == {**COMPARISON_CAPS, "walk_cap_rule": WALK_CAP_RULE,
                                              "walk_cap_counts": "true_path"}
    (row,) = _summaries(recs, one)
    assert row["n_runs"] == 4
    by_value = copy.deepcopy(one)
    by_value["r0"]["params"]["run_rules"]["episode_caps"]["max_wall_s"] = 5400                # 5400 and 5400.0
    assert check_record_row(recs, by_value)["config_sha256"] == A
    given = copy.deepcopy(one)
    given["r3"]["params"]["run_rules"]["walk_cap_rule"] = None        # its walk cap given by --caps, at its own value
    with pytest.raises(RowIdentityRefused, match="walk_cap_rule none"):
        check_record_row(recs, given)


def test_a_row_mixing_what_the_walk_cap_counted_is_refused():
    """A record that names nothing (mapnav_eval 0.14.0 or earlier) counted the odometer, one of this release counts the
    true path (owner decision O68): another cap table, under the same fixed caps and rule, so one row never holds both."""
    recs = [_record(f"r{i}", ep=ep, config_sha256=A) for i, ep in enumerate(LENGTHS)]
    meta = _metas(recs, lambda ep: table_rules(LENGTHS[ep]))
    for run in ("r0", "r1"):
        del meta[run]["params"]["run_rules"]["walk_cap_counts"]
    with pytest.raises(RowIdentityRefused, match="mixes 2 cap tables") as refused:
        check_record_row(recs, meta)
    assert "walk_cap_counts not recorded (the odometer)] in 2 run(s) (r0, r1)" in str(refused.value)
    assert "walk_cap_counts true_path] in 2 run(s) (r2, r3)" in str(refused.value)


def test_a_record_whose_cap_table_is_not_recorded_never_joins_a_row():
    """A record whose scoring meta records no cap table (no meta beside it, or run rules without episode caps: made
    before run rules were recorded) never joins a result row, as a record without a config_sha256 never does. A record
    of mapnav_eval 0.9.0 or earlier recorded its caps but no walk cap rule: its table has none, as pairing reads it."""
    recs = [_record("r1", ep="e1", config_sha256=A), _record("r2", ep="e2", config_sha256=A)]
    meta = _metas(recs, lambda ep: table_rules(LENGTHS[ep]))
    del meta["r2"]
    with pytest.raises(RowIdentityRefused, match=r"runs \['r2'\] record no cap table"):
        check_record_row(recs, meta)
    for rules in (None, {"area_rule_sha256": "z" * 64}):
        meta = _metas(recs, lambda ep: table_rules(LENGTHS[ep]))
        meta["r2"]["params"]["run_rules"] = rules
        with pytest.raises(RowIdentityRefused, match="made before run rules were recorded"):
            _summaries(recs, meta)
    old = _metas(recs, lambda ep: {"episode_caps": {"max_walk_m": 700.0, "max_sim_time_s": None, **R5}})
    for m in old.values():
        m["params"]["run_rules"].pop("walk_cap_rule", None)
    assert record_cap_table(recs[0], old) == {**R5, "walk_cap_rule": None, "walk_cap_counts": None}
    assert check_record_row(recs, old)["config_sha256"] == A                       # a row of 0.9.0 runs
    old["r2"]["params"]["run_rules"].update(earlier_rules(LENGTHS["e2"]))
    with pytest.raises(RowIdentityRefused, match="mixes 2 cap tables"):
        check_record_row(recs, old)


def test_a_record_without_the_episode_axes_reads_as_its_body_in_w0_and_pools_with_a_new_one():
    """Records of 2026-11-03 or earlier carry no robot or world axis: they read as told = executed = their body, W0."""
    new = _record("n1", config_sha256=A, robot_told="point", robot_executed="point", world_sha256=BASE_SHA256)
    old = _record("o1", config_sha256=A)
    for k in ("robot_told", "robot_executed", "world_sha256"):
        del old["identity"][k]
    assert score.validate(old) == [] and record_identity(old) == record_identity(new)
    told_g1 = _record("t1", config_sha256=A, robot_told="g1_isaaclab_rough", robot_executed="point")
    w1 = _record("w1", config_sha256=A, world_sha256="e" * 64)
    for other, key in ((told_g1, "robot_told"), (w1, "world_sha256")):
        with pytest.raises(RowIdentityRefused, match=key):
            check_row([{**record_identity(r), "run": r["ids"]["run_id"]} for r in (new, other)])


def test_the_harness_version_is_in_the_identity_and_an_older_record_reads_it_from_its_ids():
    """fw-9: two harness versions never share a row. A record written before the version entered the identity reads
    the one its trip_start row named (``ids.harness_version``), so it pools with a new record of that version."""
    new = _record("n1", config_sha256=A, harness_version="0.4.0")
    old = _record("o1", config_sha256=A)
    del old["identity"]["harness_version"]
    old["ids"]["harness_version"] = "0.4.0"
    assert score.validate(old) == [] and score.validate(new) == []
    assert record_identity(old) == record_identity(new) and record_identity(old)["harness_version"] == "0.4.0"
    later = _record("l1", config_sha256=A, harness_version="0.5.0")
    with pytest.raises(RowIdentityRefused, match=r"harness_version: \['0.4.0', '0.5.0'\]"):
        check_row([{**record_identity(r), "run": r["ids"]["run_id"]} for r in (new, later)])


def test_a_run_told_a_robot_card_never_shares_a_row_with_one_told_another_or_none():
    """report.json's robot_card (the card the method was told) enters the row identity as an optional key: a run told
    none carries no key (its record keeps its bytes) and never pools with one told a card."""
    report = {"config_sha256": A, "rig_sha256": B, "config": {"body": "go2"}}
    card = {**report, "robot_card": {"id": "go2_harness", "sha256": "c" * 64, "told": "go2", "executed": "go2"}}
    other = {**report, "robot_card": {"id": "ideal_point", "sha256": "d" * 64, "told": "point", "executed": "go2"}}
    assert "robot_card_sha256" not in run_identity(report) and run_identity(card)["robot_card_sha256"] == "c" * 64
    assert run_identity({**card, "row_identity": run_identity(card)}) == run_identity(card)     # kept on re-read
    rec = score.new_record(method="mip_nav", episode_id="e1", area="C", body="go2", run_id="r", seed=1, repeat=0,
                           setting="U", row_label="U", map_level="L1", episode_set_key="es-" + "7" * 16,
                           identity=run_identity(card))
    assert record_identity(rec)["robot_card_sha256"] == "c" * 64
    for a, b in ((report, card), (card, other)):
        with pytest.raises(RowIdentityRefused, match="robot_card_sha256"):
            check_row([{**run_identity(a), "run": "r1"}, {**run_identity(b), "run": "r2"}])


def test_runs_on_two_seats_or_two_client_builds_never_share_a_row_and_old_records_read_as_before():
    """fw-4: the seat and its client's sha256 are identity keys written only when set (a run with a model role, from
    report.json); two seats, or one seat on two binaries, are refused as one row, and records without them pool as
    before (an absent key reads as null)."""
    from mapnav_eval.score import IDENTITY_KEYS, run_identity
    base = {"config_sha256": "c" * 64}
    assert {"seat", "seat_client_sha256"} <= set(IDENTITY_KEYS) and "seat" not in ROW_IDENTITY_KEYS
    assert "seat" not in check_row([base, dict(base)])
    one = {**base, "seat": "navigator=claude", "seat_client_sha256": "a" * 64}
    assert check_row([one, dict(one)])["seat"] == "navigator=claude"
    with pytest.raises(RowIdentityRefused, match=r"mixes \['seat'\]"):
        check_row([one, {**one, "seat": "navigator=mip:cc"}])
    with pytest.raises(RowIdentityRefused, match=r"mixes \['seat_client_sha256'\]"):
        check_row([one, {**one, "seat_client_sha256": "b" * 64}])
    with pytest.raises(RowIdentityRefused, match=r"mixes \['seat', 'seat_client_sha256'\]"):
        check_row([base, one])                                  # a run before seats entered never pools with one after
    got = run_identity({"config_sha256": "c" * 64, "seat": "navigator=claude", "seat_client_sha256": "a" * 64})
    assert (got["seat"], got["seat_client_sha256"]) == ("navigator=claude", "a" * 64)
    assert "seat" not in run_identity({"config_sha256": "c" * 64})


def test_the_map_reader_is_an_identity_key_written_only_when_set_and_an_old_record_keeps_its_identity():
    """P24 (fw-24): the map reader ("<seat>:<model>:<prompt version>" of the parse a run read, or "none") is an identity
    key written only when set. A record made by the scorer of bada249, before it existed (tests/data/p24_reader, written
    there from that commit's code), reads exactly the identity it read then and pools with another record without the
    key; rows of two readers, or of a reader and none recorded, are refused."""
    import json
    from pathlib import Path
    from mapnav_eval.score import IDENTITY_KEYS
    assert "map_reader" in IDENTITY_KEYS and "map_reader" not in ROW_IDENTITY_KEYS
    old = json.loads((Path(__file__).parent / "data" / "p24_reader" / "record_mip_nav_0.7.0.json").read_text())
    assert score.validate(old) == []
    assert record_identity(old) == {"config_sha256": "a" * 64, "perception_sha256": "b" * 64,
                                    "skill_bundle_sha256": None, "rig_sha256": "c" * 64, "robot_told": "point",
                                    "robot_executed": "point", "world_sha256": "d" * 64, "sandbox_level": "L0",
                                    "harness_version": "0.7.0", "seat": "navigator=mip:cc",
                                    "seat_client_sha256": "e" * 64}                     # as bada249 read it
    same = copy.deepcopy(old)
    same["ids"]["run_id"] = "old-2"
    assert "map_reader" not in check_row([{**record_identity(r), "run": r["ids"]["run_id"]} for r in (old, same)])
    reader = "claude:claude-opus-5-5@max:P-parse.d3dc0c53439c"
    one, other = copy.deepcopy(old), copy.deepcopy(old)
    one["identity"]["map_reader"], other["identity"]["map_reader"] = reader, "none"
    assert score.validate(one) == [] and record_identity(one)["map_reader"] == reader
    assert check_row([{**record_identity(one), "run": "n1"}, {**record_identity(one), "run": "n2"}])["map_reader"] == reader
    for a, b in ((one, other), (old, one)):
        with pytest.raises(RowIdentityRefused, match=r"mixes \['map_reader'\]"):
            check_row([{**record_identity(a), "run": "a"}, {**record_identity(b), "run": "b"}])
    assert run_identity({"config_sha256": A, "map_reader": reader})["map_reader"] == reader
    assert "map_reader" not in run_identity({"config_sha256": A})


# ----- the scorer every run of a row was scored by ------------------------------------------------------------------
SIX, EIGHT = "mapnav-score-6", "mapnav-score-8"


def _scored(recs, scorer_of):
    """The records' scoring metas (``test_pairing._meta``), each record's scorer (version, sha256) ``scorer_of(i)``."""
    from test_pairing import _meta
    meta = _meta(recs)
    for i, r in enumerate(recs):
        meta[r["ids"]["run_id"]]["scorer"], meta[r["ids"]["run_id"]]["sha256"] = scorer_of(i)
    return meta


def test_a_row_of_one_scorer_is_accepted_and_a_row_of_two_scorers_is_refused_naming_each():
    """A row's records scored by one scorer (its version and the sha256 over its modules) make one row (the control:
    ten runs, one row); records scored by two versions (5 under mapnav-score-6, 5 under 8: a folder of runs scored
    before the merge and after) or by one version with two sha256 (framework-v1's 6 and mip-code's 6) are refused,
    by ``check_record_row`` and by the row summaries, naming each scorer with its runs' count, never pooled into one
    row and one interval."""
    recs = [_record(f"r{i}", ep=f"e{i}", config_sha256=A) for i in range(10)]
    one = _scored(recs, lambda i: (EIGHT, "8" * 64))
    (row,) = _summaries(recs, one)                                                       # the control
    assert row["n_runs"] == 10
    assert check_record_row(recs, one)["config_sha256"] == A
    two = _scored(recs, lambda i: (SIX, "6" * 64) if i < 5 else (EIGHT, "8" * 64))
    for refuse in (lambda: check_record_row(recs, two), lambda: _summaries(recs, two)):
        with pytest.raises(RowIdentityRefused, match="mixes runs scored by 2 scorers") as refused:
            refuse()
        assert "mapnav-score-6 (sha256 666666666666) in 5 run(s) (r0, r1, r2, ...)" in str(refused.value)
        assert "mapnav-score-8 (sha256 888888888888) in 5 run(s) (r5, r6, r7, ...)" in str(refused.value)
    sixes = _scored(recs, lambda i: (SIX, "6" * 64) if i < 3 else (SIX, "f" * 64))
    with pytest.raises(RowIdentityRefused, match="mixes runs scored by 2 scorers") as refused:
        _summaries(recs, sixes)
    assert "mapnav-score-6 (sha256 666666666666) in 3 run(s)" in str(refused.value)
    assert "mapnav-score-6 (sha256 ffffffffffff) in 7 run(s)" in str(refused.value)
    renamed = _scored(recs, lambda i: (SIX if i < 5 else EIGHT, "8" * 64))      # one sha256, two versions
    with pytest.raises(RowIdentityRefused, match="mixes runs scored by 2 scorers"):
        check_record_row(recs, renamed)


@pytest.mark.parametrize("spoil", ["no scorer", "no sha256", "empty scorer", "scorer not a string"])
def test_a_record_whose_meta_names_no_scorer_never_joins_a_row(spoil):
    """A record whose scoring meta names no scorer (its version or its sha256 missing, empty or not a string) never
    joins a row, as one whose meta records no cap table never does: nothing else in it names the scorer of its numbers.
    Control: the same row with every meta whole is one row. A record with no meta at all is refused by its cap table
    first (``test_a_record_whose_cap_table_is_not_recorded_never_joins_a_row``)."""
    recs = [_record("r1", ep="e1", config_sha256=A), _record("r2", ep="e2", config_sha256=A)]
    meta = _scored(recs, lambda i: (EIGHT, "8" * 64))
    assert check_record_row(recs, meta)["config_sha256"] == A                         # the control
    key, value = {"no scorer": ("scorer", None), "no sha256": ("sha256", None), "empty scorer": ("scorer", ""),
                  "scorer not a string": ("scorer", 8)}[spoil]
    if value is None:
        del meta["r2"][key]
    else:
        meta["r2"][key] = value
    for refuse in (lambda: check_record_row(recs, meta), lambda: _summaries(recs, meta)):
        with pytest.raises(RowIdentityRefused, match=r"runs \['r2'\] \(1\) name no scorer in their scoring meta"):
            refuse()
