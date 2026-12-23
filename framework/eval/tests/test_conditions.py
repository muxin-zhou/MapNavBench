"""The condition (owner decision O59): a result row is one condition, its method, code, variant and row label, at one
setting and map level. Two models of one harness, or two codes, are two rows and are never pooled; a condition is
named as compare prints it; a record made before O59 is a condition of its own commit; any other difference inside
one condition is still refused (C4, H4, O58); pairing follows the like-key. A snapshot a run's client did not report
is read as the one its condition's runs report (a failure never drops out of its row), unknown where they report
several; a record that can never be paired is set aside, blocking no comparison; a record made before O59 at a commit
with local changes is a condition of its own run. The code's hash (``mapnav_eval.hashing.code_sha256``) covers the
method's folders as they are, build leftovers and the parse cache skipped. CPU only."""
import copy

import pytest

from mapnav_eval import score
from mapnav_eval.hashing import DATA_DIRS, code_sha256, tree_sha256
from mapnav_eval.score import RowIdentityRefused, condition_names, condition_of, stats
from test_pairing import META, _d, _meta

X, Y = "1" * 64, "2" * 64
OPUS = {"navigator": {"model": "claude-opus-5-5", "backend": "claude", "effort": "xhigh",
                      "snapshot": "claude-opus-5-5"}}
FABLE = {"navigator": {"model": "claude-fable-5-1", "backend": "claude", "effort": "high",
                       "snapshot": "claude-fable-5-1"}}
UNREPORTED = {"navigator": {**OPUS["navigator"], "snapshot": None}}    # a run killed before its result, a timeout


def _rec(ep, models=OPUS, code=X, version="0.5.0", config="c" * 64, label=None, commit=None, success=True):
    run = f"our_mip-{models['navigator']['model']}-{(code or 'old')[:2]}-{label}-{ep}"
    r = score.new_record(method="our_mip", episode_id=ep, area="C", body="point", run_id=run, seed=1, repeat=0,
                         setting="U", row_label=label, map_level="L1", episode_set_key="es-" + "7" * 16,
                         models=copy.deepcopy(models), code_sha256=code, harness_version=version,
                         method_commit=commit, identity={"config_sha256": config})
    r["outcome"].update(success=success, spl=1.0 if success else 0.0)
    r["integrity"]["leak_scan"] = "clean"
    return r


EPISODES = [f"e{i:02d}" for i in range(12)]


def test_a_records_condition_is_its_method_code_variant_and_row_label():
    rec = _rec("e1")
    assert condition_of(rec) == ("our_mip", X, "navigator=claude-opus-5-5/xhigh@claude-opus-5-5", None)
    old = _rec("e1", code=None, version=None, commit="ab" * 20)
    assert condition_of(old)[1] == "commit:" + "ab" * 20
    plain = score.new_record(method="random_walk", run_id="rw", code_sha256=X)
    assert condition_of(plain) == ("random_walk", X, None, None)
    two = {**OPUS, "walker": {"model": "claude-opus-5-5", "backend": "claude", "effort": None, "snapshot": None}}
    assert score.variant_of({"models": two}) == ("navigator=claude-opus-5-5/xhigh@claude-opus-5-5; "
                                                  "walker=claude-opus-5-5/@")
    assert score.validate(rec) == [] and score.SCHEMA_VERSION == "mapnav-episode-6"
    assert any("code_sha256" in e for e in score.validate({**rec, "ids": {k: v for k, v in rec["ids"].items()
                                                                          if k != "code_sha256"}}))


def test_two_models_of_one_harness_are_two_rows_and_pair_on_one_commit():
    """Opus and Fable runs of one our_mip code: two configs, yet no refusal: two conditions, each its own row, named
    by its models; paired on the same episodes; (method, row_label) alone names both and is refused."""
    recs = ([_rec(ep, OPUS, config="a" * 64, success=True) for ep in EPISODES]
            + [_rec(ep, FABLE, config="b" * 64, success=i % 2 == 0) for i, ep in enumerate(EPISODES)])
    rows = stats.row_summaries(recs, _meta(recs))
    assert sorted(r["condition"] for r in rows) == ["our_mip 0.5.0, navigator claude-fable-5-1 high",
                                                    "our_mip 0.5.0, navigator claude-opus-5-5 xhigh"]
    assert {r["condition"]: r["success"]["estimate"] for r in rows} == {
        "our_mip 0.5.0, navigator claude-fable-5-1 high": 0.5, "our_mip 0.5.0, navigator claude-opus-5-5 xhigh": 1.0}
    a, b = condition_of(recs[0]), condition_of(recs[-1])
    paired = score.pair_records(recs, a, b, _meta(recs))
    assert paired["summary"]["pairs"] == 12 and paired["summary"]["name_a"].endswith("claude-opus-5-5 xhigh")
    with pytest.raises(score.PairingRefused, match="names 2 conditions"):
        score.pair_records(recs, ("our_mip", None), b, _meta(recs))


def test_two_codes_are_two_rows_and_a_record_made_before_is_one_of_its_commit():
    """Two codes of one version are named apart by the code's first characters, two versions by the version; a
    record made before O59 is named by its commit; none of them pools with another."""
    recs = ([_rec(ep, code=X) for ep in EPISODES[:3]] + [_rec(ep, code=Y, config="d" * 64) for ep in EPISODES[:3]]
            + [_rec(ep, code=None, version=None, commit="ab" * 20, config="e" * 64) for ep in EPISODES[:3]])
    names = sorted(condition_names(recs).values())
    assert names == ["our_mip (commit abababab), navigator claude-opus-5-5 xhigh",
                     "our_mip 0.5.0 (code 11111111), navigator claude-opus-5-5 xhigh",
                     "our_mip 0.5.0 (code 22222222), navigator claude-opus-5-5 xhigh"]
    assert len(stats.row_summaries(recs, _meta(recs))) == 3
    versions = [_rec(ep, code=X) for ep in EPISODES[:3]] + [_rec(ep, code=Y, version="0.4.0") for ep in EPISODES[:3]]
    assert sorted(condition_names(versions).values()) == ["our_mip 0.4.0, navigator claude-opus-5-5 xhigh",
                                                          "our_mip 0.5.0, navigator claude-opus-5-5 xhigh"]


def test_inside_one_condition_any_other_difference_is_still_refused():
    """A budget changed by a flag gives another config with the same code and models: one condition, refused."""
    recs = [_rec(ep, config="a" * 64) for ep in EPISODES[:3]] + [_rec(ep, config="f" * 64) for ep in EPISODES[3:6]]
    with pytest.raises(RowIdentityRefused, match="config_sha256"):
        stats.row_summaries(recs, _meta(recs))


def test_a_run_whose_client_reported_no_snapshot_stays_in_its_condition_s_row():
    """A run killed before its result (or a role that made no call) records no snapshot: it is read as the one its
    condition's runs report, so its failure stays in the row (11 successes and that failure: 11 of 12), one name."""
    recs = [_rec(ep) for ep in EPISODES[:11]] + [_rec(EPISODES[11], models=UNREPORTED, success=False)]
    (row,) = stats.row_summaries(recs, _meta(recs))
    assert row["n_runs"] == 12 and row["success"]["estimate"] == 11 / 12
    assert row["condition"] == "our_mip 0.5.0, navigator claude-opus-5-5 xhigh"
    assert set(condition_names(recs).values()) == {"our_mip 0.5.0, navigator claude-opus-5-5 xhigh"}
    assert len({condition_of(r, score.known_snapshots(recs)) for r in recs}) == 1


def test_a_run_without_a_snapshot_where_its_runs_report_two_is_a_condition_of_its_own():
    """The runs of one model reporting two snapshots are two conditions; a run that reported none cannot be told to be
    of either: a condition of its own, named so, never pooled; with no snapshot reported at all (the Codex CLI) its
    runs are one condition."""
    later = {"navigator": {**OPUS["navigator"], "snapshot": "claude-opus-5-5-20261101"}}
    recs = [_rec("e00"), _rec("e01", models=later), _rec("e02", models=UNREPORTED)]
    assert sorted(condition_names(recs).values()) == [
        "our_mip 0.5.0, navigator claude-opus-5-5 xhigh",
        "our_mip 0.5.0, navigator claude-opus-5-5 xhigh (snapshot claude-opus-5-5-20261101)",
        "our_mip 0.5.0, navigator claude-opus-5-5 xhigh (snapshot not reported)"]
    assert score.known_snapshots(recs) == {("our_mip", X, None, "navigator", "claude-opus-5-5", "xhigh"):
                                           score.SNAPSHOT_NOT_KNOWN}
    codex = [_rec(ep, models=UNREPORTED) for ep in EPISODES[:3]]
    assert len(condition_names(codex)) == 1 and score.known_snapshots(codex) == {}


def test_a_class_d_run_without_a_snapshot_is_re_run_inside_its_condition(tmp_path):
    """A run lost to class D before its result records no snapshot, its re-run reports one: read in one condition, the
    re-run supersedes it and the rows pair."""
    lost = _d(_rec("e00", models=UNREPORTED), tmp_path)
    rerun = _rec("e00")
    rerun["ids"]["run_id"] += "-rerun"
    rerun["outcome"].update(rerun=True, supersedes=lost["ids"]["run_id"])
    a = [lost, rerun] + [_rec(ep) for ep in EPISODES[1:]]
    b = [_rec(ep, FABLE, config="b" * 64) for ep in EPISODES]
    paired = score.pair_records(a + b, condition_of(rerun), condition_of(b[0]), _meta(a + b))
    assert paired["summary"]["pairs"] == 12 and [x["supersedes"] for x in paired["d_reruns"]] == [lost["ids"]["run_id"]]


def test_a_record_made_before_o59_is_set_aside_and_blocks_no_comparison():
    """Every record made before mapnav_eval 0.13.0 (mapnav-episode-4) can never be paired: beside two conditions of this
    release it is set aside and listed, the two pair, and (method, row_label) names only them; the row of its own
    condition is refused, naming it."""
    a = [_rec(ep) for ep in EPISODES]
    b = [_rec(ep, FABLE, config="b" * 64) for ep in EPISODES]
    old = _rec("e00", code=None, version=None, commit="ab" * 20, config="e" * 64)
    old["schema_version"] = "mapnav-episode-4"
    recs = a + b + [old]
    paired = score.pair_records(recs, condition_of(a[0]), condition_of(b[0]), _meta(recs))
    assert paired["summary"]["pairs"] == 12 and paired["summary"]["set_aside"] == 1
    assert [(x["run_id"], x["why"]) for x in paired["set_aside"]] == [
        (old["ids"]["run_id"], "schema mapnav-episode-4 is not the current mapnav-episode-6: diagnostics only")]
    with pytest.raises(score.PairingRefused, match="holds only records that can never be paired") as refused:
        score.pair_records(recs, condition_of(old), condition_of(b[0]), _meta(recs))
    assert old["ids"]["run_id"] in str(refused.value)
    with pytest.raises(score.PairingRefused, match="names 2 conditions"):
        score.pair_records(recs, ("our_mip", None), condition_of(b[0]), _meta(recs))


def test_records_made_before_o59_at_a_commit_with_local_changes_are_each_a_condition_of_their_own():
    """Their local changes are not recorded, so two runs at one dirty commit cannot be told to have run one code: each
    is a condition of its own run, named so; a clean commit's runs stay one condition."""
    dirty = [_rec(ep, code=None, version=None, commit="ab" * 20 + "+dirty", config="e" * 64) for ep in EPISODES[:2]]
    clean = [_rec(ep, code=None, version=None, commit="cd" * 20, config="e" * 64) for ep in EPISODES[2:4]]
    assert sorted(condition_names(dirty + clean).values()) == [
        f"our_mip (commit abababab, local changes, run {r['ids']['run_id']}), navigator claude-opus-5-5 xhigh"
        for r in dirty] + ["our_mip (commit cdcdcdcd), navigator claude-opus-5-5 xhigh"]


def test_two_conditions_pair_only_under_the_like_key():
    """Two codes run at two commits (the scoring metas' harness commits differ) never pair."""
    a = [_rec(ep, code=X) for ep in EPISODES]
    b = [_rec(ep, code=Y, config="d" * 64) for ep in EPISODES]
    meta = _meta(a + b)
    for r in b:
        meta[r["ids"]["run_id"]]["harness"] = {**META["harness"], "commit": "d" * 40}
    with pytest.raises(score.PairingRefused, match="not scored or run alike"):
        score.pair_records(a + b, condition_of(a[0]), condition_of(b[0]), meta)


def test_the_code_hash_covers_the_methods_folders_as_they_are(tmp_path):
    """Any file of the folders changes the hash, build leftovers and the parse cache (data, each run records the
    parse it read) do not, the folders' order does not, and an absent folder is named as absent."""
    for folder in ("agent/src", "harness/src"):
        (tmp_path / folder).mkdir(parents=True)
        (tmp_path / folder / "a.py").write_text("x = 1\n")
    first = code_sha256(tmp_path, ["agent/src", "harness/src"])
    assert code_sha256(tmp_path, ["harness/src", "agent/src"]) == first
    for leftover in ("__pycache__/a.cpython-310.pyc", "pkg.egg-info/PKG-INFO", "pkg/map_parses/0a1b/topology.json"):
        (tmp_path / "agent/src" / leftover).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / "agent/src" / leftover).write_text("built")
    assert code_sha256(tmp_path, ["agent/src", "harness/src"]) == first
    assert DATA_DIRS == ("map_parses",)
    assert tree_sha256(tmp_path / "agent/src") != tree_sha256(tmp_path / "agent/src", skip=DATA_DIRS)
    (tmp_path / "harness/src/a.py").write_text("x = 2\n")
    assert code_sha256(tmp_path, ["agent/src", "harness/src"]) != first
    assert code_sha256(tmp_path, ["agent/src", "missing/src"]) != code_sha256(tmp_path, ["agent/src"])
