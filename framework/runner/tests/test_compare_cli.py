"""``./mapnav compare`` through the entry point on synthetic scored records in run folders: the rows with n on every
line and the bootstrap's settings printed and recorded, the paired comparison, pairing's refusals passed on in one
line, the refusal of a difference without enough paired episodes for its interval, a malformed row or record, a run
folder that is not as its manifest finalized it, and a comparison record whose leak scan found truth; each setting its
own table (U first, the primary table; K the localization upper bound), the start-check and inputs-used lines, and a
paired comparison kept inside one setting; the development and the test areas reported apart (O24); a row whose runs
ran under two cap tables, or one that records none, refused in one line; a condition named over every record read,
whatever the filters, and taken by its name; a record that can never be paired set aside, said so."""
import json

import pytest

from mapnav_eval import score
from mapnav_eval.run_config import WALK_CAP_COUNTS, WALK_CAP_RULE, table_caps
from mapnav_runner.__main__ import main
from mapnav_runner import run_manifest

META = {"scorer": "mapnav-score-2", "sha256": "s" * 64, "harness": {"tag": "v0.5.0", "commit": "c" * 40},
        "params": {"delta": 3.0, "purpose": "comparison",
                   "scene": {"stage_sha256": "a" * 64, "policy_sha256": "b" * 64, "backend": "isaac_point"}}}
# The run rules' caps of a run of the cap table (owner decision O42) on an episode whose L* is 52.33 m: what the
# scorer copies from the truth dump into every scoring meta, and where a row's cap table is read.
TABLE_RULES = {"episode_caps": {**table_caps(52.33), "max_sim_time_s": None}, "walk_cap_rule": WALK_CAP_RULE,
               "walk_cap_counts": WALK_CAP_COUNTS}
EARLIER_RULES = {"episode_caps": {"max_walk_m": 156.99, "max_sim_time_s": None, "max_wall_s": 10800.0,
                                  "max_model_calls": 832, "max_cost_usd": 10.0},
                 "walk_cap_rule": "max(3 L*, L* + 100 m)"}           # a run of mapnav_eval 0.10.0 or 0.11.0


def _write(root, method, ep, success, *, meta=True, usd=0.1, label="U", config="c" * 64, leak="clean", sealed=True,
           purpose="comparison", setting="U", gate=None, inputs_used=None, failure_class=None, run_rules=TABLE_RULES,
           models=None, code=None, version=None, tag="", schema=None, body="point", report=None):
    run_id = f"{method}{tag}-{ep}" + ("" if setting == "U" else f"-{setting}")
    folder = root / "runs" / method / run_id / "evaluation"
    folder.mkdir(parents=True)
    rec = score.new_record(method=method, episode_id=ep, run_id=run_id, seed=0, repeat=0, setting=setting,
                           map_level="L2", row_label=label, episode_set_key="es-" + "7" * 16, area="C", body=body,
                           identity={"config_sha256": config}, models=models, code_sha256=code,
                           harness_version=version)
    if schema is not None:                             # a record of an older release
        rec["schema_version"] = schema
    if gate is not None:                               # what the scorer copies from score_inputs.json's init_gate
        rec["localization"]["initial"] = {"committed_node": None, "true_nearest_node": None, "hops": None,
                                          "graph_error_m": None, "gate": gate}
    rec["outcome"].update(success=success, spl=0.8 if success else 0.0, end_reason="arrived" if success else "stopped")
    rec["cost"]["usd_list_equiv"] = usd
    rec["integrity"].update(leak_scan=leak, leak_hits={"count": 1 if leak == "hits" else 0,
                                                       "files": ["calls/0001/prompt.txt"] if leak == "hits" else []})
    if failure_class is not None:
        rec["failure_class"] = failure_class
    (folder / "episode_record.json").write_text(json.dumps(rec))
    if inputs_used is not None or report is not None:  # what the run recorded (report.json, from its contract then)
        (folder.parent / "report.json").write_text(json.dumps({**({} if inputs_used is None else
                                                                    {"inputs_used": inputs_used}), **(report or {})}))
    if meta:                                           # run_rules None: a meta made before run rules were recorded
        params = {**META["params"], "purpose": purpose, **({} if run_rules is None else {"run_rules": run_rules})}
        (folder / "episode_scoring.json").write_text(json.dumps({**META, "params": params}))
    if sealed:                                         # the runner finalizes every run folder's manifest last
        run_manifest.finalize(folder.parent, run_id)
    return folder.parent


@pytest.fixture
def runs(tmp_path):
    for i in range(12):
        _write(tmp_path, "hm4", f"e{i:02d}", success=i < 9)
        _write(tmp_path, "hm_rd", f"e{i:02d}", success=i < 3)
    return tmp_path


def _refused(capsys, code, words):
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and words in err and err.count("\n") == 1, err


def test_one_condition_on_two_bodies_is_two_rows_never_pooled(tmp_path, capsys):
    """E0 (isolation_point) and E1 (point) runs of one config are one condition by every id but the body: compare keeps
    them apart, one row per body named by it (``bodies_apart``), read through --runs or an experiment's results table,
    and pairs them by those names; a condition on one body keeps its name."""
    from mapnav_runner import experiment
    results = tmp_path / ("exp" + experiment.RESULTS)
    for i in range(12):
        for body, tag in (("isolation_point", "-e0"), ("point", "-e1")):
            run = _write(tmp_path, "random_walk", f"e{i:02d}", success=i < (10 if tag == "-e0" else 4), tag=tag,
                         body=body)
            experiment.append_result(results, {"schema": experiment.RESULT_SCHEMA, "experiment_sha256": "a" * 64,
                                               "key": f"k{tag}{i}", "row": tag, "status": "done", "run_dir": str(run)})
        _write(tmp_path, "oracle_route", f"e{i:02d}", success=True)
    for source in (["--runs", str(tmp_path)], ["--results", str(results)]):
        assert main(["compare", *source, "--json"]) == 0
        rows = json.loads(capsys.readouterr().out)["rows"]
        labels = sorted((r["method"], r["row_label"], r["n_runs"]) for r in rows)
        want = [("random_walk", "U, body isolation_point", 12), ("random_walk", "U, body point", 12)]
        assert labels == (want if source[0] == "--results" else [("oracle_route", "U", 12), *want]), labels
    assert main(["compare", "--results", str(results), "--a", "random_walk/U, body isolation_point",
                 "--b", "random_walk/U, body point", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["n_paired_episodes"] == 12


def test_rows_print_n_on_every_line_and_the_bootstrap_settings(runs, capsys):
    assert main(["compare", "--runs", str(runs)]) == 0
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith(f"bootstrap: seed {score.BOOTSTRAP_SEED}, {score.BOOTSTRAP_RESAMPLES} resamples")
    assert lines[1].startswith("== setting U (unknown start") and "the primary table (n=2 rows, 24 runs) ==" in lines[1]
    assert lines[2] == "hm4, U setting U L2: n=12 episodes, 12 runs, 0 class D"
    assert lines[3].startswith("  success        0.750 [") and "wilson (n=12 episodes, 12 runs)" in lines[3]
    assert all("n=" in line for line in lines[1:])
    assert "not recorded in 12 run(s)" in "\n".join(lines)            # the base records carry no false_arrival


def test_rows_print_the_whole_metric_ladder_and_the_failure_reasons(runs, capsys):
    """Every registered metric has its line (``mapnav_eval.score.registered_metrics``) but an optional one that no
    run of the row recorded (Stage 2's world metrics, reported only where recorded); records scored before the
    metrics block count as not recorded, never guessed."""
    assert main(["compare", "--runs", str(runs)]) == 0
    out = capsys.readouterr().out
    rest = [m.name for m in score.registered_metrics()
            if m.name not in ("success", "spl", "false_arrival", "blind_arrival") and not m.optional]
    assert not any(line.startswith(f"  {m.name} ") for line in out.splitlines()
                   for m in score.registered_metrics() if m.optional)       # none of these runs recorded one
    lines = out.splitlines()
    starts = {len(line) - len(line[2:].split(" ", 1)[1].lstrip()) for line in lines
              if line[2:].split(" ", 1)[0] in rest}
    assert all(any(line.startswith(f"  {name} ") for line in lines) for name in rest)
    assert len(starts) == 1 and starts.pop() >= 2 + max(map(len, rest)) + 1   # one column, every name clear of it
    false_at = next(i for i, line in enumerate(lines) if line.startswith("  false arrival  "))
    assert lines[false_at].endswith("; a share of all runs (per declared arrival: none declared)")   # W8: both named
    assert lines[false_at + 1].startswith("  blind arrival  ")                 # beside false arrival (fw-21)
    assert "not recorded in 12 run(s)" in lines[false_at + 1]
    assert '  failure reasons {"not_recorded": ' in out


def test_the_false_arrival_line_names_its_share_and_the_one_per_declared_arrival(tmp_path, capsys):
    """Clean round, W8 (Gemini g2 finding 9a): 12 runs, 6 declared, 2 of those false: the line gives 2 of 12 runs
    (Wilson over episodes) and, named apart, 2 of the 6 declared arrivals; the JSON row carries the counts."""
    for i in range(12):
        run = _write(tmp_path, "hm4", f"e{i:02d}", success=i < 4, sealed=False)
        path = run / "evaluation" / "episode_record.json"
        rec = json.loads(path.read_text())
        rec["outcome"].update(declared_arrival=i < 6, false_arrival=4 <= i < 6)
        path.write_text(json.dumps(rec))
        run_manifest.finalize(run, run.name)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    line = next(x for x in lines if x.startswith("  false arrival  "))
    assert line.startswith("  false arrival  0.167 [") and "(n=12 episodes, 12 runs)" in line
    assert line.endswith("; a share of all runs (per declared arrival: 2/6 = 0.333)")
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)["rows"]
    assert row["false_arrival_per_declared"] == {"false": 2, "declared": 6, "rate": 2 / 6}


def test_a_row_whose_runs_recorded_how_their_walks_failed_prints_the_modes(tmp_path, capsys):
    """Stage 2 (``score.failure.nav_failure_mode``): a row with a run that recorded a navigation failure mode prints
    their counts under the failure reasons, and its JSON row carries them; a row scored before them prints neither
    (``test_a_comparison_only_folder_prints_byte_for_byte_as_before``)."""
    goal = {"sha256": "0" * 64, "declared": False, "success": False, "progress": 0.0, "stages_done": 0,
            "stages_total": 1, "option": 0, "avoid_entered": False, "in_order": True}
    modes = ["goal_miss_near", "dead_end_trap", "dead_end_trap", None]
    for i in range(12):
        run = _write(tmp_path, "hm4", f"e{i:02d}", success=i >= 4, sealed=False)
        path = run / "evaluation" / "episode_record.json"
        rec = json.loads(path.read_text())
        rec["metrics"] = {"schema": "mapnav.metrics/1", "values": {}, "goal": goal,
                          "failure_reason": {"version": score.FAILURE_REASON_VERSION,
                                             "reason": "never_localized" if i < 4 else None}}
        if i < 3 or i >= 4:                       # the fourth failed run was scored before the modes
            rec["metrics"]["nav_failure_mode"] = {"version": score.NAV_FAILURE_MODE_VERSION,
                                                  "mode": modes[i] if i < 4 else None, "evidence": None}
        assert not [e for e in score.validate(rec) if e.startswith("metrics")]   # the block as the scorer writes it
        path.write_text(json.dumps(rec))
        run_manifest.finalize(run, run.name)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    at = next(i for i, line in enumerate(lines) if line.startswith("  failure reasons "))
    assert lines[at] == '  failure reasons {"never_localized": 4} (n=12 runs + class D)'
    assert lines[at + 1] == ('  failure modes  {"dead_end_trap": 2, "goal_miss_near": 1, "not_recorded": 1} '
                             "(the walk's, n=12 runs)")
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    (row,) = json.loads(capsys.readouterr().out)["rows"]
    assert row["nav_failure_modes"] == {"dead_end_trap": 2, "goal_miss_near": 1, "not_recorded": 1}


def test_rows_as_json(runs, capsys):
    assert main(["compare", "--runs", str(runs), "--runs", str(runs / "runs"), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["n_records"] == 24                                     # a folder named twice: each record once
    assert doc["bootstrap"]["seed"] == score.BOOTSTRAP_SEED and doc["bootstrap"]["resamples"] > 0
    hm_rd = next(r for r in doc["rows"] if r["method"] == "hm_rd")
    assert hm_rd["success"]["k"] == 3 and hm_rd["end_reasons"] == {"arrived": 3, "stopped": 9}


def test_the_paired_comparison(runs, capsys):
    assert main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]) == 0
    out = capsys.readouterr().out
    assert "hm4, U - hm_rd, U: 12 paired episodes (12 paired runs); only a 0, only b 0, lost to class D 0" in out
    assert f"seed {score.BOOTSTRAP_SEED}" in out
    assert "success  mean difference +0.500 [" in out and "(n=12 episodes, 12 paired runs)" in out
    assert main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U", "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["metrics"]["spl"]["mean_difference"] == pytest.approx(0.4) and doc["bootstrap"]["seed"]


def test_a_pairing_refusal_is_passed_on_in_one_line(runs, capsys):
    _write(runs, "hm4", "e99", True, meta=False)
    _write(runs, "hm_rd", "e99", True)
    _refused(capsys, main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]), "no scoring meta")


def test_records_of_an_earlier_cap_table_are_read_as_they_were_and_never_paired_with_this_tables(tmp_path, capsys):
    """Runs of mapnav_eval 0.10.0 and 0.11.0 ran under R5's three caps and the walk cap rule max(3 L*, L* + 100 m),
    which their records keep: ./mapnav compare reads them as they were written (their rows tabled, two such rows paired)
    and refuses, in one line, to pair one with a row run under this table (owner decision O42), naming the run rules."""
    for i in range(12):
        _write(tmp_path, "hm4", f"e{i:02d}", success=i < 9, run_rules=EARLIER_RULES)
        _write(tmp_path, "hm_rd", f"e{i:02d}", success=i < 3, run_rules=EARLIER_RULES)
        _write(tmp_path, "hm_lg", f"e{i:02d}", success=i < 6, run_rules=TABLE_RULES)
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    rows = {r["method"]: r["success"]["k"] for r in json.loads(capsys.readouterr().out)["rows"]}
    assert rows == {"hm4": 9, "hm_rd": 3, "hm_lg": 6}
    assert main(["compare", "--runs", str(tmp_path), "--a", "hm4/U", "--b", "hm_rd/U"]) == 0
    assert "hm4, U - hm_rd, U: 12 paired episodes" in capsys.readouterr().out
    _refused(capsys, main(["compare", "--runs", str(tmp_path), "--a", "hm4/U", "--b", "hm_lg/U"]),
             "run_rules.walk_cap_rule")


def test_a_row_mixing_cap_tables_is_refused_in_the_rows_and_in_the_comparison(tmp_path, capsys):
    """Records of episodes e00 to e05 made under mapnav_eval 0.11.0's cap table and of e06 to e11 under this table's
    (owner decision O42), for both harnesses: each pair shares its run rules, but each row mixes two tables, so
    ./mapnav compare refuses the folder in one line, in its rows (text and JSON) and in the paired comparison, naming
    the two tables; never one row of 12 episodes, never 12 paired episodes."""
    for i in range(12):
        rules = EARLIER_RULES if i < 6 else TABLE_RULES
        _write(tmp_path, "hm4", f"e{i:02d}", success=i < 9, run_rules=rules)
        _write(tmp_path, "hm_rd", f"e{i:02d}", success=i < 3, run_rules=rules)
    tables = ("[max_wall_s 10800, max_model_calls 832, max_cost_usd 10, walk_cap_rule max(3 L*, L* + 100 m), "
              "walk_cap_counts not recorded (the odometer)] in 6 run(s) (hm4-e00, hm4-e01, hm4-e02, ...)",
              "[max_wall_s 5400, max_model_calls 600, max_cost_usd 5, walk_cap_rule max(2 L*, L* + 100 m), "
              "walk_cap_counts true_path] in 6 run(s) (hm4-e06, hm4-e07, hm4-e08, ...)")
    for extra, row in (([], "row hm4, U setting U L2"), (["--json"], "row hm4, U setting U L2"),
                       (["--a", "hm4/U", "--b", "hm_rd/U"], "row hm4, U")):
        _refused(capsys, main(["compare", "--runs", str(tmp_path), *extra]), f"{row} mixes 2 cap tables: "
                 + "; ".join(tables) + "; every run of a row runs under one cap table")


def test_a_record_whose_cap_table_is_not_recorded_joins_no_row(runs, capsys):
    """A record whose scoring meta holds no run rules (made before run rules were recorded) records no cap table: it
    never joins a row, as a record without a config_sha256 never does, so compare refuses its folder in one line."""
    _write(runs, "hm4", "e12", success=True, run_rules=None)
    _refused(capsys, main(["compare", "--runs", str(runs)]), "runs ['hm4-e12'] record no cap table")
    _refused(capsys, main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]),
             "made before run rules were recorded")


def test_no_difference_without_enough_pairs_for_its_interval(tmp_path, capsys):
    for i in range(score.MIN_PAIRED_EPISODES - 1):
        _write(tmp_path, "hm4", f"e{i}", True)
        _write(tmp_path, "hm_rd", f"e{i}", False)
    _refused(capsys, main(["compare", "--runs", str(tmp_path), "--a", "hm4/U", "--b", "hm_rd/U"]),
             f"{score.MIN_PAIRED_EPISODES - 1} paired episode(s)")


@pytest.mark.parametrize("extra, words", [(["--a", "hm4/U"], "takes both --a and --b"),
                                          (["--a", "hm4/", "--b", "hm_rd"], "a row is METHOD or METHOD/LABEL")])
def test_malformed_requests_are_refused(runs, capsys, extra, words):
    _refused(capsys, main(["compare", "--runs", str(runs)] + extra), words)


def test_a_missing_folder_or_unreadable_record_is_refused(runs, tmp_path, capsys):
    _refused(capsys, main(["compare", "--runs", str(tmp_path / "none")]), "not a folder")
    bad = runs / "runs" / "hm4" / "x" / "evaluation"
    bad.mkdir(parents=True)
    (bad / "episode_record.json").write_text("{not json")
    run_manifest.finalize(bad.parent, "x")
    _refused(capsys, main(["compare", "--runs", str(runs)]), "episode_record.json")


def test_a_row_mixing_configs_is_refused_in_the_rows_and_in_the_comparison(runs, capsys):
    """Owner decision C4: one row, one config; a record of another config (or none) is refused, naming the key."""
    _write(runs, "hm4", "e12", success=True, config="d" * 64)
    _refused(capsys, main(["compare", "--runs", str(runs)]), "config_sha256")
    _refused(capsys, main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]), "config_sha256")
    _write(runs, "hm_rd", "e13", success=True, config=None)
    _refused(capsys, main(["compare", "--runs", str(runs), "--a", "hm_rd/U", "--b", "hm_rd/U"]), "no config_sha256")


# ----- sealed runs and the leak scan --------------------------------------------------------------------------------
def test_a_run_not_as_its_manifest_finalized_it_is_refused(runs, capsys):
    run = runs / "runs" / "hm4" / "hm4-e03"
    assert run_manifest.verify(run) is None
    record = run / "evaluation" / "episode_record.json"
    record.write_text(record.read_text().replace('"success": true', '"success": false'))      # re-scored in place
    _refused(capsys, main(["compare", "--runs", str(runs)]), "changed ['evaluation/episode_record.json']")
    run_manifest.finalize(run, "hm4-e03")
    (run / "evaluation" / "extra.json").write_text("{}")
    _refused(capsys, main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]),
             "not listed ['evaluation/extra.json']")
    (run / "evaluation" / "extra.json").unlink()
    run_manifest.open_manifest(run, "hm4-e03")                  # a run whose runner never finished
    _refused(capsys, main(["compare", "--runs", str(runs)]), "'open', not finalized")
    (run / run_manifest.MANIFEST).unlink()
    _refused(capsys, main(["compare", "--runs", str(runs)]), "no manifest.json")


def test_a_comparison_record_with_a_leak_hit_is_refused_and_a_diagnostic_one_warned(runs, capsys):
    _write(runs, "hm4", "e12", True, leak="hits")
    _refused(capsys, main(["compare", "--runs", str(runs)]), "hm4-e12: its leak scan found 1 hit(s)")
    _refused(capsys, main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]), "calls/0001/prompt.txt")
    _write(runs, "hm_rd", "e13", True, leak=None)
    _refused(capsys, main(["compare", "--runs", str(runs / "runs" / "hm_rd")]), "not recorded")


def test_a_diagnostic_record_with_a_leak_hit_is_warned_about(tmp_path, capsys):
    for i in range(3):
        _write(tmp_path, "hm4", f"e{i}", True, leak="hits" if i == 0 else "clean", purpose="diagnostic")
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    assert "warning: diagnostic run hm4-e0: its leak scan found truth" in capsys.readouterr().err


def _channel_hit(folder, run_id):
    """Give a written run the integrity record_checks makes of a report whose channel audit found an oracle read in a
    U row (fw-16), and seal it again."""
    from mapnav_runner import episode
    path = folder / "evaluation" / "episode_record.json"
    rec = json.loads(path.read_text())
    report = {"leak_scan": {"hits_total": 0, "files_with_hits": [], "clean": True},
              "channel_reads": {"by_privilege": {"oracle": 1}, "hits_total": 1, "clean": False,
                                "hits": [{"t": 1.0, "reader": "oracle", "channel": "front.semantic_segmentation",
                                          "privilege": "oracle"}]}}
    models, rec["ids"]["models"] = rec["ids"]["models"], rec["ids"]["models"] or {}
    episode.record_checks(rec, report)
    rec["ids"]["models"] = models
    assert rec["integrity"]["channel_reads"] == "hits" and rec["integrity"]["leak_scan"] == "clean"
    path.write_text(json.dumps(rec))
    run_manifest.finalize(folder, run_id)


def test_a_record_served_an_oracle_channel_outside_an_oracle_row_is_dropped_like_a_leak_hit(runs, capsys):
    _channel_hit(_write(runs, "hm4", "e12", True), "hm4-e12")
    _refused(capsys, main(["compare", "--runs", str(runs)]), "hm4-e12: the simulator served it a channel above")


def test_a_record_whose_harness_found_no_usage_record_is_refused_by_compare(runs, capsys):
    """A method result naming its usage source missing (mapnav_agent.protocol.USAGE_SOURCE): record_checks marks the record's
    integrity, and compare refuses it with the reason; the same report without the field leaves the record as it was (the control)."""
    from mapnav_agent.protocol import USAGE_SOURCE, USAGE_SOURCE_MISSING
    from mapnav_runner import episode
    folder = _write(runs, "hm4", "e12", True)
    path = folder / "evaluation" / "episode_record.json"
    rec = json.loads(path.read_text())
    report = {"leak_scan": {"hits_total": 0, "files_with_hits": [], "clean": True}}
    models, rec["ids"]["models"] = rec["ids"]["models"], rec["ids"]["models"] or {}
    assert "usage_source" not in episode.record_checks(rec, {**report, "method_result": {"calls": 3}})["integrity"]
    episode.record_checks(rec, {**report, "method_result": {USAGE_SOURCE: USAGE_SOURCE_MISSING}})
    rec["ids"]["models"] = models
    assert rec["integrity"]["usage_source"] == "missing"
    path.write_text(json.dumps(rec))
    run_manifest.finalize(folder, "hm4-e12")
    _refused(capsys, main(["compare", "--runs", str(runs)]), "hm4-e12: its harness found no record of what its model calls used")


@pytest.mark.parametrize("pin, kept", [({"verdict": "unpinned", "reasons": ["the client's version is 2.1.322"]}, "the client's version is 2.1.322"),
                                       ({"verdict": "missing", "reasons": ["no session file of the CLI's was there"]}, "no session file"),
                                       ("pinned", "not a verdict")])
def test_a_record_whose_seat_client_text_is_not_pinned_is_refused_by_compare(runs, capsys, pin, kept):
    """A method result whose client text is not pinned (mapnav_agent.protocol.CLIENT_TEXT_PIN; a value that is no verdict object is
    unpinned, saying so): record_checks marks the record's integrity, and compare refuses it with the reason; a pinned verdict adds
    "pinned" and nothing else (the control)."""
    from mapnav_agent.protocol import CLIENT_TEXT_PIN
    from mapnav_runner import episode
    folder = _write(runs, "hm4", "e12", True)
    path = folder / "evaluation" / "episode_record.json"
    rec = json.loads(path.read_text())
    report = {"leak_scan": {"hits_total": 0, "files_with_hits": [], "clean": True}}
    models, rec["ids"]["models"] = rec["ids"]["models"], rec["ids"]["models"] or {}
    clean = episode.record_checks(json.loads(json.dumps(rec)), {**report, "method_result": {CLIENT_TEXT_PIN: {"verdict": "pinned",
                                                                                                         "reasons": []}}})
    assert clean["integrity"]["client_text"] == "pinned" and "client_text_reasons" not in clean["integrity"]
    episode.record_checks(rec, {**report, "method_result": {CLIENT_TEXT_PIN: pin}})
    rec["ids"]["models"] = models
    assert rec["integrity"]["client_text"] == ("unpinned" if pin == "pinned" else pin["verdict"])
    path.write_text(json.dumps(rec))
    run_manifest.finalize(folder, "hm4-e12")
    code = main(["compare", "--runs", str(runs)])
    err = capsys.readouterr().err
    assert code == 2 and err.startswith("refused: ") and "hm4-e12: what its seat's client added of its own" in err and kept in err, err


def test_a_diagnostic_record_served_an_oracle_channel_is_warned_about(tmp_path, capsys):
    for i in range(3):
        folder = _write(tmp_path, "hm4", f"e{i}", True, purpose="diagnostic", sealed=i != 0)
        if i == 0:
            _channel_hit(folder, "hm4-e0")
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    assert "warning: diagnostic run hm4-e0: the simulator served it a channel above" in capsys.readouterr().err


# ----- each setting its own table; the start check; the inputs used -------------------------------------------------
NO_CHECK = {"rule": None, "share": None, "nodes": None, "allowed_nodes": None, "radius_m": None, "predicted_m": None,
            "hops": None}
U_GATE = {"pass": True, **NO_CHECK, "rule": "nearest_nodes", "share": 0.2, "nodes": 10, "allowed_nodes": 2,
          "radius_m": 8.0, "predicted_m": 2.0, "hops": 1, "setting": "U", "given": False}
K_GATE = {"pass": True, **NO_CHECK, "setting": "K", "given": True}
MAP_AND_POSE, MAP_ONLY, NEITHER = ({"map": True, "start_pose": True}, {"map": True, "start_pose": False},
                                  {"map": False, "start_pose": False})
NA_GATE = {"pass": None, **NO_CHECK, "setting": "U", "given": False, "status": "not_applicable",
           "reason": "map-free: no localization on a map"}


def test_a_row_s_not_applicable_start_checks_name_their_reason(tmp_path, capsys):
    """A localization-free harness's U runs (it reads the map but names no place on it) are not applicable for their
    own reason, and the row says which; a map-free row keeps its own."""
    place_free = {**NA_GATE, "reason": "localization-free: names no place on the map"}
    for i in range(2):
        _write(tmp_path, "our_mip", f"e{i}", i < 1, gate=place_free, inputs_used=MAP_ONLY)
        _write(tmp_path, "mapgpt", f"e{i}", i < 1, gate=NA_GATE, inputs_used=NEITHER)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "  start check    2 not applicable (localization-free: names no place on the map) (n=2 runs)" in out
    assert "  start check    2 not applicable (map-free: no localization on a map) (n=2 runs)" in out
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    rows = {r["method"]: r for r in json.loads(capsys.readouterr().out)["rows"]}
    assert rows["our_mip"]["start_check_reasons"] == ["localization-free: names no place on the map"]


def test_each_setting_is_its_own_table_u_first_and_k_the_localization_upper_bound(tmp_path, capsys):
    """Owner 2026-10-22: U is the primary setting, K the localization upper bound (the same method with the start pose
    given); R2 c: each setting its own table, a row never joins another setting's. K records are written first, so the
    order is the tables' own, not the records'."""
    for i in range(3):
        _write(tmp_path, "hm_rd", f"e{i}", True, setting="K", gate=K_GATE, inputs_used=MAP_AND_POSE)
        _write(tmp_path, "hm_rd", f"e{i}", i < 2, gate=U_GATE if i < 2 else {**U_GATE, "pass": False, "hops": 4},
               inputs_used=MAP_ONLY)
        _write(tmp_path, "mapgpt", f"e{i}", i < 1, gate=NA_GATE, inputs_used=NEITHER)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    headings = [line for line in lines if line.startswith("== ")]
    assert len(headings) == 2 and headings[0].startswith("== setting U") and "primary table" in headings[0]
    assert headings[1].startswith("== setting K") and "localization upper bound" in headings[1]
    assert "the same method with the start pose as an extra input; never joined with setting U" in headings[1]
    u, k = lines.index(headings[0]), lines.index(headings[1])
    rows = [line for line in lines if not line.startswith((" ", "==", "bootstrap"))]
    assert rows == ["hm_rd, U setting U L2: n=3 episodes, 3 runs, 0 class D",
                    "mapgpt, U setting U L2: n=3 episodes, 3 runs, 0 class D",
                    "hm_rd, U setting K L2: n=3 episodes, 3 runs, 0 class D"]
    assert u < lines.index(rows[0]) < lines.index(rows[1]) < k < lines.index(rows[2])
    assert all("n=" in line for line in lines[1:])
    block = lines[lines.index(rows[1]):k]                          # mapgpt in U: no start check, never "passed"
    assert "  start check    3 not applicable (map-free: no localization on a map) (n=3 runs)" in block
    assert "  inputs used    map no, start pose no (as every run recorded it) (n=3 runs)" in block
    block = lines[lines.index(rows[0]):lines.index(rows[1])]
    assert "  start check    2 passed, 1 failed (n=3 runs)" in block
    assert "  inputs used    map yes, start pose no (as every run recorded it) (n=3 runs)" in block
    block = lines[lines.index(rows[2]):]
    assert "  start check    3 given (n=3 runs)" in block
    assert "  inputs used    map yes, start pose yes (as every run recorded it) (n=3 runs)" in block
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [(t["table"], t["setting"], t["rows"]) for t in doc["tables"]] == [
        ("primary", "U", 2), ("localization_upper_bound", "K", 1)]
    assert [(r["method"], r["setting"], r["table"]) for r in doc["rows"]] == [
        ("hm_rd", "U", "primary"), ("mapgpt", "U", "primary"), ("hm_rd", "K", "localization_upper_bound")]
    mapgpt = doc["rows"][1]
    assert mapgpt["start_check"]["not_applicable"] == 3 and mapgpt["start_check"]["passed"] == 0
    assert mapgpt["inputs_used"] == {"map": False, "start_pose": False}
    assert main(["compare", "--runs", str(tmp_path), "--setting", "K", "--json"]) == 0
    assert [r["setting"] for r in json.loads(capsys.readouterr().out)["rows"]] == ["K"]


def test_an_oracle_row_is_its_own_table_after_u_and_k_and_an_unknown_harness_reads_unknown_inputs(tmp_path, capsys):
    _write(tmp_path, "oracle_route", "e0", True, setting="oracle-route",
           gate={"pass": True, **NO_CHECK, "setting": "oracle-route", "given": True},
           inputs_used=MAP_AND_POSE)
    _write(tmp_path, "not_a_harness_here", "e0", True, gate=U_GATE)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    headings = [line for line in lines if line.startswith("== ")]
    assert headings[0].startswith("== setting U") and headings[1].startswith("== setting oracle-route: a labelled "
                                                                              "oracle row")
    assert "  inputs used    not recorded in the run's report.json (n=1 runs)" in lines
    assert "  inputs used    map yes, start pose yes (as every run recorded it) (n=1 runs)" in lines


def test_a_rows_inputs_used_are_what_its_own_runs_recorded_never_the_checkouts_contract(tmp_path, capsys):
    """Round V: "inputs used" reads each run's report.json (``inputs_used``, written from the harness's contract when
    the run ran), so an old row is described by its own runs: hm_rd's contract in this checkout reads the map, but a
    row whose runs recorded otherwise says what they recorded; runs that recorded nothing say so (never the contract);
    runs that differ are counted apart; class-D runs are left out, as in the start check; a report.json whose
    inputs_used is malformed is refused, naming it."""
    for i in range(3):
        _write(tmp_path / "old", "hm_rd", f"e{i}", True, gate=U_GATE)                     # before round U: none
        _write(tmp_path / "rec", "hm_rd", f"e{i}", True, gate=U_GATE, inputs_used=NEITHER)
        _write(tmp_path / "mix", "hm_rd", f"e{i}", True, gate=U_GATE, inputs_used=MAP_ONLY if i else NEITHER)
    _write(tmp_path / "mix", "hm_rd", "e3", True, gate=U_GATE, failure_class="D")      # no report.json: class D
    for folder, words in (("old", "not recorded in the run's report.json (n=3 runs)"),
                          ("rec", "map no, start pose no (as every run recorded it) (n=3 runs)"),
                          ("mix", "the runs differ: map no, start pose no in 1 run(s); map yes, start pose no in 2 "
                                  "run(s)")):
        assert main(["compare", "--runs", str(tmp_path / folder)]) == 0
        assert f"  inputs used    {words}" in capsys.readouterr().out.splitlines(), folder
    assert main(["compare", "--runs", str(tmp_path / "mix"), "--json"]) == 0
    row = json.loads(capsys.readouterr().out)["rows"][0]
    assert row["inputs_used"] is None and row["inputs_used_runs"] == [
        {"inputs_used": NEITHER, "n_runs": 1}, {"inputs_used": MAP_ONLY, "n_runs": 2}]
    bad = _write(tmp_path / "bad", "hm_rd", "e0", True, gate=U_GATE, inputs_used={"map": "yes"})
    _refused(capsys, main(["compare", "--runs", str(tmp_path / "bad")]), str(bad / "report.json"))


def test_a_paired_comparison_stays_inside_one_setting(tmp_path, capsys):
    """Pairing joins on the setting, but one difference over U's and K's pairs would join their tables (R2 c): the
    command refuses until --setting names one."""
    for i in range(12):
        for setting in ("U", "K"):
            _write(tmp_path, "hm4", f"e{i:02d}", i < 9, setting=setting)
            _write(tmp_path, "hm_rd", f"e{i:02d}", i < 3, setting=setting)
    _refused(capsys, main(["compare", "--runs", str(tmp_path), "--a", "hm4/U", "--b", "hm_rd/U"]),
             "span the settings ['K', 'U']")
    assert main(["compare", "--runs", str(tmp_path), "--a", "hm4/U", "--b", "hm_rd/U", "--setting", "U"]) == 0
    assert "12 paired episodes (12 paired runs)" in capsys.readouterr().out


OPUS = {"navigator": {"model": "claude-opus-5-5", "backend": "claude", "effort": "xhigh", "snapshot": "claude-opus-5-5"}}
FABLE = {"navigator": {"model": "claude-fable-5-1", "backend": "claude", "effort": "high", "snapshot": "claude-fable-5-1"}}


def test_a_condition_is_named_over_every_record_read_and_taken_by_its_name(tmp_path, capsys):
    """Owner decision O59: a condition's name is made over every record read, before --setting keeps some, so the name
    a table prints is the name --a and --b take under any filter (two codes of one version name their code; under
    --setting U only one of them has runs); METHOD/LABEL names the conditions the filters keep, and naming two, or a
    name of none, is refused, listing them."""
    for i in range(12):
        _write(tmp_path, "our_mip", f"e{i:02d}", i < 9, models=OPUS, code="1" * 64, version="0.5.0", config="a" * 64)
        _write(tmp_path, "our_mip", f"e{i:02d}", i < 6, models=FABLE, code="1" * 64, version="0.5.0",
               config="b" * 64, tag="-fable")
        _write(tmp_path, "our_mip", f"e{i:02d}", i < 3, models=OPUS, code="2" * 64, version="0.5.0", config="a" * 64,
               setting="K")
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    names = sorted({r["condition"] for r in json.loads(capsys.readouterr().out)["rows"]})
    opus, fable = ("our_mip 0.5.0 (code 11111111), navigator claude-opus-5-5 xhigh, U",
                   "our_mip 0.5.0 (code 11111111), navigator claude-fable-5-1 high, U")
    assert names == [fable, opus, "our_mip 0.5.0 (code 22222222), navigator claude-opus-5-5 xhigh, U"]
    assert main(["compare", "--runs", str(tmp_path), "--setting", "U", "--a", opus, "--b", fable]) == 0
    assert f"{opus} - {fable}: 12 paired episodes" in capsys.readouterr().out
    _refused(capsys, main(["compare", "--runs", str(tmp_path), "--setting", "U", "--a", "our_mip/U", "--b", fable]),
             f"'our_mip/U' names 2 conditions")
    _refused(capsys, main(["compare", "--runs", str(tmp_path), "--setting", "U", "--a", "our_mip 0.5.0", "--b", fable]),
             "names no condition of these records; they are: " + "; ".join([fable, opus]))


def test_a_record_that_can_never_be_paired_is_set_aside_and_said_so(runs, capsys):
    """A record of an older schema in the results folder (every record made before mapnav_eval 0.13.0) blocks no
    comparison of two others: set aside, and the comparison says how many and why; a row of only such records is
    refused in one line."""
    _write(runs, "hm_lg", "e00", True, schema="mapnav-episode-4")
    assert main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]) == 0
    out = capsys.readouterr().out
    assert "hm4, U - hm_rd, U: 12 paired episodes" in out
    assert ("set aside: 1 record(s) that can never be paired (schema mapnav-episode-4 is not the current "
            "mapnav-episode-6: diagnostics only)") in out
    assert main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U", "--json"]) == 0
    assert [x["run_id"] for x in json.loads(capsys.readouterr().out)["set_aside"]] == ["hm_lg-e00"]
    _refused(capsys, main(["compare", "--runs", str(runs), "--a", "hm_lg/U", "--b", "hm_rd/U"]),
             "holds only records that can never be paired (1: hm_lg-e00)")


def test_the_development_and_test_areas_are_reported_apart(tmp_path, capsys):
    """Owner decision O24: a record's split is its episode id's; the development areas' tables come first, then the
    test areas', each heading naming its split, a row never joins records of both, ``--split`` keeps one, and a paired
    comparison whose rows span both is refused until ``--split`` names one."""
    for i in range(12):
        for area, split in (("mlA", "dev"), ("mlB", "test")):
            ep = f"area_{area}-L2-{split}-{i + 1:04d}"
            _write(tmp_path, "hm4", ep, i < 9)
            _write(tmp_path, "hm_rd", ep, i < 3)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    heads = [line for line in lines if line.startswith("== ")]
    assert len(heads) == 2 and heads[0].startswith("== development areas: setting U")
    assert heads[1].startswith("== test areas (reported apart from the development areas): setting U")
    assert lines.count("hm4, U setting U L2: n=12 episodes, 12 runs, 0 class D") == 2
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [(t["split"], t["rows"]) for t in doc["tables"]] == [("dev", 2), ("test", 2)]
    assert sorted(r["split"] for r in doc["rows"]) == ["dev", "dev", "test", "test"]
    assert main(["compare", "--runs", str(tmp_path), "--split", "test"]) == 0
    heads = [line for line in capsys.readouterr().out.splitlines() if line.startswith("== ")]
    assert len(heads) == 1 and heads[0].startswith("== test areas")
    _refused(capsys, main(["compare", "--runs", str(tmp_path), "--a", "hm4/U", "--b", "hm_rd/U"]),
             "span the splits ['dev', 'test']")
    assert main(["compare", "--runs", str(tmp_path), "--a", "hm4/U", "--b", "hm_rd/U", "--split", "dev"]) == 0
    assert "12 paired episodes (12 paired runs)" in capsys.readouterr().out


# ----- P24: the blind bar beside setting U's start check, the pointing check in setting K ----------------------------
GROUND_GATE = {"pass": True, "rule": "ground_share", "share": 0.2, "share_radius_m": 30.0, "warp_floor_m": None,
               "r_m": 30.0, "predicted_m": 4.0, "map_point": [0.4, 0.6], "hops": None, "setting": "U", "given": False}


def test_setting_u_prints_the_blind_bar_and_setting_k_the_pointing_check(tmp_path, capsys):
    """P24: beside setting U's start check of a row judged by ground_share, the blind bar of each area and map level
    its runs ran, keyed on the record's map level (L2 here, run from area C's L1 episodes: its label and its warp's
    floor are L2's, over the requested starts of the 50 L1 episodes, from data/truth: gate.level_blind_bar); a record
    whose truth cannot be read says why, never a number; in setting K the pointing check over report.json's
    pointing_check of each run."""
    from mapnav_runner import gate
    for i in range(1, 4):
        _write(tmp_path, "mip_nav", f"area_C-L1-dev-000{i}", i < 3, gate=GROUND_GATE)
        check = {"status": "judged", "error_m": 2.0 * i, "error_frac": {"dfx": 0.01, "dfy": 0.0, "norm": 0.01 * i}}
        _write(tmp_path, "mip_nav", f"area_C-L1-dev-000{i}", True, setting="K", gate=K_GATE,
               report={"pointing_check": check if i < 3 else {"status": "no_map_point"}})
    bar = gate.level_blind_bar("C", "L2", "dev", episode_levels=("L1",), share=0.2)     # the records' share (P24)
    ins, ho = bar["in_sample"], bar["held_out"]
    assert ins["episodes"] == 50 and bar["rule"] == "ground_share" and bar["warp_floor_m"] is None
    assert bar["level"] == "L2" and bar["episode_levels"] == ["L1"] and bar["share"] == 0.2
    assert 0.2 <= ins["pass_rate"] <= 1.0 and bar == gate.level_blind_bar("C", "L2", "dev", episode_levels=("L1",),
                                                                           share=0.2)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    lines = capsys.readouterr().out.splitlines()
    [blind] = [x for x in lines if x.startswith("  blind bar")]
    assert blind == (f"  blind bar      area C L2 (ground_share at 0.2): start check 1.000 (3 of 3 runs), held-out bar "
                     f"{ho['bar']:.3f} (chosen on one half of the episodes, tested on the other, both ways; halves of "
                     f"25 and 25 episodes by requested start), chance-corrected +1.000; "
                     f"in-sample bar {ins['pass_rate']:.3f} (a diagnostic: {ins['passes']} of 50 episodes of L1, "
                     f"requested starts, the best of {ins['candidates']} fixed points on G*) (n=1 area level(s))")
    assert lines.index(blind) == next(i for i, x in enumerate(lines) if x.startswith("  start check")) + 1
    [point] = [x for x in lines if x.startswith("  pointing check")]
    assert point == ("  pointing check mean error 3.00 m (0.0150 of the map), largest 4.00 m over 2 judged run(s); "
                     "no map point in 1, unjudged 0, not recorded 0 (n=3 runs)")
    _write(tmp_path, "other", "e1", True, gate=GROUND_GATE)
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    rows = json.loads(capsys.readouterr().out)["rows"]
    [other] = [r for r in rows if r["method"] == "other"]
    assert other["blind_bar"] == [{"area": None, "level": "L2", "share": 0.2, "status": "not computed",
                                   "why": "episode id 'e1' names no area"}]


def test_the_blind_bar_is_printed_only_beside_rows_judged_by_ground_share(tmp_path, capsys):
    """P24 review: a row judged by the old nearest_nodes rule, a map-free row and a row whose start check does not
    apply get no blind bar (it is ground_share's chance bar)."""
    for i in range(1, 3):
        _write(tmp_path, "old", f"area_C-L1-dev-000{i}", True, gate=U_GATE)
        _write(tmp_path, "mapgpt", f"area_C-L1-dev-000{i}", True, gate=NA_GATE)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    out = capsys.readouterr().out
    assert "start check" in out and "blind bar" not in out
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    assert all("blind_bar" not in r for r in json.loads(capsys.readouterr().out)["rows"])


# ----- P25: the held-out bar and the chance-corrected score at share 0.05 --------------------------------------------
def test_a_row_at_005_prints_its_held_out_bar_and_chance_corrected_score(tmp_path, capsys):
    """P25: a row judged at 0.05 gets the bars at 0.05: area C's held-out bar 0.20 (in-sample 0.26 kept as a
    diagnostic), its raw pass rate (passed over passed and failed) and (pass - bar) / (1 - bar), negative when worse
    than blind; the JSON keeps both bars."""
    gate005 = {**GROUND_GATE, "share": 0.05}
    for i in range(1, 6):
        _write(tmp_path, "mip_nav", f"area_C-L1-dev-000{i}", i == 1, gate={**gate005, "pass": i == 1})
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)["rows"]
    [b] = row["blind_bar"]
    assert (b["share"], b["status"], b["held_out"]["bar"], b["in_sample"]["pass_rate"]) == (0.05, "computed",
                                                                                             pytest.approx(0.2),
                                                                                             pytest.approx(0.26))
    assert b["start_check"] == {"passed": 1, "judged": 5, "pass_rate": 0.2}
    assert b["chance_corrected"]["value"] == pytest.approx(0.0, abs=1e-12)
    assert b["split"]["episodes"] == [25, 25]
    _write(tmp_path, "mip_nav", "area_C-L1-dev-0006", False, gate={**gate005, "pass": False})
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    [blind] = [x for x in capsys.readouterr().out.splitlines() if x.startswith("  blind bar")]
    assert "start check 0.167 (1 of 6 runs), held-out bar 0.200" in blind
    assert f"chance-corrected {(1 / 6 - 0.2) / 0.8:+.3f}; in-sample bar 0.260 (a diagnostic" in blind
    # the denominator (review S2, B1): an unjudged run and not-applicable ones (map-free; localizing, which is keyed
    # here by the share its localizations met) are left out; a run that never
    # localized failed the start check at ground_share 0.05 and counts, so the runs are start_check_passed's
    _write(tmp_path, "mip_nav", "area_C-L1-dev-0007", False, gate={**gate005, "pass": None, "status": "unjudged",
                                                                   "reason": "no judge"})
    _write(tmp_path, "mip_nav", "area_C-L1-dev-0008", False, gate=NA_GATE)
    _write(tmp_path, "mip_nav", "area_C-L1-dev-0009", False, gate=NEVER_LOCALIZED_005)
    _write(tmp_path, "mip_nav", "area_C-L1-dev-0010", False, gate={    # a localizing run judged at 0.05: keyed here,
        "pass": None, "status": "not_applicable", "reason": score.LOCALIZING_REASON, "setting": "U",  # no start check
        "given": False, "localizations_judged_by": "ground_share", "localizations_share": 0.05})
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    [row] = json.loads(capsys.readouterr().out)["rows"]
    [b] = row["blind_bar"]
    assert b["start_check"] == {"passed": 1, "judged": 7, "pass_rate": pytest.approx(1 / 7)}
    assert row["start_check_passed"]["estimate"] == pytest.approx(b["start_check"]["pass_rate"])
    assert b["chance_corrected"]["value"] == pytest.approx((1 / 7 - 0.2) / 0.8)


NEVER_LOCALIZED_005 = {"pass": False, "rule": "ground_share", "share": 0.05, "share_radius_m": None,
                       "warp_floor_m": None, "r_m": None, "predicted_m": None, "map_point": None, "hops": None,
                       "setting": "U", "given": False, "reason": score.NEVER_LOCALIZED_REASON}


def test_never_localized_runs_count_as_failed_start_checks_beside_the_bar(tmp_path, capsys):
    """Review B1: runs that never localized failed ground_share's start check (scoring.scoring_gate) and count in the raw
    pass rate beside the bar as start_check_passed counts them: 2 passed and 3 never localized give 0.400 and
    (0.4 - 0.2) / 0.8 = +0.250; a row of never-localized runs alone still gets its bar line, 0 of 3 and -0.250."""
    gate005 = {**GROUND_GATE, "share": 0.05}
    for i in range(1, 3):
        _write(tmp_path, "mip_nav", f"area_C-L1-dev-000{i}", True, gate=gate005)
    for i in range(3, 6):
        _write(tmp_path, "mip_nav", f"area_C-L1-dev-000{i}", False, gate=NEVER_LOCALIZED_005)
        _write(tmp_path, "lost", f"area_C-L1-dev-000{i}", False, gate=NEVER_LOCALIZED_005)
    assert main(["compare", "--runs", str(tmp_path), "--json"]) == 0
    rows = {r["method"]: r for r in json.loads(capsys.readouterr().out)["rows"]}
    [b] = rows["mip_nav"]["blind_bar"]
    assert b["start_check"] == {"passed": 2, "judged": 5, "pass_rate": pytest.approx(0.4)}
    assert rows["mip_nav"]["start_check_passed"]["estimate"] == pytest.approx(0.4)
    assert b["chance_corrected"]["value"] == pytest.approx(0.25)
    [lost] = rows["lost"]["blind_bar"]
    assert (lost["share"], lost["start_check"]["judged"], lost["start_check"]["pass_rate"]) == (0.05, 3, 0.0)
    assert lost["chance_corrected"]["value"] == pytest.approx(-0.25)
    assert main(["compare", "--runs", str(tmp_path)]) == 0
    blinds = [x for x in capsys.readouterr().out.splitlines() if x.startswith("  blind bar")]
    assert any("start check 0.400 (2 of 5 runs)" in x and "chance-corrected +0.250" in x for x in blinds)
    assert any("start check 0.000 (0 of 3 runs)" in x and "chance-corrected -0.250" in x for x in blinds)


def test_rows_at_02_and_005_are_refused_together(tmp_path, capsys):
    """P25: a row whose records were judged at 0.2 (P24) and at 0.05 is refused, never pooled."""
    _write(tmp_path, "mip_nav", "area_C-L1-dev-0001", True, gate=GROUND_GATE)
    _write(tmp_path, "mip_nav", "area_C-L1-dev-0002", True, gate={**GROUND_GATE, "share": 0.05})
    assert main(["compare", "--runs", str(tmp_path)]) != 0
    assert "ground_share at 0.05 in 1 run" in capsys.readouterr().err


def test_the_held_out_split_is_the_same_at_every_level_and_in_any_row_order(monkeypatch):
    """P25: area C's L1 and L2 rows share their starts, so their halves and held-out bars are the same; reversing or
    shuffling the episode rows changes neither."""
    import random
    from mapnav_runner import gate, truth
    l1 = gate.level_blind_bar("C", "L1", "dev")
    l2 = gate.level_blind_bar("C", "L2", "dev")
    assert l1["held_out"] == l2["held_out"] and l1["held_out"]["bar"] == pytest.approx(0.2)
    read = truth.read_episodes
    rows = list(read("C", "dev"))
    random.Random(3).shuffle(rows)
    monkeypatch.setattr(truth, "read_episodes", lambda area, split=None: rows)
    assert gate.level_blind_bar("C", "L1", "dev")["held_out"] == l1["held_out"]


# ----- one row, one purpose; one run, counted once (round 1, B1 and B2) ---------------------------------------------
GOLDEN = __import__("pathlib").Path(__file__).parent / "data" / "compare_golden"


def _golden_folder(root):
    """A comparison-only folder of every table kind compare prints: setting U and K rows of two harnesses, a row with
    repeats (its rates take the cluster bootstrap), an oracle row, the development and the test areas, a class-D run.
    Its text and JSON output at base commit dec0667 are pinned in ``data/compare_golden``."""
    for i in range(12):
        _write(root, "hm4", f"e{i:02d}", i < 9, gate=U_GATE, inputs_used=MAP_ONLY, usd=0.1 * (i % 3))
        _write(root, "hm_rd", f"e{i:02d}", i < 3, gate={**U_GATE, "pass": i % 2 == 0}, inputs_used=MAP_ONLY,
               failure_class="D" if i == 11 else None)
        _write(root, "hm4", f"e{i:02d}", i < 10, setting="K", gate=K_GATE, inputs_used=MAP_AND_POSE)
        for rep in range(2):
            run = _write(root, "hm_lg", f"e{i:02d}", (i + rep) % 3 != 0, tag=f"-r{rep}", gate=U_GATE)
            path = run / "evaluation" / "episode_record.json"
            rec = json.loads(path.read_text())
            rec["ids"]["repeat"] = rep
            path.write_text(json.dumps(rec))
            run_manifest.finalize(run, rec["ids"]["run_id"])
        ep = f"area_mlB-L2-test-{i + 1:04d}"
        _write(root, "hm4", ep, i < 6, gate=U_GATE)
    _write(root, "oracle_route", "e00", True, setting="oracle-route",
           gate={"pass": True, **NO_CHECK, "setting": "oracle-route", "given": True}, inputs_used=MAP_AND_POSE)
    return root


def _compare(capsys, *args):
    assert main(["compare", *map(str, args)]) == 0, capsys.readouterr().err
    return capsys.readouterr().out


def _without_purpose(doc):
    """The JSON with each row's and each table's purpose taken out (the one field B1 adds)."""
    for part in ("rows", "tables"):
        for x in doc[part]:
            assert x.pop("purpose") == "comparison"
    return doc


def test_a_comparison_only_folder_prints_byte_for_byte_as_before(tmp_path, capsys):
    """The text output of a folder of comparison runs is what dec0667 printed, byte for byte, but the false-arrival
    line naming its share (of all runs) and the one per declared arrival (clean round, W8); its JSON is what it
    printed with each row's and table's purpose added (comparison) and each row's ``false_arrival_per_declared``."""
    root = _golden_folder(tmp_path)
    assert _compare(capsys, "--runs", root) == (GOLDEN / "rows.txt").read_text()
    doc = json.loads(_compare(capsys, "--runs", root, "--json"))
    assert _without_purpose(doc) == json.loads((GOLDEN / "rows.json").read_text())


def _diagnostic_copy(root, method, ep, success, **kw):
    """A diagnostic run of ``method`` on ``ep`` with the same condition and identity as its comparison runs (the same
    config and caps; another run id), as an Isaac Sim run made on a clean checkout would leave it."""
    return _write(root, method, ep, success, tag="-diag", purpose="diagnostic", **kw)


def test_a_diagnostic_run_is_never_pooled_into_the_comparison_row_of_its_condition(tmp_path, capsys):
    """Control first: the comparison-only folder prints the golden. Then diagnostic runs of hm4 (U and K) and hm_rd,
    same condition, identity and caps, lie beside them: the comparison rows print exactly as before, and after them,
    under a heading that says so, the diagnostic rows with their own n and numbers; the JSON carries each row's
    purpose."""
    root = _golden_folder(tmp_path)
    golden = (GOLDEN / "rows.txt").read_text()
    assert _compare(capsys, "--runs", root) == golden
    for i in range(4):
        _diagnostic_copy(root, "hm4", f"e{i:02d}", False, gate=U_GATE, inputs_used=MAP_ONLY, usd=2.0)
        _diagnostic_copy(root, "hm4", f"e{i:02d}", True, setting="K", gate=K_GATE, inputs_used=MAP_AND_POSE)
    _diagnostic_copy(root, "hm_rd", "e00", True, gate=U_GATE, inputs_used=NEITHER)
    out = _compare(capsys, "--runs", root)
    assert out.startswith(golden), out                              # the comparison block: unchanged, every byte
    rest = out[len(golden):].splitlines()
    assert rest[0] == ("=== diagnostic runs: rows of their own, never part of a comparison and never pooled with the "
                       "comparison rows of their condition, setting and level (n=3 rows, 9 runs) ===")
    rows = [line for line in rest if not line.startswith((" ", "=="))]
    assert rows == ["hm4, U setting U L2 (diagnostic runs): n=4 episodes, 4 runs, 0 class D",
                    "hm_rd, U setting U L2 (diagnostic runs): n=1 episodes, 1 runs, 0 class D",
                    "hm4, U setting K L2 (diagnostic runs): n=4 episodes, 4 runs, 0 class D"]
    heads = [line for line in rest if line.startswith("== ")]
    assert [h.split(" (")[0] for h in heads] == ["== diagnostic runs, setting U", "== diagnostic runs, setting K"]
    block = rest[rest.index(rows[0]):rest.index(rows[1])]
    assert "  success        0.000 [" in block[1] and "  cost           2.0000 USD/run (n=4 runs with a known cost)" \
        in block
    assert "  inputs used    map yes, start pose no (as every run recorded it) (n=4 runs)" in block
    doc = json.loads(_compare(capsys, "--runs", root, "--json"))
    assert [(r["method"], r["setting"], r["purpose"], r["n_runs"]) for r in doc["rows"]][-3:] == [
        ("hm4", "U", "diagnostic", 4), ("hm_rd", "U", "diagnostic", 1), ("hm4", "K", "diagnostic", 4)]
    assert {r["purpose"] for r in doc["rows"][:-3]} == {"comparison"}
    assert [(t["purpose"], t["setting"], t["rows"]) for t in doc["tables"]][-2:] == [
        ("diagnostic", "U", 2), ("diagnostic", "K", 1)]
    comparison = [r for r in doc["rows"] if r["purpose"] == "comparison"]
    assert _without_purpose({"rows": comparison, "tables": []})["rows"] == \
        json.loads((GOLDEN / "rows.json").read_text())["rows"]          # the comparison rows' numbers: unchanged


def test_a_paired_comparison_pairs_a_conditions_comparison_runs_and_lists_its_diagnostic_runs(runs, capsys):
    """Control: hm4 against hm_rd pairs 12 episodes. With diagnostic runs of hm4 in the folder (one on e12, which hm_rd
    lacks, one on e00, which both have), the comparison still pairs hm4's 12 comparison runs with hm_rd's, never
    counts a diagnostic run in only_a or in a pair, and lists them, in the text and in the JSON (``other_purpose``).
    A condition of one purpose pairs as before: two diagnostic conditions pair."""
    out = _compare(capsys, "--runs", runs, "--a", "hm4/U", "--b", "hm_rd/U")
    assert "hm4, U - hm_rd, U: 12 paired episodes (12 paired runs); only a 0, only b 0" in out and "not paired" not in out
    _diagnostic_copy(runs, "hm4", "e12", True)
    _diagnostic_copy(runs, "hm4", "e00", False)
    out = _compare(capsys, "--runs", runs, "--a", "hm4/U", "--b", "hm_rd/U")
    assert "hm4, U - hm_rd, U: 12 paired episodes (12 paired runs); only a 0, only b 0, lost to class D 0" in out
    assert "success  mean difference +0.500 [" in out                  # the comparison runs' difference, unchanged
    assert ("not paired: 2 run(s) made for another purpose than comparison, beside the comparison runs of their "
            "condition (a paired comparison is of comparison runs; they are rows of their own in the tables): "
            "hm4-diag-e00 (hm4, U, diagnostic); hm4-diag-e12 (hm4, U, diagnostic)") in out, out
    doc = json.loads(_compare(capsys, "--runs", runs, "--a", "hm4/U", "--b", "hm_rd/U", "--json"))
    assert doc["n_paired_episodes"] == 12 and doc["only_a"] == 0
    assert doc["other_purpose"] == [{"run_id": f"hm4-diag-{ep}", "condition": "hm4, U", "purpose": "diagnostic"}
                                    for ep in ("e00", "e12")]
    for i in range(12):
        _diagnostic_copy(runs, "hm_lg", f"e{i:02d}", i < 6)
        _diagnostic_copy(runs, "hm_dg", f"e{i:02d}", i < 3)
    out = _compare(capsys, "--runs", runs, "--a", "hm_lg/U", "--b", "hm_dg/U")
    assert "hm_lg, U - hm_dg, U: 12 paired episodes (12 paired runs)" in out and "not paired" not in out


def test_pairing_itself_still_refuses_a_side_that_mixes_purposes_with_the_reason(runs):
    """The library rule stays strict (``check_record_row`` in ``pair_records``): a caller that hands pairing a side of
    comparison and diagnostic runs is refused, naming both; compare hands it one purpose per side. Control: the
    comparison runs alone pair."""
    from mapnav_runner.compare_cli import load_records
    from mapnav_eval.score import RowIdentityRefused, pair_records
    records, meta = load_records([runs])
    assert len(pair_records(records, ("hm4", "U"), ("hm_rd", "U"), meta)["pairs"]) == 12
    _diagnostic_copy(runs, "hm4", "e12", True)
    records, meta = load_records([runs])
    with pytest.raises(RowIdentityRefused) as exc:
        pair_records(records, ("hm4", "U"), ("hm_rd", "U"), meta)
    assert " ".join(str(exc.value).split()) == (
        "row hm4, U mixes runs made for 2 purposes: comparison in 12 run(s) (hm4-e00, hm4-e01, hm4-e02, ...); "
        "diagnostic in 1 run(s) (hm4-diag-e12); a row holds the runs of one purpose, and a diagnostic run is never part "
        "of a comparison")


def test_tabled_needs_the_scoring_metas_to_read_each_rows_purpose(runs):
    """``tabled`` without the metas would read every run as a comparison run and give a diagnostic row none of its own
    runs: the argument is required."""
    from mapnav_runner.compare_cli import load_records, tabled
    from mapnav_eval.score import row_summaries
    records, meta = load_records([runs])
    with pytest.raises(TypeError, match="meta"):
        tabled(row_summaries(records, meta), records)
    assert len(tabled(row_summaries(records, meta), records, meta=meta)) == 2


def test_a_folder_and_a_copy_of_it_are_refused_naming_both_paths(runs, tmp_path, capsys):
    """Control: one folder named twice is read once, and repeats (two run ids of one episode) count as two runs. A
    folder and a copy of it claim every run id twice: refused, naming both paths of a run and saying the bytes are the
    same, in the rows and in the paired comparison; never 24 runs a row."""
    import shutil
    doc = json.loads(_compare(capsys, "--runs", runs, "--runs", runs, "--json"))
    assert doc["n_records"] == 24 and {r["n_runs"] for r in doc["rows"]} == {12}
    copy = runs / "copy"                         # in the folder read, as a backup copy left in a results folder
    shutil.copytree(runs / "runs", copy)
    for extra in ([], ["--json"], ["--a", "hm4/U", "--b", "hm_rd/U"]):
        _refused(capsys, main(["compare", "--runs", str(runs), *extra]),
                 f"24 run id(s) claimed by two record files or more; one run is counted once: run_id 'hm4-e00' in 2 "
                 f"files, the same run given twice (their bytes are the same): "
                 f"{copy / 'hm4' / 'hm4-e00' / 'evaluation' / 'episode_record.json'}, "
                 f"{runs / 'runs' / 'hm4' / 'hm4-e00' / 'evaluation' / 'episode_record.json'}")
    _refused(capsys, main(["compare", "--runs", str(runs / "runs"), "--runs", str(copy)]),   # named apart: the same
             "24 run id(s) claimed by two record files or more")


def test_a_record_copied_and_edited_is_refused_as_two_records_of_one_run_id(runs, tmp_path, capsys):
    """A run folder copied, its record edited and the copy sealed again (so its manifest holds): two different records
    claim one run id, refused as such, naming both paths."""
    import shutil
    src = runs / "runs" / "hm4" / "hm4-e03"
    dst = tmp_path / "other" / "hm4-e03"           # tmp_path is the folder ``runs`` writes in: it reads the copy
    shutil.copytree(src, dst)
    path = dst / "evaluation" / "episode_record.json"
    path.write_text(path.read_text().replace('"success": true', '"success": false'))
    run_manifest.finalize(dst, "hm4-e03")
    assert run_manifest.verify(dst) is None              # the copy passes its own seal: only this rule stops it
    _refused(capsys, main(["compare", "--runs", str(runs)]),
             f"1 run id(s) claimed by two record files or more; one run is counted once: run_id 'hm4-e03' in 2 files, "
             f"two different records claim one run id (their bytes differ): {path}, "
             f"{src / 'evaluation' / 'episode_record.json'}")


def test_a_diagnostic_table_is_a_table_of_its_own_in_the_json(tmp_path, capsys):
    """One split, one table kind, one setting: the comparison rows and the diagnostic rows are still two tables in the
    JSON, each naming its purpose, never one table of both."""
    for i in range(3):
        _write(tmp_path, "hm4", f"e{i:02d}", True, gate=U_GATE)
        _diagnostic_copy(tmp_path, "hm4", f"e{i:02d}", False, gate=U_GATE)
    doc = json.loads(_compare(capsys, "--runs", tmp_path, "--json"))
    assert [(t["purpose"], t["split"], t["table"], t["setting"], t["rows"]) for t in doc["tables"]] == [
        ("comparison", None, "primary", "U", 1), ("diagnostic", None, "primary", "U", 1)]
    assert [(r["purpose"], r["n_runs"], r["success"]["k"]) for r in doc["rows"]] == [("comparison", 3, 3),
                                                                                    ("diagnostic", 3, 0)]


# ----- a file that is no record a row can hold, a purpose that is no purpose (round 1 fixes, T1 to T4) -------------
def _respoil(run, change):
    """The record of ``run`` changed by ``change(record)`` (which returns the new JSON) and the run sealed again, so
    only the rule under test can stop it."""
    path = run / "evaluation" / "episode_record.json"
    path.write_text(json.dumps(change(json.loads(path.read_text()))))
    run_manifest.finalize(run, run.name)
    assert run_manifest.verify(run) is None
    return path


def _with_ids(**ids):
    return lambda rec: {**rec, "ids": {**rec["ids"], **ids}}


def _without(key):
    return lambda rec: {**rec, "ids": {k: v for k, v in rec["ids"].items() if k != key}}


@pytest.mark.parametrize("change, why", [
    (lambda rec: {**rec, "ids": "oops"}, "not an episode record (no ids or outcome)"),
    (lambda rec: {k: v for k, v in rec.items() if k != "outcome"}, "not an episode record (no ids or outcome)"),
    (_without("run_id"), "its ids hold no run_id (a non-empty string, its run folder's name)"),
    (_with_ids(run_id=None), "its ids.run_id is null, not a run id"),
    (_with_ids(run_id=True), "its ids.run_id is true, not a run id"),
    (_with_ids(run_id=1), "its ids.run_id is 1, not a run id"),
    (_with_ids(run_id=""), 'its ids.run_id is "", not a run id')])
def test_a_file_that_is_no_record_a_row_can_hold_is_named_in_one_line(runs, capsys, change, why):
    """Control: the folder tables and pairs. A record whose ids is no object, that has no outcome, or whose run id is
    missing, null, true, 1 or empty, sealed again: both modes refuse in one line naming the file (exit 2), never a
    traceback and never a row (``record_refusal``, the check arrivals makes)."""
    assert main(["compare", "--runs", str(runs)]) == 0
    assert main(["compare", "--runs", str(runs), "--a", "hm4/U", "--b", "hm_rd/U"]) == 0
    capsys.readouterr()
    path = _respoil(runs / "runs" / "hm4" / "hm4-e03", change)
    for extra in ([], ["--a", "hm4/U", "--b", "hm_rd/U"]):
        code = main(["compare", "--runs", str(runs), *extra])
        err = capsys.readouterr().err
        assert code == 2 and err.startswith(f"refused: {path}: {why}") and err.count("\n") == 1, err


def test_null_run_ids_and_a_copy_of_their_folder_are_refused_not_tabled(tmp_path, capsys):
    """The reviewer's scenario through the command: twelve runs whose records' run ids are null made a row of 12 (and
    the folder with a copy of it a row of 24, exit 0). Control: with their run ids, one folder tables 12 runs and a
    copy beside it is refused as the same runs given twice. With null ids each is refused, naming a file."""
    import shutil
    root = tmp_path / "a"
    runs = [_write(root, "hm4", f"e{i:02d}", i < 9) for i in range(12)]
    doc = json.loads(_compare(capsys, "--runs", root, "--json"))
    assert [r["n_runs"] for r in doc["rows"]] == [12]
    shutil.copytree(root, tmp_path / "b")
    _refused(capsys, main(["compare", "--runs", str(root), "--runs", str(tmp_path / "b")]),
             "12 run id(s) claimed by two record files or more")
    shutil.rmtree(tmp_path / "b")
    paths = [_respoil(run, _with_ids(run_id=None)) for run in runs]
    shutil.copytree(root, tmp_path / "b")
    for given in ([root], [root, tmp_path / "b"]):
        code = main(["compare", *[x for d in given for x in ("--runs", str(d))]])
        err = capsys.readouterr().err
        assert code == 2 and err == f"refused: {paths[0]}: its ids.run_id is null, not a run id (a non-empty " \
            "string, its run folder's name): a record that names no run is never tabled or paired\n", err


@pytest.mark.parametrize("purpose", [["diagnostic"], "", False, 0, "paper"])
def test_a_scoring_meta_whose_purpose_is_no_purpose_is_refused_in_one_line(runs, capsys, purpose):
    """Control: a meta naming none reads as comparison (an older scorer's). A purpose that is there and is not one of
    ``run_config.PURPOSES`` (a list once crashed compare; "", false and 0 read as comparison) is refused in both
    modes, naming the run and the value."""
    meta = runs / "runs" / "hm4" / "hm4-e03" / "evaluation" / "episode_scoring.json"
    doc = json.loads(meta.read_text())
    del doc["params"]["purpose"]
    meta.write_text(json.dumps(doc))
    run_manifest.finalize(meta.parent.parent, "hm4-e03")
    assert main(["compare", "--runs", str(runs)]) == 0
    capsys.readouterr()
    doc["params"]["purpose"] = purpose
    meta.write_text(json.dumps(doc))
    run_manifest.finalize(meta.parent.parent, "hm4-e03")
    for extra in ([], ["--a", "hm4/U", "--b", "hm_rd/U"]):
        _refused(capsys, main(["compare", "--runs", str(runs), *extra]),
                 f"run 'hm4-e03': its scoring meta's params.purpose is {json.dumps(purpose)}, not one of "
                 "['comparison', 'diagnostic', 'real_robot']")


def test_a_side_of_comparison_and_real_robot_runs_pairs_its_comparison_runs(runs, capsys):
    """``one_purpose_per_side`` with the third purpose: real-robot runs of hm4 beside its comparison runs are taken out
    and listed, the comparison runs pair as before; a side of real-robot runs alone is one purpose and is left to
    pairing (whose like key refuses it against a comparison side)."""
    out = _compare(capsys, "--runs", runs, "--a", "hm4/U", "--b", "hm_rd/U")
    assert "hm4, U - hm_rd, U: 12 paired episodes (12 paired runs); only a 0, only b 0" in out and "not paired" not in out
    _write(runs, "hm4", "e12", True, tag="-robot", purpose="real_robot")
    _write(runs, "hm4", "e00", False, tag="-robot", purpose="real_robot")
    out = _compare(capsys, "--runs", runs, "--a", "hm4/U", "--b", "hm_rd/U")
    assert "hm4, U - hm_rd, U: 12 paired episodes (12 paired runs); only a 0, only b 0, lost to class D 0" in out
    assert ("not paired: 2 run(s) made for another purpose than comparison, beside the comparison runs of their "
            "condition (a paired comparison is of comparison runs; they are rows of their own in the tables): "
            "hm4-robot-e00 (hm4, U, real_robot); hm4-robot-e12 (hm4, U, real_robot)") in out, out


def test_a_record_with_no_scoring_meta_beside_it_is_named_by_compare_s_own_check(runs, capsys):
    """The meta index names a record beside a meta; one with none beside it (its meta lost) reaches no index, and
    compare's own first check (``load_records``) names it: a null run id, or ids that are no object, in one line."""
    run = runs / "runs" / "hm4" / "hm4-e03"
    (run / "evaluation" / "episode_scoring.json").unlink()
    run_manifest.finalize(run, run.name)
    for change, why in ((_with_ids(run_id=None), "its ids.run_id is null, not a run id"),
                        (lambda rec: {**rec, "ids": "oops"}, "not an episode record (no ids or outcome)")):
        path = _respoil(run, change)
        code = main(["compare", "--runs", str(runs)])
        err = capsys.readouterr().err
        assert code == 2 and err.startswith(f"refused: {path}: {why}") and err.count("\n") == 1, err


@pytest.mark.parametrize("meta, why", [
    ({"params": "x"}, "its scoring meta's params is \"x\", not an object"),
    ({"params": ["diagnostic"]}, "its scoring meta's params is [\"diagnostic\"], not an object"),
    (["diagnostic"], "its scoring meta is [\"diagnostic\"], not an object")])
def test_a_scoring_meta_or_params_that_is_no_object_is_refused_in_one_line(runs, capsys, meta, why):
    """Control: the folder tables. A scoring meta that is no object, or whose params is there and is no object, once
    crashed compare (AttributeError): refused in both modes, naming the run, exit 2."""
    assert main(["compare", "--runs", str(runs)]) == 0
    capsys.readouterr()
    path = runs / "runs" / "hm4" / "hm4-e03" / "evaluation" / "episode_scoring.json"
    path.write_text(json.dumps(meta))
    run_manifest.finalize(path.parent.parent, "hm4-e03")
    for extra in ([], ["--a", "hm4/U", "--b", "hm_rd/U"]):
        _refused(capsys, main(["compare", "--runs", str(runs), *extra]), f"run 'hm4-e03': {why}")
