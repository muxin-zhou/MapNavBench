"""``./mapnav arrivals`` (``mapnav_runner.arrivals``): every episode record under the run folders, of every schema, read
only: per record the declared arrival, the distance, the false arrival (recorded, or derived by mapnav_eval's one rule
for a record from before the scorer recorded it) and whether it can be paired today; per harness (a test area's records
apart, O24) the false-arrival rate with its n. On synthetic records (``mapnav-episode-2`` as the two real runs of
2026-10-20 left them, ``mapnav-episode-3`` as the area C pilot runs left them, and the current schema)."""
import copy
import json

from mapnav_eval import score
from mapnav_runner import arrivals, run_manifest
from mapnav_runner.__main__ import main


def _old(method, run_id, declared, d):
    """A mapnav-episode-2 record: no ids.repeat, ids.seed null, no outcome.false_arrival."""
    rec = score.new_record(method=method, episode_id="area_C-L2-dev-0029", area="C", body="point", run_id=run_id,
                           t_start="2026-10-20T19:19:45Z")
    rec["schema_version"] = "mapnav-episode-2"
    del rec["ids"]["repeat"], rec["outcome"]["false_arrival"]
    rec["outcome"].update(declared_arrival=declared, d_footprint_m=d)
    return rec


def _new(method, run_id, declared, d, repeat=0, seed=1325942684):
    rec = score.new_record(method=method, episode_id="area_C-L2-dev-0029", area="C", body="point", run_id=run_id,
                           seed=seed, repeat=repeat, t_start="2026-10-22T08:00:00Z")
    rec["outcome"].update(declared_arrival=declared, d_footprint_m=d,
                          false_arrival=score.false_arrival(declared, d, score.success_zones("area_C")["headline_m"]))
    rec["integrity"] = {"leak_scan": "clean", "leak_hits": {"count": 0, "files": []}, "pictures": None}
    return rec


def _write(root, rec, purpose=None, seal=True):
    """The record in its run folder (``<run>/evaluation/episode_record.json``), with its scoring meta when ``purpose``
    is given, the run folder finalized (``run_manifest``) unless ``seal`` is False."""
    path = root / rec["ids"]["method"] / rec["ids"]["run_id"] / "evaluation" / "episode_record.json"
    path.parent.mkdir(parents=True)
    path.write_text(json.dumps(rec))
    if purpose is not None:
        (path.parent / "episode_scoring.json").write_text(json.dumps({"params": {"purpose": purpose}}))
    if seal:
        run_manifest.finalize(path.parent.parent, rec["ids"]["run_id"])
    return path


def _runs(tmp_path):
    root = tmp_path / "runs"
    for rec in (_old("hm_rd", "rd-old", True, 15.971), _old("hm_lg", "lg-old", True, 11.557),
                _old("hm4", "h4-old", False, 55.255), _new("hm_rd", "rd-0", True, 2.0),
                _new("hm_rd", "rd-1", True, 7.5, repeat=1), _new("hm_rd", "rd-2", True, None, repeat=2),
                _new("hm_lg", "lg-0", False, 1.0, seed=None)):
        _write(root, rec)
    return root


def _snapshot(root):
    return {str(p): (p.stat().st_mtime_ns, p.read_bytes()) for p in sorted(root.rglob("*")) if p.is_file()}


def test_every_record_of_both_schemas_with_its_false_arrival_and_pairability(tmp_path, capsys):
    root = _runs(tmp_path)
    before = _snapshot(root)
    assert main(["arrivals", "--runs", str(root), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    rows = {r["run_id"]: r for r in out["records"]}
    assert set(rows) == {"rd-old", "lg-old", "h4-old", "rd-0", "rd-1", "rd-2", "lg-0"}
    old = rows["rd-old"]
    assert (old["declared_arrival"], old["d_footprint_m"], old["false_arrival"], old["false_arrival_source"]) == \
        (True, 15.971, True, "derived")
    assert (old["schema_version"], old["repeat"], old["date"], old["pairable"]) == \
        ("mapnav-episode-2", None, "2026-10-20", False)
    assert old["not_pairable_because"] == ("made before the seed and repeat were recorded (schema mapnav-episode-2): "
                                           "diagnostics only")
    assert (rows["h4-old"]["false_arrival"], rows["h4-old"]["false_arrival_source"]) == (False, "derived")
    assert [(rows[r]["false_arrival"], rows[r]["false_arrival_source"], rows[r]["pairable"]) for r in
            ("rd-0", "rd-1", "rd-2")] == [(False, "recorded", True), (True, "recorded", True),
                                          (None, "recorded", True)]
    assert rows["lg-0"]["not_pairable_because"] == "its seed is not recorded (null): diagnostics only"
    assert out["harnesses"] == {
        "hm4": {"records": 1, "declared_arrivals": 0, "false_arrivals": 0, "rate_n": 0, "false_arrival_rate": None},
        "hm_lg": {"records": 2, "declared_arrivals": 1, "false_arrivals": 1, "rate_n": 1, "false_arrival_rate": 1.0},
        "hm_rd": {"records": 4, "declared_arrivals": 4, "false_arrivals": 2, "rate_n": 3,
                  "false_arrival_rate": 0.6667}}
    assert _snapshot(root) == before                                  # read only: nothing written, nothing touched


def test_the_text_form_says_it_per_record_and_per_harness(tmp_path, capsys):
    root = _runs(tmp_path)
    assert main(["arrivals", "--runs", str(root)]) == 0
    text = capsys.readouterr().out.splitlines()
    assert text[0] == f"episode records under {root}: 7"
    line = next(x for x in text if "rd-old" in x)
    assert "declared_arrival True" in line and "d_footprint 15.97 m" in line and "false_arrival True (derived)" in line
    assert "not pairable: made before the seed and repeat were recorded (schema mapnav-episode-2)" in line
    assert "false_arrival None" not in text and any("rd-2" in x and "false_arrival - (recorded)" in x for x in text)
    assert ("hm_rd: 4 record(s), 4 declared arrival(s), 2 false arrival(s); false arrivals per declared arrival "
            "2/3 = 0.67 (n = 3 declared arrival(s) of known distance; ./mapnav compare's false arrival is a share of "
            "all runs)") in text                         # clean round, W8: each table names what it divides by


def test_the_derived_false_arrival_is_the_scorers_rule(tmp_path):
    """An older record's false arrival is derived by mapnav_eval's own rule at the one radius those records were scored
    at, 3 m (``DERIVED_AT_M``): exactly 3 m is no false arrival; a declared arrival of unknown distance is unknown."""
    assert arrivals.DERIVED_AT_M == 3.0
    for declared, d in ((True, 3.0), (True, 3.001), (True, None), (False, 99.0), (None, 9.0)):
        row = arrivals.record_row(tmp_path / "r.json", _old("hm4", "x", declared, d))
        assert row["false_arrival"] is score.false_arrival(declared, d, arrivals.DERIVED_AT_M)
        assert row["false_arrival_source"] == "derived"
    new = _new("hm4", "y", True, 9.0)
    new["outcome"]["false_arrival"] = False                 # a current record's recorded value is shown as recorded
    assert arrivals.record_row(tmp_path / "r.json", new)["false_arrival"] is False


def test_a_record_scored_before_the_success_zones_keeps_its_recorded_false_arrival(tmp_path):
    """A ``mapnav-episode-3`` record (as the area C pilot runs left them: the columns named by their outdoor radii, no
    zones) holds the scorer's own false arrival: shown as recorded, never derived again, and never pairable."""
    rec = _new("hm_rd", "pilot", True, 4.2)
    rec["schema_version"] = "mapnav-episode-3"
    outcome = rec["outcome"]
    outcome["success_footprint_5m"], outcome["success_footprint_10m"] = (outcome.pop("success_middle_zone"),
                                                                         outcome.pop("success_outer_zone"))
    del outcome["success_zones"]
    outcome["false_arrival"] = "as recorded"                 # whatever the record holds is what is shown
    row = arrivals.record_row(_write(tmp_path / "runs", rec), rec)
    assert (row["false_arrival"], row["false_arrival_source"], row["pairable"]) == ("as recorded", "recorded", False)
    assert row["not_pairable_because"] == ("schema mapnav-episode-3 is not the current mapnav-episode-6: "
                                           "diagnostics only")
    assert "mapnav-episode-3" not in arrivals.SCHEMAS_WITHOUT_FALSE_ARRIVAL
    assert score.SCHEMA_VERSION not in arrivals.SCHEMAS_WITHOUT_FALSE_ARRIVAL


def test_the_default_folder_is_the_profiles_runs_and_refusals_are_one_line(tmp_path, capsys):
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    assert main(["arrivals", "--machine", str(profile)]) == 2           # no runs folder yet
    err = capsys.readouterr().err
    assert err == f"refused: --runs {tmp_path / 'experiments' / 'runs'} is not a folder\n"
    _write(tmp_path / "experiments" / "runs", _new("hm4", "z", False, 4.0))
    assert main(["arrivals", "--machine", str(profile), "--json"]) == 0
    assert [r["run_id"] for r in json.loads(capsys.readouterr().out)["records"]] == ["z"]
    bad = _write(tmp_path / "bad", _new("hm4", "b", True, 1.0))
    bad.write_text("{not json")
    assert main(["arrivals", "--runs", str(tmp_path / "bad")]) == 2
    err = capsys.readouterr().err
    assert err.startswith(f"refused: {bad}: ") and err.count("\n") == 1
    shapeless = _write(tmp_path / "shapeless", _new("hm4", "s", True, 1.0))
    shapeless.write_text(json.dumps({"schema_version": "mapnav-episode-3"}))
    assert main(["arrivals", "--runs", str(tmp_path / "shapeless")]) == 2
    assert capsys.readouterr().err == f"refused: {shapeless}: not an episode record (no ids or outcome)\n"
    for ids in ("oops", ["run"], 7):                               # ids that is not an object: named, no traceback
        shapeless.write_text(json.dumps({"ids": ids, "outcome": {}}))
        assert main(["arrivals", "--runs", str(tmp_path / "shapeless")]) == 2
        assert capsys.readouterr().err == f"refused: {shapeless}: not an episode record (no ids or outcome)\n"
    shapeless.write_text(json.dumps({"ids": {"run_id": "s"}}))          # no outcome, and a copy claims its run id:
    twin = _write(tmp_path / "shapeless2", _new("hm4", "s", True, 1.0))  # what is no record is said first
    twin.write_text(shapeless.read_text())
    assert main(["arrivals", "--runs", str(tmp_path / "shapeless"), str(tmp_path / "shapeless2")]) == 2
    assert capsys.readouterr().err == f"refused: {shapeless}: not an episode record (no ids or outcome)\n"


def test_several_folders_are_read_together(tmp_path, capsys):
    a, b = tmp_path / "a", tmp_path / "b"
    _write(a, _new("hm4", "one", True, 9.0))
    _write(b, copy.deepcopy(_new("hm4", "two", True, 1.0)))
    assert main(["arrivals", "--runs", str(a), str(b), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["folders"] == [str(a), str(b)] and out["harnesses"]["hm4"]["false_arrival_rate"] == 0.5


def test_a_record_compare_refuses_is_never_called_pairable(tmp_path, capsys):
    """Beside pairability, arrivals applies compare's own refusals (compare_cli.load_records): the run folder against
    its finalized manifest and the record's integrity for its run's purpose. A comparison record with a leak hit, one
    whose run has no manifest, an open one or a file changed since, are not pairable, with compare's reason; a
    diagnostic record with a hit stays pairable (compare only warns about it)."""
    from mapnav_runner.compare_cli import load_records
    root = tmp_path / "runs"
    hits = {"leak_scan": "hits", "leak_hits": {"count": 1, "files": ["calls/0001/prompt.txt"]}, "pictures": None}
    incomplete = {"leak_scan": "incomplete", "leak_hits": None, "pictures": None}
    cases = {"ok": _write(root, _new("hm4", "ok", True, 1.0), purpose="comparison"),
             "hit": _write(root, {**_new("hm4", "hit", True, 1.0), "integrity": hits}, purpose="comparison"),
             "no_meta_hit": _write(root, {**_new("hm4", "no_meta_hit", True, 1.0), "integrity": hits}),
             "partial": _write(root, {**_new("hm4", "partial", True, 1.0), "integrity": incomplete}),
             "diag_hit": _write(root, {**_new("hm4", "diag_hit", True, 1.0), "integrity": hits},
                                purpose="diagnostic"),
             "unsealed": _write(root, _new("hm4", "unsealed", True, 1.0), seal=False),
             "open": _write(root, _new("hm4", "open", True, 1.0), seal=False),
             "changed": _write(root, _new("hm4", "changed", True, 1.0))}
    run_manifest.open_manifest(cases["open"].parent.parent, "open")
    (cases["changed"].parent / "late.txt").write_text("added after the run was finalized")
    assert main(["arrivals", "--runs", str(root), "--json"]) == 0
    rows = {r["run_id"]: r for r in json.loads(capsys.readouterr().out)["records"]}
    assert {r for r, row in rows.items() if row["pairable"]} == {"ok", "diag_hit"}
    why = {r: row["not_pairable_because"] for r, row in rows.items()}
    assert why["hit"].startswith("its leak scan found 1 hit(s) of truth") and why["no_meta_hit"] == why["hit"]
    assert why["partial"].startswith("its leak scan is incomplete")
    assert why["unsealed"].startswith("its run is not as it was finalized: ") and "no manifest.json" in why["unsealed"]
    assert "'open', not finalized" in why["open"] and "not listed ['evaluation/late.txt']" in why["changed"]
    for run_id, path in cases.items():           # compare takes exactly the records arrivals calls pairable
        try:
            load_records([path.parent.parent])
            taken = True
        except ValueError:
            taken = False
        assert taken is rows[run_id]["pairable"], run_id


def test_a_test_areas_arrivals_are_counted_apart_from_the_development_areas(tmp_path, capsys):
    """Owner decision O24: results report the development and the test areas apart; a test area's records (their
    episode id's split) are totalled under ``<harness> (test areas)``, never pooled with the development areas'."""
    root = tmp_path / "runs"
    for run_id, episode, declared, d in (("dev-0", "area_mlA-L2-dev-0001", True, 2.0),
                                         ("dev-1", "area_mlA-L2-dev-0002", True, 9.0),
                                         ("test-0", "area_mlI13-L2-test-0001", True, 0.5)):
        rec = _new("hm_rd", run_id, declared, d)
        rec["ids"]["episode_id"] = episode
        _write(root, rec)
    assert main(["arrivals", "--runs", str(root), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {r["run_id"]: r["split"] for r in out["records"]} == {"dev-0": "dev", "dev-1": "dev", "test-0": "test"}
    assert {k: (t["records"], t["false_arrivals"]) for k, t in out["harnesses"].items()} == {
        "hm_rd": (2, 1), "hm_rd (test areas)": (1, 0)}


def test_a_row_of_its_own_is_counted_apart_from_the_harness_s_main_row(tmp_path, capsys):
    """A record whose run is a row of its own (``ids.row_label``: here mip_nav's position tracked, P35, an ablation) is totalled
    under ``<harness> (<row label>)``, never pooled with the harness's main row, and its line names the label; a record without one
    is totalled and shown as before. Control: the same records with the label taken off pool in one total."""
    root = tmp_path / "runs"
    for run_id, label, declared, d in (("off-0", None, True, 2.0), ("off-1", None, True, 9.0),
                                       ("tracked-0", "ablation position=tracked", True, 0.5)):
        rec = _new("mip_nav", run_id, declared, d)
        rec["ids"]["row_label"] = label
        _write(root, rec)
    assert main(["arrivals", "--runs", str(root), "--json"]) == 0
    out = json.loads(capsys.readouterr().out)
    assert {r["run_id"]: r.get("row_label") for r in out["records"]} == {"off-0": None, "off-1": None,
                                                                         "tracked-0": "ablation position=tracked"}
    assert "row_label" not in [r for r in out["records"] if r["run_id"] == "off-0"][0]
    assert {k: (t["records"], t["false_arrivals"]) for k, t in out["harnesses"].items()} == {
        "mip_nav": (2, 1), "mip_nav (ablation position=tracked)": (1, 0)}
    plain = tmp_path / "plain"
    for run_id, declared, d in (("off-0", True, 2.0), ("off-1", True, 9.0), ("tracked-0", True, 0.5)):
        _write(plain, _new("mip_nav", run_id, declared, d))
    assert main(["arrivals", "--runs", str(plain), "--json"]) == 0
    assert {k: t["records"] for k, t in json.loads(capsys.readouterr().out)["harnesses"].items()} == {"mip_nav": 3}   # control


def test_the_odometry_line_alone_and_with_the_tracked_position_are_rows_of_their_own(tmp_path, capsys):
    """Round 3 T3: a run with odometry=line (label "ablation odometry=line") and one with it and position tracked (both labels, as
    ``episode.row_label`` joins them) are totalled apart from each other, from the tracked row and from the main row."""
    root = tmp_path / "runs"
    labels = {"off-0": None, "tracked-0": "ablation position=tracked", "line-0": "ablation odometry=line",
              "both-0": "ablation position=tracked, ablation odometry=line", "both-1": "ablation position=tracked, ablation odometry=line"}
    for run_id, label in labels.items():
        rec = _new("mip_nav", run_id, True, 2.0)
        rec["ids"]["row_label"] = label
        _write(root, rec)
    assert main(["arrivals", "--runs", str(root), "--json"]) == 0
    totals = {k: t["records"] for k, t in json.loads(capsys.readouterr().out)["harnesses"].items()}
    assert totals == {"mip_nav": 1, "mip_nav (ablation position=tracked)": 1, "mip_nav (ablation odometry=line)": 1,
                      "mip_nav (ablation position=tracked, ablation odometry=line)": 2}


def test_go_to_alone_and_with_the_tracked_position_or_the_odometry_line_are_rows_of_their_own(tmp_path, capsys):
    """Round 3 T5: a run with go_to=point (label "ablation go_to=point"), one with it and position tracked and one with it and the
    odometry line (the labels as ``episode.row_label`` joins them; test_go_to_run.py holds those) are totalled apart from each other,
    from the tracked and odometry rows and from the main row."""
    root = tmp_path / "runs"
    labels = {"off-0": None, "go-0": "ablation go_to=point", "go-1": "ablation go_to=point",
              "tracked-0": "ablation position=tracked", "tracked-go-0": "ablation position=tracked, ablation go_to=point",
              "line-0": "ablation odometry=line", "line-go-0": "ablation odometry=line, ablation go_to=point"}
    for run_id, label in labels.items():
        rec = _new("mip_nav", run_id, True, 2.0)
        rec["ids"]["row_label"] = label
        _write(root, rec)
    assert main(["arrivals", "--runs", str(root), "--json"]) == 0
    totals = {k: t["records"] for k, t in json.loads(capsys.readouterr().out)["harnesses"].items()}
    assert totals == {"mip_nav": 1, "mip_nav (ablation go_to=point)": 2, "mip_nav (ablation position=tracked)": 1,
                      "mip_nav (ablation position=tracked, ablation go_to=point)": 1, "mip_nav (ablation odometry=line)": 1,
                      "mip_nav (ablation odometry=line, ablation go_to=point)": 1}


def test_the_measured_arrival_alone_and_with_go_to_are_rows_of_their_own(tmp_path, capsys):
    """Round 3 T8: a run with arrival_mark=depth (label "ablation arrival_mark=depth") and one with it and go_to=point (the labels as
    ``episode.row_label`` joins them; test_arrival_mark_run.py holds those) are totalled apart from each other, from the go_to row
    and from the main row."""
    root = tmp_path / "runs"
    labels = {"off-0": None, "mark-0": "ablation arrival_mark=depth", "mark-1": "ablation arrival_mark=depth",
              "go-0": "ablation go_to=point", "go-mark-0": "ablation go_to=point, ablation arrival_mark=depth"}
    for run_id, label in labels.items():
        rec = _new("mip_nav", run_id, True, 2.0)
        rec["ids"]["row_label"] = label
        _write(root, rec)
    assert main(["arrivals", "--runs", str(root), "--json"]) == 0
    totals = {k: t["records"] for k, t in json.loads(capsys.readouterr().out)["harnesses"].items()}
    assert totals == {"mip_nav": 1, "mip_nav (ablation arrival_mark=depth)": 2, "mip_nav (ablation go_to=point)": 1,
                      "mip_nav (ablation go_to=point, ablation arrival_mark=depth)": 1}


def test_one_run_is_counted_once_a_copy_refused_naming_both_paths(tmp_path, capsys):
    """Round 1, B2, as compare keeps it (``compare_cli.duplicate_run_refusal``). Control: a folder named twice, or a
    folder and one inside it, is read once, and repeats (rd-0, rd-1, rd-2: three run ids of one episode) count as three
    records (a symbolic link to the folder is the folder). A folder and a copy of it claim every run id twice:
    refused, naming both paths and the same bytes. A record copied and edited: refused as two different records
    claiming one run id."""
    import shutil
    root = _runs(tmp_path)
    (tmp_path / "link").symlink_to(root)                           # the same folder under another name: read once
    for folders in ([root, root], [root, root / "hm_rd"], [root, tmp_path / "link"]):
        assert main(["arrivals", "--runs", *map(str, folders), "--json"]) == 0
        out = json.loads(capsys.readouterr().out)
        assert len(out["records"]) == 7 and out["harnesses"]["hm_rd"]["records"] == 4, folders
    shutil.copytree(root, tmp_path / "copy")
    assert main(["arrivals", "--runs", str(root), str(tmp_path / "copy")]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: 7 run id(s) claimed by two record files or more; one run is counted once: ")
    assert err.count("\n") == 1 and "the same run given twice (their bytes are the same)" in err
    rec = "hm4/h4-old/evaluation/episode_record.json"
    assert f"run_id 'h4-old' in 2 files, the same run given twice (their bytes are the same): " \
           f"{tmp_path / 'copy' / rec}, {root / rec}" in err, err
    shutil.rmtree(tmp_path / "copy")
    edited = _new("hm_rd", "rd-1", False, 7.5, repeat=1)            # rd-1 again, its declared arrival changed
    path = _write(tmp_path / "other", edited)
    assert main(["arrivals", "--runs", str(root), str(tmp_path / "other")]) == 2
    assert capsys.readouterr().err == (
        "refused: 1 run id(s) claimed by two record files or more; one run is counted once: run_id 'rd-1' in 2 files, "
        f"two different records claim one run id (their bytes differ): {path}, "
        f"{root / 'hm_rd' / 'rd-1' / 'evaluation' / 'episode_record.json'}\n")


# ----- no run id, no pooled purposes (round 1 fixes, T1 and T5) -----------------------------------------------------
GOLDEN = __import__("pathlib").Path(__file__).parent / "data" / "arrivals_golden"


def _golden_folder(tmp_path):
    """Records of the two schemas (``_runs``), comparison runs with a scoring meta (one with a leak hit), and a test
    area's. Its text and JSON output at base commit 8b22f09 are pinned in ``data/arrivals_golden`` (the folder
    written as ``<RUNS>``)."""
    root = _runs(tmp_path)
    hits = {"leak_scan": "hits", "leak_hits": {"count": 1, "files": ["calls/0001/prompt.txt"]}, "pictures": None}
    _write(root, _new("hm4", "h4-0", True, 0.5), purpose="comparison")
    _write(root, {**_new("hm4", "h4-hit", True, 9.0), "integrity": hits}, purpose="comparison")
    for run_id, episode, declared, d in (("t-0", "area_mlI13-L2-test-0001", True, 0.5),
                                         ("t-1", "area_mlI13-L2-test-0002", True, 8.0)):
        rec = _new("hm_rd", run_id, declared, d)
        rec["ids"]["episode_id"] = episode
        _write(root, rec, purpose="comparison")
    return root


def _arrivals(capsys, root, *extra):
    assert main(["arrivals", "--runs", str(root), *extra]) == 0, capsys.readouterr().err
    return capsys.readouterr().out.replace(str(root), "<RUNS>")


def test_a_folder_of_comparison_runs_prints_as_before(tmp_path, capsys):
    """The text of a folder of comparison runs (records without a scoring meta read as comparison) is what 8b22f09
    printed, byte for byte, but each total's false arrivals named per declared arrival (clean round, W8); its JSON is
    what it printed with each record's ``purpose`` added."""
    root = _golden_folder(tmp_path)
    assert _arrivals(capsys, root) == (GOLDEN / "arrivals.txt").read_text()
    doc = json.loads(_arrivals(capsys, root, "--json"))
    assert {r.pop("purpose") for r in doc["records"]} == {"comparison"}
    assert doc == json.loads((GOLDEN / "arrivals.json").read_text())


def test_a_harness_rate_holds_the_runs_of_one_purpose(tmp_path, capsys):
    """Control: the comparison folder prints the golden. Diagnostic runs of hm4 and hm_rd beside them (one in a test
    area) are totalled apart, after every comparison total, their record lines naming the purpose; the comparison
    totals do not move."""
    root = _golden_folder(tmp_path)
    golden = (GOLDEN / "arrivals.txt").read_text()
    assert _arrivals(capsys, root) == golden
    _write(root, _new("hm4", "h4-diag", True, 30.0), purpose="diagnostic")
    _write(root, _new("hm4", "h4-diag2", True, 0.1), purpose="diagnostic")
    test = _new("hm_rd", "t-diag", True, 40.0)
    test["ids"]["episode_id"] = "area_mlI13-L2-test-0003"
    _write(root, test, purpose="diagnostic")
    text = _arrivals(capsys, root).splitlines()
    totals = [line for line in text if ": " in line and " record(s), " in line]
    assert totals == [line for line in golden.splitlines() if " record(s), " in line] + [
        "hm4 (diagnostic runs): 2 record(s), 2 declared arrival(s), 1 false arrival(s); false arrivals per declared "
        "arrival 1/2 = 0.50 (n = 2 declared arrival(s) of known distance; ./mapnav compare's false arrival is a share "
        "of all runs)",
        "hm_rd (test areas, diagnostic runs): 1 record(s), 1 declared arrival(s), 1 false arrival(s); false arrivals "
        "per declared arrival 1/1 = 1.00 (n = 1 declared arrival(s) of known distance; ./mapnav compare's false "
        "arrival is a share of all runs)"]
    assert next(x for x in text if "h4-diag2" in x).endswith("  pairable  diagnostic run")
    doc = json.loads(_arrivals(capsys, root, "--json"))
    assert {r["run_id"]: r["purpose"] for r in doc["records"] if r["purpose"] != "comparison"} == {
        "h4-diag": "diagnostic", "h4-diag2": "diagnostic", "t-diag": "diagnostic"}
    assert list(doc["harnesses"])[-2:] == ["hm4 (diagnostic runs)", "hm_rd (test areas, diagnostic runs)"]


def test_a_record_without_a_run_id_or_with_an_unknown_purpose_is_refused_naming_it(tmp_path, capsys):
    """Control: the folder reads. A record whose run id is null, missing, true or empty, and one whose scoring meta
    names a purpose that is not a known one, are refused in one line naming the file (``collect``)."""
    root = tmp_path / "runs"
    path = _write(root, _new("hm4", "a", True, 1.0), purpose="comparison")
    assert main(["arrivals", "--runs", str(root)]) == 0
    capsys.readouterr()
    rec = json.loads(path.read_text())
    for value, why in ((None, "its ids.run_id is null, not a run id"), (True, "its ids.run_id is true, not a run id"),
                       ("", 'its ids.run_id is "", not a run id'), ("missing", "its ids hold no run_id")):
        ids = {k: v for k, v in rec["ids"].items() if k != "run_id"}
        path.write_text(json.dumps({**rec, "ids": ids if value == "missing" else {**ids, "run_id": value}}))
        assert main(["arrivals", "--runs", str(root)]) == 2
        err = capsys.readouterr().err
        assert err.startswith(f"refused: {path}: {why}") and err.count("\n") == 1, err
    path.write_text(json.dumps(rec))
    (path.parent / "episode_scoring.json").write_text(json.dumps({"params": {"purpose": ["diagnostic"]}}))
    assert main(["arrivals", "--runs", str(root)]) == 2
    assert capsys.readouterr().err == (f"refused: {path}: run 'a': its scoring meta's params.purpose is "
                                       "[\"diagnostic\"], not one of ['comparison', 'diagnostic', 'real_robot']; a run "
                                       "of an unknown purpose is never tabled or paired\n")


def test_a_scoring_meta_or_params_that_is_no_object_is_refused_naming_the_record(tmp_path, capsys):
    """Control: a meta naming a purpose reads. A meta whose params is there and is no object once crashed arrivals
    (AttributeError): refused in one line naming the record and the run; a meta that is no JSON object is refused by
    the reader, naming the meta file."""
    root = tmp_path / "runs"
    path = _write(root, _new("hm4", "a", True, 1.0), purpose="diagnostic")
    assert main(["arrivals", "--runs", str(root)]) == 0
    capsys.readouterr()
    meta = path.parent / "episode_scoring.json"
    for params, words in (("x", '"x"'), (["diagnostic"], '["diagnostic"]')):
        meta.write_text(json.dumps({"params": params}))
        assert main(["arrivals", "--runs", str(root)]) == 2
        assert capsys.readouterr().err == (f"refused: {path}: run 'a': its scoring meta's params is {words}, not an "
                                           "object; a run whose meta cannot be read is never tabled or paired\n")
    meta.write_text(json.dumps(["diagnostic"]))
    assert main(["arrivals", "--runs", str(root)]) == 2
    assert capsys.readouterr().err == f"refused: {meta}: not a JSON object\n"
