"""``./mapnav ladder`` through the entry point on the synthetic MapLadder area mlT (``mapladder_fixture``: its rows at
every level, its pinned maps) with mip_nav's own contract and a fake run executor (no simulator, no model): the plan
(the rungs in their order, the no-map rung's option on its row, the success rule, the caps, the machine, each map's
provenance, the estimate and its worst case) and its refusals (a harness with no blank map or no map at all, a
comparison purpose, a flag the ladder owns, rows or runs that differ beyond their map and its parse, a map the parse
cache lacks); the run (each rung once and its
log, a rung the system ended or an interrupted one stopping the ladder with what its folder holds and run again by the
same command, a provider's failure re-run once with --rerun-of, the method's own failure kept as a sample, a rejected
start or a map not as pinned stopping it, the money stop only with a limit, a busy GPU, a refused run, resume,
another plan's log); the code (a paid ladder on a checkout that is not clean, a checkout that changes between rungs or
under a run, a run with local changes, a run of another commit, a log of another commit, the real checkout_code on a
scratch repository); the machine (a run on another simulator, CLI or model snapshot, a log of another machine); a run
of another config, the cost stop on an unknown cost, an attempt a killed ladder left running (read again from its
folder and against the checkout as it is then, never while its run holds the GPU lock), an interrupted re-run, the
log's lock, a log of another row."""
import fcntl
import dataclasses
import itertools
import json
from pathlib import Path
import subprocess

import pytest

import mapladder_fixture as F
from mapnav_eval import score
from mapnav_eval.episode_end import failure_record
from mapnav_eval.run_config import COMPARISON_CAPS, WALK_CAP_RULE, table_caps
from mapnav_runner import areas, designs, episode, gpu, ladder, run_manifest, sweep, truth
from mapnav_runner.__main__ import build_parser, main
from mapnav_toolkit import map_parse
from mapnav_toolkit.testing.fixtures import AREA_C_TOPOLOGY
from mapnav_toolkit.testing.parses import cache_holding

from runner_support import ROOT

ROUTE = "area_mlT-dev-0003"
RUN = ["--setting", "U", "--mode", "full", "--purpose", "diagnostic"]
ORDER = ["none/r0", "L0/r0", "L1/r0", "L2/r0", "L3/r0", "L4/r0"]
COMMIT = "a" * 40            # the checkout's commit the tests' ladders run (ladder.checkout_code, faked)
STAGE, CLI_VERSION, SNAPSHOT = "5" * 64, "2.1.312", "claude-opus-5-5"    # what the tests' runs ran on


@pytest.fixture
def area(tmp_path, monkeypatch):
    """(machine, its profile file): the area mlT prepared and drawn into the profile's stores, each level's map with a
    parse in a parse cache of the test's own (mip_nav reads one, owner decision O70), the profile's GPU lock in the
    test's folder; run names counted."""
    m, archive = F.install(tmp_path, monkeypatch)
    F.drop_in("mlT", m, archive)
    maps = {map_parse.sha256_of(p): p for p in m.area_store.rglob("map.png")}
    assert len(maps) == len(F.LEVELS)
    for path in maps.values():
        cache_holding(tmp_path / "parses", path, ROOT / AREA_C_TOPOLOGY)
    monkeypatch.setattr(map_parse, "CACHE", tmp_path / "parses")
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(m.experiments), "area_store": str(m.area_store),
                                   "sealed_area_store": str(m.sealed_area_store),
                                   "gpu_lock": str(tmp_path / "gpu.lock")}))
    count = itertools.count(1)
    monkeypatch.setattr(episode, "default_run_name", lambda e, k=0: f"{e}-r{k}-t{next(count):03d}")
    monkeypatch.setattr(ladder, "checkout_code", lambda: {"commit": COMMIT, "unclean": None})
    yield m, profile
    for store in (m.area_store, m.sealed_area_store):
        if store.exists():
            areas.unseal(store)


def pinned(level: str) -> str:
    return areas.read_manifest("mlT")["files"][f"maps/{level}/map.png"]["sha256"]


def planned_parse(level: str) -> dict:
    """The parse of a level's map, as a rung's plan names it and as a run's report.json holds it
    (``map_parse.json``)."""
    found = map_parse.cached(pinned(level))
    return {"key_id": found.key.id, "topology_sha256": found.topology_sha256}


class FakeRuns:
    """The run executor of the tests: writes what a run leaves (config.json, report.json with its input map's sha256,
    its code, its checkout's state and what it ran on, the scored record, the finalized manifest) and returns the exit
    status, refusing (2) a --rerun-of folder another run's config.json names already, as the runner does
    (``reruns.superseded``); ``plan(argv, n)`` names the n-th run's outcome: 0 (a scored record), "class_c" (the
    method's own failure, scored), "lost" (SIMULATOR_FAILED: the runner killed its hung server; no record), "no_record"
    (COMPLETED without a scored record), "unsealed" (a scored record, the folder's manifest left open), "rejected"
    (PLACEMENT_REJECTED), "other_map" (a scored record, its input map not the pinned one), "other_parse" (a scored
    record, the parse it read not its rung's), "parse_in_no_map" (a scored record, a parse read in the no-map rung),
    "other_commit" (a scored
    record, run by another commit), "other_config" (a scored record, run under another config), "dirty_worktree" /
    "dirty_method" (a scored record, its checkout not clean / changed files under its method's code), "other_stage" /
    "other_cli" / "other_snapshot" (a scored record, on another stage / CLI version / model snapshot), "provider"
    (PROVIDER_FAILED with a finalized, scored class-D record), "unknown_cost" (a scored record whose cost nothing
    tells), "crash" (the folder of a ladder killed during its run: no report.json, the manifest open; the executor
    raises), "crash_after" (a ladder killed once its run had ended: a scored record; the executor raises),
    "crash_before" (a ladder killed before its run made a folder), an exit status 2 or 75, "interrupt" (Ctrl-C
    before the run made a folder) or "interrupt_run" (Ctrl-C during the run: its report.json, which the runner writes
    without method_result, and the method's result.json with its usage). ``config``, when given, is the
    config_sha256 its report.json names (the runner's; none by default); ``caps`` the fixed caps and walk cap rule
    its RunSpec records (report.json's ``config``; default the cap table's)."""

    def __init__(self, experiments: Path, usd=0.5, plan=None, config=None, caps=(COMPARISON_CAPS, WALK_CAP_RULE)):
        self.experiments, self.usd, self.calls, self.config = experiments, usd, [], config
        self.plan = plan or (lambda argv, n: 0)
        self.caps = caps

    def __call__(self, argv):
        self.calls.append(argv)
        get = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
        outcome = self.plan(argv, len(self.calls))
        if outcome == "interrupt":
            raise KeyboardInterrupt
        if outcome in (2, 75):
            return outcome
        if outcome == "crash_before":
            raise RuntimeError("the ladder's process was killed")
        runs, rerun_of = self.experiments / "runs" / get["--harness"], get.get("--rerun-of")
        if rerun_of and any((json.loads(c.read_text()).get("rerun_of") or {}).get("run_folder") == rerun_of
                            for c in runs.glob("*/config.json")):
            return 2                                   # re-run already: the runner refuses before any run folder
        level = get["--episode"].split("-")[1]
        run_dir = runs / get["--name"]
        (run_dir / "evaluation").mkdir(parents=True)
        (run_dir / "config.json").write_text(json.dumps({"rerun_of": {"run_folder": rerun_of}} if rerun_of else {}))
        if outcome == "crash":
            run_manifest.open_manifest(run_dir, get["--name"])
            raise RuntimeError("the ladder's process was killed")
        if outcome == "interrupt_run":
            (run_dir / "method").mkdir()
            (run_dir / "method" / "result.json").write_text(json.dumps({"usage": {"calls": 2, "cost_usd": 0.75}}))
            (run_dir / "report.json").write_text(json.dumps({"status": "started", "config": {"mode": "full"},
                                                             "method_command": ["x"]}))
            run_manifest.finalize(run_dir, get["--name"])
            raise KeyboardInterrupt
        status = {0: "COMPLETED", "crash_after": "COMPLETED", "class_c": "METHOD_FAILED", "lost": "SIMULATOR_FAILED",
                  "no_record": "COMPLETED",
                  "unsealed": "COMPLETED", "rejected": "PLACEMENT_REJECTED", "other_map": "COMPLETED",
                  "other_parse": "COMPLETED", "parse_in_no_map": "COMPLETED",
                  "other_commit": "COMPLETED", "other_config": "COMPLETED", "dirty_worktree": "COMPLETED",
                  "dirty_method": "COMPLETED", "other_stage": "COMPLETED", "other_cli": "COMPLETED",
                  "other_snapshot": "COMPLETED", "provider": "PROVIDER_FAILED", "unknown_cost": "COMPLETED"}[outcome]
        dirty = outcome == "dirty_worktree"
        report = {"status": status, "wall_s": 100.0, "method_command": ["x"],
                  "config": {"mode": "full", "caps": dict(self.caps[0]), "walk_cap_rule": self.caps[1],
                             "executable_versions": {
                                 "navigator": {"version": "9.9.9" if outcome == "other_cli" else CLI_VERSION}}},
                  "method_exit_status": 0 if outcome in (0, "crash_after", "unknown_cost") else 1,
                  "method_result": {} if outcome == "unknown_cost" else {"usage": {"calls": 1, "cost_usd": self.usd}},
                  "inputs_sha256": {"map": "0" * 64 if outcome == "other_map" else pinned(level)},
                  "method_source": {"commit": "b" * 40 if outcome == "other_commit" else COMMIT,
                                    "dirty_files": 2 if outcome == "dirty_method" else 0},
                  "worktree": {"clean": not dirty, "changed": [" M x.py"] if dirty else [], "n_changed": int(dirty),
                               "error": None},
                  "loaded_identity": {"stage_sha256": "6" * 64 if outcome == "other_stage" else STAGE,
                                      "policy_sha256": None},
                  "backend": {"backend": "kinematic"},
                  "models": {"navigator": {"snapshots": ["claude-opus-5-6" if outcome == "other_snapshot"
                                                         else SNAPSHOT]}}}
        shows_the_map = "map_condition=blank" not in argv
        if outcome == "parse_in_no_map" or shows_the_map:
            report["method_map_parse"] = {**planned_parse(level), "model_called": False}
        if outcome == "other_parse":
            report["method_map_parse"]["key_id"] = "0" * 64
        if self.config is not None:
            report["config_sha256"] = self.config
        if outcome == "other_config":
            report["config_sha256"] = "9" * 64
        if outcome == "lost":                            # the truth dump found its server hung, and killed it
            report["truth_dump"] = {"server_killed": True, "error": {"type": "Timeout",
                                                                     "message": "no truth dump in 120 s"}}
            (run_dir / "evaluation" / "harness").mkdir()
            (run_dir / "evaluation" / "harness" / "server_0001.log").write_text(
                "isaac started\n[sim] RuntimeError: the physics step hung\nshutting down\n")
        if outcome == "provider":
            report["provider_failure"] = {"kind": "provider_outage", "message": "HTTP 529",
                                          "provider": {"api_error_status": 529, "api_error": "overloaded_error",
                                                       "api_error_origin": "provider"}}
        (run_dir / "report.json").write_text(json.dumps(report))
        if outcome in (0, "crash_after", "class_c", "other_map", "other_parse", "parse_in_no_map", "unsealed",
                       "other_commit", "other_config",
                       "dirty_worktree", "dirty_method", "other_stage", "other_cli", "other_snapshot", "provider",
                       "unknown_cost"):
            rec = score.new_record(method=get["--harness"], episode_id=get["--episode"], run_id=get["--name"], seed=0,
                                   setting="U", map_level=level, episode_set_key="es-" + "7" * 16, area="mlT",
                                   body="point", identity={"config_sha256": "c" * 64})
            rec["cost"]["usd_list_equiv"] = None if outcome == "unknown_cost" else self.usd
            if outcome == "class_c":
                rec["failure_class"], rec["failure"] = failure_record("MethodFailed", message="no result.json")
            if outcome == "provider":                    # traced by its call's invocation.json, as the runner's
                trace = run_dir / "invocation.json"
                trace.write_text("{}")
                rec["failure_class"], rec["failure"] = failure_record("ProviderUnavailable", message="HTTP 529",
                                                                      trace_file=trace)
            (run_dir / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
        if outcome == "unsealed":
            run_manifest.open_manifest(run_dir, get["--name"])
        else:
            run_manifest.finalize(run_dir, get["--name"])
        if outcome == "crash_after":
            raise RuntimeError("the ladder's process was killed")
        return 0 if outcome in (0, "unknown_cost") else 1


@pytest.fixture
def fake(area, monkeypatch):
    m, _ = area
    runs = FakeRuns(m.experiments)
    monkeypatch.setattr(sweep, "subprocess_executor", runs)
    return runs


def _plan(profile, *extra, harness="mip_nav", run=RUN):
    return main(["ladder", "plan", "--harness", harness, "--route", ROUTE, "--machine", str(profile), *run, *extra])


def _ladder(profile, *extra, usd="20", paid=True, run=RUN):
    """``ladder run``; ``paid``: with --allow-model-calls and, unless ``usd`` is None, --max-total-usd ``usd``."""
    argv = ["ladder", "run", "--harness", "mip_nav", "--route", ROUTE, "--machine", str(profile), *run]
    if paid:
        argv += ["--allow-model-calls"] + ([] if usd is None else ["--max-total-usd", usd])
    return main(argv + list(extra))


def _log(m) -> dict:
    return json.loads((m.experiments / "ladders" / "mip_nav" / f"{ROUTE}-U.json").read_text())


def _refused(capsys, code, words, status=2):
    assert code == status
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and words in err and err.count("\n") == 1, err


# ----- the plan -------------------------------------------------------------------------------------------------------
def test_the_plan_lists_the_rungs_in_order_and_only_the_map_changes(area, capsys):
    """Six rungs, the no-map one first (the route's L1 row with mip_nav's blank map option), then L0 to L4; every rung
    resolves to the same run but for its episode and that option: one config for the map rungs, the cap table's caps
    (the walk cap of the route's frozen length), the success radius its area's headline zone; each map the manifest's
    pin; nothing written."""
    m, profile = area
    assert _plan(profile, "--json") == 0
    doc = json.loads(capsys.readouterr().out)
    plan = doc["plan"]
    assert [r["key"] for r in plan["runs"]] == ORDER and plan["rungs"] == ["none", "L0", "L1", "L2", "L3", "L4"]
    assert plan["episodes"] == {"none": "area_mlT-L1-dev-0003", **{L: f"area_mlT-{L}-dev-0003" for L in F.LEVELS}}
    assert plan["commands"]["none"][-2:] == ["--option", "map_condition=blank"]
    assert all("map_condition=blank" not in plan["commands"][L] for L in F.LEVELS)
    assert plan["blank_map_option"] == ["map_condition", "blank"] and plan["blank_map"]["level"] == "L1"
    configs = plan["configs"]
    assert len({configs[L] for L in F.LEVELS}) == 1 and configs["none"] != configs["L1"]
    row = truth.episode("area_mlT-L2-dev-0003")
    assert plan["caps"] == table_caps(row["ref_length_m"])                          # the cap table's
    assert plan["success_radius_m"] == plan["success_zones"]["headline_m"] == 3.0
    assert {L: plan["maps"][L]["sha256"] for L in F.LEVELS} == {L: pinned(L) for L in F.LEVELS}
    assert plan["dataset"]["version"] == F.VERSION and plan["dataset"]["hub_tag"] == F.HUB_TAG
    assert plan["paid"] is True and doc["estimate"]["earlier"]["n"] == 0
    assert doc["log"].endswith(f"ladders/mip_nav/{ROUTE}-U.json") and not (m.experiments / "ladders").exists()
    assert _plan(profile) == 0
    text = capsys.readouterr().out
    assert "6 rung(s) x 1 repeat(s) = 6 runs, mode full, PAID" in text
    assert (f"none  area_mlT-L1-dev-0003: an all-white picture the size of maps/L1/map.png sha256 "
            f"{pinned('L1')[:16]}") in text and "; the model is never shown that map (map_condition=blank)" in text
    assert "success: a declared arrival within 3.0 m of the goal's footprint (the headline zone; the method is told " \
           "3.0 m); zones" in text
    assert "start check: not applicable: its localizations are optional and recorded" in text    # localize on (fw-19)


def test_between_the_rungs_the_map_changes_and_for_a_harness_that_reads_one_its_parse(area, capsys):
    """Owner decision O70: each map rung reads its own map's parse, the no-map rung none; the run check passes mip_nav's
    six rungs (the test before this one) and the parse is no difference in it: its RunSpecs and configs name none. The
    plan prints each, and a harness that reads none has none."""
    _, profile = area
    assert _plan(profile, "--json") == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert plan["parses"] == {"none": None, **{L: planned_parse(L) for L in F.LEVELS}}
    assert len({plan["parses"][L]["key_id"] for L in F.LEVELS}) == 5
    assert _plan(profile) == 0
    text = capsys.readouterr().out
    for level in F.LEVELS:
        assert f"its parse {planned_parse(level)['key_id'][:16]}, topology.json sha256 " in text
    none_line = next(line for line in text.splitlines() if line.startswith("  none "))
    assert "its parse" not in none_line


def test_the_oracle_row_s_ladder_is_the_same_six_rungs_in_a_log_of_its_own(area, capsys):
    """mip_nav's labelled oracle row (docs/DECISIONS.md O75): the six rungs, the no-map one on its L1 row with the blank
    map option, each map rung's parse, its start given, nothing written and nothing paid but the plan's label; its log
    apart from setting U's. A run that withholds the map is no rung (the ladder chooses map_condition itself)."""
    m, profile = area
    run = ["--setting", "oracle-pose", "--mode", "full", "--purpose", "diagnostic"]
    assert _plan(profile, "--json", run=run) == 0
    doc = json.loads(capsys.readouterr().out)
    plan = doc["plan"]
    assert [r["key"] for r in plan["runs"]] == ORDER and plan["setting"] == "oracle-pose"
    assert plan["episodes"] == {"none": "area_mlT-L1-dev-0003", **{L: f"area_mlT-{L}-dev-0003" for L in F.LEVELS}}
    assert plan["commands"]["none"][-2:] == ["--option", "map_condition=blank"]
    assert plan["parses"] == {"none": None, **{L: planned_parse(L) for L in F.LEVELS}}
    assert plan["start_check"] == "given: setting oracle-pose gives the start on the map"
    assert doc["log"].endswith(f"ladders/mip_nav/{ROUTE}-oracle-pose.json") and not (m.experiments / "ladders").exists()


def test_a_placement_ladder_starts_no_method_and_names_no_parse(area, capsys):
    _, profile = area
    assert _plan(profile, "--json", run=["--setting", "U", "--mode", "placement", "--purpose", "diagnostic"]) == 0
    assert set(json.loads(capsys.readouterr().out)["plan"]["parses"].values()) == {None}


def test_the_no_map_rung_reads_no_map_so_it_takes_no_map_reader(area, capsys):
    """W7 (F8): a ladder whose runs choose the drawn reader (--option map_reader=drawn): the map rungs keep it, the
    no-map rung (a blank map sends no reading, which the harness would refuse with that reader) runs without it, and
    that is no difference between the rungs."""
    _, profile = area
    run = ["--setting", "U", "--mode", "placement", "--purpose", "diagnostic", "--option", "map_reader=drawn"]
    assert _plan(profile, "--json", run=run) == 0
    plan = json.loads(capsys.readouterr().out)["plan"]
    assert "map_reader=drawn" not in plan["commands"]["none"] and plan["commands"]["none"][-2:] == [
        "--option", "map_condition=blank"]
    assert all(plan["commands"][L][plan["commands"][L].index("map_reader=drawn") - 1] == "--option" for L in F.LEVELS)


def test_a_map_the_parse_cache_lacks_is_refused_before_anything_starts(area, capsys, monkeypatch, tmp_path):
    """A trip never parses, so the ladder would stop at that rung with the rungs before it paid: the plan refuses it.
    Only the map rungs ask: a ladder of the no-map rung alone needs no parse, and an entry that does not hold what its
    key promises is refused too."""
    _, profile = area
    missing = map_parse.ParseKey.of(pinned("L3")).id
    (tmp_path / "parses" / missing / map_parse.TOPOLOGY).unlink()
    assert _plan(profile, "--rungs", "none,L0") == 0
    capsys.readouterr()
    _refused(capsys, _plan(profile), "rung L3: the parse cache's")
    (tmp_path / "parses" / missing / map_parse.ENTRY).unlink()
    (tmp_path / "parses" / missing).rmdir()
    _refused(capsys, _plan(profile),
             "rung L3: mip_nav reads a parse of its map, and the method's parse cache holds none")


def test_a_harness_that_reads_none_is_planned_with_none():
    """``rung_parse`` asks the harness's contract: nothing in the cache is read for a harness that reads no parse, and
    an unknown map is no refusal for it."""
    assert ladder.rung_parse(designs.get("oracle_route"), {}, "0" * 64, "L2") is None
    assert ladder.rung_parse(designs.get("mip_nav"), {"map_condition": "blank"}, "0" * 64, "none") is None
    with pytest.raises(ValueError, match="holds none of that map"):
        ladder.rung_parse(designs.get("mip_nav"), {}, "0" * 64, "L2")


def test_area_mlc_s_maps_each_have_their_parse_in_the_committed_cache():
    """Owner decision O70: "we already have the area C's topological map for both L0-L4 ladder": each level's pinned map
    of the area route C-3 runs on, by the manifest's pins, with no stand-in."""
    from mapnav_runner import designs
    pins = json.loads((ROOT / "data" / "mapladder" / "area_mlC.json").read_text())["files"]
    parses = {level: ladder.rung_parse(designs.get("mip_nav"), {}, pins[f"maps/{level}/map.png"]["sha256"], level)
              for level in F.LEVELS}
    assert len({p["key_id"] for p in parses.values()}) == len({p["topology_sha256"] for p in parses.values()}) == 5


def test_the_plan_names_its_machine_and_where_its_estimate_comes_from(area, capsys):
    """The plan names the machine profile it read and the experiments folder its runs go into; its estimate is the
    mean of the harness's earlier full runs of the rungs' configs found in that folder (a run of another config is
    left out, and counted), and a paid plan's worst case is every run at the cap table's cost cap (a free plan has
    none)."""
    m, profile = area
    assert _plan(profile, "--json") == 0
    doc = json.loads(capsys.readouterr().out)
    machine, cap = doc["plan"]["machine"], doc["plan"]["caps"]["max_cost_usd"]
    assert machine["profile"] == str(profile.resolve()) and machine["experiments"] == str(m.experiments.resolve())
    assert machine["stage"] is None and doc["estimate"]["worst_case_usd"] == 6 * cap
    assert _plan(profile) == 0
    text = capsys.readouterr().out
    found = f"full run(s) of mip_nav under the rungs' configs found in {m.experiments / 'runs' / 'mip_nav'}"
    assert (f"  machine: profile {profile.resolve()}; experiments folder {m.experiments.resolve()}; the area's Isaac "
            "stage none named") in text
    assert f"mip_nav: 6 runs; estimate: none (no earlier {found})" in text
    assert f"  worst case: {6 * cap:.2f} USD, each of the 6 runs at the cap table's cost cap of {cap} USD" in text
    configs = doc["plan"]["configs"]

    def earlier(name, usd, config):
        FakeRuns(m.experiments, usd=usd, config=config)(["run", "--harness", "mip_nav", "--episode",
                                                         "area_mlT-L2-dev-0003", "--name", name])
    earlier("another-config", 4.0, "9" * 64)            # another prompt set, model or option: no evidence
    assert _plan(profile) == 0
    assert (f"mip_nav: 6 runs; estimate: none (no earlier {found}); 1 earlier full run(s) of another config left "
            "out") in capsys.readouterr().out
    earlier("map-rung", 1.5, configs["L2"])             # a run of each of the plan's two configs counts
    earlier("blank-rung", 0.5, configs["none"])
    assert _plan(profile) == 0
    assert (f"mip_nav: 6 runs; estimate from the mean of the 2 earlier {found} (any episode): 6.00 USD (mean 1.000 "
            "USD/run, n=2); 0.17 h (mean 100 s/run, n=2); 1 earlier full run(s) of another config left out") in \
        capsys.readouterr().out
    assert _plan(profile, "--rungs", "L0,L4", run=["--setting", "U", "--mode", "placement", "--purpose",
                                                   "diagnostic"]) == 0
    assert "worst case" not in capsys.readouterr().out


def test_the_estimate_leaves_out_earlier_runs_of_another_cap_table(area, capsys):
    """An earlier run of a rung's config made under another cap table (mapnav_eval 0.11.0's: 3 h, 832 calls, $10 and
    max(3 L*, L* + 100 m)) is no evidence of a run under the plan's (O42's), nor is one whose report.json records no
    caps: the estimate leaves them out and says how many."""
    m, profile = area
    assert _plan(profile, "--json") == 0
    configs = json.loads(capsys.readouterr().out)["plan"]["configs"]
    earlier = ({"max_wall_s": 10800.0, "max_model_calls": 832, "max_cost_usd": 10.0}, "max(3 L*, L* + 100 m)")
    for name, usd, caps in (("under-0.11.0", 4.0, earlier), ("under-o42", 1.0, (COMPARISON_CAPS, WALK_CAP_RULE))):
        FakeRuns(m.experiments, usd=usd, config=configs["L2"], caps=caps)(
            ["run", "--harness", "mip_nav", "--episode", "area_mlT-L2-dev-0003", "--name", name])
    found = f"full run(s) of mip_nav under the rungs' configs found in {m.experiments / 'runs' / 'mip_nav'}"
    assert _plan(profile) == 0
    assert (f"mip_nav: 6 runs; estimate from the mean of the 1 earlier {found} (any episode): 6.00 USD (mean 1.000 "
            "USD/run, n=1); 0.17 h (mean 100 s/run, n=1); 1 earlier full run(s) of the rungs' configs under another "
            "cap table left out") in capsys.readouterr().out
    report = m.experiments / "runs" / "mip_nav" / "under-o42" / "report.json"
    doc = json.loads(report.read_text())
    report.write_text(json.dumps({**doc, "config": {k: v for k, v in doc["config"].items() if k != "caps"}}))
    assert _plan(profile, "--json") == 0
    assert json.loads(capsys.readouterr().out)["estimate"]["earlier"]["n_other_caps"] == 2


@pytest.mark.parametrize("extra, harness, words", [
    ((), "random_walk", "random_walk reads no map (its contract declares map_free): every rung would be the same run"),
    (("--caps", '{"max_cost_usd": 3}'), "mip_nav", "the ladder sets --caps itself or not at all"),
    (("--repeat", "1"), "mip_nav", "the ladder sets --repeat itself"),
    (("--option", "map_condition=shown"), "mip_nav", "the ladder chooses --option map_condition itself"),
    (("--rungs", "L1,L9"), "mip_nav", "--rungs 'L1,L9': some of none, L0, L1, L2, L3, L4, each once"),
    (("--start-override", "start.json"), "mip_nav", "the ladder sets --start-override itself or not at all"),
    (("--repeats", "0"), "mip_nav", "--repeats must be 1 or more, not 0"),
])
def test_the_plan_refuses_what_the_ladder_cannot_run(area, capsys, extra, harness, words):
    _, profile = area
    _refused(capsys, _plan(profile, *extra, harness=harness), words)


def test_a_harness_without_a_blank_map_option_has_no_no_map_rung(area, capsys, monkeypatch):
    """The no-map rung is the harness's blank map (O40): a harness whose contract declares none is told to leave the
    rung out (mip_nav with its declaration taken away, since no active harness lacks one and reads the map)."""
    _, profile = area
    monkeypatch.setattr(designs.Design, "blank_map_option", property(lambda self: None))
    _refused(capsys, _plan(profile, harness="mip_nav"), "mip_nav's contract declares no blank_map_option, so it has no "
                                                        "no-map rung: leave it out (--rungs L0,L1,L2,L3,L4)")


def test_a_ladder_is_diagnostic_and_runs_full_or_placement_runs(area, capsys):
    _, profile = area
    comparison = ["--setting", "U", "--mode", "full", "--model", "navigator=claude-opus-5-5"]
    _refused(capsys, _plan(profile, run=comparison), "a ladder runs --purpose diagnostic: no comparison sweep yet "
                                                     "(owner decision R3)")
    _refused(capsys, _plan(profile, run=["--setting", "U", "--purpose", "diagnostic"]),
             "a ladder runs --mode full or --mode placement, not dry-run")
    for condition, words in (("withheld", "rung L0 reads no map (the run chooses map_condition=withheld"),
                             ("blank", "rung L0: a blank-map run (map_condition=blank)")):
        variant = profile.parent / f"{condition}.json"     # a variant file that changes the map condition
        variant.write_text(json.dumps({"schema": "mapnav.harness_config/1", "harness": "mip_nav", "variant": condition,
                                       "options": {"map_condition": condition}}))
        _refused(capsys, _plan(profile, "--variant", str(variant)), words)
    assert _plan(profile, "--rungs", "L0,L4", run=["--setting", "K", "--mode", "placement", "--purpose",
                                                   "diagnostic"]) == 0
    assert "2 rung(s) x 1 repeat(s) = 2 runs, mode placement, free" in capsys.readouterr().out
    assert main(["ladder", "plan", "--harness", "mip_nav", "--route", "area_mlT-L1-dev-0003", *RUN]) == 2
    assert "expected a MapLadder episode slot" in capsys.readouterr().err


def _args(*argv):
    args, run_options = build_parser().parse_known_args(["ladder", "plan", "--harness", "mip_nav", "--route", ROUTE,
                                                         *argv, *RUN])
    return args, run_options


def test_rows_that_differ_beyond_their_level_are_refused(area):
    """Two rows of one route may differ only in their level's own fields (its ids, the goal's name on its map, the K
    start pose on its map): another start, request or frozen length is refused, naming the field."""
    m, _ = area
    args, options = _args()

    def moved(eid):
        row = json.loads(json.dumps(truth.episode(eid)))
        if "-L3-" in eid:
            row["start"]["x"] += 1.0
            row["goal"]["name"] = "another label"        # its own field: not named
        return row
    with pytest.raises(ValueError, match=r"its rows differ beyond their level's own fields, in start\.x \(L0 "):
        ladder.make_plan(args, options, m, row_of=moved)

    def stray(eid):
        row = truth.episode(eid)
        return {**row, "ladder_episode": "area_mlT-dev-0004"} if "-L4-" in eid else row
    with pytest.raises(ValueError, match="the rows of L4 are not its rows"):
        ladder.make_plan(args, options, m, row_of=stray)
    rows = {L: truth.episode(f"area_mlT-{L}-dev-0003") for L in F.LEVELS}
    assert ladder.row_differences(rows) == []
    assert ladder.row_differences({**rows, "L4": {**rows["L4"], "ref_length_m": 1.0}})[0].startswith("ref_length_m (")


def test_runs_that_differ_beyond_their_map_are_refused(area):
    """Each rung's run is the others' but for its episode, its name and the blank-map option: a rung whose run would
    get other caps (or any other field) is refused before anything starts."""
    from mapnav_runner.__main__ import run_spec
    m, _ = area
    args, options = _args()

    def resolve(argv):
        spec = run_spec(argv, m)
        if "area_mlT-L2-dev-0003" in argv:
            spec = dataclasses.replace(spec, caps={**spec.caps, "max_cost_usd": 3.0})
        return spec
    with pytest.raises(ValueError, match=r"the rungs' runs differ beyond their map and its parse, in run\.caps\."
                                          r"max_cost_usd"):
        ladder.make_plan(args, options, m, resolve=resolve)

    def rehashed(argv):                                 # the same config, recorded under another hash
        spec = run_spec(argv, m)
        if "area_mlT-L3-dev-0003" in argv:
            spec = dataclasses.replace(spec, harness_config={**spec.harness_config, "config_sha256": "f" * 64})
        return spec
    with pytest.raises(ValueError, match="the map rungs' configs differ"):
        ladder.make_plan(args, options, m, resolve=rehashed)
    record = {"episode_id": "a", "run_name": "x", "options": {"map_condition": "blank", "view_size": "640x360"}}
    config = {"resolved": {"options": {"map_condition": "blank"}, "budgets": {"b": 1}}}
    same = {"none": (record, config),
            "L1": ({**record, "episode_id": "b", "options": {"map_condition": "shown", "view_size": "640x360"}},
                   {"resolved": {"options": {"map_condition": "shown"}, "budgets": {"b": 1}}})}
    assert ladder.run_differences(same, "map_condition") == []
    assert ladder.run_differences(same, None)[0].startswith("config.options.map_condition (none ")


# ----- the run --------------------------------------------------------------------------------------------------------
def test_a_ladder_runs_each_rung_once_and_logs_it(area, fake, capsys):
    m, profile = area
    assert _ladder(profile) == 0
    episodes = [c[c.index("--episode") + 1] for c in fake.calls]
    assert episodes == ["area_mlT-L1-dev-0003"] + [f"area_mlT-{L}-dev-0003" for L in F.LEVELS]
    assert fake.calls[0][-5:] == ["--option", "map_condition=blank", "--allow-model-calls", "--machine",
                                  str(profile)]
    assert all("map_condition=blank" not in c for c in fake.calls[1:])
    assert all(c[:2] == ["run", "--harness"] and c[c.index("--repeat") + 1] == "0" for c in fake.calls)
    assert fake.calls[1][fake.calls[1].index("--name") + 1].startswith("area_mlT-L0-dev-0003-r0-t")   # its form
    log = _log(m)
    assert log["schema"] == ladder.LOG_SCHEMA and [r["key"] for r in log["runs"]] == ORDER
    assert all(r["status"] == "done" and len(r["attempts"]) == 1 for r in log["runs"])
    out = capsys.readouterr().out
    assert "ladder: 6/6 runs done, 3.0000 USD list-equivalent" in out and "L4/r0     done" in out
    assert _ladder(profile) == 0 and len(fake.calls) == 6           # resumed: every rung done, nothing run


def test_a_paid_ladder_needs_the_approval_and_no_limit(area, fake, capsys):
    """A paid ladder needs --allow-model-calls (the owner's yes on its estimate, O5); --max-total-usd is optional
    (owner decision O46): without it the ladder runs every rung, whatever they cost."""
    m, profile = area
    _refused(capsys, _ladder(profile, paid=False), "needs --allow-model-calls")
    _refused(capsys, _ladder(profile, "--max-total-usd", "20", paid=False), "needs --allow-model-calls")
    assert not fake.calls
    fake.usd = 4.0
    assert _ladder(profile, usd=None) == 0 and len(fake.calls) == 6
    assert _log(m)["max_total_usd"] is None and "6/6 runs done, 24.0000 USD" in capsys.readouterr().out


@pytest.mark.parametrize("outcome, why, shown", [
    ("lost", "the system ended it (SIMULATOR_FAILED)",
     "status SIMULATOR_FAILED; exit status 1 (the method's 1); the runner killed its hung simulator server "
     "(server_killed); the truth dump: Timeout: no truth dump in 120 s; the simulator's last error line: [sim] "
     "RuntimeError: the physics step hung"),
    ("no_record", "no scored record", "status COMPLETED; exit status 1 (the method's 1)"),
    ("unsealed", "not finalized (", "status COMPLETED; exit status 1 (the method's 1)"),
])
def test_a_rung_the_system_ended_stops_the_ladder_and_the_same_command_runs_it_again(area, fake, capsys, outcome, why,
                                                                                    shown):
    """O41, O47: a run the system ended (or that left no finalized, scored record) counts for no method and is never
    run again on its own: the ladder stops at once with why and what its folder holds, for the owner to check the
    cause; the same command then runs the rung again as a new run."""
    m, profile = area
    fake.plan = lambda argv, n: outcome if n == 2 else 0
    assert _ladder(profile) == 1 and len(fake.calls) == 2          # the rungs after it are not started
    out = capsys.readouterr().out
    assert f"ladder stopped: L0/r0 was lost, the first time ({why}" in out and shown in out, out
    assert out.rstrip().endswith("check the cause, then the same command runs it again as a new run")
    assert [r["status"] for r in _log(m)["runs"]] == ["done", "lost", "pending", "pending", "pending", "pending"]
    assert _ladder(profile) == 0 and len(fake.calls) == 7          # resumed: the rung run again, then the rest
    l0 = _log(m)["runs"][1]
    assert [a["state"] for a in l0["attempts"]] == ["lost", "done"] and l0["attempts"][1]["rerun_of"] is None
    assert "--rerun-of" not in fake.calls[2] and "L0/r0: lost before; running it again" in capsys.readouterr().out


def test_a_rung_lost_again_stops_again_saying_it_is_the_second_time(area, fake, capsys):
    """Every loss stops the ladder: lost again on the owner's next start, it stops again and says it is the second
    time; no count stops a rung for good."""
    m, profile = area
    fake.plan = lambda argv, n: "lost" if n in (2, 3) else 0
    assert _ladder(profile) == 1 and len(fake.calls) == 2
    assert "L0/r0 was lost, the first time" in capsys.readouterr().out
    assert _ladder(profile) == 1 and len(fake.calls) == 3
    assert "ladder stopped: L0/r0 was lost, the second time (the system ended it" in capsys.readouterr().out
    assert _ladder(profile) == 0 and len(fake.calls) == 8
    assert [a["state"] for a in _log(m)["runs"][1]["attempts"]] == ["lost", "lost", "done"]


def test_the_methods_own_failure_is_a_sample_never_run_again(area, fake):
    m, profile = area
    fake.plan = lambda argv, n: "class_c" if n == 1 else 0
    assert _ladder(profile) == 0 and len(fake.calls) == 6
    assert _log(m)["runs"][0]["status"] == "done"


@pytest.mark.parametrize("outcome, words", [
    ("rejected", "its start was rejected (PLACEMENT_REJECTED)"),
    ("other_map", "its input map 0000000000000000 is not the pinned"),
    ("other_parse", "it read the parse 000000000000, not the rung's "),
])
def test_a_rejected_start_or_a_map_not_as_pinned_stops_the_ladder(area, fake, capsys, outcome, words):
    m, profile = area
    fake.plan = lambda argv, n: outcome if n == 2 else 0
    assert _ladder(profile) == 1 and len(fake.calls) == 2
    assert words in capsys.readouterr().out and _log(m)["runs"][1]["status"] == "rejected"
    assert _ladder(profile) == 1 and len(fake.calls) == 2          # resumed: still the owner's decision
    assert "L0/r0 was rejected before" in capsys.readouterr().out


def test_a_parse_read_in_the_no_map_rung_stops_the_ladder(area, fake, capsys):
    """Owner decision O70: the no-map rung reads no parse; a run that says it read one is no sample of it."""
    m, profile = area
    fake.plan = lambda argv, n: "parse_in_no_map" if n == 1 else 0
    assert _ladder(profile) == 1 and len(fake.calls) == 1
    assert "in a rung that reads none" in capsys.readouterr().out and _log(m)["runs"][0]["status"] == "rejected"


def test_the_parse_a_run_read_is_checked_by_its_key_and_by_its_text():
    """``parse_problem``: the plan's parse passes; another key does not, nor the same key over another text; a run that
    left no record of one says nothing (a stopped run)."""
    planned = {"key_id": "a" * 16, "topology_sha256": "b" * 64}
    assert ladder.parse_problem({"method_map_parse": dict(planned)}, planned) is None
    assert ladder.parse_problem({}, planned) is None
    assert "not the rung's" in ladder.parse_problem({"method_map_parse": {**planned, "key_id": "c" * 16}}, planned)
    assert "not the rung's" in ladder.parse_problem({"method_map_parse": {**planned, "topology_sha256": "c" * 64}},
                                                    planned)


def test_the_money_stop(area, fake, capsys):
    m, profile = area
    fake.usd = 1.0
    _refused(capsys, _ladder(profile, usd="2.5"), "this ladder's runs cost 3.0000 USD (list-equivalent), which "
                                                  "reaches --max-total-usd 2.5: L2/r0 and the runs after it")
    assert len(fake.calls) == 3 and _log(m)["stops"][0]["before"] == "L2/r0"


def test_a_busy_gpu_stops_or_waits_and_a_refused_run_stops(area, fake, capsys, monkeypatch):
    m, profile = area
    fake.plan = lambda argv, n: 75 if n == 1 else 0
    _refused(capsys, _ladder(profile), "the GPU lock is held; resume with the same command", status=75)
    waited = []
    monkeypatch.setattr(ladder.time, "sleep", waited.append)
    fake.plan = lambda argv, n: 75 if n == 2 else 0
    assert _ladder(profile, "--wait-gpu", "30") == 0 and waited == [30.0] and len(fake.calls) == 8
    assert [len(r["attempts"]) for r in _log(m)["runs"]][:1] == [3]     # busy, busy, done
    fake.calls.clear()
    fake.plan = lambda argv, n: 2
    _refused(capsys, main(["ladder", "run", "--harness", "mip_nav", "--route", ROUTE, "--machine", str(profile),
                           *RUN, "--allow-model-calls", "--max-total-usd", "20", "--repeats", "2", "--log",
                           str(m.experiments / "two.json")]), "none/r0 was refused (exit 2")


def test_ctrl_c_stops_the_ladder_and_the_same_command_runs_the_rung_again(area, fake, capsys):
    """O47: an interrupted run is never a result: the ladder stops with what its folder holds (its report.json, which
    the runner writes without method_result, and its cost, its method's own result.json usage); the same command runs
    the rung again as a new run."""
    m, profile = area
    fake.plan = lambda argv, n: "interrupt_run" if n == 2 else 0
    assert _ladder(profile) == sweep.EXIT_INTERRUPTED
    assert "L0/r0 was interrupted (Ctrl-C) while it ran: it is no result; status started" in capsys.readouterr().out
    log = _log(m)
    assert [r["status"] for r in log["runs"]][:2] == ["done", "interrupted"]
    assert log["runs"][1]["attempts"][0]["usd_list_equiv"] == 0.75 and log["stops"][-1]["before"] == "L0/r0"
    fake.plan = lambda argv, n: "interrupt" if n == 3 else 0       # Ctrl-C before its run made a folder
    assert _ladder(profile) == sweep.EXIT_INTERRUPTED and "its run made no folder" in capsys.readouterr().out
    fake.plan = lambda argv, n: 0
    assert _ladder(profile) == 0 and len(fake.calls) == 8          # the done rung skipped, the rest run
    assert [a["state"] for a in _log(m)["runs"][1]["attempts"]] == ["interrupted", "interrupted", "done"]


def test_a_done_rung_whose_folder_no_longer_checks_is_run_again_and_another_plans_log_is_refused(area, fake, capsys):
    m, profile = area
    assert _ladder(profile) == 0
    (Path(_log(m)["runs"][3]["run_dir"]) / "evaluation" / "episode_record.json").unlink()
    assert _ladder(profile) == 0 and len(fake.calls) == 7
    assert "L2/r0: logged done, but" in capsys.readouterr().out
    _refused(capsys, _ladder(profile, "--repeats", "2"), "holds another ladder (it differs in repeats)")


# ----- the code -------------------------------------------------------------------------------------------------------
def test_a_paid_ladder_runs_on_a_clean_checkout_and_its_plan_names_the_code(area, fake, capsys, monkeypatch):
    m, profile = area
    assert _plan(profile) == 0
    assert f"code: commit {COMMIT}, the same for every rung; a clean checkout" in capsys.readouterr().out
    for code, words in (({"commit": COMMIT, "unclean": "the checkout has 1 changed or untracked file(s) (x.py)"},
                         "a paid ladder runs on a clean checkout, one commit for every rung: the checkout has 1"),
                        ({"commit": None, "unclean": None}, "git cannot tell the checkout's commit")):
        monkeypatch.setattr(ladder, "checkout_code", lambda code=code: dict(code))
        assert _plan(profile) == 0                          # the plan says it, and starts nothing
        assert "not a clean checkout: " in capsys.readouterr().out
        _refused(capsys, _ladder(profile), words)
    assert fake.calls == []
    assert not (m.experiments / "ladders").exists()


@pytest.mark.parametrize("now, words", [
    ({"commit": "c" * 40, "unclean": None}, "it is at commit " + "c" * 40),
    ({"commit": COMMIT, "unclean": "the checkout has 2 changed or untracked file(s) (a.py, b.py)"},
     "the checkout has 2 changed"),
])
def test_a_checkout_that_changes_while_the_ladder_runs_stops_it_before_its_next_rung(area, fake, capsys, monkeypatch,
                                                                                     now, words):
    m, profile = area
    calls = itertools.count(1)
    clean = {"commit": COMMIT, "unclean": None}
    monkeypatch.setattr(ladder, "checkout_code", lambda: dict(clean if next(calls) <= 3 else now))  # the plan, rung 1
    _refused(capsys, _ladder(profile), words)                      # (before its run and after it), then rung 2
    assert len(fake.calls) == 1
    log = _log(m)
    assert [r["status"] for r in log["runs"]][:2] == ["done", "pending"]
    assert log["stops"][-1]["before"] == "L0/r0" and "is no longer the code the ladder runs" in log["stops"][-1]["why"]


@pytest.mark.parametrize("rungs, changed, key", [
    ("none,L0,L1,L2,L3,L4", 3, "none/r0"),        # asked: the plan, before the rung's run, after it
    ("L0,L4", 5, "L4/r0"),                        # after the last rung's run
])
def test_a_checkout_that_changes_under_a_run_rejects_the_run(area, fake, capsys, monkeypatch, rungs, changed, key):
    """The checkout is asked again after each run, the last rung's too: a run it changed under may not have run the
    ladder's code, so it is no sample and the ladder stops for the owner."""
    m, profile = area
    calls = itertools.count(1)
    clean = {"commit": COMMIT, "unclean": None}
    moved = {"commit": COMMIT, "unclean": "the checkout has 1 changed or untracked file(s) (a.py)"}
    monkeypatch.setattr(ladder, "checkout_code", lambda: dict(moved if next(calls) >= changed else clean))
    assert _ladder(profile, "--rungs", rungs) == 1
    assert (f"ladder stopped: {key}: the checkout changed while it ran (the checkout has 1 changed or untracked "
            f"file(s) (a.py)): it may not have run the ladder's code (commit {COMMIT})") in capsys.readouterr().out
    assert next(r for r in _log(m)["runs"] if r["key"] == key)["status"] == "rejected"


@pytest.mark.parametrize("outcome, words", [
    ("dirty_worktree", "it ran with local changes: the checkout has 1 changed or untracked file(s) (x.py)"),
    ("dirty_method", "it ran with local changes: 2 changed file(s) under its method's code "
                     "(method_source.dirty_files)"),
])
def test_a_paid_ladders_run_with_local_changes_is_rejected(area, fake, capsys, outcome, words):
    """A run whose report.json says its checkout was not clean, or its method's code had changed files, when it
    started is no sample of a paid ladder: rejected, the ladder stops for the owner."""
    m, profile = area
    fake.plan = lambda argv, n: outcome if n == 2 else 0
    assert _ladder(profile) == 1 and len(fake.calls) == 2
    assert f"ladder stopped: L0/r0: {words}: the owner decides" in capsys.readouterr().out
    assert _log(m)["runs"][1]["status"] == "rejected"


def test_a_run_of_another_commit_is_rejected_and_a_log_of_another_commit_is_another_ladder(area, fake, capsys,
                                                                                           monkeypatch):
    m, profile = area
    fake.plan = lambda argv, n: "other_commit" if n == 2 else 0
    assert _ladder(profile) == 1
    assert len(fake.calls) == 2
    log = _log(m)
    run = log["runs"][1]
    assert run["key"] == "L0/r0" and run["status"] == "rejected"
    assert run["attempts"][-1]["why"] == f"it ran commit {'b' * 12}, not the ladder's {COMMIT[:12]}"
    assert "ladder stopped: " in capsys.readouterr().out
    monkeypatch.setattr(ladder, "checkout_code", lambda: {"commit": "c" * 40, "unclean": None})
    _refused(capsys, _ladder(profile), "it differs in commit")
    assert len(fake.calls) == 2


def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                   env={"GIT_AUTHOR_NAME": "t", "GIT_AUTHOR_EMAIL": "t@t", "GIT_COMMITTER_NAME": "t",
                        "GIT_COMMITTER_EMAIL": "t@t", "HOME": str(repo), "PATH": "/usr/bin:/bin"})


@pytest.mark.real_worktree
def test_checkout_code_reads_the_checkout_as_git_reports_it(tmp_path):
    """``ladder.checkout_code`` itself (every other test fakes it), on a scratch repository: its commit, then, with an
    untracked and a changed file, why a paid ladder may not run on it; a folder git cannot read has no commit."""
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.txt").write_text("a")
    _git(repo, "add", "a.txt")
    _git(repo, "commit", "-q", "-m", "one")
    head = subprocess.run(["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip()
    assert len(head) == 40 and ladder.checkout_code(repo) == {"commit": head, "unclean": None}
    (repo / "a.txt").write_text("changed")
    (repo / "b.py").write_text("print()")                          # untracked: it could be imported
    code = ladder.checkout_code(repo)
    assert code == {"commit": head, "unclean": "the checkout has 2 changed or untracked file(s) (a.txt, b.py)"}
    assert ladder.code_problem(code) == code["unclean"]
    nowhere = ladder.checkout_code(tmp_path / "not_a_checkout")
    assert nowhere["commit"] is None and ladder.code_problem(nowhere) == "git cannot tell the checkout's commit"


# ----- the machine ----------------------------------------------------------------------------------------------------
@pytest.mark.parametrize("outcome, words", [
    ("other_stage", f'stage_sha256 "{"6" * 64}", not "{STAGE}" as none/r0'),
    ("other_cli", 'navigator\'s CLI version "9.9.9", not "2.1.312" as none/r0'),
    ("other_snapshot", 'navigator\'s model snapshots ["claude-opus-5-6"], not ["claude-opus-5-5"] as none/r0'),
])
def test_a_run_on_another_simulator_cli_or_model_snapshot_is_rejected(area, fake, capsys, outcome, words):
    """Nothing but the map changes between rungs: a run whose report.json says it loaded another stage, ran another CLI
    version or was answered by another model snapshot than the ladder's done runs is rejected, the ladder stopped for
    the owner."""
    m, profile = area
    fake.plan = lambda argv, n: outcome if n == 3 else 0
    assert _ladder(profile) == 1 and len(fake.calls) == 3
    assert ("ladder stopped: L1/r0: it ran on another simulator, CLI or model snapshot than the ladder's done runs: "
            + words) in capsys.readouterr().out
    assert _log(m)["runs"][2]["status"] == "rejected"


def test_a_run_of_the_point_with_no_robot_in_the_simulator_never_joins_a_ladder_of_the_point_with_one():
    """It reports no policy, which is no fact (``ran_on``): its simulator backend tells it apart."""
    with_robot = {"loaded_identity": {"stage_sha256": STAGE, "policy_sha256": "1c" * 32},
                  "backend": {"backend": "isaac_idealized_carrier"}}
    no_robot = {"loaded_identity": {"stage_sha256": STAGE, "policy_sha256": None}, "backend": {"backend": "isaac_point"}}
    assert ladder.ran_on(no_robot) == {"stage_sha256": STAGE, "simulator backend": "isaac_point"}
    before = {fact: (value, "L0/r0") for fact, value in ladder.ran_on(with_robot).items()}
    assert ladder.ran_elsewhere(ladder.ran_on(no_robot), before) == (
        'simulator backend "isaac_point", not "isaac_idealized_carrier" as L0/r0')


def test_a_log_of_another_machine_is_another_ladder(area, fake, capsys, tmp_path):
    """The plan names the machine its runs run on: its log resumed with another profile file, or with its profile
    changed (another experiments folder, another Isaac stage for the area), is another plan, refused before any run;
    resumed with its own profile as it was, it runs on."""
    m, profile = area
    log = tmp_path / "ladder.json"
    fake.plan = lambda argv, n: "interrupt" if n == 2 else 0
    assert _ladder(profile, "--log", str(log)) == sweep.EXIT_INTERRUPTED
    stage = tmp_path / "stage.json"
    stage.write_text("{}")
    base = profile.read_text()
    for path, change in ((tmp_path / "copy.json", {}), (profile, {"experiments": str(tmp_path / "elsewhere")}),
                         (profile, {"area_manifests": {"mlT": str(stage)}})):
        path.write_text(json.dumps({**json.loads(base), **change}))
        _refused(capsys, main(["ladder", "run", "--harness", "mip_nav", "--route", ROUTE, "--machine", str(path), *RUN,
                               "--allow-model-calls", "--log", str(log)]), "it differs in machine")
        profile.write_text(base)
    assert len(fake.calls) == 2
    assert _ladder(profile, "--log", str(log)) == 0 and len(fake.calls) == 7


# ----- the review's cases --------------------------------------------------------------------------------------------
def test_a_run_of_another_config_is_rejected(area, fake, capsys):
    m, profile = area
    fake.plan = lambda argv, n: "other_config" if n == 3 else 0
    assert _ladder(profile) == 1 and len(fake.calls) == 3
    run = _log(m)["runs"][2]
    assert run["key"] == "L1/r0" and run["status"] == "rejected"
    assert run["attempts"][-1]["why"].startswith(f"it ran config {'9' * 12}, not the rung's ")


def test_a_providers_failure_stops_the_ladder_and_is_re_run_once_with_rerun_of(area, fake, capsys):
    """O2, O47: a provider's failure leaves a scored class-D record; the ladder stops at it, naming the provider's HTTP
    status, and the same command re-runs the rung once with --rerun-of its folder (which pairing reads); a run the
    system ended without a record is run again as a new run."""
    m, profile = area
    fake.plan = lambda argv, n: {2: "provider", 4: "lost"}.get(n, 0)
    assert _ladder(profile) == 1 and len(fake.calls) == 2
    first = _log(m)["runs"][1]["attempts"][0]
    out = capsys.readouterr().out
    assert "ladder stopped: L0/r0 was lost, the first time (the system ended it (PROVIDER_FAILED))" in out
    assert "status PROVIDER_FAILED; class D ProviderUnavailable; exit status 1 (the method's 1); the provider's " \
           "api_error_status 529 (provider_outage)" in out
    assert out.rstrip().endswith(f"the same command runs it again with --rerun-of {first['run_dir']} (its one re-run, "
                                 "owner decision O2)")
    assert first["class_d_record"] is True
    assert _ladder(profile) == 1 and len(fake.calls) == 4          # the re-run, then L1 lost to its simulator
    assert fake.calls[2][fake.calls[2].index("--rerun-of") + 1] == first["run_dir"]
    assert _ladder(profile) == 0 and len(fake.calls) == 8
    l0, l1 = _log(m)["runs"][1:3]
    assert [a["state"] for a in l0["attempts"]] == ["lost", "done"]
    assert l0["attempts"][1]["rerun_of"] == first["run_dir"]
    assert l1["attempts"][0]["class_d_record"] is False and l1["attempts"][1]["rerun_of"] is None
    assert "--rerun-of" not in fake.calls[4]


def test_a_providers_failure_is_re_run_with_rerun_of_after_a_busy_gpu_too(area, fake, capsys):
    m, profile = area
    fake.plan = lambda argv, n: {2: "provider", 3: 75}.get(n, 0)
    assert _ladder(profile) == 1
    _refused(capsys, _ladder(profile), "the GPU lock is held", status=75)
    assert _ladder(profile) == 0 and len(fake.calls) == 8
    l0 = _log(m)["runs"][1]
    assert [a["state"] for a in l0["attempts"]] == ["lost", "busy", "done"]
    assert l0["attempts"][2]["rerun_of"] == l0["attempts"][0]["run_dir"]
    assert fake.calls[3][fake.calls[3].index("--rerun-of") + 1] == l0["attempts"][0]["run_dir"]


def test_a_re_run_that_fails_the_same_way_stops_again_and_is_never_re_run_twice(area, fake, capsys):
    """O2: a class-D episode is re-run at most once. Its re-run's own provider failure stops the ladder again, saying
    it is the second time; the rung is then the owner's to decide, and the same command never re-runs it again."""
    m, profile = area
    fake.plan = lambda argv, n: "provider" if n in (2, 3) else 0
    assert _ladder(profile) == 1
    capsys.readouterr()
    assert _ladder(profile) == 1 and len(fake.calls) == 3
    second = _log(m)["runs"][1]["attempts"][1]
    out = capsys.readouterr().out
    assert "ladder stopped: L0/r0 was lost, the second time (the system ended it (PROVIDER_FAILED))" in out
    assert out.rstrip().endswith(f"check the cause, then the owner decides: its one re-run, {second['run_dir']}, "
                                 f"ended class D too (it re-ran {second['rerun_of']}): a class-D episode is re-run at "
                                 "most once (owner decision O2)")
    for _ in range(2):                                              # resumed: still the owner's; nothing run
        assert _ladder(profile) == 1 and len(fake.calls) == 3
        assert f"ladder stopped: L0/r0: its one re-run, {second['run_dir']}, ended class D too" in \
            capsys.readouterr().out


def test_an_interrupted_re_run_stops_the_ladder_for_the_owner(area, fake, capsys):
    """An interrupted re-run has written the config.json that names the folder it re-runs, which uses up that folder's
    one re-run (the runner counts every attempt): every resume stops the ladder for the owner, saying so, and never
    passes --rerun-of that folder again (which the runner would refuse on every resume)."""
    m, profile = area
    fake.plan = lambda argv, n: {2: "provider", 3: "interrupt_run"}.get(n, 0)
    assert _ladder(profile) == 1
    assert _ladder(profile) == sweep.EXIT_INTERRUPTED and len(fake.calls) == 3
    capsys.readouterr()
    first, interrupted = (a["run_dir"] for a in _log(m)["runs"][1]["attempts"])
    for _ in range(2):
        assert _ladder(profile) == 1 and len(fake.calls) == 3
        assert (f"ladder stopped: L0/r0: the one re-run of {first} (owner decision O2) was started already: the "
                f"config.json of the earlier attempt {interrupted} (interrupted) names that folder, so the runner "
                "refuses another --rerun-of it: the owner decides") in capsys.readouterr().out


def test_a_cost_nothing_tells_stops_a_paid_ladder_until_the_owner_counts_it(area, fake, capsys):
    m, profile = area
    fake.plan = lambda argv, n: "unknown_cost" if n == 1 else 0
    _refused(capsys, _ladder(profile), "the cost of ")
    assert len(fake.calls) == 1 and _log(m)["stops"][-1]["before"] == "L0/r0"
    assert _ladder(profile, "--count-unknown-usd", "2") == 0 and len(fake.calls) == 6


def test_without_a_limit_a_cost_nothing_tells_holds_nothing(area, fake):
    """Owner decision O46: an unknown cost holds only a ladder with a money stop (--max-total-usd)."""
    m, profile = area
    fake.plan = lambda argv, n: "unknown_cost" if n == 1 else 0
    assert _ladder(profile, usd=None) == 0 and len(fake.calls) == 6
    assert _log(m)["runs"][0]["attempts"][0]["usd_list_equiv"] is None


def test_an_attempt_a_killed_ladder_left_running_is_read_again_from_its_folder(area, fake, capsys):
    """The ladder's process killed during a run leaves the attempt running in its log and the run's folder without a
    report: on resume the folder is read again (not finalized: lost), which stops the ladder with what the folder
    holds (O47); its cost, which nothing tells, holds a ladder with a limit until the owner counts it
    (--count-unknown-usd); the same command then runs the rung again."""
    m, profile = area
    fake.plan = lambda argv, n: "crash" if n == 2 else 0
    with pytest.raises(RuntimeError):
        _ladder(profile)
    l0 = _log(m)["runs"][1]
    assert l0["status"] == "running" and l0["attempts"][-1]["state"] is None
    capsys.readouterr()
    assert _ladder(profile) == 1 and len(fake.calls) == 2
    out = capsys.readouterr().out
    assert "L0/r0: its attempt " in out and "was left running; its folder says lost" in out
    assert "ladder stopped: L0/r0 was lost, the first time (not finalized (" in out
    assert "its folder holds no report.json: its run ended before it wrote one (killed)" in out
    l0 = _log(m)["runs"][1]
    assert l0["attempts"][0]["state"] == "lost" and l0["attempts"][0]["why"].startswith("not finalized (")
    assert l0["attempts"][0]["method_started"] is True and l0["attempts"][0]["usd_list_equiv"] is None
    _refused(capsys, _ladder(profile), "the cost of ")
    assert _ladder(profile, "--count-unknown-usd", "0") == 0 and len(fake.calls) == 7
    assert [a["state"] for a in _log(m)["runs"][1]["attempts"]] == ["lost", "done"]


def test_an_attempt_a_killed_ladder_left_running_is_judged_against_the_checkout_as_it_is_then(area, fake, capsys,
                                                                                               monkeypatch):
    """An attempt a killed ladder left running is judged once its run has ended, so the checkout is asked then too, as
    after a run the ladder watched: a paid ladder's checkout that has changed since its plan (here between the plan
    and the judgement) makes the run no sample, and the ladder stops for the owner."""
    m, profile = area
    fake.plan = lambda argv, n: "crash_after" if n == 2 else 0
    with pytest.raises(RuntimeError):
        _ladder(profile)
    clean = {"commit": COMMIT, "unclean": None}
    now = {"commit": COMMIT, "unclean": "the checkout has 1 changed or untracked file(s) (a.py)"}
    calls = itertools.count(1)
    monkeypatch.setattr(ladder, "checkout_code", lambda: dict(clean if next(calls) == 1 else now))   # the plan's
    capsys.readouterr()
    assert _ladder(profile) == 1 and len(fake.calls) == 2
    out = capsys.readouterr().out
    assert "was left running; its folder says rejected" in out
    assert ("ladder stopped: L0/r0 was rejected before (the checkout is no longer the ladder's code (the checkout has "
            "1 changed or untracked file(s) (a.py)), so it may not have run it): the owner decides") in out
    assert _log(m)["runs"][1]["attempts"][0]["state"] == "rejected"


def test_an_attempt_whose_run_still_holds_the_gpu_lock_is_never_judged_or_run_again(area, fake, capsys):
    """Only the ladder's process was killed and its run carries on, holding the machine's GPU lock (its holder record
    names the run): the resumed ladder stops (exit 75, as for a held GPU lock) and leaves the attempt running, to be
    judged from its folder once its run has ended; a lock another run holds is not its run's."""
    m, profile = area
    fake.plan = lambda argv, n: "crash" if n == 2 else 0
    with pytest.raises(RuntimeError):
        _ladder(profile)
    name = _log(m)["runs"][1]["attempts"][-1]["name"]
    lock = profile.parent / "gpu.lock"
    with gpu.Hold(lock, {"run_id": name, "design": "mip_nav", "what": "its episode"}):
        _refused(capsys, _ladder(profile), f"L0/r0: its attempt {name} still runs (the GPU lock {lock} is held for "
                                           "it, pid ", status=75)
    assert len(fake.calls) == 2 and _log(m)["runs"][1]["status"] == "running"
    with gpu.Hold(lock, {"run_id": "another-run", "design": "mip_nav", "what": "another episode"}):
        assert _ladder(profile) == 1 and len(fake.calls) == 2      # not its run's: judged from its folder, lost
    assert _log(m)["runs"][1]["attempts"][0]["state"] == "lost"


def test_an_attempt_left_running_before_its_run_made_a_folder_is_interrupted_not_lost(area, fake, capsys):
    m, profile = area
    fake.plan = lambda argv, n: "crash_before" if n == 2 else 0
    with pytest.raises(RuntimeError):
        _ladder(profile)
    assert _ladder(profile) == 0 and len(fake.calls) == 7         # nothing spent: no cost to count
    l0 = _log(m)["runs"][1]
    assert [a["state"] for a in l0["attempts"]] == ["interrupted", "done"] and ladder.losses(l0) == 0
    assert "its folder says interrupted" in capsys.readouterr().out


def test_one_process_runs_a_ladders_log(area, fake, capsys):
    m, profile = area
    path = m.experiments / "ladders" / "mip_nav" / f"{ROUTE}-U.json"
    path.parent.mkdir(parents=True)
    with open(path.with_name(path.name + ".lock"), "a") as held:
        fcntl.flock(held.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        _refused(capsys, _ladder(profile), "another process is running this ladder (its log ")
    assert fake.calls == [] and not path.exists()
    assert _ladder(profile) == 0 and len(fake.calls) == 6           # the lock let go


def test_a_log_of_another_row_or_zone_is_another_ladder(area):
    m, profile = area
    args, options = _args()
    plan = ladder.make_plan(args, options, m)
    path = m.experiments / "ladders" / "x.json"
    path.parent.mkdir(parents=True)
    sweep.write_manifest(path, ladder.new_log(plan))
    assert ladder.load_log(path, plan)["plan"]["request"] == plan["request"]
    for field, value in (("request", "Take me somewhere else."), ("success_zones", {"headline_m": 5.0}),
                         ("caps", {**plan["caps"], "max_cost_usd": 3.0}), ("start", {"x": 0, "y": 0, "yaw_deg": 0}),
                         ("parses", {**plan["parses"], "L2": {"key_id": "0" * 16, "topology_sha256": "0" * 64}}),
                         ("machine", {**plan["machine"], "isaac_python": "/elsewhere/python.sh"})):
        with pytest.raises(ValueError, match=f"it differs in {field}"):
            ladder.load_log(path, {**plan, field: value})


def test_a_manifest_that_pins_no_map_of_a_level_is_refused(area):
    m, _ = area
    args, options = _args()

    def unpinned(name):
        manifest = areas.read_manifest(name)
        return {**manifest, "files": {k: v for k, v in manifest["files"].items() if k != "maps/L2/map.png"}}
    with pytest.raises(ValueError, match="pins no map of L2"):
        ladder.make_plan(args, options, m, manifest_of=unpinned)


def test_a_route_s_rungs_are_its_area_s_levels(area, monkeypatch):
    """A route's rungs are ``none`` and its area's own map levels (``ladder.route_levels``, its family's: a BIM area
    has one, L1): by default every one of them, and a rung of a level its area lacks is refused, naming its levels."""
    m, _ = area
    monkeypatch.setattr(ladder, "route_levels", lambda route: ("L1",))
    args, options = _args("--rungs", "none,L0")
    with pytest.raises(ValueError, match=r"has no map level L0 \(its levels: L1\)"):
        ladder.make_plan(args, options, m)
    args, options = _args()
    assert ladder.make_plan(args, options, m)["rungs"] == ["none", "L1"]
    args, options = _args("--rungs", "")                          # empty is no rung, not the default
    with pytest.raises(ValueError, match="--rungs '': some of"):
        ladder.make_plan(args, options, m)
