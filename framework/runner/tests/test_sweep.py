"""``./mapnav sweep`` through the entry point, with a fake run executor (no simulator, no model): the plan and its
estimate from earlier runs, the manifest, resume (a done run skipped, a failed one only with --retry-failed, a done
run whose record is gone not taken as done), the money stop (only with --max-total-usd), the GPU-busy paths, the
refusals (a paid sweep without --allow-model-calls, a flag the sweep owns, a dry-run sweep, another plan's manifest),
Ctrl-C, a run's cost from its method's own records, and one identity and cap table per row (a resumed sweep under
another config or cap table, a run whose record does not join its row); the estimate from earlier runs of the plan's
config and cap table only."""
import hashlib
import json
import time
import types
from pathlib import Path

import pytest

from mapnav_eval import score
from mapnav_eval.run_config import COMPARISON_CAPS, WALK_CAP_COUNTS, WALK_CAP_RULE, cap_table
from mapnav_runner import sweep
from mapnav_runner.__main__ import main

EPS = "area_C-L2-dev-0029,area_C-L2-dev-0030"
DIAG = ["--purpose", "diagnostic"]        # a sweep runs diagnostic runs only (owner decision R3)
# The cap table of mapnav_eval 0.10.0 and 0.11.0: R5's three caps and its walk cap rule (O42's replaced them).
EARLIER_CAPS, EARLIER_RULE = {"max_wall_s": 10800.0, "max_model_calls": 832, "max_cost_usd": 10.0}, \
    "max(3 L*, L* + 100 m)"


@pytest.fixture
def machine(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    return path


NO_REPORT, UNREADABLE = "(no report.json)", "(unreadable report.json)"     # FakeRuns.status: what report.json is


class FakeRuns:
    """The run executor of the tests: writes what a run leaves (report.json with its config_sha256 and its RunSpec's
    caps, the scored record and its scoring meta with the run rules' caps) under the machine's experiments folder and
    returns the exit status ``plan(argv)`` gives (default 0, a valid record costing ``usd``)."""

    def __init__(self, experiments: Path, usd=0.25, plan=None):
        self.experiments, self.usd, self.plan, self.calls = experiments, usd, plan or (lambda argv, n: 0), []
        self.variant, self.perception = "v1", None       # what the runs' config and perception are, per harness
        self.caps, self.rule = dict(COMPARISON_CAPS), WALK_CAP_RULE      # the fixed caps and walk cap rule they run
        self.counts = WALK_CAP_COUNTS        # what their run rules name as the walk cap's count (None: nothing)
        self.code = None                     # the code_sha256 its records carry (and the resume check resolves)
        self.rig = None                      # rig(argv, n): the rig_sha256 a run's record carries (None: none)
        self.status = None                   # status(argv, n): report.json's status (None: as below; NO_REPORT: no
                                             # report.json; UNREADABLE: one that is not JSON), the record kept

    def config(self, harness):
        """The config_sha256 a run of ``harness`` records (and the sweep's resume check resolves)."""
        return hashlib.sha256(f"{harness}/{self.variant}".encode()).hexdigest()

    def cap_table(self):
        """The cap table its runs run under (and the sweep's resume check resolves)."""
        return cap_table(self.caps, self.rule)

    def __call__(self, argv):
        self.calls.append(argv)
        get = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
        code = self.plan(argv, len(self.calls))
        if code in (75, 2, "interrupt"):
            if code == "interrupt":
                raise KeyboardInterrupt
            return code
        run_dir = self.experiments / "runs" / get["--harness"] / get["--name"]
        (run_dir / "evaluation").mkdir(parents=True)
        mode = get.get("--mode")
        caps = {**self.caps, "max_walk_m": 152.33}       # the RunSpec's four, the walk cap its episode's own
        report = {"status": "COMPLETED" if mode == "full" else "PLACEMENT_ONLY_OK",
                  "config": {"mode": mode, "caps": caps, "walk_cap_rule": self.rule},
                  "config_sha256": self.config(get["--harness"]),
                  "wall_s": 100.0, "method_command": ["x"], "method_result": {"usage": {"calls": 1,
                                                                                      "cost_usd": self.usd}}}
        status = self.status and self.status(argv, len(self.calls))
        if status not in (None, NO_REPORT, UNREADABLE):
            report["status"] = status
        if status != NO_REPORT:
            (run_dir / "report.json").write_text("{not json" if status == UNREADABLE else json.dumps(report))
        if (code == 0 or status is not None) and mode == "full":      # a run given a status is scored, as the
            rec = score.new_record(method=get["--harness"], episode_id=get["--episode"], run_id=get["--name"], seed=0,
                                   setting="U", map_level="L2", episode_set_key="es-" + "7" * 16, area="C",
                                   body=get.get("--body", "point"),
                                   identity={"config_sha256": self.config(get["--harness"]),
                                             "perception_sha256": self.perception,
                                             "rig_sha256": self.rig and self.rig(argv, len(self.calls))},
                                   code_sha256=self.code)
            rec["cost"]["usd_list_equiv"] = self.usd
            (run_dir / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
            rules = {"episode_caps": {**caps, "max_sim_time_s": None}, "walk_cap_rule": self.rule,
                     **({} if self.counts is None else {"walk_cap_counts": self.counts})}
            (run_dir / "evaluation" / "episode_scoring.json").write_text(json.dumps(   # a meta names its scorer
                {"scorer": score.SCORER_VERSION, "sha256": "s" * 64, "params": {"run_rules": rules}}))
        return code


@pytest.fixture
def fake(machine, tmp_path, monkeypatch):
    runs = FakeRuns(tmp_path / "experiments")
    monkeypatch.setattr(sweep, "subprocess_executor", runs)
    monkeypatch.setattr(sweep, "planned_run", lambda harness, episode, options, machine: {
        "config_sha256": runs.config(harness), "cap_table": runs.cap_table(), "code_sha256": runs.code})
    return runs


def sweep_sleeps(monkeypatch, sleep):
    """The sweep's own GPU wait sleeps with ``sleep``: only the ``time`` the sweep module reads is replaced (its
    ``monotonic`` kept), never ``time.sleep`` itself, which ``subprocess`` polls with while a harness answers
    ``describe`` (``designs._ask``): patched globally, those polls landed in a test's list of waits whenever that
    answer was not yet cached in the process."""
    monkeypatch.setattr(sweep, "time", types.SimpleNamespace(sleep=sleep, monotonic=time.monotonic))


def _sweep(machine, manifest, *extra, paid=True, usd="10"):
    """``sweep run``; ``paid``: with --allow-model-calls and, unless ``usd`` is None, --max-total-usd ``usd``."""
    argv = ["sweep", "run", *DIAG, "--harness", "mapgpt", "--harness", "mip_nav", "--episodes", EPS, "--repeats", "2",
            "--manifest", str(manifest), "--machine", str(machine), "--mode", "full", "--model", "navigator=m1"]
    if paid:
        argv += ["--allow-model-calls"] + ([] if usd is None else ["--max-total-usd", usd])
    return main(argv + list(extra))


def _refused(capsys, code, words):
    assert code == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and words in err and err.count("\n") == 1, err


def test_plan_lists_the_runs_and_estimates_from_earlier_runs(machine, fake, tmp_path, capsys):
    fake(["run", "--harness", "mapgpt", "--episode", "e", "--name", "old1", "--mode", "full"])
    fake.usd = 0.75
    fake(["run", "--harness", "mapgpt", "--episode", "e", "--name", "old2", "--mode", "full"])
    fake.calls.clear()
    argv = ["sweep", "plan", *DIAG, "--harness", "mapgpt", "--harness", "mip_nav", "--episodes", EPS, "--repeats", "3",
            "--machine", str(machine), "--mode", "full", "--model", "navigator=m1"]
    assert main(argv) == 0
    text = capsys.readouterr().out
    assert "12 runs (2 harness(es) x 2 episode(s) x 3 repeat(s)), mode full, PAID" in text
    assert "--mode full --model navigator=m1" in text
    gpt, nav = fake.config("mapgpt")[:12], fake.config("mip_nav")[:12]
    assert (f"mapgpt: 6 runs, config {gpt}; estimate from 2 earlier run(s) of this config: 3.00 USD (mean 0.500 "
            "USD/run, n=2)") in text
    assert "0.17 h (mean 100 s/run, n=2)" in text
    assert f"mip_nav: 6 runs, config {nav}; estimate: no earlier runs of mode full and this config" in text
    assert main(argv + ["--json"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert [r["key"] for r in doc["plan"]["runs"][:3]] == ["mapgpt/area_C-L2-dev-0029/r0", "mip_nav/area_C-L2-dev-0029/r0",
                                                            "mapgpt/area_C-L2-dev-0030/r0"]
    assert doc["estimates"]["mapgpt"]["earlier"] == {"n": 2, "mean_usd": 0.5, "n_cost": 2, "mean_wall_s": 100.0,
                                                  "n_wall": 2, "n_other_config": 0, "n_other_caps": 0}
    assert doc["estimates"]["mapgpt"]["config_sha256"] == fake.config("mapgpt")
    assert doc["estimates"]["mapgpt"]["cap_table"] == {**COMPARISON_CAPS, "walk_cap_rule": WALK_CAP_RULE,
                                                    "walk_cap_counts": WALK_CAP_COUNTS}
    assert not fake.calls and not list(tmp_path.glob("*.json.tmp"))     # the plan runs and writes nothing


def test_episodes_from_a_file(machine, fake, tmp_path, capsys):
    f = tmp_path / "eps.txt"
    f.write_text("# dev\narea_C-L2-dev-0029\n\narea_C-L2-dev-0030  # second\n")
    assert main(["sweep", "plan", *DIAG, "--harness", "mapgpt", "--episodes", f"@{f}", "--repeats", "1", "--machine",
                 str(machine), "--mode", "placement", "--json"]) == 0
    assert json.loads(capsys.readouterr().out)["plan"]["episodes"] == ["area_C-L2-dev-0029", "area_C-L2-dev-0030"]


def test_the_estimate_counts_only_earlier_runs_of_the_plans_config(machine, fake, capsys):
    """A run of another harness config (another prompt set, model, effort, budget or option: here another variant) is
    no evidence of this config's cost, nor is a run whose report.json names none: the estimate leaves them out and
    says how many it left out."""
    fake.variant, fake.usd = "v0", 4.0                       # an earlier version's run, dearer
    fake(["run", "--harness", "mapgpt", "--episode", "e", "--name", "old", "--mode", "full"])
    fake.variant, fake.usd = "v1", 0.5
    fake(["run", "--harness", "mapgpt", "--episode", "e", "--name", "new", "--mode", "full"])
    argv = ["sweep", "plan", *DIAG, "--harness", "mapgpt", "--episodes", EPS, "--repeats", "1", "--machine",
            str(machine), "--mode", "full", "--model", "navigator=m1"]
    assert main(argv) == 0
    assert (f"mapgpt: 2 runs, config {fake.config('mapgpt')[:12]}; estimate from 1 earlier run(s) of this config: 1.00 USD "
            "(mean 0.500 USD/run, n=1); 0.06 h (mean 100 s/run, n=1); 1 earlier run(s) of another config left "
            "out") in capsys.readouterr().out
    report = fake.experiments / "runs" / "mapgpt" / "new" / "report.json"
    report.write_text(json.dumps({k: v for k, v in json.loads(report.read_text()).items() if k != "config_sha256"}))
    assert main(argv) == 0
    assert (f"mapgpt: 2 runs, config {fake.config('mapgpt')[:12]}; estimate: no earlier runs of mode full and this config; "
            "2 earlier run(s) of another config left out") in capsys.readouterr().out


def test_the_estimate_counts_only_earlier_runs_of_the_plans_cap_table(machine, fake, capsys):
    """An earlier run of the plan's config made under another cap table (mapnav_eval 0.11.0's, $10 and 3 h) is no
    evidence of a run's cost under this table's (owner decision O42, $5 and 1 h), nor is one whose report.json records
    no caps: the estimate leaves them out and says how many it left out."""
    fake.caps, fake.rule, fake.usd = dict(EARLIER_CAPS), EARLIER_RULE, 4.0
    fake(["run", "--harness", "mapgpt", "--episode", "e", "--name", "old", "--mode", "full"])
    fake.caps, fake.rule, fake.usd = dict(COMPARISON_CAPS), WALK_CAP_RULE, 0.5
    fake(["run", "--harness", "mapgpt", "--episode", "e", "--name", "new", "--mode", "full"])
    argv = ["sweep", "plan", *DIAG, "--harness", "mapgpt", "--episodes", EPS, "--repeats", "1", "--machine",
            str(machine), "--mode", "full", "--model", "navigator=m1"]
    assert main(argv) == 0
    assert (f"mapgpt: 2 runs, config {fake.config('mapgpt')[:12]}; estimate from 1 earlier run(s) of this config: 1.00 USD "
            "(mean 0.500 USD/run, n=1); 0.06 h (mean 100 s/run, n=1); 1 earlier run(s) of this config under another "
            "cap table left out") in capsys.readouterr().out
    assert main(argv + ["--json"]) == 0
    earlier = json.loads(capsys.readouterr().out)["estimates"]["mapgpt"]["earlier"]
    assert (earlier["n"], earlier["n_other_config"], earlier["n_other_caps"]) == (1, 0, 1)
    report = fake.experiments / "runs" / "mapgpt" / "new" / "report.json"
    doc = json.loads(report.read_text())
    report.write_text(json.dumps({**doc, "config": {"mode": "full"}}))           # a run that recorded no caps
    assert main(argv) == 0
    assert (f"mapgpt: 2 runs, config {fake.config('mapgpt')[:12]}; estimate: no earlier runs of mode full and this config; "
            "2 earlier run(s) of this config under another cap table left out") in capsys.readouterr().out
    off = cap_table({}, None)                     # caps not recorded are not caps switched off: never evidence
    assert sweep.earlier_runs(fake.experiments, "mapgpt", "full", [fake.config("mapgpt")], off)["n_other_caps"] == 2


def test_a_plan_whose_runs_would_be_refused_is_refused(machine, fake, monkeypatch, capsys):
    """The plan names each harness's config, the one its runs would record, so a harness whose runs ./mapnav run
    would refuse is refused in one line, as a ladder's plan is."""
    def refused(harness, episode, options, machine):
        raise ValueError("area mlX is not prepared on this machine:\n  ./mapnav area prepare mlX")
    monkeypatch.setattr(sweep, "planned_run", refused)
    _refused(capsys, main(["sweep", "plan", *DIAG, "--harness", "mapgpt", "--episodes", EPS, "--repeats", "1",
                           "--machine", str(machine), "--mode", "full"]),
             "mapgpt: its runs would be refused: area mlX is not prepared on this machine: ./mapnav area prepare mlX")


def test_a_sweep_runs_each_run_and_records_it_in_the_manifest(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    assert _sweep(machine, manifest) == 0
    doc = json.loads(manifest.read_text())
    assert doc["schema"] == sweep.MANIFEST_SCHEMA and doc["plan"]["repeats"] == 2 and doc["max_total_usd"] == 10.0
    assert len(fake.calls) == 8 and [r["status"] for r in doc["runs"]] == ["done"] * 8
    first = fake.calls[0]
    assert first[:7] == ["run", "--harness", "mapgpt", "--episode", "area_C-L2-dev-0029", "--repeat", "0"]
    assert first[7] == "--name" and first[9:] == [*DIAG, "--mode", "full", "--model", "navigator=m1",
                                                  "--allow-model-calls", "--machine", str(machine)]
    run = doc["runs"][0]
    assert run["exit_status"] == 0 and run["usd_list_equiv"] == 0.25 and run["wall_s"] == 100.0
    assert run["start_utc"] and run["end_utc"] and Path(run["run_dir"]).name == first[8]
    assert (Path(run["run_dir"]) / "evaluation" / "episode_record.json").exists()
    assert "8/8 runs done, 2.0000 USD" in capsys.readouterr().out


def test_resume_skips_done_runs_and_retries_failed_only_when_asked(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0                  # the second run ends without a record
    assert _sweep(machine, manifest) == 1
    assert [r["status"] for r in json.loads(manifest.read_text())["runs"]].count("failed") == 1
    fake.calls.clear()
    assert _sweep(machine, manifest) == 1                            # nothing reruns silently
    assert fake.calls == []
    assert "failed runs not retried (add --retry-failed): mip_nav/area_C-L2-dev-0029/r0" in capsys.readouterr().out
    assert _sweep(machine, manifest, "--retry-failed") == 0
    assert len(fake.calls) == 1 and fake.calls[0][2] == "mip_nav" and fake.calls[0][8].endswith("-a2")
    runs = json.loads(manifest.read_text())["runs"]
    assert all(r["status"] == "done" for r in runs) and len(runs[1]["attempts"]) == 2


def test_a_done_run_whose_record_is_gone_is_not_taken_as_done(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    assert _sweep(machine, manifest) == 0
    gone = Path(json.loads(manifest.read_text())["runs"][3]["run_dir"]) / "evaluation" / "episode_record.json"
    gone.write_text(json.dumps({"schema_version": "bogus"}))         # there, but not a valid record
    fake.calls.clear()
    assert _sweep(machine, manifest) == 1 and fake.calls == []
    assert "marked done, but its record" in capsys.readouterr().out


def test_the_money_stop(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    fake.usd = 0.4
    _refused(capsys, _sweep(machine, manifest, usd="1.0"), "reaches --max-total-usd 1.0")
    doc = json.loads(manifest.read_text())
    assert len(fake.calls) == 3                                      # 0.4, 0.8, 1.2: the fourth is not started
    assert [r["status"] for r in doc["runs"]][:4] == ["done", "done", "done", "pending"]
    assert doc["stops"][0]["before"] == "mip_nav/area_C-L2-dev-0030/r0"
    fake.calls.clear()                                              # resumed with the same limit: still stopped
    _refused(capsys, _sweep(machine, manifest, usd="1.0"), "reaches --max-total-usd")
    assert fake.calls == []


def test_an_unknown_cost_stops_a_paid_sweep_unless_counted(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    fake.usd = None
    _refused(capsys, _sweep(machine, manifest), "is unknown")
    assert len(fake.calls) == 1
    assert _sweep(machine, manifest, "--count-unknown-usd", "1.0") == 0
    assert len(fake.calls) == 8


def test_a_paid_sweep_needs_the_approval_and_no_limit(machine, fake, tmp_path, capsys):
    """A paid sweep needs --allow-model-calls (the owner's yes, O5); --max-total-usd is optional (owner decision O46):
    without it the sweep runs."""
    base = ["sweep", "run", *DIAG, "--harness", "mapgpt", "--episodes", EPS, "--repeats", "1", "--manifest",
            str(tmp_path / "m.json"), "--machine", str(machine), "--mode", "full"]
    _refused(capsys, main(base + ["--max-total-usd", "5"]), "needs --allow-model-calls")
    _refused(capsys, main(base), "needs --allow-model-calls")
    assert fake.calls == [] and not (tmp_path / "m.json").exists()
    assert main(base + ["--allow-model-calls"]) == 0 and len(fake.calls) == 2
    assert json.loads((tmp_path / "m.json").read_text())["max_total_usd"] is None


def test_without_a_limit_there_is_no_money_stop(machine, fake, tmp_path, capsys):
    """Owner decision O46: without --max-total-usd nothing stops a paid sweep for money (each run's cost cap bounds
    it); every cost is still recorded."""
    fake.usd = 4.0
    assert _sweep(machine, tmp_path / "m.json", usd=None) == 0 and len(fake.calls) == 8
    assert "8/8 runs done, 32.0000 USD" in capsys.readouterr().out


def test_without_a_limit_a_cost_nothing_tells_holds_nothing(machine, fake, tmp_path):
    fake.usd = None
    assert _sweep(machine, tmp_path / "m.json", usd=None) == 0 and len(fake.calls) == 8


def test_a_full_sweep_of_designs_with_no_model_role_is_free(machine, fake, tmp_path, capsys):
    """The reference bounds declare no model role: their full sweep is free (no --allow-model-calls, no
    --max-total-usd), as their runs need neither; with a harness that has one it is paid again."""
    base = ["sweep", "run", *DIAG, "--harness", "random_walk", "--harness", "oracle_route", "--episodes", EPS,
            "--repeats", "1", "--manifest", str(tmp_path / "m.json"), "--machine", str(machine), "--mode", "full"]
    assert main(base) == 0, capsys.readouterr()
    assert len(fake.calls) == 4 and all("--allow-model-calls" not in argv for argv in fake.calls)
    assert json.loads((tmp_path / "m.json").read_text())["plan"]["paid"] is False
    plan = ["sweep", "plan", *DIAG, "--harness", "random_walk", "--episodes", EPS, "--repeats", "1", "--machine",
            str(machine), "--mode", "full"]
    assert main(plan) == 0 and "mode full, free" in capsys.readouterr().out
    mixed = ["sweep", "run", *DIAG, "--harness", "random_walk", "--harness", "mapgpt", "--episodes", EPS,
             "--repeats", "1", "--manifest", str(tmp_path / "m2.json"), "--machine", str(machine), "--mode", "full"]
    _refused(capsys, main(mixed), "needs --allow-model-calls")


@pytest.mark.parametrize("extra, words", [
    (["--episode", "x"], "the sweep sets --episode itself"),
    (["--name=x"], "the sweep sets --name itself"),
    (["--repeat", "1"], "the sweep sets --repeat itself"),
    (["--rerun-of", "x"], "never to a sweep"),          # one re-run of one class-D episode (reruns), never many
])
def test_flags_the_sweep_owns_are_refused_as_run_options(machine, fake, tmp_path, capsys, extra, words):
    _refused(capsys, _sweep(machine, tmp_path / "m.json", *extra), words)


def test_a_dry_run_sweep_and_bad_repeats_are_refused(machine, fake, tmp_path, capsys):
    base = ["sweep", "plan", *DIAG, "--harness", "mapgpt", "--episodes", EPS, "--machine", str(machine)]
    _refused(capsys, main(base + ["--repeats", "1"]), "not dry-run")
    _refused(capsys, main(base + ["--repeats", "0", "--mode", "placement"]), "--repeats must be 1 or more")
    _refused(capsys, main(base + ["--repeats", "1", "--mode", "placement", "--episodes", "a,a"]), "an episode twice")


@pytest.mark.parametrize("purpose", [None, "comparison"])
def test_a_comparison_sweep_is_refused_by_r3(machine, fake, tmp_path, capsys, purpose):
    """No comparison sweep yet (owner decision R3), and a run's default purpose is comparison: a sweep that names no
    purpose, or names comparison, is refused before any run or manifest, plan and run alike."""
    words = ["--purpose", purpose] if purpose else []
    for command in ("plan", "run"):
        argv = ["sweep", command, "--harness", "random_walk", "--episodes", EPS, "--repeats", "1", "--machine",
                str(machine), "--mode", "full", *words]
        if command == "run":
            argv += ["--manifest", str(tmp_path / "m.json")]
        _refused(capsys, main(argv), "no comparison sweep yet (owner decision R3)")
    assert not fake.calls and not (tmp_path / "m.json").exists()


def test_a_manifest_of_another_plan_is_refused(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    assert _sweep(machine, manifest) == 0
    _refused(capsys, _sweep(machine, manifest, "--setting", "K"), "holds another sweep (it differs in run_options)")


def test_a_held_gpu_lock_stops_the_sweep_with_75_and_resumes(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 75 if n == 3 else 0
    assert _sweep(machine, manifest) == 75
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and "GPU lock is held; resume with the same command" in err
    doc = json.loads(manifest.read_text())
    assert [r["status"] for r in doc["runs"]][:4] == ["done", "done", "busy", "pending"]
    assert _sweep(machine, manifest) == 0                            # resumed: the busy run is run again
    assert len(fake.calls) == 9


def test_wait_gpu_waits_and_retries_the_run(machine, fake, tmp_path, capsys, monkeypatch):
    waits = []
    sweep_sleeps(monkeypatch, waits.append)
    fake.plan = lambda argv, n: 75 if n in (2, 3) else 0
    assert _sweep(machine, tmp_path / "m.json", "--wait-gpu", "30") == 0
    assert waits == [30.0, 30.0] and len(fake.calls) == 10
    assert fake.calls[1][2:5] == fake.calls[3][2:5]                  # the same run, retried
    assert "waiting 30 s, then retrying" in capsys.readouterr().out


def test_ctrl_c_leaves_the_manifest_consistent_and_resumable(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: "interrupt" if n == 2 else 0
    assert _sweep(machine, manifest) == sweep.EXIT_INTERRUPTED
    doc = json.loads(manifest.read_text())
    assert [r["status"] for r in doc["runs"]][:3] == ["done", "interrupted", "pending"]
    assert not list(tmp_path.glob("*.tmp"))
    assert _sweep(machine, manifest) == 0
    assert "interrupted before; running it again" in capsys.readouterr().out


def test_a_refused_run_stops_the_sweep(machine, fake, tmp_path, capsys):
    fake.plan = lambda argv, n: 2
    _refused(capsys, _sweep(machine, tmp_path / "m.json"), "every run of this sweep would be")
    assert len(fake.calls) == 1


def test_a_sweep_resumed_under_another_config_is_refused_before_any_run(machine, fake, tmp_path, capsys):
    """Owner decision C4: a changed --variant file (or flag) between two halves of a sweep would mix configs in one
    row; the resumed sweep refuses before it starts a run."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: "interrupt" if n == 3 else 0
    assert _sweep(machine, manifest) == sweep.EXIT_INTERRUPTED
    fake.calls.clear()
    fake.variant = "v2"
    _refused(capsys, _sweep(machine, manifest), "a resumed sweep under another config: mapgpt's done runs ran")
    assert fake.calls == []
    fake.variant, fake.plan = "v1", (lambda argv, n: 0)            # the config restored: the sweep goes on
    assert _sweep(machine, manifest) == 0 and len(fake.calls) == 6


def test_a_sweep_resumed_under_another_cap_table_is_refused_before_any_run(machine, fake, tmp_path, capsys):
    """Owner decisions R5 and O42: a sweep whose first runs ran under mapnav_eval 0.11.0's cap table, resumed with the
    same run options after the release of O42's (its runs would now run under 1 h, 600 calls, $5 and max(2 L*, L* +
    100 m)), would mix two tables in one row; the resumed sweep refuses before it starts a run, naming both."""
    manifest = tmp_path / "m.json"
    fake.caps, fake.rule = dict(EARLIER_CAPS), EARLIER_RULE
    fake.plan = lambda argv, n: "interrupt" if n == 3 else 0
    assert _sweep(machine, manifest) == sweep.EXIT_INTERRUPTED
    fake.calls.clear()
    fake.caps, fake.rule, fake.plan = dict(COMPARISON_CAPS), WALK_CAP_RULE, (lambda argv, n: 0)
    _refused(capsys, _sweep(machine, manifest), "a resumed sweep under another cap table: mapgpt's done runs ran under "
             "max_wall_s 10800, max_model_calls 832, max_cost_usd 10, walk_cap_rule max(3 L*, L* + 100 m), "
             "walk_cap_counts true_path, its runs would now run under max_wall_s 5400, max_model_calls 600, "
             "max_cost_usd 5, walk_cap_rule max(2 L*, L* + 100 m), walk_cap_counts true_path")
    assert fake.calls == []
    fake.caps, fake.rule = dict(EARLIER_CAPS), EARLIER_RULE           # under its own table it goes on
    assert _sweep(machine, manifest) == 0 and len(fake.calls) == 6


def test_a_sweep_resumed_after_its_runs_counted_the_odometer_is_refused_before_any_run(machine, fake, tmp_path, capsys):
    """Owner decision O68: runs whose run rules name nothing counted the odometer, so a sweep resumed under a release
    that counts the true path would mix two cap tables in one row, at the same numbers and rule: it refuses before it
    starts a run."""
    manifest = tmp_path / "m.json"
    fake.counts = None
    fake.plan = lambda argv, n: "interrupt" if n == 3 else 0
    assert _sweep(machine, manifest) == sweep.EXIT_INTERRUPTED
    fake.calls.clear()
    fake.plan = lambda argv, n: 0
    _refused(capsys, _sweep(machine, manifest), "a resumed sweep under another cap table: mapgpt's done runs ran under "
             "max_wall_s 5400, max_model_calls 600, max_cost_usd 5, walk_cap_rule max(2 L*, L* + 100 m), walk_cap_counts "
             "not recorded (the odometer), its runs would now run under")
    assert fake.calls == []


def test_a_sweep_resumed_under_another_code_is_refused_before_any_run(machine, fake, tmp_path, capsys):
    """Owner decision O59: a change to the harness or the framework between two halves of a sweep makes its later runs
    another condition; the resumed sweep refuses before it starts a run, naming both codes."""
    manifest = tmp_path / "m.json"
    fake.code, fake.plan = "1" * 64, (lambda argv, n: "interrupt" if n == 3 else 0)
    assert _sweep(machine, manifest) == sweep.EXIT_INTERRUPTED
    fake.calls.clear()
    fake.code, fake.plan = "2" * 64, (lambda argv, n: 0)
    _refused(capsys, _sweep(machine, manifest), f"a resumed sweep under another code: mapgpt's done runs ran code "
             f"{'1' * 64}, its method's folders now hash to {'2' * 64}")
    assert fake.calls == []
    fake.code = "1" * 64                                              # the code restored: the sweep goes on
    assert _sweep(machine, manifest) == 0 and len(fake.calls) == 6


def test_a_run_of_another_code_than_its_row_fails_and_stops_the_sweep(machine, fake, tmp_path, capsys):
    """A run whose record is another condition than its harness's done runs (its code changed under the sweep) does
    not join their row: marked failed, both conditions named, and the sweep stops."""
    manifest = tmp_path / "m.json"
    real = fake.plan

    def plan(argv, n):
        fake.code = "2" * 64 if n == 3 else "1" * 64                  # the third run ran another code
        return real(argv, n)
    fake.plan = plan
    _refused(capsys, _sweep(machine, manifest), "its record does not join its row")
    doc = json.loads(manifest.read_text())
    assert [r["status"] for r in doc["runs"]][:4] == ["done", "done", "failed", "pending"]
    assert "runs of this sweep are 2 conditions" in doc["runs"][2]["attempts"][0]["identity_refused"]


def test_a_run_whose_record_does_not_join_its_row_fails_and_stops_the_sweep(machine, fake, tmp_path, capsys):
    manifest = tmp_path / "m.json"
    real = fake.plan

    def plan(argv, n):
        fake.perception = "e" * 64 if n == 3 else None              # the third run's perception differs
        return real(argv, n)
    fake.plan = plan
    _refused(capsys, _sweep(machine, manifest), "its record does not join its row")
    doc = json.loads(manifest.read_text())
    assert [r["status"] for r in doc["runs"]][:4] == ["done", "done", "failed", "pending"]
    assert "perception_sha256" in doc["runs"][2]["attempts"][0]["identity_refused"] and len(fake.calls) == 3


def test_the_planned_run_is_the_config_and_cap_table_the_run_would_record(machine, tmp_path):
    """The resume check's config_sha256, cap table and code come from the run's own resolution (``./mapnav run`` in
    this process): a changed variant file changes the config, --caps that change a fixed cap change the table, and the
    code is the hash of the folders the run would record (``episode.method_identity``)."""
    from mapnav_runner import machine as machine_mod
    from mapnav_agent import harness_config as hc
    m = machine_mod.load(str(machine))
    variant = tmp_path / "v.json"
    variant.write_text(json.dumps({"schema": hc.SCHEMA, "harness": "mip_nav", "budgets": {"max_step_actions": 6}}))
    options = ["--mode", "full", "--model", "navigator=claude-opus-5-5",
               "--variant", str(variant)]
    first = sweep.planned_run("mip_nav", "area_C-L2-dev-0029", options, m)
    from mapnav_runner.__main__ import run_spec
    assert first["config_sha256"] == run_spec(["--harness", "mip_nav", "--episode", "area_C-L2-dev-0029", *options],
                                              m).harness_config["config_sha256"]
    assert first["cap_table"] == {**COMPARISON_CAPS, "walk_cap_rule": WALK_CAP_RULE, "walk_cap_counts": WALK_CAP_COUNTS}
    from mapnav_runner import designs
    from mapnav_runner.episode import method_identity
    assert first["code_sha256"] == method_identity(designs.get("mip_nav"))["code_sha256"]
    dearer = sweep.planned_run("mip_nav", "area_C-L2-dev-0029", [*options, "--caps", '{"max_cost_usd": 10}'], m)
    assert dearer["cap_table"] == {**COMPARISON_CAPS, "max_cost_usd": 10, "walk_cap_rule": WALK_CAP_RULE,
                                   "walk_cap_counts": WALK_CAP_COUNTS}
    variant.write_text(json.dumps({"schema": hc.SCHEMA, "harness": "mip_nav", "budgets": {"max_step_actions": 7}}))
    assert sweep.planned_run("mip_nav", "area_C-L2-dev-0029", options, m)["config_sha256"] != first["config_sha256"]
    with pytest.raises(ValueError):
        sweep.planned_run("mip_nav", "area_C-L2-dev-0029", [*options, "--variant", str(tmp_path / "none.json")], m)


# ----- a run killed before its report --------------------------------------------------------------------------------
def test_a_run_folder_without_its_report_may_have_spent(tmp_path):
    """A run killed before its report.json (its process killed): its method may have started, and its cost is the
    method's own result.json usage when there is one, else unknown; a run that left no folder started nothing."""
    run = tmp_path / "run"
    (run / "method").mkdir(parents=True)
    assert sweep.run_outcome(run, "full") == {"done": False, "usd_list_equiv": None, "method_started": True,
                                               "report_wall_s": None}
    (run / "method" / "result.json").write_text(json.dumps({"usage_by_role": {"navigator": {"calls": 3,
                                                                                            "cost_usd": 9.5}}}))
    assert sweep.run_outcome(run, "full")["usd_list_equiv"] == 9.5
    assert sweep.run_outcome(tmp_path / "never", "full")["method_started"] is False
    manifest = {"runs": [{"attempts": [{"name": "a", "usd_list_equiv": None, "method_started": True}]}]}
    assert sweep.spent(manifest, None) == (0.0, ["a"]) and sweep.spent(manifest, 2.0) == (2.0, [])


def test_a_report_without_the_methods_result_is_costed_from_the_methods_own_result(tmp_path):
    """Ctrl-C before a trip's end: the runner writes report.json without method_result (it sets it once the trip has
    ended), and the method, which ends its trip interrupted, writes its result.json with its usage: that usage is the
    run's cost. A report.json's own method_result comes first."""
    run = tmp_path / "run"
    (run / "method").mkdir(parents=True)
    (run / "method" / "result.json").write_text(json.dumps({"usage": {"calls": 2, "cost_usd": 0.75}}))
    (run / "report.json").write_text(json.dumps({"status": "started", "method_command": ["x"]}))
    assert sweep.run_outcome(run, "full") == {"done": False, "usd_list_equiv": 0.75, "method_started": True,
                                               "report_wall_s": None}
    (run / "report.json").write_text(json.dumps({"status": "METHOD_FAILED", "method_command": ["x"],
                                                 "method_result": {"usage": {"calls": 1, "cost_usd": 0.25}}}))
    assert sweep.run_outcome(run, "full")["usd_list_equiv"] == 0.25


class _Child:
    """A stand-in for the run's process: ``waits`` gives what each wait does (an exit status, or an exception)."""

    def __init__(self, waits):
        self.waits, self.killed, self.timeouts = list(waits), False, []

    def wait(self, timeout=None):
        self.timeouts.append(timeout)
        step = self.waits.pop(0)
        if isinstance(step, BaseException):
            raise step
        return step

    def kill(self):
        self.killed = True


@pytest.mark.parametrize("waits, killed", [
    ([KeyboardInterrupt(), 0], False),                                  # the run ends its records in time
    ([KeyboardInterrupt(), sweep.subprocess.TimeoutExpired("run", 1), 0], True),          # the time is up
    ([KeyboardInterrupt(), KeyboardInterrupt(), 0], True),              # a second Ctrl-C
])
def test_ctrl_c_gives_the_run_time_to_end_its_records_before_it_is_killed(monkeypatch, capsys, waits, killed):
    child = _Child(waits)
    monkeypatch.setattr(sweep.subprocess, "Popen", lambda argv: child)
    with pytest.raises(KeyboardInterrupt):
        sweep.subprocess_executor(["run"])
    assert child.timeouts[:2] == [None, sweep.INTERRUPT_GRACE_S] and child.killed is killed
    assert "waiting up to 300 s for the run to end its records" in capsys.readouterr().err


def test_a_done_run_whose_record_names_no_run_stops_the_sweep_in_one_line(machine, fake, tmp_path, capsys,
                                                                          monkeypatch):
    """A record whose run id is "" (a string, as the schema allows) is refused by the meta index (round 1 fixes); the
    sweep says so in one line, never a traceback: mid-sweep, the run that wrote it fails and the sweep stops; resumed,
    a done run's such record refuses before any run. Control: the same sweep without it resumes and ends 0."""
    def blank(n):
        def executor(argv):
            code = fake(argv)
            if len(fake.calls) == n:
                get = {argv[i]: argv[i + 1] for i in range(len(argv) - 1) if argv[i].startswith("--")}
                path = fake.experiments / "runs" / get["--harness"] / get["--name"] / "evaluation" / "episode_record.json"
                rec = json.loads(path.read_text())
                rec["ids"]["run_id"] = ""
                path.write_text(json.dumps(rec))
            return code
        return executor
    monkeypatch.setattr(sweep, "subprocess_executor", blank(3))
    _refused(capsys, _sweep(machine, tmp_path / "a.json"), 'its record does not join its row: ')
    assert len(fake.calls) == 3
    fake.calls.clear()
    monkeypatch.setattr(sweep, "subprocess_executor", fake)
    machine = tmp_path / "machine2.json"                                # a second experiments folder: new run names
    machine.write_text(json.dumps({"experiments": str(tmp_path / "experiments2")}))
    fake.experiments = tmp_path / "experiments2"
    manifest = tmp_path / "b.json"
    fake.plan = lambda argv, n: "interrupt" if n == 3 else 0
    assert _sweep(machine, manifest) == sweep.EXIT_INTERRUPTED
    done = [r for r in json.loads(manifest.read_text())["runs"] if r["status"] == "done"]
    path = Path(done[0]["run_dir"]) / "evaluation" / "episode_record.json"
    rec = json.loads(path.read_text())
    fake.calls.clear()
    fake.plan = lambda argv, n: 0
    path.write_text(json.dumps({**rec, "ids": {**rec["ids"], "run_id": ""}}))
    _refused(capsys, _sweep(machine, manifest), f'{path}: its ids.run_id is "", not a run id')
    assert fake.calls == []
    path.write_text(json.dumps(rec))                                   # control: restored, the sweep goes on
    assert _sweep(machine, manifest) == 0


# ----- --stop-on-failed (round 3 T13) -------------------------------------------------------------------------------
FIVE = ",".join(f"area_C-L2-dev-{n:04d}" for n in range(29, 34))     # one harness x five episodes: five runs


def _five(machine, manifest, *extra):
    """``sweep run`` of five paid runs (mapgpt over FIVE, one repeat), no money stop."""
    return main(["sweep", "run", *DIAG, "--harness", "mapgpt", "--episodes", FIVE, "--repeats", "1", "--manifest",
                 str(manifest), "--machine", str(machine), "--mode", "full", "--model", "navigator=m1",
                 "--allow-model-calls", *extra])


def test_without_stop_on_failed_a_failed_run_does_not_stop_the_sweep(machine, fake, tmp_path, capsys):
    """The base's behaviour, pinned (this test passes at 1738d541 unchanged): the second of five runs fails, all five
    are attempted, the sweep exits 1, no stop is recorded, and the summary (the failed run's cost counted) is the
    last line."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0
    assert _five(machine, manifest) == 1
    doc = json.loads(manifest.read_text())
    assert len(fake.calls) == 5 and [r["status"] for r in doc["runs"]] == ["done", "failed", "done", "done", "done"]
    assert doc["stops"] == []
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 6 and all(": attempt 1 -> " in line for line in lines[:5])
    assert lines[-1].startswith("sweep: 4/5 runs done, 1.2500 USD")


EARLIER_FAILED = ("failed before this invocation's first run (in an earlier invocation, or a done run whose record is "
                  "gone, above), skipped and not stopping it (add --retry-failed to run them again): ")


def test_with_stop_on_failed_the_first_failed_run_stops_the_sweep(machine, fake, tmp_path, capsys):
    """The same sweep with --stop-on-failed: two attempts, the stop recorded after the failed run (its run folder,
    exit status and why), runs three to five still pending, one line naming the run, its folder, its exit status and
    what resumes it, exit 1."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0
    assert _five(machine, manifest, "--stop-on-failed") == 1
    doc = json.loads(manifest.read_text())
    assert len(fake.calls) == 2
    assert [r["status"] for r in doc["runs"]] == ["done", "failed", "pending", "pending", "pending"]
    failed = doc["runs"][1]
    assert len(doc["stops"]) == 1
    stop = doc["stops"][0]
    assert stop["after"] == "mapgpt/area_C-L2-dev-0030/r0" and stop["run_dir"] == failed["run_dir"]
    assert stop["exit_status"] == 1 and stop["utc"] and "before" not in stop
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 3 and lines[-1] == stop["why"]
    assert lines[-1] == (f"mapgpt/area_C-L2-dev-0030/r0 failed (exit 1, no valid record; run folder "
                         f"{failed['run_dir']}): --stop-on-failed stops the sweep, 3 run(s) not started; the same "
                         "command resumes it and skips this run, with --retry-failed it runs this run again")


def test_a_sweep_stopped_at_a_failed_run_resumes_past_it_and_stops_again_at_a_new_failure(machine, fake, tmp_path,
                                                                                         capsys):
    """Resumed with --stop-on-failed: a run failed in an earlier invocation is named before any run starts, skipped,
    and stops nothing (the rule of item 3); a run that fails in this invocation stops it again; with --retry-failed
    the failed runs run first, in the plan's order."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0
    assert _five(machine, manifest, "--stop-on-failed") == 1
    capsys.readouterr()
    fake.plan = lambda argv, n: 1 if n == 4 else 0                  # the resume's second run (the fourth) fails
    assert _five(machine, manifest, "--stop-on-failed") == 1
    doc = json.loads(manifest.read_text())
    assert [c[4] for c in fake.calls[2:]] == ["area_C-L2-dev-0031", "area_C-L2-dev-0032"]      # 0030 not retried
    assert [r["status"] for r in doc["runs"]] == ["done", "failed", "done", "failed", "pending"]
    assert [s["after"] for s in doc["stops"]] == ["mapgpt/area_C-L2-dev-0030/r0", "mapgpt/area_C-L2-dev-0032/r0"]
    lines = capsys.readouterr().out.splitlines()
    assert lines[0] == (f"{EARLIER_FAILED}mapgpt/area_C-L2-dev-0030/r0")
    assert lines[-1].startswith("mapgpt/area_C-L2-dev-0032/r0 failed (exit 1") and "1 run(s) not started" in lines[-1]
    fake.plan = lambda argv, n: 0
    assert _five(machine, manifest, "--stop-on-failed", "--retry-failed") == 0
    assert [c[4] for c in fake.calls[4:]] == ["area_C-L2-dev-0030", "area_C-L2-dev-0032", "area_C-L2-dev-0033"]
    doc = json.loads(manifest.read_text())
    assert [r["status"] for r in doc["runs"]] == ["done"] * 5 and len(doc["stops"]) == 2
    assert "failed before this invocation" not in capsys.readouterr().out       # retried, so not skipped


def test_with_retry_failed_a_retried_run_that_fails_again_stops_the_sweep(machine, fake, tmp_path, capsys):
    """A run failed earlier and retried in this invocation has failed in this invocation: it stops the sweep."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0
    assert _five(machine, manifest, "--stop-on-failed") == 1
    fake.plan = lambda argv, n: 1 if n == 3 else 0                  # the retry, the third call, fails again
    assert _five(machine, manifest, "--stop-on-failed", "--retry-failed") == 1
    doc = json.loads(manifest.read_text())
    assert len(fake.calls) == 3 and fake.calls[2][4] == "area_C-L2-dev-0030" and fake.calls[2][8].endswith("-a2")
    assert [r["status"] for r in doc["runs"]] == ["done", "failed", "pending", "pending", "pending"]
    assert len(doc["runs"][1]["attempts"]) == 2 and len(doc["stops"]) == 2
    assert doc["stops"][1]["run_dir"] == doc["runs"][1]["attempts"][1]["run_dir"]


def test_without_the_flag_a_resume_says_nothing_new_before_its_runs(machine, fake, tmp_path, capsys):
    """Without --stop-on-failed a resume over a failed run prints as the base did: no line before its runs."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0
    assert _five(machine, manifest, "--stop-on-failed") == 1
    capsys.readouterr()
    assert _five(machine, manifest) == 1 and len(fake.calls) == 5
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("mapgpt/area_C-L2-dev-0031/r0: attempt 1 -> ")
    assert lines[-1] == "failed runs not retried (add --retry-failed): mapgpt/area_C-L2-dev-0030/r0"
    assert len(json.loads(manifest.read_text())["stops"]) == 1


@pytest.mark.parametrize("flag", [[], ["--stop-on-failed"]])
def test_a_record_that_does_not_join_its_row_keeps_its_own_stop_with_or_without_the_flag(machine, fake, tmp_path,
                                                                                         capsys, flag):
    manifest = tmp_path / "m.json"
    real = fake.plan

    def plan(argv, n):
        fake.perception = "e" * 64 if n == 3 else None
        return real(argv, n)
    fake.plan = plan
    _refused(capsys, _five(machine, manifest, *flag), "its record does not join its row")
    doc = json.loads(manifest.read_text())
    assert [r["status"] for r in doc["runs"]] == ["done", "done", "failed", "pending", "pending"]
    assert doc["stops"] == [] and len(fake.calls) == 3 and "identity_refused" in doc["runs"][2]["attempts"][0]


# ----- --stop-on-failed: a run that did not complete (round 3 T13, the coordinator's real-process check) -----------
@pytest.mark.parametrize("status", ["METHOD_FAILED", "PROVIDER_FAILED", "WATCHDOG_STALL", "WALL_TIMEOUT",
                                    "SIMULATOR_FAILED", "METHOD_ENDED_BEFORE_INIT", NO_REPORT, UNREADABLE])
def test_with_stop_on_failed_a_scored_run_that_did_not_complete_stops_the_sweep(machine, fake, tmp_path, capsys,
                                                                                status):
    """The second of five full runs leaves a valid record (it is scored: done, in its row) and a report.json whose
    status is not one the runner ends with exit 0 (``scoring.OK_STATUSES``), or no readable report.json: with the flag
    the sweep stops after it (exit 1), its status named in the line and the stops entry; the run stays done."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0                  # the runner exits 1 for such a run (seal)
    fake.status = lambda argv, n: status if n == 2 else None
    assert _five(machine, manifest, "--stop-on-failed") == 1
    doc = json.loads(manifest.read_text())
    assert len(fake.calls) == 2
    assert [r["status"] for r in doc["runs"]] == ["done", "done", "pending", "pending", "pending"]
    shown = repr(status) if status not in (NO_REPORT, UNREADABLE) else "none (no readable report.json)"
    run = doc["runs"][1]
    assert len(doc["stops"]) == 1 and doc["stops"][0]["after"] == run["key"]
    assert doc["stops"][0]["report_status"] == (None if status in (NO_REPORT, UNREADABLE) else status)
    line = capsys.readouterr().out.splitlines()[-1]
    assert line == doc["stops"][0]["why"] == (
        f"{run['key']} did not complete (report.json status {shown}, exit 1; run folder {run['run_dir']}): it is "
        "scored and stays in its row; --stop-on-failed stops the sweep, 3 run(s) not started; the same command "
        "resumes it with the next run")


@pytest.mark.parametrize("status", ["METHOD_FAILED", NO_REPORT])
def test_without_stop_on_failed_a_run_that_did_not_complete_does_not_stop_the_sweep(machine, fake, tmp_path, capsys,
                                                                                     status):
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n == 2 else 0
    fake.status = lambda argv, n: status if n == 2 else None
    assert _five(machine, manifest) == 0 and len(fake.calls) == 5    # the base's exit: a done run sets none
    doc = json.loads(manifest.read_text())
    assert [r["status"] for r in doc["runs"]] == ["done"] * 5 and doc["stops"] == []


@pytest.mark.parametrize("status", ["COMPLETED", "INIT_GATE_FAILED"])
def test_a_run_that_completed_on_its_caps_or_its_gate_does_not_stop_the_sweep(machine, fake, tmp_path, capsys,
                                                                              status):
    """A trip that ends on its own caps or budgets is COMPLETED (an episode end is no error, J3), and one the runner
    stopped at a failed start check is INIT_GATE_FAILED: both are scored outcomes the runner ends with exit 0
    (``scoring.OK_STATUSES``), so neither stops a sweep with the flag. Control: METHOD_FAILED on the same run does
    (the test above)."""
    from mapnav_runner.scoring import OK_STATUSES
    assert status in OK_STATUSES
    manifest = tmp_path / "m.json"
    fake.status = lambda argv, n: status if n == 2 else None
    assert _five(machine, manifest, "--stop-on-failed") == 0 and len(fake.calls) == 5
    assert json.loads(manifest.read_text())["stops"] == []


def test_a_run_that_did_not_complete_in_an_earlier_invocation_stops_nothing_on_a_resume(machine, fake, tmp_path,
                                                                                         capsys):
    """Stopped after a run that did not complete, the same command resumes with the next run: the done run is not
    run again and stops nothing; a later run that does not complete stops the resume again."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 1 if n in (2, 4) else 0
    fake.status = lambda argv, n: "METHOD_FAILED" if n in (2, 4) else None
    assert _five(machine, manifest, "--stop-on-failed") == 1 and len(fake.calls) == 2
    capsys.readouterr()
    assert _five(machine, manifest, "--stop-on-failed") == 1
    assert [c[4] for c in fake.calls[2:]] == ["area_C-L2-dev-0031", "area_C-L2-dev-0032"]
    out = capsys.readouterr().out
    assert "failed before this invocation" not in out and "area_C-L2-dev-0030/r0 did not complete" not in out
    doc = json.loads(manifest.read_text())
    assert [s["after"] for s in doc["stops"]] == ["mapgpt/area_C-L2-dev-0030/r0", "mapgpt/area_C-L2-dev-0032/r0"]
    assert _five(machine, manifest, "--stop-on-failed") == 0 and len(fake.calls) == 5


def test_with_stop_on_failed_a_done_run_whose_record_is_gone_is_named_as_failed_before_the_first_run(machine, fake,
                                                                                                    tmp_path, capsys):
    """A done run whose record vanished becomes failed at the resume's start (as without the flag); with the flag the
    line before any run names it with the words that are true for it, and it stops nothing."""
    manifest = tmp_path / "m.json"
    assert _five(machine, manifest, "--stop-on-failed") == 0
    gone = Path(json.loads(manifest.read_text())["runs"][2]["run_dir"]) / "evaluation" / "episode_record.json"
    gone.unlink()
    capsys.readouterr()
    assert _five(machine, manifest, "--stop-on-failed") == 1 and len(fake.calls) == 5
    lines = capsys.readouterr().out.splitlines()
    assert lines[0].startswith("mapgpt/area_C-L2-dev-0031/r0: marked done, but its record")
    assert lines[1] == f"{EARLIER_FAILED}mapgpt/area_C-L2-dev-0031/r0"
    assert json.loads(manifest.read_text())["stops"] == []


def test_a_ctrl_c_during_the_gpu_wait_leaves_the_run_busy(machine, fake, tmp_path, capsys, monkeypatch):
    """STOP's words: a Ctrl-C while ``--wait-gpu`` waits ends the sweep with 130 and leaves the run busy, not
    interrupted (its attempt ended busy before the wait); the same command runs it again."""
    def interrupt(seconds):
        raise KeyboardInterrupt
    sweep_sleeps(monkeypatch, interrupt)
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: 75 if n == 2 else 0
    assert _five(machine, manifest, "--wait-gpu", "30") == sweep.EXIT_INTERRUPTED
    assert [r["status"] for r in json.loads(manifest.read_text())["runs"]][:3] == ["done", "busy", "pending"]
    assert _five(machine, manifest) == 0 and "busy before; running it again" in capsys.readouterr().out


UNKNOWN_WORDS = ", adding --count-unknown-usd X: the cost of "


@pytest.mark.parametrize("kind", ["failed", "not completed"])
@pytest.mark.parametrize("limit, cost_known", [(True, False), (False, False), (True, True)])
def test_a_stop_after_a_run_of_unknown_cost_says_the_resume_needs_count_unknown_usd(machine, fake, tmp_path, capsys,
                                                                                    kind, limit, cost_known):
    """The second run fails, or does not complete, with an unknown cost (its method started, no usage). Under
    --max-total-usd the same command would refuse (the money stop's unknown cost), so the stop's line and its why say
    the resume needs --count-unknown-usd X, and the resume shows it: refused, then run with it. Without a limit, or
    with the cost known, the line is as before and the same command resumes."""
    manifest = tmp_path / "m.json"
    fake.plan = lambda argv, n: (setattr(fake, "usd", 0.25 if cost_known or n != 2 else None), 1 if n == 2 else 0)[1]
    fake.status = (lambda argv, n: "METHOD_FAILED" if n == 2 else None) if kind == "not completed" else None
    money = ["--max-total-usd", "10"] if limit else []
    assert _five(machine, manifest, "--stop-on-failed", *money) == 1 and len(fake.calls) == 2
    doc = json.loads(manifest.read_text())
    line = capsys.readouterr().out.splitlines()[-1]
    assert line == doc["stops"][0]["why"]
    plain = ("the same command resumes it with the next run" if kind == "not completed" else
             "the same command resumes it and skips this run, with --retry-failed it runs this run again")
    name = doc["runs"][1]["attempts"][0]["name"]
    if limit and not cost_known:
        assert line.endswith(f"{plain}{UNKNOWN_WORDS}{name} is unknown (its method started, no usage recorded), and "
                             "under --max-total-usd 10.0 the resume refuses until each such run is counted at X USD")
        _refused(capsys, _five(machine, manifest, "--stop-on-failed", *money), "--count-unknown-usd X")
        assert len(fake.calls) == 2
        assert _five(machine, manifest, "--stop-on-failed", *money, "--count-unknown-usd", "1") == (
            1 if kind == "failed" else 0)                            # 1: the failed run skipped
    else:
        assert line.endswith(plain) and UNKNOWN_WORDS not in line
        assert _five(machine, manifest, "--stop-on-failed", *money) == (1 if kind == "failed" else 0)
    assert len(fake.calls) == 5
