"""The experiment file (``mapnav_runner.experiment``, fw-3): one file drives plan, run, resume and report, each run one
``./mapnav run``, every finished attempt one row of the file's own results table; R3 (no comparison sweep yet) as
code."""
import hashlib
import json

import pytest
import yaml

from mapnav_runner import experiment, experiment_axes, sweep
from mapnav_runner.__main__ import main
from mapnav_runner.paths import REPO
from test_sweep import FakeRuns

BASE = {"schema": experiment.SCHEMA, "purpose": "diagnostic", "mode": "full", "repeats": 2,
        "episodes": {"areas": ["C"], "splits": ["dev"], "slots": [29, 30]},
        "axes": {"map_level": ["L2"], "execution": ["E1", "E3"]},
        "harnesses": {"random_walk": {}, "mip_nav": {"cell": "map2world_minimal",
                                                    "models": {"navigator": {"model": "m1", "backend": "claude"}}}}}


def write(tmp_path, doc=None, name="exp.yaml", **change):
    path = tmp_path / name
    path.write_text(yaml.safe_dump({**(BASE if doc is None else doc), **change}, sort_keys=False))
    return path


def refused(words, fn, *args, **kwargs):
    with pytest.raises(experiment.ExperimentRefused) as info:
        fn(*args, **kwargs)
    assert info.value.code == words[0] and words[1] in str(info.value) and "fix: " in str(info.value), str(info.value)
    return info.value


@pytest.fixture
def machine(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    return path


@pytest.fixture
def fake(tmp_path, monkeypatch):
    runs = FakeRuns(tmp_path / "experiments")
    monkeypatch.setattr(sweep, "subprocess_executor", runs)
    monkeypatch.setattr(sweep, "planned_run", lambda harness, episode, options, machine: {
        "config_sha256": runs.config(harness), "cap_table": runs.cap_table(), "code_sha256": runs.code})
    return runs


# ----- the file and its runs ----------------------------------------------------------------------------------------
def test_the_plan_crosses_the_episodes_axes_harnesses_and_repeats_into_runs_of_their_own_flags(tmp_path):
    plan = experiment.make_plan(experiment.load(write(tmp_path)))
    assert len(plan["runs"]) == 2 * 2 * 2 * 2              # repeats x episodes x execution rungs x harnesses
    assert sweep.rows_of(plan) == ["random_walk/U/L2/E1/W0", "mip_nav/U/L2/E1/W0", "random_walk/U/L2/E3/W0",
                                   "mip_nav/U/L2/E3/W0"]
    first, mip = plan["runs"][0], plan["runs"][1]
    assert first["key"] == "random_walk/U/L2/E1/W0/area_C-L2-dev-0029/r0" and first["episode"] == "area_C-L2-dev-0029"
    assert first["run_options"] == ["--purpose", "diagnostic", "--mode", "full", "--setting", "U", "--body", "capsule"]
    assert mip["run_options"][-6:] == ["--option", "cell=map2world_minimal", "--model", "navigator=m1", "--backend",
                                       "navigator=claude"]
    assert plan["runs"][2]["run_options"][6:8] == ["--body", "go2"] and plan["runs"][2]["axes"]["execution"] == "E3"
    assert plan["paid"] and plan["experiment"]["sha256"] == hashlib.sha256(write(tmp_path).read_bytes()).hexdigest()


def test_flags_only_override_and_the_flags_the_file_owns_are_refused(tmp_path):
    exp = experiment.load(write(tmp_path))
    plan = experiment.make_plan(exp, ["--model", "navigator=m2"])
    assert plan["runs"][1]["run_options"][-2:] == ["--model", "navigator=m2"]     # after the file's: the last wins
    refused(("experiment.owned_flag", "--body"), experiment.make_plan, exp, ["--body", "go2"])
    refused(("experiment.owned_flag", "--episode"), experiment.make_plan, exp, ["--episode=x"])
    refused(("experiment.owned_flag", "--setting"), experiment.make_plan, exp, ["--setting", "K"])


@pytest.mark.parametrize("change, words", [
    ({"purpose": "maybe"}, ("experiment.schema", "purpose: 'maybe' is not one of")),
    ({"harnesses": {"mip_nav": {"tools": 1}}}, ("experiment.schema", "harnesses/mip_nav: Additional properties")),
    ({"episodes": {"ids": ["C-29"]}}, ("experiment.schema", "episodes")),
])
def test_a_file_off_its_schema_is_refused_naming_the_place(tmp_path, change, words):
    refused(words, experiment.load, write(tmp_path, **change))


@pytest.mark.parametrize("change, words", [
    ({"harnesses": {"mip_nav": {"cell": "a", "options": {"cell": "b"}}}}, ("experiment.two_sources", "cell twice")),
    ({"body": "go2"}, ("experiment.two_sources", "body and axes.execution")),
    ({"episodes": {"ids": ["area_C-L2-dev-0029"]}}, ("experiment.two_sources", "axes.map_level")),
    ({"axes": {"told_robot": ["wheelie"]}}, ("experiment.told_robot", "'wheelie' is not a rung of the told robot")),
    ({"axes": {"world": ["nosuch.json"]}}, ("experiment.world", "axes.world: nosuch.json")),
    ({"axes": {"world": ["W1"]}}, ("experiment.world", "'W1' is not a rung of the world ladder")),
    ({"axes": {"map_level": ["L9"]}}, ("experiment.map_level", "'L9' is not a rung of the map ladder")),
    ({"mode": "placement", "harnesses": {"random_walk": {}}}, None),
])
def test_one_source_per_value_and_only_runnable_rungs(tmp_path, change, words):
    exp = experiment.load(write(tmp_path, **change))
    if words is None:
        assert experiment.make_plan(exp)["mode"] == "placement"
    else:
        refused(words, experiment.make_plan, exp)


def test_the_follower_rung_a_world_file_and_a_told_robot_reach_each_run_and_name_rows_of_their_own(tmp_path):
    """E2 runs as --execution-rung E2; a world file as --world (its row the rung and its sha256's first 8 digits);
    a told robot as --told-robot, in a row of its own, while a row told the executed robot keeps its old name."""
    from mapnav_eval.sim.world import from_document
    rung = {"schema": "mapnav.world/1", "rung": "W1", "summary": "a crate", "layers": [{"id": "l", "kind": "boxes",
            "objects": [{"name": "crate", "initial": "present", "xmin": 0.0, "xmax": 1.0, "ymin": 0.0, "ymax": 1.0,
                         "zmin": 0.0, "zmax": 1.0}]}], "events": []}
    (tmp_path / "w1.json").write_text(json.dumps(rung))
    sha8 = from_document(rung).sha256[:8]
    told = dict(repeats=1, episodes={"ids": ["area_C-L2-dev-0029"]},
                axes={"execution": ["E2"], "world": ["W0", "w1.json"], "told_robot": ["executed", "go2"]})
    plan = experiment.make_plan(experiment.load(write(tmp_path, harnesses={"mip_nav": {}}, **told)))
    assert sweep.rows_of(plan) == ["mip_nav/U/L2/E2/W0", "mip_nav/U/L2/E2/W0/told:go2",
                                   f"mip_nav/U/L2/E2/W1-{sha8}", f"mip_nav/U/L2/E2/W1-{sha8}/told:go2"]
    last = plan["runs"][-1]
    assert last["run_options"][6:10] == ["--execution-rung", "E2", "--world", str((tmp_path / "w1.json").resolve())]
    assert last["run_options"][10:12] == ["--told-robot", "go2"]
    assert last["axes"] == {"map_level": "L2", "execution": "E2", "world": f"W1-{sha8}", "told_robot": "go2"}
    assert "told_robot" not in plan["runs"][0]["axes"] and plan["runs"][0]["run_options"][6:8] == [
        "--execution-rung", "E2"]
    for section in ({"random_walk": {}}, {"mip_nav": {"options": {"robot_words": "small_robot"}}}):
        refused(("experiment.told_robot_unread", "reads no robot card"), experiment.make_plan,
                experiment.load(write(tmp_path, harnesses=section, **told)))
    refused(("experiment.owned_flag", "--told-robot"), experiment.make_plan, experiment.load(write(tmp_path)),
            ["--told-robot", "go2"])


def test_a_rung_name_is_registered_once():
    with pytest.raises(ValueError, match="has a rung W0 already"):
        experiment_axes.register("world", experiment_axes.Rung("W0", "another world"))
    with pytest.raises(ValueError, match="no axis 'speed'"):
        experiment_axes.register("speed", experiment_axes.Rung("S0", "slow"))
    with pytest.raises(ValueError, match="the execution ladder is the simulator's"):
        experiment_axes.register("execution", experiment_axes.Rung("E9", "another point"))


def test_the_execution_axis_is_the_simulators_ladder():
    """The execution axis is read from ``mapnav_eval.sim.execution`` (one owner of what a rung is): each rung by id,
    run by its body, and a rung under a follower by --execution-rung (the server gets its --follower)."""
    from mapnav_eval.sim import execution
    axis = experiment_axes.axes()["execution"]
    assert list(axis.rungs) == [r.id for r in execution.registry().values()] == ["E0", "E1", "E2", "E3"]
    assert axis.rungs["E3"].run_flags == ("--body", "go2")
    assert axis.rungs["E0"].run_flags == ("--body", "point")
    assert axis.rungs["E2"].run_flags == ("--execution-rung", "E2")
    assert axis.problem("E1") is None and axis.problem("E2") is None


def test_an_installed_rung_is_on_its_axis_and_a_taken_name_is_refused(tmp_path, monkeypatch):
    """``map2world.world_rungs`` entry points (a ``Rung``) join the world axis on its first use, and
    ``map2world.execution_rungs`` ones (an ``ExecutionRung``) the simulator's ladder, which the execution axis reads;
    one whose name is taken is refused in the mechanism's words."""
    import dataclasses
    from mapnav_eval.extensions import PluginError
    from mapnav_eval.sim import execution
    from mapnav_eval.testing import fake_distribution
    for name, axis in experiment_axes.AXES.items():
        monkeypatch.setitem(experiment_axes.AXES, name, dataclasses.replace(axis, rungs=dict(axis.rungs)))
    monkeypatch.setattr(execution, "_REGISTRY", dict(execution._REGISTRY))
    for group in (experiment_axes._PLUGINS, execution._PLUGINS):
        monkeypatch.setattr(group, "installed", None)
    (tmp_path / "toy_rungs.py").write_text(
        "from mapnav_runner.experiment_axes import Rung\n"
        "from mapnav_eval.sim.execution import ExecutionRung\n"
        "W1 = Rung('W1', 'a door closes', ('--world', 'W1'))\nW0 = Rung('W0', 'another world')\n"
        "E5 = ExecutionRung('E5', 'toy_point', 'point', 'harness', ('route',), 'a plug-in rung', False)\n")
    fake_distribution(tmp_path, "toy-rungs", entry_points={"map2world.world_rungs": {"W1": "toy_rungs:W1"},
                                                           "map2world.execution_rungs": {"toy_point": "toy_rungs:E5"}})
    monkeypatch.syspath_prepend(str(tmp_path))
    assert experiment_axes.axes()["world"].rungs["W1"].run_flags == ("--world", "W1")
    assert experiment_axes.axes()["world"].problem("W1") is None
    assert experiment_axes.axes()["execution"].rungs["E5"].run_flags == ("--body", "point")
    fake_distribution(tmp_path / "taken", "toy-taken", entry_points={"map2world.world_rungs": {"W0": "toy_rungs:W0"}})
    monkeypatch.syspath_prepend(str(tmp_path / "taken"))
    experiment_axes._PLUGINS.installed = None
    with pytest.raises(PluginError) as exc:
        experiment_axes.axes()
    assert exc.value.code == "plugin.refused" and "has a rung W0 already" in str(exc.value)


def test_config_and_variant_files_are_read_from_the_files_folder(tmp_path):
    (tmp_path / "v.json").write_text("{}")
    exp = experiment.load(write(tmp_path, harnesses={"random_walk": {"variant": "v.json"}}))
    assert experiment.make_plan(exp)["runs"][0]["run_options"][-2:] == ["--variant", str(tmp_path / "v.json")]


# ----- R3 -----------------------------------------------------------------------------------------------------------
def test_a_comparison_file_runs_only_once_its_hash_is_approved(tmp_path):
    exp = experiment.load(write(tmp_path, purpose="comparison"))
    approvals = tmp_path / "APPROVED"
    refused(("experiment.r3", "no comparison sweep yet (owner decision R3)"), experiment.make_plan, exp,
            approved_file=approvals)
    approvals.write_text(f"# the owner's\n{'0' * 64}  other.yaml\n")
    refused(("experiment.r3", exp.sha256), experiment.make_plan, exp, approved_file=approvals)
    approvals.write_text(f"{exp.sha256}  exp.yaml  # owner, 2026-11-03\n")
    assert experiment.make_plan(exp, approved_file=approvals)["purpose"] == "comparison"
    refused(("experiment.override", "its approval is its bytes"), experiment.make_plan, exp, ["--model", "navigator=m2"],
            approved_file=approvals)
    refused(("experiment.override", "its approval is its bytes"), experiment.make_plan,
            experiment.load(write(tmp_path, name="d.yaml")), ["--purpose", "comparison"], approved_file=approvals)


def test_the_shipped_approvals_approve_nothing_yet():
    lines = [line for line in experiment.APPROVED.read_text().splitlines() if line.split("#", 1)[0].strip()]
    assert experiment.APPROVED == REPO / "experiments" / "APPROVED" and lines == []


def test_a_comparison_file_pins_every_file_its_runs_read(tmp_path):
    (tmp_path / "v.json").write_text("{}")
    approvals = tmp_path / "APPROVED"
    unpinned = experiment.load(write(tmp_path, purpose="comparison", harnesses={"random_walk": {"variant": "v.json"}}))
    approvals.write_text(unpinned.sha256 + "\n")
    refused(("experiment.unpinned_file", "harnesses.random_walk.variant: v.json is not pinned"),
            experiment.make_plan, unpinned, approved_file=approvals)
    pin = {"path": "v.json", "sha256": hashlib.sha256(b"{}").hexdigest()}
    pinned = experiment.load(write(tmp_path, purpose="comparison", harnesses={"random_walk": {"variant": pin}}))
    approvals.write_text(pinned.sha256 + "\n")
    assert experiment.make_plan(pinned, approved_file=approvals)["runs"]
    (tmp_path / "v.json").write_text('{"x": 1}')
    refused(("experiment.file_changed", "the file pins"), experiment.make_plan, pinned, approved_file=approvals)


# ----- the commands -------------------------------------------------------------------------------------------------
def test_plan_resolves_each_row_as_a_run_would_and_lists_every_refusal(tmp_path, machine, capsys):
    """The real resolution (``sweep.planned_run``, no fake): random_walk's row resolves; oracle_route's runs in setting
    U are refused, and so is a mip_nav row whose cell MIP has not, each in its own line next to the good row, exit 2,
    nothing written."""
    path = write(tmp_path, mode="placement", axes={"map_level": ["L2"]}, repeats=1,
                 harnesses={"random_walk": {}, "oracle_route": {}, "mip_nav": {"cell": "map2world_nosuch"}})
    assert main(["plan", str(path), "--machine", str(machine)]) == 2
    out, err = capsys.readouterr()
    assert "6 runs in 3 row(s), purpose diagnostic, mode placement, free" in out
    assert "random_walk/U/L2/E1/W0: 2 runs, config " in out
    assert "REFUSED oracle_route/U/L2/E1/W0: its runs would be refused: oracle_route runs in setting" in out
    assert "REFUSED mip_nav/U/L2/E1/W0: its runs would be refused: " in out and "map2world_nosuch" in out
    assert err == "refused: 2 refusal(s) (above)\n"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["exp.yaml", "machine.json"]


def test_plan_checks_every_episode_not_only_each_rows_first(tmp_path, machine, capsys):
    """One good area and one missing, one good slot and one its list lacks: each refused episode named, the good row
    still resolved once, and ``run`` starts nothing (the first episode of a row would have been a paid run)."""
    path = write(tmp_path, mode="placement", axes={"map_level": ["L2"]}, repeats=1, harnesses={"random_walk": {}},
                 episodes={"areas": ["C", "NOPE"], "splits": ["dev"], "slots": [29, 9999]})
    assert main(["plan", str(path), "--machine", str(machine)]) == 2
    out, err = capsys.readouterr()
    refusals = [line for line in out.splitlines() if line.startswith("REFUSED ")]
    assert len(refusals) == 3 and err == "refused: 3 refusal(s) (above)\n", out
    assert any("area_C-L2-dev-9999" in r and "is not in the dev list of area C" in r for r in refusals)
    assert sum("area_NOPE-L2-dev-" in r for r in refusals) == 2
    assert "random_walk/U/L2/E1/W0: 4 runs, config " in out
    assert main(["run", str(path), "--machine", str(machine)]) == 2
    assert "3 refusal(s) before any run" in capsys.readouterr().err
    assert not experiment.load(path).manifest.exists()


def test_an_unknown_harness_is_refused_with_its_code_and_the_names(tmp_path):
    refused(("experiment.harness", "no harness nosuch"), experiment.make_plan,
            experiment.load(write(tmp_path, harnesses={"nosuch": {}, "random_walk": {}})))


def test_a_rig_file_is_pinned_in_a_comparison_file(tmp_path):
    (tmp_path / "rig.json").write_text("{}")
    approvals = tmp_path / "APPROVED"
    exp = experiment.load(write(tmp_path, purpose="comparison", rig="rig.json"))
    approvals.write_text(exp.sha256 + "\n")
    refused(("experiment.unpinned_file", "rig: rig.json is not pinned"), experiment.make_plan, exp,
            approved_file=approvals)
    exp = experiment.load(write(tmp_path, purpose="comparison",
                                rig={"path": "rig.json", "sha256": hashlib.sha256(b"{}").hexdigest()}))
    approvals.write_text(exp.sha256 + "\n")
    assert experiment.make_plan(exp, approved_file=approvals)["runs"][0]["run_options"][4:6] == [
        "--rig", str(tmp_path / "rig.json")]
    assert experiment.make_plan(experiment.load(write(tmp_path, rig="centre")))["runs"][0]["run_options"][4:6] == [
        "--rig", "centre"]                                          # a shipped rig: its name, as written


def test_caps_comparison_holds_every_row_to_the_cap_table(tmp_path, machine, fake, capsys):
    path = write(tmp_path, harnesses={"random_walk": {}}, caps="comparison")
    refused(("experiment.owned_flag", "--caps would set another"), experiment.make_plan, experiment.load(path),
            ["--caps", '{"max_walk_m": 5}'])
    assert main(["plan", str(path), "--machine", str(machine)]) == 0
    fake.caps = {**fake.caps, "max_wall_s": 1.0}                    # a row that would run under another table
    capsys.readouterr()
    assert main(["plan", str(path), "--machine", str(machine)]) == 2
    out = capsys.readouterr().out
    assert out.count("not the comparison cap table the file names") == 2, out


def test_the_shipped_examples_load_and_plan(machine, tmp_path):
    """Every example plans; one with a weather condition (round 3 T19) plans on a machine with a made conditions
    catalogue, and is refused as unavailable on one without (the corpus's conditions not installed there)."""
    from mapnav_eval.testing import write_conditions_catalogue
    from mapnav_runner import machine as machine_mod
    made = machine_mod.Machine(conditions=write_conditions_catalogue(tmp_path / "looks"))
    weathered = 0
    for path in sorted((REPO / "experiments" / "examples").glob("*.yaml")):
        exp = experiment.load(path)
        if set((exp.doc.get("axes") or {}).get("weather") or []) - {"default"}:
            weathered += 1
            refused(("experiment.weather", "conditions are not installed here"), experiment.make_plan, exp)
            assert experiment.make_plan(exp, machine=made)["runs"], path
        else:
            assert experiment.make_plan(exp)["runs"], path
    assert weathered == 1


def test_run_appends_one_result_row_per_attempt_and_report_reads_them(tmp_path, machine, fake, capsys):
    path = write(tmp_path, harnesses={"random_walk": {}})
    fake.plan = lambda argv, n: 1 if n == 2 else 0          # the second run fails
    assert main(["run", str(path), "--machine", str(machine)]) == 1
    exp = experiment.load(path)
    assert exp.manifest == tmp_path / "exp.manifest.json" and exp.manifest.exists()
    assert exp.results == tmp_path / "exp.results.jsonl"
    rows = experiment.read_results(exp.results, exp.sha256)
    assert len(rows) == len(fake.calls) == 8 and [r["status"] for r in rows].count("failed") == 1
    assert rows[0]["schema"] == experiment.RESULT_SCHEMA and rows[0]["axes"] == {
        "map_level": "L2", "execution": "E1", "world": "W0"}
    assert fake.calls[0][:3] == ["run", "--harness", "random_walk"] and "--body" in fake.calls[0]
    capsys.readouterr()
    assert main(["resume", str(path), "--machine", str(machine), "--retry-failed"]) == 0   # the failed one, again
    assert len(fake.calls) == 9 and len(experiment.read_results(exp.results)) == 9
    capsys.readouterr()
    assert main(["report", str(path), "--json", "--machine", str(machine)]) == 0
    table = json.loads(capsys.readouterr().out)["rows"]
    assert table["random_walk/U/L2/E1/W0"]["done"] == 4 and table["random_walk/U/L2/E3/W0"]["done"] == 4
    assert sum(t["failed"] + t["not_run"] for t in table.values()) == 0


def test_an_interrupted_attempt_is_a_result_row_and_resume_runs_it_again(tmp_path, machine, fake, capsys):
    path = write(tmp_path, harnesses={"random_walk": {}})
    fake.plan = lambda argv, n: "interrupt" if n == 3 else 0
    assert main(["run", str(path), "--machine", str(machine)]) == 130
    exp = experiment.load(path)
    assert [r["status"] for r in experiment.read_results(exp.results)] == ["done", "done", "interrupted"]
    assert main(["resume", str(path), "--machine", str(machine)]) == 0
    last = experiment.last_attempts(experiment.read_results(exp.results))
    assert len(last) == 8 and {r["status"] for r in last.values()} == {"done"}


def test_the_identity_check_after_a_run_is_per_row_not_per_harness(tmp_path, machine, fake, capsys):
    """E1 and E3 runs of one harness record different rigs (one per body): two rows, each one identity, so every run
    is done; a rig that changes inside one row is refused and the sweep stops."""
    path = write(tmp_path, harnesses={"random_walk": {}})
    fake.rig = lambda argv, n: hashlib.sha256(argv[argv.index("--body") + 1].encode()).hexdigest()
    assert main(["run", str(path), "--machine", str(machine)]) == 0, capsys.readouterr()
    exp = experiment.load(path)
    assert [r["status"] for r in experiment.read_results(exp.results)] == ["done"] * 8
    other = write(tmp_path, harnesses={"random_walk": {}}, name="mixed.yaml")
    fake.rig = lambda argv, n: hashlib.sha256(str(n).encode()).hexdigest()       # each run its own rig
    capsys.readouterr()
    assert main(["run", str(other), "--machine", str(machine)]) == 2
    assert "its record does not join its row" in capsys.readouterr().err


def test_each_file_in_a_folder_keeps_its_own_results_table(tmp_path, machine, fake, capsys):
    one, two = (write(tmp_path, harnesses={"random_walk": {}}, name=n, repeats=1) for n in ("one.yaml", "two.yaml"))
    assert main(["run", str(one), "--machine", str(machine)]) == 0
    assert main(["run", str(two), "--machine", str(machine)]) == 0
    a, b = experiment.load(one), experiment.load(two)
    assert a.results != b.results
    dirs_a, dirs_b = experiment.done_run_dirs(a.results), experiment.done_run_dirs(b.results)
    assert len(dirs_a) == len(dirs_b) == 4 and not set(dirs_a) & set(dirs_b)


def test_a_corrupt_manifest_is_refused_not_a_traceback(tmp_path, machine, fake, capsys):
    path = write(tmp_path, harnesses={"random_walk": {}}, mode="placement")
    for text in ("{", "[1]"):
        experiment.load(path).manifest.write_text(text)
        assert main(["resume", str(path), "--machine", str(machine)]) == 2
        assert "[experiment.manifest]" in capsys.readouterr().err and not fake.calls


def test_report_reads_what_was_recorded_after_a_pinned_file_changed(tmp_path, machine, fake, capsys):
    (tmp_path / "v.json").write_text("{}")
    pin = {"path": "v.json", "sha256": hashlib.sha256(b"{}").hexdigest()}
    path = write(tmp_path, harnesses={"random_walk": {"variant": pin}}, mode="placement", repeats=1)
    assert main(["run", str(path), "--machine", str(machine)]) == 0
    (tmp_path / "v.json").write_text('{"x": 1}')
    capsys.readouterr()
    assert main(["plan", str(path), "--machine", str(machine)]) == 2           # nothing runs on the changed file
    assert "[experiment.file_changed]" in capsys.readouterr().err
    assert main(["report", str(path), "--json", "--machine", str(machine)]) == 0
    assert sum(t["done"] for t in json.loads(capsys.readouterr().out)["rows"].values()) == 4


def test_resume_needs_a_started_file_and_a_changed_file_is_another_experiment(tmp_path, machine, fake, capsys):
    path = write(tmp_path, harnesses={"random_walk": {}}, mode="placement")
    assert main(["resume", str(path), "--machine", str(machine)]) == 2
    assert "[experiment.nothing_to_resume]" in capsys.readouterr().err and not fake.calls
    assert main(["run", str(path), "--machine", str(machine)]) == 0
    write(tmp_path, harnesses={"random_walk": {}}, mode="placement", repeats=3)
    capsys.readouterr()
    assert main(["run", str(path), "--machine", str(machine)]) == 2
    assert "[experiment.changed]" in capsys.readouterr().err and len(fake.calls) == 8


def test_an_unapproved_comparison_file_starts_nothing(tmp_path, machine, fake, capsys):
    path = write(tmp_path, harnesses={"random_walk": {}}, purpose="comparison")
    assert main(["run", str(path), "--machine", str(machine)]) == 2
    assert "[experiment.r3]" in capsys.readouterr().err
    assert not fake.calls and not experiment.load(path).manifest.exists()


def test_compare_reads_the_done_runs_of_a_results_table(tmp_path, capsys):
    results = tmp_path / ("exp" + experiment.RESULTS)
    assert main(["compare", "--results", str(results)]) == 2
    assert "compare reads --runs DIR or --results FILE" in capsys.readouterr().err
    base = {"schema": experiment.RESULT_SCHEMA, "experiment_sha256": "a" * 64, "row": "r"}
    for key, status, run_dir in (("k1", "failed", "a1"), ("k1", "done", "a2"), ("k2", "failed", "b1")):
        experiment.append_result(results, {**base, "key": key, "status": status, "run_dir": str(tmp_path / run_dir)})
    assert experiment.done_run_dirs(results) == [tmp_path / "a2"]
    results.write_text(results.read_text() + "{not json\n")
    with pytest.raises(ValueError, match="results.jsonl:4: not a JSON line"):
        experiment.read_results(results)
    results.write_text(json.dumps({**base, "key": "k3"}) + "\n")                 # no status, no run_dir
    with pytest.raises(ValueError, match="results.jsonl:1: a .* row without status, run_dir"):
        experiment.read_results(results)


def test_the_routes_ablation_is_an_axis_whose_rows_are_their_own_and_never_a_main_row_s(tmp_path):
    """fw-22: axes.routes [off, on] gives every main row unchanged (no flag, its old name) and an ablation row of its
    own (``/routes:on``) whose runs choose the routes cell and localize; a harness without the cell is refused, and a
    section that sets the cell itself is two sources."""
    doc = dict(repeats=1, episodes={"ids": ["area_C-L2-dev-0029"]}, axes={"routes": ["off", "on"]},
               harnesses={"mip_nav": {"models": {"navigator": {"model": "m1", "backend": "claude"}}}})
    plan = experiment.make_plan(experiment.load(write(tmp_path, **doc)))
    assert sweep.rows_of(plan) == ["mip_nav/U/L2/E1/W0", "mip_nav/U/L2/E1/W0/routes:on"]
    main, ablation = plan["runs"]
    assert "routes" not in main["axes"] and "--option" not in main["run_options"]
    assert ablation["axes"]["routes"] == "on"
    assert ablation["run_options"][-4:] == ["--option", "cell=map2world_routes", "--option", "localize=yes"]
    assert experiment_axes.axes()["routes"].default == "off"
    free = experiment.make_plan(experiment.load(write(tmp_path, **{**doc, "axes": {"routes": ["on_free"]}})))
    assert free["runs"][0]["run_options"][-4:] == ["--option", "cell=map2world_free_routes", "--option", "localize=yes"]
    refused(("experiment.routes", "random_walk does not offer"), experiment.make_plan,
            experiment.load(write(tmp_path, **{**doc, "harnesses": {"random_walk": {}}})))
    refused(("experiment.two_sources", "harnesses.mip_nav sets it too"), experiment.make_plan,
            experiment.load(write(tmp_path, **{**doc, "harnesses": {"mip_nav": {"cell": "map2world_minimal"}}})))
    refused(("experiment.routes", "'sideways' is not a rung of the routes ablation"), experiment.make_plan,
            experiment.load(write(tmp_path, **{**doc, "axes": {"routes": ["sideways"]}})))
    for override in (["--option", "cell=map2world_minimal"], ["--option=localize=no"]):   # the last --option would win
        refused(("experiment.two_sources", "and the run options set it too"), experiment.make_plan,
                experiment.load(write(tmp_path, **doc)), override)
    assert experiment.make_plan(experiment.load(write(tmp_path, **doc)), ["--option", "view_size=full"])["runs"]


# ----- --stop-on-failed and a run that did not complete (round 3 T13) ----------------------------------------------
def test_run_and_resume_of_a_file_both_honour_stop_on_failed(tmp_path, machine, fake, capsys):
    """Runs two and three fail: ``run --stop-on-failed`` stops after two calls, and ``resume --stop-on-failed`` (its
    own command, its own parser) runs the next run, which fails, and stops after it: three calls, two stops."""
    path = write(tmp_path, harnesses={"random_walk": {}})
    fake.plan = lambda argv, n: 1 if n in (2, 3) else 0
    assert main(["run", str(path), "--machine", str(machine), "--stop-on-failed"]) == 1 and len(fake.calls) == 2
    assert main(["resume", str(path), "--machine", str(machine), "--stop-on-failed"]) == 1 and len(fake.calls) == 3
    exp = experiment.load(path)
    stops = json.loads(exp.manifest.read_text())["stops"]
    assert [s["exit_status"] for s in stops] == [1, 1] and stops[1]["after"] == fake_key(exp, 2)
    assert "--stop-on-failed stops the sweep, 5 run(s) not started" in capsys.readouterr().out


def fake_key(exp, i):
    """The key of the plan's run ``i`` (0-based)."""
    return experiment.make_plan(exp)["runs"][i]["key"]


def _not_completed_file(tmp_path, machine, fake):
    """A file of eight free runs whose second leaves a valid record and report.json status METHOD_FAILED (exit 1, as
    the runner exits): run without the flag, all eight done."""
    path = write(tmp_path, harnesses={"random_walk": {}})
    fake.plan = lambda argv, n: 1 if n == 2 else 0
    fake.status = lambda argv, n: "METHOD_FAILED" if n == 2 else None
    assert main(["run", str(path), "--machine", str(machine)]) == 0 and len(fake.calls) == 8
    return experiment.load(path)


def test_report_counts_a_done_run_that_did_not_complete(tmp_path, machine, fake, capsys):
    exp = _not_completed_file(tmp_path, machine, fake)
    rows = experiment.read_results(exp.results)
    assert [r["report_status"] for r in rows] == ["COMPLETED", "METHOD_FAILED"] + ["COMPLETED"] * 6
    second = fake_key(exp, 1)
    row = next(r["row"] for r in rows if r["key"] == second)
    printed = []
    assert experiment.report(exp, out=printed.append) == 0
    assert f"  {row}: 4/4 done (1 did not complete: 1 METHOD_FAILED), 0 failed, 0 stopped, 0 not run, 1.0000 USD " \
           "list-equivalent" in printed
    others = [line for line in printed[1:-1] if not line.startswith(f"  {row}:")]
    assert others and all(line.split(": ", 1)[1].startswith("4/4 done, 0 failed") for line in others)  # as before
    capsys.readouterr()
    assert main(["report", str(exp.path), "--json", "--machine", str(machine)]) == 0
    table = json.loads(capsys.readouterr().out)["rows"]
    assert table[row]["done"] == 4 and table[row]["not_completed"] == 1
    assert table[row]["not_completed_statuses"] == {"METHOD_FAILED": 1} and table[row]["completion_not_recorded"] == 0
    assert all(t["not_completed"] == 0 and t["not_completed_statuses"] == {} for r, t in table.items() if r != row)


def test_report_of_an_old_results_table_says_not_recorded_and_never_reads_the_run_folder(tmp_path, machine, fake,
                                                                                         capsys):
    """A table written before T13 has no report_status: its done runs are counted as not recorded, never as
    completed and never guessed from the run folder (which here says METHOD_FAILED for one of them)."""
    exp = _not_completed_file(tmp_path, machine, fake)
    rows = [json.loads(line) for line in exp.results.read_text().splitlines()]
    exp.results.write_text("".join(json.dumps({k: v for k, v in r.items() if k != "report_status"}, sort_keys=True)
                                   + "\n" for r in rows))
    printed = []
    assert experiment.report(exp, out=printed.append) == 0
    assert all(": 4/4 done (4 completion not recorded), 0 failed" in line for line in printed[1:-1])
    capsys.readouterr()
    assert main(["report", str(exp.path), "--json", "--machine", str(machine)]) == 0
    table = json.loads(capsys.readouterr().out)["rows"]
    assert all(t["not_completed"] == 0 and t["completion_not_recorded"] == 4 for t in table.values())
