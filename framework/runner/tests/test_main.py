"""The entry point (``./mapnav``): every command is wired, and a bad request (a named machine profile that is missing or
malformed, inputs that are absent, built already or changed, a malformed option, a flag it does not take as written)
is refused in one line, exit 2, before anything starts."""
import json
import shutil

import pytest

from mapnav_runner import designs
from mapnav_runner.__main__ import main

EPISODE = "area_C-L2-dev-0029"


def named(harness: str) -> list:
    """The --model flags a comparison run gives: every CLI role's model named (pin_design_contract.named)."""
    import pin_design_contract as pin
    return [arg for role, chosen in pin.named(harness).items() for arg in ("--model", f"{role}={chosen['model']}")]


def test_a_named_profile_that_is_missing_or_malformed_is_refused(tmp_path, capsys):
    assert main(["machine", "--machine", str(tmp_path / "none.json")]) == 2
    assert "machine profile" in capsys.readouterr().err
    bad = tmp_path / "machine.json"
    bad.write_text(json.dumps({"hf_token": "not-a-real-token-1234"}))
    assert main(["scenes", "list", "--machine", str(bad)]) == 2
    err = capsys.readouterr().err
    assert "unknown keys" in err and "HF_TOKEN" in err and "not-a-real-token-1234" not in err   # never the value


def test_the_machine_command_names_the_default_decision_providers_keys(tmp_path, capsys):
    """./mapnav machine: what a full run with the harnesses' default models still needs includes the key file of each
    provider their decision roles use (TypeSafe's for the Jev defaults), and the older jev_key_file is refused."""
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    assert main(["machine", "--machine", str(profile)]) == 0
    areas = json.loads(capsys.readouterr().out)["areas"]
    missing = f"decision_keys.typesafe is not set in the machine profile ({profile})"
    assert areas and all(missing in a["still_needs"]["full"]
                         and not any("liquid" in line for line in a["still_needs"]["full"]) for a in areas.values())
    profile.write_text(json.dumps({"jev_key_file": str(tmp_path / "k")}))
    assert main(["machine", "--machine", str(profile)]) == 2
    assert "jev_key_file is no longer read" in capsys.readouterr().err


def test_the_machine_command_checks_only_what_one_harness_needs(tmp_path, capsys):
    """./mapnav machine --harness H: a full run's needs by H's own contract (``designs.full_run_needs``): the CLI of
    each frontier role and the key file of each decision role's provider, none for a harness without a decision role
    (mip_nav); without the flag every harness's default decision providers, as before, and no CLI."""
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments"),
                                   "cli": {"claude": str(tmp_path / "absent_claude")}}))
    no_cli = "the claude CLI is neither in the profile's cli nor on PATH"
    assert main(["machine", "--machine", str(profile), "--harness", "mip_nav"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["harness"] == "mip_nav" and doc["full_run_needs"] == {"backends": ["claude"], "providers": []}
    full = [a["still_needs"]["full"] for a in doc["areas"].values()]
    assert full and all(no_cli in lines and not any("decision_keys" in line for line in lines) for lines in full)
    assert main(["machine", "--machine", str(profile), "--harness", "mapgpt"]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert doc["full_run_needs"] == {"backends": ["claude"], "providers": ["typesafe"]}
    missing = f"decision_keys.typesafe is not set in the machine profile ({profile})"
    assert all(missing in a["still_needs"]["full"] for a in doc["areas"].values())
    assert main(["machine", "--machine", str(profile)]) == 0
    doc = json.loads(capsys.readouterr().out)
    assert "harness" not in doc and all(missing in a["still_needs"]["full"] and no_cli not in a["still_needs"]["full"]
                                        for a in doc["areas"].values())
    with pytest.raises(SystemExit) as refused:                  # a harness there is none of: refused in one line
        main(["machine", "--machine", str(profile), "--harness", "nobody"])
    assert refused.value.code == 2 and "invalid choice: 'nobody'" in capsys.readouterr().err


def test_the_decision_models_command_lists_the_library_with_its_key_files_and_defaults(tmp_path, capsys):
    """./mapnav decision-models: every model of the library with its provider and endpoint, whether this machine names
    and has that provider's key file (its path only; the key is never read), and the harness roles that run it by
    default. Every harness's default decision model is in the library."""
    from mapnav_toolkit.decisions import DECISION_MODELS
    key = tmp_path / "typesafe.key"
    key.write_text("not read")
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments"), "decision_keys": {"typesafe": str(key)}}))
    assert main(["decision-models", "--json", "--machine", str(profile)]) == 0
    out = capsys.readouterr().out
    rows = {r["model"]: r for r in json.loads(out)}
    assert set(rows) == set(DECISION_MODELS) >= {"jev-1.13.0", "jev-1.14.0", "d1", "d1-ultra"}
    assert rows["jev-1.14.0"]["key_file"] == str(key) and rows["jev-1.14.0"]["key_file_present"] is True
    assert rows["d1-ultra"]["provider"] == "liquid" and rows["d1-ultra"]["key_file"] is None
    assert rows["d1-ultra"]["endpoint"] == "https://api.liquid.ai/decisions/v1/systemone" and "not read" not in out
    defaults = {(h.name, role): chosen["model"] for h in designs.DESIGNS_BY_NAME.values()
                for role, chosen in h.models().items() if chosen.get("backend") in ("typesafe", "liquid")}
    assert defaults and all(model in DECISION_MODELS for model in defaults.values())
    assert all(f"{h}/{role}" in rows[model]["default_for"] for (h, role), model in defaults.items())


def test_scenes_is_wired_to_the_profile_store(tmp_path, capsys):
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"scene_store": str(tmp_path / "store")}))
    assert main(["scenes", "list", "--machine", str(profile), "--source", "carla"]) == 0
    assert "area_C" in capsys.readouterr().out


def test_the_follower_and_body_commands_are_wired(tmp_path, capsys):
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    assert main(["followers", "--json", "--machine", str(profile)]) == 0
    assert "navverse_waypoint" in {row["name"] for row in json.loads(capsys.readouterr().out)}
    assert main(["probe-body", "--machine", str(profile)]) == 2              # no Isaac Python in this profile
    assert "isaac_python is not set" in capsys.readouterr().err
    assert not (tmp_path / "experiments").exists()                           # refused before anything is written


@pytest.fixture
def profile(tmp_path):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    return ["--machine", str(path)]


def _refused(capsys, argv, words):
    assert main(argv) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and words in err and "Traceback" not in err, err


@pytest.mark.parametrize("extra, words", [
    (["--model", "navigator"], "--model takes KEY=VALUE"),
    (["--option", "task"], "--option takes KEY=VALUE"),
    (["--budgets", "{x"], "--budgets is not a JSON object: Expecting property name"),
    (["--budgets", "[]"], "--budgets must be a JSON object"),
    (["--budgets", '{"d_max_m": "long"}'], "mapgpt budgets: budget d_max_m must be a non-negative float"),
    (["--budgets", '{"d_max_m": -1}'], "mapgpt budgets: budget d_max_m must be a non-negative float"),
    (["--budgets", '{"max_wall_s": 7200}'], "--budgets ['max_wall_s']: a benchmark cap; give it with --caps"),
    (["--caps", "{x"], "--caps is not a JSON object: Expecting property name"),
    (["--caps", "[]"], "--caps must be a JSON object"),
    (["--caps", '{"max_steps": 3}'], "--caps: no cap ['max_steps'] (the caps: ['max_wall_s', 'max_walk_m', "
                                     "'max_model_calls', 'max_cost_usd'])"),
    (["--caps", '{"max_walk_m": 0}'], "cap max_walk_m must be a positive number, not 0"),
    (["--caps", '{"max_cost_usd": null}'], "cap max_cost_usd must be a positive number, not null"),
    (["--caps", '{"max_model_calls": 2.5}'], "cap max_model_calls must be a positive integer, not 2.5"),
    (["--effort", "navigator=bogus"], "navigator: effort 'bogus' is not one of"),
    (["--option", "task=b2_unitree"], "not one of"),
    (["--repeat", "-1"], "--repeat must be a whole number from 0, not -1"),
])
def test_a_malformed_run_request_is_refused_in_one_line(profile, capsys, extra, words):
    _refused(capsys, ["run", "--harness", "mapgpt", "--episode", EPISODE, *profile, *named("mapgpt"), *extra], words)


@pytest.mark.parametrize("argv, words", [
    (["run", "--harness", "mapgpt", "--episode", EPISODE, "--mode", "full", "--al"],
     "python -m mapnav_runner: unrecognized arguments: --al"),           # never read as --allow-model-calls
    (["run", "--harness", "mapgpt", "--episode", EPISODE, "--no-such-flag"],
     "python -m mapnav_runner: unrecognized arguments: --no-such-flag"),
    (["run", "--harness", "mapgpt", "--episode", EPISODE, "--mode", "fast"],
     "python -m mapnav_runner run: argument --mode: invalid choice: 'fast'"),
    (["scenes", "prepare", "carla:area_C", "--wait"], "python -m mapnav_runner: unrecognized arguments: --wait"),
    (["run", "--harness", "mapgpt", "--episode", EPISODE, "--repeat", "two"],
     "python -m mapnav_runner run: argument --repeat: invalid int value: 'two'"),
    (["run", "--harness", "mapgpt", "--episode", EPISODE, "--rep", "1"],
     "python -m mapnav_runner: unrecognized arguments: --rep"),
])
def test_an_argument_error_is_refused_in_one_line(profile, tmp_path, capsys, argv, words):
    """A flag is taken only as written, in every subcommand: an abbreviation is refused like an unknown flag, in one
    line with exit status 2 and no usage text, before anything starts."""
    with pytest.raises(SystemExit) as info:
        main([*argv, *profile])
    out = capsys.readouterr()
    assert info.value.code == 2 and out.err.startswith(f"refused: {words}") and out.err.count("\n") == 1, out.err
    assert out.out == "" and not (tmp_path / "experiments").exists()


@pytest.mark.parametrize("argv, words", [
    (["designs"], "the command designs is retired: use ./mapnav harnesses"),
    (["run", "--design", "mapgpt", "--episode", EPISODE], "run --design is retired: use --harness"),
    (["run", "--episode", EPISODE, "--design=mapgpt"], "run --design is retired: use --harness"),
])
def test_a_retired_word_is_refused_with_its_new_word(profile, tmp_path, capsys, argv, words):
    """The method under test is a harness (owner, 2026-10-21): the old command and flag are refused in one line that
    names the new word, never read as it: nothing runs and nothing is written."""
    assert main([*argv, *profile]) == 2
    out = capsys.readouterr()
    assert out.err.startswith(f"refused: {words}") and out.err.count("\n") == 1 and out.out == "", out
    assert not (tmp_path / "experiments").exists()


def test_the_harnesses_command_lists_every_harness(capsys):
    assert main(["harnesses"]) == 0
    assert [h["design"] for h in json.loads(capsys.readouterr().out)] == list(designs.DESIGNS_BY_NAME)


@pytest.mark.parametrize("design", sorted(name for name, d in designs.DESIGNS_BY_NAME.items() if d.roles))
def test_a_full_run_without_the_owners_approval_is_refused(design, profile, tmp_path, capsys):
    """A paid run needs --allow-model-calls: refused in one line, exit 2, before the inputs, the GPU lock or a run
    folder (the runner passes the flag only when it was given)."""
    _refused(capsys, ["run", "--harness", design, "--episode", EPISODE, "--mode", "full", *profile, *named(design)],
             "it needs --allow-model-calls")
    assert not (tmp_path / "experiments").exists()


@pytest.mark.parametrize("design", sorted(name for name, d in designs.DESIGNS_BY_NAME.items()
                                           if any(r.cli for r in d.roles)))    # a reference bound names none
def test_a_comparison_run_that_does_not_name_every_frontier_model_is_refused(design, built_inputs, tmp_path, capsys):
    """Refused in one line, exit 2, naming the flags to add, before the inputs, the GPU lock (here held by another
    process: no exit 75) or a run folder, in every mode; a diagnostic run is not."""
    from mapnav_agent.gateways import DEFAULT_FRONTIER_MODEL
    from mapnav_runner import gpu
    flags = " ".join(f"--model {r.name}={DEFAULT_FRONTIER_MODEL}" for r in designs.get(design).roles if r.cli)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments"),
                                   "gpu_lock": str(tmp_path / "gpu.lock")}))
    run = ["run", "--harness", design, "--episode", EPISODE, "--machine", str(profile)]
    with gpu.Hold(tmp_path / "gpu.lock", {"run_id": "other_job"}, log=lambda s: None):
        for mode in ("dry-run", "placement", "full"):
            assert main([*run, "--mode", mode, "--allow-model-calls", "--inputs", str(tmp_path / "none")]) == 2
            err = capsys.readouterr().err
            assert err == f"refused: a comparison run names every frontier model: add {flags} (or run --purpose " \
                          "diagnostic)\n", err
    assert not (tmp_path / "experiments").exists() and not (tmp_path / "none").exists()
    assert main([*run, "--purpose", "diagnostic", "--inputs", str(built_inputs)]) == 0
    assert main([*run, *named(design), "--inputs", str(built_inputs)]) == 0


@pytest.mark.parametrize("design", sorted(name for name, d in designs.DESIGNS_BY_NAME.items() if not d.roles))
def test_a_full_run_of_a_harness_with_no_model_needs_no_approval(design, profile, tmp_path, capsys):
    """A reference bound calls no model: its full run passes the approval check and stops only at the next one (here
    an explicit inputs folder that holds none)."""
    _refused(capsys, ["run", "--harness", design, "--episode", EPISODE, "--mode", "full", "--inputs",
                      str(tmp_path / "typo"), *profile], "holds no inputs")
    assert not (tmp_path / "typo").exists()


def test_requests_about_the_inputs_are_refused_in_one_line(built_inputs, profile, tmp_path, capsys):
    run = ["run", "--harness", "mapgpt", "--episode", EPISODE, *profile, *named("mapgpt")]
    _refused(capsys, ["episodes", "--area", "C", *profile], "no inputs for area C")
    _refused(capsys, ["inputs", "--area", "C", "--root", str(built_inputs), *profile], "use --force")
    _refused(capsys, [*run, "--inputs", str(tmp_path / "typo")], "holds no inputs")
    assert not (tmp_path / "typo").exists()                       # an explicit folder is never built by a run
    changed = tmp_path / "changed"
    shutil.copytree(built_inputs, changed)
    (changed / "L2" / "map.png").write_bytes(b"x")
    _refused(capsys, [*run, "--inputs", str(changed)], "changed after they were built")
    _refused(capsys, ["episodes", "--area", "C", "--inputs", str(changed), *profile], "changed after they were built")
    _refused(capsys, [*run, "--inputs", str(built_inputs), "--start-override", str(tmp_path / "x.json")], "not a file")
    (tmp_path / "bad.json").write_text("{}")
    _refused(capsys, [*run, "--inputs", str(built_inputs), "--start-override", str(tmp_path / "bad.json")],
             "is not a start override")
    assert not (tmp_path / "experiments").exists()


def test_a_held_gpu_lock_refuses_a_run_in_one_line_on_stderr(built_inputs, tmp_path, capsys):
    """Another process holds the profile's GPU lock: a placement run is refused at once with exit status 75, in one
    line on stderr (nothing on stdout), before any server starts or any run folder is made."""
    from mapnav_runner import gpu
    from mapnav_runner.exits import EXIT_BUSY
    ready = {name: tmp_path / name for name in ("isaac_python", "go2_usd", "stage.usd")}
    for path in ready.values():                     # files that exist (nothing here runs them)
        path.write_text("")
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments"), "gpu_lock": str(tmp_path / "gpu.lock"),
                                   "isaac_python": str(ready["isaac_python"]), "go2_usd": str(ready["go2_usd"]),
                                   "area_manifests": {"C": str(ready["stage.usd"])}}))
    with gpu.Hold(tmp_path / "gpu.lock", {"run_id": "other_job"}, log=lambda s: None):
        status = main(["run", "--harness", "mapgpt", "--episode", EPISODE, "--mode", "placement", "--inputs",
                       str(built_inputs), "--machine", str(profile), *named("mapgpt")])
    out = capsys.readouterr()
    assert status == EXIT_BUSY == 75 and out.out == "", out
    assert out.err.startswith("refused: the GPU lock ") and "other_job" in out.err and out.err.count("\n") == 1, out
    assert not (tmp_path / "experiments" / "runs").exists()


def test_a_first_dry_run_builds_the_default_inputs_and_prints_only_its_json(profile, tmp_path, capsys):
    assert main(["run", "--harness", "mapgpt", "--episode", EPISODE, *profile, *named("mapgpt")]) == 0
    out = capsys.readouterr()
    assert json.loads(out.out)["spec"]["episode_id"] == EPISODE            # stdout is the dry run's JSON alone
    assert "building the inputs of area C" in out.err
    assert (tmp_path / "experiments" / "inputs" / "area_C" / "INPUTS.json").is_file()


def test_rerun_of_reaches_the_spec_and_a_folder_that_is_no_run_is_refused(profile, capsys, tmp_path):
    """--rerun-of RUN_FOLDER (the one re-run of a class-D episode, ``reruns``): a folder that is not a run is refused
    in one line before anything starts; a run without the flag records no ``rerun_of`` in its spec (config.json stays
    as before re-runs existed)."""
    code = main(["run", "--harness", "mapgpt", "--episode", EPISODE, "--rerun-of", str(tmp_path / "none"), *profile,
                 *named("mapgpt")])
    assert code == 2 and "--rerun-of" in capsys.readouterr().err
    assert main(["run", "--harness", "mapgpt", "--episode", EPISODE, *profile, *named("mapgpt")]) == 0
    assert "rerun_of" not in json.loads(capsys.readouterr().out)["spec"]


def test_a_repeat_names_its_run_and_reuses_the_rows_seed(profile, capsys):
    """--repeat K: the spec's repeat and the default run name <episode>-r<K>-<stamp>; 0 by default."""
    assert main(["run", "--harness", "mapgpt", "--episode", EPISODE, "--repeat", "2", *profile, *named("mapgpt")]) == 0
    spec = json.loads(capsys.readouterr().out)["spec"]
    assert spec["repeat"] == 2 and spec["run_name"].startswith(f"{EPISODE}-r2-")
    assert main(["run", "--harness", "mapgpt", "--episode", EPISODE, *profile, *named("mapgpt")]) == 0
    spec = json.loads(capsys.readouterr().out)["spec"]
    assert spec["repeat"] == 0 and spec["run_name"].startswith(f"{EPISODE}-r0-")



def test_sim_kinematic_reaches_the_spec_and_its_refusals_name_their_code(profile, capsys, tmp_path):
    """--sim kinematic (a diagnostic run on the CPU kinematic world): the spec records it, a run without it records
    no ``sim`` (config.json as before --sim existed), and each refusal starts with its code and says the fix."""
    base = ["run", "--harness", "random_walk", "--episode", EPISODE, *profile]
    assert main([*base, "--sim", "kinematic", "--purpose", "diagnostic"]) == 0
    dry = json.loads(capsys.readouterr().out)
    assert dry["spec"]["sim"] == "kinematic"
    needs = [line for lines in dry["would_need"].values() for line in lines]       # the CPU run needs no Isaac piece
    assert not [line for line in needs if "isaac" in line.lower() or "go2_usd" in line or "stage" in line], needs
    assert main(base) == 0                                                       # an Isaac run's dry run still does
    assert any("isaac" in line.lower() for lines in json.loads(capsys.readouterr().out)["would_need"].values()
               for line in lines)
    assert main(base) == 0
    assert "sim" not in json.loads(capsys.readouterr().out)["spec"]
    _refused(capsys, [*base, "--sim", "kinematic"], "SIM_NOT_COMPARABLE: a run on the CPU kinematic world is a "
                                                    "diagnostic run, its record labelled 'cpu kinematic world' and "
                                                    "never compared; add --purpose diagnostic")
    world = tmp_path / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))
    _refused(capsys, [*base, "--kinematic-world", str(world)], "SIM_MISMATCH: --kinematic-world names a CPU world, "
                                                               "which only a --sim kinematic run uses")
    _refused(capsys, [*base, "--sim", "kinematic", "--purpose", "diagnostic", "--kinematic-world",
                      str(tmp_path / "none.json")], f"KINEMATIC_WORLD_MISSING: --kinematic-world {tmp_path / 'none.json'} "
                                                    "is not a file")
