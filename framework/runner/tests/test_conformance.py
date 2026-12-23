"""``./mapnav new-harness`` and ``./mapnav conformance`` (mapnav_runner.new_harness, mapnav_runner.conformance): a
name is refused before anything is written, a drifted template is refused, a freshly scaffolded harness is conformant
and runs one CPU episode through the runner (no model role: no money), and a broken one fails with the right reason.

The whole-command tests run the real launcher on a copy of this checkout (its code copied, its data folders linked),
so no test writes a harness into this checkout."""
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from mapnav_runner import conformance, designs, new_harness
from mapnav_runner.__main__ import main
from mapnav_runner.paths import HARNESS_GROUPS, HARNESSES, REPO

# The parts of the checkout a run needs: code (copied) and data (linked, read only).
COPIED = ("mapnav", "pyproject.toml", "conftest.py", "framework/toolkit/src", "framework/agent/src", "harnesses/reference/random_walk",
          "harnesses/baselines/README.md", "framework/eval/src", "framework/runner/src",
          "configs/schemas", "data/robots")
LINKED = ("data/maps", "data/areas", "data/truth", "data/assets")


def test_the_suite_and_the_runner_name_the_same_environment_and_manifest():
    from mapnav_agent.testing import conformance_suite as suite
    assert (conformance.HOOK_ENV, conformance.COMMANDS_ENV, conformance.TRIPS_ENV, conformance.TRIPS_MANIFEST) == (
        suite.HOOK_ENV, suite.COMMANDS_ENV, suite.TRIPS_ENV, suite.TRIPS_MANIFEST)
    assert conformance.SUITE_MODULE.is_file() and str(conformance.HOOK) == "tests/conformance.py"
    assert (HARNESSES / "reference" / "random_walk" / conformance.HOOK).is_file()       # the template's hook


@pytest.mark.parametrize("name,words", [
    ("Demo", "lowercase Python identifier"), ("1st", "lowercase Python identifier"), ("my-harness", "identifier"),
    ("json", "standard library module"), ("mapnav_mine", "mapnav* packages"),
    ("random_walk", "harnesses/reference/random_walk exists"), ("mip_nav", "harnesses/ours/mip_nav exists")])
def test_a_name_is_refused_before_anything_is_written(name, words, capsys):
    """Unique across the groups (an existing name in any group, whatever --group says), never a shadowing package; one
    refusal line, exit 2, no folder. core and runner are names like any other since 2026-10-22 (no name is reserved)."""
    before = {group: sorted(p.name for p in group.iterdir()) for group in HARNESS_GROUPS if group.is_dir()}
    assert words in new_harness.name_problem(name)
    assert main(["new-harness", name, "--group", "baselines"]) == 2
    err = capsys.readouterr().err
    assert err.startswith("refused: ") and words in err and len(err.strip().splitlines()) == 1
    assert {group: sorted(p.name for p in group.iterdir()) for group in HARNESS_GROUPS if group.is_dir()} == before
    assert all(new_harness.name_problem(n) is None for n in ("a_new_one", "core", "runner"))     # the controls


def test_a_drifted_template_is_refused_and_writes_nothing(tmp_path, monkeypatch):
    """A template text the scaffold replaces by exact text has changed: refused, naming the file, before any file is
    written (never copied half-renamed)."""
    template = tmp_path / "random_walk"
    shutil.copytree(new_harness.TEMPLATE, template, ignore=shutil.ignore_patterns("__pycache__"))
    cli = template / "src" / "random_walk" / "cli.py"
    cli.write_text(cli.read_text().replace("reference lower bound: a seeded", "lower bound: a seeded"))
    monkeypatch.setattr(new_harness, "TEMPLATE", template)
    monkeypatch.setattr(new_harness, "HARNESSES", tmp_path / "harness")     # were it written, never into the checkout
    monkeypatch.setattr(new_harness, "write_config_files", lambda name: [])
    with pytest.raises(ValueError, match="the template src/random_walk/cli.py has changed"):
        new_harness.scaffold("drifted_one", "baselines")
    assert not (tmp_path / "harness").exists()
    assert not any((group / "drifted_one").exists() for group in HARNESS_GROUPS)
    monkeypatch.setattr(new_harness, "TEMPLATE", HARNESSES / "reference" / "random_walk")
    assert new_harness.rendered("drifted_one", "baselines")                             # the control


@pytest.mark.parametrize("group", new_harness.GROUPS)
def test_the_scaffold_is_the_template_renamed(group):
    """Every template file but the runner-pin test, under the new name and folder; the template's name is left only
    where the text says where the scaffold came from; a baseline gets its UPSTREAM.md."""
    files = new_harness.rendered("demo_two", group)
    assert set(files) == {"README.md", "pyproject.toml", "src/demo_two/__init__.py", "src/demo_two/__main__.py",
                          "src/demo_two/cli.py", "src/demo_two/trip.py", "tests/conftest.py", "tests/conformance.py",
                          "tests/test_command_contract.py", "tests/test_runner_events.py",
                          "tests/test_trip_offline.py"} | ({"UPSTREAM.md"} if group == "baselines" else set())
    for rel, text in files.items():
        left = text.replace("harnesses/reference/random_walk", "").replace("lower bound random_walk", "")
        assert "random_walk" not in left and "RandomWalk" not in left, rel
    assert f'"harnesses/{group}/demo_two/src"' in files["tests/conftest.py"]
    assert "class DemoTwoTrip" in files["src/demo_two/trip.py"] and 'package="demo_two"' in files["src/demo_two/cli.py"]
    assert all(files[f"src/demo_two/{m}.py"].startswith('"""' + new_harness.NOTICE) for m in ("cli", "trip"))
    # the template reads no map and declares it; a scaffold does not inherit the declaration, so a new harness passes
    # setting U's start check until its author declares map_free (MAINTAINING.md rule 7.6)
    template = (new_harness.TEMPLATE / "src" / "random_walk" / "cli.py").read_text()
    assert "map_free=True," in template and "map_free=True," not in files["src/demo_two/cli.py"]
    assert "reads_map_parse=False" in template and "reads_map_parse" not in files["src/demo_two/cli.py"]
    assert "prompts=None)    # no model: no prompt set; a method that reads no map declares map_free=True" in files[
        "src/demo_two/cli.py"] and "Its contract does not declare\n`map_free`" in files["src/demo_two/cli.py"]


def test_a_scaffold_starts_at_its_own_first_version():
    """A scaffold's pyproject.toml and __init__.py both say SCAFFOLD_VERSION (0.1.0), whatever the template's version
    is: random_walk is 0.2.0 since round V, and a copied version line would leave the scaffold disagreeing with its own
    __init__.py (root tests/test_harness_versions.py) and claiming the template's history."""
    import re
    files = new_harness.rendered("demo_three", "baselines")
    template = (new_harness.TEMPLATE / "pyproject.toml").read_text()
    declared = re.findall(r'^version\s*=\s*"([^"]+)"', files["pyproject.toml"], re.M)
    assert re.search(r'^version = "0\.2\.0"$', template, re.M)              # the template is not at 0.1.0
    assert declared == [new_harness.SCAFFOLD_VERSION] == ["0.1.0"]
    assert f'__version__ = "{new_harness.SCAFFOLD_VERSION}"' in files["src/demo_three/__init__.py"]


@pytest.fixture(scope="module")
def checkout_copy(tmp_path_factory):
    """A copy of this checkout's code (no harness of ours, the template bound only) with its data folders linked."""
    root = tmp_path_factory.mktemp("checkout") / "repo"
    for rel in COPIED:
        source, target = REPO / rel, root / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        if source.is_dir():
            shutil.copytree(source, target, ignore=shutil.ignore_patterns("__pycache__"))
        else:
            shutil.copy2(source, target)
    (root / "harnesses" / "ours").mkdir()
    for rel in LINKED:
        (root / rel).symlink_to(REPO / rel)
    return root


def mapnav(root: Path, *args: str) -> subprocess.CompletedProcess:
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MAPNAV_MACHINE")}
    env.update(MAPNAV_PYTHON=sys.executable, PYTHONDONTWRITEBYTECODE="1", CUDA_VISIBLE_DEVICES="")
    return subprocess.run([str(root / "mapnav"), *args], capture_output=True, text=True, env=env, cwd=root,
                          timeout=900)


def scaffolded(root: Path, name: str) -> Path:
    made = mapnav(root, "new-harness", name)
    assert made.returncode == 0, made.stderr
    return root / "harnesses" / "baselines" / name


def lines(proc) -> list:
    return proc.stdout.strip().splitlines()


def test_a_scaffolded_harness_is_conformant_and_runs_one_free_episode_through_the_runner(checkout_copy, tmp_path):
    """./mapnav new-harness, then ./mapnav conformance with no pin edited: every check passes, the runner trip is a
    whole episode on the CPU point carrier in setting K, scored, with no model called; its own suite passes; a second
    harness of the same name in another group is refused."""
    folder = scaffolded(checkout_copy, "demo")
    assert (checkout_copy / "configs/schemas/config/v1/harnesses/demo.schema.json").is_file()
    assert (checkout_copy / "configs/schemas/config/v1/examples/demo.resolved.json").is_file()
    assert (folder / "UPSTREAM.md").is_file()
    checked = mapnav(checkout_copy, "conformance", "--harness", "demo", "--out", str(tmp_path / "work"))
    assert checked.returncode == 0, checked.stdout + checked.stderr
    out = lines(checked)
    assert out[-1] == "demo: conformant" and all(line.startswith("PASS ") for line in out[:-1]), out
    assert [line.split(":")[0] for line in out[:-1]] == [
        "PASS files", "PASS contract", "PASS config schema", "PASS dry run U", "PASS dry run K", "PASS suite",
        "PASS runner readers", "PASS runner trip"]
    assert out[-2] == "PASS runner trip: setting K, status COMPLETED, exit 0"
    trial = tmp_path / "work" / "experiments" / "runs" / "demo" / "conformance"
    report = json.loads((trial / "report.json").read_text())
    record = json.loads((trial / "evaluation" / "episode_record.json").read_text())
    assert report["run_config"]["setting"] == "K" and report["events_check"]["valid"] is True
    assert record["cost"]["calls"] == 0 and record["ids"]["models"] == {}
    own = subprocess.run([sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "tests"],
                         capture_output=True, text=True, cwd=folder, timeout=600,
                         env={**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"},
                              "PYTHONDONTWRITEBYTECODE": "1"})
    assert own.returncode == 0 and " passed" in own.stdout and "failed" not in own.stdout, own.stdout[-2000:]
    again = mapnav(checkout_copy, "new-harness", "demo", "--group", "ours")
    assert again.returncode == 2 and "harnesses/baselines/demo exists" in again.stderr
    assert not (checkout_copy / "harnesses" / "ours" / "demo").exists()


def test_a_hook_that_imports_its_own_conftest_gets_it_not_the_checkout_s_root_one(checkout_copy, tmp_path):
    """A hook may import its folder's conftest.py (``conformance_suite``); the suite's pytest loads no conftest of its
    own (--noconftest), so the checkout's root conftest.py, an ancestor of the suite module, never stands in for it."""
    folder = scaffolded(checkout_copy, "ownconf")
    hook = folder / "tests" / "conformance.py"
    hook.write_text(hook.read_text() + "\nfrom conftest import _events_are_in_the_event_format  # noqa: E402,F401\n")
    checked = mapnav(checkout_copy, "conformance", "--harness", "ownconf", "--out", str(tmp_path / "work"))
    assert checked.returncode == 0 and "PASS suite" in checked.stdout, checked.stdout + checked.stderr


def test_a_harness_that_drops_its_arrival_event_is_not_conformant(checkout_copy):
    """Its trip declares arrival but writes no arrival_declared event: the suite's arrival contract, the runner's
    readers and the runner trip each fail, naming the missing event; exit 1."""
    trip = scaffolded(checkout_copy, "noarrive") / "src" / "noarrive" / "trip.py"
    text = trip.read_text()
    assert text.count("write_result(self.dir, result, emit=self.events.emit)") == 1
    trip.write_text(text.replace("write_result(self.dir, result, emit=self.events.emit)",
                                 "write_result(self.dir, result, emit=lambda *a, **k: None)"))
    checked = mapnav(checkout_copy, "conformance", "--harness", "noarrive")
    out = lines(checked)
    assert checked.returncode == 1 and out[-1] == "noarrive: not conformant (3 failed)", out
    failed = [line for line in out if line.startswith("FAIL ")]
    assert failed[0] == "FAIL suite: trips: arrival contract: arrives: 0 arrival_declared event(s) for one declared " \
                        "arrival"
    assert failed[1].startswith("FAIL runner readers: arrives: arrival check: declared_arrival true with 0 "
                                "arrival_declared event(s)")
    assert failed[2].startswith("FAIL runner trip: the method failed: the method broke the arrival contract")
    assert "PASS contract" in out and "PASS dry run K" in out


def test_a_harness_whose_trip_calls_an_undeclared_role_is_not_conformant(checkout_copy):
    """Its trip asks a model through the agent core's RecordedGateway (a scripted stand-in: no money) as a role its
    contract does not declare: the suite's channel check, the runner's readers and the runner trip fail, naming the
    role; exit 1."""
    trip = scaffolded(checkout_copy, "talker") / "src" / "talker" / "trip.py"
    text = trip.read_text()
    old = "            observation = self._execute(self.executor.capture)\n            failed = 0\n"
    assert text.count(old) == 1
    trip.write_text(text.replace(old, '''            from mapnav_agent.events import RecordedGateway
            from mapnav_agent.gateways import GatewayTurn
            from mapnav_agent.testing.gateways import ScriptedGateway
            gateway = RecordedGateway(ScriptedGateway(trip_dir=self.dir, replies=lambda turn, index: "ok"),
                                      self.events, "navigator", sees=("request",), ledger=None)
            gateway.start_trip("You navigate by a map.", [], channels=("request",))
            gateway.ask(GatewayTurn("Where are you?", (), channels=("request",)), reason="localize")
''' + old))
    checked = mapnav(checkout_copy, "conformance", "--harness", "talker")
    out = lines(checked)
    assert checked.returncode == 1 and out[-1] == "talker: not conformant (3 failed)", out
    failed = [line for line in out if line.startswith("FAIL ")]
    assert failed == [
        "FAIL suite: trips: channels: calls of role 'navigator', which the contract does not declare",
        "FAIL runner readers: arrives: a call of role 'navigator', which the contract does not declare; ends: a call "
        "of role 'navigator', which the contract does not declare",
        "FAIL runner trip: a call of role 'navigator', which the contract does not declare (setting K, status "
        "COMPLETED, exit 0)"]


def test_a_hook_without_trips_or_with_one_kind_of_trip_fails_naming_it(checkout_copy):
    """The hook must define trips(folder) (an error of the suite's fixture, reported once), and its trips must hold
    one that declares arrival and one that does not."""
    hook = scaffolded(checkout_copy, "tripless") / "tests" / "conformance.py"
    text = hook.read_text()
    assert text.count("\ndef trips(folder):") == 1
    hook.write_text(text.replace("\ndef trips(folder):", "\ndef not_trips(folder):"))
    out = lines(mapnav(checkout_copy, "conformance", "--harness", "tripless"))
    failed = [line for line in out if line.startswith("FAIL ")]
    assert len(failed) == 1 and failed[0].startswith("FAIL suite: hook: the conformance hook ") and \
        failed[0].endswith("tripless/tests/conformance.py defines no ['trips']"), out
    assert out[-1] == "tripless: not conformant (1 failed)"
    hook = scaffolded(checkout_copy, "onekind") / "tests" / "conformance.py"
    text = hook.read_text()
    assert text.count('    return [folder / "arrives", folder / "ends"]') == 1
    hook.write_text(text.replace('    return [folder / "arrives", folder / "ends"]', '    return [folder / "arrives"]'))
    out = lines(mapnav(checkout_copy, "conformance", "--harness", "onekind"))
    assert [line for line in out if line.startswith("FAIL ")] == [
        "FAIL suite: trips: arrival contract: the hook's trips must hold one that declares arrival and one that does "
        "not (they all declare arrival)"], out


def test_a_harness_without_its_hook_fails_on_it_and_still_gets_the_other_checks(checkout_copy):
    folder = scaffolded(checkout_copy, "hookless")
    (folder / "tests" / "conformance.py").unlink()
    checked = mapnav(checkout_copy, "conformance", "--harness", "hookless")
    out = lines(checked)
    assert checked.returncode == 1 and out[-1] == "hookless: not conformant (2 failed)", out
    assert out[0] == ("FAIL files: harnesses/baselines/hookless lacks tests/conformance.py (the hook: "
                      "tests/conformance.py, see harnesses/reference/random_walk/tests/conformance.py)")
    assert "FAIL suite: no conformance hook (tests/conformance.py): nothing to run the shared checks through" in out
    assert "SKIP runner readers: the suite left no trips to read" in out
    assert "PASS runner trip: setting K, status COMPLETED, exit 0" in out


def test_conformance_refuses_an_unknown_harness_and_a_used_work_folder(tmp_path, capsys):
    with pytest.raises(SystemExit) as stopped:           # the argument parser's one-line refusal
        main(["conformance", "--harness", "no_such_harness"])
    assert stopped.value.code == 2
    assert "invalid choice: 'no_such_harness'" in capsys.readouterr().err
    (tmp_path / "used").mkdir()
    (tmp_path / "used" / "x").write_text("")
    assert main(["conformance", "--harness", "random_walk", "--out", str(tmp_path / "used")]) == 2
    assert capsys.readouterr().err == f"refused: --out {tmp_path / 'used'} is not an empty folder\n"


ISOLATION_SCRIPT = r'''
import json, sys, tempfile
from pathlib import Path
from mapnav_runner.paths import use_repository
use_repository()
from mapnav_runner import conformance
from mapnav_toolkit import semantic_families
path, registry, modules = list(sys.path), semantic_families.registry(), set(sys.modules)
out = {}
for name in sys.argv[1:]:
    out[name] = [c.line() for c in conformance.check(name, log=lambda line: None) if c.status == "FAIL"]
out["path_kept"] = sys.path == path
out["registry_kept"] = semantic_families.registry() == registry
out["plugin_left"] = conformance.STAND_IN_PERCEPTION_MODULE in set(sys.modules) - modules
folder = Path(tempfile.mkdtemp())
(folder / "later_family_plugin.py").write_text(conformance.STAND_IN_PERCEPTION)
sys.path.insert(0, str(folder))
try:
    import later_family_plugin
    out["later"] = "registered"
except Exception as exc:
    out["later"] = f"{type(exc).__name__}: {exc}"
print(json.dumps(out))
'''


def test_conformance_in_a_process_leaves_it_as_it_found_it(checkout_copy):
    """conformance.check in the caller's process (the runner's own test of every unpinned harness does that) twice,
    on two harnesses: each conformant, and afterwards sys.path, the perception family registry and the imported
    modules are what they were, so a later plug-in may register the same stand-in families (the reference-bound
    episode tests do) and a second check does not read the first one's deleted plug-in file."""
    for name, group in (("iso_ref", "reference"), ("iso_our", "ours")):
        made = mapnav(checkout_copy, "new-harness", name, "--group", group)
        assert made.returncode == 0, made.stderr
    env = {k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "MAPNAV_MACHINE")}
    env.update(PYTHONPATH=str(checkout_copy / "framework" / "runner" / "src"), PYTHONDONTWRITEBYTECODE="1",
               CUDA_VISIBLE_DEVICES="")
    proc = subprocess.run([sys.executable, "-B", "-c", ISOLATION_SCRIPT, "iso_our", "iso_ref"], capture_output=True,
                          text=True, env=env, cwd=checkout_copy, timeout=1800)
    assert proc.returncode == 0, proc.stdout + proc.stderr
    out = json.loads(proc.stdout.strip().splitlines()[-1])
    assert out == {"iso_our": [], "iso_ref": [], "path_kept": True, "registry_kept": True, "plugin_left": False,
                   "later": "registered"}, out


def test_a_harness_whose_describe_fails_is_not_conformant_and_gets_every_check(checkout_copy):
    """Its describe exits 3: the contract fails with its reason, each check that needs the contract fails in one line
    saying so (never asked again), the suite still runs (its own describe case calls cli.main in its process, so it
    passes; the runner built no command for it to parse), and the command exits 1 (not conformant), never 2."""
    main_file = scaffolded(checkout_copy, "brokendesc") / "src" / "brokendesc" / "__main__.py"
    main_file.write_text('import sys\nif "describe" in sys.argv:\n    sys.exit(3)\n' + main_file.read_text())
    checked = mapnav(checkout_copy, "conformance", "--harness", "brokendesc")
    out = lines(checked)
    assert checked.returncode == 1 and checked.stderr == "", checked.stdout + checked.stderr
    assert out[-1].startswith("brokendesc: not conformant (") and "refused" not in checked.stdout, out
    assert out[0] == "PASS files"
    assert out[1].startswith("FAIL contract: brokendesc describe: python -m brokendesc describe failed with exit "
                             "status 3")
    needs = "needs the harness's contract, which did not answer (see contract)"
    for name in ("config schema", "dry run", "runner readers", "runner trip"):
        assert f"FAIL {name}: {needs}" in out, (name, out)
    assert "FAIL suite: the runner's commands parse: the runner built no command for this harness" in out, out
    assert out[-1] == f"brokendesc: not conformant ({sum(line.startswith('FAIL ') for line in out)} failed)"


@pytest.mark.parametrize("name,words", [
    ("conformance", "the conformance hook's own module"), ("conftest", "its tests' own module"),
    ("test_trip_offline", "its tests' own module"), ("test_runner_events", "its tests' own module"),
    ("numpy", "already importable"), ("pytest", "already importable"), ("jsonschema", "already importable")])
def test_a_name_its_scaffold_could_not_pass_with_is_refused(name, words, capsys):
    """Names the scaffold's own hook and tests import as top-level modules, and names already importable in the
    runner's environment (an installed package the method or its suite imports), are refused: such a scaffold would
    be born not conformant."""
    assert words in (new_harness.name_problem(name) or ""), new_harness.name_problem(name)
    assert main(["new-harness", name]) == 2
    assert words in capsys.readouterr().err
    assert not any((group / name).exists() for group in HARNESS_GROUPS)


def test_a_declared_role_sent_an_undeclared_channel_is_named(tmp_path):
    """channel_problems on a hand-written record: a declared role's call carrying a channel its declaration does not
    name is a problem naming both; its declared channels alone are not."""
    from types import SimpleNamespace
    events = tmp_path / "events.jsonl"
    rows = [{"seq": 1, "kind": "model_call", "phase": "start", "role": "navigator",
             "data": {"channels": ["request", "map_image"]}},
            {"seq": 2, "kind": "model_call", "phase": "start", "role": "navigator", "data": {"channels": ["request"]}}]
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    navigator = SimpleNamespace(name="navigator", sees=("request",))
    assert conformance.channel_problems(events, [navigator]) == [
        "navigator was sent 'map_image', which its declaration ['request'] does not name"]
    assert conformance.channel_problems(events, [SimpleNamespace(name="navigator", sees=("request", "map_image"))]) \
        == []                                                                                     # the control


def test_a_scaffold_whose_contract_does_not_answer_leaves_nothing(tmp_path, monkeypatch):
    """A failure after the first file is written (here: its config files cannot be generated) removes every file the
    scaffold wrote, then refuses."""
    monkeypatch.setattr(new_harness, "HARNESSES", tmp_path / "harness")      # never into the checkout

    def no_answer(name):
        assert (tmp_path / "harness" / "baselines" / name / "README.md").is_file()        # written by then
        raise ValueError(f"{name} describe: gave no answer")
    monkeypatch.setattr(new_harness, "write_config_files", no_answer)
    with pytest.raises(ValueError, match="half_one describe: gave no answer"):
        new_harness.scaffold("half_one", "baselines")
    assert not (tmp_path / "harness" / "baselines" / "half_one").exists()


def test_a_baseline_without_upstream_a_drifted_schema_and_a_cut_event_line_fails_on_each(checkout_copy):
    """Three breaks in one scaffolded baseline, each named by its own check: its UPSTREAM.md is gone (files: MAINTAINING
    rule 6.2), its generated config schema is not the one its contract generates (config schema), and the last line
    of one hook trip's events.jsonl lost its newline, so the watchdog's reader (which reads complete lines only) never
    sees its trip_end although the post-run events check reads it (runner readers); the rest still pass; exit 1."""
    folder = scaffolded(checkout_copy, "unkempt")
    (folder / "UPSTREAM.md").unlink()
    schema = checkout_copy / "configs" / "schemas" / "config" / "v1" / "harnesses" / "unkempt.schema.json"
    schema.write_text(schema.read_text() + "\n")
    hook = folder / "tests" / "conformance.py"
    text = hook.read_text()
    old = '    return [folder / "arrives", folder / "ends"]'
    assert text.count(old) == 1
    hook.write_text(text.replace(old, '''    events = folder / "ends" / "events.jsonl"
    events.write_bytes(events.read_bytes().rstrip(b"\\n"))
''' + old))
    checked = mapnav(checkout_copy, "conformance", "--harness", "unkempt")
    out = lines(checked)
    assert checked.returncode == 1 and out[-1] == "unkempt: not conformant (3 failed)", out
    assert [line for line in out if line.startswith("FAIL ")] == [
        "FAIL files: harnesses/baselines/unkempt lacks UPSTREAM.md",
        "FAIL config schema: configs/schemas/config/v1/harnesses/unkempt.schema.json is missing or not the one its contract "
        "generates (./mapnav config-schemas --write)",
        "FAIL runner readers: ends: the watchdog's reader ends on 'limit', not trip_end"], out
    assert "PASS runner trip: setting K, status COMPLETED, exit 0" in out and out[out.index("PASS contract") - 1] \
        .startswith("FAIL files"), out


def _stand_in_trip(tmp_path, monkeypatch, settings, status, map_free=False, init_gate=None, channel_reads=None,
                   roles=(), offline_run=None, executed=None, free_options=None):
    """conformance._runner_trip over a stand-in run: the runner's execute replaced by one that writes a report.json of
    ``status`` (and ``init_gate``) whose every other check passed; returns its one check. ``roles``: the harness's
    model roles; ``offline_run``: the hook's OFFLINE_RUN, as the suite's trips manifest holds it; ``executed``: a dict
    that gets the spec and execute's keywords; ``free_options``: the contract's (by default, the offline run's
    options)."""
    from types import SimpleNamespace
    from mapnav_runner import episode
    tmp_path.mkdir(parents=True)
    experiments = tmp_path / "experiments"
    manifest = tmp_path / "suite" / "trips" / conformance.TRIPS_MANIFEST
    manifest.parent.mkdir(parents=True)
    manifest.write_text(json.dumps({"records": [], "offline_run": offline_run}))
    declared = {k: [v] for k, v in (offline_run or {}).items()} if free_options is None else free_options

    def free_in(options):
        return [f"{k}={v}" for k, v in (options or {}).items() if v in declared.get(k, ())]

    ctx = SimpleNamespace(design=SimpleNamespace(name="stand_in", roles=roles, settings=settings, map_free=map_free,
                                                 free_in=free_in),
                          work=tmp_path,
                          machine=SimpleNamespace(experiments=experiments), build_inputs=lambda: tmp_path / "inputs")
    ran = {}

    def make_spec(name, episode_id, machine, **kwargs):
        ran.update(kwargs)
        return kwargs

    def execute(spec, machine, **kwargs):
        if executed is not None:
            executed.update(spec=spec, **kwargs)
        report = experiments / "runs" / "stand_in" / "conformance" / "report.json"
        report.parent.mkdir(parents=True)
        report.write_text(json.dumps({"status": status, "method_failure": None, "method_exit_status": 1,
                                      "arrival_check": {"ok": True}, "config_check": {"ok": True},
                                      "events_check": {"valid": True}, "leak_scan": {"clean": True},
                                      "init_gate": init_gate, "channel_reads": channel_reads}))
    monkeypatch.setattr(episode, "make_spec", make_spec)
    monkeypatch.setattr(episode, "execute", execute)
    [found] = conformance._runner_trip(ctx)
    return ran.get("setting"), found.line()


def test_a_runner_trip_served_a_channel_above_the_methods_privilege_fails(tmp_path, monkeypatch):
    """fw-16: a channel hit fails the trip as a leak hit does; a clean or unrecorded audit does not (the controls)."""
    hit = {"clean": False, "hits_total": 1}
    _, line = _stand_in_trip(tmp_path / "hit", monkeypatch, ("U",), "COMPLETED", channel_reads=hit)
    assert line.startswith("FAIL runner trip: channel reads not clean"), line
    for name, audit in (("clean", {"clean": True}), ("none", None)):
        assert _stand_in_trip(tmp_path / name, monkeypatch, ("U",), "COMPLETED", channel_reads=audit)[1].startswith(
            "PASS runner trip")


def test_a_harness_with_model_roles_runs_its_runner_trip_only_under_its_hook_s_offline_run(tmp_path, monkeypatch):
    """Tier 2 (fw-13): a harness with a model role and no OFFLINE_RUN in its hook is skipped, naming why (a full run
    would call paid models); with one, the trip runs as ./mapnav run --sim kinematic does, the hook's options on the
    spec and model calls allowed (the run calls none), and the check line names the offline run. A harness with no
    model role runs with no option and model calls not allowed (the control)."""
    from types import SimpleNamespace
    navigator = (SimpleNamespace(name="navigator"),)
    ran = {}
    _, line = _stand_in_trip(tmp_path / "none", monkeypatch, ("K",), "COMPLETED", roles=navigator, executed=ran)
    assert line == ("SKIP runner trip: it has model roles (navigator): a full run calls paid models, and its hook names "
                    "no OFFLINE_RUN (the options under which it calls none); its hook's stand-in trips carry its events")
    assert ran == {}
    _, line = _stand_in_trip(tmp_path / "free", monkeypatch, ("K",), "COMPLETED", roles=navigator,
                             offline_run={"cell": "free_cell"}, executed=ran)
    assert line == 'PASS runner trip: setting K, status COMPLETED, exit 1, offline run {"cell": "free_cell"}'
    assert ran["spec"]["options"] == {"cell": "free_cell"} and ran["spec"]["sim"] == "kinematic"
    assert ran["allow_model_calls"] is True
    ran.clear()
    _, line = _stand_in_trip(tmp_path / "undeclared", monkeypatch, ("K",), "COMPLETED", roles=navigator,
                             offline_run={"cell": "paid_cell"}, free_options={"cell": ["free_cell"]}, executed=ran)
    assert line == ('FAIL runner trip: its hook\'s OFFLINE_RUN {"cell": "paid_cell"} is no run its contract declares free '
                    "(free_options), so it may call a paid model; declare the option values whose runs call no model in "
                    "its contract")
    assert ran == {}                                   # refused before anything runs
    _, line = _stand_in_trip(tmp_path / "no_roles", monkeypatch, ("K",), "COMPLETED", executed=ran)
    assert line == "PASS runner trip: setting K, status COMPLETED, exit 1"
    assert ran["spec"]["options"] == {} and ran["allow_model_calls"] is False


def test_an_offline_run_whose_model_calls_report_a_cost_or_none_is_named(tmp_path):
    """An OFFLINE_RUN calls no model, so an ended model_call row with a cost names it, and so does one that reports no
    cost (a client that tells none may have called a paid model); a cost of 0.0 (MIP's scripted endpoint), a start row
    and other kinds do not (the controls)."""
    events = tmp_path / "events.jsonl"
    rows = [{"kind": "model_call", "phase": "end", "data": {"usage": {"call_index": 1, "cost_usd": 0.0}}},
            {"kind": "model_call", "phase": "start", "data": {}}, {"kind": "tool_call", "data": {"usage": {"cost_usd": 1}}},
            {"kind": "model_call", "phase": "end", "data": {"usage": {"call_index": 2, "cost_usd": 0.25}}},
            {"kind": "model_call", "phase": "end", "data": {"usage": {"call_index": 3, "cost_usd": None}}},
            {"kind": "model_call", "phase": "end", "data": {"ok": False}}]
    events.write_text("".join(json.dumps(row) + "\n" for row in rows))
    assert conformance.paid_calls(events) == ["the offline run paid a model: call 2 cost 0.25 USD",
                                              "the offline run's call 3 reports no cost, so it is not shown free",
                                              "the offline run's call None reports no cost, so it is not shown free"]


@pytest.mark.parametrize("status", ["METHOD_ENDED_BEFORE_INIT", "INIT_GATE_FAILED"])
def test_a_setting_k_runner_trip_must_complete(tmp_path, monkeypatch, status):
    """A setting-K trip knows its start (its init gate is given), so ending before init, or at a failed gate, is a
    broken harness: FAIL naming the status; COMPLETED passes (the control)."""
    assert _stand_in_trip(tmp_path / "bad", monkeypatch, ("U", "K"), status) == (
        "K", f"FAIL runner trip: status {status}: a trip in setting K knows its start, so it must end COMPLETED "
             f"(setting K, status {status}, exit 1)")
    assert _stand_in_trip(tmp_path / "good", monkeypatch, ("U", "K"), "COMPLETED") == (
        "K", "PASS runner trip: setting K, status COMPLETED, exit 1")


@pytest.mark.parametrize("status", ["COMPLETED", "METHOD_ENDED_BEFORE_INIT", "INIT_GATE_FAILED"])
def test_a_setting_u_runner_trip_may_end_before_init(tmp_path, monkeypatch, status):
    """A setting-U trip that never localized (METHOD_ENDED_BEFORE_INIT) or failed its gate did not fail as a method: it
    passes, as COMPLETED does; METHOD_FAILED does not (the control)."""
    assert _stand_in_trip(tmp_path / "ok", monkeypatch, ("U",), status) == (
        "U", f"PASS runner trip: setting U, status {status}, exit 1")
    setting, line = _stand_in_trip(tmp_path / "failed", monkeypatch, ("U",), "METHOD_FAILED")
    assert line.startswith("FAIL runner trip: status METHOD_FAILED"), line


@pytest.mark.parametrize("status", ["METHOD_ENDED_BEFORE_INIT", "INIT_GATE_FAILED"])
def test_a_map_free_harness_s_runner_trip_runs_u_and_must_complete_with_no_start_check(tmp_path, monkeypatch, status):
    """A map-free harness that runs U has its runner trip in U (the primary setting): it has no start check, so it must
    end COMPLETED and its report must record the check as not applicable; ending before init or at a gate, or a
    COMPLETED trip whose report says the gate passed, is a broken harness. The control: COMPLETED, not applicable."""
    na = {"setting": "U", "status": "not_applicable", "pass": None, "reason": "map-free: no localization on a map"}
    assert _stand_in_trip(tmp_path / "bad", monkeypatch, ("U", "K"), status, map_free=True, init_gate=na) == (
        "U", f"FAIL runner trip: status {status}: a map-free trip in setting U has no start check, so it must end "
             f"COMPLETED (setting U, status {status}, exit 1)")
    setting, line = _stand_in_trip(tmp_path / "passed", monkeypatch, ("U", "K"), "COMPLETED", map_free=True,
                                   init_gate={"setting": "U", "pass": True})
    assert setting == "U" and line.startswith("FAIL runner trip: a map-free trip in setting U records its start check "
                                              "as not applicable, not {"), line
    assert _stand_in_trip(tmp_path / "good", monkeypatch, ("U", "K"), "COMPLETED", map_free=True, init_gate=na) == (
        "U", "PASS runner trip: setting U, status COMPLETED, exit 1")
    assert _stand_in_trip(tmp_path / "k_only", monkeypatch, ("K",), "COMPLETED", map_free=True)[0] == "K"


# Our harness has a model role: its runner trip runs under its hook's OFFLINE_RUN (a cell on MIP's scripted endpoint:
# the real CLI, no model), as a --sim kinematic run (tier 2, fw-13).
OURS = ("mip_nav",)
OFFLINE_CELLS = {"mip_nav": "map2world_free_walk"}


@pytest.mark.parametrize("name", OURS)
def test_our_harnesses_are_conformant(name, capsys):
    """Each of ours passes ./mapnav conformance through its hook (tests/conformance.py): every check PASS, the runner
    trip a whole episode on the CPU world under the hook's OFFLINE_RUN; the suite ran (its trips, the event format, the
    arrival contract, the channels) and the runner's readers read its trips. A check that regresses, or a hook that
    stops producing trips, fails here."""
    assert main(["conformance", "--harness", name]) == 0
    out = capsys.readouterr().out.strip().splitlines()
    settings = {"mip_nav": ["U", "K", "oracle-pose", "oracle-start-route", "oracle-ask-where"]}[name]
    assert [line.split(":")[0] for line in out[:-1]] == (
        ["PASS files", "PASS contract", "PASS config schema"] + [f"PASS dry run {s}" for s in settings]
        + ["PASS suite", "PASS runner readers", "PASS runner trip"]), out
    assert out[-1] == f"{name}: conformant", out
    assert out[-2] == ('PASS runner trip: setting K, status COMPLETED, exit 0, offline run '
                       f'{{"cell": "{OFFLINE_CELLS[name]}"}}'), out
    suite = next(line for line in out if line.startswith("PASS suite"))
    passed = int(suite.split(": ")[1].split(" passed")[0])
    assert passed >= 40, suite          # every command-contract case, the commands parse and the three trip checks


def test_every_pinned_harness_has_a_hook():
    """Every harness the runner's tests pin (ours and the reference bounds) has its conformance hook, so conformance
    holds it as it holds any other; the pins add the exact commands of its paid runs on top (MAINTAINING.md 6.1)."""
    import pin_design_contract as pin
    from mapnav_runner import designs
    assert set(OURS) < set(pin.PINNED)
    assert [name for name in pin.PINNED if not (designs.get(name).folder / conformance.HOOK).is_file()] == []


@pytest.mark.parametrize("error", [ValueError, RuntimeError])
def test_a_later_check_that_raises_is_its_fail_line_and_the_rest_still_run(error, monkeypatch, capsys):
    """A check after the contract whose body raises (a ValueError, as a reader's json.loads of a cut file does, or
    any other exception) is a FAIL line with its reason; the checks after it still run and the command exits 1, never
    a refusal (exit 2) or a traceback."""
    def passes(label):
        return lambda ctx: [conformance.Check(label, "PASS")]

    def raises(ctx):
        raise error("the trips manifest is cut short")
    steps = [(label, raises if label == "dry run" else passes(label), needs) for label, _, needs in conformance.STEPS]
    steps[1] = ("contract", lambda ctx: (setattr(ctx, "contract_answered", True), [conformance.Check(
        "contract", "PASS")])[1], False)
    monkeypatch.setattr(conformance, "STEPS", tuple(steps))
    assert main(["conformance", "--harness", "random_walk"]) == 1
    captured = capsys.readouterr()
    reason = ("" if error is ValueError else f"{error.__name__}: ") + "the trips manifest is cut short"
    assert captured.out.splitlines() == [
        "PASS files", "PASS contract", "PASS config schema", f"FAIL dry run: {reason}", "PASS suite",
        "PASS runner readers", "PASS runner trip", "random_walk: not conformant (1 failed)"], captured
    assert captured.err == ""


def test_a_run_s_calls_are_checked_against_its_options_declaration(tmp_path):
    """Round 3 T5 (F5): the runner's channel check takes the roles as a run's resolved options declare them (``Design.roles_in``).
    mip_nav's go_to point shows the navigator depth_point and its working_map graph the map tool's result: a call carrying either
    passes with that run's roles and is refused with the base roles (``Design.roles``, every run's), naming the channel. Control: a
    run at the defaults declares the base roles exactly."""
    import json as _json
    events = tmp_path / "calls.jsonl"
    design = designs.get("mip_nav")
    base = {role.name: role.sees for role in design.roles}
    assert {role.name: role.sees for role in design.roles_in({})} == base == {
        role.name: role.sees for role in design.roles_in({"go_to": "off", "working_map": "off"})}
    for options, channel in (({"go_to": "point"}, "depth_point"), ({"working_map": "graph"}, "tool_result:map")):
        events.write_text(_json.dumps({"seq": 1, "kind": "model_call", "phase": "start", "role": "navigator",
                                       "data": {"channels": ["request", "tool_result:step", channel]}}) + "\n")
        assert conformance.channel_problems(events, design.roles_in(options)) == [], options
        problems = conformance.channel_problems(events, design.roles)
        assert len(problems) == 1 and f"sent {channel!r}" in problems[0], options


@pytest.mark.parametrize("options, channel", [({"working_map": "graph"}, "tool_result:map"), ({"go_to": "point"}, "depth_point")])
def test_the_two_conformance_call_sites_check_a_trip_against_its_own_options(tmp_path, options, channel):
    """Round 3 T5 (N-d): the suite trip's check (``trip_channel_problems``, which ``_runner_readers`` makes, reading the options from
    the trip's report.json, ``_trip_options``) and the runner trip's (``run_channel_problems``, which ``_runner_trip`` makes from its
    report's ``config.options``) pass a call that shows what the run's options add (the owned map's tool result, approved for test
    rows; go_to's depth_point) and refuse it for a run at the defaults, naming the channel."""
    import json as _json
    design = designs.get("mip_nav")
    records = tmp_path / "trip"
    records.mkdir()
    (records / "events.jsonl").write_text(_json.dumps({"seq": 1, "kind": "model_call", "phase": "start", "role": "navigator",
                                                       "data": {"channels": ["request", "tool_result:step", channel]}}) + "\n")
    report = {"config": {"options": options}}
    (records / "report.json").write_text(_json.dumps(report))
    assert conformance._trip_options(records) == options
    assert conformance.trip_channel_problems(design, records) == []
    assert conformance.run_channel_problems(design, report, records / "events.jsonl") == []
    (records / "report.json").unlink()                                       # a hook's trip: no report, every option at its default
    refused = conformance.trip_channel_problems(design, records)
    assert len(refused) == 1 and f"sent {channel!r}" in refused[0]
    refused = conformance.run_channel_problems(design, {"config": {"options": {}}}, records / "events.jsonl")
    assert len(refused) == 1 and f"sent {channel!r}" in refused[0]
