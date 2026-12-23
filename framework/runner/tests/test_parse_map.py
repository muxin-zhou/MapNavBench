"""``./mapnav parse-map`` (``parse_map_cli``): the runner starts the parse call as a process of its own; without
``--allow-model-calls`` it is a free dry run that prints the parse's key, prompt sha256 and estimate and writes nothing;
the call's process gets the profile's method Python and CLI, this checkout's toolkit and agent core, and no
``MAPNAV_*`` variable. The runner still hands a harness no topology: a method gets the raw map and parses it itself."""
import dataclasses
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from mapnav_runner import designs, parse_map_cli
from mapnav_runner.__main__ import main
from mapnav_runner.machine import Machine
from mapnav_runner.paths import AGENT_SRC, EVAL_SRC, TOOLKIT_SRC
from mapnav_toolkit import map_parse

ROOT = Path(__file__).resolve().parents[3]
L2_MAP = ROOT / "data" / "maps" / "area_C" / "L2" / "map.png"


def profile(tmp_path, **extra):
    path = tmp_path / "machine.json"
    path.write_text(json.dumps({"experiments": str(tmp_path / "experiments"), "method_python": sys.executable,
                                **extra}))
    return path


def seeded_cache(folder, level="L2"):
    """A fresh cache seeded from one area C parse record, and that record's summed reported cost: the dry run's
    estimate then rests on this entry alone, never on whatever the committed cache holds (an outsider commits new
    entries there: framework/toolkit/README.md, MAINTAINING section 13)."""
    prior = ROOT / "data" / "areas" / "area_C" / level / "prior"
    map_parse.seed(prior / "parse_record.json", prior / "topology.json", ROOT / "data" / "maps" / "area_C" / level / "map.png",
                   seeded_from=f"data/areas/area_C/{level}/prior/parse_record.json", cache=folder)
    record = json.loads((prior / "parse_record.json").read_text())
    return round(sum(c["cost_usd_reported"] for c in record["calls"]), 2)


def test_a_dry_run_prints_the_key_the_prompt_sha_and_the_estimate_and_writes_nothing(tmp_path, capfd, monkeypatch):
    """Relative --map and --cache, from a folder that is not the checkout (the call's process runs in the checkout):
    the runner hands both on as absolute paths, so the estimate comes from the given cache's one entry."""
    new_map = tmp_path / "new.png"
    new_map.write_bytes(L2_MAP.read_bytes() + b"x")
    cost = seeded_cache(tmp_path / "cache")
    committed_before = sorted(p.name for p in map_parse.CACHE.iterdir())
    monkeypatch.chdir(tmp_path)
    assert main(["parse-map", "--map", "new.png", "--cache", "cache", "--machine", str(profile(tmp_path))]) == 0
    out = json.loads(capfd.readouterr().out)
    key = map_parse.ParseKey.of(map_parse.sha256_of(new_map))
    assert out["mode"] == "dry-run" and out["key"] == key.as_dict() and out["key_id"] == key.id
    assert out["prompt_sha256"] == map_parse.PARSE_STEP.prompt_sha256
    assert out["estimate"]["usd_low"] == out["estimate"]["usd_high"] == cost and out["estimate"]["basis_entries"] == 1
    assert not (tmp_path / "experiments").exists() and len(list((tmp_path / "cache").iterdir())) == 1
    assert sorted(p.name for p in map_parse.CACHE.iterdir()) == committed_before


def test_an_effort_the_backend_refuses_is_refused_before_anything_is_made(tmp_path, capfd):
    """Dry run and paid run alike: the call's process refuses '--effort turbo' with the gateway's own check before the
    profile's records folder (<experiments>/parses/) exists."""
    new_map = tmp_path / "new.png"
    new_map.write_bytes(L2_MAP.read_bytes() + b"x")
    seeded_cache(tmp_path / "cache")
    for paid in ([], ["--allow-model-calls"]):
        assert main(["parse-map", "--map", str(new_map), "--cache", str(tmp_path / "cache"), "--effort", "turbo",
                     "--machine", str(profile(tmp_path)), *paid]) == 2
        captured = capfd.readouterr()
        assert captured.out == "" and "effort must be one of" in captured.err and "Traceback" not in captured.err
        assert not (tmp_path / "experiments").exists()


def test_a_cached_map_answers_from_the_cache(tmp_path, capfd):
    assert main(["parse-map", "--map", str(L2_MAP), "--machine", str(profile(tmp_path)), "--allow-model-calls"]) == 0
    assert json.loads(capfd.readouterr().out)["mode"] == "cached"
    assert not (tmp_path / "experiments").exists()


def test_a_missing_map_is_refused_in_one_line(tmp_path, capfd):
    assert main(["parse-map", "--map", str(tmp_path / "none.png"), "--machine", str(profile(tmp_path))]) == 2
    assert capfd.readouterr().err.startswith("refused: --map")


def test_the_call_s_process_gets_the_profile_s_python_and_cli_and_no_mapnav_variable(tmp_path):
    machine = Machine(method_python="/opt/py", cli={"claude": Path("/opt/claude")}, experiments=tmp_path / "e")
    args = SimpleNamespace(map=str(L2_MAP), model=None, effort=None, backend=None, executable=None, timeout_s=None,
                           records=None, cache=None, show_prompt=False, allow_model_calls=True)
    cmd = parse_map_cli.command(args, machine)
    assert "--cache" not in cmd and "--timeout-s" not in cmd
    given = parse_map_cli.command(SimpleNamespace(**{**vars(args), "cache": "c", "timeout_s": 60.0}), machine)
    assert given[given.index("--cache") + 1] == str(Path("c").absolute())
    assert float(given[given.index("--timeout-s") + 1]) == 60.0
    assert cmd[:4] == ["/opt/py", "-B", "-m", "mapnav_agent.map_parsing"]
    assert cmd[cmd.index("--executable") + 1] == "/opt/claude"
    assert cmd[cmd.index("--records-root") + 1] == str(tmp_path / "e" / "parses") and cmd[-1] == "--allow-model-calls"
    env = parse_map_cli.environment(tmp_path / "client",
                                    {"PATH": "/bin", "HOME": "/h", "MAPNAV_REPO": "/r", "PYTHONPATH": "/x"})
    assert env["PYTHONPATH"].split(":") == [str(TOOLKIT_SRC), str(AGENT_SRC), str(tmp_path / "client")]
    assert str(EVAL_SRC) not in env["PYTHONPATH"]                      # the staged client only, never the evaluator
    assert not any(k.startswith("MAPNAV_") for k in env) and env["HOME"] == "/h"
    reread = parse_map_cli.command(SimpleNamespace(**{**vars(args), "from_record": "r", "allow_model_calls": False}),
                                   machine)
    assert reread[reread.index("--from-record") + 1] == str(Path("r").absolute())
    assert "--allow-model-calls" not in reread
    gpt = parse_map_cli.command(SimpleNamespace(**{**vars(args), "model": "gpt-5.5"}), machine)
    assert "--executable" not in gpt                                   # no codex CLI in this profile


def test_the_runner_still_hands_a_harness_no_topology():
    """R10: a harness's command carries the raw map and no parse (no field of the call, no flag in any pinned case)."""
    assert not [f.name for f in dataclasses.fields(designs.MethodCall) if "topolog" in f.name or "parse" in f.name]
    pinned = (ROOT / "framework" / "runner" / "tests" / "data" / "design_contract.json").read_text()
    assert "--map" in pinned and "--topology" not in pinned and "topology.json" not in pinned
