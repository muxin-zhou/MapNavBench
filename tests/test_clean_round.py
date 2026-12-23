"""The clean round's driver (scripts/clean_round.py) and its watcher's helper (scripts/clean_round_check.py), offline:
every run is a stand-in runner that writes a run folder as the real one does (report.json, config.json, the scored
record, the manifest, the session's inputs, the pictures sent); no model, no simulator, no network.

What is held: the plan makes complete blocks, each cell once, in the analysis plan's order (the real plan: groups
b to e); the dry run starts nothing and shows the schedule, the price and the time; the paid commands refuse without
--allow-model-calls and before a failed gate; a lane runs each cell once and books its cost; stop and go on (also
after a kill) lose and repeat no run; the money limit holds for one lane, for two lanes at once, and counts booked
spend, earlier journals and run folders no journal knows; a cost is unknown (never zero) when a call has no price; the
journal refuses a torn line and an amount that is not finite; technical failures and void runs are tried again by the
fixed rule; a run's class (void, rescore or counts) never depends on its outcome; a fault that would hit other runs
stops the lane at once, three bad runs in a row and an unknown cost stop it too; no Claude run starts in the quiet
time before the lane's midnight; results name the one folder that counts for each cell."""
import contextlib
import csv
import random
import datetime as dt
import fcntl
import hashlib
import json
import math
import os
from pathlib import Path
import struct
import subprocess
import sys
import time
import zlib

import pytest

from mapnav_eval.score.record import SCHEMA_VERSION
from mapnav_toolkit.testing.siblings import sibling

ROOT = Path(__file__).resolve().parents[1]
DRIVER = ROOT / "scripts" / "clean_round.py"
cr = sibling(DRIVER, "clean_round")
check = sibling(ROOT / "scripts" / "clean_round_check.py", "clean_round_check")

FAKE_RUNNER = r'''
import json, os, struct, sys, time, zlib, datetime
from pathlib import Path
args = sys.argv[1:]
def opt(name, many=False):
    vals = [args[i + 1] for i, a in enumerate(args) if a == name]
    return vals if many else (vals[0] if vals else None)
calls = Path(os.environ["FAKE_CALLS"])
with open(calls, "a") as fh:
    fh.write(json.dumps(args) + "\n")
n_call = sum(1 for line in calls.read_text().split("\n") if line.strip())
ep, setting, rep = opt("--episode"), opt("--setting"), int(opt("--repeat"))
model = opt("--model").split("=", 1)[1]; backend = opt("--backend").split("=", 1)[1]; effort = opt("--effort").split("=", 1)[1]
options = dict(o.split("=", 1) for o in opt("--option", True))
key = f"{ep}|{setting}|{model}|r{rep}"
if os.environ.get("FAKE_MARKS_LOG"):             # the marks the lane put into this run's environment
    with open(os.environ["FAKE_MARKS_LOG"], "a") as fh:
        fh.write(json.dumps([os.environ.get("CLEAN_ROUND_ATTEMPT"), os.environ.get("CLEAN_ROUND_STATE")]) + "\n")
if os.environ.get("FAKE_ENV_LOG"):               # the nodes this launch was told to leave out
    with open(os.environ["FAKE_ENV_LOG"], "a") as fh:
        fh.write(json.dumps([n_call, os.environ.get("MAPNAV_SIM_EXCLUDE"), key]) + "\n")
scen = json.loads(Path(os.environ["FAKE_SCENARIO"]).read_text()) if os.environ.get("FAKE_SCENARIO") else {}
done = [a for a in (json.loads(l) for l in calls.read_text().split("\n") if l.strip())
        if a[a.index("--episode") + 1] == ep and a[a.index("--setting") + 1] == setting
        and a[a.index("--model") + 1].endswith(model) and a[a.index("--repeat") + 1] == str(rep)]
plan = scen.get(key, scen.get("*", ["ok"]))
what = plan[min(len(done), len(plan)) - 1] if plan else "ok"
if os.environ.get("FAKE_STOP_AT") and n_call == int(os.environ["FAKE_STOP_AT"]):
    Path(os.environ["FAKE_STOP_FILE"]).write_text("stop\n")
time.sleep(float(os.environ.get("FAKE_SLEEP", "0")))
if what == "refused":
    print("refused: a stand-in refusal"); sys.exit(2)
area = ep.split("-")[0][len("area_ml"):]; level = ep.split("-")[1]
man = json.loads(Path("data/mapladder", f"area_ml{area}.json").read_text())
stamp = datetime.datetime.now(datetime.timezone.utc).strftime("%Y%m%dT%H%M%S%f")
d = Path(os.environ["FAKE_RUNS_DIR"]) / f"{ep}-r{rep}-{stamp}"
(d / "evaluation").mkdir(parents=True); (d / "method" / "mip" / "run").mkdir(parents=True)
(d / "method" / "looks" / "L1").mkdir(parents=True)
cfg = {"episode_id": ep, "setting": setting, "repeat": rep, "options": options,
       "models": {"navigator": {"model": model, "backend": backend, "effort": effort}}}
(d / "config.json").write_text(json.dumps(cfg))
status = {"ok": "COMPLETED", "busy": "SIM_BUSY", "sim_failed": "SIMULATOR_FAILED", "provider_failed": "PROVIDER_FAILED",
          "sim_failed_unnamed": "SIMULATOR_FAILED",
          "method_failed": "METHOD_FAILED", "method_crash": "METHOD_FAILED",
          "placement": "PLACEMENT_REJECTED"}.get(what, "COMPLETED")
if what == "crash":
    sys.exit(1)
blank = options.get("map_condition") in ("blank", "withheld")
pins = dict(man["files"])
for extra in (man.get("silent_levels") or {}).values():
    pins.update(extra.get("files") or {})
parses = man.get("drawn_parses" if options.get("map_reader") == "drawn" else "parses") or {}
world = opt("--world")
ran_world = json.loads(Path(world).read_text())["world_sha256"] if world else "w0" * 32
cost = None if what == "cost_unknown" else float(os.environ.get("FAKE_COST", "1.25"))
rep_json = {
    "status": status, "config": cfg,
    "method_source": {"commit": os.environ["FAKE_COMMIT"] if what != "wrong_commit" else "0" * 40},
    "worktree": {"clean": True},
    "method_command": ["stand-in method"],
    "method_result": {"calls": 5, "usage_by_role": {"navigator": {
        "calls": 5, "client_versions": [os.environ["FAKE_VERSION_" + backend]],
        **({} if what == "cost_unknown" else {"input_tokens": 0, "cache_read_tokens": 0, "cache_write_tokens": 0,
                                              "output_tokens": 0})}}},
    "models": {"navigator": {"reported": [model] if backend == "claude" else []}},
    "inputs_sha256": {"map": "f" * 64 if what == "wrong_map" else pins[f"maps/{level}/map.png"]["sha256"]},
    "map_reading": {} if blank else {"parse_sha256": parses[level]["topology_sha256"], "cached": True},
    **({} if blank else {"planned_parse": {"key_id": "k" * 40, "topology_sha256": "0" * 64 if what == "other_text"
                                           else parses[level]["topology_sha256"]}}),
    "caps_check": {"cost_usd": {"priced": cost, "unpriced_calls": 0}, "model_calls": {"charged": 5}},
    "evaluation": {"path_length_m": 0.1 if what == "still" else 12.0}}
rep_json["row_identity"] = {"world_sha256": ran_world}
if os.environ.get("FAKE_COORD_RULE", "2") != "none":
    rep_json["leak_scan"] = {"coordinate_rule": int(os.environ.get("FAKE_COORD_RULE", "2"))}
if what == "sim_failed":
    rep_json["truth_dump"] = {"error": {"type": "SimCrashed", "message": "server exit status -9"}}
if what == "provider_failed":
    rep_json["provider_failure"] = {"provider": {"api_error_status": 529, "api_error": "overloaded_error",
                                                 "api_error_origin": "provider"}, "kind": "overloaded",
                                    "message": "the provider was overloaded", "record_path": "calls/0003",
                                    "trace_file": None}
if os.environ.get("FAKE_SITE_CODE"):
    rep_json["sim"] = {"site": {"name": "a site", "inputs_verified": {"count": 7, "mismatches": [], "code": {
        "/site/code/framework/eval/src": os.environ["FAKE_SITE_CODE"]}}}}
if status == "SIM_BUSY":
    rep_json = {"status": "SIM_BUSY", "config": cfg}
job = None
if os.environ.get("FAKE_GPU"):                   # the site's job as its host saw it at its start, call by call
    job = json.loads(os.environ["FAKE_GPU"])
    job = job[min(n_call, len(job)) - 1]
if what.startswith("gpu:"):                      # the same for one try of a run: gpu:NODE:MiB (no race between lanes)
    job = [what.split(":")[1], int(what.split(":")[2])]
if job:
    rep_json.setdefault("sim", {}).setdefault("site", {})["job"] = {"slurm_node": job[0], "gpus": [
        f"NVIDIA RTX 5000 Ada Generation, 570.195.03, 32760 MiB, {used} MiB" for used in job[1:]]}
if status == "SIM_BUSY" and os.environ.get("FAKE_SERVER_LOG"):    # the site's start wrapper's refusal, in its log
    (d / "evaluation" / "harness").mkdir(parents=True)
    (d / "evaluation" / "harness" / "server_0001.log").write_text(os.environ["FAKE_SERVER_LOG"])
if what in ("method_crash", "placement"):        # no result.json: no usage, no reading, no model named
    rep_json.pop("map_reading")
    rep_json["method_result"] = None
    rep_json["models"] = {"navigator": {"reported": []}}
    rep_json["caps_check"] = {"cost_usd": {"priced": 0.0, "unpriced_calls": 0}, "model_calls": {"charged": 0}}
(d / "report.json").write_text(json.dumps(rep_json))
if status in ("COMPLETED", "PROVIDER_FAILED", "METHOD_FAILED") and what != "no_record":
    integ = {"leak_scan": "hits" if what in ("leak", "unpinned_leak") else "clean", "leak_hits": {"count": 1, "files": ["x"]}}
    if backend == "claude":
        integ["client_text"] = "unpinned" if what in ("unpinned", "unpinned_leak") else "pinned"
    outcome = json.loads(os.environ.get("FAKE_OUTCOME", '{"success": true}'))
    (d / "evaluation" / "episode_record.json").write_text(json.dumps(
        {"schema_version": os.environ["FAKE_SCHEMA"], "integrity": integ, "outcome": outcome,
         "identity": {"world_sha256": ran_world},
         "failure_class": {"METHOD_FAILED": "C", "PROVIDER_FAILED": "D"}.get(status),
         **({"failure": {"type": "ProviderUnavailable", "problems": ["api_error_status 529"],
                         "message": "the provider was overloaded"}} if status == "PROVIDER_FAILED" else {}),
         "ids": {"row_label": options.get("row_label"), "seed": 11, "repeat": rep, "episode_id": ep, "run_id": d.name}}))
    stage = "e" * 64 if what == "other_stage" else "5" * 64
    (d / "evaluation" / "episode_scoring.json").write_text(json.dumps(
        {"scorer": "mapnav-score-8", "sha256": "9" * 64, "harness": {"tag": None, "commit": os.environ["FAKE_COMMIT"]
                                                                     + ":framework/eval"},
         "params": {"purpose": "comparison", "scene": {"stage_sha256": stage, "policy_sha256": None,
                                                       "backend": "isaac_capsule"}, "goal_area": "the goal"}}))
words = "other words" if what == "other_words" else "the briefing"
(d / "method" / "mip" / "run" / "episode_0.jsonl").write_text(json.dumps(
    {"kind": "session_inputs", "system_prompt": words, "first_prompt": "the opening", "effort_sent": effort,
     "tool_schemas": [{"name": "observe"}, {"name": "step"}]}) + "\n")
if backend == "codex" and rep_json.get("method_result") is not None:
    # the Codex client's own record of the session, in the form the client writes it: one file, one turn
    home = d / "method" / "mip" / "run" / "codex_home" / "episode_0" / "sessions" / "2026" / "12" / "19"
    home.mkdir(parents=True)
    ran = "gpt-another" if what == "other_model" else model
    rows = [{"type": "session_meta", "payload": {"model_provider": "openai"}},
            {"type": "turn_context", "payload": {"turn_id": "t1", "model": ran, "effort": effort, "collaboration_mode": {
                "settings": {"model": ran, "reasoning_effort": effort}}}},
            {"type": "world_state", "payload": {"state": {"model": {"model": ran}, "collaboration_mode": {"model": ran}}}},
            {"type": "event_msg", "payload": {"type": "thread_settings_applied", "thread_settings": {
                "model": ran, "reasoning_effort": effort, "model_provider_id": "openai",
                "collaboration_mode": {"settings": {"model": ran, "reasoning_effort": effort}}}}}]
    rows += [{"type": "token_usage_record", "payload": {"turn_id": "t1"}} for _ in range(5)]
    (home / "rollout-stand-in.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
def png(path, value):
    w = h = 16
    raw = b"".join(b"\x00" + bytes((0 if value == 0 else (60 if (x + y) % 2 else 180)) for x in range(w)) for y in range(h))
    chunk = lambda t, b: struct.pack(">I", len(b)) + t + b + struct.pack(">I", zlib.crc32(t + b) & 0xffffffff)
    path.write_bytes(b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
                     + chunk(b"IDAT", zlib.compress(raw)) + chunk(b"IEND", b""))
for b in ("000", "090"):
    png(d / "method" / "looks" / "L1" / f"front_b{b}.640x360.png", 0 if what == "black" else 1)
(d / "manifest.json").write_text(json.dumps({"status": "finalized"}))
if what == "two_folders":                # a second folder of the same config, and no word of which is its own
    import shutil
    shutil.copytree(d, d.with_name(d.name + "9"))      # a name of the runner's form, one digit more
elif what != "no_folder_line":
    print(f"run folder: {d}")
sys.exit(0 if status == "COMPLETED" else 1)
'''


def git(cwd, *args):
    return subprocess.run(["git", "-C", str(cwd), *args], check=True, capture_output=True, text=True).stdout.strip()


def closure_area(co):
    """Area CC: two closure trips (slots 3 and 5, level 2), each with its closure's world file, as an area manifest
    pins them (the closure record by its sha256)."""
    d = co / "data" / "mapladder"
    worlds, closures = {}, []
    for cid in ("e1", "e2"):
        w = d / "worlds" / "mlCC" / f"{cid}.json"
        w.parent.mkdir(parents=True, exist_ok=True)
        worlds[cid] = hashlib.sha256(cid.encode()).hexdigest()
        w.write_text(json.dumps({"world_sha256": worlds[cid]}))
        closures.append({"id": cid, "world": {"file": str(w.relative_to(co)), "sha256": cr.sha256_file(w),
                                              "world_sha256": worlds[cid]},
                         "silent": {"level": {"e1": "L0s1", "e2": "L0s2"}[cid]}})
    trips = [{"id": f"t{slot}", "slot": slot, "set": "pilot", "closure": cid, "level": 2,
              "worlds": {"W0": {"world_sha256": "w0" * 32}, "W_c": {"world_sha256": worlds[cid]}}}
             for slot, cid in ((3, "e1"), (5, "e2"))]
    rec = d / "closure_trips_mlCC.json"
    rec.write_text(json.dumps({"schema": "mapnav.mapladder_closures/1", "closures": closures, "trips": trips}))
    levels = ("L0", "L2", "L0s1", "L0s2")
    man = {"files": {f"maps/{lv}/map.png": {"sha256": hashlib.sha256(f"CC{lv}".encode()).hexdigest()}
                     for lv in ("L0", "L2")},
           "silent_levels": {lv: {"closure": cid, "of": "L0", "files": {f"maps/{lv}/map.png": {
               "sha256": hashlib.sha256(f"CC{lv}".encode()).hexdigest()}}} for lv, cid in (("L0s1", "e1"), ("L0s2", "e2"))},
           "parses": {lv: {"topology_sha256": hashlib.sha256(f"pCC{lv}".encode()).hexdigest()} for lv in levels},
           "drawn_parses": {lv: {"topology_sha256": hashlib.sha256(f"dCC{lv}".encode()).hexdigest()} for lv in levels},
           "closures": {"file": str(rec.relative_to(co)), "sha256": cr.sha256_file(rec), "trips": 2}}
    (d / "area_mlCC.json").write_text(json.dumps(man))


@pytest.fixture
def env(tmp_path, monkeypatch):
    """A checkout (git, clean, with two areas' manifests), two stand-in programs, a stand-in runner and a small plan:
    2 trips x (U-none, U-L0 twice, pose-L0) x 2 models = 16 runs in 4 blocks (12 in round 0, 4 in round 1)."""
    co = tmp_path / "co"
    (co / "data" / "mapladder").mkdir(parents=True)
    for area in ("AA", "BB"):
        man = {"files": {f"maps/{lv}/map.png": {"sha256": hashlib.sha256(f"{area}{lv}".encode()).hexdigest()}
                         for lv in ("L0", "L1")},
               "parses": {lv: {"topology_sha256": hashlib.sha256(f"p{area}{lv}".encode()).hexdigest()}
                          for lv in ("L0", "L1")}}
        (co / "data" / "mapladder" / f"area_ml{area}.json").write_text(json.dumps(man))
    table = co / "framework" / "agent" / "src" / "mapnav_agent" / "seats" / "models.json"
    table.parent.mkdir(parents=True)
    table.write_text(json.dumps({"schema": "mapnav.models/1", "rows": [
        {"id": "claude-opus-5-5", "model": "claude-opus-5-5", "seats": ["claude", "mip:cc"],
         "usd_per_mtok": {"input": 4.0, "cache_read": 0.2, "cache_write": 8.0, "output": 20.0}, "source": "s"},
        {"id": "gpt-6-astra", "model": "gpt-6-astra", "seats": ["codex", "mip:codex"],
         "usd_per_mtok": {"input": 10.0, "cache_read": 1.0, "output": 50.0}, "source": "s"}]}))
    closure_area(co)
    trip = co / cr.WORK_ROOT_FILE
    trip.parent.mkdir(parents=True)
    trip.write_text('WORK_ROOT = Path(tempfile.gettempdir()) / "cli_work"    # the folder a CLI is told\n')
    git(co, "init", "-q")
    git(co, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(co, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "c")
    commit = git(co, "rev-parse", "HEAD")
    progs = {}
    for name, ver in (("claude", "9.9.1"), ("codex", "8.8.2")):
        p = tmp_path / f"fake_{name}"
        p.write_text(f"#!/bin/sh\necho '{ver} (stand-in)'\n")
        p.chmod(0o755)
        progs[name] = {"path": str(p), "version": ver, "sha256": cr.sha256_file(p)}
    runner = tmp_path / "fake_runner.py"
    runner.write_text(FAKE_RUNNER)
    runs = tmp_path / "runs"
    runs.mkdir()
    state = tmp_path / "state"
    plan = {
        "schema": "clean_round.plan/3", "seed": 7, "state_dir": str(state), "checkout": str(co),
        "runner": [sys.executable, "-B", str(runner)], "run_flags": ["--harness", "mip_nav"],
        "trip_sets": {"main": {"episode": "area_ml{area}-{level}-test-{slot}", "areas": {"AA": ["0001"], "BB": ["0007"]}},
                      "CC-closures": {"episode": "area_ml{area}-{level}-dev-{slot}", "closures": "CC"}},
        "groups": [{"name": "main", "trips": "main"}, {"name": "closures", "trips": "CC-closures"}],
        "arms": [
            {"id": "U-none", "group": "main", "setting": "U", "level": "L1",
             "options": {"cell": "map2world_minimal", "map_condition": "withheld"}, "repeats": 1},
            {"id": "U-L0", "group": "main", "setting": "U", "level": "L0", "options": {"cell": "map2world_minimal"}, "repeats": 2},
            {"id": "pose-L0", "group": "main", "setting": "oracle-pose", "level": "L0", "options": {"cell": "map2world_minimal"},
             "repeats": 1},
            {"id": "open", "group": "closures", "on": False, "setting": "U", "level": "trip", "world": "open",
             "options": {"cell": "map2world_minimal"}, "repeats": 1},
            {"id": "closed", "group": "closures", "on": False, "setting": "U", "level": "trip", "world": "closure",
             "options": {"cell": "map2world_minimal"}, "repeats": 1}],
        "models": [{"key": "opus", "model": "claude-opus-5-5", "backend": "claude", "effort": "xhigh"},
                   {"key": "astra", "model": "gpt-6-astra", "backend": "codex", "effort": "xhigh"}],
        "money": {"limit_usd": 1000, "reserve_per_run_usd": 6.5, "old_costs": str(ROOT / "scripts" / "clean_round_old_costs.csv"),
                  "price_table": "framework/agent/src/mapnav_agent/seats/models.json"},
        "retry": {"technical_max": 2, "technical_wait_s": 0, "busy_wait_s": 0, "busy_max_in_a_row": 5, "idle_wait_s": 0.2},
        "watch": {"bad_in_a_row": 3, "min_path_m": 0.5, "dark_mean": 8, "dark_std": 3, "pictures_max": 8,
                  "client_text_must_be_pinned": True, "map_reading_must_be_cached": True, "rescore": False,
                  "model_in_session": {"codex": {"provider": "openai"}}, "check_python": sys.executable},
        "gates": {"commit": commit, "approval_files": ["APPROVED"], "programs": progs, "disk_free_gb": {"/": 0.001}},
        "analysis": {"trip_rule": "every sound goal one trip at least, two at most", "main_tests": ["T1", "T2"]},
        "lanes": {"one": {"runs_dir": str(runs), "serves": ["any"]}, "two": {"runs_dir": str(runs), "serves": ["any"]}}}
    calls = tmp_path / "calls.jsonl"
    monkeypatch.setenv("FAKE_CALLS", str(calls))
    monkeypatch.setenv("FAKE_RUNS_DIR", str(runs))
    monkeypatch.setenv("FAKE_COMMIT", commit)
    monkeypatch.setenv("FAKE_VERSION_claude", "9.9.1")
    monkeypatch.setenv("FAKE_VERSION_codex", "8.8.2")
    monkeypatch.setenv("FAKE_STOP_FILE", str(state / "STOP"))
    monkeypatch.setenv("FAKE_SCHEMA", SCHEMA_VERSION)

    class Env:
        pass
    e = Env()
    e.tmp, e.co, e.runs, e.state, e.calls, e.plan_dict = tmp_path, co, runs, state, calls, plan

    def write_plan(**changes):
        p = json.loads(json.dumps(e.plan_dict))
        for k, v in changes.items():
            p[k] = v
        path = tmp_path / "plan.json"
        path.write_text(json.dumps(p, indent=1))
        return path
    e.write_plan = write_plan

    def approve(path):
        state.mkdir(exist_ok=True)
        (state / "APPROVED").write_text(f"approved: plan sha256 {cr.sha256_file(path)}\n")
    e.approve = approve

    def scenario(d):
        f = tmp_path / "scenario.json"
        f.write_text(json.dumps(d))
        monkeypatch.setenv("FAKE_SCENARIO", str(f))
    e.scenario = scenario

    def lane(path, name="one", allow=True):
        args = [sys.executable, "-B", str(DRIVER), "lane", str(path), "--lane", name] + (["--allow-model-calls"] if allow else [])
        return subprocess.run(args, capture_output=True, text=True, timeout=300)
    e.lane = lane

    def rerun_parked(path, name="one"):
        args = [sys.executable, "-B", str(DRIVER), "rerun-parked", str(path), "--lane", name, "--allow-model-calls"]
        return subprocess.run(args, capture_output=True, text=True, timeout=300)
    e.rerun_parked = rerun_parked

    def cause(path, attempt, text, *more):
        args = [sys.executable, "-B", str(DRIVER), "cause", str(path), "--attempt", attempt, "--text", text, *more]
        return subprocess.run(args, capture_output=True, text=True, timeout=60)
    e.cause = cause

    def journal():
        f = state / "journal.jsonl"
        return [json.loads(x) for x in f.read_text().split("\n") if x.strip()] if f.exists() else []
    e.journal = journal

    def n_calls():
        return sum(1 for x in calls.read_text().split("\n") if x.strip()) if calls.exists() else 0
    e.n_calls = n_calls
    return e


def ends(journal, kind=None):
    return [r for r in journal if r.get("event") == "end" and (kind is None or r["kind"] == kind)]


# ----- the plan and the schedule ----------------------------------------------------------------------------------
@pytest.fixture
def real_plan(monkeypatch, tmp_path):
    """The real plan as a machine reads it: ${CLEAN_ROUND} names that machine's clean-round folder."""
    monkeypatch.setenv("CLEAN_ROUND", str(tmp_path / "cr"))
    return cr.load_plan(ROOT / "scripts" / "clean_round_plan.json")


def test_the_real_plan_s_practice_building_scene_is_its_pinned_identity():
    """The plan's scene pin of the practice building (``watch.scene_pins.N02``) is the stage identity the framework's
    own test pins for it (``OFFICE_IDENTITY``, framework/eval/tests/test_isaac_envs.py). Until the freeze of 21 Dec
    2026 the plan held the hash from before the building's doors were opened: every run of it would have been void
    (``like_key``: the loaded scene is not the planned one)."""
    import re
    text = (ROOT / "framework/eval/tests/test_isaac_envs.py").read_text(encoding="utf-8")
    pinned = re.findall(r'^OFFICE_IDENTITY = "([0-9a-f]{64})"$', text, re.M)
    assert len(pinned) == 1
    for name in ("scripts/clean_round_plan.json", "analysis/clean_round/driver_plan.json"):
        plan = json.loads((ROOT / name).read_text(encoding="utf-8"))
        assert plan["watch"]["scene_pins"]["N02"] == {"stage_sha256": pinned[0], "backend": "isaac_capsule"}, name


def test_the_real_plan_runs_each_cell_once_in_complete_blocks_in_the_analysis_order(real_plan):
    """Each cell once (the coordinator's split and his two passes, 18 Dec 2026): Astra's half of every group, then
    Opus's: group main (b) one trip a block, 13 runs a half, in the analysis plan's trip order; the closure pairs (c)
    in rounds of one pair per closure, 4 runs a half, each cell twice (his decision of 18 Dec): every pair's run 1
    (r0), then the same pairs' run 2 (r1), each run's halves twins; the other arm of the choice on L3 and L4 (d), 2 a
    half; K on L0 (e), 1 a half."""
    plan = real_plan
    sched = cr.make_schedule(plan, ROOT)
    trips = plan["trip_sets"]["main"]["trips"]
    # the final set (21 Dec 2026; the gate holds the list to the pinned judgment): a goal's third sound draft trip is out
    assert len(trips) == len(set(trips)) == 31 and not {"BUDAPEST1-0004", "T1-0011", "T1-0012"} & set(trips)
    assert plan["passes"] == ["astra", "opus"] and plan["halves_alone"] == ["main"]
    by_group = {}
    for b in sched["blocks"]:
        by_group.setdefault((b["pass"], b["group"]), []).append(b)
    assert list(by_group) == [(p, g) for p in ("astra", "opus") for g in ("main", "closures", "start", "start-L0")]
    closure_trips = cr.trips_of(plan, "N02-closures", ROOT)
    for p in ("astra", "opus"):
        for g, n in (("main", 13), ("start", 2), ("start-L0", 1)):
            assert [b["trip"] for b in by_group[(p, g)]] == trips         # the listed order, never shuffled
            assert all(len(b["cells"]) == n for b in by_group[(p, g)])
        pairs = [f"N02-{t['slot']}~{t['closure']}" for t in closure_trips]
        assert [(b["trip"], b["round"]) for b in by_group[(p, "closures")]] == [(t, r) for r in (0, 1) for t in pairs]
        assert all(len(b["cells"]) == 4 for b in by_group[(p, "closures")])
    for b in sched["blocks"]:
        garms = [a for a in cr.arms_on(plan) if a["group"] == b["group"]]
        assert {(c["condition"], c["model_key"]) for c in b["cells"]} == {(a["id"], b["pass"]) for a in garms}
        assert {c["trip"] for c in b["cells"]} == {b["trip"]} and {c["repeat"] for c in b["cells"]} == {b["round"]}
        assert all(c["high_usd"] > 0 for c in b["cells"]) and len(b["twins"]) == 1
        assert all(c["id"].endswith(f"|r{b['round']}") for c in b["cells"])
        twin = sched["blocks"][b["twins"][0]]
        assert (twin["group"], twin["trip"], twin["round"]) == (b["group"], b["trip"], b["round"])
        assert twin["pass"] != b["pass"]
    ids = [c["id"] for c in cr.cells_of(sched)]
    assert len(ids) == len(set(ids)) == sched["runs"] == len(trips) * (26 + 4 + 2) + 2 * 8 * len(closure_trips)
    assert [c["id"] for c in cr.cells_of(cr.make_schedule(plan, ROOT))] == ids
    order = plan["trip_sets"]["main"]["order_file"]
    if (ROOT / order["file"]).exists():                       # on the merged commit: the gate's check holds
        assert cr.order_problems(plan["trip_sets"]["main"], ROOT) == []
    assert plan["state_dir"] == str(Path(os.environ["CLEAN_ROUND"]) / "run_state")      # no machine's folder in the plan
    assert not any(x in (ROOT / "scripts" / "clean_round_plan.json").read_text() for x in ("/data/", "/home/"))


def test_a_plan_path_naming_a_variable_this_machine_has_not_set_is_refused(monkeypatch):
    monkeypatch.delenv("CLEAN_ROUND", raising=False)
    with pytest.raises(cr.Refused, match="not set on this machine"):
        cr.load_plan(ROOT / "scripts" / "clean_round_plan.json")


def test_the_real_plan_holds_every_arm_as_one_line_and_the_choice_is_one_word(real_plan, tmp_path):
    """The arms the coordinator named: no map (withheld), L0-L4 plain and with the position told, W6's skill
    (oracle-ask-where, ask_where=1) and K (the start told once) on L3 and L4, K on L0, mlN02's closure pairs (M0 and
    its silent map, W0 and W_c, the position told); every map arm reads W7's drawn text; each arm one line. Which of
    the skill and K joins the main blocks is the choice block_b: one word."""
    plan = real_plan
    text = (ROOT / "scripts" / "clean_round_plan.json").read_text()
    arms = {a["id"]: a for a in plan["arms"]}
    for a in plan["arms"]:
        assert sum(1 for line in text.split("\n") if f'"id": "{a["id"]}"' in line) == 1
        assert a.get("on", True) and a["repeats"] == (2 if a["group"] == "closures" else 1)    # blocked ways twice
        if a["id"] != "none":
            assert a["options"]["map_reader"] == "drawn" and cr.reading_of(a) == "drawn"
    assert arms["none"]["options"]["map_condition"] == "withheld" and cr.reading_of(arms["none"]) == "none"
    assert {a["level"] for a in plan["arms"] if a["setting"] == "U" and a["id"] != "none"} == \
        {a["level"] for a in plan["arms"] if a["setting"] == "oracle-pose" and not a.get("world")} == \
        {"L0", "L1", "L2", "L3", "L4"}
    assert arms["ask-L3"]["setting"] == "oracle-ask-where" and arms["ask-L4"]["options"]["ask_where"] == "1"
    groups = lambda p: {a["id"]: a["group"] for a in p["arms"] if a["id"] in ("ask-L3", "ask-L4", "K-L3", "K-L4", "K-L0")}
    assert groups(plan) == {"ask-L3": "main", "ask-L4": "main", "K-L3": "start", "K-L4": "start", "K-L0": "start-L0"}
    swapped = tmp_path / "clean_round_plan.json"
    swapped.write_text(text.replace('"block_b": "ask_where"', '"block_b": "K"'))
    assert groups(cr.load_plan(swapped)) == {"ask-L3": "start", "ask-L4": "start", "K-L3": "main", "K-L4": "main",
                                             "K-L0": "start-L0"}
    assert [(g["name"], g.get("start_if_left_usd")) for g in plan["groups"]] == [
        ("main", None), ("closures", None), ("start", None), ("start-L0", 90)]
    closures = [a for a in plan["arms"] if a["group"] == "closures"]
    assert {(a["level"], a["world"], a["setting"]) for a in closures} == {
        (lv, w, "oracle-pose") for lv in ("L0", "silent") for w in ("open", "closure")}
    sched = cr.make_schedule(plan, ROOT)
    for c in (c for b in sched["blocks"] if b["group"] == "closures" for c in b["cells"]):
        assert ("--world" in cr.run_argv(plan, c, None)) == (c["world"] == "closure")
    # every map and map text a cell reads is pinned before a run, or the gate names what is not (W7's drawn texts
    # come with the merge: this branch's manifests have none)
    drawn = all("drawn_parses" in (cr.read_manifest(ROOT, plan, a) or {}) for a in {c["area"] for c in cr.cells_of(sched)})
    problems = cr.pin_problems(plan, sched, ROOT)
    texts = [p for p in problems if p.startswith("gates.map_texts N02")]       # W9 names them; null until then
    used = {c["level"] for c in cr.cells_of(sched) if c["area"] == "N02"}
    pins = plan["gates"]["map_texts"]["N02"]
    assert used <= set(pins) and {p.split()[2].rstrip(":") for p in texts} == {lv for lv in used if pins[lv] is None}
    rest = [p for p in problems if p not in texts]
    assert (rest == []) if drawn else (len(rest) == 1 and "drawn map text" in rest[0])
    assert next(m for m in plan["models"] if m["key"] == "astra")["available_until"] == "2026-12-28"
    assert (plan["quiet_time"]["before_midnight_min"], plan["quiet_time"]["backends"]) == (100, ["claude"])
    from mapnav_eval.run_config import COMPARISON_CAPS              # the quiet time is a run's wall limit: the cap
    from mapnav_runner.designs import METHOD_WALL_MARGIN_S          # and the runner's margin (fw-70)
    assert plan["quiet_time"]["before_midnight_min"] * 60 == COMPARISON_CAPS["max_wall_s"] + METHOD_WALL_MARGIN_S
    assert plan["watch"]["sim_code_must_match"] is True and plan["watch"]["rescore"] is True
    assert plan["retry"]["technical_max"] == 2


def test_the_dry_run_starts_nothing_and_shows_schedule_price_time_and_gates(env):
    path = env.write_plan()
    out = subprocess.run([sys.executable, "-B", str(DRIVER), "dry-run", str(path)], capture_output=True, text=True)
    assert out.returncode == 0, out.stderr
    assert env.n_calls() == 0 and not env.state.exists()
    lines = [x for x in out.stdout.split("\n") if "area_ml" in x]
    assert len(lines) == 16
    assert "price, the old round's real costs" in out.stdout and "lane-hours" in out.stdout
    assert "new set-up's guesses" in out.stdout and "closures: no arm switched on" in out.stdout
    assert [x.split()[:3] for x in out.stdout.split("\n") if x.strip().startswith(("open ", "closed "))] == [
        ["open", "closures", "off"]] * 2 + [["closed", "closures", "off"]] * 2      # what switching them on would add
    assert "WOULD REFUSE: approval file" in out.stdout and cr.sha256_file(path) in out.stdout


def test_the_paid_commands_refuse_without_allow_model_calls(env):
    path = env.write_plan()
    env.approve(path)
    r = env.lane(path, allow=False)
    g = subprocess.run([sys.executable, "-B", str(DRIVER), "guard", str(path), "--label", "x", "--reserve-usd", "1",
                        "--", sys.executable, "-c", "open('ran', 'w')"], capture_output=True, text=True, cwd=env.tmp)
    assert r.returncode == 2 and g.returncode == 2 and "--allow-model-calls" in r.stderr
    assert env.n_calls() == 0 and not (env.tmp / "ran").exists()


@pytest.mark.parametrize("breaks", ["no_approval", "other_plan_approved", "dirty", "other_commit", "program", "disk"])
def test_a_failed_gate_starts_nothing(env, breaks):
    plan = env.plan_dict
    if breaks == "other_commit":
        plan["gates"]["commit"] = "1" * 40
    if breaks == "program":
        Path(plan["gates"]["programs"]["codex"]["path"]).write_text("#!/bin/sh\necho '8.8.2 (changed)'\n")
    if breaks == "disk":
        plan["gates"]["disk_free_gb"] = {"/": 1e9}
    path = env.write_plan()
    if breaks != "no_approval":
        env.approve(path)
    if breaks == "other_plan_approved":
        (env.state / "APPROVED").write_text("plan sha256 " + "0" * 64 + "\n")
    if breaks == "dirty":
        (env.co / "new_file").write_text("x")
    r = env.lane(path)
    assert r.returncode == 3, r.stdout + r.stderr
    assert env.n_calls() == 0
    assert [x["code"] for x in env.journal() if x.get("event") == "lane_stop"] == [3]


# ----- one lane: every cell once, stop and go on --------------------------------------------------------------------
def test_a_lane_runs_every_cell_once_and_books_its_cost(env):
    path = env.write_plan()
    env.approve(path)
    r = env.lane(path)
    assert r.returncode == 0, r.stdout + r.stderr
    j = env.journal()
    res = ends(j, "result")
    assert len(res) == 16 and len({e["cell"] for e in res}) == 16 and env.n_calls() == 16
    assert all(e["watch"]["ok"] for e in res), [e["watch"]["reasons"] for e in res]
    st = cr.status(cr.load_plan(path))
    assert st["blocks_complete"] == 4 and st["money"]["spent"] == pytest.approx(16 * 1.25) and not st["running"]
    assert len(list(env.runs.iterdir())) == 16
    argv = json.loads(env.calls.read_text().split("\n")[0])
    assert "--allow-model-calls" in argv and "--name" not in argv      # a study run keeps the runner's default name


def test_stop_and_go_on_lose_and_repeat_nothing(env, monkeypatch):
    path = env.write_plan()
    env.approve(path)
    monkeypatch.setenv("FAKE_STOP_AT", "3")                       # the stand-in writes STOP during the third run
    r = env.lane(path)
    assert r.returncode == 0 and len(ends(env.journal(), "result")) == 3
    (env.state / "STOP").unlink()
    monkeypatch.delenv("FAKE_STOP_AT")
    r = env.lane(path)
    assert r.returncode == 0
    res = ends(env.journal(), "result")
    assert len(res) == 16 and len({e["cell"] for e in res}) == 16 and env.n_calls() == 16
    sched = json.loads((env.state / "schedule.json").read_text())
    order = [c["id"] for c in cr.cells_of(sched)]
    assert [e["cell"] for e in res] == order                       # in schedule order, block after block


def test_a_lane_killed_mid_run_finds_its_open_try(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    sched = cr.schedule_of(plan)
    first, second = cr.cells_of(sched)[:2]
    # the try of `first` finished but its lane died before writing the end; the try of `second` died with its run
    proc = subprocess.run(cr.run_argv(plan, first, None), cwd=env.co, capture_output=True, text=True)
    assert proc.returncode == 0
    with cr.locked(plan):
        cr.append(plan, {"event": "start", "attempt": first["id"] + "#1", "cell": first["id"], "lane": "one", "try": 1,
                         "episode": first["episode"], "repeat": first["repeat"], "reserve_usd": 6.5, "rerun_of": None,
                         "argv": []})
        cr.append(plan, {"event": "start", "attempt": second["id"] + "#1", "cell": second["id"], "lane": "one",
                         "try": 1, "episode": second["episode"], "repeat": second["repeat"], "reserve_usd": 6.5,
                         "rerun_of": None, "argv": []})
    r = env.lane(path)
    assert r.returncode == 0, r.stdout + r.stderr
    j = env.journal()
    by_cell = {}
    for e in ends(j):
        by_cell.setdefault(e["cell"], []).append(e["kind"])
    assert by_cell[first["id"]] == ["result"]                     # read, not run again
    assert by_cell[second["id"]] == ["interrupted"]               # class D: parked, its cause named
    end = [e for e in ends(j) if e["cell"] == second["id"]][0]
    assert end["parked"] and end["cause"].startswith("Interrupted")
    assert env.n_calls() == 15 and len(ends(j, "result")) == 15
    assert env.cause(path, end["attempt"], "the lane was killed by hand at 02:10; go").returncode == 0
    assert env.rerun_parked(path).returncode == 0
    assert [e["kind"] for e in ends(env.journal()) if e["cell"] == second["id"]] == ["interrupted", "result"]


def test_a_lane_s_recovery_counts_only_processes_marked_with_its_try_and_its_state_folder(env, monkeypatch, tmp_path):
    """A lane killed before its "spawned" row finds its try's processes by two marks in their environment: the try
    and its state folder. A process of this folder's try still runs: the lane stops (2). A process of another state
    folder with the same try id (the lead's whole run t28, 19 Dec: this test file run twice at once) does not stop
    this folder's recovery. Every run a lane starts carries both marks."""
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    sched = cr.schedule_of(plan)
    cell = cr.cells_of(sched)[0]
    attempt, mine = cell["id"] + "#1", str(Path(plan["state_dir"]).resolve())
    with cr.locked(plan):
        cr.append(plan, {"event": "start", "attempt": attempt, "cell": cell["id"], "lane": "one", "try": 1,
                         "episode": cell["episode"], "repeat": cell["repeat"], "reserve_usd": 6.5, "rerun_of": None,
                         "argv": []})

    def recovers(state):
        """Whether recover() goes on while a process marked with this try and the state folder ``state`` runs."""
        p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(60)"],
                             env={**os.environ, cr.ATTEMPT_ENV: attempt, cr.STATE_ENV: state})
        try:
            cr.recover(plan, sched, "one")
            return True
        except cr.LaneStop as stop:
            assert stop.code == 2 and f"still runs as process(es) [{p.pid}]" in stop.why, stop.why
            return False
        finally:
            p.kill()
            p.wait()
    assert not recovers(mine)
    assert not ends(env.journal())
    assert recovers(str(tmp_path / "another_state"))             # not this try's: it is recorded lost, as before
    assert [(e["attempt"], e["kind"]) for e in ends(env.journal())] == [(attempt, "interrupted")]
    monkeypatch.setenv("FAKE_MARKS_LOG", str(tmp_path / "marks.jsonl"))
    monkeypatch.setenv("FAKE_STOP_AT", "1")
    assert env.lane(path).returncode == 0
    started = [r["attempt"] for r in env.journal() if r.get("event") == "start"][1:]
    marks = [json.loads(x) for x in (tmp_path / "marks.jsonl").read_text().split("\n") if x.strip()]
    assert len(started) == 1 and marks == [[a, mine] for a in started]


def test_a_run_that_ended_failed_while_its_lane_died_counts_for_no_method(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    first = cr.cells_of(cr.schedule_of(plan))[0]
    env.scenario({f"{first['episode']}|{first['setting']}|{first['model']}|r{first['repeat']}": ["method_failed", "ok"]})
    with cr.locked(plan):
        cr.append(plan, {"event": "start", "attempt": first["id"] + "#1", "cell": first["id"], "lane": "one", "try": 1,
                         "episode": first["episode"], "repeat": first["repeat"], "reserve_usd": 6.5, "rerun_of": None,
                         "argv": []})
    subprocess.run(cr.run_argv(plan, first, None), cwd=env.co, capture_output=True, text=True)   # it ends failed
    assert env.lane(path).returncode == 0
    kinds = [e["kind"] for e in ends(env.journal()) if e["cell"] == first["id"]]
    assert kinds == ["interrupted"] and len(ends(env.journal(), "result")) == 15
    assert cr.cell_state(first, cr.State(env.journal()), plan)[0] == "parked"


def test_a_lane_whose_last_run_still_goes_refuses_to_start_another(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    first = cr.cells_of(cr.schedule_of(plan))[0]
    with cr.locked(plan):
        cr.append(plan, {"event": "start", "attempt": first["id"] + "#1", "cell": first["id"], "lane": "one", "try": 1,
                         "episode": first["episode"], "repeat": first["repeat"], "reserve_usd": 6.5, "rerun_of": None,
                         "argv": []})
        cr.append(plan, {"event": "spawned", "attempt": first["id"] + "#1", "pid": os.getpid()})   # alive: this test
    r = env.lane(path)
    assert r.returncode == 2 and "still runs" in r.stdout and env.n_calls() == 0


# ----- money --------------------------------------------------------------------------------------------------------
def test_the_money_limit_stops_the_lane_before_a_run_that_could_pass_it(env, monkeypatch):
    monkeypatch.setenv("FAKE_COST", "5.0")
    plan = env.plan_dict
    plan["money"]["limit_usd"] = 20.0                    # 3 runs: 0+6.5, 5+6.5, 10+6.5 fit; 15+6.5 does not
    path = env.write_plan()
    env.approve(path)
    r = env.lane(path)
    assert r.returncode == 4 and "money limit" in r.stdout
    st = cr.status(cr.load_plan(path))
    assert len(ends(env.journal(), "result")) == 3 and st["money"]["spent"] == pytest.approx(15.0)
    assert st["money"]["committed"] <= 20.0


def test_booked_spend_and_runs_the_journal_does_not_know_count(env, monkeypatch):
    plan = env.plan_dict
    plan["money"]["limit_usd"] = 20.0
    path = env.write_plan()
    env.approve(path)
    sub = subprocess.run([sys.executable, "-B", str(DRIVER), "charge", str(path), "--label", "map readings",
                          "--usd", "6"], capture_output=True, text=True)
    assert sub.returncode == 0
    hand = env.runs / "area_mlAA-L0-test-0001-r9-by-hand"
    hand.mkdir()
    (hand / "report.json").write_text(json.dumps({"status": "COMPLETED", "caps_check": {"cost_usd": {"priced": 7.0}},
                                                  "method_result": {"calls": 3}}))
    m = cr.money(cr.load_plan(path), cr.State(env.journal()))
    assert m["spent"] == pytest.approx(13.0) and m["outside_runs"] == 1
    r = env.lane(path)                                    # 13 + 6.5 fits, then 14.25 + 6.5 does not
    assert r.returncode == 4 and len(ends(env.journal(), "result")) == 1


def test_two_lanes_at_once_never_commit_more_than_the_limit(env, monkeypatch):
    monkeypatch.setenv("FAKE_COST", "4.0")
    monkeypatch.setenv("FAKE_SLEEP", "0.4")
    plan = env.plan_dict
    plan["money"]["limit_usd"] = 30.0
    path = env.write_plan()
    env.approve(path)
    args = [[sys.executable, "-B", str(DRIVER), "lane", str(path), "--lane", n, "--allow-model-calls"] for n in ("one", "two")]
    procs = [subprocess.Popen(a, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True) for a in args]
    codes = [p.wait(timeout=300) for p in procs]
    assert sorted(codes) == [4, 4] or 4 in codes
    spent = reserved = 0.0
    open_ = {}
    for row in env.journal():                       # replay: at every start, committed stayed within the limit
        if row.get("event") == "start":
            open_[row["attempt"]] = row["reserve_usd"]
            assert spent + sum(open_.values()) <= 30.0 + 1e-9
        if row.get("event") == "end":
            open_.pop(row["attempt"])
            spent += row["charged_usd"]
    assert spent <= 30.0 and len({e["lane"] for e in ends(env.journal())}) == 2
    assert len({e["cell"] for e in ends(env.journal())}) == len(ends(env.journal()))   # no cell run by both lanes


def test_a_run_of_unknown_cost_is_charged_its_reservation_and_stops_the_lane(env):
    path = env.write_plan()
    env.approve(path)
    env.scenario({"*": ["cost_unknown"]})
    r = env.lane(path)
    assert r.returncode == 7
    e = ends(env.journal())
    assert len(e) == 1 and e[0]["charged_usd"] == 6.5 and e[0]["cost_unknown"]


def test_a_run_that_cost_more_than_its_reservation_is_charged_its_cost_and_stops_the_lane(env, monkeypatch):
    monkeypatch.setenv("FAKE_COST", "7.0")               # the fixture reserves 6.50 a run
    path = env.write_plan()
    env.approve(path)
    r = env.lane(path)
    assert r.returncode == 7 and "more than its reservation" in r.stdout
    e = ends(env.journal())
    assert len(e) == 1 and e[0]["charged_usd"] == 7.0 and e[0]["over_reserve"]
    assert cr.status(cr.load_plan(path))["money"]["spent"] == pytest.approx(7.0)


def test_guard_reserves_then_books_what_the_report_says(env):
    path = env.write_plan()
    env.approve(path)
    rep = env.tmp / "smoke" / "report.json"
    rep.parent.mkdir()
    code = f"import json; json.dump({{'status': 'COMPLETED', 'caps_check': {{'cost_usd': {{'priced': 2.5}}}}}}, open({str(rep)!r}, 'w'))"
    g = subprocess.run([sys.executable, "-B", str(DRIVER), "guard", str(path), "--label", "smoke", "--reserve-usd", "6.5",
                        "--report", str(rep), "--allow-model-calls", "--", sys.executable, "-c", code],
                       capture_output=True, text=True)
    assert g.returncode == 0, g.stderr
    m = cr.money(cr.load_plan(path), cr.State(env.journal()))
    assert m["spent"] == pytest.approx(2.5) and m["reserved"] == 0


# ----- tries --------------------------------------------------------------------------------------------------------
def test_technical_failures_are_tried_again_by_the_rule_and_every_try_keeps_its_folder(env):
    env.plan_dict["watch"]["bad_in_a_row"] = 20          # here the rule is under test, not the stop
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    a, b, c, d, e = cells[:5]
    env.scenario({key(a): ["crash", "crash", "ok"], key(b): ["crash", "crash", "crash", "ok"],
                  key(c): ["provider_failed", "ok"], key(d): ["busy", "busy", "ok"], key(e): ["method_failed", "ok"]})
    r = env.lane(path)
    j = env.journal()
    kinds = lambda cell: [x["kind"] for x in ends(j) if x["cell"] == cell["id"]]
    assert kinds(a) == ["technical", "technical", "result"]
    assert kinds(b) == ["technical", "technical", "technical"]               # lost: 1 try + 2 more, never a fourth
    assert kinds(c) == ["technical"]                                         # class D: parked for the coordinator
    assert cr.cell_state(c, cr.State(j), plan)[0] == "parked"
    assert kinds(d) == ["busy", "busy", "result"]                            # not started: not a try
    assert [x["charged_usd"] for x in ends(j, "busy") if x["cell"] == d["id"]] == [0, 0]      # the method never started
    assert kinds(e) == ["method"]                                            # the method's own: never again
    assert cr.cell_state(b, cr.State(j), plan)[0] == "lost"
    folders = [x["folder"] for x in ends(j) if x["folder"]]
    assert all(Path(f).is_dir() for f in folders) and len(folders) == len(set(folders))
    assert r.returncode == 0


# ----- the watcher --------------------------------------------------------------------------------------------------
def test_three_bad_runs_in_a_row_stop_the_lane_and_each_is_named(env):
    """Notes (the planned run, odd: it counts) and a run void for a reason of its own (tried again) count alike for
    the stop after three runs of one model in a row."""
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    opus = [c for c in cells if c["model_key"] == "opus"][:3]          # a client text: Claude runs only
    env.scenario({key(opus[0]): ["black"], key(opus[1]): ["still"], key(opus[2]): ["unpinned", "ok"]})
    r = env.lane(path)
    assert r.returncode == 6, r.stdout
    e = {x["cell"]: x for x in ends(env.journal())}
    assert e[opus[0]["id"]]["kind"] == e[opus[1]["id"]]["kind"] == "result" and e[opus[2]["id"]]["kind"] == "void"
    assert "pictures black" in " ".join(e[opus[0]["id"]]["watch"]["notes"])
    assert "robot moved 0.1" in " ".join(e[opus[1]["id"]]["watch"]["notes"])
    assert e[opus[2]["id"]]["watch"]["void_codes"] == ["client_text"] and not e[opus[2]["id"]]["watch"]["stop"]
    assert ends(env.journal())[-1]["cell"] == opus[2]["id"]


@pytest.mark.parametrize("what, code", [("wrong_commit", "commit"), ("other_words", "words"), ("wrong_map", "map"),
                                        ("leak", "leak_scan"), ("other_stage", "like_key")])
def test_a_fault_that_would_hit_other_runs_makes_the_run_void_and_stops_the_lane_at_once(env, what, code):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    first = cells[0]
    twin = next(c for c in cells if c["trip"] == first["trip"] and c["condition"] == first["condition"]
                and c["id"] != first["id"])
    target = cells[1] if what == "other_stage" else (max(first, twin, key=cells.index) if what == "other_words" else first)
    env.scenario({key(target): [what, "ok"]})
    r = env.lane(path)
    assert r.returncode == 9, r.stdout
    e = ends(env.journal())
    assert e[-1]["cell"] == target["id"] and e[-1]["kind"] == "void" and code in e[-1]["watch"]["stop_codes"]
    assert all(x["kind"] == "result" for x in e[:-1]) and Path(e[-1]["folder"]).is_dir()     # kept, never deleted
    assert cr.status(cr.load_plan(path))["money"]["spent"] == pytest.approx(len(e) * 1.25)   # its money counts


def test_a_run_void_for_a_reason_of_its_own_is_tried_again_within_the_same_tries(env, tmp_path):
    env.plan_dict["watch"]["bad_in_a_row"] = 20
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    opus = [c for c in cells if c["model_key"] == "opus"]
    env.scenario({key(opus[0]): ["unpinned", "ok"], key(opus[1]): ["unpinned"]})
    assert env.lane(path).returncode == 0
    j = env.journal()
    kinds = lambda c: [x["kind"] for x in ends(j) if x["cell"] == c["id"]]
    assert kinds(opus[0]) == ["void", "result"] and kinds(opus[1]) == ["void"] * 3     # 1 try + 2 more, never a fourth
    out = tmp_path / "results.csv"
    got = cr.results(cr.load_plan(path), str(out))
    import csv
    lines = {x["cell"]: x for x in csv.DictReader(open(out))}
    assert (lines[opus[0]["id"]]["state"], lines[opus[0]["id"]]["attempts"]) == ("counts", "2")
    assert lines[opus[0]["id"]]["folder"] == [x for x in ends(j) if x["cell"] == opus[0]["id"]][1]["folder"]
    x = lines[opus[1]["id"]]
    assert (x["state"], x["folder"], x["attempts"], x["notes"], x["tries_left"]) == ("void", "", "3", "client_text", "0")
    assert got["void_by_reason"] == {"client_text": 4} and sum(got["void_by_arm"].values()) == 4
    assert len(list(csv.DictReader(open(got["void_tries"])))) == 4


def test_one_model_s_bad_runs_stop_the_lane_though_the_other_s_runs_lie_between(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    opus = [c for c in cells if c["model_key"] == "opus"][:3]
    env.scenario({key(c): ["black"] for c in opus})        # notes: counted, not tried again
    r = env.lane(path)
    res = ends(env.journal(), "result")
    noted = [x for x in res if x["watch"]["notes"]]
    assert r.returncode == 6 and [x["cell"] for x in noted] == [c["id"] for c in opus]
    assert len(res) > 3 and res[-1]["cell"] == opus[-1]["id"]          # GPT's good runs lay between them


# ----- arms, groups, closure pairs, prices, the lane's TMPDIR ---------------------------------------------------------
def test_an_extra_group_runs_after_the_main_blocks_and_a_closure_pair_runs_in_both_worlds(env):
    for arm in env.plan_dict["arms"]:
        arm["on"] = True
    path = env.write_plan()
    env.approve(path)
    assert env.lane(path).returncode == 0
    j = env.journal()
    starts = [r for r in j if r.get("event") == "start"]
    groups = [r["cell"].split("|")[1] in ("open", "closed") for r in starts]
    assert groups == sorted(groups) and groups.count(True) == 8 and len(starts) == 24   # 2 trips x 2 worlds x 2 models
    res = ends(j, "result")
    assert len(res) == 24 and all(e["watch"]["ok"] for e in res), [e["watch"]["reasons"] for e in res if not e["watch"]["ok"]]
    calls = [json.loads(x) for x in env.calls.read_text().split("\n") if x.strip()]
    worlds = [a[a.index("--world") + 1] for a in calls if "--world" in a]
    assert sorted(worlds) == ["data/mapladder/worlds/mlCC/e1.json"] * 2 + ["data/mapladder/worlds/mlCC/e2.json"] * 2
    assert {a[a.index("--episode") + 1] for a in calls if "--world" in a} == {"area_mlCC-L2-dev-0003", "area_mlCC-L2-dev-0005"}


def test_a_run_in_another_world_than_planned_is_bad(env, monkeypatch):
    for arm in env.plan_dict["arms"]:
        arm["on"] = arm["group"] == "closures"
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    sched = cr.make_schedule(plan)
    closed = next(c for c in cr.cells_of(sched) if c["condition"] == "closed")
    other = env.co / "data" / "mapladder" / "worlds" / "mlCC" / ("e2.json" if closed["world_file"].endswith("e1.json") else "e1.json")
    argv = cr.run_argv(plan, {**closed, "world_file": str(other)}, None)
    subprocess.run(argv, cwd=env.co, capture_output=True, text=True)
    folder = next(env.runs.iterdir())
    got = cr.watch(plan, closed, folder, cr.State([]))
    assert not got["ok"] and any(r.startswith("world ") for r in got["reasons"])


def test_two_runs_of_one_episode_and_repeat_never_run_at_once_whatever_the_setting_or_model(env):
    """The runner names a run folder by episode, repeat and the second (RUNS.md 1): no two such runs at once."""
    for arm in env.plan_dict["arms"]:
        arm["on"] = arm["group"] == "closures"
    path = env.write_plan()
    plan = cr.load_plan(path)
    sched = cr.make_schedule(plan)
    first = cr.cells_of(sched)[0]
    twins = [c for c in cr.cells_of(sched) if c["id"] != first["id"] and (c["episode"], c["repeat"]) ==
             (first["episode"], first["repeat"])]
    assert {c["model_key"] for c in twins} == {"opus", "astra"} and len(twins) == 3     # other world, other model
    state = cr.State([{"event": "start", "attempt": first["id"] + "#1", "cell": first["id"], "lane": "one", "t": cr.now()}])
    picked = []
    while True:                     # lane two takes every other cell, never a twin while the first one runs
        cell, _, _ = cr.next_cell(plan, sched, state, "two")
        if cell is None:
            break
        picked.append(cell["id"])
        state = cr.State(state.rows + [{"event": "start", "attempt": cell["id"] + "#1", "cell": cell["id"], "lane": "two",
                                        "t": cr.now()},
                                       {"event": "end", "attempt": cell["id"] + "#1", "cell": cell["id"], "kind": "result",
                                        "t": cr.now()}])
    assert not {c["id"] for c in twins} & set(picked) and len(picked) == len(cr.cells_of(sched)) - 1 - len(twins)


def test_the_money_is_counted_at_the_checkout_s_pinned_prices(env, monkeypatch):
    """A report without a priced cost is charged its tokens at the price table the checkout holds (the one MIP and the
    run ledger price by), never at prices of the plan's own; a model the table does not price stops nothing until the
    gate, which refuses it."""
    path = env.write_plan()
    plan = cr.load_plan(path)
    d = env.tmp / "one_run"
    d.mkdir()
    (d / "report.json").write_text(json.dumps({"caps_check": {"cost_usd": {"priced": None}}, "method_result": {"usage_by_role": {
        "navigator": {"calls": 3, "input_tokens": 1_100_000, "cache_read_tokens": 1_000_000, "cache_write_tokens": 0,
                      "output_tokens": 10_000}}}}))
    cost, how = cr.run_cost(plan, d, "gpt-6-astra")
    assert cost == pytest.approx(0.1 * 10 + 1.0 * 1 + 0.01 * 50) and how == "tokens at the pinned prices"
    cost, _ = cr.run_cost(plan, d, "claude-opus-5-5")
    assert cost == pytest.approx(0.1 * 4 + 1.0 * 0.2 + 0.01 * 20)
    plan["models"].append({"key": "new", "model": "gpt-unpriced", "backend": "codex", "effort": "xhigh"})
    assert "price table: no pinned price for gpt-unpriced" in cr.gate_problems(plan, None)


def test_the_new_set_up_s_guess_moves_the_old_means_and_widens_by_their_errors(tmp_path):
    """Two conditions, 10 runs each: the old round's mean, its sd and the mean's se; the set-up moves each run by its
    low or high shift; the sum's error counts each old mean's error once for all its runs, the means as one (they
    share the trips), and the new runs' spread in quadrature."""
    table = tmp_path / "costs.csv"
    table.write_text("model,setting,level,runs,mean_usd,sd_usd,p90_usd,mean_wall_s,se_usd,shift_low_usd,shift_high_usd\n"
                     "m,U,L0,100,1.0,0.5,2,600,0.05,-0.1,0.2\n"
                     "m,U,none,100,0.5,0.3,1,300,0.03,0.0,0.1\n")
    plan = {"_path": str(tmp_path / "plan.json"), "money": {"old_costs": "costs.csv"}}
    rows = cr.old_costs(plan)
    got = cr.price_range([rows[("m", "U", "L0")]] * 10 + [rows[("m", "U", "none")]] * 10)
    err = 1.96 * math.sqrt((10 * 0.05 + 10 * 0.03) ** 2 + 10 * 0.5 ** 2 + 10 * 0.3 ** 2)
    assert got["mean"] == pytest.approx(15.0) and got["middle"] == pytest.approx(15.0 + (-1.0 + 3.0) / 2)
    assert got["low"] == pytest.approx(14.0 - err) and got["high"] == pytest.approx(18.0 + err)
    assert got["old_high"] == pytest.approx(15.0 + 2 * math.sqrt(10 * 0.25 + 10 * 0.09))
    assert rows[("m", "U", "L0")]["high_usd"] == pytest.approx(1.0 + 1.96 * 0.05 + 0.2)


def test_a_closed_world_s_cell_is_priced_by_a_row_of_its_own_when_the_cost_table_has_one(env):
    """A blocked way makes the robot find the closure and walk around it, so its run costs several times the open
    world's (the first check runs, 19 Dec 2026): a closed-world cell's guess, its set-aside and the estimate read the
    table's row of its own (level ``<level>+closure``); a table without one (the old round closed no way) prices it
    as the open world's; an open-world cell and a cell with no world never read such a row."""
    for arm in env.plan_dict["arms"]:
        if arm["group"] == "closures":
            arm["on"] = True
    env.plan_dict.update(passes=["astra", "opus"], halves_alone=["main"])
    next(m for m in env.plan_dict["models"] if m["key"] == "astra")["available_until"] = "2026-12-28"
    models = ("claude-opus-5-5", "gpt-6-astra")
    rows = ["model,setting,level,runs,mean_usd,sd_usd,p90_usd,mean_wall_s"] + [
        f"{m},{setting},{level},40,{usd:.3f},0.5,{usd * 2:.3f},900" for m in models
        for setting, level, usd in (("U", "none", 0.9), ("U", "L0", 1.4), ("U", "L2", 1.5), ("oracle-pose", "L0", 1.2))]
    table = env.tmp / "old_costs.csv"
    env.plan_dict["money"]["old_costs"] = str(table)

    def made(more=()):
        table.write_text("\n".join(rows + list(more)) + "\n")
        plan = cr.load_plan(env.write_plan())
        sched = cr.make_schedule(plan)
        cells = cr.cells_of(sched)
        return ([c for c in cells if c["world"] == "closure"], [c for c in cells if c["world"] == "open"],
                [c for c in cells if c["world"] is None], cr.estimate(plan, sched, 2), cells)

    closed, opened, plain, before, cells = made()
    assert len(closed) == len(opened) == 4 and {c["level"] for c in closed + opened} == {"L2"} and plain
    assert all(c["guess_usd"]["middle"] == pytest.approx(1.5) for c in closed + opened)     # as the open world's
    assert before["missing_prices"] == []
    own = [f"{m},U,L2+closure,1,4.500,0.5,9.000,1800" for m in models] + [      # and one no cell of this plan reads
        f"{m},U,L0+closure,1,7.000,0.5,9.000,1800" for m in models]
    closed, opened, plain, after, cells = made(own)
    assert all(c["guess_usd"]["middle"] == pytest.approx(4.5) and c["guess_s"] == pytest.approx(1800) for c in closed)
    assert all(c["guess_usd"]["middle"] == pytest.approx(1.5) and c["guess_s"] == pytest.approx(900) for c in opened)
    assert all(c["high_usd"] > o["high_usd"] for c in closed for o in opened)              # the set-asides too
    assert [c for c in plain if c["condition"] == "U-L0"] and all(
        c["guess_usd"]["middle"] == pytest.approx(1.4) for c in plain if c["condition"] == "U-L0")
    assert after["missing_prices"] == []
    assert after["runs_usd_mean"] == pytest.approx(before["runs_usd_mean"] + len(closed) * 3.0, abs=0.01)
    assert sum(c["guess_usd"]["middle"] for c in cells) == pytest.approx(after["runs_usd_middle_setup"], abs=0.01)
    assert sum(c["high_usd"] for c in closed) == pytest.approx(             # the arms' own high guesses, shared out
        sum(v["high"] for k, v in after["by_model_condition"].items() if k.endswith(" closed")), abs=0.02)
    # a table that prices neither world of a closed cell leaves it without a price, named by its plain key
    rows[:] = [r for r in rows if ",U,L2," not in r]
    table.write_text("\n".join(rows) + "\n")
    with pytest.raises(cr.Refused, match="no old cost"):
        cr.make_schedule(cr.load_plan(env.write_plan()))


@pytest.mark.parametrize("tmpdir, why", [(None, "no TMPDIR"), ("/var/tmp/claude_cli", "not a neutral"),
                                         ("{tmp}/codex", "not a neutral"), ("{tmp}/qqqq", "not a neutral"),
                                         ("cw", "not a neutral"), ("{tmp}/missing", "not a folder this account"),
                                         ("{tmp}/cw", None), ("{tmp}/cw codex_cli", "work folder under TMPDIR")])
def test_a_lane_s_tmpdir_must_name_nothing_of_the_study_and_be_writable(env, monkeypatch, tmpdir, why):
    """A Claude run is told its working folder, <TMPDIR>/<mip_nav's work folder>/... (W4's F5): the gate refuses a lane
    whose TMPDIR is missing, is not absolute, names the study's words, the method's or the account's (here qqqq), or
    is not a folder it can write, and a checkout whose work folder name (trip.py's WORK_ROOT) names one. (The test's
    own folders lie under the suite's TMPDIR, so its words are ones that path lacks.)"""
    (env.tmp / "cw").mkdir()
    monkeypatch.setenv("LOGNAME", "qqqq")
    env.plan_dict["gates"]["tmpdir_must_not_name"] = ["claude", "codex"]
    if tmpdir and " " in tmpdir:
        tmpdir, name = tmpdir.split(" ")
        trip = env.co / cr.WORK_ROOT_FILE
        trip.write_text(f'WORK_ROOT = Path(tempfile.gettempdir()) / "{name}"\n')
        git(env.co, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "work folder")
        env.plan_dict["gates"]["commit"] = git(env.co, "rev-parse", "HEAD")
    if tmpdir is not None:
        env.plan_dict["lanes"]["one"]["env"] = {"TMPDIR": tmpdir.format(tmp=env.tmp)}
    path = env.write_plan()
    env.approve(path)
    r = env.lane(path)
    if why is None:
        assert r.returncode == 0 and len(ends(env.journal(), "result")) == 16
    else:
        assert r.returncode == 3 and why in r.stdout and env.n_calls() == 0


# ----- the helper ---------------------------------------------------------------------------------------------------
def test_the_check_counts_black_pictures_and_compares_scores(tmp_path):
    from PIL import Image
    looks = tmp_path / "method" / "looks" / "L1"
    looks.mkdir(parents=True)
    Image.new("L", (32, 18), 0).save(looks / "front_b000.640x360.png")
    img = Image.new("L", (32, 18), 0)
    img.putdata([(x * 37) % 256 for x in range(32 * 18)])
    img.save(looks / "front_b090.640x360.jpg")
    Image.new("L", (32, 18), 0).save(looks / "front_b000.png")          # not a picture the model was sent
    got = check.pictures(tmp_path, 8, 3, 48)
    assert got["pictures"] == 2 and got["dark"] == 1
    rec = {"outcome": {"success": True, "d_footprint_m": 1.0, "spl": 0.5, "end_reason": None}}
    assert check.compare({"outcome": {"success": True, "d_footprint_m": 1.0 + 1e-9, "spl": 0.5, "end_reason": None}}, rec) == {}
    assert check.compare({"outcome": {"success": False, "d_footprint_m": 1.2, "spl": 0.5, "end_reason": None}}, rec) == {
        "success": [True, False], "d_footprint_m": [1.0, 1.2]}


# ----- the final class rule: one check on every finished run, before any outcome is read ---------------------------
def run_one(env, plan, cell, what):
    """One stand-in run of ``cell`` that ends as ``what``: its folder."""
    env.scenario({f"{cell['episode']}|{cell['setting']}|{cell['model']}|r{cell['repeat']}": [what]})
    before = set(env.runs.iterdir())
    subprocess.run(cr.run_argv(plan, cell, None), cwd=env.co, capture_output=True, text=True)
    (folder,) = set(env.runs.iterdir()) - before
    return folder


# what the stand-in makes -> (class, its void codes, what stops the lane)
CLASSES = {"ok": ("counts", (), None), "method_failed": ("counts", (), None), "method_crash": ("counts", (), None),
           "black": ("counts", (), None), "still": ("counts", (), None), "placement": ("counts", (), "halt"),
           "unpinned": ("void", ("client_text",), None), "no_record": ("void", ("no_record",), None),
           "unpinned_leak": ("void", ("client_text", "leak_scan"), "void"),     # the first reason hides no other
           "leak": ("void", ("leak_scan",), "void"), "wrong_map": ("void", ("map",), "void"),
           "other_text": ("void", ("map_text",), "void"), "wrong_commit": ("void", ("commit",), "void"),
           "other_words": ("void", ("words",), "void"), "other_stage": ("void", ("like_key",), "void")}
OUTCOMES = ({"success": True, "declared": True, "end_reason": None, "path_length_m": 14.0},
            {"success": False, "declared": True, "end_reason": None, "path_length_m": 40.0},
            {"success": False, "declared": False, "end_reason": "out_of_area", "path_length_m": 0.2})


def test_the_class_of_a_run_never_changes_when_only_its_outcome_changes(env):
    """The coordinator's test: for a set of runs (arrivals, method failures, every void reason, notes), change only
    the outcome fields (arrived, declared, end reason, path) in the record and the report: the class, the void reasons
    and whether the lane stops never change; every class is the one the rule gives."""
    plan = cr.load_plan(env.write_plan())
    cells = cr.cells_of(cr.make_schedule(plan))
    cell = next(c for c in cells if c["model_key"] == "opus" and c["condition"] == "U-L0")
    ref_cell = next(c for c in cells if c["trip"] == cell["trip"] and c["condition"] == cell["condition"]
                    and c["id"] != cell["id"])
    ref = cr.watch(plan, ref_cell, run_one(env, plan, ref_cell, "ok"), cr.State([]))
    assert ref["class"] == "counts" and ref["like_key"]["stage_sha256"] == "5" * 64
    state = cr.State([{"event": "start", "attempt": ref_cell["id"] + "#1", "cell": ref_cell["id"], "lane": "one",
                       "t": cr.now()},
                      {"event": "end", "attempt": ref_cell["id"] + "#1", "cell": ref_cell["id"], "kind": "result",
                       "t": cr.now(), "watch": ref}])
    for what, want in CLASSES.items():
        folder = run_one(env, plan, cell, what)
        seen = set()
        for out in OUTCOMES:
            rec_path, rep_path = folder / "evaluation" / "episode_record.json", folder / "report.json"
            if rec_path.exists():
                rec = json.loads(rec_path.read_text())
                rec["outcome"] = {**(rec.get("outcome") or {}), **out}
                rec_path.write_text(json.dumps(rec))
            rep = json.loads(rep_path.read_text())
            rep["evaluation"] = {**(rep.get("evaluation") or {}), **out}
            rep_path.write_text(json.dumps(rep))
            got = cr.watch(plan, cell, folder, state)
            seen.add((got["class"], tuple(got["void_codes"]), got["stop_kind"]))
        assert seen == {want}, (what, seen)


def test_a_method_that_failed_before_its_result_counts_and_a_rejected_placement_stops_the_lane(env, tmp_path):
    """Class C counts though the method wrote no result (no reading, no usage); a placement the start check rejected
    has no record by the runner's rule: it counts as the method's end, is never run again (RUNS.md 4), and its lane
    stops so that a person tells the coordinator."""
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    env.scenario({key(cells[0]): ["method_crash"], key(cells[1]): ["placement", "ok"]})
    r = env.lane(path)
    assert r.returncode == 11, r.stdout
    e = ends(env.journal())
    assert [(x["kind"], x["status"]) for x in e] == [("method", "METHOD_FAILED"), ("method", "PLACEMENT_REJECTED")]
    assert e[0]["watch"]["class"] == "counts" and not e[0]["watch"]["void"]
    assert env.lane(path).returncode == 0
    assert [x["kind"] for x in ends(env.journal()) if x["cell"] == cells[1]["id"]] == ["method"]     # never again
    out = tmp_path / "results.csv"
    cr.results(cr.load_plan(path), str(out))
    import csv
    line = {x["cell"]: x for x in csv.DictReader(open(out))}[cells[1]["id"]]
    assert (line["state"], line["status"], line["notes"]) == ("counts", "PLACEMENT_REJECTED",
                                                              "no_record;status_PLACEMENT_REJECTED")


def test_a_score_that_differs_when_computed_again_is_never_run_again_and_stops_the_lane(env, monkeypatch):
    path = env.write_plan()
    env.approve(path)
    real = cr.helper_facts
    monkeypatch.setattr(cr, "helper_facts", lambda plan, folder: {**real(plan, folder), "rescore_equal": False,
                                                                  "rescore_diff": {"success": [True, False]}})
    plan = cr.load_plan(path)
    plan["watch"]["rescore"] = True
    sched = cr.schedule_of(plan)
    first = cr.cells_of(sched)[0]
    folder = run_one(env, plan, first, "ok")
    start = cr.append(plan, {"event": "start", "attempt": first["id"] + "#1", "cell": first["id"], "lane": "one",
                             "try": 1, "episode": first["episode"], "repeat": first["repeat"], "reserve_usd": 6.5})
    end = cr.finish_try(plan, sched, start, 0, folder, "one")
    assert end["kind"] == "result" and end["watch"]["class"] == "rescore" and cr.stop_of(end)[0] == 10
    assert cr.cell_state(first, cr.State(env.journal()), plan)[0] == "done"


# ----- Gemini's five cases (message 5) -----------------------------------------------------------------------------
def test_a_cost_is_unknown_never_zero_when_a_call_has_no_price(env):
    plan = cr.load_plan(env.write_plan())
    d = env.tmp / "one"
    d.mkdir()

    def cost(report):
        (d / "report.json").write_text(json.dumps(report))
        return cr.run_cost(plan, d, "gpt-6-astra")[0]
    started = {"method_command": ["m"]}
    assert cost({**started, "method_result": {"calls": 35}}) is None                     # 1: crashed, calls made
    assert cost({**started, "caps_check": {"cost_usd": {"priced": None, "unpriced_calls": 35}}}) is None
    assert cost({**started, "caps_check": {"cost_usd": {"priced": 0.5, "unpriced_calls": 40}}}) is None   # 2: partly
    assert cost({**started, "caps_check": {"cost_usd": {"priced": 0.0}, "model_calls": {"charged": 5}}}) is None
    assert cost({**started, "caps_check": {"cost_usd": {"priced": float("nan")}, "model_calls": {"charged": 3}}}) is None
    usage = {"calls": 2, "input_tokens": 100, "cache_read_tokens": 1_000_000, "cache_write_tokens": 0, "output_tokens": 0}
    assert cost({**started, "caps_check": {"cost_usd": {"priced": None, "unpriced_calls": 2}},
                 "method_result": {"calls": 2, "usage_by_role": {"navigator": usage}}}) == pytest.approx(1.0)  # clamped
    assert cost({**started, "caps_check": {"cost_usd": {"priced": None, "unpriced_calls": 2}},
                 "method_result": {"calls": 3, "usage_by_role": {"navigator": usage, "reader": {"calls": 1}}}}) is None
    assert cost({"status": "COMPLETED"}) == 0.0                                          # the method never started
    assert cost({**started, "caps_check": {"model_calls": {"charged": 0}}}) == 0.0       # the ledger counted none
    assert cost(started) is None


def test_a_try_s_folder_is_the_one_its_output_names_else_the_one_whose_config_is_its_cell(env):
    plan = cr.load_plan(env.write_plan())
    cell = cr.cells_of(cr.make_schedule(plan))[0]
    utc = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%S")
    prefix = env.runs / f"{cell['episode']}-r{cell['repeat']}-{utc}"

    def folder(n, setting=None, config=True):
        d = Path(f"{prefix}{n}")
        d.mkdir()
        if config:
            (d / "config.json").write_text(json.dumps({
                "episode_id": cell["episode"], "setting": setting or cell["setting"], "options": cell["options"],
                "models": {"navigator": {"model": cell["model"], "effort": cell["effort"]}}}))
        return d
    mine, neighbour, starting = folder(1), folder(2, setting="other"), folder(3, config=False)
    t0 = time.time() - 60
    assert cr.find_folder(cell, str(env.runs), set(), t0) == (mine, [mine])             # 3b: only its own config
    assert cr.find_folder(cell, str(env.runs), set(), t0, said=str(neighbour))[0] == neighbour   # 3a: what it said
    assert cr.find_folder(cell, str(env.runs), set(), t0, said=str(env.tmp))[0] == mine  # said outside: not taken
    assert cr.find_folder(cell, str(env.runs), {str(mine)}, t0) == (None, [])           # another try's
    twin = folder(4)
    assert cr.find_folder(cell, str(env.runs), set(), t0) == (None, [mine, twin])        # 3c: the caller stops
    assert cr.run_key(cell) == (cell["episode"], cell["repeat"])                         # 3d


def test_two_folders_that_could_be_a_try_s_own_are_booked_then_stop_the_lane(env):
    path = env.write_plan()
    env.approve(path)
    env.scenario({"*": ["two_folders"]})
    r = env.lane(path)
    assert r.returncode == 2 and "could be its own" in r.stdout
    (e,) = ends(env.journal())
    assert (e["status"], e["charged_usd"], len(e["candidates"])) == ("own run folder unknown", 6.5, 2)


def test_two_guards_in_one_instant_hold_two_reservations(env, monkeypatch):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    monkeypatch.setattr(cr, "now", lambda: "2026-12-18T00:00:00.000000+00:00")
    for _ in range(2):
        assert cr.guard(plan, "smoke", 6.5, None, [sys.executable, "-c", "pass"]) == 0
    ids = [r["id"] for r in env.journal() if r.get("event") == "reserve"]
    assert len(set(ids)) == 2
    m = cr.money(plan, cr.State(env.journal()))
    assert m["reserved"] == 0 and m["spent"] == pytest.approx(13.0)          # no folder named: its reservation each


def test_a_finished_run_made_by_hand_counts_unless_it_is_an_open_try_s_own(env):
    plan = cr.load_plan(env.write_plan())
    cell = cr.cells_of(cr.make_schedule(plan))[0]
    hand = env.runs / f"{cell['episode']}-r{cell['repeat']}-20261217T000000"
    hand.mkdir()
    (hand / "report.json").write_text(json.dumps({"status": "COMPLETED", "caps_check": {"cost_usd": {"priced": 3.0}},
                                                  "method_result": {"calls": 2}}))
    old = time.time() - 3600
    for p in (hand / "report.json", hand):
        os.utime(p, (old, old))
    state = cr.State([{"event": "start", "attempt": cell["id"] + "#1", "cell": cell["id"], "lane": "one",
                       "t": cr.now(), "episode": cell["episode"], "repeat": cell["repeat"], "reserve_usd": 6.5}])
    own = env.runs / f"{cell['episode']}-r{cell['repeat']}-20261218T235959"
    own.mkdir()                                                    # made after the try started: its own
    assert cr.outside_runs(plan, state) == (3.0, [str(hand)])
    assert cr.outside_runs(plan, cr.State([])) == (3.0 + 6.5, [str(hand), str(own)])   # no try open: both count


def test_a_lane_killed_mid_run_stops_when_the_cost_of_its_finished_run_is_unknown(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    first = cr.cells_of(cr.schedule_of(plan))[0]
    with cr.locked(plan):
        cr.append(plan, {"event": "start", "attempt": first["id"] + "#1", "cell": first["id"], "lane": "one", "try": 1,
                         "episode": first["episode"], "repeat": first["repeat"], "reserve_usd": 6.5})
    run_one(env, plan, first, "cost_unknown")
    r = env.lane(path)
    assert r.returncode == 7
    (e,) = ends(env.journal())
    assert e["kind"] == "result" and e["cost_unknown"] and e["charged_usd"] == 6.5 and env.n_calls() == 1


# ----- the journal under attack -------------------------------------------------------------------------------------
def test_the_journal_refuses_a_torn_line_and_an_amount_that_is_not_finite(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    with pytest.raises(cr.Refused):
        cr.append(plan, {"event": "charge", "label": "x", "usd": float("nan")})
    for bad in ("nan", "inf", "-1"):
        r = subprocess.run([sys.executable, "-B", str(DRIVER), "charge", str(path), "--label", "x", "--usd", bad],
                           capture_output=True, text=True)
        assert r.returncode == 2 and not env.journal()
    journal = env.state / "journal.jsonl"
    with open(journal, "a") as fh:
        fh.write('{"event": "charge", "label": "a", "usd": NaN}\n')
    with pytest.raises(cr.Refused):
        cr.read_journal(plan)
    journal.write_text('{"event": "charge", "label": "a", "usd": 1.0}\n{"event": "charge", "usd": 2')    # a full disk
    with pytest.raises(cr.Refused, match="torn"):
        cr.read_journal(plan)
    r = env.lane(path)
    assert r.returncode == 2 and "torn" in r.stderr and env.n_calls() == 0
    cr.append(plan, {"event": "charge", "label": "b", "usd": 1.0})
    lines = journal.read_text().split("\n")
    assert json.loads(lines[-2])["label"] == "b"                    # a whole line of its own after the torn one


def test_one_state_folder_holds_one_plan_and_an_earlier_journal_must_be_named_to_count(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cr.append(plan, {"event": "charge", "label": "x", "usd": 1.0})
    env.plan_dict["money"]["limit_usd"] = 2000                       # a limit changed by hand: another plan
    other = cr.load_plan(env.write_plan())
    with pytest.raises(cr.Refused, match="holds the journal of plan"):
        cr.append(other, {"event": "charge", "label": "x", "usd": 1.0})
    checks = env.tmp / "checks_state" / "journal.jsonl"                 # the check trips' journal, beside it
    checks.parent.mkdir()
    checks.write_text(json.dumps({"event": "charge", "label": "check trips", "usd": 40.0, "t": cr.now()}) + "\n"
                      + json.dumps({"event": "reserve", "id": "g1", "label": "open", "usd": 6.5, "t": cr.now()}) + "\n")
    assert any("not named in money.previous_journals" in p for p in cr.gate_problems(plan, None))
    env.plan_dict["money"]["limit_usd"] = 1000
    env.plan_dict["money"]["previous_journals"] = [str(checks)]
    path = env.write_plan()
    env.approve(path)
    named = cr.load_plan(path)
    assert not [p for p in cr.gate_problems(named, None) if "journal" in p]
    m = cr.money(named, cr.State([]))
    assert m["previous_usd"] == pytest.approx(46.5) and m["spent"] == pytest.approx(46.5)     # open: as spent


# ----- midnight, the groups, the order --------------------------------------------------------------------------------
def test_no_claude_run_starts_in_the_quiet_time_before_the_lane_s_midnight(env):
    env.plan_dict["quiet_time"] = {"before_midnight_min": 70, "backends": ["claude"]}
    plan = cr.load_plan(env.write_plan())
    sched = cr.make_schedule(plan)
    late, early = dt.datetime(2026, 12, 20, 22, 51), dt.datetime(2026, 12, 20, 22, 49)
    assert cr.quiet_now(plan, late) and not cr.quiet_now(plan, early)
    cell, _, _ = cr.next_cell(plan, sched, cr.State([]), "one", local=late)
    assert (cell["backend"], cell["block"]) == ("codex", 0)          # the same block's GPT cell instead
    rows = []
    for c in sched["blocks"][0]["cells"]:
        if c["backend"] == "codex":
            rows += [{"event": "start", "attempt": c["id"] + "#1", "cell": c["id"], "lane": "one", "t": cr.now()},
                     {"event": "end", "attempt": c["id"] + "#1", "cell": c["id"], "kind": "result", "t": cr.now()}]
    assert cr.next_cell(plan, sched, cr.State(rows), "one", local=late)[0] is None      # waits: never a later block
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=early)
    assert (cell["backend"], cell["block"]) == ("claude", 0)


def test_the_lane_s_local_time_is_read_in_its_own_time_zone(env):
    env.plan_dict["lanes"]["one"]["env"] = {"TZ": "XXX-10"}           # POSIX: ten hours east of UTC
    plan = cr.load_plan(env.write_plan())
    want = (dt.datetime.now(dt.timezone.utc) + dt.timedelta(hours=10)).replace(tzinfo=None)
    assert abs((cr.lane_local_time(plan, "one") - want).total_seconds()) < 120


def test_a_group_starts_only_with_its_money_left_and_no_block_starts_after_a_model_s_last_day(env):
    for arm in env.plan_dict["arms"]:
        arm["on"] = True
    env.plan_dict["groups"][1]["start_if_left_usd"] = 90
    env.plan_dict["models"][1]["available_until"] = "2026-12-28"
    plan = cr.load_plan(env.write_plan())
    cell = next(c for c in cr.cells_of(cr.make_schedule(plan)) if c["group"] == "closures")
    day, late = dt.datetime(2026, 12, 20, 12, 0), dt.datetime(2026, 12, 28, 0, 1)
    assert cr.closed_reason(plan, cell, set(), set(), 89.0, day).startswith("group closures not started")
    assert cr.closed_reason(plan, cell, set(), set(), 91.0, day) is None
    assert cr.closed_reason(plan, cell, {"closures"}, set(), 10.0, day) is None        # started: it goes on
    assert "available until" in cr.closed_reason(plan, cell, set(), set(), 500.0, late)
    assert cr.closed_reason(plan, cell, set(), {cell["block"]}, 500.0, late) is None   # a started block stays complete


def test_the_main_blocks_follow_the_analysis_plan_s_trip_order(env):
    ts = {"trips": ["AA-0001", "BB-0007"], "order_file": {"file": "order.csv", "column": "trip", "by": "block"}}
    f = env.co / "order.csv"
    f.write_text("block,trip\n2,BB-0007\n1,AA-0001\n")
    assert cr.order_problems(ts, env.co) == []
    f.write_text("block,trip\n1,BB-0007\n2,AA-0001\n")
    assert "first difference at position 1" in cr.order_problems(ts, env.co)[0]
    f.unlink()
    assert "cannot be read" in cr.order_problems(ts, env.co)[0]


# ----- the simulator side's code, a try's processes -----------------------------------------------------------------
def test_a_site_s_run_must_show_the_checkout_s_simulator_code():
    from mapnav_eval.remote import link
    digest = cr.sim_code_digest(ROOT)
    assert digest == link.digest(ROOT / "framework" / "eval" / "src", "code")      # as the site's host checks it
    plan = {"checkout": str(ROOT)}
    site = lambda ver: {"sim": {"site": {"name": "lab", **({"inputs_verified": ver} if ver is not None else {})}}}
    assert cr.sim_code_problem(plan, {}) is None                                      # a server on this machine
    assert cr.sim_code_problem(plan, site({"count": 7, "mismatches": [], "code": {"/s/src": digest}})) is None
    assert "does not say" in cr.sim_code_problem(plan, site(None))
    assert "no check" in cr.sim_code_problem(plan, site({"mismatches": [], "code": {"/s/src": digest}}))   # no INFO
    assert "differ" in cr.sim_code_problem(plan, site({"count": 7, "mismatches": [{"path": "x"}],
                                                       "code": {"/s/src": digest}}))
    assert "not the checkout's" in cr.sim_code_problem(plan, site({"count": 7, "mismatches": [],
                                                                   "code": {"/s/src": "0" * 64}}))


def test_a_try_s_processes_are_found_by_the_marks_its_lane_gave_them(tmp_path):
    plan, other = {"state_dir": str(tmp_path / "a")}, {"state_dir": str(tmp_path / "b")}
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(30)"],
                         env={**os.environ, cr.ATTEMPT_ENV: "AA-0001|U-L0|opus|r0#1",
                              cr.STATE_ENV: cr.state_mark(plan)})
    try:
        assert p.pid in cr.attempt_processes(plan, "AA-0001|U-L0|opus|r0#1")
        assert p.pid not in cr.attempt_processes(plan, "AA-0001|U-L0|opus|r0#2")
        assert p.pid not in cr.attempt_processes(other, "AA-0001|U-L0|opus|r0#1")      # another state folder's try
    finally:
        p.kill()
        p.wait()


# ----- results: the analysis's one input ----------------------------------------------------------------------------
def test_results_name_the_one_folder_that_counts_and_the_state_of_every_cell_and_block(env, monkeypatch, tmp_path):
    env.plan_dict["watch"]["bad_in_a_row"] = 20
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    env.scenario({key(cells[0]): ["crash"] * 3})
    monkeypatch.setenv("FAKE_STOP_AT", "6")                        # the round stops in the first block
    assert env.lane(path).returncode == 0
    out = tmp_path / "results.csv"
    got = cr.results(cr.load_plan(path), str(out))
    import csv
    lines = list(csv.DictReader(open(out)))
    assert [x["cell"] for x in lines] == [c["id"] for c in cells] and list(lines[0]) == list(cr.RESULT_COLUMNS)
    by = {x["cell"]: x for x in lines}
    assert (by[cells[0]["id"]]["state"], by[cells[0]["id"]]["notes"]) == ("lost", "technical_no report.json")
    counted = [x for x in lines if x["state"] == "counts"]
    assert len(counted) == 3 and len({x["folder"] for x in counted}) == 3
    assert got["states"]["not_run"] == 12 and got["blocks"] == {"cut": 1, "not_started": 3}
    moved = Path(counted[0]["folder"])
    moved.rename(moved.with_name(moved.name + ".moved"))               # never do this: the line says so
    cr.results(cr.load_plan(path), str(out))
    line = {x["cell"]: x for x in csv.DictReader(open(out))}[counted[0]["cell"]]
    assert line["state"] == "lost" and line["notes"].startswith("folder_missing=")


def test_a_site_s_run_on_other_simulator_code_is_void_and_stops_the_lane(env, monkeypatch):
    """A run served by a site counts only when its report shows the site's host found its copy of the simulator's
    code equal to the pinned checkout's (sim.site.inputs_verified)."""
    src = env.co / "framework" / "eval" / "src" / "mapnav_eval"
    src.mkdir(parents=True)
    (src / "hashing.py").write_text((ROOT / cr.HASHING).read_text())
    (src / "server.py").write_text("# the simulator's server\n")
    git(env.co, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(env.co, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "the simulator's code")
    commit = git(env.co, "rev-parse", "HEAD")
    env.plan_dict["gates"]["commit"] = commit
    env.plan_dict["watch"]["sim_code_must_match"] = True
    monkeypatch.setenv("FAKE_COMMIT", commit)
    path = env.write_plan()
    env.approve(path)
    monkeypatch.setenv("FAKE_SITE_CODE", cr.sim_code_digest(env.co))
    monkeypatch.setenv("FAKE_STOP_AT", "2")
    assert env.lane(path).returncode == 0 and len(ends(env.journal(), "result")) == 2      # the site ran this code
    (env.state / "STOP").unlink()
    monkeypatch.setenv("FAKE_SITE_CODE", "0" * 64)                                        # its copy changed
    r = env.lane(path)
    assert r.returncode == 9 and "sim_code" in r.stdout
    last = ends(env.journal())[-1]
    assert last["kind"] == "void" and last["watch"]["stop_codes"] == ["sim_code"]



# ----- the blocked way: the pair is the cell key, its map texts pinned ----------------------------------------------
def test_each_pair_gets_its_own_runs_and_two_pairs_never_share_one_unless_on_purpose(env):
    """Two pairs of one start and goal under two closures would share their open-world run: refused, unless the trip
    set says so on purpose; then each pair still gets its own run (the cell key is the pair)."""
    rec_path = env.co / "data" / "mapladder" / "closure_trips_mlCC.json"
    rec = json.loads(rec_path.read_text())
    twin = dict(rec["trips"][0], id="t3b", closure="e2",
                worlds={"W0": rec["trips"][0]["worlds"]["W0"], "W_c": rec["trips"][1]["worlds"]["W_c"]})
    rec["trips"].append(twin)                                  # slot 3 under closure e2 too
    rec_path.write_text(json.dumps(rec))
    man_path = env.co / "data" / "mapladder" / "area_mlCC.json"
    man = json.loads(man_path.read_text())
    man["closures"]["sha256"] = cr.sha256_file(rec_path)
    man_path.write_text(json.dumps(man))
    for arm in env.plan_dict["arms"]:
        arm["on"] = arm["group"] == "closures"
    plan = cr.load_plan(env.write_plan())
    with pytest.raises(cr.Refused, match="the same run"):
        cr.make_schedule(plan)
    env.plan_dict["trip_sets"]["CC-closures"]["shared_runs"] = "on purpose"
    sched = cr.make_schedule(cr.load_plan(env.write_plan()))
    ids = [c["id"] for c in cr.cells_of(sched)]
    assert len(ids) == len(set(ids)) == 3 * 2 * 2                      # 3 pairs x 2 worlds x 2 models
    assert {c["trip"] for c in cr.cells_of(sched)} == {"CC-0003~e1", "CC-0005~e2", "CC-0003~e2"}
    assert {c["pair"] for c in cr.cells_of(sched)} == {"t3 e1", "t5 e2", "t3b e2"}


def test_closure_rounds_take_detours_of_unequal_size_one_round_at_a_time(env):
    """Detours with three or four pairs each, the set picked by trip_ids (the coordinator, 18 Dec: five detours, at
    most 18 pairs, the set may end below): round k is the k-th pair of every detour that has one, the detours in the
    record's order; a detour with fewer pairs drops out of the later rounds; a pair not picked never runs."""
    rec_path = env.co / "data" / "mapladder" / "closure_trips_mlCC.json"
    rec = json.loads(rec_path.read_text())
    first = {t["closure"]: t for t in rec["trips"]}
    rec["trips"] += [dict(first[cid], id=f"t{slot}", slot=slot)
                     for cid, slot in (("e1", 7), ("e2", 9), ("e1", 11), ("e1", 13), ("e2", 15))]
    rec_path.write_text(json.dumps(rec))
    man_path = env.co / "data" / "mapladder" / "area_mlCC.json"
    man = json.loads(man_path.read_text())
    man["closures"]["sha256"], man["closures"]["trips"] = cr.sha256_file(rec_path), len(rec["trips"])
    man_path.write_text(json.dumps(man))
    for arm in env.plan_dict["arms"]:
        arm["on"] = arm["group"] == "closures"
    env.plan_dict["trip_sets"]["CC-closures"].update(order="closure_rounds",
                                                     trip_ids=["t3", "t5", "t7", "t9", "t11", "t13"])
    next(g for g in env.plan_dict["groups"] if g["name"] == "closures")["order"] = "listed"    # as the plan's
    sched = cr.make_schedule(cr.load_plan(env.write_plan()))
    order = list(dict.fromkeys(b["trip"] for b in sched["blocks"]))
    assert order == ["CC-0003~e1", "CC-0005~e2", "CC-0007~e1", "CC-0009~e2", "CC-0011~e1", "CC-0013~e1"]


def test_a_blocked_way_row_reads_the_map_text_its_owner_pinned_and_never_a_model_made_reading(env):
    for arm in env.plan_dict["arms"]:
        arm["on"] = arm["group"] == "closures"
        arm["options"]["map_reader"] = "drawn"
    plan = cr.load_plan(env.write_plan())
    sched = cr.make_schedule(plan)
    man_path = env.co / "data" / "mapladder" / "area_mlCC.json"
    drawn = json.loads(man_path.read_text())["drawn_parses"]["L2"]["topology_sha256"]
    assert cr.pin_problems(plan, sched) == []
    env.plan_dict["gates"]["map_texts"] = {"CC": {"L2": None}}
    plan = cr.load_plan(env.write_plan())
    assert cr.pin_problems(plan, sched) == ["gates.map_texts CC L2: not given yet"]
    env.plan_dict["gates"]["map_texts"] = {"CC": {"L2": drawn}}
    assert cr.pin_problems(cr.load_plan(env.write_plan()), sched) == []
    man = json.loads(man_path.read_text())
    man["drawn_parses"]["L2"] = dict(man["parses"]["L2"])           # an old model-made reading under the drawn key
    man_path.write_text(json.dumps(man))
    plan = cr.load_plan(env.write_plan())
    got = cr.pin_problems(plan, cr.make_schedule(plan))
    assert "the drawn map text of CC L2 is the model-made reading parses.L2: refused" in got
    assert any(p.startswith("gates.map_texts CC L2: ") and "pinned" in p for p in got)



# ----- Gemini's note 21 on 7e24f77c: seven faults, each reproduced here first ---------------------------------------
def _rewrite(path, fn):
    doc = json.loads(Path(path).read_text())
    fn(doc)
    Path(path).write_text(json.dumps(doc))


def test_g1_a_run_whose_calls_show_only_in_its_usage_or_ledger_must_show_its_program_model_and_session(env):
    plan = cr.load_plan(env.write_plan())
    cell = next(c for c in cr.cells_of(cr.make_schedule(plan)) if c["model_key"] == "opus")
    folder = run_one(env, plan, cell, "ok")

    def hide(rep):
        rep["method_result"] = {"usage_by_role": {"navigator": {"calls": 12, "client_versions": []}}}
        rep["caps_check"]["model_calls"] = {"charged": 12}
        rep["models"] = {"navigator": {"reported": []}}
    _rewrite(folder / "report.json", hide)
    (folder / "method" / "mip" / "run" / "episode_0.jsonl").unlink()
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert {"program_version", "reported_model", "no_session_inputs"} <= set(got["void_codes"]), got["void_codes"]
    # stopped before it wrote its result: no version and no model to ask, but its ledger counted calls, so its
    # session inputs are asked (they are written before the first call)
    _rewrite(folder / "report.json", lambda rep: rep.update(method_result=None, status="WALL_TIMEOUT"))
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["void_codes"] == ["no_session_inputs"], got["void_codes"]


# ----- a seat that names no model in its calls (plan decision 51, 19 Dec 2026) ---------------------------------------
def _session_rows(folder):
    (path,) = sorted(folder.glob(cr.SESSION_RECORDS["codex"]))
    return path, [json.loads(line) for line in path.read_text().split("\n") if line.strip()]


def _session_write(path, rows):
    path.write_text("".join((r if isinstance(r, str) else json.dumps(r)) + "\n" for r in rows))


def test_a_seat_that_names_no_model_in_its_calls_is_held_to_the_model_by_its_own_session_record(env):
    plan = cr.load_plan(env.write_plan())
    cells = cr.cells_of(cr.make_schedule(plan))
    cell = next(c for c in cells if c["model_key"] == "astra" and c["condition"] == "U-L0")
    folder = run_one(env, plan, cell, "ok")
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["class"] == "counts" and got["void_codes"] == [], got["reasons"]
    assert got["session"] == {"files": 1, "turns": 1, "models": ["gpt-6-astra"], "efforts": ["xhigh"],
                              "providers": ["openai"], "responses": 5, "stray": 0, "unread": 0, "error": None}
    assert json.loads((folder / "report.json").read_text())["models"]["navigator"]["reported"] == []   # as the real seat
    path, rows = _session_rows(folder)

    def void(change, *said):
        """The watch's verdict on the run once its record is ``change``d: void for this rule alone, the lane stops."""
        new = json.loads(json.dumps(rows))
        out = change(new)
        new = out if isinstance(out, list) else new
        _session_write(path, new)
        got = cr.watch(plan, cell, folder, cr.State([]))
        assert (got["class"], got["void_codes"], got["stop_kind"], got["stop_codes"]) == (
            "void", ["session_model"], "void", ["session_model"]), (said, got["reasons"])
        assert all(any(x in why for why in got["void"]) for x in said), (said, got["void"])
        return got

    turn = next(i for i, r in enumerate(rows) if r["type"] == "turn_context")
    void(lambda n: n[turn]["payload"].update(model="gpt-another"), "names model ['gpt-6-astra', 'gpt-another']",
         "planned gpt-6-astra")
    void(lambda n: n[turn]["payload"].update(effort="low"), "names effort ['low', 'xhigh'], planned xhigh")
    void(lambda n: n[turn]["payload"]["collaboration_mode"]["settings"].update(model="gpt-another"), "names model")
    void(lambda n: n[turn]["payload"]["collaboration_mode"]["settings"].update(reasoning_effort="low"), "names effort")
    void(lambda n: n[turn]["payload"].pop("model"), "names model ['(not named)', 'gpt-6-astra']")
    void(lambda n: n[0]["payload"].update(model_provider="another"),
         "names provider ['another', 'openai'], planned openai")
    void(lambda n: n[0]["payload"].pop("model_provider"), "names provider ['(not named)', 'openai']")
    # the provider is the session's word: the thread's settings add to it and never stand in for it
    void(lambda n: [r for r in n if r["type"] != "session_meta"], "names provider ['(not named)', 'openai']")
    void(lambda n: next(r for r in n if r["type"] == "world_state")["payload"]["state"]["model"].update(model="gpt-x"),
         "names model ['gpt-6-astra', 'gpt-x']")
    void(lambda n: next(r for r in n if r["type"] == "event_msg")["payload"]["thread_settings"].update(model="gpt-x"),
         "names model ['gpt-6-astra', 'gpt-x']")
    # the thread's settings name an effort and a provider too, and they and the session's state the collaboration
    # settings' model (client 0.172.0 writes them all; 891 records of the old round and the 6 of 19 Dec): each is
    # held where it is named. Until reviewer K's finding (19 Dec 2026) only the model was read there

    def thread(n):
        return next(r for r in n if r["type"] == "event_msg")["payload"]["thread_settings"]

    def session_state(n):
        return next(r for r in n if r["type"] == "world_state")["payload"]["state"]
    void(lambda n: thread(n).update(reasoning_effort="low"), "names effort ['low', 'xhigh'], planned xhigh")
    void(lambda n: thread(n)["collaboration_mode"]["settings"].update(model="gpt-x"),
         "names model ['gpt-6-astra', 'gpt-x']")
    void(lambda n: thread(n)["collaboration_mode"]["settings"].update(reasoning_effort="low"),
         "names effort ['low', 'xhigh']")
    void(lambda n: thread(n).update(model_provider_id="another"), "names provider ['another', 'openai'], planned openai")
    void(lambda n: session_state(n)["collaboration_mode"].update(model="gpt-x"), "names model ['gpt-6-astra', 'gpt-x']")
    # a place that names none is not asked: a record without them counts, the turns name the model and the effort

    def bare(n):
        for key in ("reasoning_effort", "model_provider_id", "collaboration_mode"):
            thread(n).pop(key)
        session_state(n).pop("collaboration_mode")
    new = json.loads(json.dumps(rows))
    bare(new)
    _session_write(path, new)
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["class"] == "counts" and got["session"]["efforts"] == ["xhigh"], got["reasons"]
    void(lambda n: [r for r in n if r["type"] != "turn_context"], "names no turn")
    void(lambda n: n.append({"type": "token_usage_record", "payload": {"turn_id": "t2"}}),
         "1 of the 6 responses", "belong to no turn it names")
    void(lambda n: n.append({"type": "token_usage_record", "payload": {}}), "1 of the 6 responses")
    # a turn and responses that name no turn id never vouch for each other

    def no_ids(n):
        for r in n:
            if r["type"] in ("turn_context", "token_usage_record"):
                r["payload"].pop("turn_id")
    void(no_ids, "5 of the 5 responses")
    # a turn id that is no string names no turn, in a turn's row or in a response's: void, never an error of the
    # watch. A list there raised TypeError: the run's end row was never written, the lane died, and recover and
    # rerun-parked died on the same record (reviewer K, 19 Dec 2026)
    for odd in (["t1"], {"id": "t1"}, 7, True):
        void(lambda n: n[turn]["payload"].update(turn_id=odd), "5 of the 5 responses")
        void(lambda n: next(r for r in n if r["type"] == "token_usage_record")["payload"].update(turn_id=odd),
             "1 of the 5 responses")

    def one_number(n):
        for r in n:
            if r["type"] in ("turn_context", "token_usage_record"):
                r["payload"]["turn_id"] = 7
    void(one_number, "5 of the 5 responses")
    # a second turn of another model, among whose responses none is stray: the model alone voids
    void(lambda n: n.extend([{"type": "turn_context", "payload": {"turn_id": "t2", "model": "gpt-another",
                                                                  "effort": "xhigh"}},
                             {"type": "token_usage_record", "payload": {"turn_id": "t2"}}]),
         "names model ['gpt-6-astra', 'gpt-another']")
    # a row the client cut is counted and voids nothing: the turns name the model long before the end
    _session_write(path, rows + ['{"type": "token_usage_rec'])
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["class"] == "counts" and got["session"]["unread"] == 1 and got["session"]["responses"] == 5
    # a second record, and none at all
    _session_write(path, rows)
    second = path.with_name("rollout-second.jsonl")
    _session_write(second, [{"type": "turn_context", "payload": {"turn_id": "t9", "model": "gpt-another",
                                                                 "effort": "xhigh"}}])
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["void_codes"] == ["session_model"] and "records of the session: 2, not one" in got["void"][0]
    assert "gpt-another" in got["void"][0]
    second.unlink()
    other_home = folder / "method" / "mip" / "run" / "codex_home" / "episode_1" / "sessions" / "2026" / "12" / "19"
    other_home.mkdir(parents=True)                      # a second home of the same run counts as a second record
    _session_write(other_home / "rollout-b.jsonl", rows)
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["void_codes"] == ["session_model"] and "2, not one" in got["void"][0]
    (other_home / "rollout-b.jsonl").unlink()
    assert cr.watch(plan, cell, folder, cr.State([]))["class"] == "counts"
    path.unlink()
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["void_codes"] == ["session_model"] and "records of the session: 0, not one" in got["void"][0]
    assert got["stop_kind"] == "void"
    # the rule reads the plan: without the key the seat is not asked (and such a plan is refused when it is loaded)
    _session_write(path, rows)
    off = json.loads(json.dumps({k: v for k, v in plan.items() if not k.startswith("_")}))
    off["watch"].pop("model_in_session")
    path.unlink()
    got = cr.watch({**plan, "watch": off["watch"]}, cell, folder, cr.State([]))
    assert got["class"] == "counts" and got["session"] is None
    # the other seat is held by the provider's own word in every call, and its runs have no such record
    opus = next(c for c in cells if c["model_key"] == "opus" and c["condition"] == "U-L0")
    got = cr.watch(plan, opus, run_one(env, plan, opus, "ok"), cr.State([]))
    assert got["class"] == "counts" and got["session"] is None


def test_a_run_that_ended_before_its_result_may_show_no_session_record_and_never_another_s_model(env):
    plan = cr.load_plan(env.write_plan())
    cell = next(c for c in cr.cells_of(cr.make_schedule(plan)) if c["model_key"] == "astra" and c["condition"] == "U-L0")
    folder = run_one(env, plan, cell, "method_crash")           # no result.json: no usage, no model named
    assert not sorted(folder.glob(cr.SESSION_RECORDS["codex"]))
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert "session_model" not in got["void_codes"] and got["session"]["files"] == 0
    home = folder / "method" / "mip" / "run" / "codex_home" / "episode_0" / "sessions" / "2026" / "12" / "19"
    home.mkdir(parents=True)
    _session_write(home / "rollout-a.jsonl", [                  # it died in its first turn: the turn is on record
        {"type": "session_meta", "payload": {"model_provider": "openai"}},
        {"type": "turn_context", "payload": {"turn_id": "t1", "model": "gpt-6-astra", "effort": "xhigh"}}])
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert "session_model" not in got["void_codes"] and got["session"]["turns"] == 1
    _session_write(home / "rollout-a.jsonl", [
        {"type": "turn_context", "payload": {"turn_id": "t1", "model": "gpt-another", "effort": "xhigh"}}])
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert "session_model" in got["void_codes"] and got["stop_kind"] == "void"
    assert any("names model ['gpt-another'], planned gpt-6-astra" in why for why in got["void"])
    # reviewer L (20 Dec 2026). A record with a turn names all three: one with a turn and no session row names no
    # provider and is void here too (the client writes the session row first: a person looks). The manual says so.
    _session_write(home / "rollout-a.jsonl", [
        {"type": "turn_context", "payload": {"turn_id": "t1", "model": "gpt-6-astra", "effort": "xhigh"}}])
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert "session_model" in got["void_codes"] and got["stop_kind"] == "void"
    assert any("names provider ['(not named)'], planned openai" in why for why in got["void"])
    # the rule is each record's own turns: a record with no turn names nothing, alone or read after a whole one
    bare = [{"type": "world_state", "payload": {"state": {}}}]
    _session_write(home / "rollout-a.jsonl", bare)
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert "session_model" not in got["void_codes"]
    assert (got["session"]["files"], got["session"]["turns"], got["session"]["providers"]) == (1, 0, [])
    _session_write(home / "rollout-a.jsonl", [
        {"type": "session_meta", "payload": {"model_provider": "openai"}},
        {"type": "turn_context", "payload": {"turn_id": "t1", "model": "gpt-6-astra", "effort": "xhigh"}}])
    _session_write(home / "rollout-b.jsonl", bare)
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert "session_model" not in got["void_codes"]
    assert (got["session"]["files"], got["session"]["turns"], got["session"]["providers"]) == (2, 1, ["openai"])


def test_the_seat_word_default_sends_no_effort_so_the_record_s_effort_is_the_client_s_own(env):
    """A model planned with the effort ``default`` is sent no effort, and the client fills in its own: the record's
    effort is then not held; its model still is."""
    next(m for m in env.plan_dict["models"] if m["key"] == "astra")["effort"] = "default"
    plan = cr.load_plan(env.write_plan())
    cell = next(c for c in cr.cells_of(cr.make_schedule(plan)) if c["model_key"] == "astra" and c["condition"] == "U-L0")
    folder = run_one(env, plan, cell, "ok")
    path, rows = _session_rows(folder)
    for r in rows:                              # the client's own effort, in every place its record names one
        if r["type"] == "turn_context":
            r["payload"]["effort"] = r["payload"]["collaboration_mode"]["settings"]["reasoning_effort"] = "medium"
        elif r["type"] == "event_msg":
            settings = r["payload"]["thread_settings"]
            settings["reasoning_effort"] = settings["collaboration_mode"]["settings"]["reasoning_effort"] = "medium"
    _session_write(path, rows)
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["class"] == "counts" and got["session"]["efforts"] == ["medium"], got["reasons"]
    # nor is it held where the places differ: the seat word default holds no effort at all
    rows[next(i for i, r in enumerate(rows) if r["type"] == "event_msg")]["payload"]["thread_settings"][
        "reasoning_effort"] = "high"
    _session_write(path, rows)
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["class"] == "counts" and got["session"]["efforts"] == ["high", "medium"], got["reasons"]
    for r in rows:
        if r["type"] == "turn_context":
            r["payload"]["model"] = "gpt-another"
    _session_write(path, rows)
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["void_codes"] == ["session_model"] and "names model" in got["void"][0]


def test_a_run_whose_session_record_names_another_model_stops_its_lane_at_once(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    target = next(c for c in cells if c["backend"] == "codex")
    env.scenario({f"{target['episode']}|{target['setting']}|{target['model']}|r{target['repeat']}": ["other_model", "ok"]})
    r = env.lane(path)
    assert r.returncode == 9, r.stdout
    e = ends(env.journal())
    assert e[-1]["cell"] == target["id"] and e[-1]["kind"] == "void" and e[-1]["watch"]["stop_codes"] == ["session_model"]
    assert e[-1]["watch"]["session"]["models"] == ["gpt-another"] and Path(e[-1]["folder"]).is_dir()
    assert "session_model" in r.stdout and "gpt-another" in r.stdout
    assert all(x["kind"] == "result" for x in e[:-1])
    assert all(x["watch"]["session"] == {"files": 1, "turns": 1, "models": ["gpt-6-astra"], "efforts": ["xhigh"],
                                         "providers": ["openai"], "responses": 5, "stray": 0, "unread": 0, "error": None}
               for x in e[:-1] if cells[[c["id"] for c in cells].index(x["cell"])]["backend"] == "codex")


def test_a_plan_with_a_model_that_nothing_holds_to_its_runs_is_refused(env, real_plan):
    assert cr.load_plan(env.write_plan())["watch"]["model_in_session"] == {"codex": {"provider": "openai"}}
    watch = dict(env.plan_dict["watch"])
    watch.pop("model_in_session")
    with pytest.raises(cr.Refused, match="model astra .backend 'codex'.: nothing holds its runs to the model"):
        cr.load_plan(env.write_plan(watch=watch))
    # held either way: the provider's word in every call, or the seat's own record, with or without a provider named
    cr.load_plan(env.write_plan(watch={**watch, "model_reported_backends": ["claude", "codex"]}))
    cr.load_plan(env.write_plan(watch={**watch, "model_in_session": {"codex": {}}}))
    with pytest.raises(cr.Refused, match="model opus .backend 'claude'.: nothing holds"):
        cr.load_plan(env.write_plan(watch={**watch, "model_reported_backends": [], "model_in_session": {"codex": {}}}))
    for bad in (["codex"], {"codex": "openai"}, {"codex": {"provider": ""}}, {"codex": {"provider": 3}},
                {"codex": {"model": "gpt-6-astra"}}, {"claude": {}}, {"another": {"provider": "openai"}}):
        with pytest.raises(cr.Refused, match="watch.model_in_session is"):
            cr.load_plan(env.write_plan(watch={**watch, "model_in_session": bad}))
    # the real plan: every model is held, the Codex seat by its own record and the provider it names
    real = real_plan
    assert real["watch"]["model_reported_backends"] == ["claude"]
    assert real["watch"]["model_in_session"] == {"codex": {"provider": "openai"}}
    assert {m["backend"] for m in real["models"]} == {"claude", "codex"}


def test_g2_a_rejected_placement_of_a_blocked_way_cell_counts_and_stops_the_lane_never_void(env):
    for arm in env.plan_dict["arms"]:
        arm["on"] = arm["group"] == "closures"
    plan = cr.load_plan(env.write_plan())
    cell = next(c for c in cr.cells_of(cr.make_schedule(plan)) if c.get("world") == "closure")
    folder = run_one(env, plan, cell, "placement")
    assert not (folder / "evaluation" / "episode_record.json").exists()
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert (got["class"], got["void_codes"], got["stop_kind"]) == ("counts", [], "halt"), got["void"]
    _rewrite(folder / "report.json", lambda rep: rep["row_identity"].update(world_sha256="w0" * 32))
    assert cr.watch(plan, cell, folder, cr.State([]))["void_codes"] == ["world"]     # it planned the open world


def test_g3_a_run_the_scorer_refused_stops_the_lane_at_once_and_is_never_tried_again(env):
    plan = cr.load_plan(env.write_plan())
    cell = cr.cells_of(cr.make_schedule(plan))[0]
    folder = run_one(env, plan, cell, "ok")
    for f in ("episode_record.json", "episode_scoring.json"):
        (folder / "evaluation" / f).unlink()
    _rewrite(folder / "report.json",
             lambda rep: rep.update(scoring_refused={"type": "BandRasterError", "message": "a band raster"}))
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["class"] == "void" and got["stop_kind"] == "void" and "scoring_refused" in got["stop_codes"], got


def test_g4_a_map_reading_the_run_paid_for_without_its_cost_makes_the_cost_unknown(env):
    plan = cr.load_plan(env.write_plan())
    cell = cr.cells_of(cr.make_schedule(plan))[0]
    folder = run_one(env, plan, cell, "ok")
    _rewrite(folder / "report.json", lambda rep: rep.update(map_reading={"cached": False, "cost_usd": None}))
    assert cr.run_cost(plan, folder, cell["model"])[0] is None
    _rewrite(folder / "report.json", lambda rep: rep.update(map_reading={"cached": False, "cost_usd": 0.4}))
    assert cr.run_cost(plan, folder, cell["model"])[0] == pytest.approx(1.25 + 0.4)
    _rewrite(folder / "report.json", lambda rep: rep.update(map_reading={"reader": "none", "cached": False,
                                                                           "cost_usd": 0.0}))
    assert cr.run_cost(plan, folder, cell["model"])[0] == pytest.approx(1.25)          # no reading: nothing spent


def test_g5_a_cell_that_only_met_a_busy_site_never_ran_and_a_later_busy_hides_no_failure(env):
    plan = cr.load_plan(env.write_plan())
    sched = cr.make_schedule(plan)
    b = sched["blocks"][0]["cells"][1]
    t = cr.now()

    def tried(n, kind, status):
        att = f"{b['id']}#{n}"
        return [{"event": "start", "attempt": att, "cell": b["id"], "lane": "one", "t": t, "reserve_usd": 6.5},
                {"event": "end", "attempt": att, "cell": b["id"], "lane": "one", "t": t, "kind": kind,
                 "status": status, "charged_usd": 0, "folder": None}]
    line = cr.cell_result(plan, b, cr.State(tried(1, "busy", "SIM_BUSY")))
    assert (line["state"], line["attempts"]) == ("not_run", 0)
    assert cr.block_state([{"state": "counts"}, line]) == "cut"            # the round stopped in it: nothing lost
    line = cr.cell_result(plan, b, cr.State(tried(1, "technical", "no report.json") + tried(2, "busy", "SIM_BUSY")))
    assert (line["state"], line["notes"]) == ("lost", "technical_no report.json")


def test_g6_a_group_waits_while_running_tries_hold_the_money_and_closes_only_on_money_spent(env):
    env.plan_dict["money"]["limit_usd"] = 100
    env.plan_dict["groups"].append({"name": "bonus", "trips": "main", "start_if_left_usd": 90})
    env.plan_dict["arms"].append({"id": "pose-L1", "group": "bonus", "setting": "oracle-pose", "level": "L1",
                                  "options": {"cell": "map2world_minimal"}, "repeats": 1})
    plan = cr.load_plan(env.write_plan())
    sched = cr.make_schedule(plan)
    main = [c for c in cr.cells_of(sched) if c["group"] == "main"]
    t = cr.now()

    def start(c):
        return {"event": "start", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": "two", "t": t,
                "reserve_usd": 6.5}

    def end(c, usd):
        return {"event": "end", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": "two", "t": t, "kind": "result",
                "status": "COMPLETED", "charged_usd": usd, "folder": None}
    rows = [start(c) for c in main] + [end(c, 0) for c in main[2:]]          # two still run on lane two: $13 held
    closed = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", closed=closed)
    assert cell is None and not closed, closed                               # $87 left only while $13 is held
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows + [end(c, 1.0) for c in main[:2]]), "one", closed=closed)
    assert cell is not None and cell["group"] == "bonus" and not closed      # settled at $2: $98 left
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows + [end(c, 6.0) for c in main[:2]]), "one", closed=closed)
    assert cell is None and closed and all("not started" in why for why in closed.values())   # $88 really spent-left


def test_g7_a_check_trip_named_by_a_relative_path_is_charged_once(env):
    path = env.write_plan()
    env.approve(path)
    run = env.runs / "smoke-run"
    run.mkdir()
    code = (f"import json; json.dump({{'status': 'COMPLETED', 'caps_check': {{'cost_usd': {{'priced': 2.5}}}}}}, "
            f"open({str(run / 'report.json')!r}, 'w'))")
    g = subprocess.run([sys.executable, "-B", str(DRIVER), "guard", str(path), "--label", "smoke", "--reserve-usd", "6.5",
                        "--report", "smoke-run/report.json", "--allow-model-calls", "--", sys.executable, "-c", code],
                       capture_output=True, text=True, cwd=env.runs)
    assert g.returncode == 0, g.stderr
    m = cr.money(cr.load_plan(path), cr.State(env.journal()))
    assert m["spent"] == pytest.approx(2.5) and m["outside_runs"] == 0, m


# ----- class D: parked with its cause, re-run once by the coordinator's command (his standing decision, 18 Dec) -------
def test_class_d_parks_its_cell_with_the_named_cause_the_lane_goes_on_and_one_command_reruns_it_once(env):
    import csv
    env.plan_dict["watch"]["bad_in_a_row"] = 20
    env.plan_dict["retry"]["class_d_window_runs"] = 3
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    p, s = cells[0], cells[6]
    env.scenario({key(p): ["provider_failed", "ok"], key(s): ["sim_failed", "sim_failed"]})
    r = env.lane(path)
    assert r.returncode == 0, r.stdout
    j = env.journal()
    e = {x["cell"]: x for x in ends(j)}
    assert e[p["id"]]["parked"] and e[p["id"]]["cause"].startswith("ProviderUnavailable")
    assert e[s["id"]]["parked"] and e[s["id"]]["cause"].startswith("SimCrashed")
    assert [cr.cell_state(c, cr.State(j), plan)[0] for c in (p, s)] == ["parked", "parked"]
    assert len(ends(j, "result")) == 14 and env.n_calls() == 16              # the lane went on; nothing ran again
    stat = cr.status(cr.load_plan(path))
    assert {x["cell"] for x in stat["parked"]} == {p["id"], s["id"]} and all(x["cause"] for x in stat["parked"])
    out = env.tmp / "results.csv"
    cr.results(cr.load_plan(path), str(out))
    lines = {x["cell"]: x for x in csv.DictReader(open(out))}
    assert lines[p["id"]]["state"] == "parked" and "PROVIDER_FAILED" in lines[p["id"]]["notes"]
    assert lines[p["id"]]["block_state"] == "running"                       # the round is not over for its block
    assert env.rerun_parked(path).returncode == 0 and env.n_calls() == 16    # no line on the cause: nothing runs
    assert env.cause(path, "no such try", "x").returncode == 2
    assert env.cause(path, e[p["id"]]["attempt"], "the provider's outage at 03:10; go").returncode == 0
    rr = env.rerun_parked(path)
    assert rr.returncode == 0, rr.stdout
    j = env.journal()
    start = [x for x in j if x.get("event") == "start" and x["cell"] == p["id"]][-1]
    assert "--rerun-of" in start["argv"] and start["rerun_of"] == e[p["id"]]["folder"] and start["parked_rerun"]
    assert [x["kind"] for x in ends(j) if x["cell"] == p["id"]] == ["technical", "result"]
    assert cr.cell_state(s, cr.State(j), plan)[0] == "parked"                 # no line on its cause yet
    assert env.cause(path, e[s["id"]]["attempt"], "the server was killed by the site; go").returncode == 0
    assert env.rerun_parked(path).returncode == 0
    j = env.journal()
    start = [x for x in j if x.get("event") == "start" and x["cell"] == s["id"]][-1]
    assert "--rerun-of" not in start["argv"] and start["parked_rerun"]       # a simulator's failure: a new run
    assert [x["kind"] for x in ends(j) if x["cell"] == s["id"]] == ["technical", "technical"]
    assert cr.cell_state(s, cr.State(j), plan)[0] == "lost"                   # one re-run only (RUNS.md 4)
    assert env.rerun_parked(path).returncode == 0 and env.n_calls() == 18


def test_a_second_class_d_within_ten_runs_of_the_lane_stops_it(env):
    env.plan_dict["watch"]["bad_in_a_row"] = 20
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    key = lambda c: f"{c['episode']}|{c['setting']}|{c['model']}|r{c['repeat']}"
    env.scenario({key(cells[0]): ["sim_failed"], key(cells[4]): ["provider_failed"]})
    r = env.lane(path)
    assert r.returncode == 12 and "second class D" in r.stdout, r.stdout
    assert [x["cell"] for x in ends(env.journal())][-1] == cells[4]["id"] and env.n_calls() == 5


def test_a_class_d_whose_cause_cannot_be_named_stops_the_lane(env):
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    first = cr.cells_of(cr.schedule_of(plan))[0]
    env.scenario({f"{first['episode']}|{first['setting']}|{first['model']}|r{first['repeat']}": ["sim_failed_unnamed"]})
    r = env.lane(path)
    assert r.returncode == 12 and "cannot be named" in r.stdout, r.stdout
    assert ends(env.journal())[-1]["parked"] and ends(env.journal())[-1]["cause"] is None


# ----- the leak scan's rule 2 (cr/score), as a gate and in the watch ------------------------------------------------
def test_a_record_scanned_by_another_coordinate_rule_is_void_and_stops_the_lane(env, monkeypatch):
    env.plan_dict["watch"]["coordinate_rule"] = 2
    plan = cr.load_plan(env.write_plan())
    cell = cr.cells_of(cr.make_schedule(plan))[0]
    assert cr.watch(plan, cell, run_one(env, plan, cell, "ok"), cr.State([]))["class"] == "counts"
    for rule in ("none", "1"):
        monkeypatch.setenv("FAKE_COORD_RULE", rule)
        got = cr.watch(plan, cell, run_one(env, plan, cell, "ok"), cr.State([]))
        assert (got["void_codes"], got["stop_kind"]) == (["leak_rule"], "void"), (rule, got["void"])


def test_the_gate_refuses_a_checkout_whose_leak_scan_is_not_the_planned_coordinate_rule(env):
    env.plan_dict["watch"]["coordinate_rule"] = 2
    path = env.write_plan()
    env.approve(path)
    assert any("coordinate rule" in p for p in cr.gate_problems(cr.load_plan(path), "one"))
    scan = env.co / cr.LEAK_SCAN_FILE
    scan.parent.mkdir(parents=True, exist_ok=True)
    scan.write_text("COORD_RULE = 2               # 1: any two decimals; 2: two decimals written as one point\n")
    git(env.co, "-c", "user.name=t", "-c", "user.email=t@t", "add", "-A")
    git(env.co, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "rule 2")
    env.plan_dict["gates"]["commit"] = git(env.co, "rev-parse", "HEAD")
    path = env.write_plan()
    env.approve(path)
    assert not any("coordinate rule" in p for p in cr.gate_problems(cr.load_plan(path), "one"))


def test_the_gate_wants_every_cell_s_static_texts_scanned_under_the_planned_rule_with_no_hit(env):
    """The free check before the round (the coordinator, 18 Dec 2026): W8 scans every static text a cell will send
    against its trip's true points; the gate reads the scan's result (gates.static_leak_scan) and wants rule 2, the
    pinned commit, every cell's texts and no hit; of exactly the kind the plan names (rendered texts, or their pinned
    sources), so that no partial scan passes."""
    env.plan_dict["watch"]["coordinate_rule"] = 2
    env.plan_dict["gates"]["static_leak_scan"] = None
    path = env.write_plan()
    env.approve(path)
    assert any("static texts' leak scan is not done yet" in p for p in cr.gate_problems(cr.load_plan(path), "one"))
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.make_schedule(plan, cr.data_root(plan)[0]))
    keys = sorted({cr.static_key(c) for c in cells})
    assert len(keys) == 6                       # 2 trips x (U-none, U-L0, pose-L0): both models send the same texts
    sources = sorted({k for c in cells for k in cr.static_sources(c)})
    assert sorted({k.split("|")[0] for k in sources}) == ["form", "level", "request"]   # no K arm in this plan
    assert len([k for k in sources if k.startswith("level|")]) == 2       # U-L0 and pose-L0 read L0; U-none no map
    scan = env.tmp / "static_scan.json"

    def problems(doc, kind="rendered", pin=None):
        scan.write_text(json.dumps(doc))
        env.plan_dict["gates"]["static_leak_scan"] = pin or {"kind": kind, "file": str(scan),
                                                             "sha256": cr.sha256_file(scan)}
        path = env.write_plan()
        env.approve(path)
        return [p for p in cr.gate_problems(cr.load_plan(path), "one") if "static" in p]

    good = {"kind": "rendered", "coordinate_rule": 2, "commit": env.plan_dict["gates"]["commit"], "cells": keys, "hits": 0}
    for doc, want in ((dict(good, hits=1), "1 hits"), (dict(good, hits=True), "True hits"),
                      (dict(good, cells=keys[1:]), "1 cells not scanned"),
                      (dict(good, coordinate_rule=1), "coordinate rule 1"), (dict(good, commit="f" * 40), "the texts of commit"),
                      (dict(good, kind=None), "a scan of kind None"), (dict(good, kind="sources"), "plan names kind rendered"),
                      (good, None)):
        probs = problems(doc)
        assert probs == [] if want is None else any(want in p for p in probs), (doc, probs)
    path = env.write_plan()
    scan.write_text(json.dumps(dict(good, hits=2)))             # changed after it was pinned
    probs = [p for p in cr.gate_problems(cr.load_plan(path), "one") if "static" in p]
    assert any("not the pinned file" in p for p in probs)
    # the sources' kind: every level text, request sentence and form (and K start text) the cells are made from
    src = dict(good, kind="sources", sources=sources)
    del src["cells"]
    assert problems(src, "sources") == []
    assert any("1 sources not scanned" in p for p in problems(dict(src, sources=sources[1:]), "sources"))
    assert any("plan names kind sources" in p for p in problems(good, "sources"))      # a rendered scan: not this kind
    assert any("must be {kind, file, sha256}" in p for p in problems(src, pin={"file": str(scan)}))
    assert any("must be {kind, file, sha256}" in p for p in problems(src, pin={"kind": "both", "file": str(scan),
                                                                                  "sha256": cr.sha256_file(scan)}))


def test_a_plan_that_still_carries_the_old_list_of_told_cells_on_l2_is_refused(env):
    """The trip rule of 18 Dec 2026 leaves no cell out of a number (on a sketch a failing rule is a property of the
    row), so ``analysis.rule1_l2_told_not_used``, the list of the rule before, is refused by the gate, empty or not;
    a plan without the key passes this check."""
    for told, refused in (("absent", False), ([], True), (["AA-0001"], True), (None, True)):
        env.plan_dict["analysis"].pop("rule1_l2_told_not_used", None)
        if told != "absent":
            env.plan_dict["analysis"]["rule1_l2_told_not_used"] = told
        path = env.write_plan()
        env.approve(path)
        probs = [p for p in cr.gate_problems(cr.load_plan(path), "one") if "rule1_l2" in p]
        assert bool(probs) is refused, (told, probs)
        assert not probs or "a key of the trip rule before 18 Dec 2026" in probs[0]


def test_the_gate_holds_the_checkout_s_code_to_its_judgment(env, tmp_path, monkeypatch):
    """Before any paid run the checkout's commit must be the code its pinned judgment judged
    (``judged_code_problems``: the checkout's own ``trip_set.code_problems``). A checkout without the module, without
    a judgment, or with a judgment the module refuses has nothing to hold here (the trips' check says so where a
    judged trip is listed); a judgment whose commits the checkout does not hold refuses the start; and the gate asks
    it at every start."""
    from mapnav_runner import trip_set as ts
    doc, _ = _judged_doc()
    assert cr.judged_code_problems(_judged_checkout(tmp_path / "bare", doc, module=False)) == []
    assert cr.judged_code_problems(_judged_checkout(tmp_path / "none", None)) == []
    assert cr.judged_code_problems(_judged_checkout(tmp_path / "odd", {**doc, "schema": "another"})) == []
    no_git = _judged_checkout(tmp_path / "no_git", doc)
    assert cr.judged_code_problems(no_git) == \
        [f"the judgment's code: {no_git} is no git checkout: its code cannot be held to the judgment's"]
    old = _judged_checkout(tmp_path / "old", doc)
    module = old / cr.TRIP_SET
    module.write_text(module.read_text().replace("def code_problems(", "def code_problems_absent("))
    assert cr.judged_code_problems(old) == \
        [f"the checkout's {cr.TRIP_SET} cannot hold its code to the judgment (it is older than 19 Dec 2026)"]
    # in a git checkout: the judgment names commits the checkout does not hold
    co = _judged_checkout(env.co, doc, ts.derived_marks(doc))
    subprocess.run(["git", "-C", str(co), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(co), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit", "-q",
                    "-m", "a judgment of other commits"], check=True)
    got = cr.judged_code_problems(co)
    assert len(got) == 2 and got[0].startswith(
        f"the judgment's code: the commit the tables were made on ({doc['head'][:12]}) and the checkout's commit (")
    assert all(q.endswith("are not of one history, or the checkout does not hold it") for q in got)
    env.plan_dict["gates"]["commit"] = subprocess.run(["git", "-C", str(co), "rev-parse", "HEAD"],
                                                      capture_output=True, text=True).stdout.strip()
    path = env.write_plan()
    env.approve(path)
    assert [q for q in cr.gate_problems(cr.load_plan(path), "one") if q.startswith("the judgment's code: ")] == got
    monkeypatch.setattr(cr, "judged_code_problems", lambda root: [])
    assert not [q for q in cr.gate_problems(cr.load_plan(path), "one") if "judgment's code" in q]


def _import_record(root, doc, marker="5" * 64, change=None):
    """Write the judging run's import record beside ``root``'s judgment, as the judging program names and forms it
    (``<stem>_import_log.json``; ``walks.records.marker_sha256``), and the judgment again with that record's sha256.
    ``change``: a function that edits the record before it is written."""
    from mapnav_runner import trip_set as ts
    record = {"walks": {"records": {"experiments": "/the/experiments", "marker_sha256": marker}}}
    if change:
        change(record)
    data = (json.dumps(record, indent=0, sort_keys=True) + "\n").encode("utf-8")
    where = (root / ts.JUDGMENT).with_name(Path(ts.JUDGMENT).stem + "_import_log.json")
    where.write_bytes(data)
    (root / ts.JUDGMENT).write_text(json.dumps({**doc, "import_log": hashlib.sha256(data).hexdigest()}))
    return where


def test_the_gate_holds_the_judgment_s_walks_to_the_marker_the_plan_pins(env, tmp_path, monkeypatch):
    """Before any paid run the walks the checkout's judgment read must be the pass the plan pins
    (``judged_marker_problems``; plan.md 7.3, decisions 43 and 45, H6): the judgment names its import record by
    sha256, that record names the walks marker by sha256, and ``gates.walks_marker_sha256`` must be that value. A
    checkout without the module, without a judgment, or with one the module refuses has nothing to hold here."""
    doc, _ = _judged_doc()
    mark, absent = "5" * 64, object()

    def plan(pin=mark):
        return {"gates": {} if pin is absent else {"walks_marker_sha256": pin}}

    co = _judged_checkout(tmp_path / "co", doc)
    record = _import_record(co, doc)
    assert cr.judged_marker_problems(plan(), co) == []
    not_pinned = ["the plan does not pin the walks its checkout's judgment read (gates.walks_marker_sha256: the "
                  "sha256 of the marker the first walks command wrote)"]
    for pin in (None, absent, "", mark[:63], mark + "5", "A" * 64, 5):
        assert cr.judged_marker_problems(plan(pin), co) == not_pinned, pin
    assert cr.judged_marker_problems(plan("6" * 64), co) == [
        "the judgment was made from the walks of the marker 555555555555, and the plan pins 666666666666 "
        "(gates.walks_marker_sha256)"]
    # the record beside the judgment must be the judgment's own
    kept = record.read_bytes()
    record.write_bytes(kept.replace(b"/the/experiments", b"/another/folder"))
    got = cr.judged_marker_problems(plan(), co)
    assert len(got) == 1 and got[0].startswith(
        "the import record beside the judgment (data/clean_round/judgment_import_log.json, sha256 ")
    assert got[0].endswith(") is not the one the judgment names (" + json.loads(
        (co / "data/clean_round/judgment.json").read_text())["import_log"][:12] + ")")
    record.unlink()
    assert cr.judged_marker_problems(plan(), co) == [
        "the checkout holds no import record beside its judgment (data/clean_round/judgment_import_log.json): the "
        "judgment's walks cannot be held to the marker the plan pins"]
    # a record that names no marker: the judgment of the rules alone, or a record of another form
    no_marker = ["the judgment's import record names no walks marker (a judgment of the rules alone judges no walk)"]
    for change in (lambda r: r.pop("walks"), lambda r: r["walks"].pop("records"),
                   lambda r: r["walks"]["records"].pop("marker_sha256"),
                   lambda r: r["walks"].update(records=["a list"]),
                   lambda r: r["walks"]["records"].update(marker_sha256=None)):
        _import_record(co, doc, change=change)
        assert cr.judged_marker_problems(plan(), co) == no_marker
    record.write_bytes(b"no json\n")
    (co / "data/clean_round/judgment.json").write_text(
        json.dumps({**doc, "import_log": hashlib.sha256(b"no json\n").hexdigest()}))
    assert cr.judged_marker_problems(plan(), co) == no_marker
    # nothing to hold: no module, no judgment, a judgment the module refuses (the trips' check says so)
    assert cr.judged_marker_problems(plan(None), _judged_checkout(tmp_path / "bare", doc, module=False)) == []
    assert cr.judged_marker_problems(plan(None), _judged_checkout(tmp_path / "none", None)) == []
    assert cr.judged_marker_problems(plan(None), _judged_checkout(tmp_path / "odd", {**doc, "schema": "another"})) == []
    # the gate asks it at every start, and a plan with a value of another form does not load
    _judged_checkout(env.co, doc)
    _import_record(env.co, doc)
    subprocess.run(["git", "-C", str(env.co), "add", "-A"], check=True)
    subprocess.run(["git", "-C", str(env.co), "-c", "user.name=t", "-c", "user.email=t@example.invalid", "commit",
                    "-q", "-m", "a judgment and its import record"], check=True)
    env.plan_dict["gates"]["commit"] = subprocess.run(["git", "-C", str(env.co), "rev-parse", "HEAD"],
                                                      capture_output=True, text=True).stdout.strip()

    def at_the_gate(pin):
        if pin is absent:
            env.plan_dict["gates"].pop("walks_marker_sha256", None)
        else:
            env.plan_dict["gates"]["walks_marker_sha256"] = pin
        path = env.write_plan()
        env.approve(path)
        return [q for q in cr.gate_problems(cr.load_plan(path), "one") if "marker" in q or q == "asked"]

    assert at_the_gate(mark) == []
    assert at_the_gate(None) == not_pinned and at_the_gate(absent) == not_pinned
    assert at_the_gate("6" * 64) == ["the judgment was made from the walks of the marker 555555555555, and the plan "
                                     "pins 666666666666 (gates.walks_marker_sha256)"]
    with monkeypatch.context() as m:
        m.setattr(cr, "judged_marker_problems", lambda plan, root: ["asked"])
        assert at_the_gate(mark) == ["asked"]
    for odd in ("5" * 63, "5" * 65, "G" * 64, 5, ["5" * 64], "AB" * 32, "5" * 63 + "F"):
        env.plan_dict["gates"]["walks_marker_sha256"] = odd
        with pytest.raises(cr.Refused, match="gates.walks_marker_sha256 is the sha256 of the official walks' marker "
                                             r"\(64 hex digits in lower case, as sha256sum prints them\)"):
            cr.load_plan(env.write_plan())


def test_the_real_plan_carries_the_pin_of_the_walks_its_judgment_read(real_plan):
    """The round's plan holds the key, so that the gate cannot be left out by leaving the key out: null until the
    freeze, then the sha256 of the official pass's marker (plan.md 7.3, decision 43)."""
    gates = real_plan["gates"]
    assert "walks_marker_sha256" in gates and "about_walks_marker_sha256" in gates
    assert gates["walks_marker_sha256"] is None or cr.HEX64.fullmatch(gates["walks_marker_sha256"])


def _judged_checkout(root, doc, marks=None, module=True):
    """A folder with the six study areas' manifests (their not-sound marks), the judgment table and, unless told not
    to, the checkout's own trip set module where the driver loads it from."""
    import shutil
    from mapnav_runner import trip_set as ts
    for a in ts.AREAS:
        f = root / ts.MANIFEST.format(area=a)
        f.parent.mkdir(parents=True, exist_ok=True)
        f.write_text(json.dumps({"area": f"ml{a}", "not_sound": (marks or {}).get(a, [])}))
    if doc is not None:
        (root / ts.JUDGMENT).parent.mkdir(parents=True, exist_ok=True)
        (root / ts.JUDGMENT).write_text(json.dumps(doc))
    if module:
        (root / cr.TRIP_SET).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / cr.TRIP_SET, root / cr.TRIP_SET)
    return root


def _judged_doc():
    """A judgment of the six areas in which every trip passes the rules and has arrived; and its trips, to edit."""
    from mapnav_runner import trip_set as ts
    trips = {}
    for a, n in {"BUDAPEST1": 6, "I13": 6, "T1": 12, "D": 12, "I24": 12, "I36": 12}.items():
        for s in range(1, n + 1):
            trips[f"{a}-{s:04d}"] = {"goal": f"{a}-G{(s - 1) % (n // 2) + 1}", "free_walk": "arrived",
                                     "walk_commit": "c" * 40,
                                     "levels": {L: {"rule1": "ok", "rule3": "ok", "rule6": "n/a"} for L in ts.LEVELS}}
    doc = {"schema": ts.JUDGMENT_SCHEMA, "head": "a" * 40, "walks_heads": ["c" * 40], "texts": "b" * 8,
           "store": "store_of_record", "rows": {f"ml{a}": "0" * 64 for a in ts.AREAS},
           "tables": {f"ml{a}": "2" * 64 for a in ts.AREAS}, "import_log": "1" * 64,
           "decision": "decided by the lead of the repair", "trips": trips}
    return doc, trips


def test_the_gate_holds_the_study_s_trips_to_the_checkout_s_final_judgment(env, tmp_path):
    """Before any paid run the trips of the judged areas must be the set the checkout's pinned judgment derives, from
    a judgment that is final (no trip that passes the rules without its free walk) and manifests that carry its
    marks (``judged_trips_problems``: the checkout's own ``trip_set.stale_plan_problems``). The gate used to hold the
    list to its order file alone, so a list made from a judgment with open walks passed (the second reviewer's note
    92). A set of other areas is not judged; a set that names a judged area without listing its trips is refused."""
    from mapnav_runner import trip_set as ts
    doc, trips = _judged_doc()
    derived = ts.derived_trip_set(doc)
    form = "area_ml{area}-{level}-test-{slot}"

    def plan(main, **more):
        return {"trip_sets": {"main": {"episode": form, **main}, "CC-closures": {"closures": "CC"}, **more}}

    good = _judged_checkout(tmp_path / "good", doc, ts.derived_marks(doc))
    assert cr.judged_trips_problems(plan({"trips": derived}), good) == []
    assert cr.judged_trips_problems(plan({"trips": list(reversed(derived))}), good) == []      # the order is the file's
    short = cr.judged_trips_problems(plan({"trips": derived[:-1]}), good)
    assert short == [f"trip set main: the judgment puts in trips the plan does not list: {derived[-1]}"]
    assert cr.judged_trips_problems(plan({"areas": {"AA": ["0001"]}}), good) == []             # no judged area
    by_area = cr.judged_trips_problems(plan({"areas": {"D": ["0001"], "AA": ["0001"]}}), good)
    assert by_area == ["trip set main: it names judged areas (D) without listing its trips: only the set the "
                       "judgment derives runs there"]
    twice = cr.judged_trips_problems(plan({"trips": derived}, extra={"episode": form, "trips": derived[:3]}), good)
    assert len(twice) == 1 and twice[0].startswith("trip set extra: the judgment puts in trips the plan does not list")
    # an open walk: the trip counts as out, so a list made from such a judgment equals its derived set and is refused
    trips["D-0008"].update(free_walk=None, walk_commit=None)
    waiting = _judged_checkout(tmp_path / "open", doc, ts.derived_marks(doc))
    assert cr.judged_trips_problems(plan({"trips": ts.derived_trip_set(doc)}), waiting) == \
        ["trip set main: the judgment is not final: 1 of the trips that pass the rules have no free walk (D-0008)"]
    trips["D-0008"].update(free_walk="arrived", walk_commit="c" * 40)
    # marks set by hand, no judgment, no module
    marked = _judged_checkout(tmp_path / "marked", doc)
    assert cr.judged_trips_problems(plan({"trips": derived}), marked) == \
        ["trip set main: the judgment marks trips the manifests do not mark: T1-0001, T1-0007"]
    none = _judged_checkout(tmp_path / "none", None)
    assert cr.judged_trips_problems(plan({"trips": derived}), none)[0].startswith("trip set main: no judgment table in")
    bare = _judged_checkout(tmp_path / "bare", doc, ts.derived_marks(doc), module=False)
    assert cr.judged_trips_problems(plan({"trips": derived}), bare) == \
        [f"trip set main: the checkout holds no {cr.TRIP_SET}, so its listed trips cannot be held to the judgment"]
    assert cr.judged_trips_problems(plan({"areas": {"AA": ["0001"]}}), bare) == []
    # and the gate asks it: the small plan's own areas are not judged; a listed set in a checkout without the module
    # is refused before any run
    path = env.write_plan()
    env.approve(path)
    assert not [q for q in cr.gate_problems(cr.load_plan(path), "one") if "judgment" in q]
    env.plan_dict["trip_sets"]["main"] = {"episode": form, "trips": ["AA-0001", "BB-0007"]}
    path = env.write_plan()
    env.approve(path)
    assert [q for q in cr.gate_problems(cr.load_plan(path), "one") if "judgment" in q] == \
        [f"trip set main: the checkout holds no {cr.TRIP_SET}, so its listed trips cannot be held to the judgment"]
    # a set that lists no trip is no set: its arms would run nothing and say nothing
    for empty in ({"trips": []}, {"areas": {}}, {"areas": {"AA": []}}):
        env.plan_dict["trip_sets"]["main"] = {"episode": form, **empty}
        with pytest.raises(cr.Refused, match="trip set main: it lists no trip"):
            cr.load_plan(env.write_plan())


def test_the_gate_reads_a_trip_s_area_from_its_episode_and_holds_each_lane_s_rows_to_the_judgment(tmp_path,
                                                                                                  monkeypatch):
    """The second reviewer's note 94. (1) Which area a trip is of is read from the episode it runs: an area named
    with the ``ml`` of a MapLadder area, under a form that does not write it, runs the same rows and is held the
    same; so is a form that writes the area itself. (2) A closure set on a judged area is refused: the judgment
    judges no closure trip. (3) The rows each lane's runs read, in the sealed areas folder its machine profile names,
    must be the rows the judgment judged: rows drawn again after the judgment stop the lane, the marks drawn again
    do not. (4) The driver reads a profile's folder as the runner does."""
    from mapnav_runner import machine, trip_set as ts
    doc, _ = _judged_doc()
    store = tmp_path / "stores" / "sealed"

    def rows_file(area):
        return store / ts.ROWS_FILE.format(area=area)

    def write_rows(area, start=0, **more):
        rows_file(area).parent.mkdir(parents=True, exist_ok=True)
        rows_file(area).write_text("".join(json.dumps({"slot": s, "map_level": L, "start": [s, start], **more}) + "\n"
                                           for s in (1, 2) for L in ts.LEVELS))
    for a in ts.AREAS:                                       # each area's rows, which the judgment names
        write_rows(a)
        doc["rows"][f"ml{a}"] = ts.judged_rows_sha256(rows_file(a).read_bytes())
    derived = ts.derived_trip_set(doc)
    good = _judged_checkout(tmp_path / "good", doc, ts.derived_marks(doc))
    form, bare = "area_ml{area}-{level}-test-{slot}", "area_{area}-{level}-test-{slot}"

    def plan(main, lanes=None, **more):
        return {"trip_sets": {"main": main, **more}, "lanes": lanes or {}}

    # (1) the area by the episode it runs
    assert cr.judged_trips_problems(plan({"episode": bare, "trips": [f"ml{t}" for t in derived]}), good) == []
    short = cr.judged_trips_problems(plan({"episode": bare, "trips": [f"ml{t}" for t in derived[:-1]]}), good)
    assert short == [f"trip set main: the judgment puts in trips the plan does not list: {derived[-1]}"]
    unlisted = "it names judged areas (D) without listing its trips: only the set the judgment derives runs there"
    for main in ({"episode": bare, "areas": {"mlD": ["0001"]}}, {"episode": form, "areas": {"d": ["0001"]}},
                 {"episode": "area_mlD-{level}-test-{slot}", "areas": {"AA": ["0001"]}},
                 {"episode": "{nothing}", "areas": {"D": ["0001"]}}):
        assert cr.judged_trips_problems(plan(main), good) == [f"trip set main: {unlisted}"], main
    assert cr.judged_trips_problems(plan({"episode": bare, "areas": {"AA": ["0001"], "mlAA": ["0002"]}}), good) == []
    # (2) a closure set on a judged area
    main = {"episode": form, "trips": derived}
    for closures in ({"closures": "D", "episode": form}, {"closures": "mlD", "episode": bare}, {"closures": "D"}):
        assert cr.judged_trips_problems(plan(main, cc=closures), good) == \
            ["trip set cc: a closure record's trips on the judged area D: the judgment judges no closure trip, so none "
             "runs there"], closures
    assert cr.judged_trips_problems(plan(main, cc={"closures": "CC", "episode": form}), good) == []
    # (3) the rows each lane reads
    profile = tmp_path / "ops" / "machine.json"
    profile.parent.mkdir()
    profile.write_text(json.dumps({"sealed_area_store": "../stores/sealed"}))
    lanes = {"one": {"machine": str(profile)}, "two": {"machine": str(profile)}}
    assert cr.judged_trips_problems(plan(main, lanes), good) == []
    assert cr.judged_trips_problems(plan(main, lanes), good, "one") == []
    write_rows("D", start=5)                                 # the rows drawn again: other starts
    moved = cr.judged_trips_problems(plan(main, lanes), good, "one")
    assert len(moved) == 1 and moved[0].startswith(
        f"lane one: the rows in {cr.profile_store(profile)}: mlD: the store's rows are not the rows the judgment names")
    assert [q[:9] for q in cr.judged_trips_problems(plan(main, lanes), good)] == ["lane one:", "lane two:"]
    write_rows("D", not_sound={"reason": "a mark"})          # the marks alone drawn again: the same rows
    assert cr.judged_trips_problems(plan(main, lanes), good, "one") == []
    write_rows("D", text_rules={"rule1": "fail", "rule3": "ok", "rule6": "n/a"})    # not the judgment's results
    stale = cr.judged_trips_problems(plan(main, lanes), good, "one")
    assert len(stale) == 10 and stale[0].endswith("D-0001 L0: its row's text_rules are not the judgment's")
    write_rows("D")
    assert cr.judged_trips_problems(plan(main, {"one": {}}), good) == \
        ["lane one: it names no machine profile, so the rows its runs read cannot be held to the judgment"]
    assert cr.judged_trips_problems(plan(main, {"one": {"machine": str(tmp_path / "absent.json")}}), good) == []
    assert cr.judged_trips_problems(plan({"episode": form, "areas": {"AA": ["0001"]}}, {"one": {}}), good) == []
    profile.write_text("{}")
    assert cr.judged_trips_problems(plan(main, lanes), good, "one") == \
        [f"lane one: machine profile {profile} names no sealed_area_store"]
    monkeypatch.delenv("CR_NOT_SET", raising=False)
    profile.write_text(json.dumps({"sealed_area_store": "${CR_NOT_SET}/sealed"}))
    assert cr.judged_trips_problems(plan(main, lanes), good, "one") == \
        [f"lane one: machine profile {profile}: its sealed_area_store names $CR_NOT_SET, which is not set"]
    profile.write_text("not json")
    assert cr.judged_trips_problems(plan(main, lanes), good, "one")[0].startswith(
        f"lane one: machine profile {profile} cannot be read")
    # (4) the folder is the one the runner reads
    monkeypatch.setenv("CR_STORES", str(tmp_path / "stores"))
    link = tmp_path / "elsewhere" / "machine.json"
    link.parent.mkdir()
    link.symlink_to(profile)
    for value in ("../stores/sealed", "${CR_STORES}/sealed", "$CR_STORES/sealed", str(store), "~/sealed"):
        profile.write_text(json.dumps({"sealed_area_store": value}))
        for path in (profile, link):
            assert cr.profile_store(path) == str(machine.load(path).sealed_area_store), (value, path)


def test_the_runs_per_closure_cell_the_analysis_reads_must_equal_the_closure_arms_repeats(env):
    """analysis.closure_runs_per_cell (W8, 18 Dec 2026, cr/score 771bb036): the runs of each blocked-way cell as the
    tables read them (without the key one, and every r1 line refused): a count of 1 or more, equal to the repeats of
    every closure arm switched on; else the gate stops."""
    def problems(n, repeats, on=True):
        for arm in env.plan_dict["arms"]:
            if arm["group"] == "closures":
                arm.update(on=on, repeats=repeats)
        if n is None:
            env.plan_dict["analysis"].pop("closure_runs_per_cell", None)
        else:
            env.plan_dict["analysis"]["closure_runs_per_cell"] = n
        path = env.write_plan()
        env.approve(path)
        return [p for p in cr.gate_problems(cr.load_plan(path), "one") if "closure_runs_per_cell" in p]
    assert problems(2, 2) == [] and problems(1, 1) == [] and problems(None, 1) == []
    assert problems(3, 2, on=False) == []                    # no closure arm switched on: nothing to read twice
    for n, repeats, want in ((None, 2, "absent (one run), the repeats of closure arms open (2), closed (2)"),
                             (1, 2, "is 1, the repeats"), (2, 1, "is 2, the repeats"), (0, 2, "not a count"),
                             (True, 1, "not a count"), ("2", 2, "not a count"), (2.0, 2, "not a count")):
        probs = problems(n, repeats)
        assert len(probs) == 1 and want in probs[0], (n, repeats, probs)


def test_the_real_plan_runs_its_oracle_arms_on_desktop1_alone_and_desktop2_leaves_out_i24(real_plan):
    """The oracle arms are desktop1's (the coordinator, 19 Dec 2026: a labelled oracle row runs on its lane's own machine
    only, framework/runner lease.py, and the lab's two lanes and desktop2 start their simulators at a remote site):
    562 of the 1,120 cells run on desktop1 alone. Decision 42 (19 Dec 2026): lane desktop2 leaves out area I24 (its
    simulator is not ready within the runner's limit there); I24's other cells run on desktop1 and the lab's lanes
    (lab and lab2, decision 55). A round played with the plan's four lanes (the dry run's play, any money) runs every
    cell once, each on a lane that runs it, the first-pass blocks starting in the schedule's order. The blocked ways'
    runs per cell, as the analysis reads them, are the arms' two."""
    plan = real_plan
    oracle = [a["id"] for a in plan["arms"] if a["setting"].startswith("oracle-")]
    assert len(oracle) == 11 and [(a["id"], a["site"]) for a in plan["arms"] if "site" in a] == [
        (a, "desktop1") for a in oracle]
    sched = cr.make_schedule(plan, ROOT)
    cells = cr.cells_of(sched)
    assert len(cells) == 1120 and sum(c["site"] == "desktop1" for c in cells) == 562
    assert {n: s["not_areas"] for n, s in plan["lanes"].items() if "not_areas" in s} == {"desktop2": ["I24"]}
    assert "I24" in {c["area"] for c in cells}
    for c in cells:
        runs = [n for n in plan["lanes"] if cr.lane_serves(plan, n, c)]
        assert runs == (["desktop1"] if c["site"] == "desktop1" else ["desktop1", "lab", "lab2"] if c["area"] == "I24" else
                        ["desktop1", "lab", "lab2", "desktop2"]), (c["id"], runs)
    assert plan["analysis"]["closure_runs_per_cell"] == 2 and cr.closure_runs_problems(plan) == []
    assert {c["repeat"] for c in cells if c["group"] == "closures"} == {0, 1}
    starts, real = [], cr.next_cell

    def seen(*args, **kw):
        got = real(*args, **kw)
        if got[0] is not None:
            starts.append((args[3], got[0]))
        return got
    unbounded = {**plan, "money": {**plan["money"], "limit_usd": 1e9}}
    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(cr, "next_cell", seen)
        cr.simulate(unbounded, sched, "high", len(plan["lanes"]))
    assert sorted(c["id"] for _, c in starts) == sorted(c["id"] for c in cells)          # each cell once
    assert {n.split("#")[0] for n, _ in starts} == set(plan["lanes"])
    assert not [c["id"] for n, c in starts if not cr.lane_serves(plan, n.split("#")[0], c)]
    first = [b["index"] for b in sched["blocks"] if b["pass"] == plan["passes"][0]]
    assert list(dict.fromkeys(c["block"] for _, c in starts if c["block"] in first)) == first


def test_astra_s_half_comes_first_in_its_block_and_from_its_last_day_none_of_its_cells_nor_a_block_it_left_starts(env):
    """'Astra first' with whole blocks (the coordinator, 18 Dec 2026): blocks stay in the trip order and complete; in a
    block the model whose access ends runs its half first, so at its end a started block has its half already or is
    cut: from that day none of its cells starts, nor any cell of a started block it left, nor a new block."""
    astra = next(m for m in env.plan_dict["models"] if m["key"] == "astra")
    astra["available_until"] = "2026-12-28"
    mixed = cr.make_schedule(cr.load_plan(env.write_plan()))
    env.plan_dict["first_in_block"] = "astra"
    plan = cr.load_plan(env.write_plan())
    sched = cr.make_schedule(plan)
    for b, m in zip(sched["blocks"], mixed["blocks"]):
        keys = [c["model_key"] for c in b["cells"]]
        assert keys == sorted(keys, key=lambda k: k != "astra") and {"astra", "opus"} <= set(keys)
        assert sorted(c["id"] for c in b["cells"]) == sorted(c["id"] for c in m["cells"])      # the same cells
    with pytest.raises(cr.Refused, match="first_in_block"):
        cr.load_plan(env.write_plan(first_in_block="gpt"))
    t = cr.now()

    def ran(c):
        return [{"event": "start", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": "two", "t": t,
                 "reserve_usd": 6.5},
                {"event": "end", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": "two", "t": t, "kind": "result",
                 "status": "COMPLETED", "charged_usd": 1.0, "folder": None}]
    b0, b1 = sched["blocks"][0]["cells"], sched["blocks"][1]["cells"]
    rows = [r for c in b0 if c["model_key"] == "astra" for r in ran(c)] + ran(b1[0])         # block 1: one astra cell
    day, late = dt.datetime(2026, 12, 27, 12, 0), dt.datetime(2026, 12, 28, 0, 1)
    for when in (day, late):                     # block 0's astra half is done: its opus half runs, even after the end
        cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=when)
        assert cell["block"] == 0 and cell["model_key"] == "opus"
    rows += [r for c in b0 if c["model_key"] == "opus" for r in ran(c)]
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=day)
    assert cell["block"] == 1 and cell["model_key"] == "astra"
    closed = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=late, closed=closed)
    assert cell is None
    whys = {cid: why for cid, why in closed.items() if cr.cell_by_id(sched)[cid]["block"] == 1}
    assert whys and all(("astra" in cid and "no longer start" in why) or ("opus" in cid and "is cut" in why)
                        for cid, why in whys.items()), whys
    assert all("available until" in why for cid, why in closed.items() if cr.cell_by_id(sched)[cid]["block"] > 1)


def test_a_run_folder_of_another_round_never_counts_as_a_cell_of_this_one(env):
    """No run of round 1 is reused (Gemini's note 25): a folder whose name says it started before the try did is
    never the try's, though its config names the cell, its report says COMPLETED, its files were touched today and
    the try's own output names it; it still counts as money if it lies in the lane's results folder."""
    plan = cr.load_plan(env.write_plan())
    cell = cr.cells_of(cr.make_schedule(plan))[0]
    t0 = time.time()
    # round 1's way of naming it, eight days before the try (a fixed date in the name made this test fail from the
    # ninth day after that date on: 19 Dec 2026, 10:15 UTC)
    stamp = dt.datetime.fromtimestamp(t0 - 8 * 86400, dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    old = env.runs / f"{cell['episode']}-r{cell['repeat']}-{stamp}"
    old.mkdir()
    (old / "config.json").write_text(json.dumps({
        "episode_id": cell["episode"], "setting": cell["setting"], "options": cell["options"],
        "models": {"navigator": {"model": cell["model"], "effort": cell["effort"]}}}))
    (old / "report.json").write_text(json.dumps({"status": "COMPLETED"}))
    assert cr.find_folder(cell, str(env.runs), set(), t0, said=str(old)) == (None, [])
    assert cr.find_folder(cell, str(env.runs), set(), t0) == (None, [])
    assert cr.named_since(old, t0 - 9 * 86400) and not cr.named_since(old, t0)
    assert not cr.named_since(env.runs / f"{cell['episode']}-r0-later", 0)        # no start in its name: never
    path = env.write_plan()
    env.approve(path)
    assert env.lane(path).returncode == 0                       # the lane runs every cell itself
    res = cr.results(cr.load_plan(path), str(env.tmp / "res.csv"))
    lines = list(csv.DictReader(open(env.tmp / "res.csv")))
    assert all(x["folder"] != str(old) and Path(x["folder"]).name != old.name for x in lines), res
    assert next(x for x in lines if x["cell"] == cell["id"])["state"] == "counts"
    usd, found = cr.outside_runs(cr.load_plan(path), cr.State(cr.read_journal(cr.load_plan(path))))
    assert found == [str(old)]                                  # unknown to the journal: money, never a result


def test_the_gate_wants_the_plan_to_carry_the_trip_rule_and_the_main_tests_order(env):
    """Gemini's note 25: the plan carries the trip set's rule and the order of the main tests (W8 writes both), so the
    approval of its sha256 covers them; without them the gate refuses."""
    for missing in ({}, {"trip_rule": "x"}, {"main_tests": ["T1"]}, {"trip_rule": "", "main_tests": []}):
        path = env.write_plan(analysis=missing)
        env.approve(path)
        probs = [p for p in cr.gate_problems(cr.load_plan(path), "one") if "analysis." in p]
        want = {k for k in ("trip_rule", "main_tests") if not missing.get(k)}
        assert {k for k in want if any(f"analysis.{k}" in p for p in probs)} == want and len(probs) == len(want)
    path = env.write_plan()
    env.approve(path)
    assert not [p for p in cr.gate_problems(cr.load_plan(path), "one") if "analysis." in p]


# ----- the stage-2 review of ca897f35: D1 to D4 ---------------------------------------------------------------------
def park(plan, cell, lane="one", status="SIMULATOR_FAILED", line=True):
    """A class D end of one cell on a lane, and the coordinator's line on it."""
    cr.append(plan, {"event": "start", "attempt": f"{cell['id']}#1", "cell": cell["id"], "lane": lane, "try": 1,
                     "episode": cell["episode"], "repeat": cell["repeat"], "reserve_usd": 6.5, "rerun_of": None,
                     "argv": ["x"]})
    cr.append(plan, {"event": "end", "attempt": f"{cell['id']}#1", "cell": cell["id"], "lane": lane, "exit": 1,
                     "folder": None, "kind": "technical", "status": status, "class_d": True, "parked": True,
                     "cause": "SimCrashed: server exit status -9", "charged_usd": 0.0, "charge_source": "zero",
                     "not_before": 0.0, "rerun_of": None})
    if line:
        cr.add_cause(plan, f"{cell['id']}#1", "the site restarted its simulator; go", rerun=True)


def test_d1_rerun_parked_goes_through_the_one_door_of_every_start(env):
    """rerun-parked starts nothing past a stop file, nothing while a try of the same run is open on another lane,
    nothing the money count holds back; another lane's parked cell only on the coordinator's word (--from-lane)."""
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cells = cr.cells_of(cr.schedule_of(plan))
    cell = next(c for c in cells if c["model_key"] == "astra" and c["condition"] == "U-L0")
    twin = next(c for c in cells if c["id"] != cell["id"] and cr.run_key(c) == cr.run_key(cell))
    park(plan, cell)
    (env.state / "STOP").write_text("stop\n")
    r = env.rerun_parked(path)
    assert r.returncode == 0 and env.n_calls() == 0 and "stop file STOP" in r.stdout, r.stdout
    (env.state / "STOP").unlink()
    cr.append(plan, {"event": "start", "attempt": f"{twin['id']}#1", "cell": twin["id"], "lane": "two", "try": 1,
                     "episode": twin["episode"], "repeat": twin["repeat"], "reserve_usd": 6.5, "argv": ["x"]})
    r = env.rerun_parked(path)                  # the same run is open on lane two: it stays parked
    assert r.returncode == 0 and env.n_calls() == 0 and "stays parked (open" in r.stdout, r.stdout
    cr.append(plan, {"event": "end", "attempt": f"{twin['id']}#1", "cell": twin["id"], "lane": "two", "exit": 0,
                     "folder": None, "kind": "busy", "status": "SIM_BUSY", "charged_usd": 0.0, "not_before": 0.0})
    r = env.rerun_parked(path)
    assert r.returncode == 0 and env.n_calls() == 1, r.stdout
    other = next(c for c in cells if c["model_key"] == "opus" and c["condition"] == "pose-L0")
    park(plan, other, lane="two")
    assert env.rerun_parked(path).returncode == 0 and env.n_calls() == 1         # lane two's: not without the word
    args = [sys.executable, "-B", str(DRIVER), "rerun-parked", str(path), "--lane", "one", "--from-lane", "two",
            "--allow-model-calls"]
    r = subprocess.run(args, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and env.n_calls() == 2, r.stdout
    start = [x for x in env.journal() if x.get("event") == "start" and x["cell"] == other["id"]][-1]
    assert start["lane"] == "one" and start["from_lane"] == "two" and start["parked_rerun"]


def test_d1_the_door_s_money_counts_the_owed_halves_for_a_parked_re_run_too(env):
    """With two passes the door's money check for rerun-parked counts the owed cells ahead of the parked one: a
    parked cell of a later group does not take the money set aside for main's owed halves."""
    plan, sched = passes_plan(env)
    b = next(b for b in sched["blocks"] if b["group"] == "bonus")
    cell = b["cells"][0]
    rows = ran_rows(part(sched, "main", "astra")) + failed_rows(cell, 1, "SIMULATOR_FAILED")
    rows.append({"event": "cause", "attempt": f"{cell['id']}#f0", "text": "go", "rerun": True, "t": cr.now()})
    m = cr.money(plan, cr.State(rows), sched, DAY)
    main_opus = sum(c["high_usd"] for c in part(sched, "main", "opus"))
    assert m["set_aside"] > main_opus                               # main's opus half and the parked cell's pair
    for limit, held in ((m["spent"] + main_opus + 6.5 - 0.01, "money"), (m["spent"] + main_opus + 6.5 + 0.01, None)):
        plan, sched = passes_plan(env, limit=limit)
        st = cr.State(rows)
        assert cr.cell_state(cell, st, plan)[0] == "parked"
        assert cr.cell_door(plan, sched, st, "one", cell, DAY, parked_rerun=True)[0] == held


def test_d2_a_class_d_cell_whose_one_re_run_failed_is_lost_and_its_end_row_agrees(env):
    plan = cr.load_plan(env.write_plan())
    cell = cr.cells_of(cr.schedule_of(plan))[0]
    t = iter(f"2026-12-18T00:0{i}:00+00:00" for i in range(10))
    start = lambda n, **x: {"event": "start", "attempt": f"a#{n}", "cell": cell["id"], "lane": "one", "try": n,
                            "episode": cell["episode"], "repeat": 0, "reserve_usd": 6.5, **x}
    end = lambda n, kind, status, **x: {"event": "end", "attempt": f"a#{n}", "cell": cell["id"], "lane": "one",
                                        "t": next(t), "kind": kind, "status": status, **x}
    d = [start(1), end(1, "technical", "SIMULATOR_FAILED", class_d=True, parked=True, cause="sim"),
         {"event": "cause", "attempt": "a#1", "text": "fixed", "rerun": True}, start(2, parked_rerun=True)]
    for second in (end(2, "void", "COMPLETED", watch={"void_codes": ["map_text"]}),
                   end(2, "technical", "METHOD_SETUP_FAILED"), end(2, "interrupted", "lost by its lane")):
        assert cr.cell_state(cell, cr.State(d + [second]), plan)[0] == "lost"         # never a third try by itself
    three = [start(1), end(1, "technical", "X"), start(2), end(2, "technical", "X"), start(3)]
    last = {"kind": "technical", "status": "SIMULATOR_FAILED", "class_d": True, "cause": "sim"}
    st = cr.State(three)
    assert not cr.parked_by_rule(plan, st, three[-1], last)                      # its tries are used up: lost ...
    assert cr.cell_state(cell, cr.State(three + [end(3, **{k: v for k, v in last.items() if k != "kind"},
                                                       kind="technical", parked=False)]), plan)[0] == "lost"
    assert cr.parked_by_rule(plan, cr.State(three[:3]), start(2), last)          # ... while a first class D parks


def test_d3_a_lost_cell_of_the_ending_model_leaves_its_block_whole_at_the_last_day(env):
    env.plan_dict["first_in_block"] = "astra"
    next(m for m in env.plan_dict["models"] if m["key"] == "astra")["available_until"] = "2026-12-28"
    plan = cr.load_plan(env.write_plan())
    sched = cr.schedule_of(plan)
    b0 = sched["blocks"][0]["cells"]
    astra = [c for c in b0 if c["model_key"] == "astra"]
    opus = [c for c in b0 if c["model_key"] == "opus"]
    rows = ran_rows(astra[:1], 1.0) + failed_rows(astra[1], 3) + ran_rows(astra[2:], 1.0) + ran_rows(opus[:1], 1.0)
    assert cr.cell_state(astra[1], cr.State(rows), plan)[0] == "lost"
    closed = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=dt.datetime(2026, 12, 28, 1, 0), closed=closed)
    assert cell is not None and cell["id"] == opus[1]["id"], closed
    rows = ran_rows(astra[:1], 1.0) + failed_rows(astra[1], 1) + ran_rows(astra[2:], 1.0) + ran_rows(opus[:1], 1.0)
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=dt.datetime(2026, 12, 28, 1, 0))
    assert cell is None or cell["block"] != 0                       # a cell still to run at the date: the block is cut


def test_d4_a_try_that_only_met_a_busy_site_or_a_refusal_starts_no_gated_group(env):
    env.plan_dict["groups"].append({"name": "bonus", "trips": "main", "start_if_left_usd": 90})
    env.plan_dict["arms"].append({"id": "K-L0", "group": "bonus", "setting": "K", "level": "L0",
                                  "options": {"cell": "map2world_minimal"}, "repeats": 1})
    env.plan_dict["money"]["limit_usd"] = 50
    plan = cr.load_plan(env.write_plan())
    sched = cr.schedule_of(plan)
    rows = ran_rows([c for c in cr.cells_of(sched) if c["group"] != "bonus"], usd=0.1)
    bonus = next(c for c in cr.cells_of(sched) if c["group"] == "bonus")
    for kind, status in (("busy", "SIM_BUSY"), ("refused", "refused")):
        tried = rows + [{"event": "start", "attempt": f"{bonus['id']}#9", "cell": bonus["id"], "lane": "one",
                         "t": cr.now(), "reserve_usd": 6.5, "episode": bonus["episode"], "repeat": 0},
                        {"event": "end", "attempt": f"{bonus['id']}#9", "cell": bonus["id"], "lane": "one",
                         "t": cr.now(), "kind": kind, "status": status, "charged_usd": 0.0, "not_before": 0.0}]
        closed = {}
        cell, _, _ = cr.next_cell(plan, sched, cr.State(tried), "one", local=DAY, closed=closed)
        assert cell is None and any("starts only with $90.00" in w for w in closed.values()), (kind, cell, closed)


# ----- two passes: Astra's half of every group, then Opus's (the coordinator and the stage-2 review, 18 Dec 2026) ----
DAY, LATE = dt.datetime(2026, 12, 20, 12, 0), dt.datetime(2026, 12, 28, 12, 0)


def passes_plan(env, limit=None, **bonus):
    if not any(g["name"] == "bonus" for g in env.plan_dict["groups"]):
        env.plan_dict["groups"].append({"name": "bonus", "trips": "main"})
        env.plan_dict["arms"].append({"id": "pose-L1", "group": "bonus", "setting": "oracle-pose", "level": "L1",
                                      "options": {"cell": "map2world_minimal"}, "repeats": 1})
    g = next(g for g in env.plan_dict["groups"] if g["name"] == "bonus")
    g.pop("start_if_left_usd", None)
    g.update(bonus)
    env.plan_dict.update(passes=["astra", "opus"], halves_alone=["main"])
    next(m for m in env.plan_dict["models"] if m["key"] == "astra")["available_until"] = "2026-12-28"
    if limit is not None:
        env.plan_dict["money"]["limit_usd"] = round(limit, 4)
    plan = cr.load_plan(env.write_plan())
    return plan, cr.make_schedule(plan)


def ran_rows(cells, usd=None, running=False, lane="two"):
    t, out = cr.now(), []
    for c in cells:
        out.append({"event": "start", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": lane, "t": t,
                    "reserve_usd": 6.5, "episode": c["episode"], "repeat": c["repeat"]})
        if not running:
            out.append({"event": "end", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": lane, "t": t,
                        "kind": "result", "status": "COMPLETED", "charged_usd": c["high_usd"] if usd is None else usd,
                        "folder": None})
    return out


def failed_rows(cell, n, status="METHOD_SETUP_FAILED"):
    """n technical failures of one cell (class D when the status is one of CLASS_D: the cell is parked)."""
    t, out = cr.now(), []
    for i in range(n):
        out.append({"event": "start", "attempt": f"{cell['id']}#f{i}", "cell": cell["id"], "lane": "two", "t": t,
                    "reserve_usd": 6.5, "episode": cell["episode"], "repeat": cell["repeat"]})
        out.append({"event": "end", "attempt": f"{cell['id']}#f{i}", "cell": cell["id"], "lane": "two", "t": t,
                    "kind": "technical", "status": status, "charged_usd": 0.0, "folder": None,
                    "class_d": status in cr.CLASS_D, "parked": status in cr.CLASS_D})
    return out


def part(sched, group, p, trip=None):
    return [c for c in cr.cells_of(sched) if c["group"] == group and c["pass"] == p and trip in (None, c["trip"])]


def block_cells(sched, index):
    return sched["blocks"][index]["cells"]


def run_all(plan, sched, rows, local=DAY, lane="one"):
    """Every cell next_cell offers, run at its high guess, one at a time: (the cells in order, closed, blocked, rows)."""
    seen = []
    while True:
        closed, blocked = {}, {}
        cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), lane, local=local, closed=closed, blocked=blocked)
        if cell is None:
            return seen, closed, blocked, rows
        seen.append(cell)
        rows = rows + ran_rows([cell])


def test_two_passes_run_every_group_s_astra_half_then_every_opus_half_in_the_same_order(env):
    plan, sched = passes_plan(env)
    mixed = cr.make_schedule(cr.load_plan(env.write_plan(passes=None, halves_alone=None)))
    order = [b["pass"] for b in sched["blocks"]]
    k = order.index("opus")
    assert set(order[:k]) == {"astra"} and set(order[k:]) == {"opus"} and len(order) == 2 * k
    keys = lambda bs: [(b["group"], b["trip"], b["round"]) for b in bs]
    assert keys(sched["blocks"][:k]) == keys(sched["blocks"][k:]) == keys(mixed["blocks"])  # groups, trips as before
    for b in sched["blocks"]:
        assert {c["model_key"] for c in b["cells"]} == {b["pass"]} and all(c["high_usd"] > 0 for c in b["cells"])
        assert b["twins"] == [b["index"] + k if b["pass"] == "astra" else b["index"] - k]
    assert sorted(c["id"] for c in cr.cells_of(sched)) == sorted(c["id"] for c in cr.cells_of(mixed))
    est = cr.estimate(plan, sched, 1)            # a cell's set-aside is its share of its arm's guess: they add up
    assert sum(c["high_usd"] for c in cr.cells_of(sched)) == pytest.approx(
        sum(v["high"] for v in est["by_model_condition"].values()), abs=0.05)
    with pytest.raises(cr.Refused, match="passes"):
        cr.load_plan(env.write_plan(passes=["astra"]))


def test_a_block_starts_only_if_the_money_after_everything_owed_covers_both_its_halves_and_waits_else(env):
    plan, sched = passes_plan(env)
    rows = ran_rows(part(sched, "main", "astra"))                   # main's astra half paid at its high guess
    m = cr.money(plan, cr.State(rows), sched, DAY)
    assert m["set_aside"] == pytest.approx(sum(c["high_usd"] for c in part(sched, "main", "opus")), abs=1e-3)
    b0 = next(b for b in sched["blocks"] if b["group"] == "bonus")
    need = sum(c["high_usd"] for c in b0["cells"] + block_cells(sched, b0["twins"][0])) - b0["cells"][0]["high_usd"]
    plan, sched = passes_plan(env, limit=m["committed"] + need + 6.5 + 6.5 - 0.01)
    blocked = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=DAY, blocked=blocked)
    assert (cell["group"], cell["pass"]) == ("main", "opus")        # no deadlock: the owed half runs
    assert any(f"block {b0['index']} waits" in why for why in blocked.values()), blocked
    cheap = rows + ran_rows(part(sched, "main", "opus"), usd=0.0)  # paid below its guess: the block is checked again
    cell, _, _ = cr.next_cell(plan, sched, cr.State(cheap), "one", local=DAY)
    assert (cell["group"], cell["pass"], cell["block"]) == ("bonus", "astra", b0["index"])
    dear, closed = rows + ran_rows(part(sched, "main", "opus")), {}   # paid at its guess: a cent short, for good
    cell, _, _ = cr.next_cell(plan, sched, cr.State(dear), "one", local=DAY, closed=closed)
    assert cell is None and any(f"block {b0['index']} not started" in why for why in closed.values()), closed


def test_a_group_s_money_left_condition_is_measured_after_everything_owed(env):
    plan, sched = passes_plan(env)
    rows = ran_rows(part(sched, "main", "astra"))
    m = cr.money(plan, cr.State(rows), sched, DAY)
    plan, sched = passes_plan(env, limit=m["spent"] + 60, start_if_left_usd=60 - m["set_aside"] / 2)
    blocked = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=DAY, blocked=blocked)
    assert (cell["group"], cell["pass"]) == ("main", "opus")        # $60 left of money spent, less after the owed
    assert any("starts only with" in why for why in blocked.values()), blocked
    paid = rows + ran_rows(part(sched, "main", "opus"), usd=0.0)
    cell, _, _ = cr.next_cell(plan, sched, cr.State(paid), "one", local=DAY)
    assert (cell["group"], cell["pass"]) == ("bonus", "astra")


def test_a_later_half_waits_for_its_twin_and_a_pair_cut_for_the_money_is_cut_in_main_too(env):
    plan, sched = passes_plan(env)
    trips = sorted({c["trip"] for c in part(sched, "bonus", "astra")})
    rows = (ran_rows(part(sched, "main", "astra")) + ran_rows(part(sched, "main", "opus"))
            + ran_rows(part(sched, "bonus", "astra", trips[0]), running=True)
            + ran_rows(part(sched, "bonus", "astra", trips[1])))
    seen, _, _, _ = run_all(plan, sched, rows)
    assert [(c["group"], c["pass"], c["trip"]) for c in seen] == [("bonus", "opus", trips[1])]     # trip 0 waits
    # main: a block never started that money spent alone no longer covers is cut for the money, and so is its pair:
    # its Opus half never runs alone (the coordinator, 18 Dec 2026: alone only when cut by Astra's last day)
    x = next(b for b in sched["blocks"] if b["group"] == "main" and b["pass"] == "astra" and len(b["cells"]) == 1)
    rows = ran_rows([c for c in part(sched, "main", "astra") if c["block"] != x["index"]])
    rows += ran_rows([c for c in part(sched, "main", "opus") if c["block"] != x["twins"][0]])
    spent = cr.money(plan, cr.State(rows), sched, DAY)["spent"]
    need = sum(c["high_usd"] for c in block_cells(sched, x["twins"][0])) + 6.5 + 6.5
    plan, sched = passes_plan(env, limit=spent + need - 0.01)
    seen, closed, _, _ = run_all(plan, sched, rows)
    twin = {c["id"] for c in block_cells(sched, x["twins"][0])}
    assert x["cells"][0]["id"] in closed and not twin & {c["id"] for c in seen}, (seen, closed)
    assert all("cut for the money" in closed[c] for c in twin), closed
    # held only by a running try's reservation (it fits once that try ends): it waits, and so does its twin
    other = next(c for c in part(sched, "main", "opus") if c["block"] != x["twins"][0])
    rows_r = [r for r in rows if r["cell"] != other["id"]] + ran_rows([other], running=True)
    plan, sched = passes_plan(env, limit=spent - other["high_usd"] + need + 0.5)
    blocked = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows_r), "one", local=DAY, blocked=blocked)
    assert x["cells"][0]["id"] in blocked and cell is None, (cell, blocked)


def test_a_lost_cell_never_holds_back_its_twin_a_parked_one_waits_for_its_line_and_pass_two_waits_out_the_quiet(env):
    plan, sched = passes_plan(env)
    trips = sorted({c["trip"] for c in part(sched, "bonus", "astra")})
    lost_main, lost_bonus = part(sched, "main", "astra", trips[0])[0], part(sched, "bonus", "astra", trips[0])[0]
    parked = part(sched, "bonus", "astra", trips[1])[0]
    rows = ran_rows([c for c in part(sched, "main", "astra") if c["id"] != lost_main["id"]]) + failed_rows(lost_main, 3)
    rows += ran_rows([c for c in part(sched, "bonus", "astra") if c["id"] not in (lost_bonus["id"], parked["id"])])
    rows += failed_rows(lost_bonus, 3) + failed_rows(parked, 1, "SIMULATOR_FAILED")
    assert cr.cell_state(lost_bonus, cr.State(rows), plan)[0] == "lost"
    assert cr.cell_state(parked, cr.State(rows), plan)[0] == "parked"
    seen, closed, _, rows = run_all(plan, sched, rows)
    assert {c["id"] for c in seen} == ({c["id"] for c in part(sched, "main", "opus")}
                                       | {c["id"] for c in part(sched, "bonus", "opus", trips[0])})
    waits = {}
    cr.next_cell(plan, sched, cr.State(rows), "one", local=DAY, waits=waits)
    assert all(waits[c["id"]][0] == "parked" for c in part(sched, "bonus", "opus", trips[1]))
    assert set(cr.Count(plan, sched, cr.State(rows), DAY).owed) == (
        {parked["id"]} | {c["id"] for c in part(sched, "bonus", "opus", trips[1])})
    env.plan_dict["quiet_time"] = {"before_midnight_min": 70, "backends": ["claude"]}
    plan, sched = passes_plan(env)
    rows = ran_rows(part(sched, "main", "astra")) + ran_rows(part(sched, "bonus", "astra"))
    waits = {}
    assert cr.next_cell(plan, sched, cr.State(rows), "one", local=dt.datetime(2026, 12, 20, 23, 30), waits=waits)[0] is None
    assert waits and {w for w, _ in waits.values()} == {"quiet"}


def test_from_astra_s_last_day_cut_pairs_close_and_main_s_opus_halves_run_paired_ones_first(env):
    plan, sched = passes_plan(env)
    cut_trip = next(b for b in sched["blocks"] if b["group"] == "main")["trip"]    # the schedule's first trip is cut
    done_trip = next(c["trip"] for c in part(sched, "main", "astra") if c["trip"] != cut_trip)
    rows = ran_rows(part(sched, "main", "astra", done_trip)) + ran_rows(part(sched, "bonus", "astra", done_trip))
    seen, closed, _, _ = run_all(plan, sched, rows, local=LATE)
    assert all(c["pass"] == "opus" for c in seen)
    assert {c["id"] for c in seen} == ({c["id"] for c in part(sched, "main", "opus")}
                                       | {c["id"] for c in part(sched, "bonus", "opus", done_trip)})
    mains = [c["trip"] for c in seen if c["group"] == "main"]
    assert mains == sorted(mains, key=lambda t: t != done_trip)     # paired blocks first, then the ones alone
    assert all("pair is cut" in closed[c["id"]] for c in part(sched, "bonus", "opus", cut_trip))
    assert all("no longer start" in closed[c["id"]] for c in part(sched, "bonus", "astra", cut_trip))


def test_an_astra_half_that_never_starts_before_its_last_day_leaves_nothing_owed(env):
    """The coordinator (18 Dec): if the start slips, the K groups for Astra are given first, not main; an Astra half
    that never starts leaves nothing owed, neither its own cells nor its Opus twin's, before or at Astra's last day."""
    plan, sched = passes_plan(env)
    rows = ran_rows(part(sched, "main", "astra"))               # main's Astra halves ran; no bonus block started
    bonus = {c["id"] for c in cr.cells_of(sched) if c["group"] == "bonus"}
    main_opus = {c["id"] for c in part(sched, "main", "opus")}
    for local in (DAY, LATE):
        owed = set(cr.Count(plan, sched, cr.State(rows), local).owed)
        assert not bonus & owed and main_opus <= owed           # main's Opus halves stay owed: they always run
    seen, closed, _, _ = run_all(plan, sched, rows, local=LATE)
    assert {c["id"] for c in seen} == main_opus and bonus <= set(closed)
    assert cr.money(plan, cr.State(rows + ran_rows(seen)), sched, LATE)["set_aside"] == 0


def test_p1_from_astra_s_last_day_a_parked_astra_cell_no_longer_holds_its_twin(env):
    """Gemini's P1 (18 Dec): an Astra cell parked on 27 December holds its Opus twin while it can still run; from the
    28th its block is cut by the day, so main's Opus half runs alone and elsewhere the pair is cut (no wait for ever)."""
    plan, sched = passes_plan(env)
    trips = sorted({c["trip"] for c in part(sched, "main", "astra")})
    parked, parked_b = part(sched, "main", "astra", trips[0])[0], part(sched, "bonus", "astra", trips[1])[0]
    twin, twin_b = ({c["id"] for c in block_cells(sched, sched["blocks"][p["block"]]["twins"][0])} for p in (parked, parked_b))
    rows = ran_rows([c for c in part(sched, "main", "astra") if c["id"] != parked["id"]])
    rows += failed_rows(parked, 1, "SIMULATOR_FAILED") + failed_rows(parked_b, 1, "SIMULATOR_FAILED")
    rows += ran_rows([c for c in part(sched, "main", "opus") if c["id"] not in twin])
    rows += ran_rows(part(sched, "bonus", "astra", trips[0])) + ran_rows(part(sched, "bonus", "opus", trips[0]))
    waits = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=dt.datetime(2026, 12, 27, 12, 0), waits=waits)
    assert cell is None and set(waits) == twin | twin_b and {w for w, _ in waits.values()} == {"parked"}   # 27 Dec
    waits = {}
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=LATE, waits=waits)
    assert cell is not None and cell["id"] in twin and not waits, (cell, waits)
    seen, closed, _, _ = run_all(plan, sched, rows, local=LATE)
    assert {c["id"] for c in seen} == twin and all("pair is cut" in closed[c] for c in twin_b), closed


def test_p4_a_pair_cut_for_the_money_is_cut_in_main_too_and_the_last_day_keeps_each_cut_s_kind(env, monkeypatch):
    """The coordinator's decision (18 Dec): in main an Opus half runs alone only when its Astra half was cut by the
    last day, never when it was cut for the money (then the pair is cut, in every group). The kinds are written once
    from the last day (``last_day``), so money spent after it changes neither."""
    plan, sched = passes_plan(env)
    trips = sorted({c["trip"] for c in part(sched, "main", "astra")})
    rows = ran_rows(part(sched, "main", "astra", trips[0])) + ran_rows(part(sched, "main", "opus", trips[0]))
    rows += ran_rows(part(sched, "bonus", "astra")) + ran_rows(part(sched, "bonus", "opus"))
    x = next(b for b in sched["blocks"] if b["group"] == "main" and b["pass"] == "astra" and b["trip"] == trips[1])
    count = cr.Count(plan, sched, cr.State(rows), DAY)
    spent, both = count.spent, count.after(x["cells"][0]) - count.committed    # its two halves, its run, the margin
    opus_half = sum(c["high_usd"] for c in block_cells(sched, x["twins"][0]))
    plan, sched = passes_plan(env, limit=spent + max(opus_half, 6.5) + 1.0)   # its Opus half fits alone; not the pair
    assert spent + both > plan["money"]["limit_usd"]
    for local in (DAY, LATE):
        closed = {}
        cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "one", local=local, closed=closed)
        assert cell is None, (local, cell)
        assert all("for the money" in closed[c["id"]] for c in block_cells(sched, x["twins"][0])), closed
        assert cr.money(plan, cr.State(rows), sched, local)["set_aside"] == 0
    # both halves fit at the last day: cut by the day, so its Opus half runs alone, and money spent later keeps it so
    plan, sched = passes_plan(env, limit=spent + both + 1.0)
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: LATE)
    env.state.mkdir(exist_ok=True)
    assert cr.mark_last_day(plan, sched, cr.State(rows), "one")
    day = [r for r in cr.read_journal(plan) if r.get("event") == "last_day"]
    assert len(day) == 1 and day[0]["money_cut"] == [] and x["index"] in day[0]["day_cut"], day
    assert not cr.mark_last_day(plan, sched, cr.State(rows + day), "one")    # once
    charge = [{"event": "charge", "label": "after the day", "usd": 2.0, "t": cr.now()}]
    opus = {c["id"] for c in block_cells(sched, x["twins"][0])}
    assert opus <= set(cr.Count(plan, sched, cr.State(rows + day + charge), LATE).owed)
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows + day + charge), "one", local=LATE)
    assert cell is not None and cell["id"] in opus
    assert not opus & set(cr.Count(plan, sched, cr.State(rows + charge), LATE).owed)     # without the row: the money


class Slept(Exception):
    """The lane went to sleep, idle: it waits."""


def lane_here(env, monkeypatch, plan, lane="one"):
    """The lane run in this process at DAY, until it exits (its code) or would sleep idle (Slept)."""
    idle, real = float(plan["retry"]["idle_wait_s"]), time.sleep
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    monkeypatch.setattr(cr.time, "sleep", lambda s: (_ for _ in ()).throw(Slept(s)) if s == idle else real(s))
    return cr.run_lane(plan, lane)


@contextlib.contextmanager
def lane_up(env, name):
    """Lane ``name`` runs: its lock is held, as ``run_lane`` and ``rerun-parked`` hold it."""
    (env.state / "lanes").mkdir(parents=True, exist_ok=True)
    with open(env.state / "lanes" / f"{name}.lock", "a") as fh:
        fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            yield
        finally:
            fcntl.flock(fh, fcntl.LOCK_UN)


def lane_looks(env, monkeypatch, plan, lane, n):
    """The lane run in this process at DAY for at most ``n`` idle looks: (its exit code, None while it still waits;
    the looks made; its log's lines; its lane_stop rows)."""
    idle, real, looks = float(plan["retry"]["idle_wait_s"]), time.sleep, []
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)

    def sleep(seconds):
        if seconds != idle:
            return real(seconds)
        looks.append(seconds)
        if len(looks) == n:
            raise Slept(seconds)
    monkeypatch.setattr(cr.time, "sleep", sleep)
    code = None
    try:
        code = cr.run_lane(plan, lane)
    except Slept:
        pass
    at = env.state / "lanes" / f"{lane}.log"
    log = at.read_text().splitlines() if at.exists() else []
    return code, len(looks), log, [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"
                                   and r["lane"] == lane]


def retry_wait_rows(cell, lane="one"):
    """One technical failure of ``cell`` whose retry wait lasts an hour from now: the cell is in its retry wait."""
    return [{"event": "start", "attempt": f"{cell['id']}#1", "cell": cell["id"], "lane": lane, "t": cr.now(),
             "reserve_usd": 6.5, "episode": cell["episode"], "repeat": cell["repeat"]},
            {"event": "end", "attempt": f"{cell['id']}#1", "cell": cell["id"], "lane": lane, "t": cr.now(),
             "kind": "technical", "status": "FAILED", "charged_usd": 0.0, "folder": None,
             "not_before": time.time() + 3600}]


def held_by_the_money(env, rows, x, sched, plan):
    """The plan again with a limit at which the first-pass block x waits (G6) only for the owed cells' set-aside."""
    count = cr.Count(plan, sched, cr.State(rows), DAY)
    limit = count.committed + (count.after(x["cells"][0]) - count.committed) - 0.01
    plan, sched = passes_plan(env, limit=limit)
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    for r in rows:
        cr.append(plan, r)
    blocked = {}
    assert cr.next_cell(plan, sched, cr.State(cr.read_journal(plan)), "one", local=DAY, blocked=blocked)[0] is None
    assert any("waits" in why for why in blocked.values()), blocked
    return plan, sched


def test_p2_a_lane_does_not_stop_for_the_money_while_an_owed_cell_waits_out_its_technical_retry(env, monkeypatch):
    """Gemini's P2 (18 Dec): an owed cell in its technical wait, the next Astra block held for its set-aside: nothing
    runs and nothing fits now, but the waiting cell will run and may end below its guess; the lane waits (no exit 4)."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched = passes_plan(env)
    late = part(sched, "main", "opus")[0]
    rows = ran_rows(part(sched, "main", "astra")) + ran_rows([c for c in part(sched, "main", "opus") if c != late])
    rows += failed_rows(late, 1, "FAILED")
    rows[-1]["not_before"] = time.time() + 3600
    assert cr.cell_state(late, cr.State(rows), plan)[0] == "waiting"
    x = next(b for b in sched["blocks"] if b["group"] == "bonus" and b["pass"] == "astra")
    plan, sched = held_by_the_money(env, rows, x, sched, plan)
    with pytest.raises(Slept):
        lane_here(env, monkeypatch, plan)
    assert not [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]


def test_p2b_a_lane_waits_while_a_live_lane_of_another_site_owes_a_cell_and_stops_13_when_none_lives(env, monkeypatch):
    """Gemini's P2b (18 Dec): lane one does not serve the site of an owed cell; while lane two (which does) runs, lane
    one waits; when no lane that serves it runs, lane one stops with exit 13 naming the cell (not 4, not asleep)."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    next(a for a in env.plan_dict["arms"] if a["id"] == "pose-L0")["site"] = "desktop1"
    env.plan_dict["lanes"]["two"]["serves"] = ["desktop1"]
    plan, sched = passes_plan(env)
    desktop1 = [c for c in part(sched, "main", "opus") if c["site"] == "desktop1"]
    assert desktop1
    rows = ran_rows(part(sched, "main", "astra")) + ran_rows([c for c in part(sched, "main", "opus") if c not in desktop1])
    x = next(b for b in sched["blocks"] if b["group"] == "bonus" and b["pass"] == "astra")
    plan, sched = held_by_the_money(env, rows, x, sched, plan)
    (env.state / "lanes").mkdir(parents=True, exist_ok=True)
    with open(env.state / "lanes" / "two.lock", "a") as two:
        fcntl.flock(two, fcntl.LOCK_EX | fcntl.LOCK_NB)            # lane two runs
        with pytest.raises(Slept):
            lane_here(env, monkeypatch, plan)
        fcntl.flock(two, fcntl.LOCK_UN)                            # lane two is down
    assert lane_here(env, monkeypatch, plan) == 13
    stop = [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    assert [r["code"] for r in stop] == [13] and desktop1[0]["id"] in stop[0]["why"], stop
    assert "lane two" in stop[0]["why"] and "rerun-parked --from-lane" in stop[0]["why"]


def parked_holds_the_money(env):
    """Gemini's Q1 (18 Dec): pair 0's Astra half done, its Opus half done but for one cell parked (class D); the
    next Astra block is held only by that cell's set-aside. (plan, sched, the parked cell, its try, its set-aside,
    the held block)."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched = passes_plan(env)
    trips = sorted({c["trip"] for c in part(sched, "main", "astra")})
    parked = part(sched, "main", "opus", trips[0])[-1]
    rows = ran_rows(part(sched, "main", "astra", trips[0])) + ran_rows(part(sched, "bonus", "astra"))
    rows += ran_rows(part(sched, "bonus", "opus")) + ran_rows([c for c in part(sched, "main", "opus", trips[0])
                                                                if c["id"] != parked["id"]])
    rows += failed_rows(parked, 1, "PROVIDER_FAILED")
    x = next(b for b in sched["blocks"] if b["group"] == "main" and b["pass"] == "astra" and b["trip"] == trips[1])
    holds = cr.Count(plan, sched, cr.State(rows), DAY).owed[parked["id"]]
    plan, sched = held_by_the_money(env, rows, x, sched, plan)       # the limit: 0.01 short of x's start
    state = cr.State(cr.read_journal(plan))
    assert cr.cell_state(parked, state, plan)[0] == "parked" and holds > 0.01
    assert cr.Count(plan, sched, state, DAY).set_aside == pytest.approx(holds)   # the only money that holds x
    return plan, sched, parked, f"{parked['id']}#f0", holds, x


def test_q1_a_parked_owed_cell_keeps_the_lane_waiting_and_named_never_exit_4(env, monkeypatch):
    """Gemini's Q1 (18 Dec): the parked cell's set-aside alone holds the next block; the coordinator's line frees it
    either way, so the lane waits (no exit 4) and says at each look which cell holds how much and the two commands;
    ``status`` shows it too."""
    plan, sched, parked, attempt, holds, x = parked_holds_the_money(env)
    with pytest.raises(Slept):
        lane_here(env, monkeypatch, plan)
    assert not [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    said = [s for s in (env.state / "lanes" / "one.log").read_text().splitlines() if "held by the money" in s]
    assert len(said) == 1 and parked["id"] in said[0] and f"${holds:.2f}" in said[0], said      # once per look
    assert f"cause --attempt {attempt} --text TEXT --no-rerun" in said[0] and "rerun-parked --lane two" in said[0]
    got = cr.status(plan)["parked"]
    assert [(p["cell"], p["attempt"]) for p in got] == [(parked["id"], attempt)]
    assert got[0]["holds_usd"] == pytest.approx(holds, abs=1e-4)


def test_q1_after_the_line_not_run_again_the_held_block_fits_and_starts(env, monkeypatch):
    plan, sched, parked, attempt, holds, x = parked_holds_the_money(env)
    cr.add_cause(plan, attempt, "the provider's outage; not run again", rerun=False)
    state = cr.State(cr.read_journal(plan))
    assert cr.cell_state(parked, state, plan)[0] == "lost" and cr.Count(plan, sched, state, DAY).set_aside == 0
    cell, _, _ = cr.next_cell(plan, sched, state, "one", local=DAY)
    assert cell is not None and cell["id"] == x["cells"][0]["id"], cell


@pytest.mark.parametrize("usd", ["half", 6.0])
def test_q1_after_the_re_run_the_held_block_starts_or_is_cut_for_the_money(env, monkeypatch, usd):
    """The line says run again: until the re-run the lane still waits (its line names the re-run). A re-run for less
    than the set-aside frees the rest: the held block starts. One for more (within its reservation) leaves money spent
    alone too little for the block's two halves: the block is cut for the money (the hard case), what still fits
    runs, and the lane ends without a wait, as nothing can free money any more (exit 0, its closed lines say why)."""
    plan, sched, parked, attempt, holds, x = parked_holds_the_money(env)
    cr.add_cause(plan, attempt, "the provider's outage; run it again", rerun=True)
    with pytest.raises(Slept):
        lane_here(env, monkeypatch, plan)
    said = [s for s in (env.state / "lanes" / "one.log").read_text().splitlines() if "held by the money" in s]
    assert len(said) == 1 and "line is written" in said[0] and "rerun-parked --lane two" in said[0], said
    usd = round(holds / 2, 4) if usd == "half" else usd
    assert usd <= float(plan["money"]["reserve_per_run_usd"])
    for r in ran_rows([parked], usd=usd):
        cr.append(plan, {**r, "attempt": f"{parked['id']}#2"})
    state = cr.State(cr.read_journal(plan))
    assert cr.cell_state(parked, state, plan)[0] == "done"
    closed = {}
    cell, _, _ = cr.next_cell(plan, sched, state, "one", local=DAY, closed=closed)
    if usd < holds:
        assert cell is not None and cell["id"] == x["cells"][0]["id"], cell
        return
    assert all("too little for its two halves" in closed[c["id"]] for c in x["cells"]), closed
    assert lane_here(env, monkeypatch, plan) == 0
    rows = cr.read_journal(plan)
    assert not {c["id"] for c in x["cells"]} & {r["cell"] for r in rows if r.get("event") == "start"}
    assert any("too little for its two halves" in r["why"] for r in rows if r.get("event") == "closed")


def test_two_lanes_taking_turns_never_start_into_the_same_margin(env):
    plan, sched = passes_plan(env)
    rows = ran_rows(part(sched, "main", "astra")) + ran_rows(part(sched, "main", "opus"))
    spent = cr.money(plan, cr.State(rows), sched, DAY)["spent"]
    bb = [b for b in sched["blocks"] if b["group"] == "bonus" and b["pass"] == "astra"]
    one = sum(c["high_usd"] for c in bb[0]["cells"] + block_cells(sched, bb[0]["twins"][0]))
    plan, sched = passes_plan(env, limit=spent + one + 6.5 + 6.5 + 0.01)      # room for one block, not two
    started = []
    for lane in ("one", "two", "one", "two"):
        cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), lane, local=DAY)
        if cell is not None:
            started.append(cell)
            rows = rows + ran_rows([cell], running=True, lane=lane)
            m = cr.money(plan, cr.State(rows), sched, DAY)
            assert m["spent"] + m["reserved"] <= m["limit"] + 1e-9 and m["committed"] <= m["limit"] + 1e-9, m
    assert [c["block"] for c in started] == [bb[0]["index"]]       # lane two never takes the second block's start
    rows = [r for r in rows if r["cell"] != started[0]["id"]] + ran_rows(started)
    cell, _, _ = cr.next_cell(plan, sched, cr.State(rows), "two", local=DAY)
    assert cell["block"] == bb[0]["twins"][0]                        # the owed half, then


def test_when_runs_cost_more_than_their_guess_the_lower_group_s_owed_halves_are_cut_first(env):
    plan, sched = passes_plan(env)
    rows = ran_rows(part(sched, "main", "astra")) + ran_rows(part(sched, "bonus", "astra"))
    m = cr.money(plan, cr.State(rows), sched, DAY)
    main_opus = sum(c["high_usd"] for c in part(sched, "main", "opus"))
    plan, sched = passes_plan(env, limit=m["spent"] + main_opus + 6.5 - 0.01)   # an overrun ate bonus's money
    seen, _, blocked, rows = run_all(plan, sched, rows)
    assert {c["id"] for c in seen} == {c["id"] for c in part(sched, "main", "opus")}
    assert {c["id"] for c in part(sched, "bonus", "opus")} & set(blocked)
    m = cr.money(plan, cr.State(rows), sched, DAY)
    assert m["spent"] <= m["limit"]


def test_no_run_ever_starts_past_the_limit_with_the_set_asides_counted(env):
    """The proof the coordinator asked for, with set-asides present and two lanes taking turns: at every start and
    every end money spent + the running tries' reservations stays within the limit, whatever each run costs up to its
    reservation; with every run within its high guess every owed cell is paid."""
    _, sched = passes_plan(env)
    total = sum(c["high_usd"] for c in cr.cells_of(sched))
    rng = random.Random(7)
    for share, within in ((1.2, True), (0.9, True), (0.7, True), (0.6, False), (0.35, False), (0.2, False)):
        plan, sched = passes_plan(env, limit=total * share)
        rows, flight, aside = [], [], 0.0
        while True:
            lane = rng.choice(("one", "two"))
            cell = cr.next_cell(plan, sched, cr.State(rows), lane, local=DAY)[0] if len(flight) < 3 else None
            if cell is not None:
                rows += ran_rows([cell], running=True, lane=lane)
                flight.append(cell)
            elif flight:
                c = flight.pop(rng.randrange(len(flight)))
                usd = c["high_usd"] * rng.random() if within else rng.uniform(0.0, 6.5)
                rows.append({"event": "end", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": "two", "t": cr.now(),
                             "kind": "result", "status": "COMPLETED", "charged_usd": round(usd, 4), "folder": None})
            else:
                break
            m = cr.money(plan, cr.State(rows), sched, DAY)
            aside = max(aside, m["set_aside"])
            assert m["spent"] + m["reserved"] <= m["limit"] + 1e-9, m
        assert aside > 0 or share < 0.4             # below that no pair fits with its margin: nothing starts
        if within:
            assert not cr.Count(plan, sched, cr.State(rows), DAY).owed        # no owed cell left unpaid


# ----- a lane that does not run an area (not_areas; decision 42, 19 Dec 2026) -----------------------------------------
def tie_oracle_arms(env, tie):
    """The fixture's oracle arms on site s1, which lane one alone serves (tie), or on every lane's ("any")."""
    for a in env.plan_dict["arms"]:
        a.pop("site", None)
        if tie and a["setting"].startswith("oracle-"):
            a["site"] = "s1"
    for name, spec in env.plan_dict["lanes"].items():
        spec["serves"] = ["any", "s1"] if tie and name == "one" else ["any"]


def lanes_leave_out(env, **out):
    """The fixture's lanes with these not_areas (lane: [area, ...]), the other lanes' taken away."""
    for name, spec in env.plan_dict["lanes"].items():
        spec.pop("not_areas", None)
        if name in out:
            spec["not_areas"] = out[name]


def fixed_costs(env):
    """An old-cost table of the test's own (fixed numbers), so that a change of the repository's table never moves the
    rounds played here."""
    rows = ["model,setting,level,runs,mean_usd,sd_usd,p90_usd,mean_wall_s"]
    for model, f in (("claude-opus-5-5", 1.0), ("gpt-6-astra", 0.7)):
        for setting, level, usd in (("U", "none", 0.9), ("U", "L0", 1.4), ("oracle-pose", "L0", 1.2),
                                    ("oracle-pose", "L1", 1.3)):
            rows.append(f"{model},{setting},{level},40,{usd * f:.3f},0.5,{usd * f * 2:.3f},900")
    path = env.tmp / "old_costs.csv"
    path.write_text("\n".join(rows) + "\n")
    env.plan_dict["money"]["old_costs"] = str(path)


def played(plan, sched, lanes, seed, local=DAY, flights=3):
    """A round played in this process: at each step the lanes are asked, in an order the seed draws, until one gets a
    cell, which starts (a running try); when none does, a running try the seed draws ends, at a share of its high
    guess the seed draws. (every answer in order, [lane, cell id or None]; the rows)."""
    rng, rows, flight, answers = random.Random(seed), [], [], []
    while True:
        got = None
        for lane in (rng.sample(lanes, len(lanes)) if len(flight) < flights else ()):
            cell = cr.next_cell(plan, sched, cr.State(rows), lane, local=local)[0]
            answers.append([lane, cell and cell["id"]])
            if cell is not None:
                got = (lane, cell)
                break
        if got is not None:
            rows += ran_rows([got[1]], running=True, lane=got[0])
            flight.append(got)
        elif flight:
            lane, c = flight.pop(rng.randrange(len(flight)))
            rows.append({"event": "end", "attempt": f"{c['id']}#1", "cell": c["id"], "lane": lane, "t": cr.now(),
                         "kind": "result", "status": "COMPLETED", "folder": None,
                         "charged_usd": round(c.get("high_usd", 2.0) * rng.random(), 4)})
        else:
            return answers, rows


def first_pass_starts(plan, sched, rows):
    """The first-pass blocks in the order their first tries started (the rows' order)."""
    by_id = cr.cell_by_id(sched)
    first = {b["index"] for b in sched["blocks"] if b["pass"] == plan["passes"][0]}
    return list(dict.fromkeys(by_id[r["cell"]]["block"] for r in rows
                              if r.get("event") == "start" and by_id[r["cell"]]["block"] in first))


def test_a_lane_s_not_areas_names_areas_of_the_plan_each_once_and_every_cell_keeps_a_lane(env):
    """Decision 42: a lane's not_areas is a list of area ids, each once, that a trip set of the plan holds (a typo
    never passes); some lane runs every cell (its arm's site, its area); a plan without passes takes none (its path
    stays as it was)."""
    passes_plan(env)

    def refused(**out):
        lanes_leave_out(env, **out)
        with pytest.raises(cr.Refused) as e:
            cr.load_plan(env.write_plan())
        return str(e.value)
    for bad in ("AA", ["AA", "AA"], [""], [7], None):
        assert "not_areas is a list of area ids, each once" in refused(two=bad), bad
    assert "names ['ZZ'], which no trip set of the plan holds" in refused(two=["AA", "ZZ"])
    assert "no lane runs arm" in refused(one=["AA"], two=["AA"])
    lanes_leave_out(env, one=["CC"], two=["CC", "BB"])            # CC's arms are off: no cell of it is run
    assert cr.load_plan(env.write_plan())["lanes"]["two"]["not_areas"] == ["CC", "BB"]
    out = subprocess.run([sys.executable, "-B", str(DRIVER), "dry-run", str(env.write_plan())], capture_output=True,
                         text=True, timeout=300)
    assert out.returncode == 0 and any(l.startswith("lane two: serves ['any'], ")
                                       and "not areas ['CC', 'BB'] (decision 42)" in l for l in out.stdout.splitlines())
    next(a for a in env.plan_dict["arms"] if a["id"] == "pose-L0")["site"] = "desktop1"
    env.plan_dict["lanes"]["two"]["serves"] = ["desktop1"]          # pose-L0 runs on lane two alone, which leaves out AA
    assert "no lane runs arm pose-L0's cells of area AA" in refused(two=["AA"])
    env.plan_dict.update(passes=None, halves_alone=None)
    assert "not_areas needs passes" in refused(two=["BB"])


# next_cell's answers over whole rounds played (``played``) with plans that have no not_areas, recorded from the driver
# of e3abdca8 (the commit before not_areas) by this very test: (answers, the sha256 of their JSON). The test passes on
# that driver too: put its scripts/clean_round.py in place and run it.
BEFORE_NOT_AREAS = {
    "passes": (34, "761cd2c26794eb8e0ffa14fc21376d87ab890b84d12493c5e509ac3047e62446"),
    "passes, the money short": (14, "7453a2b6d62c8c8f97a60759ed08a6534112a659687ef7d3a562d1f2f37157c5"),
    "passes, the quiet time": (16, "492a06b3f3db451caaeadf8aabccc4e58562535623105068edb702c87180bff8"),
    "passes, an arm's site": (56, "e22ea22d057268ae5b656bab968872210d91094d7aa23a1f00ebd171c14b0b49"),
    "no passes, the money short": (24, "ddb1a9c0966c07ef7d08d0265a1cfb37ea66210b22679cecf7af9f6d0ab1cb75"),
}


def test_a_plan_without_not_areas_gets_from_next_cell_what_it_got_before_them(env):
    """Decision 42 adds a lane's not_areas; a plan without any gets exactly the answers it got before, at every step
    of whole rounds played by two lanes: with two passes (the money ample, short, in the quiet time, and an arm tied
    to a site) and without (the money short). The old costs are the test's own (``fixed_costs``)."""
    fixed_costs(env)
    base = json.loads(json.dumps(env.plan_dict))
    got = {}

    def play(name, plan, sched, seed, local=DAY):
        answers, _ = played(plan, sched, ["one", "two"], seed, local)
        got[name] = (len(answers), hashlib.sha256(json.dumps(answers).encode()).hexdigest())

    def again(**changes):
        env.plan_dict.clear()
        env.plan_dict.update(json.loads(json.dumps(base)), **changes)
    plan, sched = passes_plan(env)
    total = sum(c["high_usd"] for c in cr.cells_of(sched))
    play("passes", plan, sched, 1)
    play("passes, the money short", *passes_plan(env, limit=total * 0.55), 2)
    env.plan_dict["quiet_time"] = {"before_midnight_min": 70, "backends": ["claude"]}
    play("passes, the quiet time", *passes_plan(env, limit=total * 2), 3, local=dt.datetime(2026, 12, 20, 23, 30))
    again()
    next(a for a in env.plan_dict["arms"] if a["id"] == "pose-L0")["site"] = "desktop1"
    env.plan_dict["lanes"]["two"]["serves"] = ["desktop1"]
    play("passes, an arm's site", *passes_plan(env, limit=total * 0.8), 4)
    again()
    env.plan_dict["money"]["limit_usd"] = 40
    plan = cr.load_plan(env.write_plan())
    play("no passes, the money short", plan, cr.make_schedule(plan), 5)
    assert got == BEFORE_NOT_AREAS


def test_whichever_cells_the_lanes_do_not_run_the_blocks_start_in_the_schedule_s_order(env):
    """Decision 42 and the oracle arms' site, the order of block starts (the money rule needs it: when the money ends,
    no later block is in while an earlier one is out): whichever lanes leave out which area (none; one lane one area;
    each lane the other's; one lane both), and with the oracle arms tied to lane one's site (alone, and with lane two
    leaving out an area: the bonus group's blocks are then lane one's alone, as the closure blocks are desktop1's), over
    whole played rounds the first-pass blocks start in the schedule's order, every one of them with ample money, in
    increasing order when it runs short; no lane starts a cell it does not run; no cell starts twice, and with ample
    money every cell starts. The arm without a map is off here: on L1 it shares
    its runs' episode and repeat with the bonus arm, and the door passes over a block whose runs are all open on
    another lane without holding the later blocks, with or without not_areas (reports/W14_driver_lanes.md)."""
    fixed_costs(env)
    next(a for a in env.plan_dict["arms"] if a["id"] == "U-none")["on"] = False
    for out, tie in (({}, False), ({"two": ["AA"]}, False), ({"one": ["BB"], "two": ["AA"]}, False),
                     ({"two": ["AA", "BB"]}, False), ({}, True), ({"two": ["AA"]}, True)):
        passes_plan(env)                        # the bonus group's oracle arm is there to be tied
        lanes_leave_out(env, **out)
        tie_oracle_arms(env, tie)
        plan, sched = passes_plan(env, limit=1000)
        total, by_id = sum(c["high_usd"] for c in cr.cells_of(sched)), cr.cell_by_id(sched)
        first = [b["index"] for b in sched["blocks"] if b["pass"] == "astra"]
        for share in (2.0, 0.3):
            plan, sched = passes_plan(env, limit=total * share)
            for seed in range(4):
                _, rows = played(plan, sched, ["one", "two"], seed)
                starts = [r for r in rows if r["event"] == "start"]
                assert not [r["cell"] for r in starts if not cr.lane_serves(plan, r["lane"], by_id[r["cell"]])], out
                assert len({r["cell"] for r in starts}) == len(starts)
                order = first_pass_starts(plan, sched, rows)
                if share > 1:
                    assert order == first and len(starts) == len(by_id), (out, tie, seed, order)
                else:
                    assert order == sorted(order) and len(starts) < len(by_id), (out, tie, seed, order)


def test_a_lane_starts_a_block_with_a_cell_it_runs_when_the_block_s_first_cell_is_another_lane_s(env):
    """A first-pass block of which a lane runs some cells to do is started by one of them, not held: with the first
    arm of the fixture's first block tied to lane one's site, lane two starts that block with a cell of the other
    arm; with both arms tied, lane two waits at it (a "lane" wait) and starts nothing later."""
    next(a for a in env.plan_dict["arms"] if a["id"] == "U-none")["on"] = False
    plan, sched = passes_plan(env)
    tie_oracle_arms(env, False)
    env.plan_dict["lanes"]["one"]["serves"] = ["any", "s1"]
    arms = list(dict.fromkeys(c["id"].split("|")[1] for c in sched["blocks"][0]["cells"]))
    assert len(arms) == 2
    for k in (1, 2):                            # the block's first arm, then both, tied to lane one's site
        for a in env.plan_dict["arms"]:
            if a["id"] in arms[:k]:
                a["site"] = "s1"
        plan, sched = passes_plan(env)
        b0 = sched["blocks"][0]
        assert b0["cells"][0]["site"] == "s1" and b0["pass"] == "astra"
        waits = {}
        cell, _, _ = cr.next_cell(plan, sched, cr.State([]), "two", waits=waits)
        if k == 1:                              # the other arm's cells are still lane two's
            assert cell is not None and cell["block"] == b0["index"] and cell["site"] == "any", cell
            assert not waits
        else:                                   # the whole block is lane one's
            assert cell is None and [why for why, _ in waits.values() if why != "twin"] == ["lane"], (cell, waits)
            later = {c["id"] for c in cr.cells_of(sched) if c["pass"] != "astra" and cr.lane_serves(plan, "two", c)}
            assert later and {c for c, (why, _) in waits.items() if why == "twin"} == later     # each waits for its
                                                                                                # first half, named so


def test_two_lanes_one_of_which_leaves_out_an_area_run_every_cell_once_starting_the_blocks_in_order(env, monkeypatch):
    """Decision 42 with the stand-in runner: lane two leaves out area AA; lane one runs every area. Both lanes run at
    once until nothing is left: every cell counts once, lane two ran cells and none of AA, and the journal's first-pass
    block starts are the schedule's order. (The arm without a map is off, as in the test above.)"""
    monkeypatch.setenv("FAKE_SLEEP", "0.3")
    env.plan_dict["retry"]["idle_wait_s"] = 0.1
    next(a for a in env.plan_dict["arms"] if a["id"] == "U-none")["on"] = False
    lanes_leave_out(env, two=["AA"])
    plan, sched = passes_plan(env)
    path = env.write_plan()
    env.approve(path)
    args = lambda n: [sys.executable, "-B", str(DRIVER), "lane", str(path), "--lane", n, "--allow-model-calls"]
    one = subprocess.Popen(args("one"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    until = time.time() + 60
    while not cr.lane_running(plan, "one") and time.time() < until:   # lane two starts while lane one runs
        time.sleep(0.05)
    two = subprocess.Popen(args("two"), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    outs = [p.communicate(timeout=300)[0] for p in (one, two)]
    assert [one.returncode, two.returncode] == [0, 0], outs
    j = env.journal()
    by_id = cr.cell_by_id(sched)
    res = ends(j, "result")
    assert sorted(e["cell"] for e in res) == sorted(by_id) and len(res) == len(ends(j))
    starts = [r for r in j if r.get("event") == "start"]
    assert {by_id[r["cell"]]["area"] for r in starts if r["lane"] == "two"} == {"BB"}
    assert first_pass_starts(plan, sched, j) == [b["index"] for b in sched["blocks"] if b["pass"] == "astra"]


def test_a_lane_whose_machine_profile_names_a_simulator_site_runs_no_oracle_arm(real_plan, tmp_path):
    """framework/runner lease.py: "a labelled oracle row runs on this machine only (its relay serves the method
    here)". The gate refuses a plan in which a lane whose machine profile names a simulator site (sim_site) runs an
    oracle arm's cells, naming the arm and the lane. The real plan passes (its oracle arms are desktop1's, whose profile
    names none); with one oracle arm on every lane it is refused for every lane on the lab's or desktop2's profile (two
    lanes may share one profile: the lab's second lane reads the lab's); with every lane's profile local that plan
    passes."""
    ops = tmp_path / "cr" / "ops"               # ${CLEAN_ROUND}/ops of the real_plan fixture
    ops.mkdir(parents=True)
    site_of = {name: Path(lane["machine"]).name[len("machine_"):-len("_cr.json")]
               for name, lane in real_plan["lanes"].items()}          # the site whose profile the lane reads
    assert {Path(lane["machine"]) for lane in real_plan["lanes"].values()} == {
        ops / f"machine_{site}_cr.json" for site in site_of.values()}
    assert (site_of["desktop1"], site_of["lab"], site_of["desktop2"]) == ("desktop1", "lab", "desktop2")

    def profiles(remote):
        for name in sorted(set(site_of.values())):
            site = {"sim_site": f"{name}-site"} if name in remote else {"sim_site": None} if name == "desktop2" else {}
            (ops / f"machine_{name}_cr.json").write_text(json.dumps({"name": name, **site}))
    oracle = lambda plan: [p for p in cr.gate_problems(plan, None) if "oracle row" in p]
    profiles({"lab", "desktop2"})
    assert oracle(real_plan) == []
    any_lane = {**real_plan, "arms": [{k: v for k, v in a.items() if not (a["id"] == "ask-L4" and k == "site")}
                                      for a in real_plan["arms"]]}
    assert [p.split(" (setting")[0] for p in oracle(any_lane)] == [
        f"lane {name} runs arm ask-L4's cells" for name, site in site_of.items() if site in ("lab", "desktop2")]
    assert "a labelled oracle row runs on this machine only (its relay serves the method here)" in oracle(any_lane)[0]
    profiles(set())
    assert oracle(any_lane) == []


def test_a_lane_waits_at_a_block_of_an_area_it_leaves_out_while_a_lane_that_runs_it_lives_and_stops_13_else(
        env, monkeypatch):
    """Decision 42: lane two leaves out the area of the schedule's first block. Nothing has started: lane two has
    nothing to start, the block's start fits the money, so it waits for a lane that runs the area (a wait "lane",
    never the money, never closed). While lane one holds its lock lane two sleeps and says why at each look, and
    never ends with "nothing left" (its own blocks lie behind the held one); when no lane that runs the area is
    running it stops with 13, naming the block, the area and the lane. Once lane one has started the block, lane two
    starts the next one."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched = passes_plan(env)
    b0, b1 = sched["blocks"][:2]
    area = b0["cells"][0]["area"]
    assert b1["pass"] == "astra" and b1["cells"][0]["area"] != area
    lanes_leave_out(env, two=[area])
    plan, sched = passes_plan(env)
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    closed, blocked, waits = {}, {}, {}
    assert cr.next_cell(plan, sched, cr.State([]), "two", local=DAY, closed=closed, blocked=blocked,
                        waits=waits)[0] is None
    assert not closed and not blocked, (closed, blocked)
    assert [c for c, (kind, _) in waits.items() if kind != "twin"] == [b0["cells"][0]["id"]], waits
    later = {c["id"] for c in cr.cells_of(sched) if c["pass"] != "astra" and cr.lane_serves(plan, "two", c)}
    assert later and {c for c, (kind, _) in waits.items() if kind == "twin"} == later, waits    # the later halves it runs
    kind, why = waits[b0["cells"][0]["id"]]
    assert kind == "lane" and f"block {b0['index']} (area {area}, site any)" in why and "runs none of its" in why
    (env.state / "lanes").mkdir(parents=True, exist_ok=True)
    with open(env.state / "lanes" / "one.lock", "a") as one:
        fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)            # lane one runs
        with pytest.raises(Slept):
            lane_here(env, monkeypatch, plan, "two")
        fcntl.flock(one, fcntl.LOCK_UN)                            # lane one is down
    assert lane_here(env, monkeypatch, plan, "two") == 13
    rows = cr.read_journal(plan)
    stop = [r for r in rows if r.get("event") == "lane_stop"]
    assert [r["code"] for r in stop] == [13] and f"block {b0['index']} (area {area}, site any)" in stop[0]["why"], stop
    assert "runs only on lane one" in stop[0]["why"] and not [r for r in rows if r.get("event") == "start"]
    log = (env.state / "lanes" / "two.log").read_text()
    assert log.count("held for lane one: ") == 1 and "nothing left" not in log
    started = ran_rows([b0["cells"][0]], running=True, lane="one")      # lane one started the block
    cell, _, _ = cr.next_cell(plan, sched, cr.State(started), "two", local=DAY)
    assert cell is not None and cell["block"] == b1["index"], cell


def test_a_lane_left_with_later_halves_that_wait_for_other_lanes_says_so_and_stops_13_when_they_are_down(
        env, monkeypatch):
    """The open case of the lanes' review (19 Dec 2026). The oracle arm runs on a site that lanes one and three
    serve, and lane one leaves out area BB: trip AA's oracle cell is lane one's or lane three's, trip BB's is lane
    three's alone. Lane two has run every first-half cell it runs; both first halves still have their oracle
    cell to do, so every later half waits and lane two has nothing to start. While a lane that runs such a cell is
    running, lane two waits and says once whom it waits for (not at each look: this wait can last for days), naming
    too the cells whose lane is down; when none is running it stops with 13, naming a cell, the first-half cell it
    waits for and that cell's lanes. Until 19 Dec it slept without a line and without end. An open try counts by
    its own lane, whichever other lanes run its cell. A cell of lane two in its retry's wait keeps the lane to its
    own wait. Once a first half has finished, lane two starts its later half."""
    idle = env.plan_dict["retry"]["idle_wait_s"] = 0.123
    next(a for a in env.plan_dict["arms"] if a["id"] == "pose-L0")["site"] = "x"
    env.plan_dict["lanes"]["three"] = dict(env.plan_dict["lanes"]["one"])
    for name, serves in (("one", ["x"]), ("two", ["lab"]), ("three", ["x"])):
        env.plan_dict["lanes"][name]["serves"] = serves
    lanes_leave_out(env, one=["BB"])
    plan, sched = passes_plan(env)
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    astra, opus = part(sched, "main", "astra"), part(sched, "main", "opus")
    pose = {c["area"]: c for c in astra if c["condition"] == "pose-L0"}
    assert sorted(pose) == ["AA", "BB"] and not any(cr.lane_serves(plan, "two", c) for c in pose.values())
    assert [[n for n in plan["lanes"] if cr.lane_serves(plan, n, pose[a])] for a in ("AA", "BB")] == [["one", "three"],
                                                                                                    ["three"]]
    done = ([c for c in astra if c["condition"] != "pose-L0"]
            + [c for c in cr.cells_of(sched) if c["group"] == "bonus"])          # the bonus group is over
    for r in ran_rows(done):
        cr.append(plan, r)
    finished = cr.Count(plan, sched, cr.State(cr.read_journal(plan)), DAY).finished
    free = [c for c in opus if all(t in finished for t in sched["blocks"][c["block"]]["twins"])]
    assert [c["condition"] for c in free] == ["U-L0", "U-L0"]       # the second repeat's blocks hold no oracle cell:
    for r in ran_rows(free):                                        # their later halves ran too
        cr.append(plan, r)
    mine = [c for c in opus if cr.lane_serves(plan, "two", c) and c not in free]
    assert len(mine) == 4 and sorted(c["condition"] for c in mine if c["area"] == "AA") == ["U-L0", "U-none"]

    def look(rows=()):
        state = cr.State(cr.read_journal(plan) + list(rows))
        closed, blocked, waits = {}, {}, {}
        cell = cr.next_cell(plan, sched, state, "two", local=DAY, closed=closed, blocked=blocked, waits=waits)[0]
        return state, cell, closed, blocked, waits

    state, cell, closed, blocked, waits = look()
    assert cell is None and not closed and not blocked
    assert waits == {c["id"]: ("twin", "its astra half is not finished") for c in mine}, waits
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    ids = [c["id"] for c in mine]
    aa, bb = [next(c["id"] for c in mine if c["area"] == a) for a in ("AA", "BB")]
    # what the rule answers, lane by lane (a lane runs while its lock is held)
    (env.state / "lanes").mkdir(parents=True, exist_ok=True)
    with open(env.state / "lanes" / "one.lock", "a") as one, open(env.state / "lanes" / "three.lock", "a") as three:
        fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
        fcntl.flock(three, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cr.twin_stop(plan, sched, state, "two", waits, ids) == (
            "wait", f"held for lane one or three: 4 cells of this lane wait for their astra half, whose cells still to "
                    f"run are that lane's (the first: {aa} for {pose['AA']['id']})")
        fcntl.flock(three, fcntl.LOCK_UN)                           # lane three is down
        kind, text = cr.twin_stop(plan, sched, state, "two", waits, ids)
        assert kind == "wait" and text == (
            f"held for lane one: 2 cells of this lane wait for their astra half, whose cells still to run are that "
            f"lane's (the first: {aa} for {pose['AA']['id']}); 2 more wait for lane three, which is not running (the "
            f"first: {bb} for {pose['BB']['id']})")
        # anything else the lane waits for keeps it to that wait's own rule: no word here
        assert cr.twin_stop(plan, sched, state, "two", waits, ids + ["another cell"]) is None
        assert cr.twin_stop(plan, sched, state, "two", waits, []) is None
        assert cr.twin_stop(plan, sched, state, "two", {**waits, aa: ("quiet", "the quiet time")}, ids) is None
        # the lane itself: a line when it changes, never one per look. Lane three comes up after the third look and
        # goes down again after the fifth: seven looks, three lines
        looks, real = [], time.sleep

        def sleep(seconds):
            if seconds != idle:
                return real(seconds)
            looks.append(seconds)
            if len(looks) == 3:
                fcntl.flock(three, fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif len(looks) == 5:
                fcntl.flock(three, fcntl.LOCK_UN)
            elif len(looks) == 7:
                raise Slept(seconds)

        monkeypatch.setattr(cr.time, "sleep", sleep)
        with pytest.raises(Slept):
            cr.run_lane(plan, "two")
        log = (env.state / "lanes" / "two.log").read_text()
        said = [line.split("held for lane ", 1)[1].split(":")[0] for line in log.splitlines() if "held for lane " in line]
        assert len(looks) == 7 and said == ["one", "one or three", "one"], log
        assert log.count("held for lane one: 2 cells of this lane wait") == 2, log
        assert log.count("2 more wait for lane three, which is not running") == 2 and "nothing left" not in log
        # an open try counts by its own lane: lane three's try of BB's oracle cell is open, lane three is down
        open_bb = ran_rows([pose["BB"]], running=True, lane="three")
        state_open = look(open_bb)[0]
        assert cr.twin_stop(plan, sched, state_open, "two", waits, ids)[1].endswith(
            f"2 more wait for lane three, which is not running (the first: {bb} for {pose['BB']['id']})")
        # and lane three's open try of AA's oracle cell holds AA too, though lane one, which runs that cell, runs:
        # no lane takes a cell over while its try is open
        kind, text = cr.twin_stop(plan, sched, look(ran_rows([pose["AA"]], running=True, lane="three"))[0], "two",
                                  waits, ids)
        assert kind == 13 and f"{aa} waits for {pose['AA']['id']} (running), which runs only on lane three " in text
        fcntl.flock(one, fcntl.LOCK_UN)                             # lane one is down too
    stop = cr.twin_stop(plan, sched, state, "two", waits, ids)
    assert stop == (13, f"4 cells of this lane wait for their astra half and nothing else is left for it: {aa} waits "
                        f"for {pose['AA']['id']} (todo), which runs only on lane one or three (site x, area AA), and none of "
                        "them is running: start it again (its parked cells: rerun-parked --from-lane), then this lane")
    assert cr.twin_stop(plan, sched, state_open, "two", waits, ids)[0] == 13
    assert lane_here(env, monkeypatch, plan, "two") == 13
    rows = cr.read_journal(plan)
    stops = [r for r in rows if r.get("event") == "lane_stop"]
    assert [r["code"] for r in stops] == [13] and stops[0]["why"] == stop[1], stops
    assert not [r for r in rows if r.get("event") == "start" and r["lane"] == "two" and r["cell"] in ids]
    # a first half that has finished frees its later half for lane two
    freed = ran_rows([pose["AA"]], lane="one")
    state, cell, closed, blocked, waits = look(freed)
    assert cell is not None and cell["id"] in ids and cell["area"] == "AA", cell
    # a cell of lane two in its retry's wait keeps the lane to its own wait, whatever the other lanes do: AA's later
    # half ran, one of its cells failed and waits for its next try; BB's cells wait for lane three, which is down
    x, y = [c for c in mine if c["area"] == "AA"]
    t = cr.now()
    for r in freed + ran_rows([y]) + [
            {"event": "start", "attempt": f"{x['id']}#1", "cell": x["id"], "lane": "two", "t": t, "reserve_usd": 6.5,
             "episode": x["episode"], "repeat": x["repeat"]},
            {"event": "end", "attempt": f"{x['id']}#1", "cell": x["id"], "lane": "two", "t": t, "kind": "technical",
             "status": "FAILED", "charged_usd": 0.0, "folder": None, "not_before": time.time() + 3600}]:
        cr.append(plan, r)
    state, cell, closed, blocked, waits = look()
    assert cell is None and sorted(waits) == sorted(c["id"] for c in mine if c["area"] == "BB")
    assert cr.cell_state(x, state, plan)[0] == "waiting"
    assert cr.twin_stop(plan, sched, state, "two", waits, sorted(waits))[0] == 13      # those two alone would stop it
    with pytest.raises(Slept):
        lane_here(env, monkeypatch, plan, "two")
    assert [r["code"] for r in cr.read_journal(plan) if r.get("event") == "lane_stop"] == [13]      # the one before


def later_halves_wait(env, limit=None, leave=(), bonus_cut=False):
    """Two lanes, the oracle arm on a site lane one alone serves. Lane two has run every first-half cell it runs and
    the later halves that were free: what is left for it waits for the first halves' oracle cells, lane one's.
    ``leave``: areas whose oracle cell ran too. ``bonus_cut``: the bonus group never starts (it would start only
    with more money left than the plan has: its cells are closed) where else it has run. (plan, sched, the
    journal's rows not yet written, a free later-half cell not yet run, the oracle cells by area, the later
    halves' cells by area)."""
    next(a for a in env.plan_dict["arms"] if a["id"] == "pose-L0")["site"] = "x"
    for name, serves in (("one", ["any", "x"]), ("two", ["any"])):
        env.plan_dict["lanes"][name]["serves"] = serves
    plan, sched = passes_plan(env, limit=limit, **({"start_if_left_usd": 10 ** 6} if bonus_cut else {}))
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    astra, opus = part(sched, "main", "astra"), part(sched, "main", "opus")
    pose = {c["area"]: c for c in astra if c["condition"] == "pose-L0"}
    assert sorted(pose) == ["AA", "BB"] and not any(cr.lane_serves(plan, "two", c) for c in pose.values())
    done = ([c for c in astra if c["condition"] != "pose-L0" or c["area"] in leave]
            + [c for c in cr.cells_of(sched) if c["group"] == "bonus" and not bonus_cut])
    rows = ran_rows(done)
    finished = cr.Count(plan, sched, cr.State(rows), DAY).finished
    free = [c for c in opus if all(t in finished for t in sched["blocks"][c["block"]]["twins"])]
    left = {a: [c for c in opus if c["area"] == a and c not in free and cr.lane_serves(plan, "two", c)] for a in pose}
    return plan, sched, rows + ran_rows(free[:-1]), free[-1], pose, left


def test_a_lane_left_with_later_halves_stops_4_not_13_when_their_first_halves_no_longer_fit_the_money(
        env, monkeypatch):
    """Reviewer K's finding (19 Dec 2026). What is left for lane two waits for lane one's oracle cells, owed cells to
    do, and runs that cost more than their guesses have used the money up: no oracle cell's start fits. Lane one
    stops with 4, the money holds its cells. Lane two stopped with 13, "start lane one again", which would not
    help: no lane starts those cells. It stops with 4 too, whether lane one runs or not. It waits, and says so,
    while a try is open whose own lane runs (its end can free money) and while a parked cell holds money (the
    coordinator's line frees it), as the money rule has it for a lane's own cells; and 13 stays the answer where a
    lane that is down would help a first half. A try open of a lane that is down ends only when that lane starts
    again: with nothing else that can free money the lane stops with 13 and names that lane and the try (reviewer
    L, 20 Dec 2026: it waited there without end)."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched, rows, z, pose, left = later_halves_wait(env, limit=1000)
    spent = cr.Count(plan, sched, cr.State(rows), DAY).spent
    rows = (rows + ran_rows([z], running=True, lane="one")                       # one try is open, on lane one
            + [{"event": "charge", "usd": round(1000 - spent - 6.5 - 5.0, 4), "t": cr.now(), "why": "runs above guesses"}])
    for r in rows:
        cr.append(plan, r)
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    aa, bb = left["AA"][0]["id"], left["BB"][0]["id"]
    mine = [c["id"] for a in ("AA", "BB") for c in left[a]]
    assert len(mine) == 4

    def look(extra=()):
        state = cr.State(cr.read_journal(plan) + list(extra))
        closed, blocked, waits = {}, {}, {}
        assert cr.next_cell(plan, sched, state, "two", local=DAY, closed=closed, blocked=blocked, waits=waits)[0] is None
        assert not closed and not blocked
        return state, waits

    state, waits = look()
    count = cr.Count(plan, sched, state, DAY)
    assert all(c["id"] in count.owed and count.check(c) is not None for c in pose.values())     # owed, and none fits
    assert waits == {c: ("twin", "its astra half is not finished") for c in mine}
    money = ("money", "4 cells of this lane wait for their astra half and nothing else is left for it; each such half "
                      f"has an owed cell whose start no longer fits the money (the first: {aa} waits for "
                      f"{pose['AA']['id']})")
    assert cr.twin_stop(plan, sched, state, "two", waits, mine) == money        # lane one is down: no 13 from here
    # a try is open and its lane runs: the lane waits and says so once
    with lane_up(env, "one"):
        with pytest.raises(Slept):
            lane_here(env, monkeypatch, plan, "two")
    log = (env.state / "lanes" / "two.log").read_text()
    assert log.count("held by the money: 4 cells of this lane wait for their astra half") == 1, log
    assert not [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    # its lane is down: the try ends only when lane one starts again, and nothing else can free money: 13
    assert [s["lane"] for s in state.open_tries()] == ["one"] and not cr.lane_running(plan, "one")
    assert lane_here(env, monkeypatch, plan, "two") == 13
    (dead,) = [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    assert dead["why"] == (f"nothing runs and nothing fits ({money[1]}); 1 try is open of lane one, which is not "
                           f"running (the first: {z['id']}#1): such a try ends only when its lane is started again, "
                           "and its end can free money: start it again (its parked cells: rerun-parked --from-lane), "
                           "then this lane")
    # the try ends at its reservation: nothing runs, nothing fits, nothing can free money: 4, lane one down or up
    cr.append(plan, {"event": "end", "attempt": f"{z['id']}#1", "cell": z["id"], "lane": "one", "t": cr.now(),
                     "kind": "result", "status": "COMPLETED", "charged_usd": 6.5, "folder": None})
    state, waits = look()
    assert not state.open_tries() and cr.twin_stop(plan, sched, state, "two", waits, mine) == money
    assert lane_here(env, monkeypatch, plan, "two") == 4
    (env.state / "lanes").mkdir(parents=True, exist_ok=True)
    with open(env.state / "lanes" / "one.lock", "a") as one:
        fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
        assert cr.twin_stop(plan, sched, state, "two", waits, mine) == money
        assert lane_here(env, monkeypatch, plan, "two") == 4
        # a first half with an open try goes on while that try's lane runs; the other is held by the money
        open_aa = ran_rows([pose["AA"]], running=True, lane="one")
        assert cr.twin_stop(plan, sched, look(open_aa)[0], "two", waits, mine) == (
            "wait", f"held for lane one: 2 cells of this lane wait for their astra half, whose cells still to run are "
                    f"that lane's (the first: {aa} for {pose['AA']['id']}); 2 more wait for an owed cell whose start "
                    f"no longer fits the money (the first: {bb} for {pose['BB']['id']})")
        fcntl.flock(one, fcntl.LOCK_UN)
    kind, text = cr.twin_stop(plan, sched, look(open_aa)[0], "two", waits, mine)      # that try's lane is down:
    assert kind == 13 and f"{aa} waits for {pose['AA']['id']} (running), which runs only on lane one " in text   # 13
    assert text.startswith("4 cells of this lane wait for their astra half and nothing else is left for it (2 of "
                           f"them for an owed cell whose start no longer fits the money): {aa} waits for ")
    assert lane_here(env, monkeypatch, plan, "one") == 4
    stops = [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    assert [(r["lane"], r["code"]) for r in stops] == [("two", 13), ("two", 4), ("two", 4), ("one", 4)], stops
    assert stops[1]["why"] == f"money limit: nothing runs and nothing fits ({money[1]})" == stops[2]["why"]
    assert not [r for r in cr.read_journal(plan) if r.get("event") == "start" and r["cell"] in mine]
    # a parked cell holds money until the coordinator's line: the lane waits, naming it and the two commands
    for r in failed_rows(pose["AA"], 1, "PROVIDER_FAILED"):
        cr.append(plan, dict(r, lane="one"))
    state = cr.State(cr.read_journal(plan))
    assert cr.cell_state(pose["AA"], state, plan)[0] == "parked"
    with pytest.raises(Slept):
        lane_here(env, monkeypatch, plan, "two")
    last = (env.state / "lanes" / "two.log").read_text().strip().splitlines()[-1]
    assert f"held by the money: parked {pose['AA']['id']} (try " in last and "rerun-parked --lane one" in last, last
    assert len([r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]) == 4


def test_a_lane_says_whom_it_waits_for_again_after_it_ran_a_cell_or_waited_for_something_else(env, monkeypatch):
    """The line of a lane that waits for other lanes is said when it changes, not at each look. The same line is
    said again once the lane left that wait in between: another wait was in force at a look, or it ran a cell
    (reviewer K, 19 Dec 2026: the line it had said was never forgotten). The rule's answers are given here, so that
    the line stays the same: None stands for another wait in force."""
    idle = env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched, rows, z, pose, left = later_halves_wait(env)
    for r in rows + ran_rows([z]):
        cr.append(plan, r)
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    answers = [("wait", "held for lane one: the same line"), ("wait", "held for lane one: the same line"), None]
    asked = []

    def twin_stop(*a, **k):
        asked.append(len(asked))
        return answers[len(asked) - 1] if len(asked) <= len(answers) else answers[0]

    monkeypatch.setattr(cr, "twin_stop", twin_stop)
    looks, real = [], time.sleep

    def sleep(seconds):
        if seconds != idle:
            return real(seconds)
        looks.append(seconds)
        if len(looks) == 4:                     # AA's first half finishes: lane two runs AA's later half
            for r in ran_rows([pose["AA"]], lane="one"):
                with cr.locked(plan):
                    cr.append(plan, r)
        elif len(looks) == 5:
            raise Slept(seconds)

    monkeypatch.setattr(cr.time, "sleep", sleep)
    (env.state / "lanes").mkdir(parents=True, exist_ok=True)
    with open(env.state / "lanes" / "one.lock", "a") as one:
        fcntl.flock(one, fcntl.LOCK_EX | fcntl.LOCK_NB)
        with pytest.raises(Slept):
            cr.run_lane(plan, "two")
    log = (env.state / "lanes" / "two.log").read_text()
    ran = [r["cell"] for r in cr.read_journal(plan) if r.get("event") == "end" and r["lane"] == "two"
           and r["cell"] in [c["id"] for c in left["AA"]]]
    # looks 1 and 2: said once; look 3: another wait; look 4: said again; then two cells run; look 5: said again
    assert len(looks) == 5 and len(asked) == 5 and sorted(ran) == sorted(c["id"] for c in left["AA"]), (looks, asked)
    assert log.count("held for lane one: the same line") == 3, log


@pytest.mark.parametrize("bonus_cut", [False, True])
def test_a_lane_that_ends_says_which_of_its_cells_wait_for_a_parked_first_half(env, monkeypatch, bonus_cut):
    """A lane whose only cells left are later halves whose first half has a parked cell ends (exit 0): the parked
    cell waits for the coordinator's line and for rerun-parked, a person's commands. Its last line said "nothing left
    for this lane" and no more, though those cells run once the first half has finished (reviewer K, 19 Dec 2026):
    it names how many wait and what to do. Cells that are closed (``bonus_cut``: a group that never starts) are not
    among them: they never run."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched, rows, z, pose, left = later_halves_wait(env, leave=("BB",), bonus_cut=bonus_cut)
    for r in rows + ran_rows([z]) + [dict(r, lane="one") for r in failed_rows(pose["AA"], 1, "PROVIDER_FAILED")]:
        cr.append(plan, r)
    state = cr.State(cr.read_journal(plan))
    assert cr.cell_state(pose["AA"], state, plan)[0] == "parked" and not left["BB"] and len(left["AA"]) == 2
    waits, closed = {}, {}
    assert cr.next_cell(plan, sched, state, "two", local=DAY, waits=waits, closed=closed)[0] is None
    bonus = [c["id"] for c in cr.cells_of(sched) if c["group"] == "bonus"]
    assert sorted(closed) == (sorted(bonus) if bonus_cut else []) and len(bonus) == 4
    assert all(cr.cell_state(cr.cell_by_id(sched)[c], state, plan)[0] == "todo" for c in closed)
    assert {c: why for c, (why, _) in waits.items() if cr.lane_serves(plan, "two", cr.cell_by_id(sched)[c])} == {
        c["id"]: "parked" for c in left["AA"]}
    assert lane_here(env, monkeypatch, plan, "two") == 0
    last = (env.state / "lanes" / "two.log").read_text().strip().splitlines()[-1]
    assert last.endswith("nothing left for this lane (2 cells wait for a first half that has a parked cell: after "
                         "rerun-parked, start this lane again)"), last
    # lane one, whose cell is parked, names it as before, and its three cells of that trip's later half
    assert lane_here(env, monkeypatch, plan, "one") == 0
    last = (env.state / "lanes" / "one.log").read_text().strip().splitlines()[-1]
    assert last.endswith("nothing left for this lane (1 cells parked: status names them; rerun-parked after the "
                         "coordinator's line; 3 cells wait for a first half that has a parked cell: after "
                         "rerun-parked, start this lane again)"), last


@pytest.mark.parametrize("by", ["site", "area"])
def test_a_lane_stops_4_not_13_nor_waits_when_another_lane_s_owed_cell_no_longer_fits(env, monkeypatch, by):
    """The money rule, 8, its two open points: an owed cell that only another lane runs keeps a lane waiting (or
    stops it with 13) only while its start fits the money; when it does not fit, the money holds it as it holds the
    lane's own, and the lane stops with 4, whether that other lane runs or not. So two lanes that each wait for the
    other's owed cell both end (4). Each lane here owes one cell of main's Opus half that only it runs (by an arm's
    site, or by not_areas) and nothing fits: e3abdca8's driver kept both waiting, or stopped one with 13."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    if by == "site":
        next(a for a in env.plan_dict["arms"] if a["id"] == "U-L0")["site"] = "lab"
        next(a for a in env.plan_dict["arms"] if a["id"] == "pose-L0")["site"] = "desktop1"
        env.plan_dict["lanes"]["one"]["serves"] = ["lab"]
        env.plan_dict["lanes"]["two"]["serves"] = ["desktop1"]
    else:
        lanes_leave_out(env, one=["BB"], two=["AA"])
    plan, sched = passes_plan(env)
    opus = part(sched, "main", "opus")
    only = {n: next(c for c in opus if [m for m in ("one", "two") if cr.lane_serves(plan, m, c)] == [n])
            for n in ("one", "two")}
    rows = ran_rows(part(sched, "main", "astra")) + ran_rows([c for c in opus if c not in only.values()])
    spent = cr.Count(plan, sched, cr.State(rows), DAY).spent
    plan, sched = passes_plan(env, limit=spent + 6.5 - 0.01)       # no owed cell fits: each needs its reservation
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    for r in rows:
        cr.append(plan, r)
    count = cr.Count(plan, sched, cr.State(cr.read_journal(plan)), DAY)
    assert all(c["id"] in count.owed and count.check(c) for c in only.values())
    (env.state / "lanes").mkdir(parents=True, exist_ok=True)
    for lane, other in (("one", "two"), ("two", "one")):
        with open(env.state / "lanes" / f"{other}.lock", "a") as fh:
            fcntl.flock(fh, fcntl.LOCK_EX | fcntl.LOCK_NB)         # the other lane runs (and waits for this one's)
            assert lane_here(env, monkeypatch, plan, lane) == 4
            fcntl.flock(fh, fcntl.LOCK_UN)
        assert lane_here(env, monkeypatch, plan, lane) == 4         # the other lane is down: still 4, never 13
    stops = [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    assert [r["code"] for r in stops] == [4] * 4 and all("money limit" in r["why"] for r in stops)


def test_rerun_parked_never_runs_a_parked_cell_on_a_lane_that_leaves_out_its_area(env):
    """Decision 42: lane one's parked cell of area AA is not re-run on lane two, which leaves out AA, even on the
    coordinator's word (--from-lane); the log says why, and the cell stays parked; lane one re-runs it."""
    lanes_leave_out(env, two=["AA"])
    passes_plan(env)
    next(m for m in env.plan_dict["models"] if m["key"] == "astra")["available_until"] = "2099-12-31"   # no date here
    path = env.write_plan()
    env.approve(path)
    plan = cr.load_plan(path)
    cell = next(c for c in cr.cells_of(cr.schedule_of(plan)) if c["area"] == "AA" and c["pass"] == "astra")
    park(plan, cell)
    args = [sys.executable, "-B", str(DRIVER), "rerun-parked", str(path), "--lane", "two", "--from-lane", "one",
            "--allow-model-calls"]
    r = subprocess.run(args, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0 and env.n_calls() == 0, r.stdout + r.stderr
    assert f"parked {cell['id']}: lane two does not run it (its site any, its area AA" in r.stdout, r.stdout
    assert cr.cell_state(cell, cr.State(cr.read_journal(plan)), plan)[0] == "parked"
    assert env.rerun_parked(path, "one").returncode == 0 and env.n_calls() == 1
    assert [x["lane"] for x in env.journal() if x.get("event") == "start" and x["cell"] == cell["id"]] == ["one", "one"]


# ----- a GPU other work uses (decision 44, 19 Dec 2026) --------------------------------------------------------------
CARD = "NVIDIA RTX 5000 Ada Generation, 570.195.03, 32760 MiB, {} MiB"
REFUSAL = "isaac-python-cr: node {}: GPU memory in use by other work: {} MiB (limit 2048): nothing started"


def gpu_plan(env, limit=2048, arms=("U-L0",), **lanes):
    """The fixture's plan with decision 44's limit (None: without it), only these arms on, each once, and these keys
    of the lanes (lane: {key: value}); (the plan, its approved path)."""
    for a in env.plan_dict["arms"]:
        a["on"], a["repeats"] = a["id"] in arms, 1
    env.plan_dict["watch"].pop("gpu_used_mib_max", None)
    if limit is not None:
        env.plan_dict["watch"]["gpu_used_mib_max"] = limit
    for name, keys in lanes.items():
        env.plan_dict["lanes"][name].update(keys)
    path = env.write_plan()
    env.approve(path)
    return cr.load_plan(path), path


def launches(env, keys=False):
    """[call, MAPNAV_SIM_EXCLUDE] of each launch of the stand-in runner, in order (FAKE_ENV_LOG); with ``keys`` also
    the run's key (episode|setting|model|rN)."""
    f = env.tmp / "env_log.jsonl"
    rows = [json.loads(x) for x in f.read_text().split("\n") if x.strip()] if f.exists() else []
    return rows if keys else [r[:2] for r in rows]


def busy_rows(rows, attempt=None):
    return [(r["lane"], r["nodes"], r["node"], r["used_mib"], r["source"]) for r in rows
            if r.get("event") == "busy_node" and attempt in (None, r["attempt"])]


def test_the_plan_s_gpu_keys_are_a_positive_limit_a_list_s_name_and_true_or_false(env):
    """Decision 44: watch.gpu_used_mib_max is a positive number of MiB; a lane's nodes names its list of busy nodes
    (letters, digits, _ and -), its local_gpu is true or false, and neither goes without the limit."""
    def refused(limit=2048, **keys):
        for k in ("nodes", "local_gpu"):
            env.plan_dict["lanes"]["one"].pop(k, None)
        env.plan_dict["lanes"]["one"].update(keys)
        env.plan_dict["watch"].pop("gpu_used_mib_max", None)
        if limit is not None:
            env.plan_dict["watch"]["gpu_used_mib_max"] = limit
        with pytest.raises(cr.Refused) as e:
            cr.load_plan(env.write_plan())
        return str(e.value)
    for bad in (0, -5, True, "2048", math.inf, math.nan):
        assert "watch.gpu_used_mib_max is a positive number of MiB" in refused(bad), bad
    for bad in ("lab x", "", "lab/2", "läb", 7, None):
        assert "nodes is a name of letters, digits, _ and -" in refused(nodes=bad), bad
    for bad in ("yes", 1, None):
        assert "local_gpu is true or false" in refused(local_gpu=bad), bad
    assert "nodes and local_gpu need watch.gpu_used_mib_max" in refused(None, nodes="lab")
    assert "nodes and local_gpu need watch.gpu_used_mib_max" in refused(None, local_gpu=True)
    env.plan_dict["lanes"]["one"].update(nodes="lab_2-x", local_gpu=False)
    env.plan_dict["watch"]["gpu_used_mib_max"] = 2048
    plan = cr.load_plan(env.write_plan())
    assert plan["watch"]["gpu_used_mib_max"] == 2048 and plan["lanes"]["one"]["nodes"] == "lab_2-x"


def test_gpu_in_use_is_the_most_mib_in_use_on_the_job_s_gpus_and_nothing_when_one_is_not_read():
    """Decision 44: report.json's sim.site.job.gpus, "NAME, DRIVER, TOTAL MiB, USED MiB" a GPU, as the site's host
    lists them: the most MiB in use over them; None when the report names no GPU or a text's last field is not a whole
    number of MiB (a CPU server's word, nvidia-smi's failure, another unit)."""
    job = lambda *g: {"status": "COMPLETED", "sim": {"site": {"name": "lab", "job": {"slurm_node": "nd-x1-002",
                                                                                      "gpus": list(g)}}}}
    assert cr.gpu_in_use(job(CARD.format(5321))) == 5321
    assert cr.gpu_in_use(job(CARD.format(35))) == 35                    # a free card
    assert cr.gpu_in_use(job(CARD.format(362), CARD.format(4096), CARD.format(40))) == 4096
    for bad in (job(), job("not asked (a CPU server)"), job(CARD.format(40), CARD.format("12.5")),
                job(CARD.format(40), CARD.format(40).replace("40 MiB", "40 GiB")), job(CARD.format("40 ")),
                job(CARD.format(40), 40), job(CARD.format("-40")),
                {"sim": {"site": {"job": {"gpus": "nvidia-smi failed: no devices were found"}}}},
                {"sim": {"site": "lab"}}, {"status": "SIM_BUSY"}, None):
        assert cr.gpu_in_use(bad) is None, bad


@pytest.mark.parametrize("limit", [2048, None])
def test_a_run_whose_job_s_gpu_other_work_used_is_void_its_node_left_out_and_its_lane_goes_on(env, monkeypatch,
                                                                                               limit):
    """Decision 44, the lab's case: a run whose job saw more than the limit in use on its GPU (5000 MiB, then 2049 of
    two GPUs) is void (gpu_in_use), kept, charged and tried again, and its lane goes on (it counts toward
    bad_in_a_row only); its node goes on the lane's list once, with one journal row, and every later launch leaves
    it out, added to the value the lane's env already has; a run at the limit counts; status shows the list. Without
    the limit (and so without nodes) nothing of it happens."""
    monkeypatch.setenv("FAKE_ENV_LOG", str(env.tmp / "env_log.jsonl"))
    monkeypatch.setenv("FAKE_GPU", json.dumps([["nd-x1-002", 5000], ["nd-x1-002", 40, 2049], ["nd-x1-003", 2048],
                                               ["nd-x1-004", 362]]))
    keys = {"env": {"MAPNAV_SIM_EXCLUDE": "nd-x1-009"}, **({"nodes": "lab"} if limit else {})}
    plan, path = gpu_plan(env, limit, one=keys)
    r = env.lane(path)
    assert r.returncode == 0, r.stdout + r.stderr
    j = env.journal()
    void, res = ends(j, "void"), ends(j, "result")
    assert len(res) == 4 == len({e["cell"] for e in res}) and not [x for x in j if x.get("event") == "lane_stop"]
    if limit is None:
        assert not void and not busy_rows(j) and not (env.state / "lanes" / "busy_nodes_lab.txt").exists()
        assert [x for _, x in launches(env)] == ["nd-x1-009"] * 4
        return
    assert [e["watch"]["void_codes"] for e in void] == [["gpu_in_use"]] * 2
    assert [e["watch"]["stop"] for e in void] == [False, False] and all(e["charged_usd"] > 0 for e in void)
    assert void[0]["watch"]["void"] == ["its GPU had 5000 MiB in use by other work when its simulator's job started, "
                                        "more than the limit of 2048 MiB (node nd-x1-002)"]
    assert (env.state / "lanes" / "busy_nodes_lab.txt").read_text() == "nd-x1-002\n"
    assert busy_rows(j, void[0]["attempt"]) == [("one", "lab", "nd-x1-002", 5000, "report")] and len(busy_rows(j)) == 1
    assert launches(env) == [[1, "nd-x1-009"]] + [[n, "nd-x1-009,nd-x1-002"] for n in range(2, 7)]
    st = subprocess.run([sys.executable, "-B", str(DRIVER), "status", str(path)], capture_output=True, text=True,
                        timeout=120)
    assert json.loads(st.stdout)["busy_nodes"] == {"lab": ["nd-x1-002"]}


def test_a_busy_node_is_listed_from_the_wrapper_s_one_log_line_or_the_run_s_job_and_nothing_else(env):
    """Decision 44, as the lead corrected it on 19 Dec (his test at 19:12): a start the lab's wrapper refuses is a
    busy try whose report names no job; its folder's evaluation/harness/server_0001.log holds the wrapper's line. The
    node of that line, matched whole, goes on the list once (used_mib its number, null for "unreadable"; source
    "refusal"); a log without the line, a malformed node, more on the line, desktop2's form without a node, no log, a
    try that is not busy, or a lane without nodes lists nothing. A run's report lists its job's node when more than
    the limit was in use (source "report"), never a node name that is not one."""
    plan, _ = gpu_plan(env, one={"nodes": "lab"})
    cell = cr.cells_of(cr.schedule_of(plan))[0]
    n = []

    def listed(log, kind="busy", lane="one", report=None):
        n.append(1)
        d = env.tmp / f"try{len(n)}"
        (d / "evaluation" / "harness").mkdir(parents=True)
        (d / "report.json").write_text(json.dumps(report or {"status": "SIM_BUSY"}))
        if log is not None:
            (d / "evaluation" / "harness" / "server_0001.log").write_text(log)
        end = {"attempt": f"{cell['id']}#{len(n)}", "kind": kind}
        with cr.locked(plan):
            cr.note_busy_node(plan, lane, end, d)
        return busy_rows(cr.read_journal(plan), end["attempt"])
    other = "server: the stage is loading\nserver: a line of its own\n"
    assert listed(other + REFUSAL.format("nd-x3-005", 36) + "\n" + other) == [("one", "lab", "nd-x3-005", 36,
                                                                                "refusal")]
    assert listed(REFUSAL.format("nd-x3-006", "unreadable")) == [("one", "lab", "nd-x3-006", None, "refusal")]
    assert listed(REFUSAL.format("nd-x3-005", 900) + "\n") == []                 # on the list already
    for log in (other, None, REFUSAL.format("nd x3!", 36), REFUSAL.format("-ws", 36),
                REFUSAL.format("nd-x3-007", 36) + " (again)", "note: " + REFUSAL.format("nd-x3-007", 36),
                REFUSAL.format("nd-x3-007", "36.5"), REFUSAL.format("nd-x3-007", 36).replace("(limit 2048)", "(limit)"),
                "isaac-python-cr: desktop2: GPU memory in use by other work: 500 MiB (limit 2048): nothing started"):
        assert listed(log) == [], log
    assert listed(REFUSAL.format("nd-x3-007", 36), kind="technical") == []
    assert listed(REFUSAL.format("nd-x3-007", 36), lane="two") == []
    job = lambda node, used: {"status": "COMPLETED", "sim": {"site": {"job": {"slurm_node": node,
                                                                              "gpus": [CARD.format(used)]}}}}
    for node, used in (("nd x1!", 5000), ("-ws", 5000), ("nd-x1-002", 2048), (None, 5000)):
        assert listed(None, "void", report=job(node, used)) == [], node
    assert listed(None, "void", report=job("nd-x1-002", 2049)) == [("one", "lab", "nd-x1-002", 2049, "report")]
    assert cr.busy_nodes(plan, "lab") == ["nd-x1-002", "nd-x3-005", "nd-x3-006"]
    assert (env.state / "lanes" / "busy_nodes_lab.txt").read_text() == "nd-x3-005\nnd-x3-006\nnd-x1-002\n"


def test_after_a_start_the_site_s_wrapper_refused_the_next_launch_leaves_the_refused_node_out(env, monkeypatch):
    """Decision 44, the correction's point: without the list a lane that drew a busy node would be refused on it
    again and again. The first try is refused (busy; the wrapper's line in its log): its node is listed, and the next
    launch, the same cell again, and every later one leave it out."""
    monkeypatch.setenv("FAKE_ENV_LOG", str(env.tmp / "env_log.jsonl"))
    monkeypatch.setenv("FAKE_SERVER_LOG", "server: starting\n" + REFUSAL.format("nd-x3-005", 36) + "\n")
    plan, path = gpu_plan(env, one={"nodes": "lab"})
    first = cr.next_cell(plan, cr.schedule_of(plan), cr.State([]), "one", local=DAY)[0]
    env.scenario({f"{first['episode']}|{first['setting']}|{first['model']}|r{first['repeat']}": ["busy", "ok"]})
    r = env.lane(path)
    assert r.returncode == 0, r.stdout + r.stderr
    j = env.journal()
    assert [(e["cell"], e["status"]) for e in ends(j, "busy")] == [(first["id"], "SIM_BUSY")]
    assert len(ends(j, "result")) == 4 and busy_rows(j) == [("one", "lab", "nd-x3-005", 36, "refusal")]
    assert launches(env) == [[1, None]] + [[n, "nd-x3-005"] for n in range(2, 6)]


def test_two_lanes_with_the_same_nodes_share_one_list_and_run_side_by_side(env, monkeypatch):
    """Decision 44 (B6): lanes one and two have the same nodes, the same machine profile and the same results folder.
    Lane one alone lists a node (its first run's job saw 5000 MiB in use; the round then stops); lane two alone then
    leaves that node out of its launch. Then both run at once, each under its own lock: every launch leaves that node
    out; the node one cell's first try shows busy goes on the one list once, and that cell's next try, on whichever
    lane, leaves both out (the end row and the node are written under one hold of the journal's lock); every cell
    counts once and both lanes end."""
    monkeypatch.setenv("FAKE_SLEEP", "0.3")
    monkeypatch.setenv("FAKE_ENV_LOG", str(env.tmp / "env_log.jsonl"))
    monkeypatch.setenv("FAKE_GPU", json.dumps([["nd-x1-002", 5000], ["nd-x1-003", 300]]))
    machine = env.tmp / "machine_lab.json"
    machine.write_text("{}\n")
    keys = dict(nodes="lab", machine=str(machine))
    plan, path = gpu_plan(env, arms=("U-none", "U-L0"), one=keys, two=dict(keys))
    for lane, at in (("one", "1"), ("two", "2")):              # each alone, until the stand-in writes STOP
        monkeypatch.setenv("FAKE_STOP_AT", at)
        assert env.lane(path, lane).returncode == 0 and cr.busy_nodes(plan, "lab") == ["nd-x1-002"]
        (env.state / "STOP").unlink()
    monkeypatch.delenv("FAKE_STOP_AT")
    assert [r["lane"] for r in env.journal() if r.get("event") == "start"] == ["one", "two"]
    assert launches(env) == [[1, None], [2, "nd-x1-002"]]
    x = cr.cells_of(cr.schedule_of(plan))[-1]
    key = f"{x['episode']}|{x['setting']}|{x['model']}|r{x['repeat']}"
    env.scenario({key: ["gpu:nd-x1-005:3000", "ok"]})              # its first try's job: 3000 MiB in use
    args = lambda n: [sys.executable, "-B", str(DRIVER), "lane", str(path), "--lane", n, "--allow-model-calls"]
    procs = [subprocess.Popen(args(n), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
             for n in ("one", "two")]
    outs = [p.communicate(timeout=300)[0] for p in procs]
    assert [p.returncode for p in procs] == [0, 0], outs
    j = env.journal()
    res = ends(j, "result")
    assert len(res) == 8 == len({e["cell"] for e in res}) and len(ends(j, "void")) == 2
    assert [r[2] for r in busy_rows(j)] == ["nd-x1-002", "nd-x1-005"]
    assert (env.state / "lanes" / "busy_nodes_lab.txt").read_text() == "nd-x1-002\nnd-x1-005\n"
    later = launches(env, keys=True)[2:]
    assert {v for _, v, _ in later} <= {"nd-x1-002", "nd-x1-002,nd-x1-005"}
    assert [v for _, v, k in later if k == key] == ["nd-x1-002", "nd-x1-002,nd-x1-005"]


def test_a_try_s_end_row_and_its_busy_node_are_written_in_one_hold_of_the_journal_s_lock(env, monkeypatch):
    """Decision 44: the node a finished try shows busy goes on the list in the same hold of the journal's lock that
    writes the try's end row, so that no lane starts a try between the two (the void or busy cell's next try first
    of all) and launches it without the node left out: the race a two-lane round met once in about 30 runs when the
    node had a hold of its own."""
    plan, _ = gpu_plan(env, one={"nodes": "lab"})
    sched = cr.schedule_of(plan)
    cell = cr.cells_of(sched)[0]
    folder = env.tmp / "refused"
    (folder / "evaluation" / "harness").mkdir(parents=True)
    (folder / "report.json").write_text(json.dumps({"status": "SIM_BUSY"}))
    (folder / "evaluation" / "harness" / "server_0001.log").write_text(REFUSAL.format("nd-x3-005", 36) + "\n")
    start = cr.append(plan, {"event": "start", "attempt": f"{cell['id']}#1", "cell": cell["id"], "lane": "one",
                             "try": 1, "episode": cell["episode"], "repeat": cell["repeat"], "reserve_usd": 6.5,
                             "rerun_of": None, "argv": ["x"]})
    seen, locked, append = [], cr.locked, cr.append

    @contextlib.contextmanager
    def watched(plan):
        with locked(plan):
            seen.append("hold")
            yield
            seen.append("free")
    monkeypatch.setattr(cr, "locked", watched)
    monkeypatch.setattr(cr, "append", lambda plan, row: seen.append(row["event"]) or append(plan, row))
    end = cr.finish_try(plan, sched, start, cr.BUSY_EXIT, folder, "one")
    assert end["kind"] == "busy" and cr.busy_nodes(plan, "lab") == ["nd-x3-005"]
    assert seen[seen.index("end") - 1:seen.index("busy_node") + 2] == ["hold", "end", "busy_node", "free"]


def test_a_lane_with_local_gpu_starts_nothing_while_its_gpu_is_in_use_or_unreadable(env, monkeypatch):
    """Decision 44, desktop1's case: before each start the lane reads its own GPU; more than the limit in use, or no
    reading, starts nothing (no start row, no run, nothing charged): the lane says why, waits busy_wait_s and looks
    again, and busy_max_in_a_row such looks stop it (8). Once the GPU is at the limit or under, the run starts with
    the reading in its start row. A parked cell's re-run reads it too: above the limit the cell stays parked."""
    plan, path = gpu_plan(env, one={"local_gpu": True})
    readings = iter([5000, None, 2049])
    monkeypatch.setattr(cr, "local_gpu_used", lambda: next(readings, 2048))
    monkeypatch.setenv("FAKE_STOP_AT", "1")                     # the round stops after its first run
    assert lane_here(env, monkeypatch, plan) == 0
    j = env.journal()
    assert env.n_calls() == 1 and [x.get("gpu_used_mib") for x in j if x.get("event") == "start"] == [2048]
    assert len(ends(j)) == 1
    log = (env.state / "lanes" / "one.log").read_text()
    assert log.count(" not started ") == 3 and "(3 busy in a row)" in log
    assert "its GPU has 5000 MiB in use by other work, more than the limit of 2048 MiB" in log
    assert "its GPU's memory in use cannot be read (nvidia-smi)" in log
    (env.state / "STOP").unlink()
    monkeypatch.setattr(cr, "local_gpu_used", lambda: None)
    assert lane_here(env, monkeypatch, plan) == 8
    rows = cr.read_journal(plan)
    assert [r["code"] for r in rows if r.get("event") == "lane_stop"] == [8] and env.n_calls() == 1
    assert len([r for r in rows if r.get("event") == "start"]) == 1
    cell = cr.cells_of(cr.schedule_of(plan))[-1]
    park(plan, cell)
    monkeypatch.setattr(cr, "local_gpu_used", lambda: 3000)
    assert cr.rerun_parked(plan, "one") == 0 and env.n_calls() == 1
    assert f"parked {cell['id']}: stays parked (its GPU has 3000 MiB in use" in (env.state / "lanes" / "one.log").read_text()
    monkeypatch.setattr(cr, "local_gpu_used", lambda: 100)
    assert cr.rerun_parked(plan, "one") == 0 and env.n_calls() == 2
    again = [r for r in cr.read_journal(plan) if r.get("event") == "start" and r["cell"] == cell["id"]][-1]
    assert again["parked_rerun"] is True and again["gpu_used_mib"] == 100


def test_the_real_plan_reads_desktop1_s_gpu_and_keeps_lab_s_list_of_busy_nodes(real_plan):
    """Decision 44 in the real plan: the limit is 2048 MiB; lab keeps a list of busy nodes (its simulator runs on the
    lab's Slurm site, the one kind of site that takes MAPNAV_SIM_EXCLUDE); desktop1 reads its own GPU before each start;
    desktop2 has neither (its wrapper's refusal names no node)."""
    plan = real_plan
    assert plan["watch"]["gpu_used_mib_max"] == 2048
    assert {n: s["nodes"] for n, s in plan["lanes"].items() if "nodes" in s} == {"lab": "lab", "lab2": "lab"}
    assert {n: s["local_gpu"] for n, s in plan["lanes"].items() if "local_gpu" in s} == {"desktop1": True}
    assert all("decision 44" in plan["lanes"][n]["needs"] for n in ("lab", "desktop1"))


# ----- reviewer L's points on edc92c0d (20 Dec 2026): a try of a lane that is down; the session record's edges -------
def test_a_first_half_with_a_try_of_a_lane_that_is_down_counts_for_that_lane_though_the_money_holds_it_too(
        env, monkeypatch):
    """Reviewer L (20 Dec 2026). A first half can have both: a cell with an open try of a lane that is down, and an owed
    cell whose start no longer fits the money. It counted as held by the money, so with every half so held the lane
    asked the money rule, which waited for the open try: without end, and naming no lane. The lane that is down
    decides first, in one half as across halves (its start closes the try, which can change the money's count): 13,
    naming the try's cell and its lane. While that lane runs the half is held by the money alone and the lane waits
    for the try's end."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched, rows, z, pose, left = later_halves_wait(env, limit=1000)
    other = next(c for c in sched["blocks"][pose["AA"]["block"]]["cells"] if c["id"] != pose["AA"]["id"])
    rows = [dict(r, lane="one") if r.get("event") == "start" and r["cell"] == other["id"] else r for r in rows
            if not (r.get("event") == "end" and r["cell"] == other["id"])] + ran_rows([z])
    count = cr.Count(plan, sched, cr.State(rows), DAY)
    rows += [{"event": "charge", "usd": round(1000 - count.spent - count.running - 1.0, 4), "t": cr.now(), "why": "x"}]
    for r in rows:
        cr.append(plan, r)
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    state = cr.State(cr.read_journal(plan))
    count = cr.Count(plan, sched, state, DAY)
    assert all(c["id"] in count.owed and count.check(c) is not None for c in pose.values())
    assert cr.cell_state(other, state, plan)[0] == "running" and [s["lane"] for s in state.open_tries()] == ["one"]
    mine = [c["id"] for a in ("AA", "BB") for c in left[a]]
    aa, bb = left["AA"][0]["id"], left["BB"][0]["id"]
    waits = {}
    assert cr.next_cell(plan, sched, state, "two", local=DAY, waits=waits)[0] is None
    assert sorted(waits) == sorted(mine) and {w for w, _ in waits.values()} == {"twin"}
    with lane_up(env, "one"):                   # the try's lane runs: both halves are held by the money alone
        assert cr.twin_stop(plan, sched, state, "two", waits, mine) == (
            "money", "4 cells of this lane wait for their astra half and nothing else is left for it; each such half "
                     f"has an owed cell whose start no longer fits the money (the first: {aa} waits for "
                     f"{pose['AA']['id']})")
        code, looks, log, stops = lane_looks(env, monkeypatch, plan, "two", 3)
        assert (code, looks, stops) == (None, 3, []) and len([x for x in log if "held by the money: 4 cells" in x]) == 1
    down = (13, "4 cells of this lane wait for their astra half and nothing else is left for it (2 of them for an owed "
                f"cell whose start no longer fits the money): {aa} waits for {other['id']} (running), which runs only "
                f"on lane one (site {other['site']}, area AA), and none of them is running: start it again (its "
                "parked cells: rerun-parked --from-lane), then this lane")
    assert cr.twin_stop(plan, sched, state, "two", waits, mine) == down        # the try's lane is down
    assert lane_here(env, monkeypatch, plan, "two") == 13
    (stop,) = [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    assert (stop["lane"], stop["code"], stop["why"]) == ("two", 13, down[1])
    assert bb in mine and not [r for r in cr.read_journal(plan) if r.get("event") == "start" and r["cell"] in mine]


@pytest.mark.parametrize("retry_wait", [False, True])
def test_a_lane_whose_own_cells_the_money_holds_stops_13_for_a_try_of_a_lane_that_is_down(env, monkeypatch,
                                                                                         retry_wait):
    """Reviewer L (20 Dec 2026), older than edc92c0d. Lane one's next block waits for the money and the only try open
    is lane two's, which is down: the money rule was not asked while any try was open, so lane one slept without a
    line and without end. A try of a lane that is down holds the rule back no longer: when nothing else can free
    money the lane stops with 13 and names that lane and the try (no exit 4 yet: the try's end can free money).
    ``retry_wait``: while something else can still free money (a cell in its retry wait) the lane waits, as the
    money rule has it. A try whose own lane runs keeps the lane waiting, as before."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    plan, sched = passes_plan(env)
    opus = part(sched, "main", "opus")
    z, again = opus[-1], opus[-2]
    rows = ran_rows(part(sched, "main", "astra")) + ran_rows([c for c in opus if c not in (z, again)])
    rows += retry_wait_rows(again) if retry_wait else ran_rows([again])
    rows += ran_rows([z], running=True, lane="two")
    x = next(b for b in sched["blocks"] if b["group"] == "bonus" and b["pass"] == "astra")
    plan, sched = held_by_the_money(env, rows, x, sched, plan)
    state = cr.State(cr.read_journal(plan))
    assert [s["lane"] for s in state.open_tries()] == ["two"] and not cr.lane_running(plan, "two")
    assert cr.cell_state(again, state, plan)[0] == ("waiting" if retry_wait else "done")
    with lane_up(env, "two"):                   # the try's lane runs: the try ends by itself, the lane waits
        code, looks, log, stops = lane_looks(env, monkeypatch, plan, "one", 3)
        assert (code, looks, stops) == (None, 3, [])
    code, looks, log, stops = lane_looks(env, monkeypatch, plan, "one", 3)          # the try's lane is down
    if retry_wait:
        assert (code, looks, stops) == (None, 3, [])
        return
    assert code == 13 and [(r["lane"], r["code"]) for r in stops] == [("one", 13)]
    why = stops[0]["why"]
    assert why.startswith("nothing runs and nothing fits (") and " cells held by the money, e.g. " in why
    assert why.endswith(f"; 1 try is open of lane two, which is not running (the first: {z['id']}#1): such a try "
                        "ends only when its lane is started again, and its end can free money: start it again (its "
                        "parked cells: rerun-parked --from-lane), then this lane")
    # lane two started again closes its try, here at its reservation: money spent alone now leaves too little for
    # the block that waited, it is cut, and the lane ends (0). Below its reservation the block could have started:
    # that is why the open try was no exit 4
    cr.append(plan, {"event": "end", "attempt": f"{z['id']}#1", "cell": z["id"], "lane": "two", "t": cr.now(),
                     "kind": "result", "status": "COMPLETED", "charged_usd": max(6.5, z["high_usd"]), "folder": None})
    assert lane_here(env, monkeypatch, plan, "one") == 0
    log = (env.state / "lanes" / "one.log").read_text().strip().splitlines()
    assert log[-1].endswith("nothing left for this lane")
    assert any(f"closed: block {x['index']} not started: money spent leaves too little for its two halves" in line
               for line in log)


def test_the_money_rule_of_a_lane_left_with_later_halves_stops_13_for_a_cell_of_a_lane_that_is_down(
        env, monkeypatch):
    """Reviewer L (20 Dec 2026): the manual said "never with 13" of a lane whose first halves the money holds, and the
    code stops with 13 there: the money rule names a cell in its retry wait that only a lane not running runs (a
    cell that will run, and may end below its guess). Held as the code has it, and the manual says it. While that
    lane runs the lane waits, also with a try open of a third lane that is down (something else can still free
    money). Once the wait is over the cell's start may not fit: then both lanes are at the money limit (4)."""
    env.plan_dict["retry"]["idle_wait_s"] = 0.123
    passes_plan(env)
    next(a for a in env.plan_dict["arms"] if a["id"] == "pose-L1")["site"] = "x"      # the bonus arm: lane one's too
    env.plan_dict["lanes"]["three"] = dict(env.plan_dict["lanes"]["two"])
    plan, sched, rows, z, pose, left = later_halves_wait(env, limit=1000)
    assert cr.lane_serves(plan, "three", z) and not any(cr.lane_serves(plan, "three", c) for c in pose.values())
    bonus = {c["area"]: c for c in cr.cells_of(sched) if c["group"] == "bonus" and c["pass"] == "astra"}
    twin = {c["area"]: c for c in cr.cells_of(sched) if c["group"] == "bonus" and c["pass"] == "opus"}
    drop = {bonus["AA"]["id"], twin["AA"]["id"]}
    rows = ([r for r in rows if r.get("cell") not in drop] + ran_rows([z], running=True, lane="three")
            + retry_wait_rows(bonus["AA"]))
    count = cr.Count(plan, sched, cr.State(rows), DAY)
    rows += [{"event": "charge", "usd": round(1000 - count.spent - count.running - 1.0, 4), "t": cr.now(), "why": "x"}]
    for r in rows:
        cr.append(plan, r)
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    state = cr.State(cr.read_journal(plan))
    count = cr.Count(plan, sched, state, DAY)
    assert all(c["id"] in count.owed and count.check(c) is not None for c in pose.values())
    assert cr.cell_state(bonus["AA"], state, plan)[0] == "waiting" and not cr.lane_serves(plan, "two", bonus["AA"])
    assert [s["lane"] for s in state.open_tries()] == ["three"] and not cr.lane_running(plan, "three")
    mine = [c["id"] for a in ("AA", "BB") for c in left[a]]
    waits, blocked = {}, {}
    assert cr.next_cell(plan, sched, state, "two", local=DAY, waits=waits, blocked=blocked)[0] is None and not blocked
    assert cr.twin_stop(plan, sched, state, "two", waits, mine)[0] == "money"
    with lane_up(env, "one"):                   # the cell's lane runs: it will run, the lane waits and says so once
        code, looks, log, stops = lane_looks(env, monkeypatch, plan, "two", 3)
        assert (code, looks, stops) == (None, 3, []) and len([x for x in log if "held by the money: 4 cells" in x]) == 1
    assert lane_here(env, monkeypatch, plan, "two") == 13                           # its lane is down
    (stop,) = [r for r in cr.read_journal(plan) if r.get("event") == "lane_stop"]
    assert stop["why"] == (f"{bonus['AA']['id']} (waiting) runs only on lane one (site x, area AA), and none of them "
                           "is running: start it again (its parked cells: rerun-parked --from-lane), then this lane")
    # once its wait is over its start does not fit: nothing can free money but the try of lane three, which is down
    over = cr.State([dict(r, not_before=0) if r.get("event") == "end" and r["cell"] == bonus["AA"]["id"] else r
                     for r in cr.read_journal(plan)])
    later = cr.Count(plan, sched, over, DAY)
    assert cr.cell_state(bonus["AA"], over, plan)[0] == "todo" and bonus["AA"]["id"] in later.owed
    assert later.check(bonus["AA"]) is not None
    for lane in ("one", "two"):
        closed = {}
        assert cr.next_cell(plan, sched, over, lane, local=DAY, closed=closed)[0] is None
        assert cr.money_stop(plan, sched, over, lane, closed) == (4, None)


def test_the_13_of_a_lane_left_with_later_halves_counts_the_cells_the_money_holds_apart(env, monkeypatch):
    """Reviewer L (20 Dec 2026): the manual said 13 comes "when each of its cells waits for an open cell none of whose
    lanes is running", and the line counted every waiting cell so. One first half waits for a lane that is down, the
    other is held by the money while its lane runs: 13 is right (the lane that is down would help one half), and the
    line says how many of the cells wait for the money instead."""
    plan, sched, rows, z, pose, left = later_halves_wait(env, limit=1000)
    rows = rows + ran_rows([z])
    count = cr.Count(plan, sched, cr.State(rows), DAY)
    f, s = sorted(pose.values(), key=lambda c: count.ahead[c["id"]])
    room = 1000 - count.ahead[f["id"]] - max(6.5, f["high_usd"]) - 0.01      # spent + running at which F just fits
    rows += [{"event": "charge", "usd": round(room - count.spent - count.running, 4), "t": cr.now(), "why": "x"}]
    for r in rows:
        cr.append(plan, r)
    plan["lanes"]["three"] = dict(plan["lanes"]["one"], serves=["x"])
    plan["lanes"]["one"]["not_areas"] = [f["area"]]
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    state = cr.State(cr.read_journal(plan))
    count = cr.Count(plan, sched, state, DAY)
    assert count.check(f) is None and count.check(s) is not None
    assert [n for n in plan["lanes"] if cr.lane_serves(plan, n, f)] == ["three"]
    assert [n for n in plan["lanes"] if cr.lane_serves(plan, n, s)] == ["one", "three"]
    mine = [c["id"] for a in ("AA", "BB") for c in left[a]]
    waits = {}
    assert cr.next_cell(plan, sched, state, "two", local=DAY, waits=waits)[0] is None
    said = (13, "4 cells of this lane wait for their astra half and nothing else is left for it (2 of them for an owed "
                f"cell whose start no longer fits the money): {left[f['area']][0]['id']} waits for {f['id']} (todo), "
                f"which runs only on lane three (site x, area {f['area']}), and none of them is running: start it "
                "again (its parked cells: rerun-parked --from-lane), then this lane")
    with lane_up(env, "one"):                   # lane one runs, and runs S, which does not fit; lane three is down
        assert cr.twin_stop(plan, sched, state, "two", waits, mine) == said
    assert cr.twin_stop(plan, sched, state, "two", waits, mine) == said


def test_a_first_half_cell_in_its_retry_wait_is_not_held_by_the_money(env, monkeypatch):
    """What "held by the money" asks of a first half's cell (``twin_stop``): owed, to do, and its start does not fit.
    A cell in its retry wait is not to do: it will run when its wait is over, on its lane, so its half goes on while
    that lane runs and stops this lane with 13 when it is down, though its start would not fit now (reviewer L, 20
    Dec 2026: no test held this). The third word, owed, cannot be held by a test: a first half's cell to do of another
    lane is always owed where this rule is asked (a started block's cells to run are owed; a block not started has a
    cell to do that this lane runs, its own arm's, which answers before; a later half does not wait for a cut one)."""
    plan, sched, rows, z, pose, left = later_halves_wait(env, limit=1000)
    rows = rows + ran_rows([z]) + retry_wait_rows(pose["AA"])
    count = cr.Count(plan, sched, cr.State(rows), DAY)
    rows += [{"event": "charge", "usd": round(1000 - count.spent - count.running - 1.0, 4), "t": cr.now(), "why": "x"}]
    for r in rows:
        cr.append(plan, r)
    monkeypatch.setattr(cr, "lane_local_time", lambda plan, lane: DAY)
    state = cr.State(cr.read_journal(plan))
    count = cr.Count(plan, sched, state, DAY)
    assert count.st[pose["AA"]["id"]] == "waiting" and count.st[pose["BB"]["id"]] == "todo"
    assert all(c["id"] in count.owed and count.check(c) is not None for c in pose.values())
    mine = [c["id"] for a in ("AA", "BB") for c in left[a]]
    aa, bb = left["AA"][0]["id"], left["BB"][0]["id"]
    waits = {}
    assert cr.next_cell(plan, sched, state, "two", local=DAY, waits=waits)[0] is None
    assert sorted(waits) == sorted(mine) and {w for w, _ in waits.values()} == {"twin"}
    with lane_up(env, "one"):
        assert cr.twin_stop(plan, sched, state, "two", waits, mine) == (
            "wait", f"held for lane one: 2 cells of this lane wait for their astra half, whose cells still to run are "
                    f"that lane's (the first: {aa} for {pose['AA']['id']}); 2 more wait for an owed cell whose start "
                    f"no longer fits the money (the first: {bb} for {pose['BB']['id']})")
    kind, text = cr.twin_stop(plan, sched, state, "two", waits, mine)
    assert kind == 13 and text.startswith(
        "4 cells of this lane wait for their astra half and nothing else is left for it (2 of them for an owed cell "
        f"whose start no longer fits the money): {aa} waits for {pose['AA']['id']} (waiting), which runs only on lane "
        "one (site x, area AA), and none of them is running: ")


def test_an_empty_text_in_a_place_that_may_name_none_names_nothing(env):
    """Reviewer L (20 Dec 2026): the manual holds the turn's collaboration settings, the thread's settings and the
    session's state "where they name one"; a null there named none and counted, an empty text voided the run. An
    empty text names none there either. In a turn's own model and effort, and in the session row's provider, which
    every record names, it is no name: void."""
    plan = cr.load_plan(env.write_plan())
    cell = next(c for c in cr.cells_of(cr.make_schedule(plan)) if c["model_key"] == "astra" and c["condition"] == "U-L0")
    folder = run_one(env, plan, cell, "ok")
    path, rows = _session_rows(folder)

    def row(new, kind):
        return next(r for r in new if r["type"] == kind)["payload"]
    may = {"the turn's collaboration model": lambda n: row(n, "turn_context")["collaboration_mode"]["settings"],
           "the thread's settings": lambda n: row(n, "event_msg")["thread_settings"],
           "the thread's collaboration settings":
               lambda n: row(n, "event_msg")["thread_settings"]["collaboration_mode"]["settings"],
           "the state's model": lambda n: row(n, "world_state")["state"]["model"],
           "the state's collaboration model": lambda n: row(n, "world_state")["state"]["collaboration_mode"]}
    seen = 0
    for where, at in may.items():
        for key in ("model", "reasoning_effort", "model_provider_id"):
            for empty in ("", None):
                new = json.loads(json.dumps(rows))
                if key not in at(new):
                    continue
                at(new)[key] = empty
                _session_write(path, new)
                got = cr.watch(plan, cell, folder, cr.State([]))
                assert got["class"] == "counts" and got["void_codes"] == [], (where, key, empty, got["void"])
                assert (got["session"]["models"], got["session"]["efforts"], got["session"]["providers"]) == (
                    ["gpt-6-astra"], ["xhigh"], ["openai"]), (where, key, empty)
                seen += 1
    assert seen == 2 * 9                        # the nine places of the manual, each empty and null
    for kind, key, said in (("turn_context", "model", "names model ['(not named)', 'gpt-6-astra']"),
                            ("turn_context", "effort", "names effort ['(not named)', 'xhigh']"),
                            ("session_meta", "model_provider", "names provider ['(not named)', 'openai']")):
        new = json.loads(json.dumps(rows))
        row(new, kind)[key] = ""
        _session_write(path, new)
        got = cr.watch(plan, cell, folder, cr.State([]))
        assert got["void_codes"] == ["session_model"] and any(said in why for why in got["void"]), (kind, got["void"])


def test_a_session_row_nested_deeper_than_python_reads_is_an_unread_row(env):
    """Reviewer L (20 Dec 2026): ``session_model`` says no value is an error there, and a row nested 100,000 lists
    deep raised RecursionError out of the watch (no client writes such a row). It is an unread row, as a cut one."""
    plan = cr.load_plan(env.write_plan())
    cell = next(c for c in cr.cells_of(cr.make_schedule(plan)) if c["model_key"] == "astra" and c["condition"] == "U-L0")
    folder = run_one(env, plan, cell, "ok")
    path, rows = _session_rows(folder)
    _session_write(path, rows + ['{"type": "token_usage_record", "payload": {"turn_id": ' + "[" * 100000 + "]" * 100000
                                 + "}}"])
    got = cr.watch(plan, cell, folder, cr.State([]))
    assert got["class"] == "counts" and got["void_codes"] == []
    assert (got["session"]["unread"], got["session"]["responses"], got["session"]["stray"]) == (1, 5, 0)
