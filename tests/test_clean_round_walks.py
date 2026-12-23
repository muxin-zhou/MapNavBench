"""The clean round's free runs (scripts/clean_round_walks.py), offline: every run is a made-up runner that writes a
run folder's record as the real one does (report.json, under ``<experiments>/runs/<harness>/``) and names the folder
in its last line; no simulator, no model.

What is held: the walks command walks every trip that passes the rules and is not marked, once, on the checkout's
commit, and the judging program takes its file only when every line is what its run's record says; nothing is run
on a checkout that is not clean, on tables of other code, on rows or marks that are not the tables', or for a trip
that may not be walked. A run is made once: the run folders are the record, so a command that died, a second OUT
folder, a second command at the same time, or a run that failed after its walk was scored cannot make a second walk
that counts. A try that ended for a technical cause is made again, at most three times, and kept; another ending
gives no walk and is not started again unseen; a completed record that is not this checkout's stops the command.
The reference reader's runs are the final judgment's trips on the levels named, and the blocked-way arm's three
cells a pair, read from the plan as the paid driver reads them, each held to its own world.
Trip ids, episode ids and numbers only: a goal's name in a run's record reaches no line and no output."""
from __future__ import annotations

import datetime as dt
import contextlib
import hashlib
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

from mapnav_runner import run_manifest
from mapnav_runner import trip_set as TS
from mapnav_toolkit.testing.siblings import sibling

ROOT = Path(__file__).resolve().parents[1]
W = sibling(ROOT / "scripts" / "clean_round_walks.py", "clean_round_walks")
J, D = W.J, W.D
T = sibling(__file__, "test_clean_round_judgment")       # its made-up tables of the six areas
SECRET = "Made-Up Goal Name"                             # stands in a run's record: no line and no output may hold it
RULES_MARK = {"D": [11], "T1": [1, 7]}                   # what the rules alone ask for on the scene's tables
CAP = 30.0
WORLD, STAGE = "e" * 64, "5" * 64                        # the scene every made-up test area's run names
HARNESS_CONFIG = "c" * 64                                # the harness config every made-up run names
MADE_UP_START = dt.datetime(2026, 12, 1, tzinfo=dt.timezone.utc).timestamp()   # the made-up runner's time starts here
LINE_KEYS = {"answered", "arrived", "at", "commit", "d_footprint_m", "earlier", "end_reason", "experiments",
             "harness_version", "inputs_commit", "later", "method_max_wall_s", "method_wall_s", "own_venv",
             "path_length_m", "ref_length_m", "rows_sha256", "run", "spl", "stage_sha256", "status", "steps", "trip",
             "try", "walk_cap_m", "wall_s", "within_cap", "world_sha256"}
CELL_KEYS = (LINE_KEYS - {"trip", "arrived", "within_cap", "own_venv", "rows_sha256", "walk_cap_m"}) | {
    "cell", "episode", "success", "plan_commit"}
TRY_KEYS = {"after", "answers", "at", "cause", "commit", "kind", "log", "name", "problems", "rc", "reading", "run",
            "status", "success", "try", "wall_s", "why"}
STATUS = {"simulator": "SIMULATOR_FAILED", "method": "METHOD_FAILED", "stall": "WATCHDOG_STALL", "failed": "FAILED",
          "class_d": "FAILED", "scored_failed": "FAILED", "busy_folder": "SIM_BUSY", "runner_timeout": "WALL_TIMEOUT",
          "simulator_late": "SIMULATOR_FAILED"}         # the simulator failed after the walker's own time limit
METHOD_MAX_WALL_S = 1000.0          # the made-up walker's own time limit (its own number: the program reads a record's)
METHOD_WALL_S = {"wall_budget": 1000.4, "slow": 757.0, "runner_timeout": 1000.0,
                 "simulator_late": 1000.4}               # else 120.0 s
TERMINATION = {"arrives": "arrived", "slow": "arrived", "wall_budget": "wall_budget", "step_budget": "step_budget",
               "runner_timeout": None, "simulator_late": "wall_budget"}       # else "blocked"


def _git(repo, *args):
    done = subprocess.run(["git", "-C", str(repo), "-c", "user.name=t", "-c", "user.email=t@example.invalid",
                           "-c", "commit.gpgsign=false", *args], capture_output=True, text=True)
    assert done.returncode == 0, done.stderr
    return done.stdout.strip()


def rows_file(scene, area):
    return scene.store / TS.ROWS_FILE.format(area=area)


def start_of(scene, episode):
    """The start the store's row of ``episode`` names (None: the store holds no such row). A row of the blocked-way
    arm (a dev row) starts where its slot says."""
    if "-dev-" in episode:
        return {"x": float(int(episode.rsplit("-", 1)[1])), "y": 2.5, "yaw_deg": 45.0, "z": None}
    f = rows_file(scene, episode.split("-")[0][len("area_ml"):])
    if f.is_file():
        for r in TS.rows_of(f.read_bytes()):
            if r.get("episode_id") == episode:
                return dict(r["start"])
    return None


def draw(scene, marks, said="the marks drawn"):
    """A draw of the marks: the manifests' entries and the store's rows carry ``marks`` ({area: slots}), committed.
    A row is its slot on one level, with its episode's id and its start, as the store's rows are."""
    for a, n in T.AREA_SLOTS.items():
        slots = marks.get(a, [])
        manifest = scene.repo / TS.MANIFEST.format(area=a)
        doc = json.loads(manifest.read_text())
        doc["not_sound"] = [{"slot": s, "why": "made up", "decision": "x"} for s in slots]
        manifest.write_text(json.dumps(doc))
        rows_file(scene, a).write_text("".join(
            json.dumps({"slot": s, "map_level": L, "area": a,
                        "episode_id": W.TEST_EPISODE.format(area=a, level=L, slot=s),
                        "start": {"x": float(s), "y": 0.5, "yaw_deg": 90.0, "z": None},
                        **({TS.NOT_SOUND: {"why": "made up", "decision": "x"}} if s in slots else {})},
                       sort_keys=True) + "\n" for s in range(1, n + 1) for L in TS.LEVELS))
    if _git(scene.repo, "status", "--porcelain"):
        _git(scene.repo, "commit", "-q", "-am", said)
    scene.head = _git(scene.repo, "rev-parse", "HEAD")
    return scene.head


@pytest.fixture
def scene(tmp_path, monkeypatch):
    """A made-up checkout, store, experiments folder and tables. Every row of the six areas' tables passes but
    D-0011 on L0 (rule 3), so the rules alone mark D-0011 and, as ever, the two trips of T1-0001's goal (T1-0001 and
    T1-0007 share it in the made-up tables): ``RULES_MARK``. The tables are made on the first commit, where no trip
    is marked; the second draw (``draw``) is the commit after it, as in the page's order. No process of the machine
    is taken for a run of the scene (``alive`` has its own test). What the runner makes of a command line is the
    made-up runner's own (``made_up_config``: ``planned`` has its own test with the real runner), and so are the
    base world and a dev row's start."""
    s = SimpleNamespace(repo=tmp_path / "repo", store=tmp_path / "store", out=tmp_path / "out", tmp=tmp_path,
                        experiments=tmp_path / "experiments")
    s.tables_dir = tmp_path / "tables"                   # the tables' folder: the walks marker is written there
    s.tables_dir.mkdir()
    for a, n in T.AREA_SLOTS.items():
        manifest = s.repo / TS.MANIFEST.format(area=a)
        manifest.parent.mkdir(parents=True, exist_ok=True)
        manifest.write_text(json.dumps({"episodes": {"sha256": "r", "seed": 7, "rows": n * 5}, "not_sound": []}))
        rows_file(s, a).parent.mkdir(parents=True)
    (s.repo / ".gitignore").write_text("ignored_out/\n")
    (s.repo / "mapnav").write_text("#!/bin/sh\n")
    _git(tmp_path, "init", "-q", "repo")
    _git(s.repo, "add", "-A")
    _git(s.repo, "commit", "-q", "-m", "the checkout the tables are made on")
    s.tables_commit = _git(s.repo, "rev-parse", "HEAD")
    draw(s, {})                                          # the rows as they are when the tables are made: no mark
    s.tables = T.tables(commit=s.tables_commit, texts=s.tables_commit, edit={("D-0011", "L0"): {"rule3": "fail"}})
    for a in s.tables:
        s.tables[a][0]["rows_sha256"] = TS.judged_rows_sha256(rows_file(s, a).read_bytes())
    s.profile = tmp_path / "machine.json"
    s.profile.write_text(json.dumps({"sealed_area_store": str(s.store), "experiments": str(s.experiments)}))
    monkeypatch.setattr(W, "REPO", s.repo)
    monkeypatch.setattr(J, "REPO", s.repo)
    monkeypatch.setattr(J, "read_area", lambda folder, a: s.tables[a])
    monkeypatch.setattr(W, "alive", lambda cell: [])
    monkeypatch.setattr(W, "_PLANNED", {})
    monkeypatch.setattr(W, "runner_config", lambda cell, profile: made_up_runner_config(s, cell, profile))
    monkeypatch.setattr(W, "base_world", lambda: WORLD)
    monkeypatch.setattr(W, "episode_start", lambda episode, profile=None: tuple(
        start_of(s, episode)[k] for k in ("x", "y", "yaw_deg")))
    s.pauses = []
    monkeypatch.setattr(W, "pause", s.pauses.append)
    monkeypatch.delenv("MAPNAV_MACHINE", raising=False)
    s.runner = Runner(s)
    monkeypatch.setattr(W, "launch", s.runner)
    return s


def made_up_runner_config(scene, cell, profile):
    """What the made-up runner plans for a cell (``W.runner_config``): it refuses, as the runner does, a row the
    store marks (``mapnav_runner.episode.sound``, looked up when it is called: the judging program lifts it while it
    plans, ``W.marks_lifted``)."""
    from mapnav_runner import episode as runner_episode
    f = rows_file(scene, cell.episode.split("-")[0][len("area_ml"):]) if "-test-" in cell.episode else None
    for r in TS.rows_of(f.read_bytes()) if f is not None and f.is_file() else []:
        if r.get("episode_id") == cell.episode:
            runner_episode.sound(r)
    return {"config": made_up_config(W.run_argv(cell, profile, 0)), "config_sha256": HARNESS_CONFIG,
            "machine_profile": profile}


def made_up_config(argv):
    """The config the made-up runner records for a command line, as the runner's ``spec_record`` does in short: the
    fields the walks program's command sets, and those a run by hand may set otherwise (its caps, the cap's rule,
    budgets, body, options, plug-ins, repeat, world)."""
    argv = list(argv)

    def value(flag, default=None):                       # the last one given, as the runner's parser reads it
        at = [i for i, x in enumerate(argv) if x == flag]
        return argv[at[-1] + 1] if at else default

    caps = json.loads(value("--caps", "null"))
    return {"design": value("--harness"), "episode_id": value("--episode"), "setting": value("--setting"),
            "purpose": value("--purpose"), "mode": value("--mode"), "body": value("--body"),
            "repeat": int(value("--repeat", 0)), "caps": caps or {"max_walk_m": CAP},
            "walk_cap_rule": None if caps else "the cap table", "budgets": json.loads(value("--budgets", "{}")),
            "options": dict(argv[i + 1].split("=", 1) for i, x in enumerate(argv) if x == "--option"),
            "plugins": [argv[i + 1] for i, x in enumerate(argv) if x == "--plugin"],
            **({"told_robot": value("--told-robot")} if "--told-robot" in argv else {}),
            **({"world": {"file": value("--world"), "sha256": "1" * 64}} if "--world" in argv else {})}


def utc_text(t, form="%Y-%m-%dT%H:%M:%SZ"):
    return dt.datetime.fromtimestamp(t, dt.timezone.utc).strftime(form)


class Runner:
    """The made-up runner. ``ends``: {episode: what its tries end as, in order}; a try no entry names completes and
    arrives. An ending is a word of ``__call__``; a function of the scene, called while the run waits for the GPU
    (the run then arrives); or a pair (word, function): the function is called after the record is written (it may
    raise, as a command that dies while its run goes on).

    It makes a run as the runner does, in a time of its own (``MADE_UP_START``, a second a step): it names a run
    when it
    plans it (``<episode>-r0-<UTC time>``, or ``--name``), makes the folder with its open manifest when the run starts
    (after the GPU wait: whatever ran meanwhile ran first), keeps the run's config on the evaluation side while it
    runs, and seals the folder: config.json and report.json in it, then the finalized manifest, whose time less the
    record's wall time is the run's start."""

    def __init__(self, scene):
        self.scene, self.ends, self.calls, self.n, self.at = scene, {}, [], 0, MADE_UP_START

    def __call__(self, argv, log, env):
        argv = list(argv)
        self.calls.append(argv)
        self.n += 1
        value = lambda flag: argv[argv.index(flag) + 1]
        episode, s = value("--episode"), self.scene
        todo = self.ends.get(episode) or []
        end, after = todo.pop(0) if todo else "arrives", None
        if isinstance(end, tuple):
            end, after = end
        named, self.at = self.at, self.at + 1.0             # the run is named, then prepared
        if callable(end):
            end(s)                                               # while it waits for the GPU
            end = "arrives"
        if end == "busy":
            Path(log).write_text("the simulator is busy\n")
            return 75
        if end == "refused":
            Path(log).write_text(f"refused: episode {episode}: a made-up refusal\n")
            return 2
        if end == "crash":
            Path(log).write_text("Traceback (made up)\n")
            return 1
        start, harness = self.at, value("--harness")
        self.at = start + 10.0
        repeat = value("--repeat") if "--repeat" in argv else 0
        name = value("--name") if "--name" in argv else f"{episode}-r{repeat}-{utc_text(named, '%Y%m%dT%H%M%SZ')}"
        experiments = Path(json.loads(Path(value("--machine")).read_text()).get("experiments") or s.experiments)
        if end == "elsewhere":                           # it read another profile than the command's
            experiments = s.tmp / "elsewhere_experiments"
        folder = experiments / "runs" / harness / name
        folder.mkdir(parents=True)
        run_manifest.open_manifest(folder, name)
        config = {**made_up_config(argv), "run_name": name}
        beside = experiments / "evaluation-side" / harness / name
        beside.mkdir(parents=True)
        (beside / "config.json").write_text(json.dumps(config))
        Path(log).write_text(f"walking {episode}\nrun folder: {folder}\n")
        if end == "no_record":
            return 1
        status = STATUS.get(end, "COMPLETED")
        evaluation = {"success": None if end == "no_verdict" else end not in ("fails", "class_d", "scored_failed",
                                                                              "method", "stall", "wall_budget",
                                                                              "step_budget", "runner_timeout"),
                      "failure_class": {"class_d": "D", "scored_failed": "C", "method": "C", "stall": "C"}.get(end),
                      "path_length_m": None if end == "no_length" else 40.0 if end == "over_cap" else 10.0,
                      "d_footprint_m": 0.2, "ref_length_m": 9.0, "spl": 0.9,
                      "end_reason": "arrived" if end in ("arrives", "slow") else "wall_timeout"
                      if end == "runner_timeout" else end if end in ("wall_budget", "step_budget") else "blocked"}
        start_at = start_of(s, episode)
        if start_at and end == "other_start":
            start_at["x"] += 1.0
        world = "9" * 64 if end == "other_world" else "1" * 64 if "--world" in argv else \
            "0" * 64 if "-dev-" in episode else WORLD
        report = {
            "status": status, "goal_name": SECRET, "request": f"walk to {SECRET}", "wall_s": 1.5,
            "config": {**config, "episode_id": "area_mlD-L0-test-0099" if end == "other_episode" else episode},
            "config_sha256": "d" * 64 if end == "other_harness_config" else HARNESS_CONFIG,
            "runner": {"machine_profile": "/elsewhere/machine.json" if end == "other_profile" else value("--machine")},
            "gpu_lock": {"waited_s": start - named - 1.0},
            "worktree": {"clean": end != "not_clean"},
            "method_source": {"commit": "f" * 40 if end == "other_commit" else s.head, "dirty_files": 0},
            "sandbox": {"method_interpreter": {"isolated": end != "not_isolated"}},
            "evaluation": None if end in ("simulator", "failed", "busy_folder", "simulator_late") else evaluation,
            **({"start_verification": {"requested_start": start_at}} if start_at else {}),
            "method_result": {"steps": 12, "wall_s": METHOD_WALL_S.get(end, 120.0), "max_wall_s": METHOD_MAX_WALL_S,
                              "termination": TERMINATION.get(end, "blocked")},
            **({"method_wall_timeout": True} if end == "runner_timeout" else {}),
            "row_identity": {"world_sha256": world},
            "loaded_identity": {"stage_sha256": "6" * 64 if end == "other_stage" else STAGE},
            "harness_version": "1.0.0", "inputs": {"built_from": {"commit": s.head}}}
        (beside / "config.json").rename(folder / "config.json")
        (folder / "report.json").write_text(json.dumps(report))
        manifest = run_manifest.finalize(folder, name)
        manifest["finalized_utc"] = utc_text(start + report["wall_s"])       # sealed in the made-up time
        (folder / run_manifest.MANIFEST).write_text(json.dumps(manifest))
        if after:
            after(s)
        return 75 if status == "SIM_BUSY" else 0 if status == "COMPLETED" else 1

    def episodes(self):
        return [argv[argv.index("--episode") + 1] for argv in self.calls]


def _die(_scene):
    raise KeyboardInterrupt


def walk_ep(trip):
    return W.TEST_EPISODE.format(area=TS.area(trip), level="L0", slot=TS.slot(trip))


def walks_cmd(scene, *more):
    return W.main(["walks", str(scene.tables_dir), str(scene.out), "--machine", str(scene.profile),
                   "--experiments", str(scene.experiments), *more])


def lines(scene, name):
    return W.lines_of(scene.out / name)


def tries(scene, name):
    return [x for x in lines(scene, "attempts.jsonl") if x["name"] == name]


def folders(scene, trip):
    """The run folders of a trip's walk, oldest first."""
    runs = scene.experiments / "runs" / "oracle_route"
    return sorted(f.name for f in runs.iterdir() if f.name.startswith(walk_ep(trip) + "-r0-")) if runs.is_dir() else []


def by_hand(scene, trip, end="arrives", *more):
    """A walk of ``trip`` that this folder's command did not make (another command's, or one made by hand, with the
    flags ``more`` added to the program's own command): the name of its folder."""
    scene.runner.ends.setdefault(walk_ep(trip), []).insert(0, end)
    before = set(scene.experiments.glob("runs/*/*"))
    scene.runner([*W.run_argv(W.walk_cell(trip, scene.store), os.path.realpath(scene.profile), 0), *more],
                 scene.tmp / "by_hand.log", {})
    scene.runner.calls.pop()
    (made,) = set(scene.experiments.glob("runs/*/*")) - before
    return made.name


def held(scene, trips, walks=None):
    return J.walks_held(walks or scene.out / "walks.jsonl", scene.experiments, scene.store, scene.tables_commit, trips,
                        tables=scene.tables_dir)


def test_every_trip_that_passes_the_rules_and_is_not_marked_is_walked_once_and_the_judgment_takes_the_file(scene,
                                                                                                         capsys):
    """The page's order: the tables on one commit, the second draw on the next, the walks on that state. 57 of the 60
    made-up trips are walked (the rules put D-0011 out, T1-0001's goal keeps two out), each by ``oracle_route`` on
    L0 as a comparison run. A walk that completed is the trip's walk whether it arrived, did not, or arrived beyond
    its cap; every line names the checkout's commit, the rows read from the store and its run's folder. The judging
    program reads the file, holds the walks' commit (the later one) to the tables' and every line to its run's
    record, and its judgment is final. A second call walks nothing. After the final draw (the two failed walks
    marked) the command still has nothing to do."""
    head = draw(scene, RULES_MARK, "the second draw")
    assert head != scene.tables_commit
    scene.runner.ends = {walk_ep("I36-0003"): ["fails"], walk_ep("I13-0002"): ["over_cap"]}
    assert walks_cmd(scene) == 0
    walked = [t for a, n in sorted(T.AREA_SLOTS.items()) for t in (f"{a}-{s:04d}" for s in range(1, n + 1))
              if t not in ("D-0011", "T1-0001", "T1-0007")]
    assert len(walked) == 57 and scene.runner.episodes() == [walk_ep(t) for t in walked]
    assert scene.runner.calls[0] == [
        str(scene.repo / "mapnav"), "run", "--harness", "oracle_route", "--body", "capsule", "--mode", "full",
        "--purpose", "comparison", "--episode", "area_mlBUDAPEST1-L0-test-0001", "--setting", "oracle-route",
        "--machine", os.path.realpath(scene.profile), "--wait-gpu", str(W.WAIT_GPU_S)]
    got = J.read_walks(scene.out / "walks.jsonl")
    assert sorted(got) == sorted(walked)
    for trip, (verdict, commit, rows) in got.items():
        assert verdict == ("failed" if trip in ("I36-0003", "I13-0002") else "arrived")
        assert commit == head and rows == scene.tables[TS.area(trip)][0]["rows_sha256"]
    by_trip = {x["trip"]: x for x in lines(scene, "walks.jsonl")}
    assert (by_trip["I13-0002"]["arrived"], by_trip["I13-0002"]["within_cap"]) == (True, False)
    assert (by_trip["I36-0003"]["arrived"], by_trip["I36-0003"]["within_cap"]) == (False, True)
    for trip, x in by_trip.items():
        assert set(x) == LINE_KEYS and x["try"] == 1 and x["walk_cap_m"] == CAP and x["run"] == folders(scene, trip)[0]
        assert (x["earlier"], x["later"], x["world_sha256"], x["stage_sha256"]) == ([], [], WORLD, STAGE)
    doc = J.assemble(scene.tables, got, store="the store", import_log="c" * 64)
    assert TS.judgment_problems(doc) == [] and TS.unjudged_walks(doc) == [] and doc["walks_heads"] == [head]
    rec = J.walks_record(scene.out / "walks.jsonl", [c for _, c, _ in got.values()], scene.tables_commit)
    assert sorted(rec["changed_since"][head]) == sorted(TS.MANIFEST.format(area=a) for a in RULES_MARK)
    assert walks_cmd(scene) == 0 and len(scene.runner.calls) == 57                   # a trip is walked once
    tables = scene.tmp / "tables"                        # the judging program's own command, on the walks' file
    assert json.loads((tables / W.MARKER).read_text())["experiments"] == os.path.realpath(scene.experiments)
    for a in J.AREAS:
        (tables / f"imports_{a}.json").write_text("{}\n")
    written = scene.tmp / "judgment.json"
    typed = f"table {tables} --walks {scene.out / 'walks.jsonl'} --runs {scene.experiments} --store {scene.store}"
    assert J.main([*typed.split(), "--write", str(written)]) == 0              # the command as typed at a shell
    final_doc = json.loads(written.read_text())
    assert TS.judgment_problems(final_doc) == [] and TS.unjudged_walks(final_doc) == []
    log = json.loads(written.with_name("judgment_import_log.json").read_text())
    kept = log["walks"]["records"]
    assert kept["experiments"] == str(scene.experiments) and sorted(kept["walks"]) == sorted(walked)
    # where the paid program's gate reads the marker of the walks (clean_round.judged_marker_problems), and that the
    # judgment names this record
    assert kept["marker_sha256"] == hashlib.sha256((tables / W.MARKER).read_bytes()).hexdigest()
    assert final_doc["import_log"] == hashlib.sha256(
        written.with_name("judgment_import_log.json").read_bytes()).hexdigest()
    assert kept["walks"]["D-0001"] == {
        "run": by_trip["D-0001"]["run"], "earlier": 0, "later": 0, "report_sha256": hashlib.sha256(
            (scene.experiments / "runs" / "oracle_route" / by_trip["D-0001"]["run"] / "report.json").read_bytes()
        ).hexdigest()}
    assert kept["scenes"] == {f"area_ml{a}": {"world_sha256": WORLD, "stage_sha256": STAGE} for a in sorted(J.AREAS)}
    final = {**RULES_MARK, "I36": [3], "I13": [2]}
    assert TS.derived_marked(doc) == {f"{a}-{s:04d}" for a, slots in final.items() for s in slots}
    draw(scene, final, "the final draw: the walks that failed are marked")
    capsys.readouterr()
    assert walks_cmd(scene) == 0 and len(scene.runner.calls) == 57
    assert "walks so far 57; without a walk 0:" in capsys.readouterr().out


def _dirty(s):
    (s.repo / "mapnav").write_text("#!/bin/sh\n# changed\n")


def _untracked(s):
    (s.repo / "left_here.txt").write_text("x\n")


def _hidden(s):
    _git(s.repo, "update-index", "--skip-worktree", "mapnav")
    _dirty(s)


def _out_inside(s):
    s.out = s.repo / "out"


def _tables_of_a_changed_checkout(s):
    s.tables["D"][0]["changed"] = 2


def _tables_of_no_commit_of_this_history(s):
    for a in s.tables:
        s.tables[a][0]["commit"] = "c" * 40


def _a_deciding_file_changed_since(s):
    _dirty(s)
    _git(s.repo, "commit", "-q", "-am", "the runner's start script changed after the tables")
    s.head = _git(s.repo, "rev-parse", "HEAD")


def _rows_drawn_again(s):
    with open(rows_file(s, "I24"), "a") as f:
        f.write(json.dumps({"slot": 13, "map_level": "L0", "area": "I24"}) + "\n")


def _a_mark_by_hand(s):
    draw(s, {**RULES_MARK, "I24": [3]}, "a mark the rules do not ask for")


def _rows_marked_otherwise(s):
    text = rows_file(s, "I24").read_text().split("\n")
    row = json.loads(text[0])
    row[TS.NOT_SOUND] = {"why": "made up", "decision": "x"}
    rows_file(s, "I24").write_text("\n".join([json.dumps(row, sort_keys=True)] + text[1:]))


@pytest.mark.parametrize("spoil, why", [
    (_dirty, "the checkout is not clean: mapnav"),
    (_untracked, "the checkout is not clean: left_here.txt"),
    (_hidden, r"1 tracked file\(s\) of the checkout are hidden from git's status \(skip-worktree or assume-unchanged: "
              r"mapnav\)"),
    (_out_inside, "lies in the checkout and git does not ignore it"),
    (_tables_of_a_changed_checkout, "the tables are of 1 commits, or of a checkout with tracked files changed"),
    (_tables_of_no_commit_of_this_history, "which is not this checkout's commit .* or in its history"),
    (_a_deciding_file_changed_since, "files that may decide a walk differ between the tables' commit .*: mapnav: make"),
    (_rows_drawn_again, "mlI24: the store's rows are not the rows the judgment names"),
    (_a_mark_by_hand, "the manifests mark trips the judgment does not mark: I24-0003"),
    (_rows_marked_otherwise, r"the store's rows and the manifests do not mark the same trips \(I24-0001\)"),
])
def test_nothing_is_walked_when_the_checkout_the_tables_the_rows_or_the_marks_are_not_the_ones(scene, spoil, why):
    draw(scene, RULES_MARK, "the second draw")
    spoil(scene)
    with pytest.raises(SystemExit, match=why):
        walks_cmd(scene)
    assert scene.runner.calls == [] and not (scene.out / "walks.jsonl").exists()


def test_the_second_draw_comes_before_the_walks_and_a_profile_must_name_the_store(scene, monkeypatch):
    """Before the second draw the manifests carry no mark, and the rules ask for three: nothing is walked (a trip
    the rules put out would be walked, and the old marks would keep trips from their walk). An OUT that git ignores
    may lie in the checkout. Without a machine profile nothing says which store the runs read. The first command
    (the one that writes the walks marker) is refused without --machine and --experiments on its command line (the
    profile the environment names is not read for it), and with an experiments folder that is not the profile's;
    nothing is written then. A later command needs neither (review D, G3)."""
    with pytest.raises(SystemExit, match="the judgment marks trips the manifests do not mark: D-0011, T1-0001, "
                                         "T1-0007. The second draw comes before the walks"):
        walks_cmd(scene)
    draw(scene, RULES_MARK, "the second draw")
    tables, out = str(scene.tmp / "tables"), scene.repo / "ignored_out" / "walks"
    first = "the first walks command of these tables writes their walks marker"
    for more in ([], ["--experiments", str(scene.experiments)], ["--machine", str(scene.profile)]):
        with pytest.raises(SystemExit, match=first):
            W.main(["walks", tables, str(out), *more])
    elsewhere = scene.tmp / "other_experiments"
    with pytest.raises(SystemExit, match="is not the experiments folder the machine profile .* names"):
        W.main(["walks", tables, str(out), "--machine", str(scene.profile), "--experiments", str(elsewhere)])
    assert scene.runner.calls == [] and not out.exists() and not (scene.tmp / "tables" / W.MARKER).exists()
    assert not elsewhere.exists()
    scene.out = out
    assert W.main(["walks", tables, str(out), "--machine", str(scene.profile), "--experiments",
                   str(scene.experiments), "--trip", "D-0001"]) == 0
    assert (scene.tmp / "tables" / W.MARKER).is_file()
    with pytest.raises(SystemExit, match="name the machine profile the runs read"):
        W.main(["walks", tables, str(out), "--trip", "D-0002"])
    monkeypatch.setenv("MAPNAV_MACHINE", str(scene.profile))
    assert W.main(["walks", tables, str(out), "--trip", "D-0002"]) == 0           # a later one: the environment's
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001", "D-0002"]
    other = scene.tmp / "tables_without_a_marker"        # a first command again: the environment is not read
    other.mkdir()
    for more in ([], ["--experiments", str(scene.experiments)]):
        with pytest.raises(SystemExit, match=first):
            W.main(["walks", str(other), str(scene.tmp / "out_other"), *more])
    assert len(scene.runner.calls) == 2 and not (other / W.MARKER).exists()


def test_the_rules_are_read_from_this_checkout_s_own_modules(scene, monkeypatch):
    """The command holds its runs to the rules of the code that makes them: a ``mapnav_runner`` loaded from another
    checkout than the script's own is refused before anything is read."""
    monkeypatch.setattr(W, "HOME", scene.tmp / "another_checkout")
    with pytest.raises(SystemExit, match="mapnav_runner.trip_set is loaded from .*, which is not this checkout's"):
        walks_cmd(scene)
    assert scene.runner.calls == []


def test_a_trip_asked_for_that_may_not_be_walked_is_refused_with_its_reason(scene):
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0002", "--trip", "I24-0005") == 0
    assert scene.runner.episodes() == [walk_ep("D-0002"), walk_ep("I24-0005")]
    for trip, why in (("D-0011", r"D-0011: the rules put it out \(.*\): it is marked and never walked"),
                      ("T1-0007", r"T1-0007: its goal is kept out \(.*O110.*\): it is marked and never walked"),
                      ("D-0002", r"D-0002: it has its walk \(a trip is walked once\)"),
                      ("D-0099", "D-0099: the tables hold no such trip")):
        with pytest.raises(SystemExit, match=why):
            walks_cmd(scene, "--trip", "D-0003", "--trip", trip)
    assert len(scene.runner.calls) == 2


def test_a_dry_run_lists_what_a_call_would_start_and_makes_no_run(scene, capsys):
    """It lists the runs a real call would start, each with its command, and the others with why not: a trip whose
    earlier run waits for the lead's ruling is not listed as one to walk, unless the call names it again. It writes
    nothing: no OUT folder, no log, no lock, no walks marker (review D, G13)."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--dry-run", "--trip", "T1-0002") == 0
    out = capsys.readouterr().out
    assert not scene.out.exists() and not (scene.tables_dir / W.MARKER).exists()
    assert not (scene.experiments / W.LOCK).exists()
    assert scene.runner.calls == [] and not (scene.out / "walks.jsonl").exists()
    assert not (scene.out / "attempts.jsonl").exists() and not (scene.out / W.LOCK).exists()
    assert "to walk now 1: T1-0002" in out and "--episode area_mlT1-L0-test-0002 --setting oracle-route" in out
    scene.runner.ends = {walk_ep("T1-0002"): ["method"]}
    assert walks_cmd(scene, "--trip", "T1-0002") == W.OPEN_EXIT
    capsys.readouterr()
    assert walks_cmd(scene, "--dry-run", "--trip", "T1-0002", "--trip", "T1-0003") == 0
    out = capsys.readouterr().out
    assert "to walk now 1: T1-0003" in out
    assert "T1-0002: not started (an earlier run of it gave no run that counts" in out
    assert walks_cmd(scene, "--dry-run", "--trip", "T1-0002", "--again", "T1-0002") == 0
    assert "to walk now 1: T1-0002" in capsys.readouterr().out
    assert len(scene.runner.calls) == 1 and [x["kind"] for x in tries(scene, "T1-0002")] == ["start", "method"]


@pytest.mark.parametrize("report, want", [
    ({"status": "SIMULATOR_FAILED", "evaluation": None}, True),
    ({"status": "PROVIDER_FAILED"}, True),
    ({"status": "FAILED", "evaluation": None}, True),
    ({"status": "FAILED", "evaluation": {"success": None}}, True),
    ({"status": "FAILED", "evaluation": {"success": False, "failure_class": "D"}}, True),
    ({"status": "A_STATUS_OF_TOMORROW"}, True),
    ({"status": "FAILED", "evaluation": {"success": False, "failure_class": "C"}}, False),
    ({"status": "FAILED", "evaluation": {"success": True, "failure_class": None}}, False),
    ({"status": "SIMULATOR_FAILED", "evaluation": {"success": True}}, False),
    ({"status": "SIMULATOR_FAILED", "evaluation": None, "method_result": {"termination": "wall_budget"}}, False),
    ({"status": "METHOD_FAILED", "evaluation": None}, False),
    ({"status": "WATCHDOG_STALL"}, False),
    ({"status": "WALL_TIMEOUT"}, False),
    ({"status": "PLACEMENT_REJECTED"}, False),
    ({"status": "METHOD_ENDED_BEFORE_INIT"}, False),
    ({"status": "INIT_GATE_FAILED"}, False),
    ({"status": "COMPLETED", "evaluation": None}, False),
])
def test_a_try_is_technical_only_when_its_record_holds_no_verdict_or_blames_the_infrastructure(report, want):
    assert W.technical(report) is want


def test_a_try_that_ended_for_a_technical_cause_is_made_again_and_every_try_is_kept(scene, capsys):
    """The simulator failed (a technical try: made again), then the run left a folder without a record: its start is
    not known from a record, so the lead rules on it (exit 3, the folder named: review D, G9) and nothing is
    started again unseen. After ``--again`` the walk completes: one walk, of the third try, and its line names the
    two folders before it and the ruled one as answered. Two tries allowed and both technical: no walk, the trip
    stays open (exit 3), a later call with the same number does not start it, and one more try allowed walks it."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["simulator", "no_record", "arrives"],
                         walk_ep("D-0002"): ["crash", "simulator", "arrives"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 2
    names = folders(scene, "D-0001")
    assert f"D-0001: no walk (its folder {names[1]} holds no record: the lead of the repair rules on it" in \
        capsys.readouterr().out
    died = scene.experiments / "runs" / "oracle_route" / names[1]
    long_ago = time.time() - W.OPEN_FRESH_S - 5           # a later command: no longer a folder in work (three minutes)
    for f in (died, *died.iterdir()):
        os.utime(f, (long_ago, long_ago))
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 2
    assert f"an earlier run of it gave no run that counts ({names[1]}: it holds no record" in capsys.readouterr().out
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0
    (line,) = lines(scene, "walks.jsonl")
    assert (line["trip"], line["try"], line["arrived"]) == ("D-0001", 3, True)
    names = folders(scene, "D-0001")
    assert line["run"] == names[2] and line["later"] == [] and line["earlier"] == [
        {"run": names[0], "status": "SIMULATOR_FAILED", "success": None},
        {"run": names[1], "status": None, "success": None}]
    assert line["answered"] == names[:2]                  # the ruling answers what lay there: both folders
    kept = tries(scene, "D-0001")
    assert [(x.get("try"), x["kind"], x.get("status")) for x in kept] == [
        (1, "start", None), (1, "technical", "SIMULATOR_FAILED"), (2, "start", None),
        (2, "ruling", "no report.json"), (None, "again", None), (3, "start", None), (3, "result", "COMPLETED")]
    assert all(set(x) <= TRY_KEYS and x["commit"] == scene.head for x in kept)
    ended = [x for x in kept if x["kind"] not in ("start", "again")]
    assert len({x["log"] for x in ended}) == 3 and all((scene.out / "logs" / x["log"]).is_file() for x in ended)
    assert held(scene, ["D-0001"])["walks"]["D-0001"]["earlier"] == 2      # the judging program takes the line
    assert walks_cmd(scene, "--trip", "D-0002", "--trip", "D-0003", "--tries", "2") == W.OPEN_EXIT
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001", "D-0003"]         # the queue went on
    n = len(scene.runner.calls)
    assert walks_cmd(scene, "--trip", "D-0002", "--tries", "2") == W.OPEN_EXIT and len(scene.runner.calls) == n
    assert walks_cmd(scene, "--trip", "D-0002", "--tries", "3") == 0 and len(scene.runner.calls) == n + 1
    assert [(x["trip"], x["try"]) for x in lines(scene, "walks.jsonl")][-1] == ("D-0002", 3)


def test_a_run_is_tried_at_most_three_times_for_a_technical_cause_whatever_is_asked(scene):
    """``--tries`` cannot lift the bound; tries whose command died count; only the lead's ruling starts the count
    anew (``--again``), and the line then names every folder before its run."""
    draw(scene, RULES_MARK, "the second draw")
    for n in ("0", "4", "10"):
        with pytest.raises(SystemExit, match="--tries must be 1 to 3"):
            walks_cmd(scene, "--trip", "D-0001", "--tries", n)
    assert scene.runner.calls == []
    scene.runner.ends = {walk_ep("D-0001"): [("simulator", _die)] * 3 + ["arrives"]}
    for _ in range(3):                                   # the command dies three times while its run goes on
        with pytest.raises(KeyboardInterrupt):
            walks_cmd(scene, "--trip", "D-0001")
    assert [x["kind"] for x in tries(scene, "D-0001")] == ["start", "found", "start", "found", "start"]
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 3
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 4
    (line,) = lines(scene, "walks.jsonl")
    assert line["try"] == 4 and [e["status"] for e in line["earlier"]] == ["SIMULATOR_FAILED"] * 3
    again = [x for x in tries(scene, "D-0001") if x["kind"] == "again"]
    assert len(again) == 1 and again[0]["after"] == "the tries for a technical cause"
    assert again[0]["answers"] == [e["run"] for e in line["earlier"]]      # the ruling answers the three folders
    assert line["answered"] == again[0]["answers"]       # and the line names them: the judging program takes it
    assert held(scene, ["D-0001"])["walks"]["D-0001"]["earlier"] == 3


def test_an_ending_that_is_not_technical_gives_no_walk_and_is_not_started_again_unseen(scene, capsys):
    """The walker's own failure and a stall are no walks and no technical failures: no line, the other trips go on,
    the command names them and exits 3. A later call does not start such a trip again; ``--again`` does, the tries
    file keeps that it was asked and which folder it answers, and the walk's line names that folder."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0002"): ["method"], walk_ep("D-0003"): ["stall", "fails"]}
    trips = ("--trip", "D-0001", "--trip", "D-0002", "--trip", "D-0003", "--trip", "D-0004")
    assert walks_cmd(scene, *trips) == W.OPEN_EXIT
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001", "D-0004"]
    out = capsys.readouterr().out
    assert "D-0002: no walk (it ended METHOD_FAILED" in out and "D-0003: no walk (it ended WATCHDOG_STALL" in out
    assert "without a walk: 2" in out
    assert walks_cmd(scene, *trips[2:6]) == W.OPEN_EXIT and len(scene.runner.calls) == 4
    said = capsys.readouterr().out
    stalled = folders(scene, "D-0003")[0]
    assert f"D-0003: no walk (an earlier run of it gave no run that counts ({stalled}: it ended WATCHDOG_STALL)" in said
    assert walks_cmd(scene, "--trip", "D-0003", "--again", "D-0003") == 0 and len(scene.runner.calls) == 5
    line = lines(scene, "walks.jsonl")[-1]
    assert (line["trip"], line["arrived"], line["try"]) == ("D-0003", False, 2)
    assert line["earlier"] == [{"run": stalled, "status": "WATCHDOG_STALL", "success": False}]
    kept = tries(scene, "D-0003")
    assert [x["kind"] for x in kept] == ["start", "method", "again", "start", "result"]
    assert kept[2]["answers"] == [stalled] and kept[2]["after"] == f"{stalled}: it ended WATCHDOG_STALL"
    assert walks_cmd(scene, "--trip", "D-0002") == W.OPEN_EXIT and len(scene.runner.calls) == 5
    assert sorted(held(scene, ["D-0001", "D-0002", "D-0003", "D-0004"])["walks"]) == ["D-0001", "D-0003", "D-0004"]


def test_a_run_that_failed_after_its_walk_was_scored_is_ruled_on_and_never_made_again_unseen(scene, capsys):
    """The runner scored the walk (it did not arrive) and a later step raised: status FAILED. That is no technical
    failure: making it again unseen could trade a failed walk for one that arrives. A FAILED run without a verdict,
    and one whose record blames the infrastructure (class D), are technical and made again."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["scored_failed", "arrives"],
                         walk_ep("D-0002"): ["failed", "class_d", "fails"]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == W.OPEN_EXIT
    assert "D-0001: no walk (it ended FAILED: the lead of the repair rules on it" in capsys.readouterr().out
    (second,) = lines(scene, "walks.jsonl")
    assert (second["trip"], second["arrived"], second["try"]) == ("D-0002", False, 3)
    assert [(e["status"], e["success"]) for e in second["earlier"]] == [("FAILED", None), ("FAILED", False)]
    assert [x["kind"] for x in tries(scene, "D-0001")] == ["start", "method"]
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 4
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 5
    first = lines(scene, "walks.jsonl")[-1]
    scored = folders(scene, "D-0001")[0]
    assert first["arrived"] is True and first["earlier"] == [{"run": scored, "status": "FAILED", "success": False}]
    assert [x["answers"] for x in tries(scene, "D-0001") if x["kind"] == "again"] == [[scored]]
    kept = held(scene, ["D-0001", "D-0002"])["walks"]
    assert (kept["D-0001"]["earlier"], kept["D-0002"]["earlier"]) == (1, 2)


def test_three_runs_in_a_row_without_a_completed_record_stop_the_command(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep(f"I24-{s:04d}"): ["method"] for s in (1, 2, 4, 5)}
    with pytest.raises(SystemExit, match=r"3 runs in a row ended without a run that counts \(I24-0001, I24-0002, "
                                         r"I24-0004; the last: it ended METHOD_FAILED"):
        walks_cmd(scene, *[x for s in (1, 2, 4, 5, 6) for x in ("--trip", f"I24-{s:04d}")])
    assert len(scene.runner.calls) == 3 and lines(scene, "walks.jsonl") == []


def test_a_busy_simulator_is_waited_for_and_is_no_try(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("T1-0002"): ["busy", "busy", "arrives"]}
    assert walks_cmd(scene, "--trip", "T1-0002", "--tries", "1") == 0
    assert scene.pauses == [W.BUSY_SLEEP_S] * 2 and len(scene.runner.calls) == 3
    assert [(x["trip"], x["try"]) for x in lines(scene, "walks.jsonl")] == [("T1-0002", 1)]
    kept = lines(scene, "attempts.jsonl")
    assert [x["kind"] for x in kept] == ["start", "busy", "start", "busy", "start", "result"]
    assert {x["try"] for x in kept} == {1} and len({x["log"] for x in kept if x["kind"] != "start"}) == 3


def test_a_run_the_runner_refuses_stays_open_and_three_in_a_row_stop_the_command(scene):
    """One refusal is the trip's own matter: no walk, the others go on, and it may be asked again once its cause
    is gone. Three in a row are the set-up's: nothing more is started."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0002"): ["refused"]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002", "--trip", "D-0003") == W.OPEN_EXIT
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001", "D-0003"]
    assert walks_cmd(scene, "--trip", "D-0002") == 0 and len(scene.runner.calls) == 4
    assert lines(scene, "walks.jsonl")[-1]["try"] == 1                               # a refusal was no try
    scene.runner.ends = {walk_ep(f"I24-{s:04d}"): ["refused"] for s in (1, 2, 4, 5)}
    with pytest.raises(SystemExit, match=r"the runner refused the run I24-0004 \(exit 2, .*\), 3 runs in a row: the "
                                         "cause is the set-up, nothing more is started"):
        walks_cmd(scene, *[x for s in (1, 2, 4, 5, 6) for x in ("--trip", f"I24-{s:04d}")])
    assert len(scene.runner.calls) == 7
    assert not [x for x in lines(scene, "walks.jsonl") if x["trip"].startswith("I24")]


@pytest.mark.parametrize("end, why, ruled", [
    ("not_clean", "its record says the checkout was not clean", True),
    ("not_isolated", "the method did not run in its own interpreter", True),
    ("no_verdict", "its record does not say whether it arrived", True),
    ("other_commit", r"it ran on other code \(ffffffffffff\)", False),
    ("other_episode", "its episode is 'area_mlD-L0-test-0099', not 'area_mlD-L0-test-0001'", False),
    ("other_start", "it started from another start than the trip's row in the store names now", False),
])
def test_a_completed_run_that_is_not_this_checkout_s_run_of_the_trip_stops_the_command_and_is_no_walk(scene, end, why,
                                                                                                    ruled):
    """No line is written and nothing more is started. A completed run of the trip by this code that cannot count
    (not sealed, no verdict) then waits for the lead's ruling: a later call does not walk the trip again unseen."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): [end]}
    with pytest.raises(SystemExit, match=f"the run D-0001 completed, but {why}"):
        walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002")
    assert len(scene.runner.calls) == 1 and lines(scene, "walks.jsonl") == []
    if ruled:
        assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 1
        assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 2
        (line,) = lines(scene, "walks.jsonl")
        assert [e["run"] for e in line["earlier"]] == folders(scene, "D-0001")[:1]


def test_rows_that_change_while_a_trip_is_walked_stop_the_command_and_give_no_walk(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("I24-0001"): [_rows_drawn_again]}
    with pytest.raises(SystemExit, match="the rows of mlI24 in the store changed while I24-0001 was walked"):
        walks_cmd(scene, "--trip", "I24-0001", "--trip", "I24-0002")
    assert len(scene.runner.calls) == 1 and lines(scene, "walks.jsonl") == []


def test_a_stop_file_ends_the_command_before_its_next_run(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): [lambda s: (s.out / W.STOP).write_text("")]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == W.OPEN_EXIT
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001"] and len(scene.runner.calls) == 1
    assert walks_cmd(scene, "--trip", "D-0002") == W.OPEN_EXIT and len(scene.runner.calls) == 1


def test_a_signal_ends_the_command_after_the_run_in_work_and_no_run_is_lost(scene, capsys):
    """SIGTERM while a trip is walked: the walk is let finish and gets its line, nothing more is started, the
    handlers of before are put back, and the next command starts as ever."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("a signal is handled in the main thread only")
    draw(scene, RULES_MARK, "the second draw")
    before = signal.getsignal(signal.SIGTERM)
    scene.runner.ends = {walk_ep("D-0001"): [lambda s: os.kill(os.getpid(), signal.SIGTERM)]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == W.OPEN_EXIT
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001"] and len(scene.runner.calls) == 1
    assert f"signal {int(signal.SIGTERM)} came: ended before D-0002" in capsys.readouterr().out
    assert signal.getsignal(signal.SIGTERM) is before
    assert walks_cmd(scene, "--trip", "D-0002") == 0 and len(scene.runner.calls) == 2


def test_a_run_of_the_episode_that_is_alive_is_seen_among_the_machine_s_processes():
    cell = W.Cell("x", "a_made_up_harness", "area_mlZZ-L0-test-4242", "a-setting")
    assert W.alive(cell) == []
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "run", "--harness",
                          "a_made_up_harness", "--episode", "area_mlZZ-L0-test-4242"])
    try:
        deadline = time.time() + 20
        while W.alive(cell) != [p.pid] and time.time() < deadline:
            time.sleep(0.05)
        assert W.alive(cell) == [p.pid]
        assert W.alive(cell._replace(episode="area_mlZZ-L0-test-4243")) == []
        assert W.alive(cell._replace(harness="another_harness")) == []
    finally:
        p.kill()
        p.wait()


def test_a_run_in_work_is_never_doubled(scene, monkeypatch, capsys):
    """A runner's process of the trip's episode that is alive, or a run folder without a record that was written
    just now, is a run in work: nothing is started for that trip, and the others go on. A folder without a record
    that is old is a run that died: its start is not known from a record, so it waits for the lead's ruling (exit 3,
    the folder named; review D, G9); ``--again`` answers it, the trip is walked, and its line names that folder as
    earlier and answered."""
    draw(scene, RULES_MARK, "the second draw")
    monkeypatch.setattr(W, "alive", lambda cell: [4242] if cell.name == "D-0001" else [])
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == W.OPEN_EXIT
    assert scene.runner.episodes() == [walk_ep("D-0002")]
    assert "D-0001: no walk (a run of its episode is alive (process 4242)" in capsys.readouterr().out
    monkeypatch.setattr(W, "alive", lambda cell: [])
    died = scene.experiments / "runs" / "oracle_route" / by_hand(scene, "D-0001", "no_record")  # its runner died
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    assert f"the run folder {died.name} has no record and was written in the last" in capsys.readouterr().out
    long_ago = time.time() - W.OPEN_FRESH_S - 5
    for f in (died, *died.iterdir()):
        os.utime(f, (long_ago, long_ago))
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    assert f"an earlier run of it gave no run that counts ({died.name}: it holds no record" in capsys.readouterr().out
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 2
    line = lines(scene, "walks.jsonl")[-1]
    assert line["earlier"] == [{"run": died.name, "status": None, "success": None}] and line["try"] == 1
    assert line["answered"] == [died.name]
    assert held(scene, ["D-0001", "D-0002"])["walks"]["D-0001"]["earlier"] == 1


def test_two_commands_never_work_in_one_folder_or_under_one_experiments_folder(scene):
    """A second command while the first walks a trip is refused, in the same OUT and in another OUT under the same
    experiments folder: two would make one run twice. A command's locks are let go at its end."""
    draw(scene, RULES_MARK, "the second draw")
    seen = []

    def second_command(s):
        for out in (s.out, s.tmp / "out2"):
            with pytest.raises(SystemExit) as refused:
                W.main(["walks", str(s.tmp / "tables"), str(out), "--machine", str(s.profile), "--trip", "D-0002"])
            seen.append(str(refused.value))

    scene.runner.ends = {walk_ep("D-0001"): [second_command]}
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    assert len(seen) == 2 and all("another command of this program works in" in why for why in seen)
    assert f"works in {scene.out} " in seen[0] and f"works in {scene.experiments} " in seen[1]
    assert scene.runner.episodes() == [walk_ep("D-0001")]
    assert walks_cmd(scene, "--trip", "D-0002") == 0 and len(scene.runner.calls) == 2


def test_a_walk_whose_command_died_before_its_line_is_read_from_its_folder_and_never_made_again(scene, monkeypatch):
    """The walk completed (it did not arrive) and the command died before the walks file got its line. The next
    call writes the line from the run's record and walks nothing: the first completed walk is the trip's walk."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails", "arrives"]}
    real = W.walk_line
    monkeypatch.setattr(W, "walk_line", lambda *a, **k: _die(None))
    with pytest.raises(KeyboardInterrupt):
        walks_cmd(scene, "--trip", "D-0001")
    monkeypatch.setattr(W, "walk_line", real)
    assert lines(scene, "walks.jsonl") == [] and [x["kind"] for x in tries(scene, "D-0001")] == ["start", "result"]
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert (line["arrived"], line["run"], line["try"]) == (False, folders(scene, "D-0001")[0], 1)
    assert set(line) == LINE_KEYS and sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]


def test_a_walk_whose_command_died_while_it_went_on_is_found_and_never_made_again(scene):
    """The command died while its run went on; the run completed (it did not arrive). The tries file holds the
    start alone. The next call finds the run's folder, writes its line from the record and walks nothing."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): [("fails", _die), "arrives"]}
    with pytest.raises(KeyboardInterrupt):
        walks_cmd(scene, "--trip", "D-0001")
    assert [x["kind"] for x in tries(scene, "D-0001")] == ["start"] and lines(scene, "walks.jsonl") == []
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert (line["arrived"], line["run"], line["try"]) == (False, folders(scene, "D-0001")[0], 1)
    found = tries(scene, "D-0001")[-1]
    assert (found["kind"], found["reading"], found["run"], found["success"]) == ("found", "run", line["run"], False)


def test_another_out_folder_cannot_walk_a_walked_trip_again(scene):
    """The once-only rule lives in the run folders, not in OUT: a command with another OUT finds the trip's walk
    and writes the same walk's line. The judging program takes either file, and each names the same run."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails", "arrives"]}
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    (first,) = lines(scene, "walks.jsonl")
    one = held(scene, ["D-0001"])
    scene.out = scene.tmp / "out2"
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (second,) = lines(scene, "walks.jsonl")
    assert (second["run"], second["arrived"], second["try"]) == (first["run"], False, 0)
    assert held(scene, ["D-0001"]) == one


def test_walks_of_other_code_in_the_folder_are_not_this_code_s_walks(scene):
    """OUT holds a walk made before a file that decides a walk changed. With the tables made again on the new
    commit, the command refuses that OUT before any run (the old walk is no walk of these tables); with an OUT of
    its own the trip is walked anew, and the old run's folder is nothing to it."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    _a_deciding_file_changed_since(scene)
    for a in scene.tables:                               # the tables made again on the new commit: other bytes
        scene.tables[a][0]["commit"] = scene.tables[a][0]["texts"] = scene.head
        scene.tables[a][0]["table_sha256"] = hashlib.sha256(f"again {a}".encode()).hexdigest()
    scene.tables_commit = scene.head
    with pytest.raises(SystemExit, match="holds walks that are not this code's .* give the command an OUT folder of "
                                         "its own"):
        walks_cmd(scene, "--trip", "D-0002")
    assert len(scene.runner.calls) == 1
    scene.out = scene.tmp / "out2"
    with pytest.raises(SystemExit, match="names other tables than the ones given"):      # the old tables' marker
        walks_cmd(scene, "--trip", "D-0001")
    scene.tables_dir = scene.tmp / "tables_again"        # tables made again are written in a folder of their own
    scene.tables_dir.mkdir()
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 2
    (line,) = lines(scene, "walks.jsonl")
    assert (line["commit"], line["earlier"], line["run"]) == (scene.head, [], folders(scene, "D-0001")[1])
    assert sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]


def test_a_run_from_another_start_than_the_row_s_is_no_run_of_the_trip(scene):
    """A run folder of the trip's episode that started elsewhere is a run of the row as an earlier draw had it: it
    is not the trip's walk, and the trip is walked from the start its row names now."""
    draw(scene, RULES_MARK, "the second draw")
    old = by_hand(scene, "D-0001", "other_start")
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] == folders(scene, "D-0001")[1] != old and line["earlier"] == []
    assert held(scene, ["D-0001"])["walks"]["D-0001"] == {
        "run": line["run"], "earlier": 0, "later": 0, "report_sha256": hashlib.sha256(
            (scene.experiments / "runs" / "oracle_route" / line["run"] / "report.json").read_bytes()).hexdigest()}


def test_the_judging_program_holds_every_line_to_its_run_s_record(scene):
    """``walks_held``: a line counts only when its run folder is there, is the trip's first completed sealed walk by
    this code, says what the record says, and names every earlier folder of the trip. A line written by hand, a
    verdict changed, a first walk dropped for a later one, a line taken out, an earlier ending hidden, and an
    area's walks in two scenes are refused, whatever folder the walks file lies in."""
    head = draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0002"): ["stall"], walk_ep("D-0003"): ["fails"]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002", "--trip", "D-0003") == W.OPEN_EXIT
    assert walks_cmd(scene, "--trip", "D-0002", "--again", "D-0002") == 0
    trips = ["D-0001", "D-0002", "D-0003", "D-0004"]
    good = lines(scene, "walks.jsonl")
    kept = held(scene, trips)
    assert sorted(kept["walks"]) == trips[:3] and kept["walks"]["D-0002"]["earlier"] == 1
    assert kept["scenes"] == {"area_mlD": {"world_sha256": WORLD, "stage_sha256": STAGE}}
    later = by_hand(scene, "D-0003")                     # a second walk of D-0003, which arrives: never counted
    assert held(scene, trips)["walks"]["D-0003"] == {**kept["walks"]["D-0003"], "later": 1}
    stalled, rows = folders(scene, "D-0002")[0], scene.tables["D"][0]["rows_sha256"]

    def spoiled(edit, drop=None, add=None):             # beside a copy of OUT's tries file: the lead's rulings
        folder = scene.tmp / f"spoiled_{len(list(scene.tmp.glob('spoiled_*')))}"
        folder.mkdir()
        shutil.copy(scene.out / "attempts.jsonl", folder / "attempts.jsonl")
        path = folder / "walks.jsonl"
        path.write_text("".join(json.dumps({**x, **edit.get(x["trip"], {})}) + "\n" for x in good
                                if x["trip"] != drop) + (json.dumps(add) + "\n" if add else ""))
        return path

    by_hand_line = {"trip": "D-0004", "arrived": True, "within_cap": True, "status": "COMPLETED", "own_venv": True,
                    "commit": head, "rows_sha256": rows, "run": "no such run"}
    assert J.read_walks(spoiled({}, add=by_hand_line))["D-0004"] == ("arrived", head, rows)   # its fields are in order
    for path, why in (
            (spoiled({}, add=by_hand_line), r"D-0004: the run its line names \(no such run\) is no run folder of this "
                                            "trip by this code there"),
            (spoiled({"D-0003": {"arrived": True}}), r"D-0003: its line does not say what its run's record says "
                                                     r"\(arrived\)"),
            (spoiled({"D-0001": {"within_cap": False}}), r"D-0001: its line does not say what its run's record says "
                                                         r"\(within_cap\)"),
            (spoiled({"D-0001": {"commit": scene.tables_commit}}), r"D-0001: its line does not say what its run's "
                                                                   r"record says \(commit\)"),
            (spoiled({"D-0003": {"run": later, "arrived": True}}), f"D-0003: its line names the run {later}, but the "
                                                                   "trip's first completed walk is .*: a trip is "
                                                                   "walked once, and its first walk counts"),
            (spoiled({}, drop="D-0003"), "D-0003: its completed walk .* is on disk and the walks file has no line "
                                         "of it"),
            (spoiled({"D-0002": {"earlier": []}}), "D-0002: its line names 0 run folders before its walk and 1 are "
                                                   f"there \\({stalled}\\)"),
            (spoiled({"D-0001": {"earlier": [{"run": "a folder that is not there"}]}}),
             "D-0001: its line names 1 run folders before its walk and 0 are there"),
            (spoiled({"D-0002": {"run": stalled}}), f"D-0002: the run its line names \\({stalled}\\) is no completed "
                                                    r"sealed walk \(it ended WATCHDOG_STALL\)")):
        with pytest.raises(SystemExit, match="the walks file is not what the run folders say: " + why):
            held(scene, trips, path)
    with pytest.raises(SystemExit, match="no folder of runs there"):
        J.walks_held(scene.out / "walks.jsonl", scene.tmp / "nowhere", scene.store, scene.tables_commit, trips)
    scene.runner.ends = {walk_ep("D-0004"): ["other_stage"]}
    assert walks_cmd(scene, "--trip", "D-0004") == 0
    with pytest.raises(SystemExit, match="area_mlD: its walks ran in 2 scenes, or name none"):
        held(scene, trips)


def test_a_cut_line_in_a_journal_is_refused_in_one_line(scene):
    """A write that was cut leaves a fragment: both programs refuse the file in one line and nothing is run; with
    the fragment taken out everything is as before."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    for name in ("attempts.jsonl", "walks.jsonl"):
        path = scene.out / name
        good = path.read_text()
        path.write_text(good + '{"trip": "D-00')
        with pytest.raises(SystemExit, match=rf"{name} line \d is no whole JSON line \(a write that was cut\?\)"):
            walks_cmd(scene, "--trip", "D-0002")
        if name == "walks.jsonl":
            with pytest.raises(SystemExit, match=r"walks.jsonl line 2 is no whole JSON line"):
                J.read_walks(path)
        path.write_text(good)
    assert len(scene.runner.calls) == 1
    assert walks_cmd(scene, "--trip", "D-0002") == 0 and len(scene.runner.calls) == 2


def judged(scene):
    """The scene after its walks: the final judgment in a file, every walk arrived."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene) == 0
    doc = J.assemble(scene.tables, J.read_walks(scene.out / "walks.jsonl"), store="the store", import_log="c" * 64)
    scene.judgment = scene.tmp / "judgment.json"
    scene.judgment.write_text(json.dumps(doc))
    scene.runner.calls.clear()
    scene.reader_out = scene.tmp / "reader"
    return doc


def reader_cmd(scene, *more):
    return W.main(["reader", str(scene.reader_out), "--machine", str(scene.profile), "--judgment",
                   str(scene.judgment), *more])


def test_the_reader_runs_every_trip_of_the_final_judgment_s_set_on_the_levels_named(scene):
    """The reference reader's runs: ``ideal_reader`` with the position told always and the text the arms are sent
    (map_reader=drawn), the exact maps unless other levels are named, all of L0 before L1, one counted run a cell.
    A run that did not arrive is the cell's run as much as one that did."""
    doc = judged(scene)
    trips = TS.derived_trip_set(doc)
    assert len(trips) == 35 and "D-0007" in trips and "D-0002" not in trips      # the set's rule: not every sound trip
    scene.runner.ends = {"area_mlD-L1-test-0007": ["simulator", "fails"]}
    assert reader_cmd(scene) == 0
    want = [W.TEST_EPISODE.format(area=TS.area(t), level=L, slot=TS.slot(t)) for L in ("L0", "L1") for t in trips]
    assert len(want) == 70 and scene.runner.episodes() == want[:42] + ["area_mlD-L1-test-0007"] + want[42:]
    assert want[42] == "area_mlD-L1-test-0007"                                   # its first try failed technically
    first = scene.runner.calls[0]
    assert first[:4] == [str(scene.repo / "mapnav"), "run", "--harness", "ideal_reader"]
    assert first[first.index("--setting") + 1] == "oracle-pose" and "--world" not in first
    assert first[first.index("--option") + 1] == "map_reader=drawn" and first[first.index("--purpose") + 1] == \
        "comparison"
    cells = W.lines_of(scene.reader_out / "reader.jsonl")
    assert [x["cell"] for x in cells] == [f"{t} {L}" for L in ("L0", "L1") for t in trips]
    assert all(set(x) == CELL_KEYS and x["plan_commit"] is None for x in cells)
    assert [(x["success"], x["try"], len(x["earlier"])) for x in cells if x["cell"] == "D-0007 L1"] == [(False, 2, 1)]
    assert sum(x["success"] for x in cells) == 69
    n = len(scene.runner.calls)
    assert reader_cmd(scene) == 0 and len(scene.runner.calls) == n                   # one counted run a cell
    scene.reader_out = scene.tmp / "reader2"             # another folder finds the cells' runs and makes none
    assert reader_cmd(scene, "--trip", trips[0]) == 0 and len(scene.runner.calls) == n
    assert [x["run"] for x in W.lines_of(scene.reader_out / "reader.jsonl")] == [
        x["run"] for x in cells if x["cell"].startswith(trips[0] + " ")]
    assert reader_cmd(scene, "--levels", "L2,L3,L4", "--trip", trips[0]) == 0
    assert scene.runner.episodes()[n:] == [W.TEST_EPISODE.format(area=TS.area(trips[0]), level=L,
                                                                 slot=TS.slot(trips[0])) for L in ("L2", "L3", "L4")]
    for levels in ("L0,L0", "L7", ""):
        with pytest.raises(SystemExit, match="--levels names"):
            reader_cmd(scene, "--levels", levels)
    with pytest.raises(SystemExit, match="not trips of the judgment's set: T1-0001"):
        reader_cmd(scene, "--trip", "T1-0001")


def test_the_reader_is_refused_on_a_judgment_that_is_not_final_or_not_this_checkout_s(scene):
    doc = judged(scene)
    open_doc = J.assemble(scene.tables, {}, store="the store", import_log="c" * 64)
    scene.judgment.write_text(json.dumps(open_doc))
    with pytest.raises(SystemExit, match="57 trips that pass the rules have no judged free walk: the judgment is not "
                                         "final"):
        reader_cmd(scene)
    scene.judgment.write_text(json.dumps({**doc, "schema": "another"}))
    with pytest.raises(SystemExit, match="the judgment table .*judgment.json: "):
        reader_cmd(scene)
    scene.judgment.write_text("{")
    with pytest.raises(SystemExit, match="cannot be read"):
        reader_cmd(scene)
    scene.judgment.write_text(json.dumps(doc))
    frozen = scene.tmp / "frozen_plan.json"              # a frozen plan that pins another commit than the checkout's
    frozen.write_text(json.dumps({"gates": {"commit": "f" * 40}}))
    with pytest.raises(SystemExit, match="pins the commit ffffffffffff and this checkout is at .*: the reference "
                                         "reader's runs are made on the commit the paid round runs on"):
        reader_cmd(scene, "--plan", str(frozen))
    draw(scene, {**RULES_MARK, "I24": [3]}, "a mark the judgment does not ask for")
    with pytest.raises(SystemExit, match="the manifests mark trips the judgment does not mark: I24-0003"):
        reader_cmd(scene)
    draw(scene, RULES_MARK, "the judgment's marks again")
    assert reader_cmd(scene, "--dry-run") == 0           # the marks drawn and drawn back: the judgment's code still
    _a_deciding_file_changed_since(scene)                # the runner's start script changed after the judgment
    with pytest.raises(SystemExit, match="files that may decide a walk differ between the commit the tables were "
                                         r"made on \(.*\) and the checkout's commit \(.*\): mapnav: the tables and"):
        reader_cmd(scene)
    _git(scene.repo, "reset", "-q", "--hard", "HEAD~1")
    scene.head = _git(scene.repo, "rev-parse", "HEAD")
    assert reader_cmd(scene, "--dry-run") == 0
    _rows_drawn_again(scene)
    with pytest.raises(SystemExit, match="mlI24: the store's rows are not the rows the judgment names"):
        reader_cmd(scene)
    assert scene.runner.calls == []


def closure_scene(scene, pairs=(("a-b", 30, "c1"), ("c-b", 31, "c1"), ("d-b", 32, "c2"))):
    """A made-up blocked-way arm in the scene's checkout: its plan, the area's manifest, the closure record and the
    closures' world files, committed. The world as mapped is 0...0, a world with a way closed 1...1."""
    repo = scene.repo
    worlds = repo / "data/mapladder/worlds/mlN02/closure_trips"
    worlds.mkdir(parents=True)
    closures = []
    for k, cid in enumerate(sorted({c for _, _, c in pairs}), 7):
        (worlds / f"{cid}.json").write_text(json.dumps({"closure": cid}))
        closures.append({"id": cid, "silent": {"level": f"L0s{k}"}, "world": {
            "file": f"data/mapladder/worlds/mlN02/closure_trips/{cid}.json",
            "sha256": hashlib.sha256((worlds / f"{cid}.json").read_bytes()).hexdigest()}})
    record = repo / "data/mapladder/closure_trips_mlN02.json"
    record.write_text(json.dumps({"closures": closures, "trips": [
        {"id": tid, "slot": slot, "closure": cid, "set": "test", "level": 0,
         "worlds": {"W0": {"world_sha256": "0" * 64}, "W_c": {"world_sha256": "1" * 64}}} for tid, slot, cid in pairs]}))
    (repo / "data/mapladder/area_mlN02.json").write_text(json.dumps({"closures": {
        "file": "data/mapladder/closure_trips_mlN02.json", "sha256": hashlib.sha256(record.read_bytes()).hexdigest()}}))
    (repo / "scripts").mkdir()
    (repo / W.PLAN).write_text(json.dumps({"trip_sets": {
        "main": {"episode": "area_ml{area}-{level}-test-{slot}", "trips": ["D-0001"]},
        "blocked": {"episode": "area_ml{area}-{level}-dev-{slot}", "closures": "N02", "with_silent_map": True,
                    "trip_ids": [tid for tid, _, _ in pairs]}}}))
    _git(repo, "add", "-A")
    _git(repo, "commit", "-q", "-m", "a made-up blocked-way arm")
    scene.head = _git(repo, "rev-parse", "HEAD")
    scene.closures_out = scene.tmp / "closures"
    return worlds, record


def closures_cmd(scene, *more):
    return W.main(["closures", str(scene.closures_out), "--machine", str(scene.profile), *more])


def test_the_blocked_way_cells_are_three_a_pair_and_a_blocked_cell_names_its_closure_s_world(scene):
    """The way drawn in the open world, the way left out in the open world, the way left out in the blocked world:
    the reference reader's three cells of a pair (it has no eyes, so the way drawn in the blocked world is no cell
    of it). The record is held to its manifest's pin and each world file to the record's. Two cells of a pair share
    their episode: each is told from the other by the world its record names."""
    worlds, record = closure_scene(scene)
    assert closures_cmd(scene) == 0
    got = [(a[a.index("--episode") + 1], a[a.index("--world") + 1] if "--world" in a else None)
           for a in scene.runner.calls]
    w1, w2 = (f"data/mapladder/worlds/mlN02/closure_trips/{c}.json" for c in ("c1", "c2"))
    assert got == [("area_mlN02-L0-dev-0030", None), ("area_mlN02-L0s7-dev-0030", None), ("area_mlN02-L0s7-dev-0030", w1),
                   ("area_mlN02-L0-dev-0031", None), ("area_mlN02-L0s7-dev-0031", None), ("area_mlN02-L0s7-dev-0031", w1),
                   ("area_mlN02-L0-dev-0032", None), ("area_mlN02-L0s8-dev-0032", None), ("area_mlN02-L0s8-dev-0032", w2)]
    assert all(a[a.index("--harness") + 1] == "ideal_reader" and a[a.index("--setting") + 1] == "oracle-pose"
               and a[a.index("--option") + 1] == "map_reader=drawn" for a in scene.runner.calls)
    cells = W.lines_of(scene.closures_out / "closures.jsonl")
    assert [x["cell"] for x in cells] == [
        f"{p} {said}" for p in ("a-b:c1", "c-b:c1", "d-b:c2") for said in ("drawn open", "left-out open",
                                                                         "left-out blocked")]
    assert [x["world_sha256"][0] for x in cells] == ["0", "0", "1"] * 3 and all(set(x) == CELL_KEYS for x in cells)
    assert len({x["run"] for x in cells}) == 9 and all(x["earlier"] == [] and x["later"] == [] for x in cells)
    assert closures_cmd(scene) == 0 and len(scene.runner.calls) == 9                 # one counted run a cell
    with pytest.raises(SystemExit, match="not pairs of the plan's blocked-way arm: a-b:c2"):
        closures_cmd(scene, "--pair", "a-b:c2")
    (worlds / "c2.json").write_text(json.dumps({"closure": "c2", "moved": True}))
    _git(scene.repo, "commit", "-q", "-am", "a world file that is not the record's")
    with pytest.raises(SystemExit, match="the world file of closure c2 is not the one its record pins"):
        closures_cmd(scene)
    record.write_text(record.read_text() + "\n")
    _git(scene.repo, "commit", "-q", "-am", "a record that is not the manifest's")
    with pytest.raises(SystemExit, match="is not the record the manifest pins"):
        closures_cmd(scene)
    assert len(scene.runner.calls) == 9


def test_a_blocked_way_cell_that_ran_in_another_world_is_no_run_of_it(scene):
    """The world file is held to its record before any run, and the run itself to the world its record names: a
    blocked cell whose run names another world than its closure's stops the command and gets no line."""
    closure_scene(scene)
    scene.runner.ends = {"area_mlN02-L0s7-dev-0030": ["arrives", "other_world"]}
    with pytest.raises(SystemExit, match="the run a-b:c1 left-out blocked completed, but it ran in the world "
                                         "999999999999, not in the cell's 111111111111"):
        closures_cmd(scene)
    assert [x["cell"] for x in W.lines_of(scene.closures_out / "closures.jsonl")] == ["a-b:c1 drawn open",
                                                                                      "a-b:c1 left-out open"]
    assert len(scene.runner.calls) == 3


def test_the_reference_runs_are_made_on_the_commit_the_plan_pins(scene, capsys):
    """The tracked plan cannot name its own commit; the frozen plan does. With a plan that pins a commit, the cells
    are run on that commit alone, and every line says so; with a plan that pins none the runs are a practice, and
    the command and every line say that."""
    closure_scene(scene)
    plan = json.loads((scene.repo / W.PLAN).read_text())
    frozen = scene.tmp / "frozen_plan.json"
    frozen.write_text(json.dumps({**plan, "gates": {"commit": "f" * 40}}))
    with pytest.raises(SystemExit, match="pins the commit ffffffffffff and this checkout is at .*: the blocked-way "
                                         "arm's reference runs are made on the commit the paid round runs on"):
        closures_cmd(scene, "--plan", str(frozen))
    assert scene.runner.calls == []
    assert closures_cmd(scene, "--pair", "a-b:c1") == 0
    assert "pins no commit yet: the blocked-way arm's reference runs made now are a practice" in capsys.readouterr().out
    frozen.write_text(json.dumps({**plan, "gates": {"commit": scene.head}}))
    assert closures_cmd(scene, "--plan", str(frozen), "--pair", "c-b:c1") == 0
    assert [x["plan_commit"] for x in W.lines_of(scene.closures_out / "closures.jsonl")] == [None] * 3 + \
        [scene.head] * 3


@pytest.mark.skipif(not os.environ.get("MAPNAV_STAGE1_PROFILE"),
                    reason="needs the store of record's machine profile (MAPNAV_STAGE1_PROFILE): its store holds the "
                           "practice building's rows")
def test_the_real_plan_s_blocked_way_arm_gives_three_cells_for_each_of_its_pairs():
    """The checkout's own plan and closure record, read here a second way (the record's own fields): every pair the
    plan names has its three cells, in the plan's order of pairs, on the pair's slot, the way left out on its
    closure's own silent level, the blocked cell in its closure's world, each held to the world its record names.
    The rows are read with the machine profile the test names (the store of record's, MAPNAV_STAGE1_PROFILE), never
    with the process's own: in a whole run the runner suite's ``no_machine_profile`` empties the default profile
    once one of its tests has run, and the rows were then read from that empty profile (the lead's H7)."""
    from mapnav_runner import areas, machine, truth
    profile = os.path.realpath(os.environ["MAPNAV_STAGE1_PROFILE"])
    plan = json.loads((ROOT / W.PLAN).read_text(encoding="utf-8"))
    sets = [ts for ts in plan["trip_sets"].values() if isinstance(ts, dict) and "closures" in ts]
    assert len(sets) == 1 and sets[0]["closures"] == "N02"
    manifest = json.loads((ROOT / TS.MANIFEST.format(area="N02")).read_text(encoding="utf-8"))
    record = json.loads((ROOT / manifest["closures"]["file"]).read_text(encoding="utf-8"))
    closures = {c["id"]: c for c in record["closures"]}
    by_id = {t["id"]: t for t in record["trips"]}
    cells = W.closure_cells(ROOT / W.PLAN, profile)
    assert len(cells) == 3 * len(sets[0]["trip_ids"]) and len({c.name for c in cells}) == len(cells)
    seen = {}
    areas.use_machine(machine.load(profile))             # the runner's rows, read with the profile named here
    for c in cells:
        pair, said = c.name.split(" ", 1)
        seen.setdefault(pair, []).append((said, c.episode, c.extra, c.world))
        assert (c.harness, c.setting, c.options, c.walk) == ("ideal_reader", "oracle-pose", (("map_reader", "drawn"),),
                                                             False)
        row = truth.episode(c.episode)["start"]             # each cell holds the start its row names
        assert c.start == (row["x"], row["y"], row["yaw_deg"])
    assert sorted(seen) == sorted(f"{i}:{by_id[i]['closure']}" for i in sets[0]["trip_ids"])
    option = ("--option", "map_reader=drawn")
    for pair, got in seen.items():
        t = by_id[pair.split(":")[0]]
        c = closures[t["closure"]]
        silent, slot = c["silent"]["level"], int(t["slot"])
        open_world, closed_world = t["worlds"]["W0"]["world_sha256"], t["worlds"]["W_c"]["world_sha256"]
        assert got == [("drawn open", f"area_mlN02-L0-dev-{slot:04d}", option, open_world),
                       ("left-out open", f"area_mlN02-{silent}-dev-{slot:04d}", option, open_world),
                       ("left-out blocked", f"area_mlN02-{silent}-dev-{slot:04d}",
                        (*option, "--world", c["world"]["file"]), closed_world)]
        assert silent != "L0" and (ROOT / c["world"]["file"]).is_file() and open_world != closed_world


def test_no_line_and_no_output_holds_a_name_or_a_request(scene, capsys):
    """Every made-up record holds a goal's name and a request. The walks' file, the cells' file, the tries' file
    and what the commands print hold trip ids, episode ids, endings and numbers."""
    judged(scene)
    scene.runner.ends = {"area_mlD-L0-test-0007": ["simulator", "method"]}
    assert reader_cmd(scene, "--trip", "D-0007", "--trip", "D-0008") == W.OPEN_EXIT
    said = capsys.readouterr()
    files = [p for folder in (scene.out, scene.reader_out) for p in folder.rglob("*") if p.is_file()]
    assert len(files) > 60 and {p.name for p in files} >= {"walks.jsonl", "attempts.jsonl", "reader.jsonl"}
    for text in [said.out, said.err] + [p.read_text() for p in files]:
        assert SECRET not in text and "walk to" not in text
    assert any(SECRET in p.read_text() for p in scene.experiments.rglob("report.json"))


# ----- a run is the cell's only as this program makes it, and the first is the first to start ----------------------
def folder_of(scene, run, harness="oracle_route"):
    return scene.experiments / "runs" / harness / run


@pytest.mark.parametrize("more, why", [
    (("--caps", json.dumps({"max_walk_m": 100.0})), r"\(caps, walk_cap_rule\)"),
    (("--body", "another_body"), r"\(body\)"),
    (("--budgets", json.dumps({"max_steps": 99999})), r"\(budgets\)"),
    (("--plugin", "made_up"), r"\(plugins\)"),
    (("--told-robot", "another_robot"), r"\(told_robot\)"),
    (("--option", "made_up=1"), r"its options are not the cell's \(made_up\)"),
])
def test_a_run_by_hand_made_otherwise_than_the_program_makes_it_is_no_run_of_the_trip(scene, more, why):
    """A run of the trip made by hand with a walk cap of its own (the runner then names no cap rule), other budgets,
    another body, a plug-in, a field the program does not set, or an option, is no run of the trip, whatever it
    walked: its record's config is held as a whole to the one the runner makes of the program's own command
    (``planned``). The trip is walked as the program walks it, its line names the cap table's cap, and the judging
    program takes that line and refuses one that names the run by hand."""
    draw(scene, RULES_MARK, "the second draw")
    hand = by_hand(scene, "D-0001", "over_cap", *more)    # 40 m: within a cap of 100 m, not within the table's 30 m
    got = W.reading(folder_of(scene, hand), W.walk_cell("D-0001", scene.store), W.Code(scene.head),
                    os.path.realpath(scene.profile))
    assert got["kind"] == "other" and re.search(why, got["why"])
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] != hand and line["walk_cap_m"] == CAP and line["earlier"] == [] and line["arrived"] is True
    assert sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]
    report = json.loads((folder_of(scene, hand) / "report.json").read_text())
    path = scene.tmp / "the_hand_run.jsonl"
    path.write_text(json.dumps({**line, "run": hand, "walk_cap_m": report["config"]["caps"]["max_walk_m"]}) + "\n")
    with pytest.raises(SystemExit, match=rf"D-0001: the run its line names \({hand}\) is no run folder of this trip"):
        held(scene, ["D-0001"], path)


def test_every_field_of_a_record_s_config_is_held_to_the_one_the_program_s_command_gives(scene):
    """The fields a run by hand may set otherwise (the review's list, by the runner's own names), and a field this
    program does not know (one a later runner adds): each one alone, in a sealed record, makes it no run of the
    trip. Only the run's name is its own."""
    draw(scene, RULES_MARK, "the second draw")
    run = by_hand(scene, "D-0001", "arrives")
    report = json.loads((folder_of(scene, run) / "report.json").read_text())
    cell, profile = W.walk_cell("D-0001", scene.store), os.path.realpath(scene.profile)
    assert W.cell_problems(report, cell, profile) == []
    assert W.cell_problems({**report, "config": {**report["config"], "run_name": "its own"}}, cell, profile) == []
    for key, value in (("caps", {"max_walk_m": 100.0}), ("walk_cap_rule", None), ("budgets", {"max_steps": 9}),
                       ("body", "another_body"), ("repeat", 3), ("rig", {"made_up": 1}), ("told_robot", "another"),
                       ("execution_rung", {"made_up": 1}), ("weather", {"name": "made_up"}),
                       ("harness_config", {"made_up": 1}), ("method_plugins", [{"module": "made_up"}]),
                       ("success_radius_m", 9.0), ("a_field_a_later_runner_adds", 1)):
        changed = {**report, "config": {**report["config"], key: value}}
        assert W.cell_problems(changed, cell, profile) == [
            f"its config is not the one this program's command gives the runner ({key})"], key


def test_a_run_folder_not_named_by_the_runner_s_rule_waits_for_the_lead_and_is_never_the_trip_s_walk(scene, capsys):
    """A folder is the trip's run only when the runner named it: ``<episode>-r0-<UTC time>``, the name its config and
    its manifest give, with a time its run started just after (the runner names a run, prepares it, waits for the
    GPU, then starts it). The first walk is the first to start by the runs' own records, never the first name. A run
    made later by hand and named as if it had run first is not the trip's walk: the first walk's line stands, and a
    new OUT writes that line again. A run by hand with a name of its own (``--name``) or another repeat, made before
    the trip's walk, waits for the lead's ruling: the trip is not walked unseen, and after ``--again`` its line names
    that folder as answered."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails"]}
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    first = lines(scene, "walks.jsonl")[0]["run"]
    early = f"{walk_ep('D-0001')}-r0-20200101T000000Z"
    assert by_hand(scene, "D-0001", "arrives", "--name", early) == early and early < first
    got = W.reading(folder_of(scene, early), W.walk_cell("D-0001", scene.store), W.Code(scene.head),
                    os.path.realpath(scene.profile))
    assert got["kind"] == "ruling" and "its name's time and its record's start are" in got["why"]
    assert held(scene, ["D-0001"])["walks"]["D-0001"]["later"] == 1                      # the first walk stands
    scene.out = scene.tmp / "out2"
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] == first and [e["run"] for e in line["later"]] == [early]
    own = by_hand(scene, "D-0002", "arrives", "--name", "a-name-of-its-own")
    other = by_hand(scene, "D-0003", "arrives", "--repeat", "1")
    assert other.startswith(walk_ep("D-0003") + "-r1-")
    capsys.readouterr()
    assert walks_cmd(scene, "--trip", "D-0002", "--trip", "D-0003") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    said = capsys.readouterr().out
    assert f"D-0002: no walk (an earlier run of it gave no run that counts ({own}: a run folder of this episode not " \
           "named by the runner's rule" in said and f"({other}: a run folder of this episode not named" in said
    assert walks_cmd(scene, "--trip", "D-0002", "--again", "D-0002") == 0 and len(scene.runner.calls) == 2
    line = lines(scene, "walks.jsonl")[-1]
    assert (line["trip"], line["answered"], [e["run"] for e in line["earlier"]]) == ("D-0002", [own], [own])
    assert sorted(held(scene, ["D-0001", "D-0002"])["walks"]) == ["D-0001", "D-0002"]


def test_a_walk_that_waits_for_the_lead_s_ruling_is_not_dropped_by_a_run_made_by_hand(scene, capsys):
    """A walk scored and then failed waits for the lead's ruling. A run of the trip made by hand after it, which
    arrives, does not end that wait: no line is written until the lead answers (``--again``). The line then names the
    folder the ruling answered (``answered``), and the judging program refuses a line that does not."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["scored_failed"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT
    scored = folders(scene, "D-0001")[0]
    by_hand(scene, "D-0001", "arrives")
    capsys.readouterr()
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and lines(scene, "walks.jsonl") == []
    assert f"D-0001: no walk (an earlier run of it gave no run that counts ({scored}: it ended FAILED)" in \
        capsys.readouterr().out
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["arrived"] is True and line["answered"] == [scored] and [e["run"] for e in line["earlier"]] == [scored]
    assert [x["answers"] for x in tries(scene, "D-0001") if x["kind"] == "again"] == [[scored]]
    assert sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]
    path = scene.tmp / "unanswered.jsonl"
    path.write_text(json.dumps({**line, "answered": []}) + "\n")
    with pytest.raises(SystemExit, match=f"D-0001: before its walk lie run folders whose ending waits for the lead's "
                                         f"ruling, and its line does not name them as answered.*\\({scored}\\)"):
        held(scene, ["D-0001"], path)


def test_the_walks_of_the_tables_are_made_in_one_experiments_folder_and_judged_from_it(scene):
    """The first walks command writes the walks marker beside the tables: the one experiments folder the walks are
    made in, and the store and the machine profile they read. A command with another experiments folder is refused
    before any run. The judging program refuses ``--runs`` of another folder, a line that names another, and a walks
    file with no marker beside the tables; so does the walks command an OUT with lines and no marker."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails", "arrives"]}
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    marker = scene.tmp / "tables" / W.MARKER
    mark = json.loads(marker.read_text())
    assert {k: mark[k] for k in ("experiments", "store", "profile", "commit")} == {
        "experiments": os.path.realpath(scene.experiments), "store": os.path.realpath(scene.store),
        "profile": os.path.realpath(scene.profile), "commit": scene.head}
    (line,) = lines(scene, "walks.jsonl")
    assert line["experiments"] == mark["experiments"]
    e2, p2 = scene.tmp / "experiments2", scene.tmp / "machine2.json"
    p2.write_text(json.dumps({"sealed_area_store": str(scene.store), "experiments": str(e2)}))
    with pytest.raises(SystemExit, match="the walks of these tables are made under .*experiments, .*; this command's "
                                         "experiments, profile, profile_sha256 differ: a trip is walked once"):
        W.main(["walks", str(scene.tmp / "tables"), str(scene.tmp / "out2"), "--machine", str(p2), "--trip", "D-0001"])
    assert len(scene.runner.calls) == 1 and not (e2 / "runs").exists() and marker.read_text() == json.dumps(
        mark, indent=1, sort_keys=True) + "\n"
    (e2 / "runs").mkdir(parents=True)
    with pytest.raises(SystemExit, match=f"--runs {e2} is not the experiments folder the walks were made under"):
        J.walks_held(scene.out / "walks.jsonl", e2, scene.store, scene.tables_commit, ["D-0001"],
                     tables=scene.tmp / "tables")
    elsewhere = scene.tmp / "elsewhere.jsonl"
    elsewhere.write_text(json.dumps({**line, "experiments": str(e2)}) + "\n")
    with pytest.raises(SystemExit, match=r"D-0001: its line does not say what its run's record says \(experiments\)"):
        held(scene, ["D-0001"], elsewhere)
    marker.rename(scene.tmp / "marker_away.json")
    with pytest.raises(SystemExit, match="no walks marker .*walks_marker.json: the first walks command writes it"):
        held(scene, ["D-0001"])
    with pytest.raises(SystemExit, match="walks.jsonl holds 1 walks and the tables have no walks marker"):
        walks_cmd(scene, "--trip", "D-0002")
    assert len(scene.runner.calls) == 1


def test_a_record_that_is_not_the_one_its_run_sealed_is_no_walk(scene):
    """Every record is held to its run's manifest (``run_manifest.verify``, the check ``./mapnav compare`` makes): a
    walk whose record was changed after its seal (here to "arrived", with its line) is refused by the judging
    program, and so is one whose manifest is gone. The walks program reads such a folder as an ending the lead rules
    on: it is never a walk, and the trip is not walked again unseen."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails"], walk_ep("D-0002"): ["fails"]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == 0
    one, two = lines(scene, "walks.jsonl")
    report = folder_of(scene, one["run"]) / "report.json"
    edited = json.loads(report.read_text())
    edited["evaluation"]["success"] = True
    report.write_text(json.dumps(edited))
    path = scene.tmp / "edited.jsonl"
    path.write_text(json.dumps({**one, "arrived": True}) + "\n" + json.dumps(two) + "\n")
    assert J.read_walks(path)["D-0001"][0] == "arrived"
    with pytest.raises(SystemExit, match=rf"D-0001: the run its line names \({one['run']}\) is no completed sealed "
                                         r"walk \(its record is not the one its run sealed \(.*changed"):
        held(scene, ["D-0001", "D-0002"], path)
    (folder_of(scene, two["run"]) / "manifest.json").unlink()
    with pytest.raises(SystemExit, match=rf"D-0002: the run its line names \({two['run']}\) is no completed sealed "
                                         r"walk \(its record is not the one its run sealed \(.*no manifest"):
        held(scene, ["D-0001", "D-0002"], path)
    scene.out = scene.tmp / "out2"                       # a new OUT: neither is a walk, both wait for the lead
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == W.OPEN_EXIT and len(scene.runner.calls) == 2
    assert lines(scene, "walks.jsonl") == []


def test_a_try_the_simulator_had_no_room_for_that_left_a_folder_is_named_in_the_line(scene):
    """The runner keeps a run's folder when the simulator found no room at its start (SIM_BUSY, exit 75): that try is
    no try, the command waits and tries again, and the walk's line names that folder among the earlier ones, as the
    folders say after the try. The judging program takes the line."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["busy_folder", "arrives"]}
    assert walks_cmd(scene, "--trip", "D-0001", "--tries", "1") == 0
    busy, walked = folders(scene, "D-0001")
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] == walked and line["earlier"] == [{"run": busy, "status": "SIM_BUSY", "success": None}]
    assert [x["kind"] for x in tries(scene, "D-0001")] == ["start", "busy", "start", "result"]
    assert scene.pauses == [W.BUSY_SLEEP_S] and held(scene, ["D-0001"])["walks"]["D-0001"]["earlier"] == 1


def test_a_run_that_started_first_while_the_command_s_run_waited_is_the_walk_and_the_command_stops(scene):
    """The command's runner waits for the GPU; meanwhile a run of the trip made by hand gets it, starts first and
    completes (it does not arrive). The command's own run then completes too (it arrives). The trip's walk is the run
    that started first (the folders, read again after every try, are the record): its line is written, and the
    command says that its own run is not the walk and stops, so that the lead looks at the two. The judging program
    takes the line."""
    draw(scene, RULES_MARK, "the second draw")
    hand = []
    scene.runner.ends = {walk_ep("D-0001"): [lambda s: hand.append(by_hand(s, "D-0001", "fails"))]}
    with pytest.raises(SystemExit, match=r"D-0001: the run this command made \(.*\) is not its first completed run: "
                                         f"{hand[0] if hand else '.*'} started first"):
        walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002")
    (line,) = lines(scene, "walks.jsonl")
    mine = [f for f in folders(scene, "D-0001") if f != hand[0]]
    assert mine[0] < hand[0]                             # its name is the earlier: the name is not the order
    assert (line["run"], line["arrived"], [e["run"] for e in line["later"]]) == (hand[0], False, mine)
    assert len(scene.runner.calls) == 1 and sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]


def test_a_practice_reference_run_of_another_commit_is_not_the_round_s(scene):
    """Runs made while the plan pinned no commit are a practice. Once the frozen plan pins a commit, only runs of
    that commit are the cells': the practice's runs, of an earlier commit in which only a document differs, are run
    again on the pinned commit, and every line names it."""
    closure_scene(scene)
    assert closures_cmd(scene, "--pair", "a-b:c1") == 0 and len(scene.runner.calls) == 3
    (scene.repo / "docs").mkdir(exist_ok=True)
    (scene.repo / "docs" / "a_note.md").write_text("a note\n")
    _git(scene.repo, "add", "-A")
    _git(scene.repo, "commit", "-q", "-m", "a document changed: the commit the plan pins")
    scene.head = _git(scene.repo, "rev-parse", "HEAD")
    frozen = scene.tmp / "frozen_plan.json"
    frozen.write_text(json.dumps({**json.loads((scene.repo / W.PLAN).read_text()), "gates": {"commit": scene.head}}))
    scene.closures_out = scene.tmp / "closures_of_the_round"
    assert closures_cmd(scene, "--plan", str(frozen), "--pair", "a-b:c1") == 0 and len(scene.runner.calls) == 6
    cells = W.lines_of(scene.closures_out / "closures.jsonl")
    assert len(cells) == 3 and {(x["commit"], x["plan_commit"]) for x in cells} == {(scene.head, scene.head)}
    assert all(x["earlier"] == [] for x in cells)        # the practice's runs are nothing to the round's cells


def test_a_walk_on_a_branch_is_no_run_of_the_walks_code_and_a_judging_checkout_must_be_of_the_tables_code(scene):
    """Both programs read a run as the walks' code against the commit the walks marker names (review D, G6). A walk
    made on a branch from the tables' commit (only a note differs) is no run of that code for either: the walks
    program walks the trip, and the judging program takes that line. A judging checkout whose commit has a file that
    may decide a walk changed since the tables' is refused: it plans the configs the runs are held to."""
    head = draw(scene, RULES_MARK, "the second draw")
    _git(scene.repo, "checkout", "-q", "-b", "side", scene.tables_commit)
    (scene.repo / "a_note.md").write_text("a note\n")
    _git(scene.repo, "add", "a_note.md")
    _git(scene.repo, "commit", "-q", "-m", "a note on a branch from the tables' commit")
    scene.head = side = _git(scene.repo, "rev-parse", "HEAD")
    _git(scene.repo, "checkout", "-q", "-")
    first = by_hand(scene, "D-0001", "fails")            # a walk on the branch's commit
    scene.head = head
    assert W.Code(head).same(side) is False
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] != first and line["earlier"] == []
    kept = held(scene, ["D-0001"])
    assert kept["read_with"] == head and kept["walks"]["D-0001"]["run"] == line["run"]
    _a_deciding_file_changed_since(scene)
    with pytest.raises(SystemExit, match="this checkout's commit .* is not the tables' commit .*, nor a later one of "
                                         "its history in which no file that may decide a walk differs"):
        held(scene, ["D-0001"])


def test_a_command_reads_its_journals_under_its_lock_and_a_trip_has_one_line(scene, monkeypatch):
    """A command takes its locks before it reads what is left to do: a command that ended just before them leaves
    the next one nothing to do twice, so a trip never gets a second line, and a cell neither. A trip that has a line
    when the loop comes to it is passed over. A walks file with two lines of one trip is refused by both programs."""
    draw(scene, RULES_MARK, "the second draw")
    real, seen = W.one_command, []

    @contextlib.contextmanager
    def after_another(out, experiments):
        if not seen:
            seen.append(out)                             # another command runs to its end just now
            assert walks_cmd(scene, "--trip", "D-0001") == 0
        with real(out, experiments):
            yield

    monkeypatch.setattr(W, "one_command", after_another)
    with pytest.raises(SystemExit, match=r"D-0001: it has its walk \(a trip is walked once\)"):
        walks_cmd(scene, "--trip", "D-0001")
    monkeypatch.setattr(W, "one_command", real)
    (line,) = lines(scene, "walks.jsonl")

    def write_d3(s):                                     # a line of D-0003 appears while D-0002 is walked
        add = {**line, "trip": "D-0003", "run": "made up"}
        with open(s.out / "walks.jsonl", "a") as f:
            f.write(json.dumps(add) + "\n")

    scene.runner.ends = {walk_ep("D-0002"): [write_d3]}
    assert walks_cmd(scene, "--trip", "D-0002", "--trip", "D-0003") == 0
    assert scene.runner.episodes() == [walk_ep("D-0001"), walk_ep("D-0002")]
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001", "D-0003", "D-0002"]
    twice = scene.out / "walks.jsonl"
    twice.write_text(twice.read_text() + json.dumps(line) + "\n")
    for read in (lambda: J.read_walks(twice), lambda: walks_cmd(scene, "--trip", "D-0004")):
        with pytest.raises(SystemExit, match="line 4: a second walk of D-0001"):
            read()
    closure_scene(scene)                                 # the reference runs: the journal is read under the lock too
    monkeypatch.setattr(W, "one_command", after_closures(scene, real))
    assert closures_cmd(scene, "--pair", "a-b:c1") == 0 and len(scene.runner.calls) == 5
    assert [x["cell"] for x in W.lines_of(scene.closures_out / "closures.jsonl")] == [
        f"a-b:c1 {said}" for said in ("drawn open", "left-out open", "left-out blocked")]


def after_closures(scene, real):
    seen = []

    @contextlib.contextmanager
    def lock(out, experiments):
        if not seen:
            seen.append(out)
            assert closures_cmd(scene, "--pair", "a-b:c1") == 0
        with real(out, experiments):
            yield
    return lock


def test_the_tries_for_a_technical_cause_are_counted_from_the_run_folders_whatever_the_out(scene, capsys):
    """Three tries that ended for a technical cause use up the bound for the trip, not for one OUT: a command with
    another OUT finds their folders and starts no fourth. The lead's ruling (``--again``) answers those folders; the
    line names them as answered."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["simulator"] * 4 + ["arrives"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 3
    scene.out = scene.tmp / "out2"
    capsys.readouterr()
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 3
    assert "D-0001: no walk (3 tries of it left no record or ended for a technical cause" in capsys.readouterr().out
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 5
    spent = folders(scene, "D-0001")
    (again,) = [x for x in tries(scene, "D-0001") if x["kind"] == "again"]
    assert again["answers"] == spent[:3]
    (line,) = lines(scene, "walks.jsonl")
    assert [e["run"] for e in line["earlier"]] == spent[:4] and line["answered"] == spent[:3]
    assert sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]


def test_a_blocked_way_cell_holds_the_start_its_row_names(scene):
    """Each of the three cells of a pair holds the start its row names, as the runner reads the row: a run of the
    cell from another start is no run of it, and the cell is run."""
    closure_scene(scene)
    cells = W.closure_cells(scene.repo / W.PLAN)
    assert all(c.start == W.episode_start(c.episode) for c in cells) and cells[0].start is not None
    scene.runner.ends = {cells[0].episode: ["other_start"]}
    scene.runner(W.run_argv(cells[0], os.path.realpath(scene.profile), 0), scene.tmp / "hand.log", {})
    scene.runner.calls.pop()
    (hand,) = (scene.experiments / "runs" / "ideal_reader").iterdir()
    assert closures_cmd(scene, "--pair", "a-b:c1") == 0 and len(scene.runner.calls) == 3
    assert W.lines_of(scene.closures_out / "closures.jsonl")[0]["run"] != hand.name


def test_a_reader_cell_holds_the_base_world_and_its_options_as_a_whole(scene):
    """A reader's cell holds the world a run is made in when no world file is named, and its options as a whole: a
    run by hand in another world, or with an option more, is no run of the cell, and the cell is run."""
    doc = judged(scene)
    t = TS.derived_trip_set(doc)[0]
    episode = W.TEST_EPISODE.format(area=TS.area(t), level="L0", slot=TS.slot(t))
    for more in (("--world", "data/another_world.json"), ("--option", "extra=1")):
        cell = W.Cell(f"{t} L0", W.READER, episode, W.READER_SETTING, W.READER_OPTIONS + more, W.READER_RECORD)
        scene.runner(W.run_argv(cell, os.path.realpath(scene.profile), 0), scene.tmp / "hand.log", {})
        scene.runner.calls.pop()
    assert reader_cmd(scene, "--trip", t, "--levels", "L0") == 0 and len(scene.runner.calls) == 1
    (x,) = W.lines_of(scene.reader_out / "reader.jsonl")
    assert x["world_sha256"] == WORLD and x["earlier"] == [] and x["run"] == sorted(
        f.name for f in (scene.experiments / "runs" / "ideal_reader").iterdir())[-1]


def test_a_run_started_with_flag_equals_value_is_seen_alive():
    """The runner's parser takes ``--episode X`` and ``--episode=X``: a run started either way is seen."""
    cell = W.Cell("x", "a_made_up_harness", "area_mlZZ-L0-test-4243", "a-setting")
    p = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(120)", "run",
                          "--harness=a_made_up_harness", "--episode=area_mlZZ-L0-test-4243"])
    try:
        deadline = time.time() + 20
        while W.alive(cell) != [p.pid] and time.time() < deadline:
            time.sleep(0.05)
        assert W.alive(cell) == [p.pid] and W.alive(cell._replace(episode="area_mlZZ-L0-test-4244")) == []
    finally:
        p.kill()
        p.wait()


def test_the_table_command_names_its_folders_and_refuses_a_store_that_is_no_folder(scene):
    """The judging program's usage names ``--runs EXPERIMENTS`` and ``--store FOLDER``; a store that is no folder is
    refused in one line, by the command and by ``walks_held``."""
    assert "table OUT --walks WALKS --runs EXPERIMENTS --store FOLDER --write FILE" in J.__doc__
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    with pytest.raises(SystemExit, match="--store store_of_record: no such folder"):
        J.walks_held(scene.out / "walks.jsonl", scene.experiments, "store_of_record", scene.tables_commit,
                     ["D-0001"], tables=scene.tmp / "tables")
    with pytest.raises(SystemExit, match="--store store_of_record: no such folder"):
        J.main(f"table {scene.tmp / 'tables'} --walks {scene.out / 'walks.jsonl'} --runs {scene.experiments} "
               f"--store store_of_record --write {scene.tmp / 'j.json'}".split())


# ----- the review's checks of what the other tests did not hold --------------------------------------------------
def test_of_two_completed_walks_on_disk_the_first_to_start_is_the_trip_s_walk(scene):
    draw(scene, RULES_MARK, "the second draw")
    first, second = by_hand(scene, "D-0001", "fails"), by_hand(scene, "D-0001", "arrives")
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and scene.runner.calls == []
    (line,) = lines(scene, "walks.jsonl")
    assert (line["run"], line["arrived"], [x["run"] for x in line["later"]]) == (first, False, [second])
    assert sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]


def test_a_completed_walk_whose_record_does_not_say_how_far_it_walked_waits_for_the_lead(scene):
    """A walk's verdict needs its length and its cap: a completed walk whose record lacks the length is no walk; the
    command stops (every later run would lack it too), and the trip waits for the lead's ruling."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["no_length"]}
    with pytest.raises(SystemExit, match="the run D-0001 completed, but its record does not say how far it walked or "
                                         "its cap: no line is written"):
        walks_cmd(scene, "--trip", "D-0001")
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    assert lines(scene, "walks.jsonl") == []


def test_a_ruling_answered_by_again_is_not_asked_for_again(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["method", ("simulator", lambda s: (s.out / W.STOP).write_text("")),
                                             "arrives"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT                        # a ruling
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == W.OPEN_EXIT   # answered; a technical try
    (scene.out / W.STOP).unlink()
    assert walks_cmd(scene, "--trip", "D-0001") == 0                                  # goes on without --again
    assert len(scene.runner.calls) == 3 and [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001"]


def test_a_stop_file_made_during_a_technical_try_ends_the_command_before_the_next_try(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): [("simulator", lambda s: (s.out / W.STOP).write_text("")), "arrives"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT
    assert len(scene.runner.calls) == 1 and lines(scene, "walks.jsonl") == []


def test_refusals_with_a_run_between_them_are_not_three_in_a_row(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["refused"], walk_ep("D-0003"): ["refused"],
                         walk_ep("D-0004"): ["refused"]}
    assert walks_cmd(scene, *[x for t in ("D-0001", "D-0002", "D-0003", "D-0004") for x in ("--trip", t)]) \
        == W.OPEN_EXIT
    assert len(scene.runner.calls) == 4


def test_runs_not_completed_with_a_found_walk_between_them_are_not_three_in_a_row(scene):
    draw(scene, RULES_MARK, "the second draw")
    by_hand(scene, "D-0002", "arrives")
    scene.runner.ends = {walk_ep(t): ["method"] for t in ("D-0001", "D-0003", "D-0004")}
    assert walks_cmd(scene, *[x for t in ("D-0001", "D-0002", "D-0003", "D-0004") for x in ("--trip", t)]) \
        == W.OPEN_EXIT
    assert len(scene.runner.calls) == 3


def test_the_table_refuses_a_walks_file_that_lost_the_line_of_a_walked_trip(scene):
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails"]}
    assert walks_cmd(scene) == 0
    walks = scene.out / "walks.jsonl"
    walks.write_text("".join(json.dumps(x) + "\n" for x in lines(scene, "walks.jsonl") if x["trip"] != "D-0001"))
    tables = scene.tmp / "tables"
    for a in J.AREAS:
        (tables / f"imports_{a}.json").write_text("{}\n")
    written = scene.tmp / "judgment.json"
    typed = f"table {tables} --walks {walks} --runs {scene.experiments} --store {scene.store}"
    with pytest.raises(SystemExit, match=r"1 trips that pass the rules have no judged walk \(D-0001\): the judgment "
                                         "is not final, and nothing is written"):
        J.main([*typed.split(), "--write", str(written)])
    with pytest.raises(SystemExit, match="D-0001: its completed walk .* is on disk and the walks file has no line"):
        J.main([*typed.split(), "--write", str(written), "--not-final"])
    assert not written.exists() and not written.with_name("judgment_import_log.json").exists()


def _child(done, sleep_s):
    return [sys.executable, "-c",
            f"import time, pathlib; time.sleep({sleep_s}); pathlib.Path({str(done)!r}).write_text('x')"]


def test_a_first_signal_lets_the_runner_s_process_finish_and_a_second_stops_it(tmp_path):
    """A real child process stands for the runner; only this test's own process and its child are signalled."""
    if threading.current_thread() is not threading.main_thread():
        pytest.skip("a signal is handled in the main thread only")
    me = os.getpid()
    done = tmp_path / "done1"
    timer = threading.Timer(0.5, lambda: os.kill(me, signal.SIGTERM))
    with W.signals_noted():
        timer.start()
        rc = W.launch(_child(done, 2.0), tmp_path / "log1", dict(os.environ))
        asked = W.Stop.asked
    assert (rc, asked, done.exists()) == (0, signal.SIGTERM, True)          # the run in work finished
    done = tmp_path / "done2"
    timers = [threading.Timer(t, lambda: os.kill(me, signal.SIGTERM)) for t in (0.5, 1.0)]
    with W.signals_noted():
        for t in timers:
            t.start()
        rc = W.launch(_child(done, 4.0), tmp_path / "log2", dict(os.environ))
    assert (rc, done.exists()) == (-signal.SIGTERM, False)                  # the second signal stopped it


def test_the_runner_runs_in_a_session_of_its_own(tmp_path, monkeypatch):
    """A Ctrl-C at the terminal goes to the terminal's process group: the runner is not in it."""
    seen, real = {}, W.subprocess.Popen

    class Popen(real):
        def __init__(self, *a, **k):
            super().__init__(*a, **k)
            seen["sid"], seen["mine"] = os.getsid(self.pid), os.getsid(0)

    monkeypatch.setattr(W.subprocess, "Popen", Popen)
    assert W.launch([sys.executable, "-c", "import time; time.sleep(0.3)"], tmp_path / "log", dict(os.environ)) == 0
    assert seen["sid"] != seen["mine"]


# ----- the real runner ---------------------------------------------------------------------------------------------
@pytest.mark.skipif(not (os.environ.get("MAPNAV_STAGE1_PROFILE") and os.environ.get("MAPNAV_MARKS_STORE")),
                    reason="needs a sealed areas folder (MAPNAV_MARKS_STORE) and its machine profile")
def test_the_run_the_program_plans_is_the_runner_s_own_and_nothing_is_started(tmp_path):
    """``planned`` asks the checkout's runner, in this process, what it records for the program's command line: the
    walk cap is the cap table's for the row (and a cap given by hand has no rule), and nothing is started: no run
    folder is made."""
    from mapnav_eval.run_config import WALK_CAP_RULES
    profile = tmp_path / "machine.json"
    doc = json.loads(Path(os.environ["MAPNAV_STAGE1_PROFILE"]).read_text())
    profile.write_text(json.dumps({**doc, "experiments": str(tmp_path / "experiments")}))
    store = Path(D.profile_store(str(profile)))
    trip = next(f"{a}-{int(r['slot']):04d}" for a in TS.AREAS for r in TS.rows_of(
        (store / TS.ROWS_FILE.format(area=a)).read_bytes()) if r.get("map_level") == "L0" and not r.get(TS.NOT_SOUND))
    cell = W.walk_cell(trip, store)
    plan = W.planned(cell, os.path.realpath(profile))
    config = plan["config"]
    assert "run_name" not in config and (config["design"], config["episode_id"], config["setting"]) == (
        "oracle_route", cell.episode, "oracle-route")
    assert (config["purpose"], config["mode"], config["body"], config["repeat"], config["options"]) == (
        "comparison", "full", "capsule", 0, {})
    assert config["walk_cap_rule"] in WALK_CAP_RULES and config["caps"]["max_walk_m"] > 0     # the cap table's
    assert plan["machine_profile"] == os.path.realpath(profile) and plan["config_sha256"]
    own = W.planned(cell._replace(extra=("--caps", json.dumps({"max_walk_m": 100.0}))), os.path.realpath(profile))
    assert own["config"]["walk_cap_rule"] is None and own["config"]["caps"]["max_walk_m"] == 100.0
    assert not (tmp_path / "experiments" / "runs").exists()


# ----- review D (reports/W11_walks_third_read.md): the lead's rulings G1 to G13 -------------------------------------
def table_cmd(scene, walks=None, *more):
    """The judging program's table command on the scene's tables, as typed at a shell (``--write`` judgment.json)."""
    for a in J.AREAS:
        (scene.tables_dir / f"imports_{a}.json").write_text("{}\n")
    typed = f"table {scene.tables_dir} --walks {walks or scene.out / 'walks.jsonl'} --runs {scene.experiments} " \
            f"--store {scene.store} --write {scene.tmp / 'judgment.json'}"
    return J.main([*typed.split(), *more])


def import_record(scene):
    return json.loads((scene.tmp / "judgment_import_log.json").read_text())["walks"]


def hand_line(scene, trip, run):
    """The line the walks program would write for ``trip`` from the run folder ``run`` (``walk_line``), by hand."""
    folder = folder_of(scene, run)
    end = {"report": json.loads((folder / "report.json").read_text()), "folder": folder, "wall_s": 1.0,
           "experiments": os.path.realpath(scene.experiments), "earlier": [], "answered": [], "later": []}
    return W.walk_line(trip, end, TS.judged_rows_sha256(rows_file(scene, TS.area(trip)).read_bytes()), 1)


def test_a_run_a_time_limit_ended_is_no_verdict_and_every_line_names_the_method_s_own_time(scene, capsys):
    """Review D, G1. A completed walk that the walker's own time limit ended (its result's termination
    ``wall_budget``), and one the runner's limit ended (``method_wall_timeout``, WALL_TIMEOUT), tell how fast the
    machine was, not how the trip went: no line, the lead rules on them (exit 3), a later call does not start them
    again, ``--again`` does. A step budget's end is a verdict. Every line names the method's own time and its
    limit, a walk that used more than 60 % of its limit is warned of (a dry run says so too), and the judging
    program refuses a line that names a run a time limit ended."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["wall_budget"], walk_ep("D-0002"): ["runner_timeout"],
                         walk_ep("D-0003"): ["step_budget"], walk_ep("D-0004"): ["slow"]}
    trips = [x for t in ("D-0001", "D-0002", "D-0003", "D-0004") for x in ("--trip", t)]
    assert walks_cmd(scene, *trips) == W.OPEN_EXIT and len(scene.runner.calls) == 4
    out = capsys.readouterr().out
    limited = folders(scene, "D-0001")[0]
    assert "D-0001: no walk (the walker's own time limit ended it after 1000.4 s of 1000.0 s: the machine's pace, " \
           "not the trip: the lead of the repair rules on it (then --again))" in out
    assert "D-0002: no walk (the runner's time limit ended it (WALL_TIMEOUT): the machine's pace, not the trip" in out
    assert "D-0004: warning: its method used 757.0 s of its own time limit of 1000.0 s (76%)" in out
    assert "D-0003: warning" not in out
    by_trip = {x["trip"]: x for x in lines(scene, "walks.jsonl")}
    assert sorted(by_trip) == ["D-0003", "D-0004"] and all(set(x) == LINE_KEYS for x in by_trip.values())
    assert (by_trip["D-0003"]["arrived"], by_trip["D-0003"]["end_reason"]) == (False, "step_budget")
    assert [(by_trip[t]["method_wall_s"], by_trip[t]["method_max_wall_s"]) for t in ("D-0003", "D-0004")] == [
        (120.0, 1000.0), (757.0, 1000.0)]
    (ended,) = [x for x in tries(scene, "D-0001") if x["kind"] != "start"]
    assert ended["kind"] == "method" and ended["problems"][0].startswith("the walker's own time limit ended it")
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == W.OPEN_EXIT and len(scene.runner.calls) == 4
    assert f"({limited}: the walker's own time limit ended it after 1000.4 s" in capsys.readouterr().out
    by_hand_file = scene.tmp / "by_hand" / "walks.jsonl"
    by_hand_file.parent.mkdir()
    by_hand_file.write_text("".join(json.dumps(x) + "\n" for x in [*by_trip.values(), hand_line(scene, "D-0001",
                                                                                                    limited)]))
    refused = rf"D-0001: the run its line names \({limited}\) is no completed sealed walk \(the walker's own time limit"
    with pytest.raises(SystemExit, match=refused):
        held(scene, ["D-0001", "D-0003", "D-0004"], by_hand_file)
    with pytest.raises(SystemExit, match=refused):
        table_cmd(scene, by_hand_file, "--not-final")
    assert not (scene.tmp / "judgment.json").exists()
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 5
    line = lines(scene, "walks.jsonl")[-1]
    assert (line["trip"], line["arrived"], line["answered"], [e["run"] for e in line["earlier"]]) == (
        "D-0001", True, [limited], [limited])
    assert sorted(held(scene, ["D-0001", "D-0003", "D-0004"])["walks"]) == ["D-0001", "D-0003", "D-0004"]
    scene.out = scene.tmp / "out_dry"                    # a dry run says what it would write, and writes nothing
    capsys.readouterr()
    assert walks_cmd(scene, "--dry-run", "--trip", "D-0004") == 0 and not scene.out.exists()
    said = capsys.readouterr().out
    assert f"D-0004: not started (its run {by_trip['D-0004']['run']} is there: arrived, 10.0 m of a cap of 30.0 m; " \
           "its method's own time 757.0 s of its limit 1000.0 s)" in said
    assert "D-0004: warning: its method used 757.0 s of its own time limit of 1000.0 s (76%)" in said


@pytest.mark.parametrize("report, limit", [
    ({"method_result": {"max_wall_s": 777.0}, "config": {"caps": {"max_wall_s": 888.0}}}, 777.0),
    ({"method_result": {"wall_s": 5.0}, "config": {"caps": {"max_wall_s": 888}}}, 888.0),
    ({"method_result": None, "config": {"caps": {"max_wall_s": 888.0}}}, 888.0),
    ({"method_result": {}, "config": {"caps": {}}}, None),
    ({"config": "not a config"}, None),
])
def test_the_method_s_time_limit_is_read_from_the_run_s_own_record(report, limit):
    """Review D, G1 with the lead's fw-70 notice: the walker's own limit is its result's ``max_wall_s``, else the
    record's cap (``config.caps.max_wall_s``); the program holds no number of its own for it."""
    assert W.method_limit(report) == limit
    ended = {**report, "method_result": {**(report.get("method_result") or {}), "termination": "wall_budget",
                                         "wall_s": 999.5}}
    said = W.time_limit(ended)
    assert said.startswith("the method's own time limit ended it ")
    assert (f"after 999.5 s of {limit:.1f} s" in said) if limit else "does not say after how long" in said


def test_the_judgment_of_the_rules_alone_gives_the_second_draw_s_marks_before_the_first_walks_command(scene, capsys):
    """The lead's ruling of 19 Dec on review D's G4: the second draw is made by documented commands. Before the first
    walks command (no walks marker, no walks file, no run folder), ``table --rules-alone`` writes the judgment of
    the rules alone: it judges no walk, it is not final and says so, and its import record says so. ``trip_set.py
    marks FILE --second-draw`` prints its marks, the ones the walks program asks the manifests for before the first
    walk; without --second-draw the marks command refuses it. Drawn, they let the first walks command start. The
    table command takes --rules-alone without --walks and --runs, and needs both without it."""
    for a in J.AREAS:
        (scene.tables_dir / f"imports_{a}.json").write_text("{}\n")
    tables, written = str(scene.tables_dir), scene.tmp / "rules_alone.json"
    typed = f"table {tables} --store {scene.store} --write {written}".split()
    for more, said in ((["--walks", str(scene.tmp / "w.jsonl")], "--rules-alone reads no walk: give no --walks"),
                       (["--runs", str(scene.experiments)], "--rules-alone reads no walk: give no --runs"),
                       ([], None)):
        with pytest.raises(SystemExit):
            J.main([*typed, *more, "--rules-alone"] if said else typed)
        assert (said or "needs --walks WALKS and --runs EXPERIMENTS, or --rules-alone") in capsys.readouterr().err
    assert not written.exists() and not (scene.tables_dir / W.MARKER).exists()
    assert J.main([*typed, "--rules-alone"]) == 0
    doc = json.loads(written.read_text())
    waiting = TS.unjudged_walks(doc)
    assert waiting and doc["walks_heads"] == [] and all(t["free_walk"] is None for t in doc["trips"].values())
    assert capsys.readouterr().out.startswith(f"RULES ALONE: no walk was read, and {len(waiting)} trips that pass the "
                                              "rules wait for their walk: this judgment is not final")
    record = json.loads((scene.tmp / "rules_alone_import_log.json").read_text())["walks"]
    assert record == {"rules_alone": J.RULES_ALONE, "head": doc["head"], "final": False, "unjudged_walks": waiting}
    assert not (scene.tables_dir / W.MARKER).exists() and scene.runner.calls == []
    assert TS.main(["marks", str(written)]) == 1 and "is not final" in capsys.readouterr().err
    assert TS.main(["marks", str(written), "--second-draw"]) == 0
    drawn = {a: [m["slot"] for m in ms] for a, ms in json.loads(capsys.readouterr().out).items() if ms}
    assert drawn == RULES_MARK
    with pytest.raises(SystemExit, match="The second draw comes before the walks"):
        walks_cmd(scene, "--trip", "D-0001")
    draw(scene, drawn, "the second draw, from the judgment of the rules alone")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0001"]


def test_a_reference_run_a_time_limit_ended_gives_no_line_and_waits_for_the_lead(scene, capsys):
    """Review D, G1, for the reference reader: the same rule as the walks."""
    doc = judged(scene)
    trip = TS.derived_trip_set(doc)[0]
    scene.runner.ends = {W.TEST_EPISODE.format(area=TS.area(trip), level="L0", slot=TS.slot(trip)): ["wall_budget"]}
    capsys.readouterr()
    assert reader_cmd(scene, "--trip", trip, "--levels", "L0") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    assert "the reference reader's own time limit ended it after 1000.4 s of 1000.0 s" in capsys.readouterr().out
    assert W.lines_of(scene.reader_out / "reader.jsonl") == []
    assert reader_cmd(scene, "--trip", trip, "--levels", "L0") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    assert reader_cmd(scene, "--trip", trip, "--levels", "L0", "--again", f"{trip} L0") == 0
    (line,) = W.lines_of(scene.reader_out / "reader.jsonl")
    assert line["success"] is True and len(line["earlier"]) == 1 and line["method_max_wall_s"] == METHOD_MAX_WALL_S


def test_the_walks_marker_binds_the_walks_to_the_six_tables_by_sha256(scene, capsys):
    """Review D, G2. The marker names the six tables by sha256; both programs refuse it beside other tables (it is
    never written over). The import record names the marker by sha256, its experiments folder and the tables'
    sha256. A copy of the tables in another folder gets a marker of its own, which nothing here sees (review D's
    D01): its walks are made in another experiments folder, and its marker's sha256 is another one, which the frozen
    plan's pin of the marker's sha256 refuses."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    marker = scene.tables_dir / W.MARKER
    first = marker.read_bytes()
    mark = json.loads(first)
    assert mark["schema"] == "clean_round.walks_marker/2" and mark["commit"] == scene.head
    assert mark["tables"] == {f"ml{a}": scene.tables[a][0]["table_sha256"] for a in J.AREAS}
    kept = scene.tables["I24"][0]["table_sha256"]
    scene.tables["I24"][0]["table_sha256"] = "9" * 64                    # other tables given with this marker
    with pytest.raises(SystemExit, match=r"names other tables than the ones given \(mlI24 differ by sha256\)"):
        walks_cmd(scene, "--trip", "D-0002")
    with pytest.raises(SystemExit, match=r"names other tables than these \(mlI24 differ by sha256\)"):
        held(scene, ["D-0001"])
    with pytest.raises(SystemExit, match=r"names other tables than these \(mlI24 differ by sha256\)"):
        table_cmd(scene, None, "--not-final")
    assert len(scene.runner.calls) == 1 and marker.read_bytes() == first
    scene.tables["I24"][0]["table_sha256"] = kept
    capsys.readouterr()
    assert table_cmd(scene, None, "--not-final") == 0
    got = import_record(scene)["records"]
    assert got["marker_sha256"] == hashlib.sha256(first).hexdigest() and got["marker"] == mark
    assert got["experiments"] == str(scene.experiments) and got["tables"] == mark["tables"]
    copy, e2, p2 = scene.tmp / "tables_copy", scene.tmp / "experiments2", scene.tmp / "machine2.json"
    copy.mkdir()
    p2.write_text(json.dumps({"sealed_area_store": str(scene.store), "experiments": str(e2)}))
    assert W.main(["walks", str(copy), str(scene.tmp / "out2"), "--machine", str(p2), "--experiments", str(e2),
                   "--trip", "D-0001"]) == 0              # nothing here sees a copy: D-0001 is walked again there
    assert json.loads((copy / W.MARKER).read_text())["tables"] == mark["tables"]
    assert hashlib.sha256((copy / W.MARKER).read_bytes()).hexdigest() != got["marker_sha256"]


def test_a_judgment_with_walks_still_to_judge_is_written_only_as_not_final(scene, capsys):
    """Review D, G4. While a trip that passes the rules has no judged walk, the table command refuses (nothing is
    written) unless ``--not-final``; then the judgment is written as it is (its null walks say it is not final:
    ``trip_set.unjudged_walks``, the one meaning of final), the import record says so, and the command says it
    first."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("I36-0003"): ["fails"]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "I36-0003") == 0
    written = scene.tmp / "judgment.json"
    with pytest.raises(SystemExit, match=r"55 trips that pass the rules have no judged walk \(BUDAPEST1-0001, .*\): "
                                         "the judgment is not final, and nothing is written"):
        table_cmd(scene)
    assert not written.exists() and not (scene.tmp / "judgment_import_log.json").exists()
    capsys.readouterr()
    assert table_cmd(scene, None, "--not-final") == 0
    assert capsys.readouterr().out.startswith("NOT FINAL: 55 trips that pass the rules have no judged walk")
    assert len(TS.unjudged_walks(json.loads(written.read_text()))) == 55
    got = import_record(scene)
    assert got["final"] is False and len(got["unjudged_walks"]) == 55


def test_a_final_judgment_is_checked_again_after_the_final_draw_and_nothing_is_started(scene, capsys):
    """Review D, G4 (its D03). After the final draw marks the walk that failed, the table is made again from the
    same walks: the judging program plans the config of a walk made before its trip was marked with that mark
    lifted (``marks_lifted``; the runner refuses to plan a marked row otherwise), starts nothing, and the judgment
    is the one it was."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("I36-0003"): ["fails"]}
    assert walks_cmd(scene) == 0
    assert table_cmd(scene) == 0
    written = scene.tmp / "judgment.json"
    first, record = json.loads(written.read_text()), import_record(scene)
    assert record["final"] is True and record["unjudged_walks"] == []
    draw(scene, {**RULES_MARK, "I36": [3]}, "the final draw: the walk that failed is marked")
    W._PLANNED.clear()                                   # a new process: nothing is planned yet
    n = len(scene.runner.calls)
    with pytest.raises(SystemExit, match="the runner refuses to plan the run of I36-0003"):
        W.planned(W.walk_cell("I36-0003", scene.store), os.path.realpath(scene.profile))
    assert table_cmd(scene) == 0 and len(scene.runner.calls) == n
    again = json.loads(written.read_text())
    assert {k: v for k, v in again.items() if k != "import_log"} == {k: v for k, v in first.items()
                                                                     if k != "import_log"}
    assert import_record(scene)["records"]["walks"] == record["records"]["walks"]


@pytest.mark.needs_held_out_data
@pytest.mark.skipif(not os.environ.get("MAPNAV_STAGE1_PROFILE"), reason="needs the store of record's machine profile (MAPNAV_STAGE1_PROFILE)")
def test_the_judging_program_plans_a_marked_row_with_its_mark_lifted_and_starts_nothing(tmp_path):
    """Review D, G4, with the checkout's own runner: a row the store of record marks is refused when its run is
    planned, and planned with the mark lifted under ``marks_lifted`` (the judging program alone); the runner's
    refusal is back at once, and nothing is started. The mark's own words are never printed."""
    from mapnav_runner import episode as runner_episode
    profile = tmp_path / "machine.json"
    doc = json.loads(Path(os.environ["MAPNAV_STAGE1_PROFILE"]).read_text())
    profile.write_text(json.dumps({**doc, "experiments": str(tmp_path / "experiments")}))
    store, real = Path(D.profile_store(str(profile))), runner_episode.sound
    trip = next(f"{a}-{int(r['slot']):04d}" for a in TS.AREAS for r in TS.rows_of(
        (store / TS.ROWS_FILE.format(area=a)).read_bytes()) if r.get("map_level") == "L0" and r.get(TS.NOT_SOUND))
    cell = W.walk_cell(trip, store)

    def refused():
        try:
            W.planned(cell, os.path.realpath(profile))
        except SystemExit as exc:
            return f"the runner refuses to plan the run of {trip}" in str(exc)
        return False

    assert refused(), "the plan of a marked row was not refused (its words are not printed)"
    with W.marks_lifted():
        plan = W.planned(cell, os.path.realpath(profile))
    assert plan["config"]["episode_id"] == cell.episode and plan["config"]["design"] == "oracle_route"
    assert runner_episode.sound is real and refused(), "the runner's refusal is not back"
    assert not (tmp_path / "experiments" / "runs").exists()


def test_compare_shows_every_difference_of_two_walks_files_trip_by_trip(scene, capsys):
    """Review D, G5. ``compare OLD_OUT NEW_OUT`` holds the lines of two walks files to each other, trip by trip, in
    the run, arrived, within the cap, the path, the cap and the commit; it prints every difference by trip id and
    exits 1 when a line differs or an old trip has no line in the new file (a trip of the new file alone is named,
    not counted)."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002", "--trip", "D-0003") == 0
    capsys.readouterr()
    assert W.main(["compare", str(scene.out), str(scene.out)]) == 0
    assert "compared 3 trips of the old file with the new one: 0 difference(s)" in capsys.readouterr().out
    one, two, three = lines(scene, "walks.jsonl")
    new = scene.tmp / "new_out"
    new.mkdir()
    (new / "walks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in (
        {**one, "arrived": False}, {**two, "run": "another_run", "path_length_m": 11.0}, {**three, "trip": "D-0004"})))
    assert W.main(["compare", str(scene.out), str(new)]) == 1
    out = capsys.readouterr().out
    assert "D-0001: arrived: old True, new False" in out
    assert f"D-0002: run: old {two['run']!r}, new 'another_run'" in out
    assert "D-0002: path_length_m: old 10.0, new 11.0" in out
    assert "D-0003: no line in the new file" in out and "D-0004: a line in the new file alone (not compared)" in out
    assert "compared 3 trips of the old file with the new one: 4 difference(s)" in out


def test_a_record_edited_and_sealed_again_is_shown_by_compare_at_the_hand_over(scene, capsys):
    """Review D, G5 (its D02). A record edited and sealed again (its manifest made anew) is what the judging program
    reads: the old walks file's line is refused, and a walks file written again from the folders takes the edit.
    ``compare`` of the old file with the new one shows it and exits 1: the lead runs it at a hand-over to a new OUT."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails"]}
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == 0
    run = lines(scene, "walks.jsonl")[0]["run"]
    folder = folder_of(scene, run)
    sealed = json.loads((folder / run_manifest.MANIFEST).read_text())
    report = json.loads((folder / "report.json").read_text())
    report["evaluation"]["success"] = True
    (folder / "report.json").write_text(json.dumps(report))
    again = run_manifest.finalize(folder, run)
    again["finalized_utc"] = sealed["finalized_utc"]
    (folder / run_manifest.MANIFEST).write_text(json.dumps(again))
    with pytest.raises(SystemExit, match=r"D-0001: its line does not say what its run's record says \(arrived\)"):
        held(scene, ["D-0001", "D-0002"])
    old, scene.out = scene.out, scene.tmp / "out2"
    assert walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002") == 0 and len(scene.runner.calls) == 2
    assert sorted(held(scene, ["D-0001", "D-0002"])["walks"]) == ["D-0001", "D-0002"]
    capsys.readouterr()
    assert W.main(["compare", str(old), str(scene.out)]) == 1
    out = capsys.readouterr().out
    assert "D-0001: arrived: old False, new True" in out and "1 difference(s)" in out


def test_the_folders_are_read_with_the_walks_marker_s_commit_whatever_the_judging_checkout_s_history_holds(scene):
    """Review D, G6 (its D04). A walk made by hand on a branch from the tables' commit (only a note differs), before
    the trip's walk, is no run of the walks' code: the walks program walks the trip. After that branch is merged
    into the checkout, its commit lies in the checkout's history; both programs still read the folders with the
    walks marker's commit: the judging program takes the same line, and a walks file written again after the merge
    holds the same line (``compare``)."""
    head = draw(scene, RULES_MARK, "the second draw")
    _git(scene.repo, "checkout", "-q", "-b", "side", scene.tables_commit)
    (scene.repo / "a_note.md").write_text("a note\n")
    _git(scene.repo, "add", "a_note.md")
    _git(scene.repo, "commit", "-q", "-m", "a note on a branch from the tables' commit")
    scene.head = side = _git(scene.repo, "rev-parse", "HEAD")
    _git(scene.repo, "checkout", "-q", "-")
    first = by_hand(scene, "D-0001", "fails")            # a walk on the branch's commit, before the trip's walk
    scene.head = head
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] != first and line["earlier"] == []
    before = held(scene, ["D-0001"])
    _git(scene.repo, "merge", "-q", "--no-edit", "side")
    merged = _git(scene.repo, "rev-parse", "HEAD")
    assert merged != head and W.Code(merged).same(side)  # read with the checkout's own commit, the branch's walk counts
    after = held(scene, ["D-0001"])
    assert after["walks"] == before["walks"] and (after["read_with"], after["planned_with"]) == (head, merged)
    old, scene.out, scene.head = scene.out, scene.tmp / "out2", merged
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    assert W.main(["compare", str(old), str(scene.out)]) == 0


def test_a_try_whose_folder_lies_elsewhere_or_whose_profile_changed_stops_the_command(scene):
    """Review D, G7. A try whose run folder is not in ``<experiments>/runs/<harness>/`` (its runner read another
    profile) stops the command at once: no second try, no other trip, no line. The machine profile's sha256 is held
    to the walks marker's before every try: a profile edited while the command runs stops it before the next."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["elsewhere"]}
    with pytest.raises(SystemExit, match=r"the run D-0001: the runner made its folder in .*elsewhere_experiments/runs/"
                                         r"oracle_route, not in .*experiments/runs/oracle_route"):
        walks_cmd(scene, "--trip", "D-0001", "--trip", "D-0002")
    assert len(scene.runner.calls) == 1 and lines(scene, "walks.jsonl") == []
    (ended,) = [x for x in tries(scene, "D-0001") if x["kind"] != "start"]
    assert "elsewhere_experiments" in ended["problems"][0]

    def edit(s):
        s.profile.write_text(json.dumps({**json.loads(s.profile.read_text()), "a_key_added": 1}))

    scene.runner.ends = {walk_ep("D-0003"): [("arrives", edit)]}
    with pytest.raises(SystemExit, match="the machine profile .* is not the one this command holds its runs to"):
        walks_cmd(scene, "--trip", "D-0003", "--trip", "D-0004")
    assert [x["trip"] for x in lines(scene, "walks.jsonl")] == ["D-0003"] and len(scene.runner.calls) == 2


def test_the_lead_may_rule_a_walk_failed_after_two_endings_the_lead_rules_on(scene, capsys):
    """Review D, G8. ``walks --failed TRIP --why TEXT``: allowed when at least two runs of the trip by this code
    ended in a way the lead rules on, none gave a verdict, and the last one ended neither for a technical cause nor
    at a time limit. It starts nothing, writes "did not arrive" from the last such run with ``ruled_failed`` and the
    lead's words, and the tries file keeps the ruling. The judging program takes exactly such a line, and the table
    command shows such trips apart."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["method", "stall"], walk_ep("D-0002"): ["method", "wall_budget"],
                         walk_ep("D-0004"): ["method", "stall", "simulator", "simulator", "simulator"]}
    why = "the walker ended twice without a walk: the lead rules it failed"
    assert walks_cmd(scene, *[x for t in ("D-0001", "D-0002", "D-0003", "D-0004") for x in ("--trip", t)]) == \
        W.OPEN_EXIT and len(scene.runner.calls) == 4
    with pytest.raises(SystemExit, match="--failed D-0001: 1 of its runs by this code ended in a way the lead rules "
                                         "on .*; a walk is ruled failed only after two"):
        walks_cmd(scene, "--failed", "D-0001", "--why", why)
    with pytest.raises(SystemExit, match="--failed TRIP and --why TEXT go together"):
        walks_cmd(scene, "--failed", "D-0001")
    assert walks_cmd(scene, *[x for t in ("D-0001", "D-0002") for x in ("--trip", t, "--again", t)]) == W.OPEN_EXIT
    for _ in range(2):                                   # D-0004: a stall, then three technical tries
        assert walks_cmd(scene, "--trip", "D-0004", "--again", "D-0004") == W.OPEN_EXIT
    n = len(scene.runner.calls)
    assert n == 10
    with pytest.raises(SystemExit, match="--failed D-0002: its last run .* ended at a time limit"):
        walks_cmd(scene, "--failed", "D-0002", "--why", why)
    with pytest.raises(SystemExit, match="--failed D-0004: its last run folder .* is no such ending "
                                         r"\(technical: it ended SIMULATOR_FAILED; its record: status "
                                         r"SIMULATOR_FAILED, the scorer's success not said, path length not said, "
                                         r"walk cap 30.0 m\)"):
        walks_cmd(scene, "--failed", "D-0004", "--why", why)
    with pytest.raises(SystemExit, match=r"--failed D-0003: it has its walk \(a trip is walked once\)"):
        walks_cmd(scene, "--failed", "D-0003", "--why", why)
    capsys.readouterr()
    assert walks_cmd(scene, "--failed", "D-0001", "--why", why) == 0 and len(scene.runner.calls) == n
    one, two = folders(scene, "D-0001")
    line = lines(scene, "walks.jsonl")[-1]
    assert (line["trip"], line["arrived"], line["ruled_failed"], line["why"], line["run"]) == (
        "D-0001", False, True, why, two)
    assert set(line) == LINE_KEYS | {"ruled_failed", "why"} and line["status"] == "WATCHDOG_STALL"
    assert [e["run"] for e in line["earlier"]] == [one] and line["answered"] == [one]
    (ruling,) = [x for x in tries(scene, "D-0001") if x["kind"] == "failed"]
    assert (ruling["run"], ruling["why"], ruling["answers"]) == (two, why, [two])
    with pytest.raises(SystemExit, match=r"--failed D-0001: it has its walk \(a trip is walked once\)"):
        walks_cmd(scene, "--failed", "D-0001", "--why", why)
    assert J.read_walks(scene.out / "walks.jsonl")["D-0001"][0] == "failed"
    kept = held(scene, ["D-0001", "D-0003"])
    assert kept["ruled_failed"] == {"D-0001": why} and kept["walks"]["D-0001"]["ruled_failed"] is True
    for name, rows, ruled_rows in (
            ("other_words", [{**x, "why": "other words"} if x["trip"] == "D-0001" else x
                             for x in lines(scene, "walks.jsonl")], lines(scene, "attempts.jsonl")),
            ("no_ruling", lines(scene, "walks.jsonl"), [x for x in lines(scene, "attempts.jsonl")
                                                        if x["kind"] != "failed"])):
        folder = scene.tmp / name
        folder.mkdir()
        (folder / "walks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in rows))
        (folder / "attempts.jsonl").write_text("".join(json.dumps(x) + "\n" for x in ruled_rows))
        with pytest.raises(SystemExit, match="D-0001: its line is ruled failed, but the tries file beside the walks "
                                             "file holds no ruling of the lead for that run with those words"):
            held(scene, ["D-0001", "D-0003"], folder / "walks.jsonl")
    capsys.readouterr()
    assert table_cmd(scene, None, "--not-final") == 0
    assert f"trips the lead ruled failed (no verdict of a walk; did not arrive): D-0001: {why}" in \
        capsys.readouterr().out
    assert import_record(scene)["records"]["ruled_failed"] == {"D-0001": why}


def test_a_folder_without_a_record_named_before_a_walk_waits_for_the_lead_in_a_new_out(scene, capsys):
    """Review D, G9 (its D05) and a hand-over to a new OUT (G13). A run folder without a record that is no live
    run, whose name puts it before the trip's walk, is never passed over by its name alone: a new OUT on the same
    folders writes no line until the lead's ruling (``--again``), which then writes the walk's line and starts
    nothing; the judging program refuses a line that does not name it as answered."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    (walk,) = lines(scene, "walks.jsonl")
    scene.runner.at = MADE_UP_START - 1000.0             # its name's time lies before the walk's start
    died = folder_of(scene, by_hand(scene, "D-0001", "no_record"))
    long_ago = time.time() - W.OPEN_FRESH_S - 5
    for f in (died, *died.iterdir()):
        os.utime(f, (long_ago, long_ago))
    scene.out = scene.tmp / "out2"                       # a hand-over: a new OUT on the same folders
    capsys.readouterr()
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    assert f"an earlier run of it gave no run that counts ({died.name}: it holds no record" in capsys.readouterr().out
    assert lines(scene, "walks.jsonl") == []
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] == walk["run"] and line["answered"] == [died.name]
    assert line["earlier"] == [{"run": died.name, "status": None, "success": None}]
    assert held(scene, ["D-0001"])["walks"]["D-0001"]["earlier"] == 1
    quiet = scene.tmp / "unanswered.jsonl"
    quiet.write_text(json.dumps({**line, "answered": []}) + "\n")
    with pytest.raises(SystemExit, match="D-0001: before its walk lie run folders whose ending waits for the lead's "
                                         "ruling, and its line does not name them as answered"):
        held(scene, ["D-0001"], quiet)


def test_the_table_is_made_under_the_experiments_folder_s_lock(scene):
    """Review D, G11. The table command takes the experiments folder's lock (the walks command's) while it reads the
    run folders; it says so and writes nothing while another holds it."""
    import fcntl
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene) == 0
    lock = open(scene.experiments / W.LOCK, "a+")        # as a walks command holds it
    fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
    try:
        with pytest.raises(SystemExit, match=r"the walks program works under .* now \(its lock .* is held\): the table "
                                             "is made when no walks command runs there; nothing is written"):
            table_cmd(scene)
    finally:
        lock.close()
    assert not (scene.tmp / "judgment.json").exists()
    assert table_cmd(scene) == 0


def test_a_line_of_a_trip_the_tables_do_not_walk_is_refused_and_a_summary_is_no_judgment(scene, capsys):
    """Review D, G12. The judging program holds the walks file to the trips the tables walk (those that pass the
    rules and are not kept out): a line of another trip is refused. ``summary`` says first that its output is no
    judgment and is never the source of a draw."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene) == 0
    rows = lines(scene, "walks.jsonl")
    extra = scene.tmp / "extra" / "walks.jsonl"
    extra.parent.mkdir()
    d1 = next(x for x in rows if x["trip"] == "D-0001")  # a line of the same area: the same rows
    extra.write_text("".join(json.dumps(x) + "\n" for x in rows + [{**d1, "trip": "D-0011"}]))
    with pytest.raises(SystemExit, match=r"lines of trips that are not walked by the tables \(D-0011\)"):
        table_cmd(scene, extra)
    capsys.readouterr()
    assert J.main(["summary", str(scene.tables_dir), "--walks", str(scene.out / "walks.jsonl")]) == 0
    assert capsys.readouterr().out.split("\n")[0].startswith(
        "this output is no judgment and is never the source of a draw")


@pytest.mark.parametrize("end, why", [
    ("other_profile", "it read another machine profile"),
    ("other_harness_config", r"it ran with another harness config \(config_sha256\)"),
])
def test_a_run_by_hand_that_read_another_profile_or_harness_config_is_no_run_of_the_trip(scene, end, why):
    """Review D's surviving mutants D05 and D11: a run whose record names another machine profile, or another
    harness config, is no run of the trip: the program walks the trip, and the judging program refuses a line that
    names the run by hand."""
    draw(scene, RULES_MARK, "the second draw")
    hand = by_hand(scene, "D-0001", end)
    got = W.reading(folder_of(scene, hand), W.walk_cell("D-0001", scene.store), W.Code(scene.head),
                    os.path.realpath(scene.profile))
    assert got["kind"] == "other" and re.search(why, got["why"])
    assert walks_cmd(scene, "--trip", "D-0001") == 0 and len(scene.runner.calls) == 1
    (line,) = lines(scene, "walks.jsonl")
    assert line["run"] != hand and line["earlier"] == []
    path = scene.tmp / "the_hand_run.jsonl"
    path.write_text(json.dumps({**line, "run": hand}) + "\n")
    with pytest.raises(SystemExit, match=rf"D-0001: the run its line names \({hand}\) is no run folder of this trip"):
        held(scene, ["D-0001"], path)


def test_the_judging_program_holds_the_walks_to_the_marker_s_store_and_profile(scene):
    """Review D's surviving mutants D08 and D12: a copy of the store (the same rows in another folder) is not the
    store the walks read, and a machine profile changed since the walks is not the one they were made with."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    copy = scene.tmp / "store_copy"
    shutil.copytree(scene.store, copy)
    with pytest.raises(SystemExit, match=f"--store {copy} is not the store the walks read"):
        J.walks_held(scene.out / "walks.jsonl", scene.experiments, copy, scene.tables_commit, ["D-0001"],
                     tables=scene.tables_dir)
    assert sorted(held(scene, ["D-0001"])["walks"]) == ["D-0001"]
    scene.profile.write_text(json.dumps({**json.loads(scene.profile.read_text()), "a_key_added": 1}))
    with pytest.raises(SystemExit, match="the machine profile the walks were made with .* is not there as it was"):
        held(scene, ["D-0001"])


# ----- review E's fourth read (reports/W13_walks_fourth_read.md): H1 to H5 -------------------------------------------
def ruled_by_hand(scene, trip, run, why, before=()):
    """A line "did not arrive" from the run folder ``run`` and the lead's ruling of it, written by hand as ``--failed``
    writes them (``failed_line``; the tries file's row of kind "failed"). ``before``: the folders the line names as
    earlier and as answered."""
    folder = folder_of(scene, run)
    report = json.loads((folder / "report.json").read_text())
    end = {"report": report, "folder": folder, "wall_s": report.get("wall_s"),
           "experiments": os.path.realpath(scene.experiments), "earlier": [{"run": b} for b in before],
           "answered": list(before), "later": []}
    line = W.failed_line(trip, end, TS.judged_rows_sha256(rows_file(scene, TS.area(trip)).read_bytes()), 1, why)
    return line, {"name": trip, "kind": "failed", "run": run, "why": why, "answers": [*before, run],
                  "commit": scene.head, "at": W.now()}


def beside_its_tries(scene, name, walks, rows=()):
    """A walks file holding ``walks`` in a folder of its own (``name``), beside a copy of OUT's tries file with
    ``rows`` added: the tries file the judging program reads with it."""
    folder = scene.tmp / name
    folder.mkdir()
    (folder / "walks.jsonl").write_text("".join(json.dumps(x) + "\n" for x in walks))
    (folder / "attempts.jsonl").write_text("".join(json.dumps(x) + "\n"
                                                   for x in [*lines(scene, "attempts.jsonl"), *rows]))
    return folder / "walks.jsonl"


def reseal(scene, run, edit):
    """The record of the run folder ``run`` changed by ``edit`` and sealed again as the runner seals a run (its
    manifest made anew, at the time of its first seal): the runner's own check of the folder passes."""
    folder = folder_of(scene, run)
    sealed = json.loads((folder / run_manifest.MANIFEST).read_text())
    report = json.loads((folder / "report.json").read_text())
    edit(report)
    (folder / "report.json").write_text(json.dumps(report))
    again = run_manifest.finalize(folder, run)
    again["finalized_utc"] = sealed["finalized_utc"]
    (folder / run_manifest.MANIFEST).write_text(json.dumps(again))


def test_a_line_that_passes_over_an_ending_with_no_ruling_of_the_lead_beside_it_is_refused(scene):
    """Review E, H1 (its reproducer E1, turned round). A walk counts after an ending that waits for the lead only
    when the lead's ruling on that ending is kept in the tries file beside the walks file: every folder a line names
    as answered must be in the ``answers`` of a row of kind "again" or "failed" of its trip there, as the walks
    program writes that row before the line. A METHOD_FAILED ending, a run by hand after it that arrives, and a line
    by hand that names the ending as answered are refused, with no tries file beside the line and with one that
    holds no such row of the trip, by ``walks_held`` and by the table command. The line the walks program writes
    after ``--again`` is taken. A line and a tries row written by hand as the program writes them are taken too:
    they say what the folders say (the documents name this as not seen)."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["method"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT
    (waiting,) = folders(scene, "D-0001")
    hand = by_hand(scene, "D-0001", "arrives")
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and lines(scene, "walks.jsonl") == []
    line = {**hand_line(scene, "D-0001", hand),
            "earlier": [{"run": waiting, "status": "METHOD_FAILED", "success": False}], "answered": [waiting]}
    path = scene.tmp / "by_hand" / "walks.jsonl"
    path.parent.mkdir()
    path.write_text(json.dumps(line) + "\n")
    refused = (r"D-0001: its line names as answered by the lead's ruling run folders that no ruling of the lead \(kind "
               rf"again or failed\) in the tries file beside the walks file answers \({waiting}\)")
    with pytest.raises(SystemExit, match=refused):                     # no tries file beside it
        held(scene, ["D-0001"], path)
    other = {"name": "D-0002", "kind": "again", "after": "made up", "answers": [waiting], "commit": scene.head,
             "at": W.now()}                                             # a ruling, of another trip
    (path.parent / "attempts.jsonl").write_text("".join(json.dumps(x) + "\n"
                                                        for x in [*lines(scene, "attempts.jsonl"), other]))
    with pytest.raises(SystemExit, match=refused):
        held(scene, ["D-0001"], path)
    with pytest.raises(SystemExit, match=refused):
        table_cmd(scene, path, "--not-final")
    assert not (scene.tmp / "judgment.json").exists()
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 1
    (written,) = lines(scene, "walks.jsonl")
    assert (written["run"], written["answered"]) == (hand, [waiting])
    assert [x["answers"] for x in tries(scene, "D-0001") if x["kind"] == "again"] == [[waiting]]
    assert held(scene, ["D-0001"])["walks"]["D-0001"]["earlier"] == 1         # the program's own line is taken
    shutil.copy(scene.out / "attempts.jsonl", path.parent / "attempts.jsonl")  # a pair by hand, as the program's
    assert held(scene, ["D-0001"], path)["walks"]["D-0001"]["run"] == hand


def test_a_walk_whose_record_counts_an_arrival_is_never_ruled_failed(scene):
    """Review E, H2 (its reproducer E2, turned round). A completed walk whose record lacks its length waits for the
    lead, though the scorer counted it as arrived. After two such endings ``--failed`` refuses, and its dry run too:
    the refusal names the run, says that its record counts an arrival and what the record says (its status, the
    scorer's success, the length walked and the cap), and that the ruling for it is ``--again``; nothing is written.
    The judging program refuses a ruled line that names such a run, with the lead's ruling beside it."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["no_length", "no_length"]}
    with pytest.raises(SystemExit, match="does not say how far it walked"):          # the command stops; it waits
        walks_cmd(scene, "--trip", "D-0001")
    with pytest.raises(SystemExit, match="does not say how far it walked"):          # the lead's --again: the same
        walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001")
    one, two = folders(scene, "D-0001")
    why = "the walker ended twice without a verdict"
    refused = (rf"--failed D-0001: the record of its last run {two} counts an arrival \(its record: status COMPLETED, "
               r"the scorer's success True, path length not said, walk cap 30.0 m\): a walk the scorer counted as "
               r"arrived is never ruled \"did not arrive\"; the ruling for it is --again")
    for dry in (("--dry-run",), ()):
        with pytest.raises(SystemExit, match=refused):
            walks_cmd(scene, "--failed", "D-0001", "--why", why, *dry)
    assert lines(scene, "walks.jsonl") == [] and not [x for x in tries(scene, "D-0001") if x["kind"] == "failed"]
    line, ruling = ruled_by_hand(scene, "D-0001", two, why, [one])
    path = beside_its_tries(scene, "ruled_by_hand", [line], [ruling])
    with pytest.raises(SystemExit, match=rf"D-0001: its line is ruled failed, but the record of the run it names "
                                         rf"\({two}\) counts an arrival \(its record: status COMPLETED, the scorer's "
                                         r"success True, path length not said, walk cap 30.0 m\)"):
        held(scene, ["D-0001"], path)


def test_the_dry_run_of_a_ruling_says_what_the_record_says_and_two_failures_of_the_walker_are_ruled_failed(scene,
                                                                                                           capsys):
    """Review E, H2. The dry run of ``--failed`` names the run it would write the line from and what its record says
    (its status, the scorer's success, the length walked and the cap), and writes nothing. Two endings of the
    walker's own failure, neither of which arrived, are then ruled failed end to end: the ruling in the tries file,
    the line, the judging program and the table command."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0002"): ["method", "method"]}
    assert walks_cmd(scene, "--trip", "D-0002") == W.OPEN_EXIT
    assert walks_cmd(scene, "--trip", "D-0002", "--again", "D-0002") == W.OPEN_EXIT
    one, two = folders(scene, "D-0002")
    why = "the walker failed twice: the lead rules it failed"
    capsys.readouterr()
    assert walks_cmd(scene, "--failed", "D-0002", "--why", why, "--dry-run") == 0
    assert (f"--failed D-0002 would write: did not arrive, from its run {two} (it ended METHOD_FAILED; its record: "
            "status METHOD_FAILED, the scorer's success False, path length 10.0 m, walk cap 30.0 m); it would answer "
            f"{two}") in capsys.readouterr().out
    assert lines(scene, "walks.jsonl") == [] and not [x for x in tries(scene, "D-0002") if x["kind"] == "failed"]
    assert walks_cmd(scene, "--failed", "D-0002", "--why", why) == 0 and len(scene.runner.calls) == 2
    (line,) = lines(scene, "walks.jsonl")
    assert (line["run"], line["arrived"], line["ruled_failed"], line["answered"]) == (two, False, True, [one])
    assert held(scene, ["D-0002"])["ruled_failed"] == {"D-0002": why}
    assert table_cmd(scene, None, "--not-final") == 0
    assert import_record(scene)["records"]["ruled_failed"] == {"D-0002": why}


def test_the_table_reads_the_tables_and_the_walks_file_once_under_the_lock(scene, monkeypatch):
    """Review E, H3 (a) (its reproducer E3, turned round). The table command takes the experiments folder's lock
    before it reads the tables and the walks file: a line that a walks command writes just before the lock is in the
    judgment and in its import record alike. It reads the walks file once: the judgment's verdicts, the file's
    sha256 in the import record and the lines held to the run folders are of that one reading, even when the file
    is changed after it."""
    draw(scene, RULES_MARK, "the second draw")
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    walks = scene.out / "walks.jsonl"
    kept = walks.read_bytes()
    walks.write_bytes(b"")                               # the file as it was before the walk's line
    real = W.take_lock

    def late_line(folder):                               # a walks command writes its line, ends and frees the lock
        walks.write_bytes(kept)
        return real(folder)

    monkeypatch.setattr(W, "take_lock", late_line)
    assert table_cmd(scene, None, "--not-final") == 0
    doc, record = json.loads((scene.tmp / "judgment.json").read_text()), import_record(scene)
    assert doc["trips"]["D-0001"]["free_walk"] == "arrived" and "D-0001" not in record["unjudged_walks"]
    assert "D-0001" in record["records"]["walks"] and record["walks_sha256"] == hashlib.sha256(kept).hexdigest()
    monkeypatch.setattr(W, "take_lock", real)
    read = J.read_walks

    def changed_after(path, text=None):                  # the file is changed after the command read it
        got = read(path, text)
        walks.write_text(json.dumps({**json.loads(kept), "arrived": False}) + "\n")
        return got

    monkeypatch.setattr(J, "read_walks", changed_after)
    assert table_cmd(scene, None, "--not-final") == 0
    doc, record = json.loads((scene.tmp / "judgment.json").read_text()), import_record(scene)
    assert doc["trips"]["D-0001"]["free_walk"] == "arrived" and "D-0001" in record["records"]["walks"]
    assert record["walks_sha256"] == hashlib.sha256(kept).hexdigest() != hashlib.sha256(walks.read_bytes()).hexdigest()


def test_two_lines_of_one_trip_are_refused_by_walks_held_and_by_the_table(scene, monkeypatch):
    """Review E, H3 (b) (its reproducer E4, turned round). ``walks_held`` refuses a walks file with two lines of one
    trip, as ``compare`` does, and the table command, which reads the file once under the lock, refuses it and
    writes nothing: a line edited by hand and the right line added just before the lock no longer give a judgment
    that the run folders do not hold."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["fails"]}
    assert walks_cmd(scene, "--trip", "D-0001") == 0
    walks = scene.out / "walks.jsonl"
    (right,) = lines(scene, "walks.jsonl")
    walks.write_text(json.dumps({**right, "arrived": True}) + "\n")      # an edited line, read first by E's window
    real = W.take_lock

    def second_line(folder):                             # the right line added just before the lock
        with open(walks, "a") as f:
            f.write(json.dumps(right) + "\n")
        return real(folder)

    monkeypatch.setattr(W, "take_lock", second_line)
    with pytest.raises(SystemExit, match="line 2: a second walk of D-0001"):
        table_cmd(scene, None, "--not-final")
    assert not (scene.tmp / "judgment.json").exists() and not (scene.tmp / "judgment_import_log.json").exists()
    with pytest.raises(SystemExit, match="holds two lines of D-0001"):
        held(scene, ["D-0001"])


@pytest.mark.parametrize("ends, named, why", [
    (["method", "wall_budget"], 1, r"the run it names \({run}\) ended at a time limit: the ruling for it is --again"),
    (["method"], 0, r"1 ending\(s\) of this code the lead rules on lie up to it: a walk is ruled failed after two"),
    (["method", "stall"], 0, r"1 ending\(s\) of this code the lead rules on lie up to it: a walk is ruled failed "
                             "after two"),
    (["method", "stall", "method"], 1, r"a later run folder of the trip lies after the run it names \({after}: "
                                       r"ruling\): the ruling names the trip's last one"),
    (["method", "stall", "busy_folder"], 1, r"a later run folder of the trip lies after the run it names \({after}: "
                                            r"busy\): the ruling names the trip's last one"),
])
def test_a_ruled_line_is_taken_only_as_the_lead_s_ruling_would_write_it(scene, ends, named, why):
    """Review E, H4 (its surviving mutants E01, E02 and E03) and its nit under G8. With the lead's ruling beside it
    in the tries file, a line ruled failed by hand is refused when it names a run a time limit ended, the one ending
    of its trip, the first of two endings, or a run after which another folder of the trip lies: an ending, or a try
    the simulator had no room for (``--failed`` rules on the trip's last folder alone, and then refuses too)."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): [e for e in ends if e != "busy_folder"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT
    for end in ends[1:]:
        if end == "busy_folder":
            by_hand(scene, "D-0001", end)                # a run by hand the simulator had no room for
        else:
            assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == W.OPEN_EXIT
    runs = folders(scene, "D-0001")
    assert len(runs) == len(ends) and len(scene.runner.calls) == len([e for e in ends if e != "busy_folder"])
    run, after = runs[named], (runs[named + 1:] or [None])[0]
    line, ruling = ruled_by_hand(scene, "D-0001", run, "the lead's words", runs[:named])
    path = beside_its_tries(scene, "ruled_by_hand", [line], [ruling])
    with pytest.raises(SystemExit, match="D-0001: its line is ruled failed, but " + why.format(run=run, after=after)):
        held(scene, ["D-0001"], path)
    if ends[-1] == "busy_folder":                        # the walks program refuses the ruling on that state too
        with pytest.raises(SystemExit, match=rf"--failed D-0001: its last run folder {after} is no such ending "
                                             r"\(busy: the simulator had no room for it"):
            walks_cmd(scene, "--failed", "D-0001", "--why", "the lead's words")


def test_failed_refuses_a_walk_with_a_verdict_on_disk_and_a_last_run_that_is_no_sealed_run(scene):
    """Review E, H4 (its surviving mutants E04 and E10). ``--failed`` refuses a trip whose walk with a verdict is on
    disk, though no line names it yet and two endings made by hand follow it, and a trip whose last ending is no
    sealed run (its record says the checkout was not clean, sealed again as the runner seals). Nothing is
    written."""
    draw(scene, RULES_MARK, "the second draw")
    why = "the lead's words"
    verdict = by_hand(scene, "D-0001", "fails")
    for end in ("method", "stall"):
        by_hand(scene, "D-0001", end)
    with pytest.raises(SystemExit, match=f"--failed D-0001: its run {verdict} gave a verdict \\(its record: status "
                                         r"COMPLETED, the scorer's success False, path length 10.0 m, walk cap "
                                         r"30.0 m\): a walk with a verdict is never ruled failed"):
        walks_cmd(scene, "--failed", "D-0001", "--why", why)
    scene.runner.ends = {walk_ep("D-0002"): ["method", "method"]}
    assert walks_cmd(scene, "--trip", "D-0002") == W.OPEN_EXIT
    assert walks_cmd(scene, "--trip", "D-0002", "--again", "D-0002") == W.OPEN_EXIT
    one, two = folders(scene, "D-0002")
    reseal(scene, two, lambda report: report["worktree"].update(clean=False))
    with pytest.raises(SystemExit, match=rf"--failed D-0002: its last run {two} is no sealed run \(its record says the "
                                         r"checkout was not clean; its record: status METHOD_FAILED"):
        walks_cmd(scene, "--failed", "D-0002", "--why", why)
    assert lines(scene, "walks.jsonl") == []
    assert not [x for x in lines(scene, "attempts.jsonl") if x["kind"] == "failed"]


def test_a_simulator_failure_after_the_walker_s_own_time_limit_is_no_technical_try(scene, capsys):
    """Review E, H4 (its surviving mutant E11). A run whose walker's own time limit ended its trip and whose
    simulator failed after it (SIMULATOR_FAILED, no evaluation, its result's termination ``wall_budget``) is no
    technical try (``technical``): the command does not make it again by itself, the tries file keeps it as an
    ending of the method with its time limit, and the lead rules on it (exit 3): a later call starts nothing, and
    ``--again`` walks the trip."""
    draw(scene, RULES_MARK, "the second draw")
    scene.runner.ends = {walk_ep("D-0001"): ["simulator_late"]}
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    (late,) = folders(scene, "D-0001")
    report = json.loads((folder_of(scene, late) / "report.json").read_text())
    assert (report["status"], report["evaluation"], report["method_result"]["termination"]) == (
        "SIMULATOR_FAILED", None, "wall_budget")
    assert W.technical(report) is False
    (ended,) = [x for x in tries(scene, "D-0001") if x["kind"] != "start"]
    assert ended["kind"] == "method" and ended["problems"] == [
        "the walker's own time limit ended it after 1000.4 s of 1000.0 s: the machine's pace, not the trip"]
    assert "D-0001: no walk (the walker's own time limit ended it after 1000.4 s of 1000.0 s" in capsys.readouterr().out
    assert walks_cmd(scene, "--trip", "D-0001") == W.OPEN_EXIT and len(scene.runner.calls) == 1
    assert walks_cmd(scene, "--trip", "D-0001", "--again", "D-0001") == 0 and len(scene.runner.calls) == 2


def test_a_config_planned_with_the_mark_lifted_is_never_given_to_a_plan_without_it(scene):
    """Review E, H4 (its mutant E05, caught before only by the test that runs the real runner on the store of
    record): ``planned`` keeps a config made under ``marks_lifted`` apart from a plain one, so that after the judging
    program planned a marked trip's walk with its mark lifted, a plain plan of it is still refused."""
    draw(scene, {**RULES_MARK, "I36": [3]}, "the final draw: the trip is marked")
    cell, profile = W.walk_cell("I36-0003", scene.store), os.path.realpath(scene.profile)
    with W.marks_lifted():
        assert W.planned(cell, profile)["config"]["episode_id"] == walk_ep("I36-0003")
    with pytest.raises(SystemExit, match="the runner refuses to plan the run of I36-0003"):
        W.planned(cell, profile)


def test_a_dry_run_leaves_the_checkout_s_git_index_as_it_was(scene):
    """Review E, H5: ``git status`` writes the index again when a tracked file's times changed. Both programs ask git
    with ``--no-optional-locks``, so that a dry run writes nothing in the checkout's ``.git`` either."""
    draw(scene, RULES_MARK, "the second draw")
    index = scene.repo / ".git" / "index"
    before = (index.read_bytes(), index.stat().st_mtime_ns)
    old = time.time() - 1000
    os.utime(scene.repo / "mapnav", (old, old))          # its content is the commit's, its times are not the index's
    assert walks_cmd(scene, "--dry-run", "--trip", "D-0001") == 0
    assert (index.read_bytes(), index.stat().st_mtime_ns) == before
    assert J._git("status", "--porcelain") == "" and (index.read_bytes(), index.stat().st_mtime_ns) == before
    _git(scene.repo, "status", "--porcelain")            # without it, git writes the index
    assert index.read_bytes() != before[0]
