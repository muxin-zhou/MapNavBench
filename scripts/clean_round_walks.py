#!/usr/bin/env python3
"""The clean round's free runs: the walks that judge a trip and the reference reader's runs
(docs/CLEAN_ROUND_TRIP_SET.md, "The order" and "The program that makes the free runs").

No model takes part in any of them, so they cost nothing and no money limit holds them. Each is one comparison run
of the runner, started from this checkout, one at a time, and read from the run's own record (report.json) alone:

    walks TABLES OUT     the free walk of every trip that passes the rules and is not marked: ``oracle_route`` walks
                         the trip's true route on L0. Writes OUT/walks.jsonl, the file that
                         ``clean_round_judgment.py table --walks`` reads; the first command writes the walks
                         marker beside the tables (TABLES/walks_marker.json): the one experiments folder, store and
                         machine profile every walk of these tables is made with, and the six tables by sha256.
                         ``--failed TRIP --why TEXT`` is a ruling of the lead and starts nothing (below).
    reader OUT           the reference reader (``ideal_reader``, option map_reader=drawn) on every trip of the
                         judgment's set, on the levels named (``--levels``; L0 and L1 unless said): the subset "the
                         reference reader arrives". The analysis reads the run folders (``--reference-runs``).
    closures OUT         the reference reader's three cells of every pair of the blocked-way arm: the way drawn in
                         the open world, the way left out in the open world and in the blocked one.
    compare OLD NEW      the walks files of two OUT folders, trip by trip (run, arrived, within_cap, path_length_m,
                         walk_cap_m, commit): every difference is printed by trip id; exit 1 when a line differs or a
                         trip of the old file has no line in the new one. It reads two files and nothing else.

Run it with the checkout's own interpreter (``./.venv/bin/python scripts/clean_round_walks.py ...``); ``--machine``
or MAPNAV_MACHINE names the machine profile, whose store the runs read. ``--dry-run`` lists the runs and makes none.
The run folders are made under that profile's experiments folder. A file named STOP in OUT, or a signal
(Ctrl-C, SIGTERM, SIGHUP), ends a command before its next run: the run in work is let finish and is recorded; a
second signal tells its runner to stop too. OUT/attempts.jsonl keeps every try of every run, a line before it
starts and a line at its end.

The first ``walks`` command of a set of tables, the one that writes their walks marker, must name the profile on
its command line (``--machine FILE``; the profile the environment names is not read for it) and ``--experiments
DIR``, the experiments folder that profile names: the marker binds the walks to it for good. A dry run writes
nothing: no OUT folder, no log, no lock, no marker, and no index of the checkout's git (``git`` runs with
``--no-optional-locks``).

Nothing passes by default. Refused before any run:
- a checkout that is not clean (a tracked file changed, a file git neither knows nor ignores, or a tracked file
  that git's status was told not to watch), since a run's record must name its code by a commit alone; and an OUT
  inside the checkout that git does not ignore;
- a second command in the same OUT or under the same experiments folder (a lock each): two would make a run twice.
  A command takes its locks before it reads what is left to do, and passes over a cell that has a line by then;
- ``walks``: a walks marker that names another experiments folder, store, machine profile or other tables than
  this command's, and lines in OUT without a marker beside the tables, or that name another experiments folder (a
  trip is walked once, so in one experiments folder); a checkout whose commit is not the marker's, or of one
  history with it with no file that may decide a walk changed (``Code``); a first command without ``--machine`` and
  ``--experiments``. A copy of the tables in another folder carries no marker, and nothing here sees it: the one
  marker that counts is the one whose sha256 the final judgment's import record names and the frozen plan pins;
- ``walks``: tables that are not of one commit with no file changed; tables made on another commit than this
  checkout's, unless it is in this checkout's history and no file that may decide a walk differs
  (``trip_set.changed_between``); rows in the store that are not the rows the tables judged; manifests or stored
  rows whose marks are not the ones the tables' rules ask for (the second draw comes before the walks; after the
  final draw they are these and the trips whose walk failed); lines in OUT's walks file that are of other code or
  other rows than the tables'; a trip asked for that is marked, put out by the rules or walked already;
- ``reader``: a judgment that is not final, or whose marks or rows are not the checkout's and the store's, or
  whose code is not the checkout's (``trip_set.code_problems``: a file that may decide a walk differs);
- ``closures``: a closure record or a world file that is not the one the manifest pins;
- ``reader`` and ``closures``: a checkout that is not at the commit the plan pins, once the plan pins one (the
  reference runs are made on the commit the paid round runs on).

A run is made once. The run folders are the record, and the command reads them at every start and again after
every try, so that a crash, a kill, a run made by hand or a second OUT folder cannot make a second run that counts:
- A folder is a run of a cell only when it was made as this program makes it: its record's config is, field by
  field, the one the checkout's runner makes of this program's own command line for the cell (``planned``: the
  runner is asked in this process, and nothing is started), save the run's own name. So the walk cap is the cap
  table's for the row, and the options are the cell's as a whole. A walk and a reader's cell hold the base world,
  a closure cell the start its row names. Any other run of the episode is no run of the cell.
- A folder is read only when the runner's own check of it passes (``run_manifest.verify``, the check of
  ``./mapnav compare``): a record changed after its seal, or a folder without its manifest, is an ending the lead
  rules on. So is a folder of the episode that the runner did not name: the runner names a run
  ``<episode>-r0-<UTC time>``, its config and its manifest say that name, and it starts within minutes of it.
- A run is this code's when it is on this checkout's commit or on a commit of one history with it in which no file
  that may decide a walk differs. Once the walks marker is written, the walks' reference is the commit the marker
  names in place of the checkout's (both programs read the folders so: a merge or a rebase of a checkout does not
  change which run is a trip's walk). Once the plan pins a commit (``reader``, ``closures``), only runs of that
  commit are the cells'.
- The first run of a cell that completed as this code's sealed run, with a verdict, is the cell's run, arrived or
  not, whoever started it. First means the first to start by the runs' own records (the seal's time less the
  run's wall time), never the first name. If it has no line yet (the command died after the run, or another OUT
  made it), its line is written from its record and nothing is run. If it is not the run this command just made
  (a run by hand started first while the command's own run waited for the GPU), its line is written, and the
  command says so and stops: the lead looks at the two.
- A try is technical only when it left no run folder, or when its record holds no verdict of the walk or says the
  infrastructure failed (the scorer's class D: the simulator, a provider; ``mapnav_runner/reruns.py`` asks the same
  of a re-run), and shows no time limit. It is made again, at most ``--tries`` times for one run and never more
  than 3. Every technical folder of the cell that no ``--again`` answered counts as one, whatever OUT made it; a
  try of this OUT that ended and left no folder counts by its line in the tries file. A try whose command died
  before its end line counts only by the folder it left (a runner that died during its wait for the GPU left none,
  and nothing ran). A try the simulator had no room for (SIM_BUSY) is no try: the command waits and tries again.
- Every other ending is no run that counts and no technical failure: the method's own failure, a stall, a time
  limit, a run that failed after its walk was scored, a completed run without a verdict or that is not a sealed
  run, and a folder without a record that is no live run. No line is written for it; the command goes on with the
  other runs, names it at its end and exits 3, and the lead of the repair rules on it. Such a run is not started
  again by a later call unless the call names it (``--again NAME``, kept in the tries file with the folders it
  answers): the ruling is a person's, never a second try made unseen. Such an ending holds its cell even when a
  later run completed: no line is written before the ruling. The line names every earlier folder of its cell
  (``earlier``) and the ones a ruling answered (``answered``), so whoever reads the line sees them.
- A time limit (``time_limit``) is the method's own (its result's ``termination`` is ``wall_budget``: the walker,
  or the reference reader, ended its trip when its own wall time passed its ``max_wall_s``) or the runner's
  (``method_wall_timeout``, WALL_TIMEOUT). Either sign is enough, on a completed run too: such an end tells the
  machine's pace, not the trip, so it is no verdict; the lead's ruling for it is ``--again`` on a quiet machine. A
  step budget's end (``step_budget``) is the same on every machine and stays a verdict. Every line names the
  method's own wall seconds and its limit (``method_wall_s``, ``method_max_wall_s``), both from its record
  (``method_wall``, ``method_limit``: never a number of this program's), and the command warns of a run that used
  more than 60 % of its limit.
- A folder without a record (no report.json) has no start a record gives, and its name alone never places it
  before a walk: unless it is a live run (below), it is an ending the lead rules on, before a completed run or
  without one; ``--again`` answers it.
- A run of the same episode that is still alive (its runner's process, or a run folder without a record that was
  written in the last minutes) is never doubled: the command names it and starts nothing for that cell.
- A try whose folder the runner made outside the command's experiments folder (``<experiments>/runs/<harness>/``)
  stops the command at once, and so does a machine profile that changed: its sha256 is held before every try to
  the marker's (``walks``) or to the one it had when the command started (``reader``, ``closures``).
- ``walks --failed TRIP --why TEXT``, the lead's ruling that a trip's walk failed: allowed only when at least two
  runs of the trip by this code ended in a way the lead rules on (``reading``: a record, sealed, of this code and
  of the cell), none gave a verdict, the trip's last folder is one of them, and that last one did not end at a time
  limit (a technical ending is never ruled failed) and its record does not say that the scorer counted an arrival
  (the ruling for such a walk is ``--again``). It starts nothing: it keeps the ruling in the tries file and writes
  the line "did not arrive" from that last run, with ``ruled_failed`` and the lead's words (``why``); the judging
  program takes exactly this. Its dry run, and each of its refusals that names a run, say what that run's record
  says: its status, the scorer's success, the length walked and the walk cap. A trip whose every try ends for a
  technical cause, or at a time limit, cannot be ruled so (it is refused): only ``--again`` walks it once more, and
  the judgment is not final until a walk of it ends with a verdict, or until the code changes by a decision the
  plan records.
- A run the runner refuses made no run either: it stays open and may be asked again once its cause is gone. Three
  refusals in a row stop the command, and so do three runs in a row that end without a run that counts: the cause
  is then the set-up, not a trip.
- A run of this command that completed, but not as this checkout's sealed run, or that is not the run the program
  asked the runner for, stops the command at once: every later run would have the same fault.

It prints trip ids, episode ids, endings and numbers, never a goal's name, a label's text or a request.
"""
from __future__ import annotations

import argparse
import contextlib
import datetime as dt
import fcntl
import hashlib
import importlib.util
import json
import os
import re
import signal
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import List, NamedTuple, Optional, Sequence, Tuple

HOME = Path(__file__).resolve().parents[1]      # this script's own checkout: the modules it reads are this one's
REPO = HOME                                     # the checkout the runs start from (a test names a made-up one)
WALKER, READER = "oracle_route", "ideal_reader"
WALK_SETTING, READER_SETTING = "oracle-route", "oracle-pose"
READER_OPTIONS = ("--option", "map_reader=drawn")           # the text the round's arms are sent (the plan's arms)
READER_RECORD = (("map_reader", "drawn"),)                  # what a reader's record names for it
RUN_FLAGS = ("--body", "capsule", "--mode", "full", "--purpose", "comparison")
TEST_EPISODE = "area_ml{area}-{level}-test-{slot:04d}"
CLOSURE_EPISODE = "area_ml{area}-{level}-dev-{slot:04d}"
PLAN = "scripts/clean_round_plan.json"
EXACT = "L0,L1"
TRIES = 3
MAX_TRIES = 3               # of one run, for a technical cause: never more, whatever --tries says
WAIT_GPU_S = 14400
BUSY_SLEEP_S = 60
STOP = "STOP"
LOCK = "clean_round_walks.lock"
OPEN_FRESH_S = 180          # a run folder without a record, written so lately, is taken for a run in work
OPEN_EXIT = 3
REFUSED_IN_A_ROW = 3        # so many runs refused one after the other: the cause is the set-up, the command stops
NOT_COMPLETED_IN_A_ROW = 3  # so many runs in a row without a completed record: the same
FULL_COMMIT = re.compile(r"[0-9a-f]{40}")
RUN_NAME = r"-r0-(\d{8}T\d{6}Z)"    # the runner's name of a run: <episode>-r0-<UTC time> (episode.default_run_name)
START_TOLERANCE_S = 600     # how long after its name's time a run may start (``name_problem`` says why)
SIM_BUSY = "SIM_BUSY"       # a run the simulator had no room for (mapnav_runner.seal.SIM_BUSY): nothing ran
MARKER = "walks_marker.json"                # beside the tables: the one experiments folder of their walks
MARKER_SCHEMA = "clean_round.walks_marker/2"
MARKED = ("experiments", "store", "profile", "profile_sha256", "tables")    # what the marker holds every command to
LIMIT_END = "wall_budget"   # a method's result's ``termination`` when its own time limit ended it (``time_limit``)
RUNNER_LIMIT_END = "wall_timeout"           # the scorer's end reason of a run the runner stopped at its own limit
PACE_SHARE = 0.6            # a run that used more of its method's own time limit than this is warned of
COMPARED = ("run", "arrived", "within_cap", "path_length_m", "walk_cap_m", "commit")     # ``compare``'s fields
_NONE = object()            # a key a line does not hold


class Refused(SystemExit):
    """Nothing is run: the message says why."""

    def __init__(self, why: str):
        super().__init__(f"clean_round_walks: {why}")


class Cell(NamedTuple):
    """One run the round needs once: its name in the journals, what runs it, and what its record must say."""
    name: str
    harness: str
    episode: str
    setting: str
    extra: Tuple[str, ...] = ()                      # what its command adds (the reader's option, a world file)
    options: Tuple[Tuple[str, str], ...] = ()        # the options its record must name
    world: Optional[str] = None                      # the world its record must name (its identity); None: not held
    walk: bool = False                               # a free walk: its verdict also needs the length and the cap
    start: Optional[Tuple] = None                    # the start its record must name (x, y, yaw_deg); None: not held


def say(*parts) -> None:
    """One line of the command's own output, written at once (a redirected output is read while the command runs)."""
    print(*parts, flush=True)


def _beside(stem: str):
    """The script ``<stem>.py`` beside this one, loaded once in a process (a test that loaded it has the same one)."""
    path = Path(__file__).resolve().with_name(f"{stem}.py")
    for module in list(sys.modules.values()):
        origin = getattr(module, "__file__", None)
        if origin and Path(origin).resolve() == path:
            return module
    name = f"clean_round_walks_beside_{stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module


J = _beside("clean_round_judgment")          # the tables, the walks file's reader, what may decide a walk
D = _beside("clean_round")                   # how the paid round's driver reads a run's end: one reading for both


def _own(module):
    """``module`` of the runner's (or the evaluation's) package, if it is this checkout's copy: the rules a run is
    held to are read from the code the run is made by, never from another checkout that the interpreter's path
    happens to name."""
    origin = Path(module.__file__).resolve()
    if HOME / "framework" not in origin.parents:
        raise Refused(f"{module.__name__} is loaded from {origin}, which is not this checkout's "
                      f"({HOME}): run the command with this checkout's own interpreter")
    return module


def _trip_set():
    from mapnav_runner import trip_set
    return _own(trip_set)


# ----- what the runner makes of this program's command (in this process: nothing is started) -----------------------
_MACHINES: dict = {}
_PLANNED: dict = {}


def runner_machine(profile: str):
    """The machine profile as the runner loads it, made the process's profile (``areas.use_machine``): the store
    the runner's own readers then read is the one a run of the profile reads."""
    from mapnav_runner import areas, machine as machine_mod
    if profile not in _MACHINES:
        try:
            _MACHINES[profile] = _own(machine_mod).load(profile)
        except (OSError, ValueError) as exc:
            raise Refused(f"machine profile {profile} cannot be read as the runner reads it: {exc}")
    _own(areas).use_machine(_MACHINES[profile])
    return _MACHINES[profile]


class _Lifted:
    on = False                  # ``marks_lifted``: the judging program's comparison of a walk made before a mark


@contextlib.contextmanager
def marks_lifted():
    """For the judging program alone (``clean_round_judgment.walks_held``): while the block runs, ``planned`` makes
    the config of a trip whose row the final draw has marked since its walk was made with that mark lifted, for the
    comparison of the walk's record with what this program's command gives the runner. The runner refuses to plan a
    run of a marked row (``episode.sound``); that refusal is skipped while the config is made, and put back at
    once. Nothing is started: ``planned`` makes a config and nothing else. The walks program never plans so (a
    marked trip is never walked), and neither does any run."""
    before, _Lifted.on = _Lifted.on, True
    try:
        yield
    finally:
        _Lifted.on = before


@contextlib.contextmanager
def _sound_skipped():
    """``mapnav_runner.episode.sound`` (the runner's refusal of a marked row) made the identity while the block
    runs, in this process alone: see ``marks_lifted``. It is put back whatever happens."""
    from mapnav_runner import episode
    mod = _own(episode)
    real = mod.sound
    mod.sound = lambda row: row
    try:
        yield
    finally:
        mod.sound = real


def planned(cell: Cell, profile: str) -> dict:
    """What the runner records of the run this program starts for ``cell`` with ``profile``, made by the runner's own
    code from the same command line (``runner_config``; nothing is started): {"config": the record's ``config`` but
    its run name, "config_sha256": the harness config's hash, "machine_profile": the profile}. A run's record is held
    to it as a whole (``config_problems``): the walk cap the cap table gives the row, the budgets, the body, the
    options, the repeat, the rig, the plug-ins and every field a later runner adds. Under ``marks_lifted`` (the
    judging program only) a marked row's mark is lifted while the config is made. Kept for the process."""
    lifted = _Lifted.on
    key = (cell, profile, lifted)
    if key not in _PLANNED:
        try:
            with _sound_skipped() if lifted else contextlib.nullcontext():
                _PLANNED[key] = runner_config(cell, profile)
        except (ValueError, OSError) as exc:
            raise Refused(f"the runner refuses to plan the run of {cell.name} ({exc}): its record cannot be held to "
                          "what this program starts")
    return _PLANNED[key]


def runner_config(cell: Cell, profile: str) -> dict:
    """``planned``'s config, made by the runner's own code from this program's command line for ``cell``
    (``mapnav_runner.__main__.run_spec``, the resolver the sweep and the ladder plan with; nothing is started): the
    record's ``config`` but its run name (``episode.spec_record`` and the executables' versions, as
    ``_execute_held`` writes it), the harness config's hash and the profile. ValueError where the runner refuses."""
    from mapnav_runner import __main__ as cli, episode
    machine = runner_machine(profile)
    argv = run_argv(cell, profile, 0)[2:]                   # what follows ``./mapnav run``
    if "--world" in argv:                                   # the runner reads it from the checkout it runs in
        at = argv.index("--world") + 1
        argv[at] = str(REPO / argv[at])
    spec = _own(cli).run_spec(argv, machine)
    config = {**_own(episode).spec_record(spec), "executable_versions": episode.executable_versions(spec.executables)}
    config = json.loads(json.dumps(config, default=str))     # as report.json holds it (lists, not tuples)
    config.pop("run_name", None)
    return {"config": config, "config_sha256": (spec.harness_config or {}).get("config_sha256"),
            "machine_profile": profile}


def base_world() -> str:
    """The world a run is made in when no world file is named (``mapnav_eval.sim.world.BASE_SHA256``): the world a
    walk's or a reader's record on the six areas must name."""
    from mapnav_eval.sim import world
    return _own(world).BASE_SHA256


def episode_start(episode: str, profile: Optional[str]) -> Tuple:
    """The start the runner's own row of ``episode`` names (``truth.episode``, read with the machine profile, as a run
    reads it): what a run of the row is held to (x, y, yaw_deg). Refused when the row holds none."""
    from mapnav_runner import truth
    if profile:
        runner_machine(profile)
    try:
        start = _own(truth).episode(episode).get("start")
    except (OSError, ValueError, KeyError) as exc:
        raise Refused(f"the runner's row of {episode} cannot be read ({exc}): its run cannot be held to its row")
    if not isinstance(start, dict) or any(isinstance(start.get(k), bool) or not isinstance(start.get(k), (int, float))
                                          for k in ("x", "y", "yaw_deg")):
        raise Refused(f"the runner's row of {episode} names no start: its run cannot be held to its row")
    return tuple(float(start[k]) for k in ("x", "y", "yaw_deg"))


def now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def sha256_file(path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def git(*args: str) -> str:
    """git in the checkout. ``--no-optional-locks``: ``git status`` then refreshes the index in memory alone and never
    writes it, so that a dry run writes nothing, not even in the checkout's ``.git``."""
    done = subprocess.run(["git", "--no-optional-locks", "-C", str(REPO), *args], capture_output=True, text=True,
                          env={**os.environ, "GIT_NO_REPLACE_OBJECTS": "1"})
    if done.returncode != 0:
        raise Refused(f"git {args[0]} failed: {done.stderr.strip()[:200]}")
    return done.stdout


def clean_head() -> str:
    """The full id of the checkout's commit. Refused: a tracked file changed, a file git neither knows nor ignores
    (the method environment as a link, not the folder scripts/setup.sh builds, is such a file), or a tracked file
    that git's status does not watch (``trip_set.hidden_files``: it may differ from its commit unseen)."""
    dirty = [line[3:] for line in git("status", "--porcelain", "--untracked-files=all").split("\n") if line.strip()]
    if dirty:
        more = f", and {len(dirty) - 6} more" if len(dirty) > 6 else ""
        raise Refused(f"the checkout is not clean: {', '.join(dirty[:6])}{more}. A run's record must name its code by "
                      "a commit alone")
    try:
        hidden = _trip_set().hidden_files(REPO)
    except ValueError as exc:
        raise Refused(str(exc))
    if hidden:
        more = f", and {len(hidden) - 6} more" if len(hidden) > 6 else ""
        raise Refused(f"{len(hidden)} tracked file(s) of the checkout are hidden from git's status (skip-worktree or "
                      f"assume-unchanged: {', '.join(hidden[:6])}{more}). A run's record must name its code by a "
                      "commit alone")
    return git("rev-parse", "HEAD").strip()


def out_dir(path, make: bool = True) -> Path:
    """OUT, made (``make``; a dry run makes nothing); refused inside the checkout unless git ignores it (its files
    would make the checkout not clean)."""
    out = Path(path).resolve()
    if out == REPO or REPO in out.parents:
        if subprocess.run(["git", "-C", str(REPO), "check-ignore", "-q", str(out)]).returncode != 0:
            raise Refused(f"{out} lies in the checkout and git does not ignore it: its files would make the checkout "
                          "not clean")
    if make:
        (out / "logs").mkdir(parents=True, exist_ok=True)
    return out


def store_of(machine: Optional[str]) -> Tuple[str, Path, Path]:
    """(the machine profile, the sealed areas folder it names, the experiments folder it names): what every run of
    the command reads, and where the runner makes every run's folder (``<experiments>/runs/<harness>/``)."""
    profile = machine or os.environ.get("MAPNAV_MACHINE")
    if not profile or not os.path.isfile(profile):
        raise Refused("name the machine profile the runs read (--machine FILE, or MAPNAV_MACHINE): it names the store")
    try:
        store = Path(D.profile_store(profile))
    except D.Refused as exc:
        raise Refused(str(exc))
    from mapnav_runner import machine as machine_mod
    try:
        experiments = Path(_own(machine_mod).load(profile).experiments)
    except (OSError, ValueError) as exc:
        raise Refused(f"machine profile {profile} cannot be read as the runner reads it: {exc}")
    return os.path.realpath(profile), store, experiments


def lines_of(path, text: Optional[str] = None) -> List[dict]:
    """A journal's lines (``text``: the journal's text as its caller read it once; None: the file ``path`` is read
    here). Refused: a line that is no whole JSON object (a write that was cut): a person takes the fragment out, and
    nothing else."""
    p = Path(path)
    if text is None:
        if not p.is_file():
            return []
        text = p.read_text(encoding="utf-8")
    out = []
    for n, line in enumerate(text.split("\n"), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except ValueError:
            row = None
        if not isinstance(row, dict):
            raise Refused(f"{p} line {n} is no whole JSON line (a write that was cut?): keep a copy of the file, take "
                          "that fragment out by hand and nothing else, then start again")
        out.append(row)
    return out


def add_line(path, row: dict) -> None:
    with open(path, "a", encoding="utf-8") as f:
        f.write(json.dumps(row) + "\n")
        f.flush()
        os.fsync(f.fileno())


def take_lock(folder: Path):
    """The lock ``LOCK`` of ``folder``, taken at once: the open lock file, or None when another process holds it.
    The file is made where it is not there yet."""
    f = open(Path(folder) / LOCK, "a+")
    try:
        fcntl.flock(f, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except OSError:
        f.close()
        return None
    return f


@contextlib.contextmanager
def one_command(out: Path, experiments: Path):
    """One command at a time in OUT and under the experiments folder: a second one could start a run that the first
    is about to start, and a trip would be walked twice. The judging program's table command takes the experiments
    folder's lock too while it reads the run folders (``clean_round_judgment.main``)."""
    held = []
    try:
        for folder in (out, experiments):
            folder.mkdir(parents=True, exist_ok=True)
            f = take_lock(folder)
            if f is None:
                raise Refused(f"another command of this program works in {folder} (its lock {LOCK} is held): one at "
                              "a time, since two could make one run twice")
            held.append(f)
        yield
    finally:
        for f in held:
            f.close()


# ----- a signal: the run in work is let finish --------------------------------------------------------------------
class Stop:
    """What a signal asked. The first one ends the command before its next run: the run in work goes on and is
    recorded, so no run is lost to it. A second one tells that run's runner to stop too; whatever it leaves is read
    as any other try."""
    asked: Optional[int] = None
    child: Optional[subprocess.Popen] = None


def _on_signal(signum, _frame) -> None:
    second = Stop.asked is not None
    Stop.asked = signum
    child = Stop.child
    if second and child is not None and child.poll() is None:
        try:
            os.killpg(child.pid, signal.SIGTERM)
        except OSError:
            pass
    os.write(2, (f"clean_round_walks: signal {signum}: " + ("the run in work is told to stop\n" if second else
             "no further run is started; the run in work is let finish (a second signal stops it too)\n")).encode())


@contextlib.contextmanager
def signals_noted():
    """SIGINT, SIGTERM and SIGHUP end the command between runs (``Stop``) while the block runs; the handlers of
    before are put back after it. Outside the main thread nothing is changed (a signal cannot be handled there)."""
    Stop.asked = None
    if threading.current_thread() is not threading.main_thread():
        yield
        return
    before = {s: signal.signal(s, _on_signal) for s in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP)}
    try:
        yield
    finally:
        for s, handler in before.items():
            signal.signal(s, handler)


def stop_asked(out: Path) -> Optional[str]:
    """Why the command starts nothing more: OUT/STOP is there, or a signal came."""
    if (out / STOP).exists():
        return "STOP was found"
    return f"signal {Stop.asked} came" if Stop.asked is not None else None


# ----- one run ----------------------------------------------------------------------------------------------------
def launch(argv: Sequence[str], log: Path, env: dict) -> int:
    """The runner once, its output in ``log``: its exit code. It runs in a session of its own, so that a Ctrl-C at
    the terminal reaches this command alone (``Stop``) and never cuts a run in work."""
    with open(log, "w", encoding="utf-8") as f:
        Stop.child = subprocess.Popen(list(argv), cwd=str(REPO), env=env, stdout=f, stderr=subprocess.STDOUT,
                                      stdin=subprocess.DEVNULL, start_new_session=True)
        try:
            return Stop.child.wait()
        finally:
            Stop.child = None


def run_argv(cell: Cell, profile: str, wait_gpu: int) -> List[str]:
    return [str(REPO / "mapnav"), "run", "--harness", cell.harness, *RUN_FLAGS, "--episode", cell.episode,
            "--setting", cell.setting, *cell.extra, "--machine", profile, "--wait-gpu", str(int(wait_gpu))]


_NAMED: dict = {}


def run_config(folder: Path) -> Optional[dict]:
    """A run's config as its folder keeps it: config.json in the folder (a sealed run), else the one on the
    evaluation side while the run is in work (``<experiments>/evaluation-side/<harness>/<run>/config.json``), else
    the ``config`` of its record; None where there is none."""
    for path in (folder / "config.json", folder.parents[2] / "evaluation-side" / folder.parent.name / folder.name
                 / "config.json", folder / "report.json"):
        doc = D.read_json(path) if path.is_file() else None
        if isinstance(doc, dict):
            doc = doc.get("config") if path.name == "report.json" else doc
            return doc if isinstance(doc, dict) else None
    return None


def episode_named(folder: Path) -> Optional[str]:
    """The episode a run folder's config names (``run_config``), kept for the process while its files are as they
    were."""
    key = [str(folder)]
    for name in ("config.json", "report.json"):
        try:
            st = (folder / name).stat()
            key += [name, st.st_mtime_ns, st.st_size]
        except OSError:
            pass
    key = tuple(key)
    if key not in _NAMED:
        cfg = run_config(folder)
        _NAMED[key] = cfg.get("episode_id") if isinstance(cfg, dict) else None
    return _NAMED[key]


def folders_of(experiments: Path, cell: Cell) -> List[Path]:
    """Every run folder of the cell's episode by its harness under the experiments folder, in name order: each whose
    name begins with the episode's id, and each other whose config names the episode (a run named by hand with
    ``--name``: ``reading`` reads it as an ending the lead rules on, never as the cell's run). ``readings`` puts them
    in the order they started."""
    runs = experiments / "runs" / cell.harness
    if not runs.is_dir():
        return []
    return [f for f in sorted(runs.iterdir()) if f.is_dir() and (f.name.startswith(f"{cell.episode}-")
                                                                  or episode_named(f) == cell.episode)]


def alive(cell: Cell) -> List[int]:
    """The processes of this machine that run the cell's episode with its harness now (read from /proc; none where
    it cannot be read): a run in work is never doubled. A flag is read as the runner's parser takes it: ``--episode
    X`` or ``--episode=X``."""
    out = []
    for p in Path("/proc").glob("[0-9]*"):
        if p.name == str(os.getpid()):
            continue
        try:
            words = (p / "cmdline").read_bytes().split(b"\0")
        except OSError:
            continue
        words = [w.decode("utf-8", "replace") for w in words]
        named = {}
        for i, word in enumerate(words):
            for flag in ("--harness", "--episode"):
                if word == flag and i + 1 < len(words):
                    named[flag] = words[i + 1]
                elif word.startswith(flag + "="):
                    named[flag] = word[len(flag) + 1:]
        if "run" in words and named.get("--harness") == cell.harness and named.get("--episode") == cell.episode:
            out.append(int(p.name))
    return sorted(out)


def technical(report: dict) -> bool:
    """Whether a run that did not complete ended for the infrastructure's cause: its status is not one of the
    method's own, its record shows no time limit (``time_limit``), and it either holds no verdict of the walk or
    says the infrastructure failed (the scorer's class D). A run that failed after its walk was scored (a later step
    raised) is not technical: its walk ended, and making it again unseen could trade one result for another."""
    if report.get("status") in D.OK_STATUSES | D.METHOD_STATUSES or time_limit(report):
        return False
    ev = report.get("evaluation")
    return not (isinstance(ev, dict) and isinstance(ev.get("success"), bool) and ev.get("failure_class") != "D")


def _number(value) -> Optional[float]:
    return float(value) if isinstance(value, (int, float)) and not isinstance(value, bool) else None


def time_limit(report: dict, who: str = "method") -> Optional[str]:
    """Why a run ended at a time limit (None: it did not), whatever its status, COMPLETED too: the method's own
    (its result's ``termination`` is ``wall_budget``: the walker, or the reference reader, ended its trip when its
    own wall time passed its ``max_wall_s``; ``oracle_route/trip.py``, ``ideal_reader/trip.py``), or the runner's (the
    record's ``method_wall_timeout``, status WALL_TIMEOUT: the runner stopped the method at its own limit, which
    comes later). The scorer's end reason, which follows them unless the simulator gave its own, is read too. Any
    one sign is enough. Such an end tells how fast the machine was, not how the trip went: it is no verdict and no
    technical failure, and the lead of the repair rules on it (``--again`` on a quiet machine). A step budget's end
    (``step_budget``) is the same on every machine and stays a verdict. ``who`` names the method in the words."""
    res = report.get("method_result") if isinstance(report.get("method_result"), dict) else {}
    ev = report.get("evaluation") if isinstance(report.get("evaluation"), dict) else {}
    if res.get("termination") == LIMIT_END or ev.get("end_reason") == LIMIT_END:
        used, limit = method_wall(report), method_limit(report)
        after = f"after {used:.1f} s of {limit:.1f} s" if used is not None and limit is not None else \
            "(its record does not say after how long)"
        return f"the {who}'s own time limit ended it {after}: the machine's pace, not the trip"
    if report.get("method_wall_timeout") not in (None, False) or report.get("status") == "WALL_TIMEOUT" \
            or ev.get("end_reason") == RUNNER_LIMIT_END:
        return "the runner's time limit ended it (WALL_TIMEOUT): the machine's pace, not the trip"
    return None


def method_wall(report: dict) -> Optional[float]:
    """The method's own wall seconds, from the run's record (its result's ``wall_s``); None where it does not say."""
    res = report.get("method_result") if isinstance(report.get("method_result"), dict) else {}
    return _number(res.get("wall_s"))


def method_limit(report: dict) -> Optional[float]:
    """The method's own time limit, from the run's own record: its result's ``max_wall_s``, else the record's cap
    (``config.caps.max_wall_s``: the walker's own limit is that cap). Never a number of this program's: the cap is
    the benchmark's (``mapnav_eval.run_config.COMPARISON_CAPS``) and may change. None where the record names none."""
    res = report.get("method_result") if isinstance(report.get("method_result"), dict) else {}
    cfg = report.get("config") if isinstance(report.get("config"), dict) else {}
    caps = cfg.get("caps") if isinstance(cfg.get("caps"), dict) else {}
    limit = _number(res.get("max_wall_s"))
    return limit if limit is not None else _number(caps.get("max_wall_s"))


def pace(report: dict) -> Optional[float]:
    """The share of its method's own time limit a run used (``method_wall`` over ``method_limit``); None where the
    record does not say."""
    used, limit = method_wall(report), method_limit(report)
    return used / limit if used is not None and limit else None


def warn_pace(name: str, report: dict) -> None:
    """A warning, in the command's output, for a run whose line is written and that used more than ``PACE_SHARE``
    of its method's own time limit: on a slower machine the same trip would have ended at the limit."""
    share = pace(report)
    if share is not None and share > PACE_SHARE:
        say(f"{name}: warning: its method used {method_wall(report)} s of its own time limit of "
            f"{method_limit(report)} s ({share:.0%}): the machine was slow; a run that ends at the limit is no "
            "verdict")


def verdict_problem(report: dict, cell: Cell) -> Optional[str]:
    """Why a completed run's record gives no verdict of the cell (None: it gives one)."""
    ev, caps = report.get("evaluation") or {}, (report.get("config") or {}).get("caps") or {}
    if not isinstance(ev.get("success"), bool):
        return "its record does not say whether it arrived"
    if cell.walk:
        walked, cap = ev.get("path_length_m"), caps.get("max_walk_m")
        if isinstance(walked, bool) or isinstance(cap, bool) or not isinstance(walked, (int, float)) \
                or not isinstance(cap, (int, float)):
            return "its record does not say how far it walked or its cap"
    return None


def seal_problems(report: dict) -> List[str]:
    """Why a completed run's record is no sealed run: the checkout not clean when it ran, files of the method's
    code changed, or the method not in its own interpreter."""
    src, out = report.get("method_source") or {}, []
    if (report.get("worktree") or {}).get("clean") is not True:
        out.append("its record says the checkout was not clean")
    if src.get("dirty_files") != 0:
        out.append(f"its record names {src.get('dirty_files')} changed files of the method's code")
    if ((report.get("sandbox") or {}).get("method_interpreter") or {}).get("isolated") is not True:
        out.append("the method did not run in its own interpreter")
    return out


def started_at(report: dict) -> Optional[Tuple]:
    """The start a run asked the simulator for, as its record names it (x, y, yaw_deg); None: it names none (the
    run ended before its start was checked)."""
    asked = (report.get("start_verification") or {}).get("requested_start")
    if not isinstance(asked, dict) or any(isinstance(asked.get(k), bool) or not isinstance(asked.get(k), (int, float))
                                          for k in ("x", "y", "yaw_deg")):
        return None
    return tuple(float(asked[k]) for k in ("x", "y", "yaw_deg"))


_NONE = object()


def config_problems(cfg: dict, cell: Cell, profile: str) -> List[str]:
    """Why a run's config is not the config of the cell's run: its design, episode, setting, purpose and mode, its
    options as a whole, and then every field of it, held to the config the runner makes of this program's own
    command for the cell (``planned``): the walk cap and its rule (the cap table's for the row, never a cap the run
    was given), the budgets, the body, the repeat, the rig, the plug-ins, and every field a later runner adds. Only
    the run's name is its own. It names fields, never their values."""
    out = [f"its {said} is {got!r}, not {want!r}" for said, got, want in (
        ("design", cfg.get("design"), cell.harness), ("episode", cfg.get("episode_id"), cell.episode),
        ("setting", cfg.get("setting"), cell.setting), ("purpose", cfg.get("purpose"), "comparison"),
        ("mode", cfg.get("mode"), "full")) if got != want]
    options = cfg.get("options")
    if options != dict(cell.options):
        named = sorted(set(options or {}) | set(dict(cell.options))) if isinstance(options, dict) else []
        out.append(f"its options are not the cell's ({', '.join(named) or 'none named'})")
    want = planned(cell, profile)["config"]
    said = {"design", "episode_id", "setting", "purpose", "mode", "options", "run_name"}
    differ = sorted(k for k in set(want) | set(cfg) if k not in said and want.get(k, _NONE) != cfg.get(k, _NONE))
    if differ:
        out.append(f"its config is not the one this program's command gives the runner ({', '.join(differ)})")
    return out


def cell_problems(report: dict, cell: Cell, profile: str) -> List[str]:
    """Why a run's record is not a run of this cell: its config (``config_problems``), the harness config it ran
    with (``config_sha256``) and the machine profile it read, the world it ran in (where the cell names one) and the
    start it ran from (where the cell names one: a run from another start is a run of the trip's row as an earlier
    draw had it). A record that names no world or no start yet (a run that ended before them) is held by the rest."""
    cfg = report.get("config")
    out = config_problems(cfg if isinstance(cfg, dict) else {}, cell, profile)
    plan = planned(cell, profile)
    if report.get("config_sha256") != plan["config_sha256"]:
        out.append("it ran with another harness config (config_sha256)")
    if (report.get("runner") or {}).get("machine_profile") != plan["machine_profile"]:
        out.append("it read another machine profile")
    if cell.world is not None:
        ran = (report.get("row_identity") or {}).get("world_sha256")
        if ran not in (None, cell.world):
            out.append(f"it ran in the world {str(ran)[:12]}, not in the cell's {cell.world[:12]}")
    if cell.start is not None and started_at(report) not in (None, cell.start):
        out.append("it started from another start than the trip's row in the store names now")
    return out


def utc(text, form: str) -> Optional[float]:
    try:
        return dt.datetime.strptime(str(text), form).replace(tzinfo=dt.timezone.utc).timestamp()
    except ValueError:
        return None


def record_start(report: Optional[dict], manifest: dict) -> Optional[float]:
    """When a sealed run started, by its own folder: its seal's time (manifest ``finalized_utc``) less its wall time
    (report ``wall_s``, from its start to its seal); None when either is not there."""
    sealed, wall = utc(manifest.get("finalized_utc"), "%Y-%m-%dT%H:%M:%SZ"), (report or {}).get("wall_s")
    if sealed is None or isinstance(wall, bool) or not isinstance(wall, (int, float)) or wall < 0:
        return None
    return sealed - float(wall)


def name_problem(name: str, cell: Cell, cfg: dict, manifest: dict, report: Optional[dict]) -> Optional[str]:
    """Why a run folder of the cell's episode is not named as the runner names a run of it (None: it is). The runner
    names a run ``<episode>-r0-<UTC time>`` when it plans it (``episode.default_run_name``; ``--name`` gives any
    name, ``--repeat`` another number), and its config (``run_name``) and its manifest (``run_id``) name it so.

    The name's time must be its run's: the runner names a run, prepares it, waits for the GPU (report
    ``gpu_lock.waited_s``), then starts it (``record_start``: its seal's time, cut to the second, less its wall
    time; later still by the time the seal took to list the folder). So a run starts after its name's time by the
    wait and the preparing (5.6 s on the round's first walk). A start more than ``START_TOLERANCE_S`` (10 minutes)
    after that, or more than 2 s before it (both times are cut to the second), is no start of the run so named."""
    m = re.fullmatch(re.escape(cell.episode) + RUN_NAME, name)
    named = utc(m.group(1), "%Y%m%dT%H%M%SZ") if m else None
    if named is None:
        return f"its name is not {cell.episode}-r0-<UTC time>"
    if manifest.get("run_id") != name:
        return "its manifest names another run"
    ran_as = cfg.get("run_name")
    if (report is not None or ran_as is not None) and ran_as != name:      # a record must name its run
        return "its config names another run"
    start = record_start(report, manifest)
    waited = ((report or {}).get("gpu_lock") or {}).get("waited_s")
    waited = float(waited) if isinstance(waited, (int, float)) and not isinstance(waited, bool) else 0.0
    if start is not None and not -2.0 <= start - waited - named <= START_TOLERANCE_S:
        return f"its name's time and its record's start are {start - waited - named:.0f} s apart"
    return None


def when(name: str, report: Optional[dict], manifest: dict) -> Optional[float]:
    """When a run started, for the order of a cell's runs: its record's start (``record_start``), else its name's
    time; None when neither is known."""
    start = record_start(report, manifest)
    if start is not None:
        return start
    m = re.search(RUN_NAME + "$", name)
    return utc(m.group(1), "%Y%m%dT%H%M%SZ") if m else None


class Code:
    """Whether a commit is this checkout's code: the checkout's commit, or one of one history with it between which
    no file that may decide a walk differs (``trip_set.one_history``, ``changed_between``). Where a plan pins a
    commit (``pinned``: the reference runs of the paid round), that commit alone."""

    def __init__(self, head: str, pinned: Optional[str] = None):
        self.head, self.pinned, self.memo = head, pinned, {head: True}

    def same(self, commit) -> bool:
        if not isinstance(commit, str) or not FULL_COMMIT.fullmatch(commit):
            return False
        if self.pinned is not None:
            return commit == self.pinned
        if commit not in self.memo:
            TS = _trip_set()
            ok = TS.one_history(REPO, commit, self.head)
            if ok:
                try:
                    ok = not TS.changed_between(REPO, commit, self.head)[1]
                except ValueError:
                    ok = False
            self.memo[commit] = ok
        return self.memo[commit]


def reading(folder: Path, cell: Cell, code: Code, profile: str) -> dict:
    """What one run folder of the cell's episode is to the cell, for runs started with the machine profile
    ``profile``: {"run", "status", "kind", "why", "report", "when", "own"} (``when``: its start, ``when``; ``own``:
    its record is sealed, named by the runner's rule, of the cell and of this code, so that its ending is read).

    kind "other"      a run of another cell or another episode (its record says so), a run made otherwise than this
                      program makes the cell's run (``cell_problems``), or a run of other code: nothing to the cell;
         "open"       no record, and the open manifest the runner makes with the folder: the run is in work, or it
                      died (``Runs.state``: a live run when its folder was written lately, else an ending the lead
                      rules on, since without a record its start is not known and its name alone does not place it);
         "busy"       the simulator had no room for it (SIM_BUSY): nothing ran; no try;
         "technical"  it ended without a walk for the infrastructure's cause (``technical``);
         "run"        it completed as this code's sealed run of the cell, with a verdict: the first such run is the
                      cell's run;
         "ruling"     any other ending: the lead of the repair rules on it (``why`` says what it is), a time limit
                      among them (``time_limit``), on a completed run too. So is a folder whose record is not the
                      one its run sealed (the runner's own check, ``run_manifest.verify``, which ``./mapnav compare``
                      holds every record to), one with no record and no open manifest, and one not named by the
                      runner's rule (``name_problem``)."""
    from mapnav_runner import run_manifest
    report = D.read_json(folder / "report.json")
    report = report if isinstance(report, dict) else None
    manifest = D.read_json(folder / run_manifest.MANIFEST)
    manifest = manifest if isinstance(manifest, dict) else {}
    cfg = report.get("config") if report is not None else run_config(folder)
    cfg = cfg if isinstance(cfg, dict) else {}
    status = report.get("status") if report is not None else None
    out = {"run": folder.name, "status": status, "report": report or {}, "when": when(folder.name, report, manifest),
           "own": False}
    if report is not None:
        broken = _own(run_manifest).verify(folder)
        if broken is not None:
            return {**out, "kind": "ruling", "why": "its record is not the one its run sealed ("
                                                    f"{broken.replace(str(folder), folder.name)[:200]})"}
    elif manifest.get("status") != run_manifest.OPEN:
        return {**out, "kind": "ruling", "why": "it holds no record and no open manifest: the runner did not leave it "
                                                "so"}
    if cfg.get("episode_id") not in (None, cell.episode):
        return {**out, "kind": "other", "why": f"its episode is {cfg.get('episode_id')!r}, not {cell.episode!r}"}
    misnamed = name_problem(folder.name, cell, cfg, manifest, report)
    if misnamed:
        return {**out, "kind": "ruling", "why": f"a run folder of this episode not named by the runner's rule "
                                                f"({misnamed})"}
    if report is None:
        not_cell = config_problems(cfg, cell, profile) if cfg else []
        if not_cell:
            return {**out, "kind": "other", "why": "; ".join(not_cell)}
        return {**out, "kind": "open", "why": "it holds no record (its runner died, or it is in work): its start "
                                              "is not known from a record"}
    commit = (report.get("method_source") or {}).get("commit")
    not_cell = cell_problems(report, cell, profile)
    if not_cell:
        return {**out, "kind": "other", "why": "; ".join(not_cell)}
    if commit is not None and not code.same(commit):
        return {**out, "kind": "other", "why": f"it ran on other code ({str(commit)[:12]})"}
    out["own"] = commit is not None
    if status == SIM_BUSY:
        return {**out, "kind": "busy", "why": "the simulator had no room for it: nothing ran"}
    limit = time_limit(report, "walker" if cell.harness == WALKER else "reference reader")
    if limit:
        return {**out, "kind": "ruling", "why": limit}
    if status == "COMPLETED":
        problems = seal_problems(report)
        if commit is None:
            problems.append("its record names no commit of the method's code")
        if cell.start is not None and started_at(report) is None:
            problems.append("its record names no start")
        if cell.world is not None and (report.get("row_identity") or {}).get("world_sha256") is None:
            problems.append("its record names no world")
        no_verdict = verdict_problem(report, cell)
        if no_verdict:
            problems.append(no_verdict)
        return {**out, "kind": "ruling" if problems else "run", "why": "; ".join(problems) or "completed"}
    if technical(report):
        return {**out, "kind": "technical", "why": f"it ended {status}"}
    return {**out, "kind": "ruling", "why": f"it ended {status}"}


def readings(experiments: Path, cell: Cell, code: Code, profile: str) -> List[dict]:
    """``reading`` of every run folder of the cell's episode (``folders_of``), in the order the runs started: by the
    start their records give, else by their names' time. A folder with neither comes first: it is never passed
    over as later than the cell's run."""
    seen = [reading(f, cell, code, profile) for f in folders_of(experiments, cell)]
    return sorted(seen, key=lambda r: (r["when"] is not None, r["when"] or 0.0, r["run"]))


def newest_write(folder: Path) -> float:
    """When the folder, or a file directly in it or in its ``method`` folder, was last written."""
    times = []
    for d in (folder, folder / "method"):
        try:
            times += [d.stat().st_mtime] + [f.stat().st_mtime for f in d.iterdir()]
        except OSError:
            pass
    return max(times, default=0.0)


def run_once(cell: Cell, argv: Sequence[str], out: Path, experiments: Path, start_no: int) -> dict:
    """One try of one run, read as the paid round's driver reads a try (``clean_round.classify``), but for what is
    technical (``technical``): {rc, kind (result, method, technical, busy, refused, ruling), status, folder, report,
    log, wall_s}. The run's folder is the one its own output names; without that line, the one folder of its
    episode that was not there before the try (a runner that died after its record and before its last line). A try
    that left a folder without a record is no technical try (kind "ruling"): its start is not known from a record."""
    stem = "".join(c if c.isalnum() or c in "-_" else "_" for c in cell.name)
    log = out / "logs" / f"{stem}_{now()}_start{start_no}.log"
    before = set(folders_of(experiments, cell))
    t0 = time.time()
    rc = launch(argv, log, dict(os.environ, PYTHONDONTWRITEBYTECODE="1"))
    said = D.said_folder(log)
    folder = Path(said) if said and Path(said).is_dir() else None
    if folder is None:
        new = [f for f in folders_of(experiments, cell) if f not in before]
        folder = new[0] if len(new) == 1 else None
    kind, status = D.classify(rc, folder)
    report = D.read_json(folder / "report.json") if folder else None
    report = report if isinstance(report, dict) else {}
    if kind == "technical" and report and not technical(report):
        kind = "method"                     # its walk ended and was scored, or a time limit ended it: the lead rules
    elif kind == "technical" and folder is not None and not report:
        kind = "ruling"                     # a folder without a record: the lead rules on it (then --again)
    return {"rc": rc, "kind": kind, "status": status, "folder": folder, "log": log.name, "report": report,
            "wall_s": round(time.time() - t0, 1)}


def outside(folder: Path, experiments: Path, cell: Cell) -> Optional[str]:
    """Why a try's folder is not where the command's runs are made (None: it is): every run folder of the command
    lies in ``<experiments>/runs/<harness>/`` (resolved). A runner that made it elsewhere read another machine
    profile than the command holds its runs to; every later try would go there too."""
    want = (Path(experiments) / "runs" / cell.harness).resolve()
    if Path(folder).resolve().parent != want:
        return f"the runner made its folder in {Path(folder).resolve().parent}, not in {want}"
    return None


def facts(end: dict) -> dict:
    """What a line keeps of a run beside its verdict: numbers and ids from its record (the method's own wall seconds
    and its own time limit among them: ``method_wall_s``, ``method_max_wall_s``), the experiments folder its run
    lies in, and the other folders of its cell at the moment the line is written (``earlier``: before it, whatever
    their ending; ``answered``: those of them a ruling of the lead answered, ``--again`` or ``--failed``;
    ``later``: after it, never counted)."""
    report = end["report"]
    ev, res = report.get("evaluation") or {}, report.get("method_result") or {}
    return {"end_reason": ev.get("end_reason"), "d_footprint_m": ev.get("d_footprint_m"),
            "path_length_m": ev.get("path_length_m"), "ref_length_m": ev.get("ref_length_m"), "spl": ev.get("spl"),
            "steps": res.get("steps"), "method_wall_s": method_wall(report), "method_max_wall_s": method_limit(report),
            "world_sha256": (report.get("row_identity") or {}).get("world_sha256"),
            "stage_sha256": (report.get("loaded_identity") or {}).get("stage_sha256"),
            "harness_version": report.get("harness_version"),
            "inputs_commit": ((report.get("inputs") or {}).get("built_from") or {}).get("commit"),
            "run": end["folder"].name if end["folder"] else None, "wall_s": end["wall_s"], "at": now(),
            "experiments": end.get("experiments"), "earlier": end.get("earlier", []),
            "answered": end.get("answered", []), "later": end.get("later", [])}


def tries_of(out: Path, name: str) -> Tuple[int, int, int]:
    """(the tries of the run ``name`` in this OUT since the lead's last ruling that ended for a technical cause and
    left no run folder, every try of it so far, every start of its command so far), from OUT/attempts.jsonl. A try
    is a start line; one that ended busy or refused was no try. A try that left a folder is counted by its folder,
    whichever OUT made it (``Runs.state``). ``--again`` (the lead's ruling) starts the count that ``--tries`` bounds
    anew."""
    counted = tries = starts = 0
    for x in lines_of(out / "attempts.jsonl"):
        if x.get("name") != name:
            continue
        kind = x.get("kind")
        if kind == "again":
            counted = 0
        elif kind == "start":
            tries, starts = tries + 1, starts + 1
        elif kind in ("busy", "refused"):
            tries = max(0, tries - 1)
        elif kind == "technical" and not x.get("run"):
            counted += 1
    return counted, tries, starts


def answered(out: Path, name: str) -> set:
    """The run folders of ``name`` that a ruling of the lead has answered (the lines of ``--again`` and
    ``--failed``)."""
    return {run for x in lines_of(out / "attempts.jsonl") if x.get("name") == name
            and x.get("kind") in ("again", "failed") for run in x.get("answers") or []}


def known(out: Path, name: str) -> set:
    """The run folders the tries file names for ``name`` already."""
    return {x.get("run") for x in lines_of(out / "attempts.jsonl") if x.get("name") == name and x.get("run")}


def brief(r: dict) -> dict:
    """A run folder as a line names it: its name, its status and, where its record gives one, its verdict."""
    ev = r["report"].get("evaluation") if r["report"] else None
    return {"run": r["run"], "status": r["status"], "success": ev.get("success") if isinstance(ev, dict) else None}


def pause(seconds: float) -> None:
    time.sleep(seconds)


class Runs:
    """One command's runs: its folder, the experiments folder its runs' folders are made in, the checkout's commit,
    how often a run may be tried for a technical cause, the runs a person asked for again, the commit a plan pins
    (the reference runs: only runs of that commit are the cells'), the machine profile its runs read and the sha256
    it must keep before every try, the commit the folders are read with (the walks marker's, once there is one;
    else the checkout's), and how many runs in a row the runner refused or left without a run that counts."""

    def __init__(self, out: Path, experiments: Path, head: str, tries: int, again: Sequence[str] = (),
                 pinned: Optional[str] = None, profile: Optional[str] = None, profile_sha256: Optional[str] = None,
                 read_with: Optional[str] = None):
        self.out, self.experiments, self.head, self.tries = out, experiments, head, tries
        self.again, self.code, self.profile = set(again or ()), Code(read_with or head, pinned), profile
        self.profile_sha256 = profile_sha256
        self.refused, self.bad, self.ended = 0, [], set()       # ended: folders whose runner this command saw end

    def profile_held(self) -> None:
        """Refused, before a try, when the machine profile is not as it was (``profile_sha256``): a profile edited
        while the command runs could send the runs to another experiments folder or another store."""
        if self.profile and self.profile_sha256 and (not Path(self.profile).is_file()
                                                     or sha256_file(self.profile) != self.profile_sha256):
            raise Refused(f"the machine profile {self.profile} is not the one this command holds its runs to (its "
                          "sha256 changed): nothing more is started")

    def state(self, cell: Cell) -> dict:
        """What the run folders and the tries file say of the cell, with nothing written: {"do", "why", "mine" (the
        folders that are this cell's, in the order they started), ...}. ``do`` is "found" (its run is there:
        ``end``, the line's run, and ``rulings``, the endings before it that a ``--again`` answers with it), "wait" (a
        run of it is alive), "ruling" (the lead rules first: an ending that waits for a ruling lies before its first
        completed run, or there is none), "tries" (no try is left) or "run" (a try may start; ``rulings`` and
        ``technical`` are the endings a ``--again`` answers with it, ``over`` whether the tries were used up). A
        folder without a record that is no live run waits for the lead's ruling as any such ending: its start is
        not known from a record, and its name alone never places it before a walk."""
        mine = [r for r in readings(self.experiments, cell, self.code, self.profile) if r["kind"] != "other"]
        pids = alive(cell)
        if pids:
            return {"do": "wait", "mine": mine,
                    "why": f"a run of its episode is alive (process {pids[0]}): it is waited for, never doubled"}
        fresh = [r for r in mine if r["kind"] == "open" and r["run"] not in self.ended
                 and time.time() - newest_write(self.experiments / "runs" / cell.harness / r["run"]) < OPEN_FRESH_S]
        if fresh:
            return {"do": "wait", "mine": mine,
                    "why": f"the run folder {fresh[0]['run']} has no record and was written in the last "
                           f"{OPEN_FRESH_S} seconds: a run in work is never doubled"}
        answers = answered(self.out, cell.name)
        done = [r for r in mine if r["kind"] == "run"]
        held = ("ruling", "open")           # an ending the lead rules on; a folder without a record, not in work
        if done:
            first = done[0]
            at = mine.index(first)
            rulings = [r for r in mine[:at] if r["kind"] in held and r["run"] not in answers]
            if cell.name not in self.again and rulings:
                return {"do": "ruling", "mine": mine, "why": waits_for_ruling(rulings)}
            end = {"rc": 0, "kind": "result", "status": first["status"], "report": first["report"], "log": None,
                   "folder": self.experiments / "runs" / cell.harness / first["run"],
                   "wall_s": first["report"].get("wall_s"), "experiments": os.path.realpath(self.experiments),
                   "earlier": [brief(r) for r in mine[:at]], "later": [brief(r) for r in mine[at + 1:]],
                   "answered": [r["run"] for r in mine[:at] if r["run"] in answers]}
            return {"do": "found", "mine": mine, "end": end, "rulings": rulings, "technical": [],
                    "why": f"its run {first['run']} is there"}
        rulings = [r for r in mine if r["kind"] in held and r["run"] not in answers]
        spent = [r for r in mine if r["kind"] == "technical" and r["run"] not in answers]
        counted = len(spent) + tries_of(self.out, cell.name)[0]
        over = counted >= self.tries
        if rulings and cell.name not in self.again:
            return {"do": "ruling", "mine": mine, "why": waits_for_ruling(rulings)}
        if over and cell.name not in self.again:
            return {"do": "tries", "mine": mine,
                    "why": f"{counted} tries of it left no record or ended for a technical cause: the lead of the "
                           "repair looks at the cause (then --again)"}
        return {"do": "run", "mine": mine, "rulings": rulings, "technical": spent, "over": over, "counted": counted,
                "why": ""}

    def note_found(self, cell: Cell, mine: Sequence[dict]) -> None:
        """A line in the tries file for every folder of the cell that it does not name yet (a run of a command
        that died, or of another OUT)."""
        named = known(self.out, cell.name)
        for r in mine:
            if r["run"] not in named:
                add_line(self.out / "attempts.jsonl", {"name": cell.name, "kind": "found", **brief(r),
                                                       "reading": r["kind"], "why": r["why"], "at": now()})

    def one(self, cell: Cell, argv: Sequence[str]) -> Tuple[Optional[dict], Optional[str]]:
        """The cell's run: (its end, None), the end always that of the cell's first completed run as the run folders
        say at that moment (``state``, read before every try and after it), so that a run another made meanwhile, a
        try the simulator had no room for, or a run that started first while this command's run waited is never
        passed over; (None, why) when the cell stays open. The end's ``made`` names the run this call made, if any:
        when it is not the cell's first, the caller writes the first's line and stops. A busy simulator is waited
        for and is no try. Every try is kept in OUT/attempts.jsonl, a line before it and a line after; a ``--again``
        is kept there with the folders it answers."""
        tries_file = self.out / "attempts.jsonl"
        made, tried = None, 0
        while True:
            st = self.state(cell)
            self.note_found(cell, st["mine"])
            if cell.name in self.again and (st.get("rulings") or st.get("over")):
                self.again.discard(cell.name)                  # the lead's ruling answers what is there now, once
                after = "; ".join(f"{r['run']}: {r['why']}" for r in st["rulings"]) or "the tries for a technical cause"
                add_line(tries_file, {"name": cell.name, "kind": "again", "after": after, "commit": self.head,
                                      "answers": [r["run"] for r in st["rulings"] + st["technical"]], "at": now()})
                continue
            self.again.discard(cell.name)                      # it answers what is there when the call starts
            if st["do"] != "run":
                break
            why = stop_asked(self.out)
            if why:
                return None, f"{why} before a try"
            if max(st["counted"], tried) >= self.tries:
                return self.not_completed(cell, f"{max(st['counted'], tried)} tries left no record or ended for a "
                                                "technical cause")
            self.profile_held()
            _, tries, starts = tries_of(self.out, cell.name)
            attempt = tries + 1
            add_line(tries_file, {"name": cell.name, "kind": "start", "try": attempt, "commit": self.head,
                                  "at": now()})
            end = run_once(cell, argv, self.out, self.experiments, starts + 1)
            if end["folder"] is not None:
                self.ended.add(end["folder"].name)
            row = {"name": cell.name, "try": attempt, "rc": end["rc"], "kind": end["kind"], "status": end["status"],
                   "run": end["folder"].name if end["folder"] else None, "log": end["log"], "wall_s": end["wall_s"],
                   "commit": self.head, "at": now()}
            elsewhere = outside(end["folder"], self.experiments, cell) if end["folder"] is not None else None
            if elsewhere:
                add_line(tries_file, {**row, "problems": [elsewhere]})
                raise Refused(f"the run {cell.name}: {elsewhere}: the runner read another machine profile than this "
                              f"command holds its runs to; nothing more is started (OUT/logs/{end['log']})")
            if end["kind"] == "busy":
                add_line(tries_file, row)
                pause(BUSY_SLEEP_S)
                continue
            if end["kind"] == "refused":
                add_line(tries_file, row)
                self.refused += 1
                if self.refused >= REFUSED_IN_A_ROW:
                    raise Refused(f"the runner refused the run {cell.name} (exit {end['rc']}, OUT/logs/{end['log']}), "
                                  f"{self.refused} runs in a row: the cause is the set-up, nothing more is started")
                return None, f"the runner refused it (OUT/logs/{end['log']})"
            self.refused = 0
            got = reading(end["folder"], cell, self.code, self.profile) if end["folder"] is not None else None
            if got is not None and got["kind"] == "other" and end["status"] != "COMPLETED":
                add_line(tries_file, {**row, "problems": [got["why"]]})
                raise Refused(f"the run {cell.name} ended {end['status']}, but {got['why']}: the runner does not make "
                              "the run this program asks for, and every later run would have the same fault")
            if end["kind"] == "technical":
                add_line(tries_file, {**row, "cause": D.class_d_cause(end["folder"], end["status"])})
                tried += 1
                continue
            if end["kind"] == "ruling":                    # a folder without a record (``run_once``)
                add_line(tries_file, row)
                return self.not_completed(cell, f"its folder {end['folder'].name} holds no record: the lead of the "
                                                "repair rules on it (then --again)")
            limit = time_limit(end["report"], "walker" if cell.harness == WALKER else "reference reader") \
                if end["report"] else None
            if end["status"] != "COMPLETED" or (limit and got is not None and got["kind"] == "ruling"):
                add_line(tries_file, {**row, "kind": "method", "problems": [limit]} if limit else row)
                return self.not_completed(cell, f"{limit or 'it ended ' + str(end['status'])}: the lead of the "
                                                "repair rules on it (then --again)")
            problems = [] if got is not None and got["kind"] == "run" else [got["why"] if got else "it left no folder"]
            add_line(tries_file, {**row, "problems": problems})
            if problems:
                raise Refused(f"the run {cell.name} completed, but {'; '.join(problems)}: no line is written for it, "
                              "and every later run would have the same fault")
            made = end["folder"].name
        if st["do"] == "found":
            self.bad = []
            return {**st["end"], "made": made}, None
        return self.not_completed(cell, st["why"]) if tried and made is None else (None, st["why"])

    def not_completed(self, cell: Cell, why: str) -> Tuple[None, str]:
        """A run of this command that ended without a run that counts (no completed record, or a completed record a
        time limit ended): it stays open; so many in a row stop the command."""
        self.bad.append(cell.name)
        if len(self.bad) >= NOT_COMPLETED_IN_A_ROW:
            raise Refused(f"{len(self.bad)} runs in a row ended without a run that counts ({', '.join(self.bad)}; "
                          f"the last: {why}): the cause is the set-up, nothing more is started")
        return None, why


def waits_for_ruling(rulings: Sequence[dict]) -> str:
    said = "; ".join(f"{r['run']}: {r['why']}" for r in rulings[:3])
    return (f"an earlier run of it gave no run that counts ({said}): the lead of the repair rules on it (then "
            "--again)")


def plan_commit(plan_file: Path, head: str, what: str) -> Optional[str]:
    """The reference runs are made on the commit the paid round runs on: refused when the plan pins a commit and
    the checkout is not at it. Returns the commit the plan pins; None, and said, for a plan that pins none yet (the
    tracked plan cannot name its own commit: the frozen plan, given with ``--plan``, does): its runs are a practice.
    Every line of a reference run keeps which it was (``plan_commit``)."""
    try:
        pinned = (json.loads(Path(plan_file).read_text(encoding="utf-8")).get("gates") or {}).get("commit")
    except (OSError, ValueError, AttributeError) as exc:
        raise Refused(f"the plan {plan_file} cannot be read ({exc})")
    if isinstance(pinned, str) and FULL_COMMIT.fullmatch(pinned):
        if pinned != head:
            raise Refused(f"the plan {plan_file} pins the commit {pinned[:12]} and this checkout is at {head[:12]}: "
                          f"{what} are made on the commit the paid round runs on")
        return pinned
    say(f"the plan {plan_file} pins no commit yet: {what} made now are a practice, not the round's")
    return None


# ----- the free walks ---------------------------------------------------------------------------------------------
def store_marks(store: Path) -> set:
    """The trips whose rows in the store carry the not-sound mark (a marked row is refused by every run)."""
    TS = _trip_set()
    out = set()
    for a in TS.AREAS:
        for r in TS.rows_of((Path(store) / TS.ROWS_FILE.format(area=a)).read_bytes()):
            if r.get(TS.NOT_SOUND):
                out.add(f"{a}-{int(r['slot']):04d}")
    return out


def walks_state(tables_dir: Path, out: Path, store: Path, head: str) -> dict:
    """Every check of the ``walks`` command, and what is left to walk: {"heads", "walked", "doc", "todo"}."""
    TS = _trip_set()
    tables = {a: J.read_area(tables_dir, a) for a in J.AREAS}
    heads = {a: h for a, (h, _) in tables.items()}
    commits = {h["commit"] for h in heads.values()}
    if len(commits) != 1 or any(h["changed"] for h in heads.values()):
        raise Refused(f"the tables are of {len(commits)} commits, or of a checkout with tracked files changed")
    made_on = commits.pop()
    if made_on != head:
        if subprocess.run(["git", "-C", str(REPO), "merge-base", "--is-ancestor", made_on, head]).returncode != 0:
            raise Refused(f"the tables were made on {made_on[:12]}, which is not this checkout's commit {head[:12]} "
                          "or in its history")
        own = J.changed_between(made_on, head)[1]
        if own:
            more = f", and {len(own) - 12} more" if len(own) > 12 else ""
            raise Refused(f"files that may decide a walk differ between the tables' commit {made_on[:12]} and this "
                          f"checkout's {head[:12]}: {', '.join(own[:12])}{more}: make the tables on this commit")
    texts = J.newest([h["texts"] for h in heads.values()])
    walks_file = out / "walks.jsonl"
    lines_of(walks_file)                               # a cut line is refused here, in one line
    walked = J.read_walks(walks_file if walks_file.is_file() else None)
    if walked:                                         # the lines already there are this code's, or OUT is another's
        try:
            J.walks_record(walks_file, [c for _, c, _ in walked.values()], made_on)
        except SystemExit as exc:
            raise Refused(f"{walks_file} holds walks that are not this code's ({exc}): they are no walks of these "
                          "tables; give the command an OUT folder of its own")
    rules = J.assemble(tables, {}, store=str(store), import_log="0" * 64, texts=texts)       # the rules alone
    doc = J.assemble(tables, walked, store=str(store), import_log="0" * 64, texts=texts)     # and the walks so far
    marked = TS.manifest_marks(REPO)
    problems = TS.rows_problems(rules, store)
    by_rules = TS.marks_problems(rules, marked)
    if by_rules and TS.marks_problems(doc, marked):
        problems += by_rules          # neither the second draw's marks nor, with the walks that failed, the final one's
    in_store = store_marks(store)
    if in_store != marked:
        odd = sorted(in_store ^ marked, key=lambda t: (TS.area(t), TS.slot(t)))
        problems.append(f"the store's rows and the manifests do not mark the same trips ({', '.join(odd)})")
    if problems:
        raise Refused("; ".join(problems) + ". The second draw comes before the walks "
                      "(docs/CLEAN_ROUND_TRIP_SET.md, the order)")
    return {"heads": heads, "walked": walked, "doc": doc, "todo": TS.unjudged_walks(doc), "made_on": made_on}


def read_marker(tables_dir) -> Optional[dict]:
    """The walks marker beside the tables (``MARKER``), None when there is none. Refused: one that cannot be read
    (a person looks at it: it is never written over)."""
    path = Path(tables_dir) / MARKER
    if not path.exists():
        return None
    doc = D.read_json(path)
    tables = doc.get("tables") if isinstance(doc, dict) else None
    if not isinstance(doc, dict) or doc.get("schema") != MARKER_SCHEMA \
            or not all(isinstance(doc.get(k), str) for k in MARKED if k != "tables") \
            or not all(isinstance(doc.get(k), str) and FULL_COMMIT.fullmatch(doc[k])
                       for k in ("commit", "tables_commit")) \
            or not (isinstance(tables, dict) and sorted(tables) == sorted(f"ml{a}" for a in J.AREAS)
                    and all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in tables.values())):
        raise Refused(f"the walks marker {path} cannot be read as one: a person looks at it (it is never written "
                      "over)")
    return doc


def tables_named(heads: dict) -> dict:
    """The six tables by sha256, as the judgment names them ({"ml<AREA>": the sha256 of final_check_<AREA>.csv},
    ``clean_round_judgment.read_area``): what a walks marker binds its walks to."""
    return {f"ml{a}": heads[a]["table_sha256"] for a in J.AREAS}


def walks_marker(tables_dir: Path, out: Path, experiments: Path, store: Path, profile: str, head: str,
                 tables_commit: str, write: bool, tables: dict) -> dict:
    """The tables' walks marker (TABLES/walks_marker.json): written once, by the first walks command, under its
    locks: the one experiments folder every walk of these tables is made in, the store and the machine profile its
    runs read (the profile's sha256 too: a run is held to what the runner makes of the profile), the six tables by
    sha256 (``tables``, ``tables_named``), the commit and the time of that first command. A trip is walked once,
    and the run folders are the record of it: so they lie in one experiments folder, and the judging program reads
    that one alone. Refused: a later command with another experiments folder, store or profile, with the profile
    changed, or with other tables than the marker's; a checkout whose commit is not the marker's, or of one history
    with it with no file that may decide a walk changed (the folders are read with the marker's commit, ``Code``);
    lines in OUT's walks file while the tables have no marker (they were made before it), and lines that name
    another experiments folder (or none). A copy of the tables folder carries no marker: this program cannot see
    it, and the final judgment's import record names the marker by sha256 (the frozen plan pins that sha256)."""
    want = {"experiments": os.path.realpath(experiments), "store": os.path.realpath(store),
            "profile": os.path.realpath(profile), "profile_sha256": sha256_file(profile), "tables": dict(tables)}
    path, lines = Path(tables_dir) / MARKER, lines_of(out / "walks.jsonl")
    mark = read_marker(tables_dir)
    if mark is None and lines:
        raise Refused(f"{out / 'walks.jsonl'} holds {len(lines)} walks and the tables have no walks marker ({path}): "
                      "those lines were not made under one; give the command an OUT folder of its own")
    if mark is None and write:
        doc = {"schema": MARKER_SCHEMA, **want, "commit": head, "tables_commit": tables_commit, "at": now()}
        try:
            with open(path, "x", encoding="utf-8") as f:          # made once: a later command is held to it
                f.write(json.dumps(doc, indent=1, sort_keys=True) + "\n")
                f.flush()
                os.fsync(f.fileno())
            say(f"the walks marker {path} is written: every walk of these tables is made under {want['experiments']}")
        except FileExistsError:
            pass
        mark = read_marker(tables_dir)
    if mark is None:                                   # a dry run before the first command: nothing is written
        return {"schema": MARKER_SCHEMA, **want, "commit": head, "tables_commit": tables_commit}
    if mark["tables"] != want["tables"]:
        odd = sorted(k for k in set(mark["tables"]) | set(want["tables"])
                     if mark["tables"].get(k) != want["tables"].get(k))
        raise Refused(f"the walks marker {path} names other tables than the ones given ({', '.join(odd)} differ by "
                      "sha256): it binds its walks to the tables it names; tables made again are walked under a "
                      "marker of their own")
    differ = [k for k in MARKED if mark[k] != want[k]]
    if differ:
        raise Refused(f"the walks of these tables are made under {mark['experiments']}, with the store {mark['store']} "
                      f"and the profile {mark['profile']} (the walks marker {path}); this command's "
                      f"{', '.join(differ)} differ: a trip is walked once, in that one experiments folder")
    if not Code(mark["commit"]).same(head):
        raise Refused(f"this checkout's commit {head[:12]} is not the walks marker's {mark['commit'][:12]}, nor of one "
                      "history with it with no file that may decide a walk changed: the walks of these tables are "
                      "read and made with the marker's code")
    odd = sorted({str(x.get("trip")) for x in lines if x.get("experiments") != mark["experiments"]})
    if odd:
        raise Refused(f"{out / 'walks.jsonl'} holds walks that do not name the experiments folder of the walks marker "
                      f"({', '.join(odd[:6])}): give the command an OUT folder of its own")
    return mark


def why_not(state: dict, trip: str) -> str:
    """Why a trip asked for is not walked."""
    TS = _trip_set()
    doc = state["doc"]
    if trip not in doc["trips"]:
        return "the tables hold no such trip"
    if trip in state["walked"]:
        return "it has its walk (a trip is walked once)"
    td = doc["trips"][trip]
    ok, why = TS.rules_verdict(td["levels"])
    if not ok:
        return f"the rules put it out ({why}): it is marked and never walked"
    return f"its goal is kept out ({TS.goals_kept_out(doc).get(td['goal'], 'not said')}): it is marked and never walked"


def row_start(store: Path, area: str, episode: str) -> Tuple:
    """The start that the store's row of ``episode`` names now (x, y, yaw_deg): what a run of that row is held to.
    Refused when the area's rows do not hold exactly one such row with a start."""
    TS = _trip_set()
    rows = [r for r in TS.rows_of((Path(store) / TS.ROWS_FILE.format(area=area)).read_bytes())
            if r.get("episode_id") == episode]
    start = rows[0].get("start") if len(rows) == 1 else None
    if not isinstance(start, dict) or any(isinstance(start.get(k), bool) or not isinstance(start.get(k), (int, float))
                                          for k in ("x", "y", "yaw_deg")):
        raise Refused(f"the store's rows of ml{area} do not hold one row {episode} with a start: its run cannot be "
                      "held to its row")
    return tuple(float(start[k]) for k in ("x", "y", "yaw_deg"))


def walk_cell(trip: str, store: Path) -> Cell:
    """The free walk of a trip: the walker on the trip's L0 row, in the base world, from the start the row names in
    the store now."""
    TS = _trip_set()
    episode = TEST_EPISODE.format(area=TS.area(trip), level="L0", slot=TS.slot(trip))
    return Cell(trip, WALKER, episode, WALK_SETTING, world=base_world(), walk=True,
                start=row_start(store, TS.area(trip), episode))


def walk_line(trip: str, end: dict, rows_sha: str, attempt: int) -> dict:
    """The walks file's line of a completed walk: arrived by the scorer's own arrival rule, within the trip's walk
    cap (``clean_round_judgment.read_walks``; the cap is the cap table's, since the run's config is held to it). It
    names the commit its record names, the experiments folder and the run's folder, every other folder of the trip's
    walk by this code (``earlier``, ``later``) and those before it that the lead's ruling answered (``answered``):
    the judging program holds the line to those folders (``clean_round_judgment.walks_held``)."""
    report = end["report"]
    ev, caps = report.get("evaluation") or {}, (report.get("config") or {}).get("caps") or {}
    arrived, walked, cap = ev.get("success"), ev.get("path_length_m"), caps.get("max_walk_m")
    if not isinstance(arrived, bool) or isinstance(walked, bool) or isinstance(cap, bool) \
            or not isinstance(walked, (int, float)) or not isinstance(cap, (int, float)):
        raise Refused(f"the walk of {trip} completed, but its record does not say whether it arrived, how far it "
                      "walked or its cap: no line is written for it")
    return {"trip": trip, "arrived": arrived, "within_cap": walked <= cap, "status": report["status"], "own_venv": True,
            "commit": report["method_source"]["commit"], "rows_sha256": rows_sha, "walk_cap_m": cap, "try": attempt,
            **facts(end)}


def failed_line(trip: str, end: dict, rows_sha: str, attempt: int, why: str) -> dict:
    """The walks file's line of a trip whose walk the lead ruled failed (``--failed``): "did not arrive", from the
    record of the trip's last ending the lead rules on, with ``ruled_failed`` and the lead's words (``why``). Its
    status is the record's; ``within_cap`` is the record's where the record says how far the walk went, else
    None. The judging program holds it to the folders as any line, and to the ruling in the tries file."""
    report = end["report"]
    ev, caps = report.get("evaluation") or {}, (report.get("config") or {}).get("caps") or {}
    walked, cap = _number(ev.get("path_length_m")), _number(caps.get("max_walk_m"))
    return {"trip": trip, "arrived": False, "within_cap": walked <= cap if walked is not None and cap is not None
            else None, "status": report.get("status"), "own_venv": True, "commit": report["method_source"]["commit"],
            "rows_sha256": rows_sha, "walk_cap_m": caps.get("max_walk_m"), "try": attempt, "ruled_failed": True,
            "why": why, **facts(end)}


def found_words(report: dict) -> str:
    """What a dry run says of a run that is there: arrived or not, how far it walked and its cap, and its method's
    own time against its own limit (numbers from its record)."""
    ev = report.get("evaluation") or {}
    walked, cap = ev.get("path_length_m"), ((report.get("config") or {}).get("caps") or {}).get("max_walk_m")
    within = _number(walked) is not None and _number(cap) is not None and walked <= cap
    verdict = "arrived" if ev.get("success") is True and (within or cap is None) else "did not arrive"
    capped = f" of a cap of {cap} m" if cap is not None else ""
    return (f"{verdict}, {walked} m{capped}; its method's own time {method_wall(report)} s of its limit "
            f"{method_limit(report)} s")


def arrival_counted(report: dict) -> bool:
    """Whether a run's record says that the scorer counted an arrival (``evaluation.success`` is true), whatever else
    the record lacks: such a walk is never ruled "did not arrive" (``rule_failed``, and the judging program's
    ``ruled_problem``); the ruling for it is ``--again``."""
    ev = report.get("evaluation")
    return isinstance(ev, dict) and ev.get("success") is True


def record_facts(report: dict) -> str:
    """What a run's record says of its walk, for the lead's ruling (``--failed``, its dry run and its refusals): its
    status, the scorer's success, the length it walked and its walk cap, each as the record has it ("not said" where
    it has none). The status, true or false, and numbers only."""
    if not report:
        return "it holds no record"
    ev = report.get("evaluation") if isinstance(report.get("evaluation"), dict) else {}
    cfg = report.get("config") if isinstance(report.get("config"), dict) else {}
    caps = cfg.get("caps") if isinstance(cfg.get("caps"), dict) else {}
    status = report.get("status") if isinstance(report.get("status"), str) else None
    success = ev.get("success") if isinstance(ev.get("success"), bool) else None
    walked, cap = _number(ev.get("path_length_m")), _number(caps.get("max_walk_m"))

    def told(x, unit=""):
        return "not said" if x is None else f"{x}{unit}"

    return (f"its record: status {told(status)}, the scorer's success {told(success)}, path length "
            f"{told(walked, ' m')}, walk cap {told(cap, ' m')}")


def dry_run(cells: Sequence[Cell], runs: Runs, profile: str, wait_gpu: int, said: str) -> int:
    """What a call would do, with nothing run and nothing written: the cells it would start, each with its command,
    and the others with why not (a run that is there already, with what its line would say, a run alive, an ending
    the lead rules on)."""
    states = [(c, runs.state(c)) for c in cells]
    start = [c for c, st in states if st["do"] == "run"]
    say(f"{said} {len(start)}: {', '.join(c.name for c in start)}")
    for c in start:
        say(c.name, "|", " ".join(run_argv(c, profile, wait_gpu)))
    for c, st in states:
        if st["do"] == "found":
            say(f"{c.name}: not started ({st['why']}: {found_words(st['end']['report'])})")
            warn_pace(c.name, st["end"]["report"])
        elif st["do"] != "run":
            say(f"{c.name}: not started ({st['why']})")
    return 0


def first_walks_command(a) -> None:
    """Refused, before anything is written, for the first ``walks`` command of a set of tables (no walks marker
    beside them) that is no dry run, unless it names the machine profile on its command line (the profile the
    environment names is not read for it) and the profile's experiments folder with ``--experiments``: that command
    writes the marker, and the marker binds every walk of the tables to one experiments folder for good."""
    if a.dry_run or read_marker(a.tables) is not None:
        return
    if not a.machine or not a.experiments:
        raise Refused("the first walks command of these tables writes their walks marker and binds every walk of them "
                      "to one experiments folder for good: name the machine profile with --machine FILE (the "
                      "profile the environment names is not read for it) and its experiments folder with "
                      "--experiments DIR (a dry run with the same arguments shows first what the command would do)")


def rule_failed(a, state: dict, runs: Runs, store: Path, out: Path, head: str) -> int:
    """``walks --failed TRIP --why TEXT``: the lead's ruling that the trip's walk failed. Nothing is started.
    Allowed only when at least two runs of the trip by this code ended in a way the lead rules on (``reading``:
    kind "ruling", with a sealed record of the cell and of this code), none gave a verdict, no run of it is alive,
    the trip's last folder is the last of them, that one did not end at a time limit (the ruling for a time limit
    is ``--again`` on a quiet machine; a technical ending is never ruled failed), and its record does not say that
    the scorer counted an arrival (``arrival_counted``: the ruling for such a walk is ``--again``). Only that last
    run is held so: it is the one the line is written from; the earlier endings each count as one of the two. The
    tries file keeps the ruling (kind "failed": the run, the lead's words, the folders it answers); the line says
    "did not arrive", from that last run's record (``failed_line``). A dry run says what it would write and writes
    nothing. The dry run, and every refusal that names a run, say what that run's record says (``record_facts``)."""
    TS = _trip_set()
    trip, why = a.failed, a.why.strip()
    if trip not in state["todo"]:
        raise Refused(f"--failed {trip}: {why_not(state, trip)}")
    if trip in {x.get("trip") for x in lines_of(out / "walks.jsonl")}:
        raise Refused(f"--failed {trip}: it has its line already (a trip is walked once)")
    area = TS.area(trip)
    rows_sha = TS.judged_rows_sha256((store / TS.ROWS_FILE.format(area=area)).read_bytes())
    if rows_sha != state["heads"][area]["rows_sha256"]:
        raise Refused(f"the rows of ml{area} in the store are no longer the rows the tables judged")
    cell = walk_cell(trip, store)
    st = runs.state(cell)
    mine = st["mine"]
    if st["do"] == "wait":
        raise Refused(f"--failed {trip}: {st['why']}")
    done = [r for r in mine if r["kind"] == "run"]
    if done:
        raise Refused(f"--failed {trip}: its run {done[0]['run']} gave a verdict "
                      f"({record_facts(done[0]['report'])}): a walk with a verdict is never ruled failed")
    own = [r for r in mine if r["kind"] == "ruling" and r["own"]]
    if len(own) < 2:
        raise Refused(f"--failed {trip}: {len(own)} of its runs by this code ended in a way the lead rules on (a "
                      "sealed record of the trip's walk); a walk is ruled failed only after two")
    last = mine[-1]
    said = record_facts(last["report"])
    if last is not own[-1]:
        raise Refused(f"--failed {trip}: its last run folder {last['run']} is no such ending ({last['kind']}: "
                      f"{last['why']}; {said}): a technical ending, a folder without a record or a folder not read is "
                      "never ruled failed")
    limit = time_limit(last["report"])
    if limit:
        raise Refused(f"--failed {trip}: its last run {last['run']} ended at a time limit ({limit}; {said}): the "
                      "ruling for it is --again on a quiet machine")
    unsealed = seal_problems(last["report"])
    if unsealed:
        raise Refused(f"--failed {trip}: its last run {last['run']} is no sealed run ({'; '.join(unsealed)}; {said})")
    if arrival_counted(last["report"]):
        raise Refused(f"--failed {trip}: the record of its last run {last['run']} counts an arrival ({said}): a walk "
                      "the scorer counted as arrived is never ruled \"did not arrive\"; the ruling for it is --again")
    answers = answered(out, trip)
    before = mine[:-1]
    newly = [r["run"] for r in before if r["kind"] in ("ruling", "open") and r["run"] not in answers]
    end = {"rc": 0, "kind": "result", "status": last["status"], "report": last["report"], "log": None,
           "folder": runs.experiments / "runs" / cell.harness / last["run"], "wall_s": last["report"].get("wall_s"),
           "experiments": os.path.realpath(runs.experiments), "earlier": [brief(r) for r in before], "later": [],
           "answered": [r["run"] for r in before if r["run"] in answers or r["run"] in newly]}
    line = failed_line(trip, end, rows_sha, tries_of(out, trip)[1], why)
    if a.dry_run:
        say(f"--failed {trip} would write: did not arrive, from its run {last['run']} ({last['why']}; {said}); it "
            f"would answer {', '.join(newly + [last['run']])}")
        return 0
    runs.note_found(cell, mine)
    add_line(out / "attempts.jsonl", {"name": trip, "kind": "failed", "run": last["run"], "why": why,
                                      "answers": newly + [last["run"]], "commit": head, "at": now()})
    add_line(out / "walks.jsonl", line)
    say(f"{trip}: ruled failed by the lead: did not arrive (its run {last['run']}, {last['why']})")
    return 0


def cmd_walks(a) -> int:
    TS = _trip_set()
    head = clean_head()
    if a.failed and (a.trip or a.again):
        raise Refused("--failed is a ruling of its own: give it without --trip and --again")
    if bool(a.failed) != bool((a.why or "").strip()):
        raise Refused("--failed TRIP and --why TEXT go together: the lead's words are kept in the tries file and the "
                      "line")
    first_walks_command(a)
    profile, store, experiments = store_of(a.machine)
    if a.experiments is not None and os.path.realpath(a.experiments) != os.path.realpath(experiments):
        raise Refused(f"--experiments {a.experiments} is not the experiments folder the machine profile {profile} "
                      f"names ({experiments}): nothing is written")
    out = out_dir(a.out, make=not a.dry_run)
    with contextlib.nullcontext() if a.dry_run else one_command(out, experiments), signals_noted():
        state = walks_state(a.tables, out, store, head)          # read under the locks: no other command writes now
        mark = walks_marker(Path(a.tables), out, experiments, store, profile, head, state["made_on"],
                            write=not a.dry_run, tables=tables_named(state["heads"]))
        runs = Runs(out, experiments, head, a.tries, a.again, profile=profile,
                    profile_sha256=mark["profile_sha256"], read_with=mark["commit"])
        if a.failed:
            return rule_failed(a, state, runs, store, out, head)
        todo = state["todo"]
        if a.trip:
            bad = [t for t in a.trip if t not in todo]
            if bad:
                raise Refused("; ".join(f"{t}: {why_not(state, t)}" for t in bad))
            todo = [t for t in todo if t in a.trip]
        say(f"commit {head[:12]}; store {store}; walks so far {len(state['walked'])}; without a walk {len(todo)}: "
            f"{', '.join(todo)}")
        if a.dry_run:
            return dry_run([walk_cell(t, store) for t in todo], runs, profile, a.wait_gpu, "to walk now")
        still_open = []
        for trip in todo:
            why = stop_asked(out)
            if why:
                say(f"{why}: ended before {trip}")
                return OPEN_EXIT
            if trip in {x.get("trip") for x in lines_of(out / "walks.jsonl")}:
                say(f"{trip}: it has its line already")         # a trip is walked once, and has one line
                continue
            area = TS.area(trip)
            rows_file = store / TS.ROWS_FILE.format(area=area)
            rows_sha = TS.judged_rows_sha256(rows_file.read_bytes())
            if rows_sha != state["heads"][area]["rows_sha256"]:
                raise Refused(f"the rows of ml{area} in the store are no longer the rows the tables judged")
            cell = walk_cell(trip, store)
            end, why = runs.one(cell, run_argv(cell, profile, a.wait_gpu))
            if end is None:
                still_open.append(f"{trip}: {why}")
                say(f"{trip}: no walk ({why})")
                continue
            line = walk_line(trip, end, rows_sha, tries_of(out, trip)[1])
            if TS.judged_rows_sha256(rows_file.read_bytes()) != rows_sha:
                raise Refused(f"the rows of ml{area} in the store changed while {trip} was walked: no line is written")
            add_line(out / "walks.jsonl", line)
            say(f"{trip}: {'arrived' if line['arrived'] and line['within_cap'] else 'did not arrive'} "
                f"({line['end_reason']}, {line['path_length_m']} m of a cap of {line['walk_cap_m']} m, {line['run']})")
            warn_pace(trip, end["report"])
            first_not_mine(trip, end)
        walked = J.read_walks(out / "walks.jsonl") if (out / "walks.jsonl").is_file() else {}
        arrived = sum(1 for v in walked.values() if v[0] == "arrived")
        say(f"walks in {out / 'walks.jsonl'}: {len(walked)}, arrived {arrived}, not arrived {len(walked) - arrived}; "
            f"without a walk: {len(still_open)}" + "".join(f"\n  {s}" for s in still_open))
        return OPEN_EXIT if still_open else 0


def first_not_mine(name: str, end: dict) -> None:
    """Refused, after the line of the cell's first completed run is written, when this command made a run of the
    cell that is not that first one: another run of it started first while this command's run was in work. The line
    is the first run's (the run folders are the record); the lead of the repair looks at the two."""
    if end.get("made") not in (None, end["folder"].name):
        raise Refused(f"{name}: the run this command made ({end['made']}) is not its first completed run: "
                      f"{end['folder'].name} started first, and the line written is that run's. The lead of the repair "
                      "looks at the two; nothing more is started")


# ----- the reference reader's runs --------------------------------------------------------------------------------
def cells_run(cells: Sequence[Cell], out: Path, experiments: Path, journal: str, head: str, profile: str, a,
              pinned: Optional[str]) -> int:
    """The reference reader on each cell that has no counted run in the journal yet: one line a counted run, with
    the commit the plan pinned when the line was written (``pinned``; None: a practice). With a commit pinned, only
    runs of that commit are the cells' (``Code``): a practice run of another commit is not the round's. The journal
    is read under the command's locks. The machine profile's sha256 is held before every try to the one it had when
    the command started."""
    with contextlib.nullcontext() if a.dry_run else one_command(out, experiments), signals_noted():
        lines = lines_of(out / journal)
        runs = Runs(out, experiments, head, a.tries, a.again, pinned, profile, profile_sha256=sha256_file(profile))
        other = sorted({str(x.get("commit"))[:12] for x in lines if not runs.code.same(x.get("commit"))})
        if other:
            raise Refused(f"{out / journal} holds runs of other code ({', '.join(other)}): they are no runs of this "
                          "checkout; give the command an OUT folder of its own")
        counted = {x["cell"] for x in lines}
        todo = [c for c in cells if c.name not in counted]
        say(f"commit {head[:12]}; cells {len(cells)}, with a run {len(cells) - len(todo)}, without one {len(todo)}")
        if a.dry_run:
            return dry_run(todo, runs, profile, a.wait_gpu, "to run now")
        still_open = []
        for cell in todo:
            why = stop_asked(out)
            if why:
                say(f"{why}: ended before {cell.name}")
                return OPEN_EXIT
            if cell.name in {x.get("cell") for x in lines_of(out / journal)}:
                say(f"{cell.name}: it has its line already")
                continue
            end, why = runs.one(cell, run_argv(cell, profile, a.wait_gpu))
            if end is None:
                still_open.append(f"{cell.name}: {why}")
                say(f"{cell.name}: no run that counts ({why})")
                continue
            success = (end["report"].get("evaluation") or {}).get("success")
            add_line(out / journal, {"cell": cell.name, "episode": cell.episode, "success": success,
                                     "status": end["status"], "commit": end["report"]["method_source"]["commit"],
                                     "plan_commit": pinned, "try": tries_of(out, cell.name)[1], **facts(end)})
            say(f"{cell.name}: {'arrived' if success else 'did not arrive'} ({facts(end)['end_reason']}, "
                f"{end['folder'].name})")
            warn_pace(cell.name, end["report"])
            first_not_mine(cell.name, end)
        say(f"cells with a run: {len(lines_of(out / journal))} of {len(cells)}; open: {len(still_open)}"
            + "".join(f"\n  {s}" for s in still_open))
        return OPEN_EXIT if still_open else 0


def cmd_reader(a) -> int:
    TS = _trip_set()
    head, out = clean_head(), out_dir(a.out, make=not a.dry_run)
    profile, store, experiments = store_of(a.machine)
    path = Path(a.judgment) if a.judgment else REPO / TS.JUDGMENT
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"the judgment table {path} cannot be read ({exc})")
    problems = TS.judgment_problems(doc)
    if not problems:
        waiting = TS.unjudged_walks(doc)
        problems = ([f"{len(waiting)} trips that pass the rules have no judged free walk: the judgment is not final"]
                    if waiting else []) + TS.marks_problems(doc, TS.manifest_marks(REPO)) \
            + TS.rows_problems(doc, store) + TS.code_problems(doc, REPO)
    if problems:
        raise Refused(f"the judgment table {path}: " + "; ".join(problems))
    plan = Path(a.plan) if a.plan else REPO / PLAN
    pinned = plan_commit(plan, head, "the reference reader's runs") if a.plan or plan.is_file() else None
    levels = [L for L in a.levels.split(",") if L]
    if not levels or any(L not in TS.LEVELS for L in levels) or len(set(levels)) != len(levels):
        raise Refused(f"--levels names {a.levels!r}; the levels are {', '.join(TS.LEVELS)}, each once")
    trips = TS.derived_trip_set(doc)
    if a.trip:
        bad = [t for t in a.trip if t not in trips]
        if bad:
            raise Refused(f"not trips of the judgment's set: {', '.join(bad)}")
        trips = [t for t in trips if t in a.trip]
    cells, world = [], base_world()
    for L in levels:
        for t in trips:
            episode = TEST_EPISODE.format(area=TS.area(t), level=L, slot=TS.slot(t))
            cells.append(Cell(f"{t} {L}", READER, episode, READER_SETTING, READER_OPTIONS, READER_RECORD, world,
                              start=row_start(store, TS.area(t), episode)))
    return cells_run(cells, out, experiments, "reader.jsonl", head, profile, a, pinned)


def closure_cells(plan_file: Path, profile: Optional[str] = None) -> List[Cell]:
    """The reference reader's cells of the blocked-way arm, three a pair (``cr_closures.REFERENCE_CELLS``): the way
    drawn in the open world, the way left out in the open world and in the blocked one. The pairs are the plan's,
    read as the paid round's driver reads them (``clean_round.trips_of``: the trip sets that name a closure record,
    the record held to its manifest's pin), so that the reader walks the arm's own trips; a blocked cell names its
    closure's world file, held to the record's pin. Each cell names the world its record must name (the record's
    two worlds: as mapped, and with the way closed), so that a run in another world is no run of it, and the start
    its row names (``episode_start``, read with ``profile`` as a run reads it), so that a run from another start is
    no run of it either."""
    try:
        plan = json.loads(Path(plan_file).read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise Refused(f"the plan {plan_file} cannot be read ({exc})")
    cells, of_slot = [], {}
    for name, ts in sorted((plan.get("trip_sets") or {}).items()):
        if not isinstance(ts, dict) or "closures" not in ts:
            continue
        try:
            trips = D.trips_of(plan, name, REPO)
        except D.Refused as exc:
            raise Refused(str(exc))
        for t in trips:
            if not t["silent_level"]:
                continue                             # no map leaves its way out: none of the reader's three cells
            pair, key = f"{t['record_id']}:{t['closure']}", (t["area"], t["slot"])
            if key in of_slot:
                if of_slot[key] != pair:
                    raise Refused(f"trip set {name}: two pairs share the slot {t['slot']} of area {t['area']}: a run's "
                                  "record names its pair by its slot")
                continue                             # the same pair in two sets of the plan is one pair
            of_slot[key] = pair
            world = REPO / t["world_file"]
            if not world.is_file() or sha256_file(world) != t["world_file_sha256"]:
                raise Refused(f"trip set {name}: the world file of closure {t['closure']} is not the one its record "
                              "pins")
            for level, extra, said, which in (("L0", (), "drawn open", "open"),
                                              (t["silent_level"], (), "left-out open", "open"),
                                              (t["silent_level"], ("--world", t["world_file"]), "left-out blocked",
                                               "closure")):
                episode = t["form"].format(area=t["area"], level=level, slot=t["slot"])
                cells.append(Cell(f"{pair} {said}", READER, episode, READER_SETTING, (*READER_OPTIONS, *extra),
                                  READER_RECORD, t["worlds"][which], start=episode_start(episode, profile)))
    if not cells:
        raise Refused(f"the plan {plan_file} names no pair of a blocked-way arm with a map that leaves the way out")
    return cells


def cmd_closures(a) -> int:
    head, out = clean_head(), out_dir(a.out, make=not a.dry_run)
    profile, _store, experiments = store_of(a.machine)
    plan = Path(a.plan) if a.plan else REPO / PLAN
    cells = closure_cells(plan, profile)
    pinned = plan_commit(plan, head, "the blocked-way arm's reference runs")
    if a.pair:
        pairs = {c.name.split(" ")[0] for c in cells}
        bad = [p for p in a.pair if p not in pairs]
        if bad:
            raise Refused(f"not pairs of the plan's blocked-way arm: {', '.join(bad)}")
        cells = [c for c in cells if c.name.split(" ")[0] in a.pair]
    return cells_run(cells, out, experiments, "closures.jsonl", head, profile, a, pinned)


def main(argv: Optional[Sequence[str]] = None) -> int:
    ap = argparse.ArgumentParser(description="The clean round's free runs: the walks that judge a trip and the "
                                             "reference reader's runs (docs/CLEAN_ROUND_TRIP_SET.md).")
    sub = ap.add_subparsers(dest="cmd", required=True)

    def common(p):
        p.add_argument("out", type=Path, help="the folder of this command's lines, tries and logs")
        p.add_argument("--machine", help="the machine profile the runs read (else MAPNAV_MACHINE)")
        p.add_argument("--tries", type=int, default=TRIES,
                       help=f"tries of one run for a technical cause (1 to {MAX_TRIES})")
        p.add_argument("--wait-gpu", type=int, default=WAIT_GPU_S, help="seconds a run waits for the simulator")
        p.add_argument("--dry-run", action="store_true", help="list what a call would do and make no run")
        p.add_argument("--again", action="append", metavar="NAME",
                       help="start this run again though an earlier run of it gave no run that counts for a cause "
                            "that was not technical, or though its tries are used up (the lead's ruling; repeatable)")

    w = sub.add_parser("walks")
    w.add_argument("tables", type=Path, help="the folder of the six areas' tables (clean_round_judgment.py measure)")
    common(w)
    w.add_argument("--trip", action="append", help="walk this trip alone (repeatable)")
    w.add_argument("--experiments", type=Path, metavar="DIR",
                   help="the experiments folder the machine profile names: the first command (the one that writes "
                        "the walks marker) needs it with --machine; given later, it must be that folder too")
    w.add_argument("--failed", metavar="TRIP",
                   help="the lead's ruling that this trip's walk failed (with --why): starts nothing, writes its line "
                        "'did not arrive' from its last ending that the lead rules on")
    w.add_argument("--why", metavar="TEXT", help="the lead's words for --failed")
    k = sub.add_parser("compare", help="compare the walks files of two OUT folders, trip by trip")
    k.add_argument("old", type=Path, help="the OUT folder of the old walks file")
    k.add_argument("new", type=Path, help="the OUT folder of the new walks file")
    r = sub.add_parser("reader")
    common(r)
    r.add_argument("--judgment", help="the judgment table (else the checkout's pinned one)")
    r.add_argument("--plan", help=f"the round's plan, for the commit it pins (else {PLAN}, if it is there)")
    r.add_argument("--levels", default=EXACT, help="the levels to run, e.g. L0,L1 (the exact maps) or L2,L3,L4")
    r.add_argument("--trip", action="append", help="this trip alone (repeatable)")
    c = sub.add_parser("closures")
    common(c)
    c.add_argument("--plan", help=f"the round's plan (else {PLAN})")
    c.add_argument("--pair", action="append", help="this pair alone, TRIP:CLOSURE (repeatable)")
    a = ap.parse_args(argv)
    if a.cmd == "compare":
        return cmd_compare(a)
    if not 1 <= a.tries <= MAX_TRIES:
        raise Refused(f"--tries must be 1 to {MAX_TRIES}: a run is tried at most {MAX_TRIES} times for a technical "
                      "cause (docs/CLEAN_ROUND_TRIP_SET.md)")
    return {"walks": cmd_walks, "reader": cmd_reader, "closures": cmd_closures}[a.cmd](a)


def lines_by_trip(path, text: Optional[str] = None) -> dict:
    """{trip: its line} of a walks file (``text``: its text as the caller read it once; ``lines_of``). Refused: two
    lines of one trip (a trip is walked once, and has one line). The judging program reads a walks file so too
    (``clean_round_judgment.walks_held``)."""
    got: dict = {}
    for x in lines_of(path, text):
        trip = str(x.get("trip"))
        if trip in got:
            raise Refused(f"{path} holds two lines of {trip}")
        got[trip] = x
    return got


def walks_by_trip(out: Path) -> dict:
    """{trip: its line} of OUT's walks file. Refused: no walks file there, or two lines of one trip."""
    path = Path(out) / "walks.jsonl"
    if not path.is_file():
        raise Refused(f"no walks file {path}")
    return lines_by_trip(path)


def cmd_compare(a) -> int:
    """``compare OLD_OUT NEW_OUT``: the lines of two OUT folders' walks files, trip by trip, in the fields that say
    which run is a trip's walk and what it gave (``COMPARED``: run, arrived, within_cap, path_length_m, walk_cap_m,
    commit). Every difference is printed by trip id; exit 1 when a line differs or a trip of the old file has no
    line in the new one (a trip of the new file alone is named, not counted). It reads the two files and nothing
    else: the lead runs it at a hand-over from one OUT to a new one on the same tables (docs/CLEAN_ROUND_TRIP_SET.md),
    the old OUT against the new, before the table is made."""
    old, new = walks_by_trip(a.old), walks_by_trip(a.new)
    differ = 0
    for trip in sorted(set(old) | set(new)):
        if trip not in new:
            say(f"{trip}: no line in the new file")
            differ += 1
            continue
        if trip not in old:
            say(f"{trip}: a line in the new file alone (not compared)")
            continue
        for k in COMPARED:
            if old[trip].get(k, _NONE) != new[trip].get(k, _NONE):
                say(f"{trip}: {k}: old {old[trip].get(k)!r}, new {new[trip].get(k)!r}")
                differ += 1
    say(f"compared {len(old)} trips of the old file with the new one: {differ} difference(s)")
    return 1 if differ else 0


if __name__ == "__main__":
    sys.exit(main())
