"""``./mapnav sweep``: many runs, one after another, recorded in a manifest, resumable, with a spending stop.

    ./mapnav sweep plan --harness H [--harness H2 ...] --episodes ID,ID,...|@FILE --repeats N [RUN OPTIONS] [--json]
    ./mapnav sweep run  ... --manifest PATH [--max-total-usd X] [--allow-model-calls] [--retry-failed]
                            [--stop-on-failed] [--wait-gpu SECONDS] [--count-unknown-usd X]

The runs are harness x episode x repeat (repeats 0..N-1), ordered repeat by repeat, episode by episode, every harness
of one episode next to each other: a sweep stopped early (money, Ctrl-C) leaves the harnesses' rows balanced. Every
other option is a run option, passed through unchanged to every run (``--mode``, ``--setting``, ``--model ROLE=MODEL``,
``--caps JSON``, ...); the sweep owns ``--harness``, ``--episode``, ``--repeat``, ``--name`` and ``--wait-gpu`` and
refuses them among the run options. A sweep runs ``--mode full`` or ``--mode placement``: a dry run writes no record.
A sweep runs ``--purpose diagnostic`` (or ``real_robot``): no comparison sweep yet (owner decision R3; a run's default
purpose is comparison, so a sweep says so). A comparison sweep runs only from an experiment file the owner approved
(``experiment``: its sha256 in experiments/APPROVED).

``plan`` prints the runs and, per row, the config its runs would record (``row_config_of``: a row whose runs
./mapnav run would refuse is refused) and an estimate from that harness's earlier runs of the same mode, that config
and the cap table its runs would run under on this machine (mean list-equivalent cost and wall time of its scored runs,
with n, and how many runs of another config, and of that config under another cap table, it left out; "no earlier runs"
when none): a run of another prompt set, model, effort, budget or option is no evidence of this config's cost, nor is a
run under other caps (``mapnav_eval.run_config.cap_table``). It writes
nothing.

``run`` starts each run as its own ``./mapnav run`` process (this runner, the same machine profile; argv ``run
--harness H --episode E --repeat K --name NAME <run options>``, ``RunExecutor``) and records every attempt in the
manifest (JSON, ``MANIFEST_SCHEMA``: the plan, per run its status, run folder, exit status, cost, wall time and start
and end UTC, and every attempt), written whole and atomically after every change, so Ctrl-C leaves it consistent.
Run statuses: ``pending``; ``running`` (a sweep killed hard leaves it: resumed as interrupted); ``done`` (it ended
with its record: the episode record, ``evaluation/episode_record.json``, that validates against the schema; a
placement run: its report.json whose status is PLACEMENT_ONLY_OK; either whatever its exit status, other than 2 and
75, and never an interrupted run, which has none); ``failed`` (it ended without one); ``refused`` (exit 2: nothing
started; the sweep stops, since every run would be refused alike; a refusal that depends on the run's own map, its
reading, is made for every run before the first one starts: ``readings_problem``); ``busy`` (exit 75: the GPU lock was
held); ``interrupted`` (Ctrl-C).

RESUME: the same command with the same manifest. A run marked done whose record still exists and validates is skipped;
a done run whose record is gone or invalid becomes failed, said so. A failed run is retried ONLY with
``--retry-failed``; otherwise it is listed and skipped, and the sweep exits 1. Pending, busy, interrupted and refused
runs are run (each retry said in a line). ``--stop-on-failed`` (off by default) stops the sweep at the first run that
fails or does not complete IN THIS INVOCATION (STOP below): a run already failed when the invocation starts (in an
earlier one, or a done run whose record is gone) is named in a line before any run starts and skipped as without the
flag (or, with ``--retry-failed``, run again, and stops the sweep if it fails again), and an earlier run that did not
complete is done and skipped, so a stopped sweep resumes past the run it stopped at on the same command. A manifest of
another plan is refused. Each attempt has its own run name (``<sweep id>-<episode>-r<repeat>-a<attempt>``; an
experiment's run puts its row's axes before the episode), so no run folder is reused.

ONE ROW, ONE IDENTITY (owner decisions C4 and O59): every done run of a row (a flag sweep's row is its harness; an
experiment's is its harness and the values of its axes, ``experiment``) is one result row, so its records are
one condition (one code and one variant: ``mapnav_eval.score.condition_of``) and share one identity (config_sha256,
perception, skill library, camera rig) and one cap table (``mapnav_eval.run_config.cap_table``, read from the
scoring meta beside each record: ``mapnav_eval.score.check_record_row``). Resumed, the sweep refuses before any run
starts when its done runs mix conditions, identities or cap tables, when the run options now resolve to another
harness config than its done runs ran, when its runs would now run under another cap table than they ran under, or
when its method's folders now hash to another code than they ran (``planned_run``: the config_sha256 ``./mapnav run``
would record, its cap table and its code_sha256, resolved in this process; a changed ``--variant``/``--config`` file
or flag, a release that changed the cap table, a change to the harness or the framework). A run that ends with a
record of another condition, identity or cap table than the row's is marked failed (``identity_refused``) and the
sweep stops (exit 2).

MONEY: a sweep is paid when one of its harnesses has a model role (``has_model_role``) and its runs are full runs
or it is given ``--allow-model-calls``; a sweep of designs with no model role (the reference bounds) is free, like
their runs (``episode.execute``: no ``--allow-model-calls`` for a harness with no model role). A paid sweep needs
``--allow-model-calls`` (passed through to every run), given only with the owner's yes on the estimate (owner
decision O5); each run stops at the cap table's cost cap. Every attempt's list-equivalent cost is recorded (the
record's ``cost.usd_list_equiv``, else the usage in report.json's ``method_result``, else, for a run whose report.json
holds none, the usage in its method's own result.json: a run killed before its report.json, or interrupted before its
trip's end, ``run_outcome``). ``--max-total-usd X`` adds a money stop (owner decision O46): before it starts a run it
sums those costs over every attempt in the manifest, and once the sum reaches X it stops, refusing to start the next
run, and says so; so the last run it starts may pass X by up to its cost cap. With a limit, an attempt whose method
started (or that left a run folder without report.json: its method may have) but whose cost is unknown stops it too
(the limit cannot be kept) unless ``--count-unknown-usd X`` counts each such attempt at X; without one there is no
money stop and an unknown cost holds nothing. On Ctrl-C the run, which the terminal interrupts too, is given
``INTERRUPT_GRACE_S`` to end its records (its server stopped, its report.json written, its folder finalized) before it
is killed (a second Ctrl-C kills it at once), so that its method's result.json, which holds its usage, is written.

GPU: a run that exits 75 (the GPU lock held) stops the sweep with exit 75 and a resume hint; with ``--wait-gpu
SECONDS`` the sweep waits that long and retries the run, as often as it takes.

STOP: every way ``run`` stops before its last run, each leaving the manifest consistent so the same command resumes: a
refusal before any run (exit 2: another plan's manifest, a paid sweep without ``--allow-model-calls``, a resumed row
of another identity, config, cap table or code, a reading that cannot be planned); the money stop (exit 2, a ``stops``
entry ``before`` the run not started; only with ``--max-total-usd``: it fires once the sum REACHES X, so the last run
started may pass X by up to its cost cap, and a caller who must stay under X gives X minus one run's cost cap); under
``--max-total-usd``, an attempt whose method started (or that left a run folder without report.json) and recorded no
usage (exit 2, a ``stops`` entry ``before`` the next run; every resume stops the same way until
``--count-unknown-usd X`` counts each such attempt at X; without a limit it holds nothing); a refused run (exit 2:
every run would be); a run whose record does not join its row (marked failed, ``identity_refused``, exit 2, with or
without ``--stop-on-failed``); a held GPU lock without ``--wait-gpu`` (exit 75, the run left busy); Ctrl-C (exit 130:
the run left interrupted, or left busy when the Ctrl-C came during a ``--wait-gpu`` wait); and, only with
``--stop-on-failed``, the first run that fails or does not complete in this invocation (exit 1; a ``stops`` entry
``after`` that run with its run folder, exit status, report.json status and why; one line says so and what resumes it:
under ``--max-total-usd``, with a cost unknown, the same command adding ``--count-unknown-usd X``,
``unknown_cost_words``). A run that FAILS ends without its record (marked failed; the same command skips it,
``--retry-failed`` runs it again). A full run that DOES NOT COMPLETE is scored (its record validates: marked done, a
scored failure of its row, never run again) but its report.json's status is not one the runner ends with exit 0
(``scoring.OK_STATUSES``: COMPLETED, a trip that ended on its own caps or budgets among them, and INIT_GATE_FAILED),
or it has no readable report.json: METHOD_FAILED, PROVIDER_FAILED, WATCHDOG_STALL, WALL_TIMEOUT, SIMULATOR_FAILED,
METHOD_ENDED_BEFORE_INIT (``scoring.episode_status``), FAILED or ``started`` (``seal``); the same command resumes with
the next run. Without ``--stop-on-failed`` neither stops the sweep: a failed run sets exit 1 and a not-completed done
run sets nothing.
"""
from __future__ import annotations

import datetime as dt
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Callable, Iterable, List, Mapping, Optional, Sequence, Tuple

from .exits import EXIT_FAILED, EXIT_OK, EXIT_REFUSED, say_refused
from .run_records import read_json

MANIFEST_SCHEMA = "mapnav-sweep-1"
EXIT_INTERRUPTED = 130            # Ctrl-C: the shell's status for SIGINT
OWNED_FLAGS = ("--harness", "--episode", "--repeat", "--name", "--wait-gpu")
SWEEP_MODES = ("full", "placement")
RECORD = Path("evaluation") / "episode_record.json"
RETRIED = ("pending", "running", "busy", "interrupted", "refused")
RunExecutor = Callable[[List[str]], int]
STOP_HELP = "stop at the first run that fails or does not complete in this invocation (sweep.py, STOP)"


def utc_now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


INTERRUPT_GRACE_S = 300.0      # Ctrl-C: how long a run may take to end its records before it is killed


def subprocess_executor(argv: List[str]) -> int:
    """One ``./mapnav run``: this runner in a process of its own (the caller's environment: the same PYTHONPATH and
    machine profile variables), its output passed through. On Ctrl-C (which the run, in the terminal's process group,
    gets too) the run is waited for up to ``INTERRUPT_GRACE_S`` while it ends as an interrupted run ends (its records
    written, its folder finalized), and killed when the time is up or at a second Ctrl-C; the KeyboardInterrupt is
    then raised again."""
    proc = subprocess.Popen([sys.executable, "-B", "-m", "mapnav_runner", *argv])
    try:
        return proc.wait()
    except KeyboardInterrupt:
        print(f"interrupted: waiting up to {INTERRUPT_GRACE_S:.0f} s for the run to end its records (Ctrl-C again "
              "kills it)", file=sys.stderr, flush=True)
        try:
            proc.wait(timeout=INTERRUPT_GRACE_S)
        except (subprocess.TimeoutExpired, KeyboardInterrupt):
            proc.kill()
            proc.wait()
        raise


def add_parser(sub) -> None:
    p = sub.add_parser("sweep")
    s = p.add_subparsers(dest="sweep_command", required=True)
    for name in ("plan", "run"):
        q = s.add_parser(name)
        q.add_argument("--harness", action="append", required=True)
        q.add_argument("--episodes", required=True, metavar="ID,ID,...|@FILE")
        q.add_argument("--repeats", type=int, required=True)
        q.add_argument("--allow-model-calls", action="store_true")
        q.add_argument("--machine")
        if name == "plan":
            q.add_argument("--json", action="store_true")
        else:
            q.add_argument("--manifest", required=True)
            q.add_argument("--max-total-usd", type=float)
            q.add_argument("--retry-failed", action="store_true")
            q.add_argument("--stop-on-failed", action="store_true", help=STOP_HELP)
            q.add_argument("--wait-gpu", type=float, metavar="SECONDS")
            q.add_argument("--count-unknown-usd", type=float, metavar="X")


def episodes_of(text: str) -> List[str]:
    """The episode ids of ``--episodes``: a comma-separated list, or @FILE with one id per line (``#`` comments)."""
    if text.startswith("@"):
        path = Path(text[1:])
        try:
            lines = path.read_text(encoding="utf-8").splitlines()
        except OSError as exc:
            raise ValueError(f"--episodes {text}: {exc}") from None
        ids = [line.split("#", 1)[0].strip() for line in lines]
    else:
        ids = [x.strip() for x in text.split(",")]
    ids = [x for x in ids if x]
    if not ids:
        raise ValueError(f"--episodes {text!r} names no episode")
    if len(set(ids)) != len(ids):
        raise ValueError(f"--episodes names an episode twice: {sorted({x for x in ids if ids.count(x) > 1})}")
    return ids


def option_value(options: Sequence[str], flag: str) -> Optional[str]:
    """The last value of ``flag`` among the run options (``--flag V`` or ``--flag=V``), else None."""
    value = None
    for i, token in enumerate(options):
        if token == flag and i + 1 < len(options):
            value = options[i + 1]
        elif token.startswith(flag + "="):
            value = token.split("=", 1)[1]
    return value


def has_model_role(harness: str) -> bool:
    """Whether the harness declares a model role (its command contract, ``designs.Design.roles``): only then can its
    runs call a model."""
    from . import designs
    return bool(designs.get(harness).roles)


def no_comparison_sweep(purpose: str) -> Optional[str]:
    """Why a sweep of runs of ``purpose`` is refused (owner decision R3: no comparison sweep yet), or None."""
    if purpose != "comparison":
        return None
    return ("no comparison sweep yet (owner decision R3): a sweep runs --purpose diagnostic, and a run's default "
            "purpose is comparison; a comparison sweep runs only from an experiment file whose sha256 the owner put in "
            "experiments/APPROVED (./mapnav plan FILE)")


def make_plan(args, run_options: Sequence[str]) -> dict:
    """The plan of a sweep request (ValueError for a request the sweep refuses)."""
    if args.repeats < 1:
        raise ValueError(f"--repeats must be 1 or more, not {args.repeats}")
    owned = sorted({t.split("=", 1)[0] for t in run_options if t.split("=", 1)[0] in OWNED_FLAGS})
    if owned:
        raise ValueError(f"the sweep sets {', '.join(owned)} itself; not a run option of a sweep")
    if any(t.split("=", 1)[0] == "--rerun-of" for t in run_options):
        raise ValueError("--rerun-of re-runs one class-D episode once: give it to one ./mapnav run, never to a sweep")
    harnesses = list(dict.fromkeys(args.harness))
    mode = option_value(run_options, "--mode") or "dry-run"
    if mode not in SWEEP_MODES:
        raise ValueError(f"a sweep runs --mode full or --mode placement, not {mode} (a dry run writes no record; "
                         "sweep plan lists the runs)")
    r3 = no_comparison_sweep(option_value(run_options, "--purpose") or "comparison")
    if r3:
        raise ValueError(r3)
    runs = [{"key": f"{h}/{e}/r{k}", "harness": h, "episode": e, "repeat": k, "row": h}
            for k in range(args.repeats) for e in episodes_of(args.episodes) for h in harnesses]
    return {"harnesses": harnesses, "episodes": episodes_of(args.episodes), "repeats": args.repeats,
            "run_options": list(run_options), "mode": mode,
            "paid": (mode == "full" or bool(args.allow_model_calls)) and any(has_model_role(h) for h in harnesses),
            "machine": args.machine, "runs": runs}


def row_of(run: Mapping) -> str:
    """A run's result row: its own (an experiment's), else its harness (a flag sweep's, and every older manifest's)."""
    return run.get("row") or run["harness"]


def run_options_of(plan: Mapping, run: Mapping) -> List[str]:
    """A run's options: its own (an experiment's runs differ by row), else the plan's (a flag sweep's)."""
    return list(run["run_options"]) if "run_options" in run else list(plan["run_options"])


def rows_of(plan: Mapping) -> List[str]:
    """The plan's result rows, in the order of their first run."""
    return list(dict.fromkeys(row_of(r) for r in plan["runs"]))


def _number(v) -> Optional[float]:
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) else None


def recorded_cap_table(report: Mapping) -> Optional[dict]:
    """The cap table an earlier run ran under, from its report.json: its ``config`` (the RunSpec config.json holds)
    ``caps`` and ``walk_cap_rule`` (``mapnav_eval.run_config.cap_table``); None when it records no caps. A RunSpec does
    not say what the walk cap counted (the run rules do, owner decision O68): an estimate takes an earlier run's cost
    and time whichever it counted."""
    from mapnav_eval.run_config import cap_table
    config = report.get("config") if isinstance(report.get("config"), Mapping) else {}
    caps = config.get("caps")
    return cap_table(caps, config.get("walk_cap_rule")) if isinstance(caps, Mapping) else None


def earlier_runs(experiments: Path, harness: str, mode: str, configs: Iterable[str], cap_table: Mapping) -> dict:
    """A harness's earlier scored runs of one mode, of one of ``configs`` (the harness config its report.json holds,
    ``config_sha256``: the plan's own) and of the cap table ``cap_table`` (``recorded_cap_table``: the plan's, from
    its resolved run) under ``<experiments>/runs/<harness>/``: n, mean list-equivalent cost (records with a known cost:
    n_cost), mean wall time (report.json's ``wall_s``: n_wall), the runs of that mode left out for another config or
    none (n_other_config) and those of the plan's config left out for another cap table or none recorded
    (n_other_caps)."""
    configs, table = {c for c in configs if c}, dict(cap_table)
    costs, walls, n, other, other_caps = [], [], 0, 0, 0
    for report_file in sorted((Path(experiments) / "runs" / harness).glob("*/report.json")):
        try:
            report = read_json(report_file)
            record = read_json(report_file.parent / RECORD, default=None)
        except (OSError, ValueError):
            continue                                  # an unreadable earlier run is no evidence for an estimate
        if (report.get("config") or {}).get("mode") != mode or (mode == "full" and record is None):
            continue
        if report.get("config_sha256") not in configs:
            other += 1                                # another config's run is no evidence of this one's cost
            continue
        if recorded_cap_table(report) != table:
            other_caps += 1                           # nor is a run under other caps (or none recorded)
            continue
        n += 1
        cost = _number(((record or {}).get("cost") or {}).get("usd_list_equiv"))
        wall = _number(report.get("wall_s"))
        if cost is not None:
            costs.append(cost)
        if wall is not None:
            walls.append(wall)
    return {"n": n, "mean_usd": sum(costs) / len(costs) if costs else None, "n_cost": len(costs),
            "mean_wall_s": sum(walls) / len(walls) if walls else None, "n_wall": len(walls), "n_other_config": other,
            "n_other_caps": other_caps}


def left_out(earlier: Mapping, what: str = "", ours: str = "this config") -> str:
    """The end of a plan's estimate line, saying which earlier runs (``what``: a ladder's mode, "full ") the estimate
    left out (``earlier_runs``): those of another config, and those of the plan's (``ours``) under another cap table
    or none recorded; "" when it left out none."""
    parts = [f"{earlier['n_other_config']} earlier {what}run(s) of another config"] if earlier["n_other_config"] else []
    if earlier["n_other_caps"]:
        parts.append(f"{earlier['n_other_caps']} {'' if parts else f'earlier {what}run(s) '}of {ours} under another "
                     "cap table")
    return f"; {' and '.join(parts)} left out" if parts else ""


def estimates(plan: dict, experiments: Path, planned: Mapping[str, Mapping]) -> dict:
    """Per row: its runs in the plan, its config and cap table (``planned``: what its runs would record and run under,
    ``row_config_of``) and the estimate from its harness's earlier runs of the plan's mode, that config and that cap
    table (``earlier_runs``)."""
    out = {}
    for h in rows_of(plan):
        harness = next(r["harness"] for r in plan["runs"] if row_of(r) == h)
        e = earlier_runs(experiments, harness, plan["mode"], [planned[h]["config_sha256"]], planned[h]["cap_table"])
        k = sum(row_of(r) == h for r in plan["runs"])
        out[h] = {"runs": k, "config_sha256": planned[h]["config_sha256"], "cap_table": dict(planned[h]["cap_table"]),
                  "earlier": e,
                  "estimate_usd": None if e["mean_usd"] is None else e["mean_usd"] * k,
                  "estimate_wall_s": None if e["mean_wall_s"] is None else e["mean_wall_s"] * k}
    return out


def print_plan(plan: dict, est: dict, out=print) -> None:
    out(f"sweep: {len(plan['runs'])} runs ({len(plan['harnesses'])} harness(es) x {len(plan['episodes'])} episode(s) "
        f"x {plan['repeats']} repeat(s)), mode {plan['mode']}, {'PAID' if plan['paid'] else 'free'}; run options: "
        f"{' '.join(plan['run_options']) or '(none)'}")
    for r in plan["runs"]:
        out(f"  {r['key']}")
    print_plan_estimates(plan, est, out)


def print_plan_estimates(plan: dict, est: dict, out=print) -> None:
    """One line per row of ``estimates``: its runs, its config and the estimate from its earlier runs."""
    for h, e in est.items():
        ea = e["earlier"]
        left = left_out(ea)
        if ea["n"] == 0:
            out(f"{h}: {e['runs']} runs, config {e['config_sha256'][:12]}; estimate: no earlier runs of mode "
                f"{plan['mode']} and this config{left}")
            continue
        usd = ("cost unknown" if e["estimate_usd"] is None else
               f"{e['estimate_usd']:.2f} USD (mean {ea['mean_usd']:.3f} USD/run, n={ea['n_cost']})")
        wall = ("wall unknown" if e["estimate_wall_s"] is None else
                f"{e['estimate_wall_s'] / 3600:.2f} h (mean {ea['mean_wall_s']:.0f} s/run, n={ea['n_wall']})")
        out(f"{h}: {e['runs']} runs, config {e['config_sha256'][:12]}; estimate from {ea['n']} earlier run(s) of "
            f"this config: {usd}; {wall}{left}")


# ----- the manifest -------------------------------------------------------------------------------------------------
def write_manifest(path: Path, manifest: dict) -> None:
    """The whole manifest, written to a temporary file and moved into place: never half written."""
    tmp = path.with_name(path.name + ".tmp")
    tmp.write_text(json.dumps(manifest, indent=2) + "\n")
    os.replace(tmp, path)


def new_manifest(plan: dict) -> dict:
    """A new manifest of ``plan``: its id (every run's name starts with it) is the time, after the experiment's name
    for an experiment's plan, so two files started in one second never name a run alike."""
    stamp = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    prefix = (plan.get("experiment") or {}).get("name") or "sweep"
    return {"schema": MANIFEST_SCHEMA, "sweep_id": f"{prefix}-{stamp}", "created_utc": utc_now(),
            "plan": {k: v for k, v in plan.items() if k != "runs"},
            "runs": [{**r, "status": "pending", "run_dir": None, "exit_status": None, "usd_list_equiv": None,
                      "wall_s": None, "start_utc": None, "end_utc": None, "attempts": []} for r in plan["runs"]],
            "stops": []}


PLAN_FIELDS = ("harnesses", "episodes", "repeats", "run_options", "mode", "paid")


def load_manifest(path: Path, plan: dict) -> dict:
    """The manifest at ``path`` for this plan: a new one when there is none; a manifest of another plan (or not a
    sweep manifest) is refused (ValueError)."""
    if not path.exists():
        return new_manifest(plan)
    manifest = read_json(path)
    if manifest.get("schema") != MANIFEST_SCHEMA:
        raise ValueError(f"{path}: not a sweep manifest ({MANIFEST_SCHEMA})")
    old = manifest.get("plan") or {}
    differ = [k for k in PLAN_FIELDS if old.get(k) != plan[k]]
    if differ:
        raise ValueError(f"{path} holds another sweep (it differs in {', '.join(differ)}); name another manifest")
    return manifest


def planned_run(harness: str, episode: str, run_options: Sequence[str], machine) -> dict:
    """What ``./mapnav run --harness H --episode E <run options>`` would record and run under (its RunSpec, resolved
    in this process; nothing starts): {config_sha256, cap_table, code_sha256} (``mapnav_eval.run_config.cap_table`` of
    its caps and walk cap rule; the hash of its method's folders as they are now, ``episode.method_identity``, owner
    decision O59), its harness options as resolved (``options``: the defaults, then its config and variant files,
    then its flags; mip_nav's ``cell`` among them) and the row label its record would carry (``row_label``:
    ``episode.row_label`` of that RunSpec); ValueError for a run it refuses."""
    from mapnav_eval.run_config import cap_table
    from . import designs
    from .__main__ import run_spec
    from .episode import method_identity, row_label
    spec = run_spec(["--harness", harness, "--episode", episode, *run_options], machine)
    return {"config_sha256": spec.harness_config["config_sha256"],
            "cap_table": cap_table(spec.caps, spec.walk_cap_rule),
            "code_sha256": method_identity(designs.get(spec.design))["code_sha256"], "options": dict(spec.options),
            "row_label": row_label(spec)}


def row_config_of(plan: dict, row: str, machine) -> dict:
    """What the plan's runs of ``row`` would record: {config_sha256, cap_table, code_sha256}, their harness config,
    the cap table they would run under and their code (``planned_run`` of its first run); ValueError naming the row
    when ./mapnav run would refuse its runs."""
    first = next(r for r in plan["runs"] if row_of(r) == row)
    try:
        return planned_run(first["harness"], first["episode"], run_options_of(plan, first), machine)
    except ValueError as exc:
        raise ValueError(f"{row}: its runs would be refused: {' '.join(str(exc).split())}") from None


def done_dirs(manifest: dict, row: str) -> List[Path]:
    """The run folders of a row's done runs (each run's last attempt)."""
    return [Path(run["run_dir"]) for run in manifest["runs"]
            if row_of(run) == row and run["status"] == "done" and run.get("run_dir")]


def row_records(run_dirs: Iterable[Path]) -> Tuple[List[dict], dict]:
    """(records, {run_id: scoring meta}) of run folders: each one's scored record (``evaluation/episode_record.json``;
    a folder without one is left out) and the scoring meta beside it (``episode_scoring.json``: its run rules give the
    record's cap table)."""
    from mapnav_eval.score import scoring_meta_index
    records, meta = [], {}
    for run_dir in run_dirs:
        record = read_json(Path(run_dir) / RECORD, default=None)
        if record is not None:
            records.append(record)
            meta.update(scoring_meta_index(Path(run_dir) / RECORD.parent))
    return records, meta


def reading_of_run(plan: Mapping, run: Mapping, machine) -> Optional[Tuple[Optional[str], Optional[dict]]]:
    """(the map reader, the planned reading) a pending run of the plan would record (round 3, R): its RunSpec resolved
    in this process as ``./mapnav run`` resolves it, its level's map (``truth.level_files``) and the reading the
    runner plans for it (``designs.planned_reading``: a cache lookup, offline); (reader, None) for a run that reads no
    parse, and for a placement sweep, whose runs start no method; None for a run ``./mapnav run`` refuses for another
    reason (its own refusal, at its turn, as before). ValueError, in words, for a run whose reading cannot be planned
    (no entry of its map, an entry the cache refuses, a map that cannot be found)."""
    from mapnav_eval.provenance import file_sha256
    from . import designs, truth
    from .__main__ import run_spec
    try:
        spec = run_spec(["--harness", run["harness"], "--episode", run["episode"], *run_options_of(plan, run)], machine)
    except ValueError:
        return None
    design = designs.get(spec.design)
    reader = design.map_reader_in(spec.options)
    if spec.mode == "placement" or design.reading_step_in(spec.options) is None:
        return reader, None
    try:
        sha = file_sha256(truth.level_files(spec.area, spec.level)["map"])
    except (OSError, ValueError) as exc:
        raise ValueError(f"its map cannot be found to plan its reading: {exc}") from None
    return reader, designs.planned_reading(design, spec.options, sha)


def readings_problem(plan: Mapping, manifest: Mapping, machine, retry_failed: bool = False) -> Optional[str]:
    """Why the sweep's runs still to run cannot read what their rows' done runs read, or cannot read at all, or None
    (round 3, R): before the first run, each run the sweep will run (not done; a failed one only with
    ``retry_failed``) is planned (``reading_of_run``); a run whose reading cannot
    be planned is named (every one, so a sweep over several areas, one without its map's parse, stops before any run
    and says which runs and why, not after paying for the others), and each row's planned readings are held with its
    done records' (``mapnav_eval.score.check_readings``: one topology per parse key), so a commit that changed a cache
    entry between two sessions refuses the resumed sweep before it pays, as a changed config does."""
    from mapnav_eval.score import RowIdentityRefused, check_readings, record_identity
    unplanned = []
    for row in rows_of(plan):
        done, _ = row_records(done_dirs(manifest, row))
        items = [{**record_identity(r), "run": (r.get("ids") or {}).get("run_id")} for r in done]
        for run in manifest["runs"]:
            if row_of(run) != row or run["status"] == "done" or (run["status"] == "failed" and not retry_failed):
                continue
            try:
                found = reading_of_run(plan, run, machine)
            except ValueError as exc:
                unplanned.append(f"{run['key']}: {' '.join(str(exc).split())}")
                continue
            if found is None:                 # refused by ./mapnav run for another reason: at its turn, as before
                continue
            reader, planned = found
            items.append({"run": f"{run['key']} (to run)", "map_reader": reader,
                          **({} if planned is None else {"planned_parse": planned})})
        if unplanned:
            continue
        try:
            check_readings(items, row=f"{row}'s row of this sweep")
        except RowIdentityRefused as exc:
            return (" ".join(str(exc).split()) + "; nothing is run: name another manifest for the new reading, or "
                    "restore the cache entry the done runs read")
    if unplanned:
        return (f"{len(unplanned)} run(s) of this sweep cannot read their map's parse, so nothing is run: "
                + "; ".join(unplanned[:5]) + (" ..." if len(unplanned) > 5 else ""))
    return None


def identity_problem(manifest: dict, harness: str, extra: Sequence[Path] = ()) -> Optional[str]:
    """Why a row's done runs (``harness``: the row's name; and the run folders ``extra``) cannot be one result row, or
    None: their records are
    two conditions or more (two codes or variants, owner decision O59: each named), or mix identities or cap tables,
    or one records none (``check_record_row``), or a record cannot be read into the row (``row_records``' ValueError,
    as for a record that names no run: ``mapnav_eval.score.record_refusal``)."""
    from mapnav_eval.score import (RowIdentityRefused, check_record_row, condition_names, condition_of,
                                   known_snapshots)
    try:                 # a record the meta index refuses (one that names no run): the row's problem, in one line
        records, meta = row_records(done_dirs(manifest, harness) + list(extra))
    except ValueError as exc:
        return " ".join(str(exc).split())
    if not records:
        return None
    known = known_snapshots(records)
    conditions = {condition_of(r, known) for r in records}
    if len(conditions) > 1:
        names = condition_names(records, known)
        return (f"{harness}'s runs of this sweep are {len(conditions)} conditions (owner decision O59: one row's runs "
                "share their code and their models): " + "; ".join(sorted(names[c] for c in conditions)))
    try:
        check_record_row(records, meta, row=f"{harness}'s row of this sweep")
    except RowIdentityRefused as exc:
        return " ".join(str(exc).split())
    return None


def run_outcome(run_dir: Path, mode: str) -> dict:
    """What a finished attempt left: its record's validity (``done``), its cost (the record's, else the usage in
    report.json's method_result, else, when report.json holds no method_result, the usage in the method's own
    result.json: a run killed before its report.json, or one interrupted before its trip's end, whose report.json the
    runner writes without it) and whether its method started (with a run folder but no report.json, a run killed
    before it wrote one: it may have)."""
    from mapnav_agent.protocol import RESULT_FILE
    from mapnav_eval.score import validate
    from .scoring import usage_cost
    try:
        report = read_json(run_dir / "report.json", default=None)
    except (OSError, ValueError):
        report = None
    record, record_ok = None, False
    try:
        record = read_json(run_dir / RECORD, default=None)
        record_ok = record is not None and not validate(record)
    except (OSError, ValueError):
        pass
    cost = _number(((record or {}).get("cost") or {}).get("usd_list_equiv"))
    if cost is None and report is not None:
        cost = _number(usage_cost(report.get("method_result")).get("usd_list_equiv"))
    killed = report is None and run_dir.is_dir()
    if cost is None and run_dir.is_dir() and (report or {}).get("method_result") is None:
        try:
            cost = _number(usage_cost(read_json(run_dir / "method" / RESULT_FILE, default=None)).get("usd_list_equiv"))
        except (OSError, ValueError):
            pass
    done = record_ok if mode == "full" else (report is not None and report.get("status") == "PLACEMENT_ONLY_OK")
    return {"done": done, "usd_list_equiv": cost,
            "method_started": bool(report and "method_command" in report) or killed,
            "report_wall_s": _number((report or {}).get("wall_s"))}


def report_status(run_dir: Path) -> Optional[str]:
    """report.json's ``status`` in a run folder; None when there is no readable report.json or it holds no status."""
    try:
        report = read_json(Path(run_dir) / "report.json", default=None)
    except (OSError, ValueError):
        return None
    status = report.get("status") if isinstance(report, Mapping) else None
    return status if isinstance(status, str) else None


def not_completed(mode: str, status: Optional[str]) -> bool:
    """Whether a full run scored as done (its record validates) did not complete (``--stop-on-failed``): its
    report.json's status (``report_status``) is not one the runner ends with exit 0 (``scoring.OK_STATUSES``:
    COMPLETED, a trip that ended on its own caps or budgets among them, and INIT_GATE_FAILED, the runner's stop at a
    failed start check), or there is no readable report.json (nothing shows it completed). A placement run is done
    only at PLACEMENT_ONLY_OK, so this never holds for one."""
    from .scoring import OK_STATUSES
    return mode == "full" and status not in OK_STATUSES


def spent(manifest: dict, count_unknown: Optional[float]) -> tuple:
    """(the summed list-equivalent cost of every attempt, the attempts whose method started with an unknown cost and
    that ``count_unknown`` does not cover)."""
    total, unknown = 0.0, []
    for run in manifest["runs"]:
        for a in run["attempts"]:
            if a.get("usd_list_equiv") is not None:
                total += a["usd_list_equiv"]
            elif a.get("method_started"):
                if count_unknown is None:
                    unknown.append(a["name"])
                else:
                    total += count_unknown
    return total, unknown


def unknown_cost_words(plan: Mapping, manifest: dict, max_total_usd: Optional[float],
                       count_unknown_usd: Optional[float]) -> str:
    """The end of a ``--stop-on-failed`` stop's line when the same command would not resume: under the money stop
    (a paid sweep with ``--max-total-usd``) with an attempt whose cost is unknown (``spent``), the resume refuses until
    ``--count-unknown-usd X`` counts it; "" otherwise (no limit, or every cost known or counted)."""
    if not plan["paid"] or max_total_usd is None:
        return ""
    unknown = spent(manifest, count_unknown_usd)[1]
    if not unknown:
        return ""
    return (f", adding --count-unknown-usd X: the cost of {', '.join(unknown)} is unknown (its method started, no "
            f"usage recorded), and under --max-total-usd {max_total_usd} the resume refuses until each such run is "
            "counted at X USD")


def execute(args, run_options: Sequence[str], machine, **inject) -> int:
    """``sweep run`` (module docstring); returns the sweep's exit status (``run_plan``)."""
    try:
        plan = make_plan(args, run_options)
    except ValueError as exc:
        return say_refused(exc)
    return run_plan(plan, Path(args.manifest), machine, allow_model_calls=args.allow_model_calls,
                    max_total_usd=args.max_total_usd, retry_failed=args.retry_failed,
                    stop_on_failed=args.stop_on_failed, wait_gpu=args.wait_gpu,
                    count_unknown_usd=args.count_unknown_usd, **inject)


def run_plan(plan: dict, path: Path, machine, *, allow_model_calls: bool, max_total_usd: Optional[float] = None,
             retry_failed: bool = False, stop_on_failed: bool = False, wait_gpu: Optional[float] = None,
             count_unknown_usd: Optional[float] = None, executor: Optional[RunExecutor] = None,
             sleep: Optional[Callable[[float], None]] = None, out=print,
             on_attempt: Optional[Callable[[dict, dict], None]] = None) -> int:
    """Run a plan's runs, recorded in the manifest at ``path`` (module docstring: resume, rows, money, GPU); the
    sweep's and the experiment's one executor. ``executor`` starts one run (default ``subprocess_executor``, looked up
    when called), ``sleep`` waits for the GPU (default ``time.sleep``) and ``on_attempt(run, attempt)`` is told of
    every finished attempt (the experiment's results table). ``stop_on_failed``: a run that fails or does not
    complete in this call stops the sweep (``not_completed``; module docstring, STOP)."""
    from .exits import EXIT_BUSY
    from mapnav_eval.run_config import cap_table_words
    from mapnav_eval.score import code_of, record_cap_table, record_identity
    executor = executor or subprocess_executor
    sleep = sleep or time.sleep
    if plan["paid"] and not allow_model_calls:
        return say_refused("a paid sweep (full runs call paid models) needs --allow-model-calls, given only with the "
                           "owner's approval")
    try:
        manifest = load_manifest(path, plan)
    except (OSError, ValueError) as exc:
        return say_refused(exc)
    manifest["max_total_usd"] = max_total_usd
    extra = (["--allow-model-calls"] if allow_model_calls else []) + (
        ["--machine", plan["machine"]] if plan.get("machine") else [])

    skipped = []
    for run in manifest["runs"]:                       # what the manifest says, checked against the disk
        if run["status"] == "done" and not run_outcome(Path(run["run_dir"]), plan["mode"])["done"]:
            out(f"{run['key']}: marked done, but its record in {run['run_dir']} is missing or invalid: now failed")
            run["status"] = "failed"
    write_manifest(path, manifest)
    for harness in rows_of(plan):         # resumed: one identity and cap table per row, the same config and caps
        why = identity_problem(manifest, harness)       # first: it reads the row's records, refusing what it cannot
        if why is not None:
            return say_refused(why)
        done, meta = row_records(done_dirs(manifest, harness))
        if not done:
            continue
        if why is None:
            try:
                planned = row_config_of(plan, harness, machine)
            except ValueError as exc:
                return say_refused(exc)
            ran, ran_caps = record_identity(done[0])["config_sha256"], record_cap_table(done[0], meta)
            ran_code = code_of(done[0].get("ids") or {})
            if planned["config_sha256"] != ran:
                why = (f"a resumed sweep under another config: {harness}'s done runs ran config_sha256 {ran}, the run "
                       f"options now resolve to {planned['config_sha256']} (a changed --config/--variant file or "
                       "flag); every run of a row shares one config (owner decision C4): restore the config or name "
                       "another manifest")
            elif dict(planned["cap_table"]) != ran_caps:
                why = (f"a resumed sweep under another cap table: {harness}'s done runs ran under "
                       f"{cap_table_words(ran_caps)}, its runs would now run under "
                       f"{cap_table_words(planned['cap_table'])} (a release that changed the cap table); every run of "
                       "a row runs under one cap table (owner decisions R5 and O42): name another manifest")
            elif planned["code_sha256"] != ran_code:
                why = (f"a resumed sweep under another code: {harness}'s done runs ran code {ran_code}, its method's "
                       f"folders now hash to {planned['code_sha256']} (a change to the harness or the framework); runs "
                       "of two codes are two conditions, never one row (owner decision O59): restore the code or name "
                       "another manifest")
        if why is not None:
            return say_refused(why)
    why = readings_problem(plan, manifest, machine, retry_failed)       # round 3, R: what its runs would read, before any is paid
    if why is not None:
        return say_refused(why)
    status = EXIT_OK
    earlier = [r["key"] for r in manifest["runs"] if r["status"] == "failed"]
    if stop_on_failed and earlier and not retry_failed:     # said before any run starts: they do not stop this one
        out(f"failed before this invocation's first run (in an earlier invocation, or a done run whose record is gone, "
            f"above), skipped and not stopping it (add --retry-failed to run them again): {', '.join(earlier)}")
    for run in manifest["runs"]:
        if run["status"] == "done":
            continue
        if run["status"] == "failed" and not retry_failed:
            skipped.append(run["key"])
            continue
        if run["status"] != "pending":
            out(f"{run['key']}: {run['status']} before; running it again")
        while True:
            if plan["paid"] and max_total_usd is not None:      # the money stop: only with a limit
                total, unknown = spent(manifest, count_unknown_usd)
                why = None
                if unknown:
                    why = (f"the cost of {', '.join(unknown)} is unknown (its method started, no usage recorded): the "
                           "limit cannot be kept; check the run, then resume with --count-unknown-usd X to count "
                           "each such run at X USD")
                elif total >= max_total_usd:
                    why = (f"this sweep's runs cost {total:.4f} USD (list-equivalent), which reaches --max-total-usd "
                           f"{max_total_usd}: {run['key']} and the runs after it are not started")
                if why:
                    manifest["stops"].append({"utc": utc_now(), "before": run["key"], "why": why})
                    write_manifest(path, manifest)
                    return say_refused(why)
            n = len(run["attempts"]) + 1
            tag = f"{run['tag']}-" if run.get("tag") else ""         # an experiment's rows share a harness
            name = f"{manifest['sweep_id']}-{tag}{run['episode']}-r{run['repeat']}-a{n}"
            run_dir = Path(machine.experiments) / "runs" / run["harness"] / name
            argv = ["run", "--harness", run["harness"], "--episode", run["episode"], "--repeat", str(run["repeat"]),
                    "--name", name, *run_options_of(plan, run), *extra]
            attempt = {"name": name, "run_dir": str(run_dir), "argv": argv, "start_utc": utc_now(), "end_utc": None,
                       "exit_status": None, "usd_list_equiv": None, "method_started": None, "wall_s": None}
            run["attempts"].append(attempt)
            run.update(status="running", run_dir=str(run_dir), start_utc=attempt["start_utc"], end_utc=None,
                       exit_status=None)
            write_manifest(path, manifest)
            out(f"{run['key']}: attempt {n} -> {run_dir}")
            started = time.monotonic()
            try:
                code = executor(argv)
            except KeyboardInterrupt:
                code = None
            found = run_outcome(run_dir, plan["mode"])
            status_seen = report_status(run_dir)
            attempt.update(end_utc=utc_now(), exit_status=code, usd_list_equiv=found["usd_list_equiv"],
                           method_started=found["method_started"],
                           wall_s=round(found["report_wall_s"] or (time.monotonic() - started), 3),
                           report_status=status_seen)
            if code is None:
                state = "interrupted"
            elif code == EXIT_BUSY:
                state = "busy"
            elif code == EXIT_REFUSED:
                state = "refused"
            else:
                state = "done" if found["done"] else "failed"
            mixed = None
            if state == "done" and plan["mode"] == "full":   # the new record joins its harness's row
                mixed = identity_problem(manifest, row_of(run), [run_dir])
                if mixed is not None:
                    state, attempt["identity_refused"] = "failed", mixed
            run.update(status=state, exit_status=code, usd_list_equiv=attempt["usd_list_equiv"],
                       wall_s=attempt["wall_s"], end_utc=attempt["end_utc"])
            write_manifest(path, manifest)
            if on_attempt is not None and state not in ("busy", "refused"):     # a run that ended, or was stopped
                on_attempt(run, attempt)
            if mixed is not None:
                return say_refused(f"{run['key']}: its record does not join its row: {mixed}; the sweep stops")
            if stop_on_failed and state == "done" and not_completed(plan["mode"], status_seen):     # scored, kept
                left = sum(r["status"] not in ("done", "failed") for r in manifest["runs"])
                shown = "none (no readable report.json)" if status_seen is None else repr(status_seen)
                why = (f"{run['key']} did not complete (report.json status {shown}, exit {code}; run folder "
                       f"{run_dir}): it is scored and stays in its row; --stop-on-failed stops the sweep, {left} "
                       "run(s) not started; the same command resumes it with the next run"
                       + unknown_cost_words(plan, manifest, max_total_usd, count_unknown_usd))
                manifest["stops"].append({"utc": utc_now(), "after": run["key"], "run_dir": str(run_dir),
                                          "exit_status": code, "report_status": status_seen, "why": why})
                write_manifest(path, manifest)
                out(why)
                return EXIT_FAILED
            if state == "interrupted":
                out(f"interrupted: the manifest {path} is consistent; the same command resumes the sweep")
                return EXIT_INTERRUPTED
            if state == "refused":
                return say_refused(f"{run['key']} was refused (exit 2; its line above says why): every run of this "
                                   "sweep would be; the sweep stops")
            if state == "busy":
                if wait_gpu is None:
                    say_refused(f"{run['key']}: the GPU lock is held; resume with the same command (or add "
                                "--wait-gpu SECONDS to wait and retry)", EXIT_BUSY)
                    return EXIT_BUSY
                out(f"{run['key']}: the GPU lock is held; waiting {wait_gpu:.0f} s, then retrying")
                try:
                    sleep(wait_gpu)
                except KeyboardInterrupt:
                    out(f"interrupted: the manifest {path} is consistent; the same command resumes the sweep")
                    return EXIT_INTERRUPTED
                continue
            if state == "failed":
                status = EXIT_FAILED
                if stop_on_failed:              # only a run failed in this call: an earlier one was skipped above
                    left = sum(r["status"] not in ("done", "failed") for r in manifest["runs"])
                    why = (f"{run['key']} failed (exit {code}, no valid record; run folder {run_dir}): "
                           f"--stop-on-failed stops the sweep, {left} run(s) not started; the same command resumes it "
                           "and skips this run, with --retry-failed it runs this run again"
                           + unknown_cost_words(plan, manifest, max_total_usd, count_unknown_usd))
                    manifest["stops"].append({"utc": utc_now(), "after": run["key"], "run_dir": str(run_dir),
                                              "exit_status": code, "report_status": status_seen,
                                              "why": why})
                    write_manifest(path, manifest)
                    out(why)
                    return EXIT_FAILED
            break
    total, _ = spent(manifest, count_unknown_usd)
    done = sum(r["status"] == "done" for r in manifest["runs"])
    out(f"sweep: {done}/{len(manifest['runs'])} runs done, {total:.4f} USD list-equivalent; manifest {path}")
    if skipped:
        out(f"failed runs not retried (add --retry-failed): {', '.join(skipped)}")
        status = EXIT_FAILED
    return status


def main(args, run_options: Sequence[str], machine, **inject) -> int:
    """``./mapnav sweep plan|run``: ``run_options`` are the arguments the sweep's parser did not take."""
    if args.sweep_command == "plan":
        try:
            plan = make_plan(args, run_options)
            planned = {h: row_config_of(plan, h, machine) for h in rows_of(plan)}
        except ValueError as exc:
            return say_refused(exc)
        est = estimates(plan, machine.experiments, planned)
        if args.json:
            print(json.dumps({"plan": plan, "estimates": est}, indent=2))
        else:
            print_plan(plan, est)
        return EXIT_OK
    return execute(args, run_options, machine, **inject)
