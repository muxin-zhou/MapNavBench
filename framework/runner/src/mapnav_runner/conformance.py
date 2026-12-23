"""``./mapnav conformance --harness NAME``: hold one harness to the framework's contract from outside it, with no
framework pin edited. Every harness has its hook and passes it: ours too, whose exact commands the runner's pinned
cases (``tests/data/design_contract.json``) also hold, and a harness the runner does not pin is held to this alone (the
runner's suite runs it on every such harness and on ours).

The checks, in order; each prints one line, ``PASS <check>``, ``FAIL <check>: <reason>`` or ``SKIP <check>: <why>``,
and the command exits 0 when none failed (conformant), 1 otherwise. A check that raises is a FAIL line with its reason
(never a refusal or a traceback); when ``contract`` fails because describe or budgets did not answer, each check that
needs the contract fails in one line saying so, and the rest still run:

1. ``files``: the harness folder's README.md, pyproject.toml, tests/conftest.py and its conformance hook
   tests/conformance.py (``mapnav_agent.testing.conformance_suite`` says what a hook holds); a baseline's UPSTREAM.md
   (MAINTAINING.md rule 6.2).
2. ``contract``: its ``describe`` and ``budgets`` answer in a process of their own (as for every run,
   ``designs.Design``), it names a setting, it takes exactly the benchmark caps, no budget is named like a cap, and a
   ``map_free`` declaration is a boolean its roles and inputs do not contradict (``designs.Design.map_free``).
3. ``config schema``: configs/schemas/config/v1/harnesses/<h>.schema.json is the one its contract generates and
   configs/schemas/config/v1/examples/<h>.resolved.json holds its defaults (``./mapnav new-harness`` writes both).
4. ``dry run <setting>``: for each of its settings the runner resolves a run of ``EPISODE`` and builds its command
   (``episode.dry_run``), on area C inputs built in the work folder with stand-in semantics (``STAND_IN_PERCEPTION``).
5. ``suite: ...``: the core's conformance suite, under pytest in a process of its own on the harness's PYTHONPATH:
   every case of the command contract, the commands of step 4 parse, and the hook's real offline trips keep the event
   format, the arrival contract and the channel declarations. One line per failed test, one summary line otherwise.
6. ``runner readers``: the same trips read by the runner's own readers: ``event_check.check_file`` (the post-run events
   check), ``scoring.arrival_check``, the watchdog's ``supervise.EventWatcher`` (every row read, the last one
   ``trip_end``) and ``channel_problems`` (every model call by a declared role, on its declared channels).
7. ``runner trip``: one full episode of ``EPISODE`` through ``episode.execute`` on the CPU kinematic point carrier (no
   Isaac, no GPU lock), on the default camera rig, in setting U for a map-free harness that runs U (its start check
   not applicable, which report.json must say), else in setting K when it takes K, under caps of ``TRIP_CAPS``: the
   method must not fail (``method_failure``), and the arrival check, the config check, the events check,
   ``channel_problems`` and the leak scan must pass; its status must be COMPLETED, or in setting U (a harness that
   reads the map) also one of a trip that never localized or failed its gate (``trip_statuses``). It is a
   ``--sim kinematic`` diagnostic run (tier 2 of the offline tests, docs/DECISIONS.md fw-13). A harness with model
   roles runs it only under its hook's ``OFFLINE_RUN``, and only when its contract declares those options free
   (``free_options``; mip_nav: a cell on MIP's scripted endpoint, the real CLI and bridge): an undeclared one fails,
   and each model call the trip records must report a cost of 0. Without an OFFLINE_RUN a full run would call paid
   models, so the check is skipped and the hook's stand-in trips (step 5) carry its events.

The method runs in the interpreter a run gets without a profile (``machine.default_method_python``: the checkout's
``.venv-method`` when ``scripts/setup.sh`` built it, else the runner's own); the runner trip is a diagnostic run, so a
shared interpreter is warned, not refused, and its report.json records the probe (``sandbox.method_interpreter``).

Nothing reads the machine profile or the shared experiments folder: every input, run and record is under the work
folder (``--out DIR`` keeps it there; by default a temporary folder, removed at the end). No model is called; no
network, no GPU.
"""
from __future__ import annotations

from contextlib import contextmanager
import dataclasses
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import tempfile
from typing import Callable, Iterator, List, Optional
import xml.etree.ElementTree as ET

from mapnav_eval.jsonl import jsonl_lines

from . import designs
from .paths import AGENT_SRC, EVAL_SRC, REPO, RUNNER_SRC, TOOLKIT_SRC

COMMAND = "conformance"
EPISODE = "area_C-L2-dev-0029"           # the runner's tests' episode (its start is settled; K and U both run)
HOOK = Path("tests") / "conformance.py"
# The suite's environment names and its trips manifest (mapnav_agent.testing.conformance_suite; the runner never
# imports the agent core's testing package, so the names are repeated here and the runner's tests hold them equal).
HOOK_ENV, COMMANDS_ENV, TRIPS_ENV = "MAPNAV_CONFORMANCE_HOOK", "MAPNAV_CONFORMANCE_COMMANDS", "MAPNAV_CONFORMANCE_TRIPS"
TRIPS_MANIFEST = "conformance_trips.json"
SUITE_MODULE = AGENT_SRC / "mapnav_agent" / "testing" / "conformance_suite.py"
SUITE_TIMEOUT_S = 900.0                  # the whole suite of one harness (offline trips included)
# The conformance trip's caps (fields of the benchmark cap table it changes): a conformance check, not a result row;
# its runner wall limit is this cap plus designs.METHOD_WALL_MARGIN_S.
TRIP_CAPS = {"max_wall_s": 300.0}
REVISION = "c" * 40                       # the stand-in perception models' revision
# A method plug-in for the conformance trip: two perception model families whose models answer at once (every pixel
# sidewalk, no detection), so a real harness's adapter runs offline with no model file and no library. The runner's
# reference-bound episode tests use the same text.
STAND_IN_PERCEPTION_MODULE = "mapnav_conformance_perception"
STAND_IN_PERCEPTION = '''"""A method plug-in of the runner's offline episodes: two perception model families whose
models answer at once (every pixel sidewalk, no detection), so a real harness's adapter runs offline with no model
file and no library."""
from dataclasses import dataclass
import io

import numpy as np

from mapnav_toolkit.semantic_families import DETECTION_ROLE, SEGMENTATION_ROLE, ModelFamily, register


@dataclass(frozen=True)
class Prepared:
    def __call__(self, rgb_png):
        from PIL import Image
        with Image.open(io.BytesIO(rgb_png)) as image:
            width, height = image.size
        return None, (height, width)


def metadata(directory, family):
    return {"id2label": {"0": "sidewalk", "1": "wall"}} if family.role == SEGMENTATION_ROLE else {}


def preparation(directory, family):
    return Prepared()


def segmenter(asset, device):
    return lambda inputs: np.array([[[1.0]], [[0.0]]])


def detector(asset, device, queries):
    return lambda inputs: None


def no_objects(output, queries, frame):
    return np.zeros(0, dtype=np.int64), np.zeros(0), np.zeros((0, 4))


for role, name, backend, decode in ((SEGMENTATION_ROLE, "bounds_test_segmenter", segmenter, lambda o, n, f: o),
                                    (DETECTION_ROLE, "bounds_test_detector", detector, no_objects)):
    register(ModelFamily(role=role, name=name, model_type=name, model_classes=("BoundsTestModel",),
                         processors=frozenset(), preprocessing_defaults={}, source="the runner's tests",
                         module=__name__, backend=backend, decode=decode, metadata=metadata,
                         preparation=preparation))
'''


@dataclasses.dataclass(frozen=True)
class Check:
    name: str
    status: str                 # "PASS" | "FAIL" | "SKIP"
    reason: str = ""

    def line(self) -> str:
        return f"{self.status} {self.name}" + (f": {self.reason}" if self.reason else "")


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND)
    p.add_argument("--harness", required=True, choices=sorted(designs.DESIGNS_BY_NAME))
    p.add_argument("--out", metavar="DIR", help="keep the work folder (inputs, trips, the runner trip) here; it must "
                                                "not exist or be empty")


def hub_model(cache: Path, repo: str, files: dict, revision: str = REVISION) -> dict:
    """A model in a model cache of the Hugging Face hub layout, as a download leaves it: each file a blob, linked from
    the revision's snapshot (``<cache>/models--<org>--<name>/snapshots/<revision>/<file>``). Returns {file: sha256}."""
    model = Path(cache) / f"models--{repo.replace('/', '--')}"
    snapshot = model / "snapshots" / revision
    (model / "blobs").mkdir(parents=True, exist_ok=True)
    snapshot.mkdir(parents=True, exist_ok=True)
    out = {}
    for name, text in files.items():
        out[name] = hashlib.sha256(text.encode()).hexdigest()
        (model / "blobs" / out[name]).write_text(text)
        (snapshot / name).symlink_to(Path("..", "..", "blobs", out[name]))
    return out


def stand_in_semantics(folder: Path, cache: Path, revision: str = REVISION) -> Path:
    """A semantics configuration naming the stand-in families (``STAND_IN_PERCEPTION``) with their files in ``cache``
    (the toolkit checks files and their sha256, not what they hold); returns its path."""
    config = Path(folder) / "semantics.json"
    config.parent.mkdir(parents=True, exist_ok=True)
    config.write_text(json.dumps({
        "device": "cpu",
        "segmentation": {"name": f"org/seg-model@{revision}", "architecture": "bounds_test_segmenter",
                         "files_sha256": hub_model(cache, "org/seg-model", {"config.json": "{}"}, revision),
                         "label_map": {"sidewalk": "pedestrian_surface"}, "minimum_probability": 0.5},
        "detection": {"name": f"org/det-model@{revision}", "architecture": "bounds_test_detector",
                      "files_sha256": hub_model(cache, "org/det-model", {"config.json": "{}"}, revision),
                      "queries": [{"text": "a person", "category": "person"}], "minimum_score": 0.2, "nms_iou": 0.5,
                      "maximum_objects": 8}}))
    return config


@contextmanager
def _work_folder(out: Optional[str]) -> Iterator[Path]:
    if out is not None:
        folder = Path(out).absolute()
        if folder.exists() and (not folder.is_dir() or any(folder.iterdir())):
            raise ValueError(f"--out {folder} is not an empty folder")
        folder.mkdir(parents=True, exist_ok=True)
        yield folder
        return
    folder = Path(tempfile.mkdtemp(prefix="mapnav_conformance_"))
    try:
        yield folder
    finally:
        shutil.rmtree(folder, ignore_errors=True)


class _Context:
    """What the checks share: the harness, the work folder, a machine of the work folder only, the stand-in inputs."""

    def __init__(self, design: designs.Design, work: Path):
        from .machine import Machine, default_method_python
        self.design, self.work = design, work
        # the method's interpreter a run on this machine gets by default (machine.default_method_python: the
        # checkout's .venv-method when scripts/setup.sh built it), never this machine's profile
        self.machine = Machine(experiments=work / "experiments", method_python=default_method_python(),
                               model_cache=work / "hub")
        self.inputs_root: Optional[Path] = None
        self.plugins: tuple = ()
        self.commands: List[list] = []
        self.contract_answered = False         # set by the contract check when describe and budgets answered

    def build_inputs(self) -> Path:
        """Area C's inputs under the work folder, with the stand-in semantics and its method plug-in (imported here,
        as a run imports its method plug-ins before it checks the semantics)."""
        if self.inputs_root is not None:
            return self.inputs_root
        from . import episode, inputs
        plugin_dir = self.work / "method_plugins"
        plugin_dir.mkdir(exist_ok=True)
        (plugin_dir / f"{STAND_IN_PERCEPTION_MODULE}.py").write_text(STAND_IN_PERCEPTION)
        if str(plugin_dir) not in sys.path:
            sys.path.insert(0, str(plugin_dir))
        self.plugins = episode.load_method_plugins([STAND_IN_PERCEPTION_MODULE])
        config = stand_in_semantics(self.work / "semantics", self.work / "hub")
        root = self.work / "inputs" / "area_C"
        inputs.build("C", self.machine, root=root, method_plugins=self.plugins, semantics=config)
        self.inputs_root = root
        return root


def _files(ctx: _Context) -> List[Check]:
    folder = ctx.design.folder
    needed = ["README.md", "pyproject.toml", "tests/conftest.py", str(HOOK)]
    if folder.parent.name == "baselines":
        needed.append("UPSTREAM.md")
    missing = [rel for rel in needed if not (folder / rel).is_file()]
    if missing:
        return [Check("files", "FAIL", f"{folder.relative_to(REPO)} lacks {', '.join(missing)}"
                                       + (f" (the hook: {HOOK}, see harnesses/reference/random_walk/{HOOK})"
                                          if str(HOOK) in missing else ""))]
    return [Check("files", "PASS")]


def _contract(ctx: _Context) -> List[Check]:
    from mapnav_agent.config import CAP_FIELDS
    d = ctx.design
    try:
        contract, budgets = d.contract, d.budget_defaults()
    except ValueError as exc:
        return [Check("contract", "FAIL", str(exc))]
    ctx.contract_answered = True
    problems = []
    if contract.get("design") != d.name:
        problems.append(f"describe names the harness {contract.get('design')!r}, not {d.name!r}")
    if not d.settings:
        problems.append("it names no setting")
    if d.caps != tuple(CAP_FIELDS):
        problems.append(f"its navigate takes the caps {list(d.caps)}, not the benchmark's {list(CAP_FIELDS)}")
    capped = sorted(set(budgets) & set(CAP_FIELDS))
    if capped:
        problems.append(f"budgets named like a cap {capped}: a cap's one home is the run's caps (--caps)")
    try:
        d.map_free
    except ValueError as exc:
        problems.append(str(exc))
    return [Check("contract", "FAIL", "; ".join(problems)) if problems else Check("contract", "PASS")]


def _config_schema(ctx: _Context) -> List[Check]:
    from mapnav_agent import harness_config as hc
    from . import config_cli
    d = ctx.design
    problems = []
    if config_cli.schema_drift([d.name]):
        problems.append(f"configs/schemas/config/v1/harnesses/{d.name}.schema.json is missing or not the one its contract "
                        "generates (./mapnav config-schemas --write)")
    example = config_cli.SCHEMA_DIR / "examples" / f"{d.name}.resolved.json"
    defaults = json.loads(json.dumps(hc.defaults(d.contract, d.budget_defaults())))
    if not example.is_file() or json.loads(example.read_text()) != defaults:
        problems.append(f"configs/schemas/config/v1/examples/{d.name}.resolved.json is missing or not its defaults")
    return [Check("config schema", "FAIL", "; ".join(problems)) if problems else Check("config schema", "PASS")]


def _dry_runs(ctx: _Context) -> List[Check]:
    from . import episode
    out = []
    try:
        root = ctx.build_inputs()
    except Exception as exc:  # noqa: BLE001 - the framework's inputs, not the harness: reported, not raised
        return [Check("dry run", "FAIL", f"the stand-in inputs could not be built: {type(exc).__name__}: {exc}")]
    for setting in ctx.design.settings:
        name = f"dry run {setting}"
        try:
            spec = episode.make_spec(ctx.design.name, EPISODE, ctx.machine, purpose="diagnostic", mode="dry-run",
                                     setting=setting)
            built = episode.dry_run(spec, ctx.machine, root)
        except (ValueError, KeyError) as exc:
            out.append(Check(name, "FAIL", str(exc)))
            continue
        command = built["method_command"]
        if command[1:4] != ["-m", ctx.design.package, "navigate"]:
            out.append(Check(name, "FAIL", f"the runner built {command[:4]}"))
            continue
        ctx.commands.append(command[3:])
        out.append(Check(name, "PASS"))
    return out


def _suite_env(ctx: _Context, trips: Path, commands: Path) -> dict:
    keep = ("PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "TZ")
    env = {k: os.environ[k] for k in keep if k in os.environ}
    path = [str(TOOLKIT_SRC), str(AGENT_SRC), str(ctx.design.folder / "src"), str(EVAL_SRC), str(RUNNER_SRC)]
    return {**env, "PYTHONPATH": os.pathsep.join(path), "PYTHONDONTWRITEBYTECODE": "1",
            "CUDA_VISIBLE_DEVICES": "", HOOK_ENV: str(ctx.design.folder / HOOK), COMMANDS_ENV: str(commands),
            TRIPS_ENV: str(trips)}


SETUP_ERROR = 'failed on setup with "'      # junit's message of an error in a test's fixtures (the hook, its trips)


def _reason(element) -> str:
    text = (element.get("message") or element.text or "").strip()
    if text.startswith(SETUP_ERROR):
        text = text[len(SETUP_ERROR):].rstrip('"')
    for prefix in ("AssertionError: ", "Failed: "):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return (text.splitlines() or ["failed"])[0][:400]


def _test_label(case) -> str:
    name = case.get("name", "")
    return {"test_budgets_command": "budgets", "test_describe_command": "describe",
            "test_the_runner_s_commands_parse": "the runner's commands parse",
            "test_its_trips_keep_the_event_format": "trips: event format",
            "test_its_trips_keep_the_arrival_contract": "trips: arrival contract",
            "test_its_trips_send_each_role_exactly_its_channels": "trips: channels"}.get(
        name, name.replace("test_navigate_keeps_the_contract", "navigate"))


def _suite(ctx: _Context) -> List[Check]:
    if not (ctx.design.folder / HOOK).is_file():
        return [Check("suite", "FAIL", f"no conformance hook ({HOOK}): nothing to run the shared checks through")]
    folder = ctx.work / "suite"
    trips, basetemp = folder / "trips", folder / "pytest"
    trips.mkdir(parents=True)
    commands = folder / "commands.json"
    commands.write_text(json.dumps(ctx.commands))
    junit = folder / "junit.xml"
    # --noconftest: the suite module lives in this checkout, whose root conftest.py (every suite in one process) is
    # not the harness's; a hook imports its own tests/conftest.py itself if it needs it
    cmd = [sys.executable, "-B", "-m", "pytest", "-q", "-p", "no:cacheprovider", "-c", os.devnull, "--noconftest",
           "--rootdir", str(folder), "--basetemp", str(basetemp), f"--junitxml={junit}", str(SUITE_MODULE)]
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, env=_suite_env(ctx, trips, commands),
                              cwd=str(ctx.design.folder), timeout=SUITE_TIMEOUT_S)
    except subprocess.TimeoutExpired:
        return [Check("suite", "FAIL", f"no end in {SUITE_TIMEOUT_S:g} s")]
    (folder / "pytest.log").write_text(proc.stdout + proc.stderr)
    if not junit.is_file():
        tail = (proc.stdout + proc.stderr).strip().splitlines()[-1:] or ["no output"]
        return [Check("suite", "FAIL", f"pytest exited {proc.returncode} without a report: {tail[0][:300]}")]
    passed, skipped, out, seen = 0, 0, [], set()
    for case in ET.parse(junit).getroot().iter("testcase"):
        bad = case.find("failure") if case.find("failure") is not None else case.find("error")
        if bad is not None:          # a fixture's error (the hook, its trips) is one line, whichever tests it stopped
            setup = (bad.get("message") or "").startswith(SETUP_ERROR)
            line = Check(f"suite: {'hook' if setup else _test_label(case)}", "FAIL", _reason(bad))
            if line.line() not in seen:
                seen.add(line.line())
                out.append(line)
        elif case.find("skipped") is not None:
            skipped += 1
        else:
            passed += 1
    if not out and passed == 0:
        return [Check("suite", "FAIL", f"no test ran (pytest exited {proc.returncode})")]
    if not out and proc.returncode != 0:
        return [Check("suite", "FAIL", f"pytest exited {proc.returncode}: see {folder / 'pytest.log'}")]
    return out or [Check("suite", "PASS", f"{passed} passed, {skipped} not applicable to this contract")]


def _trip_options(records: Path) -> dict:
    """The resolved options of a suite trip's run, when its folder holds a runner's ``report.json`` (its ``config.options``, the run's
    spec); {} (every option at its default) for a hook's trip, which names none."""
    report = records / "report.json"
    try:
        return dict((json.loads(report.read_text()).get("config") or {}).get("options") or {}) if report.is_file() else {}
    except (OSError, ValueError):
        return {}


def trip_channel_problems(design, records: Path) -> List[str]:
    """The suite trip's model calls (``records/events.jsonl``) its roles do not allow, the roles as its run's options declare them
    (``_trip_options``, ``Design.roles_in``): the check ``_runner_readers`` makes of each trip."""
    return channel_problems(records / "events.jsonl", design.roles_in(_trip_options(records)))


def run_channel_problems(design, report: dict, events: Path) -> List[str]:
    """The runner trip's model calls (its method's ``events``) its roles do not allow, the roles as the run's resolved options in its
    ``report.json`` declare them (``config.options``, the run's spec; ``Design.roles_in``): the check ``_runner_trip`` makes."""
    return channel_problems(events, design.roles_in((report.get("config") or {}).get("options") or {}))


def channel_problems(events: Path, roles) -> List[str]:
    """The model calls of a trip's events that its contract does not allow: every ``model_call`` start row names a
    declared role and carries channels, each covered by that role's declaration (``Role.sees``,
    ``mapnav_agent.channels.covers``). Give the roles as the run declares them (``Design.roles_in`` of its options, round 3 T5):
    the contract's base roles lack what an option value adds (``option_tools``' results, ``option_sees``). The calls are checked before they are sent (``RecordedGateway``); this reads the
    record afterwards, as the core suite's channel check does over the hook's trips."""
    from mapnav_agent.channels import covers
    from .run_records import read_events
    declared = {role.name: role for role in roles}
    problems = []
    for row in read_events(events)["rows"]:
        if row.get("kind") != "model_call" or row.get("phase") != "start":
            continue
        role, channels = declared.get(row.get("role")), (row.get("data") or {}).get("channels")
        if role is None:
            problems.append(f"a call of role {row.get('role')!r}, which the contract does not declare")
        elif channels is None:
            problems.append(f"a call of {role.name} records no channels (row {row.get('seq')})")
        else:
            problems += [f"{role.name} was sent {c!r}, which its declaration {list(role.sees)} does not name"
                         for c in channels if not covers(role.sees, c)]
    return list(dict.fromkeys(problems))


def _runner_readers(ctx: _Context) -> List[Check]:
    from mapnav_agent.event_check import check_file
    from . import scoring, supervise
    manifest = ctx.work / "suite" / "trips" / TRIPS_MANIFEST
    if not manifest.is_file():
        return [Check("runner readers", "SKIP", "the suite left no trips to read")]
    problems = []
    for records in map(Path, json.loads(manifest.read_text())["records"]):
        label = os.path.relpath(records, manifest.parent)
        events = records / "events.jsonl"
        checked = check_file(events, ctx.design.name)
        if checked.get("valid") is not True:
            first = checked.get("skipped") or (checked.get("problems") or ["?"])[0]
            problems.append(f"{label}: events check: {first}")
        result_file = records / "result.json"
        result = json.loads(result_file.read_text()) if result_file.is_file() else None
        if result is None:
            problems.append(f"{label}: no result.json")
        arrival = scoring.arrival_check(result, events)
        if not arrival["ok"]:
            problems.append(f"{label}: arrival check: {arrival['problem']}")
        problems += [f"{label}: {p}" for p in trip_channel_problems(ctx.design, records)]
        watcher = supervise.EventWatcher(events)
        rows = watcher.poll()
        if not rows or watcher.last_kind != "trip_end":
            problems.append(f"{label}: the watchdog's reader ends on {watcher.last_kind!r}, not trip_end")
    return [Check("runner readers", "FAIL", "; ".join(problems)) if problems else Check("runner readers", "PASS")]


def trip_statuses(setting: str, map_free: bool = False) -> tuple:
    """The statuses a conformant runner trip of ``setting`` may end with. Setting U of a harness that reads the map:
    the runner's OK statuses and METHOD_ENDED_BEFORE_INIT (a U trip that never localized, or failed its gate, did not
    fail as a method). Setting U of a map-free harness (no start check: not applicable) and any other setting (K, an
    oracle row, whose start is given): only COMPLETED, since ending before init or at a gate there is a broken
    harness."""
    from . import scoring
    return (*scoring.OK_STATUSES, "METHOD_ENDED_BEFORE_INIT") if setting == "U" and not map_free else ("COMPLETED",)


def offline_run(ctx: _Context) -> Optional[dict]:
    """The hook's ``OFFLINE_RUN`` as the suite read it (its trips manifest; ``conformance_suite.offline_run``): the
    options under which a full run of a harness with model roles calls no model. None without one or without the
    suite's manifest."""
    manifest = ctx.work / "suite" / "trips" / TRIPS_MANIFEST
    if not manifest.is_file():
        return None
    return json.loads(manifest.read_text()).get("offline_run")


def paid_calls(events: Path) -> List[str]:
    """The model calls of an OFFLINE_RUN trip not shown free: each ended call must report a cost of 0 (a scripted
    endpoint's). One that reports a cost, or none (a client that tells no cost may have called a paid model), is a
    problem."""
    paid = []
    for line in jsonl_lines(events.read_text()):
        row = json.loads(line)
        if row.get("kind") != "model_call" or row.get("phase") == "start":
            continue
        usage = (row.get("data") or {}).get("usage") or {}
        cost = usage.get("cost_usd")
        if cost is None:
            paid.append(f"the offline run's call {usage.get('call_index')} reports no cost, so it is not shown free")
        elif cost != 0:
            paid.append(f"the offline run paid a model: call {usage.get('call_index')} cost {cost} USD")
    return paid


def _runner_trip(ctx: _Context) -> List[Check]:
    from . import episode
    d = ctx.design
    offline = offline_run(ctx)
    if d.roles and offline is None:
        return [Check("runner trip", "SKIP", f"it has model roles ({', '.join(r.name for r in d.roles)}): a full run "
                                             "calls paid models, and its hook names no OFFLINE_RUN (the options under "
                                             "which it calls none); its hook's stand-in trips carry its events")]
    if d.roles:
        try:
            free = d.free_in(offline)
        except ValueError as exc:
            return [Check("runner trip", "FAIL", str(exc))]
        if not free:
            return [Check("runner trip", "FAIL", f"its hook's OFFLINE_RUN {json.dumps(offline, sort_keys=True)} is no run "
                                                 "its contract declares free (free_options), so it may call a paid model; "
                                                 "declare the option values whose runs call no model in its contract")]
    try:
        root = ctx.build_inputs()
    except Exception as exc:  # noqa: BLE001
        return [Check("runner trip", "FAIL", f"the stand-in inputs could not be built: {type(exc).__name__}: {exc}")]
    map_free = d.map_free
    setting = "U" if map_free and "U" in d.settings else "K" if "K" in d.settings else d.settings[0]
    trip = ctx.work / "runner_trip"
    trip.mkdir()
    world = trip / "world.json"
    world.write_text(json.dumps({"solids": [], "ground_z0": 0.0}))      # an open box world: nothing to collide with
    try:
        spec = episode.make_spec(d.name, EPISODE, ctx.machine, purpose="diagnostic", mode="full",
                                 run_name="conformance", setting=setting, caps=dict(TRIP_CAPS),
                                 options=dict(offline or {}), sim="kinematic",       # ./mapnav run --sim kinematic
                                 method_plugins=[STAND_IN_PERCEPTION_MODULE])        # the default rig
        # a harness with model roles runs here only under an OFFLINE_RUN its contract declares free (above)
        episode.execute(spec, ctx.machine, allow_model_calls=bool(d.roles), inputs_root=root,
                        sim=episode.Sim.kinematic(world), log=lambda line: None)
    except ValueError as exc:
        return [Check("runner trip", "FAIL", f"refused: {exc}")]
    report_file = ctx.machine.experiments / "runs" / d.name / "conformance" / "report.json"
    if not report_file.is_file():
        return [Check("runner trip", "FAIL", "the run wrote no report.json")]
    report = json.loads(report_file.read_text())
    problems = []
    if report.get("method_failure"):
        problems.append(f"the method failed: {report['method_failure']}")
    elif report.get("status") not in trip_statuses(setting, map_free):
        problems.append(f"status {report.get('status')}" + (f" ({report['error']})" if report.get("error") else "")
                        + (": a map-free trip in setting U has no start check, so it must end COMPLETED"
                           if setting == "U" and map_free else "" if setting == "U" else
                           f": a trip in setting {setting} knows its start, so it must end COMPLETED"))
    if setting == "U" and map_free and (report.get("init_gate") or {}).get("status") != "not_applicable":
        problems.append(f"a map-free trip in setting U records its start check as not applicable, not "
                        f"{report.get('init_gate')!r}")
    arrival, configured = report.get("arrival_check") or {}, report.get("config_check") or {}
    if not arrival.get("ok") and str(arrival.get("problem")) not in " ".join(problems):
        problems.append(f"arrival check: {arrival.get('problem')}")
    if not configured.get("ok") and str(configured.get("problem")) not in " ".join(problems):
        problems.append(f"config check: {configured.get('problem') or 'no trip_start'}")
    events = report.get("events_check") or {}
    if events.get("valid") is not True:
        first = (events.get("problems") or [events.get("skipped") or events.get("error")])[0]
        problems.append(f"events check: {first}")
    method_events = report_file.parent / "method" / "events.jsonl"
    if method_events.is_file():
        problems += run_channel_problems(d, report, method_events)
        if offline:
            problems += paid_calls(method_events)
    if (report.get("leak_scan") or {}).get("clean") is not True:
        problems.append(f"leak scan not clean: {report.get('leak_scan')}")
    if (report.get("channel_reads") or {}).get("clean") is False:
        problems.append(f"channel reads not clean: {report.get('channel_reads')}")
    where = f"setting {setting}, status {report.get('status')}, exit {report.get('method_exit_status')}" + (
        f", offline run {json.dumps(offline, sort_keys=True)}" if offline else "")
    return [Check("runner trip", "FAIL", "; ".join(problems) + f" ({where})") if problems
            else Check("runner trip", "PASS", where)]


# (the check's name, its function, whether it needs the harness's contract). A check that needs the contract fails in
# one line when ``contract`` failed (the contract is not asked again: a describe that hangs costs its timeout once).
STEPS: tuple = (("files", _files, False), ("contract", _contract, False), ("config schema", _config_schema, True),
                ("dry run", _dry_runs, True), ("suite", _suite, False), ("runner readers", _runner_readers, True),
                ("runner trip", _runner_trip, True))
NEEDS_CONTRACT = "needs the harness's contract, which did not answer (see contract)"


@contextmanager
def _process_kept() -> Iterator[None]:
    """What a check changes in its own process, restored afterwards: ``sys.path`` (the stand-in plug-in's folder), the
    perception family registry (the stand-in families, and whether its entry-point group is installed) and the
    stand-in plug-in's module (its file sat in the work folder, which is gone), so a caller (the runner's own suite)
    may check again, or register the same stand-in families itself, after a check."""
    from mapnav_toolkit import semantic_families
    path, modules = list(sys.path), set(sys.modules)
    registry, group = semantic_families._REGISTRY, semantic_families._PLUGINS
    saved = {role: dict(families) for role, families in registry.items()}
    installed = group.installed            # its entry-point families, installed again if a check installed them
    try:
        yield
    finally:
        sys.path[:] = path
        group.installed = installed
        for role in list(registry):
            registry[role].clear()
            registry[role].update(saved.get(role, {}))
        for name in set(sys.modules) - modules:
            if name == STAND_IN_PERCEPTION_MODULE:
                del sys.modules[name]


def check(name: str, out: Optional[str] = None, log: Callable[[str], None] = print) -> List[Check]:
    """Every check of the harness ``name`` (``designs.get``: ValueError for an unknown one), each line logged as it
    comes; the work folder is ``out`` (kept) or a temporary one (removed). Every check gets its line: one that raises
    (a harness's command that fails or hangs, ValueError, or anything else) is a FAIL with the reason, never a refusal
    of the command or a traceback, and the checks after it still run. The caller's process is left as it was found
    (``_process_kept``)."""
    design = designs.get(name)
    checks: List[Check] = []
    with _work_folder(out) as work, _process_kept():
        ctx = _Context(design, work)
        contract_failed = False
        for label, step, needs_contract in STEPS:
            if needs_contract and contract_failed:
                found = [Check(label, "FAIL", NEEDS_CONTRACT)]
            else:
                try:
                    found = step(ctx)
                except ValueError as exc:
                    found = [Check(label, "FAIL", str(exc))]
                except Exception as exc:  # noqa: BLE001 - a harness's failure is a line of the report, not a traceback
                    found = [Check(label, "FAIL", f"{type(exc).__name__}: {exc}")]
            if label == "contract":
                contract_failed = not ctx.contract_answered
            for c in found:
                log(c.line())
                checks.append(c)
    return checks


def run(args) -> int:
    """The command: 0 conformant, 1 not (a line per failed check, a harness whose commands fail or hang included), 2
    refused (an --out that is not an empty folder)."""
    from .exits import EXIT_FAILED, EXIT_OK, say_refused
    try:
        checks = check(args.harness, args.out)
    except ValueError as exc:
        return say_refused(exc)
    failed = [c for c in checks if c.status == "FAIL"]
    print(f"{args.harness}: " + ("conformant" if not failed else f"not conformant ({len(failed)} failed)"))
    return EXIT_FAILED if failed else EXIT_OK
