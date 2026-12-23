"""One episode of any harness, evaluation side, one episode per process.

    python -m mapnav_runner run --harness mip_nav --episode area_C-L2-dev-0029 [--mode full|placement|dry-run] ...

This module is the plan side: it resolves a request into a RunSpec (``make_spec``), checks it (``prepare``), prints a
dry run, takes the GPU slot, opens the run folder (``execute``) and records the run's plan (``plan``, the pipeline's
first stage, which it hands to ``pipeline.run``); the episode itself is the staged pipeline of ``pipeline`` (plan,
lease, start check, spawn, supervise, post-run checks, score, seal), whose stages' names this module re-exports for
its callers. The pipeline and its stages never import this module.

The flow:
  1. the area's universal inputs (``inputs``, verified against INPUTS.json) and the episode row (truth, eval side),
     whose area must have success zones (``mapnav_eval.score.success_zones``, owner decision O25) and which must hold
     its request sentence (owner decision O27: a MapLadder area's rows get theirs once approved, ``area_requests``),
     else the run is refused before it starts; so is a full diagnostic run of a test area's episode (owner decision
     O24: a test area is untouched until the runs, which are comparison runs), a test area's run whose folder would lie
     in a git checkout (O30: its truth stays outside every checkout), and a full comparison run of an area whose
     comparison pins the scorer config lacks (``mapnav_eval.score.comparison_unpinned``: its score would be refused),
     or whose band raster or out-of-area frame on this machine is not the pinned one, or whose area spec or Isaac stage
     here is not the one its raster was made from or cannot be told (``comparison_problems``,
     ``area_rasters.problems_here``);
  2. a fresh simulator server (the harness's ``EpisodeServers``, process isolation; ``lease``) with the run's robot body
     (``robots.run_body``: ``--body NAME [--body-config FILE]``, and the simulator settings the body needs; the point
     carrier by default), reset at the episode's start, under a GPU slot (``gpu.Semaphore``); ``--sim kinematic``: on
     the CPU kinematic world instead, a diagnostic run whose record is a row of its own (``KINEMATIC_ROW_LABEL``);
  3. the start check: the requested start lies more than its zones' outer radius plus SETTLED_START_MAX_M from the
     goal's footprint and the settled start within SETTLED_START_MAX_M of it, so the settled start lies outside every
     zone (owner decision O26, ``verify_start``), the spawn is ok, and the backend reports every value the body
     requires (its backend name, its config's parameters, a measured body's walking policy). A rejected start ends the
     episode (PLACEMENT_REJECTED); a placement run ends here either way;
  4. setting U: the live init gate (``gate``, ``supervise``), or, for a harness whose contract declares it reads no
     map (``designs.Design.map_free``), no start check: recorded as not applicable (``gate.not_applicable_gate``), and
     after the trip such a harness fails if it showed a model the map or localized on one (``scoring.map_free_breach``);
     setting K: the start pose on the map, given at t = 0;
     a labelled oracle row (``oracle-<what>``): its oracle channel, served to the method through the relay for as long
     as it runs (``oracle_rows``: every read labelled and logged), the start given;
  5. the method: the harness's command (``designs``), run in the episode's own ``inputs/`` folder (map.png, the raw
     map, which the method parses itself, owner decision R10, 2026-10-21; adapter.json with the body's geometry and
     capability from ``robots``: the only files it is given, besides the repository's method data an option names,
     such as a robot card), supervised by the watchdog and the wall limit; report.json keeps which parse the method
     used (``method_map_parse``: its records' ``map_parse.json``, when it wrote one);
  6. the truth dump, the episode record (``scoring`` fills its run fields; the harness scorer, ``mapnav_eval.score``,
     its evaluation fields, from ``evaluation/score_inputs.json``), report.json, and the harness's own summary;
  7. the post-run checks, recorded in report.json: ``config_check`` (the method's config_sha256 against
     config.resolved.json's), ``caps_check``, ``leak_scan``, ``pictures_check`` (``picture_check``: where each picture
     a model was sent came from) and ``events_check``; the leak scan and the picture check go into the record's
     ``integrity`` too, and each role's model snapshot into ``ids.models``.

The method's interpreter (fw-5, L0): before a full run's folder exists, ``check_method_interpreter`` starts the
machine's ``method_python`` once with the method's exact environment and PYTHONPATH (``spawn.method_interpreter``) and
asks whether it finds the runner, any evaluator module (``mapnav_eval.layers``) or another harness's package. A
comparison run whose interpreter finds any is refused (``METHOD_PATH_LEAK``: the names and the fix); a diagnostic run
goes on, warned (report.json ``warnings``). report.json's ``sandbox.method_interpreter`` records the answer
({python, isolated, importable, confined}; a diagnostic run whose interpreter could not answer records isolated,
importable and confined None and the reason in ``problem``; a record without the field reads as not recorded,
``spawn.interpreter_record``). The probe runs in ``execute``, before the GPU lock and the run folder; ``plan`` copies its
record and warning into report.json.

Sealed runs (review 1.3.3): a full comparison run is refused (exit 2, one line, before any run folder) on a checkout
with changed, staged or untracked files, or one git cannot read (``worktree_state``); a diagnostic or placement run still
runs, warned on stderr and recorded (report.json ``worktree`` and ``warnings``). Every run folder gets a
``manifest.json`` (``run_manifest``): "open" when the folder is made, and, written last after report.json, every file
with its sha256 and size and the status "finalized"; ``./mapnav compare`` refuses a record whose run folder does not
match it.

Modes: ``dry-run`` resolves everything and prints the method command without a simulator or a model (free);
``placement`` runs steps 1-3 (free, uses the GPU); ``full`` runs every step and calls paid models, so it needs
``--allow-model-calls``, except for a harness with no model role (a reference bound, ``harnesses/reference/``), which
calls none.

A harness that takes the seed input gets the run's seed (``method_seed``: a derivation of the episode row's public
seed and the repeat index, never the seed the simulator's odometry noise is drawn from).

Method plug-ins (``--method-plugin MODULE``): a module of the method's side that registers what the method's inputs
name, such as a perception model family the semantics configuration names. The runner imports it in its own process
before it checks the semantics configuration (when it builds the inputs, and a full run's check of the built one), the
harness's command gets it as ``--plugin MODULE``, its import root goes on the method's PYTHONPATH, and the run's spec and
report record it with its file's sha256 (``load_method_plugins``). A run without plug-ins records and runs what it did
before they existed.

Caps: every run runs under the benchmark caps (max_wall_s, max_walk_m, max_model_calls, max_cost_usd), the cap table's
for its episode (``mapnav_eval.run_config.table_caps``: ``COMPARISON_CAPS`` and the episode's walk cap by
``WALK_CAP_RULE`` from the length frozen in its row, owner decisions O31 and O42) unless the run gives others (``--caps
JSON``, field by field; such rows never pair with the table's, as the run rules record the caps and the walk cap's
rule): ``run_caps``.
The run config holds them (the simulator enforces max_walk_m), the method gets them with the walk cap null
(``method_caps``, its ``--caps``: its run ledger and its wall check; under the table the walk cap tells the episode's
frozen length, so the method is never told it), the runner's wall limit is max_wall_s plus its margin, and after the
trip report.json's ``caps_check`` compares the method's reported model calls and cost with them
(``scoring.caps_check``). A ``--budgets`` field named like a cap is refused: a cap has one home.

The success radius: the method is told its episode's headline success radius (owner decision O33), its area's headline
zone in the scorer config (``success_radius``: ``mapnav_eval.score.success_zones``, O25, the lookup the scorer and step
1 make, by the area its row names), resolved with the run: the RunSpec and the run config record it beside the caps
(the method-visible run.json keeps it) and the method's command gets it as ``--success-radius-m``. An episode whose area
has no success zones is refused there, before anything starts.

Secrets: only the keys of the providers the run's models and its options call reach the method (each read from the machine profile's
``decision_keys`` file of its provider, put in the method's environment as that provider's variable,
``mapnav_toolkit.decisions.PROVIDERS``, never saved or printed): the decision roles' providers, a frontier role's on
a backend over an API (Jev, owner decision O79), and those a run's options call (a contract's ``option_providers``: a
tool that asks a decision model, owner decision O85). The other frontier models (navigator, walker) run on their backends'
CLIs and those CLIs' own logins; no OpenAI or Anthropic API key reaches the method.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass, field, replace
import datetime as dt
import hashlib
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import traceback
from typing import Dict, List, Mapping, Optional, Sequence, Tuple

from mapnav_agent import harness_config as hc
from mapnav_agent.gateways import DEFAULT_MODEL_TIMEOUT_S, client_version
from mapnav_eval.provenance import file_sha256
from mapnav_toolkit.decisions import PROVIDERS    # each provider's key variable in the method's environment
from mapnav_agent.config import Caps, camera_problems, cli_backends_used, providers_used, read_problems
from mapnav_eval.run_config import CAP_NAMES, COMPARISON_CAPS, WALK_CAP_RULE, cap_table, row_walk_cap, table_caps
from mapnav_toolkit.refusal import Refused as ContractRefused

from . import designs, gate as gates, inputs as inputs_mod, oracle_rows, robots, reruns, run_manifest, sandbox, seal, \
    truth as truth_mod
from . import trip_set
from . import world_truth as world_truth_mod
from .exits import EXIT_BUSY, EXIT_FAILED, EXIT_OK, say_refused  # noqa: F401 - EXIT_FAILED: callers read it here
from .gpu import GpuBusy, Semaphore
from .machine import Machine, default_profile
from .paths import EVAL_SRC, REPO
from .supervise import WATCHDOG_STALL_S

# The stages' names that callers and tests still reach through this module (the plan side's facade).
from .episode_record import localizations, record_checks  # noqa: F401
from .lease import (SERVER_READY_TIMEOUT_S, SITE_FILE, episode_servers, server_args, server_config,  # noqa: F401
                    simulator_failed, truth_and_server_end, world_nodes)
from .post_checks import config_check, method_map_parse  # noqa: F401
from .seal import SIM_BUSY, STARTED  # noqa: F401
from .spawn import CARD_FILE, METHOD_ENV_KEEP, checked_plugins, method_call, method_caps, method_env, method_path, plugin_root  # noqa: F401
from .start_check import SETTLED_START_MAX_M, verify_start  # noqa: F401

MODES = ("full", "placement", "dry-run")
PURPOSES = ("comparison", "diagnostic")
SIMS = ("isaac", "kinematic")          # --sim: Isaac Sim (every comparable run) or the CPU kinematic world
KINEMATIC_ROW_LABEL = "cpu kinematic world"     # the row label of a --sim kinematic run's record: never paired
WEATHER_FILE = "weather.json"                   # the run's weather rung, in its truth folder, for the server
FLAT_WORLD = Path(__file__).with_name("worlds") / "flat.json"    # --sim kinematic's default world: flat ground


class Refused(ValueError):
    """The run was not started: a bad request or a missing machine input (exit status EXIT_REFUSED). A newer refusal's
    message starts with its code (``SIM_NOT_COMPARABLE: ...``)."""


@dataclass(frozen=True)
class Sim:
    """The simulator of a run: Isaac Sim with the area's stage (every real run, under the GPU lock), on this machine or
    on the machine profile's remote site (``site``: the site holds its own GPU lock), or the CPU kinematic backend with
    a box world (the runner's own offline tests; no GPU, no lock)."""
    backend: str                        # "isaac" | "kinematic"
    args: Tuple[str, ...]               # its own server arguments
    python: str                         # the server's Python ("" on a remote site: the site names its own)
    env: Tuple[Tuple[str, str], ...] = ()   # environment the server needs (machine paths)
    config: Optional[str] = None        # its own simulator configuration (None: the harness's defaults)
    site: Optional[dict] = None         # a remote site (mapnav_eval.remote.site), validated; None: this machine
    image_sha256: Optional[str] = None  # the Isaac image the server runs in: the site's on a site, else the profile's
    start_allowance: Optional[dict] = None   # the longer start its stage's manifest allows (``start_allowance``)

    @property
    def ready_timeout_s(self) -> float:
        """How long the runner waits for its server to be ready: SERVER_READY_TIMEOUT_S, or on this machine the longer
        start its stage allows; through a remote site the cap wait within it stays every stage's and the start gets
        the allowance (``mapnav_eval.remote.shim.site_ready_timeout``)."""
        if not self.start_allowance:
            return SERVER_READY_TIMEOUT_S
        allowed = float(self.start_allowance["server_ready_s"])
        if self.site is not None:
            from mapnav_eval.remote.shim import site_ready_timeout
            return site_ready_timeout(SERVER_READY_TIMEOUT_S, allowed)
        return max(float(SERVER_READY_TIMEOUT_S), allowed)

    @classmethod
    def isaac(cls, machine: Machine, area: str) -> "Sim":
        from mapnav_eval.paths import REPO_POLICY
        manifest = machine.area_manifest(area)
        return cls("isaac", ("--area-manifest", str(manifest)), str(machine.isaac_python),
                   # the server's paths, explicitly: the machine's (the harness has no defaults for them) and this
                   # repository's policy, whatever the caller's environment holds
                   (("MAPNAV_REPO", str(REPO)), ("MAPNAV_GO2_POLICY", str(REPO / REPO_POLICY)),
                    ("MAPNAV_ISAAC_PYTHON", str(machine.isaac_python)), ("MAPNAV_GO2_USD", str(machine.go2_usd))),
                   image_sha256=machine.isaac_image_sha256, start_allowance=stage_start_allowance(manifest))

    @classmethod
    def remote(cls, machine: Machine, area: str) -> "Sim":
        """Isaac Sim with the area's stage on the profile's ``sim_site``: the server gets the same machine paths, which
        the remote shim moves to the site's copies (the site's own Isaac python replaces ``isaac_python``)."""
        from mapnav_eval.paths import REPO_POLICY
        from mapnav_eval.remote.site import SiteError
        try:
            site = machine.site()
        except SiteError as exc:
            raise Refused(str(exc)) from None
        manifest = machine.area_manifest(area)
        return cls("isaac", ("--area-manifest", str(manifest)), "",
                   (("MAPNAV_REPO", str(REPO)), ("MAPNAV_GO2_POLICY", str(REPO / REPO_POLICY)),
                    ("MAPNAV_GO2_USD", str(machine.go2_usd))), site=site.as_dict(),
                   image_sha256=site.isaac_image_sha256, start_allowance=stage_start_allowance(manifest))

    def with_stage(self, manifest: Path) -> "Sim":
        """This simulator with another stage (a stage rung's, P26 part B) as its ``--area-manifest``."""
        args = list(self.args)
        args[args.index("--area-manifest") + 1] = str(manifest)
        return replace(self, args=tuple(args))

    @classmethod
    def kinematic(cls, world: Path, config: Optional[Path] = None) -> "Sim":
        return cls("kinematic", ("--kinematic-world", str(world)), sys.executable,
                   config=str(config) if config else None)


def stage_start_allowance(manifest) -> Optional[dict]:
    """The longer start an area manifest allows its server: its ``start_allowance``, {"server_ready_s": seconds above
    zero, "source": where the number comes from} (a GRScenes home's: ``mapnav_eval.scenes.grscenes.START_ALLOWANCE``),
    else its family's (a BIM stage, whose pinned manifests declare none: ``mapnav_eval.scenes.bim.START_ALLOWANCE``,
    fw-59), or None. Most stages declare none, and a manifest this machine cannot read declares none here (the server
    says why it cannot open it); a declaration of another form is refused."""
    if manifest is None:
        return None
    try:
        doc = json.loads(Path(manifest).read_text())
    except (OSError, ValueError):
        return None
    allowance = doc.get("start_allowance") if isinstance(doc, dict) else None
    if allowance is None:
        from mapnav_eval.scenes import bim      # a BIM stage declares none: its family's (fw-59)
        return bim.start_allowance(doc)
    seconds = allowance.get("server_ready_s") if isinstance(allowance, dict) else None
    if (not isinstance(allowance, dict) or set(allowance) != {"server_ready_s", "source"}
            or isinstance(seconds, bool) or not isinstance(seconds, (int, float)) or not math.isfinite(seconds)
            or seconds <= 0 or not isinstance(allowance["source"], str) or not allowance["source"].strip()):
        raise Refused(f"the area manifest {manifest} declares a start allowance that is not {{server_ready_s: seconds "
                      f"above zero, source: where the number comes from}}: {allowance!r}")
    return dict(allowance)


def stage_rung_sim(spec, machine: Machine, sim: Sim) -> Sim:
    """``sim`` with a stage rung's stage as its ``--area-manifest`` (P26 part B: the rung is loaded as the run's stage,
    never as events; the server checks the manifest and the loaded identity against the rung's pin), refused while
    that stage is refused for an Isaac run (a BIM stage whose obstacle classes lack colliders, ``scenes.bim``); any
    other run's ``sim`` as it is."""
    from . import bim_rungs
    try:
        rung = bim_rungs.stage_rung(spec)
        if rung is None or sim.backend != "isaac":
            return sim
        manifest = bim_rungs.stage_manifest(rung, machine)
    except ValueError as exc:
        raise Refused(str(exc)) from None
    from mapnav_eval.scenes.bim import pinned_stage_problem, prepared_manifest_problem, run_refusal
    from .scenes_cli import scene_env
    env = scene_env(machine)
    repo = env.repo
    sid = rung.stage.scene.split(":", 1)[1] if ":" in rung.stage.scene else rung.stage.scene
    bim_rung = rung.stage.scene.startswith("bim:")
    why = (pinned_stage_problem(sid, manifest, repo) or prepared_manifest_problem(sid, manifest, env)
           if bim_rung else None) or run_refusal(manifest, repo)
    if why:
        raise Refused(f"this machine cannot run it yet:\n  - {why}")
    return sim.with_stage(manifest)


def sim_image(machine: Machine, sim: Optional[Sim] = None) -> Optional[str]:
    """The Isaac image digest a run records (row identity): its simulator's (``Sim.image_sha256``: none for the CPU
    kinematic backend), or, before the simulator is chosen, the one ``execute`` will start: the profile's
    ``sim_site``'s digest when it names a site (none when the site cannot be read: the run is refused for it), else
    the profile's own."""
    if sim is not None:
        return sim.image_sha256
    if machine.sim_site is not None:
        from mapnav_eval.remote.site import SiteError
        try:
            return machine.site().isaac_image_sha256
        except SiteError:
            return None
    return machine.isaac_image_sha256


def site_preflight(site: dict) -> List[str]:
    """What the run's remote site gets wrong in its own settings, asked of its login node before the run's folder
    exists (``mapnav_eval.remote.shim.preflight``: the site's python, its copy of the harness, its launch folder). A
    problem that shows only after the launch stays the run's FAILED, its reason in report.json."""
    from mapnav_eval.remote.shim import preflight
    from mapnav_eval.remote.site import load
    return preflight(load(site, where=f"site ({site.get('name')})"))


@dataclass
class RunSpec:
    """Everything that decides an episode (written to the run's config.json and recorded in report.json)."""
    design: str
    episode_id: str
    run_name: str
    setting: str
    purpose: str
    mode: str
    models: Dict[str, dict]
    budgets: dict = field(default_factory=dict)
    caps: dict = field(default_factory=dict)        # the benchmark caps (the table's, or the run's --caps over them)
    walk_cap_rule: Optional[str] = None             # the rule of its walk cap (WALK_CAP_RULE; None: --caps gave it)
    success_radius_m: Optional[float] = None        # the headline success radius the method is told (O33)
    options: dict = field(default_factory=dict)
    executables: Dict[str, str] = field(default_factory=dict)
    model_timeout_s: float = DEFAULT_MODEL_TIMEOUT_S
    method_wall_s: float = 0.0
    watchdog_stall_s: float = WATCHDOG_STALL_S
    start_override: Optional[str] = None
    body: str = robots.DEFAULT_RUN_BODY     # the robot body (data/robots/bodies/<body>/)
    plugins: Tuple[str, ...] = ()       # harness plug-in modules (bodies they register), loaded here and by the server
    method_plugins: Tuple[Dict[str, str], ...] = ()     # method plug-ins: {module, file, sha256} (load_method_plugins)
    repeat: int = 0                     # the repeat index (--repeat K): the record's ids.repeat; the seed is the row's
    # The harness's configuration (C9, mapnav.harness_config/1): config.resolved.json as the run writes it ({schema,
    # passed, resolved, config_sha256}); models, budgets, options, setting and model_timeout_s above are compiled from
    # it (``harness_config.call_values``). Run rules (caps, body, watchdog) stay here, never in the harness config.
    harness_config: dict = field(default_factory=dict)
    # The run's camera rig (mapnav_eval.sim.rig: the resolved mapnav.rig/1 document with its rig_sha256), a run rule
    # like the body: the simulator builds it, and every role's camera option was checked against it (make_spec).
    rig: dict = field(default_factory=dict)
    # The class-D run this run re-runs, once (``--rerun-of``, ``reruns.superseded``): {run_folder, run_id}; None for
    # every other run. Its record then carries outcome.rerun and outcome.supersedes, which pairing reads.
    rerun_of: Optional[dict] = None
    # The simulator the run asks for (``SIMS``): "kinematic" is a diagnostic run on the CPU kinematic world, its record
    # a row of its own (``KINEMATIC_ROW_LABEL``). config.json records it only when it is not "isaac", so every
    # earlier run's config.json, and its spec_sha256, is what it was.
    sim: str = "isaac"
    # The episode axes a run declares (fw-15; each recorded only when given, so earlier runs' config.json and
    # spec_sha256 are what they were): the robot the method is told it has (``--told-robot``; None: the executed body,
    # ``robots.run_robots``), the execution rung (``--execution-rung``, ``mapnav_eval.sim.execution``: its id and
    # follower) and the world rung (``--world FILE``, ``mapnav.world/1``: {file, rung, sha256}).
    told_robot: Optional[str] = None
    execution_rung: Optional[dict] = None
    world: Optional[dict] = None
    # The run's weather (``--weather NAME[,VALUE=..]``, round 3 T19: a condition of the machine's conditions catalogue,
    # ``mapnav_eval.sim.weather``): the rung's record (condition, catalogue_sha256, values, sun_intensity, robot_lamp,
    # exposure, sha256) and the rung itself (``rung``, the mapnav.weather/2 document the server composes); None (not
    # recorded) for today's light, so every earlier run's config.json and spec_sha256 are what they were.
    weather: Optional[dict] = None

    @property
    def area(self) -> str:
        return inputs_mod.parse_episode_id(self.episode_id)[0]

    @property
    def level(self) -> str:
        return inputs_mod.parse_episode_id(self.episode_id)[1]

    @property
    def split(self) -> str:
        return inputs_mod.parse_episode_id(self.episode_id)[2]


def spec_record(spec: RunSpec) -> dict:
    """The spec as config.json, report.json (``config``, hashed as ``spec_sha256``) and a dry run record it: every
    field but ``harness_config``, which has one home, config.resolved.json (``config_sha256``); ``method_plugins``
    only when the run has any."""
    out = asdict(spec)
    del out["harness_config"]
    if not spec.method_plugins:
        del out["method_plugins"]
    if spec.rerun_of is None:          # a run that re-runs nothing records what it did before re-runs existed
        del out["rerun_of"]
    if spec.sim == "isaac":            # and so does a run in Isaac Sim, before --sim existed
        del out["sim"]
    for axis in ("told_robot", "execution_rung", "world", "weather"):     # and a run that declares no episode axis
        if out[axis] is None:
            del out[axis]
    return out


def executable_versions(executables: Dict[str, str]) -> Dict[str, dict]:
    """{role: {path, argv, output, version, error}}: the version of each CLI executable the run lists (``executables``),
    asked as the gateways ask it (``mapnav_agent.gateways.client_version``: ``<path> --version`` with a CLI call's
    stripped environment, once per process); a failed probe is a null version with its error, never a refusal."""
    return {role: {"path": path, **client_version(path)} for role, path in sorted(executables.items())}


def cli_clients(design: designs.Design, resolved: Mapping, executables: Mapping[str, str]) -> Dict[str, tuple]:
    """{role: (backend, seat, client path or None)} of each CLI role on a seat that runs a CLI (a frontier role on
    MIP's mini seat, or on Jev, runs none): the CLI its seat runs (``seats.identity``'s ``client_path``: the run's CLI,
    else the one the contract names for the seat, else the seat's default), the one binary both the pin check and the
    row identity read."""
    from mapnav_agent.seats.identity import client_path, runs_cli, seat_of
    declared, named = design.contract.get("seats") or {}, design.contract.get("seat_clients") or {}
    out = {}
    for role in (r.name for r in design.roles if r.cli):
        backend = resolved[role]["backend"]
        seat = seat_of(backend, cli=True, declared=declared)
        if runs_cli(seat):
            out[role] = (backend, seat, client_path(seat, executables.get(role), named))
    return out


def check_cli_clients(machine: Machine, clients: Mapping[str, tuple], purpose: str) -> None:
    """Refuse a comparison run with a CLI role whose client nobody names (SEAT_CLIENT_UNNAMED: its row identity could
    not tell two builds apart), or whose CLI of a backend the machine profile pins (``cli_pins``) is another binary or
    version (``mapnav_agent.seats.pins.check_pins``: SEAT_PIN_DRIFT). ``clients``: ``cli_clients``. Only pinned
    backends are probed; a diagnostic run passes."""
    if purpose != "comparison":
        return
    unnamed = sorted(f"{role} (seat {seat})" for role, (_, seat, path) in clients.items() if path is None)
    if unnamed:
        raise ValueError(f"SEAT_CLIENT_UNNAMED: a comparison run's CLI is unknown for {', '.join(unnamed)}, so its "
                         "row would pool every build of that CLI; name the CLI in the machine profile (cli.<backend>), "
                         "or make the harness's contract name its seat's client (seat_clients), or run --purpose "
                         "diagnostic")
    pinned = getattr(machine, "cli_pins", None) or {}
    if not pinned:
        return
    from mapnav_agent.seats.pins import check_pins, cli_pin
    check_pins(pinned, [(backend, cli_pin(path)) for backend, _, path in clients.values() if backend in pinned],
               purpose=purpose)


SEAT_CLIENT_TOO_OLD = "SEAT_CLIENT_TOO_OLD"


# What may follow a declared model id in a run's id of the same model: a dated or suffixed variant
# ("claude-opus-5-5-20261101", "claude-opus-5-5[1m]") takes the minimum declared for its id.
MODEL_VARIANT_SEPARATORS = ("-", "[")


def declared_minimum(minimums: Mapping, model: Optional[str]) -> Optional[str]:
    """The least client version ``minimums`` ({model: version}) names for ``model``: its own id's, else the longest
    declared id that ``model`` extends by a ``MODEL_VARIANT_SEPARATORS`` suffix; None when none names it."""
    if not isinstance(model, str):
        return None
    if model in minimums:
        return minimums[model]
    ids = [m for m in minimums if isinstance(m, str) and any(model.startswith(m + sep)
                                                               for sep in MODEL_VARIANT_SEPARATORS)]
    return minimums[max(ids, key=len)] if ids else None


def client_minimums(design: designs.Design, models: Mapping, executables: Mapping[str, str]) -> List[dict]:
    """Each CLI role whose model its harness names a least client version for (the contract's
    ``seat_client_minimums``: {seat: {model: version}}): {role, seat, model, minimum, path}, ``path`` the client the
    role's seat runs (``cli_clients``: the run's CLI, else the contract's seat client, else the seat's default; None
    when nobody names one). [] for a harness that declares none."""
    declared = design.contract.get("seat_client_minimums") or {}
    if not declared:
        return []
    out = []
    for role, (_, seat, path) in sorted(cli_clients(design, models, executables).items()):
        model = (models.get(role) or {}).get("model")
        minimum = declared_minimum(declared.get(seat) or {}, model)
        if minimum is not None:
            out.append({"role": role, "seat": seat, "model": model, "minimum": minimum, "path": path})
    return out


def client_minimum_problem(row: Mapping, found: Mapping) -> Optional[str]:
    """Why the client of ``row`` (``client_minimums``) does not serve its model, from ``found`` (its version record,
    ``mapnav_agent.gateways.client_version``): no client, no version it answered, or one below the minimum
    (``mapnav_agent.config.version_parts``); None when it is at least the minimum."""
    from mapnav_agent.config import version_parts
    if row["path"] is None:
        return "no client is named for it"
    version = found.get("version")
    if version is None:
        return f"{row['path']} answered no version ({found.get('error') or 'no output'})"
    try:
        if version_parts(version) >= version_parts(row["minimum"]):
            return None
    except ValueError:
        return f"{row['path']} answered {version!r}, not a version number"
    return f"{row['path']} is version {version}"


def check_client_minimums(design: designs.Design, models: Mapping, executables: Mapping[str, str],
                          probe=client_version) -> List[dict]:
    """Refuse a run whose seat client is older than the least version its harness declares for the role's model, or
    does not say its version (SEAT_CLIENT_TOO_OLD: the version found, the minimum and the fix), before its folder
    exists; ``probe`` asks a client its version (``<path> --version``, no model reached). The API refuses such a
    client on its first call with no token produced (the first paid mip_nav trip, 10 Nov 2026), so the run would
    never reach the model. Returns each checked row with the version found (report.json ``seat_client_minimums``)."""
    rows, problems = [], []
    for row in client_minimums(design, models, executables):
        found = probe(row["path"]) if row["path"] is not None else {}
        problem = client_minimum_problem(row, found)
        rows.append({**row, "version": found.get("version"), "ok": problem is None})
        if problem:
            problems.append(f"the {row['role']} role's seat {row['seat']} runs a client too old for {row['model']}, "
                            f"which needs version {row['minimum']} or newer ({design.name}'s declared minimum): "
                            f"{problem}")
    if problems:
        roles = sorted({row["role"] for row in rows if not row["ok"]})
        raise Refused(f"{SEAT_CLIENT_TOO_OLD}: " + "; ".join(problems) + "; run scripts/setup.sh (it installs the "
                      "harness's pinned client), or hand the role a newer CLI with "
                      + " ".join(f"--executable {role}=PATH" for role in roles))
    return rows


SEAT_CLIENT_UNPINNED = "SEAT_CLIENT_UNPINNED"


def check_client_wire(design: designs.Design, models: Mapping, executables: Mapping[str, str], purpose: str,
                      probe=client_version, warn=lambda line: print(line, file=sys.stderr)) -> List[dict]:
    """Refuse a comparison run with a role on a seat whose wire its harness captured (the contract's ``seat_client_wire``:
    {seat: {version, models}}; MAINTAINING.md 9.8, 9.9) whose model is not one the wire was captured for, or whose client is
    another version (compared whole) or does not say its version (SEAT_CLIENT_UNPINNED: what was found, what the wire was
    captured on, and how to re-pin), before its folder exists: what that client adds of its own to the model's requests was
    never held to the seat's closed list. A diagnostic run is warned (``warn``) and goes ahead. ``probe`` asks a client its
    version (``<path> --version``, no model reached). Returns each checked row {role, seat, model, captured_on,
    captured_models, path, version, ok} (report.json ``seat_client_wire``)."""
    declared = design.contract.get("seat_client_wire") or {}
    if not declared:
        return []
    rows, problems = [], []
    for role, (_, seat, path) in sorted(cli_clients(design, models, executables).items()):
        if seat not in declared:
            continue
        wire = declared[seat]
        model = (models.get(role) or {}).get("model")
        found = probe(path) if path is not None else {}
        version = found.get("version")
        model_ok = model in wire["models"]
        version_ok = isinstance(version, str) and version == wire["version"]
        rows.append({"role": role, "seat": seat, "model": model, "captured_on": wire["version"],
                     "captured_models": list(wire["models"]), "path": path, "version": version, "ok": model_ok and version_ok})
        if not model_ok:
            problems.append(f"the {role} role's model {model} is not one {design.name}'s wire on {seat} was captured for "
                            f"({', '.join(wire['models'])})")
        if not version_ok:
            said = (f"is version {version}" if version is not None else
                    f"answered no version ({found.get('error') or 'no output'})" if path is not None else "is named by nobody")
            problems.append(f"the {role} role's seat {seat} runs {path or 'no client'}, which {said}; {design.name}'s wire on {seat} "
                            f"was captured on version {wire['version']}")
    if problems:
        words = (f"{SEAT_CLIENT_UNPINNED}: " + "; ".join(problems) + ": what that client adds of its own to the model's requests is "
                 "not held to the seat's closed list. Run the pinned client and a captured model (scripts/setup.sh installs the "
                 "client; drop --executable), or re-pin the wire on the new one first (MAINTAINING.md 9.9: run the seat's real-client "
                 "trips on it and update the closed list and what it was read on, in one commit), or run --purpose diagnostic")
        if purpose == "comparison":
            raise Refused(words)
        warn("warning: " + words)
    return rows


def untagged_warning(purpose: str, harness: dict) -> Optional[str]:
    """The one-line warning of a comparison run whose evaluation side carries no release tag (``harness.tag`` null:
    START_HERE.md, "Releases"); None for a diagnostic run or a tagged one. A warning, never a refusal."""
    if purpose != "comparison" or harness.get("tag"):
        return None
    return (f"warning: a comparison run on an untagged evaluation side: harness.tag is null (mapnav_eval "
            f"{harness.get('version')}, commit {harness.get('commit')}); see START_HERE.md, Releases")


def python_environment_folders() -> set:
    """The folders of the runner's own Python environment: its standard library and its site-packages."""
    import site
    import sysconfig
    paths = sysconfig.get_paths()
    return {Path(p).absolute() for p in (*site.getsitepackages(), site.getusersitepackages(), paths["stdlib"],
                                         paths["platstdlib"], paths["purelib"], paths["platlib"])}


def load_method_plugins(modules: Sequence[str]) -> Tuple[Dict[str, str], ...]:
    """Import each method plug-in into the runner's process, once, in order (``mapnav_toolkit.method_plugins``, as
    the harness command imports it), before anything checks the semantics configuration; returns ({module, file, sha256},
    ...). A module that fails to import, has no file, does not sit where its name says (``plugin_root``) or is part of
    the runner's own Python environment (its import root would put that environment on the method's PYTHONPATH)
    raises ValueError."""
    from mapnav_toolkit.method_plugins import import_plugins
    from mapnav_toolkit.refusal import Refused as PluginRefused
    names = list(dict.fromkeys(modules))
    try:
        loaded = import_plugins(names)
    except PluginRefused as exc:
        raise ValueError(f"--method-plugin {exc}") from None
    out = []
    for name, module in zip(names, loaded):
        path = getattr(module, "__file__", None)
        if not path:
            raise ValueError(f"--method-plugin {name}: a plug-in is a module with a file (its sha256 is recorded)")
        if plugin_root(name, path) in python_environment_folders():
            raise ValueError(f"--method-plugin {name}: {path} is part of the runner's Python environment; a method "
                             "plug-in comes from a folder of its own, which the method's PYTHONPATH gets")
        out.append({"module": name, "file": str(Path(path).absolute()), "sha256": file_sha256(path)})
    return tuple(out)


# A run whose words tell the model its walk limit follows the cap table's rule (a contract's ``walk_rule_options``, round 3
# T22) and whose walk cap --caps gives as a number: refused when planned (``make_spec``), the method side being unable to tell.
WALK_RULE_NEEDED = "WALK-RULE-NEEDED"


def run_caps(design: designs.Design, given, episode_id: str, world: Optional[dict] = None
             ) -> Tuple[dict, Optional[str]]:
    """(the run's benchmark caps, the rule of its walk cap): the cap table's for its episode
    (``mapnav_eval.run_config.table_caps``: ``COMPARISON_CAPS`` and the walk cap of the length frozen in the episode
    row, ``walk_cap_m``, owner decision O31; the rule ``WALK_CAP_RULE``, or with the row's drawn route R
    ``WALK_CAP_ROUTE_RULE``: ``row_walk_cap``) with the given fields over them (``--caps``),
    checked as the method checks them (``mapnav_agent.config.Caps``: each a positive number). A walk cap ``--caps``
    gives has no rule (None), so its rows never pair with the table's, even at the episode's own value. A closure
    trip's row (RQ3, ``bim_closures``) takes the table's walk cap of its run's world's own L* (``world``, the run's
    world axis: in W0 the row's own length, in its closure world that world's, as the floor's closure record pins
    them; ``bim_closures.walk_cap``, DECISIONS fw-57; a MapLadder area's ``mapladder_closures.walk_cap``, fw-62),
    never W0's in its closure world. ValueError for
    a value that is not a JSON object, an unknown cap, a bad value (a null walk cap too: the runner's caps always hold
    one), a harness whose navigate takes other caps, or, when ``--caps`` gives no walk cap, an episode its area's list
    does not hold or an area whose list cannot be read (in those words) or a row without a frozen length (refuse, do
    not guess: the length is never recomputed, R8), or a closure trip's run in neither of its two worlds or before
    their lengths are pinned."""
    if not isinstance(given, Mapping):
        raise ValueError("--caps must be a JSON object")
    unknown = sorted(set(given) - set(CAP_NAMES))
    if unknown:
        raise ValueError(f"--caps: no cap {unknown} (the caps: {list(CAP_NAMES)})")
    if design.caps != CAP_NAMES:
        raise ValueError(f"{design.name} takes the caps {list(design.caps)}, not the benchmark's {list(CAP_NAMES)}")
    if "max_walk_m" in given:                       # the run's own walk cap: no rule of the table
        if given["max_walk_m"] is None:
            raise ValueError("cap max_walk_m must be a positive number, not null")
        table, rule = {**COMPARISON_CAPS, "max_walk_m": given["max_walk_m"]}, None
    else:
        try:
            row = truth_mod.episode(episode_id)     # ValueError: an id its area's list does not hold
        except OSError as exc:
            raise ValueError(f"{episode_id}: its area's episode list cannot be read ({exc})") from None
        try:
            cap, rule = row_walk_cap(row)          # its frozen L* and, recorded, its drawn route R
            table = {**COMPARISON_CAPS, "max_walk_m": cap}
        except ValueError as exc:
            raise ValueError(f"{episode_id} has no walk cap of the cap table ({exc}); give the run's walk cap with "
                             "--caps '{\"max_walk_m\": METRES}'") from None
        if row.get("closure"):                      # a closure trip: its run's world's own L* (bim_closures, or a
            from . import bim_closures, mapladder_closures      # MapLadder area's mapladder_closures)
            ml = str(row["closure"].get("record", "")).startswith("data/mapladder/")
            closures = mapladder_closures if ml else bim_closures
            try:
                cap, cap_rule = closures.walk_cap(row, world)
            except closures.ClosuresRefused as exc:
                raise ValueError(str(exc)) from None
            table, rule = {**table, "max_walk_m": cap}, cap_rule
    caps = {name: given.get(name, table[name]) for name in CAP_NAMES}
    try:
        Caps.from_mapping(caps)
    except ContractRefused as exc:
        raise ValueError(str(exc)) from None
    return caps, rule


def success_radius(episode_id: str) -> float:
    """The headline success radius an episode's method is told (owner decision O33): its area's headline zone in the
    scorer config (``mapnav_eval.score.success_zones``, O25), the lookup the scorer and ``prepare`` make, by the area
    the episode row names. ValueError for an episode its area's list does not hold, a list that cannot be read, or an
    area with no success zones (``episode <id>: area ... has no success zones``): such a run is never started."""
    from mapnav_eval.score import SuccessZonesError, success_zones
    try:
        row = truth_mod.episode(episode_id)         # ValueError: an id its area's list does not hold
    except OSError as exc:
        raise ValueError(f"{episode_id}: its area's episode list cannot be read ({exc})") from None
    try:
        return float(success_zones(row.get("area"))["headline_m"])
    except SuccessZonesError as exc:
        raise ValueError(f"episode {episode_id}: {exc}") from None


def default_run_name(episode_id: str, repeat: int = 0) -> str:
    """A run's default name, ``<episode>-r<K>-<UTC stamp>``: every study run's (docs/RUNS.md; the ladder names its runs
    so)."""
    return f"{episode_id}-r{repeat}-{dt.datetime.now(dt.timezone.utc).strftime('%Y%m%dT%H%M%SZ')}"


def make_spec(design_name: str, episode_id: str, machine: Machine, *, run_name: Optional[str] = None,
              setting: Optional[str] = None, purpose: str = "comparison", mode: str = "full",
              models: Optional[Dict[str, dict]] = None, budgets: Optional[dict] = None, caps: Optional[dict] = None,
              options: Optional[dict] = None, executables: Optional[Dict[str, str]] = None,
              model_timeout_s: Optional[float] = None, watchdog_stall_s: float = WATCHDOG_STALL_S,
              start_override: Optional[str] = None, body: Optional[str] = None,
              plugins: Sequence[str] = (), method_plugins: Sequence[str] = (), repeat: int = 0,
              config: Optional[dict] = None, variant: Optional[dict] = None, rig: Optional[str] = None,
              rerun_of: Optional[str] = None, sim: str = "isaac", told_robot: Optional[str] = None,
              execution_rung: Optional[str] = None, world: Optional[str] = None,
              weather: Optional[str] = None) -> RunSpec:
    """Resolve a request into a RunSpec (every default made explicit); any bad value raises Refused. A comparison run
    names the model of every CLI role (``--model ROLE=MODEL``): the framework's default frontier model
    (``mapnav_agent.gateways.DEFAULT_FRONTIER_MODEL``) fills in only for a diagnostic run; a decision role keeps its
    harness's default either way. ``caps``: the fields of the benchmark caps the run changes (``run_caps``; none: the
    cap table's for the episode, its walk cap from the row's frozen length; the method is never told the walk cap,
    ``method_caps``); the success radius the method is told is its area's headline zone (``success_radius``, owner
    decision O33). ``repeat``: the repeat index K (a whole number from 0), the record's ``ids.repeat`` and part of the
    default run name (``<episode>-r<K>-<UTC stamp>``); every repeat resets the simulator with the episode row's same
    seed, so the simulator's noise is the same and repeats measure the method's own variation. ``plugins``:
    harness plug-in modules, imported before the body is resolved (importable here and by the server: PYTHONPATH).
    ``method_plugins``: method plug-in modules, imported here before the inputs are built or checked
    (``load_method_plugins``). ``config`` (a full ``mapnav.harness_config/1``) and ``variant`` (a variant file) go
    under the flags (C9: defaults, config, variant, flags); the run's harness config is resolved from all of them and
    its models, budgets, options, setting and model timeout are the ones the command gets (``harness_config``).
    ``rig``: the camera rig (a shipped rig's name or a rig file's path, ``mapnav_eval.sim.rig.load``; None: the
    body's, ``robots.body_rig``: the point's centre rig, the default rig for a body with none); any declared rig in any
    run, a comparison included (owner request 2026-10-22). Each role's camera option must be served by it
    (``mapnav_agent.config.camera_problems``: an id the rig
    lacks, a role that needs four directions and does not get them), and so must the data types the harness reads
    (``read_problems``, fw-16: a method channel of each camera it is shown): refused here, before the run folder exists.
    ``rerun_of``: the folder of the class-D run this run re-runs, once (``reruns.superseded``: refused here unless it is
    a finalized, class-D run of the same harness, episode, setting and repeat, under this run's cap table, that is not
    a re-run and was not re-run already; a placement run re-runs nothing); its row identity is checked before the run
    folder exists (``check_rerun``). ``told_robot``, ``execution_rung`` and ``world``: the episode axes
    (``episode_axes``); ``body`` None is the execution rung's body, else ``robots.DEFAULT_RUN_BODY``. ``weather``:
    ``NAME[,elevation=..,azimuth=..,strength=..,sky=ID,lamp=on|off,exposure=comparable]`` (``run_weather``), a
    condition with its values, each not given its catalogue default (an experiment file's runs give every value,
    drawn), and the run's lamp and exposure choices; a comparison run's catalogue must be one the repository pins."""
    from mapnav_eval import extensions
    from mapnav_eval.sim import plugins as harness_plugins
    from mapnav_eval.sim import rig as rig_mod
    try:
        try:
            harness_plugins.load(plugins)
        except harness_plugins.PluginError as exc:
            raise ValueError(f"--plugin {exc}") from None
        extensions.refuse_unused(extensions.groups())   # a refused plug-in (a duplicate, an unused kind) refuses it
        loaded = load_method_plugins(method_plugins)
        design = designs.get(design_name)
        inputs_mod.parse_episode_id(episode_id)
        given_setting, setting = setting, setting or design.settings[0]
        if setting not in design.settings:
            raise ValueError(f"{design.name} runs in setting {list(design.settings)}, not {setting!r}")
        if purpose not in PURPOSES:
            raise ValueError(f"purpose must be one of {PURPOSES}")
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
            raise ValueError(f"--repeat must be a whole number from 0, not {repeat!r}")
        if start_override and setting != "U":
            raise ValueError("a start override changes the start, so the K start pose would no longer belong to it")
        if oracle_rows.is_oracle_setting(setting):
            oracle_rows.check_contract(setting, design.oracle_channels_of(setting))
        design.map_free                         # a map_free declaration its roles or inputs contradict is refused
        design.localization_free                # so is a localization_free one its roles or tools contradict
        design.map_free_option                  # and so is a map_free_option a run without the map would contradict
        design.blank_map_option                 # and a blank_map_option its contract contradicts
        if sim not in SIMS:
            raise ValueError(f"SIM_UNKNOWN: --sim {sim!r} is not a simulator of the runner; give one of {list(SIMS)}")
        if sim == "kinematic" and purpose != "diagnostic":
            raise ValueError("SIM_NOT_COMPARABLE: a run on the CPU kinematic world is a diagnostic run, its record "
                             f"labelled {KINEMATIC_ROW_LABEL!r} and never compared; add --purpose diagnostic, or run "
                             "it in Isaac Sim (--sim isaac)")
        body, axes = episode_axes(body, purpose, sim, told_robot=told_robot, execution_rung=execution_rung,
                                  world=world)
        if weather is not None:
            axes["weather"] = run_weather(weather, machine, sim, purpose)
        robots.run_body(body, sim)              # a body of this repository that the harness runs on that simulator
        robots.run_robots(told_robot, body)     # the told robot: ROBOT-UNKNOWN (after the body's own refusal)
        design.models(models)                         # the flags' roles, refused in the runner's own words
        capped = sorted(set(budgets or {}) & set(CAP_NAMES))      # before the budgets: a cap has one home, the caps
        if capped:
            raise ValueError(f"--budgets {capped}: a benchmark cap; give it with --caps")
        if isinstance(budgets, Mapping) and not set(budgets) - set(design.budget_defaults()):
            budgets = hc.passed_budgets({"flags": {"budgets": budgets}}, design.budget_defaults())   # 500.0 -> 500
        design.check_budgets({} if budgets is None else budgets)
        caps, walk_cap_rule = run_caps(design, {} if caps is None else caps, episode_id, axes.get("world"))
        radius = success_radius(episode_id)
        sound(truth_mod.episode(episode_id))   # read by success_radius: a trip marked not sound is never run
        contract, budget_defaults = design.contract, design.budget_defaults()
        flags = hc.flags_overlay(contract, setting=given_setting, models=models, budgets=budgets,
                                 options=options or None, model_timeout_s=model_timeout_s)
        resolved_config, passed = hc.resolve(contract, budget_defaults, config=config, variant=variant, flags=flags)
        values = hc.call_values(contract, resolved_config, passed, budgets=budget_defaults,
                                model_timeout_s=DEFAULT_MODEL_TIMEOUT_S if model_timeout_s is None
                                else model_timeout_s)
        resolved, setting = values["models"], values["setting"]
        if start_override and setting != "U":         # a config or variant may set the setting too
            raise ValueError("a start override changes the start, so the K start pose would no longer belong to it")
        named = {name for source in (models or {}, (config or {}).get("roles") or {}, (variant or {}).get("roles") or {})
                 for name, chosen in source.items() if isinstance(chosen, Mapping) and chosen.get("model")}
        unnamed = [r.name for r in design.roles if r.cli and r.name not in named]
        if purpose == "comparison" and unnamed:     # the default frontier model is a diagnostic run's convenience
            flags = " ".join(f"--model {name}={resolved[name]['model']}" for name in unnamed)
            raise ValueError(f"a comparison run names every frontier model: add {flags} (or run --purpose diagnostic)")
        budgets = design.check_budgets(values["budgets"])
        cli_roles = [r.name for r in design.roles if r.cli]
        if executables is None:                       # each backend's CLI from the machine profile ("" = on PATH)
            executables = {r: machine.executable(resolved[r]["backend"]) for r in cli_roles}
        unknown = set(executables) - set(cli_roles)
        if unknown:
            raise ValueError(f"executables for {sorted(unknown)}: only CLI models take one")
        check_cli_clients(machine, cli_clients(design, resolved, executables), purpose)
        given_options = {**((config or {}).get("options") or {}), **((variant or {}).get("options") or {}),
                         **(options or {})}
        options = design.resolve_options(given_options)        # the harness's own check of the combination
        # (the working map's gate, mip_nav's map_text list values, is asked by the harness's own check above, not here)
        if options != resolved_config["options"]:
            raise ValueError(f"{design.name} resolved its options to {options}, not the config's "
                             f"{resolved_config['options']}")
        told_rule = design.walk_rule_in(options)  # round 3 T22: words that tell the walk cap's rule need a cap set by it
        if told_rule and walk_cap_rule is None:
            raise ValueError(f"{WALK_RULE_NEEDED}: {', '.join(told_rule)} tells the model that its walk limit grows with the "
                             "true length of the shortest route (the cap table's rule), and this run's walk cap is a "
                             "number --caps gives, with no rule; drop max_walk_m from --caps, or run without "
                             f"{', '.join(told_rule)}")
        if design.reads_card(options):             # the told robot's card: ROBOT-NO-CARD before any folder
            robots.told_card(body, told_robot)
        elif told_robot not in (None, body):
            raise ValueError(f"TOLD-ROBOT-UNREAD: --told-robot {told_robot} tells {design.name}'s model nothing in a "
                             f"run with these options (it reads no robot card), so the row would differ from the "
                             f"{body} row by its name only; drop --told-robot (or choose options that tell the card)")
        if oracle_rows.is_oracle_setting(setting) and design.map_free_in(options):    # MAP_INPUTS: before any folder
            raise ValueError(f"{design.name} in setting {setting} is told truth about the map, and this run reads no map "
                             f"({design.map_free_words(options)}): a run without the map takes no oracle input")
        method_wall_s = design.method_wall_s(caps)
        run_rig = rig_mod.load(robots.body_rig(body) if rig is None else rig)    # RigError (a ValueError): a bad rig
        cameras = camera_problems(design.options, options, run_rig.summary())
        cameras = cameras or read_problems(design.reads_in(options), design.options, options, run_rig.channel_summary())
        if cameras:
            raise ValueError(f"the rig {run_rig.name!r} cannot serve {design.name}: " + "; ".join(cameras))
        rerun = None
        if rerun_of is not None:
            if mode == "placement":
                raise ValueError(f"{reruns.FLAG}: a placement run scores no episode, so it re-runs none")
            experiments = getattr(machine, "experiments", None)
            rerun = reruns.superseded(rerun_of, harness=design.name, episode_id=episode_id, setting=setting,
                                      repeat=repeat, cap_table=cap_table(caps, walk_cap_rule),
                                      runs=() if experiments is None else (Path(experiments) / "runs" / design.name,))
    except ValueError as exc:
        raise Refused(str(exc)) from exc
    return RunSpec(design=design.name, episode_id=episode_id, run_name=run_name or default_run_name(episode_id, repeat),
                   setting=setting, purpose=purpose, mode=mode, models=resolved, budgets=budgets, caps=caps,
                   walk_cap_rule=walk_cap_rule, success_radius_m=radius, options=options,
                   executables={k: v for k, v in executables.items() if v},
                   model_timeout_s=float(values["model_timeout_s"]),
                   method_wall_s=method_wall_s, watchdog_stall_s=float(watchdog_stall_s),
                   start_override=start_override, body=body, plugins=tuple(plugins), method_plugins=loaded,
                   repeat=repeat, harness_config=hc.resolved_file(resolved_config, passed), rig=run_rig.as_dict(),
                   rerun_of=rerun, sim=sim, **axes)


def episode_axes(body: Optional[str], purpose: str, sim: str, *, told_robot: Optional[str] = None,
                 execution_rung: Optional[str] = None, world: Optional[str] = None) -> Tuple[str, dict]:
    """(the run's body, its RunSpec axis fields) from the run's axis flags, refused (ValueError) before anything
    starts: an unknown robot, rung or world file; ``--body`` other than the execution rung's body; a rung that is not
    a comparison rung in a comparison run; a rung or a world above W0 that needs a flag the backend lacks on that body
    (``mapnav_eval.sim.backends``). The told robot is checked by ``make_spec`` after the body (``robots.run_robots``)."""
    from mapnav_eval.sim import backends, execution
    from mapnav_eval.sim import world as world_mod
    rung = None if execution_rung is None else execution.get(execution_rung)      # SIM-EXECUTION-RUNG
    if rung is not None and body not in (None, rung.body):
        raise ValueError(f"EXECUTION_RUNG_BODY: --execution-rung {rung.id} runs the {rung.body} body, and --body "
                         f"names {body}; drop --body (the rung names its body)")
    body = body or (rung.body if rung is not None else robots.DEFAULT_RUN_BODY)
    backend = backends.get(sim)
    if rung is not None:
        if purpose == "comparison" and not rung.comparison:
            raise ValueError(f"EXECUTION_RUNG_DIAGNOSTIC: execution rung {rung.id} ({rung.name}) is diagnostic only "
                             "(its follower is not the comparison executor); add --purpose diagnostic")
        backend.require(rung.needs(), why=f"execution rung {rung.id}", body=body)
    world_field = None
    if world is not None:
        loaded = world_mod.load(world)                              # SIM-WORLD-*: a file that is not a rung
        for needs, why in world_mod.capability_needs(loaded):       # what the server asks too: its stage (P26 part
            backend.require(needs, why=why, body=body)              # B), its layers and events, its doors
        world_field = {"file": str(Path(world).resolve()), "rung": loaded.rung, "sha256": loaded.sha256}
    return body, {"told_robot": told_robot, "world": world_field,
                  "execution_rung": None if rung is None else {"id": rung.id, "follower": rung.follower}}


def run_weather(text: str, machine: Machine, sim: str, purpose: Optional[str] = None) -> dict:
    """A run's ``--weather`` (``mapnav_eval.sim.weather.parse_choice``) as RunSpec's ``weather``: a rung of the weather
    axis (``experiment_axes.weather_rung``: refused WEATHER_UNAVAILABLE in its words when this machine has no
    catalogue, or one without the condition), its values and choices checked against the catalogue (each value not
    given its default), in Isaac only (a CPU kinematic world has no stage to light). A ``comparison`` run's catalogue
    must be one the repository pins (``experiment_axes.unpinned_catalogue``: WEATHER_UNPINNED); a diagnostic run and
    the probe (``purpose`` None) take any catalogue of the schema. ValueError for one it refuses."""
    from mapnav_eval.sim import weather as weather_mod
    from . import experiment_axes
    if sim != "isaac":
        raise ValueError(f"WEATHER_NO_STAGE: --weather {text}: a weather condition is composed on an Isaac stage, and "
                         f"a --sim {sim} run has none; drop --weather")
    name, given = weather_mod.parse_choice(text)
    if name == experiment_axes.WEATHER_DEFAULT:
        raise ValueError(f"--weather {text}: {name} is today's light, which a run gets without --weather; drop it")
    rung = experiment_axes.weather_rung(name, machine)
    if rung.unavailable:
        raise ValueError(f"WEATHER_UNAVAILABLE: --weather {name} ({rung.label}) cannot run here: {rung.unavailable}")
    catalogue = experiment_axes.conditions_catalogue(machine)
    if purpose == "comparison":
        why = experiment_axes.unpinned_catalogue(catalogue)
        if why:
            raise ValueError(f"WEATHER_UNPINNED: --weather {name}: {why}; run it --purpose diagnostic, or install a "
                             "pinned release")
    made = weather_mod.make_rung(catalogue, name, given)
    return {**made.record(), "rung": made.document}


def axis_server_args(spec: RunSpec) -> Tuple[str, ...]:
    """The simulator server's arguments for the run's execution and world rungs (the body's come from ``run_body``):
    ``--follower`` for a rung with a follower other than the harness executor, ``--world FILE`` for a world rung."""
    from mapnav_eval.sim.followers import DEFAULT_FOLLOWER
    follower = (spec.execution_rung or {}).get("follower", DEFAULT_FOLLOWER)
    return ((() if follower == DEFAULT_FOLLOWER else ("--follower", follower))
            + (() if spec.world is None else ("--world", spec.world["file"])))


def read_config_file(path: Optional[str], flag: str) -> Optional[dict]:
    """A ``--config`` or ``--variant`` file's JSON object (None without the flag); Refused for a file that is not one.
    A ``--config`` file may be a run's config.resolved.json: its resolved config is replayed
    (``harness_config.config_from_file``)."""
    if path is None:
        return None
    try:
        doc = hc.read_json_file(path, flag)
        return hc.config_from_file(doc, f"{flag} {path}") if flag == "--config" else doc
    except ValueError as exc:
        raise Refused(str(exc)) from exc


def write_resolved_config(spec: RunSpec, trial: Path) -> str:
    """config.resolved.json in the run folder (C9); returns its config_sha256."""
    (trial / hc.RESOLVED_FILE).write_text(json.dumps(spec.harness_config, indent=2, sort_keys=True) + "\n")
    return spec.harness_config["config_sha256"]


# ----- pieces -------------------------------------------------------------------------------------------------------
def episode_row(spec: RunSpec) -> dict:
    rows = [r for r in truth_mod.episode_rows(spec.area, spec.split) if r["episode_id"] == spec.episode_id]
    if len(rows) != 1:
        raise Refused(f"episode {spec.episode_id} is not in the {spec.split} list of area {spec.area}")
    row = rows[0]
    if row.get("map_level") != spec.level:
        raise Refused(f"episode {spec.episode_id}: its row's map_level is {row.get('map_level')}")
    return sound(row)


def sound(row: dict) -> dict:
    """The row, unless its area's manifest marks its trip not sound for use (``areas.NOT_SOUND_KEY``: its rows carry
    ``not_sound``, {why, decision}; clean round W2): such a trip is kept as drawn and no run takes it until it is
    repaired, so it is refused when the run is resolved and again when it starts."""
    mark = row.get("not_sound")
    if mark:
        raise Refused(f"episode {row['episode_id']} is not sound for use: {mark.get('why')} ({mark.get('decision')}); "
                      "its area's manifest marks it (not_sound) until it is repaired")
    return row


def start_of(spec: RunSpec, row: dict):
    """(start, its source): the row's start, or an evaluation-side override that keeps the heading (setting U)."""
    if not spec.start_override:
        return {k: row["start"].get(k) for k in ("x", "y", "yaw_deg", "z")}, {"kind": "the episode row start"}
    path = Path(spec.start_override)
    if not path.is_file():
        raise Refused(f"--start-override {path} is not a file")
    try:
        override = json.loads(path.read_text())
        float(override["start"]["yaw_deg"])
    except (ValueError, KeyError, TypeError) as exc:
        raise Refused(f"--start-override {path} is not a start override ({type(exc).__name__}: {exc})") from exc
    if override.get("original_episode_id") != row["episode_id"]:
        raise Refused(f"{path} overrides {override.get('original_episode_id')}, not {row['episode_id']}")
    if abs(override["start"]["yaw_deg"] - row["start"]["yaw_deg"]) >= 1e-9:
        raise Refused(f"{path}: a start override keeps the episode's heading")
    return ({k: override["start"].get(k) for k in ("x", "y", "yaw_deg", "z")},
            {"kind": "evaluation-side changed-start override", "file": str(path), "sha256": file_sha256(path)})


def oracle_channels(spec: RunSpec) -> tuple:
    """The run's oracle channels: none in setting U, the start pose in K, a labelled oracle row's own (its harness's
    channels for that row: ``Design.oracle_channels_of``)."""
    if spec.setting == "K":
        return ("start_pose",)
    return designs.get(spec.design).oracle_channels_of(spec.setting) if oracle_rows.is_oracle_setting(spec.setting) \
        else ()


def k_start_drawing(spec: RunSpec):
    """The level's drawing setting K's start is told in (``truth.drawing``; W1b), None on a level without one; a drawing
    that cannot be read is refused before the run."""
    try:
        return truth_mod.drawing(spec.area, spec.level)
    except (OSError, ValueError, KeyError) as exc:
        raise Refused(f"episode {spec.episode_id}: its level's drawing cannot be read: {exc}") from None


def oracle_told(spec: RunSpec, row: dict, start: dict, parse) -> Optional[dict]:
    """What a labelled oracle row's relay tells beyond the simulator's truth, worked out before any folder (O105
    [DRAFT]): setting K's pinned start pose for a row whose channels hold ``start_pose`` (``gate.k_start_pose_map``,
    checked against the start used: the very pose a run in K is shown), and the told route for one whose channels hold
    ``route`` (``told_route``, on the level's drawn graph and ``parse``, the reading the run reads), refused unless its
    text is the one the owner approved for the episode (O27). None for any other run."""
    channels = oracle_channels(spec) if oracle_rows.is_oracle_setting(spec.setting) else ()
    out = {}
    told_start = None
    if "start_pose" in channels or "route" in channels:     # one told start for both (W1b: the one told pose)
        try:
            drawing = (k_start_drawing(spec) if oracle_rows.pose_frame(channels) == "drawing"
                       and gates.K_START_IN_DRAWING else None)
            told_start = gates.k_start_pose_map(row, start, drawing)
        except ValueError as exc:
            raise Refused(f"episode {spec.episode_id}: its row's start pose cannot be told: {exc}") from None
    if "start_pose" in channels:
        out["start_pose_map"] = told_start
    if "route" in channels:
        from . import told_route
        reader = designs.get(spec.design).eval_reader_in(spec.options)   # W7: the run's reader's parse and record
        files = {**truth_mod.level_files(spec.area, spec.level, reader=reader), "parse": parse}
        try:
            route = told_route.told_route_of(row, files, told_start)
        except told_route.ToldRouteError as exc:
            raise Refused(f"episode {spec.episode_id}: {exc}") from None
        problem = told_route.approved_problem(spec.episode_id, route)
        if problem:
            raise Refused(problem)
        out["route"] = route
        out["route_start"] = told_start
    return out or None


def start_picture_ready(spec: RunSpec, design, level: dict, start_pose_map: Optional[dict],
                        told: Optional[dict]) -> tuple:
    """(record, need) of the map picture a run told its start sends, before any folder (``start_picture.checked``):
    setting K's start pose (``start_pose_map``) or the one a labelled row tells (``told["start_pose_map"]``), drawn on
    the level's map as the harness draws it, refused unless the start arrow is there and the picture is the one the
    owner approved. A full run is refused (``Refused``); a dry run gets (None, the reason), a reason a full run would
    need. (None, None) for a run told no start, a placement run (it sends nothing) or a map-free run (no map)."""
    pose = start_pose_map or (told or {}).get("start_pose_map")
    if pose is None or spec.mode == "placement" or design.map_free_in(spec.options):
        return None, None
    from . import start_picture
    try:
        return start_picture.checked(spec.episode_id, spec.split, level["map"], pose,
                                     blank=design.blank_map_in(spec.options)), None
    except start_picture.StartPictureError as exc:
        if spec.mode != "dry-run":
            raise Refused(f"episode {spec.episode_id}: {exc}") from None
        return None, f"its start picture: {exc}"


def method_seed(row: dict, repeat: int = 0) -> int:
    """The seed a harness taking the seed input gets (its own random choices). Repeat k (0 too): the first 8 hex digits
    of sha256(f"{seed}:{k}") as an int, from the episode row's public seed, so each repeat of a seeded method draws its
    own choices and the same repeat always draws the same ones. Never the row's seed itself: the simulator is reset
    with that one and its odometry noise is drawn from it (``NoisyOdometry``), and a method handed it could replay the
    noise from the parameters ``info`` tells it."""
    seed = int(row["public"]["seed"])
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ValueError(f"the repeat must be a whole number from 0, not {repeat!r}")
    return int(hashlib.sha256(f"{seed}:{repeat}".encode()).hexdigest()[:8], 16)


def public_episode(row: dict, repeat: int = 0) -> dict:
    """The run's public episode identity a harness taking the episode input gets (O109): {episode_id: the episode row's
    ``public.episode_id``, repeat: the run's repeat index}. Nothing else of the row: never the simulator's seed."""
    if isinstance(repeat, bool) or not isinstance(repeat, int) or repeat < 0:
        raise ValueError(f"the repeat must be a whole number from 0, not {repeat!r}")
    episode_id = (row.get("public") or {}).get("episode_id")
    if not isinstance(episode_id, str) or not episode_id:
        raise ValueError("the episode row has no public episode_id")
    return {"episode_id": episode_id, "repeat": repeat}


ROW_LABELS = {"blank_map_option": "blank map", "map_free_option": "map withheld"}
SILENT_MAP_ROW_LABEL = "silent map"     # a run on a silent level (L0s<k>: M0 with a closure's stretch marked, fw-64)
# a run on a redesigned level (L3A: M3 redrawn by redesign_a/1, O114) is labelled by its rule:
# mapladder_redesign.ROW_LABELS


def option_row_labels(design, options: Optional[Mapping]) -> list:
    """The parts of a run's row label its harness options give (``row_label``'s, the one rule; an experiment file's
    ``axes.options`` admits an option value only when it gives one): "blank map" for the harness's
    ``blank_map_option``, else "map withheld" for its ``map_free_option``, then "ablation <name>=<value>" for each
    value its contract declares an ablation (``Design.ablations_in``), in that order."""
    parts = []
    if design.blank_map_in(options):
        parts.append(ROW_LABELS["blank_map_option"])
    elif design.map_free_option is not None and design.map_free_in(options):
        parts.append(ROW_LABELS["map_free_option"])
    return parts + [f"ablation {chosen}" for chosen in design.ablations_in(options)]


def row_label(spec: RunSpec) -> Optional[str]:
    """The run's row label (its record's ``ids.row_label``): a run that chooses its harness's ``blank_map_option``
    (the white map in place of the map, owner decision O40) or ``map_free_option`` (no map) is a row of its own beside
    the harness's map runs (``ROW_LABELS``), so that it never mixes into the map runs' row of its level, which
    ``mapnav_eval.score.check_record_row`` refuses; None for a map run. So is a run whose options make it an
    ablation (``Design.ablations_in``: "ablation cell=map2world_routes", fw-22), a run on a silent level (``L0s<k>``:
    ``SILENT_MAP_ROW_LABEL``, never pooled with M0's runs, fw-64), a run on a redesigned level (``L3A``: its rule's
    label, ``mapladder_redesign.ROW_LABELS``, never pooled with M3's runs, O114), a run on the CPU kinematic world (``--sim
    kinematic``: ``KINEMATIC_ROW_LABEL``) and a run under a weather condition (``weather_row_part``), each after any
    other label."""
    from .bim_silent import is_silent
    from .mapladder_redesign import REDESIGNS, ROW_LABELS, is_redesign
    parts = option_row_labels(designs.get(spec.design), spec.options)
    if is_silent(spec.level):
        parts.append(SILENT_MAP_ROW_LABEL)
    if is_redesign(spec.level):
        parts.append(ROW_LABELS[REDESIGNS[spec.level]["rule"]])
    if spec.sim == "kinematic":
        parts.append(KINEMATIC_ROW_LABEL)
    if spec.weather is not None:
        parts.append(weather_row_part(spec.weather))
    return ", ".join(parts) or None


def weather_row_part(weather: Mapping) -> str:
    """The row label part of a run under a weather rung (RunSpec's ``weather``, ``mapnav_eval.sim.weather.
    row_part_of``): "weather <condition>@<the first 8 hex digits of its catalogue's sha256>" (and " lamp on" for a lamp
    the run chose on where it is optional, " exposure comparable" for the comparable exposure), so runs of another
    condition, of the same name from another catalogue, or with another lamp or exposure are another row; runs of one
    condition with other drawn values are one row (the randomization)."""
    from mapnav_eval.sim.weather import row_part_of
    return row_part_of(weather)


def run_config(spec: RunSpec, frame: Path):
    from mapnav_eval.run_config import RunConfig
    from mapnav_eval.provenance import area_rule_identity
    return RunConfig(method=spec.design, setting=spec.setting, oracle_channels=oracle_channels(spec),
                     row_label=row_label(spec), memory_mode="frozen", rig=spec.rig or None,
                     purpose=spec.purpose, split=spec.split, episode_isolation="process",
                     area_rule_sha256=area_rule_identity(str(frame))["area_rule_sha256"], **spec.caps,
                     walk_cap_rule=spec.walk_cap_rule, success_radius_m=spec.success_radius_m)


def run_providers(spec: RunSpec) -> list:
    """The providers the run's models call (``mapnav_agent.config.providers_used``) and its options call
    (``designs.Design.providers_in``: a tool that asks a decision model, owner decision O85), each once."""
    design = designs.get(spec.design)
    return list(dict.fromkeys([*providers_used(design.roles, spec.models), *design.providers_in(spec.options)]))


def read_decision_keys(machine: Machine, providers: Sequence[str]) -> Dict[str, str]:
    """{the provider's key variable: its key} for each of ``providers``, read from the machine profile's
    ``decision_keys`` file of that provider (and no other); Refused for a provider without a key file or with an empty
    one (OSError for a file that cannot be read)."""
    out = {}
    for name in providers:
        path = machine.decision_keys.get(name)
        if path is None:
            raise Refused(f"the machine profile ({machine.profile or default_profile()}) names no key file for {name} "
                          f"(decision_keys.{name})")
        key = path.read_text().strip()
        if not key:
            raise Refused(f"the {name} key file {path} is empty")
        out[PROVIDERS[name].key_env] = key
    return out


def method_identity(design: designs.Design) -> dict:
    """The commit of this repository, the local changes under the method's code and the code's content hash
    (``code_sha256``: ``mapnav_eval.hashing.code_sha256`` of the folders as they are, local changes included, their
    data folders left out; the run's condition, owner decision O59)."""
    from mapnav_eval.hashing import code_sha256
    dirs = [str(Path(p).relative_to(REPO)) for p in design.python_path() + [str(EVAL_SRC)]]
    git = lambda *a: subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True).stdout  # noqa: E731
    return {"design": design.name, "repo": str(REPO), "commit": git("rev-parse", "HEAD").strip() or None,
            "code": dirs, "dirty_files": len(git("status", "--porcelain", "--", *dirs).splitlines()),
            "code_sha256": code_sha256(REPO, dirs)}


def skills_record(design: designs.Design) -> dict:
    """report.json's ``skills``: the bundle hash of the skills the harness declares (its contract's
    ``skill_bundle_sha256``, computed in its own process; null for one that renders none)."""
    return {"bundle_sha256": design.contract.get("skill_bundle_sha256")}


WORKTREE_LISTED = 10     # changed files a report and a refusal name


def worktree_state(repo: Path = REPO) -> dict:
    """The checkout's state for a sealed run: {"clean": True | False | None, "changed": the first WORKTREE_LISTED lines
    of ``git status --porcelain`` (changed, staged and untracked files; ignored ones are not listed), "n_changed",
    "error"}; ``clean`` None when git cannot tell (not a checkout, no git), which a comparison run treats as dirty.
    A tracked file that the status does not watch (``trip_set.hidden_files``: skip-worktree, assume-unchanged) is
    listed as ``HH <path>``, changed on disk or not: with one, an empty status says nothing of the files."""
    try:
        run = subprocess.run(["git", "-C", str(repo), "status", "--porcelain", "--untracked-files=normal"],
                             capture_output=True, text=True, timeout=60, env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"})
    except (OSError, subprocess.SubprocessError) as exc:
        return {"clean": None, "changed": [], "n_changed": None, "error": f"{type(exc).__name__}: {exc}"}
    if run.returncode != 0:
        return {"clean": None, "changed": [], "n_changed": None,
                "error": (run.stderr.strip().splitlines() or [f"git exited {run.returncode}"])[0]}
    lines = [line for line in run.stdout.splitlines() if line.strip()]
    try:
        lines += [f"HH {path}" for path in trip_set.hidden_files(repo)]
    except ValueError as exc:
        return {"clean": None, "changed": [], "n_changed": None, "error": str(exc)}
    return {"clean": not lines, "changed": lines[:WORKTREE_LISTED], "n_changed": len(lines), "error": None}


def worktree_problem(state: dict) -> Optional[str]:
    """None for a clean checkout; else one line saying why it is not sealed."""
    if state.get("clean"):
        return None
    if state.get("clean") is None:
        return f"git cannot tell whether the checkout is clean ({state.get('error')})"
    first = ", ".join(line[3:] for line in state["changed"][:3]) + (", ..." if state["n_changed"] > 3 else "")
    hidden = sum(1 for line in state["changed"] if line.startswith("HH "))
    unseen = f"; {hidden} of those listed are tracked files git's status does not watch (HH)" if hidden else ""
    return f"the checkout has {state['n_changed']} changed or untracked file(s) ({first}){unseen}"


# What the method's Python prints: the perception families installed where the method runs.
_METHOD_PERCEPTION = ("import json, sys; from mapnav_eval.extensions import describe; "
                      "json.dump(describe(kinds=('perception',)), sys.stdout)")


def method_perception(machine: Machine, design: designs.Design) -> dict:
    """The ``map2world.perception`` group as the method's process reads it (``mapnav_eval.extensions.describe``): the
    perception families are loaded there, under ``machine.method_python`` and the method's PYTHONPATH (``method_path``,
    with the eval client), which may be another environment than the runner's. The runner's own Python reads it
    in-process; another one is asked in a process of its own, and a failure refuses the run (its identity would name
    the runner's families, not the method's). That process gets the client staged into a temporary folder: every mode
    asks (a dry run too), and only ``execute`` writes the run's cached client (``eval_client``)."""
    from mapnav_eval import extensions
    from mapnav_eval.layers import stage_client
    python = str(machine.method_python)
    if Path(python).absolute() == Path(sys.executable).absolute():
        return extensions.describe(kinds=("perception",))
    try:
        with tempfile.TemporaryDirectory(prefix="mapnav-eval-client-") as tmp:
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONDONTWRITEBYTECODE": "1",
                   "PYTHONPATH": os.pathsep.join(method_path(design, stage_client(Path(tmp) / "client")))}
            # in an empty working folder, as the method starts in its empty method/ (its own src/ is on the path)
            (Path(tmp) / "cwd").mkdir()
            proc = subprocess.run([python, "-B", "-c", _METHOD_PERCEPTION], capture_output=True, text=True, env=env,
                                  cwd=str(Path(tmp) / "cwd"), timeout=designs.DESIGN_COMMAND_TIMEOUT_S)
        if proc.returncode != 0:
            raise ValueError(f"exit status {proc.returncode}: {proc.stderr.strip()[-400:]}")
        found = json.loads(proc.stdout)
        if not isinstance(found, dict) or set(found) != {extensions.group_of("perception")}:
            raise ValueError(f"not a perception group: {proc.stdout.strip()[:200]}")
    except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
        raise Refused(f"the method's Python ({python}) cannot list its installed perception families, which enter "
                      f"the row identity: {exc}; fix: install mapnav_eval's dependencies there, or set the machine "
                      "profile's method_python to a Python that can") from None
    return found


def _plugin_groups(ready: dict) -> dict:
    """report.json ``plugin_groups``: every group on the runner's path, the perception group as the method's process
    reads it (``ready["perception_plugins"]``, ``method_perception``)."""
    from mapnav_eval import extensions
    described = extensions.describe()
    if "perception_plugins" in ready:
        described.update(ready["perception_plugins"])
    return described


def planned_identity(spec: RunSpec, ready: dict, machine: Machine) -> dict:
    """The row identity the run will record (report.json ``row_identity``, ``mapnav_eval.score.run_identity``), from
    the same fields ``run`` gives it, before anything starts: the harness config, the inputs' semantics with the
    method plug-ins and the perception families installed where the method runs, the skill library, the camera rig,
    the Isaac image, the machine's sandbox level, the harness version, the episode axes (``axes_record``: the told
    and executed robots, the world, the told card), the seats, the map reader, the door policy and the planned reading
    (``planned_parse_record``)."""
    from mapnav_eval import extensions
    from mapnav_eval.score import run_identity
    return run_identity({"config_sha256": spec.harness_config.get("config_sha256"),
                         "config": spec_record(spec),
                         "inputs": {"semantics": ready["inputs"].record["sources"].get("semantics")},
                         "plugin_groups": (ready["perception_plugins"] if "perception_plugins" in ready
                                           else extensions.describe(kinds=("perception",))),
                         "skills": skills_record(ready["design"]), "rig_sha256": spec.rig.get("rig_sha256"),
                         "isaac_image_sha256": ready.get("isaac_image_sha256"),
                         "sandbox": {"level": machine.sandbox.level},
                         "harness_version": ready["design"].contract.get("harness_version"),
                         **axes_record(spec, ready["design"]), **seats_record(spec, ready["design"]),
                         **map_reader_record(spec, ready["design"]), **door_policy_record(spec, ready["row"]),
                         **planned_parse_record(ready)})


DOORS_NOT_OFFERED = "doors_not_offered"
DOORS_FIXED_REASON = "the world fixes every door on the route"     # ``door_check``'s reason


def run_world(spec):
    """The run's world rung (``mapnav_eval.sim.world.WorldRung``) when it names a world file, else None."""
    world = getattr(spec, "world", None)
    if world is None:
        return None
    from mapnav_eval.sim import world as world_mod
    return world_mod.load(world["file"])


def _door_id(door) -> str:
    """A ``doors_on_route`` entry's door id (an entry is {id, xy, along_m}; a bare id is read as itself)."""
    return door.get("id") if isinstance(door, Mapping) else door


def door_problem(spec: RunSpec, row: dict, design) -> Optional[str]:
    """Why a run cannot pass the doors on its episode's route (fw-27 (1)), or None: the row lists door elements its
    reference route crosses (``doors_on_route``) and the run does not offer the door action (``open_door``:
    ``designs.Design.opens_doors_in``), so a closed door would end every way to the goal. A door the run's world fixes
    for the whole trip (its doors block, open or shut: ``mapnav_eval.sim.world.WorldDoors``) is no closed door a door
    action could open, so it is not counted (``door_check`` records why); a door the block names in neither list is."""
    doors = (row or {}).get("doors_on_route") or []
    if not doors or design.opens_doors_in(spec.options):
        return None
    rung = run_world(spec)
    fixed = frozenset() if rung is None or rung.doors is None else rung.doors.ids()
    closed = [d for d in doors if _door_id(d) not in fixed]
    if not closed:
        return None
    return (f"{DOORS_NOT_OFFERED}: episode {spec.episode_id}'s route crosses {len(closed)} closed door(s), and this run "
            f"of {spec.design} does not offer open_door (its contract's opens_doors and door_options; fw-27 (1))")


def door_check(spec: RunSpec, row: dict, design) -> Optional[dict]:
    """Why the door check (``door_problem``) did not hold back a run whose route crosses doors and that offers no door
    action (the dry run's and report.json's ``door_check``), or None when it held the run back or had nothing to judge:
    the run's world fixes every door on the route for the whole trip (its doors block), so no door can be opened and
    none needs to be: not applicable, with the open and shut doors of the route."""
    doors = (row or {}).get("doors_on_route") or []
    if not doors or design.opens_doors_in(spec.options):
        return None
    rung = run_world(spec)
    if rung is None or rung.doors is None:
        return None
    ids = [_door_id(d) for d in doors]
    if any(i not in rung.doors.ids() for i in ids):
        return None
    shut = {d.id for d in rung.doors.shut}
    return {"status": gates.NOT_APPLICABLE, "reason": DOORS_FIXED_REASON,
            "note": f"world rung {rung.rung}'s doors block opens or shuts each of the {len(ids)} door(s) the route "
                    "crosses for the whole trip (no door policy may change them), so the run needs no door action",
            "route_doors": {"open": sorted(i for i in ids if i not in shut), "shut": sorted(i for i in ids if i in shut)}}


def door_policy_record(spec: RunSpec, row: dict) -> dict:
    """The row identity's ``door_policy`` (fw-27 (1)): the run's body's door policy (``mapnav_eval.sim.bodies``,
    ``BodySpec.door_policy``) for an episode of an area with door elements (its row lists ``doors_on_route``), {}
    otherwise, so a run of an area without doors keeps its identity."""
    if "doors_on_route" not in (row or {}):
        return {}
    from mapnav_eval.sim import bodies
    return {"door_policy": bodies.get(spec.body).door_policy}


def map_reader_record(spec: RunSpec, design: designs.Design) -> dict:
    """The row identity's ``map_reader`` (P24, fw-24: ``designs.Design.map_reader_in``, "<seat>:<model>:<prompt
    version>" or "none"), {} for a harness that reads no parse of the map, so its identity, and every record made
    before P24, reads as before."""
    reader = design.map_reader_in(spec.options)
    return {} if reader is None else {"map_reader": reader}


# The reading a run's method will read (round 3, R): one function, ``designs.planned_reading``, for the plan before the
# run, the ladder's rungs and the post check's second look after it.
planned_parse = designs.planned_reading


def planned_parse_record(ready: Mapping) -> dict:
    """The row identity's ``planned_parse`` (round 3, R: ``mapnav_eval.score.row_identity``), the reading the run's
    method is planned to read (``ready["planned_parse"]``, made by ``prepare``), {} for a run that reads none, so its
    identity, and every record made before the key, reads as before."""
    planned = ready.get("planned_parse")
    return {} if planned is None else {"planned_parse": dict(planned)}


READING_MISMATCH = "READING_MISMATCH"


def pre_run_reading_problem(spec: RunSpec, planned: Optional[dict], nodes_world: Optional[dict],
                            level: Mapping) -> Optional[str]:
    """Why a run's method and its evaluation side would read two readings of its level's map (round 3, R), or None: the
    planned reading's topology (``planned_parse``, the method's parse cache) against the parse the evaluation side
    places (its node table's ``topology_sha256``: a MapLadder area's manifest pin, ``areas.level_files``; another
    area's inputs' parse). None when the run reads no parse or its evaluation side places none (a level built with
    its map alone)."""
    if planned is None or nodes_world is None or planned["topology_sha256"] == nodes_world["topology_sha256"]:
        return None
    from .areas import is_mapladder, manifest_path, shown
    where = (f"the manifest {shown(manifest_path(spec.area))} pins it as parses.{spec.level}"
             if is_mapladder(spec.area) else f"the area's inputs place it from {level.get('parse')}")
    return (f"{READING_MISMATCH}: episode {spec.episode_id}: the method would read parse {planned['key_id'][:12]} of "
            f"level {spec.level}'s map (topology {planned['topology_sha256'][:12]}, the method's parse cache, the parse "
            f"step's entry for that map), but the evaluation side places topology "
            f"{nodes_world['topology_sha256'][:12]} ({where}): the method and the evaluation side would read two "
            "readings of one map")


def seats_record(spec: RunSpec, design: designs.Design) -> dict:
    """report.json's ``seats_planned`` (each model role's seat and the client the run hands it, hashed here on the
    evaluation side before the method starts) and the row identity's seat keys (fw-4, ``mapnav_agent.seats.identity``);
    {} for a harness with no model role."""
    from mapnav_agent.seats.identity import identity, planned as planned_seats
    planned = planned_seats([(r.name, r.cli, spec.models[r.name]["backend"]) for r in design.roles],
                            design.contract.get("seats") or {}, spec.executables, design.contract.get("seat_clients"))
    return {"seats_planned": planned, **identity(planned)} if planned else {}


def check_sandbox(spec: RunSpec, machine: Machine, design) -> None:
    """The run's sandbox, before its folder exists (fw-5): a machine profile's L1 that bubblewrap cannot give here
    (``SANDBOX_UNAVAILABLE``), and a run on a test area whose options attach an outside MCP server below L1
    (``SANDBOX_OUTSIDE_TOOL``), are refused."""
    problem = sandbox.outside_tool_problem(machine.sandbox.level, spec.split, design.outside_tools_in(spec.options))
    if problem:
        raise Refused(problem)
    try:
        sandbox.check_available(machine.sandbox)
    except sandbox.SandboxRefused as exc:
        raise Refused(str(exc)) from None


def check_rerun(spec: RunSpec, ready: dict, machine: Machine) -> None:
    """A re-run (``spec.rerun_of``) of another row is refused (Refused) before its run folder exists: its planned row
    identity must be the superseded record's (``reruns.check_identity``)."""
    if spec.rerun_of is None:
        return
    try:
        reruns.check_identity(spec.rerun_of, planned_identity(spec, ready, machine))
    except (OSError, ValueError) as exc:
        raise Refused(str(exc)) from exc


# ----- the episode --------------------------------------------------------------------------------------------------
# No run needs its level's parse among its inputs (the inputs' node table and goal places; ``inputs.Inputs.level``'s
# ``parse_needed``), so every run is given its level as built, a level whose parse is unusable there with its map
# alone. A run in setting U or K reads none (P24): U's start check reads the first localization's map point through
# the level's warp and G* (``gate.ground_judge``), K's start is given and its pointing check reads the warp and the
# start pose on the map alone; its level's map alone is enough (the owner, 28 Oct: only the map changes between
# levels). A labelled oracle row's start is given too, and its relay reads the level's parse itself
# (``oracle_rows.relay``: its pose's nearest node), never the inputs' goal places, so it runs on a level whose parse
# names a goal twice (BUDAPEST_1's L2, O102) and is refused only on a level with no parse (``oracle_rows.parse_problem``).
# A level whose parse is pinned is still built in full, so the harness still gets its parse and a localization that
# names a node and no point (an old harness) is judged there as before (``nearest_nodes``); on a level built with its
# map alone such a localization is unjudged (``gate.gate_verdict``), never failed: no contract declares which form a
# harness writes, so the runner cannot refuse it before the run.
PARSE_NEEDED = False


def start_judge(design: designs.Design, spec):
    """The level's ground_share judge (``gate.ground_judge``) for a run whose localizations are judged by it (setting
    U's live init gate, or a localizing run's recorded localizations in any setting), else None; a G* the planar rule
    cannot read, or a warp's malformed uncertainty, is refused before the run (``Refused``)."""
    gated = spec.setting == "U" and not (design.map_free_in(spec.options) or design.place_free_in(spec.options))
    if not (gated or design.localizing_in(spec.options)):
        return None
    try:
        return gates.ground_judge(spec.area, spec.level)
    except (OSError, ValueError) as exc:
        raise Refused(f"episode {spec.episode_id}: its start check cannot be judged on {spec.area}'s G* and level "
                      f"{spec.level}'s warp: {exc}") from None


def f1_refusal(inputs, spec: RunSpec, design) -> Optional[str]:
    """Why a row is refused for its goal place on its map lying outside its zone (F1, W1b: ``Inputs.row_problem``),
    or None. Only a run shown the map reads the goal place on it: a run shown no map (its design map free, or its
    blank or withheld map option) is never refused for it (R7). Nor is a run whose method reads no parse of the map
    (``designs.Design.reads_map_parse_in``: the reference walker, whose route comes through the oracle channel; a
    method that reads the picture alone): it has no reading whose goal place could lie outside the zone, and the
    evaluation side's default reader (``eval_reader_in``: "model" for such a run) is not its reading. Found on 18
    Dec 2026 by the second official free walk: the walker was refused on 9 of the 60 L0 rows of the study areas. One
    such run does read a parse, through the evaluation side: a run told a route (the ``route`` channel:
    ``told_route``), whose route is planned on that reader's parse and ends at its goal place; it is checked like a
    run that reads the parse itself (the second reviewer's note 92; no arm of the clean round is such a run). F1
    is the check of a model's reading: a run with the drawn reader (W7) is not refused for what the model's reading
    of its level says; its rows are the trip set's judgment's to keep or leave out (``Inputs.row_problem``)."""
    if design.map_free_in(spec.options) or design.blank_map_in(spec.options):
        return None
    if not design.reads_map_parse_in(spec.options) and "route" not in design.oracle_channels_of(spec.setting):
        return None
    return inputs.row_problem(spec.episode_id, reader=design.eval_reader_in(spec.options))


def prepare(spec: RunSpec, machine: Machine, inputs_root: Optional[Path] = None, log=print,
            sim: Optional[Sim] = None) -> dict:
    """Everything a run needs before the simulator starts (no simulator, no model): used by every mode. ``sim``: the
    simulator the caller gives (None: the one ``execute`` starts from the profile), whose image the identity names."""
    from mapnav_eval.score import SuccessZonesError, comparison_problems, comparison_unpinned, success_zones
    design = designs.get(spec.design)
    row = episode_row(spec)
    try:
        zones = success_zones(row.get("area"))        # its setting's zones (O25): an area without them is never started
    except SuccessZonesError as exc:
        raise Refused(f"episode {spec.episode_id}: {exc}") from None
    if spec.success_radius_m != zones["headline_m"]:          # the radius the method is told is the scored one (O33)
        raise Refused(f"episode {spec.episode_id}: the run would tell the method a success radius of "
                      f"{spec.success_radius_m} m, but its area's headline zone is {zones['headline_m']:g} m (the "
                      "scorer config, owner decision O33)")
    try:
        problem = door_problem(spec, row, design)
        doors_fixed = door_check(spec, row, design)
    except ValueError as exc:                # a world file that is no rung (SimRefusal is a ValueError)
        raise Refused(str(exc)) from None
    if problem:
        raise Refused(problem)
    request = (row.get("public") or {}).get("request")
    if not isinstance(request, str) or not request.strip():     # O27: its sentence approved first
        raise Refused(f"episode {spec.episode_id} has no request sentence yet ({row.get('request_source')})")
    if spec.split == "test" and spec.mode == "full" and spec.purpose != "comparison":
        raise Refused(f"episode {spec.episode_id} is a test area's: it runs only as a comparison run, never a "
                      f"{spec.purpose} one (owner decision O24: the test areas stay untouched until the runs)")
    if spec.split == "test" and spec.mode != "dry-run":
        from .areas import checkout_of
        inside = checkout_of(machine.experiments)
        if inside is not None:
            raise Refused(f"episode {spec.episode_id} is a test area's: its run folder holds the area's truth, so the "
                          f"profile's experiments lie outside every git checkout, not in {inside} (owner decision O30)")
    if spec.purpose == "comparison" and spec.mode == "full":
        unpinned = comparison_unpinned(row.get("area"))
        if unpinned:
            raise Refused(f"episode {spec.episode_id}: its comparison score would be refused, so the run is not made: "
                          f"the scorer config pins no {' and no '.join(unpinned)} for {row.get('area')} (the "
                          "comparison rasters, docs/DECISIONS.md)")
        from .areas import is_mapladder
        truth_files = truth_mod.files(spec.area, spec.split)
        if is_mapladder(spec.area):          # the area spec and this machine's stage its raster must be made from
            from .area_rasters import problems_here
            from .areas import read_manifest
            problems = problems_here(spec.area, read_manifest(spec.area, pinned=False), machine,
                                     truth_files["gt_directory"], truth_files["area_frame"])
        else:
            problems = comparison_problems(row.get("area"), truth_files["gt_directory"], truth_files["area_frame"])
        if problems:
            raise Refused(f"episode {spec.episode_id}: its comparison score would be refused, so the run is not made: "
                          + "; ".join(problems) + (f" (./mapnav area rasters {spec.area})"
                                                   if is_mapladder(spec.area) else ""))
    reader = design.eval_reader_in(spec.options)       # W7: whose parse the evaluation side places (the run's reader)
    if oracle_rows.is_oracle_setting(spec.setting):     # its relay reads its level's parse itself (PARSE_NEEDED)
        problem = oracle_rows.parse_problem(truth_mod.level_files(spec.area, spec.level, reader=reader), spec.area,
                                            spec.level)
        if problem:
            raise Refused(problem)
    try:
        try:
            inputs = inputs_mod.load(spec.area, machine, inputs_root)
        except FileNotFoundError as exc:
            if inputs_root is not None:       # an explicit folder is never built here: a typo is not a first run
                raise Refused(f"--inputs {inputs_root} holds no inputs (build them there with ./mapnav inputs --area "
                              f"{spec.area} --root {inputs_root})") from exc
            log(f"building the inputs of area {spec.area} (first run on this machine)")
            inputs_mod.build(spec.area, machine, method_plugins=spec.method_plugins, level=spec.level,
                             parse_needed=PARSE_NEEDED)
            inputs = inputs_mod.load(spec.area, machine)
        level = inputs.level(spec.level, parse_needed=PARSE_NEEDED, reader=reader)
        refused = f1_refusal(inputs, spec, design)
        if refused:
            raise ValueError(refused)
    except (PermissionError, ValueError) as exc:  # changed, stale or unreadable inputs, another builder's, a failed
        raise Refused(str(exc)) from exc            # build check
    nodes_world = None if level["nodes_world"] is None else json.loads(level["nodes_world"].read_text())
    if nodes_world is not None and nodes_world["topology_sha256"] != file_sha256(level["parse"]):
        raise Refused("the eval-side node table was built for another topology")
    reading = reading_need = None   # round 3, R: the reading the method will read, known before it starts
    if spec.mode != "placement":    # a placement run starts no method, so it reads nothing
        try:
            reading = planned_parse(design, spec.options, file_sha256(level["map"]))
        except ValueError as exc:
            if spec.mode != "dry-run":
                raise Refused(f"episode {spec.episode_id}: {exc}") from None
            reading_need = f"its map's reading: {exc}"      # a dry run lists it among what a full run needs
    problem = pre_run_reading_problem(spec, reading, nodes_world, level)
    if problem:                     # the method and the evaluation side would read two readings of one map
        raise Refused(problem)
    start, start_source = start_of(spec, row)
    start_pose_map = (gates.k_start_pose_map(row, start, k_start_drawing(spec) if gates.K_START_IN_DRAWING else None)
                      if spec.setting == "K" else None)
    told = told_need = None         # a labelled row's told start and route, before any folder
    try:
        told = oracle_told(spec, row, start, level["parse"])
    except Refused as exc:
        if spec.mode != "dry-run":
            raise
        told_need = f"its told start and route: {exc}"      # a dry run lists it among what a full run needs
    start_picture, start_picture_need = start_picture_ready(spec, design, level, start_pose_map, told)
    ground = start_judge(design, spec)        # P24: the ground_share judge of a run whose localizations are judged
    truth = truth_mod.files(spec.area, spec.split)
    try:                # a world rung's truth (fw-15): WORLD-UNREACHABLE, WORLD_L_STAR_UNKNOWN before any folder
        from . import bim_rungs     # a stage rung's truth is its own stage's (P26 part B): products, its baseline's, the body
        stage_truth = bim_rungs.truth_inputs(spec, machine, log=log) or {}
        if not stage_truth:         # a MapLadder area's closure world: its own free floor (fw-62)
            from . import mapladder_closures
            stage_truth = mapladder_closures.truth_inputs(spec, machine) or {}
        world_truth = world_truth_mod.plan(spec, row, sim,
                                           robots.method_files(spec.body)["geometry"]["footprint_radius_m"],
                                           **stage_truth)
        room_zone, room_product = room_zone_ready(spec, row, start, machine, stage_truth, truth, log=log)
    except ValueError as exc:       # bim_rungs.RungsRefused, SimRefusal and RoomZoneError are ValueErrors too
        raise Refused(str(exc)) from None
    return {"design": design, "row": row, "world_truth": world_truth, "room_zone": room_zone,
            "room_zone_product": room_product, "door_check": doors_fixed,
            "inputs": inputs,
            "level": level, "reader": reader, "nodes_world": nodes_world, "planned_parse": reading, "reading_need": reading_need,
            "ground": ground, "start": start, "start_source": start_source, "start_pose_map": start_pose_map,
            "oracle_told": told, "told_need": told_need, "truth": truth,
            "start_picture": start_picture, "start_picture_need": start_picture_need,
            "seed": method_seed(row, spec.repeat) if "seed" in design.inputs else None,
            "episode": public_episode(row, spec.repeat) if "episode" in design.inputs else None,
            "isaac_image_sha256": sim_image(machine, sim), "perception_plugins": method_perception(machine, design)}


def room_zone_ready(spec: RunSpec, row: dict, start: dict, machine: Machine, stage_truth: dict, truth: dict,
                    log=print):
    """(the run's room zone, the geometry product it is planned on), both None when its goal is not a room goal or the
    run is a dry run (it starts nothing, so it measures none): a room goal's zone by walking (fw-27 (4)), its body's on
    its own stage (``room_zones``). Refused (``Refused``) before anything starts: a labelled oracle row of a room goal
    (its goal_rule words wait for the owner's yes, 9.3; a dry run too) and a start from which the body has no walk to
    the room (``room_zones.start_refusal``, the start's level from its z or its G* node)."""
    from mapnav_eval.score import is_room_goal
    from . import room_zones
    if not is_room_goal(row.get("goal")):
        return None, None
    if oracle_rows.is_oracle_setting(spec.setting):
        raise Refused(f"{oracle_rows.ROOM_GOAL_UNWORDED}: episode {spec.episode_id}'s goal is a room, measured by "
                      "walking (fw-27 (4)); a labelled oracle row's goal distance would name that rule in words a "
                      "model reads, which wait for the owner's yes (MAINTAINING 9.3)")
    if spec.mode == "dry-run":
        return None, None
    product = room_zones.run_product(spec, row, machine, stage_truth, log=log)
    rung = run_world(spec)
    if rung is not None and rung.doors is not None:     # the world's door states: its shut doors solid, so the zone
        from mapnav_eval.sim import world as world_mod    # never passes one (WORLD-DOORS: a block the stage lacks)
        product = world_mod.door_states_product(rung, product)
    zone = room_zones.for_run(spec, row, machine, stage_truth, product=product, log=log)
    gpath = Path(truth["gt_directory"]) / "gt_graph.json"
    gstar = json.loads(gpath.read_text()) if gpath.is_file() else None
    no_walk = room_zones.start_refusal(zone, start, gstar)
    if no_walk:
        raise Refused(no_walk)
    return zone, product


def eval_client(machine: Machine) -> Path:
    """The staged eval client the method's PYTHONPATH holds of mapnav_eval, in place of the whole package (fw-5): one
    per client tree under the machine's experiments folder (``mapnav_eval.layers.cached_client``); a cached copy that
    is not the client is refused (``execute`` asks before the run folder exists)."""
    from mapnav_eval.layers import StageRefused, cached_client
    try:
        return cached_client(machine.experiments)
    except StageRefused as exc:
        raise Refused(str(exc)) from None


def check_method_interpreter(spec: RunSpec, machine: Machine, ready: dict) -> dict:
    """The run's method interpreter, probed before its run folder exists (``spawn.method_interpreter``: the machine's
    ``method_python`` with the method's own environment, PYTHONPATH and, at L1, mounts): report.json's
    ``sandbox.method_interpreter``. A comparison run whose interpreter imports the runner, an evaluator module or
    another harness is refused (Refused, ``METHOD_PATH_LEAK``, the names and the fix), as is one whose interpreter
    cannot answer (``METHOD_PROBE_FAILED``); a diagnostic run goes on, its record holding what was found (``plan``
    warns)."""
    from .spawn import LEAK_FIX, PROBE_FAILED, ProbeFailed, leak_words, method_interpreter
    try:
        roots = [p["root"] for p in checked_plugins(spec)]
        record = method_interpreter(ready["design"], machine, ready["eval_client"], plugin_roots=roots)
    except ProbeFailed as exc:
        problem = (f"{PROBE_FAILED}: the method's interpreter could not say what it imports ({exc}); fix: check that "
                   f"the machine profile's method_python runs, or {LEAK_FIX}")
        if spec.purpose == "comparison":
            raise Refused(problem) from None
        return {"python": str(machine.method_python), "isolated": None, "importable": None, "confined": None,
                "problem": problem}
    except (sandbox.SandboxRefused, ValueError) as exc:
        raise Refused(str(exc)) from None
    if not record["isolated"] and spec.purpose == "comparison":
        raise Refused(leak_words(record))
    return record


def interpreter_warning(record: Optional[Mapping]) -> Optional[str]:
    """The warning of a diagnostic run whose method interpreter leaks or could not be probed
    (``check_method_interpreter``'s record); None for an isolated one or a run that probed none."""
    from .spawn import leak_words
    if record is None or record.get("isolated"):
        return None
    if record.get("problem"):
        return f"warning: {record['problem']} (a diagnostic run goes on)"
    return f"warning: {leak_words(record)} (a diagnostic run goes on)"


def machine_problems(spec: RunSpec, machine: Machine, inputs, isaac: bool = True) -> list:
    """What this machine still lacks for the run: the frontier roles' CLIs, the key files of the providers its models
    call, the Isaac pieces (on the profile's remote site when it names one), the method inputs (a full run)."""
    roles = designs.get(spec.design).roles
    backends = cli_backends_used(roles, spec.models)
    problems = (machine.problems(spec.mode, spec.area, backends, isaac=isaac, providers=run_providers(spec),
                                 remote=machine.sim_site is not None)
                if spec.mode != "dry-run" else [])
    if spec.mode == "full":
        problems += [inputs_mod.missing_input_line(m) for m in inputs.missing_method_inputs]
        problems += inputs.semantics_problems()      # read with the run's method plug-ins imported
    return problems


def start_check_plan(design, setting: str, options: Optional[dict] = None) -> str:
    """What the run's start check will be, in words (a dry run prints it): setting U's live gate, not applicable (U, a
    map-free run: ``designs.Design.map_free_in`` its options, a localization-free one, or one whose localizations are
    recorded only: ``localizing_in``), or the start given (K, a labelled oracle row)."""
    if setting == "U":
        return (f"{gates.NOT_APPLICABLE}: {gates.MAP_FREE_REASON} ({design.map_free_words(options)})"
                if design.map_free_in(options) else
                f"{gates.NOT_APPLICABLE}: {gates.LOCALIZATION_FREE_REASON} (the harness's contract declares "
                f"localization_free)" if design.place_free_in(options) else
                f"{gates.NOT_APPLICABLE}: {gates.LOCALIZING_REASON} (every localization recorded, each judged at its "
                f"own time)" if design.localizing_in(options) else
                f"live init gate: the first localization's map point lies within the radius around the true start "
                f"holding {gates.GROUND_SHARE_SHARE:g} of G*'s walkway length ({gates.GROUND_SHARE_RULE}; a node "
                f"named with no point: one of the nearest {gates.NEAREST_NODES_SHARE:g} of the level's node table, "
                f"{gates.NEAREST_NODES_RULE})")
    return ("given: the start pose on the map at t = 0" if setting == "K" else
            "given: through the oracle row's channels")


def dry_run(spec: RunSpec, machine: Machine, inputs_root: Optional[Path] = None) -> dict:
    """The resolved run and the method command it would start (placeholders for the per-run paths), and what a
    placement and a full run of it would need on this machine (``would_need``): a full run's needs include its map's
    reading when the method's parse cache lacks or refuses it (round 3, R; a full run is refused for it)."""
    ready = prepare(spec, machine, inputs_root, log=lambda line: print(line, file=sys.stderr))    # stdout: the JSON
    check_rerun(spec, ready, machine)
    call = method_call(spec, machine, request=ready["row"]["public"]["request"], map_path="<run>/inputs/map.png",
                       adapter_path="<run>/inputs/adapter.json",
                       records="<run>/method", start_pose_map=ready["start_pose_map"], seed=ready["seed"],
                       episode=ready.get("episode"),
                       oracle_socket=("<the oracle relay's socket>" if oracle_rows.is_oracle_setting(spec.setting)
                                      else None),
                       robot_card=(f"<run>/inputs/{CARD_FILE}" if "robot_card" in axes_record(spec, ready["design"])
                                   else None))
    design = ready["design"]
    return {"spec": spec_record(spec), "harness_config": spec.harness_config,
            "start": ready["start"], "start_source": ready["start_source"],
            "start_pose_map": ready["start_pose_map"],
            "start_check": start_check_plan(design, spec.setting, spec.options),
            **({"door_check": ready["door_check"]} if ready.get("door_check") else {}),
            "inputs_used": design.inputs_used(spec.setting, spec.options), "inputs": str(ready["inputs"].root),
            "method_command": ready["design"].command(call),
            **({"oracle_told": oracle_rows.told_record(ready["oracle_told"])} if ready.get("oracle_told") else {}),
            **({"start_picture": ready["start_picture"]} if ready.get("start_picture") else {}),
            "would_need": {mode: machine_problems(RunSpec(**{**asdict(spec), "mode": mode}), machine, ready["inputs"],
                                                  isaac=spec.sim != "kinematic")
                           + ([ready["reading_need"]] if mode == "full" and ready.get("reading_need") else [])
                           + ([ready["told_need"]] if mode == "full" and ready.get("told_need") else [])
                           + ([ready["start_picture_need"]] if mode == "full" and ready.get("start_picture_need")
                              else [])
                           for mode in ("placement", "full")}}


def plan(ep) -> None:
    """The plan stage of ``pipeline.run`` (its ``Episode``): report.json's record of the run before its server starts,
    and the run's ``EpisodeServers``."""
    from mapnav_eval.provenance import (INTERPRETERS_FIELD, file_sha256, harness_identity, interpreter_version,
                                        package_identity, python_version)
    from mapnav_eval.score import run_identity
    from mapnav_eval.sim import plugins as harness_plugins
    from . import lease
    from .paths import FRAMEWORK_PACKAGES
    spec, report, ready = ep.spec, ep.report, ep.ready
    design, level, inputs = ep.design, ready["level"], ready["inputs"]
    truth = ep.truth
    truth.mkdir()
    (truth / "episode.json").write_text(json.dumps(ep.row, indent=2))
    report["plugins"] = harness_plugins.load(spec.plugins)          # before the body: they may register it
    # ./mapnav plugins: each group's entry points, with their hashes (the perception families enter the row identity)
    report["plugin_groups"] = _plugin_groups(ready)
    ep.body = robots.run_body(spec.body, ep.sim.backend)
    ep.shared = {} if spec.mode == "placement" else {name: inputs.shared(name) for name in inputs_mod.METHOD_SHARED}
    report["inputs"] = {"root": str(inputs.root), "level": spec.level, "map": str(level["map"]),
                        "built_from": inputs.record["repo"],
                        "semantics": inputs.record["sources"].get("semantics")}    # its file and sha256
    report["skills"] = skills_record(design)
    report["rig_sha256"] = spec.rig.get("rig_sha256")          # the camera rig (its document: config.rig)
    report["isaac_image_sha256"] = ep.sim.image_sha256  # the Isaac image the server runs in, or null (kinematic, unset)
    # the method's sandbox level (fw-5): in the row identity; the spawn stage records the rest (sandbox.Confinement)
    report["sandbox"] = {"schema": sandbox.SCHEMA, "level": ep.machine.sandbox.level,
                         "eval_client_sha256": None}   # no method yet: the spawn stage names the client it got
    if ready.get("method_interpreter") is not None:       # the probe's record (check_method_interpreter)
        report["sandbox"]["method_interpreter"] = ready["method_interpreter"]
    report["harness_version"] = design.contract.get("harness_version")     # its contract's (describe)
    report.update(axes_record(spec, design))
    report.update(seats_record(spec, design))      # fw-4: each role's seat and client, in the row identity
    if ready.get("seat_client_minimums"):           # each client checked against its declared minimum (J1)
        report["seat_client_minimums"] = ready["seat_client_minimums"]
    if ready.get("seat_client_wire"):               # each client checked against the version its seat's wire was captured on
        report["seat_client_wire"] = ready["seat_client_wire"]
    report.update(map_reader_record(spec, design))      # P24: the map reader, in the row identity (fw-24)
    report.update(door_policy_record(spec, ep.row))      # fw-27 (1): the door policy, for an area with doors
    if ready.get("door_check"):                          # its world fixes every door on its route: why no door action
        report["door_check"] = ready["door_check"]
    report.update(planned_parse_record(ready))      # round 3, R: the reading the method is planned to read
    # C9: the row identity every run of a result row shares (mapnav_eval.score.check_row)
    report["row_identity"] = run_identity(report)
    if spec.rerun_of is not None:             # the class-D run it re-runs (its record: outcome.supersedes)
        report[reruns.FIELD] = dict(spec.rerun_of)
    report["inputs_sha256"] = {"map": file_sha256(level["map"]),
                               **{name: file_sha256(path) for name, path in ep.shared.items()}}
    report["nodes_world_file"] = None if level["nodes_world"] is None else str(level["nodes_world"])
    if level["nodes_world"] is None:                 # a map-only level: its warp, for the run's figures (run_map)
        report["level_warp_file"] = str(truth_mod.level_files(spec.area, spec.level)["warp"])
    report["body"] = ep.body.as_dict()
    ep.robot = robots.method_files(spec.body)
    report["robot"] = {"body": spec.body, "derived_from": ep.robot["derived_from"]}
    report["method_source"] = method_identity(design)
    report["harness"] = harness_identity()
    # the interpreters this run used (major.minor.micro; the method's asked of its interpreter in a run that starts a
    # method, one start more beside its probe; else null): a record, outside the row identity and every pairing key
    # (mapnav_eval.provenance.interpreters_of reads it)
    report[INTERPRETERS_FIELD] = {"runner": python_version(),
                                  "method": interpreter_version(ready["method_interpreter"]["python"])
                                  if ready.get("method_interpreter") is not None else None}
    report["packages"] = [package_identity(p) for p in FRAMEWORK_PACKAGES]   # version + tree hash of each, as run
    from . import snapshot
    # code/ (the commit, the diff, the untracked files; a diff can hold local edits of data/truth/): on the evaluation
    # side until the seal, like config.json (fw-5 L0)
    report["code_snapshot"] = snapshot.write(ep.side if ep.side is not None else ep.trial, REPO)
    for warning in (untagged_warning(spec.purpose, report["harness"]),
                    interpreter_warning(ready.get("method_interpreter"))):
        if warning:
            report.setdefault("warnings", []).append(warning)
            print(warning, file=sys.stderr)
    report["start_source"] = ready["start_source"]
    report["inputs_used"] = design.inputs_used(spec.setting, spec.options)    # from its contract: map, start pose
    ep.oracle_row = oracle_rows.is_oracle_setting(spec.setting)
    ep.oracle_channels = oracle_channels(spec)
    ep.map_free = design.map_free_in(spec.options)         # a map-free harness, or a run that chooses no map
    ep.place_free = design.place_free_in(spec.options)     # a run that reads the map but names no place on it
    ep.localizing = design.localizing_in(spec.options)     # a run whose localizations are recorded, never gated
    ep.no_start_check = spec.setting == "U" and (ep.map_free or ep.place_free or ep.localizing)   # U: no check
    why = (design.map_free_words(spec.options) if ep.map_free
           else "its localizations are optional and recorded (fw-19)" if ep.localizing
           else "the harness's contract declares localization_free")
    report["setting"] = ({"setting": "U", "start_check": gates.NOT_APPLICABLE,
                          "reason": (gates.MAP_FREE_REASON if ep.map_free else gates.LOCALIZING_REASON
                                     if ep.localizing else gates.LOCALIZATION_FREE_REASON),
                          "source": f"unknown start: no oracle channel; no start check ({why})"}
                         if ep.no_start_check else
                         {"setting": "U", "source": "unknown start: no oracle channel; live init gate"}
                         if spec.setting == "U" else
                         {"setting": spec.setting, "oracle_channels": list(ep.oracle_channels),
                          "source": "a labelled oracle row: its channels through the oracle relay (oracle_rows)",
                          **({"told": oracle_rows.told_record(ready["oracle_told"])}
                             if ready.get("oracle_told") else {})}
                         if ep.oracle_row else
                         {"setting": "K", "start_pose_map": ready["start_pose_map"],
                          "source": "episode row settings.K.start_pose_map (public K oracle channel, t = 0)"})
    (truth / "start.json").write_text(json.dumps({"initial": ready["start"]}))
    ep.rc = run_config(spec, ready["truth"]["area_frame"])
    report["run_config"] = ep.rc.to_dict()
    extra = axis_server_args(spec)
    if spec.weather is not None:                   # the run's weather rung, for the server to compose (sim.weather)
        from mapnav_eval.sim.weather import WeatherRung, write_rung
        extra += ("--weather", str(write_rung(WeatherRung(spec.weather["rung"]), truth / WEATHER_FILE)))
    args, ep.servers = lease.episode_servers(ep.sim, ep.body, ep.rc, start_table=truth / "start.json",
                                             runs_root=ep.server_runs, truth=ready["truth"], config_dir=truth,
                                             log_dir=truth / "harness", hold=ep.hold, plugins=spec.plugins,
                                             extra=extra)
    report["sim"] = {"backend": ep.sim.backend, "python": ep.sim.python, "server_args": args,
                     "ready_timeout_s": ep.sim.ready_timeout_s, "start_allowance": ep.sim.start_allowance}
    if ep.sim.site is not None:
        report["sim"]["site"] = lease.site_record(ep.sim, truth)
    report["gpu_lock"] = {"lock": str(ep.hold.path), "waited_s": round(ep.hold.waited_s, 1)} if ep.hold else None


def axes_record(spec: RunSpec, design: designs.Design) -> dict:
    """report.json's episode axes, which the row identity reads (``mapnav_eval.score.run_identity``): ``robots``
    {told, executed}, ``world`` {file, rung, sha256} and ``execution`` (the rung's record) when declared, and the told
    robot's ``robot_card`` {id, sha256, told, executed, body_card} for a run told one (``Design.reads_card`` and a
    told robot with a card, ``robots.told_card``)."""
    from mapnav_eval.sim import execution
    out = {"robots": robots.run_robots(spec.told_robot, spec.body)}
    if spec.world is not None:
        out["world"] = dict(spec.world)
    if spec.execution_rung is not None:
        out["execution"] = execution.get(spec.execution_rung["id"]).record()
    card = robots.told_card(spec.body, spec.told_robot) if design.reads_card(spec.options) else None
    if card is not None:
        out["robot_card"] = {k: v for k, v in card.items() if k != "path"}
    return out


def execute(spec: RunSpec, machine: Machine, *, allow_model_calls: bool = False, wait_gpu_s=0.0,
            inputs_root: Optional[Path] = None, sim: Optional[Sim] = None, log=print) -> int:
    """Run one episode in its own folder <experiments>/runs/<design>/<run name>/; returns the exit status.

    ``sim``: the simulator to use instead of the run's own (``spec.sim``). It is the test and conformance seam that
    stands the CPU world in for Isaac while checking an Isaac run's record, so it does not relabel the run; the record
    still names the backend that ran (``sim.backend``), and records pair only within one backend. A user's CPU run is
    ``--sim kinematic``, which is diagnostic and labelled not comparable."""
    if spec.mode == "dry-run":
        log(json.dumps(dry_run(spec, machine, inputs_root), indent=2, default=str))
        return EXIT_OK
    if spec.mode == "full" and not allow_model_calls and designs.get(spec.design).roles:
        raise Refused("a full run calls paid models (its frontier and decision models): it needs "
                      "--allow-model-calls, given only with the owner's approval of this run")
    worktree = worktree_state()
    unsealed = worktree_problem(worktree)
    if unsealed and spec.mode == "full" and spec.purpose == "comparison":   # sealed: before any run folder exists
        raise Refused(f"a comparison run runs on a clean checkout: {unsealed}; commit or remove them, or run "
                      "--purpose diagnostic")
    if unsealed:                          # a diagnostic or placement run still runs: warned and recorded
        print(f"warning: not a sealed run: {unsealed}", file=sys.stderr)
    if spec.sim == "kinematic":
        if wait_gpu_s != 0.0:
            raise Refused("SIM_NO_GPU: --wait-gpu waits for this machine's GPU slot, and a run on the CPU kinematic "
                          "world (--sim kinematic) takes none; leave --wait-gpu out")
        sim = Sim.kinematic(FLAT_WORLD) if sim is None else sim
        if sim.backend != "kinematic":
            raise Refused(f"SIM_MISMATCH: the run asks for the CPU kinematic world (--sim kinematic) but was given the "
                          f"{sim.backend} simulator; give a kinematic world (--kinematic-world FILE) or none")
    ready = prepare(spec, machine, inputs_root, log, sim=sim)
    check_rerun(spec, ready, machine)         # before the run folder exists, as every refusal
    check_sandbox(spec, machine, ready["design"])
    if spec.mode == "full" and ready["design"].roles and not ready["design"].free_in(spec.options):
        ready["seat_client_minimums"] = check_client_minimums(ready["design"], spec.models, spec.executables)
        ready["seat_client_wire"] = check_client_wire(ready["design"], spec.models, spec.executables, spec.purpose)
    problems = machine_problems(spec, machine, ready["inputs"], isaac=sim is None)
    if problems:
        raise Refused("this machine cannot run it yet:\n  - " + "\n  - ".join(problems))
    keys = read_decision_keys(machine, run_providers(spec)) if spec.mode == "full" else None
    if spec.mode == "full":               # the method's one part of mapnav_eval (spawn.method_path), staged once
        ready["eval_client"] = eval_client(machine)
        ready["method_interpreter"] = check_method_interpreter(spec, machine, ready)   # METHOD_PATH_LEAK
    if sim is None:
        sim = Sim.remote(machine, spec.area) if machine.sim_site is not None else Sim.isaac(machine, spec.area)
        sim = stage_rung_sim(spec, machine, sim)
    if sim.site is not None:              # the site holds its own GPU lock (its site file's gpu_lock)
        if wait_gpu_s != 0.0:
            raise Refused(f"--wait-gpu waits for this machine's GPU lock; the simulator runs on the site "
                          f"{sim.site.get('name')}, whose host takes the site's own lock and refuses at once when it "
                          "is held")
        site_problems = site_preflight(sim.site)
        if site_problems:                 # before the run exists: a setting of the site, refused (exit 2)
            raise Refused(f"the site {sim.site.get('name')} cannot run it:\n  - " + "\n  - ".join(site_problems))
        return _execute_held(spec, machine, ready, sim, None, keys, log, worktree)
    if sim.backend == "kinematic":        # a CPU server takes no GPU slot; every other backend takes one
        return _execute_held(spec, machine, ready, sim, None, keys, log, worktree)
    slot = Semaphore(machine.lock_path(), {"run_id": spec.run_name, "design": spec.design,
                                           "what": f"episode {spec.episode_id} ({spec.mode})"},
                     slots=machine.gpu_slots, wait_s=wait_gpu_s, log=log)
    try:
        hold = slot.__enter__()           # before anything starts: a busy GPU leaves no run folder behind
    except GpuBusy as exc:
        return say_refused(exc, EXIT_BUSY)
    try:
        return _execute_held(spec, machine, ready, sim, hold, keys, log, worktree)
    finally:
        slot.__exit__(None, None, None)


def _execute_held(spec: RunSpec, machine: Machine, ready: dict, sim: Sim, hold,
                  keys: Optional[Dict[str, str]], log, worktree: Optional[dict] = None) -> int:
    """Open the run folder (config.json, config.resolved.json, the open manifest), run the pipeline, and seal it."""
    from . import __version__, pipeline
    started = time.monotonic()
    trial = machine.experiments / "runs" / spec.design / spec.run_name
    trial.mkdir(parents=True, exist_ok=False)
    run_manifest.open_manifest(trial, spec.run_name)       # "open" until the run is finalized (run_manifest)
    config = {**spec_record(spec), "executable_versions": executable_versions(spec.executables)}
    config_text = json.dumps(config, indent=2) + "\n"     # config.json: written on the evaluation side (below)
    harness_config_sha256 = write_resolved_config(spec, trial)
    # Each hash names what it hashes: spec_sha256 the bytes of config.json (the RunSpec, report["config"]),
    # config_sha256 the harness config (config.resolved.json's own, harness_config.config_sha256 of its resolved).
    report = {"status": seal.STARTED, "scope": f"one {spec.design} episode on the {spec.body} body (setting "
                                                 f"{spec.setting}, {spec.purpose}, {spec.mode})",
              "config": config, "spec_sha256": hashlib.sha256(config_text.encode()).hexdigest(),
              "config_sha256": harness_config_sha256,
              "runner": {"version": __version__, "machine_profile": str(machine.profile) if machine.profile else None},
              "worktree": worktree}
    if worktree is not None and not worktree.get("clean"):
        report.setdefault("warnings", []).append(f"not a sealed run: {worktree_problem(worktree)}")
    side = None
    try:
        side = sandbox.evaluation_side(machine.experiments, spec.design, spec.run_name)   # truth outside it (fw-5)
        # config.json holds the walk cap (L*-derived truth the method is never told, method_caps): it waits on the
        # evaluation side with code/ and joins the run folder at the seal, the same bytes spec_sha256 names
        (side / reruns.CONFIG).write_text(config_text)
        pipeline.run(pipeline.Episode(spec=spec, machine=machine, ready=ready, trial=trial, report=report, sim=sim,
                                      hold=hold, keys=keys, started=started, side=side), plan)
    except Exception as exc:
        seal.failed(report, exc)
        (trial / "traceback.txt").write_text(traceback.format_exc())
    finally:
        try:
            settled(side, trial, report)      # the method has exited: the evaluation side joins the run folder
            if not (trial / reruns.CONFIG).exists():      # a run that failed before its evaluation side was made
                (trial / reruns.CONFIG).write_text(config_text)
        finally:
            seal.seal(trial, report, spec.run_name, started, log)
    return seal.exit_status(report)


def settled(side: Optional[Path], trial: Path, report: dict) -> None:
    """``sandbox.settle`` for a run that has ended: a problem it reports (the method made a side folder's name in the
    run folder) or an error it raises is a warning and fails the run with its reason (a run that had failed keeps its
    first error), and never keeps the run from its seal."""
    try:
        problem = sandbox.settle(side, trial, report)
    except Exception as exc:              # the seal still runs: the report says why the evaluation side is not in
        problem = f"SANDBOX_SETTLE: the evaluation side {side} could not be moved into the run folder ({exc!r})"
    if problem:
        report.setdefault("warnings", []).append(problem)
        if report.get("error") is None:   # a run that failed before keeps its first error; the warning adds this one
            seal.failed(report, sandbox.SandboxRefused(problem))
