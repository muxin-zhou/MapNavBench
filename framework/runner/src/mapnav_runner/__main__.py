"""python -m mapnav_runner COMMAND (run it with this repository's framework/runner/src on PYTHONPATH, or ./mapnav COMMAND).

  harnesses                     the harnesses, their settings, models (defaults), options and budgets
  doctor [--json]               whether this machine is ready: Python and venv, this checkout's packages, the CLIs'
                                versions, MIP's interpreter, bubblewrap and user namespaces, disk; reports, never fixes
  plugins [--json]              every map2world.<kind> plug-in group: each entry point, its distribution, version, hash
  machine [--harness H]         this machine's profile: what is set, what exists, what each run mode still needs (with
                                --harness, only what H's full run needs: its CLIs and its decision roles' key files)
  decision-models [--json]      the decision-model library: each model, its provider, this machine's key file for it
                                (named and present or not; never read) and the harness roles that run it by default
  robots                        the robot bodies (what each method is told: geometry, capability) and robot cards
  inputs --area C [--force]     build the area's universal inputs (every harness's episodes read them);
                                --semantics FILE (default data/assets/perception/semantics.json; another one only into
                                --root DIR), --method-plugin MODULE as for run
  models [--fetch]              the perception model files of a semantics configuration (--semantics FILE) on this
                                machine; --fetch downloads the file-store ones (the only command that does)
  parse-map --map IMAGE         parse a new map into the method's parse cache (each method parses the raw map
                                itself, R10): a free dry run printing the key, the prompt sha256 and the cost
                                estimate; --allow-model-calls makes the one paid call (``parse_map_cli``)
  episodes --area C [--level L] the episodes of an area (evaluation side: the requests and goal places)
  area prepare|draw|check A     a MapLadder area (owner decision O30, ``areas``): prepare puts the files its manifest
                                (data/mapladder/area_<A>.json) pins into this machine's area store, a test area's into
                                the sealed store: its maps and truth from their private datasets on the Hub (the
                                token: HF_TOKEN, owner decisions O48, O51), or its truth from a full MapLadder archive
                                (--dataset); draw draws its episodes there (``episode_draw``); check checks the area,
                                its files and its episodes (exit 1 on a failed check); --pin writes a new area's pins
                                into its manifest, from the archive of its version (--dataset, else the profile's
                                mapladder_archives)
  area rasters A [--pin]        a MapLadder area's comparison rasters (D8, ``area_rasters``) into its store: the frame
                                from its archive's capture and, outdoors, the band captured on the GPU from its Isaac
                                stage (free; the GPU lock, --wait-gpu [S]); --pin writes their pins into the scorer
                                config
  area upload-truth             a MapLadder version's truth to its private Hub dataset (``truth_upload``, the dataset
                                owner's): what it holds, or with --commit the commit and its tag
  route ROUTE [--json]          a route's profile (owner decision O48, ``route``): its area and dataset pin, each
                                level's row and pinned map, start, goal, request, L*, seed, success zones, walk cap,
                                the ladder's rungs and whether the area is prepared here; writes nothing; a route of
                                the test split is refused
  run --harness H --episode E   one episode; --mode dry-run (default, free) | placement (free, GPU) | full (paid:
                                needs --allow-model-calls, given only with the owner's approval of that run)
  gpu                           who holds the GPU lock
  isaac-trial --plan P          the evaluation side's Isaac smoke test / executor measurement on area C (free, GPU):
                                P = smoke | rig | executor | turnresp; arguments after -- go to the trial
  scenes list|check|fetch|prepare|probe|pack|unpack
                                the scene store: CARLA areas and NavVerse scenes (fetch needs HF_TOKEN; prepare
                                and probe use the GPU)
  followers [--json]            the followers (local planners) the evaluation side has, their constants and sources
  followtest [...]              the collision-off follower test (free; the isaac_go2 embodiment: --socket, GPU)
  probe-body [--body go2] [-- PROBE_ARGS]
                                measure a body on the probe course in Isaac Sim (free, GPU; writes records only)
  arrivals [--runs DIR ...] [--json]
                                every episode record under the folders (default: the profile's experiments/runs),
                                read only: declared and false arrivals per record and per harness, and whether each
                                record can be paired today (``arrivals``)
  sweep plan|run --harness H --episodes ID,..|@FILE --repeats N [run options]
                                many runs (harness x episode x repeat): plan prints them with an estimate; run starts
                                each as its own ./mapnav run, recorded in --manifest PATH, resumable; a paid sweep
                                needs --allow-model-calls, and --max-total-usd is an optional money stop (``sweep``)
  ladder plan|run --harness H --route ROUTE [--repeats N] [--rungs none,L0,..] [run options]
                                one route's map-ladder test: its rungs (no map: the blank map, then L0 to L4), only
                                the map and its parse changing between them, checked before anything starts; plan prints
                                them, the success rule, the caps, each map's provenance and an estimate; run starts each
                                as its own ./mapnav run, logged and resumable; a rung the system ended stops the ladder
                                for the owner, and the same command runs it again; a paid ladder needs
                                --allow-model-calls, and --max-total-usd is an optional money stop (``ladder``)
  plan FILE.yaml [--json] [RUN OPTIONS]
                                an experiment file (``experiment``, mapnav.experiment/1): its runs, each row's estimate
                                and every refusal, before any paid call; writes nothing
  run FILE.yaml [--allow-model-calls] [--max-total-usd X] [RUN OPTIONS]
                                the file's runs, resumable, its manifest and results table beside it; a comparison file
                                runs only when its sha256 is in experiments/APPROVED (owner decision R3)
  resume FILE.yaml ...          the same, refused when the file has not been run
  report FILE.yaml [--json]     per row: done, failed, not run and the cost so far, from its results table
  compare --runs DIR [--a M[/L] --b M[/L]] [--json]
                                the scored records' statistics per row, or a paired comparison (``compare_cli``)
  roles [--harness H] [--config FILE | --variant FILE] [--markdown | --latex]
                                what each role of each harness sees: its inputs, what it is shown per call, its tools
                                and its model, from the contracts and the resolved default configs (``config_cli``)
  config-schemas [--write]      check (or write) each harness's generated config schema, configs/schemas/config/v1/harnesses/
  new-harness NAME [--group G]  write the minimal files of a working harness from harnesses/reference/random_walk (G:
                                baselines, the default, reference or ours; a name unique across the groups), its
                                config schema and default config example (``new_harness``)
  conformance --harness H [--out DIR]
                                hold one harness to the framework's contract from outside it, no pin edited: its files,
                                contract, config schema, dry runs, the command contract and its hook's offline trips
                                (the core's conformance suite), the runner's readers, and one CPU episode through the
                                runner when it has no model role; one line per check, exit 0 conformant, 1 not
                                (``conformance``)
  view RUN [--out FILE] [--otlp FILE]
                                one static HTML page of a run (any harness): outcome, cost, the map with the true
                                trajectory, per step its views, model calls and tool calls; --otlp writes its spans as
                                OTLP/JSON (``view``)
  replay RUN --tools-only [--out FILE]
                                a mip_nav run's recorded tool calls as a script for MIP's scripted endpoint: its world
                                side replayed at no cost (``replay``)

run options: --setting S, --purpose comparison|diagnostic (default comparison), --body B (data/robots/bodies/; default
the execution rung's body, else point), --execution-rung E (E0..E3, mapnav_eval.sim.execution: a body and its
follower; E2's follower makes it diagnostic only), --told-robot R (a robot of ./mapnav robots: what the method is told
it has, its card for a harness taking robot_card; default the executed body), --world FILE (a world rung,
mapnav.world/1, applied by the simulator server; default W0, the area as mapped; told, executed and the rung's sha256
join the row identity), --rig NAME|FILE (the camera rig: a shipped rig of mapnav_eval/sim/rigs/ or a mapnav.rig/1 file; default the
body's: centre for the point, else default, today's four cameras; every role's camera option,
--option <role>_cameras=all|ID,ID.., is checked against it
before the run folder exists; its rig_sha256 joins the row identity, so rows on different rigs never mix), --plugin MODULE (an evaluation-side plug-in that registers a body), --method-plugin MODULE (a method plug-in
that registers a perception model family: imported by the runner before it checks the semantics, given to the method
as --plugin MODULE with its folder on the method's PYTHONPATH), --model ROLE=MODEL, --backend ROLE=BACKEND (a frontier
role's CLI, a decision role's provider), --effort ROLE=EFFORT, --executable ROLE=PATH, --budgets JSON, --caps JSON
(the benchmark caps the run changes; by default the cap table's, mapnav_eval.run_config.table_caps: COMPARISON_CAPS
and the episode's walk cap), --option KEY=VALUE,
--model-timeout-s S, --watchdog-stall-s S, --start-override FILE (setting U), --rerun-of RUN_FOLDER (the one re-run of
a class-D episode: refused unless that run is a finalized class-D run of the same harness, episode, setting, repeat,
row identity and cap table that is not a re-run and was not re-run already; the new record carries outcome.rerun and
outcome.supersedes, which pairing reads: ``reruns``), --name RUN_NAME, --repeat K (the repeat
index, a whole number from 0, default 0: the record's ids.repeat and part of the default run name
<episode>-r<K>-<UTC stamp>; every repeat resets the simulator with the episode row's same seed, so the simulator's
noise is the same and repeats measure the method's own variation), --wait-gpu [SECONDS] (default: refuse when every
GPU slot is held), --sim isaac|kinematic (default isaac; kinematic: a diagnostic run on the CPU kinematic world, flat
ground or --kinematic-world FILE, its record labelled "cpu kinematic world" and never compared), --machine PROFILE, --inputs DIR, --config FILE (a full mapnav.harness_config/1) and --variant FILE (a
variant over it): the harness's config is its defaults, then the config file, then the variant, then the flags above
(C9: config.resolved.json in the run folder, its config_sha256 in report.json; without a file, today's flags build the
same command).

The method under test is a harness (owner, 2026-10-21): the old words, the command ``designs`` and run's ``--design``,
are refused with a pointer to the new one, never read as it.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys

from .exits import say_refused
from .paths import use_repository

# The words the runner retired (owner, 2026-10-21) and the word each became: commands, and each command's flags.
RETIRED_COMMANDS = {"designs": "harnesses"}
RETIRED_FLAGS = {"run": {"--design": "--harness"}}


def retired_word(argv) -> str | None:
    """The refusal of a retired command or flag in ``argv`` (one line naming the new word), or None."""
    if not argv:
        return None
    command = argv[0]
    if command in RETIRED_COMMANDS:
        return f"the command {command} is retired: use ./mapnav {RETIRED_COMMANDS[command]}"
    for token in argv[1:]:
        flag = token.split("=", 1)[0]
        new = RETIRED_FLAGS.get(command, {}).get(flag)
        if new is not None:
            return f"{command} {flag} is retired: use {new} (./mapnav {command} {new} <name> ...)"
    return None


def _pairs(values, what):
    out = {}
    for value in values or []:
        key, sep, rest = value.partition("=")
        if not sep or not key:
            raise ValueError(f"--{what} takes KEY=VALUE, not {value!r}")
        out[key] = rest
    return out


def _json_object(text: str, flag: str):
    try:
        return json.loads(text)
    except ValueError as exc:
        raise ValueError(f"{flag} is not a JSON object: {exc}") from None


def _models(args) -> dict:
    out = {}
    for field, values in (("model", args.model), ("backend", args.backend), ("effort", args.effort)):
        for role, value in _pairs(values, field).items():
            out.setdefault(role, {})[field] = value
    return out


def build_parser():
    """The runner's parser (every command's); ValueError when two harnesses share a name."""
    from . import (areas, compare_cli, conformance, config_cli, designs, episode, experiment, followers_cli,
                   isaac_trial, ladder, models_cli, new_harness, parse_map_cli, replay, robots, route, scenes_cli, sweep,
                   view)
    from .exits import RefusingParser

    # every subcommand's parser is a RefusingParser too: a flag only as written, an argument error refused in one line
    parser = RefusingParser(prog="python -m mapnav_runner", description=__doc__.splitlines()[0])
    sub = parser.add_subparsers(dest="command", required=True)
    sub.add_parser("harnesses")
    for name in ("doctor", "plugins"):
        p = sub.add_parser(name)
        p.add_argument("--json", action="store_true")
        if name == "doctor":
            p.add_argument("--machine")
    sub.add_parser("robots")
    p = sub.add_parser("machine")
    p.add_argument("--machine")
    p.add_argument("--harness", choices=sorted(designs.DESIGNS_BY_NAME))   # what this harness's full run needs
    p = sub.add_parser("decision-models")
    p.add_argument("--json", action="store_true")
    p.add_argument("--machine")
    p = sub.add_parser("inputs")
    p.add_argument("--area", required=True)
    p.add_argument("--force", action="store_true")
    p.add_argument("--root")
    p.add_argument("--semantics", metavar="FILE")
    p.add_argument("--method-plugin", action="append", default=[], metavar="MODULE")
    p.add_argument("--machine")
    p = sub.add_parser("episodes")
    p.add_argument("--area", required=True)
    p.add_argument("--level")
    p.add_argument("--machine")
    p.add_argument("--inputs")
    p = sub.add_parser("run")
    p.add_argument("--harness", required=True, choices=sorted(designs.DESIGNS_BY_NAME))
    p.add_argument("--episode", required=True)
    p.add_argument("--mode", default="dry-run", choices=episode.MODES)
    p.add_argument("--setting")
    p.add_argument("--purpose", default="comparison", choices=episode.PURPOSES)
    p.add_argument("--body")        # default: the execution rung's, else DEFAULT_RUN_BODY; checked once the plug-ins load
    p.add_argument("--told-robot", metavar="ROBOT")      # the robot the method is told it has (default: the body)
    p.add_argument("--execution-rung", metavar="E")      # mapnav_eval.sim.execution: E0.., a body and its follower
    p.add_argument("--world", metavar="FILE")            # a world rung (mapnav.world/1); default W0, as mapped
    p.add_argument("--weather", metavar="NAME[,KEY=V]")    # a weather condition (sim.weather); default today's light
    p.add_argument("--rig", metavar="NAME|FILE")          # the camera rig (mapnav_eval.sim.rig; default: the body's)
    p.add_argument("--plugin", action="append", default=[], metavar="MODULE")
    p.add_argument("--method-plugin", action="append", default=[], metavar="MODULE")
    p.add_argument("--name")
    p.add_argument("--repeat", type=int, default=0, metavar="K",
                   help="the repeat index (0, 1, ...): repeats reuse the episode row's seed, so the simulator's noise "
                        "is the same and they measure the method's own variation")
    p.add_argument("--model", action="append", metavar="ROLE=MODEL")
    p.add_argument("--backend", action="append", metavar="ROLE=BACKEND")
    p.add_argument("--effort", action="append", metavar="ROLE=EFFORT")
    p.add_argument("--executable", action="append", metavar="ROLE=PATH")
    p.add_argument("--budgets", default="{}")
    p.add_argument("--caps", default="{}", metavar="JSON")
    p.add_argument("--option", action="append", metavar="KEY=VALUE")
    p.add_argument("--model-timeout-s", type=float)       # absent: the config's (default DEFAULT_MODEL_TIMEOUT_S)
    p.add_argument("--config", metavar="FILE")            # a full mapnav.harness_config/1 (C9)
    p.add_argument("--variant", metavar="FILE")           # a variant file over it
    p.add_argument("--watchdog-stall-s", type=float, default=episode.WATCHDOG_STALL_S)
    p.add_argument("--start-override")
    p.add_argument("--rerun-of", metavar="RUN_FOLDER")     # the one re-run of a class-D episode (reruns)
    p.add_argument("--wait-gpu", nargs="?", type=float, const=-1.0, default=0.0, metavar="SECONDS")
    p.add_argument("--allow-model-calls", action="store_true")
    p.add_argument("--sim", default="isaac", choices=episode.SIMS)
    p.add_argument("--kinematic-world", metavar="FILE")
    p.add_argument("--machine")
    p.add_argument("--inputs")
    p = sub.add_parser("gpu")
    p.add_argument("--machine")
    p = sub.add_parser("arrivals")
    p.add_argument("--runs", nargs="+", action="extend", metavar="DIR")
    p.add_argument("--json", action="store_true")
    p.add_argument("--machine")
    p = sub.add_parser("isaac-trial")
    p.add_argument("--plan", required=True, choices=isaac_trial.PLANS)
    p.add_argument("--out")
    p.add_argument("--wait-gpu", nargs="?", type=float, const=-1.0, default=0.0, metavar="SECONDS")
    p.add_argument("--machine")
    p.add_argument("trial_args", nargs=argparse.REMAINDER)
    models_cli.add_parser(sub)
    parse_map_cli.add_parser(sub)
    scenes_cli.add_parser(sub)
    followers_cli.add_parsers(sub)
    sweep.add_parser(sub)
    experiment.add_parsers(sub)
    ladder.add_parser(sub)
    compare_cli.add_parser(sub)
    config_cli.add_parsers(sub)
    new_harness.add_parser(sub)
    conformance.add_parser(sub)
    areas.add_parser(sub)
    route.add_parser(sub)
    view.add_parser(sub)
    replay.add_parser(sub)
    return parser


def spec_from_args(args, machine):
    """The RunSpec of parsed ``run`` arguments (``episode.make_spec``); ValueError (Refused) for a request it
    refuses. The sweep resolves its runs' config through it too."""
    from . import episode
    return episode.make_spec(
        args.harness, args.episode, machine, run_name=args.name, setting=args.setting, purpose=args.purpose,
        mode=args.mode, models=_models(args), budgets=_json_object(args.budgets, "--budgets"),
        caps=_json_object(args.caps, "--caps"),
        options=_pairs(args.option, "option"), executables=_pairs(args.executable, "executable") or None,
        model_timeout_s=args.model_timeout_s, watchdog_stall_s=args.watchdog_stall_s,
        start_override=args.start_override, body=args.body, plugins=args.plugin,
        method_plugins=args.method_plugin, repeat=args.repeat,
        config=episode.read_config_file(args.config, "--config"),
        variant=episode.read_config_file(args.variant, "--variant"), rig=args.rig, rerun_of=args.rerun_of,
        sim=args.sim, told_robot=args.told_robot, execution_rung=args.execution_rung, world=args.world,
        weather=args.weather)


def kinematic_sim(args):
    """The CPU world ``--kinematic-world FILE`` names (``episode.Sim.kinematic``), None without it (a ``--sim
    kinematic`` run then gets the flat world, ``episode.FLAT_WORLD``); Refused for the flag without ``--sim
    kinematic`` or a file that is not there."""
    from . import episode
    if args.kinematic_world is None:
        return None
    if args.sim != "kinematic":
        raise episode.Refused("SIM_MISMATCH: --kinematic-world names a CPU world, which only a --sim kinematic run "
                              "uses; add --sim kinematic --purpose diagnostic, or drop --kinematic-world")
    world = Path(args.kinematic_world)
    if not world.is_file():
        raise episode.Refused(f"KINEMATIC_WORLD_MISSING: --kinematic-world {world} is not a file; give a kinematic "
                              "world (mapnav_eval.sim.kinematic: solids on a flat ground) or drop the flag")
    return episode.Sim.kinematic(world)


def run_spec(run_argv, machine):
    """The RunSpec ``./mapnav run <run_argv>`` would run (nothing is started); ValueError for one it refuses."""
    return spec_from_args(build_parser().parse_args(["run", *run_argv]), machine)


def main(argv=None) -> int:
    use_repository()
    argv = sys.argv[1:] if argv is None else list(argv)
    retired = retired_word(argv)
    if retired is not None:                       # an old word: refused, never read as the new one
        return say_refused(retired)
    try:                                          # two harnesses of one name: refused before any command
        from . import (arrivals, compare_cli, conformance, config_cli, designs, episode, followers_cli, gpu, inputs,
                       isaac_trial, ladder, machine as machine_mod, models_cli, new_harness, parse_map_cli, robots,
                       scenes_cli, sweep)
        parser = build_parser()
    except ValueError as exc:
        return say_refused(exc)
    from . import experiment
    run_options = []
    if argv[:1] == ["run"] and len(argv) > 1 and experiment.is_experiment_file(argv[1]):   # run FILE.yaml
        args, run_options = experiment.parse_run(argv[1:])
        args.command = "experiment"
    elif argv[:1] in (["sweep"], ["ladder"], ["plan"], ["resume"]):   # their other arguments are run options
        args, run_options = parser.parse_known_args(argv)
    else:
        args = parser.parse_args(argv)
    if args.command in ("plan", "resume", "report"):
        args.experiment_command, args.command = args.command, "experiment"

    if args.command == "harnesses":
        try:                                      # each harness describes itself in a process of its own
            described = [d.describe() for d in designs.DESIGNS_BY_NAME.values()]
        except ValueError as exc:
            return say_refused(exc)
        print(json.dumps(described, indent=2, default=str))
        return 0
    if args.command in config_cli.COMMANDS:
        try:
            return config_cli.main(args)
        except ValueError as exc:
            return say_refused(exc)
    if args.command == "robots":
        print(json.dumps(robots.describe(), indent=2))
        return 0
    if args.command == "plugins":
        from mapnav_eval import extensions
        try:
            listed = extensions.describe()
        except extensions.PluginError as exc:
            return say_refused(exc)
        if args.json:
            print(json.dumps(listed, indent=2))
        else:
            unused = {extensions.group_of(kind) for kind in extensions.LISTED_ONLY}
            for group, found in listed.items():
                print(f"{group}: " + (", ".join(f"{p['name']} ({p['distribution']} {p['version']}, "
                                                f"{p['sha256'][:12]})" for p in found) or "none")
                      + (" [listed only: no registry reads this group yet, so these are not used]"
                         if found and group in unused else ""))
        return 0
    if args.command == "compare":
        return compare_cli.run(args)
    if args.command == new_harness.COMMAND:     # neither reads the machine profile
        return new_harness.run(args)
    if args.command == conformance.COMMAND:
        return conformance.run(args)
    from . import replay, view
    if args.command == view.COMMAND:            # neither reads the machine profile: they read one run folder
        return view.run(args)
    if args.command == replay.COMMAND:
        return replay.run(args)
    try:
        machine = machine_mod.load(args.machine)
    except (OSError, ValueError) as exc:          # a named profile that is missing, unreadable or malformed
        if args.command == "doctor":              # diagnosed, not refused: the other checks still run
            from . import doctor
            return doctor.run(args, None, profile_error=str(exc))
        return say_refused(exc)
    from . import areas, route
    areas.use_machine(machine)                    # the profile whose area stores the truth reader reads
    if args.command == areas.COMMAND:
        from . import area_families
        return area_families.run(args, machine)
    if args.command == route.COMMAND:
        return route.run(args, machine)
    if args.command == "doctor":
        from . import doctor
        return doctor.run(args, machine)
    if args.command == "machine":
        try:                    # a full run's needs: every harness's default decision providers, or one harness's own
            needs = ({"backends": [], "providers": designs.default_providers()} if args.harness is None
                     else designs.full_run_needs(designs.get(args.harness)))
        except ValueError as exc:
            return say_refused(exc)
        described = machine.describe(needs["providers"], needs["backends"])
        print(json.dumps(described if args.harness is None else {"harness": args.harness, "full_run_needs": needs,
                                                                 **described}, indent=2))
        return 0
    if args.command == "decision-models":
        try:                                      # each harness's default decision models, from its own contract
            rows = designs.decision_models(machine)
        except ValueError as exc:
            return say_refused(exc)
        if args.json:
            print(json.dumps(rows, indent=2))
        else:
            for r in rows:
                key = r["key_file"] or "no key file named in the machine profile"
                print(f"{r['model']}  provider {r['provider']}  key {key}"
                      f"{'' if r['key_file'] is None else (' (present)' if r['key_file_present'] else ' (missing)')}")
                print(f"    default for: {', '.join(r['default_for']) or 'no role yet'}")
                print(f"    {r['note']}")
        return 0
    if args.command == "sweep":
        return sweep.main(args, run_options, machine)
    if args.command == "experiment":
        return experiment.run(args, run_options, machine)
    if args.command == "ladder":
        return ladder.main(args, run_options, machine)
    if args.command == "gpu":
        print(json.dumps(gpu.status(machine.lock_path(), machine.gpu_slots), indent=2))
        return 0
    if args.command == "arrivals":
        return arrivals.run([Path(d) for d in args.runs] if args.runs else [machine.experiments / "runs"],
                            as_json=args.json)
    if args.command == models_cli.COMMAND:
        return models_cli.run(args, machine)
    if args.command == parse_map_cli.COMMAND:
        return parse_map_cli.run(args, machine)
    if args.command == "scenes":
        return scenes_cli.run(args, machine)
    if args.command in followers_cli.COMMANDS:
        return followers_cli.run(args, machine)
    if args.command == "isaac-trial":
        extra = args.trial_args[1:] if args.trial_args[:1] == ["--"] else args.trial_args
        return isaac_trial.run(machine, args.plan, out=Path(args.out) if args.out else None,
                               wait_gpu_s=None if args.wait_gpu < 0 else args.wait_gpu, extra=extra)
    if args.command == "inputs":
        try:                                      # the method plug-ins first: the build checks the semantics
            loaded = episode.load_method_plugins(args.method_plugin)
            record = inputs.build(args.area, machine, root=Path(args.root) if args.root else None, force=args.force,
                                  method_plugins=loaded, semantics=models_cli.config_path(args.semantics))
        except (FileExistsError, PermissionError, ValueError) as exc:     # built already (--force rebuilds), a
            return say_refused(exc)                                     # file it may not read, a failed check
        print(json.dumps({k: record.get(k) for k in ("area", "levels", "unparsed_levels", "refused_levels",
                                                     "map_only_levels", "checks", "missing_method_inputs")}
                         | {"semantics": record["sources"].get("semantics")}, indent=2))
        return 0
    if args.command == "episodes":
        try:
            built = inputs.load(args.area, machine, Path(args.inputs) if args.inputs else None)
        except (FileNotFoundError, ValueError) as exc:    # not built yet, changed or stale
            return say_refused(exc)
        index = json.loads((built.root / "eval_only" / "episodes_index.json").read_text())
        for level, rows in sorted(index["levels"].items()):
            if args.level in (None, level):
                for r in rows:
                    print(f"{r['episode_id']}  {r['ref_length_m'] or 0:7.1f} m  {r['goal']!r}: {r['request']}")
        return 0
    try:                                          # Refused, a malformed --budgets or --caps, a bad KEY=VALUE
        spec = spec_from_args(args, machine)
    except ValueError as exc:
        return say_refused(exc)
    try:                                          # a refusal comes before anything starts; a failure after is a run's
        return episode.execute(spec, machine, allow_model_calls=args.allow_model_calls,
                               wait_gpu_s=None if args.wait_gpu < 0 else args.wait_gpu,
                               inputs_root=Path(args.inputs) if args.inputs else None,
                               sim=kinematic_sim(args))
    except episode.Refused as exc:
        return say_refused(exc)


if __name__ == "__main__":
    sys.exit(main())
