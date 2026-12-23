# Architecture

MapNavBench is two sides and a runner between them. The **method side** is the harness under test, which sees only
what a robot would: the raw map, the request, its sensors and its odometry. The **evaluation side** holds the
simulator, the robot bodies, the truth and the one scorer. The **runner** (`./mapnav`) plans a run, starts both
sides, watches the method, checks its records and scores it, the same way for every harness. Every seam between
them is one typed protocol (the table below lists them).

```
                    experiments/<name>.yaml (mapnav.experiment/1)          machine profile (machine.json)
                                    |                                              |
                                    v                                              v
 +------------------------------ runner: mapnav_runner (./mapnav) ------------------------------------------+
 |  plan -> lease a server -> start check -> spawn -> supervise -> post-run checks -> score -> seal          |
 |  (pipeline.py)   (lease.py)  (start_check.py) (spawn.py, sandbox.py) (supervise.py) (post_checks.py)      |
 +------+------------------------------------------+-------------------------------------------+-----------+
        | command line (mapnav_agent.command)      | server launch, tokens by pipe              | reads after
        | + inputs/ (map, request, card)           v                                            | the method exits
        v                               +--- evaluation side: mapnav_eval ----+                 v
 +-- method side (sandbox L0 or L1) --+ |  simulator server (sim.server)      |   run folder: method/ events.jsonl,
 |  harness: mip_nav | ideal_reader | | |   backends: isaac51, kinematic      |   result.json; evaluation/ truth,
 |    oracle_route | random_walk      | |   bodies, execution and world rungs |   trajectory, episode_record.json;
 |  agent core: mapnav_agent          | |   rigs and sensors, followers       |   report.json; manifest.json
 |   (contract, seats, tools, events) |<-->  typed RPC (sim.rpc): the eval    |
 |  toolkit: mapnav_toolkit           | |   client is all the method imports  |   scorer: mapnav_eval.score
 |   (controller, perception, cards)  | |  truth, warp, scorer (never sent)   |   (metrics, goals, row identity)
 +------------------------------------+ +-------------------------------------+
```

## Packages and their seams

Each package is a uv workspace member; the seam named here is the one thing other code holds it by.

| Package | What it is | Its seam |
|---|---|---|
| `framework/agent` (`mapnav_agent`) | the agent core every harness builds on | **`Contract`** (`config.py`): what a harness declares once: settings, inputs, roles, options, what it reads (`reads`), its prompts; the runner asks it as a process (`describe`). **Seats** (`seats/`): every way a harness reaches a model is a registered seat with one `mapnav.seat/1` record and one price table. **Tools** (`tools.py`): one `ToolSpec` per tool, a request is `{tool, args}` checked against its JSON Schema. **Events** (`events.py`): the `mapnav.events/1` log, each row with its OpenTelemetry span (`event_spans.py`). **Command** (`command.py`): one command line for every harness |
| `framework/toolkit` (`mapnav_toolkit`) | robot-facing method code with no model in it | the point controller (`controller.PointController`), perception families (`semantic_families`, a registry plug-ins extend), the robot card (`robot_card`, `mapnav.robot_card/1`), the method's own map parse and its cache (`map_parse`), routes over a topology (`topo`, `routes`) |
| `framework/eval` (`mapnav_eval`) | the referee | **The eval client** (`layers.CLIENT_API`: `sim.client`, `sim.api`, `hashing`, `root`, `extensions`): all method code may import. **Backends** (`sim.backends`: `BackendSpec` with capability flags per body). **Ladders**: execution rungs (`sim.execution`), world rungs (`sim.world`, `mapnav.world/1`). **Sensors** (`sim.sensors`, `mapnav.rig/2`: kinds, channels, privilege). **Bodies** (`sim.bodies.BodySpec`) and followers. **Scorer** (`score`): the metric registry (`score.metrics.Metric`), goal trees (`mapnav.goal/1`), failure reasons, row identity, pairing. **Plug-ins** (`extensions`: entry-point groups `map2world.<kind>`) |
| `framework/runner` (`mapnav_runner`) | `./mapnav` and what evaluation tools share | **The pipeline** (`pipeline.py`: one `Episode` state, one function per stage, registered post-run checks in `post_checks.CHECKS`). **Server pools** (`lease.ServerPool`: `ColdPool`; `WarmPool` built, refused until admitted). **Sandbox** (`sandbox.py`: level L0 or L1, recorded). **Experiment files** (`experiment.py`), sweeps, compare, view, replay, doctor, the machine profile (`machine.py`) |
| `framework/plugins` | method plug-ins a run names | `mapnav_yolo_world` (opt-in; it calls AGPL-3.0 software, `THIRD_PARTY_NOTICES.md` section 10), a perception family |
| `framework/mapladder` | the MapLadder kit | self-contained: imports nothing of the framework |
| `harnesses/ours/mip_nav` | our harness: MIP run inside the framework | MIP's own loop in MIP's own interpreter; the model calls `observe` and `step` over MIP's MCP bridge; MIP's seats bridged into the seat record |
| `harnesses/reference/*` | `ideal_reader` (the map read perfectly by fixed rules), `oracle_route` (upper bound), `random_walk` (chance) | no model |

The layers point one way: harnesses may import the agent core, the toolkit and the eval client; the agent core
imports no harness and not the runner; the toolkit imports no agent core; mapnav_eval imports nothing above it; the
runner takes a short, tested list from the agent core and never imports a harness.

## One run

1. **Plan** (`episode.plan`): resolve the harness's contract, the episode row, the inputs, the robot told and
   executed, the execution and world rungs, the rig, the caps and the row identity; refuse anything that cannot run
   before a server starts (each refusal a code, the problem and the fix).
2. **Lease** a simulator server for the episode (`lease`), on the GPU semaphore (`gpu.Semaphore`), or on the CPU for
   `--sim kinematic` (a diagnostic run, never compared).
3. **Start check** (`start_check`): placement, the server's loaded identity, the installed plug-ins.
4. **Spawn** the method (`spawn`, `sandbox`): in `method/`, with a scrubbed environment, the evaluation side kept
   outside the run folder, and only the staged eval client of mapnav_eval on its path (`layers.cached_client`; an
   evaluator import fails with `EVAL_CLIENT_ONLY`); under bubblewrap at L1, which mounts that same tree. The method's
   interpreter is the machine's `method_python` (default: the checkout's `.venv-method`, which `scripts/setup.sh`
   builds with no workspace package); before a full run's folder exists `execute` starts it once with the method's own
   environment and PYTHONPATH and asks whether it finds the runner, an evaluator module or another harness
   (`spawn.method_interpreter`, report.json `sandbox.method_interpreter`): a comparison run that finds any is refused
   `METHOD_PATH_LEAK`, a diagnostic one warned.
5. **Supervise** (`supervise`): the live start gate of setting U, the watchdog, the caps.
6. **Post-run checks** (`post_checks`): the events check, the leak scan, the picture trace, the channel reads.
7. **Score** (`episode_record`, `mapnav_eval.score`): the true trace against the episode's truth; success, SPL,
   progress and the rest of the metric registry; a failure reason.
8. **Seal** (`seal`): `report.json` and `manifest.json`; a run changed after its seal is refused by `./mapnav compare` and
   `./mapnav arrivals`; a library reader must call `run_manifest.verify` itself.

## Where to read next

- docs/tutorial.md: a harness written, run on the CPU world and read, in ten minutes.
