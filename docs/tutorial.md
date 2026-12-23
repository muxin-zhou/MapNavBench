# Tutorial: write a harness, run it on the CPU world, read its trace

This takes about ten minutes and costs nothing: no model is called, no GPU and no Isaac Sim are used. You will

1. scaffold a new harness from the reference lower bound,
2. replace its policy with your own (about ten lines) and its one test that describes the old policy,
3. hold it to the framework's contract, which also runs one whole episode through the runner on the CPU world,
4. open the run as one HTML page and read its records.

Every command below is run, in this order, by `framework/runner/tests/test_tutorial.py` on a copy of the checkout,
so the tutorial cannot drift from the code. Run them from the repository root, after `scripts/setup.sh`.

## 1. Scaffold

```sh
source .venv/bin/activate
./mapnav new-harness forward_walk --group reference
```

`new-harness` copies `harnesses/reference/random_walk` under the new name (`mapnav_runner.new_harness`): a contract
(`src/forward_walk/cli.py`, `CONTRACT`), a trip (`src/forward_walk/trip.py`), its tests, its conformance hook
(`tests/conformance.py`), and its generated config schema and example under `configs/schemas/config/v1/`. No
framework pin is edited to add a harness. The contract declares what the harness reads and which model roles it has
(none here), and that is what the runner checks every run against (docs/architecture.md, "Packages and their seams":
the agent-core row's `Contract`).

## 2. Write the policy

The scaffold is a seeded random walk: each step one of `forward`, `turn_left`, `turn_right`, `stop`, drawn uniformly.
Make it lean forward. In `harnesses/reference/forward_walk/src/forward_walk/trip.py`, replace the function `actions`
with:

<!-- tutorial: replace harnesses/reference/forward_walk/src/forward_walk/trip.py from "def actions(seed: int):" to "\n\n\nclass " -->
```python
WEIGHTS = (0.7, 0.1, 0.1, 0.1)      # forward, turn_left, turn_right, stop: lean forward, cover more ground


def actions(seed: int):
    """The endless action sequence of a seed: forward with probability 0.7, each turn and the stop with 0.1. Only
    ``random.Random(seed)`` draws, so a seed gives the same actions everywhere."""
    rng = random.Random(seed)
    while True:
        yield rng.choices(ACTIONS, WEIGHTS)[0]
```

The trip around it stays as it was: it captures the views through the shared point controller
(`mapnav_toolkit.controller`), executes each action, writes one event row per action to `events.jsonl`
(`mapnav.events/1`), and declares arrival on `stop`. A harness with a model would ask its model here instead
(mip_nav's trip, `harnesses/ours/mip_nav`).

One of the scaffold's tests describes the uniform walk, so it now fails. In
`harnesses/reference/forward_walk/tests/test_trip_offline.py`, replace the test
`test_the_actions_are_uniform_and_reproducible_from_the_seed` with one for your policy:

<!-- tutorial: replace harnesses/reference/forward_walk/tests/test_trip_offline.py from "def test_the_actions_are_uniform_and_reproducible_from_the_seed():" to "\n\n\ndef " -->
```python
def test_the_actions_follow_the_seed_and_lean_forward():
    drawn = list(islice(actions(SEED), 4000))
    assert drawn == list(islice(actions(SEED), 4000)) and drawn != list(islice(actions(SEED + 1), 4000))
    counts = Counter(drawn)
    assert set(counts) == set(ACTIONS) and abs(counts["forward"] / 4000 - 0.7) < 0.03
```

Run the harness's own suite. Its offline trips run the real trip and controller over the toolkit's fake box world:

```sh
(cd harnesses/reference/forward_walk && python -B -m pytest -q -p no:cacheprovider tests)
```

## 3. Hold it to the contract, and run one episode on the CPU world

```sh
./mapnav conformance --harness forward_walk --out ../forward_walk_work
```

Each line is one check (`mapnav_runner.conformance`): its files, its contract, its config schema, a dry run per
setting, its own suite through the framework's conformance suite (event format, arrival contract, channels), the
runner's readers over its trips, and last, `runner trip`: one whole episode of area C (`area_C-L2-dev-0029`, setting
K) through the runner's pipeline on the CPU kinematic world, with stand-in perception models. Exit 0 and the last
line `forward_walk: conformant` mean the harness can be run like every other one.

The conformance run uses stand-in perception because the shared controller reads the views through local semantic
models (torch), which neither the offline venv nor the method's environment `.venv-method` installs. A run of your own
through `./mapnav run --sim kinematic --purpose diagnostic --mode full` has no stand-ins: it needs those models on the
machine and a machine profile whose `method_python` names an environment that holds the perception stack
(`configs/requirements/requirements-perception.txt`, and no package of this workspace), and `./mapnav models` lists
what is missing. Such a run is free (no model role); what it ends with on a machine without the models is not
checked here.

## 4. Read the trace

```sh
./mapnav view ../forward_walk_work/experiments/runs/forward_walk/conformance
```

That writes `conformance.view.html` beside the run folder (never inside it: the run is sealed by its
`manifest.json`). It is one static page with no script and no outside link: the outcome, the cost (zero calls), the
map with the true trajectory, and per step the views and the actions.

The records themselves, in the run folder:

```sh
RUN=../forward_walk_work/experiments/runs/forward_walk/conformance
python -c "import json, sys; [print(e['seq'], e['kind'], e.get('phase') or '', (e.get('data') or {}).get('action') or '') for e in map(json.loads, open(sys.argv[1]))]" $RUN/method/events.jsonl
head -n 2 $RUN/evaluation/trace/trajectory.jsonl
python -c "import json, sys; r = json.load(open(sys.argv[1])); print(r['status'], r['evaluation']['end_reason'], r['evaluation']['path_length_m'], r['evaluation']['success'])" $RUN/report.json
```

- `method/` is what the method wrote: `events.jsonl` (`trip_start`, an `action` start and end per action,
  `arrival_declared`, `trip_end`), `result.json`, its ledger.
- `evaluation/` is the evaluation side, which the method never saw while it ran: the true trajectory
  (`trace/trajectory.jsonl`), the episode's truth, the scorer's record (`episode_record.json`).
- `report.json` is the runner's verdict: the status (`COMPLETED`), the row identity, the events check, the leak scan
  and the score. A random policy almost never succeeds; a stop far from the goal is scored as a false arrival.

## Clean up

```sh
rm -rf harnesses/reference/forward_walk ../forward_walk_work configs/schemas/config/v1/harnesses/forward_walk.schema.json configs/schemas/config/v1/examples/forward_walk.resolved.json
```

## Next

- To keep the harness instead: add its folder to the workspace members of the root `pyproject.toml` and run
  `uv lock`, and its `tests` folder to that file's `testpaths` and to `scripts/run_suites.sh`'s `SUITES`.
- Give the harness a model: add a role to its `CONTRACT` and a seat (`mapnav_agent.seats`), and stub the role in its
  conformance hook so its offline trips stay free. A full run with a model role is paid.
- Give mip_nav a new tool: one `ToolSpec` and its handler in `mapnav_agent.tools.REGISTRY`, plus a MIP tool module and
  an env verb, held to the registry by `harnesses/ours/mip_nav/tests/test_mip_code.py`.
