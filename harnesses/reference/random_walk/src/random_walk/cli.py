"""`python -m random_walk navigate`: one trip of the reference lower bound (the runner launches it, in setting U or
K); `python -m random_walk budgets`: the budget defaults as JSON (`--check JSON` resolves an override or refuses it);
`python -m random_walk describe`: its command contract, CONTRACT, as JSON.

It calls no model: its contract declares no role, so it needs only `--execute` (it takes `--allow-model-calls`, which
authorizes nothing here), no provider key and no CLI. It reads no truth. Its one input beyond the shared ones is the
run's seed (`--seed`: the runner gives the episode row's public seed at repeat 0 and a derivation of it and the repeat index
otherwise, `mapnav_runner.episode.method_seed`); in setting
K it takes the start pose on the map too, and uses it no more than the map or the request. Its contract declares it
map-free (`map_free`), so in setting U the runner records the start check as not applicable, as for every harness that
reads no map (MAINTAINING.md rule 7.6). The point
controller walks with its own bounds (mapnav_toolkit.controller.WalkLimits) and the model-free stop rule as its blocked
check (mapnav_toolkit.blocked_check.RuleBlockedCheck).

The flags, refusals, messages and exit status are every harness's (mapnav_agent.command): 0 declared arrival, 1 the
trip ended otherwise, 2 refused / setup error, 130 interrupted.
"""
from __future__ import annotations

from mapnav_agent.command import closed_on_error, main as run_command, map_reading, preflight
from mapnav_agent.config import Contract, ledger_limits as limits_of

from .trip import RandomWalkBudgets

SUMMARY_KEYS = ("termination", "declared_arrival", "seed", "action_counts", "walked_m", "wall_s")
CONTRACT = Contract(
    package="random_walk",
    summary="reference lower bound: a seeded random walk (forward, turn left, turn right, stop) under the shared "
            "point controller's own steps; no model, no truth (harnesses/reference/random_walk/README.md)",
    settings=("U", "K"), inputs=("start_pose_map", "seed"), roles=(), budgets_class=RandomWalkBudgets, prompts=None,
    map_free=True,    # no model: no prompt set; it reads no map, so setting U has no start check (mapnav_runner.gate)
    reads_map_parse=False)    # nor a parse of it: its map-reading stage reads none


def ledger_limits(budgets: RandomWalkBudgets, caps=None):
    """The run ledger's limits (the one place they are made): under the run's benchmark caps (``--caps``,
    ``mapnav_agent.config.Caps``) the caps' wall time, distance (none for a null walk cap, the runner's), model calls
    and cost, without caps (a hand run) the ledger's defaults; its action and capture counts from this harness's
    budgets, raised so that the ledger never ends a trip before the action budget does (an action is at most two
    executor actions and two captures: a turn and a step). The trip's wall check uses the same max_wall_s."""
    from mapnav_toolkit.runtime import BudgetLimits
    defaults = BudgetLimits()
    return limits_of(caps, max_actions=max(defaults.max_actions, 2 * budgets.max_actions),
                     max_captures=max(defaults.max_captures, 2 * budgets.max_actions))


def navigate(args) -> dict:
    checked = preflight(args, CONTRACT)
    reading = map_reading(args, CONTRACT)     # its own map-reading stage (P24): none here; a scaffold reads its parse by default
    records, budgets = checked["records"], checked["budgets"]
    records.mkdir(parents=True, exist_ok=True)
    if reading.parse is not None:             # a harness that reads a parse records which one (a scaffold, by default)
        reading.parse.write_record(records)
    from mapnav_toolkit.blocked_check import STOP, RuleBlockedCheck
    from mapnav_toolkit.controller import WalkLimits, connect
    from mapnav_toolkit.runtime import Ledger
    from .trip import RandomWalkTrip
    limits_run = ledger_limits(budgets, checked["caps"])
    ledger = Ledger(limits_run, records / "ledger")
    limits = WalkLimits()
    with closed_on_error():
        executor = connect(checked["adapter_config"], ledger=ledger, checker=RuleBlockedCheck(STOP), limits=limits,
                           records_dir=str(records / "execution"))
    trip = RandomWalkTrip(seed=checked["seed"], executor=executor, trip_dir=records, budgets=budgets, limits=limits,
                          max_wall_s=limits_run.max_wall_s, ledger=ledger, run_info={"blocked_check": f"rule:{STOP}",
                                    "setting": "U" if checked["start_pose_map"] is None else "K",
                                    "config_sha256": checked["config_sha256"]},
                          map_reading=reading.record)     # named in result.json: reader "none" here (P24)
    return trip.run()


def main(argv=None) -> int:
    return run_command(argv, CONTRACT, navigate=navigate, summary_keys=SUMMARY_KEYS, description=__doc__)
