"""`python -m oracle_route navigate`: one trip of the reference upper bound (the runner launches it, setting
oracle-route); `python -m oracle_route budgets`: the budget defaults as JSON (`--check JSON` resolves an override or
refuses it); `python -m oracle_route describe`: its command contract, CONTRACT, as JSON.

It calls no model: its contract declares no role, so it needs only `--execute` (it takes `--allow-model-calls`, which
authorizes nothing here), no provider key and no CLI. Its truth comes only through the labelled oracle channel the
evaluation side relays to it (`--oracle-socket`; channels pose and map: `trip.py`). The point controller walks with its
own bounds (mapnav_toolkit.controller.WalkLimits) and the model-free go-around rule `feel_around` as its blocked check
(mapnav_toolkit.blocked_check.RuleBlockedCheck).

The flags, refusals, messages and exit status are every harness's (mapnav_agent.command): 0 declared arrival, 1 the
trip ended otherwise, 2 refused / setup error, 130 interrupted.
"""
from __future__ import annotations

from mapnav_agent.command import closed_on_error, main as run_command, preflight
from mapnav_agent.config import Contract, ledger_limits as limits_of

from .trip import OracleRouteBudgets

SUMMARY_KEYS = ("termination", "declared_arrival", "steps", "walked_m", "oracle_reads", "route_point_reached",
                "wall_s")
# The minimum that lets it follow the route: the true pose (to steer and to know it has arrived: the scorer's goal
# distance rides on it) and the route (where to walk); no heading or goal channel beyond those, no start pose.
ORACLE_CHANNELS = ("pose", "map")
CONTRACT = Contract(
    package="oracle_route",
    summary="reference upper bound: the true route and pose through the labelled oracle channel, walked by the shared "
            "point controller; no model (harnesses/reference/oracle_route/README.md)",
    settings=("oracle-route",), inputs=("oracle",), oracle_channels=ORACLE_CHANNELS, roles=(),
    budgets_class=OracleRouteBudgets, prompts=None,    # no model: no prompt set
    reads_map_parse=False,    # its route comes through the oracle channel: it reads no parse of the map
    opens_doors=True)         # fw-27 (1): it calls open_door itself where its route crosses a closed door


def ledger_limits(budgets: OracleRouteBudgets, caps=None):
    """The run ledger's limits (the one place they are made): under the run's benchmark caps (``--caps``,
    ``mapnav_agent.config.Caps``) the caps' wall time, distance (none for a null walk cap, the runner's), model calls
    and cost, without caps (a hand run) the ledger's defaults; its action and capture counts from this harness's
    budgets, raised so that the ledger never ends a trip before the step budget does (a leg is at most four actions
    and four captures: a turn, a step, a go-around's sidestep and its turn back). The trip's wall check uses the same
    max_wall_s."""
    from mapnav_toolkit.runtime import BudgetLimits
    defaults = BudgetLimits()
    return limits_of(caps, max_actions=max(defaults.max_actions, 4 * budgets.max_steps),
                     max_captures=max(defaults.max_captures, 4 * budgets.max_steps))


def map_size(path) -> tuple[int, int]:
    """The map image's (width, height) in pixels."""
    from PIL import Image
    with Image.open(path) as image:
        return image.size


def navigate(args) -> dict:
    checked = preflight(args, CONTRACT)
    records, budgets = checked["records"], checked["budgets"]
    size = map_size(args.map)
    records.mkdir(parents=True, exist_ok=True)
    from mapnav_eval.sim.client import OracleClient
    from mapnav_toolkit.blocked_check import FEEL_AROUND, RuleBlockedCheck
    from mapnav_toolkit.controller import WalkLimits, connect
    from mapnav_toolkit.runtime import Ledger
    from .trip import OracleRouteTrip
    limits_run = ledger_limits(budgets, checked["caps"])
    ledger = Ledger(limits_run, records / "ledger")
    limits = WalkLimits()
    with closed_on_error() as opened:
        oracle = OracleClient(checked["oracle_socket"])
        opened.append(oracle)
        executor = connect(checked["adapter_config"], ledger=ledger, checker=RuleBlockedCheck(FEEL_AROUND),
                           limits=limits, records_dir=str(records / "execution"))
    trip = OracleRouteTrip(oracle=oracle, executor=executor, map_size_px=size, trip_dir=records, budgets=budgets,
                           limits=limits, max_wall_s=limits_run.max_wall_s, ledger=ledger,
                           run_info={"oracle_channels": list(ORACLE_CHANNELS),
                                     "blocked_check": f"rule:{FEEL_AROUND}", "map_size_px": list(size),
                                     "config_sha256": checked["config_sha256"]})
    return trip.run()


def main(argv=None) -> int:
    return run_command(argv, CONTRACT, navigate=navigate, summary_keys=SUMMARY_KEYS, description=__doc__)
