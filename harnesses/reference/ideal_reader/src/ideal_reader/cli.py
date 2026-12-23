"""`python -m ideal_reader navigate`: one trip of the ideal map reader (the runner launches it, setting oracle-pose);
`python -m ideal_reader budgets`: the budget defaults as JSON (`--check JSON` resolves an override or refuses it);
`python -m ideal_reader describe`: its command contract, CONTRACT, as JSON.

It calls no model: its contract declares no role, so it needs only `--execute` (it takes `--allow-model-calls`, which
authorizes nothing here), no provider key and no CLI. It reads the map's reading (the run's cached parse, its own
map-reading stage; `--map-reader` chooses whose: a model's reading of the picture, or the map's exact text), the
request, the told pose through the labelled oracle channel (`--oracle-socket`, channel pose) and the success radius
(`--success-radius-m`). The point controller walks with its own bounds (mapnav_toolkit.controller.WalkLimits) and the
model-free go-around rule `feel_around` as its blocked check.

The flags, refusals, messages and exit status are every harness's (mapnav_agent.command): 0 declared arrival, 1 the
trip ended otherwise, 2 refused / setup error, 130 interrupted.
"""
from __future__ import annotations

import json

from mapnav_agent.command import Refused, closed_on_error, main as run_command, map_reading, preflight
from mapnav_agent.config import Contract, Option, ledger_limits as limits_of

from .trip import IdealReaderBudgets

SUMMARY_KEYS = ("termination", "declared_arrival", "steps", "walked_m", "oracle_reads", "goal_found", "wall_s")
# What a model is told in setting oracle-pose: the pose on the map after every step, nothing more.
ORACLE_CHANNELS = ("pose",)
# Whose reading of the map it follows (0.1.1; the contract's reader_option, the same switch as mip_nav's): model (the
# default, as every run before the switch: a model's reading of the picture, the parse cache's model entry) or drawn
# (the map's exact text, written from the record of its drawing: mapnav_toolkit.map_parse.DRAWN_STEP). A reference
# follows the text the compared runs were sent: the clean round's arms read drawn, so its reference runs choose drawn.
# The rules (reader.py, G1 to R10) are the same for both: they read a reading's nodes, edges and places.
MAP_READERS = ("model", "drawn")
MAP_READER = Option("map_reader", "--map-reader",
                    "model (the default: the map's reading made by a model from its picture) or drawn (the map's exact "
                    "text, written from the record of its drawing); the rules it follows the reading by are the same",
                    values=MAP_READERS)
CONTRACT = Contract(
    package="ideal_reader",
    summary="reference: the map's reading followed perfectly by fixed rules, the told pose through the labelled "
            "oracle channel, walked by the shared point controller; no model "
            "(harnesses/reference/ideal_reader/README.md)",
    settings=("oracle-pose",), inputs=("oracle",), oracle_channels=ORACLE_CHANNELS, roles=(),
    budgets_class=IdealReaderBudgets, prompts=None,    # no model: no prompt set
    options=(MAP_READER,), reader_option=MAP_READER.name,      # whose reading it follows: the model's or the drawn text
    reads_map_parse=True)     # it plans on the run's cached parse of the map, the reading a model is sent


ACTIONS_PER_LEG = 16


def ledger_limits(budgets: IdealReaderBudgets, caps=None):
    """The run ledger's limits under the run's caps (``--caps``), else the ledger's defaults; its action and capture
    counts raised so that the ledger never ends a trip before the step budget does. A leg (R6: at most 3 m) is at most
    two of the controller's steps, each after a turn, and its go-arounds (at most three, each a sidestep, a step and a
    turn back): ACTIONS_PER_LEG actions and as many captures at most."""
    from mapnav_toolkit.runtime import BudgetLimits
    defaults = BudgetLimits()
    return limits_of(caps, max_actions=max(defaults.max_actions, ACTIONS_PER_LEG * budgets.max_steps),
                     max_captures=max(defaults.max_captures, ACTIONS_PER_LEG * budgets.max_steps))


def reading_body(data: dict) -> dict:
    """The parse inside an hm3-map-1 wrapper, or the raw parse itself."""
    return data["topology"] if data.get("schema_version") == "hm3-map-1" else data


def map_size(path) -> tuple[int, int]:
    """The map image's (width, height) in pixels."""
    from PIL import Image
    with Image.open(path) as image:
        return image.size


def navigate(args) -> dict:
    checked = preflight(args, CONTRACT)
    reading = map_reading(args, CONTRACT)      # its own map-reading stage (P24): the cached parse of the run's map
    # reader (--map-reader); refused on a miss
    if reading.parse is None:
        raise Refused("ideal_reader plans on the map's reading: the run's map has no cached parse")
    if checked["success_radius_m"] is None:
        raise Refused("ideal_reader stops within the success radius it is scored at: give it with --success-radius-m")
    records, budgets = checked["records"], checked["budgets"]
    size = map_size(args.map)
    records.mkdir(parents=True, exist_ok=True)
    reading.parse.write_record(records)
    topology = json.loads(reading.parse.topology_path.read_text(encoding="utf-8"))
    from mapnav_eval.sim.client import OracleClient
    from mapnav_toolkit.blocked_check import FEEL_AROUND, RuleBlockedCheck
    from mapnav_toolkit.controller import WalkLimits, connect
    from mapnav_toolkit.runtime import Ledger
    from .trip import IdealReaderTrip
    limits_run = ledger_limits(budgets, checked["caps"])
    ledger = Ledger(limits_run, records / "ledger")
    limits = WalkLimits()
    with closed_on_error() as opened:
        oracle = OracleClient(checked["oracle_socket"])
        opened.append(oracle)
        executor = connect(checked["adapter_config"], ledger=ledger, checker=RuleBlockedCheck(FEEL_AROUND),
                           limits=limits, records_dir=str(records / "execution"))
    trip = IdealReaderTrip(oracle=oracle, executor=executor, reading=reading_body(topology),
                           map_size_px=size, request=checked["request"],
                           success_radius_m=checked["success_radius_m"], trip_dir=records, budgets=budgets,
                           limits=limits, max_wall_s=limits_run.max_wall_s, ledger=ledger,
                           run_info={"oracle_channels": list(ORACLE_CHANNELS), "blocked_check": f"rule:{FEEL_AROUND}",
                                     "map_size_px": list(size), "config_sha256": checked["config_sha256"],
                                     "map_reading": dict(reading.record)})
    return trip.run()


def main(argv=None) -> int:
    return run_command(argv, CONTRACT, navigate=navigate, summary_keys=SUMMARY_KEYS, description=__doc__)
