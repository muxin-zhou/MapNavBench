"""oracle_route's conformance hook: what `./mapnav conformance --harness oracle_route` (mapnav_runner.conformance)
runs the shared checks against (mapnav_agent.testing.conformance_suite says what a hook holds): ``COMMAND``, its
command for the command-contract checks (tests/test_command_contract.py's), and ``trips(folder)``, two of its real
offline trips (the real OracleRouteTrip, the shared point controller over the toolkit's fake box world and a stand-in
oracle): one whose route ends inside the radius (a declared arrival) and one whose route ends outside it (none). It
never localizes (``COUNTED_SOURCES``). Test code: no module under any src/ imports it."""
from pathlib import Path

from mapnav_toolkit.testing.siblings import sibling

COMMAND = sibling(__file__, "test_command_contract").COMMAND      # the hook's command

COUNTED_SOURCES = ()


def trips(folder):
    run = sibling(__file__, "test_trip_offline").run
    folder = Path(folder)
    run(folder / "arrives", [(0.0, 0.0), (20.0, 0.0), (20.0, 10.0)], (20.0, 12.0))
    run(folder / "ends", [(0.0, 0.0), (10.0, 0.0)], (10.0, 8.0))
    return [folder / "arrives" / "trip", folder / "ends" / "trip"]
