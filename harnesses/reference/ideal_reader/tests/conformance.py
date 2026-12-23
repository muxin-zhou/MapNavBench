"""ideal_reader's conformance hook: what `./mapnav conformance --harness ideal_reader` (mapnav_runner.conformance)
runs the shared checks against (mapnav_agent.testing.conformance_suite says what a hook holds): ``COMMAND``, its
command for the command-contract checks (tests/test_command_contract.py's), and ``trips(folder)``, two of its real
offline trips (the real IdealReaderTrip, the shared point controller over the toolkit's fake box world and a stand-in
oracle): one that reaches the mark the request names (a declared arrival) and one whose goal the reading does not hold
(none). It never localizes (``COUNTED_SOURCES``). Test code: no module under any src/ imports it."""
from pathlib import Path

from mapnav_toolkit.testing.siblings import sibling

COMMAND = sibling(__file__, "test_command_contract").COMMAND      # the hook's command

COUNTED_SOURCES = ()


def trips(folder):
    run = sibling(__file__, "test_trip_offline").run
    folder = Path(folder)
    run(folder / "arrives", "Go to the cafe")
    run(folder / "ends", "Go to the museum")
    return [folder / "arrives" / "trip", folder / "ends" / "trip"]
