"""What a harness's process and the evaluation side agree on: the exit status of the harness's command (``trip_exit``
after a trip that ran), the result file every harness writes into its records folder, the terminations of a failed
trip that file's ``termination`` holds, and the event kind of a declared arrival (``ARRIVAL_DECLARED``). The runner reads them (``mapnav_runner.harnesses``, ``episode``, ``scoring``);
the harness's command (``command``) and the trips' shared loop pieces (``loop``) give them."""
from __future__ import annotations

from typing import Any, Mapping

# navigate's exit status: 0 the trip declared arrival, 1 it ended without one, 2 refused or a setup error before the
# trip ran, 130 interrupted.
EXIT_ARRIVED, EXIT_ENDED, EXIT_REFUSED, EXIT_INTERRUPTED = 0, 1, 2, 130
RESULT_FILE = "result.json"
# The terminations of a failed trip (result.json "termination"); each harness adds the ends of its own protocol (an
# arrival, a budget). An error termination is a failed method (the runner's METHOD_FAILED), and so is an interrupted
# trip unless the runner stopped the method itself.
ERROR = "error"                        # an exception escaped the trip's loop (a bug); its traceback is in the details
GATEWAY_ERROR = "gateway_error"        # a model call failed on its last attempt, or another gateway call failed
EXECUTION_ERROR = "execution_error"    # the executor raised, or its actions failed MAX_CONSECUTIVE_FAILED_ACTIONS times
INTERRUPTED = "interrupted"            # SIGINT (KeyboardInterrupt), e.g. the evaluation side stopped the method
ERROR_TERMINATIONS = (ERROR, GATEWAY_ERROR, EXECUTION_ERROR)
# The simulator ended the episode, whatever the method does (out of the area, the rescue limit, an episode cap): the
# trip ran and ends without an arrival, its details the simulator's end reason, rescues and info. Not an error
# (owner decision J3, 2026-10-21): the runner scores it as a failed trip with the end reason in the record, counted
# apart from a failed method (mapnav_eval.episode_end.failure_class_of: a scored outcome).
EPISODE_ENDED = "episode_ended"
# The method's own "this robot cannot get there" (fw-20; a harness that offers it under an option): not an error and
# not an arrival. The runner records it as the end reason, which the evaluation side scores right or wrong against the
# episode's truth (``mapnav_eval.score.embodiment.END_DECLARED_UNREACHABLE``, the same word).
DECLARED_UNREACHABLE = "declared_unreachable"
# The event (events.jsonl "kind") a trip writes exactly once when it ends with a declared arrival, and never otherwise,
# carrying the harness's evidence (``loop.write_result`` writes it, the one seam every trip's end passes through; the
# event log re-exports it as ``events.ARRIVAL_DECLARED``). The runner checks after every trip: declared_arrival in
# the result <=> exactly one such event (``mapnav_runner.scoring.arrival_check``); a mismatch is a failed method.
ARRIVAL_DECLARED = "arrival_declared"
# The run ledger's stage of a frontier call is this prefix and the role (``frontier:navigator``; events.RecordedGateway
# charges every ask under it). A ledger summary with such a stage holds every model call of its trip, so the runner's
# caps check reads the cost and the unpriced calls from the ledger alone (``mapnav_runner.scoring.caps_check``).
FRONTIER_STAGE_PREFIX = "frontier:"
# result.json's optional ``usage_source``: where a harness whose client keeps the usage in a record of its own (mip_nav's
# Claude seat: the CLI's session file) read what its model calls used. USAGE_SOURCE_MISSING: that record was not there
# while the trip made model calls, so its usage and cost are unknown (the rows' tokens and cost null, never the low
# figures a stream gives); the runner puts it in the record's integrity and no comparison takes the record
# (``mapnav_eval.score.pairing.integrity_refusal``). A result without the field reads as before.
USAGE_SOURCE = "usage_source"
USAGE_SOURCE_MISSING = "missing"
# result.json's optional ``client_text_pin``: {"verdict", "reasons"}, written by a seat that puts a client between the
# harness and the model (mip_nav's Claude seat), for a trip that made model calls: whether what the client added of its
# own on the trip is on the seat's pinned closed list, on the client it was read on (CLIENT_TEXT_PINNED), is not
# (CLIENT_TEXT_UNPINNED, with each reason), or could not be judged (CLIENT_TEXT_MISSING: no record of the client's
# session, or none could be made). The runner puts the verdict in the record's integrity and no comparison takes a
# record whose verdict is not CLIENT_TEXT_PINNED (``mapnav_eval.score.pairing.integrity_refusal``). A result without
# the field (every other harness, every result before it) reads as before.
CLIENT_TEXT_PIN = "client_text_pin"
CLIENT_TEXT_PINNED, CLIENT_TEXT_UNPINNED, CLIENT_TEXT_MISSING = "pinned", "unpinned", "missing"
CLIENT_TEXT_VERDICTS = (CLIENT_TEXT_PINNED, CLIENT_TEXT_UNPINNED, CLIENT_TEXT_MISSING)


def trip_exit(result: Mapping[str, Any]) -> int:
    """The exit status of a trip that ran: 0 declared arrival, 1 ended without one, 130 interrupted."""
    if result.get("termination") == INTERRUPTED:
        return EXIT_INTERRUPTED
    return EXIT_ARRIVED if result.get("declared_arrival") else EXIT_ENDED
