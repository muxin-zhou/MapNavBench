"""Hold a folder of the Claude CLI's own body log to the ``mip:cc`` seat's closed list: what, in the requests it logged, is neither mip_nav's
words, the model's, nor the client's pinned additions (``mip_nav.client_text.check_body_log``).

    python -m mip_nav.body_log <folder> --trip <the trip's folder> [--model claude-opus-5-5] [--work <regex of the working folder>]

The folder is what the CLI writes with ``OTEL_LOG_RAW_API_BODIES=file:<folder>`` in its environment: an ``index.jsonl`` and one request
file and one response file per request. It is the one way named to observe a paid request (docs/DECISIONS.md "Pending review",
docs/KNOWN_GAPS.md): a relay in front of Anthropic's API would make the endpoint not Anthropic's and change the request. The bodies hold
every picture, so no ordinary run writes them: the owner's one paid trip does, with the variable set by hand. Every request is held to
the closed list by form and place, and word for word to the trip's own records (``--trip``: its navigator/calls/*/prompt.txt and
tools.json, and the model's replies its kept session file holds). Exit 0 only when nothing is off the list and every word is the
trip's, 1 with one line for each part that is not, 2 when the folder is not a body log or the trip has no call records.
"""
from __future__ import annotations

import argparse
import re
import sys

from .client_text import check_body_log

DEFAULT_MODEL = "claude-opus-5-5"
DESCRIPTION = "Hold a folder of the Claude CLI's own body log to the mip:cc seat's closed list."


def default_work() -> str:
    """The working folder of a trip of this harness: ``trip.WORK_ROOT``/<12 hex>/<MIP's run folder>/workdir_<n>."""
    from .trip import WORK_ROOT
    return re.escape(str(WORK_ROOT)) + r"/[0-9a-f]{12}/[A-Za-z0-9_.-]+/workdir_\d+"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m mip_nav.body_log", description=DESCRIPTION)
    parser.add_argument("folder")
    parser.add_argument("--trip", required=True, help="the trip's folder (its navigator/calls and mip/cli_session)")
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--work", default=None, help="a regular expression of the session's working folder (default: a trip's)")
    args = parser.parse_args(argv)
    problems = check_body_log(args.folder, trip=args.trip, model=args.model, work=args.work or default_work())
    for line in problems:
        print(line)
    if problems and problems[0].endswith("?)"):
        return 2
    print(f"{args.folder}: " + ("every logged request is mip_nav's words, the model's replies and the client's pinned additions, word "
                                f"for word against {args.trip}" if not problems else f"{len(problems)} part(s) off the closed list or "
                                "not the trip's words"), file=sys.stderr)
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
