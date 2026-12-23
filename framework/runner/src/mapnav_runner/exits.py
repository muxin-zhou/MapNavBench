"""The exit statuses of every ``python -m mapnav_runner`` command and of the harnesses' evaluation tools, ``refuse``, how
an entry point that stops by raising refuses, and ``RefusingParser``, the argument parser every one of them uses (the
harness's: a flag only as written, an argument error refused in one line). A method's own exit statuses are its
design's (``designs.TRIP_EXITS``, MAINTAINING.md)."""
import sys
from typing import NoReturn

EXIT_OK = 0          # done (an episode: a status in scoring.OK_STATUSES and a clean record)
EXIT_FAILED = 1      # done, and it failed (an episode: any other status; a probe: no records)
EXIT_REFUSED = 2     # not started: a bad request or a missing input, said in one line (the harness's own
                     # entry points refuse with the same number, mapnav_eval.exits; tests/test_exits.py)

__all__ = ["EXIT_BUSY", "EXIT_FAILED", "EXIT_OK", "EXIT_REFUSED", "RefusingParser", "refuse", "say_refused"]


def say_refused(message, status: int = EXIT_REFUSED) -> int:
    """The refusal line, ``refused: <message>``, on stderr (MAINTAINING.md rule 3.7); returns ``status`` for the caller
    to return (EXIT_REFUSED, or EXIT_BUSY for a held GPU lock)."""
    print(f"refused: {message}", file=sys.stderr)
    return status


def refuse(message) -> NoReturn:
    """Stop before anything started: the refusal line and exit status EXIT_REFUSED. The bootstrap's own check
    (``paths.use_repository``) refuses through it, before this checkout's harness is known to be the one imported; so
    this module loads the harness only when EXIT_BUSY or RefusingParser is asked for."""
    say_refused(message)
    raise SystemExit(EXIT_REFUSED)


def __getattr__(name):
    if name == "EXIT_BUSY":      # 75: refused at once, another process holds the GPU lock (the harness's)
        from mapnav_eval.sim.gpu import EXIT_BUSY
        return EXIT_BUSY
    if name == "RefusingParser":
        from mapnav_eval.exits import RefusingParser
        return RefusingParser
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
