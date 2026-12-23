"""How the harness's own entry points refuse (``python -m mapnav_eval.score``, ``.spawn_precheck``,
``.sim.isaac.probe_body``): one line, ``refused: <message>``, on stderr and exit status ``EXIT_REFUSED`` (2, the
runner's ``mapnav_runner.exits.EXIT_REFUSED`` too; MAINTAINING.md rule 3.7). A busy GPU is ``sim.gpu.EXIT_BUSY`` (75). Not
the simulator server's own status when it refuses its configuration (``sim.launch.EXIT_SERVER_REFUSED``, 78), which
``launch_server`` turns into ``SimRefused``.

``RefusingParser`` is the argument parser of every evaluation-side entry point: the harness's, the runner's
(``./mapnav``, through ``mapnav_runner.exits``) and the harnesses' evaluation tools."""
import argparse
import sys
from typing import NoReturn

EXIT_REFUSED = 2


def refuse(message) -> NoReturn:
    """Stop before anything is written: ``refused: <message>`` on stderr, exit status ``EXIT_REFUSED``."""
    print(f"refused: {message}", file=sys.stderr)
    raise SystemExit(EXIT_REFUSED)


class RefusingParser(argparse.ArgumentParser):
    """An argument parser that takes a flag only as written (no abbreviations: a shortened or mistyped flag is refused,
    never read as another one, such as ``--al`` as ``--allow-model-calls``) and refuses an argument error like any
    other request, in one line with exit status ``EXIT_REFUSED`` (``refuse``), never with a usage text. The parsers of
    its subcommands (``add_subparsers``) are of this class too."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **{**kwargs, "allow_abbrev": False})

    def error(self, message: str) -> NoReturn:
        refuse(f"{self.prog}: {message}")


__all__ = ["EXIT_REFUSED", "RefusingParser", "refuse"]
