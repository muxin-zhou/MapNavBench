"""The simulator's ``--plugin MODULE`` flag: a module that registers followers (``sim.followers.register``), robot
bodies (``sim.bodies.register``) or sensor kinds (``sim.sensors.register_kind``) when it is imported.

This is the development route beside entry points (``mapnav_eval.extensions``, the one plug-in mechanism): the module
is imported by ``extensions.import_modules``, the same importer as the method side's ``--method-plugin``, and feeds
the same registries an entry point does. The simulator server (and the body probe, ``sim.isaac.probe_body``) imports
each ``--plugin MODULE`` before it reads ``--follower`` and ``--body``, so those can name what the plug-in registered.
``eval_info`` and the full run record (``session.plugins``; the evaluation side's: ``sim.public``) name each module
with the sha256 of its file (not its path, which is the machine's). A plug-in runs in the server's Python (the Isaac env for an Isaac server), so it must be importable there
(``PYTHONPATH``). A module that fails to import, or whose registration is refused, refuses the server's configuration
(``extensions.PluginError``).
"""
from __future__ import annotations

import argparse
from typing import Dict, List, Sequence

from ..extensions import PluginError, import_modules


def load(modules: Sequence[str]) -> List[Dict[str, str]]:
    """Import each module once, in order (``extensions.import_modules``); returns [{module, sha256}] for the record."""
    return [{"module": m["module"], "sha256": m["sha256"]} for m in import_modules(modules)]


def from_argv(argv: Sequence[str]) -> List[str]:
    """The ``--plugin`` modules of a command line, read before its other options (they register what those name). The
    flag is taken only as written, like every entry point's (``exits.RefusingParser``); a ``--plugin`` without a
    module raises PluginError, which the command refuses."""
    pre = argparse.ArgumentParser(add_help=False, allow_abbrev=False, exit_on_error=False)
    pre.add_argument("--plugin", action="append", default=[])
    try:
        return pre.parse_known_args(list(argv))[0].plugin
    except argparse.ArgumentError as exc:
        raise PluginError("plugin.bad_flag", exc.message, "give --plugin MODULE") from None


__all__ = ["PluginError", "from_argv", "load"]
