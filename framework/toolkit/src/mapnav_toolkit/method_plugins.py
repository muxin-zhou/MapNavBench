"""Method plug-ins: modules of the method's side, imported before anything else of a trip, that register what the
method's inputs name when they are imported, such as a perception model family (``semantic_families.register``). A
harness's navigate imports them (``--plugin``), and so does the runner, into its own process, before it checks the
semantics configuration (``--method-plugin``). The importer is the framework's one (``mapnav_eval.extensions.
import_modules``); an installed distribution adds a family by the ``map2world.perception`` entry point instead."""
from __future__ import annotations

import sys
from typing import Sequence

from mapnav_eval.extensions import PluginError, import_modules

from .refusal import Refused


def import_plugins(modules: Sequence[str]) -> list:
    """Import each method plug-in module once, in order (``extensions.import_modules``). Returns the modules. A module
    that fails to import raises Refused with the importer's code, problem and fix."""
    try:
        loaded = import_modules(modules)
    except PluginError as exc:
        raise Refused(str(exc)) from exc
    return [sys.modules[m["module"]] for m in loaded]
