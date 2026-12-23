"""Test this checkout's toolkit: ``framework/toolkit/src`` goes first on the import path, then this checkout's harness (the test
renderers build native frames with its camera model and API types), and both must come from here, never from an
installed copy of another checkout (mapnav_toolkit.testing.checkout). The paths are found from this file, so a copy of
the whole ``framework/toolkit/`` folder with a ``harness`` folder beside it tests its own ``src`` (the header of every run names
the copies under test).

Its shared helpers are ``toolkit_support``."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "framework/toolkit/src"))       # the bootstrap below comes from this checkout's toolkit
from mapnav_toolkit.testing.checkout import checkout_first  # noqa: E402

checkout_first(ROOT, ["framework/toolkit/src", "framework/eval/src"])

import mapnav_eval  # noqa: E402
import mapnav_toolkit  # noqa: E402


def pytest_report_header(config):
    return [f"mapnav_toolkit: {Path(mapnav_toolkit.__file__).resolve().parent}",
            f"mapnav_eval {mapnav_eval.__version__}: {Path(mapnav_eval.__file__).resolve().parent}"]
