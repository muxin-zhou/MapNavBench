"""Test this checkout's agent core: ``framework/agent/src`` (mapnav_agent), the toolkit below it and the harness (the
simulator's client API) go first on the import path, and each must come from here, never from an installed copy of
another checkout (mapnav_toolkit.testing.checkout). The header of every run names the copies under test."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "framework/toolkit/src"))       # the bootstrap below comes from this checkout's toolkit
from mapnav_toolkit.testing.checkout import checkout_first  # noqa: E402

checkout_first(ROOT, ["framework/agent/src", "framework/toolkit/src", "framework/eval/src"])

import mapnav_agent  # noqa: E402
import mapnav_toolkit  # noqa: E402


def pytest_report_header(config):
    return [f"mapnav_agent: {Path(mapnav_agent.__file__).resolve().parent}",
            f"mapnav_toolkit: {Path(mapnav_toolkit.__file__).resolve().parent}"]
