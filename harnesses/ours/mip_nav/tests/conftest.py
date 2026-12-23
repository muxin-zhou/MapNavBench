"""Test this checkout's code: the toolkit, the agent core, this harness's src/, mapnav_eval and the runner (whose
watchdog and init-gate readers the events test runs) go first on the import path and on PYTHONPATH, and each must come
from here (mapnav_toolkit.testing.checkout). mip_nav imports no other harness."""
import sys
from pathlib import Path


ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "framework/toolkit/src"))       # the bootstrap below comes from this checkout's toolkit
from mapnav_toolkit.testing.checkout import checkout_first  # noqa: E402

from checkout_paths import CHECKOUT_SRC  # noqa: E402  (the one list: test_setup.py's stand-in venv names it too)

checkout_first(ROOT, CHECKOUT_SRC, subprocesses=True)

from mapnav_agent.testing.event_schema import events_fixture  # noqa: E402

# every events.jsonl a test's trips write under its tmp_path is mapnav.events/1; mip_nav localizes only under its localize option
# (fw-19), by the owned map's at (P31, working_map graph) and by the tracked position's fix (P35, position tracked), each one a
# counted row of its source (S7; conformance.COUNTED_SOURCES says the same; a tracked at's row counts not)
from mip_nav.env import LOCALIZE_SOURCE  # noqa: E402
from mip_nav.trip_graph import MAP_AT_SOURCE  # noqa: E402
from mip_nav.trip_position import FIX_SOURCE  # noqa: E402
_events_are_in_the_event_format = events_fixture("mip_nav", counted_sources=(LOCALIZE_SOURCE, MAP_AT_SOURCE, FIX_SOURCE))
