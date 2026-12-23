"""Test this checkout's code: the toolkit, the agent core, this harness's src/, mapnav_eval and the runner go first on
the import path and on PYTHONPATH, and each must come from here (mapnav_toolkit.testing.checkout). ideal_reader
imports no other harness."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(ROOT / "framework/toolkit/src"))       # the bootstrap below comes from this checkout's toolkit
from mapnav_toolkit.testing.checkout import checkout_first  # noqa: E402

checkout_first(ROOT, ["framework/toolkit/src", "framework/agent/src", "harnesses/reference/ideal_reader/src",
                      "framework/eval/src", "framework/runner/src"], subprocesses=True)

from mapnav_agent.testing.event_schema import events_fixture  # noqa: E402

# every events.jsonl a test's trips write under its tmp_path is mapnav.events/1; a reference localizes nothing (S7)
_events_are_in_the_event_format = events_fixture("ideal_reader", counted_sources=())
