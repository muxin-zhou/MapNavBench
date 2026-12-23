"""The event check for tests (``mapnav_agent.event_check``, which the runner runs after every trip too): every
harness's suite validates every row its trips write, through ``events_fixture`` in its conftest.py."""
from __future__ import annotations

from typing import Iterable

from ..event_check import assert_valid_events, read_events, row_problems, stream_problems, validator


FRAGMENT_RULES = ("S2:", "S3:")   # the whole-trip rules a part's own log (no trip_start) is not held to


def events_fixture(harness: str, *, counted_sources: Iterable[str] | None = None):
    """An autouse pytest fixture for a harness's conftest.py: after each test, every events.jsonl under its tmp_path
    is mapnav.events/1 (each row valid against its kind's schema, the stream rules S1-S6 kept, and S7 against the
    harness's ``counted_sources``, its localization sources that count). A log that does not start with trip_start is
    a part's own (a component tested alone): every row and every rule but the whole trip's (FRAGMENT_RULES)."""
    import pytest
    sources = None if counted_sources is None else tuple(counted_sources)

    @pytest.fixture(autouse=True)
    def _events_are_in_the_event_format(request):
        tmp = request.getfixturevalue("tmp_path") if "tmp_path" in request.fixturenames else None
        yield
        if tmp is None:
            return
        for path in sorted(tmp.rglob("events.jsonl")):
            rows = read_events(path)
            if rows and rows[0].get("kind") != "trip_start":     # a part's own log (a unit test of LOC, say)
                problems = [p for p in stream_problems(rows, harness, counted_sources=sources)
                            if not p.startswith(FRAGMENT_RULES)]
                assert not problems, f"{path}: events not in mapnav.events/1:\n" + "\n".join(problems[:40])
            else:
                assert_valid_events(path, harness, counted_sources=sources)
    return _events_are_in_the_event_format


__all__ = ["assert_valid_events", "events_fixture", "read_events", "row_problems", "stream_problems", "validator"]
