"""Not a test: a pytest plugin that forces the race of docs/KNOWN_GAPS.md ("A tool row's model call is whichever one MIP's
recorder has reached"). MIP's recorder tells the env that the next model call has begun (``Map2WorldEnv.told`` with
``asks=True``) and MIP's tool bridge tells it each tool call (``Map2WorldEnv.called``); the env's server takes them in the
order they arrive. Loaded, the plugin holds the recorder's "begun" of the second call until the bridge's next tool call
has been stamped, as a loaded machine can on MIP's scripted endpoint: that tool is then stamped with the first call.

    PYTHONPATH=harnesses/ours/mip_nav/tests pytest -p race_plugin \\
        "harnesses/ours/mip_nav/tests/test_runner_events.py::test_a_tool_s_rows_lie_under_the_call_that_asked_and_before_the_next" \\
        "harnesses/ours/mip_nav/tests/test_wire_graph.py::test_each_map_answer_and_each_line_is_the_core_s_and_is_kept_whole"

Both fail on every run with the code of the clean round (the rows: a tool row between call 1's end and call 2's start;
the working graph: "(stop 1)" for "(stop 2)"), and both pass without the plugin. The repair the gap names (each tool
stamped from the reply that asked for it) is to pass them with it."""
from mip_nav import env as E

_told, _called = E.Map2WorldEnv.told, E.Map2WorldEnv.called


def told(self, text, tools=None, asks=False, client=None):
    if asks:
        self._race_begun = getattr(self, "_race_begun", 0) + 1
        if self._race_begun == 2:                       # the second call's "begun": held until the bridge's next tool call
            self._race_held = (text, tools, asks, client)
            return {}
    return _told(self, text, tools, asks, client)


def called(self, tool, args):
    out = _called(self, tool, args)
    held = getattr(self, "_race_held", None)
    if held is not None:
        self._race_held = None
        _told(self, *held)                              # the late "begun"
    return out


def pytest_configure(config):
    E.Map2WorldEnv.told, E.Map2WorldEnv.called = told, called
