"""Test support for the harnesses' and the agent core's offline tests: a stand-in for a frontier model and the shared
checks of a harness's command and of its golden records.

No module under any ``src/`` imports this package: the production code never reaches a stand-in.

- ``gateways``: ``ScriptedGateway``, a frontier gateway that replies from a script (same session, record, ledger and
  rollover logic as the CLI backends);
- ``command_contract``: the command contract every harness keeps (``mapnav_agent.command``) as checks a
  harness's tests run through its own ``main``;
- ``golden``: the golden records of a harness's offline trips (normalization, the golden files, their check naming the
  first differing line, the re-pin command line, the template coverage), which each harness's ``golden_trips.py``
  produces and its ``test_golden.py`` checks;
- ``skill_vocabulary``: every area's map names (``area_vocabulary``), which the skill library's lint is checked
  against.
- ``tool_agent``: ``ToolDrivenTrip``, a trip whose scripted model drives the robot only through the action tools
  (``mapnav_agent.actions``), read by the core's and the runner's tests like any harness's trip.

The toolkit's ``mapnav_toolkit.testing`` holds the rest (the suites' bootstrap ``checkout_first``, the box world
behind the real adapter, the shared fixtures).
"""
