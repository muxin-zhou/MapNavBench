"""Test support for the harnesses' and the toolkit's offline tests: a stand-in for the simulator, the suites' bootstrap
and shared fixtures.

No module under any ``src/`` imports this package: the production code never reaches a stand-in.

- ``fake_world``: a kinematic box world behind the real measured adapter (``FakeAdapter``, ``Box``, ``FakeSim``): the
  production adapter, perception and controller code over analytically rendered views. It builds mapnav_eval's camera
  types (``mapnav_eval.sim.camera``, ``params``, ``rig``, ``api``), so mapnav_eval must be importable;
- ``checkout``: ``checkout_first``, the first step of every suite's conftest (this checkout's source folders first on
  the import path, another copy of their packages refused);
- ``fixtures``: test data the suites share (the area C L2 map with its hm3-map-1 topology, a test robot card);
- ``parses``: a stand-in parse cache for a map the method's parse cache does not hold (``mapnav_toolkit.map_parse``).

The agent core's ``mapnav_agent.testing`` holds the stand-in frontier model (``ScriptedGateway``), the command-contract
checks and the golden records.
"""
