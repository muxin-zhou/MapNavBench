"""The core's YARD reading (framework/toolkit/tests/working_graph_fixtures.py: the owner's example of page P31, a gate, a yard, a store
and a hall, the map drawing stairs from the yard to the hall), read from the toolkit's own fixture so that mip_nav's tests of the owned
map play the example on the reading the core was built and reviewed on. Area C's reading has no stairs."""
import importlib
from pathlib import Path
import sys

TOOLKIT_TESTS = Path(__file__).resolve().parents[4] / "framework" / "toolkit" / "tests"


def _fixtures():
    sys.path.insert(0, str(TOOLKIT_TESTS))
    try:
        return importlib.import_module("working_map_fixtures"), importlib.import_module("working_graph_fixtures")
    finally:
        sys.path.remove(str(TOOLKIT_TESTS))


def yard_reading() -> bytes:
    """The YARD reading's ``topology.json`` bytes, as the toolkit's fixture writes them."""
    maps, graphs = _fixtures()
    return maps.reading_bytes(graphs.YARD)


YARD_PICTURE = (1600, 800)      # the fixture's picture: node fractions in sixteenths, every pixel exact


def pin_design_contract():
    """The runner suite's ``pin_design_contract`` module (its cases' episode and models), loaded by its path: its folder is not on
    this suite's import path when the file runs alone."""
    import importlib.util
    path = Path(__file__).resolve().parents[4] / "framework" / "runner" / "tests" / "pin_design_contract.py"
    name = "pin_design_contract"
    if name in sys.modules:
        return sys.modules[name]
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module
