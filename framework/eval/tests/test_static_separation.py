"""Static checks of the truth separation inside the harness: the navigation-facing modules (the simulator API, the
client and its wire format, the parameters, the oracle channel, the run config) never import the scorer or name the
eval-side boundary; the height scan stays inside locomotion; truth and oracle accessors are private."""
import ast
from pathlib import Path

import pytest

SRC = Path(__file__).resolve().parents[1] / "src" / "mapnav_eval"
NAV_MODULES = ["sim/api.py", "sim/client.py", "sim/wire.py", "sim/rpc.py", "sim/params.py", "sim/oracle.py",
               "run_config.py"]


def _imports(path):
    tree = ast.parse(path.read_text())
    out = set()
    for n in ast.walk(tree):
        if isinstance(n, ast.Import):
            out |= {a.name for a in n.names}
        elif isinstance(n, ast.ImportFrom):
            out.add(("." * n.level) + (n.module or ""))
    return out


@pytest.mark.parametrize("rel", NAV_MODULES)
def test_nav_side_never_imports_score(rel):
    imps = _imports(SRC / rel)
    assert not any("score" in i for i in imps), imps


def test_height_scan_stays_in_locomotion():
    """The 187-ray height scan is the locomotion controller's input only: no navigation-facing module mentions it, and
    in the Isaac backend it exists only as a private method whose value is never stored or returned."""
    for rel in ["sim/api.py", "sim/client.py", "sim/server.py", "sim/wire.py", "sim/backend_sim.py", "sim/backend.py",
                "sim/runlog.py"]:
        txt = (SRC / rel).read_text().lower()
        assert "height_scan" not in txt and "scan" not in txt.replace("scanned", ""), rel
    tree = ast.parse((SRC / "sim/isaac/backend.py").read_text())
    names = {n.attr for n in ast.walk(tree) if isinstance(n, ast.Attribute) and "scan" in n.attr.lower()}
    assert names <= {"_height_scan", "_use_scan"}, names
    stores = [n for n in ast.walk(tree) if isinstance(n, ast.Assign)
              for t in n.targets if isinstance(t, ast.Attribute) and "scan" in t.attr.lower() and t.attr != "_use_scan"]
    assert not stores


def test_sim_client_has_no_truth_or_oracle_methods():
    from mapnav_eval.sim import SimClient
    public = [n for n in dir(SimClient) if not n.startswith("_")]
    assert not [n for n in public if "eval" in n or "oracle" in n or "truth" in n]


def test_backend_sim_truth_only_private():
    from mapnav_eval.sim import BackendSim
    public = [n for n in dir(BackendSim) if not n.startswith("_")]
    assert not [n for n in public if "eval" in n or "oracle" in n or "truth" in n]


def test_out_of_area_boundary_never_reaches_the_method_side():
    """User decision 2026-10-14: the area frame + 20 m is EVAL-side data. No method-facing module or API names it; the
    simulator keeps it private (``_oob``); a method only ever sees the end reason."""
    for rel in NAV_MODULES:
        txt = (SRC / rel).read_text()
        for word in ("area_frame", "frame_carla", "band_20m", "out_of_area_rule", "_AreaBounds"):
            assert word not in txt, (rel, word)
    from mapnav_eval.sim import BackendSim, SimClient
    for cls in (BackendSim, SimClient):
        public = [n for n in dir(cls) if not n.startswith("_")]
        assert not [n for n in public if any(w in n.lower() for w in ("area", "bound", "oob", "margin", "out_of"))], cls
