"""The install of the redrawn map levels (``scripts/install_redrawn_maps.py``) refuses a set drawn by more than one
engine (the clean round's rule: every level from one committed state), and a set with a level whose georef names no
engine code, before it copies anything. Ids and hashes only."""
import importlib.util
import json
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[3]


def _script():
    spec = importlib.util.spec_from_file_location("install_redrawn_maps", REPO / "scripts" / "install_redrawn_maps.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _set(tmp_path, codes):
    """A SOURCE with two areas' georefs, level by level the engine code given (None: no code recorded)."""
    manifests = {}
    for area, per_level in codes.items():
        files = {}
        for L, code in per_level.items():
            rel = f"truth/{L}/georef.json"
            path = tmp_path / "georefs" / area / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"engine": {"version": "1.8.1", **({"code_sha256": code} if code else {})}}))
            files[rel] = {"sha256": "0" * 64, "bytes": 1, "rule": "r", "engine": "1.8.1"}
        manifests[area] = {"area": area, "files": {}, "georefs": {"schema": "mapnav.mapladder_georef/1",
                                                                  "files": files}}
    return manifests


@pytest.fixture
def mod():
    return _script()


def test_one_engine_code_is_taken_two_are_refused(tmp_path, mod, monkeypatch):
    a, b = "a" * 64, "b" * 64
    manifests = _set(tmp_path, {"mlX": {"L0": a, "L1": a}, "mlY": {"L0": a, "L1": a}})
    monkeypatch.setattr(mod.areas, "read_manifest", lambda area, **k: manifests[area])
    codes = mod.engine_codes(tmp_path, ["mlX", "mlY"])
    assert codes == {a: ["mlX:L0", "mlX:L1", "mlY:L0", "mlY:L1"]} and mod.one_engine_problems(codes) == []
    manifests = _set(tmp_path, {"mlX": {"L0": a, "L1": a}, "mlY": {"L0": a, "L1": b}})
    codes = mod.engine_codes(tmp_path, ["mlX", "mlY"])
    assert sorted(codes) == [a, b] and codes[b] == ["mlY:L1"]
    [p] = mod.one_engine_problems(codes)
    assert "2 engine codes" in p and "mlY:L1" in p


def test_a_level_without_an_engine_code_is_refused(tmp_path, mod, monkeypatch):
    a = "a" * 64
    manifests = _set(tmp_path, {"mlX": {"L0": a, "L1": None}})
    monkeypatch.setattr(mod.areas, "read_manifest", lambda area, **k: manifests[area])
    codes = mod.engine_codes(tmp_path, ["mlX"])
    assert codes == {a: ["mlX:L0"], None: ["mlX:L1"]} and mod.one_engine_problems(codes)
    (tmp_path / "georefs" / "mlX" / "truth" / "L0" / "georef.json").unlink()      # a georef missing in SOURCE
    assert None in mod.engine_codes(tmp_path, ["mlX"])


def test_the_install_refuses_before_it_copies(tmp_path, mod, monkeypatch, capsys):
    a, b = "a" * 64, "b" * 64
    manifests = _set(tmp_path, {"mlX": {"L0": a}, "mlY": {"L0": b}})
    monkeypatch.setattr(mod.areas, "read_manifest", lambda area, **k: manifests[area])
    monkeypatch.setattr(mod.areas, "ids", lambda: ["mlX", "mlY"])
    copied = []
    monkeypatch.setattr(mod, "install", lambda *a_, **k: copied.append(a_) or [])
    assert mod.main(["--source", str(tmp_path), "--store", str(tmp_path / "store")]) == 1
    assert copied == [] and "PROBLEM the set names 2 engine codes" in capsys.readouterr().out
