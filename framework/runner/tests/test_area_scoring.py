"""An area manifest's optional ``scoring`` block (``mapnav_eval.score.area_scoring``) as both sides read it: the runner's
manifest check (``areas.read_manifest``) accepts a real manifest with the block and refuses a malformed one with the
scorer's own words, and the scorer takes its settings from the same file. A copy of a committed manifest, in tmp."""
import json

import pytest

from mapnav_eval import score as E
from mapnav_eval.score import AREA_SCORING_SCHEMA, MANIFEST_SCHEMA, AreaScoringError
from mapnav_runner import areas

BLOCK = {"schema": AREA_SCORING_SCHEMA, "success_zones": "indoor", "band_raster_sha256": "a" * 64}


def _copy(tmp_path, monkeypatch, block):
    doc = json.loads(areas.manifest_path("mlA").read_text())
    doc["scoring"] = block
    folder = tmp_path / "mapladder"
    folder.mkdir()
    (folder / "area_mlA.json").write_bytes(areas.manifest_bytes(doc))
    monkeypatch.setattr(areas, "MANIFESTS", folder)
    return {**E.load_scorer_config(), "_manifest_dir": folder}


def test_the_manifest_schema_is_one_name_on_both_sides():
    assert areas.SCHEMA == MANIFEST_SCHEMA


def test_a_real_manifest_with_a_scoring_block_is_read_by_the_runner_and_the_scorer(tmp_path, monkeypatch):
    cfg = _copy(tmp_path, monkeypatch, BLOCK)
    assert areas.read_manifest("mlA")["scoring"] == BLOCK
    assert E.success_zones("area_mlA", cfg)["scale"] == "indoor"
    # a block names no band raster grid or sources: taken whole, it leaves them unpinned (score.episode.comparison_pins)
    assert E.comparison_unpinned("area_mlA", cfg) == ["band raster grid", "band raster sources", "out-of-area rule"]


def test_a_malformed_block_is_refused_by_both_with_the_same_reason(tmp_path, monkeypatch):
    cfg = _copy(tmp_path, monkeypatch, {**BLOCK, "band_raster_sha256": "abc"})
    with pytest.raises(areas.AreaRefused) as runner:
        areas.read_manifest("mlA")
    with pytest.raises(AreaScoringError) as scorer:
        E.success_zones("area_mlA", cfg)
    reason = "scoring.band_raster_sha256 must be 64 hex"
    assert reason in str(runner.value) and reason in scorer.value.problem
