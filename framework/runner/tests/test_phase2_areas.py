"""The Stage-2 Phase-2 test area I35 (the Phase-2 asset build, pending review): a GRScenes-100 home of MapLadder 2.6.2
whose five maps engine 1.8.0 drew again from 2.6.2's inputs at seed 4 (seed 0's L4 fails the blocking I13; L0 and L1
with their warps are the same bytes at seeds 0 to 4, docs/KNOWN_GAPS.md); its manifest under data/mapladder/, its
split, version, zones and scene, its episodes the policy's six slots; with its store at hand
(``MAPNAV_PHASE2_PROFILE``), the pinned episodes drawn again. A sealed test area: an assertion names ids, slots and
hashes only, never a row, a goal or a place."""
import hashlib
import os

import pytest

from mapnav_runner import areas, episode_draw, machine as machine_mod

# area: (dataset config, the scene its stage is prepared from)
PHASE2 = {"mlI35": ("indoor_grscenes", "grscenes:home_MVUHLWYKTKJ5EAABAAAAABI8")}


@pytest.mark.parametrize("area", sorted(PHASE2))
def test_each_phase2_manifest_pins_its_split_version_zones_scene_and_episodes(area):
    """A test area of MapLadder 2.6.2 whose five maps engine 1.8.0 drew (valid at every level by the 2.6.2 gate);
    every file from its own dataset folder; its success zones in the scorer config, indoors; its scene the GRScenes
    home; its episodes 30 rows of the policy's six slots (no given trips, no closure record yet); nothing of its
    episodes or requests shown (a test area); no parse yet (none paid for); its free floor (O91)."""
    from mapnav_eval.score import success_zones
    config, scene = PHASE2[area]
    doc = areas.read_manifest(area)
    ds = doc["dataset"]
    assert (doc["split"], ds["version"], ds["hub_tag"], ds["engine"], ds["config"]) == \
        ("test", "2.6.2", "v2.6.2", "1.8.0", config)
    assert list(ds["valid"]) == ["L0", "L1", "L2", "L3", "L4"] and all(ds["valid"].values())
    assert all(f["from"].startswith(f"data/{config}/{ds['area']}/") for f in doc["files"].values())
    assert success_zones(f"area_{area}")["scale"] == "indoor"
    assert areas.scene_of(area) == scene
    ep = doc["episodes"]
    assert (ep["rows"], ep["generator"], ep["seed"]) == (30, episode_draw.GENERATOR, episode_draw.SEED)
    assert "summary" not in ep and doc["requests"] is None
    assert not doc.get(areas.GIVEN_KEY) and not doc.get(areas.CLOSURES_KEY)
    assert not any(doc["parses"].values())
    assert doc.get(areas.FREE_FLOOR_KEY) and not areas.manifest_problems(doc, area)


def test_the_repository_lists_the_phase2_areas():
    assert set(PHASE2) <= set(areas.ids())


@pytest.mark.skipif(not os.environ.get("MAPNAV_PHASE2_PROFILE"),
                    reason="needs a machine profile whose sealed store holds the area (MAPNAV_PHASE2_PROFILE)")
@pytest.mark.parametrize("area", sorted(PHASE2))
def test_each_phase2_area_draws_its_pinned_episodes(area):
    """With the area's store at hand (read only): the draw gives the pinned episodes byte for byte, the policy's six
    slots at five levels each."""
    m = machine_mod.load(os.environ["MAPNAV_PHASE2_PROFILE"])
    manifest = areas.read_manifest(area)
    pinned, data = areas.read_rows(area, m), areas.area_data(area, m, manifest)
    digest = hashlib.sha256(episode_draw.rows_bytes(pinned)).hexdigest()
    assert digest == manifest["episodes"]["sha256"], area
    assert episode_draw.rows_bytes(episode_draw.draw(data)[0]) == episode_draw.rows_bytes(pinned), area
    assert sorted({r["slot"] for r in pinned}) == list(range(1, 7)) and len(pinned) == 30
