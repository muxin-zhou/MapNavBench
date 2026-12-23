"""The four Stage-2 Phase-1 test areas (the Phase-1 asset plan, pending review): T1 and D outdoors (Town15), I24 and
I36 indoors (GRScenes-100 homes), their maps drawn again by engine 1.8.0 from MapLadder 2.6.2's inputs; their
manifests under data/mapladder/, their split, version, zones and scenes, their episodes the policy's six slots and the
trips draft's six given trips (rule 5.61); with their stores at hand (``MAPNAV_PHASE1_PROFILE``), the pinned episodes
drawn again. Sealed test areas: an assertion names ids, slots and hashes only, never a row, a goal or a place."""
import dataclasses
import hashlib
import os

import pytest

from mapnav_runner import areas, episode_draw, machine as machine_mod

# area: (dataset config, the scene its stage is prepared from: None where the profile's area_manifests names it)
PHASE1 = {"mlT1": ("outdoor_carla_town15", None), "mlD": ("outdoor_carla_town15", None),
          "mlI24": ("indoor_grscenes", "grscenes:home_MVUCSQAKTKJ5EAABAAAAAEA8"),
          "mlI36": ("indoor_grscenes", "grscenes:home_MVUHLWYKTKJ5EAABAAAAACA8")}
GIVEN_SLOTS = list(range(7, 13))


HELD_PARSES = {}                     # mlD's L2-L4 parses made once its L4 was waived (O113)
# the clean round (engine 1.8.1) drew D's, I24's and I36's L2, L3 and L4 and T1's L3 again: a level drawn again has no
# model's reading (its old one read the old picture and is unpinned; the clean round reads the drawn reader's exact
# text, ``drawn_parses``), and each L3A, made again from the new L3, has none
HELD_PARSES.update({area: ("L2", "L3", "L3A", "L4") for area in ("mlD", "mlI24", "mlI36")})
HELD_PARSES["mlT1"] = ("L3", "L3A")


def PARSED(area, level, entry):
    """A level's parse as the manifest names it (O112): its key id and its topology's sha256."""
    return isinstance(entry, dict) and set(entry) == {"key", "topology_sha256"} and \
        all(isinstance(v, str) and len(v) == 64 for v in entry.values())


@pytest.mark.parametrize("area", sorted(PHASE1))
def test_each_phase1_manifest_pins_its_split_version_zones_scene_and_given_trips(area):
    """Each is a test area of MapLadder 2.6.2 whose five maps engine 1.8.0 drew (valid at every level); every file
    from its own dataset folder; its success zones in the scorer config in its setting; its scene the GRScenes home
    (indoors) or none (outdoors, the profile's stage); its episodes 30 rows of the policy's six slots and 5 for each
    of its six given trips (pinned as their sha256 and count, never beside a closure record); nothing of its episodes
    or requests shown (a test area), its request file pinned by its sha256 and approved by the owner (O111); slot
    fixes in T1 alone (O110: its hub routes, O97's rule); every level's parse named (O112, mlD's L2 to L4 by O113), and L3A's (O114), held where the clean round drew L3 again (``HELD_PARSES``); a free floor indoors (O91)
    and nowhere else."""
    from mapnav_eval.score import success_zones
    config, scene = PHASE1[area]
    doc = areas.read_manifest(area)
    ds = doc["dataset"]
    assert (doc["split"], ds["version"], ds["hub_tag"], ds["engine"], ds["config"]) == \
        ("test", "2.6.2", "v2.6.2", "1.8.0", config)
    assert list(ds["valid"]) == ["L0", "L1", "L2", "L3", "L4"] and all(ds["valid"].values())
    assert all(f["from"].startswith(f"data/{config}/{ds['area']}/") for f in doc["files"].values())
    indoor = config.startswith("indoor")
    assert success_zones(f"area_{area}")["scale"] == ("indoor" if indoor else "outdoor")
    assert areas.scene_of(area) == scene
    ep = doc["episodes"]
    assert (ep["rows"], ep["generator"], ep["seed"]) == (30 + 5 * len(GIVEN_SLOTS), episode_draw.GENERATOR,
                                                         episode_draw.SEED)
    assert "summary" not in ep
    rq = doc["requests"]                 # drafted, code-checked and blind-read in the sealed store; approved (O111)
    assert set(rq) == {"sha256", "approved"} and len(rq["sha256"]) == 64 and rq["approved"] == "O111"
    assert bool(doc.get(areas.SLOT_FIXES_KEY)) == (area == "mlT1")       # O110: T1's slot 4 leaves its hub (O97)
    assert doc[areas.GIVEN_KEY]["trips"] == len(GIVEN_SLOTS) and not doc.get(areas.CLOSURES_KEY)
    held = HELD_PARSES.get(area, ())
    assert sorted(doc["parses"]) == ["L0", "L1", "L2", "L3", "L3A", "L4"]
    assert all(doc["parses"][L] is None if L in held else PARSED(area, L, doc["parses"][L]) for L in doc["parses"])
    assert bool(doc.get(areas.FREE_FLOOR_KEY)) == indoor and not areas.manifest_problems(doc, area)


def test_the_repository_lists_the_phase1_areas():
    assert set(PHASE1) <= set(areas.ids())


@pytest.mark.skipif(not os.environ.get("MAPNAV_PHASE1_PROFILE"),
                    reason="needs a machine profile whose sealed store holds the four areas (MAPNAV_PHASE1_PROFILE)")
@pytest.mark.parametrize("area", sorted(PHASE1))
def test_each_area_draws_its_pinned_episodes_its_given_trips_after_the_policy_s_six(area):
    """With the areas' stores at hand (read only): the store's given trips file is the pinned one; the draw gives
    the pinned episodes byte for byte; the draw without the given trips gives the policy's six slots alone, byte for
    byte those of the pinned episodes; the given slots are 7 to 12, each its file's start node and goal at every one
    of its five levels."""
    def digest(rows):
        return hashlib.sha256(episode_draw.rows_bytes(rows)).hexdigest()
    m = machine_mod.load(os.environ["MAPNAV_PHASE1_PROFILE"])
    manifest = areas.read_manifest(area)
    pinned, data = areas.read_rows(area, m), areas.area_data(area, m, manifest)
    assert digest(pinned) == manifest["episodes"]["sha256"], area
    assert digest(episode_draw.draw(data)[0]) == manifest["episodes"]["sha256"], area
    # The draw without the given trips has the policy's six slots alone, so of the manifest's not-sound marks it
    # takes those of its own slots: a mark of a given slot names a slot it does not draw, which the draw refuses.
    policy, _ = episode_draw.draw(dataclasses.replace(
        data, given=None, not_sound={s: m for s, m in data.not_sound.items() if s not in GIVEN_SLOTS}))
    assert sorted({r["slot"] for r in policy}) == list(range(1, 7))
    assert episode_draw.rows_bytes(policy) == episode_draw.rows_bytes([r for r in pinned if r["slot"] <= 6]), area
    trips = {t["slot"]: t for t in data.given["trips"]}
    assert sorted(trips) == GIVEN_SLOTS
    for slot in GIVEN_SLOTS:
        rows = [r for r in pinned if r["slot"] == slot]
        assert len(rows) == 5 and {r["start"]["node"] for r in rows} == {trips[slot]["start"]}, (area, slot)
        assert {r["goal"]["destination_id"] for r in rows} == {trips[slot]["goal"]}, (area, slot)
    if area == "mlT1":         # O110: T1's given trips leave the hub by O97's rule; its slot 4 is fixed, its slot 1 not
        assert "hub" not in {t["goal"] for t in trips.values()}
        assert [f["slot"] for f in data.slot_fixes["fixes"]] == [4]
        assert {r["slot"] for r in pinned if r["goal"]["destination_id"] == "hub"} == {1}
    else:
        assert data.slot_fixes is None, area
