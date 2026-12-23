"""``./mapnav route`` (owner decision O48, ``route``) on the synthetic MapLadder areas (``mapladder_fixture``: the
development area mlT, the test area mlU): a route's profile from its five rows and its area's manifest, read as the
ladder reads them; nothing written; a test area's route refused in one line before its rows are read; an area not
prepared on this machine profiled from its manifest, and one whose rows cannot be read named so."""
import json
import shutil

import pytest

import mapladder_fixture as F
from mapnav_eval.run_config import WALK_CAP_RULE, walk_cap_m
import mapnav_eval.score as score
from mapnav_runner import areas, ladder, route, truth
from mapnav_runner.__main__ import main

ROUTE = "area_mlT-dev-0003"


@pytest.fixture
def prepared(tmp_path, monkeypatch):
    """(machine, its profile file): both synthetic areas prepared and drawn into the profile's stores."""
    m, archive = F.install(tmp_path, monkeypatch)
    for rid in F.AREAS:
        F.drop_in(rid, m, archive)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(m.experiments), "area_store": str(m.area_store),
                                   "sealed_area_store": str(m.sealed_area_store)}))
    yield m, profile
    for store in (m.area_store, m.sealed_area_store):
        if store.exists():
            areas.unseal(store)


def snapshot(*folders) -> dict:
    return {str(q): q.read_bytes() for f in folders if f.exists() for q in sorted(f.rglob("*")) if q.is_file()}


def test_a_routes_profile_is_its_rows_and_its_areas_manifest(prepared):
    """The profile: the area and its dataset pin; each level's row and its map with its pin and the Hub's file it is
    downloaded from; the start, the goal and its name on each map, the request, L* and the seed, the ladder's own reading
    of the rows (``ladder.route_rows``, ``route_facts``); the success zones and the walk cap; the rungs; the store."""
    m, _ = prepared
    doc = route.profile(ROUTE, m)
    manifest = areas.read_manifest("mlT")
    rows = {L: truth.episode(f"area_mlT-{L}-dev-0003") for L in F.LEVELS}
    assert (doc["route"], doc["area"], doc["split"], doc["dataset"]) == (ROUTE, "mlT", "dev", manifest["dataset"])
    assert doc["prepared"] is True and doc["store"] == str(m.area_store / "area_mlT") and doc["rows_missing"] is None
    for L in F.LEVELS:
        row = doc["rows"][L]
        assert row["episode_id"] == f"area_mlT-{L}-dev-0003" and row["goal_name"] == rows[L]["goal"]["name"]
        assert row["map"] == {"file": f"maps/{L}/map.png", "sha256": manifest["files"][f"maps/{L}/map.png"]["sha256"],
                              "from": manifest["files"][f"maps/{L}/map.png"]["from"],
                              "hub": {"repo": "UNSET_MAPNAV_HUB_REPO", "tag": F.HUB_TAG,
                                      "path": f"data/outdoor_test_grid/area_T/{L}.png"}}
    one = rows["L1"]
    assert doc["start"] == {k: one["start"][k] for k in ("x", "y", "yaw_deg")}
    assert (doc["goal"], doc["request"], doc["seed"]) == (one["goal"]["destination_id"], one["request"],
                                                           one["odom_seed"])
    assert doc["request_source"] == one["request_source"]
    assert doc["ref_length_m"] == one["ref_length_m"] > 0 and doc["walk_cap_m"] == walk_cap_m(one["ref_length_m"])
    assert doc["walk_cap_rule"] == WALK_CAP_RULE and doc["success_zones"] == score.success_zones("area_mlT")
    assert doc["rungs"] == ["none", "L0", "L1", "L2", "L3", "L4"] and doc["blank_level"] == "L1"
    facts = ladder.route_facts(ladder.route_rows(ROUTE))
    assert {k: doc[k] for k in ("start", "goal", "request", "ref_length_m", "seed")} == {
        k: facts[k] for k in ("start", "goal", "request", "ref_length_m", "seed")}
    assert {L: r["goal_name"] for L, r in doc["rows"].items()} == facts["goal_names"]


def test_the_route_command_prints_the_profile_and_writes_nothing(prepared, capsys):
    m, profile = prepared
    before = snapshot(m.area_store, m.sealed_area_store, m.experiments, profile.parent / "mapladder")
    assert main(["route", ROUTE, "--machine", str(profile)]) == 0
    text = capsys.readouterr().out.splitlines()
    doc = route.profile(ROUTE, m)
    assert text[0] == (f"route {ROUTE}: area mlT (a development area), MapLadder {F.VERSION} (Hub tag {F.HUB_TAG}), "
                       "its area area_T (config outdoor_test_grid)")
    assert text[1] == f"  on this machine: prepared in {m.area_store / 'area_mlT'}"
    assert text[2].startswith(f"  L0 area_mlT-L0-dev-0003: maps/L0/map.png sha256 {doc['rows']['L0']['map']['sha256'][:16]}"
                              " (the Hub's data/outdoor_test_grid/area_T/L0.png); the goal on its map: ")
    assert text[-1] == "  rungs: none (the L1 row with an all-white picture of its map's size), L0, L1, L2, L3, L4"
    assert any(line.startswith(f"  L* {doc['ref_length_m']} m (the frozen length: SPL divides by it); walk cap "
                               f"{doc['walk_cap_m']} m ({WALK_CAP_RULE}, never told to the method)") for line in text)
    assert "  success zones (outdoor): a declared arrival within 3.0 m of the goal's footprint (the headline zone); " \
           "further columns 5.0 m and 10.0 m" in text
    assert main(["route", ROUTE, "--json", "--machine", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out) == json.loads(json.dumps(doc))
    assert snapshot(m.area_store, m.sealed_area_store, m.experiments, profile.parent / "mapladder") == before


@pytest.mark.parametrize("name", ["area_mlU-test-0002", "area_mlU-dev-0002", "area_mlT-test-0003"])
def test_a_test_areas_route_is_refused_in_one_line(prepared, monkeypatch, capsys, name):
    """Owner decisions O24 and O30: the test areas stay untouched until the runs, so a route of the test split is
    refused, whether its id names that split (of a test or a development area) or its area's manifest does, before a
    store or a row is read."""
    _, profile = prepared

    def untouched(*args, **kwargs):
        raise AssertionError("a store was read")
    monkeypatch.setattr(areas, "prepared_root", untouched)
    monkeypatch.setattr(truth, "episode", untouched)
    assert main(["route", name, "--machine", str(profile)]) == 2
    err = capsys.readouterr().err
    assert err == (f"refused: route {name} is of the test split: the test areas stay untouched until the runs (owner "
                   "decisions O24, O30)\n")


def test_an_area_not_prepared_here_is_profiled_from_its_manifest(prepared, capsys):
    """On a machine where the area is not prepared the profile gives its manifest's and the scorer config's facts (its
    rows, their maps and pins, the zones, the rungs) and names the commands that prepare it; one prepared whose rows
    cannot be read (not drawn) says why and exits 1; a route that is no slot is refused."""
    m, profile = prepared
    folder = m.area_store / "area_mlT"
    episodes = folder / areas.episodes_rel("dev")
    shutil.move(episodes, profile.parent / "episodes.jsonl")
    assert main(["route", ROUTE, "--machine", str(profile)]) == 1
    out = capsys.readouterr().out
    assert f"  on this machine: prepared in {folder}; its rows cannot be read: route {ROUTE}: " in out
    assert "draw the area's episodes (./mapnav area draw mlT)" in out
    shutil.rmtree(folder)
    doc = route.profile(ROUTE, m)
    assert doc["prepared"] is False and doc["store"] is None and doc["rows_missing"].startswith(
        f"area mlT is not prepared on this machine ({folder}): ./mapnav area prepare mlT")
    assert all(doc[k] is None for k in ("start", "goal", "request", "ref_length_m", "seed", "walk_cap_m"))
    assert [r["map"]["sha256"] for r in doc["rows"].values()] == [
        areas.read_manifest("mlT")["files"][f"maps/{L}/map.png"]["sha256"] for L in F.LEVELS]
    assert doc["success_zones"] == score.success_zones("area_mlT") and doc["rungs"][0] == "none"
    assert main(["route", ROUTE, "--machine", str(profile)]) == 0
    text = capsys.readouterr().out.splitlines()
    assert text[1] == (f"  on this machine: not prepared (area mlT is not prepared on this machine ({folder}): "
                       "./mapnav area prepare mlT); its rows (the start, goal, request, L* and seed) live in its "
                       "store, drawn there by ./mapnav area draw mlT once it is prepared")
    assert not any(line.startswith("  start ") for line in text) and not folder.exists()
    assert main(["route", "area_mlT-L1-dev-0003", "--machine", str(profile)]) == 2
    assert "expected a MapLadder episode slot" in capsys.readouterr().err
