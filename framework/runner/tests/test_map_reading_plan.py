"""The planned reading of a run (round 3, R): before the method starts, the runner plans which reading of its level's
map the method will read (``episode.planned_parse``: the map's entry in the method's parse cache by the parse step,
as the ladder plans a rung's), writes it into the row identity (``planned_parse``), refuses a run whose method and
evaluation side would read two readings (``episode.reading_problem``, READING_MISMATCH), and after the run compares
what the method read with the plan in one function for every run (``post_checks.parse_problem``, the ladder's too);
a mismatch is an evaluation-side fault: the method is not failed, and the record is never scored, so it joins no row
(``post_checks.parse_cache_integrity``, ``integrity.parse_cache_changed``, ``pairing.integrity_refusal``). The committed areas are checked against the pre-run rules
from repository files alone."""
import json
from pathlib import Path
import shutil
from types import SimpleNamespace

import pytest

from mapnav_eval.provenance import file_sha256
from mapnav_runner import designs, episode, episode_record, machine as machine_mod, post_checks, scoring
from mapnav_runner.paths import REPO
from mapnav_toolkit import map_parse

import pin_design_contract as pin
import test_episode
from test_episode import EPISODE, TRUE_START_NODE, _scored, cpu_run  # noqa: F401 - cpu_run: the whole-episode fixture

L2_MAP = REPO / "data" / "maps" / "area_C" / "L2" / "map.png"            # EPISODE's level's map
L2_PARSE = REPO / "data" / "areas" / "area_C" / "L2" / "prior" / "topology.json"   # area C's evaluation-side parse


COMMITTED = map_parse.CACHE                     # the committed cache, whatever a test puts in its place


def committed_l2():
    """The committed cache's reading of EPISODE's level's map."""
    found = map_parse.cached(file_sha256(L2_MAP), cache=COMMITTED)
    return {"key_id": found.key.id, "topology_sha256": found.topology_sha256}


# ----- R1: the plan -------------------------------------------------------------------------------------------------
def test_the_planned_reading_is_the_maps_entry_in_the_cache_and_none_for_a_run_that_reads_none():
    """``planned_parse`` asks the harness's contract (as the method's own map-reading stage does): a harness that reads
    no parse, and a blank-map run, plan none, an unknown map no refusal for them; a run that reads one plans its map's
    entry by the parse step, and a map the cache lacks is refused with the command that parses it."""
    nav = designs.get("mip_nav")
    assert episode.planned_parse(nav, {}, file_sha256(L2_MAP)) == committed_l2()
    assert committed_l2()["topology_sha256"] == file_sha256(L2_PARSE)        # the entry holds area C's L2 parse
    for design, options in ((designs.get("oracle_route"), {}), (designs.get("random_walk"), {}),
                            (designs.get("mapgpt"), {}), (nav, {"map_condition": "blank"})):
        assert episode.planned_parse(design, options, "0" * 64) is None
    with pytest.raises(ValueError, match=r"mip_nav reads a parse of its map, and the method's parse cache holds none "
                                         r"of that map \(sha256 000000000000\.\.\.\): parse it first, with "
                                         r"\./mapnav parse-map"):
        episode.planned_parse(nav, {}, "0" * 64)


def test_the_reading_step_is_derived_in_one_place_for_the_reader_and_the_plan(monkeypatch):
    """``Design.reading_step_in`` is the one place a run's reading step comes from: ``map_reader_in`` names it and
    ``planned_reading`` looks its entry up by it. Shown by a stand-in step: the reader and the plan's lookup both
    follow it (the plan then misses, as no entry of that step is cached); a run that reads none has no step."""
    import dataclasses
    nav = designs.get("mip_nav")
    assert nav.reading_step_in({}) is map_parse.PARSE_STEP and nav.map_reader_in({}) == map_parse.PARSE_STEP.reader
    assert nav.reading_step_in({"map_condition": "blank"}) is None and nav.map_reader_in({"map_condition": "blank"}) \
        == map_parse.NO_READER
    assert designs.get("random_walk").reading_step_in({}) is None and designs.get("random_walk").map_reader_in({}) is None
    other = dataclasses.replace(map_parse.PARSE_STEP, effort="high")
    monkeypatch.setattr(type(nav), "reading_step_in", lambda self, options=None: other)
    assert nav.map_reader_in({}) == other.reader != map_parse.PARSE_STEP.reader
    with pytest.raises(ValueError, match="holds none of that map"):
        designs.planned_reading(nav, {}, file_sha256(L2_MAP))


def _spec(m, design="mip_nav", mode="dry-run", **kw):
    models = pin.named(design) if design == "mip_nav" else None
    return episode.make_spec(design, EPISODE, m, models=models, mode=mode, setting="U", purpose="diagnostic", **kw)


def test_the_plan_is_made_before_the_run_and_written_into_the_row_identity(built_inputs, tmp_path):
    """``prepare`` plans the reading of a run whose design reads a parse, and ``planned_identity`` (report.json's
    ``row_identity`` is written from the same fields before the method starts) carries it; a run that reads none
    (random_walk, a blank-map run) and a placement run (no method starts) carry none."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    spec = _spec(m)
    ready = episode.prepare(spec, m, built_inputs)
    assert ready["planned_parse"] == committed_l2()
    identity = episode.planned_identity(spec, ready, m)
    assert identity["planned_parse"] == committed_l2() and identity["map_reader"] == map_parse.PARSE_STEP.reader
    for other in (_spec(m, "random_walk"), _spec(m, options={"map_condition": "blank"}), _spec(m, mode="placement")):
        ready = episode.prepare(other, m, built_inputs)
        assert ready["planned_parse"] is None and "planned_parse" not in episode.planned_identity(other, ready, m)
    assert not (tmp_path / "experiments").exists()


def _cache_with(tmp_path, topology: dict, name="cache") -> Path:
    """A parse cache of the test's own holding one entry for EPISODE's level's map, by the parse step's own writer
    (``map_parse.write_parse``), with ``topology`` and the committed entry's provenance."""
    cache = tmp_path / name
    committed = COMMITTED / committed_l2()["key_id"]
    provenance = json.loads((committed / map_parse.ENTRY).read_text())["provenance"]
    map_parse.write_parse(L2_MAP, topology, provenance=provenance, cache=cache)
    return cache


# ----- R4: before the run -------------------------------------------------------------------------------------------
def test_a_run_whose_method_would_read_another_reading_than_the_evaluation_side_places_is_refused(
        built_inputs, tmp_path, monkeypatch):
    """The control: a cache holding the committed entry under its key (copied byte for byte) plans that reading, and the
    run passes, its evaluation side placing the same topology. The same map's entry over another topology (its first
    place renamed: a cache changed under the key after the inputs were built) is refused READING_MISMATCH before any
    run folder, naming both topologies and where the evaluation side's comes from; an empty cache refuses the run as
    a map the cache lacks."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    same = tmp_path / "same"
    shutil.copytree(COMMITTED / committed_l2()["key_id"], same / committed_l2()["key_id"])
    monkeypatch.setattr(map_parse, "CACHE", same)
    assert episode.prepare(_spec(m), m, built_inputs)["planned_parse"] == committed_l2()
    body = json.loads(L2_PARSE.read_text())
    body["places"][0]["name"] = body["places"][0]["name"] + " (another reading)"
    monkeypatch.setattr(map_parse, "CACHE", _cache_with(tmp_path, body))
    other = map_parse.cached(file_sha256(L2_MAP))
    assert other.key.id == committed_l2()["key_id"] and other.topology_sha256 != committed_l2()["topology_sha256"]
    for mode in ("dry-run", "full"):
        with pytest.raises(episode.Refused) as refused:
            episode.prepare(_spec(m, mode=mode), m, built_inputs)
        words = str(refused.value)
        assert words.startswith(f"READING_MISMATCH: episode {EPISODE}: the method would read parse "
                                f"{other.key.id[:12]} of level L2's map (topology {other.topology_sha256[:12]}"), words
        assert (f"the evaluation side places topology {file_sha256(L2_PARSE)[:12]} (the area's inputs place it from "
                f"{L2_PARSE}") in words
    assert episode.prepare(_spec(m, "random_walk"), m, built_inputs)["planned_parse"] is None    # reads no parse
    monkeypatch.setattr(map_parse, "CACHE", tmp_path / "empty")
    with pytest.raises(episode.Refused, match="holds none of that map"):
        episode.prepare(_spec(m, mode="full"), m, built_inputs)
    assert not (tmp_path / "experiments").exists()


def test_a_dry_run_lists_a_missing_reading_among_what_a_full_run_needs(built_inputs, tmp_path, monkeypatch):
    """Review N3: a dry run of a run whose map the cache lacks does not raise; it lists the missing reading, with its
    reason, among what a full run of it would need (``would_need``), and a placement run (no method) needs none. The
    control: with the committed cache it lists no reading. A full run is refused for it (the test above)."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    assert not any("its map's reading" in need for need in episode.dry_run(_spec(m), m, built_inputs)["would_need"]["full"])
    monkeypatch.setattr(map_parse, "CACHE", tmp_path / "empty")
    needs = episode.dry_run(_spec(m), m, built_inputs)["would_need"]
    assert [n for n in needs["full"] if n.startswith("its map's reading: ")] == [
        f"its map's reading: mip_nav reads a parse of its map, and the method's parse cache holds none of that map "
        f"(sha256 {file_sha256(L2_MAP)[:12]}...): parse it first, with {map_parse.PARSE_COMMAND}"]
    assert not any("its map's reading" in n for n in needs["placement"])


def test_the_pre_run_refusal_of_a_mapladder_area_names_its_manifest_pin():
    """For a MapLadder area the evaluation side's parse is its manifest's pin: the refusal says so; a run that reads no
    parse, or whose level the evaluation side places no parse of, is never refused for it."""
    spec = SimpleNamespace(area="mlC", level="L1", episode_id="area_mlC-L1-dev-0001")
    planned = {"key_id": "a" * 64, "topology_sha256": "b" * 64}
    assert episode.pre_run_reading_problem(spec, planned, {"topology_sha256": "b" * 64}, {}) is None      # the control
    words = episode.pre_run_reading_problem(spec, planned, {"topology_sha256": "c" * 64}, {})
    assert words.startswith("READING_MISMATCH: ") and "topology bbbbbbbbbbbb" in words
    assert "places topology cccccccccccc (the manifest data/mapladder/area_mlC.json pins it as parses.L1)" in words
    assert episode.pre_run_reading_problem(spec, None, {"topology_sha256": "c" * 64}, {}) is None
    assert episode.pre_run_reading_problem(spec, planned, None, {}) is None


def _committed_reading_problems(manifests, area_c_levels):
    """What the two pre-run rules find on committed data, read from repository files only: for each manifest
    ({name: doc}) and each level it pins, the pin's key is the parse step's key for the pinned map and the cache's
    entry under it holds the pinned topology; for each of area C's levels (({level: (map path, inputs' parse path)}),
    the cache's entry for its map holds the inputs' parse. Returns (levels checked, problems)."""
    checked, problems = [], []
    for name, doc in manifests.items():
        files = {**doc["files"], **{k: v for key in ("silent_levels", "redesign_levels")       # a silent level's map
                                     for b in (doc.get(key) or {}).values()                    # (fw-64) and a
                                     for k, v in b["files"].items()}}                          # redesigned level's
        for level, pin_ in sorted(doc["parses"].items()):
            if pin_ is None:
                continue
            checked.append(f"{name} {level}")
            map_sha = files[f"maps/{level}/map.png"]["sha256"]
            step_key = map_parse.ParseKey.of(map_sha, map_parse.PARSE_STEP).id
            if pin_["key"] != step_key:
                problems.append(f"{name} {level}: pinned key {pin_['key'][:12]} is not the parse step's {step_key[:12]}")
            found = map_parse.cached(map_sha)
            if found is None or found.topology_sha256 != pin_["topology_sha256"]:
                problems.append(f"{name} {level}: the method would read {found and found.topology_sha256[:12]}, the "
                                f"evaluation side places {pin_['topology_sha256'][:12]}")
    for level, (map_path, parse_path) in sorted(area_c_levels.items()):
        checked.append(f"C {level}")
        found = map_parse.cached(file_sha256(map_path))
        if found is None or found.topology_sha256 != file_sha256(parse_path):
            problems.append(f"C {level}: the method would read {found and found.topology_sha256[:12]}, the evaluation "
                            f"side places {file_sha256(parse_path)[:12]}")
    return checked, problems


def test_every_committed_area_passes_the_pre_run_rules():
    """R4 on the committed areas, from repository files only (no area store, no truth): every level a MapLadder
    manifest pins (``data/mapladder``) pins the parse step's key for its pinned map, and the cache's entry under it holds
    the pinned topology; each of area C's parsed levels (its inputs' parse, ``data/areas/area_C/<L>/prior``) is the
    cache's entry for its map. Control first: the same instrument finds a tampered manifest (another key, another
    topology) and a level whose inputs' parse is another file."""
    manifests = {p.stem: json.loads(p.read_text()) for p in sorted((REPO / "data" / "mapladder").glob("area_*.json"))}
    area_c = {L: (REPO / "data" / "maps" / "area_C" / L / "map.png",
                  REPO / "data" / "areas" / "area_C" / L / "prior" / "topology.json")
              for L in ("L0", "L1", "L2") if (REPO / "data" / "areas" / "area_C" / L / "prior" / "topology.json").is_file()}
    assert sorted(area_c) == ["L1", "L2"]                       # L0 has no parse: a run that reads one is refused
    tampered = json.loads(json.dumps(manifests["area_mlC"]))
    tampered["parses"]["L1"]["key"] = "0" * 64
    tampered["parses"]["L2"]["topology_sha256"] = "0" * 64
    _, found = _committed_reading_problems({"area_mlC": tampered}, {"L2": (area_c["L2"][0], area_c["L1"][1])})
    assert [p.split(":")[0] for p in found] == ["area_mlC L1", "area_mlC L2", "C L2"], found
    checked, problems = _committed_reading_problems(manifests, area_c)
    # Every level a manifest pins a reading of is checked, and area C's two. The count is the manifests' own (a study
    # area's reading may be unpinned to be read again, and the test's first form pinned 6 manifests and 29 levels,
    # which went stale unseen behind a KeyError when N02's redesigned level L0B was pinned); the control is that the
    # development areas' levels are all there: N02's L1 to L4 of engine 1.8.0 are not read yet (fw-63), its redesigned
    # level L0B is, and its silent levels name no model reading since the clean round (their texts are the drawn
    # reader's).
    pinned = [f"{name} {L}" for name, doc in manifests.items() for L, pin_ in sorted(doc["parses"].items())
              if pin_ is not None]
    assert checked == pinned + ["C L1", "C L2"], checked
    dev = {f"area_ml{a} {L}" for a in ("A", "C", "H2") for L in ("L0", "L1", "L2", "L3", "L4")}
    assert dev | {"area_mlN02 L0", "area_mlN02 L0B"} <= set(checked), checked
    assert not any(c.startswith("area_mlN02 ") and c.split()[1] in ("L1", "L2", "L3", "L4") for c in checked)
    assert problems == []


# ----- R5: after the run --------------------------------------------------------------------------------------------
PLANNED = {"key_id": "a" * 64, "topology_sha256": "b" * 64}


def test_the_after_run_comparison_is_one_function_for_every_run_and_the_ladder():
    """``post_checks.parse_problem``: the plan's parse passes; another key, the same key over another topology and a
    parse read where none is planned do not, each in words; a method that left no record says nothing. The ladder's
    ``parse_problem`` is the same function in its own word (rung)."""
    from mapnav_runner import ladder
    assert post_checks.parse_problem(dict(PLANNED), PLANNED) is None
    assert post_checks.parse_problem(None, PLANNED) is None
    assert post_checks.parse_problem({**PLANNED, "key_id": "c" * 64}, PLANNED) == \
        "it read the parse cccccccccccc, not the run's aaaaaaaaaaaa"
    assert post_checks.parse_problem({**PLANNED, "topology_sha256": "d" * 64}, PLANNED) == \
        "it read the parse aaaaaaaaaaaa, not the run's aaaaaaaaaaaa (topology dddddddddddd read, bbbbbbbbbbbb planned)"
    assert post_checks.parse_problem(dict(PLANNED), None) == "it read the parse aaaaaaaaaaaa in a run that reads none"
    report = {"method_map_parse": {**PLANNED, "topology_sha256": "d" * 64}}
    assert ladder.parse_problem(report, PLANNED) == post_checks.parse_problem(
        report["method_map_parse"], PLANNED, where="rung")


def _verdict(report, result):
    ep = SimpleNamespace(report=report, method=Path("/nonexistent"), watchdog=None, wall_timeout=False,
                         gate={"pass": True}, exit_status=0, result=result, map_free=False, place_free=False,
                         server_exit=None)
    post_checks.verdict(ep)
    return report


OTHER = {"key_id": "a" * 64, "topology_sha256": "d" * 64}       # the same key over another topology
SAME, CHANGED, GONE = {"reading": dict(PLANNED)}, {"reading": dict(OTHER)}, {"error": "the cache holds none of that map"}
METHODS = "the method's own records are not the reading planned before it started, while the parse cache still holds"


def _checked(read, named, after, result=True):
    reader = map_parse.PARSE_STEP.reader
    result = ({"declared_arrival": True, "termination": "declared_arrival", "details": {},
               "map_reading": {"reader": reader, "parse_sha256": named}} if result else None)
    report = {"config_check": {"ok": True}, "events_check": {}, "arrival_check": {"ok": True},
              "eval_client_check": {"problem": None}, "truth_dump": {}, "map_reader": reader, "planned_parse": PLANNED}
    report["map_reading"] = post_checks.map_reading(result, reader, PLANNED, read, after)
    return _verdict(report, result)


@pytest.mark.parametrize("read, named, words", [
    ({**PLANNED, "key_id": "c" * 64}, "b" * 64, "it read the parse cccccccccccc, not the run's aaaaaaaaaaaa"),
    (dict(OTHER), "d" * 64, "(topology dddddddddddd read, bbbbbbbbbbbb planned)"),
    ({}, "b" * 64, "it read the parse None, not the run's aaaaaaaaaaaa"),
    ({"unreadable": "JSONDecodeError: x", "placed_by_evaluation": None}, "b" * 64,
     "its map_parse.json is not a parse record (JSONDecodeError: x)"),
    (None, "b" * 64, "it wrote no map_parse.json, though its run planned the reading aaaaaaaaaaaa"),
    (dict(PLANNED), "d" * 64, "its result.json names the reading dddddddddddd, not the planned topology bbbbbbbbbbbb"),
    (dict(PLANNED), None, "its result.json names the reading None, not the planned topology bbbbbbbbbbbb"),
])
def test_records_that_disagree_with_a_cache_still_as_planned_fail_the_method_and_keep_its_record(read, named, words):
    """Ruling 1, the method's direction: the cache entry read again after the run is still the plan, and the method's
    own records name another reading, a malformed record or none: the method's failure (``problem``, ``verdict``:
    METHOD_FAILED, class C, as a wrong reader), and no evaluation-side fault, so its record is kept and scored as a
    failure (no integrity flag). The control: records that agree pass all three."""
    control = _checked(dict(PLANNED), "b" * 64, SAME)
    assert control["method_failure"] is None and control["status"] in scoring.OK_STATUSES
    assert post_checks.parse_cache_integrity(control) == {} and "cache_problem" not in control["map_reading"]
    report = _checked(read, named, SAME)
    assert report["status"] == "METHOD_FAILED" and report["method_failure"].startswith(METHODS), report
    assert words in report["method_failure"], report["method_failure"]
    assert "cache_problem" not in report["map_reading"] and post_checks.parse_cache_integrity(report) == {}
    assert _checked(read, named, None)["status"] == "METHOD_FAILED"      # not read again: the method's word stands


@pytest.mark.parametrize("read, named", [(dict(PLANNED), "b" * 64), (dict(OTHER), "d" * 64), (None, None)])
@pytest.mark.parametrize("after, words", [
    (CHANGED, "the parse cache's entry for the run's map changed while it ran: planned aaaaaaaaaaaa (topology "
              "bbbbbbbbbbbb), after the run aaaaaaaaaaaa (topology dddddddddddd)"),
    (GONE, "the parse cache's entry aaaaaaaaaaaa planned for the run (topology bbbbbbbbbbbb) cannot be read after it: "
           "the cache holds none of that map"),
])
def test_a_cache_entry_that_changed_under_the_run_is_an_evaluation_side_fault_whatever_the_method_wrote(
        read, named, after, words):
    """Ruling 1, the evaluation side's direction: the entry read again after the run is not the plan (another topology
    under the key, or no entry): ``cache_problem``, the record flagged (``integrity.parse_cache_changed``), and the method
    not failed for its reading, whether its records agree with the plan, name the new entry or name nothing."""
    report = _checked(read, named, after)
    assert report["method_failure"] is None and report["status"] in scoring.OK_STATUSES, report
    assert report["map_reading"]["cache_problem"] == words and "problem" not in report["map_reading"]
    planned_after = (after.get("reading") or {}).get("topology_sha256")
    assert post_checks.parse_cache_integrity(report) == {"parse_cache_changed": {
        "key_id": PLANNED["key_id"], "planned_topology_sha256": PLANNED["topology_sha256"],
        "after_topology_sha256": planned_after, "why": words}}


def test_a_run_without_a_result_is_asked_nothing_it_wrote_but_its_cache_is_still_read_again():
    """Re-check S2: a method that crashed, or was stopped, before writing its result.json failed already (its verdict
    stays so): nothing it wrote about its reading is held against it, and with the entry still the plan ``map_reading``
    is None and its record gets no flag. Its cache is still read again (``map_reading_check``): an entry that changed or
    vanished under the run, for example before the method could read it, is ``cache_problem`` and flags the record
    (``parse_cache_changed``), as for a run with a result."""
    for read in (None, dict(OTHER), dict(PLANNED)):
        report = {"planned_parse": PLANNED, "map_reader": "r"}
        report["map_reading"] = post_checks.map_reading(None, "r", PLANNED, read, SAME)          # the control
        assert report["map_reading"] is None and post_checks.parse_cache_integrity(report) == {}
        for after, topology in ((CHANGED, OTHER["topology_sha256"]), (GONE, None)):
            report["map_reading"] = post_checks.map_reading(None, "r", PLANNED, read, after)
            assert "problem" not in report["map_reading"] and report["map_reading"]["cache_problem"]
            assert post_checks.parse_cache_integrity(report)["parse_cache_changed"]["after_topology_sha256"] == topology
    ep = SimpleNamespace(report={"planned_parse": PLANNED, "map_reader": "r", "inputs_sha256": {"map": "0" * 64},
                                 "method_map_parse": None}, result=None, design=designs.get("mip_nav"),
                         spec=SimpleNamespace(options={}))
    checked = post_checks.map_reading_check(ep)                   # read again: no entry of that map in the cache
    assert checked["cache_problem"].startswith(f"the parse cache's entry {PLANNED['key_id'][:12]} planned for the run")


def test_the_cache_is_read_again_by_the_lookup_that_planned_it():
    """``cache_after`` reads the run's map's entry by its design's reading step (``designs.planned_reading``): area C's
    L2 map gives the committed reading; a map the cache lacks, and a report without a map sha256, are errors in words,
    which ``cache_change`` turns into a change."""
    nav = designs.get("mip_nav")
    assert post_checks.cache_after(nav, {}, file_sha256(L2_MAP)) == {"reading": committed_l2()}
    assert "holds none of that map" in post_checks.cache_after(nav, {}, "0" * 64)["error"]
    assert "no input map sha256" in post_checks.cache_after(nav, {}, None)["error"]
    assert post_checks.cache_change(committed_l2(), {"reading": committed_l2()}) is None


def test_a_reader_not_as_planned_still_fails_the_method_and_a_raised_check_keeps_the_record_out():
    """The reader check is unchanged (another reader is the method's failure, P24), whatever the reading, even when the
    cache changed under the run; a map-reading check that raised in a run that planned a reading leaves what it ran on
    unknown, so its record is not scored; in a run that planned none it keeps the record (nothing to compare)."""
    result = {"declared_arrival": True, "termination": "declared_arrival", "details": {},
              "map_reading": {"reader": "other", "parse_sha256": "b" * 64}}
    for after in (SAME, CHANGED):
        report = {"config_check": {"ok": True}, "events_check": {}, "arrival_check": {"ok": True},
                  "eval_client_check": {"problem": None}, "truth_dump": {}, "map_reader": "r", "planned_parse": PLANNED}
        report["map_reading"] = post_checks.map_reading(result, "r", PLANNED, PLANNED, after)
        _verdict(report, result)
        assert report["status"] == "METHOD_FAILED" and report["method_failure"].startswith("the method read the map as")
    raised = {"reader": None, "error": {"type": "KeyError", "message": "x"}}
    assert post_checks.parse_cache_integrity({"planned_parse": PLANNED, "map_reading": raised}) == {
        "parse_cache_unchecked": "KeyError"}
    assert post_checks.parse_cache_integrity({"map_reading": raised}) == {}


def test_a_map_parse_json_that_is_no_object_is_recorded_as_unreadable_never_a_failed_check(tmp_path):
    """``method_map_parse`` reads what the method wrote: a file that is not JSON, or JSON that is not an object, is
    recorded as ``unreadable`` (the map-reading check then fails the method for it), never an exception that would
    fail the run as the runner's."""
    (tmp_path / post_checks.MAP_PARSE_RECORD).write_text("{not json")
    assert post_checks.method_map_parse(tmp_path, None)["unreadable"].startswith("JSONDecodeError")
    (tmp_path / post_checks.MAP_PARSE_RECORD).write_text("[1]")
    assert post_checks.method_map_parse(tmp_path, None)["unreadable"] == "a JSON list, not an object"
    (tmp_path / post_checks.MAP_PARSE_RECORD).write_text(json.dumps(PLANNED))
    assert post_checks.method_map_parse(tmp_path, None) == {**PLANNED, "placed_by_evaluation": None}


def test_record_checks_flag_a_changed_cache_in_integrity_and_the_score_stage_scores_it(tmp_path, monkeypatch):
    """The integrity route (round 3, R): ``episode_record.record_checks`` copies the post check's finding into the
    record's ``integrity`` (``parse_cache_changed`` with both topologies, or ``parse_cache_unchecked`` when the check
    raised), as it does ``client_text`` and ``pictures``; a record whose reading was the plan, or whose method was
    failed for its own records, gets no flag. ``episode_record.score`` refuses none of them for scoring: each goes on
    to its run fields."""
    from mapnav_eval.score import new_record
    base = {"leak_scan": {"clean": True, "hits_total": 0}, "pictures_check": None, "channel_reads": None,
            "planned_parse": PLANNED, "models": {}}

    def checked(map_reading):
        rec = new_record(run_id="r")
        return episode_record.record_checks(rec, {**base, "map_reading": map_reading})["integrity"]
    assert "parse_cache_changed" not in checked({"reader": "r", "parse_sha256": "b" * 64})            # the control
    assert "parse_cache_changed" not in checked({"reader": "r", "problem": METHODS + ": x"})
    flagged = checked({"reader": "r", "cache_problem": "the entry changed", "cache_after": dict(CHANGED)})
    assert flagged["parse_cache_changed"] == {"key_id": PLANNED["key_id"],
                                              "planned_topology_sha256": PLANNED["topology_sha256"],
                                              "after_topology_sha256": OTHER["topology_sha256"],
                                              "why": "the entry changed"}
    assert checked({"reader": None, "cache_problem": "gone", "cache_after": dict(GONE)})["parse_cache_changed"][
        "after_topology_sha256"] is None
    assert checked({"reader": None, "error": {"type": "KeyError"}})["parse_cache_unchecked"] == "KeyError"
    trace = tmp_path / "trace"
    trace.mkdir()
    (trace / "episode_truth.json").write_text(json.dumps({"doors": {}}))
    monkeypatch.setattr(episode_record, "new_record", lambda *a, **k: {"ids": {"models": {}}})
    monkeypatch.setattr(episode_record, "record_checks", lambda record, report: record)

    class Reached(Exception):
        pass

    def run_fields(*a, **k):
        raise Reached()
    monkeypatch.setattr(scoring, "run_fields", run_fields)
    monkeypatch.setattr(scoring, "failure_of", lambda *a, **k: None)
    for reading in ({"reader": "r"}, {"reader": "r", "cache_problem": "x", "cache_after": dict(CHANGED)}):
        report = {"method_source": {}, "harness": {}, "row_identity": {}, "planned_parse": PLANNED,
                  "map_reading": reading, "status": "COMPLETED", "truth_dump": {}}
        ep = SimpleNamespace(spec=SimpleNamespace(rerun_of=None), rc=None, report=report, truth=tmp_path,
                             method=tmp_path / "method", seed=None, t_start=None, t_end=None, ready={"row": {}},
                             result=None, method_wall_s=None, failed=None, watchdog=None, server_exit=None,
                             launch=SimpleNamespace(console=None), provider=None)
        with pytest.raises(Reached):
            episode_record.score(ep)
        assert "scoring_refused" not in report


# ----- a whole episode of a stand-in that reads a parse --------------------------------------------------------------
# The stand-in method of test_episode, made a harness that reads a parse: after its trip it reads its map's parse as
# every harness does (``mapnav_toolkit.map_parse.read_map``), writes its record (map_parse.json) and names its reading
# in result.json. MODE "elsewhere": its records name another reading of the same key; "nothing": it writes no
# map_parse.json; "changed": it reads as planned, then replaces the entry in the cache the runner plans from
# (CHANGE_CACHE, the test's copy), as a same-user process changing the cache during a run would.
READS_A_PARSE = """
from mapnav_toolkit.map_parse import read_map
reading = read_map(a.map)
record, named = reading.parse.record(), dict(reading.record)
if MODE == "elsewhere":
    record["topology_sha256"] = named["parse_sha256"] = "0" * 64
if MODE != "nothing":
    (records / "map_parse.json").write_text(json.dumps(record))
result = json.loads((records / "result.json").read_text())
(records / "result.json").write_text(json.dumps({**result, "map_reading": named}))
if MODE == "vanished":            # the entry the runner planned from is gone before the method could read it:
    import shutil                  # its read_map is refused, so it writes no result and exits as a refusal
    shutil.rmtree(Path(CHANGE_CACHE) / record["key_id"])
    (records / "result.json").unlink()
    (records / "map_parse.json").unlink()
    sys.exit(2)
if MODE == "changed":
    import shutil
    from mapnav_toolkit.map_parse import ENTRY, TOPOLOGY, write_parse
    folder = Path(CHANGE_CACHE) / record["key_id"]
    body = json.loads((folder / TOPOLOGY).read_text())
    body["places"][0]["name"] += " (changed under the run)"
    provenance = json.loads((folder / ENTRY).read_text())["provenance"]
    shutil.rmtree(folder)
    write_parse(a.map, body, provenance=provenance, cache=CHANGE_CACHE)
"""


@pytest.mark.parametrize("mode", ["honest", "elsewhere", "nothing", "changed", "vanished"])
def test_a_whole_episode_records_its_planned_reading_and_tells_whose_a_disagreement_is(
        cpu_run, tmp_path, monkeypatch, capsys, mode):
    """Through the runner, on the CPU world: the run's report and its record carry the planned reading (the cache's
    entry for area C's L2 map) beside its reader; the method's reading as planned is scored (the control). A method
    whose records name another reading, or none, is failed (METHOD_FAILED, class C) and its record kept and scored. A
    cache entry replaced during the run (the runner's cache, a copy of the committed entry) is the evaluation side's
    fault: the method not failed, the record scored and kept, flagged ``integrity.parse_cache_changed``, and refused
    by every comparison (``pairing.integrity_refusal``)."""
    monkeypatch.setattr(test_episode, "STAND_IN_CONTRACT", {**test_episode.STAND_IN_CONTRACT, "reads_map_parse": True})
    cache = tmp_path / "runner_cache"
    shutil.copytree(COMMITTED / committed_l2()["key_id"], cache / committed_l2()["key_id"])
    monkeypatch.setattr(map_parse, "CACHE", cache)
    script = tmp_path / "stand_in_method.py"
    script.write_text(test_episode.STAND_IN_METHOD + f"MODE = {mode!r}\nCHANGE_CACHE = {str(cache)!r}\n"
                      + READS_A_PARSE)
    status, report, trial = cpu_run(TRUE_START_NODE, run_name=f"reads-{mode}")
    assert report["planned_parse"] == committed_l2() == report["row_identity"]["planned_parse"]
    assert report["row_identity"]["map_reader"] == map_parse.PARSE_STEP.reader
    if mode == "honest":
        assert status == episode.EXIT_OK and report["status"] == "COMPLETED", report.get("error")
        assert "problem" not in report["map_reading"] and "cache_problem" not in report["map_reading"]
        assert report["method_map_parse"]["placed_by_evaluation"] is True
        assert _scored(trial)["identity"]["planned_parse"] == committed_l2()
    elif mode in ("elsewhere", "nothing"):
        assert status == episode.EXIT_FAILED and report["status"] == "METHOD_FAILED", report.get("error")
        assert report["method_failure"].startswith(METHODS)
        assert ("(topology 000000000000 read" if mode == "elsewhere" else "it wrote no map_parse.json") \
            in report["method_failure"]
        assert "scoring_refused" not in report and "parse_cache_changed" not in _scored(trial)["integrity"]
        record = _scored(trial)
        assert record["failure_class"] == "C" and record["identity"]["planned_parse"] == committed_l2()
    elif mode == "vanished":           # re-check S2: no result, the entry gone: still a failure, and flagged
        assert report["status"] == "METHOD_FAILED" and report["method_result"] is None, report.get("error")
        assert report["map_reading"]["cache_problem"].startswith(
            f"the parse cache's entry {committed_l2()['key_id'][:12]} planned for the run")
        record = _scored(trial)
        assert record["integrity"]["parse_cache_changed"]["after_topology_sha256"] is None
        from mapnav_eval.score import integrity_refusal
        assert "none readable after the run" in integrity_refusal(record, "comparison")
    else:
        assert status == episode.EXIT_OK and report["method_failure"] is None       # scored: a clean run's exit
        assert report["status"] == "COMPLETED", report.get("error")
        assert report["map_reading"]["cache_problem"].startswith(
            "the parse cache's entry for the run's map changed while it ran: planned "
            f"{committed_l2()['key_id'][:12]} (topology {committed_l2()['topology_sha256'][:12]}), after the run "
            f"{committed_l2()['key_id'][:12]} (topology ")
        assert "scoring_refused" not in report and report["evaluation"]          # scored, its record kept
        from mapnav_eval.score import integrity_refusal
        record = _scored(trial)                                                   # it validates against the schema
        changed = record["integrity"]["parse_cache_changed"]
        assert (changed["key_id"], changed["planned_topology_sha256"]) == (committed_l2()["key_id"],
                                                                           committed_l2()["topology_sha256"])
        assert changed["after_topology_sha256"] not in (None, committed_l2()["topology_sha256"])
        assert record["failure_class"] is None and record["identity"]["planned_parse"] == committed_l2()
        assert integrity_refusal(record, "comparison").startswith(
            "the parse cache's entry its map reading was planned from changed while it ran")
        assert integrity_refusal(record, "diagnostic") is None
        from mapnav_runner import compare_cli
        capsys.readouterr()
        records, _ = compare_cli.load_records([trial.parent])          # a diagnostic run: read, and warned of
        assert [r["ids"]["run_id"] for r in records] == [trial.name]
        assert (f"warning: diagnostic run {trial.name}: the parse cache entry its map reading was planned from changed "
                "under it") in capsys.readouterr().err


def test_a_class_d_rerun_of_a_record_made_before_the_key_is_refused_as_another_row(tmp_path):
    """R6: a re-run (``--rerun-of``) must plan the superseded record's identity, key by key
    (``reruns.check_identity``); a record made before ``planned_parse`` names none, so a re-run that plans one is
    refused, naming the key (a re-run on new code is not the same condition). Control: the same identity without the
    key is accepted."""
    from mapnav_eval.score import new_record, record_identity
    from mapnav_runner import reruns
    old = new_record(identity={"config_sha256": "c" * 64, "sandbox_level": "L0",
                               "map_reader": map_parse.PARSE_STEP.reader}, run_id="old")
    (tmp_path / reruns.RECORD).parent.mkdir(parents=True)
    (tmp_path / reruns.RECORD).write_text(json.dumps(old))
    rerun = {"run_folder": str(tmp_path), "run_id": "old"}
    planned = dict(record_identity(old))
    reruns.check_identity(rerun, planned)                                       # the control
    with pytest.raises(ValueError, match=r"another row: its row identity differs in planned_parse \(None there, "):
        reruns.check_identity(rerun, {**planned, "planned_parse": committed_l2()})


def test_a_resumed_sweeps_row_check_takes_a_row_of_two_areas_and_refuses_two_readings_of_one_map(tmp_path):
    """R2 through a resumed sweep's row check (``sweep.identity_problem``, which reads the done runs' records and
    metas and calls ``check_record_row``): a row of two areas' runs, one reading per parse key, is one row (the
    control); the same row with one map's key over two topologies is refused, naming the key."""
    from mapnav_eval.score import new_record
    from mapnav_runner import sweep
    meta = {"scorer": "mapnav-score-8", "sha256": "s" * 64, "harness": {"tag": "t", "commit": "c" * 40},
            "params": {"purpose": "comparison", "run_rules": {"episode_caps": {"max_walk_m": None}}}}

    def run(name, area, key, topology):
        folder = tmp_path / name
        (folder / "evaluation").mkdir(parents=True)
        rec = new_record(identity={"config_sha256": "c" * 64, "sandbox_level": "L0",
                                   "map_reader": map_parse.PARSE_STEP.reader,
                                   "planned_parse": {"key_id": key, "topology_sha256": topology}},
                         method="mip_nav", episode_id=f"area_{area}-L1-dev-0001", area=area, body="point",
                         run_id=name, seed=1, repeat=0, setting="U", map_level="L1")
        (folder / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
        (folder / "evaluation" / "episode_scoring.json").write_text(json.dumps(meta))
        return folder
    two_areas = [run("c1", "C", "a" * 64, "1" * 64), run("m1", "mlC", "b" * 64, "2" * 64)]
    assert sweep.identity_problem({"runs": []}, "mip_nav", two_areas) is None
    again = run("c2", "C", "a" * 64, "3" * 64)
    problem = sweep.identity_problem({"runs": []}, "mip_nav", two_areas + [again])
    assert problem.startswith("mip_nav's row of this sweep: parse key aaaaaaaaaaaa names 2 topologies"), problem


def test_a_resumed_sweep_plans_its_runs_readings_before_it_pays(tmp_path, monkeypatch):
    """Ruling 5 (review S1): before its first run a sweep plans the reading of every run it will run
    (``sweep.readings_problem``: a cache lookup, offline) and holds them with its rows' done records' readings
    (``check_readings``). The control: a done record of area C's L2 reading and a pending run on the same map, the
    cache unchanged, pass. The cache entry changed between the sessions (another topology under the key) refuses the
    sweep before any run, naming the key; a run whose map the cache lacks is named, with every other such run, before
    any run starts (review N4); a failed run it will not retry is not planned."""
    from mapnav_eval.score import new_record
    from mapnav_runner import sweep
    machine = machine_mod.Machine(experiments=tmp_path / "experiments")
    options = ["--purpose", "diagnostic", "--mode", "full"]
    done_dir = tmp_path / "done"
    (done_dir / "evaluation").mkdir(parents=True)
    rec = new_record(identity={"config_sha256": "c" * 64, "sandbox_level": "L0",
                               "map_reader": map_parse.PARSE_STEP.reader, "planned_parse": committed_l2()},
                     method="mip_nav", episode_id=EPISODE, area="C", body="point", run_id="done-1", seed=1, repeat=0,
                     setting="U", map_level="L2")
    (done_dir / "evaluation" / "episode_record.json").write_text(json.dumps(rec))
    (done_dir / "evaluation" / "episode_scoring.json").write_text(json.dumps({"scorer": "s", "sha256": "s" * 64}))
    runs = [{"key": "mip_nav/a/r0", "harness": "mip_nav", "episode": EPISODE, "repeat": 0, "status": "done",
             "run_dir": str(done_dir)},
            {"key": "mip_nav/a/r1", "harness": "mip_nav", "episode": EPISODE, "repeat": 1, "status": "pending"}]
    plan, manifest = {"run_options": options, "runs": runs}, {"runs": runs}
    assert sweep.readings_problem(plan, manifest, machine) is None                     # the control
    body = json.loads(L2_PARSE.read_text())
    body["places"][0]["name"] += " (changed between the sessions)"
    monkeypatch.setattr(map_parse, "CACHE", _cache_with(tmp_path, body))
    problem = sweep.readings_problem(plan, manifest, machine)
    assert problem.startswith(f"mip_nav's row of this sweep: parse key {committed_l2()['key_id'][:12]} names 2 "
                              "topologies"), problem
    assert "(to run)" in problem and "nothing is run" in problem
    monkeypatch.setattr(map_parse, "CACHE", tmp_path / "empty")
    later = {**runs[1], "key": "mip_nav/a/r2", "repeat": 2}
    plan2 = {"run_options": options, "runs": [*runs, later]}
    problem = sweep.readings_problem(plan2, {"runs": plan2["runs"]}, machine)
    assert problem.startswith("2 run(s) of this sweep cannot read their map's parse, so nothing is run: "
                              "mip_nav/a/r1: mip_nav reads a parse of its map"), problem
    failed = [runs[0], {**runs[1], "status": "failed"}]
    assert sweep.readings_problem({"run_options": options, "runs": failed}, {"runs": failed}, machine) is None
    assert "cannot read" in sweep.readings_problem({"run_options": options, "runs": failed}, {"runs": failed}, machine,
                                                   retry_failed=True)


def test_a_sweep_whose_runs_cannot_read_their_map_starts_none_of_them(tmp_path, monkeypatch, capsys):
    """Through ``./mapnav sweep run`` (its run executor the sweep tests' stand-in, which records each run it is
    asked to start): with the method's parse cache empty, the sweep of mip_nav on area C's L2 episodes is refused
    before its first run, naming the runs, and starts none; the control, the committed cache, starts them all."""
    import test_sweep
    from mapnav_runner import sweep
    from mapnav_runner.__main__ import main
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"experiments": str(tmp_path / "experiments")}))
    runs = test_sweep.FakeRuns(tmp_path / "experiments")
    monkeypatch.setattr(sweep, "subprocess_executor", runs)
    monkeypatch.setattr(sweep, "planned_run", lambda harness, episode, options, machine: {
        "config_sha256": runs.config(harness), "cap_table": runs.cap_table(), "code_sha256": runs.code})

    def run(name):
        return main(["sweep", "run", "--purpose", "diagnostic", "--harness", "mip_nav", "--episodes",
                     f"{EPISODE},area_C-L2-dev-0030", "--repeats", "1", "--manifest", str(tmp_path / name),
                     "--machine", str(profile), "--mode", "full", "--allow-model-calls", "--max-total-usd", "10"])
    monkeypatch.setattr(map_parse, "CACHE", tmp_path / "empty")
    assert run("m1.json") == 2 and runs.calls == []
    err = capsys.readouterr().err
    assert err.startswith("refused: 2 run(s) of this sweep cannot read their map's parse, so nothing is run: "), err
    monkeypatch.setattr(map_parse, "CACHE", COMMITTED)
    assert run("m2.json") == 0 and len(runs.calls) == 2


def test_arrivals_lists_the_run_folders_refused_for_scoring_apart_from_its_totals(tmp_path, capsys):
    """Ruling 2 (review S3): a run refused for scoring has no record, so ``./mapnav arrivals`` lists the run folders
    whose report.json says ``scoring_refused``, with the reason and their count, after its totals and in none of them;
    ``compare`` warns of them. The control: a run folder scored as usual, and a report.json that is no run folder's (no
    run manifest beside it), are not listed; with none listed the output is as before."""
    from mapnav_runner import arrivals, compare_cli
    from mapnav_runner.run_records import scoring_refused_runs

    def folder(name, report, manifest=True):
        d = tmp_path / "runs" / "h" / name
        d.mkdir(parents=True)
        (d / "report.json").write_text(json.dumps(report))
        if manifest:
            (d / "manifest.json").write_text("{}")
        return d
    folder("scored", {"status": "COMPLETED"})
    folder("stray", {"scoring_refused": {"type": "X", "message": "not a run folder"}}, manifest=False)
    assert scoring_refused_runs([tmp_path / "runs"]) == ([], [])
    assert arrivals.run([tmp_path / "runs"]) == 0 and "not scored" not in capsys.readouterr().out
    refused = folder("refused", {"scoring_refused": {"type": "DoorPolicyMismatch", "message": "no door policy"}})
    assert scoring_refused_runs([tmp_path / "runs"]) == ([
        {"run_folder": str(refused), "type": "DoorPolicyMismatch", "message": "no door policy"}], [])
    assert arrivals.run([tmp_path / "runs"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-2:] == ["not scored: 1 run folder(s) whose report.json says scoring_refused: no record, so in no "
                        "total, row or pairing (round 3, R)", f"  {refused}  DoorPolicyMismatch: no door policy"]
    assert arrivals.run([tmp_path / "runs"], as_json=True) == 0
    assert json.loads(capsys.readouterr().out)["scoring_refused"][0]["type"] == "DoorPolicyMismatch"
    assert compare_cli.load_records([tmp_path / "runs"]) == ([], {})
    assert "warning: 1 run folder(s) under the folders read were refused for scoring" in capsys.readouterr().err


def test_a_report_json_cut_part_way_is_listed_as_unreadable_and_the_readers_go_on(tmp_path, capsys):
    """Re-check S1: a run folder whose report.json is cut part way, beside an open run manifest (a run another session
    is still writing, or one killed while its seal wrote), no longer stops ``./mapnav arrivals`` or ``./mapnav
    compare``: it is listed apart as unreadable, with why, and both go on (arrivals exits 0, compare reads the other
    folders). Control: the same folder with a whole report is not listed."""
    from mapnav_runner import arrivals, compare_cli
    from mapnav_runner.run_records import scoring_refused_runs
    d = tmp_path / "runs" / "h" / "in_progress"
    d.mkdir(parents=True)
    (d / "manifest.json").write_text('{"state": "open"}')
    (d / "report.json").write_text('{"status": "started"}')
    assert scoring_refused_runs([tmp_path / "runs"]) == ([], [])                       # the control
    (d / "report.json").write_text('{"status": "started", "config": {"a"')             # cut part way
    refused, unreadable = scoring_refused_runs([tmp_path / "runs"])
    assert refused == [] and [u["run_folder"] for u in unreadable] == [str(d)]
    assert "Expecting ':' delimiter" in unreadable[0]["why"]
    assert arrivals.run([tmp_path / "runs"]) == 0
    out = capsys.readouterr().out.splitlines()
    assert out[-2] == ("unreadable: 1 run folder(s) whose report.json cannot be read (a run still being written, or "
                       "one killed while it wrote): whether it was scored cannot be told") and out[-1].startswith(f"  {d}  ")
    assert arrivals.run([tmp_path / "runs"], as_json=True) == 0
    assert json.loads(capsys.readouterr().out)["report_unreadable"][0]["run_folder"] == str(d)
    assert compare_cli.load_records([tmp_path / "runs"]) == ([], {})
    assert "warning: 1 run folder(s) under the folders read have a report.json that cannot be read" in \
        capsys.readouterr().err


def _flagged_folder(tmp_path, integrity: dict, purpose: str):
    """One run folder holding a record whose integrity carries ``integrity`` (with a clean leak scan) and a scoring
    meta of ``purpose``."""
    from mapnav_eval.score import new_record
    d = tmp_path / "runs" / "h" / f"r-{purpose}" / "evaluation"
    d.mkdir(parents=True)
    rec = new_record(identity={"config_sha256": "c" * 64}, method="h", episode_id=EPISODE, area="C", body="point",
                     run_id=f"r-{purpose}", seed=1, repeat=0, setting="U", map_level="L2")
    rec["integrity"].update(leak_scan="clean", **integrity)
    (d / "episode_record.json").write_text(json.dumps(rec))
    (d / "episode_scoring.json").write_text(json.dumps({"scorer": "s", "sha256": "s" * 64,
                                                        "params": {"purpose": purpose}}))
    return tmp_path / "runs"


@pytest.mark.parametrize("flag", [{"parse_cache_changed": {"key_id": "a" * 64, "planned_topology_sha256": "b" * 64,
                                                           "after_topology_sha256": None, "why": "gone"}},
                                  {"parse_cache_unchecked": "KeyError"}])
def test_compare_names_a_flagged_records_own_reason_and_warns_of_a_diagnostic_one(tmp_path, monkeypatch, capsys, flag):
    """Re-check N1 and N4: ``compare_cli.load_records`` refuses a folder holding a flagged comparison record, its
    message opening with that record's own reason (not the leak scan's words), and reads a folder holding the same
    record of a diagnostic run, warning of it, for each flag alone (``parse_cache_unchecked`` too: mutant M13). The
    folders' run manifests are not what this tests (``run_manifest.verify`` stood in for: every folder as sealed)."""
    from mapnav_runner import compare_cli, run_manifest
    monkeypatch.setattr(run_manifest, "verify", lambda folder: None)
    runs = _flagged_folder(tmp_path / "comparison", flag, "comparison")
    with pytest.raises(ValueError) as refused:
        compare_cli.load_records([runs])
    words = str(refused.value)
    reason = ("the parse cache's entry its map reading was planned from changed" if "parse_cache_changed" in flag
              else "the post check of its map reading raised (KeyError)")
    assert words.startswith(f"r-comparison: {reason}") and "leak scan" not in words, words
    assert words.endswith("(1 comparison record(s) that no comparison takes, each for its own reason: "
                          "mapnav_eval.score.integrity_refusal)")
    runs = _flagged_folder(tmp_path / "diagnostic", flag, "diagnostic")
    records, _ = compare_cli.load_records([runs])
    assert [r["ids"]["run_id"] for r in records] == ["r-diagnostic"]
    assert ("warning: diagnostic run r-diagnostic: the parse cache entry its map reading was planned from changed "
            "under it, or its check raised") in capsys.readouterr().err
