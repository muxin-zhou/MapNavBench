"""The planned reading in the row identity (round 3, R): a run that reads a parse of its map names WHICH reading, its
``planned_parse`` {key_id, topology_sha256}, beside WHO read it (``map_reader``). A result row spans areas, so maps and
parse keys: the rule is per map (``row_identity.check_readings``: one topology per parse key), never one value per
row; a comparison's two rows name one topology per parse key they share (``check_pair_readings``, through
``pairing.pair_records``). Each refusal is asserted by its words, each after the same instrument accepts its control."""
import copy
import json
from pathlib import Path

import pytest

from mapnav_eval import score
from mapnav_eval.score import (IDENTITY_KEYS, PLANNED_PARSE, ROW_READINGS, RowIdentityRefused, check_pair_readings,
                               check_readings, check_record_row, check_row, record_identity, run_identity, stats)

from test_pairing import META, _meta

A = "a" * 64
READER = "claude:claude-opus-5-5@max:P-parse.d3dc0c53439c"
KEY_C, KEY_D = "c" * 64, "d" * 64          # two maps' parse keys (two areas' L1 maps)
TOPO_1, TOPO_2, TOPO_3 = "1" * 64, "2" * 64, "3" * 64


def reading(key, topology):
    return {"key_id": key, "topology_sha256": topology}


def rec(run_id, *, area="C", ep="e1", method="mip_nav", planned=None, reader=READER, map_level="L1"):
    """A scored record of ``method`` at setting U and ``map_level`` in ``area``, its identity the shared config, the
    map reader ``reader`` (None: not written) and the planned reading ``planned`` (None: not written)."""
    identity = {"config_sha256": A, "sandbox_level": "L0"}
    if reader is not None:
        identity["map_reader"] = reader
    if planned is not None:
        identity[PLANNED_PARSE] = planned
    r = score.new_record(method=method, episode_id=f"area_{area}-{map_level}-dev-{ep}", area=area, body="point",
                         run_id=run_id, seed=1, repeat=0, setting="U", row_label=None, map_level=map_level,
                         episode_set_key="es-" + "7" * 16, identity=identity)
    r["outcome"].update(success=True, spl=1.0)
    r["integrity"]["leak_scan"] = "clean"
    return r


def ids(*records):
    return [{**record_identity(r), "run": r["ids"]["run_id"]} for r in records]


# ----- the key ------------------------------------------------------------------------------------------------------
def test_the_planned_reading_is_an_identity_key_written_only_when_set_and_the_schema_holds_it():
    """``planned_parse`` is an optional identity key, appended last (older records keep their key order); a report
    without it, and a record without it, keep their identity; the record schema holds {key_id, topology_sha256} and
    refuses any other shape."""
    assert IDENTITY_KEYS[-1] == PLANNED_PARSE and PLANNED_PARSE not in score.ROW_IDENTITY_KEYS
    got = run_identity({"config_sha256": A, "map_reader": READER, PLANNED_PARSE: reading(KEY_C, TOPO_1)})
    assert got[PLANNED_PARSE] == reading(KEY_C, TOPO_1) and got["map_reader"] == READER
    assert PLANNED_PARSE not in run_identity({"config_sha256": A, "map_reader": READER})
    new = rec("n1", planned=reading(KEY_C, TOPO_1))
    assert score.validate(new) == [] and record_identity(new)[PLANNED_PARSE] == reading(KEY_C, TOPO_1)
    old = rec("o1")
    assert score.validate(old) == [] and PLANNED_PARSE not in record_identity(old)
    for bad in ({"key_id": KEY_C}, {**reading(KEY_C, TOPO_1), "map": "x"}, reading("short", TOPO_1)):
        broken = rec("b1", planned=reading(KEY_C, TOPO_1))
        broken["identity"][PLANNED_PARSE] = bad
        assert any(e.startswith(f"identity/{PLANNED_PARSE}") for e in score.validate(broken)), bad


# ----- R2: the rule in a row is per map -----------------------------------------------------------------------------
def test_a_row_spanning_two_areas_holds_two_parse_keys_and_returns_both():
    """The control of every refusal below: one result row (one condition at one setting and map level, no area in
    ``stats.ROW_KEY``) of runs on two areas' maps names two parse keys, one topology each: ``check_row``,
    ``check_record_row`` and the row summaries accept it, and the row's identity holds both readings, sorted by key."""
    recs = [rec("c1", area="C", planned=reading(KEY_C, TOPO_1)), rec("c2", area="C", ep="e2",
                                                                       planned=reading(KEY_C, TOPO_1)),
            rec("d1", area="D", planned=reading(KEY_D, TOPO_2))]
    want = {KEY_C: TOPO_1, KEY_D: TOPO_2}
    assert check_readings(ids(*recs)) == want
    row = check_row(ids(*recs))
    assert row[ROW_READINGS] == want and list(row[ROW_READINGS]) == sorted(want) and PLANNED_PARSE not in row
    assert check_record_row(recs, _meta(recs))[ROW_READINGS] == want
    (summary,) = stats.row_summaries(recs, _meta(recs))
    assert summary["identity"][ROW_READINGS] == want and summary["n_runs"] == 3
    one_area = [r for r in recs if r["ids"]["area"] == "C"]
    assert check_row(ids(*one_area))[ROW_READINGS] == {KEY_C: TOPO_1}


def test_two_topologies_under_one_parse_key_are_refused_naming_the_key_both_topologies_and_their_runs():
    """One map read by one step is one reading in a row: a cache entry replaced between two runs (a commit that
    touches only the cache keeps the condition) is refused, naming the key and both readings with their runs, by
    every reader of rows; the other key of the row is not named."""
    recs = [rec("c1", planned=reading(KEY_C, TOPO_1)), rec("c2", ep="e2", planned=reading(KEY_C, TOPO_2)),
            rec("d1", area="D", planned=reading(KEY_D, TOPO_3))]
    for refuse in (lambda: check_row(ids(*recs)), lambda: check_record_row(recs, _meta(recs)),
                   lambda: stats.row_summaries(recs, _meta(recs))):
        with pytest.raises(RowIdentityRefused) as refused:
            refuse()
        words = str(refused.value)
        assert (f"parse key {KEY_C[:12]} names 2 topologies: {TOPO_1[:12]} in run(s) c1; {TOPO_2[:12]} in run(s) c2"
                in words), words
        assert "its parse cache entry changed between these runs" in words and KEY_D[:12] not in words
        assert words.endswith("re-run the older runs on the current reading, or table the runs of each reading apart")


def test_a_record_without_a_reading_beside_records_with_one_is_refused_when_its_reader_read_a_parse():
    """A run that names no reading beside runs that name one: refused when its ``map_reader`` says its method read a
    parse (which reading it was cannot be known), fine when its reader is "none" or it has none; a run that names a
    reading while its reader read none is refused. Control: the same records, each naming its reading, pass."""
    named = rec("c1", planned=reading(KEY_C, TOPO_1))
    unknown = rec("c2", ep="e2")
    assert check_readings(ids(named, rec("c2", ep="e2", planned=reading(KEY_C, TOPO_1)))) == {KEY_C: TOPO_1}
    with pytest.raises(RowIdentityRefused, match=r"run\(s\) \['c2'\] read a parse \(their map_reader\) but name no "
                                                 r"planned reading, beside runs that name one"):
        check_row(ids(named, unknown))
    for reader in ("none", None):
        unread = rec("u1", ep="e3", reader=reader)
        assert check_readings(ids(named, unread)) == {KEY_C: TOPO_1}            # the reading rule passes it
        stray = rec("s1", ep="e4", reader=reader, planned=reading(KEY_C, TOPO_1))
        with pytest.raises(RowIdentityRefused, match=r"run\(s\) \['s1'\] name a planned reading but their map_reader "
                                                     r"read none"):
            check_readings(ids(named, stray))
    assert check_row(ids(rec("u1", reader="none"), rec("u2", ep="e2", reader="none"))).get(ROW_READINGS) is None


def test_a_reading_that_is_not_a_key_and_a_topology_is_refused_never_pooled():
    """A reading is exactly {key_id, topology_sha256}, each 64 lower-case hex, as the record schema holds it, also for
    a reader that skips the schema: the review's case, one map's key in upper case beside it in lower case over another
    topology, would otherwise read as two maps and pool two readings. Control: the good reading twice passes."""
    good = rec("c1", planned=reading(KEY_C, TOPO_1))
    assert check_row([ids(good)[0], {**ids(good)[0], "run": "c2"}])[ROW_READINGS] == {KEY_C: TOPO_1}
    for bad in ("x", {"key_id": KEY_C}, {"key_id": "", "topology_sha256": TOPO_1}, [KEY_C, TOPO_1],
                reading(KEY_C.upper(), TOPO_2), reading(KEY_C, TOPO_1.replace("1", "g")),
                {**reading(KEY_C, TOPO_1), "map": "x"}, reading(KEY_C[:-1], TOPO_1)):
        item = {**ids(good)[0], "run": "b1", PLANNED_PARSE: bad}
        with pytest.raises(RowIdentityRefused, match=r"run 'b1' names the planned reading .*not \{key_id, "
                                                     r"topology_sha256\}"):
            check_row([ids(good)[0], item])


def test_the_word_for_no_reader_is_the_toolkits():
    """mapnav_eval imports nothing above it, so ``NO_MAP_READER`` writes out the toolkit's ``NO_READER``."""
    from mapnav_toolkit.map_parse import NO_READER
    assert score.NO_MAP_READER == NO_READER


# ----- R6: old records ----------------------------------------------------------------------------------------------
def test_an_old_record_without_the_key_never_shares_a_row_with_a_new_one_and_keeps_its_identity():
    """R6, proved in a synthetic row (the key moves code_sha256 and the scorer's sha256, so a real old record and a new
    one are two conditions anyway): a record made before the key (P24's committed record, tests/data/p24_reader: no
    map_reader, as bada249 wrote it) beside a new one is refused by the one-value rule on map_reader; a record with a
    reader and no reading (a P24-era run of a harness that reads a parse) beside a new one by the reading rule. Old
    records with each other still make their row, read as before."""
    old = json.loads((Path(__file__).parent / "data" / "p24_reader" / "record_mip_nav_0.7.0.json").read_text())
    assert score.validate(old) == [] and PLANNED_PARSE not in record_identity(old)
    new = copy.deepcopy(old)
    new["ids"]["run_id"] = "new-1"
    new["identity"].update(map_reader=READER, planned_parse=reading(KEY_C, TOPO_1))
    assert score.validate(new) == []
    with pytest.raises(RowIdentityRefused, match=r"mixes \['map_reader'\]"):
        check_row(ids(old, new))
    p24 = copy.deepcopy(old)
    p24["ids"]["run_id"], p24["identity"]["map_reader"] = "p24-1", READER
    with pytest.raises(RowIdentityRefused, match=r"run\(s\) \['p24-1'\] read a parse"):
        check_row(ids(p24, new))
    again = copy.deepcopy(p24)
    again["ids"]["run_id"] = "p24-2"
    assert ROW_READINGS not in check_row(ids(p24, again))                         # old with old: as before


# ----- R3: a pair of one reader on one map shares one reading -------------------------------------------------------
def _pair(recs):
    return score.pair_records(recs, ("mip_nav", None), ("mip_nav_b", None), _meta(recs))


def test_a_pair_of_one_reader_on_one_map_shares_one_reading_and_different_keys_pair():
    """Two conditions pair when the parse keys they share name one topology (control), and when they name different
    keys (two readers, whose keys differ by the step, or other maps) or a side names none (a harness that reads no
    parse); one parse key with two topologies across the two conditions is refused, naming the key and both
    readings with a run of each: the comparison would be confounded by a cache change between their runs."""
    same = [rec(f"a{i}", ep=f"e{i}", planned=reading(KEY_C, TOPO_1)) for i in range(2)] + \
           [rec(f"b{i}", ep=f"e{i}", method="mip_nav_b", planned=reading(KEY_C, TOPO_1)) for i in range(2)]
    assert _pair(same)["summary"]["pairs"] == 2
    other_reader = [r if r["ids"]["method"] == "mip_nav" else
                    rec(r["ids"]["run_id"], ep=r["ids"]["episode_id"][-2:], method="mip_nav_b",
                        reader="claude:claude-opus-5-5@high:P-parse.d3dc0c53439c", planned=reading(KEY_D, TOPO_2))
                    for r in same]
    assert _pair(other_reader)["summary"]["pairs"] == 2
    reads_none = [r if r["ids"]["method"] == "mip_nav" else
                  rec(r["ids"]["run_id"], ep=r["ids"]["episode_id"][-2:], method="mip_nav_b", reader=None)
                  for r in same]
    assert _pair(reads_none)["summary"]["pairs"] == 2
    changed = [r if r["ids"]["method"] == "mip_nav" else
               rec(r["ids"]["run_id"], ep=r["ids"]["episode_id"][-2:], method="mip_nav_b",
                   planned=reading(KEY_C, TOPO_2)) for r in same]
    assert check_readings(ids(*[r for r in changed if r["ids"]["method"] == "mip_nav_b"])) == {KEY_C: TOPO_2}
    with pytest.raises(RowIdentityRefused) as refused:
        _pair(changed)
    words = str(refused.value)
    assert f"parse key {KEY_C[:12]} names 2 topologies: {TOPO_1[:12]} in run(s) a0, a1; {TOPO_2[:12]} in run(s) b0, b1" \
        in words and "a pair of one reader on one map shares one reading" in words, words
    assert words.endswith("re-run one condition's episodes on the other's reading before comparing them")


def test_the_pair_check_is_its_own_rule_not_each_rows():
    """``check_pair_readings`` holds the two rows' shared keys to one topology and nothing else: a key on one side
    only passes, and so does a side of runs that name no reading beside one whose runs do."""
    a = ids(rec("a1", planned=reading(KEY_C, TOPO_1)))
    check_pair_readings(a, ids(rec("b1", planned=reading(KEY_D, TOPO_2))))
    check_pair_readings(a, ids(rec("b1")))
    with pytest.raises(RowIdentityRefused, match=f"parse key {KEY_C[:12]} names 2 topologies"):
        check_pair_readings(a, ids(rec("b1", planned=reading(KEY_C, TOPO_2))))
    assert META["params"]["purpose"] == "comparison"           # the metas these records are paired under


# ----- the integrity route: a record whose planned reading's cache entry changed under its run ----------------------
CHANGED_FLAG = {"key_id": KEY_C, "planned_topology_sha256": TOPO_1, "after_topology_sha256": TOPO_2,
                "why": "the parse cache's entry for the run's map changed while it ran"}


def test_the_schema_holds_the_changed_cache_flag_and_refuses_any_other_shape():
    """``integrity.parse_cache_changed`` {key_id, planned_topology_sha256, after_topology_sha256 (or null), why} and
    ``integrity.parse_cache_unchecked`` (a string) validate; a flag missing a field, with another field, a hash that is
    not 64 lower-case hex, or an unchecked flag that is not a string, does not. Control: a record without either."""
    good = rec("c1", planned=reading(KEY_C, TOPO_1))
    assert score.validate(good) == []
    for flag in (CHANGED_FLAG, {**CHANGED_FLAG, "after_topology_sha256": None}):
        assert score.validate({**good, "integrity": {**good["integrity"], "parse_cache_changed": flag}}) == []
    assert score.validate({**good, "integrity": {**good["integrity"], "parse_cache_unchecked": "KeyError"}}) == []
    bad = [{k: v for k, v in CHANGED_FLAG.items() if k != "why"}, {**CHANGED_FLAG, "extra": 1},
           {**CHANGED_FLAG, "planned_topology_sha256": KEY_C.upper()}, {**CHANGED_FLAG, "key_id": "x"}]
    for flag in bad:
        errors = score.validate({**good, "integrity": {**good["integrity"], "parse_cache_changed": flag}})
        assert any(e.startswith("integrity/parse_cache_changed") for e in errors), (flag, errors)
    for value in (3, ""):               # a string, and a non-empty one (re-check N3)
        errors = score.validate({**good, "integrity": {**good["integrity"], "parse_cache_unchecked": value}})
        assert any(e.startswith("integrity/parse_cache_unchecked") for e in errors), value


def test_a_record_whose_cache_changed_under_it_is_refused_by_a_comparison_naming_both_readings():
    """``pairing.integrity_refusal``: a comparison record flagged ``parse_cache_changed`` is refused, naming the key and
    both topologies (or none readable after the run); one flagged ``parse_cache_unchecked`` is refused naming the
    error; a diagnostic record is not refused here (``compare`` warns of it). Control: the same record unflagged.
    Through ``pair_records`` the flagged record refuses the comparison it is in."""
    from mapnav_eval.score import PairingRefused, integrity_refusal
    good = rec("a0", planned=reading(KEY_C, TOPO_1))
    assert integrity_refusal(good, "comparison") is None
    flagged = {**good, "integrity": {**good["integrity"], "parse_cache_changed": CHANGED_FLAG}}
    assert integrity_refusal(flagged, "comparison") == (
        f"the parse cache's entry its map reading was planned from changed while it ran (key {KEY_C[:12]}: topology "
        f"{TOPO_1[:12]} planned, {TOPO_2[:12]} after the run), so the reading its row identity names may not be the "
        "one it ran on, an evaluation-side fault: no comparison takes it")
    gone = {**good, "integrity": {**good["integrity"],
                                  "parse_cache_changed": {**CHANGED_FLAG, "after_topology_sha256": None}}}
    assert "none readable after the run" in integrity_refusal(gone, "comparison")
    unchecked = {**good, "integrity": {**good["integrity"], "parse_cache_unchecked": "KeyError"}}
    assert integrity_refusal(unchecked, "comparison").startswith("the post check of its map reading raised (KeyError)")
    empty = {**good, "integrity": {**good["integrity"], "parse_cache_unchecked": ""}}    # re-check N3, mutant M7
    assert integrity_refusal(empty, "comparison").startswith("the post check of its map reading raised (no error type)")
    assert integrity_refusal(flagged, "diagnostic") is None and integrity_refusal(unchecked, "diagnostic") is None
    pair = [rec(f"a{i}", ep=f"e{i}", planned=reading(KEY_C, TOPO_1)) for i in range(2)] + \
           [rec(f"b{i}", ep=f"e{i}", method="mip_nav_b", planned=reading(KEY_C, TOPO_1)) for i in range(2)]
    assert _pair(pair)["summary"]["pairs"] == 2                                      # the control
    pair[0] = {**pair[0], "integrity": {**pair[0]["integrity"], "parse_cache_changed": CHANGED_FLAG}}
    with pytest.raises(PairingRefused, match="the parse cache's entry its map reading was planned from changed"):
        _pair(pair)
