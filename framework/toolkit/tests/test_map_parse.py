"""The method's own parse of the map (``mapnav_toolkit.map_parse``): the committed cache holds area C's parses, seeded
from their parse records, and otherwise only entries the parse call made or readings derived from one of them on the
owner's decision (``write_derived``); a hit loads with no model call and gives the
trips the same topology the area's parse gives; a miss, a mismatched entry and a record that does not match its files
are refused, never replaced. The step is in the tree: its template and schema render the cached parses' prompt byte for
byte; a reply is kept only when it passes every check, and a new entry never replaces one already there."""
import hashlib
import json
from pathlib import Path
import shutil

import pytest

from mapnav_toolkit import map_parse
from mapnav_toolkit.refusal import Refused
from mapnav_toolkit.testing.parses import cache_holding
from mapnav_toolkit.topo import TopoTools

from toolkit_support import ROOT, C17_MAP_DIR as MAP_DIR  # noqa: E402  (area C, this repository)

LEVELS = ("L1", "L2")


def prior(level):
    folder = ROOT / "data" / "areas" / "area_C" / level / "prior"
    return folder / "parse_record.json", folder / "topology.json", ROOT / "data" / "maps" / "area_C" / level / "map.png"


def test_the_cache_holds_area_c_s_parses_each_seeded_from_its_record_and_only_parse_call_entries_besides(tmp_path):
    """Seeding a fresh cache from the two parse records rebuilds their committed entries byte for byte; any other
    committed entry was made by the parse call (``made_by``), written from its level's record as the exact text of the
    drawing (``drawn_from``, the drawn reader) or derived from such an entry (``derived_from``, fw-64) and holds what
    its folder's key promises."""
    for level in LEVELS:
        record, topology, map_path = prior(level)
        # the label the committed entries were seeded with: the record's path in the layout before 2026-10-22 (an
        # entry keeps it as written; the record is data/areas/area_C/<level>/prior/parse_record.json now)
        made = map_parse.seed(record, topology, map_path, seeded_from=f"areas/area_C/{level}/prior/parse_record.json",
                              cache=tmp_path)
        assert made.topology_path.read_bytes() == topology.read_bytes()
        doc = json.loads(record.read_text())
        assert made.key.map_image_sha256 == doc["map_image_sha256"] and made.topology_sha256 == doc["topology_sha256"]
        assert made.provenance["cost_usd_reported"] == sum(c["cost_usd_reported"] for c in doc["calls"])
    seeded = sorted(p.relative_to(tmp_path) for p in tmp_path.rglob("*") if p.is_file())
    assert all((map_parse.CACHE / p).read_bytes() == (tmp_path / p).read_bytes() for p in seeded)
    assert len(seeded) == 2 * len(LEVELS)
    seeded_folders = {p.parts[0] for p in seeded}
    assert all(map_parse.entry_errors(map_parse.CACHE / f) == [] for f in seeded_folders)
    for folder in sorted(p for p in map_parse.CACHE.iterdir() if p.name not in seeded_folders):
        entry = json.loads((folder / map_parse.ENTRY).read_text())
        made_by = entry["provenance"].get("made_by") or {}
        assert made_by.get("call") == "mapnav_agent.map_parsing" or "drawn_from" in entry["provenance"] \
            or "derived_from" in entry["provenance"], folder
        assert map_parse.entry_errors(folder) == [], folder        # the rules a committed entry meets (its docstring)


def test_the_step_in_the_tree_renders_the_prompt_the_area_parses_record_byte_for_byte():
    """The template and the schema in the tree make the key of the cached parses: the rendered prompt's sha256 is the
    records' ``rendered_sha256`` (the key's prompt sha256) and the schema file's is their ``schema_sha256``."""
    text = map_parse.render_prompt()
    assert hashlib.sha256(text.encode("utf-8")).hexdigest() == map_parse.PARSE_STEP.prompt_sha256
    assert map_parse.check_step() == text
    assert map_parse.sha256_of(map_parse.PROMPT_SCHEMA) == map_parse.PARSE_STEP.schema_sha256
    assert "The map image is attached to this message." in text and "Size limit: at most 80 nodes." in text
    assert "{{" not in text
    for level in LEVELS:
        doc = json.loads(prior(level)[0].read_text())
        assert (doc["rendered_sha256"], doc["schema_sha256"], doc["model"], doc["effort"]) == (
            map_parse.PARSE_STEP.prompt_sha256, map_parse.PARSE_STEP.schema_sha256, map_parse.PARSE_STEP.model,
            map_parse.PARSE_STEP.effort)


@pytest.mark.parametrize("level", LEVELS)
def test_a_hit_loads_with_no_model_call_and_records_its_provenance(level, tmp_path):
    record, topology, map_path = prior(level)
    found = map_parse.parse_map(map_path, allow_model_calls=False)
    assert found.topology_path.read_bytes() == topology.read_bytes()
    written = json.loads(found.write_record(tmp_path).read_text())
    assert written["key"] == {"map_image_sha256": map_parse.sha256_of(map_path),
                              **{k: v for k, v in vars(map_parse.PARSE_STEP).items() if k != "prompt_id"}}
    assert written["model_called"] is False and written["key_id"] == found.key.id
    assert written["provenance"]["seeded_from"]["parse_record_sha256"] == map_parse.sha256_of(record)
    assert written["provenance"]["made_utc"]["started"] and written["provenance"]["cost_usd_reported"] > 0


def test_the_trips_see_the_same_topology_from_the_cache():
    """The cached raw parse (no claimed level) gives the same listing, places, routes and pixels as the area's parse
    in the wrapper the trips were given before (the model-facing texts read only these)."""
    cached = TopoTools.load(map_parse.parse_map(MAP_DIR / "map.png", allow_model_calls=False).topology_path,
                            MAP_DIR / "map.png")
    wrapped = TopoTools.load(MAP_DIR / "topology.json", MAP_DIR / "map.png")
    assert cached.topology.level is None and wrapped.topology.level == "L2"
    assert cached.listing_text() == wrapped.listing_text()
    assert cached.listing_text(metre_lengths=True) == wrapped.listing_text(metre_lengths=True)
    assert cached.places == wrapped.places and cached.edge_cost == wrapped.edge_cost
    assert cached.routes_text(["carpark"], ["bus_stop"]) == wrapped.routes_text(["carpark"], ["bus_stop"])
    assert all(cached.pixel(n) == wrapped.pixel(n) for n in wrapped.nodes)


def test_a_miss_is_refused_never_replaced_by_another_parse(tmp_path):
    other = tmp_path / "other.png"
    other.write_bytes(b"a map nobody parsed")
    with pytest.raises(Refused, match="holds no parse of the map other.png .*paid model call .--allow-model-calls"):
        map_parse.parse_map(other, allow_model_calls=False)
    with pytest.raises(Refused, match="a trip never parses; parse the map first with ./mapnav parse-map"):
        map_parse.parse_map(other, allow_model_calls=True)
    assert map_parse.lookup(other) is None


def _copy_cache(tmp_path):
    cache = tmp_path / "cache"
    shutil.copytree(map_parse.CACHE, cache)
    return cache


def test_an_entry_for_another_map_is_refused(tmp_path):
    """An entry whose key names another map than the one asked (moved into the asked key's folder) is not loaded."""
    cache = _copy_cache(tmp_path)
    l1, l2 = (map_parse.ParseKey.of(map_parse.sha256_of(prior(level)[2])).id for level in LEVELS)
    shutil.rmtree(cache / l2)
    shutil.copytree(cache / l1, cache / l2)
    with pytest.raises(Refused, match="made for another key"):
        map_parse.parse_map(prior("L2")[2], allow_model_calls=False, cache=cache)


def test_an_entry_whose_parse_changed_is_refused(tmp_path):
    cache = _copy_cache(tmp_path)
    key = map_parse.ParseKey.of(map_parse.sha256_of(prior("L2")[2])).id
    (cache / key / map_parse.TOPOLOGY).write_text(prior("L1")[1].read_text())
    with pytest.raises(Refused, match="not the parse its entry names"):
        map_parse.parse_map(prior("L2")[2], allow_model_calls=False, cache=cache)


@pytest.mark.parametrize("spoil, words", [
    (lambda d: {**d, "map_image_sha256": "0" * 64}, "map_image_sha256"),
    (lambda d: {**d, "topology_sha256": "0" * 64}, "topology_sha256"),
    (lambda d: {**d, "rendered_sha256": "0" * 64}, "rendered_sha256"),
    (lambda d: {**d, "schema_sha256": "0" * 64}, "schema_sha256"),
    (lambda d: {**d, "effort": "high"}, "effort"),
    (lambda d: {**d, "calls": [{**d["calls"][0], "ok": False}]}, "its calls"),
])
def test_a_record_that_does_not_match_its_files_or_the_step_is_refused(tmp_path, spoil, words):
    record, topology, map_path = prior("L2")
    bad = tmp_path / "parse_record.json"
    bad.write_text(json.dumps(spoil(json.loads(record.read_text()))))
    with pytest.raises(Refused, match=words):
        map_parse.seed(bad, topology, map_path, seeded_from="x", cache=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_the_stand_in_cache_of_the_tests(tmp_path):
    other = tmp_path / "other.png"
    other.write_bytes(b"a test map")
    cache = cache_holding(tmp_path / "cache", other, prior("L2")[1])
    found = map_parse.parse_map(other, allow_model_calls=False, cache=cache)
    assert found.provenance["stand_in"] and found.topology_path.read_bytes() == prior("L2")[1].read_bytes()


@pytest.mark.parametrize("change, words", [
    (lambda t: t.replace("Size limit: {{size_bound}}.", "Size limit: {{size_bound}}!"), "renders a prompt whose"),
    (lambda t: t.replace('previous_answer: "none"', 'previous_answer: "nothing"'), "renders a prompt whose"),
    (lambda t: t.replace("{{attachments}}", "{{attachment}}"), "slots"),
])
def test_a_template_that_no_longer_renders_the_key_s_prompt_is_refused(tmp_path, change, words):
    """A changed template is a new step, never the old key's (the call refuses it before anything is sent)."""
    template = tmp_path / "P-parse.md"
    template.write_text(change(map_parse.TEMPLATE.read_text()))
    with pytest.raises(Refused, match=words):
        map_parse.check_step(template=template)


def test_a_schema_that_is_not_the_key_s_is_refused(tmp_path):
    schema = tmp_path / "topology.schema.json"
    schema.write_text(map_parse.PROMPT_SCHEMA.read_text() + "\n")       # same JSON, same rendering, other bytes
    assert map_parse.render_prompt(schema=schema) == map_parse.render_prompt()
    with pytest.raises(Refused, match="has not the sha256"):
        map_parse.check_step(schema=schema)


def _l2():
    return json.loads(prior("L2")[1].read_text())


@pytest.mark.parametrize("wrap", [
    lambda t: t,
    lambda t: "Here is the topology.\n```json\n" + t + "\n```\n",
    lambda t: "first try: {\"schema_version\": 1}\nfinal: " + t,
])
def test_a_reply_holding_a_parse_is_kept_as_the_parser_read_it(wrap):
    topology, errors, dropped = map_parse.check_reply(wrap(json.dumps(_l2())))
    assert errors == [] and topology == _l2() and dropped == []


def _l1():
    return json.loads(prior("L1")[1].read_text())


def _fence(obj):
    return "```json\n" + json.dumps(obj) + "\n```\n"


@pytest.mark.parametrize("wrap", [_fence, lambda obj: json.dumps(obj) + "\n"], ids=["fenced", "bare objects"])
def test_of_several_parses_in_a_reply_the_last_that_passes_wins(wrap):
    """Two parses that both pass (L1's and L2's) and a failing one after them: the last passing one is kept, in the
    fenced reading and in the top-level object reading alike, whichever order the two come in."""
    failing = {"schema_version": 1}
    for first, last in ((_l1(), _l2()), (_l2(), _l1())):
        text = "draft:\n" + wrap(first) + "final:\n" + wrap(last) + wrap(failing)
        topology, errors, dropped = map_parse.check_reply(text)
        assert errors == [] and topology == last


def test_the_fenced_reading_comes_before_the_top_level_objects():
    """A fenced parse and a later unfenced one that also passes: the fenced blocks are read first, so the fenced one
    wins even though the object search would find the unfenced one last."""
    topology, errors, dropped = map_parse.check_reply("Answer:\n" + _fence(_l1()) + "and also " + json.dumps(_l2()))
    assert errors == [] and topology == _l1()


def test_a_whole_text_json_reply_is_the_reply_and_never_falls_through_to_the_searches():
    """A reply that is JSON as a whole is read as it is: an array holding a passing parse is refused (not an object),
    an object that fails gives its own reasons (not the search's 'no JSON object in the reply is a parse'), and an
    object with a duplicate key (JSON to json.loads, not to strict_json_loads) is refused rather than searched."""
    topology, errors, dropped = map_parse.check_reply(json.dumps([_l2()]))
    assert topology is None and errors == ["the reply is JSON but not an object"]
    spoiled = _l2()
    spoiled["edges"][0]["v"] = "nowhere"
    topology, errors, dropped = map_parse.check_reply(json.dumps(spoiled))
    assert topology is None and errors == map_parse.topology_errors(spoiled) and errors
    doubled = json.dumps(_l2())[:-1] + ', "schema_version": ' + json.dumps(_l2()["schema_version"]) + "}"
    topology, errors, dropped = map_parse.check_reply(doubled)
    assert topology is None and errors and "not strict JSON" in errors[0] and "duplicate" in errors[0]


def _spoiled(change):
    topology = _l2()
    change(topology)
    return json.dumps(topology)


@pytest.mark.parametrize("text, words", [
    (None, "no reply text"),
    ("I cannot read this map.", "no JSON object found"),
    ("[1, 2]", "JSON but not an object"),
    (_spoiled(lambda t: t.pop("places")), "'places' is a required property"),
    (_spoiled(lambda t: t["edges"][0].update(v="nowhere")), "unknown node"),
    (_spoiled(lambda t: t["nodes"].append(dict(t["nodes"][0]))), "duplicate ids"),
    (_spoiled(lambda t: t["edges"][0].update(v=t["edges"][0]["u"])), "u equals v"),
    # the prompt's schema allows an extra key in scale_bar; the toolkit's own topology schema does not: a non-null one
    # is refused (a null one is dropped, owner 2026-11-08: test_a_null_extra_key_...)
    (_spoiled(lambda t: t["map_notes"]["scale_bar"].update(extra=1)), "the toolkit's topology schema"),
    (_spoiled(lambda t: t["map_notes"].update(floors_note="one floor")), "'floors_note' was unexpected"),
    ("prose {\"schema_version\": \"wg-topology-1\"} prose", "no JSON object in the reply is a parse"),
])
def test_a_reply_that_fails_a_check_is_refused_with_its_reasons(text, words):
    topology, errors, dropped = map_parse.check_reply(text)
    assert topology is None and any(words in e for e in errors), errors
    assert dropped == []


# Every object the prompt's schema leaves open and the toolkit's schema closes (where the two copies differ), each with
# one null extra key: the reply check drops them all and names each by its JSON pointer.
NULL_EXTRAS = {
    "/note": lambda t: t.update(note=None),
    "/map_notes/floors_note": lambda t: t["map_notes"].update(floors_note=None),   # area mlH2 L0's first reply
    "/map_notes/scale_bar/x": lambda t: t["map_notes"]["scale_bar"].update(x=None),
    "/map_notes/north_arrow/a~1b": lambda t: t["map_notes"]["north_arrow"].update({"a/b": None}),
    "/map_notes/north_arrow/c~01d": lambda t: t["map_notes"]["north_arrow"].update({"c~1d": None}),   # RFC 6901 order
    "/nodes/0/extra": lambda t: t["nodes"][0].update(extra=None),
    "/edges/1/extra": lambda t: t["edges"][1].update(extra=None),
    "/edges/0/length/note": lambda t: t["edges"][0]["length"].update(note=None),
    "/places/0/extra": lambda t: t["places"][0].update(extra=None),
}


@pytest.mark.parametrize("wrap", [lambda t: t, lambda t: "The parse:\n```json\n" + t + "\n```\n"],
                         ids=["whole", "fenced"])
def test_a_null_extra_key_where_the_two_schemas_differ_is_dropped_and_named(wrap):
    """Owner 2026-11-08 (area mlH2 L0's replies, each refused for one null extra map_notes key): a null extra key where
    the prompt's schema allows extras and the toolkit's schema does not is dropped, never refused, and returned as its
    JSON pointer; what is kept is the parse without it, which the toolkit's schema takes; the reply is not changed."""
    spoiled = _l2()
    for change in NULL_EXTRAS.values():
        change(spoiled)
    text = wrap(json.dumps(spoiled))
    topology, errors, dropped = map_parse.check_reply(text)
    assert errors == [] and topology == _l2() and sorted(dropped) == sorted(NULL_EXTRAS)
    assert map_parse.topology_errors(topology) == []
    kept, again = map_parse.drop_null_extras(spoiled)
    assert kept == topology and again == dropped and spoiled["map_notes"]["floors_note"] is None   # input unchanged
    assert map_parse.topology_bytes(topology) == prior("L2")[1].read_bytes()


@pytest.mark.parametrize("change, words", [
    # a non-null extra key is refused as before, in map_notes and wherever else the two schemas differ
    (lambda t: t["map_notes"].update(floors_note=""), "'floors_note' was unexpected"),
    (lambda t: t["map_notes"].update(floors_note=[]), "'floors_note' was unexpected"),
    (lambda t: t["map_notes"].update(floors_note=False), "'floors_note' was unexpected"),
    (lambda t: t["nodes"][0].update(extra=0), "'extra' was unexpected"),
    # a null under a key the toolkit's schema names (the stored schema allows the key): judged, not dropped
    (lambda t: t["edges"][0].update(directed=None), "None is not of type 'boolean'"),
    (lambda t: t["map_notes"].update(metric_annotations=None), "None is not of type 'array'"),
    # a null under a key the prompt's schema names: the prompt's schema judges it
    (lambda t: t["map_notes"].update(other=None), "None is not of type 'string'"),
    (lambda t: t["map_notes"].update(floors=None), "None is not of type 'array'"),
    # below a key the prompt's schema does not describe, nothing is walked: the stored schema refuses the null key
    (lambda t: t["edges"][0].update(landmark_sides=[{"name": "a", "side": "left", "x": None}]),
     "'x' was unexpected"),
])
def test_only_null_extra_keys_where_the_schemas_differ_are_dropped_and_nothing_else(change, words):
    """The drop is that one rule: a non-null extra key, a null under a key either schema names, and a null key below a
    key the prompt's schema never showed are all refused as before, nothing dropped."""
    spoiled = _l2()
    change(spoiled)
    assert map_parse.null_extra_keys(spoiled, json.loads(map_parse.PROMPT_SCHEMA.read_text()),
                                     json.loads(map_parse.STORED_SCHEMA.read_text())) == []
    topology, errors, dropped = map_parse.check_reply(json.dumps(spoiled))
    assert topology is None and dropped == [] and any(words in e for e in errors), errors


def test_the_drop_applies_only_where_the_prompt_s_schema_is_open_and_the_stored_schema_closed():
    """By schema, not by place: the same null extra key is dropped where the prompt's schema leaves its object open and
    the stored schema closes it, and kept for the schemas to judge where either does not (the prompt's schema closing
    it, the stored schema leaving it open, or a schema that names the key)."""
    open_, closed = {"type": "object", "properties": {"a": {}}}, {"type": "object", "properties": {"a": {}},
                                                                   "additionalProperties": False}
    obj = {"a": 1, "b": None}
    assert map_parse.null_extra_keys(obj, open_, closed) == ["/b"]
    assert map_parse.null_extra_keys(obj, dict(open_, additionalProperties=True), closed) == ["/b"]
    assert map_parse.null_extra_keys(obj, closed, closed) == []
    assert map_parse.null_extra_keys(obj, open_, open_) == []
    assert map_parse.null_extra_keys(obj, dict(open_, additionalProperties={"type": "null"}), closed) == []
    assert map_parse.null_extra_keys(obj, open_, dict(closed, properties={"a": {}, "b": {}})) == []
    assert map_parse.null_extra_keys({"a": 1, "b": 0}, open_, closed) == []
    nested = ({"type": "array", "items": {"type": "object", "properties": {"c": open_}}},
              {"type": "array", "items": {"type": "object", "properties": {"c": closed}}})
    assert map_parse.null_extra_keys([{"c": obj}, {"c": {"a": 1}}], *nested) == ["/0/c/b"]


def test_a_checked_parse_is_written_under_its_key_and_loads_like_a_seeded_one(tmp_path):
    new_map = tmp_path / "new.png"
    new_map.write_bytes(prior("L2")[2].read_bytes() + b"x")
    made = map_parse.write_parse(new_map, _l2(), provenance={"made_by": {"call": "test"}}, cache=tmp_path / "cache")
    key = map_parse.ParseKey.of(map_parse.sha256_of(new_map))
    assert made.key == key and made.topology_path == tmp_path / "cache" / key.id / map_parse.TOPOLOGY
    assert made.topology_path.read_bytes() == prior("L2")[1].read_bytes()     # the parser's own form, byte for byte
    assert map_parse.parse_map(new_map, allow_model_calls=False, cache=tmp_path / "cache") == made
    assert sorted(p.name for p in (tmp_path / "cache").iterdir()) == [key.id]  # no pending folder left


def test_an_entry_already_there_is_never_overwritten(tmp_path):
    cache = _copy_cache(tmp_path)
    map_path = prior("L2")[2]
    folder = cache / map_parse.ParseKey.of(map_parse.sha256_of(map_path)).id
    before = {p.name: p.read_bytes() for p in folder.iterdir()}
    with pytest.raises(Refused, match="never overwritten"):
        map_parse.write_parse(map_path, json.loads(prior("L1")[1].read_text()), provenance={}, cache=cache)
    assert {p.name: p.read_bytes() for p in folder.iterdir()} == before
    assert sorted(p.name for p in cache.iterdir()) == sorted(p.name for p in map_parse.CACHE.iterdir())


def test_a_parse_that_fails_a_check_is_never_written(tmp_path):
    new_map = tmp_path / "new.png"
    new_map.write_bytes(b"a new map")
    bad = _l2()
    bad["edges"][0]["u"] = "nowhere"
    with pytest.raises(Refused, match="is not written: .*unknown node"):
        map_parse.write_parse(new_map, bad, provenance={}, cache=tmp_path / "cache")
    assert not (tmp_path / "cache").exists()


def test_the_map_reading_stage_reuses_a_cached_parse_at_no_new_cost_and_refuses_a_miss_offline(tmp_path):
    """P24 (fw-24): a harness reads its parse inside its own run (``read_map``). A hit, the same map sha256 and the
    same reader (``ParseStep.reader``), is marked cached and carries the stored parse's original cost and time; a miss
    is refused, naming the paid preparation step, and calls no model (nothing here can: the toolkit holds no gateway).
    A run that reads none says reader "none" (``no_reading``). Another step at another effort is another reader."""
    record, topology, map_path = prior("L1")
    reading = map_parse.read_map(map_path)
    entry = json.loads((reading.parse.topology_path.parent / map_parse.ENTRY).read_text())
    made = entry["provenance"]["made_utc"]
    from datetime import datetime
    took = (datetime.fromisoformat(made["ended"]) - datetime.fromisoformat(made["started"])).total_seconds()
    assert reading.record == {"reader": "claude:claude-opus-5-5@max:P-parse.d3dc0c53439c",
                              "parse_sha256": map_parse.sha256_of(topology),
                              "cost_usd": entry["provenance"]["cost_usd_reported"], "time_s": round(took, 1),
                              "cached": True}
    assert reading.record["reader"] == map_parse.PARSE_STEP.reader and reading.record["cost_usd"] > 0
    unparsed = tmp_path / "unparsed.png"
    unparsed.write_bytes(map_path.read_bytes() + b"\0")
    with pytest.raises(Refused, match="parse-map"):
        map_parse.read_map(unparsed)
    assert map_parse.no_reading().record == {"reader": "none", "parse_sha256": None, "cost_usd": 0.0, "time_s": 0.0,
                                             "cached": False} and map_parse.no_reading().parse is None
    from dataclasses import replace
    assert replace(map_parse.PARSE_STEP, effort="high").reader != map_parse.PARSE_STEP.reader
    with pytest.raises(Refused):                    # the same map under another reader is a miss, never this parse
        map_parse.read_map(map_path, step=replace(map_parse.PARSE_STEP, effort="high"))


def test_area_mlh2_l0_s_committed_parse_is_the_one_its_manifest_pins():
    """mlH2 L0's cache entry is the parse mlH2's manifest pins: since framework-v1 and mip-code were merged (10 Nov),
    mip-code's own parse of the map (one call on desktop1, 3 Nov), which replaced framework-v1's re-read of its first
    reply under the same key (O96; that reply stays in its records). A well-formed entry under the step's key, so its
    reader is every other level's, and its topology the manifest's pin."""
    folder = map_parse.CACHE / "5bcbb6d9cedad0ea9a53ecd5f1891eca13c02ed0f6f6581d792a8ed35a41ab21"
    assert map_parse.entry_errors(folder) == []
    entry = json.loads((folder / map_parse.ENTRY).read_text())
    assert entry["key"] == map_parse.ParseKey.of(entry["key"]["map_image_sha256"]).as_dict()
    pinned = json.loads((ROOT / "data" / "mapladder" / "area_mlH2.json").read_text())["parses"]["L0"]
    assert pinned["key"] == folder.name
    assert hashlib.sha256((folder / map_parse.TOPOLOGY).read_bytes()).hexdigest() == pinned["topology_sha256"]
    got = entry["provenance"]
    assert got["calls"] == 1 and got["repair_calls"] == 0 and "reply_check" not in got


def _doubled_floors_note():
    """L2's parse as text with map_notes holding floors_note twice: real text, then null (json keeps the last)."""
    text = json.dumps(_l2())
    assert text.count('"map_notes": {') == 1
    return text.replace('"map_notes": {', '"map_notes": {"floors_note": "real text", "floors_note": null, ')


@pytest.mark.parametrize("wrap", [lambda t: "The parse:\n```json\n" + t + "\n```\n", lambda t: "The parse: " + t],
                         ids=["fenced", "bare"])
def test_a_repeated_key_never_passes_a_non_null_extra_as_a_dropped_null(wrap):
    """A fenced or bare candidate is read as strictly as a whole-text reply: one that repeats a key (here a non-null
    extra key, then the same key null, which json.loads reads as the null alone) is never kept, so the drop of O96
    cannot let real text through; a candidate before it that passes is still the parse (the last that passes wins)."""
    topology, errors, dropped = map_parse.check_reply(wrap(_doubled_floors_note()))
    assert topology is None and dropped == [] and any("duplicate JSON key: floors_note" in e for e in errors), errors
    topology, errors, dropped = map_parse.check_reply(wrap(json.dumps(_l1())) + "\n" + wrap(_doubled_floors_note()))
    assert errors == [] and topology == _l1() and dropped == []


def test_an_entry_s_reply_check_names_the_rule_and_keys_its_parse_does_not_hold(tmp_path):
    """``entry_errors`` holds a ``reply_check`` to O96: its rule ``NULL_EXTRA_RULE``, its dropped keys JSON pointers
    absent from the stored parse; an entry without one is not asked for it."""
    new_map = tmp_path / "new.png"
    new_map.write_bytes(prior("L2")[2].read_bytes() + b"x")

    def entry(name, check):
        provenance = {"made_by": {"call": "mapnav_agent.map_parsing"}, "model_reported": ["claude-opus-5-5"]}
        if check is not None:
            provenance["reply_check"] = check
        made = map_parse.write_parse(new_map, _l2(), provenance=provenance, cache=tmp_path / name)
        return map_parse.entry_errors(made.topology_path.parent)

    good = {"dropped_null_extra_keys": ["/map_notes/floors_note"], "rule": map_parse.NULL_EXTRA_RULE}
    assert entry("none", None) == [] and entry("good", good) == []
    assert any("rule is not NULL_EXTRA_RULE" in e for e in entry("rule", dict(good, rule="another rule")))
    held = entry("held", dict(good, dropped_null_extra_keys=["/map_notes/floors_note", "/map_notes/style"]))
    assert held == [e for e in held if "/map_notes/style" in e] and len(held) == 1
    assert any("non-empty list" in e for e in entry("empty", dict(good, dropped_null_extra_keys=[])))
    shape = entry("shape", {"rule": map_parse.NULL_EXTRA_RULE})
    assert any("is not {dropped_null_extra_keys, rule}" in e for e in shape)


def _made_by_entry():
    """A committed entry the parse call made (the first by its folder's name)."""
    return next(p.name for p in sorted(map_parse.CACHE.iterdir())
                if (json.loads((p / map_parse.ENTRY).read_text())["provenance"].get("made_by") or {}).get("call")
                == "mapnav_agent.map_parsing")


def test_a_derived_reading_is_its_source_less_the_named_edges_and_the_entry_rules_derive_it_again(tmp_path):
    """``write_derived`` (fw-64, RQ3's silent map): a reading derived from a cached one is entered under the key of the
    map it serves, its source's parse with the named edges left out and nothing else changed, its provenance naming the
    source, the edges, the rule and the decision, its models the source's, no call and no cost; the map-reading stage
    reads it like any entry, and ``entry_errors`` holds it. Mutants: an edge put back (its sha256 named again), the
    source changed or gone, a source that is itself derived, a rule or decision missing; refused: no edge, an
    unknown edge, one twice, a source of another step, a key that holds an entry already."""
    cache = tmp_path / "cache"
    name = _made_by_entry()
    shutil.copytree(map_parse.CACHE / name, cache / name)
    source = json.loads((cache / name / map_parse.TOPOLOGY).read_text())
    drop = [source["edges"][1]["id"], source["edges"][0]["id"]]
    picture = tmp_path / "silent.png"
    picture.write_bytes(b"the map with a way drawn shut")
    made = map_parse.write_derived(picture, name, drop, decision="fw-64", why={"crosses": "the closure"}, cache=cache)
    assert made.key == map_parse.ParseKey.of(map_parse.sha256_of(picture))
    got = json.loads(made.topology_path.read_text())
    assert [e["id"] for e in got["edges"]] == [e["id"] for e in source["edges"][2:]]
    assert {k: v for k, v in got.items() if k != "edges"} == {k: v for k, v in source.items() if k != "edges"}
    prov = made.provenance
    assert prov["derived_from"] == {"key_id": name, "map_image_sha256": json.loads(
        (cache / name / map_parse.ENTRY).read_text())["key"]["map_image_sha256"],
        "topology_sha256": map_parse.sha256_of(cache / name / map_parse.TOPOLOGY), "removed_edges": drop,
        "rule": map_parse.DERIVED_RULE, "decision": "fw-64", "why": {"crosses": "the closure"}}
    assert prov["calls"] == 0 and prov["cost_usd_reported"] is None and "made_by" not in prov
    folder = made.topology_path.parent
    assert map_parse.entry_errors(folder) == []
    reading = map_parse.read_map(picture, cache=cache)
    assert reading.record["parse_sha256"] == made.topology_sha256 and reading.record["cost_usd"] is None
    entry_raw, topo_raw = (folder / map_parse.ENTRY).read_bytes(), (folder / map_parse.TOPOLOGY).read_bytes()

    def spoil(change):
        entry = json.loads(entry_raw)
        topo = json.loads(topo_raw)
        change(entry, topo)
        raw = map_parse.topology_bytes(topo)
        entry["topology_sha256"] = hashlib.sha256(raw).hexdigest()
        (folder / map_parse.TOPOLOGY).write_bytes(raw)
        (folder / map_parse.ENTRY).write_text(json.dumps(entry, indent=2) + "\n")
        errors = map_parse.entry_errors(folder)
        (folder / map_parse.ENTRY).write_bytes(entry_raw)
        (folder / map_parse.TOPOLOGY).write_bytes(topo_raw)
        return " ".join(errors)
    assert spoil(lambda e, t: None) == ""                                                     # control
    assert "named edges left out" in spoil(lambda e, t: t["edges"].insert(0, source["edges"][0]))
    assert "named edges left out" in spoil(lambda e, t: t["nodes"][0].update(label="moved"))
    assert "rule is not" in spoil(lambda e, t: e["provenance"]["derived_from"].update(rule="by hand"))
    assert "no decision" in spoil(lambda e, t: e["provenance"]["derived_from"].update(decision=" "))
    assert "does not hold exactly" in spoil(lambda e, t: e["provenance"]["derived_from"].pop("why"))
    assert "also seeded_from or made_by" in spoil(lambda e, t: e["provenance"].update(made_by={"call": "x"}))
    assert "no other entry" in spoil(lambda e, t: e["provenance"]["derived_from"].update(key_id=folder.name))
    src_topo = cache / name / map_parse.TOPOLOGY
    kept = src_topo.read_bytes()
    src_topo.write_bytes(kept + b" ")
    assert "its source entry: topology.json is not the parse" in " ".join(map_parse.entry_errors(folder))
    src_topo.write_bytes(kept)
    shutil.move(str(cache / name), str(tmp_path / "away"))
    assert "no other entry" in " ".join(map_parse.entry_errors(folder))
    shutil.move(str(tmp_path / "away"), str(cache / name))
    assert map_parse.entry_errors(folder) == []
    other = tmp_path / "other.png"
    other.write_bytes(b"another picture")
    with pytest.raises(Refused, match="itself a derived entry"):
        map_parse.write_derived(other, folder.name, [got["edges"][0]["id"]], decision="fw-64", why={}, cache=cache)
    for bad in ([], ["no such edge"], [drop[0], drop[0]], "e01"):
        with pytest.raises(Refused, match="leaves out one or more"):
            map_parse.write_derived(other, name, bad, decision="fw-64", why={}, cache=cache)
    with pytest.raises(Refused, match="names the owner's decision"):
        map_parse.write_derived(other, name, drop, decision="", why={}, cache=cache)
    with pytest.raises(Refused, match="another step"):
        map_parse.write_derived(other, name, drop, decision="fw-64", why={}, cache=cache,
                                step=map_parse.ParseStep("P-parse", "0" * 64, "0" * 64, "claude-opus-5-5", "max"))
    with pytest.raises(Refused, match="already holds an entry"):
        map_parse.write_derived(picture, name, drop, decision="fw-64", why={}, cache=cache)


def _drawn_text(n_nodes=3):
    """A drawn text of ``n_nodes`` nodes in a row (the stored schema's form, as ``mapnav_runner.drawn_text`` writes)."""
    nodes = [{"id": f"x{i}", "label": "junction" if 1 < i < n_nodes else "way end",
              "kind": "junction" if 1 < i < n_nodes else "waypoint", "fx": round(i / (n_nodes + 1), 3), "fy": 0.5,
              "names": [], "description": "", "visible_landmarks": []} for i in range(1, n_nodes + 1)]
    edges = [{"id": f"w{i}", "u": f"x{i}", "v": f"x{i + 1}", "kind": "walkway",
              "length": {"value": 0.01, "unit": "relative", "source": "estimated"}, "status": "supported",
              "description": ""} for i in range(1, n_nodes)]
    notes = {"style": "Hand-drawn sketch with no legend and no scale bar.",
             "scale_bar": {"present": False, "text": None, "units": None, "meters_per_image_width": None},
             "north_arrow": {"present": False, "direction_deg_cw_from_image_up": None}, "legend_items": [],
             "frame_semantics": "No way leaves the map at the frame.", "floors": [], "distortion_warnings": []}
    return {"schema_version": "wg-topology-1", "map_notes": notes, "nodes": nodes, "edges": edges,
            "places": [{"name": "A place", "nodes": ["x1"]}]}


def _drawn_from(map_sha):
    return {"rule": map_parse.DRAWN_RULE, "writer": map_parse.DRAWN_WRITER, "version": 2, "area": "mlX",
            "level": "L3", "inputs": {"map": map_sha, "drawn_graph": "1" * 64, "labels": "2" * 64, "georef": "3" * 64,
                                      "marks": "5" * 64},
            "decision": "W7 (draft)"}


def test_the_drawn_reader_is_its_rule_file_and_the_toolkit_s_own_schema():
    """The drawn reader (W7): its step's prompt sha256 is its rule file's (parse_step/D-drawn.md), its schema the
    toolkit's own (no size bound), its seat "drawn", so its reader is never the parse step's; the switch's names map
    to the two steps, "model" the default."""
    step = map_parse.DRAWN_STEP
    assert hashlib.sha256(map_parse.DRAWN_RULE_FILE.read_bytes()).hexdigest() == step.prompt_sha256
    assert hashlib.sha256(map_parse.STORED_SCHEMA.read_bytes()).hexdigest() == step.schema_sha256
    assert step.reader == f"drawn:mapnav-drawn-text@exact:D-drawn.{step.prompt_sha256[:12]}"
    assert map_parse.PARSE_STEP.reader.startswith("claude:claude-opus-5-5@max:P-parse.")
    assert map_parse.READERS == {"model": map_parse.PARSE_STEP, "drawn": step}
    assert map_parse.DEFAULT_READER == "model" and map_parse.reader_step("drawn") is step
    with pytest.raises(ValueError, match="not a map reader"):
        map_parse.reader_step("claude")
    assert map_parse.step_schema(step) == map_parse.STORED_SCHEMA
    assert map_parse.step_schema(map_parse.PARSE_STEP) == map_parse.PROMPT_SCHEMA


def test_a_drawn_text_is_drawn_from_its_record_and_meets_the_toolkit_s_schema_with_no_size_bound(tmp_path):
    """``write_drawn`` enters the drawn reader's text under the drawn step's key, drawn_from its record (rule, writer,
    version, area, level, inputs by sha256, decision), with no call, token or cost, and the map-reading stage reads it
    as the drawn reader; a text larger than the prompt's size bound (200 nodes) is entered. Mutants: a drawn_from
    without a key, of another map, with another rule or writer, a version 0; a model reported; a drawn_from on the
    parse step's key; refused: a drawn_from that fails, a text the schema refuses."""
    cache = tmp_path / "cache"
    picture = tmp_path / "map.png"
    picture.write_bytes(b"a drawn map")
    sha = map_parse.sha256_of(picture)
    big = _drawn_text(230)
    assert map_parse.topology_errors(big)                      # the prompt's bound refuses it, the step's schema not
    made = map_parse.write_drawn(picture, big, drawn_from=_drawn_from(sha), cache=cache)
    assert made.key == map_parse.ParseKey.of(sha, map_parse.DRAWN_STEP)
    assert made.provenance == {"prompt_id": "D-drawn", "model_reported": [], "calls": 0, "repair_calls": 0,
                               "tokens_in": 0, "tokens_out": 0, "cost_usd_reported": 0.0,
                               "drawn_from": _drawn_from(sha)}
    folder = made.topology_path.parent
    assert map_parse.entry_errors(folder) == []
    assert map_parse.lookup(picture, cache=cache) is None      # the parse step's key holds none: two readers
    reading = map_parse.read_map(picture, step=map_parse.DRAWN_STEP, cache=cache)
    assert reading.record["reader"] == map_parse.DRAWN_STEP.reader and reading.record["cost_usd"] == 0.0
    entry_raw = (folder / map_parse.ENTRY).read_bytes()

    def spoil(change):
        entry = json.loads(entry_raw)
        change(entry)
        (folder / map_parse.ENTRY).write_text(json.dumps(entry, indent=2) + "\n")
        errors = map_parse.entry_errors(folder)
        (folder / map_parse.ENTRY).write_bytes(entry_raw)
        return " ".join(errors)
    assert spoil(lambda e: None) == ""
    assert "does not hold exactly" in spoil(lambda e: e["provenance"]["drawn_from"].pop("decision"))
    assert "map is not its key's" in spoil(lambda e: e["provenance"]["drawn_from"]["inputs"].update(map="4" * 64))
    assert "rule is not" in spoil(lambda e: e["provenance"]["drawn_from"].update(rule="read by eye"))
    assert "writer is not" in spoil(lambda e: e["provenance"]["drawn_from"].update(writer="a person"))
    assert "version" in spoil(lambda e: e["provenance"]["drawn_from"].update(version=0))
    assert "reports a model" in spoil(lambda e: e["provenance"].update(model_reported=["claude-opus-5-5"]))
    assert "neither seeded_from nor made_by" in spoil(lambda e: e["provenance"].update(made_by={"call": "x"}))
    assert "drawn_from its record" in spoil(lambda e: e["provenance"].pop("drawn_from"))
    other = tmp_path / "other.png"
    other.write_bytes(b"another drawn map")
    with pytest.raises(Refused, match="map is not its key's"):
        map_parse.write_drawn(other, _drawn_text(), drawn_from=_drawn_from(sha), cache=cache)
    with pytest.raises(Refused, match="is not written"):
        map_parse.write_drawn(other, {**_drawn_text(), "nodes": []}, drawn_from=_drawn_from(map_parse.sha256_of(other)),
                              cache=cache)
    # a drawn_from on the parse step's key: refused by the entry rules
    model = map_parse.write_parse(other, _drawn_text(), provenance={"drawn_from": _drawn_from(map_parse.sha256_of(other)),
                                                                     "model_reported": ["claude-opus-5-5"]},
                                  cache=cache)
    assert "not the drawn reader's" in " ".join(map_parse.entry_errors(model.topology_path.parent))


def test_a_silent_map_s_drawn_text_is_derived_from_the_drawn_entry_by_its_own_rule(tmp_path):
    """A silent map's drawn text (fw-64): ``write_derived`` by the drawn step from the drawn entry of its M0, the named
    edges left out (``DRAWN_DERIVED_RULE``); the entry rules derive it again; a model's reading is not its source."""
    cache = tmp_path / "cache"
    m0 = tmp_path / "m0.png"
    m0.write_bytes(b"M0")
    source = map_parse.write_drawn(m0, _drawn_text(5), drawn_from=_drawn_from(map_parse.sha256_of(m0)), cache=cache)
    silent = tmp_path / "silent.png"
    silent.write_bytes(b"M0 with a stretch not mapped")
    made = map_parse.write_derived(silent, source.key.id, ["w2"], decision="fw-64 (draft)", why={"crosses": "e39"},
                                   step=map_parse.DRAWN_STEP, cache=cache, removed_nodes=[], removed_lone_exits=[])
    assert made.provenance["derived_from"]["rule"] == map_parse.DRAWN_DERIVED_RULE
    derived = made.provenance["derived_from"]
    assert derived["removed_nodes"] == derived["removed_lone_exits"] == []
    assert [e["id"] for e in json.loads(made.topology_path.read_text())["edges"]] == ["w1", "w3", "w4"]
    assert map_parse.entry_errors(made.topology_path.parent) == []
    with pytest.raises(Refused, match="another step"):
        map_parse.write_derived(tmp_path / "m0.png", _made_by_entry(), ["e1"], decision="x", why={},
                                step=map_parse.DRAWN_STEP, cache=map_parse.CACHE)


def test_a_derived_drawn_text_leaves_out_the_nodes_and_arrows_named_and_counts_the_exits_kept(tmp_path):
    """DRAWN_DERIVED_RULE (the coordinator's order on silent texts): the derived drawn text also leaves out the nodes
    named (those the patch paints over), each once, none holding a place or keeping an edge, and the exit arrows with
    no way or room at them named by their fx, fy, each one its source's sentence names; its sentence on exit arrows
    counts the boundary_exit nodes and those arrows kept in the rule file's words. A model's reading takes neither
    list; a drawn one must name both (maybe empty)."""
    words = map_parse._drawn_frame_words()
    text = _drawn_text(5)
    for i in (1, 5):
        text["nodes"][i - 1].update(kind="boundary_exit", label="exit")
    text["places"] = [{"name": "A place", "nodes": ["x3"]}]
    at = [words["at"].format(fx=fx, fy=fy) for fx, fy in ((0.1, 0.2), (0.3, 0.4))]
    text["map_notes"]["frame_semantics"] = (words["exits.many"].format(n=2) + " "
                                            + words["exits.lone_many"].format(n=2, where="; ".join(at)))
    got = map_parse.drawn_derived_topology(text, ["w4"], ["x5"], [[0.3, 0.4]])
    assert [n["id"] for n in got["nodes"]] == ["x1", "x2", "x3", "x4"] and [e["id"] for e in got["edges"]] == [
        "w1", "w2", "w3"]
    assert got["map_notes"]["frame_semantics"] == words["exits.one"] + " " + words["exits.lone_one"].format(
        where=at[0])
    assert map_parse.drawn_derived_topology(text, ["w4"], ["x5"], [[0.3, 0.4], [0.1, 0.2]])["map_notes"][
        "frame_semantics"] == words["exits.one"]
    assert map_parse.drawn_derived_topology(text, ["w4"], [], [])["map_notes"] == text["map_notes"]
    for nodes, lone, why in ((["x4"], [], "keeps an edge"), (["x3", "x3"], [], "each once"), (["x9"], [], "each once"),
                             ([], [[0.5, 0.5]], "names, each once"), ([], [[0.1, 0.2], [0.1, 0.2]], "names, each once"),
                             ([], [0.1], "by \\[fx, fy\\]")):
        with pytest.raises(Refused, match=why):
            map_parse.drawn_derived_topology(text, ["w4"], nodes, lone)
    text["places"] = [{"name": "A place", "nodes": ["x5"]}]
    with pytest.raises(Refused, match="holds a place"):
        map_parse.drawn_derived_topology(text, ["w4"], ["x5"], [])
    cache = tmp_path / "cache"
    m0 = tmp_path / "m0.png"
    m0.write_bytes(b"M0")
    source = map_parse.write_drawn(m0, _drawn_text(5), drawn_from=_drawn_from(map_parse.sha256_of(m0)), cache=cache)
    silent = tmp_path / "silent.png"
    silent.write_bytes(b"M0 with a stretch not mapped")
    with pytest.raises(Refused, match="names the nodes and the arrows"):
        map_parse.write_derived(silent, source.key.id, ["w2"], decision="C", why={}, step=map_parse.DRAWN_STEP,
                                cache=cache, removed_nodes=[])
