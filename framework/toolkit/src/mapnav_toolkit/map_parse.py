"""The method's own reading of the map: the one parse step our harnesses share, from the raw map image to the topology
they plan over (owner decision R10, 2026-10-21: every method gets just the raw map and parses it itself; the benchmark
hands no topology).

A parse is identified by its key (``ParseKey``): the sha256 of the map image, the sha256 of the parse prompt as sent,
the sha256 of the output schema that prompt embeds, the model and its effort. The parse cache (``CACHE``, this
package's ``map_parses/``: the one home of the parses our harnesses use) holds one folder per key, named by the key's
own sha256 (``ParseKey.id``), with

  topology.json   the parse, byte for byte as the model's reply was checked and kept;
  entry.json      ``mapnav.map_parse/1``: the key, the parse's sha256 and its provenance (prompt id and template,
                  model as reported, when it was made, its calls, tokens and reported cost, and where the entry came
                  from: ``seeded_from`` a parse record, ``made_by`` the parse call, or ``derived_from`` another
                  entry on the owner's decision, ``DERIVED_RULE``). ``model_reported`` is the list
                  of every id the client reported (a helper model beside the key's model included); the key's model
                  ran when exactly one of them is it or extends it (``model_ids.requested_model_ran``, the agent
                  core's rule too); ``entry_errors`` holds an entry to these rules.

The step is in this package (``parse_step/``): the P-parse template (``TEMPLATE``) and the output schema it embeds
(``PROMPT_SCHEMA``, the schema of commit 930d636, byte for byte). ``render_prompt`` fills the template exactly as the
2026-10-13 parses were rendered (``output_schema`` = the schema as ``json.dumps(schema, indent=1)``, ``size_bound`` =
``SIZE_BOUND``, the optional slots at their defaults), so the rendered text's sha256 is ``PARSE_STEP.prompt_sha256``
and the cached entries stay valid under their own key (``framework/toolkit/tests/test_map_parse.py`` proves it).
``check_reply`` reads a model's reply as the 2026-10-13 parser did (the whole text, else the fenced blocks, else the
top-level objects; the last that passes wins) and checks it against the prompt's schema, the references (unique ids;
every edge and place names existing nodes) and the toolkit's own topology schema (``maps.validate_topology``).
Before the checks it drops every null extra key where the two schemas differ (``null_extra_keys``: an object the
prompt's schema leaves open and the toolkit's schema closes; owner, 2026-11-08) and returns their JSON pointers, which
the parse call records in the entry's provenance (``reply_check``).
The model call itself is the agent core's (``mapnav_agent.map_parsing``, ``./mapnav parse-map``): the toolkit never
imports the agent core; ``write_parse`` enters a checked parse into the cache, never over an entry already there.

``parse_map`` gives the run's parse (``cache``: another cache folder, for tests; default ``CACHE``): a cache hit is
loaded with no model call, after its entry is checked against the key asked (the map's sha256 above all), the
folder's name and the parse's sha256; a miss is refused in one line (a trip never parses: a new parse is the paid
preparation step ``./mapnav parse-map``, made before the run). A miss never falls back to another parse. ``seed``
enters a parse made by exactly this step from its parse record (``wg-parse-record-1``), after every sha256 the record
names is checked against the files.

``write_derived`` enters a reading derived from a cached one (``DERIVED_RULE``: its source's parse with the named edges
left out, nothing else changed) under the key of the map it serves, on the owner's decision its entry names (RQ3's
silent map of a closure, M0^-: M0's reading less the edges through the closure's slab, fw-64); a run's
map-reading stage reads it as it reads any entry of its map's key, and ``entry_errors`` derives it again from its
source.

``MapParse.write_record`` writes what the run used into its records folder (``RECORD``).

``read_map`` is a harness's map-reading stage inside its own run (P24, fw-24: the benchmark hands no parse, R10; the
framework's preflight hands none): a cache hit by the step's reader (``ParseStep.reader``), recorded as ``cached`` with
the stored parse's original cost and time, or a refusal; ``no_reading`` is a run that reads none (reader ``NO_READER``).
"""
from __future__ import annotations

import copy
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import re
import tempfile
from typing import Any, ClassVar, Mapping, Sequence

from jsonschema import Draft202012Validator

from mapnav_eval.root import resource

from .contracts import ContractError, strict_json_loads
from .maps import validate_topology
from .model_ids import reported_model_ids, requested_model_ran
from .records import atomic_bytes, write_json
from .refusal import Refused

ENTRY_FORMAT = "mapnav.map_parse/1"
PARSE_RECORD_FORMAT = "wg-parse-record-1"
CACHE = resource("mapnav_toolkit", "map_parses")        # package data: the approved parses (code_sha256 skips it)
TOPOLOGY, ENTRY, RECORD = "topology.json", "entry.json", "map_parse.json"


# The seat the parse step runs on: the Claude CLI (``mapnav_agent.map_parsing``, the model family's backend for
# ``PARSE_STEP``'s Claude model). The drawn reader's seat is ``DRAWN_SEAT`` (no model: our own program, W7).
PARSE_SEAT = "claude"


@dataclass(frozen=True)
class ParseStep:
    """What the parse step sends and to whom (everything of the key but the map), and the seat it runs on."""
    prompt_id: str
    prompt_sha256: str          # the prompt as sent (the map goes with it as an image)
    schema_sha256: str          # the output schema the prompt embeds
    model: str
    effort: str
    seat: ClassVar[str] = PARSE_SEAT    # not a field, not in the key: the drawn reader's step is a ``DrawnStep``

    @property
    def reader(self) -> str:
        """This step as a map reader (P24, fw-24: report.json ``map_reading.reader`` and the row-identity key
        ``map_reader``), "<seat>:<model>:<prompt version>": the seat it runs on (``PARSE_SEAT``; the drawn reader's
        ``DRAWN_SEAT``), its model at its effort (``model@effort``) and its prompt (``prompt_id.<the first 12 hex of
        the prompt's sha256>``, which covers the schema the prompt embeds). Two steps that differ in any of them are
        two readers, whose rows never pool."""
        return f"{self.seat}:{self.model}@{self.effort}:{self.prompt_id}.{self.prompt_sha256[:12]}"


# The map reader of a run that reads no parse of the map (a withheld or blank map, mip_nav's map_text=none).
NO_READER = "none"


# The step that parsed area C's approved maps on 2026-10-13 (their parse records, wg-parse-record-1, give every value):
# P-parse rendered once for every map (nothing in its text depends on the area or the level): ``render_prompt()``, whose
# sha256 is the records' ``rendered_sha256``. The records name the template as ``template_sha256`` 2d80afcf407e...
# (git show e74b134:prompts/P-parse.md); the template here (``TEMPLATE``, 16aaf668c4bc...) is that file after commit
# 1ec8afc, which changed one placeholder note in its front matter and nothing that is rendered. The schema it embeds is
# ``schema_sha256`` 935ee35ec28c... (``PROMPT_SCHEMA``, git show 930d636:src/wayfarer/schema/topology.schema.json), not
# the toolkit's own schema, which the loaded parse must also meet (``maps.validate_topology``). Claude Opus 5.5 at
# effort max. The key values are written out, not computed: they name the cached entries, and a template or schema that
# no longer renders them is refused by the parse call (``check_step``), never a silent new key.
PARSE_STEP = ParseStep(prompt_id="P-parse",
                       prompt_sha256="d3dc0c53439cf6f3f0921dbd26cf428341b095133e7ba7e4319b2763e7665405",
                       schema_sha256="935ee35ec28ca1d34787f621b0d8c4fa3b4413a3d125258e0acc0f94a3070826",
                       model="claude-opus-5-5", effort="max")
STEP_DIR = resource("mapnav_toolkit", "parse_step")
TEMPLATE = STEP_DIR / "P-parse.md"
PROMPT_SCHEMA = STEP_DIR / "topology.schema.json"
# The toolkit's own schema of a stored parse (``maps.validate_topology`` reads the same file).
STORED_SCHEMA = resource("mapnav_toolkit", "schemas") / "topology.schema.json"
# What ``check_reply`` drops (owner, 2026-11-08, after area mlH2 L0's two replies were refused for one null extra
# map_notes key each): ``null_extra_keys``' rule, as the parse call records it beside the keys dropped.
NULL_EXTRA_RULE = ("a key whose value is JSON null, in an object the prompt's schema shows the model and leaves "
                   "open (no additionalProperties false) while the toolkit's topology schema closes it "
                   "(additionalProperties false), and that neither schema names, is dropped before the checks; any "
                   "other extra key is refused as before")
# The size slot as the 2026-10-13 parses filled it (their records' ``size_bound``; wayfarer
# parse.topology.DEFAULT_MAX_NODES = 80 at commit 930d636).
SIZE_BOUND = "at most 80 nodes"
PARSE_COMMAND = "./mapnav parse-map --map <image> (a dry run; --allow-model-calls makes the paid call)"
# A reading derived from another entry (``write_derived``; fw-64, RQ3's silent map): the rule its entry names and is
# checked by, and what its ``derived_from`` holds.
DERIVED_RULE = ("the source entry's parse (derived_from.key_id: made by the parse call or seeded, by the same prompt, "
                "schema, model and effort) with the edges derived_from.removed_edges names left out and nothing else "
                "changed: every node, place and note and every other edge as the source holds them, in its order")
DERIVED_KEYS = ("key_id", "map_image_sha256", "topology_sha256", "removed_edges", "rule", "decision", "why")
# The drawn reader (W7): the exact text of a drawn map, written by our own program from the map maker's record of the
# drawing (``mapnav_runner.drawn_text``: the drawn graph, the labels, the engine's record of the level and the marks
# file of its marks, open floors and barriers), never read from the picture by a model, so that no result can be a
# reading error; it says only what the picture draws. Its "prompt" is the rule it is written by
# (``DRAWN_RULE_FILE``, parse_step/D-drawn.md: every rule, parameter and fixed word of the text; a change of any is a
# new file, so a new key); its schema the toolkit's own (``STORED_SCHEMA``: a drawn text has as many nodes as the
# drawing, so the prompt schema's size bound is not its); its "model" the writer, its "effort" "exact", its seat
# ``DRAWN_SEAT``. The key values are written out, as PARSE_STEP's: a rule file or a schema that no longer hashes to them
# is refused by the tests, never a silent new key. An entry of it is ``drawn_from`` its record (``write_drawn``), or
# derived from such an entry (``write_derived``, a silent map's text); the evaluation side derives it again from the
# record, byte for byte (``./mapnav area drawn-text <area> --check``), since the toolkit never reads a record.
DRAWN_SEAT = "drawn"
DRAWN_RULE_FILE = STEP_DIR / "D-drawn.md"


class DrawnStep(ParseStep):
    """The drawn reader's step: a parse step whose seat is ``DRAWN_SEAT`` (no model: our own program)."""
    seat: ClassVar[str] = DRAWN_SEAT


DRAWN_STEP = DrawnStep(prompt_id="D-drawn",
                       prompt_sha256="0ee86e12ee853626a7cb51ffa2e1c0cb19e3b3d8a9ec674342b8f1fae69be74f",
                       schema_sha256="35df22a057c574314f1f33304fcd74525567d5443b484341298b919d5f8c5ff0",
                       model="mapnav-drawn-text", effort="exact")
# The map readers a run may choose (the switch ``map_reader``, recorded in its report and row identity as the step's
# ``reader``): "model", Claude's reading of the picture (``PARSE_STEP``, the default: every record made before the
# switch read it), and "drawn", the exact text of the drawing (``DRAWN_STEP``).
READERS = {"model": PARSE_STEP, "drawn": DRAWN_STEP}
DEFAULT_READER = "model"
DRAWN_RULE = ("the exact text of the drawing, written by drawn_from.writer at drawn_from.version by the rule of the "
              "step's prompt (parse_step/D-drawn.md) from the record of the level drawn_from.area drawn_from.level "
              "(drawn_from.inputs: the map, its drawn graph, its labels, the engine's record of the drawing and the "
              "marks file, by sha256), never read from the picture by a model, saying only what the picture draws; "
              "checked by deriving it again from that record, byte for byte, and every edge and place against the "
              "record's raw lines and the picture's pixels")
DRAWN_KEYS = ("rule", "writer", "version", "area", "level", "inputs", "decision")
DRAWN_INPUTS = ("map", "drawn_graph", "labels", "georef", "marks")
DRAWN_WRITER = "mapnav_runner.drawn_text"
# A reading derived from a drawn entry (a silent map's drawn text, fw-64; the coordinator's order of 18 Dec): the
# drawn source's text less the edges whose line meets the patch, the nodes the closed patch covers and the exit arrows
# with no way or room at them it hides, the sentence on exit arrows counting what is kept (``drawn_derived_topology``);
# its derived_from also names the nodes and those arrows.
DRAWN_DERIVED_RULE = ("the source entry's text (derived_from.key_id: drawn from its record, by the same rule, schema, "
                      "writer and effort) with the edges derived_from.removed_edges names, the nodes "
                      "derived_from.removed_nodes names (those the patch paints over: none holds a place or keeps an "
                      "edge) and the exit arrows with no way or room at them derived_from.removed_lone_exits names (by "
                      "their fx, fy) left out, the map notes' sentence on exit arrows counting the boundary_exit nodes "
                      "and those arrows kept in the rule file's words; nothing else changed: every other node, every "
                      "place and note and every other edge as the source holds them, in its order")
DRAWN_DERIVED_KEYS = ("key_id", "map_image_sha256", "topology_sha256", "removed_edges", "removed_nodes",
                      "removed_lone_exits", "rule", "decision", "why")


def reader_step(reader: str) -> ParseStep:
    """The step of a map reader's name (``READERS``); ValueError for a name that is none."""
    if reader not in READERS:
        raise ValueError(f"{reader!r} is not a map reader ({', '.join(READERS)})")
    return READERS[reader]


def is_drawn_key(key: "ParseKey") -> bool:
    """Whether a cache key is the drawn reader's (its step's prompt, schema, model and effort)."""
    return (key.prompt_sha256, key.schema_sha256, key.model, key.effort) == (
        DRAWN_STEP.prompt_sha256, DRAWN_STEP.schema_sha256, DRAWN_STEP.model, DRAWN_STEP.effort)


def step_schema(step: ParseStep) -> Path:
    """The schema a parse of ``step`` is checked by when it is entered: the prompt's for the parse step (its size bound
    is the parse call's), the toolkit's own for the drawn reader (as many nodes as the drawing)."""
    return STORED_SCHEMA if isinstance(step, DrawnStep) else PROMPT_SCHEMA
SLOT = re.compile(r"\{\{([a-z][a-z0-9_]*)\}\}")
FENCE = re.compile(r"```[ \t]*(?:json|JSON)?[ \t]*\n(.*?)\n?```", re.DOTALL)
MAX_ERRORS = 12


def sha256_of(path: str | Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@dataclass(frozen=True)
class ParseKey:
    map_image_sha256: str
    prompt_sha256: str
    schema_sha256: str
    model: str
    effort: str

    @classmethod
    def of(cls, map_image_sha256: str, step: ParseStep = PARSE_STEP) -> "ParseKey":
        return cls(map_image_sha256, step.prompt_sha256, step.schema_sha256, step.model, step.effort)

    def as_dict(self) -> dict:
        return asdict(self)

    @property
    def id(self) -> str:
        """The key's own sha256 (its JSON, keys sorted, no spaces): the name of its cache folder."""
        text = json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class MapParse:
    """One parse from the cache: its key, its topology file (the raw parse) and its entry's provenance."""
    key: ParseKey
    topology_path: Path
    topology_sha256: str
    provenance: Mapping[str, Any]

    def record(self) -> dict:
        return {"format": ENTRY_FORMAT, "key": self.key.as_dict(), "key_id": self.key.id,
                "topology_sha256": self.topology_sha256, "source": "cache", "model_called": False,
                "provenance": dict(self.provenance)}

    def write_record(self, records: str | Path) -> Path:
        """``<records>/map_parse.json``: which parse the run used (its key, its sha256, its provenance)."""
        path = Path(records) / RECORD
        write_json(path, self.record())
        return path


def _read_json(path: Path, what: str) -> Any:
    try:
        return strict_json_loads(path.read_text(encoding="utf-8"))
    except (OSError, ContractError) as exc:
        raise Refused(f"{what} {path} is unreadable: {exc}") from None


def lookup(map_path: str | Path, *, step: ParseStep = PARSE_STEP,
           cache: str | Path | None = None) -> MapParse | None:
    """The cached parse of this map file by this step, or None (a miss): ``cached``, by the file's sha256."""
    return cached(sha256_of(map_path), step=step, cache=cache)


def cached(map_image_sha256: str, *, step: ParseStep = PARSE_STEP,
           cache: str | Path | None = None) -> MapParse | None:
    """The cached parse of the map with this sha256 by this step, or None (a miss): a ladder's plan asks by the area
    manifest's pin, before any map is at hand. An entry that is there but does not hold what its key promises (another
    key, another folder, another parse, a parse the toolkit's schema refuses) is refused."""
    key = ParseKey.of(map_image_sha256, step)
    folder = Path(CACHE if cache is None else cache) / key.id
    if not folder.is_dir():
        return None
    entry = _read_json(folder / ENTRY, "the parse cache entry")
    if not isinstance(entry, dict) or entry.get("format") != ENTRY_FORMAT:
        raise Refused(f"the parse cache entry {folder / ENTRY} is not {ENTRY_FORMAT}")
    if entry.get("key") != key.as_dict() or entry.get("key_id") != key.id:
        raise Refused(f"the parse cache entry {folder / ENTRY} was made for another key than its folder's "
                      f"(map sha256 {key.map_image_sha256[:12]}..., {step.prompt_id} {step.model} {step.effort})")
    topology = folder / TOPOLOGY
    if not topology.is_file() or sha256_of(topology) != entry.get("topology_sha256"):
        raise Refused(f"the parse cache's {topology} is not the parse its entry names (topology_sha256)")
    try:
        validate_topology(strict_json_loads(topology.read_text(encoding="utf-8")))
    except ContractError as exc:
        raise Refused(f"the parse cache's {topology} does not meet the topology schema: {exc}") from None
    return MapParse(key, topology, entry["topology_sha256"], entry.get("provenance") or {})


def entry_errors(folder: str | Path) -> list[str]:
    """What is wrong with a cache folder as a committed entry (empty: nothing): exactly ``entry.json`` and
    ``topology.json``; the entry's format, its key's id the folder's name; the parse its ``topology_sha256`` and meeting
    the prompt's schema; its provenance either ``seeded_from`` a parse record or ``made_by`` the parse call; and the
    key's model among the ids it reports (``model_ids.requested_model_ran`` over ``provenance.model_reported``: the
    one rule the parse call checked its reply by); a ``reply_check`` (O96), when there, ``NULL_EXTRA_RULE`` and keys the
    parse does not hold (``_reply_check_errors``). A ``derived_from`` entry (``write_derived``) is neither seeded nor
    made by the call, and is derived again from its source (``_derived_errors``). An entry of the drawn reader's key
    (``DRAWN_STEP``) is ``drawn_from`` its record (``_drawn_errors``) or derived from such an entry, meets the
    toolkit's own schema (not the prompt's size bound) and reports no model; no other entry is drawn_from a record."""
    folder = Path(folder)
    errors = []
    if sorted(f.name for f in folder.iterdir()) != [ENTRY, TOPOLOGY]:
        return [f"{folder} holds {sorted(f.name for f in folder.iterdir())}, not exactly {[ENTRY, TOPOLOGY]}"]
    try:
        entry = strict_json_loads((folder / ENTRY).read_text(encoding="utf-8"))
        key = ParseKey(**entry["key"])
    except (ContractError, KeyError, TypeError) as exc:
        return [f"{folder / ENTRY} is not a parse cache entry: {exc}"]
    if entry.get("format") != ENTRY_FORMAT:
        errors.append(f"format {entry.get('format')!r}, not {ENTRY_FORMAT}")
    if not entry.get("key_id") == folder.name == key.id:
        errors.append(f"key_id {entry.get('key_id')!r}, folder {folder.name!r}, key's id {key.id!r} differ")
    drawn = is_drawn_key(key)
    if sha256_of(folder / TOPOLOGY) != entry.get("topology_sha256"):
        errors.append("topology.json is not the parse its entry names (topology_sha256)")
    else:
        errors += [f"topology.json: {e}" for e in topology_errors(json.loads((folder / TOPOLOGY).read_text()),
                                                                  STORED_SCHEMA if drawn else PROMPT_SCHEMA)]
    provenance = entry.get("provenance") or {}
    made_by = (provenance.get("made_by") or {}).get("call")
    if "derived_from" in provenance:
        if provenance.get("seeded_from") or provenance.get("made_by") or "drawn_from" in provenance:
            errors.append("its provenance is derived_from another entry and also seeded_from or made_by (or drawn_from)")
        errors += _derived_errors(provenance["derived_from"], folder, key)
    elif drawn:
        if provenance.get("seeded_from") or provenance.get("made_by") or "drawn_from" not in provenance:
            errors.append("its key is the drawn reader's: its provenance is drawn_from its record (or derived_from a "
                          "drawn entry), and neither seeded_from nor made_by")
        else:
            errors += _drawn_errors(provenance["drawn_from"], key)
    elif "drawn_from" in provenance:
        errors.append("its provenance is drawn_from a record, but its key is not the drawn reader's")
    elif not provenance.get("seeded_from") and made_by != "mapnav_agent.map_parsing":
        errors.append(f"its provenance is neither seeded_from a parse record nor made_by the parse call ({made_by!r})")
    check = provenance.get("reply_check")
    if check is not None:
        errors += _reply_check_errors(check, folder / TOPOLOGY)
    if drawn:
        if provenance.get("model_reported"):
            errors.append("its key is the drawn reader's, but it reports a model")
    elif requested_model_ran(key.model, provenance.get("model_reported")) is None:
        errors.append(f"its reported models {provenance.get('model_reported')!r} do not show the key's model "
                      f"{key.model!r} ran")
    return errors


def _drawn_errors(drawn: Any, key: "ParseKey") -> list[str]:
    """What is wrong with a drawn entry's ``drawn_from`` (``DRAWN_RULE``; empty: nothing): exactly ``DRAWN_KEYS``; the
    rule and the writer; a version (a whole number from 1); the area, the level and its decision named; its
    inputs the sha256 of each of ``DRAWN_INPUTS``, its map the key's. Whether the text is its record's is the
    evaluation side's check (it derives it again: the toolkit never reads a record)."""
    if not isinstance(drawn, dict) or sorted(drawn) != sorted(DRAWN_KEYS):
        return [f"its drawn_from does not hold exactly {list(DRAWN_KEYS)}"]
    errors = []
    if drawn["rule"] != DRAWN_RULE:
        errors.append("its drawn_from's rule is not DRAWN_RULE")
    if drawn["writer"] != DRAWN_WRITER:
        errors.append(f"its drawn_from's writer is not {DRAWN_WRITER}")
    version = drawn["version"]
    if not isinstance(version, int) or isinstance(version, bool) or version < 1:
        errors.append("its drawn_from's version is not a whole number from 1")
    for what in ("area", "level", "decision"):
        if not isinstance(drawn[what], str) or not drawn[what].strip():
            errors.append(f"its drawn_from names no {what}")
    inputs = drawn["inputs"]
    if (not isinstance(inputs, dict) or sorted(inputs) != sorted(DRAWN_INPUTS)
            or not all(isinstance(v, str) and re.fullmatch(r"[0-9a-f]{64}", v) for v in inputs.values())):
        errors.append(f"its drawn_from's inputs are not the sha256 of each of {list(DRAWN_INPUTS)}")
    elif inputs["map"] != key.map_image_sha256:
        errors.append("its drawn_from's map is not its key's")
    return errors


def _reply_check_errors(check: Any, topology: Path) -> list[str]:
    """What is wrong with an entry's ``reply_check`` (O96): its rule must be ``NULL_EXTRA_RULE``, its keys a non-empty
    list of JSON pointers, none of them in the stored parse."""
    if not isinstance(check, dict) or sorted(check) != ["dropped_null_extra_keys", "rule"]:
        return [f"its reply_check {check!r} is not {{dropped_null_extra_keys, rule}}"]
    errors = []
    if check["rule"] != NULL_EXTRA_RULE:
        errors.append("its reply_check's rule is not NULL_EXTRA_RULE")
    pointers = check["dropped_null_extra_keys"]
    if not isinstance(pointers, list) or not pointers or not all(isinstance(p, str) and p.startswith("/")
                                                                 for p in pointers):
        return errors + [f"its reply_check's dropped keys {pointers!r} are not a non-empty list of JSON pointers"]
    try:
        parse = json.loads(topology.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return errors + ["its reply_check cannot be checked against an unreadable topology.json"]
    for pointer in pointers:
        try:
            _resolve(parse, pointer)
        except (KeyError, IndexError, TypeError, ValueError):
            continue
        errors.append(f"its reply_check names {pointer} as dropped, but topology.json holds it")
    return errors


def derived_topology(source: Mapping[str, Any], removed_edges: Any) -> dict:
    """``DERIVED_RULE``'s parse: a copy of ``source`` (a parse) without the edges ``removed_edges`` names (a list of its
    edge ids: at least one, none twice, each one of its edges), nothing else changed; Refused otherwise."""
    ids = [e.get("id") for e in source.get("edges") or [] if isinstance(e, Mapping)]
    removed = list(removed_edges) if isinstance(removed_edges, (list, tuple)) else []
    if (not removed or not all(isinstance(i, str) for i in removed) or len(set(removed)) != len(removed)
            or set(removed) - set(ids)):
        raise Refused(f"a derived reading leaves out one or more of its source's edges by id, each once: "
                      f"{removed_edges!r} (its source has {len(ids)} edges)")
    out = copy.deepcopy(dict(source))
    out["edges"] = [e for e in out["edges"] if e["id"] not in set(removed)]
    return out


def _drawn_frame_words() -> dict:
    """The rule file's fixed words of the sentence on exit arrows, as the drawn writer fills them: its head
    (exits.many with {n}, exits.one, exits.none), its tail on arrows with no way or room at them (exits.lone_many with
    {n} and {where}, exits.lone_one with {where}) and a place (at, with {fx} and {fy})."""
    text = DRAWN_RULE_FILE.read_text(encoding="utf-8")
    words = dict(re.findall(r"^- ([a-z_]+(?:\.[a-z_]+)?): (.+)$", text.split("## Fixed words")[1].split("##")[0], re.M))
    return {k: words[k] for k in ("exits.many", "exits.one", "exits.none", "exits.lone_many", "exits.lone_one", "at")}


def _exits_head(words: Mapping[str, str], n: int) -> str:
    return words["exits.many"].format(n=n) if n > 1 else words["exits.one"] if n == 1 else words["exits.none"]


def _lone_tail(words: Mapping[str, str], where: Sequence[str]) -> str:
    if not where:
        return ""
    return " " + (words["exits.lone_many"].format(n=len(where), where="; ".join(where)) if len(where) > 1
                  else words["exits.lone_one"].format(where=where[0]))


def _frame_kept(frame: str, words: Mapping[str, str], exits: int, kept: int, lone_gone: Sequence[Any]) -> str:
    """The sentence on exit arrows of a drawn text, ``frame``, saying ``exits`` boundary_exit nodes, made to say
    ``kept`` and to leave out the arrows with no way or room at them at the places ``lone_gone`` names ([fx, fy]
    each); Refused unless it is the rule file's sentence."""
    head = _exits_head(words, exits)
    if not frame.startswith(head):
        raise Refused("the source's sentence on exit arrows is not the rule file's for its boundary_exit nodes")
    tail = frame[len(head):]
    where: list = []
    if tail:
        for k in ("exits.lone_many", "exits.lone_one"):
            m = re.match("^ " + re.escape(words[k]).replace(re.escape("{n}"), r"\d+").replace(
                re.escape("{where}"), "(?P<where>.+)") + "$", tail)
            if m:
                where = m.group("where").split("; ")
                break
        if _lone_tail(words, where) != tail:
            raise Refused("the source's sentence on exit arrows with no way or room at them is not the rule file's")
    gone = [words["at"].format(fx=fx, fy=fy) for fx, fy in lone_gone]
    if len(set(gone)) != len(gone) or set(gone) - set(where):
        raise Refused(f"a derived drawn text leaves out arrows with no way or room at them that its source's sentence "
                      f"names, each once: {lone_gone!r}")
    return _exits_head(words, kept) + _lone_tail(words, [w for w in where if w not in set(gone)])


def drawn_derived_topology(source: Mapping[str, Any], removed_edges: Any, removed_nodes: Any,
                           removed_lone_exits: Any = ()) -> dict:
    """``DRAWN_DERIVED_RULE``'s text: a copy of ``source`` (a drawn text) without the edges ``removed_edges`` names (at
    least one, none twice, each one of its edges), the nodes ``removed_nodes`` names (none twice, each one of its
    nodes, none holding a place or keeping an edge) and the exit arrows with no way or room at them at the places
    ``removed_lone_exits`` names ([fx, fy] each, as its sentence gives them, each once); its map notes' sentence on
    exit arrows counting the boundary_exit nodes and those arrows kept (the rule file's words); nothing else changed.
    Refused otherwise."""
    out = derived_topology(source, removed_edges)
    gone = list(removed_nodes) if isinstance(removed_nodes, (list, tuple)) else None
    ids = [n.get("id") for n in source.get("nodes") or [] if isinstance(n, Mapping)]
    if gone is None or not all(isinstance(i, str) for i in gone) or len(set(gone)) != len(gone) or set(gone) - set(ids):
        raise Refused(f"a derived drawn text leaves out nodes of its source by id, each once: {removed_nodes!r}")
    lone = list(removed_lone_exits) if isinstance(removed_lone_exits, (list, tuple)) else None
    if lone is None or not all(isinstance(p, (list, tuple)) and len(p) == 2 and all(
            isinstance(v, (int, float)) and not isinstance(v, bool) for v in p) for p in lone):
        raise Refused(f"a derived drawn text names the arrows it leaves out by [fx, fy]: {removed_lone_exits!r}")
    placed = {n for p in source.get("places") or [] for n in p.get("nodes") or []}
    linked = {n for e in out["edges"] for n in (e["u"], e["v"])}
    if set(gone) & (placed | linked):
        raise Refused(f"a derived drawn text cannot leave out a node that holds a place or keeps an edge: "
                      f"{sorted(set(gone) & (placed | linked))}")
    out["nodes"] = [n for n in out["nodes"] if n["id"] not in set(gone)]
    exits = sum(1 for n in source["nodes"] if n.get("kind") == "boundary_exit")
    kept = sum(1 for n in out["nodes"] if n.get("kind") == "boundary_exit")
    if kept != exits or lone:
        frame = str((source.get("map_notes") or {}).get("frame_semantics") or "")
        out["map_notes"]["frame_semantics"] = _frame_kept(frame, _drawn_frame_words(), exits, kept, lone)
    return out


def _derived_errors(derived: Any, folder: Path, key: ParseKey) -> list[str]:
    """What is wrong with a derived entry (``DERIVED_RULE``; empty: nothing): its ``derived_from`` holds exactly
    ``DERIVED_KEYS`` (the rule, a decision); its source is another entry of the same cache, not itself derived,
    meeting the entry rules, read by the same prompt, schema, model and effort as this entry's key, of the map and
    with the parse its ``derived_from`` names; and this entry's parse is the source's derived again
    (``derived_topology``), byte for byte."""
    keys = DRAWN_DERIVED_KEYS if is_drawn_key(key) else DERIVED_KEYS
    if not isinstance(derived, dict) or sorted(derived) != sorted(keys):
        return [f"its derived_from does not hold exactly {list(keys)}"]
    errors = []
    if derived["rule"] != (DRAWN_DERIVED_RULE if is_drawn_key(key) else DERIVED_RULE):
        errors.append("its derived_from's rule is not DERIVED_RULE (DRAWN_DERIVED_RULE for a drawn entry)")
    if not isinstance(derived["decision"], str) or not derived["decision"].strip():
        errors.append("its derived_from names no decision")
    name = str(derived["key_id"])
    source = folder.parent / name
    if not name or name == folder.name or not (source / ENTRY).is_file():
        return errors + [f"its derived_from names no other entry of its cache ({name[:12]!r})"]
    try:
        src = strict_json_loads((source / ENTRY).read_text(encoding="utf-8"))
    except (OSError, ContractError) as exc:
        return errors + [f"its source entry is unreadable: {exc}"]
    if "derived_from" in (src.get("provenance") or {}):
        return errors + ["its source is itself a derived entry"]
    errors += [f"its source entry: {e}" for e in entry_errors(source)[:3]]
    sk = src.get("key") or {}
    if [sk.get(k) for k in ("prompt_sha256", "schema_sha256", "model", "effort")] != [
            key.prompt_sha256, key.schema_sha256, key.model, key.effort]:
        errors.append("its source was read by another step (prompt, schema, model or effort) than its own key's")
    if sk.get("map_image_sha256") != derived["map_image_sha256"]:
        errors.append("its source is not of the map its derived_from names")
    if src.get("topology_sha256") != derived["topology_sha256"]:
        return errors + ["its source's parse is not the one its derived_from names"]
    try:
        made = json.loads((source / TOPOLOGY).read_text(encoding="utf-8"))
        again = topology_bytes(drawn_derived_topology(made, derived["removed_edges"], derived["removed_nodes"],
                                                      derived["removed_lone_exits"])
                               if is_drawn_key(key) else derived_topology(made, derived["removed_edges"]))
    except Refused as exc:
        return errors + [f"its derived_from: {exc}"]
    if again != (folder / TOPOLOGY).read_bytes():
        errors.append("topology.json is not its source's parse with the named edges left out (DERIVED_RULE; "
                      "DRAWN_DERIVED_RULE for a drawn entry)")
    return errors


def _unescape(part: str) -> str:
    return part.replace("~1", "/").replace("~0", "~")        # RFC 6901: ~1 first, then ~0


def _resolve(obj: Any, pointer: str) -> Any:
    """The value at a JSON pointer (``KeyError``, ``IndexError``, ``TypeError`` or ``ValueError`` when it is not
    there)."""
    for part in pointer.split("/")[1:]:
        part = _unescape(part)
        obj = obj[int(part)] if isinstance(obj, list) else obj[part]
    return obj


def parse_map(map_path: str | Path, *, allow_model_calls: bool, step: ParseStep = PARSE_STEP,
              cache: str | Path | None = None) -> MapParse:
    """The run's parse of the map: the cached one (no model call), else refused: a new parse is the paid preparation
    step (``mapnav_agent.map_parsing``, ``./mapnav parse-map``), never made inside a trip, whatever
    ``allow_model_calls`` says (it only words the refusal)."""
    found = lookup(map_path, step=step, cache=cache)
    if found is not None:
        return found
    what = (f"the method's parse cache holds no parse of the map {Path(map_path).name} (sha256 "
            f"{sha256_of(map_path)[:12]}...) by {step.prompt_id} at {step.model} effort {step.effort}")
    if not allow_model_calls:
        raise Refused(f"{what}: a new parse is a paid model call (--allow-model-calls), made before the run by "
                      f"{PARSE_COMMAND}")
    raise Refused(f"{what}: a trip never parses; parse the map first with {PARSE_COMMAND}")


@dataclass(frozen=True)
class MapReading:
    """A run's map-reading stage (P24, fw-24): the parse it read (None: it read none) and its record, result.json's
    and report.json's ``map_reading`` {reader, parse_sha256, cost_usd, time_s, cached}."""
    parse: MapParse | None
    record: Mapping[str, Any]


def _made_s(provenance: Mapping[str, Any]) -> float | None:
    """How long the parse took to make, from its provenance's ``made_utc`` {started, ended}; None when not recorded."""
    from datetime import datetime
    made = provenance.get("made_utc") or {}
    try:
        return round((datetime.fromisoformat(made["ended"]) - datetime.fromisoformat(made["started"])).total_seconds(), 1)
    except (KeyError, TypeError, ValueError):
        return None


def read_map(map_path: str | Path, *, step: ParseStep = PARSE_STEP, cache: str | Path | None = None) -> MapReading:
    """A harness's map-reading stage inside its own run (P24 A6, B1; R10: the method parses the map itself): the parse
    of this map by this step (``step.reader``) from the parse cache. A hit (the same map sha256, the same reader) is
    reused at no new cost: its record says ``cached`` true, with the original cost and time of the stored parse
    (``cost_usd_reported``, ``made_utc``). A miss is refused in one line and never calls a model: a new parse is the
    paid preparation step (``./mapnav parse-map``, the owner's yes on an estimate, O5)."""
    found = parse_map(map_path, allow_model_calls=False, step=step, cache=cache)
    cost = found.provenance.get("cost_usd_reported")
    return MapReading(found, {"reader": step.reader, "parse_sha256": found.topology_sha256,
                              "cost_usd": None if cost is None else float(cost), "time_s": _made_s(found.provenance),
                              "cached": True})


def no_reading() -> MapReading:
    """The map-reading stage of a run that reads no parse: reader "none", nothing read, nothing spent."""
    return MapReading(None, {"reader": NO_READER, "parse_sha256": None, "cost_usd": 0.0, "time_s": 0.0, "cached": False})


def seed(parse_record: str | Path, topology: str | Path, map_path: str | Path, *, seeded_from: str,
         step: ParseStep = PARSE_STEP, cache: str | Path | None = None) -> MapParse:
    """Enter a parse made by this step into the cache from its parse record, after checking the record against the
    files (the map's and the parse's sha256) and against the step (prompt as sent, schema, model, effort, every call
    ok). ``seeded_from`` names the record in the entry (a repository path, never a machine path). An entry already
    there must be the same, byte for byte."""
    record_path, topology, map_path = Path(parse_record), Path(topology), Path(map_path)
    record = _read_json(record_path, "the parse record")
    if not isinstance(record, dict) or record.get("format") != PARSE_RECORD_FORMAT:
        raise Refused(f"{record_path} is not a {PARSE_RECORD_FORMAT} parse record")
    calls = record.get("calls") or []
    checks = {"map_image_sha256": (record.get("map_image_sha256"), sha256_of(map_path)),
              "topology_sha256": (record.get("topology_sha256"), sha256_of(topology)),
              "rendered_sha256": (record.get("rendered_sha256"), step.prompt_sha256),
              "schema_sha256": (record.get("schema_sha256"), step.schema_sha256),
              "prompt_id": (record.get("prompt_id"), step.prompt_id),
              "model": (record.get("model"), step.model), "effort": (record.get("effort"), step.effort),
              "ok": (record.get("ok"), True)}
    wrong = [f"{name} {got!r} (expected {want!r})" for name, (got, want) in checks.items() if got != want]
    if not calls or any(not c.get("ok") or c.get("rendered_prompt_sha256") != step.prompt_sha256
                        or requested_model_ran(step.model, c.get("model_reported")) is None for c in calls):
        wrong.append("its calls (each ok, with the prompt as sent and the model reported)")
    if wrong:
        raise Refused(f"{record_path} does not record a parse of {map_path.name} into {topology.name} by "
                      f"{step.prompt_id} at {step.model} effort {step.effort}: {'; '.join(wrong)}")
    key = ParseKey.of(sha256_of(map_path), step)
    entry = {"format": ENTRY_FORMAT, "key": key.as_dict(), "key_id": key.id, "topology_sha256": sha256_of(topology),
             "provenance": {"prompt_id": step.prompt_id, "template_sha256": record.get("template_sha256"),
                            "model_reported": sorted({i for c in calls for i in reported_model_ids(c.get("model_reported"))}),
                            "made_utc": {"started": record.get("started_utc"), "ended": record.get("ended_utc")},
                            "calls": len(calls), "repair_calls": record.get("repair_calls"),
                            "tokens_in": sum(c.get("tokens_in") or 0 for c in calls),
                            "tokens_out": sum(c.get("tokens_out") or 0 for c in calls),
                            "cost_usd_reported": round(sum(c.get("cost_usd_reported") or 0.0 for c in calls), 7),
                            "seeded_from": {"parse_record": seeded_from,
                                            "parse_record_sha256": sha256_of(record_path)}}}
    folder = Path(CACHE if cache is None else cache) / key.id
    body = (json.dumps(entry, indent=2) + "\n").encode("utf-8")
    if folder.exists():
        same = ((folder / ENTRY).is_file() and (folder / ENTRY).read_bytes() == body
                and (folder / TOPOLOGY).is_file() and (folder / TOPOLOGY).read_bytes() == topology.read_bytes())
        if not same:
            raise Refused(f"the parse cache already holds another entry for this key: {folder}")
    else:
        atomic_bytes(folder / TOPOLOGY, topology.read_bytes())
        atomic_bytes(folder / ENTRY, body)
    found = lookup(map_path, step=step, cache=cache)
    if found is None:
        raise Refused(f"the parse cache entry {folder} was written but is not found by its key")
    return found


# -- the step in the tree: its prompt, its reply check and a new cache entry -------------------------------------------

def _template(path: Path) -> tuple[tuple[str, ...], dict[str, str], str]:
    """(required slots, optional slots with their defaults, body) of a P-parse template: front matter between two
    ``---`` lines, then the body, read as the 2026-10-13 builder read it (wayfarer prompts/builder.py at commit 930d636:
    the body without its leading blank lines, ending in one newline). Only the two slot lists are read from the front
    matter, each in the one form the template uses (a flow list of names; ``name: "default"`` lines of JSON strings);
    any other form is refused, never guessed."""
    text = path.read_text(encoding="utf-8")
    end = text.find("\n---\n", 4)
    if not text.startswith("---\n") or end < 0 or "\r" in text:
        raise Refused(f"the parse template {path} has no front matter between two '---' lines (or has \\r)")
    head, body = text[4:end].splitlines(), text[end + len("\n---\n"):].lstrip("\n")
    body = body if body.endswith("\n") else body + "\n"
    required: tuple[str, ...] | None = None
    optional: dict[str, str] = {}
    in_optional = False
    for line in head:
        if line.startswith("placeholders:"):
            names = re.fullmatch(r"placeholders: \[([a-z0-9_, ]*)\]", line)
            if names is None:
                raise Refused(f"the parse template {path}: 'placeholders' is not a list of names: {line!r}")
            required = tuple(n.strip() for n in names.group(1).split(",") if n.strip())
        in_optional = line == "optional_placeholders:" or (in_optional and line.startswith("  "))
        if in_optional and line.startswith("  "):
            item = re.fullmatch(r"  ([a-z][a-z0-9_]*): (\".*\")", line)
            try:
                optional[item.group(1)] = json.loads(item.group(2))       # type: ignore[union-attr]
            except (AttributeError, ValueError):
                raise Refused(f"the parse template {path}: an optional slot is not 'name: \"default\"': "
                              f"{line!r}") from None
    if required is None:
        raise Refused(f"the parse template {path} declares no 'placeholders'")
    slots = set(SLOT.findall(body))
    if slots != set(required) | set(optional):
        raise Refused(f"the parse template {path}: its body's slots {sorted(slots)} are not the declared ones "
                      f"{sorted(set(required) | set(optional))}")
    return required, optional, body


def render_prompt(template: str | Path | None = None, schema: str | Path | None = None,
                  size_bound: str = SIZE_BOUND) -> str:
    """The parse prompt as sent: the template's slots filled in one pass (``output_schema``: the schema file's JSON as
    ``json.dumps(schema, indent=1)``; ``size_bound``; every optional slot at its default), as the 2026-10-13 parses
    were rendered (wayfarer parse/topology.py at commit 930d636). Default: the tree's ``TEMPLATE`` and
    ``PROMPT_SCHEMA``."""
    template, schema = Path(template or TEMPLATE), Path(schema or PROMPT_SCHEMA)
    required, optional, body = _template(template)
    values = dict(optional, output_schema=json.dumps(json.loads(Path(schema).read_text(encoding="utf-8")), indent=1),
                  size_bound=size_bound)
    if set(required) - set(values):
        raise Refused(f"the parse template {template} needs slots this step does not fill: "
                      f"{sorted(set(required) - set(values))}")
    return SLOT.sub(lambda m: values[m.group(1)], body)


def check_step(step: ParseStep = PARSE_STEP, *, template: str | Path | None = None,
               schema: str | Path | None = None) -> str:
    """The prompt to send for ``step``, after checking that the tree's template and schema still make the step's key:
    the rendered prompt's sha256 is ``step.prompt_sha256`` and the schema file's is ``step.schema_sha256``. Refused
    otherwise (a changed template or schema is a new step with a new key, never the old one's)."""
    template, schema = Path(template or TEMPLATE), Path(schema or PROMPT_SCHEMA)
    text = render_prompt(template, schema)
    wrong = []
    if hashlib.sha256(text.encode("utf-8")).hexdigest() != step.prompt_sha256:
        wrong.append(f"the template {Path(template).name} renders a prompt whose sha256 is not {step.prompt_sha256[:12]}...")
    if sha256_of(schema) != step.schema_sha256:
        wrong.append(f"the schema {Path(schema).name} has not the sha256 {step.schema_sha256[:12]}...")
    if wrong:
        raise Refused(f"the parse step {step.prompt_id} in the tree is not the step of its key: {'; '.join(wrong)} "
                      f"(a changed prompt is a new step: give it its own ParseStep, so the old entries keep their key)")
    return text


@dataclass(frozen=True)
class _NotStrict:
    """A candidate that is JSON to ``json.loads`` but not strict JSON (a duplicate key, NaN or an infinity): never
    kept, its reason given in its place (a duplicate key would otherwise keep its last value, so a non-null extra key
    followed by a null one would pass as a dropped null)."""
    reason: str


def _strict(obj: Any, text: str) -> Any:
    """``obj`` (an object ``json`` read from ``text``) when ``text`` is also strict JSON, else ``_NotStrict``."""
    if not isinstance(obj, dict):
        return obj
    try:
        strict_json_loads(text)
    except ContractError as exc:
        return _NotStrict(f"a JSON object in the reply is not strict JSON: {exc}")
    return obj


def _objects_in(text: str) -> list:
    """Every top-level JSON object in ``text``, in order (one that is not strict JSON as ``_NotStrict``)."""
    decoder, found, i = json.JSONDecoder(), [], text.find("{")
    while i >= 0:
        try:
            obj, end = decoder.raw_decode(text, i)
        except ValueError:
            i = text.find("{", i + 1)
            continue
        if isinstance(obj, dict):
            found.append(_strict(obj, text[i:end]))
        i = text.find("{", end)
    return found


def _fenced(text: str) -> list:
    """Every fenced block that is a JSON object, in order (one that is not strict JSON as ``_NotStrict``)."""
    out = []
    for block in FENCE.findall(text):
        try:
            obj = json.loads(block)
        except ValueError:
            continue
        if isinstance(obj, dict):
            out.append(_strict(obj, block))
    return out


def _pointer_part(key: str) -> str:
    return key.replace("~", "~0").replace("/", "~1")         # RFC 6901


def null_extra_keys(obj: Any, prompt_schema: Any, stored_schema: Any, pointer: str = "") -> list[str]:
    """The JSON pointers of the null extra keys of ``obj`` that the reply check drops (``NULL_EXTRA_RULE``): walking
    the reply down both schemas together (an object's ``properties`` that BOTH schemas name, an array's ``items``
    when both give one), at every object the prompt's schema leaves open (``additionalProperties`` absent or true)
    and the stored schema closes (``additionalProperties`` false), each key that neither schema's ``properties``
    names and whose value is None. Nothing else: a null under a key either schema names (``other``, ``directed``) is
    left for the schemas to judge, a non-null extra key is left to be refused, and below a key the prompt's schema
    does not describe (the stored schema's own ``landmark_sides``) nothing is walked, since the model was shown no
    object there. ``obj`` is not changed."""
    found: list[str] = []
    if not (isinstance(prompt_schema, dict) and isinstance(stored_schema, dict)):
        return found
    if isinstance(obj, dict):
        shown, stored = prompt_schema.get("properties") or {}, stored_schema.get("properties") or {}
        open_in_prompt = prompt_schema.get("additionalProperties", True) is True
        if open_in_prompt and stored_schema.get("additionalProperties") is False:
            found += [f"{pointer}/{_pointer_part(k)}" for k, v in obj.items()
                      if v is None and k not in shown and k not in stored]
        for k, v in obj.items():
            if k in shown and k in stored:
                found += null_extra_keys(v, shown[k], stored[k], f"{pointer}/{_pointer_part(k)}")
    elif isinstance(obj, list):
        for i, v in enumerate(obj):
            found += null_extra_keys(v, prompt_schema.get("items"), stored_schema.get("items"), f"{pointer}/{i}")
    return found


def drop_null_extras(obj: Any, schema: str | Path = PROMPT_SCHEMA,
                     stored: str | Path = STORED_SCHEMA) -> tuple[Any, list[str]]:
    """(a copy of ``obj`` without its null extra keys, their JSON pointers) by ``null_extra_keys`` over the prompt's
    schema and the stored schema; ``obj`` itself unchanged, and returned as it is when there is nothing to drop."""
    dropped = null_extra_keys(obj, json.loads(Path(schema).read_text(encoding="utf-8")),
                              json.loads(Path(stored).read_text(encoding="utf-8")))
    if not dropped:
        return obj, []
    obj = copy.deepcopy(obj)
    for pointer in dropped:
        *path, last = [_unescape(p) for p in pointer.split("/")[1:]]
        holder = obj
        for part in path:
            holder = holder[int(part)] if isinstance(holder, list) else holder[part]
        del holder[last]
    return obj, dropped


def topology_errors(obj: Any, schema: str | Path = PROMPT_SCHEMA) -> list[str]:
    """Why ``obj`` is not a parse this step keeps (empty: it is): the prompt's schema, then the references (unique node
    and edge ids, every edge's ends and every place's nodes exist, no edge from a node to itself; the 2026-10-13
    parser's ``check_topology``), then the toolkit's own topology schema (``maps.validate_topology``)."""
    validator = Draft202012Validator(json.loads(Path(schema).read_text(encoding="utf-8")))
    errors = [f"{'/'.join(str(p) for p in e.absolute_path) or '(top)'}: {e.message}"
              for e in sorted(validator.iter_errors(obj), key=lambda e: [str(p) for p in e.absolute_path])]
    if errors or not isinstance(obj, dict):
        return errors[:MAX_ERRORS]
    node_ids = [n["id"] for n in obj["nodes"]]
    edge_ids = [e["id"] for e in obj["edges"]]
    for what, ids in (("nodes", node_ids), ("edges", edge_ids)):
        twice = sorted({i for i in ids if ids.count(i) > 1})
        if twice:
            errors.append(f"{what}: duplicate ids {twice}")
    known = set(node_ids)
    for e in obj["edges"]:
        unknown = [x for x in (e["u"], e["v"]) if x not in known]
        if unknown:
            errors.append(f"edges/{e['id']}: unknown node(s) {unknown}")
        if e["u"] == e["v"]:
            errors.append(f"edges/{e['id']}: u equals v")
    for p in obj["places"]:
        unknown = [x for x in p["nodes"] if x not in known]
        if unknown:
            errors.append(f"places/{p['name']}: unknown node(s) {unknown}")
    if not errors:
        try:
            validate_topology(obj)
        except ContractError as exc:
            errors.append(f"the toolkit's topology schema: {exc}")
    return errors[:MAX_ERRORS]


def check_reply(text: str | None, schema: str | Path = PROMPT_SCHEMA) -> tuple[dict | None, list[str], list[str]]:
    """(the parse, [], the null extra keys dropped from it) when the reply holds a parse this step keeps, else (None,
    the reasons, []). Each candidate is first stripped of its null extra keys (``drop_null_extras``, owner 2026-11-08:
    the prompt's schema lets the model add a key where the stored schema does not; a null one says nothing and is
    dropped, its JSON pointer returned for the parse's provenance; a non-null one is still refused). Where the parse is
    looked for (the order of the 2026-10-13 parser's ``parse_response``): the whole text, if it is JSON, is the reply,
    kept or not (it never falls through to the searches below); otherwise the fenced blocks that are JSON objects, else
    every top-level object: the last that passes wins.

    Not exactly the 10-13 reading, by decision: a candidate is chosen by the FULL ``topology_errors`` (the prompt's
    schema, the references and the toolkit's topology schema), where ``parse_response`` chose the last candidate that
    passed the response schema alone and ran ``check_topology`` on it afterwards; and a whole text that is JSON (by
    ``json.loads``, as there) must also pass ``strict_json_loads`` (a duplicate key, NaN or an infinity is refused, with
    no fall-through), and so must a fenced or top-level candidate (one that is not is never kept). So a reply whose last
    schema-valid candidate fails the references while an earlier one passes every check is kept here (the earlier one)
    and was refused there; the candidate the 10-13 reading kept, when it passes every check here, is the one kept
    here."""
    if not isinstance(text, str) or not text.strip():
        return None, ["no reply text"], []
    stripped = text.strip().lstrip("﻿")
    try:
        whole = json.loads(stripped)
    except ValueError:
        whole = None
    else:
        try:
            whole = strict_json_loads(stripped)
        except ContractError as exc:
            return None, [f"the reply is JSON but not strict JSON: {exc}"], []
        if not isinstance(whole, dict):
            return None, ["the reply is JSON but not an object"], []
        kept, dropped = drop_null_extras(whole, schema)
        errors = topology_errors(kept, schema)
        return (None, errors, []) if errors else (kept, [], dropped)
    for candidates in (_fenced(stripped), _objects_in(stripped)):
        first_errors = None
        for obj in reversed(candidates):
            if isinstance(obj, _NotStrict):
                first_errors = first_errors or [obj.reason]
                continue
            kept, dropped = drop_null_extras(obj, schema)
            errors = topology_errors(kept, schema)
            if not errors:
                return kept, [], dropped
            first_errors = first_errors or errors
        if candidates:
            return None, [f"no JSON object in the reply is a parse ({len(candidates)} found; the last one's "
                          f"problems follow)", *first_errors], []
    return None, ["no JSON object found in the reply"], []


def topology_bytes(topology: Mapping[str, Any]) -> bytes:
    """A parse as its ``topology.json`` holds it: the 2026-10-13 parser's form (``json.dumps(..., indent=1,
    ensure_ascii=False)``, UTF-8, no final newline), which both cached parses have byte for byte."""
    return json.dumps(topology, indent=1, ensure_ascii=False).encode("utf-8")


def write_parse(map_path: str | Path, topology: Mapping[str, Any], *, provenance: Mapping[str, Any],
                step: ParseStep = PARSE_STEP, cache: str | Path | None = None) -> MapParse:
    """Enter a new parse of ``map_path`` by ``step`` into the cache: checked first (``topology_errors``: a parse that
    fails is never written), then written into a fresh folder that is renamed into place, so an entry is whole or
    absent. An entry already there for this key is never overwritten: refused, whatever it holds. ``provenance`` goes
    into the entry as it is (the parse call's: ``made_by``, its calls, tokens and reported cost; never a machine
    path, since the cache is committed)."""
    errors = topology_errors(topology, step_schema(step))
    if errors:
        raise Refused(f"the parse of {Path(map_path).name} is not written: {'; '.join(errors)}")
    key = ParseKey.of(sha256_of(map_path), step)
    root = Path(CACHE if cache is None else cache)
    folder = root / key.id
    if folder.exists():
        raise Refused(f"the parse cache already holds an entry for this key ({folder}); an entry is never "
                      f"overwritten: remove it in a commit of its own to replace it")
    raw = topology_bytes(topology)
    entry = {"format": ENTRY_FORMAT, "key": key.as_dict(), "key_id": key.id,
             "topology_sha256": hashlib.sha256(raw).hexdigest(), "provenance": dict(provenance)}
    root.mkdir(parents=True, exist_ok=True)
    pending = Path(tempfile.mkdtemp(prefix=f".pending-{key.id[:12]}-", dir=root))
    try:
        atomic_bytes(pending / TOPOLOGY, raw)
        atomic_bytes(pending / ENTRY, (json.dumps(entry, indent=2) + "\n").encode("utf-8"))
        try:
            os.rename(pending, folder)          # never replaces a folder that holds anything
        except OSError:
            raise Refused(f"the parse cache already holds an entry for this key ({folder}); an entry is never "
                          f"overwritten") from None
    finally:
        if pending.exists():
            for leftover in pending.iterdir():
                leftover.unlink()
            pending.rmdir()
    found = lookup(map_path, step=step, cache=root)
    if found is None:
        raise Refused(f"the parse cache entry {folder} was written but is not found by its key")
    return found


def write_derived(map_path: str | Path, source_key_id: str, removed_edges: Any, *, decision: str,
                  why: Mapping[str, Any], step: ParseStep = PARSE_STEP, cache: str | Path | None = None,
                  removed_nodes: Any = None, removed_lone_exits: Any = None) -> MapParse:
    """Enter a reading of ``map_path`` derived from the cached entry ``source_key_id`` (``DERIVED_RULE``) under the
    key of ``map_path`` by ``step``, on the owner's ``decision`` (its DECISIONS id); ``why`` (what the edges cross and
    the tool that found them, by its sha256: never a machine path, since the cache is committed) goes into its
    provenance as it is. The source must be an entry of that cache made by the parse call or seeded, meeting the entry
    rules, read by ``step``'s prompt, schema, model and effort (one reader): its template and reported models become
    the entry's; its calls and tokens are 0 and its cost is not reported (None: no call was made for it). A drawn
    source's derived text also leaves out the nodes ``removed_nodes`` names and the exit arrows with no way or room at
    them ``removed_lone_exits`` names (two lists, maybe empty; ``DRAWN_DERIVED_RULE``); a model's reading takes
    neither. Written as ``write_parse`` writes: checked, never over an entry already there (remove that one in a commit
    of its own)."""
    from datetime import datetime, timezone
    root = Path(CACHE if cache is None else cache)
    folder = root / source_key_id
    if not (folder / ENTRY).is_file():
        raise Refused(f"the parse cache holds no entry {source_key_id[:12]} to derive a reading from")
    entry = _read_json(folder / ENTRY, "the parse cache entry")
    prov = entry.get("provenance") or {}
    problems = ["it is itself a derived entry"] if "derived_from" in prov else entry_errors(folder)
    if problems:
        raise Refused(f"the parse cache entry {source_key_id[:12]} cannot be derived from: {'; '.join(problems)}")
    src = ParseKey(**entry["key"])
    if (src.prompt_sha256, src.schema_sha256, src.model, src.effort) != (
            step.prompt_sha256, step.schema_sha256, step.model, step.effort):
        raise Refused(f"the parse cache entry {source_key_id[:12]} was read by another step than {step.reader}")
    if not isinstance(decision, str) or not decision.strip():
        raise Refused("a derived reading names the owner's decision it is entered on")
    drawn = is_drawn_key(src)
    if any(drawn != isinstance(x, (list, tuple)) for x in (removed_nodes, removed_lone_exits)):
        raise Refused("a derived drawn text names the nodes and the arrows with no way or room at them it leaves out "
                      "(two lists, maybe empty); a derived reading of a model's parse names neither")
    made = json.loads((folder / TOPOLOGY).read_text(encoding="utf-8"))
    topology = (drawn_derived_topology(made, removed_edges, removed_nodes, removed_lone_exits) if drawn
                else derived_topology(made, removed_edges))
    now = datetime.now(timezone.utc).isoformat()
    provenance = {"prompt_id": step.prompt_id, "template_sha256": prov.get("template_sha256"),
                  "model_reported": list(prov.get("model_reported") or []), "made_utc": {"started": now, "ended": now},
                  "calls": 0, "repair_calls": 0, "tokens_in": 0, "tokens_out": 0, "cost_usd_reported": None,
                  "derived_from": {"key_id": source_key_id, "map_image_sha256": src.map_image_sha256,
                                   "topology_sha256": entry["topology_sha256"], "removed_edges": list(removed_edges),
                                   **({"removed_nodes": list(removed_nodes),
                                       "removed_lone_exits": [list(p) for p in removed_lone_exits]} if drawn else {}),
                                   "rule": DRAWN_DERIVED_RULE if drawn else DERIVED_RULE,
                                   "decision": decision, "why": dict(why)}}
    return write_parse(map_path, topology, provenance=provenance, step=step, cache=root)


def write_drawn(map_path: str | Path, topology: Mapping[str, Any], *, drawn_from: Mapping[str, Any],
                cache: str | Path | None = None) -> MapParse:
    """Enter the drawn reader's text of ``map_path`` (``DRAWN_STEP``), written by the evaluation side's writer from the
    level's record: ``drawn_from`` (``DRAWN_KEYS``: the rule ``DRAWN_RULE``, the writer and its version, the area and
    the level, the record's files by sha256, its decision) goes into its provenance with no call, no token, no
    cost and no time, so the same text is the same entry every time it is written. Refused unless ``drawn_from``
    passes ``_drawn_errors``; then written as ``write_parse`` writes (the toolkit's own schema; never over an entry
    already there)."""
    key = ParseKey.of(sha256_of(map_path), DRAWN_STEP)
    problems = _drawn_errors(dict(drawn_from), key)
    if problems:
        raise Refused(f"the drawn text of {Path(map_path).name} is not written: {'; '.join(problems)}")
    provenance = {"prompt_id": DRAWN_STEP.prompt_id, "model_reported": [], "calls": 0, "repair_calls": 0,
                  "tokens_in": 0, "tokens_out": 0, "cost_usd_reported": 0.0, "drawn_from": dict(drawn_from)}
    return write_parse(map_path, topology, provenance=provenance, step=DRAWN_STEP, cache=cache)
