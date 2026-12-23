"""The post-run leak scan (evaluation side): after a trip, the texts the method sent its models are searched for what
only the evaluation side knows, taken from the run's truth dump (``episode_truth.json``, written after the method ended):

- truth keys: the names of the truth dump's own fields (``ref_front_node``, ``front_nodes_world``, ...) and the
  goal's footprint ids, which no method input holds;
- true coordinates: the world positions of the start, the end, the topology nodes and the goal's front nodes and
  members (and the pieces a goal zone was made of, ``goal.before``), as two numbers written as one point
  (``coordinate_pairs``: two consecutive decimals with nothing between them but at most PAIR_GAP_MAX characters of
  spaces, punctuation and the words of a point, ``AXIS_WORDS``: "(x, y)", "[x, y]", {"x": x, "y": y},
  "x = x m, y = y m"), each within COORD_TOL_M of a true (x, y). Rule 2
  (``COORD_RULE``, report.json ``coordinate_rule``). Rule 1, up to 18 Dec 2026, took any two consecutive decimals,
  however far apart and whatever stood between them: on the 1,601 records of stage 4's round 1 it made 96 hits in 70
  records, every one two numbers of two different fields (the lengths of two neighbouring ways of the map's text, a
  step's distance and the distance walked in all), which the same scan finds as often against true points moved
  elsewhere in the area; rule 2 finds none of them, and every point planted in a channel the scan reads
  (``test_leak_scan.py``).

Every text is searched twice: as written, and with JSON's escapes written out (``unescaped``: ``\\n``, ``\\r``, ``\\t``,
``\\b``, ``\\f``, ``\\"``, ``\\\\``, ``\\/`` and ``\\uXXXX``, again until nothing changes, so a JSON string inside a JSON
string is read too); a hit of either counts. A request body or a tool result is JSON, whose strings hold a newline or
a tab as two characters and a character outside ASCII as six: without this, "x: 1.8" and "y: 0.8" on two lines of a
JSON string had "ny" between them, no word of a point, and a point behind a no-break space or an escaped digit had
digits between its numbers (Gemini, 18 Dec 2026).

What is scanned (``MODEL_FACING``, the framework's own model-facing files, under the method's records folder at any
depth, plus the patterns a harness declares in its contract, ``model_facing``: the scan names no harness's files;
report.json names the patterns and counts the files each matched):
- ``prompt.txt``: a frontier call's whole text as sent (the gateway's ``calls/NNNN/``: static prefix, handoff, turn);
- ``*request*.json``: every request a model receives as a JSON body: a frontier call's ``request.json``, the
  blocked check's ``<call_id>.request.json`` (``mapnav_toolkit.blocked_check``), a decision model's request body;
- ``tools.json``: the tool results a frontier call's turn carried (``mapnav_agent.gateways.base.TOOLS_FILE``);
- ``*.mark.txt``: the words of a mark drawn inside a camera picture, which the model reads in the picture
  (``mapnav_agent.pictures.marked_jpeg``, owner decision O55);
- a harness's own: e.g. its copy of a turn it sent, ``*request*.txt``, declared in its contract.
Pictures are not scanned (no text; a mark's words are, above). The model's own words (``MODEL_WORDS``: each call's
``reply.txt``, and the arguments of every ``tool_call`` row of an event log) are not what it was given: they are
scanned apart (``model_words``) and never make a hit; a hit whose two numbers the model also wrote as a point says so
(``in_model_words``), e.g. a point of the model's own that a tool's result repeats.

The scan also checks that it saw every call the method says it made: ``reported_calls`` (the model calls result.json's
usage reports, ``scoring.usage_cost``) against the call records it found (``call_records``: each frontier call's
folder ``calls/NNNN/`` holding a model-facing file, plus each ``*request*.json`` outside such a folder, a decision
model's request body). When the usage reports more calls than that, 0 records or no records folder included, the
scan is incomplete (``incomplete`` names both numbers): a method that records its calls elsewhere, or not at all,
never passes as clean. A harness's own copy of a turn (``*request*.txt``) is not a call record (it copies a call).
The count is read as written (``reported_call_count``: every role's ``calls`` an integer, never rounded). A scan that
expects a count (``calls_expected``: the run's harness has model roles and the method wrote its result.json,
``post_checks``) is incomplete when the usage reports none, and any scan is incomplete when the count reported is not
an integer: an unknown count is never taken as "every call was seen". A harness with no model roles (oracle_route,
random_walk) is expected to report none. More call records than reported calls is accepted: a call refused before
anything was sent is counted apart (``calls_not_sent``) and may leave a record (``test_unsent_calls.py``).

The scan is the second line: the sandbox (``mapnav_runner.sandbox``, fw-5) keeps truth out of the method's reach
first. A hit is recorded in report.json (``leak_scan``), in the episode record (``integrity``: ``leak_scan`` "hits" and
``leak_hits`` {count, files}, ``mapnav_eval.score.integrity_fields``) and printed loudly; it does not fail the run (C8),
but no comparison pairs or summarizes a comparison record with hits (``mapnav_eval.score.pairing.integrity_refusal``),
nor one whose scan was incomplete."""
from __future__ import annotations

import fnmatch
import json
import os
from pathlib import Path
import re
import sys
from typing import Iterable, List, Optional, Tuple

from mapnav_agent.pictures import MARK_SUFFIX
from mapnav_eval.jsonl import jsonl_lines

TRUTH_FILE = "episode_truth.json"
# Every model-facing text file a method's records hold, by name pattern (under the records folder, at any depth).
MODEL_FACING = ("prompt.txt", "*request*.json", "tools.json", f"*{MARK_SUFFIX}")
NOT_SCANNED = ("pictures (no text; their marks' words are scanned); the model's own words (replies, tool-call "
               "arguments) are scanned apart, under model_words, and never make a hit")
COORD_TOL_M = 0.05
COORD_RULE = 2               # 1: any two consecutive decimals (to 18 Dec 2026); 2: two decimals written as one point
PAIR_GAP_MAX = 24            # characters between the two numbers of a point, at most
AXIS_WORDS = frozenset(("x", "y", "z", "m", "and", "east", "north", "world", "pos"))    # the words a point may hold
MODEL_WORDS = ("reply.txt",)     # the model's own words, by file name; and the arguments of an event log's tool calls
EVENT_LOG = "events.jsonl"
MIN_COORD_ABS = 1.0          # numbers this small are everywhere (probabilities, offsets): not compared
MAX_HITS = 50
CALLS_FOLDER = "calls"       # a frontier call's records: <trip>/calls/NNNN/ (mapnav_agent.gateways.base.CALLS_DIR)
# Field names of the truth dump that no method input holds (the scorer's and the episode row's truth-only fields).
TRUTH_KEYS = ("ref_front_node", "ref_footprint_id", "ref_length_m", "ref_length_to_goal_node_m", "front_nodes_world",
              "front_nodes_source", "d_footprint_final_m", "d_goal_node_final_m", "nodes_world", "episode_truth",
              "start_pose_world", "true_start_node")
NUMBER = re.compile(r"-?\d+\.\d+")
WORD = re.compile(r"[A-Za-z]+")
JSON_ESCAPE = re.compile(r'\\(u[0-9a-fA-F]{4}|["\\/bfnrt])')
JSON_ESCAPED = {"n": "\n", "r": "\r", "t": "\t", "b": "\b", "f": "\f", '"': '"', "\\": "\\", "/": "/"}
UNESCAPE_ROUNDS = 4          # a JSON string inside a JSON string inside a JSON string ...: written out this deep
MIN_ID_CHARS = 4


def _pairs(value) -> Iterable[Tuple[float, float]]:
    """Every (x, y) in a truth value: a dict with x and y, a [x, y, ...] list of numbers, nested anywhere."""
    if isinstance(value, dict):
        if isinstance(value.get("x"), (int, float)) and isinstance(value.get("y"), (int, float)):
            yield float(value["x"]), float(value["y"])
        for item in value.values():
            yield from _pairs(item)
    elif isinstance(value, (list, tuple)):
        if len(value) >= 2 and all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in value[:2]):
            yield float(value[0]), float(value[1])
        else:
            for item in value:
                yield from _pairs(item)


def truth_items(truth: dict) -> dict:
    """What the scan looks for: {"keys": [...], "ids": [...], "coords": [(x, y), ...]}."""
    goal = truth.get("goal") or {}
    before = goal.get("before") if isinstance(goal.get("before"), dict) else {}   # the goal's pieces (its zone rule)
    ids = {truth.get("ref_footprint_id")} | {m.get("id") for m in [*(goal.get("members") or []),
                                                                   *(before.get("members") or [])]
                                             if isinstance(m, dict)}
    ids = sorted(i for i in ids if isinstance(i, str) and len(i) >= MIN_ID_CHARS)
    coords = []
    for part in (truth.get("start_pose"), truth.get("final_pose"), truth.get("nodes_world"),
                 goal.get("front_nodes_world"), goal.get("members"), goal.get("position"), before.get("members")):
        coords += [c for c in _pairs(part) if max(abs(c[0]), abs(c[1])) >= MIN_COORD_ABS]
    return {"keys": list(TRUTH_KEYS), "ids": ids, "coords": sorted(set(coords))}


def unescaped(text: str, rounds: int = UNESCAPE_ROUNDS) -> str:
    """``text`` with JSON's escapes written out (``JSON_ESCAPE``: ``\\n`` a newline, ``\\u0031`` a "1", ``\\\\`` one
    backslash, ...), again until nothing changes, at most ``rounds`` times: the second round reads a JSON string that
    was itself a JSON string's content. One pass reads left to right, so an escaped backslash before an "n" is a
    backslash and an "n" until the next round."""
    def one(match):
        code = match.group(1)
        return chr(int(code[1:], 16)) if code[0] == "u" else JSON_ESCAPED[code]
    for _ in range(rounds):
        written = JSON_ESCAPE.sub(one, text)
        if written == text:
            break
        text = written
    return text


def written_as_pair(between: str) -> bool:
    """Whether the text between two consecutive decimals makes them one written point: at most PAIR_GAP_MAX
    characters, no digit, and every word in it one of ``AXIS_WORDS`` ("(1.8, 0.8)", "[1.8, 0.8]", "1.8 0.8",
    {"x": 1.8, "y": 0.8}, {"x_m": 1.8, "y_m": 0.8}, "x = 1.8 m, y = 0.8 m", "1.8 m east and 0.8 m north", and each
    of these inside a JSON string, its quotes escaped). Two numbers of two fields ({"walk": 1.8, "walked_m": 0.8}),
    of two entries of a list, or of a sentence are not one."""
    return (len(between) <= PAIR_GAP_MAX and not any(ch.isdigit() for ch in between)
            and all(word.lower() in AXIS_WORDS for word in WORD.findall(between)))


def coordinate_pairs(text: str) -> List[Tuple[float, float]]:
    """Every point a text writes (``written_as_pair``), in order: (first number, second number)."""
    numbers = list(NUMBER.finditer(text))
    return [(float(a.group()), float(b.group())) for a, b in zip(numbers, numbers[1:])
            if written_as_pair(text[a.end():b.start()])]


def scan_text(text: str, items: dict) -> List[dict]:
    """The hits of one text: those of the text with JSON's escapes written out (``unescaped``), and those of the
    text as written that the first has not (a hit is never lost to the writing out)."""
    plain = unescaped(text)
    hits = _scan_text(plain, items)
    if plain != text:
        seen = {(h["what"], json.dumps(h["match"])) for h in hits}
        hits += [h for h in _scan_text(text, items) if (h["what"], json.dumps(h["match"])) not in seen]
    return hits


def _scan_text(text: str, items: dict) -> List[dict]:
    hits = [{"what": "truth_key", "match": key} for key in items["keys"] if key in text]
    hits += [{"what": "truth_id", "match": i} for i in items["ids"] if re.search(rf"(?<![\w]){re.escape(i)}(?![\w])", text)]
    for a, b in coordinate_pairs(text):
        for x, y in items["coords"]:
            if abs(a - x) <= COORD_TOL_M and abs(b - y) <= COORD_TOL_M:
                hits.append({"what": "true_coordinates", "match": [a, b], "true": [x, y]})
                break
    return hits


def model_words(method_dir: Path, items: dict) -> dict:
    """The model's own words, scanned apart (they never make a hit): every ``MODEL_WORDS`` file under the records
    folder (a call's reply) and the arguments of every ``tool_call`` row of every event log (``EVENT_LOG``), its rows
    split at "\n" only (``mapnav_eval.jsonl.jsonl_lines``: a model's text keeps U+2028 and its kin raw, at which
    ``splitlines`` cut a row in two and neither half was read). {"files", "tool_calls", "hits_total", "hits" (at most
    MAX_HITS: {file, what, match}; a tool call's file is "<log>#<seq>"), "unreadable", "unparsed_lines" (the count of
    an event log's lines that are not blank and do not parse as JSON: never skipped unsaid) and "unparsed" (at most
    MAX_HITS: "<log>:<line number>")}."""
    hits: list = []
    unreadable: list = []
    unparsed: list = []
    files = calls = 0
    for folder, _, names in os.walk(method_dir):
        for name in sorted(names):
            path = Path(folder) / name
            rel = path.relative_to(method_dir).as_posix()
            if name not in MODEL_WORDS and name != EVENT_LOG:
                continue
            try:
                text = path.read_text(encoding="utf-8", errors="replace")
            except OSError as exc:
                unreadable.append({"file": rel, "error": type(exc).__name__})
                continue
            if name in MODEL_WORDS:
                files += 1
                hits += [{"file": rel, **hit} for hit in scan_text(text, items)]
                continue
            for number, line in enumerate(jsonl_lines(text), 1):
                if not line.strip():
                    continue
                try:
                    row = json.loads(line)
                except ValueError:
                    unparsed.append(f"{rel}:{number}")
                    continue
                if not isinstance(row, dict) or row.get("kind") != "tool_call":
                    continue
                calls += 1
                args = json.dumps((row.get("data") or {}).get("args"), sort_keys=True)
                hits += [{"file": f"{rel}#{row.get('seq')}", **hit} for hit in scan_text(args, items)]
    return {"files": files, "tool_calls": calls, "hits_total": len(hits), "hits": hits[:MAX_HITS],
            "unreadable": unreadable, "unparsed_lines": len(unparsed), "unparsed": unparsed[:MAX_HITS]}


def patterns_of(extra: Iterable[str] = ()) -> List[str]:
    """The patterns a scan reads: ``MODEL_FACING`` and a harness's own (its contract's ``model_facing``), each once."""
    return list(dict.fromkeys([*MODEL_FACING, *extra]))


def model_facing_files(method_dir: Path, patterns: Iterable[str] = MODEL_FACING) -> dict:
    """{pattern: {path}} for every pattern: every entry under the folder that is not a folder, a link that leads
    nowhere included (Path.rglob skips those; it is then reported unreadable, not silently left out)."""
    patterns = list(patterns)
    matched: dict = {pattern: set() for pattern in patterns}
    for folder, _, names in os.walk(method_dir):
        for name in names:          # os.walk lists a link that leads nowhere among the names
            for pattern in patterns:
                if fnmatch.fnmatchcase(name, pattern):
                    matched[pattern].add(Path(folder) / name)
    return matched


def call_records(method_dir: Path, files: Iterable[Path]) -> int:
    """The model calls the records hold, from the model-facing ``files`` found under ``method_dir``: each folder
    directly under a ``calls`` folder (a frontier call's ``calls/NNNN/``) holding one, plus each ``*request*.json``
    outside such a folder (a decision model's request body)."""
    folders, bodies = set(), 0
    for path in files:
        if path.parent.parent.name == CALLS_FOLDER and path.parent != method_dir:
            folders.add(path.parent)
        elif fnmatch.fnmatchcase(path.name, "*request*.json"):
            bodies += 1
    return len(folders) + bodies


def _is_count(value) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def reported_call_count(result: Optional[dict], roles: Iterable[str] = ()):
    """The model calls a result.json's usage reports, as written: the sum of every role's ``calls`` when each is a
    count, an integer of 0 or more (``usage_by_role``, or an old result's ``usage``: one totals dict or totals per role
    or model, read as ``scoring.result_usage`` reads it); None when it reports no count (no result, no usage, no role,
    a role without ``calls``, or a usage by role, ``usage_by_role`` or an old ``usage`` alike, that leaves out one of
    ``roles``, the contract's role names: that role's calls would go unchecked; one totals dict for all roles is a
    count of them all, but a top-level ``calls`` beside totals of one of ``roles`` is neither shape); else the
    first value that is not a count (2.5, "3", true, -3), which ``unrecorded_calls`` refuses. Never rounded or
    coerced: ``scoring.usage_cost`` rounds for its cost totals, which a check may not."""
    from .scoring import result_usage
    usage = result_usage(result) if isinstance(result, dict) else None
    if not isinstance(usage, dict):
        return None
    totals = [usage] if "calls" in usage else [v for v in usage.values() if isinstance(v, dict)]
    if not totals:
        return None
    roles = list(roles)
    if "calls" in usage and any(isinstance(usage.get(role), dict) for role in roles):
        return None
    if "calls" not in usage and any(not isinstance(usage.get(role), dict) for role in roles):
        return None
    values = [t.get("calls") for t in totals]
    if any(v is None for v in values):
        return None
    for value in values:
        if not _is_count(value) or value < 0:
            return value
    return sum(values)


def unrecorded_calls(reported_calls, found: int, expected: bool = False) -> Optional[str]:
    """Why the scan is incomplete, else None: the usage reports more model calls than the records hold; or the count
    reported is not an integer, or is negative; or none is reported (None) though ``expected`` (the run's harness has
    model roles: a harness with none reports no count, which is not checked). More records than reported calls is
    not refused (a call refused before sending is counted apart, ``calls_not_sent``)."""
    if reported_calls is None:
        if not expected:
            return None
        return ("the run's harness has model roles but result.json's usage does not report a model call count for "
                "each of them: the scan cannot know it saw every call the method made")
    if not _is_count(reported_calls):
        return (f"result.json's usage reports the model call count {json.dumps(reported_calls)}, which is not an "
                "integer: the scan cannot know it saw every call the method made")
    if reported_calls < 0:
        return (f"result.json's usage reports the model call count {reported_calls}, which is negative: not a count, "
                "so the scan cannot know it saw every call the method made")
    if reported_calls <= found:
        return None
    return (f"result.json usage reports {reported_calls} model call(s) but the records hold {found} call record(s): "
            "the calls not recorded were never scanned")


def scan(method_dir, truth_dir, reported_calls=None, extra: Iterable[str] = (),
         calls_expected: bool = False) -> dict:
    """The scan of one trip: {"truth": the truth file read, "patterns" (``patterns_of(extra)``: MODEL_FACING and the
    harness's own, ``extra``), "files_by_pattern",
    "not_scanned", "files_scanned", "hits": [{file, what, match}] (at most
    MAX_HITS, ``hits_total`` counts all, ``files_with_hits`` names every file with one), "calls_reported"
    (``reported_calls``: the model calls result.json's usage reports, ``reported_call_count``: an integer, None when
    none is reported, or as written when it is not a count, 2.5, "2", true, -3),
    "calls_expected" (``calls_expected``: whether a count is required, the run's harness has model roles),
    "call_records" (``call_records``), "incomplete" (``unrecorded_calls``: why, or None), "coordinate_rule"
    (``COORD_RULE``), "model_words" (``model_words``: the model's own words, scanned apart; never a hit), "clean"};
    {"skipped": why,
    "skip": "no_truth" | "no_records"} without a truth dump or a records folder (a missing records folder while the
    usage reports calls, or reports none that was expected, also names it in "incomplete")."""
    method_dir, truth_file = Path(method_dir), Path(truth_dir) / TRUTH_FILE
    if not truth_file.exists():
        return {"skipped": f"no truth dump ({truth_file})", "skip": "no_truth", "clean": None}
    if not method_dir.is_dir():
        return {"skipped": f"no method records ({method_dir})", "skip": "no_records", "clean": None,
                "calls_reported": reported_calls, "calls_expected": calls_expected, "call_records": 0,
                "incomplete": unrecorded_calls(reported_calls, 0, calls_expected)}
    items = truth_items(json.loads(truth_file.read_text(encoding="utf-8")))
    patterns = patterns_of(extra)
    matched = model_facing_files(method_dir, patterns)
    files = sorted(set().union(*matched.values()))
    hits: list = []
    unreadable: list = []
    for path in files:
        try:
            text = path.read_text(encoding="utf-8", errors="replace")
        except OSError as exc:      # named in the result, which then is not clean: an unread text is not a clean one
            unreadable.append({"file": path.relative_to(method_dir).as_posix(), "error": type(exc).__name__})
            continue
        hits += [{"file": path.relative_to(method_dir).as_posix(), **hit} for hit in scan_text(text, items)]
    found = call_records(method_dir, files)
    incomplete = unrecorded_calls(reported_calls, found, calls_expected)
    words = model_words(method_dir, items)
    said = {tuple(h["match"]) for h in words["hits"] if h["what"] == "true_coordinates"}
    for hit in hits:
        if hit["what"] == "true_coordinates" and tuple(hit["match"]) in said:
            hit["in_model_words"] = True
    return {"truth": str(truth_file), "patterns": patterns, "coordinate_rule": COORD_RULE,
            "files_by_pattern": {pattern: len(found) for pattern, found in matched.items()},
            "not_scanned": NOT_SCANNED, "files_scanned": len(files) - len(unreadable), "truth_keys": len(items["keys"]),
            "truth_ids": len(items["ids"]), "true_coordinates": len(items["coords"]), "hits_total": len(hits),
            "hits": hits[:MAX_HITS], "files_with_hits": sorted({hit["file"] for hit in hits}), "unreadable": unreadable,
            "calls_reported": reported_calls, "calls_expected": calls_expected, "call_records": found,
            "incomplete": incomplete, "model_words": words,
            "clean": None if (unreadable or incomplete) and not hits else not hits}


def channel_reads(truth_dir, oracle_row: bool) -> dict:
    """The privilege half of the scan (fw-16): every ``read_channels`` the simulator served, from the eval-side truth
    dump (``episode_truth.json`` ``channel_reads``: one row a read, ``BackendSim._read_channels``; the method never
    gets that folder), counted by privilege (``mapnav_eval.sim.sensors``). A channel above ``method`` outside a
    labelled oracle row, and any ``eval`` channel, is a hit: the server refuses both, so a hit means a channel crossed
    the socket that should not have. {"by_privilege", "hits", "hits_total", "clean"}; "clean" None without a truth
    dump."""
    truth_file = Path(truth_dir) / TRUTH_FILE
    if not truth_file.is_file():
        return {"by_privilege": {}, "hits": [], "hits_total": 0, "clean": None,
                "skipped": f"no truth dump ({truth_file})"}
    by: dict = {}
    hits = []
    for row in json.loads(truth_file.read_text(encoding="utf-8")).get("channel_reads") or ():
        for ch in row.get("channels") or ():
            level = ch.get("privilege")
            by[level] = by.get(level, 0) + 1
            if level == "eval" or (level != "method" and not oracle_row):
                hits.append({"t": row.get("t"), "reader": row.get("privilege"), "channel": ch.get("channel"),
                             "privilege": level})
    return {"by_privilege": by, "hits": hits[:MAX_HITS], "hits_total": len(hits), "clean": not hits}


def announce_channel_reads(result: dict, stream=None) -> None:
    """Print a channel-read audit's hits loudly (nothing when clean or skipped)."""
    if result.get("clean") is False:
        stream = stream or sys.stderr
        bar = "!" * 78
        print(f"{bar}\nCHANNEL READS: {result['hits_total']} read(s) of a channel above the method's privilege "
              f"outside a labelled oracle row (recorded in report.json channel_reads and the record's integrity; the "
              f"run is not failed, but no comparison will take it)", file=stream)
        for hit in result["hits"][:10]:
            print(f"  t={hit['t']}: {hit['channel']} ({hit['privilege']})", file=stream)
        print(bar, file=stream, flush=True)


def announce(result: dict, stream=None) -> None:
    """Print a scan's hits loudly (nothing for a clean or skipped scan), and the event logs' lines it could not read
    as the model's own words (``model_words``: they make no hit, but are never left out unsaid)."""
    words = result.get("model_words") if isinstance(result.get("model_words"), dict) else {}
    if words.get("unparsed_lines"):
        print(f"LEAK SCAN: {words['unparsed_lines']} line(s) of the event logs do not parse as JSON, so the model's "
              f"own words in them were not read (report.json leak_scan.model_words.unparsed): "
              f"{', '.join(words.get('unparsed') or [])}", file=stream or sys.stderr, flush=True)
    if result.get("clean") is False:
        stream = stream or sys.stderr
        bar = "!" * 78
        print(f"{bar}\nLEAK SCAN: {result['hits_total']} hit(s) of truth in the method's model-facing texts "
              f"(recorded in report.json leak_scan and the record's integrity; the run is not failed, but no "
              f"comparison will take it)", file=stream)
        for hit in result["hits"][:10]:
            print(f"  {hit['file']}: {hit['what']} {json.dumps(hit['match'])}", file=stream)
        print(bar, file=stream, flush=True)


def main(argv: Optional[list] = None) -> int:
    """python -m mapnav_runner.leak_scan RUN_DIR: scan a finished run (its method/ and evaluation/trace/), with the
    patterns its report.json's scan read (the harness's own among them) and whether it expected a call count (its
    ``calls_expected``; a report made before that field: not expected)."""
    import argparse
    parser = argparse.ArgumentParser(prog="python -m mapnav_runner.leak_scan", description=main.__doc__)
    parser.add_argument("run_dir", type=Path)
    args = parser.parse_args(argv)
    result_file = args.run_dir / "method" / "result.json"
    result = json.loads(result_file.read_text(encoding="utf-8")) if result_file.is_file() else None
    report_file = args.run_dir / "report.json"
    recorded = (json.loads(report_file.read_text(encoding="utf-8")).get("leak_scan") or {}) \
        if report_file.is_file() else {}
    result = scan(args.run_dir / "method", args.run_dir / "evaluation" / "trace", reported_call_count(result),
                  extra=recorded.get("patterns") or (), calls_expected=recorded.get("calls_expected") is True)
    announce(result)
    print(json.dumps({k: v for k, v in result.items() if k != "hits"} | {"hits": result.get("hits", [])[:10]}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
