"""The post-run leak scan (mapnav_runner.leak_scan): truth keys, footprint ids and true coordinates in the method's
model-facing texts are hits, recorded and printed loudly; a clean trip is clean; no truth dump, no scan."""
import io
import json

import pytest

from mapnav_runner import leak_scan

TRUTH = {"start_pose": {"x": 120.25, "y": -45.5, "yaw_deg": 90.0}, "final_pose": {"x": 10.0, "y": 0.5, "yaw_deg": 0},
         "nodes_world": {"n1": [301.12, 77.4], "n2": [0.2, 0.3]}, "ref_footprint_id": "bus_stop_fp_3",
         "ref_front_node": "n1", "goal": {"members": [{"id": "bus_stop_fp_3"}],
                                          "front_nodes_world": {"n1": [301.12, 77.4]}}}


def _trip(tmp_path, texts):
    method, trace = tmp_path / "method", tmp_path / "evaluation" / "trace"
    trace.mkdir(parents=True)
    (trace / "episode_truth.json").write_text(json.dumps(TRUTH))
    for rel, text in texts.items():
        (method / rel).parent.mkdir(parents=True, exist_ok=True)
        (method / rel).write_text(text)
    return method, trace


def test_a_clean_trip_is_clean(tmp_path):
    method, trace = _trip(tmp_path, {"calls/0001/prompt.txt": "You stand at node n1 facing 0.75 of the bus stop.",
                                     "calls/0001/request.json": json.dumps({"turn_text": "go 12.5 m then 3.25 m"})})
    result = leak_scan.scan(method, trace)
    assert result["clean"] is True and result["files_scanned"] == 2 and result["hits"] == []
    out = io.StringIO()
    leak_scan.announce(result, out)
    assert out.getvalue() == ""


def test_truth_keys_ids_and_true_coordinates_are_hits(tmp_path):
    method, trace = _trip(tmp_path, {
        "calls/0001/prompt.txt": "start at (120.27, -45.49); the ref_front_node is n1",
        "walker/calls/0002/prompt.txt": "the footprint bus_stop_fp_3 is near",
        "jev_calls/0001/request_body.json": json.dumps({"p": [301.1, 77.41]}),
        "notes.txt": "120.25 -45.5 is not a model-facing file"})
    result = leak_scan.scan(method, trace)
    assert result["clean"] is False and result["files_scanned"] == 3
    found = {(h["file"], h["what"]) for h in result["hits"]}
    assert found == {("calls/0001/prompt.txt", "true_coordinates"), ("calls/0001/prompt.txt", "truth_key"),
                     ("walker/calls/0002/prompt.txt", "truth_id"),
                     ("jev_calls/0001/request_body.json", "true_coordinates")}
    out = io.StringIO()
    leak_scan.announce(result, out)
    assert "LEAK SCAN: 4 hit(s)" in out.getvalue()


def test_the_words_of_a_picture_s_mark_are_scanned(tmp_path):
    """A mark drawn inside a camera picture is text the model reads (owner decision O55): its words, kept beside the
    picture (``mapnav_agent.pictures.mark_file``), are scanned as any model-facing text is."""
    method, trace = _trip(tmp_path, {"looks/L3/front_b000.mark.txt": "look 3: ahead\n",
                                     "looks/L3/front_b090.mark.txt": "look 3: ref_front_node at 301.12, 77.4\n"})
    result = leak_scan.scan(method, trace)
    assert result["files_scanned"] == 2 and "*.mark.txt" in result["patterns"]
    assert {h["file"] for h in result["hits"]} == {"looks/L3/front_b090.mark.txt"}
    assert {h["what"] for h in result["hits"]} == {"truth_key", "true_coordinates"}


# ----- rule 2: a true point is two numbers written as one point (18 Dec 2026, reports/W8_scores.md) -------------------
# The forms a point is written in, each with the start (120.25, -45.5) printed to 1, 2, 3 and 4 decimals.
POINT_FORMS = {"parentheses": "({x}, {y})", "list": "[{x}, {y}]", "spaces": "{x} {y}", "json": '{{"x": {x}, "y": {y}}}',
               "json_units": '{{"x_m": {x}, "y_m": {y}}}', "words": "x = {x} m, y = {y} m",
               "compass": "{x} m east and {y} m north", "table": "| {x} | {y} |"}
CHANNELS = {"static prefix and turn": "navigator/calls/0001/prompt.txt", "a call's request": "calls/0002/request.json",
            "tool results": "calls/0003/tools.json", "a mark's words": "looks/L1/front_b000.640x360.mark.txt",
            "a decision model's request": "execution/jev_calls/0c1d.request.json",
            "a harness's own copy": "stops/0001/request_0.txt"}


@pytest.mark.parametrize("channel", sorted(CHANNELS))
@pytest.mark.parametrize("form", sorted(POINT_FORMS))
@pytest.mark.parametrize("decimals", [1, 2, 3, 4])
def test_a_true_point_planted_in_any_channel_in_any_form_is_found(tmp_path, channel, form, decimals):
    """Every channel the scan reads, every form a point is written in, as text and inside a JSON string (its quotes
    escaped): the planted start is a hit."""
    point = POINT_FORMS[form].format(x=f"{120.25:.{decimals}f}", y=f"{-45.5:.{decimals}f}")
    for wrapped in (f"the robot: {point}.", json.dumps({"turn_text": f"the robot: {point}."})):
        method, trace = _trip(tmp_path / str(len(wrapped)), {CHANNELS[channel]: wrapped})
        result = leak_scan.scan(method, trace, extra=("*request*.txt",))
        assert result["coordinate_rule"] == 2 and result["files_scanned"] == 1
        assert [h["what"] for h in result["hits"]] == ["true_coordinates"], (channel, form, wrapped)


# JSON's escapes (Gemini, 18 Dec 2026): in a JSON file a newline, a carriage return or a tab between the two numbers is
# two characters (a backslash and a letter), a character outside ASCII six (a backslash, "u" and four hex digits).
ESCAPED_FORMS = {"newline": "x: {x}\ny: {y}", "carriage return": "{x}\r\n{y}", "tab": "{x},\t{y}",
                 "no-break space": "({x},\u00a0{y})", "en dash": "{x} \u2013 {y}"}


@pytest.mark.parametrize("channel", ["a call's request", "tool results", "a decision model's request"])
@pytest.mark.parametrize("form", sorted(ESCAPED_FORMS))
def test_a_true_point_behind_a_json_escape_is_found(tmp_path, channel, form):
    """Escaped once (a JSON file's string) and twice (a JSON string inside a JSON string): the planted start is a hit.
    As written, the scan saw "ny", "r" and "n", or "t" between the numbers (no words of a point), or the digits of a
    \\uXXXX escape (no point at all)."""
    point = ESCAPED_FORMS[form].format(x="120.25", y="-45.5")
    once = json.dumps({"turn_text": f"the robot: {point}."})
    twice = json.dumps({"content": json.dumps({"turn_text": f"the robot: {point}."})})
    for i, text in enumerate((once, twice)):
        assert "\\" in text and point not in text
        method, trace = _trip(tmp_path / str(i), {CHANNELS[channel]: text})
        result = leak_scan.scan(method, trace)
        assert [h["what"] for h in result["hits"]] == ["true_coordinates"], (channel, form, text)


def test_an_escaped_digit_is_read_as_its_digit(tmp_path):
    """120.25 written with escaped digits (\\u0031\\u0032\\u0030.25): a hit; read as written its number was 30.25."""
    text = '{"turn_text": "the robot: (\\u0031\\u0032\\u0030.25, -45.5)"}'
    assert json.loads(text)["turn_text"] == "the robot: (120.25, -45.5)"
    method, trace = _trip(tmp_path, {"calls/0003/tools.json": text})
    result = leak_scan.scan(method, trace)
    assert [(h["what"], h["match"]) for h in result["hits"]] == [("true_coordinates", [120.25, -45.5])]
    assert leak_scan.unescaped("a \\\\n b", rounds=1) == "a \\n b" and leak_scan.unescaped("a \\\\n b") == "a \n b"


def test_a_true_point_in_the_handoff_of_a_new_session_is_found(tmp_path):
    """A session's handoff (``rollover``) is sent with the static prefix in the next call's text: found there."""
    from mapnav_agent.gateways import GatewayTurn
    from mapnav_agent.testing.gateways import ScriptedGateway
    method, trace = _truth_only(tmp_path)
    gateway = ScriptedGateway(trip_dir=method, replies=["ok", "ok"])
    gateway.start_trip("the map", [])
    gateway.ask(GatewayTurn("go on", ()))
    gateway.rollover("so far: the robot stood at [301.12, 77.4]")
    gateway.ask(GatewayTurn("go on", ()))
    result = leak_scan.scan(method, trace)
    assert {h["file"] for h in result["hits"]} >= {"calls/0002/prompt.txt"}
    assert all(h["what"] == "true_coordinates" for h in result["hits"])


def test_two_numbers_of_two_fields_are_no_point_and_no_hit(tmp_path):
    """Rule 1 took any two consecutive decimals: two neighbouring ways' lengths in the map's text, a step's distance
    beside the distance walked, a number of a sentence beside a node's place far below: each matched a true point by
    chance (stage 4 round 1: 96 hits in 70 records, all of these kinds). Rule 2 takes only a point written as one."""
    method, trace = _trip(tmp_path, {
        "calls/0002/prompt.txt": json.dumps({"edges": [{"from": "a1", "length": {"value": 120.26}, "to": "a2"},
                                                       {"from": "a2", "length": {"value": -45.49}, "to": "a3"}]}),
        "calls/0003/prompt.txt": json.dumps({"results": [{"walk": 301.1, "walked_m": 77.41}], "walked_total_m": 77.41}),
        "calls/0004/prompt.txt": "turned 120.25 degrees, then walked on for -45.5 metres",
        "calls/0005/prompt.txt": "seen 301.12 " + "x" * 30 + " 77.4",
        "calls/0006/request.json": json.dumps({"content": json.dumps(     # written out, two fields stay two fields
            {"edges": [{"length": {"value": 120.26}}, {"length": {"value": -45.49}}], "note": "walk 301.1\nwalked 77.41"})})})
    result = leak_scan.scan(method, trace)
    assert result["coordinate_rule"] == 2
    assert result["clean"] is True and result["hits"] == [] and result["files_scanned"] == 5


def test_the_model_s_own_words_are_scanned_apart_and_make_no_hit(tmp_path):
    """A reply and a tool call's arguments are the model's own words: scanned and reported apart (``model_words``),
    never a hit; a hit of our side whose point the model also wrote says so (``in_model_words``)."""
    rows = [{"kind": "tool_call", "seq": 4, "data": {"tool": "go", "args": {"to": [301.12, 77.4]}}},
            {"kind": "tool_result", "seq": 5, "data": {"tool": "go"}}]
    method, trace = _trip(tmp_path, {"calls/0001/reply.txt": "I think I am at (120.25, -45.5).",
                                     "events.jsonl": "".join(json.dumps(r) + "\n" for r in rows)})
    result = leak_scan.scan(method, trace)
    assert result["clean"] is True and result["hits"] == []
    words = result["model_words"]
    assert words["files"] == 1 and words["tool_calls"] == 1 and words["hits_total"] == 2
    assert {h["file"] for h in words["hits"]} == {"calls/0001/reply.txt", "events.jsonl#4"}
    (method / "calls" / "0002").mkdir(parents=True)
    (method / "calls" / "0002" / "prompt.txt").write_text('{"went_to": [301.12, 77.4]}')
    again = leak_scan.scan(method, trace)
    assert again["clean"] is False and again["hits"][0]["in_model_words"] is True


def test_a_tool_call_whose_arguments_hold_u2028_is_read_whole_and_a_line_that_does_not_parse_is_counted(tmp_path,
                                                                                                         capsys):
    """A writer keeps a model's text as it came (``json.dumps(row, ensure_ascii=False)``), so U+2028 stands raw in a
    tool call's arguments; ``splitlines`` cut that row in two, neither half parsed, and the call and the point it
    holds were never read (W6, 18 Dec). Rows are split at "\n" only; a line that does not parse is counted, named
    and printed, never skipped unsaid."""
    rows = [{"kind": "tool_call", "seq": 4, "data": {"tool": "go", "args": {"note": "there\u2028now", "to": [301.12, 77.4]}}},
            {"kind": "tool_result", "seq": 5, "data": {"tool": "go"}}]
    log = "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    assert "\u2028" in log and len(log.splitlines()) == 3          # the control: splitlines cuts the call's row
    method, trace = _trip(tmp_path, {"calls/0002/prompt.txt": '{"went_to": [301.12, 77.4]}'})
    (method / "events.jsonl").write_text(log + '{"kind": "tool_call", "seq": 6, "da\n', encoding="utf-8")
    result = leak_scan.scan(method, trace)
    words = result["model_words"]
    assert words["tool_calls"] == 1 and {h["file"] for h in words["hits"]} == {"events.jsonl#4"}
    assert result["hits"][0]["in_model_words"] is True
    assert (words["unparsed_lines"], words["unparsed"]) == (1, ["events.jsonl:3"])
    leak_scan.announce(result)
    assert "1 line(s) of the event logs do not parse as JSON" in capsys.readouterr().err


def test_a_record_with_a_broken_line_and_a_true_point_in_a_sent_text_is_still_a_hit(tmp_path):
    """A line of an event log that does not parse cannot hide a leak (the coordinator, 18 Dec): hits are read in the
    texts sent to the model, read whole; the event log holds the model's own words, which never make or remove a hit.
    Here the broken line is the very row where the model wrote the point too: the tag (``in_model_words``) is lost,
    the hit is not, and the record is not clean; the broken line is counted, not taken for an incomplete scan."""
    method, trace = _trip(tmp_path, {"calls/0002/prompt.txt": "you stand at (120.26, -45.51) now"})
    broken = '{"kind": "tool_call", "seq": 3, "data": {"tool": "go", "args": {"to": [120.26, -45.51]}'
    (method / "events.jsonl").write_text('{"kind": "tool_result", "seq": 2, "data": {}}\n' + broken + "\n",
                                         encoding="utf-8")
    result = leak_scan.scan(method, trace)
    assert result["hits_total"] == 1 and result["clean"] is False
    hit = result["hits"][0]
    assert (hit["file"], hit["what"]) == ("calls/0002/prompt.txt", "true_coordinates") and "in_model_words" not in hit
    words = result["model_words"]
    assert (words["tool_calls"], words["hits_total"], words["unparsed_lines"]) == (0, 0, 1)
    assert result["incomplete"] is None


def test_no_truth_dump_no_scan(tmp_path):
    result = leak_scan.scan(tmp_path / "method", tmp_path / "evaluation" / "trace")
    assert result["clean"] is None and "no truth dump" in result["skipped"] and result["skip"] == "no_truth"


# ----- files written by the real writers (the scan must match the names they choose) ------------------------------
LEAKY_STATE = {"note": "robot at 120.26, -45.51", "goal": "bus_stop_fp_3", "ref_front_node": "n1"}


def _truth_only(tmp_path):
    method, trace = _trip(tmp_path, {})
    method.mkdir(parents=True, exist_ok=True)
    return method, trace


def test_the_blocked_checks_own_request_files_are_scanned(tmp_path):
    """BlockedCheck writes <call_id>.request.json (a uuid name): a planted coordinate, footprint id and truth key in
    its state are found."""
    from mapnav_toolkit.blocked_check import BlockedCheck
    method, trace = _truth_only(tmp_path)
    reply = {"model": "jev-1.13", "usage": {"input_tokens": 1, "output_tokens": 1},
             "answers": {"action": {"type": "choice", "choice": "continue", "confidence": 0.9,
                                    "probabilities": {"continue": 0.9, "blocked": 0.1}}}}
    check = BlockedCheck("jev-1.13", transport=lambda body: reply, record_dir=method / "execution" / "jev_calls")
    check.check(LEAKY_STATE, {"continue": "go", "blocked": "stop"})
    written = [p.name for p in (method / "execution" / "jev_calls").glob("*.request.json")]
    assert len(written) == 1 and written[0] != "request.json"
    result = leak_scan.scan(method, trace)
    assert result["files_by_pattern"]["*request*.json"] == 1 and result["clean"] is False
    assert {h["what"] for h in result["hits"]} == {"true_coordinates", "truth_id", "truth_key"}
    assert {h["file"] for h in result["hits"]} == {f"execution/jev_calls/{written[0]}"}


def test_the_pieces_a_goal_zone_was_made_of_are_scanned_too():
    """A goal made one area (clean round W2) keeps its pieces in ``goal.before``: their ids and corners are truth."""
    truth = {**TRUTH, "goal": {**TRUTH["goal"], "before": {"rule": "footprint", "members": [
        {"id": "bus_stop_fp_2", "footprint": [[[512.5, -80.25], [514.0, -80.25], [514.0, -78.0]]]}]}}}
    items = leak_scan.truth_items(truth)
    assert "bus_stop_fp_2" in items["ids"] and (512.5, -80.25) in items["coords"]
    assert leak_scan.scan_text("near 512.49, -80.26 now", items)
    assert "bus_stop_fp_2" not in leak_scan.truth_items(TRUTH)["ids"]


def test_the_merge_keeps_both_changes_of_the_clean_round_to_the_scan():
    """Two branches of the clean round changed this scan, and the merge keeps both (W6): cr/goals made the pieces a goal
    zone was made of (``goal.before``) truth, and cr/score made a true point count only when it is written as one point
    (rule 2, ``COORD_RULE``) and reads every text again with JSON's escapes written out (``unescaped``). A piece's
    corner written on two lines of a JSON string is one hit; the same two numbers as two fields of a step are none.
    Losing either change fails here."""
    truth = {**TRUTH, "goal": {**TRUTH["goal"], "before": {"rule": "footprint", "members": [
        {"id": "kiosk_fp_7", "footprint": [[[612.5, 90.25], [614.0, 90.25], [614.0, 92.0]]]}]}}}
    items = leak_scan.truth_items(truth)
    assert "kiosk_fp_7" in items["ids"] and (612.5, 90.25) in items["coords"]                 # cr/goals
    assert leak_scan.COORD_RULE == 2                                                            # cr/score
    two_lines = json.dumps({"result": "x: 612.5\ny: 90.25"})        # sent as "x: 612.5\\ny: 90.25": "ny" between
    assert "\\ny" in two_lines and not leak_scan.coordinate_pairs(two_lines)
    hits = [h for h in leak_scan.scan_text(two_lines, items) if h["what"] == "true_coordinates"]
    assert [h["true"] for h in hits] == [[612.5, 90.25]]
    two_fields = json.dumps({"walk": 612.5, "walked_m": 90.25})
    assert [h for h in leak_scan.scan_text(two_fields, items) if h["what"] == "true_coordinates"] == []


def test_a_frontier_calls_own_files_are_scanned(tmp_path):
    """The gateway writes calls/NNNN/prompt.txt, request.json and tools.json: truth in the static prefix, the turn
    or a tool result is found in each, and report.json names the patterns."""
    from mapnav_agent.gateways import GatewayTurn
    from mapnav_agent.testing.gateways import ScriptedGateway
    method, trace = _truth_only(tmp_path)
    gateway = ScriptedGateway(trip_dir=method, replies=["ok"])
    gateway.start_trip("the map; the ref_front_node is n1", [])
    gateway.ask(GatewayTurn("you are at 301.10, 77.42", (), tools=({"name": "where", "result": "bus_stop_fp_3"},)))
    result = leak_scan.scan(method, trace)
    assert result["patterns"] == list(leak_scan.MODEL_FACING) and result["not_scanned"]
    found = {(h["file"].split("/")[-1], h["what"]) for h in result["hits"]}
    assert ("prompt.txt", "truth_key") in found and ("prompt.txt", "true_coordinates") in found
    assert ("request.json", "true_coordinates") in found and ("tools.json", "truth_id") in found
    # every file with a hit, however many hits are listed: what the record's integrity.leak_hits names
    assert result["files_with_hits"] == sorted({h["file"] for h in result["hits"]}) == [
        "calls/0001/prompt.txt", "calls/0001/request.json", "calls/0001/tools.json"]
    from mapnav_eval.score import integrity_fields
    assert integrity_fields(result)["leak_scan"] == "hits"
    assert integrity_fields(result)["leak_hits"] == {"count": result["hits_total"], "files": result["files_with_hits"]}


def test_a_harness_copy_of_a_turn_is_scanned_when_its_contract_declares_it(tmp_path):
    """fw-5: the scan names no harness's files; a harness declares its own model-facing files (its contract's
    ``model_facing``), and the scan reads them beside the framework's."""
    method, trace = _trip(tmp_path, {"plan/v1_request.txt": "the footprint bus_stop_fp_3",
                                     "stops/0001/request_0.txt": "at 120.25 -45.5",
                                     "plan/v1_reply.txt": "bus_stop_fp_3"})
    assert leak_scan.scan(method, trace)["files_scanned"] == 0            # undeclared: the framework's files only
    result = leak_scan.scan(method, trace, extra=("*request*.txt",))
    assert result["patterns"] == [*leak_scan.MODEL_FACING, "*request*.txt"]
    assert result["files_scanned"] == 2 and result["files_by_pattern"]["*request*.txt"] == 2
    assert {h["file"] for h in result["hits"]} == {"plan/v1_request.txt", "stops/0001/request_0.txt"}


def test_a_contracts_model_facing_patterns_are_file_name_patterns():
    from mapnav_agent.config import Contract
    base = dict(package="p", summary="s", settings=("U",), roles=(), budgets_class=dict)
    assert Contract(**base, model_facing=("*request*.txt",)).describe()["model_facing"] == ["*request*.txt"]
    assert "model_facing" not in Contract(**base).describe()
    with pytest.raises(ValueError, match="model_facing is a tuple of file-name patterns, not 'x.txt'"):
        Contract(**base, model_facing="x.txt")
    with pytest.raises(ValueError, match="model_facing is a tuple of file-name patterns"):
        Contract(**base, model_facing=("plan/x.txt",))


def test_an_unreadable_model_facing_file_is_never_clean(tmp_path):
    method, trace = _trip(tmp_path, {"calls/0001/prompt.txt": "nothing here"})
    (method / "calls" / "0002").mkdir(parents=True)
    (method / "calls" / "0002" / "prompt.txt").symlink_to(tmp_path / "missing")       # matched, cannot be read
    result = leak_scan.scan(method, trace)
    assert result["clean"] is None and result["unreadable"] == [{"file": "calls/0002/prompt.txt",
                                                                 "error": "FileNotFoundError"}]


def test_a_trip_without_records_is_named_so_and_a_comparison_may_take_it(tmp_path):
    """No records folder (the method wrote nothing, so nothing went through the gateways): skipped as no_records,
    which the record's integrity keeps and a comparison accepts; a scan without a truth dump is incomplete."""
    from mapnav_eval.score import integrity_fields, integrity_refusal
    method, trace = _trip(tmp_path, {})
    assert not method.exists()
    result = leak_scan.scan(method, trace)
    assert result["skip"] == "no_records" and result["clean"] is None
    integrity = integrity_fields(result)
    assert integrity == {"leak_scan": "no_records", "leak_hits": None, "pictures": None, "channel_reads": None}
    assert integrity_refusal({"integrity": integrity}) is None
    no_truth = integrity_fields(leak_scan.scan(method, tmp_path / "nowhere"))
    assert no_truth["leak_scan"] == "incomplete" and integrity_refusal({"integrity": no_truth})


def test_model_calls_the_records_do_not_hold_make_the_scan_incomplete(tmp_path):
    """result.json usage reports 2 model calls: an empty records folder (0 files scanned) or none at all is an
    incomplete scan naming both numbers, which a comparison refuses; usage of 0 calls (or unknown) changes nothing."""
    from mapnav_eval.score import integrity_fields, integrity_refusal
    method, trace = _trip(tmp_path, {})
    method.mkdir()
    empty = leak_scan.scan(method, trace, reported_calls=2)
    assert empty["files_scanned"] == 0 and empty["call_records"] == 0 and empty["clean"] is None
    assert empty["incomplete"] == ("result.json usage reports 2 model call(s) but the records hold 0 call record(s): "
                                   "the calls not recorded were never scanned")
    integrity = integrity_fields(empty)
    assert integrity["leak_scan"] == "incomplete" and "incomplete" in integrity_refusal({"integrity": integrity})
    for calls in (0, None):
        assert integrity_fields(leak_scan.scan(method, trace, reported_calls=calls))["leak_scan"] == "clean"
    method.rmdir()                                          # no records folder at all
    gone = leak_scan.scan(method, trace, reported_calls=2)
    assert gone["skip"] == "no_records" and "reports 2 model call(s)" in gone["incomplete"]
    assert integrity_fields(gone)["leak_scan"] == "incomplete"
    for calls in (0, None):
        assert integrity_fields(leak_scan.scan(method, trace, reported_calls=calls))["leak_scan"] == "no_records"


def test_call_records_are_frontier_call_folders_and_decision_request_bodies(tmp_path):
    """Two frontier calls (each folder once, whatever it holds), one blocked-check request body: 3 call records; a
    harness's copy of a turn is not one. Usage of 3 is complete, 4 is not; a hit stays a hit either way."""
    method, trace = _trip(tmp_path, {"calls/0001/prompt.txt": "a", "calls/0001/request.json": "{}",
                                     "calls/0001/tools.json": "{}", "walker/calls/0002/prompt.txt": "b",
                                     "execution/jev_calls/ab12.request.json": "{}",
                                     "plan/v1_request.txt": "a copy of a turn"})
    assert leak_scan.scan(method, trace, reported_calls=3)["call_records"] == 3
    assert leak_scan.scan(method, trace, reported_calls=3)["clean"] is True
    short = leak_scan.scan(method, trace, reported_calls=4)
    assert short["clean"] is None and "reports 4 model call(s) but the records hold 3" in short["incomplete"]
    (method / "plan" / "v1_request.txt").write_text("the footprint bus_stop_fp_3")
    from mapnav_eval.score import integrity_fields
    assert integrity_fields(leak_scan.scan(method, trace, reported_calls=4,
                                           extra=("*request*.txt",)))["leak_scan"] == "hits"


def _truth_with_reads(tmp_path, reads):
    trace = tmp_path / "trace"
    trace.mkdir(parents=True, exist_ok=True)
    (trace / leak_scan.TRUTH_FILE).write_text(json.dumps({"goal": {}, **({"channel_reads": reads} if reads else {})}))
    return trace


def _read(t, reader, *channels):
    return {"t": t, "event": "channel_read", "privilege": reader,
            "channels": [{"channel": c, "privilege": p, "frame_index": None, "sha256": "0" * 64} for c, p in channels]}


def test_the_channels_the_simulator_served_are_counted_by_privilege_from_the_truth_dump(tmp_path):
    """fw-16: the audit reads the eval-side truth dump (never the method-visible sim_log); an oracle channel read
    outside a labelled oracle row, or any eval read, is a hit; method reads are clean."""
    trace = _truth_with_reads(tmp_path, [_read(1.0, "method", ("lidar0.ranges", "method")),
                                         _read(2.0, "oracle", ("front.semantic_segmentation", "oracle"))])
    out = leak_scan.channel_reads(trace, oracle_row=False)
    assert out["by_privilege"] == {"method": 1, "oracle": 1} and out["clean"] is False and out["hits_total"] == 1
    assert out["hits"] == [{"t": 2.0, "reader": "oracle", "channel": "front.semantic_segmentation",
                            "privilege": "oracle"}]
    assert leak_scan.channel_reads(trace, oracle_row=True)["clean"] is True
    trace = _truth_with_reads(tmp_path / "e", [_read(3.0, "oracle", ("x.y", "eval"))])
    assert leak_scan.channel_reads(trace, oracle_row=True)["clean"] is False
    assert leak_scan.channel_reads(_truth_with_reads(tmp_path / "n", []), oracle_row=False) == {
        "by_privilege": {}, "hits": [], "hits_total": 0, "clean": True}
    # a method-visible sim_log is not read: rows there change nothing
    (tmp_path / "n" / "sim_log.jsonl").write_text(json.dumps({"op": "read_channels", "privilege": "eval"}) + "\n")
    assert leak_scan.channel_reads(tmp_path / "n" / "trace", oracle_row=False)["clean"] is True
    assert leak_scan.channel_reads(tmp_path / "none", oracle_row=False)["clean"] is None


def test_a_channel_hit_is_printed_loudly_and_a_clean_audit_is_silent(tmp_path):
    import io
    stream = io.StringIO()
    leak_scan.announce_channel_reads(leak_scan.channel_reads(
        _truth_with_reads(tmp_path, [_read(2.0, "oracle", ("front.semantic_segmentation", "oracle"))]), False), stream)
    assert "CHANNEL READS: 1 read(s)" in stream.getvalue() and "front.semantic_segmentation (oracle)" in stream.getvalue()
    quiet = io.StringIO()
    leak_scan.announce_channel_reads({"clean": True, "hits": [], "hits_total": 0}, quiet)
    assert quiet.getvalue() == ""


def test_a_harness_with_model_roles_that_reports_no_call_count_gets_an_incomplete_scan(tmp_path):
    """G1. Control: a scan that expects a count, given N with N records, is complete and clean, and so is a reported 0
    with 0 records. No count (None) while one is expected: incomplete, the reason named, refused by a comparison. A
    harness with no model roles (not expected) and no count: complete, as before."""
    from mapnav_eval.score import integrity_fields, integrity_refusal
    method, trace = _trip(tmp_path, {"calls/0001/prompt.txt": "a", "calls/0002/prompt.txt": "b"})
    control = leak_scan.scan(method, trace, reported_calls=2, calls_expected=True)
    assert control["clean"] is True and control["incomplete"] is None and control["calls_expected"] is True
    assert integrity_fields(control)["leak_scan"] == "clean"
    unknown = leak_scan.scan(method, trace, reported_calls=None, calls_expected=True)
    assert unknown["clean"] is None and unknown["incomplete"] == (
        "the run's harness has model roles but result.json's usage does not report a model call count for each of "
        "them: the scan cannot know it saw every call the method made")
    integrity = integrity_fields(unknown)
    assert integrity["leak_scan"] == "incomplete" and "incomplete" in integrity_refusal({"integrity": integrity})
    model_free = leak_scan.scan(method, trace, reported_calls=None, calls_expected=False)
    assert model_free["incomplete"] is None and integrity_fields(model_free)["leak_scan"] == "clean"
    empty_method, empty_trace = _trip(tmp_path / "zero", {})
    empty_method.mkdir()
    zero = leak_scan.scan(empty_method, empty_trace, reported_calls=0, calls_expected=True)
    assert zero["incomplete"] is None and integrity_fields(zero)["leak_scan"] == "clean"
    empty_method.rmdir()                                    # no records folder: expected and unknown is incomplete too
    gone = leak_scan.scan(empty_method, empty_trace, reported_calls=None, calls_expected=True)
    assert gone["skip"] == "no_records" and "does not report a model call count" in gone["incomplete"]
    assert integrity_fields(gone)["leak_scan"] == "incomplete"
    assert integrity_fields(leak_scan.scan(empty_method, empty_trace, reported_calls=0,
                                           calls_expected=True))["leak_scan"] == "no_records"
    # a hit stays a hit whatever the count
    (method / "calls" / "0001" / "prompt.txt").write_text("the footprint bus_stop_fp_3")
    assert integrity_fields(leak_scan.scan(method, trace, reported_calls=None,
                                           calls_expected=True))["leak_scan"] == "hits"


@pytest.mark.parametrize("count", [2.5, 2.0, "2", True, False, [2]])
def test_a_call_count_that_is_not_an_integer_is_never_a_count(tmp_path, count):
    """A reported count that is not an integer (true/false included) makes any scan incomplete, the value named; never
    rounded to the records' number (2 records here: 2.0 and "2" would match if coerced)."""
    method, trace = _trip(tmp_path, {"calls/0001/prompt.txt": "a", "calls/0002/prompt.txt": "b"})
    for expected in (True, False):
        result = leak_scan.scan(method, trace, reported_calls=count, calls_expected=expected)
        assert result["clean"] is None and result["incomplete"] == (
            f"result.json's usage reports the model call count {json.dumps(count)}, which is not an integer: the scan "
            "cannot know it saw every call the method made")


def test_more_call_records_than_reported_calls_is_accepted(tmp_path):
    """The other direction is kept: a call refused before sending is counted apart (calls_not_sent,
    test_unsent_calls.py) and may leave a record, so 3 records and 2 reported calls is complete."""
    method, trace = _trip(tmp_path, {"calls/0001/prompt.txt": "a", "calls/0002/prompt.txt": "b",
                                     "calls/0003/prompt.txt": "c"})
    result = leak_scan.scan(method, trace, reported_calls=2, calls_expected=True)
    assert result["call_records"] == 3 and result["incomplete"] is None and result["clean"] is True


@pytest.mark.parametrize("result, count", [
    ({"usage_by_role": {"navigator": {"calls": 3}, "blocked_check": {"calls": 2}}}, 5),
    ({"usage_by_role": {"navigator": {"calls": 0}}}, 0),
    ({"usage": {"calls": 4, "input_tokens": 1}}, 4),                        # an old result's one totals dict
    ({"usage": {"model-a": {"calls": 1}, "model-b": {"calls": 2}}}, 3),     # an old result's totals per model
    (None, None), ([], None), ({}, None), ({"usage_by_role": {}}, None), ({"usage_by_role": None}, None),
    ({"usage_by_role": {"navigator": {"input_tokens": 3}}}, None),          # a role without calls: no count
    ({"usage_by_role": {"navigator": {"calls": 3}, "blocked_check": {}}}, None),
    ({"usage_by_role": {"navigator": {"calls": 2.5}}}, 2.5),                # never rounded (usage_cost gives 2)
    ({"usage_by_role": {"navigator": {"calls": 3}, "blocked_check": {"calls": "1"}}}, "1"),
    ({"usage_by_role": {"navigator": {"calls": True}}}, True),
    ({"usage_by_role": {"navigator": {"calls": -3}}}, -3),                  # negative: not a count, never summed
    ({"usage_by_role": {"navigator": {"calls": 5}, "blocked_check": {"calls": -5}}}, -5),
])
def test_the_reported_call_count_is_read_as_written(result, count):
    got = leak_scan.reported_call_count(result)
    assert got == count and type(got) is type(count)


@pytest.mark.parametrize("reported", [-3, -1])
def test_a_negative_call_count_is_never_a_count(tmp_path, reported):
    """Control: 0 reported with no records is complete. A negative count (which is <= any number of records) makes the
    scan incomplete, the value named, expected or not; 5 and -5 over two roles is read as -5, never summed to 0."""
    method, trace = _trip(tmp_path, {})
    method.mkdir()
    assert leak_scan.scan(method, trace, reported_calls=0, calls_expected=True)["incomplete"] is None
    for expected in (True, False):
        result = leak_scan.scan(method, trace, reported_calls=reported, calls_expected=expected)
        assert result["clean"] is None and result["incomplete"] == (
            f"result.json's usage reports the model call count {reported}, which is negative: not a count, so the "
            "scan cannot know it saw every call the method made")
    two = leak_scan.reported_call_count({"usage_by_role": {"navigator": {"calls": 5}, "blocked_check": {"calls": -5}}})
    assert "negative" in leak_scan.scan(method, trace, reported_calls=two, calls_expected=True)["incomplete"]


def test_every_role_of_the_contract_must_report_its_calls():
    """Control: both contract roles reported (0 each, or 3 and 2) give their sum. A role of the contract left out of
    usage_by_role, or reported only under a name the contract does not have, gives no count (its calls would go
    unchecked), whether under ``usage_by_role`` or the old key ``usage`` (``usage_by_role`` null beside it too); a role
    beyond the contract is counted too; one totals dict for all roles counts them all, under either key, but a
    top-level ``calls`` beside a role's totals is neither shape. Without roles (the rescan) an old by-model ``usage``
    is read as before."""
    roles = ["navigator", "blocked_check"]
    count = leak_scan.reported_call_count
    assert count({"usage_by_role": {"navigator": {"calls": 0}, "blocked_check": {"calls": 0}}}, roles) == 0
    assert count({"usage_by_role": {"navigator": {"calls": 3}, "blocked_check": {"calls": 2}}}, roles) == 5
    assert count({"usage_by_role": {"navigator": {"calls": 0}}}, roles) is None
    assert count({"usage_by_role": {"navigator": {"calls": 0}, "blocked_check": None}}, roles) is None
    assert count({"usage_by_role": {"other": {"calls": 0}}}, roles) is None
    assert count({"usage_by_role": {"navigator": {"calls": 1}, "blocked_check": {"calls": 1},
                                    "extra": {"calls": 4}}}, roles) == 6
    assert count({"usage_by_role": {"calls": 2}}, roles) == 2
    assert count({"usage": {"calls": 2, "input_tokens": 1}}, roles) == 2
    assert count({"usage": {"navigator": {"calls": 3}, "blocked_check": {"calls": 2}}}, roles) == 5
    assert count({"usage_by_role": None, "usage": {"navigator": {"calls": 3}, "blocked_check": {"calls": 2}}},
                 roles) == 5
    assert count({"usage": {"navigator": {"calls": 1}}}, roles) is None
    assert count({"usage_by_role": None, "usage": {"navigator": {"calls": 1}}}, roles) is None
    assert count({"usage": {"navigator": {"calls": 1}, "blocked_check": {}}}, roles) is None
    assert count({"usage": {"navigator": {"calls": 1}, "blocked_check": {"calls": None}}}, roles) is None
    assert count({"usage": {"model-a": {"calls": 1}}}, roles) is None
    assert count({"usage_by_role": {"calls": 1, "navigator": {"calls": 1}, "blocked_check": {"calls": 7}}},
                 roles) is None
    assert count({"usage": {"model-a": {"calls": 1}}}) == 1


def _rescan(tmp_path, result, report, capsys):
    """``python -m mapnav_runner.leak_scan RUN_DIR`` (``main``) on a run folder with 2 call records."""
    method, _ = _trip(tmp_path, {"calls/0001/prompt.txt": "a", "calls/0002/prompt.txt": "b"})
    if result is not None:
        (method / "result.json").write_text(json.dumps(result))
    if report is not None:
        (tmp_path / "report.json").write_text(json.dumps(report))
    capsys.readouterr()
    assert leak_scan.main([str(tmp_path)]) == 0
    return json.loads(capsys.readouterr().out)


def test_the_rescan_command_reads_the_count_as_written_and_expects_one_as_the_report_did(tmp_path, capsys):
    """Control: 2 calls reported, 2 records, complete. 2.4 calls is incomplete (never rounded to 2); no count is
    incomplete when the report's scan expected one, complete when it did not or when the report predates the field
    (an old record is read as it was scanned)."""
    expected = {"leak_scan": {"calls_expected": True}}
    two = {"usage_by_role": {"navigator": {"calls": 2}}}
    assert _rescan(tmp_path / "a", two, expected, capsys)["incomplete"] is None
    assert "2.4, which is not an integer" in _rescan(tmp_path / "b", {"usage_by_role": {"navigator": {"calls": 2.4}}},
                                                     expected, capsys)["incomplete"]
    assert "does not report a model call count" in _rescan(tmp_path / "c", {}, expected, capsys)["incomplete"]
    for report in ({"leak_scan": {"calls_expected": False}}, {"leak_scan": {}}, None):
        got = _rescan(tmp_path / f"d{len(str(report))}", {}, report, capsys)
        assert got["incomplete"] is None and got["calls_expected"] is False and got["clean"] is True
    # an old record's usage (no usage_by_role) is read as it is today, with no roles: one totals dict, or totals per
    # model or role, one role among them or several, each counted
    for n, usage in enumerate(({"calls": 2, "input_tokens": 1}, {"model-a": {"calls": 1}, "model-b": {"calls": 1}},
                               {"navigator": {"calls": 2}})):
        got = _rescan(tmp_path / f"old{n}", {"usage": usage}, expected, capsys)
        assert got["calls_reported"] == 2 and got["incomplete"] is None and got["clean"] is True, usage
