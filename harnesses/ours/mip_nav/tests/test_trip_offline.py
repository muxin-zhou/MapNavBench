"""mip_nav's trips offline: the real MipNavTrip on the box world, MIP's runner, the real CLI of each seat on MIP's scripted endpoint, MIP's bridge
and the tools of mip/tools/map2world (tests/standin.py). No model and no simulator. What each call reads, what ran, what ended it, and that
nothing of a trip stays outside its records."""
import json
import os
from pathlib import Path
import subprocess
import sys
import time

from PIL import Image
import pytest

from mapnav_agent.pictures import mark_file
from mapnav_agent.testing.command_contract import check_arrival_event
from mapnav_toolkit.runtime import BudgetLimits, Ledger

from mip_nav.client_text import PICTURE_LINE, normalised, picture_line
from mip_nav.trip import ENDPOINT_START_WAIT_S, MipNavBudgets, WORK_ROOT

from standin import REQUEST, SEATS, START_POSE, WALL, StandInOracle, StandInRouteOracle, kinds, prompts, run, tool_rows

ARRIVE = ["step", {"actions": [{"declare_arrival": "here"}]}]
OPENING = 'Begin navigating. Call observe("world") first to see where you are.'
# A picture as a call record holds it on the Claude seat: the record's mark, then the CLI's own line naming the file it saved the picture
# to (mip_nav.client_text.PICTURE_LINE, its path put as a fixed token by ``normalised``), which the model is sent too (tests/test_wire.py)
PICTURE = "<image elided>\n\n" + picture_line()
VIEWS_TURN = "views now (look 1): ahead, right, behind, left\n\n" + "\n\n".join([PICTURE] * 4)
TOPOLOGY = 'this is the topological map of your map:\n\n{\n "schema_version": "a stand-in",\n "nodes": [\n  {"id": "n1", "name": "the $5 cafe"}\n ],\n "edges": []\n}\n'


def request_of(trip_dir, index):
    return json.loads((Path(trip_dir) / "navigator" / "calls" / f"{index:04d}" / "request.json").read_text())


@pytest.mark.parametrize("seat", ["cc", "codex", "mini"])
def test_each_seat_runs_the_whole_chain_to_the_point_controller(tmp_path, seat):
    """The same two functions on all three of MIP's seats: what reached the world, in order, with the walk refused and a declared arrival."""
    result, events, adapter = run(tmp_path, seat=seat)
    assert result["termination"] == "declared_arrival" and result["declared_arrival"] and result["seat"] == seat
    assert tool_rows(events) == ["observe", "observe", "step", "observe", "step", "step"]
    assert tool_rows(events, by="harness") == ["look", "turn", "walk", "look", "declare_arrival"]
    assert result["tool_calls"] == {"observe": 3, "step": 3} and result["walked_m"] == pytest.approx(6.0, abs=0.2)
    assert check_arrival_event(tmp_path / "trip")["data"]["evidence"] == "scripted: no model read this"


PRODUCTS = {"cc": "Claude Agent SDK", "codex": "Codex CLI", "mini": "mini-swe-agent"}


@pytest.mark.parametrize("seat", ["cc", "mini"])
def test_the_result_names_the_seat_in_the_framework_s_seat_schema(tmp_path, seat):
    """fw-4: MIP's own record of its seat (summary.json harness_inherent) bridged into mapnav.seat/1, the schema a MapGPT
    result writes too, one session a trip, with the CLI MIP pinned."""
    from mapnav_agent.seats import read
    result, _, _ = run(tmp_path, seat=seat)
    record = read(result["seats"]["navigator"])
    assert (record.seat, record.origin, record.session_policy) == (f"mip:{seat}", "mip", "per_trip")
    assert record.product == PRODUCTS[seat] and not record.tool_surface.startswith("unknown")
    if seat == "cc":                    # the Claude seat runs a CLI, pinned by MIP: its version is recorded
        assert record.client is not None and record.client["version"]


def test_the_first_call_reads_the_briefing_and_the_opening_and_each_later_one_a_result(tmp_path):
    _, events, _ = run(tmp_path)
    sent = prompts(tmp_path / "trip")
    assert sent[0].startswith("You are controlling a small robot") and sent[0].endswith(OPENING) and f'"{REQUEST}"' in sent[0]
    assert normalised(sent[1]) == VIEWS_TURN and normalised(sent[2]) == "your map:\n\n" + PICTURE + "\n\n" + TOPOLOGY
    step = json.loads(sent[3])
    assert step["ran"] == step["asked"] == 2 and step["episode_over"] is False and step["results"][0]["turn"] == -30
    assert sent[5] == "actions[0]: walk takes meters, 0 < m <= 20" and json.loads(sent[6])["episode_over"] is True
    assert len(sent) == 7       # the seventh is the reply the session ends with, MIP's way
    calls = tmp_path / "trip" / "navigator" / "calls"
    first, second = (json.loads((calls / f"{index:04d}" / "tools.json").read_text()) for index in (1, 2))
    assert [tool["name"] for tool in first["tools_offered"]] == ["observe", "step"] and first["tools_used"] == []
    assert second["tools_offered"] == first["tools_offered"]      # every call records what the session is offered
    assert [(used["tool"], used["status"]) for used in second["tools_used"]] == [("observe", "ok")]


def test_a_trip_told_a_card_sends_the_card_version_and_records_the_card(tmp_path):
    """The card version through MIP's own runner and the real CLI: the briefing the model reads names the card's kind and tells its text
    (mip/prompts/fragments/map2world_card.yaml), and trip_start and result.json record the card's id and sha256; a trip with none
    keeps the first version and records none."""
    from mapnav_toolkit.robot_card import card_path, load_card
    told = load_card(card_path("go2_harness"))
    result, events, _ = run(tmp_path, card=told)
    first = prompts(tmp_path / "trip")[0]
    assert first.startswith("You are controlling a four-legged robot in a photorealistic 3D simulation") and told.text() in first
    assert "small robot" not in first and "Its declared limits" not in first
    words = {"version": "card", "card": {"id": "go2_harness", "sha256": told.sha256, "kind": "legged"}, "show_limits": False}
    assert result["robot_words"] == words and kinds(events, "trip_start")[0]["x"]["robot_words"] == words
    plain, _, _ = run(tmp_path, name="plain")
    assert plain["robot_words"] == {"version": "small_robot", "card": None}


def test_the_client_s_line_after_each_picture_names_the_file_it_kept_of_that_very_picture(tmp_path):
    """The CLI's line (from CLI 2.1.283) after each picture a tool returns, as the call record holds it: exactly
    ``[Image: source: <path>]``, one after each picture and nowhere else; the path is the session's tool-results file, which the trip
    keeps under mip/cli_session/, and that file is the picture the model was sent, byte for byte."""
    import hashlib
    run(tmp_path)
    trip = tmp_path / "trip"
    record = (trip / "navigator" / "calls" / "0002" / "prompt.txt").read_text()
    lines = [block for block in record.split("\n\n") if block.startswith("[Image")]
    assert len(lines) == 4 and all(PICTURE_LINE.fullmatch(line) for line in lines)
    blocks = record.split("\n\n")
    assert [i for i, block in enumerate(blocks) if block in lines] == [i + 1 for i, block in enumerate(blocks) if block == "<image elided>"]
    sent = request_of(trip, 2)["sent_image_paths"]
    for line, picture in zip(lines, sent):
        path = Path(PICTURE_LINE.fullmatch(line)["path"])
        assert path.parts[-5] == "projects" and path.parts[-2] == "tool-results"
        kept = trip / "mip" / "cli_session" / path.parts[-4] / path.parts[-3] / "tool-results" / path.name
        assert hashlib.sha256(kept.read_bytes()).digest() == hashlib.sha256(Path(picture).read_bytes()).digest()
    assert PICTURE_LINE.search(prompts(trip)[0]) is None and normalised(lines[0]) == picture_line()


def test_the_words_hold_no_reply_format_and_no_budget(tmp_path):
    run(tmp_path)
    first = prompts(tmp_path / "trip")[0]
    tools = (tmp_path / "trip" / "navigator" / "calls" / "0001" / "tools.json").read_text()
    for words in ("JSON", "End every reply", "tool call", "budget", "Tool descriptions"):
        assert words not in first, words
    assert "budget" not in tools and "JSON" not in tools


def test_each_look_s_pictures_are_marked_and_on_the_call_that_reads_them(tmp_path):
    """request.json names what the picture check reads: each view's JPEG with its mark's words beside it, and the map's."""
    _, events, _ = run(tmp_path)
    trip = tmp_path / "trip"
    views = request_of(trip, 2)["sent_image_paths"]
    assert len(views) == 4 and all(Path(path).suffix == ".jpg" for path in views)
    assert [mark_file(path).read_text().strip() for path in views] == [f"look 1: {d}" for d in ("ahead", "right", "behind", "left")]
    assert [Path(path).parent.name for path in request_of(trip, 3)["sent_image_paths"]] == ["inputs"] and request_of(trip, 1)["sent_image_paths"] == []
    (start,) = [e for e in kinds(events, "model_call") if e["phase"] == "start" and e["data"]["images"] == 1]
    assert {"map_image", "map_text", "tool_result:observe"} == set(start["data"]["channels"])
    with Image.open(views[0]) as picture:
        assert max(picture.size) <= 640


def test_a_blocked_walk_halts_the_step(tmp_path):
    result, events, _ = run(tmp_path, boxes=[WALL], moves=[["step", {"actions": [{"walk": 6}, {"turn": 90}]}], ARRIVE])
    answer = json.loads(prompts(tmp_path / "trip")[1])
    assert answer["ran"] == 1 and answer["asked"] == 2 and answer["results"][0]["blocked"] is True and "turn" not in tool_rows(events, by="harness")


def test_a_wrong_step_runs_nothing_and_says_why(tmp_path):
    wrong = [([{"turn": 10}, {"walk": 500}], "actions[1]: walk takes meters, 0 < m <= 20"),
             ([{"turn": 0}], "actions[0]: turn takes degrees, 0 < |d| <= 180"),
             ([{"declare_arrival": " "}], "actions[0]: declare_arrival takes what shows you are there"),
             ([{"fly": 3}], 'actions[0]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}'),
             ([{"turn": 10, "walk": 1}], 'actions[0]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}'),
             ([], "actions: must be a non-empty list of actions"),
             ([{"turn": 10}] * 3, "actions: at most 2 actions per step")]
    _, events, _ = run(tmp_path, moves=[*(["step", {"actions": actions}] for actions, _ in wrong), ARRIVE], budgets=MipNavBudgets(max_step_actions=2))
    assert prompts(tmp_path / "trip")[1:len(wrong) + 1] == [words for _, words in wrong]
    assert tool_rows(events, by="harness") == ["declare_arrival"]
    refused = [e for e in kinds(events, "tool_result") if (e.get("x") or {}).get("by") == "model"][:len(wrong)]
    assert {(e["data"]["status"], e["data"]["code"]) for e in refused} == {("refused", "bad_target")}


def test_an_unknown_target_is_refused_in_the_tool_s_words(tmp_path):
    _, events, _ = run(tmp_path, moves=[["observe", {"target": "sky"}], ARRIVE])
    assert prompts(tmp_path / "trip")[1] == 'target: must be "world" or "map"'


def test_setting_k_marks_the_map_and_says_the_start(tmp_path):
    _, events, _ = run(tmp_path, start_pose=START_POSE, moves=[["observe", {"target": "map"}], ARRIVE])
    first = prompts(tmp_path / "trip")[0]
    assert "you start 25% of the way across the map from its left edge and 50% of the way down from its top edge, facing 90 degrees" in first
    assert "The map does not show where you are" not in first
    assert (tmp_path / "trip" / "inputs" / "map_marked.png").exists()
    assert "start_pose" in [e for e in kinds(events, "model_call") if e["phase"] == "start"][0]["data"]["channels"]
    assert events[0]["data"]["setting"] == "K"


def test_a_trip_told_its_start_whose_map_lacks_the_arrow_ends_before_any_model_call(tmp_path, monkeypatch):
    """Batch A's C4: told its start, the trip checks setting K's arrow on the map picture as written
    (``mapnav_agent.pictures.start_arrow_problem``) before any model call; a picture without it (here ``map_picture``
    drawing none) ends the trip as an error, START-ARROW-MISSING, with no model call made."""
    import mip_nav.trip as trip_mod
    real = trip_mod.map_picture
    monkeypatch.setattr(trip_mod, "map_picture",
                        lambda path, pose, folder, blank=False: real(path, None, folder, blank=blank))
    result, events, _ = run(tmp_path, start_pose=START_POSE, moves=[["observe", {"target": "map"}], ARRIVE])
    assert result["termination"] == "error" and result["calls"] == 0
    assert "START-ARROW-MISSING" in json.dumps(result["details"])
    assert not kinds(events, "model_call")


def test_a_withheld_map_is_refused_and_named_nowhere(tmp_path):
    _, events, _ = run(tmp_path, map_condition="withheld", moves=[["observe", {"target": "map"}], ARRIVE])
    sent = prompts(tmp_path / "trip")
    assert "You have no map of this place." in sent[0] and 'observe("map")' not in sent[0]
    assert sent[1] == "observe error: you have no map of this place" and not (tmp_path / "trip" / "inputs").exists()
    tools = json.loads((tmp_path / "trip" / "navigator" / "calls" / "0001" / "tools.json").read_text())["tools_offered"]
    assert 'target "map"' not in tools[0]["description"]
    (refused, _) = [e for e in kinds(events, "tool_result") if (e.get("x") or {}).get("by") == "model"]
    assert refused["data"]["code"] == "no_map"


def test_a_blank_map_is_white_at_the_map_s_size_with_the_shown_run_s_briefing_and_no_parse(tmp_path):
    run(tmp_path, map_condition="blank", moves=[["observe", {"target": "map"}], ARRIVE])
    sent = prompts(tmp_path / "trip")
    assert "The map does not show where you are." in sent[0] and normalised(sent[1]) == "your map:\n\n" + PICTURE
    with Image.open(tmp_path / "trip" / "inputs" / "map_blank.png") as picture:
        assert picture.size == (400, 300) and picture.convert("RGB").getpixel((5, 5)) == (255, 255, 255)


def test_the_oracle_level_tells_the_position_after_the_map_and_each_step_and_nothing_else_of_it(tmp_path):
    made = []

    def oracle(adapter):
        made.append(StandInOracle(adapter))
        return made[-1]

    result, events, _ = run(tmp_path, oracle=oracle, moves=[["observe", {"target": "map"}], ["observe", {"target": "world"}], ["step", {"actions": [{"turn": 10}]}], ARRIVE])
    sent = prompts(tmp_path / "trip")
    told = "you are right now 50% of the way across the map from its left edge and 25% of the way down from its top edge, facing 270 degrees clockwise from the map's up direction"
    assert "you are told where you are on it each time you observe the map and after each step" in sent[0]
    assert sent[1].endswith(told) and told not in sent[2] and sent[3].endswith(told) and told not in sent[4]
    assert result["oracle_reads"] == len(made[0].reads) == 2 and made[0].closed
    for text in sent:
        assert "n-secret" not in text and "123.25" not in text
    assert "n-secret" not in (tmp_path / "trip" / "events.jsonl").read_text()
    assert events[0]["data"]["setting"] == "oracle-pose"


def test_the_start_and_route_row_is_told_its_start_and_route_once_and_never_its_pose(tmp_path):
    """oracle-start-route (O105): both channels read once, at the start, before the first call; the briefing is setting K's with
    the told route's paragraph, and no turn tells a position (that is the oracle level's alone)."""
    made = []

    def oracle(adapter):
        made.append(StandInRouteOracle(adapter))
        return made[-1]

    result, events, _ = run(tmp_path, oracle=oracle, oracle_row="oracle-start-route",
                            moves=[["observe", {"target": "map"}], ["step", {"actions": [{"turn": 10}]}], ARRIVE])
    sent = prompts(tmp_path / "trip")
    assert f"passes these points in order: {StandInRouteOracle.ROUTE}." in sent[0]
    assert "Your map marks" in sent[0] and "you are told where you are on it" not in sent[0]
    assert not any("you are right now" in text for text in sent)
    assert made[0].reads == ["start_pose", "route"] and result["oracle_reads"] == 2 and made[0].closed
    assert events[0]["data"]["setting"] == "oracle-start-route"


def test_an_outside_tool_sits_inside_observe_and_step_and_its_answer_goes_through_the_point_controller(tmp_path):
    """One cell attaches it: the model's tools stay two, the words are the cell's, and a step-side tool's answer runs as action primitives."""
    result, events, adapter = run(tmp_path, cell="map2world_free_tool")
    sent = prompts(tmp_path / "trip")
    tools = json.loads((tmp_path / "trip" / "navigator" / "calls" / "0001" / "tools.json").read_text())["tools_offered"]
    assert [tool["name"] for tool in tools] == ["observe", "step"]
    assert 'target "signs": the signs a reading tool finds in the last look.' in tools[0]["description"]
    assert '{"go_to": n} = go to the place a tool numbers n.' in tools[1]["description"]
    assert sent[2] == "signs in 4 views: none read"
    assert tool_rows(events) == ["observe", "observe", "step", "step"]
    assert tool_rows(events, by="harness") == ["look", "turn", "walk", "declare_arrival"]
    answer = json.loads(sent[3])
    assert answer["results"][0]["turn"] == 30 and answer["results"][1]["walk"] == 2.5 and answer["ran"] == 2 and answer["asked"] == 1
    assert result["termination"] == "declared_arrival"


def test_an_outside_tool_s_failure_is_the_model_s_to_read_and_moves_nothing(tmp_path):
    _, events, _ = run(tmp_path, cell="map2world_free_tool", moves=[["step", {"actions": [{"go_to": "not a number"}]}], ARRIVE])
    assert prompts(tmp_path / "trip")[1].startswith("step error: ")
    failed = [e for e in kinds(events, "tool_result") if (e.get("x") or {}).get("by") == "model"][0]
    assert failed["data"]["status"] == "failed" and failed["data"]["code"] == "server_error"
    assert tool_rows(events, by="harness") == ["declare_arrival"]


def test_a_session_that_ends_without_arriving_says_so(tmp_path):
    result, _, _ = run(tmp_path, cell="map2world_free_no_arrival")
    assert result["termination"] == "session_ended" and result["declared_arrival"] is False
    assert check_arrival_event(tmp_path / "trip") is None


def a_marker(tmp_path) -> str:
    """A folder of this test's own, for the trip's TMPDIR: every process the trip starts inherits it (MIP's runner, its scripted endpoint, a
    Claude, Codex or mini session and the MCP bridge; Codex hands an MCP server only a few variables of its own environment, TMPDIR among
    them), and no process of another test or checkout has it."""
    marker = tmp_path / "tmpdir"
    marker.mkdir()
    return str(marker)


def what_a_run_left(marker: str) -> dict:
    """The processes alive that carry the marker (TMPDIR=marker in their environment), with their command lines: what a stop must not
    leave. Only this user's processes can be read, and only they can be the trip's."""
    entry, left = f"TMPDIR={marker}".encode() + b"\0", {}
    for proc in Path("/proc").iterdir():
        if not proc.name.isdigit() or int(proc.name) == os.getpid():
            continue
        try:
            if entry in (proc / "environ").read_bytes():
                left[int(proc.name)] = (proc / "cmdline").read_bytes().replace(b"\0", b" ").decode(errors="replace")[:200]
        except OSError:          # gone, or not this user's
            continue
    return left


@pytest.mark.parametrize("seat", SEATS)
def test_a_trip_killed_with_no_chance_to_stop_takes_its_session_with_it(tmp_path, seat):
    """A kill leaves the trip's process no finally: nothing would answer the tools or charge the calls, and a real model would go on paying."""
    marker = a_marker(tmp_path)
    code = ("import golden_words, json, standin; moves = [['observe', {'target': 'world'}]] * 300; "
            f"standin.run({str(tmp_path)!r}, seat={seat!r}, moves=moves)")
    stderr = tmp_path / "trip.stderr.log"
    with stderr.open("wb") as err:
        trip = subprocess.Popen([sys.executable, "-B", "-c", code], cwd=Path(__file__).resolve().parent,
                                stdout=subprocess.DEVNULL, stderr=err, env={**os.environ, "TMPDIR": marker})
    events = tmp_path / "trip" / "events.jsonl"
    deadline = time.monotonic() + ENDPOINT_START_WAIT_S + 90          # another run's endpoint start may come first (trip.EndpointStart)
    while (time.monotonic() < deadline and trip.poll() is None
           and not (events.exists() and events.read_text().count('"tool_call"') >= 2)):
        time.sleep(0.2)
    began = events.exists() and events.read_text().count('"tool_call"') >= 2
    state = "is still running" if trip.poll() is None else f"exited with status {trip.returncode}"
    assert began, f"the session never began (the trip {state}): " + stderr.read_text(errors="replace")[-2000:]
    trip.kill()
    trip.wait()
    assert what_a_run_left(marker), "the marker reached none of the trip's processes"     # the control: they were there
    deadline = time.monotonic() + 15
    while time.monotonic() < deadline and what_a_run_left(marker):
        time.sleep(0.5)
    assert what_a_run_left(marker) == {}


def test_each_seat_s_rows_name_their_session(tmp_path):
    """The stream of a seat reached its branch of the recorder: the rows name the session, and they sum to its totals; each row names the
    framework's backend, as a gateway's row does, not MIP's seat."""
    for seat in ("cc", "codex"):
        _, events, _ = run(tmp_path, name=seat, seat=seat, moves=[["observe", {"target": "world"}], ARRIVE])
        ends = [e["data"]["usage"] for e in kinds(events, "model_call") if e["phase"] == "end"]
        assert ends and all(row["session_id"] for row in ends), seat
        assert {row["backend"] for row in ends} == {SEATS[seat][0]}, seat
        if seat == "cc":        # its stream tells at least that much, where Codex's rollout says nothing of a scripted call that used nothing
            assert all(row["input_tokens"] is not None for row in ends)


def test_trip_start_claims_no_registry_schema_for_the_tools_mip_offers(tmp_path):
    """The model is offered FastMCP's schemas of MIP's functions (O82), which each call's tools.json holds, not the registry's: so
    trip_start names the two tools with no spec_sha256 (rule 4.12)."""
    _, events, _ = run(tmp_path, moves=[["observe", {"target": "world"}], ARRIVE])
    start = kinds(events, "trip_start")[0]
    assert [(t["name"], t["spec_sha256"]) for t in start["data"]["tools"]] == [("observe", None), ("step", None)]
    offered = json.loads((tmp_path / "trip" / "navigator" / "calls" / "0001" / "tools.json").read_text())["tools_offered"]
    assert sorted(tool["name"] for tool in offered) == ["observe", "step"]


@pytest.mark.parametrize("seat", SEATS)
def test_a_cap_ends_the_trip_and_the_session_and_mips_run_still_closes_its_records(tmp_path, seat, monkeypatch):
    marker = a_marker(tmp_path)
    monkeypatch.setenv("TMPDIR", marker)          # the processes the trip starts inherit it; this process's tempfile folder is set already
    ledger = Ledger(BudgetLimits(max_model_calls=2))
    result, events, _ = run(tmp_path, seat=seat, ledger=ledger, moves=[["observe", {"target": "world"}]] * 5 + [ARRIVE])
    assert result["termination"] == "execution_budget" and result["declared_arrival"] is False and result["calls"] == 2
    assert [e["data"]["name"] for e in kinds(events, "limit")] == ["max_model_calls"]
    assert len(tool_rows(events)) <= 3
    assert result["details"]["error"]["message"] == "model_call_limit"
    assert what_a_run_left(marker) == {}
    assert next((tmp_path / "trip" / "mip").glob("*/summary.json")).exists()


def test_the_ledger_ends_a_walk_past_its_distance_and_the_step_gets_its_result_row(tmp_path):
    ledger = Ledger(BudgetLimits(max_distance_m=2.0))
    result, events, _ = run(tmp_path, ledger=ledger, moves=[["step", {"actions": [{"walk": 6}]}], ARRIVE])
    assert result["termination"] == "execution_budget" and result["declared_arrival"] is False
    closing = [e for e in kinds(events, "tool_result") if (e.get("x") or {}).get("by") == "model"]
    assert len(closing) == 1 and closing[0]["data"]["status"] == "failed" and closing[0]["data"]["code"] == "budget"


def test_a_cap_after_a_declared_arrival_does_not_take_the_arrival_away(tmp_path):
    ledger = Ledger(BudgetLimits(max_model_calls=2))
    result, _, _ = run(tmp_path, ledger=ledger, moves=[ARRIVE])
    assert result["termination"] == "declared_arrival" and result["declared_arrival"] is True


def test_nothing_of_a_trip_stays_outside_its_records(tmp_path):
    run(tmp_path)
    kept = tmp_path / "trip" / "mip"
    assert (kept / "cli_session").is_dir() and next(kept.glob("*/episode_0.jsonl")).exists()
    session = next((kept / "cli_session").iterdir()).name
    assert not (Path.home() / ".claude" / "projects" / session).exists()
    worked = next(kept.glob("*/config.yaml"))
    # The work folder follows TMPDIR; disk-constrained worktrees need not use /tmp.
    assert (tmp_path / "trip" / "mip_runner.log").stat().st_size > 0 and f"{WORK_ROOT}/" in worked.read_text()


# -- the optional step actions and the routes ablation (fw-19, fw-20, fw-22), through MIP's runner and the real CLI ---------------------

def test_a_declared_cant_ends_the_trip_declared_unreachable_and_trip_start_says_it_was_offered(tmp_path):
    """Under the declare_unreachable option: step's {"declare_unreachable": "<why>"} ends the trip with that termination and its reason,
    the session ends by itself as after an arrival, and trip_start names the action, which the evaluation side reads (could_declare)."""
    from mapnav_eval.score.embodiment import could_declare
    result, events, _ = run(tmp_path, step_actions=("declare_unreachable",),
                            moves=[["observe", {"target": "world"}], ["step", {"actions": [{"declare_unreachable": "scripted: stairs only"}]}]])
    assert result["termination"] == "declared_unreachable" and result["declared_arrival"] is False
    assert result["details"]["reason"] == "scripted: stairs only" and result["step_actions"] == ["declare_unreachable"]
    assert kinds(events, "arrival_declared") == [] and could_declare(events)
    (start,) = kinds(events, "trip_start")
    assert [tool["name"] for tool in start["data"]["tools"]] == ["observe", "step"]      # a value of step, not a tool
    assert start["data"]["step_actions"] == ["declare_unreachable"] and "step_actions" not in start["x"]
    assert json.loads(prompts(tmp_path / "trip")[2])["results"] == [{"declare_unreachable": "scripted: stairs only"}]
    plain, plain_events, _ = run(tmp_path, name="plain")
    assert not could_declare(plain_events) and "step_actions" not in plain        # offered none (declare_unreachable=no): nothing on the record
    assert "step_actions" not in kinds(plain_events, "trip_start")[0]["data"]


def test_default_runs_score_the_cant_columns_and_never_pool_with_the_runs_made_before_it(tmp_path):
    """P20 on by default (fw-20, 2026-11-08). A default run's trip is offered declare_unreachable, so a trip that did not declare scores
    False in both "can't" columns; a run that turns it off, and a record made before mip_nav 0.7.0 (its trip_start names no step_actions),
    scores neither (not recorded, never 0): a record without the key reads as off, never as the new default. Their rows never pool: the
    resolved config (options.declare_unreachable) and the harness version are in the row identity, so a row holding both is refused."""
    from mapnav_agent import harness_config as hc
    from mapnav_eval import score
    from mapnav_eval.score.embodiment import cant_column, could_declare
    from mapnav_eval.score.row_identity import RowIdentityRefused, check_row, record_identity
    from mip_nav import __version__, cli
    assert cli.step_actions_in({}) == cli.DEFAULT_STEP_ACTIONS == ("localize", "declare_unreachable")
    assert cli.step_actions_in({"declare_unreachable": "no"}) == ("localize",) and cli.step_actions_in({"localize": "no"}) == (
        "declare_unreachable",)
    on, on_events, _ = run(tmp_path, name="on", step_actions=cli.DEFAULT_STEP_ACTIONS)
    off, off_events, _ = run(tmp_path, name="off", step_actions=cli.step_actions_in({"declare_unreachable": "no", "localize": "no"}))
    assert on["termination"] == off["termination"] == "declared_arrival"
    arrived = score.new_record(method="mip_nav", episode_id="e", area="C", body="point", run_id="r", seed=1)
    arrived["outcome"]["end_reason"] = "declared_arrival"
    reachable = {}                                     # today's episodes: reachable (score.embodiment.unreachable_truth)
    assert could_declare(on_events) and [cant_column(arrived, reachable, c, on_events) for c in ("correct_cant", "false_cant")] == [False, False]
    assert not could_declare(off_events)
    assert [cant_column(arrived, reachable, c, off_events) for c in ("correct_cant", "false_cant")] == [None, None]
    before = [dict(row) for row in on_events]          # a 0.6.0 stream: trip_start without step_actions
    for row in before:
        if row["kind"] == "trip_start":
            row["data"] = {k: v for k, v in row["data"].items() if k != "step_actions"} | {"harness_version": "0.6.0"}
    assert not could_declare(before) and cant_column(arrived, reachable, "false_cant", before) is None
    from dataclasses import asdict
    default = hc.defaults(cli.CONTRACT.describe(), asdict(cli.MipNavBudgets()))
    assert default["options"]["declare_unreachable"] == "yes"
    earlier = {**default, "options": {**default["options"], "declare_unreachable": "no"}}      # 0.6.0's default, and a run turning it off
    assert hc.config_sha256(default) != hc.config_sha256(earlier)
    identity = {"perception_sha256": None, "skill_bundle_sha256": None, "rig_sha256": "r" * 64, "robot_told": "point",
                "robot_executed": "point", "world_sha256": "w" * 64, "sandbox_level": "L1"}
    new = {"identity": {**identity, "config_sha256": hc.config_sha256(default), "harness_version": __version__}, "ids": {"body": "point"}}
    old = {"identity": {**identity, "config_sha256": hc.config_sha256(earlier)}, "ids": {"body": "point", "harness_version": "0.6.0"}}
    assert __version__ != "0.6.0" and record_identity(old)["harness_version"] == "0.6.0"
    with pytest.raises(RowIdentityRefused, match="config_sha256.*harness_version|harness_version.*config_sha256"):
        check_row([record_identity(new), record_identity(old)])


def test_a_routes_trip_localizes_a_point_and_reads_its_routes_from_the_parse_s_nearest_node(tmp_path):
    """map2world_free_routes (localize on): routes before any localize is refused; a localize of [200, 150] on the 400 x 300 map as sent is
    a counted localization row with map_point [0.5, 0.5] and no node; the routes start at the parse's node nearest it, s_start (P24); the
    result records the points localized."""
    from mapnav_toolkit.testing.fixtures import ROUTES_TOPOLOGY
    result, events, _ = run(tmp_path, cell="map2world_free_routes", step_actions=("localize",), parse=ROUTES_TOPOLOGY)
    assert result["termination"] == "declared_arrival" and result["localized"] == [{"point": [200, 150], "map_point": [0.5, 0.5]}]
    assert (result["map_sent"]["width"], result["map_sent"]["height"]) == (400, 300)
    (row,) = kinds(events, "localization")
    assert (row["data"]["source"], row["data"]["counted"], row["data"]["node"], row["data"]["map_point"]) == ("localize", True, None, [0.5, 0.5])
    assert isinstance(row["data"]["t_s"], float)
    sent = prompts(tmp_path / "trip")
    assert sent[2].startswith("routes: localize first")
    assert json.loads(sent[3])["results"] == [{"localize": [200, 150]}]
    assert sent[4].startswith("Routes from s_start to Library, cheapest first:\nRoute A: s_start -> a_stair -> g_lib")


def test_a_blank_map_run_localizes_on_its_white_picture_and_a_picture_only_run_reads_no_parse(tmp_path):
    """localize is offered whenever a picture is shown (P24 B3): on the blank rung the step's words state the white picture's size. A run
    of map_text none (P24 B2) shows the map without its parse block and names its map reading "none"."""
    from mapnav_toolkit.map_parse import no_reading
    moves = [["observe", {"target": "map"}], ["step", {"actions": [{"localize": [10, 20]}]}], ARRIVE]
    result, events, _ = run(tmp_path, name="blank", map_condition="blank", step_actions=("localize",), moves=moves)
    (row,) = kinds(events, "localization")
    assert row["data"]["map_point"] == [10 / 400, 20 / 300] and result["step_actions"] == ["localize"]
    offered = (tmp_path / "blank" / "navigator" / "calls" / "0001" / "tools.json").read_text()    # the MCP schemas the session is offered
    assert "as a point on your map picture, which is 400 x 300 pixels" in offered
    trip = MipNavTrip_none(tmp_path)
    assert trip.parse_text is None and trip.map_text == "none"
    assert no_reading().record["reader"] == "none"


def MipNavTrip_none(folder):
    """A trip that shows the map with map_text none: its parse is none (P24 B2)."""
    from mip_nav.trip import MipNavTrip, Seat
    from standin import a_map
    return MipNavTrip(request=REQUEST, seat=Seat(backend="claude", model="claude-opus-5-5", effort="xhigh"), executor=None,
                      trip_dir=Path(folder) / "none", map_path=a_map(folder), map_text="none", arrival_m=3.0, step_actions=("localize",))


def test_a_map_larger_than_the_box_is_localized_on_the_picture_as_sent_not_the_map_file(tmp_path):
    """P24 part C on a map the cap resizes (area C's 2000 x 1760, sent as 1143 x 1006): step's words state the size as sent, and a localize
    at [x, y] is the map point [x / W_sent, y / H_sent]; the map file's own size is never the frame (the stand-in's 400 x 300 map is never
    resized, so only a larger map tells the two apart)."""
    from mapnav_agent.pictures import map_sent_size
    Image.new("RGB", (2000, 1760), (240, 236, 220)).save(tmp_path / "map.png")          # the trip's map (standin.a_map keeps it)
    assert map_sent_size(2000, 1760) == (1143, 1006)
    moves = [["observe", {"target": "map"}], ["step", {"actions": [{"localize": [1000, 503]}]}], ARRIVE]
    result, events, _ = run(tmp_path, step_actions=("localize",), moves=moves)
    assert (result["map_sent"]["width"], result["map_sent"]["height"]) == (1143, 1006) and result["map_sent"]["cap"]["rule"] == "claude_vision"
    offered = (tmp_path / "trip" / "navigator" / "calls" / "0001" / "tools.json").read_text()
    assert "as a point on your map picture, which is 1143 x 1006 pixels" in offered and "2000 x 1760" not in offered
    (row,) = kinds(events, "localization")
    assert row["data"]["map_point"] == [1000 / 1143, 503 / 1006]


def test_map_text_none_leaves_the_parse_block_out_of_the_map_turn_and_the_default_keeps_it(tmp_path):
    """P24 B2, the picture-only ablation: observe("map") under map_text=none returns the picture without the approved parse block ("this is
    the topological map of your map"); the default's map turn holds it."""
    moves = [["observe", {"target": "map"}], ARRIVE]
    run(tmp_path, name="parse", moves=moves)
    run(tmp_path, name="none", moves=moves, map_text="none")
    with_parse, without = prompts(tmp_path / "parse")[1], prompts(tmp_path / "none")[1]
    assert normalised(with_parse) == "your map:\n\n" + PICTURE + "\n\n" + TOPOLOGY
    assert "<image elided>" in without and "this is the topological map of your map" not in without and "the $5 cafe" not in without
