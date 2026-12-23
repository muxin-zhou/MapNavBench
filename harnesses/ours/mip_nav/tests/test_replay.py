"""The free replay of a mip_nav trip (``mapnav_runner.replay``, fw-9): its model's recorded tool calls, as a script for
MIP's scripted endpoint, drive the same world again with no model, and the world does the same. On the box world, MIP's
runner, the real Claude CLI on the scripted endpoint and MIP's bridge, as tests/test_trip_offline.py runs them."""
import json

from mapnav_agent.event_spans import otlp_spans
from mapnav_runner import replay

from mip_nav.client_text import normalised, picture_line
from standin import WALL, prompts, run, tool_rows

MOVES = [["observe", {"target": "world"}], ["step", {"actions": [{"turn": -30}, {"walk": 6}]}],
         ["step", {"actions": [{"walk": 500}]}], ["observe", {"target": "map"}],
         ["step", {"actions": [{"declare_arrival": "the shelter's roof, it's here"}]}]]
PAID = [replay.override(MOVES)]     # the first trip's script, quoted as a Hydra override (it holds apostrophes)


def test_a_trip_s_recorded_tool_calls_replay_its_world_side_for_free(tmp_path):
    first, events, _ = run(tmp_path, name="paid", boxes=[WALL], overrides=PAID)
    doc = replay.script_of(tmp_path / "paid")
    assert doc["script"] == MOVES and doc["source"]["seat"] == "cc"
    again, replayed, _ = run(tmp_path, name="replay", boxes=[WALL], cell=doc["cell"], overrides=[doc["override"]])
    assert replay.world_differences(events, replayed) == []
    assert tool_rows(replayed, by="harness") == tool_rows(events, by="harness") and "walk" in tool_rows(events, by="harness")
    assert again["termination"] == first["termination"] == "declared_arrival"
    assert again["walked_m"] == first["walked_m"]
    # every tool result the model was sent, the same; each picture is followed by the CLI's line naming the file of its own session it
    # saved the picture to (mip_nav.client_text), so the two trips' lines differ in that path alone, which normalised puts as one token
    paid, replayed_prompts = prompts(tmp_path / "paid")[1:], prompts(tmp_path / "replay")[1:]
    assert [normalised(text) for text in replayed_prompts] == [normalised(text) for text in paid]
    assert ("<image elided>\n\n" + picture_line()) in normalised(paid[-2])     # the map turn: its picture, then the CLI's line
    assert events[0]["otel"]["trace_id"] != replayed[0]["otel"]["trace_id"]


def test_a_replay_that_meets_another_world_says_where(tmp_path):
    straight = [["step", {"actions": [{"walk": 6}]}], MOVES[-1]]      # tests/test_trip_offline.py's blocked walk
    _, events, _ = run(tmp_path, name="paid", boxes=[], overrides=[replay.override(straight)])
    doc = replay.script_of(tmp_path / "paid")
    _, replayed, _ = run(tmp_path, name="walled", boxes=[WALL], cell=doc["cell"], overrides=[doc["override"]])
    differences = replay.world_differences(events, replayed)
    assert differences and any("'walk'" in line for line in differences)


def test_a_mip_nav_trip_is_one_trace_trip_step_call_tool(tmp_path):
    _, events, _ = run(tmp_path, overrides=PAID)
    spans = otlp_spans(events, "mip_nav")
    by_id = {s["span_id"]: s for s in spans}
    root = [s for s in spans if s["parent_span_id"] is None]
    assert [s["name"] for s in root] == ["invoke_agent mip_nav"]
    calls = [s for s in spans if s["name"].startswith("chat ")]
    tools = [s for s in spans if s["attributes"].get("gen_ai.operation.name") == "execute_tool"]
    assert calls and all(by_id[s["parent_span_id"]]["name"].startswith("step ") for s in calls)
    assert {s["attributes"]["gen_ai.tool.name"] for s in tools} >= {"observe", "step", "walk", "turn"}
    moves = [s for s in tools if s["attributes"]["gen_ai.tool.name"] in ("walk", "turn")]
    assert moves and all(by_id[s["parent_span_id"]]["name"] == "execute_tool step" for s in moves)
    assert all(by_id[by_id[s["parent_span_id"]]["parent_span_id"]]["name"].startswith("step ") for s in moves)
    assert all(s["parent_span_id"] in by_id for s in spans if s["parent_span_id"])
    json.dumps(spans)
