"""Jev as a tool behind observe (owner decision O85, 2 Nov): the env's verb with the stand-in (what Jev reads, the charge on
the run ledger, the records, the refusals), the
key that no process of MIP's gets, the contract's provider, and in MIP's interpreter (failing without it, naming the fix) the words as MIP composes each
briefing, observe's second argument only where a target takes it, and the tools the harness serves."""
import json
import os
import subprocess
from types import SimpleNamespace

import pytest
from PIL import Image

from mapnav_agent import jev_tool
from mapnav_toolkit.decisions import PROVIDERS
from mapnav_toolkit.runtime import BudgetLimits, Ledger as RunLedger

from mip_nav import trip as trip_module
from mip_nav.cli import CONTRACT
from mip_nav.env import JEV_DIR, JEV_SEES
from mip_nav.trip import KEPT_OUT, MIP_CODE, MipNavTrip, Rig, cell_tokens, prompt_overrides

from standin import needs_mip
from test_env import TOKENS, an_env, rows

# The owner's approved line inside observe's description (O85), its slot filled per briefing: " and your map", or nothing with no map
APPROVED = (' target "jev": put one question to another model, Jev, as value {"question": "...", "options": ["...", "..."]}, with two '
            'or more options. Jev sees your question and the pictures of your last look{jev_map}; it writes no text, only how likely it '
            'finds each option.')
VALUE = 'What a target takes, for a target whose words say it takes one. "world" and "map" take none.'
CAMERAS = (("front_b000", 0.0), ("right_b090", 90.0), ("back_b180", 180.0), ("left_b270", 270.0))
ASK = {"question": "Which one?", "options": ["one", "two"]}


class Ledger:
    """The run ledger's side of a decision-model call: charged before, recorded after, or taken back."""

    def __init__(self):
        self.charged, self.within, self.recorded, self.cancelled = [], [], [], []

    def before_model_attempt(self, stage, attempt, within=None):
        self.charged.append(stage)
        self.within.append(within)

    def record_model_attempt(self, record):
        self.recorded.append(record)

    def cancel_model_attempt(self, stage, attempt):
        self.cancelled.append(stage)


def looked(tmp_path, ledger, *, size=(1280, 720), sent_map=None):
    """An env after one look of the four cameras, each picture of ``size`` (fitted to 640 x 360 as the model is sent it)."""
    views = []
    for camera, bearing in CAMERAS:
        png = tmp_path / "looks" / "L1" / f"{camera}.png"
        png.parent.mkdir(parents=True, exist_ok=True)
        Image.new("RGB", size, (90, 120, 150)).save(png)
        views.append({"view_id": camera, "bearing_deg": bearing, "image_path": str(png), "calibration": {"pitch_deg": 0.0}})
    look = SimpleNamespace(ok=True, value={"outcome": "captured", "observation_id": "o1", "views": views})
    env, trip = an_env(tmp_path, ledger=ledger, calls=SimpleNamespace(call=lambda request: look), sent_map=sent_map)
    env._actions.looks = 1
    env.look()
    return env, trip


def test_jev_is_charged_beside_the_navigator_s_open_call_on_the_run_ledger(tmp_path):
    """The navigator's call that asks for a tool is still open while the tool runs (a call is told when its first tool result is seen,
    recorder.py), so Jev's request is charged beside it on the run ledger, each result goes to its own attempt, and the next call is
    charged as before. The free run of 2 Nov ended at this charge: the ledger refused a second open attempt."""
    ledger = RunLedger(BudgetLimits())
    env, _ = looked(tmp_path, ledger)
    env.told("the briefing", asks=True)                  # the call that asks for the tool
    assert env.jev(ASK, stand_in=True) == {"text": 'Jev\'s answer: "one" 1.00, "two" 0.00'}
    env.replied(TOKENS, 0.5, "s1", "its reply")
    env.told("Jev's answer", asks=True)                  # the next call
    started = [event["data"]["stage"] for event in ledger.events if event["kind"] == "model_attempt_started"]
    completed = [event["data"]["record"]["stage"] for event in ledger.events if event["kind"] == "model_attempt_completed"]
    assert started == ["frontier:navigator", "jev-tool", "frontier:navigator"] and completed == ["jev-tool", "frontier:navigator"]
    summary = ledger.summary()
    assert summary["counts"]["model_calls"] == 3 and summary["usage_pending"] == 1 and summary["known_cost_usd"] == 0.5
    assert env.ended is None


def request(tmp_path, number=1):
    return json.loads((tmp_path / JEV_DIR / f"{number:04d}" / "request.json").read_text())


def test_jev_reads_the_question_the_last_look_and_the_map_and_is_charged_as_a_decision_model_call(tmp_path):
    ledger = Ledger()
    plan = tmp_path / "map.jpg"
    Image.new("RGB", (900, 700), (240, 240, 240)).save(plan)
    env, _ = looked(tmp_path, ledger, sent_map={"sent": str(plan)})
    assert env.jev(ASK, stand_in=True) == {"text": 'Jev\'s answer: "one" 1.00, "two" 0.00'}
    assert ledger.charged == [jev_tool.STAGE] == ["jev-tool"] and ledger.within == ["frontier:navigator"] and ledger.cancelled == []
    (record,) = ledger.recorded
    assert record["stage"] == "jev-tool" and record["usage"] == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
    sent = request(tmp_path)
    assert sent["question"] == "Which one?" and sent["options"] == ["one", "two"] and sent["stand_in"] is True
    assert [item.get("text") for item in sent["state"]] == [
        "The robot's last look, one picture per direction: ahead, right, behind, left.", None, None, None, None,
        "The map the robot was given.", None]
    assert [picture["picture"] for picture in sent["pictures"]][:4] == [view["sent"] for view in env._last_look["views"]]
    assert sent["pictures"][4]["picture"] == str(plan)


def test_each_request_is_a_check_row_of_what_jev_was_shown_and_how_it_answered(tmp_path):
    """Jev is a decision model, so each request is a check row, as the blocked check's (events.BlockedCheckRows): the likeliest option and
    its probability, each option's, the request's folder; in x what it was shown, by channel (held to JEV_SEES before it was sent), the model
    asked and the model the reply names."""
    plan = tmp_path / "map.jpg"
    Image.new("RGB", (900, 700), (240, 240, 240)).save(plan)
    env, _ = looked(tmp_path, Ledger(), sent_map={"sent": str(plan)})
    env.jev(ASK, stand_in=True)
    (row,) = rows(tmp_path, "check")
    assert row["role"] == "jev" and row["stop_id"] == 0
    assert row["data"] == {"question": "asked", "verdict": "one", "confidence": 1.0, "probabilities": {"one": 1.0, "two": 0.0},
                           "record": "navigator/jev/0001", "error": None}
    assert row["x"] == {"channels": sorted(["map_image", "message_from:navigator", *(f"rgb:{camera}" for camera, _ in CAMERAS)]),
                        "model": jev_tool.JEV_MODELS[0], "model_reported": jev_tool.JEV_MODELS[0], "stand_in": True}
    assert JEV_SEES == ("message_from:navigator", "rgb:*", "map_image")


def test_what_jev_would_be_shown_beyond_its_declaration_ends_the_trip_with_nothing_sent(tmp_path, monkeypatch):
    import mip_nav.env as module
    monkeypatch.setattr(module, "JEV_SEES", ("message_from:navigator", "rgb:*"))      # a declaration without the map
    ledger = Ledger()
    plan = tmp_path / "map.jpg"
    Image.new("RGB", (900, 700), (240, 240, 240)).save(plan)
    env, _ = looked(tmp_path, ledger, sent_map={"sent": str(plan)})
    assert env.jev(ASK, stand_in=True) == {"over": True}
    assert type(env.ended).__name__ == "ChannelError" and "map_image" in str(env.ended)
    assert ledger.charged == [] and not (tmp_path / JEV_DIR).exists() and rows(tmp_path, "check") == []


def test_with_no_look_and_no_map_jev_reads_the_question_alone(tmp_path):
    env, _ = an_env(tmp_path, ledger=Ledger())
    assert env.jev(ASK, stand_in=True)["text"] == 'Jev\'s answer: "one" 1.00, "two" 0.00'
    assert request(tmp_path)["state"] == [] and request(tmp_path)["pictures"] == []


def test_a_value_that_is_not_one_question_and_its_options_is_refused_with_nothing_charged(tmp_path):
    ledger = Ledger()
    env, _ = an_env(tmp_path, ledger=ledger)
    seq = env.called("observe", {"target": "jev", "value": {"question": "q", "options": ["one"]}})["seq"]
    answer = env.jev({"question": "q", "options": ["one"]}, stand_in=True)
    assert answer == {"refused": jev_tool.REFUSAL} and ledger.charged == [] and not (tmp_path / JEV_DIR).exists()
    env.answered(seq, "observe", answer["refused"], refused=True)
    (result,) = rows(tmp_path, "tool_result")
    assert result["data"]["status"] == "refused" and result["data"]["code"] == "bad_arguments"


def test_a_picture_jev_cannot_take_takes_its_charge_back(tmp_path):
    ledger = Ledger()
    env, _ = looked(tmp_path, ledger, size=(120, 60))
    answer = env.jev(ASK, stand_in=True)
    assert "280 px a side or more" in answer["failed"]
    assert ledger.charged == ledger.cancelled == ["jev-tool"] and ledger.recorded == []
    (row,) = rows(tmp_path, "check")           # the request that brought no answer: its error, no verdict
    assert row["data"]["verdict"] is None and row["data"]["probabilities"] is None and row["data"]["record"] == "navigator/jev/0001"
    assert row["data"]["error"]["kind"] == "image" and row["data"]["error"]["record_path"] == "navigator/jev/0001"


def test_with_no_key_jev_is_no_answer_and_nothing_is_charged(tmp_path, monkeypatch):
    """preflight refuses such a run first (the contract's option_providers); the verb holds without it too."""
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    ledger = Ledger()
    env, _ = an_env(tmp_path, ledger=ledger)
    assert env.jev(ASK) == {"failed": "the typesafe key's environment variable TYPESAFE_API_KEY is unset or empty"}
    assert ledger.charged == []


def test_the_jev_cell_alone_calls_a_provider_and_no_process_of_mip_s_gets_a_key(tmp_path, monkeypatch):
    """The runner reads Jev's key for a run of the Jev cell alone (the contract's option_providers), and the harness keeps it: MIP's
    runner, its bridge and the model's CLI start without any provider's key (trip.KEPT_OUT), as does the composition of a cell."""
    assert CONTRACT.providers_in({"cell": "map2world_jev"}) == ["typesafe"]
    assert CONTRACT.providers_in({"cell": "map2world_free_jev"}) == [] and CONTRACT.providers_in({}) == []
    keys = {provider.key_env for provider in PROVIDERS.values()}
    assert keys <= set(KEPT_OUT)
    for variable in keys:
        monkeypatch.setenv(variable, "a-key")
    started = []
    monkeypatch.setattr(trip_module.subprocess, "Popen", lambda argv, **kw: started.append(kw["env"]) or SimpleNamespace())
    monkeypatch.setattr(trip_module.subprocess, "run",
                        lambda argv, **kw: started.append(kw["env"]) or SimpleNamespace(returncode=0, stdout='["$value"]\n', stderr=""))
    monkeypatch.setattr(trip_module, "mip_python", lambda: "python")
    seat = SimpleNamespace(name="cc", backend="claude", model="claude-opus-5-5", effort="xhigh", executable=None, python="python", work=tmp_path / "work")
    trip = SimpleNamespace(seat=seat, max_calls=5, budgets=SimpleNamespace(longest_walk_m=20.0), arrival_m=3.0, start_pose=None,
                           map_path=None, variant="map2world_u", overrides=[], max_wall_s=None, max_cost_usd=None, cell="map2world_jev",
                           dir=tmp_path, card=None, show_limits=False, step_actions=(), picture=None)
    MipNavTrip._runner(trip, "http://127.0.0.1:1", Rig(labels=("ahead",), width_deg=90.0, height_m=1.2, camera="front_b000"))
    assert cell_tokens("map2world_jev") == ["$value"]
    assert len(started) == 2 and all(not keys & set(env) for env in started)


# -- in MIP's interpreter -------------------------------------------------------------------------------------------------------------------
def _mip():
    return needs_mip()                            # fails, never skips, without MIP's interpreter (standin.needs_mip)


def _in_mip(script, *args, timeout=300):
    env = {**{k: v for k, v in os.environ.items() if k not in KEPT_OUT}, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([_mip(), "-c", script, *args], cwd=MIP_CODE, capture_output=True, text=True, timeout=timeout, env=env)
    assert done.returncode == 0, done.stderr[-3000:]
    return json.loads(done.stdout.splitlines()[-1])


def test_the_jev_line_is_the_owners_approved_one_in_each_briefing_and_reaches_a_run_with_no_map():
    """As MIP's runner composes each cell with the launch facts: the approved line with " and your map" in a run with the map and nothing
    in one without; the default cell's words unchanged; and a cell's tool words reach a no-map run too (the no-map briefing once dropped
    them: an attached tool worked, and its words never reached the model)."""
    rig = Rig(labels=("ahead", "right", "behind", "left"), width_deg=90.0, height_m=1.2, camera="front_b000")
    cases = [[cell, variant, prompt_overrides(rig, longest_walk_m=20.0, arrival_m=3.0, start_pose=None, variant=variant)]
             for cell, variant in (("map2world_jev", "map2world_u"), ("map2world_jev", "map2world_no_map"),
                                   ("map2world_minimal", "map2world_u"), ("map2world_minimal", "map2world_no_map"),
                                   ("map2world_free_tool", "map2world_no_map"))]
    script = ("import json, sys; from runner import compose_app; from mip.tools.map2world.tokens import SEAT\n"
              "from mip.tools.map2world import observe\n"
              "out = {}\n"
              "for cell, variant, facts in json.loads(sys.argv[1]):\n"
              "    slots = compose_app(cell, [*SEAT, *facts])['prompts']['tools']['observe']\n"
              "    out[cell + '/' + variant] = [slots['more_targets'], observe.DESCRIPTION.format(**slots)]\n"
              "print(json.dumps(out))")
    words = _in_mip(script, json.dumps(cases))
    assert words["map2world_jev/map2world_u"][0] == APPROVED.replace("{jev_map}", " and your map")
    assert words["map2world_jev/map2world_no_map"][0] == APPROVED.replace("{jev_map}", "")
    assert words["map2world_jev/map2world_u"][1] == (
        'Look without moving. target "world": the robot\'s four camera views now (ahead, right, behind, left; each 90 degrees wide), each '
        'labeled. target "map": the map you were given.' + APPROVED.replace("{jev_map}", " and your map")
        + " Pure read — does not move the robot.")
    assert words["map2world_minimal/map2world_u"][0] == words["map2world_minimal/map2world_no_map"][0] == ""
    assert words["map2world_free_tool/map2world_no_map"][0] == ' target "signs": the signs a reading tool finds in the last look.'


def test_observe_takes_a_value_only_where_a_target_takes_one_and_the_harness_serves_jev_alone():
    script = '''
import asyncio, json, sys
from types import SimpleNamespace
from mcp.server.fastmcp import FastMCP
from mip.tools.map2world import observe

def session(table, answers):
    return SimpleNamespace(options={"inside": table}, notes={}, tool_calls=0, episode_over=False,
                           call=lambda verb, **kw: {"seq": 1, **answers.get(verb, {})})

def texts(result):
    items = result[0] if isinstance(result, tuple) else result
    return [getattr(item, "text", None) for item in items]

out = {}
jev = {"observe": [{"target": "jev", "server": "harness", "tool": "jev", "pass": {"ask": "$value"}}]}
answers = {"jev": {"text": "Jev's answer: \\"a\\" 1.00, \\"b\\" 0.00"}}
for name, table in (("minimal", {}), ("jev", jev)):
    mcp = FastMCP("t")
    observe.register(mcp, session(table, answers), "d")
    out[name] = asyncio.run(mcp.list_tools())[0].inputSchema
mcp = FastMCP("t")
observe.register(mcp, session(jev, answers), "d")
out["asked"] = texts(asyncio.run(mcp.call_tool("observe", {"target": "jev", "value": {"question": "q", "options": ["a", "b"]}})))
out["world"] = texts(asyncio.run(mcp.call_tool("observe", {"target": "world", "value": {"question": "q", "options": ["a", "b"]}})))
out["refused"] = []
for table in ({"observe": [{"target": "x", "server": "harness", "tool": "act", "pass": {}}]},
              {"step": [{"kind": "x", "server": "harness", "tool": "jev", "pass": {}}]}):
    try:
        observe.register(FastMCP("t"), session(table, {}), "d")
    except ValueError as exc:
        out["refused"].append(str(exc))
print(json.dumps(out))
'''
    seen = _in_mip(script)
    assert set(seen["minimal"]["properties"]) == {"target"} and seen["minimal"]["required"] == ["target"]
    assert set(seen["jev"]["properties"]) == {"target", "value"} and seen["jev"]["required"] == ["target"]
    assert seen["jev"]["properties"]["value"]["description"] == VALUE
    assert seen["asked"] == ['Jev\'s answer: "a" 1.00, "b" 0.00']
    assert seen["world"] == ['value: target "world" takes none']
    assert seen["refused"] == ["the harness serves ['jev', 'routes'] inside observe, not 'act'",
                               "the harness serves its tools inside observe's parentheses only, not step's"]
