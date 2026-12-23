"""The one tool registry (mapnav_agent.tools): each tool's one definition, a harness's allowlist, typed results and
their one home of failure words, the refusal past a session's room, the check of a handler, a call's records and rows,
the call record, the JSON Schemas and the generated reference, and observe's and step's texts as mip_nav renders them."""
import dataclasses
from dataclasses import fields
import inspect
import json
import math
import re
from pathlib import Path

import pytest

from mapnav_agent.actions import ActionTools
from mapnav_agent.gateways import GatewayTurn
from mapnav_agent.testing.gateways import ScriptedGateway
from mapnav_agent.tools import (CODES, EFFECTS, END_TRIP, FAILED, MOVE, OK, READ, REFUSED, REGISTRY, STATUSES,
                                TOOLS_FILE, Answer, ToolRefusal, ToolRegistry, ToolRequest, ToolRequestError, ToolResult,
                                observe_parts, reference_markdown, result_data, step_parts, step_problems)

CORE = Path(__file__).resolve().parents[1]
SEEING = REGISTRY.allow("look", "note", "walk")
# Each tool's spec_sha256 as TOOLS.md gave it at 2273433, before the text tool path went (records name these).
SPEC_SHA256 = {
    "walk": "6d808204912bb830ce2917dc47b2307359996df8914a077c420ef543bd3aea36",
    "turn": "ef8d19c0909038f217f57116d4ad1ed7c3ce43df3a009857376cee76cfbfaef1",
    "look": "4f72d7f9d151dd168d5d85101279e963dce826f7622f4d2825dbb2688e244545",
    "declare_arrival": "ddc213364a94157f0d6a29645ea3ac34d244ca76094002c535100992d6c82bfe",
    "note": "ffbf8a023e4262385e4b83d060e8c73a9ac655e39d70b8dd950dd9941d494dba",
    "observe": "ba7de46ad943bf662cec59c6800c5315736c8f3ec7d22f3dc7d5b167d40364aa",
    "step": "71e687ee0c019eb8b0042e39d8cd6a599406681d3d11d55463896f992359007a",
    "open_door": "be686925653dcae5da4fe932be0e6edce13dfeb7d2610642702be4d55d4879a8",   # fw-27 (1), new
    "map": "c573132f5106530bf675ae0974951f3b5669d1d3ee67efac779c89299c65df8f",   # P31 (G2), new: the owned map's tool
    "go_to": "c5ce7de7302d08caf0c254b702b19f7dd013ce81ae1902aee1a2a0c735d702b1",   # round 3 T5, new: go_to's approach
    "odometry": "e5bdaef8cb16e138cae43dfdf876230f8670ec6aa7be7d99c942a0dc6cd40947",   # W6 (clean round), new: the odometry tool
    "ask_where": "00e7e73c8c52e74224fd2ad3ef65d9c0fd41f0c68965a8826379e15829a77939"}   # W6 (clean round), new: the ask_where tool


def test_the_registry_holds_one_definition_per_tool():
    assert REGISTRY.names() == ("walk", "turn", "look", "declare_arrival", "note", "observe", "step", "open_door", "map", "go_to",
                                "odometry", "ask_where")
    assert all(spec.effect in EFFECTS for spec in REGISTRY.specs.values())
    assert {n: REGISTRY[n].effect for n in REGISTRY.names() if REGISTRY[n].effect != READ} == {
        "walk": MOVE, "turn": MOVE, "declare_arrival": END_TRIP, "step": MOVE, "open_door": MOVE,
        "go_to": MOVE}   # look, note, observe, map: read
    with pytest.raises(ValueError, match="registered twice"):
        ToolRegistry((REGISTRY["look"], REGISTRY["look"]))
    with pytest.raises(ValueError, match="registered tools, each once"):
        REGISTRY.allow("look", "teleport")
    with pytest.raises(ValueError, match="registered tools, each once"):
        REGISTRY.allow("look", "look")


def test_the_request_and_the_handler_follow_the_registry():
    """A request is {tool, args}; each action tool's method is ActionTools', called with the arguments its spec names,
    in the method's own order."""
    assert [f.name for f in fields(ToolRequest)] == ["tool", "args"]
    for name in ("walk", "turn", "look", "declare_arrival", "note", "open_door", "go_to"):
        spec = REGISTRY[name]
        taken = list(inspect.signature(getattr(ActionTools, spec.method)).parameters)[1:]
        assert list(spec.params) == taken, spec.name
    with pytest.raises(ValueError, match="takes \\['speed'\\], which are not its arguments"):
        dataclasses.replace(REGISTRY["turn"], params=("speed",))


def test_a_request_is_checked_against_the_tool_s_json_schema():
    """Every request is held to the registry when it is made: an unknown tool, a key the tool does not take, a value
    its schema refuses and a walk with no target or two are refused with their code and the problem."""
    with pytest.raises(ToolRequestError) as unknown:
        ToolRequest("teleport", {})
    assert unknown.value.code == "TOOL-UNKNOWN" and unknown.value.problems == ("tool: 'teleport' is not registered",)
    assert "name one of walk, turn" in unknown.value.fix
    cases = {("turn", (("degrees", 0),)): "degrees: 0 should not be valid under {'const': 0}",
             ("turn", (("degrees", 10), ("speed", 1))): "speed: not an argument of turn",
             ("observe", (("target", "sky"),)): "target: 'sky' is not one of ['world', 'map']",
             ("walk", (("cap_m", 1.0),)): "bearing_deg: give a bearing (degrees) or a view_id with a pixel",
             ("walk", (("bearing_deg", 0), ("view_id", "v"), ("pixel", (1, 1)), ("cap_m", 1.0))):
                 "bearing_deg: give a bearing or a view_id with a pixel, not both",
             ("walk", (("view_id", "v"), ("cap_m", 1.0))): "view_id: must come with pixel",
             ("note", ()): "call: 'text' is a required property"}
    for (tool, args), problem in cases.items():
        with pytest.raises(ToolRequestError) as refused:
            ToolRequest(tool, dict(args))
        assert refused.value.code == "TOOL-ARGS" and refused.value.problems == (problem,), (tool, args)
    with pytest.raises(ToolRequestError, match="args: must be an object"):
        ToolRequest("look", ["reason"])


def test_a_request_s_arguments_are_its_values_and_the_defaults_in_the_tool_s_order():
    """What a tool_call row keeps: every argument, a left-out one at its default (reason: "", the rest None); and the
    request cannot be changed once made."""
    walk = ToolRequest("walk", {"cap_m": 3.0, "bearing_deg": 0.0})
    assert REGISTRY["walk"].arguments(walk) == {"bearing_deg": 0.0, "view_id": None, "pixel": None, "cap_m": 3.0,
                                                "reason": ""}
    assert walk == ToolRequest("walk", {"bearing_deg": 0.0, "cap_m": 3.0})
    with pytest.raises(TypeError):
        walk.args["cap_m"] = 9.0


def test_a_request_is_frozen_all_the_way_down_hashes_and_takes_only_finite_numbers():
    """A checked request's nested values cannot change after the check (arrays are tuples, objects read-only), ``get``
    hands out a fresh copy, equal requests hash alike, and NaN or infinity (no JSON has them; code may) is refused."""
    step = ToolRequest("step", {"actions": [{"walk": 2.0}, {"turn": 30.0}]})
    with pytest.raises((TypeError, AttributeError)):
        step.args["actions"].append({"walk": -5})
    with pytest.raises(TypeError):
        step.args["actions"][0]["walk"] = 9.0
    copy = step.get("actions")
    copy.append({"walk": -5})
    assert step.get("actions") == [{"walk": 2.0}, {"turn": 30.0}]
    assert hash(step) == hash(ToolRequest("step", {"actions": [{"walk": 2.0}, {"turn": 30.0}]}))
    assert len({step, ToolRequest("step", {"actions": [{"walk": 2.0}, {"turn": 30.0}]})}) == 1
    for bad in (math.inf, math.nan):
        with pytest.raises(ToolRequestError, match="is not a finite number"):
            ToolRequest("walk", {"bearing_deg": 0.0, "cap_m": bad})


def test_a_tool_rebuilt_under_its_name_is_checked_against_its_own_schema():
    """The validator cache is keyed by the schema's sha256, so a ToolSpec rebuilt under a registered name (a test's)
    never borrows the registered tool's validator."""
    turn = REGISTRY["turn"]
    wider = dataclasses.replace(turn, args=tuple(dataclasses.replace(a, limits=())
                                                 if a.name == "degrees" else a for a in turn.args))
    assert turn.schema_sha256 != wider.schema_sha256
    assert turn.problems({"degrees": 720.0}) and not wider.problems({"degrees": 720.0})


def test_a_method_with_no_tools_has_an_empty_allowlist():
    none = REGISTRY.allow()
    assert none.names == ()
    none.check_handler(object())
    with pytest.raises(KeyError, match="none allowed"):
        none.serve(object(), ToolRequest("look"))


class Tools:
    """A handler answering in each of the ways a handler may."""

    def __init__(self, picture=None):
        self.picture = picture

    def look(self):
        return "looked", [self.picture] if self.picture else ["/no/such.png"]

    def walk(self, bearing_deg, view_id, pixel, cap_m):
        if view_id == "broken":
            raise RuntimeError("bad leg")
        raise ToolRefusal("bad_target", f"no leg toward {view_id}")

    def note(self, text):
        return Answer("1 note kept", (), ("a partial answer",), value={"notes": 1})


def test_a_registered_tool_outside_the_allowlist_is_refused_like_an_unknown_one():
    with pytest.raises(KeyError, match=r"'turn' is not an allowed tool \(look, note, walk\)"):
        SEEING.serve(Tools(), ToolRequest("turn", {"degrees": 10.0}))
    with pytest.raises(KeyError, match="'fly' is not an allowed tool"):
        SEEING.spec("fly")
    with pytest.raises(KeyError):
        SEEING.used(harness=(ToolResult("turn", OK, None, "x"),))


def test_a_tool_answers_with_a_typed_result_and_its_failure_is_a_result(tmp_path):
    picture = tmp_path / "p.jpg"
    picture.write_bytes(b"x" * 1234)
    ok = SEEING.serve(Tools(str(picture)), ToolRequest("look"))
    assert (ok.status, ok.code, ok.text, ok.images, ok.error, ok.ok, ok.image_bytes) == (
        OK, None, "looked", (str(picture),), None, True, 1234)
    broken = SEEING.serve(Tools(), ToolRequest("walk", {"view_id": "broken", "pixel": (0, 0), "cap_m": 1.0}))
    assert (broken.status, broken.code, broken.text, broken.error, broken.problems) == (
        FAILED, "server_error", "The walk tool failed: RuntimeError: bad leg", "RuntimeError: bad leg",
        ("RuntimeError: bad leg",))
    refusal = SEEING.serve(Tools(), ToolRequest("walk", {"view_id": "v", "pixel": (0, 0), "cap_m": 1.0}))
    assert (refusal.status, refusal.code, refusal.error, refusal.images) == (REFUSED, "bad_target", None, ())
    assert refusal.text == "walk error: no leg toward v"                   # the registry's words, once
    partial = SEEING.serve(Tools(), ToolRequest("note", {"text": "x"}))
    assert partial.ok and partial.problems == ("a partial answer",) and partial.value == {"notes": 1}
    assert SEEING.used(ok, broken, harness=(partial,)) == (
        {"tool": "look", "by": "model", "status": OK, "code": None, "image_bytes": 1234},
        {"tool": "walk", "by": "model", "status": FAILED, "code": "server_error", "image_bytes": 0},
        {"tool": "note", "by": "harness", "status": OK, "code": None, "image_bytes": 0})


def test_results_and_refusals_hold_only_known_statuses_and_codes():
    assert set(STATUSES) == {"ok", "refused", "failed"}
    for status, code in ((OK, "bad_bbox"), (REFUSED, None), (FAILED, "made_up"), ("odd", None)):
        with pytest.raises(ValueError):
            ToolResult("look", status, code, "")
    with pytest.raises(ValueError, match="made_up"):
        ToolRefusal("made_up", "x")
    with pytest.raises(ValueError):
        ToolRefusal("bad_bbox", "x", status=OK)
    assert ToolRefusal.of("unknown_view", KeyError("no stored views for stop 0")).message == \
        "no stored views for stop 0"                                    # a KeyError's message, without its quotes


def test_a_result_past_the_session_s_room_is_refused_and_sends_no_picture(tmp_path):
    picture = tmp_path / "p.jpg"
    picture.write_bytes(b"x" * 1000)
    fits = SEEING.serve(Tools(str(picture)), ToolRequest("look"), room=1000)
    assert fits.ok and fits.images == (str(picture),)
    past = SEEING.serve(Tools(str(picture)), ToolRequest("look"), room=999)
    assert (past.status, past.code, past.images, past.image_bytes) == (REFUSED, "picture_bound", (), 0)
    assert past.text == ("look error: its pictures (1000 bytes) would pass this session's image bound (999 bytes "
                         "left); ask for less")


def test_a_handler_that_serves_not_every_allowed_tool_is_refused_before_any_call():
    class LookOnly:
        def look(self):
            return "", []
    with pytest.raises(ValueError, match=r"hm: its tool handler \(LookOnly\) does not serve note, walk, which it "
                                         r"allows \(look, note, walk\)"):
        SEEING.check_handler(LookOnly(), "hm")

    class Unserving(Tools):
        def serves(self, name):
            return name != "walk"
    with pytest.raises(ValueError, match="does not serve walk"):
        SEEING.check_handler(Unserving())


def test_a_call_s_row_comes_from_the_result(tmp_path):
    picture = tmp_path / "p.jpg"
    picture.write_bytes(b"x" * 10)
    request = ToolRequest("look", {"reason": "look again"})
    result = result_data(SEEING.serve(Tools(str(picture)), request))
    assert result["status"] == OK and result["code"] is None and result["images"] == [str(picture)]
    assert result["text_chars"] == len("looked")
    walk = ToolRequest("walk", {"view_id": "v", "pixel": (0, 0), "cap_m": 1.0})
    refused_row = result_data(SEEING.serve(Tools(), walk))
    assert (refused_row["status"], refused_row["code"], refused_row["problems"]) == (
        REFUSED, "bad_target", ["no leg toward v"])
    assert set(CODES) >= {refused_row["code"], "server_error", "picture_bound"}


def test_the_row_codes_are_the_event_schema_s():
    schema = json.loads((CORE.parents[1] / "configs/schemas/events/v1/kinds/tool_result.schema.json").read_text())
    data = schema["definitions"]["data"]["properties"]
    assert set(CODES) <= set(data["code"]["enum"]) and set(STATUSES) == set(data["status"]["enum"])


def test_each_call_record_names_the_tools_its_turn_used(tmp_path):
    gw = ScriptedGateway(trip_dir=tmp_path, replies=["one", "two"])
    gw.start_trip("static", [])
    gw.ask(GatewayTurn(text="a stop", image_paths=()))
    note = ToolResult("note", OK, None, "1 note kept")
    gw.ask(GatewayTurn(text="a tool result", image_paths=(), tools=SEEING.used(harness=(note,))))
    calls = sorted(gw.calls_dir.iterdir())
    assert [json.loads((c / TOOLS_FILE).read_text()) for c in calls] == [
        {"tools_used": []},
        {"tools_used": [{"by": "harness", "code": None, "image_bytes": 0, "status": "ok", "tool": "note"}]}]


def test_the_tools_reference_is_the_registry_s():
    """framework/agent/TOOLS.md is generated from the registry (``python -B -m mapnav_agent.tools``)."""
    assert (CORE / "TOOLS.md").read_text(encoding="utf-8") == reference_markdown()
    for spec in REGISTRY.specs.values():
        assert f"## `{spec.name}`" in reference_markdown() and spec.refusal_words in reference_markdown()
    columns = None                                 # every table row has its header's columns (a pipe is escaped)
    for line in reference_markdown().splitlines():
        if not line.startswith("|"):
            columns = None
            continue
        cells = len(re.split(r"(?<!\\)\|", line))
        columns = columns or cells
        assert cells == columns, line
    assert "| string \\| null |" in reference_markdown()


# ----- the JSON Schemas (the model-facing contract a call's tools.json records) --------------------------------------
def test_every_tool_s_json_schema_is_generated_from_its_one_definition():
    import jsonschema
    from mapnav_agent.canonical import canonical_sha256
    for spec in REGISTRY.specs.values():
        schema = spec.json_schema()
        jsonschema.Draft202012Validator.check_schema(schema)
        assert schema["title"] == spec.name and schema["x-effect"] == spec.effect
        assert tuple(schema["properties"]) == ("tool", *spec.keys) and schema["properties"]["tool"] == {"const": spec.name}
        assert schema["required"] == ["tool", *(a.name for a in spec.args if a.required is True)]
        assert spec.schema_sha256 == canonical_sha256(schema)
    assert REGISTRY["walk"].json_schema()["properties"]["pixel"]["x-required-when"] == "with view_id"


def test_the_live_tools_schema_hashes_are_unchanged():
    """Removing the text tool path (fw-1) changed no schema a record names: each tool's spec_sha256 as at 2273433."""
    assert {name: spec.schema_sha256 for name, spec in REGISTRY.specs.items()} == SPEC_SHA256


def test_an_argument_type_is_read_into_json_schema_and_an_unknown_one_is_refused():
    from mapnav_agent.tools import ToolArg, json_type
    assert json_type("string | null") == {"type": ["string", "null"]}
    assert json_type("list[int]") == {"type": "array", "items": {"type": "integer"}}
    assert json_type("list[string] | null") == {"anyOf": [{"type": "array", "items": {"type": "string"}},
                                                          {"type": "null"}]}
    with pytest.raises(ValueError, match="'float'"):
        json_type("list[float]")
    arg = ToolArg("ids", "list[int]", True, "words", (("minItems", 2), ("maximum", 9)))
    assert arg.json_schema() == {"type": "array", "items": {"type": "integer", "maximum": 9}, "minItems": 2,
                                 "description": "words"}


def test_each_call_record_holds_the_schemas_of_the_tools_its_role_is_offered(tmp_path):
    from mapnav_agent.canonical import canonical_sha256
    from mapnav_agent.events import EventLog, RecordedGateway, SCHEMA_DIR, trip_start_data
    gw = ScriptedGateway(trip_dir=tmp_path / "trip", replies=["one", "two"])
    gw.start_trip("static", [], channels=("request",))
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="hmx")
    recorded = RecordedGateway(gw, events, "navigator", sees=("request",), ledger=None)
    recorded.ask(GatewayTurn(text="before the trip_start row", image_paths=(), channels=("request",)))
    events.emit("trip_start", None, **trip_start_data(
        harness="hmx", setting="U", roles={"navigator": {"model": "m", "backend": "claude", "effort": "low"}},
        tools={"navigator": ["look", "walk"], "walker": ["note"]}, prompt_dir=SCHEMA_DIR, version="0.1.0"))
    recorded.ask(GatewayTurn(text="a stop", image_paths=(), channels=("request",)))
    first, second = (json.loads((c / TOOLS_FILE).read_text()) for c in sorted(gw.calls_dir.iterdir()))
    assert first == {"tools_used": []}                    # no trip_start yet: nothing is known to be offered
    assert second["tools_offered"] == [REGISTRY["look"].json_schema(), REGISTRY["walk"].json_schema()]
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    start = next(r for r in rows if r["kind"] == "trip_start")
    assert [t["spec_sha256"] for t in start["data"]["tools"] if t["role"] == "navigator"] == \
        [canonical_sha256(schema) for schema in second["tools_offered"]]


def test_the_action_tools_schemas_hold_the_bounds_a_schema_can_state():
    """Integration of W1's action tools with W4's JSON Schemas: each is a valid draft 2020-12 schema and holds the
    bounds its check enforces where a schema can state them (bearing and degrees ranges, a non-zero turn, cap_m > 0,
    a pixel pair >= 0, a non-blank note up to NOTE_MAX_CHARS)."""
    import jsonschema
    from mapnav_agent.tools import NOTE_MAX_CHARS

    def ok(name, request):
        schema = REGISTRY[name].json_schema()
        jsonschema.Draft202012Validator.check_schema(schema)
        return jsonschema.Draft202012Validator(schema).is_valid({"tool": name, **request})
    assert ok("walk", {"bearing_deg": -90, "cap_m": 3}) and ok("walk", {"view_id": "front", "pixel": [1, 2],
                                                                         "cap_m": 0.5})
    assert not ok("walk", {"bearing_deg": 181, "cap_m": 3}) and not ok("walk", {"bearing_deg": 0, "cap_m": 0})
    assert not ok("walk", {"view_id": "front", "pixel": [1], "cap_m": 1})
    assert not ok("walk", {"view_id": "front", "pixel": [-1, 2], "cap_m": 1})
    assert ok("turn", {"degrees": -180}) and not ok("turn", {"degrees": 0}) and not ok("turn", {"degrees": 190})
    assert ok("note", {"text": "x" * NOTE_MAX_CHARS}) and not ok("note", {"text": "x" * (NOTE_MAX_CHARS + 1)})
    assert not ok("note", {"text": "   "}) and not ok("declare_arrival", {"evidence": ""})
    assert ok("declare_arrival", {"evidence": "the gate", "node": None}) and ok("look", {})
    assert {"walk", "turn", "look", "declare_arrival", "note"} <= set(REGISTRY.specs)


# ----- observe and step (mip_nav's tools; the owner's texts, O36) ----------------------------------------------------
# The two texts as MIP's appendix F.9 words them, with the harness's numbers (20 m, 3 m) filled in and
# without the draft's budget words (O36: no budget is told).
OBSERVE_TEXT = ('observe(target):\nLook without moving. target "world": the robot\'s four camera views now (ahead, right, '
                'behind, left; each 90 degrees wide), each labeled. target "map": the map you were given. Pure read '
                '\u2014 does not move the robot.')
STEP_TEXT = ('step(actions):\nExecute a sequence of actions, in order.\n\nActions: {"walk": m} = walk straight ahead up '
             'to m meters (0 < m <= 20); {"turn": d} = turn in place d degrees, positive to the right, negative to the '
             'left (0 < |d| <= 180); {"declare_arrival": "<what shows you are there>"} = permanently ENDS the episode '
             '\u2014 issue it only when you believe the robot is within 3 meters of the destination.\n\nExecutes '
             'sequentially and halts early if the episode ends or a walk is blocked. Returns, for each action that ran, '
             'the meters walked or degrees turned and whether a walk was blocked, then whether the episode is over. '
             'The camera views change after stepping \u2014 call observe("world") to see '
             'the result.')


def test_observe_and_step_are_rendered_in_the_harness_s_words():
    """The registry's two tool texts (rule H3): the views, their width, the longest walk and the arrival radius from
    the harness's facts; a trip that withholds the map drops observe's map sentence."""
    views = ("ahead", "right", "behind", "left")
    assert "observe(target):\n" + "".join(observe_parts(views, 90.0, True)) == OBSERVE_TEXT
    assert "step(actions):\n" + "".join(step_parts(20.0, 3.0)) == STEP_TEXT
    no_map = "".join(observe_parts(views, 90.0, False))
    assert no_map == OBSERVE_TEXT.split("\n", 1)[1].replace(' target "map": the map you were given.', "")
    assert "map" not in no_map
    indoors = "".join(step_parts(12.5, 1.0))
    assert "within 1 meters" in indoors and "(0 < m <= 12.5)" in indoors
    assert "two camera views now (ahead, behind; each 120 degrees" in "".join(observe_parts(("ahead", "behind"), 120.0,
                                                                                            True))
    assert "the robot's one camera view now (ahead; each 90 degrees wide)" in "".join(
        observe_parts(("ahead",), 90.0, True))                           # rule 5.10: one camera, the singular
    with pytest.raises(ValueError, match="views"):
        observe_parts((), None, True)
    with pytest.raises(ValueError, match="longest walk"):
        step_parts(None, 3.0)


def test_a_step_s_actions_are_checked_in_the_words_of_its_refusal():
    assert step_problems([{"turn": -30}, {"walk": 6}, {"declare_arrival": "the shelter"}], max_cap_m=20.0,
                         max_actions=10) == []
    assert step_problems([], max_cap_m=20.0, max_actions=10) == ["actions: must be a non-empty list of actions"]
    assert step_problems([{"walk": 1}] * 11, max_cap_m=20.0, max_actions=10) == ["actions: at most 10 actions per step"]
    assert step_problems([{"walk": 25}, {"turn": 0}, {"turn": 200}, {"declare_arrival": ""}, {"jump": 1},
                          {"walk": 1, "turn": 2}, "walk"], max_cap_m=20.0, max_actions=10) == [
        "actions[0]: walk takes meters, 0 < m <= 20", "actions[1]: turn takes degrees, 0 < |d| <= 180",
        "actions[2]: turn takes degrees, 0 < |d| <= 180", "actions[3]: declare_arrival takes what shows you are there",
        'actions[4]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}',
        'actions[5]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}',
        'actions[6]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}']
    assert step_problems([{"walk": True}], max_cap_m=20.0, max_actions=None) == [
        "actions[0]: walk takes meters, 0 < m <= 20"]
    assert step_problems([{"walk": 25}], max_cap_m=None, max_actions=None) == []
    assert step_problems([{"jev": "x"}], max_cap_m=20.0, max_actions=None, outside=("jev",)) == []


def test_the_optional_step_actions_add_one_sentence_each_and_are_refused_unless_offered():
    """fw-19, fw-20 (both on by default in mip_nav; localize in P24's point form): localize and declare_unreachable each
    add one sentence to step's text, after turn's and before declare_arrival's, in the registry's order whatever order
    they are asked in; localize's states the map picture's size as sent. Offered, they are checked (localize: a point
    on the picture; declare_unreachable: a non-empty text), and a step offering none refuses them in the first
    version's words."""
    from mapnav_agent.tools import OPTIONAL_STEP_ACTIONS
    before, after = step_parts(20.0, 3.0)
    both, both_after = step_parts(20.0, 3.0, ("declare_unreachable", "localize"), picture=(872, 768))
    turn_end = "(0 < |d| <= 180); "
    localize = OPTIONAL_STEP_ACTIONS["localize"][0].replace("{W}", "872").replace("{H}", "768")
    assert both_after == after and both == before.replace(turn_end, turn_end + f"{localize}; "
                                                          f"{OPTIONAL_STEP_ACTIONS['declare_unreachable'][0]}; ")
    assert both.index('{"localize"') < both.index('{"declare_unreachable"') < both.index('{"declare_arrival"')
    with pytest.raises(ValueError, match="optional step actions"):
        step_parts(20.0, 3.0, ("fly",))
    with pytest.raises(ValueError, match="picture"):            # localize names the picture's size: it needs one
        step_parts(20.0, 3.0, ("localize",))
    assert step_parts(20.0, 3.0, ("declare_unreachable",)) == step_parts(20.0, 3.0, ("declare_unreachable",), (9, 9))
    offered = ("localize", "declare_unreachable")
    assert step_problems([{"localize": [10, 20.5]}, {"declare_unreachable": "stairs"}], max_cap_m=20.0, max_actions=None,
                         offered=offered, picture=(872, 768)) == []
    assert step_problems([{"localize": "n1"}, {"declare_unreachable": 3}, {"jump": 1}], max_cap_m=20.0, max_actions=None,
                         offered=offered, picture=(872, 768)) == [
        "actions[0]: localize takes a point [x, y] of your map picture, in pixels",
        "actions[1]: declare_unreachable takes why the robot cannot get there",
        'actions[2]: must be {"walk": m}, {"turn": d}, {"localize": [x, y]}, {"declare_unreachable": "<why>"} '
        'or {"declare_arrival": "<what shows you are there>"}']
    assert step_problems([{"localize": [1, 1]}], max_cap_m=20.0, max_actions=None) == [
        'actions[0]: must be {"walk": m}, {"turn": d} or {"declare_arrival": "<what shows you are there>"}']


def test_localize_takes_a_pixel_of_the_picture_as_sent_and_gives_its_fractions():
    """P24 part C: localize's [x, y] is in pixels of the map picture as sent (W x H); its map point is [x / W, y / H].
    The edges are inside (x = W is the right edge's pixel boundary, fx 1.0, which the judge's [0, 1] takes); a point
    off the picture is refused in the page's words with the picture's size, anything not a pair of finite numbers in
    the form's words; NaN, infinity and booleans never pass."""
    from mapnav_agent.tools import localize_map_point, localize_problem
    form = "localize takes a point [x, y] of your map picture, in pixels"
    outside = "[x, y] is outside your map picture (872 x 768 pixels)"
    for good, point in (([0, 0], (0.0, 0.0)), ([872, 768], (1.0, 1.0)), ([436, 192], (0.5, 0.25)),
                        ((87.2, 76.8), (0.1, 0.1))):
        assert localize_problem(good, (872, 768)) is None
        assert localize_map_point(good, (872, 768)) == pytest.approx(point)
    for off in ([873, 0], [0, 768.01], [-1, 5], [5, -0.001]):
        assert localize_problem(off, (872, 768)) == outside
    for bad in ("1, 2", [1], [1, 2, 3], [True, 2], [1, None], [float("nan"), 1], [1, float("inf")], {"x": 1, "y": 2},
                None, ["1", "2"]):
        assert localize_problem(bad, (872, 768)) == form
    with pytest.raises(ValueError):
        localize_map_point([900, 1], (872, 768))
    with pytest.raises(ValueError, match="picture"):
        localize_problem([1, 1], None)


def test_an_int_too_large_for_a_float_is_refused_in_each_action_s_words_never_raised():
    """A model's 400-digit integer (math.isfinite raises OverflowError on it): localize answers its form's words,
    walk and turn refuse it as any other non-number, and a whole step's check lists them, never raising."""
    from mapnav_agent.tools import is_number, localize_problem, step_action_problem, step_problems
    huge = 10 ** 400
    assert is_number(huge) is False and is_number(-huge) is False and is_number(10 ** 300) is True
    assert localize_problem([huge, 1], (872, 768)) == "localize takes a point [x, y] of your map picture, in pixels"
    assert localize_problem([1, -huge], (872, 768)) == "localize takes a point [x, y] of your map picture, in pixels"
    assert step_action_problem("walk", huge, 20.0) == step_action_problem("walk", "far", 20.0)
    assert step_action_problem("turn", huge, None) == "turn takes degrees, 0 < |d| <= 180"
    problems = step_problems([{"walk": huge}, {"turn": -huge}, {"localize": [huge, 1]}], max_cap_m=20.0,
                             max_actions=5, offered=("localize",), picture=(872, 768))
    assert len(problems) == 3 and "localize takes a point [x, y]" in problems[2], problems


def test_observe_and_step_schemas_hold_the_bounds_a_schema_can_state():
    import jsonschema

    def ok(name, request):
        schema = REGISTRY[name].json_schema()
        jsonschema.Draft202012Validator.check_schema(schema)
        return jsonschema.Draft202012Validator(schema).is_valid({"tool": name, **request})
    assert ok("observe", {"target": "world"}) and ok("observe", {"target": "map"})
    assert not ok("observe", {"target": "door"}) and not ok("observe", {})
    assert ok("step", {"actions": [{"turn": -30}, {"walk": 6}, {"declare_arrival": "the shelter"}]})
    assert not ok("step", {"actions": []}) and not ok("step", {"actions": [{"walk": 0}]})
    assert not ok("step", {"actions": [{"turn": 0}]}) and not ok("step", {"actions": [{"turn": 181}]})
    assert not ok("step", {"actions": [{"walk": 1, "turn": 2}]}) and not ok("step", {"actions": [{"declare_arrival": " "}]})
    assert not ok("step", {"actions": [{"jump": 1}]})


def test_the_no_map_refusal_is_a_known_code():
    from mapnav_agent.tools import NO_MAP

    class NoMap:
        def observe(self, target):
            raise ToolRefusal(NO_MAP, "you have no map")
    result = REGISTRY.allow("observe", "step").serve(NoMap(), ToolRequest("observe", {"target": "map"}))
    assert (result.status, result.code, result.text) == (REFUSED, "no_map", "observe error: you have no map")
