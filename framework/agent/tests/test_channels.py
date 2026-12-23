"""What a model is shown, by channel (mapnav_agent.channels): the vocabulary and declarations, the tagged pieces that
render exactly the plain text, the check of every call against its role's declaration before anything is sent, the
record of each call's channels, the blocked check's request by channel, and the golden checks' instruments."""
from __future__ import annotations

import json
from pathlib import Path
from string import Template

import pytest

from mapnav_agent import channels as ch
from mapnav_agent.channels import ChannelError, Prompt, cat, fill, fixed, join, picture, tag
from mapnav_agent.config import BLOCKED_CHECK, BLOCKED_CHECK_STATE_CHANNELS, Role, blocked_check_channels
from mapnav_agent.events import EventLog, RecordedGateway
from mapnav_agent.gateways import GatewayError, GatewayTurn
from mapnav_agent.loop import call_model
from mapnav_agent.prompt_text import TemplateFolder, view_list
from mapnav_agent.testing import channels as checks
from mapnav_agent.testing.event_schema import assert_valid_events
from mapnav_agent.testing.gateways import ScriptedGateway
from mapnav_toolkit.blocked_check import BlockedCheck
from mapnav_toolkit.controller import LegSpec, PointController, WalkLimits
from mapnav_toolkit.testing.fake_world import Box, FakeAdapter


# ----- the vocabulary -----------------------------------------------------------------------------------------------
def test_names_parameters_and_wildcards():
    assert ch.check("rgb:front_b000") == "rgb:front_b000" and ch.check("message_from:walker")
    for bad in ("raw_map", "rgb", "map_text:x", "rgb:*", "controller_note:metres", "message_from:Walker", 3):
        with pytest.raises(ValueError):
            ch.check(bad)
    assert ch.check("rgb:*", declaration=True) == "rgb:*"
    assert ch.covers(("rgb:*",), "rgb:left") and not ch.covers(("rgb:front",), "rgb:left")
    assert ch.undeclared(("map_image", "rgb:*"), ["rgb:a", "map_text", "map_image"]) == ["map_text"]
    assert ch.unrendered(("map_image", "rgb:*", "memory"), ["rgb:a"]) == ["map_image", "memory"]
    with pytest.raises(ValueError, match="each channel once"):
        ch.check_declaration(("request", "request"))
    with pytest.raises(ValueError, match="already covered by a wildcard"):
        ch.check_declaration(("rgb:*", "rgb:front"))


def test_every_channel_has_a_meaning_for_the_legend():
    legend = ch.legend()
    assert len(legend) == len(ch.CHANNELS) and all(row["meaning"].strip() for row in legend)
    assert {"channel": "rgb:<camera>", "meaning": ch.CHANNELS["rgb"].meaning} in legend
    assert [row["channel"] for row in ch.legend(["rgb:a", "request"])] == ["request", "rgb:<camera>"]
    # a skill's rendered text (mapnav_agent.skills) is a channel of its own, not parameterized (round H)
    assert ch.CHANNELS["skill"].parameter is None and [row["channel"] for row in ch.legend(["skill"])] == ["skill"]


def test_a_role_declares_only_channels_of_the_vocabulary():
    """The old hand-typed words (raw_map, route_text, controller_notes) are no channels: a declaration naming one is
    refused when the contract is built."""
    for old in ("raw_map", "route_text", "controller_notes", "rgb"):
        with pytest.raises(ValueError, match="what it sees"):
            Role("walker", "walker", "w", effort="low", sees=(old,))
    assert Role("walker", "walker", "w", effort="low", sees=("rgb:*", "controller_note:*")).sees


def test_a_navigator_may_declare_a_camera_s_depth_picture():
    """Depth is an input like the picture (owner decision O84, rule 5.16): a navigator may declare its cameras' depth
    pictures, and a depth picture is then declared as any picture is; a role that does not declare it is refused it."""
    role = Role("navigator", "navigator", "n", effort="low", sees=("rgb:*", "depth:*"))
    sent = picture("depth:front_b000", "front_b000.depth.png").all_channels
    assert ch.undeclared(role.sees, sent) == [] and ch.undeclared(("rgb:*",), sent) == ["depth:front_b000"]


# ----- tagged pieces ------------------------------------------------------------------------------------------------
TEMPLATE = "# $title ($$5)\n${body}, then $count.\n$tail"


def test_fill_renders_exactly_what_substitute_renders_and_refuses_a_plain_str():
    values = {"title": tag("request", "Go"), "body": tag(("map_text", "own_history"), "n1 - n2"), "count": 3,
              "tail": fixed("")}
    filled = fill(TEMPLATE, **values)
    assert filled.text == Template(TEMPLATE).substitute(title="Go", body="n1 - n2", count=3, tail="")
    assert filled.all_channels == ("map_text", "own_history", "request")
    with pytest.raises(TypeError, match=r"\$title: an untagged str"):
        fill(TEMPLATE, **{**values, "title": "Go"})
    with pytest.raises(KeyError):
        fill(TEMPLATE, title=fixed("Go"))
    with pytest.raises(ValueError):
        fill("a $ b", )


def test_an_empty_piece_shows_nothing_and_carries_no_channel():
    assert tag("memory", "").channels == frozenset() and tag("memory", "  ").strip().channels == frozenset()
    assert tag("memory", "").otherwise("(none)").text == "(none)"
    assert tag("memory", "  ").otherwise("(none)").channels == frozenset()
    joined = join(", ", [tag("rgb:a", "a"), fixed("b"), 7])
    assert joined.text == "a, b, 7" and joined.all_channels == ("rgb:a",)
    both = cat("x ", tag("request", "y")).with_images(picture("map_image", "/m.png"))
    assert both.image_paths == ("/m.png",) and both.all_channels == ("map_image", "request")
    with pytest.raises(TypeError):
        cat(1.5)


def test_the_shared_prompt_helpers_tag_their_pieces(tmp_path):
    (tmp_path / "turns.md").write_text("## @move\n$walked_m m. $ending\n", encoding="utf-8")
    folder = TemplateFolder(tmp_path)
    values = {"walked_m": tag("odometry", "3.0"), "ending": tag("controller_note:range_free", "Blocked: a fence")}
    move = folder.section("turns.md", "move", **values)
    assert move.text == "3.0 m. Blocked: a fence"
    assert move.all_channels == ("controller_note:range_free", "odometry")
    with pytest.raises(TypeError):
        folder.section("turns.md", "move", **{**values, "walked_m": "3.0"})

    class View:
        def __init__(self, view_id):
            self.view_id, self.bearing_deg, self.calibration = view_id, 0.0, {"width": 4, "height": 3}
    assert view_list([View("front"), View("left")]).all_channels == ("rgb:front", "rgb:left")


# ----- the check before a call --------------------------------------------------------------------------------------
def _gateway(tmp_path, replies=("ok",) * 4):
    gateway = ScriptedGateway(trip_dir=tmp_path / "trip", replies=list(replies))
    static = cat("instructions ", tag("map_text", "n1 n2")).with_images(picture("map_image", tmp_path / "map.png"))
    gateway.start_trip(static.text, static.image_paths, channels=static.all_channels)
    return gateway


def _nothing_sent(gateway):
    calls = gateway.calls_dir
    return gateway.turns == [] and not any(calls.iterdir()) and not gateway.ledger.rows()


def test_a_call_with_an_undeclared_channel_is_refused_before_anything_is_sent(tmp_path):
    """The camera note, not declared: refused before the call, with no call record and no ledger row, and the
    refusal is not a GatewayError, so call_model never makes the call again."""
    gateway = _gateway(tmp_path)
    gateway.declare("walker", ("map_image", "map_text", "rgb:*"))
    turn = cat("Stop 1\n", tag("camera_note:front", "row 400 about 5 m")).turn()
    attempts = []
    with pytest.raises(ChannelError, match=r"\['camera_note:front'\]"):
        call_model(lambda: attempts.append(1) or gateway.ask(turn), retries=1, on_failure=lambda e, f: None)
    assert attempts == [1] and _nothing_sent(gateway)
    assert not isinstance(ChannelError("x"), GatewayError)


def test_an_untagged_turn_or_static_prefix_is_refused_under_a_declaration(tmp_path):
    gateway = _gateway(tmp_path)
    gateway.declare("walker", ("map_image", "map_text"))
    with pytest.raises(ChannelError, match="untagged"):
        gateway.ask(GatewayTurn("look", ()))
    plain = ScriptedGateway(trip_dir=tmp_path / "plain", replies=["ok"])
    plain.start_trip("an untagged prefix", [])
    plain.declare("walker", ())
    with pytest.raises(ChannelError, match="untagged"):
        plain.ask(fixed("go").turn())
    assert _nothing_sent(gateway) and _nothing_sent(plain)


def test_each_call_records_its_channels_with_the_prefix_on_a_sessions_first_call(tmp_path):
    gateway = _gateway(tmp_path)
    gateway.declare("navigator", ("map_image", "map_text", "rgb:*", "memory"))
    gateway.ask(tag("rgb:front", "view").turn())
    gateway.ask(tag("memory", "earlier").turn())
    handoff = tag("memory", "summary")
    gateway.rollover(handoff.text, channels=handoff.all_channels)
    gateway.ask(fixed("again").turn())
    records = [json.loads((call / "channels.json").read_text()) for call in sorted(gateway.calls_dir.iterdir())]
    assert [r["channels"] for r in records] == [["map_image", "map_text", "rgb:front"], ["memory"],
                                                ["map_image", "map_text", "memory"]]
    assert records[0]["role"] == "navigator" and records[0]["declared"] == ["map_image", "map_text", "rgb:*", "memory"]


def test_a_recorded_gateway_writes_the_channels_and_refuses_without_a_start_row(tmp_path):
    gateway = _gateway(tmp_path)
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="hmx")
    events.emit("trip_start", None, harness="hmx", harness_version="0", config_sha256=None, setting="U", roles={},
                tools=[], prompt_set={"name": "hmx/prompts", "sha256": "0" * 64}, git=None)
    recorded = RecordedGateway(gateway, events, "walker", sees=("map_image", "map_text", "rgb:*"), ledger=None)
    recorded.ask(tag("rgb:left", "view").turn())
    with pytest.raises(ChannelError):
        recorded.ask(tag("request", "Take me there").turn())
    events.emit("trip_end", None, termination="t", declared_arrival=False, wall_s=1.0, usage_by_role={}, error=None)
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    starts = [r for r in rows if r["kind"] == "model_call" and r["phase"] == "start"]
    assert [r["data"]["channels"] for r in starts] == [["map_image", "map_text", "rgb:left"]]
    assert_valid_events(tmp_path / "events.jsonl", "hmx")
    with pytest.raises(ValueError):
        RecordedGateway(gateway, events, "walker", sees=("raw_map",), ledger=None)


# ----- the blocked check --------------------------------------------------------------------------------------------
def _blocked_bodies(tmp_path, boxes):
    bodies = []

    def transport(body):
        bodies.append(body)
        criteria = body["questions"]["action"]["criteria"]
        return {"model": "jev-test", "usage": {"input_tokens": 5, "output_tokens": 1},
                "answers": {"action": {"type": "choice", "choice": "blocked", "confidence": 0.9,
                                       "probabilities": {k: float(k == "blocked") for k in criteria}}}}
    controller = PointController(FakeAdapter(boxes), BlockedCheck("jev-test", transport=transport,
                                                                  record_dir=tmp_path / "jev"), WalkLimits())
    leg = LegSpec(toward_node="", target_kind="bearing", view_id=None, pixel=None, bearing_deg=0.0, cap_m=6.0,
                  expected_end_view="", runner_up_cue=None, route_text="")
    controller.run_leg(leg, controller.capture())
    return bodies


def test_the_blocked_checks_request_shows_exactly_its_declared_channels(tmp_path):
    """The real controller's request before a detected person shows the controller's numbers, the depth numbers and
    the detections: its declaration exactly (a harness whose goldens hold no detection relies on this test)."""
    bodies = _blocked_bodies(tmp_path, [Box(2.0, 2.5, -10, 10), Box(1.6, 1.8, -0.2, 0.2, category="person",
                                                                      height_m=1.7)])
    assert bodies and all(set(body["state"]) <= set(BLOCKED_CHECK_STATE_CHANNELS) for body in bodies)
    assert sorted({c for body in bodies for c in blocked_check_channels(body)}) == sorted(BLOCKED_CHECK.sees)
    plain = _blocked_bodies(tmp_path / "wall", [Box(2.0, 2.5, -10, 10)])
    assert "detections" not in blocked_check_channels(plain[0])
    with pytest.raises(ValueError, match="no channel names"):
        blocked_check_channels({"state": {**bodies[0]["state"], "camera_height_m": 0.4}})


# ----- the golden checks' instruments -------------------------------------------------------------------------------
class _Contract:
    roles = (Role("walker", "walker", "w", effort="low", sees=("rgb:*", "camera_note:*", "own_history")),)


def test_a_declaration_must_equal_what_the_calls_were_sent():
    observed = checks.Observed()
    observed.add("walker", ["rgb:front", "camera_note:front"])
    problems = checks.declaration_problems(_Contract, observed)
    assert len(problems) == 1 and "own_history" in problems[0] and "no golden call rendered" in problems[0]
    assert checks.declaration_problems(_Contract, observed, {"walker": {"own_history": "a path the goldens miss"}}) \
        == []
    observed.add("walker", ["own_history", "map_image"])
    assert any("sent 'map_image'" in p for p in checks.declaration_problems(_Contract, observed))
    stale = checks.declaration_problems(_Contract, observed, {"walker": {"own_history": "x"}})
    assert any("drop it" in p for p in stale)


def test_a_trace_finds_a_piece_sent_without_its_tag(tmp_path):
    """A camera note inserted as the harness's own words (fixed) passes the runtime check; its content trace does
    not."""
    gateway = ScriptedGateway(trip_dir=tmp_path / "trip", replies=["ok", "ok"])
    gateway.start_trip("instructions", [], channels=())
    note = "On level ground a ground point straight ahead at row 400 is about 5 m away."
    gateway.ask(cat("Stop 1\n", tag("camera_note:front", note)).turn())
    gateway.ask(cat("Stop 2\n", fixed(note)).turn())
    problems = checks.trace_problems(gateway.calls_dir, {"camera_note": [note]})
    assert problems == [f"0002: shows {note[:60]!r} without a camera_note channel ([])"]
    assert checks.trace_problems(gateway.calls_dir, {"request": ["Take me home"]}) == ["trace 'request' matched no call"]
