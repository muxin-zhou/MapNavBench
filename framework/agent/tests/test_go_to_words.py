"""The go_to action in the agent core (round 3 T5, ``mapnav_agent.tools``, ``pictures``, ``channels``, ``config``, ``actions``): the gate
switched off (a patch) refuses every way of offering it; the gate as the code sets it (on since the owner's yes for test rows,
docs/DECISIONS.md fw-42) admits each of them; patched open, step's text holds its sentence
first among the optional actions, with its numbers; the step's own rules (the shape, no fresh look by the list, the unknown action's
line); the words list and its sha256, and nothing of the other options' words moves; the point of a picture as sent in the frame's
pixels, worked by hand; the channel it is shown; a contract's option_sees and option_reads; the handler needs the controller's two
methods."""
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T
from mapnav_agent.pictures import sent_to_frame

PICTURE = (800, 400)
# the list's sha256 as built (T5) and as approved for test rows (fw-42, which tests/test_owner_approvals.py holds to the code): a word
# that moves moves it, and this pin with it, and then the owner's yes is needed again
GO_TO_WORDS_SHA256 = "914ddf88eeeff723b6cf541eeccd66ad6d6d68577c38bef9f9d51b198c586945"     # the third round (T5): 12 texts
GRAPH_WORDS_SHA256 = "d5c6d91c23e7448bbf0f23d602921f75d864af45c3c8211a2c2169a6d66d2ad8"       # the owned map's (fw-36), unchanged
TRACKED_WORDS_SHA256 = "6034fd260f62d38236654385dfb06449b6a1769c20658668c1aa33e935b6b042"     # the tracked position's (fw-38), unchanged
ODOMETRY_WORDS_SHA256 = "7ef0030eef5c6175ab7a844c0d6cb9bffc546944b5a1c9fbf0ff0011ebb749d9"    # the odometry line's (fw-40), unchanged
OFFERED = ("go_to", "localize", "declare_unreachable")


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", True)


def test_switched_off_every_way_of_offering_go_to_is_refused_in_its_sentence(monkeypatch):
    """The switch turned off (a function's patch, as before fw-42): its sentence says the words are switched off and names the switch
    and fw-42. step's text with go_to, a model's offer of the name (``model_offer_problems``, which ToolCalls and the trip's first row
    ask) and the trip's first row itself refuse in it. Control: without go_to, step's text is made and the first row is written."""
    from mapnav_agent.events import trip_start_data
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", False)
    assert T.GO_TO_WORDS_APPROVED is False and T.go_to_offer_problems() == [T.GO_TO_GATE]
    assert "are switched off" in T.GO_TO_GATE and "GO_TO_WORDS_APPROVED is False" in T.GO_TO_GATE and "fw-42" in T.GO_TO_GATE
    with pytest.raises(ValueError) as refused:
        T.step_parts(20, 3, OFFERED, PICTURE, go_to_max_m=20, go_to_stop_m=1)
    assert str(refused.value) == T.GO_TO_GATE
    assert T.model_offer_problems(["go_to"]) == [T.GO_TO_GATE] and T.model_offer_problems(["walk", "localize"]) == []
    with pytest.raises(ValueError, match="the go_to action's words"):
        trip_start_data(harness="mip_nav", setting="U", roles={"navigator": {"model": "m", "backend": "claude"}},
                        tools={"navigator": ("observe", "step")}, prompt_dir=".", step_actions=("go_to",))
    T.step_parts(20, 3, OFFERED[1:], PICTURE)                                                   # control
    trip_start_data(harness="mip_nav", setting="U", roles={"navigator": {"model": "m", "backend": "claude"}},
                    tools={"navigator": ("observe", "step")}, prompt_dir=".", step_actions=OFFERED[1:], version="0")
    assert T.GO_TO_GATE not in {text for _, text, _ in T.go_to_model_words()}


def test_by_default_the_gate_is_open_and_every_way_of_offering_go_to_takes_it():
    """Unpatched (the switch as the code sets it: the owner's yes for test rows, docs/DECISIONS.md fw-42): no problem is found; step's
    text with go_to holds its sentence, a model's offer of the name finds nothing, and the trip's first row is written with go_to among
    its step actions. The gate's text is no word a model reads (it is not in go_to_model_words)."""
    from mapnav_agent.events import trip_start_data
    assert T.GO_TO_WORDS_APPROVED is True and T.go_to_offer_problems() == []
    before = T.step_parts(20, 3, OFFERED, PICTURE, go_to_max_m=20, go_to_stop_m=1)[0]
    assert T.go_to_sentence(20, 1) + '; {"localize"' in before
    assert T.model_offer_problems(["go_to"]) == [] and T.model_offer_problems(["go_to", "walk", "localize"]) == []
    row = trip_start_data(harness="mip_nav", setting="U", roles={"navigator": {"model": "m", "backend": "claude"}},
                          tools={"navigator": ("observe", "step")}, prompt_dir=".", step_actions=OFFERED, version="0")
    assert row["step_actions"] == list(OFFERED)
    assert T.GO_TO_GATE not in {text for _, text, _ in T.go_to_model_words()}


def test_patched_open_step_s_text_holds_the_sentence_first_among_the_optional_actions(opened):
    """step's text with go_to: its sentence right after turn's, its longest walk and stop distance filled with their numbers and words
    (1 meter, 2.5 meters), then the other optional actions as before; without go_to, step's text is the base's (the same call with
    go_to left out). The numbers are given exactly when go_to is offered."""
    before, after = T.step_parts(20, 3, OFFERED, PICTURE, go_to_max_m=20, go_to_stop_m=1)
    base_before, base_after = T.step_parts(20, 3, OFFERED[1:], PICTURE)
    sentence = T.go_to_sentence(20, 1)
    assert "up to 20 meters, to stop about 1 meter short of it" in sentence and not sentence.endswith(".")
    assert before == base_before.replace('{"localize"', sentence + '; {"localize"', 1) and after == base_after
    assert before.index('{"turn"') < before.index('{"go_to"') < before.index('{"localize"')
    assert "up to 1 meter, to stop about 2.5 meters short" in T.go_to_sentence(1, 2.5)
    for numbers in ({}, {"go_to_max_m": 20}, {"go_to_stop_m": 1}):
        with pytest.raises(ValueError, match="give both exactly when go_to is offered"):
            T.step_parts(20, 3, OFFERED, PICTURE, **numbers)
    with pytest.raises(ValueError, match="give both exactly when go_to is offered"):
        T.step_parts(20, 3, OFFERED[1:], PICTURE, go_to_max_m=20, go_to_stop_m=1)


@pytest.mark.parametrize("value", [5, "ahead", {"view": "ahead"}, {"point": [1, 2]}, {"view": "", "point": [1, 2]},
                                   {"view": "ahead", "point": [1]}, {"view": "ahead", "point": [1, "2"]},
                                   {"view": "ahead", "point": [1, 2], "speed": 3}, {"view": 3, "point": [1, 2]},
                                   {"view": "ahead", "point": [float("nan"), 2]}, {"view": "ahead", "point": [True, 2]}])
def test_a_go_to_of_another_shape_is_refused_in_its_words(value):
    """Anything but {"view": <text>, "point": [x, y]} (two finite numbers) is refused, in GO_TO_SHAPE_REFUSAL. Control: the shape
    passes (whatever its view and point: those are the harness's to judge)."""
    assert T.step_action_problem("go_to", value, 20, ("go_to",)) == T.GO_TO_SHAPE_REFUSAL
    assert T.step_action_problem("go_to", {"view": "anything", "point": [-5, 1e6]}, 20, ("go_to",)) is None


@pytest.mark.parametrize("before, refused", [("walk", True), ("turn", True), ("go_to", True), ("localize", False),
                                             ("declare_unreachable", False)])
def test_a_go_to_after_a_walk_a_turn_or_a_go_to_of_the_same_step_is_refused_by_the_list(before, refused):
    """By the step's own list, before anything runs: a go_to after a walk, a turn or a go_to has no look left (GO_TO_NO_LOOK); after an
    action that does not move the robot it passes. A go_to first in the step passes."""
    first = {"walk": {"walk": 1}, "turn": {"turn": 30}, "go_to": {"go_to": {"view": "ahead", "point": [1, 2]}},
             "localize": {"localize": [10, 10]}, "declare_unreachable": {"declare_unreachable": "no way"}}[before]
    actions = [first, {"go_to": {"view": "ahead", "point": [3, 4]}}]
    problems = list(T.step_problems(actions, max_cap_m=20, max_actions=10, offered=OFFERED, picture=PICTURE))
    assert problems == ([f"actions[1]: {T.GO_TO_NO_LOOK}"] if refused else [])
    assert list(T.step_problems(actions[1:], max_cap_m=20, max_actions=10, offered=OFFERED, picture=PICTURE)) == []


def test_without_go_to_offered_the_action_is_unknown_and_its_shape_is_not_named():
    """Not offered: a go_to is an unknown action, and the line of an unknown action names no go_to (the base's words). Offered: it names
    go_to's shape after turn's."""
    action = [{"go_to": {"view": "ahead", "point": [1, 2]}}]
    off, = T.step_problems(action, max_cap_m=20, max_actions=10, offered=OFFERED[1:], picture=PICTURE)
    assert "go_to" not in off and off.startswith('actions[0]: must be {"walk": m}, {"turn": d}, {"localize": [x, y]}')
    on, = T.step_problems([{"fly": 1}], max_cap_m=20, max_actions=10, offered=OFFERED, picture=PICTURE)
    assert on.startswith('actions[0]: must be {"walk": m}, {"turn": d}, ' + T.GO_TO_SHAPE + ', {"localize": [x, y]}')


def test_the_words_list_is_whole_and_pinned_and_nothing_else_moves():
    """go_to_model_words: every text of the option, each with where it is sent, its templates unfilled; its sha256 pinned. The other
    options' lists keep their sha256."""
    names = [name for name, _, _ in T.go_to_model_words()]
    assert names == ["GO_TO_SENTENCE", "GO_TO_METER", "GO_TO_METERS", "GO_TO_SHAPE", "GO_TO_SHAPE_REFUSAL", "GO_TO_NO_LOOK",
                     "GO_TO_VIEW", "GO_TO_VIEW_JOIN", "GO_TO_POINT", "GO_TO_NO_DEPTH", "GO_TO_MEASURED", "GO_TO_LEFT"]
    assert all(text == getattr(T, name) and where for name, text, where in T.go_to_model_words())
    assert T.GO_TO_SENTENCE.startswith(T.GO_TO_SHAPE + " = ") and T.GO_TO_SENTENCE.count(" = ") == 1      # the common joint
    assert "{max}" in T.GO_TO_SENTENCE and "{stop}" in T.GO_TO_SENTENCE and T.GO_TO_LEFT in T.GO_TO_SENTENCE
    assert T.go_to_model_words_sha256() == GO_TO_WORDS_SHA256
    assert T.graph_model_words_sha256() == GRAPH_WORDS_SHA256
    assert T.tracked_model_words_sha256() == TRACKED_WORDS_SHA256
    assert T.odometry_model_words_sha256() == ODOMETRY_WORDS_SHA256


def test_the_refusals_fill_their_slots():
    assert T.go_to_view_refusal(["ahead", "right", "behind", "left"]) == ("view must be one of your last look's views: ahead, right, "
                                                                         "behind, left")
    assert T.go_to_point_refusal(640, 360) == "point must be inside that picture, 640 by 360 pixels"


@pytest.mark.parametrize("point, sent, frame, pixel", [
    # 640 x 360 sent of a 960 x 540 frame (1.5 times): the corners, the centre, a point off by one
    ((0, 0), (640, 360), (960, 540), (0.0, 0.0)),                     # -0.5, held to the first pixel centre
    ((640, 360), (640, 360), (960, 540), (959.0, 539.0)),             # 959.5 and 539.5, held to the last
    ((320, 180), (640, 360), (960, 540), (479.5, 269.5)),             # the centre: (cx, cy) of the frame, (w - 1) / 2
    ((321, 180), (640, 360), (960, 540), (481.0, 269.5)),             # one pixel right: 1.5 frame pixels
    ((10, 20), (640, 360), (960, 540), (14.5, 29.5)),
    # 640 x 360 of 1280 x 720 (2 times)
    ((320, 180), (640, 360), (1280, 720), (639.5, 359.5)), ((1, 1), (640, 360), (1280, 720), (1.5, 1.5)),
    # full: the frame as it is, so a point is its own pixel less half a pixel
    ((320, 180), (960, 540), (960, 540), (319.5, 179.5)), ((480, 270), (960, 540), (960, 540), (479.5, 269.5)),
    ((0, 0), (960, 540), (960, 540), (0.0, 0.0)), ((960, 540), (960, 540), (960, 540), (959.0, 539.0)),
])
def test_a_point_as_sent_is_the_frame_s_pixel_by_the_two_sizes(point, sent, frame, pixel):
    """u = x * w / W - 0.5 and v = y * h / H - 0.5 (pixel centres), held to the frame's first and last pixel centres; worked by hand."""
    assert sent_to_frame(point, sent, frame) == pytest.approx(pixel, abs=1e-12)


def test_a_point_off_the_picture_or_a_size_that_is_not_one_is_refused():
    for point in ((-0.1, 5), (5, -0.1), (640.1, 5), (5, 360.1)):
        with pytest.raises(ValueError, match="outside the 640 x 360 picture"):
            sent_to_frame(point, (640, 360), (960, 540))
    with pytest.raises(ValueError, match="positive whole pixels"):
        sent_to_frame((1, 1), (640, 0), (960, 540))


def test_the_channel_it_is_shown_and_a_contract_s_option_sees_and_option_reads():
    """depth_point is a channel of the vocabulary. A contract's option_sees adds a channel to a role's declaration for a run of that
    option value only, and option_reads a camera data type to what the run reads; each is checked (an unknown option, value, role
    or channel is refused)."""
    from dataclasses import replace
    from mapnav_agent.channels import CHANNELS
    from mapnav_agent.config import Contract, Option, Role
    assert "depth_point" in CHANNELS and "depth" in CHANNELS["depth_point"].meaning
    role = Role("navigator", "nav", "the one model", effort="xhigh", sees=("request", "rgb:*"))
    option = Option("go_to", "--go-to", "off or point", values=("off", "point"))
    contract = Contract(package="x", summary="s", settings=("U",), roles=(role,), budgets_class=object, options=(option,),
                        tools={"navigator": ("step",)},
                        reads=("rgb",), option_reads={"go_to": {"point": ("depth",)}},
                        option_sees={"go_to": {"point": {"navigator": ("depth_point",)}}})
    assert contract.sees_in("navigator", {"go_to": "point"}) == ("request", "rgb:*", "depth_point")
    assert contract.sees_in("navigator", {"go_to": "off"}) == contract.sees_in("navigator", {}) == ("request", "rgb:*")
    assert contract.reads_in({"go_to": "point"}) == ("rgb", "depth") and contract.reads_in({}) == ("rgb",)
    assert contract.describe()["option_sees"] == {"go_to": {"point": {"navigator": ["depth_point"]}}}
    for bad, match in (({"go_to": {"point": {"navigator": ("depth_points",)}}}, "unknown channel"),
                       ({"go_to": {"pointy": {"navigator": ("depth_point",)}}}, "not one of its values"),
                       ({"goto": {"point": {"navigator": ("depth_point",)}}}, "not one of its options"),
                       ({"go_to": {"point": {"walker": ("depth_point",)}}}, "not one of its roles")):
        with pytest.raises(ValueError, match=match):
            replace(contract, option_sees=bad)
    with pytest.raises(ValueError, match="camera data types"):
        replace(contract, option_reads={"go_to": {"point": ("front.depth",)}})


def test_the_handler_serves_go_to_only_with_the_controller_s_target_and_approach():
    from mapnav_agent.actions import ActionTools
    both = SimpleNamespace(target=lambda *a: None, investigate=lambda *a: None)
    assert ActionTools(both, trip_dir=".").serves("go_to")
    assert not ActionTools(SimpleNamespace(investigate=lambda *a: None), trip_dir=".").serves("go_to")
    assert not ActionTools(SimpleNamespace(target=lambda *a: None), trip_dir=".").serves("go_to")


@pytest.mark.parametrize("switch", [True, False])
def test_the_registry_go_to_tool_is_offered_to_no_model_whatever_the_switch_says(tmp_path, monkeypatch, switch):
    """Round 3 T6 (the review's F1): fw-42 approves step's go_to action, not the registry tool's description and argument texts.
    With the switch as the code sets it (on) and patched off, every way a model could be offered the registry tool named go_to is
    refused in ``HARNESS_ONLY_TOOL``: a model's tool calls (``ToolCalls`` by MODEL), the tools a trip offers a role (its trip_start
    row) and the schemas sent with a call (``offered_tool_schemas``). Controls: the harness itself runs it (``ToolCalls`` by
    HARNESS); the same paths without it take the other tools; with the switch on, step's go_to action is offered (step_actions),
    with it off it is refused in the gate's own sentence, not the tool's."""
    from mapnav_agent.actions import ActionTools, ToolCalls
    from mapnav_agent.events import EventLog, offered_tool_schemas, trip_start_data
    monkeypatch.setattr(T, "GO_TO_WORDS_APPROVED", switch)
    refusal = T.HARNESS_ONLY_TOOL.format(name="go_to")
    assert T.model_tool_problems(["look", "go_to"])[0] == refusal and T.model_tool_problems(["look"]) == []
    assert refusal not in {text for _, text, _ in T.go_to_model_words()}
    handler = ActionTools(SimpleNamespace(target=lambda *a: None, investigate=lambda *a: None, capture=lambda *a: None),
                          trip_dir=tmp_path)
    events = EventLog(tmp_path / "events.jsonl", lambda: 0.0, harness="t")
    with pytest.raises(ValueError) as refused:
        ToolCalls(T.REGISTRY.allow("look", "go_to"), handler, events, by=T.MODEL)
    assert str(refused.value).startswith("ToolCalls: " + refusal)
    ToolCalls(T.REGISTRY.allow("look", "go_to"), handler, events, by=T.HARNESS)                       # control: the harness runs it
    ToolCalls(T.REGISTRY.allow("look"), handler, events, by=T.MODEL)                                  # control
    roles = {"navigator": {"model": "m", "backend": "b"}}
    with pytest.raises(ValueError) as refused:
        trip_start_data(harness="t", setting="U", roles=roles, tools={"navigator": ("look", "go_to")}, prompt_dir=tmp_path,
                        version="0")
    assert str(refused.value).startswith("trip_start: " + refusal)
    row = trip_start_data(harness="t", setting="U", roles=roles, tools={"navigator": ("look",)}, prompt_dir=tmp_path,
                          version="0")                                                                 # control

    class Offered:
        trip_start = {"tools": [{"role": "navigator", "name": "look"}, {"role": "navigator", "name": "go_to"}]}

    class Plain:
        trip_start = row
    with pytest.raises(ValueError) as refused:
        offered_tool_schemas(Offered(), "navigator")
    assert str(refused.value).startswith("offered tools: " + refusal)
    assert [s["title"] for s in offered_tool_schemas(Plain(), "navigator")] == ["look"]                   # control
    if switch:                                                                                         # control: step's action
        row = trip_start_data(harness="t", setting="U", roles=roles, tools={"navigator": ("observe", "step")},
                              prompt_dir=tmp_path, version="0", step_actions=("go_to",))
        assert row["step_actions"] == ["go_to"]
    else:
        with pytest.raises(ValueError) as refused:
            trip_start_data(harness="t", setting="U", roles=roles, tools={"navigator": ("observe", "step")},
                            prompt_dir=tmp_path, version="0", step_actions=("go_to",))
        assert str(refused.value) == "trip_start: " + T.GO_TO_GATE
    events.close()
