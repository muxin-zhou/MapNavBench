"""The measured arrival in the agent core (round 3 T8, ``mapnav_agent.tools``): the gate switched off (a patch) refuses step's text with
the mark; the gate as the code sets it (on since the owner's yes for test rows, docs/DECISIONS.md fw-45) admits it; patched open, step's text holds the declaration's sentence with a mark in the base
sentence's place, with the radius and its unit word; the step's own rules (the shape, the plain form refused, no fresh look by the
list, the unknown action's line); the rule (at most the radius, unrounded); the too-far sentence; the words list and its sha256, and
nothing of the other options' words moves."""
import pytest

import mapnav_agent.tools as T

PICTURE = (800, 400)
# the list's sha256 as built (T8 round 2: the briefing's clause added, the too-far text's where says what is compared): 13 texts, as
# approved for test rows (fw-45, which tests/test_owner_approvals.py holds to the code): a word that moves moves it, and this pin with
# it, and then the owner's yes is needed again
ARRIVAL_MARK_WORDS_SHA256 = "ca70eb59f65365aad13500a44c679c3188f6eae9446627222e363c09fd40033b"
GO_TO_WORDS_SHA256 = "914ddf88eeeff723b6cf541eeccd66ad6d6d68577c38bef9f9d51b198c586945"     # go_to's (fw-42), unchanged
GRAPH_WORDS_SHA256 = "d5c6d91c23e7448bbf0f23d602921f75d864af45c3c8211a2c2169a6d66d2ad8"     # the owned map's (fw-36), unchanged
TRACKED_WORDS_SHA256 = "6034fd260f62d38236654385dfb06449b6a1769c20658668c1aa33e935b6b042"   # the tracked position's (fw-38), unchanged
ODOMETRY_WORDS_SHA256 = "7ef0030eef5c6175ab7a844c0d6cb9bffc546944b5a1c9fbf0ff0011ebb749d9"  # the odometry line's (fw-40), unchanged
OFFERED = ("localize", "declare_unreachable")
MARK = {"evidence": "the door is right ahead", "view": "ahead", "point": [320, 180]}
BASE_DECLARATION = ('{"declare_arrival": "<what shows you are there>"} = permanently ENDS the episode — issue it only when you '
                    'believe the robot is within 3 meters of the destination.')


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", True)


def test_switched_off_step_s_text_with_the_mark_is_refused_in_its_sentence(monkeypatch):
    """The switch turned off (a patch of the module's flag, as before fw-45): its sentence says the words are switched off and names the switch
    and fw-45. step's text with the mark is refused in it; without, it is made, byte for byte the base's. The gate's text is no word
    a model reads (it is not in the list)."""
    monkeypatch.setattr(T, "ARRIVAL_MARK_WORDS_APPROVED", False)
    assert T.ARRIVAL_MARK_WORDS_APPROVED is False and T.arrival_mark_offer_problems() == [T.ARRIVAL_MARK_GATE]
    assert "are switched off" in T.ARRIVAL_MARK_GATE and "ARRIVAL_MARK_WORDS_APPROVED is False" in T.ARRIVAL_MARK_GATE
    assert "fw-45" in T.ARRIVAL_MARK_GATE
    with pytest.raises(ValueError) as refused:
        T.step_parts(20, 3, OFFERED, PICTURE, arrival_mark=True)
    assert str(refused.value) == T.ARRIVAL_MARK_GATE
    before, _ = T.step_parts(20, 3, OFFERED, PICTURE)                                       # control
    assert before.endswith(BASE_DECLARATION) and T.step_parts(20, 3, OFFERED, PICTURE, arrival_mark=False) == \
        T.step_parts(20, 3, OFFERED, PICTURE)
    assert T.ARRIVAL_MARK_GATE not in {text for _, text, _ in T.arrival_mark_model_words()}


def test_by_default_the_gate_is_open_and_step_s_text_takes_the_mark():
    """Unpatched (the switch as the code sets it: the owner's yes for test rows, docs/DECISIONS.md fw-45): no problem is found, and
    step's text with the mark holds the declaration's sentence in the base one's place; without the mark it is the base's. The gate's
    text is no word a model reads (it is not in the list)."""
    assert T.ARRIVAL_MARK_WORDS_APPROVED is True and T.arrival_mark_offer_problems() == []
    before, after = T.step_parts(20, 3, OFFERED, PICTURE, arrival_mark=True)
    base_before, base_after = T.step_parts(20, 3, OFFERED, PICTURE)
    assert before == base_before.replace(BASE_DECLARATION, T.arrival_mark_sentence(3)) and after == base_after
    assert base_before.endswith(BASE_DECLARATION)                                              # control
    assert T.ARRIVAL_MARK_GATE not in {text for _, text, _ in T.arrival_mark_model_words()}


def test_patched_open_the_declaration_s_sentence_takes_the_base_one_s_place(opened):
    """step's text with the mark: the optional actions as before, then the declaration's sentence in place of the base one, its radius
    filled with its number and word; the after-part does not change."""
    before, after = T.step_parts(20, 3, OFFERED, PICTURE, arrival_mark=True)
    base_before, base_after = T.step_parts(20, 3, OFFERED, PICTURE)
    assert before == base_before.replace(BASE_DECLARATION, T.arrival_mark_sentence(3)) and after == base_after
    assert before.endswith(T.arrival_mark_sentence(3)) and "within 3 meters of the robot by its depth camera" in before
    assert "within 1 meter of the robot" in T.arrival_mark_sentence(1) and "within 2.5 meters" in T.arrival_mark_sentence(2.5)
    assert T.ARRIVAL_MARK_SENTENCE.startswith(T.ARRIVAL_MARK_SHAPE + " = ") and T.ARRIVAL_MARK_SENTENCE.endswith(".")
    assert T.GO_TO_MEASURED in T.ARRIVAL_MARK_SENTENCE
    for bad in (0, -1, None, True, 2.55):
        with pytest.raises(ValueError):
            T.arrival_mark_sentence(bad)


@pytest.mark.parametrize("value", ["here", 5, {"evidence": "here", "view": "ahead"}, {"view": "ahead", "point": [1, 2]},
                                   {"evidence": " ", "view": "ahead", "point": [1, 2]}, {"evidence": "here", "view": "", "point": [1, 2]},
                                   {"evidence": "here", "view": "ahead", "point": [1]}, {"evidence": 3, "view": "ahead", "point": [1, 2]},
                                   {"evidence": "here", "view": "ahead", "point": [1, "2"]},
                                   {"evidence": "here", "view": "ahead", "point": [float("nan"), 2]},
                                   {"evidence": "here", "view": "ahead", "point": [True, 2]},
                                   {"evidence": "here", "view": "ahead", "point": [1, 2], "node": "n1"}])
def test_a_declaration_of_another_shape_is_refused_in_its_words(value):
    """Under the option anything but {"evidence": <text>, "view": <text>, "point": [x, y]} is refused, the plain text form too, in
    ARRIVAL_MARK_SHAPE_REFUSAL. Control: the shape passes (its view and point are the harness's to judge); without the option the
    plain form passes and the marked one is refused in the base's words."""
    assert T.step_action_problem("declare_arrival", value, 20, OFFERED, PICTURE, arrival_mark=True) == T.ARRIVAL_MARK_SHAPE_REFUSAL
    assert T.step_action_problem("declare_arrival", {**MARK, "point": [-5, 1e6]}, 20, OFFERED, PICTURE, arrival_mark=True) is None
    assert T.step_action_problem("declare_arrival", "here", 20, OFFERED, PICTURE) is None
    assert T.step_action_problem("declare_arrival", MARK, 20, OFFERED, PICTURE) == "declare_arrival takes what shows you are there"


@pytest.mark.parametrize("before, refused", [("walk", True), ("turn", True), ("go_to", True), ("open_door", True),
                                             ("localize", False), ("at", False)])
def test_a_declaration_after_an_action_that_voids_the_look_is_refused_by_the_list(before, refused):
    """By the step's own list, before anything runs: a declaration after a walk, a turn, a go_to or an open_door has no look left
    (ARRIVAL_MARK_NO_LOOK); after an action that neither moves the robot nor changes the scene it passes. First in the step it passes.
    Control: without the option the base's list rule is unchanged (no such refusal)."""
    first = {"walk": {"walk": 1}, "turn": {"turn": 30}, "go_to": {"go_to": {"view": "ahead", "point": [1, 2]}},
             "open_door": {"open_door": True}, "localize": {"localize": [10, 10]},
             "at": {"at": "lost"}}[before]
    offered = {"go_to": ("go_to", *OFFERED), "open_door": ("open_door", *OFFERED), "at": ("at", "declare_unreachable")}.get(before, OFFERED)
    actions = [first, {"declare_arrival": MARK}]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(T, "GO_TO_WORDS_APPROVED", True)
        problems = list(T.step_problems(actions, max_cap_m=20, max_actions=10, offered=offered, picture=PICTURE, arrival_mark=True))
        assert problems == ([f"actions[1]: {T.ARRIVAL_MARK_NO_LOOK}"] if refused else [])
        assert list(T.step_problems(actions[1:], max_cap_m=20, max_actions=10, offered=offered, picture=PICTURE,
                                    arrival_mark=True)) == ([] if before != "at" else [f"actions[0]: {T.AT_FIRST}"])
        plain = [first, {"declare_arrival": "here"}]
        assert list(T.step_problems(plain, max_cap_m=20, max_actions=10, offered=offered, picture=PICTURE)) == []     # control


def test_the_unknown_action_s_line_ends_with_the_marked_shape_and_without_the_option_with_the_base_s():
    on, = T.step_problems([{"fly": 1}], max_cap_m=20, max_actions=10, offered=OFFERED, picture=PICTURE, arrival_mark=True)
    off, = T.step_problems([{"fly": 1}], max_cap_m=20, max_actions=10, offered=OFFERED, picture=PICTURE)
    assert on == ('actions[0]: must be {"walk": m}, {"turn": d}, {"localize": [x, y]}, {"declare_unreachable": "<why>"} or '
                  + T.ARRIVAL_MARK_SHAPE)
    assert off == on.replace(T.ARRIVAL_MARK_SHAPE, '{"declare_arrival": "<what shows you are there>"}')


@pytest.mark.parametrize("measured, radius, verdict", [
    (3.04, 3.0, "stands"), (3.0, 3.0, "stands"), (2.96, 3.0, "stands"), (3.06, 3.0, "too_far"), (3.000001, 3.0, "stands"),
    (2.5, 2.55, "stands"), (2.6, 2.55, "too_far"), (0.04, 0.5, "stands"),
    (float("nan"), 3.0, "no_depth"), (float("inf"), 3.0, "no_depth"), (-1.0, 3.0, "no_depth"), (0.0, 3.0, "no_depth"),
    (None, 3.0, "no_depth"), (True, 3.0, "no_depth")])
def test_the_number_compared_is_the_number_told_and_an_odd_range_is_no_depth(measured, radius, verdict):
    """R1: the range is rounded once (``arrival_mark_told``) and that one number is compared with the radius: 3.04 stands (told 3),
    3.06 is too far (told 3.1), exactly the radius stands; against a radius that is not a one-decimal number (2.55, which a trip
    refuses: test_arrival_mark_run.py) 2.5 stands and 2.6 is too far. N2: a range that is not a finite number above 0 is no depth,
    never too far and never standing."""
    assert T.arrival_mark_verdict(measured, radius) == verdict
    assert T.arrival_mark_stands(measured, radius) is (verdict == "stands")
    if verdict == "too_far":
        assert T.arrival_mark_told(measured) > radius


def test_the_too_far_sentence_tells_one_decimal_and_the_rule():
    assert T.arrival_mark_too_far(5.0, 3.0) == ("the point you marked is 5 meters from the robot by its depth camera; an arrival is "
                                                "declared within 3 meters. The episode goes on.")
    assert T.arrival_mark_too_far(4.26, 3.0).startswith("the point you marked is 4.3 meters from")
    assert T.arrival_mark_too_far(3.04, 3.0).startswith("the point you marked is 3 meters from")       # rounds to the radius
    assert T.arrival_mark_too_far(1.02, 0.5) == ("the point you marked is 1 meter from the robot by its depth camera; an arrival is "
                                                 "declared within 0.5 meters. The episode goes on.")
    assert T.arrival_mark_told(4.26) == 4.3 and T.arrival_mark_told(5.0) == 5 and type(T.arrival_mark_told(5.0)) is int
    assert T.arrival_mark_too_far(3.06, 3.0).startswith("the point you marked is 3.1 meters from")
    assert T.arrival_mark_too_far(2.6, 2.55).endswith("an arrival is declared within 2.55 meters. The episode goes on.")


@pytest.mark.parametrize("radius, ok", [(3, True), (3.0, True), (2.5, True), (0.1, True), (12.5, True), (2.55, False), (2.97, False),
                                        (0, False), (-1.0, False), (float("nan"), False), (True, False), ("3", False),
                                        (1e-07, False), (1234567.0, False)])
def test_a_radius_that_is_not_a_one_decimal_number_is_refused_in_its_own_sentence(radius, ok):
    """N1: the number told has one decimal, so the radius the option compares with must have at most one, and be written as it is
    (no exponent: 1234567 would read "1.23457e+06"). The sentence names the radius and is read by no model."""
    problem = T.arrival_mark_radius_problem(radius)
    assert (problem is None) is ok
    if not ok:
        assert problem == T.ARRIVAL_MARK_RADIUS.format(radius=radius) and problem not in {t for _, t, _ in T.arrival_mark_model_words()}
        with pytest.raises(ValueError):
            T.arrival_mark_sentence(radius)
        with pytest.raises(ValueError):
            T.arrival_mark_step_line(radius)


def test_the_briefing_s_clause_for_the_declaration(opened):
    """F1: the briefing's step line's clause for the declaration under the option, with the radius and its unit word."""
    assert T.arrival_mark_step_line(3) == (
        '{"declare_arrival": {"evidence": "<what shows you are there>", "view": "<view>", "point": [x, y]}} = declare you have reached '
        'the destination, with a point you mark on it in one picture of your last look; it permanently ends the episode when that '
        'point is within 3 meters of the robot by its depth camera.')
    assert "within 1 meter of the robot" in T.arrival_mark_step_line(1)


def test_the_words_list_is_whole_and_pinned_and_nothing_else_moves():
    """arrival_mark_model_words: every text of the option, each with where it is sent, its templates unfilled, go_to's shared strings
    by their own names; its sha256 pinned. The other options' lists keep their sha256."""
    names = [name for name, _, _ in T.arrival_mark_model_words()]
    assert names == ["ARRIVAL_MARK_SENTENCE", "ARRIVAL_MARK_STEP_LINE", "GO_TO_METER", "GO_TO_METERS", "ARRIVAL_MARK_SHAPE", "ARRIVAL_MARK_SHAPE_REFUSAL",
                     "ARRIVAL_MARK_NO_LOOK", "GO_TO_VIEW", "GO_TO_VIEW_JOIN", "GO_TO_POINT", "ARRIVAL_MARK_NO_DEPTH",
                     "ARRIVAL_MARK_TOO_FAR", "GO_TO_MEASURED"]
    assert all(text == getattr(T, name) and where for name, text, where in T.arrival_mark_model_words())
    assert T.arrival_mark_model_words_sha256() == ARRIVAL_MARK_WORDS_SHA256
    assert T.go_to_model_words_sha256() == GO_TO_WORDS_SHA256
    assert T.graph_model_words_sha256() == GRAPH_WORDS_SHA256
    assert T.tracked_model_words_sha256() == TRACKED_WORDS_SHA256
    assert T.odometry_model_words_sha256() == ODOMETRY_WORDS_SHA256


def test_the_depth_point_channel_says_what_the_measured_arrival_tells():
    """R2: the channel's description, the coordinator's text: a declaration that stands tells only that the point lies within the
    radius. It is read by ``channels.legend`` (the roles table ``mapnav_runner.config_cli`` writes) and by no record of a run."""
    from mapnav_agent.channels import CHANNELS, legend
    meaning = CHANNELS["depth_point"].meaning
    assert meaning == ("the depth-measured distance from the robot to a point the model marked in one of its camera pictures (a number "
                       "of metres, or that it lies within a stated radius, read from that camera's depth at the point)")
    assert meaning in str(legend())
