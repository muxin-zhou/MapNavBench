"""The tracked position's words in the agent core (P35, ``mapnav_agent.tools``): the gate switched off (a patch) and every way of
offering the at asks it; the gate as the code sets it (on since the owner's yes for test rows, docs/DECISIONS.md fw-38) admits it; the words list and its sha256; step's and observe's texts with the option; the first-action rule; an at's bounds; the
line after a step as the toolkit's numbers, rounded half away from zero; and nothing of the owned map's words moves."""
import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.tracked_position import FixCheck, Tracked

PICTURE = (800, 400)
# the list's sha256 as built (P35) and as approved for test rows (fw-38, which tests/test_owner_approvals.py holds to the code): a
# word that moves moves it, and this pin with it, and then the owner's yes is needed again
TRACKED_WORDS_SHA256 = "6034fd260f62d38236654385dfb06449b6a1769c20658668c1aa33e935b6b042"
GRAPH_WORDS_SHA256 = "d5c6d91c23e7448bbf0f23d602921f75d864af45c3c8211a2c2169a6d66d2ad8"     # the owned map's (fw-36), unchanged


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", True)


def test_switched_off_every_way_of_offering_the_at_is_refused_in_its_sentence(monkeypatch):
    """The switch turned off (a function's patch, as before fw-38): model_offer_problems, step_parts and observe_parts each refuse
    with the gate's one sentence, which says the words are switched off and names the switch and fw-38. Control: without the at,
    each is as before."""
    monkeypatch.setattr(T, "TRACKED_POSITION_WORDS_APPROVED", False)
    assert T.TRACKED_POSITION_WORDS_APPROVED is False
    assert "are switched off" in T.TRACKED_POSITION_GATE and "TRACKED_POSITION_WORDS_APPROVED is False" in T.TRACKED_POSITION_GATE
    assert "fw-38" in T.TRACKED_POSITION_GATE
    assert T.tracked_position_offer_problems() == [T.TRACKED_POSITION_GATE]
    assert T.model_offer_problems(("at", "declare_unreachable")) == [T.TRACKED_POSITION_GATE]
    with pytest.raises(ValueError) as refused:
        T.step_parts(5, 3, ("at", "declare_unreachable"), PICTURE)
    assert str(refused.value) == T.TRACKED_POSITION_GATE
    with pytest.raises(ValueError) as refused:
        T.observe_parts(("ahead",), 90, True, tracked=True)
    assert str(refused.value) == T.TRACKED_POSITION_GATE
    assert T.model_offer_problems(("localize", "declare_unreachable")) == []                       # control
    T.step_parts(5, 3, ("localize", "declare_unreachable"), PICTURE)
    assert T.observe_parts(("ahead",), 90, True) == T.observe_parts(("ahead",), 90, True, tracked=False)


def test_by_default_the_gate_is_open_and_every_way_of_offering_the_at_admits_it():
    """Unpatched (the switch as the code sets it: the owner's yes for test rows, docs/DECISIONS.md fw-38): no problem is found, and
    step_parts and observe_parts give the option's texts, the same as with the switch patched on. The gate's text is no word a
    model reads (it is not in tracked_model_words)."""
    assert T.TRACKED_POSITION_WORDS_APPROVED is True and T.tracked_position_offer_problems() == []
    assert T.model_offer_problems(("at", "declare_unreachable")) == []
    before, after = T.step_parts(5, 3, ("at", "declare_unreachable"), PICTURE)
    assert T.picture_words(T.AT_SENTENCE, PICTURE) in before and T.TRACKED_STEP_CLAUSE + "." in after
    assert T.observe_parts(("ahead",), 90, True, tracked=True)[0].endswith(T.TRACKED_OBSERVE)
    assert T.TRACKED_POSITION_GATE not in {text for _, text, _ in T.tracked_model_words()}


def test_the_words_list_names_every_text_the_option_adds_and_is_pinned():
    words = T.tracked_model_words()
    assert [name for name, _, _ in words] == [name for name, _ in T.TRACKED_WORDS]
    assert all(text == getattr(T, name) and where for name, text, where in words)
    assert T.tracked_model_words_sha256() == TRACKED_WORDS_SHA256
    assert T.graph_model_words_sha256() == GRAPH_WORDS_SHA256


def test_with_the_option_step_s_and_observe_s_texts_hold_its_words_once(opened):
    before, after = T.step_parts(5, 3, ("at", "declare_unreachable"), PICTURE)
    assert before.count(T.picture_words(T.AT_SENTENCE, PICTURE) + "; ") == 1 and after.count(T.TRACKED_STEP_CLAUSE + ".") == 1
    plain_before, plain_after = T.step_parts(5, 3, ("declare_unreachable",), PICTURE)
    assert before.replace(T.picture_words(T.AT_SENTENCE, PICTURE) + "; ", "") == plain_before
    assert after.replace(T.TRACKED_STEP_CLAUSE, "") == plain_after
    first, rest = T.observe_parts(("ahead",), 90, True, tracked=True)
    assert first == T.observe_parts(("ahead",), 90, True)[0] + T.TRACKED_OBSERVE and rest == T.observe_parts(("ahead",), 90, True)[1]
    with pytest.raises(ValueError):
        T.observe_parts(("ahead",), 90, False, tracked=True)            # no map, nothing to draw on
    for others in (("at", "localize"), ("at", "mark_way", "mark_place", "remark")):
        with pytest.raises(ValueError, match="other ways of saying where the robot is"):
            T.step_parts(5, 3, others, PICTURE)
    with pytest.raises(ValueError, match="other ways of saying where the robot is"):
        T.step_parts(5, 3, ("at",), PICTURE, graph=True)


@pytest.mark.parametrize("actions, expected", [
    ([{"at": "lost"}, {"walk": 1}], []),
    ([{"walk": 1}], ["actions[0]: " + T.AT_FIRST]),
    ([{"turn": 10}, {"at": "lost"}], ["actions[0]: " + T.AT_FIRST, "actions[1]: " + T.AT_ONCE]),
    ([{"at": "lost"}, {"at": "tracked"}], ["actions[1]: " + T.AT_ONCE]),
    ([{"at": {"point": [800, 400], "facing": 0}}], []),                     # the edges are on the picture, as localize's
    ([{"at": {"point": [800.5, 1], "facing": 0}}], ["actions[0]: [x, y] is outside your map picture (800 x 400 pixels)"]),
    ([{"at": {"point": [1, 1], "facing": -1}}], ["actions[0]: " + T.AT_FACING]),
    ([{"at": {"point": [1, 1], "facing": True}}], ["actions[0]: " + T.AT_FACING]),
    ([{"at": {"point": [1, 1], "facing": float("nan")}}], ["actions[0]: " + T.AT_FACING]),
    ([{"at": {"point": [1, True], "facing": 0}}], ["actions[0]: " + T.AT_SHAPE]),
    ([{"at": {"point": [1, 1], "facing": 0, "node": "n1"}}], ["actions[0]: " + T.AT_SHAPE]),
    ([{"at": None}], ["actions[0]: " + T.AT_SHAPE]),
])
def test_the_first_action_rule_and_an_at_s_bounds(actions, expected):
    """The registry's check (the step's words; the env's AT_NONE needs the tracker): the gate is the offer's, not the check's."""
    assert list(T.step_problems(actions, max_cap_m=5, max_actions=8, offered=("at",), picture=PICTURE)) == expected


def test_the_shapes_line_under_the_option_is_the_line_without_it():
    """S3: an unknown action after the at gets the shapes line of the same offered actions less the at, word for word (an at there
    is refused by AT_ONCE), so no text is cut from AT_SENTENCE. Control: an at there is refused by AT_ONCE."""
    for others in ((), ("declare_unreachable",), ("open_door", "declare_unreachable")):
        tracked = T.step_problems([{"at": "lost"}, {"fly": 1}], max_cap_m=5, max_actions=8, offered=("at", *others), picture=PICTURE)
        off = T.step_problems([{"fly": 1}], max_cap_m=5, max_actions=8, offered=others, picture=PICTURE)
        assert tracked == ["actions[1]: " + off[0].split(": ", 1)[1]] and '"at"' not in tracked[0], others
    assert T.step_problems([{"at": "lost"}, {"at": "lost"}], max_cap_m=5, max_actions=8, offered=("at",),
                           picture=PICTURE) == ["actions[1]: " + T.AT_ONCE]


def test_the_step_limit_counts_the_moves_after_the_at():
    """m7: with a limit of 2, an at and two moves pass; an at and three moves are refused in the limit's words; without the at
    offered the count is the actions'."""
    def problems(actions, offered=("at",)):
        return list(T.step_problems(actions, max_cap_m=5, max_actions=2, offered=offered, picture=PICTURE))
    assert problems([{"at": "lost"}, {"walk": 1}, {"walk": 1}]) == []
    assert problems([{"at": "lost"}, {"walk": 1}, {"walk": 1}, {"walk": 1}]) == ["actions: at most 2 actions per step"]
    assert problems([{"walk": 1}, {"walk": 1}, {"walk": 1}], offered=()) == ["actions: at most 2 actions per step"]
    assert "actions: at most 2 actions per step" in problems([{"walk": 1}, {"walk": 1}, {"walk": 1}])   # no at first: all count


def test_without_the_at_offered_nothing_of_the_rule_applies():
    assert list(T.step_problems([{"walk": 1}], max_cap_m=5, max_actions=8, offered=("localize",), picture=PICTURE)) == []
    assert T.step_problems([{"at": "lost"}], max_cap_m=5, max_actions=8, offered=("localize",), picture=PICTURE)[0].startswith(
        'actions[0]: must be {"walk": m}, {"turn": d}, {"localize": [x, y]}')


@pytest.mark.parametrize("tracked, check, line", [
    (Tracked((10.5, -0.5), 359.5, 0.25, False), None,
     "Tracked by the robot's odometry from the position you gave: at [11, -1] on your map picture, facing 0 degrees; about 0.3 m walked "
     "since you gave it. That point is outside your map picture."),
    (Tracked((100.49, 200.5), 89.5, 1.04, True), None,
     "Tracked by the robot's odometry from the position you gave: at [100, 201] on your map picture, facing 90 degrees; about 1 m walked "
     "since you gave it."),
    (Tracked(None, 180.4, 2.05, None), None,
     "Tracked by the robot's odometry from the position you gave: facing 180 degrees; about 2.1 m walked since you gave it. Your map has "
     "no scale bar the harness can read, so the point is not tracked."),
    (Tracked((5, 5), 0, 0, True), FixCheck(Tracked((7.5, 9), 350.2, 3.25, True), 4.5, 0.45, 9.5, 3.25),
     "Tracked by the robot's odometry from the position you gave: at [5, 5] on your map picture, facing 0 degrees; about 0 m walked since "
     "you gave it. Your last position, carried to the moment you gave this one, was at [8, 9] facing 350 degrees, about 3.3 m walked: 5 "
     "pixels (0.5 m) from the point you gave; the facing you gave differs from it by 10 degrees (positive: clockwise)."),
    (Tracked(None, 0, 0, None), FixCheck(Tracked(None, 30, 1, None), None, None, -30.5, 1),
     "Tracked by the robot's odometry from the position you gave: facing 0 degrees; about 0 m walked since you gave it. Your map has no "
     "scale bar the harness can read, so the point is not tracked. Your last position, carried to the moment you gave this one, "
     "faced 30 degrees, about 1 m walked; the facing you gave differs from it by -31 degrees (positive: clockwise)."),
])
def test_the_line_is_the_numbers_rounded_half_away_from_zero(tracked, check, line):
    assert T.tracked_line(tracked, check) == line


def test_the_line_after_lost_and_with_nothing_tracked():
    assert T.tracked_line(None, lost=True) == T.TRACKED_LOST
    with pytest.raises(ValueError):
        T.tracked_line(None)
