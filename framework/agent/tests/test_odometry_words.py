"""The odometry line's words in the agent core (round 3 T3, ``mapnav_agent.tools``): the gate switched off (a patch) and every way of
offering the clause asks it; the gate as the code sets it (on since the owner's yes for test rows, docs/DECISIONS.md fw-40) admits
it; patched open, step's text holds the clause once, after any other clause; the words list and its
sha256; the line's numbers (each sign word, a rounded zero, the rounding at a half, the facing's wrap); the start sentence (with a
scale, without one, off the picture); and nothing of the other options' words moves."""
import pytest

import mapnav_agent.tools as T
from mapnav_toolkit.tracked_position import FromStart, Start

PICTURE = (800, 400)
# the list's sha256 as built (T3) and as approved for test rows (fw-40, which tests/test_owner_approvals.py holds to the code): a word
# that moves moves it, and this pin with it, and then the owner's yes is needed again
ODOMETRY_WORDS_SHA256 = "7ef0030eef5c6175ab7a844c0d6cb9bffc546944b5a1c9fbf0ff0011ebb749d9"
TRACKED_WORDS_SHA256 = "6034fd260f62d38236654385dfb06449b6a1769c20658668c1aa33e935b6b042"     # the tracked position's (fw-38), unchanged
GRAPH_WORDS_SHA256 = "d5c6d91c23e7448bbf0f23d602921f75d864af45c3c8211a2c2169a6d66d2ad8"       # the owned map's (fw-36), unchanged


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", True)


def test_switched_off_step_s_text_with_the_clause_is_refused_in_its_sentence(monkeypatch):
    """The switch turned off (a function's patch, as before fw-40): step_parts with the line refuses in the gate's one sentence,
    which says the words are switched off and names the switch and fw-40. Control: without the line, step's text is made."""
    monkeypatch.setattr(T, "ODOMETRY_WORDS_APPROVED", False)
    assert T.ODOMETRY_WORDS_APPROVED is False
    assert T.odometry_offer_problems() == [T.ODOMETRY_GATE]
    assert "are switched off" in T.ODOMETRY_GATE and "ODOMETRY_WORDS_APPROVED is False" in T.ODOMETRY_GATE
    assert "fw-40" in T.ODOMETRY_GATE
    with pytest.raises(ValueError) as refused:
        T.step_parts(5, 3, ("localize", "declare_unreachable"), PICTURE, odometry=True)
    assert str(refused.value) == T.ODOMETRY_GATE
    T.step_parts(5, 3, ("localize", "declare_unreachable"), PICTURE)                                # control
    assert T.ODOMETRY_GATE not in {text for _, text, _ in T.odometry_model_words()}


def test_by_default_the_gate_is_open_and_step_s_text_takes_the_clause():
    """Unpatched (the switch as the code sets it: the owner's yes for test rows, docs/DECISIONS.md fw-40): no problem is found, and
    step_parts with the line ends step's closing sentence with the clause, alone and after the tracked position's. The gate's text is
    no word a model reads (it is not in odometry_model_words)."""
    assert T.ODOMETRY_WORDS_APPROVED is True and T.odometry_offer_problems() == []
    after = T.step_parts(5, 3, ("localize", "declare_unreachable"), PICTURE, odometry=True)[1]
    assert T.ODOMETRY_STEP_CLAUSE + ". The camera views" in after
    both = T.step_parts(5, 3, ("at", "declare_unreachable"), PICTURE, odometry=True)[1]
    assert T.TRACKED_STEP_CLAUSE + T.ODOMETRY_STEP_CLAUSE + "." in both
    assert T.ODOMETRY_GATE not in {text for _, text, _ in T.odometry_model_words()}


def test_the_words_list_names_every_text_and_is_pinned_and_the_others_do_not_move():
    words = T.odometry_model_words()
    assert [name for name, _, _ in words] == [name for name, _ in T.ODOMETRY_WORDS]
    assert all(text == getattr(T, name) and where for name, text, where in words)
    assert T.odometry_model_words_sha256() == ODOMETRY_WORDS_SHA256
    assert T.tracked_model_words_sha256() == TRACKED_WORDS_SHA256
    assert T.graph_model_words_sha256() == GRAPH_WORDS_SHA256


@pytest.mark.parametrize("actions, graph, before_it", [
    (("localize", "declare_unreachable"), False, ""),
    (("at", "declare_unreachable"), False, T.TRACKED_STEP_CLAUSE),
    (("localize", "declare_unreachable"), True, T.MAP_STEP_CLAUSE),
    (("localize", "mark_way", "mark_place", "remark"), False, T.WORKING_MAP_LINES),
    ((), False, ""),
])
def test_step_s_text_ends_with_the_clause_after_any_other(opened, actions, graph, before_it):
    """The clause comes last, before the closing full stop, once; with it taken out the text is the text without the option, byte
    for byte."""
    before, after = T.step_parts(5, 3, actions, PICTURE, graph=graph, odometry=True)
    plain_before, plain_after = T.step_parts(5, 3, actions, PICTURE, graph=graph)
    assert before == plain_before and after.count(T.ODOMETRY_STEP_CLAUSE) == 1
    assert before_it + T.ODOMETRY_STEP_CLAUSE + ". The camera views" in after
    assert after.replace(T.ODOMETRY_STEP_CLAUSE, "") == plain_after


@pytest.mark.parametrize("pose, line", [
    (FromStart(3.0, 1.2, 90.0),
     "By the robot's own odometry, it is now 3.0 m ahead and 1.2 m to the right, measured from where the trip started (ahead is the way it first "
     "faced), facing 90 degrees clockwise from the way it first faced."),
    (FromStart(-2.25, -0.75, 180.4), "it is now 2.3 m behind and 0.8 m to the left, measured from where the trip started"),
    (FromStart(-0.04, -0.049, 0.0), "it is now 0.0 m ahead and 0.0 m to the right, measured from where"),               # a rounded zero
    (FromStart(-0.05, 0.05, 0.0), "it is now 0.1 m behind and 0.1 m to the right, measured from where"),               # a half, away from zero
    (FromStart(0.0, 0.0, 359.5), "facing 0 degrees clockwise"),                                            # 359.5 rounds to 360: 0
    (FromStart(0.0, 0.0, 359.4), "facing 359 degrees clockwise"),
    (FromStart(0.0, 0.0, 0.5), "facing 1 degrees clockwise"),
    (FromStart(12.349, -7.0, 45.0), "it is now 12.3 m ahead and 7.0 m to the left, measured from where"),
])
def test_the_line_is_the_numbers_with_their_words(pose, line):
    text = T.odometry_line(pose)
    assert line in text and "-" not in text.split("(")[0], text
    assert text.startswith("By the robot's own odometry, it is now ") and text.endswith(" degrees clockwise from the way it first faced.")


@pytest.mark.parametrize("start, sentence", [
    (Start((400.4, 219.5), 0.4, True),
     " By the position you gave, the trip started at [400, 220] on your map picture, and the way the robot first faced is 0 degrees "
     "clockwise from the top of the picture."),
    (Start((-12.5, 500.0), 270.0, False),
     " By the position you gave, the trip started at [-13, 500] on your map picture, and the way the robot first faced is 270 degrees "
     "clockwise from the top of the picture. That starting point is outside your map picture."),
    (Start(None, 359.6, None),
     " By the position you gave, the way the robot first faced is 0 degrees clockwise from the top of the picture."),
])
def test_the_start_sentence_with_a_scale_without_one_and_off_the_picture(start, sentence):
    assert T.odometry_start(start) == sentence
