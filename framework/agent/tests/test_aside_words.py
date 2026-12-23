"""Where a walk ended beside its straight line (clean round W4, ``mapnav_agent.tools``): on as the code sets it (``ASIDE_WORDS_ON``; the
words are the W4 report's, approved by the lead of the repair), step's closing sentence holds the clause once, after "whether a walk was blocked", only
for a harness that asks for it (``aside``); switched off (a patch), step's text and a walk's entry are the words before W4; the offset
is the odometry's displacement across the heading the walk set out on, positive to the right, from ``ASIDE_MIN_M``; the words list and
its sha256."""
import math
from types import SimpleNamespace

import pytest

import mapnav_agent.tools as T

PICTURE = (800, 400)
# the list's sha256 as drafted (W4): a word that moves moves it, and this pin with it; the owner's yes names it
ASIDE_WORDS_SHA256 = "f4da7c8eaed6c6af2f63489377081bd6814b684fcab7cc37eb98f97519685329"
BLOCKED = "the meters walked or degrees turned and whether a walk was blocked"


def pose(x, y, yaw_deg):
    return SimpleNamespace(x_m=x, y_m=y, yaw_rad=math.radians(yaw_deg))


def test_on_the_clause_follows_whether_a_walk_was_blocked_once_and_only_when_asked_for():
    assert T.ASIDE_WORDS_ON is True                                         # as the code sets it: no patch
    plain_before, plain_after = T.step_parts(20, 3, ("localize", "declare_unreachable"), PICTURE)
    before, after = T.step_parts(20, 3, ("localize", "declare_unreachable"), PICTURE, aside=True)
    assert before == plain_before and after == plain_after.replace(BLOCKED, BLOCKED + T.aside_clause())
    assert after.count(T.aside_clause()) == 1 and T.aside_clause() not in plain_after
    assert (BLOCKED + " and, for a walk that ended 0.5 m or more to the side of its straight line, how far to the side (aside_m, by the "
            "robot's own odometry: positive to the right, negative to the left), then whether the episode is over") in after
    odometry = T.step_parts(20, 3, ("localize",), PICTURE, odometry=True, aside=True)[1]          # beside another option's clause
    assert T.aside_clause() + ", then whether the episode is over" + T.ODOMETRY_STEP_CLAUSE + "." in odometry


def test_control_switched_off_step_s_text_and_a_walk_s_entry_are_as_before(monkeypatch):
    monkeypatch.setattr(T, "ASIDE_WORDS_ON", False)
    assert T.aside_clause() == ""
    assert T.step_parts(20, 3, ("localize", "declare_unreachable"), PICTURE, aside=True) == \
        T.step_parts(20, 3, ("localize", "declare_unreachable"), PICTURE)
    assert T.aside_m(pose(0, 0, 0), pose(5, -3, 0)) is None


@pytest.mark.parametrize("start, end, aside", [
    (pose(0, 0, 0), pose(5, -1.2, 0), 1.2),           # facing +x: -y is its right
    (pose(0, 0, 0), pose(5, 1.26, 0), -1.3),          # +y its left, to one decimal
    (pose(1, 2, 90), pose(2.5, 7, 90), 1.5),          # facing +y: +x is its right
    (pose(0, 0, 180), pose(-5, 0.7, 180), 0.7),       # facing -x: +y is its right
    (pose(0, 0, 0), pose(5, -0.49, 0), None),         # under ASIDE_MIN_M: nothing
    (pose(0, 0, 0), pose(5, -0.46, 0), None),         # under it, though it rounds to 0.5: nothing
    (pose(0, 0, 0), pose(5, 0.0, 0), None),           # straight on
    (None, pose(5, -2, 0), None)])                    # no odometry before the walk: nothing
def test_the_offset_is_the_displacement_across_the_heading_the_walk_set_out_on(start, end, aside):
    assert T.aside_m(start, end) == aside


def test_the_heading_at_the_walk_s_end_is_not_read():
    """A walk that turned on its way (a sidestep's turn back left undone) is judged by where it ended against the line it set out on."""
    assert T.aside_m(pose(0, 0, 0), pose(5, -1.2, 40)) == T.aside_m(pose(0, 0, 0), pose(5, -1.2, -10)) == 1.2


def test_the_words_list_and_its_sha256():
    words = T.aside_model_words()
    assert [name for name, _, _ in words] == ["ASIDE_STEP_CLAUSE", "ASIDE_KEY"]
    assert words[0][1] == T.ASIDE_STEP_CLAUSE.format(min="0.5") and words[1][1] == "aside_m" == T.ASIDE_KEY
    assert T.aside_model_words_sha256() == ASIDE_WORDS_SHA256
    assert T.ASIDE_MIN_M == 0.5
