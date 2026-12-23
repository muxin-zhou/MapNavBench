"""The trip rules in the agent core (round 3 T22, ``mapnav_agent.tools``): its texts, exactly as built, with no number in them; the
words list, whole and pinned by its sha256; the gate as the code sets it (closed: nobody has approved the words) refuses, a patch opens
it, and it is read at each call; the refused step's end, with and without a full stop before it; and nothing of the other options'
words moves."""
import re

import pytest

import mapnav_agent.tools as T

# the list's sha256 as built: 3 texts, not approved; a word that moves moves it, and this pin with it
TRIP_RULES_WORDS_SHA256 = "6dc6f8d3f7ae6477b45b1417e36b85e98eb3c189e8676cb28e03a7ddb9d70a66"
MAP_GAP_WORDS_SHA256 = "6bf3a350828cd3e4a2f15ab0d8934f1ae9fb63f9cfecc863e3c2ae7d13047fc2"       # fw-47's, unchanged
ARRIVAL_MARK_WORDS_SHA256 = "ca70eb59f65365aad13500a44c679c3188f6eae9446627222e363c09fd40033b"   # fw-45's, unchanged
GO_TO_WORDS_SHA256 = "914ddf88eeeff723b6cf541eeccd66ad6d6d68577c38bef9f9d51b198c586945"          # fw-42's, unchanged
GRAPH_WORDS_SHA256 = "d5c6d91c23e7448bbf0f23d602921f75d864af45c3c8211a2c2169a6d66d2ad8"          # fw-36's, unchanged
TRACKED_WORDS_SHA256 = "6034fd260f62d38236654385dfb06449b6a1769c20658668c1aa33e935b6b042"        # fw-38's, unchanged
ODOMETRY_WORDS_SHA256 = "7ef0030eef5c6175ab7a844c0d6cb9bffc546944b5a1c9fbf0ff0011ebb749d9"       # fw-40's, unchanged


@pytest.fixture
def opened(monkeypatch):
    monkeypatch.setattr(T, "TRIP_RULES_WORDS_APPROVED", True)


def test_the_texts_are_as_built_and_state_no_number():
    """The rule line is a line of the briefing's rules ("- " first, one line) and states no number: no factor, no metres, no margin
    (the owner, 17 Nov 2026: "don't say a exact amount"); the refused step's sentence and its full stop are as built."""
    assert T.TRIP_RULES_LINE == (
        "- There is a limit on how far the robot may walk in total. It depends on the true length of the shortest route from the start "
        "to the destination: the farther the destination, the more the robot may walk. When the limit is reached the episode ends, "
        "without an arrival. The episode ends too when the robot goes too far outside the area of this task.")
    assert T.TRIP_RULES_NOTHING_DONE == " Nothing in this step was done." and T.TRIP_RULES_FULL_STOP == "."
    assert T.TRIP_RULES_LINE.startswith("- ") and "\n" not in T.TRIP_RULES_LINE
    for _, text, _ in T.trip_rules_model_words():
        assert not re.search(r"\d", text), text
        assert not re.search(r"\b(twice|double|half|meters?|metres?)\b", text, re.IGNORECASE), text


def test_by_default_the_gate_is_closed_and_a_patch_opens_it_read_at_each_call(monkeypatch):
    """Unpatched (the switch as the code sets it): closed, in its one sentence, which says the words are switched off and names the
    switch. Control: patched open in the same process, no problem; closed again, the problem again (read at each call). The gate's
    text is no word a model reads."""
    assert T.TRIP_RULES_WORDS_APPROVED is False and T.trip_rules_offer_problems() == [T.TRIP_RULES_GATE]
    assert "are switched off" in T.TRIP_RULES_GATE and "TRIP_RULES_WORDS_APPROVED is False" in T.TRIP_RULES_GATE
    assert T.TRIP_RULES_GATE.count(". ") == 0 and not T.TRIP_RULES_GATE.endswith(".")       # one sentence, as every gate's
    monkeypatch.setattr(T, "TRIP_RULES_WORDS_APPROVED", True)
    assert T.trip_rules_offer_problems() == []
    monkeypatch.setattr(T, "TRIP_RULES_WORDS_APPROVED", False)
    assert T.trip_rules_offer_problems() == [T.TRIP_RULES_GATE]
    assert T.TRIP_RULES_GATE not in {text for _, text, _ in T.trip_rules_model_words()}


def test_the_refused_step_s_end_puts_a_full_stop_only_where_none_is(opened):
    """After words with no full stop: a full stop, then the sentence; after words that end with one: the sentence alone. Closed, the
    end refuses (ValueError in the gate's sentence)."""
    assert T.trip_rules_refusal_end("actions[1]: walk takes meters, 0 < m <= 20") == ". Nothing in this step was done."
    assert T.trip_rules_refusal_end("The episode goes on.") == " Nothing in this step was done."


def test_closed_the_refused_step_s_end_is_refused():
    with pytest.raises(ValueError) as refused:
        T.trip_rules_refusal_end("actions[0]: x")
    assert str(refused.value) == T.TRIP_RULES_GATE


def test_the_words_list_is_whole_and_pinned_and_nothing_else_moves():
    """trip_rules_model_words: the three texts, each with where it is sent and under which value; its sha256 pinned. The other
    options' lists keep their sha256."""
    words = T.trip_rules_model_words()
    assert [name for name, _, _ in words] == ["TRIP_RULES_LINE", "TRIP_RULES_FULL_STOP", "TRIP_RULES_NOTHING_DONE"]
    assert all(text == getattr(T, name) and where.endswith("under trip_rules told") for name, text, where in words)
    assert T.trip_rules_model_words_sha256() == TRIP_RULES_WORDS_SHA256
    assert T.map_gap_model_words_sha256() == MAP_GAP_WORDS_SHA256
    assert T.arrival_mark_model_words_sha256() == ARRIVAL_MARK_WORDS_SHA256
    assert T.go_to_model_words_sha256() == GO_TO_WORDS_SHA256
    assert T.graph_model_words_sha256() == GRAPH_WORDS_SHA256
    assert T.tracked_model_words_sha256() == TRACKED_WORDS_SHA256
    assert T.odometry_model_words_sha256() == ODOMETRY_WORDS_SHA256


@pytest.mark.parametrize("name", ["TRIP_RULES_LINE", "TRIP_RULES_FULL_STOP", "TRIP_RULES_NOTHING_DONE"])
def test_a_word_changed_moves_the_sha256(monkeypatch, name):
    """A word of any text changed without the list's pin: the sha256 moves. Control: unchanged, it holds."""
    assert T.trip_rules_model_words_sha256() == TRIP_RULES_WORDS_SHA256
    monkeypatch.setattr(T, name, getattr(T, name) + "x")
    assert T.trip_rules_model_words_sha256() != TRIP_RULES_WORDS_SHA256
