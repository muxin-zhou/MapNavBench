"""The map gap in the agent core (round 3 T12, ``mapnav_agent.tools``): its two texts, exactly as drafted; the words list, whole and
pinned by its sha256; the gate switched off (a patch) refuses, the gate as the code sets it (on since the owner's yes for test rows,
docs/DECISIONS.md fw-47) admits, and it is read at each call; and nothing of the other options' words moves."""
import pytest

import mapnav_agent.tools as T

# the list's sha256 as built: 2 texts, as approved for test rows (fw-47, which tests/test_owner_approvals.py holds to the code): a word
# that moves moves it, and this pin with it, and then the owner's yes is needed again
MAP_GAP_WORDS_SHA256 = "6bf3a350828cd3e4a2f15ab0d8934f1ae9fb63f9cfecc863e3c2ae7d13047fc2"
ARRIVAL_MARK_WORDS_SHA256 = "ca70eb59f65365aad13500a44c679c3188f6eae9446627222e363c09fd40033b"   # fw-45's, unchanged
GO_TO_WORDS_SHA256 = "914ddf88eeeff723b6cf541eeccd66ad6d6d68577c38bef9f9d51b198c586945"     # go_to's (fw-42), unchanged
GRAPH_WORDS_SHA256 = "d5c6d91c23e7448bbf0f23d602921f75d864af45c3c8211a2c2169a6d66d2ad8"     # the owned map's (fw-36), unchanged
TRACKED_WORDS_SHA256 = "6034fd260f62d38236654385dfb06449b6a1769c20658668c1aa33e935b6b042"   # the tracked position's (fw-38), unchanged
ODOMETRY_WORDS_SHA256 = "7ef0030eef5c6175ab7a844c0d6cb9bffc546944b5a1c9fbf0ff0011ebb749d9"  # the odometry line's (fw-40), unchanged


def test_the_two_texts_are_the_drafts_word_for_word():
    """The gap sentence states a possibility and gives no instruction; the reading's words name the graph a reading made from the
    picture alone, and end with a colon, as the line they replace does."""
    assert T.MAP_GAP_SENTENCE == ("The map may differ from the place: it may not be to scale, and things on it may be missing, "
                                  "misplaced or changed.")
    assert T.MAP_GAP_READING == "this is a reading of your map, made from the picture alone; it may be wrong where the map is unclear:"
    assert "\n" not in T.MAP_GAP_SENTENCE + T.MAP_GAP_READING and T.MAP_GAP_READING.endswith(":")


def test_switched_off_the_gate_refuses_in_its_sentence_and_is_read_at_each_call(monkeypatch):
    """The switch turned off (a patch of the module's flag, as before fw-47): the gate's one sentence, which says the words are
    switched off and names the switch and fw-47; turned on again in the same process, no problem (so the flag is read at each call).
    The gate's text is no word a model reads (not in the list)."""
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", False)
    assert T.MAP_GAP_WORDS_APPROVED is False and T.map_gap_offer_problems() == [T.MAP_GAP_GATE]
    assert "are switched off" in T.MAP_GAP_GATE and "MAP_GAP_WORDS_APPROVED is False" in T.MAP_GAP_GATE
    assert "fw-47" in T.MAP_GAP_GATE
    assert T.MAP_GAP_GATE.count(". ") == 0 and not T.MAP_GAP_GATE.endswith(".")          # one sentence, as every gate's
    monkeypatch.setattr(T, "MAP_GAP_WORDS_APPROVED", True)
    assert T.map_gap_offer_problems() == []                                                 # control: the same call, on
    assert T.MAP_GAP_GATE not in {text for _, text, _ in T.map_gap_model_words()}


def test_by_default_the_gate_is_open():
    """Unpatched (the switch as the code sets it: the owner's yes for test rows, docs/DECISIONS.md fw-47): no problem is found. The
    gate's text is no word a model reads (it is not in the list)."""
    assert T.MAP_GAP_WORDS_APPROVED is True and T.map_gap_offer_problems() == []
    assert T.MAP_GAP_GATE not in {text for _, text, _ in T.map_gap_model_words()}


def test_the_words_list_is_whole_and_pinned_and_nothing_else_moves():
    """map_gap_model_words: both texts, each with where it is sent and under which value; its sha256 pinned. The other options' lists
    keep their sha256 (the arrival mark's at fw-45's ca70eb59...)."""
    words = T.map_gap_model_words()
    assert [name for name, _, _ in words] == ["MAP_GAP_SENTENCE", "MAP_GAP_READING"]
    assert all(text == getattr(T, name) and where for name, text, where in words)
    assert "stated and stated_reading" in words[0][2] and words[1][2].endswith("under map_gap stated_reading")
    assert T.map_gap_model_words_sha256() == MAP_GAP_WORDS_SHA256
    assert T.arrival_mark_model_words_sha256() == ARRIVAL_MARK_WORDS_SHA256
    assert T.go_to_model_words_sha256() == GO_TO_WORDS_SHA256
    assert T.graph_model_words_sha256() == GRAPH_WORDS_SHA256
    assert T.tracked_model_words_sha256() == TRACKED_WORDS_SHA256
    assert T.odometry_model_words_sha256() == ODOMETRY_WORDS_SHA256


@pytest.mark.parametrize("name", ["MAP_GAP_SENTENCE", "MAP_GAP_READING"])
def test_a_word_changed_moves_the_sha256(monkeypatch, name):
    """A word of either text changed without the list's pin: the sha256 moves (so the pin above fails). Control: unchanged, it holds."""
    assert T.map_gap_model_words_sha256() == MAP_GAP_WORDS_SHA256
    monkeypatch.setattr(T, name, getattr(T, name).replace("map", "plan", 1))
    assert T.map_gap_model_words_sha256() != MAP_GAP_WORDS_SHA256
