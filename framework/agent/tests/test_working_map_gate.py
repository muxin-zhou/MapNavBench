"""The working map's gate (P30, MAINTAINING 4.18 and 9.3): the map as a list (``mapnav_toolkit.working_map_words``) is new
text a model reads; the owner approved it for test rows (docs/DECISIONS.md fw-35), so ``WORKING_MAP_WORDS_APPROVED`` is
True, and it stays a switch: its one question, ``working_map_offer_problems``, reads the flag at each call and, while it
is off, names the reason; a test turns it off only by patching the flag in its own process (no environment variable and
no option opens it then)."""
import pytest

from mapnav_agent import tools as T


@pytest.fixture
def switched_off(monkeypatch):
    """The list's switch off in this process alone (a function's patch), as it was before fw-35."""
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", False)


def test_the_working_map_gate_is_open_since_fw_35_and_switched_off_says_why(monkeypatch):
    assert T.WORKING_MAP_WORDS_APPROVED is True           # the owner's yes for test rows, docs/DECISIONS.md fw-35
    assert T.working_map_offer_problems() == []
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", False)
    assert T.working_map_offer_problems() == [T.WORKING_MAP_GATE]
    assert "are switched off" in T.WORKING_MAP_GATE and "WORKING_MAP_WORDS_APPROVED is False" in T.WORKING_MAP_GATE
    assert "fw-35" in T.WORKING_MAP_GATE
    assert T.model_offer_problems(("localize", "declare_unreachable")) == []     # the list's switch is asked by working_map_offer_problems alone


def test_the_gate_reads_the_flag_at_each_call(monkeypatch):
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", True)
    assert T.working_map_offer_problems() == []
    monkeypatch.setattr(T, "WORKING_MAP_WORDS_APPROVED", False)
    assert T.working_map_offer_problems() == [T.WORKING_MAP_GATE]


def test_switched_off_no_environment_variable_opens_it(monkeypatch, switched_off):
    for name in ("WORKING_MAP_WORDS_APPROVED", "MAPNAV_WORKING_MAP_WORDS_APPROVED", "MAPNAV_WORKING_MAP"):
        monkeypatch.setenv(name, "1")
    assert T.working_map_offer_problems() == [T.WORKING_MAP_GATE]
