"""A full comparison run on a seat client other than the one its harness captured the seat's wire on is refused before the run
folder exists (SEAT_CLIENT_UNPINNED, MAINTAINING.md 9.8, 9.9): what that client adds of its own to the model's requests was never
held to the seat's closed list. A diagnostic run is warned and goes ahead, and ``./mapnav doctor`` reports it. No model is reached:
every client is a stand-in script that answers ``--version`` only (test_seat_client_minimum.stand_in_client)."""
import re

import pytest

from mapnav_agent.config import client_wire_problems
from mapnav_runner import designs, doctor, episode, machine as machine_mod

from test_seat_client_minimum import EPISODE, OPUS, stand_in_client


class FakeRole:
    name, cli = "navigator", True


class FakeDesign:
    """A harness whose contract captured its seat's wire on 2.1.321, mip_nav's kind."""
    name = "fake"
    roles = (FakeRole(),)

    def __init__(self, wire):
        self.contract = {"seats": {"claude": "mip:cc", "*": "mip:mini"}, "seat_client_wire": wire, "seat_clients": {}}


WIRE = {"mip:cc": {"version": "2.1.321", "models": ["claude-opus-5-5"]}}


def test_a_contract_s_wire_names_a_client_seat_and_a_version():
    assert client_wire_problems(WIRE) == []                                                    # control
    assert "is not a registered seat that runs a client" in client_wire_problems({"mip:mini": WIRE["mip:cc"]})[0]
    assert "is not a dotted version" in client_wire_problems({"mip:cc": {"version": "latest", "models": ["m"]}})[0]
    assert "models is a non-empty list" in client_wire_problems({"mip:cc": {"version": "2.1.321", "models": "m"}})[0]
    assert "an object {version, models}" in client_wire_problems({"mip:cc": "2.1.321"})[0]
    assert "is an object" in client_wire_problems(["mip:cc"])[0]


def test_a_comparison_run_on_another_client_is_refused_naming_both_versions_and_the_re_pin(tmp_path):
    pinned = stand_in_client(tmp_path / "pinned", "2.1.321 (Claude Code)")
    other = stand_in_client(tmp_path / "other", "2.1.322 (Claude Code)")
    rows = episode.check_client_wire(FakeDesign(WIRE), OPUS, {"navigator": pinned}, "comparison")          # control
    assert rows == [{"role": "navigator", "seat": "mip:cc", "model": "claude-opus-5-5", "captured_on": "2.1.321",
                     "captured_models": ["claude-opus-5-5"], "path": pinned, "version": "2.1.321", "ok": True}]
    with pytest.raises(episode.Refused) as refused:
        episode.check_client_wire(FakeDesign(WIRE), OPUS, {"navigator": other}, "comparison")
    words = str(refused.value)
    assert words.startswith(f"{episode.SEAT_CLIENT_UNPINNED}: the navigator role's seat mip:cc runs {other}, which is version 2.1.322")
    assert "captured on version 2.1.321" in words and "MAINTAINING.md 9.9" in words and "--purpose diagnostic" in words


@pytest.mark.parametrize("answer", ["2.1.3210 (Claude Code)", "2.1.321.1 (Claude Code)", "12.1.321 (Claude Code)", "2.1.32 (Claude Code)"])
def test_the_version_is_compared_whole(tmp_path, answer):
    near = stand_in_client(tmp_path / "near", answer)
    with pytest.raises(episode.Refused, match="SEAT_CLIENT_UNPINNED: .*which is version "):
        episode.check_client_wire(FakeDesign(WIRE), OPUS, {"navigator": near}, "comparison")


@pytest.mark.parametrize("model", ["claude-sonnet-5", "claude-opus-5-5-20261101", "claude-opus-5"])
def test_a_comparison_run_on_a_model_the_wire_was_not_captured_for_is_refused_and_a_diagnostic_one_warned(tmp_path, model):
    """The environment message names the model (client_text.MODEL_LINES): a model the wire was not captured for, a dated variant
    included, was never held to the list; a diagnostic run is warned and goes ahead."""
    pinned = stand_in_client(tmp_path / "pinned", "2.1.321 (Claude Code)")
    other = {"navigator": {"backend": "claude", "model": model, "effort": None}}
    with pytest.raises(episode.Refused, match=f"SEAT_CLIENT_UNPINNED: the navigator role's model {re.escape(model)} is not one "):
        episode.check_client_wire(FakeDesign(WIRE), other, {"navigator": pinned}, "comparison")
    said = []
    assert episode.check_client_wire(FakeDesign(WIRE), other, {"navigator": pinned}, "diagnostic", warn=said.append)[0]["ok"] is False
    assert said and "is not one fake's wire on mip:cc was captured for (claude-opus-5-5)" in said[0]


def test_a_client_that_names_no_version_is_refused_and_a_diagnostic_run_is_warned_and_goes_ahead(tmp_path):
    silent = stand_in_client(tmp_path / "silent", "no version here")
    with pytest.raises(episode.Refused, match="SEAT_CLIENT_UNPINNED: .* answered no version"):
        episode.check_client_wire(FakeDesign(WIRE), OPUS, {"navigator": silent}, "comparison")
    other = stand_in_client(tmp_path / "other", "2.1.322 (Claude Code)")
    said = []
    rows = episode.check_client_wire(FakeDesign(WIRE), OPUS, {"navigator": other}, "diagnostic", warn=said.append)
    assert rows[0]["ok"] is False and rows[0]["version"] == "2.1.322"
    assert len(said) == 1 and said[0].startswith("warning: SEAT_CLIENT_UNPINNED: ")


def test_a_harness_that_captured_no_wire_is_not_probed():
    assert episode.check_client_wire(FakeDesign({}), OPUS, {"navigator": "x"}, "comparison",
                                     probe=lambda path: pytest.fail("probed")) == []


def test_mip_nav_declares_the_version_and_the_models_its_closed_list_was_read_on():
    from mip_nav.client_text import CAPTURED_ON, MODEL_LINES
    from mip_nav.trip import CC_CLI_PIN
    assert designs.get("mip_nav").contract["seat_client_wire"] == {"mip:cc": {"version": CAPTURED_ON, "models": list(MODEL_LINES)}}
    assert CAPTURED_ON == CC_CLI_PIN == "2.1.339" and list(MODEL_LINES) == ["claude-opus-5-5", "claude-sonnet-5-5"]


def test_a_mip_nav_comparison_check_refuses_another_client(tmp_path):
    """On mip_nav's real contract: its pinned CLI's version (2.1.339, O106) passes; another is refused, the SDK's bundled 2.1.321 too."""
    contract = designs.get("mip_nav")
    pinned = stand_in_client(tmp_path / "pinned", "2.1.339 (Claude Code)")
    bundled = stand_in_client(tmp_path / "bundled", "2.1.321 (Claude Code)")
    other = stand_in_client(tmp_path / "other", "2.1.323 (Claude Code)")
    models = {"navigator": {"backend": "claude", "model": "claude-opus-5-5", "effort": None}}
    assert episode.check_client_wire(contract, models, {"navigator": pinned}, "comparison")[0]["ok"] is True
    with pytest.raises(episode.Refused, match="SEAT_CLIENT_UNPINNED: .*2.1.321.*captured on version 2.1.339"):
        episode.check_client_wire(contract, models, {"navigator": bundled}, "comparison")
    with pytest.raises(episode.Refused, match="SEAT_CLIENT_UNPINNED: .*2.1.323.*captured on version 2.1.339"):
        episode.check_client_wire(contract, models, {"navigator": other}, "comparison")


def test_doctor_reports_each_seat_client_against_the_version_its_wire_was_captured_on(tmp_path):
    pinned = stand_in_client(tmp_path / "pinned", "2.1.321 (Claude Code)")
    other = stand_in_client(tmp_path / "other", "2.1.322 (Claude Code)")
    for client, status in ((pinned, "ok"), (other, "warn")):
        m = machine_mod.Machine(experiments=tmp_path / "experiments", cli={"claude": client})
        [check] = doctor.seat_wire_checks(m, found={"fake": FakeDesign(WIRE)})
        assert check.check == "seat wire fake mip:cc" and check.status == status
        if status == "warn":
            assert "2.1.322" in check.detail and "captured on 2.1.321" in check.detail and "SEAT_CLIENT_UNPINNED" in check.detail
            assert "MAINTAINING.md 9.9" in check.fix


def test_a_mip_nav_comparison_run_on_another_client_is_refused_by_execute_before_its_folder_exists(tmp_path, built_inputs, monkeypatch):
    """Through the runner's own execute on mip_nav's real contract, a comparison run: the pinned client passes the wire check (control:
    the run goes on to the next check, here a sentinel before any folder); another version is refused with no run folder; a
    diagnostic run on it is warned and goes on. The clean-checkout check is the worktree's, stood in for here."""
    from test_seat_client_minimum import _mip_spec
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    trial = m.experiments / "runs" / "mip_nav" / "r1"
    pinned = stand_in_client(tmp_path / "pinned", "2.1.339 (Claude Code)")
    other = stand_in_client(tmp_path / "other", "2.1.322 (Claude Code)")

    def sentinel(*args, **kwargs):
        raise episode.Refused("SENTINEL: past the client checks")
    monkeypatch.setattr(episode, "machine_problems", sentinel)
    monkeypatch.setattr(episode, "worktree_problem", lambda state: None)

    def comparison(executable):
        spec = _mip_spec(m, executable)
        import dataclasses
        return dataclasses.replace(spec, purpose="comparison")
    with pytest.raises(episode.Refused, match="SENTINEL"):                                         # control
        episode.execute(comparison(pinned), m, allow_model_calls=True, inputs_root=built_inputs)
    with pytest.raises(episode.Refused) as refused:
        episode.execute(comparison(other), m, allow_model_calls=True, inputs_root=built_inputs)
    assert str(refused.value).startswith("SEAT_CLIENT_UNPINNED: ") and "2.1.322" in str(refused.value)
    assert not trial.exists()
    with pytest.raises(episode.Refused, match="SENTINEL"):
        episode.execute(_mip_spec(m, other), m, allow_model_calls=True, inputs_root=built_inputs)
