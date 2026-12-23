"""J1: a seat client older than the least version its harness declares for the role's model is refused before the
run folder exists (SEAT_CLIENT_TOO_OLD), and ``./mapnav doctor`` reports it. The API refused the Claude Code CLI then
bundled in MIP's SDK (2.1.191) for claude-opus-5-5 on the first paid mip_nav trip of 10 Nov 2026, with no token
produced. No model is reached here: every client is a stand-in script that answers ``--version`` only."""
import dataclasses
import os
import subprocess
from pathlib import Path

import pytest

from mapnav_agent.config import client_minimums_problems, version_parts
from mapnav_runner import designs, doctor, episode, machine as machine_mod

EPISODE = "area_C-L2-dev-0029"
MIP_ROOT = Path(__file__).resolve().parents[3] / "harnesses" / "ours" / "mip_nav"


def stand_in_client(folder: Path, answer: str) -> str:
    """A client that prints ``answer`` to ``--version`` and fails anything else (it never reaches a model)."""
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / "claude"
    path.write_text("#!/bin/sh\nif [ \"$1\" = \"--version\" ]; then echo '" + answer + "'; exit 0; fi\n"
                    "echo 'stand-in client: no model here' >&2; exit 3\n")
    path.chmod(0o755)
    return str(path)


@dataclasses.dataclass(frozen=True)
class FakeRole:
    name: str
    cli: bool = True


class FakeDesign:
    """A harness whose contract declares mip_nav's kind of minimum, on its own seat."""
    name = "fake"
    roles = (FakeRole("navigator"),)

    def __init__(self, minimums, seat_clients=None):
        self.contract = {"seats": {"claude": "mip:cc", "*": "mip:mini"}, "seat_client_minimums": minimums,
                         "seat_clients": seat_clients or {}}


MINIMUM = {"mip:cc": {"claude-opus-5-5": "2.1.280"}}
OPUS = {"navigator": {"backend": "claude", "model": "claude-opus-5-5", "effort": None}}


def test_versions_compare_part_by_part():
    assert version_parts("2.1.191") < version_parts("2.1.280") <= version_parts("2.1.280") < version_parts("2.1.321")
    assert version_parts("2.10.0") > version_parts("2.9.999") and version_parts("2.1") == version_parts("2.1.0")
    with pytest.raises(ValueError, match="not a dotted version"):
        version_parts("2.1.x")


def test_a_contract_s_minimums_name_a_client_seat_a_model_and_a_version():
    assert client_minimums_problems(MINIMUM) == []                                             # control
    assert "is not a registered seat that runs a client" in client_minimums_problems({"mip:mini": {"m": "1"}})[0]
    assert "not a model id and a dotted version" in client_minimums_problems({"mip:cc": {"m": "latest"}})[0]


def test_an_old_client_is_refused_with_the_version_found_the_minimum_and_the_fix(tmp_path):
    old = stand_in_client(tmp_path / "old", "2.1.191 (Claude Code)")
    new = stand_in_client(tmp_path / "new", "2.1.321 (Claude Code)")
    rows = episode.check_client_minimums(FakeDesign(MINIMUM), OPUS, {"navigator": new})              # control
    assert rows == [{"role": "navigator", "seat": "mip:cc", "model": "claude-opus-5-5", "minimum": "2.1.280",
                     "path": new, "version": "2.1.321", "ok": True}]
    with pytest.raises(episode.Refused) as refused:
        episode.check_client_minimums(FakeDesign(MINIMUM), OPUS, {"navigator": old})
    words = str(refused.value)
    assert words.startswith("SEAT_CLIENT_TOO_OLD: the navigator role's seat mip:cc runs a client too old for "
                            "claude-opus-5-5, which needs version 2.1.280 or newer")
    assert f"{old} is version 2.1.191" in words
    assert "run scripts/setup.sh" in words and "--executable navigator=PATH" in words
    exact = stand_in_client(tmp_path / "exact", "2.1.280")                       # the minimum itself is served
    assert episode.check_client_minimums(FakeDesign(MINIMUM), OPUS, {"navigator": exact})[0]["ok"] is True


def test_the_contract_s_seat_client_is_checked_when_the_run_hands_none(tmp_path):
    """The seat's own client (mip_nav's bundled CLI, ``seat_clients``) is the one checked when no --executable is given."""
    old = stand_in_client(tmp_path / "bundled", "2.1.191 (Claude Code)")
    with pytest.raises(episode.Refused, match=f"SEAT_CLIENT_TOO_OLD: .*{old} is version 2.1.191"):
        episode.check_client_minimums(FakeDesign(MINIMUM, {"mip:cc": old}), OPUS, {"navigator": ""})


def test_a_client_that_names_no_version_is_refused_not_passed(tmp_path):
    mute = stand_in_client(tmp_path / "mute", "Claude Code")
    with pytest.raises(episode.Refused, match="SEAT_CLIENT_TOO_OLD: .* answered no version"):
        episode.check_client_minimums(FakeDesign(MINIMUM), OPUS, {"navigator": mute})
    gone = str(tmp_path / "gone" / "claude")
    with pytest.raises(episode.Refused, match="SEAT_CLIENT_TOO_OLD: .* answered no version"):
        episode.check_client_minimums(FakeDesign(MINIMUM), OPUS, {"navigator": gone})


@pytest.mark.parametrize("model", ["claude-opus-5-5-20261101", "claude-opus-5-5[1m]"])
def test_a_dated_or_suffixed_id_of_a_declared_model_is_checked_too(tmp_path, model):
    """A run naming a variant of the declared id gets that id's minimum and is refused on an old client; an id that
    only shares the declared one's first characters (no separator) gets none (the control: not probed)."""
    old = stand_in_client(tmp_path / "old", "2.1.191 (Claude Code)")
    variant = {"navigator": {"backend": "claude", "model": model, "effort": None}}
    with pytest.raises(episode.Refused) as caught:
        episode.check_client_minimums(FakeDesign(MINIMUM), variant, {"navigator": old})
    assert "SEAT_CLIENT_TOO_OLD" in str(caught.value) and "2.1.280" in str(caught.value)
    other = {"navigator": {"backend": "claude", "model": "claude-opus-5-50", "effort": None}}
    assert episode.check_client_minimums(FakeDesign(MINIMUM), other, {"navigator": old},
                                         probe=lambda p: pytest.fail("probed")) == []


def test_a_model_with_no_declared_minimum_and_a_harness_with_none_are_not_probed(tmp_path):
    asked = []
    other = {"navigator": {"backend": "claude", "model": "claude-sonnet-5", "effort": None}}
    assert episode.check_client_minimums(FakeDesign(MINIMUM), other, {"navigator": "x"},
                                         probe=lambda p: asked.append(p)) == []
    assert episode.check_client_minimums(FakeDesign({}), OPUS, {"navigator": "x"},
                                         probe=lambda p: asked.append(p)) == [] and asked == []


def test_mip_nav_declares_the_minimum_the_api_named():
    contract = designs.get("mip_nav").contract
    assert contract["seat_client_minimums"] == {"mip:cc": {"claude-opus-5-5": "2.1.280"}}


def _mip_spec(m, executable, options=None):
    return episode.make_spec("mip_nav", EPISODE, m, purpose="diagnostic", mode="full", run_name="r1", sim="kinematic",
                             setting="U", options=options or {},
                             models={"navigator": {"model": "claude-opus-5-5"}},
                             executables={"navigator": executable})


def test_a_mip_nav_full_run_on_an_old_client_is_refused_before_its_folder_exists(tmp_path, built_inputs,
                                                                                monkeypatch):
    """Through the runner's own execute on mip_nav's real contract: the old client is refused with no run folder;
    the new one passes the check (control: the run goes on to the next check, here stopped by a sentinel before any
    folder, so no trip starts); a free cell (MIP's scripted endpoint, no model) is not held to a model's minimum."""
    m = machine_mod.Machine(experiments=tmp_path / "experiments")
    trial = m.experiments / "runs" / "mip_nav" / "r1"
    old = stand_in_client(tmp_path / "old", "2.1.191 (Claude Code)")
    new = stand_in_client(tmp_path / "new", "2.1.321 (Claude Code)")

    def sentinel(*args, **kwargs):
        raise episode.Refused("SENTINEL: past the client check")
    monkeypatch.setattr(episode, "machine_problems", sentinel)
    with pytest.raises(episode.Refused, match="SENTINEL"):                                         # control
        episode.execute(_mip_spec(m, new), m, allow_model_calls=True, inputs_root=built_inputs)
    with pytest.raises(episode.Refused) as refused:
        episode.execute(_mip_spec(m, old), m, allow_model_calls=True, inputs_root=built_inputs)
    assert str(refused.value).startswith("SEAT_CLIENT_TOO_OLD: the navigator role's seat mip:cc runs a client too old")
    assert f"{old} is version 2.1.191" in str(refused.value)
    assert not trial.exists()
    with pytest.raises(episode.Refused, match="SENTINEL"):          # a free cell calls no model: no minimum applies
        episode.execute(_mip_spec(m, old, {"cell": "map2world_free_walk"}), m, allow_model_calls=True,
                        inputs_root=built_inputs)


def test_doctor_reports_each_seat_client_against_its_minimum(tmp_path):
    old = stand_in_client(tmp_path / "old", "2.1.191 (Claude Code)")
    new = stand_in_client(tmp_path / "new", "2.1.321 (Claude Code)")
    for client, status in ((new, "ok"), (old, "warn")):
        m = machine_mod.Machine(experiments=tmp_path / "experiments", cli={"claude": Path(client)})
        [check] = doctor.seat_client_checks(m, found={"fake": FakeDesign(MINIMUM)})
        assert check.check == "seat client fake mip:cc claude-opus-5-5" and check.status == status
        if status == "ok":
            assert check.detail == f"{new}: 2.1.321 (needs 2.1.280 or newer)"
        else:
            assert f"{old} is version 2.1.191; needs 2.1.280 or newer" in check.detail
            assert "SEAT_CLIENT_TOO_OLD" in check.detail and "scripts/setup.sh" in check.fix


def _pinned_sdk() -> str:
    """The Agent SDK pin setup.sh installs: mip_nav's overrides.txt (applied over MIP's requirements.txt)."""
    pins = [line.split("==", 1)[1] for line in (MIP_ROOT / "overrides.txt").read_text().splitlines()
            if line.startswith("claude-agent-sdk==")]
    assert len(pins) == 1, "overrides.txt pins claude-agent-sdk exactly once (==)"
    return pins[0]


def test_the_pinned_sdk_s_bundled_cli_serves_the_declared_minimum():
    """The SDK pin's bundled CLI, asked its version in MIP's interpreter, is at least every minimum mip_nav declares,
    so a pin moved back fails here. The interpreter is what scripts/setup.sh builds (harnesses/ours/mip_nav/setup.sh,
    with overrides.txt), so this test FAILS, never skips, with the reason and the fix when it is missing, holds no
    SDK, or holds another SDK version than the pin (one built or moved back by an older checkout's setup)."""
    from mip_nav.trip import CC_CLIENT_MINIMUMS, mip_python
    from mapnav_agent.gateways.base import probe_client_version
    fix = "fix: run scripts/setup.sh (it builds MIP's interpreter and brings its SDK to overrides.txt's pin)"
    pinned = _pinned_sdk()
    try:
        python = mip_python()
    except Exception as exc:  # noqa: BLE001
        pytest.fail(f"no MIP interpreter: {exc}; {fix}", pytrace=False)
    found = subprocess.run([python, "-I", "-c", "import claude_agent_sdk as c, os; print(c.__version__); "
                            "print(os.path.join(os.path.dirname(c.__file__), '_bundled', 'claude'))"],
                           capture_output=True, text=True, timeout=60)
    if found.returncode != 0:
        pytest.fail(f"MIP's interpreter {python} holds no claude_agent_sdk: {found.stderr.strip()[-200:]}; {fix}",
                    pytrace=False)
    installed, cli = found.stdout.split()
    if installed != pinned:
        pytest.fail(f"MIP's interpreter {python} holds claude-agent-sdk {installed}, not the pinned {pinned}; {fix}",
                    pytrace=False)
    version = probe_client_version(cli, env=dict(os.environ))["version"]
    assert version is not None
    from mip_nav.trip import CC_SDK_PIN
    assert version == CC_SDK_PIN[1]                     # the recorded bundled CLI is the one the pinned SDK holds
    for model, minimum in CC_CLIENT_MINIMUMS.items():
        assert version_parts(version) >= version_parts(minimum), (model, version, minimum)


def test_the_pin_is_the_recorded_one_and_its_bundled_cli_serves_every_minimum():
    """Offline and always run: the SDK setup.sh installs (overrides.txt) is the one ``trip.CC_SDK_PIN`` records, and
    the CLI recorded as bundled in it is at least every minimum mip_nav declares; so a pin moved back (or forward)
    without its bundled CLI recorded fails here, on any machine. The interpreter test above checks the record against
    the real bundled CLI wherever MIP's interpreter holds the pin. MIP's own requirements.txt keeps upstream's pin."""
    from mip_nav.trip import CC_CLI_PIN, CC_CLIENT_MINIMUMS, CC_SDK_PIN
    assert _pinned_sdk() == CC_SDK_PIN[0]
    for model, minimum in CC_CLIENT_MINIMUMS.items():
        assert version_parts(CC_SDK_PIN[1]) >= version_parts(minimum), (model, CC_SDK_PIN, minimum)
        assert version_parts(CC_CLI_PIN) >= version_parts(minimum), (model, CC_CLI_PIN, minimum)     # the seat's pinned CLI (O106)
    upstream = (MIP_ROOT / "src" / "mip_nav" / "mip_code" / "requirements.txt").read_text()
    assert "claude-agent-sdk==0.2.110\n" in upstream                        # upstream's, byte for byte
