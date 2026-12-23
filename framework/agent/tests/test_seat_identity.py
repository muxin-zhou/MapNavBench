"""The seats a run will use and their row-identity keys (fw-4, ``mapnav_agent.seats.identity``): offline, with fake
CLI binaries in a temporary folder."""
import hashlib
import stat

import pytest

from mapnav_agent.config import Contract
from mapnav_agent.seats import identity


def _cli(folder, name, body=b"#!/bin/sh\necho 1.2.3\n"):
    path = folder / name
    path.write_bytes(body)
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_a_role_s_seat_is_the_contract_s_else_its_backend_s_or_system_one():
    mip = {"claude": "mip:cc", "codex": "mip:codex", "*": "mip:mini"}
    assert identity.seat_of("claude", cli=True, declared=mip) == "mip:cc"
    assert identity.seat_of("jev", cli=True, declared=mip) == "mip:mini"                 # the "*" fallback
    assert identity.seat_of("claude", cli=True, declared={}) == "claude"                 # its own framework seat
    assert identity.seat_of("typesafe", cli=False, declared={}) == "system_one"          # a decision model


def test_the_client_is_the_handed_cli_s_native_sha256(tmp_path):
    cli = _cli(tmp_path, "claude")
    planned = identity.planned([("navigator", True, "claude")], {}, {"navigator": str(cli)})
    assert planned == {"navigator": {"seat": "claude", "backend": "claude",
                                     "client": {"path": str(cli), "sha256": hashlib.sha256(cli.read_bytes()).hexdigest()}}}


def test_two_builds_of_one_cli_or_two_seats_give_two_identities(tmp_path):
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one = _cli(tmp_path / "a", "claude")
    two = _cli(tmp_path / "b", "claude", b"#!/bin/sh\necho 1.2.4\n")
    roles = [("navigator", True, "claude")]
    first = identity.identity(identity.planned(roles, {}, {"navigator": str(one)}))
    again = identity.identity(identity.planned(roles, {}, {"navigator": str(one)}))
    build = identity.identity(identity.planned(roles, {}, {"navigator": str(two)}))
    seat = identity.identity(identity.planned(roles, {"claude": "mip:cc"}, {"navigator": str(one)}))
    assert first == again and first["seat"] == "navigator=claude"
    assert build["seat"] == first["seat"] and build["seat_client_sha256"] != first["seat_client_sha256"]
    assert seat["seat"] == "navigator=mip:cc" and seat["seat_client_sha256"] == first["seat_client_sha256"]


def test_a_seat_with_its_own_client_and_a_seat_over_no_binary_are_named_so(tmp_path):
    """MIP's Agent SDK seat handed no CLI runs the CLI bundled in the SDK, which the runner cannot see; mini runs no
    binary; Jev's client is its framework gateway, hashed by its module file."""
    planned = identity.planned([("a", True, "claude"), ("b", True, "jev")],
                               {"claude": "mip:cc", "jev": "mip:mini"}, {})
    assert planned["a"]["client"] == {"path": None, "sha256": identity.SEAT_DEFAULT}
    assert planned["b"]["client"] == {"path": None, "sha256": identity.NO_CLIENT}
    jev = identity.planned([("n", True, "jev")], {}, {})["n"]["client"]
    assert jev["path"].endswith("gateways/jev.py") and len(jev["sha256"]) == 64


def test_a_framework_cli_seat_handed_none_runs_its_gateway_s_default_executable():
    """One rule names the CLI a seat runs when handed none: the seat's default_cli, which the gateway reads too."""
    from mapnav_agent.gateways.claude_cli import DEFAULT_EXECUTABLE as CLAUDE
    from mapnav_agent.gateways.codex_cli import DEFAULT_EXECUTABLE as CODEX
    assert identity.client_path("claude", None) == CLAUDE == identity.SEATS["claude"].default_cli
    assert identity.client_path("codex", "") == CODEX == identity.SEATS["codex"].default_cli


def test_a_seat_client_the_contract_names_is_hashed_and_two_bundled_builds_never_pool(tmp_path):
    """MIP's Agent SDK seat runs the CLI bundled in the SDK: once the contract names it (``seat_clients``) it is hashed
    like a handed CLI, so two SDK builds give two identities; a handed CLI still wins."""
    (tmp_path / "a").mkdir()
    (tmp_path / "b").mkdir()
    one, two = _cli(tmp_path / "a", "claude"), _cli(tmp_path / "b", "claude", b"#!/bin/sh\necho 9\n")
    roles, mip = [("navigator", True, "claude")], {"claude": "mip:cc"}
    first = identity.planned(roles, mip, {}, {"mip:cc": str(one)})
    assert first["navigator"]["client"] == {"path": str(one), "sha256": hashlib.sha256(one.read_bytes()).hexdigest()}
    other = identity.planned(roles, mip, {}, {"mip:cc": str(two)})
    assert identity.identity(first)["seat_client_sha256"] != identity.identity(other)["seat_client_sha256"]
    handed = identity.planned(roles, mip, {"navigator": str(two)}, {"mip:cc": str(one)})
    assert handed["navigator"]["client"]["path"] == str(two)


def test_a_cli_that_is_not_there_is_named_not_found_with_its_path(tmp_path):
    """A CLI the runner cannot hash records an explicit marker that keeps its path, never a silent null."""
    gone = tmp_path / "no" / "claude"
    client = identity.planned([("navigator", True, "claude")], {}, {"navigator": str(gone)})["navigator"]["client"]
    assert client == {"path": str(gone), "sha256": f"{identity.NOT_FOUND}:{gone}"}
    shim = tmp_path / "pkg" / "cli.js"         # an npm shim with no native binary beside it
    shim.parent.mkdir()
    shim.write_text("// shim\n")
    client = identity.planned([("n", True, "claude")], {}, {"n": str(shim)})["n"]["client"]
    assert client["sha256"] == f"{identity.NOT_FOUND}:{shim}"


def test_a_run_with_no_model_role_has_no_seat_keys():
    assert identity.identity(identity.planned([], {}, {})) == {}


def test_a_contract_naming_an_unregistered_seat_is_refused_by_reason():
    assert identity.seats_problems({"claude": "mip:cc"}) == []
    assert identity.seats_problems({"claude": "nope"}) == ["claude: 'nope' is not a registered seat (" +
                                                           str(sorted(identity.SEATS)) + ")"]
    with pytest.raises(ValueError, match=r"its seats: claude: 'nope' is not a registered seat"):
        Contract(package="x", summary="x", settings=("U",), roles=(), budgets_class=object, seats={"claude": "nope"})


def test_a_contract_s_seat_clients_are_refused_by_reason():
    base = dict(package="x", summary="x", settings=("U",), roles=(), budgets_class=object)
    with pytest.raises(ValueError, match=r"its seats: seat_clients is a callable giving \{seat: path\}, not "):
        Contract(**base, seat_clients={"mip:cc": "/x"})
    with pytest.raises(ValueError, match=r"its seat_clients: nope: 'nope' is not a registered seat"):
        Contract(**base, seat_clients=lambda: {"nope": "/x"}).describe()
    with pytest.raises(ValueError, match=r"its seat_clients: mip:cc: its client is a path, not None"):
        Contract(**base, seat_clients=lambda: {"mip:cc": None}).describe()
    assert Contract(**base, seat_clients=lambda: {"mip:cc": "/x"}).describe()["seat_clients"] == {"mip:cc": "/x"}
    assert "seat_clients" not in Contract(**base, seat_clients=lambda: {}).describe()
