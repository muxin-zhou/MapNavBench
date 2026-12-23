"""Gateways offline: the session/rollover bookkeeping, records and ledger totals every backend shares (through the
scripted test gateway), the backends the factory offers and the facts the designs share about model calls."""
import json
from pathlib import Path
import subprocess

import pytest

from mapnav_agent.gateways import (BACKENDS, CLAUDE_EFFORTS, CLAUDE_MAX_SESSION_IMAGE_BYTES, CLI_EFFORTS,
                                   CODEX_EFFORTS, DEFAULT_FRONTIER_MODEL, DEFAULT_MODEL_TIMEOUT_S, IMAGE_BOUND_KIND,
                                   ROLLOVER_FRACTION, ClaudeCLIGateway, CodexCLIGateway, FrontierGateway,
                                   GatewayError, GatewayReply, GatewayTurn, context_limit_for, ledger_totals,
                                   make_gateway, model_family, read_ledger)
from mapnav_agent.testing.gateways import ScriptedGateway


def scripted(tmp_path, replies, **kw):
    return ScriptedGateway(trip_dir=str(tmp_path / "trip"), replies=replies, **kw)


def test_scripted_replays_and_records(tmp_path):
    gw = scripted(tmp_path, ["a", "b", "c"])
    assert isinstance(gw, ScriptedGateway)
    _: FrontierGateway = gw
    gw.start_trip("STATIC", ["map.png"])
    r1 = gw.ask(GatewayTurn("one", ("v1.png",)))
    r2 = gw.ask(GatewayTurn("two", ()))
    assert isinstance(r1, GatewayReply) and (r1.raw_text, r2.raw_text) == ("a", "b")
    assert gw.turns[0]["text"] == "STATIC\n\none" and gw.turns[0]["image_paths"][-1].endswith("v1.png")
    assert gw.turns[0]["first_in_session"] and not gw.turns[1]["first_in_session"]
    assert gw.turns[1]["text"] == "two" and gw.turns[1]["image_paths"] == []
    assert r1.usage["cache_read_tokens"] == 0 and r2.usage["cache_read_tokens"] > 0
    assert r2.usage["session_id"] == r1.usage["session_id"]
    assert Path(r2.record_path).name == "0002" and (Path(r2.record_path) / "request.json").exists()
    gw.ask(GatewayTurn("three", ()))
    with pytest.raises(GatewayError) as err:                     # script exhausted -> recorded failure
        gw.ask(GatewayTurn("four", ()))
    assert err.value.record_path and read_ledger(tmp_path / "trip")[-1]["error"]


def test_scripted_callable_and_injected_errors(tmp_path):
    def script(turn, index):
        if index == 1:
            return subprocess.TimeoutExpired(["x"], 1)
        return f"echo:{turn.text}"
    gw = scripted(tmp_path, script)
    gw.start_trip("S", [])
    assert gw.ask(GatewayTurn("hi", ())).raw_text == "echo:hi"
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("x", ()))
    assert err.value.kind == "timeout"


def test_rollover_starts_at_its_fraction_of_the_context_limit(tmp_path):
    gw = scripted(tmp_path, ["a"], context_limit_tokens=1000, rollover_fraction=0.6)
    gw.start_trip("S", [])
    gw.ask(GatewayTurn("x" * 400, ()))
    used = gw.context_tokens_estimate()
    assert used > 20
    gw.context_limit_tokens = int(used / 0.6)          # 0.6 of the limit is used, the whole limit is not
    assert gw.should_rollover() and used < gw.context_limit_tokens
    gw.context_limit_tokens = int(used / 0.6) + 10     # less than 0.6 of the limit is used
    assert not gw.should_rollover()
    gw.context_limit_tokens = None                     # no known limit: never
    assert not gw.should_rollover()


def test_rollover_reopens_with_prefix_and_handoff(tmp_path):
    gw = scripted(tmp_path, ["a", "b", "c"], context_limit_tokens=100, rollover_fraction=0.5)
    gw.start_trip("STATIC" * 40, ["map.png"])
    gw.ask(GatewayTurn("one", ()))
    assert gw.should_rollover() and gw.context_tokens_estimate() > 50
    first_session = gw.session_id
    gw.rollover("MEMORY INDEX")
    assert not gw.should_rollover() and gw.session_id is None
    r = gw.ask(GatewayTurn("two", ()))
    assert gw.turns[1]["text"] == "STATIC" * 40 + "\n\nMEMORY INDEX\n\ntwo"
    assert gw.turns[1]["image_paths"] == gw.turns[0]["image_paths"] and gw.turns[1]["session_index"] == 1
    assert r.usage["first_in_session"] and r.usage["session_id"] != first_session
    gw.ask(GatewayTurn("three", ()))
    assert gw.turns[2]["text"] == "three"                       # handoff is sent once, at the session start
    req = json.loads((Path(r.record_path) / "request.json").read_text())
    assert req["includes_handoff"] and req["includes_static_prefix"] and req["session_index"] == 1
    assert gw.totals()["sessions"] == 2


def test_session_image_bytes_count_what_successful_calls_sent(tmp_path):
    paths = {}
    for name, size in (("map.png", 1000), ("a.png", 300), ("b.png", 200)):
        paths[name] = str(tmp_path / name)
        Path(paths[name]).write_bytes(b"x" * size)

    def script(turn, index):
        return GatewayError("down", kind="exit") if index in (0, 3) else "ok"
    gw = scripted(tmp_path, script)
    gw.start_trip("S", [paths["map.png"]])
    with pytest.raises(GatewayError):                         # a failed first call opens no session
        gw.ask(GatewayTurn("one", (paths["a.png"],)))
    assert gw.session_image_bytes == 0
    gw.ask(GatewayTurn("one", (paths["a.png"],)))             # the session's first call sends the map too
    assert gw.session_image_bytes == 1300
    gw.ask(GatewayTurn("two", (paths["b.png"], paths["b.png"])))
    with pytest.raises(GatewayError):                         # a failed later call adds nothing
        gw.ask(GatewayTurn("three", (paths["a.png"],)))
    gw.ask(GatewayTurn("text only", ()))
    assert gw.session_image_bytes == 1700
    gw.rollover("H")
    assert gw.session_image_bytes == 0
    gw.ask(GatewayTurn("four", ()))                           # a fresh session resends the map
    assert gw.session_image_bytes == 1000


def test_the_image_bound_and_the_rollover_reason(tmp_path):
    image = tmp_path / "v.png"
    image.write_bytes(b"x" * 1500)
    gw = scripted(tmp_path, ["a"], max_session_image_bytes=2000, context_limit_tokens=10_000)
    gw.start_trip("S", [])
    assert gw.rollover_reason(next_image_bytes=2000) is None          # an empty session holds the bound exactly
    gw.ask(GatewayTurn("one", (str(image),)))
    assert gw.rollover_reason(next_image_bytes=500) is None and not gw.should_rollover(next_image_bytes=500)
    assert gw.rollover_reason(next_image_bytes=501) == "image_bytes" and gw.should_rollover(next_image_bytes=501)
    assert gw.rollover_reason() is None and not gw.should_rollover()
    gw.context_limit_tokens = 10                                       # the context rule holds too: named first
    assert gw.rollover_reason(next_image_bytes=501) == "context"
    unbounded = scripted(tmp_path / "u", ["a"])                        # no bound (as the Codex CLI)
    unbounded.start_trip("S", [])
    unbounded.ask(GatewayTurn("one", (str(image),)))
    assert unbounded.session_image_bytes == 1500 and unbounded.rollover_reason(next_image_bytes=10**12) is None


def test_a_call_past_the_image_bound_is_refused_before_the_cli_runs(tmp_path):
    """The net under every design's own rule: a call whose images would take the session past its bound is refused
    before anything runs (no call record, no ledger row, the session as it was); a call that fills the bound exactly is
    made. The static images count with the call that opens the session."""
    images = {}
    for name, size in (("map.png", 1000), ("a.png", 600), ("b.png", 401), ("c.png", 400)):
        images[name] = str(tmp_path / name)
        Path(images[name]).write_bytes(b"x" * size)
    gw = scripted(tmp_path, ["one", "two", "text", "after rollover"], max_session_image_bytes=2000)
    gw.start_trip("S", [images["map.png"]])
    with pytest.raises(GatewayError) as refused:               # opening the session: 1000 + 600 + 401 = 2001
        gw.ask(GatewayTurn("one", (images["a.png"], images["b.png"])))
    assert refused.value.kind == IMAGE_BOUND_KIND == "image_bound" and refused.value.record_path is None
    assert str(refused.value) == ("refused before the CLI ran: the call's 2001 image bytes would take the session's "
                                  "images from 0 to 2001 bytes, past its bound of 2000")
    assert gw.turns == [] and not any(gw.calls_dir.iterdir()) and read_ledger(tmp_path / "trip") == []
    assert gw.session_id is None and gw.session_image_bytes == 0
    assert gw.ask(GatewayTurn("one", (images["a.png"],))).raw_text == "one" and gw.session_image_bytes == 1600
    assert gw.passes_image_bound(401) and not gw.passes_image_bound(400)
    with pytest.raises(GatewayError) as refused:               # one byte over: refused, and the script not consumed
        gw.ask(GatewayTurn("two", (images["b.png"],)))
    assert "from 1600 to 2001 bytes, past its bound of 2000" in str(refused.value) and len(gw.turns) == 1
    assert gw.ask(GatewayTurn("two", (images["c.png"],))).raw_text == "two" and gw.session_image_bytes == 2000
    assert gw.ask(GatewayTurn("text", ())).raw_text == "text"            # a full session still takes text
    with pytest.raises(GatewayError):
        gw.ask(GatewayTurn("more", (images["c.png"],)))
    gw.rollover("H")                                           # a fresh session sends the map again: 1000 + 600
    gw.ask(GatewayTurn("after rollover", (images["a.png"],)))
    assert gw.session_image_bytes == 1600 and len(read_ledger(tmp_path / "trip")) == 4
    unbounded = scripted(tmp_path / "u", ["a"])                # no bound (as the Codex CLI): never refused
    unbounded.start_trip("S", [images["map.png"]] * 50)
    unbounded.ask(GatewayTurn("one", (images["a.png"],)))
    assert unbounded.session_image_bytes == 50_600 and not unbounded.passes_image_bound(10**12)


def test_the_claude_cli_bounds_a_sessions_image_bytes(tmp_path):
    assert CLAUDE_MAX_SESSION_IMAGE_BYTES == 18_000_000
    assert ClaudeCLIGateway(model="m", effort="low", trip_dir=str(tmp_path / "c")).max_session_image_bytes == \
        CLAUDE_MAX_SESSION_IMAGE_BYTES
    assert CodexCLIGateway(model="m", effort="low", trip_dir=str(tmp_path / "x")).max_session_image_bytes is None


def test_a_gateway_given_no_window_takes_its_models(tmp_path):
    def window(cls, model, **kw):
        return cls(model=model, effort="low", trip_dir=str(tmp_path / cls.__name__ / model), **kw).context_limit_tokens
    assert window(ClaudeCLIGateway, "claude-opus-5-5") == context_limit_for("claude-opus-5-5") == 200_000
    assert window(CodexCLIGateway, "gpt-6-astra") == context_limit_for("gpt-6-astra") == 272_000
    assert window(CodexCLIGateway, "o4") == context_limit_for("o4") == 200_000      # an unknown prefix: the default
    assert window(CodexCLIGateway, "gpt-6-astra", context_limit_tokens=1000) == 1000
    assert scripted(tmp_path, [], model="gpt-6-astra").context_limit_tokens == 272_000


def test_call_records_sort_their_keys_and_escape_non_ascii(tmp_path):
    gw = scripted(tmp_path, ["ok", GatewayError("échec °", kind="exit")])
    gw.start_trip("S", [])
    calls = [Path(gw.ask(GatewayTurn("turn °", ())).record_path)]
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("again", ()))
    calls.append(Path(err.value.record_path))
    texts = [(call / name).read_text() for call in calls for name in ("request.json", "invocation.json")]
    assert all(text == json.dumps(json.loads(text), indent=2, sort_keys=True) + "\n" for text in texts)
    assert '"turn \\u00b0"' in texts[0] and "\\u00e9chec \\u00b0" in texts[3]


def test_state_errors(tmp_path):
    gw = scripted(tmp_path, ["a"])
    with pytest.raises(GatewayError):
        gw.ask(GatewayTurn("x", ()))
    with pytest.raises(GatewayError):
        gw.rollover("h")
    gw.start_trip("S", [])
    with pytest.raises(GatewayError):
        gw.start_trip("S", [])
    gw.close()
    with pytest.raises(GatewayError):
        gw.ask(GatewayTurn("x", ()))


def test_ledger_totals():
    rows = [{"input_tokens": 1000, "cache_read_tokens": 0, "cache_write_tokens": 1000, "output_tokens": 10,
             "cost_usd": 0.01, "elapsed_s": 2.0, "session_index": 0, "session_id": "a"},
            {"input_tokens": 1100, "cache_read_tokens": 1000, "cache_write_tokens": None, "output_tokens": 20,
             "cost_usd": None, "elapsed_s": 1.5, "session_index": 0, "session_id": "a"},
            {"input_tokens": None, "error": "timeout", "elapsed_s": 9.0, "session_index": 0, "session_id": "a"}]
    t = ledger_totals(rows)
    assert (t["calls"], t["errors"], t["sessions"]) == (3, 1, 1)
    assert t["input_tokens"] == 2100 and t["cache_read_tokens"] == 1000 and t["cache_write_tokens"] == 1000
    assert t["cache_read_share"] == pytest.approx(1000 / 2100) and t["cost_usd"] == pytest.approx(0.01)
    assert t["calls_without_cost_usd"] == 2 and t["elapsed_s"] == pytest.approx(12.5)
    assert ledger_totals([])["cache_read_share"] is None


def test_price_table_cost_estimate(tmp_path):
    prices = {"input": 2.0, "cache_read": 0.2, "cache_write": 2.5, "output": 10.0}
    gw = scripted(tmp_path, ["x" * 400, "y"], prices_usd_per_mtok=prices)
    gw.start_trip("S" * 4000, [])
    u = gw.ask(GatewayTurn("t", ())).usage
    assert u["cost_source"] == "price_table"
    expected = (u["cache_write_tokens"] * 2.5 + (u["input_tokens"] - u["cache_write_tokens"]) * 2.0
                + u["output_tokens"] * 10.0) / 1e6
    assert u["cost_usd"] == pytest.approx(expected)


@pytest.mark.parametrize("backend", ["gemini", "api", "scripted"])
def test_the_factory_offers_the_registered_backends_only(tmp_path, backend):
    """Rule 11.8: the Claude and Codex CLIs, and Jev on its vendor's API, which has no CLI (owner decision O79)."""
    assert sorted(BACKENDS) == ["claude", "codex", "jev"]
    with pytest.raises(GatewayError) as err:
        make_gateway(backend, model="m", effort="low", trip_dir=str(tmp_path))
    assert err.value.kind == "config" and "claude" in str(err.value)


def test_shared_facts_about_model_calls(tmp_path):
    assert CLI_EFFORTS == ("low", "medium", "high", "xhigh", "max")
    assert CLAUDE_EFFORTS == CLI_EFFORTS and CODEX_EFFORTS == ("none", "minimal", *CLI_EFFORTS)
    assert DEFAULT_MODEL_TIMEOUT_S == 1500.0 and ROLLOVER_FRACTION == 0.6
    gw = ClaudeCLIGateway(model="m", effort="low", trip_dir=str(tmp_path))
    assert (gw.timeout_s, gw.rollover_fraction) == (DEFAULT_MODEL_TIMEOUT_S, ROLLOVER_FRACTION)
    assert [context_limit_for(m) for m in ("claude-opus-5-5", "gpt-6-astra", "sonnet", None)] == [
        200_000, 272_000, 200_000, 200_000]


def test_the_default_frontier_model_is_the_owners_and_runs_on_a_registered_backend():
    """One default for every frontier-model role of every design (owner decision 2026-10-20: Claude Opus 5.5); its
    backend is the one its family names, a backend the factory offers."""
    assert DEFAULT_FRONTIER_MODEL == "claude-opus-5-5"
    family = model_family(DEFAULT_FRONTIER_MODEL)
    assert family is not None and family.backend == "claude" and family.backend in BACKENDS
