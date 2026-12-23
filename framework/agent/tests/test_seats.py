"""The seat layer (fw-4): the registry, the seat record, the price table, the CLI pins, the replay seat and the API seats
(against a local fake HTTP server only: no network, no model)."""
import hashlib
import http.server
import json
from pathlib import Path
import stat
import subprocess
import threading

from PIL import Image
import pytest

from mapnav_agent import gateways, seats
from mapnav_agent.gateways import NO_STATIC_PREFIX, GatewayError, GatewayTurn
from mapnav_agent.gateways.ledger import read_ledger
from mapnav_agent.seats import pins, prices, record, registry
from mapnav_agent.seats.api import AnthropicMessagesGateway, OpenAIChatGateway
from mapnav_agent.seats.replay import ReplayGateway
from mapnav_agent.testing.gateways import ScriptedGateway


# ----- registry -------------------------------------------------------------------------------------------------------
def test_the_backends_are_the_backend_seats_with_their_classes_unchanged():
    assert gateways.BACKENDS == {"claude": gateways.ClaudeCLIGateway, "codex": gateways.CodexCLIGateway,
                                 "jev": gateways.JevGateway}
    assert list(seats.backends()) == ["claude", "codex", "jev"]


def test_every_harness_seat_is_registered_and_the_api_seats_are_opt_in():
    for name in ("claude", "codex", "jev", "anthropic_api", "openai_api", "scripted", "replay", "system_one",
                 "mip:cc", "mip:codex", "mip:mini"):
        assert name in seats.SEATS
    assert seats.seat("anthropic_api").opt_in and seats.seat("openai_api").opt_in
    assert not seats.seat("anthropic_api").backend          # never a run's backend by default
    assert {s.origin for s in seats.SEATS.values()} == {"framework", "mip"}
    assert all(s.gateway is None for s in seats.SEATS.values() if s.origin == "mip")


def test_a_second_seat_of_one_name_is_refused_with_its_code():
    with pytest.raises(seats.SeatRefused, match="^SEAT_DUPLICATE: a seat named 'claude'") as refused:
        seats.register(seats.SeatSpec("claude", "another", "x"))
    assert refused.value.code == "SEAT_DUPLICATE"


def test_an_unknown_seat_and_a_seat_without_gateway_are_refused_by_reason(tmp_path):
    with pytest.raises(seats.SeatRefused, match="^SEAT_UNKNOWN: no seat named 'nope'"):
        seats.seat("nope")
    with pytest.raises(seats.SeatRefused, match="^SEAT_NO_GATEWAY: seat 'mip:cc' runs outside the framework"):
        seats.make("mip:cc", trip_dir=tmp_path)


def test_a_backend_seat_registered_later_enters_backends(monkeypatch):
    monkeypatch.setattr(registry, "SEATS", dict(registry.SEATS))
    monkeypatch.setattr(gateways, "BACKENDS", gateways.BACKENDS)
    spec = seats.SeatSpec("local_cli", "a local CLI", "cli", f"{registry.GW}.claude_cli:ClaudeCLIGateway", backend=True)
    try:
        registry.register(spec)
        assert gateways.BACKENDS["local_cli"] is gateways.ClaudeCLIGateway
    finally:
        gateways.BACKENDS.pop("local_cli", None)


# ----- the seat record ------------------------------------------------------------------------------------------------
def test_a_seat_record_round_trips_and_old_records_read_as_none():
    rec = seats.record_for("claude", model="claude-opus-5-5", tool_surface="none", session_policy="fresh_per_call",
                           client={"path": "/bin/claude", "sha256": "ab", "version": "2.1.306"})
    data = rec.as_dict()
    assert data["schema"] == "mapnav.seat/1" and data["price_row"] == "claude-opus-5-5"
    assert data["client"] == {"path": "/bin/claude", "native": None, "sha256": "ab", "version": "2.1.306"}
    assert seats.read(json.loads(json.dumps(data))) == rec
    assert seats.read(None) is None


@pytest.mark.parametrize("value, reason", [
    ({"schema": "mapnav.seat/2"}, "not a mapnav.seat/1 record"),
    ({"schema": "mapnav.seat/1", "seat": "x"}, "a mapnav.seat/1 record holds"),
    ({"schema": "mapnav.seat/1", "seat": "x", "product": "p", "wire": "w", "tool_surface": "t",
      "session_policy": "sometimes"}, "session_policy 'sometimes' is not one of"),
    ({"schema": "mapnav.seat/1", "seat": "x", "product": "", "wire": "w", "tool_surface": "t",
      "session_policy": "resumed"}, "product is empty"),
    ({"schema": "mapnav.seat/1", "seat": "x", "product": "p", "wire": "w", "tool_surface": "t",
      "session_policy": "resumed", "client": {"token": "x"}}, r"client holds \['token'\]"),
])
def test_a_record_that_breaks_the_schema_is_refused_by_reason(value, reason):
    with pytest.raises(seats.SeatRecordError, match=f"^SEAT_RECORD: .*{reason}"):
        seats.read(value)


def test_mip_s_harness_record_bridges_into_the_same_schema():
    inherent = {"product": "Claude Agent SDK", "wire": "anthropic-messages",
                "tool_surface": "MCP tools as direct function calls", "version": "2.1.306",
                "cli": {"path": "/x/claude", "native": "/x/claude", "sha256": "cd", "version": "2.1.306"}}
    rec = seats.from_mip("cc", inherent, price_row="claude-opus-5-5")
    assert rec.as_dict() == {"schema": "mapnav.seat/1", "seat": "mip:cc", "product": "Claude Agent SDK",
                             "wire": "anthropic-messages", "tool_surface": "MCP tools as direct function calls",
                             "session_policy": "per_trip", "origin": "mip",
                             "client": inherent["cli"], "price_row": "claude-opus-5-5"}
    missing = seats.from_mip("mini", None)
    assert (missing.product, missing.wire) == ("mini-swe-agent", "litellm") and missing.client is None
    assert missing.tool_surface.startswith("unknown")
    assert seats.from_mip("cc", {"product": "Claude Agent SDK", "wire": None, "tool_surface": "x"}).wire == "none"
    with pytest.raises(seats.SeatRecordError, match="'gpt' is not one of MIP's seats"):
        seats.from_mip("gpt", inherent)


def test_the_registry_states_mip_s_seats_as_mip_s_adapters_declare_them():
    """The registry's product and wire of each MIP seat (what from_mip records when MIP wrote no record) are MIP's own
    Harness declarations, read from its adapters' source (MIP runs in its own interpreter)."""
    import re
    folder = Path(__file__).resolve().parents[3] / "harnesses" / "ours" / "mip_nav" / "src" / "mip_nav" / "mip_code" / "mip" / "harnesses"
    for seat, module in (("mip:cc", "claude_sdk"), ("mip:codex", "codex_cli"), ("mip:mini", "mini_swe")):
        source = (folder / f"{module}.py").read_text(encoding="utf-8")
        declared = re.search(r'harness=Harness\(\s*product="([^"]+)",.*?wire="([^"]+)"', source, re.S)
        assert declared, module
        assert (seats.seat(seat).product, seats.seat(seat).wire) == declared.groups()


# ----- the price table ------------------------------------------------------------------------------------------------
def test_the_table_prices_jev_opus_and_astra_and_leaves_an_unsourced_price_null():
    assert prices.prices_for("jev-1.14.0", "jev") == {"input": 0.042, "output": 0.0}
    assert gateways.jev.JEV_PRICES_USD_PER_MTOK == {"input": 0.042, "output": 0.0}
    assert prices.prices_for("claude-opus-5-5", "mip:cc") == prices.prices_for("claude-opus-5-5", "claude")
    # the rates the Claude CLI bills: its cost figure of every round-1 session equals them
    assert prices.prices_for("claude-opus-5-5", "mip:cc") == {"input": 4.0, "cache_read": 0.2, "cache_write": 8.0, "output": 20.0}
    # the rates litellm's price map gave every round-1 GPT-6 Astra run that recorded a price (decided by the
    # lead of the repair), on every seat GPT-6 Astra runs on
    for seat in ("codex", "openai_api", "mip:codex"):
        assert prices.prices_for("gpt-6-astra", seat) == {"input": 10.0, "cache_read": 1.0, "output": 50.0}
    unsourced = prices.parse_table({"schema": "mapnav.models/1", "rows": [
        {"id": "m", "model": "m", "seats": ["codex"], "usd_per_mtok": None, "source": "no price stated"}]})
    assert unsourced["m"].usd_per_mtok is None
    assert all(row.source.strip() for row in prices.table().values())


def test_the_opus_price_matches_its_measured_source():
    # core fixture claude_safety_refusal.jsonl: 34,353 cache-write tokens billed $0.27484 by the Claude CLI
    write = prices.prices_for("claude-opus-5-5", "claude")["cache_write"]
    assert abs(34_353 * write / 1e6 - 0.27484) < 1e-4


def good_table(**row):
    base = {"id": "m", "model": "m", "seats": ["claude"], "usd_per_mtok": {"input": 1, "output": 2}, "source": "s"}
    return {"schema": "mapnav.models/1", "rows": [{**base, **row}]}


@pytest.mark.parametrize("doc, reason", [
    ({"schema": "mapnav.models/2", "rows": []}, "must be {schema: mapnav.models/1"),
    (good_table(source=" "), "every price states its source"),
    (good_table(seats=["nowhere"]), r"seats \['nowhere'\] are not registered"),
    (good_table(usd_per_mtok={"input": 1}), "usd_per_mtok is null or"),
    (good_table(usd_per_mtok={"input": -1, "output": 1}), "usd_per_mtok is null or"),
    (good_table(extra=1), "a row holds exactly"),
    ({"schema": "mapnav.models/1", "rows": [good_table()["rows"][0], {**good_table()["rows"][0], "id": "n"}]},
     "a second price for m on claude"),
])
def test_a_bad_price_table_is_refused_by_reason(doc, reason):
    with pytest.raises(seats.SeatRefused, match=f"^SEAT_PRICE_TABLE: .*{reason}"):
        prices.parse_table(doc)


def test_make_gateway_prices_a_call_from_the_table_when_its_client_reports_no_cost(tmp_path):
    gw = gateways.make_gateway("codex", model="gpt-6-astra", effort="low", trip_dir=str(tmp_path))
    assert gw.prices == prices.prices_for("gpt-6-astra", "codex")
    gw = gateways.make_gateway("codex", model="gpt-unpriced", effort="low", trip_dir=str(tmp_path / "u"))
    assert gw.prices is None                                         # no row: nothing invented
    gw = gateways.make_gateway("claude", model="claude-opus-5-5", effort="low", trip_dir=str(tmp_path / "c"))
    assert gw.prices == prices.prices_for("claude-opus-5-5", "claude")
    given = {"input": 1.0, "output": 1.0}
    gw = gateways.make_gateway("claude", model="claude-opus-5-5", effort="low", trip_dir=str(tmp_path / "d"),
                               prices_usd_per_mtok=given)
    assert gw.prices == given                                        # a caller's own prices win


# ----- CLI pins -------------------------------------------------------------------------------------------------------
def fake_cli(folder: Path, version="2.1.306") -> Path:
    path = folder / "claude"
    path.write_text(f"#!/bin/sh\necho '{version} (Claude Code)'\n")
    path.chmod(path.stat().st_mode | stat.S_IEXEC)
    return path


def test_a_pin_is_the_native_binary_s_sha256_and_version(tmp_path):
    cli = fake_cli(tmp_path)
    pin = pins.cli_pin(cli)
    assert pin == {"path": str(cli), "native": str(cli.resolve()),
                   "sha256": hashlib.sha256(cli.read_bytes()).hexdigest(), "version": "2.1.306"}
    assert pins.cli_pin(tmp_path / "absent") == {"path": str(tmp_path / "absent"), "native": None, "sha256": None,
                                                 "version": None}


def test_an_npm_shim_pins_the_native_binary_behind_it(tmp_path):
    package = tmp_path / "node_modules" / "@openai" / "codex"
    shim = package / "bin" / "codex.js"
    native = package / "vendor" / "x86_64-unknown-linux-musl" / "bin" / "codex"
    for path in (shim, native):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(path.name.encode())
    assert pins.native_binary(shim) == native.resolve()


def test_a_comparison_run_on_a_drifted_cli_is_refused_and_a_diagnostic_one_passes():
    pinned = {"claude": {"sha256": "aa", "version": "2.1.306"}}
    found = {"claude": {"path": "/bin/claude", "sha256": "bb", "version": "2.1.306"}}
    with pytest.raises(seats.SeatRefused, match="^SEAT_PIN_DRIFT: .*claude \\(/bin/claude\\): sha256: pinned aa, "
                                                "found bb.*update cli_pins"):
        pins.check_pins(pinned, found, purpose="comparison")
    pins.check_pins(pinned, found, purpose="diagnostic")
    pins.check_pins({}, found, purpose="comparison")                 # nothing pinned: recorded, never refused
    pins.check_pins(pinned, {"claude": {"sha256": "aa", "version": "2.1.306"}}, purpose="comparison")


@pytest.mark.parametrize("value", [[], {"claude": {}}, {"claude": {"sha": "x"}}, {"claude": {"version": 2}}])
def test_a_bad_pin_table_is_refused(value):
    with pytest.raises(seats.SeatRefused, match="^SEAT_PIN_TABLE: "):
        pins.check_pin_table(value)


@pytest.mark.parametrize("backend", ["claud", "jev", "mip:cc", "anthropic_api"])
def test_a_pin_for_a_backend_that_is_not_a_cli_seat_is_refused(backend):
    """A misspelt backend would pin nothing, so a comparison run on a drifted CLI would pass unwarned."""
    with pytest.raises(seats.SeatRefused, match=rf"^SEAT_PIN_TABLE: cli_pins names '{backend}', which is not a CLI "
                                                r"seat.*name one of \['claude', 'codex'\]"):
        pins.check_pin_table({backend: {"version": "2.1.306"}})
    assert pins.check_pin_table({"claude": {"version": "2.1.306"}}) == {"claude": {"version": "2.1.306"}}


def test_two_roles_on_one_backend_each_have_their_cli_checked():
    pinned = {"claude": {"sha256": "aa"}}
    observed = [("claude", {"path": "/bin/a", "sha256": "aa"}), ("claude", {"path": "/bin/b", "sha256": "bb"})]
    with pytest.raises(seats.SeatRefused, match=r"^SEAT_PIN_DRIFT: .*claude \(/bin/b\): sha256: pinned aa, found bb"):
        pins.check_pins(pinned, observed, purpose="comparison")


# ----- the replay seat ------------------------------------------------------------------------------------------------
def record_a_trip(folder: Path, replies, turns) -> Path:
    gw = ScriptedGateway(trip_dir=folder, replies=list(replies))
    gw.start_trip("static", [])
    for text in turns:
        gw.ask(GatewayTurn(text=text, image_paths=()))
    return folder


def test_replay_serves_the_recorded_replies_with_their_usage(tmp_path):
    recorded = record_a_trip(tmp_path / "old", ["Action: B", "Action: A"], ["step 1", "step 2"])
    gw = seats.make("replay", trip_dir=tmp_path / "new", recorded=recorded)
    gw.start_trip("static", [])
    assert [gw.ask(GatewayTurn(text=t, image_paths=())).raw_text for t in ("step 1", "step 2")] == \
        ["Action: B", "Action: A"]
    old, new = read_ledger(recorded / "usage.jsonl"), read_ledger(tmp_path / "new" / "usage.jsonl")
    assert [r["input_tokens"] for r in new] == [r["input_tokens"] for r in old]
    def prompts(folder):
        return [json.loads(p.read_text())["usage"]["prompt_sha256"] for p in sorted(folder.glob("calls/*/invocation.json"))]
    assert prompts(tmp_path / "new") == prompts(recorded)
    assert gw.checked == [True, True]
    calls = [json.loads(p.read_text())["usage"] for p in sorted((tmp_path / "new").glob("calls/*/invocation.json"))]
    assert [c["replay"] for c in calls] == [{"of": 1, "checked": True}, {"of": 2, "checked": True}]


def test_a_replayed_cost_is_marked_as_replayed_never_as_cli_spend(tmp_path):
    recorded = record_a_trip(tmp_path / "old", ["Action: B"], ["step 1"])
    invocation = next(recorded.glob("calls/*/invocation.json"))
    record = json.loads(invocation.read_text())
    record["usage"]["cost_usd"] = 0.25
    invocation.write_text(json.dumps(record))
    gw = ReplayGateway(trip_dir=tmp_path / "new", recorded=recorded)
    gw.start_trip("static", [])
    usage = gw.ask(GatewayTurn(text="step 1", image_paths=())).usage
    assert (usage["cost_usd"], usage["cost_source"]) == (0.25, "replay")
    assert read_ledger(tmp_path / "new")[0]["cost_source"] == "replay"


def test_a_record_without_prompt_hashes_replays_unchecked_and_says_so(tmp_path):
    recorded = record_a_trip(tmp_path / "old", ["Action: B"], ["step 1"])
    invocation = next(recorded.glob("calls/*/invocation.json"))
    record = json.loads(invocation.read_text())
    del record["usage"]["prompt_sha256"]
    invocation.write_text(json.dumps(record))
    gw = ReplayGateway(trip_dir=tmp_path / "new", recorded=recorded)
    gw.start_trip("static", [])
    assert gw.ask(GatewayTurn(text="anything", image_paths=())).usage["replay"] == {"of": 1, "checked": False}


def test_replay_refuses_a_prompt_the_record_did_not_answer(tmp_path):
    recorded = record_a_trip(tmp_path / "old", ["Action: B"], ["step 1"])
    gw = ReplayGateway(trip_dir=tmp_path / "new", recorded=recorded)
    gw.start_trip("static", [])
    with pytest.raises(GatewayError, match="REPLAY_DIVERGED: call 1 .* answered another prompt") as refused:
        gw.ask(GatewayTurn(text="something else", image_paths=()))
    assert refused.value.kind == "replay"


def test_a_diverged_replay_is_not_retried_and_leaves_the_record_whole(tmp_path):
    """A divergence is deterministic: call_model makes it the last attempt at once, and the cursor stays on the call
    the record holds, so no later recorded call is blamed or used up."""
    from mapnav_agent.loop import TripEnd, call_model
    recorded = record_a_trip(tmp_path / "old", ["Action: B", "Action: A", "Action: C"], ["step 1", "step 2", "step 3"])
    gw = ReplayGateway(trip_dir=tmp_path / "new", recorded=recorded)
    gw.start_trip("static", [])
    failures = []
    with pytest.raises(TripEnd):
        call_model(lambda: gw.ask(GatewayTurn(text="something else", image_paths=())), retries=2,
                   on_failure=lambda exc, failure: failures.append((str(exc), failure["final"])))
    assert len(failures) == 1 and failures[0][1] is True and "call 1 " in failures[0][0]
    assert gw._next == 0 and gw.checked == []
    assert gw.ask(GatewayTurn(text="step 1", image_paths=())).raw_text == "Action: B"


def test_replay_refuses_past_the_recorded_calls_and_a_folder_without_calls(tmp_path):
    recorded = record_a_trip(tmp_path / "old", ["Action: B"], ["step 1"])
    gw = ReplayGateway(trip_dir=tmp_path / "new", recorded=recorded)
    gw.start_trip("static", [])
    gw.ask(GatewayTurn(text="step 1", image_paths=()))
    with pytest.raises(GatewayError, match="REPLAY_EXHAUSTED: the record .* holds 1 calls"):
        gw.ask(GatewayTurn(text="step 2", image_paths=()))
    with pytest.raises(GatewayError, match="REPLAY_NO_RECORD: .* holds no recorded calls"):
        ReplayGateway(trip_dir=tmp_path / "x", recorded=tmp_path / "empty")


# ----- the API seats, against a local fake server ---------------------------------------------------------------------
class FakeAPI:
    """A local HTTP server answering each POST with the next scripted (status, JSON) pair; it keeps what it got."""

    def __init__(self, replies):
        self.replies, self.got = list(replies), []
        api = self

        class Handler(http.server.BaseHTTPRequestHandler):
            def do_POST(self):
                body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
                api.got.append({"path": self.path, "headers": dict(self.headers), "body": body})
                status, reply = api.replies.pop(0)
                data = json.dumps(reply).encode()
                self.send_response(status)
                self.send_header("Content-Length", str(len(data)))
                self.end_headers()
                self.wfile.write(data)

            def log_message(self, *args):
                pass

        self.server = http.server.HTTPServer(("127.0.0.1", 0), Handler)
        self.server.socket.settimeout(1.0)      # an accept that finds its connection gone returns, so serve_forever always sees a shutdown
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self):
        self.server.shutdown()
        self.server.server_close()


@pytest.fixture
def fake_api():
    servers = []

    def start(replies):
        servers.append(FakeAPI(replies))
        return servers[-1]
    yield start
    for server in servers:
        server.close()


def picture(folder: Path) -> Path:
    path = folder / "view.png"
    Image.new("RGB", (8, 8), (10, 20, 30)).save(path)
    return path


def anthropic_reply(text, **usage):
    return {"id": "msg_1", "model": "claude-opus-5-5", "content": [{"type": "text", "text": text}],
            "usage": {"input_tokens": 10, "output_tokens": 3, "cache_read_input_tokens": 0,
                      "cache_creation_input_tokens": 5, **usage}}


def test_the_anthropic_seat_holds_the_session_and_keeps_blocks_in_order(tmp_path, fake_api, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-test-secret")
    api = fake_api([(200, anthropic_reply("Action: B")), (200, anthropic_reply("Action: A"))])
    gw = seats.make("anthropic_api", model="claude-opus-5-5", trip_dir=tmp_path, base_url=api.url,
                    system_prompt="the task")
    gw.start_trip(NO_STATIC_PREFIX, [])
    image = picture(tmp_path)
    first = gw.ask(GatewayTurn.from_parts([("text", "Image 1:"), ("image", str(image)), ("text", "options")]))
    second = gw.ask(GatewayTurn(text="next", image_paths=()))
    assert (first.raw_text, second.raw_text) == ("Action: B", "Action: A")
    sent = api.got[1]["body"]
    assert api.got[0]["path"] == "/v1/messages" and sent["system"] == "the task"
    assert [m["role"] for m in sent["messages"]] == ["user", "assistant", "user"]
    assert [b["type"] for b in sent["messages"][0]["content"]] == ["text", "image", "text"]
    assert {k.lower(): v for k, v in api.got[0]["headers"].items()}["x-api-key"] == "sk-test-secret"
    assert first.usage["input_tokens"] == 15 and first.usage["cache_write_tokens"] == 5
    assert first.usage["cost_source"] == "price_table" and first.usage["cost_usd"] is not None
    written = "".join(p.read_text() for p in tmp_path.rglob("*") if p.is_file() and p.suffix in (".json", ".txt"))
    assert "sk-test-secret" not in written


def test_a_rollover_on_an_api_seat_sends_a_fresh_session(tmp_path, fake_api, monkeypatch):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "k")
    api = fake_api([(200, anthropic_reply("one")), (200, anthropic_reply("two"))])
    gw = seats.make("anthropic_api", model="claude-opus-5-5", trip_dir=tmp_path, base_url=api.url)
    gw.start_trip(NO_STATIC_PREFIX, [])
    gw.ask(GatewayTurn(text="a", image_paths=()))
    gw.rollover("")
    gw.ask(GatewayTurn(text="b", image_paths=()))
    assert len(api.got[1]["body"]["messages"]) == 1


@pytest.mark.parametrize("status, kind", [(429, "provider_account"), (529, "provider_outage"), (400, "failed")])
def test_an_api_error_status_is_the_gateways_failure_kind(tmp_path, fake_api, monkeypatch, status, kind):
    monkeypatch.setenv("ANTHROPIC_API_KEY", "sk-echo")
    api = fake_api([(status, {"error": {"message": "no, sk-echo"}})])
    gw = seats.make("anthropic_api", model="claude-opus-5-5", trip_dir=tmp_path, base_url=api.url)
    gw.start_trip("static", [])
    with pytest.raises(GatewayError) as failed:
        gw.ask(GatewayTurn(text="a", image_paths=()))
    assert failed.value.kind == kind and failed.value.provider["api_error_status"] == status
    assert "sk-echo" not in "".join(p.read_text() for p in tmp_path.rglob("*.txt"))


@pytest.mark.parametrize("seat, reply, kind", [
    ("anthropic_api", {**anthropic_reply("Action: "), "stop_reason": "max_tokens"}, "truncated"),
    ("anthropic_api", {**anthropic_reply(""), "stop_reason": "refusal"}, "refusal"),
    ("openai_api", {"choices": [{"message": {"content": "Action: "}, "finish_reason": "length"}]}, "truncated"),
    ("openai_api", {"choices": [{"message": {"content": None}, "finish_reason": "content_filter"}]}, "refusal")])
def test_a_reply_the_api_cut_or_refused_is_the_cli_gateways_failure_kind(tmp_path, fake_api, seat, reply, kind):
    """A reply stopped at the token limit is "truncated" and a refused one REFUSAL_KIND, as the CLI gateways class them,
    never a success."""
    api = fake_api([(200, reply)])
    gw = seats.make(seat, model="m", trip_dir=tmp_path, base_url=api.url, key_env=None)
    gw.start_trip("s", [])
    with pytest.raises(GatewayError, match=r"API stopped the reply") as failed:
        gw.ask(GatewayTurn(text="a", image_paths=()))
    assert failed.value.kind == kind and failed.value.usage["error"]


def test_an_api_call_that_times_out_is_a_timeout_not_an_unreachable_server(tmp_path):
    from urllib.error import URLError

    def slow(error):
        def http(url, body, headers, timeout):
            raise error
        return http
    for error in (TimeoutError("timed out"), URLError(TimeoutError("timed out"))):
        gw = OpenAIChatGateway(model="m", trip_dir=tmp_path / str(id(error)), key_env=None, http=slow(error))
        gw.start_trip("s", [])
        with pytest.raises(GatewayError, match="did not answer within") as failed:
            gw.ask(GatewayTurn(text="a", image_paths=()))
        assert failed.value.kind == "timeout"
    gw = OpenAIChatGateway(model="m", trip_dir=tmp_path / "refused", key_env=None,
                           http=slow(URLError(ConnectionRefusedError("refused"))))
    gw.start_trip("s", [])
    with pytest.raises(GatewayError, match="could not be reached") as failed:
        gw.ask(GatewayTurn(text="a", image_paths=()))
    assert failed.value.kind == "launch"


def test_an_api_seat_without_its_key_is_refused_before_anything_is_sent(tmp_path, monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(GatewayError, match="SEAT_NO_KEY: the anthropic_api seat reads its key from ANTHROPIC_API_KEY"):
        seats.make("anthropic_api", model="claude-opus-5-5", trip_dir=tmp_path)


def test_the_openai_compatible_seat_runs_a_local_server_without_a_key(tmp_path, fake_api, monkeypatch):
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    reply = {"model": "qwen3-vl", "choices": [{"message": {"role": "assistant", "content": "Action: C"}}],
             "usage": {"prompt_tokens": 12, "completion_tokens": 2, "prompt_tokens_details": {"cached_tokens": 4}}}
    api = fake_api([(200, reply)])
    gw = seats.make("openai_api", model="qwen3-vl", trip_dir=tmp_path, base_url=api.url + "/v1", key_env=None,
                    system_prompt="sys")
    gw.start_trip(NO_STATIC_PREFIX, [])
    out = gw.ask(GatewayTurn.from_parts([("text", "Image 1:"), ("image", str(picture(tmp_path))), ("text", "go")]))
    got = api.got[0]
    assert got["path"] == "/v1/chat/completions" and "Authorization" not in got["headers"]
    assert got["body"]["messages"][0] == {"role": "system", "content": "sys"}
    assert [b["type"] for b in got["body"]["messages"][1]["content"]] == ["text", "image_url", "text"]
    assert out.raw_text == "Action: C" and out.usage["cache_read_tokens"] == 4 and out.usage["cost_usd"] is None
    request = json.loads((Path(out.record_path) / "api_request.json").read_text())
    assert "base64 chars" in json.dumps(request)                    # pictures recorded by size, not their bytes


def test_an_unusable_api_reply_is_a_parse_failure(tmp_path, fake_api):
    api = fake_api([(200, {"choices": []})])
    gw = OpenAIChatGateway(model="m", trip_dir=tmp_path, base_url=api.url, key_env=None)
    gw.start_trip("s", [])
    with pytest.raises(GatewayError, match="an unusable openai_api reply") as failed:
        gw.ask(GatewayTurn(text="a", image_paths=()))
    assert failed.value.kind == "parse"


def test_the_api_seats_record_against_the_same_schema(tmp_path):
    assert AnthropicMessagesGateway.backend == "anthropic_api"
    rec = seats.record_for("anthropic_api", model="claude-opus-5-5", tool_surface="none",
                           session_policy="fresh_per_call")
    assert rec.wire.startswith("anthropic-messages") and rec.price_row == "claude-opus-5-5"


def test_a_cli_gateway_s_seat_pins_its_binary_with_the_gateway_s_own_version_probe(tmp_path):
    cli = fake_cli(tmp_path, version="9.9.9")

    def transport(argv, **kwargs):          # the gateway's stand-in: only the version probe is asked here
        assert argv[1:] == ["--version"]
        return subprocess.CompletedProcess(argv, 0, "9.9.9 (Claude Code)", "")
    gw = gateways.make_gateway("claude", model="claude-opus-5-5", effort="low", trip_dir=str(tmp_path / "t"),
                               executable=str(cli), transport=transport)
    rec = seats.gateway_seat(gw, tool_surface="none", session_policy="fresh_per_call")
    assert rec.seat == "claude" and rec.price_row == "claude-opus-5-5"
    assert rec.client == {"path": str(cli), "native": str(cli.resolve()),
                          "sha256": hashlib.sha256(cli.read_bytes()).hexdigest(), "version": "9.9.9"}
