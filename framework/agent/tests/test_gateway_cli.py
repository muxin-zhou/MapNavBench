"""The gateways' CLI backends offline: argv, sessions, stdin layout, usage parsing (live fixtures), error paths."""
import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from mapnav_agent.gateways import (CLAUDE_MAX_SESSION_IMAGE_BYTES, GATEWAY_RETRIES, IMAGE_BOUND_KIND, REFUSAL_KIND,
                                   NO_STATIC_PREFIX, NOT_RETRIED_KINDS, PROVIDER_ACCOUNT_KIND, PROVIDER_FAILURE_KINDS,
                                   PROVIDER_OUTAGE_KIND, ClaudeCLIGateway, CodexCLIGateway, GatewayError, GatewayTurn,
                                   SessionGateway, check_config, make_gateway, read_ledger)
from mapnav_agent.gateways.base import FORBIDDEN_ENV_KEYS, WORK_DIR
from mapnav_agent.gateways.claude_cli import parse_stream_json
from mapnav_agent.gateways.codex_cli import parse_codex_events

FIXTURES = Path(__file__).parent / "fixtures" / "gateway_cli"


def fixture(name):
    return (FIXTURES / name).read_text()


CLAUDE_VERSION_OUTPUT = "2.1.306 (Claude Code)\n"     # the real clients' `--version` output (2026-10-21)
CODEX_VERSION_OUTPUT = "codex-cli 0.157.0\n"


class FakeTransport:
    """Stands in for run_process: records each call and returns queued stdout (or raises). A client's ``--version``
    probe is answered apart (``version``: its stdout, or an exception to raise), kept in ``version_calls``."""

    def __init__(self, outputs, version=CLAUDE_VERSION_OUTPUT):
        self.outputs, self.calls, self.version, self.version_calls = list(outputs), [], version, []

    def __call__(self, argv, *, input_text, cwd, timeout_s, env):
        if list(argv[1:]) == ["--version"]:
            self.version_calls.append({"argv": list(argv), "stdin": input_text, "cwd": cwd, "env": dict(env)})
            if isinstance(self.version, BaseException):
                raise self.version
            code, stdout = self.version if isinstance(self.version, tuple) else (0, self.version)
            return subprocess.CompletedProcess(argv, code, stdout, "version stderr")
        self.calls.append({"argv": list(argv), "stdin": input_text, "cwd": cwd, "env": dict(env), "timeout": timeout_s})
        out = self.outputs.pop(0)
        if isinstance(out, BaseException):
            raise out
        code, stdout = out if isinstance(out, tuple) else (0, out)
        return subprocess.CompletedProcess(argv, code, stdout, "stderr text")


@pytest.fixture
def png(tmp_path):
    def make(name, colour="red"):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (64, 64), colour).save(path)
        return str(path)
    return make


@pytest.fixture
def secret_env(monkeypatch):
    for key in FORBIDDEN_ENV_KEYS:
        monkeypatch.setenv(key, f"secret-{key}")


def claude(tmp_path, outputs, version=CLAUDE_VERSION_OUTPUT, **kw):
    fake = FakeTransport(outputs, version)
    gw = make_gateway("claude", model="sonnet", effort="low", trip_dir=str(tmp_path / "trip"), transport=fake, **kw)
    return gw, fake


def codex(tmp_path, outputs, version=CODEX_VERSION_OUTPUT, **kw):
    fake = FakeTransport(outputs, version)
    gw = make_gateway("codex", model="gpt-6-astra", effort="low", trip_dir=str(tmp_path / "trip"), transport=fake, **kw)
    return gw, fake


def no_secrets(call):
    assert not set(FORBIDDEN_ENV_KEYS) & set(call["env"])
    assert not any("secret-" in arg for arg in call["argv"])
    assert "--strict-config" not in call["argv"]


# -- Claude ---------------------------------------------------------------------------------------------
def test_the_claude_cli_reads_nothing_from_the_repository_or_the_machine(tmp_path, png):
    """A model reads only what its harness sends. The trip folder (the CLI's working directory) sits inside the
    repository, whose CLAUDE.md and AGENTS.md are instructions for people and coding agents: safe mode keeps them and
    every other customization (skills, plugins, hooks, MCP servers, custom commands) out, restricted mode with no tools
    and no setting sources keeps the machine's settings out, the MCP configuration is empty and strict, and the
    system prompt is the harness's own."""
    from mapnav_agent.gateways.claude_cli import EMPTY_MCP_CONFIG
    gw, fake = claude(tmp_path, [fixture("claude_turn1.jsonl")], system_prompt="THE HARNESS'S SYSTEM PROMPT")
    gw.start_trip("STATIC", [png("map")])
    gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"
    gw.ask(GatewayTurn("turn one", ()))
    argv = fake.calls[0]["argv"]
    for flag in ("--safe-mode", "--restricted", "--strict-mcp-config", "--disable-slash-commands"):
        assert flag in argv, flag
    assert argv[argv.index("--setting-sources") + 1] == "" and argv[argv.index("--tools") + 1] == ""
    assert argv[argv.index("--mcp-config") + 1] == EMPTY_MCP_CONFIG == '{"mcpServers":{}}'
    assert argv[argv.index("--system-prompt") + 1] == "THE HARNESS'S SYSTEM PROMPT"
    assert "--append-system-prompt" not in argv and "--add-dir" not in argv


def test_claude_session_argv_stdin_and_usage(tmp_path, png, secret_env):
    gw, fake = claude(tmp_path, [fixture("claude_turn1.jsonl"), fixture("claude_turn2.jsonl")])
    sid = "00000006-0000-4000-8000-000000000006"
    map_png, view = png("map"), png("view", "blue")
    gw.start_trip("STATIC", [map_png])
    gw.new_session_id = lambda: sid        # the fixtures carry this session id
    r1 = gw.ask(GatewayTurn("turn one", ()))
    r2 = gw.ask(GatewayTurn("turn two", (view,)))
    first, second = fake.calls
    for call in fake.calls:
        no_secrets(call)
        assert call["cwd"] == str((tmp_path / "trip" / WORK_DIR).resolve())
        argv = call["argv"]
        assert "--exclude-dynamic-system-prompt-sections" in argv and "--no-session-persistence" not in argv
        assert argv[argv.index("--tools") + 1] == "" and argv[argv.index("--model") + 1] == "sonnet"
        assert argv[argv.index("--effort") + 1] == "low"
    assert first["argv"][-2:] == ["--session-id", sid] and second["argv"][-2:] == ["--resume", sid]
    c1 = json.loads(first["stdin"])["message"]["content"]
    c2 = json.loads(second["stdin"])["message"]["content"]
    assert [b["type"] for b in c1] == ["text", "image", "text"] and c1[0]["text"] == "STATIC"
    assert c1[1]["source"]["media_type"] == "image/png"
    assert [b["type"] for b in c2] == ["text", "image"] and c2[0]["text"] == "turn two"
    assert r1.raw_text == "Red" and r2.raw_text.startswith("My previous answer")
    assert (r1.usage["input_tokens"], r1.usage["cache_write_tokens"], r1.usage["cache_read_tokens"]) == (12493, 12491, 0)
    assert (r2.usage["input_tokens"], r2.usage["cache_read_tokens"], r2.usage["output_tokens"]) == (12640, 12148, 12)
    assert r1.usage["cost_usd"] == pytest.approx(0.050008) and r2.usage["cost_usd"] == pytest.approx(0.0032988)
    assert r2.usage["model_reported"] == "claude-sonnet-5-5" and r2.usage["session_id"] == sid
    assert gw.context_tokens_estimate() == 12652
    rec = Path(r2.record_path)
    assert (rec / "reply.txt").read_text() == r2.raw_text and (rec / "stdout.txt").exists()
    req = json.loads((rec / "request.json").read_text())
    assert req["resume_session_id"] == sid and req["sent_image_paths"] == [str(Path(view).resolve())]
    assert len(read_ledger(tmp_path / "trip")) == 2


def test_claude_static_prefix_identical_after_rollover(tmp_path, png):
    out = fixture("claude_turn1.jsonl")
    gw, fake = claude(tmp_path, [out.replace("00000006-0000-4000-8000-000000000006", f"s{i}") for i in range(2)])
    gw.start_trip("STATIC", [png("map")])
    ids = iter(["s0", "s1"])
    gw.new_session_id = lambda: next(ids)
    gw.ask(GatewayTurn("turn one", ()))
    gw.rollover("MEMORY INDEX")
    assert gw.context_tokens_estimate() == 0 and gw.session_index == 1
    gw.ask(GatewayTurn("turn after rollover", ()))
    c1, c2 = (json.loads(call["stdin"])["message"]["content"] for call in fake.calls)
    assert json.dumps(c1[:2]) == json.dumps(c2[:2])               # byte-identical static prefix
    assert [b.get("text") for b in c2[2:]] == ["MEMORY INDEX", "turn after rollover"]
    assert fake.calls[1]["argv"][-2:] == ["--session-id", "s1"]


def test_a_turn_with_parts_sends_its_texts_and_pictures_in_their_order(tmp_path, png):
    """GatewayTurn.from_parts (a baseline's "Image i:" label before each picture, then its prompt: MapGPT's message):
    the Claude CLI's one user message holds the blocks in exactly that order; with no static prefix (an empty static
    text) the message is the turn alone; the records read the turn's text (its texts joined) and its pictures."""
    gw, fake = claude(tmp_path, [fixture("claude_turn1.jsonl")], system_prompt="TASK DESCRIPTION")
    gw.start_trip(NO_STATIC_PREFIX, [], channels=())
    gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"
    one, two = png("one"), png("two", "blue")
    turn = GatewayTurn.from_parts([("text", "Image 1:"), ("image", one), ("text", "Image 2:"), ("image", two),
                                   ("text", "Instruction: go")], channels=("rgb:front",))
    assert turn.text == "Image 1:\n\nImage 2:\n\nInstruction: go" and turn.image_paths == (one, two)
    reply = gw.ask(turn)
    content = json.loads(fake.calls[0]["stdin"])["message"]["content"]
    assert [b["type"] for b in content] == ["text", "image", "text", "image", "text"]
    assert [b.get("text") for b in content] == ["Image 1:", None, "Image 2:", None, "Instruction: go"]
    argv = fake.calls[0]["argv"]
    assert argv[argv.index("--system-prompt") + 1] == "TASK DESCRIPTION"
    request = json.loads((Path(reply.record_path) / "request.json").read_text())
    assert request["sent_image_paths"] == [str(Path(one).resolve()), str(Path(two).resolve())]
    assert (Path(reply.record_path) / "prompt.txt").read_text() == turn.text


def test_a_turn_whose_parts_disagree_with_it_is_refused_before_the_cli_runs(tmp_path, png):
    gw, fake = claude(tmp_path, [])
    gw.start_trip(NO_STATIC_PREFIX, [], channels=())
    one = png("one")
    good = GatewayTurn.from_parts([("text", "Image 1:"), ("image", one), ("text", "go")])
    for bad, words in ((GatewayTurn("other text", good.image_paths, parts=good.parts), "disagree"),
                       (GatewayTurn(good.text, (), parts=good.parts), "disagree"),
                       (GatewayTurn.from_parts([("text", ""), ("image", one)]), "empty"),
                       (GatewayTurn.from_parts([("audio", one)]), "text and image blocks")):
        with pytest.raises(GatewayError, match=words) as refused:
            gw.ask(bad)
        assert refused.value.kind == "config" and refused.value.sent is False
    assert fake.calls == [] and not (tmp_path / "trip" / "calls" / "0001").exists()


def test_a_static_prefix_with_pictures_needs_its_text(tmp_path, png):
    gw, _ = claude(tmp_path, [])
    with pytest.raises(GatewayError, match="needs its text"):
        gw.start_trip(NO_STATIC_PREFIX, [png("map")])


@pytest.mark.parametrize("static_text", ["", 7])
def test_an_empty_static_text_is_refused_no_static_prefix_is_said_explicitly(tmp_path, png, static_text):
    """A harness whose static text came out empty by mistake is refused, as before the no-prefix option: only
    NO_STATIC_PREFIX (None) opens a trip without a static prefix."""
    gw, fake = claude(tmp_path, [])
    with pytest.raises(GatewayError, match="nonempty string") as refused:
        gw.start_trip(static_text, [])
    assert refused.value.kind == "config" and fake.calls == []
    with pytest.raises(GatewayError, match="before start_trip"):
        gw.ask(GatewayTurn("go", ()))


def test_a_backend_that_cannot_keep_the_order_refuses_an_interleaved_turn_before_sending(tmp_path, png):
    """The Codex CLI joins a turn's texts and attaches its pictures: a turn whose blocks interleave (a text after a
    picture) would reach the model in another order without a word, so it is refused, kind config, before the CLI
    runs. Blocks that do not interleave (texts, then pictures) send what they say."""
    gw, fake = codex(tmp_path, [fixture("codex_turn1.jsonl")])
    gw.start_trip(NO_STATIC_PREFIX, [], channels=())
    one = png("one")
    interleaved = GatewayTurn.from_parts([("text", "Image 1:"), ("image", one), ("text", "go")])
    with pytest.raises(GatewayError, match="cannot keep a turn's blocks in their order") as refused:
        gw.ask(interleaved)
    assert refused.value.kind == "config" and refused.value.sent is False and fake.calls == []
    assert not (tmp_path / "trip" / "calls" / "0001").exists()
    gw.ask(GatewayTurn.from_parts([("text", "Image 1:"), ("text", "go"), ("image", one)]))
    assert len(fake.calls) == 1
    assert CodexCLIGateway.keeps_block_order is False and ClaudeCLIGateway.keeps_block_order is True
    assert SessionGateway.keeps_block_order is False      # a backend that does not say so is taken not to


def test_parse_stream_json_errors():
    assert parse_stream_json("not json\n").error_kind == "parse"
    failed = json.dumps({"type": "result", "subtype": "error_during_execution", "is_error": True,
                         "session_id": "x", "usage": {}})
    inv = parse_stream_json(failed)
    assert inv.error_kind == "failed" and inv.tokens["input_tokens"] is None


def _assistant(block, parent=None):
    """One assistant event of the Claude CLI's stream (the CLI streams one content block an event)."""
    return {"type": "assistant", "message": {"role": "assistant", "content": [block]}, "parent_tool_use_id": parent,
            "session_id": "s"}


def _text(text):
    return {"type": "text", "text": text}


THINKING_BLOCK = {"type": "thinking", "thinking": "", "signature": "sig"}


def _stream(*events, result):
    """``events`` closed by a result event whose ``result`` is ``result``."""
    closing = {"type": "result", "subtype": "success", "is_error": False, "result": result, "session_id": "s",
               "usage": {}}
    return "".join(json.dumps(event) + "\n" for event in (*events, closing))


def test_a_reply_written_in_several_text_blocks_is_read_whole(tmp_path):
    """The reply is every text block of the call's final assistant turn, joined in order with no separator; the result
    event's ``result`` holds the last block alone. claude_reply_in_blocks.jsonl is area mlC's L1 parse call of
    2026-10-27 (client 2.1.312) cut to its events' shapes, its texts shortened: a message (thinking, text), the CLI's
    own user event when the reply reached the output cap ("Output token limit hit. Resume directly ...",
    ``isSynthetic``), a second message (thinking, the text that resumes the first), and the result event, whose
    ``result`` is the second text alone; read from it, the parse failed its schema although the model had written it
    whole. Everything else the Invocation reads still comes from the result event. Text, thinking, text in one
    message is read whole too; an earlier turn's text (before a user event the CLI did not make, or before an earlier
    result event) and a subagent's are not the reply; a turn with no text block falls back to ``result``."""
    recorded = fixture("claude_reply_in_blocks.jsonl")
    events = [json.loads(line) for line in recorded.splitlines()]
    texts = [block["text"] for event in events if event["type"] == "assistant"
             for block in event["message"]["content"] if block["type"] == "text"]
    whole = "".join(texts)
    assert len(texts) == 2 and events[-1]["result"] == texts[1] != whole
    fence = "`" * 3
    assert json.loads(whole.removeprefix(fence + "json\n").removesuffix(fence))["nodes"]   # the two halves: one JSON
    inv = parse_stream_json(recorded)
    assert inv.error is None and inv.raw_text == whole
    assert (inv.session_id, inv.model_reported, inv.cost_usd) == (events[-1]["session_id"], "claude-opus-5-5", 3.913231)
    assert (inv.tokens["input_tokens"], inv.tokens["output_tokens"], inv.tokens["reasoning_tokens"]) == (
        147941, 140361, 124173)
    gw, _ = claude(tmp_path, [recorded])                       # through the gateway: returned and recorded whole
    gw.new_session_id = lambda: events[-1]["session_id"]
    gw.start_trip("STATIC", [])
    reply = gw.ask(GatewayTurn("parse the map", ()))
    assert reply.raw_text == whole == (Path(reply.record_path) / "reply.txt").read_text()

    call = '{"tool": "observe", "target": "world"}'
    one_message = _stream(_assistant(_text("I see the shelter. ")), _assistant(THINKING_BLOCK),
                          _assistant(_text("a subagent's words"), parent="toolu_1"), _assistant(_text(call)),
                          result=call)
    assert parse_stream_json(one_message).raw_text == "I see the shelter. " + call
    earlier_turn = _stream(_assistant(_text("an earlier answer")),
                           {"type": "user", "message": {"role": "user", "content": [_text("next")]}},
                           _assistant(_text("this answer")), result="this answer")
    assert parse_stream_json(earlier_turn).raw_text == "this answer"
    two_results = _stream(_assistant(_text("first")), result="first") + _stream(_assistant(_text("second")),
                                                                                 result="second")
    assert parse_stream_json(two_results).raw_text == "second"
    assert parse_stream_json(_stream(_assistant(THINKING_BLOCK), result="the result")).raw_text == "the result"
    limit = fixture("claude_usage_limit.jsonl")                # no assistant event: the result event's text
    assert parse_stream_json(limit).raw_text == json.loads(limit.splitlines()[-1])["result"]


def test_the_cli_s_own_assistant_text_is_not_the_reply():
    """A message the CLI writes itself names the model "<synthetic>" (an API error's text, "No response requested."):
    it is no part of the model's reply; a turn with only such text falls back to the result event's ``result``."""
    from mapnav_agent.gateways.claude_cli import SYNTHETIC_MODEL
    synthetic = {**_assistant(_text("No response requested.")), "message": {
        "role": "assistant", "model": SYNTHETIC_MODEL, "content": [_text("No response requested.")]}}
    assert SYNTHETIC_MODEL == "<synthetic>"
    assert parse_stream_json(_stream(_assistant(_text("the answer")), synthetic,
                                     result="No response requested.")).raw_text == "the answer"
    assert parse_stream_json(_stream(synthetic, result="API Error: 500")).raw_text == "API Error: 500"


def test_only_a_top_level_user_event_starts_a_new_turn():
    """A user event with a parent_tool_use_id is a subagent's (its tool's result, its prompt): the main turn goes on
    across it, so the text before it is still the reply's; a top-level user event starts a new turn."""
    subagents = {"type": "user", "parent_tool_use_id": "toolu_1",
                 "message": {"role": "user", "content": [_text("the subagent's input")]}}
    top_level = {"type": "user", "parent_tool_use_id": None,
                 "message": {"role": "user", "content": [_text("next")]}}
    across = _stream(_assistant(_text("first half, ")), subagents, _assistant(_text("second half")),
                     result="second half")
    assert parse_stream_json(across).raw_text == "first half, second half"
    after = _stream(_assistant(_text("an earlier answer")), top_level, _assistant(_text("this answer")),
                    result="this answer")
    assert parse_stream_json(after).raw_text == "this answer"


def test_claude_error_paths_and_first_call_retry(tmp_path, png):
    timeout = subprocess.TimeoutExpired(["claude"], 5, output="partial", stderr="")
    gw, fake = claude(tmp_path, [timeout, (1, ""), "garbage", fixture("claude_turn1.jsonl")])
    gw.start_trip("STATIC", [])
    kinds = []
    for _ in range(3):
        with pytest.raises(GatewayError) as err:
            gw.ask(GatewayTurn("t", ()))
        assert Path(err.value.record_path).is_dir()
        kinds.append(err.value.kind)
    assert kinds == ["timeout", "exit", "parse"]
    # every failed first call leaves the session unopened: each retry mints a new --session-id
    ids = [call["argv"][-1] for call in fake.calls]
    assert all(call["argv"][-2] == "--session-id" for call in fake.calls) and len(set(ids)) == 3
    rows = read_ledger(tmp_path / "trip")
    assert [bool(row["error"]) for row in rows] == [True, True, True]
    assert gw.session_id is None


def test_claude_refuses_a_call_past_its_image_bound_before_the_cli_runs(tmp_path, png):
    """On the Claude CLI's own bound: the call that would pass it never reaches the CLI (no process, no record)."""
    gw, fake = claude(tmp_path, [fixture("claude_turn1.jsonl")])
    map_png = png("map")
    gw.start_trip("STATIC", [map_png])
    gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"   # the fixture carries this session id
    gw.ask(GatewayTurn("turn one", ()))
    held = gw.session_image_bytes
    assert held == Path(map_png).stat().st_size
    view = tmp_path / "view.png"                               # a PNG header, then bytes up to one past the bound
    view.write_bytes(b"\x89PNG\r\n\x1a\n" + bytes(CLAUDE_MAX_SESSION_IMAGE_BYTES - held + 1 - 8))
    with pytest.raises(GatewayError) as refused:
        gw.ask(GatewayTurn("turn two", (str(view),)))
    assert refused.value.kind == IMAGE_BOUND_KIND and refused.value.record_path is None
    assert f"past its bound of {CLAUDE_MAX_SESSION_IMAGE_BYTES}" in str(refused.value)
    assert len(fake.calls) == 1 and sorted(p.name for p in gw.calls_dir.iterdir()) == ["0001"]
    assert len(read_ledger(tmp_path / "trip")) == 1 and gw.session_image_bytes == held


def test_claude_rejects_unknown_effort(tmp_path):
    with pytest.raises(GatewayError):
        make_gateway("claude", model="sonnet", effort="ultra", trip_dir=str(tmp_path))


# -- Codex ----------------------------------------------------------------------------------------------
def test_codex_exec_then_resume(tmp_path, png, secret_env):
    gw, fake = codex(tmp_path, [fixture("codex_turn1.jsonl"), fixture("codex_turn2.jsonl")])
    thread = "0000001d-0000-7000-8000-00000000001d"
    map_png, view = png("map"), png("view", "blue")
    gw.start_trip("STATIC", [map_png])
    r1 = gw.ask(GatewayTurn("turn one", (view,)))
    r2 = gw.ask(GatewayTurn("turn two", (view,)))
    first, second = fake.calls
    for call in fake.calls:
        no_secrets(call)
        assert call["cwd"] == str((tmp_path / "trip" / WORK_DIR).resolve())
        argv = call["argv"]
        assert argv[argv.index("-m") + 1] == "gpt-6-astra" and 'model_reasoning_effort="low"' in argv
        assert 'sandbox_mode="read-only"' in argv and "shell_tool" in argv and "--json" in argv
    assert first["argv"][1:3] == ["exec", "--json"] and first["argv"][-2:] == ["--", "-"]
    images = [first["argv"][i + 1] for i, a in enumerate(first["argv"]) if a == "--image"]
    assert images == [str(Path(map_png).resolve()), str(Path(view).resolve())]   # static first, then turn
    assert first["stdin"] == "STATIC\n\nturn one"
    assert second["argv"][1:3] == ["exec", "resume"] and second["argv"][-3:] == ["--", thread, "-"]
    assert [second["argv"][i + 1] for i, a in enumerate(second["argv"]) if a == "--image"] == [str(Path(view).resolve())]
    assert second["stdin"] == "turn two"
    # the CLI reports session-cumulative usage; the gateway reports per call
    assert (r1.usage["input_tokens"], r1.usage["cache_read_tokens"], r1.usage["output_tokens"]) == (16189, 0, 5)
    assert (r2.usage["input_tokens"], r2.usage["cache_read_tokens"], r2.usage["output_tokens"]) == (16254, 16000, 5)
    assert r2.usage["session_id"] == thread and gw.context_tokens_estimate() == 16259
    assert gw.totals()["cache_read_share"] == pytest.approx(16000 / (16189 + 16254))


def test_codex_failures(tmp_path):
    failed = "\n".join(json.dumps(e) for e in [{"type": "thread.started", "thread_id": "t1"},
                                               {"type": "turn.failed", "error": {"message": "boom"}}])
    gw, fake = codex(tmp_path, [failed, (1, ""), fixture("codex_turn1.jsonl"), (0, "{}")])
    gw.start_trip("STATIC", [])
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("t", ()))
    assert err.value.kind == "failed"
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("t", ()))
    assert err.value.kind == "exit"
    gw.ask(GatewayTurn("t", ()))                             # still a first call: no resume yet
    assert all("resume" not in call["argv"] for call in fake.calls)
    with pytest.raises(GatewayError) as err:                 # resumed call with no turn.completed
        gw.ask(GatewayTurn("t", ()))
    assert err.value.kind == "parse" and "resume" in fake.calls[-1]["argv"]


def test_parse_codex_events_incomplete():
    out = json.dumps({"type": "turn.failed", "error": {"message": "Incomplete response returned, reason: max"}})
    assert parse_codex_events(out).error_kind == "truncated"


def test_codex_refuses_commas_and_bad_effort(tmp_path, png):
    with pytest.raises(GatewayError):
        make_gateway("codex", model="m", effort="ultra", trip_dir=str(tmp_path))
    with pytest.raises(GatewayError):
        make_gateway("codex", model="m", effort="low", trip_dir=str(tmp_path / "a,b"))


@pytest.mark.parametrize("backend, kw, words", [
    ("claude", {"effort": "ultra"}, "Claude CLI effort must be one of"),
    ("codex", {"effort": "ultra"}, "Codex CLI effort must be one of"),
    ("codex", {"trip": "a,b"}, "comma"),
    ("claude", {"model": " "}, "model must be explicit"),
    ("claude", {"timeout_s": 0}, "timeout_s must be positive"),
    ("nosuch", {}, "unknown backend"),
])
def test_check_config_refuses_what_the_constructor_refuses_and_creates_nothing(tmp_path, backend, kw, words):
    """gateways.check_config (asked by a caller that must refuse before it makes the trip folder) and make_gateway
    refuse the same arguments with the same message, and neither leaves the trip folder behind."""
    args = {"model": kw.get("model", "m"), "effort": kw.get("effort", "low"),
            "trip_dir": str(tmp_path / kw.get("trip", "trip")), "timeout_s": kw.get("timeout_s", 60.0)}
    with pytest.raises(GatewayError, match=words) as checked:
        check_config(backend, **args)
    with pytest.raises(GatewayError, match=words) as made:
        make_gateway(backend, **args)
    assert str(checked.value) == str(made.value) and checked.value.kind == made.value.kind == "config"
    assert list(tmp_path.iterdir()) == []


def test_missing_image_is_refused_before_any_call(tmp_path):
    gw, fake = codex(tmp_path, [])
    gw.start_trip("STATIC", [])
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("t", (str(tmp_path / "nope.png"),)))
    assert err.value.kind == "image" and not fake.calls


# -- the client's version ---------------------------------------------------------------------------------
def test_each_call_records_the_claude_clients_version_probed_once(tmp_path, png, secret_env):
    """The Claude CLI's `--version`, run once (at the first call) with the call's stripped environment and working
    directory and no other flag, is in every call's invocation.json (`client`) and usage (`client_version`), in the
    ledger rows and in the totals with the models requested and reported (the alias `sonnet` resolved: recorded)."""
    gw, fake = claude(tmp_path, [fixture("claude_turn1.jsonl"), fixture("claude_turn2.jsonl")])
    gw.start_trip("STATIC", [png("map")])
    gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"
    replies = [gw.ask(GatewayTurn("turn one", ())), gw.ask(GatewayTurn("turn two", ()))]
    assert len(fake.version_calls) == 1 and len(fake.calls) == 2
    probe = fake.version_calls[0]
    assert probe["argv"] == [gw.executable, "--version"] and probe["stdin"] == ""
    assert probe["cwd"] == fake.calls[0]["cwd"] and probe["env"] == fake.calls[0]["env"]
    assert not set(FORBIDDEN_ENV_KEYS) & set(probe["env"])
    for reply in replies:
        invocation = json.loads((Path(reply.record_path) / "invocation.json").read_text())
        assert invocation["client"] == {"argv": [gw.executable, "--version"], "output": "2.1.306 (Claude Code)",
                                        "version": "2.1.306", "error": None}
        assert invocation["usage"]["client_version"] == reply.usage["client_version"] == "2.1.306"
    assert [row["client_version"] for row in read_ledger(tmp_path / "trip")] == ["2.1.306", "2.1.306"]
    totals = gw.totals()
    assert totals["client_versions"] == ["2.1.306"] and totals["calls_without_client_version"] == 0
    assert totals["models_requested"] == ["sonnet"] and totals["models_reported"] == ["claude-sonnet-5-5"]
    assert totals["models_reported_not_requested"] == ["claude-sonnet-5-5"]
    assert totals["calls_without_model_reported"] == 0


def test_the_codex_clients_version_takes_the_calls_environment(tmp_path, png):
    gw, fake = codex(tmp_path, [fixture("codex_turn1.jsonl")], codex_home=str(tmp_path / "home"))
    gw.start_trip("STATIC", [])
    reply = gw.ask(GatewayTurn("turn one", ()))
    assert fake.version_calls[0]["env"] == fake.calls[0]["env"] and fake.calls[0]["env"]["CODEX_HOME"]
    assert reply.usage["client_version"] == "0.157.0"
    totals = gw.totals()           # the Codex CLI reports no model id: requested only
    assert totals["models_requested"] == ["gpt-6-astra"] and totals["models_reported"] == []
    assert totals["calls_without_model_reported"] == 1
    assert reply.usage["model_snapshot"] is None          # so no snapshot either: counted, never guessed
    assert totals["model_snapshots"] == [] and totals["calls_without_model_snapshot"] == 1


def test_each_claude_call_records_the_model_snapshot_its_client_reported(tmp_path, png):
    """The snapshot is the reported id that is the requested one or extends it (an alias's dated id), else the only
    reported id (an alias the client resolved); it is in the usage, the ledger row and the totals."""
    gw, _ = claude(tmp_path, [fixture("claude_turn1.jsonl"), fixture("claude_turn2.jsonl")])
    gw.start_trip("STATIC", [png("map")])
    gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"
    replies = [gw.ask(GatewayTurn("turn one", ())), gw.ask(GatewayTurn("turn two", ()))]
    assert [r.usage["model_snapshot"] for r in replies] == ["claude-sonnet-5-5", "claude-sonnet-5-5"]
    assert [row["model_snapshot"] for row in read_ledger(tmp_path / "trip")] == ["claude-sonnet-5-5"] * 2
    assert gw.totals()["model_snapshots"] == ["claude-sonnet-5-5"]
    assert gw.totals()["calls_without_model_snapshot"] == 0


@pytest.mark.parametrize("requested, reported, snapshot", [
    ("claude-opus-5-5", "claude-opus-5-5-20261001", "claude-opus-5-5-20261001"),
    ("claude-opus-5-5", "claude-haiku-5,claude-opus-5-5-20261001", "claude-opus-5-5-20261001"),
    ("claude-opus-5-5", "claude-opus-5-5", "claude-opus-5-5"),
    ("opus", "claude-opus-5-5-20261001", "claude-opus-5-5-20261001"),
    ("opus", "claude-haiku-5,claude-opus-5-5", None),          # an alias and two ids: not singled out
    ("claude-opus-5-5", "claude-opus-5-5-a,claude-opus-5-5-b", None),
    ("claude-opus-5-5", None, None),
])
def test_a_snapshot_is_the_reported_id_of_the_requested_model_or_none(requested, reported, snapshot):
    from mapnav_agent.gateways.ledger import model_snapshot
    assert model_snapshot(requested, reported) == snapshot


@pytest.mark.parametrize("version, error", [
    (OSError("no such file"), "could not be run: OSError: no such file"),
    (subprocess.TimeoutExpired(["claude", "--version"], 30), "timed out after 30 s"),
    ((3, "boom"), "exited 3: version stderr"),
    ("Claude Code\n", "no version number in its output"),
])
def test_a_failed_version_probe_is_recorded_never_fatal_and_never_retried(tmp_path, png, version, error):
    gw, fake = claude(tmp_path, [fixture("claude_turn1.jsonl"), fixture("claude_turn2.jsonl")], version=version)
    gw.start_trip("STATIC", [])
    gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"
    replies = [gw.ask(GatewayTurn("turn one", ())), gw.ask(GatewayTurn("turn two", ()))]
    assert len(fake.version_calls) == 1 and len(fake.calls) == 2
    for reply in replies:
        client = json.loads((Path(reply.record_path) / "invocation.json").read_text())["client"]
        assert client["version"] is None and client["error"] == error and reply.usage["client_version"] is None
    totals = gw.totals()
    assert totals["client_versions"] == [] and totals["calls_without_client_version"] == 2


def test_a_call_refused_before_its_cli_runs_probes_nothing(tmp_path):
    gw, fake = codex(tmp_path, [])
    gw.start_trip("STATIC", [])
    with pytest.raises(GatewayError):
        gw.ask(GatewayTurn("t", (str(tmp_path / "nope.png"),)))
    assert not fake.version_calls and not fake.calls


def test_the_probe_runs_once_per_process_for_an_executable(tmp_path):
    from mapnav_agent.gateways import client_version
    fake = FakeTransport([])
    first = client_version("/opt/cli/claude", transport=fake)
    first["version"] = "changed by the caller"
    assert client_version("/opt/cli/claude", transport=fake)["version"] == "2.1.306"     # a copy, cached
    client_version("/opt/cli/other", transport=fake)
    assert [c["argv"][0] for c in fake.version_calls] == ["/opt/cli/claude", "/opt/cli/other"]


# -- a client's calls on the trip's records ---------------------------------------------------------------
def _failed_claude_result(cost):
    """A failed claude call's result event, reporting ``cost`` (None: no cost field): the last stdout line of a smoke
    run's navigator call of 2026-10-22 (claude_usage_limit.jsonl; client 2.1.303, a login past its weekly limit:
    is_error, api_error_status 429, total_cost_usd 0), its cost replaced."""
    result = json.loads(fixture("claude_usage_limit.jsonl"))
    result.pop("total_cost_usd")
    if cost is not None:
        result["total_cost_usd"] = cost
    return json.dumps(result) + "\n"


CHARGED_TURN = GatewayTurn("where now?", (), channels=("request",))


def _recorded(tmp_path, gw, **limits):
    """``gw`` behind a RecordedGateway charging a run ledger with ``limits``, its trip started with a trip_start row."""
    import time
    from mapnav_agent import events as ev
    from mapnav_toolkit.runtime import BudgetLimits, Ledger
    ledger = Ledger(BudgetLimits(**limits), tmp_path / "ledger")
    log = ev.EventLog(tmp_path / "events.jsonl", time.monotonic, harness="toy")
    log.emit("trip_start", None, **ev.trip_start_data(
        harness="toy", setting="K", roles={"navigator": {"model": gw.model, "backend": gw.backend, "effort": "low"}},
        tools={"navigator": []}, prompt_dir=ev.SCHEMA_DIR, version="0.1.0"))
    gw.start_trip("STATIC", [], channels=("request",))
    return ev.RecordedGateway(gw, log, "navigator", sees=("request",), ledger=ledger), log, ledger


def test_a_failed_call_is_charged_the_cost_its_client_reported(tmp_path):
    """A CLI call that failed after its client reported a list-equivalent cost is priced on the trip's run ledger at
    that cost, as its usage row is (until 2026-10-22 the GatewayError carried no usage, so the ledger booked every
    failed call unpriced and the money cap counted none: the smoke runs' caps_check said cost within null). A failed
    call that spent money ($0.37 here, e.g. a reply past its turn limit) counts toward the cap, which then refuses the
    next call before it is sent; a failure that reported no cost stays a gap, never priced as zero."""
    from mapnav_agent.loop import TripEnd
    gw, fake = claude(tmp_path, [_failed_claude_result(0.0), _failed_claude_result(None), _failed_claude_result(0.37)])
    rec, _, ledger = _recorded(tmp_path, gw, max_cost_usd=0.3)
    with pytest.raises(GatewayError) as failed:
        rec.ask(CHARGED_TURN)
    assert (failed.value.usage["cost_usd"], failed.value.usage["cost_source"]) == (0.0, "cli")
    summary = ledger.summary()
    assert (summary["counts"]["model_calls"], summary["calls_without_cost"], summary["known_cost_usd"]) == (1, 0, 0.0)
    with pytest.raises(GatewayError):
        rec.ask(CHARGED_TURN)
    assert ledger.summary()["calls_without_cost"] == 1
    with pytest.raises(GatewayError):                    # a failed call that spent $0.37 reaches the $0.30 cap ...
        rec.ask(CHARGED_TURN)
    assert ledger.summary()["known_cost_usd"] == pytest.approx(0.37)
    with pytest.raises(TripEnd) as ended:                # ... so the next call is refused before it is sent
        rec.ask(CHARGED_TURN)
    assert ended.value.termination == "execution_budget" and "cost_threshold" in str(ended.value.details)
    assert len(fake.calls) == 3


@pytest.mark.parametrize("backend", ["claude", "codex"])
def test_the_rows_a_clients_calls_write_pass_the_event_schema(tmp_path, backend):
    """Each CLI client's real gateway code on its live stdout fixtures, behind a RecordedGateway: a failed call, an
    answered one and the trip_end row with the trip's usage totals pass the post-run events check. Stand-in gateways
    write no client fields, so no offline test saw the fields only a client's calls carry: the smoke runs of
    2026-10-22 failed their events check on the totals' model_snapshots and calls_without_model_snapshot, and the
    first answered call would have failed it on its usage row's model_snapshot."""
    from mapnav_agent.event_check import check_file
    from mapnav_agent.events import trip_usage
    if backend == "claude":
        gw, _ = claude(tmp_path, [_failed_claude_result(0.0), fixture("claude_turn1.jsonl")])
        gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"      # the fixture's session
    else:
        gw, _ = codex(tmp_path, [(1, ""), fixture("codex_turn1.jsonl")])
    rec, log, _ = _recorded(tmp_path, gw)
    with pytest.raises(GatewayError):
        rec.ask(CHARGED_TURN)
    rec.ask(CHARGED_TURN)
    usage = trip_usage({"navigator": rec})
    assert (usage["navigator"]["calls"], usage["navigator"]["errors"]) == (2, 1)
    assert "calls_without_model_snapshot" in usage["navigator"] and "client_versions" in usage["navigator"]
    log.emit("trip_end", None, termination="t", declared_arrival=False, wall_s=1.0, usage_by_role=usage, error=None)
    log.close()
    checked = check_file(tmp_path / "events.jsonl", "toy")
    assert checked["problems"] == [] and checked["valid"] is True


# -- a call the model's provider refused for its usage policy -----------------------------------------------------------
REFUSAL_SESSION = "00000004-0000-4000-8000-000000000004"         # the session claude_safety_refusal.jsonl carries


def test_a_safety_refusal_fails_with_the_refusal_kind_and_its_reported_cost(tmp_path):
    """The Claude CLI's answer when the provider's safeguards refuse a message (claude_safety_refusal.jsonl: the refusal
    event and the result event of hm4's first navigator call of 2026-10-20, client 2.1.303: is_error true, subtype
    success, stop_reason "refusal", terminal_reason api_error, api_error_status null, total_cost_usd 0.27484, refusal
    category reasoning_extraction). It is a GatewayError of kind REFUSAL_KIND, not "failed": the same text is refused
    again, so loop.call_model does not ask it again. Its usage carries the cost the client reported, and its message
    names the refusal category, which the result text (cut at 300 characters) loses. The 429 usage limit of 2026-10-22
    is no refusal: it is the provider's own failure (PROVIDER_ACCOUNT_KIND, below)."""
    gw, fake = claude(tmp_path, [fixture("claude_safety_refusal.jsonl")])
    gw.new_session_id = lambda: REFUSAL_SESSION
    gw.start_trip("STATIC", [], channels=("request",))
    with pytest.raises(GatewayError) as refused:
        gw.ask(CHARGED_TURN)
    assert refused.value.kind == REFUSAL_KIND == "refusal" and len(fake.calls) == 1
    assert (refused.value.usage["cost_usd"], refused.value.usage["cost_source"]) == (0.27484, "cli")
    assert "refusal category: reasoning_extraction" in str(refused.value)
    assert parse_stream_json(fixture("claude_usage_limit.jsonl")).error_kind == PROVIDER_ACCOUNT_KIND


def test_a_refusal_the_cli_does_not_mark_as_an_error_is_still_a_refusal():
    """stop_reason "refusal" alone makes the call a refusal: a refused reply is cut where the provider stopped it, so
    its text is never an answer, even from a client that would not set is_error (the fixture with is_error false);
    without a refusal event the message still says it was one."""
    lines = fixture("claude_safety_refusal.jsonl").splitlines()
    result = json.loads(lines[-1])
    unmarked = json.dumps({**result, "is_error": False})
    for stdout in (unmarked, "\n".join(lines[:-1] + [unmarked])):
        inv = parse_stream_json(stdout)
        assert inv.error_kind == REFUSAL_KIND and inv.error.startswith("CLI reported failure")
    assert parse_stream_json(unmarked).error.endswith(" (refusal)")


def test_a_refused_call_is_asked_once_and_its_end_row_carries_its_cost(tmp_path):
    """Through loop.call_model with the harnesses' retries, a refusal ends the trip gateway_error after one call: a retry
    would open a new session and pay for the whole prompt again (hm4's runs of 2026-10-20 and 2026-10-22 paid $0.27 a
    try, twice each). Its model_call end row says final at attempt 0 and carries the usage its gateway reported, the
    cost the run ledger was charged (until 2026-10-22 a failed call's end row carried no usage, so the event log alone
    showed failed calls as free); the post-run events check accepts the rows."""
    from mapnav_agent.event_check import check_file
    from mapnav_agent.loop import TripEnd, call_model
    gw, fake = claude(tmp_path, [fixture("claude_safety_refusal.jsonl"), fixture("claude_turn1.jsonl")])
    gw.new_session_id = lambda: REFUSAL_SESSION
    rec, log, ledger = _recorded(tmp_path, gw)
    told = []
    with pytest.raises(TripEnd) as ended:
        call_model(lambda: rec.ask(CHARGED_TURN), retries=GATEWAY_RETRIES,
                   on_failure=lambda exc, failure: told.append(failure))
    assert GATEWAY_RETRIES >= 1 and ended.value.termination == "gateway_error"
    assert len(fake.calls) == 1 and [(f["attempt"], f["final"], f["kind"]) for f in told] == [(0, True, "refusal")]
    log.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    end = [row for row in rows if row["kind"] == "model_call" and row.get("phase") == "end"]
    assert len(end) == 1 and (end[0]["data"]["ok"], end[0]["data"]["attempt"], end[0]["data"]["final"]) == (False, 0, True)
    assert end[0]["data"]["usage"]["cost_usd"] == 0.27484 == ledger.summary()["known_cost_usd"]
    checked = check_file(tmp_path / "events.jsonl", "toy")
    assert checked["problems"] == [] and checked["valid"] is True


# -- a call the model's provider failed itself (class D on the evaluation side) ----------------------------------------
USAGE_LIMIT_SESSION = "0000000b-0000-4000-8000-00000000000b"     # the session claude_usage_limit.jsonl carries


def provider_result(status, api_error, text):
    """The Claude CLI's result event of a call the provider failed with ``status``: the recorded 429 usage limit of
    2026-10-22 (claude_usage_limit.jsonl, client 2.1.303: is_error true, subtype success, terminal_reason api_error,
    api_error_status 429, api_error "usage_limit_reached", api_error_origin first_party, total_cost_usd 0) with its
    status, error name and text replaced. Only the 429 was recorded; the 401 of the second smoke attempt of 2026-10-22
    left no saved event, so its row is this one with the status replaced (the API's names: authentication_error,
    overloaded_error, invalid_request_error)."""
    result = json.loads(fixture("claude_usage_limit.jsonl"))
    result.update(api_error_status=status, api_error=api_error, result=text)
    return json.dumps(result) + "\n"


PROVIDER_CASES = {     # name: (the CLI's stdout, the GatewayError kind, the provider's report)
    "429 usage limit (recorded)": (fixture("claude_usage_limit.jsonl"), PROVIDER_ACCOUNT_KIND,
                                   {"api_error_status": 429, "api_error": "usage_limit_reached",
                                    "api_error_origin": "first_party"}),
    "401 invalid login": (provider_result(401, "authentication_error", "Invalid API key · Please run /login"),
                          PROVIDER_ACCOUNT_KIND, {"api_error_status": 401, "api_error": "authentication_error",
                                                  "api_error_origin": "first_party"}),
    "429 rate limit": (provider_result(429, "rate_limit_error", "API Error: Rate limited"), PROVIDER_ACCOUNT_KIND,
                       {"api_error_status": 429, "api_error": "rate_limit_error", "api_error_origin": "first_party"}),
    "403 no access": (provider_result(403, "permission_error", "API Error: 403"), PROVIDER_ACCOUNT_KIND,
                      {"api_error_status": 403, "api_error": "permission_error", "api_error_origin": "first_party"}),
    "529 overloaded": (provider_result(529, "overloaded_error", "API Error: Overloaded"), PROVIDER_OUTAGE_KIND,
                       {"api_error_status": 529, "api_error": "overloaded_error", "api_error_origin": "first_party"}),
    "400 a bad request": (provider_result(400, "invalid_request_error", "API Error: 400"), "failed",
                          {"api_error_status": 400, "api_error": "invalid_request_error",
                           "api_error_origin": "first_party"}),
}


@pytest.mark.parametrize("case", list(PROVIDER_CASES))
def test_a_providers_own_failure_keeps_the_clients_status_on_its_error(tmp_path, case):
    """A call the provider's API answered with an error status: its GatewayError keeps what the client reported
    (``provider``: api_error_status, api_error, api_error_origin, read from the result event's fields, never from its
    text), and its kind is the status's (PROVIDER_FAILURE_STATUSES: 401/403/429 the login, 5xx/529 an outage); a status
    off the list (400: a request made wrong) keeps the kind "failed" but still records the status. The CLI exits 1 on
    such a failure, as it did on hm4's refusal of 2026-10-20 (its invocation.json: returncode 1); the kind its result
    event decided survives the exit status. The call's invocation.json records the provider's report beside the kind."""
    stdout, kind, provider = PROVIDER_CASES[case]
    gw, fake = claude(tmp_path, [(1, stdout)])
    gw.new_session_id = lambda: USAGE_LIMIT_SESSION
    gw.start_trip("STATIC", [], channels=("request",))
    with pytest.raises(GatewayError) as failed:
        gw.ask(CHARGED_TURN)
    assert failed.value.kind == kind and failed.value.provider == provider and len(fake.calls) == 1
    assert f"api_error_status {provider['api_error_status']}" in str(failed.value)
    recorded = json.loads((Path(failed.value.record_path) / "invocation.json").read_text())
    assert (recorded["returncode"], recorded["error_kind"], recorded["provider"]) == (1, kind, provider)
    assert (failed.value.kind in PROVIDER_FAILURE_KINDS) == (case != "400 a bad request")


def test_a_failure_without_a_status_records_no_provider(tmp_path):
    """A refusal (no api_error_status), a failure the CLI reports without a status and a CLI that printed nothing carry
    no provider report: their invocation.json has no ``provider`` and their error none (what a trip records of them,
    and so the golden trips' rows, is unchanged)."""
    no_status = json.loads(fixture("claude_usage_limit.jsonl"))
    no_status["api_error_status"] = None
    gw, _ = claude(tmp_path, [(1, fixture("claude_safety_refusal.jsonl")), (1, json.dumps(no_status) + "\n"), (1, "")])
    gw.start_trip("STATIC", [], channels=("request",))
    kinds = []
    for _ in range(3):
        with pytest.raises(GatewayError) as failed:
            gw.ask(CHARGED_TURN)
        kinds.append(failed.value.kind)
        assert failed.value.provider is None
        assert "provider" not in json.loads((Path(failed.value.record_path) / "invocation.json").read_text())
    assert kinds == [REFUSAL_KIND, "failed", "exit"]


def test_a_refusal_with_the_clis_real_exit_status_is_not_asked_again(tmp_path):
    """The Claude CLI exits 1 on a refusal (hm4's of 2026-10-20: invocation.json returncode 1). Until 2026-10-22 a
    non-zero exit turned every kind but failed/truncated into "exit", so the refusal kind of rule 3.15 was lost on the
    real client and the refused call was asked again (the offline tests fed it with exit status 0). With the real exit
    status it stays REFUSAL_KIND and the trip ends after one call."""
    from mapnav_agent.loop import TripEnd, call_model
    gw, fake = claude(tmp_path, [(1, fixture("claude_safety_refusal.jsonl")), fixture("claude_turn1.jsonl")])
    gw.new_session_id = lambda: REFUSAL_SESSION
    rec, _, _ = _recorded(tmp_path, gw)
    with pytest.raises(TripEnd) as ended:
        call_model(lambda: rec.ask(CHARGED_TURN), retries=GATEWAY_RETRIES, on_failure=lambda exc, failure: None)
    assert ended.value.termination == "gateway_error" and ended.value.details["error"]["kind"] == REFUSAL_KIND
    assert len(fake.calls) == 1 and "provider" not in ended.value.details["error"]


def test_a_login_failure_ends_the_trip_at_once_and_an_outage_is_asked_again(tmp_path):
    """Through loop.call_model with the harnesses' retries and a RecordedGateway: a login past its limit (the recorded
    429) is not asked again (PROVIDER_ACCOUNT_KIND in NOT_RETRIED_KINDS: it does not recover within a trip); the trip
    ends gateway_error, and both the TripEnd's error (what result.json's details keep) and the model_call end row carry
    the kind and the provider's report, which the post-run events check accepts. An outage (529) is asked again, and
    its retry's answer is the call's."""
    from mapnav_agent.event_check import check_file
    from mapnav_agent.loop import TripEnd, call_model
    assert PROVIDER_ACCOUNT_KIND in NOT_RETRIED_KINDS and PROVIDER_OUTAGE_KIND not in NOT_RETRIED_KINDS
    gw, fake = claude(tmp_path, [(1, fixture("claude_usage_limit.jsonl")), fixture("claude_turn1.jsonl")])
    gw.new_session_id = lambda: USAGE_LIMIT_SESSION
    rec, log, _ = _recorded(tmp_path, gw)
    with pytest.raises(TripEnd) as ended:
        call_model(lambda: rec.ask(CHARGED_TURN), retries=GATEWAY_RETRIES, on_failure=lambda exc, failure: None)
    error = ended.value.details["error"]
    assert ended.value.termination == "gateway_error" and len(fake.calls) == 1
    assert (error["kind"], error["provider"]["api_error_status"]) == (PROVIDER_ACCOUNT_KIND, 429)
    log.close()
    rows = [json.loads(line) for line in (tmp_path / "events.jsonl").read_text().splitlines()]
    end = [row["data"] for row in rows if row["kind"] == "model_call" and row.get("phase") == "end"]
    assert len(end) == 1 and end[0]["final"] is True and end[0]["error"]["provider"] == error["provider"]
    checked = check_file(tmp_path / "events.jsonl", "toy")
    assert checked["problems"] == [] and checked["valid"] is True

    outage = tmp_path / "outage"
    outage.mkdir()
    gw, fake = claude(outage, [(1, PROVIDER_CASES["529 overloaded"][0]), fixture("claude_turn1.jsonl")])
    gw.new_session_id = lambda: "00000006-0000-4000-8000-000000000006"      # turn1's session
    rec, _, _ = _recorded(outage, gw)
    told = []
    reply = call_model(lambda: rec.ask(CHARGED_TURN), retries=GATEWAY_RETRIES,
                       on_failure=lambda exc, failure: told.append(failure))
    assert reply.raw_text == "Red" and len(fake.calls) == 2
    assert [(f["attempt"], f["final"], f["kind"]) for f in told] == [(0, False, PROVIDER_OUTAGE_KIND)]


@pytest.mark.parametrize("case", ["429 rate limit", "403 no access"])
def test_a_rate_limit_and_a_login_without_access_are_not_asked_again(tmp_path, case):
    """Reviewed in round V (2026-10-22): a 429 that is a rate limit (api_error "rate_limit_error", not the recorded
    "usage_limit_reached") and a 403 are PROVIDER_ACCOUNT_KIND like the recorded 429: read from the status alone, never
    from api_error, and never asked again within the trip (the CLI reports a rate limit after its own backoff; the
    episode's one class-D re-run is the delayed retry). The trip ends gateway_error after one call."""
    from mapnav_agent.loop import TripEnd, call_model
    gw, fake = claude(tmp_path, [(1, PROVIDER_CASES[case][0]), fixture("claude_turn1.jsonl")])
    gw.new_session_id = lambda: USAGE_LIMIT_SESSION
    rec, _, _ = _recorded(tmp_path, gw)
    with pytest.raises(TripEnd) as ended:
        call_model(lambda: rec.ask(CHARGED_TURN), retries=GATEWAY_RETRIES, on_failure=lambda exc, failure: None)
    error = ended.value.details["error"]
    assert ended.value.termination == "gateway_error" and len(fake.calls) == 1
    assert (error["kind"], error["provider"]) == (PROVIDER_ACCOUNT_KIND, PROVIDER_CASES[case][2])


def test_a_refusal_stays_a_refusal_whatever_status_its_event_carries():
    """stop_reason "refusal" decides before any error status: a refusal event that also carried a status on the list
    (none recorded so far: the refusal of 2026-10-20 has api_error_status null) is still REFUSAL_KIND, carries no
    provider report and so is never a provider failure (class D); the same text is refused again."""
    result = json.loads(fixture("claude_safety_refusal.jsonl").splitlines()[-1])
    inv = parse_stream_json(json.dumps({**result, "api_error_status": 429, "api_error": "rate_limit_error"}))
    assert inv.error_kind == REFUSAL_KIND and inv.provider is None
