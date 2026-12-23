"""The parse step's model call (``mapnav_agent.map_parsing``) offline, through the real Claude CLI gateway with a fake
transport (no model is called): a dry run sends nothing and prints the key; a paid parse sends the key's prompt and the
map in one message and writes the checked parse under the key's fields; a refused, failed or invalid parse writes
nothing into the cache; a cached map is never parsed again."""
import base64
import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from mapnav_agent import map_parsing
from mapnav_agent.channels import ChannelError
from mapnav_agent.gateways import make_gateway
from mapnav_toolkit import map_parse
from mapnav_toolkit.refusal import Refused

ROOT = Path(__file__).resolve().parents[3]
L2_MAP = ROOT / "data" / "maps" / "area_C" / "L2" / "map.png"
L2_PARSE = ROOT / "data" / "areas" / "area_C" / "L2" / "prior" / "topology.json"
VERSION = "2.1.306 (Claude Code)\n"


class FakeCLI:
    """Stands in for the Claude CLI's process: answers ``--version``, and each call with a stream-json result event
    holding ``reply`` (model reported ``model``, cost ``cost``); keeps every call's argv and stdin."""

    def __init__(self, reply, *, model="claude-opus-5-5", cost=2.9, code=0, model_usage=None):
        self.reply, self.model, self.cost, self.code, self.calls = reply, model, cost, code, []
        self.model_usage = model_usage      # the result event's modelUsage (its keys: every model the call used)

    def __call__(self, argv, *, input_text, cwd, timeout_s, env):
        if list(argv[1:]) == ["--version"]:
            return subprocess.CompletedProcess(argv, 0, VERSION, "")
        self.calls.append({"argv": list(argv), "stdin": input_text, "timeout_s": timeout_s})
        session = argv[argv.index("--session-id") + 1]
        result = {"type": "result", "subtype": "success", "is_error": False, "result": self.reply,
                  "session_id": session, "model": self.model, "total_cost_usd": self.cost,
                  "usage": {"input_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 20000,
                            "output_tokens": 120000}}
        if self.model_usage is not None:     # the CLI's result event names its models here, with no "model"
            result["modelUsage"] = self.model_usage
            del result["model"]
        return subprocess.CompletedProcess(argv, self.code, json.dumps(result) + "\n", "")


class FakeStreamCLI(FakeCLI):
    """The Claude CLI writing its reply in two text blocks with its own "Output token limit hit" user event between
    them, as area mlC's L1 parse of 2026-10-27 did: the result event's ``result`` holds the second block alone."""

    def __call__(self, argv, *, input_text, cwd, timeout_s, env):
        if list(argv[1:]) == ["--version"]:
            return subprocess.CompletedProcess(argv, 0, VERSION, "")
        self.calls.append({"argv": list(argv), "stdin": input_text, "timeout_s": timeout_s})
        session = argv[argv.index("--session-id") + 1]
        first, second = self.reply[:len(self.reply) // 2], self.reply[len(self.reply) // 2:]

        def said(text):
            return {"type": "assistant", "session_id": session, "parent_tool_use_id": None,
                    "message": {"model": self.model, "role": "assistant",
                                "content": [{"type": "thinking", "thinking": ""}, {"type": "text", "text": text}]}}
        events = [{"type": "system", "subtype": "init", "session_id": session, "model": self.model}, said(first),
                  {"type": "user", "isSynthetic": True, "parent_tool_use_id": None,
                   "message": {"role": "user", "content": [{"type": "text", "text": "Output token limit hit."}]}},
                  said(second),
                  {"type": "result", "subtype": "success", "is_error": False, "result": second, "session_id": session,
                   "model": self.model, "total_cost_usd": self.cost,
                   "usage": {"input_tokens": 100, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 20000,
                             "output_tokens": 120000}}]
        return subprocess.CompletedProcess(argv, self.code, "".join(json.dumps(e) + "\n" for e in events), "")


@pytest.fixture
def new_map(tmp_path):
    """A map the committed cache does not hold (the L2 map with one more byte: still a PNG)."""
    path = tmp_path / "new_map.png"
    path.write_bytes(L2_MAP.read_bytes() + b"x")
    return path


def seeded_cache(folder, levels=("L1", "L2")):
    """A fresh cache seeded from area C's parse records (``map_parse.seed``), with the records' summed reported costs:
    the estimate's basis is these entries alone, so a parse an outsider commits into the toolkit's cache later
    (framework/toolkit/README.md, MAINTAINING section 13) does not move what these tests expect."""
    costs = []
    for level in levels:
        prior = ROOT / "data" / "areas" / "area_C" / level / "prior"
        map_parse.seed(prior / "parse_record.json", prior / "topology.json", ROOT / "data" / "maps" / "area_C" / level / "map.png",
                       seeded_from=f"data/areas/area_C/{level}/prior/parse_record.json", cache=folder)
        record = json.loads((prior / "parse_record.json").read_text())
        costs.append(round(sum(c["cost_usd_reported"] for c in record["calls"]), 2))
    return folder, costs


@pytest.fixture
def cache(tmp_path):
    """A cache seeded from area C's two parse records (never a copy of the committed cache, which grows)."""
    return seeded_cache(tmp_path / "cache")[0]


def parse(new_map, cache, fake, tmp_path, **kw):
    return map_parsing.run_parse(new_map, records=tmp_path / "records", cache=cache, transport=fake,
                                 executable="claude", **kw)


def test_a_dry_run_sends_nothing_and_prints_the_key_the_prompt_sha_and_the_estimate(new_map, tmp_path, capsys):
    cache, costs = seeded_cache(tmp_path / "cache")
    before = sorted(p.name for p in cache.iterdir())
    fake = FakeCLI(L2_PARSE.read_text())
    status = map_parsing.main(["--map", str(new_map), "--cache", str(cache), "--records-root", str(tmp_path / "r")],
                              transport=fake)
    out = json.loads(capsys.readouterr().out)
    key = map_parse.ParseKey.of(map_parse.sha256_of(new_map))
    assert status == 0 and out["mode"] == "dry-run" and not out["cached"]
    assert out["key"] == key.as_dict() and out["key_id"] == key.id
    assert out["prompt_sha256"] == map_parse.PARSE_STEP.prompt_sha256 and out["read_by_our_harnesses"]
    assert (out["estimate"]["usd_low"], out["estimate"]["usd_high"]) == (min(costs), max(costs))   # the two 10-13 parses
    assert (min(costs), max(costs)) == (2.64, 3.19) and out["estimate"]["basis_entries"] == 2
    assert fake.calls == [] and not (tmp_path / "r").exists()
    assert sorted(p.name for p in cache.iterdir()) == before


def test_a_dry_run_refuses_when_the_tree_s_schema_no_longer_makes_the_key(new_map, cache, tmp_path, capsys,
                                                                       monkeypatch):
    drifted = tmp_path / "topology.schema.json"
    drifted.write_bytes(map_parse.PROMPT_SCHEMA.read_bytes() + b"\n")
    monkeypatch.setattr(map_parse, "PROMPT_SCHEMA", drifted)
    status = map_parsing.main(["--map", str(new_map), "--cache", str(cache)])
    captured = capsys.readouterr()
    assert status == map_parsing.REFUSED_EXIT and captured.out == ""
    assert "is not the step of its key" in captured.err


def test_the_estimate_reads_the_cache_it_is_given_never_the_committed_one(new_map, tmp_path, capsys):
    """A cache seeded from one record gives that record's cost alone (one basis entry), whatever the committed cache
    holds; a cache with no entry of this step gives no estimate."""
    one, costs = seeded_cache(tmp_path / "one", levels=("L2",))
    assert map_parsing.plan(new_map, cache=one)["estimate"]["usd_low"] == costs[0]
    assert map_parsing.plan(new_map, cache=one)["estimate"]["basis_entries"] == 1
    for field in ("prompt_sha256", "schema_sha256"):                # another prompt or schema is no basis
        entry = json.loads(next(one.glob(f"*/{map_parse.ENTRY}")).read_text())
        entry["key"][field], entry["provenance"]["cost_usd_reported"] = "0" * 64, 9.99
        (one / f"other-{field}").mkdir()
        (one / f"other-{field}" / map_parse.ENTRY).write_text(json.dumps(entry))
    assert map_parsing.plan(new_map, cache=one)["estimate"]["usd_high"] == costs[0]
    (tmp_path / "empty").mkdir()
    assert map_parsing.plan(new_map, cache=tmp_path / "empty")["estimate"] is None


def test_another_model_is_another_key_with_no_estimate_and_not_read_by_our_harnesses(new_map, cache):
    planned = map_parsing.plan(new_map, map_parsing.step_for("gpt-5.5", "high"), cache)
    assert planned["key"]["model"] == "gpt-5.5" and planned["key"]["effort"] == "high"
    assert planned["key_id"] != map_parsing.plan(new_map, cache=cache)["key_id"]
    assert planned["estimate"] is None and planned["read_by_our_harnesses"] is False
    lower = map_parsing.plan(new_map, map_parsing.step_for(effort="high"), cache)     # same model, other effort
    assert lower["estimate"] is None and lower["read_by_our_harnesses"] is False


def test_a_paid_parse_sends_the_key_s_prompt_and_the_map_and_writes_the_parse_under_the_key(new_map, cache, tmp_path):
    fake = FakeCLI("Reading the map.\n```json\n" + L2_PARSE.read_text() + "\n```")
    made = parse(new_map, cache, fake, tmp_path)
    assert len(fake.calls) == 1 and fake.calls[0]["timeout_s"] == map_parsing.PARSE_TIMEOUT_S
    content = json.loads(fake.calls[0]["stdin"])["message"]["content"]
    assert [block["type"] for block in content] == ["text", "image"]
    assert content[0]["text"] == map_parse.render_prompt()
    key = map_parse.ParseKey.of(map_parse.sha256_of(new_map))
    assert made.key == key and made.key.as_dict() == {
        "map_image_sha256": map_parse.sha256_of(new_map), "prompt_sha256": map_parse.PARSE_STEP.prompt_sha256,
        "schema_sha256": map_parse.PARSE_STEP.schema_sha256, "model": "claude-opus-5-5", "effort": "max"}
    assert made.topology_path.read_bytes() == L2_PARSE.read_bytes()
    assert map_parse.parse_map(new_map, allow_model_calls=False, cache=cache) == made     # a trip now loads it
    provenance = made.provenance
    assert provenance["cost_usd_reported"] == 2.9 and provenance["calls"] == 1 and provenance["repair_calls"] == 0
    assert provenance["model_reported"] == ["claude-opus-5-5"] and provenance["tokens_out"] == 120000
    assert provenance["made_by"]["client_version"] == "2.1.306" and provenance["made_by"]["records"] == "records"
    assert str(tmp_path) not in json.dumps(provenance)             # the committed entry holds no machine path
    record = json.loads((tmp_path / "records" / map_parsing.PARSE_RECORD).read_text())
    assert record["ok"] and record["call"]["prompt_sha256"] == map_parse.PARSE_STEP.prompt_sha256
    assert provenance["made_by"]["parse_record_sha256"] == map_parse.sha256_of(tmp_path / "records" / "parse_record.json")
    usage = [json.loads(line) for line in (tmp_path / "records" / "usage.jsonl").read_text().splitlines()]
    assert [u["cost_usd"] for u in usage] == [2.9]                 # the parse's own ledger
    channels = json.loads((tmp_path / "records" / "calls" / "0001" / "channels.json").read_text())
    assert channels == {"channels": ["map_image"], "role": "parser", "declared": ["map_image"]}


def test_a_parse_whose_cli_also_names_a_helper_model_is_written_and_meets_the_committed_entry_rules(new_map, cache,
                                                                                                  tmp_path):
    """The Claude CLI names every model a call used (modelUsage keys, comma-joined: a helper model beside the requested
    one): the requested model ran, so the parse is written, its provenance lists every reported id and the snapshot,
    and the entry loads through the toolkit and meets the rules every committed entry meets (map_parse.entry_errors,
    the toolkit's committed-cache test), with one id rule on both sides (mapnav_toolkit.model_ids)."""
    usage = {"input_tokens": 1, "output_tokens": 1}
    fake = FakeCLI(L2_PARSE.read_text(), model_usage={"claude-haiku-5": usage, "claude-opus-5-5": usage})
    made = parse(new_map, cache, fake, tmp_path)
    record = json.loads((tmp_path / "records" / map_parsing.PARSE_RECORD).read_text())
    assert record["ok"] and record["call"]["model_reported"] == "claude-haiku-5,claude-opus-5-5"
    assert made.provenance["model_reported"] == ["claude-haiku-5", "claude-opus-5-5"]
    assert made.provenance["model_snapshot"] == "claude-opus-5-5"
    assert map_parse.parse_map(new_map, allow_model_calls=False, cache=cache) == made
    assert map_parse.entry_errors(cache / made.key.id) == []


@pytest.mark.parametrize("requested, reported, ran", [
    ("claude-opus-5-5", "claude-opus-5-5", "claude-opus-5-5"),
    ("claude-opus-5-5", "claude-haiku-5,claude-opus-5-5", "claude-opus-5-5"),
    ("claude-opus-5-5", ["claude-opus-5-5-20261001"], "claude-opus-5-5-20261001"),
    ("claude-opus-5-5", "claude-sonnet-5", None),
    ("claude-opus-5-5", "claude-opus-5-5,claude-opus-5-5-20261001", None),
    ("claude-opus-5-5", None, None)])
def test_the_parse_call_the_toolkit_and_the_ledger_read_reported_models_by_one_rule(requested, reported, ran):
    """One rule (mapnav_toolkit.model_ids) for the parse call's check, the toolkit's seed and entry check, and the
    usage ledger's snapshot: where the requested model ran, the ledger's snapshot is that id."""
    from mapnav_agent.gateways import ledger
    from mapnav_toolkit import model_ids
    assert ledger.model_snapshot is model_ids.model_snapshot and ledger.reported_model_ids is model_ids.reported_model_ids
    assert model_ids.requested_model_ran(requested, reported) == ran
    if ran is not None:
        assert ledger.model_snapshot(requested, reported) == ran


@pytest.mark.parametrize("fake, words", [
    (FakeCLI("I cannot read this map."), "no JSON object found"),
    (FakeCLI(json.dumps({**json.loads(L2_PARSE.read_text()), "places": "none"})), "places"),
    (FakeCLI(L2_PARSE.read_text(), model="claude-sonnet-5"), "reports the model 'claude-sonnet-5'"),
    (FakeCLI(L2_PARSE.read_text(), code=1), "the call failed"),
])
def test_a_refused_failed_or_invalid_parse_writes_nothing_into_the_cache(new_map, cache, tmp_path, fake, words):
    before = sorted(p.name for p in cache.iterdir())
    with pytest.raises(Refused, match=words):
        parse(new_map, cache, fake, tmp_path)
    assert sorted(p.name for p in cache.iterdir()) == before and len(fake.calls) == 1
    record = json.loads((tmp_path / "records" / map_parsing.PARSE_RECORD).read_text())
    assert record["ok"] is False and words.split("'")[0] in record["errors"][0]


def test_a_cached_map_is_never_parsed_again(cache, tmp_path, capsys):
    fake = FakeCLI(L2_PARSE.read_text())
    before = {p: p.read_bytes() for p in cache.rglob("*") if p.is_file()}
    found = parse(L2_MAP, cache, fake, tmp_path)
    assert fake.calls == [] and found.provenance["seeded_from"] and not (tmp_path / "records").exists()
    status = map_parsing.main(["--map", str(L2_MAP), "--cache", str(cache), "--records", str(tmp_path / "r"),
                               "--allow-model-calls"], transport=fake)
    assert status == 0 and json.loads(capsys.readouterr().out)["mode"] == "cached" and fake.calls == []
    assert {p: p.read_bytes() for p in cache.rglob("*") if p.is_file()} == before


def test_a_template_that_drifted_from_the_key_is_refused_before_anything_is_sent(new_map, cache, tmp_path,
                                                                                 monkeypatch):
    drifted = tmp_path / "P-parse.md"
    drifted.write_text(map_parse.TEMPLATE.read_text().replace("Size limit:", "Size bound:"))
    monkeypatch.setattr(map_parse, "TEMPLATE", drifted)
    fake = FakeCLI(L2_PARSE.read_text())
    with pytest.raises(Refused, match="not the step of its key"):
        parse(new_map, cache, fake, tmp_path)
    assert fake.calls == [] and not (tmp_path / "records").exists()


def test_records_already_there_are_refused_before_anything_is_sent(new_map, cache, tmp_path):
    (tmp_path / "records").mkdir()
    fake = FakeCLI(L2_PARSE.read_text())
    with pytest.raises(Refused, match="exists already"):
        parse(new_map, cache, fake, tmp_path)
    assert fake.calls == []


def test_the_command_refuses_in_one_line_with_exit_2(new_map, tmp_path, capsys):
    assert map_parsing.main(["--map", str(new_map), "--cache", str(tmp_path / "c"), "--allow-model-calls"]) == 2
    assert capsys.readouterr().err.startswith("refused: a paid parse needs --records or --records-root")
    assert map_parsing.main(["--map", str(tmp_path / "missing.png")]) == 2
    assert map_parsing.main(["--map", str(new_map), "--no-such-flag"]) == 2


def test_the_gateway_factory_is_the_agent_core_s():
    assert map_parsing.run_parse.__kwdefaults__["make"] is make_gateway


def test_the_record_says_ok_only_once_the_entry_is_written(new_map, cache, tmp_path, monkeypatch):
    """An entry for the same key that appears while the call runs (another parse of this map): write_parse refuses,
    and parse_record.json says ok false with that reason, never ok; the other entry stays as it was. On a written
    parse the record says ok and the entry names the sha256 of exactly the record's bytes."""
    class Racing(FakeCLI):
        def __call__(self, argv, **kw):
            done = super().__call__(argv, **kw)
            if list(argv[1:]) != ["--version"]:
                real_write(new_map, json.loads(L2_PARSE.read_text()),
                           provenance={"made_by": {"call": "another parse"}}, cache=cache)
            return done
    seen = []
    real_write = map_parse.write_parse

    def watching(*a, **kw):                    # what the record says while write_parse runs: no outcome yet
        record_file = tmp_path / "records" / map_parsing.PARSE_RECORD
        seen.append(json.loads(record_file.read_text()).get("ok") if record_file.exists() else None)
        return real_write(*a, **kw)
    monkeypatch.setattr(map_parse, "write_parse", watching)
    with pytest.raises(Refused, match="already holds an entry"):
        parse(new_map, cache, Racing(L2_PARSE.read_text()), tmp_path)
    assert seen == [None]
    record = json.loads((tmp_path / "records" / map_parsing.PARSE_RECORD).read_text())
    assert record["ok"] is False and "already holds an entry" in record["errors"][0] and "written" not in record
    assert record["call"]["cost_usd"] == 2.9                       # the call happened and is kept
    other = map_parse.lookup(new_map, cache=cache)
    assert other.provenance == {"made_by": {"call": "another parse"}}


class _Breaking:
    """A gateway factory whose gateway raises ``exc`` from ``where`` (declare, start_trip or ask)."""

    def __init__(self, where, exc):
        self.where, self.exc = where, exc

    def __call__(self, *a, **kw):
        gateway = make_gateway(*a, **kw)

        def broken(*args, **kwargs):
            raise self.exc
        setattr(gateway, self.where, broken)
        return gateway


@pytest.mark.parametrize("where, exc", [
    ("declare", ChannelError("no such channel")),
    ("start_trip", KeyError("static")),
    ("ask", RuntimeError("broken\nacross lines")),
])
def test_any_exception_in_the_call_is_a_one_line_refusal_with_a_record(new_map, cache, tmp_path, capsys, where, exc):
    fake = FakeCLI(L2_PARSE.read_text())
    status = map_parsing.main(["--map", str(new_map), "--cache", str(cache), "--records", str(tmp_path / "records"),
                               "--allow-model-calls"], make=_Breaking(where, exc), transport=fake,
                              executable="claude")
    err = capsys.readouterr().err
    assert status == map_parsing.REFUSED_EXIT and err.startswith("refused: ") and err.count("\n") == 1
    assert type(exc).__name__ in err and "Traceback" not in err
    record = json.loads((tmp_path / "records" / map_parsing.PARSE_RECORD).read_text())
    assert record["ok"] is False and type(exc).__name__ in record["errors"][0]
    assert map_parse.lookup(new_map, cache=cache) is None


@pytest.mark.parametrize("flags, words", [
    (["--effort", "turbo"], "effort must be one of"),
    (["--model", "gpt-5.5", "--effort", "turbo"], "Codex CLI effort must be one of"),
    (["--model", "mystery-1"], "names no backend"),
    (["--backend", "nosuch"], "unknown backend"),
])
@pytest.mark.parametrize("paid", [False, True])
def test_a_call_the_backend_would_refuse_is_refused_before_anything_is_made(new_map, cache, tmp_path, capsys,
                                                                            flags, words, paid):
    """The dry run refuses it with the paid run's own check (gateways.check_config), and the paid run refuses it
    before its records folder exists."""
    fake = FakeCLI(L2_PARSE.read_text())
    argv = ["--map", str(new_map), "--cache", str(cache), "--records-root", str(tmp_path / "r"), *flags]
    status = map_parsing.main(argv + (["--allow-model-calls"] if paid else []), transport=fake, executable="claude")
    captured = capsys.readouterr()
    assert status == map_parsing.REFUSED_EXIT and captured.out == "" and words in captured.err
    assert fake.calls == [] and not (tmp_path / "r").exists()


def test_a_reply_to_another_text_than_the_key_s_is_refused(new_map, cache, tmp_path, monkeypatch):
    """The text the gateway sent (its prompt_sha256) must be the key's prompt: here the step's text gains a byte after
    check_step, so the call sends another prompt and its parse is not entered under the key."""
    real = map_parse.check_step
    monkeypatch.setattr(map_parse, "check_step", lambda step, **kw: real(step, **kw) + "\n")
    with pytest.raises(Refused, match="the text sent has sha256"):
        parse(new_map, cache, FakeCLI(L2_PARSE.read_text()), tmp_path)
    assert map_parse.lookup(new_map, cache=cache) is None


def test_the_dry_run_prints_the_map_s_pixel_byte_and_base64_sizes(new_map, cache, capsys):
    assert map_parsing.main(["--map", str(new_map), "--cache", str(cache)]) == 0
    sizes = json.loads(capsys.readouterr().out)["map_image"]
    with Image.open(new_map) as image:
        assert (sizes["width_px"], sizes["height_px"]) == image.size
    raw = new_map.read_bytes()
    assert sizes["bytes"] == len(raw) and sizes["base64_bytes"] == len(base64.b64encode(raw))


def test_a_reply_the_old_reader_cut_is_re_read_from_its_stored_stream_with_no_call(new_map, cache, tmp_path,
                                                                                  monkeypatch, capsys):
    """A reply written in two text blocks, read as the gateway read it before its fix 9cdd409c (the result event's last
    block alone), failed its check and wrote nothing; ``--from-record`` re-reads the call's stored stream with today's
    reader and enters the parse a paid call makes from that stream (the same key and topology), with the call's own
    tokens, cost and times and a ``made_by.reread`` block, and calls no model."""
    from mapnav_agent.gateways import claude_cli
    reply = "Reading the map.\n```json\n" + L2_PARSE.read_text() + "\n```"
    fake = FakeStreamCLI(reply, cost=3.9)
    with monkeypatch.context() as old:
        old.setattr(claude_cli, "reply_text", lambda events: None)            # the reader before 9cdd409c
        with pytest.raises(Refused, match="was not written"):
            parse(new_map, cache, fake, tmp_path)
    records = tmp_path / "records"
    record = json.loads((records / "parse_record.json").read_text())
    assert record["ok"] is False and map_parse.lookup(new_map, cache=cache) is None and len(fake.calls) == 1
    status = map_parsing.main(["--map", str(new_map), "--cache", str(cache), "--from-record", str(records)])
    assert status == 0 and json.loads(capsys.readouterr().out)["mode"] == "reread" and len(fake.calls) == 1
    made = map_parse.lookup(new_map, cache=cache)
    paid = parse(new_map, tmp_path / "paid_cache", FakeStreamCLI(reply, cost=3.9), tmp_path / "paid")   # today's
    assert (made.key, made.topology_sha256) == (paid.key, paid.topology_sha256)
    assert made.topology_path.read_bytes() == paid.topology_path.read_bytes()
    usage, got = json.loads((records / "usage.jsonl").read_text()), made.provenance
    assert set(got) == set(paid.provenance) and set(got["made_by"]) == set(paid.provenance["made_by"]) | {"reread"}
    assert (got["tokens_in"], got["tokens_out"], got["cost_usd_reported"]) == (
        usage["input_tokens"], usage["output_tokens"], usage["cost_usd"]) == (20100, 120000, 3.9)
    assert got["made_utc"] == {"started": record["started_utc"], "ended": record["ended_utc"]}
    assert got["made_by"]["parse_record_sha256"] == map_parse.sha256_of(records / "parse_record.json")
    reread = got["made_by"]["reread"]
    assert reread["gateway_fix"] == "9cdd409c" and reread["model_calls"] == 0 and reread["reply_chars"] == len(reply)
    assert reread["stream_sha256"] == map_parse.sha256_of(records / "calls" / "0001" / "stdout.txt")
    assert reread["parse_record_outcome"]["ok"] is False
    assert map_parse.entry_errors(cache / made.key.id) == []
    assert map_parsing.main(["--map", str(new_map), "--cache", str(cache), "--from-record", str(records)]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "cached"


def test_a_re_read_takes_only_this_map_s_one_call_and_a_reply_that_is_a_parse(new_map, cache, tmp_path, capsys):
    """Refused, with nothing written and no model called: a stored reply that is no parse, another map's records, and
    a re-read that asks for a model call."""
    fake = FakeCLI("no parse here")
    with pytest.raises(Refused):
        parse(new_map, cache, fake, tmp_path)
    records = tmp_path / "records"
    with pytest.raises(Refused, match=r"is not entered \(no JSON object found in the reply\); nothing written"):
        map_parsing.reread_parse(new_map, record_dir=records, cache=cache)
    other = tmp_path / "other_map.png"
    other.write_bytes(new_map.read_bytes() + b"y")
    with pytest.raises(Refused, match="records a call for another key"):
        map_parsing.reread_parse(other, record_dir=records, cache=cache)
    assert map_parsing.main(["--map", str(new_map), "--cache", str(cache), "--from-record", str(records),
                             "--allow-model-calls"]) == map_parsing.REFUSED_EXIT
    assert "--from-record makes no model call" in capsys.readouterr().err
    assert map_parse.lookup(new_map, cache=cache) is None and len(fake.calls) == 1


def _with_null_extra():
    topology = json.loads(L2_PARSE.read_text())
    topology["map_notes"]["floors_note"] = None              # area mlH2 L0's first reply of 2026-11-04
    return "Reading the map.\n```json\n" + json.dumps(topology) + "\n```"


def test_a_reply_with_a_null_extra_key_is_written_without_it_and_the_drop_is_recorded(new_map, cache, tmp_path):
    """Owner 2026-11-08: the reply check drops a null extra key where the prompt's schema allows extras and the
    toolkit's schema does not; the parse is written without it, and its entry and its parse record name the key
    (``reply_check``). A parse that drops nothing has no ``reply_check`` (its provenance as before the rule)."""
    made = parse(new_map, cache, FakeCLI(_with_null_extra()), tmp_path)
    assert made.topology_path.read_bytes() == L2_PARSE.read_bytes()
    check = made.provenance["reply_check"]
    assert check == {"dropped_null_extra_keys": ["/map_notes/floors_note"], "rule": map_parse.NULL_EXTRA_RULE}
    record = json.loads((tmp_path / "records" / map_parsing.PARSE_RECORD).read_text())
    assert record["ok"] and record["reply_check"] == check and map_parse.entry_errors(cache / made.key.id) == []
    other = tmp_path / "other.png"
    other.write_bytes(new_map.read_bytes() + b"z")
    clean = parse(other, tmp_path / "c2", FakeCLI("```json\n" + L2_PARSE.read_text() + "\n```"), tmp_path / "r2")
    assert "reply_check" not in clean.provenance
    assert "reply_check" not in json.loads((tmp_path / "r2" / "records" / map_parsing.PARSE_RECORD).read_text())


def test_a_reply_refused_for_a_null_extra_key_re_reads_from_its_record_with_no_call(new_map, cache, tmp_path,
                                                                                  monkeypatch, capsys):
    """Area mlH2 L0's way into the cache: a reply refused before the rule for one null extra key re-reads from its
    stored records (``--from-record``), no model called; the entry holds the paid call's own cost, says it was re-read
    with no call and the first outcome (the refusal), and names the key dropped."""
    fake = FakeCLI(_with_null_extra(), cost=2.468676)
    with monkeypatch.context() as before:
        before.setattr(map_parse, "drop_null_extras", lambda obj, schema=None, stored=None: (obj, []))
        with pytest.raises(Refused, match="'floors_note' was unexpected"):
            parse(new_map, cache, fake, tmp_path)
    records = tmp_path / "records"
    assert map_parse.lookup(new_map, cache=cache) is None
    assert map_parsing.main(["--map", str(new_map), "--cache", str(cache), "--from-record", str(records)]) == 0
    assert json.loads(capsys.readouterr().out)["mode"] == "reread" and len(fake.calls) == 1
    made = map_parse.lookup(new_map, cache=cache)
    assert made.topology_path.read_bytes() == L2_PARSE.read_bytes()
    got = made.provenance
    assert got["cost_usd_reported"] == 2.468676 and got["made_by"]["reread"]["model_calls"] == 0
    outcome = got["made_by"]["reread"]["parse_record_outcome"]
    assert outcome["ok"] is False and "'floors_note' was unexpected" in outcome["errors"][0]
    assert got["reply_check"]["dropped_null_extra_keys"] == ["/map_notes/floors_note"]
    assert map_parse.entry_errors(cache / made.key.id) == []


def test_a_re_read_reads_a_ledger_row_whose_text_holds_a_unicode_line_separator(new_map, cache, tmp_path,
                                                                                  monkeypatch):
    """MAINTAINING 3.18: the re-read's ledger (usage.jsonl) is split at "\\n" only. A row whose text holds U+2028,
    U+2029 and U+0085 raw (as a JSON-lines writer keeps them) is still one row, so the re-read enters the parse; split
    with ``str.splitlines()`` the row was three pieces and the records "unreadable"."""
    from mapnav_agent.gateways import claude_cli
    reply = "Reading the map.\n```json\n" + L2_PARSE.read_text() + "\n```"
    with monkeypatch.context() as old:
        old.setattr(claude_cli, "reply_text", lambda events: None)            # the reader before 9cdd409c
        with pytest.raises(Refused, match="was not written"):
            parse(new_map, cache, FakeStreamCLI(reply, cost=3.9), tmp_path)
    usage = tmp_path / "records" / "usage.jsonl"
    row = json.loads(usage.read_text(encoding="utf-8"))
    row["model_reported"] = f"{row['model_reported']}  \x85"
    usage.write_text(json.dumps(row, ensure_ascii=False) + "\n", encoding="utf-8")
    assert " " in usage.read_text(encoding="utf-8")                      # control: raw in the file
    with pytest.raises(ValueError):
        [json.loads(line) for line in usage.read_text(encoding="utf-8").splitlines()]
    made = map_parsing.reread_parse(new_map, record_dir=tmp_path / "records", cache=cache)
    assert made.provenance["made_by"]["reread"]["model_calls"] == 0
