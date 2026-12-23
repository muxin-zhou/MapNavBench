"""Jev's backend (``gateways.jev``, owner decision O79) with its API's stand-in: the question words byte for byte, the
tool call each set of answers writes, the session it holds and sends whole, a failed call leaving that session as it
was, no key in any record, a picture scaled or refused, the API's failures in the framework's kinds, a role with other
tools refused, what a call's records hold."""
import base64
import hashlib
import http.client
import json
from pathlib import Path
import socket
from urllib.error import URLError

from PIL import Image
import pytest

from mapnav_agent.gateways import (IMAGE_BOUND_KIND, MODEL_FAMILIES, NO_EFFORT, GatewayError, GatewayTurn, JevGateway,
                                   check_config, client_totals, make_gateway, provider_failure_kind)
from mapnav_agent.gateways import jev
from mapnav_agent.gateways.ledger import read_ledger
from mapnav_agent.testing.gateways import ScriptedJevAPI, jev_reply
from mapnav_toolkit import decisions
from mapnav_toolkit.decisions import DecisionFormatError, DecisionHTTPError

KEY = "ts-a-key-no-record-may-hold"
MODEL = "jev-1.14.0"
BRIEFING = "the briefing"


@pytest.fixture(autouse=True)
def the_key(monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", KEY)


def gateway(tmp_path, replies=(), *, tools=("observe", "step"), static=BRIEFING, **options):
    api = ScriptedJevAPI(replies)
    gw = make_gateway("jev", model=MODEL, effort=NO_EFFORT, trip_dir=str(tmp_path / "trip"), transport=api, **options)
    if tools is not None:
        gw.offer_tools([{"title": name} for name in tools])
    gw.start_trip(static, [])
    return gw, api


def a_picture(folder, name="view.jpg", size=(640, 360), kind="JPEG") -> Path:
    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.effect_noise(size, 40).convert("RGB").save(path, kind)
    return path


def records(gw, index=1) -> Path:
    return gw.calls_dir / f"{index:04d}"


def test_the_question_words_are_these_byte_for_byte():
    """Rule 9.1: what Jev is asked, with its lists and the words of its replies (owner decision O79). Any other word is
    a new text (rule 9.3) and another hash."""
    turns = ["-180", "-150", "-120", "-90", "-60", "-45", "-30", "-20", "-15", "-10", "-5", "0", "5", "10", "15", "20",
             "30", "45", "60", "90", "120", "150", "180"]
    walks = ["0", "1", "2", "3", "4", "5", "6", "8", "10", "12", "15", "20"]
    assert jev.QUESTIONS == {
        "action": {"type": "choice",
                   "instructions": "The state is your whole session so far, oldest first. You reply by answering these "
                                   "questions, not by writing JSON: your answers become your one tool call. Which tool "
                                   "call do you make now?",
                   "criteria": {"observe_world": 'observe("world")',
                                "observe_map": 'observe("map")',
                                "step": 'step(actions): turn by your answer to "turn", then walk by your answer to '
                                        '"walk"',
                                "declare_arrival": "step(actions) with declare_arrival: permanently end the episode, "
                                                   "declaring you have reached the destination"}},
        "turn": {"type": "choice",
                 "instructions": "If you step now: how many degrees do you turn first? Positive turns right, negative "
                                 "turns left, 0 does not turn.",
                 "criteria": dict.fromkeys(turns)},
        "walk": {"type": "choice",
                 "instructions": "If you step now: how many meters do you then walk straight ahead? 0 does not walk.",
                 "criteria": dict.fromkeys(walks)}}
    assert list(jev.QUESTIONS["turn"]["criteria"]) == turns and list(jev.QUESTIONS["walk"]["criteria"]) == walks
    assert (jev.REPLY_WORDS, jev.ARRIVAL_WORDS) == ("Your reply: ", "chosen from the options")
    words = json.dumps(jev.QUESTIONS, sort_keys=True, ensure_ascii=True).encode("utf-8")
    assert jev.QUESTIONS_SHA256 == hashlib.sha256(words).hexdigest() == \
        "4b522f88b61cc9de6e26f3ce580b6af9a558e8416cfc090e80ce8888d7658d46"
    assert jev.QUESTIONS_VERSION == f"questions-{jev.QUESTIONS_SHA256[:12]}"


@pytest.mark.parametrize("answers, written", [
    (("observe_world", "30", "5"), '{"tool": "observe", "target": "world"}'),
    (("observe_map", "0", "0"), '{"tool": "observe", "target": "map"}'),
    (("step", "-30", "6"), '{"tool": "step", "actions": [{"turn": -30}, {"walk": 6}]}'),
    (("step", "180", "0"), '{"tool": "step", "actions": [{"turn": 180}]}'),
    (("step", "0", "20"), '{"tool": "step", "actions": [{"walk": 20}]}'),
    (("step", "0", "0"), '{"tool": "step", "actions": []}'),      # the harness refuses it, and asks again
    (("declare_arrival", "15", "1"), '{"tool": "step", "actions": [{"declare_arrival": "chosen from the options"}]}'),
])
def test_each_set_of_answers_writes_the_tool_call_another_model_writes(tmp_path, answers, written):
    gw, _ = gateway(tmp_path, [jev_reply(*answers)])
    reply = gw.ask(GatewayTurn("go", ()))
    assert reply.raw_text == written == (records(gw) / "reply.txt").read_text()


def test_every_call_sends_the_whole_session_oldest_first(tmp_path):
    """No session on the API's side: each state is the one before, its reply and the new turn, a text as a string and a
    picture as its reference; a map's parse follows its picture, as the turn's blocks say."""
    view, the_map = a_picture(tmp_path, "view.jpg"), a_picture(tmp_path, "map.png", (400, 300), "PNG")
    gw, api = gateway(tmp_path, [jev_reply("observe_world"), jev_reply("observe_map"), jev_reply("step", "10", "2")])
    gw.ask(GatewayTurn("begin", ()))
    gw.ask(GatewayTurn("views now", (str(view),)))
    gw.ask(GatewayTurn.from_parts([("text", "your map:"), ("image", str(the_map)), ("text", "the map's parse")]))
    first, second, third = [body["state"] for body in api.bodies]
    assert first == [BRIEFING, "begin"]
    view_ref = second[-1]
    assert second == [BRIEFING, "begin", 'Your reply: {"tool": "observe", "target": "world"}', "views now", view_ref]
    map_ref = third[-2]
    assert third == [*second, 'Your reply: {"tool": "observe", "target": "map"}', "your map:", map_ref,
                     "the map's parse"]
    assert view_ref != map_ref and all(len(reference) == 36 for reference in (view_ref, map_ref))


def test_a_request_holds_each_picture_once_and_the_questions(tmp_path):
    """An asset per file, each referenced (the API refuses one that is not), in the docs' shape; a request without a
    picture has no assets and no pictures' header; long context is on in every call; the key goes as a bearer token."""
    view = a_picture(tmp_path)
    gw, api = gateway(tmp_path, [jev_reply()] * 3)
    gw.ask(GatewayTurn("begin", ()))
    gw.ask(GatewayTurn("first", (str(view),)))
    gw.ask(GatewayTurn("again", (str(view),)))
    body = api.bodies[0]
    assert set(body) == {"model", "state", "questions"} and body["model"] == MODEL
    assert body["questions"] == jev.QUESTIONS
    assert api.headers[0] == {"Content-Type": "application/json", "Authorization": f"Bearer {KEY}",
                              "TypeSafe-Danger-Zone-Long-Context": "true"}
    last = api.bodies[2]
    (reference, asset), = last["assets"].items()
    assert last["state"].count(reference) == 2
    assert asset == {"type": "image", "format": "jpg",
                     "data_base64": base64.b64encode(view.read_bytes()).decode("ascii")}
    assert api.headers[2]["TypeSafe-Danger-Zone-Images"] == "true"
    assert gw.session_image_bytes == 2 * view.stat().st_size      # the bound counts what the session holds


def test_a_png_goes_as_a_png(tmp_path):
    gw, api = gateway(tmp_path, [jev_reply()])
    gw.ask(GatewayTurn("map", (str(a_picture(tmp_path, "map.png", (400, 300), "PNG")),)))
    (asset,) = api.bodies[0]["assets"].values()
    assert asset["format"] == "png"


def test_a_failed_call_leaves_the_session_as_it_was(tmp_path):
    """Nothing of a failed call stays: its asking again sends its turn once, and a failed first call opens no
    session."""
    view = a_picture(tmp_path)
    gw, api = gateway(tmp_path, [DecisionHTTPError(503, "down"), jev_reply("observe_world"),
                                 DecisionHTTPError(503, "down"), jev_reply("step", "5", "1")])
    with pytest.raises(GatewayError):
        gw.ask(GatewayTurn("begin", ()))
    assert gw.session_id is None
    gw.ask(GatewayTurn("begin", ()))
    opened, held = gw.session_id, gw.session_image_bytes
    with pytest.raises(GatewayError) as failed:
        gw.ask(GatewayTurn("views", (str(view),)))
    assert failed.value.sent is True and gw.session_image_bytes == held and gw.session_id == opened
    gw.ask(GatewayTurn("views", (str(view),)))
    assert api.bodies[0]["state"] == api.bodies[1]["state"] == [BRIEFING, "begin"]
    assert api.bodies[3]["state"] == api.bodies[2]["state"]
    assert api.bodies[3]["state"].count("views") == 1 and gw.session_id == opened
    assert gw.session_image_bytes == view.stat().st_size


def test_a_rollover_starts_an_empty_session(tmp_path):
    gw, api = gateway(tmp_path, [jev_reply(), jev_reply()])
    gw.ask(GatewayTurn("begin", ()))
    gw.rollover("the handoff")
    gw.ask(GatewayTurn("next", ()))
    assert api.bodies[1]["state"] == [BRIEFING, "the handoff", "next"]


@pytest.mark.parametrize("failure", [
    DecisionHTTPError(401, f'{{"echo": "{KEY}"}}'),
    OSError(f"connection to Bearer {KEY} refused"),
    DecisionFormatError(f"reply exceeds the parser limit {KEY}"),
    {"model": MODEL, "note": KEY, "answers": {}},                              # an unusable reply that echoes the key
])
def test_no_record_and_no_error_holds_the_key(tmp_path, failure):
    gw, api = gateway(tmp_path, [jev_reply(model=MODEL), failure])
    gw.ask(GatewayTurn("begin", ()))
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("next", ()))
    assert KEY not in str(err.value) and api.headers[1]["Authorization"] == f"Bearer {KEY}"
    held = [p for p in gw.trip_dir.rglob("*") if p.is_file()]
    assert len(held) > 10 and not [p for p in held if KEY.encode() in p.read_bytes()]
    assert "Authorization" not in json.loads((records(gw, 2) / jev.REQUEST_FILE).read_text())["headers"]


def test_a_reply_that_echoes_the_key_is_stored_without_it(tmp_path):
    reply = {**jev_reply(), "note": KEY}
    gw, _ = gateway(tmp_path, [reply])
    gw.ask(GatewayTurn("begin", ()))
    stored = json.loads((records(gw) / "stdout.txt").read_text())
    assert stored["note"] == "[redacted]" and stored["answers"] == reply["answers"]


def test_a_larger_picture_goes_scaled_and_the_records_say_so(tmp_path):
    """The API refuses a side over 1568 px, so a map goes scaled, its shape kept, as a JPEG copy written once."""
    the_map = a_picture(tmp_path, "map.png", (2000, 1775), "PNG")
    gw, api = gateway(tmp_path, [jev_reply(), jev_reply()])
    gw.ask(GatewayTurn("map", (str(the_map),)))
    gw.ask(GatewayTurn("map again", (str(the_map),)))
    (sent,) = sorted((gw.trip_dir / jev.SENT_DIR).iterdir())
    assert sent.suffix == ".jpg"
    with Image.open(sent) as copy:
        assert (copy.format, copy.size) == ("JPEG", (1568, 1392))
    (reference, asset), = api.bodies[1]["assets"].items()
    assert asset["format"] == "jpg" and base64.b64decode(asset["data_base64"]) == sent.read_bytes()
    first = json.loads((records(gw) / jev.REQUEST_FILE).read_text())
    assert first["new_pictures"] == {reference: {
        "sent": str(sent), "format": "jpg", "width": 1568, "height": 1392, "bytes": sent.stat().st_size,
        "sha256": hashlib.sha256(sent.read_bytes()).hexdigest(),
        "from": {"path": str(the_map.resolve()), "width": 2000, "height": 1775}}}
    assert json.loads((records(gw, 2) / jev.REQUEST_FILE).read_text())["new_pictures"] == {}
    called = json.loads((records(gw) / "request.json").read_text())
    assert called["sent_image_paths"] == [str(sent)] and called["turn_image_paths"] == [str(the_map)]
    assert gw.session_image_bytes == 2 * sent.stat().st_size


@pytest.mark.parametrize("size, sent", [((1568, 1568), True), ((280, 280), True), ((1568, 280), True),
                                        ((279, 1000), False), ((1000, 279), False), ((4000, 700), False)])
def test_a_picture_the_api_cannot_take_is_refused_before_anything_is_sent(tmp_path, size, sent):
    """Each side from 280 to 1568 px, as sent: scaled down, 4000 x 700 would go with a side of 274 px."""
    gw, api = gateway(tmp_path, [jev_reply()])
    picture = a_picture(tmp_path, "map.png", size, "PNG")
    if sent:
        gw.ask(GatewayTurn("map", (str(picture),)))
        assert not (gw.trip_dir / jev.SENT_DIR).exists() and len(api.bodies) == 1
        return
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("map", (str(picture),)))
    assert err.value.kind == "image" and err.value.sent is False and api.bodies == []
    assert list(gw.calls_dir.iterdir()) == [] and read_ledger(gw.trip_dir / "usage.jsonl") == []


def test_a_picture_of_another_format_or_too_many_bytes_is_refused(tmp_path, monkeypatch):
    gw, api = gateway(tmp_path, [])
    with pytest.raises(GatewayError, match="takes JPEG and PNG pictures, not GIF") as err:
        gw.ask(GatewayTurn("map", (str(a_picture(tmp_path, "map.gif", (400, 300), "GIF")),)))
    assert err.value.kind == "image" and err.value.sent is False
    monkeypatch.setattr(jev, "MAX_IMAGE_FILE_BYTES", 100)
    with pytest.raises(GatewayError, match="at most 100 bytes") as err:
        gw.ask(GatewayTurn("map", (str(a_picture(tmp_path, "map.png", (400, 300), "PNG")),)))
    assert err.value.kind == "image" and err.value.sent is False and api.bodies == []


@pytest.mark.parametrize("status, kind", [(401, "provider_account"), (403, "provider_account"),
                                          (429, "provider_account"), (500, "provider_outage"), (503, "provider_outage"),
                                          (400, "failed"), (404, "failed"), (413, "failed")])
def test_an_http_error_keeps_the_framework_s_kind_and_its_status(tmp_path, status, kind):
    gw, _ = gateway(tmp_path, [DecisionHTTPError(status, "the body of the error")])
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("begin", ()))
    assert err.value.kind == kind == (provider_failure_kind(err.value.provider) or "failed")
    assert err.value.provider == {"api_error_status": status, "api_error": None, "api_error_origin": "typesafe"}
    record = json.loads((records(gw) / "invocation.json").read_text())
    assert record["provider"] == err.value.provider and record["error_kind"] == kind
    assert (records(gw) / "stderr.txt").read_text() == "the body of the error"


@pytest.mark.parametrize("failure, kind", [
    (TimeoutError("timed out"), "timeout"),
    (socket.timeout("timed out"), "timeout"),
    (URLError(TimeoutError("timed out")), "timeout"),
    (URLError("no route to host"), "failed"),
    (ConnectionResetError("reset"), "failed"),
    (http.client.IncompleteRead(b"x"), "failed"),
    (DecisionFormatError("reply is not JSON"), "parse"),
])
def test_a_request_that_fails_otherwise_keeps_no_provider_status(tmp_path, failure, kind):
    """Without an HTTP status it cannot be the provider's own failure (the runner reads that from the records)."""
    gw, _ = gateway(tmp_path, [failure])
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("begin", ()))
    assert err.value.kind == kind and err.value.provider is None and err.value.sent is True
    assert "provider" not in json.loads((records(gw) / "invocation.json").read_text())


def _changed(path, value):
    reply = jev_reply()
    node = reply
    for key in path[:-1]:
        node = node[key]
    if value is KeyError:
        del node[path[-1]]
    else:
        node[path[-1]] = value
    return reply


@pytest.mark.parametrize("reply", [
    "not an object", ["a list"], {"model": MODEL},
    _changed(["answers"], "no"),
    _changed(["answers", "turn"], KeyError),
    _changed(["answers", "walk", "type"], "score"),
    _changed(["answers", "action", "choice"], "fly"),
    _changed(["answers", "turn", "choice"], "7"),
    _changed(["answers", "turn", "choice"], ["0"]),
    _changed(["answers", "walk", "probabilities"], {"0": 1.0}),
    _changed(["answers", "walk", "probabilities", "0"], 7.0),
    _changed(["answers", "action", "confidence"], 1.5),
    _changed(["answers", "action", "confidence"], None),
    _changed(["usage"], "many"),
    _changed(["usage"], KeyError),
    _changed(["usage", "input_tokens"], KeyError),
    _changed(["usage", "output_tokens"], -1),
], ids=str)
def test_an_unusable_reply_is_a_parse_failure_that_keeps_it_on_record(tmp_path, reply):
    gw, _ = gateway(tmp_path, [reply])
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("begin", ()))
    assert err.value.kind == "parse" and gw.session_id is None
    assert json.loads((records(gw) / "stdout.txt").read_text()) == reply
    assert (records(gw) / "reply.txt").read_text() == ""


def test_an_unusable_answer_still_charges_the_tokens_it_reports(tmp_path):
    gw, _ = gateway(tmp_path, [_changed(["answers", "turn", "choice"], "7")])
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("begin", ()))
    assert err.value.usage["input_tokens"] == 1_000 and err.value.usage["cost_usd"] == pytest.approx(0.000042)


def test_a_model_the_reply_does_not_name_is_only_recorded(tmp_path):
    reply = jev_reply()
    del reply["model"]
    gw, _ = gateway(tmp_path, [reply])
    assert gw.ask(GatewayTurn("begin", ())).usage["model_reported"] is None


@pytest.mark.parametrize("tools", [None, (), ("observe",), ("observe", "step", "walk"), ("look", "walk")])
def test_a_role_offered_other_tools_is_refused_before_anything_is_sent(tmp_path, tools):
    gw, api = gateway(tmp_path, [jev_reply()], tools=tools)
    with pytest.raises(GatewayError, match="answers with the tools") as err:
        gw.ask(GatewayTurn("begin", ()))
    assert err.value.kind == "config" and err.value.sent is False and api.bodies == []
    assert list(gw.calls_dir.iterdir()) == []


@pytest.mark.parametrize("model, effort, words", [
    ("jev-latest", NO_EFFORT, "runs ['jev-1.14.0'], got 'jev-latest'"),
    ("jev-preview", NO_EFFORT, "got 'jev-preview'"),
    ("jev-1.13.0", NO_EFFORT, "got 'jev-1.13.0'"),
    (MODEL, "high", "takes no effort, got 'high'"),
])
def test_only_the_pinned_model_runs_and_no_effort(tmp_path, model, effort, words):
    arguments = dict(model=model, effort=effort, trip_dir=str(tmp_path / "trip"))
    with pytest.raises(GatewayError, match=words.replace("[", r"\[").replace("]", r"\]")) as err:
        check_config("jev", **arguments)
    assert err.value.kind == "config"
    with pytest.raises(GatewayError, match="got"):
        make_gateway("jev", **arguments, transport=ScriptedJevAPI([]))
    assert not (tmp_path / "trip").exists()


def test_no_key_no_gateway(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY")
    with pytest.raises(GatewayError, match="TYPESAFE_API_KEY is unset or empty") as err:
        make_gateway("jev", model=MODEL, effort=NO_EFFORT, trip_dir=str(tmp_path / "trip"))
    assert err.value.kind == "config" and not (tmp_path / "trip").exists()


def test_usage_cost_and_identity(tmp_path):
    """Input tokens are all it was sent, there being no cache; at the list price of $0.042 per million, output free. The
    records carry the question words' identity where a client's version goes, and the model the API named."""
    gw, _ = gateway(tmp_path, [jev_reply(input_tokens=2_000_000, output_tokens=40)])
    usage = gw.ask(GatewayTurn("begin", ())).usage
    assert (usage["input_tokens"], usage["output_tokens"], usage["context_tokens"]) == (2_000_000, 40, 2_000_040)
    assert usage["cache_read_tokens"] is None and usage["cache_write_tokens"] is None
    assert usage["cost_usd"] == pytest.approx(0.084) and usage["cost_source"] == "price_table"
    assert usage["effort"] == NO_EFFORT and usage["backend"] == "jev"
    assert usage["client_version"] == jev.QUESTIONS_VERSION and usage["model_snapshot"] == MODEL
    record = json.loads((records(gw) / "invocation.json").read_text())
    assert record["client"]["version"] == jev.QUESTIONS_VERSION and record["argv"] == ["POST", gw.endpoint]
    totals = client_totals(read_ledger(gw.trip_dir / "usage.jsonl"))
    assert totals["client_versions"] == [jev.QUESTIONS_VERSION] and totals["model_snapshots"] == [MODEL]
    assert gw.totals()["input_tokens"] == 2_000_000


def test_the_window_and_the_bounds(tmp_path):
    """The long-context window, its share ending a session; every call resends the pictures, so a session's bytes are
    bounded as the Claude CLI's are (32 MiB a request at most)."""
    assert MODEL_FAMILIES["jev-"].backend == "jev" and MODEL_FAMILIES["jev-"].context_limit_tokens == 262_144
    assert JevGateway.max_session_image_bytes == 18_000_000 and 18_000_000 * 4 / 3 < jev.MAX_REQUEST_BYTES
    assert JevGateway.keeps_block_order and JevGateway.provider == "typesafe" and not JevGateway.takes_effort
    gw, _ = gateway(tmp_path, [jev_reply(input_tokens=222_822, output_tokens=0),
                               jev_reply(input_tokens=222_823, output_tokens=0)], rollover_fraction=0.85)
    assert gw.context_limit_tokens == 262_144 and gw.rollover_reason() is None
    gw.ask(GatewayTurn("begin", ()))
    assert gw.rollover_reason() is None                    # 85% of 262,144 is 222,822.4
    gw.ask(GatewayTurn("next", ()))
    assert gw.rollover_reason() == "context"


def test_a_session_past_its_picture_bound_is_refused_unsent(tmp_path):
    view = a_picture(tmp_path)
    gw, api = gateway(tmp_path, [jev_reply()])
    gw.max_session_image_bytes = view.stat().st_size - 1
    with pytest.raises(GatewayError) as err:
        gw.ask(GatewayTurn("views", (str(view),)))
    assert err.value.kind == IMAGE_BOUND_KIND and err.value.sent is False and api.bodies == []


def test_a_request_past_the_api_s_size_is_not_sent(tmp_path, monkeypatch):
    gw, api = gateway(tmp_path, [jev_reply()])
    monkeypatch.setattr(jev, "MAX_REQUEST_BYTES", 100)
    with pytest.raises(GatewayError, match="past TypeSafe's 100") as err:
        gw.ask(GatewayTurn("begin", ()))
    assert err.value.kind == IMAGE_BOUND_KIND and api.bodies == []
    assert json.loads((records(gw) / jev.REQUEST_FILE).read_text())["body_bytes"] > 100


def test_a_call_s_record_tells_what_the_session_sent(tmp_path):
    """``jev_request.json``: the headers without the key, the questions, the items and the new pictures it added, and
    the state's hash; the items a call adds and the replies before it make the state the API was sent."""
    view = a_picture(tmp_path)
    gw, api = gateway(tmp_path, [jev_reply("observe_world"), jev_reply("step", "10", "2")])
    gw.ask(GatewayTurn("begin", ()))
    gw.ask(GatewayTurn("views now", (str(view),)))
    first = json.loads((records(gw) / jev.REQUEST_FILE).read_text())
    second = json.loads((records(gw, 2) / jev.REQUEST_FILE).read_text())
    state = api.bodies[1]["state"]
    assert first["headers"] == {"TypeSafe-Danger-Zone-Long-Context": "true"}
    assert second["headers"] == {"TypeSafe-Danger-Zone-Images": "true", "TypeSafe-Danger-Zone-Long-Context": "true"}
    assert first["endpoint"] == decisions.PROVIDERS["typesafe"].endpoint == "https://api.typesafe.ai/v1/systemone"
    assert first["questions"] == jev.QUESTIONS and first["questions_sha256"] == jev.QUESTIONS_SHA256
    assert second["state_items"] == len(state) == 5
    assert second["state_sha256"] == hashlib.sha256(json.dumps(state).encode()).hexdigest()
    sha = lambda text: hashlib.sha256(text.encode()).hexdigest()    # noqa: E731
    assert first["new_items"] == [{"text_chars": len(text), "text_sha256": sha(text)} for text in (BRIEFING, "begin")]
    assert second["new_items"] == [{"text_chars": 9, "text_sha256": sha("views now")}, {"picture": state[-1]}]
    assert set(second["new_pictures"]) == {state[-1]} and second["body_bytes"] > view.stat().st_size
    assert (records(gw, 2) / "prompt.txt").read_text() == "views now"
    assert json.loads((records(gw, 2) / "stdout.txt").read_text()) == jev_reply("step", "10", "2")


def test_the_request_on_the_wire(tmp_path, monkeypatch):
    """Without a stand-in the gateway goes through the framework's one HTTP client to TypeSafe's endpoint: here its
    urlopen answers, so this reads the bytes and the time limit, and nothing leaves the machine."""
    seen = {}

    class Answer:
        def __enter__(self):
            return self

        def __exit__(self, *exc):
            return False

        def read(self, _):
            return json.dumps(jev_reply("observe_map")).encode()

    def urlopen(request, timeout):
        seen.update(url=request.full_url, method=request.get_method(), body=json.loads(request.data), timeout=timeout,
                    headers=dict(request.header_items()))
        return Answer()

    monkeypatch.setattr(decisions, "urlopen", urlopen)
    gw = make_gateway("jev", model=MODEL, effort=NO_EFFORT, trip_dir=str(tmp_path / "trip"), timeout_s=7.0)
    gw.offer_tools([{"title": "observe"}, {"title": "step"}])
    gw.start_trip(BRIEFING, [])
    assert gw.ask(GatewayTurn("begin", ())).raw_text == '{"tool": "observe", "target": "map"}'
    assert (seen["url"], seen["method"], seen["timeout"]) == ("https://api.typesafe.ai/v1/systemone", "POST", 7.0)
    assert seen["body"] == {"model": MODEL, "state": [BRIEFING, "begin"], "questions": jev.QUESTIONS}
    assert seen["headers"]["Authorization"] == f"Bearer {KEY}"
