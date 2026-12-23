"""Jev as a tool another model asks (mapnav_agent.jev_tool, owner decision O85): its words byte for byte, the value it takes,
one request as the O79 gateway sends its own with no key in its records, the answer in the asker's order at Jev's list price,
the scripted cells' stand-in, and every way no answer comes."""
from __future__ import annotations

import json
from pathlib import Path

import pytest
from PIL import Image

from mapnav_agent import jev_tool
from mapnav_agent.jev_tool import Answer, JevAskError, JevTool
from mapnav_toolkit.decisions import DecisionHTTPError

KEY = "test-only-key-0123456789abcdef"     # never a real key: a test's own


def picture(path: Path, size=(640, 360)) -> Path:
    Image.new("RGB", size, (90, 120, 150)).save(path)
    return path


class Transport:
    """TypeSafe's stand-in for a test: keeps each request and answers ``reply(body)``."""

    def __init__(self, reply):
        self.reply, self.calls = reply, []

    def __call__(self, body, headers):
        self.calls.append((body, headers))
        return self.reply(body)


def answering(probabilities, usage=None):
    def reply(body):
        return {"model": "jev-1.14.0", "usage": {"input_tokens": 1200, "output_tokens": 3} if usage is None else usage,
                "answers": {"answer": {"type": "choice", "choice": max(probabilities, key=probabilities.get), "confidence": 0.9,
                                       "probabilities": probabilities}}}
    return reply


def test_its_words_are_the_owners_approved_ones_byte_for_byte():
    """The owner's decision O85 (2 Nov): what Jev reads beside the asker's own words, and what the asker reads."""
    assert jev_tool.LOOK_WORDS == "The robot's last look, one picture per direction: {view_list}."
    assert jev_tool.MAP_WORDS == "The map the robot was given."
    assert jev_tool.REFUSAL == ('jev: value must be {"question": "...", "options": ["...", "..."]}, with two or more '
                                'different options')
    answer = Answer((("left road", 0.62), ("right road", 0.3), ("go back", 0.08)), {}, None, 0.0)
    assert answer.words() == 'Jev\'s answer: "left road" 0.62, "right road" 0.30, "go back" 0.08'


@pytest.mark.parametrize("value", [None, "which?", {"question": "q"}, {"question": "q", "options": ["a"]},
                                   {"question": "q", "options": ["a", "a"]}, {"question": "  ", "options": ["a", "b"]},
                                   {"question": "q", "options": ["a", " "]}, {"question": "q", "options": ["a", 2]},
                                   {"question": "q", "options": ["a", "b"], "more": 1}, {"question": "q", "options": "ab"},
                                   {"question": 3, "options": ["a", "b"]}])
def test_a_value_that_is_not_one_question_and_two_or_more_different_options_is_refused(value):
    assert jev_tool.asked(value) is None


def test_one_question_and_its_options_are_taken_as_written():
    assert jev_tool.asked({"question": "Which way?", "options": ["ahead", "left"]}) == ("Which way?", ["ahead", "left"])


def test_one_request_holds_the_question_its_numbered_options_and_the_state_and_no_record_holds_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", KEY)
    views = [picture(tmp_path / f"view{i}.jpg") for i in range(2)]
    transport = Transport(answering({"1": 0.62, "2": 0.30, "3": 0.08}))
    tool = JevTool(record_dir=tmp_path / "jev", transport=transport)
    answer = tool.ask("Which one?", ["left road", "right road", "go back"],
                      [("text", "words before"), ("image", views[0]), ("image", views[1])])
    (body, headers), = transport.calls
    assert body["model"] == "jev-1.14.0" and body["questions"] == {"answer": {
        "type": "choice", "instructions": "Which one?", "criteria": {"1": "left road", "2": "right road", "3": "go back"}}}
    assert body["state"][0] == "words before" and len(body["state"]) == 3 and set(body["assets"]) == set(body["state"][1:])
    assert headers["Authorization"] == f"Bearer {KEY}" and headers["TypeSafe-Danger-Zone-Images"] == "true"
    assert answer.words() == 'Jev\'s answer: "left road" 0.62, "right road" 0.30, "go back" 0.08'
    assert answer.usage == {"input_tokens": 1200, "output_tokens": 3, "total_tokens": 1203,
                            "cost_usd": pytest.approx(1200 * 0.042 / 1e6)}
    folder = tmp_path / "jev" / "0001"
    assert answer.record == folder and sorted(path.name for path in folder.iterdir()) == ["reply.json", "request.json"]
    assert all(KEY not in path.read_text() for path in folder.iterdir())
    request = json.loads((folder / "request.json").read_text())
    assert request["stand_in"] is False and request["options"] == ["left road", "right road", "go back"]
    assert [item.get("text") for item in request["state"]] == ["words before", None, None]


def test_the_stand_in_reads_no_key_sends_nothing_and_answers_the_first_option(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    tool = JevTool(record_dir=tmp_path / "jev", transport=jev_tool.stand_in)
    answer = tool.ask("q?", ["a", "b"], [("image", picture(tmp_path / "v.jpg"))])
    assert answer.words() == 'Jev\'s answer: "a" 1.00, "b" 0.00'
    assert answer.usage == {"input_tokens": 0, "output_tokens": 0, "total_tokens": 0, "cost_usd": 0.0}
    assert json.loads((tmp_path / "jev" / "0001" / "request.json").read_text())["stand_in"] is True


def test_with_no_key_the_tool_is_refused_before_anything(tmp_path, monkeypatch):
    monkeypatch.delenv("TYPESAFE_API_KEY", raising=False)
    with pytest.raises(JevAskError, match="TYPESAFE_API_KEY is unset or empty") as caught:
        JevTool(record_dir=tmp_path)
    assert caught.value.kind == "config"


def test_a_picture_the_api_cannot_take_is_refused_before_anything_is_sent(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", KEY)
    transport = Transport(answering({"1": 1.0, "2": 0.0}))
    tool = JevTool(record_dir=tmp_path / "jev", transport=transport)
    with pytest.raises(JevAskError, match="280 px a side or more") as caught:
        tool.ask("q", ["a", "b"], [("image", picture(tmp_path / "tiny.png", (100, 100)))])
    assert caught.value.kind == "image" and transport.calls == []
    folder = tmp_path / "jev" / "0001"         # its folder holds why, and no request.json: nothing went
    assert caught.value.record == folder and sorted(path.name for path in folder.iterdir()) == ["failure.json"]


def test_a_request_past_the_api_s_size_is_refused_before_it_goes_and_leaves_no_request_json(tmp_path, monkeypatch):
    """request.json records what was sent, so a request refused for its size has failure.json alone (the review of 2 Nov)."""
    monkeypatch.setenv("TYPESAFE_API_KEY", KEY)
    monkeypatch.setattr(jev_tool, "MAX_REQUEST_BYTES", 100)
    transport = Transport(answering({"1": 1.0, "2": 0.0}))
    tool = JevTool(record_dir=tmp_path / "jev", transport=transport)
    with pytest.raises(JevAskError, match="past TypeSafe's 100") as caught:
        tool.ask("Which one of these two quite long options?", ["the first long option", "the second long option"], [])
    folder = tmp_path / "jev" / "0001"
    assert caught.value.kind == "image" and caught.value.record == folder and transport.calls == []
    assert sorted(path.name for path in folder.iterdir()) == ["failure.json"]
    assert json.loads((folder / "failure.json").read_text())["body_bytes"] > 100


@pytest.mark.parametrize("usage, probabilities, words", [({}, {"1": 0.5, "2": 0.5}, "states its tokens"),
                                                         (None, {"1": 1.0}, "cover exactly the offered candidates")])
def test_a_reply_with_no_tokens_or_a_distribution_over_other_options_is_no_answer(tmp_path, monkeypatch, usage, probabilities,
                                                                                  words):
    monkeypatch.setenv("TYPESAFE_API_KEY", KEY)
    tool = JevTool(record_dir=tmp_path, transport=Transport(answering(probabilities, usage)))
    with pytest.raises(JevAskError, match=words) as caught:
        tool.ask("q", ["a", "b"], [])
    assert caught.value.kind == "parse"


def test_an_http_failure_is_no_answer_and_no_word_of_it_holds_the_key(tmp_path, monkeypatch):
    monkeypatch.setenv("TYPESAFE_API_KEY", KEY)

    def refused(body, headers):
        raise DecisionHTTPError(429, f"slow down, {KEY}")
    tool = JevTool(record_dir=tmp_path, transport=refused)
    with pytest.raises(JevAskError, match="TypeSafe answered HTTP 429") as caught:
        tool.ask("q", ["a", "b"], [])
    assert KEY not in str(caught.value) and KEY not in (tmp_path / "0001" / "failure.json").read_text()
    assert caught.value.record == tmp_path / "0001"
