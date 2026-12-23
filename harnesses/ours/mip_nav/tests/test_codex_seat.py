"""What the Codex seat's model is offered and reads, on the CLI's wire: MIP's scripted endpoint keeps every request (AC_FAKE_DUMP: in the
test's own folder, so no other run's requests mix with them). A new CLI that adds a
tool or a text fails here, and is looked at before it runs."""
import base64
import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from mapnav_agent.gateways.codex_cli import DISABLED_FEATURES, SETTINGS

import standin
from golden_words import GOLDEN
from mip_nav.cli import DEFAULT_STEP_ACTIONS
from mip_nav.trip import CODEX_TOOL_TIMEOUT_S, MIP_CODE, codex_closing, mip_python
from standin import needs_mip, run

ARRIVE = ["step", {"actions": [{"declare_arrival": "here"}]}]
THE_CLIS_RESOURCE_READERS = {"list_mcp_resources", "list_mcp_resource_templates", "read_mcp_resource"}


def how_it_ended(result) -> str:
    """The trip's termination and its details (its error among them), for an assertion's message: a trip that ended early says why."""
    return f"the trip ended {result.get('termination')!r}; its details: {json.dumps(result.get('details'), default=str)[-3000:]}"


def wire_of(folder, monkeypatch, *, ending="declared_arrival", **trip) -> tuple[dict, dict]:
    """A trip on the Codex seat: its result, and its last request as the CLI sent it. MIP's scripted endpoint writes each request it gets to
    ``<AC_FAKE_DUMP>.req<N>.json`` (mip/core/api/fake_wire.py); with AC_FAKE_DEBUG it would name the file after its port, beside its log in
    the folder every checkout's MIP logs to, so the test names its own folder and leaves AC_FAKE_DEBUG unset. The trip must have ended as
    ``ending`` says (every trip here declares arrival last): one that ended early fails here, with its termination and error."""
    dumps = Path(folder) / "wire"
    dumps.mkdir()
    monkeypatch.delenv("AC_FAKE_DEBUG", raising=False)
    monkeypatch.setenv("AC_FAKE_DUMP", str(dumps / "codex.json"))
    result, _, _ = run(folder, seat="codex", **trip)
    kept = sorted(dumps.glob("codex.req*.json"), key=lambda p: int(p.suffixes[-2][4:]))
    assert result.get("termination") == ending, how_it_ended(result)
    assert kept, f"the scripted endpoint kept no request in {dumps}; " + how_it_ended(result)
    return result, json.loads(kept[-1].read_text())


def outputs_of(result, request, count) -> list:
    """The function outputs of ``request`` (the trip's last), which must hold at least ``count``: else the message says how many it holds
    and how the trip ended."""
    outputs = [item["output"] for item in request["input"] if item.get("type") == "function_call_output"]
    assert len(outputs) >= count, f"the request read holds {len(outputs)} function outputs, {count} wanted; " + how_it_ended(result)
    return outputs


def offered(request) -> dict:
    spaces = [tool for item in request["input"] if item.get("type") == "additional_tools" for tool in item["tools"]]
    assert all(space["type"] == "namespace" for space in spaces) and not request.get("tools")
    return {space["name"]: {tool["name"]: tool for tool in space["tools"]} for space in spaces}


@pytest.fixture(scope="module")
def a_trip(tmp_path_factory):
    with pytest.MonkeyPatch.context() as patch:
        folder = tmp_path_factory.mktemp("codex_seat")
        return wire_of(folder, patch, moves=[["observe", {"target": "map"}], ["observe", {"target": "world"}], ARRIVE],
                       step_actions=DEFAULT_STEP_ACTIONS)       # a default run's: its words are map2world_u.json's, its picture 400 x 300


def test_the_model_is_offered_observe_and_step_and_the_clis_readers_of_a_bridge_with_no_resources(a_trip):
    result, request = a_trip
    assert result["termination"] == "declared_arrival" and result["tool_calls"] == {"observe": 2, "step": 1}
    tools = offered(request)
    assert sorted(tools) == ["functions", "mcp__env"]
    assert set(tools["functions"]) == THE_CLIS_RESOURCE_READERS
    words = json.loads((GOLDEN / "map2world_u.json").read_text().replace("1143 x 1006", "400 x 300"))["tools"]   # its map as sent (P24)
    assert {name: tool["description"] for name, tool in tools["mcp__env"].items()} == words


def test_it_reads_the_clis_own_system_text_and_the_briefing_and_nothing_of_the_machine_or_the_run(a_trip):
    _, request = a_trip
    said = [(item["role"], part["text"]) for item in request["input"] if item.get("type") == "message" for part in item["content"]
            if part.get("type") in ("input_text", "output_text") and item["role"] != "assistant"]
    developer = [text for role, text in said if role == "developer"]
    assert len(developer) == 2 and developer[0].startswith("You are Codex") and developer[1].startswith("<collaboration_mode>")
    words = json.loads((GOLDEN / "map2world_u.json").read_text())
    assert [text for role, text in said if role == "user"] == [words["system"] + "\n\n" + words["first_message"]]
    everything = json.dumps(said)
    for word in ("<environment_context>", "<skills_instructions>", "<permissions instructions>", "multi_agent", "recommended_plugins", "/tmp/", "mapnav",
                 "map2world", "current_date"):
        assert word not in everything, word


def test_a_tool_result_keeps_its_order_and_a_picture_is_a_picture(a_trip):
    result, request = a_trip
    the_map, views, _ = outputs_of(result, request, 3)
    assert [part["type"] for part in the_map[1:]] == ["input_text", "input_image", "input_text"]
    assert the_map[1]["text"] == "your map:" and the_map[3]["text"].startswith("this is the topological map of your map:")
    assert [part["type"] for part in views[1:]] == ["input_text", *["input_image"] * 4]


def test_a_large_map_reaches_the_model_as_the_record_holds_it(tmp_path, monkeypatch):
    def large_map(folder):
        path = Path(folder) / "large_map.png"
        Image.effect_noise((2000, 2000), 40).convert("RGB").save(path)
        return str(path)

    monkeypatch.setattr(standin, "a_map", large_map)
    result, request = wire_of(tmp_path, monkeypatch, moves=[["observe", {"target": "map"}], ARRIVE])
    outputs = outputs_of(result, request, 1)
    picture = next(part for part in outputs[0] if part["type"] == "input_image")
    assert base64.b64decode(picture["image_url"].split(",", 1)[1]) == Path(result["map_sent"]["sent"]).read_bytes()


def test_a_long_topological_map_reaches_the_model_whole(tmp_path, monkeypatch):
    original = standin.a_parse

    def long_parse(folder, parse=None):
        path = Path(original(folder, parse))
        parse = json.loads(path.read_text())
        parse["nodes"] = [{"id": f"n{i}", "name": f"a place with a rather long name number {i}"} for i in range(2000)]
        path.write_text(json.dumps(parse, indent=1))
        return path

    monkeypatch.setattr(standin, "a_parse", long_parse)
    result, request = wire_of(tmp_path, monkeypatch, moves=[["observe", {"target": "map"}], ARRIVE])
    outputs = outputs_of(result, request, 1)
    text = outputs[0][-1]["text"]
    assert len(text) > 100_000 and "truncated" not in text and '"n1999"' in text


def test_what_closes_it_is_the_frameworks_list_and_a_tool_call_as_long_as_a_run():
    words = codex_closing()
    assert [words[i + 1] for i, word in enumerate(words) if word == "--disable"] == list(DISABLED_FEATURES)
    settings = [words[i + 1] for i, word in enumerate(words) if word == "-c"]
    assert settings[:len(SETTINGS)] == list(SETTINGS) and f"mcp_servers.env.tool_timeout_sec={CODEX_TOOL_TIMEOUT_S}" in settings
    assert "--ignore-user-config" in words and CODEX_TOOL_TIMEOUT_S >= 2 * 3600


def test_mips_seat_file_stays_as_pinned_and_the_closed_seat_is_beside_it():
    needs_mip()
    pinned = (MIP_CODE.parents[2] / "mip_code.sha256").read_text()
    assert "mip/harnesses/codex_cli.py" in pinned and "mip/core/api/fake_wire.py" in pinned and "codex_closed" not in pinned
    done = subprocess.run([mip_python(), "-c", "import mip.harnesses.codex_closed as seat; print(sorted(seat.DIRECT))"], cwd=MIP_CODE, capture_output=True,
                          text=True)
    assert "tool_mode" in done.stdout, done.stderr[-500:]
