"""TripRecorder on a seat's stream and the seat's own record, and step with an outside tool, with no CLI: run in MIP's interpreter by test_recorder.py, HOME a
test folder. Each case prints the verbs it told the env. The rows of the records are shaped as real sessions wrote them (a Claude CLI 2.1.312 session file, a
Codex CLI 0.163 rollout)."""
import json
from pathlib import Path
import sys
from types import SimpleNamespace

MIP_CODE = Path(__file__).resolve().parents[1] / "src" / "mip_nav" / "mip_code"
sys.path.insert(0, str(MIP_CODE))

from mip.harnesses.claude_sdk import ClaudeSdkAdapter  # noqa: E402
from mip.harnesses.codex_cli import CodexCliAdapter  # noqa: E402
from mip.tools.map2world import recorder as module, step as step_module  # noqa: E402
from mip.tools.map2world.recorder import CLAUDE, CODEX, TripRecorder, pinned_cli  # noqa: E402

FOLDER = Path(sys.argv[1])
SESSION = "sess-1"
FILE = FOLDER / ".claude" / "projects" / "-tmp-work" / f"{SESSION}.jsonl"
RUN = FOLDER / "run"
ROLLOUT = RUN / "codex_home" / "episode_0" / "sessions" / "2026" / "11" / "02" / "rollout-1.jsonl"
INPUTS = {"harness": None, "system_prompt": "brief", "first_prompt": "begin", "tool_schemas": []}
PRICE = 0.001    # a dollar per thousand tokens, whatever the kind: no price table is read here
REPORTED = "a-model-20261101"     # the model id a Claude message names (a snapshot of the requested "a-model")
# what the seats pin at prepare, as their adapters keep it (mip.harnesses.claude_sdk, codex_cli: inherent["cli"])
PINS = {CLAUDE: {"path": "/opt/claude", "native": "/opt/claude", "sha256": "ab", "version": "2.1.312 (Claude Code)"},
        CODEX: {"path": "/opt/codex", "native": "/opt/codex-x86_64", "sha256": "cd", "version": "codex-cli 0.163.0"}}


def a_recorder(seat):
    recorder = TripRecorder()
    told = []
    recorder._tell = lambda verb, **kwargs: told.append({"verb": verb, **kwargs})
    recorder._model = "a-model"
    recorder._codex_home = RUN / "codex_home" / "episode_0"
    recorder._client = pinned_cli(SimpleNamespace(inherent={"version": "the seat's", "cli": PINS[seat]}))
    module.pinned_price = lambda ledger, keys=None: (sum(sum(row.values()) for row in ledger.values()) * PRICE, "priced", {})
    recorder.on_event(None, "session_inputs", {**INPUTS, "harness": seat})
    return recorder, told


def assistant(message_id, content, output):
    """A stream's row of the Claude SDK: its usage is the message's at its start."""
    return {"type": "AssistantMessage", "msg": {"content": content, "usage": {"input_tokens": 10, "cache_read_input_tokens": 100, "output_tokens": output},
                                                "message_id": message_id, "session_id": SESSION, "model": REPORTED}}


def session_row(message_id, output):
    return json.dumps({"type": "assistant", "sessionId": SESSION, "message": {"id": message_id, "usage": {
        "input_tokens": 10, "cache_read_input_tokens": 100, "cache_creation": {"ephemeral_1h_input_tokens": 5}, "output_tokens": output}}})


def claude_call(recorder, message_id, *, whole_output):
    recorder.on_raw(None, assistant(message_id, [{"text": "thinking"}], 1))
    recorder.on_raw(None, assistant(message_id, [{"tool": "observe"}], 1))
    recorder.on_event(None, "tool_use", {"id": "t", "name": "observe", "input": {}})
    FILE.parent.mkdir(parents=True, exist_ok=True)
    with FILE.open("a") as file:
        file.write(json.dumps({"type": "user", "message": {"content": "a picture"}}) + "\n")
        file.write(session_row(message_id, 1) + "\n" + session_row(message_id, whole_output) + "\n")
    recorder.on_event(None, "tool_result", {"texts": ["views"]})


def claude_exact():
    recorder, told = a_recorder(CLAUDE)
    claude_call(recorder, "m1", whole_output=300)
    claude_call(recorder, "m2", whole_output=500)
    recorder.on_raw(None, assistant("m3", [{"text": "done"}], 1))
    recorder.on_raw(None, {"type": "ResultMessage", "msg": {"is_error": True, "subtype": "success", "result": "done"}})     # the SDK flags a clean end too
    recorder.on_event(None, "result", {"result": {"usage": {"input_tokens": 30, "cache_read_input_tokens": 300, "output_tokens": 840}, "cost_usd": 2.5}})
    recorder.on_episode_end(None, {})
    return told


def claude_stopped():
    recorder, told = a_recorder(CLAUDE)
    claude_call(recorder, "m1", whole_output=300)
    recorder.on_raw(None, assistant("m2", [{"tool": "step"}], 1))
    recorder.on_event(None, "tool_use", {"id": "t", "name": "step", "input": {}})
    with FILE.open("a") as file:
        file.write(session_row("m2", 700) + "\n")
    recorder.on_episode_end(None, {})       # the session was stopped during its step: no tool result, no result
    return told


def claude_provider_failed():
    recorder, told = a_recorder(CLAUDE)
    recorder.on_raw(None, {"type": "ResultMessage", "msg": {"is_error": True, "subtype": "success", "result": "API Error: 529", "api_error_status": 529}})
    recorder.on_event(None, "result", {"result": {"usage": None}})
    return told


def claude_refused():
    recorder, told = a_recorder(CLAUDE)
    recorder.on_raw(None, {"type": "ResultMessage", "msg": {"is_error": True, "subtype": "success", "result": "flagged", "stop_reason": "refusal"}})
    recorder.on_event(None, "result", {"result": {"usage": None}})
    return told


def usage(input_tokens, cached, output):
    return {"input_tokens": input_tokens, "cached_input_tokens": cached, "cache_write_input_tokens": 0, "output_tokens": output, "reasoning_output_tokens": 0,
            "total_tokens": input_tokens + output}


def token_count(total, last):
    return json.dumps({"timestamp": "t", "type": "event_msg", "payload": {"type": "token_count", "info": {"total_token_usage": usage(*total), "last_token_usage": usage(*last)}}})


def codex_call(recorder, line=None):
    recorder.on_event(None, "tool_use", {"id": "i", "name": "mcp__env__observe", "input": {"target": "world"}})
    if line is not None:
        ROLLOUT.parent.mkdir(parents=True, exist_ok=True)
        with ROLLOUT.open("a") as file:
            file.write(line + "\n")
    recorder.on_event(None, "tool_result", {"texts": ["views"]})


def codex_exact():
    recorder, told = a_recorder(CODEX)
    recorder.on_event(None, "system_init", {"thread_id": "thread-1", "model": "a-model"})
    codex_call(recorder, token_count((1000, 0, 50), (1000, 0, 50)))
    codex_call(recorder, token_count((2500, 900, 120), (1500, 900, 70)))
    recorder.on_event(None, "result", {"result": {"usage": {"input_tokens": 4500, "cached_input_tokens": 2300, "output_tokens": 200}, "thread_id": "thread-1"}})
    return told


def codex_late():
    """Its record is flushed after the first call is told: no row holds two prompts."""
    recorder, told = a_recorder(CODEX)
    recorder.on_event(None, "system_init", {"thread_id": "thread-1", "model": "a-model"})
    codex_call(recorder)
    codex_call(recorder, token_count((1000, 0, 50), (1000, 0, 50)) + "\n" + token_count((3000, 0, 100), (2000, 0, 50)))
    codex_call(recorder)
    return told


def codex_stopped():
    recorder, told = a_recorder(CODEX)
    recorder.on_event(None, "system_init", {"thread_id": "thread-1", "model": "a-model"})
    codex_call(recorder, token_count((1000, 0, 50), (1000, 0, 50)))
    recorder.on_event(None, "tool_use", {"id": "i2", "name": "mcp__env__step", "input": {"actions": []}})
    with ROLLOUT.open("a") as file:
        file.write(token_count((2500, 900, 120), (1500, 900, 70)) + "\n")
    recorder.on_event(None, "result", {"result": {"usage": {}, "thread_id": "thread-1"}})     # killed: no turn.completed
    return told


def codex_failed():
    recorder, told = a_recorder(CODEX)
    recorder.on_event(None, "driver_error", {"error": {"type": "error", "message": "reconnecting"}})
    recorder.on_event(None, "driver_error", {"error": {"type": "turn.failed", "error": {"message": "unexpected status 500"}}})
    recorder.on_event(None, "result", {"result": {"usage": {}}})
    return told


def a_step(motion):
    """step, with an outside tool ``go_to`` that answers ``motion``, over a stand-in of the env's verbs: at most two primitives in a step."""
    told, tools = [], {}

    def call(verb, **kwargs):
        told.append({"verb": verb, **kwargs})
        if verb == "called":
            return {"seq": 1}
        if verb == "check":
            return {"problems": ["actions: at most 2 actions per step"] if len(kwargs["actions"]) > 2 else []}
        if verb == "act":
            return {"entry": {kwargs["kind"]: kwargs["value"]}, "walked_total_m": 1, "episode_over": False}
        return {"position": None} if verb == "position" else {}

    session = SimpleNamespace(tool_calls=0, episode_over=False, end_reason=None, call=call, moved=lambda: None)
    step_module.inside_of = lambda s: SimpleNamespace(kinds={"go_to": "a tool"}, motion=motion)
    mcp = SimpleNamespace(tool=lambda description: lambda function: tools.setdefault("step", function))
    step_module.register(mcp, session, "words")
    return tools["step"], told


def step_past_the_bound():
    step, told = a_step(lambda kind, value: [{"turn": 1}, {"turn": 2}, {"walk": 3}])
    return {"answer": step([{"go_to": 1}]), "told": told}


def step_fails_partway():
    def motion(kind, value):
        raise ValueError("the tool went away")

    step, told = a_step(motion)
    return {"answer": step([{"turn": 10}, {"go_to": 1}]), "told": told}


def pins():
    """What the recorder passes of a seat's pin, and of a seat that pins none (mini: no "cli")."""
    return {"claude": pinned_cli(SimpleNamespace(inherent={"cli": PINS[CLAUDE]})), "mini": pinned_cli(SimpleNamespace(inherent={"version": "2.0"})),
            "none": pinned_cli(SimpleNamespace())}


case = sys.argv[2]
if case == "seats":
    print(json.dumps({"claude": ClaudeSdkAdapter.name == CLAUDE, "codex": CodexCliAdapter.name == CODEX}))
else:
    print(json.dumps(globals()[case]()))
