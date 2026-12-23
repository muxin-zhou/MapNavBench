"""Not a test: MIP's TripRecorder on the stream of a reply of three tools as the Claude CLI writes it, run in MIP's
interpreter (docs/KNOWN_GAPS.md, "A tool row's model call is whichever one MIP's recorder has reached"):

    <MIP's python> harnesses/ours/mip_nav/tests/recorder_interleave.py

The CLI runs each tool as soon as its block is complete, so the first tool's result can come before the reply's next
tool_use (round 1 has such replies: tool_use A, tool_result A, tool_use B, tool_use C, tool_result B, tool_result C).
The recorder tells the env that the next call has begun when every tool_use it has seen has its result: here after A's
result, while B and C, of the same reply, are still to run; the env then stamps them with the next call. It prints the
verbs told after each row; the code of the clean round begins the second call after A's result."""
from pathlib import Path
import sys
from types import SimpleNamespace

MIP_CODE = Path(__file__).resolve().parents[1] / "src" / "mip_nav" / "mip_code"
sys.path.insert(0, str(MIP_CODE))

from mip.tools.map2world import recorder as module  # noqa: E402
from mip.tools.map2world.recorder import CLAUDE, TripRecorder, pinned_cli  # noqa: E402

STREAM = (("tool_use", "A"), ("tool_result", "A"), ("tool_use", "B"), ("tool_use", "C"), ("tool_result", "B"),
          ("tool_result", "C"))


def main():
    recorder = TripRecorder()
    told = []
    recorder._tell = lambda verb, **kwargs: told.append((verb, kwargs.get("asks")))
    recorder._model = "a-model"
    recorder._client = pinned_cli(SimpleNamespace(inherent={"version": "x", "cli": {
        "path": "/opt/claude", "native": "/opt/claude", "sha256": "ab", "version": "2.1.339 (Claude Code)"}}))
    module.price_ledger = lambda ledger, keys=None: (0.0, "priced", {})       # no price table is read here
    recorder.on_event(None, "session_inputs", {"harness": CLAUDE, "system_prompt": "brief", "first_prompt": "begin",
                                               "tool_schemas": []})
    for kind, name in STREAM:
        recorder.on_event(None, kind, {"id": name, "input": {}, "texts": [f"result {name}"]})
        print(f"after {kind} {name}: told {told[1:]}")
    begun = [i for i, (verb, asks) in enumerate(told) if verb == "told" and asks]
    print(f"calls begun: {len(begun)} (the first by the briefing); the second right after A's result: {begun[1] == 1}")


if __name__ == "__main__":
    main()
