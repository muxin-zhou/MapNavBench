"""What a seat's model call used reaches the ledger, from the seat's own record of the session: its stream does not hold it (recorder_script.py runs the
recorder in MIP's interpreter on rows shaped as real sessions wrote them). A real model cannot run here, and the scripted endpoint reports no usage."""
import json
import os
from pathlib import Path
import subprocess

import pytest

from mip_nav.trip import mip_python
from standin import needs_mip

HERE = Path(__file__).resolve().parent


def told(tmp_path, case) -> list:
    needs_mip()
    env = {**{k: v for k, v in os.environ.items() if k != "PYTHONPATH"}, "HOME": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([mip_python(), str(HERE / "recorder_script.py"), str(tmp_path), case], capture_output=True, text=True, env=env, timeout=120)
    assert done.returncode == 0, done.stderr[-1500:]
    return json.loads(done.stdout)


def verbs(rows, verb):
    return [row for row in rows if row["verb"] == verb]


def test_the_seats_the_recorder_tells_apart_are_named_as_mips_adapters_name_them(tmp_path):
    assert told(tmp_path, "seats") == {"claude": True, "codex": True}


def test_a_claude_call_tells_what_the_clis_record_says_it_used_not_the_stream(tmp_path):
    rows = told(tmp_path, "claude_exact")
    replied = verbs(rows, "replied")
    assert [row["tokens"]["output"] for row in replied] == [300, 500]     # the stream said 1
    assert [row["tokens"]["cache_write_1h"] for row in replied] == [5, 5] and {row["session_id"] for row in replied} == {"sess-1"}
    assert replied[0]["cost_usd"] == pytest.approx((10 + 100 + 5 + 300) * 0.001)
    assert json.loads(replied[0]["reply"]) == [{"text": "thinking"}, {"tool": "observe"}]


def test_the_cli_the_seat_pinned_and_the_model_each_reply_names_reach_the_env(tmp_path):
    """Rule 10.5: the briefing's told carries the CLI as the seat pinned it at prepare (its --version probed once), and each reply the id the
    client reported: the Claude seat's messages name one, the Codex seat's none (the framework's Codex gateway records null too)."""
    claude, codex = told(tmp_path / "claude", "claude_exact"), told(tmp_path / "codex", "codex_exact")
    assert claude[0]["client"] == {"path": "/opt/claude", "sha256": "ab", "version": "2.1.312 (Claude Code)"}
    assert codex[0]["client"] == {"path": "/opt/codex", "sha256": "cd", "version": "codex-cli 0.163.0"}
    assert [row["model"] for row in verbs(claude, "replied")] == ["a-model-20261101"] * 2 and verbs(claude, "settled")[0]["model"] == "a-model-20261101"
    assert {row["model"] for row in verbs(codex, "replied") + verbs(codex, "settled")} == {None}
    assert told(tmp_path / "pins", "pins") == {"claude": {"path": "/opt/claude", "sha256": "ab", "version": "2.1.312 (Claude Code)"},
                                              "mini": None, "none": None}


def test_a_reply_is_told_before_the_next_call_begins_and_the_session_settles_once(tmp_path):
    rows = told(tmp_path, "claude_exact")
    assert [row["verb"] for row in rows] == ["told", "replied", "told", "replied", "told", "settled"]
    settled = verbs(rows, "settled")[0]
    assert settled["tokens"]["output"] == 840 and settled["cost_usd"] == 2.5 and json.loads(settled["reply"]) == [{"text": "done"}]
    assert settled["failure"] is None   # is_error alone: the SDK sets it on a clean session
    assert settled["cost_source"] == "cli"     # the CLI's own figure


def test_a_stopped_claude_session_tells_the_reply_it_saw_and_settles_from_the_record(tmp_path):
    rows = told(tmp_path, "claude_stopped")
    assert [row["verb"] for row in rows] == ["told", "replied", "told", "replied", "settled"]
    assert verbs(rows, "replied")[1]["tokens"]["output"] == 700
    settled = verbs(rows, "settled")[0]
    assert settled["stopped"] is True and settled["reply"] is None and settled["tokens"]["output"] == 1000 and settled["tokens"]["input"] == 20
    assert settled["cost_source"] == "price_table"


def test_a_codex_record_flushed_late_never_puts_two_prompts_on_one_row(tmp_path):
    replied = verbs(told(tmp_path, "codex_late"), "replied")
    assert [None if row["tokens"] is None else row["tokens"]["input"] for row in replied] == [None, 1000, 2000]


def test_a_codex_call_tells_its_response_s_usage_from_the_rollout(tmp_path):
    rows = told(tmp_path, "codex_exact")
    replied = verbs(rows, "replied")
    assert [(row["tokens"]["input"], row["tokens"]["cache_read"], row["tokens"]["output"]) for row in replied] == [(1000, 0, 50), (600, 900, 70)]
    assert {row["session_id"] for row in replied} == {"thread-1"}
    assert verbs(rows, "settled")[0]["tokens"]["output"] == 200


def test_a_stopped_codex_session_settles_from_its_rollout(tmp_path):
    settled = verbs(told(tmp_path, "codex_stopped"), "settled")[0]
    assert settled["tokens"]["output"] == 120 and settled["tokens"]["input"] == 1600 and settled["tokens"]["cache_read"] == 900


def test_an_outside_tool_s_motion_past_a_step_s_bound_is_refused_before_any_of_it_runs(tmp_path):
    done = told(tmp_path, "step_past_the_bound")
    assert done["answer"] == ["step error: go_to: actions: at most 2 actions per step"]
    assert verbs(done["told"], "act") == [] and verbs(done["told"], "answered")[0]["failed"] is True


def test_a_step_that_fails_partway_tells_the_model_what_ran_before_it(tmp_path):
    done = told(tmp_path, "step_fails_partway")
    result = json.loads(done["answer"][0])
    assert result["ran"] == 1 and result["results"] == [{"turn": 10}] and result["error"] == "the tool went away"     # the robot did turn
    assert verbs(done["told"], "answered")[0]["value"] == result


def test_a_failure_is_what_the_seat_reports_of_it(tmp_path):
    assert verbs(told(tmp_path / "a", "claude_provider_failed"), "settled")[0]["failure"] == {"message": "API Error: 529", "status": 529}
    assert verbs(told(tmp_path / "b", "claude_refused"), "settled")[0]["failure"] == {"message": "flagged", "refusal": True}
    assert verbs(told(tmp_path / "c", "codex_failed"), "settled")[0]["failure"] == {"message": "unexpected status 500"}
