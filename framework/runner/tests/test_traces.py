"""fw-9's run tools: the one-page viewer of a run (``view``), the tool-call script of a mip_nav run for MIP's scripted
endpoint (``replay``; the replayed trip itself: harnesses/ours/mip_nav/tests/test_replay.py) and the code snapshot every
run folder gets (``snapshot``). Offline: run folders made here."""
import json
from pathlib import Path
import subprocess

from PIL import Image
import pytest

from mapnav_agent import events as ev
from mapnav_agent.events import EventLog
from mapnav_runner import replay, run_manifest, snapshot, view
from mapnav_runner.__main__ import main

TRACE = "f" * 32


def _run_folder(tmp_path, harness="mip_nav", *, trajectory=True):
    """A finished run: method/ (events with a look, a model call and its record, a tool call and its action),
    evaluation/trace/trajectory.jsonl, report.json."""
    run = tmp_path / "run"
    method = run / "method"
    (method / "looks").mkdir(parents=True)
    Image.new("RGB", (64, 36), (10, 120, 200)).save(method / "looks" / "v0.jpg")
    Image.new("RGB", (64, 36), (200, 120, 10)).save(method / "looks" / "v1.png")
    call = method / "navigator" / "calls" / "0001"
    call.mkdir(parents=True)
    (call / "prompt.txt").write_text("You are controlling <a robot> & more")
    ticks = iter(float(i) for i in range(100))
    log = EventLog(method / "events.jsonl", lambda: next(ticks), harness=harness, trace_id=TRACE)
    log.emit("trip_start", None, x={"cell": "map2world_minimal", "seat": "cc"}, **ev.trip_start_data(
        harness=harness, setting="U", roles={"navigator": {"model": "claude-x", "backend": "claude", "effort": "low"}},
        tools={"navigator": ["observe", "step"]}, prompt_dir=ev.SCHEMA_DIR, version="1.2.3"))
    log.emit("views", 0, trigger="start", observation_id="o1", odom=None,
             views=[{"view_id": "ahead", "bearing_deg": 0.0, "path": "looks/v0.jpg"}])
    start = log.emit("model_call", 1, role="navigator", phase="start", reason="act", session_index=0,
                     first_in_session=True, images=0, image_bytes=0, session_image_bytes=0,
                     text_sha256=ev.sha256_text("t"), channels=["request"])
    for tool, args, by in (("step", {"actions": [{"walk": 2}, {"declare_arrival": "it's the shelter"}]}, "model"),
                           ("walk", {"m": 2}, "harness")):
        seq = log.emit("tool_call", 1, tool=tool, args=args, round=1, rounds_left=0)
        if by == "harness":
            act = log.emit("action", 1, phase="start", action="walk", target=None, budget_left=None)
            log.emit("action", 1, phase="end", cause=act, action="walk", ok=True, outcome="done", walked_m=2.004,
                     turned_deg=None, observation_id=None, blocked_note=None, error=None)
        shown = [str(method / "looks" / "v1.png")] * (2 if by == "model" else 0)     # one file, drawn once
        log.emit("tool_result", 1, cause=seq, x={"by": by, **({"value": {"walked_m": 2.0}} if by == "harness" else {})},
                 tool=tool, status="ok", code=None, problems=[], text_chars=2, text_sha256=ev.sha256_text("ok"),
                 images=shown, truncated=None)
    log.emit("model_call", 1, role="navigator", phase="end", cause=start, ok=True, call_index=1,
             record="navigator/calls/0001",
             usage={"call_index": 1, "backend": "claude", "model": "claude-x", "input_tokens": 100,
                    "output_tokens": 7, "cost_usd": 0.25}, reply_sha256=ev.sha256_text("r"), error=None,
             attempt=None, final=None)
    log.emit("trip_end", None, termination="declared_arrival", declared_arrival=True, wall_s=3.0,
             usage_by_role={"navigator": {"calls": 1, "cost_usd": 0.25, "input_tokens": 100, "output_tokens": 7}},
             error=None)
    log.close()
    if trajectory:
        trace = run / "evaluation" / "trace"
        trace.mkdir(parents=True)
        trace.joinpath("trajectory.jsonl").write_text(
            "".join(json.dumps({"t": t, "x": t * 1.0, "y": 0.5 * t, "yaw_deg": 0.0}) + "\n" for t in range(4)))
    (run / "report.json").write_text(json.dumps({"status": "FINISHED", "episode_id": "e1"}))
    return run


# ----- view ---------------------------------------------------------------------------------------------------------
def test_the_page_shows_the_run_its_cost_trajectory_views_and_calls_offline(tmp_path):
    page = view.page(view.Folders.of(_run_folder(tmp_path)))
    assert page.startswith("<!doctype html>") and "<title>mip_nav run run</title>" in page
    for words in ("declared_arrival", "1.2.3", "0.25", TRACE, "step 1", "<polyline", "world metres",
                  "data:image/jpeg;base64,", "ahead (0 deg)", "prompt.txt", "&lt;a robot&gt; &amp; more",
                  "<b>tool</b> step", "walked 2 m", "in 100 / out 7 tokens", "by harness", "&quot;walked_m&quot;: 2.0",
                  "<figcaption>v1.png</figcaption>"):
        assert words in page, words
    assert page.count("data:image/jpeg") == 2         # the view and the tool result's picture, each once
    assert "http://" not in page and "https://" not in page and "<script" not in page     # opens offline


def test_the_same_page_reads_a_method_folder_and_says_what_is_missing(tmp_path):
    run = _run_folder(tmp_path, harness="mapgpt", trajectory=False)
    page = view.page(view.Folders.of(run / "method"))
    assert "mapgpt run method" in page and "no true trajectory in this folder" in page


def test_the_trajectory_is_drawn_on_the_map_through_the_run_s_warp(tmp_path, monkeypatch):
    run = _run_folder(tmp_path)
    Image.new("RGB", (2000, 1000), (250, 250, 250)).save(tmp_path / "map.png")
    (run / "report.json").write_text(json.dumps({"inputs": {"map": str(tmp_path / "map.png")}}))

    class Warp:
        def __init__(self, report):
            assert report["inputs"]["map"].endswith("map.png")

        def to_px(self, pts):
            import numpy as np
            return np.asarray(pts) * 100.0
    monkeypatch.setattr("mapnav_runner.run_map.RunMap", Warp)
    page = view.page(view.Folders.of(run))
    assert '<svg class=map viewBox="0 0 1100 550"' in page and "<image href=\"data:image/jpeg" in page
    assert "165.0,82.5" in page          # (3 m, 1.5 m) * 100 px/m * 0.55, the map's shrink


def test_view_writes_the_page_and_the_otlp_spans_and_refuses_a_folder_with_no_run(tmp_path, capsys):
    run = _run_folder(tmp_path)
    assert main(["view", str(run), "--otlp", str(tmp_path / "spans.json")]) == 0
    page = tmp_path / "run.view.html"                   # beside the run folder, not in it
    assert page.is_file() and capsys.readouterr().out.strip() == str(page) and not (run / "view.html").exists()
    spans = json.loads((tmp_path / "spans.json").read_text())["resourceSpans"][0]["scopeSpans"][0]["spans"]
    assert {s["name"] for s in spans} >= {"invoke_agent mip_nav", "step 1", "chat claude-x", "execute_tool step"}
    assert main(["view", str(tmp_path / "nothing")]) == 2
    assert "VIEW_NO_RUN" in capsys.readouterr().err


# ----- replay -------------------------------------------------------------------------------------------------------
def test_the_script_is_the_model_s_tool_calls_in_order_and_quoted_for_hydra(tmp_path, capsys):
    run = _run_folder(tmp_path)
    assert main(["replay", str(run), "--tools-only"]) == 0
    doc = json.loads((tmp_path / "run.replay_script.json").read_text())
    assert doc["schema"] == "mapnav.replay_script/1" and doc["cell"] == "map2world_free_walk"   # minimal's free twin
    assert doc["script"] == [["step", {"actions": [{"walk": 2}, {"declare_arrival": "it's the shelter"}]}]]
    assert doc["override"] == ("api.gateway_script='[[\"step\",{\"actions\":[{\"walk\":2},{\"declare_arrival\":"
                               "\"it\\'s the shelter\"}]}]]'")
    assert doc["source"]["trace_id"] == TRACE and doc["source"]["harness_version"] == "1.2.3"
    assert doc["source"]["cell"] == "map2world_minimal" and len(doc["source"]["events_sha256"]) == 64


def test_replay_refuses_another_harness_a_run_without_tool_calls_and_no_flag(tmp_path, capsys):
    with pytest.raises(replay.ReplayRefused, match=r"^REPLAY_NOT_SCRIPTABLE: .* 'mapgpt' run; only \['mip_nav'\]"):
        replay.script_of(_run_folder(tmp_path / "a", harness="mapgpt"))
    with pytest.raises(replay.ReplayRefused, match=r"^REPLAY_NO_EVENTS: "):
        replay.script_of(tmp_path / "none")
    quiet = tmp_path / "b"
    quiet.mkdir()
    log = EventLog(quiet / "events.jsonl", lambda: 0.0, harness="mip_nav")
    log.emit("trip_start", None, **ev.trip_start_data(harness="mip_nav", setting="U", roles={}, tools={},
                                                        prompt_dir=ev.SCHEMA_DIR, version="1"))
    log.close()
    with pytest.raises(replay.ReplayRefused, match=r"^REPLAY_NO_TOOL_CALLS: "):
        replay.script_of(quiet)
    with pytest.raises(SystemExit):
        main(["replay", str(quiet)])        # --tools-only is the one replay this command makes


def test_viewing_and_replaying_a_finalized_run_leave_its_manifest_true(tmp_path, capsys):
    run = _run_folder(tmp_path)
    run_manifest.finalize(run, "r1")
    for folder in (run, run / "method"):            # a method folder lies in the run: its outputs go beside the run
        assert main(["view", str(folder)]) == 0 and main(["replay", str(folder), "--tools-only"]) == 0
    assert run_manifest.verify(run) is None
    assert sorted(p.name for p in tmp_path.iterdir()) == ["run", "run.replay_script.json", "run.view.html"]
    capsys.readouterr()
    assert main(["view", str(run), "--out", str(run / "method" / "v.html")]) == 2
    assert "VIEW_INSIDE_RUN: " in capsys.readouterr().err
    assert main(["view", str(run), "--otlp", str(run / "spans.json")]) == 2
    assert "VIEW_INSIDE_RUN: " in capsys.readouterr().err
    assert main(["replay", str(run), "--tools-only", "--out", str(run / "s.json")]) == 2
    err = capsys.readouterr().err
    assert "REPLAY_INSIDE_RUN: " in err and "makes ./mapnav compare refuse the run" in err
    assert run_manifest.verify(run) is None


def test_replay_names_each_cell_s_free_twin_and_refuses_a_cell_without_one(tmp_path):
    run = _run_folder(tmp_path)
    events = run / "method" / "events.jsonl"
    rows = [json.loads(line) for line in events.read_text().splitlines()]

    def with_cell(cell):
        rows[0]["x"]["cell"] = cell
        events.write_text("".join(json.dumps(r) + "\n" for r in rows))
        return replay.script_of(run)
    assert with_cell("map2world_jev")["cell"] == "map2world_free_jev"
    assert with_cell("map2world_free_tool")["cell"] == "map2world_free_tool"
    with pytest.raises(replay.ReplayRefused, match=r"^REPLAY_CELL_NOT_REPLAYABLE: .* cell 'map2world_other', which has "
                                                   r"no free twin .*for the protocol, not the world"):
        with_cell("map2world_other")


def test_the_page_draws_at_most_its_pictures_and_says_how_many_more(tmp_path):
    page = view.page(view.Folders.of(_run_folder(tmp_path)), max_pictures=1)
    assert page.count("data:image/jpeg") == 1 and "1 more pictures are not drawn (at most 1 pictures" in page


def test_the_page_stops_drawing_pictures_at_its_byte_cap(tmp_path, monkeypatch):
    monkeypatch.setattr(view, "PICTURE_BYTES", 1)          # the first picture passes the cap; no second is drawn
    page = view.page(view.Folders.of(_run_folder(tmp_path)), max_pictures=50)
    assert page.count("data:image/jpeg") == 1 and "more pictures are not drawn" in page


def test_a_moved_run_folder_still_shows_its_pictures(tmp_path):
    _run_folder(tmp_path / "old")                   # its tool result names its picture by an absolute path
    (tmp_path / "old" / "run").rename(tmp_path / "moved")
    page = view.page(view.Folders.of(tmp_path / "moved"))
    assert page.count("data:image/jpeg") == 2 and "<figcaption>v1.png</figcaption>" in page


def test_world_differences_name_what_the_world_did_otherwise(tmp_path):
    rows = [json.loads(line) for line in (_run_folder(tmp_path) / "method" / "events.jsonl").read_text().splitlines()]
    assert replay.world_differences(rows, rows) == []
    moved = [dict(r, data={**r["data"], "walked_m": 1.0}) if r["kind"] == "action" and r.get("phase") == "end" else r
             for r in rows]
    (line,) = replay.world_differences(rows, moved)
    assert "('action', 'walk', 'done', 2.0, None) != ('action', 'walk', 'done', 1.0, None)" in line
    assert replay.world_differences(rows, rows[:-3])[-1] == "the original has 3 world rows, the replay 2"
    blocked = [dict(r, x={**r["x"], "value": {"walked_m": 0.5, "observation_id": "o2", "frame": "/tmp/x.png"}})
               if r["kind"] == "tool_result" and r["x"]["by"] == "harness" else r for r in rows]
    (line,) = replay.world_differences(rows, blocked)        # the facts differ; a fresh id and a file path do not
    assert "('walked_m', 2.0)" in line and "('walked_m', 0.5)" in line and "o2" not in line


# ----- snapshot -----------------------------------------------------------------------------------------------------
def _git(repo, *args):
    subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True)


def test_the_snapshot_holds_the_commit_the_diff_and_the_untracked_files(tmp_path):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    (repo / "a.py").write_text("x = 1\n")
    _git(repo, "add", "a.py")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "one")
    clean = snapshot.write(tmp_path / "run0", repo)
    assert len(clean["commit"]) == 40 and clean["diff_bytes"] == 0 and clean["untracked_count"] == 0
    (repo / "a.py").write_text("x = 2\n")
    (repo / "new.txt").write_text("n")
    record = snapshot.write(tmp_path / "run1", repo)
    diff = (tmp_path / "run1" / "code" / "diff.patch").read_bytes()
    assert b"+x = 2" in diff and record["diff_sha256"] != clean["diff_sha256"]
    assert record["untracked"] == [{"path": "new.txt", "bytes": 1, "sha256": snapshot._file_facts(repo / "new.txt")[1]}]
    assert json.loads((tmp_path / "run1" / "code" / "snapshot.json").read_text()) == record


def test_an_untracked_file_gone_before_it_is_read_is_recorded_not_a_crash(tmp_path, monkeypatch):
    repo = tmp_path / "repo"
    repo.mkdir()
    _git(repo, "init", "-q")
    _git(repo, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "--allow-empty", "-m", "one")
    (repo / "rotated.log").write_text("x")
    real = snapshot._git

    def git(where, *args):          # the file goes between ``git ls-files`` and the stat (a log rotated)
        out = real(where, *args)
        if "ls-files" in args:
            (repo / "rotated.log").unlink()
        return out
    monkeypatch.setattr(snapshot, "_git", git)
    record, _ = snapshot.take(repo)
    assert record["untracked"] == [{"path": "rotated.log", "bytes": None, "sha256": None}]


def test_a_folder_git_cannot_read_is_recorded_not_refused(tmp_path):
    record = snapshot.write(tmp_path / "run", tmp_path)
    assert record["commit"] is None and record["error"] and (tmp_path / "run" / "code" / "diff.patch").read_bytes() == b""
