"""mapnav_runner.run_records: a missing optional record gives its default; a record that is there but unreadable or
malformed is refused with its path (MAINTAINING.md rule 3.7); only a cut last line of an appending writer is skipped."""
import json

import pytest

from mapnav_runner.run_records import read_json, read_jsonl, read_run, reported_or


def test_a_json_record(tmp_path):
    good = tmp_path / "result.json"
    good.write_text(json.dumps({"steps": 3}))
    assert read_json(good) == {"steps": 3} and read_json(good, {}) == {"steps": 3}
    assert read_json(tmp_path / "none.json", {}) == {} and read_json(tmp_path / "none.json", None) is None
    with pytest.raises(FileNotFoundError):
        read_json(tmp_path / "none.json")                                   # no default: the file is required


@pytest.mark.parametrize("content, message", [
    (b'{"steps": 3', "Expecting"),                                          # cut short
    (b"", "Expecting value"),                                               # empty
    (b"[1, 2]", "not a JSON object"),
    (b"null", "not a JSON object"),
    (b'{"a": "\xff"}', "codec"),                                            # not UTF-8
])
def test_a_malformed_json_record_is_refused_with_its_path_even_with_a_default(tmp_path, content, message):
    bad = tmp_path / "report.json"
    bad.write_bytes(content)
    for default in ({}, None):
        with pytest.raises(ValueError, match=message) as info:
            read_json(bad, default)
        assert str(info.value).startswith(f"{bad}: ")


def test_an_unreadable_json_record_is_refused(tmp_path):
    folder = tmp_path / "report.json"
    folder.mkdir()                                                          # there, but not a readable file
    with pytest.raises(IsADirectoryError):
        read_json(folder, {})


def test_a_jsonl_record(tmp_path):
    good = tmp_path / "events.jsonl"
    good.write_text('{"seq": 0}\n\n  \n{"seq": 1}\n')
    assert read_jsonl(good) == [{"seq": 0}, {"seq": 1}] == read_jsonl(good, missing_ok=True, cut_ok=True)
    assert read_jsonl(tmp_path / "none.jsonl", missing_ok=True) == []
    with pytest.raises(FileNotFoundError):
        read_jsonl(tmp_path / "none.jsonl", cut_ok=True)
    folder = tmp_path / "dir.jsonl"
    folder.mkdir()
    with pytest.raises(IsADirectoryError):
        read_jsonl(folder, missing_ok=True, cut_ok=True)


def test_only_a_cut_last_line_is_skipped(tmp_path):
    cut = tmp_path / "events.jsonl"
    cut.write_text('{"seq": 0}\n{"seq": 1}\n{"seq": 2, "da\n\n')
    assert read_jsonl(cut, cut_ok=True) == [{"seq": 0}, {"seq": 1}]
    with pytest.raises(ValueError) as info:
        read_jsonl(cut)
    assert str(info.value) == f"{cut}:3: not JSON"


@pytest.mark.parametrize("content, line, message", [
    ('{"seq": 0}\nnot json\n{"seq": 2}\n', 2, "not JSON"),                 # a bad line before the last
    ('{"seq": 0}\n[1, 2]\n', 2, "not a JSON object"),                     # a whole line, not an object
    ('{"seq": 0}\n\n7\n{"seq": 3}\n', 3, "not a JSON object"),
])
def test_a_malformed_jsonl_record_is_refused_with_its_path_and_line(tmp_path, content, line, message):
    bad = tmp_path / "events.jsonl"
    bad.write_text(content)
    for kwargs in ({}, {"missing_ok": True, "cut_ok": True}):
        with pytest.raises(ValueError) as info:
            read_jsonl(bad, **kwargs)
        assert str(info.value) == f"{bad}:{line}: {message}"
    bad.write_bytes(b'{"seq": 0}\n{"a": "\xff"}\n')
    with pytest.raises(ValueError, match="codec") as info:
        read_jsonl(bad, missing_ok=True, cut_ok=True)
    assert str(info.value).startswith(f"{bad}: ")


def test_a_runs_report_and_episode_are_both_required(tmp_path):
    run = tmp_path / "rd-U-1"
    (run / "evaluation").mkdir(parents=True)
    (run / "report.json").write_text(json.dumps({"config": {"run_name": "named", "design": "hm_rd"},
                                                 "evaluation": {"d": 1}}))
    (run / "evaluation/episode.json").write_text(json.dumps({"episode_id": "area_C-L2-dev-0029"}))
    got = read_run(run)
    assert got == {"dir": str(run), "name": "named", "design": "hm_rd", "report": got["report"], "evaluation": {"d": 1},
                   "episode": {"episode_id": "area_C-L2-dev-0029"}}
    (run / "report.json").write_text(json.dumps({"config": {"design": "hm4"}, "evaluation": None}))
    assert read_run(run)["name"] == "rd-U-1" and read_run(run)["evaluation"] == {}     # the folder's name
    for config in ({}, {"run_name": "named", "design": ""}):           # a design only as the run's spec names it
        (run / "report.json").write_text(json.dumps({"config": config}))
        with pytest.raises(ValueError, match=f"^{run / 'report.json'}: its config names no design$"):
            read_run(run)
    (run / "evaluation/episode.json").unlink()
    with pytest.raises(FileNotFoundError):
        read_run(run)
    (run / "report.json").write_text("[]")
    with pytest.raises(ValueError, match=f"^{run / 'report.json'}: not a JSON object"):
        read_run(run)


def test_a_reported_count_wins_over_the_count_from_events():
    assert reported_or({"steps": 0}, "steps", 9) == 0 and reported_or({"steps": None}, "steps", 9) == 9
    assert reported_or({}, "steps", 9) == 9
