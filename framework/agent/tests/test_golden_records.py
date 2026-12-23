"""The golden-record helper the designs' golden tests share (mapnav_agent.testing.golden): normalization, the
golden files' layout, the check's message (the file and its first differing line), the command line (check, re-pin,
dump) and the template coverage."""
import json
from pathlib import Path

import pytest

from mapnav_agent.testing import golden


def test_normalizer_replaces_folders_ids_clocks_tracebacks_and_float_noise(tmp_path):
    norm = golden.Normalizer({tmp_path: "<tmp>"})
    first, second = "0000001e-0000-4000-8000-00000000001e", "0000001f-0000-4000-8000-00000000001f"
    value = {"path": str(tmp_path / "trip" / "a.png"), "elapsed_s": 1.234, "utc": "2026-10-21T10:00:00Z",
             "wall_s": 9.9, "traceback": "Traceback ... line 12", "x": 0.1 + 0.2, "zero": -1e-9, "n": 3,
             "assets": {first: {"ref": first}, second: {"ref": second}}, "session": f"scripted-{first}",
             "observation_id": "466d9f0ab50e4060b4f0835ffb61181d", "sha256": "ab" * 32, "none": None,
             "list": [1.0000001, "kept"]}
    got = norm.value(value)
    assert got["path"] == "<tmp>/trip/a.png"
    assert (got["elapsed_s"], got["utc"], got["wall_s"], got["traceback"]) == ("<clock>",) * 3 + ("<traceback>",)
    assert got["x"] == 0.3 and got["zero"] == 0.0 and got["n"] == 3 and got["list"] == [1.0, "kept"]
    assert got["assets"] == {"<uuid:1>": {"ref": "<uuid:1>"}, "<uuid:2>": {"ref": "<uuid:2>"}}
    assert got["session"] == "scripted-<uuid:1>" and got["observation_id"] == "<uuid:3>"
    assert got["sha256"] == "ab" * 32 and got["none"] is None             # a sha256 is no id; None stays None
    (tmp_path / "real").mkdir()
    (tmp_path / "link").symlink_to(tmp_path / "real")
    resolved = golden.Normalizer({tmp_path / "link": "<tmp>"})
    assert resolved.text(str(tmp_path / "real" / "x")) == "<tmp>/x"        # the resolved form is replaced too


def test_golden_text_puts_deep_values_on_one_line():
    value = {"scenario": {"rows": [{"kind": "trip_start", "data": {"b": 1, "a": [1, 2]}}]}, "flat": [1, 2]}
    text = golden.golden_text(value)
    assert json.loads(text) == value and text.endswith("\n")
    assert '   {"data": {"a": [1, 2], "b": 1}, "kind": "trip_start"}' in text.splitlines()
    assert text.splitlines()[1:4] == [' "flat": [', "  1,", "  2"]


def test_check_names_the_file_and_its_first_differing_line(tmp_path):
    golden_dir = tmp_path / "golden"
    goldens = golden.Goldens(files={"a.json": {"k": ["x", "y"], "z": 1}})
    assert golden.write_goldens(golden_dir, goldens) == ["a.json"]
    golden.check(golden_dir, "a.json", {"k": ["x", "y"], "z": 1}, "REPIN")       # equal: no error
    with pytest.raises(AssertionError) as info:
        golden.check(golden_dir, "a.json", {"k": ["x", "Y"], "z": 1}, "REPIN")
    message = str(info.value)
    assert message.startswith(f"{golden_dir / 'a.json'}:4: ") and "at line 4" in message
    assert 'golden: "y"' in message and 'fresh:  "Y"' in message and "re-pin: REPIN" in message
    with pytest.raises(AssertionError, match="is missing"):
        golden.check(golden_dir, "b.json", {}, "REPIN")


def test_a_long_differing_line_is_shown_around_the_change(tmp_path):
    long = "a" * 300
    golden.write_goldens(tmp_path, golden.Goldens(files={"a.json": {"s": {"t": {"u": long + "b" + long}}}}))
    with pytest.raises(AssertionError) as info:
        golden.check(tmp_path, "a.json", {"s": {"t": {"u": long + "c" + long}}}, "REPIN")
    golden_line = next(line for line in str(info.value).splitlines() if line.lstrip().startswith("golden:"))
    assert "ab" in golden_line and len(golden_line) < 2 * golden.CONTEXT_CHARS + 30


def test_first_difference_counts_a_missing_line():
    assert golden.first_difference("a\nb\n", "a\nb\n") is None
    assert golden.first_difference("a\nb\n", "a\n") == (2, "b", "<end of file>")


def test_a_label_holds_one_text():
    book = golden.Goldens()
    assert book.text("x", "one") == golden.sha256_text("one") == book.text("x", "one")
    with pytest.raises(ValueError, match="two different texts"):
        book.text("x", "two")
    value = {"a": ["s1", {"b": "s2"}]}
    assert book.json("y", value) == golden.sha256_text(golden.canonical_json(value))
    assert {"s1", "s2"} <= set(book.strings)


def test_main_checks_repins_and_dumps(tmp_path, capsys):
    folder = tmp_path / "golden"
    state = {"value": 1}

    def produce():
        book = golden.Goldens()
        book.files = {"a.json": {"v": state["value"], "h": book.text("t/one.txt", "text one")}}
        return book

    assert golden.main(produce, folder, [], repin="REPIN") == 1                    # nothing pinned yet
    assert golden.main(produce, folder, ["--repin"], repin="REPIN") == 0 and (folder / "a.json").is_file()
    assert golden.main(produce, folder, [], repin="REPIN") == 0
    state["value"] = 2
    assert golden.main(produce, folder, [], repin="REPIN") == 1
    assert "a.json:3:" in capsys.readouterr().err                                  # ' "v": 2' is line 3
    (folder / "stale.json").write_text("{}\n")
    state["value"] = 1
    assert golden.main(produce, folder, ["--dump", str(tmp_path / "dump")], repin="REPIN") == 1
    assert "stale.json: a golden file this producer no longer writes" in capsys.readouterr().err
    assert (tmp_path / "dump" / "t" / "one.txt").read_text() == "text one"


def test_template_coverage_reads_the_sent_lines_only(tmp_path):
    whole = tmp_path / "whole.md"
    whole.write_text("# Title $name\nA sentence with $value inside it.\nNever sent anywhere.\n\n$only\n")
    turns = tmp_path / "turns.md"
    turns.write_text("A preamble line never sent.\n\n## @first\nFirst section text.\n## @second\nOther: $x end.\n")
    named = tmp_path / "named.md"
    named.write_text("A comment.\n## state.search\nThe views show.\n")
    templates = [golden.TemplateFile(whole), golden.TemplateFile(turns, "sections"),
                 golden.TemplateFile(named, "named_sections")]
    strings = ["# Title X\nA sentence  with 5\ninside it.", "First section text.\nOther: 7 end.", "The views show."]
    with pytest.raises(ValueError, match="not a package folder"):          # names are paths in the design's package
        golden.uncovered_lines(templates, strings, tmp_path)
    (tmp_path / "__init__.py").write_text("")
    got = golden.uncovered_lines(templates, strings, tmp_path)
    assert got["lines_checked"] == {"whole.md": 4, "turns.md": 2, "named.md": 1}
    assert got["uncovered"] == {"whole.md": ["L3: Never sent anywhere."], "turns.md": [], "named.md": []}
    assert golden.repin_command("hm4") == "python -B harnesses/ours/hm4/tests/golden_trips.py --repin"
    assert Path(golden.GOLDEN_DIR) == Path("tests/data/golden")


def test_a_driver_failure_is_kept_when_the_trip_left_records(tmp_path):
    def failing():
        raise AssertionError("jev_check\nassert 'jev_check' in [...]")
    assert golden.run_driver(lambda: None, tmp_path) is None
    with pytest.raises(AssertionError, match="jev_check"):
        golden.run_driver(failing, tmp_path)                      # no records: the failure is the result
    (tmp_path / "events.jsonl").write_text("")
    assert golden.run_driver(failing, tmp_path) == "AssertionError: jev_check"
    assert golden.run_driver(lambda: next(iter(())), tmp_path) == "StopIteration"

    def interrupted():
        raise KeyboardInterrupt
    with pytest.raises(KeyboardInterrupt):
        golden.run_driver(interrupted, tmp_path)
