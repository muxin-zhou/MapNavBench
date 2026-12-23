"""A JSON-lines text is split at "\\n" and nowhere else (MAINTAINING 3.18, package F1a).

A writer keeps a model's text as it came (``json.dumps(row, ensure_ascii=False)``), so U+2028, U+2029 and U+0085 stand
raw inside a row, and ``str.splitlines()`` splits there too, which cut such a row in two (the writer escapes U+000B,
U+000C and U+001C to U+001E, which ``splitlines()`` also splits at). Three parts here:

- the structure: every ``splitlines`` in our source (a call, a reference such as ``map(str.splitlines, ...)``, or the
  name as a string, ``getattr(x, "splitlines")``) is refused unless its scope is on the pinned ``ALLOWED`` list with
  its count and its reason. A JSON-lines reader of any shape (a helper's caller, an attribute, a lambda, another
  parser than ``json.loads``) needs the split first, so no shape nobody thought of passes: a new ``splitlines`` fails
  until someone writes down why it reads no JSON lines;
- the helper: ``jsonl_lines`` has exactly two copies, one per side the import rules allow (``mapnav_eval.jsonl`` for
  mapnav_eval, the runner and the scripts; ``mapnav_agent.jsonl`` for the agent core and the harnesses), held equal;
- the behaviour: each reader that changed reads a file whose rows hold each of the eight characters inside a text
  back as it was written. The control: the same bytes read with ``splitlines()`` do not.
"""
import ast
from collections import Counter
import inspect
import json
from pathlib import Path
import stat
import sys

import pytest

ROOT = Path(__file__).resolve().parents[1]
SCANNED = ("framework", "harnesses", "scripts", "tests")
# MIP's pinned upstream files (mip_code.sha256) are never changed, so never scanned; our own files beside them in
# mip_code (the map2world tool family, the closed Codex seat) are. A virtual environment or a byte-code folder is not
# our code.
SKIPPED_PARTS = {".venv", ".venv-method", "__pycache__", "node_modules"}
MIP_CODE = Path("harnesses/ours/mip_nav/src/mip_nav/mip_code")
MIP_PINS = ROOT / "harnesses" / "ours" / "mip_nav" / "mip_code.sha256"
RECORDER = (MIP_CODE / "mip" / "tools" / "map2world" / "recorder.py").as_posix()
# One copy per side the import rules allow: the evaluation side (mapnav_eval, the runner, the scripts) and the method
# side (the agent core, the harnesses).
HOMES = {"framework/eval/src/mapnav_eval/jsonl.py", "framework/agent/src/mapnav_agent/jsonl.py"}

# Why a splitlines reads no JSON lines, by kind (each entry below names one).
DOC = "a module docstring's first line, a command's description: no file's lines"
CHILD = "a child process's output or an exception's text, its first or last lines shown in a message; never parsed"
LOG_TAIL = "the tail of a log file, shown in a refusal or a report; never parsed"
PLAIN = "a plain-text file of fixed form (a marker, checksums, a manifest, a link list, a config, an id list): no JSON"
GIT = "git's output (paths and status lines), counted or named; no JSON"
OURS = "a text this repository holds or renders (a prompt, a template, a golden, Python source), split to compare or tidy"
# Every scope of our source that holds a splitlines, with how many it holds and why (pinned: a scope gone, a count
# changed or a new scope fails the test). All but the last five read no JSON lines. The last five do, and each is safe
# or left for a stated reason.
ALLOWED = {
    "framework/agent/src/mapnav_agent/gateways/base.py::probe_client_version": (1, CHILD),
    "framework/agent/src/mapnav_agent/prompt_text.py::tidy": (1, OURS),
    "framework/agent/src/mapnav_agent/testing/conformance_suite.py::_first_line": (1, CHILD),
    "framework/agent/src/mapnav_agent/testing/golden.py::first_difference": (2, OURS),
    "framework/agent/src/mapnav_agent/testing/golden.py::run_driver": (1, CHILD),
    "framework/agent/src/mapnav_agent/testing/golden.py::template_lines": (1, OURS),
    "framework/eval/src/mapnav_eval/remote/host.py::job_identity": (1, CHILD),
    "framework/eval/src/mapnav_eval/remote/shim.py::Shim.sync": (1, CHILD),
    "framework/eval/src/mapnav_eval/remote/shim.py::_run": (1, CHILD),
    "framework/eval/src/mapnav_eval/remote/shim.py::main": (1, DOC),
    "framework/eval/src/mapnav_eval/remote/shim.py::one_line": (1, CHILD),
    "framework/eval/src/mapnav_eval/remote/shim.py::preflight": (1, CHILD),
    "framework/eval/src/mapnav_eval/remote/shim.py::prepare": (1, CHILD),
    "framework/eval/src/mapnav_eval/root.py::is_repo_root": (1, PLAIN),
    "framework/eval/src/mapnav_eval/scenes/base.py::read_sums": (1, PLAIN),
    "framework/eval/src/mapnav_eval/scenes/bim.py::corpus_index": (1, PLAIN),
    "framework/eval/src/mapnav_eval/scenes/carla.py::_links": (1, PLAIN),
    "framework/eval/src/mapnav_eval/scenes/colliders.py::run": (1, CHILD),
    "framework/eval/src/mapnav_eval/scenes/grscenes.py::_maker": (1, CHILD),
    "framework/eval/src/mapnav_eval/scenes/grscenes_stage.py::main": (1, DOC),
    "framework/eval/src/mapnav_eval/scenes/isaac_envs.py::_maker": (1, CHILD),
    "framework/eval/src/mapnav_eval/scenes/isaac_envs_stage.py::main": (1, DOC),
    "framework/eval/src/mapnav_eval/scenes/navverse.py::export": (1, LOG_TAIL),
    "framework/eval/src/mapnav_eval/scenes/navverse_export.py::cmd_export": (1, LOG_TAIL),
    "framework/eval/src/mapnav_eval/scenes/navverse_export.py::main": (1, DOC),
    "framework/eval/src/mapnav_eval/scenes/vcplus.py::_maker": (1, CHILD),
    "framework/eval/src/mapnav_eval/scenes/vcplus_stage.py::main": (1, DOC),
    "framework/eval/src/mapnav_eval/sim/assets.py::resolve_go2_asset": (1, PLAIN),
    "framework/eval/src/mapnav_eval/sim/gpu.py::_proc_locks": (1, PLAIN),
    "framework/eval/tests/data/followers/make_nav2_rpp_golden.py::run_reference": (1, CHILD),
    "framework/eval/tests/remote_support.py::calls": (1, LOG_TAIL),
    "framework/mapladder/engine/mapladder/main.py::main": (1, CHILD),
    "framework/runner/src/mapnav_runner/__main__.py::build_parser": (1, DOC),
    "framework/runner/src/mapnav_runner/area_rasters.py::capture_band": (1, LOG_TAIL),
    "framework/runner/src/mapnav_runner/areas.py::_is_repository": (1, GIT),
    "framework/runner/src/mapnav_runner/bim_areas.py::pin": (1, PLAIN),
    "framework/runner/src/mapnav_runner/bim_episodes.py::definition_source": (1, OURS),
    "framework/runner/src/mapnav_runner/conformance.py::_reason": (1, CHILD),
    "framework/runner/src/mapnav_runner/conformance.py::_suite": (1, CHILD),
    "framework/runner/src/mapnav_runner/doctor.py::_version": (1, CHILD),
    "framework/runner/src/mapnav_runner/doctor.py::method_venv_check": (1, CHILD),
    "framework/runner/src/mapnav_runner/doctor.py::reference_python": (1, PLAIN),
    "framework/runner/src/mapnav_runner/episode.py::method_identity": (1, GIT),
    "framework/runner/src/mapnav_runner/episode.py::worktree_state": (2, GIT),
    "framework/runner/src/mapnav_runner/experiment.py::approved": (1, PLAIN),
    "framework/runner/src/mapnav_runner/inputs.py::repo_identity": (1, GIT),
    "framework/runner/src/mapnav_runner/ladder.py::last_error_line": (1, LOG_TAIL),
    "framework/runner/src/mapnav_runner/paths.py::checkout_root": (1, PLAIN),
    "framework/runner/src/mapnav_runner/run_map.py::main": (1, DOC),
    "framework/runner/src/mapnav_runner/sandbox.py::_venv_cfg": (1, PLAIN),
    "framework/runner/src/mapnav_runner/sandbox.py::probe": (1, CHILD),
    "framework/runner/src/mapnav_runner/snapshot.py::take": (1, CHILD),
    "framework/runner/src/mapnav_runner/sweep.py::episodes_of": (1, PLAIN),
    "framework/toolkit/src/mapnav_toolkit/map_parse.py::_template": (1,
        "the parse template's front matter: a file of this repository, YAML-like lines of which some hold one JSON "
        "string; not JSON lines, and the reader refuses a template holding a \\r"),
    # The five that read JSON lines.
    "harnesses/ours/mip_nav/src/mip_nav/trip.py::cell_tokens": (2,
        "reads JSON: the last stdout line of MIP's own composer, a JSON list of token names (no model text), and its "
        "stderr's last line; mip_nav's trip code, owned by another package in round 3, so left to that package"),
    "harnesses/ours/mip_nav/src/mip_nav/trip.py::cell_tools": (2,
        "reads JSON: the last stdout line of MIP's own composer, a JSON list of tool names (no model text), and its "
        "stderr's last line; mip_nav's trip code, owned by another package in round 3, so left to that package"),
    "framework/eval/src/mapnav_eval/score/room_zone.py::trajectory_levels": (1,
        "reads JSON lines: the truth trajectory, written with json.dumps's default ensure_ascii=True (every non-ASCII "
        "character escaped) and holding poses, no model text, so never cut; a byte changed in room_zone.py moves "
        "room_zone_code_sha256, pinned in every BIM floor's rung verdicts and episodes"),
    f"{RECORDER}::Tail.rows": (1,
        "reads JSON lines that hold model text: the client's session file, in MIP's interpreter (no framework "
        "package there), split as bytes: bytes.splitlines() splits at \\n, \\r and \\r\\n only, and a JSON line holds "
        "no raw \\r, so it never cuts a row; any byte changed under mip_code moves mip_nav's prompt-set sha256 (a "
        "pinned identity value)"),
}
EIGHT = ("\u2028", "\u2029", "\x85", "\x0b", "\x0c", "\x1c", "\x1d", "\x1e")
TEXTS = [f"before{c}after" for c in EIGHT] + ["".join(EIGHT), "plain"]


# ----- the structure ------------------------------------------------------------------------------------------------
def splitlines_by_scope(source: str) -> Counter:
    """How many times each scope of ``source`` (``Class.method``, ``function``, or ``<module>``) names ``splitlines``:
    an attribute of that name (a call ``x.splitlines()``, ``str.splitlines(x)``, or a reference ``str.splitlines``)
    or the name as a string constant (``getattr(x, "splitlines")``, ``methodcaller("splitlines")``)."""
    tree = ast.parse(source)
    parents = {child: node for node in ast.walk(tree) for child in ast.iter_child_nodes(node)}

    def scope(node) -> str:
        names = []
        while node in parents:
            node = parents[node]
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)):
                names.append(node.name)
        return ".".join(reversed(names)) or "<module>"
    return Counter(scope(n) for n in ast.walk(tree)
                   if (isinstance(n, ast.Attribute) and n.attr == "splitlines")
                   or (isinstance(n, ast.Constant) and n.value == "splitlines"))


def mip_upstream() -> set:
    """MIP's pinned upstream files, as repository paths."""
    return {(MIP_CODE / line.split()[1]).as_posix() for line in MIP_PINS.read_text().splitlines() if line.strip()}


def our_sources():
    upstream = mip_upstream()
    for top in SCANNED:
        for path in sorted((ROOT / top).rglob("*.py")):
            rel = path.relative_to(ROOT)
            if SKIPPED_PARTS & set(rel.parts) or rel.as_posix() in upstream:
                continue
            if path.name.startswith("test_") or path.name == "conftest.py":
                continue        # a test reads what it wrote itself, and a split row fails it loudly
            yield rel.as_posix(), path.read_text(encoding="utf-8")


# The shapes of a wrong reader the review planted (review_a.md, should-fix 1 and nit 4), and the base's own reader:
# each must be found, whatever parses the pieces and wherever the split stands.
PLANTED = {
    "a_toolkit_parser": "from mapnav_toolkit.records import strict_json_loads\n"
                        "def f(t):\n    return [strict_json_loads(x) for x in t.splitlines()]\n",
    "map_of_loads": "import json\ndef f(t):\n    return list(map(json.loads, t.splitlines()))\n",
    "split_in_a_helper": "import json\ndef lines(t):\n    return t.splitlines()\n"
                         "def f(t):\n    return [json.loads(x) for x in lines(t)]\n",
    "self_attribute": "import json\nclass R:\n    def __init__(self, t):\n        self.lines = t.splitlines()\n"
                      "    def rows(self):\n        return [json.loads(x) for x in self.lines]\n",
    "loads_in_a_lambda": "import json\nparse = lambda t: [json.loads(x) for x in t.splitlines()]\n",
    "a_decoder": "import json\ndef f(t):\n    d = json.JSONDecoder()\n    return [d.decode(x) for x in t.splitlines()]\n",
    "loads_by_keyword": "import json\ndef f(t):\n    return [json.loads(s=x) for x in t.splitlines()]\n",
    "str_method": "import json\ndef f(t):\n    return [json.loads(x) for x in str.splitlines(t)]\n",
    "a_reference": "import json\ndef f(ts):\n    return [json.loads(x) for x in sum(map(str.splitlines, ts), [])]\n",
    "by_getattr": "import json\ndef f(t):\n    return [json.loads(x) for x in getattr(t, 'splitlines')()]\n",
    "the_base_read_events": "import json\nfrom pathlib import Path\ndef read_events(path):\n    return [json.loads(line) "
                            "for line in Path(path).read_text(encoding='utf-8').splitlines() if line.strip()]\n",
}


@pytest.mark.parametrize("name", sorted(PLANTED))
def test_control_every_planted_reader_shape_is_found(name):
    found = splitlines_by_scope(PLANTED[name])
    assert sum(found.values()) >= 1, name
    assert not set(found) & {s.split("::")[1] for s in ALLOWED}, found    # no planted scope hides behind a pinned name


def test_a_planted_reader_in_our_source_would_fail_the_scan():
    """The scan's own verdict on each planted reader as a file of the agent core: refused, named."""
    for name, source in PLANTED.items():
        rel = f"framework/agent/src/mapnav_agent/zz_{name}.py"
        refused = [f"{rel}::{scope}" for scope in splitlines_by_scope(source) if f"{rel}::{scope}" not in ALLOWED]
        assert refused, name


@pytest.mark.parametrize("source", [
    "import json\ndef f(t):\n    return [json.loads(l) for l in t.split('\\n') if l.strip()]\n",
    "from mapnav_eval.jsonl import jsonl_lines\ndef f(t):\n    return jsonl_lines(t)\n",
    "def f(t):\n    return t.split()\n",
], ids=["split_at_newline", "the_helper", "split_at_whitespace"])
def test_the_scan_finds_no_splitlines_where_there_is_none(source):
    assert splitlines_by_scope(source) == Counter()


def test_no_splitlines_in_our_source_but_the_pinned_places():
    found, scanned = Counter(), set()
    for rel, source in our_sources():
        scanned.add(rel)
        found.update({f"{rel}::{scope}": n for scope, n in splitlines_by_scope(source).items()})
    # control: the scan covered each layer's readers and the support modules of the test folders
    assert {"framework/agent/src/mapnav_agent/event_check.py", "framework/eval/src/mapnav_eval/score/events.py",
            "framework/runner/src/mapnav_runner/run_records.py", "harnesses/ours/mip_nav/src/mip_nav/client_text.py",
            "framework/eval/tests/eval_support.py", "harnesses/ours/mip_nav/tests/standin.py",
            RECORDER} <= scanned
    upstream = mip_upstream()
    assert len(upstream) == 66 and f"{MIP_CODE.as_posix()}/ui/server.py" in upstream and not upstream & scanned
    assert scan_problems(found, ALLOWED) == {}
    assert all(reason.strip() for _, reason in ALLOWED.values())


def scan_problems(found: Counter, allowed: dict) -> dict:
    """What the scan's count of splitlines per scope (``found``) breaks of the pinned list: {} when they agree."""
    pinned = {place: count for place, (count, _) in allowed.items()}
    problems = {
        "a splitlines not on the list (split JSON lines with jsonl_lines, or pin the place with its reason)":
            sorted(set(found) - set(pinned)),
        "pinned but gone": sorted(set(pinned) - set(found)),
        "count changed": sorted(p for p in set(found) & set(pinned) if found[p] != pinned[p])}
    return {k: v for k, v in problems.items() if v}


def test_control_the_list_check_names_a_new_scope_a_gone_one_and_a_changed_count():
    allowed = {"a.py::f": (1, "why"), "a.py::g": (2, "why")}
    assert scan_problems(Counter({"a.py::f": 1, "a.py::g": 2}), allowed) == {}
    assert list(scan_problems(Counter({"a.py::f": 1, "a.py::g": 2, "b.py::h": 1}), allowed)) == [
        "a splitlines not on the list (split JSON lines with jsonl_lines, or pin the place with its reason)"]
    assert scan_problems(Counter({"a.py::f": 1}), allowed) == {"pinned but gone": ["a.py::g"]}
    assert scan_problems(Counter({"a.py::f": 1, "a.py::g": 3}), allowed) == {"count changed": ["a.py::g"]}


# ----- the helper ---------------------------------------------------------------------------------------------------
def test_the_helper_has_one_copy_per_side_and_the_copies_are_equal():
    copies = {}
    for rel, source in our_sources():
        for node in ast.walk(ast.parse(source)):
            if isinstance(node, ast.FunctionDef) and node.name == "jsonl_lines":
                copies[rel] = ast.get_source_segment(source, node)
    assert set(copies) == HOMES
    assert len(set(copies.values())) == 1, copies
    from mapnav_agent import jsonl as agent_jsonl
    from mapnav_eval import jsonl as eval_jsonl
    assert inspect.getsource(agent_jsonl.jsonl_lines) == inspect.getsource(eval_jsonl.jsonl_lines)
    assert inspect.getsource(agent_jsonl.jsonl_lines).count("\n") > 5          # control: a whole function was read


@pytest.mark.parametrize("text", ["", "a", "a\n", "a\nb", "a\nb\n", "a\r\nb\r\n", "a\n\nb\n", "\n", "\n\n", "{}\r\n",
                                  "a\r\n\r\nb", "x\r"])
def test_the_helper_splits_a_plain_file_as_splitlines_did(text):
    from mapnav_eval.jsonl import jsonl_lines
    assert jsonl_lines(text) == text.splitlines()
    assert jsonl_lines(text.encode()) == text.encode().splitlines()


@pytest.mark.parametrize("char", EIGHT)
def test_the_helper_splits_at_newline_only(char):
    from mapnav_eval.jsonl import jsonl_lines
    text = f"a{char}b\nc\n"
    assert text.splitlines() != ["a" + char + "b", "c"]                     # control: splitlines cuts the line
    assert jsonl_lines(text) == [f"a{char}b", "c"]
    assert jsonl_lines(text.encode()) == [f"a{char}b".encode(), b"c"]


# ----- the behaviour of each reader ---------------------------------------------------------------------------------
def rows(**extra) -> list:
    return [{"i": i, "text": text, **extra} for i, text in enumerate(TEXTS)]


def write(path: Path, records) -> Path:
    """As the writers write: one ``json.dumps(row, ensure_ascii=False)`` and a newline per row (the four ASCII
    characters are escaped by JSON itself; U+2028, U+2029 and U+0085 stand raw)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records), encoding="utf-8")
    return path


def test_control_the_files_hold_the_characters_raw_and_splitlines_cuts_them(tmp_path):
    text = write(tmp_path / "f.jsonl", rows()).read_text(encoding="utf-8")
    assert all(c in text for c in ("\u2028", "\u2029", "\x85"))
    with pytest.raises(ValueError):
        [json.loads(line) for line in text.splitlines() if line.strip()]


def test_the_core_s_readers(tmp_path):
    from mapnav_agent import event_check
    from mapnav_agent.gateways.base import json_lines
    from mapnav_agent.gateways.ledger import read_ledger
    from mapnav_agent.testing.golden import read_jsonl
    path = write(tmp_path / "events.jsonl", rows())
    assert event_check.read_events(path) == rows()
    assert event_check.check_file(path, "h")["rows"] == len(TEXTS)             # an old stream: read, then skipped
    assert read_ledger(write(tmp_path / "usage.jsonl", rows())) == rows()
    assert read_jsonl(path) == rows()
    assert json_lines(path.read_text(encoding="utf-8")) == rows()


def test_the_check_of_a_new_format_stream_names_no_line_as_not_json(tmp_path):
    from mapnav_agent import event_check
    from mapnav_agent.events import SCHEMA_VERSION
    path = write(tmp_path / "events.jsonl", rows(schema_version=SCHEMA_VERSION))
    check = event_check.check_file(path, "h")
    assert check["rows"] == len(TEXTS) and not [p for p in check["problems"] if "not JSON" in p], check
    assert check["problems"]                                                  # control: the rows are checked


def test_the_core_s_test_readers(tmp_path):
    from mapnav_agent.protocol import ARRIVAL_DECLARED, RESULT_FILE
    from mapnav_agent.testing import command_contract
    from mapnav_agent.testing.channels import Observed, trip_start_x
    events = [{"kind": "trip_start", "seq": 0, "x": {"request": TEXTS[-2]}},
              *({"kind": "model_call", "phase": "start", "seq": i + 1, "role": "navigator",
                 "data": {"channels": ["map"], "text": t}} for i, t in enumerate(TEXTS)),
              {"kind": ARRIVAL_DECLARED, "seq": 99, "data": {"evidence": TEXTS[0], "termination": "declared_arrival"}},
              {"kind": "trip_end", "seq": 100}]
    path = write(tmp_path / "records" / "events.jsonl", events)
    assert trip_start_x(path) == {"request": TEXTS[-2]}
    trace = Observed()
    trace.add_events(path)
    assert trace.calls == {"navigator": len(TEXTS)}
    assert command_contract._one_line(json.dumps({"message": TEXTS[-2]}, ensure_ascii=False) + "\n") == \
        {"message": TEXTS[-2]}
    (tmp_path / "records" / RESULT_FILE).write_text(json.dumps({"declared_arrival": True,
                                                                "termination": "declared_arrival"}))
    assert command_contract.check_arrival_event(tmp_path / "records")["data"]["evidence"] == TEXTS[0]


def test_the_scorer_s_and_the_probes_readers(tmp_path):
    from mapnav_eval.probes.replay import read_answers
    from mapnav_eval.score import episode
    from mapnav_eval.score.events import read_stream
    from mapnav_eval.spawn_precheck import read_episodes
    assert read_stream(write(tmp_path / "events.jsonl", rows())) == {"format": None, "rows": rows()}
    assert read_answers(write(tmp_path / "answers.jsonl", rows(question_id="q"))) == rows(question_id="q")
    trajectory = [{"t": float(i), "x": 0.0, "y": 0.0, "yaw_deg": 0.0, **r} for i, r in enumerate(rows())]
    write(tmp_path / "trace" / "trajectory.jsonl", trajectory)
    array, _ = episode.load_trajectory(tmp_path / "trace", {})
    assert len(array) == len(TEXTS)
    starts = [{"episode_id": f"e{r['i']}", "start": {"x": 1.0, "y": 2.0, "yaw_deg": 0.0}, **r} for r in rows()]
    assert [e["episode_id"] for e in read_episodes(write(tmp_path / "episodes.jsonl", starts))] == \
        [f"e{i}" for i in range(len(TEXTS))]


def test_a_results_file_s_duplicate_check_reads_every_row(tmp_path, monkeypatch):
    from mapnav_eval.score import episode
    results = write(tmp_path / "results.jsonl", [{"ids": {"run_id": f"r{i}"}, "text": t} for i, t in enumerate(TEXTS)])
    monkeypatch.setattr(episode, "validate", lambda rec: [])           # the check under test is the duplicate's
    with pytest.raises(ValueError, match=f"run_id r{len(TEXTS) - 1} is already in"):
        episode.append_result({"ids": {"run_id": f"r{len(TEXTS) - 1}"}}, results, {})


def test_the_carla_starts_reader(tmp_path):
    from mapnav_eval.scenes.base import SceneEnv
    from mapnav_eval.scenes.carla import starts
    rows_ = [{"start": {"x": float(i), "y": 0.0, "yaw_deg": 0.0}, **r} for i, r in enumerate(rows())]
    write(tmp_path / "data" / "truth" / "area_C" / "episodes" / "dev" / "episodes.jsonl", rows_)  # a stand-in repository
    assert [s[0] for s in starts("area_C", SceneEnv(repo=tmp_path), k=99)] == [float(i) for i in range(len(TEXTS))]


def _answering(tmp_path, name: str, answer: dict, status: int = 0, stream: str = "stdout") -> str:
    """A stand-in interpreter: prints ``answer`` as one JSON line (with a line before it) and exits ``status``."""
    script = tmp_path / name
    line = json.dumps(answer, ensure_ascii=False)
    script.write_text(f"#!{sys.executable}\nimport sys\nprint('noise', file=sys.{stream})\n"
                      f"sys.{stream}.write({line!r} + '\\n')\nsys.exit({status})\n", encoding="utf-8")
    script.chmod(script.stat().st_mode | stat.S_IEXEC)
    return str(script)


@pytest.mark.parametrize("source", ["grscenes", "isaac_envs", "vcplus", "navverse"])
def test_the_scene_makers_last_json_line(tmp_path, source):
    import importlib
    from mapnav_eval.scenes.base import SceneEnv
    module = importlib.import_module(f"mapnav_eval.scenes.{source}")
    answer = {"ok": True, "problems": [], "text": TEXTS[-2]}
    py = _answering(tmp_path, "py", answer)
    field = {"grscenes": "grscenes_usd_python", "isaac_envs": "isaac_envs_usd_python",
             "vcplus": "vcplus_usd_python", "navverse": "usd_python"}[source]
    env = SceneEnv(store=tmp_path / "store", **{field: py})
    module.scene_dir(env, "s").mkdir(parents=True)
    got = module.verify(env, "s") if source == "navverse" else module._maker(env, "s", "verify")
    assert got == answer


def test_the_runner_s_record_readers(tmp_path, monkeypatch):
    from mapnav_runner import areas, conformance, experiment, run_records, supervise, truth
    from mapnav_eval.provenance import file_sha256
    path = write(tmp_path / "rows.jsonl", rows())
    assert run_records.read_jsonl(path) == rows()
    watcher = supervise.EventWatcher(path)
    assert watcher.poll() == rows() and watcher.count == len(TEXTS)
    ended = rows(kind="model_call", phase="end", data={"usage": {"cost_usd": 0.0}})
    assert conformance.paid_calls(write(tmp_path / "events.jsonl", ended)) == []
    result_rows = rows(schema=experiment.RESULT_SCHEMA, experiment_sha256="e", key="k", row="r", status="done",
                       run_dir="d")
    assert experiment.read_results(write(tmp_path / "results.jsonl", result_rows)) == result_rows
    episodes = write(tmp_path / "area" / areas.episodes_rel("dev"), rows())
    manifest = {"split": "dev", "episodes": {"sha256": file_sha256(episodes)}}
    assert areas._pinned_rows("Z", manifest, tmp_path / "area", []) == rows()
    monkeypatch.setattr(areas, "read_manifest", lambda area: manifest)
    monkeypatch.setattr(areas, "prepared_root", lambda area, machine: tmp_path / "area")
    monkeypatch.setattr(areas, "checked_file", lambda root, rel, manifest_: root / rel)
    assert areas.read_rows("Z") == rows()
    monkeypatch.setattr(truth, "files", lambda area, split: {"episodes": path})          # a stand-in area's file
    assert truth.read_episodes("Z") == rows()


def test_the_runner_s_process_answers(tmp_path):
    from mapnav_agent.protocol import EXIT_REFUSED
    from mapnav_runner import designs, spawn
    names = [f"name{TEXTS[0]}one", "name_two"]
    python = _answering(tmp_path, "probe-python", {"importable": names})
    assert spawn.probe_interpreter(python, {"PATH": "/usr/bin:/bin"}, names)["importable"] == names
    package = tmp_path / "pkg"
    package.mkdir()
    (package / "__main__.py").write_text(
        f"import json, sys\nsys.stderr.write(json.dumps({{'message': {TEXTS[-2]!r}}}, ensure_ascii=False) + '\\n')\n"
        f"sys.exit({EXIT_REFUSED})\n", encoding="utf-8")
    with pytest.raises(ValueError) as refused:
        designs._ask.__wrapped__("pkg", str(tmp_path), (str(tmp_path),), ("describe",), "the stand-in")
    assert str(refused.value) == f"the stand-in: {TEXTS[-2]}"


def test_the_seat_s_readers_of_the_client_s_session_file(tmp_path, monkeypatch):
    from mip_nav import client_text, env
    session = [{"type": "assistant", "message": {"id": f"m{i}", "content": t, "usage": {
        "input_tokens": 1, "output_tokens": 1, "cache_read_input_tokens": 0, "cache_creation_input_tokens": 0}}}
        for i, t in enumerate(TEXTS)]
    path = write(tmp_path / "session.jsonl", session)
    assert client_text.session_rows(path) == (session, 0)
    monkeypatch.setattr(client_text, "session_file", lambda session_id: path)
    usage = env.SessionUsage()
    totals = usage.totals("s")
    assert totals is not None and len(usage._messages) == len(TEXTS)
