"""The method side's boundary (MAINTAINING.md §2), checked statically over every module of method code (each harness's
`src/`: ours, the baselines and the reference bounds; the agent core `framework/agent/src/mapnav_agent`, the toolkit and the
method plug-ins this repository ships, `framework/plugins/`): its imports and its string constants.

- mapnav_eval only through its client API (`mapnav_eval.layers.CLIENT_API`: `sim.client`, `sim.api`, `hashing`, `root`
  and the plug-in mechanism `extensions`). The toolkit's test support (`mapnav_toolkit.testing`, which no src module
  imports) also builds mapnav_eval's camera types (`sim.camera`, `sim.params`, `sim.rig`).
- Never the runner or the evaluation-side warp (`mapnav_eval.score.warp_model`, an evaluator module; until 2026-11-05
  `framework/eval/warp.py`, and in the old layout the package `eval`).
- No other harness's package: no harness imports another, and neither the agent core, the toolkit nor a plug-in
  imports a harness.
- No path into `data/truth/` (any string naming `truth`, so the old spelling `truth/` too) and no private truth file
  (`*_PRIVATE*`).
- No path to an area's parses (`data/areas/` or the old `areas/`, `prior/topology.json`) outside the test support: every method parses the raw
  map itself (owner decision R10, 2026-10-21), through the toolkit's parse step and its cache
  (`mapnav_toolkit.map_parse`).
- One JPEG encoder (MAINTAINING.md rule 7.22): no module but the agent core's `mapnav_agent.pictures` encodes a JPEG
  (a Pillow `save` naming JPEG, a .jpg file or a quality) and no caller of that one encoder passes a quality of its
  own, so every camera picture a model is sent is the framework's one encoding,
  which the runner's picture check reproduces.
- One mark drawer (rule 7.22, owner decision O55): no module but `mapnav_agent.pictures` calls `mark_view`, so every
  mark is drawn through `marked_jpeg`, which keeps its words beside the JPEG for the leak scan and the picture check.
"""
import ast
from pathlib import Path

import pytest

from mapnav_eval.layers import CLIENT_API

ROOT = Path(__file__).resolve().parents[1]
# the harnesses: ours, the baselines and the reference bounds
GROUPS = (ROOT / "harnesses" / "ours", ROOT / "harnesses" / "baselines", ROOT / "harnesses" / "reference")
DESIGN_FOLDERS = sorted(p for group in GROUPS if group.is_dir() for p in group.iterdir() if (p / "src").is_dir())
PACKAGES = {p.name: p for folder in DESIGN_FOLDERS for p in sorted(folder.glob("src/*"))
            if (p / "__init__.py").is_file()}
TOOLKIT = ROOT / "framework" / "toolkit" / "src" / "mapnav_toolkit"
AGENT = ROOT / "framework" / "agent" / "src" / "mapnav_agent"
PLUGINS = ROOT / "framework" / "plugins"                       # its modules; its tests/ are not method code
# the eval client's API (mapnav_eval.layers.CLIENT_API) and, for the test support, the camera types it builds; what the
# client loads is checked in framework/eval/tests/test_eval_client.py
TEST_SUPPORT_API = CLIENT_API + ("mapnav_eval.sim.camera", "mapnav_eval.sim.params", "mapnav_eval.sim.rig")
TEST_SUPPORT = (TOOLKIT / "testing", AGENT / "testing")
EVAL_SIDE = {"mapnav_runner", "eval", "warp"}          # "eval": the warp's package in the old layout (eval/warp.py)


def _modules():
    for package in [*PACKAGES.values(), AGENT, TOOLKIT]:
        yield from sorted(package.rglob("*.py"))
    yield from sorted(PLUGINS.glob("*.py"))


def _imported(tree):
    """(line, dotted name) of every absolute import; `from a import b` gives `a.b`. (Relative imports stay inside the
    module's own package, so only absolute ones can cross the boundary; the eval client's own scan,
    `framework/eval/tests/test_eval_client.py`, resolves relative imports because the client's modules use them.)"""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                yield node.lineno, alias.name
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            for alias in node.names:
                yield node.lineno, f"{node.module}.{alias.name}"


def _within(name: str, prefixes) -> bool:
    return any(name == p or name.startswith(p + ".") for p in prefixes)


def _problems(path: Path) -> list:
    rel = path.relative_to(ROOT)
    own = (path.relative_to(TOOLKIT.parent).parts[0] if TOOLKIT in path.parents
           else "mapnav_agent" if AGENT in path.parents
           else None if path.parent == PLUGINS else rel.parts[4])          # harnesses/<group>/<d>/src/<package>/
    support = any(path == s or s in path.parents for s in TEST_SUPPORT)
    harness_api = TEST_SUPPORT_API if support else CLIENT_API
    tree = ast.parse(path.read_text(encoding="utf-8"))
    out = []
    for line, name in _imported(tree):
        top = name.split(".")[0]
        if top == "mapnav_eval" and not _within(name, harness_api):
            out.append(f"{rel}:{line} imports {name}: method code reaches the harness only through its client API")
        if top in EVAL_SIDE:
            out.append(f"{rel}:{line} imports {name}: an evaluation-side module")
        if top in PACKAGES and top != own:
            out.append(f"{rel}:{line} imports {name}: another design's package (no design imports another)")
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            text = node.value
            if text == "truth" or "truth/" in text or "/truth" in text or "_PRIVATE" in text:
                out.append(f"{rel}:{node.lineno} names {text[:60]!r}: a path into truth")
            if not support and ("areas/" in text or "prior/topology" in text):
                out.append(f"{rel}:{node.lineno} names {text[:60]!r}: a path to an area's parse (a method parses "
                           "the map itself: mapnav_toolkit.map_parse)")
    return out


def test_the_scan_covers_every_design_the_toolkit_and_the_plugins():
    """Every harness folder's package is scanned (a harness is harnesses/ours/<name>/src/<name>/,
    harnesses/baselines/<name>/src/<name>/ or harnesses/reference/<name>/src/<name>/), the toolkit and every plug-in
    module."""
    assert DESIGN_FOLDERS and set(PACKAGES) == {p.name for p in DESIGN_FOLDERS} and TOOLKIT.is_dir()
    assert {"oracle_route", "random_walk", "mapgpt"} <= set(PACKAGES)
    assert PACKAGES["oracle_route"] / "trip.py" in set(_modules())
    assert {PACKAGES["mapgpt"] / name for name in ("trip.py", "candidates.py", "cli.py")} <= set(_modules())
    assert AGENT / "command.py" in set(_modules()) and "mapnav_agent" not in PACKAGES
    assert all(PACKAGES[p.name] == p / "src" / p.name for p in DESIGN_FOLDERS)
    assert EVAL_SIDE >= {"mapnav_runner", "eval", "warp"}
    assert PLUGINS / "mapnav_yolo_world.py" in set(_modules())


@pytest.mark.parametrize("path", list(_modules()), ids=lambda p: str(p.relative_to(ROOT)))
def test_method_code_stays_on_the_method_side(path):
    assert _problems(path) == []


@pytest.mark.parametrize("source, words", [
    ("from mapnav_eval.score import score_episode\n", "client API"),
    ("from mapnav_eval.sim import server\n", "client API"),
    ("import mapnav_runner.episode\n", "evaluation-side"),
    ("from mapgpt import trip\n", "another design's package"),
    ("import random_walk.trip\n", "another design's package"),
    ("PATH = 'truth/area_C/episodes'\n", "a path into truth"),                     # the old layout's spelling
    ("PATH = 'data/truth/area_C/episodes'\n", "a path into truth"),                # since 2026-10-22
    ("PATH = REPO / 'data' / 'truth' / 'area_C'\n", "a path into truth"),
    ("NAME = 'goal_PRIVATE.json'\n", "a path into truth"),
    ("PARSE = 'areas/area_C/L2/prior/topology.json'\n", "a path to an area's parse"),
    ("PARSE = 'data/areas/area_C/L2/prior/topology.json'\n", "a path to an area's parse"),
    ("PARSE = Path(root) / 'prior/topology.json'\n", "a path to an area's parse"),
])
def test_the_scan_catches_each_crossing(tmp_path, monkeypatch, source, words):
    fake = PACKAGES["mip_nav"] / "_boundary_probe.py"                     # never written: read through a patch
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: source if self == fake else _read(self, *a, **k))
    problems = _problems(fake)
    assert len(problems) == 1 and words in problems[0], problems


@pytest.mark.parametrize("harness", ["oracle_route", "mip_nav"])
@pytest.mark.parametrize("source, words", [
    ("from mapnav_eval.score import EvalChannel\n", "client API"),             # the eval side's truth channel
    ("from mapnav_eval.sim.oracle import OracleChannel\n", "client API"),      # the channel itself, not its relay
    ("from mapnav_runner import oracle_rows\n", "evaluation-side"),
    ("PATH = 'truth/area_C/episodes/dev/episodes.jsonl'\n", "a path into truth"),
    ("import random_walk.trip\n", "another design's package"),
])
def test_the_scan_catches_a_reference_bound_reading_truth_outside_its_channel(monkeypatch, harness, source, words):
    """A labelled oracle row, the oracle bound's or mip_nav's, reaches truth only through the relay's client
    (mapnav_eval.sim.client.OracleClient)."""
    fake = PACKAGES[harness] / "_boundary_probe.py"                       # never written: read through a patch
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: source if self == fake else _read(self, *a, **k))
    problems = _problems(fake)
    assert len(problems) == 1 and words in problems[0], problems


@pytest.mark.parametrize("harness", ["mip_nav"])
def test_the_oracle_client_is_the_one_thing_of_the_evaluation_side_a_harness_with_an_oracle_level_imports(harness):
    """The oracle row's channel opens in its command alone, and the harness's other modules (mip_nav's: MIP's tree too) read no truth."""
    found = {path.relative_to(PACKAGES[harness]).as_posix(): [name for _, name in _imported(ast.parse(path.read_text(encoding="utf-8")))
                                                              if name.split(".")[0] == "mapnav_eval"]
             for path in PACKAGES[harness].rglob("*.py")}
    found = {name: [i for i in imported if not i.startswith("mapnav_eval.root.")]     # package data, no truth
             for name, imported in found.items()}
    assert {name: imported for name, imported in found.items() if imported} == {
        "cli.py": ["mapnav_eval.sim.client.OracleClient"]}


@pytest.mark.parametrize("source, words", [
    ("PATH = 'truth/area_C/episodes/dev/episodes.jsonl'\n", "a path into truth"),
    ("NODES = 'area_C_nodes_PRIVATE.json'\n", "a path into truth"),
    ("GRAPH = 'data/areas/area_C/L2/prior/topology.json'\n", "a path to an area's parse"),
    ("from mapnav_eval.sim.oracle import OracleChannel\n", "client API"),
    ("from mapnav_runner import truth\n", "evaluation-side"),
    ("import mip_nav.env\n", "another design's package"),
])
def test_the_scan_catches_a_baseline_reading_truth_or_the_evaluation_side(monkeypatch, source, words):
    """A baseline (harnesses/baselines/<name>) is method code like ours: no truth, no area parse, no evaluation side,
    no other harness (harnesses/baselines/PROTOCOL.md section 1)."""
    fake = PACKAGES["mapgpt"] / "_boundary_probe.py"                      # never written: read through a patch
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: source if self == fake else _read(self, *a, **k))
    problems = _problems(fake)
    assert len(problems) == 1 and words in problems[0], problems


@pytest.mark.parametrize("source, words", [
    ("import mip_nav.env\n", "another design's package"),
    ("from mapnav_eval.score import score_episode\n", "client API"),
    ("import mapnav_runner\n", "evaluation-side"),
    ("PATH = 'truth/area_C/episodes'\n", "a path into truth"),
])
def test_the_scan_catches_a_plugin_crossing(monkeypatch, source, words):
    fake = PLUGINS / "_boundary_probe.py"                                 # never written: read through a patch
    monkeypatch.setattr(Path, "read_text", lambda self, *a, **k: source if self == fake else _read(self, *a, **k))
    problems = _problems(fake)
    assert len(problems) == 1 and words in problems[0], problems


PICTURES = AGENT / "pictures.py"                 # the one JPEG encoder (mapnav_agent.pictures.jpeg_bytes)


# the one encoder's functions and how many positional arguments each takes before its quality
ONE_ENCODER = {"jpeg_bytes": 1, "to_jpeg": 2, "marked_jpeg": 3}


def _jpeg_encodings(tree) -> list:
    """Lines in `tree` that encode a JPEG of their own: a Pillow `.save(...)` call with a "JPEG" (any case) argument, a
    constant file name ending .jpg / .jpeg (Pillow picks the format from it) or a `quality` keyword; or a call of the
    one encoder (`jpeg_bytes`, `to_jpeg`) that passes a quality of its own (positional or keyword)."""
    lines = []
    for node in ast.walk(tree):
        if not isinstance(node, ast.Call):
            continue
        name = (node.func.attr if isinstance(node.func, ast.Attribute)
                else node.func.id if isinstance(node.func, ast.Name) else None)
        if name in ONE_ENCODER:
            if len(node.args) > ONE_ENCODER[name] or any(k.arg == "quality" for k in node.keywords):
                lines.append(node.lineno)
            continue
        if not (isinstance(node.func, ast.Attribute) and name == "save"):
            continue
        values = [*node.args, *(k.value for k in node.keywords)]
        strings = [v.value for v in values if isinstance(v, ast.Constant) and isinstance(v.value, str)]
        if (any(v.upper() in ("JPEG", "JPG") or v.lower().endswith((".jpg", ".jpeg")) for v in strings)
                or any(k.arg == "quality" for k in node.keywords)):
            lines.append(node.lineno)
    return lines


def test_only_the_agent_core_s_pictures_module_encodes_a_jpeg():
    """Rule 7.22: every harness (ours, baselines, reference bounds), the agent core, the toolkit and the plug-ins encode
    a camera picture only through `mapnav_agent.pictures.jpeg_bytes` (hm_rd's own encoder at quality 90 made all its
    pictures unverifiable in the paid smoke of 2026-10-22); the pictures module itself is the one encoder."""
    found = {str(path.relative_to(ROOT)): lines for path in _modules() if path != PICTURES
             for lines in [_jpeg_encodings(ast.parse(path.read_text(encoding="utf-8")))] if lines}
    assert found == {}, f"a JPEG encoder outside mapnav_agent.pictures: {found}"
    assert _jpeg_encodings(ast.parse(PICTURES.read_text(encoding="utf-8")))       # the scan sees the real one


@pytest.mark.parametrize("source", [
    'image.convert("RGB").save(out, "JPEG", quality=90, progressive=False)\n',
    'image.save(out, format="jpeg")\n',
    'image.save(path, quality=85)\n',
    'image.save("view.JPG")\n',
    'atomic_bytes(path, jpeg_bytes(data, 90))\n',
    'pictures.to_jpeg(png, out, quality=90)\n',
    'to_jpeg(png, out, 90)\n',
    'marked_jpeg(png, "look 1: ahead", out, 90)\n',
])
def test_the_jpeg_scan_catches_a_copy_of_the_encoder(source):
    assert _jpeg_encodings(ast.parse(source)) == [1]
    assert _jpeg_encodings(ast.parse('image.save(out, "PNG")\n')) == []
    assert _jpeg_encodings(ast.parse('jpeg_bytes(data)\nto_jpeg(png, out)\nimage.save("map.png")\n')) == []


def _mark_draws(tree) -> list:
    """Lines in `tree` that draw a mark of their own: a call of `mark_view` (the one home of drawing one is
    `marked_jpeg`, which writes the mark's words beside the JPEG)."""
    return [node.lineno for node in ast.walk(tree) if isinstance(node, ast.Call)
            and (node.func.attr if isinstance(node.func, ast.Attribute)
                 else node.func.id if isinstance(node.func, ast.Name) else None) == "mark_view"]


def test_only_the_pictures_module_draws_a_mark():
    """Rule 7.22 (owner decision O55): a camera picture's mark is drawn only through `mapnav_agent.pictures.marked_jpeg`,
    which keeps the mark's words beside the JPEG (`mark_file`); a mark drawn anywhere else would send words the leak
    scan never reads, on a picture the picture check lists as unverified as any other."""
    found = {str(path.relative_to(ROOT)): lines for path in _modules() if path != PICTURES
             for lines in [_mark_draws(ast.parse(path.read_text(encoding="utf-8")))] if lines}
    assert found == {}, f"a mark drawn outside mapnav_agent.pictures: {found}"
    assert _mark_draws(ast.parse(PICTURES.read_text(encoding="utf-8")))          # the scan sees the real one
    assert _mark_draws(ast.parse("atomic_bytes(out, jpeg_bytes(pictures.mark_view(png, words)))\n")) == [1]
    assert _mark_draws(ast.parse('marked_jpeg(png, "look 1: ahead", out)\n')) == []


_read = Path.read_text
