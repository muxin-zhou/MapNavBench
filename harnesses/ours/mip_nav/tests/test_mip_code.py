"""MIP's code stays MIP's (mip_code/UPSTREAM.md): every upstream file byte for byte as pinned, new files only where MIP's layout puts an extension,
and nothing written under it by a run. And mip_nav stands alone: it imports no other harness."""
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess

import pytest

ROOT = Path(__file__).resolve().parent.parent
PACKAGE = ROOT / "src" / "mip_nav"
CODE = PACKAGE / "mip_code"
# Where MIP's own layout puts a new tool family, a prompts group and its fragments, and an experiment; and the upstream note.
OURS = ("mip/tools/map2world/", "mip/harnesses/codex_closed.py", "mip/prompts/map2world_", "mip/prompts/fragments/map2world.yaml", "mip/prompts/fragments/map2world_card.yaml",
        "mip/configs/experiments/map2world_", "UPSTREAM.md")
OTHER_HARNESSES = ("our_mip", "hm4", "hm_rd", "hm_lg", "mapgpt", "random_walk", "oracle_route")


def _pinned() -> dict:
    rows = (line.split("  ", 1) for line in (ROOT / "mip_code.sha256").read_text().splitlines())
    return {name: digest for digest, name in rows}


def _files() -> list:
    return [p.relative_to(CODE).as_posix() for p in CODE.rglob("*") if p.is_file() and "__pycache__" not in p.parts]


def test_every_upstream_file_is_as_pinned():
    pinned = _pinned()
    assert len(pinned) == 66        # 132 at the pin, less what the map2world path never imports (UPSTREAM.md, Left out)
    changed = [name for name, digest in pinned.items()
               if not (CODE / name).is_file() or hashlib.sha256((CODE / name).read_bytes()).hexdigest() != digest]
    assert changed == []


def test_new_files_are_only_where_mips_layout_puts_them():
    pinned = _pinned()
    assert [name for name in _files() if name not in pinned and not name.startswith(OURS)] == []


def test_git_keeps_all_of_it():
    """The repository ignores any folder named experiments/, and MIP keeps its experiment files in one: a commit that left them out would run
    nowhere but here."""
    done = subprocess.run(["git", "check-ignore", "--no-index", "--stdin"], input="\n".join(_files()), capture_output=True, text=True, cwd=CODE)
    if done.returncode > 1:
        pytest.skip("not a git checkout")
    assert done.stdout.split() == []


def test_what_a_run_writes_under_mip_goes_out_of_the_tree_so_the_hashes_hold():
    """MIP logs a scripted endpoint under its own outputs/, and this folder is the method's code and its prompt set: the link is not followed
    by the hash (``mapnav_eval.hashing.tree_sha256``)."""
    link = CODE / "outputs"
    assert link.is_symlink() and os.readlink(link) == "/tmp/mapnav_cli/mip_outputs"


def test_it_imports_no_other_harness():
    sources = [*PACKAGE.glob("*.py"), *(CODE / "mip" / "tools" / "map2world").glob("*.py")]
    assert len(sources) >= 8
    for path in sources:
        text = path.read_text()
        for name in OTHER_HARNESSES:
            assert not re.search(rf"^\s*(from|import) {name}\b", text, re.M), (path.name, name)


def test_its_tools_reach_the_world_only_through_the_env_s_verbs():
    """No tool module imports the framework or touches the simulator: an action primitive goes through the env to the point controller."""
    for path in (CODE / "mip" / "tools" / "map2world").glob("*.py"):
        text = path.read_text()
        assert "mapnav" not in re.sub(r'""".*?"""', "", text, flags=re.S), path.name


def test_the_closed_codex_seat_records_its_own_tool_surface():
    """Our closed Codex seat turns code mode off (codex_closing, DIRECT), so its record states the direct MCP calls it offers, not the code-mode
    label of MIP's seat it is built on (fw-1). A record change only: nothing the model reads moves."""
    from standin import needs_mip
    python = needs_mip()                          # fails, never skips, without MIP's interpreter
    script = ("import json; from mip.harnesses.codex_closed import ClosedCodexAdapter, TOOL_SURFACE; from mip.harnesses.codex_cli import CodexCliAdapter\n"
              "seat = ClosedCodexAdapter(closing=[])\n"
              "print(json.dumps([seat.inherent['tool_surface'], seat.harness.tool_surface, TOOL_SURFACE, CodexCliAdapter().inherent['tool_surface']]))")
    env = {**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([python, "-c", script], cwd=CODE, capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    recorded, held, ours, mips = json.loads(done.stdout.splitlines()[-1])
    assert recorded == held == ours and "called directly" in ours and "code mode" in mips and "JS exec tool" in mips
    assert "code mode: MCP tools deferred" not in ours


# The map2world path's entry points into MIP's copy: what MIP's runner, its bridge, its env server, its scripted endpoints, the seats (with
# the mini seat's script and its modules, imported by bare name), the callbacks, the UI and our tool family start from. The modules the
# configs name (Hydra _target_, the ToolSet's tool refs) are read from the configs themselves (_config_entries).
ENTRIES = ("runner", "mip.core.bridge", "mip.core.envserver", "mip.core.api.fake_wire", "mip.core.api.anthropic_wire", "mip.core.api.openai_wire",
           "mip.core.api.vllm", "mip.core.toolset", "mip.core.callbacks.cost", "mip.core.callbacks.jsonl", "mip.core.callbacks.raw",
           "mip.core.callbacks.stats", "mip.harnesses.claude_sdk", "mip.harnesses.codex_cli", "mip.harnesses.codex_closed",
           "mip.harnesses.mini_swe", "mip.harnesses.fake", "mip.harnesses.mini.main", "mip.tools.map2world.observe", "mip.tools.map2world.step",
           "mip.tools.map2world.map", "mip.tools.map2world.odometry", "mip.tools.map2world.ask_where", "mip.tools.map2world.recorder", "mip.tools.map2world.tokens", "mip.tools.map2world.example_outside_tool",
           "mip.tools.map2world.localizers.vo_dead_reckoning", "mip.tools.map2world.localizers.map_visual_localizer", "ui.server")
LEFT_OUT = ("mip/tools/slam/", "mip/tools/waypoint/", "mip/tools/nav/", "mip/envs/", "mip/core/config_hint.py", "mip/configs/experiments/std_mip_")


def _config_entries() -> set:
    """Every module MIP's configs name: each ``_target_``'s module (the dotted path less its last name) and each ToolSet ``use`` ref as
    ``mip.tools.<ref>``, from every YAML under mip/configs (the map2world cells and the seats they compose); ours outside the copy left out."""
    import yaml
    found = set()

    def walk(node):
        if isinstance(node, dict):
            target = node.get("_target_")
            if isinstance(target, str):
                found.add(target.rsplit(".", 1)[0])
            for ref in node.get("use") or () if isinstance(node.get("use"), list) else ():
                found.add(f"mip.tools.{ref}")
            for value in node.values():
                walk(value)
        elif isinstance(node, list):
            for value in node:
                walk(value)

    for path in sorted((CODE / "mip" / "configs").rglob("*.yaml")):
        walk(yaml.safe_load(path.read_text()))
    return {m for m in found if m.split(".")[0] in ("mip", "runner", "ui")}


def test_every_module_a_config_names_is_kept():
    """A cell or seat whose _target_ or tool ref points into a module left out of the copy fails here, not at run time."""
    named = _config_entries()
    assert {"mip.tools.map2world.observe", "mip.tools.map2world.step", "mip.core.toolset", "mip.harnesses.codex_cli"} <= named
    assert sorted(m for m in named if _file_of(m) is None) == []


def _file_of(module):
    base = CODE.joinpath(*module.split("."))
    return next((p for p in (base.with_suffix(".py"), base / "__init__.py") if p.is_file()), None)


def _imports(path):
    import ast
    parts = path.relative_to(CODE).with_suffix("").parts
    package = ".".join(parts if parts[-1] == "__init__" else parts[:-1]).removesuffix(".__init__")
    for node in ast.walk(ast.parse(path.read_text())):
        if isinstance(node, ast.Import):
            yield from (alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            base = node.module or ""
            if node.level:
                up = package.split(".")[: len(package.split(".")) - (node.level - 1)]
                base = ".".join([*up, *([base] if base else [])])
            yield base
            yield from (f"{base}.{alias.name}" for alias in node.names)
            if not node.level and (path.parent / f"{base}.py").is_file():      # a script's own folder, by bare name (mini/main.py)
                yield f"{package}.{base}"


def test_every_kept_module_is_on_the_map2world_path_and_none_left_out_is_imported():
    """The copy keeps what the map2world path imports and nothing else (fw-12): an import trace from its entry points through every import
    statement of the copy (those inside functions too) reaches every kept module, and none of them imports what was left out."""
    seen, todo = set(), [*ENTRIES, *sorted(_config_entries())]
    while todo:
        name = todo.pop()
        path = _file_of(name)
        if path is None or path in seen:
            continue
        seen.add(path)
        todo += [".".join(name.split(".")[:i]) for i in range(1, name.count(".") + 1)]      # its packages' __init__ run first
        todo += [m for m in _imports(path) if m.split(".")[0] in ("mip", "runner", "ui")]
    kept = {p for p in CODE.rglob("*.py") if "__pycache__" not in p.parts}
    assert sorted(p.relative_to(CODE).as_posix() for p in kept - seen) == []
    assert [name for name in _pinned() if name.startswith(LEFT_OUT)] == []
    left = {m for p in seen for m in _imports(p) if m.startswith(("mip.tools.slam", "mip.tools.waypoint", "mip.tools.nav", "mip.envs"))}
    assert left == set()


#: The normalisation before the two schemas are compared: keys that label or describe a schema rather than bound its arguments
#: (the registry's ``$schema``, its ``x-effect`` tag, its ``description`` of the whole tool, which MIP gives the model as the tool's own
#: description; ``title`` at any depth, the registry's tool name and pydantic's labels such as "Target"); the registry's ``tool``
#: property and its ``required`` entry (the envelope's tool name, which an MCP call carries as the tool it calls); ``required`` sorted.
SCHEMA_LABELS = ("$schema", "x-effect", "description")
#: Every difference between the schema MIP's FastMCP offers (its hand-written signatures) and the registry's, after the
#: normalisation: (tool, path, the registry's value, MIP's value (None where that side has no such key), the reason). A
#: difference not listed fails the test, and so does a listed one that no longer exists.
SCHEMA_DIFFERENCES = [
    ("observe", "properties/target/enum", ["world", "map"], None,
        "MIP's signature types target as a plain string, since an attached outside tool adds targets (inside.targets); observe answers "
        "any other target with a refusal that names the targets there are (observe.answer)"),
    ("observe", "properties/target/description", '"world" or "map"', None,
        "MIP's hand-written signature carries no argument description, so these words are not in the schema MIP offers; what the "
        "model reads about observe is the tool's description (observe.DESCRIPTION's slots, filled by mip_nav.trip.prompt_overrides)"),
    ("step", "properties/actions/minItems", 1, None,
        "the registry bounds actions with minItems 1; MIP's signature does not; the bound is enforced by the env's check "
        "(step calls check before anything runs)"),
    ("step", "properties/actions/items/oneOf", "<the registry's three action shapes>", None,
        "the registry names the three action shapes and their bounds (walk > 0, 0 < |turn| <= 180, declare_arrival not blank); MIP's "
        "signature takes any object; the shapes and bounds are enforced by the env's check, and an outside tool adds action kinds "
        "(inside.kinds)"),
    ("step", "properties/actions/items/additionalProperties", None, True,
        "pydantic writes dict[str, Any] as an object with additionalProperties true; the registry's oneOf says the same per shape"),
    ("step", "properties/actions/description", "<the registry's words on actions>", None,
        "MIP's hand-written signature carries no argument description, so these words are not in the schema MIP offers; what the "
        "model reads about step is the tool's description (step.DESCRIPTION's slots, filled by mip_nav.trip.prompt_overrides)"),
    # the owned map's tool (P31, offered only in a graph run): MIP's signature types both arguments loosely (Any), so that FastMCP
    # validates no shape of them in pydantic's words; it still parses a text argument as JSON, and a call that is not plain JSON
    # (NaN, a text UTF-8 cannot hold) is caught by map.py before called and refused in the env's words (mip_nav.env.Map2WorldEnv.map_call)
    ("map", "properties/do/anyOf", [{"type": "array", "items": {"type": "object"}}, {"type": "null"}], None,
        "MIP's signature takes any value for do; a do that is not a list, or longer than the env's bound, is refused by the env in its "
        "own words (mapnav_agent.tools.MAP_CALL_REFUSAL), and each statement is the core's to judge"),
    ("map", "properties/do/description", "<the registry's words on do>", None,
        "MIP's hand-written signature carries no argument description; what the model reads about map is the tool's description "
        "(mapnav_agent.tools.MAP_DESCRIPTION, given by mip_nav.trip.map_tool_overrides)"),
    ("map", "properties/do/default", None, None,
        "MIP's signature defaults do to None (left out); the registry's argument is not required and states no default in its schema"),
    ("map", "properties/ask/type", ["object", "null"], None,
        "MIP's signature takes any value for ask; one that is no question is refused by the core in its own words (ARGS)"),
    ("map", "properties/ask/description", '{"here": true} or {"way_to": "<node or place>"}', None,
        "as do's description: the model reads the tool's description"),
    ("map", "properties/ask/default", None, None, "as do's default: ask left out is None"),
    ("map", "required", [], None, "neither argument is required; pydantic writes no required list when none is"),
    # the odometry tool (W6, offered only under odometry=tool): it takes no argument
    ("odometry", "required", [], None, "it takes no argument; pydantic writes no required list when none is"),
    # the ask_where tool (W6, offered only with ask_where 1 or more, in its row): likewise
    ("ask_where", "required", [], None, "it takes no argument; pydantic writes no required list when none is"),
]
#: For the two long registry values above, which the list names by a stand-in rather than in full: the registry's own value is
#: compared, so a change to it (a new shape, a new bound) fails here as any other difference does.
SCHEMA_STAND_INS = {
    "<the registry's three action shapes>": [
        {"type": "object", "properties": {"walk": {"type": "number", "exclusiveMinimum": 0}}, "required": ["walk"],
         "additionalProperties": False},
        {"type": "object", "properties": {"turn": {"type": "number", "minimum": -180, "maximum": 180, "not": {"const": 0}}},
         "required": ["turn"], "additionalProperties": False},
        {"type": "object", "properties": {"declare_arrival": {"type": "string", "pattern": "\\S"}}, "required": ["declare_arrival"],
         "additionalProperties": False}],
    "<the registry's words on actions>": '1 to the harness\'s max_actions actions in order, each {"walk": m} (0 < m <= the harness\'s '
                                         'longest walk), {"turn": d} (0 < |d| <= 180, clockwise) or {"declare_arrival": "<evidence>"}',
    "<the registry's words on do>": 'at most 16 statements in order, each one word and what it takes ({"at": {...}}, {"add": {...}}, '
                                    '{"move": {...}}, {"set": {...}}, {"judge": {...}}, {"retire": {...}} or {"rule": {...}})',
}


SCHEMA_NAME_MAPS = ("properties", "patternProperties", "$defs", "definitions")   # JSON Schema keys whose values map names


def _normalised(schema: dict, *, registry: bool) -> dict:
    """``SCHEMA_LABELS`` dropped at the top, the ``title`` keyword of every schema node at any depth (a label, not a rule;
    an argument named ``title``, a key of a ``properties`` map, is kept), the registry's ``tool`` argument, ``required``
    sorted."""
    def strip(node, names=False):
        if isinstance(node, dict) and names:            # a map of names to schemas: every name kept
            return {k: strip(v) for k, v in node.items()}
        if isinstance(node, dict):
            return {k: strip(v, names=k in SCHEMA_NAME_MAPS) for k, v in node.items() if k != "title"}
        if isinstance(node, list):
            return [strip(v) for v in node]
        return node
    out = strip({k: v for k, v in schema.items() if k not in SCHEMA_LABELS})
    if registry:
        out["properties"] = {k: v for k, v in out["properties"].items() if k != "tool"}
        out["required"] = [r for r in out["required"] if r != "tool"]
    if "required" in out:
        out["required"] = sorted(out["required"])
    return out


def _schema_differences(registry, offered, path=""):
    """(path, the registry's value, the offered value) at each place the two differ: dicts key by key, anything else (a list, a
    number, a string, a boolean) as a whole value, with its JSON type (so 1 and 1.0 and True differ)."""
    if isinstance(registry, dict) and isinstance(offered, dict):
        for key in sorted(set(registry) | set(offered)):
            where = f"{path}/{key}" if path else key
            if key not in offered:
                yield where, registry[key], None
            elif key not in registry:
                yield where, None, offered[key]
            else:
                yield from _schema_differences(registry[key], offered[key], where)
    elif json.dumps(registry, sort_keys=True) != json.dumps(offered, sort_keys=True):
        yield path, registry, offered


def _offered_schemas() -> dict:
    """The MCP input schemas MIP's FastMCP builds for observe, step, map, odometry and ask_where (what the model is offered; map only
    in a graph run, P31; odometry only under odometry=tool, ask_where only with ask_where 1 or more, W6), from MIP's interpreter."""
    from standin import needs_mip
    python = needs_mip()                          # fails, never skips, without MIP's interpreter
    script = """
import asyncio, json
from types import SimpleNamespace
from mcp.server.fastmcp import FastMCP
from mip.tools.map2world import ask_where, map as map_tool, observe, odometry, step
session = SimpleNamespace(options={"inside": {}}, notes={}, tool_calls=0, episode_over=False, call=lambda verb, **kw: {"seq": 1})
mcp = FastMCP("t")
observe.register(mcp, session, "d")
step.register(mcp, session, "d")
map_tool.register(mcp, session, "d")
odometry.register(mcp, session, "d")
ask_where.register(mcp, session, "d")
print(json.dumps({t.name: t.inputSchema for t in asyncio.run(mcp.list_tools())}))
"""
    env = {**{k: v for k, v in os.environ.items() if k not in ("PYTHONPATH", "PYTHONHOME")}, "PYTHONDONTWRITEBYTECODE": "1"}
    done = subprocess.run([python, "-c", script], cwd=CODE, capture_output=True, text=True, timeout=120, env=env)
    assert done.returncode == 0, done.stderr[-2000:]
    return json.loads(done.stdout.splitlines()[-1])


def _unlisted_and_stale(registry_schemas: dict, offered: dict):
    """The differences found that ``SCHEMA_DIFFERENCES`` does not list, and the listed ones not found."""
    def listed_value(value):
        return json.dumps(SCHEMA_STAND_INS.get(value, value) if isinstance(value, str) else value, sort_keys=True)
    def key(value):
        return json.dumps(value, sort_keys=True)
    listed = {(tool, path, listed_value(a), listed_value(b)) for tool, path, a, b, _reason in SCHEMA_DIFFERENCES}
    found = {(name, path, key(a), key(b)) for name in sorted(offered)
             for path, a, b in _schema_differences(_normalised(registry_schemas[name], registry=True),
                                                   _normalised(offered[name], registry=False))}
    return sorted(found - listed), sorted(listed - found)


def test_each_mcp_tool_takes_the_registry_tool_s_arguments():
    """The MCP schema MIP's FastMCP builds for observe and step (what the model is offered) is the registry tool's schema in full (fw-1),
    after ``_normalised``, but for the differences ``SCHEMA_DIFFERENCES`` lists with their reasons. Until the tool modules' schema is
    generated from the registry, this ties the two by hand-written signature: a new or changed argument, bound or enum on either side
    fails here, and so does a listed difference that has gone (so the list cannot rot)."""
    from mapnav_agent.tools import REGISTRY
    offered = _offered_schemas()
    assert sorted(offered) == ["ask_where", "map", "observe", "odometry", "step"]
    registry = {name: REGISTRY[name].json_schema() for name in offered}
    unlisted, stale = _unlisted_and_stale(registry, offered)
    assert unlisted == [] and stale == [], (unlisted, stale)


def test_the_schema_comparison_sees_a_new_bound_a_changed_enum_and_a_gone_difference():
    """The instrument above, on the real schemas and then on each one changed by one rule: unchanged it finds nothing unlisted and nothing
    stale (control); a new bound on the registry's step (maxItems), a changed target enum, a listed difference that has gone (MIP's
    signature gains minItems 1) and a new argument named ``title`` (a name the normalisation keeps) each show as that one
    difference."""
    import copy
    from mapnav_agent.tools import REGISTRY
    offered = _offered_schemas()
    registry = {name: REGISTRY[name].json_schema() for name in offered}
    assert _unlisted_and_stale(registry, offered) == ([], [])
    bound = copy.deepcopy(registry)
    bound["step"]["properties"]["actions"]["maxItems"] = 8
    assert _unlisted_and_stale(bound, offered) == ([("step", "properties/actions/maxItems", "8", "null")], [])
    enum = copy.deepcopy(registry)
    enum["observe"]["properties"]["target"]["enum"] = ["world", "map", "plan"]
    unlisted, stale = _unlisted_and_stale(enum, offered)
    assert unlisted == [("observe", "properties/target/enum", '["world", "map", "plan"]', "null")]
    assert stale == [("observe", "properties/target/enum", '["world", "map"]', "null")]
    gone = copy.deepcopy(offered)
    gone["step"]["properties"]["actions"]["minItems"] = 1
    assert _unlisted_and_stale(registry, gone) == ([], [("step", "properties/actions/minItems", "1", "null")])
    named = copy.deepcopy(registry)
    named["observe"]["properties"]["title"] = {"type": "number", "minimum": 3}
    assert _unlisted_and_stale(named, offered) == ([("observe", "properties/title", '{"minimum": 3, "type": "number"}',
                                                     "null")], [])
