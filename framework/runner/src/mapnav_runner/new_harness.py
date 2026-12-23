"""``./mapnav new-harness NAME [--group baselines|reference|ours]``: write the minimal files of a working harness, so a
third party starts from one that already passes ``./mapnav conformance --harness NAME`` and runs through the runner,
and edits no framework pin to add it.

The template is ``harnesses/reference/random_walk`` itself (one copy: a change to it reaches every later scaffold, and
the runner's tests scaffold one and hold it to conformance). ``TEMPLATE_FILES`` are copied with the name replaced
(``random_walk`` -> NAME, ``RandomWalk`` -> its CamelCase, its folder -> ``harnesses/<group>/NAME``), each replacement
checked by count so a drifted template is refused, never copied half-renamed; the README, ``__init__.py`` and the
contract's summary are written new, and a baseline gets an UPSTREAM.md to fill (MAINTAINING.md rule 6.2). It also
writes the harness's generated config schema and its default config example (``configs/schemas/config/v1/``), which
``./mapnav config-schemas`` and the runner's config tests check for every harness found.

Left out: the command-contract cases every harness keeps are not copied either: the root suite tests/test_harness_conformance.py runs
them over every registered harness, the scaffold too.

The scaffold's trip is random_walk's seeded random walk, and its module texts say so until its author replaces them.
It has no model role, so its full runs are free; a harness with model roles adds them to its ``CONTRACT`` and stubs
their gateways in its hook (``tests/conformance.py``; ``mapnav_agent.testing.conformance_suite``).

A name is refused (one line, exit 2, nothing written) unless it is a lowercase Python identifier, unique across
harnesses/ours, harnesses/baselines and harnesses/reference (no folder of that name in any group), not a ``mapnav*``
package, not a standard
library module and not a module already importable in the runner's environment (an installed package such as numpy;
any of these would shadow or be shadowed on the method's import path), and not a top-level module of the scaffold's
own tests (``conformance``, ``conftest``, ``test_*``: its tests folder goes first on sys.path, so such a scaffold could
never pass ``./mapnav conformance``).
"""
from __future__ import annotations

import importlib.util
import json
import re
import shutil
import sys
from pathlib import Path
from typing import Dict, List, Tuple

from . import designs
from .paths import HARNESS_GROUPS, HARNESSES, REPO

COMMAND = "new-harness"
GROUPS = ("baselines", "reference", "ours")
DEFAULT_GROUP = "baselines"     # a third party's harness is most often a baseline (a ported published method)
TEMPLATE = HARNESSES / "reference" / "random_walk"
TEMPLATE_NAME, TEMPLATE_CLASS = "random_walk", "RandomWalk"
# The template's files a scaffold copies (relative to the template folder; the package folder is renamed).
TEMPLATE_FILES = ("pyproject.toml", "src/random_walk/__main__.py", "src/random_walk/cli.py",
                  "src/random_walk/trip.py", "tests/conftest.py", "tests/conformance.py",
                  "tests/test_command_contract.py", "tests/test_runner_events.py", "tests/test_trip_offline.py")
NAME_RULE = re.compile(r"[a-z][a-z0-9_]*\Z")
# Top-level module names the scaffold's own tests use (its tests folder goes first on sys.path, in its suite and in the
# conformance suite): a harness of one of these names would collide with its own test code.
HOOK_MODULES = ("conformance",)
TEST_MODULES = tuple(sorted({Path(rel).stem for rel in TEMPLATE_FILES if rel.startswith("tests/")} - set(HOOK_MODULES)))
# Exact texts of the template replaced before the name: (file, old, new with {name}/{group} fields).
SUMMARY_OLD = ('summary="reference lower bound: a seeded random walk (forward, turn left, turn right, stop) under the '
               'shared "\n            "point controller\'s own steps; no model, no truth '
               '(harnesses/reference/random_walk/README.md)",')
SUMMARY_NEW = ('summary="{name}: scaffolded from the reference lower bound {template} (a seeded random walk; no '
               'model, no truth): "\n            "replace this summary with the method\'s '
               '(harnesses/{group}/{name}/README.md)",')
DESCRIPTION_OLD = ('description = "Reference lower bound: a seeded random walk under the shared point '
                   'controller\'s own steps; no model, no truth"')
DESCRIPTION_NEW = ('description = "{name}: scaffolded from the reference lower bound {template} (a seeded random walk; '
                   'replace with the method\'s description)"')
# The template reads no map and says so (map_free=True: setting U records its start check as not applicable), nor a
# parse of it (reads_map_parse=False); a scaffold inherits neither declaration: a new harness reads the map and its
# parse, and so passes setting U's start check, until its author declares map_free (MAINTAINING.md rule 7.6), so the
# check is never dropped by a forgotten line.
MAP_FREE_OLD = ('prompts=None,\n    map_free=True,    # no model: no prompt set; it reads no map, so setting U has no '
                'start check (mapnav_runner.gate)\n    reads_map_parse=False)    # nor a parse of it: its map-reading '
                'stage reads none')
MAP_FREE_NEW = ('prompts=None)    # no model: no prompt set; a method that reads no map declares map_free=True '
                '(MAINTAINING.md rule 7.6)')
MAP_FREE_DOC_OLD = ('Its contract declares it\nmap-free (`map_free`), so in setting U the runner records the start check '
                    'as not applicable, as for every harness that\nreads no map (MAINTAINING.md rule 7.6).')
MAP_FREE_DOC_NEW = ('Its contract does not declare\n`map_free` (the template does): in setting U the runner applies the '
                    'start check unless the method\ndeclares that it reads no map (MAINTAINING.md rule 7.6).')
EXACT = (("pyproject.toml", DESCRIPTION_OLD, DESCRIPTION_NEW), ("src/random_walk/cli.py", SUMMARY_OLD, SUMMARY_NEW),
         ("src/random_walk/cli.py", MAP_FREE_OLD, MAP_FREE_NEW),
         ("src/random_walk/cli.py", MAP_FREE_DOC_OLD, MAP_FREE_DOC_NEW))
NOTICE = ("Scaffolded by `./mapnav new-harness` from harnesses/reference/random_walk, the reference lower bound:\nuntil "
          "its author replaces the trip, this harness is that seeded random walk, and the text below still\ndescribes "
          "it.\n\n")
KEEP = "\0template\0"            # stands for the template's name in new text, through the renaming
NOTICED = ("src/random_walk/cli.py", "src/random_walk/trip.py")      # module docstrings that get the notice
# A scaffold starts at its own first version, whatever the template's is: its
# pyproject.toml's version line is set to it, and its __init__.py says the same (root tests/test_harness_versions.py).
SCAFFOLD_VERSION = "0.1.0"
VERSION_LINE = re.compile(r'^version\s*=\s*"[^"]*"$', re.M)
INIT = '''"""{name}: a harness scaffolded by `./mapnav new-harness` from harnesses/reference/random_walk (its trip is that
seeded random walk until its author replaces it). Its method: harnesses/{group}/{name}/README.md."""

__version__ = "{version}"     # pyproject.toml's version (the trip_start row records it)
'''
README = """# {name}

Scaffolded by `./mapnav new-harness {name} --group {group}` from `harnesses/reference/random_walk`, the reference lower
bound. Until you replace it, its trip (`src/{name}/trip.py`) is that seeded random walk under the shared point
controller: no model, no truth.

## What to write

- `src/{name}/cli.py`: `CONTRACT` (its summary, settings, inputs, model roles with what each sees, options, budgets
  class, `tools`, `prompts`, and `map_free=True` only if the method reads no map: setting U then has no start check,
  `MAINTAINING.md` rule 7.6) and `navigate`, which builds the trip; `MAINTAINING.md` section 3 and 13 ("A harness").
- `src/{name}/trip.py`: the method. Executor calls go through `mapnav_agent.loop.execute`, every model call through a
  `RecordedGateway` with the role's `sees`, and the trip ends through `mapnav_agent.loop.write_result` (the one
  `arrival_declared` event of a declared arrival).
- `tests/conformance.py`: the conformance hook (`mapnav_agent.testing.conformance_suite`): `COMMAND` (a valid navigate
  argv and the stub of its gateways, executor and trip) and `trips(folder)`, its real trips offline with stand-in
  models, one declaring arrival and one not. A model role's declared channels must all be rendered by these trips
  (or allowlisted with a reason in `CHANNEL_ALLOWLIST`).
- This README: the method, its settings, its models and their defaults, its budgets, where it comes from.
{baseline}
## Checks

    ./mapnav conformance --harness {name}        # the framework's contract, from outside (exit 0 conformant, 1 not)
    (cd harnesses/{group}/{name} && python -B -m pytest -q -p no:cacheprovider tests)
    ./mapnav run --harness {name} --episode area_C-L2-dev-0029 --setting K               # dry run
    ./mapnav run --harness {name} --episode area_C-L2-dev-0029 --setting K --mode full   # free: no model role yet

No framework pin is edited to add it: the runner pins only the harnesses its tests name and holds every other one to
`./mapnav conformance`. After a change to its contract, `./mapnav config-schemas --write` regenerates its config
schema (`configs/schemas/config/v1/harnesses/{name}.schema.json`); its default config example
(`configs/schemas/config/v1/examples/{name}.resolved.json`) is rewritten by hand or by `./mapnav new-harness`'s writer
(`mapnav_runner.new_harness.write_config_files`).
"""
BASELINE_README = """- `UPSTREAM.md`: the upstream method this baseline ports (MAINTAINING.md rule 6.2).
"""
UPSTREAM = """# {name}: upstream

A baseline runs the way its authors run it, and every adaptation is listed (MAINTAINING.md rule 6.2). Fill in:

- Source repository:
- Pinned commit:
- Licence:
- Paper:
- Every part adapted (simulator client, prompts, readers, model calls), and why:
"""


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND)
    p.add_argument("name")
    p.add_argument("--group", default=DEFAULT_GROUP, choices=GROUPS)


def camel(name: str) -> str:
    return "".join(part.capitalize() for part in name.split("_"))


def name_problem(name: str) -> str | None:
    """Why ``name`` cannot be a new harness's name, or None."""
    if not NAME_RULE.match(name):
        return f"a harness name is a lowercase Python identifier ([a-z][a-z0-9_]*), not {name!r}"
    if name.startswith("mapnav"):
        return f"{name!r} would sit beside the framework's mapnav* packages on the method's import path"
    if name in sys.stdlib_module_names:
        return f"{name!r} is a standard library module: the harness's package would shadow it"
    if name in HOOK_MODULES:
        return (f"{name!r} is the conformance hook's own module (the suite loads tests/conformance.py as the top-level "
                "module 'conformance'): the scaffold could not pass ./mapnav conformance")
    if name in TEST_MODULES:
        return (f"{name!r} is one of its tests' own modules (tests/{name}.py, imported by module name from its tests "
                "and its hook): the scaffold could not pass ./mapnav conformance")
    for group in HARNESS_GROUPS:
        if (group / name).exists():
            return (f"{(group / name).relative_to(REPO)} exists: a harness name is unique across harnesses/ours, "
                    "harnesses/baselines and harnesses/reference")
    try:
        found = importlib.util.find_spec(name)
    except (ImportError, ValueError):
        found = True
    if found is not None:
        return (f"{name!r} is already importable in the runner's environment (an installed package, say): the "
                "harness's package would shadow it or be shadowed on the method's import path")
    return None


def _replace(text: str, old: str, new: str, *, where: str, count: int | None = None) -> str:
    found = text.count(old)
    if found == 0 or (count is not None and found != count):
        raise ValueError(f"the template {where} has changed: {old[:60]!r} found {found} times (expected "
                         f"{'some' if count is None else count}); mapnav_runner.new_harness follows it")
    return text.replace(old, new)


def rendered(name: str, group: str) -> Dict[str, str]:
    """{path relative to the new harness folder: its text}: the template's files renamed, and the new ones."""
    files: Dict[str, str] = {}
    for rel in TEMPLATE_FILES:
        text = (TEMPLATE / rel).read_text(encoding="utf-8")
        for path, old, new in EXACT:
            if path == rel:
                text = _replace(text, old, new.format(name=name, group=group, template=KEEP), where=rel, count=1)
        if "harnesses/reference/random_walk" in text:
            text = text.replace("harnesses/reference/random_walk", f"harnesses/{group}/{name}")
        text = _replace(text, TEMPLATE_NAME, name, where=rel)
        if TEMPLATE_CLASS in text:
            text = text.replace(TEMPLATE_CLASS, camel(name))
        text = text.replace(KEEP, TEMPLATE_NAME)
        if rel in NOTICED:
            text = _notice(text, rel)
        if rel == "pyproject.toml":
            text, found = VERSION_LINE.subn(f'version = "{SCAFFOLD_VERSION}"', text)
            if found != 1:
                raise ValueError(f"the template {rel} has changed: {found} version lines (expected 1); "
                                 "mapnav_runner.new_harness follows it")
        files[rel.replace(f"src/{TEMPLATE_NAME}/", f"src/{name}/")] = text
    files[f"src/{name}/__init__.py"] = INIT.format(name=name, group=group, version=SCAFFOLD_VERSION)
    files["README.md"] = README.format(name=name, group=group,
                                       baseline=BASELINE_README if group == "baselines" else "")
    if group == "baselines":
        files["UPSTREAM.md"] = UPSTREAM.format(name=name)
    return files


def _notice(text: str, rel: str) -> str:
    if not text.startswith('"""'):
        raise ValueError(f"the template {rel} has changed: it no longer starts with its module docstring")
    return '"""' + NOTICE + text[3:]


def write_config_files(name: str) -> List[Path]:
    """The harness's generated config schema and its default config example (``configs/schemas/config/v1/``), from its
    contract asked in a process of its own."""
    from mapnav_agent import harness_config as hc
    from . import config_cli
    design = designs.get(name)
    schema = config_cli.HARNESS_SCHEMAS / f"{name}.schema.json"
    example = config_cli.SCHEMA_DIR / "examples" / f"{name}.resolved.json"
    schema.write_text(config_cli.schema_text(design), encoding="utf-8")
    example.write_text(json.dumps(hc.defaults(design.contract, design.budget_defaults()), indent=2) + "\n",
                       encoding="utf-8")
    return [schema, example]


def scaffold(name: str, group: str = DEFAULT_GROUP) -> Tuple[Path, List[Path]]:
    """Write the new harness; returns (its folder, every file written). ValueError (nothing written) for a name
    ``name_problem`` refuses, an unknown group or a drifted template; a failure after the first write (its contract
    does not answer when its config files are generated) removes every file written, then raises."""
    if group not in GROUPS:
        raise ValueError(f"--group is one of {list(GROUPS)}, not {group!r}")
    problem = name_problem(name)
    if problem:
        raise ValueError(problem)
    files = rendered(name, group)                 # every replacement checked before anything is written
    folder = HARNESSES / group / name
    written: List[Path] = []
    try:
        for rel, text in sorted(files.items()):
            path = folder / rel
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(text, encoding="utf-8")
            written.append(path)
        designs.rediscover()
        written += write_config_files(name)
    except BaseException:           # its contract did not answer, a write failed: nothing is left half-written
        shutil.rmtree(folder, ignore_errors=True)
        for path in written:
            path.unlink(missing_ok=True)
        designs.rediscover()
        raise
    return folder, written


def run(args) -> int:
    from .exits import EXIT_OK, say_refused
    try:
        folder, written = scaffold(args.name, args.group)
    except ValueError as exc:
        return say_refused(exc)
    for path in written:
        print(f"wrote {path.relative_to(REPO)}")
    print(f"next: ./mapnav conformance --harness {args.name}; then replace its trip "
          f"({folder.relative_to(REPO)}/README.md)")
    return EXIT_OK

