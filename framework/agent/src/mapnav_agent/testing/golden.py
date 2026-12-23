"""Golden records of a harness's offline trips: what its models are sent and what its records hold, frozen so that a
change meant to change nothing can show that it changed nothing.

A harness's producer (``harnesses/ours/<d>/tests/golden_trips.py``) runs the harness's scripted offline trips and renders the
model-facing texts those trips do not reach, and returns a ``Goldens``: ``{file name: JSON value}`` plus the texts
behind every hash. Its test (``tests/test_golden.py``) compares each value with ``tests/data/golden/<name>``
(``check``); a mismatch names the golden file and its first differing line. Only the producer's ``--repin`` writes
the files (``main``): re-pinning is a deliberate act, never a test's.

What a golden holds:
- a text the models are sent (a call's ``prompt.txt``, its normalized ``request.json``, a rendered turn) as its
  sha256 (``Goldens.text``); ``--dump DIR`` writes the texts themselves, so two checkouts' dumps can be diffed;
- a decision model's request body, normalized, as its sha256 (``Goldens.json``);
- the events of a trip, normalized (``event_rows``): each row's kind, stop id and data;
- the shape of ``result.json`` (``result_shape``): its keys, its termination, its declared arrival;
- whether the trip's driver passed its own checks (``run_driver``).

Normalization (``Normalizer``) removes what differs between two runs of the same code: the temporary folders and the
repository's own path (replaced by ``<name>`` tokens), UUIDs (``<uuid:N>``), wall-clock values (the keys in
``CLOCK_KEYS``: ``<clock>``), tracebacks (``<traceback>``: their line numbers move with any edit), and float noise
(floats are rounded to ``FLOAT_DIGITS`` decimals). Everything else is kept as written.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass, field
import hashlib
import json
import math
from pathlib import Path
import re
import sys
from typing import Any, Callable, Iterable, Mapping, Sequence

from ..jsonl import jsonl_lines

# Keys whose values are read from a clock (time.monotonic, time.time, the UTC time): the gateways' and the decision
# clients' elapsed times, the trips' wall time, the event log's own times.
CLOCK_KEYS = frozenset({"elapsed_s", "utc", "wall_s"})
TRACEBACK_KEYS = frozenset({"traceback"})
# Keys whose values hash a text that may hold a run's own paths (a model-visible text, a reply), and the checkout's
# git state: each becomes a token (model_texts.json holds the normalized texts' hashes).
TOKEN_KEYS = {"text_sha256": "<sha256>", "prompt_sha256": "<sha256>", "reply_sha256": "<sha256>",
              "handoff_sha256": "<sha256>", "git": "<git>"}
FLOAT_DIGITS = 6
UUID = re.compile(r"[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}")
UUID_HEX = re.compile(r"(?<![0-9a-f])[0-9a-f]{32}(?![0-9a-f])")     # uuid4().hex (observation ids)
INLINE_DEPTH = 3                              # a golden file's values this deep are written on one line
CONTEXT_CHARS = 70                            # of a long differing line, the characters shown around the change
GOLDEN_DIR = Path("tests") / "data" / "golden"   # a harness's golden files, under its folder
MIN_FRAGMENT_CHARS = 4                        # shorter literal pieces of a template line are not looked for


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def canonical_json(value: Any) -> str:
    """The one serialization every golden hash uses."""
    return json.dumps(value, indent=1, sort_keys=True, ensure_ascii=True)


def _layout(value: Any, depth: int, pad: str) -> str:
    if depth >= INLINE_DEPTH or not isinstance(value, (dict, list)) or not value:
        return json.dumps(value, sort_keys=True, ensure_ascii=True)
    inner = pad + " "
    if isinstance(value, dict):
        items = [f"{inner}{json.dumps(str(k))}: {_layout(value[k], depth + 1, inner)}" for k in sorted(value)]
        return "{\n" + ",\n".join(items) + "\n" + pad + "}"
    items = [inner + _layout(v, depth + 1, inner) for v in value]
    return "[\n" + ",\n".join(items) + "\n" + pad + "]"


class Normalizer:
    """Replaces run-specific parts of texts and JSON values. ``roots`` maps a folder to its token (``"<tmp>"``); a
    folder is replaced by its resolved path as well, the longest first. Each UUID becomes ``<uuid:N>``, N counting the
    distinct UUIDs in the order this normalizer meets them, so the same id stays the same token (a session resumed, an
    image reference) and distinct ids stay distinct (the keys of a map)."""

    def __init__(self, roots: Mapping[str | Path, str]):
        pairs: dict[str, str] = {}
        for folder, token in roots.items():
            for form in {str(folder), str(Path(folder).resolve())}:
                pairs[form] = token
        self.pairs = sorted(pairs.items(), key=lambda kv: -len(kv[0]))
        self.uuids: dict[str, str] = {}

    def _uuid(self, match: re.Match) -> str:
        return self.uuids.setdefault(match.group(0), f"<uuid:{len(self.uuids) + 1}>")

    def text(self, text: str) -> str:
        for folder, token in self.pairs:
            text = text.replace(folder, token)
        return UUID_HEX.sub(self._uuid, UUID.sub(self._uuid, text))

    def value(self, value: Any, key: str | None = None) -> Any:
        if key in CLOCK_KEYS and value is not None:
            return "<clock>"
        if key in TRACEBACK_KEYS and value is not None:
            return "<traceback>"
        if key in TOKEN_KEYS and value is not None:
            return TOKEN_KEYS[key]
        if isinstance(value, Mapping):
            return {self.text(str(k)): self.value(v, str(k)) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [self.value(v) for v in value]
        if isinstance(value, str):
            return self.text(value)
        if isinstance(value, float):
            if not math.isfinite(value):
                return repr(value)
            rounded = round(value, FLOAT_DIGITS)
            return 0.0 if rounded == 0 else rounded
        return value


def read_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in jsonl_lines(Path(path).read_text(encoding="utf-8")) if line.strip()]


def event_rows(path: Path, norm: Normalizer) -> dict:
    """A trip's events.jsonl: the envelope's keys (once) and each row's kind, stop id, normalized data and, when the
    row has them, its role, phase, cause, span and normalized extras (x)."""
    rows = read_jsonl(path)
    envelopes = sorted({tuple(sorted(row)) for row in rows})
    out = []
    for row in rows:
        item = {"kind": row.get("kind"), "stop_id": row.get("stop_id"), "data": norm.value(row.get("data"))}
        for key in ("role", "phase", "cause", "span"):
            if key in row:
                item[key] = row[key]
        if "x" in row:
            item["x"] = norm.value(row["x"])
        out.append(item)
    return {"envelope_keys": [list(keys) for keys in envelopes], "rows": out}


def run_driver(drive: Callable[[], Any], trip_dir: Path) -> str | None:
    """Run one scripted trip's driver (an existing test, or a trip built on its helpers). Its own checks are not the
    golden check: when one fails (an assertion, or an error of the checks themselves, e.g. a ``next`` that finds no
    event) after the trip wrote its records, the failure is returned as "<type>: <first line>" and the records are
    compared all the same, so the golden files still name their first difference. Without records it is raised."""
    try:
        drive()
    except Exception as exc:  # noqa: BLE001 - kept for the golden files when the trip left its records
        if not (Path(trip_dir) / "events.jsonl").is_file():
            raise
        first = (str(exc).strip().splitlines() or [""])[0]
        return f"{type(exc).__name__}: {first}" if first else type(exc).__name__
    return None


def result_shape(path: Path) -> dict:
    """result.json: its keys, its termination and declared arrival, and the keys of its details."""
    result = json.loads(Path(path).read_text(encoding="utf-8"))
    details = result.get("details")
    return {"keys": sorted(result), "termination": result.get("termination"),
            "declared_arrival": result.get("declared_arrival"),
            "details_keys": sorted(details) if isinstance(details, Mapping) else None}


@dataclass
class Goldens:
    """What a producer returns: ``files`` (golden file name -> JSON value) and ``texts`` (label -> the text or the
    JSON a hash was taken of, for ``--dump`` and for the template coverage)."""
    files: dict[str, Any] = field(default_factory=dict)
    texts: dict[str, str] = field(default_factory=dict)
    strings: list[str] = field(default_factory=list)     # every model-facing string, for the template coverage
    # The channel checks' inputs (mapnav_agent.testing.channels), not golden files: the channels each role was sent
    # (an ``Observed``) and the content traces' problems over every trip.
    observed: Any = None
    trace_problems: list[str] = field(default_factory=list)

    def text(self, label: str, text: str) -> str:
        """Keep a model-facing text under ``label`` (a str, or a tagged ``channels.Prompt``'s text); returns its
        sha256."""
        from ..channels import Prompt
        if isinstance(text, Prompt):
            text = text.text
        if label in self.texts and self.texts[label] != text:
            raise ValueError(f"two different texts under one label: {label}")
        self.texts[label] = text
        self.strings.append(text)
        return sha256_text(text)

    def json(self, label: str, value: Any) -> str:
        """Keep a JSON value (a request body, a request record) under ``label``; returns the sha256 of its canonical
        form. Its strings count as model-facing for the coverage."""
        self.strings.extend(_strings(value))
        return self.text(label, canonical_json(value))

    def calls(self, scenario: str, role: str, calls_dir: Path, norm: Normalizer) -> dict:
        """Every call of one gateway: the sha256 of its prompt.txt and of its normalized request.json."""
        out = {}
        for call in sorted(Path(calls_dir).iterdir()):
            prompt = norm.text((call / "prompt.txt").read_text(encoding="utf-8"))
            request = norm.value(json.loads((call / "request.json").read_text(encoding="utf-8")))
            out[f"{call.name}/prompt.txt"] = self.text(f"{scenario}/{role}/calls/{call.name}/prompt.txt", prompt)
            out[f"{call.name}/request.json"] = self.json(f"{scenario}/{role}/calls/{call.name}/request.json", request)
        return out


def _strings(value: Any) -> Iterable[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for v in value.values():
            yield from _strings(v)
    elif isinstance(value, (list, tuple)):
        for v in value:
            yield from _strings(v)


# ------------------------------------------------------------------------------------------------ template coverage

PLACEHOLDER = re.compile(r"\$(?:\$|\{\w+\}|\w+)")


@dataclass(frozen=True)
class TemplateFile:
    """One template file and how its lines reach a model: ``whole`` (every line), ``sections`` (``## @name``
    sections; the header lines and the text before the first are not sent) or ``named_sections`` (``## name``
    sections, as hm_rd's Jev templates; likewise)."""
    path: Path
    kind: str = "whole"


def template_lines(template: TemplateFile) -> list[tuple[int, str]]:
    """(line number, line) of every line of the file that reaches a model and holds text."""
    lines = Path(template.path).read_text(encoding="utf-8").splitlines()
    marker = {"whole": None, "sections": "## @", "named_sections": "## "}[template.kind]
    out, started = [], marker is None
    for number, line in enumerate(lines, 1):
        if marker is not None and line.startswith(marker):
            started = True
            continue
        if started and line.strip():
            out.append((number, line))
    return out


def _squash(text: str) -> str:
    return " ".join(text.split())


def uncovered_lines(templates: Sequence[TemplateFile], strings: Iterable[str], package: Path) -> dict:
    """Per template file, the lines one of whose literal pieces (the text between its ``$names``, at least
    MIN_FRAGMENT_CHARS long) appears in none of ``strings``; and the number of lines checked. A template is named by
    its path in ``package``, the harness's package folder (``prompts/turns.md``), so the names stay the same wherever
    the harness's folder is in the repository and whatever it is called; a folder that is not a package is refused
    (ValueError)."""
    package = Path(package).resolve()
    if not (package / "__init__.py").is_file():
        raise ValueError(f"{package} is not a package folder: templates are named by their path in the design's package")
    haystack = "\n".join(_squash(s) for s in strings)
    uncovered, checked = {}, {}
    for template in templates:
        name = Path(template.path).resolve().relative_to(package).as_posix()
        missing = []
        lines = template_lines(template)
        for number, line in lines:
            pieces = [_squash(p) for p in PLACEHOLDER.split(line)]
            if any(len(p) >= MIN_FRAGMENT_CHARS and p not in haystack for p in pieces):
                missing.append(f"L{number}: {line.strip()}")
        uncovered[name], checked[name] = missing, len(lines)
    return {"lines_checked": checked, "uncovered": uncovered}


# ------------------------------------------------------------------------------------------------ check and re-pin

def golden_text(value: Any) -> str:
    """A golden file's text: JSON with sorted keys, one line per value down to INLINE_DEPTH, each deeper value (an
    event row) on one line."""
    return _layout(value, 0, "") + "\n"


def _around(line: str, column: int) -> str:
    if len(line) <= 2 * CONTEXT_CHARS:
        return line.strip()
    start = max(0, column - CONTEXT_CHARS)
    return ("..." if start else "") + line[start:column + CONTEXT_CHARS] + "..."


def first_difference(golden: str, fresh: str) -> tuple[int, str, str] | None:
    """(1-based line number, golden line, fresh line) of the first line that differs; None when equal."""
    a, b = golden.splitlines(), fresh.splitlines()
    for number in range(max(len(a), len(b))):
        left = a[number] if number < len(a) else "<end of file>"
        right = b[number] if number < len(b) else "<end of file>"
        if left != right:
            return number + 1, left, right
    return None


def check(folder: Path, name: str, value: Any, repin: str) -> None:
    """Compare ``value`` with the golden file ``folder/name``; AssertionError naming the file and its first differing
    line, and how to re-pin, otherwise."""
    path = Path(folder) / name
    if not path.is_file():
        raise AssertionError(f"golden file {path} is missing. If this is intended, re-pin: {repin}")
    difference = first_difference(path.read_text(encoding="utf-8"), golden_text(value))
    if difference is not None:
        number, left, right = difference
        column = next((i for i, (a, b) in enumerate(zip(left, right)) if a != b), min(len(left), len(right)))
        raise AssertionError(f"{path}:{number}: this checkout's run differs from the golden file at line {number}\n"
                             f"  golden: {_around(left, column)}\n  fresh:  {_around(right, column)}\n"
                             f"(hashes are of texts: `--dump DIR` writes them, to diff against another checkout's "
                             f"dump). If the change is intended, re-pin: {repin}")


def write_goldens(folder: Path, goldens: Goldens) -> list[str]:
    """Write every golden file of ``goldens`` into ``folder``; returns the names of the files that changed."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    changed = []
    for name, value in sorted(goldens.files.items()):
        path, text = folder / name, golden_text(value)
        if not path.is_file() or path.read_text(encoding="utf-8") != text:
            path.write_text(text, encoding="utf-8")
            changed.append(name)
    return changed


def dump_texts(folder: Path, goldens: Goldens) -> int:
    folder = Path(folder)
    for label, text in goldens.texts.items():
        path = folder / label
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
    return len(goldens.texts)


def main(produce: Callable[[], Goldens], folder: Path, argv: Sequence[str] | None = None, *, repin: str) -> int:
    """A producer's command line: check (the default; exit 1 on a difference), ``--repin`` (write the golden files)
    or ``--dump DIR`` (write the texts behind the hashes)."""
    parser = argparse.ArgumentParser(description="Check, re-pin or dump this design's golden records.")
    parser.add_argument("--repin", action="store_true", help="write the golden files from this checkout's run")
    parser.add_argument("--dump", metavar="DIR", help="write every hashed text into DIR")
    args = parser.parse_args(argv)
    goldens = produce()
    if args.dump:
        print(f"{dump_texts(Path(args.dump), goldens)} texts written under {args.dump}")
    stale = [f"{folder / name}: a golden file this producer no longer writes (delete it if that is intended)"
             for name in stale_files(folder, goldens)]
    if args.repin:
        changed = write_goldens(folder, goldens)
        print(f"re-pinned {folder}: " + (", ".join(changed) if changed else "nothing changed"))
        for problem in stale:
            print(problem, file=sys.stderr)
        return 0
    problems = []
    for name, value in sorted(goldens.files.items()):
        try:
            check(folder, name, value, repin)
        except AssertionError as exc:
            problems.append(str(exc))
    problems += stale
    for problem in problems:
        print(problem, file=sys.stderr)
    summary = f"{len(problems)} problem(s)" if problems else f"all {len(goldens.files)} golden files match"
    print(f"{folder}: {summary}")
    return 1 if problems else 0


def stale_files(folder: Path, goldens: Goldens) -> list[str]:
    """The golden files in ``folder`` that ``goldens`` does not produce."""
    return sorted(p.name for p in Path(folder).glob("*.json") if p.name not in goldens.files)


def repin_command(design: str) -> str:
    """The documented re-pin command of a harness's goldens (from the repository root, with the venv's python)."""
    return f"python -B harnesses/ours/{design}/tests/golden_trips.py --repin"

