"""``./mapnav replay RUN --tools-only``: the free replay of a mip_nav run's world side. The model's recorded tool
calls (its observe and step calls, in order, from the run's events) become a script for MIP's scripted endpoint
(``api.gateway_script``, which a ``map2world_free_*`` cell runs: the real CLI and bridge, no model, no tokens), so the
same calls reach the same world again at no cost. ``world_differences`` compares the world side of two trips (what
each tool call answered, every action's outcome), so a paid run becomes a free regression test.

This is not the replay seat (the seats package), which re-serves a run's recorded model replies to a harness: here
nothing a model wrote is replayed but the tool calls it made.

The command writes ``mapnav.replay_script/1`` (the script, the Hydra override that hands it to the source cell's free
twin, and the run it came from) beside the run folder (``<run>.replay_script.json``, never into it: see
``view``) and prints its path. Starting the replayed trip is a mip_nav trip with that override (its tests do
so on the box world: ``harnesses/ours/mip_nav/tests/test_replay.py``)."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any, Mapping, Sequence

from .run_manifest import beside
from .run_records import read_jsonl
from .view import outside_run

COMMAND = "replay"
SCHEMA = "mapnav.replay_script/1"
SCRIPT_SUFFIX = ".replay_script.json"   # the script is <run folder><SCRIPT_SUFFIX>, beside the run folder
REPLAYABLE = ("mip_nav",)        # the harnesses whose model tools are served by MIP's scripted endpoint
# a source cell -> its free twin: the same tools on MIP's scripted endpoint (the override replaces its script). A free
# cell is its own twin. map2world_free_jev's Jev is a stand-in, so a jev run's Jev answers differ in the replay
FREE_TWIN = {"map2world_minimal": "map2world_free_walk", "map2world_jev": "map2world_free_jev",
             **{c: c for c in ("map2world_free_walk", "map2world_free_no_arrival", "map2world_free_tool",
                               "map2world_free_depth", "map2world_free_jev")}}
MODEL = "model"                  # a tool_result row's x.by for a model's tool call (mapnav_agent.tools.MODEL)


class ReplayRefused(ValueError):
    """A run that cannot be replayed this way."""


def add_parser(sub) -> None:
    p = sub.add_parser(COMMAND, help="a mip_nav run's recorded tool calls as a script for MIP's scripted endpoint")
    p.add_argument("run", metavar="RUN")
    p.add_argument("--tools-only", action="store_true", required=True,
                   help="replay the model's tool calls only (the replay of its replies is the replay seat's)")
    p.add_argument("--out", metavar="FILE", help=f"the script (default: <run folder>{SCRIPT_SUFFIX}, beside it); never "
                   "inside a run folder")


def run(args) -> int:
    from .exits import say_refused
    try:
        doc = script_of(Path(args.run))
        default = beside(Path(args.run), SCRIPT_SUFFIX)
        out = outside_run(Path(args.out), "REPLAY_INSIDE_RUN", default, ReplayRefused) if args.out else default
        out.write_text(json.dumps(doc, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    except (OSError, ValueError) as exc:
        return say_refused(exc)
    print(out)
    return 0


def events_of(run: Path) -> tuple[Path, list[dict]]:
    """The method's events of a run folder or of a method's folder."""
    path = run / "method" / "events.jsonl"
    path = path if path.is_file() else run / "events.jsonl"
    if not path.is_file():
        raise ReplayRefused(f"REPLAY_NO_EVENTS: {run} holds no events.jsonl (nor method/events.jsonl); give a mip_nav "
                            "run folder or its method folder")
    return path, read_jsonl(path, cut_ok=True)


def model_tool_calls(rows: Sequence[Mapping]) -> list[list]:
    """[[tool, args], ...]: every tool call of the model that reached the world (a ``tool_call`` row a model's
    ``tool_result`` answers), in the order it was made."""
    by_seq = {r.get("seq"): r for r in rows}
    answered = {r.get("cause") for r in rows
                if r.get("kind") == "tool_result" and (r.get("x") or {}).get("by") == MODEL}
    return [[by_seq[seq]["data"]["tool"], by_seq[seq]["data"]["args"]]
            for seq in sorted(s for s in answered if s in by_seq and by_seq[s].get("kind") == "tool_call")]


def quoted(value: str) -> str:
    """A value as a Hydra override spells a string (mip_nav.trip.quoted's rule)."""
    return "'" + value.replace("\\", "\\\\").replace("'", "\\'") + "'"


def override(script: Sequence) -> str:
    """The override that hands ``script`` to a free cell's scripted endpoint."""
    return "api.gateway_script=" + quoted(json.dumps([list(item) for item in script], ensure_ascii=False,
                                                     separators=(",", ":")))


def script_of(run: Path) -> dict:
    """The ``mapnav.replay_script/1`` of a run: refused unless it is a mip_nav run with a model tool call."""
    path, rows = events_of(run)
    start = next((r.get("data") or {} for r in rows if r.get("kind") == "trip_start"), {})
    harness = start.get("harness")
    if harness not in REPLAYABLE:
        raise ReplayRefused(f"REPLAY_NOT_SCRIPTABLE: {run} is a {harness!r} run; only {list(REPLAYABLE)} serves its "
                            "model's tools through MIP's scripted endpoint. Replay another harness's replies with the "
                            "replay seat")
    script = model_tool_calls(rows)
    if not script:
        raise ReplayRefused(f"REPLAY_NO_TOOL_CALLS: {path} records no tool call of the model; there is nothing to "
                            "replay")
    x = next((r.get("x") or {} for r in rows if r.get("kind") == "trip_start"), {})
    cell = x.get("cell")
    if cell not in FREE_TWIN:
        raise ReplayRefused(f"REPLAY_CELL_NOT_REPLAYABLE: {run} ran cell {cell!r}, which has no free twin on MIP's "
                            f"scripted endpoint (its tools differ from every free cell's, so the replay would differ "
                            f"for the protocol, not the world); replay supports runs of {sorted(FREE_TWIN)}")
    return {"schema": SCHEMA, "harness": harness, "cell": FREE_TWIN[cell], "script": script, "override": override(script),
            "source": {"run": str(run), "events_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                       "trace_id": (rows[0].get("otel") or {}).get("trace_id"), "cell": cell,
                       "seat": x.get("seat"), "harness_version": start.get("harness_version")}}


def _facts(value: Any) -> Any:
    """A tool result's value as the world's facts: its numbers (to the centimetre), flags and words; not the files it
    names (paths differ between trip folders) nor its ids (``*_id``: fresh each trip)."""
    if isinstance(value, Mapping):
        return tuple(sorted((k, _facts(v)) for k, v in value.items()
                            if not str(k).endswith("_id") and not (isinstance(v, str) and "/" in v)))
    if isinstance(value, (list, tuple)):
        return tuple(_facts(v) for v in value if not (isinstance(v, str) and "/" in v))
    if isinstance(value, float):
        return round(value, 2)
    return value


def world_side(rows: Sequence[Mapping]) -> list[tuple]:
    """What the world did in a trip, in order: each harness tool's result (its tool, status, code and the facts of its
    value: ``_facts``), each action's outcome (walked metres and turned degrees to the centimetre and the tenth of a
    degree) and each model tool call's answer (its status, code and the sha256 of its text)."""
    out: list[tuple] = []
    for r in rows:
        data, kind, x = r.get("data") or {}, r.get("kind"), r.get("x") or {}
        if kind == "tool_result":
            by = x.get("by")
            out.append(("tool_result", by, data.get("tool"), data.get("status"), data.get("code"),
                        data.get("text_sha256") if by == MODEL else _facts(x.get("value"))))
        elif kind == "action" and r.get("phase") == "end":
            round_or = lambda v, n: None if v is None else round(float(v), n)  # noqa: E731
            out.append(("action", data.get("action"), data.get("outcome"), round_or(data.get("walked_m"), 2),
                        round_or(data.get("turned_deg"), 1)))
    return out


def world_differences(original: Sequence[Mapping], replayed: Sequence[Mapping]) -> list[str]:
    """Where a replayed trip's world side differs from the original's ([] when it is the same), one line each."""
    a, b = world_side(original), world_side(replayed)
    lines = [f"#{i}: {x} != {y}" for i, (x, y) in enumerate(zip(a, b)) if x != y]
    if len(a) != len(b):
        lines.append(f"the original has {len(a)} world rows, the replay {len(b)}")
    return lines


__all__ = ["COMMAND", "FREE_TWIN", "ReplayRefused", "SCHEMA", "add_parser", "model_tool_calls", "override", "run",
           "script_of", "world_differences", "world_side"]
