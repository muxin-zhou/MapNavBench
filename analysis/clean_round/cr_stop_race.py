"""The clean round: each tool row's model call, and the Codex seat's usage per call, counted over a results folder
(docs/KNOWN_GAPS.md, "A tool row's model call is whichever one MIP's recorder has reached"). One command:

    python3 analysis/clean_round/cr_stop_race.py RESULTS [--json OUT]

RESULTS is any folder above the trips: each folder holding ``method/events.jsonl`` is one trip (its own folders are not
walked). Which reply asked for each tool is read from the seat's own record:

- the Claude seat: the CLI's session file (``method/mip/cli_session/*/*.jsonl``): its ``mcp__env__`` tool_use blocks in
  file order, each in the reply of its message id (replies numbered as they first appear);
- the Codex seat: the rollout (``method/mip/run/codex_home/episode_0/sessions/*/*/*/rollout-*.jsonl``): a function_call
  belongs to response r when r - 1 responses closed before it (``codex_responses``).

The k-th top-level tool row (a ``tool_call`` row whose otel parent is no other tool row) is the k-th tool asked; a trip
is judged up to the first place where their names part. Counted per seat:

- tool rows stamped with the next call (+1: the recorder began it at the first result of a reply with more tools to
  come) and with the call before (-1: the recorder later than the tool bridge);
- trips a cap ended at a call's begin while tools asked by the reply before had not run (an early begin). The clean
  round's rule: such a trip counts as it ended, and is listed here;
- model_call start rows against the seat's replies;
- the Codex seat: each call's usage row against the responses (none, its own, the response before's, other), and the
  rollouts that write a token_count row twice.

It only reads. Lines are split at "\\n" only (MAINTAINING 3.18): a model's text may hold U+2028.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
import os
from pathlib import Path
import sys
from typing import Any, Dict, Iterator, List, Optional, Sequence, Tuple

PREFIX = "mcp__env__"           # the Claude CLI's name of a tool of the env's MCP server
CLAUDE, CODEX = "claude", "codex"
Asked = List[Tuple[str, int]]   # (tool, the reply that asked for it), in the order asked


def json_rows(path: Path) -> List[dict]:
    """A JSON-lines file's rows, split at "\\n" only; blank lines skipped."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").split("\n") if line.strip()]


def trips(results: Path) -> Iterator[Path]:
    """Each trip folder under ``results`` (``results`` itself may be one), in name order."""
    for top, folders, _ in os.walk(results):
        here = Path(top)
        if (here / "method" / "events.jsonl").is_file():
            folders[:] = []
            yield here
        else:
            folders.sort()


def seat_record(trip: Path) -> Tuple[Optional[str], Optional[Path]]:
    """The trip's seat and its own record of the session; (None, None) without exactly one."""
    method = trip / "method"
    sessions = sorted((method / "mip" / "cli_session").glob("*/*.jsonl"))
    rollouts = sorted((method / "mip" / "run" / "codex_home").glob("episode_0/sessions/*/*/*/rollout-*.jsonl"))
    if len(sessions) == 1 and not rollouts:
        return CLAUDE, sessions[0]
    if len(rollouts) == 1 and not sessions:
        return CODEX, rollouts[0]
    return None, None


def claude_asked(rows: Sequence[dict]) -> Tuple[Asked, int]:
    """The env's tools each reply asked for, and the number of replies."""
    replies: Dict[Any, int] = {}
    asked: Asked = []
    for row in rows:
        if row.get("type") != "assistant" or row.get("isSidechain"):
            continue
        message = row.get("message") or {}
        reply = replies.setdefault(message.get("id"), len(replies) + 1)
        content = message.get("content")
        for block in content if isinstance(content, list) else ():
            if isinstance(block, dict) and block.get("type") == "tool_use" and str(block.get("name", "")).startswith(PREFIX):
                asked.append((block["name"][len(PREFIX):], reply))
    return asked, len(replies)


def codex_responses(rows: Sequence[dict]) -> List[int]:
    """The rollout's rows that close a response: token_count rows with usage (MIP's recorder's rule), less a row that
    repeats the totals of the one before (the Codex CLI writes some twice: no new tokens)."""
    kept: List[int] = []
    last = None
    for i, row in enumerate(rows):
        payload = row.get("payload") or {}
        if row.get("type") != "event_msg" or payload.get("type") != "token_count":
            continue
        totals = (payload.get("info") or {}).get("total_token_usage")
        if totals:
            if totals != last:
                kept.append(i)
            last = totals
    return kept


def codex_asked(rows: Sequence[dict]) -> Tuple[Asked, int]:
    """The tools each response asked for, and the number of responses."""
    closing = set(codex_responses(rows))
    responses, asked = 0, []
    for i, row in enumerate(rows):
        payload = row.get("payload") or {}
        if i in closing:
            responses += 1
        elif row.get("type") == "response_item" and payload.get("type") == "function_call":
            asked.append((str(payload.get("name")), responses + 1))
    return asked, len(closing)


def top_tool_rows(events: Sequence[dict]) -> List[dict]:
    """The tool rows the model asked for, without the rows a tool makes inside it (a step's turn and walk, an observe's
    look): by the otel spans; in rows without them, a tool row while another tool has no result yet is that tool's."""
    calls = [e for e in events if e.get("kind") == "tool_call"]
    if all((e.get("otel") or {}).get("span_id") for e in calls):
        spans = {e["otel"]["span_id"] for e in calls}
        return [e for e in calls if e["otel"].get("parent_span_id") not in spans]
    tops: List[dict] = []
    open_tools: List[Any] = []
    for e in events:
        tool = (e.get("data") or {}).get("tool")
        if e.get("kind") == "tool_call":
            if not open_tools:
                tops.append(e)
            open_tools.append(tool)
        elif e.get("kind") == "tool_result" and tool in open_tools:
            del open_tools[len(open_tools) - 1 - open_tools[::-1].index(tool)]
    return tops


def early_begin_cap(events: Sequence[dict], asked: Asked, agree: int, tops: Sequence[dict]) -> Optional[dict]:
    """A cap that ended the trip at a call's begin (its limit row, then that call's start row) while tools asked before
    that call had no row: {"call", "cap", "not_run"}; None otherwise, or when the rows and the record part."""
    limits = [e for e in events if e.get("kind") == "limit"]
    if not limits or agree < len(tops):
        return None
    cap = limits[-1]
    call = cap.get("stop_id")
    begun = any(e.get("kind") == "model_call" and e.get("phase") == "start" and e.get("stop_id") == call
                and e.get("seq", 0) > cap.get("seq", 0) for e in events)
    not_run = [name for name, reply in asked[agree:] if isinstance(call, int) and reply < call]
    if begun and not_run:
        return {"call": call, "cap": (cap.get("data") or {}).get("name"), "not_run": not_run}
    return None


def codex_usage(events: Sequence[dict], rows: Sequence[dict]) -> Counter:
    """Each call's usage row (input and output tokens) against the rollout's responses."""
    kept = codex_responses(rows)
    used = [((rows[i]["payload"]["info"].get("last_token_usage") or {}).get("input_tokens"),
             (rows[i]["payload"]["info"].get("last_token_usage") or {}).get("output_tokens")) for i in kept]
    with_usage = sum(1 for row in rows if row.get("type") == "event_msg" and (row.get("payload") or {}).get("type") == "token_count"
                     and ((row["payload"].get("info") or {}).get("total_token_usage")))
    counts: Counter = Counter({"none": 0, "own": 0, "before": 0, "other": 0})
    ends = [e for e in events if e.get("kind") == "model_call" and e.get("phase") == "end"]
    for k, end in enumerate(ends):
        usage = (end.get("data") or {}).get("usage") or {}
        pair = (usage.get("input_tokens"), usage.get("output_tokens"))
        if pair == (None, None):
            counts["none"] += 1
        elif k < len(used) and pair == used[k]:
            counts["own"] += 1
        elif 0 < k <= len(used) and pair == used[k - 1]:
            counts["before"] += 1
        else:
            counts["other"] += 1        # a settle taking up the rest, or after a row written twice
    counts["token_count rows written twice"] = with_usage - len(kept)
    return counts


def judge(trip: Path) -> dict:
    """One trip's findings (``summary`` adds them up)."""
    seat, record = seat_record(trip)
    found: Dict[str, Any] = {"trip": trip.name, "seat": seat}
    if seat is None or record is None:
        found["skipped"] = "not exactly one record of the seat"
        return found
    events = json_rows(trip / "method" / "events.jsonl")
    rows = json_rows(record)
    asked, replies = claude_asked(rows) if seat == CLAUDE else codex_asked(rows)
    tops = top_tool_rows(events)
    agree = 0
    for row, (name, _) in zip(tops, asked):
        if (row.get("data") or {}).get("tool") != name:
            break
        agree += 1
    starts = sum(1 for e in events if e.get("kind") == "model_call" and e.get("phase") == "start")
    found.update(judged=agree, names_part=agree < min(len(tops), len(asked)), starts=starts, replies=replies,
                 wrong=[{"seq": row.get("seq"), "tool": name, "stamped": row.get("stop_id"), "asked_by": reply}
                        for row, (name, reply) in zip(tops[:agree], asked[:agree]) if row.get("stop_id") != reply],
                 early_begin_cap=early_begin_cap(events, asked, agree, tops))
    if seat == CODEX:
        found["usage"] = dict(codex_usage(events, rows))
    return found


def summary(found: Sequence[dict]) -> dict:
    """The counts per seat, and the trips each list names."""
    seats: Dict[str, Counter] = {}
    lists: Dict[str, List[Any]] = {"wrong": [], "early_begin_cap": [], "skipped": []}
    for one in found:
        if "skipped" in one:
            lists["skipped"].append(one["trip"])
            continue
        n = seats.setdefault(one["seat"], Counter())
        n["trips"] += 1
        n["tool rows judged"] += one["judged"]
        n["trips judged up to where their rows and record part"] += one["names_part"]
        n["tool rows stamped with the next call (+1)"] += sum(1 for w in one["wrong"] if w["stamped"] == w["asked_by"] + 1)
        n["tool rows stamped with the call before (-1)"] += sum(1 for w in one["wrong"] if w["stamped"] == w["asked_by"] - 1)
        n["tool rows stamped otherwise"] += sum(1 for w in one["wrong"] if abs((w["stamped"] or 0) - w["asked_by"]) != 1)
        n["trips with a stamp off"] += bool(one["wrong"])
        n["trips ended by a cap at an early begin"] += bool(one["early_begin_cap"])
        n["model_call starts"] += one["starts"]
        n["replies in the seat's record"] += one["replies"]
        side = {0: "equal to", 1: "more than", -1: "fewer than"}[(one["starts"] > one["replies"]) - (one["starts"] < one["replies"])]
        n[f"trips whose model_call starts are {side} the seat's replies"] += 1
        usage = dict(one.get("usage") or {})
        if usage:
            n["codex trips writing a token_count row twice"] += bool(usage.pop("token_count rows written twice"))
            for key, value in usage.items():
                n[f"codex usage rows: {key}"] += value
        if one["wrong"]:
            lists["wrong"].append({"trip": one["trip"], "rows": one["wrong"]})
        if one["early_begin_cap"]:
            lists["early_begin_cap"].append({"trip": one["trip"], **one["early_begin_cap"]})
    return {"seats": {seat: dict(sorted(counts.items())) for seat, counts in sorted(seats.items())}, **lists}


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("results", type=Path, help="a folder above the trips (each a folder holding method/events.jsonl)")
    parser.add_argument("--json", type=Path, default=None, help="also write the counts and the lists here")
    args = parser.parse_args(argv)
    if not args.results.is_dir():
        parser.error(f"no such folder: {args.results}")
    found = [judge(trip) for trip in trips(args.results)]
    out = summary(found)
    for seat, counts in out["seats"].items():
        for key, value in counts.items():
            print(f"{seat}: {key}: {value}")
    print(f"trips skipped (not exactly one record of the seat): {len(out['skipped'])}")
    print("trips with a stamp off (trip: seq, tool, stamped, asked by reply):")
    for one in out["wrong"]:
        print("  " + one["trip"] + ": " + "; ".join(f"{w['seq']} {w['tool']} {w['stamped']} {w['asked_by']}" for w in one["rows"]))
    print("trips a cap ended at an early begin (trip: call, cap, tools not run):")
    for one in out["early_begin_cap"]:
        print(f"  {one['trip']}: {one['call']} {one['cap']} {', '.join(one['not_run'])}")
    if args.json is not None:
        args.json.write_text(json.dumps(out, indent=1, sort_keys=True) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
