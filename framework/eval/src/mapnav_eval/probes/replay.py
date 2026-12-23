"""Questions from the labels, asked of a vision tool (hm_rd Stage 0's ``replay_jev``, generalised).

``questions`` turns label rows (``labels.label_frames``) into the questions a tool is asked, each with its options
and its truth: per frame, the current target in its phase (``mode`` "current") and, with ``mode`` "probes", the
previous and next targets in search too (truth mostly too_far / not_seen: the confusions that would wake a walker).
A question has a ``kind``: ``state`` (search: seen / not_seen / too_far; approach: approaching / reached / lost; a
destination is never offered too_far, so such a truth is kept with ``truth_offered`` false) or ``steer`` (ahead /
bear_left / bear_right), and a ``target``: what the tool is told the target is (``describe.describe``: the map's
words for it, cleaned of metric distances).

A question row holds its truth too; a tool is shown only ``asked(question)``, the keys in ``ASKED`` (its id, kind,
phase, options and target), and the frame's views. ``VisionTool`` is the seam: ``answer(asked, views) ->
ToolAnswer``. ``replay`` asks every question (at most ``max_checks``: a cost guard), appending one answer row per
question (the full question row and the answer) to ``answers.jsonl``, flushed row by row; it resumes: answered
question ids are skipped, and a last line a killed replay cut short is dropped. A tool that ``costs_money`` is
refused unless ``allow_paid``: a paid replay needs the owner's yes on ``estimate`` first. ``RecordedTool`` serves
recorded answers by question id (the tests, and a re-score of a replay already paid for).
"""
from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Mapping, Optional, Protocol, Sequence

from ..jsonl import jsonl_lines
from ..score.refusal import SpecRefused
from .describe import describe
from .labels import APPROACH_STATES, SEARCH_STATES, STEERS

DEFAULT_MAX_CHECKS = 400
OPTIONS = {("state", "search"): SEARCH_STATES, ("state", "approach"): APPROACH_STATES,
           ("steer", "search"): STEERS, ("steer", "approach"): STEERS}
ASKED = ("question_id", "kind", "phase", "options", "target")      # what a tool is shown of a question (an allowlist)


@dataclass(frozen=True)
class ToolAnswer:
    answer: Optional[str]
    model: Optional[str] = None
    elapsed_s: Optional[float] = None
    usage: Mapping = field(default_factory=dict)       # {"input_tokens", "output_tokens"} when the tool reports them
    error: Optional[str] = None


class VisionTool(Protocol):
    name: str
    costs_money: bool

    def answer(self, question: Mapping, views: Sequence[Mapping]) -> ToolAnswer: ...


def asked(question: Mapping) -> dict:
    """The part of a question a tool is shown (``ASKED``), as fresh copies: never its truth, distance or node."""
    return json.loads(json.dumps({k: question[k] for k in ASKED}))


def _truth(row: Mapping, kind: str, phase: str) -> Optional[str]:
    if kind == "state":
        return row["search_state"] if phase == "search" else row["approach_state"]
    return row["steer_route"] if phase == "search" else row["steer_target"]


def questions(rows: Sequence[Mapping], *, episode_id: str, mode: str = "current") -> List[dict]:
    """The questions of one episode's label rows (module docstring)."""
    if mode not in ("current", "probes"):
        raise SpecRefused("probe.mode", f"mode {mode!r} is not a question mode", "use 'current' or 'probes'")
    by_frame: Dict[int, List[Mapping]] = {}
    for r in rows:
        by_frame.setdefault(r["frame"], []).append(r)
    out = []
    for frame in sorted(by_frame):
        frs = sorted(by_frame[frame], key=lambda r: r["k"])
        cur = next((i for i, r in enumerate(frs) if r.get("current")), None)
        if cur is None:
            continue
        chosen = [(frs[cur], frs[cur]["phase"], "current")]
        if mode == "probes":
            chosen += [(frs[j], "search", "probe") for j in (cur - 1, cur + 1) if 0 <= j < len(frs)]
        for r, phase, role in chosen:
            j = frs.index(r)
            told = describe(r["kind"], r.get("label") or "", r.get("names") or (),
                            frs[j + 1].get("label") if j + 1 < len(frs) else None)
            for kind in ("state", "steer"):
                truth = _truth(r, kind, phase)
                options = OPTIONS[(kind, phase)]
                if kind == "state" and phase == "search" and r["kind"] == "destination":
                    options = tuple(o for o in options if o != "too_far")
                out.append({"question_id": f"{episode_id}:{frame:04d}:k{r['k']}:{phase}:{kind}",
                            "episode_id": episode_id, "frame": frame, "k": r["k"], "node_id": r["node_id"],
                            "target_kind": r["kind"], "phase": phase, "role": role, "kind": kind,
                            "options": list(options), "truth": truth, "truth_offered": truth in options,
                            "d_target_m": r["d_target_m"], "target": told["description"],
                            "dropped_distance_phrases": told["dropped_distance_phrases"]})
    return out


def estimate(qs: Sequence[Mapping], *, max_checks: int = DEFAULT_MAX_CHECKS, usd_per_check: Optional[float] = None
             ) -> dict:
    """What a replay would send: the number of checks (at most ``max_checks``) and, given a price per check, its cost
    in USD; no call is made."""
    n = min(len(qs), max(0, max_checks))
    return {"checks": n, "questions": len(qs), "usd": None if usd_per_check is None else round(n * usd_per_check, 4)}


def replay(qs: Sequence[Mapping], frames: Mapping[str, Mapping[int, Mapping]], tool: VisionTool, out: Path, *,
           max_checks: int = DEFAULT_MAX_CHECKS, allow_paid: bool = False) -> dict:
    """Ask ``tool`` every question not answered yet in ``out/answers.jsonl``; ``frames``: {episode id: {frame index:
    its frame row (with ``views``)}}."""
    if getattr(tool, "costs_money", True) and not allow_paid:
        raise SpecRefused("probe.paid", f"tool {getattr(tool, 'name', tool)!r} costs money per answer",
                          "show the owner replay.estimate first, then pass allow_paid=True with their yes")
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    answers = out / "answers.jsonl"
    done = {r["question_id"] for r in read_answers(answers)}
    _drop_cut_line(answers)
    todo = [q for q in qs if q["question_id"] not in done][:max(0, max_checks)]
    errors = 0
    with answers.open("a", encoding="utf-8") as handle:
        for q in todo:
            got = tool.answer(asked(q), frames[q["episode_id"]][q["frame"]]["views"])
            errors += got.error is not None
            handle.write(json.dumps({**q, "answer": got.answer, "model": got.model, "elapsed_s": got.elapsed_s,
                                     "usage": dict(got.usage), "error": got.error, "tool": tool.name}) + "\n")
            handle.flush()                     # an answer paid for is on disk before the next is asked
    return {"asked": len(todo), "errors": errors, "already_done": len(done)}


def _drop_cut_line(path: Path) -> None:
    """Truncate a file to its last newline, so a row appended next does not join a line a killed replay cut short."""
    if path.exists():
        data = path.read_bytes()
        if data and not data.endswith(b"\n"):
            path.write_bytes(data[:data.rfind(b"\n") + 1])


def read_answers(path) -> List[dict]:
    """The rows of an answers.jsonl ([] when missing). A last line cut short (a killed replay) is dropped; a bad line
    before it is refused (ValueError, naming the path and line), never read as unanswered."""
    path = Path(path)
    if not path.exists():
        return []
    lines = [(n, line) for n, line in enumerate(jsonl_lines(path.read_text(encoding="utf-8")), 1) if line.strip()]
    rows = []
    for i, (n, line) in enumerate(lines):
        try:
            row = json.loads(line)
        except ValueError:
            if i == len(lines) - 1:
                break
            raise ValueError(f"{path}:{n}: not JSON") from None
        if not isinstance(row, dict) or "question_id" not in row:
            raise ValueError(f"{path}:{n}: not an answer row")
        rows.append(row)
    return rows


class RecordedTool:
    """A tool that serves recorded answers ({question id: answer or ToolAnswer}); a question it has no answer for is
    an error row, never a guess."""
    costs_money = False

    def __init__(self, answers: Mapping[str, object], name: str = "recorded"):
        self.name, self._answers = name, dict(answers)

    @classmethod
    def from_answers_file(cls, path, name: str = "recorded") -> "RecordedTool":
        rows = read_answers(path)
        return cls({r["question_id"]: ToolAnswer(r.get("answer"), r.get("model"), r.get("elapsed_s"),
                                                 r.get("usage") or {}, r.get("error")) for r in rows}, name)

    def answer(self, question: Mapping, views: Sequence[Mapping]) -> ToolAnswer:
        got = self._answers.get(question["question_id"])
        if got is None:
            return ToolAnswer(None, error="no recorded answer")
        return got if isinstance(got, ToolAnswer) else ToolAnswer(str(got))
