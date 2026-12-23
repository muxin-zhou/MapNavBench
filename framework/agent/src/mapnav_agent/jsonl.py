"""The lines of a JSON-lines text, split at "\\n" and nowhere else (MAINTAINING 3.18).

A JSON-lines writer (``json.dumps(row, ensure_ascii=False) + "\\n"``) keeps a model's text as it came, so U+2028,
U+2029 and U+0085 stand raw inside a row's strings. ``str.splitlines()`` splits at those too (and at U+000B, U+000C,
U+001C to U+001E and a lone "\\r"), which cuts such a row in two; every reader of a JSON-lines file or stream in our
code splits with ``jsonl_lines`` instead. This is the method side's copy (the agent core and the harnesses; they
may not import the evaluator); ``mapnav_eval.jsonl`` holds the evaluation side's, for mapnav_eval, the runner
and the scripts. ``tests/test_jsonl_lines.py`` holds the two functions equal and finds every ``splitlines()``
whose pieces reach ``json.loads``.
"""
from __future__ import annotations

from typing import AnyStr, List


def jsonl_lines(text: AnyStr) -> List[AnyStr]:
    """``text`` (str or bytes) split at "\\n" only, as ``str.splitlines()`` splits a file of "\\n" or "\\r\\n" line
    ends: the empty piece after a last "\\n" is dropped and a "\\r" that ends a piece (a "\\r\\n" line end) is dropped
    with it. Blank lines are kept; each reader skips them as it did."""
    newline, cr = ("\n", "\r") if isinstance(text, str) else (b"\n", b"\r")
    lines = text.split(newline)
    if lines[-1] == text[:0]:
        lines.pop()
    return [line[:-1] if line.endswith(cr) else line for line in lines]
