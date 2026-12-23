"""``SpecRefused``: a scoring input the scorer will not read (a goal tree, an area's scoring settings), refused with a
short code, the problem and the fix. Like every scoring refusal, it is not an episode outcome: the episode is not scored
until the input is fixed (``cli.REFUSALS``)."""
from __future__ import annotations


class SpecRefused(ValueError):
    """A scoring input refused: ``code`` (short, stable, for tests and logs), ``problem`` and ``fix`` in words."""

    def __init__(self, code: str, problem: str, fix: str):
        self.code, self.problem, self.fix = code, problem, fix
        super().__init__(f"{code}: {problem}; fix: {fix}")
