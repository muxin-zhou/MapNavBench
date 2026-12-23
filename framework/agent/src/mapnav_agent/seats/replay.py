"""The replay seat: a run's recorded replies served again, offline, through the same session, record and ledger code.

``ReplayGateway(recorded=<a gateway's trip folder>)`` answers its N-th call with the N-th recorded call
(``calls/NNNN/``): its reply text, its session id, its tokens and its cost, and a recorded failure as the same
GatewayError kind. Before it answers, it checks that the prompt it is sent is the recorded one (its sha256,
``prompt_sha256`` of the recorded usage): a harness that now asks something else is refused with kind ``replay``
(REPLAY_DIVERGED), since a recorded reply to another prompt would be a fabricated answer. A recorded run whose calls
are used up is refused the same way (REPLAY_EXHAUSTED). Both refusals are deterministic, so ``loop.call_model`` never
asks them again (``gateways.NOT_RETRIED_KINDS``), and a refused call does not move the cursor: the record stays whole.
Each replayed call's usage says what it replays (``replay``: {of: the recorded call's index, checked: whether its
prompt was checked}; records written before ``prompt_sha256`` existed replay unchecked) and keeps the recorded cost as
``cost_usd`` with ``cost_source`` "replay", so a replay's ledger never reads as spend.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path

from ..gateways.base import CALLS_DIR, REPLAY_KIND, TEXT_SEPARATOR, GatewayError, Invocation, Part, SessionGateway

REPLAY_COST_SOURCE = "replay"
TOKEN_KEYS = ("input_tokens", "cache_read_tokens", "cache_write_tokens", "output_tokens", "reasoning_tokens",
              "context_tokens")


def recorded_calls(trip_dir: str | Path) -> list[dict]:
    """The recorded calls of a gateway's trip folder, in call order: {index, reply, usage, error_kind, error}."""
    calls_dir = Path(trip_dir) / CALLS_DIR
    if not calls_dir.is_dir():
        raise GatewayError(f"REPLAY_NO_RECORD: {calls_dir} holds no recorded calls; give the folder a gateway "
                           f"recorded into (its calls/NNNN/)", kind="config")
    out = []
    for call in sorted(p for p in calls_dir.iterdir() if p.is_dir() and p.name.isdigit()):
        invocation = json.loads((call / "invocation.json").read_text(encoding="utf-8"))
        out.append({"index": int(call.name), "reply": (call / "reply.txt").read_text(encoding="utf-8"),
                    "usage": invocation.get("usage") or {}, "error_kind": invocation.get("error_kind"),
                    "error": invocation.get("error")})
    return out


class ReplayGateway(SessionGateway):
    backend = "replay"
    keeps_block_order = True        # it sends nothing; it keeps whatever order the harness gives

    def __init__(self, *, recorded: str | Path, model: str = "replay", effort: str = "none", trip_dir, **kwargs):
        super().__init__(model=model, effort=effort, trip_dir=trip_dir, **kwargs)
        self.recorded = Path(recorded)
        self._replies = recorded_calls(self.recorded)
        self._next = 0
        self.checked: list[bool] = []
        self._replaying: dict | None = None     # the call _invoke just served ({of, checked}), for its usage

    def _image(self, path) -> Path:     # the recorded pictures need not exist where the replay runs
        return Path(path)

    def _invoke(self, parts: list[Part], resume_id: str | None) -> Invocation:
        self._replaying = None
        if self._next >= len(self._replies):
            raise GatewayError(f"REPLAY_EXHAUSTED: the record {self.recorded} holds {len(self._replies)} calls and "
                               f"this run asks call {self._next + 1}; the harness now runs longer than the "
                               f"recorded run", kind=REPLAY_KIND)
        call = self._replies[self._next]
        prompt = TEXT_SEPARATOR.join(value for kind, value in parts if kind == "text")
        expected = call["usage"].get("prompt_sha256")
        if expected is not None and hashlib.sha256(prompt.encode("utf-8")).hexdigest() != expected:
            raise GatewayError(f"REPLAY_DIVERGED: call {call['index']} of {self.recorded} answered another prompt "
                               f"(its sha256 {expected[:12]}...); the harness asks something else now, so the "
                               f"recorded reply is not its answer", kind=REPLAY_KIND)
        self._next += 1                          # only a call the record answers moves on
        self.checked.append(expected is not None)
        self._replaying = {"of": call["index"], "checked": expected is not None}
        usage = call["usage"]
        session = usage.get("session_id") or resume_id or f"replay-{call['index']}"
        if call["error_kind"]:
            return Invocation(None, None, error=call["error"] or "recorded failure", error_kind=call["error_kind"],
                              argv=["<replay>", str(call["index"])], returncode=1)
        return Invocation(raw_text=call["reply"], session_id=session,
                          tokens={key: usage.get(key) for key in TOKEN_KEYS}, cost_usd=usage.get("cost_usd"),
                          model_reported=usage.get("model_reported"), argv=["<replay>", str(call["index"])],
                          returncode=0)

    def _usage(self, inv: Invocation, **kwargs) -> dict:
        usage = super()._usage(inv, **kwargs)
        if self._replaying is not None:
            usage["replay"] = dict(self._replaying)
            if usage.get("cost_usd") is not None:
                usage["cost_source"] = REPLAY_COST_SOURCE
        return usage
