"""The channel checks every harness's golden test runs (mapnav_agent.channels, owner decision R9 a): over the golden
trips, the channels each role was sent must EQUAL its declaration in the contract (``Role.sees``), both ways, and
what a call shows must carry its channel.

- ``Observed`` collects, per role, the channels its calls carried: each frontier call's ``model_call`` start row
  (``events.jsonl``), each blocked-check request body (``config.blocked_check_channels``) and any decision model's
  own records a harness adds (``add``).
- ``declaration_problems(contract, observed, allowlist)``: a channel sent but not declared (the runtime check refuses
  it first: this is the net under it), a declaration entry no golden call rendered (declared but never shown), and an
  allowlist entry that is not needed or not a declaration entry. The allowlist names, per role, the entries only paths
  the goldens do not reach show, each with its reason; the harness covers each with a unit test that renders it.
- ``trace_problems(calls_dir, traces)``: content traces of a gateway's call records. A trace is a channel base and the
  texts (or picture paths) only that channel shows; a call whose prompt or pictures hold one must carry a channel of
  that base. This catches a piece inserted without its tag (``fixed``, a plain f-string), which the runtime check
  cannot see.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Iterable, Mapping, Sequence

from ..channels import covers, split, unrendered
from ..config import blocked_check_channels
from ..jsonl import jsonl_lines

CALL_CHANNELS = "channels.json"


class Observed:
    """The channels each role's calls carried, over every golden trip."""

    def __init__(self):
        self.by_role: dict[str, set] = {}
        self.calls: dict[str, int] = {}

    def add(self, role: str, channels: Iterable[str]) -> None:
        self.by_role.setdefault(role, set()).update(channels)
        self.calls[role] = self.calls.get(role, 0) + 1

    def add_events(self, events_path: Path) -> None:
        """Every model_call start row of a trip's events (a row without ``channels`` is a problem: AssertionError)."""
        for line in jsonl_lines(Path(events_path).read_text(encoding="utf-8")):
            row = json.loads(line) if line.strip() else {}
            if row.get("kind") == "model_call" and row.get("phase") == "start":
                if "channels" not in row["data"]:
                    raise AssertionError(f"{events_path}: model_call start row {row['seq']} records no channels")
                self.add(row["role"], row["data"]["channels"])

    def add_blocked_checks(self, bodies: Iterable[Mapping], role: str = "blocked_check") -> None:
        for body in bodies:
            self.add(role, blocked_check_channels(body))


def declaration_problems(contract, observed: Observed,
                         allowlist: Mapping[str, Mapping[str, str]] | None = None) -> list[str]:
    """What breaks "each role's declaration equals what its golden calls were sent" (module text)."""
    allowlist = {role: dict(entries) for role, entries in (allowlist or {}).items()}
    problems = []
    roles = {role.name: role for role in contract.roles}
    for name in sorted(set(observed.by_role) - set(roles)):
        problems.append(f"calls of role {name!r}, which the contract does not declare")
    for name, role in roles.items():
        sent = observed.by_role.get(name, set())
        allowed = allowlist.pop(name, {})
        for channel in sorted(sent):
            if not covers(role.sees, channel):
                problems.append(f"{name}: sent {channel!r}, which its declaration {list(role.sees)} does not name")
        never = unrendered(role.sees, sent)
        for entry in never:
            if entry not in allowed:
                problems.append(f"{name}: declares {entry!r}, which no golden call rendered (a false cell, or a path "
                                f"the goldens miss: allowlist it with its reason and a unit test that renders it)")
        for entry, reason in allowed.items():
            if entry not in role.sees:
                problems.append(f"{name}: the allowlist names {entry!r}, which its declaration does not")
            elif entry not in never:
                problems.append(f"{name}: the allowlist names {entry!r}, but the goldens render it: drop it")
            if not str(reason).strip():
                problems.append(f"{name}: the allowlist entry {entry!r} gives no reason")
    for name in sorted(allowlist):
        problems.append(f"the allowlist names role {name!r}, which the contract does not declare")
    return problems


def call_records(calls_dir: Path) -> list[dict]:
    """Each call of a gateway's records: {name, prompt, images (the sent picture paths), channels}."""
    out = []
    for call in sorted(p for p in Path(calls_dir).iterdir() if p.is_dir()):
        request = json.loads((call / "request.json").read_text(encoding="utf-8"))
        recorded = json.loads((call / CALL_CHANNELS).read_text(encoding="utf-8"))
        out.append({"name": call.name, "prompt": (call / "prompt.txt").read_text(encoding="utf-8"),
                    "images": [str(p) for p in request.get("sent_image_paths") or ()],
                    "channels": recorded.get("channels")})
    return out


def trace_problems(calls_dir: Path, traces: Mapping[str, Sequence[str]], *, label: str = "",
                   matched: set | None = None) -> list[str]:
    """For each trace (channel base -> texts or picture paths only that channel shows; blank ones are ignored), every
    call whose prompt or pictures hold one must carry a channel of that base; a call with no recorded channels is a
    problem too. A trace that matches no call proves nothing: refused, unless ``matched`` is given, which collects
    the bases that matched (the caller checks them over all its trips)."""
    problems, hit_bases = [], set()
    for call in call_records(calls_dir):
        where = f"{label}{call['name']}"
        if call["channels"] is None:
            problems.append(f"{where}: no channels recorded")
            continue
        bases = {split(c)[0] for c in call["channels"]}
        for base, needles in traces.items():
            hits = [n for n in needles if n.strip() and (n in call["prompt"] or n in call["images"])]
            if hits:
                hit_bases.add(base)
                if base not in bases:
                    problems.append(f"{where}: shows {hits[0][:60]!r} without a {base} channel ({call['channels']})")
    if matched is not None:
        matched |= hit_bases
    else:
        problems += [f"{label}trace {base!r} matched no call" for base in traces if base not in hit_bases]
    return problems


__all__ = ["CALL_CHANNELS", "Observed", "call_records", "declaration_problems", "trace_problems", "trip_start_x"]


def trip_start_x(events_path: Path) -> dict:
    """The harness's own extras of a trip's trip_start row (its request, map, start pose, ...)."""
    first = jsonl_lines(Path(events_path).read_text(encoding="utf-8"))[0]
    return dict(json.loads(first).get("x") or {})
