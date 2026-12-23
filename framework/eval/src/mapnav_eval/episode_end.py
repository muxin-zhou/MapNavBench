"""How an episode ends: the episode-end exceptions and THE failure classifier. No dependencies on the rest of the
harness, so any process can import it (``mapnav_eval.sim`` re-exports the exceptions).

    raise EpisodeEnded("rescue_limit", rescues=3, info={"t": 41.2, "during": "walk", "report": {...}})

- ``EpisodeEnded``: the simulator ended the episode whatever the method does. ``end_reason`` is the record's
  ``outcome.end_reason`` (``END_RESCUE_LIMIT``: the ``max_rescues``-th rescue; ``END_OUT_OF_AREA``: more than the
  margin past the area frame; "budget:walk_m" / "budget:sim_time": an episode cap of the run config); ``rescues`` the
  episode's rescue total; ``info`` a dict (sim time ``t``, ``during``, the ``report`` of the primitive that ended it).
  Every later call of the episode raises again until the next reset. It survives the simulator socket (``as_dict`` /
  ``from_dict``) and pickling.
- ``SpawnFailed`` / ``SpawnDrift``: the robot could not be put standing at the start (class D).
- ``ProviderUnavailable``: the method's model provider failed its call itself (an invalid login or one past its usage
  or rate limit, an outage), as the model's client reported it (class D; the runner observes it in the method's records
  and classifies it with ``failure_record``).
- ``failure_class_of(exc, trace_dir=..., truth_dir=...)``: ``(failure_class, evidence)`` for the record's
  ``failure_class`` and ``failure``, of an exception; ``failure_record(kind, ...)``: the same for a failure its caller
  observed (the runner's run statuses); ``check_d_evidence`` is the rule ``score.pairing.pair_records`` applies to
  class-D records.
"""
from __future__ import annotations

from typing import Optional

END_RESCUE_LIMIT = "rescue_limit"
END_OUT_OF_AREA = "out_of_area"          # owner decision 2026-10-14: > 20 m past the area frame (eval-side detection)


class EpisodeEnded(RuntimeError):
    """The simulator ended the episode, whatever the method does: record ``end_reason`` and stop."""

    def __init__(self, end_reason: str = "ended", rescues: int = 0, info: Optional[dict] = None, msg: str = ""):
        self.end_reason = str(end_reason)
        self.rescues = int(rescues or 0)
        self.info = {**dict(info or {}), "rescues": self.rescues}
        self.msg = str(msg or "")
        super().__init__(self.msg or f"episode ended: {self.end_reason} ({self.rescues} rescues)")

    @property
    def reason(self) -> str:
        return self.end_reason

    @property
    def report(self) -> Optional[dict]:
        return self.info.get("report")

    def as_dict(self) -> dict:
        return {"end_reason": self.end_reason, "rescues": self.rescues, "info": dict(self.info), "msg": self.msg}

    @classmethod
    def from_dict(cls, d: dict) -> "EpisodeEnded":
        return cls(d.get("end_reason") or "ended", int(d.get("rescues") or (d.get("info") or {}).get("rescues") or 0),
                   d.get("info"), d.get("msg") or "")

    def __reduce__(self):
        return (type(self), (self.end_reason, self.rescues, self.info, self.msg))


class SpawnFailed(RuntimeError):
    """The robot could not be put standing at the start (no standable surface under it, or the stance check after
    settling failed: trunk height, tilt, the surface below, an overlap): a class-D INFRASTRUCTURE failure. The episode is
    never run; ``info`` holds the spawn plan (every candidate surface) and the checks (``mapnav_eval.sim.spawn``)."""
    failure_class = "D"

    def __init__(self, msg: str = "", info: Optional[dict] = None):
        self.msg = str(msg or "spawn failed")
        self.info = dict(info or {})
        super().__init__(self.msg)

    drift = False

    def as_dict(self) -> dict:
        return {"msg": self.msg, "failure_class": self.failure_class, "info": self.info, "drift": self.drift}

    @classmethod
    def from_dict(cls, d: dict) -> "SpawnFailed":
        return (SpawnDrift if d.get("drift") else SpawnFailed)(d.get("msg") or "", d.get("info"))

    def __reduce__(self):
        return (type(self), (self.msg, self.info))


class SpawnDrift(SpawnFailed):
    """A start that PASSED the spawn pre-check (``mapnav_eval.spawn_precheck``) failed at run time: the stage or the
    spawn code changed since the pre-check. Stop the batch and re-run the pre-check."""
    drift = True


class ProviderUnavailable(RuntimeError):
    """The method's model provider failed one of its calls itself: a login that is invalid, has no access or is past
    its usage or rate limit, or the provider's outage (the Claude CLI's ``api_error_status`` 401, 403, 429, 5xx, 529:
    ``mapnav_agent.gateways.PROVIDER_FAILURE_STATUSES``). A class-D INFRASTRUCTURE failure (owner, 2026-10-22: "okay"):
    the episode counts for no method and may be re-run once. A usage-policy refusal by the provider is not one (it
    carries no status, and the same text is refused again): it stays the method's failure, class C. The runner
    observes it in the method's own records (its result and the failed call's record, never a text) and classifies it
    with ``failure_record``; a process that catches such a failure itself may raise this."""
    failure_class = "D"


# ------------------------------------------------------------------------------------------------- failure classes
# Exception types are matched by their EXACT harness class (module and name), never by isinstance: a method's own
# subclass, or a method exception wrapping a harness one, is class C. The names are data, so nothing here imports the
# rest of the harness.
D_TYPES = {                                    # qualified harness class -> the name the record keeps in failure.type
    "mapnav_eval.episode_end.SpawnFailed": "SpawnFailed",
    "mapnav_eval.episode_end.SpawnDrift": "SpawnDrift",
    "mapnav_eval.sim.client.SimCrashed": "SimCrashed",
    "mapnav_eval.episode_end.ProviderUnavailable": "ProviderUnavailable",
}
D_FAILURE_TYPES = tuple(D_TYPES.values())     # = the record schema's $defs.d_failure_type
OUTCOME_TYPES = ("mapnav_eval.episode_end.EpisodeEnded",)
SCORING_REFUSALS = ("mapnav_eval.score.episode.BandRasterError", "mapnav_eval.score.episode.AreaRuleError",
                    "mapnav_eval.score.episode.FrozenReferenceError", "mapnav_eval.score.episode.TruthSourceError",
                    "mapnav_eval.score.episode.GoalIneligibleError", "mapnav_eval.score.pairing.PairingRefused")
EVIDENCE_KEYS = ("type", "problems", "message", "trace_file", "trace_sha256")


def qualified_type(exc: BaseException) -> str:
    return f"{type(exc).__module__}.{type(exc).__qualname__}"


def _problems(exc) -> list:
    p = getattr(exc, "problems", None)
    return [str(x) for x in p] if isinstance(p, (list, tuple)) else []


def _is_sha256(s) -> bool:
    return isinstance(s, str) and len(s) == 64 and all(c in "0123456789abcdef" for c in s)


def check_d_evidence(failure) -> Optional[str]:
    """Why a class-D record's ``failure`` evidence is not acceptable (None: acceptable): no evidence, a key missing, a
    type not on the D list, or no trace file with its sha256. ``score.pairing.pair_records`` refuses such records."""
    if not isinstance(failure, dict):
        return "no failure evidence"
    missing = [k for k in EVIDENCE_KEYS if k not in failure]
    if missing:
        return f"failure evidence lacks {missing}"
    if failure["type"] not in D_FAILURE_TYPES:
        return f"failure.type {failure['type']!r} is not on the class-D list {list(D_FAILURE_TYPES)}"
    if not (isinstance(failure["trace_file"], str) and failure["trace_file"]) or not _is_sha256(failure["trace_sha256"]):
        return "no trace file with its sha256"
    return None


def _evidence(kind: str, problems, message: str, trace_file=None) -> dict:
    """The record's ``failure`` evidence (``EVIDENCE_KEYS``); a trace file is kept only when it is there, with its
    sha256."""
    import hashlib
    from pathlib import Path
    trace = None if trace_file is None else Path(trace_file)
    sha = hashlib.sha256(trace.read_bytes()).hexdigest() if trace is not None and trace.is_file() else None
    return {"type": kind, "problems": [str(p) for p in problems], "message": str(message)[:4000],
            "trace_file": None if sha is None else str(trace), "trace_sha256": sha}


def failure_record(kind: str, *, problems=(), message: str = "", trace_file=None):
    """``(failure_class, evidence)`` of a failure its caller observed rather than caught (the runner: a simulator server
    that died, a method it had to stop or that failed): class "D" exactly when ``kind`` is on the D list
    (``D_FAILURE_TYPES``, the types ``failure_class_of`` makes class D), "C" otherwise. ``trace_file`` is a log the
    caller kept (the server's, the method's console); the evidence holds it with its sha256 when it exists."""
    return ("D" if kind in D_FAILURE_TYPES else "C"), _evidence(kind, problems, message, trace_file)


def _unique(d, stem: str, ext: str):
    from pathlib import Path
    d = Path(d)
    d.mkdir(parents=True, exist_ok=True)
    p, i = d / f"{stem}{ext}", 2
    while p.exists():
        p, i = d / f"{stem}_{i}{ext}", i + 1
    return p


def failure_class_of(exc: BaseException, *, trace_dir=None, truth_dir=None):
    """The classifier of an exception that ended an episode: ``(failure_class, evidence)``. A failure that reaches its
    caller as a run status, not an exception (the runner's ``scoring.failure_of``), is classified by
    ``failure_record``, with the same D list and evidence.

    Class D (the episode counts for NO design and may be re-run once) comes only from the listed harness exception
    types, never from a judgement: ``SpawnFailed`` and ``SpawnDrift`` (the episode never ran), ``SimCrashed`` (the
    simulator server exited before it was ready, or the connection to it was lost during the episode), and
    ``ProviderUnavailable`` (the method's model provider failed its call itself).
    - ``(None, None)``: not a failure but a scored outcome: ``EpisodeEnded`` (rescue limit, out of area, an episode cap).
      The end reason goes into the record.
    - re-raised, no record: the scoring and pairing refusals (``SCORING_REFUSALS``: they block the table until the
      scoring is fixed and never make an episode lost) and any ``BaseException`` that is not an ``Exception``
      (KeyboardInterrupt, SystemExit).
    - "C": everything else: an exception a method raised or wrapped, a ``SimError`` error reply from a live server,
      ``SimRefused`` (a refused server configuration), ...

    ``evidence`` (the record's ``failure``) = {"type": the class name, "problems", "message", "trace_file",
    "trace_sha256"}. With ``trace_dir`` the traceback is written there (``failure_trace.txt``) and hashed; class D needs
    it (the schema and ``pair_records`` refuse a D record without it). With ``truth_dir`` the evidence and the
    exception's details (e.g. ``SimCrashed``: exit status, server log) also go to ``episode_failure.json`` there."""
    import json
    import time
    import traceback
    q = qualified_type(exc)
    if not isinstance(exc, Exception) or q in SCORING_REFUSALS:
        raise exc                                    # not an episode outcome: no record
    if q in OUTCOME_TYPES:
        return None, None                            # a scored outcome (the end reason goes into the record)
    fc = "D" if q in D_TYPES else "C"
    problems = _problems(exc)
    trace = None
    if trace_dir is not None:
        trace = _unique(trace_dir, "failure_trace", ".txt").resolve()
        trace.write_text(f"mapnav_eval failure trace (failure_class_of)\nfailure_class: {fc}\ntype: {q}\n"
                         f"problems: {json.dumps(problems)}\n\n"
                         + "".join(traceback.format_exception(type(exc), exc, exc.__traceback__)))
    evidence = _evidence(type(exc).__name__, problems, str(exc), trace)
    if truth_dir is not None:
        details = exc.as_dict() if callable(getattr(exc, "as_dict", None)) else None
        p = _unique(truth_dir, "episode_failure", ".json")
        p.write_text(json.dumps({"schema_version": "mapnav-failure-1", "t": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
                                 "failure_class": fc, "qualified_type": q, "failure": evidence, "details": details},
                                indent=1, default=str) + "\n")
    return fc, evidence
