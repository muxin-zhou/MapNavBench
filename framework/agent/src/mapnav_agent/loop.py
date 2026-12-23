"""What the three trips share around their own loops: the exception that ends a trip with its termination, the executor
step and the model call whose failures end a trip, the reading of what ended a trip's loop, and the writing of the
result with the one arrival event of a declared arrival. The terminations a failed trip's result holds, the result file
and the arrival event's kind are ``protocol``'s (the evaluation side reads them).

The failure policy every trip keeps:
- an executor call goes through ``execute``: its exception ends the trip (the simulator's end of the episode as
  EPISODE_ENDED, the shared ledger's refusal under the harness's budget termination, any other as EXECUTION_ERROR);
- a model call goes through ``call_model``: a GatewayError is handed to the harness to record and the call is made again,
  as many times as the harness's retries allow (every harness: ``gateways.GATEWAY_RETRIES``); the last
  failure ends the trip GATEWAY_ERROR, and so does at once a call the gateway refused for the session's image bound
  (``gateways.IMAGE_BOUND_KIND``) or the model's provider refused for its usage policy (``gateways.REFUSAL_KIND``):
  both would be refused again, or one the provider failed for its login (``gateways.PROVIDER_ACCOUNT_KIND``: an invalid
  login or one past its limit, which does not recover within a trip), or a replay seat's refusal
  (``gateways.REPLAY_KIND``: a deterministic divergence from the record) (``gateways.NOT_RETRIED_KINDS``); any other
  exception is never retried;
- the trip's outer handler catches ``TRIP_ENDINGS`` and reads the exception with ``trip_ending``: a TripEnd ends the
  trip with its own termination, KeyboardInterrupt as INTERRUPTED, a GatewayError outside a retried call as
  GATEWAY_ERROR, anything else (a bug) as ERROR; then the trip closes its parts and writes its result with
  ``write_result``, which also writes the ARRIVAL_DECLARED event of a declared arrival: every trip's end passes through
  it, so every harness writes exactly one such event per declared arrival and none otherwise.

``TripEnd`` is a BaseException: a trip raises it from callbacks inside its components (a budgeted gateway, say), and
it must pass through their ``except Exception`` handlers.
"""
from __future__ import annotations

from pathlib import Path
import traceback
from typing import Any, Callable, Mapping

from .events import MODEL_CALL_ATTEMPT
from .gateways import NOT_RETRIED_KINDS, GatewayError
from .protocol import ARRIVAL_DECLARED, EPISODE_ENDED, ERROR, EXECUTION_ERROR, GATEWAY_ERROR, INTERRUPTED, RESULT_FILE
from mapnav_toolkit.records import write_json
from mapnav_toolkit.runtime import BudgetExceeded

# Executor actions in a row that ended in an error before the trip ends EXECUTION_ERROR (a harness's steps or legs).
MAX_CONSECUTIVE_FAILED_ACTIONS = 2


class TripEnd(BaseException):
    """Ends a trip with its termination and the details its result records."""

    def __init__(self, termination: str, **details):
        super().__init__(termination)
        self.termination, self.details = termination, details


# What a trip's outer handler catches and reads with trip_ending (SystemExit and the like pass).
TRIP_ENDINGS = (TripEnd, KeyboardInterrupt, Exception)


def error_of(exc: BaseException) -> dict:
    """An exception as a trip records it: its type and message."""
    return {"type": type(exc).__name__, "message": str(exc)}


def gateway_error_of(exc: GatewayError) -> dict:
    """A failed gateway call as a trip records it: its type and message, its kind and its call record (None when no
    call was made), and, only when its client reported one, the provider's own error (``provider``:
    ``GatewayError.provider``), from which the runner reads a provider failure (class D)."""
    provider = getattr(exc, "provider", None)
    return {**error_of(exc), "kind": exc.kind, "record_path": exc.record_path,
            **({"provider": dict(provider)} if provider else {})}


def episode_ended_of(exc: BaseException) -> dict | None:
    """The simulator's end of the episode as a trip records it, {"end_reason", "rescues", "info"}, when `exc` is the
    simulator's EpisodeEnded (its exact class, as the evaluation side's failure classifier matches it: a subclass or a
    class of that name is not); else None. The simulator's client API is imported here, at an executor's failure, not
    with this module: the runner and a harness's describe and budgets commands import this module without the
    evaluation package."""
    from mapnav_eval.sim.api import EpisodeEnded
    if type(exc) is not EpisodeEnded:
        return None
    return {"end_reason": exc.end_reason, "rescues": exc.rescues, "info": dict(exc.info)}


def execute(call: Callable, *args, budget_termination: str = "execution_budget",
            describe: Callable[[BaseException], dict] = error_of, events: Any = None, ledger: Any = None,
            stop_id: int | None | Callable[[], int | None] = None) -> Any:
    """An executor call. Its exception ends the trip: the simulator's end of the episode (``episode_ended_of``) as
    EPISODE_ENDED with the end reason, rescues and info in the details; the shared run ledger's refusal
    (runtime.BudgetExceeded, matched by type) as `budget_termination`; any other as EXECUTION_ERROR. The last two
    hold the described error with its traceback.

    ``events`` and ``ledger`` (the trip's event log and run ledger; ``stop_id`` its stop, a value or a callable read
    at the refusal): a refusal that is a benchmark cap (``ledger_cap``: model calls, cost, wall time, walk) writes its
    ``limit`` row first (``events.ended_by_limit``, effect ended_trip), wherever the cap is first reached: a capture,
    a leg, a turn or a model call's charge. Without both, no row is written (an offline test's executor)."""
    try:
        return call(*args)
    except Exception as exc:
        ended = episode_ended_of(exc)
        if ended is not None:
            raise TripEnd(EPISODE_ENDED, **ended)
        end = TripEnd(budget_termination if isinstance(exc, BudgetExceeded) else EXECUTION_ERROR,
                      error={**describe(exc), "traceback": traceback.format_exc()})
        cap = ledger_cap(ledger, end) if events is not None else None
        if cap is None:
            raise end
        from .events import ended_by_limit
        raise ended_by_limit(events, stop_id() if callable(stop_id) else stop_id, **cap, termination=end.termination,
                             **end.details) from None


# Every model call of a trip is charged on the trip's run ledger (mapnav_toolkit.runtime.Ledger): the frontier calls
# (events.RecordedGateway) and the decision-model calls (the blocked check, hm_rd's step check). The caps then count
# them all (max_model_calls) and stop a trip before its next call once the priced calls' sum has reached max_cost_usd;
# an unpriced call is a recorded gap (the ledger's calls_without_cost), never a stop.
LEDGER_USAGE_KEYS = ("input_tokens", "output_tokens", "total_tokens", "cost_usd")


def charge_model_call(ledger: Any, stage: str, *, events: Any = None, stop_id: int | None = None,
                      within: str | None = None) -> None:
    """Before a model call: the ledger counts it and checks every cap first; a cap reached ends the trip with the
    ledger's budget termination (``execute``: TripEnd("execution_budget")), before anything is sent, after its
    ``limit`` row when the trip's event log is given (``events``, at ``stop_id``). ``within``: the stage whose call is
    open while this one is made (a tool that asks a model while the call that asked for the tool is open; the ledger's
    ``before_model_attempt``)."""
    if ledger is not None:
        charge = (ledger.before_model_attempt if within is None
                  else lambda stage, attempt: ledger.before_model_attempt(stage, attempt, within=within))
        execute(charge, stage, 0, events=events, ledger=ledger, stop_id=stop_id)


# The benchmark caps a run ledger's refusal names (runtime.BudgetExceeded's reason): (the cap, the summary value).
# The walk cap has two, when the ledger has a distance limit (a walk cap given as a number; the runner gives it null,
# and the simulator ends its trips at it): "distance_limit" (the odometry passed it) and "distance_reservation" (the
# next step would pass it, refused before it is walked: the way the ledger's limit is almost always reached, since
# every walk reserves its commanded distance first); the limit row's value is then the walk so far, below the limit.
LEDGER_CAPS = {"model_call_limit": ("max_model_calls", "max_model_calls"),
               "cost_threshold": ("max_cost_usd", "max_cost_usd"),
               "wall_time_limit": ("max_wall_s", "max_wall_s"),
               "distance_limit": ("max_walk_m", "max_distance_m"),
               "distance_reservation": ("max_walk_m", "max_distance_m")}


def ledger_cap(ledger: Any, end: TripEnd) -> dict | None:
    """The cap a run ledger's refusal reached, as a ``limit`` row names it ({name, value, limit}: the cap's name, the
    ledger's value, the limit), from the TripEnd ``execute`` raised for it; None for any other refusal (an unknown
    usage, a finished run) or a TripEnd that is not a ledger refusal."""
    error = end.details.get("error") if isinstance(end.details, Mapping) else None
    if ledger is None or not isinstance(error, Mapping) or error.get("type") != BudgetExceeded.__name__:
        return None
    cap = LEDGER_CAPS.get(error.get("message"))
    if cap is None:
        return None
    name, field = cap
    summary = ledger.summary()
    value = {"max_model_calls": (summary.get("counts") or {}).get("model_calls"),
             "max_cost_usd": summary.get("known_cost_usd"), "max_wall_s": summary.get("elapsed_s"),
             "max_walk_m": summary.get("known_distance_m")}[name]
    limit = getattr(ledger.limits, field, None)
    if value is None or limit is None:
        return None
    return {"name": name, "value": value, "limit": limit}


def cancel_model_call(ledger: Any, stage: str) -> None:
    """A charged model call that was never sent (something raised between ``charge_model_call`` and the request): the
    ledger takes the charge back, so the trip's next call is charged normally."""
    if ledger is not None:
        ledger.cancel_model_attempt(stage, 0)


def record_model_call(ledger: Any, stage: str, usage: Mapping[str, Any] | None = None, *,
                      elapsed_s: float | None = None, error: str | None = None) -> None:
    """After a model call (ok or failed): its usage on the ledger (tokens and the list-equivalent cost; a missing cost
    is a gap). A cap the call itself passed stops the trip at the next call, never this one's reply."""
    if ledger is None:
        return
    usage = dict(usage or {})
    record = {"stage": stage, "attempt": 0, "usage": {k: usage.get(k) for k in LEDGER_USAGE_KEYS},
              "elapsed_s": elapsed_s, "error": error}
    try:
        ledger.record_model_attempt(record)
    except BudgetExceeded:
        pass


def call_model(call: Callable[[], Any], *, retries: int, on_failure: Callable[[GatewayError, dict], None],
               details: Mapping[str, Any] | None = None) -> Any:
    """A model call (one ask, or a harness's turn that asks): `call()`, made again after a GatewayError at most
    `retries` more times. Each failure is handed to the harness before anything else happens, `on_failure(exc,
    failure)`, failure being what its `gateway_error` event records: the attempt, whether it was the last, the traceback
    and the error (``gateway_error_of``). The last failure ends the trip: TripEnd(GATEWAY_ERROR) with `details` and the
    error. A call the gateway refused for the session's image bound (IMAGE_BOUND_KIND) or its model's provider refused
    for its usage policy (REFUSAL_KIND) is the last at once: made again it would be refused again, and a harness's turn
    made again may first resend paid calls (hm4 makes its whole stop again; a refusal's retry pays the whole prompt in a
    new session); so is one the provider failed for its login (PROVIDER_ACCOUNT_KIND) and a replay seat's refusal
    (REPLAY_KIND: the record answers no other prompt). Any other exception is not
    retried: it passes unchanged."""
    if retries < 0:
        raise ValueError(f"retries must be 0 or more, not {retries}")
    for attempt in range(retries + 1):
        token = MODEL_CALL_ATTEMPT.set((attempt, retries))     # the model_call end row of a failed ask records it
        try:
            return call()
        except GatewayError as exc:
            final = attempt == retries or exc.kind in NOT_RETRIED_KINDS
            on_failure(exc, {"attempt": attempt, "final": final, "traceback": traceback.format_exc(),
                             **gateway_error_of(exc)})
            if final:
                raise TripEnd(GATEWAY_ERROR, **dict(details or {}), error=gateway_error_of(exc))
        finally:
            MODEL_CALL_ATTEMPT.reset(token)


def trip_ending(exc: BaseException, describe: Callable[[BaseException], dict] = error_of) -> tuple[str, dict, bool]:
    """What ended a trip's loop (one of TRIP_ENDINGS), as the trip's result records it: (termination, details,
    declared arrival). A TripEnd gives its termination and its details, whose ``declared`` entry (taken out) is the
    declared arrival; KeyboardInterrupt INTERRUPTED; a GatewayError (a gateway call outside a retried model call)
    GATEWAY_ERROR; any other exception (a bug) ERROR. The last two record the described error with its traceback."""
    if isinstance(exc, TripEnd):
        details = dict(exc.details)
        return exc.termination, details, bool(details.pop("declared", False))
    if isinstance(exc, KeyboardInterrupt):
        return INTERRUPTED, {}, False
    trace = "".join(traceback.format_exception(type(exc), exc, exc.__traceback__))
    return (GATEWAY_ERROR if isinstance(exc, GatewayError) else ERROR,
            {"error": {**describe(exc), "traceback": trace}}, False)


# The keys of a TripEnd's details the arrival event carries on their own (the rest go in its ``details``); a closing
# error is no evidence of the arrival.
ARRIVAL_EVIDENCE_KEYS = ("node", "evidence")


def write_result(trip_dir: str | Path, result: Mapping[str, Any], *, emit: Callable[..., None]) -> None:
    """The trip's result: RESULT_FILE in its folder. Before it, when the result declares arrival
    (``declared_arrival`` true), the one ARRIVAL_DECLARED event, through ``emit`` (the trip's still open event writer,
    ``EventLog.emit``'s form: kind, stop id, data): its stop id is the details' ``stop_id`` when they hold one, its data
    the termination, the details' ``node`` and ``evidence`` (null when absent) and the rest of the details as the
    harness's evidence (closing errors left out). A result without a declared arrival writes no event. Every trip's end
    writes its result here, so this is the one place the event is written: exactly one per declared arrival."""
    if result.get("declared_arrival"):
        details = dict(result.get("details") or {})
        stop_id = details.pop("stop_id", None)
        details.pop("close_errors", None)
        emit(ARRIVAL_DECLARED, stop_id, termination=result.get("termination"),
             **{k: details.pop(k, None) for k in ARRIVAL_EVIDENCE_KEYS}, details=details)
    write_json(Path(trip_dir) / RESULT_FILE, result)
