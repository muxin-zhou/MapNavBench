"""The blocked check of the point controller: one decision-model Choice call over typed numeric state (hm4 DESIGN §4;
Jev 1.13 by default, the ``blocked_check`` role of ``mapnav_agent.config``), or a fixed rule that calls no model
(``RuleBlockedCheck``). Which a harness uses is its contract's: one that declares the ``blocked_check`` role asks
the model. In the tree of 10 Nov 2026, mip_nav (``go_around``) and the two reference harnesses (oracle_route
``feel_around``, random_walk ``stop``) walk on the rule, and only MapGPT 0.2.0 asks Jev (its move to the rule,
docs/DECISIONS.md fw-28, was then parked on a branch of its own).

The request has System One's Choice shape: it is POSTed to its provider's endpoint (``decisions.PROVIDERS``: the one
the model's id names, or the one given) as ``{model, state, questions: {action: {type: "choice", instructions,
criteria}}}``, and the reply's ``answers.action`` carries ``choice``, ``probabilities`` and ``confidence``, with
``usage`` beside it (the HTTP client, the providers and the reply checks are ``mapnav_toolkit.decisions``').

- The credential is read from its provider's environment variable only (``DecisionProvider.key_env``). It goes into the
  Authorization header and nowhere else: it is never logged, and it is redacted from the stored reply.
- There is exactly one HTTP request per check and no hidden retry (the shared client with no retries).
- Every call writes ``<call_id>.request.json`` and ``<call_id>.response.json`` to ``record_dir``.
- A failed call or an unusable reply (malformed JSON, unknown choice, bad distribution, missing model) raises
  ``BlockedCheckError`` after recording. The controller turns it into a ``blocked`` ending with the note
  "Jev reply unusable": a reply that cannot be read gives no licence to keep walking, and the stop that follows
  hands the situation back to the frontier model.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Mapping
import uuid

from .decisions import DecisionClient, bearer_headers, checked_distribution, provider_for, redacted, reply_usage
from .records import write_json
from .runtime import ContractError, finite, fingerprint

STAGE = "jev-blocked"
TIMEOUT_S = 30.0                  # one blocked check's HTTP time limit

INSTRUCTIONS = (
    "A point robot walks a leg along a target bearing in fixed steps. Depth measured an obstacle inside the next "
    "step's straight corridor. Decide what the robot does. All bearings are degrees, clockwise-positive, relative "
    "to the robot's current heading (negative = left). Each corridor lists, for a straight walk of distance_m along "
    "its bearing, the nearest measured obstacle (null = none measured), the share of the swept volume measured "
    "free and the share no sensor saw (unobserved is not known to be free). Detections are generic objects with "
    "their bearing and range. A go-around turns go_around_turn_deg to that side, walks one step and turns back to "
    "the target bearing; only go_arounds_left remain for this leg. Choose blocked when no listed option can get "
    "the robot past.")

CHOICES: dict[str, str] = {
    "continue": "The measured obstacle does not really stand in the way of a straight step along the target "
                "bearing (it is beside the path, small or passable); walk the step.",
    "go_around_left": "The straight step is obstructed, but the corridors on the left (negative bearings) are "
                      "clear enough to sidestep left and rejoin the target bearing.",
    "go_around_right": "The straight step is obstructed, but the corridors on the right (positive bearings) are "
                       "clear enough to sidestep right and rejoin the target bearing.",
    "blocked": "The way along the target bearing is blocked and neither side offers a clear corridor around it; "
               "stop the leg here.",
}


class BlockedCheckError(ContractError):
    """A charged blocked-check call failed or its reply is unusable; it is already recorded (``record_path``)."""

    def __init__(self, message: str, record_path: str | None):
        super().__init__(message)
        self.record_path = record_path


class BlockedCheck:
    """Callable blocked check: ``check(state, choices=None)`` -> {choice, probabilities, confidence, record_path}.

    ``provider``: the name of the model's provider (``decisions.PROVIDERS``); None: the one its id names
    (``decisions.DECISION_FAMILIES``); a model of no family needs it. ``transport(body) -> reply`` replaces the HTTP
    request in tests (then no credential is needed). ``ledger`` is the shared run Ledger; when given, every call is
    charged and recorded on it as stage ``jev-blocked``.
    """

    def __init__(self, model: str, *, provider: str | None = None, transport: Callable[[dict], dict] | None = None,
                 record_dir: str | Path | None = None, ledger: Any = None, timeout_s: float = TIMEOUT_S):
        if not isinstance(model, str) or not model.strip():
            raise ContractError("select an explicit decision model")
        if finite(timeout_s, "the blocked check's timeout", minimum=0) == 0:
            raise ContractError("the blocked check's timeout must be positive")
        self.model, self.timeout_s, self.provider = model, timeout_s, provider_for(model, provider)
        self.transport, self.ledger = transport, ledger
        self.client = DecisionClient(endpoint=self.provider.endpoint, timeout_s=timeout_s,
                                     transport=None if transport is None else (lambda body, headers: transport(body)))
        self.record_dir = Path(record_dir) if record_dir is not None else None
        self.calls = 0

    def preflight(self) -> None:
        """Fail before any motion if the model cannot be invoked (its provider's key is unset); never logs the
        credential."""
        if self.transport is None and not os.environ.get(self.provider.key_env):
            raise ContractError(f"the {self.provider.name} key's environment variable {self.provider.key_env} "
                                f"is unset")

    def body(self, state: Mapping[str, Any], choices: Mapping[str, str] | None = None) -> dict:
        """The exact request body for ``state`` and the offered ``choices`` (default: all four)."""
        offered = dict(CHOICES if choices is None else choices)
        if not offered or any(key not in CHOICES for key in offered):
            raise ContractError(f"offered Jev choices must be a nonempty subset of {sorted(CHOICES)}")
        return {"model": self.model, "state": dict(state),
                "questions": {"action": {"type": "choice", "instructions": INSTRUCTIONS,
                                         "criteria": {key: {"meaning": text} for key, text in offered.items()}}}}

    def check(self, state: Mapping[str, Any], choices: Mapping[str, str] | None = None) -> dict:
        body = self.body(state, choices)
        body_hash = fingerprint(body)       # also refuses non-finite or non-JSON state before any charge
        credential = None
        if self.transport is None:
            credential = os.environ.get(self.provider.key_env)
            if not credential:
                raise ContractError(f"the {self.provider.name} key's environment variable {self.provider.key_env} "
                                    f"is unset")
        call_id = uuid.uuid4().hex
        if self.record_dir is not None:
            write_json(self.record_dir / f"{call_id}.request.json",
                       {"call_id": call_id, "request_sha256": body_hash, "request": body}, sort_keys=True, strict=True)
        if self.ledger is not None:
            self.ledger.before_model_attempt(STAGE, 0)
        self.calls += 1
        read: dict[str, Any] = {"usage": {}, "model": None, "choice": None, "probabilities": None,
                                "confidence": None}
        attempt = next(self.client.attempts(body, lambda reply: self._read(reply, body, read),
                                            headers=bearer_headers(credential)))
        reply, caught = attempt.reply, attempt.error   # the error text is never stored
        usage, model = read["usage"], read["model"]
        choice, probabilities, confidence = read["choice"], read["probabilities"], read["confidence"]
        record = {"stage": STAGE, "attempt": 0, "call_id": call_id, "requested_model": self.model, "model": model,
                  "usage": usage or {"input_tokens": None, "output_tokens": None, "total_tokens": None,
                                     "cost_usd": None},
                  "elapsed_s": attempt.elapsed_s, "request_sha256": body_hash,
                  "response": redacted(reply, credential), "choice": choice, "probabilities": probabilities,
                  "confidence": confidence, "error": None if caught is None else {"type": type(caught).__name__},
                  "backend": f"{self.provider.name}_http_choice"}
        record_path = None
        if self.record_dir is not None:
            record_path = str(self.record_dir / f"{call_id}.response.json")
            write_json(record_path, record, sort_keys=True, strict=True)
        if self.ledger is not None:
            self.ledger.record_model_attempt(record)
        if caught is not None:
            raise BlockedCheckError(f"Jev reply unusable ({type(caught).__name__})", record_path)
        return {"choice": choice, "probabilities": probabilities, "confidence": confidence,
                "record_path": record_path, "model": model, "usage": usage}

    @staticmethod
    def _read(reply: Any, body: dict, read: dict) -> None:
        """Check the reply's answer, filling ``read`` as far as the reply is usable (a partly read reply keeps what was
        read, for the record); raises on the first problem."""
        if not isinstance(reply, dict):
            raise ContractError("Jev reply must be an object")
        read["usage"] = reply_usage(reply)
        read["model"] = model = reply.get("model")
        if not isinstance(model, str) or not model:
            raise ContractError("Jev reply omitted the actual model")
        answers = reply.get("answers")
        answer = answers.get("action") if isinstance(answers, dict) else None
        if not isinstance(answer, dict) or answer.get("type") != "choice":
            raise ContractError("Jev action is not a choice answer")
        criteria = body["questions"]["action"]["criteria"]
        read["choice"] = choice = answer.get("choice")
        if choice not in criteria:
            raise ContractError("Jev chose an option that was not offered")
        read["probabilities"], _ = checked_distribution(answer.get("probabilities"), criteria)
        read["confidence"] = confidence = finite(answer.get("confidence"), "Jev confidence")
        if not 0 <= confidence <= 1:
            raise ContractError("Jev confidence outside [0, 1]")


# The three rules of the model-free blocked check (``RuleBlockedCheck``).
GO_AROUND, FEEL_AROUND, STOP = "go_around", "feel_around", "stop"
RULES = (GO_AROUND, FEEL_AROUND, STOP)
# The share of a go-around corridor measured free that counts as a way past what a body stands against. Measured over
# the point's own geometry and rig on the CPU, against a flat face met straight on: a long wall reads 0.11 at +-60
# degrees and a face 1.0 m wide 0.15, 0.8 m 0.23, 0.6 m 0.44, 0.4 m 0.77. It tells them apart near straight on only: met
# 12 degrees or more off its normal, a long wall too gets sidesteps (owner decision O73 has the numbers).
OPEN_SIDE_FREE = 0.2


class RuleBlockedCheck:
    """A blocked check that calls no model: the same ``check(state, choices)`` the controller asks, answered by a fixed
    rule over the same typed state (``PointController._state``): mip_nav's (``go_around``) and the reference bounds'
    (``harnesses/reference/``), which call no model for it. It never answers ``continue``: the controller asks only when depth measured an obstacle
    inside the straight step or the body refused it.

    - ``go_around``: sidestep to the side whose corridor at the go-around bearing (``state["go_around_turn_deg"]``,
      the controller's own; the measured corridor of the nearest bearing on each side) has no measured obstacle and
      no terrain beyond capability, the side with the larger measured-free share when both are clear, the left one
      on a tie; ``blocked`` when neither is clear or no go-around is left. Without ``continue`` among the choices the
      body itself refused the step and stands against what stopped it (``controller``: a body with no look-ahead), where
      that thing is in both corridors: a side then counts when ``OPEN_SIDE_FREE`` of its corridor is measured free,
      which, near straight on, is a way past a narrow thing and none past a wall or a wider face. Further off a wall's
      normal a side counts, and the slide and the sidesteps carry the leg along the wall, past a face 6 m wide at 20
      degrees and, at 44 degrees or more, to its cap with no ``blocked`` at all (owner decision O73 has the numbers). A
      navigator's ``blocked`` tells it that its walk stopped there, and its absence not that the walk went straight;
    - ``feel_around``: the same, but a body that stands against what stopped it tries a side however little of it is
      measured free: its own sweep says whether it moves, along what stopped it, and the controller's budget bounds it.
      It gets past a wide solid, and may slide along a wall it never gets past. The model-free oracle's: it has no model
      to choose a way, and a route that runs through a solid;
    - ``stop``: always ``blocked``: the step is not taken (a navigation simulator's collision, where a forward action
      into an obstacle does not move the agent).

    It returns what ``BlockedCheck.check`` returns, with no probabilities, confidence, record, model or usage (no call
    was made), and its rule; ``calls`` counts the checks."""

    def __init__(self, rule: str = GO_AROUND):
        if rule not in RULES:
            raise ContractError(f"a rule blocked check's rule is one of {list(RULES)}, not {rule!r}")
        self.rule, self.calls, self.model = rule, 0, None

    def preflight(self) -> None:
        """Nothing to check: no model, no key."""

    @staticmethod
    def _side(state: Mapping[str, Any], sign: int) -> dict | None:
        """The corridor row nearest the go-around bearing on one side (sign -1 left, +1 right), or None."""
        turn = float(state["go_around_turn_deg"])
        rows = [row for row in state.get("corridors") or () if sign * float(row["bearing_deg"]) > 0]
        return min(rows, key=lambda row: abs(float(row["bearing_deg"]) - sign * turn)) if rows else None

    @staticmethod
    def _clear(row: Mapping[str, Any] | None) -> bool:
        return (row is not None and row.get("nearest_obstacle_m") is None
                and row.get("terrain_beyond_capability_m") is None)

    def check(self, state: Mapping[str, Any], choices: Mapping[str, str] | None = None) -> dict:
        offered = dict(CHOICES if choices is None else choices)
        if not offered or any(key not in CHOICES for key in offered) or "blocked" not in offered:
            raise ContractError(f"offered choices must be a nonempty subset of {sorted(CHOICES)} with blocked")
        self.calls += 1
        choice = "blocked"
        if self.rule in (GO_AROUND, FEEL_AROUND) and int(state.get("go_arounds_left") or 0) > 0:
            sides = [(name, row) for name, row in (("go_around_left", self._side(state, -1)),
                                                   ("go_around_right", self._side(state, +1)))
                     if name in offered and row is not None]
            clear = [side for side in sides if self._clear(side[1])]
            if not clear and "continue" not in offered:
                least = OPEN_SIDE_FREE if self.rule == GO_AROUND else 0.0
                clear = [side for side in sides if float(side[1].get("measured_free_fraction") or 0.0) >= least]
            if clear:
                choice = max(clear, key=lambda item: (float(item[1].get("measured_free_fraction") or 0.0),
                                                      item[0] == "go_around_left"))[0]
        return {"choice": choice, "probabilities": None, "confidence": None, "record_path": None, "model": None,
                "usage": None, "rule": self.rule}
