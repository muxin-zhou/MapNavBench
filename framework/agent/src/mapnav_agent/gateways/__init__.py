"""Frontier-model gateways: one persistent, cached conversation per trip, over a model's own command-line client (the
Claude CLI or the Codex CLI, each on its own subscription login; neither reads an API key), or, for a model with no such
client, over its vendor's API (Jev, ``gateways.jev``: its key read from the environment, its session held here).

    gw = make_gateway("claude", model=DEFAULT_FRONTIER_MODEL, effort="low", trip_dir=trip)
    gw.start_trip(static.text, static.image_paths, channels=static.all_channels)   # no call yet; prefix leads
    reply = gw.ask(prompt.turn())                   # a tagged turn (mapnav_agent.channels) -> GatewayReply
    if gw.should_rollover(next_image_bytes): gw.rollover(handoff.text, channels=handoff.all_channels)
    gw.close()

Every returned gateway implements ``FrontierGateway`` plus ``rollover(handoff_text)``, ``context_tokens_estimate()``,
``should_rollover(next_image_bytes=0)``, ``rollover_reason(next_image_bytes=0)``,
``passes_image_bound(next_image_bytes)``, ``session_image_bytes``, ``totals()``, ``session_id``, ``session_index``; its
``ask`` refuses, before the CLI runs, a call whose images would take the session past its image bound
(``IMAGE_BOUND_KIND``), and a call its model's provider refused for its usage policy fails with ``REFUSAL_KIND``:
neither is asked again (``NOT_RETRIED_KINDS``). A call the provider failed itself, as its client reports it (the
Claude CLI's ``api_error_status``), fails with ``PROVIDER_ACCOUNT_KIND`` (an invalid login or one past its limit: not
asked again either) or ``PROVIDER_OUTAGE_KIND`` (asked again), and its GatewayError keeps the client's report
(``provider``); the runner makes such an episode class D, and so it does a trip that never reached its model: ended on
a call refused with an API error the client typed as a refusal of the client, account or service
(``CLIENT_REFUSAL_ERROR_TYPES``) while no call produced a token and no tool call was made
(``REFUSED_BEFORE_OUTPUT_KIND``). The facts every harness and the runner share are defined here once: the default model timeout,
the rollover fraction, the retries after a gateway error, the efforts each backend takes, the Claude CLI's bound on
the image bytes one session holds, the model families (``MODEL_FAMILIES``: the backend and the context window a model
id's prefix names) and the framework's default frontier model (``DEFAULT_FRONTIER_MODEL``), which every harness's
frontier-model roles run unless a run names another. A CLI backend records its client's version in every call
(``client_version``: ``<executable> --version``, once per process; the runner asks it of the executables it lists too),
and the usage totals carry the client's provenance (``client_totals``). A scripted stand-in for tests is in
``mapnav_agent.testing.gateways``.

Adding a backend or a model family is done here and nowhere else: a backend is a ``SessionGateway`` subclass (its
``backend`` name, its efforts, ``_invoke``; over an API, its ``provider``; what it holds to, its ``models`` and
``tools``) registered as a backend seat (``mapnav_agent.seats.registry``, which ``BACKENDS`` reads); a model family is a
prefix of model ids entered in ``MODEL_FAMILIES`` with the backend that runs its models and its context window (with its
source). Every harness's frontier-model roles can then run it (``./mapnav run --backend ROLE=<backend> --model
ROLE=<model id>``), with no change to any harness, unless the backend holds to tools the role is not offered (Jev
answers with two tools alone).
"""
from __future__ import annotations

from typing import Literal

from .base import (DEFAULT_CONTEXT_LIMIT_TOKENS, DEFAULT_FRONTIER_MODEL, DEFAULT_MODEL_TIMEOUT_S, GATEWAY_RETRIES,
                   IMAGE_BOUND_KIND, MODEL_FAMILIES, NO_EFFORT, NO_STATIC_PREFIX, NOT_RETRIED_KINDS,
                   PROVIDER_ACCOUNT_KIND,
                   PROVIDER_FAILURE_KINDS, PROVIDER_FAILURE_STATUSES, PROVIDER_FIELDS, PROVIDER_OUTAGE_KIND,
                   REFUSED_BEFORE_OUTPUT_KIND, CLIENT_REFUSAL_ERROR_TYPES,
                   REFUSAL_KIND, REPLAY_KIND, ROLLOVER_FRACTION, SESSION_WINDOW_TOKENS, TEXT_SEPARATOR, FrontierGateway,
                   interleaves, session_limit_tokens,
                   GatewayError, GatewayReply,
                   GatewayTurn, ModelFamily, SessionGateway, client_version, context_limit_for, model_family,
                   provider_error, provider_failure_kind)
from .claude_cli import CLAUDE_EFFORTS, CLAUDE_MAX_SESSION_IMAGE_BYTES, CLI_EFFORTS, ClaudeCLIGateway
from .codex_cli import CODEX_EFFORTS, CodexCLIGateway
from .jev import JevGateway
from .ledger import UsageLedger, client_totals, ledger_totals, read_ledger
from ..seats import registry as seat_registry

Backend = Literal["claude", "codex", "jev"]
# The frontier backends: the seats of the seat registry (``mapnav_agent.seats``) marked ``backend``, by name, each with
# its gateway class; a seat registered later that is a backend enters here too.
BACKENDS = {name: spec.load() for name, spec in seat_registry.backends().items()}
seat_registry.on_register(lambda spec: BACKENDS.__setitem__(spec.name, spec.load()) if spec.backend else None)

__all__ = ["BACKENDS", "CLIENT_REFUSAL_ERROR_TYPES", "CLAUDE_EFFORTS", "CLAUDE_MAX_SESSION_IMAGE_BYTES", "CLI_EFFORTS", "CODEX_EFFORTS",
           "ClaudeCLIGateway", "CodexCLIGateway", "DEFAULT_CONTEXT_LIMIT_TOKENS", "DEFAULT_FRONTIER_MODEL",
           "DEFAULT_MODEL_TIMEOUT_S", "FrontierGateway", "GATEWAY_RETRIES", "GatewayError", "GatewayReply",
           "GatewayTurn", "IMAGE_BOUND_KIND", "JevGateway", "MODEL_FAMILIES", "ModelFamily", "NO_EFFORT",
           "NO_STATIC_PREFIX", "NOT_RETRIED_KINDS",
           "PROVIDER_ACCOUNT_KIND", "PROVIDER_FAILURE_KINDS", "PROVIDER_FAILURE_STATUSES", "PROVIDER_FIELDS",
           "PROVIDER_OUTAGE_KIND", "REFUSAL_KIND", "REFUSED_BEFORE_OUTPUT_KIND", "REPLAY_KIND", "ROLLOVER_FRACTION",
           "SESSION_WINDOW_TOKENS", "SessionGateway",
           "UsageLedger", "check_config", "client_totals", "client_version", "context_limit_for", "ledger_totals", "make_gateway", "model_family",
           "provider_error", "provider_failure_kind", "read_ledger", "session_limit_tokens"]


def check_config(backend: Backend, *, model: str, effort: str, trip_dir: str,
                 timeout_s: float = DEFAULT_MODEL_TIMEOUT_S) -> None:
    """Refuse (GatewayError kind config) what ``make_gateway`` would refuse for these arguments (an unknown backend,
    the backend class's ``check_config``: model, effort, trip folder, time limit), without creating anything: a caller
    that must refuse before it makes the trip folder (the parse call, ``mapnav_agent.map_parsing``) asks this."""
    if backend not in BACKENDS:
        raise GatewayError(f"unknown backend {backend!r}; choose one of {sorted(BACKENDS)}", kind="config")
    BACKENDS[backend].check_config(model=model, effort=effort, trip_dir=trip_dir, timeout_s=timeout_s)


def make_gateway(backend: Backend, *, model: str, effort: str, trip_dir: str,
                 timeout_s: float = DEFAULT_MODEL_TIMEOUT_S, **options) -> SessionGateway:
    """Create the trip's gateway. ``options`` go to the backend class:

    - all: ``transport`` (subprocess stand-in for tests), ``context_limit_tokens`` (default:
      ``context_limit_for(model)``), ``rollover_fraction``,
      ``prices_usd_per_mtok`` ({input, cache_read, cache_write, output} USD per 1M tokens, for a cost
      estimate when the CLI reports none; default: the model's row on this backend in the framework's price table,
      ``mapnav_agent.seats.prices``);
    - claude: ``executable``, ``system_prompt``;
    - codex: ``executable``, ``codex_home``, ``developer_instructions``;
    - jev: ``transport`` is the API's stand-in, ``transport(body, headers) -> reply``; its ``effort`` is ``NO_EFFORT``.
    """
    if backend not in BACKENDS:
        raise GatewayError(f"unknown backend {backend!r}; choose one of {sorted(BACKENDS)}", kind="config")
    if "prices_usd_per_mtok" not in options:      # the framework's one price table (``mapnav_agent.seats.prices``)
        from ..seats.prices import prices_for
        if prices_for(model, backend) is not None:
            options["prices_usd_per_mtok"] = prices_for(model, backend)
    return BACKENDS[backend](model=model, effort=effort, trip_dir=trip_dir, timeout_s=timeout_s, **options)
