"""The per-trip conversation shared by every gateway backend, the conversation's turn and reply types, and the
facts every harness shares about model calls.

A trip is one persistent conversation ("session") with the frontier model:

- ``start_trip(static_text, static_images)`` stores the static prefix (instructions, map image,
  topology). No model call is made there. ``static_text`` None (``NO_STATIC_PREFIX``) says, explicitly, that the trip
  has no static prefix (every call's message is its turn alone); an empty string is refused, as a static text a
  harness lost by mistake.
- The FIRST ``ask()`` of a session sends one user message whose leading content is the static prefix
  (byte-identical in every session), then the pending handoff text (after a rollover), then the turn.
- Every later ``ask()`` appends one user turn to the same session (Claude ``--resume``, Codex
  ``exec resume``), so the provider re-reads the earlier conversation from its prompt cache. An API that keeps no
  session (Jev, ``gateways.jev``) is sent all of it each time, by its gateway.
- ``rollover(handoff_text)`` ends the session; the next ``ask()`` opens a fresh one with the same static
  prefix followed by the handoff text (the trip passes the memory index).
- ``should_rollover(next_image_bytes)`` (``rollover_reason`` says why) tells the trip to roll over before its next
  call: once the context passes ``rollover_fraction`` of ``context_limit_tokens``, or, on a backend that bounds the
  images one session holds (``max_session_image_bytes``: the Claude CLI), when the session's image bytes plus the
  next call's would pass the bound (``passes_image_bound``). The session's image bytes are those its successful calls
  sent (the first one includes the static images).
- ``ask()`` refuses, before its CLI runs, a call whose images (with the static images when it opens the session)
  would take the session past that bound: GatewayError of kind IMAGE_BOUND_KIND, no call record. A harness's own rule
  (a rollover, or the end of its trip) keeps its calls within the bound; the refusal is the net under it.

Each call writes ``<trip_dir>/calls/<NNNN>/`` (request, prompt text, raw stdout/stderr, reply) and one
ledger row to ``<trip_dir>/usage.jsonl``. A backend over a command-line client (``client()``: the Claude CLI, the Codex
CLI) records its client's version in every call: ``invocation.json``'s ``client`` (``client_version``: the probe
``<executable> --version``, run once per process and cached) and the usage's ``client_version``. Failures raise :class:`GatewayError` carrying the record path;
nothing is retried here, the caller decides. A session is established only by a SUCCESSFUL first call:
if the first call of a session fails, the next ``ask()`` opens the session again with the full prefix.
A failed later call may or may not have left its user turn in the CLI's session history.
"""
from __future__ import annotations

import hashlib

from dataclasses import dataclass, field
import json
import math
import os
from pathlib import Path
import re
import signal
import subprocess
import time
from typing import Callable, Protocol, Sequence

from mapnav_toolkit.records import write_json
from ..jsonl import jsonl_lines
from .ledger import SNAPSHOT_FIELD, UsageLedger, ledger_totals, model_snapshot

# Environment variables that hold provider credentials. They never reach a child process: the CLIs
# authenticate with their own subscription login (Claude OAuth, Codex ChatGPT login).
FORBIDDEN_ENV_KEYS = ("OPENAI_API_KEY", "ANTHROPIC_API_KEY", "ANTHROPIC_AUTH_TOKEN", "CODEX_API_KEY")
# The only inherited variables a CLI child gets (no model/effort overrides, no Python import paths).
CHILD_ENV_KEEP = ("PATH", "HOME", "USER", "LOGNAME", "TMPDIR", "LANG", "LC_ALL", "TERM")

CALLS_DIR = "calls"
WORK_DIR = "gateway_cwd"          # the ONE fixed working directory of every CLI call of the trip
CALL_DIR_DIGITS = 4
# The efforts both CLI backends take (the Codex CLI also takes "none" and "minimal"): the harnesses' effort flags.
CLI_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# The effort a resolved model states on a backend that takes none (``SessionGateway.takes_effort`` False): it reaches no
# flag and no request.
NO_EFFORT = "none"
# One model call's time limit, in seconds: every harness's --model-timeout-s default (the runner passes the same value
# in every harness's command, framework/runner/tests/data/design_contract.json).
DEFAULT_MODEL_TIMEOUT_S = 1500.0
# should_rollover() once the context exceeds this share of the limit (hm4 DESIGN §8: "nears the context limit").
ROLLOVER_FRACTION = 0.6
DEFAULT_CONTEXT_LIMIT_TOKENS = 200_000
# Further recorded attempts of a model call after a GatewayError before the trip ends `gateway_error` (hm4 per stop,
# hm_rd per navigator or walker call: "a gateway error is retried once", hm_rd DESIGN §3.1); none after a GatewayError
# of a kind in NOT_RETRIED_KINDS.
GATEWAY_RETRIES = 1
KILL_GRACE_S = 2.0                # SIGTERM -> SIGKILL grace for a timed-out CLI process group
TOKENS_PER_MTOK = 1_000_000
TEXT_SEPARATOR = "\n\n"           # between static text, handoff text and turn text where joined
# The GatewayError kind of a call refused before its CLI ran because its images would take the session past its image
# bound (the same call would be refused again: mapnav_agent.loop.call_model does not make it again).
IMAGE_BOUND_KIND = "image_bound"
# The GatewayError kind of a call the model's provider refused for its usage policy: the Claude CLI's result event says
# stop_reason "refusal" (is_error true, subtype success, no api_error_status; e.g. "Opus 5.5's safeguards flagged this
# message"). The same text is refused again, and a retry opens a new session that pays for the whole prompt again
# (hm4's first stop on 2026-10-20 and on 2026-10-22: both tries refused, $0.27 each): loop.call_model does not make it
# again.
REFUSAL_KIND = "refusal"
# The GatewayError kinds of a call the model's provider failed itself, as its client reports it: the Claude CLI's result
# event carries the API's HTTP status in ``api_error_status`` (with ``api_error`` and ``api_error_origin``); the two
# smoke attempts of 2026-10-22 ended at their first call with 429 "usage_limit_reached" and with 401 (an invalid
# login). Such a failure is the infrastructure's, not the method's: the runner makes the episode class D
# (``ProviderUnavailable``: counted for no method, re-run once; owner, 2026-10-22: "okay"). Only a listed status is a
# provider failure (``PROVIDER_FAILURE_STATUSES``); any other status (400, 404, 413, ...: a request the method or the
# run made wrong) keeps the kind "failed", and a usage-policy refusal (REFUSAL_KIND, which carries no status) is never
# one.
# - PROVIDER_ACCOUNT_KIND: the login is invalid (401), has no access (403) or is past a usage or rate limit (429). It
#   does not recover within a trip (a weekly limit resets in days; the CLI has already retried a rate limit with its
#   own backoff before it reports one), so it is not asked again (NOT_RETRIED_KINDS). 403 stays with the login: it is
#   the account's want of access to what the run asked
#   for (the API's permission_error), which no retry and no other method changes, so the episode is the
#   infrastructure's (class D), and its one re-run tells a passing fault from a lasting one. A 429 that is a rate limit
#   (api_error "rate_limit_error"; the one recorded 429 is "usage_limit_reached") gets no delayed retry here: the CLI
#   reports a rate limit only after its own backoff has run out, a retry here opens a new session that pays for the
#   whole prompt again (rule 3.15), and the episode's one class-D re-run is the delayed retry, at the episode's scale.
#   Both 429s are read from the status alone, never from api_error. A default; owner review pending.
# - PROVIDER_OUTAGE_KIND: the provider's server failed or is overloaded (500, 502, 503, 504, 529). A transient outage
#   may pass, so it is asked again GATEWAY_RETRIES times like any failed call (a passing outage is the one failure a
#   prompt retry can cure; one that lasts is class D; a default, owner review pending). Any other status (400, 404,
#   413, ...) stays "failed", class C.
PROVIDER_ACCOUNT_KIND = "provider_account"
PROVIDER_OUTAGE_KIND = "provider_outage"
PROVIDER_FAILURE_KINDS = (PROVIDER_ACCOUNT_KIND, PROVIDER_OUTAGE_KIND)
PROVIDER_FAILURE_STATUSES = {401: PROVIDER_ACCOUNT_KIND, 403: PROVIDER_ACCOUNT_KIND, 429: PROVIDER_ACCOUNT_KIND,
                             500: PROVIDER_OUTAGE_KIND, 502: PROVIDER_OUTAGE_KIND, 503: PROVIDER_OUTAGE_KIND,
                             504: PROVIDER_OUTAGE_KIND, 529: PROVIDER_OUTAGE_KIND}
# The class-D kind of a trip that never reached its model (J2, 10 Nov 2026; a default pending the owner's review): its
# trip ended ``gateway_error`` on a call refused with an API error status off the list above, while no call of the trip
# produced a token (input, cache and output tokens all recorded as 0, cost 0) and no tool call or action was made, and
# the client's report types the error as a refusal of the client, the account or the service
# (``api_error`` in ``CLIENT_REFUSAL_ERROR_TYPES``, e.g. a 402 billing_error). An excuse needs evidence, never the absence
# of it: a 400, 413, 422 or any refusal whose type is missing (``api_error`` null: what mip_nav's recorder writes, whose
# client, the Agent SDK, reports the status alone) or names the request (invalid_request_error, request_too_large)
# stays the method's failure, class C, and the runner flags it (``mapnav_runner.scoring.first_request_rejected``). It is
# read from the records alone, never from the words of an error message. A usage-policy refusal (REFUSAL_KIND) carries
# no status and is never one (O3), and neither is a refusal after the model had produced any token.
REFUSED_BEFORE_OUTPUT_KIND = "refused_before_output"
# The provider error types (``api_error``, as the client or the API names the error) that say the refusal was of the
# client, the account or the service and not of the request the method made: the Anthropic API's documented types for
# 401, 402, 403, 429, 500 and 529 (its "Errors" page: authentication_error, billing_error, permission_error,
# rate_limit_error, api_error, overloaded_error) and the Claude CLI's "usage_limit_reached" (2026-10-22). Not here:
# invalid_request_error, request_too_large, not_found_error, timeout_error and any other name, which the method's own
# request can cause. A default pending the owner's review.
CLIENT_REFUSAL_ERROR_TYPES = frozenset({"authentication_error", "billing_error", "permission_error", "rate_limit_error",
                                        "api_error", "overloaded_error", "usage_limit_reached"})
# What a GatewayError's ``provider`` keeps of the client's report (the Claude CLI's result event field names).
PROVIDER_FIELDS = ("api_error_status", "api_error", "api_error_origin")
# The GatewayError kind of a replay seat's refusal (``mapnav_agent.seats.replay``): the harness asked a prompt the record
# did not answer, or more calls than it holds. It is deterministic, so asked again it is refused again.
REPLAY_KIND = "replay"
# the GatewayError kinds loop.call_model never asks again
NOT_RETRIED_KINDS = (IMAGE_BOUND_KIND, REFUSAL_KIND, PROVIDER_ACCOUNT_KIND, REPLAY_KIND)
# The kinds a client's own report of a failed call decides; a non-zero exit status keeps them (the Claude CLI exits 1
# on every failure its result event reports, as hm4's refusal of 2026-10-20 did: returncode 1), any other failure of a
# call that exited non-zero becomes "exit".
CLIENT_REPORTED_KINDS = ("failed", "truncated", REFUSAL_KIND, *PROVIDER_FAILURE_KINDS)
IMAGE_MAGIC = {b"\x89PNG\r\n\x1a\n": "image/png", b"\xff\xd8\xff": "image/jpeg", b"GIF8": "image/gif"}
IMAGE_HEADER_BYTES = 8
TOOLS_FILE = "tools.json"         # a call's record of the tools its turn used (GatewayTurn.tools) and of the
                                  # JSON Schemas of those its role is offered (offer_tools)
CHANNELS_FILE = "channels.json"   # a call's record of the channels it sent (mapnav_agent.channels)
# The client's version: ``<executable> --version``, answered by both CLIs before they read any setting, session or MCP
# server, so it takes none of a call's isolation flags; it runs with a call's stripped environment
# (``child_environment``). Output seen 2026-10-21: "2.1.306 (Claude Code)", "codex-cli 0.157.0".
VERSION_ARGS = ("--version",)
VERSION_TIMEOUT_S = 30.0
VERSION_OUTPUT_CHARS = 200       # the probe's output kept in the record (its first characters)
VERSION_NUMBER = re.compile(r"\d+(?:\.\d+)+")
_CLIENT_VERSIONS: dict = {}      # (executable, transport) -> the probe's record: one probe per process


@dataclass(frozen=True)
class GatewayTurn:
    """One request to the frontier model inside the trip's conversation. ``tools``: the tools this turn's text carries
    the results of (``mapnav_agent.tools.ToolSet.used``), written to the call's record as ``tools.json``.
    ``channels``: what its text and pictures show (``mapnav_agent.channels``; ``Prompt.turn`` builds a tagged turn),
    None for an untagged turn, which a gateway given its role's declaration refuses.

    ``parts``: the turn's content blocks in the order they are sent, ``("text", str)`` and ``("image", path)``, for a
    turn whose texts and pictures interleave (a published baseline's "Image 3:" label before its picture, then its
    prompt: harnesses/baselines/mapgpt). Empty (the default): the turn's text, then its pictures. A turn with parts is
    built by ``from_parts``: its ``text`` is its texts joined by ``TEXT_SEPARATOR`` and its ``image_paths`` its
    pictures in order (what the records, the image bound and the channel check read); ``ask`` refuses a turn whose
    parts disagree with them. The Claude CLI sends the blocks in their order; a backend that cannot keep their order
    (``SessionGateway.keeps_block_order`` False: the Codex CLI joins the texts and attaches the pictures) refuses a
    turn whose blocks interleave (a text after a picture), kind ``config``, before anything is sent."""
    text: str
    image_paths: tuple[str, ...]
    tools: tuple[dict, ...] = ()
    channels: tuple[str, ...] | None = None
    parts: tuple[tuple[str, str], ...] = ()

    @classmethod
    def from_parts(cls, parts, *, channels: tuple[str, ...] | None = None, tools: tuple[dict, ...] = ()):
        """The turn that sends ``parts`` (``("text", str)`` / ``("image", path)`` pairs) in their order."""
        parts = tuple((str(kind), str(value)) for kind, value in parts)
        return cls(text=TEXT_SEPARATOR.join(v for k, v in parts if k == "text"),
                   image_paths=tuple(v for k, v in parts if k == "image"), tools=tuple(tools),
                   channels=None if channels is None else tuple(channels), parts=parts)

    def parts_problem(self) -> str | None:
        """Why the turn's ``parts`` cannot be sent as it states them (None: no parts, or they agree with its text and
        pictures)."""
        if not self.parts:
            return None
        kinds = {kind for kind, _ in self.parts}
        if kinds - {"text", "image"}:
            return f"a turn's parts are text and image blocks, not {sorted(kinds - {'text', 'image'})}"
        if any(kind == "text" and not value for kind, value in self.parts):
            return "a turn's text block is empty"
        if self.text != TEXT_SEPARATOR.join(v for k, v in self.parts if k == "text") or \
                tuple(self.image_paths) != tuple(v for k, v in self.parts if k == "image"):
            return "a turn's parts disagree with its text and pictures (build it with GatewayTurn.from_parts)"
        return None


@dataclass(frozen=True)
class GatewayReply:
    raw_text: str
    usage: dict                  # input/cache_read/cache_write/output tokens, cost estimate, elapsed_s, backend, model
    record_path: str | None


class FrontierGateway(Protocol):
    """A persistent per-trip conversation with a frontier model (the Codex CLI, the Claude CLI or Jev's API)."""

    def start_trip(self, static_text: str | None, static_images: Sequence[str]) -> None: ...
    def ask(self, turn: GatewayTurn) -> GatewayReply: ...
    def close(self) -> None: ...


@dataclass(frozen=True)
class ModelFamily:
    """The models whose ids start with one prefix: the backend that runs them (its name in ``gateways.BACKENDS``) and
    their context window."""
    backend: str
    context_limit_tokens: int


# The model families, by the prefix of a model id: Claude models run on the Claude CLI, GPT models on the Codex CLI, Jev
# models on TypeSafe's API (262,144 tokens under its long-context header: OpenRouter's page of the model states 262,144,
# TypeSafe's AI SDK page 262k; ``gateways.jev`` sends the header on every call). A model of no family names no backend
# by its id (a harness's command then needs its backend) and has the context window DEFAULT_CONTEXT_LIMIT_TOKENS. A
# gateway given no `context_limit_tokens` uses its model's.
MODEL_FAMILIES = {"claude-": ModelFamily("claude", 200_000), "gpt-": ModelFamily("codex", 272_000),
                  "jev-": ModelFamily("jev", 262_144)}
# The one context window every model's session limit is a share of (mip_nav's budget ``session_percent``, O39: the
# session ends ``session_full`` there): the same for every model, so that no model is given a longer memory than another.
# It is the smaller window of the two compared families, GPT's 272,000 (Opus 5.5's real window is 1,000,000; the
# 200,000 of MODEL_FAMILIES is the rollover test's). At mip_nav's 85 % every seat's session ends at 231,200 tokens
# (decided by the lead of the repair, 18 Dec 2026; before it each model's own
# window: Claude 170,000, GPT 231,200).
SESSION_WINDOW_TOKENS = 272_000


def session_limit_tokens(percent: int) -> int:
    """The context tokens at which a session ends, whatever its model: ``percent`` of SESSION_WINDOW_TOKENS (whole
    tokens, computed without a float)."""
    return int(percent) * SESSION_WINDOW_TOKENS // 100


# The framework's default frontier model: every frontier-model role of every harness runs it unless a run names another
# model or backend; its backend is its family's (owner decision 2026-10-20: "replace all model to opus5.5 ... let where
# the frontier model enters the framework not fixed to certain model"). A harness declares no model for such a role.
DEFAULT_FRONTIER_MODEL = "claude-opus-5-5"


class GatewayError(RuntimeError):
    """A failed frontier call. ``kind`` is one of: config, state, image, image_bound (IMAGE_BOUND_KIND), launch,
    timeout, exit, failed, refusal (REFUSAL_KIND), provider_account (PROVIDER_ACCOUNT_KIND), provider_outage
    (PROVIDER_OUTAGE_KIND), truncated, parse. ``record_path`` is the call's record directory (None if no call was
    made). ``usage`` is the failed call's usage row as the gateway's ledger recorded it (None if no call was made): the
    tokens and the list-equivalent cost a failed call may still have spent, which the run ledger charges
    (``events.RecordedGateway``), so the money cap counts what a failed call cost. ``provider`` is what the client
    reported of the provider's own error ({``PROVIDER_FIELDS``}: the HTTP status, the error's name, its origin), None
    when it reported none (every failure but one the provider's API answered with an error status, and every Codex CLI
    failure: its events carry no status)."""

    def __init__(self, message: str, *, kind: str, record_path: str | None = None, sent: bool = True,
                 usage: dict | None = None, provider: dict | None = None):
        super().__init__(message if record_path is None else f"{message} (record: {record_path})")
        self.kind, self.record_path = kind, record_path
        self.sent = sent      # False: refused before anything was sent (``SessionGateway.ask``'s checks): no model call
        self.usage = usage
        self.provider = provider


def provider_error(status, error=None, origin=None) -> dict | None:
    """A client's report of the provider's own error as a GatewayError keeps it (``PROVIDER_FIELDS``): None unless
    ``status`` is an integer (an HTTP status); a name or origin that is not a string is kept as None."""
    if not isinstance(status, int) or isinstance(status, bool):
        return None
    return {"api_error_status": status, "api_error": error if isinstance(error, str) else None,
            "api_error_origin": origin if isinstance(origin, str) else None}


def provider_failure_kind(provider: dict | None) -> str | None:
    """The GatewayError kind of a provider's own failure (``PROVIDER_FAILURE_STATUSES``), None when ``provider``
    reports no status on the list."""
    status = (provider or {}).get("api_error_status")
    return PROVIDER_FAILURE_STATUSES.get(status) if isinstance(status, int) and not isinstance(status, bool) else None


def model_family(model: str | None) -> ModelFamily | None:
    """The family a model id names by its prefix (MODEL_FAMILIES); None for an id no prefix names."""
    return next((family for prefix, family in MODEL_FAMILIES.items() if model and model.startswith(prefix)), None)


def context_limit_for(model: str | None) -> int:
    """The context window used for the rollover test of `model` (its family's, DEFAULT_CONTEXT_LIMIT_TOKENS
    otherwise)."""
    family = model_family(model)
    return family.context_limit_tokens if family is not None else DEFAULT_CONTEXT_LIMIT_TOKENS


def child_environment(extra: dict | None = None) -> dict:
    """The environment of a CLI child: an allow-list of inherited variables, never a credential."""
    env = {key: os.environ[key] for key in CHILD_ENV_KEEP if key in os.environ}
    env.update(extra or {})
    for key in FORBIDDEN_ENV_KEYS:
        env.pop(key, None)
    return env


def run_process(argv: Sequence[str], *, input_text: str, cwd: str, timeout_s: float,
                env: dict) -> subprocess.CompletedProcess:
    """Run a CLI in its own process group; on timeout kill the whole group and re-raise TimeoutExpired."""
    process = subprocess.Popen(list(argv), stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                               text=True, encoding="utf-8", cwd=cwd, env=env, start_new_session=True)
    try:
        stdout, stderr = process.communicate(input_text, timeout=timeout_s)
        return subprocess.CompletedProcess(list(argv), process.returncode, stdout, stderr)
    except (subprocess.TimeoutExpired, KeyboardInterrupt) as interrupted:
        stdout = stderr = ""
        for sig in (signal.SIGTERM, signal.SIGKILL):
            try:
                os.killpg(process.pid, sig)
            except ProcessLookupError:
                pass
            try:
                stdout, stderr = process.communicate(timeout=KILL_GRACE_S)
                break
            except subprocess.TimeoutExpired:
                continue
        if isinstance(interrupted, KeyboardInterrupt):
            raise
        raise subprocess.TimeoutExpired(list(argv), timeout_s, output=stdout, stderr=stderr) from None


Transport = Callable[..., subprocess.CompletedProcess]   # same signature as run_process


def probe_client_version(executable, *, transport: Transport | None = None, cwd: str | None = None,
                         env: dict | None = None) -> dict:
    """One ``<executable> --version`` (``VERSION_ARGS``) through ``transport`` (``run_process``), with ``env`` (a call's
    stripped environment, ``child_environment()``, by default) in ``cwd``. Returns {argv, output (its first
    VERSION_OUTPUT_CHARS characters, None when empty), version (the first dotted number of the output), error}; a client
    that cannot be started, times out, exits non-zero or prints no version number gives ``version`` None and the error
    text. Never raises: the version is a record, never a condition of a call."""
    argv = [str(executable), *VERSION_ARGS]
    record = {"argv": argv, "output": None, "version": None, "error": None}
    try:
        result = (transport or run_process)(argv, input_text="", cwd=cwd, timeout_s=VERSION_TIMEOUT_S,
                                            env=child_environment() if env is None else env)
    except subprocess.TimeoutExpired:
        record["error"] = f"timed out after {VERSION_TIMEOUT_S:.0f} s"
        return record
    except Exception as exc:  # noqa: BLE001 - recorded: a failed probe never fails a call
        record["error"] = f"could not be run: {type(exc).__name__}: {exc}"
        return record
    output = _text(result.stdout).strip()
    record["output"] = output[:VERSION_OUTPUT_CHARS] or None
    if result.returncode != 0:
        stderr = (_text(result.stderr).strip().splitlines() or [""])[0][:VERSION_OUTPUT_CHARS]
        record["error"] = f"exited {result.returncode}" + (f": {stderr}" if stderr else "")
        return record
    number = VERSION_NUMBER.search(output)
    if number is None:
        record["error"] = "no version number in its output"
        return record
    record["version"] = number.group(0)
    return record


def client_version(executable, *, transport: Transport | None = None, cwd: str | None = None,
                   env: dict | None = None) -> dict:
    """The version record of a command-line client (``probe_client_version``), probed once per process for each
    executable and transport and cached, a failed probe included (it is never retried per call): a copy of the record."""
    key = (str(executable), transport or run_process)
    if key not in _CLIENT_VERSIONS:
        _CLIENT_VERSIONS[key] = probe_client_version(executable, transport=transport, cwd=cwd, env=env)
    return dict(_CLIENT_VERSIONS[key])


def image_media_type(path: Path) -> str:
    with path.open("rb") as handle:
        header = handle.read(IMAGE_HEADER_BYTES)
    for magic, media in IMAGE_MAGIC.items():
        if header.startswith(magic):
            return media
    raise GatewayError(f"not a PNG/JPEG/GIF image: {path}", kind="image")


def json_lines(text: str) -> list[dict]:
    """The JSON objects of a JSONL stream; other lines (CLI noise) are skipped."""
    rows = []
    for line in jsonl_lines(text or ""):
        line = line.strip()
        if not line.startswith("{"):
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            continue
        if isinstance(row, dict):
            rows.append(row)
    return rows


def nonneg_int(value) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
        return None
    return int(value)


@dataclass
class Invocation:
    """What a backend reports for one call (before the base adds bookkeeping)."""
    raw_text: str | None
    session_id: str | None
    tokens: dict = field(default_factory=dict)   # input/cache_read/cache_write/output/reasoning/context tokens
    cost_usd: float | None = None                # as reported by the CLI (API-equivalent), else None
    model_reported: str | None = None
    error: str | None = None
    error_kind: str | None = None
    provider: dict | None = None                 # the client's report of the provider's own error (provider_error)
    argv: list = field(default_factory=list)
    stdout: str = ""
    stderr: str = ""
    returncode: int | None = None


Part = tuple[str, object]   # ("text", str) or ("image", Path), in logical order
NO_STATIC_PREFIX = None     # start_trip(NO_STATIC_PREFIX, []): the trip has no static prefix, said explicitly


def interleaves(parts) -> bool:
    """True when a text block comes after a picture block: an order a backend that joins the texts and attaches the
    pictures (``keeps_block_order`` False) would change."""
    seen_image = False
    for kind, _ in parts:
        if kind == "image":
            seen_image = True
        elif seen_image:
            return True
    return False


class SessionGateway:
    """Base of all backends: session bookkeeping, records, ledger, rollover. Subclasses implement
    ``_invoke(parts, resume_id)``: send ``parts`` as ONE user message, to a new session when
    ``resume_id`` is None, else appended to session ``resume_id``."""

    backend = "base"
    max_session_image_bytes: int | None = None     # raw image bytes one session may hold (None: no bound)
    # Whether ``_invoke`` sends a turn's ordered blocks (``GatewayTurn.parts``) in their order. A backend that does not
    # say so is taken not to: ``ask`` refuses a turn whose blocks interleave, before anything is sent.
    keeps_block_order: bool = False
    # The provider (``mapnav_toolkit.decisions.PROVIDERS``) whose key a backend over an API reads from the environment,
    # as an API role's calls do; None: a command-line client, on its own login.
    provider: str | None = None
    takes_effort: bool = True                      # False: a resolved model's effort is NO_EFFORT (config.Role.resolve)
    # What a backend holds to, None for neither: the only model ids it runs (config.Role.resolve refuses another), and
    # the only tools its replies can call, which its role must be offered exactly (harness_config.validate, and ``ask``
    # before anything is sent).
    models: tuple[str, ...] | None = None
    tools: tuple[str, ...] | None = None

    @classmethod
    def check_config(cls, *, model: str, effort: str, trip_dir: str | Path,
                     timeout_s: float = DEFAULT_MODEL_TIMEOUT_S) -> None:
        """Refuse (GatewayError kind config) a model, effort, trip folder or time limit this backend would refuse,
        before anything is created: the constructor's own check (it runs first in ``__init__``), and
        ``gateways.check_config`` for a caller that must refuse before it makes the trip folder (the parse call)."""
        if not isinstance(model, str) or not model.strip():
            raise GatewayError("model must be explicit", kind="config")
        if cls.models is not None and model not in cls.models:
            raise GatewayError(f"the {cls.backend} backend runs {list(cls.models)}, got {model!r}", kind="config")
        if not cls.takes_effort and effort != NO_EFFORT:
            raise GatewayError(f"the {cls.backend} backend takes no effort, got {effort!r}", kind="config")
        if isinstance(timeout_s, bool) or not isinstance(timeout_s, (int, float)) or not timeout_s > 0:
            raise GatewayError("timeout_s must be positive", kind="config")

    def __init__(self, *, model: str, effort: str, trip_dir: str | Path, timeout_s: float = DEFAULT_MODEL_TIMEOUT_S,
                 transport: Transport | None = None, context_limit_tokens: int | None = None,
                 rollover_fraction: float = ROLLOVER_FRACTION, prices_usd_per_mtok: dict | None = None):
        type(self).check_config(model=model, effort=effort, trip_dir=trip_dir, timeout_s=timeout_s)
        self.model, self.effort, self.timeout_s = model, effort, float(timeout_s)
        self.trip_dir = Path(trip_dir).resolve()
        self.work_dir = self.trip_dir / WORK_DIR
        self.calls_dir = self.trip_dir / CALLS_DIR
        self.transport = transport or run_process
        self.context_limit_tokens = context_limit_tokens or context_limit_for(model)
        self.rollover_fraction = rollover_fraction
        self.prices = dict(prices_usd_per_mtok) if prices_usd_per_mtok else None
        self.ledger = UsageLedger(self.trip_dir)
        self._static: list[Part] | None = None
        self._handoff: str | None = None
        self._static_channels: tuple[str, ...] | None = None     # None: untagged
        self._handoff_channels: tuple[str, ...] | None = ()
        self._declared: tuple[str, ...] | None = None            # the role's declaration (declare); None: unchecked
        self._declared_role: str | None = None
        self._tools_offered: list[dict] | None = None              # offer_tools; None: not told
        self._session_id: str | None = None
        self._session_index = 0
        self._calls = 0
        self._context_tokens = 0
        self._session_image_bytes = 0
        self._closed = False

    # -- public API ---------------------------------------------------------------------------------
    @property
    def session_id(self) -> str | None:
        return self._session_id

    @property
    def session_index(self) -> int:
        """0 for the trip's first session, +1 per rollover."""
        return self._session_index

    @property
    def session_image_bytes(self) -> int:
        """Raw bytes of the images the current session holds: every image its successful calls sent (the first call
        sends the static images too); 0 for a new session."""
        return self._session_image_bytes

    def declare(self, role: str, sees: Sequence[str]) -> None:
        """Check every later call against ``role``'s declaration (``config.Role.sees``): ``ask`` refuses, before
        anything is sent or recorded, a call with an untagged part (the turn, or the static prefix or handoff it opens
        the session with) or a channel the declaration does not cover (``channels.ChannelError``)."""
        from ..channels import check_declaration
        self._declared, self._declared_role = check_declaration(sees, f"role {role!r}"), role

    def offer_tools(self, schemas: Sequence[dict]) -> None:
        """The JSON Schemas of the tools this gateway's role is offered (``mapnav_agent.tools.ToolSpec.json_schema``;
        ``RecordedGateway`` passes them from the trip_start row before each call): every later call's ``tools.json``
        records them as ``tools_offered``, the model-facing contract of its tools. Nothing a model is shown changes. A
        gateway never told records no ``tools_offered``."""
        self._tools_offered = [dict(schema) for schema in schemas]

    def call_channels(self, turn: GatewayTurn) -> list[str] | None:
        """The channels ``ask(turn)`` would send, sorted: the turn's, with the static prefix's and the handoff's when
        the call opens a session; None when any of them is untagged."""
        parts = [turn.channels]
        if self._session_id is None:
            parts += [self._static_channels, self._handoff_channels if self._handoff else ()]
        if any(part is None for part in parts):
            return None
        return sorted({channel for part in parts for channel in part})

    def check_channels(self, turn: GatewayTurn) -> list[str] | None:
        """The call's channels (``call_channels``), checked against the role's declaration when one was given:
        ``channels.ChannelError`` for an untagged part or an undeclared channel."""
        from ..channels import ChannelError, undeclared
        channels = self.call_channels(turn)
        if self._declared is None:
            return channels
        role = self._declared_role
        if channels is None:
            raise ChannelError(f"role {role!r}: a call with an untagged part (its turn, static prefix or handoff): every "
                               f"piece a model is sent is tagged with its channel (mapnav_agent.channels)")
        missing = undeclared(self._declared, channels)
        if missing:
            raise ChannelError(f"role {role!r} is sent {missing}, which its declaration {list(self._declared)} does "
                               f"not name: the contract's Role.sees or the prompt is wrong; nothing was sent")
        return channels

    def start_trip(self, static_text: str | None, static_images: Sequence[str], *,
                   channels: Sequence[str] | None = None) -> None:
        """The trip's static prefix (no call). ``channels``: what its text and pictures show (None: untagged).
        ``static_text`` None (``NO_STATIC_PREFIX``): no static prefix, said explicitly (a method that keeps no
        conversation and asks each step in a fresh session, harnesses/baselines/mapgpt); then ``static_images`` must be
        empty. An empty string is refused: a harness's static text that came out empty is a bug, not a choice."""
        if self._static is not None:
            raise GatewayError("start_trip was already called; use rollover() for a fresh session", kind="state")
        self._check_open()
        if static_text is NO_STATIC_PREFIX:
            if static_images:
                raise GatewayError("a static prefix with pictures needs its text", kind="config")
        elif not isinstance(static_text, str) or not static_text:
            raise GatewayError("static_text must be a nonempty string (NO_STATIC_PREFIX, None, says the trip has no "
                               "static prefix)", kind="config")
        self._static_channels = None if channels is None else tuple(sorted(channels))
        # No static prefix (said explicitly): every call's message is its turn alone.
        self._static = ([] if static_text is NO_STATIC_PREFIX else [("text", static_text)]) + \
            [("image", self._image(path)) for path in static_images]
        self.work_dir.mkdir(parents=True, exist_ok=True)
        self.calls_dir.mkdir(parents=True, exist_ok=True)

    def ask(self, turn: GatewayTurn) -> GatewayReply:
        try:
            return self._ask(turn)
        except GatewayError as exc:
            if exc.record_path is None and not self._sending:   # refused before the call's record was made: unsent
                exc.sent = False
            raise
        finally:
            self._sending = False

    _sending = False          # True from the call's record on (``_ask``): a failure after it is a sent call's

    def _ask(self, turn: GatewayTurn) -> GatewayReply:
        self._check_open()
        if self._static is None:
            raise GatewayError("ask() before start_trip()", kind="state")
        if self.tools is not None:
            offered = sorted(str(schema.get("title")) for schema in self._tools_offered or ())
            if offered != sorted(self.tools):
                raise GatewayError(f"the {self.backend} backend answers with the tools {list(self.tools)}, and this "
                                   f"role is offered {offered}: refused before anything was sent", kind="config")
        channels = self.check_channels(turn)      # an undeclared channel: refused before anything is sent
        first = self._session_id is None
        problem = turn.parts_problem()
        if problem is not None:
            raise GatewayError(problem, kind="config")
        if turn.parts and not self.keeps_block_order and interleaves(turn.parts):
            raise GatewayError(f"the {self.backend} backend cannot keep a turn's blocks in their order (it joins the "
                               f"texts and attaches the pictures), and this turn puts a text after a picture: refused "
                               f"before anything was sent", kind="config")
        turn_parts: list[Part]
        if turn.parts:          # interleaved blocks, in their order
            turn_parts = [(kind, value if kind == "text" else self._image(value)) for kind, value in turn.parts]
        else:
            turn_parts = ([("text", turn.text)] if turn.text else []) + \
                         [("image", self._image(path)) for path in turn.image_paths]
        if not turn_parts:
            raise GatewayError("empty turn", kind="config")
        prefix = list(self._static) + ([("text", self._handoff)] if first and self._handoff else [])
        parts = (prefix if first else []) + turn_parts
        image_bytes = sum(_file_bytes(value) for kind, value in parts if kind == "image")
        if self.passes_image_bound(image_bytes):
            held = self._session_image_bytes
            raise GatewayError(f"refused before the CLI ran: the call's {image_bytes} image bytes would take the "
                               f"session's images from {held} to {held + image_bytes} bytes, past its bound of "
                               f"{self.max_session_image_bytes}", kind=IMAGE_BOUND_KIND)
        client = self.client()
        self._sending = True
        self._calls += 1
        call_dir = self.calls_dir / f"{self._calls:0{CALL_DIR_DIGITS}d}"
        call_dir.mkdir(parents=True, exist_ok=False)
        write_json(call_dir / "request.json", {
            "call_index": self._calls, "backend": self.backend, "model": self.model, "effort": self.effort,
            "session_index": self._session_index, "resume_session_id": self._session_id,
            "first_in_session": first, "includes_static_prefix": first,
            "includes_handoff": bool(first and self._handoff), "turn_text": turn.text,
            "turn_image_paths": [str(p) for p in turn.image_paths],
            "sent_image_paths": [str(value) for kind, value in parts if kind == "image"]}, sort_keys=True,
            ensure_ascii=True)
        prompt_text = TEXT_SEPARATOR.join(value for kind, value in parts if kind == "text")
        (call_dir / "prompt.txt").write_text(prompt_text, encoding="utf-8")
        tools_record = {"tools_used": [dict(entry) for entry in turn.tools]}
        if self._tools_offered is not None:
            tools_record["tools_offered"] = self._tools_offered
        write_json(call_dir / TOOLS_FILE, tools_record, sort_keys=True)
        write_json(call_dir / CHANNELS_FILE, {"channels": channels, "role": self._declared_role,
                                              "declared": None if self._declared is None else list(self._declared)},
                   sort_keys=True)
        started = time.monotonic()
        try:
            inv = self._invoke(parts, self._session_id)
        except subprocess.TimeoutExpired as exc:
            inv = Invocation(None, None, argv=list(exc.cmd), stdout=_text(exc.output), stderr=_text(exc.stderr),
                             error=f"CLI timed out after {self.timeout_s:.0f}s", error_kind="timeout")
        except OSError as exc:
            inv = Invocation(None, None, error=f"CLI could not be launched: {exc}", error_kind="launch")
        except GatewayError as exc:
            inv = Invocation(None, None, error=str(exc), error_kind=exc.kind)
        elapsed = time.monotonic() - started
        if inv.error is None and not (isinstance(inv.raw_text, str) and inv.raw_text.strip()):
            inv.error, inv.error_kind = "CLI returned no reply text", "parse"
        if inv.error is None and not inv.session_id:
            inv.error, inv.error_kind = "CLI reported no session id", "parse"
        usage = self._usage(inv, first=first, elapsed=elapsed, session_id=inv.session_id or self._session_id)
        if client is not None:            # a call through a command-line client: its version and the model snapshot
            usage["client_version"] = client["version"]            # it reported (ledger.model_snapshot)
            usage[SNAPSHOT_FIELD] = model_snapshot(self.model, inv.model_reported)
        usage["prompt_sha256"] = hashlib.sha256(prompt_text.encode("utf-8")).hexdigest()   # its model-visible text
        self._record(call_dir, inv, usage, client)
        self.ledger.append(usage)
        if inv.error:
            raise GatewayError(inv.error, kind=inv.error_kind or "failed", record_path=str(call_dir), usage=usage,
                               provider=inv.provider)
        if first:
            self._session_id, self._handoff = inv.session_id, None
        self._session_image_bytes += image_bytes
        if usage.get("context_tokens") is not None:
            self._context_tokens = usage["context_tokens"]
        return GatewayReply(raw_text=inv.raw_text, usage=usage, record_path=str(call_dir))

    def rollover(self, handoff_text: str, *, channels: Sequence[str] | None = None) -> None:
        """End the current session; the next ask() opens a fresh one: static prefix + ``handoff_text``. ``channels``:
        what the handoff shows (None: untagged)."""
        self._check_open()
        if self._static is None:
            raise GatewayError("rollover() before start_trip()", kind="state")
        self._session_id, self._handoff = None, handoff_text or None
        self._handoff_channels = None if channels is None else tuple(sorted(channels))
        self._session_index += 1
        self._context_tokens = 0
        self._session_image_bytes = 0

    def context_tokens_estimate(self) -> int:
        """Tokens of the current session's context after the last successful call (0 for a new session)."""
        return self._context_tokens

    def passes_image_bound(self, next_image_bytes: int) -> bool:
        """True when the session's image bytes plus ``next_image_bytes`` would pass ``max_session_image_bytes``; never
        on a backend without a bound."""
        return self.max_session_image_bytes is not None and \
            self._session_image_bytes + next_image_bytes > self.max_session_image_bytes

    def rollover_reason(self, next_image_bytes: int = 0) -> str | None:
        """Why the trip should roll over before its next call, which sends ``next_image_bytes`` of images: "context"
        once the context reaches ``rollover_fraction`` of ``context_limit_tokens`` (if known), "image_bytes" when the
        session's image bytes plus ``next_image_bytes`` would pass ``max_session_image_bytes`` (if the backend has
        one); None otherwise."""
        if self.context_limit_tokens and self._context_tokens >= self.rollover_fraction * self.context_limit_tokens:
            return "context"
        if self.passes_image_bound(next_image_bytes):
            return "image_bytes"
        return None

    def should_rollover(self, next_image_bytes: int = 0) -> bool:
        """True when ``rollover_reason(next_image_bytes)`` gives a reason."""
        return self.rollover_reason(next_image_bytes) is not None

    def totals(self) -> dict:
        return ledger_totals(self.ledger.rows())

    def close(self) -> None:
        self._closed = True

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    # -- backend hooks ------------------------------------------------------------------------------
    def client(self) -> dict | None:
        """The version record of the backend's command-line client (``client_version``), asked before each call's
        record is written (probed at the trip's first call, then cached); None for a backend without a client (the
        scripted stand-in), whose calls then record no ``client`` and no ``client_version``."""
        return None

    def _invoke(self, parts: list[Part], resume_id: str | None) -> Invocation:  # pragma: no cover
        raise NotImplementedError

    # -- helpers ------------------------------------------------------------------------------------
    def _check_open(self):
        if self._closed:
            raise GatewayError("gateway is closed", kind="state")

    def _image(self, path) -> Path:
        resolved = Path(path).expanduser().resolve()
        if not resolved.is_file():
            raise GatewayError(f"image not found: {path}", kind="image")
        image_media_type(resolved)
        return resolved

    def _usage(self, inv: Invocation, *, first: bool, elapsed: float, session_id: str | None) -> dict:
        tokens = dict(inv.tokens)
        if tokens.get("context_tokens") is None and tokens.get("input_tokens") is not None:
            tokens["context_tokens"] = tokens["input_tokens"] + (tokens.get("output_tokens") or 0)
        cost, source = inv.cost_usd, ("cli" if inv.cost_usd is not None else None)
        if cost is None and self.prices and tokens.get("input_tokens") is not None:
            cost, source = estimate_cost(tokens, self.prices), "price_table"
        return {"call_index": self._calls, "backend": self.backend, "model": self.model,
                "model_reported": inv.model_reported, "effort": self.effort, "session_id": session_id,
                "session_index": self._session_index, "first_in_session": first, "elapsed_s": round(elapsed, 3),
                **{key: tokens.get(key) for key in ("input_tokens", "cache_read_tokens", "cache_write_tokens",
                                                    "output_tokens", "reasoning_tokens", "context_tokens")},
                "cost_usd": cost, "cost_source": source, "error": inv.error}

    def _record(self, call_dir: Path, inv: Invocation, usage: dict, client: dict | None = None):
        (call_dir / "stdout.txt").write_text(inv.stdout or "", encoding="utf-8")
        (call_dir / "stderr.txt").write_text(inv.stderr or "", encoding="utf-8")
        (call_dir / "reply.txt").write_text(inv.raw_text or "", encoding="utf-8")
        record = {"argv": inv.argv, "returncode": inv.returncode, "error": inv.error, "error_kind": inv.error_kind,
                  "usage": usage}
        if inv.provider is not None:       # the provider's own error, as its client reported it (GatewayError.provider)
            record["provider"] = dict(inv.provider)
        if client is not None:
            record["client"] = client
        write_json(call_dir / "invocation.json", record, sort_keys=True, ensure_ascii=True)


def estimate_cost(tokens: dict, prices: dict) -> float:
    """API-equivalent cost from a price table in USD per million tokens with keys input, cache_read,
    cache_write, output (missing cache prices fall back to the input price)."""
    inp = tokens.get("input_tokens") or 0
    read = tokens.get("cache_read_tokens") or 0
    write = tokens.get("cache_write_tokens") or 0
    out = tokens.get("output_tokens") or 0
    p_in = prices["input"]
    total = ((inp - read - write) * p_in + read * prices.get("cache_read", p_in)
             + write * prices.get("cache_write", p_in) + out * prices["output"])
    return round(total / TOKENS_PER_MTOK, 6)


def _file_bytes(path) -> int:
    """A sent image's size in bytes (0 when it cannot be read: the scripted test gateway may name missing files)."""
    try:
        return Path(path).stat().st_size
    except OSError:
        return 0


def _text(value) -> str:
    if value is None:
        return ""
    return value.decode("utf-8", "replace") if isinstance(value, bytes) else value
