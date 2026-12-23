"""Codex CLI backend (``codex exec --json``), one persistent session per trip.

For codex-cli 0.155.1 with a ChatGPT login:

- first call of a session: ``codex exec [options] --image <png>... -- -`` (prompt on stdin); the session
  id is the ``thread_id`` of the ``thread.started`` event;
- later calls: ``codex exec resume [options] --image <png>... -- <thread_id> -`` (resume accepts
  ``--image`` too, so turn images attach directly);
- read-only sandbox, approval ``never``, every tool/feature that gives the model tools or extra context
  disabled, no user config (``--ignore-user-config``: model and effort come only from here), no project
  docs (AGENTS.md), model via ``-m``, effort via ``-c model_reasoning_effort=...``;
- ``--strict-config`` is NEVER passed (it rejects the user's ``cloud.skills`` config field);
- all calls run from the trip's ONE fixed working directory.

Message layout: the CLI places every image of a message BEFORE its text, so a call sends the images in
logical order (static images, then turn images) followed by one text: static text, [handoff], turn text.
Image paths must not contain commas (the CLI splits ``--image`` values at commas).
"""
from __future__ import annotations

import json
from pathlib import Path

from ..seats.registry import SEATS
from .base import (CLI_EFFORTS, DEFAULT_MODEL_TIMEOUT_S, TEXT_SEPARATOR, GatewayError, Invocation, Part, SessionGateway,
                   child_environment, client_version, json_lines, nonneg_int)

CODEX_EFFORTS = ("none", "minimal", *CLI_EFFORTS)   # sent unchanged
DEFAULT_EXECUTABLE = SEATS["codex"].default_cli      # the seat's, so its row identity hashes this binary
DEVELOPER_INSTRUCTIONS = ("You interpret supplied images and text. Follow the instructions given in this "
                          "conversation and answer exactly in the requested format. Do not call tools.")
# Features that give the model tools or add context to the request (all known to codex-cli 0.155.1;
# an unknown name fails the CLI visibly). Unbounded connection retries are off so a lost network ends
# the call instead of hanging until the timeout.
DISABLED_FEATURES = (
    "apps", "browser_use", "code_mode", "code_mode_only", "computer_use", "context_management",
    "current_time_reminder", "deferred_executor", "goals", "hooks", "image_generation", "in_app_browser",
    "memories", "multi_agent", "multi_agent_v2", "plugins", "request_permissions_tool", "shell_snapshot",
    "shell_tool", "skill_search", "sleep_tool", "standalone_web_search", "token_budget", "tool_suggest",
    "unbounded_connection_retries", "unified_exec", "view_image", "workspace_dependencies")
SETTINGS = ('sandbox_mode="read-only"', 'approval_policy="never"', 'web_search="disabled"',
            "project_doc_max_bytes=0", "skills.include_instructions=false",
            "tools.experimental_request_user_input.enabled=false", "tools.update_plan.enabled=false",
            "include_environment_context=false", "include_permissions_instructions=false")
INCOMPLETE_PREFIX = "Incomplete response returned"


class CodexCLIGateway(SessionGateway):
    backend = "codex"
    keeps_block_order = False   # its texts go on stdin, joined, and its pictures as --image flags: no interleaving

    @classmethod
    def check_config(cls, *, model, effort, trip_dir, timeout_s=DEFAULT_MODEL_TIMEOUT_S) -> None:
        if effort not in CODEX_EFFORTS:
            raise GatewayError(f"Codex CLI effort must be one of {CODEX_EFFORTS}, got {effort!r}", kind="config")
        super().check_config(model=model, effort=effort, trip_dir=trip_dir, timeout_s=timeout_s)
        if "," in str(Path(trip_dir).resolve()):
            raise GatewayError("trip_dir holds a comma, at which the Codex CLI splits image paths", kind="config")

    def __init__(self, *, model: str, effort: str, trip_dir, executable: str = DEFAULT_EXECUTABLE,
                 codex_home: str | None = None, developer_instructions: str = DEVELOPER_INSTRUCTIONS, **kwargs):
        super().__init__(model=model, effort=effort, trip_dir=trip_dir, **kwargs)
        self.executable, self.developer_instructions = executable, developer_instructions
        self.codex_home = str(Path(codex_home).expanduser().resolve()) if codex_home else None
        self._cumulative: dict[str, dict] = {}   # session id -> last cumulative usage the CLI reported

    def argv(self, images: list[Path], resume_id: str | None) -> list[str]:
        argv = [self.executable, "exec", *(["resume"] if resume_id else []), "--json", "--skip-git-repo-check",
                "--ignore-user-config", "--ignore-rules", "-m", self.model,
                "-c", f"model_reasoning_effort={json.dumps(self.effort)}",
                "-c", "developer_instructions=" + json.dumps(self.developer_instructions)]
        for setting in SETTINGS:
            argv += ["-c", setting]
        for feature in DISABLED_FEATURES:
            argv += ["--disable", feature]
        for path in images:
            argv += ["--image", str(path)]
        return argv + ["--", *([resume_id] if resume_id else []), "-"]

    def _invoke(self, parts: list[Part], resume_id):
        images = [Path(value) for kind, value in parts if kind == "image"]
        if any("," in str(path) for path in images):
            raise GatewayError("the Codex CLI splits image paths at commas", kind="image")
        text = TEXT_SEPARATOR.join(value for kind, value in parts if kind == "text")
        argv = self.argv(images, resume_id)
        result = self.transport(argv, input_text=text, cwd=str(self.work_dir), timeout_s=self.timeout_s,
                                env=self.environment())
        inv = parse_codex_events(result.stdout)
        inv.argv, inv.stdout, inv.stderr = argv, result.stdout or "", result.stderr or ""
        inv.returncode = result.returncode
        if resume_id:
            if inv.session_id not in (None, resume_id):
                inv.error = inv.error or f"CLI answered in thread {inv.session_id}, expected {resume_id}"
                inv.error_kind = inv.error_kind or "parse"
            inv.session_id = resume_id
        if result.returncode != 0:
            inv.error = f"CLI exited {result.returncode}" + (f": {inv.error}" if inv.error else "")
            inv.error_kind = inv.error_kind if inv.error_kind in ("failed", "truncated") else "exit"
        if inv.session_id and inv.tokens.get("input_tokens") is not None:
            inv.tokens = self._per_call(inv.session_id, inv.tokens)
        return inv

    def environment(self) -> dict:
        """A call's environment: ``child_environment`` with this gateway's ``CODEX_HOME`` when it has one."""
        return child_environment({"CODEX_HOME": self.codex_home} if self.codex_home else None)

    def client(self) -> dict:
        """The Codex CLI's version (``client_version``), asked as a call runs: through the call's transport, from the
        trip's working directory, with the call's environment (``environment``)."""
        return client_version(self.executable, transport=self.transport, cwd=str(self.work_dir),
                              env=self.environment())

    def _per_call(self, session_id: str, cumulative: dict) -> dict:
        """Session-cumulative CLI usage -> this call's usage (difference to the session's previous report).
        Tokens of a failed call without a report are attributed to the next successful call."""
        previous = self._cumulative.get(session_id, {})
        self._cumulative[session_id] = dict(cumulative)
        tokens = {key: None if value is None else value - (previous.get(key) or 0)
                  for key, value in cumulative.items() if key != "context_tokens"}
        tokens["context_tokens"] = tokens["input_tokens"] + (tokens.get("output_tokens") or 0)
        return tokens


def parse_codex_events(stdout: str) -> Invocation:
    """Final agent message, thread id and usage from ``codex exec --json`` events.

    ``turn.completed.usage`` is CUMULATIVE over the whole session (verified on codex-cli 0.155.1: a
    resumed turn reports the sum of all turns so far); :class:`CodexCLIGateway` turns it into per-call
    numbers. ``input_tokens`` INCLUDES ``cached_input_tokens``; ``output_tokens`` includes
    ``reasoning_output_tokens``. Error events are notices (e.g. reconnects); only ``turn.failed`` or a
    missing ``turn.completed`` fails the call.
    """
    events = json_lines(stdout)
    thread = next((e.get("thread_id") for e in events if e.get("type") == "thread.started"), None)
    items = [e["item"] for e in events if e.get("type") == "item.completed" and isinstance(e.get("item"), dict)]
    messages = [item.get("text") for item in items if item.get("type") == "agent_message"]
    completed = [e for e in events if e.get("type") == "turn.completed"]
    failed = [(e.get("error") or {}).get("message") for e in events if e.get("type") == "turn.failed"]
    usage = (completed[-1].get("usage") or {}) if completed else {}
    inp = nonneg_int(usage.get("input_tokens")) or None   # every call has a prompt: 0 means "not reported"
    out = nonneg_int(usage.get("output_tokens")) if inp else None
    tokens = {"input_tokens": inp, "cache_read_tokens": nonneg_int(usage.get("cached_input_tokens")) if inp else None,
              "cache_write_tokens": nonneg_int(usage.get("cache_write_input_tokens")) if inp else None,
              "output_tokens": out,
              "reasoning_tokens": nonneg_int(usage.get("reasoning_output_tokens")) if inp else None,
              "context_tokens": None if inp is None else inp + (out or 0)}
    inv = Invocation(raw_text=messages[-1] if messages else None, session_id=thread, tokens=tokens)
    if failed:
        message = failed[-1] or "turn failed"
        kind = "truncated" if isinstance(message, str) and message.startswith(INCOMPLETE_PREFIX) else "failed"
        inv.error, inv.error_kind = f"CLI turn failed: {message}", kind
    elif not completed:
        inv.error, inv.error_kind = "CLI emitted no turn.completed event", "parse"
    return inv
