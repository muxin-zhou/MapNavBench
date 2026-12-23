"""TripRecorder: a recorder (mip.core.callbacks.base) that tells the env each model call as the seat's stream shows it, in its order: when
it begins and what it reads (the briefing, then each tool's result), when its reply has been seen and what it used, and at the session's end
the totals the seat settles on. The env's records are the benchmark's: its event log, its call folders (which the leak scan and the picture
check read), and its ledger, which charges each call and ends the trip at a cap.

What a call used comes from the seat's own record of the session, not its stream, because the caps read it. The Claude CLI's stream gives a
message's output as it stood when the message began (a real session of 37 calls: 352 output tokens against 10,453 in its result); the last row
of that message in the CLI's session file holds the whole (the same 10,453). The Codex CLI's stream tells tokens once, at the session's end;
its rollout file holds each model response's usage and the running totals. So a call is told when the first tool result of its reply is seen, by
when a tool has run and these records hold it, and the same records settle a session that was stopped before it could settle itself. A record
not flushed yet is not waited for, since the session runs on meanwhile: the Claude seat's stream still has the prompt whole, and a Codex response
goes on the next call's row, so no row ever holds two prompts (the context stop reads them) and the totals hold at the end. mini keeps no such
record: it tells at the session's end. One rule prices all three: the run's pinned table (prices.py), never litellm's; MIP's own pricing
(mip.core.pricing) keeps the token bookkeeping only.

A hook that raises is recorded by the runner and the run goes on (mip.core.callbacks.base).
"""

from __future__ import annotations

from collections import deque
import contextlib
import json
import os
from pathlib import Path
import signal
import threading
import time
from typing import Any, Callable, Iterator

from mip.core.callbacks.base import Callback
from mip.core.envclient import EnvClient
from mip.core.pricing import add_anthropic_usage, billing_from_usage, ledger_totals
from mip.tools.map2world.prices import pinned_price, pinned_rates

VERB_TIMEOUT_S = 900.0  # a verb waits for the one before it: a long walk in the simulator
CLAUDE, CODEX = "claude-sdk", "codex"  # the seats' adapter names, as a session_inputs record says them


def goes_with(parent: int) -> None:
    """If the trip's process dies with no chance to stop this run (a kill), nothing answers the model's tools or charges its calls, and the model
    would go on paying: what this run started goes down here, and the run with it."""
    while os.getppid() == parent:
        time.sleep(1.0)
    for task in Path("/proc/self/task").glob("*/children"):
        with contextlib.suppress(OSError):
            for child in task.read_text().split():
                with contextlib.suppress(OSError):
                    if os.getpgid(int(child)) == int(child):
                        os.killpg(int(child), signal.SIGTERM)
                    else:
                        os.kill(int(child), signal.SIGTERM)
    os._exit(1)


class Tail:
    """A growing JSONL file of the seat's, read on from where the last read stopped, whole lines only; ``find`` is asked until it is there."""

    def __init__(self, find: Callable[[], Path | None]) -> None:
        self._find = find
        self._path: Path | None = None
        self._offset = 0

    def rows(self) -> Iterator[dict[str, Any]]:
        self._path = self._path or self._find()
        if self._path is None:
            return
        try:
            with self._path.open("rb") as file:
                file.seek(self._offset)
                data = file.read()
        except OSError:
            return
        whole = data[: data.rfind(b"\n") + 1]
        self._offset += len(whole)
        for line in whole.splitlines():
            with contextlib.suppress(ValueError):
                row = json.loads(line)
                if isinstance(row, dict):
                    yield row


def pinned_cli(adapter: Any) -> dict[str, Any] | None:
    """The CLI a seat runs, as the seat pinned it at prepare (mip.harnesses.base.cli_pin: its path, its native binary's sha256 and what its
    ``--version`` printed, probed once; the SDK's bundled CLI: its version alone); None for a seat that runs none (mini)."""
    cli = (getattr(adapter, "inherent", None) or {}).get("cli")
    return {key: cli.get(key) for key in ("path", "sha256", "version")} if isinstance(cli, dict) else None


def claude_session(session_id: str) -> Path | None:
    return next((Path.home() / ".claude" / "projects").glob(f"*/{session_id}.jsonl"), None)


def codex_rollout(home: Path) -> Path | None:
    return next(home.glob("sessions/**/rollout-*.jsonl"), None)


class TripRecorder(Callback):
    def __init__(self) -> None:
        self._env: EnvClient | None = None
        self._seat: str | None = None
        self._model: str | None = None
        self._price_keys: dict[str, str] | None = None
        self._waiting = 0  # the tool calls of the last reply not answered yet
        self._held: dict[str, Any] | None = None  # the reply seen, not yet told: {"id", "usage", "reply", "model" (the id the client reported)}
        self._client: dict[str, Any] | None = None  # the CLI the seat runs, as the seat pinned it at prepare; None: a seat with none (mini)
        self._closed: set[Any] = set()  # the Claude SDK's messages already told
        self._session: str | None = None
        self._tail: Tail | None = None  # the seat's own record of the session ...
        self._messages: dict[Any, dict[str, Any]] = {}  # ... the Claude CLI's: each message's usage ...
        self._responses: deque[dict[str, Any]] = deque()  # ... the Codex CLI's: each response's usage, not yet told ...
        self._totals: dict[str, Any] | None = None  # ... and the running totals
        self._result: dict[str, Any] = {}  # the Claude SDK's ResultMessage
        self._turn_failed: str | None = None  # the Codex CLI's turn.failed
        self._settled = False
        self._codex_home: Path | None = None

    def on_run_start(self, run: Any) -> None:
        threading.Thread(target=goes_with, args=(os.getppid(),), daemon=True).start()
        self._client = pinned_cli(run.adapter)
        model = run.app["agent"]["model"]
        self._model = model["id"]
        self._price_keys = {model["id"]: str(model["price"])} if model.get("price") else None
        with contextlib.suppress(Exception):  # its table loads now, not under the first call: that would hold this loop while the session runs on, past its caps
            pinned_rates(model["id"], model.get("price"))

    def on_episode_start(self, ep: Any) -> None:
        self._env = EnvClient(ep.server_url, timeout_s=VERB_TIMEOUT_S)
        self._codex_home = (ep.run_dir or ep.raw_dir.parent) / "codex_home" / f"episode_{ep.index}"

    def _tell(self, verb: str, **kwargs: Any) -> None:
        assert self._env is not None
        self._env.call_sync(verb, **kwargs)

    def _priced(self, usage: Any) -> tuple[dict[str, int] | None, float | None]:
        ledger = billing_from_usage(usage, self._model) if usage else None
        return (ledger_totals(ledger), pinned_price(ledger, self._price_keys)[0]) if ledger else (None, None)

    # -- the seat's own record of the session --------------------------------------------------------------------------------------------
    def _read_record(self) -> None:
        if self._seat == CLAUDE and self._session and self._tail is None:
            session = self._session
            self._tail = Tail(lambda: claude_session(session))
        elif self._seat == CODEX and self._tail is None:
            home = self._codex_home
            self._tail = Tail(lambda: codex_rollout(home))
        for row in self._tail.rows() if self._tail is not None else ():
            message, payload = row.get("message"), row.get("payload")
            if row.get("type") == "assistant" and isinstance(message, dict) and message.get("usage"):
                self._messages[message.get("id")] = message["usage"]
            elif isinstance(payload, dict) and payload.get("type") == "token_count" and (payload.get("info") or {}).get("total_token_usage"):
                self._totals = payload["info"]["total_token_usage"]
                self._responses.append(payload["info"].get("last_token_usage") or {})

    def _record_totals(self) -> dict[str, Any] | None:
        """The session's usage so far as its own record holds it, in a shape mip.core.pricing reads; None when it holds none."""
        self._read_record()
        if self._messages:
            ledger: dict[str, Any] = {}
            for usage in self._messages.values():
                add_anthropic_usage(ledger, self._model, usage)
            return {"billing": ledger}
        return self._totals

    def _used(self, held: dict[str, Any]) -> tuple[dict[str, int] | None, float | None]:
        """What a reply used: the Claude CLI's record of its message (each row of a message is written whole, when it has ended), else its stream's; the
        Codex CLI's next response not told; mini's not yet."""
        self._read_record()
        if self._seat == CLAUDE:
            return self._priced(self._messages.get(held["id"]) or held["usage"])
        return self._priced(self._responses.popleft()) if self._responses else (None, None)

    # -- the calls ----------------------------------------------------------------------------------------------------------------------
    def _tell_reply(self) -> None:
        if self._held is not None:
            held, self._held = self._held, None
            self._closed.add(held["id"])
            tokens, usd = self._used(held)
            self._tell("replied", tokens=tokens, cost_usd=usd, session_id=self._session, reply=json.dumps(held["reply"], sort_keys=True),
                       model=held.get("model"))

    def _failure(self, result: dict[str, Any]) -> dict[str, Any] | None:
        """What the seat reports of a session that failed, read as the framework's gateways read it: the API's HTTP status or a refusal, the Claude
        CLI's; a failed turn, the Codex CLI's. ``is_error`` alone says nothing: the Claude SDK sets it on a clean session too."""
        answer = self._result
        message = str(answer.get("result") or result.get("error") or "the session failed")
        if answer.get("api_error_status") is not None and answer.get("is_error"):
            return {"message": message, "status": answer["api_error_status"]}
        if answer.get("stop_reason") == "refusal":
            return {"message": message, "refusal": True}
        return {"message": self._turn_failed} if self._turn_failed else None

    def on_event(self, ep: Any, kind: str, rec: dict[str, Any]) -> None:
        if kind == "session_inputs":
            self._seat = rec.get("harness")
            self._tell("told", text=f"{rec['system_prompt']}\n\n{rec['first_prompt']}", tools=rec.get("tool_schemas"), asks=True,
                       client=self._client)
        elif kind == "system_init":
            self._session = rec.get("thread_id") or self._session
        elif kind == "tool_use":
            self._waiting += 1
            if self._seat != CLAUDE:
                self._held = self._held or {"id": rec.get("id"), "usage": None, "reply": [], "model": None}  # the Codex CLI names no model
                self._held["reply"].append(rec.get("input"))
        elif kind == "tool_result":
            self._tell_reply()
            self._waiting = max(self._waiting - 1, 0)
            self._tell("told", text="\n\n".join(str(text) for text in rec.get("texts") or []), asks=self._waiting == 0)
        elif kind == "driver_error":
            error = rec.get("error")
            if isinstance(error, dict) and error.get("type") == "turn.failed":
                self._turn_failed = str((error.get("error") or {}).get("message") or "the turn failed")
        elif kind == "result":
            self._settle(rec.get("result") or {})

    def _settle(self, result: dict[str, Any]) -> None:
        """The session ended by itself: its call still open reads the last reply, and takes up what the rows so far do not hold."""
        tokens, usd = self._priced(result.get("usage"))
        kept, kept_usd = self._priced(self._record_totals())    # a fuse's result may not count the call it stopped at, and a killed Codex says nothing
        if kept is not None:
            tokens = kept if tokens is None else {key: max(value, kept.get(key, 0)) for key, value in tokens.items()}
            usd = kept_usd if usd is None or kept_usd is None else max(usd, kept_usd)
        source = "price_table"
        if result.get("cost_usd") is not None:  # the CLI's own figure, where it gives one
            usd, source = result["cost_usd"], "cli"
        held, self._held = self._held, None
        reply = None if held is None else json.dumps(held["reply"], sort_keys=True)
        self._settled = True
        self._tell("settled", tokens=tokens, cost_usd=usd, session_id=result.get("thread_id") or self._session, reply=reply,
                   failure=self._failure(result), model=None if held is None else held.get("model"), cost_source=source)

    def on_episode_end(self, ep: Any, record: dict[str, Any] | None) -> None:
        """A session stopped before it could settle: the reply seen, and what its own record holds."""
        if not self._settled:
            self._settled = True
            self._tell_reply()
            tokens, usd = self._priced(self._record_totals())
            self._tell("settled", tokens=tokens, cost_usd=usd, session_id=self._session, reply=None, stopped=True, cost_source="price_table")

    def on_raw(self, ep: Any, rec: Any) -> None:
        if self._seat != CLAUDE:
            return
        message = rec.get("msg") or {}
        if rec.get("type") == "ResultMessage":
            self._result = message
        if rec.get("type") != "AssistantMessage":
            return
        self._session = message.get("session_id") or self._session
        identity = message.get("message_id")
        if identity in self._closed:
            return
        if self._held is not None and self._held["id"] != identity:  # a reply with no tool call, and another after it
            self._tell_reply()
        content = message.get("content") or []
        if self._held is None:
            self._held = {"id": identity, "usage": message.get("usage"), "reply": content, "model": message.get("model")}
        else:
            self._held["reply"] = [*self._held["reply"], *content]
            self._held["usage"] = message.get("usage") or self._held["usage"]
            self._held["model"] = message.get("model") or self._held.get("model")
