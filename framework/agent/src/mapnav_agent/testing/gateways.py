"""Offline scripted gateway for tests.

It runs the same session/record/ledger/rollover logic as the CLI backends, but replies from a script:
a sequence of reply texts (consumed in order) or a callable ``(turn, index) -> str``. Every call is kept
in ``self.turns`` (text, image paths, session index, whether the static prefix was included) and gets a
plausible usage dict: the previous context is served from the "cache", the new part is written to it. Like the Codex
CLI it has no bound on a session's image bytes unless ``max_session_image_bytes`` gives one (as the Claude CLI's).

The stand-in of Jev's API is ``ScriptedJevAPI`` (the real ``gateways.jev`` gateway's ``transport``), its replies
``jev_reply``.
"""
from __future__ import annotations

from collections import deque
import copy
from pathlib import Path
from typing import Callable, Sequence
import uuid

from ..gateways.base import TEXT_SEPARATOR, GatewayError, GatewayTurn, Invocation, Part, SessionGateway
from ..gateways.jev import QUESTIONS

CHARS_PER_TOKEN = 4          # rough text token estimate
TOKENS_PER_IMAGE = 800       # rough per-image token estimate

ScriptFn = Callable[[GatewayTurn, int], str]


class ScriptedGateway(SessionGateway):
    backend = "scripted"
    keeps_block_order = True    # its record keeps the blocks' order (``turns[i]["blocks"]``), as the Claude CLI sends it

    def __init__(self, *, model: str = "scripted", effort: str = "none", trip_dir, replies: Sequence[str] | ScriptFn,
                 max_session_image_bytes: int | None = None, refuse_before_sending: Sequence[int] = (), **kwargs):
        super().__init__(model=model, effort=effort, trip_dir=trip_dir, **kwargs)
        self.max_session_image_bytes = max_session_image_bytes
        # the asks (counted from 1, every ask that passes the gateway's own checks) refused before anything is sent,
        # as a client that cannot be launched would be: no call record, GatewayError.sent False
        self.refuse_before_sending, self._asks = frozenset(refuse_before_sending), 0
        self._script = replies if callable(replies) else deque(replies)
        self.turns: list[dict] = []
        self._context = 0

    def rollover(self, handoff_text: str, *, channels=None) -> None:
        super().rollover(handoff_text, channels=channels)
        self._context = 0

    def client(self):
        self._asks += 1
        if self._asks in self.refuse_before_sending:
            raise GatewayError("the scripted client could not be launched (refused before sending)", kind="launch")
        return None

    def _invoke(self, parts: list[Part], resume_id):
        texts = [value for kind, value in parts if kind == "text"]
        images = [str(value) for kind, value in parts if kind == "image"]
        index = len(self.turns)
        turn = GatewayTurn(text=texts[-1] if texts else "", image_paths=tuple(images))
        self.turns.append({"index": index, "text": TEXT_SEPARATOR.join(texts), "image_paths": images,
                           "session_index": self.session_index, "first_in_session": resume_id is None,
                           "blocks": [kind for kind, _ in parts]})
        if callable(self._script):
            reply = self._script(turn, index)
        elif self._script:
            reply = self._script.popleft()
        else:
            raise GatewayError("scripted gateway ran out of replies", kind="state")
        if isinstance(reply, BaseException):
            raise reply
        new = sum(len(t) for t in texts) // CHARS_PER_TOKEN + TOKENS_PER_IMAGE * len(images)
        out = len(reply) // CHARS_PER_TOKEN
        tokens = {"input_tokens": self._context + new, "cache_read_tokens": self._context, "cache_write_tokens": new,
                  "output_tokens": out, "reasoning_tokens": 0}
        self._context += new + out
        return Invocation(raw_text=reply, session_id=resume_id or f"scripted-{uuid.uuid4()}", tokens=tokens,
                          model_reported=self.model, argv=["<scripted>"], returncode=0)

    def _image(self, path) -> Path:   # scripted turns may name images that do not exist
        return Path(path)


def jev_reply(action: str = "observe_world", turn: str = "0", walk: str = "0", *, input_tokens: int = 1_000,
              output_tokens: int = 12, model: str = "jev-1.14.0") -> dict:
    """What Jev's API answers the backend's questions (``gateways.jev.QUESTIONS``), certain of these choices."""
    def answer(name: str, choice: str) -> dict:
        return {"type": "choice", "choice": choice, "confidence": 0.9,
                "probabilities": {option: float(option == choice) for option in QUESTIONS[name]["criteria"]}}
    return {"model": model, "answers": {"action": answer("action", action), "turn": answer("turn", turn),
                                        "walk": answer("walk", walk)},
            "usage": {"input_tokens": input_tokens, "output_tokens": output_tokens}}


class ScriptedJevAPI:
    """Jev's API as ``JevGateway``'s ``transport``: each request gets the next reply of the script (a callable
    ``(body, index)`` gives it; an exception is raised); ``bodies`` and ``headers`` keep what each request sent."""

    def __init__(self, replies):
        self.script = replies if callable(replies) else deque(replies)
        self.bodies: list[dict] = []
        self.headers: list[dict] = []

    def __call__(self, body: dict, headers: dict):
        self.bodies.append(copy.deepcopy(body))
        self.headers.append(dict(headers))
        reply = self.script(body, len(self.bodies) - 1) if callable(self.script) else self.script.popleft()
        if isinstance(reply, BaseException):
            raise reply
        return reply
