"""What is inside the parentheses of observe(target) and step(actions) besides the env's own: the tools of the outside MCP servers
that a cell's switch ``inside`` names. This bridge is those servers' MCP client; the agent's own client never sees them.

    agent:
      tools:
        inside:
          servers: {signs: {command: [python, mip/tools/map2world/example_outside_tool.py]}}
          observe: [{target: signs, server: signs, tool: read_signs, pass: {views: $look.views}}]
          step: [{kind: go_to, server: signs, tool: go_to, pass: {number: $value}}]

A server's command runs in MIP's folder; ``python`` is this interpreter, and its environment is the MCP client's clean default (no
key or token of the run's reaches it) with the row's ``env`` on top. A row whose server is ``harness`` names a tool the harness serves
itself, an env verb of ``HARNESS_TOOLS`` (Jev as a tool, O85: its key and its charge on the run ledger stay on the harness's side;
the routes ablation's tool, fw-22, which reads the method's parse there),
inside observe's parentheses only. A row's ``pass`` holds the tool's arguments, each ``$`` token filled when the tool is called:
``$value`` (the action's value, or the value the model gives observe for a target whose row passes it: observe then takes a second
argument) or what the env's ``inputs`` verb serves (mip_nav.env.TOKENS):
``$map.path``, ``$look.views`` (the last look's pictures as the model was sent them) and, in a run whose type of input holds depth
(``tool_input=rgbd``), ``$look.views_depth`` (those views with each camera's depth file and calibration).
``$odom.trace`` is available in both input types: {seed, captures}, the first observation's method-side odometry
and one {t_s, x_m, y_m, yaw_rad} after each action that ran (none for a refusal). Before the run, mip_nav
refuses a cell whose tokens the run's type is not the first to hold (``tokens`` below; mip_nav.cli.check_options). An observe tool answers
what the model reads; a step tool answers ``{"motion": [{"turn": d} or {"walk": m}, ...]}``, action primitives, which the env runs
through the point controller under the same bounds as the model's own: a tool never moves the robot itself. Each call has a time
limit, and its text goes on the record the leak scan reads, as any tool's. It is not a sandbox: the file system stays readable.
"""

from __future__ import annotations

import asyncio
import base64
import json
import sys
import threading
from typing import Any

from mip.core.paths import REPO_ROOT
from mip.core.toolset import Session

START_TIMEOUT_S = 120.0
CALL_TIMEOUT_S = 300.0
HARNESS = "harness"          # a row's server that is the harness itself: its env serves the tool, one verb each
HARNESS_TOOLS = ("jev", "routes")     # the tools the harness serves inside observe's parentheses (mip_nav.env.Map2WorldEnv: jev, O85;
                                      # routes, the routes ablation, fw-22)
OVER = "the episode is over"
POSITION = (
    "you are right now {fx}% of the way across the map from its left edge and {fy}% of the way down from its top edge, "
    "facing {h} degrees clockwise from the map's up direction"
)


class Refusal(ValueError):
    """Words for the model: the call is answered, and nothing went wrong but what it asked."""


def picture(jpeg: str) -> Any:
    """A JPEG's base64 as an MCP image, asked to reach the model as it is: the Codex CLI shrinks a picture past 1600 pixels without this."""
    from mcp.types import ImageContent

    return ImageContent(type="image", data=jpeg, mimeType="image/jpeg", _meta={"codex/imageDetail": "original"})


class OutsideServer:
    """One outside MCP server over stdio, held open on a loop of its own: the tools of FastMCP's bridge are plain calls."""

    def __init__(self, name: str, spec: dict[str, Any]) -> None:
        self.name = name
        self._loop = asyncio.new_event_loop()
        self._ready = threading.Event()
        self._session: Any = None
        self._error: BaseException | None = None
        threading.Thread(
            target=self._loop.run_until_complete, args=(self._serve(spec),), daemon=True
        ).start()
        if not self._ready.wait(float(spec.get("start_timeout_s") or START_TIMEOUT_S)):
            raise RuntimeError(f"outside server {name}: not up in time")
        if self._error is not None:
            raise RuntimeError(f"outside server {name}: {self._error!r}")

    async def _serve(self, spec: dict[str, Any]) -> None:
        from mcp import ClientSession, StdioServerParameters
        from mcp.client.stdio import stdio_client

        command = [sys.executable if word == "python" else str(word) for word in spec["command"]]
        params = StdioServerParameters(command=command[0], args=command[1:], env=spec.get("env"), cwd=REPO_ROOT)
        try:
            async with stdio_client(params) as (read, write):
                async with ClientSession(read, write) as session:
                    await session.initialize()
                    self._session = session
                    self._ready.set()
                    await asyncio.Event().wait()  # held until the bridge exits
        except BaseException as exc:  # noqa: BLE001 - told to the caller, in its thread
            self._error = exc
            self._ready.set()

    def call(self, tool: str, arguments: dict[str, Any], timeout_s: float) -> list[Any]:
        """The tool's answer as MCP content: its texts, and its pictures as images."""
        future = asyncio.run_coroutine_threadsafe(self._session.call_tool(tool, arguments), self._loop)
        answer = future.result(timeout_s)
        if answer.isError:
            raise RuntimeError(f"{tool}: {' '.join(getattr(c, 'text', '') for c in answer.content)}")
        parts: list[Any] = []
        for item in answer.content:
            if item.type == "text":
                parts.append(item.text)
            elif item.type == "image":
                parts.append(picture(item.data))
        return parts


def filled(value: Any, sources: dict[str, Any]) -> Any:
    """A row's ``pass``, each ``$`` token replaced by its value."""
    if isinstance(value, str) and value.startswith("$"):
        if value not in sources:
            raise ValueError(f"{value} is not served in this run: its type of input does not hold what it reads")
        return sources[value]
    if isinstance(value, dict):
        return {key: filled(item, sources) for key, item in value.items()}
    if isinstance(value, list):
        return [filled(item, sources) for item in value]
    return value


def tokens(table: dict[str, Any]) -> set[str]:
    """Every ``$`` token the rows of a table pass (what ``filled`` fills), which mip_nav checks against the run's type of input."""
    found: set[str] = set()

    def walk(value: Any) -> None:
        if isinstance(value, str) and value.startswith("$"):
            found.add(value)
        elif isinstance(value, dict):
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    for side in ("observe", "step"):
        for row in table.get(side) or []:
            walk(row.get("pass") or {})
    return found


class Inside:
    """The table of one session: its outside targets and action kinds. A cell without the switch has none."""

    def __init__(self, s: Session) -> None:
        self.s = s
        self.table: dict[str, Any] = s.options.get("inside") or {}
        self.targets = {row["target"]: row for row in self.table.get("observe", [])}
        self.kinds = {row["kind"]: row for row in self.table.get("step", [])}
        self._servers: dict[str, OutsideServer] = {}
        for row in self.targets.values():
            if row.get("server") == HARNESS and row.get("tool") not in HARNESS_TOOLS:
                raise ValueError(f"the harness serves {list(HARNESS_TOOLS)} inside observe, not {row.get('tool')!r}")
        if any(row.get("server") == HARNESS for row in self.kinds.values()):
            raise ValueError("the harness serves its tools inside observe's parentheses only, not step's")

    def takes_value(self, target: str) -> bool:
        """Whether a target inside observe takes the model's value: its row passes ``$value``."""
        return "$value" in tokens({"observe": [self.targets[target]]})

    @property
    def takes_values(self) -> bool:
        """Whether any target inside observe takes the model's value, so that observe has its second argument."""
        return any(self.takes_value(target) for target in self.targets)

    def _call(self, row: dict[str, Any], value: Any) -> list[Any]:
        sources = {"$value": value, **self.s.call("inputs")}
        arguments = filled(row.get("pass") or {}, sources)
        if row["server"] == HARNESS:
            answer = self.s.call(row["tool"], **arguments)
            if answer.get("over"):
                return [OVER]
            if "refused" in answer:
                raise Refusal(answer["refused"])
            if "failed" in answer:
                raise RuntimeError(answer["failed"])
            return [answer["text"]]
        name = row["server"]
        if name not in self._servers:
            self._servers[name] = OutsideServer(name, self.table["servers"][name])
        timeout_s = float(row.get("timeout_s") or CALL_TIMEOUT_S)
        return self._servers[name].call(row["tool"], arguments, timeout_s)

    def look(self, target: str, value: Any = None) -> list[Any]:
        """A target's answer inside observe, for the model (``value``: the model's, for a target that takes it)."""
        return self._call(self.targets[target], value)

    def motion(self, kind: str, value: Any) -> list[dict[str, Any]]:
        """An outside action's answer: its action primitives, typed (a model's walk and turn are the same two)."""
        answer = self._call(self.kinds[kind], value)
        motion = json.loads(" ".join(part for part in answer if isinstance(part, str))).get("motion")
        if not (
            isinstance(motion, list)
            and motion
            and all(isinstance(m, dict) and len(m) == 1 and next(iter(m)) in ("walk", "turn") for m in motion)
        ):
            raise ValueError('a step-side tool answers {"motion": [{"turn": d} or {"walk": m}, ...]}')
        return motion


def inside_of(s: Session) -> Inside:
    """The session's one table, which observe and step share (and so an outside server they both reach)."""
    if "inside" not in s.notes:
        s.notes["inside"] = Inside(s)
    return s.notes["inside"]
