"""ask_where(): the robot asks a person nearby where it is on its map and which way it faces (mip_nav's option ``ask_where=<questions>``,
in its labelled oracle row ``oracle-ask-where``; one skill as its own MCP tool, beside observe and step). The env answers
(``mip_nav.env.Map2WorldEnv.ask_where_call``) from one read of the relay's pose, the oracle level's (O102: where the level's drawing
draws it), as the oracle level's numbers (``position``); this module tells them in the oracle level's own words (``inside.POSITION``,
O75), as observe and step do there, then the env's count of the questions left (its ``text``). A question past the run's count reads
nothing: its answer is the env's ``text`` alone. It moves nothing and takes no argument. Offered only when the trip adds it to the
cell's tools by override (``agent.tools.use``, with its description as ``prompts.tools.ask_where.text``): no cell names it, so observe
and step, and every other run's tool list, stay as they are. After the trip's end, or a failure of ours, it answers in the one words
of the end (``OVER``), as observe does."""

from __future__ import annotations

from typing import Any

from mip.core.toolset import Session
from mip.tools.map2world.inside import OVER, POSITION

NAME = "ask_where"
#: slots, the prompts group's tools.ask_where: text, the framework registry's words for the tool (its ASK_WHERE_DESCRIPTION), which
#: the trip gives as an override (mip_nav.trip)
DESCRIPTION = "{text}"


def register(mcp: Any, s: Session, description: str) -> None:
    def ask_where_call() -> list:
        s.tool_calls += 1
        if s.episode_over:
            return [OVER]
        seq = s.call("called", tool=NAME, args={})["seq"]
        answer = s.call("ask_where_call")
        if answer.get("over"):  # the trip ended, the model declared its end, or a failure of ours ended it
            s.call("answered", seq=seq, tool=NAME, text=OVER)
            return [OVER]
        parts = [*([POSITION.format(**answer["position"])] if answer.get("position") else []), answer["text"]]
        s.call("answered", seq=seq, tool=NAME, text="\n".join(parts))
        return parts

    ask_where_call.__name__ = NAME  # FastMCP names the schema after the function: "ask_whereArguments"
    mcp.tool(name=NAME, description=description)(ask_where_call)
