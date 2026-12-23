"""odometry(): where the robot is by its own odometry, measured from where the trip started (mip_nav's option ``odometry=tool``; one
skill as its own MCP tool, beside observe and step): the line ``odometry=line`` sends after every step that ran
(``mapnav_agent.tools.odometry_line``), sent here only when the model asks for it, and answered by the env (``mip_nav.env.
Map2WorldEnv.odometry_call``) from the capture the robot stands at. It moves nothing and takes no argument. Offered only when the
trip adds it to the cell's tools by override (``agent.tools.use``, with its description as ``prompts.tools.odometry.text``): no
cell names it, so observe and step, and every other run's tool list, stay as they are. After the trip's end, or a failure of ours,
it answers in the one words of the end (``OVER``), as observe does."""

from __future__ import annotations

from typing import Any

from mip.core.toolset import Session
from mip.tools.map2world.inside import OVER

NAME = "odometry"
#: slots, the prompts group's tools.odometry: text, the framework registry's words for the tool (its ODOMETRY_DESCRIPTION), which the
#: trip gives as an override (mip_nav.trip)
DESCRIPTION = "{text}"


def register(mcp: Any, s: Session, description: str) -> None:
    def odometry_call() -> list:
        s.tool_calls += 1
        if s.episode_over:
            return [OVER]
        seq = s.call("called", tool=NAME, args={})["seq"]
        answer = s.call("odometry_call")
        if answer.get("over"):  # the trip ended, the model declared its end, or a failure of ours ended it
            s.call("answered", seq=seq, tool=NAME, text=OVER)
            return [OVER]
        s.call("answered", seq=seq, tool=NAME, text=answer["text"])
        return [answer["text"]]

    odometry_call.__name__ = NAME  # FastMCP names the schema after the function: "odometryArguments"
    mcp.tool(name=NAME, description=description)(odometry_call)
