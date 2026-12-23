"""map(do, ask): the agent's own map (mip_nav's option ``working_map=graph``, proposal P31): one call carries a list of
statements and at most one question, and the env answers it in the working graph's words (``mip_nav.env.Map2WorldEnv.
map_call``). It moves nothing. Offered only when the trip adds it to the cell's tools by override (``agent.tools.use``,
with its description as ``prompts.tools.map.text``): no cell names it. Both arguments are typed loosely, so that FastMCP
validates no shape of them in pydantic's words. FastMCP still parses a text argument as JSON, and its JSON may hold what
the env's records cannot (NaN, an infinity, a text UTF-8 cannot hold): such a call is caught here, before ``called``,
recorded as text (or as null, when even that text cannot be made), and sent to the env with neither argument, which
the env answers with its refusal of the call; nothing of it is applied, and no failure here sends Python's words."""

from __future__ import annotations

import json
from typing import Any

from mip.core.toolset import Session
from mip.tools.map2world.inside import OVER

NAME = "map"
#: slots, the prompts group's tools.map: text, the framework registry's words for the map tool (its MAP_DESCRIPTION), which the
#: trip gives as an override (mip_nav.trip)
DESCRIPTION = "{text}"
NOT_PLAIN = "not_plain"  # the key of a call's recorded args when they are not plain JSON (their text, every non-ASCII escaped)


def plain(value: Any) -> bool:
    """Whether a value is plain JSON the env's records hold: no NaN or infinity, every text UTF-8."""
    try:
        json.dumps(value, allow_nan=False, ensure_ascii=False).encode("utf-8")
    except (ValueError, TypeError, RecursionError):
        return False
    return True


def as_text(value: Any) -> Any:
    """A call that is not plain JSON as one ASCII text for its record, or None when even that cannot be made (an
    integer past Python's digit limit, a nesting past its recursion limit): never an exception."""
    try:
        return json.dumps(value, ensure_ascii=True, default=str)
    except Exception:  # noqa: BLE001 - the record holds null; the call is refused all the same
        return None


def register(mcp: Any, s: Session, description: str) -> None:
    def map_call(do: Any = None, ask: Any = None) -> list:
        s.tool_calls += 1
        if s.episode_over:
            return [OVER]
        args = {**({"do": do} if do is not None else {}), **({"ask": ask} if ask is not None else {})}
        is_plain = plain(args)
        if not is_plain:
            args = {NOT_PLAIN: as_text(args)}
        seq = s.call("called", tool=NAME, args=args)["seq"]
        answer = s.call("map_call", do=do, ask=ask) if is_plain else s.call("map_call")     # neither: the call refusal
        if answer.get("over"):  # the trip ended or the model declared its end: in the one words of the end, as observe
            s.call("answered", seq=seq, tool=NAME, text=OVER)
            return [OVER]
        if "refused" in answer:
            s.call("answered", seq=seq, tool=NAME, text=answer["refused"], refused=True)
            return [answer["refused"]]
        s.call("answered", seq=seq, tool=NAME, text=answer["text"])
        return [answer["text"]]

    map_call.__name__ = NAME  # FastMCP names the schema after the function: "mapArguments"
    mcp.tool(name=NAME, description=description)(map_call)
