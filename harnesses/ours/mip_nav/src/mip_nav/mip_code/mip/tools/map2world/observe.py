"""observe(target): look, without moving. "world" and "map" are the env's; any other target is a tool's inside its parentheses
(``inside.Inside``): an outside MCP server's, or one the harness serves (``inside.HARNESS``). When a target inside it takes the model's
value (its row passes ``$value``), observe has a second argument, ``value`` (``VALUE``, O85); a cell with no such target offers
observe(target) alone, as before."""

from __future__ import annotations

from typing import Annotated, Any

from pydantic import Field

from mip.core.toolset import Session
from mip.tools.map2world.inside import OVER, POSITION, Refusal, inside_of, picture

NAME = "observe"
#: slots, the prompts group's tools.observe: before and after, the framework registry's observe text, which the trip gives as facts
#: (mip_nav.trip.prompt_overrides), with more_targets between them (an attached tool's words; with_map is for those words, empty with no map)
DESCRIPTION = "{before}{more_targets}{after}"
VIEWS = "views now (look {look}): {directions}"
MAP = "your map:"
TOPOLOGY = "this is the topological map of your map:\n\n{topology}"
#: the map turn under mip_nav's map_gap stated_reading: the env gives the words before the reading (``topology_head``, the
#: framework registry's MAP_GAP_READING) in the place of TOPOLOGY's; the blank line and the reading after them as in TOPOLOGY
TOPOLOGY_HEADED = "{head}\n\n{topology}"
NO_MAP = "observe error: you have no map of this place"
# observe's second argument, offered only when a target inside its parentheses takes the model's value, and the refusal of a value
# given to a target that takes none (owner decision O85; mx, 2 Nov: "the prompts you showed to me, yes")
VALUE = 'What a target takes, for a target whose words say it takes one. "world" and "map" take none.'
NO_VALUE = 'value: target "{target}" takes none'


def one_of(names: list[str]) -> str:
    words = [f'"{name}"' for name in names]
    return f"{', '.join(words[:-1])} or {words[-1]}" if len(words) > 1 else words[0]


def register(mcp: Any, s: Session, description: str) -> None:
    inside = inside_of(s)

    def world() -> list:
        look = s.call("look")
        if look.get("over"):
            return [OVER]
        if look.get("refused"):
            raise Refusal(f"observe error: {look['refused']}")
        directions = ", ".join(view["label"] for view in look["views"])
        return [VIEWS.format(look=look["look"], directions=directions), *(picture(view["jpeg"]) for view in look["views"])]

    def the_map() -> list:
        given = s.call("map")
        if given.get("over"):
            return [OVER]
        if given.get("jpeg") is None:
            raise Refusal(NO_MAP)
        parts = [MAP, picture(given["jpeg"])]
        if given.get("topology") is not None:
            head = given.get("topology_head")
            parts.append(TOPOLOGY.format(topology=given["topology"]) if head is None
                         else TOPOLOGY_HEADED.format(head=head, topology=given["topology"]))
        if given.get("position") is not None:
            parts.append(POSITION.format(**given["position"]))
        return parts

    def answer(target: str, value: Any) -> list:
        known = target in inside.targets or target in ("world", "map")
        if value is not None and known and not (target in inside.targets and inside.takes_value(target)):
            raise Refusal(NO_VALUE.format(target=target))
        if target in inside.targets:
            return inside.look(target, value)
        if target == "world":
            return world()
        if target == "map":
            return the_map()
        raise Refusal(f"target: must be {one_of(['world', 'map', *inside.targets])}")

    def observe_call(target: str, value: Any = None) -> list:
        s.tool_calls += 1
        if s.episode_over:
            return [OVER]
        args = {"target": target, **({"value": value} if value is not None else {})}
        seq = s.call("called", tool=NAME, args=args)["seq"]
        try:
            parts = answer(target, value)
        except Refusal as refusal:
            s.call("answered", seq=seq, tool=NAME, text=str(refusal), refused=True)
            return [str(refusal)]
        except Exception as exc:  # noqa: BLE001 - an outside tool's failure is the model's to read, as any tool error
            s.call("answered", seq=seq, tool=NAME, text=str(exc), failed=True)
            return [f"observe error: {exc}"]
        s.call("answered", seq=seq, tool=NAME, text=" ".join(part for part in parts if isinstance(part, str)))
        return parts

    if inside.takes_values:

        @mcp.tool(description=description)
        def observe(target: str, value: Annotated[dict[str, Any] | None, Field(description=VALUE)] = None) -> list:
            return observe_call(target, value)

    else:

        @mcp.tool(description=description)
        def observe(target: str) -> list:
            return observe_call(target)
