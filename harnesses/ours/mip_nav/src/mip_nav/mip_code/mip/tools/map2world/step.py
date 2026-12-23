"""step(actions): the actions in order, as MIP's step runs them (mip.tools.nav.view.execute_actions), halting early when one ends
blocked or refused or the episode ends. Each action is an action primitive the env runs through the point controller, or an outside
tool whose answer is such primitives (``inside.Inside.motion``). Under mip_nav's option ``working_map`` the env's answer to a step
that ran holds the working map's snapshot (``mip_nav.env.MAP_NOW``), sent as one more text part, last; with the option off the env
answers nothing and the step's parts are as before."""

from __future__ import annotations

import json
from typing import Any

from mip.core.toolset import Session
from mip.tools.map2world.inside import OVER, POSITION, inside_of

NAME = "step"
#: slots, the prompts group's tools.step: before and after, the framework registry's step text, which the trip gives as facts
#: (mip_nav.trip.prompt_overrides), with more_actions between them (an attached tool's actions)
DESCRIPTION = "{before}{more_actions}{after}"
MAP_NOW = "map_now"  # the key of the env's answer that holds the working map's snapshot: mip_nav.env.MAP_NOW, pinned equal by a test


def register(mcp: Any, s: Session, description: str) -> None:
    inside = inside_of(s)

    def primitives(action: dict[str, Any]) -> list[dict[str, Any]]:
        """What one action asks of the env: itself, or an outside tool's answer, held to the bounds of a step before any of it runs."""
        kind, value = next(iter(action.items()))
        if kind not in inside.kinds:
            return [action]
        motion = inside.motion(kind, value)
        problems = s.call("check", actions=motion)["problems"]
        if problems:
            raise ValueError(f"{kind}: " + "; ".join(problems))
        return motion

    @mcp.tool(description=description)
    def step(actions: list[dict[str, Any]]) -> list:
        s.tool_calls += 1
        if s.episode_over:
            return [OVER]
        seq = s.call("called", tool=NAME, args={"actions": actions})["seq"]
        checked = s.call("check", actions=actions, outside=list(inside.kinds))
        problems = checked["problems"]
        if problems:  # nothing runs when one is wrong; under mip_nav's trip_rules told the env says so (its refused_end, last)
            text = "; ".join(problems) + checked.get("refused_end", "")
            s.call("answered", seq=seq, tool=NAME, text=text, refused=True)
            return [text]
        entries: list[dict[str, Any]] = []
        walked_total_m: Any = 0

        def run_all() -> None:
            nonlocal walked_total_m
            for action in actions:
                for primitive in primitives(action):
                    kind, value = next(iter(primitive.items()))
                    done = s.call("act", kind=kind, value=value)
                    if done.get("over"):  # the episode had ended before it: refused, in the one words of the end
                        done["entry"]["refused"] = OVER
                    entries.append(done["entry"])
                    walked_total_m = done["walked_total_m"]
                    if done["episode_over"]:
                        s.episode_over = True
                        s.end_reason = "stop_called" if kind == "declare_arrival" else "ended"
                    if s.episode_over or "refused" in done["entry"] or done["entry"].get("blocked"):
                        return

        failure = None
        try:
            run_all()
        except Exception as exc:  # noqa: BLE001 - an outside tool's failure is the model's to read
            failure = str(exc)
        if failure is not None and not entries:
            s.call("answered", seq=seq, tool=NAME, text=failure, failed=True)
            return [f"step error: {failure}"]
        s.moved()
        result = {
            "ran": len(entries),
            "asked": len(actions),
            "results": entries,
            "walked_total_m": walked_total_m,
            "episode_over": s.episode_over,
            **({"error": failure} if failure is not None else {}),  # what ran before it did run: the robot moved
        }
        text = json.dumps(result)
        position = None if s.episode_over else s.call("position").get("position")
        answer = s.call("answered", seq=seq, tool=NAME, text=text, value=result)
        snapshot = answer.get(MAP_NOW) if isinstance(answer, dict) else None
        return [text, *([POSITION.format(**position)] if position else []), *([snapshot] if snapshot else [])]
