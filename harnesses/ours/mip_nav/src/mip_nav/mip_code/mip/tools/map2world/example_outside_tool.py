"""An example of an outside MCP server: any server in any language would do. mip/configs/experiments/map2world_free_tool.yaml attaches
it: read_signs inside observe's parentheses, go_to inside step's, whose answer is action primitives for the point controller; and
map2world_free_depth.yaml attaches nearest, a tool that reads depth, which only a run whose type of input holds depth may pass."""

import array
import json
import math
import sys

from mcp.server.fastmcp import FastMCP

mcp = FastMCP("signs")


@mcp.tool()
def read_signs(views: list[dict]) -> str:
    """A perception tool: what it reads in the last look's pictures (here, only how many it was given)."""
    return f"signs in {len(views)} views: none read"


@mcp.tool()
def go_to(number: int) -> str:
    """A navigation tool: where to go, as action primitives (here, the same two moves for any number)."""
    return json.dumps({"motion": [{"turn": 30}, {"walk": 2.5}]})


@mcp.tool()
def nearest(views: list[dict]) -> str:
    """A tool that reads depth (``$look.views_depth``, in a run whose type of input holds it): how far the nearest thing is at the
    centre of each view of the last look, from the camera's depth file (raw little-endian float32 metres, row-major, its calibration's
    height rows of width)."""
    lines = []
    for view in views:
        if not view.get("depth_path"):
            lines.append(f"{view['label']}: no depth")
            continue
        calibration = view["calibration"]
        width, height = int(calibration["width"]), int(calibration["height"])
        depth = array.array("f")
        with open(view["depth_path"], "rb") as handle:
            depth.frombytes(handle.read())
        if sys.byteorder != "little":
            depth.byteswap()
        cx, cy = round(calibration["cx"]), round(calibration["cy"])
        half_w, half_h = max(1, width // 20), max(1, height // 20)
        window = [depth[row * width + col] for row in range(max(0, cy - half_h), min(height, cy + half_h))
                  for col in range(max(0, cx - half_w), min(width, cx + half_w))]
        near = [d for d in window if math.isfinite(d) and d > 0]
        lines.append(f"{view['label']}: {min(near):.1f} m at its centre" if near else f"{view['label']}: nothing at its centre")
    return "; ".join(lines)


if __name__ == "__main__":
    mcp.run()
