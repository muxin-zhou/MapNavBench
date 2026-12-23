"""DRAFT stdio MVL proxy. Only map/view pixels, calibration and caller priors leave it.

No backend is launched here. MVL_BACKEND_URL (or --url) names an existing service.
The caller returns within 60 seconds even if a peer trickles bytes or DNS stalls.
The brief's unavailable fallback uses `reason`; successful empty backend answers use
`why`, as stage2.phase3_localizers_mcp/1 specifies. No error detail reaches the model.
"""
from __future__ import annotations

import argparse
import base64
import hashlib
import io
import json
import math
import os
from pathlib import Path
import queue
import threading
import urllib.request
import zlib

if __package__:
    from .schemas import MATCH_SCHEMA
    from .validation import finite_number, validate
else:
    from schemas import MATCH_SCHEMA
    from validation import finite_number, validate

TIMEOUT_S = 60.0
MAX_RESPONSE_BYTES = 1024 * 1024


def _png(path):
    # Maps as sent can be JPEG. The backend protocol explicitly takes PNG bytes.
    from PIL import Image
    with Image.open(path) as picture:
        out = io.BytesIO()
        picture.convert("RGB").save(out, format="PNG")
        return out.getvalue(), list(picture.size)


def _b64(data):
    return base64.b64encode(data).decode("ascii")


def _answer(reply, size, k):
    if not isinstance(reply, dict) or set(reply) - {"places", "map_size", "why"}:
        raise ValueError("invalid backend response")
    places = reply.get("places")
    if (not isinstance(places, list) or reply.get("map_size") != size
            or any(type(v) is not int for v in reply["map_size"])):
        raise ValueError("invalid map size or places")
    for p in places:
        if not isinstance(p, dict) or set(p) != {"xy", "heading_deg", "sd_px", "score", "cue"}:
            raise ValueError("invalid place")
        xy = p["xy"]
        if not isinstance(xy, list) or len(xy) != 2 or not all(finite_number(v) for v in xy):
            raise ValueError("invalid position")
        if not (0 <= xy[0] <= size[0] and 0 <= xy[1] <= size[1]):
            raise ValueError("position outside map")
        if p["heading_deg"] is not None and not finite_number(p["heading_deg"]):
            raise ValueError("invalid heading")
        if not finite_number(p["sd_px"]) or p["sd_px"] < 0 or not finite_number(p["score"]) or not 0 <= p["score"] <= 1:
            raise ValueError("invalid uncertainty or score")
        if not isinstance(p["cue"], str) or not (p["cue"] == "layout" or p["cue"].startswith("labels: ")):
            raise ValueError("invalid cue")
    result = {"places": sorted(places, key=lambda p: -p["score"])[:k], "map_size": size}
    if not places:
        if reply.get("why") not in ("no label seen", "too few matches", "localizer unavailable"):
            raise ValueError("missing empty-answer reason")
        result["why"] = reply["why"]
    elif "why" in reply:
        raise ValueError("why is only present for empty places")
    return result


class VisualLocalizer:
    def __init__(self, url=None):
        self.url = (os.environ.get("MVL_BACKEND_URL", "") if url is None else url).rstrip("/")
        self._sent = set()
        self._active = None
        self._lock = threading.Lock()

    def map_match(self, value: dict, map_path: str, views: list[dict]) -> dict:
        validate(value, MATCH_SCHEMA)
        fallback = {"places": [], "reason": "localizer unavailable"}
        if not self.url or not self.url.startswith(("http://", "https://")):
            return fallback
        # One in-flight request per proxy. A timed-out worker cannot spawn more workers
        # or change cache state. This also bounds stalled DNS work to one daemon thread.
        if not self._lock.acquire(blocking=False):
            return fallback
        try:
            if self._active is not None and self._active.is_alive():
                return fallback
            answer = queue.Queue(maxsize=1)
            sent = set(self._sent)

            def request():
                try:
                    map_png, size = _png(map_path)
                    sha = hashlib.sha256(map_png).hexdigest()
                    payload = {"map_sha256": sha, "views": [], "k": value.get("k", 3),
                               **{key: value[key] for key in ("prior", "m_per_px") if key in value}}
                    if sha not in sent:
                        payload["map_png_b64"] = _b64(map_png)
                    for view in views:
                        calibration = view["calibration"]
                        # Whitelist the declared camera fields; never send paths/metadata.
                        cal = {key: calibration[key] for key in ("fx", "fy", "cx", "cy", "width", "height", "T_base_cam")}
                        if (any(type(cal[k]) is not int or cal[k] <= 0 for k in ("width", "height"))
                                or any(not finite_number(cal[k]) for k in ("fx", "fy", "cx", "cy"))
                                or cal["fx"] <= 0 or cal["fy"] <= 0 or not finite_number(view["bearing_deg"])):
                            raise ValueError("invalid camera calibration")
                        matrix = cal["T_base_cam"]
                        if (not isinstance(matrix, (list, tuple)) or len(matrix) != 4
                                or any(not isinstance(row, (list, tuple)) or len(row) != 4
                                       or not all(finite_number(v) for v in row) for row in matrix)):
                            raise ValueError("invalid camera transform")
                        rgb, rgb_size = _png(view["rgb_path"])
                        if rgb_size != [cal["width"], cal["height"]]:
                            raise ValueError("camera size mismatch")
                        depth = None if view.get("depth_path") is None else Path(view["depth_path"]).read_bytes()
                        if depth is not None and len(depth) != cal["width"] * cal["height"] * 4:
                            raise ValueError("invalid depth length")
                        payload["views"].append({"bearing_deg": view["bearing_deg"], "calibration": cal,
                                                 "rgb_b64": _b64(rgb), "depth_b64": None if depth is None else _b64(zlib.compress(depth))})
                    req = urllib.request.Request(self.url + "/v1/locate", data=json.dumps(payload, allow_nan=False).encode(),
                                                 headers={"Content-Type": "application/json"}, method="POST")
                    with urllib.request.urlopen(req, timeout=TIMEOUT_S) as response:
                        data = response.read(MAX_RESPONSE_BYTES + 1)
                    if len(data) > MAX_RESPONSE_BYTES:
                        raise ValueError("backend response too large")
                    result = _answer(json.loads(data), size, payload["k"])
                    answer.put((sha, result))
                except Exception:  # A failed optional localizer never ends a navigation trip.
                    answer.put((None, fallback))

            self._active = threading.Thread(target=request, daemon=True)
            self._active.start()
            try:
                sha, result = answer.get(timeout=TIMEOUT_S)
            except queue.Empty:
                self._sent.clear()  # a restarted backend must receive its map again
                return fallback
            self._active = None  # worker has delivered its result; no more I/O or state changes
            if sha is not None and result.get("why") != "localizer unavailable":
                self._sent.add(sha)
            else:
                self._sent.clear()
            return result
        finally:
            self._lock.release()


def create_server(url=None):
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("map_visual_localizer")
    mcp.add_tool(VisualLocalizer(url).map_match, description="DRAFT: match the last camera look to places on the supplied map.")
    tool = mcp._tool_manager.get_tool("map_match")
    tool.parameters["additionalProperties"] = False
    tool.parameters["properties"]["value"] = MATCH_SCHEMA
    # FastMCP disables input validation by default; restore the exact closed wire schema.
    mcp._mcp_server.call_tool(validate_input=True)(mcp.call_tool)
    return mcp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DRAFT MVL stdio proxy")
    parser.add_argument("--url", default=None, help="backend root URL; defaults to MVL_BACKEND_URL")
    create_server(parser.parse_args().url).run(transport="stdio")
