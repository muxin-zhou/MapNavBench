"""DRAFT Stage-2 VO: replay only the supplied method-side odometry; no files or truth.

Profile sim_declared follows the declared framework noise model, capture for capture.
Internal axes: forward/left, counterclockwise yaw. Answers: ahead/right, clockwise.
Only the anchor persists; every reading replays the same two SeedSequence streams.
"""
from __future__ import annotations

import argparse
from dataclasses import dataclass
import math

import numpy as np

if __package__:
    from .schemas import ANCHOR_SCHEMA, TRACE_SCHEMA
    from .validation import validate
else:
    from schemas import ANCHOR_SCHEMA, TRACE_SCHEMA
    from validation import validate


@dataclass(frozen=True)
class Noise:
    # Stage-2 master spec §5.1 / OdometryNoise's declared defaults.
    scale_sigma: float = 0.02
    yaw_rw_deg_per_sqrt_s: float = 0.5
    yaw_bias_sigma_deg_s: float = 0.05


@dataclass(frozen=True)
class Pose:
    x: float
    y: float
    yaw: float
    t: float
    path: float


class Replay:
    def __init__(self, trace: dict, noise: Noise = Noise()):
        validate(trace, TRACE_SCHEMA, "trace")
        captures = trace["captures"]
        if any(b["t_s"] < a["t_s"] for a, b in zip(captures, captures[1:])):
            raise ValueError("trace: capture times must not decrease")
        run_ss, walk_ss = np.random.SeedSequence(trace["seed"]).spawn(2)
        run_rng, rng = np.random.default_rng(run_ss), np.random.default_rng(walk_ss)
        self.scale_err = float(run_rng.normal(0.0, noise.scale_sigma))
        self.yaw_bias_rad_s = math.radians(float(run_rng.normal(0.0, noise.yaw_bias_sigma_deg_s)))
        rw = math.radians(noise.yaw_rw_deg_per_sqrt_s)
        x = y = yaw_o = path = 0.0
        self.poses = [Pose(x, y, yaw_o, captures[0]["t_s"], path)]
        for prev, now in zip(captures, captures[1:]):
            dt = now["t_s"] - prev["t_s"]
            dx, dy = now["x_m"] - prev["x_m"], now["y_m"] - prev["y_m"]
            c, s = math.cos(prev["yaw_rad"]), math.sin(prev["yaw_rad"])
            dxb, dyb = c * dx + s * dy, -s * dx + c * dy
            dyaw = (now["yaw_rad"] - prev["yaw_rad"] + math.pi) % (2.0 * math.pi) - math.pi
            dyaw_o = dyaw + self.yaw_bias_rad_s * dt + (rw * math.sqrt(dt) * float(rng.standard_normal())
                                                      if dt > 0 and rw > 0 else 0.0)
            k = 1.0 + self.scale_err
            mid = yaw_o + 0.5 * dyaw_o
            co, so = math.cos(mid), math.sin(mid)
            x += k * (co * dxb - so * dyb)
            y += k * (so * dxb + co * dyb)
            yaw_o += dyaw_o
            path += math.hypot(k * dxb, k * dyb)
            self.poses.append(Pose(x, y, yaw_o, now["t_s"], path))


class DeadReckoning:
    def __init__(self, noise: Noise = Noise()):
        self.noise = noise
        self._anchor = None
        self._prefix = None
        self._map = None

    def _replay(self, trace):
        replay = Replay(trace, self.noise)
        if self._prefix is not None:
            seed, prefix = self._prefix
            if trace["seed"] != seed or trace["captures"][:len(prefix)] != prefix:
                raise ValueError("trace: anchor belongs to a different history")
        return replay

    def vo_anchor(self, value: dict, trace: dict) -> dict:
        validate(value, ANCHOR_SCHEMA)
        replay = self._replay(trace)
        self._anchor = replay.poses[-1]
        self._prefix = (trace["seed"], [dict(row) for row in trace["captures"]])
        self._map = dict(value) if "xy" in value else None
        if self._map is not None:
            self._map["xy"] = list(value["xy"])
        return {"anchored": True, "at_path_m": round(self._anchor.path, 1), "on_map": self._map is not None}

    def vo(self, trace: dict) -> dict:
        poses = self._replay(trace).poses
        origin, now = self._anchor or poses[0], poses[-1]
        dx, dy = now.x - origin.x, now.y - origin.y
        c, s = math.cos(origin.yaw), math.sin(origin.yaw)
        ahead, right = c * dx + s * dy, s * dx - c * dy
        theta = -math.degrees(now.yaw - origin.yaw)
        path, t = max(0.0, now.path - origin.path), max(0.0, now.t - origin.t)
        sd_deg = math.hypot(self.noise.yaw_rw_deg_per_sqrt_s * math.sqrt(t), self.noise.yaw_bias_sigma_deg_s * t)
        sd_m = math.hypot(self.noise.scale_sigma * path, path * math.radians(sd_deg) / math.sqrt(3))
        mapped = None
        if self._map is not None:
            m = self._map
            h, scale = math.radians(m["heading_deg"]), m["m_per_px"]
            mapped = {"xy": [round(m["xy"][0] + (ahead * math.sin(h) + right * math.cos(h)) / scale, 1),
                             round(m["xy"][1] + (-ahead * math.cos(h) + right * math.sin(h)) / scale, 1)],
                      "heading_deg": round((m["heading_deg"] + theta) % 360) % 360,
                      "sd_px": round(math.hypot(m.get("sd_px", 0.0), sd_m / scale), 1)}
        return {"since": "anchor" if self._anchor is not None else "start", "dx_m": round(ahead, 1),
                "dy_m": round(right, 1), "dtheta_deg": round(theta), "path_m": round(path, 1),
                "sd_m": round(sd_m, 1), "sd_deg": round(sd_deg), "map": mapped}


def create_server():
    from mcp.server.fastmcp import FastMCP
    mcp = FastMCP("vo_dead_reckoning")
    vo = DeadReckoning()
    mcp.add_tool(vo.vo, description="DRAFT: odometry since the anchor or start; ahead/right metres and clockwise degrees.")
    mcp.add_tool(vo.vo_anchor, description="DRAFT: set the anchor at the current pose, optionally on the map.")
    for name in ("vo", "vo_anchor"):
        tool = mcp._tool_manager.get_tool(name)
        tool.parameters["additionalProperties"] = False
        tool.parameters["properties"]["trace"] = TRACE_SCHEMA
    mcp._tool_manager.get_tool("vo_anchor").parameters["properties"]["value"] = ANCHOR_SCHEMA
    # FastMCP disables input validation by default; restore the exact closed wire schema.
    mcp._mcp_server.call_tool(validate_input=True)(mcp.call_tool)
    return mcp


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="DRAFT deterministic method-side VO stdio server")
    parser.add_argument("--profile", choices=["sim_declared"], default="sim_declared")
    parser.parse_args()
    create_server().run(transport="stdio")
