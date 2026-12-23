"""API objects <-> wire dicts (used by the simulator server and SimClient)."""
from __future__ import annotations

from typing import List

from .api import Extrinsics, Frame, Intrinsics, OdomPose, Payload, SegmentReport, TurnReport, Views, WalkReport


def frame_out(f: Frame) -> dict:
    return {"camera_id": f.camera_id, "t": f.t, "bearing_deg": f.bearing_deg, "rgb": f.rgb, "depth": f.depth,
            "intrinsics": f.intrinsics.as_dict(), "extrinsics": f.extrinsics.as_dict(),
            "odom_pose": f.odom_pose.as_dict(), "index": f.index,
            "attitude_rp_deg": None if f.attitude_rp_deg is None else list(f.attitude_rp_deg)}


def frame_in(d: dict) -> Frame:
    return Frame(camera_id=d["camera_id"], t=float(d["t"]), bearing_deg=float(d["bearing_deg"]), rgb=d["rgb"],
                 depth=d["depth"], intrinsics=Intrinsics.from_dict(d["intrinsics"]),
                 extrinsics=Extrinsics.from_dict(d["extrinsics"]), odom_pose=OdomPose.from_dict(d["odom_pose"]),
                 index=int(d.get("index", 0)),
                 attitude_rp_deg=None if d.get("attitude_rp_deg") is None else tuple(d["attitude_rp_deg"]))


def views_out(v: Views) -> dict:
    return {"frames": [frame_out(f) for f in v.frames], "odom_ref": v.odom_ref.as_dict(), "t_start": v.t_start,
            "t_end": v.t_end, "mode": v.mode, "rescues": v.rescues, "turns": [t.as_dict() for t in v.turns]}


def views_in(d: dict) -> Views:
    return Views(frames=[frame_in(f) for f in d["frames"]], odom_ref=OdomPose.from_dict(d["odom_ref"]),
                 t_start=float(d["t_start"]), t_end=float(d["t_end"]), mode=d.get("mode", "turn"),
                 rescues=int(d.get("rescues", 0)), turns=[TurnReport.from_dict(t) for t in d.get("turns", [])])


def segments_out(res: List[SegmentReport]) -> list:
    return [r.as_dict() for r in res]


def segments_in(lst: list) -> List[SegmentReport]:
    return [SegmentReport(TurnReport.from_dict(r["turn"]), None if r["walk"] is None else WalkReport.from_dict(r["walk"]))
            for r in lst]


def payload_out(p: Payload) -> dict:
    """One channel's reading on the wire: {channel, kind, dtype, shape, frame_id, t_sim} and the array (``rpc``'s
    numpy blob)."""
    return {"channel": p.channel, "kind": p.kind, "dtype": p.dtype, "shape": list(p.shape), "frame_id": p.frame_id,
            "t_sim": p.t_sim, "data": p.data}


def payload_in(d: dict) -> Payload:
    """A payload read back; refused (ValueError) when the array is not the dtype and shape the header says."""
    data = d["data"]
    if data.dtype.name != d["dtype"] or list(data.shape) != list(d["shape"]):
        raise ValueError(f"payload {d['channel']}: the array is {data.dtype.name} {list(data.shape)}, the header says "
                         f"{d['dtype']} {list(d['shape'])}")
    return Payload(channel=d["channel"], kind=d["kind"], dtype=d["dtype"], shape=tuple(d["shape"]),
                   frame_id=d["frame_id"], t_sim=float(d["t_sim"]), data=data)
