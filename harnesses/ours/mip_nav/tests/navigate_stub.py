"""What the tests of ``mip_nav navigate`` stand in for the trip: ``captured`` replaces the executor's connection, the seat
and ``MipNavTrip`` with recorders, so a test reads what the command would hand the trip without starting one. It is a
module of its own, with a name no other test folder has, because the suite runs every folder in one process and a
helper imported by its bare name must be in one test folder only (tests/test_suites_layout.py)."""
import mapnav_toolkit.controller
from mapnav_agent.testing.command_contract import Part

import mip_nav.trip

READS = {"map2world_free_depth": ("depth", "rgb"), "map2world_free_jev": (), "map2world_free_no_arrival": (),
         "map2world_free_routes": (), "map2world_free_tool": ("rgb",), "map2world_free_walk": (), "map2world_jev": (), "map2world_routes": (),
         "map2world_loc_vo": (), "map2world_loc_vo_mvl": ("depth", "rgb")}


def captured(monkeypatch, trips, connects, seats=None):
    monkeypatch.setattr(mapnav_toolkit.controller, "connect",
                        lambda adapter_config, **kw: connects.append({"adapter_config": adapter_config, **kw}) or Part("executor"))
    monkeypatch.setattr(mip_nav.trip, "Seat", lambda **kw: ([] if seats is None else seats).append(kw) or Part("navigator"))

    class Trip:
        def __init__(self, **kwargs):
            trips.append(kwargs)

        def run(self):
            return {"termination": "declared_arrival", "declared_arrival": True}
    monkeypatch.setattr(mip_nav.trip, "MipNavTrip", Trip)
    monkeypatch.setattr(mip_nav.trip, "cell_reads", lambda cell: () if cell == "map2world_minimal" else READS[cell])
