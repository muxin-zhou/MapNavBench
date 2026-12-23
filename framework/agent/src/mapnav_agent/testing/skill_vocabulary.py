"""The skills' map vocabulary of this checkout's areas: the union of every area's topology
(`data/areas/<area>/<level>/prior/topology.json`, read through the toolkit's map reader, mapnav_toolkit.maps.MapTopology)
and the area names, for the skill library's lint (framework/agent/tests/test_skills.py).

It lives in test support because method code never names an area's parses (tests/test_method_boundary.py: every
method parses the raw map itself). A harness that adopts skills lints them against the vocabulary of its own parse
of the map (`mapnav_agent.skills.Vocabulary.from_topology`).
"""
from __future__ import annotations

from pathlib import Path

from mapnav_toolkit.maps import MapTopology
from mapnav_toolkit.repository import REPO

from mapnav_agent.skills import Vocabulary

REPOSITORY = REPO                    # the repository root (mapnav_toolkit.repository: its marker, or MAPNAV_REPO)


def area_topologies(root: str | Path = REPOSITORY) -> tuple[Path, ...]:
    """Every area topology of the repository at `root`."""
    return tuple(sorted((Path(root) / "data" / "areas").glob("*/*/prior/topology.json")))


def area_vocabulary(root: str | Path = REPOSITORY) -> Vocabulary:
    """The names of every area topology and every area's name; refuses a repository with no area topology."""
    paths = area_topologies(root)
    if not paths:
        raise FileNotFoundError(f"no area topology under {Path(root) / 'data' / 'areas'}")
    areas = tuple(sorted({p.parents[2].name for p in paths}))
    return Vocabulary.union(*(Vocabulary.from_topology(MapTopology.load(p)) for p in paths), Vocabulary(areas=areas))
