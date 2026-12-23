"""The working map's position rule (mapnav_toolkit.working_map.nearest_node, the core's first step of an ``at``) names
the node mip_nav's own rule names (mip_nav.trip.nearest_node, the routes ablation's start, P24), on every cached
reading of the toolkit's parse cache, for points across each picture and on its nodes: the core reproduces the
harness's rule in the toolkit (which may import no harness); this test holds the two equal until package D replaces
the harness's copy (docs/KNOWN_GAPS.md). Offline; nothing of the harness is changed."""
import random
from pathlib import Path

from mapnav_toolkit.working_map import load_base, nearest_node as core_rule

from mip_nav.trip import nearest_node as harness_rule

MAP_PARSES = Path(__file__).resolve().parents[4] / "framework/toolkit/src/mapnav_toolkit/map_parses"
PICTURES = ((1568, 1102), (1100, 1045), (733, 1568))           # sizes as sent, wide, square-ish and tall


def test_the_core_and_the_harness_name_one_nearest_node_on_every_cached_reading():
    keys = sorted(p.name for p in MAP_PARSES.iterdir() if (p / "topology.json").is_file())
    assert len(keys) == 130       # with the Phase-1 test areas' 17 (O112), mlD's L2-L4 (O113) and the six L3A (O114);
    # the 90th: mlN02 L0B's reading aeb8bb37 (604712bb); then the 30 drawn texts of the six study areas (the drawn
    # reader's version 2, L0 to L4 each)
    # and the five derived texts of N02's old silent levels (fw-64); then the five official texts of the blocked-way
    # arm (N02's L0 and its silent levels L0s7 to L0s10; the clean round, 18 Dec 2026)
    rng = random.Random(11)
    checked = 0
    for key in keys:
        for picture in PICTURES:
            base = load_base(MAP_PARSES / key / "topology.json", picture)
            points = [(rng.uniform(0, picture[0]), rng.uniform(0, picture[1])) for _ in range(25)]
            points += [base.pixel(n) for n in sorted(base.topology.nodes)[:8]]
            points += [(rng.randint(0, picture[0]), rng.randint(0, picture[1])) for _ in range(5)]
            for x, y in points:
                map_point = (float(x) / picture[0], float(y) / picture[1])      # as localize_map_point gives it
                assert core_rule(base, x, y)[0] == harness_rule(base.topology, picture, map_point), (key, picture, x, y)
                checked += 1
    assert checked == 130 * 3 * 38
