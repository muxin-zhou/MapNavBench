"""The toolkit suite's shared helpers: this checkout's root and area C's L2 map. C17_MAP_DIR: the map and its topology
in the format a design is given; C17_RAW_TOPOLOGY: the parse itself (mapnav_toolkit.testing.fixtures)."""
from pathlib import Path

from mapnav_toolkit.testing.fixtures import AREA_C_MAP, AREA_C_TOPOLOGY, area_c_map_dir

ROOT = Path(__file__).resolve().parents[3]
C17_MAP, C17_RAW_TOPOLOGY = ROOT / AREA_C_MAP, ROOT / AREA_C_TOPOLOGY
C17_MAP_DIR = area_c_map_dir(ROOT, "toolkit_c17_map_")
