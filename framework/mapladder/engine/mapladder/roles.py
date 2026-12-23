"""PROMPT.md Appendix G.1: class roles. The ONLY module that holds class names (with words.py for kinds).

G.1 (quoted): "A class name of `class_table.json` is normalised (lower case, letters only, a final "s" dropped; its
aliases likewise) and takes the role of the first row that lists the normalised name exactly; an entry's `role`
overrides the rule. The spec records every id's role."

The program names classes only through these roles (3.7): every other module asks `role_of_entry()` and compares
with the role constants below, never with a class name.
"""
import re

from . import words as WD

# ---- the role names of G.1 (the vocabulary the rest of the engine uses) ---------------------------------------------
ROAD = 'road'
PARKING = 'parking'
ROAD_LINE = 'road_line'
SIDEWALK = 'sidewalk'
LAWN = 'lawn'
OPEN_GROUND = 'open_ground'
BUILDING = 'building'
WALL = 'wall'
FENCE = 'fence'
WATER = 'water'
BRIDGE = 'bridge'
BARRIER = 'barrier'
VEGETATION = 'vegetation'
OCCLUDER = 'occluder'
UNKNOWN = 'unknown'       # an occluder pixel with no other role within 3 m: "not walkable and no barrier"
OPENING = 'opening'       # a passage through a barrier: walkable; an exit where the walkable surface ends beyond it
NONE = 'none'             # not part of the area (no geometry, the outside of a building): never walkable, no barrier

# ---- the G.1 table, quoted: (names, role, "what the role does") ----------------------------------------------------
G1_TABLE = [
    (('road', 'street', 'carriageway', 'roadway'), ROAD,
     'carriageway: not walkable; R*, the roads of B.5, road islands (B.6)'),
    (('parking', 'parkinglot', 'carpark', 'parkingspace'), PARKING,
     'carriageway as `road` (R*, B.5, B.6); its components are car parks (B.2)'),
    (('roadline', 'road line', 'lane', 'lanemarking', 'marking'), ROAD_LINE,
     'carriageway paint: counts as road for R* and islands; zebra crossings (G.3) and car-park bays (B.2)'),
    (('sidewalk', 'pavement', 'footway', 'walkway', 'footpath', 'path', 'plaza', 'floor', 'flooring'), SIDEWALK,
     'walkable surface (built: never lawn); the ways the capture labels (1.5)'),
    (('grass', 'lawn', 'turf', 'green', 'greenarea', 'greenspace'), LAWN,
     'walkable open ground that is LAWN, without the grass rule'),
    (('ground', 'terrain', 'soil', 'gravel', 'sand'), OPEN_GROUND,
     'walkable; PAVED or LAWN by the grass rule below'),
    (('door', 'doorway', 'gate', 'gateway', 'opening'), OPENING,
     'walkable: a passage through a barrier (a footpath exit where the walkable surface ends beyond it, B.5)'),
    (('ceiling',), OCCLUDER, 'hidden in the capture (1.2); if present, an occluder'),
    (('exterior', 'outside', 'void'), NONE,
     'not part of the area (no geometry; the ground beyond a building\'s walls): '
     'never walkable, no barrier, not an occluder; drawn as nothing'),
    (('building', 'house', 'roof'), BUILDING, 'barrier; footprints at L1 and L2'),
    (('wall', 'partition', 'window'), WALL,
     'barrier (a partition; a door or window frame; a window in its wall)'),
    (('fence', 'guardrail', 'guard rail', 'railing'), FENCE, 'barrier'),
    (('water', 'waterbody', 'river', 'lake', 'pond', 'sea'), WATER, 'not walkable; water bodies (B.2)'),
    (('bridge',), BRIDGE, 'walkable where it joins the walkable surface at both ends, else a barrier'),
    (('railtrack', 'rail track'), BARRIER, 'not walkable'),
    (('vegetation', 'tree', 'plant', 'foliage', 'shrub', 'bush'), VEGETATION,
     'in the raster an occluder (below); the OBJECTS of this role at least `tree_min_height_m` = 3 m tall are the '
     'trees of L1 and L2 (canopy radius = the box\'s larger horizontal half extent)'),
    # the listed occluders ("unlabelled" is G.1's "unlabeled" in the exporter's spelling of class 0)
    (('pole', 'traffic light', 'traffic sign', 'static', 'dynamic', 'other', 'vehicles', 'vehicle', 'car', 'truck',
      'bus', 'train', 'motorcycle', 'bicycle', 'pedestrian', 'person', 'rider', 'sky', 'unlabeled', 'unlabelled'),
     OCCLUDER,
     'a pixel takes the role of the nearest pixel of another role within `occluder_reach_m` = 3 m, else `unknown`; '
     'its objects are never candidates by their class (an asset word that names a kind of G.2 still makes one)'),
]
# "every other name (no match) | occluder | in the raster as the row above; its OBJECTS are candidates of the kind its
#  class word names (B.2: a bed, a refrigerator, a kiosk)"
NO_MATCH_RULE = 'no row of G.1 lists it'

# G.2: "An object whose class is a traffic sign or a traffic light is never a candidate either."
TRAFFIC_EQUIPMENT_CLASSES = ('traffic sign', 'traffic light')

ROLES = [OCCLUDER, ROAD, PARKING, ROAD_LINE, SIDEWALK, LAWN, OPEN_GROUND, BUILDING, WALL, FENCE, WATER, BRIDGE,
         BARRIER, VEGETATION, UNKNOWN, OPENING, NONE]
R_CODE = {r: i for i, r in enumerate(ROLES)}

# groups of roles the surface rules of B.1 use
CARRIAGEWAY = (ROAD, PARKING, ROAD_LINE)            # R*, islands (B.6), roads of B.5
BARRIERS = (BUILDING, WALL, FENCE, WATER, BARRIER)  # "minus buildings, walls, fences, water" (B.1)
FENCE_LIKE = (FENCE, WALL)                          # drawn as thin lines at L1 (D.2)


def norm_class_name(s):
    """G.1 normalisation: lower case, letters only, a final "s" dropped."""
    s = re.sub(r'[^a-z]', '', str(s).lower())
    if s.endswith('s') and len(s) > 1:
        s = s[:-1]
    return s


_LOOKUP = [({norm_class_name(n) for n in names}, role) for names, role, _ in G1_TABLE]
_TRAFFIC = {norm_class_name(n) for n in TRAFFIC_EQUIPMENT_CLASSES}


# D.2 (1.5.0): the families of class words whose legend and layer words are not the accepted maps' outdoor words
FAMILY_FLOOR = 'floor'
FAMILY_WALL = 'wall'
FAMILY_PLANT = 'plant'      # 1.5.1 (D.2): vegetation whose most frequent class name is plant is named "Plant"
_CLASS_FAMILY = {norm_class_name(n): f for f, names in ((FAMILY_FLOOR, ('floor', 'flooring')),
                                                         (FAMILY_WALL, ('wall', 'partition')),
                                                         (FAMILY_PLANT, ('plant',))) for n in names}


def class_family(name):
    """D.2: the family of a class word (floor, wall), or None for the outdoor families of the accepted maps."""
    return _CLASS_FAMILY.get(norm_class_name(name))


def row_role(name):
    """The role of the first row that lists the normalised name exactly; None when no row lists it (no match)."""
    n = norm_class_name(name)
    for names, role in _LOOKUP:
        if n in names:
            return role
    return None


def entry_names(entry):
    """A class-table entry's name and aliases (1.3: "<name>" or {"name", "aliases", "role"})."""
    if isinstance(entry, dict):
        return [entry.get('name', '')] + list(entry.get('aliases', []) or [])
    return [entry]


def role_of_entry(entry):
    """Role of a class-table entry: its `role` when given, else the first name or alias that a row lists (the listed
    occluders included), else occluder by the no-match row."""
    if isinstance(entry, dict) and entry.get('role'):
        return entry['role'], 'entry role'
    for n in entry_names(entry):
        r = row_role(n)
        if r is not None:
            return r, 'normalised name %r' % norm_class_name(n)
    return OCCLUDER, NO_MATCH_RULE


def kind_class_word(entry):
    """G.1 "every other name (no match)": the kind word of a class whose role is occluder and which no row of G.1 lists
    under any of its names (its objects are landmark candidates of that kind, B.2); None for every other class. The
    word is the class name read like an asset name (G.2 asset words, joined by spaces): "shoe_cabinet" -> "shoe
    cabinet"."""
    role, _ = role_of_entry(entry)
    if role != OCCLUDER:
        return None
    names = entry_names(entry)
    if any(row_role(n) is not None for n in names):
        return None
    ws = WD.asset_words_raw(names[0]) if names else []
    word = ' '.join(ws) if ws else norm_class_name(names[0] if names else '')
    return word or None


def is_traffic_equipment(entry):
    return any(norm_class_name(n) in _TRAFFIC for n in entry_names(entry))
