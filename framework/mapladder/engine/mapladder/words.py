"""PROMPT.md Appendix G.2 (asset words, kinds, colours, rows) and the other words the document fixes (B.3-B.5, B.7,
D.1-D.7, 6.2). The ONLY module, with roles.py, that holds kind words, asset words and page words.

Everything here is the document's vocabulary, quoted; nothing here names an area, a place, a road or a label of any
area (3.2, 3.7). Proper names come only from `display_name`, `signs.json` and `approval.json` (G.2).
"""
import re

# ---- G.2 ASSET WORDS (quoted) ----------------------------------------------------------------------------------------
# "take the last path component of `name`; drop a leading tool prefix (capitals followed by "_", such as `SM_` or
#  `BP_`) and a trailing instance suffix (`_SM_<n>`, `_<n>`); split at "_", "-", spaces, every lower-to-upper case
#  change and every letter-digit change; drop pure numbers, one-letter words and codes (a letter followed by digits,
#  such as "B2"), USD default words (Xform, Mesh, Looks, Geometry, Root, World, Scope, Prim) and any word that occurs
#  in at least 20 % of all object names (a tool's own vocabulary); a word that repeats keeps only its first occurrence."
TOOL_PREFIX_RE = r'^[A-Z]+_'
INSTANCE_SUFFIX_RES = (r'(_SM_\d+)+$', r'(_\d+)+$')
USD_DEFAULT_WORDS = ('xform', 'mesh', 'looks', 'geometry', 'root', 'world', 'scope', 'prim')
TOOL_WORD_SHARE = 0.20

# ---- G.2 KIND (quoted): "the first match over the words in lower case (`*` matches a prefix): sculpt* -> sculpture;
#  statue; fountain; monument; obelisk; tower; mast; kiosk; bus with station, stop or shelter -> bus shelter; shelter;
#  pavilion or gazebo -> pavilion; advertis* -> advertising panel; info* -> information panel; panel; bridge. An object
#  of role building whose words match no kind is a "building"."
SCULPTURE, STATUE, FOUNTAIN, MONUMENT, OBELISK = 'sculpture', 'statue', 'fountain', 'monument', 'obelisk'
TOWER, MAST, KIOSK, BUS_SHELTER, SHELTER = 'tower', 'mast', 'kiosk', 'bus shelter', 'shelter'
PAVILION, ADVERTISING_PANEL, INFORMATION_PANEL, PANEL, BRIDGE = ('pavilion', 'advertising panel', 'information panel',
                                                                 'panel', 'bridge')
BUILDING = 'building'
BUS_WORD, BUS_WITH = 'bus', ('station', 'stop', 'shelter')
KIND_RULES = [
    ('sculpt*', SCULPTURE), ('statue', STATUE), ('fountain', FOUNTAIN), ('monument', MONUMENT), ('obelisk', OBELISK),
    ('tower', TOWER), ('mast', MAST), ('kiosk', KIOSK), ('@bus', BUS_SHELTER), ('shelter', SHELTER),
    ('pavilion', PAVILION), ('gazebo', PAVILION), ('advertis*', ADVERTISING_PANEL), ('info*', INFORMATION_PANEL),
    ('panel', PANEL), ('bridge', BRIDGE),
]
# "NEVER A CANDIDATE when any word matches: post, bollard, rock, stone, blocker, bump, signal, sign (unless its words
#  also match info* or advertis*), light, lamp, pole, bin, trash, recycl*, bench, cone, hydrant, barrier, box, cabinet,
#  meter, planter, car, vehicle, tree, bush, foliage, grass, plant, flower, hedge."
NEVER_WORDS = ('post', 'bollard', 'rock', 'stone', 'blocker', 'bump', 'signal', 'sign', 'light', 'lamp', 'pole', 'bin',
               'trash', 'recycl*', 'bench', 'cone', 'hydrant', 'barrier', 'box', 'cabinet', 'meter', 'planter', 'car',
               'vehicle', 'tree', 'bush', 'foliage', 'grass', 'plant', 'flower', 'hedge')
SIGN_WORD, SIGN_UNLESS = 'sign', ('info*', 'advertis*')
# D.3 "a flat glass-roof grid for a building whose class or metadata says glass"
GLASS_WORDS = ('glass*',)

# ---- ground-area kinds (B.2) and the hub kinds (B.6, B.7) -----------------------------------------------------------
LAWN, SQUARE, CAR_PARK, WATER, YARD = 'lawn', 'square', 'car park', 'water', 'yard'
GROUND_KINDS = (LAWN, SQUARE, CAR_PARK, WATER, YARD)
AREA_KINDS = (LAWN, SQUARE, YARD, WATER)          # 4.2 "areas (lawns, squares, yards, water)"
ROW = 'row'
# B.7 "a roundabout island (B.6) is a "Roundabout" and a `square` hub a "Square""
HUB_WORD_ISLAND = 'Roundabout'
HUB_WORD_SQUARE = 'Square'
HUB_RING, HUB_ISLAND, HUB_SQUARE, HUB_POINT = 'ring', 'island', 'square', 'point'   # A.: hub {kind}
HUB_KINDS = (HUB_RING, HUB_ISLAND, HUB_SQUARE, HUB_POINT)

# B.2 public use: "a transport stop or shelter, a car park, a square, a lawn or park open to the public, a monument,
#  statue, sculpture or fountain, an information panel, a kiosk, a pavilion, a bridge"
PUBLIC_USE_KINDS = (BUS_SHELTER, SHELTER, CAR_PARK, SQUARE, LAWN, MONUMENT, STATUE, SCULPTURE, FOUNTAIN,
                    INFORMATION_PANEL, KIOSK, PAVILION, BRIDGE)
# D.3 "A TALL THIN object (a tower, mast, sculpture, statue, obelisk or monument: height at least twice its footprint's
#  largest extent; a sign or a panel keeps its point-facility icon however tall it is)"
TALL_THIN_KINDS = (TOWER, MAST, SCULPTURE, STATUE, OBELISK, MONUMENT)
TALL_THIN_RATIO = 2.0
# D.3 "Point facilities as circled icons ... one icon per point kind of G.2 that the area has (a shelter, a panel, a
#  kiosk, a fountain, a car park's entrance), drawn by you; any other point kind gets a circle with the capital initial
#  of its kind word"
POINT_KINDS = (BUS_SHELTER, SHELTER, KIOSK, FOUNTAIN, INFORMATION_PANEL, ADVERTISING_PANEL, PANEL, PAVILION, BRIDGE)
PANEL_KINDS = (ADVERTISING_PANEL, INFORMATION_PANEL, PANEL)
SHELTER_KINDS = (BUS_SHELTER, SHELTER)
# D.4 "an information or advertising panel as a small board on a stick with "i" or "AD""
PANEL_MARK = {ADVERTISING_PANEL: 'AD', INFORMATION_PANEL: 'i'}
P_MARK = 'P'          # B.4 ""P" for a car park"; D.3 "a "P" circle icon"

# How each level draws a landmark of a kind (4.2 content table, D.1-D.5): an AREA (lawn, square, yard, water) as a
#  region named across itself (L0-L2) and as its word only (L3, L4); a LOT (car park) as bays / a lot / a "P" box; a
#  SPIRE (a tall thin object, D.3) as a spire (L2) and zigzags (L3, L4); a POINT facility as a symbol, a circled icon
#  or a pictogram; every other thing (a building, a row, a tower that is not thin) as a BLOCK (footprint, model, box).
DRAW_AREA, DRAW_LOT, DRAW_SPIRE, DRAW_POINT, DRAW_BLOCK = 'area', 'lot', 'spire', 'point', 'block'
POINT_LIKE_KINDS = (SCULPTURE, STATUE, OBELISK, MONUMENT)   # a sculpture that is not tall and thin is a point thing


def draw_class(kind, tall_thin=False):
    if kind in AREA_KINDS:
        return DRAW_AREA
    if kind == CAR_PARK:
        return DRAW_LOT
    if tall_thin and kind in TALL_THIN_KINDS:
        return DRAW_SPIRE
    if kind in POINT_KINDS or kind in POINT_LIKE_KINDS:
        return DRAW_POINT
    return DRAW_BLOCK


PLURALS = {BUS_SHELTER: 'bus shelters', SHELTER: 'shelters', PAVILION: 'pavilions', STATUE: 'statues',
           SCULPTURE: 'sculptures', FOUNTAIN: 'fountains', MONUMENT: 'monuments', OBELISK: 'obelisks',
           TOWER: 'towers', MAST: 'masts', KIOSK: 'kiosks', ADVERTISING_PANEL: 'advertising panels',
           INFORMATION_PANEL: 'information panels', PANEL: 'panels', BRIDGE: 'bridges', BUILDING: 'buildings',
           CAR_PARK: 'car parks', LAWN: 'lawns', SQUARE: 'squares', WATER: 'waters', YARD: 'yards'}
# B.4 L3/L4 "the head noun"
HEAD_NOUNS = {BUS_SHELTER: 'shelter', ADVERTISING_PANEL: 'panel', INFORMATION_PANEL: 'panel'}


def plural(kind):
    return PLURALS.get(kind, kind + 's')


# ---- G.2 COLOUR FAMILY (quoted): "the nearest, in CIELAB, of white (245, 245, 245), grey (128, 128, 128), black (30,
#  30, 30), red (200, 40, 40), orange (230, 130, 40), yellow (230, 210, 60), green (60, 150, 60), blue (50, 90, 200),
#  brown (130, 85, 50) and beige (215, 195, 160) ... a building's ROOF colour family ... used in names as
#  "<family>-roofed" (B.3)."
COLOUR_FAMILIES = [('white', (245, 245, 245)), ('grey', (128, 128, 128)), ('black', (30, 30, 30)),
                   ('red', (200, 40, 40)), ('orange', (230, 130, 40)), ('yellow', (230, 210, 60)),
                   ('green', (60, 150, 60)), ('blue', (50, 90, 200)), ('brown', (130, 85, 50)),
                   ('beige', (215, 195, 160))]
ROOFED = '%s-roofed'
# B.3 attributes "(colour family, "long", "large", "tall", a material)"; B.2 shape classes "long" / "compact"
SHAPE_LONG, SHAPE_COMPACT = 'long', 'compact'
SIZE_LARGE, SIZE_SMALL = 'large', 'small'
# B.3 "a group ... "Row of <kind>s" when it is a ROW (G.2), else "<Kind>s""
ROW_OF = 'Row of %s'
# G.2 "ROW: a group of at least 3 members whose centres lie within 10 u of one polyline that runs within 20 u of a way"
# (the two lengths are the parameters row_line_u and row_way_u)
ROW_MIN = 3

# ---- labels and titles (B.4, B.7, 4.2, D.2, D.3) --------------------------------------------------------------------
EXIT_TO = 'to %s'                       # B.4 Exits: L1/L2 "to <name>"
AREA_NAME = '%s area'                   # B.7 "<name> area"
TITLE_L1 = '%s: visitor map'            # 4.2 title row
TITLE_L1_PLAIN = 'Visitor map'
TITLE_L0 = '%s: top view'               # 1.8.0: L0 = L1's layers over the real top view (D.1)
TITLE_L0_PLAIN = 'Top view'
TITLE_L3 = '%s (sketch)'
SUBTITLE_END = 'drawn to scale, north at top'   # D.2
NOTE_L2 = 'Illustrated park map'        # D.3
LEGEND = 'Legend'
SCALE_WORD = 'Scale'
NORTH_LETTER = 'N'
APPROX_B = 'approx. %g m'               # D.7
TILDE_B = '~%g m'                       # D.7

# ---- D.2 the L1 legend: one entry per symbol, colour and line style the map draws (never a kind it does not show) ----
L1_LEGEND = {
    'walkway': 'Walkway along a sidewalk',
    'crossing': 'Way over a crossing',
    'open_area': 'Path across open ground or lawn (dotted)',
    'sidewalk': 'Sidewalk / kerb',
    'paved': 'Open paved ground',
    'road': 'Road',
    'zebra': 'Zebra crossing',
    'grass': 'Grass / lawn',
    'water': 'Water',
    'bays': 'Car parking bays',
    'canopy': 'Tree canopy',
    'building': 'Building',
    'fence': 'Fence / wall',
    'closed': 'Closed area (hatched)',
    'island': 'Roundabout island (planted)',
    'square_hub': 'Square',
    'road_exit': 'Road continues beyond the map edge',
    'way_exit': 'Walkway continues beyond the map edge',
}
# D.2 (1.5.0): the legend entries and layer words of a role whose class words are of another family than the accepted
# maps' outdoor ones (sidewalk, terrain, fence, tree): "Floor", "Wall", "Door" (the opening role), "Plant" (vegetation
# with no object reaching tree_min_height_u)
FAMILY_LEGEND = {
    ('sidewalk', 'floor'): 'Floor',
    ('walkway', 'floor'): 'Walkway along the floor',
    ('open_area', 'floor'): 'Path across the floor (dotted)',
    ('fence', 'wall'): 'Wall',
    ('canopy', 'plant'): 'Plant',
}
L1_LEGEND_DOOR = 'Door'
# 1.8.0 (L0 over the real view): a closed area drawn by its outline, not hatched
L0_LEGEND_CLOSED = 'Closed area (outline)'
FAMILY_PLANT = 'plant'
# D.2 access facts: "the fact's `barrier` field when it has one (1.3), else the first keyword group found in the fact's
#  text (case ignored), chooses the sentence: "no public access", "private", "closed" -> "<name>: closed to the
#  public"; "step", "stair", "kerb", "curb", "ledge", "drop", "raised" -> "<name>: a step or drop separates it from the
#  ways"; "wall", "fence" -> "<name>: walled off from the ways"; no keyword -> the fact's own text with every number and
#  unit removed"
ACCESS_GROUPS = [
    (('no public access', 'private', 'closed'), '%s: closed to the public'),
    (('step', 'stair', 'kerb', 'curb', 'ledge', 'drop', 'raised'), '%s: a step or drop separates it from the ways'),
    (('wall', 'fence'), '%s: walled off from the ways'),
]
ACCESS_BARRIER = {'closed': 0, 'step': 1, 'wall': 2, 'fence': 2}   # 1.3 `barrier` values -> the group above
ACCESS_NO_KEYWORD = '%s: %s'
NO_PUBLIC_ACCESS = 'no public access'   # 1.3 "whose `access` text begins with "no public access", is closed"
NUMBER_UNIT_RE = r'[-+]?\d*\.?\d+(\s*-\s*\d*\.?\d+)?\s*(km|cm|mm|m2|m|%|deg|degrees)?\b'
L2_LEGEND_EXIT = 'Way out of the map'
L2_LEGEND_CAR_PARK = 'Car park'

# ---- 6.2 drawn_items kinds (FIXED vocabulary of the georef) ---------------------------------------------------------
class DRAWN:
    WAY, ROAD, BUILDING, LANDMARK, AREA, LOT, TREE, WATER = ('way', 'road', 'building', 'landmark', 'area', 'lot',
                                                             'tree', 'water')
    FENCE, CROSSING, EXIT, ICON, MARKER, HUB, LABEL, SYMBOL = ('fence', 'crossing', 'exit', 'icon', 'marker', 'hub',
                                                               'label', 'symbol')
    WALL = 'wall'       # 1.4.4: the walls of D.3 at L2 (6.2's kinds list names it since 1.5.0)
    PLAZA_OUTLINE = 'plaza_outline'    # 1.5.0: an enclosed plaza's outline at L3 and L4 (D.4, D.5; 6.2)


# A.: exits[{kind: "road"|"footpath"}]
EXIT_ROAD, EXIT_FOOTPATH = 'road', 'footpath'
EXIT_THROUGH_OPENING = 'through an opening'   # B.5: how a footpath exit through an opening is assigned

# ---- the engine's own vocabulary that an adapter may write as literals (3.7, Appendix H) ---------------------------
# the kinds a candidate may have (G.2 kinds, "building", the ground kinds of B.2), its shape classes and colour
# families;
# the kinds of the nodes and ways of G* and R* (as network.py, roads.py and world.py write them)
CANDIDATE_KINDS = tuple(dict.fromkeys([k for _, k in KIND_RULES] + [BUILDING] + list(GROUND_KINDS)))
SHAPES = (SHAPE_LONG, SHAPE_COMPACT)
COLOUR_FAMILY_NAMES = tuple(n for n, _ in COLOUR_FAMILIES)
GSTAR_NODE_KINDS = ('junction', 'dead_end', 'boundary_exit', 'place_front', 'front', 'portal', 'crossing', 'waypoint',
                    'frame')
GSTAR_EDGE_KINDS = ('walkway', 'crossing', 'open_area', 'road')

# 6.2: "`world_frame` is "isaac" in every truth file" (the scorer accepts no other value)
WORLD_FRAME = 'isaac'


# ---- helpers on the words -------------------------------------------------------------------------------------------
def word_match(word, pat):
    if pat.endswith('*'):
        return word.startswith(pat[:-1])
    return word == pat


def asset_words_raw(name):
    """G.2 asset words before the frequency filter (the frequency filter needs every name)."""
    s = str(name).split('/')[-1]
    s = re.sub(TOOL_PREFIX_RE, '', s)
    for rx in INSTANCE_SUFFIX_RES:
        s = re.sub(rx, '', s)
    parts = re.split(r'[_\-\s]+', s)
    words = []
    for p in parts:
        for w in re.findall(r'[A-Z]+(?![a-z])|[A-Z]?[a-z]+|\d+', p):
            words.append(w)
    out = []
    for w in words:
        lw = w.lower()
        if lw.isdigit() or len(lw) <= 1:
            continue
        if re.fullmatch(r'[a-z]\d+', lw):
            continue
        if lw in USD_DEFAULT_WORDS:
            continue
        if lw not in out:
            out.append(lw)
    return out


def kind_of_words(words):
    """G.2 KIND: the first match over the words (the rule order of KIND_RULES)."""
    for pat, kind in KIND_RULES:
        if pat == '@bus':
            if BUS_WORD in words and any(x in BUS_WITH for x in words):
                return kind
            continue
        if any(word_match(w, pat) for w in words):
            return kind
    return None


def never_candidate(words):
    """G.2 NEVER A CANDIDATE: the first never-word found, or None."""
    exempt = any(word_match(w, p) for w in words for p in SIGN_UNLESS)
    for w in words:
        for pat in NEVER_WORDS:
            if word_match(w, pat):
                if pat == SIGN_WORD and exempt:
                    continue
                return w
    return None


def says_glass(words):
    return any(word_match(w, p) for w in words for p in GLASS_WORDS)


def cap(s):
    return s[:1].upper() + s[1:] if s else s


def head_noun(kind):
    return HEAD_NOUNS.get(kind, kind).split()[-1]


def cut_words(ws, n, stop):
    """B.4 (1.6.3): the first n words of a name, never ending on a preposition or an article (`stop`, the parameter
    `label_stop_words`, compared in lower case): the phrase such a word opens is dropped whole ("Museum of" ->
    "Museum"); when no word would be left, the shortest longer cut that ends on another word."""
    stop = {w.lower() for w in stop}

    def ends_bad(k):
        return ws[k - 1].lower() in stop
    k = min(n, len(ws))
    while k > 0 and ends_bad(k):
        k -= 1
    if k == 0:
        k = min(n, len(ws))
        while k < len(ws) and ends_bad(k):
            k += 1
    return list(ws[:k])


def exit_short(name, stop=()):
    """B.4 the short name of an exit (L3 "to <short name>", L4 "<short name>"): one or two words, the proper name's
    first two words ("building" dropped, as for any proper name), never ending on a word of `stop` (`cut_words`)."""
    ws = [w for w in str(name).split() if w.lower() != BUILDING] or str(name).split()
    return ' '.join(cut_words(ws, 2, stop))


def access_sentence(name, text, barrier=None):
    """D.2: the legend sentence of one measured access fact (fixed rule, never by hand)."""
    if barrier in ACCESS_BARRIER:
        return ACCESS_GROUPS[ACCESS_BARRIER[barrier]][1] % name
    low = str(text or '').lower()
    best = None
    for gi, (kws, _) in enumerate(ACCESS_GROUPS):
        for k in kws:
            i = low.find(k)
            if i >= 0 and (best is None or i < best[0]):
                best = (i, gi)
    if best is not None:
        return ACCESS_GROUPS[best[1]][1] % name
    t = re.sub(NUMBER_UNIT_RE, '', str(text or ''))
    t = re.sub(r'\s+', ' ', t).strip(' ,;:')
    return ACCESS_NO_KEYWORD % (name, t)


def count_words(text):
    """4.2 "a word is a run of letters or digits between spaces: "~100 m" is two"."""
    return len(re.findall(r'[A-Za-z0-9]+', text or ''))


# ---- 1.6.0 (D.2, D.3): the drawing forms of a landmark whose role is not building, the floor of an enclosed plaza,
#  and the procedural plan-view glyph pool (drawn by glyphs.py, no icon files). D.2 "in an ENCLOSED plaza ... no way
#  line is drawn, the floor itself is the way, and a landmark that is not a building is its true footprint outlined
#  with its name (a floor plan)"; D.3 "A landmark whose role is not building ... is a flat labelled box ... never a
#  2.5D model". A kind (normalised: lower case, "_" and "-" read as spaces) takes the glyph whose words hold it whole,
#  else the glyph of its last words (the head noun: "tea table" -> table); any other kind keeps the plain box.
FORM_FOOTPRINT = 'true footprint outline'     # L1
FORM_BOX = 'flat labelled box'                # L2
FORM_FLOOR = 'floor'                          # L1, L2: a way inside an enclosed plaza (no way line)
GLYPH_POOL = (
    ('bed', ('bed', 'beds', 'bunk bed', 'double bed', 'single bed', 'cot', 'crib', 'mattress')),
    ('sofa', ('sofa', 'couch', 'settee', 'loveseat', 'sectional sofa')),
    ('armchair', ('armchair', 'arm chair', 'easy chair', 'recliner', 'lounge chair')),
    ('table', ('table', 'dining table', 'coffee table', 'tea table', 'side table', 'round table', 'kitchen table')),
    ('chair', ('chair', 'chairs', 'stool', 'bar stool', 'seat', 'ottoman', 'pouf')),
    ('desk', ('desk', 'writing desk', 'office desk', 'computer desk', 'workbench')),
    ('shelf', ('shelf', 'shelves', 'bookshelf', 'book shelf', 'bookcase', 'shelving', 'rack')),
    ('cabinet', ('cabinet', 'wardrobe', 'closet', 'chest of drawers', 'drawers', 'dresser', 'sideboard', 'cupboard',
                 'commode', 'nightstand', 'night stand', 'bedside table', 'locker', 'chest')),
    ('refrigerator', ('refrigerator', 'fridge', 'freezer', 'icebox')),
    ('oven', ('oven', 'cooker', 'electric cooker', 'gas cooker', 'stove', 'hob', 'cooktop', 'microwave')),
    ('sink', ('sink', 'basin', 'washbasin', 'wash basin')),
    ('toilet', ('toilet', 'wc', 'lavatory')),
    ('bath', ('bath', 'bathtub', 'bath tub', 'tub', 'shower', 'shower tray')),
    ('washer', ('washing machine', 'washer', 'dish washer', 'dishwasher', 'dryer', 'tumble dryer')),
    ('tv', ('tv', 'television', 'tv stand', 'tv cabinet', 'monitor', 'screen', 'media console')),
    ('piano', ('piano', 'grand piano', 'upright piano')),
    ('plant', ('plant', 'potted plant', 'house plant', 'flowerpot', 'flower pot')),
    ('lamp', ('lamp', 'floor lamp', 'table lamp', 'standing lamp')),
    ('picture', ('picture', 'painting', 'mirror', 'poster', 'photo')),
)
GLYPH_DOOR = 'door'       # the opening role at L1: a swing arc at each opening (D.2), never a landmark glyph
_GLYPH_BY_WORDS = {w: g for g, ws in GLYPH_POOL for w in ws}


def norm_kind(kind):
    return re.sub(r'\s+', ' ', re.sub(r'[_\-]+', ' ', str(kind or '').lower())).strip()


def glyph_of_kind(kind):
    """1.6.0: the glyph id of a kind (the pool above): the whole kind, else its last words; None (the plain box)."""
    ws = norm_kind(kind).split()
    for i in range(len(ws)):
        g = _GLYPH_BY_WORDS.get(' '.join(ws[i:]))
        if g:
            return g
    return None


# ---- 1.6.1 (G.2 DISPLAY NAME): "A thing's own name may also come from the stage itself: the prim's display name
#  ..., read as its name when it is not a kind word." A display name is a kind word when, read as words (split at
#  spaces, "_", "-" and punctuation; numbers, one-letter words and codes such as "B2" dropped), every word is a word
#  of a G.2 kind, of the ground kinds, of the thing's own kind, a never-candidate word or a USD default word (a plural
#  read as its singular): "Building", "Building 12", "bus_stop", "Shelter" name nothing.
KIND_TEXT_WORDS = ('sculpture', 'sculpt*', 'statue', 'fountain', 'monument', 'obelisk', 'tower', 'mast', 'kiosk', 'bus',
                   'station', 'stop', 'shelter', 'pavilion', 'gazebo', 'advertis*', 'info*', 'panel', 'bridge',
                   'building', 'lawn', 'square', 'car', 'park', 'parking', 'water', 'yard', 'row', 'element', 'structure',
                   'object', 'model')


def is_kind_word(text, kind=None):
    ws = [w.lower() for w in re.findall(r'[^\W\d_]+|\d+', str(text or ''))]
    ws = [w for w in ws if not w.isdigit() and len(w) > 1]
    if not ws:
        return True
    own = norm_kind(kind).split() if kind else []

    def kw(w):
        cands = [w] + ([w[:-1]] if w.endswith('s') and len(w) > 3 else [])
        return any(c in own or c in USD_DEFAULT_WORDS or any(word_match(c, p) for p in KIND_TEXT_WORDS + NEVER_WORDS)
                   for c in cands)
    return all(kw(w) for w in ws)
