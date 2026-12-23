"""PROMPT.md Appendix E: every parameter of the engine, by the document's names, with its default.

One flat namespace. Lengths and areas of the world are in the area's UNIT u (PROMPT.md 1.5; `_u` and `_u2` in the
names), measured by the engine before any threshold (scale.py) and recorded as `unit_m`; `um(P, name)` gives a `_u`
value in metres (value x unit_m) and a `_u2` value in square metres (value x unit_m ** 2). Only the walker
(`walker_width_m`, `occluder_reach_m`), the door (`door_swing_max_m`), the grass rule, the road paint of G.3 and the
car-park bays, the truth's accuracy and the page's pixels stay in metres or pixels.

A per-level parameter is a dict {level: value}. `FIXED` lists what the document fixes (Appendix E preamble, 4.2
budgets, 4.3 limits, 5.2 thresholds): an adapter may not change those (the engine refuses). The values actually used
are recorded in the spec and in every georef.

Engine refinements (GUIDANCE the document leaves open, each applied the same way to every comparable thing) carry a
comment `# engine:`; they are recorded in the spec's `decisions`.
"""
from . import words as WD
import copy

LEVELS = ('L0', 'L1', 'L2', 'L3', 'L4')

DEFAULTS = {
    'seed': 0,
    # ---- 4.3 strengths, per level (GUIDANCE; the accepted maps' values) ----
    'angle_snap_w': {'L1': 0.0, 'L2': 0.5, 'L3': 0.7, 'L4': 0.7},
    'angle_snap_deg': {'L1': None, 'L2': 45.0, 'L3': 45.0, 'L4': 45.0},
    'length_gamma': {'L1': 1.0, 'L2': 0.75, 'L3': 0.65, 'L4': 0.6},
    'length_noise_sigma': {'L1': 0.0, 'L2': 0.15, 'L3': 0.25, 'L4': 0.30},
    'landmark_enlarge': {'L1': 1.0, 'L2': 1.6, 'L3': 2.0, 'L4': 3.0},
    'ring_enlarge': {'L1': 1.0, 'L2': 1.25, 'L3': 1.0, 'L4': 1.0},
    'stroke_wobble_px': {'L1': 0.0, 'L2': 0.0, 'L3': 2.5, 'L4': 4.0},
    'page_rotation_deg': {'L1': 0.0, 'L2': 0.0, 'L3': [1.0, 2.0], 'L4': [1.0, 2.0]},
    # 1.8.0 (2.1, mx 16 Nov): a scale bar only where it is true, at L0 and L1 (similarities); none at L2-L4
    'scale_info': {'L0': 'exact bar 0-B1 m', 'L1': 'exact metric scale bar', 'L2': 'none', 'L3': 'none',
                   'L4': 'none'},
    # ---- 4.2 ----
    'l3_network': 'hub_tree_loops',          # hub_tree_loops (default, 1.8.0) | hub_tree | spanner | shortest_walks |
                                             # all (a recorded switch, 4.2): the ways L3 keeps; hub_tree_loops: the
                                             # hub tree plus the ways that close a loop between two of its places and
                                             # the door ways of the rooms that open onto it, and L4 then the hub tree
                                             # within L3's ways. L3 draws whichever ways it keeps as a subgraph of G*
    'L0_form': 'l1_over_real',               # l1_over_real (default, 1.8.0) | real_view (a recorded switch, 4.2):
                                             # l1_over_real draws every layer of L1 over the real top view, its
                                             # area features as outlines (L0 then holds all of L1); real_view is the
                                             # labelled real view of D.1 alone
    'L3_place_min_px': 48.0,                 # engine 1.8.0 (C.2): at L3 every way is laid out at least this long on
                                             # the master page, so that two places of G* stay apart (I19)
    'stub_px': 46.0,                         # engine 1.8.0 (D.4): the mark of a drawn place whose side ways L3 drops:
                                             # a stub this long (master px) along each dropped way
    'mark_keeps_place': True,                # engine 1.8.1 (D.3-D.5; a recorded switch): a landmark's glyph at L2-L4
                                             # always touches W's image of its footprint (and indoors keeps its centre
                                             # in the drawn room that holds the thing): with no clear position there
                                             # it is drawn smaller there, and with none at its smallest scale it is
                                             # drawn there over the obstacles it overlaps least (recorded); a thing
                                             # standing in the hub's island or square is drawn on it. False: 1.8.0
                                             # (the nearest clear position, up to 420 master px off its place)
    'layout_fraction_pin': {'L1': None, 'L2': None, 'L3': None, 'L4': None},
                                             # engine 1.8.1 (a recorded switch, per level {level: fraction}): the
                                             # layout search tries only this fraction at that level, so that a redraw
                                             # keeps a drawn map's ways and bend (None: the search of 4.3)
    'mark_place_tol_px': 3.0,                # engine 1.8.1: "touches" its place within this many master px (1.6
                                             # reader px; the W3 check allows 2)
    'l3_stretch': 1.2,                       # FIXED (the spanner's bound)
    'junction_share': 0.8,                   # FIXED (B.7 central test)
    'parallel_chain_ratio': 1.5,             # FIXED (4.2 L4 "no alternative route")
    'L3_lines_max': 24,                      # FIXED (4.2 line budget)
    'L4_lines_max': 12,                      # FIXED (4.2 line budget)
    'bend_min_deg': 30.0,                    # FIXED (4.3 bends: a real turn)
    'L3_bends_max': 3,                       # FIXED (4.3)
    'L4_bends_max': 2,                       # FIXED (4.3)
    'bend_dp_u': 2.0,                        # engine: a chain is first simplified to this (Douglas-Peucker) before
                                             # its turns are measured (4.3 bends)
    'bend_stretch_min_u': 10.0,              # engine: a turn with a stretch shorter than this to the line's end or to
                                             # its neighbouring turn is no real turn of the line (3.8, 4.3 bends)
    'spur_min_u': 25.0,                      # FIXED
    'trees_L2_max': 70,                      # FIXED
    'L3_names_max': 14,                      # FIXED (4.2 budget)
    'L4_words_max': 12,                      # FIXED (4.2 budget)
    'top_k': 5,                              # FIXED (3.3)
    'max_landmarks': 8,
    # ---- 4.3 search and limits ----
    'layout_fractions': [1, 0.75, 0.5, 0.375, 0.25, 0.125, 0],
    'distortion_limits': {                   # FIXED
        'L2': {'displacement': 0.05, 'direction_deg': 15.0, 'length_ratio': [0.5, 2.0], 'rotation_deg': 5.0},
        'L3': {'displacement': 0.07, 'direction_deg': 20.0, 'length_ratio': [0.5, 2.0], 'rotation_deg': 5.0},
        'L4': {'displacement': 0.12, 'direction_deg': 30.0, 'length_ratio': [0.5, 2.0], 'rotation_deg': 5.0}},
    'min_chord_frac': 0.05,                  # FIXED (4.3: lines of at least 5 % of the frame)
    # ---- 1.5 the area's unit (FIXED but the evidence thresholds; unit_m and way_width_m are measured, never set) ----
    'walker_width_m': 0.75,                  # 1.5 (metres: the walker)
    'way_width_ref_m': 3.0,                  # 1.5
    'unit_base_m': 1.0,                      # 1.5
    'openings_min': 3,                       # 1.5 (GUIDANCE: an adapter may tune it, a whole number of at least 1)
    'ways_min': 3,                           # 1.5 (GUIDANCE: an adapter may tune it, a whole number of at least 1)
    'all_quantile': 0.25,                    # 1.5 (GUIDANCE: an adapter may tune it within (0, 1])
    'scale_cells_per_frame': 1600,           # engine: the skeleton of the way-width measurement on this many cells
                                             # across the frame (2 px at 3200 px), the widths read at full resolution
    'unit_m': 1.0,                           # MEASURED (1.5) before any threshold; never set
    'way_width_m': None,                     # MEASURED (1.5): the way width w
    # ---- B.5 roads and exits ----
    'road_exit_min_u': 4.0, 'sidewalk_band_u': 12.0, 'median_max_u': 6.0,
    'opening_exit_u': 3.0,                   # B.5 "beyond which the walkable surface ends within opening_exit_u"
    'exit_share_master_px': 900.0,           # B.5 "two exits on the same frame side with the same name within 900
                                             # master px of each other share one word between their arrows" (FIXED)
    'road_end_on_road_min': 0.95,            # engine: a road run without an R* end is joined to R* when the straight
                                             # join lies at least this much on road surface (B.5)
    'frame_end_tolerance_u': 0.15625,        # engine: an R* end lies in a frame run within this (2 px at 0.078 m/px)
    # ---- B.1 walk graph and G.1 surfaces ----
    'plaza_width_u': 8.0, 'portal_prune': 0.05,
    'strip_aspect': 4.0,                     # B.1 (1.7.2) a wide part whose skeleton is longer than strip_aspect x its
                                             # median width is ELONGATED: a way strip, not a plaza (GUIDANCE: an
                                             # adapter may tune it, a number above 0)
    'strip_aspect_cell_u': 0.5,              # engine: cell of the wide parts' skeleton (B.1 strip_aspect)
    'grass_sat_min': 40,                     # G.1 says 55; engine default 40 (G.1: grass in shade falls under 55), recorded
    'grass_hue_min': 18, 'grass_hue_max': 50, 'grass_smooth_m': 3.2,
    'grass_band_auto': True,                 # engine: the hue band of the lawn test is the main mode's band (G.1 data)
    'grass_band_range': [5, 60],             # engine: the hue range the band is looked for in
    'grass_valley_frac': 0.25,               # engine: two modes when the histogram dips between them to this share
    'grass_sample_clear_m': 1.0,             # G.1 "sampled at least 1 m from occluders"
    'lawn_open_m': 1.0,                      # G.1 "the lawn mask is opened by 1 m"
    'occluder_reach_m': 3.0,                 # G.1 "within `occluder_reach_m` = 3 m" (metres: four walker widths)
    'kerb_width_u': 1.0,                     # B.1 "strips narrower than 1 u are kerbs"
    'hole_fill_u2': 10.0,                    # B.1 "holes under 10 u2 filled"
    'min_component_u2': 50.0,                # B.1 "components under 50 u2 dropped"
    'spur_prune_u': 3.0,                     # B.1 "prune spurs under 3 u except at the frame"
    'simplify_u': 0.3,                       # B.1 "simplify polylines to 0.3 u"
    'deadend_link_max_u': 30.0,              # B.1 dead-end link "at most 30 u"
    'deadend_detour_factor': 3.0,            # B.1 "the network detour is more than 3 times the walk"
    'access_edge_min_u': 1.5,                # B.1 "an `open_area` access edge when that walk exceeds 1.5 u"
    'crossing_gap_max_u': 20.0,              # B.1 crossings without paint
    'stand_radius_u': 3.0,                   # B.2 eligibility
    'walked_onto_share': 0.5,                # engine: a ground area with this share of its footprint on walk ground
                                             # is walked onto: reached on its own ground (B.1, B.2)
    'yard_seal_radii_u': [0.0, 0.5, 1.0, 2.0, 3.0, 4.0, 6.0, 8.0],   # engine: closing radii tried to seal a yard
    'yard_clear_u': 1.0,                     # engine: a sealed yard keeps this clearance from roads and sidewalks
    # ---- engine geometry of the world model (in u; rasters use whole capture pixels, util.cells) ----
    'geodesic_cell_u': 0.3125,               # engine: cell of the geodesic walk grid (4 px at 0.078125 m/px)
    'geodesic_snap_u': 1.5625,               # engine: a point snaps to a walk-grid cell within this
    'strip_cell_u': 0.15625,                 # engine: cell of the way-strip skeleton (2 px at 0.078125 m/px)
    'strip_plaza_reach_u': 3.0,              # engine: plaza ground within this of a way strip joins the strip skeleton
    'rstar_cell_u': 0.3125,                  # engine: cell of the R* skeleton (4 px at 0.078125 m/px)
    'rstar_hole_u2': 20.0,                   # engine: road holes (paint specks) and R* loops under this are filled
    'skeleton_contract_u': 1.0,              # engine: skeleton edges shorter than this are contracted
    'walk_node_tol_u': 0.01,                 # engine: walks across a plaza that meet within this are noded (B.1)
    'pull_tolerance_u': 0.35,                # engine: a pulled (taut) walk may leave its surface by this
    'portal_merge_u': 1.5,                   # engine: plaza portals closer than this are one portal
    'front_join_max_u': 8.0,                 # engine: a plaza front joins the nearest walkway within this
    'front_in_fragment_u': 3.0,              # engine: a front counts for a G* fragment within this of its node
    'front_walk_max_u': 400.0,               # engine: a front is looked for within this walk of its band
    'front_tie_u': 0.5,                      # engine: fronts within this of the shortest walk tie (nearest centroid)
    'square_entry_u': 1.5,                   # engine: a node within this of a square's outline enters it (B.6, B.7)
    'area_simplify_u': 0.3,                  # engine: ground-area outlines simplified like the polylines of B.1
    'road_close_u': 0.15,                    # B.1 "closed by 0.15 u" (gaps in the paint)
    'plaza_close_u': 0.5,                    # B.1 plazas "closed by 1 u" (a disc of diameter 1 u)
    'enclosed_share': 0.7,                   # B.1 a plaza is ENCLOSED when barrier pixels bound this share of its
                                             # outline and it is entered through openings or way strips (FIXED)
    'plaza_outline_simplify_u': 0.3,         # B.1 "the spec records every plaza's outline (simplified to 0.3 u)"
    'enclosed_bound_u': 1.0,                 # engine: an outline point is bounded by a barrier pixel within this (the
                                             # kerb width of B.1: the walkable edge stands up to it from the barrier)
    'plaza_corners_max': 8,                  # D.4, D.5 an enclosed plaza's outline "at most 8 corners" (FIXED)
    'gap_min_px': 40.0,                      # D.4 "a gap of the opening's drawn width (at least 40 px on the master)"
    'door_swing_max_m': 2.0,                 # D.2 a door as a swing arc when the opening is at most 2 m wide, else
                                             # as a gap (metres: a door is a physical size, like the walker; GUIDANCE)
    'sign_radius_u': 20.0,                   # G.2, B.5 "a readable sign within 20 u" (FIXED)
    'exit_adjoin_u': 2.0,                    # engine: a way exit within this of a road's frame run adjoins it (B.5)
    'zebra_end_reach_m': [2.0, 4.0],         # G.3 (metres: road paint): from 2 m beyond its stripes, 4 m on
    'zebra_stripe_width_m': [0.3, 0.9],      # G.3 a stripe's minimum-area rectangle is 0.3-0.9 m wide (metres)
    'zebra_stripe_length_m': [1.5, 8.0],     # G.3 ... and 1.5-8 m long
    'zebra_spacing_m': [0.6, 2.0],           # G.3 consecutive stripe centres 0.6-2.0 m apart along their normal
    'zebra_stripes_min': 3,                  # G.3 a zebra is a set of at least 3 stripes
    'paint_parallel_deg': 10.0,              # G.3 stripes parallel within 10 deg (the bay lines of B.2 alike)
    'paint_overlap': 0.5,                    # G.3 long sides overlapping by at least half (the bay lines alike)
    'bay_line_width_max_m': 0.3,             # engine: a bay line of B.2 is a road-line stroke under 0.3 m wide
    'bay_spacing_m': [1.8, 4.0],             # engine: consecutive bay lines of a row 1.8-4.0 m apart (B.2)
    'crossing_infer_step_u': 0.5,            # engine: B.1 crossings without paint, searched every 0.5 u from a junction
    'crossing_reach_walk_u': 4.0,            # engine: ... reaching walkable ground within 4 u beyond the carriageway
    'crossing_max_u': 40.0,                  # engine: ... and no longer than 40 u (one road)
    'crossing_dedupe_u': 3.0,                # engine: inferred crossings closer than this are one
    'crossing_road_parallel_deg': 30.0,      # engine: an R* edge within this of an approach's direction where an
                                             # inferred crossing crosses it is another carriageway of the same road
    'crossing_pair_offset_u': 1.5,           # engine: two half crossings across a median pair within this offset
    'resample_u': 1.0,                       # engine: a way's share on a mask is sampled every 1 u
    'touch_u': 1.0,                          # engine: "touches" = within 1 u (the access legend)
    # ---- B.2 candidates ----
    'lawn_min_u2': 1000.0, 'square_min_u2': 1000.0, 'square_min_width_u': 20.0,
    'bay_len_m': [3.5, 7.5], 'bay_row_min': 4, 'bay_rows_join_u': 30.0, 'bays_min': 6, 'parking_min_u2': 150.0,
    'water_min_u2': 200.0, 'inside_share': 0.5,
    'colocated_overlap': 0.5,                # engine: objects overlapping >= half the smaller footprint are one thing
    'nest_inside_share': 0.8,                # engine: B.2 nesting, "footprint within a larger candidate's footprint" =
                                             # at least this share of the object's footprint inside it
    'nest_above_u': 0.04,                    # engine: B.2 nesting, "box above that candidate's bottom" = the object's
                                             # bottom at least this much above the candidate's (1 cm at u = 0.25 m)
    'hub_glyph_min_widths': 6.0,             # engine: a square hub's glyph radius at least this many line widths
    'hub_member_max_frac': 0.8,              # engine: at most this share of a hub line's first stroke before its
                                             # chain (L3, L4)
    'hub_member_free_deg': 45.0,             # engine: when W folds, a hub member more than this off its line's first
                                             # stroke is left free (C.3: the second W of the attempt)
    'box_raster_ratio_max': 1.5,             # engine: a building's box over this times its raster footprint -> outline
    'obviousness_weights': {'area': 0.30, 'height': 0.30, 'distinctness': 0.20, 'public_use': 0.20},
    'size_ratio': 2.0, 'group_radius_u': 50.0, 'long_aspect': 3.0,   # look-alike rules (B.2)
    'row_line_u': 10.0, 'row_way_u': 20.0,   # G.2 ROW: centres within 10 u of a line within 20 u of a way
    'tree_min_height_u': 3.0,                # G.1
    'objects_margin_frac': 0.6,              # 1.3 "within 0.6 x the frame's side of the frame"
    # ---- B.4 labels ----
    'label_stop_words': ['a', 'an', 'the', 'of', 'at', 'by', 'for', 'from', 'in', 'on', 'to', 'with', 'de', 'des',
                         'du', 'la', 'le', 'les', 'au', 'aux', 'di', 'da', 'del', 'della', 'il', 'el', 'der', 'von',
                         'van', 'zu'],
                                             # B.4 a shortening never ends on a preposition or an article (these
                                             # general words, any case): the chain drops the whole phrase instead
    # ---- B.6 hub ----
    'hub_min_area_u2': 200.0, 'round_min': 0.85, 'round_simplify_u': 0.25, 'round_aspect_max': 1.4,
    'rim_carriageway': 0.9, 'arms_min': 3, 'ring_band_u': 25.0, 'ring_min_nodes': 3, 'square_hub_ways_min': 3,
    'hub_car_park_gap_u': 10.0,              # engine: "an island inside a car park ... is never the hub" (B.6)
    'ring_snap_deg': 45.0,                   # C.2
    # ---- C.2-C.4 layout, warp, enlargement ----
    'fill_px': 150,
    'layout_weights': {'pin': 40.0, 'centre': 3.0, 'frame': 40.0, 'fold': 30.0, 'fold_min_area_frac': 0.15,
                       'iterations': 25, 'margin_px': 70, 'exit_margin_px': 160},
    'tps': {'kernel': 'thin_plate_spline', 'smoothing': 0.0, 'degree': 1, 'far_anchors': 12},
    'minor_control_spacing_u': 8.0,
    'mid_edge_min_u': 25.0,                  # C.3 "mid-edge points (1/4, 1/2, 3/4 of straight edges over 25 u)"
    'fold_grid_u': 1.0, 'fold_pad_u': 12.0,  # C.3 fold check "1 u grid, 12 u pad"
    'release_step_u': 4.0,                   # engine 1.7.0 (C.3): a folding TPS releases the chain controls within this
    # x round of its fold points (schem.release_folds), in the search's second pass
    'fold_release_rounds': 6,                # engine 1.7.0 (C.3): at most this many release rounds
    'export_node_gap_max_px': 48.0,          # engine 1.7.0 (6.2): the scorer's form leaves out grid samples near a drawn
    # node, the gap doubled from 6 reader px up to this when a triangle flips (second pass)
    'warp_grid_u': 25.0,                     # 6.2 warp_L<k>.png "a deformed 25 u grid"
    'spread_grid_u': 10.0, 'spread_step_u': 0.5,   # engine: W's scale spread, central differences on a 10 u grid
    'side_head_min_u': 5.0,                  # engine: I3 reads a way's side over at least this much of its head
    'contracted_skip_u': 20.0,               # engine: no W controls within this of a contracted member (L4)
    'place_member_u': 1.0,                   # engine: a place drawn at its own point leaves from a member within this
    'chord_clear_factor': 1.25,              # engine: an L4 place clears a chord it is not on by this x I19_px
    'chord_clear_rounds': 4,                 # engine: rounds of the L4 chord clearance (C.2 layout with W)
    'enlarge_cap_px': {'L3': 760, 'L4': 900},
    'min_scale': {WD.BUILDING: 0.45, WD.ROW: 0.45, 'tall_thin': 0.6, 'point': 0.6, WD.CAR_PARK: 0.6, 'area': 1.0},
    # ---- D lettering and look ----
    'hand_base_px': {'L3': 80, 'L4': 90},
    'hub_word': 1.35, 'rank_drop': 0.3, 'pictogram_min': 1.6,
    'L2_pill_px': 40, 'L2_banner_px': 44, 'L2_hub_banner_px': 60, 'L2_legend_px': 36,
    'L0_cap_height_frac': [0.028, 0.036],    # D.1 "cap height of 2.8-3.6 % of the frame extent"
    'L0_label_shrink': [1.0, 0.85, 0.72, 0.6],   # engine: a name with no free place is tried smaller (D.1)
    'label_floor_step': 0.85,                # engine: a required or point name then smaller by this, to the I15 floor
    'exit_word_shrink': [1.0, 0.85, 0.72, 0.6],  # engine: an exit word with no free place beside its arrow is tried
                                                 # smaller, never under the I15 floor in the reader copy (4.2 exits)
    'road_lum': 0.40, 'pavement_lum': 0.78,  # D.1 L0 painting
    'point_draw_max_u2': 30.0,               # engine: at L0 a single thing under this footprint is named at its dot
    'contour_min_u2': 4.0,                   # engine: at L1 ground pieces under this are not drawn
    'grass_large_u2': 5000.0,                # engine: at L2 a lawn of at least this takes the large-lawn colour
    'scale_corner_margin_px': 40,            # D.7
    # ---- page (C.1) ----
    'page': {'master_px': [3640, 4100], 'reader_px': [2000, 2253],
             'body_px': {'L1': [220, 300, 3420, 3500], 'L2': [220, 260, 3420, 3460], 'L3': [170, 200, 3470, 3820],
                         'L4': [200, 230, 3440, 4010]}},
    # ---- truth and checks (5.2, FIXED thresholds) ----
    'inverse_grid_step_px': 4, 'round_trip_max_m': 0.5, 'similarity_residual_max': 0.02,
    'I2_first_px': 12.0,                     # I2 "the first 12 px of each drawn edge" (reader px)
    'l4_place_key': [],                      # 1.8.1 (adapter pin): pairs [member, key]: L4's place holding both is
                                             # keyed by the second (instead of B.6's representative)
    'I2_tie_deg': 10.0,                      # I2 (1.8.1): ways whose true directions at a junction lie within this
                                             # of each other have no order to keep (a tie)
    'I31_max_turn_deg': 60.0,                # I31 (1.8.1): a drawn way's chord turned at most this from its true
                                             # chord through the level's one similarity (clean round)
    'I31_min_chord_px': 20.0,                # I31: drawn chords shorter than this (reader px) have no direction
    'I31_report_deg': 45.0,                  # I31: every way turned more than this is listed
    'I31_min_true_m': 3.0,                   # I31: only a way whose true chord is at least this long (the study's
                                             # arrival radius at the area: 3 m outdoors, 1 m indoors, set by the
                                             # area's adapter) can fail; a shorter one is listed with its angle
    'I32_max_cover_px': 15.0,                # I32: the drawn way (master px) a landmark's mark may cover where the world
                                             # puts no way across the thing (inside the mark less I32_inset_px)
    'I32_inset_px': 4.0,
    'mark_group_gap_m': 15.0,                # 1.8.1: a footprint's pieces closer than this (outline to outline) are one
                                             # group; a mark of several groups stands for the group nearest its front
    'marks_apart': True,                     # 1.8.1 (clean round; a recorded switch): the attempt the layout search
                                             # takes is drawn again while two marks of things apart in the world
                                             # overlap (I33): the later mark slides along its place and shrinks, then
                                             # the earlier one keeps off the later one's place (schem.keep_marks_apart)
    'I33_max_page_share': 0.05,              # I33: two marks may share this much of the smaller one on the page ...
    'I33_world_min_m2': 0.01,                # ... unless their footprints share more than this in the world (m2)
    'I33_rounds': 3,                         # 1.8.1: the attempt is drawn again at most this often to keep I33
    'I33_min_side_reader_px': 24.0,          # 1.8.1: the smallest a mark is drawn: a mark kept apart (I33) or kept
                                             # on its thing (I34) shrinks below its kind's min_scale down to this
                                             # shorter side (reader px), as large as a pill's word; then the level
                                             # fails
    'ink_record': True,                      # 1.8.1 (clean round; a recorded switch): each level's georef records
    # its barriers and open areas as drawn (inkrec), for the map text's binding (the runner's marks file, v2)
    'I34_rounds': 3,                          # 1.8.1 (I34): rounds of drawing again with a mark's place tightened
    'I34_tight_step_px': 2.0,                 # 1.8.1 (I34): reader px a round shrinks a tightened mark's thing/room
    'I34_blocking': True,                    # 1.8.1 (a recorded switch, for a diagnosis only): I34 stops the level
    'I34_tol_reader_px': 2.0,                # I34 (1.8.1, blocking): a mark keeps to its thing: its centre in the
                                             # image of the hull of the pieces it stands for (this tolerance) ...
    'I34_inside_max_out': 0.10,              # ... and a mark smaller than that image inside it, at most this outside
    'I34_room_share': 0.90,                  # I34: a thing in a room, square or the hub: this much of its mark in
                                             # their images with its footprint's
    'I34_own_share': 0.50,                   # I34: a region holds a thing when this much of its footprint lies in it
    'I35_max_deg': 90.0,                     # I35 (a report): seen from its front, a mark within this of the true
                                             # direction to its thing, against the ways there
    'I35_page_px': 90.0,                     # I35: the first stretch of a way at the front read this long (reader px)
    'I4_frame_px': 2.0,                      # I4 "within 2 px of the frame" (reader px)
    'I10_area_factor': 1.3, 'I11_clear': 0.25, 'I15_word_heights': 3.0, 'I15_min_word_px': 16.0, 'I19_px': 20.0,
    'I20_stretch': 1.25,
    'I5_island_inset_master_px': 2.0,        # engine: a line may touch the island's outline (I5: shrunk by this)
    'I9_size_tol_px': 0.5,                   # engine: word heights within half a reader px are equal (I9)
    'I15_area_label_wh': 0.5,                # engine: an area's name lies on the area grown by half a word height
    'I15_overlap_master_px2': 1.0,           # engine: boxes sharing at most 1 master px2 do not overlap (I15)
    'I19_junction_px': 2.0,                  # engine: the lines of a junction meet within 2 reader px (I19)
    'I18_start_master_px': 3.0,              # engine: a line of the hub's branch set starts on its glyph within this
    'I17_turn_deg': 15.0,                    # I17 "a turn of 15 degrees or more in the drawn polyline" (FIXED)
    'I17_turn_window_px': 40.0,              # engine: a turn is the direction change between the 40 reader px before
                                             # and after a point of the drawn polyline (I17 bends)
}

# what the document fixes: the adapter may not change these (Appendix E preamble, 4.2, 4.3, 5.2)
FIXED = ('top_k', 'l3_stretch', 'junction_share', 'spur_min_u', 'trees_L2_max', 'L3_names_max', 'L4_words_max',
         'parallel_chain_ratio', 'L3_lines_max', 'L4_lines_max', 'bend_min_deg', 'L3_bends_max', 'L4_bends_max',
         'I17_turn_deg',
         'distortion_limits', 'min_chord_frac', 'I2_first_px', 'I2_tie_deg', 'I31_max_turn_deg', 'I31_min_chord_px', 'I32_max_cover_px', 'I32_inset_px', 'mark_group_gap_m',
         'I33_max_page_share', 'I33_world_min_m2', 'I33_min_side_reader_px', 'I31_report_deg', 'I34_rounds', 'I34_tight_step_px', 'I34_tol_reader_px',
         'I34_inside_max_out', 'I34_room_share', 'I34_own_share', 'I35_max_deg',
         'I35_page_px', 'I4_frame_px', 'I10_area_factor', 'I11_clear',
         'I15_word_heights', 'I15_min_word_px', 'I19_px', 'I20_stretch', 'round_trip_max_m', 'similarity_residual_max',
         'inverse_grid_step_px', 'I5_island_inset_master_px', 'I9_size_tol_px', 'I15_area_label_wh',
         'I15_overlap_master_px2', 'I19_junction_px', 'I18_start_master_px',
         # the enclosed plazas of B.1, D.4 and D.5 (1.5.0)
         'enclosed_share', 'plaza_corners_max', 'gap_min_px',
         # the page, the layout search's fractions, the stand radius and the sign radius (4.3, C.1, B.2, I13, G.2)
         'page', 'layout_fractions', 'stand_radius_u', 'sign_radius_u', 'exit_share_master_px',
         # the unit of 1.5 (measured, never set) and the walker
         'unit_m', 'way_width_m', 'walker_width_m', 'way_width_ref_m', 'unit_base_m', 'scale_cells_per_frame')

# the per-level strengths of 4.3 (level_params may override these, within the limits the engine enforces)
STRENGTHS = ('angle_snap_w', 'angle_snap_deg', 'length_gamma', 'length_noise_sigma', 'landmark_enlarge',
             'ring_enlarge', 'stroke_wobble_px', 'page_rotation_deg', 'scale_info')
# other per-level GUIDANCE values a level_params hook may set
LEVEL_EXTRA = ('hand_base_px', 'enlarge_cap_px', 'L2_pill_px', 'L2_banner_px')
SCALE_NONE = 'none'


class ParamError(Exception):
    pass


def defaults():
    return copy.deepcopy(DEFAULTS)


def um(P, name):
    """A world length (`_u`) in metres or a world area (`_u2`) in square metres: the parameter's value times the area's
    unit (1.5; `unit_m`, measured before any threshold) or its square. A list is converted element by element. With
    u = 1 m every value is returned unchanged, bit for bit."""
    v = P[name]
    if name.endswith('_u2'):
        f = P['unit_m'] * P['unit_m']
    elif name.endswith('_u'):
        f = P['unit_m']
    else:
        raise KeyError('%s is not a parameter in u (a name ending in _u or _u2)' % name)
    if isinstance(v, (list, tuple)):
        return [x * f for x in v]
    return v * f


def validate_scale(P):
    """1.5: the adapter may tune `openings_min`, `ways_min` and `all_quantile` within guidance and never sets the
    unit."""
    bad = []
    m = P['openings_min']
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        bad.append('openings_min = %r: a whole number of at least 1 (1.5)' % (m,))
    m = P['ways_min']
    if not isinstance(m, int) or isinstance(m, bool) or m < 1:
        bad.append('ways_min = %r: a whole number of at least 1 (1.5)' % (m,))
    r = P['all_quantile']
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not 0.0 < r <= 1.0:
        bad.append('all_quantile = %r: a share in (0, 1] (1.5)' % (r,))
    return bad


def validate_walk(P):
    """B.1 (1.7.2): the adapter may tune `strip_aspect` (GUIDANCE), a number above 0."""
    r = P['strip_aspect']
    if isinstance(r, bool) or not isinstance(r, (int, float)) or not r > 0:
        return ['strip_aspect = %r: a number above 0 (B.1)' % (r,)]
    return []


def merge(P, overrides, source):
    """Apply overrides by exact Appendix E name; a dict value merges one level deep (e.g. {"scale_info": {"L4":
    "none"}}). Unknown or FIXED names are refused."""
    applied = []
    for k in sorted(overrides):
        v = overrides[k]
        if k not in P:
            raise ParamError('%s: %r is not a parameter of Appendix E (params.py)' % (source, k))
        if k in FIXED:
            raise ParamError('%s: %r is FIXED by the document and may not be changed' % (source, k))
        if isinstance(P[k], dict) and isinstance(v, dict):
            for kk, vv in v.items():
                if kk not in P[k]:
                    raise ParamError('%s: %r has no key %r' % (source, k, kk))
                P[k][kk] = copy.deepcopy(vv)
        elif isinstance(P[k], dict) or isinstance(v, dict):
            # a parameter keeps its shape (1.5.1): a per-level or keyed parameter takes a dict of its keys
            raise ParamError('%s: %r takes %s, not %r' % (source, k, 'a dict of its keys (%s)' % ', '.join(
                sorted(map(str, P[k]))) if isinstance(P[k], dict) else 'a single value', v))
        else:
            P[k] = copy.deepcopy(v)
        applied.append({'param': k, 'value': v, 'source': source})
    return applied


def level_strengths(P, lv):
    """The 4.3 strengths of one level as a dict (name -> value)."""
    return {k: P[k].get(lv) for k in STRENGTHS}


def validate_strengths(P):
    """4.3: L1 is a similarity; the strength grows or stays the same up the ladder (ring_enlarge excepted); the page
    rotation of L3/L4 is 1-2 degrees (I7: turned by no more than their seeded page rotation)."""
    bad = []
    if (P['angle_snap_w']['L1'] != 0 or P['length_gamma']['L1'] != 1 or P['length_noise_sigma']['L1'] != 0
            or P['landmark_enlarge']['L1'] != 1 or P['stroke_wobble_px']['L1'] != 0 or P['page_rotation_deg']['L1']):
        bad.append('L1 must stay a similarity (4.3): angle_snap_w 0, length_gamma 1, noise 0, enlarge 1, no wobble, '
                   'no rotation')
    seq = ('L2', 'L3', 'L4')
    for name, sign in (('angle_snap_w', 1), ('length_gamma', -1), ('length_noise_sigma', 1),
                       ('landmark_enlarge', 1), ('stroke_wobble_px', 1)):
        vals = [P[name][lv] for lv in seq]
        for a, b in zip(vals, vals[1:]):
            if sign * (b - a) < -1e-12:
                bad.append('%s must grow or stay the same up the ladder (4.3): %s' % (name, vals))
                break
    for name, lo, hi in (('angle_snap_w', 0.0, 1.0), ('length_gamma', 0.05, 1.0), ('length_noise_sigma', 0.0, 1.0),
                         ('landmark_enlarge', 1.0, 10.0), ('ring_enlarge', 0.5, 3.0), ('stroke_wobble_px', 0.0, 20.0)):
        for lv in seq:
            v = P[name][lv]
            if not (lo <= v <= hi):
                bad.append('%s %s = %s outside [%s, %s]' % (name, lv, v, lo, hi))
    for lv in ('L2',):
        if P['page_rotation_deg'][lv]:
            bad.append('page_rotation_deg %s must be 0 (I7)' % lv)
    for lv in ('L3', 'L4'):
        pr = P['page_rotation_deg'][lv]
        rng = pr if isinstance(pr, (list, tuple)) else [abs(pr), abs(pr)]
        if not (0 <= rng[0] <= rng[1] <= 2.0):
            bad.append('page_rotation_deg %s = %s: at most 2 degrees (4.3, I7)' % (lv, pr))
    if P['l3_network'] not in ('hub_tree', 'hub_tree_loops', 'spanner', 'shortest_walks', 'all'):
        bad.append('l3_network must be hub_tree, hub_tree_loops, spanner, shortest_walks or all (4.2)')
    if P['L0_form'] not in ('real_view', 'l1_over_real'):
        bad.append('L0_form must be real_view or l1_over_real (4.2)')
    for name in ('L3_place_min_px', 'stub_px'):
        v = P[name]
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not 0.0 <= v <= 400.0:
            bad.append('%s = %r: a length of 0-400 master px' % (name, v))
    for lv, v in P['scale_info'].items():
        if not isinstance(v, str):
            bad.append('scale_info %s must be a text' % lv)
    return bad
