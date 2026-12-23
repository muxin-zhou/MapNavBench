# D-drawn: the exact text of a drawn map (the drawn reader)

The drawn reader's step (`mapnav_toolkit.map_parse.DRAWN_STEP`). No model reads the picture: our own program
(`mapnav_runner.drawn_text`, version 2) writes the level's topology (`wg-topology-1`, the toolkit's stored schema)
from the map maker's record of that drawing. This file is the rule it writes by; its sha256 is the step's prompt
sha256, so a change of a rule, a number or a word below is a new file and a new key. The writer's test holds the
program to this file (every word, every parameter).

## The rule

The map text says only what the picture draws. Every node, edge and place of the text can be traced to drawn ink or
to a drawn outline of the level's own picture; nothing of the truth that the drawing does not carry. Positions are
fractions of the picture; lengths run along the drawn line or the straight link, in metres by the drawn scale bar
where the picture has one, else as fractions of the picture's width; names exactly as drawn. Never a true coordinate,
a true length, an id of the record, a title, a request, a goal, anything of another level. What the picture shows
without a name (a bench, a bed of flowers, furniture) is not in the text; the picture shows it to a reader who sees
the picture.

Allowed sources, the only fields read:
- the picture: its size; its pixels only in the check and in admitting a barrier not recorded (its visibility, below);
- the level's drawn graph: each node's place on the picture, each edge's drawn line, its drawn kind and whether it is
  drawn as a room's floor; the record's ids only to join them;
- the level's labels: each name's text, the thing it names (only to join the marks of one thing), its box;
- the engine's record of the drawing (its georef): its exit arrows' outlines, its north sign and stubs, its legend's
  words in order, its scale bar's words and drawn length, its page sizes and turn, whether its strokes wobble,
  whether its symbols are drawn large, its name items' ink; never where a thing's way reaches it in the world;
- the level's marks file: each thing's drawn shape, the piece its name is written on, its name's box, its form, a
  numbered marker; the open areas (their inside as drawn); the barriers (walls, building and room outlines, boxes:
  their ink as drawn); the covers (what is painted over a way's line: an exit's box, the hub's island, a thing painted
  over it; their outline as drawn); never its truth;
- for a barrier drawn too thin or too mixed for its pixels to hold one ink (the marks file's not recorded), the
  engine's record of a drawn barrier's outline, admitted only with this test: the picture visibly draws it (at a
  point every VIS_STEP_PX along the outline, a pixel within VIS_IN_PX of it, on or inside it, differs by VIS_DIFF at
  least, the most of R, G, B, from the median of the floor VIS_OUT_PX to VIS_FLOOR_PX outside it nearby; visible
  over VIS_SHARE of its outline at least). One that fails is no barrier of the text; each is listed with its share.

## Nodes and edges

1. Ways. Every edge the level draws as a line (not a room's floor) is a stroke: its drawn line, less what a cover
   hides (painted over it): a way is its visible pieces, each ending where its ink ends at the cover's edge (an end
   that is no unjoined end, 4; at an exit's box, the end at its exit arrow, 2); a piece that only runs along one
   cover's edge (within JOIN_PX of it, both its ends on it) is that edge, half painted over, and no piece. A stroke's
   inked end within JOIN_PX of its node meets the node there; else the way ends where its ink ends (a way end of its
   own).
   Nodes where strokes meet or end; a bend where a stroke leaves its straight line by more than BEND_TOL_PX
   (Douglas-Peucker on the drawn line); a kind change where two kinds meet. Kind by how the level draws it:
   - L0, L1: walkway, crossing and open_area each as drawn (each kind its own line style and legend entry);
   - L2: walkway and open_area drawn alike as walkway; crossing as drawn;
   - L3: every way drawn alike as walkway;
   - L4: every way and every connection drawn alike as walkway.
2. Exits. A way's inked end at an exit arrow (within EXIT_TOL_PX of the arrow or of the box painted at it), or a
   room's doorway there, is a boundary_exit node; the arrows no way or room reaches are listed in the map notes with
   their place.
3. Open floor. A room drawn as floor (its floor drawn, not its ways), and a room, hub or square drawn by its outline
   or filled, on which no way is drawn (no point inside it where ways meet, no way across it), is open floor. Its
   members: the points where drawn ways reach it (a room's doorways: where its floor meets a drawn way, another room
   or an exit; else the inked ends of ways at it or inside it, a way's end at a cover painted on it included) and the
   places drawn inside it (5). Every two members' line is the shortest line between them that stays inside it
   (EDGE_TOL_PX) and crosses no barrier (its ink, or a not recorded one's visible outline; but within CLEAR_PX of a
   member, where it starts in an opening or at a mark): straight where it can, else turning at the
   floor's inner corners (CORNER_PX inside its drawn edge or a barrier's ink, found on the floor less the barriers
   simplified by SIMPLIFY_PX; a node at each turn). The lines are taken in order of length (ties by the two members'
   keys), and a line is listed only if the lines already listed give no route between its two members within
   LINK_STRETCH of its length. Each straight piece of a listed line is an open_area edge, also where a drawn way joins
   the same two points (the way is drawn longer than the straight line). So the edges are a selection of the lines,
   and between any two members the text's edges give a route at most LINK_STRETCH times the shortest way across the
   floor. Two members no such line joins stay apart.
4. Unjoined ends. Ways the drawing meets at one point whose ink stops short of it, not on one open floor: two such ends
   at most GAP_PX apart are joined by an edge of kind unknown, status uncertain, with the words edge.gap; farther
   apart they stay two ends.

Node ids x1, x2, ... in reading order: top to bottom (fy to POS_DECIMALS decimals), then left to right. Kind:
boundary_exit at an exit; place where a place is bound; junction where three or more edges meet; else waypoint. Label:
the word exit; else the names of the places bound there; else opening (a member of open floor), junction, way end,
kind change or bend. Names: the places' names, sorted. Description empty, visible landmarks none. Edge ids w1, w2, ...
by their ends' reading order and length. Length along the drawn line (a stroke) or the straight link: with a scale
bar, metres to M_DECIMALS decimals (unit m, source scale_bar); else the fraction of the picture's width to
REL_DECIMALS decimals (unit relative, source estimated). Status supported (unknown edges: uncertain), description
empty (unknown edges: edge.gap).

## Places

5. One place per named or numbered thing (a name on the map, a numbered marker with its legend entry; the marks of one
   thing are one place), named exactly as drawn (an L2 area's name drawn on a ribbon in capitals as drawn), or by its
   legend entry when only its number is drawn; a thing drawn with neither is no place (its outline may still be a
   barrier or open floor). Its mark is its drawn shape: the piece its name is written on, or the
   open area it names; the name's box only where no shape is drawn. The mark's middle is its centre, or a point inside
   it where the centre is not. Its node, by the first rule that holds:
   - (i) marker: its drawn marker (L2's numbered circle): a node of the ways within the marker, else the point of a way
     under it, else (on open floor) a node at the marker, a member of that floor;
   - (iii) own floor: a thing that is itself open floor a way reaches: a node at its middle, a member of it;
   - (i) way end: for a thing that is not an open area, the inked ends of ways of degree 1 (not an exit, not a member
     of open floor) within END_TOL_PX of its mark: every such end;
   - (iii) inside: a thing drawn inside open floor (its mark's middle within EDGE_TOL_PX of the floor): a node at its
     mark's middle, moved into the floor, a member of that floor;
   - (ii) on way, nearest, cut off: else the point of the drawn ways nearest to its mark that a straight line from the
     mark reaches without crossing a barrier's ink (the ways searched every SAMPLE_PX), a node of its own; where a way
     runs across the mark, the point of it inside the mark nearest the mark's middle; where every way is cut off by
     drawn lines, the nearest point regardless, and its words say so;
   - apart: a mark farther than REACH_FRAC of the picture's width from that point is drawn apart: a node at its mark's
     middle with no edge.
   The place's description says which (the words place.*), with place.where (its mark's middle) when two places have
   one name or one node: two things whose own rules bind them to one drawn point share that node, and no point is
   made up to part them. Places in the reading order of their marks.

## Map notes

6. Filled by fixed sentences (below) with what the picture shows: the style by the scale bar, the legend and the
   strokes (with style.open_floor where the text holds open floor); the scale bar's words and its metres per picture
   width; the north sign's direction from the page's turn (none on a level without one); the legend's words in order,
   a numbered entry as legend.numbered; the exits and the lone exit arrows; the warnings of a drawing not to scale; the
   short strokes of the sketches.

## Parameters

- VERSION: 2
- JOIN_PX: 2.5
- BEND_TOL_PX: 6.0
- EXIT_TOL_PX: 5.0
- EDGE_TOL_PX: 10.0
- CLEAR_PX: 10.0
- CORNER_PX: 6.0
- SIMPLIFY_PX: 2.0
- LINK_STRETCH: 1.01
- GAP_PX: 40.0
- END_TOL_PX: 10.0
- REACH_FRAC: 0.05
- SAMPLE_PX: 3.0
- POS_DECIMALS: 3
- REL_DECIMALS: 3
- M_DECIMALS: 1
- CHECK_TOL_PX: 8.0
- INK_TOL: 48
- WAY_INK_SHARE: 0.9
- BARRIER_INK_SHARE: 0.5
- BLANK_END_PX: 3.0
- STEP_PX: 1.0
- COVER_PX: 2.0
- RUN_PX: 3
- PATCH_OUTLINE_PX: 2.0
- PAPER_SHARE: 0.005
- NAMED_TOL: 4
- VIS_STEP_PX: 2.0
- VIS_IN_PX: 2.0
- VIS_OUT_PX: 3.0
- VIS_FLOOR_PX: 6.0
- VIS_DIFF: 32
- VIS_SHARE: 0.6

## Fixed words

- label.exit: exit
- label.junction: junction
- label.way_end: way end
- label.bend: bend
- label.kind_change: kind change
- label.opening: opening
- style.top_view: Plan drawn to scale over a top view of the place.
- style.plan: Plan drawn to scale.
- style.illustrated: Illustrated plan.
- style.sketch: Hand-drawn sketch.
- style.open_floor: Rooms and other open floor are drawn as floor, not as ways: the text joins their openings and the places drawn inside them by open_area edges, straight lines across the floor that cross no drawn line, meeting at a node where a line turns at a corner of the floor. The edges are a selection: a missing edge does not mean a blocked line. Between any two openings or places of one floor, the edges give a route at most 1 % longer than the shortest way across the floor, unless part of the floor is marked not mapped.
- exits.many: {n} exit arrows are drawn at the end of a way or at a room's opening; each such point is a boundary_exit node.
- exits.one: One exit arrow is drawn at the end of a way or at a room's opening; that point is a boundary_exit node.
- exits.none: No exit arrow is drawn at the end of a way or at a room's opening.
- exits.lone_many: {n} more exit arrows are drawn with no way or room at them: {where}.
- exits.lone_one: One more exit arrow is drawn with no way or room at it: {where}.
- at: at fx {fx}, fy {fy}
- warn.not_to_scale: Not drawn to scale: positions and lengths are only roughly in proportion.
- warn.enlarged: Places and symbols are drawn larger than the things they stand for.
- other.stubs: {n} short strokes branch off the lines and stop; they are not listed as ways.
- other.stub_one: One short stroke branches off the lines and stops; it is not listed as a way.
- legend.numbered: {number}: {text}
- edge.gap: The lines stop near each other; no line is drawn between them.
- place.marker: At its drawn marker.
- place.way_end: A drawn way ends at its mark.
- place.own_floor: The middle of its own open floor; joined across the floor to its openings.
- place.inside: Drawn inside open floor; joined across the floor to its openings.
- place.on_way: A drawn way runs across its mark; this is the point of the ways nearest its middle.
- place.nearest: No way is drawn to it; this is the nearest point of the drawn ways.
- place.cut_off: No way is drawn to it and drawn lines cut every way off from it; this is the nearest point of the drawn ways.
- place.apart: Drawn apart from the ways; no way reaches it.
- place.where: Drawn at fx {fx}, fy {fy}.

## The check

The text is entered only when it passes the writer's check (`audit`), which proves the rule again from the outside,
against the record's raw lines and the picture's pixels, independently of how the text was made:
- the text made again from the record is the text, byte for byte;
- every edge has one reason and passes its test: a drawn way (its straight line within CHECK_TOL_PX of a raw drawn
  line; way ink within CHECK_TOL_PX at WAY_INK_SHARE of its points at least, a point under a name or a panel drawn
  over the map, or at its exit arrow, counting as inked); open floor (inside that open floor, which is open floor
  again by the record; crossing no barrier but its own places' marks; no RUN_PX pixels in a row of a barrier's ink on
  it, a pixel being a barrier's ink when, of the colours the picture is drawn in (the inks the record names, and the
  colours of PAPER_SHARE of its pixels at least, its paper, floors and fills, but those within NAMED_TOL of a named
  ink), its nearest is a barrier's ink or a colour drawn mostly inside the barriers' outlines (a fill as drawn),
  within INK_TOL; but within COVER_PX of a name, a symbol, a way, an exit or its own
  places' marks, and within CORNER_PX of its floor's drawn edge, which a link may follow, and the pixels of a listed
  run (one link's on one picture, each found) that the colour test takes for a barrier's ink where the record draws
  no barrier, INK_RUN_ROWS); unjoined ends (two inked
  ends of raw lines, at most GAP_PX apart, no pixel of a way's or a barrier's ink between them but within
  BLANK_END_PX of its ends);
- every barrier's ring is its ink in the picture (at least BARRIER_INK_SHARE of its pixels within INK_TOL of its ink);
  a barrier not recorded (drawn too thin or too mixed to hold one ink) is held to no ink: its outline, where given
  and visible (above), is a barrier all the same, and each is listed with its share;
- every two members of an open floor (found again from the raw record, with the places bound to it) are joined by
  the text's edges (each its own line's length) within LINK_STRETCH of the shortest way across the floor, found
  apart from how the lines were listed: over all its members and corners at once, each straight piece inside the
  floor and crossing no barrier as above, passing other members where shorter (the promise of style.open_floor); a
  member no way across the floor reaches is listed, and members the floor parts into two groups or more fail the
  check;
- every raw drawn line lies under the text's drawn-way edges; every junction, way end and exit of the drawing is a
  node of the text; every exit node is at an exit arrow;
- every named or numbered thing is one place, bound by the first rule of 5 that holds for it, found again from the raw
  record (the ways searched every STEP_PX), at its distance (within SAMPLE_PX);
- every goal of the level's trips is one place; no number, word or id but the allowed ones (the fixed words above,
  the names as drawn, the legend's and the scale bar's own words, positions, lengths, counts).
It is checked again by deriving it again from the record, byte for byte (`./mapnav area drawn-text <area>` makes,
checks and compares; `--write` enters, `--pin` names the entries in the manifest).

A silent map (M0 with a closed stretch marked "not mapped") has M0's text less every edge whose own line (the drawn
line it stands for, or its straight link) lies inside the closed patch (its inside and its edge) for PATCH_OUTLINE_PX
or more of its length, every node whose drawn point the closed patch covers (the picture paints over it) and every
exit arrow with no way or room at it the patch hides, the sentence on exit arrows counting the arrows kept
(exits.many, exits.one or exits.none, and exits.lone_many or exits.lone_one); nothing else changed (an edge whose line
touches the closed patch at points only stays; so on a floor the patch meets, a route the left-out links gave may be
longer or gone, which style.open_floor's words allow). Nothing is decided nearer the patch's edge than
PATCH_OUTLINE_PX (the width of the dashed outline the patch paints just inside its edge): the text is refused where a
node lies within PATCH_OUTLINE_PX of the edge, on either side, or an edge's line lies inside the closed patch for some
length but less than PATCH_OUTLINE_PX. It is refused, too, where the patch hides a place's node, a name, a thing's
mark, a panel, the scale bar or a short stroke, or an exit arrow but in part or apart from its node, and where a node
is kept with no edge and no place. Its entry is derived from M0's entry and derived again by the parse cache's own
check.
