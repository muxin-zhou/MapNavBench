"""What on a stage is paint (``sim/carrier/paint.py``): named a decal, with no body. The stage's own check of it:
``test_carrier_isaac.py``; walked through: the course's paint lanes."""
import pytest

from mapnav_eval.sim.carrier.paint import is_flat, is_paint

QUAD = [(-1.28, -2.56, 2.56), (-1.28, 2.56, 2.56), (-1.28, -2.56, -2.56), (-1.28, 2.56, -2.56)]    # area C's decal mesh
BOX = [(x, y, z) for x in (-1.0, 1.0) for y in (-1.0, 1.0) for z in (-1.0, 1.0)]
BENT = [(0.0, 0.0, 0.0), (1.0, 0.0, 0.0), (1.0, 1.0, 0.0), (0.0, 1.0, 0.01)]


@pytest.mark.parametrize("points, flat", [
    (QUAD, True), (QUAD[:3], True), (BOX, False), (BENT, False), (QUAD[:2], False), ([], False),
], ids=["quad", "triangle", "box", "bent", "two", "none"])
def test_what_has_no_body(points, flat):
    assert is_flat(points) is flat


@pytest.mark.parametrize("names, points, paint", [
    (("/World/Map/DecalTemplate_Inst683/NewDecalComponent", ""), QUAD, True),       # area C's
    (("/World/Map/road_DECAL_12", ""), QUAD, True),
    (("/World/Map/Mesh_7", "/World/Looks/M_Decal_Road"), QUAD, True),               # another exporter's mesh name
    (("/World/Map/DecalTemplate_Inst1/Box", ""), BOX, False),                       # it has a body
    (("/World/Map/Plane_3", "/World/Looks/M_Curb"), QUAD, False),                   # a floor, a wall, a sign
    (("/World/Map/LB_Decoration_12", ""), BOX, False),
], ids=["area_C", "any_case", "by_material", "a_solid", "a_sheet", "anything_else"])
def test_what_is_paint(names, points, paint):
    assert is_paint(names, points) is paint
