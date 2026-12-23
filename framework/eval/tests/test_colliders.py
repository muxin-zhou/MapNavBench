"""A stage's collider triangles (``mapnav_eval.scenes.colliders``, owner decision O91: an indoor area's free floor is
made from them): polygons fanned in order, points through USD's row-vector transforms element by element, a mirrored
or left-handed mesh's front faces turned, a Z plane over the box, triangles outside the box dropped; and, in a Python
with pxr (this Python, which scripts/setup.sh gives the lock's usd-core, else ``MAPNAV_USD_PYTHON``), the reader on a small stage of each collider kind PhysX takes: a mesh, a mesh-merge
prim's collection (an Xform's and a Mesh's, as a GRScenes model's Instance prim), a Z plane, one disabled, one only
paint, and an approximation it does not read refused."""
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

from mapnav_eval.scenes import colliders as C


def test_polygons_are_fanned_from_their_first_vertex_in_order():
    a, b, c = C.fan([4, 3, 2, 5], [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13])
    assert list(zip(a, b, c)) == [(0, 1, 2), (0, 2, 3), (4, 5, 6), (9, 10, 11), (9, 11, 12), (9, 12, 13)]
    with pytest.raises(C.CollidersRefused):
        C.fan([3, 3], [0, 1, 2, 3, 4])


def test_points_go_through_usds_row_vector_transform_in_metres():
    M = np.array([[0.0, 1.0, 0.0, 0.0], [-1.0, 0.0, 0.0, 0.0], [0.0, 0.0, 1.0, 0.0], [10.0, 20.0, 30.0, 1.0]])
    got = C.world_points([[1.0, 0.0, 0.0], [0.0, 2.0, 0.0]], M, 0.01)
    assert np.allclose(got, [[0.1, 0.21, 0.3], [0.08, 0.2, 0.3]])
    assert not C.mirrors(M) and C.mirrors(np.diag([1.0, -1.0, 1.0, 1.0]))


@pytest.mark.parametrize("left, mirror", [(False, False), (True, False), (False, True), (True, True)])
def test_a_triangles_front_face_is_its_right_handed_one_in_the_world(left, mirror):
    """A unit square whose right-handed face is up: up in the world unless it is authored leftHanded; a transform that
    mirrors it (here across y, which leaves an up face up) turns its winding, not its face, as the simulator's normals
    face."""
    M = np.diag([1.0, -1.0 if mirror else 1.0, 1.0, 1.0])
    T = C.mesh_triangles([[0, 0, 0], [1, 0, 0], [1, 1, 0], [0, 1, 0]], [4], [0, 1, 2, 3], M, 1.0, left,
                         (-5.0, -5.0, 5.0, 5.0))
    n = np.cross(T[:, 1] - T[:, 0], T[:, 2] - T[:, 0])
    assert len(T) == 2 and np.all(np.sign(n[:, 2]) == (-1.0 if left else 1.0))


def test_triangles_outside_the_box_are_dropped_and_a_plane_covers_the_box():
    T = C.mesh_triangles([[0, 0, 0], [1, 0, 0], [1, 1, 0], [20, 20, 0], [21, 20, 0], [21, 21, 0]], [3, 3],
                         [0, 1, 2, 3, 4, 5], np.eye(4), 1.0, False, (-1.0, -1.0, 2.0, 2.0))
    assert len(T) == 1
    P = C.plane_triangles(0.5, (-1.0, -2.0, 3.0, 4.0))
    assert P.shape == (2, 3, 3) and np.all(P[:, :, 2] == 0.5)
    assert np.all(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2] > 0)
    assert np.isclose(0.5 * np.abs(np.cross(P[:, 1] - P[:, 0], P[:, 2] - P[:, 0])[:, 2]).sum(), 24.0)


STAGE = """#usda 1.0
(
    metersPerUnit = 1
    upAxis = "Z"
)
def Xform "World"
{
    def Mesh "Floor" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI"])
    {
        uniform token physics:approximation = "none"
        int[] faceVertexCounts = [4]
        int[] faceVertexIndices = [0, 1, 2, 3]
        point3f[] points = [(0, 0, 0), (4, 0, 0), (4, 4, 0), (0, 4, 0)]
    }
    def Xform "Model" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysxMeshMergeCollisionAPI",
                                              "CollectionAPI:collisionmeshes"])
    {
        rel collection:collisionmeshes:includes = </World/Model/Kept>
        def Mesh "Kept"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(1, 1, 1), (2, 1, 1), (2, 2, 1)]
        }
        def Mesh "Left"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(1, 1, 2), (2, 1, 2), (2, 2, 2)]
        }
    }
    def Mesh "Instance" (prepend apiSchemas = ["PhysicsCollisionAPI", "PhysicsMeshCollisionAPI",
                                                "PhysxMeshMergeCollisionAPI", "CollectionAPI:collisionmeshes"])
    {
        uniform token physics:approximation = "none"
        rel collection:collisionmeshes:includes = </World/Instance>
        def Mesh "Part"
        {
            int[] faceVertexCounts = [3]
            int[] faceVertexIndices = [0, 1, 2]
            point3f[] points = [(3, 3, 0.5), (3.5, 3, 0.5), (3.5, 3.5, 0.5)]
        }
    }
    def Plane "Ground" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        uniform token axis = "Z"
        double3 xformOp:translate = (0, 0, -1)
        uniform token[] xformOpOrder = ["xformOp:translate"]
    }
    def Mesh "Off" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        bool physics:collisionEnabled = 0
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 5), (1, 0, 5), (1, 1, 5)]
    }
    def Mesh "decal_sticker" (prepend apiSchemas = ["PhysicsCollisionAPI"])
    {
        int[] faceVertexCounts = [3]
        int[] faceVertexIndices = [0, 1, 2]
        point3f[] points = [(0, 0, 0.001), (1, 0, 0.001), (1, 1, 0.001)]
    }
}
"""


def _usd_python():
    """This test's Python when it has pxr (the reference venv: scripts/setup.sh installs the lock's usd-core), else
    the one ``MAPNAV_USD_PYTHON`` names; a run with neither fails, naming why (it is never skipped)."""
    for py in (sys.executable, os.environ.get("MAPNAV_USD_PYTHON")):
        if py and subprocess.run([py, "-I", "-B", "-c", "import pxr"], capture_output=True).returncode == 0:
            return py
    pytest.fail("needs a Python with pxr: this one (scripts/setup.sh installs usd-core) or MAPNAV_USD_PYTHON")


def test_the_reader_takes_each_collider_kind_physx_takes(tmp_path):
    stage = tmp_path / "stage.usda"
    stage.write_text(STAGE)
    record = C.run(stage, (-1.0, -1.0, 5.0, 5.0), tmp_path / "out", _usd_python(), log=lambda *_: None)
    tri, owners, again = C.load(tmp_path / "out")
    assert record == again and record["colliders"] == 4 and record["merge_colliders"] == 2
    assert record["planes"] == [{"path": "/World/Ground", "z": -1.0}] and record["paint"]["taken_out"] == 1
    zs = sorted({round(float(z), 3) for z in tri[:, :, 2].mean(1)})
    assert zs == [-1.0, 0.0, 0.5, 1.0]                  # the floor, the kept member, the Instance's part, the plane
    assert len(tri) == 2 + 1 + 1 + 2 and owners.max() == record["owners"] - 1


def test_an_approximation_the_reader_does_not_take_is_refused(tmp_path):
    stage = tmp_path / "stage.usda"
    floor = '"none"\n        int[] faceVertexCounts = [4]'           # the floor mesh's approximation, made a hull
    stage.write_text(STAGE.replace(floor, floor.replace('"none"', '"convexHull"')))
    with pytest.raises(C.CollidersRefused, match="convexHull"):
        C.run(stage, (-1.0, -1.0, 5.0, 5.0), tmp_path / "out", _usd_python(), log=lambda *_: None)
