"""map2world's own truth on any USD stage (P26, principle T): reachability and L* for a capsule body, computed from
exactly the collision geometry PhysX would use.

Two steps. ``extract`` (needs ``pxr``: the ``stage`` extra, usd-core) takes a stage's colliders inside a floor's box
into a pinned geometry product (``geometry``); ``raster``, ``field`` and ``query`` (numpy only) turn a product and a
carrier config into the body's walkable field and answer reachability and L*. ``geometry.from_boxes`` builds a product
of the CPU box world's solids, so the box world's truth and the stage truth are one computation. The interfaces later
packages use: ``query.truth`` (one start, one goal zone) and ``query.walkable_field`` (the field, for G*).
"""
from .geometry import GeometryError, GeometryProduct, from_boxes, load
from .field import Body, FieldError, WalkableField, cell_for
from .query import answer, truth, walkable_field

__all__ = ["Body", "FieldError", "GeometryError", "GeometryProduct", "WalkableField", "answer", "cell_for",
           "from_boxes", "load", "truth", "walkable_field"]
