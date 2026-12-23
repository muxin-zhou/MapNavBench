"""The topology node nearest a world position: one rule for the scorer (``score.episode``), the oracle channel
(``sim.oracle``, which never imports the scorer) and the runner (``mapnav_runner.truth``). EVALUATION SIDE ONLY."""
from __future__ import annotations

from typing import Mapping, Optional, Sequence, Tuple

import numpy as np


def nearest_node(nodes_world: Mapping[str, Sequence[float]], xy) -> Tuple[Optional[str], Optional[float]]:
    """(node id, distance m) of the topology node nearest the world position ``xy``, Euclidean in the world, the first
    in table order on a tie (numpy argmin); ``nodes_world`` is {node_id: (x, y)} in topology order. (None, None) for
    an empty table."""
    if not nodes_world:
        return None, None
    ids = list(nodes_world)
    d = np.linalg.norm(np.asarray([nodes_world[i][:2] for i in ids], dtype=float) - np.asarray(xy, dtype=float)[:2],
                       axis=1)
    k = int(np.argmin(d))
    return ids[k], float(d[k])


__all__ = ["nearest_node"]
