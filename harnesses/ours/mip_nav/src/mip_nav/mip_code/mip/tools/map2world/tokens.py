"""``python -m mip.tools.map2world.tokens <cell> [override ...]``, run in MIP's folder: the ``$`` tokens a cell's outside tools are
passed (``inside.tokens``), as one JSON list on the last line. mip_nav reads it before a run, to check the run's type of input against
what the tools read (mip_nav.trip.cell_reads).

The cell is composed as MIP's runner composes it (``runner.compose_app``: the cell's folder, the search path of MIP's shared groups, a
seat), and only its ``agent.tools.inside`` is resolved: the facts a trip fills at launch (its briefing's ``???``) are not needed for it.
mip_nav's tests check, cell by cell, that this table is the one ``compose_app`` gives with those facts filled."""

from __future__ import annotations

import json
import sys
from typing import Any

from mip.core.paths import CONFIGS, REPO_ROOT
from mip.tools.map2world.inside import tokens

# A cell composes only with a seat (``defaults: - harness: ???``), and the seat sets nothing of its tools: Claude's, any model id.
SEAT = ["harness=cc", "+models.navigator.cc.id=any", "model=navigator"]


def inside_table(cell: str, overrides: list[str]) -> dict[str, Any]:
    """The cell's ``agent.tools.inside``, composed as ``runner.compose_app`` composes the cell, resolved alone ({} for none)."""
    from hydra import compose, initialize_config_dir
    from omegaconf import OmegaConf
    from runner import resolve_experiment

    path = resolve_experiment(cell)
    searchpath = f"hydra.searchpath=[file://{CONFIGS},file://{REPO_ROOT / 'mip'}]"      # runner.compose_app's
    with initialize_config_dir(config_dir=str(path.parent), version_base=None):
        cfg = compose(config_name=path.stem, overrides=[searchpath, *SEAT, *overrides])
    node = OmegaConf.select(cfg, "agent.tools.inside")
    return {} if node is None else OmegaConf.to_container(node, resolve=True)


def main(argv: list[str]) -> int:
    print(json.dumps(sorted(tokens(inside_table(argv[0], argv[1:])))))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
