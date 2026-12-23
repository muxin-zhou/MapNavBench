"""Area families (P26, fw-26): one interface for every kind of area the repository holds besides area C.

An area of a family enters by a committed manifest in the family's folder and is prepared per machine into the
profile's area store by ``./mapnav area prepare | check`` (and ``draw`` where the family draws episodes). Two
families exist:

- ``mapladder`` (``mapnav_runner.areas``, owner decision O30): a MapLadder area, ``ml<id>``, ``data/mapladder/``, its
  maps and truth from the MapLadder datasets on the Hub. Unchanged by P26: its manifests, store and behaviour are the
  same bytes (``areas`` is its module, as before);
- ``bim`` (``mapnav_runner.bim_areas``, P26): a floor of the BIM-USD corpus, ``bim<building>F<level>``, ``data/bim/``,
  its design plan as its map level (its numbered plan, level L0, where pinned: ``bim_numbered``) and its W0 stage
  from the corpus (the scene source ``bim``).

``family_of(area)`` names an area's family (None: area C, or no area of a family); the runner's truth reader
(``truth``), the machine profile (``Machine.area_manifest``, ``areas()``) and the ``area`` command go through it, so a
new family is one more entry in ``FAMILIES`` (an object with the ``Family`` members), never a branch at each caller.
The id prefixes differ, so an id names one family at most (``test_area_families``).
"""
from __future__ import annotations

from typing import Dict, List, Optional, Protocol, Sequence


class Family(Protocol):
    """What an area family gives. Each function takes the area id; ``machine`` None: the process's profile."""
    NAME: str
    LEVELS: Sequence[str]
    PARSED_MAPS: bool                                                # its maps are parsed (False: a run reads none)

    def ids(self) -> List[str]: ...                                  # the family's areas (a committed manifest each)

    def owns(self, area: str) -> bool: ...                           # the id is the family's and its manifest exists

    def area_split(self, area: str) -> str: ...                      # dev or test (owner decision O24)

    def truth_files(self, area: str, split: Optional[str] = None, machine=None) -> dict: ...

    def level_files(self, area: str, level: str, machine=None) -> dict: ...  # a MapLadder area's also takes reader=

    def prepare_problems(self, area: str, machine=None) -> List[str]: ...

    def scene(self, area: str) -> Optional[str]: ...                 # the scene name of its Isaac stage, if linked

    def run(self, args, machine) -> int: ...                         # the ``./mapnav area`` subcommands

    def manifest(self, area: str) -> dict: ...                       # its committed manifest, checked

    def check_parses(self, area: str, machine=None) -> None: ...     # its pinned parses as pinned (AreaRefused)

    def dataset(self, manifest: dict) -> dict: ...                   # {name, version, hub_tag, area, config}: shown

    def map_source(self, manifest: dict, rel: str) -> dict: ...      # {repo, tag, path}: where a map file comes from

    def derived_rows(self, area: str, rows: Sequence[dict]) -> List[dict]: ...  # rows derived from its pinned rows


class _MapLadder:
    """The MapLadder family: every member is ``areas``'s own function, called as before."""
    NAME = "mapladder"
    PARSED_MAPS = True                                               # every level's map is parsed (O96)

    @property
    def LEVELS(self):                                                # noqa: N802 (the protocol's constant)
        from .areas import LEVELS
        return LEVELS

    def ids(self):
        from .areas import ids
        return ids()

    def owns(self, area):
        from .areas import is_mapladder
        return is_mapladder(area)

    def area_split(self, area):
        from .areas import area_split
        return area_split(area)

    def truth_files(self, area, split=None, machine=None):
        from .areas import truth_files
        return truth_files(area, split, machine)

    def level_files(self, area, level, machine=None, reader="model"):
        from .areas import level_files
        return level_files(area, level, machine, reader=reader)

    def prepare_problems(self, area, machine=None):
        from .areas import prepare_problems
        return prepare_problems(area, machine)

    def scene(self, area):
        from .areas import scene_of                                  # its manifest's ``scene`` (O90), or None
        return scene_of(area)

    def run(self, args, machine):
        from .areas import run
        return run(args, machine)

    def manifest(self, area):
        from .areas import read_manifest
        return read_manifest(area)

    def check_parses(self, area, machine=None):
        from .areas import check_parses
        return check_parses(area, machine)

    def dataset(self, manifest):
        return manifest["dataset"]

    def map_source(self, manifest, rel):
        from .areas import HUB_REPO, hub_path
        return {"repo": HUB_REPO, "tag": manifest["dataset"]["hub_tag"], "path": hub_path(manifest["dataset"], rel)}

    def derived_rows(self, area, rows):                 # a redesigned level's rows (mapladder_redesign); every
        from .areas import read_manifest                 # other row of a MapLadder area is drawn
        from .mapladder_redesign import rows as redesign_rows
        return redesign_rows(read_manifest(area), rows)


class _Bim:
    NAME = "bim"
    PARSED_MAPS = False                                              # its design plan is not parsed (a paid parse, O5)

    @property
    def LEVELS(self):                                                # noqa: N802
        from .bim_areas import LEVELS
        return LEVELS

    def manifest(self, area):
        from .bim_areas import read_manifest
        return read_manifest(area)

    def dataset(self, manifest):
        """The corpus as a route shows a dataset: its name, revision (also its Hub tag), the floor and the W0 rung."""
        c = manifest["corpus"]
        return {"name": c["name"], "version": c["revision"], "hub_tag": c["revision"],
                "area": f"{c['building']} {c['storey']}", "config": f"{c['ladder']} W0 {manifest['stage']['w0']['rung']}"}

    def map_source(self, manifest, rel):
        from mapnav_eval.scenes.bim import HUB_REPO
        return {"repo": HUB_REPO, "tag": manifest["corpus"]["revision"], "path": manifest["files"][rel]["from"]}

    def __getattr__(self, name):
        if name in ("ids", "owns", "area_split", "truth_files", "level_files", "prepare_problems", "scene", "run",
                    "check_parses", "derived_rows"):
            from . import bim_areas
            return getattr(bim_areas, name)
        raise AttributeError(name)


FAMILIES: Dict[str, Family] = {"mapladder": _MapLadder(), "bim": _Bim()}


def family_of(area) -> Optional[Family]:
    """The family that holds ``area`` (its id and a committed manifest), or None."""
    for fam in FAMILIES.values():
        if fam.owns(area):
            return fam
    return None


def levels_of(area, default: Sequence[str]) -> Sequence[str]:
    """An area's map levels: its family's, else ``default`` (area C's)."""
    fam = family_of(area)
    return tuple(fam.LEVELS) if fam is not None else tuple(default)


def ids() -> List[str]:
    """Every area of every family, family by family (MapLadder first, as ``machine.areas`` listed them before)."""
    return [a for fam in FAMILIES.values() for a in fam.ids()]


def run(args, machine) -> int:
    """``./mapnav area <subcommand>``: an area's subcommand goes to its family (an id of the BIM form without a
    manifest to BIM's, any other id no family holds to MapLadder's, each refusing it); ``upload-truth`` is
    MapLadder's."""
    from .bim_areas import ID_RE as BIM_ID
    area = getattr(args, "area", None)
    fam = family_of(area) if area is not None else None
    if fam is None and isinstance(area, str) and BIM_ID.match(area):
        fam = FAMILIES["bim"]                                        # refused there, naming the missing manifest
    return (fam or FAMILIES["mapladder"]).run(args, machine)
