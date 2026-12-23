"""An area's scoring settings: its success-zone setting and its comparison pins (band raster, out-of-area rule).

They are read from the area's manifest when it carries the optional ``scoring`` block (a MapLadder area's
``data/mapladder/area_<id>.json``, ``mapnav.mapladder_area/1``; a BIM area's ``data/bim/area_<id>.json``,
``mapnav.bim_area/1``, P26: ``FAMILIES``, each family's id prefix, folder and schema; the block's schema
``AREA_SCORING_SCHEMA``), else
from the scorer config (``scorer_config.json``: ``success_zones``, ``band_raster_sha256``, ``band_raster_grid``,
``band_raster_sources``, ``area_rule_sha256``), so a new area is scored for comparison without editing the scorer
package. A manifest's block is taken whole (a pin it
leaves out is unpinned, never filled from the config), and a run scored from a manifest records the manifest's sha256
in its scoring parameters (``episode.score_episode``'s ``area_scoring``), so its rows never pair with rows scored from
the config.

    {"scoring": {"schema": "mapnav.area_scoring/1", "success_zones": "indoor",
                 "band_raster_sha256": "<64 hex>", "band_raster_grid": {x0, y0, metres_per_pixel, shape_hw,
                 carla_to_isaac}, "band_raster_sources": {<a key of RASTER_SOURCES>: "<64 hex>" or null},
                 "area_rule_sha256": "<64 hex>"}}

The raster's grid and sources are the scorer config's tables of the same names in the block's form
(``comparison_raster.pin_of_grid``; ``episode.RASTER_SOURCES``), so a manifest-scored area is compared on its band
raster as a config-scored one is (a BIM floor's: ``mapnav_runner.bim_rasters``).

The block has one check, ``block_problems``: the runner's manifest check (``mapnav_runner.areas.manifest_problems``)
applies it too, so a manifest the runner accepts is one the scorer reads, and the other way round. The rest of the
manifest is the runner's to check; the scorer reads only its schema, its area and this block (``area_settings``).
"""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import List, Optional

from .. import paths
from .refusal import SpecRefused

AREA_SCORING_SCHEMA = "mapnav.area_scoring/1"
MANIFEST_SCHEMA = "mapnav.mapladder_area/1"        # the manifest's own schema (mapnav_runner.areas.SCHEMA)
MANIFEST_DIR = Path("data") / "mapladder"          # relative to the repository root (mapnav_runner.areas.MANIFESTS)
SETTING_KEYS = ("success_zones", "band_raster_sha256", "area_rule_sha256", "band_raster_grid", "band_raster_sources")
SHA_KEYS = ("band_raster_sha256", "area_rule_sha256")
GRID_KEYS = ("x0", "y0", "metres_per_pixel", "shape_hw", "carla_to_isaac")   # comparison_raster.pin_of_grid's
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
EPISODE_AREA_RE = re.compile(r"^area_(ml[A-Za-z0-9]+)$")    # an episode row's area of a MapLadder area: area_<id>
BIM_MANIFEST_SCHEMA = "mapnav.bim_area/1"                    # a BIM area's manifest (mapnav_runner.bim_areas.SCHEMA)
BIM_MANIFEST_DIR = Path("data") / "bim"                      # (mapnav_runner.bim_areas.MANIFESTS)
BIM_EPISODE_AREA_RE = re.compile(r"^area_(bim[A-Za-z0-9]+)$")
# The area families whose manifests may carry the block: (episode area pattern, folder, schema, the scorer config's
# private override of the folder). An area matches one family at most (the id prefixes differ).
FAMILIES = ((EPISODE_AREA_RE, MANIFEST_DIR, MANIFEST_SCHEMA, "_manifest_dir"),
            (BIM_EPISODE_AREA_RE, BIM_MANIFEST_DIR, BIM_MANIFEST_SCHEMA, "_bim_manifest_dir"))


class AreaScoringError(SpecRefused):
    """An area manifest the scorer cannot read its scoring settings from."""


def block_problems(block) -> List[str]:
    """What is wrong with a manifest's ``scoring`` block (empty: nothing). The one check of the block."""
    if not isinstance(block, dict):
        return [f"scoring must be an object, not {type(block).__name__}"]
    out = []
    if block.get("schema") != AREA_SCORING_SCHEMA:
        out.append(f"scoring.schema is {block.get('schema')!r}, not {AREA_SCORING_SCHEMA!r}")
    unknown = sorted(set(block) - {"schema", *SETTING_KEYS})
    if unknown:
        out.append(f"scoring has unknown keys {unknown}")
    if not isinstance(block.get("success_zones"), str):
        out.append("scoring.success_zones must name a setting (score.episode.ZONE_SCALES)")
    grid = block.get("band_raster_grid")
    if grid is not None and not (isinstance(grid, dict) and sorted(grid) == sorted(GRID_KEYS)):
        out.append(f"scoring.band_raster_grid must name exactly {list(GRID_KEYS)} (comparison_raster.pin_of_grid)")
    sources = block.get("band_raster_sources")
    if sources is not None:
        from .episode import RASTER_SOURCES
        if not (isinstance(sources, dict) and set(sources) <= set(RASTER_SOURCES) and all(
                v is None or (isinstance(v, str) and SHA256_RE.match(v)) for v in sources.values())):
            out.append(f"scoring.band_raster_sources must map keys of {list(RASTER_SOURCES)} to 64 hex or null")
    out += [f"scoring.{k} must be 64 hex" for k in SHA_KEYS
            if k in block and not (isinstance(block[k], str) and SHA256_RE.match(block[k]))]
    return out


def manifest_dir() -> Optional[Path]:
    return None if paths.REPO is None else paths.REPO / MANIFEST_DIR


def _refuse(code: str, name: str, problem: str, fix: str):
    raise AreaScoringError(code, f"{name}: {problem}", fix)


def _manifest_block(area: str, folder: Optional[Path], pattern=EPISODE_AREA_RE, schema: str = MANIFEST_SCHEMA):
    """(the manifest's ``scoring`` block, the manifest's sha256), or (None, None) when the area has no manifest or its
    manifest no block; ``AreaScoringError`` for a manifest that is not one, or a block ``block_problems`` refuses."""
    m = pattern.match(area)
    if folder is None or m is None:
        return None, None
    p = Path(folder) / f"{area}.json"
    if not p.is_file():
        return None, None
    raw = p.read_bytes()
    try:
        doc = json.loads(raw)
    except ValueError as exc:
        _refuse("area_scoring.manifest", p.name, f"not JSON ({exc})", "fix the manifest: ./mapnav area check")
    if not isinstance(doc, dict) or doc.get("schema_version") != schema or doc.get("area") != m.group(1):
        what = (type(doc).__name__ if not isinstance(doc, dict)
                else f"schema_version {doc.get('schema_version')!r}, area {doc.get('area')!r}")
        _refuse("area_scoring.manifest", p.name, f"not the {schema} manifest of {m.group(1)} ({what})",
                "fix the manifest: ./mapnav area check")
    if "scoring" not in doc:
        return None, None
    problems = block_problems(doc["scoring"])
    if problems:
        _refuse("area_scoring.block", p.name, "; ".join(problems),
                f"give schema {AREA_SCORING_SCHEMA!r}, success_zones (a setting) and optional 64-hex "
                f"band_raster_sha256 / area_rule_sha256, nothing else")
    return doc["scoring"], hashlib.sha256(raw).hexdigest()


def area_settings(area, scorer_config: dict) -> dict:
    """{success_zones, band_raster_sha256, area_rule_sha256 (each None when not named), source ("manifest" or
    "scorer_config"), manifest_sha256 (None from the config)} of an episode row's ``area``. The manifests' folder is
    the area family's in the repository (``FAMILIES``: ``MANIFEST_DIR``, ``BIM_MANIFEST_DIR``), or the config's
    private override (``_manifest_dir``, ``_bim_manifest_dir``; as ``_path``: set by a caller, never in the file)."""
    block, sha = None, None
    for pattern, rel, schema, override in FAMILIES:
        if isinstance(area, str) and pattern.match(area):
            folder = scorer_config.get(override) or (None if paths.REPO is None else paths.REPO / rel)
            block, sha = _manifest_block(area, folder, pattern, schema)
    if block is not None:
        return {**{k: block.get(k) for k in SETTING_KEYS}, "source": "manifest", "manifest_sha256": sha}
    return {**{k: (scorer_config.get(k) or {}).get(area) if isinstance(area, str) else None for k in SETTING_KEYS},
            "source": "scorer_config", "manifest_sha256": None}
