"""The universal inputs: built once per area from this repository and read by every harness's episodes.

    python -m mapnav_runner inputs --area C [--force] [--semantics FILE --root DIR]

<experiments>/inputs/area_<A>/
  INPUTS.json                      what was built from what: every source and output with its sha256, the checks
                                   and the method plug-ins the build imported
  <L>/map.png                      the map input of level L: data/maps/area_<A>/<L>/map.png, the raw map (every method
                                   parses it itself: owner decision R10, 2026-10-21; no topology is a method input)
  semantics.json                   the adapter's RGB semantics: the semantics configuration (data/assets/perception/
                                   semantics.json, or the one --semantics names: built only into a folder of its
                                   own, --root) with each model's folder, models/<role key>/ (``semantics_config``)
  models/<role key>/               each model's folder, assembled from exactly its declared files: links to the files
                                   of its snapshot in this machine's model cache, copies of the files the repository
                                   ships in its place (``model_files``, ``assemble``)
  eval_only/<L>/topology_nodes_world.json   EVALUATION SIDE: world positions of the nodes of the level's parse
                                   (data/areas/area_<A>/<L>/prior/topology.json, which the scorer places too)
  eval_only/episodes_index.json    EVALUATION SIDE: the episodes per level (truth; never a method input)

An episode copies its level's map into its own ``inputs/`` folder, next to the adapter configuration
(with the body's geometry and capability from ``robots``), and gives the method that folder only. Without the
semantics configuration or its models the inputs serve placement runs only (``Inputs.missing_method_inputs``).

Rules:
- parse: the level's parse record names the map's sha256 (``map_image_sha256``; a parse cache entry's under its
  ``key``), and the parse loads with the toolkit's map loader (``MapTopology``); it stays on the evaluation side (node
  table, goal places, the scorer). A MapLadder area's parse is the parse cache entry its manifest names for the level
  (``areas.level_files``). A caller that needs a level's parse among the inputs (``parse_needed``) needs its own
  level's only; the runner's runs need none (``episode.PARSE_NEEDED``: P24, O38; a labelled oracle row's relay reads
  the level's parse itself, O102). The inputs are built in full (map, node table, episodes) for the levels whose parse is pinned; a
  level without one (``unparsed_levels``), or whose parse does not hold every goal of its episodes as exactly one
  place (``truth.goal_place``, names compared past their typography by ``truth.goal_name_key``, O100: a model's parse
  may name several places alike; ``refused_levels``, with its reasons),
  gets its map alone (``map_only_levels``); the place of a goal of several members (a group) is every place so named
  together. A run that needs its level's parse is refused for such a level, naming the parse to make or the reasons:
  by the build a run asks for (``level``), by the build of no level parsed, and by ``Inputs.level``; a run that needs
  none is given the map alone (``parse`` and ``nodes_world`` None);
- node table: the level's eval-side warp (data/truth/area_<A>/<L>/warp.json, through mapnav_eval.score.warp_model) applied to each node's
  map fractions as the scorer places them (``truth.node_positions``), in mm;
- semantics: the semantics configuration (``data/assets/perception/semantics.json`` unless the build is given another,
  which never builds into the area's default folder: every run without --inputs reads that one) declares each model's
  files with their sha256 (``files_sha256``); the toolkit checks its keys before any role is read (``check_keys``).
  Each file comes from one source, in this order: the file the repository ships next to the configuration,
  ``<its folder>/<role key>/<file>`` (a file that is not a plain download); else, for a file the role's ``sources``
  names (an https URL: a file not on the Hugging Face Hub), the machine's content-addressed file store
  (``<file_store>/sha256/<hex>/<file>``), where only ``./mapnav models --fetch`` puts files; else the model's snapshot
  in the Hugging Face hub layout of the model cache (``<cache>/models--<org>--<name>/snapshots/<revision>/<file>``),
  and only then must the model be named ``<hub repo id>@<revision>``; the snapshot's other files are never used. A
  declared file that is not at its source leaves the semantics missing (the fix names the download or the fetch:
  nothing is downloaded while the inputs are built); a file that differs from the manifest stops the build.
  INPUTS.json records each model file's source and sha256, and a file-store file's URL (``models``); the built
  configuration has no ``sources``.
"""
from __future__ import annotations

import json
import re
import shlex
import shutil
import urllib.parse
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from mapnav_eval.provenance import file_sha256

from . import truth
from .machine import Machine
from .paths import REPO, SEMANTICS_CONFIG

BUILDER = "mapnav_runner.inputs/5"
EPISODE_RE = re.compile(r"^area_([A-Za-z0-9]+)-(L\d(?:s[1-9]\d{0,2}|u\d{2,3}|[AB])?)-(dev|test)-\d{4}$")  # area, level, split
# (a level L<n>, a floor's silent level L0s<k>: the numbered plan with a closure's doorway drawn as wall, bim_silent,
# a floor's updated plan L0u<t>: the numbered plan updated to the world of corpus time t<t>, bim_updated, or a
# MapLadder area's redesigned level L<n>A / L<n>B: L<n> redrawn by redesign_a/1 or overlaid by redesign_b/1,
# mapladder_redesign)
RECORD = "INPUTS.json"
DECIMALS = 3                      # node positions in mm
SEMANTICS = "semantics.json"
METHOD_SHARED = (SEMANTICS,)
MODEL_NAME_RE = re.compile(r"^([A-Za-z0-9_.-]+/[A-Za-z0-9_.-]+)@([0-9a-f]{40})$")
MODEL_ROLES = ("segmentation", "detection")       # the semantics configuration's models (its role keys)
MODELS = "models"                                 # the assembled model folders, models/<role key>/
# Where a declared model file comes from (``model_files``), and the sources whose files are linked into the model's
# folder rather than copied (a file of this machine's model cache or file store is linked; a file of this repository
# is copied).
HUB_SNAPSHOT, SHIPPED, FILE_STORE = "hub_snapshot", "shipped", "file_store"
LINKED_SOURCES = (HUB_SNAPSHOT, FILE_STORE)
SHA256_RE = re.compile(r"^[0-9a-f]{64}$")
SEMANTICS_WHAT = ("the RGB semantics: its two perception models (names, file sha256), label map, detection queries "
                  "and thresholds")
NODES_KIND = ("EVALUATION SIDE ONLY: world (Isaac) positions of the method's topology nodes, for the evaluation-side "
              "summary and the true start node; never a method input")
NODES_RULE = ("true start node = topology node nearest the settled true start (Euclidean, world frame); node world "
              "position = the level's frame applied to the node's map fractions (fx, fy, kept beside it): its "
              "eval-side warp, or its drawing where it has one (frame); at a point where a sketch draws several "
              "places as one it is one of the places drawn there")


def _write_json(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2) + "\n")


def parse_episode_id(episode_id: str):
    """(area, level, split) of an episode id such as area_C-L2-dev-0029."""
    match = EPISODE_RE.match(episode_id)
    if not match:
        raise ValueError(f"episode id {episode_id!r}: expected area_<A>-L<n>-dev|test-NNNN, L<n> a map level, a "
                         "silent level L<n>[s<k>] (bim_silent), an updated plan L0u<t> (bim_updated) or a redesigned "
                         "level L<n>[AB] (mapladder_redesign)")
    return match.groups()


def area_of(episode_id: str) -> str:
    return parse_episode_id(episode_id)[0]


def drawing_level(level: str) -> str:
    """The map level whose drawing a level is: a silent level ``L0s<k>`` (M0 with a closure's stretch marked or drawn
    shut: ``mapladder_silent``, ``bim_silent``) is M0's, L0; a redesigned level ``L<n>A`` / ``L<n>B`` (L<n> redrawn by
    ``redesign_a/1`` or overlaid by ``redesign_b/1``, ``mapladder_redesign``) is L<n>'s; any other level its own. The
    claimed level the toolkit's map loader takes (L0 to L4)."""
    match = re.match(r"^(L\d)(?:s[1-9]\d{0,2}|[AB])$", str(level))
    return match.group(1) if match else level


# ----- derived files ------------------------------------------------------------------------------------------------
def node_table(topology_path: Path, warp_path: Path, frame=None) -> dict:
    """World positions of a parse's nodes through the level's frame (``frame``: ``truth.frame``, its drawing where it
    has one, where the pose is told, W1b; default its eval-side warp; evaluation side only). Each node keeps its own
    map fractions beside its world position (``fx``, ``fy``, as its text gives them; the clean round): what draws a
    node on the map takes them, and no mapping back from the world (at a point where a sketch draws several places as
    one, the world position is one of them and need not come back to the point)."""
    body = json.loads(Path(topology_path).read_text())
    world = truth.node_positions(body, frame if frame is not None else truth.load_warp(warp_path))
    nodes = {node["id"]: {"x": round(world[node["id"]][0], DECIMALS), "y": round(world[node["id"]][1], DECIMALS),
                          "kind": node.get("kind"), "fx": node["fx"], "fy": node["fy"]} for node in body["nodes"]}
    edges = [[edge["u"], edge["v"]] for edge in body["edges"]]
    unknown = {n for edge in edges for n in edge} - set(nodes)
    if unknown:
        raise ValueError(f"edges name unknown nodes: {sorted(unknown)}")
    return {"kind": NODES_KIND, "rule": NODES_RULE, "topology_sha256": file_sha256(topology_path),
            "warp": str(warp_path), "warp_sha256": file_sha256(warp_path), "edges": edges,
            "frame": "drawing" if getattr(frame, "type_name", None) == "drawing" else "warp", "nodes": nodes}


def table_frame(table: dict, area: str, level: str):
    """The frame a node table's places were made in (``node_table``), for what reads a table back onto its map (a
    run's figure, ``run_map``; an audit of a run's numbers, scripts/leak_number_rules.py): None for a table placed
    through the warp it names (``frame`` "warp", or none named: a table of before W1b); the level's frame
    (``truth.frame``) for one placed through its drawing. Refused (ValueError) where the level this machine holds is
    not the table's (its warp, by sha256) or has no drawing: its places would be read back through another mapping than
    the one that made them. On a sketch the sheet tells a place elsewhere than the warp does, so a table placed through
    the drawing and read back through the warp puts a node off its own drawn point (the clean round, the second
    reviewer's note 82)."""
    if table.get("frame") != "drawing":
        return None
    here = file_sha256(truth.level_files(area, level)["warp"])
    if here != table.get("warp_sha256"):
        raise ValueError(f"area {area} level {level}: the node table was placed through the level's drawing on the warp "
                         f"{str(table.get('warp_sha256'))[:12]}, and this machine's level has the warp {here[:12]}: its "
                         "places cannot be read back onto the map here")
    frame = truth.frame(area, level)
    if getattr(frame, "type_name", None) != "drawing":
        raise ValueError(f"area {area} level {level}: the node table was placed through the level's drawing, and this "
                         "machine's level has none")
    return frame


def _no_machine_path(doc: dict, role: str, config: Path) -> None:
    if "model_dir" in doc[role]:
        raise ValueError(f"{config}: {role}.model_dir is a machine path; name the model <hub repo id>@<revision> and "
                         "the runner finds it in the model cache (or give its files' sources)")


def model_folders(doc: dict, cache: Path, roles=MODEL_ROLES, config: Optional[Path] = None) -> Dict[str, Path]:
    """Each model's snapshot folder in the model cache (Hugging Face hub layout), from its ``<repo id>@<revision>``
    name (the roles given: those with a file to take from the hub)."""
    config = Path(config or SEMANTICS_CONFIG)
    out = {}
    for role in roles:
        model = doc[role]
        _no_machine_path(doc, role, config)
        match = MODEL_NAME_RE.match(str(model.get("name", "")))
        if not match:
            raise ValueError(f"{config}: {role}.name must be <hub repo id>@<40-hex revision>, not "
                             f"{model.get('name')!r}")
        repo_id, revision = match.groups()
        out[role] = Path(cache) / f"models--{repo_id.replace('/', '--')}" / "snapshots" / revision
    return out


@dataclass(frozen=True)
class ModelFile:
    """One file a model's manifest declares, and where the inputs take it from."""
    role: str               # the configuration's role key
    name: str               # its path in the model's folder
    sha256: str             # the manifest's
    source: str             # SHIPPED | FILE_STORE | HUB_SNAPSHOT
    path: Path              # the file at its source
    url: Optional[str] = None       # a file-store file's download (the configuration's ``sources``)


def shipped_folder(role: str, config: Optional[Path] = None) -> Path:
    """Where the repository ships a model's files that are not plain downloads: next to the configuration,
    ``<its folder>/<role key>/`` (data/assets/perception/detection/ for the committed configuration's detection model)."""
    return Path(config or SEMANTICS_CONFIG).parent / role


def store_path(store: Path, sha256: str, name: str) -> Path:
    """A file's place in the machine's content-addressed file store: ``<store>/sha256/<hex>/<file>``."""
    return Path(store) / "sha256" / sha256 / name


def _sources(doc: dict, role: str, manifest: dict, ships: set, config: Path) -> Dict[str, str]:
    """The role's ``sources`` ({manifest file: https URL}); anything else raises ValueError."""
    sources = doc[role].get("sources", {})
    if not isinstance(sources, dict) or any(not isinstance(url, str) for url in sources.values()):
        raise ValueError(f"{config}: {role}.sources must map model files to their https URLs")
    unknown = sorted(set(sources) - set(manifest))
    if unknown:
        raise ValueError(f"{config}: {role}.sources names {unknown}, which {role}.files_sha256 does not declare")
    plain = [name for name in sources if not name or "/" in name or name in (".", "..")]
    bad_digest = [name for name in sources if not SHA256_RE.match(str(manifest[name]))]
    if plain or bad_digest:
        raise ValueError(f"{config}: {role}.sources take plain file names with a sha256 in files_sha256: "
                         f"{sorted(plain + bad_digest)}")
    insecure = sorted(name for name, url in sources.items()
                      if urllib.parse.urlsplit(url).scheme != "https" or not urllib.parse.urlsplit(url).netloc)
    if insecure:
        raise ValueError(f"{config}: {role}.sources must be https URLs: {insecure}")
    both = sorted(ships & set(sources))
    if both:
        raise ValueError(f"{config}: {role} files both shipped (in {shipped_folder(role, config)}) and given "
                         f"sources: {both}")
    return dict(sources)


def toolkit_config(doc: dict, root: Path) -> dict:
    """The configuration as the toolkit takes it: each model's folder, ``root/models/<role key>/``, as its
    ``model_dir``, and no ``sources`` (the runner's alone: the toolkit takes exactly its own keys). A role that is not
    an object is left as it is, for the toolkit to refuse."""
    out = json.loads(json.dumps(doc))
    for role in MODEL_ROLES:
        if isinstance(out, dict) and isinstance(out.get(role), dict):
            out[role].pop("sources", None)
            out[role]["model_dir"] = str((root / MODELS / role).absolute())
    return out


def check_keys(doc, config: Path) -> None:
    """The toolkit's first check of a configuration (``SemanticConfig.check_keys``: exactly device, segmentation and
    detection, each role an object with exactly its keys), on its toolkit form: before anything reads a role, so a
    malformed configuration is refused in one line (ValueError naming the file)."""
    from mapnav_toolkit.semantics import SemanticConfig
    try:
        SemanticConfig.check_keys(toolkit_config(doc, Path(config).parent))
    except ValueError as exc:                       # ContractError
        raise ValueError(f"{config}: {exc}") from None


def read_config(config: Path) -> dict:
    """A semantics configuration file, JSON with the toolkit's keys (``check_keys``); else ValueError naming it."""
    try:
        doc = json.loads(Path(config).read_text())
    except ValueError as exc:                       # not JSON
        raise ValueError(f"{config} is not JSON: {exc}") from None
    check_keys(doc, config)
    return doc


def model_files(doc: dict, cache: Path, store: Path, config: Optional[Path] = None) -> Dict[str, List[ModelFile]]:
    """Every file each model's manifest declares, with its source, in this order: the file shipped under
    ``shipped_folder(role)``; else, for a file the role's ``sources`` names, the machine's file store
    (``store_path``); else the model's snapshot in the model cache (``model_folders``: only a role with such a file
    must be named ``<hub repo id>@<revision>``). Refused (ValueError): a configuration without the toolkit's keys
    (``check_keys``), a machine path in the configuration, a model named wrongly, a manifest that is not an object, a
    shipped file the manifest does not declare, and ``sources`` other than manifest files to https URLs or naming a
    shipped file."""
    config = Path(config or SEMANTICS_CONFIG)
    check_keys(doc, config)
    out = {}
    for role in MODEL_ROLES:
        _no_machine_path(doc, role, config)
        # without sources every file that is not shipped is the hub's: the hub name first, as for every model before
        snapshot = None if "sources" in doc[role] else model_folders(doc, cache, (role,), config)[role]
        manifest, shipped = doc[role].get("files_sha256"), shipped_folder(role, config)
        if not isinstance(manifest, dict) or not manifest:
            raise ValueError(f"{config}: {role}.files_sha256 must map every model file to its sha256")
        ships = {p.relative_to(shipped).as_posix() for p in shipped.rglob("*") if p.is_file()} if shipped.is_dir() \
            else set()
        undeclared = sorted(ships - set(manifest))
        if undeclared:
            raise ValueError(f"{shipped} ships {undeclared}, which {config.name} does not declare "
                             f"({role}.files_sha256)")
        sources = _sources(doc, role, manifest, ships, config)
        if snapshot is None and any(name not in ships and name not in sources for name in manifest):
            snapshot = model_folders(doc, cache, (role,), config)[role]
        out[role] = [ModelFile(role, name, digest, SHIPPED, shipped / name) if name in ships else
                     ModelFile(role, name, digest, FILE_STORE, store_path(store, digest, name), sources[name])
                     if name in sources else ModelFile(role, name, digest, HUB_SNAPSHOT, snapshot / name)
                     for name, digest in manifest.items()]
    return out


def repo_relative(path: Path) -> Path:
    """A path inside this repository relative to it, as the commands and the fixes show it; any other as it is."""
    return path.relative_to(REPO) if REPO in path.parents else path


def download_command(name: str, files: List[str], cache: Path) -> str:
    """The Hugging Face download of exactly these files of the model ``<repo id>@<revision>`` into the model cache."""
    repo_id, revision = MODEL_NAME_RE.match(name).groups()
    return " ".join(shlex.quote(a) for a in ["hf", "download", repo_id, *sorted(files), "--revision", revision,
                                              "--cache-dir", str(cache)])


def fetch_command(machine: Machine, config: Optional[Path] = None) -> str:
    """The command that fetches a configuration's file-store files (``models_cli``), with this machine's profile."""
    config = Path(config or SEMANTICS_CONFIG)
    words = ["./mapnav", "models", "--fetch"]
    if config != SEMANTICS_CONFIG:
        words += ["--semantics", str(repo_relative(config))]
    if machine.profile is not None:
        words += ["--machine", str(machine.profile)]
    return " ".join(shlex.quote(word) for word in words)


def missing_semantics(machine: Machine, config: Optional[Path] = None) -> List[dict]:
    """What the adapter's RGB semantics still lack on this machine, as INPUTS.json's ``missing_method_inputs`` rows:
    the configuration (``config``, by default the committed SEMANTICS_CONFIG) and every model file it declares at its
    source (``model_files``; a shipped file is one that is there): a file missing from the model cache (the fix: its
    download) or from the file store (the fix: the fetch command). A configuration that names a model wrongly raises
    ValueError; whether the files match it is checked when the inputs are built (``semantics_config``)."""
    config = Path(config or SEMANTICS_CONFIG)
    if not config.is_file():
        return [{"input": "semantics", "what": SEMANTICS_WHAT,
                 "fix": f"commit it as {repo_relative(config)} "
                        "(data/assets/README.md)"}]
    doc, cache = read_config(config), machine.model_cache_dir()
    files = model_files(doc, cache, machine.file_store_dir(), config)

    def absent(source):
        out = {role: sorted(f.name for f in rows if f.source == source and not f.path.is_file())
               for role, rows in files.items()}
        return {role: names for role, names in out.items() if names}
    rows, hub, store = [], absent(HUB_SNAPSHOT), absent(FILE_STORE)
    if hub:
        rows.append({"input": "semantics", "what": f"the perception model files {hub} in the model cache",
                     "fix": "download them (data/assets/README.md): " + "; ".join(
                         download_command(doc[role]["name"], names, cache) for role, names in hub.items())})
    if store:
        rows.append({"input": "semantics", "what": f"the perception model files {store} in the file store",
                     "fix": f"fetch them (data/assets/README.md): {fetch_command(machine, config)}"})
    return rows


def missing_input_line(row: dict) -> str:
    """A missing method input (a ``missing_method_inputs`` row) as one line of what a full run still needs."""
    return (f"method input {row['input']} is missing ({row['what']}): {row['fix']}, then rebuild the inputs "
            "(inputs --force)")


def assemble(files: Dict[str, List[ModelFile]], folder: Path) -> Dict[str, Dict[str, dict]]:
    """Each model's folder, ``folder/<role key>/``, with exactly its declared files: a file of a linked source as a
    link to the file's resolved path, any other as a copy. Each file's sha256 is checked against the manifest (a
    differing file raises ValueError). Returns INPUTS.json's ``models``: {role: {file: {source, path, sha256}}}, and
    a file-store file's ``url``."""
    out = {}
    for role, rows in files.items():
        for f in rows:
            target = folder / role / f.name
            target.parent.mkdir(parents=True, exist_ok=True)
            if f.source in LINKED_SOURCES:
                target.symlink_to(f.path.resolve())
            else:
                shutil.copyfile(f.path, target)
            digest = file_sha256(target)
            if digest != f.sha256:
                raise ValueError(f"{role} model file {f.name} ({f.source}, {f.path}) has sha256 {digest}, not the "
                                 f"{f.sha256} its configuration declares")
            out.setdefault(role, {})[f.name] = {"source": f.source, "path": str(f.path), "sha256": digest,
                                                **({"url": f.url} if f.url else {})}
    return out


def semantics_config(doc: dict, files: Dict[str, List[ModelFile]], root: Path) -> Tuple[dict, dict]:
    """The semantics configuration with each model's folder, ``root/models/<role key>/``, and without ``sources``
    (the runner's alone: the toolkit takes exactly its own keys): once the toolkit accepts the configuration (names,
    families, manifests), the folders are assembled from the declared files (``assemble``; a differing file stops the
    build) and the toolkit verifies them (exactly the declared files, each matching its sha256). Returns (the
    configuration, INPUTS.json's ``models``)."""
    from mapnav_toolkit.semantics import SemanticConfig
    out = toolkit_config(doc, root)
    config = SemanticConfig.from_mapping(out)          # before any file is placed
    models = assemble(files, root / MODELS)
    for asset in (config.segmentation, config.detection):
        asset.verify()
    return out, models


def episodes_index(rows: List[dict], topologies: Dict[str, dict], tables: Dict[str, dict]) -> dict:
    out = {"kind": "EVALUATION SIDE ONLY: the episodes per level (truth; never a method input)", "levels": {}}
    for row in rows:
        level, goal = row["map_level"], row["goal"]
        place = truth.goal_place(topologies[level], goal["name"], truth.goal_members(goal))
        node, d = truth.nearest_node(tables[level], row["start"]["x"], row["start"]["y"])
        out["levels"].setdefault(level, []).append({
            "episode_id": row["episode_id"], "request": row["public"]["request"], "goal": goal["name"],
            "goal_nodes": list(place["nodes"]), "ref_length_m": row.get("ref_length_m"),
            "route_class": (row.get("reference_route") or {}).get("route_class"),
            "requested_start_nearest_node": node, "requested_start_nearest_node_m": round(d, 3)})
    return out


# ----- build --------------------------------------------------------------------------------------------------------
def default_root(machine: Machine, area: str) -> Path:
    return machine.experiments / "inputs" / f"area_{area}"


def unparsed_words(area: str, levels: Sequence[str]) -> str:
    """The refusal of a level (or levels) whose map has no pinned parse, naming the parse to make."""
    what = f"the map of {levels[0]} is" if len(levels) == 1 else f"the maps of {list(levels)} are"
    return (f"area {area}: {what} not parsed yet (each method parses the raw map itself; the evaluation side places "
            f"the area's parse, and a run needs the parse of its own level): ./mapnav parse-map --map "
            f"{truth.level_files(area, levels[0])['map']}, then name its cache entry under parses in "
            f"{_manifest_shown(area)}")


def _manifest_shown(area: str) -> str:
    """The area's manifest as a message names it (its family's folder)."""
    from .area_families import family_of
    from . import bim_areas
    fam = family_of(area)
    return bim_areas.shown(bim_areas.manifest_path(area)) if fam is not None and fam.NAME == "bim" else \
        f"data/mapladder/area_{area}.json"


def goal_place_words(area: str, level: str, problems: Sequence[str]) -> str:
    """The refusal of a level whose parse does not hold every goal of its episodes as one place."""
    return (f"area {area}: level {level}'s parse does not hold every goal of its episodes as one place "
            f"({'; '.join(problems)}): its inputs are not built")


# Clean round W1b, finding F1: the build refuses a row whose goal place lies outside its zone (``goal_zone_problem``);
# False builds every row as before (a switch for a fixture that carries another area's parse under its name).
GOAL_ZONE_CHECK = True


def goal_zone_problem(row: dict, topology: dict, table: dict) -> Optional[str]:
    """Why a row is refused because its goal place lies outside its zone (clean round W1b, finding F1), or None: every
    node of the place its level's parse names as the goal (``truth.goal_place``), placed in the level's frame (its node
    table), lies within the episode's headline radius of the goal (the scorer's ``goal_distance``), or a reader that
    reads the map right and stops at the place fails. A wrong reading is remade or the row replaced, never the zone
    widened for it. The row's id and metres only: a parse's node ids may hold a place's words, so they are counted,
    never named. A room goal (measured by walking) and an area without zones are not checked."""
    from mapnav_eval.score import SuccessZonesError, goal_distance, success_zones
    goal = row["goal"]
    try:
        radius = float(success_zones(row.get("area"))["headline_m"])
        distance = goal_distance(row)
    except (SuccessZonesError, ValueError):
        return None
    place = truth.goal_place(topology, goal["name"], truth.goal_members(goal))
    far, unplaced = [], 0
    for n in place["nodes"]:
        p = table["nodes"].get(n)
        d = None if p is None else float(distance(p["x"], p["y"]))
        if d is None:
            unplaced += 1
        elif d > radius:
            far.append(d)
    if not far and not unplaced:
        return None
    where = ", ".join([f"{d:.1f} m" for d in sorted(far)] + ["not placed"] * unplaced)
    return (f"episode {row['episode_id']}: its goal place lies outside its {radius:g} m zone ({len(far) + unplaced} "
            f"of its {len(place['nodes'])} nodes: {where} from the goal, placed in the level's frame): its reading is "
            f"remade or the row replaced, never the zone widened for it (finding F1)")


def goal_place_problems(body: dict, goals: Sequence[dict]) -> List[str]:
    """Why some of ``goals`` (a level's) are not a place of the parse ``body`` (``truth.goal_place``; empty: none)."""
    out = []
    for name, members in sorted({(g["name"], truth.goal_members(g)) for g in goals}):
        try:
            truth.goal_place(body, name, members)
        except ValueError as exc:
            out.append(str(exc))
    return out


def build(area: str, machine: Machine, *, root: Optional[Path] = None, force: bool = False,
          split: Optional[str] = None, method_plugins: Sequence[dict] = (), semantics: Optional[Path] = None,
          level: Optional[str] = None, parse_needed: bool = True) -> dict:
    """Build the inputs of an area (of its own split, unless ``split`` names it); returns the INPUTS.json record. Any
    failed check stops the build. The levels built in full are those whose parse is pinned (every level of a
    non-MapLadder area), the others with their map alone; ``level``: the level a run asks for, refused when the run
    needs its parse (``parse_needed``; the runner's runs need none: ``episode.PARSE_NEEDED``) and it has none it can use.
    ``method_plugins``: the method plug-ins this process imported before the build ({module, file, sha256} each,
    ``episode.load_method_plugins``), recorded as INPUTS.json's ``method_plugins``. ``semantics``: the semantics
    configuration (default SEMANTICS_CONFIG), recorded with its sha256 as the source ``semantics``; another
    configuration is refused for the area's default folder (``default_root``), which every run without --inputs
    reads."""
    from mapnav_toolkit.maps import MapTopology

    root = Path(root or default_root(machine, area))
    config = Path(semantics) if semantics is not None else SEMANTICS_CONFIG
    if config.resolve() != SEMANTICS_CONFIG.resolve() and root.resolve() == default_root(machine, area).resolve():
        raise ValueError(f"--semantics {repo_relative(config)} is not the committed configuration "
                         f"({repo_relative(SEMANTICS_CONFIG)}): build it into a folder of its own with --root DIR "
                         "and give runs --inputs DIR (the area's default inputs are the committed configuration's: "
                         "every run without --inputs reads them)")
    if config.is_file():
        read_config(config)                         # refused before the folder is touched
    split = split or truth.area_split(area)
    if split == "test":                             # refused before the folder is touched
        from .areas import checkout_of
        inside = checkout_of(root)
        if inside is not None:
            raise ValueError(f"area {area} is a test area: its inputs hold its truth (eval_only/), so they are built "
                             f"outside every git checkout, not in {inside} (set the profile's experiments, or give "
                             "--root DIR; owner decision O30)")
    from .area_families import family_of
    family = family_of(area)
    rows = truth.episode_rows(area, split)          # an updated plan's level among them (bim_updated)
    all_rows = list(rows)                           # every level's, for the drawn reader's texts (W7)
    unparsed = ([L for L in sorted({r["map_level"] for r in rows}) if truth.level_files(area, L)["parse"] is None]
                if family is not None else [])      # an area family's levels whose parse is not pinned yet
    if level is not None and level in unparsed and parse_needed:    # refused before the folder is touched
        raise ValueError(unparsed_words(area, [level]))
    levels = sorted({r["map_level"] for r in rows} - set(unparsed))     # the levels whose parse is pinned
    maps_alone = family is not None and not family.PARSED_MAPS and level is not None and not parse_needed
    if not levels and not maps_alone:               # nothing a run can use: refused before the folder is touched
        raise ValueError(unparsed_words(area, unparsed))  # (a family whose maps are not parsed: the maps alone)
    refused = {}                                    # a level whose goals are not each one place of its parse
    for L in levels:
        body = json.loads(Path(truth.level_files(area, L)["parse"]).read_text())
        problems = goal_place_problems(body, [r["goal"] for r in rows if r["map_level"] == L])
        if problems:
            refused[L] = problems
    if level is not None and level in refused and parse_needed:     # refused before the folder is touched
        raise ValueError(goal_place_words(area, level, refused[level]))
    levels = [L for L in levels if L not in refused]
    if not levels and refused:
        raise ValueError("; ".join(goal_place_words(area, L, p) for L, p in refused.items()))
    if family is not None:                          # its parses as pinned (its other files: truth checks them)
        family.check_parses(area)
    if root.exists():
        if not force:
            raise FileExistsError(f"{root} exists (use --force to rebuild it)")
        shutil.rmtree(root)
    map_only = sorted({r["map_level"] for r in rows} & (set(unparsed) | set(refused)))     # their map alone
    rows = [r for r in rows if r["map_level"] in levels]               # the episodes of the levels built
    sources, outputs, checks = {}, {}, {}

    def source(key, path):
        sources[key] = {"path": str(path), "sha256": file_sha256(path)}
        return path

    def output(rel, data=None, copy_from=None):
        path = root / rel
        if copy_from is not None:
            path.parent.mkdir(parents=True, exist_ok=True)
            shutil.copyfile(copy_from, path)
        else:
            _write_json(path, data)
        outputs[rel] = file_sha256(path)
        return path

    def frame_sources(L, files):                    # what the level's frame reads beside its warp (R7)
        drawn = files.get("drawn_graph")
        if not drawn or not Path(drawn).is_file():
            return
        from .oracle_rows import drawing_extras
        extras = drawing_extras(files)
        gfile = truth.files(area)["gt_directory"] / "gt_graph.json"
        for key, path in (("drawn_graph", drawn), ("labels", files.get("labels")),
                          ("marks", extras.get("marks")), ("georef", extras.get("body")),
                          ("area", extras.get("landmarks")), ("gt_graph", gfile)):
            if path and Path(path).is_file():
                source(f"{L}.frame.{key}", Path(path))

    topologies, tables = {}, {}
    for level in levels:
        level_files = truth.level_files(area, level)
        map_path = source(f"{level}.map", level_files["map"])
        raw, record = source(f"{level}.parse", level_files["parse"]), source(f"{level}.parse_record",
                                                                           level_files["parse_record"])
        warp = source(f"{level}.warp", level_files["warp"])
        made_from = json.loads(record.read_text())
        if (made_from.get("map_image_sha256") or (made_from.get("key") or {}).get("map_image_sha256")) \
                != file_sha256(map_path):
            raise ValueError(f"{map_path} is not the image the {level} parse was made from (its parse record's "
                             f"map_image_sha256)")
        output(f"{level}/map.png", copy_from=map_path)
        topologies[level] = json.loads(raw.read_text())
        MapTopology.from_dict(topologies[level], level=drawing_level(level))     # the toolkit's map loader takes it
        frame_sources(level, level_files)
        tables[level] = node_table(raw, warp, frame=truth.frame(area, level))
        output(f"eval_only/{level}/topology_nodes_world.json", tables[level])
    for row in rows:                                                    # every goal is a place of its level
        truth.goal_place(topologies[row["map_level"]], row["goal"]["name"], truth.goal_members(row["goal"]))
    checks["goals_are_places"] = len(rows)
    refused_rows = {}                               # F1: a row whose goal place lies outside its zone
    for row in rows if GOAL_ZONE_CHECK else ():
        problem = goal_zone_problem(row, topologies[row["map_level"]], tables[row["map_level"]])
        if problem:
            refused_rows[row["episode_id"]] = problem
    checks["goal_places_in_zone"] = len(rows) - len(refused_rows) if GOAL_ZONE_CHECK else "not checked"
    output("eval_only/episodes_index.json",
           episodes_index([r for r in rows if r["episode_id"] not in refused_rows], topologies, tables))
    for L in map_only:                              # no usable parse: its map, for a run that needs none
        output(f"{L}/map.png", copy_from=source(f"{L}.map", truth.level_files(area, L)["map"]))
    # The drawn reader's texts (W7): their own node tables, placed through the level's frame as a model's reading is
    # (W1b). No F1 on them: F1 is the check of a model's reading, which can put a goal's place wrongly. A drawn text
    # is written from the drawing, and which of its rows run is the trip set's judgment (docs/CLEAN_ROUND_TRIP_SET.md:
    # rule 1 reads ALL the ground told inside the goal's mark; rule 3, the text's route end, puts a trip out on L0
    # and L1 and is a row property on the sketches). One place per node cannot say it: on a sketch one map point is
    # the told place of ground many metres apart (a hub drawn as a point; KNOWN_GAPS), and a second formula here
    # would refuse cells that the judgment keeps.
    drawn_levels, drawn_refused = [], {}
    for L in (sorted({r["map_level"] for r in all_rows}) if family is not None and drawn_pinned(area) else []):
        files = truth.level_files(area, L, reader="drawn")
        if files["parse"] is None:
            continue
        raw = source(f"drawn.{L}.parse", files["parse"])
        made_from = json.loads(source(f"drawn.{L}.parse_record", files["parse_record"]).read_text())
        if (made_from.get("key") or {}).get("map_image_sha256") != file_sha256(files["map"]):
            raise ValueError(f"{files['map']} is not the image the {L} drawn text was made from (its entry's key)")
        body = json.loads(raw.read_text())
        problems = goal_place_problems(body, [r["goal"] for r in all_rows if r["map_level"] == L])
        if problems:
            drawn_refused[L] = problems
            continue
        MapTopology.from_dict(body, level=drawing_level(L))         # the toolkit's map loader takes it
        if f"{L}/map.png" not in outputs:
            output(f"{L}/map.png", copy_from=source(f"{L}.map", files["map"]))
        frame_sources(L, files)                     # also where the level has no model's reading (a silent level)
        table = node_table(raw, source(f"{L}.warp", files["warp"]), frame=truth.frame(area, L))
        output(f"eval_only/drawn/{L}/topology_nodes_world.json", table)
        drawn_levels.append(L)
    for key, path in truth.files(area, split).items():
        if path.is_file():
            source(f"truth.{key}", path)

    missing, models = missing_semantics(machine, config), {}
    if config.is_file():                            # a source of the build even while its models are missing
        doc = json.loads(source("semantics", config).read_text())
        if not missing:
            files = model_files(doc, machine.model_cache_dir(), machine.file_store_dir(), config)
            for f in (f for rows in files.values() for f in rows if f.source == SHIPPED):
                source(f"semantics.{f.role}.{f.name}", f.path)
            built, models = semantics_config(doc, files, root)
            outputs.update({f"{MODELS}/{role}/{name}": row["sha256"] for role, rows in models.items()
                            for name, row in rows.items()})
            checks["model_files_sha256"] = sum(len(rows) for rows in models.values())
            output(SEMANTICS, built)

    record = {"builder": BUILDER, "area": area, "split": split, "levels": levels,
              "unparsed_levels": [L for L in unparsed if L not in levels], "refused_levels": refused,
              "map_only_levels": map_only, "refused_rows": refused_rows,
              "drawn_levels": drawn_levels, "drawn_refused_levels": drawn_refused,
              "repo": repo_identity(),
              "sources": sources, "outputs": outputs, "checks": checks, "models": models,
              "method_plugins": [dict(p) for p in method_plugins], "missing_method_inputs": missing}
    _write_json(root / RECORD, record)
    return record


def repo_identity(repo: Optional[Path] = None) -> dict:
    """A checkout's path, commit (None when git cannot tell) and count of changed tracked files; ``repo`` defaults to
    this repository (``paths.REPO``)."""
    import subprocess
    repo = REPO if repo is None else Path(repo)
    git = lambda *a: subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()  # noqa: E731
    return {"path": str(repo), "commit": git("rev-parse", "HEAD") or None,
            "dirty_files": len(git("status", "--porcelain", "--untracked-files=no").splitlines())}


def drawn_pinned(area: str) -> bool:
    """Whether a MapLadder area's manifest pins a drawn text of any level (W7, ``areas.DRAWN_KEY``)."""
    from .areas import DRAWN_KEY, is_mapladder, read_manifest
    return is_mapladder(area) and any((read_manifest(area, pinned=False).get(DRAWN_KEY) or {}).values())


# ----- read ---------------------------------------------------------------------------------------------------------
@dataclass(frozen=True)
class Inputs:
    root: Path
    record: dict

    @property
    def area(self) -> str:
        return self.record["area"]

    def level(self, level: str, *, parse_needed: bool = True, reader: str = "model") -> dict:
        """The level's map, its parse and its eval-side node table; a run that needs no parse (``parse_needed``
        False: ``episode.PARSE_NEEDED``) is given a level built with its map alone (``map_only_levels``), with
        ``parse`` and ``nodes_world`` None. ``reader`` (W7): whose parse, the model's reading or the drawn reader's
        text (``drawn_levels``, its node table under eval_only/drawn/); a name that is no reader is refused."""
        from mapnav_toolkit.map_parse import reader_step
        reader_step(reader)                                 # ValueError for a name that is no map reader
        if reader != "model":
            return self._drawn_level(level, parse_needed)
        map_only = self.record.get("map_only_levels") or []
        if not parse_needed and level not in self.record["levels"] and level in map_only:
            return {"map": self.root / level / "map.png", "parse": None, "nodes_world": None}
        if level not in self.record["levels"] and level in (self.record.get("refused_levels") or {}):
            raise ValueError(goal_place_words(self.area, level, self.record["refused_levels"][level]))
        if level not in self.record["levels"]:
            if level in (self.record.get("unparsed_levels") or []):          # built while its map had no parse
                if truth.level_files(self.area, level)["parse"] is None:
                    raise ValueError(unparsed_words(self.area, [level]))
                raise ValueError(f"area {self.area}: its inputs were built before level {level}'s parse was pinned: "
                                 f"build them again (./mapnav inputs --area {self.area} --force)")
            raise ValueError(f"area {self.area} has no level {level} inputs (levels: {self.record['levels']})")
        return {"map": self.root / level / "map.png", "parse": Path(self.record["sources"][f"{level}.parse"]["path"]),
                "nodes_world": self.root / "eval_only" / level / "topology_nodes_world.json"}

    def _drawn_level(self, level: str, parse_needed: bool) -> dict:
        """``level`` by the drawn reader (W7): its text and node table where the inputs hold them; else refused for a
        run that needs its parse, and its map alone for one that needs none (as a map-only level)."""
        if level in (self.record.get("drawn_levels") or []):
            return {"map": self.root / level / "map.png",
                    "parse": Path(self.record["sources"][f"drawn.{level}.parse"]["path"]),
                    "nodes_world": self.root / "eval_only" / "drawn" / level / "topology_nodes_world.json"}
        if level in (self.record.get("drawn_refused_levels") or {}):
            raise ValueError(goal_place_words(self.area, level, self.record["drawn_refused_levels"][level])
                             + " (its drawn text)")
        if parse_needed or not (self.root / level / "map.png").is_file() or drawn_pinned(self.area):
            # a run that needs none of it still needs the evaluation side's node table where the area pins the text:
            # inputs built before the text was pinned would drop it without a word
            raise ValueError(f"area {self.area}: its inputs hold no drawn text of level {level}: pin it (./mapnav "
                             f"area drawn-text {self.area} --write --pin), then build the inputs again (./mapnav "
                             f"inputs --area {self.area} --force)")
        return {"map": self.root / level / "map.png", "parse": None, "nodes_world": None}

    def row_problem(self, episode_id: str, reader: str = "model") -> Optional[str]:
        """Why a row is refused by the build (its goal place outside its zone, F1), or None. F1 is the check of a
        model's reading (``refused_rows``). A run with the drawn reader is never refused here, whatever the model's
        reading of its level says: its rows are judged by the trip set's judgment (the note in ``build``). A name that
        is no reader is refused."""
        from mapnav_toolkit.map_parse import reader_step
        reader_step(reader)                                 # ValueError for a name that is no map reader
        return (self.record.get("refused_rows") or {}).get(episode_id) if reader == "model" else None

    @property
    def missing_method_inputs(self) -> List[dict]:
        return list(self.record["missing_method_inputs"])

    def shared(self, name: str) -> Path:
        if name not in METHOD_SHARED or name not in self.record["outputs"]:
            raise ValueError(f"{name} was not built (missing: {[m['what'] for m in self.missing_method_inputs]})")
        return self.root / name

    def semantics_problems(self) -> List[str]:
        """The built semantics configuration as the toolkit reads it in this process, which has imported the run's
        method plug-ins: what the method would refuse at its start (a model family no imported module registers),
        one line; none when it reads. Nothing when it was not built (``missing_method_inputs`` says why)."""
        if SEMANTICS not in self.record["outputs"]:
            return []
        from mapnav_toolkit.semantics import SemanticConfig
        try:
            SemanticConfig.from_mapping(json.loads((self.root / SEMANTICS).read_text()))
        except ValueError as exc:                       # ContractError
            return [f"method input semantics: {exc}; a model family a method plug-in registers needs "
                    "--method-plugin MODULE"]
        return []

    def verify(self) -> None:
        """Every built file is still what the record says (a changed input is never used silently)."""
        changed = [rel for rel, digest in self.record["outputs"].items()
                   if not (self.root / rel).is_file() or file_sha256(self.root / rel) != digest]
        if changed:
            raise ValueError(f"inputs under {self.root} changed after they were built: {changed} (rebuild them)")
        stale = [k for k, s in self.record["sources"].items()
                 if not Path(s["path"]).is_file() or file_sha256(s["path"]) != s["sha256"]]
        if stale:
            raise ValueError(f"inputs under {self.root} are stale: these sources changed since the build: {stale} "
                             "(rebuild with --force)")


def load(area: str, machine: Machine, root: Optional[Path] = None) -> Inputs:
    root = Path(root or default_root(machine, area))
    path = root / RECORD
    if not path.is_file():
        raise FileNotFoundError(f"no inputs for area {area} at {root}: run `python -m mapnav_runner inputs --area "
                                f"{area}`")
    inputs = Inputs(root, json.loads(path.read_text()))
    if inputs.record.get("builder") != BUILDER:      # never read by another builder's rules
        where = "" if root == default_root(machine, area) else f" --root {shlex.quote(str(root))}"
        raise ValueError(f"{path} was built by {inputs.record.get('builder')}, not {BUILDER}: rebuild with --force "
                         f"(./mapnav inputs --area {area}{where} --force)")
    inputs.verify()
    return inputs
