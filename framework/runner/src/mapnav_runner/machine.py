"""This machine's profile: everything a run needs that is not in git, in one JSON file.

The profile is ``$MAPNAV_MACHINE``, else the default profile, ``mapnav/machine.json`` in the user's configuration
folder (``default_profile``: ``$XDG_CONFIG_HOME``, else ``~/.config``, so ``~/.config/mapnav/machine.json``); every key is
optional:

    {"isaac_python": "~/isaacsim/python.sh",
     "method_python": "~/envs/perception/bin/python",
     "area_manifests": {"C": "isaac/C/transplant_manifest.json"},
     "go2_usd": "isaac/go2/go2.usd",
     "decision_keys": {"typesafe": "~/.config/mapnav/provider_api.key",
                       "liquid": "~/.config/mapnav/provider_b_api.key"},
     "cli": {"claude": "~/.local/bin/claude", "codex": "~/.local/bin/codex"},
     "experiments": "experiments",
     "model_cache": "$HF_HOME/hub",
     "file_store": "files",
     "scene_store": "scenes",
     "navverse": {"data": "$NAVVERSE_HOME/navverse_data", "repo": "$NAVVERSE_HOME",
                  "python": "~/miniconda3/envs/navverse/bin/python",
                  "usd_python": "~/miniconda3/envs/navverse/bin/python"},
     "grscenes": {"data": "~/data/grscenes100", "usd_python": "~/envs/usd/bin/python"},
     "vcplus": {"overlays": "~/mapladder/overlays", "usd_python": "~/envs/usd/bin/python"},
     "isaac_envs": {"data": "~/data/isaac_envs", "usd_python": "~/envs/usd/bin/python"},
     "sim_site": "sites/login1.json",
     "area_store": "areas", "sealed_area_store": "sealed_areas",
     "mapladder_archives": {"2.5.0": "~/mapladder/full_2.5.0", "2.6.0": "~/mapladder/full_2.6.0"},
     "isaac_image_sha256": "<the sha256 of the Isaac image, configs/images/>",
     "conditions": "~/bim-usd/ROOT"}

A path in the profile (owner decision O57) is written from a home (``~/...``, ``~user/...``), from an environment
variable (``$VAR/...`` or ``${VAR}/...``; one unset or empty is refused, naming its key) or relative to the profile's
own folder (the folder of the file itself: a profile reached through a symbolic link reads from the folder of the
file it links to), so a profile needs no absolute path; an absolute one is read as written. A profile kept beside the
folders it names (above: ``experiments``, ``files``, ``scenes``, the two area stores) moves with them. The path of the
profile itself, ``--machine`` or ``$MAPNAV_MACHINE``, is read from the current folder, as any path on a command line.

``isaac_python`` runs the simulator server; ``method_python`` runs the method (default: ``default_method_python``, the
checkout's method environment ``<repo>/.venv-method/bin/python`` that ``scripts/setup.sh`` builds with the lock's
third-party packages and no package of this workspace, else the runner's own Python; a profile that names one keeps it,
such as the perception models' environment, which must not hold this workspace's packages either: a profile that names
the shared ``<repo>/.venv/bin/python``, as profiles copied from the example before 10 Nov 2026 did, has every comparison
run refused ``METHOD_PATH_LEAK`` until the key is removed). Before a full run starts its method, the runner asks that interpreter
what of the framework it can import (``spawn.method_interpreter``): a comparison run that finds any is refused
(``METHOD_PATH_LEAK``), a diagnostic one warned;
``area_manifests`` names an area's Isaac stage explicitly (default: the scene its area family links, prepared in the
scene store: a MapLadder manifest's ``scene``, ``./mapnav scenes prepare <scene>``, or a BIM area's ``bim:<A>``,
``./mapnav area prepare <A>``; else the scene store's prepared ``carla:area_<A>``,
``./mapnav scenes prepare carla:area_<A>``);
``decision_keys`` names the key file of each decision-model provider (``mapnav_toolkit.decisions.PROVIDERS``): a full
run reads the keys of the providers its decision roles use, and only those, and gives each to the method in its
provider's environment variable, never saved or printed; the older single ``jev_key_file`` is refused (its file is
the TypeSafe provider's).
``gpu_lock`` defaults to the harness's lock file (``/tmp/mapnav_gpu.lock``; on a GPU several users share, a path
every one of them can write, such as a group-writable ``/var/lock/mapnav/gpu.lock``: another user's file in sticky
/tmp is refused ``GPU_LOCK_NOT_WRITABLE``), and ``gpu_slots`` (default 1) is how many simulator servers may
share the GPU at once (``gpu.Semaphore``: slot 0 is ``gpu_lock`` itself); ``model_cache`` is where the perception models are (the Hugging Face
hub layout; default: ``$HF_HUB_CACHE``, else ``$HF_HOME/hub``, else ``~/.cache/huggingface/hub``); ``file_store`` is
where the perception model files that are not on the Hugging Face Hub are, by content
(``<file_store>/sha256/<hex>/<file>``, filled by ``./mapnav models --fetch``; default ``~/.cache/mapnav/files``).
``scene_store`` is where ``./mapnav scenes`` keeps scene data (default: the harness's, ``~/.cache/mapnav/scenes``);
``navverse`` names NavVerse's release (``data``), its checkout (``repo``), its env (``python``) and a Python with pxr
(``usd_python``, default: ``python``), for the NavVerse scenes; ``grscenes`` names GRScenes-100's release as it
unpacks (``data``, the folder holding ``home_scenes`` and ``commercial_scenes``) and a Python with pxr (``usd_python``)
that makes and checks a GRScenes scene's stage; ``vcplus`` names MapLadder's ground overlays of its areas of
NavVerse's VC+ cities (``overlays``, the folder holding ``area_<CITY>_<n>/``) and a Python with pxr
(``usd_python``) that makes and checks such an area's stage, whose city comes from NavVerse's release
(``navverse.data``); ``isaac_envs`` names a folder of NVIDIA's asset server's layout that holds the Isaac Sim
environments' pinned files (``data``, which ``./mapnav scenes fetch isaac_envs`` fills) and a Python with pxr
(``usd_python``) that makes and checks such a scene's stage. The token of the private Hugging Face datasets (the
scene bundle, the MapLadder maps and truth) comes from the ``HF_TOKEN`` environment variable only: never from
this file, never printed.
``sim_site`` names a remote site (an object, or the path of a site file; the schema: ``mapnav_eval.remote.site``):
``./mapnav run`` then starts its simulator server there, through the harness's remote shim, and takes no GPU lock of
this machine (the site holds its own); ``isaac_python`` is then not needed for a run, while the area's manifest and
``go2_usd`` still are (the site's copies are checked against them, or a site's own manifest recorded). A local site is
this machine: its ``gpu_lock`` must be this profile's lock. The trial, the body probe, the follower test, the scene
tools and the harnesses' own capture tools still run on this machine.
``area_store`` and ``sealed_area_store`` hold the MapLadder areas prepared on this machine (``areas``, owner decision
O30): a development area's maps, truth and episodes in the first, a test area's wholly in the second, sealed (read
only); both lie outside every git checkout, and neither has a default.
``mapladder_archives`` names, by MapLadder version, the folder of each full MapLadder archive on this machine (the
folder holding its ``DATASET_VERSION`` and ``index.json``): a new area's pins come from the archive of its version
(``./mapnav area prepare <A> --pin``; ``--dataset ARCHIVE`` names another, and copies a pinned area's truth from it in
place of the Hub), while a pinned area's maps and truth come from their private Hub datasets with the token from
``HF_TOKEN`` (owner decisions O48, O51); no default.
``isaac_image_sha256`` is the digest of the Isaac Sim image this machine's simulator server runs in (built from
``configs/images/``): when set, every Isaac run on this machine records it and it enters the row identity
(``mapnav_eval.score.row_identity``), so runs on two images never share a row; unset (a hand-built Isaac install) it is
null. It is the image's, not the run's: a CPU kinematic run records null, and a run on the ``sim_site`` records the
site's own ``isaac_image_sha256`` (``episode.Sim.image_sha256``). It is declared, not measured: the profile states
which image its ``isaac_python`` runs in.
``sandbox`` names the method's sandbox level (``mapnav_runner.sandbox``, fw-5): {"level": "L0"} (the default: no
root needed) or {"level": "L1", "ro": [...], "rw": [...]} (bubblewrap; ``ro``/``rw``: the extra folders and files the
method's process may read or write, e.g. a CLI, its login folder, MIP's interpreter). A run records its level.
``cli_pins`` pins each CLI backend's client by its native binary's sha256 and its version
(``{"claude": {"sha256": "...", "version": "2.1.306"}}``, ``mapnav_agent.seats.pins``): a comparison run whose CLI differs
is refused (SEAT_PIN_DRIFT); a backend with no pin is recorded, never refused.
``conditions`` names the ROOT of the BIM-USD corpus's light and weather conditions (release v0.2.2,
``ladder_release/v02p2``): the folder that holds ``CONDITIONS.json`` and ``r3/``, every path of the catalogue relative
to it (a v0.2.1 install root with v0.2.2 overlaid, or the downloaded release folder itself; ``mapnav_eval.sim.
weather``): the weather axis's rungs (``experiment_axes.weather_rung``) and a run's ``--weather`` read it; without it
every weather rung but ``default`` is unavailable here. A comparison run takes its weather only from a catalogue the
repository pins (``data/bim/conditions.json``). No default.
``python -m mapnav_runner machine`` prints what is set, what exists and what each run mode still needs: a full run
the key files of every harness's default decision providers, or, with ``--harness H``, only what H's contract needs
(the CLIs of its frontier roles, the key files of its decision roles: none for a harness without one); for each
MapLadder area also what preparing it still needs (``areas.prepare_problems``: the token, its store, and a new
area's archive).
"""
from __future__ import annotations

import json
import os
import re
import shutil
import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence

from mapnav_toolkit.decisions import PROVIDERS

from .exits import refuse
from .sandbox import SandboxProfile, probe as sandbox_probe
from .paths import DEFAULT_EXPERIMENTS, REPO

DEFAULT_PROFILE = Path("~/.config/mapnav/machine.json")
CONFIG_HOME_ENV = "XDG_CONFIG_HOME"  # the user's configuration folder (the XDG base directory rule; ~/.config unset)
KEYS = ("isaac_python", "method_python", "area_manifests", "go2_usd", "decision_keys", "cli", "experiments",
        "gpu_lock", "model_cache", "file_store", "scene_store", "navverse", "grscenes", "vcplus", "isaac_envs",
        "sim_site", "area_store", "sealed_area_store", "mapladder_archives", "gpu_slots", "isaac_image_sha256",
        "sandbox", "cli_pins", "conditions")
NAVVERSE_KEYS = ("data", "repo", "python", "usd_python")
GRSCENES_KEYS = ("data", "usd_python")
VCPLUS_KEYS = ("overlays", "usd_python")
ISAAC_ENVS_KEYS = ("data", "usd_python")
HF_TOKEN_ENV = "HF_TOKEN"            # owner decision 2026-10-19: the HF token only from this variable, never a file
DEFAULT_FILE_STORE = Path("~/.cache/mapnav/files")
METHOD_VENV = REPO / ".venv-method"  # the method environment scripts/setup.sh builds: no workspace package in it
VARIABLE = re.compile(r"\$(?:\{(\w+)\}|(\w+))")   # $VAR or ${VAR} in a profile path (O57)


def _path(value, base: Optional[Path] = None, *, key: str = "") -> Optional[Path]:
    """A path of the profile (owner decision O57): each ``$VAR`` or ``${VAR}`` replaced by the variable's value (one
    unset or empty is refused: ValueError naming ``key``), then ``~`` and ``~user`` expanded, then a relative path read
    from ``base``, the profile's own folder (None: from the current folder, as a path given on a command line)."""
    if value in (None, ""):
        return None

    def variable(match) -> str:
        name = match.group(1) or match.group(2)
        if not os.environ.get(name):
            raise ValueError(f"{key or value}: ${name} is not set")
        return os.environ[name]
    path = Path(os.path.expanduser(VARIABLE.sub(variable, str(value))))
    return path if base is None or path.is_absolute() else base / path


def default_profile() -> Path:
    """The default profile, read when neither a command's ``--machine`` nor ``MAPNAV_MACHINE`` names one:
    ``mapnav/machine.json`` in ``$XDG_CONFIG_HOME`` when it is an absolute path, else ``DEFAULT_PROFILE``. The one
    place the default is found: the suites point ``XDG_CONFIG_HOME`` at an empty folder of their own, so no test, nor
    any command a test starts, reads this machine's profile."""
    home = os.environ.get(CONFIG_HOME_ENV)
    if home and os.path.isabs(home):
        return Path(home) / "mapnav" / "machine.json"
    return _path(DEFAULT_PROFILE)


def default_method_python(venv: Path = METHOD_VENV) -> str:
    """The method's interpreter when the profile names none: the checkout's method environment (``METHOD_VENV``,
    ``scripts/setup.sh``) when its Python is there, else the runner's own (``sys.executable``), which holds every
    package of the workspace (the run's probe then finds them: ``spawn.method_interpreter``)."""
    python = Path(venv) / "bin" / "python"
    return str(python) if os.access(python, os.X_OK) else sys.executable


@dataclass
class Machine:
    profile: Optional[Path] = None
    isaac_python: Optional[Path] = None
    method_python: str = field(default_factory=default_method_python)
    method_python_named: bool = False          # the profile names method_python (``method_python_source``)
    area_manifests: Dict[str, Path] = field(default_factory=dict)
    go2_usd: Optional[Path] = None
    decision_keys: Dict[str, Path] = field(default_factory=dict)     # provider -> its key file
    cli: Dict[str, Path] = field(default_factory=dict)
    experiments: Path = DEFAULT_EXPERIMENTS
    gpu_lock: Optional[Path] = None
    gpu_slots: int = 1                         # simulator servers that may share the GPU (gpu.Semaphore)
    model_cache: Optional[Path] = None
    file_store: Optional[Path] = None
    scene_store: Optional[Path] = None
    navverse: Dict[str, Path] = field(default_factory=dict)
    grscenes: Dict[str, Path] = field(default_factory=dict)  # GRScenes-100's release and a Python with pxr
    vcplus: Dict[str, Path] = field(default_factory=dict)    # MapLadder's VC+ overlays and a Python with pxr
    isaac_envs: Dict[str, Path] = field(default_factory=dict)  # the Isaac Sim environments' data and a Python with pxr
    sim_site: Optional[object] = None          # a remote site: an object or the path of a site file (as given)
    area_store: Optional[Path] = None          # the MapLadder development areas prepared here (``areas``)
    sealed_area_store: Optional[Path] = None   # the MapLadder test areas, sealed (``areas``)
    mapladder_archives: Dict[str, Path] = field(default_factory=dict)  # MapLadder version -> its full archive's folder
    isaac_image_sha256: Optional[str] = None   # the digest of the Isaac image this machine runs (configs/images/)
    sandbox: SandboxProfile = field(default_factory=SandboxProfile)    # the method's sandbox level (``sandbox``)
    cli_pins: Dict[str, dict] = field(default_factory=dict)  # backend -> {sha256, version} its CLI is pinned to (fw-4)
    conditions: Optional[Path] = None          # the folder of the corpus's CONDITIONS.json (sim.weather; no default)

    def site(self):
        """The remote site the profile names, validated (``mapnav_eval.remote.site.load``): SiteError, in one
        line, for a site file that is missing or a site the schema refuses."""
        from mapnav_eval.remote.site import load as load_site
        if self.sim_site is None:
            raise ValueError(f"the machine profile ({self.profile or default_profile()}) names no sim_site")
        if isinstance(self.sim_site, dict):
            return load_site(self.sim_site, where=f"sim_site of {self.profile or default_profile()}")
        return load_site(self.sim_site)

    def site_problems(self) -> List[str]:
        """What this machine lacks to run the simulator on its ``sim_site``: the site itself (its schema), the
        executables its transport needs here, and the mirrors a launch needs by the launch's own rules
        (``mapnav_eval.remote.plan.layout_problems``: this checkout's harness under a verify mirror, the
        repository and the Go2 asset under a mirror); a local site holds this machine's GPU lock, the profile's. The
        site is never contacted here; the run's own files and inputs under no mirror are copied at each launch."""
        from mapnav_eval.remote.plan import layout_problems
        from mapnav_eval.remote.site import SiteError
        from mapnav_eval.sim.launch import EVAL_SRC
        try:
            site = self.site()
        except SiteError as exc:
            return [f"sim_site: {exc}"]
        out = site.problems()
        launch = {"PYTHONPATH": EVAL_SRC, "MAPNAV_REPO": str(REPO)}
        if self.go2_usd is not None:
            launch["MAPNAV_GO2_USD"] = str(self.go2_usd)
        out += [f"sim_site {site.name}: {p}" for p in layout_problems(site, launch)]
        if site.transport == "local" and os.path.realpath(site.gpu_lock) != os.path.realpath(self.lock_path()):
            out.append(f"sim_site {site.name}: a local site is this machine, so its host holds this machine's GPU lock; "
                       f"its gpu_lock {site.gpu_lock} is not the profile's ({self.lock_path()})")
        return out

    def scene_store_dir(self) -> Path:
        """Where scene data lives: the profile's ``scene_store``, else the harness's default store."""
        if self.scene_store is not None:
            return self.scene_store
        from mapnav_eval.scenes import DEFAULT_STORE
        return DEFAULT_STORE.expanduser()

    def hf_token(self) -> Optional[str]:
        """The token of the private Hugging Face datasets (the scene bundle, the MapLadder maps and truth), read
        from ``HF_TOKEN`` when asked (never stored here)."""
        return os.environ.get(HF_TOKEN_ENV) or None

    def model_cache_dir(self) -> Path:
        """Where the perception models are: the profile's ``model_cache``, else the Hugging Face hub cache."""
        if self.model_cache is not None:
            return self.model_cache
        hub = os.environ.get("HF_HUB_CACHE") or (os.environ.get("HF_HOME")
                                                 and os.path.join(os.environ["HF_HOME"], "hub"))
        return Path(hub) if hub else Path("~/.cache/huggingface/hub").expanduser()

    def file_store_dir(self) -> Path:
        """Where the perception model files that are not on the Hugging Face Hub are: the profile's ``file_store``,
        else ``DEFAULT_FILE_STORE``."""
        return self.file_store if self.file_store is not None else DEFAULT_FILE_STORE.expanduser()

    def lock_path(self) -> Path:
        if self.gpu_lock is not None:
            return self.gpu_lock
        from .gpu import default_lock
        return default_lock()

    def executable(self, backend: Optional[str]) -> str:
        """The CLI of a model backend ("" = the one on PATH)."""
        path = self.cli.get(backend or "")
        return str(path) if path else ""

    def area_manifest(self, area: str) -> Optional[Path]:
        """An area's Isaac stage (the server's ``--area-manifest``): the profile's ``area_manifests.<A>`` when it is
        set, else the scene its area family links (``area_families``: a MapLadder manifest's ``scene``, O90; a BIM
        area's ``bim:<A>``) as the scene store prepared it, else the scene store's prepared ``carla:area_<A>``; None
        when none is there (``area_stage`` says why)."""
        return self.area_stage(area)[0]

    def area_stage(self, area: str):
        """(the area's Isaac stage, None), or (None, why this machine has none), as ``area_manifest`` resolves it. A
        building floor (the BIM family) runs on its pinned stage only: its stage manifest, the profile's
        ``area_manifests.<A>`` or the prepared one, must open its pinned stage root as installed, by sha256
        (``mapnav_eval.scenes.bim.pinned_stage_problem``), and be the prepared manifest of its scene in the scene
        store, the same real file (``prepared_manifest_problem``); else it has none here and the reason says so. At
        load the server checks the loaded stage's identity against the pin (``sim.world.loaded_stage_problem``)."""
        from .area_families import family_of
        fam = family_of(area)
        if fam is not None and fam.NAME == "bim":
            stage, why = self._area_stage(area, fam)
            if stage is None:
                return stage, why
            from mapnav_eval.scenes.bim import pinned_stage_problem, prepared_manifest_problem
            from .scenes_cli import scene_env
            env = scene_env(self)
            bad = pinned_stage_problem(area, stage, env.repo) or prepared_manifest_problem(area, stage, env)
            if bad:
                where = f"area_manifests.{area}" if area in self.area_manifests else "its prepared manifest"
                return None, f"{where}: {bad}"
            return stage, None
        return self._area_stage(area, fam)

    def _area_stage(self, area: str, fam):
        if area in self.area_manifests:
            return self.area_manifests[area], None
        from mapnav_eval.scenes import SceneError, manifest
        from .scenes_cli import scene_env
        linked = fam.scene(area) if fam is not None else None
        name = linked or f"carla:area_{area}"
        try:
            return Path(manifest(name, scene_env(self))), None
        except SceneError as exc:
            if linked and fam.NAME == "bim":         # the BIM area's prepare installs its W0 stage (P26)
                return None, f"prepare it (./mapnav area prepare {area})"
            if linked:
                return None, f"its scene {name} is not ready here ({exc})"
            if fam is not None:
                return None, "its manifest names no scene"
            return None, f"prepare it (./mapnav scenes prepare {name})"

    def problems(self, mode: str, area: Optional[str] = None, backends=(), isaac: bool = True,
                 providers: Sequence[str] = (), remote: bool = False) -> List[str]:
        """What a run of ``mode`` ("placement": free, or "full": with models) on ``area`` still needs on this machine;
        ``area`` None: an Isaac job on a generated stage (the body probe, the follower test), with no area manifest.
        A full run needs the CLI of every frontier-model backend in ``backends`` and the key file of every
        provider in ``providers``. ``remote``: the simulator runs on the profile's ``sim_site``, which
        needs what ``site_problems`` checks instead of ``isaac_python``."""
        out = []
        if isaac:
            out += self.site_problems() if remote else self._missing([("isaac_python", self.isaac_python)])
            stage, why = (None, None) if area is None else self.area_stage(area)
            if area is not None and stage is None and "a building floor runs on its pinned stage only" in (why or ""):
                out.append(f"area {area} has no Isaac stage: {why}")
            elif area is not None and stage is None:
                out.append(f"area {area} has no Isaac stage: {why}; or name one as area_manifests.{area} in the "
                           f"machine profile ({self.profile or default_profile()})")
            elif stage is not None and not stage.exists():
                out.append(f"area_manifests.{area}: {stage} does not exist")
            if area is not None:                     # a BIM stage whose obstacles do not collide (fw-26)
                from mapnav_eval.scenes.bim import area_refusal, run_refusal
                from .area_families import family_of
                from .scenes_cli import scene_env
                repo, fam = scene_env(self).repo, family_of(area)
                why = area_refusal(area, repo) if fam is not None and fam.NAME == "bim" else None
                why = why or (run_refusal(stage, repo) if stage is not None and stage.exists() else None)
                if why:
                    out.append(why)
            out += self._missing([("go2_usd", self.go2_usd)])
        if mode == "full":
            out += self._missing([(f"decision_keys.{name}", self.decision_keys.get(name)) for name in providers])
            for backend in backends:
                exe = self.executable(backend) or shutil.which(backend)
                if not exe or not Path(exe).exists():
                    out.append(f"the {backend} CLI is neither in the profile's cli nor on PATH")
        return out

    def method_input_problems(self) -> List[str]:
        """What the method inputs of a full run still need on this machine, one line each: the adapter's RGB
        semantics, committed, and its perception models in the model cache (the inputs' own check,
        ``inputs.missing_semantics``)."""
        from .inputs import missing_input_line, missing_semantics     # inputs imports this module
        try:
            return [missing_input_line(row) for row in missing_semantics(self)]
        except ValueError as exc:                     # a configuration the inputs' build refuses
            return [f"method input semantics: {exc}"]

    def _missing(self, need) -> List[str]:
        out = []
        for name, path in need:
            if path is None:
                out.append(f"{name} is not set in the machine profile ({self.profile or default_profile()})")
            elif not path.exists():
                out.append(f"{name}: {path} does not exist")
        return out

    def prepare_problems(self, area: str) -> List[str]:
        """What ``./mapnav area prepare`` of an area of a family still needs on this machine (its family's
        ``prepare_problems``: a MapLadder area's HF token, archive and store, ``areas.prepare_problems``; a BIM area's
        HF token, zstd and store, ``bim_areas.prepare_problems``), one line each."""
        from .area_families import family_of
        fam = family_of(area)
        if fam is None:
            return []
        try:
            return fam.prepare_problems(area, self)
        except ValueError as exc:                     # a manifest the area tools refuse
            return [str(exc)]

    def describe(self, providers: Sequence[str] = (), backends: Sequence[str] = ()) -> dict:
        """What is set, what exists, and what a placement and a full run on each area still need (a full run: the key
        files of ``providers`` and the CLIs of ``backends``: by default every harness's decision providers and no
        CLI, with ``./mapnav machine --harness H`` H's own, ``designs.full_run_needs``), and a MapLadder area's
        prepare too."""
        from .area_families import family_of

        def show(p):
            return None if p is None else {"path": str(p), "exists": Path(p).exists()}
        method_inputs = self.method_input_problems()
        remote = self.sim_site is not None
        return {"profile": str(self.profile) if self.profile else None,
                "isaac_python": show(self.isaac_python),
                "method_python": {**show(self.method_python), "source": self.method_python_source()},
                "area_manifests": {k: show(v) for k, v in self.area_manifests.items()},
                "go2_usd": show(self.go2_usd),
                "decision_keys": {k: {**show(v), "variable": PROVIDERS[k].key_env}
                                  for k, v in self.decision_keys.items()},
                "cli": {k: show(v) for k, v in self.cli.items()},
                "experiments": str(self.experiments), "gpu_lock": str(self.lock_path()),
                "model_cache": show(self.model_cache_dir()), "file_store": show(self.file_store_dir()),
                "scene_store": {**show(self.scene_store_dir()), "default": self.scene_store is None},
                "navverse": {k: show(v) for k, v in self.navverse.items()},
                "grscenes": {k: show(v) for k, v in self.grscenes.items()},
                "vcplus": {k: show(v) for k, v in self.vcplus.items()},
                "isaac_envs": {k: show(v) for k, v in self.isaac_envs.items()},
                "area_store": show(self.area_store), "sealed_area_store": show(self.sealed_area_store),
                "mapladder_archives": {k: show(v) for k, v in self.mapladder_archives.items()},
                "hf_token": {"variable": HF_TOKEN_ENV, "set": self.hf_token() is not None},
                "sim_site": self.describe_site(),
                "sandbox": {"level": self.sandbox.level, "ro": [str(p) for p in self.sandbox.ro],
                            "rw": [str(p) for p in self.sandbox.rw], "l1": sandbox_probe()},
                # per area of this repository: its stage, and what a placement and a full run still need (a full
                # run its method inputs too; the CLIs of ``backends``, and every harness's when a run names its models);
                # a MapLadder area's prepare too
                "areas": {a: {"stage": show(self.area_manifest(a)),
                              "still_needs": {**({"prepare": self.prepare_problems(a)} if family_of(a) else {}),
                                              "placement": self.problems("placement", a, remote=remote),
                                              "full": self.problems("full", a, backends, providers=providers,
                                                                    remote=remote) + method_inputs}}
                          for a in areas()}}

    def method_python_source(self) -> str:
        """Where the method's interpreter comes from, in words, the profile asked first: the profile's
        ``method_python`` (``method_python_named``; when it is the runner's own Python, the fix is to remove it, since
        scripts/setup.sh changes nothing there), else the checkout's method environment (``METHOD_VENV``) or, without
        one, the runner's own Python (shared with the runner: every workspace package is importable in it)."""
        if self.method_python_named:
            if os.path.abspath(self.method_python) == os.path.abspath(sys.executable):
                return ("the machine profile's method_python (the runner's own Python: remove it to use "
                        ".venv-method)")
            return "the machine profile's method_python"
        if self.method_python == default_method_python() and self.method_python != sys.executable:
            return "the method environment (.venv-method, scripts/setup.sh)"
        if self.method_python == sys.executable:
            return "the runner's own Python (shared: run scripts/setup.sh to build .venv-method)"
        return "the machine profile's method_python"

    def describe_site(self) -> Optional[dict]:
        """The remote site a run uses (None: the simulator runs here): where the profile names it, what it is, and
        what this machine still lacks for it."""
        if self.sim_site is None:
            return None
        from mapnav_eval.remote.site import SiteError
        out = {"source": "inline" if isinstance(self.sim_site, dict) else str(self.sim_site)}
        try:
            site = self.site()
            out.update(name=site.name, transport=site.transport, python=site.python, gpu_lock=site.gpu_lock,
                       mirror=[{"local": m.local, "remote": m.remote, "mode": m.mode} for m in site.mirror])
        except SiteError:
            pass
        out["still_needs"] = self.site_problems()
        return out


def areas() -> List[str]:
    """The areas of this repository: those with episodes under ``data/truth/area_<A>/``, then every area family's
    (``area_families.ids``: the MapLadder areas, a manifest each under ``data/mapladder/``, then the BIM areas under
    ``data/bim/``)."""
    from .area_families import ids
    return sorted(p.parent.name[len("area_"):] for p in (REPO / "data" / "truth").glob("area_*/episodes")) + ids()


def load_or_refuse(path=None) -> Machine:
    """``load`` for a command-line tool (a harness's evaluation tool): a named profile that is missing, unreadable or
    malformed stops the tool with one line, ``refused: ...``, and EXIT_REFUSED, never a traceback (rule 9)."""
    try:
        return load(path)
    except (OSError, ValueError) as exc:          # a named profile that is missing, unreadable or malformed
        refuse(exc)


def load(path=None) -> Machine:
    """The profile at ``path``, ``$MAPNAV_MACHINE`` or the default profile (``default_profile``; absent: an empty
    profile)."""
    explicit = path or os.environ.get("MAPNAV_MACHINE")
    profile = _path(explicit) if explicit else default_profile()
    if profile is None or not profile.exists():
        if explicit:
            raise FileNotFoundError(f"machine profile {profile} does not exist")
        return Machine()
    try:
        data = json.loads(profile.read_text())
    except ValueError as exc:
        raise ValueError(f"{profile}: not JSON ({exc})") from None
    folder = Path(os.path.realpath(profile)).parent        # a relative path reads from here (O57)

    def path(value, key: str) -> Optional[Path]:
        return _path(value, folder, key=f"{profile}: {key}")
    if "jev_key_file" in data:                    # no silent alias: the key files are per provider now
        raise ValueError(f"{profile}: jev_key_file is no longer read; name the key file of each decision-model "
                         f"provider under decision_keys, e.g. \"decision_keys\": {{\"typesafe\": <the file>}} "
                         f"(providers: {list(PROVIDERS)})")
    unknown = set(data) - set(KEYS)
    if unknown:
        hint = (f"; the HF token comes from the {HF_TOKEN_ENV} environment variable only"
                if any("token" in str(k).lower() for k in unknown) else "")
        raise ValueError(f"{profile}: unknown keys {sorted(unknown)} (known: {list(KEYS)}){hint}")
    decision_keys = data.get("decision_keys") or {}
    if not isinstance(decision_keys, dict) or set(decision_keys) - set(PROVIDERS):
        raise ValueError(f"{profile}: decision_keys must be an object of key files by provider "
                         f"(providers: {list(PROVIDERS)})")
    navverse = data.get("navverse") or {}
    if not isinstance(navverse, dict):
        raise ValueError(f"{profile}: navverse must be an object with keys {list(NAVVERSE_KEYS)}")
    unknown = set(navverse) - set(NAVVERSE_KEYS)
    if unknown:
        raise ValueError(f"{profile}: unknown navverse keys {sorted(unknown)} (known: {list(NAVVERSE_KEYS)})")
    grscenes = data.get("grscenes") or {}
    if not isinstance(grscenes, dict):
        raise ValueError(f"{profile}: grscenes must be an object with keys {list(GRSCENES_KEYS)}")
    unknown = set(grscenes) - set(GRSCENES_KEYS)
    if unknown:
        raise ValueError(f"{profile}: unknown grscenes keys {sorted(unknown)} (known: {list(GRSCENES_KEYS)})")
    vcplus = data.get("vcplus") or {}
    if not isinstance(vcplus, dict):
        raise ValueError(f"{profile}: vcplus must be an object with keys {list(VCPLUS_KEYS)}")
    unknown = set(vcplus) - set(VCPLUS_KEYS)
    if unknown:
        raise ValueError(f"{profile}: unknown vcplus keys {sorted(unknown)} (known: {list(VCPLUS_KEYS)})")
    isaac_envs = data.get("isaac_envs") or {}
    if not isinstance(isaac_envs, dict):
        raise ValueError(f"{profile}: isaac_envs must be an object with keys {list(ISAAC_ENVS_KEYS)}")
    unknown = set(isaac_envs) - set(ISAAC_ENVS_KEYS)
    if unknown:
        raise ValueError(f"{profile}: unknown isaac_envs keys {sorted(unknown)} (known: {list(ISAAC_ENVS_KEYS)})")
    site = data.get("sim_site")
    if site is not None and not (isinstance(site, dict) or (isinstance(site, str) and site)):
        raise ValueError(f"{profile}: sim_site must be a site object or the path of a site file "
                         "(the schema: mapnav_eval.remote.site)")
    archives = data.get("mapladder_archives") or {}
    if not isinstance(archives, dict) or not all(isinstance(v, str) and v for v in archives.values()):
        raise ValueError(f"{profile}: mapladder_archives must be an object of full MapLadder archive folders by "
                         'version, e.g. {"2.5.0": <the folder holding its DATASET_VERSION and index.json>}')
    from .gpu import check_slots
    from mapnav_agent.seats.pins import check_pin_table
    try:
        gpu_slots = check_slots(data.get("gpu_slots", 1))
        sandbox = SandboxProfile.of(data.get("sandbox"), path)
        cli_pins = check_pin_table(data.get("cli_pins") or {})
    except ValueError as exc:
        raise ValueError(f"{profile}: {exc}") from None
    image = data.get("isaac_image_sha256")
    if image is not None:
        image = str(image).removeprefix("sha256:")
        if not re.fullmatch(r"[0-9a-f]{64}", image):
            raise ValueError(f"{profile}: isaac_image_sha256 must be the image's sha256 digest (64 hex digits, "
                             "optionally after sha256:), as `docker inspect --format '{{.Id}}'` or "
                             "`sha256sum isaac51.sif` prints it")
    return Machine(profile=profile, isaac_python=path(data.get("isaac_python"), "isaac_python"),
                   method_python=str(path(data.get("method_python"), "method_python") or default_method_python()),
                   method_python_named=path(data.get("method_python"), "method_python") is not None,
                   area_manifests={k: path(v, f"area_manifests.{k}")
                                   for k, v in (data.get("area_manifests") or {}).items()},
                   go2_usd=path(data.get("go2_usd"), "go2_usd"),
                   decision_keys={k: path(v, f"decision_keys.{k}") for k, v in decision_keys.items()
                                  if v not in (None, "")},
                   cli={k: path(v, f"cli.{k}") for k, v in (data.get("cli") or {}).items()},
                   experiments=path(data.get("experiments"), "experiments") or DEFAULT_EXPERIMENTS,
                   gpu_lock=path(data.get("gpu_lock"), "gpu_lock"), gpu_slots=gpu_slots,
                   model_cache=path(data.get("model_cache"), "model_cache"),
                   file_store=path(data.get("file_store"), "file_store"),
                   scene_store=path(data.get("scene_store"), "scene_store"),
                   navverse={k: path(v, f"navverse.{k}") for k, v in navverse.items() if v not in (None, "")},
                   grscenes={k: path(v, f"grscenes.{k}") for k, v in grscenes.items() if v not in (None, "")},
                   vcplus={k: path(v, f"vcplus.{k}") for k, v in vcplus.items() if v not in (None, "")},
                   isaac_envs={k: path(v, f"isaac_envs.{k}") for k, v in isaac_envs.items() if v not in (None, "")},
                   sim_site=site if isinstance(site, dict) or site is None else path(site, "sim_site"),
                   area_store=path(data.get("area_store"), "area_store"),
                   sealed_area_store=path(data.get("sealed_area_store"), "sealed_area_store"),
                   mapladder_archives={k: path(v, f"mapladder_archives.{k}") for k, v in archives.items()},
                   isaac_image_sha256=image, sandbox=sandbox,
                   cli_pins=cli_pins, conditions=path(data.get("conditions"), "conditions"))
