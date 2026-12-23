"""Plug-ins by entry point: one mechanism for every extension kind.

An installed distribution adds to an extension kind by declaring entry points in the group ``map2world.<kind>``
(``KINDS``), e.g. in its pyproject.toml::

    [project.entry-points."map2world.bodies"]
    my_body = "my_package.bodies:MY_BODY"

``load(group)`` reads a group's entry points without importing them (an object loads only on ``Plugin.load()``), and
records for each one its distribution, version and hash (``Plugin.sha256``: the source tree of an editable or local
install, else the hashes its wheel's RECORD lists for the wheel's own files). Two entry points of one name in one
group are refused (``PluginError`` code ``plugin.duplicate``): a name means one thing. ``./mapnav plugins`` lists
every group, and every run records that list in its report.json (``plugin_groups``).

A registry takes its kind's plug-ins through a ``Group`` (``install``): on first use, each entry point's object (a
body's ``BodySpec``, a follower's ``FollowerSpec``, a scene source, a metric, a rung, ...) is loaded and handed to the
registry's own ``register``, which keeps its own checks; a plug-in that does not load, names itself other than its
entry point, or is refused by its registry refuses the registry's use (never skipped). Entry points are read from the
process's own path, so a simulator server finds those installed where it runs (the Isaac env for an Isaac server).
This module imports only the standard library and ``mapnav_eval.hashing``: the evaluation side's registries, the
Isaac side and the method side (a perception family) can all use it.
"""
from __future__ import annotations

import hashlib
import importlib.metadata as metadata
import json
import re
from dataclasses import dataclass, field
from functools import cached_property
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Optional, Sequence
from urllib.parse import unquote, urlparse

from .hashing import tree_sha256

GROUP_PREFIX = "map2world."
# The extension kinds (P6). Harnesses are read by the runner (mapnav_runner.designs, beside its checkout scan); scene
# sources, bodies, followers, perception model families, simulator backends, metrics, sensor kinds and the experiment
# axes' execution and world rungs by their registries (``Group``); tools, seats, rigs, areas and recorders are listed and
# recorded, and their registries take them as each one comes onto this mechanism.
KINDS = ("harnesses", "tools", "seats", "bodies", "rigs", "followers", "metrics", "areas", "recorders",
         "scene_sources", "perception", "sim_backends", "execution_rungs", "world_rungs", "sensor_kinds")
# The kinds no registry reads yet: ``./mapnav plugins`` lists their plug-ins as unused, and a run refuses one that is
# installed (``refuse_unused``), so it is never silently ignored.
LISTED_ONLY = ("tools", "seats", "rigs", "areas", "recorders")


class PluginError(ValueError):
    """A plug-in refused: ``code`` (``plugin.<what>``), the problem and the fix, in one line."""

    def __init__(self, code: str, problem: str, fix: str):
        self.code, self.problem, self.fix = code, problem, fix
        super().__init__(f"{code}: {problem}; fix: {fix}")


def group_of(kind: str) -> str:
    """``map2world.<kind>`` for a kind of ``KINDS``; an unknown kind is refused (``plugin.unknown_kind``)."""
    if kind not in KINDS:
        raise PluginError("plugin.unknown_kind", f"no extension kind {kind!r}", f"use one of {', '.join(KINDS)}")
    return GROUP_PREFIX + kind


def _normalized(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def local_folder(dist: metadata.Distribution) -> tuple[Optional[Path], bool]:
    """The project folder of a distribution installed from a local folder (PEP 610 ``direct_url.json``, ``file://``
    with ``dir_info``) and whether the install is editable; (None, False) for a wheel or index install."""
    try:
        text = dist.read_text("direct_url.json")
        info = json.loads(text) if text else None
    except (OSError, ValueError):
        info = None
    if not isinstance(info, dict) or "dir_info" not in info:
        return None, False
    url = urlparse(str(info.get("url", "")))
    if url.scheme != "file":
        return None, False
    return Path(unquote(url.path)), bool((info.get("dir_info") or {}).get("editable"))


# The dist-info files an installer writes about the install, not the wheel's code: who installed it, whether it was
# asked for by name, where it came from, and the file list itself.
_INSTALL_RECORDS = {"INSTALLER", "REQUESTED", "direct_url.json", "RECORD", "RECORD.jws", "RECORD.p7s"}


def _wheel_file(path: str) -> bool:
    """Whether a RECORD row is a file of the wheel's own (the same bytes wherever it is installed): not a file outside
    site-packages (``../../../bin/<script>``, whose first line names that environment's Python; a ``.data`` file),
    not compiled bytecode, not an installer's note about the install (``_INSTALL_RECORDS``)."""
    parts = Path(path).parts
    if not parts or Path(path).is_absolute() or ".." in parts or "__pycache__" in parts or path.endswith(".pyc"):
        return False
    return not (len(parts) == 2 and parts[0].endswith(".dist-info") and parts[1] in _INSTALL_RECORDS)


def distribution_sha256(dist: metadata.Distribution) -> str:
    """The hash of what a distribution installed: a local install's source tree (``<project>/src`` when there is
    one, else the project folder: ``mapnav_eval.hashing.tree_sha256``, so it covers local changes), else one sha256
    over the ``<path>\\t<hash>`` lines of its RECORD's rows of the wheel's own files (``_wheel_file``), so one wheel
    gets one hash in every environment it is installed in, whatever installed it."""
    folder, _ = local_folder(dist)
    if folder is not None and folder.is_dir():
        return tree_sha256(folder / "src" if (folder / "src").is_dir() else folder)
    rows = sorted(f"{f}\t{f.hash.mode}={f.hash.value}" for f in (dist.files or ())
                  if f.hash is not None and _wheel_file(str(f)))
    return hashlib.sha256("\n".join(rows).encode()).hexdigest()


@dataclass(frozen=True)
class Plugin:
    """One entry point of a ``map2world.<kind>`` group: its name, its object reference (``module[:attr]``) and the
    distribution that declares it. Nothing is imported until ``load``."""
    group: str
    name: str
    value: str
    distribution: str
    version: str
    location: Optional[str] = None              # the project folder of a local install (None: a wheel's files)
    editable: bool = False
    _dist: metadata.Distribution = field(default=None, repr=False, compare=False)

    @cached_property
    def sha256(self) -> str:
        """The distribution's hash (``distribution_sha256``), computed once, when first asked."""
        return distribution_sha256(self._dist)

    def load(self):
        """The entry point's object (imports its module)."""
        return metadata.EntryPoint(self.name, self.value, self.group).load()

    def as_dict(self) -> dict:
        return {"name": self.name, "value": self.value, "distribution": self.distribution, "version": self.version,
                "sha256": self.sha256, "location": self.location, "editable": self.editable}


def _recorded(dist: metadata.Distribution) -> bool:
    """Whether ``dist`` was installed (it has a RECORD or a ``direct_url.json``), not left by a build: an editable
    build leaves ``src/<name>.egg-info`` beside the code, which Python lists as a distribution whenever that ``src``
    is on the path, though nothing installed it."""
    return bool(dist.read_text("RECORD") or dist.read_text("direct_url.json"))


def _distributions(path: Optional[Sequence[str]] = None,
                   name: Optional[str] = None) -> Iterable[metadata.Distribution]:
    """Each installed distribution once (or only ``name``), the first on the path winning, as in
    ``importlib.metadata.entry_points``; build leftovers are not installed distributions (``_recorded``)."""
    seen = set()
    every = metadata.distributions(**({} if path is None else {"path": list(path)}),
                                   **({} if name is None else {"name": name}))
    for dist in every:
        key = _normalized(dist.metadata["Name"] or "")
        if key and key not in seen and _recorded(dist):
            seen.add(key)
            yield dist


def installed(name: str, path: Optional[Sequence[str]] = None) -> Optional[metadata.Distribution]:
    """The installed distribution ``name`` on ``sys.path`` (or ``path``), None when it is not installed (a build
    leftover is not)."""
    return next(iter(_distributions(path, name=name)), None)


def _scan(wanted: Sequence[str], path: Optional[Sequence[str]]) -> Dict[str, Dict[str, Plugin]]:
    """{group: {name: Plugin}} of the groups ``wanted``, in one pass over the distributions on the path; one name
    declared twice in a group is refused (``plugin.duplicate``, naming both distributions sorted by name, then by
    version as text, whatever order the path lists them in)."""
    found: Dict[str, Dict[str, Plugin]] = {group: {} for group in wanted}
    for dist in _distributions(path):
        for ep in dist.entry_points:
            if ep.group not in found:
                continue
            location, editable = local_folder(dist)
            plugin = Plugin(ep.group, ep.name, ep.value, dist.metadata["Name"], dist.version,
                            None if location is None else str(location), editable, dist)
            known = found[ep.group]
            if ep.name in known:          # named sorted by name, then version as text, not in the order found
                one, two = sorted((known[ep.name], plugin), key=lambda p: (p.distribution, p.version))
                raise PluginError("plugin.duplicate",
                                  f"{ep.group} {ep.name!r} is declared by {one.distribution} "
                                  f"{one.version} and by {two.distribution} {two.version}",
                                  "uninstall one of them, or rename its entry point")
            known[ep.name] = plugin
    return found


def load(group: str, *, path: Optional[Sequence[str]] = None) -> Dict[str, Plugin]:
    """{name: Plugin} of one group (``map2world.<kind>``, ``group_of``), read from the distributions on ``sys.path``
    (or on ``path``). Refused: a group outside ``map2world.`` (``plugin.bad_group``) and one name declared twice
    (``plugin.duplicate``, naming both distributions)."""
    if not group.startswith(GROUP_PREFIX) or group[len(GROUP_PREFIX):] not in KINDS:
        raise PluginError("plugin.bad_group", f"{group!r} is not a map2world plug-in group",
                          f"use map2world.<kind> with kind one of {', '.join(KINDS)}")
    return _scan((group,), path)[group]


def refuse_unused(found: Dict[str, Dict[str, Plugin]]) -> None:
    """Refuse (``plugin.unused_kind``) an installed entry point of a kind no registry reads yet (``LISTED_ONLY``),
    so a run never silently ignores a plug-in a newcomer installed; ``found`` is ``groups()``'s answer."""
    unused = [(group, plugin) for kind in LISTED_ONLY for group in (group_of(kind),)
              for plugin in (found.get(group) or {}).values()]
    if unused:
        named = ", ".join(f"{group} {p.name!r} ({p.distribution} {p.version})" for group, p in unused)
        raise PluginError("plugin.unused_kind", f"{named} is installed, and no registry reads that group yet "
                          f"(listed only: {', '.join(LISTED_ONLY)})",
                          "uninstall it, or add the kind's registry first (docs/KNOWN_GAPS.md)")


def import_modules(modules: Sequence[str]) -> list:
    """The development route beside entry points (``--plugin`` for the simulator server and the body probe,
    ``--method-plugin`` and navigate's ``--plugin`` for the method's side): import each module once, in order, so it
    registers through the same registries an entry point feeds, and return [{module, file, sha256}] (the module's file
    and its sha256) for the record. One importer for every such flag; refused (``PluginError``): a module of
    mapnav_eval itself (``plugin.framework_module``: so the eval client's dynamic import never loads an evaluator
    module), one that fails to import (``plugin.import_failed``) or has no file to hash (``plugin.no_file``)."""
    import importlib
    from .hashing import file_sha256
    out = []
    for name in dict.fromkeys(modules):
        if name.split(".")[0] == __name__.split(".")[0]:
            raise PluginError("plugin.framework_module", f"{name} is a module of the framework, not a plug-in",
                              "name the plug-in's own module")
        try:
            module = importlib.import_module(name)
        except Exception as exc:          # noqa: BLE001 - any failure of a plug-in refuses the command
            raise PluginError("plugin.import_failed", f"{name}: {type(exc).__name__}: {exc}",
                              "put the module on the path (PYTHONPATH), or install its distribution with a "
                              "map2world.<kind> entry point") from exc
        path = getattr(module, "__file__", None)
        if not path:
            raise PluginError("plugin.no_file", f"{name}: a plug-in is a module with a file (its sha256 is recorded)",
                              "make it a module file, not a namespace package")
        out.append({"module": name, "file": path, "sha256": file_sha256(path)})
    return out


def groups(*, kinds: Sequence[str] = KINDS, path: Optional[Sequence[str]] = None) -> Dict[str, Dict[str, Plugin]]:
    """{group: {name: Plugin}} of every kind (``KINDS``, or only ``kinds``), an empty group included, read in one
    pass."""
    return _scan([group_of(kind) for kind in kinds], path)


def describe(*, kinds: Sequence[str] = KINDS, path: Optional[Sequence[str]] = None) -> dict:
    """What ``./mapnav plugins`` prints: every group (or those of ``kinds``), each plug-in with its distribution,
    version and hash."""
    return {group: [p.as_dict() for _, p in sorted(found.items())]
            for group, found in groups(kinds=kinds, path=path).items()}


def fingerprint(described: Dict[str, Sequence[dict]], kinds: Sequence[str] = KINDS) -> Dict[str, list]:
    """{group: [[name, distribution, version, sha256], ...]} of the groups of ``kinds`` in a ``describe`` result (a
    report's or run.json's record) that hold a plug-in: what two processes compare to tell they run the same plug-ins
    (where each is installed is left out)."""
    wanted = {group_of(kind) for kind in kinds}
    return {group: sorted([p["name"], p["distribution"], p["version"], p["sha256"]] for p in found)
            for group, found in sorted((described or {}).items()) if group in wanted and found}


def _by_name(obj) -> Optional[str]:
    name = getattr(obj, "name", None)
    return name if isinstance(name, str) else None


def install(kind: str, register: Callable[[Any], Any], *, lookup: Callable[[str], Any],
            name_of: Callable[[Any], Optional[str]] = _by_name,
            path: Optional[Sequence[str]] = None) -> Dict[str, Plugin]:
    """Hand every entry point of ``map2world.<kind>`` to a registry: each one's object is loaded and given to
    ``register`` (the registry's own, with its own checks), unless ``lookup(name)`` already holds that very object
    (a module that registers itself when imported, as a ``--plugin`` module does). Returns {name: Plugin}. Refused,
    each naming the entry point and its distribution: one that does not load (``plugin.load``), an object whose own
    name (``name_of``) is not the entry point's (``plugin.name``) and one its registry refuses (``plugin.refused``)."""
    found = load(group_of(kind), path=path)
    for name, plugin in sorted(found.items()):
        where = f"{plugin.group} {name!r} ({plugin.distribution} {plugin.version}, {plugin.value})"
        try:
            obj = plugin.load()
        except Exception as exc:          # noqa: BLE001 - any failure of a plug-in refuses the registry
            raise PluginError("plugin.load", f"{where} does not load: {type(exc).__name__}: {exc}",
                              f"install what it needs, or uninstall {plugin.distribution}") from None
        own = name_of(obj)
        if own != name:
            raise PluginError("plugin.name", f"{where} names itself {own!r}",
                              f"declare the entry point as {own!r}, or give the object the name {name!r}")
        if lookup(name) is obj:
            continue
        try:
            register(obj)
        except Exception as exc:          # noqa: BLE001 - the registry's refusal, whatever its type
            raise PluginError("plugin.refused", f"{where} is refused by its registry: {exc}",
                              f"fix the plug-in, or uninstall {plugin.distribution}") from None
    return found


class Group:
    """One registry's plug-in group, installed once per process on first use (``ensure``): a registry calls
    ``ensure()`` in every accessor (never in ``register``, which ``install`` calls). A refusal leaves the group
    uninstalled, so every later use is refused again."""

    def __init__(self, kind: str, register: Callable[[Any], Any], *, lookup: Callable[[str], Any],
                 name_of: Callable[[Any], Optional[str]] = _by_name):
        group_of(kind)
        self.kind, self._register, self._lookup, self._name_of = kind, register, lookup, name_of
        self.installed: Optional[Dict[str, Plugin]] = None
        self._busy = False

    def ensure(self) -> Dict[str, Plugin]:
        """{name: Plugin} of this registry's group, installing it the first time (``install``). A registry used
        while its own plug-ins load (a plug-in's module asks the registry it is added to) sees what it has so far."""
        if self.installed is None and not self._busy:
            self._busy = True
            try:
                self.installed = install(self.kind, self._register, lookup=self._lookup, name_of=self._name_of)
            finally:
                self._busy = False
        return self.installed or {}
