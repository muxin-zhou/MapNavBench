"""A test module of the same folder, by file: ``sibling(__file__, "test_trip_offline")``.

One pytest process runs every suite (the root conftest.py), and several suites hold a test module of the same name
(each harness's ``test_trip_offline.py``), so a bare ``from test_trip_offline import run`` would get whichever folder
comes first on ``sys.path``. A test or a conformance hook that reuses a module of its own folder whose name another
suite also uses reaches it here instead: the module already loaded from that file (by pytest, or by an earlier call),
else that file loaded under a name of its own."""
from __future__ import annotations

import importlib.util
from pathlib import Path
import sys
from types import ModuleType


def sibling(file: str | Path, stem: str) -> ModuleType:
    """The module ``<stem>.py`` beside ``file``, loaded once per process."""
    path = Path(file).resolve().with_name(f"{stem}.py")
    for module in list(sys.modules.values()):
        origin = getattr(module, "__file__", None)
        if origin and Path(origin).resolve() == path:
            return module
    if not path.is_file():
        raise ImportError(f"no test module {stem!r} beside {file}")
    name = "mapnav_sibling." + ".".join(path.with_suffix("").parts[-4:]).replace("-", "_")
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    try:
        spec.loader.exec_module(module)
    except BaseException:
        sys.modules.pop(name, None)
        raise
    return module
