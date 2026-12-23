"""Package names this repository retired, refused at import.

No package of this repository carries a retired name any more, but an environment may still provide an older copy
under it (an editable install of another checkout, say), and a plain import would load that copy silently.
``install()`` puts ``RetiredNames`` first on ``sys.meta_path``: importing a retired name, or any module under it,
raises ImportError naming where its code went. Every suite's bootstrap (``testing.checkout.checkout_first``), the
runner's (``mapnav_runner.paths.use_repository``) and every harness's command (``mapnav_agent.command.main``) install
it; the root suite's ``tests/test_retired_names.py`` refuses a retired name in any import or ``-m`` module.
"""
from __future__ import annotations

import sys

RETIRED = {"mapnav_harness": "the evaluation package is mapnav_eval"}    # retired name: where its code went


def refusal(name: str) -> str:
    """The message for importing ``name`` (a retired name or a module under one)."""
    top = name.split(".")[0]
    return f"{top} is retired: {RETIRED[top]}"


def is_retired(name: str) -> bool:
    return name.split(".")[0] in RETIRED


class RetiredNames:
    """The meta-path finder that refuses every retired name and every module under it (ImportError)."""

    def find_spec(self, fullname, path=None, target=None):
        if is_retired(fullname):
            raise ImportError(refusal(fullname), name=fullname)
        return None

    def invalidate_caches(self):
        return None


def install() -> None:
    """Put a ``RetiredNames`` finder first on ``sys.meta_path`` (once per process). A module of a retired name that
    this process has already imported is refused: ImportError."""
    loaded = sorted(n for n in sys.modules if is_retired(n))
    if loaded:
        raise ImportError(f"{refusal(loaded[0])} (already imported: {', '.join(loaded)})", name=loaded[0])
    finders = [f for f in sys.meta_path if type(f).__name__ == "RetiredNames"]
    if not finders:
        sys.meta_path.insert(0, RetiredNames())
    elif sys.meta_path[0] is not finders[0]:
        sys.meta_path.remove(finders[0])
        sys.meta_path.insert(0, finders[0])
