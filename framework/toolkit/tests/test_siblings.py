"""``mapnav_toolkit.testing.siblings.sibling``: a test module of the same folder by file, once per process, whatever
other folder on sys.path holds a module of that name."""
import importlib.util
import sys

import pytest

from mapnav_toolkit.testing.siblings import sibling


def test_the_module_beside_the_file_is_loaded_once_and_not_the_one_of_that_name_on_the_path(tmp_path, monkeypatch):
    mine, other = tmp_path / "mine", tmp_path / "other"
    for folder, value in ((mine, "mine"), (other, "other")):
        folder.mkdir()
        (folder / "test_shared.py").write_text(f"WHO = {value!r}\nLOADS = []\nLOADS.append(1)\n")
    monkeypatch.syspath_prepend(str(other))                 # a bare import would get the other folder's
    before = set(sys.modules)
    first = sibling(mine / "test_user.py", "test_shared")
    again = sibling(mine / "test_user.py", "test_shared")
    assert first.WHO == "mine" and again is first and first.LOADS == [1]
    for name in set(sys.modules) - before:            # the process as it was
        del sys.modules[name]


def test_a_module_already_loaded_from_that_file_is_the_one_returned(tmp_path, monkeypatch):
    """As pytest's importlib mode loads a test module: under a name of its own, which sibling finds by the file."""
    (tmp_path / "test_loaded.py").write_text("X = 1\n")
    spec = importlib.util.spec_from_file_location("suite.tests.test_loaded", tmp_path / "test_loaded.py")
    loaded = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(loaded)
    monkeypatch.setitem(sys.modules, "suite.tests.test_loaded", loaded)
    assert sibling(tmp_path / "test_user.py", "test_loaded") is loaded


def test_a_missing_module_is_refused_naming_it(tmp_path):
    with pytest.raises(ImportError, match="no test module 'test_absent' beside"):
        sibling(tmp_path / "test_user.py", "test_absent")
