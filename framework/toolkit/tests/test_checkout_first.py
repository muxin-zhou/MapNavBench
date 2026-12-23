"""The suites' first step (mapnav_toolkit.testing.checkout): this checkout's folders first, another copy refused."""
import os
import sys

import pytest

from mapnav_toolkit.testing.checkout import checkout_first


def package(folder, name):
    (folder / name).mkdir(parents=True)
    (folder / name / "__init__.py").write_text("")


def test_folders_go_first_in_order_and_on_pythonpath(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path) + [str(tmp_path / "b")])
    monkeypatch.setenv("PYTHONPATH", os.pathsep.join(["/elsewhere", str(tmp_path / "a")]))
    package(tmp_path / "a", "checkout_probe_a")
    package(tmp_path / "b", "checkout_probe_b")
    found = checkout_first(tmp_path, ["a", "b"], subprocesses=True)
    assert sys.path[:2] == [str(tmp_path / "a"), str(tmp_path / "b")] and sys.path.count(str(tmp_path / "b")) == 1
    assert os.environ["PYTHONPATH"].split(os.pathsep) == [str(tmp_path / "a"), str(tmp_path / "b"), "/elsewhere"]
    assert found == {"checkout_probe_a": tmp_path / "a", "checkout_probe_b": tmp_path / "b"}


def test_pythonpath_is_left_alone_without_subprocesses(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    monkeypatch.setenv("PYTHONPATH", "/elsewhere")
    package(tmp_path / "a", "checkout_probe_c")
    checkout_first(tmp_path, ["a"])
    assert os.environ["PYTHONPATH"] == "/elsewhere"


def test_a_package_from_another_copy_is_refused(tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))
    package(tmp_path / "mine", "checkout_probe_d")
    package(tmp_path / "other", "checkout_probe_d")
    monkeypatch.syspath_prepend(str(tmp_path / "other"))
    monkeypatch.delitem(sys.modules, "checkout_probe_d", raising=False)
    import checkout_probe_d  # noqa: F401 - the other copy is already imported
    try:
        with pytest.raises(ImportError, match="not from this checkout"):
            checkout_first(tmp_path, ["mine"])
    finally:
        del sys.modules["checkout_probe_d"]
