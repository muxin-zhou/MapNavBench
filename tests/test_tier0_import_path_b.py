"""After test_tier0_import_path_a.py (collected before this module, by name): its module fixture's folder is off
``sys.path`` again, as the root conftest.py puts the import path back after each module."""
import sys

SENTINEL = "/nonexistent/a-module-fixture-put-this-on-sys.path"     # test_tier0_import_path_a.py's


def test_a_module_fixture_s_folder_does_not_reach_a_later_module():
    assert SENTINEL not in sys.path
