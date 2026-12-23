"""With test_tier0_import_path_b.py: a module-scoped fixture that puts a folder on ``sys.path`` (as mip_nav's trip
puts MIP's) leaves it there for no later module of the one-process run (the root conftest.py). Pytest collects a
folder's modules by name, so this one runs first."""
import sys

import pytest

SENTINEL = "/nonexistent/a-module-fixture-put-this-on-sys.path"


@pytest.fixture(scope="module")
def a_module_fixture_that_changes_the_import_path():
    sys.path.insert(0, SENTINEL)
    return SENTINEL


def test_a_module_fixture_puts_a_folder_on_the_import_path(a_module_fixture_that_changes_the_import_path):
    assert sys.path[0] == SENTINEL
