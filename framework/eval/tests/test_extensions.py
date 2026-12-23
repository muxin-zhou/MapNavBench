"""The plug-in helper (``mapnav_eval.extensions``): entry points read without importing, each with its
distribution, version and hash; duplicates and unknown groups refused with their codes; a registry takes its group's
objects through ``install`` / ``Group``, each refusal with its code and reason."""
import itertools
import sys

import pytest

from mapnav_eval import extensions
from mapnav_eval.extensions import PluginError
from mapnav_eval.testing import fake_distribution

H = "map2world.harnesses"


def test_a_group_lists_each_entry_point_with_its_distribution_version_and_location(tmp_path):
    project = tmp_path / "proj"
    (project / "src" / "toy").mkdir(parents=True)
    (project / "src" / "toy" / "__init__.py").write_text("X = 1\n")
    fake_distribution(tmp_path / "site", "toy-harness", "0.3", entry_points={H: {"toy": "toy"}}, project=project)
    found = extensions.load(H, path=[str(tmp_path / "site")])
    assert list(found) == ["toy"]
    p = found["toy"]
    assert (p.distribution, p.version, p.value, p.editable) == ("toy-harness", "0.3", "toy", True)
    assert p.location == str(project.resolve())
    assert len(p.sha256) == 64


def test_a_local_install_hashes_its_source_tree_so_a_local_change_changes_the_hash(tmp_path):
    project = tmp_path / "proj"
    (project / "src" / "toy").mkdir(parents=True)
    module = project / "src" / "toy" / "__init__.py"
    module.write_text("X = 1\n")
    fake_distribution(tmp_path / "site", "toy", entry_points={H: {"toy": "toy"}}, project=project)
    before = extensions.load(H, path=[str(tmp_path / "site")])["toy"].sha256
    module.write_text("X = 2\n")
    assert extensions.load(H, path=[str(tmp_path / "site")])["toy"].sha256 != before


def test_a_wheel_install_hashes_its_record(tmp_path):
    def sha(data):
        site = tmp_path / data.decode()
        fake_distribution(site, "toy", entry_points={H: {"toy": "toy"}}, files={"toy/__init__.py": data})
        return extensions.load(H, path=[str(site)])["toy"]
    a, b = sha(b"a"), sha(b"b")
    assert a.location is None and not a.editable
    assert a.sha256 != b.sha256


def _install(site, installer, requested, python):
    """One wheel (toy-followers 1.0) installed into ``site`` as an installer writes it: the wheel's files, plus
    INSTALLER, REQUESTED (only when asked for by name), a console script whose first line names that environment's
    Python, and compiled bytecode, each listed in RECORD with its hash."""
    import base64
    import hashlib
    info = fake_distribution(site, "toy-followers", entry_points={"map2world.followers": {"toy": "toy:F"}},
                             files={"toy/__init__.py": b"F = 1\n"})
    extra = {f"{info.name}/INSTALLER": installer.encode(), "../../../bin/toy": f"#!{python}\nrun()\n".encode(),
             "toy/__pycache__/__init__.cpython-313.pyc": python.encode()}
    if requested:
        extra[f"{info.name}/REQUESTED"] = b""
    rows = []
    for rel, data in extra.items():
        target = (site / rel).resolve()
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        digest = base64.urlsafe_b64encode(hashlib.sha256(data).digest()).rstrip(b"=").decode()
        rows.append(f"{rel},sha256={digest},{len(data)}")
    with (info / "RECORD").open("a") as record:
        record.write("\n".join(rows) + "\n")


def test_one_wheel_gets_one_hash_whatever_installed_it_and_wherever(tmp_path):
    """A wheel's hash covers its own files only: INSTALLER (pip or uv), REQUESTED (asked for by name or a
    dependency), console scripts (their first line is that venv's Python) and bytecode differ between two installs of
    one wheel, and the runner venv and the Isaac env then still record one sha256, so the start check (which compares
    ``fingerprint``) accepts them. The wheel's own code still moves the hash."""
    a, b = (tmp_path / env / "lib" / "python3" / "site-packages" for env in ("runner", "isaac"))
    _install(a, "pip", True, "/runner/.venv/bin/python")
    _install(b, "uv", False, "/isaac/env/bin/python")
    found = [extensions.load("map2world.followers", path=[str(site)])["toy"] for site in (a, b)]
    assert found[0].sha256 == found[1].sha256
    kinds = ("followers",)
    assert (extensions.fingerprint(extensions.describe(kinds=kinds, path=[str(a)]), kinds)
            == extensions.fingerprint(extensions.describe(kinds=kinds, path=[str(b)]), kinds)
            == {"map2world.followers": [["toy", "toy-followers", "1.0", found[0].sha256]]})
    changed = tmp_path / "changed" / "lib" / "site"
    fake_distribution(changed, "toy-followers", entry_points={"map2world.followers": {"toy": "toy:F"}},
                      files={"toy/__init__.py": b"F = 2\n"})
    assert extensions.load("map2world.followers", path=[str(changed)])["toy"].sha256 != found[0].sha256


def test_nothing_is_imported_until_load(tmp_path):
    site = tmp_path / "site"
    site.mkdir()
    (site / "toy_never_imported.py").write_text("raise RuntimeError('imported')\n")
    fake_distribution(site, "toy", entry_points={H: {"toy": "toy_never_imported"}})
    found = extensions.load(H, path=[str(site)])
    import sys
    assert "toy_never_imported" not in sys.modules
    sys.path.insert(0, str(site))
    try:
        with pytest.raises(RuntimeError, match="imported"):
            found["toy"].load()
    finally:
        sys.path.remove(str(site))


def test_one_name_declared_by_two_distributions_is_refused_naming_both(tmp_path):
    site = tmp_path / "site"
    fake_distribution(site, "first", "1.0", entry_points={H: {"toy": "a"}})
    fake_distribution(site, "second", "2.0", entry_points={H: {"toy": "b"}})
    with pytest.raises(PluginError) as exc:
        extensions.load(H, path=[str(site)])
    assert exc.value.code == "plugin.duplicate"
    assert "first 1.0" in str(exc.value) and "second 2.0" in str(exc.value)


def test_the_duplicate_refusal_names_the_two_distributions_in_one_order_whatever_order_they_are_found_in(tmp_path):
    """Two sites, each with one declaration of ``toy``: the path lists them in both orders, so discovery meets them in
    both orders (control: it does, the first on the path wins a ``describe``), and the refusal is one message, the
    two named sorted by distribution name and version."""
    fake_distribution(tmp_path / "a", "zeta-toy", "1.0", entry_points={H: {"toy": "z"}})
    fake_distribution(tmp_path / "b", "alpha-toy", "2.0", entry_points={H: {"toy": "a"}})
    orders = ([str(tmp_path / "a"), str(tmp_path / "b")], [str(tmp_path / "b"), str(tmp_path / "a")])
    met = [[d.metadata["Name"] for d in extensions._distributions(path)] for path in orders]
    assert met == [["zeta-toy", "alpha-toy"], ["alpha-toy", "zeta-toy"]]
    messages = set()
    for path in orders:
        with pytest.raises(PluginError) as exc:
            extensions.load(H, path=path)
        assert exc.value.code == "plugin.duplicate"
        messages.add(str(exc.value))
    [message] = messages
    assert f"{H} 'toy' is declared by alpha-toy 2.0 and by zeta-toy 1.0" in message


def test_the_same_distribution_twice_on_the_path_counts_once(tmp_path):
    for where in ("a", "b"):
        fake_distribution(tmp_path / where, "toy", entry_points={H: {"toy": "toy"}})
    found = extensions.load(H, path=[str(tmp_path / "a"), str(tmp_path / "b")])
    assert list(found) == ["toy"]


def test_other_groups_are_not_mixed_in(tmp_path):
    fake_distribution(tmp_path, "toy", entry_points={H: {"h": "h"}, "map2world.metrics": {"m": "m:M"},
                                                     "console_scripts": {"c": "c:main"}})
    assert list(extensions.load("map2world.metrics", path=[str(tmp_path)])) == ["m"]
    every = extensions.describe(path=[str(tmp_path)])
    assert set(every) == {f"map2world.{k}" for k in extensions.KINDS}
    assert [p["name"] for p in every[H]] == ["h"] and every["map2world.tools"] == []


@pytest.mark.parametrize("group, code", [("console_scripts", "plugin.bad_group"),
                                         ("map2world.widgets", "plugin.bad_group")])
def test_a_group_outside_the_kinds_is_refused(group, code):
    with pytest.raises(PluginError) as exc:
        extensions.load(group, path=[])
    assert exc.value.code == code and "map2world.<kind>" in str(exc.value)


def test_an_unknown_kind_is_refused():
    with pytest.raises(PluginError) as exc:
        extensions.group_of("widgets")
    assert exc.value.code == "plugin.unknown_kind" and "harnesses" in exc.value.fix


def test_a_build_leftover_beside_the_code_is_not_an_installed_plugin(tmp_path):
    """An editable build leaves ``src/<name>.egg-info`` (no RECORD, no direct_url.json); with that src on the path
    it must not shadow the installed record, nor count as a plug-in installed from a wheel."""
    leftover = tmp_path / "src" / "toy.egg-info"
    leftover.mkdir(parents=True)
    (leftover / "PKG-INFO").write_text("Metadata-Version: 2.1\nName: toy\nVersion: 1.0\n")
    (leftover / "entry_points.txt").write_text(f"[{H}]\ntoy = toy\n")
    project = tmp_path / "proj"
    (project / "src").mkdir(parents=True)
    fake_distribution(tmp_path / "site", "toy", entry_points={H: {"toy": "toy"}}, project=project)
    assert extensions.load(H, path=[str(tmp_path / "src")]) == {}
    found = extensions.load(H, path=[str(tmp_path / "src"), str(tmp_path / "site")])
    assert found["toy"].location == str(project.resolve())


# ---------------------------------------------------------------------------------- a registry takes its plug-ins
class _Toy:
    def __init__(self, name):
        self.name = name


def _registry():
    held = {}

    def register(obj):
        if obj.name in held:
            raise ValueError(f"{obj.name!r} is taken")
        if obj.name == "refused_toy":
            raise ValueError("a toy without a source")
        held[obj.name] = obj
    return held, register


_MODULES = itertools.count()


def _site(tmp_path, monkeypatch, objects, group="map2world.followers", dist="toy-followers"):
    """A distribution declaring ``objects`` {entry name: (attribute, the object's own name; None: no such attribute)}
    in ``group``, on sys.path."""
    site = tmp_path / dist
    site.mkdir()
    module = f"{dist.replace('-', '_')}_mod_{next(_MODULES)}"       # a fresh module per test (sys.modules keeps them)
    (site / f"{module}.py").write_text(
        "class Toy:\n    def __init__(self, name):\n        self.name = name\n"
        + "".join(f"{attr} = Toy({own!r})\n" for attr, own in objects.values() if own is not None))
    fake_distribution(site, dist, entry_points={group: {name: f"{module}:{attr}" for name, (attr, _) in objects.items()}})
    monkeypatch.syspath_prepend(str(site))
    return site


def test_install_hands_each_entry_points_object_to_the_registry(tmp_path, monkeypatch):
    _site(tmp_path, monkeypatch, {"a": ("A", "a"), "b": ("B", "b")})
    held, register = _registry()
    found = extensions.install("followers", register, lookup=held.get)
    assert sorted(found) == sorted(held) == ["a", "b"] and held["a"].name == "a"
    assert found["a"].distribution == "toy-followers"


@pytest.mark.parametrize("objects, code, words", [
    ({"a": ("MISSING", None)}, "plugin.load", "does not load: AttributeError"),
    ({"a": ("A", "other")}, "plugin.name", "names itself 'other'"),
    ({"refused_toy": ("A", "refused_toy")}, "plugin.refused", "refused by its registry: a toy without a source"),
])
def test_a_plugin_that_does_not_load_misnames_itself_or_is_refused_refuses_the_registry(
        tmp_path, monkeypatch, objects, code, words):
    _site(tmp_path, monkeypatch, objects)
    held, register = _registry()
    with pytest.raises(PluginError) as exc:
        extensions.install("followers", register, lookup=held.get)
    assert exc.value.code == code and words in str(exc.value) and "toy-followers" in str(exc.value)


def test_an_object_its_module_registered_already_is_not_registered_twice(tmp_path, monkeypatch):
    site = _site(tmp_path, monkeypatch, {"a": ("A", "a")})
    held, register = _registry()
    module = next(site.glob("toy_followers_mod_*.py")).stem
    __import__(module)
    register(sys.modules[module].A)                     # what a --plugin module does when it is imported
    assert list(extensions.install("followers", register, lookup=held.get)) == ["a"]
    held["a"] = _Toy("a")                              # another object of that name: the registry refuses it
    with pytest.raises(PluginError) as exc:
        extensions.install("followers", register, lookup=held.get)
    assert exc.value.code == "plugin.refused" and "'a' is taken" in str(exc.value)


def test_a_group_installs_once_and_a_refusal_is_given_again_on_every_use(tmp_path, monkeypatch):
    held, register = _registry()
    calls = []
    group = extensions.Group("followers", lambda obj: calls.append(obj.name) or register(obj), lookup=held.get)
    _site(tmp_path, monkeypatch, {"a": ("A", "a")})
    assert list(group.ensure()) == ["a"] and list(group.ensure()) == ["a"] and calls == ["a"]
    broken = extensions.Group("followers", register, lookup=held.get)
    _site(tmp_path, monkeypatch, {"b": ("NOPE", None)}, dist="toy-broken")
    for _ in range(2):
        with pytest.raises(PluginError, match="plugin.load"):
            broken.ensure()


def test_a_group_of_an_unknown_kind_is_refused_when_it_is_made():
    with pytest.raises(PluginError) as exc:
        extensions.Group("widgets", lambda obj: None, lookup=lambda name: None)
    assert exc.value.code == "plugin.unknown_kind"


def test_an_installed_plugin_of_a_kind_no_registry_reads_is_refused_not_ignored(tmp_path):
    """A ``map2world.tools`` entry point (a listed-only kind) refuses a run (``plugin.unused_kind``), naming it."""
    fake_distribution(tmp_path, "toy-tools", entry_points={"map2world.tools": {"toy_tool": "toy_tools:TOOL"}})
    found = extensions.groups(path=[str(tmp_path)])
    with pytest.raises(PluginError) as exc:
        extensions.refuse_unused(found)
    assert exc.value.code == "plugin.unused_kind" and "map2world.tools 'toy_tool' (toy-tools" in str(exc.value)
    extensions.refuse_unused(extensions.groups(path=[str(tmp_path / "empty")]))         # nothing installed: no refusal
