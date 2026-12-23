"""Package data through ``importlib.resources`` (``paths.resource``), the folder a child process's PYTHONPATH names
(``paths.SRC``), one package's provenance as version plus tree hash (``provenance.package_identity``) and the
optional Isaac image digest of the row identity."""
import zipfile

import pytest

import mapnav_eval
from mapnav_eval import paths, provenance
from mapnav_eval.score import IDENTITY_KEYS, ROW_IDENTITY_KEYS, new_record, run_identity, validate
from mapnav_eval.score.record import SCHEMA_PATH
from mapnav_eval.sim.rig import RIGS_DIR


def test_shipped_files_are_found_inside_the_package():
    pkg = paths.SRC / "mapnav_eval"
    assert SCHEMA_PATH == pkg / "score" / "episode_record.schema.json" and SCHEMA_PATH.is_file()
    assert RIGS_DIR == pkg / "sim" / "rigs" and RIGS_DIR.is_dir()
    assert paths.SRC == paths.Path(mapnav_eval.__file__).resolve().parent.parent


def test_a_resource_inside_an_archive_is_refused(tmp_path, monkeypatch):
    archive = tmp_path / "zipped.zip"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("zipped_pkg/__init__.py", "")
        z.writestr("zipped_pkg/data.json", "{}")
    monkeypatch.syspath_prepend(str(archive))
    with pytest.raises(RuntimeError, match="^resource.not_a_file: zipped_pkg/data.json is inside an archive.*fix: "):
        paths.resource("zipped_pkg", "data.json")


def test_a_package_is_identified_by_its_folder_version_and_tree_hash():
    got = provenance.package_identity("mapnav_eval")
    assert got["folder"] == str(paths.SRC / "mapnav_eval") and got["version"] == mapnav_eval.__version__
    assert got["tree_sha256"] == provenance.tree_sha256(paths.SRC / "mapnav_eval", skip=provenance.DATA_DIRS)
    none = provenance.package_identity("no_such_package_anywhere")
    assert none["folder"] is None and none["tree_sha256"] is None


def test_a_package_s_tree_hash_leaves_its_parse_cache_out(tmp_path, monkeypatch):
    """A new map parse under ``map_parses/`` (the toolkit's cache, ``hashing.DATA_DIRS``) is data, not code: the
    package's tree hash stays; a code change moves it."""
    pkg = tmp_path / "cached_pkg"
    pkg.mkdir()
    (pkg / "__init__.py").write_text("")
    monkeypatch.syspath_prepend(str(tmp_path))
    before = provenance.package_identity("cached_pkg")["tree_sha256"]
    (pkg / "map_parses").mkdir()
    (pkg / "map_parses" / "new_area.json").write_text("{}")
    assert provenance.package_identity("cached_pkg")["tree_sha256"] == before
    (pkg / "code.py").write_text("x = 1\n")
    assert provenance.package_identity("cached_pkg")["tree_sha256"] != before


def test_the_isaac_image_digest_is_an_optional_identity_key_written_only_when_set():
    assert "isaac_image_sha256" not in ROW_IDENTITY_KEYS and IDENTITY_KEYS[-4:] == ("isaac_image_sha256", "map_reader",
                                                                                     "door_policy", "planned_parse")
    # P24, P28 and round 3 (the planned reading) after it, each appended, so older records keep their key order
    assert run_identity({"isaac_image_sha256": "ab" * 32})["isaac_image_sha256"] == "ab" * 32
    assert "isaac_image_sha256" not in run_identity({"isaac_image_sha256": None})     # unset: the old bytes
    block = {"row_identity": {"config_sha256": "c" * 64, "isaac_image_sha256": "ab" * 32}}
    assert run_identity(block)["isaac_image_sha256"] == "ab" * 32
    plain = new_record(method="m", episode_id="e", area="C", body="point", run_id="r")
    pinned = new_record(method="m", episode_id="e", area="C", body="point", run_id="r",
                        identity={"isaac_image_sha256": "ab" * 32})
    assert list(plain["identity"]) == list(ROW_IDENTITY_KEYS) and validate(plain) == []
    assert pinned["identity"]["isaac_image_sha256"] == "ab" * 32 and validate(pinned) == []


def test_a_row_mixing_two_isaac_images_is_refused():
    from mapnav_eval.score import RowIdentityRefused, check_row
    base = {"config_sha256": "c" * 64}
    assert "isaac_image_sha256" not in check_row([base, dict(base)])         # old records: one row, as before
    with pytest.raises(RowIdentityRefused, match=r"mixes \['isaac_image_sha256'\].*Isaac image"):
        check_row([{**base, "isaac_image_sha256": "a" * 64}, {**base, "isaac_image_sha256": "b" * 64}])


def test_a_pinned_image_and_none_are_two_rows():
    from mapnav_eval.score import RowIdentityRefused, check_row
    base = {"config_sha256": "c" * 64}
    with pytest.raises(RowIdentityRefused, match="isaac_image_sha256"):
        check_row([base, {**base, "isaac_image_sha256": "a" * 64}])
