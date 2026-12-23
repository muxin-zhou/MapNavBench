"""The universal inputs, built from this repository's area C data."""
import hashlib
import json
import os
from pathlib import Path
import re
import sys

import pytest

from mapnav_runner import inputs, machine, truth
from mapnav_runner.paths import REPO

# Three episodes' settled true starts, recorded by human-map-3's Isaac Sim runs of them (its
# experiments/isaacsim_c17parity/results), with the L2 topology node nearest each start and its distance (m)
SETTLED_START_NODES = {
    "area_C-L2-dev-0029": ((472.186, -576.705), "rb_e_jn", 4.592433450797147),
    "area_C-L2-dev-0010": ((413.449, -555.345), "c_west", 4.492458235754645),
    "area_C-L2-dev-0036": ((488.495, -581.11), "lawn", 6.400558803729625),
}


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("inputs") / "area_C"
    record = inputs.build("C", machine.Machine(), root=root)
    return root, record


def test_levels_and_method_inputs(built):
    root, record = built
    assert record["levels"] == ["L1", "L2"] and record["checks"]["goals_are_places"] == 100
    assert record["builder"] == "mapnav_runner.inputs/5" and record["method_plugins"] == []
    for level in ("L1", "L2"):         # the raw map only: every method parses it itself (no topology is an input)
        assert sorted(p.name for p in (root / level).iterdir()) == ["map.png"]
        assert (root / level / "map.png").read_bytes() == (REPO / f"data/maps/area_C/{level}/map.png").read_bytes()
        assert record["sources"][f"{level}.parse"]["sha256"] == hashlib.sha256(
            (REPO / f"data/areas/area_C/{level}/prior/topology.json").read_bytes()).hexdigest()
    level = inputs.load("C", machine.Machine(), root).level("L2")
    assert level["map"] == root / "L2" / "map.png" and level["parse"] == REPO / "data/areas/area_C/L2/prior/topology.json"
    assert not any(name.endswith("topology.json") and not name.startswith("eval_only/") for name in record["outputs"])


def test_node_tables_reproduce_the_settled_start_nodes(built):
    root, _ = built
    table = json.loads((root / "eval_only/L2/topology_nodes_world.json").read_text())
    for episode, ((x, y), node, distance) in SETTLED_START_NODES.items():
        got = truth.nearest_node(table, x, y)
        assert got[0] == node and abs(got[1] - distance) < 1e-6, episode


# The download of the committed configuration's hub files (data/assets/README.md gives the same commands)
DOWNLOADS = ["hf download nvidia/segformer-b0-finetuned-cityscapes-1024-1024 config.json preprocessor_config.json "
             "pytorch_model.bin --revision 21b3847fae21ddee674abd31129307b6a1235bd9",
             "hf download google/owlvit-base-patch32 config.json merges.txt model.safetensors special_tokens_map.json "
             "tokenizer_config.json vocab.json --revision cbc355fb364588351c5d51c7f74465e8e7ec6f72"]


def test_without_the_perception_models_the_inputs_serve_placement_runs_only(built, empty_model_cache):
    """The committed semantics configuration is a source of the build; its models' files are not in the (empty)
    model cache, so the semantics are not built, and the fix is the download of exactly the hub files (the detection
    preprocessor configuration is shipped)."""
    root, record = built
    assert record["sources"]["semantics"]["path"] == str(REPO / "data" / "assets" / "perception" / "semantics.json")
    assert record["missing_method_inputs"] == [{
        "input": "semantics",
        "what": "the perception model files {'segmentation': ['config.json', 'preprocessor_config.json', "
                "'pytorch_model.bin'], 'detection': ['config.json', 'merges.txt', 'model.safetensors', "
                "'special_tokens_map.json', 'tokenizer_config.json', 'vocab.json']} in the model cache",
        "fix": "download them (data/assets/README.md): " + "; ".join(f"{command} --cache-dir {empty_model_cache}"
                                                                for command in DOWNLOADS)}]
    readme = (REPO / "data" / "assets" / "README.md").read_text()
    assert all(command in readme for command in DOWNLOADS)
    with pytest.raises(ValueError, match="was not built"):
        inputs.Inputs(root, record).shared(inputs.SEMANTICS)


SEG, DET = "org/seg-model", "org/det-model"
REV = "a" * 40


def _semantics_doc(seg_files, det_files):
    return {"device": "cpu",
            "segmentation": {"name": f"{SEG}@{REV}", "architecture": "segformer", "files_sha256": seg_files,
                             "label_map": {"sidewalk": "pedestrian_surface", "road": "vehicle_roadway"},
                             "minimum_probability": 0.5},
            "detection": {"name": f"{DET}@{REV}", "architecture": "owlvit", "files_sha256": det_files,
                          "queries": [{"text": "a person", "category": "person"}], "minimum_score": 0.2,
                          "nms_iou": 0.5, "maximum_objects": 8}}


def _sha256(text):
    return hashlib.sha256(text.encode()).hexdigest()


def _snapshot(cache, repo, name=""):
    return cache / f"models--{repo.replace('/', '--')}" / "snapshots" / REV / name


def _ship(folder, files):
    """Files the repository ships next to the configuration, under <its folder>/<role key>/."""
    folder.mkdir(parents=True, exist_ok=True)
    for name, text in files.items():
        (folder / name).write_text(text)


def test_each_model_folder_is_assembled_from_exactly_its_declared_files(tmp_path, monkeypatch, hub_model):
    """The declared files of the model's snapshot as links to their resolved paths, a file shipped next to the
    configuration as a copy in place of the hub's; the snapshot's other files and the hub's own copy of the shipped
    file are never used. INPUTS.json records each file's source and sha256, and the inputs check the files at every
    load."""
    cache, config, root = tmp_path / "hub", tmp_path / "semantics.json", tmp_path / "area_C"
    seg = hub_model(cache, SEG, {"config.json": "{}", "model.bin": "s", "README.md": "undeclared"})
    det = hub_model(cache, DET, {"config.json": "{}", "model.bin": "d", "preprocessor_config.json": "the hub's own",
                                 "flax_model.msgpack": "undeclared"})
    _ship(tmp_path / "detection", {"preprocessor_config.json": "shipped"})
    del seg["README.md"], det["flax_model.msgpack"]
    det["preprocessor_config.json"] = _sha256("shipped")
    config.write_text(json.dumps(_semantics_doc(seg, det)))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    record = inputs.build("C", machine.Machine(model_cache=cache), root=root)
    assert record["missing_method_inputs"] == [] and record["checks"]["model_files_sha256"] == 5
    built = json.loads((root / inputs.SEMANTICS).read_text())
    for role in ("segmentation", "detection"):
        assert built[role]["model_dir"] == str(root / "models" / role)
        assert {k: v for k, v in built[role].items() if k != "model_dir"} == _semantics_doc(seg, det)[role]
    assert sorted(p.name for p in (root / "models" / "segmentation").iterdir()) == ["config.json", "model.bin"]
    assert sorted(p.name for p in (root / "models" / "detection").iterdir()) == [
        "config.json", "model.bin", "preprocessor_config.json"]
    for role, repo in (("segmentation", SEG), ("detection", DET)):
        for name in ("config.json", "model.bin"):
            link = root / "models" / role / name
            assert link.is_symlink() and Path(os.readlink(link)) == _snapshot(cache, repo, name).resolve()
    shipped = root / "models" / "detection" / "preprocessor_config.json"
    assert not shipped.is_symlink() and shipped.read_text() == "shipped"
    hub = lambda repo, digests: {n: {"source": "hub_snapshot", "path": str(_snapshot(cache, repo, n)),  # noqa: E731
                                     "sha256": digests[n]} for n in ("config.json", "model.bin")}
    assert record["models"] == {"segmentation": hub(SEG, seg), "detection": hub(DET, det) | {
        "preprocessor_config.json": {"source": "shipped", "path": str(tmp_path / "detection" / "preprocessor_config.json"),
                                     "sha256": _sha256("shipped")}}}
    assert {rel: digest for rel, digest in record["outputs"].items() if rel.startswith("models/")} == {
        f"models/{role}/{name}": row["sha256"] for role, rows in record["models"].items() for name, row in rows.items()}
    assert record["sources"]["semantics.detection.preprocessor_config.json"] == {
        "path": str(tmp_path / "detection" / "preprocessor_config.json"), "sha256": _sha256("shipped")}
    assert inputs.load("C", machine.Machine(model_cache=cache), root).shared(inputs.SEMANTICS) == root / inputs.SEMANTICS
    (cache / "models--org--seg-model" / "blobs" / seg["model.bin"]).write_text("changed in the cache")
    with pytest.raises(ValueError, match=r"changed after they were built: \['models/segmentation/model.bin'\]"):
        inputs.load("C", machine.Machine(model_cache=cache), root)


def test_a_declared_file_not_in_the_snapshot_leaves_the_semantics_missing(tmp_path, monkeypatch, hub_model):
    """The row names the missing files and their exact download; a shipped file is never asked of the hub. Nothing
    of the semantics is built."""
    cache, config = tmp_path / "hub", tmp_path / "semantics.json"
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    _ship(tmp_path / "detection", {"preprocessor_config.json": "shipped"})
    config.write_text(json.dumps(_semantics_doc({"config.json": "0" * 64, "model.bin": "1" * 64}, {
        "config.json": "2" * 64, "model.bin": "3" * 64, "preprocessor_config.json": _sha256("shipped")})))
    m = machine.Machine(model_cache=cache)
    command = f"--revision {REV} --cache-dir {cache}"
    assert inputs.missing_semantics(m) == [{
        "input": "semantics", "what": "the perception model files {'segmentation': ['config.json', 'model.bin'], "
                                      "'detection': ['config.json', 'model.bin']} in the model cache",
        "fix": f"download them (data/assets/README.md): hf download {SEG} config.json model.bin {command}; "
               f"hf download {DET} config.json model.bin {command}"}]
    hub_model(cache, SEG, {"config.json": "{}", "model.bin": "s"})     # present is enough here; the build checks
    hub_model(cache, DET, {"config.json": "{}", "preprocessor_config.json": "the hub's own"})
    rows = inputs.missing_semantics(m)
    assert rows == [{"input": "semantics", "what": "the perception model files {'detection': ['model.bin']} in the "
                                                   "model cache",
                     "fix": f"download them (data/assets/README.md): hf download {DET} model.bin {command}"}]
    record = inputs.build("C", m, root=tmp_path / "area_C")
    assert record["missing_method_inputs"] == rows and record["models"] == {}
    assert not (tmp_path / "area_C" / inputs.SEMANTICS).exists() and not (tmp_path / "area_C" / "models").exists()


@pytest.mark.parametrize("source", ["hub_snapshot", "shipped"])
def test_a_model_file_that_differs_from_its_sha256_stops_the_build(tmp_path, monkeypatch, hub_model, source):
    cache, config = tmp_path / "hub", tmp_path / "semantics.json"
    seg = hub_model(cache, SEG, {"config.json": "{}", "model.bin": "s"})
    det = hub_model(cache, DET, {"config.json": "{}", "model.bin": "d"})
    _ship(tmp_path / "detection", {"preprocessor_config.json": "shipped"})
    det["preprocessor_config.json"] = _sha256("shipped")
    if source == "hub_snapshot":
        det["model.bin"] = _sha256("another download")
        name, path = "model.bin", _snapshot(cache, DET, "model.bin")
    else:
        det["preprocessor_config.json"] = _sha256("another shipped file")
        name, path = "preprocessor_config.json", tmp_path / "detection" / "preprocessor_config.json"
    config.write_text(json.dumps(_semantics_doc(seg, det)))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    m = machine.Machine(model_cache=cache)
    assert inputs.missing_semantics(m) == []                        # every file is there
    with pytest.raises(ValueError, match=re.escape(f"detection model file {name} ({source}, {path}) has sha256 ")):
        inputs.build("C", m, root=tmp_path / "area_C")


def test_a_shipped_file_the_configuration_does_not_declare_is_refused(tmp_path, monkeypatch, hub_model):
    cache, config = tmp_path / "hub", tmp_path / "semantics.json"
    config.write_text(json.dumps(_semantics_doc(hub_model(cache, SEG, {"config.json": "{}"}),
                                                hub_model(cache, DET, {"config.json": "{}"}))))
    _ship(tmp_path / "segmentation", {"config.json": "{}", "extra.json": "{}"})
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    m = machine.Machine(model_cache=cache)
    message = f"{tmp_path / 'segmentation'} ships ['extra.json'], which semantics.json does not declare " \
              "(segmentation.files_sha256)"
    assert m.method_input_problems() == [f"method input semantics: {message}"]
    with pytest.raises(ValueError, match=re.escape(message)):
        inputs.build("C", m, root=tmp_path / "area_C")


def test_the_machine_report_lists_what_the_method_inputs_still_need(tmp_path, monkeypatch, capsys, hub_model):
    """``./mapnav machine``: a full run of every area also needs the adapter's semantics (the inputs' own check,
    ``inputs.missing_semantics``: the configuration committed, its models' files in the model cache); a placement run
    does not. Nothing is built."""
    from mapnav_runner.__main__ import main
    cache, config = tmp_path / "hub", tmp_path / "semantics.json"
    m = machine.Machine(model_cache=cache, scene_store=tmp_path / "scenes", experiments=tmp_path / "experiments")

    def needs():
        out = m.describe()["areas"]               # every area's full run needs the same method inputs
        assert set(out) == set(machine.areas()) and len({json.dumps([line for line in a["still_needs"]["full"]
                                                                     if "method input" in line])
                                                         for a in out.values()}) == 1
        got = out["C"]["still_needs"]
        assert not [line for line in got["placement"] if "method input" in line]
        return [line for line in got["full"] if "method input" in line]

    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", REPO / "data" / "assets" / "perception" / "not_committed.json")
    assert needs() == ["method input semantics is missing (" + inputs.SEMANTICS_WHAT + "): commit it as "
                       "data/assets/perception/not_committed.json (data/assets/README.md), then rebuild the inputs (inputs --force)"]
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    config.write_text(json.dumps(_semantics_doc({"config.json": "0" * 64}, {"config.json": "0" * 64})))
    found = needs()
    assert len(found) == 1 and "the perception model files {'segmentation': ['config.json'], 'detection': " \
                               "['config.json']} in the model cache): download them (data/assets/README.md): " \
                               f"hf download {SEG} config.json --revision {REV}" in found[0]
    seg, det = hub_model(cache, SEG, {"config.json": "{}"}), hub_model(cache, DET, {"config.json": "{}"})
    config.write_text(json.dumps(_semantics_doc(seg, det)))
    assert needs() == []
    config.write_text("{}")                                        # the toolkit's key check, before any role
    assert needs() == [f"method input semantics: {config}: semantics requires exactly device, segmentation and "
                       "detection"]
    wrong = _semantics_doc(seg, det)
    wrong["detection"]["name"] = "det-model"
    config.write_text(json.dumps(wrong))
    assert needs() == [f"method input semantics: {config}: detection.name must be <hub repo id>@<40-hex revision>, "
                       "not 'det-model'"]
    profile = tmp_path / "machine.json"                            # the command prints it
    profile.write_text(json.dumps({"model_cache": str(cache), "scene_store": str(tmp_path / "scenes"),
                                   "experiments": str(tmp_path / "experiments")}))
    assert main(["machine", "--machine", str(profile)]) == 0
    assert json.loads(capsys.readouterr().out)["areas"]["C"]["still_needs"]["full"][-1] == needs()[0]
    assert not (tmp_path / "experiments").exists()


def test_the_inputs_command_imports_method_plugins_before_it_checks_the_semantics(tmp_path, monkeypatch, capsys,
                                                                                   hub_model, family_plugin):
    """A configuration naming families only a plug-in registers is refused without it, built with it."""
    from mapnav_runner.__main__ import main
    module, path = family_plugin
    cache, config = tmp_path / "hub", tmp_path / "semantics.json"
    doc = _semantics_doc(hub_model(cache, SEG, {"config.json": "{}"}), hub_model(cache, DET, {"config.json": "{}"}))
    doc["segmentation"]["architecture"], doc["detection"]["architecture"] = "runner_test_segmenter", \
        "runner_test_detector"
    config.write_text(json.dumps(doc))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"model_cache": str(cache), "experiments": str(tmp_path / "experiments")}))
    command = ["inputs", "--area", "C", "--machine", str(profile), "--force"]
    assert main(command) == 2
    assert "ground_segmentation model family 'runner_test_segmenter' is not registered" in capsys.readouterr().err
    assert main(command + ["--method-plugin", "no_such_method_plugin_anywhere"]) == 2
    assert "--method-plugin plugin.import_failed: no_such_method_plugin_anywhere: ModuleNotFoundError" in capsys.readouterr().err
    assert main(command + ["--method-plugin", module]) == 0
    assert json.loads(capsys.readouterr().out)["checks"]["model_files_sha256"] == 2
    built = json.loads((tmp_path / "experiments" / "inputs" / "area_C" / inputs.SEMANTICS).read_text())
    assert (built["segmentation"]["architecture"], built["detection"]["architecture"]) == (
        "runner_test_segmenter", "runner_test_detector")
    # INPUTS.json records the method plug-ins the build imported
    from mapnav_eval.provenance import file_sha256
    record = json.loads((tmp_path / "experiments" / "inputs" / "area_C" / inputs.RECORD).read_text())
    assert record["method_plugins"] == [{"module": module, "file": str(path), "sha256": file_sha256(path)}]


def _store(store, files):
    """Files in a content-addressed file store, <store>/sha256/<hex>/<file>; returns their manifest."""
    out = {}
    for name, text in files.items():
        out[name] = _sha256(text)
        path = inputs.store_path(store, out[name], name)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text)
    return out


SOURCES = {"weights.pt": "https://example.org/releases/v1.0/weights.pt",
           "encoder.pt": "https://cdn.example.org/models/{digest}/encoder.pt"}


def _sourced_doc(seg, det, name="publisher/model@v1.0"):
    """A configuration whose detection model's files are not on the hub: its sources name their URLs."""
    doc = _semantics_doc(seg, det)
    doc["detection"]["name"] = name
    doc["detection"]["sources"] = {file: url.format(digest=det.get(file, "")) for file, url in SOURCES.items()}
    return doc


def test_a_file_with_a_source_comes_from_the_file_store(tmp_path, monkeypatch, hub_model):
    """The detection model's files are not on the hub: they are taken from the file store by their content (as
    links), the model needs no hub name, INPUTS.json records each file's URL and the built configuration has no
    sources; the segmentation model still comes from the hub."""
    cache, store, config, root = tmp_path / "hub", tmp_path / "files", tmp_path / "semantics.json", tmp_path / "C"
    seg = hub_model(cache, SEG, {"config.json": "{}", "model.bin": "s"})
    det = _store(store, {"weights.pt": "w", "encoder.pt": "e"})
    config.write_text(json.dumps(_sourced_doc(seg, det)))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    m = machine.Machine(model_cache=cache, file_store=store)
    record = inputs.build("C", m, root=root)
    assert record["missing_method_inputs"] == [] and record["checks"]["model_files_sha256"] == 4
    for name, digest in det.items():
        link = root / "models" / "detection" / name
        assert link.is_symlink() and Path(os.readlink(link)) == inputs.store_path(store, digest, name).resolve()
        assert record["models"]["detection"][name] == {
            "source": "file_store", "path": str(inputs.store_path(store, digest, name)), "sha256": digest,
            "url": SOURCES[name].format(digest=digest)}
    assert record["models"]["segmentation"]["model.bin"]["source"] == "hub_snapshot"
    built = json.loads((root / inputs.SEMANTICS).read_text())
    assert "sources" not in built["detection"] and built["detection"]["name"] == "publisher/model@v1.0"
    assert list(built["detection"]) == [k for k in _sourced_doc(seg, det)["detection"] if k != "sources"] + [
        "model_dir"]
    assert inputs.load("C", m, root).shared(inputs.SEMANTICS) == root / inputs.SEMANTICS
    inputs.store_path(store, det["weights.pt"], "weights.pt").write_text("changed in the store")
    with pytest.raises(ValueError, match=r"changed after they were built: \['models/detection/weights.pt'\]"):
        inputs.load("C", m, root)


def test_a_file_missing_from_the_store_names_the_fetch_and_the_build_downloads_nothing(tmp_path, monkeypatch,
                                                                                    hub_model):
    import urllib.request
    monkeypatch.setattr(urllib.request.OpenerDirector, "open", lambda *a, **k: pytest.fail("the build downloaded"))
    cache, store, config = tmp_path / "hub", tmp_path / "files", tmp_path / "semantics.json"
    seg = {"config.json": "0" * 64}                                          # missing from the hub too
    config.write_text(json.dumps(_sourced_doc(seg, {"weights.pt": "1" * 64, "encoder.pt": "2" * 64})))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", config)
    profile = tmp_path / "machine.json"
    m = machine.Machine(profile=profile, model_cache=cache, file_store=store)
    rows = inputs.missing_semantics(m)
    assert rows == [
        {"input": "semantics", "what": "the perception model files {'segmentation': ['config.json']} in the model cache",
         "fix": f"download them (data/assets/README.md): hf download {SEG} config.json --revision {REV} --cache-dir {cache}"},
        {"input": "semantics", "what": "the perception model files {'detection': ['encoder.pt', 'weights.pt']} in the "
                                       "file store",
         "fix": f"fetch them (data/assets/README.md): ./mapnav models --fetch --machine {profile}"}]
    record = inputs.build("C", m, root=tmp_path / "C")
    assert record["missing_method_inputs"] == rows and record["models"] == {}
    assert not (tmp_path / "C" / inputs.SEMANTICS).exists() and not store.exists()
    other = REPO / "data" / "assets" / "perception" / "variants" / "another.json"     # a configuration the build was given
    assert inputs.fetch_command(machine.Machine(), other) == \
        "./mapnav models --fetch --semantics data/assets/perception/variants/another.json"


@pytest.mark.parametrize("change, message", [
    (lambda d: d["detection"].update(sources=["https://example.org/weights.pt"]),
     "detection.sources must map model files to their https URLs"),
    (lambda d: d["detection"]["sources"].update({"other.pt": "https://example.org/other.pt"}),
     "detection.sources names ['other.pt'], which detection.files_sha256 does not declare"),
    (lambda d: d["detection"]["sources"].update({"weights.pt": "http://example.org/weights.pt"}),
     "detection.sources must be https URLs: ['weights.pt']"),
    (lambda d: d["detection"]["sources"].update({"weights.pt": "https:///weights.pt"}),
     "detection.sources must be https URLs: ['weights.pt']"),
    (lambda d: d["detection"]["sources"].update({"weights.pt": "file:///weights.pt"}),
     "detection.sources must be https URLs: ['weights.pt']"),
    (lambda d: d["detection"]["files_sha256"].update({"weights.pt": "not-a-sha256"}),
     "detection.sources take plain file names with a sha256 in files_sha256: ['weights.pt']"),
    (lambda d: (d["detection"]["files_sha256"].update({"sub/weights.pt": "3" * 64}),
                d["detection"]["sources"].update({"sub/weights.pt": "https://example.org/w.pt"})),
     "detection.sources take plain file names with a sha256 in files_sha256: ['sub/weights.pt']"),
    (lambda d: (d["detection"]["files_sha256"].update({"": "3" * 64}),
                d["detection"]["sources"].update({"": "https://example.org/w.pt"})),
     "detection.sources take plain file names with a sha256 in files_sha256: ['']"),
    (lambda d: d["detection"]["files_sha256"].update({"config.json": "4" * 64}),
     "detection.name must be <hub repo id>@<40-hex revision>, not 'publisher/model@v1.0'"),
], ids=["not_an_object", "undeclared_file", "http", "no_host", "file_scheme", "bad_digest", "nested_name",
        "empty_name", "hub_file_needs_hub_name"])
def test_sources_are_manifest_files_to_https_urls(tmp_path, change, message):
    doc = _sourced_doc({"config.json": "0" * 64}, {"weights.pt": "1" * 64, "encoder.pt": "2" * 64})
    change(doc)
    with pytest.raises(ValueError, match=re.escape(message)):
        inputs.model_files(doc, tmp_path / "hub", tmp_path / "files", tmp_path / "semantics.json")


@pytest.mark.parametrize("doc", [{}, {"device": "cpu", "segmentation": [], "detection": {}}], ids=["empty", "roles"])
def test_the_model_files_of_a_configuration_without_the_toolkits_keys_are_refused(tmp_path, doc):
    config = tmp_path / "semantics.json"
    with pytest.raises(ValueError, match=re.escape(f"{config}: semantics")):
        inputs.model_files(doc, tmp_path / "hub", tmp_path / "files", config)


def test_a_file_both_shipped_and_sourced_is_refused(tmp_path):
    config = tmp_path / "semantics.json"
    _ship(tmp_path / "detection", {"weights.pt": "shipped"})
    doc = _sourced_doc({"config.json": "0" * 64}, {"weights.pt": _sha256("shipped"), "encoder.pt": "2" * 64})
    with pytest.raises(ValueError, match=re.escape(f"detection files both shipped (in {tmp_path / 'detection'}) and "
                                                   "given sources: ['weights.pt']")):
        inputs.model_files(doc, tmp_path / "hub", tmp_path / "files", config)


def test_the_inputs_command_builds_with_the_configuration_it_names(tmp_path, capsys, hub_model):
    """--semantics FILE: the inputs are built with that configuration, which INPUTS.json records with its sha256 (the
    source ``semantics``); a configuration that is not there is refused before anything is built."""
    from mapnav_eval.provenance import file_sha256
    from mapnav_runner.__main__ import main
    cache, chosen = tmp_path / "hub", tmp_path / "chosen" / "detector.json"
    chosen.parent.mkdir()
    doc = _semantics_doc(hub_model(cache, SEG, {"config.json": "{}"}), hub_model(cache, DET, {"config.json": "{}"}))
    chosen.write_text(json.dumps(doc))
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"model_cache": str(cache), "experiments": str(tmp_path / "experiments")}))
    command = ["inputs", "--area", "C", "--machine", str(profile), "--root"]
    assert main(command + [str(tmp_path / "C"), "--semantics", str(chosen)]) == 0
    out = json.loads(capsys.readouterr().out)
    assert out["semantics"] == {"path": str(chosen), "sha256": file_sha256(chosen)}
    assert out["missing_method_inputs"] == [] and out["checks"]["model_files_sha256"] == 2
    record = json.loads((tmp_path / "C" / inputs.RECORD).read_text())
    assert record["sources"]["semantics"] == out["semantics"]
    built = json.loads((tmp_path / "C" / inputs.SEMANTICS).read_text())
    assert {k: v for k, v in built["detection"].items() if k != "model_dir"} == doc["detection"]
    assert main(command + [str(tmp_path / "other"), "--semantics", str(tmp_path / "absent.json")]) == 2
    assert f"--semantics {tmp_path / 'absent.json'} is not a file" in capsys.readouterr().err
    assert not (tmp_path / "other").exists()


def test_another_configuration_builds_only_into_a_folder_of_its_own(tmp_path, monkeypatch, capsys, hub_model):
    """The area's default inputs are the ones every run without --inputs reads: a configuration other than the
    committed one is refused there (without --root, or with --root naming that folder), before anything is built;
    the committed one may be named."""
    from mapnav_runner.__main__ import main
    cache, committed, chosen = tmp_path / "hub", tmp_path / "semantics.json", tmp_path / "chosen" / "detector.json"
    chosen.parent.mkdir()
    doc = _semantics_doc(hub_model(cache, SEG, {"config.json": "{}"}), hub_model(cache, DET, {"config.json": "{}"}))
    committed.write_text(json.dumps(doc))
    chosen.write_text(json.dumps(doc))
    monkeypatch.setattr(inputs, "SEMANTICS_CONFIG", committed)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"model_cache": str(cache), "experiments": str(tmp_path / "experiments")}))
    m = machine.load(profile)
    default = inputs.default_root(m, "C")
    for root in ([], ["--root", str(default)]):
        assert main(["inputs", "--area", "C", "--machine", str(profile), "--semantics", str(chosen), "--force",
                     *root]) == 2
        err = capsys.readouterr().err
        assert err.startswith(f"refused: --semantics {chosen} is not the committed configuration ({committed}): "
                              "build it into a folder of its own with --root DIR") and err.count("\n") == 1
    with pytest.raises(ValueError, match="build it into a folder of its own"):
        inputs.build("C", m, semantics=chosen)
    assert not default.exists()
    record = inputs.build("C", m, semantics=committed)
    assert record["sources"]["semantics"]["path"] == str(committed) and (default / inputs.RECORD).is_file()


@pytest.mark.parametrize("text, words", [
    ("{}", "semantics requires exactly device, segmentation and detection"),
    ("[]", "semantics requires exactly device, segmentation and detection"),
    ('{"device": "cpu", "segmentation": {"name": "a/b@' + "a" * 40 + '"}, "detection": []}',
     "semantics.segmentation requires exactly ['architecture', 'files_sha256', 'label_map', 'minimum_probability', "
     "'model_dir', 'name']"),
], ids=["empty", "not_an_object", "partial_roles"])
def test_a_malformed_configuration_is_refused_in_one_line_by_both_commands(tmp_path, capsys, text, words):
    """The toolkit's key check (``SemanticConfig.check_keys``) runs before anything reads a role: ./mapnav models and
    ./mapnav inputs refuse the file in one line, naming it, and build nothing."""
    from mapnav_runner.__main__ import main
    config = tmp_path / "malformed.json"
    config.write_text(text)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"model_cache": str(tmp_path / "hub"), "file_store": str(tmp_path / "files"),
                                   "experiments": str(tmp_path / "experiments")}))
    for command in (["models"], ["inputs", "--area", "C", "--root", str(tmp_path / "C")]):
        assert main([*command, "--semantics", str(config), "--machine", str(profile)]) == 2
        assert capsys.readouterr().err == f"refused: {config}: {words}\n"
    assert not (tmp_path / "C").exists() and not (tmp_path / "files").exists()


def test_a_store_file_the_build_may_not_read_is_a_one_line_refusal(tmp_path, monkeypatch, capsys, hub_model):
    """A file-store file another user fetched and this one may not read (PermissionError while it is hashed): the
    inputs command refuses in one line."""
    from mapnav_runner.__main__ import main
    cache, store, config = tmp_path / "hub", tmp_path / "files", tmp_path / "semantics.json"
    det = _store(store, {"weights.pt": "w", "encoder.pt": "e"})
    config.write_text(json.dumps(_sourced_doc(hub_model(cache, SEG, {"config.json": "{}"}), det)))
    unreadable = inputs.store_path(store, det["weights.pt"], "weights.pt").resolve()
    hashed = inputs.file_sha256

    def file_sha256(path):
        if Path(path).resolve() == unreadable:
            raise PermissionError(13, "Permission denied", str(unreadable))
        return hashed(path)
    monkeypatch.setattr(inputs, "file_sha256", file_sha256)
    profile = tmp_path / "machine.json"
    profile.write_text(json.dumps({"model_cache": str(cache), "file_store": str(store),
                                   "experiments": str(tmp_path / "experiments")}))
    assert main(["inputs", "--area", "C", "--semantics", str(config), "--root", str(tmp_path / "C"), "--machine",
                 str(profile)]) == 2
    assert capsys.readouterr().err == f"refused: [Errno 13] Permission denied: '{unreadable}'\n"


@pytest.fixture
def yolo_world_plugin(monkeypatch):
    """The repository's YOLO-World method plug-in imported as a run imports it (framework/plugins/ on the import path), into a
    copy of the registry that is forgotten after the test."""
    from mapnav_runner import episode
    from mapnav_toolkit import semantic_families
    monkeypatch.syspath_prepend(str(REPO / "framework" / "plugins"))
    monkeypatch.setattr(semantic_families, "_REGISTRY", semantic_families.registry())
    monkeypatch.delitem(sys.modules, "mapnav_yolo_world", raising=False)
    yield episode.load_method_plugins(["mapnav_yolo_world"])
    sys.modules.pop("mapnav_yolo_world", None)


VARIANTS = REPO / "data" / "assets" / "perception" / "variants"


def test_each_variant_is_the_committed_configuration_with_another_detector(tmp_path, yolo_world_plugin):
    """data/assets/perception/variants/: the committed configuration (device, segmentation model, label map, queries and
    thresholds) with only the detection model changed; each passes the inputs' checks and the toolkit's (yolo_world
    once its plug-in is imported); the YOLO-World files have sources, the CLIP URL naming the file's sha256."""
    from mapnav_toolkit.semantics import SemanticConfig
    from mapnav_runner.models_cli import url_digest
    committed = json.loads((REPO / "data" / "assets" / "perception" / "semantics.json").read_text())
    found = {}
    for path in sorted(VARIANTS.glob("*.json")):
        doc = json.loads(path.read_text())
        assert {k: v for k, v in doc.items() if k != "detection"} == {k: v for k, v in committed.items()
                                                                      if k != "detection"}
        same = ("queries", "minimum_score", "nms_iou", "maximum_objects")
        assert {k: doc["detection"][k] for k in same} == {k: committed["detection"][k] for k in same}
        files = inputs.model_files(doc, tmp_path / "hub", tmp_path / "files", path)
        found[path.name] = (doc["detection"]["architecture"], doc["detection"]["name"],
                            sorted({f.source for f in files["detection"]}))
        usable = json.loads(json.dumps(doc))
        for role in ("segmentation", "detection"):
            usable[role].pop("sources", None)
            usable[role]["model_dir"] = str(tmp_path / role)
        SemanticConfig.from_mapping(usable)
    assert found == {
        "grounding_dino_tiny.json": ("grounding_dino", "IDEA-Research/grounding-dino-tiny@"
                                     "a2bb814dd30d776dcf7e30523b00659f4f141c71", ["hub_snapshot"]),
        "owlv2.json": ("owlv2", "google/owlv2-base-patch16-ensemble@cfd3195ba4ea9592eec887ded089f4c08eff231d",
                       ["hub_snapshot"]),
        "yolo_world_s.json": ("yolo_world", "ultralytics/yolov8s-worldv2@v8.4.0", ["file_store"])}
    yolo = json.loads((VARIANTS / "yolo_world_s.json").read_text())["detection"]
    assert set(yolo["sources"]) == set(yolo["files_sha256"]) == {"yolov8s-worldv2.pt", "ViT-B-32.pt"}
    assert url_digest(yolo["sources"]["ViT-B-32.pt"]) == yolo["files_sha256"]["ViT-B-32.pt"]


def test_the_readme_gives_each_variants_download_or_fetch(tmp_path):
    """data/assets/README.md gives, for each variant, the download of exactly its hub files (the runner's own command
    without --cache-dir) or the fetch of its file-store files."""
    readme = (REPO / "data" / "assets" / "README.md").read_text()
    for path in sorted(VARIANTS.glob("*.json")):
        detection = json.loads(path.read_text())["detection"]
        if "sources" in detection:
            assert f"./mapnav models --fetch --semantics data/assets/perception/variants/{path.name}" in " ".join(
                readme.split())
            continue
        command = inputs.download_command(detection["name"], list(detection["files_sha256"]), tmp_path)
        assert command.removesuffix(f" --cache-dir {tmp_path}") in readme, path.name


@pytest.mark.parametrize("change,message", [
    (lambda d: d["segmentation"].update(model_dir="/models/seg"), "model_dir is a machine path"),
    (lambda d: d["detection"].update(name="det-model"), "must be <hub repo id>@<40-hex revision>"),
    (lambda d: d["detection"].update(name=f"{DET}@main"), "must be <hub repo id>@<40-hex revision>")])
def test_a_semantics_configuration_names_its_models_by_hub_id_and_revision(tmp_path, change, message):
    doc = _semantics_doc({"config.json": "0" * 64}, {"config.json": "0" * 64})
    change(doc)
    with pytest.raises(ValueError, match=message):
        inputs.model_folders(doc, tmp_path)


def test_the_model_cache_default_follows_the_hub_variables(monkeypatch, tmp_path):
    for name in ("HF_HUB_CACHE", "HF_HOME"):
        monkeypatch.delenv(name, raising=False)
    assert machine.Machine().model_cache_dir().parts[-3:] == (".cache", "huggingface", "hub")
    monkeypatch.setenv("HF_HOME", str(tmp_path))
    assert machine.Machine().model_cache_dir() == tmp_path / "hub"
    monkeypatch.setenv("HF_HUB_CACHE", str(tmp_path / "x"))
    assert machine.Machine().model_cache_dir() == tmp_path / "x"
    assert machine.Machine(model_cache=tmp_path / "y").model_cache_dir() == tmp_path / "y"


def test_a_changed_or_stale_input_is_refused(built, tmp_path):
    root, record = built
    copy = tmp_path / "area_C"
    import shutil
    shutil.copytree(root, copy)
    inputs.Inputs(copy, record).verify()
    (copy / "L2" / "map.png").write_bytes(b"x")
    with pytest.raises(ValueError, match="changed after they were built"):
        inputs.Inputs(copy, record).verify()
    stale = json.loads(json.dumps(record))
    stale["sources"]["L2.parse"]["sha256"] = "0" * 64
    with pytest.raises(ValueError, match="stale"):
        inputs.Inputs(root, stale).verify()


def test_inputs_another_builder_made_are_refused_with_the_rebuild_command(built, tmp_path):
    """No silent compatibility: a record of another builder (here an earlier one, mapnav_runner.inputs/2, whose
    folder held a topology for the methods) is refused
    in one line that names the rebuild, with --root when the inputs are not in the machine's default place."""
    import shutil
    root, record = built
    m = machine.Machine(experiments=tmp_path / "experiments")
    for folder, where in ((tmp_path / "elsewhere" / "area_C", f" --root {tmp_path / 'elsewhere' / 'area_C'}"),
                          (inputs.default_root(m, "C"), "")):
        shutil.copytree(root, folder)
        (folder / inputs.RECORD).write_text(json.dumps(record | {"builder": "mapnav_runner.inputs/2"}))
        with pytest.raises(ValueError) as refused:
            inputs.load("C", m, None if not where else folder)
        assert str(refused.value) == (f"{folder / inputs.RECORD} was built by mapnav_runner.inputs/2, not "
                                      f"mapnav_runner.inputs/5: rebuild with --force (./mapnav inputs --area C{where} "
                                      "--force)")


def test_a_rebuild_needs_force(built):
    root, _ = built
    with pytest.raises(FileExistsError):
        inputs.build("C", machine.Machine(), root=root)


def test_a_rebuild_gives_the_same_files(built, tmp_path):
    _, record = built
    again = inputs.build("C", machine.Machine(), root=tmp_path / "area_C")
    assert again["outputs"] == record["outputs"] and again["sources"] == record["sources"]


def test_a_row_whose_goal_place_lies_outside_its_zone_is_named_by_the_build_check(monkeypatch):
    """W1b, finding F1: the build refuses a row when a node of the place its level's parse names as the goal, placed in
    the level's frame (its node table), lies outside the episode's headline zone of the goal (the scorer's distance),
    naming the row and counting those nodes with their distance (never by id: a parse's node ids may hold a place's
    words); a node the table does not place is counted too."""
    import mapnav_eval.score as score
    monkeypatch.setattr(truth, "goal_place", lambda topology, name, members: {"nodes": ["n1", "n2"]})
    monkeypatch.setattr(truth, "goal_members", lambda goal: [])
    monkeypatch.setattr(score, "goal_distance", lambda row, zone=None: lambda x, y, z=None: abs(x))
    row = {"episode_id": "area_C-L2-dev-0001", "area": "area_C", "goal": {"name": "g"}}
    table = {"nodes": {"n1": {"x": 1.0, "y": 0.0}, "n2": {"x": 2.9, "y": 5.0}}}
    assert inputs.goal_zone_problem(row, {}, table) is None
    table["nodes"]["n2"]["x"] = 3.2
    problem = inputs.goal_zone_problem(row, {}, table)
    assert problem.startswith("episode area_C-L2-dev-0001: its goal place lies outside its 3 m zone (1 of its 2 "
                              "nodes: 3.2 m from the goal")
    assert "never the zone widened" in problem and "n2" not in problem
    del table["nodes"]["n1"]
    assert "(2 of its 2 nodes: 3.2 m, not placed from the goal" in inputs.goal_zone_problem(row, {}, table)


def test_the_build_records_the_rows_it_refuses_and_a_run_of_one_is_refused(built, monkeypatch):
    """W1b, F1: the build records the rows whose goal place lies outside their zone (``refused_rows``, by id, why) and
    the count it checked in (``checks.goal_places_in_zone``), leaves them out of the episodes index, and a run of
    such a row is refused before anything starts (``Inputs.row_problem``)."""
    root, record = built
    refused = record["refused_rows"]
    assert record["checks"]["goal_places_in_zone"] == 100 - len(refused)
    index = json.loads((root / "eval_only/episodes_index.json").read_text())
    listed = {r["episode_id"] for rows in index["levels"].values() for r in rows}
    assert not listed & set(refused) and len(listed) == 100 - len(refused)
    loaded = inputs.load("C", machine.Machine(), root)
    assert loaded.row_problem("area_C-L2-dev-0029") is None
    monkeypatch.setitem(loaded.record, "refused_rows", {"area_C-L2-dev-0029": "why"})
    assert loaded.row_problem("area_C-L2-dev-0029") == "why"
    # the join with the drawn reader (W7): F1 is the check of a model's reading, so a run with the drawn reader is
    # not refused for it (its rows are the trip set's judgment's); a name that is no reader is refused
    assert loaded.row_problem("area_C-L2-dev-0029", reader="model") == "why"
    assert loaded.row_problem("area_C-L2-dev-0029", reader="drawn") is None
    with pytest.raises(ValueError):
        loaded.row_problem("area_C-L2-dev-0029", reader="nobody")


def test_the_episodes_index(built):
    root, _ = built
    index = json.loads((root / "eval_only/episodes_index.json").read_text())
    # area C's ten rows a level whose goal place lies outside its zone are refused by the build (F1) and left out
    assert {level: len(rows) for level, rows in index["levels"].items()} == {"L1": 40, "L2": 40}
    row = next(r for r in index["levels"]["L2"] if r["episode_id"] == "area_C-L2-dev-0029")
    assert row["goal_nodes"] and row["requested_start_nearest_node"] == "rb_e_jn"


@pytest.mark.parametrize("change", ["another image", "no image hash"])
def test_a_parse_record_must_name_the_map_image(tmp_path, monkeypatch, change):
    """The map a parse was made from is named by its parse record's map_image_sha256; a record that names another
    image, or none, stops the build."""
    real = truth.level_files
    record = json.loads(real("C", "L2")["parse_record"].read_text())
    if change == "another image":
        record["map_image_sha256"] = "0" * 64
    else:
        del record["map_image_sha256"]
    (tmp_path / "parse_record.json").write_text(json.dumps(record))
    monkeypatch.setattr(truth, "level_files", lambda area, level: dict(real(area, level)) | (
        {"parse_record": tmp_path / "parse_record.json"} if level == "L2" else {}))
    with pytest.raises(ValueError, match="is not the image the L2 parse was made from"):
        inputs.build("C", machine.Machine(), root=tmp_path / "inputs")


def test_r7_the_inputs_record_what_the_levels_frame_reads_and_a_change_to_it_makes_them_stale(tmp_path, monkeypatch):
    """R7: where a level has a drawing, the build records each file its frame reads (drawn graph, labels, marks,
    georef, area, G*) among its sources, so a changed marks file makes the inputs stale (``inputs.load`` refuses)."""
    from mapnav_runner import oracle_rows, truth
    extra = {k: tmp_path / f"{k}.json" for k in ("drawn_graph", "labels", "marks", "georef", "area")}
    for k, f in extra.items():
        f.write_text(json.dumps({"k": k}))
    real = truth.level_files
    monkeypatch.setattr(truth, "level_files", lambda area, level, **kw: {
        **real(area, level, **kw), "drawn_graph": extra["drawn_graph"], "labels": extra["labels"]})
    monkeypatch.setattr(oracle_rows, "drawing_extras", lambda lf: {
        "marks": extra["marks"], "body": extra["georef"], "landmarks": extra["area"]})
    monkeypatch.setattr(truth, "frame", lambda area, level: truth.warp(area, level))
    root = tmp_path / "area_C"
    record = inputs.build("C", machine.Machine(), root=root)
    for level in record["levels"]:
        for k in ("drawn_graph", "labels", "marks", "georef", "area", "gt_graph"):
            assert f"{level}.frame.{k}" in record["sources"], (level, k)
    inputs.load("C", machine.Machine(), root)
    extra["marks"].write_text(json.dumps({"k": "changed"}))
    with pytest.raises(ValueError):
        inputs.load("C", machine.Machine(), root)


def test_r7_a_run_shown_no_map_is_not_refused_for_its_goal_place_on_the_map():
    """R7: F1 refuses a row whose goal place on its map lies outside its zone only for a run shown the map; a run of
    a map-free design, or with its blank or withheld map option, is not refused for it (``episode.f1_refusal``). Nor
    is a run whose method reads no parse of the map: the reference walker follows the route it is told, and the
    model's reading of the level is not its reading (18 Dec 2026: the walker was refused on 9 of the 60 L0 rows).
    A run told a route (the ``route`` channel) is checked even when its method reads no parse: the evaluation side
    plans that route on the reader's parse."""
    from types import SimpleNamespace
    from mapnav_runner import designs, episode
    asked = []
    held = SimpleNamespace(row_problem=lambda eid, reader="model": (
        asked.append(reader), "its goal place lies outside its zone")[1])
    spec = SimpleNamespace(options={}, episode_id="area_C-L2-dev-0029", setting="oracle-route")
    none = {"oracle_channels_of": lambda setting: ()}
    shown = SimpleNamespace(map_free_in=lambda o: False, blank_map_in=lambda o: False,
                            reads_map_parse_in=lambda o: True, eval_reader_in=lambda o: "model", **none)
    assert episode.f1_refusal(held, spec, shown) == "its goal place lies outside its zone"
    for free, blank in ((True, False), (False, True)):
        design = SimpleNamespace(map_free_in=lambda o, f=free: f, blank_map_in=lambda o, b=blank: b,
                                 reads_map_parse_in=lambda o: True, eval_reader_in=lambda o: "model", **none)
        assert episode.f1_refusal(held, spec, design) is None
    no_parse = SimpleNamespace(map_free_in=lambda o: False, blank_map_in=lambda o: False,
                               reads_map_parse_in=lambda o: False, eval_reader_in=lambda o: "model", **none)
    assert episode.f1_refusal(held, spec, no_parse) is None and asked == ["model"]      # never asked for it
    told = SimpleNamespace(map_free_in=lambda o: False, blank_map_in=lambda o: False,   # reads no parse itself, but
                           reads_map_parse_in=lambda o: False, eval_reader_in=lambda o: "model",   # is told a route
                           oracle_channels_of=lambda setting: ("pose", "route"))        # planned on the reader's parse
    assert episode.f1_refusal(held, spec, told) == "its goal place lies outside its zone" and asked == ["model"] * 2
    del asked[1:]
    walker = designs.get("oracle_route")             # the real design: no map free harness, and it reads no parse
    assert not walker.map_free_in({}) and not walker.reads_map_parse_in({}) and walker.eval_reader_in({}) == "model"
    assert walker.oracle_channels_of("oracle-route") == ("pose", "map")      # its route is the row's own: no told route
    assert episode.f1_refusal(held, spec, walker) is None and asked == ["model"]
    reader = designs.get("ideal_reader")             # the reference reader plans on the parse: F1 is its question
    assert reader.reads_map_parse_in({})
    assert episode.f1_refusal(held, spec, reader) == "its goal place lies outside its zone"
    del asked[1:]
    # the join with the drawn reader (W7): the refusal is asked for with the run's reader, so a run with the drawn
    # reader is not refused for what the model's reading of its level says
    drawn = SimpleNamespace(map_free_in=lambda o: False, blank_map_in=lambda o: False, **none,
                            reads_map_parse_in=lambda o: True, eval_reader_in=lambda o: o.get("map_reader", "model"))
    by_reader = SimpleNamespace(row_problem=lambda eid, reader="model": {"model": "on the model's reading"}.get(reader))
    assert episode.f1_refusal(by_reader, spec, drawn) == "on the model's reading"
    assert episode.f1_refusal(by_reader, SimpleNamespace(options={"map_reader": "drawn"}, episode_id=spec.episode_id,
                                                         setting=spec.setting), drawn) is None
    assert asked == ["model"]
