"""The model families of the learned RGB semantics: the registry, the built-ins, and families a module outside the
toolkit registers (toy_semantic_family.py), run end to end on injected backends (offline; the fixtures' colour
decoders stand in for the models), and the optional hooks (toy_hooked_family.py: a production load end to end on
numpy-only backends)."""
from dataclasses import asdict, dataclass, replace
import hashlib
import importlib
import importlib.metadata
import json
import os
from pathlib import Path
import re
import sys

import numpy as np
import pytest

from analytic_depth import DECLARED_ROBOT, depth_frames
from semantic_fixtures import (COLOUR_LABELS, QUERIES, QUERY_COLOURS, SEGMENTATION_LABELS, fake_backends,
                               render_street, semantic_config)
from test_semantics import PERSON, rgb_frames
from mapnav_toolkit import semantic_families
from mapnav_toolkit.perception import CalibratedDepthProvider, RobotGeometry, SemanticDepthProvider
from mapnav_toolkit.runtime import ContractError, Ledger, PerceptionCapabilityError
from mapnav_toolkit.semantic_families import (DETECTION_ROLE, PREPROCESSING_KEYS, SEGMENTATION_ROLE, FamilyRuntime,
                                              ModelFamily, PerceptionInferenceError)
from mapnav_toolkit.semantic_families.owlvit import TransformersOwlViT
from mapnav_toolkit.semantic_families.segformer import TransformersSegmentation
from mapnav_toolkit.semantics import SemanticConfig, load_semantic_perception

GEOMETRY = RobotGeometry(**DECLARED_ROBOT)
# The fixture configuration's provenance, as the toolkit recorded it before the families had a registry (runs
# record it: a built-in family must leave it byte-identical).
FIXTURE_PROVENANCE_SHA256 = "0c45129ec0a5a3ba9c355be8a5319ec01d919a173b7f997f15c3b604728ce8dd"
ROLE_KEYS = {"segmentation": {"role", "name", "architecture", "manifest_sha256", "files", "classes", "label_map",
                              "minimum_probability", "preprocessing"},
             "detection": {"role", "name", "architecture", "manifest_sha256", "files", "queries", "minimum_score",
                           "nms_iou", "maximum_objects", "preprocessing"}}


@pytest.fixture
def toy_family(monkeypatch):
    """The toy family module imported afresh into a copy of the registry; the registry is restored afterwards."""
    monkeypatch.setattr(semantic_families, "_REGISTRY", semantic_families.registry())
    monkeypatch.delitem(sys.modules, "toy_semantic_family", raising=False)
    return importlib.import_module("toy_semantic_family")


@pytest.fixture
def isolated_registry(monkeypatch):
    monkeypatch.setattr(semantic_families, "_REGISTRY", semantic_families.registry())


def declare(config, key, name, model_type, model_class, processor):
    """The fixture model of ``config[key]`` declared as a model of family ``name``: its metadata and a processor
    config that names only the processor type (the family's defaults give the rest)."""
    directory = Path(config[key]["model_dir"])
    metadata = json.loads((directory / "config.json").read_text())
    metadata.update(model_type=model_type, architectures=[model_class])
    (directory / "config.json").write_text(json.dumps(metadata))
    (directory / "preprocessor_config.json").write_text(json.dumps({"image_processor_type": processor}))
    for filename in ("config.json", "preprocessor_config.json"):
        config[key]["files_sha256"][filename] = hashlib.sha256((directory / filename).read_bytes()).hexdigest()
    config[key].update(architecture=name, name=f"{name}@fixture")
    return config


def toy_config(root, toy, *, segmenter=True, detector=True):
    config = semantic_config(root)
    if segmenter:
        declare(config, "segmentation", toy.SEGMENTER, toy.SEGMENTER_TYPE, toy.SEGMENTER_CLASS,
                toy.SEGMENTER_PROCESSOR)
    if detector:
        declare(config, "detection", toy.DETECTOR, toy.DETECTOR_TYPE, toy.DETECTOR_CLASS, toy.DETECTOR_PROCESSOR)
    return config


def toy_backends(calls, *, segmenter=True, detector=True):
    """The fixture's colour decoders with their outputs in the toy families' raw forms."""
    fakes = fake_backends(calls)

    def segmentation(asset, device):
        model = fakes["ground_segmentation"](asset, device)
        return lambda pixels: np.moveaxis(model(pixels), 1, -1)

    def detection(asset, device, queries):
        model = fakes["object_detection"](asset, device, queries)

        def run(pixels):
            logits, boxes = model(pixels)
            logits = logits[0].astype("float64")
            best = logits.argmax(axis=1)
            scores = 1.0 / (1.0 + np.exp(-logits[np.arange(len(best)), best]))
            return [{"query": int(q), "score": float(s),
                     "corners": (float(cx) - float(w) / 2, float(cy) - float(h) / 2,
                                 float(cx) + float(w) / 2, float(cy) + float(h) / 2)}
                    for q, s, (cx, cy, w, h) in zip(best, scores, boxes[0].astype("float64"))]
        return run
    return {"ground_segmentation": segmentation if segmenter else fakes["ground_segmentation"],
            "object_detection": detection if detector else fakes["object_detection"]}


def measure(perception, raw):
    ledger = Ledger()
    provider = SemanticDepthProvider(CalibratedDepthProvider(GEOMETRY, depth_no_return="nothing_hit"), perception)
    return provider.measure("current", depth_frames(raw), rgb_frames=rgb_frames(raw), accounting=ledger), ledger


def family(**changes):
    """A complete test family (registrable by this module) with ``changes``."""
    values = dict(role=SEGMENTATION_ROLE, name="test_family", model_type="test_family", model_classes=("TestModel",),
                  processors=frozenset({"TestImageProcessor"}),
                  preprocessing_defaults=dict.fromkeys(PREPROCESSING_KEYS), source="test-only", module=__name__,
                  backend=lambda asset, device: None, decode=lambda output, n, frame: output)
    return ModelFamily(**(values | changes))


# -- the registry ---------------------------------------------------------------------------------------------------


def test_the_built_in_families_are_registered_for_their_roles():
    families = semantic_families.registry()
    assert {role: sorted(rows) for role, rows in families.items()} == {
        SEGMENTATION_ROLE: ["segformer"], DETECTION_ROLE: ["grounding_dino", "owlv2", "owlvit"]}
    segformer, owlvit = families[SEGMENTATION_ROLE]["segformer"], families[DETECTION_ROLE]["owlvit"]
    assert semantic_families.get(SEGMENTATION_ROLE, "segformer") is segformer
    assert semantic_families.get(DETECTION_ROLE, "owlvit") is owlvit
    assert (segformer.model_type, segformer.model_classes) == ("segformer", ("SegformerForSemanticSegmentation",))
    assert (owlvit.model_type, owlvit.model_classes) == ("owlvit", ("OwlViTForObjectDetection",))
    assert segformer.backend is TransformersSegmentation and owlvit.backend is TransformersOwlViT
    assert all(semantic_families.is_built_in(f) and f.module.startswith("mapnav_toolkit.semantic_families.")
               for rows in families.values() for f in rows.values())
    assert (segformer.metadata, segformer.preparation, segformer.runtime) == (None, None, None)   # no hooks: the
    assert (owlvit.metadata, owlvit.preparation, owlvit.runtime) == (None, None, None)            # records as before
    families[SEGMENTATION_ROLE].clear()                         # a copy: the registry is unchanged
    assert semantic_families.get(SEGMENTATION_ROLE, "segformer") is segformer


DETECTORS = "['grounding_dino', 'owlv2', 'owlvit']"


@pytest.mark.parametrize("role, name, registered", [
    (DETECTION_ROLE, "segformer", DETECTORS), (SEGMENTATION_ROLE, "owlvit", "['segformer']"),
    (SEGMENTATION_ROLE, "mask2former", "['segformer']"), (DETECTION_ROLE, None, DETECTORS),
    (DETECTION_ROLE, ["owlvit"], DETECTORS)])
def test_an_unknown_family_is_refused_naming_the_registered_ones(tmp_path, role, name, registered):
    with pytest.raises(ContractError) as refused:
        semantic_families.get(role, name)
    assert str(refused.value) == f"{role} model family {name!r} is not registered (registered: {registered})"
    config = semantic_config(tmp_path)
    config["segmentation" if role == SEGMENTATION_ROLE else "detection"]["architecture"] = name
    with pytest.raises(ContractError, match=re.escape(f"not registered (registered: {registered})")):
        SemanticConfig.from_mapping(config)
    with pytest.raises(ContractError, match="unsupported perception model role"):
        semantic_families.get("depth_estimation", "segformer")


def test_registration_refuses_a_taken_name_and_an_incomplete_family(isolated_registry):
    before = semantic_families.registry()
    for changes, problem in (
            ({"name": "segformer"}, "a ground_segmentation family named 'segformer' is already registered"),
            ({"role": "depth"}, "role 'depth' is not one of"),
            ({"name": " padded "}, "a name without surrounding blanks"),
            ({"model_type": ""}, "its model_type"),
            ({"source": " "}, "its source"),
            ({"model_classes": "TestModel"}, "model_classes must be a tuple"),
            ({"model_classes": ()}, "model_classes must be a tuple"),
            ({"processors": "TestImageProcessor"}, "processors must name"),
            ({"processors": frozenset({""})}, "processors must name"),
            ({"preprocessing_defaults": {"size": None}}, "preprocessing_defaults must give exactly"),
            ({"backend": None}, "backend must be callable"),
            ({"decode": "decode"}, "decode must be callable"),
            ({"module": "no_such_module"}, "module 'no_such_module' is not an imported module")):
        with pytest.raises(ContractError, match="refused: .*" + problem):
            semantic_families.register(family(**changes))
    with pytest.raises(ContractError, match="is not a ModelFamily"):
        semantic_families.register({"role": SEGMENTATION_ROLE, "name": "x"})
    assert {r: list(rows) for r, rows in semantic_families.registry().items()} == {
        r: list(rows) for r, rows in before.items()}
    registered = semantic_families.register(family())
    assert semantic_families.get(SEGMENTATION_ROLE, "test_family") is registered
    assert not semantic_families.is_built_in(registered)
    detector = semantic_families.register(family(role=DETECTION_ROLE))       # the same name for another role
    assert semantic_families.get(DETECTION_ROLE, "test_family") is detector
    with pytest.raises(ContractError, match="already registered"):
        semantic_families.register(family())


# -- built-in provenance --------------------------------------------------------------------------------------------


def test_a_built_in_familys_provenance_stays_as_runs_recorded_it(tmp_path):
    perception = load_semantic_perception(semantic_config(tmp_path), geometry=GEOMETRY, backends=fake_backends())
    assert perception.provenance_sha256 == FIXTURE_PROVENANCE_SHA256
    assert {key: set(perception.provenance[key]) for key in ROLE_KEYS} == ROLE_KEYS
    assert set(perception.provenance) == {"vocabulary", "device", "backend", "segmentation", "detection",
                                          "limitation"}


# -- a family from another module -----------------------------------------------------------------------------------


def test_a_family_registered_by_another_module_runs_end_to_end_on_injected_backends(tmp_path, toy_family):
    raw, _ = render_street(boxes=(PERSON,))
    reference_calls, toy_calls = [], []
    reference = load_semantic_perception(semantic_config(tmp_path / "builtin"), geometry=GEOMETRY,
                                         backends=fake_backends(reference_calls))
    toy = load_semantic_perception(toy_config(tmp_path / "toy", toy_family), geometry=GEOMETRY,
                                   backends=toy_backends(toy_calls))
    assert {role: f.name for role, f in toy.families.items()} == {SEGMENTATION_ROLE: "toy_segmenter",
                                                                  DETECTION_ROLE: "toy_detector"}
    # The family's defaults give what the model's processor config leaves out: the same pixels as the fixture's.
    assert asdict(toy.segmentation_input) == asdict(reference.segmentation_input)
    assert asdict(toy.detection_input) == asdict(reference.detection_input)
    expected, _ = measure(reference, raw)
    result, ledger = measure(toy, raw)
    assert toy_calls == reference_calls and len(toy_calls) == 8
    # Other raw outputs, the same generic forms: the same record.
    assert result.semantics.objects and result.semantics.objects[0].category == "person"
    assert (result.semantics.frames, result.semantics.corridors, result.semantics.underfoot,
            result.semantics.objects) == (expected.semantics.frames, expected.semantics.corridors,
                                          expected.semantics.underfoot, expected.semantics.objects)
    assert ledger.summary()["perception"]["inferences"] == 8 and ledger.summary()["perception"]["failures"] == 0
    # The provenance names the family's module and its file's sha256; the rest is the shared record.
    module = {"name": "toy_semantic_family",
              "sha256": hashlib.sha256(Path(toy_family.__file__).read_bytes()).hexdigest()}
    for key in ROLE_KEYS:
        assert toy.provenance[key]["family_module"] == module
        assert set(toy.provenance[key]) == ROLE_KEYS[key] | {"family_module"}
        assert "family_module" not in reference.provenance[key]
    assert toy.provenance["segmentation"]["architecture"] == "toy_segmenter"
    assert toy.provenance_sha256 == result.semantics.provenance_sha256 != reference.provenance_sha256


@pytest.mark.parametrize("segmenter", [True, False], ids=["toy_segmenter_builtin_detector",
                                                          "builtin_segmenter_toy_detector"])
def test_only_the_role_of_a_family_from_another_module_names_it(tmp_path, toy_family, segmenter):
    config = toy_config(tmp_path, toy_family, segmenter=segmenter, detector=not segmenter)
    perception = load_semantic_perception(config, geometry=GEOMETRY, backends=toy_backends(
        [], segmenter=segmenter, detector=not segmenter))
    toy_key, builtin_key = ("segmentation", "detection") if segmenter else ("detection", "segmentation")
    assert perception.provenance[toy_key]["family_module"]["name"] == "toy_semantic_family"
    assert set(perception.provenance[builtin_key]) == ROLE_KEYS[builtin_key]
    reference = load_semantic_perception(semantic_config(tmp_path / "builtin"), geometry=GEOMETRY,
                                         backends=fake_backends())
    assert perception.provenance[builtin_key] == reference.provenance[builtin_key]


def test_a_model_must_declare_its_familys_metadata_and_processor(tmp_path, toy_family):
    config = toy_config(tmp_path, toy_family)
    config["segmentation"]["architecture"] = "segformer"                    # a toy model under the built-in
    with pytest.raises(PerceptionCapabilityError, match="model_type 'toy_segmenter', not the segformer family"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=toy_backends([]))
    config = toy_config(tmp_path / "b", toy_family)
    config["detection"]["architecture"] = "owlvit"
    with pytest.raises(PerceptionCapabilityError, match="model_type 'toy-detector', not the owlvit family"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=toy_backends([]))
    config = declare(semantic_config(tmp_path / "g"), "detection", toy_family.DETECTOR, toy_family.DETECTOR,
                     toy_family.DETECTOR_CLASS, toy_family.DETECTOR_PROCESSOR)   # the family's name, not its type
    with pytest.raises(PerceptionCapabilityError, match="model_type 'toy_detector', not the toy_detector family"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=toy_backends([]))
    config = semantic_config(tmp_path / "c")                               # a SegFormer model under the toy family
    config["segmentation"]["architecture"] = toy_family.SEGMENTER
    with pytest.raises(PerceptionCapabilityError, match="not the toy_segmenter family"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=toy_backends([]))
    config = declare(semantic_config(tmp_path / "d"), "segmentation", toy_family.SEGMENTER, toy_family.SEGMENTER_TYPE,
                     "SegformerForSemanticSegmentation", toy_family.SEGMENTER_PROCESSOR)
    with pytest.raises(PerceptionCapabilityError, match=r"architectures \['ToySegmenterForSegmentation'\]"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=toy_backends([]))
    config = declare(semantic_config(tmp_path / "e"), "detection", toy_family.DETECTOR, toy_family.DETECTOR_TYPE,
                     toy_family.DETECTOR_CLASS, "OwlViTImageProcessor")
    with pytest.raises(PerceptionCapabilityError, match="not the documented toy_detector processor"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=toy_backends([]))
    with pytest.raises(PerceptionCapabilityError, match="only on injected backends"):
        load_semantic_perception(toy_config(tmp_path / "f", toy_family), geometry=GEOMETRY)


# -- the generic forms ----------------------------------------------------------------------------------------------


def _seg(n):
    return np.zeros((n, 2, 2))


@pytest.mark.parametrize("role, decoded", [
    (SEGMENTATION_ROLE, lambda n: np.zeros((n + 1, 2, 2))),
    (SEGMENTATION_ROLE, lambda n: np.zeros((n, 0, 2))),
    (SEGMENTATION_ROLE, lambda n: np.full((n, 2, 2), np.nan)),
    (SEGMENTATION_ROLE, lambda n: np.zeros((1, n, 2, 2))),
    (SEGMENTATION_ROLE, lambda n: _seg(n).tolist()),
    (DETECTION_ROLE, lambda q: [np.zeros(1, int), np.ones(1), np.ones((1, 4))]),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.ones(1))),
    (DETECTION_ROLE, lambda q: (np.full(1, q), np.ones(1), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.full(1, -1), np.ones(1), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1), np.ones(1), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, bool), np.ones(1), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.full(1, 1.5), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.full(1, -0.1), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.full(1, np.nan), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.array(["0.5"]), np.ones((1, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(2, int), np.ones(1), np.ones((2, 4)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.ones(1), np.ones((1, 3)))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.ones(1), np.array([[5.0, 0.0, 4.0, 1.0]]))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.ones(1), np.array([[0.0, 5.0, 1.0, 4.0]]))),
    (DETECTION_ROLE, lambda q: (np.zeros(1, int), np.ones(1), np.array([[0.0, 0.0, np.inf, 1.0]]))),
], ids=["classes_extra", "rows_empty", "logits_nan", "batch_axis_kept", "not_an_array", "detections_list",
        "detections_pair", "query_past_the_last", "query_negative", "query_float", "query_bool", "score_above_one",
        "score_negative", "score_nan", "score_text", "lengths_differ", "box_three_values", "box_x_reversed",
        "box_y_reversed", "box_infinite"])
def test_a_decoded_output_outside_the_generic_form_is_one_failed_inference(tmp_path, role, decoded):
    perception = load_semantic_perception(semantic_config(tmp_path), geometry=GEOMETRY, backends=fake_backends())
    count = len(perception.class_names) if role == SEGMENTATION_ROLE else len(perception.config.queries)
    perception.families[role] = replace(perception.families[role], decode=lambda output, n, frame: decoded(count))
    ledger = Ledger()
    provider = SemanticDepthProvider(CalibratedDepthProvider(GEOMETRY, depth_no_return="nothing_hit"), perception)
    raw = render_street(boxes=(PERSON,))[0]
    with pytest.raises(PerceptionInferenceError, match=f"{role} inference failed during output_validation") as failed:
        provider.measure("current", depth_frames(raw), rgb_frames=rgb_frames(raw), accounting=ledger)
    # Refused by the shared check of the generic form, not by a later step.
    assert isinstance(failed.value.__cause__, PerceptionInferenceError)
    assert str(failed.value.__cause__) == ("segmentation output does not match the declared classes"
                                           if role == SEGMENTATION_ROLE else
                                           "decoded detections must be (query, score, box)"
                                           if not isinstance(decoded(count), tuple) or len(decoded(count)) != 3 else
                                           "decoded detections do not match the configured queries")
    summary = ledger.summary()["perception"]
    assert (summary["failures"], summary["inferences"]) == (1, 1 if role == SEGMENTATION_ROLE else 2)


def test_decoded_detections_may_be_empty_and_extend_past_the_frame(tmp_path):
    perception = load_semantic_perception(semantic_config(tmp_path), geometry=GEOMETRY, backends=fake_backends())
    owlvit = perception.families[DETECTION_ROLE]
    perception.families[DETECTION_ROLE] = replace(owlvit, decode=lambda output, n, frame: (
        np.zeros(0, int), np.zeros(0), np.zeros((0, 4))))
    result, ledger = measure(perception, render_street(boxes=(PERSON,))[0])
    assert result.semantics.objects == () and ledger.summary()["perception"]["failures"] == 0
    perception.families[DETECTION_ROLE] = replace(owlvit, decode=lambda output, n, frame: (
        np.zeros(1, int), np.ones(1), np.array([[-50.0, -50.0, frame[1] + 50.0, frame[0] + 50.0]])))
    result, _ = measure(perception, render_street(boxes=(PERSON,))[0])
    assert {o.category for o in result.semantics.objects} == {"person"} and len(result.semantics.objects) == 4


# -- the optional hooks: metadata, preparation, runtime -------------------------------------------------------------


@pytest.fixture
def hooked_family(monkeypatch):
    """toy_hooked_family imported afresh into a copy of the registry, its call log empty and the environment
    variable its backends set restored afterwards."""
    monkeypatch.setattr(semantic_families, "_REGISTRY", semantic_families.registry())
    monkeypatch.delitem(sys.modules, "toy_hooked_family", raising=False)
    monkeypatch.setenv("MAPNAV_TOY_FAMILY_MODE", "restored after the test")
    monkeypatch.delenv("MAPNAV_TOY_FAMILY_MODE")
    toy = importlib.import_module("toy_hooked_family")
    toy.CALLS.clear()
    return toy


def hooked_config(root, toy, *, seg_stride=4, det_stride=2, seg_family=None, det_family=None):
    """The fixture configuration (label map, queries, thresholds) with two toy colour-table models whose folders
    hold only toy_model.json: the segmenter's classes and colours are the fixture model's, the detector's colours
    those of the fixture's person and wall."""
    config = semantic_config(root)
    colour_of = {label: list(colour) for colour, label in COLOUR_LABELS.items()}
    declared = {"segmentation": {"family": seg_family or toy.SEGMENTER, "stride": seg_stride,
                                 "classes": list(SEGMENTATION_LABELS),
                                 "colours": [colour_of[label] for label in SEGMENTATION_LABELS]},
                "detection": {"family": det_family or toy.DETECTOR, "stride": det_stride,
                              "query_colours": {QUERIES[index]["text"]: list(colour)
                                                for colour, index in QUERY_COLOURS.items()}}}
    for key, name in (("segmentation", toy.SEGMENTER), ("detection", toy.DETECTOR)):
        directory = root / f"hooked_{key}"
        directory.mkdir(parents=True)
        (directory / toy.MODEL_FILE).write_text(json.dumps(declared[key]))
        config[key].update(name=f"{name}@fixture", architecture=name, model_dir=str(directory.resolve()),
                           files_sha256={toy.MODEL_FILE: hashlib.sha256(
                               (directory / toy.MODEL_FILE).read_bytes()).hexdigest()})
    return config


def test_a_family_with_every_hook_runs_end_to_end_on_its_production_backends(tmp_path, hooked_family):
    """No injected backends: the shared code reads each model through its family's metadata hook (the folders have no
    config.json), prepares each frame with its family's preparation (no preprocessor_config.json; the backends get
    the preparation's tuple), checks the pinned runtime before the backends load and the environment after, and
    records all three."""
    toy = hooked_family
    config = hooked_config(tmp_path, toy)
    assert sorted(p.name for p in Path(config["segmentation"]["model_dir"]).iterdir()) == ["toy_model.json"]
    perception = load_semantic_perception(config, geometry=GEOMETRY)
    assert perception.class_names == SEGMENTATION_LABELS                 # from toy_model.json, through the hook
    assert (perception.segmentation_input, perception.detection_input) == (toy.StridePreparation(4),
                                                                           toy.StridePreparation(2))
    assert os.environ["MAPNAV_TOY_FAMILY_MODE"] == "offline"
    runtime = {"label": "toy_numpy_local_files_only", "packages": {"numpy": importlib.metadata.version("numpy")},
               "environment": {"MAPNAV_TOY_FAMILY_MODE": "offline"}}
    assert perception.provenance["backend"] == "toy_numpy_local_files_only"
    for key, stride in (("segmentation", 4), ("detection", 2)):
        assert set(perception.provenance[key]) == ROLE_KEYS[key] | {"family_module", "runtime"}
        assert perception.provenance[key]["preprocessing"] == {"stride": stride}
        assert perception.provenance[key]["runtime"] == runtime
    raw = render_street(boxes=(PERSON,))[0]
    result, ledger = measure(perception, raw)
    frames = rgb_frames(raw)
    expected = []
    for frame in frames:                     # the backends got exactly what the preparation returns, frame by frame
        for role, prepare in ((SEGMENTATION_ROLE, perception.segmentation_input),
                              (DETECTION_ROLE, perception.detection_input)):
            (pixels, mask), shape = prepare(frame.rgb_png)
            assert shape == (frame.calibration.height, frame.calibration.width)
            expected.append((role, pixels.shape, "uint8", mask.shape, "bool"))
    assert toy.CALLS == expected and len(expected) == 8
    assert ledger.summary()["perception"]["inferences"] == 8 and ledger.summary()["perception"]["failures"] == 0
    semantics = result.semantics
    ahead, right, left = (semantics.corridor(b, 4.0) for b in (0, 90, -90))
    assert ahead.pedestrian_surface > 0 and ahead.vehicle_roadway == ahead.vegetation_or_soil == 0
    assert right.vehicle_roadway > right.pedestrian_surface and left.vegetation_or_soil > left.pedestrian_surface
    (person,) = semantics.objects                         # boxes from input pixels, scaled by the input's size
    assert person.category == "person" and person.confidence == 0.9
    assert 2.4 <= person.range_m <= 2.65 and -20 < person.bearing_deg < -10
    assert semantics.provenance_sha256 == perception.provenance_sha256


def test_a_production_runtime_is_checked_before_its_backend_loads(tmp_path, hooked_family):
    """A pin the installed packages do not meet refuses the load before any backend is made, naming every
    difference; injected backends use no library, so their pins are not checked (the record still names them)."""
    toy = hooked_family
    family = semantic_families.get(DETECTION_ROLE, toy.DETECTOR)
    installed = importlib.metadata.version("numpy")
    wrong = FamilyRuntime(label="toy_numpy_local_files_only", packages=(
        ("numpy", "0.0.1"), ("no-such-distribution-for-this-test", "1.0")), environment=toy.RUNTIME.environment)
    semantic_families.register(replace(family, name="toy_hooked_pinned", runtime=wrong))
    config = hooked_config(tmp_path, toy, det_family="toy_hooked_pinned")
    config["detection"]["architecture"] = "toy_hooked_pinned"
    with pytest.raises(PerceptionCapabilityError) as refused:
        load_semantic_perception(config, geometry=GEOMETRY)
    assert str(refused.value) == ("object_detection model family 'toy_hooked_pinned' requires exactly numpy==0.0.1 "
                                  f"(installed: {installed}), no-such-distribution-for-this-test==1.0 (not installed)")
    assert "MAPNAV_TOY_FAMILY_MODE" not in os.environ and toy.CALLS == []          # no backend was made
    injected = load_semantic_perception(config, geometry=GEOMETRY, backends={
        SEGMENTATION_ROLE: toy.ColourSegmenter, DETECTION_ROLE: toy.ColourDetector})
    assert injected.provenance["backend"] == "injected"
    assert injected.provenance["detection"]["runtime"]["packages"] == {
        "numpy": "0.0.1", "no-such-distribution-for-this-test": "1.0"}


def test_a_backend_that_leaves_its_declared_environment_unset_is_refused(tmp_path, hooked_family, monkeypatch):
    """The runtime declares a variable its backend does not set: the production load is refused once the backends
    are made."""
    toy = hooked_family
    monkeypatch.delenv("MAPNAV_TOY_UNSET_MODE", raising=False)
    family = semantic_families.get(SEGMENTATION_ROLE, toy.SEGMENTER)
    runtime = replace(toy.RUNTIME, environment=(("MAPNAV_TOY_UNSET_MODE", "set by no backend"),))
    semantic_families.register(replace(family, name="toy_hooked_unset", runtime=runtime))
    config = hooked_config(tmp_path, toy, seg_family="toy_hooked_unset")
    config["segmentation"]["architecture"] = "toy_hooked_unset"
    with pytest.raises(PerceptionCapabilityError, match=re.escape(
            "ground_segmentation model family 'toy_hooked_unset': its backend did not set "
            "['MAPNAV_TOY_UNSET_MODE'] as its runtime declares")):
        load_semantic_perception(config, geometry=GEOMETRY)


@dataclass
class MutablePreparation:                            # a dataclass, but not frozen
    stride: int

    def __call__(self, rgb_png):
        return None, (1, 1)


@pytest.mark.parametrize("change, message", [
    ({"metadata": lambda directory, family: ["not", "a", "mapping"]}, "its metadata check must return a mapping"),
    ({"preparation": lambda directory, family: (lambda png: png)},
     "its preparation must return a frozen dataclass instance that prepares a frame when called"),
    ({"preparation": lambda directory, family: MutablePreparation(1)},
     "its preparation must return a frozen dataclass instance that prepares a frame when called"),
    ({"preparation": lambda directory, family: replace}, "its preparation must return a frozen dataclass"),
], ids=["metadata_not_a_mapping", "preparation_a_function", "preparation_not_frozen", "preparation_a_class"])
def test_a_hook_that_breaks_its_contract_is_refused_at_load(tmp_path, hooked_family, change, message):
    toy = hooked_family
    family = semantic_families.get(SEGMENTATION_ROLE, toy.SEGMENTER)
    semantic_families.register(replace(family, name="toy_hooked_broken", **change))
    config = hooked_config(tmp_path, toy, seg_family="toy_hooked_broken")
    config["segmentation"]["architecture"] = "toy_hooked_broken"
    with pytest.raises(PerceptionCapabilityError, match=re.escape(
            f"ground_segmentation model family 'toy_hooked_broken': {message}")):
        load_semantic_perception(config, geometry=GEOMETRY, backends={
            SEGMENTATION_ROLE: toy.ColourSegmenter, DETECTION_ROLE: toy.ColourDetector})


def test_the_hooks_refuse_what_their_family_does_not_reproduce(tmp_path, hooked_family):
    toy = hooked_family
    injected = {SEGMENTATION_ROLE: toy.ColourSegmenter, DETECTION_ROLE: toy.ColourDetector}
    with pytest.raises(PerceptionCapabilityError, match="ground_segmentation model declares family 'toy_hooked_"
                                                        "detector', not toy_hooked_segmenter"):
        load_semantic_perception(hooked_config(tmp_path / "a", toy, seg_family=toy.DETECTOR), geometry=GEOMETRY,
                                 backends=injected)
    with pytest.raises(PerceptionCapabilityError, match="toy_hooked_detector stride must be an integer in "
                                                        r"\[1, 16\], not 0"):
        load_semantic_perception(hooked_config(tmp_path / "b", toy, det_stride=0), geometry=GEOMETRY,
                                 backends=injected)
    config = semantic_config(tmp_path / "c")                     # a model of the built-in family under the toy's
    config["segmentation"]["architecture"] = toy.SEGMENTER
    with pytest.raises(PerceptionCapabilityError, match="no readable toy_model.json"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=injected)


def test_registration_with_hooks(isolated_registry):
    """With a preparation the family owns its processor and settings (processors may be empty, the defaults any
    mapping); the hooks must be callable and a runtime well formed. Families without hooks are checked as before."""
    prepared = {"preparation": lambda directory, family: None}
    semantic_families.register(family(name="prepared_a", processors=frozenset(), preprocessing_defaults={}, **prepared))
    semantic_families.register(family(name="prepared_b", preprocessing_defaults={"stride": 2}, **prepared))
    runtime = FamilyRuntime("a_label", (("numpy", "2.2.6"), ("clip", "1.0@" + "a" * 40)), (("A_VARIABLE", ""),))
    assert semantic_families.register(family(name="pinned", runtime=runtime)).runtime is runtime
    for changes, problem in (
            ({"processors": frozenset()}, "processors must name"),                     # no preparation: as before
            ({"processors": "P", **prepared}, "processors must name"),
            ({"processors": frozenset({" P"}), **prepared}, "processors must name"),
            ({"preprocessing_defaults": None, **prepared}, "preprocessing_defaults must be a mapping"),
            ({"metadata": "config.json"}, "metadata must be callable"),
            ({"preparation": 5}, "preparation must be callable"),
            ({"runtime": "transformers"}, "runtime 'transformers' is not a FamilyRuntime"),
            ({"runtime": FamilyRuntime(" x", (("numpy", "1"),))}, "runtime needs a label"),
            ({"runtime": FamilyRuntime("x", ())}, "runtime.packages must pin each distribution once"),
            ({"runtime": FamilyRuntime("x", (("numpy", "1"), ("numpy", "2")))}, "runtime.packages must pin"),
            ({"runtime": FamilyRuntime("x", (("numpy", ">=1"),))}, "runtime.packages must pin"),
            ({"runtime": FamilyRuntime("x", (("clip", "1.0@a13192f8"),))}, "runtime.packages must pin"),
            ({"runtime": FamilyRuntime("x", [("numpy", "1")])}, "runtime.packages must pin"),
            ({"runtime": FamilyRuntime("x", (("numpy", "1"),), (("A",),))}, "runtime.environment must give"),
            ({"runtime": FamilyRuntime("x", (("numpy", "1"),), (("A", "1"), ("A", "2")))}, "runtime.environment")):
        with pytest.raises(ContractError, match="refused: .*" + re.escape(problem)):
            semantic_families.register(family(name="refused_family", **changes))


def test_exact_packages_are_checked_without_importing_them(monkeypatch):
    """PEP 440 ``==``: a local label of the installed version (+cpu) is ignored when the pin has none; a pin with a
    local label, another version, a missing distribution and another VCS commit are refused, all named at once."""
    from mapnav_toolkit.semantic_families import require_packages
    versions = {"torch": "2.7.0+cpu", "transformers": "4.56.1", "clip": "1.0"}
    direct_url = {"clip": json.dumps({"url": "https://github.com/ultralytics/CLIP.git",
                                      "vcs_info": {"vcs": "git", "commit_id": "a" * 40}})}

    def version(name):
        if name not in versions:
            raise importlib.metadata.PackageNotFoundError(name)
        return versions[name]

    class Distribution:
        def __init__(self, name):
            self.name = name

        def read_text(self, filename):
            return direct_url.get(self.name) if filename == "direct_url.json" else None
    monkeypatch.setattr(importlib.metadata, "version", version)
    monkeypatch.setattr(importlib.metadata, "distribution", Distribution)
    require_packages((("torch", "2.7.0"), ("transformers", "4.56.1"), ("clip", "1.0@" + "a" * 40)), "a family")
    with pytest.raises(PerceptionCapabilityError) as refused:
        require_packages((("torch", "2.7.0+cu128"), ("transformers", "4.56"), ("scipy", "1.15.3"),
                          ("clip", "1.0@" + "b" * 40)), "a family")
    assert str(refused.value) == ("a family requires exactly torch==2.7.0+cu128 (installed: 2.7.0+cpu), "
                                  "transformers==4.56 (installed: 4.56.1), scipy==1.15.3 (not installed), "
                                  f"clip==1.0@{'b' * 40} (installed from commit {'a' * 40})")
    del direct_url["clip"]                                        # a plain install of the same version
    with pytest.raises(PerceptionCapabilityError, match=r"\(installed from commit None\)"):
        require_packages((("clip", "1.0@" + "a" * 40),), "a family")


def test_the_runtime_preflight_checks_the_modules_a_backend_names():
    with pytest.raises(PerceptionCapabilityError) as refused:
        semantic_families.require_runtime("cpu", ("numpy", "no_such_module_for_this_test"))
    assert str(refused.value).startswith("local semantics requires installed no_such_module_for_this_test;")


def test_an_installed_family_is_found_by_entry_point_and_one_named_otherwise_is_refused(isolated_registry, tmp_path,
                                                                                         monkeypatch):
    """``map2world.perception`` entry points, named ``<role>.<name>``, are installed on the registry's first use; a
    family module that registers itself when imported (as a --plugin module does) is not registered twice."""
    from mapnav_eval.extensions import PluginError
    from mapnav_eval.testing import fake_distribution
    monkeypatch.delitem(sys.modules, "toy_semantic_family", raising=False)
    monkeypatch.setattr(semantic_families._PLUGINS, "installed", None)
    group = "map2world.perception"
    fake_distribution(tmp_path / "ok", "toy-families", entry_points={group: {
        f"{SEGMENTATION_ROLE}.toy_segmenter": "toy_semantic_family:SEGMENTER_FAMILY",
        f"{DETECTION_ROLE}.toy_detector": "toy_semantic_family:DETECTOR_FAMILY"}})
    monkeypatch.syspath_prepend(str(tmp_path / "ok"))
    assert semantic_families.get(SEGMENTATION_ROLE, "toy_segmenter").module == "toy_semantic_family"
    assert "toy_detector" in semantic_families.registry()[DETECTION_ROLE]
    monkeypatch.setattr(semantic_families._PLUGINS, "installed", None)
    fake_distribution(tmp_path / "bad", "toy-misnamed", entry_points={group: {
        "toy_segmenter": "toy_semantic_family:SEGMENTER_FAMILY"}})
    monkeypatch.syspath_prepend(str(tmp_path / "bad"))
    with pytest.raises(PluginError) as exc:
        semantic_families.registry()
    assert exc.value.code == "plugin.name" and f"names itself '{SEGMENTATION_ROLE}.toy_segmenter'" in str(exc.value)
