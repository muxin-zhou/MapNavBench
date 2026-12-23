"""Learned-RGB local semantics: real pre/post-processing and fusion with injected model outputs."""
from dataclasses import replace
import hashlib
import importlib.machinery
import importlib.util
import io
import json
import sys
import types

import numpy as np
import pytest
from PIL import Image

from analytic_depth import DECLARED_ROBOT, depth_frames
from semantic_fixtures import (AMBIGUOUS, COLOUR_LABELS, LABEL_MAP, QUERIES, RARE, SEGMENTATION_LABELS, WALKWAY,
                               WALL_BOX, fake_backends, render_street, semantic_config)
from mapnav_toolkit.adapter import _frame
from mapnav_toolkit.perception import (CalibratedDepthProvider, DepthHarnessAdapter, PerceptionCapabilityError,
                                       RobotGeometry, SemanticDepthProvider)
from mapnav_toolkit.runtime import ContractError, Ledger
from mapnav_toolkit.semantics import (PerceptionInferenceError, SemanticConfig, load_semantic_perception,
                                      sample_bilinear)

GEOMETRY = RobotGeometry(**DECLARED_ROBOT)
PERSON = (2.4, 2.7, 0.6, 0.9, 0.0, 1.7)  # ahead-left, clear of the straight corridor


def rgb_frames(raw):
    from types import SimpleNamespace as NS
    return tuple(_frame(NS(camera_id=f.camera_id, t=f.t, bearing_deg=f.bearing_deg, rgb=f.rgb, depth=None,
                           intrinsics=f.intrinsics, extrinsics=f.extrinsics, odom_pose=f.odom_pose))
                 for f in raw)


def semantic_provider(tmp_path, *, calls=None, query_log=None, **kwargs):
    backends = fake_backends(calls, query_log, colour_labels=kwargs.pop("colour_labels", None),
                             fail_on=kwargs.pop("fail_on", None))
    perception = load_semantic_perception(semantic_config(tmp_path, **kwargs), geometry=GEOMETRY,
                                          backends=backends)
    return SemanticDepthProvider(CalibratedDepthProvider(GEOMETRY, depth_no_return="nothing_hit"), perception)


def measure(provider, raw, ledger=None, observation_id="current"):
    ledger = ledger or Ledger()
    return provider.measure(observation_id, depth_frames(raw), rgb_frames=rgb_frames(raw), accounting=ledger), ledger


def test_observed_ground_classes_and_objects_reach_the_typed_record(tmp_path):
    raw, _ = render_street(boxes=(PERSON,))
    perception, ledger = measure(semantic_provider(tmp_path), raw)
    semantics = perception.semantics
    assert semantics is not None
    ahead, right, left = (semantics.corridor(b, 4.0) for b in (0, 90, -90))
    assert ahead.pedestrian_surface > 0 and ahead.vehicle_roadway == ahead.vegetation_or_soil == 0
    assert right.vehicle_roadway > right.pedestrian_surface > 0
    assert left.vegetation_or_soil > left.pedestrian_surface > 0
    # The rig cannot see underfoot ground; it stays unknown, never assumed walkway.
    assert semantics.underfoot.unknown == semantics.underfoot.sample_count > 0
    (person,) = semantics.objects  # the weaker duplicate box is suppressed
    assert person.category == "person" and person.confidence == pytest.approx(1 / (1 + np.exp(-4.0)))
    assert 2.4 <= person.range_m <= 2.65 and -20 < person.bearing_deg < -10
    assert 0.2 < person.width_m < 0.6 and person.depth_points > 0
    # Moves carry exactly their corridor's composition; geometry stays separate.
    for move in (c for c in perception.candidates if c.kind == "move"):
        assert move.ground == semantics.corridor(move.bearing_deg, move.distance_m)
    corridor = next(row for row in perception.corridors if (row.bearing_deg, row.distance_m) == (0, 4.0))
    assert ahead.sample_count == corridor.ground_sample_count
    assert ahead.sample_count - ahead.unknown <= corridor.ground_observed_count
    assert [binding.camera_id for binding in semantics.frames] == [f.camera_id for f in raw]


def test_object_pixels_on_measured_ground_and_uncertain_classes_stay_unknown(tmp_path):
    def floor(x, y):  # painted regions: a wall-coloured patch, unmapped and ambiguous surfaces
        return np.where(y < -1.0, RARE, np.where(y > 1.0, AMBIGUOUS, np.where(x > 2.5, WALL_BOX, WALKWAY)))
    raw, _ = render_street(floor=floor)
    semantics = measure(semantic_provider(tmp_path), raw)[0].semantics
    right, left, ahead = semantics.corridor(90, 4.0), semantics.corridor(-90, 4.0), semantics.corridor(0, 4.0)
    for composition in (right, left):  # unmapped and low-confidence classes
        assert composition.vehicle_roadway == composition.vegetation_or_soil == 0
        assert composition.unknown > composition.pedestrian_surface
    near = semantics.corridor(0, 1.0)
    assert near.pedestrian_surface > 0 and near.unknown < near.sample_count
    # Depth says ground, the model says an object class: no ground class is assigned.
    assert ahead.unknown > near.unknown and ahead.vehicle_roadway == 0
    assert not semantics.objects or all(o.category == "barrier" for o in semantics.objects)


def test_invalid_depth_leaves_ground_unknown_and_object_range_absent(tmp_path):
    raw, _ = render_street(boxes=(PERSON,))
    front = next(frame for frame in raw if frame.camera_id.endswith("_b000"))
    front.depth[:] = np.nan
    perception, _ = measure(semantic_provider(tmp_path), raw)
    ahead = perception.semantics.corridor(0, 4.0)
    assert ahead.unknown == ahead.sample_count
    (person,) = perception.semantics.objects
    assert person.range_m is None and person.width_m is None and person.depth_points == 0
    assert -20 < person.bearing_deg < -5  # bearing of the detection ray only
    assert not any(c.kind == "move" and c.bearing_deg == 0 for c in perception.candidates)


def test_stale_or_mismatched_frames_are_rejected_before_any_inference(tmp_path):
    provider = semantic_provider(tmp_path)
    raw, _ = render_street()
    later = [replace(frame, t=frame.t + 1.0) for frame in raw]
    ledger = Ledger()
    for rgb in (rgb_frames(later), rgb_frames(raw)[:3], rgb_frames(raw) + rgb_frames(raw)[:1]):
        with pytest.raises(ContractError, match="do not match the depth capture"):
            provider.measure("current", depth_frames(raw), rgb_frames=rgb, accounting=ledger)
    assert ledger.summary()["perception"]["inferences"] == 0
    with pytest.raises(ContractError, match="ledger"):
        provider.measure("current", depth_frames(raw), rgb_frames=rgb_frames(raw), accounting=None)


def test_relabelled_model_classes_give_the_identical_record(tmp_path):
    raw, _ = render_street(boxes=(PERSON,))
    baseline = measure(semantic_provider(tmp_path / "a"), raw)[0].semantics
    rename = {name: f"class {index}" for index, name in enumerate(reversed(SEGMENTATION_LABELS))}
    permuted = tuple(rename[name] for name in reversed(SEGMENTATION_LABELS))
    relabelled = measure(semantic_provider(
        tmp_path / "b", labels=permuted, label_map={rename[k]: v for k, v in LABEL_MAP.items()},
        colour_labels={colour: rename[name] for colour, name in COLOUR_LABELS.items()}), raw)[0].semantics
    assert (relabelled.corridors, relabelled.underfoot, relabelled.objects) == (
        baseline.corridors, baseline.underfoot, baseline.objects)
    assert relabelled.provenance_sha256 != baseline.provenance_sha256


def test_models_receive_only_documented_pixel_tensors_and_the_configured_vocabulary(tmp_path):
    calls, queries = [], []
    provider = semantic_provider(tmp_path, calls=calls, query_log=queries)
    raw, _ = render_street(boxes=(PERSON,))
    perception, _ = measure(provider, raw)
    assert queries == [tuple(query["text"] for query in QUERIES)]
    assert calls == [("segmentation", (1, 3, 64, 64), "float32"), ("detection", (1, 3, 96, 96), "float32")] * 4
    # The segmentation input equals the documented SegFormer pipeline.
    png = rgb_frames(raw)[0].rgb_png
    expected = np.array(Image.open(io.BytesIO(png)).convert("RGB").resize((64, 64), resample=2, reducing_gap=None))
    expected = (expected.astype(np.float64) * (1 / 255)).astype(np.float32)
    expected = (expected - np.array([0.485, 0.456, 0.406], np.float32)) / np.array([0.229, 0.224, 0.225], np.float32)
    actual, shape = provider.semantics.segmentation_input(png)
    assert shape == (180, 320) and np.array_equal(actual, expected.transpose(2, 0, 1)[None])
    uniform = Image.new("RGB", (8, 8), (200, 200, 200))
    buffer = io.BytesIO()
    uniform.save(buffer, format="PNG")
    values, _ = provider.semantics.segmentation_input(buffer.getvalue())
    assert values[0, 0, 0, 0] == pytest.approx((200 / 255 - 0.485) / 0.229, abs=1e-6)
    # Jev sees only bounded generic enums and numbers from this record.
    jev = perception.semantics.jev_dict(maximum_objects=8)
    assert set(jev) == {"objects", "underfoot_ground", "semantic_limit"}
    assert all(set(row) == {"category", "confidence", "bearing_deg", "range_m", "width_m"} for row in jev["objects"])
    text = json.dumps(jev)
    assert "front_b" not in text and "photo" not in text and "walkway" not in text


def test_bilinear_sampling_matches_align_corners_false_upsampling():
    logits = np.arange(2 * 2 * 3, dtype=float).reshape(2, 2, 3)
    # Upsampling (2, 3) -> (4, 6): source = (dst + 0.5) * 0.5 - 0.5, clamped at 0.
    values = sample_bilinear(logits, 4, 6, np.array([0, 1, 3]), np.array([0, 2, 5]))
    assert values.shape == (3, 2)
    assert values[0, 0] == pytest.approx(logits[0, 0, 0])
    assert values[1, 0] == pytest.approx(0.75 * (0.25 * logits[0, 0, 0] + 0.75 * logits[0, 0, 1])
                                         + 0.25 * (0.25 * logits[0, 1, 0] + 0.75 * logits[0, 1, 1]))
    assert values[2, 1] == pytest.approx(logits[1, 1, 2])


def test_every_perception_inference_is_charged_with_frame_identity_and_null_usage(tmp_path):
    raw, _ = render_street(boxes=(PERSON,))
    ledger = Ledger()
    provider = semantic_provider(tmp_path)
    measure(provider, raw, ledger)
    summary = ledger.summary()["perception"]
    assert (summary["inferences"], summary["failures"], summary["pending"]) == (8, 0, 0)
    rows = summary["by_model"]
    assert {row["role"]: row["calls"] for row in rows.values()} == {"ground_segmentation": 4, "object_detection": 4}
    assert all(row["elapsed_s"] is not None and row["cost_usd"] is None and row["input_tokens"] is None
               for row in rows.values())
    completed = [e["data"]["record"] for e in ledger.events if e["kind"] == "perception_inference_completed"]
    frames = {frame.camera_id: frame for frame in rgb_frames(raw)}
    assert len(completed) == 8 and all(
        record["rgb_sha256"] == frames[record["camera_id"]].sha256 and record["error"] is None
        and record["frame_t_s"] == frames[record["camera_id"]].t_s for record in completed)
    assert ledger.summary()["counts"]["model_calls"] == 0  # local inference is not a paid model call


def test_failed_inference_is_charged_and_never_replaced_by_depth_only_perception(tmp_path):
    raw, _ = render_street()
    ledger = Ledger()
    provider = semantic_provider(tmp_path, fail_on=3)
    with pytest.raises(PerceptionInferenceError, match="ground_segmentation"):
        measure(provider, raw, ledger)
    summary = ledger.summary()["perception"]
    assert (summary["inferences"], summary["failures"], summary["pending"]) == (3, 1, 0)
    failed = [e["data"]["record"] for e in ledger.events
              if e["kind"] == "perception_inference_completed" and e["data"]["record"]["error"]]
    assert failed[0]["error"] == {"type": "RuntimeError", "phase": "model_call"}
    assert failed[0]["camera_id"] == raw[1].camera_id and "model_elapsed_s" not in failed[0]
    # Through the adapter the capture stays recorded but unusable.
    from test_perception_geometry import StaticRig
    adapter = DepthHarnessAdapter(StaticRig(raw), ledger, geometry=GEOMETRY,
                                  provider=semantic_provider(tmp_path / "again", fail_on=1))
    assert adapter.method_profile == "jev_measured_local"
    with pytest.raises(PerceptionInferenceError):
        adapter.capture()
    assert any(e["kind"] == "local_perception_failed" for e in ledger.events)
    assert not any(e["kind"] == "local_perception" for e in ledger.events)


def test_primary_adapter_produces_semantic_perception_and_records_provenance(tmp_path):
    from test_perception_geometry import StaticRig
    raw, _ = render_street(boxes=(PERSON,))
    ledger = Ledger(record_dir=tmp_path / "records")
    adapter = DepthHarnessAdapter(StaticRig(raw), ledger, geometry=GEOMETRY,
                                  provider=semantic_provider(tmp_path / "models"))
    observation = adapter.capture()
    local = adapter.perception(observation.id)
    assert local.semantics.observation_id == observation.id
    assert [b.rgb_sha256 for b in local.semantics.frames] == [f.sha256 for f in observation.frames]
    enabled = next(e["data"] for e in ledger.events if e["kind"] == "sensor_profile_enabled")
    assert enabled["profile"] == "jev_measured_local"
    semantics = enabled["provider_provenance"]["semantics"]
    assert semantics["segmentation"]["label_map"] and semantics["detection"]["queries"]
    assert semantics["backend"] == "injected" and len(semantics["segmentation"]["manifest_sha256"]) == 64
    assert ledger.summary()["perception"]["inferences"] == 8


def test_preflight_rejects_invalid_assets_metadata_configuration_and_runtime(tmp_path):
    config = semantic_config(tmp_path)
    backends = fake_backends()
    assert load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    seg_dir = tmp_path / "segmentation"
    (seg_dir / "model.safetensors").write_bytes(b"altered weights")
    with pytest.raises(PerceptionCapabilityError, match="fingerprint"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    config = semantic_config(tmp_path)
    (seg_dir / "extra.bin").write_bytes(b"undeclared")
    with pytest.raises(PerceptionCapabilityError, match="undeclared"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    (seg_dir / "extra.bin").unlink()
    (seg_dir / "model.safetensors").unlink()
    with pytest.raises(PerceptionCapabilityError, match="missing"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    config = semantic_config(tmp_path, label_map=LABEL_MAP | {"crosswalk": "pedestrian_crossing"})
    with pytest.raises(PerceptionCapabilityError, match="not model classes"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    config = semantic_config(tmp_path)
    for mutate, error in (
            (lambda c: c["segmentation"].update(label_map={"sky": "sidewalk_default"}), "label_map"),
            (lambda c: c["detection"].update(architecture="segformer"), "owlvit"),
            (lambda c: c["segmentation"].update(model_dir="relative/model"), "absolute"),
            (lambda c: c.update(device="gpu"), "device"),
            (lambda c: c["detection"].update(queries=[{"text": "a photo", "category": "named place"}]), "category"),
            (lambda c: c["detection"].update(minimum_score=0), "thresholds"),
            (lambda c: c.update(fallback="depth_only"), "exactly")):
        broken = json.loads(json.dumps(config))
        mutate(broken)
        with pytest.raises(ContractError, match=error):
            SemanticConfig.from_mapping(broken)
    processor = tmp_path / "detection" / "preprocessor_config.json"
    for content in ({"image_processor_type": "Owlv2ImageProcessor"}, {"do_pad": True},
                    {"size": {"shortest_edge": 768}}):
        config = semantic_config(tmp_path)
        processor.write_text(json.dumps(content))
        config["detection"]["files_sha256"]["preprocessor_config.json"] = hashlib.sha256(
            processor.read_bytes()).hexdigest()
        with pytest.raises(PerceptionCapabilityError):
            load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    with pytest.raises(ContractError, match="must cover segmentation and detection"):
        load_semantic_perception(semantic_config(tmp_path), geometry=GEOMETRY,
                                 backends={"ground_segmentation": backends["ground_segmentation"]})
    if importlib.util.find_spec("torch") is None:
        with pytest.raises(PerceptionCapabilityError, match="torch"):
            load_semantic_perception(semantic_config(tmp_path), geometry=GEOMETRY)


def test_production_backends_use_local_files_only_and_inference_mode(tmp_path, monkeypatch):
    """Integration code against stand-in torch/transformers modules (no real libraries here): what the backends
    load, what they feed the models and which outputs they hand on."""
    log, seen = [], []

    class Tensor:
        def __init__(self, array):
            self.array = np.asarray(array)

        def to(self, device):
            log.append(("tensor_to", str(device)))
            return self

        def detach(self):
            return self

        def float(self):
            return Tensor(self.array.astype(np.float32))

        def cpu(self):
            return self

        def numpy(self):
            return self.array

    class Model:
        def __init__(self, kind):
            self.kind = kind

        def to(self, device):
            log.append((self.kind, "to", str(device)))
            return self

        def eval(self):
            log.append((self.kind, "eval"))
            return self

        def __call__(self, **inputs):
            log.append((self.kind, "call", tuple(sorted(inputs))))
            seen.append((self.kind, {name: tensor.array for name, tensor in inputs.items()}))
            if self.kind == "segmentation":   # every pixel confidently a paved walkway
                logits = np.zeros((1, len(SEGMENTATION_LABELS), 16, 16))
                logits[0, SEGMENTATION_LABELS.index("paved walkway")] = 8.0
                return types.SimpleNamespace(logits=Tensor(logits), pred_boxes=Tensor(np.full((1, 4, 4), 0.5)))
            logits = np.full((1, 4, len(QUERIES)), -9.0)
            logits[0, 1, 0] = 3.0             # one person, left of the image centre
            boxes = np.full((1, 4, 4), 0.5)
            boxes[0, 1] = (0.3, 0.6, 0.2, 0.5)
            return types.SimpleNamespace(logits=Tensor(logits), pred_boxes=Tensor(boxes),
                                         class_embeds=Tensor(np.zeros((1, 4, 8))))

    def pretrained(kind):
        def load(path, **options):
            log.append((kind, "from_pretrained", path, options))
            return Model(kind)
        return load

    def tokenizer(texts, **options):
        log.append(("tokenize", tuple(texts), options))
        return {"input_ids": np.arange(len(texts) * 16, dtype=np.int64).reshape(len(texts), 16),
                "attention_mask": np.ones((len(texts), 16), np.int64)}

    class InferenceMode:
        def __enter__(self):
            log.append(("inference_mode",))

        def __exit__(self, *args):
            return False

    torch = types.ModuleType("torch")
    torch.__spec__ = importlib.machinery.ModuleSpec("torch", None)
    torch.device = lambda name: f"device:{name}"
    torch.from_numpy = Tensor
    torch.inference_mode = InferenceMode
    torch.cuda = types.SimpleNamespace(is_available=lambda: False, device_count=lambda: 0)
    torch.backends = types.SimpleNamespace(mps=types.SimpleNamespace(is_available=lambda: False))
    transformers = types.ModuleType("transformers")
    transformers.__spec__ = importlib.machinery.ModuleSpec("transformers", None)
    transformers.SegformerForSemanticSegmentation = types.SimpleNamespace(from_pretrained=pretrained("segmentation"))
    transformers.OwlViTForObjectDetection = types.SimpleNamespace(from_pretrained=pretrained("detection"))
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda path, **options: log.append(("tokenizer", path, options)) or tokenizer)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    config = semantic_config(tmp_path)
    perception = load_semantic_perception(config, geometry=GEOMETRY)
    assert perception.provenance["backend"] == "transformers_local_files_only"
    # The production provenance of the fixture configuration, as runs record it.
    assert perception.provenance_sha256 == "71555595812c361d7641e2bb98c183de88be769f23380708eab756ad8f672553"
    assert ("segmentation", "from_pretrained", config["segmentation"]["model_dir"], {"local_files_only": True}) in log
    assert ("detection", "from_pretrained", config["detection"]["model_dir"], {"local_files_only": True}) in log
    assert ("tokenizer", config["detection"]["model_dir"], {"local_files_only": True}) in log
    assert ("tokenize", tuple(q["text"] for q in QUERIES), {"padding": "max_length", "return_tensors": "np"}) in log
    assert ("segmentation", "eval") in log and ("detection", "eval") in log
    raw, _ = render_street()
    provider = SemanticDepthProvider(CalibratedDepthProvider(GEOMETRY, depth_no_return="nothing_hit"), perception)
    result, _ = measure(provider, raw)
    assert ("segmentation", "call", ("pixel_values",)) in log
    assert ("detection", "call", ("attention_mask", "input_ids", "pixel_values")) in log
    # The models receive exactly the preprocessed frames and the tokenized queries.
    png = rgb_frames(raw)[0].rgb_png
    assert [kind for kind, _ in seen] == ["segmentation", "detection"] * 4
    assert np.array_equal(seen[0][1]["pixel_values"], perception.segmentation_input(png)[0])
    assert np.array_equal(seen[1][1]["pixel_values"], perception.detection_input(png)[0])
    assert np.array_equal(seen[1][1]["input_ids"], np.arange(len(QUERIES) * 16).reshape(len(QUERIES), 16))
    # The segmentation logits label every ground sample depth confirms; the detection logits and boxes give one
    # person per camera, its score the sigmoid of its logit, its bearing from the box (no depth above the ground).
    corridors = [row.composition for row in result.semantics.corridors]
    assert all(c.pedestrian_surface + c.unknown == c.sample_count for c in corridors)
    assert sum(c.pedestrian_surface for c in corridors) > 0
    objects = result.semantics.objects
    assert [o.category for o in objects] == ["person"] * 4
    assert all(o.confidence == pytest.approx(1 / (1 + np.exp(-3.0))) and o.range_m is None for o in objects)
    front = next(o for o in objects if o.camera_id.endswith("_b000"))
    assert -40 < front.bearing_deg < -5
    for device in ("cuda", "mps"):
        config = semantic_config(tmp_path)
        config["device"] = device
        with pytest.raises(PerceptionCapabilityError, match="unavailable"):
            load_semantic_perception(config, geometry=GEOMETRY)


def test_native_connection_preflights_semantics_before_opening_the_harness(tmp_path, monkeypatch):
    from mapnav_toolkit import perception
    opened = []
    client = types.ModuleType("mapnav_eval.sim.client")
    client.SimClient = lambda *args, **kwargs: opened.append(args) or (_ for _ in ()).throw(AssertionError)
    monkeypatch.setitem(sys.modules, "mapnav_eval.sim.client", client)
    config = semantic_config(tmp_path)
    (tmp_path / "segmentation" / "model.safetensors").write_bytes(b"tampered")
    with pytest.raises(PerceptionCapabilityError, match="fingerprint"):
        perception.connect_depth_harness(ledger=Ledger(), socket_path=str(tmp_path / "absent.sock"),
                                         geometry=dict(DECLARED_ROBOT), semantics=config)
    assert opened == []


@pytest.mark.parametrize("role, output", [
    ("ground_segmentation", lambda n: np.full((1, n, 2, 2), np.nan)),
    ("ground_segmentation", lambda n: np.zeros((1, n + 1, 2, 2))),
    ("ground_segmentation", lambda n: np.zeros((n, 2, 2))),
    ("ground_segmentation", lambda n: np.zeros((2, n, 2, 2))),
    ("object_detection", lambda q: (np.zeros((1, 4, q)), np.full((1, 4, 4), np.nan))),
    ("object_detection", lambda q: (np.full((1, 4, q), np.inf), np.full((1, 4, 4), 0.5))),
    ("object_detection", lambda q: (np.zeros((1, 4, q + 1)), np.full((1, 4, 4), 0.5))),
    ("object_detection", lambda q: (np.zeros((2, 4, q)), np.full((1, 4, 4), 0.5))),
    ("object_detection", lambda q: (np.zeros((1, 4, q)), np.full((2, 4, 4), 0.5))),
    ("object_detection", lambda q: (np.zeros((1, 4, q)), np.full((1, 5, 4), 0.5))),
    ("object_detection", lambda q: (np.zeros((1, 4, q)), np.full((1, 4, 4), 1.5))),
    ("object_detection", lambda q: (np.zeros((1, 4, q)), np.tile([-0.1, 0.5, 0.1, 0.1], (1, 4, 1)))),
    ("object_detection", lambda q: np.zeros((1, 4, q))),
], ids=["segmentation_nan_logits", "segmentation_extra_class", "segmentation_no_batch_axis",
        "segmentation_batch_of_two", "detection_nan_boxes", "detection_infinite_logits", "detection_extra_query",
        "detection_logits_batch_of_two", "detection_boxes_batch_of_two", "detection_box_rows_differ",
        "detection_box_outside_the_image", "detection_box_left_of_the_image", "detection_without_boxes"])
def test_malformed_model_output_is_one_failed_inference_never_a_success(tmp_path, role, output):
    provider = semantic_provider(tmp_path)
    semantics = provider.semantics
    if role == "ground_segmentation":
        semantics.segment = lambda pixels: output(len(semantics.class_names))
        expected = 1
    else:
        semantics.detect = lambda pixels: output(len(QUERIES))
        expected = 2  # one successful segmentation precedes the detection
    ledger = Ledger()
    with pytest.raises(PerceptionInferenceError, match="output_validation"):
        measure(provider, render_street()[0], ledger)
    summary = ledger.summary()["perception"]
    assert (summary["inferences"], summary["failures"], summary["pending"]) == (expected, 1, 0)
    completed = [e["data"]["record"] for e in ledger.events if e["kind"] == "perception_inference_completed"]
    assert len(completed) == expected and [r["role"] for r in completed][-1] == role
    assert completed[-1]["error"] == {"type": "PerceptionInferenceError", "phase": "output_validation"}
    assert all(r["error"] is None for r in completed[:-1])
    row = summary["by_model"][next(key for key, value in summary["by_model"].items() if value["role"] == role)]
    assert (row["calls"], row["failures"]) == (1, 1)


def test_model_metadata_must_declare_the_wrapper_family_not_just_a_processor_string(tmp_path):
    backends = fake_backends()
    for role, field, value in (("segmentation", "model_type", "beit"),
                               ("segmentation", "architectures", ["BeitForSemanticSegmentation"]),
                               ("segmentation", "architectures", None),
                               ("detection", "model_type", "owlv2"),
                               ("detection", "architectures", ["Owlv2ForObjectDetection"])):
        config = semantic_config(tmp_path)
        path = tmp_path / role / "config.json"
        metadata = json.loads(path.read_text())
        if value is None:
            del metadata[field]
        else:
            metadata[field] = value
        path.write_text(json.dumps(metadata))
        config[role]["files_sha256"]["config.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
        with pytest.raises(PerceptionCapabilityError, match="family|architectures"):
            load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    # The processor type is required, not merely checked when present.
    config = semantic_config(tmp_path)
    processor = tmp_path / "segmentation" / "preprocessor_config.json"
    metadata = json.loads(processor.read_text())
    del metadata["image_processor_type"]
    processor.write_text(json.dumps(metadata))
    config["segmentation"]["files_sha256"]["preprocessor_config.json"] = hashlib.sha256(
        processor.read_bytes()).hexdigest()
    with pytest.raises(PerceptionCapabilityError, match="processor"):
        load_semantic_perception(config, geometry=GEOMETRY, backends=backends)


@pytest.mark.parametrize("kind", [["SegformerImageProcessor"], {"name": "SegformerImageProcessor"}, 3])
def test_a_processor_type_that_is_not_a_name_is_a_capability_refusal(tmp_path, kind):
    """A list or an object as image_processor_type (unhashable) is refused like any undocumented processor, as a
    PerceptionCapabilityError, never a TypeError."""
    config = semantic_config(tmp_path)
    processor = tmp_path / "segmentation" / "preprocessor_config.json"
    processor.write_text(json.dumps(json.loads(processor.read_text()) | {"image_processor_type": kind}))
    config["segmentation"]["files_sha256"]["preprocessor_config.json"] = hashlib.sha256(
        processor.read_bytes()).hexdigest()
    with pytest.raises(PerceptionCapabilityError) as refused:
        load_semantic_perception(config, geometry=GEOMETRY, backends=fake_backends())
    assert str(refused.value) == f"image processor {kind!r} is not the documented segformer processor"
