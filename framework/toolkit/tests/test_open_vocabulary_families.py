"""The open-vocabulary detection families built on transformers, OWLv2 (``owlv2``) and Grounding DINO
(``grounding_dino``), offline: their preparations against the documented geometry and the shared preprocessing's
arithmetic, their refusals, their text handling on stand-in tokenizers, their decoding, a whole measurement on
injected backends, and their production backends on stand-in torch and transformers modules. Parity with
transformers itself, bit for bit, is scripts/perception_parity.py's (it needs the pinned perception environment)."""
import hashlib
import importlib.machinery
import importlib.metadata
import io
import json
from pathlib import Path
import re
import sys
import types

import numpy as np
import pytest
from PIL import Image

from analytic_depth import DECLARED_ROBOT, depth_frames
from semantic_fixtures import QUERIES, QUERY_COLOURS, render_street, semantic_config
from test_semantics import PERSON, rgb_frames
from mapnav_toolkit import semantic_families
from mapnav_toolkit.perception import CalibratedDepthProvider, RobotGeometry, SemanticDepthProvider
from mapnav_toolkit.runtime import Ledger, PerceptionCapabilityError
from mapnav_toolkit.semantic_families import DETECTION_ROLE, SEGMENTATION_ROLE, PerceptionInferenceError
from mapnav_toolkit.semantic_families import grounding_dino, owlv2
from mapnav_toolkit.semantics import ImagePreprocessing, load_semantic_perception

GEOMETRY = RobotGeometry(**DECLARED_ROBOT)
CLIP_MEAN, CLIP_STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
IMAGENET_MEAN, IMAGENET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)


def png_of(rgb) -> bytes:
    stream = io.BytesIO()
    Image.fromarray(np.asarray(rgb, dtype=np.uint8)).save(stream, format="PNG")
    return stream.getvalue()


def detector(root, *, family, model_type, model_class, processor, metadata=()):
    """The fixture configuration with its detector replaced by a model of ``family``: config.json with its
    model_type and class (and ``metadata``), preprocessor_config.json with ``processor``."""
    config = semantic_config(root)
    directory = root / f"{family}_model"
    directory.mkdir()
    metadata = {"model_type": model_type, "architectures": [model_class], **dict(metadata)}
    (directory / "config.json").write_text(json.dumps(metadata))
    (directory / "preprocessor_config.json").write_text(json.dumps(processor))
    (directory / "model.safetensors").write_bytes(b"test-only placeholder weights for " + family.encode())
    config["detection"].update(name=f"test-{family}@fixture", architecture=family, model_dir=str(directory.resolve()),
                               files_sha256={p.name: hashlib.sha256(p.read_bytes()).hexdigest()
                                             for p in sorted(directory.iterdir())})
    return config


def owlv2_config(root, side=64, vision=None, **processor):
    """An OWLv2 detector whose processor resizes to ``side`` (``processor`` overrides keys) and whose vision tower
    takes ``vision`` (default ``side``)."""
    return detector(root, family="owlv2", model_type="owlv2", model_class="Owlv2ForObjectDetection",
                    processor={"image_processor_type": "Owlv2ImageProcessor", "size": {"height": side, "width": side}}
                    | processor, metadata={"vision_config": {"image_size": side if vision is None else vision}})


def grounding_config(root, **processor):
    """A Grounding DINO detector built from its folder alone (the model config's backbone keys) that resizes to
    shortest edge 80, longest 133 (``processor`` overrides keys)."""
    return detector(root, family="grounding_dino", model_type="grounding-dino",
                    model_class="GroundingDinoForObjectDetection",
                    processor={"image_processor_type": "GroundingDinoImageProcessor",
                               "size": {"shortest_edge": 80, "longest_edge": 133}, **processor},
                    metadata={"use_timm_backbone": False, "use_pretrained_backbone": False, "backbone": None,
                              "max_text_len": 256})


def measure(perception, raw):
    ledger = Ledger()
    provider = SemanticDepthProvider(CalibratedDepthProvider(GEOMETRY, depth_no_return="nothing_hit"), perception)
    return provider.measure("current", depth_frames(raw), rgb_frames=rgb_frames(raw), accounting=ledger), ledger


# -- registration ---------------------------------------------------------------------------------------------------


def test_both_families_are_built_in_with_their_hooks_and_pinned_runtime():
    families = semantic_families.registry()[DETECTION_ROLE]
    for name, model_type, model_class, preparation in (
            ("owlv2", "owlv2", "Owlv2ForObjectDetection", owlv2.Owlv2Preparation.from_model),
            ("grounding_dino", "grounding-dino", "GroundingDinoForObjectDetection",
             grounding_dino.GroundingDinoPreparation.from_model)):
        family = families[name]
        assert semantic_families.is_built_in(family) and (family.model_type, family.model_classes) == (
            model_type, (model_class,))
        assert family.metadata is None and family.preparation == preparation
        assert family.runtime.label == "transformers_local_files_only"
        assert dict(family.runtime.packages)["transformers"] == "4.56.1"
    assert dict(families["owlv2"].runtime.packages)["scipy"] == "1.15.3"      # its resize is scipy's
    assert dict(families["grounding_dino"].runtime.packages)["pillow"] == "12.3.0"      # and this one's Pillow's
    assert "scipy" not in dict(families["grounding_dino"].runtime.packages)


# -- OWLv2: preparation ---------------------------------------------------------------------------------------------


def test_owlv2_pads_bottom_and_right_with_mid_gray_then_normalizes(tmp_path):
    """A frame already as wide as the model's input is padded, not resized (factor 1: no filter, an exact zoom), so
    the output is the rescaled, normalized frame on top and normalized 0.5 below."""
    config = owlv2_config(tmp_path, side=64)
    family = semantic_families.get(DETECTION_ROLE, "owlv2")
    prepare = owlv2.Owlv2Preparation.from_model(Path(config["detection"]["model_dir"]), family)
    assert prepare == owlv2.Owlv2Preparation(64, 1 / 255, 0.5, list(CLIP_MEAN), list(CLIP_STD))
    rgb = np.random.default_rng(1).integers(0, 256, (40, 64, 3), dtype=np.uint8)
    pixels, frame = prepare(png_of(rgb))
    assert frame == (40, 64) and pixels.shape == (1, 3, 64, 64) and pixels.dtype == np.float32
    mean, std = np.array(CLIP_MEAN, np.float32), np.array(CLIP_STD, np.float32)
    top = ((rgb.astype(np.float64) / 255).astype(np.float32) - mean) / std
    rgb64 = (rgb.astype(np.float64) * (1 / 255)).astype(np.float32)
    assert np.array_equal(pixels[0].transpose(1, 2, 0)[:40], (rgb64 - mean) / std)
    assert np.allclose(pixels[0].transpose(1, 2, 0)[:40], top)
    gray = (np.float32(0.5) - mean) / std
    assert np.array_equal(pixels[0].transpose(1, 2, 0)[40:], np.broadcast_to(gray, (24, 64, 3)))


def test_owlv2_resizes_the_padded_square(tmp_path):
    """A wide frame becomes the model's square: the padding (bottom rows) stays mid-gray after the resize."""
    config = owlv2_config(tmp_path, side=64)
    prepare = owlv2.Owlv2Preparation.from_model(Path(config["detection"]["model_dir"]),
                                                semantic_families.get(DETECTION_ROLE, "owlv2"))
    rgb = np.random.default_rng(2).integers(0, 256, (72, 128, 3), dtype=np.uint8)
    pixels, frame = prepare(png_of(rgb))
    assert frame == (72, 128) and pixels.shape == (1, 3, 64, 64)
    gray = (np.float32(0.5) - np.array(CLIP_MEAN, np.float32)) / np.array(CLIP_STD, np.float32)
    assert np.allclose(pixels[0].transpose(1, 2, 0)[40:], gray, atol=1e-6)       # rows past 72 / 2 = 36, filtered
    assert not np.allclose(pixels[0].transpose(1, 2, 0)[:30], gray, atol=1e-2)


@pytest.mark.parametrize("processor, message", [
    ({"image_processor_type": "Owlv2ImageProcessorFast"}, "is not the documented owlv2 processor"),
    ({"image_processor_type": "OwlViTImageProcessor"}, "is not the documented owlv2 processor"),
    ({"image_processor_type": ["Owlv2ImageProcessor"]}, "is not the documented owlv2 processor"),
    ({"do_pad": False}, "only rescale, pad, resize and normalize, each on"),
    ({"do_resize": False}, "only rescale, pad, resize and normalize, each on"),
    ({"do_rescale": False}, "only rescale, pad, resize and normalize, each on"),
    ({"do_normalize": False}, "only rescale, pad, resize and normalize, each on"),
    ({"size": {"height": 64, "width": 48}}, "must be one square height and width"),
    ({"size": {"shortest_edge": 64}}, "must be one square height and width"),
    ({"vision": 96}, "resize size 64 differs from the vision tower's image_size 96"),
    ({"rescale_factor": 0}, "rescale_factor must be a positive number"),
    ({"image_std": [0.2, 0.0, 0.2]}, "image_std must be positive"),
    ({"image_mean": [0.5, 0.5]}, "image_mean must be three finite numbers"),
], ids=["fast_processor", "owlvit_processor", "unhashable_type", "no_pad", "no_resize", "no_rescale", "no_normalize",
        "not_square", "aspect_size", "other_image_size", "zero_rescale", "zero_std", "two_means"])
def test_owlv2_refuses_what_it_does_not_reproduce(tmp_path, processor, message):
    processor = dict(processor)
    kind = {"image_processor_type": processor.pop("image_processor_type")} if "image_processor_type" in processor \
        else {}
    config = owlv2_config(tmp_path, side=64, **processor)
    if kind:
        path = Path(config["detection"]["model_dir"]) / "preprocessor_config.json"
        path.write_text(json.dumps(json.loads(path.read_text()) | kind))
        config["detection"]["files_sha256"]["preprocessor_config.json"] = hashlib.sha256(
            path.read_bytes()).hexdigest()
    with pytest.raises(PerceptionCapabilityError, match=re.escape(message)):
        load_semantic_perception(config, geometry=GEOMETRY, backends=owlv2_backends())


# -- OWLv2: text, decode ----------------------------------------------------------------------------------------------


class WordTokenizer:
    """A stand-in tokenizer: one token per word or punctuation mark, ids from a running vocabulary, offsets into the
    text; ``[start] ... [end]`` around it (CLIP's or BERT's special tokens, with (0, 0) offsets)."""

    def __init__(self, drop=()):
        self.vocabulary, self.calls, self.drop = {}, [], set(drop)

    def _words(self, text):
        return [(m.group(), m.start(), m.end()) for m in re.finditer(r"\w+|[^\w\s]", text) if m.group() not in self.drop]

    def __call__(self, text, **options):
        self.calls.append((text, options))
        texts = [text] if isinstance(text, str) else list(text)
        rows, offsets = [], []
        for item in texts:
            words = self._words(item)
            rows.append([1] + [self.vocabulary.setdefault(w, len(self.vocabulary) + 10) for w, _, _ in words] + [2])
            offsets.append([(0, 0)] + [(s, e) for _, s, e in words] + [(0, 0)])
        if options.get("padding") == "max_length":
            rows = [row + [0] * (16 - len(row)) for row in rows]
        out = {"input_ids": rows if options.get("return_tensors") != "np" else np.array(rows, np.int64)}
        if options.get("return_tensors") == "np":
            out["attention_mask"] = (out["input_ids"] != 0).astype(np.int64)
            out["token_type_ids"] = np.zeros_like(out["input_ids"])
            if options.get("return_offsets_mapping"):
                out["offset_mapping"] = np.array(offsets, np.int64)
        return out if not isinstance(text, str) or options.get("return_tensors") == "np" else \
            {"input_ids": rows[0]}


def test_owlv2_tokenizes_as_its_processor_and_refuses_a_query_past_16_tokens():
    tokenizer = WordTokenizer()
    encoded = owlv2.query_tokens(tokenizer, ("a photo of a person", "a car"))
    assert encoded["input_ids"].shape == (2, 16)
    assert tokenizer.calls[-1] == (["a photo of a person", "a car"], {"padding": "max_length", "return_tensors": "np"})
    long = " ".join(["word"] * 15)                                       # 15 words + start + end = 17 tokens
    with pytest.raises(PerceptionCapabilityError, match=re.escape(
            f"owlv2 queries longer than 16 tokens (start and end included): [('{long}', 17)]")):
        owlv2.query_tokens(WordTokenizer(), ("a car", long))
    owlv2.query_tokens(WordTokenizer(), (" ".join(["word"] * 14),))      # exactly 16: kept


def test_owlv2_boxes_scale_by_the_padded_square():
    logits = np.full((1, 3, 2), -5.0)
    logits[0, 1, 1] = 2.0
    boxes = np.tile(np.array([0.5, 0.5, 0.1, 0.1]), (1, 3, 1))
    query, score, box = owlv2.decode((logits, boxes), 2, (720, 1280))
    assert query[1] == 1 and score[1] == pytest.approx(1 / (1 + np.exp(-2.0)))
    assert np.allclose(box[1], (576.0, 576.0, 704.0, 704.0))             # x and y both by max(720, 1280)
    with pytest.raises(PerceptionInferenceError, match="does not match the configured queries"):
        owlv2.decode((logits, boxes), 3, (720, 1280))


# -- Grounding DINO: preparation --------------------------------------------------------------------------------------


@pytest.mark.parametrize("frame, size", [((720, 1280), (750, 1333)), ((1280, 720), (1333, 750)),
                                         ((480, 640), (800, 1066)), ((960, 960), (800, 800)),
                                         ((800, 1000), (800, 1000)), ((37, 91), (542, 1333))])
def test_grounding_dino_size_rule(frame, size):
    """transformers' get_size_with_aspect_ratio at shortest edge 800, longest 1333 (a frame whose short side is
    already 800 keeps its size)."""
    assert grounding_dino.resized_size(*frame, 800, 1333) == size


def test_grounding_dino_preparation_is_the_shared_arithmetic_at_its_own_size(tmp_path):
    """The same PIL resize, rescale and normalize as the shared preprocessing (ImagePreprocessing) at the size the
    rule gives, plus a pixel mask of ones."""
    config = grounding_config(tmp_path)
    prepare = grounding_dino.GroundingDinoPreparation.from_model(
        Path(config["detection"]["model_dir"]), semantic_families.get(DETECTION_ROLE, "grounding_dino"))
    assert prepare == grounding_dino.GroundingDinoPreparation(80, 133, 2, 1 / 255, list(IMAGENET_MEAN),
                                                              list(IMAGENET_STD))
    rgb = np.random.default_rng(3).integers(0, 256, (72, 128, 3), dtype=np.uint8)
    (pixels, mask), frame = prepare(png_of(rgb))
    assert frame == (72, 128) and pixels.shape == (1, 3, 75, 133) and pixels.dtype == np.float32
    assert mask.dtype == np.int64 and mask.shape == (1, 75, 133) and np.all(mask == 1)
    shared = ImagePreprocessing((75, 133), 2, 1 / 255, IMAGENET_MEAN, IMAGENET_STD)
    assert np.array_equal(pixels, shared(png_of(rgb))[0])


@pytest.mark.parametrize("processor, message", [
    ({"image_processor_type": "GroundingDinoImageProcessorFast"}, "is not the documented grounding_dino processor"),
    ({"do_resize": False}, "only resize, rescale and normalize, each on"),
    ({"do_normalize": False}, "only resize, rescale and normalize, each on"),
    ({"size": {"height": 80, "width": 133}}, "must be a shortest and a longest edge"),
    ({"size": {"shortest_edge": 200, "longest_edge": 133}}, "must be a shortest and a longest edge"),
    ({"pad_size": {"height": 100, "width": 140}}, "pad_size is not supported"),
    ({"resample": 9}, "resample must be a PIL filter"),
    ({"image_std": [0.2, -0.1, 0.2]}, "image_std must be positive"),
], ids=["fast_processor", "no_resize", "no_normalize", "fixed_size", "edges_reversed", "pad_size", "resample",
        "negative_std"])
def test_grounding_dino_refuses_what_it_does_not_reproduce(tmp_path, processor, message):
    with pytest.raises(PerceptionCapabilityError, match=re.escape(message)):
        load_semantic_perception(grounding_config(tmp_path, **processor), geometry=GEOMETRY,
                                 backends=grounding_backends())


# -- every family's processor settings: one set of checks -------------------------------------------------------------

PROCESSORS = {   # family: (role, its processor's config, its config.json)
    "segformer": (SEGMENTATION_ROLE, {"image_processor_type": "SegformerImageProcessor"}, {}),
    "owlv2": (DETECTION_ROLE, {"image_processor_type": "Owlv2ImageProcessor", "size": {"height": 64, "width": 64}},
              {"vision_config": {"image_size": 64}}),
    "grounding_dino": (DETECTION_ROLE, {"image_processor_type": "GroundingDinoImageProcessor",
                                        "size": {"shortest_edge": 80, "longest_edge": 133}}, {})}


def preparation_of(root, name, **setting):
    """The family's preparation of a model folder whose processor config is ``PROCESSORS[name]`` with ``setting``
    (None drops a key): its ``preparation`` hook, else the shared preprocessing, as the perception makes it."""
    role, processor, metadata = PROCESSORS[name]
    family = semantic_families.get(role, name)
    folder = root / name
    folder.mkdir()
    (folder / "preprocessor_config.json").write_text(json.dumps(
        {key: value for key, value in (processor | setting).items() if value is not None}))
    (folder / "config.json").write_text(json.dumps(metadata))
    return (family.preparation or ImagePreprocessing.from_model)(folder, family)


@pytest.mark.parametrize("name, setting, message", [
    (name, setting, message.format(name))
    for setting, message, names in (
        ({"image_processor_type": "OtherImageProcessor"}, "image processor 'OtherImageProcessor' is not the "
                                                          "documented {} processor", PROCESSORS),
        ({"rescale_factor": 0}, "{} rescale_factor must be a positive number", PROCESSORS),
        ({"rescale_factor": True}, "{} rescale_factor must be a positive number", PROCESSORS),
        ({"image_mean": "gray"}, "{} image_mean must be three finite numbers, or one for all three", PROCESSORS),
        ({"image_std": [0.2, 0.0, 0.2]}, "{} image_std must be positive", PROCESSORS),
        ({"resample": 9}, "{} resample must be a PIL filter (0-5)", ("segformer", "grounding_dino")))
    for name in names])
def test_the_shared_preprocessing_and_the_hooks_check_a_processors_settings_alike(tmp_path, name, setting, message):
    """The shared preprocessing and the preparation hooks read a processor's settings through the same checks
    (``semantic_families.processor_config``, ``rescale_factor``, ``normalization``, ``resample_filter``), each
    refusal naming the family; owlv2 reads no resample filter."""
    with pytest.raises(PerceptionCapabilityError) as refused:
        preparation_of(tmp_path, name, **setting)
    assert str(refused.value) == message


@pytest.mark.parametrize("name", sorted(PROCESSORS))
def test_the_shared_preprocessing_and_the_hooks_accept_a_legacy_processor_key_and_one_number_per_statistic(
        tmp_path, name):
    kind = PROCESSORS[name][1]["image_processor_type"]
    prepared = preparation_of(tmp_path, name, image_processor_type=None, feature_extractor_type=kind,
                              image_mean=0.5, image_std=0.25)
    assert (tuple(prepared.mean), tuple(prepared.std)) == ((0.5, 0.5, 0.5), (0.25, 0.25, 0.25))


# -- Grounding DINO: text, decode -------------------------------------------------------------------------------------


def test_grounding_dino_prompt_spans_and_refusals():
    arrays, spans = grounding_dino.prompt_tokens(WordTokenizer(), ("A person", "a car"))
    # [CLS] a person . a car . [SEP]: each query's tokens, from the offsets into "a person. a car."
    assert spans == ((1, 2), (4, 5)) and arrays["input_ids"].shape == (1, 8)
    assert set(arrays) == {"input_ids", "token_type_ids", "attention_mask"}
    tokenizer = WordTokenizer()
    grounding_dino.prompt_tokens(tokenizer, ("a car",))
    assert tokenizer.calls == [("a car.", {"add_special_tokens": True, "padding": False, "return_token_type_ids": True,
                                           "return_offsets_mapping": True, "return_tensors": "np"})]
    for queries, message in ((("a car.", "a dog"), "may not contain . or ?: ['a car.']"),
                             (("is it a car?",), "may not contain . or ?"),
                             (("A car", "a car "), "must differ once lowercased"),
                             ((" ".join(["w"] * 254),), "prompt has 257 tokens, more than 256")):
        with pytest.raises(PerceptionCapabilityError, match=re.escape(message)):
            grounding_dino.prompt_tokens(WordTokenizer(), queries)
    with pytest.raises(PerceptionCapabilityError, match=re.escape("queries without a token: ['~']")):
        grounding_dino.prompt_tokens(WordTokenizer(drop={"~"}), ("a car", "~"))
    grounding_dino.prompt_tokens(WordTokenizer(), (" ".join(["w"] * 253),))          # 256 tokens: kept


@pytest.mark.parametrize("change", [{"use_timm_backbone": True}, {"use_pretrained_backbone": True},
                                    {"backbone": "swin_tiny"}, {"max_text_len": 128}, {"max_text_len": 256.0},
                                    {"use_timm_backbone": 0}, {"absent": "max_text_len"}])
def test_grounding_dino_model_config_must_build_from_its_folder(change):
    config = {"use_timm_backbone": False, "use_pretrained_backbone": False, "backbone": None, "max_text_len": 256}
    grounding_dino.check_model_config(config)
    if "absent" in change:
        del config[change["absent"]]
    else:
        config.update(change)
    with pytest.raises(PerceptionCapabilityError, match="must declare use_timm_backbone false"):
        grounding_dino.check_model_config(config)


def test_grounding_dino_scores_a_query_by_its_tokens_mean_probability():
    """The original GroundingDINO evaluation, where transformers' post-processing differs: queries "a person" and
    "a car" are two tokens each. A box whose "a" of "a person" is very probable but whose noun is not takes the
    query with the higher mean; transformers would score it by that "a" alone (0.9)."""
    logit = lambda p: np.log(p / (1 - p))                                 # noqa: E731
    probabilities = np.array([[0.01, 0.9, 0.1, 0.01, 0.2, 0.6, 0.01, 0.01],      # [CLS] a person . a car . [SEP]
                              [0.01, 0.1, 0.8, 0.01, 0.1, 0.1, 0.01, 0.01]])
    boxes = np.array([[[0.5, 0.5, 0.2, 0.4], [0.25, 0.75, 0.5, 0.5]]])
    query, score, box = grounding_dino.decode((logit(probabilities)[None], boxes, ((1, 2), (4, 5))), 2, (100, 200))
    assert list(query) == [0, 0]
    assert score == pytest.approx([(0.9 + 0.1) / (2 + 1e-6), (0.1 + 0.8) / (2 + 1e-6)])
    assert probabilities[0].max() == 0.9 > score[0]                       # transformers' score of the first box
    assert np.allclose(box, [[80.0, 30.0, 120.0, 70.0], [0.0, 50.0, 100.0, 100.0]])      # x by W, y by H
    query, score, _ = grounding_dino.decode((logit(probabilities)[None], boxes, ((2,), (5,))), 2, (100, 200))
    assert list(query) == [1, 0] and score == pytest.approx([0.6 / (1 + 1e-6), 0.8 / (1 + 1e-6)])


@pytest.mark.parametrize("output", [
    lambda l, b: (l, b),
    lambda l, b: (l, b, ((1, 2),)),
    lambda l, b: (l, b, ((1, 2), (4, 8))),
    lambda l, b: (l, b, ((1, 2), ())),
    lambda l, b: (l, b, [(1, 2), (4, 5)]),
    lambda l, b: (np.where(l > 0, np.inf, l), b, ((1, 2), (4, 5))),
    lambda l, b: (l, b * 3, ((1, 2), (4, 5))),
    lambda l, b: (l, b[:, :1], ((1, 2), (4, 5))),
], ids=["no_spans", "one_span_short", "span_past_the_prompt", "empty_span", "spans_a_list", "infinite_logits",
        "boxes_not_normalized", "boxes_short"])
def test_grounding_dino_refuses_a_malformed_output(output):
    logits, boxes = np.zeros((1, 2, 8)), np.full((1, 2, 4), 0.5)
    logits[0, 0, 2] = 1.0
    with pytest.raises(PerceptionInferenceError):
        grounding_dino.decode(output(logits, boxes), 2, (100, 200))


# -- a whole measurement on injected backends -------------------------------------------------------------------------


def _colour_boxes(rgb, height, width):
    """(query, normalized cx, cy, w, h) of each fixture object colour present in ``rgb``."""
    out = []
    for colour, query in QUERY_COLOURS.items():
        mask = np.abs(rgb - np.array(colour)).max(axis=-1) <= 12
        if mask.sum() >= 4:
            rows, cols = np.nonzero(mask)
            x0, x1, y0, y1 = cols.min() / width, (cols.max() + 1) / width, rows.min() / height, (rows.max() + 1) / height
            out.append((query, ((x0 + x1) / 2, (y0 + y1) / 2, x1 - x0, y1 - y0)))
    return out


def _denormalize(pixels, mean, std):
    return np.clip(np.rint((pixels[0].transpose(1, 2, 0).astype(np.float64) * np.array(std) + np.array(mean)) * 255),
                   0, 255)


def owlv2_backends(calls=None):
    """The fixture segmentation stand-in and an OWLv2 stand-in that finds the fixture's object colours in the padded
    square (boxes relative to it, as the model's)."""
    from semantic_fixtures import fake_backends
    calls = [] if calls is None else calls

    def detection(asset, device, queries):
        def run(pixels):
            calls.append(("detection", pixels.shape, str(pixels.dtype)))
            rgb = _denormalize(pixels, CLIP_MEAN, CLIP_STD)
            logits, boxes = np.full((1, 4, len(queries)), -10.0), np.tile([0.5, 0.5, 0.1, 0.1], (1, 4, 1))
            for patch, (query, box) in enumerate(_colour_boxes(rgb, *rgb.shape[:2])):
                logits[0, patch, query], boxes[0, patch] = 4.0, box
            return logits, boxes
        return run
    return {"ground_segmentation": fake_backends(calls)["ground_segmentation"], "object_detection": detection}


def grounding_backends(calls=None):
    """The fixture segmentation stand-in and a Grounding DINO stand-in: one token per word, the found object's
    query tokens at logit 4, the boxes relative to the resized frame; it records the inputs it was given."""
    from semantic_fixtures import fake_backends
    calls = [] if calls is None else calls

    def detection(asset, device, queries):
        arrays, spans = grounding_dino.prompt_tokens(WordTokenizer(), queries)
        length = arrays["input_ids"].shape[1]

        def run(inputs):
            pixels, mask = inputs
            calls.append(("detection", pixels.shape, str(pixels.dtype), mask.shape, str(mask.dtype)))
            rgb = _denormalize(pixels, IMAGENET_MEAN, IMAGENET_STD)
            logits, boxes = np.full((1, 4, length), -10.0), np.tile([0.5, 0.5, 0.1, 0.1], (1, 4, 1))
            for patch, (query, box) in enumerate(_colour_boxes(rgb, *rgb.shape[:2])):
                logits[0, patch, list(spans[query])], boxes[0, patch] = 4.0, box
            return logits, boxes, spans
        return run
    return {"ground_segmentation": fake_backends(calls)["ground_segmentation"], "object_detection": detection}


@pytest.mark.parametrize("family", ["owlv2", "grounding_dino"])
def test_a_whole_measurement_finds_the_person_where_owlvit_does(tmp_path, family):
    """The fixture scene's person, found by each family's stand-in in its own model inputs: the decoded box, in frame
    pixels, places it where the built-in OWL-ViT run does (its range and bearing from depth)."""
    from semantic_fixtures import fake_backends
    raw = render_street(boxes=(PERSON,))[0]
    reference, _ = measure(load_semantic_perception(semantic_config(tmp_path / "owlvit"), geometry=GEOMETRY,
                                                    backends=fake_backends()), raw)
    calls = []
    config = owlv2_config(tmp_path / family, side=96) if family == "owlv2" else grounding_config(tmp_path / family)
    backends = owlv2_backends(calls) if family == "owlv2" else grounding_backends(calls)
    perception = load_semantic_perception(config, geometry=GEOMETRY, backends=backends)
    result, ledger = measure(perception, raw)
    assert ledger.summary()["perception"]["failures"] == 0
    detections = [c for c in calls if c[0] == "detection"]
    if family == "owlv2":
        assert detections == [("detection", (1, 3, 96, 96), "float32")] * 4
    else:
        (pixels, mask), _ = perception.detection_input(rgb_frames(raw)[0].rgb_png)
        assert detections == [("detection", pixels.shape, "float32", mask.shape, "int64")] * 4
    (person,), (expected,) = result.semantics.objects, reference.semantics.objects
    assert person.category == expected.category == "person" and person.depth_points > 0
    assert person.range_m == pytest.approx(expected.range_m, abs=0.1)
    assert person.bearing_deg == pytest.approx(expected.bearing_deg, abs=3.0)
    runtime = perception.provenance["detection"]["runtime"]
    assert runtime["label"] == "transformers_local_files_only" and runtime["environment"] == {}
    assert "family_module" not in perception.provenance["detection"]                     # built in


# -- the production backends on stand-in torch and transformers -------------------------------------------------------


@pytest.fixture
def stand_in_libraries(monkeypatch):
    """Stand-in torch and transformers modules (no real libraries here) and the families' pinned versions as the
    installed ones; returns the log of what the backends did."""
    log = []

    class Tensor:
        def __init__(self, array):
            self.array = np.asarray(array)

        def to(self, device):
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
            return self

        def eval(self):
            log.append((self.kind, "eval"))
            return self

        def __call__(self, **inputs):
            log.append((self.kind, "call", tuple(sorted(inputs))))
            if self.kind == "segmentation":
                return types.SimpleNamespace(logits=Tensor(np.zeros((1, 8, 16, 16))))
            length = inputs["input_ids"].array.shape[-1]
            width = 256 if self.kind == "grounding_dino" else len(inputs["input_ids"].array)
            logits = np.full((1, 4, width), -np.inf if self.kind == "grounding_dino" else -9.0)
            logits[:, :, :length if self.kind == "grounding_dino" else width] = -9.0
            return types.SimpleNamespace(logits=Tensor(logits), pred_boxes=Tensor(np.full((1, 4, 4), 0.5)))

    def pretrained(kind):
        def load(path, **options):
            log.append((kind, "from_pretrained", options))
            return Model(kind)
        return load

    class InferenceMode:
        def __enter__(self):
            log.append(("inference_mode",))

        def __exit__(self, *args):
            return False
    tokenizer = WordTokenizer()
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
    transformers.Owlv2ForObjectDetection = types.SimpleNamespace(from_pretrained=pretrained("owlv2"))
    transformers.GroundingDinoForObjectDetection = types.SimpleNamespace(from_pretrained=pretrained("grounding_dino"))
    transformers.AutoTokenizer = types.SimpleNamespace(
        from_pretrained=lambda path, **options: log.append(("tokenizer", options)) or tokenizer)
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    pins = dict(owlv2.RUNTIME.packages) | dict(grounding_dino.RUNTIME.packages)
    real = importlib.metadata.version
    monkeypatch.setattr(importlib.metadata, "version", lambda name: pins[name] if name in pins else real(name))
    return log


@pytest.mark.parametrize("family", ["owlv2", "grounding_dino"])
def test_the_production_backends_load_local_files_only(tmp_path, stand_in_libraries, family):
    log = stand_in_libraries
    config = owlv2_config(tmp_path) if family == "owlv2" else grounding_config(tmp_path)
    perception = load_semantic_perception(config, geometry=GEOMETRY)
    assert (family, "from_pretrained", {"local_files_only": True}) in log
    assert ("tokenizer", {"local_files_only": True}) in log and (family, "eval") in log
    assert log.index(("tokenizer", {"local_files_only": True})) < log.index((family, "from_pretrained",
                                                                               {"local_files_only": True}))
    assert perception.provenance["backend"] == "transformers_local_files_only"
    assert perception.provenance["detection"]["runtime"] == {
        "label": "transformers_local_files_only", "packages": dict(semantic_families.get(
            DETECTION_ROLE, family).runtime.packages), "environment": {}}
    result, ledger = measure(perception, render_street()[0])
    assert ledger.summary()["perception"]["failures"] == 0 and result.semantics.objects == ()
    inputs = ("attention_mask", "input_ids", "pixel_values") if family == "owlv2" else (
        "attention_mask", "input_ids", "pixel_mask", "pixel_values", "token_type_ids")
    assert (family, "call", inputs) in log and ("inference_mode",) in log


def test_a_query_the_model_would_misread_is_refused_before_the_weights_load(tmp_path, stand_in_libraries):
    log = stand_in_libraries
    config = owlv2_config(tmp_path / "a")
    config["detection"]["queries"] = [{"text": " ".join(["word"] * 15), "category": "person"}]
    with pytest.raises(PerceptionCapabilityError, match="owlv2 queries longer than 16 tokens"):
        load_semantic_perception(config, geometry=GEOMETRY)
    config = grounding_config(tmp_path / "b")
    config["detection"]["queries"] = QUERIES + [{"text": "A PHOTO OF A PERSON", "category": "person"}]
    with pytest.raises(PerceptionCapabilityError, match="grounding_dino queries must differ once lowercased"):
        load_semantic_perception(config, geometry=GEOMETRY)
    path = Path(config["detection"]["model_dir"]) / "config.json"               # a backbone of its own: refused
    path.write_text(json.dumps(json.loads(path.read_text()) | {"use_timm_backbone": True}))
    config["detection"]["files_sha256"]["config.json"] = hashlib.sha256(path.read_bytes()).hexdigest()
    config["detection"]["queries"] = QUERIES
    with pytest.raises(PerceptionCapabilityError, match="must declare use_timm_backbone false"):
        load_semantic_perception(config, geometry=GEOMETRY)
    assert not [row for row in log if row[0] in ("owlv2", "grounding_dino")]          # no weights loaded


def test_a_production_load_needs_the_pinned_runtime(tmp_path, monkeypatch):
    """Without the pinned transformers stack (here: no torch at all) the production load is refused, naming every
    missing package, before any backend is made."""
    pins = dict(owlv2.RUNTIME.packages)

    def version(name):
        if name in ("torch", "transformers", "tokenizers", "safetensors"):
            raise importlib.metadata.PackageNotFoundError(name)
        return {"scipy": "1.14.0"}.get(name) or importlib.metadata.distribution(name).version
    monkeypatch.setattr(importlib.metadata, "version", version)
    with pytest.raises(PerceptionCapabilityError) as refused:
        load_semantic_perception(owlv2_config(tmp_path), geometry=GEOMETRY)
    assert str(refused.value) == (
        "object_detection model family 'owlv2' requires exactly torch==2.7.0 (not installed), transformers==4.56.1 "
        "(not installed), tokenizers==0.22.2 (not installed), safetensors==0.8.0 (not installed), scipy==1.15.3 "
        "(installed: 1.14.0)")
    assert pins["scipy"] == "1.15.3"
