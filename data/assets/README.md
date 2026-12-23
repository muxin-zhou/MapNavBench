# Assets

## The Go2 walking policy (not in this repository)

The Go2 walking policy the Isaac Sim walks were measured with (checkpoint `model_2298.pt`, sha256
`1c9007dc71e8d5e2f4050204eea2f8d62e996fc89195619d9697aa74dbf8bc2f`) is not part of this release.

What does not run without it: a Go2 walk in Isaac Sim, refused before the simulator starts with the sentence
`mapnav_eval.paths.POLICY_NOT_IN_RELEASE`, and any launch on a remote Isaac site, which checks or copies the policy
file before it starts. What runs: everything offline, that is the CPU world (`--sim kinematic`), the conformance
trips, scoring, the analysis and the tests (the two that need the policy skip with that sentence).

To walk the Go2 with a policy of your own:

- Put the file at `data/assets/policies/go2_upright_curb_isaaclab/model_2298.pt`. The runner (`./mapnav`) gives the
  simulator this path, whatever the environment holds; a simulator server started by hand reads `MAPNAV_GO2_POLICY`
  first, then this path.
- The file is read as an rsl_rl ActorCritic checkpoint (tensors only) and fed the Go2 walk's observations
  (`mapnav_eval.sim.isaac.backend`).
- Before the simulator starts, the file is hashed and refused ("policy sha256 mismatch") unless its sha256 equals
  the pin `RobotConfig.policy_sha256` in `framework/eval/src/mapnav_eval/sim/params.py`. Set the pin to your file's
  sha256. Like any change under `framework/eval/src`, this changes every method's `code_sha256`; the simulator's
  description of the walk then names your file's sha256 (`policy_sha256`).

## The Go2 robot USD (on each machine)

NVIDIA's Isaac Lab asset, not in this repository. Mirror a local copy once (go2.usd and every file it composes, from
NVIDIA's Isaac Sim 5.1 asset bucket, with a `MANIFEST.tsv` of sha256 values), then name it as `go2_usd` in the
machine profile (`./mapnav machine`):

```
MAPNAV_ISAAC_PYTHON=<the Isaac env's python> framework/eval/scripts/mirror_go2_asset.sh <dest>
```

mapnav_eval checks `go2.usd`'s sha256 (`RobotConfig.go2_usd_sha256`: `ba171c97…`) and the manifest at every start.

## The perception models (on each machine) and their configuration (in this repository)

Harnesses whose adapter runs the toolkit's learned RGB semantics use two pretrained public models. Both run on the
robot's current RGB camera frames during navigation, inside `mapnav_toolkit.semantics.SemanticPerception` (what is
specific to each kind of model is its family, in `mapnav_toolkit/semantic_families/`);
`mapnav_toolkit.perception.SemanticDepthProvider` fuses their output with the depth of the same capture into the local
perception the harness reads. Neither is used to make maps.

None of the model files named here (SegFormer-b0, OWL-ViT, OWLv2, Grounding DINO tiny, the CLIP ViT-B/32 weights)
and none of the Go2's USD files from NVIDIA's Isaac Lab assets is distributed here: each is fetched from its public
source under its own licence or terms. The one exception is the re-saved OWL-ViT processor configuration ("The
shipped file", below; `THIRD_PARTY_NOTICES.md`, section 11).

| Role | Model | What it gives the navigator |
|---|---|---|
| ground segmentation | `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` (family `segformer`: SegFormer-b0, 3.7 M parameters, the 19 Cityscapes classes) | the kind of ground in view, per pixel: `label_map` turns road into `vehicle_roadway`, sidewalk into `pedestrian_surface`, vegetation and terrain into `vegetation_or_soil` and every other class into `not_ground`; a pixel whose probability is under `minimum_probability` 0.5 stays unknown. Fused with depth, it tells the robot whether the ground ahead is a walkway, a road or grass |
| object detection | `google/owlvit-base-patch32` (family `owlvit`: OWL-ViT, open vocabulary, objects named by text queries) | the objects in view, as boxes: the 8 `queries` (a person, a bicycle, a car, a pole, a barrier, a bench, a dog, a plant) map to the categories person, cyclist, vehicle, pole_or_post, barrier, furniture, animal and plant; kept above `minimum_score` 0.3, per-category non-maximum suppression at IoU 0.5, at most 8 objects. Fused with depth, they place obstacles and named objects around the robot |

The thresholds, the label map and the queries are the explicit shared configuration of the runs so far, not tuned or
validated values. They replace the YOLO-World detections and the ground class of the original method with learned perception from
the robot's own camera. `device` is `cuda:0` in every configuration here: the method runs both models on the
machine's first CUDA GPU. A machine without one needs a configuration of its own with another device (`cpu`), built
into a folder of its own, `./mapnav inputs --semantics FILE --root DIR`, and given to runs as `--inputs DIR`.

### The configuration: `perception/semantics.json`

The toolkit's semantics configuration (`mapnav_toolkit.semantics.SemanticConfig`): the device, both models with the
sha256 of every file (`files_sha256`), the label map, the queries and the thresholds. Each model is named
`<hub repo id>@<revision>` and no machine path is in it: the runner assembles each model's folder from the machine's
model cache and the shipped files (below, step 3; `framework/runner/src/mapnav_runner/inputs.py`).

It is the configuration of the earlier runs with its two machine-specific `model_dir` entries removed (sha256
`8487583081a37b7d33d159203a7bcf28ca90b4eac9d2c6453c164947e5d7ca8d`).

### Pins

| Role | Repository @ revision | File | Bytes | sha256 | From |
|---|---|---|---|---|---|
| segmentation | `nvidia/segformer-b0-finetuned-cityscapes-1024-1024` @ `21b3847fae21ddee674abd31129307b6a1235bd9` | `config.json` | 1680 | `649ba4af…` | the hub |
| | | `preprocessor_config.json` | 272 | `d96ab2cb…` | the hub |
| | | `pytorch_model.bin` | 14957601 | `027ed78d…` | the hub |
| detection | `google/owlvit-base-patch32` @ `cbc355fb364588351c5d51c7f74465e8e7ec6f72` | `config.json` | 4418 | `b5934e0d…` | the hub |
| | | `merges.txt` | 524619 | `9fd691f7…` | the hub |
| | | `model.safetensors` | 612983940 | `4dbe0399…` | the hub |
| | | `preprocessor_config.json` | 520 | `9f996516…` | shipped: `perception/detection/` |
| | | `special_tokens_map.json` | 460 | `f118ab3a…` | the hub |
| | | `tokenizer_config.json` | 775 | `da35acee…` | the hub |
| | | `vocab.json` | 1059962 | `e089ad92…` | the hub |

The full hashes are `files_sha256` in `semantics.json`.

### The shipped file

`perception/detection/preprocessor_config.json` is the one model file that is not a plain download: the hub's (sha256
`2010d320…`) re-saved with `OwlViTImageProcessor.from_pretrained(local_files_only=True).save_pretrained()` under
transformers 4.56.1, with no parameter overrides (it normalises the size to 768 x 768). A file shipped under
`perception/<role>/` (the role as `semantics.json` names it: `segmentation`, `detection`) takes the place of the
hub's file of that name, which is never used.

### Setting it up on a machine

1. Download exactly the manifest's hub files at the pinned revisions (about 630 MB) into the machine's model cache:
   the Hugging Face hub layout, at the machine profile's `model_cache`, by default the Hugging Face cache (add
   `--cache-dir <model_cache>` when the profile names another):

   ```
   hf download nvidia/segformer-b0-finetuned-cityscapes-1024-1024 config.json preprocessor_config.json pytorch_model.bin --revision 21b3847fae21ddee674abd31129307b6a1235bd9
   hf download google/owlvit-base-patch32 config.json merges.txt model.safetensors special_tokens_map.json tokenizer_config.json vocab.json --revision cbc355fb364588351c5d51c7f74465e8e7ec6f72
   ```

   The detection `preprocessor_config.json` is not downloaded: the shipped one replaces it. `hf` is the command line
   of the `huggingface-hub` package, the release `configs/requirements/requirements-perception.txt` pins and the 1.x releases alike.
2. In the method's venv, an environment of its own that the machine profile's `method_python` names (not the checkout's
   `.venv-method`, which `scripts/setup.sh` re-syncs exactly to `uv.lock`, removing what else is installed, and not one
   with this workspace's packages installed: `METHOD_PATH_LEAK`): `pip install -r configs/requirements/requirements-perception.txt`. Its
   pins are the versions of the runs that used this configuration, and the families' runtimes (their `RUNTIME`)
   require exactly the same ones (the development repository's `tests/test_perception_pins.py` keeps the two equal;
   that test is not part of this release).
3. Build the inputs, `./mapnav inputs --area C` (`--force` rebuilds them). The runner assembles each model's folder
   in the area's inputs, `models/segmentation/` and `models/detection/`, from exactly the declared files: the hub's as
   links to the files of the snapshot in the model cache (the snapshot's other files are never used), the shipped one
   as a copy. Every file's sha256 is checked against `semantics.json` (a file that differs stops the build), INPUTS.json
   records each file's source and sha256, the built `semantics.json` names the assembled folders, and every run checks
   the files again. Until the files are in the model cache, `./mapnav machine` and the built inputs name what a full
   run still needs, with the exact download command; placement runs need no semantics.

### Other detectors: the variants (`perception/variants/`)

Each variant is `semantics.json` with another detection model: the same device, segmentation model, label map,
queries and thresholds. To run one, build its inputs into a folder of their own and give a run those inputs:
`./mapnav inputs --area C --semantics data/assets/perception/variants/<file> --root <folder>`, then `./mapnav run ...
--inputs <folder>`. INPUTS.json records the configuration and its sha256 as the source `semantics`.

| Variant | Family | Detection model | Files (sha256: the variant's `files_sha256`) |
|---|---|---|---|
| `owlv2.json` | `owlv2`, built in | `google/owlv2-base-patch16-ensemble` @ `cfd3195ba4ea9592eec887ded089f4c08eff231d` | 7 from the hub, about 622 MB |
| `grounding_dino_tiny.json` | `grounding_dino`, built in | `IDEA-Research/grounding-dino-tiny` @ `a2bb814dd30d776dcf7e30523b00659f4f141c71` | 5 from the hub, about 690 MB |
| `yolo_world_s.json` | `yolo_world`, a method plug-in (`framework/plugins/mapnav_yolo_world.py`) | Ultralytics' `yolov8s-worldv2.pt` (release v8.4.0) and OpenAI CLIP's `ViT-B-32.pt` text encoder | 2 from their `sources` URLs, into the file store, about 380 MB |

Setting one up:
- OWLv2 and Grounding DINO: their hub files, as in step 1 (each declared file, no other; the families read nothing
  else):

  ```
  hf download google/owlv2-base-patch16-ensemble config.json merges.txt model.safetensors preprocessor_config.json special_tokens_map.json tokenizer_config.json vocab.json --revision cfd3195ba4ea9592eec887ded089f4c08eff231d
  hf download IDEA-Research/grounding-dino-tiny config.json model.safetensors preprocessor_config.json tokenizer.json tokenizer_config.json --revision a2bb814dd30d776dcf7e30523b00659f4f141c71
  ```

  Requirements: `configs/requirements/requirements-perception.txt`. Grounding DINO's runtime also pins Pillow, whose resize makes its
  pixels (`semantic_families/grounding_dino.py`, `RUNTIME`); `configs/requirements/requirements.txt`, which the perception requirement
  files read, pins the same version, and the family refuses to load with another
  Pillow, naming the version.
- YOLO-World: its two files are not on the Hugging Face Hub. `./mapnav models --fetch --semantics
  data/assets/perception/variants/yolo_world_s.json` downloads them from their `sources` URLs into the machine's file
  store (the profile's `file_store`, by default `~/.cache/mapnav/files`), as `<file_store>/sha256/<hex>/<file>`:
  each to a temporary file there, checked against the manifest's sha256 (CLIP's URL names its sha256, which must be
  the manifest's before anything is downloaded), then renamed into place. Requirements, in two steps so that one
  distribution provides `cv2` (ultralytics declares opencv-python, which pip would install into the same `cv2/`
  folder as the pinned headless build; the files say why and pin the versions, and the plug-in refuses to load when
  another distribution provides `cv2`):

  ```
  pip install -r configs/requirements/requirements-perception-yolo-world.txt
  pip install --no-deps -r configs/requirements/requirements-perception-yolo-world-no-deps.txt
  ```

  The runner and the method import the plug-in from this repository's `framework/plugins/` folder:

  ```
  PYTHONPATH=framework/plugins ./mapnav inputs --area C --semantics data/assets/perception/variants/yolo_world_s.json --root <folder> --method-plugin mapnav_yolo_world
  PYTHONPATH=framework/plugins ./mapnav run --harness <h> --episode <e> --inputs <folder> --method-plugin mapnav_yolo_world ...
  ```

  **License:** ultralytics, its CLIP fork and the YOLO-World weights are AGPL-3.0 (Ultralytics also sells an
  Enterprise License); OpenAI's CLIP code is MIT and the ViT-B/32 weights carry no license file of their own. A run
  with this family uses them under those terms; the plug-in, part of this repository, only calls them.

What is not validated for these families:
- The thresholds and the queries are the OWL-ViT runs'. The families' scores are on different scales (OWLv2: the
  sigmoid of the best query's logit; Grounding DINO: the mean probability of the query's tokens, the original
  evaluation's rule, `semantic_families/grounding_dino.py`; YOLO-World: the sigmoid class score), so `minimum_score`
  0.3 does not carry over.
- The families were compared with their libraries on the CPU only; every configuration here runs on `cuda:0`. On CUDA the libraries' own steps may
  differ from the families' (ultralytics divides the frame by 255 on the GPU, the plug-in in numpy), so CUDA parity
  is open.
- Grounding DINO scores a query by all its tokens, and under BERT "a person" is two tokens, the article that every
  query shares and the noun; the original evaluation prompts with bare nouns ("person").
- One result row has one perception (`mapnav_eval.score.row_identity`: `perception_sha256`, over the semantics
  configuration's file and the method plug-ins' files); a row that mixes two is refused, never averaged. The runner
  sets no row label, so two configurations of one harness fall into one row and are refused there: they cannot yet be
  compared as two rows. Each run's report names the configuration (`inputs.semantics`: its file and sha256) and keeps
  the inputs' sha256, which cover the built configuration.
