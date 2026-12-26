# Third-Party Notices

This repository distributes original MapNavBench code under the MIT License (see `LICENSE`) together with the
following third-party components and dataset attribution notes:

## 1. MIP (Minimal-Interface Probe)
- Location: `harnesses/ours/mip_nav/src/mip_nav/mip_code/` (see `UPSTREAM.md` and `LICENSE` in that directory).
- Upstream: https://github.com/jianzhou0420/MIP (Zhou, Zhao et al., "Embodied Agents Take Control", arXiv:2607.26148).
- License: MIT License (Copyright (c) 2026 Jian Zhou).

## 2. NavVerse Path-Following Derivatives
- Location: `framework/eval/src/mapnav_eval/sim/followers/navverse.py` (see `framework/eval/NOTICE`), derived from
  `navverse/path_following.py` of NavVerse-Benchmark (https://github.com/UMich-CURLY/NavVerse-Benchmark) at commit
  `8b89bfe`.
- License: Apache License 2.0 (`framework/eval/licenses/NavVerse-Apache-2.0.txt`).

## 3. Nav2 Path-Following and Goal-Checker Derivatives
- Location: `framework/eval/src/mapnav_eval/sim/followers/nav2_rpp.py` (see `framework/eval/NOTICE`), derived from Nav2
  (https://github.com/ros-navigation/navigation2, branch jazzy at commit `58e4019e`): its regulated pure pursuit
  controller and geometry utilities under the Apache License 2.0, and `nav2_controller/plugins/simple_goal_checker.cpp`
  under the BSD 3-Clause License.
- Test stand-in: `framework/eval/tests/data/followers/nav2_rpp_reference/stub/tf2/utils.h` repeats the yaw arithmetic
  of geometry2's `tf2/impl/utils.hpp` (Copyright 2014 Open Source Robotics Foundation, Inc.), Apache License 2.0.
- License texts: `framework/eval/licenses/Nav2-Apache-2.0.txt`, `framework/eval/licenses/Nav2-simple_goal_checker-BSD-3-Clause.txt`.

## 4. Bundled MapLadder Fonts
- Location: `framework/mapladder/fonts/` (indexed in `FONTS.tsv`).
- `Caveat[wght].ttf`: SIL Open Font License 1.1 (`framework/mapladder/fonts/Caveat-OFL.txt`;
  upstream: https://github.com/googlefonts/caveat).
- `DejaVuSans.ttf`, `DejaVuSans-Bold.ttf`: the Bitstream Vera Fonts licence, with DejaVu's own changes in the public
  domain, and the Arev Fonts licence (both fonts include Arev glyphs; full text appended to
  `framework/mapladder/fonts/DejaVu-LICENSE.txt`, extracted from the bundled font's OpenType `name` record 13;
  upstream: https://dejavu-fonts.github.io/License.html).

## 5. Robot Body Records and Robot Cards
- **Robot body records (`data/robots/bodies/`):** project-authored JSON files, released under the MIT License
  (`LICENSE`).
  - `go2/body.json`, `go2/geometry-record.json`, `go2/step-record.json`, `go2/step-record-locomotion.json` — the
    project's body probe measurements of the Unitree Go2 in Isaac Sim 5.1 (NVIDIA's Isaac Lab Go2 asset): the
    body's summary, its link geometry and its step-up and step-down trials.
  - `point/body.json` — the point carrier, a project-defined capsule body with no robot in the simulator.
  - `isolation_point/body.json` — the point carrier with its executor's failures removed, project-defined.
- **Robot cards (`data/robots/cards/`):** five project-authored JSON metadata cards, released under the MIT License
  (`LICENSE`). Each fact a card quotes names its source in the card.
  - `ideal_point.json` — the idealized control card; it describes no particular body.
  - `go2_harness.json` — Unitree Go2: body facts from Unitree's public Go2 page; limits measured by the body records
    above.
  - `spot_navverse.json` — Boston Dynamics Spot: body facts from Boston Dynamics' public product page and Spot SDK
    documentation; the facts of its walking policy are read from NavVerse-Benchmark's configuration at commit
    `8b89bfe`, cited by file and line (see section 2).
  - `g1_isaaclab_rough.json` — Unitree G1: body facts from Unitree's public G1 page; the facts of its walking policy
    are read from Isaac Lab 2.3.2's rough-terrain configuration, cited by file and line.
  - `b2_unitree.json` — Unitree B2: facts from Unitree's public B2 page.

## 6. CARLA Open Street Area Assets (`area_C`, `mlA`, `mlC`)
- Provenance: Rendered/derived from CARLA simulator 0.9.15, map Town15 assets (https://carla.org/).
- Documentation and exemplar pictures: the 12 images in `framework/mapladder/refs/exemplar/` (6) and
  `framework/mapladder/docs/vis/` (6) derive from open street area `area_C` (see `framework/mapladder/docs/EXEMPLAR_SOURCES.md` and
  `framework/mapladder/refs/MANIFEST.tsv`).
- License: the example-area data and pictures shipped here (`data/truth/area_C/`, `data/areas/area_C/`, the
  `mlA` and `mlC` manifests and pins, and the 12 images above) are released under CC BY 4.0, as the dataset
  releases its street areas and its practice areas `mlA` and `mlC`; credit: CARLA simulator 0.9.15, map Town15, by
  the CARLA team (CC BY).

## 7. GRScenes-100 Open Home Scene Pin (`mlH2`)
- Location: `framework/eval/src/mapnav_eval/scenes/grscenes_pins/home_MV7J6NIKTKJZ2AABAAAAAEI8.json` and
  corresponding `grscenes_reached/` record.
- Provenance: GRScenes-100 (https://github.com/OpenRobotLab/GRScenes), CC BY-NC-SA 4.0. The pin names the scene of
  practice home `mlH2`; the scene data comes from the GRScenes access form.

## 8. World-Ladder IFC Models
- The world ladder's building storeys come from these building models (Sketchfab CC BY 4.0 props and NVIDIA asset
  terms also apply wherever rendered scenes appear):
  - **Sixty5 (`bimsixty5F5`):** Source: the Sixty5 IFC 2x3 models (S1 project), (C) the original authors, shared in
    the community sample test files at
    https://github.com/buildingsmart-community/Community-Sample-Test-Files/tree/main/IFC%202.3.0.1%20(IFC%202x3)/SDK%20-%20S1
    (our copy came through https://huggingface.co/datasets/ifc-bench/ifc-bench); licence: CC BY 4.0
    (https://creativecommons.org/licenses/by/4.0/). Changes: simulator scene, floor 5 plans, construction/earthquake
    worlds and props.
  - **Office (`bimfantasyofficebuilding1F1`):** Source: the IFC model `fantasy_office_building_1`,
    https://huggingface.co/datasets/ifc-bench/ifc-bench/tree/main/projects/fantasy_office_building_1. Copyright (c)
    2025 TUM Students, BIM Fundamentals SS2025. Licence: MIT. Changes: simulator scene, floor 1 plans,
    construction/earthquake worlds and props.
  - **Lake Kegonsa home (`bimlakekegonsahomeF1`):** Source: the IFC model of a Lake Kegonsa house renovation by
    OpeningDesign and its project team, https://github.com/OpeningDesign/Lake_Kegonsa_Home (`Model/Lake_Kegonsa.ifc`);
    licence: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Changes: simulator scene, first-floor
    plans, construction/earthquake worlds and props. Any released derivatives of this model carry CC BY-SA 4.0.
  - **CTR (`bimctrF1`):** Source: the CTR IFC models (1st phase) of a multifamily project by OpeningDesign and the
    entire team associated with the project, https://github.com/OpeningDesign/CTR (`Models & CAD/IFC - CTR`);
    licence: CC BY-SA 4.0 (https://creativecommons.org/licenses/by-sa/4.0/). Changes: simulator scene, first-floor
    plans, construction/earthquake worlds and props. Any released derivatives of this model carry CC BY-SA 4.0.

## 9. Optional YOLO-World Plug-in (`framework/plugins/mapnav_yolo_world.py`)
- The plug-in is part of this repository; a run that names it calls third-party software: `ultralytics` 8.4.170,
  Ultralytics' fork of CLIP (https://github.com/ultralytics/CLIP, commit `a13192f8`) and the YOLO-World v2 weights
  (`yolov8{s,m,l,x}-worldv2.pt`), all AGPL-3.0 (Ultralytics also offers an Enterprise License); OpenAI's CLIP code is
  MIT.
- `configs/requirements/requirements-perception-yolo-world.txt` and `requirements-perception-yolo-world-no-deps.txt`
  name the packages, and the weights download from the URLs in `data/assets/perception/variants/yolo_world_s.json`.
  Using them is under their licences.

## 10. Shipped Perception Processor Configuration
- `data/assets/perception/detection/preprocessor_config.json` is derived from the `preprocessor_config.json` of the
  public model `google/owlvit-base-patch32` (Hugging Face Hub, revision `cbc355fb364588351c5d51c7f74465e8e7ec6f72`):
  the hub's file re-saved by transformers 4.56.1's `OwlViTImageProcessor` with no parameter overrides
  (`data/assets/README.md`, "The shipped file"). License: the model's, the Apache License 2.0.
