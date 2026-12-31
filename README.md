# BridgesAI: semantic 3D Gaussian splatting of a suspension bridge from UAV images

![Rendered view of the bridge and the same view with the predicted labels](docs/rendered_image_and_labels.jpg)

*A view that was not used in training (view 091), rendered by our two-model system. Left: image from the RGB model. Right: the
same image with the labels predicted by the joint model. The data set marks the whole region between the main cable and the deck as cable.*

This repository contains the code for the paper *Semantic 3D Gaussian Splatting of a Suspension Bridge from UAV Images: A
Two-Model System*. From photographs taken by a drone, the method builds a 3D model of the bridge that can be rendered from new
viewpoints, both as an image and as a map of the structural parts: deck, cable, tower and foundation.

- **Two models.** Training the labels together with the colours makes the rendered images worse. We therefore take the image
  from a model trained on colours only (RGB model) and the labels from a second model trained on colours and labels (joint model).
- **Near plane.** A few floating Gaussians close to the camera can spoil a whole view. We remove them with a near plane when
  rendering, and give a rule that finds its value from the training cameras and the sparse points.
- **Comparison.** The same data and the same scoring are used for nerfacto, Semantic-NeRF, Gaussian Grouping, SegFormer, ISENet,
  CasMVSNet and COLMAP.

The folder `runners/` has one commented script for each experiment. The scripts are numbered in the order in which they can be
run. Each one starts with a comment that names the sections, tables and figures of the paper it belongs to, its input, its
output and its approximate time.

The repository contains code, configurations, scores of our runs and SHA-256 sums of our main models. It does not contain the
photographs, the annotations or the trained models. The trained models and the outputs of the runs are available from the
authors on request.

## From the paper to the runners

| Task in the paper | Runner | Tables and figures |
| --- | --- | --- |
| Check the data, make the first split and the inputs of all methods (Sections 3.1, 3.2) | `00_prepare_bridge_data.sh` | |
| Second split (3.3) | `01_prepare_second_split.sh` | |
| Train plain splatting and the RGB model (3.4, 3.5) | `02_train_plain_and_rgb_models.sh` | |
| Train the joint model (3.7, 3.8) | `03_train_joint_model.sh` | |
| Near-plane rule and its sensitivity (3.6, 4.1) | `04_near_plane_rule.sh` | Table 4 |
| Held-out views at different near planes (4.1) | `05_evaluate_near_planes.sh` | Tables 1, 2; Figures 5, 10 |
| Opacity reset and other changes of the training (3.4, 4.1) | `06_train_with_opacity_reset_and_other_changes.sh` | Table 1 |
| What the near plane removes (4.1) | `07_near_plane_cost_and_mechanism.sh` | Table 3; Figures 6, 7 |
| Restricting the gradient of the label loss (4.2 to 4.4) | `08_label_gradient_study.sh` | Tables 5, 6; Figure 9 |
| Label weight, and labels on the frozen RGB model (4.4) | `09_label_weight_and_frozen_rgb.sh` | Table 7 |
| Two-model system (3.9, 4.5) | `10_two_model_system.sh` | Table 8; rows of Tables 10, 12 |
| nerfacto and Semantic-NeRF (3.10, 4.7) | `11_nerf_baselines.sh` | Tables 10 to 12; Figures 15, 16 |
| Gaussian Grouping (3.10, 4.7) | `12_gaussian_grouping.sh` | Tables 9 to 12; Figures 15 to 17 |
| SegFormer on photographs and on renders (3.10, 4.7) | `13_segformer.sh` | Tables 9, 10, 12; Figures 16, 17 |
| Cable labels (4.6.1) | `14_cable_labels.sh` | Table 9; Figure 17 |
| Confidence intervals and scores per view (3.12, 4.7) | `15_bootstrap_intervals.sh` | Table 11; Figures 5, 13 |
| Comparison on the second split (4.8) | `16_second_split.sh` | Table 13; memory in Table 17 |
| Geometry on DTU (3.11, 4.9) | `17_dtu_geometry.sh` | Table 14; Figure 18 |
| CasMVSNet, ISENet and COLMAP (3.10, 4.9) | `18_multi_view_stereo.sh` | Tables 15, 16; Figures 19, 20 |
| Rendering time (3.14, 4.10) | `19_rendering_time.sh` | Table 17 |
| Dimensions of the reconstructed bridge (4.9) | `20_bridge_dimensions.sh` | Figure 21 |
| Scores on the training views (4.3) | `21_training_view_scores.sh` | |
| Agreement of the two models in edges and depth (4.5) | `22_edges_and_depth_agreement.sh` | |
| Collect all scores, draw the remaining figures (4.6.3) | `23_collect_tables_and_figures.sh` | Tables 1, 2, 5 to 8, 10, 12, 14, 17; Figures 8, 11, 14; Video S1 |

The figures that place several methods or label maps side by side (Figures 10, 12, 13 and 15 to 17) were arranged by hand. The
runners write the renders, label maps and scores shown in them, but not the final layout.

## Quick start

```bash
git clone --branch submission https://github.com/PTauzowski/BridgesAI && cd BridgesAI
# install the environments below, then set the data and output folders in runners/config.sh
bash runners/00_prepare_bridge_data.sh
bash runners/02_train_plain_and_rgb_models.sh
bash runners/03_train_joint_model.sh
bash runners/05_evaluate_near_planes.sh
bash runners/10_two_model_system.sh
```

These five steps give the main result: the RGB model, the joint model and the two-model system. The line `Needs:` in each
runner lists the runners that must be finished before it. A runner skips every step whose result already exists, so a stopped
runner can be started again. To try one seed first, use `SEEDS=29 bash runners/...`.

All trainings together take several weeks on one GPU. Most of this time goes to runners 06, 09, 16, 17 and 18. We used an
NVIDIA RTX A6000 (48 GB), and an RTX 4090 (24 GB) for some of the models of runners 09 and 16. SegFormer needs about 30 GB.

## Data

**Bridge.** The images, annotations and cameras were provided to the participants of the IC-SHM 2026 competition. We have no right
to pass them on, so please ask the organisers of the competition for access. `BRIDGE_DATASET` must point to the folder
with `images/`, `json/`, `unlabeled_Images/` and `camera_parameters/`. Runner 00 checks that the data are complete.
Held-out images are never used in training. Runner 13 reads them as input of SegFormer, as a reference only.

**DTU.** `DTU_ROOT` must contain the preprocessed scans distributed with
[2D Gaussian Splatting](https://github.com/hbb1/2d-gaussian-splatting) and, from the
[DTU website](https://roboimagedata.compute.dtu.dk/?page_id=36), the reference points (`Points/stl`) and the observation masks
(`SampleSet/MVS Data/ObsMask`). Runner 18 also needs the MVSNet version of DTU in `mvsnet/`; `baselines/isenet/README.md`
lists the files.

**Weights of other authors.** Runner 13 downloads the start weights of SegFormer from Hugging Face. For CasMVSNet, download the public
DTU weights from [cascade-stereo](https://github.com/alibaba/cascade-stereo) and set `CASMVSNET_WEIGHTS`.

## Environments

The methods need different package versions, so each group has its own Python environment. Linux with an NVIDIA GPU and CUDA 12.4
is assumed. Set the paths in `runners/config.sh`.

| Variable | Used for | Main packages |
| --- | --- | --- |
| `PY_OURS` | our models, all scores and figures | `requirements.txt`: PyTorch 2.5.1, gsplat 1.5.3 |
| `PY_NS`, `NS_TRAIN` | nerfacto, Semantic-NeRF | nerfstudio 1.1.5, tiny-cuda-nn, then `pip install -e baselines/nerfstudio` |
| `PY_SEG` | SegFormer | PyTorch 2.5.1, transformers 4.57.6 |
| `PY_GG`, `GG_ROOT` | Gaussian Grouping | commit `0ab60af` with our patch, see `baselines/gaussian_grouping/README.md` |
| `PY_MVS` | CasMVSNet, ISENet | `baselines/isenet/requirements.txt` |
| `COLMAP_BIN` | COLMAP | COLMAP 3.13 with CUDA |

Only `PY_OURS` is needed for our own models (runners 00 to 10).

## Folders

| Folder | Content |
| --- | --- |
| `runners/` | one script per experiment, `config.sh` (paths and settings) and `lib.sh` (shared functions) |
| `configs/train/` | training configurations, one file per model and seed |
| `configs/experiments/` | settings of the label-gradient study, read by its training scripts |
| `src/icshm/` | the library: data, cameras, training, rendering, scoring |
| `scripts/` | the programs called by the runners |
| `baselines/` | code that connects the other methods to our data and scores |
| `splits/` | the second split; runner 00 writes the first one |
| `reference_results/` | scores of our runs and SHA-256 sums of our models |
| `docs/` | the image at the top of this page |

Some names in the configurations differ from the names in the paper. They are kept because the training scripts compare the
SHA-256 sums of these files before they start.

| Name in the configurations | Name in the paper |
| --- | --- |
| `project_rgb_pr4g_baseline` | plain 3D Gaussian splatting |
| `project_rgb_pr4g_b_global`, `B_global` | RGB model (with the footprint regulariser) |
| `project_semantic_pr5a2_prefix` | joint model, steps 1 to 10,000 |
| `project_semantic_pr5a2_c0_coupled`, `C0` | joint model, steps 10,001 to 30,000 |
| `c1_decoupled`, `C1` | label gradient stopped at step 10,000 |

Comments in some files refer to internal documents that are not part of this repository. They are not needed to run the code.

## Compare your results with ours

`reference_results/` contains the scores behind the tables of the paper, one row per model, seed and set of views. Its
`README.md` explains the files and columns. Runner 23 writes your scores in a similar form to `$RESULTS/tables/`.

### Differences between runs

Two runs of the same training do not give identical models, even with the same seed, because the rasteriser is not deterministic
during training. In our label-gradient study (seed 29, near plane 0.01), a repeated run with the same seed changed the PSNR by up
to 0.62 dB and the mean IoU by about 0.02. At this near plane, a few floating Gaussians can decide the score of a view: two RGB
models trained with seed 17 differed by 1.4 dB on the extrapolation views. Compare means over the three seeds, not single
runs. Rendering a finished model twice gives identical files.

## Optional manual input

Two checks of the paper use lines that we drew by hand. Our drawings are not part of this repository because they were made
on images of the restricted data. The runners skip these steps when the files are missing.

**Cables and hangers (runner 14, Table 9).** `CABLE_MASKS` is a folder with two images of 1320 x 989 pixels per view, where `NN` is a
running number and `F` the frame number:

- `NN_frameF_members.png`: RGBA; every cable and hanger drawn as a thin red line, transparent elsewhere;
- `NN_frameF_not_evaluated.png`: RGBA, optional; everything that is not transparent is left out of the scores.

**Edges of deck and towers (runner 22, Section 4.5).** `BOUNDARY_TRACES` is a JSON file with polylines in image pixels:

```json
{"format": "boundary_traces_v1",
 "traces": [{"image": "K01", "cls": "deck", "uncertain": false, "points": [[10.5, 20.0], [300.0, 24.5]]}]}
```

`cls` is `deck` or `tower`. Runner 22 writes the renders on which the lines are drawn, and the key from image names to views.

## State of the code

The experiments were run with an earlier arrangement of these scripts. For this repository we renamed and reordered them, one runner
per experiment. After that we checked that every runner calls existing programs with valid options and that every input is
written by an earlier step. We did not repeat all trainings with the new arrangement.

## Licence

Our code is released under the MIT licence (`LICENSE`). Some files contain or change code of other authors, which stays under
its own licence:

- `baselines/isenet/isenet/casmvsnet.py`: CasMVSNet, MIT licence (`baselines/isenet/LICENSE.CasMVSNet`);
- `src/icshm/baselines/dtu_eval.py`: port of [DTUeval-python](https://github.com/jzhangbs/DTUeval-python), MIT licence;
- `src/icshm/model/gaussian_model.py`: its initialisation follows the example code of
  [gsplat](https://github.com/nerfstudio-project/gsplat), Apache 2.0 licence;
- `baselines/gaussian_grouping/gg_icshm.patch`: changes to [Gaussian Grouping](https://github.com/lkeab/gaussian-grouping) and
  its rasteriser. Read the licences in that repository before you use them.

The licence does not cover the images and annotations of the bridge, which are not part of this repository.
