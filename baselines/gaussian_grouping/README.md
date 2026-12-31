# Gaussian Grouping baseline (`baselines/gaussian_grouping`)

Gaussian Grouping (Ye et al., ECCV 2024), official code
[lkeab/gaussian-grouping](https://github.com/lkeab/gaussian-grouping) at commit
`0ab60afed3385b717c985af1d30a20f7b0884c89`, trained on the shared export with our ground-truth label
masks in place of SAM/DEVA masks. It follows the rules of all baselines here: same split, same
export, same evaluation script, authors' defaults unless the comparison forces a change.

## What is used unchanged

`train.py` with `config/gaussian_dataset/train.json`: 30k iterations, standard 3DGS schedule
(densification until 10k), a 16-d identity encoding per Gaussian, a 1x1-conv classifier
(Adam 5e-4), the 2D identity loss CE/ln(C) with weight 1, and the 3D KNN regulariser every 5 steps
(k = 5, weight 2, 1000 samples from at most 200k Gaussians). `train.py` reads `num_classes` from the
config file (a CLI value is overwritten), so `train_icshm.json` is GG's `train.json` with
`num_classes` 256 -> **5** (ids 0-4, as in the export and the evaluator) and nothing else changed. Besides
sizing the classifier, C enters the loss normalisation (CE / ln C, 3D term / C); 256 is GG's choice for
SAM instance ids and 5 is the class count of this task.

## Scene (`build_scene.py`, CPU)

Only the 328 training frames, at the export's size (1320 x 989; GG would only downscale above
1600 px, and nerfacto/Semantic-NeRF also train at full size), so GG runs with `-r 1` and masks are
never resized. `images/` are RGBA with alpha = undistortion validity mask. `object_mask/` holds the
class ids of the 228 labelled frames; every pixel of the 100 unlabelled frames and every invalid pixel
is 255. `sparse/0` is the export's PINHOLE camera and training poses (the export's normalised frame,
so held-out cameras need no transform); the initial cloud is the shared one. No held-out image, mask
or camera is in the scene.

## Patches (`gg_icshm.patch`, applied to the GG checkout)

1. **Ignore label.** `CrossEntropyLoss(ignore_index=255)`, averaged over labelled pixels only (0 on
   unlabelled frames). The 3D regulariser reads only positions and the classifier, never masks.
2. **Seed.** `--seed` CLI argument passed to `safe_state` (upstream seeds 0); seeds 29, 43, 17.
3. **Valid pixels in the RGB loss.** The render is multiplied by the image alpha (validity mask), as
   the ground truth already is in GG's `Camera`. This needs the upstream 3DGS fix of the alpha check in
   `utils/camera_utils.py` (`shape[0] == 4`; GG tests `shape[1]`, so alpha was never read) and keeping
   the mask on the camera. nerfacto and Semantic-NeRF likewise sample only valid pixels.
4. **Build fix.** `#include <cstdint>` in the rasteriser (`rasterizer_impl.h`), needed by gcc 13; the
   same fix as in the upstream 3DGS rasteriser.

## Rendering (`render_eval.py`)

Loads `point_cloud.ply` and `classifier.pth`, builds each camera of `eval_cameras.json` exactly as GG's
`Camera` does (principal point checked to be the image centre, which the rasteriser assumes), renders
with GG's renderer (black background, as in training) and writes `rgb/`, `semantic/` (raw argmax ids)
and `render_record.json` (per-view time including the classifier, peak VRAM).

## Setup and running

```bash
git clone https://github.com/lkeab/gaussian-grouping $GG_ROOT
git -C $GG_ROOT checkout 0ab60af
git -C $GG_ROOT submodule update --init --recursive
git -C $GG_ROOT apply $PWD/baselines/gaussian_grouping/gg_icshm.patch
```

Environment `PY_GG`: PyTorch 2.5.1 (CUDA 12.4), the two CUDA extensions of the Gaussian Grouping repository built for it, and
plyfile, opencv-python-headless, scikit-learn and wandb (not used for logging, only imported). `runners/12_gaussian_grouping.sh`
builds the scene, trains three seeds, renders the held-out views and scores them.
