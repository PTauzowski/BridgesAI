# Methods we compare with

All methods get the same input and are scored by the same program.

- **Input.** `scripts/export_for_baselines.py` (runner 00) writes the training images, their class maps, the cameras and the
  initial points once. Held-out photographs and their annotations are never part of this export. For the held-out views it
  contains only the cameras.
- **Output.** Every method writes PNG files, `rgb/` and `semantic/` (class numbers 0 to 4), which
  `scripts/evaluate_package.py` scores exactly like our own renders.
- **Settings.** We keep the settings of the authors unless the comparison needs a change. The changes are described in the
  files below and in Section 3.10 of the paper.

| Folder | Method | Runner |
| --- | --- | --- |
| `nerfstudio/` | nerfacto and Semantic-NeRF: plugin for nerfstudio 1.1.5 with a reader for our export, a label head and rendering with a chosen lower bound of the ray; `dtu_nerfacto.py` for DTU | 11, 17 |
| `gaussian_grouping/` | Gaussian Grouping: patch, scene builder and renderer | 12 |
| `seg2d/` | SegFormer-B5: fine-tuning on the labelled training photographs, prediction on photographs and renders | 13 |
| `isenet/` | CasMVSNet, and our reimplementation of ISENet | 18 |

COLMAP is called directly by `scripts/colmap_mvs.py` (runner 18).
