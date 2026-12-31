# Scores of our runs

Tab-separated tables with the scores behind the paper. Near planes are given in units of the normalised scene (one unit is
about 830 m). "First split" and "second split" are the two choices of held-out views (Sections 3.2 and 3.3).

| File | Content | Paper |
| --- | --- | --- |
| `our_models_first_split.tsv` | our models at several near planes, one row per seed and set of views | Tables 1, 5 to 7 |
| `baselines_first_split.tsv` | nerfacto, Semantic-NeRF, Gaussian Grouping and SegFormer | Tables 10, 12 |
| `second_split_mean_over_seeds.tsv` | all methods on the second split | Table 13 |
| `table4_rule_sensitivity.tsv` | near-plane rule with other quantiles | Table 4 |
| `table9_cable_centrelines.tsv` | cable labels against cables and hangers drawn by hand | Table 9 |
| `table11_bootstrap_intervals.tsv` | paired differences between methods with 90% intervals | Table 11 |
| `dtu_per_scan.tsv` | DTU errors in mm for every scan and seed | Table 14 |
| `table16_bridge_clouds.tsv` | point clouds of the bridge | Table 16 |
| `training_view_scores.tsv` | scores on training views and held-out views | Section 4.3 |
| `model_hashes.tsv` | SHA-256 of model files (step 30,000) | Section 3.13 |

## Columns

- `psnr`, `pooled_psnr`: PSNR in dB from the squared error of all valid pixels of a set of views. `mean_view_psnr`: mean of the PSNR values
  of the views. `lowest_view_psnr`, `min_view_psnr`: the worst view. `failed`, `views_below_12dB`: number of views below 12 dB.
- `ssim`, `lpips` (AlexNet): means over the views.
- `miou`, `structural_miou`: mean IoU of deck, cable, tower and foundation. `iou_*`, `*_iou`: IoU of one class.
- `gpu`: GPU on which the model was evaluated.
- An empty cell means that the score does not exist for this method or was not computed.

## Names of the models

`plain`, `rgb` and `joint` are the three models of the paper. `_reset`: trained with the opacity reset. `joint_stop10k`,
`joint_stop20k`, `joint_stop25k`: the label gradient changes only the class scores after this step. `joint_opacity_only`,
`joint_no_opacity`: after step 25,000 the label gradient reaches only the opacity, or everything except the opacity.
`joint_lambda0.03`, `joint_lambda0.3`: other label weights. `joint_frozen_rgb`, `frozen_rgb`: class scores trained on the finished
RGB model. `joint_prefix10k`: the joint model after 10,000 steps. `-noapp`: without appearance codes.

`setting` and `render` in the tables of the other methods: `constant0.2` is a constant distance along the ray, `axial0.2` the
same plane as the near plane of our models, `default` the lower bound of nerfstudio. For SegFormer they name the images it was applied to.

## Bootstrap intervals

`mean_diff` is the first method minus the second, as the mean over views and seeds. The pairs `*_lo`, `*_hi` are 90% intervals from four ways to
draw the views again: `iid90` draws all pairs of view and seed, `view30` draws views and keeps their three seeds together (used
in the paper), `group` draws groups of consecutive frames, `mbb5` draws blocks of five consecutive views.

## DTU

`accuracy_mm` is the mean distance from the reconstruction to the scan, `completeness_mm` from the scan to the reconstruction,
`overall_mm` their mean. `ours/plain` and `ours/rgb` are the models with 3D Gaussians, `ours/surfel_*` those with flat Gaussians,
`colmap` the COLMAP point cloud and `colmap_mesh` the mesh made from it. For nerfacto only the means over the 15 scans are in the paper.

## Model hashes

`_s17`, `_s29`, `_s43` is the seed. The two-model system combines the `rgb` and `joint` model of the same seed. The list contains
the models whose sums were recorded when the experiments were made; it does not cover every variant.
