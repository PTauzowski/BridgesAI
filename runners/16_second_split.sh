#!/usr/bin/env bash
# Repeat the comparison on the second split: other held-out views, initial points from training images only.
#
# Paper: Sections 3.3 and 4.8, Table 13; the memory column of Table 17 (seed 29). About 11 h per seed.
# Near planes: 0.01; 0.187025 (the rule on this split); 0.19494 (the 0.2 of the first split in the units of this split, used in
# Table 13); 0.2 (fixed in the renderer of Gaussian Grouping).
# Output: $WORK/second_split/runs/ (same layout as $RUNS) and $RESULTS/second_split/. Needs: 01 and the installed baselines.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
export SPLIT=$SECOND_SPLIT EXPORT=$WORK/second_split/export EVAL_IMAGES=$WORK/second_split/eval_images RUNS=$WORK/second_split/runs
MAIN=0.19494; NEARS="$NEAR_DEFAULT 0.187025 $MAIN 0.2"
B=$RUNS/baselines; O=$RESULTS/second_split; mkdir -p "$RUNS" "$O"

for s in $SEEDS; do
  # our models
  train_rgb plain_s$s "$(plain_config $s)"
  train_rgb rgb_s$s "$(rgb_config $s)"
  train_joint_prefix joint_s$s
  train_joint_rest joint_s$s joint_s$s "$(joint_config $s)"
  for near in $NEARS; do
    for model in plain rgb joint; do evaluate_images ${model}_s$s $near; done
    evaluate_labels joint_s$s $near
  done
  # baselines
  for model in nerfacto nerfacto-noapp semantic-nerf semantic-nerf-noapp; do
    nerf $model $s default axial0.187025 axial$MAIN axial0.2
  done
  gaussian_grouping $s
  segformer_train $s "$EXPORT" $B/segformer/s$s/train
  segformer_predict $B/segformer/s$s/train "$EVAL_IMAGES" $B/segformer/s$s/on_photos --no-rgb-metrics
  segformer_predict $B/segformer/s$s/train $B/nerfacto/s$s/axial$MAIN/renders/rgb $B/segformer/s$s/on_nerfacto_axial$MAIN
  segformer_predict $B/segformer/s$s/train "$(our_renders rgb_s$s $MAIN)" $B/segformer/s$s/on_our_renders
done

log "Table 13"
cpu "$PY_OURS" scripts/collect_second_split.py --root "$RUNS" --output-dir "$O"
mapfile -t scored < <(find "$B" -name evaluation.json | sort)
cpu "$PY_OURS" scripts/per_view_confusion.py --split-path $SPLIT --package "${scored[@]}" --output-dir "$O/confusion"
cpu "$PY_OURS" scripts/second_split_tables.py --collected "$O" --confusion "$O/confusion" --output-dir "$O/tables"
log "done"
