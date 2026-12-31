#!/usr/bin/env bash
# 2D segmentation: SegFormer-B5, fine-tuned on the 228 labelled training photographs, applied to photographs and renders.
#
# Paper: Sections 3.10 and 4.7, Tables 9, 10 and 12, Figures 16 and 17. Three seeds, about 1.3 h per seed.
#   on_photos                    the held-out photographs: an upper reference, no method that renders the view has them
#   on_our_renders               renders of the RGB model at the near plane 0.2
#   on_nerfacto_constant0.2      renders of nerfacto with the constant ray bound
#   segformer-photos-and-renders a model trained on the photographs AND on renders of the same training views (seed 29)
# The start weights (nvidia/segformer-b5-finetuned-ade-640-640) are downloaded from Hugging Face at the first start.
# Needs: 00, 02, 05, 11.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
B=$RUNS/baselines

for s in $SEEDS; do
  segformer_train $s "$EXPORT" $B/segformer/s$s/train
  segformer_predict $B/segformer/s$s/train "$EVAL_IMAGES" $B/segformer/s$s/on_photos --no-rgb-metrics
  segformer_predict $B/segformer/s$s/train "$(our_renders rgb_s$s $NEAR_REPORTED)" $B/segformer/s$s/on_our_renders
  segformer_predict $B/segformer/s$s/train $B/nerfacto/s$s/constant0.2/renders/rgb $B/segformer/s$s/on_nerfacto_constant0.2
done

D=$WORK/segformer_photos_and_renders; M=$B/segformer-photos-and-renders/s29
if [ ! -f "$D/renders/render_record.json" ]; then
  gpu_free; log "render the labelled training views with the RGB model"
  "$PY_OURS" scripts/render_views.py save --model rgb_s29 --frames train_labeled --near $NEAR_REPORTED --output-dir "$D/renders"
fi
[ -f "$D/export/transforms.json" ] || cpu "$PY_OURS" scripts/export_photos_and_renders.py --export "$EXPORT" \
  --renders "$D/renders" --output-dir "$D/export"
segformer_train 29 "$D/export" $M/train
segformer_predict $M/train "$EVAL_IMAGES" $M/on_photos --no-rgb-metrics
segformer_predict $M/train "$(our_renders rgb_s29 $NEAR_REPORTED)" $M/on_our_renders
segformer_predict $M/train $B/nerfacto/s29/constant0.2/renders/rgb $M/on_nerfacto_constant0.2
log "done"
