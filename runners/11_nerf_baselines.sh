#!/usr/bin/env bash
# Neural radiance fields: nerfacto and Semantic-NeRF, each with and without appearance codes.
#
# Paper: Section 3.10, Tables 10 to 12, Figures 15 and 16. Three seeds, about 1 h per model with its renders (12 models).
# nerfstudio 1.1.5 with the data reader and the Semantic-NeRF head in baselines/nerfstudio.
# Every model is trained once and rendered with three lower bounds of the ray:
#   default      nerfstudio's own
#   axial0.2     the same plane as the near plane of our models; used in the tables of the paper
#   constant0.2  a constant distance along the ray (control; also the input of SegFormer in 13 and of Table 9)
# Output: $RUNS/baselines/<model>/s<seed>/<bound>/{renders/,package/,evaluation.json}. Needs: 00.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh

for s in $SEEDS; do
  for model in nerfacto nerfacto-noapp semantic-nerf semantic-nerf-noapp; do
    nerf $model $s default axial0.2 constant0.2
  done
done
log "done"
