#!/usr/bin/env bash
# Train plain 3D Gaussian splatting and the RGB model (plain splatting with the footprint regulariser).
#
# Paper: Sections 3.4 and 3.5. Three seeds, 30,000 steps, about 2.2 h per model on an RTX A6000 (13 h in total).
# As released, gsplat 1.5.3 never resets the opacities, so these models are trained without the reset;
# 06_train_with_opacity_reset_and_other_changes.sh trains them with it.
# Output: $RUNS/ours/{plain,rgb}_s<seed>/checkpoints/step_30000.pt. Needs: 00.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh

for s in $SEEDS; do
  train_rgb plain_s$s "$(plain_config $s)"
  train_rgb rgb_s$s "$(rgb_config $s)"
done
log "done"
