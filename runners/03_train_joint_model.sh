#!/usr/bin/env bash
# Train the joint model: colours and class scores on the same Gaussians.
#
# Paper: Sections 3.7 and 3.8. Three seeds, about 2.2 h per seed. The training has two parts: steps 1 to 10,000, which all
# variants of 08_label_gradient_study.sh share, and the rest, in which the label loss keeps changing the geometry.
# Output: $RUNS/ours/joint_s<seed>/{prefix,continue}/checkpoints/. Needs: 00.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh

for s in $SEEDS; do
  train_joint_prefix joint_s$s
  train_joint_rest joint_s$s joint_s$s "$(joint_config $s)"
done
log "done"
