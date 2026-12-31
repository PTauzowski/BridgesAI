#!/usr/bin/env bash
# Where may the label loss move the Gaussians? Five variants of the joint model, seed 29.
#
# Paper: Sections 3.8 and 4.2 to 4.4, Tables 5 (near plane 0.01) and 6 (0.2), Figure 9. About 1.7 h per variant.
# All variants continue the first 10,000 steps of the joint model of 03:
#   joint_stop10k, joint_stop20k, joint_stop25k   after that step the label loss trains only the class scores
#   joint_opacity_only                            after step 25,000 the label gradient still reaches the opacity, nothing else
#   joint_no_opacity                              after step 25,000 it reaches position, rotation and scale, not the opacity
# In the paper the variants with a change at 20,000 or 25,000 continued the joint model from those steps. Here every variant
# runs from step 10,000 with the same rule. Up to the change it does the same as the joint model, except for the small
# differences between two runs of the same training (README.md, "Differences between runs").
# Needs: 03, 05.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
S=29

train_joint_rest joint_stop10k_s$S joint_s$S "$(stop10k_config $S)"
for near in $NEAR_DEFAULT $NEAR_RULE $NEAR_REPORTED; do
  evaluate_images joint_stop10k_s$S $near; evaluate_labels joint_stop10k_s$S $near
done

variant() {  # <name> <flags of train_joint_variant.py>
  local model=$1_s$S; shift
  train_joint_rest $model joint_s$S "$(joint_config $S)" train_joint_variant.py "$@" -- train_joint_model.py
  # the evaluation gets the same step, because the checkpoint stores a hash of the changed config
  for near in $NEAR_DEFAULT $NEAR_REPORTED; do
    evaluate_images $model $near; evaluate_labels $model $near --decouple-after-step "$2"
  done
}
variant joint_stop20k      --decouple-after-step 20000
variant joint_stop25k      --decouple-after-step 25000
variant joint_opacity_only --decouple-after-step 25000 --routes opacity_logits
variant joint_no_opacity   --decouple-after-step 25000 --routes means quats log_scales
log "done"
