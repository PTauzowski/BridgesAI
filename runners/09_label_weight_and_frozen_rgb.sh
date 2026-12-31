#!/usr/bin/env bash
# Controls for the label loss: other weights, the gradient stop for all seeds, and labels on the frozen RGB model.
#
# Paper: Section 4.4, Table 7. About 20 h.
#   joint_lambda0.03, joint_lambda0.3   label weight 0.03 and 0.3 instead of 0.1 (seed 29, trained from the start)
#   joint_stop10k                       label gradient stopped at step 10,000 (seeds 17 and 43; seed 29 is in 08)
#   joint_stop10k_reset                 the same with the opacity reset (three seeds)
#   joint_frozen_rgb                    class scores trained on the finished RGB model, whose Gaussians do not change
# Needs: 02, 03, 06.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
NEARS="$NEAR_DEFAULT $NEAR_RULE $NEAR_REPORTED"
evaluate_both() { for near in $NEARS; do evaluate_images "$1" $near; evaluate_labels "$1" $near "${@:2}"; done; }

for weight in 0.03 0.3; do
  m=joint_lambda${weight}_s29; script=(train_joint_variant.py --lambda-final $weight -- train_joint_model.py)
  train_joint_prefix $m "${script[@]}"
  train_joint_rest $m $m "$(joint_config 29)" "${script[@]}"
  evaluate_both $m --lambda-final $weight
done

for s in $SEEDS; do
  train_joint_rest joint_stop10k_s$s joint_s$s "$(stop10k_config $s)"
  evaluate_both joint_stop10k_s$s
  train_joint_rest joint_stop10k_reset_s$s joint_reset_s$s "$(stop10k_config $s)" \
    train_with_changes.py train --script train_joint_model.py --restore-opacity-reset --
  evaluate_both joint_stop10k_reset_s$s
done

for s in $SEEDS; do
  m=joint_frozen_rgb_s$s; out=$RUNS/ours/$m
  if [ ! -f "$(checkpoint $m)" ]; then
    redo "$out"; log "train $m"
    timed "$out" "$PY_OURS" scripts/train_labels_on_frozen_rgb.py --rgb-checkpoint "$(checkpoint rgb_s$s)" --seed $s \
      --split-path $SPLIT --output-dir "$out"
  fi
  evaluate_both $m
done
log "done"
