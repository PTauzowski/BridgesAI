#!/usr/bin/env bash
# Can a change of the training replace the near plane? Models with the opacity reset, and three other changes.
#
# Paper: Sections 3.4 and 4.1, Table 1 (rows with the reset). About 2.2 h per model, 45 h in total.
#   <model>_reset_s<seed>          plain, RGB and joint model with the opacity reset of the original 3DGS code
#   plain_trainnear0.2_s29         trained with the near plane 0.2
#   plain_refinestop10k_s29        densification ends at step 10,000 instead of 15,000
#   surfel_plain, surfel_rgb       flat Gaussians as in 2D Gaussian Splatting, three seeds
# Needs: 00.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh

# The log of a training must show exactly the expected resets.
check_resets() {
  local got; got=$(awk '/opacity reset at strategy step/ { for (i = 1; i < NF; i++) if ($i == "step") print $(i + 1) }' "$1" | xargs)
  [ "$got" = "$2" ] || { log "expected resets at [$2], found [$got] in $1"; exit 1; }
}
JOINT_RESET=(train_with_changes.py train --script train_joint_model.py --restore-opacity-reset --)
for s in $SEEDS; do
  train_rgb plain_reset_s$s "$(plain_config $s)" --restore-opacity-reset
  train_rgb rgb_reset_s$s "$(rgb_config $s)" --restore-opacity-reset
  check_resets $RUNS/ours/plain_reset_s$s.train.log "3000 6000 9000 12000"
  check_resets $RUNS/ours/rgb_reset_s$s.train.log "3000 6000 9000 12000"
  train_joint_prefix joint_reset_s$s "${JOINT_RESET[@]}"
  check_resets $RUNS/ours/joint_reset_s$s/prefix.train.log "3000 6000 9000"
  train_joint_rest joint_reset_s$s joint_reset_s$s "$(joint_config $s)" "${JOINT_RESET[@]}"
  check_resets $RUNS/ours/joint_reset_s$s/continue.train.log "12000"
  for near in $NEAR_DEFAULT 0.05 0.1 $NEAR_RULE $NEAR_REPORTED; do
    for model in plain rgb joint; do evaluate_images ${model}_reset_s$s $near; done
    evaluate_labels joint_reset_s$s $near
  done
done

train_rgb plain_trainnear0.2_s29 "$(plain_config 29)" --render-near-plane 0.2
train_rgb plain_refinestop10k_s29 "$(plain_config 29)" --refine-stop 10000
for near in $NEAR_DEFAULT $NEAR_RULE $NEAR_REPORTED; do
  evaluate_images plain_trainnear0.2_s29 $near
  evaluate_images plain_refinestop10k_s29 $near
done

for s in $SEEDS; do
  for model in plain rgb; do
    m=surfel_${model}_s$s; out=$RUNS/ours/$m
    if [ ! -f "$(checkpoint $m)" ]; then
      redo "$out"; log "train $m"
      timed "$out" "$PY_OURS" scripts/train_surfel_model.py train -- --arm-config "$(${model}_config $s)" \
        --split-path $SPLIT --output-dir "$out"
    fi
    for near in $NEAR_DEFAULT $NEAR_RULE $NEAR_REPORTED; do evaluate_images $m $near --surface; done
  done
done
log "done"
