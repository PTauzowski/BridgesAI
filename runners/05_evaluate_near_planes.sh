#!/usr/bin/env bash
# Render the held-out views at several near planes and score them. No training. About 2 min per evaluation, 3 h in total.
#
# Paper: Section 4.1, Table 1 (near planes 0.01, rule, 0.2), Table 2 (0.01 to 0.5, seeds 29 and 43), Figures 5 and 10; the
# joint model at 0.01 and 0.2 is also the first row of Tables 5 and 6.
# Output: $RUNS/ours/<model>/eval/rgb_near<N>/metrics.json and sem_near<N>/semantic_metrics.json, with the rendered views.
# Needs: 02, 03.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh

for s in $SEEDS; do
  for near in $NEAR_DEFAULT 0.05 0.1 $NEAR_RULE $NEAR_REPORTED; do
    for model in plain rgb joint; do evaluate_images ${model}_s$s $near; done
    evaluate_labels joint_s$s $near
  done
done
for s in 29 43; do                    # Table 2: the remaining values
  for near in 0.02 0.3 0.5; do
    evaluate_images plain_s$s $near
    evaluate_images rgb_s$s $near
  done
done
log "done"
