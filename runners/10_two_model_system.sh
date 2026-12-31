#!/usr/bin/env bash
# The two-model system: the image comes from the RGB model, the label map from the joint model.
#
# Paper: Sections 3.9 and 4.5, Table 8, and the row "two-model system" of Tables 10 and 12. About 5 min per package.
# The views are written as PNG files and scored from these files, like every baseline. Two image spaces: undistorted (the
# space of all comparisons between methods) and distorted (the original camera images, Table 8, seed 29). The joint model
# alone is written in the same way.
# Output: $RUNS/ours/{two_model,joint}_s<seed>/{undistorted,distorted}_near<N>/{package/,evaluation.json}
# Needs: 00, 02, 03.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
H=$WORK/heldout

for s in $SEEDS; do
  RGB=$(checkpoint rgb_s$s); JOINT=$(checkpoint joint_s$s); SAME_SCENE=$WORK/heldout/same_scene_s$s.json
  # both models must have been trained in the same normalised scene
  cpu "$PY_OURS" scripts/make_identity_record.py --rgb-checkpoint "$RGB" --semantic-checkpoint "$JOINT" \
    --normalization-sidecar "$H/scene_normalization.json" --output "$SAME_SCENE"
  for near in $NEAR_DEFAULT $NEAR_REPORTED; do
    for space in undistorted distorted; do
      # --released-colmap-dir names a folder that does not exist: the export must work without the data set
      common=(--test-views "$H/validation_60" --normalization-sidecar "$H/scene_normalization.json"
              --train-config "$(eval_config $s)" --output-space $space --device cuda)
      o=$RUNS/ours/two_model_s$s/${space}_near$near
      if [ ! -f "$o/evaluation.json" ]; then
        redo "$o"; mkdir -p "$o"; gpu_free; log "two-model system, seed $s, near plane $near, $space"
        "$PY_OURS" scripts/evaluate_at_near_plane.py --near-plane $near --script export_two_model_system.py -- \
          --rgb-checkpoint "$RGB" --expected-rgb-checkpoint-sha256 "$(sha "$RGB")" \
          --semantic-checkpoint "$JOINT" --expected-semantic-checkpoint-sha256 "$(sha "$JOINT")" \
          --semantic-arm-config "$(joint_config $s)" --coordinate-identity "$SAME_SCENE" "${common[@]}" \
          --released-colmap-dir "$o/no_dataset" --fatal-all-background-views --output-dir "$o/package" > "$o/export.log" 2>&1
        cpu "$PY_OURS" scripts/evaluate_package.py --package-dir "$o/package" --output "$o/evaluation.json" > "$o/score.log" 2>&1
      fi
      o=$RUNS/ours/joint_s$s/${space}_near$near
      if [ ! -f "$o/evaluation.json" ]; then
        redo "$o"; mkdir -p "$o"; gpu_free; log "joint model alone, seed $s, near plane $near, $space"
        "$PY_OURS" scripts/evaluate_at_near_plane.py --near-plane $near --script export_joint_model.py -- \
          --checkpoint "$JOINT" --expected-checkpoint-sha256 "$(sha "$JOINT")" --arm-config "$(joint_config $s)" "${common[@]}" \
          --released-colmap-dir "$o/no_dataset" --output-dir "$o/package" > "$o/export.log" 2>&1
        cpu "$PY_OURS" scripts/evaluate_package.py --package-dir "$o/package" --output "$o/evaluation.json" > "$o/score.log" 2>&1
      fi
    done
  done
done
log "difference between the image and the labels of the two-model system (Section 4.5)"
cpu "$PY_OURS" scripts/image_label_agreement.py --out "$RESULTS/image_label_agreement"
log "done"
