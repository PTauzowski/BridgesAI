#!/usr/bin/env bash
# Collect the scores of all runs into tables, and draw the remaining figures. About 1 h.
#
# Paper: Tables 1, 2, 5 to 8, 10, 12, 14 and 17 (tables/*.tsv; other tables are written by their own runners, see README.md),
#   Figure 8   labelled Gaussians in 3D
#   Figure 11  fly-through, also Video S1
#   Figure 14  which Gaussians produce correct, false and missed cable labels (Section 4.6.3)
#   Section 4.7: ranking of the methods against the original photographs instead of the undistorted ones
# Output: $RESULTS/tables/, $RESULTS/figures/. Can be started at any time; it uses the runs that exist.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
F=$RESULTS/figures; mkdir -p "$F"

log "tables"
cpu "$PY_OURS" scripts/collect_results.py --output-dir "$RESULTS/tables"
cpu "$PY_OURS" scripts/scores_against_original_photos.py --out "$RESULTS/original_photos"

log "Figure 8"; cpu "$PY_OURS" scripts/figure_labelled_gaussians.py --out "$F/figure8_labelled_gaussians"
gpu_free; log "Figure 11 and Video S1"
"$PY_OURS" scripts/render_flythrough.py --out "$F/figure11_flythrough"

log "Figure 14"
R=$WORK/contribution_models.yaml
cpu "$PY_OURS" scripts/make_model_registry.py --rgb-checkpoint "$(checkpoint rgb_s29)" --semantic-checkpoint "$(checkpoint joint_s29)" \
  --seed 29 --coordinate-identity "$WORK/heldout/same_scene_s29.json" --output "$R"
gpu_free
"$PY_OURS" scripts/contribution_analysis.py --registry "$R" --near-plane $NEAR_REPORTED --frames 7 3 13 2 56 55 --primary 3 \
  --secondary 13 --diag-frames 13 2 56 55 --output-dir "$F/figure14_contribution"
log "done"
