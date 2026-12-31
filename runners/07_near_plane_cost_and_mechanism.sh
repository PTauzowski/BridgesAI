#!/usr/bin/env bash
# What the near plane removes: floating Gaussians in front of the camera, and also nearby parts of the bridge. ~1 h.
#
# Paper: Section 4.1, Table 3, Figure 6 (the two views closest to the bridge), Figure 7 (why views fail at 0.01).
# Output: $RESULTS/near_plane_cost/. camera_to_member_m.json is also read by 22_edges_and_depth_agreement.sh.
# Needs: 02, 03, 05 and, for the models with the opacity reset, 06.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
O=$RESULTS/near_plane_cost; mkdir -p "$O"

gpu_free; log "affected pixels, quality on the structure, label changes"
"$PY_OURS" scripts/render_views.py nearplane --models all --output-dir "$O"
log "Figure 6"; cpu "$PY_OURS" scripts/figure_near_plane_crops.py --eval "$RUNS/ours/rgb_s29/eval" --out "$O"
log "Figure 7"; cpu "$PY_OURS" scripts/figure_near_plane_mechanism.py --out "$O/figure7_mechanism"
log "done"
