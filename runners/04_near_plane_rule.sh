#!/usr/bin/env bash
# The near-plane rule: a value from the training cameras and the sparse points, without any held-out image. CPU, ~1 h.
#
# Paper: Section 3.6 (rule, 0.184914 on the first split), Table 4 (its sensitivity), Section 4.1 (what lies between the
# camera and the plane), Section 3.2 (distance of the held-out views), Section 3.5 (weight of the regulariser).
# Output: $RESULTS/near_plane_rule/. Needs: 00 to 03. If rule.json gives another value than 0.184914, set NEAR_RULE.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
O=$RESULTS/near_plane_rule; mkdir -p "$O"

log "rule value"
cpu "$PY_OURS" scripts/near_plane_rule.py --points "$EXPORT/points3D.ply" --split-path $FIRST_SPLIT --output "$O/rule.json"
log "Gaussians between 0.05 and 0.2, and views in which the plane cuts the structure"
cpu "$PY_OURS" scripts/near_plane_band.py --out "$O/band"
log "Table 4"
cpu "$PY_OURS" scripts/near_plane_rule_sensitivity.py --clipping "$O/band/structure_clipping.tsv" \
  --export-ply "$EXPORT/points3D.ply" --second-split-points "$WORK/second_split/init_points_second.npz" \
  --output "$O/table4_rule_sensitivity.tsv"
log "Gaussians just in front of the cameras"
cpu "$PY_OURS" scripts/count_gaussians_near_cameras.py --checkpoint "$(checkpoint plain_s29)" "$(checkpoint rgb_s29)" \
  --split-path $FIRST_SPLIT --output "$O/gaussians_near_cameras.json"
log "distances of the held-out views and constants of the regulariser"
cpu "$PY_OURS" scripts/heldout_view_geometry.py --out "$O/heldout_views"
log "done"
