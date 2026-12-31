#!/usr/bin/env bash
# Does the reconstructed bridge have the right shape? Main dimensions, and distance to the COLMAP cloud. CPU, ~30 min.
#
# Paper: Sections 3.1 and 4.9, Figure 21. The main span (1200 m) sets the scale; deck width and tower height are compared with
# published values.
# Output: $RESULTS/bridge_dimensions/. Needs: 02, 03, 18.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
O=$RESULTS/bridge_dimensions; mkdir -p "$O"
cpu "$PY_OURS" scripts/bridge_dimensions.py --out "$O"
log "Figure 21"; cpu "$PY_OURS" scripts/bridge_distance_map.py --out "$O"
log "done"
