#!/usr/bin/env bash
# Image and label scores on the training views, next to those on the held-out views. About 2 h.
#
# Paper: Section 4.3 (do labels improve the images, as reported for scores that include training views?).
# Output: $RESULTS/training_views/. Needs: 02, 03 and 15 (only for a check of the held-out scores).
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
O=$RESULTS/training_views; mkdir -p "$O"
gpu_free; "$PY_OURS" scripts/evaluate_training_views.py run --output-dir "$O"
check=(); [ ! -d "$RESULTS/bootstrap/per_view" ] || check=(--per-view "$RESULTS/bootstrap/per_view")
cpu "$PY_OURS" scripts/evaluate_training_views.py summary --output-dir "$O" "${check[@]}"
log "done"
