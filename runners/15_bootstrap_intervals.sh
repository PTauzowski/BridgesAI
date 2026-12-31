#!/usr/bin/env bash
# Confidence intervals of the differences between methods, and label scores per view. CPU, a few minutes.
#
# Paper: Sections 3.12 and 4.7, Table 11, Figures 5 and 13.
# The 30 views of a set are drawn again with replacement, always with the results of all three seeds.
# Output: $RESULTS/bootstrap/. Needs: 05, 11 to 13.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
O=$RESULTS/bootstrap; mkdir -p "$O"

log "scores per view"; cpu "$PY_OURS" scripts/collect_per_view.py --output-dir "$O/per_view"
log "Table 11"; cpu "$PY_OURS" scripts/bootstrap_intervals.py --per-view "$O/per_view" --output-dir "$O"
log "confusion matrices per view"
mapfile -t scored < <(find "$RUNS/baselines" -name evaluation.json | sort)
cpu "$PY_OURS" scripts/per_view_confusion.py --split-path $FIRST_SPLIT --package "${scored[@]}" --output-dir "$O/confusion"
log "done"
