#!/usr/bin/env bash
# Second split: held-out views from another part of the flight, and initial points from training images only. CPU, ~30 min.
#
# Paper: Section 3.3. The split itself is part of this repository (splits/revision_split_b.json: 309 training images, 30
# interpolation views, 29 extrapolation views). This runner computes it again from the data, compares the result with
# that file, and writes the inputs of the baselines for this split.
#   $WORK/second_split/{split.json,report.json,init_points_second.npz}
#   $WORK/second_split/{export,eval_images}/
# Needs: 00.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
export SPLIT=$SECOND_SPLIT
D=$WORK/second_split; mkdir -p "$D"

if [ ! -f "$D/init_points_second.npz" ] || [ ! -f "$D/report.json" ]; then
  log "compute the second split and its initial points"
  cpu "$PY_OURS" scripts/make_second_split.py --drop-near-duplicates --first-split $FIRST_SPLIT --output-split "$D/split.json" \
    --work-dir "$D" --report "$D/report.json"
fi
"$PY_OURS" - "$D/split.json" $SECOND_SPLIT <<'PY'
import json, sys
new, ours = (json.load(open(p)) for p in sys.argv[1:])
sys.exit(0 if new["sets"] == ours["sets"] else "the computed split differs from splits/revision_split_b.json")
PY

if [ ! -f "$D/export/export_record.json" ]; then
  redo "$D/export"; log "export for the baselines"
  CUDA_VISIBLE_DEVICES= ours "$D/export" export_for_baselines.py --split-path $SPLIT --output-dir "$D/export"
fi
if [ "$(ls "$D"/eval_images/*.png 2>/dev/null | wc -l)" -ne 59 ]; then
  redo "$D/eval_images"
  cpu "$PY_OURS" scripts/export_heldout_photos.py --split-path $SPLIT --export-dir "$D/export" --output-dir "$D/eval_images"
fi
log "done"
