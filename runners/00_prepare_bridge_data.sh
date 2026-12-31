#!/usr/bin/env bash
# Check the bridge images and write everything the other runners read. CPU, about 15 minutes.
#
# Paper: Sections 3.1 (data) and 3.2 (held-out views).
#   Dataset                          link to $BRIDGE_DATASET
#   data_cache/validation/           checks of the 400 images, the 300 annotations and the cameras
#   splits/stage1_primary.json       first split: 30 interpolation and 30 extrapolation views
#   $WORK/heldout/                   the 60 held-out cameras and the scene normalisation, for 10_two_model_system.sh
#   $EXPORT                          the same training images, cameras and initial points for the baselines
#   $EVAL_IMAGES                     the held-out photographs, only for SegFormer
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh

[ -e Dataset ] || ln -s "$BRIDGE_DATASET" Dataset
log "check the data"
cpu "$PY_OURS" scripts/check_bridge_data.py
[ -f $FIRST_SPLIT ] || { log "first split"; cpu "$PY_OURS" scripts/make_first_split.py --output-path $FIRST_SPLIT; }

H=$WORK/heldout; mkdir -p "$H"
if [ ! -f "$H/scene_normalization.json" ]; then
  log "held-out cameras and scene normalisation"
  redo "$H/validation_60"
  cpu "$PY_OURS" scripts/make_heldout_cameras.py --split-path $FIRST_SPLIT --split-subset validation --output "$H/validation_60"
  cpu "$PY_OURS" - Dataset/camera_parameters "$H/scene_normalization.json" <<'PY'
import json, sys
sys.path.insert(0, "src")
from icshm.export.test_views import released_normalization
_, _, record = released_normalization(sys.argv[1])
open(sys.argv[2], "w").write(json.dumps(record, indent=2, sort_keys=True) + "\n")
PY
fi

if [ ! -f "$EXPORT/export_record.json" ]; then
  redo "$EXPORT"; log "export for the baselines"
  cpu "$PY_OURS" scripts/export_for_baselines.py --split-path $FIRST_SPLIT --output-dir "$EXPORT"
fi
if [ "$(ls "$EVAL_IMAGES"/*.png 2>/dev/null | wc -l)" -ne 60 ]; then
  redo "$EVAL_IMAGES"
  cpu "$PY_OURS" scripts/export_heldout_photos.py --split-path $FIRST_SPLIT --export-dir "$EXPORT" --output-dir "$EVAL_IMAGES"
fi
log "done"
