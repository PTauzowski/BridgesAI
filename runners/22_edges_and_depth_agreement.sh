#!/usr/bin/env bash
# Do the RGB model and the joint model agree on edges and depth, so that one can give the image and the other the labels?
#
# Paper: Section 4.5. About 1 h.
#   edge_recall.tsv        edges of the renders against the annotated outlines
#   depth_agreement.tsv    difference of the two depth maps per class; depth_ordering.tsv: which surface is in front
#   traces_automatic.tsv   edges found automatically against the predicted label outlines
#   traces_manual.tsv      the same with edges drawn by hand on 12 renders ($BOUNDARY_TRACES, format in README.md)
# Needs: 02, 03, 07.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
O=$RESULTS/model_agreement; MAPS=$WORK/maps; mkdir -p "$O"
DISTANCE=$RESULTS/near_plane_cost/camera_to_member_m.json

if [ ! -f "$MAPS/joint_s43/render_record.json" ]; then
  gpu_free; log "image, depth, opacity and label maps"
  "$PY_OURS" scripts/render_views.py maps --models rgb_s17,rgb_s29,rgb_s43,joint_s17,joint_s29,joint_s43 --near $NEAR_REPORTED \
    --output-dir "$MAPS"
fi
log "edges and depth"
cpu "$PY_OURS" scripts/edge_recall.py --maps "$MAPS" --out "$O/edge_recall.tsv"
cpu "$PY_OURS" scripts/depth_agreement.py --maps "$MAPS" --out "$O/depth_agreement.tsv"
cpu "$PY_OURS" scripts/depth_agreement.py --maps "$MAPS" --out "$O/depth_agreement.tsv" --ordering-out "$O/depth_ordering.tsv"
cpu "$PY_OURS" scripts/boundary_traces.py auto --maps "$MAPS" --camera-distance "$DISTANCE" --out "$O/traces_automatic.tsv"

KEY=$WORK/manual/trace_key.csv
[ -f "$KEY" ] || cpu "$PY_OURS" scripts/boundary_traces_prepare.py --maps "$MAPS" --camera-distance "$DISTANCE" \
  --split $FIRST_SPLIT --out "$WORK/manual/renders_to_trace" --key-out "$KEY"
if [ -f "$BOUNDARY_TRACES" ]; then
  cpu "$PY_OURS" scripts/boundary_traces.py manual --traces "$BOUNDARY_TRACES" --key "$KEY" --maps "$MAPS" --out "$O/traces_manual.tsv"
else
  log "no manual traces: draw the edges on the images in $WORK/manual/renders_to_trace, save them as $BOUNDARY_TRACES"
fi
log "done"
