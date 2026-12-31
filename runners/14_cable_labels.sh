#!/usr/bin/env bash
# Cable labels in detail: the filled cable region of the annotation against the single cables and hangers.
#
# Paper: Section 4.6.1, Table 9, Figure 17. About 1 h.
# The annotation marks the whole region between main cable and deck as cable. Two checks look inside this region:
#   without manual work: a filter finds pixels that look like cables (cable_band.tsv);
#   with cables and hangers drawn by hand in 12 held-out views ($CABLE_MASKS, format in README.md): Table 9.
# Our manual masks are not part of this repository because they were drawn on images of the restricted data set.
# Needs: 03, 08, 09, 11 to 13.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
L=$WORK/label_maps; O=$RESULTS/cables; mkdir -p "$L" "$O"

band=()
for s in $SEEDS; do
  for m in joint joint_prefix10k joint_stop10k joint_frozen_rgb; do
    if [ ! -f "$L/${m}_s$s/render_record.json" ]; then
      gpu_free; log "label maps of ${m}_s$s"
      "$PY_OURS" scripts/render_views.py labels --model ${m}_s$s --near $NEAR_REPORTED --output-dir "$L/${m}_s$s"
    fi
    band+=(--label-dir "${m}_s$s=$L/${m}_s$s")
  done
  band+=(--label-dir "segformer_on_our_renders_s$s=$RUNS/baselines/segformer/s$s/on_our_renders/package/semantic")
done
log "edge and interior of the cable region"
cpu "$PY_OURS" scripts/cable_band.py "${band[@]}" --out "$O/cable_band.tsv"

if ls "$CABLE_MASKS"/*_members.png > /dev/null 2>&1; then
  if [ ! -f "$WORK/maps/joint_s43/render_record.json" ]; then
    gpu_free; log "image, depth and label maps"
    "$PY_OURS" scripts/render_views.py maps --models rgb_s17,rgb_s29,rgb_s43,joint_s17,joint_s29,joint_s43 --near $NEAR_REPORTED \
      --output-dir "$WORK/maps"
  fi
  log "Table 9"
  cpu "$PY_OURS" scripts/cable_centrelines.py --masks "$CABLE_MASKS" --labels "$L" --out "$O/table9_centrelines.tsv"
  cpu "$PY_OURS" scripts/cable_members.py band --masks "$CABLE_MASKS" --out "$O/members_band.tsv"
  cpu "$PY_OURS" scripts/cable_members.py depth --masks "$CABLE_MASKS" --maps "$WORK/maps" --out "$O/members_depth.tsv"
  cpu "$PY_OURS" scripts/cable_members.py figure --masks "$CABLE_MASKS" --out "$O/members_figure"
else
  log "no manual masks in $CABLE_MASKS: Table 9 skipped"
fi
log "done"
