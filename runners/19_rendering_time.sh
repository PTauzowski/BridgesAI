#!/usr/bin/env bash
# Rendering time of every method under one protocol (seed 29). About 30 min; nothing else may use the GPU.
#
# Paper: Sections 3.14 and 4.10, Table 17. Ten held-out views, 10 warm-up and 50 timed renders, once for the render alone and
# once with writing the PNG files. Training time and memory come from the records of the trainings
# (*.train_seconds, *.gpu_mem.tsv), which 23_collect_tables_and_figures.sh puts into cost.tsv.
# Output: $RESULTS/rendering_time/timing_<method>.json. Needs: 02, 03, 11, 12.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
O=$RESULTS/rendering_time; mkdir -p "$O"

gpu_free; log "plain, RGB, joint model and two-model system"
"$PY_OURS" scripts/time_rendering.py --method ours --out "$O"
for model in nerfacto semantic-nerf; do
  gpu_free; log "$model"
  "$PY_NS" scripts/time_rendering.py --method ns --label $model --ns-config "$(nerf_config $model 29)" --out "$O"
done
gpu_free; log "Gaussian Grouping"
"$PY_GG" scripts/time_rendering.py --method gg --gg-root "$GG_ROOT" --model-dir "$RUNS/baselines/gaussian-grouping/s29/model" --out "$O"
du -bL "$(checkpoint plain_s29)" "$(checkpoint rgb_s29)" "$(checkpoint joint_s29)" > "$O/model_bytes.txt"
log "done"
