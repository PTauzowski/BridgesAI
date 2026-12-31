#!/usr/bin/env bash
# Learned stereo (CasMVSNet, ISENet) on DTU, and dense point clouds of the bridge from ISENet and COLMAP.
#
# Paper: Sections 3.10 and 4.9, Tables 15 and 16, Figures 19 and 20. About 36 h per training of 16 epochs.
# CasMVSNet is tested with its public DTU weights: download them (https://github.com/alibaba/cascade-stereo) and set
# CASMVSNET_WEIGHTS to the file.
# ISENet has no public code. baselines/isenet is our reimplementation from the paper on top of CasMVSNet.
# On the bridge ISENet is used as trained on DTU. Its cloud, the COLMAP cloud and our Gaussians are compared with measures that
# need no reference scan. The COLMAP cloud is also used by 20_bridge_dimensions.sh.
# Output: $RUNS/mvs/, $RESULTS/point_clouds/. Needs: 00, 02 and the MVSNet version of DTU.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
TRAIN=${DTU_MVS_TRAIN:-$DTU_ROOT/mvsnet/dtu_training}; TEST=${DTU_MVS_TEST:-$DTU_ROOT/mvsnet/dtu}
CASMVSNET_WEIGHTS=${CASMVSNET_WEIGHTS:-$DTU_ROOT/mvsnet/casmvsnet.ckpt}
M=$RUNS/mvs; I=baselines/isenet; O=$RESULTS/point_clouds; mkdir -p "$M" "$O"
SCORE=(--eval --eval-python "$PY_OURS" --obs-mask-dir "$DTU_ROOT/SampleSet/MVS Data/ObsMask" --stl-dir "$DTU_ROOT/Points/stl")

log "sparse input points of ISENet: 10 % of the scanner points, or points triangulated by COLMAP"
[ -d "$M/priors_scanner" ] || cpu "$PY_MVS" $I/make_priors.py --points-pattern "$DTU_ROOT/Points/stl/stl{scan:03d}_total.ply" \
  --ratio 0.1 --train-root "$TRAIN" --test-root "$TEST" --out "$M/priors_scanner"
[ -d "$M/priors_colmap" ] || cpu "$PY_MVS" $I/make_colmap_priors.py --train-root "$TRAIN" --test-root "$TEST" --out "$M/priors_colmap"

test_on_dtu() {  # <name> <weights> [flags]
  local name=$1 weights=$2 out=$M/${1}_test; shift 2
  [ ! -f "$out/summary.json" ] || return 0
  redo "$out"; gpu_free; log "test $name on the 22 DTU test scans"
  "$PY_MVS" $I/test.py --ckpt "$weights" --test-root "$TEST" "$@" --outdir "$out" "${SCORE[@]}" > "$out.log" 2>&1
}
train_and_test() {  # <name> <variant> <epochs> <sparse points>
  local name=$1 last; last=$M/$1/model_$(printf %06d $(($3 - 1))).ckpt
  if [ ! -f "$last" ]; then
    redo "$M/$name"; log "train $name"
    timed "$M/$name" "$PY_MVS" $I/train.py --variant "$2" --epochs "$3" --train-root "$TRAIN" --prior-root "$4" --logdir "$M/$name"
  fi
  test_on_dtu "$name" "$last" --prior-root "$4"
}
log "Table 15"
test_on_dtu casmvsnet "$CASMVSNET_WEIGHTS"
train_and_test isenet_colmap                   isenet 16 "$M/priors_colmap"
train_and_test isenet_scanner                  isenet 16 "$M/priors_scanner"
train_and_test isenet_scanner_4ep              isenet 4  "$M/priors_scanner"
train_and_test isenet_scanner_4ep_no_edge_head sf_sh  4  "$M/priors_scanner"

if [ ! -f "$M/bridge_test/isenet_bridge.ply" ]; then
  log "ISENet on the bridge"
  redo "$M/bridge_scene"; redo "$M/bridge_priors"; redo "$M/bridge_test"
  cpu "$PY_MVS" $I/prepare_bridge.py --export "$EXPORT" --out "$M/bridge_scene" --priors "$M/bridge_priors"
  gpu_free
  "$PY_MVS" $I/test.py --ckpt "$M/isenet_colmap/model_000015.ckpt" --test-root "$M/bridge_scene" --prior-root "$M/bridge_priors" \
    --scans bridge --outdir "$M/bridge_test" --interval-scale 1 --pixel-thresh 1 --min-views 5 > "$M/bridge_test.log" 2>&1
fi

C=$M/colmap_bridge
if [ ! -f "$C/bridge_fused_normalized.ply" ]; then
  log "COLMAP on the bridge, about 3 h"
  redo "$C"
  cpu "$PY_OURS" scripts/colmap_mvs.py bridge-model --out "$C"
  "$COLMAP_BIN" image_undistorter --image_path "$C/images" --input_path "$C/sparse" --output_path "$C/dense" \
    --output_type COLMAP --max_image_size 1600
  gpu_free
  "$COLMAP_BIN" patch_match_stereo --workspace_path "$C/dense" --workspace_format COLMAP --PatchMatchStereo.geom_consistency true
  "$COLMAP_BIN" stereo_fusion --workspace_path "$C/dense" --workspace_format COLMAP --input_type geometric \
    --output_path "$C/dense/fused.ply"
  cpu "$PY_OURS" scripts/colmap_mvs.py bridge-normalize --fused "$C/dense/fused.ply" --output "$C/bridge_fused_normalized.ply"
fi

log "Table 16"
cpu "$PY_OURS" scripts/bridge_cloud_measures.py --out "$O"
log "Figures 19 and 20"
cpu "$PY_MVS" $I/figures.py --out "$O" --diag "$M/isenet_scanner_test/scan24/diagnostics_00000023.npz" \
  --run CasMVSNet="$M/casmvsnet_test/summary.json" --run ISENet="$M/isenet_scanner_test/summary.json" \
  --bridge-cloud "$M/bridge_test/isenet_bridge.ply" --bridge-cam "$M/bridge_scene/bridge/cams/00000100_cam.txt"
cpu "$PY_OURS" scripts/colmap_mvs.py bridge-figure --cloud "$C/bridge_fused_normalized.ply" --out "$O"
log "done"
