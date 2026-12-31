#!/usr/bin/env bash
# Geometry on the DTU benchmark, where a scanner gives the true surface.
#
# Paper: Sections 3.11 and 4.9, Table 14, Figure 18. 15 scans, about 20 min per scan and model, 60 to 70 h in total.
#   ours/plain, ours/rgb                 our models with 3D Gaussians, three seeds
#   ours/surfel_plain, ours/surfel_rgb   with flat Gaussians, three seeds
#   nerfacto (seed 29)                   the same views and the same mesh extraction
#   colmap                               multi-view stereo: point cloud, and mesh by Poisson reconstruction (70 min per scan, CPU)
# Meshes come from the fusion of rendered depth maps. Scores follow the official protocol: accuracy, completeness and their
# mean in mm. The scores of all scans of our runs are in reference_results/dtu_per_scan.tsv.
# Output: $RUNS/dtu/<method>/.../scan<N>/dtu_eval.json. Needs: DTU_ROOT.
set -euo pipefail
cd "$(dirname "$0")/.."; source runners/config.sh; source runners/lib.sh
T=$RUNS/dtu; mkdir -p "$T"
OFFICIAL=(--obs-mask-dir "$DTU_ROOT/SampleSet/MVS Data/ObsMask" --stl-dir "$DTU_ROOT/Points/stl")
score_mesh() {  # <mesh> <scan> <out dir>
  cpu "$PY_OURS" scripts/dtu_evaluate.py --input "$1" --scan "$2" --cull-with "$DTU_ROOT/DTU/scan$2" "${OFFICIAL[@]}" \
    --distances-output "$3/dtu_distances.npz" --output "$3/dtu_eval.json" > "$3/score.log" 2>&1
}

for s in $SEEDS; do for scan in $DTU_SCANS; do for model in plain rgb surfel_plain surfel_rgb; do
  o=$T/ours/$model/s$s/scan$scan; [ ! -f "$o/dtu_eval.json" ] || continue
  flat=(); [[ $model != surfel_* ]] || flat=(--surface 2dgs)
  redo "$o"; mkdir -p "$o"; gpu_free; log "DTU scan $scan, $model, seed $s"
  "$PY_OURS" scripts/dtu_train.py --scan-dir "$DTU_ROOT/DTU/scan$scan" --output-dir "$o" \
    --arm-config "$(${model#surfel_}_config $s)" "${flat[@]}" > "$o/train.log" 2>&1
  score_mesh "$o/fuse_post.ply" $scan "$o"
done; done; done

for scan in $DTU_SCANS; do
  o=$T/nerfacto/s29/scan$scan; [ ! -f "$o/dtu_eval.json" ] || continue
  redo "$o"; mkdir -p "$o"; gpu_free; log "DTU scan $scan, nerfacto"
  cpu "$PY_NS" baselines/nerfstudio/dtu_nerfacto.py prepare --scan-dir "$DTU_ROOT/DTU/scan$scan" --output-dir "$o/data"
  "$NS_TRAIN" icshm-nerfacto --data "$o/data" --output-dir "$o/ns" --experiment-name dtu --timestamp s29 --machine.seed 29 \
    > "$o/train.log" 2>&1
  "$PY_NS" baselines/nerfstudio/dtu_nerfacto.py fuse --load-config "$o/ns/dtu/icshm-nerfacto/s29/config.yml" \
    --scan-dir "$DTU_ROOT/DTU/scan$scan" --output-dir "$o/fuse" > "$o/fuse.log" 2>&1
  score_mesh "$o/fuse/fuse_post.ply" $scan "$o"
done

for scan in $DTU_SCANS; do      # COLMAP with the known cameras; the point cloud is scored directly
  o=$T/colmap/scan$scan; [ ! -f "$o/dtu_eval.json" ] || continue
  redo "$o"; mkdir -p "$o"; gpu_free; log "DTU scan $scan, COLMAP"
  cpu "$PY_OURS" scripts/colmap_mvs.py dtu-prepare --scan-dir "$DTU_ROOT/DTU/scan$scan" --workspace "$o"
  "$COLMAP_BIN" image_undistorter --image_path "$o/images" --input_path "$o/sparse" --output_path "$o/dense" \
    --output_type COLMAP --max_image_size 1600
  "$COLMAP_BIN" patch_match_stereo --workspace_path "$o/dense" --workspace_format COLMAP --PatchMatchStereo.geom_consistency true
  "$COLMAP_BIN" stereo_fusion --workspace_path "$o/dense" --workspace_format COLMAP --input_type geometric \
    --output_path "$o/dense/fused.ply"
  cpu "$PY_OURS" scripts/colmap_mvs.py dtu-score --scan $scan --scan-dir "$DTU_ROOT/DTU/scan$scan" --fused "$o/dense/fused.ply" \
    --output "$o/dtu_eval.json" "${OFFICIAL[@]}"
done
for scan in $DTU_SCANS; do      # the same clouds as meshes, COLMAP's default settings
  o=$T/colmap_mesh/scan$scan; [ ! -f "$o/dtu_eval.json" ] || continue
  redo "$o"; mkdir -p "$o"; log "DTU scan $scan, COLMAP mesh"
  "$COLMAP_BIN" poisson_mesher --input_path "$T/colmap/scan$scan/dense/fused.ply" --output_path "$o/mesh.ply" \
    --PoissonMeshing.depth 13 --PoissonMeshing.trim 10
  score_mesh "$o/mesh.ply" $scan "$o"
done

mkdir -p "$RESULTS/dtu"
for scan in 24; do              # Figure 18
  cpu "$PY_OURS" scripts/dtu_figures.py error-map --distances "$T/ours/rgb/s29/scan$scan/dtu_distances.npz" \
    --scan-dir "$DTU_ROOT/DTU/scan$scan" --output "$RESULTS/dtu/figure18_scan$scan.png"
done
log "done"
