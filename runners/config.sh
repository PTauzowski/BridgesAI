# Settings shared by all runners. Edit the paths below or export them before you start a runner. Do not run this file.
# Use absolute paths.

# --- data ---------------------------------------------------------------------------------------------------------
# IC-SHM 2026 bridge data as handed out by the organisers: images/, json/, unlabeled_Images/, camera_parameters/.
export BRIDGE_DATASET=${BRIDGE_DATASET:-$HOME/Data/ICSHM2026/Dataset}
# DTU: the preprocessed scans of 2D Gaussian Splatting (DTU/scan24 ...), the reference points (Points/stl) and the
# observation masks (SampleSet/MVS Data/ObsMask); for the learned stereo methods also mvsnet/dtu_training and mvsnet/dtu.
export DTU_ROOT=${DTU_ROOT:-$HOME/Data/DTU}
# All outputs: exports, trained models, renders, scores. About 500 GB for everything.
export WORK=${WORK:-$HOME/Data/BridgesAI_work}
# Optional: hand-drawn cable masks and edge traces (formats in README.md). The steps that need them are skipped without.
export CABLE_MASKS=${CABLE_MASKS:-$WORK/manual/cables}
export BOUNDARY_TRACES=${BOUNDARY_TRACES:-$WORK/manual/boundary_traces.json}

# --- programs (environments: see README.md) -------------------------------------------------------------------------
export PY_OURS=${PY_OURS:-$PWD/.venv/bin/python}            # our models, evaluation, analysis
export PY_NS=${PY_NS:-$PWD/.venv_ns/bin/python}             # nerfstudio 1.1.5
export NS_TRAIN=${NS_TRAIN:-$PWD/.venv_ns/bin/ns-train}
export PY_SEG=${PY_SEG:-$PWD/.venv_seg/bin/python}          # SegFormer (transformers)
export PY_GG=${PY_GG:-$PWD/.venv_gg/bin/python}             # Gaussian Grouping
export GG_ROOT=${GG_ROOT:-$HOME/gaussian-grouping}          # its code, with our patch
export PY_MVS=${PY_MVS:-$PWD/.venv_mvs/bin/python}          # ISENet and CasMVSNet
export COLMAP_BIN=${COLMAP_BIN:-colmap}                     # COLMAP 3.13 with CUDA

# --- fixed by the paper ---------------------------------------------------------------------------------------------
export SEEDS=${SEEDS:-"17 29 43"}
export FIRST_SPLIT=splits/stage1_primary.json               # written by 00_prepare_bridge_data.sh
export SECOND_SPLIT=splits/revision_split_b.json            # part of this repository
export SPLIT=${SPLIT:-$FIRST_SPLIT}
export EXPORT=${EXPORT:-$WORK/export}                       # training images, cameras and points for the baselines
export EVAL_IMAGES=${EVAL_IMAGES:-$WORK/eval_images}        # held-out photographs, only for SegFormer
export RUNS=${RUNS:-$WORK/runs}                             # trained models and their scores (layout: scripts/paths.py)
export RESULTS=${RESULTS:-$WORK/results}                    # tables and figures
# Near planes in units of the normalised scene (one unit is about 830 m):
export NEAR_DEFAULT=0.01                                    # gsplat default; used in all trainings
export NEAR_RULE=${NEAR_RULE:-0.184914}                     # our rule, computed by 04_near_plane_rule.sh
export NEAR_REPORTED=0.2                                    # value of the original 3DGS code; used in the main tables
export DTU_SCANS=${DTU_SCANS:-"24 37 40 55 63 65 69 83 97 105 106 110 114 118 122"}

mkdir -p "$WORK" "$RUNS" "$RESULTS"
