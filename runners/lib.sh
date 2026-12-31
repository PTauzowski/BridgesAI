# Functions shared by the runners. Do not run this file.
# Every function skips work whose result exists, so a stopped runner can simply be started again.

log()  { echo "[$(date +'%F %T')] $*"; }
sha()  { sha256sum "$1" | cut -d' ' -f1; }
cpu()  { CUDA_VISIBLE_DEVICES= "$@"; }                       # hide the GPU from a step that does not need it
redo() { [ ! -e "$1" ] || { log "remove the unfinished $1"; rm -rf "$1"; }; }
# Stop when another program uses the GPU: it would disturb the measured times and memory.
gpu_free() { "$PY_OURS" scripts/check_gpu_free.py --max-used-mib 4096 > /dev/null || { log "the GPU is in use, stop"; exit 3; }; }

# timed <prefix> <command ...>: runs a training and records what Table 17 needs:
#   <prefix>.train_seconds, <prefix>.gpu_idle.txt (memory before the start), <prefix>.gpu_mem.tsv (memory every second)
gpu_memory() { nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1; }
timed() {
  local prefix=$1 start pid rc=0; shift
  mkdir -p "$(dirname "$prefix")"
  gpu_free
  for _ in 1 2 3 4 5; do gpu_memory; sleep 1; done > "$prefix.gpu_idle.txt"
  start=$(date +%s)
  "$@" > "$prefix.train.log" 2>&1 & pid=$!
  while kill -0 $pid 2>/dev/null; do printf '%s\t%s\n' "$(date +%s)" "$(gpu_memory)"; sleep 1; done > "$prefix.gpu_mem.tsv"
  wait $pid || rc=$?
  [ $rc -eq 0 ] || { log "FAILED (code $rc), see $prefix.train.log"; return $rc; }
  echo $(( $(date +%s) - start )) > "$prefix.train_seconds"
}

# ours <record> <script.py> <arguments>: one of our scripts. On the second split it goes through run_on_second_split.py, so
# that scene normalisation and initial points use training images only; <record>.audit.json then lists the frames used.
ours() {
  local record=$1 script=$2; shift 2
  if [ "$SPLIT" = "$SECOND_SPLIT" ]; then
    "$PY_OURS" scripts/run_on_second_split.py --split-path "$SPLIT" --audit "$record.audit.json" -- "$script" "$@"
  else
    "$PY_OURS" "scripts/$script" "$@"
  fi
}

# --- model names, configs and checkpoints (same rules as scripts/paths.py) ------------------------------------------
eval_config()   { echo "configs/train/project_rgb_pr4g_seed$1.yaml"; }                 # renderer settings for scoring
plain_config()  { echo "configs/train/project_rgb_pr4g_baseline_seed$1.yaml"; }        # plain 3D Gaussian splatting
rgb_config()    { echo "configs/train/project_rgb_pr4g_b_global_seed$1.yaml"; }        # RGB model: with the footprint regulariser
prefix_config() { echo "configs/train/project_semantic_pr5a2_prefix_seed$1.yaml"; }    # joint model, steps 1 to 10,000
joint_config()  { echo "configs/train/project_semantic_pr5a2_c0_coupled_seed$1.yaml"; } # joint model, to step 30,000
stop10k_config() {                                                                     # label gradient stopped at 10,000
  [ "$1" = 29 ] && echo configs/train/project_semantic_pr5a2_c1_decoupled_seed29.yaml \
                || echo "configs/train/rev1_joint_c1_decoupled_seed$1.yaml"
}
seed_of() { echo "${1##*_s}"; }
label_config() { case $1 in joint_stop10k*) stop10k_config "$(seed_of "$1")" ;; *) joint_config "$(seed_of "$1")" ;; esac; }
checkpoint() {
  case $1 in
    joint_frozen_rgb_*) echo "$RUNS/ours/$1/checkpoints/step_30000.pt" ;;
    joint*)             echo "$RUNS/ours/$1/continue/checkpoints/step_30000.pt" ;;
    *)                  echo "$RUNS/ours/$1/checkpoints/step_30000.pt" ;;
  esac
}

# --- training of our models -------------------------------------------------------------------------------------------
# train_rgb <name>_s<seed> <config> [flags of train_with_changes.py]
train_rgb() {
  local model=$1 config=$2 out=$RUNS/ours/$1; shift 2
  [ ! -f "$(checkpoint "$model")" ] || { log "$model is trained"; return 0; }
  redo "$out"; log "train $model"
  local script=(train_rgb_model.py)
  [ $# -eq 0 ] || script=(train_with_changes.py train "$@" --)
  timed "$out" ours "$out" "${script[@]}" --arm-config "$config" --split-path "$SPLIT" --output-dir "$out"
}
# train_joint_prefix <name>_s<seed> [script and flags]: steps 1 to 10,000; fork_seal.json describes the result
train_joint_prefix() {
  local model=$1 out=$RUNS/ours/$1; shift
  local script=("$@"); [ $# -gt 0 ] || script=(train_joint_model.py)
  [ ! -f "$out/prefix/checkpoints/step_10000.pt" ] || return 0
  redo "$out/prefix"; redo "$out/fork_seal.json"; log "train $model, steps 1 to 10,000"
  timed "$out/prefix" ours "$out/prefix" "${script[@]}" --arm-config "$(prefix_config "$(seed_of "$model")")" \
    --split-path "$SPLIT" --output-dir "$out/prefix" --write-fork-seal "$out/fork_seal.json"
}
# train_joint_rest <name>_s<seed> <model with the prefix> <config> [script and flags]: steps 10,001 to 30,000
train_joint_rest() {
  local model=$1 prefix=$RUNS/ours/$2/prefix config=$3 out=$RUNS/ours/$1; shift 3
  local script=("$@"); [ $# -gt 0 ] || script=(train_joint_model.py)
  [ ! -f "$(checkpoint "$model")" ] || { log "$model is trained"; return 0; }
  redo "$out/continue"; log "train $model, steps 10,001 to 30,000"
  timed "$out/continue" ours "$out/continue" "${script[@]}" --arm-config "$config" --split-path "$SPLIT" \
    --output-dir "$out/continue" --resume-from "$prefix/checkpoints/step_10000.pt" --fork-seal "$(dirname "$prefix")/fork_seal.json"
}

# --- evaluation of our models on the held-out views ---------------------------------------------------------------------
# evaluate_images <model> <near plane> [--surface]: PSNR, SSIM, LPIPS -> eval/rgb_near<N>/metrics.json
evaluate_images() {
  local model=$1 near=$2 ck out=$RUNS/ours/$1/eval/rgb_near$2; shift 2
  [ ! -f "$out/metrics.json" ] || return 0
  ck=$(checkpoint "$model"); redo "$out"; mkdir -p "$(dirname "$out")"; gpu_free; log "images of $model, near plane $near"
  ours "$out" evaluate_at_near_plane.py --near-plane "$near" "$@" -- --train-config "$(eval_config "$(seed_of "$model")")" \
    --split-path "$SPLIT" --checkpoint "$ck" --expected-checkpoint-sha256 "$(sha "$ck")" --output-dir "$out" > "$out.log" 2>&1
}
# evaluate_labels <model> <near plane> [flags of train_joint_variant.py used in the training] -> eval/sem_near<N>/
evaluate_labels() {
  local model=$1 near=$2 ck out=$RUNS/ours/$1/eval/sem_near$2; shift 2
  [ ! -f "$out/semantic_metrics.json" ] || return 0
  ck=$(checkpoint "$model"); redo "$out"; mkdir -p "$(dirname "$out")"; gpu_free; log "labels of $model, near plane $near"
  local script=(evaluate_at_near_plane.py)
  [ $# -eq 0 ] || script=(train_joint_variant.py "$@" -- evaluate_at_near_plane.py)
  ours "$out" "${script[@]}" --near-plane "$near" --script evaluate_labels.py -- --arm-config "$(label_config "$model")" \
    --train-config "$(eval_config "$(seed_of "$model")")" --split-path "$SPLIT" --checkpoint "$ck" \
    --expected-checkpoint-sha256 "$(sha "$ck")" --expected-completed-step 30000 --output-dir "$out" > "$out.log" 2>&1
}

# --- baselines ----------------------------------------------------------------------------------------------------------
# score_renders <method> <images> <label maps or -> <out> [--no-rgb-metrics]: the same scoring for every method, from PNG files
score_renders() {
  local method=$1 images=$2 labels=$3 out=$4; shift 4
  local flags=("$@"); [ "$labels" = - ] || flags+=(--semantic-dir "$labels")
  redo "$out/package"
  echo "{\"method\": \"$method\", \"images\": \"$images\", \"labels\": \"$labels\", \"split\": \"$SPLIT\"}" > "$out/provenance.json"
  cpu "$PY_OURS" scripts/make_package.py --method "$method" --rgb-dir "$images" "${flags[@]}" --split-path "$SPLIT" \
    --output-dir "$out/package" --provenance "$out/provenance.json" > "$out/score.log" 2>&1
  cpu "$PY_OURS" scripts/evaluate_package.py --package-dir "$out/package" --split-path "$SPLIT" \
    --output "$out/evaluation.json" >> "$out/score.log" 2>&1
}

# nerf <nerfacto|nerfacto-noapp|semantic-nerf|semantic-nerf-noapp> <seed> <ray bound ...>: train, render, score. Ray bounds:
#   default      nerfstudio's own (rays start at the camera)
#   axial0.2     0.2 / d_z for every ray, the same plane as our near plane of 0.2
#   constant0.2  the distance 0.2 along every ray
nerf_config() {   # config.yml of a trained model
  local experiment=bridges; [[ $1 != *-noapp ]] || experiment=bridges_noapp
  echo "$RUNS/baselines/ns/$experiment/icshm-${1%-noapp}/s$2/config.yml"
}
nerf() {
  local model=$1 seed=$2 config run out bound labels; shift 2
  config=$(nerf_config "$model" "$seed"); run=$(dirname "$config")
  local flags=(); [[ $model != *-noapp ]] || flags=(--pipeline.model.use-appearance-embedding False)
  if [ ! -f "$RUNS/baselines/$model/s$seed/train.train_seconds" ]; then
    redo "$run"; log "train $model, seed $seed"
    timed "$RUNS/baselines/$model/s$seed/train" "$NS_TRAIN" "icshm-${model%-noapp}" --data "$EXPORT" \
      --output-dir "$RUNS/baselines/ns" --experiment-name "$(basename "$(dirname "$(dirname "$run")")")" --timestamp "s$seed" \
      --machine.seed "$seed" "${flags[@]}"
  fi
  for bound in "$@"; do
    out=$RUNS/baselines/$model/s$seed/$bound; [ ! -f "$out/evaluation.json" ] || continue
    redo "$out"; mkdir -p "$out"; gpu_free; log "render $model, seed $seed, ray bound $bound"
    local script=(baselines/nerfstudio/render_eval.py) near=(scripts/render_nerf_at_near_plane.py --render-eval baselines/nerfstudio/render_eval.py)
    case $bound in
      axial*)    script=("${near[@]}" --near-plane "${bound#axial}" --axial) ;;
      constant*) script=("${near[@]}" --near-plane "${bound#constant}") ;;
    esac
    "$PY_NS" "${script[@]}" --load-config "$config" --eval-cameras "$EXPORT/eval_cameras.json" --output-dir "$out/renders" \
      > "$out/render.log" 2>&1
    labels=-; [ ! -d "$out/renders/semantic" ] || labels=$out/renders/semantic
    score_renders "$model" "$out/renders/rgb" "$labels" "$out"
  done
}

# gaussian_grouping <seed>: train, render with its own renderer (it skips Gaussians closer than 0.2), score
gaussian_grouping() {
  local seed=$1 out=$RUNS/baselines/gaussian-grouping/s$1 scene=$RUNS/baselines/gaussian-grouping/scene
  local code=$PWD/baselines/gaussian_grouping
  [ ! -f "$out/evaluation.json" ] || return 0
  [ -f "$scene/scene_record.json" ] || { redo "$scene"; cpu "$PY_GG" "$code/build_scene.py" --export-dir "$EXPORT" --output-dir "$scene"; }
  if [ ! -f "$out/model/point_cloud/iteration_30000/classifier.pth" ]; then
    redo "$out/model"; log "train Gaussian Grouping, seed $seed"
    timed "$out/train" env -C "$GG_ROOT" "$PY_GG" train.py -s "$scene" -r 1 -m "$out/model" --config_file "$code/train_icshm.json" \
      --iterations 30000 --save_iterations 30000 --seed "$seed" --port $((6100 + seed))
  fi
  redo "$out/renders"; gpu_free; log "render Gaussian Grouping, seed $seed"
  "$PY_GG" "$code/render_eval.py" --gg-root "$GG_ROOT" --model-dir "$out/model" --iteration 30000 --seed "$seed" \
    --eval-cameras "$EXPORT/eval_cameras.json" --output-dir "$out/renders" > "$out/render.log" 2>&1
  score_renders gaussian-grouping "$out/renders/rgb" "$out/renders/semantic" "$out"
}

# segformer_train <seed> <training data> <out>          fine-tunes SegFormer-B5, 8,000 iterations
# segformer_predict <model> <images> <out> [--no-rgb-metrics]   labels for a folder of images, and their score
segformer_train() {
  [ ! -f "$3/train_record.json" ] || return 0
  redo "$3"; log "train SegFormer, seed $1"
  timed "$3" "$PY_SEG" baselines/seg2d/train.py --export-dir "$2" --output-dir "$3" --seed "$1" --iters 8000
}
segformer_predict() {
  local model=$1 images=$2 out=$3; shift 3
  [ ! -f "$out/evaluation.json" ] || return 0
  [ -d "$images" ] || { log "no images in $images, skipped"; return 0; }
  redo "$out"; mkdir -p "$out"; gpu_free; log "SegFormer labels for $images"
  "$PY_SEG" baselines/seg2d/predict.py --checkpoint "$model" --images-dir "$images" --output-dir "$out/labels" > "$out/predict.log" 2>&1
  score_renders segformer "$images" "$out/labels" "$out" "$@"
}
# our_renders <model> <near plane>: the held-out renders of evaluate_images as one folder of <frame>.png; prints its path
our_renders() {
  local eval=$RUNS/ours/$1/eval/rgb_near$2 dir=$WORK/our_renders/$(basename "$SPLIT" .json)/$1_near$2 f
  [ -f "$eval/metrics.json" ] || { log "run the image evaluation of $1 at $2 first" >&2; return 1; }
  mkdir -p "$dir"
  for f in "$eval"/val_*/renders/*/prediction.png; do ln -sfn "$f" "$dir/$(basename "$(dirname "$f")").png"; done
  echo "$dir"
}
