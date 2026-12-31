#!/usr/bin/env python
"""Label quality of a joint model on the held-out views (Section 3.12). Needs CUDA and gsplat.

Rules:
  - rows of the confusion matrix are annotations, columns predictions; only valid pixels count;
  - the confusion matrix is summed over the view set BEFORE the IoU is computed;
  - structural mIoU is the mean IoU of deck, cable, tower and foundation (classes 1-4); the background IoU and the mean
    over five classes are reported separately;
  - an undefined ratio is stored as missing, not as zero or one;
  - the prediction of a pixel is the most probable class after normalisation;
  - boundary F1 uses outlines from a 3 x 3 erosion and a tolerance of 2 pixels.
Writes semantic_metrics.json and one per_view_<set>.csv per view set with the confusion matrix of every view. The images
of a joint model are scored by scripts/evaluate_images.py, exactly like those of the models without labels.
"""

import argparse
import csv
import hashlib
import json
import platform
import shlex
import sys
import time
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.splits import load_split  # noqa: E402
from icshm.evaluation.metrics import boundary_f1, semantic_metrics  # noqa: E402
from icshm.evaluation.semantic_report import (  # noqa: E402
    CLASS_NAMES, STRUCTURAL_IDS, constant_prediction_confusion, empty_confusion,
    summarize_confusion, trivial_predictors_from_training_frequencies, view_confusion,
)
from icshm.geometry.cameras import apply_scene_transform, normalize_scene  # noqa: E402
from icshm.model.gaussian_model import GaussianModel  # noqa: E402
from icshm.model.render import render as render_rgb  # noqa: E402
from icshm.model.semantic_render import rasterize_semantic, semantic_class_ids  # noqa: E402
from icshm.utils.config import (  # noqa: E402
    DatasetConfig, RgbTrainConfig, canonical_config_hash, load_config, load_semantic_arm_config,
    resolve_config,
)
from icshm.utils.image import error_colormap, semantic_to_palette, write_png_atomic  # noqa: E402

EVALUATOR_LABEL = "LOCAL_STAGE1_SEMANTIC_EVALUATOR"
EVALUATOR_VERSION = "local-stage1-semantic-v1"
PROTOCOL_ID = "ICSHM2026-P2-S1-EPL-001"
SUBSETS = ("val_interpolation", "val_extrapolation")


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value) -> str:
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":")).encode()).hexdigest()


def _write_json_atomic(path: Path, value) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=True))
    temporary.replace(path)


def _write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        return
    with open(path, "w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def _write_confusion_csv(path: Path, conf: torch.Tensor) -> None:
    num_classes = conf.shape[0]
    header = ["ground_truth"] + [f"pred_{CLASS_NAMES.get(c, c)}" for c in range(num_classes)]
    rows = []
    for gt in range(num_classes):
        rows.append({header[0]: CLASS_NAMES.get(gt, gt),
                     **{header[1 + p]: int(conf[gt, p]) for p in range(num_classes)}})
    _write_csv(path, rows)


def _per_view_boundary_f1(pred: np.ndarray, target: np.ndarray, valid: np.ndarray) -> dict:
    """Diagnostic (Protocol Lock section 6.2/6.3). Cheap because it is already
    implemented and tested; it does not gate anything and delays nothing."""
    out = {}
    for class_id in STRUCTURAL_IDS:
        pred_mask = (pred == class_id) & valid
        gt_mask = (target == class_id) & valid
        out[str(class_id)] = boundary_f1(pred_mask, gt_mask, tolerance_px=2)
    defined = [v for v in out.values() if v is not None]
    out["macro"] = float(np.mean(defined)) if defined else None
    return out


def _select_representative_frames(rows: list, count_worst: int) -> dict:
    """The PREREGISTERED deterministic rule. Per regime, from per-view structural mIoU:
    best 1, median 1, worst N -- ties broken by ascending frame_id, always. Views whose
    per-view structural mIoU is undefined (no structural class present) are excluded
    from ranking and listed separately so their exclusion is visible."""
    scored = [r for r in rows if r["view_structural_miou"] is not None]
    undefined = sorted(int(r["frame_id"]) for r in rows if r["view_structural_miou"] is None)
    if not scored:
        return {"best": [], "median": [], "worst": [], "undefined_views": undefined}
    ordered = sorted(scored, key=lambda r: (r["view_structural_miou"], r["frame_id"]))
    median_value = float(np.median([r["view_structural_miou"] for r in scored]))
    median_order = sorted(scored, key=lambda r: (abs(r["view_structural_miou"] - median_value), r["frame_id"]))
    return {
        "best": [int(ordered[-1]["frame_id"])],
        "median": [int(median_order[0]["frame_id"])],
        "worst": [int(r["frame_id"]) for r in ordered[:count_worst]],
        "undefined_views": undefined,
        "rule": "per-view structural mIoU; ties by ascending frame_id; undefined views excluded",
    }


def _save_panel(output_dir: Path, frame_id: int, rgb_pred, rgb_target, pred_ids, gt_ids, valid, alpha) -> None:
    frame_dir = output_dir / "representative" / str(frame_id)
    valid_np = valid.cpu().numpy()
    pred_np = pred_ids.cpu().numpy()
    gt_np = gt_ids.cpu().numpy()

    write_png_atomic(frame_dir / "rgb_reference.png",
                     (rgb_target.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    write_png_atomic(frame_dir / "rgb_prediction_qualitative_only.png",
                     (rgb_pred.clamp(0, 1).permute(1, 2, 0).cpu().numpy() * 255).astype(np.uint8))
    # Raw single-channel official class ids, plus a palette version for reading.
    write_png_atomic(frame_dir / "semantic_prediction_ids.png", pred_np.astype(np.uint8))
    write_png_atomic(frame_dir / "semantic_ground_truth_ids.png", gt_np.astype(np.uint8))
    semantic_to_palette(pred_ids.cpu()).save(frame_dir / "semantic_prediction_palette.png")
    semantic_to_palette(gt_ids.cpu()).save(frame_dir / "semantic_ground_truth_palette.png")
    error = ((pred_np != gt_np) & valid_np).astype(np.uint8) * 255
    write_png_atomic(frame_dir / "semantic_error_map.png", error)
    error_colormap(alpha.detach().cpu(), limits=(0.0, 1.0)).save(frame_dir / "alpha.png")
    write_png_atomic(frame_dir / "valid_mask.png", valid_np.astype(np.uint8) * 255)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--arm-config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--train-config", type=Path, default=REPO_ROOT / "configs/train/reference_rgb_a6000.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--expected-completed-step", type=int, default=30000)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--worst-views", type=int, default=3)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    checkpoint_sha256 = _sha256(args.checkpoint)
    if checkpoint_sha256 != args.expected_checkpoint_sha256.lower():
        print(f"BLOCKER: checkpoint SHA-256 mismatch: expected {args.expected_checkpoint_sha256}, "
              f"got {checkpoint_sha256}", file=sys.stderr)
        return 2
    if args.device != "cuda" or not torch.cuda.is_available():
        print("BLOCKER: real-checkpoint semantic evaluation requires --device cuda.", file=sys.stderr)
        return 2
    try:
        importlib_metadata.version("gsplat")
    except importlib_metadata.PackageNotFoundError:
        print("BLOCKER: gsplat is not installed in the evaluation environment.", file=sys.stderr)
        return 1
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        print(f"BLOCKER: output directory is not empty: {args.output_dir}", file=sys.stderr)
        return 2

    started_at = datetime.now(timezone.utc)
    evaluation_start = time.perf_counter()
    torch.manual_seed(0)
    torch.use_deterministic_algorithms(True, warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.cuda.reset_peak_memory_stats()

    dataset_cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    train_cfg = resolve_config(load_config(args.train_config, RgbTrainConfig))
    # PR5-A or PR5-A2 schema. The semantic block, the only part this evaluator uses, is a
    # byte-copy between them; the checkpoint records the arm hash under a schema-specific key.
    arm_cfg, arm_hash_key = load_semantic_arm_config(args.arm_config)
    semantic_cfg = arm_cfg.semantic
    dataset_config_hash = canonical_config_hash(dataset_cfg)
    train_config_hash = canonical_config_hash(train_cfg)
    arm_config_hash = canonical_config_hash(arm_cfg)

    dataset = load_dataset(dataset_cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)
    transform = normalize_scene(dataset.cameras.cameras)
    normalized_cameras = {fid: apply_scene_transform(cam, transform)
                          for fid, cam in dataset.cameras.cameras.items()}

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_hashes = checkpoint.get("hashes", {})
    expected_internal = {
        "protocol_id": PROTOCOL_ID,
        "dataset_config_sha256": dataset_config_hash,
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        "train_config_sha256": train_config_hash,
        arm_hash_key: arm_config_hash,
    }
    disagreements = {key: {"checkpoint": checkpoint_hashes.get(key), "evaluation": value}
                     for key, value in expected_internal.items() if checkpoint_hashes.get(key) != value}
    if disagreements:
        print(f"BLOCKER: checkpoint/evaluation hash disagreement: {disagreements}", file=sys.stderr)
        return 2
    if checkpoint.get("completed_step") != args.expected_completed_step:
        print(f"BLOCKER: expected completed_step={args.expected_completed_step}, "
              f"got {checkpoint.get('completed_step')}", file=sys.stderr)
        return 2
    if "semantic_state" not in checkpoint:
        print("BLOCKER: checkpoint carries no semantic_state; this is not an M0 checkpoint.", file=sys.stderr)
        return 2

    device = torch.device(args.device)
    model = GaussianModel.from_state_dict({k: v.to(device) for k, v in checkpoint["model_state"].items()})
    semantic_logits = checkpoint["semantic_state"]["logits"].to(device)
    if semantic_logits.shape[0] != model.means.shape[0]:
        print(f"BLOCKER: {semantic_logits.shape[0]} semantic logits for {model.means.shape[0]} "
              "Gaussians; the checkpoint is not population-aligned", file=sys.stderr)
        return 2
    if semantic_logits.shape[1] != semantic_cfg.num_classes:
        print(f"BLOCKER: checkpoint has {semantic_logits.shape[1]} classes, arm config declares "
              f"{semantic_cfg.num_classes}", file=sys.stderr)
        return 2
    if not torch.isfinite(semantic_logits).all():
        print("BLOCKER: checkpoint contains non-finite semantic logits", file=sys.stderr)
        return 2
    completed_step = int(checkpoint["completed_step"])
    del checkpoint

    backend_cfg = train_cfg.backend
    num_classes = semantic_cfg.num_classes
    trivial_overall, trivial_structural = trivial_predictors_from_training_frequencies(
        _training_class_pixels(split)
    )
    train_frequency = _training_class_frequency(split)

    evaluator_config = {
        "label": EVALUATOR_LABEL, "version": EVALUATOR_VERSION, "subsets": list(SUBSETS),
        "resolution": [dataset_cfg.expected.width, dataset_cfg.expected.height],
        "valid_pixels_only": True,
        "structural_ids": list(STRUCTURAL_IDS),
        "background_id": semantic_cfg.background_id,
        "aggregation": "split_confusion_then_metric",
        "absent_class": "missing, never zero or one",
        "prediction": "argmax of normalized pixel class probabilities",
        "temperature": semantic_cfg.temperature,
        "probability_epsilon": semantic_cfg.probability_epsilon,
        "boundary_f1": {"tolerance_native_px": 2, "role": "diagnostic"},
        "determinism": {"torch_deterministic_algorithms": True, "warn_only": True, "cudnn_benchmark": False},
        "backend": {f.name: getattr(backend_cfg, f.name) for f in backend_cfg.__dataclass_fields__.values()},
        "trivial_predictors": [
            {"name": trivial_overall.name, "constant_class": trivial_overall.constant_class,
             "derivation": trivial_overall.derivation},
            {"name": trivial_structural.name, "constant_class": trivial_structural.constant_class,
             "derivation": trivial_structural.derivation},
        ],
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    per_subset, all_rows, representative = {}, [], {}
    for subset_name in SUBSETS:
        frame_ids = sorted(getattr(split, subset_name))
        subset_dir = args.output_dir / subset_name
        conf = empty_confusion(num_classes)
        conf_trivial = {trivial_overall.name: empty_confusion(num_classes),
                        trivial_structural.name: empty_confusion(num_classes)}
        rows = []
        for frame_id in frame_ids:
            camera = normalized_cameras[frame_id]
            sample = dataset.get(frame_id)
            if sample.semantic is None:
                print(f"BLOCKER: validation frame {frame_id} carries no ground-truth mask", file=sys.stderr)
                return 2
            target = sample.semantic.to(device)
            valid = sample.valid.to(device)
            torch.cuda.synchronize()
            render_start = time.perf_counter()
            with torch.inference_mode():
                semantic_pass = rasterize_semantic(
                    model, semantic_logits, camera, backend_cfg,
                    temperature=semantic_cfg.temperature,
                    probability_epsilon=semantic_cfg.probability_epsilon,
                    background_id=semantic_cfg.background_id,
                )
            torch.cuda.synchronize()
            render_seconds = time.perf_counter() - render_start
            probabilities = semantic_pass.probabilities
            prediction = semantic_class_ids(probabilities)

            probability_sum = probabilities.sum(dim=0)
            max_deviation = float((probability_sum - 1.0).abs().max())
            if max_deviation > 1e-4 or not torch.isfinite(probabilities).all():
                print(f"BLOCKER: frame {frame_id} produced probabilities that are not a distribution "
                      f"(max |sum-1| = {max_deviation:g})", file=sys.stderr)
                return 2

            view_conf = view_confusion(prediction, target, valid, num_classes=num_classes).cpu()
            conf += view_conf
            for predictor in (trivial_overall, trivial_structural):
                conf_trivial[predictor.name] += constant_prediction_confusion(
                    target, valid, predictor.constant_class, num_classes=num_classes
                ).cpu()

            view_metrics = semantic_metrics(view_conf, structural_ids=STRUCTURAL_IDS)
            boundary = _per_view_boundary_f1(
                prediction.cpu().numpy(), target.cpu().numpy(), valid.cpu().numpy()
            )
            valid_count = int(valid.sum().item())
            row = {
                "frame_id": int(frame_id), "subset": subset_name,
                "valid_pixel_count": valid_count,
                "view_structural_miou": view_metrics.structural_miou,
                "view_five_class_miou": view_metrics.five_class_miou,
                "mean_alpha": float(semantic_pass.alpha[valid].mean().item()),
                "render_seconds": render_seconds,
                "boundary_f1_macro": boundary["macro"],
            }
            for class_id in range(num_classes):
                key = CLASS_NAMES.get(class_id, str(class_id))
                row[f"iou_{key}"] = view_metrics.per_class_iou[str(class_id)]
                row[f"precision_{key}"] = view_metrics.per_class_precision[str(class_id)]
                row[f"recall_{key}"] = view_metrics.per_class_recall[str(class_id)]
                row[f"gt_pixels_{key}"] = int(view_conf[class_id, :].sum())
                row[f"pred_pixels_{key}"] = int(view_conf[:, class_id].sum())
                if class_id in STRUCTURAL_IDS:
                    row[f"boundary_f1_{key}"] = boundary[str(class_id)]
            # RAW counts, so every aggregate in the report can be rebuilt from disk.
            row["confusion_flat"] = ";".join(str(int(v)) for v in view_conf.reshape(-1).tolist())
            rows.append(row)

        summary = summarize_confusion(conf, structural_ids=STRUCTURAL_IDS)
        summary["train_frequency"] = train_frequency
        summary["num_views"] = len(rows)
        summary["total_render_seconds"] = sum(r["render_seconds"] for r in rows)
        trivial_summary = {}
        for predictor in (trivial_overall, trivial_structural):
            trivial_block = summarize_confusion(conf_trivial[predictor.name], structural_ids=STRUCTURAL_IDS)
            trivial_block["constant_class"] = predictor.constant_class
            trivial_block["derivation"] = predictor.derivation
            trivial_summary[predictor.name] = trivial_block
        summary["exceeds_trivial"] = {
            name: (summary["structural_miou"] is not None
                   and block["structural_miou"] is not None
                   and summary["structural_miou"] > block["structural_miou"])
            for name, block in trivial_summary.items()
        }

        representative[subset_name] = _select_representative_frames(rows, args.worst_views)
        per_subset[subset_name] = {"model": summary, "trivial": trivial_summary,
                                   "representative_frames": representative[subset_name]}
        _write_csv(args.output_dir / f"per_view_{subset_name}.csv", rows)
        _write_confusion_csv(args.output_dir / f"confusion_{subset_name}.csv", conf)
        all_rows.extend(rows)

        selected = sorted(set(representative[subset_name]["best"]
                              + representative[subset_name]["median"]
                              + representative[subset_name]["worst"]))
        for frame_id in selected:
            camera = normalized_cameras[frame_id]
            sample = dataset.get(frame_id)
            with torch.inference_mode():
                semantic_pass = rasterize_semantic(
                    model, semantic_logits, camera, backend_cfg,
                    temperature=semantic_cfg.temperature,
                    probability_epsilon=semantic_cfg.probability_epsilon,
                    background_id=semantic_cfg.background_id,
                )
                rgb_output = render_rgb(model, camera, backend_cfg, sh_degree_active=backend_cfg.sh_degree_max)
            _save_panel(
                subset_dir, frame_id, rgb_output.rgb, sample.rgb.to(device),
                semantic_class_ids(semantic_pass.probabilities), sample.semantic.to(device),
                sample.valid.to(device), semantic_pass.alpha,
            )

    torch.cuda.synchronize()
    runtime_seconds = time.perf_counter() - evaluation_start
    payload = {
        "evaluator": EVALUATOR_LABEL,
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_config_sha256": _json_sha256(evaluator_config),
        "evaluator_source_sha256": _sha256(Path(__file__)),
        "protocol_id": PROTOCOL_ID,
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_completed_step": completed_step,
        "dataset_config_sha256": dataset_config_hash,
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        "train_config_sha256": train_config_hash,
        arm_hash_key: arm_config_hash,
        "num_gaussians": int(model.means.shape[0]),
        "num_semantic_logits": int(semantic_logits.shape[0]),
        "subsets": per_subset,
    }
    _write_json_atomic(args.output_dir / "semantic_metrics.json", payload)
    _write_json_atomic(args.output_dir / "semantic_evaluator_config.json", evaluator_config)

    gpu = torch.cuda.get_device_properties(0)
    _write_json_atomic(args.output_dir / "semantic_evaluation_metadata.json", {
        "status": "complete", "stage": "project_semantic_pr5a_semantic_evaluation",
        "evaluator": EVALUATOR_LABEL, "evaluator_version": EVALUATOR_VERSION,
        "evaluator_source_sha256": _sha256(Path(__file__)),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "runtime_seconds": runtime_seconds,
        "hardware": {"os": platform.platform(), "gpu": gpu.name,
                     "gpu_total_memory_bytes": gpu.total_memory,
                     "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated()},
        "dependencies": {"python": platform.python_version(), "torch": torch.__version__,
                         "torch_cuda": torch.version.cuda,
                         "gsplat": importlib_metadata.version("gsplat")},
        "num_views": len(all_rows),
    })
    print(json.dumps({subset: {
        "structural_miou": block["model"]["structural_miou"],
        "five_class_miou": block["model"]["five_class_miou"],
        "per_class_iou": block["model"]["per_class_iou"],
        "exceeds_trivial": block["model"]["exceeds_trivial"],
    } for subset, block in per_subset.items()}, indent=2, allow_nan=True))
    return 0


def _training_class_pixels(split) -> dict:
    """Class pixel counts over LABELED TRAINING frames, read from the frozen split
    artifact's own `class_pixels` records. Training statistics only -- no validation
    mask contributes, and nothing is recomputed here that the split did not seal."""
    counts = {}
    for frame_id in split.train_labeled:
        record = split.frame_metadata[str(frame_id)]
        for class_id, pixels in record.get("class_pixels", {}).items():
            counts[int(class_id)] = counts.get(int(class_id), 0) + int(pixels)
    if not counts:
        raise SystemExit("BLOCKER: the frozen split carries no training class_pixels records")
    return counts


def _training_class_frequency(split) -> dict:
    counts = _training_class_pixels(split)
    total = sum(counts.values())
    return {str(class_id): counts[class_id] / total for class_id in sorted(counts)}


if __name__ == "__main__":
    raise SystemExit(main())
