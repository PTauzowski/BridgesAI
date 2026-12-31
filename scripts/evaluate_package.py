#!/usr/bin/env python
"""Score a package of rendered held-out views (images and label maps as PNG files) against the photographs and annotations.

    python scripts/evaluate_package.py --package-dir <package> --output <report.json> [--split-path ...] [--device cuda]

The same script scores our two-model system and every baseline, so all methods in Tables 8, 10, 12 and 13 share one
evaluation. It reads the PNG files and never renders. Scored are the views whose `input_image_id` is a held-out view of
the split; other views are listed and ignored. The reference follows the package's own image space:

  distorted     the original photograph and the annotation in original image space; every pixel is valid
  undistorted   the undistorted photograph and annotation with the validity mask of the undistortion

Metrics (icshm.evaluation.metrics): PSNR pooled over the pixels of a view set and averaged over the views, SSIM, LPIPS
(AlexNet and VGG), and from the pooled confusion matrix the IoU of every class and the structural mIoU (mean of deck,
cable, tower and foundation). Results per view are stored too. Runs on the CPU; --device cuda is faster.
"""

import argparse
import json
import math
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image  # noqa: E402

from icshm.export.submission_package import (  # noqa: E402
    OFFICIAL_CLASS_IDS, STRUCTURAL_CLASS_IDS, read_package_metadata, sha256_file,
)

SUBSETS = ("val_interpolation", "val_extrapolation")
NUM_CLASSES = 5


def pooled_psnr(rows: list) -> float:
    pixels = sum(r["valid_pixels"] for r in rows)
    mse = sum(r["mse"] * r["valid_pixels"] for r in rows) / pixels
    return float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)


def load_package_view(package_dir: Path, stem: str) -> tuple:
    with Image.open(package_dir / "rgb" / f"{stem}.png") as image:
        rgb = np.asarray(image).astype(np.float32) / 255.0
    with Image.open(package_dir / "semantic" / f"{stem}.png") as image:
        labels = np.asarray(image).astype(np.int64)
    return rgb, labels


def evaluate(package_dir: Path, dataset_config: Path, split_path: Path, device: str = "cpu") -> dict:
    from icshm.data.dataset import _load_rgb_array, load_dataset
    from icshm.data.labelme import rasterize, read_annotation
    from icshm.data.splits import load_split
    from icshm.evaluation.metrics import rgb_metrics, semantic_metrics, update_confusion
    from icshm.utils.config import DatasetConfig, load_config, resolve_config

    metadata = read_package_metadata(package_dir)
    output_space = metadata["output_space"]
    cfg = resolve_config(load_config(dataset_config, DatasetConfig))
    dataset = load_dataset(cfg)
    split = load_split(split_path, expected_manifest_sha256=dataset.manifest.sha256)
    subset_of = {int(fid): subset for subset in SUBSETS for fid in getattr(split, subset)}

    scored = {subset: {"rows": [], "confusion": torch.zeros(NUM_CLASSES, NUM_CLASSES, dtype=torch.int64)}
              for subset in SUBSETS}
    unscorable = []
    for view in metadata["views"]:
        frame_id = int(view["input_image_id"])
        stem = Path(view["rgb_png"]).stem
        subset = subset_of.get(frame_id)
        if subset is None or frame_id not in dataset.cameras.cameras or frame_id not in dataset.annotation_paths:
            unscorable.append({"stem": stem, "input_image_id": frame_id,
                               "reason": "not a labeled held-out frame of this split"})
            continue
        rgb_np, labels_np = load_package_view(package_dir, stem)
        camera = dataset.cameras.cameras[frame_id]
        if output_space == "distorted":
            raw = _load_rgb_array(dataset.image_paths[frame_id])
            target = torch.from_numpy(np.ascontiguousarray(raw.transpose(2, 0, 1))).float()
            annotation = read_annotation(dataset.annotation_paths[frame_id], cfg.classes, cfg.annotation_aliases)
            mask = rasterize(annotation, (camera.width, camera.height), cfg.overlap_priority_low_to_high, cfg.classes)
            target_semantic = torch.from_numpy(mask.label_map.astype(np.int64))
            valid = torch.ones((camera.height, camera.width), dtype=torch.bool)
        else:
            sample = dataset.get(frame_id)
            target, target_semantic, valid = sample.rgb, sample.semantic, sample.valid

        pred = torch.from_numpy(np.ascontiguousarray(rgb_np.transpose(2, 0, 1))).float().to(device)
        target, valid = target.to(device), valid.to(device)
        metrics = rgb_metrics(pred, target, valid, compute_vgg_lpips=True)
        mse = ((pred - target) ** 2)[valid.unsqueeze(0).expand_as(pred)].mean().item()
        scored[subset]["rows"].append({
            "stem": stem, "frame_id": frame_id, "mse": mse, "valid_pixels": int(valid.sum().item()),
            "psnr": metrics.psnr, "ssim": metrics.ssim, "lpips_alex": metrics.lpips_alex,
            "lpips_vgg": metrics.lpips_vgg,
        })
        update_confusion(scored[subset]["confusion"], torch.from_numpy(labels_np),
                         target_semantic.to(torch.int64).cpu(), valid.cpu())

    measured = {}
    for subset, block in scored.items():
        rows = block["rows"]
        if not rows:
            continue
        semantics = semantic_metrics(block["confusion"], structural_ids=STRUCTURAL_CLASS_IDS)
        measured[subset] = {
            "num_views": len(rows),
            "frame_ids": sorted(r["frame_id"] for r in rows),
            "pooled_mse_psnr": pooled_psnr(rows),
            "mean_view_psnr": float(np.mean([r["psnr"] for r in rows])),
            "mean_ssim": float(np.mean([r["ssim"] for r in rows])),
            "mean_lpips_alex": float(np.mean([r["lpips_alex"] for r in rows])),
            "mean_lpips_vgg": float(np.mean([r["lpips_vgg"] for r in rows])),
            "structural_miou": semantics.structural_miou,
            "five_class_miou": semantics.five_class_miou,
            "per_class_iou": semantics.per_class_iou,
            "confusion_matrix": block["confusion"].tolist(),
            "per_view": rows,
        }

    return {
        "kind": "PACKAGE_EVALUATION",
        "evaluated_at_utc": datetime.now(timezone.utc).isoformat(),
        "package_dir": str(package_dir),
        "package_metadata_sha256": sha256_file(package_dir / "metadata.json"),
        "output_space": output_space,
        "rgb_interpolation": metadata.get("rgb_interpolation"),
        "semantic_interpolation": metadata.get("semantic_interpolation"),
        "checkpoint_sha256": (metadata.get("checkpoint") or {}).get("checkpoint_sha256"),
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        "official_class_ids": list(OFFICIAL_CLASS_IDS),
        "measured": measured,
        "unscorable_views": unscorable,
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--package-dir", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--device", default="cpu")
    args = parser.parse_args()

    report = evaluate(args.package_dir, args.dataset_config, args.split_path, device=args.device)
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        args.output.write_text(json.dumps(report, indent=2, sort_keys=True, default=str) + "\n")
    summary = {k: v for k, v in report.items() if k not in ("measured", "unscorable_views")}
    summary["measured"] = {subset: {k: v for k, v in block.items() if k not in ("per_view", "confusion_matrix")}
                           for subset, block in report["measured"].items()}
    print(json.dumps(summary, indent=2, sort_keys=True, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
