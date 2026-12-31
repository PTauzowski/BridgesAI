#!/usr/bin/env python
"""Image quality of a checkpoint on the held-out views: PSNR, SSIM and LPIPS (Section 3.12). Needs CUDA and gsplat.

Writes metrics.json (interpolation and extrapolation separately: PSNR pooled over all pixels, means over the views), one
per_view_<set>.csv per view set, and for every view the render, the photograph and the error image. All in undistorted
image space, on the pixels that are valid after the undistortion. The near plane is the 0.01 of the config; use
scripts/evaluate_at_near_plane.py for any other value.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import platform
import shlex
import subprocess
import sys
import time
from dataclasses import asdict
from datetime import datetime, timezone
from importlib import metadata as importlib_metadata
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageDraw  # noqa: E402

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.splits import load_split  # noqa: E402
from icshm.evaluation.metrics import rgb_metrics  # noqa: E402
from icshm.geometry.cameras import apply_scene_transform, normalize_scene  # noqa: E402
from icshm.model.gaussian_model import GaussianModel  # noqa: E402
from icshm.model.render import render as render_checkpoint  # noqa: E402
from icshm.utils.config import DatasetConfig, RgbTrainConfig, canonical_config_hash, load_config, resolve_config  # noqa: E402
from icshm.utils.image import write_png_atomic  # noqa: E402

EVALUATOR_LABEL = "LOCAL_STAGE1_EVALUATOR"
EVALUATOR_VERSION = "local-stage1-rgb-v1"
PROTOCOL_ID = "ICSHM2026-P2-S1-EPL-001"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _json_sha256(value: dict) -> str:
    encoded = json.dumps(value, sort_keys=True, separators=(",", ":")).encode()
    return hashlib.sha256(encoded).hexdigest()


def _write_json_atomic(path: Path, value: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=True))
    temporary.replace(path)


def _git_state() -> dict:
    def run(*args):
        try:
            result = subprocess.run(
                ["git", *args], cwd=REPO_ROOT, capture_output=True, text=True,
                timeout=60, check=False,
            )
        except (OSError, subprocess.TimeoutExpired):
            return None
        return result.stdout.strip() if result.returncode == 0 else None

    commit = run("rev-parse", "HEAD")
    status = run("status", "--porcelain")
    return {
        "commit": commit or "UNAVAILABLE",
        "dirty": None if status is None else bool(status),
        "status_porcelain": status,
    }


def _package_versions() -> dict:
    packages = ["torch", "gsplat", "lpips", "numpy", "pillow", "scipy", "pyyaml"]
    versions = {}
    for package in packages:
        try:
            versions[package] = importlib_metadata.version(package)
        except importlib_metadata.PackageNotFoundError:
            versions[package] = None
    versions["python"] = platform.python_version()
    versions["torch_cuda"] = torch.version.cuda
    return versions


def _host_ram_bytes():
    try:
        return int(os.sysconf("SC_PAGE_SIZE") * os.sysconf("SC_PHYS_PAGES"))
    except (AttributeError, OSError, ValueError):
        return None


def _pooled_mse_psnr(rows_mse_and_count: list) -> float:
    total_weighted_mse = sum(mse * count for mse, count in rows_mse_and_count)
    total_count = sum(count for _mse, count in rows_mse_and_count)
    if total_count == 0:
        return float("nan")
    pooled_mse = total_weighted_mse / total_count
    return float("inf") if pooled_mse == 0 else 10 * math.log10(1.0 / pooled_mse)


def _distribution(rows: list, key: str, lower_is_better: bool) -> dict:
    values = [float(row[key]) for row in rows]
    array = np.asarray(values, dtype=np.float64)
    ordered = sorted(rows, key=lambda row: row[key], reverse=not lower_is_better)
    median_value = float(np.median(array))
    median_order = sorted(rows, key=lambda row: (abs(row[key] - median_value), row["frame_id"]))
    return {
        "count": len(values),
        "mean": float(array.mean()),
        "median": median_value,
        "std_population": float(array.std(ddof=0)),
        "min": float(array.min()),
        "max": float(array.max()),
        "q05": float(np.quantile(array, 0.05)),
        "q25": float(np.quantile(array, 0.25)),
        "q75": float(np.quantile(array, 0.75)),
        "q95": float(np.quantile(array, 0.95)),
        "best_frame_ids": [int(row["frame_id"]) for row in ordered[:3]],
        "median_frame_ids": [int(row["frame_id"]) for row in median_order[:3]],
        "worst_frame_ids": [int(row["frame_id"]) for row in ordered[-5:][::-1]],
    }


def _tensor_rgb_u8(tensor: torch.Tensor, valid: torch.Tensor) -> np.ndarray:
    masked = torch.where(valid.unsqueeze(0), tensor.clamp(0, 1), torch.zeros_like(tensor))
    return masked.mul(255).round().to(torch.uint8).permute(1, 2, 0).contiguous().numpy()


def _save_render_triplet(
    output_dir: Path, frame_id: int, pred: torch.Tensor, target: torch.Tensor,
    valid: torch.Tensor,
) -> None:
    frame_dir = output_dir / "renders" / str(frame_id)
    pred_cpu = pred.detach().cpu()
    target_cpu = target.detach().cpu()
    valid_cpu = valid.detach().cpu()
    absolute_error = (pred_cpu - target_cpu).abs()
    write_png_atomic(frame_dir / "prediction.png", _tensor_rgb_u8(pred_cpu, valid_cpu))
    write_png_atomic(frame_dir / "reference.png", _tensor_rgb_u8(target_cpu, valid_cpu))
    write_png_atomic(frame_dir / "absolute_error_rgb.png", _tensor_rgb_u8(absolute_error, valid_cpu))
    write_png_atomic(frame_dir / "valid_mask.png", valid_cpu.to(torch.uint8).mul(255).numpy())


def _create_contact_sheet(subset_dir: Path, rows: list, distributions: dict) -> None:
    roles = {}
    for category in ("best_frame_ids", "median_frame_ids", "worst_frame_ids"):
        for frame_id in distributions["psnr"][category]:
            roles.setdefault(frame_id, []).append(f"psnr:{category.removesuffix('_frame_ids')}")
    for frame_id in distributions["lpips_alex"]["worst_frame_ids"][:3]:
        roles.setdefault(frame_id, []).append("lpips_alex:worst")
    selected = sorted(roles)
    if not selected:
        return

    row_by_id = {int(row["frame_id"]): row for row in rows}
    cell_width, image_height, label_height = 330, 247, 52
    sheet = Image.new("RGB", (cell_width * 3, (image_height + label_height) * len(selected)), "white")
    draw = ImageDraw.Draw(sheet)
    resampling = getattr(Image, "Resampling", Image).LANCZOS
    filenames = ("reference.png", "prediction.png", "absolute_error_rgb.png")
    column_names = ("Reference", "Prediction", "Absolute RGB error")
    for row_index, frame_id in enumerate(selected):
        row = row_by_id[frame_id]
        top = row_index * (image_height + label_height)
        label = (
            f"frame {frame_id} | PSNR {row['psnr']:.3f} | SSIM {row['ssim']:.4f} | "
            f"LPIPS-A {row['lpips_alex']:.4f} | {', '.join(roles[frame_id])}"
        )
        draw.text((5, top + 3), label, fill="black")
        for column, (filename, column_name) in enumerate(zip(filenames, column_names)):
            path = subset_dir / "renders" / str(frame_id) / filename
            with Image.open(path) as source:
                image = source.convert("RGB")
                image.thumbnail((cell_width, image_height), resampling)
                x = column * cell_width + (cell_width - image.width) // 2
                y = top + label_height + (image_height - image.height) // 2
                sheet.paste(image, (x, y))
            draw.text((column * cell_width + 5, top + 29), column_name, fill="black")
    temporary = subset_dir / "representative_contact_sheet.tmp.png"
    sheet.save(temporary)
    temporary.replace(subset_dir / "representative_contact_sheet.png")


def _evaluate_subset(model, cameras, dataset, frame_ids, backend_cfg, device, subset_dir) -> tuple:
    rows = []
    for frame_id in sorted(frame_ids):
        camera = cameras[frame_id]
        sample = dataset.get(frame_id)
        target = sample.rgb.to(device)
        valid = sample.valid.to(device)
        torch.cuda.synchronize()
        render_start = time.perf_counter()
        with torch.inference_mode():
            output = render_checkpoint(model, camera, backend_cfg, sh_degree_active=backend_cfg.sh_degree_max)
        torch.cuda.synchronize()
        render_seconds = time.perf_counter() - render_start
        pred = output.rgb.clamp(0, 1).to(device)
        metrics = rgb_metrics(pred, target, valid, compute_vgg_lpips=True)
        valid_pixel_count = int(valid.sum().item())
        mse = ((pred - target) ** 2)[valid.unsqueeze(0).expand_as(pred)].mean().item()
        rows.append({
            "frame_id": int(frame_id), "psnr": metrics.psnr, "ssim": metrics.ssim,
            "lpips_alex": metrics.lpips_alex, "lpips_vgg": metrics.lpips_vgg,
            "mse": mse, "valid_pixel_count": valid_pixel_count,
            "render_seconds": render_seconds,
        })
        _save_render_triplet(subset_dir, frame_id, pred, target, valid)

    distributions = {
        "psnr": _distribution(rows, "psnr", lower_is_better=False),
        "ssim": _distribution(rows, "ssim", lower_is_better=False),
        "lpips_alex": _distribution(rows, "lpips_alex", lower_is_better=True),
        "lpips_vgg": _distribution(rows, "lpips_vgg", lower_is_better=True),
    }
    aggregate = {
        "num_views": len(rows),
        "mean_view_psnr": distributions["psnr"]["mean"],
        "pooled_mse_psnr": _pooled_mse_psnr([(row["mse"], row["valid_pixel_count"]) for row in rows]),
        "mean_ssim": distributions["ssim"]["mean"],
        "mean_lpips_alex": distributions["lpips_alex"]["mean"],
        "mean_lpips_vgg": distributions["lpips_vgg"]["mean"],
        "distributions": distributions,
        "total_render_seconds": sum(row["render_seconds"] for row in rows),
    }
    aggregate["render_views_per_second"] = (
        len(rows) / aggregate["total_render_seconds"] if aggregate["total_render_seconds"] else None
    )
    _create_contact_sheet(subset_dir, rows, distributions)
    return rows, aggregate


def _write_csv(path: Path, rows: list) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as stream:
        if not rows:
            return
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--train-config", type=Path, default=REPO_ROOT / "configs/train/reference_rgb_a6000.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    checkpoint_sha256 = _sha256(args.checkpoint)
    if checkpoint_sha256 != args.expected_checkpoint_sha256.lower():
        print(
            f"BLOCKER: checkpoint SHA-256 mismatch: expected {args.expected_checkpoint_sha256}, got {checkpoint_sha256}",
            file=sys.stderr,
        )
        return 2
    if args.device != "cuda":
        print("BLOCKER: recovered Reference Baseline evaluation requires --device cuda.", file=sys.stderr)
        return 2
    if not torch.cuda.is_available():
        print("BLOCKER: no CUDA GPU on this machine; real-checkpoint evaluation cannot run here.", file=sys.stderr)
        return 1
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
    cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    dataset_config_hash = canonical_config_hash(cfg)
    train_cfg = resolve_config(load_config(args.train_config, RgbTrainConfig))
    train_config_hash = canonical_config_hash(train_cfg)
    dataset = load_dataset(cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)
    transform = normalize_scene(dataset.cameras.cameras)
    normalized_cameras = {
        frame_id: apply_scene_transform(camera, transform)
        for frame_id, camera in dataset.cameras.cameras.items()
    }

    checkpoint = torch.load(args.checkpoint, map_location="cpu", weights_only=False)
    checkpoint_hashes = checkpoint.get("hashes", {})
    expected_internal = {
        "protocol_id": PROTOCOL_ID,
        "dataset_config_sha256": dataset_config_hash,
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        "train_config_sha256": train_config_hash,
    }
    disagreements = {
        key: {"checkpoint": checkpoint_hashes.get(key), "evaluation": value}
        for key, value in expected_internal.items() if checkpoint_hashes.get(key) != value
    }
    if disagreements:
        print(f"BLOCKER: checkpoint/evaluation hash disagreement: {disagreements}", file=sys.stderr)
        return 2
    if checkpoint.get("completed_step") != 30000:
        print(f"BLOCKER: expected completed_step=30000, got {checkpoint.get('completed_step')}", file=sys.stderr)
        return 2

    device = torch.device(args.device)
    model_state = {key: value.to(device) for key, value in checkpoint["model_state"].items()}
    model = GaussianModel.from_state_dict(model_state)
    completed_step = int(checkpoint["completed_step"])
    del checkpoint, model_state
    backend_cfg = train_cfg.backend
    evaluator_config = {
        "label": EVALUATOR_LABEL,
        "version": EVALUATOR_VERSION,
        "subsets": ["val_interpolation", "val_extrapolation"],
        "resolution": [1320, 989],
        "valid_pixels_only": True,
        "determinism": {"torch_deterministic_algorithms": True, "warn_only": True, "cudnn_benchmark": False},
        "psnr": {"data_range": 1.0, "aggregation": ["mean_per_view", "pooled_mse"]},
        "ssim": {"window": 11, "sigma": 1.5, "no_padding": True, "fully_valid_support_only": True},
        "lpips": {"primary": "alex", "sensitivity": "vgg", "version": "0.1", "input_range": [-1, 1]},
        "backend": asdict(backend_cfg),
    }

    args.output_dir.mkdir(parents=True, exist_ok=True)
    aggregate_by_subset = {}
    all_rows = []
    for subset_name, frame_ids in (
        ("val_interpolation", split.val_interpolation),
        ("val_extrapolation", split.val_extrapolation),
    ):
        subset_dir = args.output_dir / subset_name
        rows, aggregate = _evaluate_subset(
            model, normalized_cameras, dataset, frame_ids, backend_cfg, device, subset_dir,
        )
        _write_csv(args.output_dir / f"per_view_{subset_name}.csv", rows)
        aggregate_by_subset[subset_name] = aggregate
        all_rows.extend({"subset": subset_name, **row} for row in rows)

    torch.cuda.synchronize()
    finished_at = datetime.now(timezone.utc)
    runtime_seconds = time.perf_counter() - evaluation_start
    total_render_seconds = sum(row["render_seconds"] for row in all_rows)
    metrics_payload = {
        "evaluator": EVALUATOR_LABEL,
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_config_sha256": _json_sha256(evaluator_config),
        "protocol_id": PROTOCOL_ID,
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint_completed_step": completed_step,
        "dataset_config_sha256": dataset_config_hash,
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        "train_config_sha256": train_config_hash,
        "organizer_status": "No composite score is computed.",
        **aggregate_by_subset,
    }
    _write_json_atomic(args.output_dir / "metrics.json", metrics_payload)
    _write_json_atomic(args.output_dir / "evaluator_config.json", evaluator_config)

    gpu = torch.cuda.get_device_properties(0)
    metadata_payload = {
        "status": "complete",
        "stage": "reference_baseline_recovered_evaluation",
        "evaluator": EVALUATOR_LABEL,
        "evaluator_version": EVALUATOR_VERSION,
        "evaluator_source_path": str(Path(__file__).resolve()),
        "evaluator_source_sha256": _sha256(Path(__file__)),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "started_at_utc": started_at.isoformat(),
        "finished_at_utc": finished_at.isoformat(),
        "runtime_seconds": runtime_seconds,
        "checkpoint_path": str(args.checkpoint),
        "checkpoint_sha256": checkpoint_sha256,
        "dataset_config_sha256": dataset_config_hash,
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        "train_config_sha256": train_config_hash,
        "source_git": _git_state(),
        "dependencies": _package_versions(),
        "hardware": {
            "os": platform.platform(), "machine": platform.machine(),
            "host_ram_bytes": _host_ram_bytes(), "gpu": gpu.name,
            "gpu_total_memory_bytes": gpu.total_memory,
            "cuda_device_count": torch.cuda.device_count(),
            "peak_gpu_allocated_bytes": torch.cuda.max_memory_allocated(),
            "peak_gpu_reserved_bytes": torch.cuda.max_memory_reserved(),
        },
        "performance": {
            "num_views": len(all_rows), "total_render_seconds": total_render_seconds,
            "render_views_per_second": len(all_rows) / total_render_seconds if total_render_seconds else None,
        },
    }
    _write_json_atomic(args.output_dir / "evaluation_metadata.json", metadata_payload)
    print(json.dumps(metrics_payload, indent=2, allow_nan=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
