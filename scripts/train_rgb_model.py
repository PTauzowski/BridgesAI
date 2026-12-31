#!/usr/bin/env python
"""Train a model without labels (Sections 3.4 and 3.5). Needs CUDA and gsplat.

    python scripts/train_rgb_model.py --arm-config configs/train/project_rgb_pr4g_baseline_seed29.yaml ...   # plain model
    python scripts/train_rgb_model.py --arm-config configs/train/project_rgb_pr4g_b_global_seed29.yaml ...   # RGB model

Both models use the same training config (configs/train/project_rgb_pr4g_seed<S>.yaml). The "arm" config holds only the
difference: the RGB model has the footprint regulariser, which penalises Gaussians whose projected size is far below the
pixel spacing. The arm config contains the SHA-256 of the training config, which is checked before the training starts,
so the two models of one seed cannot differ in anything else.
"""

import argparse
import hashlib
import json
import shlex
import sys
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import torch  # noqa: E402

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.init_colors import colorize_sparse_cloud  # noqa: E402
from icshm.data.splits import load_split  # noqa: E402
from icshm.geometry.cameras import apply_scene_transform, normalize_scene, transform_points  # noqa: E402
from icshm.geometry.triangulation import read_tracks, triangulate_tracks  # noqa: E402
from icshm.model.gaussian_model import GaussianModel  # noqa: E402
from icshm.training.sampling_bound import (  # noqa: E402
    BACKEND_CUDA_PACKED, MODE_BASELINE, build_sampling_bound, build_training_cameras,
)
from icshm.training.trainer import TrainerError, resume, train  # noqa: E402
from icshm.utils.config import (  # noqa: E402
    DatasetConfig, Pr4fArmConfig, RgbTrainConfig, canonical_config_hash, load_config, resolve_config,
)
from icshm.utils.reproducibility import capture_metadata, write_metadata_atomic  # noqa: E402


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with open(path, "rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--arm-config", type=Path, required=True)
    parser.add_argument("--dataset-config", type=Path, default=REPO_ROOT / "configs/dataset/icshm2026.yaml")
    parser.add_argument("--split-path", type=Path, default=REPO_ROOT / "splits/stage1_primary.json")
    parser.add_argument("--output-dir", type=Path, default=None)
    parser.add_argument("--resume-from", type=Path, default=None)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--max-steps", type=int, default=None,
                        help="SOFTWARE CHECKS ONLY. A short run is not scientific evidence "
                             "(work-package section 9); the frozen comparison is 30k.")
    parser.add_argument("--tile-size", type=int, default=16, help="performance-only; never scientific")
    parser.add_argument("--channel-chunk", type=int, default=32, help="performance-only; never scientific")
    parser.add_argument("--camera-chunk", type=int, default=16,
                        help="performance-only: cameras per projection sweep chunk. min/max/count "
                             "are associative, so this cannot change any observable")
    parser.add_argument("--allow-cpu-reference-projection", action="store_true",
                        help="permit gsplat's pure-torch projection fallback. DRY RUNS ONLY: it omits "
                             "the opacity-tightened radius bound the training rasterizer applies")
    args = parser.parse_args()

    if not torch.cuda.is_available() and args.device.startswith("cuda"):
        print("BLOCKER: no CUDA GPU on this machine; PR4-F training cannot run here.", file=sys.stderr)
        return 1

    arm_cfg = resolve_config(load_config(args.arm_config, Pr4fArmConfig))
    base_train_path = REPO_ROOT / arm_cfg.base_train_config
    prereg_path = REPO_ROOT / arm_cfg.preregistration

    actual_base = sha256_file(base_train_path)
    if actual_base != arm_cfg.expected_base_train_config_sha256:
        print(f"BLOCKER: frozen training config changed ({actual_base} != "
              f"{arm_cfg.expected_base_train_config_sha256}); STOP", file=sys.stderr)
        return 2
    actual_prereg = sha256_file(prereg_path)
    if actual_prereg != arm_cfg.expected_preregistration_sha256:
        print(f"BLOCKER: preregistration digest changed ({actual_prereg} != "
              f"{arm_cfg.expected_preregistration_sha256}); STOP", file=sys.stderr)
        return 2

    dataset_cfg = resolve_config(load_config(args.dataset_config, DatasetConfig))
    train_cfg = resolve_config(load_config(base_train_path, RgbTrainConfig))
    dataset_config_hash = canonical_config_hash(dataset_cfg)
    train_config_hash = canonical_config_hash(train_cfg)
    arm_config_hash = canonical_config_hash(arm_cfg)

    dataset = load_dataset(dataset_cfg)
    split = load_split(args.split_path, expected_manifest_sha256=dataset.manifest.sha256)

    transform = normalize_scene(dataset.cameras.cameras)
    normalized_cameras = {fid: apply_scene_transform(cam, transform) for fid, cam in dataset.cameras.cameras.items()}

    tracks = read_tracks(Path(dataset_cfg.root) / dataset_cfg.colmap_dir / "images.txt")
    raw_cloud = triangulate_tracks(tracks, dataset.cameras, dataset_cfg.initialization, max_tracks=None)
    normalized_points = transform_points(raw_cloud.points, transform)
    train_frame_ids = list(split.train_labeled) + list(split.train_unlabeled)
    colors = colorize_sparse_cloud(raw_cloud, tracks, dataset.image_paths, train_frame_ids=train_frame_ids)

    model = GaussianModel.from_sparse_cloud(
        normalized_points, colors, sh_degree=train_cfg.backend.sh_degree_max,
        seed=train_cfg.seed, device=args.device,
    )

    frame_ids = list(split.train_labeled)
    if train_cfg.include_train_unlabeled_rgb:
        frame_ids += list(split.train_unlabeled)

    # THE LEAKAGE GATE. The validation split is passed in as forbidden, so a
    # validation camera cannot reach Candidate B even if the frame lists were
    # assembled wrongly above; build_training_cameras raises instead.
    validation_frame_ids = list(split.val_interpolation) + list(split.val_extrapolation)
    sampling_bound = None
    if arm_cfg.sampling_bound.mode != MODE_BASELINE:
        training_cameras = build_training_cameras(
            normalized_cameras, frame_ids, validation_frame_ids, device=args.device,
        )
        sampling_bound = build_sampling_bound(
            arm_cfg.sampling_bound, training_cameras, train_cfg.backend, camera_chunk=args.camera_chunk,
        )

    def get_frame_sample(frame_id):
        sample = dataset.get(frame_id)
        return type(sample)(
            frame_id=sample.frame_id, rgb=sample.rgb.to(args.device), semantic=sample.semantic,
            valid=sample.valid.to(args.device), camera=sample.camera,
        )

    run_dir = Path(args.output_dir) if args.output_dir is not None else Path(train_cfg.output_root) / arm_cfg.run_prefix
    run_dir.mkdir(parents=True, exist_ok=True)
    hashes = {
        "protocol_id": "ICSHM2026-P2-S1-EPL-001",
        "dataset_config_sha256": dataset_config_hash,
        "train_config_sha256": train_config_hash,
        "dataset_manifest_sha256": dataset.manifest.sha256,
        "split_sha256": split.sha256,
        "pr4f_arm": arm_cfg.arm,
        "pr4f_arm_config_sha256": arm_config_hash,
        "pr4f_arm_config_file_sha256": sha256_file(args.arm_config),
        "pr4f_preregistration_sha256": actual_prereg,
        "pr4f_sampling_bound_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/sampling_bound.py"),
        "pr4f_trainer_module_sha256": sha256_file(REPO_ROOT / "src/icshm/training/trainer.py"),
    }
    (run_dir / "arm_provenance.json").write_text(json.dumps({
        **hashes,
        "started_at_utc": datetime.now(timezone.utc).isoformat(),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "sampling_bound_config": {
            field: getattr(arm_cfg.sampling_bound, field)
            for field in ("mode", "activation_step", "recompute_every", "activation_ratio",
                          "strength_ratio", "distance_floor", "visibility_source")
        },
        "training_cameras": 0 if sampling_bound is None else sampling_bound.cameras.num_cameras,
        "validation_cameras_visible_to_intervention": 0,
        "max_steps_override": args.max_steps,
        "camera_chunk": args.camera_chunk,
    }, indent=2, sort_keys=True))

    try:
        common = dict(
            run_dir=run_dir, seed=train_cfg.seed, scene_scale=1.0, max_steps=args.max_steps,
            hashes=hashes, tile_size=args.tile_size, channel_chunk=args.channel_chunk,
            sampling_bound=sampling_bound,
        )
        if args.resume_from is not None:
            status = resume(args.resume_from, train_cfg, model, normalized_cameras, frame_ids,
                            get_frame_sample, **common)
        else:
            status = train(train_cfg, model, normalized_cameras, frame_ids, get_frame_sample, **common)
    except TrainerError as exc:
        print(f"BLOCKER: {exc}", file=sys.stderr)
        return 1

    frozen = {} if sampling_bound is None else sampling_bound.frozen_parameters()
    if sampling_bound is not None and not args.allow_cpu_reference_projection:
        if frozen.get("visibility_backend") != BACKEND_CUDA_PACKED:
            print(f"BLOCKER: visibility came from {frozen.get('visibility_backend')!r}, not the CUDA "
                  "projection kernel; this run is NOT a scientific result", file=sys.stderr)
            return 2

    metadata = capture_metadata(
        {**hashes, "stage": "project_rgb_pr4f_training", "run_status": status.status,
         "completed_steps": status.completed_steps, "final_loss": status.last_loss,
         "sampling_bound_frozen_parameters": frozen,
         "peak_vram_allocated_bytes": (int(torch.cuda.max_memory_allocated())
                                       if torch.cuda.is_available() else None),
         "peak_vram_reserved_bytes": (int(torch.cuda.max_memory_reserved())
                                      if torch.cuda.is_available() else None),
         "finished_at_utc": datetime.now(timezone.utc).isoformat()},
        repo_root=REPO_ROOT,
    )
    write_metadata_atomic(metadata, run_dir / "metadata.json")

    print(json.dumps({"arm": arm_cfg.arm, "status": status.status,
                      "completed_steps": status.completed_steps, "last_loss": status.last_loss,
                      "sampling_bound": frozen}, indent=2, sort_keys=True))
    return 0 if status.status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
