#!/usr/bin/env python
"""Render images and label maps of a joint model for any cameras. Used by the two export scripts.

--test-views (icshm.export.test_views):
  * a COLMAP text folder with cameras.txt and images.txt (camera from world, in the frame of the released poses), or
  * a JSON file in the format `icshm2026-test-views-v1`, which states its pose convention and frame.
  Camera models: SIMPLE_RADIAL and PINHOLE.
Scene normalisation: that of the training, computed from the released cameras (--released-colmap-dir) or read from
--normalization-sidecar; if both are given they must agree. --write-normalization-sidecar stores it.
--output-space:
  undistorted  pinhole render with the camera's own calibration (as in training and evaluation)
  distorted    the same render mapped to the original image with its lens distortion (images: --rgb-interpolation, cubic
               by default; class numbers: always the nearest neighbour)
Output: rgb/<view>.png, semantic/<view>.png (0 background, 1 deck, 2 cable, 3 tower, 4 foundation), metadata.json.
"""

import argparse
import json
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402
from PIL import Image  # noqa: E402

from icshm.export.distortion import DEFAULT_RGB_INTERPOLATION, RGB_INTERPOLATIONS  # noqa: E402
from icshm.export.test_views import (  # noqa: E402
    OUTPUT_SPACES, ExternalViewError, compose_output, frame_sanity, normalizations_agree, read_normalization_sidecar,
    read_test_views, released_normalization,
)

OFFICIAL_CLASS_IDS = {0, 1, 2, 3, 4}


def validate_outputs(rgb_path: Path, semantic_path: Path, width: int, height: int) -> list:
    issues = []
    with Image.open(rgb_path) as img:
        if img.mode != "RGB" or img.size != (width, height):
            issues.append(f"{rgb_path.name}: mode {img.mode} size {img.size}, expected RGB {(width, height)}")
    with Image.open(semantic_path) as img:
        if img.mode != "L" or img.size != (width, height):
            issues.append(f"{semantic_path.name}: mode {img.mode} size {img.size}, expected L {(width, height)}")
        values = set(np.unique(np.asarray(img)).tolist())
        if not values <= OFFICIAL_CLASS_IDS:
            issues.append(f"{semantic_path.name}: class ids {sorted(values - OFFICIAL_CLASS_IDS)} outside 0-4")
    return issues


def camera_record(view) -> dict:
    camera = view.camera
    return {
        "name": view.name, "input_image_id": camera.frame_id, "model": camera.model,
        "width": camera.width, "height": camera.height, "params": list(view.params),
        "K": camera.K_raw.tolist(), "distortion": list(camera.distortion),
        "pose_convention": "colmap_camera_from_world", "qvec_wxyz": list(view.qvec), "tvec": list(view.tvec),
        "world_to_camera_raw": camera.world_to_camera_raw.tolist(),
    }


def run(args, render_fn, loaded_record: dict) -> int:
    """Everything except loading the checkpoint; `render_fn(camera, transform)` returns the pinhole
    (float RGB [H,W,3], uint8 class ids [H,W]). Separated so the pipeline is testable without CUDA."""
    views, source_record = read_test_views(args.test_views)
    if args.names:
        wanted = list(dict.fromkeys(args.names))
        by_name = {v.name: v for v in views}
        missing = [n for n in wanted if n not in by_name]
        if missing:
            raise ExternalViewError(f"requested name(s) not in {args.test_views}: {missing}")
        views = [by_name[n] for n in wanted]

    released = None
    normalization = None
    if args.released_colmap_dir is not None and Path(args.released_colmap_dir).is_dir():
        transform, released, normalization = released_normalization(args.released_colmap_dir)
    if args.normalization_sidecar is not None:
        sidecar_transform, sidecar = read_normalization_sidecar(args.normalization_sidecar)
        if normalization is not None and not normalizations_agree(normalization, sidecar):
            raise ExternalViewError("the normalization sidecar disagrees with the released COLMAP cameras")
        if normalization is None:
            transform, normalization = sidecar_transform, sidecar
    if normalization is None:
        raise ExternalViewError("no scene normalization: give --released-colmap-dir or --normalization-sidecar")
    if args.write_normalization_sidecar is not None:
        Path(args.write_normalization_sidecar).parent.mkdir(parents=True, exist_ok=True)
        Path(args.write_normalization_sidecar).write_text(json.dumps(normalization, indent=2, sort_keys=True) + "\n")

    frames = frame_sanity(views, transform, released, max_normalized_radius=args.max_normalized_camera_radius)

    output_dir = Path(args.output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ExternalViewError(f"output directory is not empty: {output_dir}")
    rgb_dir, semantic_dir = output_dir / "rgb", output_dir / "semantic"
    rgb_dir.mkdir(parents=True, exist_ok=True)
    semantic_dir.mkdir(parents=True, exist_ok=True)

    per_view, issues = [], []
    for view in views:
        start = time.perf_counter()
        rgb_pinhole, class_ids_pinhole = render_fn(view.camera, transform)
        rgb_u8, class_u8, space_record = compose_output(rgb_pinhole, class_ids_pinhole, view, args.output_space,
                                                        rgb_interpolation=args.rgb_interpolation)
        rgb_path, semantic_path = rgb_dir / f"{view.output_stem}.png", semantic_dir / f"{view.output_stem}.png"
        Image.fromarray(rgb_u8, mode="RGB").save(rgb_path)
        Image.fromarray(class_u8, mode="L").save(semantic_path)
        view_issues = validate_outputs(rgb_path, semantic_path, view.camera.width, view.camera.height)
        issues.extend(view_issues)
        per_view.append({
            **camera_record(view), **space_record, "frame_check": frames[view.name],
            "rgb_png": f"rgb/{view.output_stem}.png", "semantic_png": f"semantic/{view.output_stem}.png",
            "class_ids_present": sorted(np.unique(class_u8).tolist()),
            "seconds": time.perf_counter() - start, "format_issues": view_issues,
        })
        print(f"  {view.name:<28} -> {view.output_stem}.png  [{args.output_space}]"
              + (f"  ISSUES {view_issues}" if view_issues else ""))

    metadata = {
        "kind": "ICSHM2026_TEST_VIEW_RENDER",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "output_space": args.output_space,
        "rgb_interpolation": args.rgb_interpolation if args.output_space == "distorted" else "not_applicable",
        "semantic_interpolation": "nearest",
        "output_space_status": "chosen by the caller",
        "class_ids": {"background": 0, "deck": 1, "stay_cable": 2, "tower": 3, "foundation": 4},
        "rgb_quantization": "clamp [0,1], x255, truncate to uint8 (same rule as render_submission.py)",
        "test_views_source": {"path": str(args.test_views), **source_record},
        "scene_normalization": normalization,
        "max_normalized_camera_radius": args.max_normalized_camera_radius,
        "checkpoint": loaded_record,
        "num_views": len(per_view),
        "views": per_view,
        "format_issues": issues,
    }
    try:
        from icshm.utils.reproducibility import capture_metadata
        metadata = capture_metadata(metadata, repo_root=REPO_ROOT)
    except Exception as exc:  # environment capture must never block writing the record itself
        metadata["environment_capture_error"] = f"{type(exc).__name__}: {exc}"
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n")
    print(f"wrote {len(per_view)} view(s) to {output_dir} in {args.output_space} space")
    if issues:
        print(f"FORMAT ISSUES ({len(issues)}): {issues}", file=sys.stderr)
        return 1
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--expected-checkpoint-sha256", default=None)
    parser.add_argument("--train-config", type=Path, required=True,
                        help="the checkpoint's training config; its backend block is the render backend")
    parser.add_argument("--arm-config", type=Path, default=None,
                        help="semantic arm config; REQUIRED for a checkpoint with semantic logits")
    parser.add_argument("--test-views", type=Path, required=True,
                        help="COLMAP text directory (cameras.txt + images.txt) or icshm2026-test-views-v1 JSON")
    parser.add_argument("--names", nargs="+", default=None, help="render only these image names, in this order")
    parser.add_argument("--output-space", choices=OUTPUT_SPACES, required=True)
    parser.add_argument("--rgb-interpolation", choices=sorted(RGB_INTERPOLATIONS), default=DEFAULT_RGB_INTERPOLATION,
                        help=f"RGB resampling for --output-space distorted only (default: {DEFAULT_RGB_INTERPOLATION}; "
                             "pass bilinear to reproduce outputs made before 2026-09-16). Semantic maps are always "
                             "nearest neighbour; --output-space undistorted does no resampling.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--released-colmap-dir", type=Path, default=REPO_ROOT / "Dataset/camera_parameters")
    parser.add_argument("--normalization-sidecar", type=Path, default=None)
    parser.add_argument("--write-normalization-sidecar", type=Path, default=None)
    parser.add_argument("--max-normalized-camera-radius", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    return parser


def main() -> int:
    args = build_parser().parse_args()
    import torch

    from icshm.export.checkpoint_renderer import CheckpointRenderError, load_for_rendering, render_pinhole

    if args.device != "cuda" or not torch.cuda.is_available():
        print("BLOCKER: rendering a checkpoint requires --device cuda on a CUDA machine with gsplat.", file=sys.stderr)
        return 2
    try:
        loaded = load_for_rendering(args.checkpoint, args.train_config, args.arm_config, args.device,
                                    expected_sha256=args.expected_checkpoint_sha256)
        with torch.inference_mode():
            return run(args, lambda camera, transform: render_pinhole(loaded, camera, transform), loaded.record)
    except (ExternalViewError, CheckpointRenderError) as exc:
        print(f"BLOCKER: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
