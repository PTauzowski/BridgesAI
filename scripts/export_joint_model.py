#!/usr/bin/env python
"""Render images and label maps of ONE joint model for a list of cameras and write them as a checked package.

    <output-dir>/rgb/<view>.png              8-bit image, width and height of the camera
    <output-dir>/semantic/<view>.png         8-bit, class numbers 0-4
    <output-dir>/metadata.json               cameras, image space, digests of the inputs
    <output-dir>/final_submission_record.json, package_validation.json, leakage_audit.json, SHA256SUMS

The cameras come from --test-views (COLMAP text files or JSON, see scripts/render_test_views.py).
--output-space distorted (default) maps the render to the original camera images with their lens distortion: images with
cubic interpolation, class numbers with the nearest neighbour. --output-space undistorted does no resampling.
leakage_audit.json lists every file the render path opened, to show that no photograph or annotation of a held-out view
was read. scripts/evaluate_package.py scores the package. For the two-model system see export_two_model_system.py.
"""

import argparse
import importlib.util
import json
import resource
import shlex
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import numpy as np  # noqa: E402

from icshm.export.distortion import DEFAULT_RGB_INTERPOLATION, RGB_INTERPOLATIONS  # noqa: E402
from icshm.export.leakage import (  # noqa: E402
    audit_interface, classify_reads, classify_writes, default_forbidden_patterns, record_reads,
)
from icshm.export.submission_package import (  # noqa: E402
    OFFICIAL_CLASS_IDS, OFFICIAL_CLASS_NAMES, PackageValidationError, expectations_from_views, sha256_file,
    validate_package, write_manifest,
)
from icshm.export.test_views import OUTPUT_SPACES, ExternalViewError, read_test_views  # noqa: E402

DEFAULT_OUTPUT_SPACE = "distorted"


def load_render_stage():
    """Import scripts/render_test_views.py as a module: the rendering/packaging path is reused,
    not re-implemented, so the final export cannot drift from the validated one."""
    spec = importlib.util.spec_from_file_location("_render_test_views", REPO_ROOT / "scripts/render_test_views.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--checkpoint", type=Path, required=True, help="the frozen trained checkpoint")
    parser.add_argument("--test-views", type=Path, required=True,
                        help="the provided test viewpoints: a COLMAP text directory (cameras.txt + "
                             "images.txt, CAMERA_FROM_WORLD in the released world frame) or an "
                             "icshm2026-test-views-v1 JSON file")
    parser.add_argument("--output-dir", type=Path, required=True, help="must not exist, or be empty")
    parser.add_argument("--train-config", type=Path, default=REPO_ROOT / "configs/train/project_rgb_pr4g_seed29.yaml",
                        help="the checkpoint's training config; its backend block is the render backend")
    parser.add_argument("--arm-config", type=Path,
                        default=REPO_ROOT / "configs/train/project_semantic_pr5a2_c0_coupled_seed29.yaml",
                        help="the sealed semantic arm config; required for a checkpoint with semantic logits")
    parser.add_argument("--expected-checkpoint-sha256", default=None,
                        help="refuse to render unless the checkpoint hashes to this")
    parser.add_argument("--output-space", choices=OUTPUT_SPACES, default=DEFAULT_OUTPUT_SPACE,
                        help=f"default: {DEFAULT_OUTPUT_SPACE} (original SIMPLE_RADIAL camera image grid)")
    parser.add_argument("--rgb-interpolation", choices=sorted(RGB_INTERPOLATIONS), default=DEFAULT_RGB_INTERPOLATION,
                        help=f"RGB re-sampling for --output-space distorted only (default: "
                             f"{DEFAULT_RGB_INTERPOLATION}). Semantic class ids are always nearest neighbour.")
    parser.add_argument("--released-colmap-dir", type=Path, default=REPO_ROOT / "Dataset/camera_parameters",
                        help="released cameras, used ONLY for the training scene normalization")
    parser.add_argument("--normalization-sidecar", type=Path, default=None,
                        help="icshm2026-scene-normalization-v1 sidecar; lets the render run without the dataset")
    parser.add_argument("--write-normalization-sidecar", type=Path, default=None)
    parser.add_argument("--names", nargs="+", default=None, help="render only these view names, in this order")
    parser.add_argument("--max-normalized-camera-radius", type=float, default=3.0)
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--min-rgb-dynamic-range", type=int, default=16,
                        help="validity floor, in uint8 levels, for each rendered image")
    parser.add_argument("--min-structural-fraction", type=float, default=0.0,
                        help="a BLANKET validity floor for the fraction of pixels in classes 1-4 per "
                             "view. Leave at 0 and let --cable-expected-views carry the per-view "
                             "floors: on this scene the frozen reference itself predicts between "
                             "0.2%% and 33%% structural pixels depending on the view")
    parser.add_argument("--require-class-ids", type=int, nargs="*", default=None,
                        help="class ids that must appear somewhere in the package (validity check)")
    parser.add_argument("--cable-expected-views", type=Path, default=None,
                        help="optional JSON list of the views in which the cable class must appear")
    return parser


def _render_arguments(args) -> argparse.Namespace:
    """Exactly the fields scripts/render_test_views.run() reads -- nothing else is passed on."""
    return argparse.Namespace(
        test_views=args.test_views, names=args.names, output_space=args.output_space,
        rgb_interpolation=args.rgb_interpolation, output_dir=args.output_dir,
        released_colmap_dir=args.released_colmap_dir, normalization_sidecar=args.normalization_sidecar,
        write_normalization_sidecar=args.write_normalization_sidecar,
        max_normalized_camera_radius=args.max_normalized_camera_radius,
    )


def read_semantic_expectations(path) -> tuple:
    """-> (cable-expected stems, {stem: minimum structural fraction}).

    Accepts a plain JSON list of view names, or a record with the keys used below.
    """
    if path is None:
        return (), {}
    payload = json.loads(Path(path).read_text())
    if isinstance(payload, dict):
        return tuple(payload["cable_expected_stems"]), dict(payload.get("min_structural_fraction_by_stem") or {})
    return tuple(payload), {}


def guarded_render(render_pinhole_fn, counters: dict):
    """Wrap the renderer so no non-finite RGB and no out-of-range class id can ever be serialized."""

    def render(camera, transform):
        rgb, class_ids = render_pinhole_fn(camera, transform)
        if not np.isfinite(rgb).all():
            raise PackageValidationError(
                f"view {camera.image_name!r}: the float render carries {int((~np.isfinite(rgb)).sum())} "
                "non-finite value(s); refusing to serialize it")
        illegal = sorted(set(np.unique(class_ids).tolist()) - set(OFFICIAL_CLASS_IDS))
        if illegal:
            raise PackageValidationError(f"view {camera.image_name!r}: class id(s) {illegal} outside "
                                         f"the official ontology {list(OFFICIAL_CLASS_IDS)}")
        counters["views_rendered"] += 1
        counters["finite_rgb_views"] += 1
        counters["min_rgb"] = min(counters["min_rgb"], float(rgb.min()))
        counters["max_rgb"] = max(counters["max_rgb"], float(rgb.max()))
        return rgb, class_ids

    return render


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()

    interface_audit = audit_interface([o for action in parser._actions for o in action.option_strings])
    if interface_audit["status"] != "PASS":
        print(f"BLOCKER: the render interface accepts ground truth: {interface_audit['offending_options']}",
              file=sys.stderr)
        return 2

    import torch

    from icshm.export.checkpoint_renderer import CheckpointRenderError, load_for_rendering, render_pinhole

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("BLOCKER: --device cuda needs a CUDA machine with gsplat installed; pass --device cpu only "
              "for interface checks (rendering will then fail in gsplat).", file=sys.stderr)
        return 2

    render_stage = load_render_stage()
    checkpoint_sha256 = sha256_file(args.checkpoint)
    counters = {"views_rendered": 0, "finite_rgb_views": 0, "min_rgb": float("inf"), "max_rgb": float("-inf")}
    try:
        # The audit window covers EVERYTHING the render path touches: the cameras, the configs, the
        # checkpoint and the rasterization -- not only the loop over views.
        with record_reads() as observed:
            views, _ = read_test_views(args.test_views)
            if args.names:
                wanted = list(dict.fromkeys(args.names))
                views = [v for name in wanted for v in views if v.name == name]
            loaded = load_for_rendering(args.checkpoint, args.train_config, args.arm_config, args.device,
                                        expected_sha256=args.expected_checkpoint_sha256)
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            render_seconds_start = time.perf_counter()
            with torch.inference_mode():
                render_status = render_stage.run(
                    _render_arguments(args),
                    guarded_render(lambda camera, transform: render_pinhole(loaded, camera, transform), counters),
                    loaded.record,
                )
            render_seconds = time.perf_counter() - render_seconds_start
    except (ExternalViewError, CheckpointRenderError, PackageValidationError) as exc:
        print(f"BLOCKER: {exc}", file=sys.stderr)
        return 2

    leakage = classify_reads(observed["read"], default_forbidden_patterns(REPO_ROOT))
    leakage["interface"] = interface_audit
    leakage["writes"] = classify_writes(observed["written"], args.output_dir)
    if leakage["writes"]["status"] != "PASS":
        leakage["status"] = "FAIL"
    (Path(args.output_dir) / "leakage_audit.json").write_text(json.dumps(leakage, indent=2, sort_keys=True) + "\n")

    cable_expected, structural_floors = read_semantic_expectations(args.cable_expected_views)
    validation = validate_package(
        args.output_dir, expected=expectations_from_views(views),
        min_structural_fraction=args.min_structural_fraction,
        min_structural_fraction_by_stem=structural_floors,
        require_class_ids=tuple(args.require_class_ids or ()),
        cable_expected_stems=cable_expected, min_rgb_dynamic_range=args.min_rgb_dynamic_range,
    )
    (Path(args.output_dir) / "package_validation.json").write_text(json.dumps(validation, indent=2, sort_keys=True) + "\n")

    peak_vram = int(torch.cuda.max_memory_allocated()) if args.device.startswith("cuda") else None
    record = {
        "kind": "ICSHM2026_FINAL_SUBMISSION_RENDER",
        "protocol_id": "ICSHM2026-P2-S1-EPL-001",
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "checkpoint_sha256": checkpoint_sha256,
        "checkpoint": loaded.record,
        "inputs": {
            "test_views": str(args.test_views),
            "train_config": str(args.train_config),
            "arm_config": str(args.arm_config),
            "released_colmap_dir": str(args.released_colmap_dir),
            "normalization_sidecar": None if args.normalization_sidecar is None else str(args.normalization_sidecar),
        },
        "output_policy": {
            "output_space": args.output_space,
            "rgb_interpolation": args.rgb_interpolation if args.output_space == "distorted" else "not_applicable",
            "semantic_interpolation": "nearest",
            "class_ids": {name: cid for cid, name in OFFICIAL_CLASS_NAMES.items()},
        },
        "resources": {
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else None,
            "num_gaussians": loaded.record.get("num_gaussians"),
            "num_views": len(views),
            "peak_vram_allocated_bytes": peak_vram,
            # ru_maxrss is kilobytes on Linux and bytes on macOS.
            "peak_host_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
                1024 if sys.platform.startswith("linux") else 1),
            "render_seconds_total": render_seconds,
            "render_seconds_per_view": render_seconds / max(len(views), 1),
            "wall_seconds_total": time.perf_counter() - started,
        },
        "render_guard": counters,
        "render_stage_status": render_status,
        "package_validation_status": validation["status"],
        "leakage_audit_status": leakage["status"],
    }
    (Path(args.output_dir) / "final_submission_record.json").write_text(json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    manifest_path, entries, manifest_sha256 = write_manifest(args.output_dir)
    print(f"\npackage:            {args.output_dir}")
    print(f"views:              {len(views)}  ({args.output_space} space, RGB {record['output_policy']['rgb_interpolation']}, semantics nearest)")
    print(f"validation:         {validation['status']}")
    print(f"leakage audit:      {leakage['status']}")
    print(f"manifest:           {manifest_path.name}  {entries} entries  sha256 {manifest_sha256}")
    if validation["status"] != "PASS":
        print(f"PACKAGE VALIDATION FAILURES ({len(validation['failures'])}):", file=sys.stderr)
        for failure in validation["failures"]:
            print(f"  - {failure}", file=sys.stderr)
    if leakage["status"] != "PASS":
        print(f"LEAKAGE AUDIT FAILURES: forbidden reads {leakage['violations']}; "
              f"writes outside the output directory {leakage['writes']['writes_outside_output_dir']}",
              file=sys.stderr)
    return 0 if (render_status == 0 and validation["status"] == "PASS" and leakage["status"] == "PASS") else 1


if __name__ == "__main__":
    raise SystemExit(main())
