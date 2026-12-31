#!/usr/bin/env python
r"""The two-model system: images from the RGB model, label maps from the joint model (Section 3.9).

    python scripts/export_two_model_system.py \
        --rgb-checkpoint <RGB model, step_30000.pt> --expected-rgb-checkpoint-sha256 <sha256> \
        --semantic-checkpoint <joint model, step_30000.pt> --expected-semantic-checkpoint-sha256 <sha256> \
        --coordinate-identity <file of scripts/make_identity_record.py> \
        --test-views <cameras> --output-dir <empty dir> --normalization-sidecar scene_normalization.json --device cuda

Both models live in the same normalised scene frame, so one camera renders both: the image comes only from the RGB model
and the label map only from the joint model, for every camera and pixel. Nothing is blended or post-processed. The
coordinate-identity record states that the two checkpoints were trained on the same data, split and scene
normalisation; the script refuses checkpoints that the record does not name.
Package layout, image spaces and checks are those of scripts/export_joint_model.py, whose code is used.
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

from icshm.export.distortion import DEFAULT_RGB_INTERPOLATION, RGB_INTERPOLATIONS  # noqa: E402
from icshm.export.leakage import (  # noqa: E402
    audit_interface, classify_reads, classify_writes, default_forbidden_patterns, record_reads,
)
from icshm.export.submission_package import (  # noqa: E402
    OFFICIAL_CLASS_NAMES, PackageValidationError, expectations_from_views, validate_package, write_manifest,
)
from icshm.export.test_views import OUTPUT_SPACES, ExternalViewError, read_test_views  # noqa: E402

DEFAULT_TRAIN_CONFIG = REPO_ROOT / "configs/train/project_rgb_pr4g_seed29.yaml"
DEFAULT_SEMANTIC_ARM_CONFIG = REPO_ROOT / "configs/train/project_semantic_pr5a2_c0_coupled_seed29.yaml"


def frozen_entrypoint():
    """scripts/export_joint_model.py, imported so that both commands share one export path."""
    spec = importlib.util.spec_from_file_location("_run_final_submission", REPO_ROOT / "scripts/export_joint_model.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def extra_forbidden_patterns(repo_root) -> tuple:
    """Besides the frozen list: evaluation results, audit reports and every reference package."""
    root = Path(repo_root).resolve().as_posix()
    return (
        r"(^|/)evaluation(/|$)",                           # evaluation results
        r"(^|/)package_metric[^/]*\.json$",
        rf"^{root}/docs(/|$)",
    )


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    roles = parser.add_argument_group("the two supports (both required, both digests required)")
    roles.add_argument("--rgb-checkpoint", type=Path, required=True,
                       help="the RGB-only radiance support; every RGB PNG comes from it and only from it")
    roles.add_argument("--expected-rgb-checkpoint-sha256", required=True)
    roles.add_argument("--semantic-checkpoint", type=Path, required=True,
                       help="the semantic support; every semantic PNG comes from it and only from it")
    roles.add_argument("--expected-semantic-checkpoint-sha256", required=True)
    roles.add_argument("--semantic-arm-config", type=Path, default=DEFAULT_SEMANTIC_ARM_CONFIG,
                       help="the semantic support's sealed arm config (the RGB support takes none)")
    roles.add_argument("--coordinate-identity", type=Path, required=True,
                       help="record that both models share one scene frame (scripts/make_identity_record.py)")
    parser.add_argument("--test-views", type=Path, required=True,
                        help="the provided test viewpoints: a COLMAP text directory (cameras.txt + "
                             "images.txt, CAMERA_FROM_WORLD in the released world frame) or an "
                             "icshm2026-test-views-v1 JSON file")
    parser.add_argument("--output-dir", type=Path, required=True, help="must not exist, or be empty")
    parser.add_argument("--train-config", type=Path, default=DEFAULT_TRAIN_CONFIG,
                        help="the training config BOTH supports recorded; its backend block is the render backend")
    parser.add_argument("--output-space", choices=OUTPUT_SPACES, default="distorted")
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
    parser.add_argument("--min-rgb-dynamic-range", type=int, default=16)
    parser.add_argument("--min-structural-fraction", type=float, default=0.0)
    parser.add_argument("--require-class-ids", type=int, nargs="*", default=None)
    parser.add_argument("--cable-expected-views", type=Path, default=None,
                        help="optional JSON list of the views in which the cable class must appear")
    parser.add_argument("--fatal-all-background-views", action="store_true",
                        help="rehearsal: any view whose semantic map is entirely background is fatal. Without "
                             "it such views are recorded, and only an ALL-background package is fatal, so a "
                             "blind camera that genuinely misses the bridge cannot abort the export")
    return parser


def main() -> int:
    parser = build_parser()
    args = parser.parse_args()
    started = time.perf_counter()
    started_utc = datetime.now(timezone.utc).isoformat()
    frozen = frozen_entrypoint()

    interface_audit = audit_interface([o for action in parser._actions for o in action.option_strings])
    if interface_audit["status"] != "PASS":
        print(f"BLOCKER: the render interface accepts ground truth: {interface_audit['offending_options']}",
              file=sys.stderr)
        return 2

    import torch

    from icshm.export.checkpoint_renderer import CheckpointRenderError
    from icshm.export.dual_support import dual_render_fn, load_dual_support

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        print("BLOCKER: --device cuda needs a CUDA machine with gsplat installed.", file=sys.stderr)
        return 2

    render_stage = frozen.load_render_stage()
    counters = {"views_rendered": 0, "finite_rgb_views": 0, "min_rgb": float("inf"), "max_rgb": float("-inf")}
    dual_counters = {}
    try:
        with record_reads() as observed:
            views, _ = read_test_views(args.test_views)
            if args.names:
                wanted = list(dict.fromkeys(args.names))
                views = [v for name in wanted for v in views if v.name == name]
            load_start = time.perf_counter()
            dual = load_dual_support(args.rgb_checkpoint, args.expected_rgb_checkpoint_sha256,
                                     args.semantic_checkpoint, args.expected_semantic_checkpoint_sha256,
                                     args.train_config, args.semantic_arm_config, args.coordinate_identity,
                                     args.device)
            load_seconds = time.perf_counter() - load_start
            if args.device.startswith("cuda"):
                torch.cuda.reset_peak_memory_stats()
            render_seconds_start = time.perf_counter()
            with torch.inference_mode():
                render_status = render_stage.run(
                    frozen._render_arguments(args),
                    frozen.guarded_render(dual_render_fn(dual, dual_counters,
                                                         fatal_all_background_views=args.fatal_all_background_views),
                                          counters),
                    dual.record,
                )
            render_seconds = time.perf_counter() - render_seconds_start
    except (ExternalViewError, CheckpointRenderError, PackageValidationError) as exc:
        print(f"BLOCKER: {exc}", file=sys.stderr)
        return 2

    all_background = dual_counters.get("all_background_semantic_views", [])
    if views and len(all_background) == len(views):
        print("BLOCKER: every semantic map in the package is all background -- the placeholder signature. "
              "Refusing to call this a submission.", file=sys.stderr)
        return 2

    leakage = classify_reads(observed["read"], default_forbidden_patterns(REPO_ROOT) + extra_forbidden_patterns(REPO_ROOT))
    leakage["interface"] = interface_audit
    leakage["writes"] = classify_writes(observed["written"], args.output_dir)
    if leakage["writes"]["status"] != "PASS":
        leakage["status"] = "FAIL"
    (Path(args.output_dir) / "leakage_audit.json").write_text(json.dumps(leakage, indent=2, sort_keys=True) + "\n")

    cable_expected, structural_floors = frozen.read_semantic_expectations(args.cable_expected_views)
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
        "mode": dual.record["mode"],
        "started_at_utc": started_utc,
        "finished_at_utc": datetime.now(timezone.utc).isoformat(),
        "exact_command": shlex.join([sys.executable, *sys.argv]),
        "rgb_checkpoint_sha256": dual.record["rgb_checkpoint_sha256"],
        "semantic_checkpoint_sha256": dual.record["semantic_checkpoint_sha256"],
        "checkpoint": dual.record,
        "inputs": {
            "test_views": str(args.test_views),
            "rgb_checkpoint": str(args.rgb_checkpoint),
            "semantic_checkpoint": str(args.semantic_checkpoint),
            "train_config": str(args.train_config),
            "semantic_arm_config": str(args.semantic_arm_config),
            "coordinate_identity": str(args.coordinate_identity),
            "released_colmap_dir": str(args.released_colmap_dir),
            "normalization_sidecar": None if args.normalization_sidecar is None else str(args.normalization_sidecar),
        },
        "output_policy": {
            "output_space": args.output_space,
            "rgb_interpolation": args.rgb_interpolation if args.output_space == "distorted" else "not_applicable",
            "semantic_interpolation": "nearest",
            "class_ids": {name: cid for cid, name in OFFICIAL_CLASS_NAMES.items()},
            "semantic_postprocessing": "none",
        },
        "resources": {
            "device": args.device,
            "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else None,
            "num_gaussians": dual.record["num_gaussians"],
            "models_resident": dual.record["models_resident"],
            "num_views": len(views),
            "load_seconds": load_seconds,
            "peak_vram_allocated_bytes": peak_vram,
            "peak_vram_reserved_bytes": int(torch.cuda.max_memory_reserved()) if args.device.startswith("cuda") else None,
            # ru_maxrss is kilobytes on Linux and bytes on macOS.
            "peak_host_rss_bytes": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss) * (
                1024 if sys.platform.startswith("linux") else 1),
            "render_seconds_total": render_seconds,
            "render_seconds_per_view": render_seconds / max(len(views), 1),
            "wall_seconds_total": time.perf_counter() - started,
        },
        "render_guard": {**counters, **dual_counters},
        "render_stage_status": render_status,
        "package_validation_status": validation["status"],
        "leakage_audit_status": leakage["status"],
    }
    (Path(args.output_dir) / "final_submission_record.json").write_text(
        json.dumps(record, indent=2, sort_keys=True, default=str) + "\n")
    manifest_path, entries, manifest_sha256 = write_manifest(args.output_dir)
    print(f"\npackage:            {args.output_dir}")
    print(f"supports:           RGB {dual.record['rgb_checkpoint_sha256'][:12]}  |  semantics "
          f"{dual.record['semantic_checkpoint_sha256'][:12]}  (fixed roles)")
    print(f"views:              {len(views)}  ({args.output_space} space, RGB {record['output_policy']['rgb_interpolation']}, "
          f"semantics nearest)")
    print(f"all-background:     {len(all_background)} view(s) {all_background[:5]}")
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
