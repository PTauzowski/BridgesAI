"""Gate-A dataset/geometry validation.

Implements the Gate-A subset of docs/STAGE1_IMPLEMENTATION_SPEC.md section 4.1
that docs/STAGE1_REVISION2_MIGRATION_PLAN.md requires before First Render:
file inventory, image decode, label schema, polygon bounds, intrinsics,
quaternion/rotation, and undistortion valid-fraction, plus the 5 deterministic
overlays PR1's completion criterion asks for. Gate E diagnostics (pose
continuity, track-triangulation quality, sparse-cloud figures, ...) are
deferred — they only help once a model exists to diagnose.
"""

import json
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw

from icshm.data.labelme import read_annotation, rasterize
from icshm.data.manifest import build_manifest
from icshm.geometry.cameras import read_colmap_text
from icshm.geometry.projection import build_pinhole_remap

_OVERLAY_COLORS = {
    "deck": (0, 114, 178),
    "tower": (0, 158, 115),
    "foundation": (204, 121, 167),
    "stay_cable": (230, 159, 0),
}


@dataclass
class ValidationReport:
    counts: dict
    frame_statuses: dict  # str(frame_id) -> {"status", "issues"}
    camera_checks: dict  # str(frame_id) -> {"ortho_error", "det", "fx", "fy", "cx", "cy"}
    undistortion_valid_fraction: dict  # str(frame_id) -> float
    overlays: list  # relative paths under output_dir
    usable_frame_ids: list


def _draw_overlay(image_path: Path, annotation, out_path: Path) -> None:
    with Image.open(image_path) as img:
        canvas = img.convert("RGB").copy()
    draw = ImageDraw.Draw(canvas)
    for shape in annotation.shapes:
        draw.polygon(list(shape.points), outline=_OVERLAY_COLORS.get(shape.label, (255, 0, 0)), width=2)
    canvas.save(out_path)


def validate_scene(cfg, output_dir: Path) -> ValidationReport:
    output_dir = Path(output_dir)
    overlays_dir = output_dir / "overlays"
    overlays_dir.mkdir(parents=True, exist_ok=True)

    root = Path(cfg.root)
    manifest = build_manifest(root, cfg.images_dir, cfg.annotations_dir, cfg.unlabeled_images_dir, cfg.colmap_dir)
    cameras = read_colmap_text(root / cfg.colmap_dir)

    counts = {
        "labeled_images": sum(1 for r in manifest.files if r.role == "labeled_image"),
        "annotations": sum(1 for r in manifest.files if r.role == "annotation"),
        "unlabeled_images": sum(1 for r in manifest.files if r.role == "unlabeled_image"),
        "cameras": len(cameras.cameras),
        "expected": asdict(cfg.expected),
        "manifest_issues": list(manifest.issues),
    }

    image_paths = {
        r.frame_id: root / r.relative_path
        for r in manifest.files
        if r.role in ("labeled_image", "unlabeled_image") and r.frame_id is not None
    }
    annotation_paths = {
        r.frame_id: root / r.relative_path for r in manifest.files if r.role == "annotation" and r.frame_id is not None
    }

    frame_statuses, camera_checks, undistortion_valid_fraction = {}, {}, {}

    for frame_id, camera in cameras.cameras.items():
        issues = []

        if camera.width != cfg.expected.width or camera.height != cfg.expected.height:
            issues.append(f"unexpected image size {camera.width}x{camera.height}")
        if camera.model != cfg.camera.expected_model:
            issues.append(f"unexpected camera model {camera.model}")

        fx, fy = camera.K_raw[0, 0].item(), camera.K_raw[1, 1].item()
        cx, cy = camera.K_raw[0, 2].item(), camera.K_raw[1, 2].item()
        if not (fx > 0 and fy > 0):
            issues.append("non-positive focal length")
        if not (0 <= cx <= camera.width and 0 <= cy <= camera.height):
            issues.append("principal point outside image bounds")

        R = camera.world_to_camera_raw[:3, :3]
        ortho_error = (R.T @ R - torch.eye(3, dtype=torch.float64)).abs().max().item()
        det = torch.det(R).item()
        if ortho_error > 1e-5 or abs(det - 1.0) > 1e-4:
            issues.append(f"rotation not orthonormal (ortho_error={ortho_error:.2e}, det={det:.4f})")
        camera_checks[str(frame_id)] = {"ortho_error": ortho_error, "det": det, "fx": fx, "fy": fy, "cx": cx, "cy": cy}

        image_path = image_paths.get(frame_id)
        if image_path is None:
            issues.append("no image file associated with this camera")
        else:
            try:
                with Image.open(image_path) as img:
                    width, height = img.size
                if (width, height) != (camera.width, camera.height):
                    issues.append(f"image size {width}x{height} != camera size {camera.width}x{camera.height}")
            except Exception as exc:  # noqa: BLE001 - report and continue, per spec section 6.8 failure mode
                issues.append(f"image decode failed: {exc}")

        remap = build_pinhole_remap(camera, (camera.height, camera.width))
        valid_fraction = remap.valid.float().mean().item()
        undistortion_valid_fraction[str(frame_id)] = valid_fraction
        if valid_fraction < 0.98:
            issues.append(f"undistortion valid fraction {valid_fraction:.4f} < 0.98")

        if frame_id in annotation_paths:
            try:
                annotation = read_annotation(annotation_paths[frame_id], cfg.classes, cfg.annotation_aliases)
                issues.extend(annotation.issues)
                if (annotation.width, annotation.height) != (camera.width, camera.height):
                    issues.append("annotation size does not match camera size")
                mask = rasterize(annotation, (camera.width, camera.height), cfg.overlap_priority_low_to_high, cfg.classes)
                if mask.clipped_vertices:
                    issues.append(f"{mask.clipped_vertices} polygon vertex(es) clipped at raster bounds")
                if mask.overlap_counts:
                    readable = {f"{a}-{b}": n for (a, b), n in mask.overlap_counts.items()}
                    issues.append(f"inter-class overlap pixels: {readable}")
            except Exception as exc:  # noqa: BLE001
                issues.append(f"annotation error: {exc}")

        unusable = image_path is None or not torch.isfinite(camera.world_to_camera_raw).all()
        status = "unusable" if unusable else ("warning" if issues else "valid")
        frame_statuses[str(frame_id)] = {"status": status, "issues": issues}

    labeled_ids = sorted(annotation_paths)
    overlays = []
    if labeled_ids:
        n = len(labeled_ids)
        chosen_positions = sorted(set(int(round(x)) for x in np.linspace(0, n - 1, num=min(5, n))))
        for pos in chosen_positions:
            frame_id = labeled_ids[pos]
            annotation = read_annotation(annotation_paths[frame_id], cfg.classes, cfg.annotation_aliases)
            out_path = overlays_dir / f"overlay_{frame_id}.png"
            _draw_overlay(image_paths[frame_id], annotation, out_path)
            overlays.append(str(out_path.relative_to(output_dir)))

    usable_frame_ids = sorted(int(fid) for fid, st in frame_statuses.items() if st["status"] != "unusable")

    return ValidationReport(
        counts=counts,
        frame_statuses=frame_statuses,
        camera_checks=camera_checks,
        undistortion_valid_fraction=undistortion_valid_fraction,
        overlays=overlays,
        usable_frame_ids=usable_frame_ids,
    )


def write_validation_report(report: ValidationReport, output_dir: Path) -> None:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    (output_dir / "validation.json").write_text(json.dumps(asdict(report), indent=2, sort_keys=True))

    status_counts = {"valid": 0, "warning": 0, "unusable": 0}
    for st in report.frame_statuses.values():
        status_counts[st["status"]] += 1

    lines = [
        "# Gate A Validation Report",
        "",
        f"- Labeled images: {report.counts['labeled_images']} (expected {report.counts['expected']['labeled_images']})",
        f"- Annotations: {report.counts['annotations']} (expected {report.counts['expected']['annotations']})",
        f"- Unlabeled images: {report.counts['unlabeled_images']} (expected {report.counts['expected']['unlabeled_images']})",
        f"- Cameras: {report.counts['cameras']} (expected {report.counts['expected']['cameras']})",
        f"- Manifest issues: {len(report.counts['manifest_issues'])}",
        "",
        f"- Frames valid: {status_counts['valid']}",
        f"- Frames with warnings: {status_counts['warning']}",
        f"- Frames unusable: {status_counts['unusable']}",
        f"- Usable frames for training/eval: {len(report.usable_frame_ids)}",
        "",
        f"- Overlays written: {len(report.overlays)}",
    ]
    (output_dir / "validation.md").write_text("\n".join(lines) + "\n")
