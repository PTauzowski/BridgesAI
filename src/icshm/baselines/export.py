"""Export the paper's training data, cameras and initial point cloud for external methods.

One export directory serves every baseline, so every method sees identical inputs:

    images/<fid>.png        undistorted pinhole RGB of every TRAINING frame (labeled + unlabeled)
    valid_masks/<fid>.png   255 where the undistortion remap is valid, 0 outside (loss mask)
    semantics/<fid>.png     class ids {0..4} of every LABELED training frame
    transforms.json         Nerfstudio dataset (OpenGL camera-to-world, normalized scene)
    points3D.ply            the shared initial point cloud (normalized scene, train-view colours)
    sparse/0/*.txt          COLMAP text model: PINHOLE camera, training poses, the same points
    eval_cameras.json       the held-out cameras to render, WITHOUT their images or labels
    export_record.json      split identity, normalization, counts, leakage statement

Leakage control mirrors the paper (docs/STAGE1_IMPLEMENTATION_SPEC.md section 5.2): no held-out
image or mask is written anywhere in the export, and point colours use training views only. The
point POSITIONS come from the released feature tracks, which include held-out views -- the same
shared geometric initialisation the paper discloses; `export_record.json` says so.

Cameras use the paper's undistorted pinhole space with the original K and the paper's scene
normalization (median camera centre, p90 radius over all released cameras), so a baseline's
renders land in the evaluator's own undistorted space and need no re-sampling.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from icshm.geometry.cameras import apply_scene_transform, normalize_scene, transform_points

TRAIN_SETS = ("train_labeled", "train_unlabeled")
EVAL_SETS = ("val_interpolation", "val_extrapolation")
OPENCV_TO_OPENGL = np.diag([1.0, -1.0, -1.0, 1.0])


class ExportError(ValueError):
    pass


@dataclass(frozen=True)
class ExportSummary:
    output_dir: Path
    train_frame_ids: tuple
    labeled_frame_ids: tuple
    eval_frame_ids: dict  # subset -> tuple of frame ids
    num_points: int


def camera_to_world_opengl(camera) -> np.ndarray:
    """Normalized-scene OpenCV world_to_camera -> Nerfstudio/OpenGL camera_to_world (4x4)."""
    w2c = camera.world_to_camera.numpy().astype(np.float64)
    return np.linalg.inv(w2c) @ OPENCV_TO_OPENGL


def rotmat_to_qvec(R: np.ndarray) -> np.ndarray:
    """3x3 rotation -> COLMAP quaternion (qw, qx, qy, qz) with qw >= 0."""
    m = np.asarray(R, dtype=np.float64)
    trace = np.trace(m)
    if trace > 0:
        s = 2.0 * np.sqrt(trace + 1.0)
        q = np.array([0.25 * s, (m[2, 1] - m[1, 2]) / s, (m[0, 2] - m[2, 0]) / s, (m[1, 0] - m[0, 1]) / s])
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        q = np.array([(m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s])
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * np.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        q = np.array([(m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s])
    else:
        s = 2.0 * np.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        q = np.array([(m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s])
    q /= np.linalg.norm(q)
    return -q if q[0] < 0 else q


def _intrinsics(camera) -> dict:
    K = camera.K.numpy()
    return {"fl_x": float(K[0, 0]), "fl_y": float(K[1, 1]), "cx": float(K[0, 2]), "cy": float(K[1, 2]),
            "w": int(camera.width), "h": int(camera.height)}


def _frame_record(camera, file_path=None, extra=None) -> dict:
    record = {**_intrinsics(camera), "camera_model": "OPENCV", "k1": 0.0, "k2": 0.0, "p1": 0.0, "p2": 0.0,
              "transform_matrix": camera_to_world_opengl(camera).tolist(), "frame_id": camera.frame_id}
    if file_path is not None:
        record["file_path"] = file_path
    record.update(extra or {})
    return record


def _to_uint8(rgb: torch.Tensor) -> np.ndarray:
    return (rgb.clamp(0, 1).permute(1, 2, 0).numpy() * 255.0 + 0.5).astype(np.uint8)


def _fmt(values) -> str:
    """Full-precision decimal text for a sequence of numbers (repr of a Python float round-trips exactly)."""
    return " ".join(repr(float(v)) for v in values)


def write_ply(path: Path, points: np.ndarray, colors_u8: np.ndarray) -> None:
    header = ("ply\nformat ascii 1.0\n"
              f"element vertex {len(points)}\n"
              "property float x\nproperty float y\nproperty float z\n"
              "property uchar red\nproperty uchar green\nproperty uchar blue\nend_header\n")
    rows = [f"{p[0]:.7g} {p[1]:.7g} {p[2]:.7g} {c[0]} {c[1]} {c[2]}" for p, c in zip(points, colors_u8)]
    Path(path).write_text(header + "\n".join(rows) + ("\n" if rows else ""))


def write_colmap_text(sparse_dir: Path, train_cameras: list, points: np.ndarray, colors_u8: np.ndarray) -> None:
    """PINHOLE cameras (one per distinct K/size), training poses, points with empty tracks."""
    sparse_dir.mkdir(parents=True, exist_ok=True)
    camera_ids, camera_lines = {}, []
    image_lines = []
    for image_id, camera in enumerate(train_cameras, start=1):
        intr = _intrinsics(camera)
        key = (intr["w"], intr["h"], intr["fl_x"], intr["fl_y"], intr["cx"], intr["cy"])
        if key not in camera_ids:
            camera_ids[key] = len(camera_ids) + 1
            camera_lines.append(f"{camera_ids[key]} PINHOLE {key[0]} {key[1]} " + _fmt(key[2:]))
        w2c = camera.world_to_camera.numpy()
        q, t = rotmat_to_qvec(w2c[:3, :3]), w2c[:3, 3]
        image_lines.append(f"{image_id} {_fmt(q)} {_fmt(t)} {camera_ids[key]} {camera.frame_id}.png")
        image_lines.append("")  # no 2D observations (an empty POINTS2D line, as COLMAP writes it)
    (sparse_dir / "cameras.txt").write_text("# CAMERA_ID, MODEL, WIDTH, HEIGHT, PARAMS[]\n"
                                            + "\n".join(camera_lines) + "\n")
    (sparse_dir / "images.txt").write_text("# IMAGE_ID, QW, QX, QY, QZ, TX, TY, TZ, CAMERA_ID, NAME\n"
                                           "# POINTS2D[] as (X, Y, POINT3D_ID)\n" + "\n".join(image_lines) + "\n")
    point_lines = [f"{i} {_fmt(p)} {c[0]} {c[1]} {c[2]} 0.0"
                   for i, (p, c) in enumerate(zip(points.tolist(), colors_u8.tolist()), start=1)]
    header = "# POINT3D_ID, X, Y, Z, R, G, B, ERROR, TRACK[] as (IMAGE_ID, POINT2D_IDX)\n"
    (sparse_dir / "points3D.txt").write_text(header + "\n".join(point_lines) + ("\n" if point_lines else ""))


def export_baseline_inputs(dataset, split, output_dir: Path, points_world: torch.Tensor, colors: torch.Tensor,
                           cloud_record: dict = None) -> ExportSummary:
    """dataset: icshm SceneDataset; split: SplitDefinition; points_world [M,3] RAW world coordinates
    (e.g. triangulate_tracks(...).points); colors [M,3] in [0,1] from training views only."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise ExportError(f"output directory is not empty: {output_dir}")
    if points_world.shape[0] != colors.shape[0]:
        raise ExportError("points and colors differ in length")

    transform = normalize_scene(dataset.cameras.cameras)
    cameras = {fid: apply_scene_transform(cam, transform) for fid, cam in dataset.cameras.cameras.items()}

    train_ids = tuple(sorted(int(f) for s in TRAIN_SETS for f in getattr(split, s)))
    labeled_ids = tuple(sorted(int(f) for f in split.train_labeled))
    eval_ids = {s: tuple(sorted(int(f) for f in getattr(split, s))) for s in EVAL_SETS}
    held_out = {f for ids in eval_ids.values() for f in ids} | {int(f) for f in split.excluded_buffer}
    if held_out & set(train_ids):
        raise ExportError(f"frames both trained on and held out: {sorted(held_out & set(train_ids))}")

    for sub in ("images", "valid_masks", "semantics"):
        (output_dir / sub).mkdir(parents=True, exist_ok=True)

    frames = []
    for fid in train_ids:
        sample = dataset.get(fid)
        Image.fromarray(_to_uint8(sample.rgb), mode="RGB").save(output_dir / "images" / f"{fid}.png")
        Image.fromarray((sample.valid.numpy() * 255).astype(np.uint8), mode="L").save(
            output_dir / "valid_masks" / f"{fid}.png")
        extra = {"mask_path": f"valid_masks/{fid}.png", "labeled": sample.semantic is not None}
        if sample.semantic is not None:
            Image.fromarray(sample.semantic.numpy().astype(np.uint8), mode="L").save(
                output_dir / "semantics" / f"{fid}.png")
            extra["semantic_path"] = f"semantics/{fid}.png"
        frames.append(_frame_record(cameras[fid], file_path=f"images/{fid}.png", extra=extra))

    points = transform_points(points_world.to(torch.float64), transform).numpy()
    colors_u8 = (colors.clamp(0, 1).numpy() * 255.0 + 0.5).astype(np.uint8)
    write_ply(output_dir / "points3D.ply", points, colors_u8)
    write_colmap_text(output_dir / "sparse" / "0", [cameras[f] for f in train_ids], points, colors_u8)

    train_names = [f"images/{fid}.png" for fid in train_ids]
    transforms = {
        "frames": frames,
        "ply_file_path": "points3D.ply",
        # Every training frame trains. Nerfstudio's own val/test monitoring reuses training frames,
        # so no held-out image is ever on disk; scoring happens only through the frozen evaluator.
        "train_filenames": train_names, "val_filenames": train_names, "test_filenames": train_names,
    }
    (output_dir / "transforms.json").write_text(json.dumps(transforms, indent=2) + "\n")

    eval_cameras = {"note": "held-out cameras to render; images and labels deliberately absent",
                    "subsets": {s: [_frame_record(cameras[f]) for f in ids] for s, ids in eval_ids.items()}}
    (output_dir / "eval_cameras.json").write_text(json.dumps(eval_cameras, indent=2) + "\n")

    record = {
        "kind": "ICSHM2026_BASELINE_EXPORT",
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "split_id": split.split_id,
        "split_sha256": split.sha256,
        "dataset_manifest_sha256": split.manifest_sha256,
        "image_space": "undistorted pinhole, original K (configs/dataset/icshm2026.yaml camera.undistort)",
        "scene_normalization": {"center": transform.center.tolist(), "scale": transform.scale,
                                "rule": "median camera centre, 1/p90 camera radius, over all released cameras"},
        "camera_convention": {"transforms.json": "camera_to_world, OpenGL (x right, y up, z back)",
                              "sparse/0": "COLMAP world_to_camera, OpenCV"},
        "counts": {"train_frames": len(train_ids), "labeled_train_frames": len(labeled_ids),
                   **{s: len(ids) for s, ids in eval_ids.items()}, "points": int(points.shape[0])},
        "initial_cloud": cloud_record or {},
        "leakage": ("no held-out image or mask is exported; point colours use training views only; point "
                    "positions come from released feature tracks that include held-out views (the paper's "
                    "disclosed shared geometric initialisation)"),
    }
    (output_dir / "export_record.json").write_text(json.dumps(record, indent=2, sort_keys=True) + "\n")
    return ExportSummary(output_dir=output_dir, train_frame_ids=train_ids, labeled_frame_ids=labeled_ids,
                         eval_frame_ids=eval_ids, num_points=int(points.shape[0]))
