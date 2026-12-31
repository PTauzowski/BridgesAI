"""Organizer-style test viewpoints: parsing, scene normalization and output-space composition.

The blind test set arrives as camera poses that are NOT among the 400 released frames, so the
exporter cannot look them up by frame id. Two input formats are accepted; anything else is
refused.

1. COLMAP text (a directory holding `cameras.txt` + `images.txt`), the format the dataset was
   released in. Pose = `CAMERA_FROM_WORLD` (qw, qx, qy, qz, tx, ty, tz) in the SAME world
   frame as the released reconstruction. The POINTS2D line after each pose line may be
   present, empty, or missing entirely: a pose line has exactly 10 tokens and a POINTS2D line
   has a multiple of 3, so the two can never be confused. Any other line is an error.

2. JSON, `"format": "icshm2026-test-views-v1"`, for hand-written or generated paths
   (e.g. a fly-through). The pose convention and world frame must be STATED:
       {"format": "icshm2026-test-views-v1",
        "pose_convention": "colmap_camera_from_world",
        "world_frame": "released_colmap_world",
        "views": [{"name": "t001.png", "model": "SIMPLE_RADIAL", "width": 1320, "height": 989,
                   "params": [f, cx, cy, k1], "qvec": [qw, qx, qy, qz], "tvec": [tx, ty, tz]}]}
   Any other convention or frame value is refused rather than guessed.

Scene normalization is the one training used -- median camera centre and p90 radius over the
400 RELEASED cameras (`geometry.cameras.normalize_scene`) -- never recomputed from the test
cameras. It can be computed from the released COLMAP directory or read from a sidecar JSON,
so a test render does not need the dataset images.
"""

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path, PurePosixPath

import numpy as np
import torch

from icshm.export.distortion import (
    DEFAULT_RGB_INTERPOLATION, build_redistortion_grid, overshoot_stats, redistort_labels, redistort_rgb,
)
from icshm.geometry.cameras import (
    Camera, CameraParseError, SceneTransform, _build_K, _parse_cameras_txt, camera_center, colmap_w2c,
    normalize_scene, read_colmap_text,
)

JSON_FORMAT = "icshm2026-test-views-v1"
POSE_CONVENTION = "colmap_camera_from_world"
WORLD_FRAME = "released_colmap_world"
OUTPUT_SPACES = ("undistorted", "distorted")
SIDECAR_FORMAT = "icshm2026-scene-normalization-v1"
SUPPORTED_MODELS = ("SIMPLE_RADIAL", "PINHOLE")
PARAM_COUNT = {"SIMPLE_RADIAL": 4, "PINHOLE": 4}


class ExternalViewError(ValueError):
    """Unsupported model, ambiguous convention, malformed file, implausible frame."""


@dataclass(frozen=True)
class ExternalView:
    name: str
    output_stem: str
    camera: Camera  # raw COLMAP world; `frame_id` is the input's image id (or 1-based index)
    params: tuple
    qvec: tuple
    tvec: tuple


def sha256_file(path: Path) -> str:
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _output_stem(name: str) -> str:
    path = PurePosixPath(name)
    if path.is_absolute() or ".." in path.parts or "\\" in name or not path.stem:
        raise ExternalViewError(f"refusing unsafe or empty image name {name!r}")
    return path.stem


def _make_view(index: int, name: str, model: str, width: int, height: int, params, qvec, tvec) -> ExternalView:
    if model not in SUPPORTED_MODELS:
        raise ExternalViewError(f"view {name!r}: unsupported camera model {model!r}; supported {SUPPORTED_MODELS}")
    params = tuple(float(p) for p in params)
    if len(params) != PARAM_COUNT[model]:
        raise ExternalViewError(f"view {name!r}: {model} needs {PARAM_COUNT[model]} params, got {len(params)}")
    if not (int(width) > 0 and int(height) > 0):
        raise ExternalViewError(f"view {name!r}: non-positive image size {width}x{height}")
    if len(qvec) != 4 or len(tvec) != 3 or not all(math.isfinite(float(v)) for v in (*qvec, *tvec, *params)):
        raise ExternalViewError(f"view {name!r}: qvec must have 4 and tvec 3 finite values")
    qvec, tvec = tuple(float(v) for v in qvec), tuple(float(v) for v in tvec)
    try:
        K_raw, distortion = _build_K(model, params)
        w2c = colmap_w2c(qvec, tvec)
    except CameraParseError as exc:
        raise ExternalViewError(f"view {name!r}: {exc}") from exc
    camera = Camera(frame_id=index, image_name=name, camera_id=-1, width=int(width), height=int(height),
                    model=model, K_raw=K_raw, distortion=distortion, world_to_camera_raw=w2c)
    return ExternalView(name=name, output_stem=_output_stem(name), camera=camera, params=params, qvec=qvec, tvec=tvec)


def parse_images_txt_tolerant(path: Path) -> list:
    """COLMAP images.txt with the POINTS2D line present, empty, or absent."""
    records, expecting_points = [], False
    for number, raw in enumerate(Path(path).read_text().splitlines(), start=1):
        line = raw.strip()
        if line.startswith("#"):
            continue
        if not line:
            expecting_points = False  # an empty POINTS2D line
            continue
        tokens = line.split()
        if len(tokens) == 10:
            try:
                image_id = int(tokens[0])
                qvec = tuple(float(v) for v in tokens[1:5])
                tvec = tuple(float(v) for v in tokens[5:8])
                camera_id = int(tokens[8])
            except ValueError as exc:
                raise ExternalViewError(f"{path}:{number}: malformed pose line") from exc
            records.append({"image_id": image_id, "qvec": qvec, "tvec": tvec, "camera_id": camera_id,
                            "name": tokens[9]})
            expecting_points = True
        elif len(tokens) % 3 == 0 and expecting_points:
            expecting_points = False
        else:
            raise ExternalViewError(f"{path}:{number}: line with {len(tokens)} tokens is neither a 10-token pose "
                                "line nor a POINTS2D line following one (image names with spaces are refused)")
    return records


def read_test_views(source: Path) -> tuple:
    """-> (views, source_record). Refuses duplicates, unknown cameras and unsupported models."""
    source = Path(source)
    if source.is_dir():
        cameras_txt, images_txt = source / "cameras.txt", source / "images.txt"
        for required in (cameras_txt, images_txt):
            if not required.is_file():
                raise ExternalViewError(f"COLMAP test-view directory lacks {required.name}: {source}")
        intrinsics = _parse_cameras_txt(cameras_txt)
        views = []
        for record in parse_images_txt_tolerant(images_txt):
            if record["camera_id"] not in intrinsics:
                raise ExternalViewError(f"image {record['name']!r} references undefined camera_id {record['camera_id']}")
            intr = intrinsics[record["camera_id"]]
            views.append(_make_view(record["image_id"], record["name"], intr["model"], intr["width"],
                                    intr["height"], intr["params"], record["qvec"], record["tvec"]))
        source_record = {"format": "colmap_text", "pose_convention": POSE_CONVENTION, "world_frame": WORLD_FRAME,
                         "cameras_txt_sha256": sha256_file(cameras_txt), "images_txt_sha256": sha256_file(images_txt)}
    elif source.suffix.lower() == ".json":
        payload = json.loads(source.read_text())
        if payload.get("format") != JSON_FORMAT:
            raise ExternalViewError(f"{source}: format must be {JSON_FORMAT!r}, got {payload.get('format')!r}")
        if payload.get("pose_convention") != POSE_CONVENTION:
            raise ExternalViewError(f"{source}: pose_convention must be stated as {POSE_CONVENTION!r} "
                                f"(got {payload.get('pose_convention')!r}); other conventions are not guessed")
        if payload.get("world_frame") != WORLD_FRAME:
            raise ExternalViewError(f"{source}: world_frame must be stated as {WORLD_FRAME!r} "
                                f"(got {payload.get('world_frame')!r})")
        views = [_make_view(index, v["name"], v["model"], v["width"], v["height"], v["params"], v["qvec"], v["tvec"])
                 for index, v in enumerate(payload.get("views") or [], start=1)]
        source_record = {"format": JSON_FORMAT, "pose_convention": POSE_CONVENTION, "world_frame": WORLD_FRAME,
                         "json_sha256": sha256_file(source)}
    else:
        raise ExternalViewError(f"{source}: expected a COLMAP text directory or a {JSON_FORMAT} .json file")

    if not views:
        raise ExternalViewError(f"{source}: no test views")
    for key in ("name", "output_stem"):
        seen = [getattr(v, key) for v in views]
        duplicates = sorted({x for x in seen if seen.count(x) > 1})
        if duplicates:
            raise ExternalViewError(f"duplicate {key}(s) in {source}: {duplicates}")
    return views, source_record


# --- scene normalization -----------------------------------------------------------------------

def released_normalization(released_colmap_dir: Path) -> tuple:
    cameras = read_colmap_text(released_colmap_dir)
    transform = normalize_scene(cameras.cameras)
    record = {
        "format": SIDECAR_FORMAT,
        "rule": "median camera centre, scale = 1 / p90 camera-centre radius, over ALL released cameras",
        "center": [float(v) for v in transform.center.tolist()],
        "scale": float(transform.scale),
        "num_released_cameras": len(cameras.cameras),
        "released_images_txt_sha256": sha256_file(Path(released_colmap_dir) / "images.txt"),
        "released_cameras_txt_sha256": sha256_file(Path(released_colmap_dir) / "cameras.txt"),
    }
    return transform, cameras, record


def read_normalization_sidecar(path: Path) -> tuple:
    record = json.loads(Path(path).read_text())
    if record.get("format") != SIDECAR_FORMAT:
        raise ExternalViewError(f"{path}: not a {SIDECAR_FORMAT} sidecar")
    transform = SceneTransform(center=torch.tensor(record["center"], dtype=torch.float64), scale=float(record["scale"]))
    return transform, record


def normalizations_agree(a: dict, b: dict, tolerance: float = 1e-9) -> bool:
    return (a["released_images_txt_sha256"] == b["released_images_txt_sha256"]
            and abs(a["scale"] - b["scale"]) <= tolerance * max(1.0, abs(a["scale"]))
            and max(abs(x - y) for x, y in zip(a["center"], b["center"])) <= tolerance)


def frame_sanity(views: list, transform: SceneTransform, released=None, max_normalized_radius: float = 3.0) -> dict:
    """Gross frame check plus per-view diagnostics.

    A pose expressed in a different world frame or scale lands far outside the released camera
    cloud (p90 radius 1 after normalization; the released maximum is about 1.7), and such views
    fail loudly. What this CANNOT detect: a camera-to-world matrix passed as CAMERA_FROM_WORLD.
    Measured on the released cameras, inverted poses stay inside the cloud (normalized radius
    0.12-1.71) and neither their visible fraction of triangulated scene points nor their distance
    to the nearest released camera separates them from real poses. Protection against that
    mistake is the input contract (COLMAP text defines CAMERA_FROM_WORLD; JSON must state it),
    not this check. The nearest released camera and, for a reused image name, the pose
    difference are recorded so a reviewer can see what was rendered."""
    report = {}
    released_centers = None
    if released is not None:
        released_centers = {fid: camera_center(cam) for fid, cam in released.cameras.items()}
    offending = []
    for view in views:
        center = camera_center(view.camera)
        radius = float(transform.scale * (center - transform.center).norm())
        entry = {"camera_center_world": [float(v) for v in center.tolist()], "normalized_radius": radius}
        if released_centers:
            distances = {fid: float(transform.scale * (center - c).norm()) for fid, c in released_centers.items()}
            nearest = min(distances, key=distances.get)
            entry["nearest_released_frame"] = {"frame_id": int(nearest), "image_name": released.cameras[nearest].image_name,
                                               "normalized_distance": distances[nearest]}
            same_name = [fid for fid, cam in released.cameras.items() if cam.image_name == view.name]
            if same_name:
                delta = (released.cameras[same_name[0]].world_to_camera_raw - view.camera.world_to_camera_raw).abs().max()
                entry["released_frame_with_same_name"] = {"frame_id": int(same_name[0]),
                                                          "max_abs_pose_matrix_difference": float(delta)}
        if radius > max_normalized_radius:
            offending.append((view.name, radius))
        report[view.name] = entry
    if offending:
        raise ExternalViewError(
            f"{len(offending)} view(s) lie beyond normalized radius {max_normalized_radius} of the released camera "
            f"cloud, e.g. {offending[:3]}. This usually means a different world frame or an inverted pose "
            "(camera-to-world passed as CAMERA_FROM_WORLD). Refusing to render; override the threshold only "
            "after confirming the frame.")
    return report


# --- output-space composition ------------------------------------------------------------------

def quantize_rgb(rgb_hw3: np.ndarray) -> np.ndarray:
    """The existing exporter's rule (`render_submission.py`): clamp to [0, 1], x255, truncate."""
    return (np.clip(rgb_hw3, 0.0, 1.0) * 255).astype(np.uint8)


def compose_output(rgb_pinhole_hw3: np.ndarray, class_ids_pinhole_hw: np.ndarray, view: ExternalView,
                   output_space: str, rgb_interpolation: str = DEFAULT_RGB_INTERPOLATION) -> tuple:
    """Pinhole render -> (uint8 RGB, uint8 class ids, record) in the requested output space.
    Resampling happens on the float render; quantization happens exactly once, at the end.
    `rgb_interpolation` applies to RGB re-distortion only; class ids are always nearest neighbour."""
    if output_space not in OUTPUT_SPACES:
        raise ExternalViewError(f"output space must be one of {OUTPUT_SPACES}, got {output_space!r}")
    camera = view.camera
    expected = (camera.height, camera.width)
    if rgb_pinhole_hw3.shape[:2] != expected or class_ids_pinhole_hw.shape != expected:
        raise ExternalViewError(f"view {view.name!r}: render shape {rgb_pinhole_hw3.shape[:2]} != camera {expected}")
    record = {"output_space": output_space, "render_space": "undistorted_pinhole_original_K"}
    if output_space == "undistorted":
        rgb, class_ids = rgb_pinhole_hw3, class_ids_pinhole_hw
        record["redistortion"] = {"applied": False}
    else:
        grid = build_redistortion_grid(camera.model, view.params, camera.width, camera.height)
        rgb = redistort_rgb(rgb_pinhole_hw3.astype(np.float32), grid, interpolation=rgb_interpolation)
        class_ids = redistort_labels(class_ids_pinhole_hw, grid)
        record["redistortion"] = {"applied": not grid.identity, **grid.describe(),
                                  "rgb_interpolation": rgb_interpolation, **overshoot_stats(rgb)}
    return quantize_rgb(rgb), class_ids.astype(np.uint8), record
