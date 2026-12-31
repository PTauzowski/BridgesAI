"""COLMAP text camera/pose parsing and convention conversion.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.5. Reads `cameras.txt`
and `images.txt` (the authoritative per-image `CAMERA_FROM_WORLD` pose source);
`frames.txt`/`rigs.txt` cross-checks live in geometry/validation.py, not here.
"""

from dataclasses import dataclass, replace
from pathlib import Path
from typing import Optional

import torch

SUPPORTED_MODELS = {"SIMPLE_RADIAL", "PINHOLE"}


class CameraParseError(ValueError):
    """Unsupported model, duplicate IDs, zero quaternion, nonfinite matrix, etc."""


@dataclass(frozen=True)
class Camera:
    frame_id: int
    image_name: str
    camera_id: int
    width: int
    height: int
    model: str
    K_raw: torch.Tensor  # [3, 3]
    distortion: tuple
    world_to_camera_raw: torch.Tensor  # [4, 4]
    K: Optional[torch.Tensor] = None
    world_to_camera: Optional[torch.Tensor] = None


@dataclass(frozen=True)
class CameraSet:
    cameras: dict  # frame_id (int) -> Camera, sorted by frame_id on construction
    intrinsics: dict  # camera_id (int) -> {"model", "width", "height", "params"}


@dataclass(frozen=True)
class SceneTransform:
    center: torch.Tensor  # [3], world-space median camera center
    scale: float  # 1 / (p90 camera-center radius)


def _quat_to_rotmat(qw: float, qx: float, qy: float, qz: float) -> torch.Tensor:
    norm = (qw * qw + qx * qx + qy * qy + qz * qz) ** 0.5
    if not (norm > 1e-12):
        raise CameraParseError("zero-norm or nonfinite quaternion")
    qw, qx, qy, qz = qw / norm, qx / norm, qy / norm, qz / norm
    return torch.tensor(
        [
            [1 - 2 * (qy * qy + qz * qz), 2 * (qx * qy - qz * qw), 2 * (qx * qz + qy * qw)],
            [2 * (qx * qy + qz * qw), 1 - 2 * (qx * qx + qz * qz), 2 * (qy * qz - qx * qw)],
            [2 * (qx * qz - qy * qw), 2 * (qy * qz + qx * qw), 1 - 2 * (qx * qx + qy * qy)],
        ],
        dtype=torch.float64,
    )


def colmap_w2c(qvec: tuple, tvec: tuple) -> torch.Tensor:
    """COLMAP `CAMERA_FROM_WORLD` (qvec=(qw,qx,qy,qz), tvec=(tx,ty,tz)) -> 4x4 matrix."""
    R = _quat_to_rotmat(*qvec)
    M = torch.eye(4, dtype=torch.float64)
    M[:3, :3] = R
    M[:3, 3] = torch.tensor(tvec, dtype=torch.float64)
    if not torch.isfinite(M).all():
        raise CameraParseError("nonfinite world-to-camera matrix")
    return M


def _build_K(model: str, params: tuple) -> tuple:
    if model == "SIMPLE_RADIAL":
        f, cx, cy, k1 = params
        K = torch.tensor([[f, 0.0, cx], [0.0, f, cy], [0.0, 0.0, 1.0]], dtype=torch.float64)
        distortion = (k1,)
    elif model == "PINHOLE":
        fx, fy, cx, cy = params
        K = torch.tensor([[fx, 0.0, cx], [0.0, fy, cy], [0.0, 0.0, 1.0]], dtype=torch.float64)
        distortion = ()
    else:
        raise CameraParseError(f"unsupported camera model {model!r}; expected one of {SUPPORTED_MODELS}")
    if not torch.isfinite(K).all() or K[0, 0] <= 0 or K[1, 1] <= 0:
        raise CameraParseError(f"nonfinite or non-positive focal length for model {model}")
    return K, distortion


def _parse_cameras_txt(path: Path) -> dict:
    if not path.exists():
        raise CameraParseError(f"missing {path}")
    intrinsics = {}
    for line in path.read_text().splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        parts = line.split()
        camera_id = int(parts[0])
        if camera_id in intrinsics:
            raise CameraParseError(f"duplicate camera_id {camera_id} in {path}")
        model = parts[1]
        width, height = int(parts[2]), int(parts[3])
        params = tuple(float(p) for p in parts[4:])
        intrinsics[camera_id] = {"model": model, "width": width, "height": height, "params": params}
    return intrinsics


def _parse_images_txt_poses(path: Path) -> dict:
    """Parse only the pose header lines of images.txt; skip POINTS2D lines untouched.

    (2D track observations are re-read by geometry.triangulation.read_tracks, which
    keeps this module's dependency surface limited to camera/pose parsing only,
    per spec section 6.5 vs 6.7.)
    """
    if not path.exists():
        raise CameraParseError(f"missing {path}")
    lines = [line for line in path.read_text().splitlines() if line.strip() and not line.startswith("#")]
    if len(lines) % 2 != 0:
        raise CameraParseError(f"{path}: odd number of data lines ({len(lines)}); expected pose+points2D pairs")
    records = {}
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        if len(parts) < 10:
            raise CameraParseError(f"{path}: malformed pose line {parts!r}")
        image_id = int(parts[0])
        if image_id in records:
            raise CameraParseError(f"duplicate IMAGE_ID {image_id} in {path}")
        qvec = tuple(float(v) for v in parts[1:5])
        tvec = tuple(float(v) for v in parts[5:8])
        camera_id = int(parts[8])
        name = parts[9]
        records[image_id] = {"qvec": qvec, "tvec": tvec, "camera_id": camera_id, "name": name}
    return records


def read_colmap_text(colmap_dir: Path) -> CameraSet:
    colmap_dir = Path(colmap_dir)
    intrinsics = _parse_cameras_txt(colmap_dir / "cameras.txt")
    image_records = _parse_images_txt_poses(colmap_dir / "images.txt")

    cameras = {}
    seen_names = set()
    for image_id, rec in sorted(image_records.items()):
        camera_id = rec["camera_id"]
        if camera_id not in intrinsics:
            raise CameraParseError(f"image {image_id} references undefined camera_id {camera_id}")
        if rec["name"] in seen_names:
            raise CameraParseError(f"duplicate image name {rec['name']!r}")
        seen_names.add(rec["name"])
        intr = intrinsics[camera_id]
        K_raw, distortion = _build_K(intr["model"], intr["params"])
        w2c_raw = colmap_w2c(rec["qvec"], rec["tvec"])
        cameras[image_id] = Camera(
            frame_id=image_id,
            image_name=rec["name"],
            camera_id=camera_id,
            width=intr["width"],
            height=intr["height"],
            model=intr["model"],
            K_raw=K_raw,
            distortion=distortion,
            world_to_camera_raw=w2c_raw,
        )
    return CameraSet(cameras=dict(sorted(cameras.items())), intrinsics=intrinsics)


def camera_center(camera: Camera, raw: bool = True) -> torch.Tensor:
    """World-space camera center C = -R^T t."""
    w2c = camera.world_to_camera_raw if raw or camera.world_to_camera is None else camera.world_to_camera
    R = w2c[:3, :3]
    t = w2c[:3, 3]
    return -(R.T @ t)


def normalize_scene(cameras: dict) -> SceneTransform:
    """Median-center + p90-radius similarity normalization (spec section 10.1: `normalization`)."""
    if not cameras:
        raise CameraParseError("cannot normalize an empty camera set")
    centers = torch.stack([camera_center(cam, raw=True) for cam in cameras.values()])
    center = centers.median(dim=0).values
    radius = torch.quantile((centers - center).norm(dim=1), 0.90)
    if not torch.isfinite(radius) or radius <= 0:
        raise CameraParseError("degenerate (zero/nonfinite) scene radius during normalization")
    return SceneTransform(center=center, scale=1.0 / radius.item())


def apply_scene_transform(camera: Camera, transform: SceneTransform) -> Camera:
    """Attach `world_to_camera` (normalized-world coordinates) to a Camera, R unchanged."""
    R = camera.world_to_camera_raw[:3, :3]
    t = camera.world_to_camera_raw[:3, 3]
    t_new = transform.scale * (t + R @ transform.center)
    M = torch.eye(4, dtype=torch.float64)
    M[:3, :3] = R
    M[:3, 3] = t_new
    return replace(camera, world_to_camera=M, K=camera.K_raw.clone())


def transform_points(points: torch.Tensor, transform: SceneTransform) -> torch.Tensor:
    """Apply the same scene-normalization similarity transform to arbitrary world
    points (e.g. a triangulated sparse cloud): X' = scale * (X - center)."""
    return transform.scale * (points - transform.center)
