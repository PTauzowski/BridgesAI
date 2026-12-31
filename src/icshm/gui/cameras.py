"""Cameras for the inspector: the export path's own reader and scene normalization.

Cameras are read with `icshm.export.test_views.read_test_views` -- the reader the final
submission uses for organizer viewpoints -- so any camera the inspector renders is a camera the
submission would render identically. The scene normalization is `released_normalization` over
the released cameras (the transform both supports were trained in).

Split labels (train / interpolation / extrapolation) are DISPLAY-ONLY: nothing in rendering
reads them.
"""

from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from icshm.export.test_views import read_normalization_sidecar, read_test_views, released_normalization
from icshm.geometry.cameras import apply_scene_transform

LABEL_TRAIN = "train"
LABEL_INTERPOLATION = "val_interpolation"
LABEL_EXTRAPOLATION = "val_extrapolation"
LABEL_OTHER = "other"
LABEL_USER = "user"


@dataclass
class CameraSet:
    views: list                      # icshm.export.test_views.ExternalView, in input order
    transform: object                # SceneTransform proved identical to training's
    normalization: dict
    labels: dict = field(default_factory=dict)   # view name -> label (display only)
    source: str = ""

    def names(self) -> list:
        return [v.name for v in self.views]

    def index_of_frame(self, frame_id: int) -> Optional[int]:
        return next((i for i, v in enumerate(self.views) if v.camera.frame_id == frame_id), None)

    def label(self, view) -> str:
        return self.labels.get(view.name, LABEL_OTHER)


def split_labels(views, split_path: Path, manifest_sha256: str) -> dict:
    """frame id -> split role. Display metadata only; absent split -> no labels."""
    try:
        from icshm.data.splits import load_split

        split = load_split(split_path, expected_manifest_sha256=manifest_sha256)
    except Exception:
        return {}
    role = {}
    for fid in split.train_labeled + split.train_unlabeled:
        role[int(fid)] = LABEL_TRAIN
    for fid in split.val_interpolation:
        role[int(fid)] = LABEL_INTERPOLATION
    for fid in split.val_extrapolation:
        role[int(fid)] = LABEL_EXTRAPOLATION
    return {v.name: role.get(int(v.camera.frame_id), LABEL_OTHER) for v in views}


def load_camera_set(source: Path, released_colmap_dir: Optional[Path] = None, normalization_sidecar: Optional[Path] = None,
                    split_path: Optional[Path] = None, split_manifest_sha256: Optional[str] = None,
                    user_cameras: bool = False) -> CameraSet:
    views, _ = read_test_views(source)
    if normalization_sidecar is not None:
        transform, normalization = read_normalization_sidecar(normalization_sidecar)
    elif released_colmap_dir is not None:
        transform, _, normalization = released_normalization(released_colmap_dir)
    else:
        raise ValueError("a scene normalization is required: released cameras or a sidecar")
    labels = {}
    if user_cameras:
        labels = {v.name: LABEL_USER for v in views}
    elif split_path is not None and split_manifest_sha256:
        labels = split_labels(views, split_path, split_manifest_sha256)
    views = sorted(views, key=lambda v: v.camera.frame_id)
    return CameraSet(views=views, transform=transform, normalization=normalization, labels=labels, source=str(source))


def camera_geometry(view, transform, depth: float = 0.08) -> dict:
    """Centre and far-plane corners of a camera frustum in the NORMALIZED world (display only)."""
    normalized = apply_scene_transform(view.camera, transform)
    w2c = normalized.world_to_camera.double()
    R, t = w2c[:3, :3], w2c[:3, 3]
    center = (-R.T @ t).numpy()
    K = normalized.K.double()
    W, H = view.camera.width, view.camera.height
    pixels = torch.tensor([[0, 0, 1], [W, 0, 1], [W, H, 1], [0, H, 1]], dtype=torch.float64).T
    rays = torch.linalg.solve(K, pixels) * depth          # camera frame, z = depth
    corners = (R.T @ (rays - t[:, None])).T.numpy()       # world frame
    forward = (R.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)).numpy()
    return {"center": center, "corners": corners, "forward": forward}


def frustum_segments(geometries: list) -> np.ndarray:
    """[M, 2, 3] line segments: 4 edges from the centre plus the 4 far-plane edges per camera."""
    segments = []
    for g in geometries:
        c, k = g["center"], g["corners"]
        for i in range(4):
            segments.append((c, k[i]))
            segments.append((k[i], k[(i + 1) % 4]))
    return np.asarray(segments, dtype=np.float32).reshape(-1, 2, 3)
