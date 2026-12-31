"""Real per-point color initialization: median of source-image RGB samples.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 3.4: "Initial RGB is
the robust median of source-image samples for each retained track," using
only observations from training views (`color_source: train_views_only`,
spec section 10.1) -- matching the leakage control in spec section 5.2:
sparse POSITIONS may use observations from all released cameras (geometry is
a reconstruction input), but initial COLORS must exclude validation pixels.
Track pixel coordinates are the raw (distorted) COLMAP observations, so
sampling reads the RAW source image directly -- no undistortion remap
needed here. This produces the REAL initialization the Reference Baseline
must use; PR1's placeholder/dummy per-point colors (icshm.render.dummy) must
not be reused (explicit PR3 constraint).
"""

from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from PIL import Image

from icshm.geometry.triangulation import SparsePointCloud

FALLBACK_COLOR = 0.5  # neutral gray for the rare point whose every observation lies outside training views


def colorize_sparse_cloud(
    cloud: SparsePointCloud,
    tracks: dict,
    image_paths: dict,  # frame_id -> Path (e.g. icshm.data.dataset.SceneDataset.image_paths)
    train_frame_ids: Iterable[int],
) -> torch.Tensor:
    """Returns [M, 3] float32 RGB in [0, 1], one row per `cloud.points`, same order."""
    train_frame_ids = set(train_frame_ids)
    image_cache: dict = {}

    def _decode(frame_id: int) -> np.ndarray:
        if frame_id not in image_cache:
            with Image.open(image_paths[frame_id]) as img:
                image_cache[frame_id] = np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0
        return image_cache[frame_id]

    def _sample(frame_id: int, x: float, y: float):
        if frame_id not in image_paths:
            return None
        arr = _decode(frame_id)
        height, width = arr.shape[:2]
        xi, yi = int(round(x)), int(round(y))
        if not (0 <= xi < width and 0 <= yi < height):
            return None
        return arr[yi, xi]

    colors = np.full((cloud.points.shape[0], 3), FALLBACK_COLOR, dtype=np.float32)
    for i, point3d_id in enumerate(cloud.point3d_ids.tolist()):
        samples = []
        for frame_id, x, y in tracks.get(point3d_id, []):
            if frame_id not in train_frame_ids:
                continue
            sample = _sample(frame_id, x, y)
            if sample is not None:
                samples.append(sample)
        if samples:
            colors[i] = np.median(np.stack(samples), axis=0)
    return torch.from_numpy(colors)
