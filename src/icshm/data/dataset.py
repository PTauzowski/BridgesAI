"""Frame indexing, raw/cache path association, and decoded training samples.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.3. PR1 scope only
supports `resolution_scale=1.0` (native resolution) — the OOM-driven
lower-resolution fallback in spec section 8 is deferred to the GPU training
session, since it only matters once real training memory pressure exists.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import numpy as np
import torch
from PIL import Image
from scipy.ndimage import map_coordinates

from icshm.data.labelme import rasterize, read_annotation
from icshm.data.manifest import DatasetManifest, build_manifest
from icshm.geometry.cameras import Camera, CameraSet, read_colmap_text
from icshm.geometry.projection import Remap, build_pinhole_remap


class DatasetError(ValueError):
    pass


@dataclass(frozen=True)
class FrameSample:
    frame_id: int
    rgb: torch.Tensor  # [3, H, W] float32 in [0, 1]
    semantic: Optional[torch.Tensor]  # [H, W] int64, or None for unlabeled frames
    valid: torch.Tensor  # [H, W] bool
    camera: Camera


def _load_rgb_array(path: Path) -> np.ndarray:
    with Image.open(path) as img:
        return np.asarray(img.convert("RGB"), dtype=np.float32) / 255.0  # [H, W, 3]


def _remap_rgb(rgb_hw3: np.ndarray, remap: Remap) -> np.ndarray:
    sy, sx = remap.sample_y.numpy(), remap.sample_x.numpy()
    out = np.empty((*sy.shape, 3), dtype=np.float32)
    for c in range(3):
        out[..., c] = map_coordinates(rgb_hw3[..., c], [sy, sx], order=1, mode="nearest")
    return out


def _remap_label(label_hw: np.ndarray, remap: Remap) -> np.ndarray:
    sy, sx = remap.sample_y.numpy(), remap.sample_x.numpy()
    return map_coordinates(label_hw.astype(np.float32), [sy, sx], order=0, mode="nearest").astype(np.uint8)


class SceneDataset:
    def __init__(self, cfg, cameras: CameraSet, manifest: DatasetManifest):
        self.cfg = cfg
        self.cameras = cameras
        self.manifest = manifest

        self.image_paths = {}
        self.annotation_paths = {}
        root = Path(cfg.root)
        for record in manifest.files:
            if record.frame_id is None:
                continue
            if record.role in ("labeled_image", "unlabeled_image"):
                self.image_paths[record.frame_id] = root / record.relative_path
            elif record.role == "annotation":
                self.annotation_paths[record.frame_id] = root / record.relative_path

        self.labeled_frame_ids = tuple(sorted(self.annotation_paths))
        self.unlabeled_frame_ids = tuple(
            sorted(fid for fid in self.image_paths if fid not in self.annotation_paths)
        )

    def get(self, frame_id: int, resolution_scale: float = 1.0) -> FrameSample:
        if resolution_scale != 1.0:
            raise NotImplementedError("PR1 scope only supports resolution_scale=1.0")
        if frame_id not in self.cameras.cameras:
            raise DatasetError(f"frame {frame_id}: no camera pose available")
        if frame_id not in self.image_paths:
            raise DatasetError(f"frame {frame_id}: no image file in manifest")

        camera = self.cameras.cameras[frame_id]
        rgb_raw = _load_rgb_array(self.image_paths[frame_id])
        if rgb_raw.shape[:2] != (camera.height, camera.width):
            raise DatasetError(
                f"frame {frame_id}: image size {rgb_raw.shape[:2]} != camera size {(camera.height, camera.width)}"
            )

        if self.cfg.camera.undistort.enabled:
            remap = build_pinhole_remap(camera, (camera.height, camera.width))
            rgb = _remap_rgb(rgb_raw, remap)
            valid = remap.valid
        else:
            remap = None
            rgb = rgb_raw
            valid = torch.ones((camera.height, camera.width), dtype=torch.bool)

        semantic = None
        if frame_id in self.labeled_frame_ids:
            annotation = read_annotation(self.annotation_paths[frame_id], self.cfg.classes, self.cfg.annotation_aliases)
            mask = rasterize(annotation, (camera.width, camera.height), self.cfg.overlap_priority_low_to_high, self.cfg.classes)
            label_hw = _remap_label(mask.label_map, remap) if remap is not None else mask.label_map
            semantic = torch.from_numpy(label_hw.astype(np.int64))

        rgb_tensor = torch.from_numpy(np.ascontiguousarray(rgb.transpose(2, 0, 1))).float()
        return FrameSample(frame_id=frame_id, rgb=rgb_tensor, semantic=semantic, valid=valid, camera=camera)


def load_dataset(cfg) -> SceneDataset:
    root = Path(cfg.root)
    cameras = read_colmap_text(root / cfg.colmap_dir)
    manifest = build_manifest(root, cfg.images_dir, cfg.annotations_dir, cfg.unlabeled_images_dir, cfg.colmap_dir)
    return SceneDataset(cfg=cfg, cameras=cameras, manifest=manifest)
