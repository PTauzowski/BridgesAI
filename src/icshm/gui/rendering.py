"""EXACT renders for the inspector: the frozen submission functions, called unchanged.

    pinhole render     icshm.export.checkpoint_renderer.render_pinhole       (real gsplat)
    active WP5-E pair  icshm.export.dual_support.dual_render_fn              (fixed roles, guards)
    output space       icshm.export.test_views.compose_output                (cubic RGB / nearest ids)

Nothing in this module rasterizes, resamples or quantizes by itself. Everything after
`compose_output` (palette colours, overlay, error maps, differences) is DISPLAY composition: it
never produces an array that is presented as model output.
"""

import time
from collections import OrderedDict
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from icshm.export.checkpoint_renderer import render_pinhole
from icshm.export.distortion import DEFAULT_RGB_INTERPOLATION
from icshm.export.dual_support import dual_render_fn
from icshm.export.test_views import OUTPUT_SPACES, compose_output
from icshm.utils.image import DETERMINISTIC_PALETTE

CLASS_NAMES = {0: "background", 1: "deck", 2: "stay_cable", 3: "tower", 4: "foundation"}
PALETTE = np.array([DETERMINISTIC_PALETTE[c] for c in sorted(DETERMINISTIC_PALETTE)], dtype=np.uint8)
ACTIVE = "ACTIVE_WP5E"


@dataclass
class RenderResult:
    rgb: np.ndarray                   # uint8 [H, W, 3], exactly what the exporter would write
    class_ids: Optional[np.ndarray]   # uint8 [H, W] official ids, or None if the source has no semantics
    rgb_source: str
    semantic_source: Optional[str]
    camera_name: str
    frame_id: int
    output_space: str
    record: dict = field(default_factory=dict)
    seconds: float = 0.0
    provenance: str = "live"          # "live": rendered now by the frozen renderer; "sealed": an A6000 PNG


class ExactRenderer:
    """Renders (rgb model, semantic model, camera, output space) through the frozen functions.

    One instance is owned by the single render worker; it is never called from two threads.
    `render_pinhole_fn` / `compose_fn` are injectable only so tests can run without CUDA.
    """

    def __init__(self, render_pinhole_fn=render_pinhole, compose_fn=compose_output, cache_size: int = 48):
        self.render_pinhole_fn, self.compose_fn = render_pinhole_fn, compose_fn
        self.cache_size = int(cache_size)
        self._cache = OrderedDict()

    def clear_cache(self) -> None:
        self._cache.clear()

    def cache_len(self) -> int:
        return len(self._cache)

    def render(self, rgb_key: str, rgb_model, semantic_key: Optional[str], semantic_model, view, transform,
               output_space: str, dual=None) -> RenderResult:
        if output_space not in OUTPUT_SPACES:
            raise ValueError(f"output space must be one of {OUTPUT_SPACES}")
        key = (rgb_key, semantic_key, view.name, output_space)
        if key in self._cache:
            self._cache.move_to_end(key)
            return self._cache[key]
        start = time.perf_counter()
        camera = view.camera
        with torch.inference_mode():  # as the frozen exporter renders
            if dual is not None:
                # the submission's own composition, with its transform/role guards
                rgb_f, ids = dual_render_fn(dual, render_pinhole_fn=self.render_pinhole_fn)(camera, transform)
            else:
                rgb_f, ids = self.render_pinhole_fn(rgb_model, camera, transform)
                if semantic_model is None or semantic_model.semantic_logits is None:
                    ids = None
                elif semantic_model is not rgb_model:
                    _, ids = self.render_pinhole_fn(semantic_model, camera, transform)
        placeholder = np.zeros((camera.height, camera.width), dtype=np.uint8) if ids is None else ids
        rgb_u8, ids_u8, record = self.compose_fn(rgb_f, placeholder, view, output_space,
                                                 rgb_interpolation=DEFAULT_RGB_INTERPOLATION)
        result = RenderResult(rgb=rgb_u8, class_ids=None if ids is None else ids_u8, rgb_source=rgb_key,
                              semantic_source=semantic_key if ids is not None else None, camera_name=view.name,
                              frame_id=int(camera.frame_id), output_space=output_space, record=record,
                              seconds=time.perf_counter() - start)
        self._cache[key] = result
        while len(self._cache) > self.cache_size:
            self._cache.popitem(last=False)
        return result


# --- display composition (never model output) ------------------------------------------------------

def palette_image(class_ids: np.ndarray) -> np.ndarray:
    return PALETTE[np.clip(class_ids, 0, len(PALETTE) - 1)]


def overlay(rgb: np.ndarray, class_ids: np.ndarray, opacity: float) -> np.ndarray:
    """Palette colours blended over the RGB on structural pixels only; boundaries untouched."""
    alpha = float(np.clip(opacity, 0.0, 1.0))
    colored = palette_image(class_ids).astype(np.float32)
    base = rgb.astype(np.float32)
    structural = (class_ids > 0)[..., None]
    return np.clip(np.where(structural, (1 - alpha) * base + alpha * colored, base), 0, 255).astype(np.uint8)


ERROR_COLORS = {"tp": (40, 200, 70), "fp": (230, 40, 40), "fn": (40, 110, 255), "tn": (0, 0, 0)}


def error_map(pred: np.ndarray, gt: np.ndarray, class_id: Optional[int] = None) -> tuple:
    """TP/FP/FN view. With `class_id`: that class vs rest. Without: any structural class,
    TP = correct structural label, FP = predicted structure where GT differs, FN = missed structure."""
    out = np.zeros(pred.shape + (3,), dtype=np.uint8)
    if class_id is not None:
        p, g = pred == class_id, gt == class_id
        tp, fp, fn = p & g, p & ~g, ~p & g
    else:
        tp = (pred == gt) & (gt > 0)
        fp = (pred > 0) & (pred != gt)
        fn = (gt > 0) & (pred != gt) & ~fp
    for name, mask in (("tp", tp), ("fp", fp), ("fn", fn)):
        out[mask] = ERROR_COLORS[name]
    return out, {"tp": int(tp.sum()), "fp": int(fp.sum()), "fn": int(fn.sum())}


def rgb_difference(a: np.ndarray, b: np.ndarray, gain: float = 4.0) -> np.ndarray:
    diff = np.abs(a.astype(np.int16) - b.astype(np.int16)).mean(axis=-1) * gain
    return np.repeat(np.clip(diff, 0, 255).astype(np.uint8)[..., None], 3, axis=-1)


def semantic_disagreement(a: np.ndarray, b: np.ndarray) -> tuple:
    """Pixels where two exact semantic maps disagree, coloured by model B's class; others dark."""
    differ = a != b
    out = (palette_image(b) * 0.25).astype(np.uint8)
    out[differ] = palette_image(b)[differ]
    out[differ & (b == 0)] = (255, 255, 255)
    return out, int(differ.sum())


def mark_pixel(array: np.ndarray, u: int, v: int, arm: int = 6) -> np.ndarray:
    """Display copy with a crosshair around output pixel (u, v); the pixel itself is left untouched."""
    out = np.array(array if array.ndim == 3 else np.repeat(array[..., None], 3, -1), copy=True)
    h, w = out.shape[:2]
    for d in range(2, arm + 1):
        for x, y in ((u - d, v), (u + d, v), (u, v - d), (u, v + d)):
            if 0 <= x < w and 0 <= y < h:
                out[y, x] = (255, 0, 255) if d % 2 else (255, 255, 255)
    return out


def heatmap(values: np.ndarray) -> np.ndarray:
    """Display colouring of a non-negative map (sqrt ramp); zeros stay black."""
    top = float(values.max()) if values.size else 0.0
    t = np.sqrt(np.clip(values / top, 0, 1)) if top > 0 else np.zeros_like(values)
    ramp = np.stack([np.clip(1.5 * t, 0, 1), np.clip(1.5 * t - 0.5, 0, 1), np.clip(3 * t - 2, 0, 1)], -1)
    return (ramp * 255).astype(np.uint8)


# --- local ground truth (analysis only) -----------------------------------------------------------

class GroundTruth:
    """GT for released labeled frames, in the frozen package evaluator's conventions:
    distorted = original image + labels rasterized in original space; undistorted = the dataset
    sample. LOCAL ANALYSIS ONLY -- never used by rendering; absent GT is a normal state."""

    def __init__(self, dataset_config):
        self.dataset_config = dataset_config
        self._dataset = None
        self._cfg = None

    def _load(self):
        if self._dataset is None:
            from icshm.data.dataset import load_dataset
            from icshm.utils.config import DatasetConfig, load_config, resolve_config

            import dataclasses

            from icshm.gui.registry import REPO_ROOT

            cfg = resolve_config(load_config(self.dataset_config, DatasetConfig))
            if not Path(cfg.root).is_absolute():  # repo-relative, whatever the launch directory
                cfg = dataclasses.replace(cfg, root=str(REPO_ROOT / cfg.root))
            self._cfg = cfg
            self._dataset = load_dataset(self._cfg)
        return self._dataset

    def available(self, frame_id: int) -> bool:
        try:
            return int(frame_id) in self._load().annotation_paths
        except Exception:
            return False

    def get(self, frame_id: int, output_space: str) -> Optional[tuple]:
        dataset = self._load()
        frame_id = int(frame_id)
        if frame_id not in dataset.annotation_paths:
            return None
        if output_space == "distorted":
            from icshm.data.dataset import _load_rgb_array
            from icshm.data.labelme import rasterize, read_annotation

            camera = dataset.cameras.cameras[frame_id]
            raw = _load_rgb_array(dataset.image_paths[frame_id])
            rgb = raw if raw.dtype == np.uint8 else (np.clip(raw, 0, 1) * 255).round().astype(np.uint8)
            annotation = read_annotation(dataset.annotation_paths[frame_id], self._cfg.classes,
                                         self._cfg.annotation_aliases)
            labels = rasterize(annotation, (camera.width, camera.height), self._cfg.overlap_priority_low_to_high,
                               self._cfg.classes).label_map.astype(np.uint8)
            return rgb, labels
        sample = dataset.get(frame_id)
        rgb = (sample.rgb.permute(1, 2, 0).numpy().clip(0, 1) * 255).round().astype(np.uint8)
        return rgb, sample.semantic.numpy().astype(np.uint8)
