"""Pack an external method's renders into the submission-package format.

The frozen evaluator (`scripts/evaluate_submission_package.py`) scores a directory of
`rgb/<stem>.png`, `semantic/<stem>.png` and a `metadata.json` whose `views` carry
`input_image_id`, `rgb_png` and `semantic_png`. Writing baselines in that format means their
numbers come from exactly the code that produced the paper's numbers -- the evaluator is reused,
never re-implemented.

Baselines render the undistorted pinhole cameras of `icshm.baselines.export`, so their packages
are `output_space: undistorted`; the evaluator then scores against the undistorted image, label
map and validity mask, the space of every local model-selection evaluation in the paper.

An RGB-only method (e.g. nerfacto) has no labels. Its package is written with an all-background
semantic map and `semantic_available: false`; the semantic block of its evaluation report is
meaningless and must not be reported.
"""

import json
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

import numpy as np
from PIL import Image

from icshm.export.submission_package import OFFICIAL_CLASS_IDS


class BaselinePackageError(ValueError):
    pass


@dataclass(frozen=True)
class RenderedView:
    frame_id: int
    rgb: np.ndarray  # [H, W, 3] uint8
    semantic: Optional[np.ndarray]  # [H, W] uint8 class ids, or None for an RGB-only method


def _check_view(view: RenderedView, width: int, height: int) -> None:
    if view.rgb.dtype != np.uint8 or view.rgb.shape != (height, width, 3):
        raise BaselinePackageError(f"frame {view.frame_id}: RGB must be uint8 {(height, width, 3)}, "
                                   f"got {view.rgb.dtype} {view.rgb.shape}")
    if view.semantic is not None:
        if view.semantic.dtype != np.uint8 or view.semantic.shape != (height, width):
            raise BaselinePackageError(f"frame {view.frame_id}: semantic map must be uint8 {(height, width)}, "
                                       f"got {view.semantic.dtype} {view.semantic.shape}")
        unknown = sorted(set(np.unique(view.semantic).tolist()) - set(OFFICIAL_CLASS_IDS))
        if unknown:
            raise BaselinePackageError(f"frame {view.frame_id}: class ids {unknown} outside {OFFICIAL_CLASS_IDS}")


def write_package(output_dir: Path, views: list, cameras: dict, method: str, provenance: Optional[dict] = None,
                  rgb_available: bool = True) -> Path:
    """views: RenderedView list; cameras: frame_id -> icshm Camera (for size and image name).

    Either every view has a semantic map or none does. rgb_available=False marks a semantics-only
    method (the 2D segmentation baseline): its RGB PNGs are the images it was given, so every RGB
    metric of its report is meaningless and must not be reported."""
    output_dir = Path(output_dir)
    if output_dir.exists() and any(output_dir.iterdir()):
        raise BaselinePackageError(f"output directory is not empty: {output_dir}")
    if not views:
        raise BaselinePackageError("no views to package")
    with_semantic = {v.semantic is not None for v in views}
    if len(with_semantic) != 1:
        raise BaselinePackageError("either every view carries a semantic map or none does")
    semantic_available = with_semantic.pop()
    frame_ids = [v.frame_id for v in views]
    if len(set(frame_ids)) != len(frame_ids):
        raise BaselinePackageError("duplicate frame ids in views")

    (output_dir / "rgb").mkdir(parents=True, exist_ok=True)
    (output_dir / "semantic").mkdir(parents=True, exist_ok=True)
    records = []
    for view in sorted(views, key=lambda v: v.frame_id):
        if view.frame_id not in cameras:
            raise BaselinePackageError(f"frame {view.frame_id}: no camera")
        camera = cameras[view.frame_id]
        _check_view(view, camera.width, camera.height)
        semantic = view.semantic if semantic_available else np.zeros((camera.height, camera.width), dtype=np.uint8)
        stem = str(view.frame_id)
        Image.fromarray(view.rgb, mode="RGB").save(output_dir / "rgb" / f"{stem}.png")
        Image.fromarray(semantic, mode="L").save(output_dir / "semantic" / f"{stem}.png")
        records.append({"input_image_id": view.frame_id, "name": camera.image_name, "width": camera.width,
                        "height": camera.height, "rgb_png": f"rgb/{stem}.png", "semantic_png": f"semantic/{stem}.png"})

    metadata = {
        "kind": "ICSHM2026_BASELINE_PACKAGE",
        "method": method,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "output_space": "undistorted",
        "rgb_interpolation": "not_applicable",
        "render_space": "undistorted_pinhole_original_K",
        "semantic_available": semantic_available,
        "rgb_available": rgb_available,
        "rgb_note": (None if rgb_available else
                     "semantics-only method: RGB PNGs are its input images; ignore every RGB metric"),
        "semantic_note": (None if semantic_available else
                          "RGB-only method: semantic PNGs are all background; ignore every semantic metric"),
        "class_ids": {"background": 0, "deck": 1, "stay_cable": 2, "tower": 3, "foundation": 4},
        "provenance": provenance or {},
        "num_views": len(records),
        "views": records,
    }
    (output_dir / "metadata.json").write_text(json.dumps(metadata, indent=2, sort_keys=True, default=str) + "\n")
    return output_dir


def load_render_dir(rgb_dir: Path, frame_ids: list, rgb_pattern: str, semantic_dir: Optional[Path] = None,
                    semantic_pattern: Optional[str] = None) -> list:
    """Read per-frame renders a method wrote, e.g. rgb_pattern='{frame_id}.png'. RGBA is reduced to RGB;
    a semantic image must already hold class ids (single channel)."""
    views = []
    for frame_id in frame_ids:
        rgb_path = Path(rgb_dir) / rgb_pattern.format(frame_id=frame_id)
        if not rgb_path.is_file():
            raise BaselinePackageError(f"missing render {rgb_path}")
        with Image.open(rgb_path) as image:
            rgb = np.asarray(image.convert("RGB"), dtype=np.uint8)
        semantic = None
        if semantic_dir is not None:
            semantic_path = Path(semantic_dir) / (semantic_pattern or rgb_pattern).format(frame_id=frame_id)
            if not semantic_path.is_file():
                raise BaselinePackageError(f"missing semantic render {semantic_path}")
            with Image.open(semantic_path) as image:
                if image.mode not in ("L", "P"):
                    raise BaselinePackageError(f"{semantic_path}: semantic render must be single-channel class ids, "
                                               f"got mode {image.mode}")
                semantic = np.asarray(image, dtype=np.uint8)
        views.append(RenderedView(frame_id=frame_id, rgb=rgb, semantic=semantic))
    return views
