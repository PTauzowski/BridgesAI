"""Labelme JSON validation and deterministic polygon rasterization.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.2. Raw JSON is never
mutated; out-of-bounds vertices are clipped only in the raster and the event
is recorded (Protocol Lock section 3/4: "report, not silently repair").
"""

import json
import math
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw


class LabelmeError(ValueError):
    pass


@dataclass(frozen=True)
class Shape:
    label: str
    shape_type: str
    points: tuple  # tuple[tuple[float, float], ...]


@dataclass(frozen=True)
class Annotation:
    image_path: str
    width: int
    height: int
    shapes: tuple  # tuple[Shape, ...] — only accepted polygons
    issues: tuple  # tuple[str, ...] — unknown labels, non-polygon shapes, degenerate points


@dataclass(frozen=True)
class RasterizedMask:
    label_map: np.ndarray  # [H, W] uint8
    per_class_masks: dict  # class_id (int) -> bool ndarray [H, W], before overlap resolution
    overlap_counts: dict  # (class_a, class_b) -> pixel count of pairwise overlap
    clipped_vertices: int


def read_annotation(path: Path, class_map: dict, aliases: dict = None) -> Annotation:
    aliases = aliases or {}
    path = Path(path)
    try:
        data = json.loads(path.read_text())
    except (OSError, json.JSONDecodeError) as exc:
        raise LabelmeError(f"invalid or unreadable JSON at {path}: {exc}") from exc

    for required in ("imageWidth", "imageHeight", "shapes"):
        if required not in data:
            raise LabelmeError(f"{path}: missing required key {required!r}")

    shapes = []
    issues = []
    for raw in data["shapes"]:
        raw_label = raw.get("label", "")
        label = aliases.get(raw_label, raw_label)
        if label not in class_map:
            issues.append(f"unknown label {raw_label!r} excluded")
            continue
        shape_type = raw.get("shape_type")
        if shape_type != "polygon":
            issues.append(f"non-polygon shape_type {shape_type!r} excluded (label {label!r})")
            continue
        points = raw.get("points", [])
        if len(points) < 3:
            issues.append(f"degenerate polygon with {len(points)} point(s) excluded (label {label!r})")
            continue
        pts = tuple((float(x), float(y)) for x, y in points)
        if not all(math.isfinite(x) and math.isfinite(y) for x, y in pts):
            issues.append(f"nonfinite vertex excluded (label {label!r})")
            continue
        shapes.append(Shape(label=label, shape_type=shape_type, points=pts))

    return Annotation(
        image_path=data.get("imagePath", ""),
        width=int(data["imageWidth"]),
        height=int(data["imageHeight"]),
        shapes=tuple(shapes),
        issues=tuple(issues),
    )


def rasterize(annotation: Annotation, size: tuple, priority: list, class_map: dict) -> RasterizedMask:
    width, height = size
    per_class_masks: dict = {}
    clipped_vertices = 0

    for shape in annotation.shapes:
        class_id = class_map[shape.label]
        clipped_points = []
        for x, y in shape.points:
            cx = min(max(x, 0.0), width - 1)
            cy = min(max(y, 0.0), height - 1)
            if cx != x or cy != y:
                clipped_vertices += 1
            clipped_points.append((cx, cy))
        mask_img = Image.new("1", (width, height), 0)
        ImageDraw.Draw(mask_img).polygon(clipped_points, outline=1, fill=1)
        mask = np.array(mask_img, dtype=bool)
        per_class_masks.setdefault(class_id, np.zeros((height, width), dtype=bool))
        per_class_masks[class_id] |= mask

    overlap_counts = {}
    class_ids = sorted(per_class_masks)
    for i in range(len(class_ids)):
        for j in range(i + 1, len(class_ids)):
            a, b = class_ids[i], class_ids[j]
            count = int(np.logical_and(per_class_masks[a], per_class_masks[b]).sum())
            if count > 0:
                overlap_counts[(a, b)] = count

    label_map = np.zeros((height, width), dtype=np.uint8)  # background = 0
    for name in priority:  # low -> high priority; later entries overwrite
        class_id = class_map[name]
        if class_id in per_class_masks:
            label_map[per_class_masks[class_id]] = class_id

    return RasterizedMask(
        label_map=label_map,
        per_class_masks=per_class_masks,
        overlap_counts=overlap_counts,
        clipped_vertices=clipped_vertices,
    )
