"""Pose-blocked split generation, validation, and serialization.

Implements a SIMPLIFIED version of docs/STAGE1_IMPLEMENTATION_SPEC.md section
5.1, matching docs/STAGE1_REVISION3_ADDENDUM.md PR2 scope: "a simple frozen
reference split ... intentionally simple; the fuller pose-block split can
still be produced before formal M0 comparison" (that fuller split is
Migration Plan PR6). Simplifications versus the full frozen algorithm, all
deliberate PR1/PR2 scope choices (see docs/PROJECT_READINESS_1_REPORT.md):

  - acquisition grouping uses only center-distance and view-angle jumps, not
    the shared-track Jaccard-overlap criterion;
  - short-group merging by endpoint/track-overlap evidence is not
    implemented (short groups are always retained standalone);
  - novelty is computed against all other frames rather than iteratively
    against a resolved training set.
"""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from icshm.data.labelme import rasterize, read_annotation
from icshm.geometry.cameras import camera_center


class SplitError(ValueError):
    pass


@dataclass(frozen=True)
class SplitDefinition:
    split_id: str
    manifest_sha256: str
    train_labeled: tuple
    train_unlabeled: tuple
    val_interpolation: tuple
    val_extrapolation: tuple
    excluded_buffer: tuple
    frame_metadata: dict
    sha256: str


def _view_direction(camera) -> torch.Tensor:
    R = camera.world_to_camera_raw[:3, :3]
    return R.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)


def _acquisition_groups(sorted_frame_ids: list, cameras: dict, angle_threshold_deg: float = 30.0):
    centers = {fid: camera_center(cameras[fid], raw=True) for fid in sorted_frame_ids}
    directions = {fid: _view_direction(cameras[fid]) for fid in sorted_frame_ids}

    if len(sorted_frame_ids) < 2:
        return [list(sorted_frame_ids)], centers, directions

    distances = [
        (centers[b] - centers[a]).norm().item() for a, b in zip(sorted_frame_ids[:-1], sorted_frame_ids[1:])
    ]
    d = torch.tensor(distances)
    median = d.median()
    mad = (d - median).abs().median()
    distance_threshold = (median + 5 * mad).item()

    groups = [[sorted_frame_ids[0]]]
    for prev, cur in zip(sorted_frame_ids[:-1], sorted_frame_ids[1:]):
        dist = (centers[cur] - centers[prev]).norm().item()
        cos_angle = torch.clamp(directions[prev] @ directions[cur], -1.0, 1.0)
        angle_deg = torch.rad2deg(torch.arccos(cos_angle)).item()
        if dist > distance_threshold or angle_deg > angle_threshold_deg:
            groups.append([cur])
        else:
            groups[-1].append(cur)
    return groups, centers, directions


def _frame_class_pixels(dataset, frame_id: int, cfg) -> dict:
    annotation = read_annotation(dataset.annotation_paths[frame_id], cfg.classes, cfg.annotation_aliases)
    camera = dataset.cameras.cameras[frame_id]
    mask = rasterize(annotation, (camera.width, camera.height), cfg.overlap_priority_low_to_high, cfg.classes)
    counts = {str(c): 0 for c in cfg.classes.values()}
    values, freq = np.unique(mask.label_map, return_counts=True)
    for v, f in zip(values, freq):
        counts[str(int(v))] = int(f)
    return counts


def generate_split(dataset, cfg, manifest_sha256: str, split_seed: int = 20260717) -> SplitDefinition:
    labeled_ids = list(dataset.labeled_frame_ids)
    unlabeled_ids = list(dataset.unlabeled_frame_ids)
    all_ids = sorted(dataset.cameras.cameras)
    if not all_ids:
        raise SplitError("cannot generate a split from an empty camera set")

    groups, _centers, _directions = _acquisition_groups(all_ids, dataset.cameras.cameras)
    frame_to_group = {fid: gi for gi, group in enumerate(groups) for fid in group}
    labeled_set = set(labeled_ids)

    class_pixels = {fid: _frame_class_pixels(dataset, fid, cfg) for fid in labeled_ids}

    interpolation_target = 30
    extrapolation_target = 30
    long_groups = [g for g in groups if len(g) >= 5]

    val_interp: list = []
    remaining = interpolation_target
    for group in long_groups:
        if remaining <= 0:
            break
        for i in range(1, len(group) - 1):  # interior positions only
            if remaining <= 0:
                break
            fid = group[i]
            if fid in labeled_set:
                val_interp.append(fid)
                remaining -= 1

    val_extrap: list = []
    remaining = extrapolation_target
    for group in long_groups:
        if remaining <= 0:
            break
        endpoint_span = max(1, len(group) // 8)
        endpoint_positions = list(range(0, endpoint_span)) + list(range(len(group) - endpoint_span, len(group)))
        for i in endpoint_positions:
            if remaining <= 0:
                break
            fid = group[i]
            if fid in labeled_set and fid not in val_interp:
                val_extrap.append(fid)
                remaining -= 1

    val_interp = sorted(set(val_interp))
    val_extrap = sorted(set(val_extrap) - set(val_interp))
    validation_set = set(val_interp) | set(val_extrap)

    buffer_set: set = set()
    for group in groups:
        for i, fid in enumerate(group):
            if fid in validation_set:
                for offset in (-2, -1, 1, 2):
                    j = i + offset
                    if 0 <= j < len(group) and group[j] not in validation_set:
                        buffer_set.add(group[j])

    train_labeled = sorted(labeled_set - validation_set - buffer_set)
    train_unlabeled = sorted(set(unlabeled_ids) - validation_set - buffer_set)

    frame_metadata = {}
    for fid in all_ids:
        camera = dataset.cameras.cameras[fid]
        if fid in val_interp:
            reason = "interior_block_bracketed"
        elif fid in val_extrap:
            reason = "endpoint_block"
        elif fid in buffer_set:
            reason = "temporal_buffer"
        elif fid in train_labeled or fid in train_unlabeled:
            reason = "train"
        else:
            reason = "unused"
        frame_metadata[str(fid)] = {
            "image": camera.image_name,
            "camera_id": camera.camera_id,
            "labeled": fid in labeled_set,
            "acquisition_group": frame_to_group.get(fid),
            "assignment_reason": reason,
            "class_pixels": class_pixels.get(fid),
        }

    payload_for_hash = {
        "split_id": f"stage1_pose_blocks_pr1_simplified_{split_seed}",
        "dataset_manifest_sha256": manifest_sha256,
        "sets": {
            "train_labeled": train_labeled,
            "train_unlabeled": train_unlabeled,
            "val_interpolation": val_interp,
            "val_extrapolation": val_extrap,
            "excluded_buffer": sorted(buffer_set),
        },
        "frames": frame_metadata,
    }
    split_hash = hashlib.sha256(_canonical_json(payload_for_hash).encode("utf-8")).hexdigest()

    return SplitDefinition(
        split_id=payload_for_hash["split_id"],
        manifest_sha256=manifest_sha256,
        train_labeled=tuple(train_labeled),
        train_unlabeled=tuple(train_unlabeled),
        val_interpolation=tuple(val_interp),
        val_extrapolation=tuple(val_extrap),
        excluded_buffer=tuple(sorted(buffer_set)),
        frame_metadata=frame_metadata,
        sha256=split_hash,
    )


def validate_split(split: SplitDefinition, cfg) -> list:
    issues = []
    sets = {
        "train_labeled": set(split.train_labeled),
        "train_unlabeled": set(split.train_unlabeled),
        "val_interpolation": set(split.val_interpolation),
        "val_extrapolation": set(split.val_extrapolation),
        "excluded_buffer": set(split.excluded_buffer),
    }
    names = list(sets)
    for i in range(len(names)):
        for j in range(i + 1, len(names)):
            overlap = sets[names[i]] & sets[names[j]]
            if overlap:
                issues.append(f"{names[i]} and {names[j]} overlap on frame(s) {sorted(overlap)}")

    if len(split.train_labeled) < 150:
        issues.append(f"only {len(split.train_labeled)} labeled training views (target >= 150)")
    if len(split.val_interpolation) < 20:
        issues.append(f"only {len(split.val_interpolation)} interpolation views (target >= 20)")
    if len(split.val_extrapolation) < 20:
        issues.append(f"only {len(split.val_extrapolation)} extrapolation views (target >= 20)")

    background_id = cfg.classes["background"]
    structural_ids = {str(v) for v in cfg.classes.values() if v != background_id}

    def classes_present(frame_ids) -> set:
        present = set()
        for fid in frame_ids:
            counts = split.frame_metadata.get(str(fid), {}).get("class_pixels") or {}
            present |= {c for c, n in counts.items() if n and int(n) > 0}
        return present

    missing_train = structural_ids - classes_present(split.train_labeled)
    if missing_train:
        issues.append(f"structural class id(s) {sorted(missing_train)} absent from train_labeled")
    for subset_name in ("val_interpolation", "val_extrapolation"):
        missing = structural_ids - classes_present(getattr(split, subset_name))
        if missing:
            issues.append(f"structural class id(s) {sorted(missing)} absent from {subset_name}")

    return issues


def _canonical_json(payload: dict) -> str:
    return json.dumps(payload, sort_keys=True, separators=(",", ":"))


def write_split(split: SplitDefinition, path: Path) -> None:
    payload = {
        "split_id": split.split_id,
        "dataset_manifest_sha256": split.manifest_sha256,
        "sets": {
            "train_labeled": list(split.train_labeled),
            "train_unlabeled": list(split.train_unlabeled),
            "val_interpolation": list(split.val_interpolation),
            "val_extrapolation": list(split.val_extrapolation),
            "excluded_buffer": list(split.excluded_buffer),
        },
        "frames": split.frame_metadata,
    }
    computed_hash = hashlib.sha256(_canonical_json(payload).encode("utf-8")).hexdigest()
    if computed_hash != split.sha256:
        raise SplitError("split content changed since hash was computed; regenerate before writing")
    payload["sha256"] = split.sha256

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(payload, indent=2, sort_keys=True))
    tmp.replace(path)


def load_split(path: Path, expected_manifest_sha256: str) -> SplitDefinition:
    data = json.loads(Path(path).read_text())
    stored_hash = data.pop("sha256")
    recomputed = hashlib.sha256(_canonical_json(data).encode("utf-8")).hexdigest()
    if recomputed != stored_hash:
        raise SplitError(f"{path}: split file hash mismatch (corrupted or hand-edited)")
    if data["dataset_manifest_sha256"] != expected_manifest_sha256:
        raise SplitError(f"{path}: split was generated against a different dataset manifest")

    sets = data["sets"]
    return SplitDefinition(
        split_id=data["split_id"],
        manifest_sha256=data["dataset_manifest_sha256"],
        train_labeled=tuple(sets["train_labeled"]),
        train_unlabeled=tuple(sets["train_unlabeled"]),
        val_interpolation=tuple(sets["val_interpolation"]),
        val_extrapolation=tuple(sets["val_extrapolation"]),
        excluded_buffer=tuple(sets["excluded_buffer"]),
        frame_metadata=data["frames"],
        sha256=stored_hash,
    )
