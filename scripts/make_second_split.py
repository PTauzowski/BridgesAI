#!/usr/bin/env python
r"""Second split with held-out views from another part of the flight and training-only initialisation (Section 3.3). CPU.

    python scripts/make_second_split.py --drop-near-duplicates --output-split splits/revision_split_b.json \
        --work-dir <dir for init_points_*.npz> --report <report.json>

The result, splits/revision_split_b.json, is part of this repository; the script reproduces it from the data.
The split uses the algorithm of the first split (icshm.data.splits.generate_split) unchanged: acquisition groups over
all frames, interpolation = labelled interior frames of long groups, extrapolation = labelled frames in the first or last
eighth of long groups, at most 30 + 30, and a buffer of 2 frames on each side inside each group. The one change is that
only frames from --first-frame to --last-frame (158 to 400) may be held out; every other frame becomes a training image.
--drop-near-duplicates moves training images that repeat a held-out photograph (PSNR of the two photographs of at least
30 dB) to the buffer.
The initialisation uses only the training cameras of this split:
  - the scene normalisation (median centre, 90th-percentile radius) is computed from them alone;
  - the COLMAP tracks are triangulated with their observations in the training images alone, through
    icshm.geometry.triangulation.triangulate_tracks with the same filters.
The near-plane rule is computed as in scripts/near_plane_rule.py: the 5th percentile over the training cameras of each
camera's 1 % quantile of the view depths of the points that project inside the image. The first split is computed in the
same way as a check (expected: 86,322 points, rule 0.184914).
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from icshm.data.dataset import load_dataset  # noqa: E402
from icshm.data.splits import (SplitDefinition, _acquisition_groups, _canonical_json, _frame_class_pixels,  # noqa: E402
                               load_split, validate_split, write_split)
from icshm.geometry.cameras import (CameraSet, apply_scene_transform, camera_center, normalize_scene,  # noqa: E402
                                    transform_points)
from icshm.geometry.triangulation import read_tracks, triangulate_tracks  # noqa: E402
from icshm.utils.config import DatasetConfig, load_config, resolve_config  # noqa: E402


_GRID = {}


def _photo(dataset, f):
    from PIL import Image
    return np.asarray(Image.open(dataset.image_paths[f]).convert("RGB"))


def _block_means(dataset, f):
    """Means of 23 x 24 pixel blocks (989 = 43 x 23, 1320 = 55 x 24). By Jensen's inequality the MSE between block
    means is a lower bound of the full-resolution MSE, so pairs whose bound is already above the threshold are skipped."""
    if f not in _GRID:
        _GRID[f] = _photo(dataset, f).astype(np.float64).reshape(43, 23, 55, 24, 3).mean(axis=(1, 3)).ravel()
    return _GRID[f]


def duplicate_scan(dataset, held, train, min_psnr_db=30.0, tracks=None):
    """Every held-out / training pair whose raw photographs reach min_psnr_db PSNR (practically the same exposure).
    Exhaustive over all pairs: block-mean lower bound first, full-resolution check for the remaining candidates.
    Reports PSNR, camera-centre distance (normalised units of the first split), optical-axis angle and shared COLMAP tracks."""
    from icshm.geometry.cameras import camera_center
    cams = dataset.cameras.cameras
    scale = normalize_scene(cams).scale
    max_mse = 255.0 ** 2 / 10 ** (min_psnr_db / 10)
    H = np.stack([_block_means(dataset, h) for h in held]); T = np.stack([_block_means(dataset, t) for t in train])
    lower = ((H ** 2).sum(1)[:, None] - 2 * H @ T.T + (T ** 2).sum(1)[None, :]) / H.shape[1]
    found = []
    for i, j in zip(*np.nonzero(lower <= max_mse + 1e-9)):
        h, t = held[i], train[j]
        mse = float(((_photo(dataset, h).astype(np.float64) - _photo(dataset, t)) ** 2).mean())
        if mse > max_mse:
            continue
        rec = {"held_out": int(h), "train": int(t), "psnr_db": 10 * np.log10(255 ** 2 / mse) if mse else float("inf"),
               "centre_distance_units": float((camera_center(cams[h], raw=True) - camera_center(cams[t], raw=True)).norm()) * scale,
               "axis_angle_deg": float(np.degrees(np.arccos(np.clip(view_dir(cams[h]) @ view_dir(cams[t]), -1, 1))))}
        if tracks is not None:
            th = {p for p, o in tracks.items() if any(f == h for f, _, _ in o)}
            tt = {p for p, o in tracks.items() if any(f == t for f, _, _ in o)}
            rec.update(shared_tracks=len(th & tt), tracks_held_out=len(th), tracks_train=len(tt))
        found.append(rec)
    return {"pairs_checked": int(len(held) * len(train)), "candidates_after_bound": int((lower <= max_mse + 1e-9).sum()),
            "min_psnr_db": min_psnr_db, "pairs": found}


def make_second_split(dataset, cfg, manifest_sha256, first, last, split_seed=20260717, drop_duplicates=False):
    labeled_ids = list(dataset.labeled_frame_ids)
    unlabeled_ids = list(dataset.unlabeled_frame_ids)
    all_ids = sorted(dataset.cameras.cameras)
    groups, _, _ = _acquisition_groups(all_ids, dataset.cameras.cameras)
    frame_to_group = {fid: gi for gi, g in enumerate(groups) for fid in g}
    labeled_set = set(labeled_ids)
    eligible = {fid for fid in labeled_set if first <= fid <= last}
    class_pixels = {fid: _frame_class_pixels(dataset, fid, cfg) for fid in labeled_ids}
    long_groups = [g for g in groups if len(g) >= 5]
    val_interp, remaining = [], 30
    for g in long_groups:
        for i in range(1, len(g) - 1):
            if remaining <= 0:
                break
            if g[i] in eligible:
                val_interp.append(g[i]); remaining -= 1
    val_extrap, remaining = [], 30
    for g in long_groups:
        span = max(1, len(g) // 8)
        for i in list(range(0, span)) + list(range(len(g) - span, len(g))):
            if remaining <= 0:
                break
            if g[i] in eligible and g[i] not in val_interp:
                val_extrap.append(g[i]); remaining -= 1
    val_interp = sorted(set(val_interp))
    val_extrap = sorted(set(val_extrap) - set(val_interp))
    vset = set(val_interp) | set(val_extrap)
    buffer = set()
    for g in groups:
        for i, fid in enumerate(g):
            if fid in vset:
                for o in (-2, -1, 1, 2):
                    j = i + o
                    if 0 <= j < len(g) and g[j] not in vset:
                        buffer.add(g[j])
    duplicates = []
    if drop_duplicates:
        duplicates = duplicate_scan(dataset, sorted(vset), sorted(set(all_ids) - vset - buffer))["pairs"]
        buffer |= {d["train"] for d in duplicates}
    train_labeled = sorted(labeled_set - vset - buffer)
    train_unlabeled = sorted(set(unlabeled_ids) - vset - buffer)
    dup_ids = {d["train"] for d in duplicates}
    frames = {}
    for fid in all_ids:
        cam = dataset.cameras.cameras[fid]
        reason = ("interior_block_bracketed" if fid in val_interp else "endpoint_block" if fid in val_extrap
                  else "near_duplicate_of_held_out" if fid in dup_ids
                  else "temporal_buffer" if fid in buffer else "train"
                  if (fid in train_labeled or fid in train_unlabeled) else "unused")
        frames[str(fid)] = {"image": cam.image_name, "camera_id": cam.camera_id, "labeled": fid in labeled_set,
                            "acquisition_group": frame_to_group.get(fid), "assignment_reason": reason,
                            "class_pixels": class_pixels.get(fid)}
    sid = f"revision_split_b{'prime' if drop_duplicates else ''}_frames{first}_{last}_{split_seed}"
    payload = {"split_id": sid, "dataset_manifest_sha256": manifest_sha256,
               "sets": {"train_labeled": train_labeled, "train_unlabeled": train_unlabeled, "val_interpolation": val_interp,
                        "val_extrapolation": val_extrap, "excluded_buffer": sorted(buffer)}, "frames": frames}
    sha = hashlib.sha256(_canonical_json(payload).encode()).hexdigest()
    split = SplitDefinition(split_id=payload["split_id"], manifest_sha256=manifest_sha256, train_labeled=tuple(train_labeled),
                            train_unlabeled=tuple(train_unlabeled), val_interpolation=tuple(val_interp),
                            val_extrapolation=tuple(val_extrap), excluded_buffer=tuple(sorted(buffer)),
                            frame_metadata=frames, sha256=sha)
    return split, groups, duplicates


def view_dir(cam):
    R = cam.world_to_camera_raw[:3, :3].double()
    return (R.T @ torch.tensor([0.0, 0.0, 1.0], dtype=torch.float64)).numpy()


def near_rule(points_norm: np.ndarray, cams_norm: dict, ids) -> dict:
    q01 = {}
    for fid in ids:
        c = cams_norm[fid]
        w2c = c.world_to_camera.double().numpy()
        pc = points_norm @ w2c[:3, :3].T + w2c[:3, 3]
        K = c.K.double().numpy()
        z = pc[:, 2]
        f = z > 1e-9
        u = K[0, 0] * pc[f, 0] / z[f] + K[0, 2]
        v = K[1, 1] * pc[f, 1] / z[f] + K[1, 2]
        inside = (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        if inside.any():
            q01[fid] = float(np.quantile(z[f][inside], 0.01))
    vals = np.array(list(q01.values()))
    return {"rule_p05_of_q01": float(np.percentile(vals, 5)), "n_cameras": int(len(vals)),
            "q01_min": float(vals.min()), "q01_median": float(np.median(vals))}


def near_rule_observed(points_norm, point_ids, cams_norm, ids, tracks) -> dict:
    """Variant of the rule with only the points whose track has an observation in that camera (no other visibility
    test): the paper's implementation uses every accepted point that projects inside the image."""
    by_frame = {}
    for pid, obs in tracks.items():
        for f, _x, _y in obs:
            by_frame.setdefault(f, set()).add(pid)
    q01 = []
    for fid in ids:
        keep = np.isin(point_ids, list(by_frame.get(fid, ())))
        c = cams_norm[fid]
        w2c = c.world_to_camera.double().numpy()
        pc = points_norm[keep] @ w2c[:3, :3].T + w2c[:3, 3]
        K = c.K.double().numpy()
        z = pc[:, 2]; f = z > 1e-9
        u = K[0, 0] * pc[f, 0] / z[f] + K[0, 2]; v = K[1, 1] * pc[f, 1] / z[f] + K[1, 2]
        inside = (u >= 0) & (u < c.width) & (v >= 0) & (v < c.height)
        if inside.any():
            q01.append(float(np.quantile(z[f][inside], 0.01)))
    return {"rule_p05_of_q01_observed_tracks": float(np.percentile(q01, 5)), "n_cameras": len(q01)}


def nearest_train(cams: dict, held, train, unit_scale: float) -> dict:
    tc = np.stack([camera_center(cams[t], raw=True).double().numpy() for t in train])
    td = np.stack([view_dir(cams[t]) for t in train])
    dist, ang, per = [], [], {}
    for h in held:
        c = camera_center(cams[h], raw=True).double().numpy()
        d = np.linalg.norm(tc - c, axis=1)
        j = int(d.argmin())
        a = float(np.degrees(np.arccos(np.clip(td[j] @ view_dir(cams[h]), -1, 1))))
        dist.append(d[j] * unit_scale); ang.append(a)
        per[str(h)] = {"nearest_train": int(train[j]), "distance_first_split_units": float(d[j] * unit_scale), "angle_deg": a}
    return {"median_distance_first_split_units": float(np.median(dist)), "median_angle_deg": float(np.median(ang)),
            "max_distance_first_split_units": float(np.max(dist)), "per_view": per}


def class_totals(split, ids, names):
    tot = {n: 0 for n in names.values()}
    for fid in ids:
        for k, v in (split.frame_metadata[str(fid)]["class_pixels"] or {}).items():
            tot[names[int(k)]] += int(v)
    return tot


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--dataset-config", type=Path, default=REPO / "configs/dataset/icshm2026.yaml")
    ap.add_argument("--first-split", type=Path, default=REPO / "splits/stage1_primary.json")
    ap.add_argument("--output-split", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--report", type=Path, required=True)
    ap.add_argument("--first-frame", type=int, default=158)
    ap.add_argument("--drop-near-duplicates", action="store_true",
                    help="training frames that duplicate a held-out photograph go to the buffer")
    ap.add_argument("--last-frame", type=int, default=400)
    ap.add_argument("--skip-first-split-check", action="store_true")
    a = ap.parse_args()
    t0 = time.time()
    cfg = resolve_config(load_config(a.dataset_config, DatasetConfig))
    ds = load_dataset(cfg)
    old = load_split(a.first_split, expected_manifest_sha256=ds.manifest.sha256)
    split, groups, duplicates = make_second_split(ds, cfg, ds.manifest.sha256, a.first_frame, a.last_frame,
                                             drop_duplicates=a.drop_near_duplicates)
    print(f"near duplicates moved to the buffer: {duplicates}", flush=True)
    issues = validate_split(split, cfg)
    write_split(split, a.output_split)
    loaded = load_split(a.output_split, expected_manifest_sha256=ds.manifest.sha256)
    assert loaded.sha256 == split.sha256
    print(f"second split written {a.output_split} sha {split.sha256[:12]} issues {issues}", flush=True)

    allc = ds.cameras.cameras
    names = {v: k for k, v in cfg.classes.items()}
    labeled_range = [f for f in ds.labeled_frame_ids if a.first_frame <= f <= a.last_frame]
    old_held = sorted(set(old.val_interpolation) | set(old.val_extrapolation))
    sets = {}
    tracks = read_tracks(Path(cfg.root) / cfg.colmap_dir / "images.txt")
    tr_old = normalize_scene(allc)
    for name, sp, train_only in (("second", split, True), ("first", old, False)):
        if name == "first" and a.skip_first_split_check:
            continue
        train = sorted(list(sp.train_labeled) + list(sp.train_unlabeled))
        cams_init = {f: allc[f] for f in train} if train_only else allc
        tr = normalize_scene(cams_init)
        t1 = time.time()
        cloud = triangulate_tracks(tracks, CameraSet(cameras=cams_init, intrinsics=ds.cameras.intrinsics),
                                   cfg.initialization, max_tracks=None)
        print(f"{name}: {len(cloud.points)} points in {time.time() - t1:.0f} s, rejections {cloud.rejection_counts}", flush=True)
        pts = transform_points(cloud.points, tr).double().numpy()
        cams_norm = {f: apply_scene_transform(c, tr) for f, c in allc.items()}
        rule = near_rule(pts, cams_norm, train)
        scale_ratio = tr_old.scale / tr.scale          # = r90_new / r90_old (world units)
        a.work_dir.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(a.work_dir / f"init_points_{name}.npz", points_normalised=pts.astype(np.float32),
                            point3d_ids=cloud.point3d_ids.numpy(), center=tr.center.double().numpy(), scale=tr.scale)
        sets[name] = {
            "split_sha256": sp.sha256,
            "counts": {k: len(getattr(sp, k)) for k in ("train_labeled", "train_unlabeled", "val_interpolation",
                                                       "val_extrapolation", "excluded_buffer")},
            "val_interpolation": list(sp.val_interpolation), "val_extrapolation": list(sp.val_extrapolation),
            "excluded_buffer": list(sp.excluded_buffer),
            "initialisation_cameras": "split training cameras only" if train_only else "all 400 cameras (as the paper)",
            "num_initial_points": int(len(cloud.points)), "rejection_counts": cloud.rejection_counts,
            "normalisation": {"center_world": tr.center.double().tolist(), "scale": float(tr.scale),
                              "r90_world": float(1.0 / tr.scale), "r90_ratio_to_first_split": float(scale_ratio)},
            "near_rule_own_units": rule, "near_rule_in_first_split_units": rule["rule_p05_of_q01"] * scale_ratio,
            "near_rule_observed_tracks_own_units": near_rule_observed(pts, cloud.point3d_ids.numpy(), cams_norm, train, tracks),
            "paper_0.2_in_own_units": 0.2 / scale_ratio,
            "held_out_acquisition_groups": {s: {str(g): sum(1 for f in getattr(sp, s) if sp.frame_metadata[str(f)]["acquisition_group"] == g)
                                                for g in sorted({sp.frame_metadata[str(f)]["acquisition_group"] for f in getattr(sp, s)})}
                                            for s in ("val_interpolation", "val_extrapolation")},
            "near_duplicate_scan": duplicate_scan(ds, sorted(set(sp.val_interpolation) | set(sp.val_extrapolation)), train,
                                                  tracks=tracks),
            "class_pixels": {s: class_totals(sp, getattr(sp, s), names) for s in ("val_interpolation", "val_extrapolation")},
            "nearest_train_camera": {s: nearest_train(allc, list(getattr(sp, s)), train, tr_old.scale)
                                     for s in ("val_interpolation", "val_extrapolation")},
        }
    report = {"first_frame": a.first_frame, "last_frame": a.last_frame,
              "labelled_frames_in_range": len(labeled_range), "labelled_frame_ids_in_range": labeled_range,
              "frames_in_range": len([f for f in allc if a.first_frame <= f <= a.last_frame]),
              "first_split_held_out_frame_range": [min(old_held), max(old_held)],
              "acquisition_groups": [[g[0], g[-1], len(g)] for g in groups],
              "near_duplicates_moved_to_buffer": duplicates,
              "validation_issues": issues, "split_path": str(a.output_split), "split_sha256": split.sha256,
              "distances_in": "normalised units of the first split (1 = p90 camera radius over all 400 cameras)",
              "sets": sets, "seconds": round(time.time() - t0)}
    a.report.parent.mkdir(parents=True, exist_ok=True)
    a.report.write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "sets"}, indent=1)[:3000])
    for n, s in sets.items():
        print(n, {k: s[k] for k in ("counts", "num_initial_points", "near_rule_in_first_split_units")},
              s["normalisation"], s["near_rule_own_units"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
