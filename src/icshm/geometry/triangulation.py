"""Sparse point-cloud initialization from COLMAP track IDs (no `points3D.txt`).

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.7 / section 3.4's
fallback path. PR1 scope: a correct but deliberately un-optimized triangulator
(closed-form linear ray intersection, Python-level loop per track) — see
docs/PROJECT_READINESS_1_REPORT.md for why full-scale runs use `max_tracks` to
stay tractable on this development machine; the frozen Reference Baseline
build (GPU machine) is expected to redo this at full scale or with a faster
implementation without changing the accepted-point criteria below.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Optional

import torch

from icshm.geometry.cameras import CameraSet, camera_center
from icshm.geometry.projection import project, unproject


@dataclass(frozen=True)
class SparsePointCloud:
    points: torch.Tensor  # [M, 3] world coordinates
    point3d_ids: torch.Tensor  # [M] int64
    num_observations: torch.Tensor  # [M] int64
    mean_reprojection_error: torch.Tensor  # [M] float64, pixels
    rejection_counts: dict  # reason -> count, all candidate tracks accounted for


def read_tracks(images_txt: Path) -> dict:
    """frame-level POINTS2D triplets from images.txt, grouped by POINT3D_ID (>=0 only)."""
    lines = [line for line in Path(images_txt).read_text().splitlines() if line.strip() and not line.startswith("#")]
    tracks: dict = {}
    for i in range(0, len(lines), 2):
        frame_id = int(lines[i].split()[0])
        obs_tokens = lines[i + 1].split()
        for j in range(0, len(obs_tokens), 3):
            x, y, pid = float(obs_tokens[j]), float(obs_tokens[j + 1]), int(float(obs_tokens[j + 2]))
            if pid < 0:
                continue
            tracks.setdefault(pid, []).append((frame_id, x, y))
    return tracks


def _triangulate_one(observations: list, cameras: dict) -> Optional[torch.Tensor]:
    """Closed-form least-squares intersection of unprojected rays (midpoint method)."""
    A = torch.zeros(3, 3, dtype=torch.float64)
    b = torch.zeros(3, dtype=torch.float64)
    for frame_id, x, y in observations:
        camera = cameras[frame_id]
        pixel = torch.tensor([[x, y]], dtype=torch.float64)
        far_point = unproject(pixel, torch.tensor([1.0], dtype=torch.float64), camera, distorted=True)[0]
        origin = camera_center(camera, raw=True)
        d = far_point - origin
        d_norm = d.norm()
        if d_norm < 1e-12:
            return None
        d = d / d_norm
        proj_mat = torch.eye(3, dtype=torch.float64) - torch.outer(d, d)
        A += proj_mat
        b += proj_mat @ origin
    try:
        point = torch.linalg.solve(A, b)
    except RuntimeError:
        return None
    if not torch.isfinite(point).all():
        return None
    return point


def triangulate_tracks(tracks: dict, cameras: CameraSet, cfg, max_tracks: Optional[int] = None) -> SparsePointCloud:
    """Implements spec section 3.4 fallback: triangulate, robustly filter, report rejections."""
    candidate_ids = sorted(tracks)
    if max_tracks is not None:
        candidate_ids = candidate_ids[:max_tracks]

    rejection_counts = {
        "too_few_views": 0,
        "solve_failed": 0,
        "low_ray_angle": 0,
        "low_positive_depth_fraction": 0,
        "high_reprojection_error": 0,
    }
    pending = []

    for pid in candidate_ids:
        obs = [(fid, x, y) for fid, x, y in tracks[pid] if fid in cameras.cameras]
        if len({o[0] for o in obs}) < cfg.min_track_views:
            rejection_counts["too_few_views"] += 1
            continue

        point = _triangulate_one(obs, cameras.cameras)
        if point is None:
            rejection_counts["solve_failed"] += 1
            continue

        directions = []
        for fid, _x, _y in obs:
            camera = cameras.cameras[fid]
            d = point - camera_center(camera, raw=True)
            directions.append(d / d.norm())
        max_angle_deg = 0.0
        for i in range(len(directions)):
            for j in range(i + 1, len(directions)):
                cos_angle = torch.clamp(directions[i] @ directions[j], -1.0, 1.0)
                max_angle_deg = max(max_angle_deg, torch.rad2deg(torch.arccos(cos_angle)).item())
        if max_angle_deg < cfg.min_ray_angle_deg:
            rejection_counts["low_ray_angle"] += 1
            continue

        points_batch = point.unsqueeze(0)
        errors, positive_count = [], 0
        for fid, x, y in obs:
            camera = cameras.cameras[fid]
            proj = project(points_batch, camera, distorted=True)
            if proj.depth[0].item() > 0:
                positive_count += 1
                dx = proj.pixels[0, 0].item() - x
                dy = proj.pixels[0, 1].item() - y
                errors.append((dx * dx + dy * dy) ** 0.5)
        if positive_count / len(obs) < cfg.min_positive_depth_fraction:
            rejection_counts["low_positive_depth_fraction"] += 1
            continue

        mean_error = sum(errors) / len(errors) if errors else float("inf")
        pending.append((pid, point, len(obs), mean_error))

    median_error = torch.tensor([p[3] for p in pending]).median().item() if pending else 0.0
    threshold = max(cfg.reprojection_threshold.floor_px, cfg.reprojection_threshold.median_multiplier * median_error)

    accepted_ids, accepted_points, accepted_counts, accepted_errors = [], [], [], []
    for pid, point, n_obs, mean_error in pending:
        if mean_error > threshold:
            rejection_counts["high_reprojection_error"] += 1
            continue
        accepted_ids.append(pid)
        accepted_points.append(point)
        accepted_counts.append(n_obs)
        accepted_errors.append(mean_error)

    points = torch.stack(accepted_points) if accepted_points else torch.zeros((0, 3), dtype=torch.float64)
    return SparsePointCloud(
        points=points,
        point3d_ids=torch.tensor(accepted_ids, dtype=torch.int64),
        num_observations=torch.tensor(accepted_counts, dtype=torch.int64),
        mean_reprojection_error=torch.tensor(accepted_errors, dtype=torch.float64),
        rejection_counts=rejection_counts,
    )
