"""Project/unproject and SIMPLE_RADIAL <-> pinhole remapping.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.6. Validity is
returned per item, never hidden by silent clipping.
"""

from dataclasses import dataclass

import torch

from icshm.geometry.cameras import Camera


class ProjectionError(ValueError):
    pass


@dataclass(frozen=True)
class Projection:
    pixels: torch.Tensor  # [N, 2]
    depth: torch.Tensor  # [N]
    valid: torch.Tensor  # [N] bool


@dataclass(frozen=True)
class Remap:
    sample_x: torch.Tensor  # [H, W] source-image pixel x to sample (bilinear)
    sample_y: torch.Tensor  # [H, W] source-image pixel y to sample (bilinear)
    valid: torch.Tensor  # [H, W] bool, sample lies inside the source image
    K_new: torch.Tensor  # [3, 3] pinhole K used for the output (pre-distortion)


def _w2c(camera: Camera) -> torch.Tensor:
    return camera.world_to_camera if camera.world_to_camera is not None else camera.world_to_camera_raw


def _k1(camera: Camera) -> float:
    return camera.distortion[0] if camera.distortion else 0.0


def project(points_world: torch.Tensor, camera: Camera, distorted: bool = True) -> Projection:
    w2c = _w2c(camera)
    R, t = w2c[:3, :3], w2c[:3, 3]
    x_cam = points_world @ R.T + t

    depth = x_cam[:, 2]
    positive_depth = depth > 1e-9
    safe_depth = torch.where(positive_depth, depth, torch.ones_like(depth))
    x_n = x_cam[:, 0] / safe_depth
    y_n = x_cam[:, 1] / safe_depth

    if distorted:
        k1 = _k1(camera)
        r2 = x_n * x_n + y_n * y_n
        factor = 1.0 + k1 * r2
        x_n, y_n = x_n * factor, y_n * factor

    fx, fy, cx, cy = camera.K_raw[0, 0], camera.K_raw[1, 1], camera.K_raw[0, 2], camera.K_raw[1, 2]
    u = fx * x_n + cx
    v = fy * y_n + cy
    pixels = torch.stack([u, v], dim=1)

    in_bounds = (u >= 0) & (u <= camera.width - 1) & (v >= 0) & (v <= camera.height - 1)
    finite = torch.isfinite(pixels).all(dim=1)
    valid = positive_depth & in_bounds & finite
    return Projection(pixels=pixels, depth=depth, valid=valid)


def unproject(pixels: torch.Tensor, depth: torch.Tensor, camera: Camera, distorted: bool = True) -> torch.Tensor:
    fx, fy, cx, cy = camera.K_raw[0, 0], camera.K_raw[1, 1], camera.K_raw[0, 2], camera.K_raw[1, 2]
    x_d = (pixels[:, 0] - cx) / fx
    y_d = (pixels[:, 1] - cy) / fy

    if distorted:
        k1 = _k1(camera)
        x_u, y_u = x_d.clone(), y_d.clone()
        for _ in range(10):  # fixed-point inversion of x_d = x_u*(1+k1*r_u^2)
            r2 = x_u * x_u + y_u * y_u
            factor = 1.0 + k1 * r2
            x_u = x_d / factor
            y_u = y_d / factor
    else:
        x_u, y_u = x_d, y_d

    x_cam = torch.stack([x_u * depth, y_u * depth, depth], dim=1)
    w2c = _w2c(camera)
    R, t = w2c[:3, :3], w2c[:3, 3]
    return (x_cam - t) @ R  # R^T @ (x_cam - t), rows-as-points form


def build_pinhole_remap(camera: Camera, out_size: tuple) -> Remap:
    """Forward-distort a pinhole output grid to find where to sample the raw image.

    No root-finding is needed here: for each undistorted output pixel we apply the
    *forward* SIMPLE_RADIAL model to get the corresponding raw (distorted) source
    pixel directly, matching a standard undistortion remap.
    """
    out_h, out_w = out_size
    fx, fy, cx, cy = camera.K_raw[0, 0], camera.K_raw[1, 1], camera.K_raw[0, 2], camera.K_raw[1, 2]
    k1 = _k1(camera)

    vs, us = torch.meshgrid(
        torch.arange(out_h, dtype=torch.float64),
        torch.arange(out_w, dtype=torch.float64),
        indexing="ij",
    )
    x_u = (us - cx) / fx
    y_u = (vs - cy) / fy
    r2 = x_u * x_u + y_u * y_u
    factor = 1.0 + k1 * r2
    x_d, y_d = x_u * factor, y_u * factor

    sample_x = fx * x_d + cx
    sample_y = fy * y_d + cy
    valid = (
        (sample_x >= 0)
        & (sample_x <= camera.width - 1)
        & (sample_y >= 0)
        & (sample_y <= camera.height - 1)
        & torch.isfinite(sample_x)
        & torch.isfinite(sample_y)
    )
    return Remap(sample_x=sample_x, sample_y=sample_y, valid=valid, K_new=camera.K_raw.clone())
