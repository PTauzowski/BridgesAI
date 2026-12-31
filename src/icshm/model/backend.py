"""Isolates all `gsplat` API calls and tensor-layout conventions.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.9. `gsplat` is
imported LAZILY inside `rasterize_rgb` (not at module import time) so this
module -- and anything that imports it -- can still be collected by pytest on
a CPU-only machine without `gsplat` installed; only actually calling
`rasterize_rgb` requires it. Signature verified 2026-07-27 against the real
`gsplat==1.5.3` wheel (see docs/PR3_REFERENCE_BASELINE_REPORT.md), not from
memory.
"""

from dataclasses import dataclass

import torch


class BackendError(RuntimeError):
    """gsplat unavailable/version mismatch, wrong shapes/device/dtype, or OOM.

    Wraps the underlying error with actionable context but preserves the
    original traceback (spec section 6.9 failure-mode contract).
    """


@dataclass(frozen=True)
class RenderPass:
    rgb: torch.Tensor  # [H, W, 3], unclamped
    alpha: torch.Tensor  # [H, W, 1]
    info: dict  # raw gsplat meta: means2d (with .grad/.absgrad after backward), radii, gaussian_ids, width, height, n_cameras, ...


def rasterize_rgb(model, camera, cfg, sh_degree_active: int, tile_size: int = 16, channel_chunk: int = 32) -> RenderPass:
    """model: icshm.model.gaussian_model.GaussianModel.
    camera: icshm.geometry.cameras.Camera with `world_to_camera` set (scene-normalized;
        see geometry.cameras.apply_scene_transform -- NOT `world_to_camera_raw`).
    cfg: icshm.utils.config.BackendConfig.
    sh_degree_active: current step's active SH degree (spec section 8's ramp:
        `min(sh_degree_max, floor(step_index / sh_degree_interval))`), NOT the
        model's max degree -- controls how many SH bands `gsplat` activates
        this call without touching the underlying coefficient tensors.
    tile_size, channel_chunk: PERFORMANCE-only knobs (gsplat defaults 16/32);
        selected by icshm.training.autotune, never by scientific config --
        see docs/PR3_REFERENCE_BASELINE_REPORT.md.
    """
    if camera.world_to_camera is None:
        raise BackendError(
            "camera.world_to_camera is unset; call geometry.cameras.apply_scene_transform "
            "before rendering (gsplat operates in the normalized scene, not raw COLMAP world coordinates)."
        )

    try:
        import gsplat
    except ImportError as exc:
        raise BackendError(
            "gsplat is not installed/importable. This is expected on a machine with no "
            "CUDA GPU (see docs/PROJECT_READINESS_1_REPORT.md); gsplat must run on the "
            "production A6000 workstation (docs/PR3_REFERENCE_BASELINE_REPORT.md)."
        ) from exc

    device = model.means.device
    viewmat = camera.world_to_camera.to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, 4, 4]
    K = camera.K_raw.to(device=device, dtype=torch.float32).unsqueeze(0)  # [1, 3, 3]

    try:
        render, alpha, info = gsplat.rasterization(
            means=model.means,
            quats=model.quats,
            scales=model.activated_scales(),
            opacities=model.activated_opacities(),
            colors=model.colors(),
            viewmats=viewmat,
            Ks=K,
            width=camera.width,
            height=camera.height,
            near_plane=cfg.near_plane,
            far_plane=cfg.far_plane,
            radius_clip=cfg.radius_clip_px,
            eps2d=cfg.eps2d,
            sh_degree=sh_degree_active,
            packed=cfg.packed,
            tile_size=tile_size,
            channel_chunk=channel_chunk,
            render_mode="RGB",
            rasterize_mode=cfg.rasterize_mode,
        )
    except RuntimeError as exc:
        raise BackendError(f"gsplat.rasterization failed (shape/device/OOM?): {exc}") from exc

    # Keep the rasterization layout choice attached to the exact `info` object
    # consumed by gsplat's strategy. DefaultStrategy receives `packed` as a
    # separate argument, so without this project-owned marker a disagreement
    # between the forward and strategy calls cannot be diagnosed from a failed
    # run. The reserved key is ignored by gsplat.
    info["_icshm_rasterization_packed"] = bool(cfg.packed)
    return RenderPass(rgb=render[0], alpha=alpha[0], info=info)
