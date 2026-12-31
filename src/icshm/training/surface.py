"""Optional surface (2DGS surfel) mode for the RGB trainer.

Turns the Gaussians into 2D surfels, rendered with `gsplat.rasterization_2dgs`, and adds
the two 2DGS geometry regularisers (Huang et al., SIGGRAPH 2024):

- **depth distortion**: concentrates the blending weights along each ray. It uses gsplat's
  L1 variant (`render_distort`), which differs in scale from the paper's L2 form, so its
  weight is not the paper's 1000.
- **normal consistency**: 1 - <rendered surfel normal, normal from the rendered depth>,
  with the depth normal weighted by the detached alpha (as in the gsplat 2DGS example).

Defaults follow the gsplat 2DGS example (distortion 1e-2 from step 3000, normal 5e-2 from
step 7000; median depth for the depth normal). When the trainer gets `surface=None`, none of
this code runs and the frozen 3DGS path is untouched.

`gsplat` is imported lazily, so this module imports on a CPU-only machine.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
from typing import Optional

import torch

from icshm.model.backend import BackendError

DEPTH_MODES = ("median", "expected")
SURFEL_PACKED = False  # see rasterize_surfels


@dataclass(frozen=True)
class SurfaceConfig:
    distortion_weight: float = 1e-2
    distortion_from_step: int = 3000
    normal_weight: float = 5e-2
    normal_from_step: int = 7000
    depth_mode: str = "median"  # depth used for the depth normal (and, by convention, for meshing)

    def __post_init__(self):
        if self.depth_mode not in DEPTH_MODES:
            raise ValueError(f"depth_mode must be one of {DEPTH_MODES}, got {self.depth_mode!r}")
        if self.distortion_weight < 0 or self.normal_weight < 0:
            raise ValueError("surface loss weights must be >= 0")

    def as_record(self) -> dict:
        return {"mode": "2dgs_surfel", **asdict(self)}


@dataclass(frozen=True)
class SurfaceRenderOutput:
    rgb: torch.Tensor  # [3, H, W], unclamped
    alpha: torch.Tensor  # [H, W]
    depth: torch.Tensor  # [H, W] expected depth
    median_depth: torch.Tensor  # [H, W]
    normals: torch.Tensor  # [H, W, 3] rendered surfel normals, world frame
    normals_from_depth: torch.Tensor  # [H, W, 3] normals of the rendered depth, world frame
    distortion: torch.Tensor  # [H, W]
    backend_info: dict


def rasterize_surfels(model, camera, backend_cfg, sh_degree_active: Optional[int], *, distloss: bool,
                      depth_mode: str = "median", tile_size: int = 16, colors=None,
                      backgrounds=None) -> SurfaceRenderOutput:
    """One camera through `gsplat.rasterization_2dgs` (RGB + expected depth)."""
    if camera.world_to_camera is None:
        raise BackendError("camera.world_to_camera is unset; call geometry.cameras.apply_scene_transform first.")
    try:
        import gsplat
    except ImportError as exc:
        raise BackendError("gsplat is not installed/importable (no CUDA on this machine).") from exc

    device = model.means.device
    viewmat = camera.world_to_camera.to(device=device, dtype=torch.float32).unsqueeze(0)
    K = camera.K_raw.to(device=device, dtype=torch.float32).unsqueeze(0)
    try:
        colors_out, alphas, normals, normals_from_depth, distort, median, info = gsplat.rasterization_2dgs(
            means=model.means, quats=model.quats, scales=model.activated_scales(),
            opacities=model.activated_opacities(), colors=model.colors() if colors is None else colors,
            viewmats=viewmat, Ks=K, width=camera.width, height=camera.height,
            near_plane=backend_cfg.near_plane, far_plane=backend_cfg.far_plane,
            radius_clip=backend_cfg.radius_clip_px, eps2d=backend_cfg.eps2d,
            # gsplat 1.5.3 cannot combine packed=True with SH colours in rasterization_2dgs (the SH
            # coefficients are never gathered to [nnz]); surfels therefore always render unpacked.
            sh_degree=sh_degree_active, packed=SURFEL_PACKED, tile_size=tile_size,
            backgrounds=backgrounds, render_mode="RGB+ED", distloss=distloss, depth_mode=depth_mode,
        )
    except RuntimeError as exc:
        raise BackendError(f"gsplat.rasterization_2dgs failed (shape/device/OOM?): {exc}") from exc

    info["_icshm_rasterization_packed"] = SURFEL_PACKED
    info["_icshm_surfel"] = True
    height, width = camera.height, camera.width
    return SurfaceRenderOutput(
        rgb=colors_out[0, ..., :-1].permute(2, 0, 1),
        alpha=alphas[0, ..., 0],
        depth=colors_out[0, ..., -1],
        median_depth=median[0, ..., 0],
        normals=normals[0],
        normals_from_depth=normals_from_depth.reshape(height, width, 3),
        distortion=distort[0, ..., 0],
        backend_info=info,
    )


def surface_loss_terms(output, config: SurfaceConfig, completed_step: int,
                       valid: Optional[torch.Tensor] = None) -> tuple[Optional[torch.Tensor], dict]:
    """(weighted sum or None, detached components). `valid` [H, W] bool restricts the means."""
    def masked_mean(values):
        if valid is None:
            return values.mean()
        weight = valid.to(values.dtype)
        return (values * weight).sum() / weight.sum().clamp_min(1.0)

    total, components = None, {}
    if config.distortion_weight > 0 and completed_step >= config.distortion_from_step:
        distortion = masked_mean(output.distortion)
        components["distortion"] = distortion.detach()
        total = config.distortion_weight * distortion
    if config.normal_weight > 0 and completed_step >= config.normal_from_step:
        depth_normals = output.normals_from_depth * output.alpha.detach()[..., None]
        normal_error = 1.0 - (output.normals * depth_normals).sum(dim=-1)
        normal = masked_mean(normal_error)
        components["normal"] = normal.detach()
        term = config.normal_weight * normal
        total = term if total is None else total + term
    return total, components


class SurfaceRegularizer:
    """What the trainer calls: render the surfels for a step and score their geometry."""

    key_for_gradient = "gradient_2dgs"  # gsplat's 2DGS densification gradient (DefaultStrategy)
    packed = SURFEL_PACKED  # the layout the strategy must assume for this renderer's info

    def __init__(self, config: SurfaceConfig):
        self.config = config

    def render(self, model, camera, backend_cfg, sh_degree_active, completed_step: int, tile_size: int = 16):
        distloss = self.config.distortion_weight > 0 and completed_step >= self.config.distortion_from_step
        return rasterize_surfels(model, camera, backend_cfg, sh_degree_active, distloss=distloss,
                                 depth_mode=self.config.depth_mode, tile_size=tile_size)

    def loss(self, output, completed_step: int, valid=None):
        return surface_loss_terms(output, self.config, completed_step, valid=valid)
