"""RGB forward semantics, no training logic.

Implements the RGB-only subset of docs/STAGE1_IMPLEMENTATION_SPEC.md section
6.11 needed for the Reference Baseline (PR3). The semantic pass (M0) is out
of scope here and added in a later PR.
"""

from dataclasses import dataclass
from typing import Optional

import torch

from icshm.model.backend import rasterize_rgb


@dataclass(frozen=True)
class RenderOutput:
    rgb: torch.Tensor  # [3, H, W]
    alpha: torch.Tensor  # [H, W]
    backend_info: dict


def active_sh_degree(step_index: int, sh_degree_max: int, sh_degree_interval: int) -> int:
    """Protocol Lock section 8: `min(sh_degree_max, floor(step_index / sh_degree_interval))`."""
    return min(sh_degree_max, step_index // sh_degree_interval)


def render(model, camera, backend_cfg, sh_degree_active: int, tile_size: int = 16, channel_chunk: int = 32) -> RenderOutput:
    render_pass = rasterize_rgb(
        model, camera, backend_cfg, sh_degree_active=sh_degree_active, tile_size=tile_size, channel_chunk=channel_chunk,
    )
    rgb_chw = render_pass.rgb.permute(2, 0, 1)  # [H,W,3] -> [3,H,W]
    alpha_hw = render_pass.alpha.squeeze(-1)  # [H,W,1] -> [H,W]
    return RenderOutput(rgb=rgb_chw, alpha=alpha_hw, backend_info=render_pass.info)
