"""Image conversion, deterministic palettes, atomic writes, and shared SSIM.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.20. `gaussian_ssim_map`
is shared by training/losses.py and evaluation/metrics.py so both use the
exact same 11x11/sigma-1.5 Gaussian-window definition (Protocol Lock section
10), rather than duplicating the formula.
"""

from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

DETERMINISTIC_PALETTE = {
    0: (0, 0, 0),
    1: (0, 114, 178),
    2: (230, 159, 0),
    3: (0, 158, 115),
    4: (204, 121, 167),
}


def to_float_rgb(image) -> torch.Tensor:
    """[H,W,3] array (uint8 or float) -> [3,H,W] float32 tensor in [0,1]."""
    arr = np.asarray(image)
    if arr.dtype == np.uint8:
        arr = arr.astype(np.float32) / 255.0
    else:
        arr = arr.astype(np.float32)
    return torch.from_numpy(np.ascontiguousarray(arr.transpose(2, 0, 1)))


def gaussian_ssim_map(pred: torch.Tensor, target: torch.Tensor, window: int = 11, sigma: float = 1.5, data_range: float = 1.0) -> torch.Tensor:
    """pred, target: [C,H,W]. Returns the per-pixel SSIM map averaged over channels, [H,W]."""
    channels = pred.shape[0]
    coords = torch.arange(window, dtype=pred.dtype, device=pred.device) - (window - 1) / 2
    g = torch.exp(-(coords**2) / (2 * sigma**2))
    g = g / g.sum()
    kernel = torch.outer(g, g).expand(channels, 1, window, window)
    pad = window // 2

    def blur(x):
        return F.conv2d(x.unsqueeze(0), kernel, padding=pad, groups=channels).squeeze(0)

    mu_x, mu_y = blur(pred), blur(target)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = blur(pred * pred) - mu_x2
    sigma_y2 = blur(target * target) - mu_y2
    sigma_xy = blur(pred * target) - mu_xy

    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim_map = ((2 * mu_xy + c1) * (2 * sigma_xy + c2)) / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    return ssim_map.mean(dim=0)


def masked_gaussian_ssim(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    window: int = 11,
    sigma: float = 1.5,
    data_range: float = 1.0,
) -> float:
    """Protocol-locked SSIM over centers with fully valid window support.

    The calculation is restricted to the tight valid-pixel rectangle, applies
    no convolution padding, and excludes every window center whose declared
    support intersects an invalid pixel. Invalid pixels inside the rectangle
    are matched between prediction and target before local statistics are
    formed. This is evaluation behavior; training continues to use
    :func:`gaussian_ssim_map` unchanged.
    """
    if pred.shape != target.shape or pred.ndim != 3:
        raise ValueError("masked_gaussian_ssim expects matching [C,H,W] tensors")
    if valid.shape != pred.shape[-2:] or valid.dtype is not torch.bool:
        raise ValueError("masked_gaussian_ssim expects a boolean [H,W] valid mask")
    if not bool(valid.any()):
        raise ValueError("masked_gaussian_ssim: no valid pixels")

    rows = torch.where(valid.any(dim=1))[0]
    cols = torch.where(valid.any(dim=0))[0]
    r0, r1 = int(rows.min()), int(rows.max()) + 1
    c0, c1 = int(cols.min()), int(cols.max()) + 1
    pred_crop = pred[:, r0:r1, c0:c1]
    target_crop = target[:, r0:r1, c0:c1]
    valid_crop = valid[r0:r1, c0:c1]
    if pred_crop.shape[-2] < window or pred_crop.shape[-1] < window:
        raise ValueError("masked_gaussian_ssim: valid rectangle is smaller than the SSIM window")

    matched_pred = torch.where(valid_crop.unsqueeze(0), pred_crop, target_crop)
    channels = pred.shape[0]
    coords = torch.arange(window, dtype=pred.dtype, device=pred.device) - (window - 1) / 2
    gaussian_1d = torch.exp(-(coords**2) / (2 * sigma**2))
    gaussian_1d = gaussian_1d / gaussian_1d.sum()
    kernel = torch.outer(gaussian_1d, gaussian_1d).expand(channels, 1, window, window)

    def blur_no_padding(value):
        return F.conv2d(value.unsqueeze(0), kernel, groups=channels).squeeze(0)

    mu_x = blur_no_padding(matched_pred)
    mu_y = blur_no_padding(target_crop)
    mu_x2, mu_y2, mu_xy = mu_x * mu_x, mu_y * mu_y, mu_x * mu_y
    sigma_x2 = blur_no_padding(matched_pred * matched_pred) - mu_x2
    sigma_y2 = blur_no_padding(target_crop * target_crop) - mu_y2
    sigma_xy = blur_no_padding(matched_pred * target_crop) - mu_xy
    c1, c2 = (0.01 * data_range) ** 2, (0.03 * data_range) ** 2
    ssim_map = (
        ((2 * mu_xy + c1) * (2 * sigma_xy + c2))
        / ((mu_x2 + mu_y2 + c1) * (sigma_x2 + sigma_y2 + c2))
    ).mean(dim=0)

    support_kernel = torch.ones(
        (1, 1, window, window), dtype=torch.float32, device=valid.device,
    )
    valid_support = F.conv2d(
        valid_crop.to(torch.float32).unsqueeze(0).unsqueeze(0), support_kernel,
    ).squeeze(0).squeeze(0) == float(window * window)
    if not bool(valid_support.any()):
        raise ValueError("masked_gaussian_ssim: no window center has fully valid support")
    return float(ssim_map[valid_support].mean().item())


def semantic_to_palette(ids: torch.Tensor, palette: dict = None) -> Image.Image:
    """[H,W] int tensor of class ids -> RGB PIL image via a deterministic palette."""
    palette = palette or DETERMINISTIC_PALETTE
    ids_np = ids.detach().cpu().numpy()
    present = set(np.unique(ids_np).tolist())
    missing = present - set(palette)
    if missing:
        raise ValueError(f"semantic_to_palette: class id(s) {missing} absent from palette")
    out = np.zeros((*ids_np.shape, 3), dtype=np.uint8)
    for class_id, color in palette.items():
        out[ids_np == class_id] = color
    return Image.fromarray(out, mode="RGB")


def write_png_atomic(path: Path, array: np.ndarray) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp.png")
    Image.fromarray(array).save(tmp)
    tmp.replace(path)


def error_colormap(values: torch.Tensor, limits: tuple = None) -> Image.Image:
    """[H,W] float tensor -> RGB heatmap (blue=low, red=high); no matplotlib dependency."""
    values_np = values.detach().cpu().float().numpy()
    lo, hi = limits if limits is not None else (float(values_np.min()), float(values_np.max()))
    span = max(hi - lo, 1e-12)
    normalized = np.clip((values_np - lo) / span, 0.0, 1.0)
    out = np.zeros((*normalized.shape, 3), dtype=np.uint8)
    out[..., 0] = (normalized * 255).astype(np.uint8)
    out[..., 2] = ((1 - normalized) * 255).astype(np.uint8)
    return Image.fromarray(out, mode="RGB")
