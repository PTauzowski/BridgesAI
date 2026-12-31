"""Frozen RGB/semantic losses.

Implements docs/STAGE1_EXPERIMENTAL_PROTOCOL_LOCK.md section 8. Pure PyTorch
tensor math with no `gsplat`/model dependency (spec section 6.12) -- fully
usable and unit-testable before a GPU-trained model exists.
"""

from dataclasses import dataclass
from typing import Optional

import torch

from icshm.utils.image import gaussian_ssim_map


@dataclass(frozen=True)
class LossResult:
    value: torch.Tensor
    components: dict


def rgb_loss(
    pred: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    l1_weight: float = 0.8,
    dssim_weight: float = 0.2,
    ssim_window: int = 11,
    ssim_sigma: float = 1.5,
) -> LossResult:
    """Protocol Lock section 8.1: 0.8*masked-L1 + 0.2*(1-SSIM). pred/target: [3,H,W] in [0,1]; valid: [H,W] bool."""
    if valid.sum() == 0:
        raise ValueError("rgb_loss: no valid pixels")
    valid_f = valid.to(pred.dtype)
    matched_pred = torch.where(valid, pred, target)  # invalid pixels identical in both -> contribute 0 to both terms

    l1 = (valid_f.unsqueeze(0) * (matched_pred - target).abs()).sum() / (3 * valid_f.sum())

    ssim_map = gaussian_ssim_map(matched_pred, target, window=ssim_window, sigma=ssim_sigma, data_range=1.0)
    ssim_value = (ssim_map * valid_f).sum() / valid_f.sum()
    dssim = 1 - ssim_value

    total = l1_weight * l1 + dssim_weight * dssim
    return LossResult(value=total, components={"l1": l1.detach(), "ssim": ssim_value.detach(), "dssim": dssim.detach()})


def semantic_loss(
    log_probs: torch.Tensor,
    target: torch.Tensor,
    valid: torch.Tensor,
    mode: str = "ce",
    class_weights: Optional[torch.Tensor] = None,
    focal_gamma: float = 2.0,
) -> LossResult:
    """Protocol Lock section 8.2: CE / weighted CE / weighted focal.

    log_probs: [K,H,W] log-probabilities (already log(p_pixel), K=5).
    target: [H,W] int64 in [0,K-1]. valid: [H,W] bool.
    """
    if mode not in ("ce", "weighted_ce", "weighted_focal"):
        raise ValueError(f"unknown semantic loss mode {mode!r}")
    if valid.sum() == 0:
        raise ValueError("semantic_loss: no valid pixels")

    num_classes = log_probs.shape[0]
    valid_targets = target[valid]
    if valid_targets.numel() and (valid_targets.min() < 0 or valid_targets.max() > num_classes - 1):
        raise ValueError(f"semantic_loss: target contains class id outside [0, {num_classes - 1}]")

    gathered_log_p = log_probs.gather(0, target.clamp(0, num_classes - 1).unsqueeze(0)).squeeze(0)  # [H,W]
    nll = -gathered_log_p

    if mode == "ce":
        weight_map = torch.ones_like(nll)
    else:
        if class_weights is None:
            raise ValueError(f"{mode} requires class_weights")
        weight_map = class_weights[target.clamp(0, num_classes - 1)]

    if mode == "weighted_focal":
        p = gathered_log_p.exp()
        nll = nll * (1 - p).clamp(min=0) ** focal_gamma

    valid_f = valid.to(nll.dtype)
    z = (valid_f * weight_map).sum()
    if z <= 0:
        raise ValueError("semantic_loss: normalization Z is zero")
    loss = (valid_f * weight_map * nll).sum() / z
    return LossResult(value=loss, components={"Z": z.detach()})


def compute_class_weights(
    train_masks: list, num_classes: int = 5, epsilon: float = 1e-8, clip_min: float = 0.25, clip_max: float = 4.0
) -> torch.Tensor:
    """Protocol Lock section 8.2: w_c = 1/sqrt(max(f_c,eps)); normalize mean to 1; clip; renormalize once.

    train_masks: [H,W] int64 tensors from TRAINING labels only (background included).
    """
    counts = torch.zeros(num_classes, dtype=torch.float64)
    total = 0
    for mask in train_masks:
        for c in range(num_classes):
            counts[c] += (mask == c).sum().item()
        total += mask.numel()
    if total == 0:
        raise ValueError("compute_class_weights: no training pixels supplied")

    freq = counts / total
    raw_weights = 1.0 / torch.sqrt(torch.clamp(freq, min=epsilon))
    normalized = raw_weights / raw_weights.mean()
    clipped = normalized.clamp(clip_min, clip_max)
    return clipped / clipped.mean()
