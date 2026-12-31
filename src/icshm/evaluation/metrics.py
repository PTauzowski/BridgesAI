"""Pure RGB and semantic metric implementations with explicit aggregation.

Implements docs/STAGE1_IMPLEMENTATION_SPEC.md section 6.14 and
docs/STAGE1_EXPERIMENTAL_PROTOCOL_LOCK.md sections 6-7, 10. An undefined
ratio is returned as `None` (missing), never silently zero or one.
"""

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np
import torch
from scipy.ndimage import binary_erosion, distance_transform_edt

from icshm.utils.image import gaussian_ssim_map, masked_gaussian_ssim  # noqa: F401 (re-exported for evaluator convenience)

_LPIPS_MODELS: dict = {}


def _lpips_model(net: str, device: torch.device):
    cache_key = (net, str(device))
    if cache_key not in _LPIPS_MODELS:
        import lpips as lpips_lib

        model = lpips_lib.LPIPS(net=net).to(device)
        model.eval()
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        _LPIPS_MODELS[cache_key] = model
    return _LPIPS_MODELS[cache_key]


@dataclass(frozen=True)
class RGBMetrics:
    psnr: float  # inf allowed for zero MSE, per Protocol Lock section 7.5
    ssim: float
    lpips_alex: float
    lpips_vgg: Optional[float]


def rgb_metrics(pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor, compute_vgg_lpips: bool = False) -> RGBMetrics:
    """pred, target: [3,H,W] float in [0,1]; valid: [H,W] bool. Invalid pixels excluded from PSNR/SSIM;
    LPIPS uses the tight valid bounding rectangle with invalid pixels inside it matched to target (spec section 10)."""
    if valid.sum() == 0:
        raise ValueError("rgb_metrics: no valid pixels")

    diff2 = (pred - target) ** 2
    valid3 = valid.unsqueeze(0).expand_as(pred)
    mse = diff2[valid3].mean().item()
    psnr = float("inf") if mse == 0 else 10 * math.log10(1.0 / mse)

    matched_pred = torch.where(valid.unsqueeze(0), pred, target)
    ssim_value = masked_gaussian_ssim(
        pred, target, valid, window=11, sigma=1.5, data_range=1.0,
    )

    rows = torch.where(valid.any(dim=1))[0]
    cols = torch.where(valid.any(dim=0))[0]
    r0, r1 = rows.min().item(), rows.max().item() + 1
    c0, c1 = cols.min().item(), cols.max().item() + 1
    pred_crop = matched_pred[:, r0:r1, c0:c1].clamp(0, 1)
    target_crop = target[:, r0:r1, c0:c1].clamp(0, 1)
    pred_lpips = (pred_crop * 2 - 1).unsqueeze(0).float()
    target_lpips = (target_crop * 2 - 1).unsqueeze(0).float()
    with torch.no_grad():
        lpips_alex = _lpips_model("alex", pred_lpips.device)(pred_lpips, target_lpips).item()
    lpips_vgg = None
    if compute_vgg_lpips:
        with torch.no_grad():
            lpips_vgg = _lpips_model("vgg", pred_lpips.device)(pred_lpips, target_lpips).item()

    return RGBMetrics(psnr=psnr, ssim=ssim_value, lpips_alex=lpips_alex, lpips_vgg=lpips_vgg)


def update_confusion(conf: torch.Tensor, pred: torch.Tensor, target: torch.Tensor, valid: torch.Tensor) -> torch.Tensor:
    """conf: [K,K] int64, rows=ground truth, cols=predicted; accumulated in place and returned."""
    num_classes = conf.shape[0]
    gt = target[valid].reshape(-1).to(torch.int64)
    pr = pred[valid].reshape(-1).to(torch.int64)
    index = gt * num_classes + pr
    binc = torch.bincount(index, minlength=num_classes * num_classes)
    conf += binc.reshape(num_classes, num_classes)
    return conf


@dataclass(frozen=True)
class SemanticMetrics:
    per_class_iou: dict  # str(class_id) -> float | None
    per_class_precision: dict
    per_class_recall: dict
    structural_miou: Optional[float]  # mean IoU over IDs 1-4, excluding undefined classes
    five_class_miou: Optional[float]


def semantic_metrics(conf: torch.Tensor, structural_ids: tuple = (1, 2, 3, 4)) -> SemanticMetrics:
    num_classes = conf.shape[0]
    conf = conf.to(torch.float64)
    iou, precision, recall = {}, {}, {}
    for c in range(num_classes):
        tp = conf[c, c]
        fp = conf[:, c].sum() - tp
        fn = conf[c, :].sum() - tp
        iou[str(c)] = (tp / (tp + fp + fn)).item() if (tp + fp + fn) > 0 else None
        precision[str(c)] = (tp / (tp + fp)).item() if (tp + fp) > 0 else None
        recall[str(c)] = (tp / (tp + fn)).item() if (tp + fn) > 0 else None

    def mean_defined(ids) -> Optional[float]:
        values = [iou[str(c)] for c in ids if iou[str(c)] is not None]
        return sum(values) / len(values) if values else None

    return SemanticMetrics(
        per_class_iou=iou,
        per_class_precision=precision,
        per_class_recall=recall,
        structural_miou=mean_defined(structural_ids),
        five_class_miou=mean_defined(range(num_classes)),
    )


def _extract_boundary(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return mask
    eroded = binary_erosion(mask, structure=np.ones((3, 3), dtype=bool), border_value=0)
    return mask & ~eroded


def boundary_f1(pred_mask: np.ndarray, gt_mask: np.ndarray, tolerance_px: int = 2) -> Optional[float]:
    """Protocol Lock section 10: 3x3-erosion boundary extraction, symmetric tolerance matching.
    Missing (None) only when BOTH masks have no boundary; one-sided boundary -> F1 = 0."""
    pred_boundary = _extract_boundary(pred_mask)
    gt_boundary = _extract_boundary(gt_mask)
    if not pred_boundary.any() and not gt_boundary.any():
        return None
    if not pred_boundary.any() or not gt_boundary.any():
        return 0.0

    dist_to_gt = distance_transform_edt(~gt_boundary)
    dist_to_pred = distance_transform_edt(~pred_boundary)
    precision = float((dist_to_gt[pred_boundary] <= tolerance_px).mean())
    recall = float((dist_to_pred[gt_boundary] <= tolerance_px).mean())
    if precision + recall == 0:
        return 0.0
    return 2 * precision * recall / (precision + recall)
