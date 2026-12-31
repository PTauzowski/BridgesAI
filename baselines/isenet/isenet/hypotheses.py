"""ISENet depth hypotheses (paper section 3.3): SH in stage 1, EH in stages 2 and 3.

All tensors are [B, H, W] maps or [B, D, H, W] hypothesis volumes at one stage's resolution.
"""

import torch
import torch.nn.functional as F

from .casmvsnet import get_cur_depth_range_samples, get_uniform_range_samples


def downsample_sparse_depth(sparse_depth, factor, mode="min"):
    """S [B, H, W] at 1/factor resolution; +inf means no prior.

    ``min`` min-pools each block, so one prior pixel in a block covers the whole block. ``stride``
    takes every factor-th pixel and keeps the coverage of S unchanged.
    """
    if factor == 1:
        return sparse_depth
    if mode == "stride":
        return sparse_depth[:, factor // 2::factor, factor // 2::factor]
    if mode == "min":
        return -F.max_pool2d(-sparse_depth.unsqueeze(1), kernel_size=factor, stride=factor).squeeze(1)
    raise ValueError(f"unknown downsample mode {mode!r}")


def sparse_hypotheses(sparse_depth, depth_min, depth_max, ndepth, prior_interval):
    """Stage-1 SH hypotheses [B, D, H, W].

    Pixels without a prior get ``ndepth`` hypotheses spread uniformly over [depth_min, depth_max],
    exactly as CasMVSNet stage 1. Pixels with a prior S get ``ndepth`` hypotheses spaced by
    ``prior_interval`` and centred on S. The paper gives no separate step for prior pixels, so the
    caller chooses it (default: the stage-1 uniform step).
    """
    batch, height, width = sparse_depth.shape
    uniform = get_uniform_range_samples(depth_min, depth_max, ndepth, (batch, height, width))
    has_prior = torch.isfinite(sparse_depth)
    if not has_prior.any():
        return uniform
    centre = torch.where(has_prior, sparse_depth, torch.zeros_like(sparse_depth))
    interval = prior_interval.view(-1, 1, 1).expand_as(centre)
    around_prior = get_cur_depth_range_samples(centre, ndepth, interval)
    around_prior = around_prior.clamp(min=1e-3)
    return torch.where(has_prior.unsqueeze(1), around_prior, uniform)


def depth_gradient_magnitude(depth, log_mode="log1p"):
    """Normalised log gradient magnitude G_k of a depth map (eq. 14-15), per image, in [0, 1].

    ``log`` is eq. 14 as printed, log(|grad D|). Its minimum comes from the flattest pixel (log of
    ~0), so after the min-max of eq. 15 nearly every pixel exceeds G_t = 0.15 and the mask reduces
    to the Canny map (measured: 99% of pixels above 0.15 after 300 steps). ``log1p`` uses
    log(1 + |grad D|), which pins flat regions at 0 and with G_t = 0.15 keeps steps of roughly
    1 mm per pixel and more; it is the default.
    """
    pad = F.pad(depth.unsqueeze(1), (1, 1, 1, 1), mode="replicate").squeeze(1)
    gu = (pad[:, 1:-1, 2:] - pad[:, 1:-1, :-2]) / 2
    gv = (pad[:, 2:, 1:-1] - pad[:, :-2, 1:-1]) / 2
    mag = torch.sqrt(gu ** 2 + gv ** 2)
    if log_mode == "log1p":
        log_mag = torch.log1p(mag)
    elif log_mode == "log":
        log_mag = torch.log(mag + 1e-6)
    else:
        raise ValueError(f"unknown log mode {log_mode!r}")
    flat = log_mag.flatten(1)
    lo = flat.min(dim=1).values.view(-1, 1, 1)
    hi = flat.max(dim=1).values.view(-1, 1, 1)
    return (log_mag - lo) / (hi - lo).clamp(min=1e-6)


def edge_mask(depth, texture_edges, grad_threshold, log_mode="log1p"):
    """ME_k = (G_k > G_t) AND Canny edges, at the stage resolution (section 3.3.2, steps 1-3)."""
    return (depth_gradient_magnitude(depth, log_mode) > grad_threshold) & (texture_edges > 0.5)


def top2_depths(prob_volume, depth_values, mode="top2"):
    """Two most probable depths d1, d2 [B, H, W] from P_k(d) [B, D, H, W].

    ``top2`` takes the two largest probabilities, literally as the paper says. ``peaks`` takes the two
    largest local maxima along depth, so d2 is a second mode rather than the bin next to d1; when a
    pixel has a single peak, d2 falls back to the second-largest bin.
    """
    if mode == "top2":
        idx = prob_volume.topk(2, dim=1).indices
    elif mode == "peaks":
        padded = F.pad(prob_volume.unsqueeze(1), (0, 0, 0, 0, 1, 1), value=-1.0).squeeze(1)
        is_peak = (prob_volume >= padded[:, :-2]) & (prob_volume >= padded[:, 2:])
        score = torch.where(is_peak, prob_volume, prob_volume - 2.0)
        idx = score.topk(2, dim=1).indices
    else:
        raise ValueError(f"unknown top-2 mode {mode!r}")
    picked = torch.gather(depth_values, 1, idx)
    return picked[:, 0], picked[:, 1]


def upsample_nearest(x, height, width):
    return F.interpolate(x.unsqueeze(1).float(), size=(height, width), mode="nearest").squeeze(1)


def edge_hypotheses(prev_depth, prev_prob, prev_values, texture_edges_prev, height, width, ndepth, interval,
                    grad_threshold, top2_mode="top2", log_mode="log1p"):
    """Stage k+1 hypotheses [B, D, H, W] with EH (section 3.3.2, steps 1-8).

    Every pixel gets ``ndepth`` hypotheses around the bilinearly upsampled D_k (CasMVSNet). Pixels on
    an upsampled edge mask get ndepth/2 hypotheses around d1 and ndepth/2 around d2 instead, sorted
    so the 3D CNN still sees depth in increasing order.
    Returns the hypotheses and the edge mask at stage k+1 (for logging).
    """
    mask_prev = edge_mask(prev_depth, texture_edges_prev, grad_threshold, log_mode)
    d1_prev, d2_prev = top2_depths(prev_prob, prev_values, top2_mode)

    depth_up = F.interpolate(prev_depth.unsqueeze(1), size=(height, width), mode="bilinear",
                             align_corners=False).squeeze(1)
    base = get_cur_depth_range_samples(depth_up, ndepth, interval.view(-1, 1, 1).expand_as(depth_up))

    mask = upsample_nearest(mask_prev, height, width) > 0.5
    if not mask.any():
        return base, mask
    d1 = upsample_nearest(d1_prev, height, width)
    d2 = upsample_nearest(d2_prev, height, width)
    half = ndepth // 2
    half_interval = interval.view(-1, 1, 1).expand_as(d1)
    bimodal = torch.cat([get_cur_depth_range_samples(d1, half, half_interval),
                         get_cur_depth_range_samples(d2, ndepth - half, half_interval)], dim=1)
    bimodal = bimodal.sort(dim=1).values.clamp(min=1e-3)
    return torch.where(mask.unsqueeze(1), bimodal, base), mask
