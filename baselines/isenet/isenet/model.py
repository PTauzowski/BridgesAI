"""ISENet (Yang, Hou, Bao, Automation in Construction 177 (2025) 106365) on a CasMVSNet backbone.

Modules, each switchable for the Table 3 ablation:

- SF: a second FPN on the sparse depth S, its own variance volume, fused with the image volume by a
  1x1x1 Conv3d over the concatenated channels (eq. 9-10).
- EF: a third FPN on the Canny edge map E, fused the same way (off by default: Table 3 variant 4,
  the best one, has no EF).
- SH: stage-1 hypotheses centred on S where S exists (section 3.3.1).
- EH: bimodal hypotheses around the two most probable depths on depth-and-texture edges in stages
  2 and 3 (section 3.3.2).

With every module off this is CasMVSNet with the 48/32/8 cascade and depth_inter_r 4/2/1.
"""

from dataclasses import asdict, dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F

from .casmvsnet import (CostRegNet, FeatureNet, build_variance_volume, depth_regression,
                        get_cur_depth_range_samples, get_uniform_range_samples, photometric_confidence)
from .hypotheses import downsample_sparse_depth, edge_hypotheses, sparse_hypotheses

STAGE_SCALES = (4, 2, 1)


@dataclass
class IsenetConfig:
    use_sf: bool = True
    use_ef: bool = False
    use_sh: bool = True
    use_eh: bool = True
    ndepths: tuple = (48, 32, 8)
    depth_interval_ratios: tuple = (4.0, 2.0, 1.0)
    cr_base_channels: tuple = (8, 8, 8)
    sh_interval_ratio: float = 4.0     # step of the prior-centred stage-1 hypotheses, in base intervals
    grad_threshold: float = 0.15       # G_t
    top2_mode: str = "top2"            # "top2" (paper text) or "peaks"
    sh_downsample: str = "stride"      # S at stage 1: "stride" or "min" (block minimum); see README
    grad_log: str = "log1p"            # eq. 14: "log1p" (default) or "log" (as printed); see hypotheses.py

    @classmethod
    def from_dict(cls, data):
        data = dict(data)
        for key in ("ndepths", "depth_interval_ratios", "cr_base_channels"):
            if key in data:
                data[key] = tuple(data[key])
        return cls(**data)

    def to_dict(self):
        return asdict(self)


class ISENet(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        self.config = config or IsenetConfig()
        cfg = self.config
        self.num_stage = len(cfg.ndepths)
        assert self.num_stage == 3 and len(cfg.depth_interval_ratios) == 3

        self.feature = FeatureNet(base_channels=8, in_channels=3)
        channels = self.feature.out_channels
        modalities = 1
        if cfg.use_sf:
            self.feature_sparse = FeatureNet(base_channels=8, in_channels=2)
            modalities += 1
        if cfg.use_ef:
            self.feature_edge = FeatureNet(base_channels=8, in_channels=1)
            modalities += 1
        self.fusion = None
        if modalities > 1:
            self.fusion = nn.ModuleList([nn.Conv3d(modalities * c, c, kernel_size=1) for c in channels])
        self.cost_regularization = nn.ModuleList(
            [CostRegNet(in_channels=channels[i], base_channels=cfg.cr_base_channels[i]) for i in range(3)])

    def _features(self, net, views):
        return [net(views[:, v]) for v in range(views.shape[1])]

    def forward(self, imgs, proj_matrices, depth_values, sparse=None, edges=None):
        """imgs [B, V, 3, H, W]; proj_matrices {stageN: [B, V, 2, 4, 4]}; depth_values [B, Dfull];
        sparse [B, V, 2, H, W] (value, validity) for SF/SH; edges [B, V, 1, H, W] for EF/EH."""
        cfg = self.config
        batch, _, _, height, width = imgs.shape
        depth_min = depth_values[:, 0]
        depth_max = depth_values[:, -1]
        base_interval = (depth_max - depth_min) / depth_values.size(1)

        features = {"image": self._features(self.feature, imgs)}
        if cfg.use_sf:
            features["sparse"] = self._features(self.feature_sparse, sparse)
        if cfg.use_ef:
            features["edge"] = self._features(self.feature_edge, edges)

        ref_sparse = None
        if sparse is not None:
            ref_sparse = torch.where(sparse[:, 0, 1] > 0.5, sparse[:, 0, 0],
                                     torch.full_like(sparse[:, 0, 0], float("inf")))
        ref_edges = edges[:, 0, 0] if edges is not None else None

        outputs = {}
        prev = None
        for stage_idx in range(3):
            key = f"stage{stage_idx + 1}"
            scale = STAGE_SCALES[stage_idx]
            h, w = height // scale, width // scale
            ndepth = cfg.ndepths[stage_idx]
            interval = cfg.depth_interval_ratios[stage_idx] * base_interval

            edge_mask = None
            if prev is None:
                if cfg.use_sh:
                    hypotheses = sparse_hypotheses(downsample_sparse_depth(ref_sparse, scale, cfg.sh_downsample), depth_min, depth_max,
                                                   ndepth, cfg.sh_interval_ratio * base_interval)
                else:
                    hypotheses = get_uniform_range_samples(depth_min, depth_max, ndepth, (batch, h, w))
            else:
                prev_depth = prev["depth"].detach()
                if cfg.use_eh:
                    prev_scale = STAGE_SCALES[stage_idx - 1]
                    prev_edges = F.max_pool2d(ref_edges.unsqueeze(1), prev_scale).squeeze(1) if prev_scale > 1 \
                        else ref_edges
                    hypotheses, edge_mask = edge_hypotheses(
                        prev_depth, prev["prob_volume"].detach(), prev["depth_values"], prev_edges, h, w, ndepth,
                        interval, cfg.grad_threshold, cfg.top2_mode, cfg.grad_log)
                else:
                    depth_up = F.interpolate(prev_depth.unsqueeze(1), size=(h, w), mode="bilinear",
                                             align_corners=False).squeeze(1)
                    hypotheses = get_cur_depth_range_samples(depth_up, ndepth,
                                                             interval.view(-1, 1, 1).expand_as(depth_up))

            proj = proj_matrices[key]
            volumes = [build_variance_volume([f[key] for f in features[name]], proj, hypotheses, self.training)
                       for name in ("image", "sparse", "edge") if name in features]
            volume = volumes[0] if self.fusion is None else self.fusion[stage_idx](torch.cat(volumes, dim=1))
            del volumes

            logits = self.cost_regularization[stage_idx](volume).squeeze(1)
            prob_volume = F.softmax(logits, dim=1)
            depth = depth_regression(prob_volume, depth_values=hypotheses)
            stage_out = {
                "depth": depth,
                "photometric_confidence": photometric_confidence(prob_volume),
                "prob_volume": prob_volume,
                "depth_values": hypotheses,
            }
            if edge_mask is not None:
                stage_out["edge_mask"] = edge_mask
            outputs[key] = stage_out
            prev = stage_out

        outputs["depth"] = prev["depth"]
        outputs["photometric_confidence"] = prev["photometric_confidence"]
        return outputs


def isenet_loss(outputs, depth_gt_ms, mask_ms, stage_weights=(0.5, 1.0, 2.0)):
    """Eq. 12: weighted sum over stages of the mean L1 error on pixels with valid ground-truth depth."""
    total = 0.0
    per_stage = {}
    for i, weight in enumerate(stage_weights):
        key = f"stage{i + 1}"
        mask = mask_ms[key] > 0.5
        loss = F.l1_loss(outputs[key]["depth"][mask], depth_gt_ms[key][mask], reduction="mean")
        per_stage[key] = loss.detach()
        total = total + weight * loss
    return total, per_stage
