"""Building blocks taken from CasMVSNet (alibaba/cascade-stereo, MIT, see LICENSE.CasMVSNet).

Upstream: https://github.com/alibaba/cascade-stereo, commit 2ae7da65515c82025383a0fbee8d6fe063dc7101,
CasMVSNet/models/module.py and cas_mvsnet.py. Changes from upstream:

- FeatureNet takes ``in_channels`` (upstream hard-codes 3) so the same FPN serves the sparse-depth
  and edge modalities of ISENet. Only the "fpn" arch is kept.
- ``build_variance_volume`` is the variance part of upstream ``DepthNet.forward`` on its own, so
  ISENet can build one volume per modality (eq. 9).
- Unused upstream code (unet arch, RefineNet, plotting helpers) is dropped.
- ``grid_sample`` gets ``align_corners=True``, which matches the (W-1)/2 normalisation upstream
  uses (upstream relied on the pre-1.3 PyTorch default, which was the same).

Everything else, including weight init and the variance arithmetic, is unchanged.
"""

import torch
import torch.nn as nn
import torch.nn.functional as F


def init_bn(module):
    if module.weight is not None:
        nn.init.ones_(module.weight)
    if module.bias is not None:
        nn.init.zeros_(module.bias)


def init_uniform(module, init_method):
    if module.weight is not None:
        if init_method == "kaiming":
            nn.init.kaiming_uniform_(module.weight)
        elif init_method == "xavier":
            nn.init.xavier_uniform_(module.weight)


class Conv2d(nn.Module):
    """Conv2d + BatchNorm + ReLU."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, relu=True, bn=True,
                 bn_momentum=0.1, init_method="xavier", **kwargs):
        super().__init__()
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride=stride, bias=(not bn), **kwargs)
        self.kernel_size = kernel_size
        self.stride = stride
        self.bn = nn.BatchNorm2d(out_channels, momentum=bn_momentum) if bn else None
        self.relu = relu
        init_uniform(self.conv, init_method)
        if self.bn is not None:
            init_bn(self.bn)

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x


class Conv3d(nn.Module):
    """Conv3d + BatchNorm + ReLU."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, relu=True, bn=True,
                 bn_momentum=0.1, init_method="xavier", **kwargs):
        super().__init__()
        self.out_channels = out_channels
        self.kernel_size = kernel_size
        assert stride in [1, 2]
        self.stride = stride
        self.conv = nn.Conv3d(in_channels, out_channels, kernel_size, stride=stride, bias=(not bn), **kwargs)
        self.bn = nn.BatchNorm3d(out_channels, momentum=bn_momentum) if bn else None
        self.relu = relu
        init_uniform(self.conv, init_method)
        if self.bn is not None:
            init_bn(self.bn)

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x


class Deconv3d(nn.Module):
    """ConvTranspose3d + BatchNorm + ReLU."""

    def __init__(self, in_channels, out_channels, kernel_size=3, stride=1, relu=True, bn=True,
                 bn_momentum=0.1, init_method="xavier", **kwargs):
        super().__init__()
        self.out_channels = out_channels
        assert stride in [1, 2]
        self.stride = stride
        self.conv = nn.ConvTranspose3d(in_channels, out_channels, kernel_size, stride=stride,
                                       bias=(not bn), **kwargs)
        self.bn = nn.BatchNorm3d(out_channels, momentum=bn_momentum) if bn else None
        self.relu = relu
        init_uniform(self.conv, init_method)
        if self.bn is not None:
            init_bn(self.bn)

    def forward(self, x):
        x = self.conv(x)
        if self.bn is not None:
            x = self.bn(x)
        if self.relu:
            x = F.relu(x, inplace=True)
        return x


def homo_warping(src_fea, src_proj, ref_proj, depth_values):
    # src_fea: [B, C, H, W]; src_proj, ref_proj: [B, 4, 4]; depth_values: [B, D, H, W]
    # out: [B, C, D, H, W]
    batch, channels = src_fea.shape[0], src_fea.shape[1]
    num_depth = depth_values.shape[1]
    height, width = src_fea.shape[2], src_fea.shape[3]

    with torch.no_grad():
        proj = torch.matmul(src_proj, torch.inverse(ref_proj))
        rot = proj[:, :3, :3]
        trans = proj[:, :3, 3:4]

        y, x = torch.meshgrid(torch.arange(0, height, dtype=torch.float32, device=src_fea.device),
                              torch.arange(0, width, dtype=torch.float32, device=src_fea.device), indexing="ij")
        y, x = y.contiguous().view(height * width), x.contiguous().view(height * width)
        xyz = torch.stack((x, y, torch.ones_like(x)))
        xyz = torch.unsqueeze(xyz, 0).repeat(batch, 1, 1)
        rot_xyz = torch.matmul(rot, xyz)
        rot_depth_xyz = rot_xyz.unsqueeze(2).repeat(1, 1, num_depth, 1) * depth_values.view(batch, 1, num_depth, -1)
        proj_xyz = rot_depth_xyz + trans.view(batch, 3, 1, 1)
        proj_xy = proj_xyz[:, :2, :, :] / proj_xyz[:, 2:3, :, :]
        proj_x_normalized = proj_xy[:, 0, :, :] / ((width - 1) / 2) - 1
        proj_y_normalized = proj_xy[:, 1, :, :] / ((height - 1) / 2) - 1
        grid = torch.stack((proj_x_normalized, proj_y_normalized), dim=3)

    warped_src_fea = F.grid_sample(src_fea, grid.view(batch, num_depth * height, width, 2), mode="bilinear",
                                   padding_mode="zeros", align_corners=True)
    return warped_src_fea.view(batch, channels, num_depth, height, width)


def build_variance_volume(features, proj_matrices, depth_values, training):
    """Variance cost volume over views (MVSNet eq., ISENet eq. 9), as in upstream DepthNet.

    features: list over views of [B, C, H, W]; proj_matrices: [B, V, 2, 4, 4] (extrinsic, intrinsic);
    depth_values: [B, D, H, W]. Returns [B, C, D, H, W].
    """
    proj_matrices = torch.unbind(proj_matrices, 1)
    assert len(features) == len(proj_matrices), "Different number of images and projection matrices"
    num_depth = depth_values.shape[1]
    num_views = len(features)
    ref_feature, src_features = features[0], features[1:]
    ref_proj, src_projs = proj_matrices[0], proj_matrices[1:]

    ref_volume = ref_feature.unsqueeze(2).repeat(1, 1, num_depth, 1, 1)
    volume_sum = ref_volume
    volume_sq_sum = ref_volume ** 2
    del ref_volume
    ref_proj_new = ref_proj[:, 0].clone()
    ref_proj_new[:, :3, :4] = torch.matmul(ref_proj[:, 1, :3, :3], ref_proj[:, 0, :3, :4])
    for src_fea, src_proj in zip(src_features, src_projs):
        src_proj_new = src_proj[:, 0].clone()
        src_proj_new[:, :3, :4] = torch.matmul(src_proj[:, 1, :3, :3], src_proj[:, 0, :3, :4])
        warped_volume = homo_warping(src_fea, src_proj_new, ref_proj_new, depth_values)
        if training:
            volume_sum = volume_sum + warped_volume
            volume_sq_sum = volume_sq_sum + warped_volume ** 2
        else:
            volume_sum += warped_volume
            volume_sq_sum += warped_volume.pow_(2)
        del warped_volume
    return volume_sq_sum.div_(num_views).sub_(volume_sum.div_(num_views).pow_(2))


class FeatureNet(nn.Module):
    """CasMVSNet FPN: features at 1/4, 1/2 and 1/1 with 32, 16 and 8 channels (base 8)."""

    def __init__(self, base_channels=8, in_channels=3):
        super().__init__()
        self.base_channels = base_channels
        self.conv0 = nn.Sequential(
            Conv2d(in_channels, base_channels, 3, 1, padding=1),
            Conv2d(base_channels, base_channels, 3, 1, padding=1),
        )
        self.conv1 = nn.Sequential(
            Conv2d(base_channels, base_channels * 2, 5, stride=2, padding=2),
            Conv2d(base_channels * 2, base_channels * 2, 3, 1, padding=1),
            Conv2d(base_channels * 2, base_channels * 2, 3, 1, padding=1),
        )
        self.conv2 = nn.Sequential(
            Conv2d(base_channels * 2, base_channels * 4, 5, stride=2, padding=2),
            Conv2d(base_channels * 4, base_channels * 4, 3, 1, padding=1),
            Conv2d(base_channels * 4, base_channels * 4, 3, 1, padding=1),
        )
        self.out1 = nn.Conv2d(base_channels * 4, base_channels * 4, 1, bias=False)
        final_chs = base_channels * 4
        self.inner1 = nn.Conv2d(base_channels * 2, final_chs, 1, bias=True)
        self.inner2 = nn.Conv2d(base_channels * 1, final_chs, 1, bias=True)
        self.out2 = nn.Conv2d(final_chs, base_channels * 2, 3, padding=1, bias=False)
        self.out3 = nn.Conv2d(final_chs, base_channels, 3, padding=1, bias=False)
        self.out_channels = [4 * base_channels, 2 * base_channels, base_channels]

    def forward(self, x):
        conv0 = self.conv0(x)
        conv1 = self.conv1(conv0)
        conv2 = self.conv2(conv1)
        outputs = {"stage1": self.out1(conv2)}
        intra_feat = F.interpolate(conv2, scale_factor=2, mode="nearest") + self.inner1(conv1)
        outputs["stage2"] = self.out2(intra_feat)
        intra_feat = F.interpolate(intra_feat, scale_factor=2, mode="nearest") + self.inner2(conv0)
        outputs["stage3"] = self.out3(intra_feat)
        return outputs


class CostRegNet(nn.Module):
    """CasMVSNet 3D U-Net cost regularization; outputs one logit per hypothesis."""

    def __init__(self, in_channels, base_channels):
        super().__init__()
        self.conv0 = Conv3d(in_channels, base_channels, padding=1)
        self.conv1 = Conv3d(base_channels, base_channels * 2, stride=2, padding=1)
        self.conv2 = Conv3d(base_channels * 2, base_channels * 2, padding=1)
        self.conv3 = Conv3d(base_channels * 2, base_channels * 4, stride=2, padding=1)
        self.conv4 = Conv3d(base_channels * 4, base_channels * 4, padding=1)
        self.conv5 = Conv3d(base_channels * 4, base_channels * 8, stride=2, padding=1)
        self.conv6 = Conv3d(base_channels * 8, base_channels * 8, padding=1)
        self.conv7 = Deconv3d(base_channels * 8, base_channels * 4, stride=2, padding=1, output_padding=1)
        self.conv9 = Deconv3d(base_channels * 4, base_channels * 2, stride=2, padding=1, output_padding=1)
        self.conv11 = Deconv3d(base_channels * 2, base_channels * 1, stride=2, padding=1, output_padding=1)
        self.prob = nn.Conv3d(base_channels, 1, 3, stride=1, padding=1, bias=False)

    def forward(self, x):
        conv0 = self.conv0(x)
        conv2 = self.conv2(self.conv1(conv0))
        conv4 = self.conv4(self.conv3(conv2))
        x = self.conv6(self.conv5(conv4))
        x = conv4 + self.conv7(x)
        x = conv2 + self.conv9(x)
        x = conv0 + self.conv11(x)
        return self.prob(x)


def depth_regression(p, depth_values):
    if depth_values.dim() <= 2:
        depth_values = depth_values.view(*depth_values.shape, 1, 1)
    return torch.sum(p * depth_values, 1)


def photometric_confidence(prob_volume):
    """Upstream confidence: probability mass of the 4 hypotheses around the regressed index."""
    num_depth = prob_volume.shape[1]
    with torch.no_grad():
        prob_volume_sum4 = 4 * F.avg_pool3d(F.pad(prob_volume.unsqueeze(1), pad=(0, 0, 0, 0, 1, 2)),
                                            (4, 1, 1), stride=1, padding=0).squeeze(1)
        depth_index = depth_regression(prob_volume, depth_values=torch.arange(
            num_depth, device=prob_volume.device, dtype=torch.float)).long()
        depth_index = depth_index.clamp(min=0, max=num_depth - 1)
        return torch.gather(prob_volume_sum4, 1, depth_index.unsqueeze(1)).squeeze(1)


def get_cur_depth_range_samples(cur_depth, ndepth, depth_inteval_pixel):
    """ndepth hypotheses centred on cur_depth [B, H, W] spaced by depth_inteval_pixel -> [B, D, H, W]."""
    cur_depth_min = cur_depth - ndepth / 2 * depth_inteval_pixel
    cur_depth_max = cur_depth + ndepth / 2 * depth_inteval_pixel
    new_interval = (cur_depth_max - cur_depth_min) / (ndepth - 1)
    steps = torch.arange(0, ndepth, device=cur_depth.device, dtype=cur_depth.dtype).reshape(1, -1, 1, 1)
    return cur_depth_min.unsqueeze(1) + steps * new_interval.unsqueeze(1)


def get_uniform_range_samples(depth_min, depth_max, ndepth, shape):
    """ndepth hypotheses spread uniformly over [depth_min, depth_max] (both [B]) -> [B, D, H, W]."""
    new_interval = (depth_max - depth_min) / (ndepth - 1)
    steps = torch.arange(0, ndepth, device=depth_min.device, dtype=depth_min.dtype).reshape(1, -1)
    samples = depth_min.unsqueeze(1) + steps * new_interval.unsqueeze(1)
    return samples.unsqueeze(-1).unsqueeze(-1).repeat(1, 1, shape[1], shape[2])
