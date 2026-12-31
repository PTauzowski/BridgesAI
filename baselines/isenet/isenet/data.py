"""DTU datasets in the MVSNet layout, with the ISENet sparse-depth and edge channels.

Training data (MVSNet ``dtu_training`` + CasMVSNet ``Depths_raw``)::

    <train_root>/Cameras/train/{vid:08d}_cam.txt   K for 160 x 128 (1/4 of the 640 x 512 images)
    <train_root>/Cameras/pair.txt
    <train_root>/Rectified/scanN_train/rect_{vid+1:03d}_{light}_r5000.png   640 x 512
    <train_root>/Depths_raw/scanN/depth_map_{vid:04d}.pfm, depth_visual_{vid:04d}.png   1600 x 1200

Test data (MVSNet ``dtu`` test set)::

    <test_root>/scanN/{images/{vid:08d}.jpg, cams/{vid:08d}_cam.txt, pair.txt}   1600 x 1200

Sparse priors written by ``make_priors.py``::

    <prior_root>/train/scanN/{vid:08d}.npz   at 640 x 512
    <prior_root>/test/scanN/{vid:08d}.npz    at 1600 x 1200
"""

import os

import cv2
import numpy as np
from PIL import Image
from torch.utils.data import Dataset

from .io import read_cam_file, read_depth, read_pair_file
from .priors import canny_edges, load_sparse_depth, resize_sparse_depth, sparse_depth_to_network_input

TRAIN_H, TRAIN_W = 512, 640


def read_img(filename):
    return np.array(Image.open(filename), dtype=np.float32) / 255.0


def read_scan_list(path):
    with open(path) as f:
        return [line.strip() for line in f if line.strip()]


def multi_scale_proj(proj_matrices):
    """stage1 intrinsics are at 1/4 resolution; stage2/3 scale them by 2 and 4."""
    stage2 = proj_matrices.copy()
    stage2[:, 1, :2, :] = proj_matrices[:, 1, :2, :] * 2
    stage3 = proj_matrices.copy()
    stage3[:, 1, :2, :] = proj_matrices[:, 1, :2, :] * 4
    return {"stage1": proj_matrices, "stage2": stage2, "stage3": stage3}


def multi_scale_nearest(img):
    h, w = img.shape
    return {
        "stage1": cv2.resize(img, (w // 4, h // 4), interpolation=cv2.INTER_NEAREST),
        "stage2": cv2.resize(img, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST),
        "stage3": img,
    }


def prepare_hr(hr):
    """1600 x 1200 -> 800 x 600 (nearest) -> centre crop 640 x 512, as CasMVSNet does for Depths_raw."""
    h, w = hr.shape
    ds = cv2.resize(hr, (w // 2, h // 2), interpolation=cv2.INTER_NEAREST)
    h, w = ds.shape
    sh, sw = (h - TRAIN_H) // 2, (w - TRAIN_W) // 2
    return ds[sh:sh + TRAIN_H, sw:sw + TRAIN_W]


class DtuTrainDataset(Dataset):
    def __init__(self, train_root, scan_list, nviews=3, ndepths=192, interval_scale=1.06, prior_root=None,
                 use_sparse=True, use_edges=True, canny=(150, 200)):
        self.root = train_root
        self.nviews = nviews
        self.ndepths = ndepths
        self.interval_scale = interval_scale
        self.prior_root = prior_root
        self.use_sparse = use_sparse
        self.use_edges = use_edges
        self.canny = canny
        if use_sparse and prior_root is None:
            raise ValueError("sparse priors requested but no prior_root given")
        pairs = read_pair_file(os.path.join(train_root, "Cameras/pair.txt"))
        self.metas = [(scan, light, ref, srcs) for scan in read_scan_list(scan_list)
                      for ref, srcs in pairs for light in range(7)]

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, idx):
        scan, light, ref_view, src_views = self.metas[idx]
        view_ids = [ref_view] + src_views[:self.nviews - 1]
        imgs, sparse, edges, proj_matrices = [], [], [], []
        depth_values = depth_ms = mask_ms = None
        for i, vid in enumerate(view_ids):
            img = read_img(os.path.join(self.root, f"Rectified/{scan}_train/rect_{vid + 1:03d}_{light}_r5000.png"))
            K, E, depth_min, depth_interval = read_cam_file(
                os.path.join(self.root, f"Cameras/train/{vid:08d}_cam.txt"))
            depth_interval *= self.interval_scale
            proj = np.zeros((2, 4, 4), dtype=np.float32)
            proj[0] = E
            proj[1, :3, :3] = K
            proj_matrices.append(proj)
            imgs.append(img.transpose(2, 0, 1))
            if self.use_sparse:
                s = load_sparse_depth(os.path.join(self.prior_root, "train", scan, f"{vid:08d}.npz"))
                sparse.append(sparse_depth_to_network_input(resize_sparse_depth(s, TRAIN_H, TRAIN_W)))
            if self.use_edges:
                edges.append(canny_edges(img, *self.canny)[None])
            if i == 0:
                mask_hr = np.array(Image.open(os.path.join(self.root, f"Depths_raw/{scan}/depth_visual_{vid:04d}.png")),
                                   dtype=np.float32)
                mask_ms = multi_scale_nearest(prepare_hr((mask_hr > 10).astype(np.float32)))
                depth_hr = read_depth(os.path.join(self.root, f"Depths_raw/{scan}/depth_map_{vid:04d}.pfm"))
                depth_ms = multi_scale_nearest(prepare_hr(depth_hr))
                depth_values = np.arange(depth_min, depth_interval * self.ndepths + depth_min, depth_interval,
                                         dtype=np.float32)[:self.ndepths]
        sample = {
            "imgs": np.stack(imgs),
            "proj_matrices": multi_scale_proj(np.stack(proj_matrices)),
            "depth": depth_ms,
            "mask": mask_ms,
            "depth_values": depth_values,
        }
        if self.use_sparse:
            sample["sparse"] = np.stack(sparse)
        if self.use_edges:
            sample["edges"] = np.stack(edges)
        return sample


def scale_to_fit(img, intrinsics, max_w, max_h, base=32):
    """CasMVSNet general_eval.scale_mvs_input: fit inside max_w x max_h, round down to a multiple of 32."""
    h, w = img.shape[:2]
    if h > max_h or w > max_w:
        scale = 1.0 * max_h / h
        if scale * w > max_w:
            scale = 1.0 * max_w / w
        new_w, new_h = scale * w // base * base, scale * h // base * base
    else:
        new_w, new_h = 1.0 * w // base * base, 1.0 * h // base * base
    intrinsics = intrinsics.copy()
    intrinsics[0, :] *= new_w / w
    intrinsics[1, :] *= new_h / h
    return cv2.resize(img, (int(new_w), int(new_h))), intrinsics


class DtuTestDataset(Dataset):
    """One item per reference view of each scan; ``nviews`` = 1 reference + (nviews-1) sources."""

    def __init__(self, test_root, scans, nviews=5, ndepths=192, interval_scale=1.06, max_h=1200, max_w=1600,
                 prior_root=None, use_sparse=True, use_edges=True, canny=(150, 200)):
        self.root = test_root
        self.nviews = nviews
        self.ndepths = ndepths
        self.interval_scale = interval_scale
        self.max_h, self.max_w = max_h, max_w
        self.prior_root = prior_root
        self.use_sparse = use_sparse
        self.use_edges = use_edges
        self.canny = canny
        self.metas = []
        for scan in scans:
            for ref, srcs in read_pair_file(os.path.join(test_root, scan, "pair.txt")):
                if not srcs:
                    continue
                srcs = srcs + [srcs[0]] * max(0, nviews - 1 - len(srcs))
                self.metas.append((scan, ref, srcs))

    def __len__(self):
        return len(self.metas)

    def __getitem__(self, idx):
        scan, ref_view, src_views = self.metas[idx]
        view_ids = [ref_view] + src_views[:self.nviews - 1]
        imgs, sparse, edges, proj_matrices = [], [], [], []
        depth_values = None
        for i, vid in enumerate(view_ids):
            img = read_img(os.path.join(self.root, scan, f"images/{vid:08d}.jpg"))
            K, E, depth_min, depth_interval = read_cam_file(os.path.join(self.root, scan, f"cams/{vid:08d}_cam.txt"))
            depth_interval *= self.interval_scale
            img, K_scaled = scale_to_fit(img, K, self.max_w, self.max_h)
            h, w = img.shape[:2]
            K_stage1 = K_scaled.copy()
            K_stage1[:2, :] /= 4.0
            proj = np.zeros((2, 4, 4), dtype=np.float32)
            proj[0] = E
            proj[1, :3, :3] = K_stage1
            proj_matrices.append(proj)
            imgs.append(img.transpose(2, 0, 1))
            if self.use_sparse:
                s = load_sparse_depth(os.path.join(self.prior_root, "test", scan, f"{vid:08d}.npz"))
                sparse.append(sparse_depth_to_network_input(resize_sparse_depth(s, h, w)))
            if self.use_edges:
                edges.append(canny_edges(img, *self.canny)[None])
            if i == 0:
                depth_values = np.arange(depth_min, depth_interval * (self.ndepths - 0.5) + depth_min, depth_interval,
                                         dtype=np.float32)
                ref_K_full = K_scaled
        sample = {
            "imgs": np.stack(imgs),
            "proj_matrices": multi_scale_proj(np.stack(proj_matrices)),
            "depth_values": depth_values,
            "scan": scan,
            "ref_view": ref_view,
            "intrinsics": ref_K_full.astype(np.float32),
        }
        if self.use_sparse:
            sample["sparse"] = np.stack(sparse)
        if self.use_edges:
            sample["edges"] = np.stack(edges)
        return sample
