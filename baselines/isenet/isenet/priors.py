"""ISENet input augmentation (paper section 3.1): sparse depth map S and texture edge map E.

S follows eq. 1-7: world points go to the camera (P_c = R P_w + T), are projected with K and rounded
to the nearest pixel, every pixel keeps the smallest z that lands on it (eq. 6), and the result is
min-filtered over the 4-neighbourhood (eq. 7). Pixels nobody hit stay at +inf ("no prior").
E is Canny with thresholds 150 / 200 on the 8-bit grey image (section 4.1.1).
"""

import numpy as np

NO_PRIOR = np.inf


def thin_points(points, ratio, seed):
    """Keep a random ``ratio`` of the points (DTU protocol: the reference cloud thinned to 10%)."""
    if ratio >= 1.0:
        return points
    rng = np.random.default_rng(seed)
    keep = rng.random(len(points)) < ratio
    return points[keep]


def project_sparse_depth(points_world, intrinsics, extrinsics, height, width):
    """Sparse depth map S [H, W] (float32, +inf where there is no prior) from world points [N, 3].

    extrinsics is the 4x4 world-to-camera matrix; intrinsics the 3x3 K for this resolution.
    """
    rot = extrinsics[:3, :3].astype(np.float64)
    trans = extrinsics[:3, 3].astype(np.float64)
    cam = points_world.astype(np.float64) @ rot.T + trans                     # eq. 1-3
    z = cam[:, 2]
    front = z > 0
    cam, z = cam[front], z[front]
    pix = cam @ intrinsics.astype(np.float64).T                              # eq. 4
    u = np.floor(pix[:, 0] / z + 0.5).astype(np.int64)                       # eq. 5
    v = np.floor(pix[:, 1] / z + 0.5).astype(np.int64)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    u, v, z = u[inside], v[inside], z[inside]

    depth = np.full(height * width, NO_PRIOR, dtype=np.float64)              # eq. 6: z-buffer minimum
    np.minimum.at(depth, v * width + u, z)
    depth = depth.reshape(height, width)
    return min_filter_4(depth).astype(np.float32)                            # eq. 7


def min_filter_4(depth):
    """S(u, v) = min over the pixel and its 4 axis neighbours (eq. 7); borders see only real neighbours."""
    out = depth.copy()
    out[1:, :] = np.minimum(out[1:, :], depth[:-1, :])
    out[:-1, :] = np.minimum(out[:-1, :], depth[1:, :])
    out[:, 1:] = np.minimum(out[:, 1:], depth[:, :-1])
    out[:, :-1] = np.minimum(out[:, :-1], depth[:, 1:])
    return out


def canny_edges(image_rgb01, low=150, high=200):
    """Texture edge map E in {0, 1} (float32) from an RGB image in [0, 1]."""
    import cv2

    grey = cv2.cvtColor((np.clip(image_rgb01, 0, 1) * 255).round().astype(np.uint8), cv2.COLOR_RGB2GRAY)
    return (cv2.Canny(grey, low, high) > 0).astype(np.float32)


def sparse_depth_to_network_input(depth):
    """Two-channel FPN input for S: depth with inf -> 0, plus a validity mask (spec gap, assumption).

    The paper feeds raw depth units without normalisation (section 3.2.1) and does not say how the
    empty pixels are encoded; a zero value with a separate mask channel keeps both facts visible.
    """
    valid = np.isfinite(depth)
    value = np.where(valid, depth, 0.0).astype(np.float32)
    return np.stack([value, valid.astype(np.float32)], axis=0)


def save_sparse_depth(path, depth):
    """Store only the pixels with a prior (S is <1% dense), as int32 indices + float32 depths."""
    flat = depth.reshape(-1)
    idx = np.flatnonzero(np.isfinite(flat)).astype(np.int32)
    np.savez_compressed(path, shape=np.array(depth.shape, dtype=np.int32), idx=idx, depth=flat[idx])


def load_sparse_depth(path):
    data = np.load(path)
    height, width = (int(x) for x in data["shape"])
    flat = np.full(height * width, NO_PRIOR, dtype=np.float32)
    flat[data["idx"]] = data["depth"]
    return flat.reshape(height, width)


def resize_sparse_depth(depth, height, width):
    """Resize S without inventing depths: each output pixel takes the minimum over its source block.

    Used for down-scaling between resolutions that differ by an integer factor and, for the test
    images, by nearest-neighbour mapping of every prior pixel otherwise.
    """
    h, w = depth.shape
    if (h, w) == (height, width):
        return depth
    if h % height == 0 and w % width == 0 and h // height == w // width:
        f = h // height
        return depth.reshape(height, f, width, f).min(axis=(1, 3))
    out = np.full((height, width), NO_PRIOR, dtype=np.float32)
    vs, us = np.nonzero(np.isfinite(depth))
    nv = np.clip(((vs + 0.5) * height / h).astype(np.int64), 0, height - 1)
    nu = np.clip(((us + 0.5) * width / w).astype(np.int64), 0, width - 1)
    np.minimum.at(out, (nv, nu), depth[vs, us])
    return out
