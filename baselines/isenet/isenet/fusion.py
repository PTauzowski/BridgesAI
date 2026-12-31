"""Depth-map filtering and fusion into a point cloud (paper section 4.2.2, CasMVSNet "normal" filter).

A reference pixel survives if its photometric confidence exceeds ``conf`` and its depth is
geometrically consistent with at least ``min_views`` source views: reprojecting through the source
depth comes back within ``pixel_thresh`` pixels and ``rel_depth_thresh`` relative depth. The kept
depth is the average of the reference depth and the consistent reprojected depths.
"""

import cv2
import numpy as np


def reproject_with_depth(depth_ref, K_ref, E_ref, depth_src, K_src, E_src):
    height, width = depth_ref.shape
    x_ref, y_ref = np.meshgrid(np.arange(width), np.arange(height))
    x_ref, y_ref = x_ref.reshape(-1), y_ref.reshape(-1)
    xyz_ref = np.linalg.inv(K_ref) @ (np.vstack((x_ref, y_ref, np.ones_like(x_ref))) * depth_ref.reshape(-1))
    xyz_src = (E_src @ np.linalg.inv(E_ref) @ np.vstack((xyz_ref, np.ones_like(x_ref))))[:3]
    k_xyz_src = K_src @ xyz_src
    xy_src = k_xyz_src[:2] / k_xyz_src[2:3]

    x_src = xy_src[0].reshape(height, width).astype(np.float32)
    y_src = xy_src[1].reshape(height, width).astype(np.float32)
    sampled_depth_src = cv2.remap(depth_src, x_src, y_src, interpolation=cv2.INTER_LINEAR)

    xyz_src = np.linalg.inv(K_src) @ (np.vstack((xy_src, np.ones_like(x_ref))) * sampled_depth_src.reshape(-1))
    xyz_back = (E_ref @ np.linalg.inv(E_src) @ np.vstack((xyz_src, np.ones_like(x_ref))))[:3]
    depth_back = xyz_back[2].reshape(height, width).astype(np.float32)
    k_xyz_back = K_ref @ xyz_back
    with np.errstate(divide="ignore", invalid="ignore"):  # pixels that sample outside the source view
        xy_back = k_xyz_back[:2] / k_xyz_back[2:3]
    return depth_back, xy_back[0].reshape(height, width), xy_back[1].reshape(height, width)


def geometric_mask(depth_ref, K_ref, E_ref, depth_src, K_src, E_src, pixel_thresh, rel_depth_thresh):
    height, width = depth_ref.shape
    x_ref, y_ref = np.meshgrid(np.arange(width), np.arange(height))
    depth_back, x_back, y_back = reproject_with_depth(depth_ref, K_ref, E_ref, depth_src, K_src, E_src)
    dist = np.sqrt((x_back - x_ref) ** 2 + (y_back - y_ref) ** 2)
    with np.errstate(divide="ignore", invalid="ignore"):
        rel = np.abs(depth_back - depth_ref) / depth_ref
    mask = (dist < pixel_thresh) & (rel < rel_depth_thresh)
    depth_back[~mask] = 0
    return mask, depth_back


def fuse_scan(views, pairs, conf=0.9, min_views=4, pixel_thresh=0.25, rel_depth_thresh=0.01):
    """views: {vid: dict(depth [H,W], confidence [H,W], K 3x3 at depth resolution, E 4x4, image [H,W,3] 0..1)}.

    Returns points [N, 3] (world, mm), colours [N, 3] uint8 and per-view keep fractions.
    """
    points, colours, stats = [], [], {}
    for ref, srcs in pairs:
        if ref not in views:
            continue
        r = views[ref]
        photo = r["confidence"] > conf
        geo_sum = np.zeros(r["depth"].shape, dtype=np.int32)
        depth_sum = r["depth"].astype(np.float64).copy()
        for src in srcs:
            if src not in views:
                continue
            s = views[src]
            mask, depth_back = geometric_mask(r["depth"], r["K"], r["E"], s["depth"], s["K"], s["E"],
                                              pixel_thresh, rel_depth_thresh)
            geo_sum += mask
            depth_sum += depth_back
        depth_avg = depth_sum / (geo_sum + 1)
        keep = photo & (geo_sum >= min_views)
        stats[ref] = {"photo": float(photo.mean()), "geo": float((geo_sum >= min_views).mean()),
                      "final": float(keep.mean())}
        height, width = depth_avg.shape
        x, y = np.meshgrid(np.arange(width), np.arange(height))
        x, y, d = x[keep], y[keep], depth_avg[keep]
        xyz_cam = np.linalg.inv(r["K"]) @ (np.vstack((x, y, np.ones_like(x))) * d)
        xyz_world = (np.linalg.inv(r["E"]) @ np.vstack((xyz_cam, np.ones_like(x))))[:3]
        points.append(xyz_world.T.astype(np.float32))
        colours.append((r["image"][keep] * 255).round().astype(np.uint8))
    if not points:
        return np.zeros((0, 3), np.float32), np.zeros((0, 3), np.uint8), stats
    return np.concatenate(points), np.concatenate(colours), stats


def write_point_ply(path, points, colours):
    from plyfile import PlyData, PlyElement

    vertex = np.empty(len(points), dtype=[("x", "f4"), ("y", "f4"), ("z", "f4"),
                                          ("red", "u1"), ("green", "u1"), ("blue", "u1")])
    vertex["x"], vertex["y"], vertex["z"] = points[:, 0], points[:, 1], points[:, 2]
    vertex["red"], vertex["green"], vertex["blue"] = colours[:, 0], colours[:, 1], colours[:, 2]
    PlyData([PlyElement.describe(vertex, "vertex")]).write(str(path))
