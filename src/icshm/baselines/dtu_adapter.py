"""Run our RGB model (B_global) on a DTU scan with the 2DGS mesh protocol.

The 2DGS DTU release (``scanXX/{images, mask, cameras.npz, sparse/0}``) is the input that 2DGS,
GOF and most 3DGS surface papers train on. This module reads it and reproduces the 2DGS
mesh-extraction protocol around our own trainer:

1. **Data.** We read the COLMAP model in ``sparse/0``: PINHOLE cameras in the 2DGS normalized
   frame, where ``scale_mat`` maps the object into the unit sphere. Images are RGBA
   (1554x1162), and the alpha channel is the object mask. We downsample with ``-r 2`` the way
   2DGS does (``round(W/2), round(H/2)``, each channel resized bicubically), train on the RGB
   channels against a black background, and keep alpha only for masking the fused depth.
2. **Training.** We use the frozen B_global recipe unchanged: the seed-29 training config plus
   its ``sampling_bound`` block. Our own scene normalization (median centre, p90 radius) is
   applied on top of the 2DGS frame and undone before fusion.
3. **Fusion.** We render expected depth (gsplat ``RGB+ED``) for every training view and set it
   to 0 where alpha < 0.5. TSDF fusion uses voxel 0.004, sdf_trunc 0.016 and depth_trunc 3.0
   in the 2DGS frame. Then we keep the largest connected cluster (``--num_cluster 1``,
   min_cluster_size 50) and write ``fuse_post.ply`` in the 2DGS frame, ready for
   ``icshm.baselines.dtu_eval`` with ``--cull-with`` the scan folder.

TSDF backend: Open3D's ScalableTSDFVolume when ``open3d`` imports, which is exactly what 2DGS
calls. Otherwise we use a dense torch TSDF with the same projective update (uniform weights,
``tsdf = min(1, sdf / sdf_trunc)`` for ``sdf >= -sdf_trunc``, depth in ``(0, depth_trunc]``),
followed by scikit-image marching cubes. The run record names the backend that was used. Both
follow Open3D's UniformTSDFVolume: voxel centres at ``(i + 0.5) * voxel``, nearest-pixel lookup,
the z difference scaled to ray distance, and a cube extracted only where all eight voxels were
observed.

**Deviation that matters for the paper.** DTU gives every view its own intrinsics. The
B_global footprint term assumes one shared focal length (PR4-E design s7.2). For the bound
only, :func:`unify_focal` replaces each focal with the mean focal. The
rasterizer still uses each view's true K. The record keeps the relative spread
(DTU: ~1e-3).
"""

from __future__ import annotations

import dataclasses
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

from icshm.geometry.cameras import Camera, _build_K, _parse_cameras_txt, colmap_w2c


class DtuAdapterError(RuntimeError):
    pass


# --------------------------------------------------------------------------------------------
# Loading a 2DGS DTU scan
# --------------------------------------------------------------------------------------------

@dataclasses.dataclass
class DtuScan:
    scan_dir: Path
    cameras: dict  # frame_id -> Camera (2DGS frame, K scaled to the training resolution)
    rgb: dict  # frame_id -> float32 [3, H, W] in [0, 1]
    alpha: dict  # frame_id -> float32 [H, W] in [0, 1]
    points: np.ndarray  # [N, 3] COLMAP points3D in the 2DGS frame
    colors: np.ndarray  # [N, 3] in [0, 1]
    resolution: int
    source_size: tuple  # (W, H) before downsampling


def _resized_size(width: int, height: int, resolution: int) -> tuple:
    if resolution not in (1, 2, 4, 8):
        raise DtuAdapterError("resolution must be 1, 2, 4 or 8 (2DGS -r)")
    return round(width / resolution), round(height / resolution)


def scale_camera(camera: Camera, width: int, height: int) -> Camera:
    """Scale K to a new image size, as 2DGS does via the field of view."""
    sx, sy = width / camera.width, height / camera.height
    K = camera.K_raw.clone()
    K[0, 0] *= sx
    K[0, 2] *= sx
    K[1, 1] *= sy
    K[1, 2] *= sy
    return replace(camera, width=width, height=height, K_raw=K)


def read_points3d_text(path: Path) -> tuple:
    xyz, rgb = [], []
    for line in Path(path).read_text().splitlines():
        if not line.strip() or line.startswith("#"):
            continue
        parts = line.split()
        xyz.append([float(v) for v in parts[1:4]])
        rgb.append([int(v) for v in parts[4:7]])
    if not xyz:
        raise DtuAdapterError(f"{path} has no points")
    return np.asarray(xyz, dtype=np.float64), np.asarray(rgb, dtype=np.float64) / 255.0


def _load_rgba(path: Path, size: tuple) -> tuple:
    from PIL import Image

    image = Image.open(path)
    channels = image.split()
    if len(channels) == 4:
        rgb_channels, alpha_channel = channels[:3], channels[3]
    elif len(channels) == 3:
        rgb_channels, alpha_channel = channels, None
    else:
        raise DtuAdapterError(f"{path}: expected RGB or RGBA, got mode {image.mode}")
    resample = Image.Resampling.BICUBIC
    rgb = np.stack([np.asarray(c.resize(size, resample), dtype=np.float32) / 255.0 for c in rgb_channels])
    if alpha_channel is None:
        alpha = np.ones(rgb.shape[1:], dtype=np.float32)
    else:
        alpha = np.asarray(alpha_channel.resize(size, resample), dtype=np.float32) / 255.0
    return np.clip(rgb, 0.0, 1.0), np.clip(alpha, 0.0, 1.0)


def read_colmap_cameras(sparse_dir: Path) -> dict:
    """COLMAP text model -> {image_id: Camera}.

    The repository's ``read_colmap_text`` drops blank lines, so it misreads an ``images.txt``
    in which an image has no 2D points (an empty POINTS2D line). Here only comment lines are
    dropped, and the file is read in pose/points pairs as COLMAP writes it.
    """
    intrinsics = _parse_cameras_txt(Path(sparse_dir) / "cameras.txt")
    lines = [ln for ln in (Path(sparse_dir) / "images.txt").read_text().split("\n") if not ln.startswith("#")]
    while lines and not lines[-1].strip():
        lines.pop()
    cameras = {}
    for i in range(0, len(lines), 2):
        parts = lines[i].split()
        if len(parts) < 10:
            raise DtuAdapterError(f"malformed images.txt pose line: {lines[i]!r}")
        image_id, camera_id, name = int(parts[0]), int(parts[8]), parts[9]
        intr = intrinsics[camera_id]
        K, distortion = _build_K(intr["model"], intr["params"])
        w2c = colmap_w2c(tuple(float(v) for v in parts[1:5]), tuple(float(v) for v in parts[5:8]))
        cameras[image_id] = Camera(image_id, name, camera_id, intr["width"], intr["height"], intr["model"],
                                   K, distortion, w2c)
    return dict(sorted(cameras.items()))


def load_dtu_scan(scan_dir: str | Path, resolution: int = 2) -> DtuScan:
    scan_dir = Path(scan_dir)
    sparse = scan_dir / "sparse" / "0"
    if not (sparse / "cameras.txt").is_file():
        raise DtuAdapterError(f"{sparse} has no cameras.txt (text COLMAP model expected)")
    cameras, rgb, alpha = {}, {}, {}
    source_size = None
    for fid, cam in read_colmap_cameras(sparse).items():
        if cam.model != "PINHOLE":
            raise DtuAdapterError(f"camera {fid} is {cam.model}; the 2DGS DTU set is undistorted PINHOLE")
        size = _resized_size(cam.width, cam.height, resolution)
        source_size = source_size or (cam.width, cam.height)
        image_path = scan_dir / "images" / cam.image_name
        if not image_path.is_file():
            raise DtuAdapterError(f"missing image {image_path}")
        rgb_np, alpha_np = _load_rgba(image_path, size)
        cameras[fid] = scale_camera(cam, *size)
        rgb[fid] = torch.from_numpy(rgb_np)
        alpha[fid] = torch.from_numpy(alpha_np)
    points, colors = read_points3d_text(sparse / "points3D.txt")
    return DtuScan(scan_dir, cameras, rgb, alpha, points, colors, resolution, source_size)


def unify_focal(cameras: dict) -> tuple:
    """Copies of ``cameras`` whose fx and fy all equal the mean focal, plus the spread record.

    Only the B_global footprint bound gets these; the rasterizer keeps each view's true K.
    """
    focals = [float(c.K_raw[i, i]) for c in cameras.values() for i in (0, 1)]
    mean = float(np.mean(focals))
    unified = {}
    for fid, cam in cameras.items():
        K = cam.K_raw.clone()
        K[0, 0] = K[1, 1] = mean
        unified[fid] = replace(cam, K_raw=K, K=None if cam.K is None else K.clone())
    return unified, {"mean_focal_px": mean, "relative_spread": (max(focals) - min(focals)) / mean}


# --------------------------------------------------------------------------------------------
# TSDF fusion and post-processing
# --------------------------------------------------------------------------------------------

class DenseTsdf:
    """Projective TSDF on a dense grid (torch), with the Open3D update rule."""

    def __init__(self, bounds_min, bounds_max, voxel_size: float, sdf_trunc: float, device="cpu"):
        self.voxel_size = float(voxel_size)
        self.sdf_trunc = float(sdf_trunc)
        self.origin = torch.as_tensor(bounds_min, dtype=torch.float32, device=device)
        extent = torch.as_tensor(bounds_max, dtype=torch.float32, device=device) - self.origin
        self.shape = tuple(int(v) for v in torch.ceil(extent / self.voxel_size).tolist())
        self.tsdf = torch.ones(self.shape, dtype=torch.float32, device=device)
        self.weight = torch.zeros(self.shape, dtype=torch.float32, device=device)
        self.device = device

    def integrate(self, depth: torch.Tensor, K: torch.Tensor, world_to_camera: torch.Tensor,
                  depth_trunc: float, slab: int = 16) -> None:
        depth = depth.to(self.device, torch.float32)
        K = K.to(self.device, torch.float32)
        w2c = world_to_camera.to(self.device, torch.float32)
        height, width = depth.shape
        nx, ny, nz = self.shape
        iy, iz = torch.meshgrid(torch.arange(ny, device=self.device), torch.arange(nz, device=self.device),
                                indexing="ij")
        for x0 in range(0, nx, slab):
            ix = torch.arange(x0, min(nx, x0 + slab), device=self.device)
            gx, gy, gz = (ix[:, None, None].expand(-1, ny, nz), iy[None].expand(len(ix), -1, -1),
                          iz[None].expand(len(ix), -1, -1))
            centers = self.origin + (torch.stack([gx, gy, gz], dim=-1).float() + 0.5) * self.voxel_size
            cam = centers @ w2c[:3, :3].T + w2c[:3, 3]
            z = cam[..., 2]
            u = torch.round(K[0, 0] * cam[..., 0] / z + K[0, 2]).long()
            v = torch.round(K[1, 1] * cam[..., 1] / z + K[1, 2]).long()
            inside = (z > 0) & (u >= 0) & (u < width) & (v >= 0) & (v < height)
            d = torch.zeros_like(z)
            d[inside] = depth[v[inside], u[inside]]
            ok = inside & (d > 0) & (d <= depth_trunc)
            # Open3D converts the z difference to a distance along the pixel ray.
            ray = torch.sqrt(1.0 + ((u.float() - K[0, 2]) / K[0, 0]) ** 2 + ((v.float() - K[1, 2]) / K[1, 1]) ** 2)
            sdf = (d - z) * ray
            ok &= sdf > -self.sdf_trunc
            value = torch.clamp(sdf / self.sdf_trunc, max=1.0)
            tsdf, weight = self.tsdf[x0:x0 + len(ix)], self.weight[x0:x0 + len(ix)]
            new_weight = weight + ok.float()
            updated = (tsdf * weight + value) / new_weight.clamp(min=1.0)
            self.tsdf[x0:x0 + len(ix)] = torch.where(ok, updated, tsdf)
            self.weight[x0:x0 + len(ix)] = new_weight

    def extract_mesh(self) -> tuple:
        from skimage.measure import marching_cubes

        tsdf = self.tsdf.cpu().numpy()
        observed = self.weight.cpu().numpy() > 0
        if not observed.any() or tsdf[observed].min() > 0 or tsdf[observed].max() < 0:
            raise DtuAdapterError("the TSDF has no zero crossing")
        # Open3D extracts a cube only when all eight of its voxels were observed. scikit-image
        # checks the mask at one corner, so pass it the per-cube "all eight observed" mask.
        cube = np.ones(tuple(n - 1 for n in observed.shape), dtype=bool)
        for dx in (0, 1):
            for dy in (0, 1):
                for dz in (0, 1):
                    cube &= observed[dx:dx + cube.shape[0], dy:dy + cube.shape[1], dz:dz + cube.shape[2]]
        mask = np.zeros_like(observed)
        mask[:-1, :-1, :-1] = cube
        verts, faces, _, _ = marching_cubes(tsdf, level=0.0, mask=mask)
        verts = verts * self.voxel_size + self.origin.cpu().numpy() + 0.5 * self.voxel_size
        return verts.astype(np.float64), faces.astype(np.int64)


def keep_largest_clusters(vertices: np.ndarray, faces: np.ndarray, clusters_to_keep: int = 1,
                          min_cluster_size: int = 50) -> tuple:
    """The 2DGS ``post_process_mesh``: keep the largest edge-connected triangle clusters."""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    if len(faces) == 0:
        return vertices, faces
    edges = np.concatenate([faces[:, [0, 1]], faces[:, [1, 2]], faces[:, [2, 0]]])
    edges = np.sort(edges, axis=1)
    tri = np.tile(np.arange(len(faces)), 3)
    _, edge_id = np.unique(edges, axis=0, return_inverse=True)
    edge_id = edge_id.reshape(-1)
    # Triangles sharing an edge id are connected: link each triangle to its edge node.
    n_t, n_e = len(faces), int(edge_id.max()) + 1
    graph = coo_matrix((np.ones(len(tri)), (tri, n_t + edge_id)), shape=(n_t + n_e, n_t + n_e))
    _, labels = connected_components(graph, directed=False)
    tri_labels = labels[:n_t]
    _, tri_cluster, counts = np.unique(tri_labels, return_inverse=True, return_counts=True)
    keep_n = max(1, min(int(clusters_to_keep), len(counts)))
    threshold = max(np.sort(counts)[-keep_n], min_cluster_size)
    kept = faces[counts[tri_cluster] >= threshold]
    used = np.unique(kept)
    remap = -np.ones(len(vertices), dtype=np.int64)
    remap[used] = np.arange(len(used))
    new_faces = remap[kept]
    degenerate = (new_faces[:, 0] == new_faces[:, 1]) | (new_faces[:, 1] == new_faces[:, 2]) | \
                 (new_faces[:, 0] == new_faces[:, 2])
    return vertices[used], new_faces[~degenerate]


def fuse_open3d(views, voxel_size: float, sdf_trunc: float, depth_trunc: float, num_cluster: int):
    """2DGS ``extract_mesh_bounded`` + ``post_process_mesh`` via Open3D. ``views`` yields
    ``(rgb [H,W,3] float, depth [H,W] float, K 3x3, w2c 4x4)``."""
    import open3d as o3d

    volume = o3d.pipelines.integration.ScalableTSDFVolume(
        voxel_length=voxel_size, sdf_trunc=sdf_trunc,
        color_type=o3d.pipelines.integration.TSDFVolumeColorType.RGB8,
    )
    for rgb, depth, K, w2c in views:
        height, width = depth.shape
        intrinsic = o3d.camera.PinholeCameraIntrinsic(width=width, height=height, fx=float(K[0, 0]),
                                                      fy=float(K[1, 1]), cx=float(K[0, 2]), cy=float(K[1, 2]))
        rgbd = o3d.geometry.RGBDImage.create_from_color_and_depth(
            o3d.geometry.Image(np.ascontiguousarray((np.clip(rgb, 0, 1) * 255).astype(np.uint8))),
            o3d.geometry.Image(np.ascontiguousarray(depth.astype(np.float32))),
            depth_trunc=depth_trunc, convert_rgb_to_intensity=False, depth_scale=1.0,
        )
        volume.integrate(rgbd, intrinsic=intrinsic, extrinsic=np.asarray(w2c, dtype=np.float64))
    mesh = volume.extract_triangle_mesh()
    vertices, faces = np.asarray(mesh.vertices), np.asarray(mesh.triangles)
    return keep_largest_clusters(vertices, faces, clusters_to_keep=num_cluster)


def fuse_torch(views, voxel_size: float, sdf_trunc: float, depth_trunc: float, num_cluster: int,
               bounds=((-1.1, -1.1, -1.1), (1.1, 1.1, 1.1)), device="cpu"):
    volume = DenseTsdf(bounds[0], bounds[1], voxel_size, sdf_trunc, device=device)
    for _, depth, K, w2c in views:
        volume.integrate(torch.as_tensor(depth), torch.as_tensor(K), torch.as_tensor(w2c), depth_trunc)
    vertices, faces = volume.extract_mesh()
    return keep_largest_clusters(vertices, faces, clusters_to_keep=num_cluster)


def tsdf_backend(preferred: str = "auto") -> str:
    if preferred not in ("auto", "open3d", "torch"):
        raise DtuAdapterError(f"unknown TSDF backend {preferred!r}")
    if preferred == "torch":
        return "torch"
    try:
        import open3d  # noqa: F401
        return "open3d"
    except Exception:  # ImportError, or a missing libEGL/libGL on a headless machine
        if preferred == "open3d":
            raise
        return "torch"
